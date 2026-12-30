//! The miner sessions of the work service: the write half of every connected session, the lane it mines and the
//! weights it already holds, so that a block connecting can push a fresh job to all of them at once and send the
//! model (hundreds of MB at S6) only to the sessions that lack it.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nb_work::ANY_LANE;

/// One miner session's write half.
pub type MinerWriter = Arc<Mutex<TcpStream>>;

#[derive(Clone)]
struct Session {
    writer: MinerWriter,
    /// The lane the miner asked for in `Hello`, or `ANY_LANE`.
    lane: u8,
    /// The model and bound sum the session holds (what was last sent to it).
    have: Have,
    revision: u64,
}

/// What a miner session holds: the weights id of its model and the root of its bound sum. They are tracked apart: a
/// new tip changes the model by one step (sent as a coded update when the miner holds the step's base) and the bound
/// sum whenever the list of shares changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Have {
    pub model: Option<[u8; 32]>,
    pub bind: Option<[u8; 32]>,
}

/// The work service's frames of the current tip, built once and shared by every session: the whole model (for a miner
/// that holds no recent model), the coded update of the step to it (for one that holds the model before), and the
/// packed bound sum. One entry of each; a lock per entry is held while it is built, so sessions asking at once wait
/// for one build instead of each making its own (at S6 a whole model is about 600 MB of frames).
#[derive(Default)]
pub struct FramesCache {
    model: FramesSlot,
    delta: Mutex<Option<DeltaEntry>>,
    next_delta: Mutex<Option<DeltaEntry>>,
    next_bind: FramesSlot,
    prepared: Mutex<Option<[u8; 32]>>,
    bind: FramesSlot,
}

/// One cached entry: the id it was built for and its frames.
type DeltaEntry = (([u8; 32], [u8; 32], u32), Arc<Vec<u8>>);
pub(crate) type Parts = Vec<Arc<Vec<u8>>>;
type FramesSlot = Mutex<Option<([u8; 32], Arc<Vec<u8>>)>>;

fn cached(slot: &FramesSlot, id: [u8; 32], build: impl FnOnce(&mut Vec<u8>)) -> Arc<Vec<u8>> {
    let mut c = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((i, f)) = c.as_ref()
        && *i == id
    {
        return f.clone();
    }
    let mut out = Vec::new();
    build(&mut out);
    let f = Arc::new(out);
    *c = Some((id, f.clone()));
    f
}

impl FramesCache {
    // Never wait for an encode before sending STOP. Only reuse an exact
    // precomputed match. The previous pair may have moved to the current slot.
    pub(crate) fn ready_delta(&self, from: [u8; 32], to: [u8; 32], steps: u32) -> Option<Arc<Vec<u8>>> {
        [&self.next_delta, &self.delta].into_iter().find_map(|slot| {
            let item = slot.try_lock().ok()?;
            item.as_ref().filter(|(key, _)| *key == (from, to, steps)).map(|(_, v)| v.clone())
        })
    }
    pub(crate) fn ready_bind(&self, root: [u8; 32]) -> Option<Arc<Vec<u8>>> {
        [&self.next_bind, &self.bind].into_iter().find_map(|slot| {
            let item = slot.try_lock().ok()?;
            item.as_ref().filter(|(key, _)| *key == root).map(|(_, v)| v.clone())
        })
    }
    pub(crate) fn claim(&self, id: [u8; 32]) -> bool {
        self.prepared.lock().unwrap_or_else(|e| e.into_inner()).replace(id) != Some(id)
    }
    /// The whole model `m` (weights id `id`).
    pub fn model(&self, m: &nb_pow::neuralhash::State, id: [u8; 32]) -> Arc<Vec<u8>> {
        cached(&self.model, id, |out| {
            nb_work::frames::model_frames_into(m, out);
            crate::node::trace_work(&format!("frames size: whole model {} bytes", out.len()));
        })
    }

    /// The coded update of `p`'s step, which leads to the model with weights id `to` (`p.stepped`).
    pub fn delta(&self, p: &nb_chain::BlockState, to: [u8; 32]) -> Arc<Vec<u8>> {
        let key = (p.weights_id, to, p.steps);
        let mut current = self.delta.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, f)) = current.as_ref().filter(|(k, _)| *k == key) {
            return f.clone();
        }
        let prepared = self.next_delta.lock().unwrap_or_else(|e| e.into_inner());
        let f = prepared.as_ref().filter(|(k, _)| *k == key).map(|(_, v)| v.clone());
        drop(prepared);
        let frames = f.unwrap_or_else(|| {
            let d = nb_work::frames::Delta::of(&p.model, &p.stepped, p.steps);
            let mut v = Vec::new();
            nb_work::frames::delta_frames_into(&d, &mut v);
            Arc::new(v)
        });
        *current = Some((key, frames.clone()));
        frames
    }

    // The validated parent determines a child's weights and bound sum. Only prepare bytes.
    // Never construct the child job, select a payout, or issue work ahead of validation.
    pub(crate) fn prepare(&self, p: &nb_chain::BlockState) {
        p.prepare_next_identity();
        if !Arc::ptr_eq(&p.model, &p.stepped) && Arc::ptr_eq(&p.next, &p.stepped) {
            let d = nb_work::frames::Delta::of(&p.model, &p.stepped, p.steps);
            let mut v = Vec::new();
            nb_work::frames::delta_frames_into(&d, &mut v);
            // Preserve the prior prepared update until its delayed delivery.
            // Same lock order as delta(), and still only two retained delta entries.
            let key = (d.from, d.to, d.hprime);
            let mut current = self.delta.lock().unwrap_or_else(|e| e.into_inner());
            let mut next = self.next_delta.lock().unwrap_or_else(|e| e.into_inner());
            if next.as_ref().is_some_and(|(old, _)| *old != key) {
                *current = next.take();
            }
            *next = Some((key, Arc::new(v)));
        }
        if p.bind_next.root != [0; 32] && p.bind_next.root != p.bind.root {
            let mut v = Vec::new();
            nb_work::frames::bind_frames_into(&p.bsum_next, &mut v);
            let mut current = self.bind.lock().unwrap_or_else(|e| e.into_inner());
            let mut next = self.next_bind.lock().unwrap_or_else(|e| e.into_inner());
            if next.as_ref().is_some_and(|(old, _)| *old != p.bind_next.root) {
                *current = next.take();
            }
            *next = Some((p.bind_next.root, Arc::new(v)));
        }
    }

    /// The bound sum `s` (root `root`), packed.
    pub fn bind(&self, s: &nb_pow::neuralhash::bind::BoundSum, root: [u8; 32]) -> Arc<Vec<u8>> {
        if let Some((_, v)) =
            self.next_bind.lock().unwrap_or_else(|e| e.into_inner()).as_ref().filter(|(k, _)| *k == root)
        {
            return v.clone();
        }
        cached(&self.bind, root, |out| {
            nb_work::frames::bind_frames_into(s, out);
            let raw = s.entries().len() * 4;
            crate::node::trace_work(&format!("frames size: bound sum packed {} bytes, raw {} bytes", out.len(), raw));
        })
    }
}

/// Registry of the open work-service sessions. The set lock is released before any writer lock is taken, so a push
/// cannot deadlock with a session thread that registers or unregisters.
pub struct MinerSet {
    next_id: AtomicU64,
    sessions: Mutex<BTreeMap<u64, Session>>,
}

impl Default for MinerSet {
    fn default() -> Self {
        Self::new()
    }
}

impl MinerSet {
    pub fn new() -> MinerSet {
        MinerSet { next_id: AtomicU64::new(1), sessions: Mutex::new(BTreeMap::new()) }
    }

    /// Registers one session (any lane, no model yet); the id unregisters it when the session ends.
    pub fn add(&self, writer: MinerWriter) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.sessions
            .lock()
            .expect("miner lock")
            .insert(id, Session { writer, lane: ANY_LANE, have: Have::default(), revision: 0 });
        id
    }

    pub fn remove(&self, id: u64) {
        self.sessions.lock().expect("miner lock").remove(&id);
    }

    /// Records the lane a session asked for.
    pub fn set_lane(&self, id: u64, lane: u8) {
        if let Some(s) = self.sessions.lock().expect("miner lock").get_mut(&id) {
            s.lane = lane;
        }
    }

    pub fn len(&self) -> usize {
        self.sessions.lock().expect("miner lock").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The lane a session mines among `lanes`: the one it asked for when it exists, otherwise its id modulo the lane
    /// count, which spreads sessions over the lanes (local policy).
    /// The lane of a session's job: the lane it asked for, or for `ANY_LANE` a lane by session id, moved to the next
    /// lane when that one is `blocked` (it ended the last `MAX_LANE_RUN` blocks, so its next block would be refused).
    fn lane_of(id: u64, s: &Session, lanes: usize, blocked: Option<u8>) -> u8 {
        if (s.lane as usize) < lanes {
            return s.lane;
        }
        let lane = (id % lanes.max(1) as u64) as u8;
        match blocked {
            Some(b) if b == lane && lanes >= 2 => ((lane as usize + 1) % lanes) as u8,
            _ => lane,
        }
    }

    /// Sends each session (or only `only`) the frames `make(lane, have)` gives for its lane and held weights, and
    /// records the weights it holds afterwards. A failed write is ignored: the session's own thread sees the closed
    /// socket and unregisters.
    pub fn push_jobs(
        &self,
        lanes: usize,
        blocked: Option<u8>,
        only: Option<u64>,
        make: impl Fn(u8, Have) -> Option<(Vec<u8>, Have)>,
        fresh: impl Fn() -> bool + Sync,
    ) -> io::Result<()> {
        self.push_shared(lanes, blocked, only, |l, h| make(l, h).map(|(v, w)| (vec![Arc::new(v)], w)), fresh)
    }

    pub(crate) fn push_shared(
        &self,
        lanes: usize,
        blocked: Option<u8>,
        only: Option<u64>,
        make: impl Fn(u8, Have) -> Option<(Parts, Have)>,
        fresh: impl Fn() -> bool + Sync,
    ) -> io::Result<()> {
        let sessions: Vec<(u64, Session)> = self
            .sessions
            .lock()
            .expect("miner lock")
            .iter()
            .filter(|(id, _)| only.is_none_or(|o| o == **id))
            .map(|(id, s)| (*id, s.clone()))
            .collect();
        let mut result = Ok(());
        // Serialize template creation, then overlap bounded socket writes. A writer holds
        // the session mutex across all parts so a result cannot split a protocol frame.
        for group in sessions.chunks(8) {
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (id, s) in group {
                    let packet = make(Self::lane_of(*id, s, lanes, blocked), s.have);
                    let fresh = &fresh;
                    let send = move || -> io::Result<()> {
                        let Some((parts, weights)) = packet.as_ref() else {
                            let _ = write(&s.writer, &nb_work::frame(nb_work::MSG_STOP, &[]));
                            return Ok(());
                        };
                        let mut stream = s.writer.lock().expect("miner writer");
                        if !fresh() {
                            // A staged update replaces the ordinary STOP. Preserve it
                            // even when the associated data is no longer current.
                            if let Some(first) = parts.first()
                                && **first == nb_work::frame(nb_work::MSG_STOP, &[])
                                && let Err(e) = stream.write_all(first).and_then(|_| stream.flush())
                            {
                                let _ = stream.shutdown(std::net::Shutdown::Both);
                                return Err(e);
                            }
                            return Ok(());
                        }
                        let result = parts.iter().try_for_each(|f| stream.write_all(f)).and_then(|_| stream.flush());
                        if result.is_err() {
                            let _ = stream.shutdown(std::net::Shutdown::Both);
                        }
                        drop(stream);
                        result?;
                        if let Some(actual) = self.sessions.lock().expect("miner lock").get_mut(id)
                            && actual.revision == s.revision
                        {
                            actual.have = *weights;
                        }
                        Ok(())
                    };
                    if group.len() == 1 {
                        if let Err(e) = send() {
                            result = Err(e)
                        }
                    } else {
                        match std::thread::Builder::new().name("nb-deliver".into()).spawn_scoped(scope, send) {
                            Ok(h) => handles.push(h),
                            Err(e) => {
                                let _ = s.writer.lock().expect("miner writer").shutdown(std::net::Shutdown::Both);
                                result = Err(e)
                            }
                        }
                    }
                }
                for h in handles {
                    if let Err(e) = h.join().expect("delivery worker") {
                        result = Err(e)
                    }
                }
            });
        }
        result
    }

    /// A session's `MSG_NEED`: it could not use the model (a coded update it could not apply, a failed download) or the
    /// bound sum it was sent, so the next job carries the whole one again.
    pub fn need(&self, id: u64, kind: u8) {
        if let Some(s) = self.sessions.lock().expect("miner lock").get_mut(&id) {
            s.revision = s.revision.wrapping_add(1);
            if kind == nb_work::frames::SEED_BIND {
                s.have.bind = None;
            } else {
                s.have.model = None;
            }
        }
    }

    /// Closes every session (its socket is shut down; the session's thread then unregisters it).
    pub fn close_all(&self) {
        let writers: Vec<MinerWriter> =
            self.sessions.lock().expect("miner lock").values().map(|s| s.writer.clone()).collect();
        for writer in writers {
            let _ = writer.lock().expect("miner writer").shutdown(std::net::Shutdown::Both);
        }
    }

    /// Writes one frame to every connected session.
    pub fn broadcast(&self, frame: &[u8]) {
        let writers: Vec<MinerWriter> =
            self.sessions.lock().expect("miner lock").values().map(|s| s.writer.clone()).collect();
        for writer in writers {
            let _ = write(&writer, frame);
        }
    }
}

/// Writes one frame to a session. A write that fails or exceeds `WRITE_TIMEOUT` shuts the socket down, which ends
/// the session, so a session that stopped reading holds up the others once and not at every job.
pub fn write(writer: &MinerWriter, frame: &[u8]) -> io::Result<()> {
    let mut stream = writer.lock().expect("miner writer");
    let result = stream.write_all(frame).and_then(|()| stream.flush());
    if result.is_err() {
        let _ = stream.shutdown(std::net::Shutdown::Both);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;
    use std::time::{Duration, Instant};

    // A session that stopped reading is closed at its first write that times out, and the sessions after it in
    // the set still get the frame.
    #[test]
    fn a_session_that_stopped_reading_does_not_hold_the_others() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let pair = || (TcpStream::connect(listener.local_addr().unwrap()).unwrap(), listener.accept().unwrap().0);
        let (stalled, stalled_far) = pair();
        stalled.set_write_timeout(Some(Duration::from_millis(200))).unwrap();
        let (reading, mut reading_far) = pair();
        let set = MinerSet::new();
        let stalled = Arc::new(Mutex::new(stalled));
        set.add(stalled.clone());
        set.add(Arc::new(Mutex::new(reading)));
        let reader = std::thread::spawn(move || {
            let mut total = 0usize;
            let mut tmp = vec![0u8; 1 << 16];
            while let Ok(n) = reading_far.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                total += n;
            }
            total
        });
        // the first session never reads: its socket buffers fill up and a write to it times out
        let chunk = vec![0u8; 1 << 20];
        let mut sent = 0usize;
        let closed = (0..1024).any(|_| {
            set.broadcast(&chunk);
            sent += 1;
            write(&stalled, &[0u8; 1]).is_err()
        });
        assert!(closed, "1 GiB written to a session that never reads");
        let t = Instant::now();
        set.broadcast(&chunk);
        assert!(t.elapsed() < Duration::from_millis(150), "the closed session held the push for {:?}", t.elapsed());
        drop(set);
        assert_eq!(reader.join().unwrap(), (sent + 1) << 20, "the other session got every frame");
        drop(stalled_far);
    }

    // A miner of any lane is moved off a lane that just had MAX_LANE_RUN blocks in a row (its next block would be
    // refused); a miner that asked for a lane keeps it; with one lane nothing moves.
    #[test]
    fn any_lane_miners_avoid_a_blocked_lane() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let w = || Arc::new(Mutex::new(TcpStream::connect(listener.local_addr().unwrap()).unwrap()));
        let any = Session { writer: w(), lane: ANY_LANE, have: Have::default(), revision: 0 };
        let pinned = Session { writer: w(), lane: 0, have: Have::default(), revision: 0 };
        assert_eq!(MinerSet::lane_of(4, &any, 2, None), 0);
        assert_eq!(MinerSet::lane_of(4, &any, 2, Some(0)), 1);
        assert_eq!(MinerSet::lane_of(5, &any, 2, Some(0)), 1);
        assert_eq!(MinerSet::lane_of(3, &any, 4, Some(3)), 0);
        assert_eq!(MinerSet::lane_of(4, &pinned, 2, Some(0)), 0, "an asked-for lane stays");
        assert_eq!(MinerSet::lane_of(4, &any, 1, Some(0)), 0, "one lane: the rule does not apply");
    }
}

#[cfg(test)]
mod delivery_measure {
    use super::*;
    use std::{
        io::Read,
        net::TcpListener,
        time::{Duration, Instant},
    };
    #[test]
    fn stale_stage_preserves_stop_without_sending_data_or_advancing_inventory() {
        let set = MinerSet::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let w = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let mut r = listener.accept().unwrap().0;
        r.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let id = set.add(Arc::new(Mutex::new(w)));
        let stop = nb_work::frame(nb_work::MSG_STOP, &[]);
        set.push_shared(
            1,
            None,
            None,
            |_, mut have| {
                have.model = Some([3; 32]);
                Some((vec![Arc::new(stop.clone()), Arc::new(vec![123])], have))
            },
            || false,
        )
        .unwrap();
        assert!(set.sessions.lock().unwrap()[&id].have.model.is_none());
        set.push_shared(1, None, None, |_, have| Some((vec![Arc::new(vec![42])], have)), || true).unwrap();
        let mut buf = vec![0; stop.len() + 1];
        r.read_exact(&mut buf).unwrap();
        assert_eq!(buf, [stop, vec![42]].concat());
    }

    #[test]
    fn shared_prefix_preserves_each_session_lane() {
        let set = MinerSet::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let shared = Arc::new(vec![42u8; 1024 * 1024]);
        let mut readers = vec![];
        for i in 0..7u8 {
            let w = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (mut r, _) = listener.accept().unwrap();
            r.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
            set.add(Arc::new(Mutex::new(w)));
            let mut data = vec![0; shared.len() + 1];
            readers.push(std::thread::spawn(move || {
                if i == 0 {
                    std::thread::sleep(Duration::from_millis(300));
                }
                r.read_exact(&mut data).unwrap();
                let end = Instant::now();
                assert_eq!(data.pop(), Some((i + 1) % 7));
                assert!(data.iter().all(|&x| x == 42));
                end
            }));
        }
        let start = Instant::now();
        set.push_shared(
            7,
            None,
            None,
            |lane, _| {
                let data = vec![shared.clone(), Arc::new(vec![lane])];
                Some((data, Have::default()))
            },
            || true,
        )
        .unwrap();
        let times: Vec<_> = readers.into_iter().map(|t| t.join().unwrap().duration_since(start).as_millis()).collect();
        println!("arrival_ms {times:?}");
    }
}

#[test]
fn prepared_payload_is_identical_to_on_demand_encoding() {
    use nb_chain::demo;
    let mut state = demo::regtest_state(demo::regtest_params_no_growth(1790000000));
    let mut pending = vec![];
    for _ in 0..3 {
        let (b, more) = demo::mine(&state, 0, vec![], state.valid_shares(pending), 600, 3);
        state.connect_block(&b).unwrap();
        pending = more;
    }
    let st = state.tip_state();
    let warm = FramesCache::default();
    let cold = FramesCache::default();
    warm.prepare(&st);
    assert!(warm.next_delta.lock().unwrap().is_some());
    assert!(warm.next_bind.lock().unwrap().is_some());
    let to = st.stepped.weights_id();
    assert_eq!(warm.delta(&st, to), cold.delta(&st, to));
    assert_eq!(warm.bind(&st.bsum_next, st.bind_next.root), cold.bind(&st.bsum_next, st.bind_next.root));
    assert_eq!(warm.bind(&st.bsum, st.bind.root), cold.bind(&st.bsum, st.bind.root));
}

#[test]
fn preparing_following_tip_preserves_pending_delivery_bytes() {
    use nb_chain::demo;
    let mut state = demo::regtest_state(demo::regtest_params_no_growth(1790000000));
    let mut pending = vec![];
    for _ in 0..3 {
        let (b, more) = demo::mine(&state, 0, vec![], state.valid_shares(pending), 600, 3);
        state.connect_block(&b).unwrap();
        pending = more;
    }
    let previous = state.tip_state();
    let warm = FramesCache::default();
    warm.prepare(&previous);
    let prepared_delta = warm.next_delta.lock().unwrap().as_ref().unwrap().1.clone();
    let prepared_bind = warm.next_bind.lock().unwrap().as_ref().unwrap().1.clone();
    let (b, _) = demo::mine(&state, 0, vec![], state.valid_shares(pending), 600, 3);
    state.connect_block(&b).unwrap();
    let following = state.tip_state();
    warm.prepare(&following);
    let to = previous.stepped.weights_id();
    assert!(Arc::ptr_eq(&warm.ready_delta(previous.weights_id, to, previous.steps).unwrap(), &prepared_delta));
    assert!(Arc::ptr_eq(&warm.ready_bind(previous.bind_next.root).unwrap(), &prepared_bind));
    assert!(warm.ready_delta(previous.weights_id, to, previous.steps + 1).is_none());
    assert!(warm.ready_delta([0; 32], to, previous.steps).is_none());
    assert!(warm.ready_bind([0; 32]).is_none());
    {
        let _busy = warm.delta.lock().unwrap();
        assert!(warm.ready_delta(previous.weights_id, to, previous.steps).is_none());
    }
    let delivered_delta = warm.delta(&previous, previous.stepped.weights_id());
    let delivered_bind = warm.bind(&previous.bsum_next, previous.bind_next.root);
    assert!(Arc::ptr_eq(&prepared_delta, &delivered_delta), "must reuse prior encoded delta");
    assert!(Arc::ptr_eq(&prepared_bind, &delivered_bind), "must reuse prior encoded bind");
    let cold = FramesCache::default();
    assert_eq!(delivered_delta, cold.delta(&previous, previous.stepped.weights_id()));
    assert_eq!(delivered_bind, cold.bind(&previous.bsum_next, previous.bind_next.root));
    assert_eq!(
        warm.delta(&following, following.stepped.weights_id()),
        cold.delta(&following, following.stepped.weights_id())
    );
    assert_eq!(
        warm.bind(&following.bsum_next, following.bind_next.root),
        cold.bind(&following.bsum_next, following.bind_next.root)
    );
}
