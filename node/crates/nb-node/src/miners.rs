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
    delta: FramesSlot,
    bind: FramesSlot,
}

/// One cached entry: the id it was built for and its frames.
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
    /// The whole model `m` (weights id `id`).
    pub fn model(&self, m: &nb_pow::neuralhash::State, id: [u8; 32]) -> Arc<Vec<u8>> {
        cached(&self.model, id, |out| {
            nb_work::frames::model_frames_into(m, out);
            crate::node::trace_work(&format!("frames size: whole model {} bytes", out.len()));
        })
    }

    /// The coded update of `p`'s step, which leads to the model with weights id `to` (`p.stepped`).
    pub fn delta(&self, p: &nb_chain::BlockState, to: [u8; 32]) -> Arc<Vec<u8>> {
        cached(&self.delta, to, |out| {
            let d = nb_work::frames::Delta::of(&p.model, &p.stepped, p.steps);
            nb_work::frames::delta_frames_into(&d, out);
            // The whole model's frames: 3 bytes per weight (W16 and u_last) plus their small heads.
            let whole: usize = p.stepped.profile().tensors().iter().map(|t| 3 * t.len()).sum();
            crate::node::trace_work(&format!(
                "frames size: coded update {} bytes, whole model {} bytes",
                out.len(),
                whole
            ));
        })
    }

    /// The bound sum `s` (root `root`), packed.
    pub fn bind(&self, s: &nb_pow::neuralhash::bind::BoundSum, root: [u8; 32]) -> Arc<Vec<u8>> {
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
        self.sessions.lock().expect("miner lock").insert(id, Session { writer, lane: ANY_LANE, have: Have::default() });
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
        fresh: impl Fn() -> bool,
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
        for (id, s) in sessions {
            let Some((frames, weights)) = make(Self::lane_of(id, &s, lanes, blocked), s.have) else {
                // No job on the new tip yet: stop the session's old one, which could only find side blocks. Not an
                // error of the session: the work service closed a miner's session when this came back as one (a test run:
                // after invalidateblock, "submission rejected code 4", then the session closed and the miner exited).
                let _ = write(&s.writer, &nb_work::frame(nb_work::MSG_STOP, &[]));
                crate::node::trace_work(&format!("stop sent to miner session {id}: no job on the new tip yet"));
                continue;
            };
            // The job is checked again with the session's writer held, right before its frames go out: a job made on a
            // tip that has moved since (its frames take seconds at S6, and a push waits for the one before it) is not
            // sent. The push for the new tip follows.
            let written = {
                let mut stream = s.writer.lock().expect("miner writer");
                if !fresh() {
                    crate::node::trace_work(&format!("job not sent to miner session {id}: the tip moved"));
                    continue;
                }
                let r = stream.write_all(&frames).and_then(|()| stream.flush());
                if r.is_err() {
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                }
                r
            };
            match written {
                Ok(()) => {
                    crate::node::trace_work(&format!("job written to miner session {id}: {} bytes", frames.len()));
                    if let Some(s) = self.sessions.lock().expect("miner lock").get_mut(&id) {
                        s.have = weights;
                    }
                }
                Err(e) => {
                    crate::node::trace_work(&format!("job write to miner session {id} failed: {e}"));
                    result = Err(e)
                }
            }
        }
        result
    }

    /// Forgets the weights every session holds, so the next job carries its model and bound sum again. After the tip
    /// moved other than forward (a reorganisation, invalidateblock, reconsiderblock, preciousblock), a job can need
    /// weights a miner already discarded (it keeps the last two).
    pub fn forget_models(&self) {
        for s in self.sessions.lock().expect("miner lock").values_mut() {
            s.have = Have::default();
        }
    }

    /// A session's `MSG_NEED`: it could not use the model (a coded update it could not apply, a failed download) or the
    /// bound sum it was sent, so the next job carries the whole one again.
    pub fn need(&self, id: u64, kind: u8) {
        if let Some(s) = self.sessions.lock().expect("miner lock").get_mut(&id) {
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
        let any = Session { writer: w(), lane: ANY_LANE, have: Have::default() };
        let pinned = Session { writer: w(), lane: 0, have: Have::default() };
        assert_eq!(MinerSet::lane_of(4, &any, 2, None), 0);
        assert_eq!(MinerSet::lane_of(4, &any, 2, Some(0)), 1);
        assert_eq!(MinerSet::lane_of(5, &any, 2, Some(0)), 1);
        assert_eq!(MinerSet::lane_of(3, &any, 4, Some(3)), 0);
        assert_eq!(MinerSet::lane_of(4, &pinned, 2, Some(0)), 0, "an asked-for lane stays");
        assert_eq!(MinerSet::lane_of(4, &any, 1, Some(0)), 0, "one lane: the rule does not apply");
    }
}
