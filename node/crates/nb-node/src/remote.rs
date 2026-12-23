//! `--remote-replay`: a full node whose replays run on remote verifiers. Every call of the replay interface
//! (`Evaluator`) is sent as a verification call on the work session that said `MSG_VERIFY_OK`; the service behind it
//! runs the call on GPU verifiers it picks, keeps only answers they agree on, and answers here. The node trusts that
//! session as it trusts its own GPU: the operator runs it. It is opened **apart from** the session that submits shares
//! and blocks: a submission makes the node replay through this backend, and the answer must be read by another session
//! thread than the one waiting.
//!
//! A refusal is confirmed by other verifiers on their second kernel path (`has_second_path`), and when two answers
//! disagree a larger quorum decides by majority (`tiebreaker`). A call waits for the verification session, is sent
//! again after a dropped session, and is retried until an answer passes its checks, unless the CPU fallback is on (the
//! default): then a call the remote verifiers cannot answer is checked on the CPU reference engine with exactly the
//! same result, so the node keeps following the heaviest chain while they are unavailable, and the next call tries
//! them first again. A dropped session or a service without GPU verifiers is not such a case at once: the service
//! says how many verifiers it has (`MSG_VERIFY_READY`, when the link comes up and when the count changes), and calls
//! wait for the link and a verifier to be back until `LINK_GRACE` after they went away (a restart of the service, a
//! miner reconnecting) before the CPU takes them: a CPU sum of a full round takes hours on a small server, the wait
//! seconds. Away for longer, or never there, a call goes to the CPU at once. A CPU sum standing in for them stops as
//! soon as they are back (`Evaluator::back`), and the sum goes to them again. The remote verifiers are this node's GPU, so `--remote-replay` excludes `--gpu`.

use std::collections::HashMap;
use std::io::Write;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use nb_pow::neuralhash::eval::{Bind, EvalError, Evaluator, Item, Outcome};
use nb_pow::neuralhash::{GradSum, State};
use nb_work::frames::frame;
use nb_work::verify::{CallKind, MSG_VCALL, VCall, VReply, unpack_sum};

use crate::miners::MinerWriter;

/// How long one try of a call waits for the remote answer before it is sent again: a block's list of thousands of shares,
/// replayed by miners that also mine half the time, then its sum sent back.
const CALL_TIMEOUT: Duration = Duration::from_secs(300);
/// The prefix of an error the remote verifiers answered (as against a missing session, a drop or a timeout).
const ANSWERED: &str = "remote replay: answered: ";

/// Between tries of a call, and while no verification session is attached.
const RETRY: Duration = Duration::from_secs(1);
/// How long a call waits for the verification link and a GPU verifier to be back before the CPU fallback takes it.
pub const LINK_GRACE: Duration = Duration::from_secs(120);
/// The error of a call whose session closed while it waited for the answer.
const CLOSED: &str = "remote replay: the verification session closed";
/// The error of a call sent while no verification session is attached.
const NO_SESSION: &str = "remote replay: no verification session";

/// A call's answer: the reply and the packed sum received before it.
type Answer = (VReply, Vec<u8>);

struct Pending {
    reply: Sender<Answer>,
    sum: Vec<u8>,
}

/// How many times a call is sent again after its verifiers said they lacked the call's model or bound sum (the node
/// sends the frames after each such answer) before the CPU fallback takes the call.
const NEED_TRIES: u64 = 4;

/// The remote replay backend and the verification session it uses.
#[derive(Default)]
pub struct RemoteReplay {
    /// No CPU fallback (`--no-cpu-fallback`): a call waits and is retried until the remote verifiers answer. By
    /// default a call they cannot answer (no session, a dropped session, no answer in `CALL_TIMEOUT`, or still no
    /// model after `NEED_TRIES`) returns an error, and the chain checks it on the CPU reference engine, with exactly
    /// the same result; the next call tries the remote verifiers first again.
    stall: std::sync::atomic::AtomicBool,
    /// Calls that went to the CPU fallback (tests and status).
    fell_back: std::sync::atomic::AtomicU64,
    endpoint: Mutex<Option<(u64, MinerWriter)>>,
    /// GPU verifiers the service says it has (`MSG_VERIFY_READY`): `None` before its first count (a service that
    /// sends none counts as ready while attached), `Some(0)` while no session is attached.
    ready: Mutex<Option<u32>>,
    /// Signalled when the session or the count changes (`wait_usable`).
    ready_cv: std::sync::Condvar,
    /// When the link or the last verifier went away (`None`: never usable since start): calls wait for them until
    /// `LINK_GRACE` after it.
    down_at: Mutex<Option<std::time::Instant>>,
    pending: Mutex<HashMap<u64, Pending>>,
    next: Mutex<u64>,
    /// Calls answered without an error (tests and status).
    answered: std::sync::atomic::AtomicU64,
    /// Frames of the models and sums calls name, for a verifier that lacks one (built once per model).
    frames: crate::miners::FramesCache,
}

static REMOTE: OnceLock<Arc<RemoteReplay>> = OnceLock::new();

/// The node's remote backend, created on first use (`--remote-replay`).
pub fn remote() -> Arc<RemoteReplay> {
    REMOTE.get_or_init(|| Arc::new(RemoteReplay::default())).clone()
}

/// The remote backend if the node uses one (the work service routes the verification frames to it).
pub fn active() -> Option<Arc<RemoteReplay>> {
    REMOTE.get().cloned()
}

impl RemoteReplay {
    /// Whether a call the remote verifiers cannot answer waits for them (`true`) or goes to the CPU fallback (`false`,
    /// the default).
    pub fn set_stall(&self, stall: bool) {
        self.stall.store(stall, std::sync::atomic::Ordering::Relaxed);
    }

    /// Calls that went to the CPU fallback so far.
    pub fn fell_back(&self) -> u64 {
        self.fell_back.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The verification session `session` can run calls (it sent `MSG_VERIFY_OK`).
    pub fn attach(&self, session: u64, writer: MinerWriter) {
        *self.endpoint.lock().expect("remote lock") = Some((session, writer));
        *self.ready.lock().expect("remote lock") = None;
        self.ready_cv.notify_all();
        crate::node::trace_work(&format!("remote replay: verification session {session} attached"));
    }

    /// The service's `MSG_VERIFY_READY`: it has `count` GPU verifiers now.
    pub fn set_ready(&self, session: u64, count: u32) {
        if !self.endpoint.lock().expect("remote lock").as_ref().is_some_and(|(s, _)| *s == session) {
            return;
        }
        let old = self.ready.lock().expect("remote lock").replace(count);
        if count == 0 && old != Some(0) {
            *self.down_at.lock().expect("remote lock") = Some(std::time::Instant::now());
        }
        self.ready_cv.notify_all();
        if old != Some(count) {
            crate::node::trace_work(&format!("remote replay: {count} GPU verifier(s) ready"));
        }
    }

    /// Whether calls can go to GPU verifiers now: a session is attached and its service has not said it has none.
    pub fn usable(&self) -> bool {
        self.attached() && *self.ready.lock().expect("remote lock") != Some(0)
    }

    /// Waits until `usable`, at most until `deadline`; whether it is.
    fn wait_usable(&self, deadline: std::time::Instant) -> bool {
        let mut ready = self.ready.lock().expect("remote lock");
        loop {
            if self.attached() && *ready != Some(0) {
                return true;
            }
            if nb_pow::neuralhash::eval::cancelled() {
                return false;
            }
            let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return false;
            };
            // Woken by attach / detach / a count; at most every RETRY to see a session attached meanwhile.
            ready = self.ready_cv.wait_timeout(ready, left.min(RETRY)).expect("remote lock").0;
        }
    }

    /// Session `session` ended: if it was the verification session, every call waiting on it fails now.
    pub fn detach(&self, session: u64) {
        let mut e = self.endpoint.lock().expect("remote lock");
        if e.as_ref().is_some_and(|(s, _)| *s == session) {
            *e = None;
            self.pending.lock().expect("remote lock").clear();
            drop(e);
            *self.ready.lock().expect("remote lock") = Some(0);
            *self.down_at.lock().expect("remote lock") = Some(std::time::Instant::now());
            self.ready_cv.notify_all();
        }
    }

    /// Whether the verification session is attached now.
    pub fn attached(&self) -> bool {
        self.endpoint.lock().expect("remote lock").is_some()
    }

    /// Calls sent and not yet answered (diagnostics).
    pub fn pending(&self) -> usize {
        self.pending.lock().expect("remote lock").len()
    }

    /// Calls answered without an error so far.
    pub fn answered(&self) -> u64 {
        self.answered.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A `MSG_VSUM` chunk of call `id`.
    pub fn sum_chunk(&self, id: u64, bytes: &[u8]) {
        if let Some(p) = self.pending.lock().expect("remote lock").get_mut(&id) {
            p.sum.extend_from_slice(bytes);
        }
    }

    /// The `MSG_VREPLY` of a call: hands it, with the sum received before it, to the waiting caller.
    pub fn reply(&self, r: VReply) {
        if r.error.is_none() {
            self.answered.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(p) = self.pending.lock().expect("remote lock").remove(&r.id) {
            let _ = p.reply.send((r, p.sum));
        }
    }

    /// One call on `state` (named `weights_id`), with its sum unpacked when `want_sum`. Retried until it succeeds when
    /// the fallback is off; otherwise an error after the first failure the remote verifiers cannot recover from (the
    /// chain then checks the call on the CPU reference engine).
    #[allow(clippy::too_many_arguments)]
    fn call(
        &self,
        kind: CallKind,
        sign: i8,
        round: [u8; 32],
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
        want_sum: bool,
    ) -> Result<(Vec<Outcome>, Option<GradSum>), EvalError> {
        let mut tries = 0u64;
        let mut needs = 0u64;
        // Set at the first failure for want of the link or a verifier: when the wait for them ends (`None`: no wait).
        let mut grace: Option<Option<std::time::Instant>> = None;
        loop {
            // Work no longer wanted (a commitment for a tip that is gone): stop.
            if nb_pow::neuralhash::eval::cancelled() {
                return Err(EvalError(nb_pow::neuralhash::eval::CANCELLED.into()));
            }
            let r = self
                .try_once(kind, sign, round, state, weights_id, items, bind)
                .and_then(|(out, bytes)| Ok((out, want_sum.then(|| Self::sum_of(state, &bytes)).transpose()?)));
            match r {
                Ok(x) => return Ok(x),
                // A running sum the answerer does not hold (it joined after the round began): no point waiting. The
                // caller replays the list afresh (`add_to_sum`, still on the remote verifiers), as for a device.
                Err(e)
                    if matches!(kind, CallKind::ResidentAdd | CallKind::ResidentList)
                        && e.0.starts_with(ANSWERED)
                        && nb_work::verify::parse_need(&e.0[ANSWERED.len()..]).is_none() =>
                {
                    return Err(e);
                }
                Err(e) => {
                    tries += 1;
                    let stall = self.stall.load(std::sync::atomic::Ordering::Relaxed);
                    // A verifier that lacked the model or sum was sent the frames by `try_once`: worth a few more tries.
                    let need =
                        e.0.starts_with(ANSWERED) && nb_work::verify::parse_need(&e.0[ANSWERED.len()..]).is_some();
                    if need {
                        needs += 1;
                    }
                    // No link, a link that closed, or a service without GPU verifiers: wait for them to be back (a
                    // restart of the service, a miner reconnecting) rather than check on the CPU at once.
                    if !stall
                        && !need
                        && Self::link_down(&e.0)
                        && let Some(until) = *grace.get_or_insert_with(|| self.grace_end())
                    {
                        if tries == 1 {
                            crate::node::trace_work(&format!(
                                "remote replay: {}: waiting up to {} s for a GPU verifier",
                                e.0,
                                LINK_GRACE.as_secs()
                            ));
                        }
                        if self.wait_usable(until) {
                            // Back (or a count of at least one): give a service that was just restarted its verifiers'
                            // reconnection before the call goes out again.
                            std::thread::sleep(RETRY);
                            continue;
                        }
                    }
                    if !stall && (!need || needs >= NEED_TRIES) {
                        self.fell_back.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::node::trace_work(&format!("remote replay: {}: checked on the CPU instead", e.0));
                        return Err(e);
                    }
                    if tries == 1 || tries.is_multiple_of(60) {
                        crate::node::trace_work(&format!(
                            "remote replay: {} (try {tries}, waiting for the remote verifiers)",
                            e.0
                        ));
                    }
                    std::thread::sleep(RETRY);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_once(
        &self,
        kind: CallKind,
        sign: i8,
        round: [u8; 32],
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<(Vec<Outcome>, Vec<u8>), EvalError> {
        let writer = self
            .endpoint
            .lock()
            .expect("remote lock")
            .as_ref()
            .map(|(_, w)| w.clone())
            .ok_or_else(|| EvalError(NO_SESSION.into()))?;
        let id = {
            let mut n = self.next.lock().expect("remote lock");
            *n += 1;
            *n
        };
        let (tx, rx): (Sender<Answer>, Receiver<Answer>) = channel();
        self.pending.lock().expect("remote lock").insert(id, Pending { reply: tx, sum: Vec::new() });
        let call = VCall {
            id,
            kind,
            sign,
            round,
            weights_id: *weights_id,
            bind_level: bind.level,
            bind_root: bind.sum.root(),
            flags: 0,
            items: items.iter().map(|it| (it.key, it.lane as u16, it.dataset.id())).collect(),
        };
        let sent = writer.lock().map_err(|_| EvalError("remote replay: writer".into())).and_then(|mut w| {
            w.write_all(&frame(MSG_VCALL, &call.encode())).map_err(|e| EvalError(format!("remote replay: send: {e}")))
        });
        if let Err(e) = sent {
            self.pending.lock().expect("remote lock").remove(&id);
            return Err(e);
        }
        let (reply, sum) = rx.recv_timeout(CALL_TIMEOUT).map_err(|e| {
            self.pending.lock().expect("remote lock").remove(&id);
            match e {
                // `detach` dropped the waiting call: the link closed (a restart of the service).
                std::sync::mpsc::RecvTimeoutError::Disconnected => EvalError(CLOSED.into()),
                std::sync::mpsc::RecvTimeoutError::Timeout => EvalError("remote replay: no answer in time".into()),
            }
        })?;
        if let Some(why) = reply.error {
            // The verifier lacks the call's model or sum: send it the frames; the retry then runs.
            // Built from the call's own model and sum (never under the node's lock, which a waiting check may hold).
            if let Some((kind, id)) = nb_work::verify::parse_need(&why) {
                let frames = if kind == nb_work::frames::SEED_MODEL && id == *weights_id {
                    Some(self.frames.model(state, id))
                } else if kind == nb_work::frames::SEED_BIND && id == bind.sum.root() {
                    Some(self.frames.bind(bind.sum, id))
                } else {
                    None
                };
                if let Some(f) = frames {
                    let _ = writer.lock().map(|mut w| w.write_all(&f));
                }
            }
            return Err(EvalError(format!("{ANSWERED}{why}")));
        }
        if reply.outcomes.len() != items.len() {
            return Err(EvalError("remote replay: wrong number of outcomes".into()));
        }
        if reply.sum_len as usize != sum.len() {
            return Err(EvalError("remote replay: the sum is incomplete".into()));
        }
        if reply.sum_hash != [0; 32] && *blake3::hash(&sum).as_bytes() != reply.sum_hash {
            return Err(EvalError("remote replay: the sum does not match its hash".into()));
        }
        let outcomes = reply.outcomes.into_iter().map(|(ticket, hmax)| Outcome { ticket, hmax }).collect();
        Ok((outcomes, sum))
    }

    /// Until when calls wait for the link and a verifier: `LINK_GRACE` after they went away; `None` when they were
    /// never there or that time has passed (the CPU takes calls at once).
    fn grace_end(&self) -> Option<std::time::Instant> {
        let end = (*self.down_at.lock().expect("remote lock"))? + LINK_GRACE;
        (end > std::time::Instant::now()).then_some(end)
    }

    /// Whether a call's error is for want of the link or a GPU verifier (not an answer about the call itself).
    fn link_down(e: &str) -> bool {
        e.starts_with(NO_SESSION)
            || e.starts_with(CLOSED)
            || (e.starts_with(ANSWERED) && (e.contains("(0 GPU miners)") || e.contains("no GPU verifier")))
    }

    fn sum_of(state: &State, bytes: &[u8]) -> Result<GradSum, EvalError> {
        let max: usize = state.profile().tensors().iter().map(|t| t.len()).sum();
        unpack_sum(bytes, max).map_err(|e| EvalError(format!("remote replay: {e}")))
    }
}

impl RemoteReplay {
    fn tickets_of(
        &self,
        kind: CallKind,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Ok(self.call(kind, 1, [0; 32], state, weights_id, items, bind, false)?.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn sum_of_kind(
        &self,
        kind: CallKind,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        let (outcomes, part) = self.call(kind, sign, [0; 32], state, weights_id, items, bind, true)?;
        let part = part.expect("a sum was asked for");
        if sign > 0 {
            sum.merge(&part)
        } else {
            sum.merge_neg(&part)
        }
        Ok(outcomes)
    }
}

impl Evaluator for RemoteReplay {
    fn tickets(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.tickets_of(CallKind::Tickets, state, weights_id, items, bind)
    }

    fn add_to_sum(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.sum_of_kind(CallKind::AddToSum, state, weights_id, items, sign, bind, sum)
    }

    /// Always: a call the remote verifiers cannot answer waits for them, or with the CPU fallback (the default) returns
    /// an error so the chain checks it on the reference engine; the backend itself is never taken out of service.
    fn in_service(&self) -> bool {
        true
    }

    fn is_remote(&self) -> bool {
        true
    }

    fn back(&self) -> bool {
        self.usable()
    }

    fn report_mismatch(&self, why: &str) {
        crate::node::trace_work(&format!("remote replay: two answers disagreed ({why}); a larger quorum decides"));
    }

    /// The second path: other miners than the first answer's, on their GPUs' other kernel path (the service picks them).
    fn has_second_path(&self) -> bool {
        true
    }

    fn tickets_second(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.tickets_of(CallKind::TicketsSecond, state, weights_id, items, bind)
    }

    fn add_to_sum_second(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.sum_of_kind(CallKind::AddToSumSecond, state, weights_id, items, sign, bind, sum)
    }

    /// When the two paths disagree, a larger quorum of remote verifiers decides by majority (the reference engine only
    /// when they cannot answer and the CPU fallback is on).
    fn tiebreaker(&self) -> Option<Arc<dyn Evaluator>> {
        Some(Arc::new(Tiebreak(remote())))
    }

    // Running sums per round live with the replay service (kept on committees of its verifiers): each committee's members keep the
    // sum of their slice of the round's shares on their GPUs; a block's list is reconciled there.
    fn has_resident_sums(&self) -> bool {
        true
    }

    fn resident_add(
        &self,
        round: &[u8; 32],
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Ok(self.call(CallKind::ResidentAdd, 1, *round, state, weights_id, items, bind, false)?.0)
    }

    fn resident_list(
        &self,
        round: &[u8; 32],
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<(GradSum, Vec<Outcome>), EvalError> {
        let (outcomes, sum) = self.call(CallKind::ResidentList, 1, *round, state, weights_id, items, bind, true)?;
        let mut sum = sum.expect("a sum was asked for");
        // As the node's own reconciliation ends (eval::reconcile): `hmax` from the listed attempts, the tensors of the
        // listed lanes only. The committees' parts are each reconciled or replayed afresh; this makes the whole exact.
        if sum.count() != items.len() {
            return Err(EvalError(format!(
                "remote replay: the sum holds {} attempts, the list {}",
                sum.count(),
                items.len()
            )));
        }
        sum.set_hmax(outcomes.iter().map(|o| o.hmax).max().unwrap_or(0));
        let lanes: std::collections::BTreeSet<usize> = items.iter().map(|it| it.lane).collect();
        let tensors = state.profile().tensors();
        sum.retain_tensors(|i| tensors[i].lane.is_none_or(|l| lanes.contains(&l)));
        Ok((sum, outcomes))
    }
}

/// The decider of a remote-replay node: every call answered by a larger quorum of remote verifiers, by majority. It
/// is final, as the reference engine is for a device: its refusals need no confirmation.
pub struct Tiebreak(pub Arc<RemoteReplay>);

impl Evaluator for Tiebreak {
    fn tickets(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.0.tickets_of(CallKind::TicketsTiebreak, state, weights_id, items, bind)
    }

    fn add_to_sum(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.0.sum_of_kind(CallKind::AddToSumTiebreak, state, weights_id, items, sign, bind, sum)
    }

    fn is_reference(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn writer() -> MinerWriter {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let s = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        Arc::new(Mutex::new(s))
    }

    #[test]
    fn calls_wait_for_verifiers_that_went_away_and_never_for_ones_that_were_never_there() {
        // Never attached: no grace, the CPU takes calls at once.
        let r = RemoteReplay::default();
        assert!(!r.usable());
        assert_eq!(r.grace_end(), None, "never there: no wait");

        // Attached and ready, then the service restarts (the session closes): calls wait for it.
        r.attach(1, writer());
        r.set_ready(1, 1);
        assert!(r.usable());
        r.detach(1);
        assert!(!r.usable());
        let end = r.grace_end().expect("went away just now: calls wait");
        assert!(end > std::time::Instant::now() + LINK_GRACE - Duration::from_secs(5));

        // The service is back with no verifier yet, then one reconnects: the waiting call goes on.
        let r = Arc::new(r);
        let r2 = r.clone();
        let back = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            r2.attach(2, writer());
            r2.set_ready(2, 0);
            std::thread::sleep(Duration::from_millis(300));
            r2.set_ready(2, 1);
        });
        let t = std::time::Instant::now();
        assert!(r.wait_usable(end), "the verifier came back within the grace");
        assert!(t.elapsed() >= Duration::from_millis(550), "a service without verifiers is not usable");
        back.join().unwrap();
        assert!(r.back(), "a CPU sum standing in stops now");

        // A count of zero for longer than the grace: calls go to the CPU at once again.
        r.set_ready(2, 0);
        *r.down_at.lock().unwrap() = Some(std::time::Instant::now() - LINK_GRACE - Duration::from_secs(1));
        assert_eq!(r.grace_end(), None, "away for longer than the grace: no wait");
        assert!(!r.wait_usable(std::time::Instant::now() + Duration::from_millis(50)));
    }

    #[test]
    fn a_count_from_another_session_is_ignored() {
        // Only the verification session speaks for the verifiers: a miner's session sending VerifyReady (a spoof that
        // would make the node wait for verifiers that do not exist, or skip the wait) changes nothing.
        let r = RemoteReplay::default();
        r.attach(7, writer());
        r.set_ready(7, 0);
        assert!(!r.usable());
        r.set_ready(8, 5);
        assert!(!r.usable(), "a count from session 8 is not the verification session's");
        r.set_ready(7, 1);
        assert!(r.usable());
        r.set_ready(8, 0);
        assert!(r.usable(), "nor can another session take the verifiers away");
    }

    #[test]
    fn the_link_state_never_deadlocks_under_concurrent_changes() {
        // attach / detach / counts / waits from many threads at once, as a remote replay service restarting while calls wait: every
        // thread finishes (the locks are always taken endpoint before ready, never held across a wait on the other).
        let r = Arc::new(RemoteReplay::default());
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let w = writer();
        let mut handles = Vec::new();
        for t in 0..4u64 {
            let (r, stop, w) = (r.clone(), stop.clone(), w.clone());
            handles.push(std::thread::spawn(move || {
                let mut i = 0u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let session = t * 1_000_000 + i;
                    r.attach(session, w.clone());
                    r.set_ready(session, (i % 3) as u32);
                    let _ = r.usable();
                    r.detach(session);
                    i += 1;
                }
            }));
        }
        for _ in 0..4 {
            let (r, stop) = (r.clone(), stop.clone());
            handles.push(std::thread::spawn(move || {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let _ = r.wait_usable(std::time::Instant::now() + Duration::from_millis(20));
                    let _ = r.grace_end();
                    let _ = r.back();
                }
            }));
        }
        std::thread::sleep(Duration::from_secs(2));
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        for h in handles {
            while !h.is_finished() {
                assert!(std::time::Instant::now() < deadline, "a thread is stuck: a lock cycle");
                std::thread::sleep(Duration::from_millis(10));
            }
            h.join().unwrap();
        }
    }

    #[test]
    fn a_link_error_is_told_apart_from_an_answer_about_the_call() {
        assert!(RemoteReplay::link_down(NO_SESSION));
        assert!(RemoteReplay::link_down(CLOSED));
        assert!(RemoteReplay::link_down(&format!("{ANSWERED}call 11 not answered in 240s (0 GPU miners)")));
        assert!(!RemoteReplay::link_down(&format!("{ANSWERED}need 1 00")));
        assert!(!RemoteReplay::link_down("remote replay: no answer in time"));
    }
}
