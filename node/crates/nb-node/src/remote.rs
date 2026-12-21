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
//! them first again. The remote verifiers are this node's GPU, so `--remote-replay` excludes `--gpu`.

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
        crate::node::trace_work(&format!("remote replay: verification session {session} attached"));
    }

    /// Session `session` ended: if it was the verification session, every call waiting on it fails now.
    pub fn detach(&self, session: u64) {
        let mut e = self.endpoint.lock().expect("remote lock");
        if e.as_ref().is_some_and(|(s, _)| *s == session) {
            *e = None;
            self.pending.lock().expect("remote lock").clear();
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
        loop {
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
            .ok_or_else(|| EvalError("remote replay: no verification session".into()))?;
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
        let (reply, sum) = rx.recv_timeout(CALL_TIMEOUT).map_err(|_| {
            self.pending.lock().expect("remote lock").remove(&id);
            EvalError("remote replay: no answer in time".into())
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
