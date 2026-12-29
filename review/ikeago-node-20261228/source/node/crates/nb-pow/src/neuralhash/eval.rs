//! Attempt evaluation for validation and relay, behind one interface so that a device backend (CUDA, Metal) can
//! replace the C reference. The rules call only this trait; every implementation must give the C reference's results
//! bit for bit (ticket, digest, `hmax`, clipped gradients). A device backend self-tests against the reference at
//! start-up, falls back to the reference on any device error, and nothing is accepted on a device result alone that
//! the reference would reject (hard rule 2 of the project).
//!
//! Shape (agreed for the GPU replay work):
//! - `tickets`: a batch of attempts without keeping gradients: relay-time share checks and a block's own attempt.
//! - `add_to_sum`: a batch whose gradients go into a round's running sum, with sign +1 (shares as they are relayed or
//!   listed) or −1 (reconciling: subtracting the replays of shares a block left out). The sum is the host
//!   [`GradSum`]; a backend that keeps a device copy brings it up to date in `read_sum` before the caller reads it.
//! - Every call names the state by its `weights_id` (a backend keeps one resident model per id), carries each item's
//!   lane file as an `Arc<Dataset>` (kept resident per id), and the binding: level and bound sum `Σ*`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::bind::BoundSum;
use super::{Dataset, GradSum, Profile, State};

/// One attempt to evaluate: its key, lane and the lane's file.
#[derive(Clone)]
pub struct Item {
    pub key: [u8; 32],
    pub lane: usize,
    pub dataset: Arc<Dataset>,
}

/// The binding of a batch: `VERIFY_BIND` at the attempts' height (0, 1 or 2) and the bound sum `Σ*` of their tip.
#[derive(Clone, Copy)]
pub struct Bind<'a> {
    pub level: u8,
    pub sum: &'a BoundSum,
}

/// What an attempt reports besides its gradients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub ticket: [u8; 32],
    pub hmax: i64,
}

/// A backend failure. The caller falls back to the reference; it never accepts or rejects on it.
#[derive(Debug)]
pub struct EvalError(pub String);

pub trait Evaluator: Send + Sync {
    /// The outcomes of `items` on `state` (named `weights_id`), in order.
    fn tickets(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError>;

    /// The same, adding (`sign` = 1) or subtracting (`sign` = −1) each attempt's clipped gradients into `sum`.
    fn add_to_sum(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError>;

    /// Brings `sum` up to date when the backend accumulates elsewhere (a device copy). The reference adds in place.
    fn read_sum(&self, _sum: &mut GradSum) -> Result<(), EvalError> {
        Ok(())
    }

    /// Whether calls would go to this backend's own engine now after it was unavailable (remote verifiers attached and
    /// ready again): a CPU sum standing in for it stops (`with_preempt`).
    fn back(&self) -> bool {
        false
    }

    /// Whether this backend runs its calls on remote verifiers that attach after the node starts (a node then checks
    /// its stored blocks once they are there, not on the CPU while it opens).
    fn is_remote(&self) -> bool {
        false
    }

    /// Whether this backend is the reference itself (its refusals need no confirmation).
    fn is_reference(&self) -> bool {
        false
    }

    /// Whether the backend answers at all: false for a device taken out of service (an audit or a confirmation
    /// disagreed, or a device error), whose every call then fails and whose callers use the reference engine. A
    /// refusal made while the backend is out of service is the reference engine's own and needs no confirmation.
    fn in_service(&self) -> bool {
        true
    }

    /// The reference disagreed with a result of this backend: a device takes itself out of service (every call then
    /// returns an error and the caller uses the reference). `why` is for the log.
    fn report_mismatch(&self, _why: &str) {}

    /// Brings a device out of service forward to a self-test now ("switch to GPU", the node's `gpuretest` RPC), so it
    /// returns to service without waiting out `RETEST_EVERY`. Default: no-op (the reference and non-device backends).
    fn request_retest(&self) {}

    /// Whether the backend has a second, independent implementation of the attempt (a device's other kernel path,
    /// tensor cores against dp4a) for `tickets_second` and `add_to_sum_second`.
    fn has_second_path(&self) -> bool {
        false
    }

    /// `tickets` on the second path.
    fn tickets_second(
        &self,
        _state: &State,
        _weights_id: &[u8; 32],
        _items: &[Item],
        _bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Err(EvalError("no second path".into()))
    }

    /// `add_to_sum` on the second path.
    fn add_to_sum_second(
        &self,
        _state: &State,
        _weights_id: &[u8; 32],
        _items: &[Item],
        _sign: i8,
        _bind: Bind,
        _sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        Err(EvalError("no second path".into()))
    }

    /// What decides when this backend's two paths disagree, or when a refusal resting on it must be confirmed and it has
    /// no second path: `None` for a device (the reference engine decides, hard rule 2); a pool's remote backend gives
    /// a larger quorum of other miners, so such a node never runs the reference.
    fn tiebreaker(&self) -> Option<Arc<dyn Evaluator>> {
        None
    }

    /// Whether the backend keeps resident running sums per round (`resident_add`, `resident_list`; the node rules).
    fn has_resident_sums(&self) -> bool {
        false
    }

    /// Relay-time replay into the resident running sum of round `round` (the parent id of the round's share headers),
    /// whose attempts run on `state` (named `weights_id`) with binding `bind`: each item's gradients are added on the
    /// backend and not read back. A round held for another state is started again. The outcomes, in order. An error
    /// drops the round's sum (the caller then replays the list in full when a block lists it).
    fn resident_add(
        &self,
        _round: &[u8; 32],
        _state: &State,
        _weights_id: &[u8; 32],
        _items: &[Item],
        _bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Err(EvalError("no resident sums".into()))
    }

    /// The gradient sum of exactly `items` (a block's list, in list order) of round `round` and their outcomes,
    /// reconciled from the round's resident sum by `reconcile`: the listed items not in it are replayed and added, the
    /// items in it that are not listed are replayed and subtracted, and the result is read once. `Err` when the backend
    /// holds no resident sum of that round and state (the caller replays the list in full).
    fn resident_list(
        &self,
        _round: &[u8; 32],
        _state: &State,
        _weights_id: &[u8; 32],
        _items: &[Item],
        _bind: Bind,
    ) -> Result<(GradSum, Vec<Outcome>), EvalError> {
        Err(EvalError("no resident sums".into()))
    }
}

/// What a backend keeps about one round's resident running sum: the state it runs on, and the attempts the sum holds
/// now, by key, with their items and outcomes (the node rules).
#[derive(Clone, Default)]
pub struct RoundBook {
    pub round: [u8; 32],
    pub weights_id: [u8; 32],
    pub held: BTreeMap<[u8; 32], (Item, Outcome)>,
}

impl RoundBook {
    pub fn new(round: [u8; 32], weights_id: [u8; 32]) -> RoundBook {
        RoundBook { round, weights_id, held: BTreeMap::new() }
    }

    /// Notes attempts added to the sum with their outcomes.
    pub fn added(&mut self, items: &[Item], outcomes: &[Outcome]) {
        for (it, o) in items.iter().zip(outcomes) {
            self.held.insert(it.key, (it.clone(), *o));
        }
    }
}

/// Items in runs of one lane (a device evaluates a run of one lane file per launch sequence), keys in order.
fn by_lane(mut items: Vec<Item>) -> Vec<Item> {
    items.sort_by_key(|a| (a.lane, a.key));
    items
}

/// Reconciles a round's resident sum with a block's exact list `items` (the node rules, the exactness rules):
///
/// 1. `apply(sub, -1)` replays the attempts the sum holds that are not listed and subtracts them; `apply(add, 1)`
///    replays the listed attempts it does not hold and adds them. `read()` then reads the sum once.
/// 2. `hmax` is the largest of the listed attempts' own values (relay-time or just replayed): subtraction cannot lower
///    the backend's.
/// 3. A lane expert tensor whose lane lists no attempt is absent from the sum, not an all-zero entry: the step must see
///    it untouched (momentum and `u_last` unchanged).
/// 4. The count is the list's length.
///
/// The result equals the sum of a from-scratch replay of exactly `items` (the same attempts, the same integers summed
/// in another order). Afterwards the sum holds exactly `items`, so a competing list of the same round reconciles from
/// there. On an error the caller must drop the round (its sum and `book` may disagree).
pub fn reconcile(
    book: &mut RoundBook,
    profile: &Profile,
    items: &[Item],
    mut apply: impl FnMut(&[Item], i8) -> Result<Vec<Outcome>, EvalError>,
    read: impl FnOnce() -> Result<GradSum, EvalError>,
) -> Result<(GradSum, Vec<Outcome>), EvalError> {
    let listed: BTreeSet<[u8; 32]> = items.iter().map(|it| it.key).collect();
    if listed.len() != items.len() {
        return Err(EvalError("a list with a repeated attempt".into()));
    }
    let sub =
        by_lane(book.held.values().filter(|(it, _)| !listed.contains(&it.key)).map(|(it, _)| it.clone()).collect());
    let add = by_lane(items.iter().filter(|it| !book.held.contains_key(&it.key)).cloned().collect());
    if !sub.is_empty() {
        apply(&sub, -1)?;
        for it in &sub {
            book.held.remove(&it.key);
        }
    }
    if !add.is_empty() {
        let out = apply(&add, 1)?;
        if out.len() != add.len() {
            return Err(EvalError("the backend returned another number of outcomes".into()));
        }
        book.added(&add, &out);
    }
    let mut sum = read()?;
    let outcomes: Vec<Outcome> = items
        .iter()
        .map(|it| book.held.get(&it.key).map(|(_, o)| *o))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| EvalError("a listed attempt is not in the sum".into()))?;
    if sum.count() != items.len() {
        return Err(EvalError(format!("the sum holds {} attempts, the list {}", sum.count(), items.len())));
    }
    sum.set_hmax(outcomes.iter().map(|o| o.hmax).max().unwrap_or(0));
    let lanes: BTreeSet<usize> = items.iter().map(|it| it.lane).collect();
    let tensors = profile.tensors();
    sum.retain_tensors(|i| tensors[i].lane.is_none_or(|l| lanes.contains(&l)));
    Ok((sum, outcomes))
}

/// Resident running sums kept on the host around any evaluator (its `add_to_sum`), two rounds at a time: the same
/// bookkeeping and reconciliation as a device's resident sums, for tests and for nodes without a device (it costs one
/// host sum per round: about 1.7 GB at S6).
pub struct HostResident {
    pub inner: Arc<dyn Evaluator>,
    rounds: std::sync::Mutex<std::collections::VecDeque<(RoundBook, GradSum)>>,
    /// Attempts evaluated through `resident_add` and the reconciliation (for tests).
    pub replayed: std::sync::atomic::AtomicUsize,
}

/// A device's resident running sums with a host fallback: the device keeps them while it has room (its own
/// `resident_add` / `resident_list`); once it turns them off (its model and the sums do not fit side by side, e.g. a
/// miner shares the card), they are kept on the host around the same device (`HostResident`: each batch's gradient
/// sum is computed on the device and added to a host sum), so a block's list is still summed while its round runs and
/// its commitment is ready in seconds (the node rules, minimum share list). A round that moves from the device to the
/// host mid-way is reconciled at list time like any other (the listed shares the host sum lacks are replayed then).
pub struct HostFallback {
    device: Arc<dyn Evaluator>,
    host: HostResident,
}

impl HostFallback {
    pub fn new(device: Arc<dyn Evaluator>) -> HostFallback {
        HostFallback { host: HostResident::new(device.clone()), device }
    }

    /// Whether the sums are on the host now.
    pub fn on_host(&self) -> bool {
        !self.device.has_resident_sums()
    }

    /// Attempts the host sums evaluated (tests).
    pub fn host_replayed(&self) -> usize {
        self.host.replayed.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Evaluator for HostFallback {
    fn tickets(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.device.tickets(state, weights_id, items, bind)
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
        self.device.add_to_sum(state, weights_id, items, sign, bind, sum)
    }

    fn read_sum(&self, sum: &mut GradSum) -> Result<(), EvalError> {
        self.device.read_sum(sum)
    }

    fn is_reference(&self) -> bool {
        self.device.is_reference()
    }

    fn in_service(&self) -> bool {
        self.device.in_service()
    }

    fn report_mismatch(&self, why: &str) {
        self.device.report_mismatch(why)
    }

    fn request_retest(&self) {
        self.device.request_retest()
    }

    fn has_second_path(&self) -> bool {
        self.device.has_second_path()
    }

    fn tickets_second(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.device.tickets_second(state, weights_id, items, bind)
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
        self.device.add_to_sum_second(state, weights_id, items, sign, bind, sum)
    }

    fn tiebreaker(&self) -> Option<Arc<dyn Evaluator>> {
        self.device.tiebreaker()
    }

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
        if self.device.has_resident_sums() {
            match self.device.resident_add(round, state, weights_id, items, bind) {
                Ok(out) => return Ok(out),
                // A real error of a device that still keeps sums: the caller replays the list in full.
                Err(e) if self.device.has_resident_sums() => return Err(e),
                // The device turned its sums off on this call: the host takes over from here.
                Err(_) => {}
            }
        }
        self.host.resident_add(round, state, weights_id, items, bind)
    }

    fn resident_list(
        &self,
        round: &[u8; 32],
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<(GradSum, Vec<Outcome>), EvalError> {
        if self.device.has_resident_sums() {
            return self.device.resident_list(round, state, weights_id, items, bind);
        }
        self.host.resident_list(round, state, weights_id, items, bind)
    }
}

/// Rounds a backend keeps resident sums of (the two live rounds: the tip's and its parent's).
pub const RESIDENT_ROUNDS: usize = 2;

impl HostResident {
    pub fn new(inner: Arc<dyn Evaluator>) -> HostResident {
        HostResident { inner, rounds: Default::default(), replayed: Default::default() }
    }
}

impl Evaluator for HostResident {
    fn tickets(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.inner.tickets(state, weights_id, items, bind)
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
        self.inner.add_to_sum(state, weights_id, items, sign, bind, sum)
    }

    fn is_reference(&self) -> bool {
        self.inner.is_reference()
    }

    fn in_service(&self) -> bool {
        self.inner.in_service()
    }

    fn report_mismatch(&self, why: &str) {
        self.inner.report_mismatch(why)
    }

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
        use std::sync::atomic::Ordering;
        let mut rounds = self.rounds.lock().map_err(|_| EvalError("lock".into()))?;
        let at = match rounds.iter().position(|(b, _)| b.round == *round && b.weights_id == *weights_id) {
            Some(at) => at,
            None => {
                rounds.retain(|(b, _)| b.round != *round);
                rounds.push_back((RoundBook::new(*round, *weights_id), GradSum::new(state.profile())));
                while rounds.len() > RESIDENT_ROUNDS {
                    rounds.pop_front();
                }
                rounds.len() - 1
            }
        };
        let fresh: Vec<Item> = items.iter().filter(|it| !rounds[at].0.held.contains_key(&it.key)).cloned().collect();
        let (book, sum) = &mut rounds[at];
        let out = match self.inner.add_to_sum(state, weights_id, &fresh, 1, bind, sum) {
            Ok(o) => o,
            Err(e) => {
                let r = *round;
                rounds.retain(|(b, _)| b.round != r);
                return Err(e);
            }
        };
        self.replayed.fetch_add(fresh.len(), Ordering::Relaxed);
        book.added(&fresh, &out);
        Ok(items.iter().map(|it| book.held.get(&it.key).map(|(_, o)| *o).expect("held")).collect())
    }

    fn resident_list(
        &self,
        round: &[u8; 32],
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<(GradSum, Vec<Outcome>), EvalError> {
        use std::sync::atomic::Ordering;
        let mut rounds = self.rounds.lock().map_err(|_| EvalError("lock".into()))?;
        let at = rounds
            .iter()
            .position(|(b, _)| b.round == *round && b.weights_id == *weights_id)
            .ok_or_else(|| EvalError("no resident sum of this round".into()))?;
        let (book, stored) = &mut rounds[at];
        let cell = std::cell::RefCell::new(std::mem::take(stored));
        let r = reconcile(
            book,
            state.profile(),
            items,
            |its, sign| {
                self.replayed.fetch_add(its.len(), Ordering::Relaxed);
                self.inner.add_to_sum(state, weights_id, its, sign, bind, &mut cell.borrow_mut())
            },
            || Ok(cell.borrow().clone()),
        );
        *stored = cell.into_inner();
        if r.is_err() {
            let r0 = *round;
            rounds.retain(|(b, _)| b.round != r0);
        }
        r
    }
}

/// The second path of a backend as an evaluator of its own (`Evaluator::tickets_second`, `add_to_sum_second`): what
/// confirms a refusal of a whole share list without the CPU.
pub struct SecondPath(pub Arc<dyn Evaluator>);

impl Evaluator for SecondPath {
    fn tickets(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.0.tickets_second(state, weights_id, items, bind)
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
        self.0.add_to_sum_second(state, weights_id, items, sign, bind, sum)
    }

    fn in_service(&self) -> bool {
        self.0.in_service()
    }
}

/// The engine that confirms a refusal resting on a device result (hard rule 2): the self-tested fast CPU engine
/// (`pow/cpu`, a copy of the C reference generated by the build script, used only after its path reproduced the
/// reference in full, `crate::cpu::engine`), or the C reference itself when no CPU path passed.
pub struct ReferenceEngine;

/// One CPU batch at a time, process-wide. Each batch holds model-sized buffers (the attempt's gradients and a sum), and
/// when a remote or device evaluator stops answering every waiting call falls back here at once: run side by side they
/// took a node from 6 GB to its memory limit within a minute (a testnet node, 20 calls), with no gain on a few cores.
/// A first-come, first-served gate: `(next ticket, ticket served)`. A plain mutex is not fair: a thread that releases it
/// and asks again at once usually gets it back, so a long call that gives it up between chunks still starved a short
/// one. With tickets, turns go strictly in order and a long call's next chunk queues behind whoever waits.
static CPU_GATE: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) =
    (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// Batches running on the CPU engine now, and the most seen at once (tests).
static CPU_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static CPU_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A turn of the CPU gate (one chunk of attempts); the next ticket is served when it is dropped, a panic included.
struct CpuTurn;

impl CpuTurn {
    fn take() -> CpuTurn {
        use std::sync::atomic::Ordering;
        let (lock, cv) = &CPU_GATE;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = g.0;
        g.0 += 1;
        while g.1 != ticket {
            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        drop(g);
        let now = CPU_ACTIVE.fetch_add(1, Ordering::SeqCst) + 1;
        CPU_PEAK.fetch_max(now, Ordering::SeqCst);
        CpuTurn
    }
}

impl Drop for CpuTurn {
    fn drop(&mut self) {
        CPU_ACTIVE.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        let (lock, cv) = &CPU_GATE;
        lock.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
        cv.notify_all();
    }
}

/// The most CPU-engine batches that ran at once in this process (1 with the gate).
pub fn cpu_peak() -> usize {
    CPU_PEAK.load(std::sync::atomic::Ordering::SeqCst)
}

thread_local! {
    /// The cancel token of the work this thread runs (`set_cancel`).
    static CANCEL: std::cell::RefCell<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>> =
        const { std::cell::RefCell::new(None) };
}

/// The error of a call whose work was cancelled (`set_cancel`).
pub const CANCELLED: &str = "cancelled: the work is no longer wanted";

/// Sets the cancel token of the calls this thread makes from now on (`None`: none). When the token is set, the CPU
/// engine stops at its next chunk and a remote call stops waiting, each with the error `CANCELLED`: a node computing a
/// training commitment for a tip that is gone stops, and the current tip's starts at once.
pub fn set_cancel(token: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
    CANCEL.with(|c| *c.borrow_mut() = token);
}

/// Whether this thread's work was cancelled.
pub fn cancelled() -> bool {
    CANCEL.with(|c| c.borrow().as_ref().is_some_and(|t| t.load(std::sync::atomic::Ordering::Relaxed)))
}

thread_local! {
    /// While the CPU engine runs a sum in place of a faster engine that was unavailable: says when it is back.
    static PREEMPT: std::cell::RefCell<Option<std::sync::Arc<dyn Evaluator>>> = const { std::cell::RefCell::new(None) };
}

/// The error of a CPU sum stopped because the faster engine it stood in for is back (`with_preempt`).
pub const PREEMPTED: &str = "preempted: the faster engine is back";

/// Runs `run` (a CPU sum standing in for `faster`) so that it stops at its next chunk with `PREEMPTED` once
/// `faster.back()`: a node whose remote verifiers were away (a restart of their service) sends the sum to them again instead of
/// finishing it on the CPU (hours for a full round on a small server).
pub fn with_preempt<T>(faster: std::sync::Arc<dyn Evaluator>, run: impl FnOnce() -> T) -> T {
    PREEMPT.with(|p| *p.borrow_mut() = Some(faster));
    let out = run();
    PREEMPT.with(|p| *p.borrow_mut() = None);
    out
}

fn check_cancel() -> Result<(), EvalError> {
    if cancelled() {
        return Err(EvalError(CANCELLED.into()));
    }
    if PREEMPT.with(|p| p.borrow().as_ref().is_some_and(|f| f.back())) {
        return Err(EvalError(PREEMPTED.into()));
    }
    Ok(())
}

/// Attempts a call runs per turn of the CPU gate. A long call (a list's commitment: thousands of attempts, hours on a
/// small server's CPU) gives the gate up between chunks, so a short call (a block's own attempt) waits seconds, not
/// hours (a testnet node froze at a block whose single attempt waited behind such a list).
pub const CPU_CHUNK: usize = 8;

/// Calls of more than `CPU_CHUNK` attempts that may hold a model-sized sum at once (memory: each holds one); short
/// calls do not count, so they never wait for a slot.
pub const CPU_SUM_SLOTS: usize = 2;

static SUM_SLOTS: (std::sync::Mutex<usize>, std::sync::Condvar) = (std::sync::Mutex::new(0), std::sync::Condvar::new());
static SUM_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A slot of `CPU_SUM_SLOTS`, held while a long summing call runs.
struct SumSlot;

impl SumSlot {
    fn take() -> SumSlot {
        let (lock, cv) = &SUM_SLOTS;
        let mut n = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *n >= CPU_SUM_SLOTS {
            n = cv.wait(n).unwrap_or_else(|e| e.into_inner());
        }
        *n += 1;
        SUM_PEAK.fetch_max(*n, std::sync::atomic::Ordering::SeqCst);
        SumSlot
    }
}

impl Drop for SumSlot {
    fn drop(&mut self) {
        let (lock, cv) = &SUM_SLOTS;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        cv.notify_one();
    }
}

/// The most long summing calls that held a sum at once (tests).
pub fn sum_peak() -> usize {
    SUM_PEAK.load(std::sync::atomic::Ordering::SeqCst)
}

impl ReferenceEngine {
    fn attempt(state: &State, it: &Item, bind: Bind) -> super::Attempt {
        state.attempt_bound_fast(&it.dataset, &it.key, it.lane, bind.level, bind.sum)
    }
}

impl Evaluator for ReferenceEngine {
    fn tickets(
        &self,
        state: &State,
        _weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(CPU_CHUNK) {
            let _turn = CpuTurn::take();
            for it in chunk {
                let a = ReferenceEngine::attempt(state, it, bind);
                out.push(Outcome { ticket: a.ticket(), hmax: a.hmax() });
            }
        }
        Ok(out)
    }

    fn add_to_sum(
        &self,
        state: &State,
        _weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        let _slot = (items.len() > CPU_CHUNK).then(SumSlot::take);
        let mut part = GradSum::new(state.profile());
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(CPU_CHUNK) {
            check_cancel()?;
            let _turn = CpuTurn::take();
            for it in chunk {
                let a = ReferenceEngine::attempt(state, it, bind);
                out.push(Outcome { ticket: a.ticket(), hmax: a.hmax() });
                part.add(&a);
            }
        }
        if sign >= 0 {
            sum.merge(&part);
        } else {
            sum.merge_neg(&part);
        }
        Ok(out)
    }

    fn is_reference(&self) -> bool {
        true
    }
}

/// The C reference on the CPU, on every core.
pub struct Reference;

impl Reference {
    /// Runs the batch on the available cores; each part's gradients go into its own sum, merged in order.
    fn run(state: &State, items: &[Item], bind: Bind, sum: Option<(&mut GradSum, i8)>) -> Vec<Outcome> {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(items.len()).max(1);
        let part = items.len().div_ceil(threads).max(1);
        let want = sum.is_some();
        let eval = |chunk: &[Item]| {
            let mut s = GradSum::new(state.profile());
            let mut out = Vec::with_capacity(chunk.len());
            for it in chunk {
                let a = state.attempt_bound(&it.dataset, &it.key, it.lane, bind.level, bind.sum);
                out.push(Outcome { ticket: a.ticket(), hmax: a.hmax() });
                if want {
                    s.add(&a);
                }
            }
            (out, s)
        };
        let parts: Vec<_> = if threads == 1 {
            vec![eval(items)]
        } else {
            std::thread::scope(|sc| {
                let running: Vec<_> = items.chunks(part).map(|c| sc.spawn(move || eval(c))).collect();
                running.into_iter().map(|t| t.join().expect("an evaluation thread panicked")).collect()
            })
        };
        let mut outcomes = Vec::with_capacity(items.len());
        if let Some((sum, sign)) = sum {
            for (o, s) in parts {
                outcomes.extend(o);
                if sign >= 0 {
                    sum.merge(&s);
                } else {
                    sum.merge_neg(&s);
                }
            }
        } else {
            for (o, _) in parts {
                outcomes.extend(o);
            }
        }
        outcomes
    }
}

impl Evaluator for Reference {
    fn tickets(
        &self,
        state: &State,
        _weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Ok(Reference::run(state, items, bind, None))
    }

    fn add_to_sum(
        &self,
        state: &State,
        _weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        Ok(Reference::run(state, items, bind, Some((sum, sign))))
    }

    fn is_reference(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stacked two-lane profile R, a state from genesis and its dataset.
    fn lanes2() -> (Arc<Profile>, State, Arc<Dataset>) {
        let text = include_str!("../../../../../params/regtest/profile_R_stack4_lanes2.txt");
        let profile = Profile::parse(text).expect("profile");
        let ds = Arc::new(Dataset::test(&profile, 16));
        let mut st = State::genesis(profile.clone(), &[3u8; 32]);
        st.calibrate(&ds);
        (profile, st, ds)
    }

    fn items(ds: &Arc<Dataset>, lane: usize, n: u8) -> Vec<Item> {
        (0..n).map(|i| Item { key: *blake3::hash(&[lane as u8, i, 7]).as_bytes(), lane, dataset: ds.clone() }).collect()
    }

    /// A device stand-in: the reference's attempts, with resident sums of its own until `off` is set (then it refuses
    /// them, as a device whose model and sums no longer fit).
    struct Device {
        sums: HostResident,
        off: std::sync::atomic::AtomicBool,
    }

    impl Evaluator for Device {
        fn tickets(&self, s: &State, w: &[u8; 32], i: &[Item], b: Bind) -> Result<Vec<Outcome>, EvalError> {
            Reference.tickets(s, w, i, b)
        }
        fn add_to_sum(
            &self,
            s: &State,
            w: &[u8; 32],
            i: &[Item],
            g: i8,
            b: Bind,
            sum: &mut GradSum,
        ) -> Result<Vec<Outcome>, EvalError> {
            Reference.add_to_sum(s, w, i, g, b, sum)
        }
        fn has_resident_sums(&self) -> bool {
            !self.off.load(std::sync::atomic::Ordering::SeqCst)
        }
        fn resident_add(
            &self,
            r: &[u8; 32],
            s: &State,
            w: &[u8; 32],
            i: &[Item],
            b: Bind,
        ) -> Result<Vec<Outcome>, EvalError> {
            if !self.has_resident_sums() {
                return Err(EvalError("no room".into()));
            }
            self.sums.resident_add(r, s, w, i, b)
        }
        fn resident_list(
            &self,
            r: &[u8; 32],
            s: &State,
            w: &[u8; 32],
            i: &[Item],
            b: Bind,
        ) -> Result<(GradSum, Vec<Outcome>), EvalError> {
            if !self.has_resident_sums() {
                return Err(EvalError("no room".into()));
            }
            self.sums.resident_list(r, s, w, i, b)
        }
    }

    // A device without room for resident sums (a miner on the same card): the sums are kept on the host around it, and
    // a list's sum is exactly the from-scratch sum of the list. A device that keeps its sums is used as is. A device
    // that turns them off mid-round hands over to the host, and the list is still exact (reconciled at list time).
    #[test]
    fn resident_sums_fall_back_to_the_host_and_stay_exact() {
        use std::sync::atomic::Ordering;
        let (profile, st, ds) = lanes2();
        let wid = st.weights_id();
        let empty = BoundSum::empty();
        let bind = Bind { level: 0, sum: &empty };
        let round = [5u8; 32];
        let list = items(&ds, 0, 6);
        let mut want = GradSum::new(&profile);
        let want_out = Reference.add_to_sum(&st, &wid, &list, 1, bind, &mut want).unwrap();
        for case in ["device keeps them", "no room from the start", "turns off mid-round"] {
            let dev = Arc::new(Device {
                sums: HostResident::new(Arc::new(Reference)),
                off: (case == "no room from the start").into(),
            });
            let fb = HostFallback::new(dev.clone());
            assert!(fb.has_resident_sums(), "{case}: resident sums are always available");
            fb.resident_add(&round, &st, &wid, &list[..3], bind).expect("first relay batch");
            if case == "turns off mid-round" {
                dev.off.store(true, Ordering::SeqCst);
            }
            fb.resident_add(&round, &st, &wid, &list[3..], bind).expect("second relay batch");
            let (got, out) = fb.resident_list(&round, &st, &wid, &list, bind).expect("the list's sum");
            assert_eq!(out, want_out, "{case}: outcomes");
            assert_eq!(got.fingerprint(), want.fingerprint(), "{case}: the sum is exactly the list's");
            assert_eq!(fb.on_host(), case != "device keeps them", "{case}");
            match case {
                "device keeps them" => assert_eq!(fb.host_replayed(), 0, "nothing on the host"),
                "no room from the start" => assert_eq!(fb.host_replayed(), 6, "every share once, at relay time"),
                _ => assert!(fb.host_replayed() >= 3, "the host took over the rest"),
            }
        }
    }

    // Risk: when the remote verifiers stop answering, every waiting call falls back to the CPU engine at once. Eight
    // threads calling it together run one batch at a time (memory bounded to one batch), and every call still gets
    // exactly the result it gets alone.
    #[test]
    fn cpu_engine_batches_run_one_at_a_time() {
        let (profile, st, ds) = lanes2();
        let wid = st.weights_id();
        let empty = BoundSum::empty();
        let st = Arc::new(st);
        let alone: Vec<Vec<Outcome>> = (0..8u8)
            .map(|i| {
                ReferenceEngine
                    .tickets(&st, &wid, &items(&ds, (i % 2) as usize, 2), Bind { level: 0, sum: &empty })
                    .unwrap()
            })
            .collect();
        let together: Vec<Vec<Outcome>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..8u8)
                .map(|i| {
                    let (st, ds, empty, profile) = (&st, &ds, &empty, &profile);
                    sc.spawn(move || {
                        let mut sum = GradSum::new(profile);
                        ReferenceEngine
                            .add_to_sum(
                                st,
                                &wid,
                                &items(ds, (i % 2) as usize, 2),
                                1,
                                Bind { level: 0, sum: empty },
                                &mut sum,
                            )
                            .unwrap()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(together, alone, "the same results side by side");
        assert_eq!(cpu_peak(), 1, "never two CPU batches at once");
    }

    // The node froze at a block whose single attempt waited for hours behind a list's commitment on the CPU engine. A
    // short call now gets the gate between the long call's chunks: it finishes well before the long call does. Long
    // summing calls hold at most CPU_SUM_SLOTS sums at once (memory), and short calls never wait for a slot.
    #[test]
    fn a_short_cpu_call_is_not_starved_by_a_long_one() {
        use std::time::Instant;
        let (profile, st, ds) = lanes2();
        let wid = st.weights_id();
        let empty = BoundSum::empty();
        let st = Arc::new(st);
        let long_items = items(&ds, 0, 200);
        let short_item = items(&ds, 1, 1);
        let (long_done, short_done) = std::thread::scope(|sc| {
            let long = sc.spawn(|| {
                let mut sum = GradSum::new(&profile);
                ReferenceEngine
                    .add_to_sum(&st, &wid, &long_items, 1, Bind { level: 0, sum: &empty }, &mut sum)
                    .unwrap();
                Instant::now()
            });
            std::thread::sleep(std::time::Duration::from_millis(5));
            let short = sc.spawn(|| {
                ReferenceEngine.tickets(&st, &wid, &short_item, Bind { level: 0, sum: &empty }).unwrap();
                Instant::now()
            });
            (long.join().unwrap(), short.join().unwrap())
        });
        assert!(short_done < long_done, "the one-attempt call finished before the 200-attempt call");
        // Six long summing calls side by side: at most CPU_SUM_SLOTS hold a sum at once.
        std::thread::scope(|sc| {
            for _ in 0..6 {
                let (st, ds, empty, profile) = (&st, &ds, &empty, &profile);
                sc.spawn(move || {
                    let mut sum = GradSum::new(profile);
                    ReferenceEngine
                        .add_to_sum(st, &wid, &items(ds, 0, 16), 1, Bind { level: 0, sum: empty }, &mut sum)
                        .unwrap();
                });
            }
        });
        assert!(sum_peak() <= CPU_SUM_SLOTS, "at most {CPU_SUM_SLOTS} long sums at once, saw {}", sum_peak());
        assert_eq!(cpu_peak(), 1, "the CPU gate still runs one chunk at a time");
    }

    /// An engine that says it is back (the remote verifiers a CPU sum stood in for).
    struct Back(std::sync::atomic::AtomicBool);

    impl Evaluator for Back {
        fn tickets(&self, _: &State, _: &[u8; 32], _: &[Item], _: Bind) -> Result<Vec<Outcome>, EvalError> {
            Err(EvalError("unused".into()))
        }
        fn add_to_sum(
            &self,
            _: &State,
            _: &[u8; 32],
            _: &[Item],
            _: i8,
            _: Bind,
            _: &mut GradSum,
        ) -> Result<Vec<Outcome>, EvalError> {
            Err(EvalError("unused".into()))
        }
        fn back(&self) -> bool {
            self.0.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    #[test]
    fn a_cpu_sum_stops_when_cancelled_or_when_the_engine_it_stands_in_for_is_back() {
        let (profile, st, ds) = lanes2();
        let wid = st.weights_id();
        let empty = BoundSum::empty();
        let list = items(&ds, 0, 64);
        let sum_of = |st: &State| {
            let mut sum = GradSum::new(&profile);
            ReferenceEngine.add_to_sum(st, &wid, &list, 1, Bind { level: 0, sum: &empty }, &mut sum).map(|_| sum)
        };
        // Cancelled (a commitment for a tip that is gone): it stops with CANCELLED, before the first chunk.
        let token = Arc::new(std::sync::atomic::AtomicBool::new(true));
        set_cancel(Some(token.clone()));
        let t = std::time::Instant::now();
        assert_eq!(sum_of(&st).err().map(|e| e.0).as_deref(), Some(CANCELLED));
        assert!(t.elapsed() < std::time::Duration::from_secs(1), "stopped at once");
        token.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(sum_of(&st).is_ok(), "a token not set does not stop it");
        set_cancel(None);
        // Standing in for an engine that is back (remote verifiers again): it stops with PREEMPTED.
        let faster = Arc::new(Back(std::sync::atomic::AtomicBool::new(true)));
        let r = with_preempt(faster.clone(), || sum_of(&st));
        assert_eq!(r.err().map(|e| e.0).as_deref(), Some(PREEMPTED));
        // Still away: the CPU sum completes, and equals one run without it.
        faster.0.store(false, std::sync::atomic::Ordering::Relaxed);
        let a = with_preempt(faster, || sum_of(&st)).unwrap();
        let b = sum_of(&st).unwrap();
        assert_eq!(a.count(), b.count());
        // The setting ends with the call: the next sum on this thread is not preempted.
        assert!(sum_of(&st).is_ok());
    }

    // the node rules, the exactness rules: a resident sum that held attempts of both lanes, reconciled with a list of
    // lane 0 only, equals the from-scratch sum of that list: lane 1's expert tensors are absent (not zero), hmax is the
    // listed attempts' own maximum, the count is the list's.
    #[test]
    fn a_reconciled_sum_equals_the_sum_of_the_list() {
        let (profile, st, ds) = lanes2();
        let wid = st.weights_id();
        let empty = BoundSum::empty();
        let bind = Bind { level: 0, sum: &empty };
        let host = HostResident::new(Arc::new(Reference));
        let round = [1u8; 32];
        let mut both = items(&ds, 0, 4);
        both.extend(items(&ds, 1, 3));
        host.resident_add(&round, &st, &wid, &both, bind).expect("relay");
        let mut list = items(&ds, 0, 4);
        list.remove(1);
        list.extend(items(&ds, 0, 6).into_iter().skip(4));
        let (got, out) = host.resident_list(&round, &st, &wid, &list, bind).expect("reconcile");
        let mut want = GradSum::new(&profile);
        let want_out = Reference.add_to_sum(&st, &wid, &list, 1, bind, &mut want).unwrap();
        assert_eq!(out, want_out);
        assert_eq!(got.count(), want.count());
        assert_eq!(got.hmax(), want.hmax());
        assert_eq!(got.fingerprint(), want.fingerprint(), "the reconciled sum differs from the list's");
        // A second list of the same round (lane 1 only) reconciles from the first.
        let other = items(&ds, 1, 2);
        let (got, _) = host.resident_list(&round, &st, &wid, &other, bind).expect("reconcile again");
        let mut want = GradSum::new(&profile);
        Reference.add_to_sum(&st, &wid, &other, 1, bind, &mut want).unwrap();
        assert_eq!(got.fingerprint(), want.fingerprint());
        // An unknown round, or the round on another state, is not reconciled.
        assert!(host.resident_list(&[2u8; 32], &st, &wid, &other, bind).is_err());
        assert!(host.resident_list(&round, &st, &[0u8; 32], &other, bind).is_err());
    }
}
