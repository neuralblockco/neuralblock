// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Proof of work, share list, model step and growth events of a block.
//!
//! The state of a block (`BlockState`) is its model `M(B)` plus what the rules need from the chain so far: one ASERT
//! anchor per lane with the lane's block count, the growth counters, a pending growth event and the current lane
//! run, and (1.01) the next model `M_next(B)` and the bound sums. A block `B` with parent `P` and grandparent `PP` is
//! valid when its own ticket on `M(P)`, bound to `Σ*(P)`, meets its lane's target, every listed share of `P`'s round
//! (attempts on headers whose parent is `PP`) has a ticket on `M(PP)`, bound to `Σ*(PP)`, that meets its lane's share
//! target, and its coinbase commits to `weights_root(M_next(B))` and `bind_root(Σ*_next(B))`.
//!
//! Two-block gradient delay (the consensus rules): `M(B) = M_next(P) = step(M(P), S_P)`, computed when `P` was
//! validated; `B`'s own list only forms `M_next(B) = step(M(B), S_B)`, under the download cap with its fallback. A
//! growth event activating at height `a` transforms `M_next(a − 2)`, so `M(a − 1)` is the grown model, and blocks
//! `a − 1` and `a` list no shares. All arithmetic is done by `nb_pow::neuralhash` (the C reference), so every node
//! obtains the same models.

use std::sync::Arc;

use nb_block::{Header, Target};
use nb_difficulty::Params as DifficultyParams;
use nb_pow::neuralhash::bind::BoundSum;
use nb_pow::neuralhash::eval::{Bind, Evaluator, Item, Outcome, Reference, ReferenceEngine, SecondPath};
use nb_pow::neuralhash::{GradSum, State};

use crate::block::{Block, ShareRecord};
use crate::ledger::{BindRef, LedgerSource, parse_commitment};
use crate::params::{
    ChainParams, LATE_PARENT_SECS, MAX_LANE_RUN, MIN_SHARE_DIV, SHORT_ROUND_SECS, SLOW_CHAIN_FACTOR, SLOW_SHARE_DIV,
    share_target,
};
use crate::work::Work;

/// The ASERT anchor of a lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneAnchor {
    pub bits: u32,
    /// Time of the anchor block.
    pub time: u64,
    /// `n_l`: blocks of the lane after the anchor block, up to and including this block.
    pub count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Stack,
    Split,
}

/// A growth event that has fired and activates at `height`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pending {
    pub height: u32,
    pub kind: EventKind,
}

/// The state of a block.
#[derive(Clone)]
pub struct BlockState {
    /// `M(B)`: the model the children of the block are mined on.
    pub model: Arc<State>,
    /// `model_root(M(B))`, which a child's coinbase commits to.
    pub model_root: [u8; 32],
    /// `M_next(B) = step(M(B), S_B)` (grown when an event activates two blocks later): the model of every child.
    pub next: Arc<State>,
    /// `M_next(B)` before a growth transform (the same model when none applies): where the coded update of `B`'s step
    /// leads (the node rules). On a ledger node, a placeholder while `next_pending`.
    pub stepped: Arc<State>,
    /// Ledger node: `M_next(B)` is not held yet (`B` lists shares); it is formed from the coded update when a child
    /// arrives, and `next` / `stepped` hold `M(B)` in the right shapes meanwhile. Always false on a full node.
    pub next_pending: bool,
    /// `h'` of `M_next(B)`.
    pub next_steps: u32,
    /// `weights_root(M_next(B))`: tag 1 of the block's commitment.
    pub next_root: [u8; 32],
    /// `Σ*(B)`: the bound sum of attempts mined on this block (empty before the first model step).
    pub bsum: Arc<BoundSum>,
    /// `Σ*_next(B)`: the sum of `S_B`, or `Σ*(B)` when the block lists no shares; tag 2 commits its root.
    pub bsum_next: Arc<BoundSum>,
    /// `bind_root(Σ*(B))` and its chunk count (a ledger node holds only these, read from the tag-2 commitments).
    pub bind: BindRef,
    /// `bind_root(Σ*_next(B))` and its chunk count: tag 2 of the block.
    pub bind_next: BindRef,
    /// `State::weights_id` of the model: what the work service names when it sends the model to miners (local).
    pub weights_id: [u8; 32],
    pub stacked: bool,
    /// One anchor per lane; the lane count `K` is its length.
    pub anchors: Vec<LaneAnchor>,
    /// `A_total` and `A_gen`.
    pub a_total: u64,
    pub a_gen: u64,
    /// Lane generations so far.
    pub generation: u32,
    /// `h'`: model steps since genesis or since the stack event.
    pub steps: u32,
    pub pending: Option<Pending>,
    /// True when a growth event is about to activate: the child lists no shares (set on blocks `a − 2` and `a − 1`).
    pub event_applied: bool,
    /// Lane of this block and how many consecutive blocks of that lane end here.
    pub last_lane: u8,
    pub lane_run: u32,
    /// This block's time: ASERT counts every lane's schedule from the chain tip's time.
    pub time: u64,
    /// The times of this block and of up to `RECENT_TIMES − 1` predecessors, oldest first: the slow-chain median of the
    /// minimum share list (the consensus rules). Not in state files: rebuilt from the stored chain when one is read.
    pub times: Vec<u64>,
    /// The history tree over the blocks after genesis up to this one; a child's tag 3 commits to its root.
    pub history: crate::history::History,
    /// Ledger node in initial sync: the block was connected below the sync point without its winning-attempt check,
    /// and the models are placeholders of the right shapes until the sync weights are installed
    /// (`ChainState::install_sync_weights`, the node rules). Always false on a full node.
    pub assumed: bool,
}

// One immutable parent allocation only. A weak reference cannot retain model
// arrays or match a different allocation, even across a reorganisation.
type Identity = ([u8; 32], [u8; 32]);
type WarmIdentity = (std::sync::Weak<State>, Identity);
static PREPARED: std::sync::Mutex<Option<WarmIdentity>> = std::sync::Mutex::new(None);

impl BlockState {
    /// Called off the node lock for the model already computed by the verified parent.
    pub fn prepare_next_identity(&self) {
        if self.next_pending || self.next.is_weights_only() || Arc::ptr_eq(&self.model, &self.next) {
            return;
        }
        let id = (self.next.model_root(), self.next.weights_id());
        *PREPARED.lock().unwrap_or_else(|e| e.into_inner()) = Some((Arc::downgrade(&self.next), id));
    }

    fn cached_identity(&self) -> Option<Identity> {
        let model = Arc::downgrade(&self.next);
        PREPARED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|(weak, _)| weak.ptr_eq(&model))
            .map(|(_, id)| *id)
    }

    pub fn lanes(&self) -> usize {
        self.anchors.len()
    }
}

#[derive(Debug, PartialEq, Eq)]
/// Why a proof of work or a share list is rejected. All of them make the block invalid.
pub enum ProofError {
    Shape(&'static str),
    /// The block's ticket is above its target.
    BadPow,
    /// This share record's ticket is above its share target.
    BadShare(ShareRecord),
    /// The coinbase commitment differs from the values every validator computes.
    BadCommitment,
    /// A ledger node could not obtain what the check needs (bound-sum chunks, the coded update) in time, or the
    /// update it was served does not match the commitment. Says nothing about the block: it may be tried again.
    Unavailable(&'static str),
}

impl std::fmt::Display for ProofError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProofError::Shape(why) => write!(f, "{why}"),
            ProofError::BadPow => write!(f, "proof of work does not meet the target"),
            ProofError::BadCommitment => write!(f, "the coinbase commitment differs from the computed one"),
            ProofError::Unavailable(why) => write!(f, "not checked yet: {why}"),
            ProofError::BadShare(r) => {
                write!(
                    f,
                    "share record (lane {}, time {}, nonce {}) does not meet its share target",
                    r.lane, r.time, r.nonce
                )
            }
        }
    }
}

impl std::error::Error for ProofError {}

/// The minimum share list of a block (the consensus rules), and why it is what it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinShares {
    /// The fewest shares the block may list.
    pub kmin: usize,
    /// The exemption that set it to zero: `early`, `growth` or `short-round`.
    pub exempt: Option<&'static str>,
    /// The chain was slow (the quarter-round minimum applied).
    pub slow: bool,
    /// The block is dated at least `LATE_PARENT_SECS` after its parent (the minimum was halved).
    pub late: bool,
    /// `D`: the length of the parent's round by its timestamps, signed.
    pub round_secs: i64,
}

/// Whether the median of the intervals between consecutive `times` (a block and its predecessors, oldest first) exceeds
/// `SLOW_CHAIN_FACTOR` spacings. Fewer than two times: not slow.
pub fn slow_chain(times: &[u64], spacing: i64) -> bool {
    let mut gaps: Vec<i64> = times.windows(2).map(|w| w[1] as i64 - w[0] as i64).collect();
    if gaps.is_empty() {
        return false;
    }
    gaps.sort_unstable();
    gaps[gaps.len() / 2] > SLOW_CHAIN_FACTOR * spacing
}

impl ChainParams {
    /// The state of the genesis block: the initial model of the genesis id with its GEXP calibrated on record 0 of
    /// the root lane file, lane 0 anchored at the genesis.
    pub fn genesis_state(&self, genesis: &Header) -> BlockState {
        let mut model = State::genesis(self.profile_base.clone(), &genesis.id());
        model.calibrate(&self.data.root_a);
        let model_root = model.model_root();
        let weights_id = model.weights_id();
        let model = Arc::new(if self.ledger.is_some() { model.weights_only() } else { model });
        model.cool_weights();
        let empty = Arc::new(BoundSum::empty());
        BlockState {
            next_root: model.weights_root(),
            next: model.clone(),
            stepped: model.clone(),
            next_pending: false,
            next_steps: 0,
            bsum: empty.clone(),
            bsum_next: empty,
            bind: BindRef::EMPTY,
            bind_next: BindRef::EMPTY,
            model,
            model_root,
            weights_id,
            stacked: false,
            anchors: vec![LaneAnchor { bits: self.anchor_bits, time: genesis.time, count: 0 }],
            a_total: 0,
            a_gen: 0,
            generation: 0,
            steps: 0,
            pending: None,
            event_applied: false,
            last_lane: 0,
            lane_run: 0,
            time: genesis.time,
            times: vec![genesis.time],
            history: crate::history::History::default(),
            assumed: false,
        }
    }

    /// The compact target of the next block of `lane` as a child of the block whose state is `st`.
    pub fn lane_bits(&self, st: &BlockState, lane: usize) -> Result<u32, &'static str> {
        let a = st.anchors.get(lane).ok_or("lane out of range")?;
        let p = DifficultyParams {
            spacing: self.target_spacing * st.lanes() as i64,
            // 12 lane blocks at every K (the consensus rules): a fixed half-life would be under one lane block at
            // high K and make each lane's target swing on every block.
            half_life: self.half_life * st.lanes() as i64,
            pow_limit_bits: self.pow_limit_bits,
            anchor_bits: a.bits,
            anchor_time: a.time,
        };
        p.next_bits(a.count, st.time).map_err(|_| "difficulty parameters")
    }

    /// The witness prefix of the coinbase of a child (at `height`) of the block whose model root is `parent_root`:
    /// `LE64(height) || model_root(P)`. A cheap check before the full commitment.
    pub fn coinbase_prefix(height: u32, parent_root: &[u8; 32]) -> Vec<u8> {
        let mut w = (height as u64).to_le_bytes().to_vec();
        w.extend_from_slice(parent_root);
        w
    }

    /// `VERIFY_BIND` at an attempt's height.
    pub fn verify_bind(&self, _height: u32) -> u8 {
        self.verify_bind
    }

    /// The binding bits of an attempt at `height`: bit 0 `VERIFY_BIND >= 1`, bit 1 `VERIFY_BIND >= 2`.
    pub fn bind_flags(&self, height: u32) -> u8 {
        match self.verify_bind(height) {
            0 => 0,
            1 => 1,
            _ => 3,
        }
    }

    /// The coinbase training commitment of block `height` (the consensus rules): `LE64(height) ‖ model_root(P) ‖
    /// COMMIT_VERSION ‖ field_count ‖ (1 ‖ 32 ‖ weights_root(M_next(B))) [‖ (2 ‖ 32 ‖ bind_root(Σ*_next(B)))] ‖ (3 ‖ 32
    /// ‖ history_root)`, tag 2 present iff `VERIFY_BIND(height + 2) >= 1`, tag 3 (the root of the history tree over the
    /// blocks before `B`) always. The extranonce follows.
    pub fn commitment(
        &self,
        height: u32,
        parent_root: &[u8; 32],
        next_root: &[u8; 32],
        bind_root: &[u8; 32],
        history_root: &[u8; 32],
    ) -> Vec<u8> {
        let mut w = Self::coinbase_prefix(height, parent_root);
        let bind = self.verify_bind(height + 2) >= 1;
        w.push(COMMIT_VERSION);
        w.push(if bind { 3 } else { 2 });
        w.extend_from_slice(&[1, 32]);
        w.extend_from_slice(next_root);
        if bind {
            w.extend_from_slice(&[2, 32]);
            w.extend_from_slice(bind_root);
        }
        w.extend_from_slice(&[3, 32]);
        w.extend_from_slice(history_root);
        w
    }

    /// Checks the proof of work, the share list and the training commitment of `block` at `height` and returns its
    /// state and its chainwork `block_work` (its own target's work plus the listed shares' work, capped at 1.25 times
    /// the target's work, the consensus rules). `parent` is the parent's header (its
    /// `parent` field is `PP`, which the shares of its round name); `st_p` and `st_pp` are the states of the parent
    /// and grandparent (`st_pp` is ignored at height 1). With `check` false the targets are not compared (replay of
    /// verified blocks); the gradients are still summed and the commitment is still checked. Fail-closed: any bad
    /// share or a commitment that differs makes the block invalid.
    ///
    /// Hard rule 2: when the attempts ran on a device evaluator in service, a refusal that rests on its results is
    /// confirmed before it is returned, as cheaply as the rule allows (a forged block must not buy a CPU replay of its
    /// list, and buys at most one CPU attempt):
    ///
    /// - `BadPow`, `BadShare`: the failing attempt again on the device's second kernel path (`SecondPath`) when it has
    ///   one; two independent paths that agree confirm it. On a device with one path (sm_61), one attempt on the
    ///   reference engine (`ReferenceEngine`: the self-tested CPU engine, or the C reference).
    /// - `BadCommitment` (the gradient sums of the whole list): the block again on the second path. A device with one
    ///   path cannot confirm it without a CPU replay of the list, so the refusal is `Unavailable`: the block is neither
    ///   accepted nor marked invalid (no `invalid.dat`, no evidence), and the device's audits and periodic self-test go
    ///   on.
    ///
    /// When the confirmation refutes the device (the reference passes the attempt, or the two paths disagree), the
    /// device is faulty: it is reported (`Evaluator::report_mismatch`, which takes it out of service) and the block is
    /// checked again on the reference engine (a replay that only a faulty device causes, never a block). A device out
    /// of service is not asked at all: every result then comes from the reference engine and is final.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_block(
        &self,
        check: bool,
        resident_ok: bool,
        block: &Block,
        parent: &Header,
        height: u32,
        st_p: &BlockState,
        st_pp: &BlockState,
    ) -> Result<(BlockState, Work), ProofError> {
        // gpu-only (the node rules, not consensus): when a device is configured but out of service, a block check
        // (`check`) waits for the GPU rather than grinding the whole list on the CPU reference engine — return
        // `Unavailable` so the node defers the block and retries once the device is back (a 30 s retest at most), and
        // nudge the retest now. Replays (`check` false) are unaffected: they must complete to sync or reorganise.
        if check
            && self.gpu_only
            && let Some(ev) = self.evaluator.as_ref().filter(|e| !e.is_reference())
            && !ev.in_service()
        {
            ev.request_retest();
            return Err(ProofError::Unavailable("gpu-only: the device is out of service; retry when it is back"));
        }
        let run = |p: &ChainParams| p.verify_block_on(check, resident_ok, block, parent, height, st_p, st_pp);
        let Some(device) = self.device() else {
            return run(self);
        };
        let r = run(self);
        let e = match r {
            Err(e @ (ProofError::BadPow | ProofError::BadShare(_) | ProofError::BadCommitment)) => e,
            other => return other,
        };
        // The engine that decides: the reference, or the device's own tiebreaker (a pool's larger quorum).
        let on_reference = || run(&self.on(device.tiebreaker().unwrap_or_else(|| Arc::new(ReferenceEngine))));
        // The device left service during the run: part of the result may be its, part the reference's. The reference
        // engine decides alone.
        if !device.in_service() {
            if let Some(e) = self.gpu_only_defer(check, &device) {
                return Err(e);
            }
            return on_reference();
        }
        let what = |w: &str| format!("block {} at height {height}: the device said \"{e}\"; {w}", hex(&block.id()));
        match e {
            ProofError::BadPow => {
                let target = Target::from_bits(block.header.bits).map_err(|_| ProofError::Shape("bits"))?;
                let (lane, key) = (block.header.lane as usize, block.header.attempt_key());
                if self.device_refusal_holds(&device, st_p, height, lane, &key, &target, &what("its own attempt")) {
                    return Err(ProofError::BadPow);
                }
                if let Some(e) = self.gpu_only_defer(check, &device) {
                    return Err(e);
                }
                on_reference()
            }
            ProofError::BadShare(rec) => {
                let (_, _, _, _, keyed) = self.block_shape(block, parent, height, st_p, st_pp)?;
                let Some((key, t, _)) = keyed.iter().find(|(_, _, r)| *r == rec) else {
                    return Err(ProofError::BadShare(rec));
                };
                let w = what("a listed share");
                if self.device_refusal_holds(&device, st_pp, height - 1, rec.lane as usize, key, t, &w) {
                    return Err(ProofError::BadShare(rec));
                }
                if let Some(e) = self.gpu_only_defer(check, &device) {
                    return Err(e);
                }
                on_reference()
            }
            _ => {
                if !device.has_second_path() {
                    eprintln!("nb-chain: {}", what("not confirmed on a device with one kernel path: not checked"));
                    return Err(ProofError::Unavailable("a device's refusal of the commitment, not confirmed"));
                }
                match run(&self.on(Arc::new(SecondPath(device.clone())))) {
                    // Two independent paths agree.
                    Err(ProofError::BadCommitment) => Err(ProofError::BadCommitment),
                    Ok(_) | Err(ProofError::BadPow | ProofError::BadShare(_)) => {
                        // The two paths disagree: only a device fault does that. The reference engine decides.
                        let why = what("the device's two kernel paths disagree");
                        eprintln!("nb-chain: {why}");
                        device.report_mismatch(&why);
                        if let Some(e) = self.gpu_only_defer(check, &device) {
                            return Err(e);
                        }
                        on_reference()
                    }
                    Err(other) => Err(other),
                }
            }
        }
    }

    /// Under `--gpu-only`, a block check must never grind the whole share list on the CPU reference engine: when the
    /// device faults or leaves service mid-check, defer (retry on the GPU after the 30 s retest) instead of falling to
    /// the reference. Returns the deferral error when it applies, else `None` (replays, and non-gpu-only nodes, run the
    /// reference tiebreaker as before). Without this, a mid-check device fault dropped the whole list onto the CPU
    /// (~16-26 min at S6), stalling the tip until a manual/periodic gpuretest recovered the device. (2026-12-27, user)
    fn gpu_only_defer(&self, check: bool, device: &Arc<dyn Evaluator>) -> Option<ProofError> {
        (check && self.gpu_only).then(|| {
            device.request_retest();
            ProofError::Unavailable("gpu-only: the device faulted during the check; retry when it is back")
        })
    }

    /// The configured device evaluator when it is in service (a full node's replay device), else `None`: the reference,
    /// a ledger node, or a device out of service, whose callers use the reference engine.
    fn device(&self) -> Option<Arc<dyn Evaluator>> {
        self.evaluator.as_ref().filter(|ev| !ev.is_reference() && ev.in_service() && self.ledger.is_none()).cloned()
    }

    /// Whether a device's result that the attempt `key` on `lane`, mined on the block whose state is `st` (at
    /// `height`), misses `target` holds (hard rule 2): the same attempt on the device's second kernel path when it has
    /// one (two paths that agree confirm it), else one attempt on the reference engine. When the confirmation
    /// disagrees, the device is reported (`what` names the attempt in the log) and the reference engine decides.
    #[allow(clippy::too_many_arguments)]
    fn device_refusal_holds(
        &self,
        device: &Arc<dyn Evaluator>,
        st: &BlockState,
        height: u32,
        lane: usize,
        key: &[u8; 32],
        target: &Target,
        what: &str,
    ) -> bool {
        if let Some(t) = self.second_ticket(device, st, height, lane, key)
            && !target.admits(&t)
        {
            return true;
        }
        let fails = !target.admits(&self.deciding_ticket(device, st, height, lane, key));
        if !fails || device.has_second_path() {
            // The reference passes what the device refused, or the two paths disagreed (the second passed it).
            let why = format!("{what}: the device's result is refuted");
            eprintln!("nb-chain: {why}");
            device.report_mismatch(&why);
        }
        fails
    }

    /// The ticket of one attempt on `device`'s second kernel path, when it has one and it answers.
    fn second_ticket(
        &self,
        device: &Arc<dyn Evaluator>,
        st: &BlockState,
        height: u32,
        lane: usize,
        key: &[u8; 32],
    ) -> Option<[u8; 32]> {
        if !device.has_second_path() {
            return None;
        }
        let items = [Item { key: *key, lane, dataset: self.dataset(st.stacked, st.lanes(), lane, height).clone() }];
        let bind = Bind { level: self.verify_bind(height), sum: &st.bsum };
        device.tickets_second(&st.model, &st.weights_id, &items, bind).ok().map(|o| o[0].ticket)
    }

    /// The ticket of the attempt `key` on `lane` mined on the block whose state is `st` (at `height`), when a peer's
    /// claim rests on it (evidence of kinds 1, 2 and 4, the node rules): on a device in service, the result of its
    /// main path is confirmed by its second path (the same ticket), else by one attempt on the reference engine, which
    /// decides when they differ (and the device is reported). On the reference, or a device out of service, one
    /// attempt there.
    pub fn ticket_confirmed(&self, st: &BlockState, height: u32, lane: usize, key: &[u8; 32]) -> [u8; 32] {
        let first = self.ticket(st, height, lane, key);
        let Some(device) = self.device() else { return first };
        let check = match self.second_ticket(&device, st, height, lane, key) {
            Some(t) => t,
            None => self.deciding_ticket(&device, st, height, lane, key),
        };
        if check == first {
            return first;
        }
        let why = format!("an evidence check at height {height}: the device's ticket is refuted");
        eprintln!("nb-chain: {why}");
        device.report_mismatch(&why);
        if device.has_second_path() { self.deciding_ticket(&device, st, height, lane, key) } else { check }
    }

    /// Whether the attempt `key` on `lane`, mined on the block whose state is `st` (at `height`), misses `target`, a
    /// device's "misses" confirmed as for a block (`device_refusal_holds`); a pass is the evaluator's own result. For
    /// refusals of relayed share records, which ban their sender (the node rules).
    pub fn misses_confirmed(&self, st: &BlockState, height: u32, lane: usize, key: &[u8; 32], target: &Target) -> bool {
        if target.admits(&self.ticket(st, height, lane, key)) {
            return false;
        }
        match self.device() {
            Some(device) => self.device_refusal_holds(&device, st, height, lane, key, target, "a relayed share record"),
            None => true,
        }
    }

    /// These parameters with the evaluator `ev`.
    fn on(&self, ev: Arc<dyn Evaluator>) -> ChainParams {
        let mut p = self.clone();
        p.evaluator = Some(ev);
        p
    }

    /// The ticket of one attempt on what decides for `device`: its tiebreaker (a pool's larger quorum) when it has one,
    /// else the reference engine.
    fn deciding_ticket(
        &self,
        device: &Arc<dyn Evaluator>,
        st: &BlockState,
        height: u32,
        lane: usize,
        key: &[u8; 32],
    ) -> [u8; 32] {
        let Some(tb) = device.tiebreaker() else { return self.reference_ticket(st, height, lane, key) };
        let items = [Item { key: *key, lane, dataset: self.dataset(st.stacked, st.lanes(), lane, height).clone() }];
        let bind = Bind { level: self.verify_bind(height), sum: &st.bsum };
        match tb.tickets(&st.model, &st.weights_id, &items, bind) {
            Ok(o) => o[0].ticket,
            Err(_) => self.reference_ticket(st, height, lane, key),
        }
    }

    /// The ticket of one attempt on the reference engine (as `ticket`).
    fn reference_ticket(&self, st: &BlockState, height: u32, lane: usize, key: &[u8; 32]) -> [u8; 32] {
        let items = [Item { key: *key, lane, dataset: self.dataset(st.stacked, st.lanes(), lane, height).clone() }];
        let bind = Bind { level: self.verify_bind(height), sum: &st.bsum };
        ReferenceEngine.tickets(&st.model, &st.weights_id, &items, bind).expect("the reference engine evaluates")[0]
            .ticket
    }

    /// `verify_block` on this parameter set's evaluator, without the confirmation of a refusal.
    #[allow(clippy::too_many_arguments)]
    fn verify_block_on(
        &self,
        check: bool,
        resident_ok: bool,
        block: &Block,
        parent: &Header,
        height: u32,
        st_p: &BlockState,
        st_pp: &BlockState,
    ) -> Result<(BlockState, Work), ProofError> {
        let start = std::time::Instant::now();
        let (lane, target, (work, capped), run, keyed) = self.block_shape(block, parent, height, st_p, st_pp)?;
        if let Some(src) = self.ledger.clone() {
            return self.verify_block_ledger(
                &*src,
                check,
                block,
                parent,
                height,
                st_p,
                (lane, &target, (work, capped), run),
            );
        }
        if check && !target.admits(&self.ticket(st_p, height, lane, &block.header.attempt_key())) {
            return Err(ProofError::BadPow);
        }
        let ticket_at = start.elapsed();
        let sum = if keyed.is_empty() {
            GradSum::new(st_pp.model.profile())
        } else {
            // Resident running sums are reconciled from the tip's round; a side block (resident_ok=false) lists a
            // different set and would make the reconcile subtract shares the resident sum never held — out of bounds
            // on the device. So a side block always takes the full-replay path (`round = None`). (2026-12-27)
            self.sum_shares(check, (check && resident_ok).then_some(parent.parent), &keyed, st_pp, height - 1)?
        };

        // M(B) = M_next(P), computed when P was validated.
        let sum_at = start.elapsed();
        let mut st = self.child_state(block, st_p, lane, run);
        self.grow(&mut st, height);
        let child_at = start.elapsed();
        self.advance(&mut st, &sum, height);
        let end = start.elapsed();
        if end.as_millis() >= 500 && st_p.model.profile().active_params() > 1_000_000 {
            eprintln!(
                "nb-chain: height {height} ms shape+ticket={} sum={} child={} advance={}",
                ticket_at.as_millis(),
                (sum_at - ticket_at).as_millis(),
                (child_at - sum_at).as_millis(),
                (end - child_at).as_millis()
            );
        }
        let want = self.commitment(height, &st_p.model_root, &st.next_root, &st.bind_next.root, &st_p.history.root());
        let witness = block.txs.first().and_then(|cb| cb.inputs.first()).map(|i| &i.witness[..]).unwrap_or(&[]);
        if !witness.starts_with(&want) {
            return Err(ProofError::BadCommitment);
        }
        Self::with_leaf(&mut st, block, height, work);
        Ok((st, capped))
    }

    /// The minimum share list of a block at `height` dated `time`, child of the block whose state is `st_p`, whose
    /// parent's state is `st_pp` (the consensus rules). The block lists shares of `P`'s round, which ran from `PP`
    /// until `P`: `D = time(P) − time(PP)`.
    pub fn min_shares(&self, height: u32, time: u64, st_p: &BlockState, st_pp: &BlockState) -> MinShares {
        let round_secs = st_p.time as i64 - st_pp.time as i64;
        let spacing = self.target_spacing.max(1);
        let slow = slow_chain(&st_p.times, spacing);
        let late = time as i64 - st_p.time as i64 >= LATE_PARENT_SECS;
        let exempt = if self.min_shares_from.is_none_or(|from| height < from) || height <= 2 {
            Some("early")
        } else if st_p.event_applied {
            Some("growth")
        } else if round_secs < SHORT_ROUND_SECS {
            Some("short-round")
        } else {
            None
        };
        let kmin = if exempt.is_some() {
            0
        } else {
            let ratio = self.share_ratio(st_pp.stacked, height - 1);
            let full = ratio / if slow { SLOW_SHARE_DIV } else { MIN_SHARE_DIV };
            let k = (full as u128 * round_secs.clamp(0, spacing) as u128 / spacing as u128) as usize;
            let k = if late { k / 2 } else { k };
            // A scheduled SHARE_RATIO cut lowers MAX_LISTED at the activation block, while the round just below it
            // (height - 1) still used the old, higher ratio for `full`. Cap the minimum at what the block may legally
            // list (`max_listed`, the same bound the share-count check at block_shape uses), so the straddle block
            // stays minable. Off the straddle this never binds: k_full = R/2 < 2R = MAX_LISTED.
            k.min(self.max_listed(st_p.stacked, height))
        };
        MinShares { kmin, exempt, slow, late, round_secs }
    }

    /// The checks of a block that need no attempt (the consensus rules step 1): lane, bits, binding bits, lane
    /// run, share-list shape. Returns the lane, the target, the work (the block's and each listed share's), the lane
    /// run ending at the block and the keyed share records (key, share target, record) in list order.
    #[allow(clippy::type_complexity)]
    fn block_shape(
        &self,
        block: &Block,
        parent: &Header,
        height: u32,
        st_p: &BlockState,
        st_pp: &BlockState,
    ) -> Result<(usize, Target, (Work, Work), u32, Vec<([u8; 32], Target, ShareRecord)>), ProofError> {
        let lane = block.header.lane as usize;
        if lane >= st_p.lanes() {
            return Err(ProofError::Shape("lane out of range"));
        }
        let bits = self.lane_bits(st_p, lane).map_err(ProofError::Shape)?;
        if block.header.bits != bits {
            return Err(ProofError::Shape("bits is not the lane's target"));
        }
        if block.header.aflags != self.bind_flags(height) {
            return Err(ProofError::Shape("aflags are not the binding bits of the height"));
        }
        let target = Target::from_bits(bits).map_err(|_| ProofError::Shape("bits"))?;
        let target_work = Work::of_target(&target);
        let mut share_work = Work::ZERO;

        // The lane run, counted across the chain.
        let run = if st_p.lane_run > 0 && st_p.last_lane as usize == lane { st_p.lane_run + 1 } else { 1 };
        if st_p.lanes() >= 2 && run > MAX_LANE_RUN {
            return Err(ProofError::Shape("more than 6 consecutive blocks of one lane"));
        }

        let shares = &block.shares;
        let mut keyed = Vec::with_capacity(shares.len());
        if !shares.is_empty() {
            if height <= 1 {
                return Err(ProofError::Shape("the block of height 1 lists no share"));
            }
            if st_p.event_applied {
                return Err(ProofError::Shape("the two blocks of a growth event's activation list no share"));
            }
            if shares.len() > self.max_listed(st_p.stacked, height) {
                return Err(ProofError::Shape("too many share records"));
            }
            // Shares belong to the round of the parent: attempts on headers whose parent is `PP`, evaluated on
            // M(PP) bound to Σ*(PP), with the lane targets of children of PP.
            let pp_id = parent.parent;
            let ratio = self.share_ratio(st_pp.stacked, height - 1);
            let rflags = self.bind_flags(height - 1);
            for r in shares {
                let l = r.lane as usize;
                if l >= st_pp.lanes() {
                    return Err(ProofError::Shape("share lane out of range"));
                }
                if r.rflags != rflags {
                    return Err(ProofError::Shape("rflags are not the binding bits of the round"));
                }
                let b = self.lane_bits(st_pp, l).map_err(ProofError::Shape)?;
                let t = share_target(&Target::from_bits(b).map_err(|_| ProofError::Shape("bits"))?, ratio);
                keyed.push((r.key(pp_id, b), t, *r));
            }
            if keyed.windows(2).any(|w| w[0].0 >= w[1].0) {
                return Err(ProofError::Shape("share records are not in strictly increasing key order"));
            }
            for (_, t, _) in &keyed {
                share_work = share_work + Work::of_target(t);
            }
        }
        // The minimum share list (the consensus rules).
        let min = self.min_shares(height, block.header.time, st_p, st_pp);
        if shares.len() < min.kmin {
            return Err(ProofError::Shape("fewer shares than the minimum share list"));
        }
        // The history leaf takes "work(X) the block's contribution to chainwork before the share cap (its target's
        // work plus each listed share's)" (the consensus rules, tag 3); chainwork takes the capped `block_work` (§6).
        let work = (target_work + share_work, Work::block_work(target_work, share_work));
        Ok((lane, target, work, run, keyed))
    }

    /// The state of a child of `st_p` before growth and the step: `M(B) = M_next(P)`, the anchors and counters.
    fn child_state(&self, block: &Block, st_p: &BlockState, lane: usize, run: u32) -> BlockState {
        let mut anchors = st_p.anchors.clone();
        anchors[lane].count += 1;
        let listed = block.shares.len() as u64 + 1;
        let model = st_p.next.clone();
        let same = Arc::ptr_eq(&model, &st_p.model);
        let ledger = self.ledger.is_some();
        let (model_root, weights_id) = if same {
            (st_p.model_root, st_p.weights_id)
        } else if ledger {
            (st_p.model_root, model.weights_id())
        } else {
            st_p.cached_identity().unwrap_or_else(|| (model.model_root(), model.weights_id()))
        };
        BlockState {
            model_root,
            weights_id,
            next: model.clone(),
            stepped: model.clone(),
            model,
            next_pending: false,
            next_steps: st_p.next_steps,
            next_root: [0; 32],
            bsum: st_p.bsum_next.clone(),
            bsum_next: st_p.bsum_next.clone(),
            bind: st_p.bind_next,
            bind_next: st_p.bind_next,
            stacked: st_p.stacked,
            anchors,
            a_total: st_p.a_total + listed,
            a_gen: st_p.a_gen + listed,
            generation: st_p.generation,
            steps: st_p.next_steps,
            pending: st_p.pending,
            event_applied: false,
            last_lane: lane as u8,
            lane_run: run,
            time: block.header.time,
            times: {
                let mut t = st_p.times.clone();
                t.push(block.header.time);
                let over = t.len().saturating_sub(crate::params::RECENT_TIMES);
                t.drain(..over);
                t
            },
            history: st_p.history.clone(),
            assumed: st_p.assumed,
        }
    }

    /// The history tree of a block's state: its parent's with the block's leaf added.
    fn with_leaf(st: &mut BlockState, block: &Block, height: u32, work: Work) {
        let leaf = crate::history::HistNode::leaf(
            &block.id(),
            height,
            block.header.time,
            block.header.bits,
            block.header.lane,
            work,
            &st.next_root,
            &st.bind_next.root,
        );
        st.history = st.history.push(leaf);
    }

    /// A ledger node's check of a block (the node rules): the shape checks done, it replays the block's own
    /// attempt with fetched bound-sum chunks, forms `M(B) = M_next(P)` from `P`'s coded update (checked against `P`'s
    /// tag 1), reads `B`'s commitment and checks the parts of it that need no replay: tag 2 carried over and tag 1
    /// unchanged when `B` lists no shares (and no growth applies). The listed shares are not replayed.
    #[allow(clippy::too_many_arguments)]
    fn verify_block_ledger(
        &self,
        src: &dyn LedgerSource,
        check: bool,
        block: &Block,
        parent: &Header,
        height: u32,
        st_p: &BlockState,
        (lane, target, (work, capped), run): (usize, &Target, (Work, Work), u32),
    ) -> Result<(BlockState, Work), ProofError> {
        // Below the sync point (initial sync): no attempt check and no model update, which old blocks cannot have.
        let assume = src.assumed(height);
        if !assume && st_p.assumed {
            return Err(ProofError::Unavailable("the weights at the sync point"));
        }
        if check && !assume {
            let ticket = self
                .ticket_checked(st_p, height, lane, &block.header.attempt_key())
                .ok_or(ProofError::Unavailable("bound-sum chunks of the block's attempt"))?;
            if !target.admits(&ticket) {
                return Err(ProofError::BadPow);
            }
        }
        let witness = block.txs.first().and_then(|cb| cb.inputs.first()).map(|i| &i.witness[..]).unwrap_or(&[]);
        let (tag1, tag2, tag3) =
            parse_commitment(witness, height, self.verify_bind(height + 2) >= 1).ok_or(ProofError::BadCommitment)?;
        if tag3 != st_p.history.root() {
            return Err(ProofError::BadCommitment);
        }
        let next_of_p = if assume { st_p.next.clone() } else { self.ledger_next(src, &parent.id(), height - 1, st_p)? };
        let mut parent_st = st_p.clone();
        parent_st.next = next_of_p;
        let mut st = self.child_state(block, &parent_st, lane, run);
        self.grow(&mut st, height);
        let listed = !block.shares.is_empty();
        // Σ*_next(B): the sum of S_B when B lists shares (in the index space of M(B)), else Σ*(B) carried over.
        st.bind_next = if !listed {
            if tag2 != st.bind.root {
                return Err(ProofError::BadCommitment);
            }
            st.bind
        } else if tag2 == [0; 32] {
            BindRef::EMPTY
        } else {
            BindRef { root: tag2, leaves: BoundSum::chunks_of(st.model.profile()) }
        };
        st.next_steps = st.steps + listed as u32;
        st.next_root = tag1;
        if let Some(p) = st.pending
            && p.height == height + 2
        {
            let profile = match p.kind {
                EventKind::Stack => self.profile(true, 1).clone(),
                EventKind::Split => self.profile(true, 2 * st.lanes()).clone(),
            };
            st.next = Arc::new(st.model.grow(profile).expect("the grown profile matches"));
            if p.kind == EventKind::Stack {
                st.next_steps = 0;
            }
            st.event_applied = true;
        }
        st.next_pending = listed && !assume;
        st.assumed = assume;
        if !listed && !assume {
            // No step: M_next(B) is M(B), grown when an event applies; its root is known now.
            let root = if Arc::ptr_eq(&st.next, &st.model) { parent_st.next_root } else { st.next.weights_root() };
            if root != tag1 {
                return Err(ProofError::BadCommitment);
            }
        }
        Self::with_leaf(&mut st, block, height, work);
        // Release pages only after ticket replay, cloning and identity hashing.
        if !assume {
            st_p.model.cool_weights();
            if !Arc::ptr_eq(&st.model, &st_p.model) {
                st.model.cool_weights();
            }
            if !Arc::ptr_eq(&st.next, &st.model) {
                st.next.cool_weights();
            }
        }
        Ok((st, capped))
    }

    /// `M_next(P)` on a ledger node: held when `P` listed no shares, else `M(P)` stepped by `P`'s coded update (and
    /// grown when an event applies), its `res_e` the one value for which `weights_root` equals `P`'s tag 1 (the
    /// update does not carry it; candidates are cheap once the tensor roots are known).
    fn ledger_next(
        &self,
        src: &dyn LedgerSource,
        p_id: &[u8; 32],
        p_height: u32,
        st_p: &BlockState,
    ) -> Result<Arc<State>, ProofError> {
        if !st_p.next_pending {
            return Ok(st_p.next.clone());
        }
        let lanes = st_p.model.profile().lanes().max(1);
        let streams = src
            .update_streams(p_id, p_height, &st_p.next_root, lanes)
            .ok_or(ProofError::Unavailable("the coded update of the parent"))?;
        let bad = |src: &dyn LedgerSource| {
            src.reject_update(&st_p.next_root);
            ProofError::Unavailable("the coded update served does not match the parent's tag 1")
        };
        let Some(u) = crate::ledger::decode_streams(&st_p.model, &streams) else { return Err(bad(src)) };
        drop(streams);
        let mut m = (*st_p.model).clone();
        m.apply_update(&u, st_p.steps, st_p.model.res_e()).map_err(|_| bad(src))?;
        drop(u);
        if !Arc::ptr_eq(&st_p.next, &st_p.stepped) {
            m = m.grow(st_p.next.profile().clone()).map_err(|_| bad(src))?;
        }
        if m.disk_backed() {
            let mut digest = nb_pow::neuralhash::roots::WeightDigest::of(&m);
            let lo = nb_pow::neuralhash::RES_E_MIN;
            let hi = st_p.model.res_e().max(lo) + LEDGER_RES_E_SPAN;
            if !digest.set_res_e_matching(&st_p.next_root, lo, hi) {
                return Err(bad(src));
            }
            m.set_res_e(digest.res_e());
            return Ok(Arc::new(m));
        }
        let roots = m.weights_tensor_roots();
        let lanes_v: Vec<Option<usize>> = m.profile().tensors().iter().map(|t| t.lane).collect();
        let lo = nb_pow::neuralhash::RES_E_MIN;
        let hi = st_p.model.res_e().max(lo) + LEDGER_RES_E_SPAN;
        let Some(res_e) = (lo..=hi).find(|&r| {
            nb_pow::neuralhash::roots::weights_root_of(&roots, lanes_v.iter().copied(), r) == st_p.next_root
        }) else {
            return Err(bad(src));
        };
        m.set_res_e(res_e);
        Ok(Arc::new(m))
    }

    /// The ticket of an attempt mined on the block whose state is `st` (at `height`), as `ticket`, on a ledger node
    /// with the bound-sum chunks fetched from its source (the node rules). `None` when a chunk could not be had. On a
    /// full node it is `ticket_confirmed`: evidence checks cut blocks and ban peers on it (hard rule 2).
    pub fn ticket_checked(&self, st: &BlockState, height: u32, lane: usize, key: &[u8; 32]) -> Option<[u8; 32]> {
        // A model-free ledger node holds no resident model and does not replay attempts: it cannot check evidence of
        // kinds 1-2, so it returns `None` and the caller relays the message instead.
        if st.model.is_digest() {
            return None;
        }
        let Some(src) = &self.ledger else { return Some(self.ticket_confirmed(st, height, lane, key)) };
        let ds = self.dataset(st.stacked, st.lanes(), lane, height).clone();
        let level = self.verify_bind(height);
        let a = if level == 0 || st.bind.leaves == 0 {
            st.model.attempt_bound_fast(&ds, key, lane, level, &BoundSum::empty())
        } else {
            let (root, leaves) = (st.bind.root, st.bind.leaves);
            let mut fetch = |c: u64| src.bind_chunk(&root, leaves, c);
            st.model.attempt_fetch(&ds, key, lane, level, leaves, &mut fetch)
        };
        (!a.bind_failed()).then(|| a.ticket())
    }

    /// The evaluator of attempts: the configured backend, or the C reference.
    fn evaluator(&self) -> &dyn Evaluator {
        self.evaluator.as_deref().unwrap_or(&Reference)
    }

    /// The ticket of the attempt with key `key` on `lane`, mined on the block whose state is `st` (so its height is
    /// `height`, the block's height plus one): on `M(st)` bound to `Σ*(st)`. A backend error (a device out of service)
    /// falls back to the reference engine (the self-tested CPU engine, else the C reference).
    pub fn ticket(&self, st: &BlockState, height: u32, lane: usize, key: &[u8; 32]) -> [u8; 32] {
        self.outcome(st, height, lane, key).ticket
    }

    /// As `ticket`, with the attempt's `hmax` (what a replay cache keeps per share, the node rules).
    pub fn outcome(&self, st: &BlockState, height: u32, lane: usize, key: &[u8; 32]) -> Outcome {
        let items = [Item { key: *key, lane, dataset: self.dataset(st.stacked, st.lanes(), lane, height).clone() }];
        let bind = Bind { level: self.verify_bind(height), sum: &st.bsum };
        let out = self.evaluator().tickets(&st.model, &st.weights_id, &items, bind);
        let out = out.unwrap_or_else(|_| {
            ReferenceEngine.tickets(&st.model, &st.weights_id, &items, bind).expect("the reference engine evaluates")
        });
        out[0]
    }

    /// Relay-time replay of share records of round `round` (the id of the block whose state is `st`, so their
    /// attempts have height `height`), given as `(key, lane)`, into the evaluator's resident running sum of that round
    /// (the node rules): their outcomes, or `None` when the evaluator keeps no resident sums or failed (the caller
    /// then evaluates the tickets alone, and a block listing them replays the list in full).
    pub fn round_add(
        &self,
        round: &[u8; 32],
        st: &BlockState,
        height: u32,
        records: &[([u8; 32], usize)],
    ) -> Option<Vec<Outcome>> {
        let ev = self.evaluator.as_ref().filter(|e| e.has_resident_sums() && e.in_service())?;
        let items: Vec<Item> = records
            .iter()
            .map(|(key, lane)| Item {
                key: *key,
                lane: *lane,
                dataset: self.dataset(st.stacked, st.lanes(), *lane, height).clone(),
            })
            .collect();
        let bind = Bind { level: self.verify_bind(height), sum: &st.bsum };
        ev.resident_add(round, &st.model, &st.weights_id, &items, bind).ok()
    }

    /// Whether an evaluator's result that the attempt misses `target` holds: confirmed as for a block
    /// (`device_refusal_holds`) when it came from a device in service; the reference's own result holds as it is.
    pub fn refusal_holds(&self, st: &BlockState, height: u32, lane: usize, key: &[u8; 32], target: &Target) -> bool {
        match self.device() {
            Some(device) => self.device_refusal_holds(&device, st, height, lane, key, target, "a relayed attempt"),
            None => true,
        }
    }

    /// The configured evaluator, for a caller that reports a mismatch it found itself (a replay cache's core sample,
    /// the node rules).
    pub fn report_mismatch(&self, why: &str) {
        if let Some(ev) = &self.evaluator {
            ev.report_mismatch(why);
        }
    }

    /// Fills the next model of `st` (block at `height`): `M_next(B) = step(M(B), S_B)` under the download cap, then
    /// the growth transform when an event activates at `height + 2`; `Σ*_next(B)` and the tag-1 root.
    fn advance(&self, st: &mut BlockState, sum: &GradSum, height: u32) {
        let mut next = st.model.clone();
        let mut next_steps = st.steps;
        if sum.count() > 0 {
            let mut m = (*st.model).clone();
            // Independent read-only consumers of the same fully checked gradient sum.
            let profile = st.model.profile();
            let bind = || {
                let b = Arc::new(BoundSum::of_sum(profile, sum));
                let r = BindRef::of(&b);
                (b, r)
            };
            let mut step = || m.step_capped(sum, st.steps, 1, self.max_delta_bytes);
            let (b, r) = std::thread::scope(|scope| {
                if std::env::var_os("NB_LOW_RAM").as_deref() != Some(std::ffi::OsStr::new("1"))
                    && (cfg!(test) || profile.active_params() > 1_000_000)
                    && let Ok(t) = std::thread::Builder::new().name("nb-bound".into()).spawn_scoped(scope, bind)
                {
                    step();
                    return t.join().expect("bound sum preparation");
                }
                step();
                bind()
            });
            next = Arc::new(m);
            next_steps += 1;
            st.bsum_next = b;
            st.bind_next = r;
        }
        st.stepped = next.clone();
        if let Some(p) = st.pending
            && p.height == height + 2
        {
            let profile = match p.kind {
                EventKind::Stack => self.profile(true, 1).clone(),
                EventKind::Split => self.profile(true, 2 * st.lanes()).clone(),
            };
            next = Arc::new(next.grow(profile).expect("the grown profile matches"));
            if p.kind == EventKind::Stack {
                next_steps = 0;
            }
            st.event_applied = true;
        }
        st.next_root = next.weights_root();
        st.next = next;
        st.next_steps = next_steps;
    }

    /// Evaluates the keyed share records on `M(PP)` bound to `Σ*(PP)` (their attempts have height `h`) and sums their
    /// gradients. With `check`, the first record in list order whose ticket misses its target makes the list invalid.
    ///
    /// With `round` (the id of `PP`, whose round the records are) and an evaluator that keeps resident running sums,
    /// the sum is the round's resident sum reconciled with the list (the node rules: only the listed records it does
    /// not hold and the records it holds that are not listed are replayed); it equals a from-scratch replay of the
    /// list. Without one (`round` is `None` for the replays of reorganisations, starts and side branches from
    /// checkpoints, rule 3 of §8.5), or when the evaluator holds no sum of that round, the whole list is replayed.
    /// A sum on the node's engine, else on the CPU reference engine. When the engine was unavailable (remote verifiers
    /// away), the CPU sum stops as soon as it is back and the sum goes to it again (a few times at most). A sum stopped
    /// because its work is no longer wanted (`nb_pow::neuralhash::eval::set_cancel`) is `Unavailable`: not checked, never
    /// a fault of the block.
    fn sum_on_best(&self, run: &SumRun<'_>) -> Result<(GradSum, Vec<Outcome>), ProofError> {
        for _ in 0..4 {
            if let Ok(x) = run(self.evaluator()) {
                return Ok(x);
            }
            let r = match self.evaluator.as_ref().filter(|e| !e.back()) {
                Some(ev) => nb_pow::neuralhash::eval::with_preempt(ev.clone(), || run(&ReferenceEngine)),
                None => run(&ReferenceEngine),
            };
            match r {
                Ok(x) => return Ok(x),
                Err(()) if nb_pow::neuralhash::eval::cancelled() => break,
                // Preempted: the engine is back; the next try sends the sum to it.
                Err(()) => {}
            }
        }
        Err(ProofError::Unavailable("the gradient sum was not computed (cancelled or no engine)"))
    }

    fn sum_shares(
        &self,
        check: bool,
        round: Option<[u8; 32]>,
        keyed: &[([u8; 32], Target, ShareRecord)],
        st_pp: &BlockState,
        h: u32,
    ) -> Result<GradSum, ProofError> {
        let items: Vec<Item> = keyed
            .iter()
            .map(|(key, _, r)| {
                let l = r.lane as usize;
                Item { key: *key, lane: l, dataset: self.dataset(st_pp.stacked, st_pp.lanes(), l, h).clone() }
            })
            .collect();
        let bind = Bind { level: self.verify_bind(h), sum: &st_pp.bsum };
        let run = |e: &dyn Evaluator| -> Result<(GradSum, Vec<Outcome>), ()> {
            let mut sum = GradSum::new(st_pp.model.profile());
            let out = e.add_to_sum(&st_pp.model, &st_pp.weights_id, &items, 1, bind, &mut sum).map_err(|_| ())?;
            e.read_sum(&mut sum).map_err(|_| ())?;
            Ok((sum, out))
        };
        let resident = round.and_then(|r| {
            let ev = self.evaluator.as_ref().filter(|e| e.has_resident_sums() && e.in_service())?;
            ev.resident_list(&r, &st_pp.model, &st_pp.weights_id, &items, bind).ok()
        });
        let (sum, out) = match resident {
            Some(x) => x,
            None => self.sum_on_best(&run)?,
        };
        if check {
            for ((_, t, r), o) in keyed.iter().zip(&out) {
                if !t.admits(&o.ticket) {
                    return Err(ProofError::BadShare(*r));
                }
            }
        }
        Ok(sum)
    }

    /// The next model, `Σ*_next` and tag-1 root of a block at `height` (child of the block whose state is `st_p`,
    /// grandchild of `st_pp`) that would list `shares` and come from lane `lane` at `time`: what a producer commits to.
    /// The shares are not checked against their targets (the producer chose valid ones).
    pub fn commitment_for(
        &self,
        st_p: &BlockState,
        st_pp: &BlockState,
        pp_id: [u8; 32],
        height: u32,
        shares: &[ShareRecord],
    ) -> Result<Vec<u8>, ProofError> {
        let mut sum = GradSum::new(st_pp.model.profile());
        if !shares.is_empty() {
            let ratio = self.share_ratio(st_pp.stacked, height - 1);
            let mut keyed = Vec::with_capacity(shares.len());
            for r in shares {
                let l = r.lane as usize;
                let b = self.lane_bits(st_pp, l).map_err(ProofError::Shape)?;
                let t = share_target(&Target::from_bits(b).map_err(|_| ProofError::Shape("bits"))?, ratio);
                keyed.push((r.key(pp_id, b), t, *r));
            }
            sum = self.sum_shares(false, Some(pp_id), &keyed, st_pp, height - 1)?;
        }
        let mut st = st_p.clone();
        st.model = st_p.next.clone();
        st.steps = st_p.next_steps;
        st.bsum = st_p.bsum_next.clone();
        st.bsum_next = st_p.bsum_next.clone();
        st.bind = st_p.bind_next;
        st.bind_next = st_p.bind_next;
        st.event_applied = false;
        st.a_total += shares.len() as u64 + 1;
        st.a_gen += shares.len() as u64 + 1;
        self.grow(&mut st, height);
        self.advance(&mut st, &sum, height);
        Ok(self.commitment(height, &st_p.model_root, &st.next_root, &st.bind_next.root, &st_p.history.root()))
    }

    /// Growth triggers after the block at `height`, and the activation of an event at `height + 1` (lanes, anchors,
    /// counters; the model itself was grown in the parent's `M_next`). A trigger after block `t` activates at the
    /// smallest multiple of `CHECKPOINT_EVERY` at or above `t + GRADIENT_DELAY`.
    fn grow(&self, st: &mut BlockState, height: u32) {
        if st.pending.is_none() {
            let every = self.checkpoint_every;
            let at = (height + GRADIENT_DELAY).div_ceil(every) * every;
            if !st.stacked && (st.a_total >= self.stack_attempts || self.stack_at.is_some_and(|h| height >= h)) {
                st.pending = Some(Pending { height: at, kind: EventKind::Stack });
            } else if st.stacked && st.lanes() < self.max_lanes {
                let need =
                    if st.generation == 0 { self.root_split_attempts } else { st.lanes() as u64 * self.split_attempts };
                if st.a_gen >= need {
                    st.pending = Some(Pending { height: at, kind: EventKind::Split });
                }
            }
        }
        let Some(p) = st.pending else { return };
        if p.height != height + 1 {
            return;
        }
        // Block a − 1: its model is already the grown one (M_next(a − 2)); the lanes and counters switch here.
        st.pending = None;
        st.event_applied = true;
        st.a_gen = 0;
        match p.kind {
            EventKind::Stack => st.stacked = true,
            EventKind::Split => {
                let k = st.lanes();
                let anchors: Vec<LaneAnchor> = (0..2 * k)
                    .map(|c| LaneAnchor {
                        bits: self.lane_bits(st, c / 2).expect("parent lanes are in range"),
                        time: st.time,
                        count: 0,
                    })
                    .collect();
                st.anchors = anchors;
                st.generation += 1;
                st.lane_run = 0;
            }
        }
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The gradient delay (1.01).
pub const GRADIENT_DELAY: u32 = 2;
/// `COMMIT_VERSION` of the coinbase training commitment.
pub const COMMIT_VERSION: u8 = 1;
/// How far above the input state's `res_e` a ledger node looks for the stepped model's `res_e` (node policy: a step
/// raises it by at most `bitlen(hmax − 1) − 28 ≤ 35`, a stack by 2 more).
const LEDGER_RES_E_SPAN: i32 = 40;

/// A sum of a list on an engine (`sum_on_best`): the sum and the outcomes, or `()` when the engine failed.
type SumRun<'a> = dyn Fn(&dyn Evaluator) -> Result<(GradSum, Vec<Outcome>), ()> + 'a;

#[cfg(test)]
#[test]
fn prepared_identity_follows_only_its_verified_parent() {
    use crate::demo;
    let mut chain = demo::regtest_state(demo::regtest_params_no_growth(1790000000));
    let mut held = vec![];
    for _ in 0..3 {
        let (block, more) = demo::mine(&chain, 0, vec![], chain.valid_shares(held), 600, 3);
        chain.connect_block(&block).unwrap();
        held = more;
    }
    let p = chain.tip_state();
    let mut other = (*p).clone();
    other.next = Arc::new((*p.next).clone());
    let expected = (p.next.model_root(), p.next.weights_id());
    p.prepare_next_identity();
    assert_eq!(p.cached_identity(), Some(expected));
    assert_eq!(other.cached_identity(), None);
    let (block, _) = demo::mine(&chain, 0, vec![], chain.valid_shares(held), 600, 2);
    chain.connect_block(&block).unwrap();
    let tip = chain.tip_state();
    assert_eq!((tip.model_root, tip.weights_id), expected);
}
