//! H2 (resident round sums, the node rules): a block checked from a round's resident running sum reconciled with its
//! list must give byte-identical results to a from-scratch replay of exactly that list. The resident sums here are
//! `HostResident` around the C reference (the same bookkeeping and reconciliation as a device's), so the tests need no
//! GPU.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use nb_pow::neuralhash::eval::{Bind, EvalError, Evaluator, HostResident, Item, Outcome, Reference};
use nb_pow::neuralhash::{GradSum, State};

use crate::block::{Block, ShareRecord};
use crate::demo;
use crate::state::ChainState;

const T0: u64 = 1_900_000_000;

/// A regtest chain state without growth; `ev` its evaluator (none: the C reference).
fn state_with(ev: Option<Arc<dyn Evaluator>>) -> ChainState {
    let mut params = demo::regtest_params_no_growth(T0);
    params.evaluator = ev;
    let mut s = demo::regtest_state(params);
    s.verify_pow = true;
    s
}

/// Relay-time replay on `s` of `records` of the round of the tip's parent (the round the next block lists) into the
/// evaluator's resident sum; the outcomes' count.
fn relay(s: &ChainState, records: &[ShareRecord]) -> usize {
    let pp = s.tip().header.parent;
    let Some((st, h)) = s.share_round(&pp) else { return 0 };
    let keys: Vec<([u8; 32], usize)> = records
        .iter()
        .map(|r| {
            let bits = s.params.lane_bits(&st, r.lane as usize).expect("lane bits");
            (r.key(pp, bits), r.lane as usize)
        })
        .collect();
    s.params.round_add(&pp, &st, h, &keys).expect("the resident sum takes the records").len()
}

/// The roots a block's check leaves in the tip state: `model_root(B)`, `weights_root(M_next(B))` and
/// `bind_root(Σ*_next(B))`.
fn roots(s: &ChainState) -> ([u8; 32], [u8; 32], [u8; 32]) {
    let tip = s.tip_state();
    (tip.model_root, tip.next_root, tip.bind_next.root)
}

/// `pick(i, n)`: which of the `n` candidate records of a round a scenario relays (`relayed`) and which the block lists
/// (`listed`).
struct Scenario {
    relayed: fn(usize, usize) -> bool,
    listed: fn(usize, usize) -> bool,
}

/// Builds the same chain twice, from scratch (no evaluator) and with resident round sums fed at relay time, and checks
/// that every block connects on both with byte-identical model, next-weights and bound-sum roots.
fn same_both_ways(sc: Scenario, blocks: usize, per_round: usize) -> usize {
    let plain_ev: Option<Arc<dyn Evaluator>> = None;
    let mut plain = state_with(plain_ev);
    let host = Arc::new(HostResident::new(Arc::new(Reference)));
    let ev: Arc<dyn Evaluator> = host.clone();
    let mut res = state_with(Some(ev));
    let mut candidates: Vec<ShareRecord> = Vec::new();
    for _ in 0..blocks {
        let all = plain.valid_shares(candidates.clone());
        let n = all.len();
        let listed: Vec<ShareRecord> =
            all.iter().enumerate().filter(|(i, _)| (sc.listed)(*i, n)).map(|(_, r)| *r).collect();
        let relayed: Vec<ShareRecord> =
            all.iter().enumerate().filter(|(i, _)| (sc.relayed)(*i, n)).map(|(_, r)| *r).collect();
        if !relayed.is_empty() {
            assert_eq!(relay(&res, &relayed), relayed.len());
        }
        let (b, extra) = demo::mine(&plain, 0, vec![], listed, 600, per_round);
        plain.connect_block(&b).expect("from scratch");
        res.connect_block(&b).expect("from the resident sum");
        assert_eq!(roots(&res), roots(&plain), "block {} differs", plain.height());
        candidates = extra;
    }
    host.replayed.load(Ordering::Relaxed)
}

// Every relayed record listed (no reconciliation replay).
#[test]
fn a_list_of_relayed_records_equals_the_replay() {
    let used = same_both_ways(Scenario { relayed: |_, _| true, listed: |_, _| true }, 5, 4);
    assert!(used > 0, "the resident sums were used");
}

// Relayed records the block leaves out are subtracted (rule: replayed again with sign -1).
#[test]
fn records_left_out_are_subtracted_exactly() {
    same_both_ways(Scenario { relayed: |_, _| true, listed: |i, _| i % 3 != 1 }, 5, 6);
}

// Listed records never relayed are added at block time.
#[test]
fn listed_records_not_relayed_are_added_exactly() {
    same_both_ways(Scenario { relayed: |i, _| i % 2 == 0, listed: |_, _| true }, 5, 6);
}

// Both at once, and a block that lists nothing of a relayed round.
#[test]
fn mixed_and_empty_lists_equal_the_replay() {
    same_both_ways(Scenario { relayed: |i, _| i % 3 != 0, listed: |i, _| i % 2 == 0 }, 5, 6);
    same_both_ways(Scenario { relayed: |_, _| true, listed: |_, _| false }, 4, 4);
}

// A competing list of the same round: a template's commitment moves the resident sum to its list first; the block's
// own list then reconciles from there and still equals the replay.
#[test]
fn a_competing_list_reconciles_from_the_previous_one() {
    let plain_ev: Option<Arc<dyn Evaluator>> = None;
    let mut plain = state_with(plain_ev);
    let host = Arc::new(HostResident::new(Arc::new(Reference)));
    let ev: Arc<dyn Evaluator> = host.clone();
    let mut res = state_with(Some(ev));
    let mut candidates: Vec<ShareRecord> = Vec::new();
    for _ in 0..4 {
        let all = plain.valid_shares(candidates.clone());
        if !all.is_empty() {
            relay(&res, &all);
            // The template lists the first half; the block that arrives lists the second half and one of the first.
            let half = all.len() / 2;
            let template: Vec<ShareRecord> = all[..half].to_vec();
            let from_scratch = plain.next_commitment(&template).expect("template commitment");
            assert_eq!(res.next_commitment(&template).expect("from the resident sum"), from_scratch);
        }
        let listed: Vec<ShareRecord> =
            all.iter().enumerate().filter(|(i, _)| *i == 0 || *i >= all.len() / 2).map(|(_, r)| *r).collect();
        let (b, extra) = demo::mine(&plain, 0, vec![], listed, 600, 6);
        plain.connect_block(&b).expect("from scratch");
        res.connect_block(&b).expect("from the resident sum");
        assert_eq!(roots(&res), roots(&plain));
        candidates = extra;
    }
}

// Rule 3 of §8.5: replays without the check (reorganisations, starts, checkpoints) never use the resident sums; a
// chain replayed that way on a resident-sum evaluator holding nothing gives the same roots.
#[test]
fn replays_without_the_check_do_not_need_resident_sums() {
    let plain_ev: Option<Arc<dyn Evaluator>> = None;
    let mut plain = state_with(plain_ev);
    let mut blocks: Vec<Block> = Vec::new();
    let mut candidates: Vec<ShareRecord> = Vec::new();
    for _ in 0..4 {
        let all = plain.valid_shares(candidates.clone());
        let (b, extra) = demo::mine(&plain, 0, vec![], all, 600, 4);
        plain.connect_block(&b).unwrap();
        blocks.push(b);
        candidates = extra;
    }
    let host = Arc::new(HostResident::new(Arc::new(Reference)));
    let ev: Arc<dyn Evaluator> = host.clone();
    let mut res = state_with(Some(ev));
    res.verify_pow = false;
    for b in &blocks {
        res.connect_block(b).expect("replay");
    }
    assert_eq!(roots(&res), roots(&plain));
    assert_eq!(host.replayed.load(Ordering::Relaxed), 0, "no resident sum was touched");
}

// --- The mainnet side-block crash fix (2026-12-27): part 1, the `resident_ok` gate of `verify_block`. ---

/// Wraps an evaluator and records whether its resident running sums were consulted (`resident_list`).
struct Spy {
    inner: Arc<dyn Evaluator>,
    listed: AtomicBool,
}

impl Evaluator for Spy {
    fn tickets(&self, s: &State, w: &[u8; 32], i: &[Item], b: Bind) -> Result<Vec<Outcome>, EvalError> {
        self.inner.tickets(s, w, i, b)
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
        self.inner.add_to_sum(s, w, i, g, b, sum)
    }
    fn has_resident_sums(&self) -> bool {
        self.inner.has_resident_sums()
    }
    fn resident_add(
        &self,
        r: &[u8; 32],
        s: &State,
        w: &[u8; 32],
        i: &[Item],
        b: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.inner.resident_add(r, s, w, i, b)
    }
    fn resident_list(
        &self,
        r: &[u8; 32],
        s: &State,
        w: &[u8; 32],
        i: &[Item],
        b: Bind,
    ) -> Result<(GradSum, Vec<Outcome>), EvalError> {
        self.listed.store(true, Ordering::SeqCst);
        self.inner.resident_list(r, s, w, i, b)
    }
}

// Critical: a side block (parent != tip) is verified with `resident_ok = false`. That path must never reconcile
// against the tip's resident running sum — on a device the reconcile of a side block's state is where the attempt
// reads out of bounds and the node aborts (the mainnet SIGSEGV). It takes the full-replay path instead. The tip's own
// next block (`resident_ok = true`) still reuses the resident sum. Both must be byte-identical to a from-scratch
// replay. Here the resident sums are `HostResident` around the C reference, so no GPU is needed; a `Spy` records
// whether the resident sum was touched.
#[test]
fn resident_ok_false_bypasses_the_resident_sum_and_stays_exact() {
    let mut plain = state_with(None);
    let host = Arc::new(HostResident::new(Arc::new(Reference)));
    let spy = Arc::new(Spy { inner: host.clone(), listed: AtomicBool::new(false) });
    let ev: Arc<dyn Evaluator> = spy.clone();
    let mut res = state_with(Some(ev));
    // A few blocks, each round relayed, so the round under test has a populated resident sum.
    let mut candidates: Vec<ShareRecord> = Vec::new();
    for _ in 0..3 {
        let all = plain.valid_shares(candidates.clone());
        if !all.is_empty() {
            assert_eq!(relay(&res, &all), all.len());
        }
        let (b, extra) = demo::mine(&plain, 0, vec![], all, 600, 6);
        plain.connect_block(&b).expect("from scratch");
        res.connect_block(&b).expect("resident");
        candidates = extra;
    }
    let all = plain.valid_shares(candidates.clone());
    assert!(!all.is_empty(), "the round under test has shares");
    assert_eq!(relay(&res, &all), all.len());
    let (b, _) = demo::mine(&plain, 0, vec![], all, 600, 0);
    let want = plain.verify_block(&b).expect("from-scratch verify").0;

    let height = res.height();
    let st_p = res.tip_state();
    let st_pp = res.state_at(height - 1).expect("grandparent state");
    let parent = res.tip().header;

    // The side-block path: resident_ok = false. Must take the full replay, never the resident sum.
    spy.listed.store(false, Ordering::SeqCst);
    let got_false = res
        .params
        .verify_block(res.verify_pow, false, &b, &parent, height + 1, &st_p, &st_pp)
        .expect("full-replay verify")
        .0;
    assert!(!spy.listed.load(Ordering::SeqCst), "resident_ok=false must never reconcile against the resident sum");

    // The tip's own next block: resident_ok = true. Reuses the resident sum.
    spy.listed.store(false, Ordering::SeqCst);
    let got_true = res
        .params
        .verify_block(res.verify_pow, true, &b, &parent, height + 1, &st_p, &st_pp)
        .expect("resident verify")
        .0;
    assert!(spy.listed.load(Ordering::SeqCst), "resident_ok=true reuses the resident sum");

    assert_eq!(
        (got_false.model_root, got_false.next_root, got_false.bind_next.root),
        (want.model_root, want.next_root, want.bind_next.root),
        "the full-replay path (a side block) is byte-exact"
    );
    assert_eq!(
        (got_true.model_root, got_true.next_root, got_true.bind_next.root),
        (want.model_root, want.next_root, want.bind_next.root),
        "the resident path (the tip's next block) is byte-exact"
    );
}

// Gaming/fraud: a run of side blocks that all reuse a round the resident sum holds must never wedge or crash the
// evaluator. Each is verified on the full-replay path (resident_ok = false); none touches the resident sum, and the
// tip's own next block still reconciles from it afterwards, byte-exact. (On a device this is the spam that aborted the
// node; off the resident path it cannot.)
#[test]
fn side_block_spam_cannot_stall_or_corrupt_the_resident_sum() {
    let mut plain = state_with(None);
    let host = Arc::new(HostResident::new(Arc::new(Reference)));
    let spy = Arc::new(Spy { inner: host.clone(), listed: AtomicBool::new(false) });
    let ev: Arc<dyn Evaluator> = spy.clone();
    let mut res = state_with(Some(ev));
    let mut candidates: Vec<ShareRecord> = Vec::new();
    for _ in 0..3 {
        let all = plain.valid_shares(candidates.clone());
        if !all.is_empty() {
            assert_eq!(relay(&res, &all), all.len());
        }
        let (b, extra) = demo::mine(&plain, 0, vec![], all, 600, 6);
        plain.connect_block(&b).expect("from scratch");
        res.connect_block(&b).expect("resident");
        candidates = extra;
    }
    let all = plain.valid_shares(candidates.clone());
    assert!(!all.is_empty());
    assert_eq!(relay(&res, &all), all.len());
    let (b, _) = demo::mine(&plain, 0, vec![], all, 600, 0);
    let want = plain.verify_block(&b).expect("from-scratch verify").0;

    let height = res.height();
    let st_p = res.tip_state();
    let st_pp = res.state_at(height - 1).expect("grandparent state");
    let parent = res.tip().header;

    // Many side-block verifications in a row, all on the full-replay path.
    for _ in 0..16 {
        spy.listed.store(false, Ordering::SeqCst);
        let got = res
            .params
            .verify_block(res.verify_pow, false, &b, &parent, height + 1, &st_p, &st_pp)
            .expect("a side block verifies cleanly, never aborts")
            .0;
        assert!(!spy.listed.load(Ordering::SeqCst), "a side block never touches the resident sum");
        assert_eq!(
            (got.model_root, got.next_root, got.bind_next.root),
            (want.model_root, want.next_root, want.bind_next.root),
            "each side-block verify is byte-exact"
        );
    }

    // The resident sum is untouched: the tip's own next block still reconciles from it, byte-exact.
    spy.listed.store(false, Ordering::SeqCst);
    let got_true = res
        .params
        .verify_block(res.verify_pow, true, &b, &parent, height + 1, &st_p, &st_pp)
        .expect("resident verify after the spam")
        .0;
    assert!(spy.listed.load(Ordering::SeqCst), "the resident sum is still usable");
    assert_eq!(
        (got_true.model_root, got_true.next_root, got_true.bind_next.root),
        (want.model_root, want.next_root, want.bind_next.root),
        "the resident sum was not corrupted by the side-block spam"
    );
}

// Save-on-shutdown (2026-12-27): a snapshot taken at a non-checkpoint tip must load back at the tip, so the next
// start replays nothing. regtest's checkpoint_every is 12, so a tip at height 5 is not a checkpoint; snapshot_tip
// still captures it, and read_snapshot restores a state whose height is the tip (open_state would then re-check 0
// blocks).
#[test]
fn snapshot_tip_round_trips_at_a_non_checkpoint_height() {
    let mut chain = demo::regtest_state(demo::regtest_params_no_growth(T0));
    chain.verify_pow = true;
    let mut cands: Vec<ShareRecord> = Vec::new();
    for _ in 0..5 {
        let all = chain.valid_shares(cands.clone());
        let (b, extra) = demo::mine(&chain, 0, vec![], all, 600, 4);
        chain.connect_block(&b).expect("connect");
        cands = extra;
    }
    assert!(!chain.at_checkpoint(), "height {} must not be a checkpoint (checkpoint_every 12)", chain.height());
    let tip_h = chain.height();
    let tip_id = chain.tip_id();
    let snap = chain.snapshot_tip().expect("a snapshot at a non-checkpoint tip");
    assert_eq!(snap.height(), tip_h, "the snapshot names the tip height");
    let mut buf = Vec::new();
    snap.write(&mut buf).expect("serialize");
    let blocks: Vec<Block> = (0..=tip_h).map(|h| chain.block_at(h).clone()).collect();
    let loaded = ChainState::read_snapshot(demo::regtest_params_no_growth(T0), blocks, &mut &buf[..])
        .expect("read the tip snapshot back");
    assert_eq!(loaded.height(), tip_h, "the tip snapshot loads at the tip: the next start replays nothing");
    assert_eq!(loaded.tip_id(), tip_id, "same tip id");
}
