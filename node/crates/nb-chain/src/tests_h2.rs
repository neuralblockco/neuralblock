//! H2 (resident round sums, the node rules): a block checked from a round's resident running sum reconciled with its
//! list must give byte-identical results to a from-scratch replay of exactly that list. The resident sums here are
//! `HostResident` around the C reference (the same bookkeeping and reconciliation as a device's), so the tests need no
//! GPU.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use nb_pow::neuralhash::eval::{Evaluator, HostResident, Reference};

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
