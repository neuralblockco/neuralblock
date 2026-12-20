//! Regression tests (set B): chain-rule tests for findings of the review and their fixes. A test marked `#[ignore = "BUG: ..."]`
//! states the behaviour the spec requires and fails on the current code.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nb_pow::neuralhash::eval::{Bind, EvalError, Evaluator, Item, Outcome};
use nb_pow::neuralhash::{GradSum, State};

use crate::block::{Block, ShareRecord};
use crate::demo;
use crate::model::ProofError;
use crate::params::{subsidy, treasury};
use crate::state::{ChainError, ChainState};
use crate::work::Work;

const T0: u64 = 1_900_000_000;

fn state(pow: bool) -> ChainState {
    let mut s = demo::regtest_state(demo::regtest_params_no_growth(T0));
    s.verify_pow = pow;
    s
}

/// A chain of `n` blocks, each listing 3 shares of its parent's round, and the records of the tip's round.
fn chain_with_shares(n: usize) -> (Vec<Block>, Vec<ShareRecord>) {
    let mut s = state(true);
    let mut out = Vec::new();
    let mut pending: Vec<ShareRecord> = Vec::new();
    for _ in 0..n {
        let shares = s.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&s, 0, vec![], shares, 600, 3);
        s.connect_block(&b).expect("connect");
        pending = extra;
        out.push(b);
    }
    (out, pending)
}

/// A regtest state whose attempts run on `device`.
fn state_on(device: Arc<dyn Evaluator>) -> ChainState {
    let mut params = demo::regtest_params_no_growth(T0);
    params.evaluator = Some(device);
    let mut s = demo::regtest_state(params);
    s.verify_pow = true;
    s
}

/// The next block on `s` listing `shares`, with a coinbase that lacks the training commitment (`BadCommitment`).
fn bad_commitment_block(s: &ChainState, shares: Vec<ShareRecord>) -> Block {
    let h = s.height() + 1;
    let reward = subsidy(h);
    let mut bad = demo::unmined(s, 0, vec![], shares, 600);
    bad.txs[0] = demo::coinbase(h, &s.tip_state().model_root, demo::MINER_LOCK, reward - treasury(h, reward), b"x");
    bad.seal();
    bad
}

/// A device with one kernel path that has been taken out of service (an audit failed, or `report_mismatch`): every
/// call is an error, so `ChainParams::ticket` and `sum_shares` fall back to the reference engine. Counts its calls.
#[derive(Default)]
struct OutOfService {
    calls: AtomicUsize,
}

impl Evaluator for OutOfService {
    fn tickets(
        &self,
        _state: &State,
        _weights_id: &[u8; 32],
        _items: &[Item],
        _bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(EvalError("out of service".into()))
    }

    fn add_to_sum(
        &self,
        _state: &State,
        _weights_id: &[u8; 32],
        _items: &[Item],
        _sign: i8,
        _bind: Bind,
        _sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(EvalError("out of service".into()))
    }

    fn in_service(&self) -> bool {
        false
    }
}

// Hard rule 2 / the consensus rules fail-closed: once a single-path device is out of service every result comes
// from the reference engine, so a commitment the reference itself refuses is invalid (not `Unavailable`): the block is
// marked invalid and evidence is sent, as on a node without a device.
#[test]
fn a_reference_refusal_on_an_out_of_service_device_is_final() {
    let (blocks, pending) = chain_with_shares(2);
    let device = Arc::new(OutOfService::default());
    let ev: Arc<dyn Evaluator> = device.clone();
    let mut node = state_on(ev);
    for b in &blocks {
        node.connect_block(b).expect("the honest chain (on the reference fallback)");
    }
    assert!(device.calls.load(Ordering::SeqCst) > 0, "the device was asked and refused");
    let shares = node.valid_shares(pending);
    assert_eq!(shares.len(), 3);
    let bad = bad_commitment_block(&node, shares);
    let r = node.connect_block(&bad);
    assert!(matches!(r, Err(ChainError::Proof(ProofError::BadCommitment))), "{r:?}");
}

// the consensus rules: `floor(work / 4)` is exact across all four limbs, the top limb included, and the cap is
// `work + floor(work / 4)` whatever the share work.
#[test]
fn quarter_and_cap_are_exact_at_the_top_limb() {
    let max = Work([u64::MAX; 4]);
    assert_eq!(max.quarter(), Work([u64::MAX, u64::MAX, u64::MAX, u64::MAX >> 2]));
    let w = Work([0, 0, 0, 4]);
    assert_eq!(w.quarter(), Work([0, 0, 0, 1]));
    assert_eq!(Work::block_work(w, Work([0, 0, 0, 9])), Work([0, 0, 0, 9]), "4 + min(9, 5)");
    assert_eq!(Work::block_work(w, Work([5, 0, 0, 0])), Work([5, 0, 0, 4]), "below the cap: all of it");
    // A cap one below a limb boundary: 2^64 + 3 has a quarter of 2^62.
    let w = Work([3, 1, 0, 0]);
    assert_eq!(w.quarter(), Work([1 << 62, 0, 0, 0]));
}

// the consensus rules tag 3: the history leaf takes the block's work before the share cap; chainwork the capped
// value. On regtest a block listing 3 shares is worth 1 + 3 in its leaf and 1 + min(3, 1) in chainwork.
#[test]
fn the_history_leaf_takes_the_uncapped_work() {
    let (blocks, _) = chain_with_shares(3);
    let mut s = state(true);
    for b in &blocks {
        s.connect_block(b).expect("connect");
    }
    assert_eq!(blocks[2].shares.len(), 3);
    assert_eq!(s.chain_work(), Work([5, 0, 0, 0]), "1 + 2 + 2");
    // The tree in the tip's state holds the leaves of blocks 1..=3; their work sums to 1 + 4 + 4.
    let tip = s.tip_state();
    let history = &tip.history;
    assert_eq!(history.leaves, 3);
    assert_eq!(history.work(), Work([9, 0, 0, 0]));
}

/// A two-path device whose both paths say every ticket is all-ones (as for a block whose nonce truly fails). Counts
/// the calls of its second path and `report_mismatch`; its gradients are the reference's.
#[derive(Default)]
struct BothPathsRefuse {
    second_calls: AtomicUsize,
    mismatches: AtomicUsize,
}

impl Evaluator for BothPathsRefuse {
    fn tickets(
        &self,
        _state: &State,
        _weights_id: &[u8; 32],
        items: &[Item],
        _bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Ok(items.iter().map(|_| Outcome { ticket: [0xFF; 32], hmax: 0 }).collect())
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
        nb_pow::neuralhash::eval::Reference.add_to_sum(state, weights_id, items, sign, bind, sum)
    }

    fn has_second_path(&self) -> bool {
        true
    }

    fn tickets_second(
        &self,
        _state: &State,
        _weights_id: &[u8; 32],
        items: &[Item],
        _bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.second_calls.fetch_add(1, Ordering::SeqCst);
        Ok(items.iter().map(|_| Outcome { ticket: [0xFF; 32], hmax: 0 }).collect())
    }

    fn report_mismatch(&self, _why: &str) {
        self.mismatches.fetch_add(1, Ordering::SeqCst);
    }
}

// H1 (review 3): a refused winning attempt on a device with two kernel paths is confirmed by one attempt on the second
// path, not on the CPU: two paths that agree decide, the device is not reported, and the block is refused (`BadPow`).
#[test]
fn a_bad_pow_is_confirmed_on_the_second_path() {
    let (blocks, _) = chain_with_shares(1);
    let device = Arc::new(BothPathsRefuse::default());
    let ev: Arc<dyn Evaluator> = device.clone();
    let mut node = state_on(ev);
    let r = node.connect_block(&blocks[0]);
    assert!(matches!(r, Err(ChainError::Proof(ProofError::BadPow))), "{r:?}");
    assert_eq!(device.second_calls.load(Ordering::SeqCst), 1, "one attempt on the second path");
    assert_eq!(device.mismatches.load(Ordering::SeqCst), 0, "the paths agree");
}

// H4 (review 3): a ticket an evidence check rests on is confirmed: a single-path device whose ticket the reference
// engine refutes is reported, and the reference's ticket is the answer.
#[test]
fn an_evidence_ticket_is_confirmed_by_the_reference_on_a_single_path_device() {
    let (blocks, _) = chain_with_shares(1);
    let mut honest = state(true);
    honest.connect_block(&blocks[0]).expect("block 1");
    let device = Arc::new(FaultySingle::default());
    let mut params = honest.params.clone();
    params.evaluator = Some(device.clone());
    let st = honest.state_at(0).expect("genesis state");
    let key = blocks[0].header.attempt_key();
    let want = honest.params.ticket(&st, 1, 0, &key);
    assert_eq!(params.ticket(&st, 1, 0, &key), [0xFF; 32], "the device alone is wrong");
    assert_eq!(params.ticket_confirmed(&st, 1, 0, &key), want);
    assert_eq!(device.mismatches.load(Ordering::SeqCst), 1);
}

/// A single-path device that returns all-ones tickets (a silent fault); gradients are the reference's.
#[derive(Default)]
struct FaultySingle {
    mismatches: AtomicUsize,
}

impl Evaluator for FaultySingle {
    fn tickets(
        &self,
        _state: &State,
        _weights_id: &[u8; 32],
        items: &[Item],
        _bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Ok(items.iter().map(|_| Outcome { ticket: [0xFF; 32], hmax: 0 }).collect())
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
        nb_pow::neuralhash::eval::Reference.add_to_sum(state, weights_id, items, sign, bind, sum)
    }

    fn report_mismatch(&self, _why: &str) {
        self.mismatches.fetch_add(1, Ordering::SeqCst);
    }
}
