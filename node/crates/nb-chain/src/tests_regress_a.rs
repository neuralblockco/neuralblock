//! Regression tests (set A): chain-rule tests for findings of the review. A test marked `#[ignore = "BUG: ..."]`
//! states the behaviour the spec requires and fails on the current code.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nb_pow::neuralhash::eval::{Bind, EvalError, Evaluator, Item, Outcome, Reference};
use nb_pow::neuralhash::{GradSum, State};

use crate::block::{Block, ShareRecord};
use crate::demo;
use crate::model::ProofError;
use crate::params::{subsidy, treasury};
use crate::state::{ChainError, ChainState};
use crate::tx::{LOCK_MLDSA65, Transaction, TxIn, TxOut};
use crate::work::Work;

const T0: u64 = 1_900_000_000;

fn state(pow: bool) -> ChainState {
    let mut s = demo::regtest_state(demo::regtest_params_no_growth(T0));
    s.verify_pow = pow;
    s
}

/// Mines and connects `n` blocks on lane 0, each listing the extra shares of its parent's round (as in `tests.rs`).
fn grow_chain(s: &mut ChainState, n: usize, shares_per_round: usize) -> Vec<Block> {
    let mut out = Vec::new();
    let mut pending: Vec<ShareRecord> = Vec::new();
    for _ in 0..n {
        let shares = s.valid_shares(pending.clone());
        let (b, extra) = demo::mine(s, 0, vec![], shares, 600, shares_per_round);
        s.connect_block(&b).expect("connect");
        pending = extra;
        out.push(b);
    }
    out
}

// the consensus rules: block_work = work(target) + min(share_work, work(target) + floor(work(target) / 4)).
// On regtest the easiest target has work 1 and every clamped share target work 1, so a block listing 3 shares is
// worth 1 + min(3, 1) = 2, and the chain 1 + 2 + 2 = 5.
#[test]
fn share_work_is_capped_at_five_quarters_of_the_block_work() {
    let mut s = state(false);
    let blocks = grow_chain(&mut s, 3, 3);
    assert!(blocks[0].shares.is_empty() && blocks[1].shares.len() == 3 && blocks[2].shares.len() == 3);
    let w = Work::of_bits(demo::EASIEST_BITS).unwrap();
    assert_eq!(w, Work([1, 0, 0, 0]));
    assert_eq!(s.work_at(1), Work([1, 0, 0, 0]));
    assert_eq!(s.work_at(2), Work([3, 0, 0, 0]), "block 2: 1 + min(3, 1)");
    assert_eq!(s.chain_work(), Work([5, 0, 0, 0]), "blocks 2 and 3 are worth 2 each");
}

// the consensus rules: the cap is work + floor(work / 4), exact in 256-bit integers, across limbs.
#[test]
fn block_work_cap_arithmetic() {
    let t = Work([1000, 0, 0, 0]);
    assert_eq!(Work::block_work(t, Work::ZERO), t);
    assert_eq!(Work::block_work(t, Work([200, 0, 0, 0])), Work([1200, 0, 0, 0]));
    assert_eq!(Work::block_work(t, Work([1250, 0, 0, 0])), Work([2250, 0, 0, 0]));
    assert_eq!(Work::block_work(t, Work([5000, 0, 0, 0])), Work([2250, 0, 0, 0]));
    assert_eq!(Work([7, 0, 0, 0]).quarter(), Work([1, 0, 0, 0]));
    assert_eq!(Work([0, 3, 0, 1]).quarter(), Work([3 << 62, 0, 1 << 62, 0]));
}

/// A device evaluator with a silent fault on its main path: every ticket is all-ones (above any target); gradients
/// are right. One kernel path. Counts `report_mismatch`.
#[derive(Default)]
struct FaultyDevice {
    mismatches: AtomicUsize,
}

impl Evaluator for FaultyDevice {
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
        Reference.add_to_sum(state, weights_id, items, sign, bind, sum)
    }

    fn report_mismatch(&self, _why: &str) {
        self.mismatches.fetch_add(1, Ordering::SeqCst);
    }
}

/// A correct device (the reference's results) with one or two kernel paths; counts the calls on its second path
/// and `report_mismatch`.
#[derive(Default)]
struct CountingDevice {
    two_paths: bool,
    second_calls: AtomicUsize,
    mismatches: AtomicUsize,
}

impl Evaluator for CountingDevice {
    fn tickets(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Reference.tickets(state, weights_id, items, bind)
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
        Reference.add_to_sum(state, weights_id, items, sign, bind, sum)
    }

    fn report_mismatch(&self, _why: &str) {
        self.mismatches.fetch_add(1, Ordering::SeqCst);
    }

    fn has_second_path(&self) -> bool {
        self.two_paths
    }

    fn tickets_second(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.second_calls.fetch_add(1, Ordering::SeqCst);
        Reference.tickets(state, weights_id, items, bind)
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
        self.second_calls.fetch_add(1, Ordering::SeqCst);
        Reference.add_to_sum(state, weights_id, items, sign, bind, sum)
    }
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

// Hard rule 2 and nb-pow's eval.rs contract: nothing is refused on a device result the reference would not give. A
// node whose replay device silently returns a wrong ticket must not refuse a valid block (the node would mark it
// invalid for good in invalid.dat and send evidence against it); the device is reported.
#[test]
fn a_device_result_alone_does_not_refuse_a_valid_block() {
    let mut honest = state(true);
    let blocks = grow_chain(&mut honest, 1, 0);
    let device = Arc::new(FaultyDevice::default());
    let ev: Arc<dyn Evaluator> = device.clone();
    let mut node = state_on(ev);
    assert_eq!(node.chain_id, honest.chain_id);
    let r = node.connect_block(&blocks[0]);
    assert!(r.is_ok(), "a valid block refused on the device's ticket: {r:?}");
    assert_eq!(device.mismatches.load(Ordering::SeqCst), 1, "the refuted device is reported");
    // A block the reference refuses (here a coinbase without the training commitment) stays refused, with the
    // reference's reason: the device's BadPow is refuted by one reference attempt, then the block is checked again
    // without the faulty path.
    let bad = bad_commitment_block(&node, Vec::new());
    let r = node.connect_block(&bad);
    assert!(matches!(r, Err(ChainError::Proof(ProofError::BadCommitment))), "{r:?}");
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

// DoS bound of the confirmation: a forged block whose share list is fine but whose commitment is wrong is refused on
// the device's second kernel path (two independent paths agree), without a CPU replay of its list and without
// reporting the device.
#[test]
fn a_bad_commitment_is_confirmed_on_the_second_path_not_the_cpu() {
    let (blocks, pending) = chain_with_shares(2);
    let device = Arc::new(CountingDevice { two_paths: true, ..Default::default() });
    let ev: Arc<dyn Evaluator> = device.clone();
    let mut node = state_on(ev);
    for b in &blocks {
        node.connect_block(b).expect("the honest chain");
    }
    assert_eq!(device.second_calls.load(Ordering::SeqCst), 0, "no refusal so far");
    let shares = node.valid_shares(pending);
    assert_eq!(shares.len(), 3);
    let bad = bad_commitment_block(&node, shares);
    let r = node.connect_block(&bad);
    assert!(matches!(r, Err(ChainError::Proof(ProofError::BadCommitment))), "{r:?}");
    assert!(device.second_calls.load(Ordering::SeqCst) > 0, "confirmed on the second path");
    assert_eq!(device.mismatches.load(Ordering::SeqCst), 0, "the paths agree: no reference replay, no report");
}

// On a device with one kernel path a device refusal of the commitment cannot be confirmed without a CPU replay of the
// list: the block is not checked (`Unavailable`), neither accepted nor invalid, and no CPU replay runs.
#[test]
fn a_bad_commitment_on_a_single_path_device_is_not_checked() {
    let (blocks, pending) = chain_with_shares(2);
    let device = Arc::new(CountingDevice::default());
    let ev: Arc<dyn Evaluator> = device.clone();
    let mut node = state_on(ev);
    for b in &blocks {
        node.connect_block(b).expect("the honest chain");
    }
    let tip = node.tip_id();
    let shares = node.valid_shares(pending);
    let bad = bad_commitment_block(&node, shares);
    let r = node.connect_block(&bad);
    assert!(matches!(r, Err(ChainError::Proof(ProofError::Unavailable(_)))), "{r:?}");
    assert_eq!(node.tip_id(), tip);
    assert_eq!(device.second_calls.load(Ordering::SeqCst), 0);
    assert_eq!(device.mismatches.load(Ordering::SeqCst), 0);
}

// Local storage robustness: a state file cut anywhere is refused with an error (no panic, no state).
#[test]
fn a_truncated_snapshot_is_refused_at_every_cut() {
    let mut s = state(false);
    grow_chain(&mut s, 12, 1);
    assert!(s.at_checkpoint());
    let mut bytes = Vec::new();
    s.write_snapshot(&mut bytes).unwrap();
    let blocks: Vec<Block> = (0..=12).map(|h| s.block_at(h).clone()).collect();
    let n = bytes.len();
    for cut in [0, 7, 8, 44, 76, 77, n / 7, n / 3, n / 2, n - 33, n - 32, n - 1] {
        let r = ChainState::read_snapshot(s.params.clone(), blocks.clone(), &mut &bytes[..cut]);
        assert!(r.is_err(), "a snapshot cut at {cut} of {n} bytes was read");
    }
    assert!(ChainState::read_snapshot(s.params.clone(), blocks, &mut &bytes[..]).is_ok());
}

// Malleability: a transaction (and so a block) has one encoding; a witness length written as a non-canonical varint
// does not decode.
#[test]
fn a_non_canonical_witness_length_does_not_decode() {
    let tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [3; 32], prev_index: 0, witness: vec![7; 5] }],
        outputs: vec![TxOut { amount: 1, lock_type: LOCK_MLDSA65, lock_data: [1; 32] }],
    };
    let enc = tx.encode();
    // version (1) | n_in (1) | prev_txid (32) | prev_index (4) | witness length at offset 38
    assert_eq!(enc[38], 5);
    let mut bad = enc[..38].to_vec();
    bad.extend_from_slice(&[0xFD, 5, 0]);
    bad.extend_from_slice(&enc[39..]);
    assert!(Transaction::decode(&bad).is_err());
    assert_eq!(Transaction::decode(&enc).unwrap(), tx);
}
