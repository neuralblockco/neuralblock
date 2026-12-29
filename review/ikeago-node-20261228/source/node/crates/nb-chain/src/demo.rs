// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Block construction helpers for tests, tools and regtest: parameters on the small test profile R,
//! a genesis, coinbases with the model commitment, and mining of a child of
//! the tip with share records for the following round.

use std::sync::Arc;

use nb_block::{Header, Target};
use nb_pow::neuralhash::{Dataset, Profile};

use crate::block::{Block, ShareRecord};
use crate::params::{ChainParams, DataTree, share_target, subsidy, treasury};
use crate::state::ChainState;
use crate::tx::{LOCK_MLDSA65, Transaction, TxIn, TxOut};

pub const PROFILE_R: &str = include_str!("../../../../params/regtest/profile_R.txt");
pub const PROFILE_R_STACK: &str = include_str!("../../../../params/regtest/profile_R_stack4.txt");
pub const PROFILE_R_STACK_L2: &str = include_str!("../../../../params/regtest/profile_R_stack4_lanes2.txt");
pub const PROFILE_R_STACK_L4: &str = include_str!("../../../../params/regtest/profile_R_stack4_lanes4.txt");

/// The easiest compact target: `0xFFFFFF << 232`.
pub const EASIEST_BITS: u32 = 0xE8FF_FFFF;

/// Lock data of the demo miner and treasury outputs; no key corresponds to them.
pub const MINER_LOCK: [u8; 32] = [0x11; 32];
pub const TREASURY_LOCK: [u8; 32] = [0x22; 32];

/// Regtest parameters: profile R, the test dataset everywhere, the easiest target, small share ratios and growth
/// thresholds so that tests reach the stack event and two lane generations in a few dozen blocks.
pub fn regtest_params(genesis_time: u64) -> ChainParams {
    let base = Profile::parse(PROFILE_R).expect("profile R");
    let ds = Arc::new(Dataset::test(&base, 16));
    ChainParams {
        genesis_time,
        anchor_bits: EASIEST_BITS,
        pow_limit_bits: EASIEST_BITS,
        target_spacing: nb_difficulty::TARGET_SPACING,
        half_life: nb_difficulty::HALF_LIFE,
        max_future: 600,
        treasury_lock: TREASURY_LOCK,
        treasury_lock_type: LOCK_MLDSA65,
        share_ratio: [4, 2],
        share_ratio_at: None,
        stack_attempts: 40,
        stack_at: None,
        root_split_attempts: 20,
        split_attempts: 8,
        max_lanes: 4,
        checkpoint_every: 12,
        verify_bind: 2,
        max_delta_bytes: 64 << 20,
        min_shares_from: None,
        evaluator: None,
        gpu_only: false,
        ledger: None,
        profile_base: base,
        profiles_stacked: [PROFILE_R_STACK, PROFILE_R_STACK_L2, PROFILE_R_STACK_L4]
            .iter()
            .map(|t| Profile::parse(t).expect("regtest profile"))
            .collect(),
        data: DataTree::uniform(ds, 2),
    }
}

/// Regtest parameters whose growth thresholds are never reached.
pub fn regtest_params_no_growth(genesis_time: u64) -> ChainParams {
    let mut p = regtest_params(genesis_time);
    p.stack_attempts = u64::MAX;
    p
}

/// A coinbase for `height` whose witness starts with `LE64(height) || parent_root` only (storage tests: such a block
/// does not connect), paying `miner_amount` to `miner_lock` and the treasury share to the treasury lock; `extra` is
/// appended to the witness as an extranonce.
pub fn coinbase(
    height: u32,
    parent_root: &[u8; 32],
    miner_lock: [u8; 32],
    miner_amount: u64,
    extra: &[u8],
) -> Transaction {
    coinbase_with(ChainParams::coinbase_prefix(height, parent_root), height, miner_lock, miner_amount, extra)
}

/// The same with a given witness prefix (the training commitment of `ChainState::next_commitment`).
pub fn coinbase_with(
    prefix: Vec<u8>,
    height: u32,
    miner_lock: [u8; 32],
    miner_amount: u64,
    extra: &[u8],
) -> Transaction {
    let mut witness = prefix;
    witness.extend_from_slice(extra);
    let t = treasury(height, subsidy(height));
    let mut outputs = vec![TxOut { amount: miner_amount, lock_type: LOCK_MLDSA65, lock_data: miner_lock }];
    if t > 0 {
        outputs.push(TxOut { amount: t, lock_type: LOCK_MLDSA65, lock_data: TREASURY_LOCK });
    }
    Transaction { version: 1, inputs: vec![TxIn { prev_txid: [0u8; 32], prev_index: 0xFFFF_FFFF, witness }], outputs }
}

/// The genesis block of `params`: one coinbase carrying the launch message, paying `miner_lock` (unspendable: the
/// genesis outputs enter no UTXO set).
pub fn genesis(params: &ChainParams, message: &[u8]) -> Block {
    let tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [0u8; 32], prev_index: 0xFFFF_FFFF, witness: message.to_vec() }],
        outputs: vec![TxOut { amount: 0, lock_type: LOCK_MLDSA65, lock_data: [0u8; 32] }],
    };
    let mut b = Block {
        header: Header { version: 1, time: params.genesis_time, bits: params.anchor_bits, ..Default::default() },
        txs: vec![tx],
        shares: Vec::new(),
    };
    b.seal();
    b
}

/// A regtest chain state from its genesis.
pub fn regtest_state(params: ChainParams) -> ChainState {
    let g = genesis(&params, b"NeuralBlock regtest");
    ChainState::from_genesis(params, g).expect("regtest genesis")
}

/// Mines a child of the tip on `lane` with `txs` after its coinbase and the given share list (already ordered, see
/// `ChainState::valid_shares`). The block's time is the tip's plus `spacing`. With `verify_pow` the nonce is searched
/// until the ticket meets the target; without it nonce 0 is used. Also returns `extra` share records of the new
/// block's round (attempts on other nonces with the same parent), for its child to list.
pub fn mine(
    state: &ChainState,
    lane: u8,
    txs: Vec<Transaction>,
    shares: Vec<ShareRecord>,
    spacing: u64,
    extra: usize,
) -> (Block, Vec<ShareRecord>) {
    let height = state.height() + 1;
    let st = state.tip_state();
    let mut b = unmined(state, lane, txs, shares, spacing);
    let bits = b.header.bits;
    let target = Target::from_bits(bits).expect("bits");
    if state.verify_pow {
        while !target.admits(&state.params.ticket(&st, height, lane as usize, &b.header.attempt_key())) {
            b.header.nonce += 1;
        }
    }
    // Further attempts of the same round (same parent, other nonces) that meet the share target.
    let st_target = share_target(&target, state.params.share_ratio(st.stacked, height));
    let mut records = Vec::new();
    let mut h = b.header;
    h.nonce = 1 << 32;
    while records.len() < extra {
        h.nonce += 1;
        if !state.verify_pow || st_target.admits(&state.params.ticket(&st, height, lane as usize, &h.attempt_key())) {
            records.push(ShareRecord::of_header(&h));
        }
    }
    (b, records)
}

/// The next block on `state`'s tip (coinbase with the commitment, `txs`, `shares`, sealed) with nonce 0, not mined.
pub fn unmined(state: &ChainState, lane: u8, txs: Vec<Transaction>, shares: Vec<ShareRecord>, spacing: u64) -> Block {
    let height = state.height() + 1;
    let st = state.tip_state();
    let reward = subsidy(height);
    // A malformed list (tests) gets the bare prefix: the block fails on the list before its commitment is compared.
    let commit =
        state.next_commitment(&shares).unwrap_or_else(|_| ChainParams::coinbase_prefix(height, &st.model_root));
    let cb = coinbase_with(commit, height, MINER_LOCK, reward - treasury(height, reward), &[]);
    let mut all = vec![cb];
    all.extend(txs);
    let bits = state.next_bits(lane as usize).expect("lane bits");
    let mut b = Block {
        header: Header {
            version: 1,
            parent: state.tip_id(),
            time: state.tip_time() + spacing,
            bits,
            lane,
            aflags: state.params.bind_flags(height),
            ..Default::default()
        },
        txs: all,
        shares,
    };
    b.seal();
    b
}

/// A sealed block with the given fields and body, built without a chain state (storage tests: such a block is
/// well formed but does not connect, since its coinbase commits to no model).
pub fn block(parent: [u8; 32], time: impl Into<u64>, bits: u32, nonce: impl Into<u64>, txs: Vec<Transaction>) -> Block {
    let mut b = Block {
        header: Header { version: 1, parent, time: time.into(), bits, nonce: nonce.into(), ..Default::default() },
        txs,
        shares: Vec::new(),
    };
    b.seal();
    b
}
