//! Consensus and policy edges at the node, in the manner of Bitcoin Core's `mempool_*`, `feature_block` and
//! `p2p_invalid_block`: coinbase maturity through the mempool at 199/200 confirmations, `MIN_OUTPUT` and the fee floor
//! at their boundaries, duplicate inputs and value overflow in the mempool, median-time-past and the 600 s future limit
//! for blocks from peers, the `MAX_LISTED` share cap, a block found invalid staying refused across a restart, and the
//! block store following the chain when evidence cuts a block out.

mod common;

use std::path::Path;

use common::{Builder, open_with, temp_dir, test_network};
use nb_block::Target;
use nb_chain::params::{COINBASE_MATURITY, share_target};
use nb_chain::tx::{LOCK_MLDSA65, MlDsa65Key, Transaction, TxIn, TxOut};
use nb_chain::{Block, OutPoint, ShareRecord, demo};
use nb_node::evidence::Evidence;
use nb_node::params::NetworkParams;
use nb_node::{BlockOutcome, Node, NodeError};
use nb_work::mempool::MIN_OUTPUT;

fn signed(
    chain_id: &[u8; 32],
    sk: &MlDsa65Key,
    inputs: &[OutPoint],
    spent: &[TxOut],
    outputs: Vec<TxOut>,
) -> Transaction {
    let mut tx = Transaction {
        version: 1,
        inputs: inputs
            .iter()
            .map(|op| TxIn { prev_txid: op.txid, prev_index: op.index, witness: Vec::new() })
            .collect(),
        outputs,
    };
    for (i, out) in spent.iter().enumerate() {
        let msg = tx.sighash(chain_id, i as u32, out);
        tx.inputs[i].witness = sk.witness(&msg, [0u8; 32]);
    }
    tx
}

fn to(sk: &MlDsa65Key, amount: u64) -> TxOut {
    TxOut { amount, lock_type: LOCK_MLDSA65, lock_data: sk.lock_data() }
}

// Mempool policy at its boundaries: a coinbase output is refused for the next block at 199 confirmations and taken at
// 200; an output of MIN_OUTPUT - 1 is refused and MIN_OUTPUT taken; a fee of one base unit per byte minus one is
// refused and exactly one per byte taken; duplicate inputs and outputs that overflow u64 are refused; a second spend of
// a held output conflicts.
#[test]
fn mempool_maturity_dust_and_fee_boundaries() {
    let dir = temp_dir("edge-mempool");
    let node = open_with(&dir, test_network(), false);
    let sk = MlDsa65Key::from_seed([41; 32]);
    let mut b = Builder::new();
    let first = b.next_with(600, Some(sk.lock_data()), Vec::new());
    node.accept_block(first.clone()).unwrap();
    for blk in b.blocks((COINBASE_MATURITY - 2) as usize, 600) {
        node.accept_block(blk).unwrap();
    }
    assert_eq!(node.height(), COINBASE_MATURITY - 1);
    let op = OutPoint { txid: first.txs[0].txid(), index: 0 };
    let spent = node.utxo(&op).expect("coinbase output").as_txout();
    let amount = spent.amount;
    let id = node.chain_id();
    let pay = |outs: &[u64]| {
        signed(&id, &sk, &[op], std::slice::from_ref(&spent), outs.iter().map(|a| to(&sk, *a)).collect())
    };

    // The next block is 200: the output of block 1 would have 199 confirmations there.
    assert!(node.accept_tx(pay(&[amount - 100_000])).is_err(), "immature for the next block");
    node.accept_block(b.next(600)).unwrap();
    let bytes = pay(&[MIN_OUTPUT, amount - MIN_OUTPUT - 1]).encode().len() as u64;
    assert!(node.accept_tx(pay(&[MIN_OUTPUT - 1, amount - MIN_OUTPUT + 1 - bytes])).is_err(), "below MIN_OUTPUT");
    assert!(node.accept_tx(pay(&[MIN_OUTPUT, amount - MIN_OUTPUT - (bytes - 1)])).is_err(), "fee one under the floor");
    let dup = signed(&id, &sk, &[op, op], &[spent.clone(), spent.clone()], vec![to(&sk, 2 * amount - 200_000)]);
    assert!(node.accept_tx(dup).is_err(), "the same input twice");
    assert!(node.accept_tx(pay(&[u64::MAX, u64::MAX])).is_err(), "outputs that overflow u64");
    assert!(node.mempool_ids().is_empty());
    let good = pay(&[MIN_OUTPUT, amount - MIN_OUTPUT - bytes]);
    let txid = node.accept_tx(good.clone()).expect("exactly MIN_OUTPUT and one base unit per byte");
    assert_eq!(node.mempool_ids(), vec![txid]);
    assert!(node.accept_tx(pay(&[MIN_OUTPUT, amount - MIN_OUTPUT - bytes - 1])).is_err(), "a conflicting spend");
    assert_eq!(node.accept_tx(good).unwrap(), txid, "the same transaction again is accepted as held");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// Time rules for a block from a peer: its time must be above the median of the last 11 (equal is refused) and at most
// 600 s past the node's clock; a refused time is not proof of anything (the block is not marked invalid).
#[test]
fn median_time_past_and_the_future_limit() {
    let dir = temp_dir("edge-time");
    let node = open_with(&dir, test_network(), false);
    let mut b = Builder::new();
    for blk in b.blocks(11, 600) {
        node.accept_block(blk).unwrap();
    }
    let mut times: Vec<u64> = (1..=11).map(|h| node.header_at(h).unwrap().time).collect();
    times.sort_unstable();
    let median = times[5];
    let at = |b: &Builder, time: u64| {
        let mut x = demo::unmined(&b.state, 0, vec![], vec![], 600);
        x.header.time = time;
        x
    };
    let stale = at(&b, median);
    assert!(matches!(node.accept_block(stale.clone()), Err(NodeError::Header(_))), "time equal to the median");
    assert!(!node.is_rejected(&stale.id(), &stale.header.parent));
    let back = at(&b, median + 1);
    assert!(back.header.time < node.header_at(11).unwrap().time, "earlier than the tip, above the median");
    assert!(matches!(node.accept_block(back.clone()), Ok(BlockOutcome::Connected { height: 12 })));
    b.state.connect_block(&back).unwrap();
    let now = nb_node::node::now();
    let ahead = at(&b, now + 700);
    assert!(matches!(node.accept_block(ahead.clone()), Err(NodeError::Header(_))), "700 s ahead");
    assert!(!node.is_rejected(&ahead.id(), &ahead.header.parent), "not invalid, only early");
    let near = at(&b, now + 500);
    assert!(matches!(node.accept_block(near), Ok(BlockOutcome::Connected { height: 13 })), "500 s ahead");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The next block of `b` listing `count` records of its round (sorted by key), mined or not.
fn listing(b: &Builder, count: usize) -> Block {
    let s = &b.state;
    let q = s.tip().header.parent;
    let bits = s.params.lane_bits(&s.state_at(s.height() - 1).unwrap(), 0).unwrap();
    let mut v = b.pending.clone();
    v.sort_by_key(|r| r.key(q, bits));
    v.truncate(count);
    demo::unmined(s, 0, vec![], v, 600)
}

// Share-list limits from a peer: MAX_LISTED + 1 records is refused before any attempt (a proof fault), a duplicated
// record and records out of key order are refused, and exactly MAX_LISTED connects.
#[test]
fn share_lists_at_and_over_max_listed() {
    let dir = temp_dir("edge-listed");
    let node = open_with(&dir, test_network(), false);
    let mut b = Builder::new();
    b.shares = 12;
    for blk in b.blocks(2, 600) {
        node.accept_block(blk).unwrap();
    }
    let max = node.network().chain.max_listed(false, 0);
    assert_eq!(b.pending.len(), 12);
    let over = listing(&b, max + 1);
    assert_eq!(over.shares.len(), max + 1);
    assert!(matches!(node.accept_block(over), Err(NodeError::BadProof(_))), "MAX_LISTED + 1");
    let mut dup = listing(&b, 2);
    dup.shares[1] = dup.shares[0];
    dup.seal();
    assert!(matches!(node.accept_block(dup), Err(NodeError::BadProof(_))), "a duplicated record");
    let mut reversed = listing(&b, 3);
    reversed.shares.reverse();
    reversed.seal();
    assert!(matches!(node.accept_block(reversed), Err(NodeError::BadProof(_))), "records out of key order");
    let exact = listing(&b, max);
    assert!(matches!(node.accept_block(exact), Ok(BlockOutcome::Connected { height: 3 })));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Block target 2^255: blocks mine in a few tries and a nonce whose attempt fails is found as quickly.
fn half_network() -> NetworkParams {
    let mut n = test_network();
    let bits = 0xE780_0000;
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n
}

fn forged(b: &Builder) -> Block {
    let shares = b.state.valid_shares(b.pending.clone());
    let (mut x, _) = demo::mine(&b.state, 0, vec![], shares, 600, 0);
    let st = b.state.tip_state();
    let h = b.state.height() + 1;
    let target = Target::from_bits(x.header.bits).unwrap();
    while target.admits(&b.state.params.ticket(&st, h, 0, &x.header.attempt_key())) {
        x.header.nonce += 1;
    }
    x
}

// A block whose attempt this node found failing is kept in `invalid.dat`: after a restart it is refused as shown
// invalid, without a second replay.
#[test]
fn a_block_found_invalid_stays_refused_after_a_restart() {
    let dir = temp_dir("edge-invalid-restart");
    let mut b = Builder::with(half_network());
    b.state.verify_pow = true;
    let blocks = b.blocks(3, 600);
    let x = forged(&b);
    let node = open_with(&dir, half_network(), true);
    for blk in &blocks {
        node.accept_block(blk.clone()).unwrap();
    }
    assert!(matches!(node.accept_block(x.clone()), Err(NodeError::BadProof(_))));
    drop(node);
    let node = open_with(&dir, half_network(), true);
    assert!(node.is_rejected(&x.id(), &x.header.parent), "the failing block is remembered");
    assert!(matches!(node.accept_block(x), Err(NodeError::Connect(_))), "refused as shown invalid");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Block target 2^250 and share ratio 16: some share tickets miss their target.
fn share_network() -> NetworkParams {
    let mut n = test_network();
    let bits = 0xE380_0000;
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n.chain.share_ratio = [16, 16];
    n
}

/// Block 1, and block 2 listing one record of block 1's round whose ticket misses the share target.
fn bad_pair() -> (Block, Block) {
    let mut probe = Builder::with(share_network());
    probe.state.verify_pow = true;
    let first = probe.next(600);
    let s = &probe.state;
    let genesis = s.state_at(0).unwrap();
    let tip = s.tip().header;
    let bits = s.params.lane_bits(&genesis, 0).unwrap();
    let target = share_target(&Target::from_bits(bits).unwrap(), s.params.share_ratio(false, 0));
    let bad = (0u64..)
        .map(|nonce| ShareRecord { lane: 0, time: tip.time, nonce, commit: [0xAB; 28], rflags: 3 })
        .find(|r| !target.admits(&s.params.ticket(&genesis, 1, 0, &r.key(tip.parent, bits))))
        .unwrap();
    let (second, _) = demo::mine(s, 0, vec![], vec![bad], 600, 0);
    (first, second)
}

fn reopen(dir: &Path) -> Node {
    open_with(dir, share_network(), false)
}

// Evidence cuts a block out of the best chain: the block store follows, so the next valid block at that height
// connects (it extends the stored chain) and a restart opens on the new chain, not on the block shown invalid.
#[test]
fn after_an_evidence_cut_the_next_block_connects_and_survives_a_restart() {
    let dir = temp_dir("edge-cut-store");
    let node = reopen(&dir);
    let (first, second) = bad_pair();
    node.accept_block(first.clone()).unwrap();
    node.accept_block(second.clone()).unwrap();
    assert!(node.handle_evidence(Evidence::Share { block: second.id(), index: 0 }, Some(4)));
    assert_eq!(node.height(), 1);
    let alt = Builder::with_on(share_network(), std::slice::from_ref(&first)).next(601);
    assert_ne!(alt.id(), second.id());
    assert!(
        matches!(node.accept_block(alt.clone()), Ok(BlockOutcome::Connected { height: 2 })),
        "a valid block where the bad one was"
    );
    drop(node);
    let node = reopen(&dir);
    assert_eq!((node.height(), node.tip_id()), (2, alt.id()), "the restart opens on the new chain");
    assert!(node.accept_block(second).is_err(), "the bad block stays refused");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
