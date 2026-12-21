//! Reorganisations at and around `MAX_REORG` (12), in the manner of Bitcoin Core's `feature_reorg` and
//! `rpc_invalidateblock`: exactly 12 blocks across a checkpoint, 13 refused whatever the work, a heavier branch whose
//! last block holds an invalid transaction (the node stays on its chain and keeps extending it), and a ledger node
//! below its sync point following a heavier branch.

mod common;

use std::path::Path;

use common::{Builder, open_with, temp_dir, test_network};
use nb_chain::tx::{LOCK_MLDSA65, Transaction, TxIn, TxOut};
use nb_chain::{Block, demo};
use nb_node::{BlockOutcome, Node, NodeError};

fn open(dir: &Path) -> Node {
    open_with(dir, test_network(), false)
}

fn accept_all(node: &Node, blocks: &[Block]) {
    for b in blocks {
        node.accept_block(b.clone()).expect("accept");
    }
}

// MAX_REORG: a branch forking at the checkpoint 12 blocks below a tip of 24 replaces the chain once it carries more
// work (12 equal-work blocks stay a side branch, the 13th reorganises, replaying from the checkpoint); a branch forking
// 13 below the tip never does, even with far more blocks.
#[test]
fn twelve_blocks_reorganise_thirteen_never() {
    let (d1, d2) = (temp_dir("reorg-12"), temp_dir("reorg-13"));
    let main = Builder::new().blocks(24, 600);
    let node = open(&d1);
    accept_all(&node, &main);
    let branch = Builder::on(&main[..12]).blocks(13, 601);
    for (i, b) in branch.iter().enumerate().take(12) {
        assert!(matches!(node.accept_block(b.clone()), Ok(BlockOutcome::Side { .. })), "branch block {i}");
    }
    assert_eq!(node.tip_id(), main[23].id(), "equal work keeps the tip");
    let out = node.accept_block(branch[12].clone()).unwrap();
    assert_eq!(out, BlockOutcome::Reorged { height: 25, disconnected: 12, connected: 13 });
    assert_eq!(node.tip_id(), branch[12].id());
    // The old chain is a side branch now: one more of its blocks does not bring it back (less work).
    let back = Builder::on(&main).next(600);
    assert!(matches!(node.accept_block(back), Ok(BlockOutcome::Side { .. })));
    drop(node);

    let node = open(&d2);
    accept_all(&node, &main);
    let deep = Builder::on(&main[..11]).blocks(20, 601);
    for b in &deep {
        assert!(matches!(node.accept_block(b.clone()), Ok(BlockOutcome::Side { .. }) | Err(NodeError::Orphan)));
    }
    assert_eq!(node.tip_id(), main[23].id(), "a fork 13 deep is never reorganised to");
    drop(node);
    for d in [d1, d2] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// The next block of `b` with a transaction spending an output that does not exist (valid in every other rule).
fn with_bad_tx(b: &Builder) -> Block {
    let junk = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [7u8; 32], prev_index: 0, witness: vec![0u8; 16] }],
        outputs: vec![TxOut { amount: 20_000, lock_type: LOCK_MLDSA65, lock_data: [1u8; 32] }],
    };
    demo::unmined(&b.state, 0, vec![junk], vec![], 601)
}

// A heavier branch whose last block spends a missing output: the transactions are checked only at the reorganisation,
// which fails and restores the old chain intact; the node then extends its chain as before.
#[test]
fn a_heavier_branch_with_an_invalid_transaction_does_not_win() {
    let dir = temp_dir("reorg-badtx");
    let main = Builder::new().blocks(3, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let mut bb = Builder::on(&main[..1]);
    let branch = bb.blocks(2, 601);
    for b in &branch {
        assert!(matches!(node.accept_block(b.clone()), Ok(BlockOutcome::Side { .. })));
    }
    let bad = with_bad_tx(&bb);
    assert!(matches!(node.accept_block(bad.clone()), Err(NodeError::Reorg(_))));
    assert_eq!((node.height(), node.tip_id()), (3, main[2].id()), "the old chain is restored");
    let next = Builder::on(&main).next(600);
    assert!(matches!(node.accept_block(next), Ok(BlockOutcome::Connected { height: 4 })));
    drop(node);
    let node = open(&dir);
    assert_eq!(node.height(), 4, "the restart opens on the chain the node kept");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// After a reorganisation fails on a block's transactions, that block is known invalid (as Bitcoin Core marks it
// failed): a later block on top of it costs no new reorganisation attempt.
#[test]
fn a_block_whose_transactions_fail_at_a_reorg_is_marked_invalid() {
    let dir = temp_dir("reorg-badtx-mark");
    let main = Builder::new().blocks(3, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let mut bb = Builder::on(&main[..1]);
    accept_all(&node, &bb.blocks(2, 601));
    let bad = with_bad_tx(&bb);
    assert!(node.accept_block(bad.clone()).is_err());
    assert!(node.is_rejected(&bad.id(), &bad.header.parent), "the failing block is remembered");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// A ledger node below its sync point reorganises to a heavier branch within MAX_REORG like a full node.
#[test]
fn a_syncing_ledger_node_follows_a_heavier_branch() {
    let (da, dl) = (temp_dir("reorg-ledger-a"), temp_dir("reorg-ledger-l"));
    let main = Builder::new().blocks(6, 600);
    let a = open(&da);
    accept_all(&a, &main);
    let l = Node::open(nb_node::NodeConfig {
        network: test_network(),
        data_dir: dl.clone(),
        verify_pow: true,
        ledger: true,
    })
    .expect("ledger node");
    let mut info = a.serve_getwsnap().expect("an offer")[24..].to_vec();
    info[..4].copy_from_slice(&1_000u32.to_le_bytes());
    assert!(l.sync_request(1, 2_000, false).is_some());
    assert!(l.take_wsnapinfo(&info, 1));
    accept_all(&l, &main);
    assert!(l.tip_state().assumed);
    let branch = Builder::on(&main[..3]).blocks(4, 601);
    let mut last = None;
    for b in &branch {
        last = Some(l.accept_block(b.clone()).expect("branch block"));
    }
    assert_eq!(last, Some(BlockOutcome::Reorged { height: 7, disconnected: 3, connected: 4 }));
    assert_eq!(l.tip_id(), branch[3].id());
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}
