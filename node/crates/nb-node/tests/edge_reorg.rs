//! Reorganisations at and around `MAX_REORG` (12) and the reorg cap (twice the work up to `MAX_DEEP_REORG`, 72), in the manner of Bitcoin Core's `feature_reorg` and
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
// 14 below the tip with less than twice the work (20 blocks against 14) stays a side branch (the reorg cap).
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
    assert_eq!(node.tip_id(), main[23].id(), "a fork 14 deep needs twice the work");
    drop(node);
    for d in [d1, d2] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// A stranded node: it kept mining its own 18 blocks above the fork while the network's
// branch grew. Below twice the work (35 blocks against 18) it stays on its branch; at twice the work (36) it switches,
// disconnecting 18 blocks (deeper than MAX_REORG), with the fork point's state rebuilt from a checkpoint.
#[test]
fn a_deep_split_heals_at_twice_the_work() {
    let dir = temp_dir("reorg-split");
    let main = Builder::new().blocks(42, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    // fork at height 24: 18 of the node's blocks above it
    let network = Builder::on(&main[..24]).blocks(36, 601);
    for (i, b) in network.iter().enumerate().take(35) {
        let out = node.accept_block(b.clone());
        assert!(matches!(out, Ok(BlockOutcome::Side { .. }) | Err(NodeError::Orphan)), "branch block {i}: {out:?}");
    }
    assert_eq!(node.tip_id(), main[41].id(), "35 blocks against 18: under twice the work, the node keeps its branch");
    let out = node.accept_block(network[35].clone()).unwrap();
    assert_eq!(out, BlockOutcome::Reorged { height: 60, disconnected: 18, connected: 36 });
    assert_eq!(node.tip_id(), network[35].id());
    // The old branch is a side branch now; it would need twice the work again to come back.
    let back = Builder::on(&main).next(600);
    assert!(matches!(node.accept_block(back), Ok(BlockOutcome::Side { .. })));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// A deep switch whose fork point lies below both in-memory checkpoints (48 and 60 at a tip of 66): the fork's state is
// rebuilt from the checkpoint file of height 24 (deep-history checkpoints on disk), then the branch connects.
#[test]
fn a_deep_switch_rebuilds_from_a_checkpoint_on_disk() {
    let dir = temp_dir("reorg-disk");
    let main = Builder::new().blocks(66, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    // Older checkpoints are written on a thread of their own: wait for the one the switch needs.
    let file = dir.join("checkpoints").join("24.ckpt");
    for _ in 0..200 {
        if file.exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(file.exists(), "the checkpoint of height 24 is kept on disk");
    // fork at height 30: 36 blocks to disconnect, a branch of 72 (exactly twice)
    let network = Builder::on(&main[..30]).blocks(72, 601);
    for b in &network[..71] {
        let out = node.accept_block(b.clone());
        assert!(matches!(out, Ok(BlockOutcome::Side { .. }) | Err(NodeError::Orphan)), "{out:?}");
    }
    assert_eq!(node.tip_id(), main[65].id(), "71 against 36: under twice the work");
    let out = node.accept_block(network[71].clone()).unwrap();
    assert_eq!(out, BlockOutcome::Reorged { height: 102, disconnected: 36, connected: 72 });
    assert_eq!(node.tip_id(), network[71].id());
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// Deeper than MAX_DEEP_REORG (72) a branch is never followed, whatever its work: the operator resyncs.
#[test]
fn a_fork_deeper_than_seventy_two_is_never_followed() {
    let dir = temp_dir("reorg-73");
    let main = Builder::new().blocks(80, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    // fork at height 6: 74 blocks to disconnect, branch of 160 (more than twice)
    let deep = Builder::on(&main[..6]).blocks(160, 601);
    for b in &deep {
        let out = node.accept_block(b.clone());
        assert!(matches!(out, Ok(BlockOutcome::Side { .. }) | Err(NodeError::Orphan)), "{out:?}");
    }
    assert_eq!(node.tip_id(), main[79].id(), "a fork 74 deep is never reorganised to");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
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
