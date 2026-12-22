//! The release's checkpoints (node policy, as Bitcoin Core's and btcd's): a block at a checkpoint height must be that
//! block; once the chain has passed the last checkpoint no branch may fork below it, whatever its work; a stored chain
//! that disagrees with a checkpoint is synced again; and a node below the last checkpoint gives no mining work. Reorgs
//! above the last checkpoint are untouched.

mod common;

use std::fs;

use common::{Builder, open_with, temp_dir, test_network};
use nb_chain::Block;
use nb_chain::demo;
use nb_node::{BlockOutcome, NetworkParams, Node, NodeError};

/// The test network with checkpoints at the given heights of `main` (blocks 1..).
fn network_with(main: &[Block], heights: &[u32]) -> NetworkParams {
    let mut n = test_network();
    n.checkpoints = heights.iter().map(|h| (*h, main[*h as usize - 1].id())).collect();
    n
}

fn accept_all(node: &Node, blocks: &[Block]) {
    for b in blocks {
        node.accept_block(b.clone()).expect("accept");
    }
}

/// A branch of `n` blocks on `main[..fork]` (the first `fork` blocks), different from main (other spacing).
fn branch(main: &[Block], fork: usize, n: usize, spacing: u64) -> Vec<Block> {
    Builder::on(&main[..fork]).blocks(n, spacing)
}

fn tip_time(node: &Node) -> u64 {
    node.header_at(node.height()).expect("tip").time
}

#[test]
fn a_block_at_a_checkpoint_height_must_be_the_checkpoint_block() {
    let main = Builder::new().blocks(12, 600);
    let dir = temp_dir("ckpt-exact");
    let node = open_with(&dir, network_with(&main, &[4, 8]), false);
    accept_all(&node, &main[..3]);
    // Another block 4 (a different branch from height 3): refused before any check, nothing stored.
    let other = branch(&main, 3, 1, 601);
    match node.accept_block(other[0].clone()) {
        Err(NodeError::Header(e)) => assert!(e.contains("checkpoint height 4"), "{e}"),
        other => panic!("expected a checkpoint refusal, got {other:?}"),
    }
    assert_eq!(node.height(), 3);
    // The checkpoint block itself connects, and the rest of the chain after it.
    accept_all(&node, &main[3..]);
    assert_eq!(node.height(), 12);
    assert_eq!(node.tip_id(), main[11].id());
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn no_branch_forks_below_the_last_checkpoint_once_passed_whatever_its_work() {
    // Gaming: a branch from below the last checkpoint with far more blocks (and work) never replaces it.
    let main = Builder::new().blocks(20, 600);
    let dir = temp_dir("ckpt-fork-below");
    let node = open_with(&dir, network_with(&main, &[5, 10]), false);
    accept_all(&node, &main);
    let heavy = branch(&main, 7, 30, 300);
    match node.accept_block(heavy[0].clone()) {
        Err(NodeError::Header(e)) => assert!(e.contains("forks below the last checkpoint (10)"), "{e}"),
        other => panic!("expected a refusal below the last checkpoint, got {other:?}"),
    }
    for b in &heavy[1..] {
        assert!(node.accept_block(b.clone()).is_err(), "the rest of the branch has no parent here");
    }
    assert_eq!(node.tip_id(), main[19].id(), "the chain is unchanged");
    // A competing block exactly at the last checkpoint height is refused as well.
    let at_ckpt = branch(&main, 9, 1, 601);
    assert!(matches!(node.accept_block(at_ckpt[0].clone()), Err(NodeError::Header(_))));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn below_the_last_checkpoint_a_syncing_node_still_takes_side_branches() {
    // Before the node has passed the last checkpoint, side branches between checkpoints are kept (it does not know yet
    // which one reaches the checkpoint); only the checkpoint height itself decides.
    let main = Builder::new().blocks(12, 600);
    let dir = temp_dir("ckpt-side-below");
    let node = open_with(&dir, network_with(&main, &[10]), false);
    accept_all(&node, &main[..6]);
    let side = branch(&main, 4, 1, 601);
    assert!(matches!(node.accept_block(side[0].clone()), Ok(BlockOutcome::Side { .. })), "a side block at height 5");
    accept_all(&node, &main[6..]);
    assert_eq!(node.height(), 12);
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn reorgs_above_the_last_checkpoint_are_untouched() {
    let main = Builder::new().blocks(20, 600);
    let dir = temp_dir("ckpt-reorg-above");
    let node = open_with(&dir, network_with(&main, &[10]), false);
    accept_all(&node, &main);
    // A heavier branch from height 15 (5 blocks replaced, within the reorg cap): it wins as without checkpoints.
    let fork = branch(&main, 15, 7, 599);
    let outcomes: Vec<BlockOutcome> = fork.iter().map(|b| node.accept_block(b.clone()).expect("accept")).collect();
    assert!(outcomes.iter().any(|o| matches!(o, BlockOutcome::Reorged { .. })), "{outcomes:?}");
    assert_eq!(node.tip_id(), fork.last().unwrap().id());
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_chain_mined_from_genesis_on_its_own_never_passes_the_first_checkpoint() {
    // The failure checkpoints close: miners of a node that restarted empty built their own chain from block 1. Every
    // node refuses it at the first checkpoint, so it can never be taken for the network's chain.
    let main = Builder::new().blocks(12, 600);
    let own = Builder::new().blocks(12, 590);
    assert_ne!(own[0].id(), main[0].id());
    let dir = temp_dir("ckpt-own-chain");
    let node = open_with(&dir, network_with(&main, &[4, 8]), false);
    accept_all(&node, &own[..3]);
    assert!(matches!(node.accept_block(own[3].clone()), Err(NodeError::Header(_))), "own block 4 is refused");
    assert_eq!(node.height(), 3);
    // The real chain replaces the 3 own blocks and goes past the checkpoints.
    accept_all(&node, &main);
    assert_eq!(node.tip_id(), main[11].id());
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_stored_chain_that_disagrees_with_a_checkpoint_is_synced_again() {
    let main = Builder::new().blocks(10, 600);
    let own = Builder::new().blocks(10, 590);
    let dir = temp_dir("ckpt-stored");
    // Stored without checkpoints (an older release): the node's own chain.
    {
        let node = open_with(&dir, test_network(), false);
        accept_all(&node, &own);
        assert_eq!(node.height(), 10);
    }
    // A release with a checkpoint at 5 that the stored chain disagrees with: found, and marked for a resync (the
    // daemon then exits for its supervisor; here the library leaves the exit to the caller).
    let node = open_with(&dir, network_with(&main, &[5]), false);
    assert_eq!(node.stored_checkpoint_conflict(), Some((5, own[4].id())));
    assert!(!node.enforce_stored_checkpoints());
    assert!(dir.join("resync").exists(), "the resync marker is left");
    drop(node);
    // The next start syncs from genesis and takes the real chain.
    let node = open_with(&dir, network_with(&main, &[5]), false);
    assert_eq!(node.height(), 0, "the stored chain was removed");
    accept_all(&node, &main);
    assert_eq!(node.stored_checkpoint_conflict(), None);
    assert!(node.enforce_stored_checkpoints());
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_stored_chain_that_agrees_with_the_checkpoints_is_kept() {
    let main = Builder::new().blocks(10, 600);
    let dir = temp_dir("ckpt-stored-ok");
    {
        let node = open_with(&dir, test_network(), false);
        accept_all(&node, &main[..7]);
    }
    // Checkpoints above the stored tip are not checked yet; those below agree: kept, no marker.
    let node = open_with(&dir, network_with(&main, &[3, 9]), false);
    assert!(node.enforce_stored_checkpoints());
    assert!(!dir.join("resync").exists());
    assert_eq!(node.height(), 7);
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn below_the_last_checkpoint_a_node_gives_no_work_even_with_a_recent_tip() {
    let main = Builder::new().blocks(12, 600);
    let dir = temp_dir("ckpt-gate");
    let node = open_with(&dir, network_with(&main, &[10]), false);
    node.set_catchup_gate(true);
    node.set_sync_settle(std::time::Duration::from_secs(1));
    accept_all(&node, &main[..9]);
    let t = tip_time(&node);
    let why = node.behind(t + 60).expect("below the last checkpoint: held");
    assert!(why.contains("below the last checkpoint (10)"), "{why}");
    assert!(node.make_job(demo::MINER_LOCK, 0, t + 60).is_err());
    accept_all(&node, &main[9..]);
    // Past it, with a peer at the same height: work.
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let peer = common::wire::connect(&node, p2p.addr, 1, node.height());
    assert!(common::wait_for(|| node.behind(tip_time(&node) + 60).is_none(), 10), "past it: work");
    drop((peer, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}
