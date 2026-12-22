// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Chain selection: branches are compared by
//! cumulative work, never by height, and only strictly greater work replaces
//! the tip. `verify_pow` is false so that blocks need no ticket search; every
//! other header rule, including the ASERT `bits`, still runs.

mod common;

use std::fs;
use std::path::Path;

use common::{Builder, open_with, temp_dir};
use nb_chain::{Block, Work};
use nb_node::params::NetworkParams;
use nb_node::{BlockOutcome, Node, NodeConfig};

/// The test network with a 2^236 anchor and a 6,900 s half-life: a block one second after its parent instead of 600 s makes the next
/// target 2^(599/6900), about 1.062 times harder, so a branch of fast blocks carries measurably more work per block
/// than a branch on schedule (the scenarios were sized for it; the network's own half-life is 7,200 s).
/// The anchor (and pow limit) of these tests, 2^236: at the regtest anchor, about 2^256, every block's work rounds to
/// 1 and faster blocks could not carry more.
const ANCHOR_BITS: u32 = 0xD580_0000;

fn test_network() -> NetworkParams {
    let mut n = common::test_network();
    n.chain.half_life = 6_900;
    n.chain.anchor_bits = ANCHOR_BITS;
    n.chain.pow_limit_bits = ANCHOR_BITS;
    n.genesis.header.bits = ANCHOR_BITS;
    n
}

fn open(dir: &Path) -> Node {
    open_with(dir, test_network(), false)
}

/// The spacing of a "hard" branch: one second, far faster than the 600 s schedule, so ASERT lowers the target.
const FAST: u64 = 1;
/// The spacing of an "easy" branch: on schedule, so every block keeps the anchor target, also the pow limit.
const STEADY: u64 = 600;

/// A chain from the genesis whose blocks are `spacing` seconds apart, with the bits the chain's rule gives.
fn build_from_genesis(tip_height: usize, spacing: u64) -> Vec<Block> {
    Builder::with(test_network()).blocks(tip_height, spacing)
}

/// `count` blocks on schedule after `base` (blocks 1.. of the chain they extend).
fn build_on(base: &[Block], count: usize, spacing: u64) -> Vec<Block> {
    Builder::with_on(test_network(), base).blocks(count, spacing)
}

fn branch_work(blocks: &[Block]) -> Work {
    blocks.iter().fold(Work::ZERO, |w, b| w + Work::of_bits(b.header.bits).expect("bits"))
}

// Attack scenario: a long chain of cheap blocks must not displace a shorter
// chain of expensive ones, and an equal-work branch must not move the tip.
#[test]
fn a_longer_lighter_branch_does_not_replace_a_heavier_one() {
    let dir = temp_dir("select-lighter");
    let node = open(&dir);
    // hard branch: 12 blocks one second apart
    let hard = build_from_genesis(12, FAST);
    for block in &hard {
        match node.accept_block(block.clone()).expect("accept") {
            BlockOutcome::Connected { .. } => {}
            other => panic!("expected Connected, got {other:?}"),
        }
    }
    assert_eq!(node.height(), 12);
    let hard_tip = node.tip_id();
    let hard_work = branch_work(&hard);

    // easy branch: 13 steady blocks, taller by one and lighter in total
    let easy = build_from_genesis(13, STEADY);
    assert!(easy.len() > hard.len());
    assert!(branch_work(&easy) < hard_work, "the easy branch is taller and lighter");
    for block in &easy {
        match node.accept_block(block.clone()).expect("accept") {
            BlockOutcome::Side { .. } => {}
            other => panic!("expected Side, got {other:?}"),
        }
    }
    assert_eq!(node.height(), 12, "height must not decide selection");
    assert_eq!(node.tip_id(), hard_tip);

    // The first block that lifts the easy branch strictly above the hard
    // work triggers the reorganisation; later blocks extend the new tip.
    let mut cum = branch_work(&easy);
    let mut blocks = easy.clone();
    let mut more = Builder::with_on(test_network(), &easy);
    let mut replaced = false;
    for height in 14..=20 {
        let block = more.next(STEADY);
        cum = cum + Work::of_bits(block.header.bits).expect("bits");
        let outcome = node.accept_block(block.clone()).expect("accept");
        blocks.push(block);
        if !replaced && cum > hard_work {
            match outcome {
                BlockOutcome::Reorged { .. } => {}
                other => panic!("expected Reorged at height {height}, got {other:?}"),
            }
            replaced = true;
        } else if replaced {
            match outcome {
                BlockOutcome::Connected { .. } => {}
                other => panic!("expected Connected at height {height}, got {other:?}"),
            }
        } else {
            match outcome {
                BlockOutcome::Side { .. } => {}
                other => panic!("expected Side at height {height}, got {other:?}"),
            }
        }
    }
    assert!(replaced, "the easy branch never became heavier");
    assert_eq!(node.height(), 20);
    assert_eq!(node.tip_id(), blocks.last().unwrap().id());

    // equal cumulative work keeps the current tip: a branch from block 10 with as many blocks on schedule (within the
    // 12-block reorganisation limit)
    let tie = build_on(&blocks[..10], 10, STEADY + 1);
    assert_eq!(branch_work(&tie), branch_work(&blocks[10..]));
    for block in &tie {
        match node.accept_block(block.clone()).expect("accept") {
            BlockOutcome::Side { .. } => {}
            other => panic!("expected Side on the tie, got {other:?}"),
        }
    }
    assert_eq!(node.tip_id(), blocks.last().unwrap().id());
    drop(node);
    fs::remove_dir_all(&dir).unwrap();
}

// A shorter branch with more cumulative work wins, and the choice is
// rebuilt identically from the stored blocks after a restart.
#[test]
fn a_shorter_heavier_branch_replaces_a_taller_lighter_one() {
    let dir = temp_dir("select-shorter");
    let node = open(&dir);
    // 12 steady blocks form the current chain (a reorganisation may remove all of them: 12 is the limit)
    let light = build_from_genesis(12, STEADY);
    for block in &light {
        node.accept_block(block.clone()).expect("connect");
    }
    assert_eq!(node.height(), 12);

    // 10-block hard branch: shorter, more work (about 13.3 blocks' worth against 12; its first 9 give about 11.6)
    let hard = build_from_genesis(10, FAST);
    assert!(hard.len() < light.len());
    let light_work = branch_work(&light);
    assert!(branch_work(&hard) > light_work);
    let mut cum = Work::ZERO;
    for (i, block) in hard.iter().enumerate() {
        cum = cum + Work::of_bits(block.header.bits).expect("bits");
        let last = i == hard.len() - 1;
        let outcome = node.accept_block(block.clone()).expect("accept");
        if cum > light_work {
            assert!(last, "the hard branch must pass the light one only at its tip");
            assert!(matches!(outcome, BlockOutcome::Reorged { .. }), "got {outcome:?}");
        } else {
            assert!(!last, "the full hard branch must be heavier");
            assert!(matches!(outcome, BlockOutcome::Side { .. }), "got {outcome:?}");
        }
    }
    assert_eq!(node.height(), 10, "the heavier chain wins even when shorter");
    assert_eq!(node.tip_id(), hard.last().unwrap().id());

    // restart: heights, work and the best chain are rebuilt from the store
    let tip = node.tip_id();
    drop(node);
    let node = open(&dir);
    assert_eq!(node.height(), 10);
    assert_eq!(node.tip_id(), tip);
    drop(node);
    fs::remove_dir_all(&dir).unwrap();
}

/// Waits for the state file of block `height` or of a later one: the node writes it on a thread of its own, with the
/// state of the moment that thread runs.
fn wait_state_file(dir: &Path, height: u32) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        if let Ok(bytes) = fs::read(dir.join("state.dat"))
            && nb_chain::state::ChainState::snapshot_height(&mut &bytes[..]).is_some_and(|h| h >= height)
        {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "no state file of block {height}");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

// A branch with more work, but less than twice the work, that leaves the chain more than `MAX_REORG` (12) blocks back
// (17 blocks against 15: the reorg cap) stays a side branch while the
// node runs, and the node opens on the same chain when the index is rebuilt with the state file (of block 12).
#[test]
fn a_rebuilt_index_keeps_the_chain_of_the_state_file_against_a_deep_branch() {
    let dir = temp_dir("select-deep");
    let node = open(&dir);
    let best = build_from_genesis(20, STEADY);
    for block in &best {
        node.accept_block(block.clone()).expect("connect");
    }
    let tip = best.last().unwrap().id();
    // 17 blocks on block 5: two more than the chain above it, and 15 blocks to remove
    let branch = build_on(&best[..5], 17, STEADY + 1);
    for block in &branch {
        let outcome = node.accept_block(block.clone());
        assert!(matches!(outcome, Ok(BlockOutcome::Side { .. }) | Err(nb_node::NodeError::Orphan)), "got {outcome:?}");
    }
    assert_eq!((node.height(), node.tip_id()), (20, tip));
    wait_state_file(&dir, 12);
    drop(node);
    // the branch's blocks the running node could not check (their states were too deep) are stored for the rebuild
    {
        let mut store = nb_store::BlockStore::open(&dir).unwrap();
        for block in &branch {
            store.put_block(block).unwrap();
        }
    }

    fs::remove_file(dir.join("index.dat")).unwrap();
    let node = open(&dir);
    assert_eq!((node.height(), node.tip_id()), (20, tip), "the rebuilt index follows the state file");
    drop(node);
    let node = open(&dir);
    assert_eq!((node.height(), node.tip_id()), (20, tip));
    drop(node);

    // Without the state file nothing tells which chain the node was on: the valid chain with the most work.
    fs::remove_file(dir.join("index.dat")).unwrap();
    fs::remove_file(dir.join("state.dat")).unwrap();
    let node = open(&dir);
    assert_eq!((node.height(), node.tip_id()), (22, branch.last().unwrap().id()));
    drop(node);
    fs::remove_dir_all(&dir).unwrap();
}

// A branch with more work and a block whose coinbase pays too much is refused while the node runs; its blocks stay
// in the log, and the node opens on its chain when the index is rebuilt, with the state file or without it.
#[test]
fn a_rebuilt_index_leaves_aside_a_branch_that_does_not_connect() {
    let dir = temp_dir("select-invalid");
    let node = open(&dir);
    let best = build_from_genesis(20, STEADY);
    for block in &best {
        node.accept_block(block.clone()).expect("connect");
    }
    let tip = best.last().unwrap().id();
    let mut b = Builder::with_on(test_network(), &best[..15]);
    let mut branch = vec![b.next(STEADY + 1)];
    // block 17 pays one base unit too much (its proof is fine, its body is not)
    let mut bad = b.next(STEADY + 1);
    bad.txs[0].outputs[0].amount += 1;
    bad.seal();
    branch.push(bad);
    // the rest of the branch builds on the bad block's header (the builder holds the good twin, so rebuild headers)
    let mut parent = branch[1].clone();
    for _ in 0..5 {
        let mut next = b.next(STEADY + 1);
        next.header.parent = parent.id();
        next.seal();
        branch.push(next.clone());
        parent = next;
    }
    for block in &branch {
        let _ = node.accept_block(block.clone());
    }
    assert_eq!((node.height(), node.tip_id()), (20, tip));
    wait_state_file(&dir, 12);
    drop(node);

    fs::remove_file(dir.join("index.dat")).unwrap();
    let node = open(&dir);
    assert_eq!((node.height(), node.tip_id()), (20, tip));
    drop(node);

    fs::remove_file(dir.join("index.dat")).unwrap();
    fs::remove_file(dir.join("state.dat")).unwrap();
    let node = open(&dir);
    assert_eq!((node.height(), node.tip_id()), (20, tip));
    drop(node);
    fs::remove_dir_all(&dir).unwrap();
}

// The state file is older than a reorganisation the node made: the rebuilt index takes the chain the node moved to,
// which has more work and leaves the chain of the file within the limit.
#[test]
fn a_rebuilt_index_follows_a_reorganisation_made_after_the_state_file() {
    let dir = temp_dir("select-stale");
    let node = open(&dir);
    let first = build_from_genesis(26, STEADY);
    for block in &first {
        node.accept_block(block.clone()).expect("connect");
    }
    wait_state_file(&dir, 24);
    let at_24 = fs::read(dir.join("state.dat")).unwrap();
    let branch = build_on(&first[..20], 8, STEADY + 1);
    for block in &branch {
        node.accept_block(block.clone()).expect("accept");
    }
    let tip = branch.last().unwrap().id();
    assert_eq!((node.height(), node.tip_id()), (28, tip));
    drop(node);

    fs::write(dir.join("state.dat"), &at_24).unwrap();
    fs::remove_file(dir.join("index.dat")).unwrap();
    let node = open(&dir);
    assert_eq!((node.height(), node.tip_id()), (28, tip));
    drop(node);
    fs::remove_dir_all(&dir).unwrap();
}

// A stored block whose parent is not stored makes `Node::open` fail with `NodeError::Store`.
#[test]
fn open_refuses_a_store_with_a_block_without_parent() {
    let dir = temp_dir("select-orphan");
    drop(open(&dir));
    let mut orphan = Builder::with(test_network()).next(600);
    orphan.header.parent = [7u8; 32];
    nb_store::BlockStore::open(&dir).unwrap().put_block(&orphan).unwrap();
    let opened = Node::open(NodeConfig {
        network: test_network(),
        data_dir: dir.to_path_buf(),
        verify_pow: false,
        ledger: false,
    });
    assert!(matches!(opened, Err(nb_node::NodeError::Store(_))));
    fs::remove_dir_all(&dir).unwrap();
}
