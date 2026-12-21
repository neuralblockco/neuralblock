//! Deep reorganisations under the reorg cap (the consensus rules): a branch that replaces more than `MAX_REORG` (12)
//! blocks needs at least twice their work, and none replaces more than `MAX_DEEP_REORG` (72): a node stranded on its
//! own branch (its checks stalled while the network went on) returns to the heavier network chain.
//! Every case here must hold on mainnet: the window's edges, a deep switch leaving exactly the state of a node that
//! only saw the winning branch, a heavy branch with an invalid block, restarts on both sides of a switch, missing and
//! damaged checkpoint files, competing branches, no flip-flopping, ledger nodes, and bounded checkpoint storage.

mod common;

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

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

/// Feeds side-branch blocks that must not move the tip.
fn feed_side(node: &Node, blocks: &[Block]) {
    for (i, b) in blocks.iter().enumerate() {
        let out = node.accept_block(b.clone());
        assert!(matches!(out, Ok(BlockOutcome::Side { .. }) | Err(NodeError::Orphan)), "side block {i}: {out:?}");
    }
}

/// What two nodes on the same chain must agree on: tip, height, chainwork and the model the chain trained.
fn fingerprint(node: &Node) -> ([u8; 32], u32, nb_chain::Work, [u8; 32], [u8; 32], [u8; 32]) {
    let st = node.tip_state();
    (node.tip_id(), node.height(), node.chain_work(), st.model_root, st.next_root, st.weights_id)
}

/// The fingerprint of a fresh node that only ever saw `blocks`.
fn fresh_fingerprint(tag: &str, blocks: &[Block]) -> ([u8; 32], u32, nb_chain::Work, [u8; 32], [u8; 32], [u8; 32]) {
    let dir = temp_dir(tag);
    let node = open(&dir);
    accept_all(&node, blocks);
    let f = fingerprint(&node);
    drop(node);
    let _ = fs::remove_dir_all(&dir);
    f
}

fn wait_file(path: &Path) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !path.exists() {
        assert!(Instant::now() < deadline, "{} was not written", path.display());
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn wait_state_file(dir: &Path, height: u32) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(bytes) = fs::read(dir.join("state.dat"))
            && nb_chain::state::ChainState::snapshot_height(&mut &bytes[..]).is_some_and(|h| h >= height)
        {
            return;
        }
        assert!(Instant::now() < deadline, "no state file of block {height}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The next block of `b` with a transaction spending an output that does not exist (valid in every other rule).
fn with_bad_tx(b: &Builder) -> Block {
    let junk = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [0xEE; 32], prev_index: 0, witness: vec![] }],
        outputs: vec![TxOut { amount: 20_000, lock_type: LOCK_MLDSA65, lock_data: [1u8; 32] }],
    };
    demo::unmined(&b.state, 0, vec![junk], vec![], 601)
}

// The deepest allowed switch: 72 blocks replaced by exactly twice their work (144 blocks); one block less is refused.
#[test]
fn exactly_seventy_two_deep_switches_at_exactly_twice_the_work() {
    let dir = temp_dir("deep-72");
    let main = Builder::new().blocks(80, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let network = Builder::on(&main[..8]).blocks(144, 601);
    feed_side(&node, &network[..143]);
    assert_eq!(node.tip_id(), main[79].id(), "143 against 72: under twice the work");
    let out = node.accept_block(network[143].clone()).unwrap();
    assert_eq!(out, BlockOutcome::Reorged { height: 152, disconnected: 72, connected: 144 });
    assert_eq!(fingerprint(&node), fresh_fingerprint("deep-72-fresh", &[&main[..8], &network[..]].concat()));
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// One block past the window: 73 blocks to replace, never, even with far more than twice the work.
#[test]
fn seventy_three_deep_is_refused_whatever_the_work() {
    let dir = temp_dir("deep-73");
    let main = Builder::new().blocks(81, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let before = fingerprint(&node);
    let network = Builder::on(&main[..8]).blocks(200, 601);
    feed_side(&node, &network);
    assert_eq!(fingerprint(&node), before, "a fork 73 deep is never reorganised to");
    // The node keeps working on its own chain.
    let next = Builder::on(&main).next(600);
    assert!(matches!(node.accept_block(next), Ok(BlockOutcome::Connected { height: 82 })));
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// After a deep switch the node is exactly where a node that only saw the winning branch is: same tip, height,
// chainwork, model root, next model and weights. Nothing of the replaced branch remains.
#[test]
fn a_deep_switch_leaves_the_state_of_a_node_that_only_saw_the_branch() {
    let dir = temp_dir("deep-equal");
    let main = Builder::new().blocks(42, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let network = Builder::on(&main[..24]).blocks(36, 601);
    accept_all(&node, &network);
    assert_eq!(node.tip_id(), network[35].id());
    let expected = fresh_fingerprint("deep-equal-fresh", &[&main[..24], &network[..]].concat());
    assert_eq!(fingerprint(&node), expected);
    // ...and both extend identically.
    let next = Builder::on(&[&main[..24], &network[..]].concat()).next(600);
    assert!(matches!(node.accept_block(next), Ok(BlockOutcome::Connected { height: 61 })));
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// A branch with twice the work whose last block spends a missing output: the deep switch fails on that block, the old
// chain is restored exactly (same fingerprint), the block is remembered as invalid, and the node extends its chain.
#[test]
fn a_heavy_deep_branch_with_an_invalid_block_never_wins() {
    let dir = temp_dir("deep-badtx");
    let main = Builder::new().blocks(42, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let before = fingerprint(&node);
    let mut bb = Builder::on(&main[..24]);
    let network = bb.blocks(35, 601);
    feed_side(&node, &network);
    let bad = with_bad_tx(&bb);
    assert!(node.accept_block(bad.clone()).is_err(), "the switch fails on the invalid block");
    assert_eq!(fingerprint(&node), before, "the old chain is restored exactly");
    assert!(node.is_rejected(&bad.id(), &bad.header.parent), "the invalid block is remembered");
    let next = Builder::on(&main).next(600);
    assert!(matches!(node.accept_block(next), Ok(BlockOutcome::Connected { height: 43 })));
    drop(node);
    let node = open(&dir);
    assert_eq!(node.height(), 43, "a restart opens on the chain the node kept");
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// A restart before the switch (the undo data of 18 blocks comes from the state file, which now carries up to 73) and
// a restart after it (the node reopens on the new chain).
#[test]
fn deep_switches_survive_restarts_on_both_sides() {
    let dir = temp_dir("deep-restart");
    let main = Builder::new().blocks(48, 600);
    {
        let node = open(&dir);
        accept_all(&node, &main);
        wait_state_file(&dir, 48);
    }
    let network = Builder::on(&main[..30]).blocks(36, 601);
    {
        let node = open(&dir);
        assert_eq!(node.tip_id(), main[47].id());
        accept_all(&node, &network);
        assert_eq!(node.tip_id(), network[35].id(), "18 replaced by 36 after a restart");
    }
    let node = open(&dir);
    assert_eq!(node.tip_id(), network[35].id(), "the restart after the switch keeps the new chain");
    assert_eq!(fingerprint(&node), fresh_fingerprint("deep-restart-fresh", &[&main[..30], &network[..]].concat()));
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// The checkpoint files are a cache: with them deleted, a deep switch whose fork lies below the in-memory checkpoints
// replays from further down (the genesis state) and ends in exactly the same state.
#[test]
fn missing_checkpoint_files_give_the_same_state() {
    let dir = temp_dir("deep-nofiles");
    let main = Builder::new().blocks(66, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    wait_file(&dir.join("checkpoints").join("24.ckpt"));
    std::thread::sleep(Duration::from_millis(200));
    fs::remove_dir_all(dir.join("checkpoints")).unwrap();
    let network = Builder::on(&main[..30]).blocks(72, 601);
    accept_all(&node, &network);
    assert_eq!(node.tip_id(), network[71].id());
    assert_eq!(fingerprint(&node), fresh_fingerprint("deep-nofiles-fresh", &[&main[..30], &network[..]].concat()));
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// A damaged checkpoint file (a flipped byte) and a file of another chain are never used: the switch replays from
// further down and ends in exactly the same state.
#[test]
fn damaged_or_foreign_checkpoint_files_are_never_used() {
    let (dir, other) = (temp_dir("deep-damaged"), temp_dir("deep-other"));
    let main = Builder::new().blocks(66, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let ck = dir.join("checkpoints");
    wait_file(&ck.join("36.ckpt"));
    std::thread::sleep(Duration::from_millis(200));
    // 36: one byte flipped in the middle.
    let mut bytes = fs::read(ck.join("36.ckpt")).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01;
    fs::write(ck.join("36.ckpt"), &bytes).unwrap();
    // 24: the checkpoint of height 24 of another chain (same genesis, other blocks).
    let foreign_chain = Builder::new().blocks(66, 599);
    let o = open(&other);
    accept_all(&o, &foreign_chain);
    wait_file(&other.join("checkpoints").join("24.ckpt"));
    std::thread::sleep(Duration::from_millis(200));
    fs::copy(other.join("checkpoints").join("24.ckpt"), ck.join("24.ckpt")).unwrap();
    drop(o);
    let network = Builder::on(&main[..40]).blocks(52, 601);
    accept_all(&node, &network);
    assert_eq!(node.tip_id(), network[51].id());
    assert_eq!(fingerprint(&node), fresh_fingerprint("deep-damaged-fresh", &[&main[..40], &network[..]].concat()));
    drop(node);
    for d in [dir, other] {
        let _ = fs::remove_dir_all(d);
    }
}

// Two competing deep branches: one with 1.5 times the work (not enough), one with twice. The node takes the second
// and only the second.
#[test]
fn of_two_deep_branches_only_the_one_with_twice_the_work_wins() {
    let dir = temp_dir("deep-two");
    let main = Builder::new().blocks(44, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    // both fork at 24: 20 blocks to replace
    let weak = Builder::on(&main[..24]).blocks(30, 601);
    feed_side(&node, &weak);
    assert_eq!(node.tip_id(), main[43].id(), "30 against 20: 1.5 times, not enough");
    let strong = Builder::on(&main[..24]).blocks(40, 602);
    feed_side(&node, &strong[..39]);
    assert_eq!(node.tip_id(), main[43].id());
    let out = node.accept_block(strong[39].clone()).unwrap();
    assert_eq!(out, BlockOutcome::Reorged { height: 64, disconnected: 20, connected: 40 });
    assert_eq!(node.tip_id(), strong[39].id());
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// No flip-flopping: after a deep switch the replaced branch needs twice the new branch's work since the fork to come
// back, not merely more.
#[test]
fn a_replaced_branch_needs_twice_the_work_to_come_back() {
    let dir = temp_dir("deep-flip");
    let main = Builder::new().blocks(42, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let network = Builder::on(&main[..24]).blocks(36, 601);
    accept_all(&node, &network);
    assert_eq!(node.tip_id(), network[35].id());
    // The old branch grows to 18 + 50 = 68 blocks above the fork against the network's 36: more work, under twice.
    let old_more = Builder::on(&main).blocks(50, 600);
    feed_side(&node, &old_more);
    assert_eq!(node.tip_id(), network[35].id(), "68 against 36 is under twice: the node stays");
    // 4 more (72 = twice 36) bring it back, a switch of 36 blocks.
    let tail = Builder::on(&[&main[..], &old_more[..]].concat()).blocks(4, 600);
    let mut last = None;
    for b in &tail {
        last = Some(node.accept_block(b.clone()).expect("block"));
    }
    assert_eq!(last, Some(BlockOutcome::Reorged { height: 96, disconnected: 36, connected: 72 }));
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// A ledger node (exchanges, wallets) below its sync point heals a deep split exactly as a full node does.
#[test]
fn a_ledger_node_heals_a_deep_split() {
    let (da, dl) = (temp_dir("deep-ledger-a"), temp_dir("deep-ledger-l"));
    let main = Builder::new().blocks(42, 600);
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
    let network = Builder::on(&main[..24]).blocks(36, 601);
    let mut last = None;
    for b in &network {
        last = Some(l.accept_block(b.clone()).expect("branch block"));
    }
    assert_eq!(last, Some(BlockOutcome::Reorged { height: 60, disconnected: 18, connected: 36 }));
    assert_eq!(l.tip_id(), network[35].id());
    drop((a, l));
    for d in [da, dl] {
        let _ = fs::remove_dir_all(d);
    }
}

// Checkpoint files stay bounded: after 200 blocks only the heights within MAX_DEEP_REORG + 12 below the newest
// checkpoint remain (and never the two newest, which are in memory).
#[test]
fn old_checkpoint_files_are_removed() {
    let dir = temp_dir("deep-prune");
    let main = Builder::new().blocks(200, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let ck = dir.join("checkpoints");
    wait_file(&ck.join("168.ckpt"));
    std::thread::sleep(Duration::from_millis(300));
    let mut heights: Vec<u32> = fs::read_dir(&ck)
        .unwrap()
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_suffix(".ckpt")?.parse().ok())
        .collect();
    heights.sort_unstable();
    // Checkpoints 192 and 180 are in memory. The last file was written when 192 arrived (168 left memory), which
    // removed the files below 192 - 84 = 108: files 108 .. 168 remain.
    assert_eq!(heights, vec![108, 120, 132, 144, 156, 168], "files: {heights:?}");
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}
