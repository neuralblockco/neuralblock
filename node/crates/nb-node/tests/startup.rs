// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! The state file of the data directory (`startup.rs`): a checkpoint snapshot written at every height divisible by 12.
//! A restart reads it and replays the blocks after it, and replays the whole chain when the file is missing, damaged
//! or of a removed tip. The chain is the same every time.

mod common;

use std::path::Path;
use std::time::{Duration, Instant};

use common::{extend, open, temp_dir};
use nb_chain::state::ChainState;
use nb_node::startup::Start;

/// The state file once it names `height` or a later block: the node writes it on a thread of its own.
fn state_file_at(dir: &Path, height: u32) -> Vec<u8> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(bytes) = std::fs::read(dir.join("state.dat"))
            && ChainState::snapshot_height(&mut &bytes[..]).is_some_and(|h| h >= height)
        {
            return bytes;
        }
        assert!(Instant::now() < deadline, "no state file of block {height}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_restart_reads_the_state_file_and_replays_the_blocks_after_it() {
    let dir = temp_dir("startup-restart");
    let node = open(&dir);
    assert_eq!(node.start(), Start { loaded: None, replayed: 0 });
    extend(&node, 24, 600);
    let at_24 = state_file_at(&dir, 24);
    // five blocks after the checkpoint: no write
    extend(&node, 5, 600);
    let tip = node.tip_id();
    drop(node);

    let node = open(&dir);
    assert_eq!(node.start(), Start { loaded: Some(24), replayed: 5 });
    assert_eq!((node.height(), node.tip_id()), (29, tip));
    extend(&node, 1, 600);
    let tip = node.tip_id();
    drop(node);
    let node = open(&dir);
    assert_eq!(node.start(), Start { loaded: Some(24), replayed: 6 });
    assert_eq!((node.height(), node.tip_id()), (30, tip));
    drop(node);

    // a damaged file: the previous checkpoint's file (block 12, `state.prev.dat`) is read instead
    let mut damaged = std::fs::read(dir.join("state.dat")).unwrap();
    let middle = damaged.len() / 2;
    damaged[middle] ^= 1;
    std::fs::write(dir.join("state.dat"), &damaged).unwrap();
    let node = open(&dir);
    assert_eq!(node.start(), Start { loaded: Some(12), replayed: 18 });
    assert_eq!((node.height(), node.tip_id()), (30, tip));
    drop(node);

    // no newest file: the previous one again
    std::fs::remove_file(dir.join("state.dat")).unwrap();
    let node = open(&dir);
    assert_eq!(node.start(), Start { loaded: Some(12), replayed: 18 });
    assert_eq!(node.tip_id(), tip);
    drop(node);

    // no file at all: the whole chain is replayed
    std::fs::remove_file(dir.join("state.prev.dat")).unwrap();
    let node = open(&dir);
    assert_eq!(node.start(), Start { loaded: None, replayed: 30 });
    assert_eq!(node.tip_id(), tip);
    drop(node);

    // the file of block 24 is good again
    std::fs::write(dir.join("state.dat"), &at_24).unwrap();
    let node = open(&dir);
    assert_eq!(node.start(), Start { loaded: Some(24), replayed: 6 });
    assert_eq!(node.tip_id(), tip);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// The file of a tip that a reorganisation removed is not used: the node replays its chain and lands on the best one.
#[test]
fn the_state_file_of_a_removed_tip_is_left_aside() {
    let dir = temp_dir("startup-reorg");
    let node = open(&dir);
    extend(&node, 12, 600);
    let old = state_file_at(&dir, 12);
    drop(node);

    // another node builds a heavier branch from block 8, which this one takes
    let other_dir = temp_dir("startup-reorg-other");
    let other = open(&other_dir);
    let node = open(&dir);
    for h in 1..=8 {
        other.accept_block(node.block_at(h).unwrap()).unwrap();
    }
    extend(&other, 6, 601);
    for height in 9..=14 {
        node.accept_block(other.block_at(height).expect("block")).expect("branch block");
    }
    assert_eq!((node.height(), node.tip_id()), (14, other.tip_id()));
    let tip = node.tip_id();
    drop(node);

    std::fs::write(dir.join("state.dat"), &old).unwrap();
    let node = open(&dir);
    assert_eq!(node.start(), Start { loaded: None, replayed: 14 });
    assert_eq!((node.height(), node.tip_id()), (14, tip));
    drop(node);
    drop(other);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&other_dir);
}
