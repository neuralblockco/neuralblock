//! A node whose replays run on remote verifiers (`--remote-replay`) does not check the stored blocks above its state
//! file while it opens (no verifier can attach then: before, a restart re-checked thousands of listed shares on the CPU
//! for hours). It opens on the state file, gives no mining work, and connects those blocks once a verifier is there, or
//! on the CPU when none is (`connect_deferred`), ending in the same state as a node that replayed them.
//!
//! Own file: the remote backend is one per process.

mod common;

use std::fs;

use common::{Builder, open_with, temp_dir, test_network};
use nb_node::node::now;

#[test]
fn stored_blocks_above_the_state_wait_for_the_verifiers_and_end_in_the_same_state() {
    let remote = nb_node::remote::remote();
    remote.set_stall(false);
    let mut network = test_network();
    network.chain.evaluator = Some(remote.clone());
    // 17 blocks: the state file is written at 12, five blocks above it are stored.
    let blocks = Builder::new().blocks(17, 600);
    let dir = temp_dir("deferred");
    {
        let node = open_with(&dir, test_network(), true);
        for b in &blocks {
            node.accept_block(b.clone()).expect("accept");
        }
        assert_eq!(node.height(), 17);
    }
    let reference = {
        let node = open_with(&temp_dir("deferred-reference"), test_network(), true);
        for b in &blocks {
            node.accept_block(b.clone()).expect("accept");
        }
        (node.tip_id(), node.chain_work(), node.tip_state().model_root)
    };

    let node = open_with(&dir, network, true);
    assert_eq!(node.height(), 12, "opened on the state file, nothing replayed");
    assert_eq!(node.deferred_count(), 5, "the five stored blocks wait for the verifiers");
    assert!(node.behind(now()).is_some_and(|w| w.contains("stored block")), "no mining work meanwhile");
    // No verifier was ever attached: the CPU fallback checks them.
    node.connect_deferred();
    assert_eq!(node.deferred_count(), 0);
    assert_eq!(node.height(), 17, "every stored block connected again");
    assert_eq!((node.tip_id(), node.chain_work(), node.tip_state().model_root), reference, "the same state");
    drop(node);
    let _ = fs::remove_dir_all(dir);
}
