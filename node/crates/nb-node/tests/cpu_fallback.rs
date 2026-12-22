//! The full-node CPU fallback: a node whose replays run on remote verifiers (`--remote-replay`) keeps checking and
//! following the chain on the CPU reference engine when they cannot answer, ends in exactly the state of a node that
//! checked everything on the reference, and waits for them only with `--no-cpu-fallback`. A node that cannot check
//! blocks cannot tell which branch is heaviest; a stalled one could otherwise be left on its own branch.
//!
//! One test: the remote backend is one per process, so the steps run in order.

mod common;

use std::fs;
use std::sync::Arc;
use std::time::Duration;

use common::{Builder, open_with, temp_dir, test_network};
use nb_chain::Block;
use nb_node::{BlockOutcome, Node};

fn accept_all(node: &Node, blocks: &[Block]) {
    for b in blocks {
        node.accept_block(b.clone()).expect("accept");
    }
}

fn fingerprint(node: &Node) -> ([u8; 32], u32, nb_chain::Work, [u8; 32], [u8; 32], [u8; 32]) {
    let st = node.tip_state();
    (node.tip_id(), node.height(), node.chain_work(), st.model_root, st.next_root, st.weights_id)
}

#[test]
fn a_remote_replay_node_follows_the_chain_on_the_cpu_and_waits_only_without_the_fallback() {
    let remote = nb_node::remote::remote();
    assert!(!remote.attached(), "no verification session in this test");
    let mut network = test_network();
    network.chain.evaluator = Some(remote.clone());
    let main = Builder::new().blocks(14, 600);

    // 1. Fallback on (the default): with no remote verifier every check runs on the CPU, and the state is exactly that
    //    of a node checking on the reference engine.
    remote.set_stall(false);
    let dir = temp_dir("cpu-fallback");
    let node = Arc::new(open_with(&dir, network.clone(), true));
    let before = remote.fell_back();
    accept_all(&node, &main);
    assert_eq!(node.height(), 14, "every block was checked and connected");
    assert!(remote.fell_back() > before, "the checks went to the CPU fallback");
    let reference_dir = temp_dir("cpu-fallback-reference");
    let reference = open_with(&reference_dir, test_network(), true);
    accept_all(&reference, &main);
    assert_eq!(fingerprint(&node), fingerprint(&reference), "the CPU fallback gives exactly the reference's state");
    drop(reference);

    // 2. Fallback off: the next block's check waits for the remote verifiers; nothing connects meanwhile.
    remote.set_stall(true);
    let next = Builder::on(&main).next(600);
    let n2 = node.clone();
    let waiting = std::thread::spawn(move || n2.accept_block(next));
    std::thread::sleep(Duration::from_secs(4));
    assert!(!waiting.is_finished(), "without the fallback the check waits for the remote verifiers");
    assert_eq!(node.height(), 14);

    // 3. Fallback on again: the waiting check goes to the CPU on its next try and the block connects. Every call reads
    //    the setting afresh, as it tries the remote verifiers first again: the node returns to them when they answer.
    remote.set_stall(false);
    let out = waiting.join().expect("the check returns");
    assert!(matches!(out, Ok(BlockOutcome::Connected { height: 15 })), "{out:?}");
    assert_eq!(node.height(), 15);

    drop(node);
    for d in [dir, reference_dir] {
        let _ = fs::remove_dir_all(d);
    }
}
