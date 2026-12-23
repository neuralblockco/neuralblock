//! The node under the minimum share list (the consensus rules, the node rules): a job never lists fewer shares than
//! the minimum; a tip whose round lacks shares gives sibling jobs; a sibling of such a dead tip becomes the tip, while
//! an equal-work sibling of a live tip does not.

mod common;

use std::fs;
use std::time::{Duration, Instant};

use common::{Builder, open_with, temp_dir, test_network};
use nb_chain::{Block, demo};
use nb_node::Node;
use nb_node::node::now;

/// The test network with the rule on and a ratio of 40 (a full round needs 20 shares).
fn net() -> nb_node::NetworkParams {
    let mut n = test_network();
    n.chain.share_ratio = [40, 20];
    n.chain.min_shares_from = Some(3);
    n
}

/// A node and a builder that share `n` blocks, each listing 40 shares of its parent's round, the newest blocks dated
/// so the tip is recent (its round 600 s long).
fn setup(tag: &str, n: usize) -> (Node, Builder, std::path::PathBuf, Vec<Block>) {
    let dir = temp_dir(tag);
    let node = open_with(&dir, net(), false);
    let mut b = Builder::with(net());
    b.shares = 40;
    let start = now().saturating_sub(600 * n as u64 + 60);
    let mut blocks = Vec::new();
    for i in 0..n {
        let gap = if i == 0 { start.saturating_sub(b.state.tip_time()).max(1) } else { 600 };
        blocks.push(b.next(gap));
    }
    for blk in &blocks {
        node.accept_block(blk.clone()).expect("accept");
    }
    (node, b, dir, blocks)
}

#[test]
fn a_job_never_lists_fewer_than_the_minimum() {
    let (node, b, dir, blocks) = setup("min-job", 6);
    let tip = blocks.last().unwrap();
    let t = now();
    let min = node.min_shares_next(t);
    assert_eq!(min.kmin, 20, "a full 600 s round");
    assert_eq!(node.round_held(), 0, "the node has none of the tip's round yet");
    // No shares of the round: the job is on a sibling of the tip, with the tip's own list.
    let id = node.make_job(demo::MINER_LOCK, 0, t).expect("a sibling job");
    let (parent, height, listed) = node.job_summary(id).unwrap();
    assert_eq!((parent, height, listed), (tip.header.parent, node.height(), tip.shares.len()), "sibling of the tip");
    // The round's shares arrive: a job on the tip that lists at least the minimum (once its commitment is ready).
    node.accept_peer_shares(tip.header.parent, &b.pending, None, None).expect("shares of the round");
    assert!(node.round_held() >= 20);
    let deadline = Instant::now() + Duration::from_secs(60);
    let id = loop {
        match node.make_job(demo::MINER_LOCK, 0, now()) {
            Ok(id) if node.job_summary(id).unwrap().0 == tip.id() => break id,
            Ok(_) | Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(200)),
            other => panic!("no job on the tip: {other:?}"),
        }
    };
    let (parent, _, listed) = node.job_summary(id).unwrap();
    assert_eq!(parent, tip.id());
    assert!(listed >= 20, "{listed} listed: at least the minimum");
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_sibling_of_a_dead_tip_becomes_the_tip_and_of_a_live_tip_does_not() {
    // Dead tip: the node holds none of the tip's round. A sibling with the tip's list (equal work) takes its place.
    let (node, _, dir, blocks) = setup("min-dead", 6);
    let (tip, below) = blocks.split_last().unwrap();
    let mut alt = Builder::with_on(net(), below);
    let (sibling, _) = demo::mine(&alt.state, 0, vec![], tip.shares.clone(), 700, 0);
    alt.state.connect_block(&sibling).expect("the sibling is valid");
    node.accept_block(sibling.clone()).expect("accept the sibling");
    assert_eq!(node.tip_id(), sibling.id(), "the chain moves on through the sibling of a dead tip");
    drop(node);
    let _ = fs::remove_dir_all(dir);

    // Live tip: the node holds the round's shares. An equal-work sibling stays a side block (first seen wins).
    let (node, b, dir, blocks) = setup("min-live", 6);
    let (tip, below) = blocks.split_last().unwrap();
    node.accept_peer_shares(tip.header.parent, &b.pending, None, None).expect("shares of the round");
    let alt = Builder::with_on(net(), below);
    let (sibling, _) = demo::mine(&alt.state, 0, vec![], tip.shares.clone(), 700, 0);
    node.accept_block(sibling).expect("accept the sibling");
    assert_eq!(node.tip_id(), tip.id(), "a live tip keeps its place on equal work");
    drop(node);
    let _ = fs::remove_dir_all(dir);
}
