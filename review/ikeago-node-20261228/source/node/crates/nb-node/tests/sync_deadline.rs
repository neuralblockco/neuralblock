// A ledger node's sync point (the node rules) reached with another block is dropped, and one never reached is dropped
// at its deadline. Its own test binary: it shortens the deadline through an environment variable.

mod common;

use std::path::Path;

use common::{Builder, open_with, temp_dir, test_network};
use nb_chain::Block;
use nb_node::Node;
use nb_node::node::BlockOutcome;

fn payload(frame: &[u8]) -> Vec<u8> {
    frame[24..].to_vec()
}

fn ledger(dir: &Path) -> Node {
    Node::open(nb_node::NodeConfig {
        network: test_network(),
        data_dir: dir.to_path_buf(),
        verify_pow: true,
        ledger: true,
    })
    .expect("ledger node")
}

fn chain(n: usize) -> Vec<Block> {
    let mut b = Builder::new();
    b.state.verify_pow = true;
    b.shares = 3;
    b.blocks(n, 600)
}

fn full_with(dir: &Path, blocks: &[Block]) -> Node {
    let a = open_with(dir, test_network(), true);
    for b in blocks {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    a
}

fn solicit(b: &Node, peer: u64, info: &[u8]) {
    assert!(b.sync_request(peer, 1_000, false).is_some());
    assert!(b.take_wsnapinfo(info, peer));
}

// A sync point the chain reaches with another block is dropped; one never reached is dropped at its deadline.
#[test]
fn a_wrong_or_unreached_sync_point_is_dropped() {
    let (da, db, dc) = (temp_dir("sa-reach-a"), temp_dir("sa-reach-b"), temp_dir("sa-reach-c"));
    let blocks = chain(6);
    let a = full_with(&da, &blocks);
    let info = payload(&a.serve_getwsnap().unwrap());
    // Another block id at the same height.
    let mut wrong = info.clone();
    wrong[4] ^= 1;
    let b = ledger(&db);
    solicit(&b, 1, &wrong);
    for blk in &blocks {
        let _ = b.accept_block(blk.clone());
    }
    assert!(b.sync_piece_requests().is_none());
    assert_eq!(b.sync_height(), None, "the chain reached the sync height with another block");
    // A sync point far ahead that is never reached (NB_SYNC_REACH_SECS 0: only the per-block allowance).
    // SAFETY: this test binary runs this one test; nothing reads the environment concurrently.
    unsafe { std::env::set_var("NB_SYNC_REACH_SECS", "0") };
    let mut far = info.clone();
    far[..4].copy_from_slice(&40u32.to_le_bytes());
    let c = ledger(&dc);
    solicit(&c, 2, &far);
    assert_eq!(c.sync_height(), Some(40));
    std::thread::sleep(std::time::Duration::from_millis(2_500));
    assert!(c.sync_piece_requests().is_none());
    assert_eq!(c.sync_height(), None, "an unreached sync point is dropped at its deadline");
    // SAFETY: as above.
    unsafe { std::env::remove_var("NB_SYNC_REACH_SECS") };
    drop((a, b, c));
    for d in [da, db, dc] {
        let _ = std::fs::remove_dir_all(d);
    }
}
