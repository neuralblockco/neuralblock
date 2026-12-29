//! A ledger node's model follows the chain (the node rules): after it installs the weights of its sync point, its
//! model is the full node's at every height, also when blocks keep coming during the download and when the full node
//! that offered the sync point restarts in the middle of it (testnet: the only full node restarted several times and the
//! ledger answered askmodel with a model 26 blocks old). Until the weights are installed, the tip is assumed and the
//! node says so.
//!
//! Own test binary: it shortens the piece stall through an environment variable.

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

/// Serves `b`'s next piece requests from `a`, at most `limit` pieces; how many were served.
fn serve_pieces(a: &Node, b: &Node, limit: usize) -> usize {
    let mut served = 0;
    while served < limit {
        let Some((_, frames)) = b.sync_piece_requests() else { break };
        if frames.is_empty() {
            break;
        }
        for f in frames.iter().take(limit - served) {
            match a.serve_getwsnappc(&payload(f)) {
                Some(reply) => {
                    let _ = b.take_wsnappc(&payload(&reply));
                    served += 1;
                }
                None => return served,
            }
        }
    }
    served
}

/// The model a node uses: its weights (a ledger node keeps no `model_root`, which needs the momentum it does not hold).
fn model(n: &Node) -> [u8; 32] {
    n.tip_state().weights_id
}

#[test]
fn the_ledger_model_is_the_full_nodes_after_blocks_during_the_download_and_a_restart_of_the_offerer() {
    let blocks = chain(9);

    // 1. Blocks keep coming during the download: the sync point is installed and the model then follows every block.
    let (da, db) = (temp_dir("lm-a"), temp_dir("lm-b"));
    let a = full_with(&da, &blocks[..6]);
    let b = ledger(&db);
    assert!(b.sync_request(1, 1_000, false).is_some());
    assert!(b.take_wsnapinfo(&payload(&a.serve_getwsnap().unwrap()), 1));
    for blk in &blocks[..6] {
        let _ = b.accept_block(blk.clone());
    }
    assert!(b.tip_state().assumed, "below the sync point the tip is assumed (the model is not the tip's)");
    assert_eq!(serve_pieces(&a, &b, 1), 1, "the first piece arrives");
    // The model at the sync point, then a new block on the network meanwhile, which the ledger cannot check yet.
    let at_sync_point = model(&a);
    assert!(matches!(a.accept_block(blocks[6].clone()), Ok(BlockOutcome::Connected { .. })));
    let _ = b.accept_block(blocks[6].clone());
    // The rest of the pieces (the full node still serves the offer it made).
    serve_pieces(&a, &b, usize::MAX);
    assert!(!b.tip_state().assumed, "the weights are installed despite the block that came during the download");
    assert_eq!(model(&b), at_sync_point, "the ledger's model is the full node's at the sync point");
    // (Following later blocks needs their coded updates from a full peer: tests/ledger_resync.rs, over P2P.)
    drop((a, b));

    // 2. The full node that offered the sync point restarts mid-download (its offer is gone): the ledger drops the
    //    stalled sync point, asks again, installs the new offer, and its model is the full node's.
    // SAFETY: this test binary runs this one test; nothing reads the environment concurrently.
    unsafe { std::env::set_var("NB_SYNC_PIECE_STALL_SECS", "1") };
    let (dc, dd) = (temp_dir("lm-c"), temp_dir("lm-d"));
    let c = full_with(&dc, &blocks[..6]);
    let d = ledger(&dd);
    assert!(d.sync_request(1, 1_000, false).is_some());
    assert!(d.take_wsnapinfo(&payload(&c.serve_getwsnap().unwrap()), 1));
    for blk in &blocks[..6] {
        let _ = d.accept_block(blk.clone());
    }
    assert_eq!(serve_pieces(&c, &d, 1), 1);
    drop(c);
    let c = open_with(&dc, test_network(), true);
    assert_eq!(serve_pieces(&c, &d, usize::MAX), 0, "the restarted node no longer holds the old offer");
    std::thread::sleep(std::time::Duration::from_millis(1_200));
    assert!(d.sync_piece_requests().is_none());
    assert_eq!(d.sync_height(), None, "the stalled sync point is dropped");
    // Asked again (another session: the first is still within its ask window), the restarted node's offer is taken.
    let ask = d.sync_request(2, 0, true).expect("a stuck ledger asks again");
    assert!(!ask.is_empty());
    assert!(d.take_wsnapinfo(&payload(&c.serve_getwsnap().unwrap()), 2));
    serve_pieces(&c, &d, usize::MAX);
    assert!(!d.tip_state().assumed, "the new offer's weights are installed");
    assert_eq!(model(&d), model(&c), "and the ledger's model is the full node's");
    drop((c, d));

    // 3. As on the testnet: the sync point is dropped (its source restarted mid-download), the tip stays assumed, and
    //    no new block comes. Over P2P, with nothing else happening, the ledger asks again by itself and installs.
    let (de, df) = (temp_dir("lm-e"), temp_dir("lm-f"));
    let e = full_with(&de, &blocks[..6]);
    let f = ledger(&df);
    assert!(f.sync_request(99, 1_000, false).is_some());
    assert!(f.take_wsnapinfo(&payload(&e.serve_getwsnap().unwrap()), 99));
    for blk in &blocks[..6] {
        let _ = f.accept_block(blk.clone());
    }
    // No piece arrives (on the testnet not one did; here the weights fit one piece, which would already install them).
    drop(e);
    let e = open_with(&de, test_network(), true);
    std::thread::sleep(std::time::Duration::from_millis(1_200));
    assert!(f.sync_piece_requests().is_none());
    assert_eq!(f.sync_height(), None, "the stalled sync point is dropped");
    assert!(f.tip_state().assumed, "and the tip stays assumed");
    let h = e.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    f.connect_peer(h.addr).expect("connect");
    assert!(
        common::wait_for(|| !f.tip_state().assumed && model(&f) == model(&e), 90),
        "a ledger with an assumed tip and no new block asks again and installs (assumed {}, sync target {:?})",
        f.tip_state().assumed,
        f.sync_height()
    );
    assert_eq!(f.height(), 6, "no new block was needed");
    // SAFETY: as above.
    unsafe { std::env::remove_var("NB_SYNC_PIECE_STALL_SECS") };
    drop((h, e, f));
    for dir in [da, db, dc, dd, de, df] {
        let _ = std::fs::remove_dir_all(dir);
    }
}
