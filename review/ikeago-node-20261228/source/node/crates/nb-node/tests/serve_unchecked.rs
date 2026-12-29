//! Blocks below a ledger node's sync point (connected without their checks) go to full-node peers, which check every
//! block themselves, and not to ledger peers (which would only get blocks they cannot check either). A full node behind
//! a ledger's sync point otherwise had no source when no other full node was online (testnet: the pool node at 756
//! with only ledger peers at 793 fetched nothing for ten minutes).

mod common;

use std::path::Path;
use std::time::Duration;

use common::{Builder, open_with, temp_dir, test_network, wait_for, wire};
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

/// The block ids of the `inv` a peer gets for `getblocks` from genesis.
fn inv_from_genesis(node: &Node, s: &mut std::net::TcpStream, genesis: [u8; 32]) -> usize {
    let mut locator = vec![1u8];
    locator.extend_from_slice(&genesis);
    assert!(wire::send(s, node, "getblocks", &locator));
    let end = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < end {
        match wire::read_frame(s) {
            Some((c, p)) if c == "inv" => return p.len().saturating_sub(1) / 33,
            Some(_) => continue,
            None => break,
        }
    }
    usize::MAX
}

#[test]
fn unchecked_blocks_go_to_full_peers_and_not_to_ledger_peers() {
    let (da, db) = (temp_dir("serve-a"), temp_dir("serve-b"));
    let blocks = chain(6);
    let a = open_with(&da, test_network(), true);
    for blk in &blocks {
        assert!(matches!(a.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    // A ledger node below its sync point: the six blocks connected without their checks.
    let b = ledger(&db);
    assert!(b.sync_request(1, 1_000, false).is_some());
    assert!(b.take_wsnapinfo(&payload(&a.serve_getwsnap().unwrap()), 1));
    for blk in &blocks {
        let _ = b.accept_block(blk.clone());
    }
    assert_eq!(b.height(), 6);
    assert!(b.tip_state().assumed);
    let genesis = b.chain_id();
    let p2p = b.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    // A full-node peer gets every block.
    let mut full = wire::connect(&b, p2p.addr, 1, 0);
    assert_eq!(inv_from_genesis(&b, &mut full, genesis), 6, "a full node is offered the unchecked blocks");
    // A ledger peer gets none of them.
    let mut led = wire::connect(&b, p2p.addr, 0, 0);
    assert_eq!(inv_from_genesis(&b, &mut led, genesis), 0, "a ledger peer is not");
    assert!(wait_for(|| b.peer_count() == 2, 5));
    drop((full, led, p2p, a, b));
    for d in [da, db] {
        let _ = std::fs::remove_dir_all(d);
    }
}
