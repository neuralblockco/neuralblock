//! Chain operator tools (Bitcoin Core's `invalidateblock`, `reconsiderblock`, `getchaintips`, `preciousblock`,
//! `setnetworkactive`): this node's view of the chain only.

mod common;

use std::path::Path;

use common::{Builder, open, open_with, temp_dir, test_network, wait_for};
use nb_chain::Block;
use nb_node::node::Invalidated;
use nb_node::{BlockOutcome, Node, NodeConfig};

fn accept_all(node: &Node, blocks: &[Block]) {
    for b in blocks {
        node.accept_block(b.clone()).expect("accept");
    }
}

fn status_of(node: &Node, id: &[u8; 32]) -> Option<(&'static str, u32)> {
    node.chain_tips().into_iter().find(|t| t.hash == *id).map(|t| (t.status, t.branchlen))
}

// Invalidating a block three below the tip switches to a shorter valid branch with more work than its parent;
// reconsidering it switches back to the heavier chain.
#[test]
fn invalidate_switches_to_a_sibling_branch_and_reconsider_switches_back() {
    let dir = temp_dir("tools-switch");
    let main = Builder::new().blocks(5, 600);
    let branch = Builder::on(&main[..2]).blocks(2, 601); // heights 3, 4
    let node = open(&dir);
    accept_all(&node, &main);
    accept_all(&node, &branch);
    assert_eq!(node.tip_id(), main[4].id());
    assert_eq!(status_of(&node, &branch[1].id()), Some(("valid-fork", 2)));

    let out = node.invalidate_block(main[2].id()).expect("invalidate");
    assert_eq!(out, Invalidated::Switched(BlockOutcome::Reorged { height: 4, disconnected: 3, connected: 2 }));
    assert_eq!(node.tip_id(), branch[1].id());
    assert_eq!(status_of(&node, &branch[1].id()), Some(("active", 0)));
    assert_eq!(status_of(&node, &main[4].id()), Some(("invalid", 3)));
    // A block on the marked branch is refused.
    let on_bad = Builder::on(&main).next(600);
    assert!(node.accept_block(on_bad).is_err());

    let (removed, switched) = node.reconsider_block(main[2].id()).expect("reconsider");
    assert_eq!(removed, 1);
    assert_eq!(switched, Some(BlockOutcome::Reorged { height: 5, disconnected: 2, connected: 3 }));
    assert_eq!(node.tip_id(), main[4].id());
    assert_eq!(status_of(&node, &branch[1].id()), Some(("valid-fork", 2)));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// Without another branch the chain is cut back to the parent of the invalidated block, and the node extends it.
#[test]
fn invalidate_without_a_branch_cuts_the_chain_back() {
    let dir = temp_dir("tools-cut");
    let main = Builder::new().blocks(5, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    assert_eq!(node.invalidate_block(main[2].id()), Ok(Invalidated::CutTo(2)));
    assert_eq!((node.height(), node.tip_id()), (2, main[1].id()));
    assert_eq!(status_of(&node, &main[4].id()), Some(("invalid", 3)));
    assert_eq!(status_of(&node, &main[1].id()), Some(("active", 0)));
    let next = Builder::on(&main[..2]).next(601);
    assert!(matches!(node.accept_block(next), Ok(BlockOutcome::Connected { height: 3 })));
    // An unknown block and the genesis block are refused.
    assert_eq!(node.invalidate_block([7; 32]), Err("Block not found".into()));
    assert!(node.invalidate_block(node.network().genesis.id()).is_err());
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// At most MAX_DEEP_REORG (36) blocks can be disconnected: a block 40 deep is refused and not marked; 36 deep works.
#[test]
fn invalidate_respects_the_reorg_limit() {
    let dir = temp_dir("tools-depth");
    let main = Builder::new().blocks(40, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let err = node.invalidate_block(main[0].id()).unwrap_err();
    assert!(err.contains("at most 36"), "{err}");
    assert_eq!(node.height(), 40);
    assert!(node.chain_tips().iter().all(|t| t.status != "invalid"), "nothing was marked");
    assert_eq!(node.invalidate_block(main[4].id()), Ok(Invalidated::CutTo(4)));
    assert_eq!(node.height(), 4);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// The mark is kept across a restart (invalid_manual.dat); reconsidering after the restart brings the chain back.
#[test]
fn the_mark_survives_a_restart() {
    let dir = temp_dir("tools-restart");
    let main = Builder::new().blocks(5, 600);
    {
        let node = open(&dir);
        accept_all(&node, &main);
        assert_eq!(node.invalidate_block(main[2].id()), Ok(Invalidated::CutTo(2)));
    }
    let node = open(&dir);
    assert_eq!(node.height(), 2);
    assert!(node.accept_block(main[2].clone()).is_err() || node.height() == 2, "the marked block is refused");
    assert_eq!(node.height(), 2);
    let (removed, switched) = node.reconsider_block(main[2].id()).expect("reconsider");
    assert_eq!(removed, 1);
    assert!(matches!(switched, Some(BlockOutcome::Reorged { height: 5, .. })), "{switched:?}");
    assert_eq!(node.tip_id(), main[4].id());
    drop(node);
    let node = open(&dir);
    assert_eq!(node.height(), 5, "no mark after reconsiderblock");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// preciousblock: between two tips of equal work, the node switches to the one named, and back.
#[test]
fn precious_block_chooses_between_equal_tips() {
    let dir = temp_dir("tools-precious");
    let main = Builder::new().blocks(2, 600);
    let sib = Builder::on(&main[..1]).next(601);
    let node = open(&dir);
    accept_all(&node, &main);
    assert!(matches!(node.accept_block(sib.clone()), Ok(BlockOutcome::Side { .. })));
    assert_eq!(status_of(&node, &sib.id()), Some(("valid-fork", 1)));
    let out = node.precious_block(sib.id()).expect("precious");
    assert_eq!(out, Some(BlockOutcome::Reorged { height: 2, disconnected: 1, connected: 1 }));
    assert_eq!(node.tip_id(), sib.id());
    assert_eq!(node.precious_block(main[1].id()).expect("precious").map(|_| ()), Some(()));
    assert_eq!(node.tip_id(), main[1].id());
    // The active tip itself: nothing to do.
    assert_eq!(node.precious_block(main[1].id()), Ok(None));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// setnetworkactive false closes the sessions and refuses new ones (no block reaches the node); true lets it connect and
// sync again.
#[test]
fn network_activity_off_stops_relay_and_on_resumes_it() {
    let (da, db) = (temp_dir("tools-net-a"), temp_dir("tools-net-b"));
    let main = Builder::new().blocks(2, 600);
    let a = open(&da);
    let b = open(&db);
    accept_all(&a, &main);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| b.height() == 2, 30), "b did not sync");
    b.set_network_active(false);
    assert!(!b.network_active());
    assert!(wait_for(|| b.peer_count() == 0, 10), "the sessions are closed");
    assert!(b.connect_peer(handle.addr).is_err(), "no new session while off");
    common::extend(&a, 1, 600);
    std::thread::sleep(std::time::Duration::from_secs(2));
    assert_eq!(b.height(), 2, "no block while off");
    b.set_network_active(true);
    b.connect_peer(handle.addr).expect("connect again");
    assert!(wait_for(|| b.height() == 3 && b.tip_id() == a.tip_id(), 30), "b did not catch up");
    drop(handle);
    drop((a, b));
    for d in [da, db] {
        let _ = std::fs::remove_dir_all(d);
    }
}

fn probe_on(blocks: &[Block]) -> Builder {
    let mut b = Builder::on(blocks);
    b.state.verify_pow = true;
    b.shares = 3;
    b
}

fn ledger(dir: &Path) -> Node {
    Node::open(NodeConfig { network: test_network(), data_dir: dir.to_path_buf(), verify_pow: true, ledger: true })
        .expect("ledger node")
}

// A ledger node follows the full node through an invalidateblock: the full node leaves its heavier tip for a lighter
// sibling and builds on it; the ledger node reorganises to the new branch once it carries more work.
#[test]
fn a_ledger_node_follows_an_invalidate_on_the_full_node() {
    let (da, dl) = (temp_dir("tools-ledger-a"), temp_dir("tools-ledger-l"));
    let mut x = probe_on(&[]);
    let b1 = x.next(600);
    let mut y = probe_on(std::slice::from_ref(&b1));
    let b2 = y.next(600); // lists no share: lighter
    let b2x = x.next(601); // lists shares: heavier
    let b3 = y.next(600);
    let a = open_with(&da, test_network(), true);
    let l = ledger(&dl);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    l.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| l.peer_info().iter().any(|p| p.handshake), 15), "no handshake");
    for (h, b) in [(1, &b1), (2, &b2x)] {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
        assert!(wait_for(|| l.height() == h && l.tip_id() == b.id(), 60), "the ledger node stopped at {}", l.height());
    }
    assert!(matches!(a.accept_block(b2.clone()), Ok(BlockOutcome::Side { .. })));
    let out = a.invalidate_block(b2x.id()).expect("invalidate");
    assert!(matches!(out, Invalidated::Switched(BlockOutcome::Reorged { height: 2, .. })), "{out:?}");
    assert_eq!(a.tip_id(), b2.id());
    assert!(matches!(a.accept_block(b3.clone()), Ok(BlockOutcome::Connected { height: 3 })));
    assert!(
        wait_for(|| l.tip_id() == b3.id(), 90),
        "the ledger node did not follow (height {}, on 2x: {})",
        l.height(),
        l.tip_id() == b2x.id()
    );
    assert_eq!(l.tip_state().model.weights_root(), a.tip_state().model.weights_root());
    drop(handle);
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}
