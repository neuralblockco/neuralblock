// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Nodes on regtest with `verify_pow` enabled: blocks mined with real share lists (every ticket and share evaluated
//! with NeuralHash) synchronise, survive a restart and reorganisations, and every node ends on the model of a replay
//! from the genesis block. The model is consensus state, so equal `model_root` after every path is the property under
//! test.

mod common;

use std::path::Path;

use common::{Builder, open_with, temp_dir, test_network, wait_for};
use nb_chain::Block;
use nb_node::{BlockOutcome, Node};

fn open(dir: &Path) -> Node {
    open_with(dir, test_network(), true)
}

/// A builder that checks proofs and lists three shares per block.
fn probe() -> Builder {
    let mut b = Builder::new();
    b.state.verify_pow = true;
    b.shares = 3;
    b
}

/// A probe after `blocks`, which another miner found.
fn following(blocks: &[Block]) -> Builder {
    let mut b = Builder::on(blocks);
    b.state.verify_pow = true;
    b.shares = 3;
    b
}

// Initial block download of 22 blocks whose share lists train the model: the downloading node reaches the model of
// the miner.
#[test]
fn two_nodes_synchronise_twenty_two_blocks_with_shares() {
    let (dir_a, dir_b) = (temp_dir("shares-sync-a"), temp_dir("shares-sync-b"));
    let mut p = probe();
    let blocks = p.blocks(22, 600);
    let listed: usize = blocks.iter().map(|b| b.shares.len()).sum();
    assert_eq!(listed, 21 * 3, "every block after the first lists its parent's round");

    let a = open(&dir_a);
    for b in &blocks {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    assert_eq!(a.model_root(), p.state.tip_state().model_root);

    let b = open(&dir_b);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| b.height() == 22 && b.tip_id() == a.tip_id(), 120), "B did not sync, height {}", b.height());
    assert_eq!(b.model_root(), a.model_root());
    assert_ne!(b.model_root(), probe().state.tip_state().model_root, "the model moved");
    drop(handle);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// The node restarts from its checkpoint snapshot (block 12) and replays the rest; the model equals the miner's, and
// the node keeps accepting blocks on it.
#[test]
fn a_restarted_node_rebuilds_the_model() {
    let dir = temp_dir("shares-restart");
    let mut p = probe();
    let blocks = p.blocks(14, 600);
    let before = {
        let node = open(&dir);
        for b in &blocks {
            node.accept_block(b.clone()).expect("connect");
        }
        node.model_root()
    };
    let node = open(&dir);
    assert_eq!(node.start().loaded, Some(12));
    assert_eq!(node.height(), 14);
    assert_eq!(node.model_root(), before);
    assert_eq!(node.model_root(), p.state.tip_state().model_root);
    let next = p.next(600);
    assert!(matches!(node.accept_block(next), Ok(BlockOutcome::Connected { height: 15 })));
    assert_eq!(node.model_root(), p.state.tip_state().model_root);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// A reorganisation to branch Y and back to branch X: the model after each switch equals a replay of that chain.
#[test]
fn nodes_follow_reorganisations_back_and_forth_on_the_model_of_a_replay() {
    let (dir_a, dir_b) = (temp_dir("shares-reorg-a"), temp_dir("shares-reorg-b"));
    let mut main = probe();
    let prefix = main.blocks(4, 600);
    let x = following(&prefix).blocks(6, 601); // heights 5..10
    let y = following(&prefix).blocks(4, 602); // heights 5..8
    assert_ne!(x[0].id(), y[0].id());

    // A holds X up to height 7, B holds Y up to height 8
    let a = open(&dir_a);
    for b in prefix.iter().chain(&x[..3]) {
        a.accept_block(b.clone()).expect("a connects");
    }
    let b = open(&dir_b);
    for blk in prefix.iter().chain(&y) {
        b.accept_block(blk.clone()).expect("b connects");
    }
    assert_eq!((a.height(), b.height()), (7, 8));
    let handle = b.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    a.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| a.height() == 8 && a.tip_id() == b.tip_id(), 120), "A did not switch to Y");
    let replay_y = following(&[prefix.clone(), y.clone()].concat());
    assert_eq!(a.model_root(), replay_y.state.tip_state().model_root);
    drop(handle);

    // X grows past Y: block 8 of X is a side block (equal work), block 9 reorganises back, block 10 extends the tip.
    let outcomes: Vec<BlockOutcome> =
        x[3..].iter().map(|blk| a.accept_block(blk.clone()).expect("a takes the extension of X")).collect();
    assert!(matches!(outcomes[0], BlockOutcome::Side { .. }), "{outcomes:?}");
    assert!(matches!(outcomes[1], BlockOutcome::Reorged { .. }), "{outcomes:?}");
    assert!(matches!(outcomes[2], BlockOutcome::Connected { .. }), "{outcomes:?}");
    assert_eq!(a.height(), 10);
    assert_eq!(a.tip_id(), x[5].id());
    let replay_x = following(&[prefix, x].concat());
    assert_eq!(a.model_root(), replay_x.state.tip_state().model_root);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// A ledger node (the node rules: weights-only states, no replay of listed shares) follows a full node block by block:
// it checks each winning attempt with the bound-sum chunks it fetches (`getwbind`, proofs checked), forms each model
// from the coded update it fetches (`wdinv` / `getwdelta` / `wdelta`, checked against tag 1), ends on the full node's
// weights, refuses to mine, and restarts from its own checkpoint with the streams it kept on disk.
#[test]
fn a_ledger_node_follows_a_full_node() {
    let (dir_a, dir_b) = (temp_dir("ledger-a"), temp_dir("ledger-b"));
    let mut p = probe();
    let blocks = p.blocks(14, 600);
    let ledger = |dir: &Path| {
        let config = nb_node::NodeConfig {
            network: test_network(),
            data_dir: dir.to_path_buf(),
            verify_pow: true,
            ledger: true,
        };
        Node::open(config).expect("ledger node")
    };
    let a = open(&dir_a);
    let b = ledger(&dir_b);
    assert!(b.is_ledger() && !a.is_ledger());
    assert!(b.tip_state().model.is_weights_only());
    assert!(b.make_job([1; 32], 0, nb_node::node::now()).is_err(), "a ledger node cannot mine");
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| b.peer_info().iter().any(|p| p.handshake), 15), "no handshake");
    // One block at a time: the full node keeps the bound sums of its last states only, so a ledger node keeps up.
    for (i, block) in blocks.iter().enumerate() {
        assert!(matches!(a.accept_block(block.clone()), Ok(BlockOutcome::Connected { .. })));
        let h = i as u32 + 1;
        assert!(wait_for(|| b.height() == h, 60), "the ledger node stopped at {} of {h}", b.height());
    }
    let (sa, sb) = (a.tip_state(), b.tip_state());
    assert_eq!(sb.model.weights_root(), sa.model.weights_root(), "the same weights");
    assert_eq!(sb.model.weights_id(), sa.model.weights_id());
    assert_eq!((sb.next_root, sb.bind, sb.bind_next), (sa.next_root, sa.bind, sa.bind_next));
    assert!(sb.model.is_weights_only());
    drop(b);
    // Restart: the checkpoint of block 12 (weights only), then blocks 13 and 14 replayed from the kept streams.
    let b = ledger(&dir_b);
    assert_eq!(b.start().loaded, Some(12));
    assert_eq!(b.height(), 14);
    assert_eq!(b.tip_state().model.weights_root(), sa.model.weights_root());
    drop(handle);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// A ledger node keeps following when blocks come faster than their coded updates: the full node takes 14 blocks in quick
// succession (as a fast regtest miner makes them), and the ledger node, connected from the start, must reach the tip and
// the same weights. A block that arrives before its update is checked again once the update is in.
#[test]
fn a_ledger_node_keeps_up_with_fast_blocks() {
    let (dir_a, dir_b) = (temp_dir("ledger-fast-a"), temp_dir("ledger-fast-b"));
    let mut p = probe();
    let blocks = p.blocks(14, 600);
    let a = open(&dir_a);
    let b = Node::open(nb_node::NodeConfig {
        network: test_network(),
        data_dir: dir_b.to_path_buf(),
        verify_pow: true,
        ledger: true,
    })
    .expect("ledger node");
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| b.peer_info().iter().any(|p| p.handshake), 15), "no handshake");
    for block in &blocks {
        assert!(matches!(a.accept_block(block.clone()), Ok(BlockOutcome::Connected { .. })));
        std::thread::sleep(std::time::Duration::from_millis(150));
    }
    // A node that falls behind the bound sums a full node keeps rejoins through a sync point (stale tip): allow for it.
    // At a sync point the tip is reached first and the weights are installed after it: wait for both.
    assert!(
        wait_for(|| b.height() == 14 && !b.tip_state().assumed, 240),
        "the ledger node stopped at {} of 14 (assumed {})",
        b.height(),
        b.tip_state().assumed
    );
    assert_eq!(b.tip_state().model.weights_root(), a.tip_state().model.weights_root(), "the same weights");
    drop(handle);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// A ledger node that connects long after the full node has built its chain (whose old chunks and updates nobody holds
// any more) joins through a sync point (the node rules): it connects the old blocks without their winning-attempt
// checks, downloads the weights at the full node's tip in pieces, checks them against tag 1, and then checks the next
// blocks fully, ending on the full node's weights and history.
#[test]
fn a_late_ledger_node_joins_through_a_sync_point() {
    let (dir_a, dir_b) = (temp_dir("ledger-late-a"), temp_dir("ledger-late-b"));
    let mut p = probe();
    let blocks = p.blocks(22, 600);
    let a = open(&dir_a);
    for block in &blocks[..20] {
        assert!(matches!(a.accept_block(block.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let b = Node::open(nb_node::NodeConfig {
        network: test_network(),
        data_dir: dir_b.to_path_buf(),
        verify_pow: true,
        ledger: true,
    })
    .expect("ledger node");
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    // Each side sees what the other is (getpeerinfo "kind"): the ledger node's peer is a full node, and the reverse.
    assert!(wait_for(|| b.peer_info().iter().any(|p| p.handshake) && a.peer_info().iter().any(|p| p.handshake), 15));
    assert!(b.peer_info().iter().all(|p| p.full), "the ledger node sees a full node");
    assert!(a.peer_info().iter().all(|p| !p.full), "the full node sees a ledger node");
    assert!(
        wait_for(|| b.height() == 20 && !b.tip_state().assumed, 120),
        "the ledger node is at {} (assumed {})",
        b.height(),
        b.tip_state().assumed
    );
    // Blocks after the sync point come one interval apart, as on a live network (a full node keeps the bound sums of
    // its newest states only).
    for (i, block) in blocks[20..].iter().enumerate() {
        assert!(matches!(a.accept_block(block.clone()), Ok(BlockOutcome::Connected { .. })));
        let h = 21 + i as u32;
        assert!(wait_for(|| b.height() == h, 90), "the ledger node stopped at {} of {h}", b.height());
    }
    assert!(
        wait_for(|| b.height() == 22, 60),
        "the ledger node stopped at {} of 22 after the sync point; its peers {:?}; the full node's peers {:?}",
        b.height(),
        b.peer_info().iter().map(|p| (p.address.clone(), p.handshake, p.height)).collect::<Vec<_>>(),
        a.peer_info().iter().map(|p| (p.address.clone(), p.handshake, p.height)).collect::<Vec<_>>()
    );
    let (sa, sb) = (a.tip_state(), b.tip_state());
    assert!(!sb.assumed, "blocks after the sync point are checked fully");
    assert_eq!(sb.model.weights_root(), sa.model.weights_root(), "the same weights");
    assert_eq!(sb.history, sa.history, "the same history tree");
    // It passes on only the blocks it checked: those after the sync point (block 20), not those it took unchecked.
    assert_eq!(b.unchecked_upto(), 20);
    assert!(!b.may_serve_block(&blocks[0].id()) && !b.may_serve_block(&blocks[19].id()));
    assert!(b.may_serve_block(&blocks[20].id()) && b.may_serve_block(&blocks[21].id()));
    let saved = std::fs::read(dir_b.join("syncpoint.dat")).expect("the sync point is saved for restarts");
    assert_eq!(saved, 20u32.to_le_bytes());
    drop(handle);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// The edge case of the GPU run: a ledger node starts from block 0 while the full node is at block 30 and blocks keep
// coming every 300 ms (faster than a ledger node can follow on regtest). It joins through a sync point, may fall behind
// the bound sums the full node keeps, rejoins at a newer one, and once the blocks stop it must reach the full node's tip
// with the sync weights installed and the same weights.
#[test]
fn a_ledger_node_joins_while_blocks_keep_coming() {
    let (dir_a, dir_b) = (temp_dir("ledger-busy-a"), temp_dir("ledger-busy-b"));
    let mut p = probe();
    let blocks = p.blocks(60, 600);
    let a = open(&dir_a);
    for block in &blocks[..30] {
        assert!(matches!(a.accept_block(block.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let b = Node::open(nb_node::NodeConfig {
        network: test_network(),
        data_dir: dir_b.to_path_buf(),
        verify_pow: true,
        ledger: true,
    })
    .expect("ledger node");
    b.connect_peer(handle.addr).expect("connect");
    for block in &blocks[30..] {
        assert!(matches!(a.accept_block(block.clone()), Ok(BlockOutcome::Connected { .. })));
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
    assert!(
        wait_for(|| b.height() == 60 && !b.tip_state().assumed, 300),
        "the ledger node is at {} (assumed {}) of 60",
        b.height(),
        b.tip_state().assumed
    );
    assert_eq!(b.tip_state().model.weights_root(), a.tip_state().model.weights_root());
    drop(handle);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}
