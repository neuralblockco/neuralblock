//! A ledger node and a competing block at the tip's height, as in the S6 testnet run: the full node connected block 2,
//! then a sibling 2' with more listed share work (stale work of the miner), reorganised to it, and built block 3 on
//! it. Both ledger nodes stopped at 2' with no result. The ledger node must reorganise to 2' and follow the new branch
//! (3' needs the coded update of 2' and 4' the bound-sum chunks committed by 2').

mod common;

use std::path::Path;

use common::{Builder, open_with, temp_dir, test_network, wait_for};
use nb_chain::Block;
use nb_node::{BlockOutcome, Node, NodeConfig};

fn full(dir: &Path) -> Node {
    open_with(dir, test_network(), true)
}

fn ledger(dir: &Path) -> Node {
    Node::open(NodeConfig { network: test_network(), data_dir: dir.to_path_buf(), verify_pow: true, ledger: true })
        .expect("ledger node")
}

/// A builder that checks proofs and lists three shares per block, after `blocks`.
fn probe_on(blocks: &[Block]) -> Builder {
    let mut b = Builder::on(blocks);
    b.state.verify_pow = true;
    b.shares = 3;
    b
}

#[test]
fn a_ledger_node_follows_a_heavier_sibling_of_its_tip_and_its_children() {
    let (dir_a, dir_l) = (temp_dir("ledger-sibling-a"), temp_dir("ledger-sibling-l"));
    // X: block 1 with three share records of its round pending; X lists them in 2', so 2' is heavier.
    let mut x = probe_on(&[]);
    let b1 = x.next(600);
    // Y: the same block 1, then a block 2 that lists no share (its builder holds no record of the round).
    let b2 = probe_on(std::slice::from_ref(&b1)).next(600);
    let b2x = x.next(601);
    assert!(b2.shares.is_empty() && !b2x.shares.is_empty(), "2' lists shares, 2 none");
    let b3x = x.next(600);
    let b4x = x.next(600);

    let a = full(&dir_a);
    let l = ledger(&dir_l);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    l.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| l.peer_info().iter().any(|p| p.handshake), 15), "no handshake");

    for (h, b) in [(1, &b1), (2, &b2)] {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
        assert!(wait_for(|| l.height() == h && l.tip_id() == b.id(), 60), "the ledger node stopped at {}", l.height());
    }
    // The full node takes the heavier sibling and reorganises; the ledger node must follow within the time limit.
    let out = a.accept_block(b2x.clone()).expect("2' on the full node");
    assert_eq!(out, BlockOutcome::Reorged { height: 2, disconnected: 1, connected: 1 });
    assert!(
        wait_for(|| l.tip_id() == b2x.id(), 60),
        "the ledger node did not reorganise to 2' (tip at height {}, is 2: {})",
        l.height(),
        l.tip_id() == b2.id()
    );
    for (h, b) in [(3, &b3x), (4, &b4x)] {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
        assert!(
            wait_for(|| l.height() == h && l.tip_id() == b.id(), 60),
            "the ledger node stopped at {} on the new branch",
            l.height()
        );
    }
    let (sa, sl) = (a.tip_state(), l.tip_state());
    assert_eq!(sl.model.weights_root(), sa.model.weights_root(), "the same weights");
    assert_eq!((sl.next_root, sl.bind, sl.bind_next), (sa.next_root, sa.bind, sa.bind_next));
    drop(handle);
    drop((a, l));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_l);
}

// The same reorganisation without a network: the ledger node takes 1, 2, then 2' (heavier) and 3' directly. The
// reorganisation connects 2' on the side state its check produced, and the old tip is restored from its kept state
// when the branch fails; here it succeeds.
#[test]
fn a_ledger_node_reorganises_to_a_heavier_sibling_without_a_second_check() {
    let dir_l = temp_dir("ledger-sibling-local");
    let mut x = probe_on(&[]);
    let b1 = x.next(600);
    let b2 = probe_on(std::slice::from_ref(&b1)).next(600);
    let b2x = x.next(601);
    let l = ledger(&dir_l);
    for b in [&b1, &b2] {
        assert!(matches!(l.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let out = l.accept_block(b2x.clone()).expect("2' on the ledger node");
    assert_eq!(out, BlockOutcome::Reorged { height: 2, disconnected: 1, connected: 1 });
    assert_eq!(l.tip_id(), b2x.id());
    // 2 is a side block now; it does not come back with equal or less work.
    assert!(matches!(l.accept_block(b2.clone()), Ok(BlockOutcome::AlreadyKnown)));
    drop(l);
    let _ = std::fs::remove_dir_all(&dir_l);
}

// A reorganisation that connects two blocks (seen in a testnet run): the full node published only the new tip's coded update,
// so a ledger node on the old branch could not check the new tip (it needs the update of the block below it) and
// stopped. Every block the reorganisation connects must have its update published.
#[test]
fn a_ledger_node_follows_a_two_block_reorganisation() {
    let (dir_a, dir_l) = (temp_dir("ledger-two-a"), temp_dir("ledger-two-l"));
    let mut x = probe_on(&[]);
    let b1 = x.next(600);
    // Y: blocks 2 and 3 with no listed shares; X: 2' and 3' listing shares, so only 3' makes X heavier.
    let mut y = probe_on(std::slice::from_ref(&b1));
    y.shares = 0;
    let (b2, b3) = (y.next(600), y.next(600));
    let (b2x, b3x, b4x) = (x.next(601), x.next(600), x.next(600));
    assert!(b2.shares.is_empty() && b3.shares.is_empty() && !b2x.shares.is_empty() && !b3x.shares.is_empty());

    let a = full(&dir_a);
    let l = ledger(&dir_l);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    l.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| l.peer_info().iter().any(|p| p.handshake), 15), "no handshake");
    for (h, b) in [(1, &b1), (2, &b2), (3, &b3)] {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
        assert!(wait_for(|| l.height() == h && l.tip_id() == b.id(), 60), "the ledger node stopped at {}", l.height());
    }
    assert!(
        !matches!(a.accept_block(b2x.clone()), Ok(BlockOutcome::Connected { .. }) | Ok(BlockOutcome::Reorged { .. })),
        "2' alone is not heavier"
    );
    let out = a.accept_block(b3x.clone()).expect("3' on the full node");
    assert_eq!(out, BlockOutcome::Reorged { height: 3, disconnected: 2, connected: 2 });
    assert!(
        wait_for(|| l.tip_id() == b3x.id(), 120),
        "the ledger node did not follow the reorganisation (height {})",
        l.height()
    );
    assert!(matches!(a.accept_block(b4x.clone()), Ok(BlockOutcome::Connected { .. })));
    assert!(
        wait_for(|| l.tip_id() == b4x.id(), 120),
        "the ledger node stopped after the reorganisation at {}",
        l.height()
    );
    drop((a, l));
    for d in [dir_a, dir_l] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// A deeper reorganisation (a test run cut the chain back 7 blocks): the full node published the coded
// updates of the branch blocks from the chain's kept states, which are only the tip's and its parent's, so the blocks
// further down had none and a ledger node following the branch stopped at the first of them. Their bound sums must be
// held as well (the branch blocks were side blocks when their states were made).
#[test]
fn a_ledger_node_follows_a_four_block_reorganisation() {
    let (dir_a, dir_l) = (temp_dir("ledger-four-a"), temp_dir("ledger-four-l"));
    let mut x = probe_on(&[]);
    let b1 = x.next(600);
    // Y: blocks 2-5 with no listed shares; X: 2'-6' listing shares, heavier only once it has four blocks.
    let mut y = probe_on(std::slice::from_ref(&b1));
    y.shares = 0;
    let ys: Vec<Block> = (0..4).map(|_| y.next(600)).collect();
    let mut xs: Vec<Block> = vec![x.next(601)];
    xs.extend((0..4).map(|_| x.next(600)));

    let a = full(&dir_a);
    let l = ledger(&dir_l);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    l.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| l.peer_info().iter().any(|p| p.handshake), 15), "no handshake");
    assert!(matches!(a.accept_block(b1.clone()), Ok(BlockOutcome::Connected { .. })));
    for (i, b) in ys.iter().enumerate() {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
        let h = i as u32 + 2;
        assert!(wait_for(|| l.height() == h && l.tip_id() == b.id(), 60), "the ledger node stopped at {}", l.height());
    }
    let mut reorged = None;
    for (i, b) in xs.iter().enumerate() {
        match a.accept_block(b.clone()).expect("a branch block") {
            BlockOutcome::Reorged { connected, .. } => {
                reorged = Some((i, connected));
                break;
            }
            other => assert!(matches!(other, BlockOutcome::Side { .. }), "{other:?}"),
        }
    }
    let (at, connected) = reorged.expect("the branch with listed shares becomes heavier");
    assert!(connected >= 3, "a reorganisation of {connected} blocks: too shallow to test the blocks below");
    assert!(
        wait_for(|| l.tip_id() == xs[at].id(), 180),
        "the ledger node did not follow the {connected}-block reorganisation (height {})",
        l.height()
    );
    for b in &xs[at + 1..] {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
        assert!(wait_for(|| l.tip_id() == b.id(), 120), "the ledger node stopped after the reorganisation");
    }
    assert_eq!(
        l.tip_state().model.weights_root(),
        a.tip_state().model.weights_root(),
        "the ledger node's model is the full node's"
    );
    drop((a, l));
    for d in [dir_a, dir_l] {
        let _ = std::fs::remove_dir_all(d);
    }
}
