//! A testnet sequence, over real peer connections: a ledger node joins through a sync point, blocks
//! keep coming, the only full node restarts (out of memory, three times that day), and the ledger node restarts too.
//! At every step the ledger's model is the full node's and its tip is not assumed: the testnet ledger instead stayed
//! assumed at block 853 with the model of block 826, asking for a sync point whose pieces never came, and its wallet's
//! askmodel answered with that old model.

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

/// The model a node uses: its weights (a ledger node keeps no `model_root`, which needs the momentum it does not hold).
fn model(n: &Node) -> [u8; 32] {
    n.tip_state().weights_id
}

/// The ledger is at the full node's tip, checked (not assumed), with its model.
fn caught_up(l: &Node, a: &Node) -> bool {
    l.height() == a.height() && l.tip_id() == a.tip_id() && !l.tip_state().assumed && model(l) == model(a)
}

fn describe(l: &Node, a: &Node) -> String {
    format!(
        "ledger at {} (assumed {}, sync target {:?}), full node at {}; models equal: {}",
        l.height(),
        l.tip_state().assumed,
        l.sync_height(),
        a.height(),
        model(l) == model(a)
    )
}

#[test]
fn a_ledger_keeps_the_full_nodes_model_through_restarts_of_the_full_node_and_of_itself() {
    // The ledger's sync and block traces go to the test log: a failure here shows where the ledger stopped.
    // SAFETY: this test binary runs this one test; nothing reads the environment concurrently.
    unsafe { std::env::set_var("NB_TRACE_LEDGER", "1") };
    let (dir_a, dir_l) = (temp_dir("resync-a"), temp_dir("resync-l"));
    let mut x = Builder::new();
    x.state.verify_pow = true;
    x.shares = 3;
    let first: Vec<Block> = x.blocks(12, 600);

    // 1. A new ledger node joins through a sync point (12 blocks, more than SYNC_GAP behind).
    let a = full(&dir_a);
    for b in &first {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let ha = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let l = ledger(&dir_l);
    l.connect_peer(ha.addr).expect("connect");
    assert!(wait_for(|| caught_up(&l, &a), 120), "join: {}", describe(&l, &a));

    // 2. Blocks keep coming: the model follows each one.
    for _ in 0..3 {
        a.accept_block(x.next(600)).expect("full node");
        assert!(wait_for(|| caught_up(&l, &a), 60), "follow: {}", describe(&l, &a));
    }

    // 3. The full node restarts (its offers and caches are gone); the ledger reconnects and keeps following.
    drop(ha);
    drop(a);
    let a = full(&dir_a);
    let ha = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen again");
    l.connect_peer(ha.addr).expect("reconnect");
    for _ in 0..3 {
        a.accept_block(x.next(600)).expect("full node after its restart");
        assert!(wait_for(|| caught_up(&l, &a), 90), "after the full node's restart: {}", describe(&l, &a));
    }

    // 4. The ledger restarts: it comes back checked, with the full node's model, and follows the next block.
    drop(l);
    let l = ledger(&dir_l);
    l.connect_peer(ha.addr).expect("connect after the ledger's restart");
    assert!(wait_for(|| caught_up(&l, &a), 120), "after the ledger's restart: {}", describe(&l, &a));
    a.accept_block(x.next(600)).expect("full node");
    assert!(wait_for(|| caught_up(&l, &a), 90), "a block after the ledger's restart: {}", describe(&l, &a));

    // 5. Both restart together, the ledger first: it waits for the full node, then catches up.
    drop(l);
    drop(ha);
    drop(a);
    let l = ledger(&dir_l);
    let a = full(&dir_a);
    let ha = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let mut request = a.tip_state().next_root.to_vec();
    request.push(0);
    request.extend_from_slice(&u16::MAX.to_le_bytes());
    assert!(wait_for(|| a.serve_getwdelta(&request).is_some(), 15), "restarted full node lost the tip update");
    l.connect_peer(ha.addr).expect("connect");
    a.accept_block(x.next(600)).expect("full node");
    assert!(wait_for(|| caught_up(&l, &a), 300), "both restarted: {}", describe(&l, &a));

    drop((ha, a, l));
    for d in [dir_a, dir_l] {
        let _ = std::fs::remove_dir_all(d);
    }
}
