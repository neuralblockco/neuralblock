//! With a single full node in reach (one network group), a new ledger node takes that node's sync point after the wait
//! (`sync_lone_after_secs`, mainnet and testnet: a single full node is often all there is on the testnet, and at a
//! network's start) instead of checking every block (about 12 hours on a CPU at the testnet's height); with no wait
//! configured (`None`) it never takes a sync point from one group. The ledger's checks are slowed down (`NB_CHECK_DELAY_MS`) as on a CPU, and the ask window and the wait are
//! shortened.

mod common;

use common::{Builder, open_with, temp_dir, test_network, wait_for};
use nb_node::{BlockOutcome, NetworkParams, Node, NodeConfig};

fn network(lone: Option<u64>) -> NetworkParams {
    let mut n = test_network();
    n.sync_min_sources = 2;
    n.sync_lone_after_secs = lone;
    n
}

fn ledger(dir: &std::path::Path, n: NetworkParams) -> Node {
    Node::open(NodeConfig { network: n, data_dir: dir.to_path_buf(), verify_pow: true, ledger: true }).expect("ledger")
}

#[test]
fn a_single_full_node_is_enough_after_the_wait_where_the_network_allows_it_and_never_where_it_does_not() {
    // SAFETY: this test binary runs this one test; the variables are set before any node thread starts.
    unsafe {
        std::env::set_var("NB_CHECK_DELAY_MS", "1500");
        std::env::set_var("NB_SYNC_ASK_SECS", "2");
    }
    let mut x = Builder::new();
    x.state.verify_pow = true;
    x.shares = 3;
    let blocks = x.blocks(40, 600);

    for (lone, tag) in [(None, "two-groups-only"), (Some(5), "lone-after-wait")] {
        let (da, dl) = (temp_dir(&format!("lone-a-{tag}")), temp_dir(&format!("lone-l-{tag}")));
        let a = open_with(&da, network(lone), true);
        for b in &blocks {
            assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
        }
        let h = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
        let l = ledger(&dl, network(lone));
        l.connect_peer(h.addr).expect("connect");
        match lone {
            None => {
                // Two groups required and one in reach: no sync point, the blocks are checked one by one.
                std::thread::sleep(std::time::Duration::from_secs(25));
                assert_eq!(l.sync_height(), None, "{tag}: a sync point from one network group was taken");
                assert_eq!(l.sync_point(), 0, "{tag}: no sync point installed");
                assert!(l.height() < blocks.len() as u32, "{tag}: the slowed checks are still going");
            }
            Some(_) => {
                assert!(
                    wait_for(|| l.sync_point() > 0 && !l.tip_state().assumed, 180),
                    "{tag}: no sync point from the single full node after the wait (at {}, sync target {:?})",
                    l.height(),
                    l.sync_height()
                );
                assert_eq!(l.tip_state().weights_id, a.tip_state().weights_id, "{tag}: the full node's model");
                assert_eq!(l.height(), a.height());
            }
        }
        drop((h, a, l));
        for d in [da, dl] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}
