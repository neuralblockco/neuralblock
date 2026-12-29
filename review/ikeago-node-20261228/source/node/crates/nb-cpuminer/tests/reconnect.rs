//! A miner that the node drops connects again and keeps mining; `invalidateblock` with a miner connected gives it a job
//! on the new tip and it keeps mining (a test run: the miner exited after the node closed its session following an
//! invalidateblock).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use nb_chain::demo;
use nb_node::node::Invalidated;
use nb_node::style::{ColorMode, Live, Log};
use nb_node::{Node, NodeConfig};
use nb_pow::neuralhash::{Dataset, Profile};
use nb_work::ANY_LANE;

fn wait_for<F: Fn() -> bool>(f: F, seconds: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < deadline {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    f()
}

/// A regtest node (easy target, every attempt a share) with its work service; the data directory and the address.
fn node(tag: &str) -> (Node, nb_node::daemon::WorkHandle, PathBuf) {
    let dir = std::env::temp_dir().join(format!("nb-cpuminer-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut network = nb_node::regtest();
    network.chain = demo::regtest_params_no_growth(network.chain.genesis_time);
    network.chain.anchor_bits = 0xE680_0000;
    network.chain.pow_limit_bits = 0xE680_0000;
    network.genesis.header.bits = 0xE680_0000;
    network.chain.share_ratio = [64, 64];
    network.magic = [0xAB, 0xCD, 0xEF, 0x07];
    network.p2p_port = 0;
    network.work_port = 0;
    network.rpc_port = 0;
    let node =
        Node::open(NodeConfig { network, data_dir: dir.clone(), verify_pow: true, ledger: false }).expect("node");
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    (node, work, dir)
}

fn files() -> nb_cpuminer::Datasets {
    let profile = Profile::parse(demo::PROFILE_R).unwrap();
    nb_cpuminer::datasets(vec![Arc::new(Dataset::test(&profile, 16))])
}

#[test]
fn a_miner_dropped_by_the_node_connects_again_and_keeps_mining() {
    let (node, work, dir) = node("reconnect");
    let addr = work.addr;
    let connect = || nb_cpuminer::start(addr, files(), 1, ANY_LANE, "test-miner");
    let miner = connect().expect("miner");
    assert!(wait_for(|| node.height() >= 2, 120), "no block before the drop");
    node.close_miner_sessions();
    assert!(wait_for(|| miner.stopped(), 30), "the session did not close");
    miner.stop();
    let h = node.height();
    let miner = nb_cpuminer::reconnect("test-miner", connect, || false).expect("connected again");
    assert!(wait_for(|| node.height() >= h + 2, 120), "no block after the reconnection (height {})", node.height());
    assert!(!miner.stopped());
    miner.stop();
    drop(work);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn invalidateblock_with_a_miner_connected_gives_it_a_job_on_the_new_tip() {
    let (node, work, dir) = node("invalidate");
    let miner = nb_cpuminer::start(work.addr, files(), 1, ANY_LANE, "test-miner").expect("miner");
    assert!(wait_for(|| node.height() >= 3, 120), "no blocks");
    let tip = node.tip_id();
    let h = node.height();
    let out = node.invalidate_block(tip).expect("invalidate");
    assert!(matches!(out, Invalidated::CutTo(_) | Invalidated::Switched(_)), "{out:?}");
    assert_ne!(node.tip_id(), tip);
    // The miner gets a job on the new tip and mines past the invalidated height on another block.
    assert!(wait_for(|| node.height() > h, 120), "mining did not resume (height {})", node.height());
    assert!(!miner.stopped(), "the miner's session stays open");
    assert!(node.miner_count() >= 1);
    miner.stop();
    drop(work);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
