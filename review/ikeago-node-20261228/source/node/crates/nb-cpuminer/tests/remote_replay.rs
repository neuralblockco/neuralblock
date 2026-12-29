//! A full node without a GPU (`--remote-replay`) whose every replay runs on a verifier session, while another
//! session mines. The critical property is exactness: the node's model update is
//! computed from sums it did not compute itself, so a second node that checks every block with its own replays must
//! accept the whole chain (one wrong bit in a sum and the first node commits weights the second refuses). Then the
//! verifier leaves. With `--no-cpu-fallback` the node waits; a new verifier connects and it goes on. With the CPU
//! fallback (the default) the node goes on without any verifier, its checks on the CPU reference engine, and the
//! independent node still accepts every block.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use nb_chain::demo;
use nb_node::style::{ColorMode, Live, Log};
use nb_node::{NetworkParams, Node, NodeConfig};
use nb_pow::neuralhash::eval::{Evaluator, HostResident, ReferenceEngine};
use nb_pow::neuralhash::{Dataset, Profile};
use nb_work::ANY_LANE;

fn wait_for<F: Fn() -> bool>(f: F, seconds: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < deadline {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    f()
}

fn network() -> NetworkParams {
    let mut network = nb_node::regtest();
    network.chain = demo::regtest_params_no_growth(network.chain.genesis_time);
    network.chain.anchor_bits = 0xE680_0000;
    network.chain.pow_limit_bits = 0xE680_0000;
    network.genesis.header.bits = 0xE680_0000;
    network.chain.share_ratio = [64, 64];
    network.magic = [0xAB, 0xCD, 0xEF, 0x0B];
    (network.p2p_port, network.work_port, network.rpc_port) = (0, 0, 0);
    network
}

fn open(tag: &str, evaluator: Option<Arc<dyn Evaluator>>) -> (Node, PathBuf) {
    let dir = std::env::temp_dir().join(format!("nb-remote-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut net = network();
    net.chain.evaluator = evaluator;
    let node =
        Node::open(NodeConfig { network: net, data_dir: dir.clone(), verify_pow: true, ledger: false }).expect("node");
    node.address_book().allow_local();
    (node, dir)
}

fn files() -> nb_cpuminer::Datasets {
    let profile = Profile::parse(demo::PROFILE_R).unwrap();
    nb_cpuminer::datasets(vec![Arc::new(Dataset::test(&profile, 16))])
}

#[test]
fn a_node_whose_replays_run_on_a_verifier_builds_a_chain_an_independent_node_accepts() {
    let remote = nb_node::remote::remote();
    let (a, dir_a) = open("a", Some(remote.clone() as Arc<dyn Evaluator>));
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    a.set_miner_lock(demo::MINER_LOCK);
    let work = a.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");

    // The verifier: its own session, no mining (the verification session), the C reference with software
    // running sums.
    let verifier = nb_cpuminer::start_verifying(
        work.addr,
        "verifier",
        ANY_LANE,
        files(),
        Some(Arc::new(HostResident::new(Arc::new(ReferenceEngine))) as Arc<dyn Evaluator>),
        |_| Vec::new(),
    )
    .expect("verifier");
    assert!(wait_for(|| remote.attached(), 30), "the node did not take the verifier session");

    // A miner on another session: every share and block it reports makes the node replay through the verifier.
    let miner = nb_cpuminer::start(work.addr, files(), 1, ANY_LANE, "miner").expect("miner");
    assert!(wait_for(|| a.height() >= 4, 300), "the remote-replay node did not grow (height {})", a.height());
    assert!(remote.answered() > 0, "no replay was answered by the verifier");
    let listed: usize = (1..=a.height()).filter_map(|h| a.block_at(h)).map(|b| b.shares.len()).sum();
    assert!(listed > 0, "the blocks list no shares: the sums were never exercised");

    // Exactness: an ordinary node checks every block with its own replays and reaches the same tip.
    let (b, dir_b) = open("b", None);
    let listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(listen.addr).expect("b dials a");
    let tip = a.tip_id();
    assert!(
        wait_for(|| b.height() >= a.height().min(4) && b.has_block(&tip), 300),
        "the independent node did not accept the remote-replay chain (a {} at {:02x?}.., b {})",
        a.height(),
        &tip[..4],
        b.height()
    );

    // The verifier leaves. Without the CPU fallback the node waits for a verifier, so it adds at most the block whose
    // checks were already answered.
    remote.set_stall(true);
    verifier.stop();
    assert!(wait_for(|| !remote.attached(), 30), "the node kept a closed verifier session");
    let h = a.height();
    std::thread::sleep(Duration::from_secs(20));
    assert!(a.height() <= h + 1, "the node went on without its verifier (height {} from {h})", a.height());
    // A new verifier connects: the waiting calls are sent again and mining goes on; the chain stays valid.
    let verifier = nb_cpuminer::start_verifying(
        work.addr,
        "verifier",
        ANY_LANE,
        files(),
        Some(Arc::new(HostResident::new(Arc::new(ReferenceEngine))) as Arc<dyn Evaluator>),
        |_| Vec::new(),
    )
    .expect("second verifier");
    assert!(wait_for(|| remote.attached(), 30), "the node did not take the new verifier session");
    let h = a.height();
    assert!(
        wait_for(|| a.height() >= h + 2, 300),
        "the node did not go on with the new verifier (height {})",
        a.height()
    );
    let tip = a.tip_id();
    assert!(wait_for(|| b.has_block(&tip), 300), "the independent node refused blocks made with the new verifier");

    // The CPU fallback (the default): the verifier leaves again and the node goes on, its checks on the CPU, and the
    // independent node still accepts every block.
    remote.set_stall(false);
    verifier.stop();
    assert!(wait_for(|| !remote.attached(), 30), "the node kept a closed verifier session");
    let (h, fell) = (a.height(), remote.fell_back());
    assert!(
        wait_for(|| a.height() >= h + 2, 300),
        "with the CPU fallback the node did not go on without a verifier (height {} from {h})",
        a.height()
    );
    assert!(remote.fell_back() > fell, "the checks did not go to the CPU fallback");
    let tip = a.tip_id();
    assert!(wait_for(|| b.has_block(&tip), 300), "the independent node refused blocks checked on the CPU fallback");

    miner.stop();
    drop(work);
    drop(listen);
    drop(a);
    drop(b);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}
