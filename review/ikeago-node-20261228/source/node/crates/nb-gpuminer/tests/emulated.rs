//! The GPU miner on the host emulation of the device path (`--features cuda-emu`; with `cuda`, on device 0): against a
//! regtest node with `verify_pow` on, every block it submits must be accepted, every winning nonce confirmed on the
//! second kernel path, and every reference audit must match.
#![cfg(any(feature = "cuda", feature = "cuda-emu"))]

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use nb_chain::demo;
use nb_gpuminer::{Config, Device, devices, prepare, spawn_workers};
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

#[test]
fn blocks_from_the_device_are_accepted_rechecked_and_audited() {
    let dir = std::env::temp_dir().join(format!("nb-gpuminer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // Block target 2^253 (1 attempt in 8), share ratio 64 (every attempt is a share), as the CPU miner's test.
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
    let node = Node::open(NodeConfig { network, data_dir: dir.clone(), verify_pow: true }).expect("node");
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");

    // Device 0 without the start-up self-test (its own test below); batches of 4, every attempt offered for audit.
    let info = devices().into_iter().next().expect("a device");
    let cfg = Config { workers: 1, max_batch: 4, reserve: 0, audit_every: 1, kernel: None };
    let device = Arc::new(Device::new(info, cfg).expect("device"));
    assert!(device.second.is_some(), "the test needs a device with two kernel paths");
    let profile = Profile::parse(demo::PROFILE_R).unwrap();
    let files = nb_cpuminer::datasets(vec![Arc::new(Dataset::test(&profile, 16))]);
    let d = device.clone();
    let miner =
        nb_cpuminer::start_with(work.addr, "test-gpu-miner", ANY_LANE, files, |s| spawn_workers(s, &d)).expect("miner");
    let stats = miner.stats().clone();
    assert!(wait_for(|| stats.accepted.load(Ordering::Relaxed) >= 3, 900), "height {}", node.height());
    assert!(wait_for(|| device.audits().passed.load(Ordering::Relaxed) >= 1, 300), "no audit finished");
    miner.stop();

    assert_eq!(stats.rejected.load(Ordering::Relaxed), 0, "no solution was refused");
    assert!(device.in_service(), "the device stayed in service");
    let (checked, ok) = (device.rechecks.load(Ordering::Relaxed), device.rechecks_ok.load(Ordering::Relaxed));
    assert!(checked >= 3 && ok == checked, "{ok} of {checked} winning nonces confirmed on the second path");
    assert_eq!(device.audits().failed.load(Ordering::Relaxed), 0, "every reference audit matched");
    assert!(device.batch() >= 1 && device.batch() <= 4);
    drop(work);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// The start-up self-test of every kernel path of device 0 (minutes in the emulation).
#[test]
#[ignore = "slow in the emulation: run with --include-ignored"]
fn device_zero_passes_its_selftest() {
    let info = devices().into_iter().next().expect("a device");
    let (device, line) = prepare(&info, &Config::default(), true).unwrap_or_else(|e| panic!("{e}"));
    assert!(line.contains("self-test passed"), "{line}");
    assert!(device.in_service());
}
