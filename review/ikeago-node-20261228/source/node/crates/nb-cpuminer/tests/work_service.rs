// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! The CPU miner against a regtest node with `verify_pow` enabled: the model on the model channel and jobs in, shares
//! and solutions out, and blocks whose share lists contain the shares the miner sent.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use nb_chain::demo;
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

// Round trip over the real work service with real NeuralHash tickets: every solution is accepted, and the winning
// attempt of each block is listed by the next block.
#[test]
fn the_miner_finds_blocks_and_the_next_block_lists_its_shares() {
    let dir = std::env::temp_dir().join(format!("nb-cpuminer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // Block target 2^253 (1 attempt in 8), share ratio 64 (every attempt is a share; cap 80, so a round almost never
    // has more shares than one block lists).
    let mut network = nb_node::regtest();
    network.chain = demo::regtest_params_no_growth(network.chain.genesis_time);
    network.chain.anchor_bits = 0xE680_0000;
    network.chain.pow_limit_bits = 0xE680_0000;
    network.genesis.header.bits = 0xE680_0000;
    network.chain.share_ratio = [64, 64];
    network.magic = [0xAB, 0xCD, 0xEF, 0x06];
    network.p2p_port = 0;
    network.work_port = 0;
    network.rpc_port = 0;
    let node =
        Node::open(NodeConfig { network, data_dir: dir.clone(), verify_pow: true, ledger: false }).expect("node");
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");

    let profile = Profile::parse(demo::PROFILE_R).unwrap();
    let files = nb_cpuminer::datasets(vec![Arc::new(Dataset::test(&profile, 16))]);
    let miner = nb_cpuminer::start(work.addr, files, 2, ANY_LANE, "test-miner").expect("miner");
    assert!(wait_for(|| node.height() >= 6, 300), "the chain stopped at height {}", node.height());
    // A new tip's job goes out at once with no share list; the job listing the round's shares follows when its
    // template is ready, a second or two later (it is built off the node lock). A block found in between lists no
    // shares. Keep mining until some block below the tip lists its parent's winner: the listing is exercised, and the
    // tip's model has been stepped with that list (a block's model is its parent's, stepped with the parent's list).
    let lists_a_winner = || {
        (2..node.height()).any(|h| {
            let (p, b) = (node.block_at(h - 1).unwrap(), node.block_at(h).unwrap());
            b.shares.contains(&nb_chain::ShareRecord::of_header(&p.header))
        })
    };
    assert!(
        wait_for(lists_a_winner, 300),
        "no block below the tip listed its parent's winner by height {}",
        node.height()
    );
    let stats = miner.stats().clone();
    assert!(wait_for(|| stats.accepted.load(Ordering::Relaxed) >= 5, 60));
    assert_eq!(stats.rejected.load(Ordering::Relaxed), 0, "no solution was refused");
    miner.stop();

    let height = node.height();
    let blocks: Vec<_> = (1..=height).map(|h| node.block_at(h).unwrap()).collect();
    assert!(blocks[0].shares.is_empty());
    let mut listed = 0;
    for (i, pair) in blocks.windows(2).enumerate() {
        // The winner of a round is a share of that round and is reported before the solution, so a block that lists
        // its round's shares lists the winner (the cap of 80 leaves room for it). A block mined from the tip's first
        // job (sent before the share list is ready) lists none; its timestamp is the job's, so it says nothing about
        // how quickly the block came.
        let h = i + 1; // blocks[0] is height 1
        if !pair[1].shares.is_empty() {
            assert!(
                pair[1].shares.contains(&nb_chain::ShareRecord::of_header(&pair[0].header)),
                "block {} lists {} shares but not the winner of block {h} (chain height {height})",
                h + 1,
                pair[1].shares.len()
            );
        }
        listed += pair[1].shares.len();
    }
    assert!(listed >= 1, "no shares listed in {} blocks", blocks.len());
    assert!(stats.shares.load(Ordering::Relaxed) as usize >= listed, "every listed share was sent");
    assert_ne!(
        node.model_root(),
        Node::open(NodeConfig {
            network: node.network().clone(),
            data_dir: dir.join("fresh"),
            verify_pow: false,
            ledger: false
        })
        .unwrap()
        .model_root(),
        "the listed shares trained the model"
    );
    drop(work);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
