//! Full-node memory across blocks at S6, on the CPU (no CUDA): the per-block steps of a GPU trace, repeated, with the
//! resident memory after each round.
//!
//!   cargo run --release -p nb-node --example commit_memory -- [--pattern node|old] [--rounds N] [--shares K]
//!
//! Each round does what a full node does after a block: the commitment of the next template (`commitment_for`: the
//! gradient sum of K listed shares, a copy of the model, the step and the bound sum), a block check (the same work on
//! the block's own list), the miner frames (weights and `Σ*`, about 1.1 GB) and the coded update of the step. With
//! `--pattern old` the threads are as before the fix (a new thread per commitment and per coded update, the default
//! allocator policy, no trimming): its RSS grows round after round. With `--pattern node` (default) they are the
//! node's: `nb_node::mem` (two arenas, a fixed mmap threshold, long-lived worker threads, a trim after each phase).
//!
//! Pass rule: after three warm-up rounds, the last round's RSS is within `--slack` MB (default 300) of round 3; else the
//! exit code is 1 and the growth per round is printed. Linux only (it reads `/proc/self/statm`). The S6 genesis state
//! is built first on the CPU (its calibration takes minutes); each round runs 2·K attempts on the fast CPU engine.

use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::Instant;

use nb_chain::DataTree;
use nb_chain::ShareRecord;
use nb_node::mem;
use nb_node::params::{Network, TESTNET_ANCHOR_BITS, TESTNET_GENESIS_TIME};
use nb_pow::neuralhash::bind::BoundSum;
use nb_pow::neuralhash::eval::ReferenceEngine;
use nb_pow::neuralhash::{Dataset, GradSum, Profile};

fn arg(args: &[String], name: &str, default: &str) -> String {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| default.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pattern = arg(&args, "--pattern", "node");
    let rounds: usize = arg(&args, "--rounds", "10").parse().expect("--rounds N");
    let shares: u64 = arg(&args, "--shares", "2").parse().expect("--shares K");
    let slack: u64 = arg(&args, "--slack", "300").parse().expect("--slack MB");
    let node_pattern = match pattern.as_str() {
        "node" => true,
        "old" => false,
        _ => panic!("--pattern node|old"),
    };
    if node_pattern {
        mem::limit_arenas();
    }
    println!("commit_memory: pattern {pattern}, {rounds} rounds, {shares} shares per list; rss {:?} MB", mem::rss_mb());

    // S6 from the testnet genesis, with a synthetic lane file (the pinned one is not needed for memory).
    let profile = Arc::new(Profile::parse(include_str!("../../../../params/mainnet/profile_S6.txt")).expect("S6"));
    let ds = Arc::new(Dataset::test(&profile, 16));
    let mut params = Network::mainnet_params_with(DataTree::uniform(ds.clone(), 7));
    params.genesis_time = TESTNET_GENESIS_TIME;
    (params.anchor_bits, params.pow_limit_bits) = (TESTNET_ANCHOR_BITS, TESTNET_ANCHOR_BITS);
    params.evaluator = Some(Arc::new(ReferenceEngine));
    let genesis = Network::Testnet.genesis();
    let t0 = Instant::now();
    let st0 = Arc::new(params.genesis_state(&genesis.header));
    println!("genesis state in {:?}; rss {:?} MB", t0.elapsed(), mem::rss_mb());

    // One attempt's gradient sum: the step of the coded update and the bound sum of the frames.
    let a = st0.model.attempt_bound_fast(&ds, &[9; 32], 0, 0, &BoundSum::empty());
    let mut sum = GradSum::new(st0.model.profile());
    sum.add(&a);
    drop(a);
    let bsum = Arc::new(BoundSum::of_sum(st0.model.profile(), &sum));
    let sum = Arc::new(sum);

    let gid = genesis.id();
    let list = |round: usize| -> Vec<ShareRecord> {
        (0..shares)
            .map(|k| {
                let mut h = genesis.header;
                h.parent = gid;
                h.nonce = ((round as u64) << 32) | k;
                ShareRecord::of_header(&h)
            })
            .collect()
    };
    let params = Arc::new(params);
    let mut rss = Vec::new();
    for round in 1..=rounds {
        let t = Instant::now();
        // 1. The commitment of the next template, off the block thread.
        let (p, s0, l) = (params.clone(), st0.clone(), list(round));
        let commit = move || {
            let r = p.commitment_for(&s0, &s0, gid, 2, &l);
            assert!(r.is_ok(), "commitment");
        };
        if node_pattern {
            let (tx, rx) = channel();
            mem::on_worker(
                "commit",
                Box::new(move || {
                    commit();
                    let _ = tx.send(());
                }),
            );
            rx.recv().expect("the commitment ran");
        } else {
            std::thread::spawn(commit).join().expect("commitment thread");
        }
        // 2. A block check on the block thread: the same sum, model copy, step and bound sum for its list.
        let r = params.commitment_for(&st0, &st0, gid, 2, &list(round + 10_000));
        assert!(r.is_ok(), "check");
        if node_pattern {
            mem::trim();
        }
        // 3. The miner frames of the new weights, on the block thread.
        let mut frames = Vec::new();
        nb_work::frames::model_and_bind_frames_into(&st0.model, &bsum, &mut frames);
        let frame_bytes = frames.len();
        drop(frames);
        if node_pattern {
            mem::trim();
        }
        // 4. The coded update of the step, off the block thread.
        let (s0, sm) = (st0.clone(), sum.clone());
        let publish = move || {
            let mut stepped = (*s0.model).clone();
            stepped.step_capped(&sm, 0, 1, 64 << 20);
            let stream = nb_chain::ledger::lane_stream(&s0.model, &stepped, 0);
            let parts = nb_chain::ledger::pieces(&stream);
            assert!(!parts.is_empty());
        };
        if node_pattern {
            let (tx, rx) = channel();
            mem::on_worker(
                "publish",
                Box::new(move || {
                    publish();
                    let _ = tx.send(());
                }),
            );
            rx.recv().expect("the update ran");
        } else {
            std::thread::spawn(publish).join().expect("publish thread");
        }
        let now = mem::rss_mb().unwrap_or(0);
        rss.push(now);
        println!("round {round}: rss {now} MB ({:.0} s, frames {} MB)", t.elapsed().as_secs_f64(), frame_bytes >> 20);
    }
    if rss.len() < 4 {
        println!("too few rounds for the pass rule (at least 4)");
        return;
    }
    let (base, last) = (rss[2], *rss.last().expect("rounds"));
    let growth: Vec<i64> = rss.windows(2).map(|w| w[1] as i64 - w[0] as i64).collect();
    if last > base + slack {
        println!(
            "FAIL: rss grew {} MB from round 3 to round {} (limit {slack}); per round: {growth:?}",
            last - base,
            rss.len()
        );
        std::process::exit(1);
    }
    println!("PASS: rss round 3 {base} MB, round {} {last} MB (limit +{slack} MB)", rss.len());
}
