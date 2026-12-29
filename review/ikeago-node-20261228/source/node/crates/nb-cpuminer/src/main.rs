// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! `nb-miner-cpu --node HOST:PORT (--data DIR [--context T] | --regtest) [--threads N] [--lane L] [--plain]
//!  [--engine auto|reference|scalar|avx2|avx512|avx512vnni|neon] [--engine-threads N]`
//!
//! Command line of the CPU miner of the work service. Shows the dashboard in a terminal; with `--plain`, or when the
//! output is not a terminal, prints a status line every 5 s. The lane files (`--data`, records of `--context` tokens)
//! must include the file of the lane mined, named in each job by its hash; `--regtest` uses the built-in test dataset.
//! Attempts use the fast CPU engine (`nb_pow::cpu`: SIMD and every core per attempt, self-tested against the C
//! reference at start, winning nonces re-checked on its second path) unless `--engine reference`; with the engine the
//! default is one worker (`--threads`), whose attempts use `--engine-threads` threads (default: every core). The CUDA
//! miner is the fast path.
//!
//! When the node closes the session the miner connects again (1 s, doubling up to 30 s); with `--once` it exits
//! instead. Exit code: 0 after `q`, 1 when the node cannot be reached at start (or closes the session with `--once`),
//! 2 on a usage error.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use nb_cpuminer::dashboard::{self, Hardware, Info, Outcome};
use nb_pow::neuralhash::{Dataset, Profile};
use nb_work::ANY_LANE;

fn usage() -> i32 {
    eprintln!(
        "usage: nb-miner-cpu --node HOST:PORT (--data DIR [--context T] | --regtest) [--user ADDRESS.WORKER] [--threads N] [--lane L] [--plain] [--once]\n\
         \x20                   [--engine auto|reference|scalar|avx2|avx512|avx512vnni|neon] [--engine-threads N]\n\
         \x20                   (GPU miners also verify shares for their pool; CPU miners only mine)"
    );
    2
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(run(&args));
}

/// The lane files of `dir`: every file whose size is a whole number of records of `context` tokens.
fn load_dir(dir: &str, context: usize) -> Result<Vec<Arc<Dataset>>, String> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if !path.is_file() {
            continue;
        }
        // memory-mapped (a split cache beside the file on first use): the lane file is not read into memory
        if let Ok(ds) = Dataset::open_lane(&path, context, nb_pow::neuralhash::ANY_VOCAB, None) {
            out.push(Arc::new(ds));
        }
    }
    if out.is_empty() {
        return Err(format!("no lane file in {dir}"));
    }
    Ok(out)
}

fn run(args: &[String]) -> i32 {
    let (mut node, mut data, mut regtest, mut plain, mut once) = (None, None, false, false, false);
    let (mut context, mut lane) = (1024usize, ANY_LANE);
    let mut threads: Option<usize> = None;
    // `--user ADDRESS.WORKER`: the name in the hello, which a pool reads as the payout address and the worker.
    let mut user: Option<String> = None;
    let (mut engine_name, mut engine_threads) = ("auto".to_string(), 0usize);
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1);
        match (args[i].as_str(), value) {
            ("--node", Some(v)) => node = Some(v.clone()),
            ("--user", Some(v)) if !v.is_empty() && v.len() <= 200 => user = Some(v.clone()),
            ("--data", Some(v)) => data = Some(v.clone()),
            ("--context", Some(v)) => match v.parse::<usize>() {
                Ok(n) if n > 0 => context = n,
                _ => return usage(),
            },
            ("--lane", Some(v)) => match v.parse::<u8>() {
                Ok(n) if n != ANY_LANE => lane = n,
                _ => return usage(),
            },
            ("--threads", Some(v)) => match v.parse::<usize>() {
                Ok(n) if n > 0 => threads = Some(n),
                _ => return usage(),
            },
            ("--engine", Some(v)) => engine_name = v.clone(),
            ("--engine-threads", Some(v)) => match v.parse::<usize>() {
                Ok(n) => engine_threads = n,
                _ => return usage(),
            },
            ("--regtest", _) => {
                regtest = true;
                i += 1;
                continue;
            }
            ("--plain", _) => {
                plain = true;
                i += 1;
                continue;
            }
            ("--once", _) => {
                once = true;
                i += 1;
                continue;
            }
            _ => return usage(),
        }
        i += 2;
    }
    let Some(node) = node else { return usage() };
    let files = match (regtest, data) {
        (true, _) => {
            let profile = Profile::parse(nb_chain::demo::PROFILE_R).expect("profile R");
            vec![Arc::new(Dataset::test(&profile, 16))]
        }
        (false, Some(dir)) => match load_dir(&dir, context) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("cannot load the lane files: {e}");
                return 1;
            }
        },
        (false, None) => return usage(),
    };
    // The engine: self-tested on its path against the reference before the first attempt.
    let engine = match engine_name.as_str() {
        "reference" => None,
        name => {
            let path = match name {
                "auto" => None,
                p => match nb_pow::cpu::Path::parse(p) {
                    Some(p) => Some(p),
                    None => return usage(),
                },
            };
            nb_pow::cpu::set_threads(engine_threads);
            match nb_pow::cpu::Engine::new(path) {
                Ok(e) => Some(e),
                Err(e) => {
                    eprintln!("the CPU engine is refused: {e}");
                    return 1;
                }
            }
        }
    };
    let threads = threads.unwrap_or_else(|| {
        if engine.is_some() { 1 } else { std::thread::available_parallelism().map_or(1, |n| n.get()) }
    });
    let how = match engine {
        Some(e) => {
            format!("{threads} worker(s), CPU engine {} with {} threads", e.path().name(), nb_pow::cpu::threads())
        }
        None => format!("{threads} threads, C reference"),
    };
    // CPU miners only mine: a CPU replay takes minutes, and a pool's checks need a GPU's two kernel paths.
    let verifier: Option<Arc<dyn nb_pow::neuralhash::eval::Evaluator>> = None;
    let connect = || {
        nb_cpuminer::start_engine_verifying(
            node.as_str(),
            nb_cpuminer::datasets(files.clone()),
            threads,
            lane,
            user.as_deref().unwrap_or(concat!("nb-miner-cpu ", env!("CARGO_PKG_VERSION"))),
            engine,
            verifier.clone(),
        )
    };
    let mut miner = match connect() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot connect to {node}: {e}");
            return 1;
        }
    };
    if !plain && dashboard::available() {
        let info = Info { title: "NeuralBlock CPU miner".into(), device: how.clone(), node: node.clone() };
        loop {
            let outcome = dashboard::run(&miner.session(), &info, &|| Hardware::Cpu { threads });
            if outcome != Outcome::Disconnected {
                miner.stop();
                return if outcome == Outcome::Quit { 0 } else { 1 };
            }
            eprintln!("{}", miner.stats().disconnect_message());
            miner.stop();
            if once {
                return 1;
            }
            match nb_cpuminer::reconnect("nb-miner-cpu", &connect, || false) {
                Some(m) => miner = m,
                None => return 1,
            }
        }
    }
    println!("nb-miner-cpu: {how}, node {node}");
    let started = Instant::now();
    loop {
        let (mut last, mut last_attempts) = (Instant::now(), 0u64);
        while !miner.stopped() {
            std::thread::sleep(Duration::from_secs(5));
            let stats = miner.stats();
            let attempts = stats.attempts.load(Ordering::Relaxed);
            let now = Instant::now();
            let rate = (attempts - last_attempts) as f64 / now.duration_since(last).as_secs_f64();
            println!(
                "{:>5}s  {:>8.2} attempts/s  shares {}  blocks {} (accepted {}, rejected {})",
                started.elapsed().as_secs(),
                rate,
                stats.shares.load(Ordering::Relaxed),
                stats.blocks.load(Ordering::Relaxed),
                stats.accepted.load(Ordering::Relaxed),
                stats.rejected.load(Ordering::Relaxed),
            );
            (last, last_attempts) = (now, attempts);
        }
        eprintln!("{}", miner.stats().disconnect_message());
        miner.stop();
        if once {
            return 1;
        }
        match nb_cpuminer::reconnect("nb-miner-cpu", &connect, || false) {
            Some(m) => miner = m,
            None => return 1,
        }
    }
}
