// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Command line of the NeuralBlock node binary: `--run` starts the node, `--genesis` prints the network parameters,
//! and the `--*-selftest` options run built-in checks. Exit code 0 is success, 1 a runtime failure, 2 a usage error.
//!
//! The daemon is the `nb_node` library; NeuralHash is the pinned C reference in `pow/ref` linked by `nb-pow`.

use nb_block::{Header, Target};
use nb_chain::demo;
use nb_chain::state::ChainState;
use nb_difficulty::{HALF_LIFE, Params, TARGET_SPACING};
use nb_node::{Network, params};
use nb_work::{Mempool, Work};

fn main() {
    // The allocator policy before any thread allocates (nb_node::mem).
    nb_node::mem::limit_arenas();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        Some("--version") | Some("version") => {
            println!("nb-node {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("--check-hardware") => check_hardware(),
        Some("--selftest") | Some("selftest") => selftest(),
        Some("--neuralhash-selftest") => neuralhash_selftest(),
        Some("--chain-selftest") => chain_selftest(),
        Some("--work-selftest") => work_selftest(),
        Some("--gpu-selftest") => gpu_selftest(&args[2..]),
        Some("--run") => nb_node::daemon::run(&args[1..]),
        Some("--genesis") => print_genesis(&args[1..]),
        Some("--help") | Some("-h") | None => {
            print_help();
            0
        }
        Some(other) => {
            eprintln!("nb-node: unknown option {other}");
            print_help();
            2
        }
    };
    std::process::exit(code);
}

fn print_help() {
    println!(
        "nb-node: the NeuralBlock full node (mainnet; --testnet or --regtest for a test network)\n\n\
usage:\n\
  nb-node --version              print the version\n\
  nb-node --check-hardware       print the CPU and the proof-check path\n\
  nb-node --selftest             header, target and difficulty checks\n\
  nb-node --neuralhash-selftest  replay the pinned NeuralHash vectors through the linked reference\n\
  nb-node --chain-selftest       mine a regtest chain with shares and reorganise it\n\
  nb-node --work-selftest        build a job, mine it, submit it, connect the block\n\
  nb-node --gpu-selftest [N]     (cuda build) self-test CUDA device N against the C reference, then exit\n\
  nb-node --genesis [--testnet|--regtest]  print the genesis and the network parameters\n\
  nb-node --run [--testnet|--regtest] [options]  run the node"
    );
}

/// The proof check is the portable C reference compiled into the binary (GPU verification comes with the CUDA kernels).
fn check_hardware() -> i32 {
    println!("cpu: {} {}", std::env::consts::OS, std::env::consts::ARCH);
    println!("proof check: the pinned C reference (pow/ref/neuralhash.c), linked in");
    println!("NODE READY");
    0
}

fn ok(name: &str, pass: bool, fail: &mut i32) {
    println!("{} {name}", if pass { "ok  " } else { "FAIL" });
    if !pass {
        *fail += 1;
    }
}

fn verdict(name: &str, fail: i32) -> i32 {
    println!("{name}: {}", if fail == 0 { "PASS" } else { "FAIL" });
    fail.min(1)
}

fn selftest() -> i32 {
    let mut fail = 0;
    let h =
        Header { version: 1, bits: 0xBB80_0000, time: 1_800_000_000, nonce: 0xDEAD_BEEF, lane: 3, ..Header::default() };
    ok("header round-trip", Header::decode(&h.encode()) == Some(h), &mut fail);
    match Target::from_bits(0xBB80_0000) {
        Ok(t) => ok("compact target round-trip", t.to_bits() == Ok(0xBB80_0000), &mut fail),
        Err(_) => ok("compact target round-trip", false, &mut fail),
    }
    let p = Params {
        spacing: TARGET_SPACING,
        half_life: HALF_LIFE,
        pow_limit_bits: 0xC280_0000,
        anchor_bits: 0xBB80_0000,
        anchor_time: 1_800_000_000,
    };
    let steady = (1u64..40).all(|h| p.next_bits(h - 1, 1_800_000_000 + 600 * (h - 1)).ok() == Some(0xBB80_0000));
    ok("asert steady blocks keep the target", steady, &mut fail);
    verdict("selftest", fail)
}

/// On-demand GPU self-test (the self-test is no longer run on every `--run` start, 2026-12-27 user decision): runs
/// every kernel path of CUDA device N (default 0) against the C reference, prints the per-path times, then exits.
#[cfg(feature = "cuda")]
fn gpu_selftest(args: &[String]) -> i32 {
    let index: usize = args.iter().find_map(|a| a.parse().ok()).unwrap_or(0);
    eprintln!("GPU {index}: testing every kernel path against the C reference (a minute or two)...");
    let Some(dev) = nb_pow::cuda::devices().into_iter().find(|d| d.index == index) else {
        eprintln!("there is no GPU {index}");
        return 1;
    };
    match nb_pow::cuda::selftest_device(&dev) {
        Ok(times) => {
            for (k, s) in times {
                println!("ok   {} path: {s:.1} s", k.name());
            }
            verdict(&format!("gpu selftest (GPU {index})"), 0)
        }
        Err(e) => {
            println!("FAIL {e}");
            verdict(&format!("gpu selftest (GPU {index})"), 1)
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn gpu_selftest(_args: &[String]) -> i32 {
    eprintln!("nb-node: --gpu-selftest needs a node built with the cuda feature");
    2
}

fn neuralhash_selftest() -> i32 {
    use nb_pow::neuralhash::vectors::{Variant, generate, pinned};
    let mut fail = 0;
    ok("vectors/neuralhash/R.txt bit-exact", generate(Variant::R) == pinned(Variant::R), &mut fail);
    ok("vectors/neuralhash/R_s1.txt bit-exact", generate(Variant::S1) == pinned(Variant::S1), &mut fail);
    ok("vectors/neuralhash/R_s2.txt bit-exact", generate(Variant::S2) == pinned(Variant::S2), &mut fail);
    verdict("neuralhash selftest", fail)
}

/// Mines a regtest chain whose blocks list the shares of their parents' rounds, then a branch from height 2 that
/// overtakes it, and checks that the reorganised state equals that of a node that only saw the branch.
fn chain_selftest() -> i32 {
    let mut fail = 0;
    let params = demo::regtest_params_no_growth(1_790_000_000);
    let new_state = || demo::regtest_state(params.clone());
    let mine = |s: &mut ChainState, n: usize, spacing: u64| {
        let mut pending = Vec::new();
        let mut blocks = Vec::new();
        for _ in 0..n {
            let shares = s.valid_shares(pending.clone());
            let (b, extra) = demo::mine(s, 0, vec![], shares, spacing, 2);
            s.connect_block(&b).expect("connect");
            pending = extra;
            blocks.push(b);
        }
        blocks
    };
    let mut main = new_state();
    let first = mine(&mut main, 5, 600);
    // Two-block delay: blocks 2-5 list shares; M(B) = M_next(P), so M(5) has 3 steps and M_next(5) 4.
    let (steps, next_steps) = (main.tip_state().steps, main.tip_state().next_steps);
    ok("five blocks with shares connect", main.height() == 5 && steps == 3 && next_steps == 4, &mut fail);
    let mut fork = new_state();
    for b in &first[..2] {
        fork.connect_block(b).expect("common blocks");
    }
    let branch = mine(&mut fork, 4, 590);
    let reorged = main.reorg(2, &branch).is_ok();
    ok("a heavier branch from height 2 reorganises", reorged && main.tip_id() == fork.tip_id(), &mut fail);
    ok(
        "the model after the reorganisation is the branch's",
        main.tip_state().model_root == fork.tip_state().model_root,
        &mut fail,
    );
    verdict("chain selftest", fail)
}

/// Builds a job on a regtest chain, mines it with the job's own header, submits it and connects the block.
fn work_selftest() -> i32 {
    let mut fail = 0;
    let mut state = demo::regtest_state(demo::regtest_params_no_growth(1_790_000_000));
    let mut work = Work::new();
    let now = state.tip_time() + 600;
    let id = match work.make_job(&state, &Mempool::with_limit(1_000), [7; 32], 0, now) {
        Ok(id) => id,
        Err(e) => {
            println!("FAIL make_job: {e}");
            return 1;
        }
    };
    let job = work.job(id).expect("job").job.clone();
    let st = state.tip_state();
    let ex = vec![1u8; job.extranonce_size as usize];
    let mut nonce = 0;
    while !Target(job.target).admits(&state.params.ticket(
        &st,
        job.height,
        0,
        &job.header(&ex, job.time_start, nonce).attempt_key(),
    )) {
        nonce += 1;
    }
    let block = work.submit(id, &ex, job.time_start, nonce).expect("rebuild");
    ok("the miner's header is the block's", block.header == job.header(&ex, job.time_start, nonce), &mut fail);
    ok("the block passes the header rules", state.check_header(&block.header, now).is_ok(), &mut fail);
    ok("the block connects", state.connect_block(&block).is_ok(), &mut fail);
    verdict("work selftest", fail)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn print_genesis(args: &[String]) -> i32 {
    let network = Network::of_args(args);
    let genesis = network.genesis();
    let (p2p, work, rpc) = network.ports();
    println!("network       : {}", network.name());
    println!("genesis id    : {}", hex(&genesis.id()));
    println!("genesis time  : {}", genesis.header.time);
    println!("anchor bits   : 0x{:08x}", genesis.header.bits);
    println!("magic         : {}", hex(&network.magic()));
    println!("ports         : p2p {p2p}, work {work}, rpc {rpc}");
    println!("address prefix: {}", network.address_prefix());
    println!("launch message: {}", params::LAUNCH_MESSAGE);
    let (tlock, ttype) = params::treasury_of(network);
    println!("treasury lock : {} (lock type {ttype})", hex(&tlock));
    match network.params() {
        Ok(p) => {
            println!(
                "initial model : profile {} ({} tensors)",
                hex(&p.chain.profile_base.hash()),
                p.chain.profile_base.tensors().len()
            );
        }
        Err(e) => println!("chain params  : {e}"),
    }
    0
}
