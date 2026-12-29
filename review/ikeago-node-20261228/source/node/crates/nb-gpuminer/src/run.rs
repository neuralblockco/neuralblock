//! The command line of `nb-miner-gpu` (see `main.rs`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use nb_gpuminer::{Config, Device, EMULATED, SUPPORTED, devices, prepare, spawn_workers};
use nb_pow::cuda::{DeviceInfo, Kernel};
use nb_pow::neuralhash::{Dataset, Profile};
use nb_work::ANY_LANE;

const USAGE: &str = "usage: nb-miner-gpu --node HOST:PORT (--data DIR [--context T] | --regtest) [--devices 0,1,...]
                    [--kernel tc|dp4a] [--workers N] [--batch N] [--reserve-mib N] [--audit-every N] [--lane L] [--user ADDRESS.WORKER] [--once] [--plain]
       nb-miner-gpu --selftest [--devices 0,1,...]

  --user         ADDRESS.WORKER for a pool: the payout address and a worker name (default: the miner's name)
  --devices      the CUDA devices to use (default: all)
  --kernel       the kernel path to mine on (default: tensor cores on sm_75 and later, dp4a on sm_61); winning
                 nonces are re-checked on the other path (with the C reference on sm_61)
  --workers      workers per device, each with its own buffers and stream (default 1)
  --batch        the largest number of attempts per launch (default 8; less when the memory is short)
  --reserve-mib  device memory left free (default 512)
  --audit-every  one attempt in N is recomputed with the C reference in the background (default 64)
  --once         exit when the node closes the session (default: connect again, with a backoff up to 30 s)

Every miner can also verify: when its pool picks it, it replays other miners' shares on its first device part of the
time (the pool chooses its verifiers and their split, 50% by default; verified attempts are paid as shares).";

/// Set by the handler of SIGINT and SIGTERM.
static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
fn catch_stop_signals() {
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    extern "C" fn on_stop(_signal: i32) {
        STOP.store(true, Ordering::SeqCst);
    }
    unsafe extern "C" {
        fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
    }
    // SAFETY: `signal` is the C library call of that name; `on_stop` has the type of a signal handler and does one
    // atomic store, which a handler may do.
    unsafe {
        signal(SIGINT, on_stop);
        signal(SIGTERM, on_stop);
    }
}

#[cfg(not(unix))]
fn catch_stop_signals() {}

fn usage() -> i32 {
    eprintln!("{USAGE}");
    2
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

struct Args {
    node: Option<String>,
    data: Option<String>,
    regtest: bool,
    selftest: bool,
    /// `--once`: exit when the node closes the session instead of connecting again.
    once: bool,
    context: usize,
    lane: u8,
    /// `--user ADDRESS.WORKER`: the hello name, which a pool reads as the payout address and the worker.
    user: Option<String>,
    wanted: Option<Vec<usize>>,
    cfg: Config,
}

fn parse(args: &[String]) -> Result<Args, ()> {
    let mut a = Args {
        node: None,
        data: None,
        regtest: false,
        selftest: false,
        once: false,
        context: 1024,
        lane: ANY_LANE,
        user: None,
        wanted: None,
        cfg: Config::default(),
    };
    let positive = |v: &String| v.parse::<u64>().ok().filter(|&n| n > 0).ok_or(());
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--regtest" => a.regtest = true,
            "--selftest" => a.selftest = true,
            "--once" => a.once = true,
            // Accepted for the same command line as nb-miner-cpu: this miner always writes plain log lines.
            "--plain" => {}
            _ => {
                let v = args.get(i + 1).ok_or(())?;
                match flag {
                    "--node" => a.node = Some(v.clone()),
                    "--data" => a.data = Some(v.clone()),
                    "--context" => a.context = positive(v)? as usize,
                    "--user" if !v.is_empty() && v.len() <= 200 => a.user = Some(v.clone()),
                    "--lane" => a.lane = v.parse::<u8>().ok().filter(|&n| n != ANY_LANE).ok_or(())?,
                    "--workers" => a.cfg.workers = positive(v)?.min(64) as usize,
                    "--batch" => a.cfg.max_batch = positive(v)?.min(1024) as usize,
                    "--reserve-mib" => a.cfg.reserve = (v.parse::<u64>().map_err(|_| ())?.min(1 << 20) << 20) as usize,
                    "--audit-every" => a.cfg.audit_every = positive(v)?,
                    "--kernel" => a.cfg.kernel = Some(Kernel::parse(v).ok_or(())?),
                    "--devices" => {
                        a.wanted = Some(
                            v.split(',')
                                .map(|d| d.trim().parse::<usize>())
                                .collect::<Result<_, _>>()
                                .map_err(|_| ())?,
                        )
                    }
                    _ => return Err(()),
                }
                i += 1;
            }
        }
        i += 1;
    }
    Ok(a)
}

/// Self-tests the selected devices in parallel: the usable ones, in device order, and the number refused.
fn prepare_all(selected: &[DeviceInfo], cfg: &Config, self_test: bool) -> (Vec<Arc<Device>>, usize) {
    let results: Vec<Result<(Device, String), String>> = std::thread::scope(|s| {
        let handles: Vec<_> = selected.iter().map(|d| s.spawn(move || prepare(d, cfg, self_test))).collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("the self-test panicked".into()))).collect()
    });
    let (mut usable, mut refused) = (Vec::new(), 0);
    for r in results {
        match r {
            Ok((device, line)) => {
                println!("{line}");
                usable.push(Arc::new(device));
            }
            Err(e) => {
                eprintln!("refused: {e}");
                refused += 1;
            }
        }
    }
    (usable, refused)
}

pub fn run(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return 0;
    }
    let Ok(a) = parse(args) else { return usage() };
    let all = devices();
    if all.is_empty() {
        eprintln!("no CUDA device found (supported: {SUPPORTED})");
        return 1;
    }
    if let Some(w) = &a.wanted
        && let Some(missing) = w.iter().find(|&&i| i >= all.len())
    {
        eprintln!("there is no GPU {missing} ({} found)", all.len());
        return 2;
    }
    let selected: Vec<DeviceInfo> =
        all.into_iter().filter(|d| a.wanted.as_ref().is_none_or(|w| w.contains(&d.index))).collect();
    if EMULATED {
        println!("nb-miner-gpu: host emulation of the device path (a test build: slow)");
    }
    let (usable, refused) = prepare_all(&selected, &a.cfg, a.selftest);
    if a.selftest {
        return if refused == 0 { 0 } else { 1 };
    }
    if usable.is_empty() {
        eprintln!("no usable GPU");
        return 1;
    }
    let Some(node) = a.node.clone() else { return usage() };
    let files = match (a.regtest, &a.data) {
        (true, _) => {
            let profile = Profile::parse(nb_chain::demo::PROFILE_R).expect("profile R");
            vec![Arc::new(Dataset::test(&profile, 16))]
        }
        (false, Some(dir)) => match load_dir(dir, a.context) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("cannot load the lane files: {e}");
                return 1;
            }
        },
        (false, None) => return usage(),
    };
    catch_stop_signals();
    let devs = usable.clone();
    // The verifier's replay backend: the device's own self-tested kernels, with running sums per round, as a node's.
    // Always offered (a pool picks its verifiers); a node never sends calls. A device that cannot hold a second
    // evaluator mines only.
    let verify: Option<Arc<dyn nb_pow::neuralhash::eval::Evaluator>> =
        // The verifier leaves the miner's own reserve free (`--reserve-mib`), not a fixed 512 MB: its resident rounds
        // (a model, a bound sum and a running sum each) otherwise took the device's last memory from other users.
        match selected.first().map(|info| nb_pow::cuda::GpuEvaluator::new(info, None, 8, a.cfg.reserve, 64, a.selftest)) {
            Some(Ok(ev)) => Some(Arc::new(ev)),
            Some(Err(e)) => {
                eprintln!("nb-miner-gpu: verification unavailable, mining only: {e}");
                None
            }
            None => None,
        };
    let connect = || {
        nb_cpuminer::start_verifying(
            node.as_str(),
            a.user.as_deref().unwrap_or(concat!("nb-miner-gpu ", env!("CARGO_PKG_VERSION"))),
            a.lane,
            nb_cpuminer::datasets(files.clone()),
            verify.clone(),
            |session| devs.iter().flat_map(|d| spawn_workers(session, d)).collect(),
        )
    };
    let mut miner = match connect() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot connect to {node}: {e}");
            return 1;
        }
    };
    println!("nb-miner-gpu: {} device(s), {} worker(s) each, node {node}", usable.len(), a.cfg.workers);
    let started = Instant::now();
    let mut last = (started, usable.iter().map(|d| d.attempts.load(Ordering::Relaxed)).collect::<Vec<_>>());
    let code = 'run: loop {
        let tick = Instant::now();
        while tick.elapsed() < Duration::from_secs(10) && !STOP.load(Ordering::SeqCst) && !miner.stopped() {
            std::thread::sleep(Duration::from_millis(100));
        }
        if STOP.load(Ordering::SeqCst) {
            println!("nb-miner-gpu: stopping");
            break 0;
        }
        if miner.stopped() {
            eprintln!("{}", miner.stats().disconnect_message());
            if a.once {
                break 1;
            }
            // The node closed the session (a restart, a refused frame, a network hiccup): connect again with a backoff,
            // never exit (`--once` exits instead). The devices keep their models; the workers of the old session end.
            miner.stop();
            match nb_cpuminer::reconnect("nb-miner-gpu", &connect, || STOP.load(Ordering::SeqCst)) {
                Some(m) => miner = m,
                None => {
                    println!("nb-miner-gpu: stopping");
                    return 0;
                }
            }
            continue 'run;
        }
        let now = Instant::now();
        let dt = now.duration_since(last.0).as_secs_f64().max(1e-9);
        let mut parts = Vec::new();
        for (d, prev) in usable.iter().zip(last.1.iter_mut()) {
            let n = d.attempts.load(Ordering::Relaxed);
            let au = d.audits();
            parts.push(format!(
                "GPU {}{} {:.2}/s batch {} (re-checks {}/{}, audits {} ok {} failed {} skipped)",
                d.info.index,
                if d.in_service() { "" } else { " OUT" },
                (n - *prev) as f64 / dt,
                d.batch(),
                d.rechecks_ok.load(Ordering::Relaxed),
                d.rechecks.load(Ordering::Relaxed),
                au.passed.load(Ordering::Relaxed),
                au.failed.load(Ordering::Relaxed),
                au.skipped.load(Ordering::Relaxed),
            ));
            *prev = n;
        }
        last.0 = now;
        let s = miner.stats();
        println!(
            "{:>6}s  {}  shares {}  blocks {} (accepted {}, rejected {})",
            started.elapsed().as_secs(),
            parts.join("  "),
            s.shares.load(Ordering::Relaxed),
            s.blocks.load(Ordering::Relaxed),
            s.accepted.load(Ordering::Relaxed),
            s.rejected.load(Ordering::Relaxed),
        );
        if usable.iter().all(|d| !d.in_service()) {
            eprintln!("every device is out of service");
            break 1;
        }
    };
    // Workers finish their batch and free their workspaces; the models and auditors go with the devices.
    miner.stop();
    drop(devs);
    drop(usable);
    code
}
