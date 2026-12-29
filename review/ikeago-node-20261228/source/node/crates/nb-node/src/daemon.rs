// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! `nb-node --run`: opens the block store, replays the chain, starts the peer
//! listener, the JSON-RPC server and the
//! work service, and dials the configured peers and seeds. A peer or a seed is `HOST:PORT`, where HOST
//! is an IP address or a name; a name is resolved at every dial, so a seed that moves to another address is found again.
//!
//! The work service and JSON-RPC bind to 127.0.0.1 only: they carry no
//! authentication. Only the peer listener address is configurable (`--listen`).

use std::io::Read;
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use nb_work::frames::{self, FrameOut, Hello, MSG_HELLO, MSG_SHARE, MSG_SUBMIT, ResultMsg, ShareMsg, Submit};

use crate::miners::MinerWriter;
use crate::node::{Node, NodeConfig, now};
use crate::params::{self, Network};
use crate::style::{ColorMode, Live, Log};

/// Said after a block of a local miner while no peer has completed the handshake.
const NO_PEER: &str = "WARNING: no peer completed the handshake, this block reached no other node. Blocks mined without a peer stay on this machine and are lost if the network never receives them";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `--miner-lock`: an address of the network (`neu1q...`, `tneu1q...`, `rneu1q...`) or the 64-hex lock data of an
/// ML-DSA-65 lock (`nb-wallet lock`).
fn parse_miner_lock(text: &str) -> Result<[u8; 32], String> {
    if let Some(lock) = parse_hex32(text) {
        return Ok(lock);
    }
    let prefix = text.rsplit_once('1').map(|(p, _)| p.to_ascii_lowercase()).unwrap_or_default();
    match nb_chain::address::decode_address(&prefix, text) {
        Ok(lock) => Ok(lock.lock_data),
        Err(e) => Err(format!("--miner-lock takes an address (neu1q...) or 64 hex characters: {e}")),
    }
}

fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

struct Options {
    network: Network,
    datadir: String,
    /// Directory of the lane files (default `<datadir>/lanes`).
    lanes: Option<String>,
    listen: String,
    p2p_port: u16,
    work_port: u16,
    rpc_port: u16,
    /// `--rpc-cookie`: cookie authentication of the JSON-RPC (`<datadir>/.cookie`, read by `nb-wallet --rpc-cookie`).
    rpc_cookie: bool,
    connects: Vec<String>,
    seeds: Vec<String>,
    no_seeds: bool,
    max_peers: usize,
    /// `--sync-sources N`: network groups that must offer the same sync point (node policy; the network's default
    /// otherwise). 1 only for test runs whose peers all share one address range, such as one machine's loopback.
    sync_sources: Option<usize>,
    miner_lock: Option<[u8; 32]>,
    /// `--pow-budget`; `None` follows the model's shape (`Node::peer_budget`).
    pow_budget: Option<NonZeroU32>,
    trust_loopback: bool,
    /// `--mine-while-behind`: give mining work even during the initial sync (`Node::behind`).
    mine_while_behind: bool,
    /// `--max-tip-age SECS`: a tip older than this keeps the node in its initial sync (Bitcoin Core's `-maxtipage`).
    max_tip_age: Option<u64>,
    /// `--ledger`: a ledger node (the node rules).
    ledger: bool,
    color: ColorMode,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    // the network decides the default data directory, wherever the flag stands
    let network = Network::of_args(args);
    let mut options = Options {
        network,
        datadir: network.default_datadir().into(),
        lanes: None,
        listen: "127.0.0.1".into(),
        p2p_port: network.ports().0,
        work_port: network.ports().1,
        rpc_port: network.ports().2,
        rpc_cookie: false,
        connects: Vec::new(),
        seeds: Vec::new(),
        no_seeds: false,
        max_peers: params::MAX_PEERS,
        sync_sources: None,
        miner_lock: None,
        pow_budget: None,
        trust_loopback: false,
        mine_while_behind: false,
        max_tip_age: None,
        ledger: false,
        color: ColorMode::Auto,
    };
    let mut i = 0;
    while i < args.len() {
        let value = |i: usize| args.get(i + 1).cloned().ok_or_else(|| format!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--datadir" => {
                options.datadir = value(i)?;
                i += 2;
            }
            "--lanes" => {
                options.lanes = Some(value(i)?);
                i += 2;
            }
            "--listen" => {
                options.listen = value(i)?;
                i += 2;
            }
            "--port" => {
                options.p2p_port = value(i)?.parse().map_err(|_| "bad port".to_string())?;
                i += 2;
            }
            "--work-port" => {
                options.work_port = value(i)?.parse().map_err(|_| "bad work port".to_string())?;
                i += 2;
            }
            "--rpc-port" => {
                options.rpc_port = value(i)?.parse().map_err(|_| "bad rpc port".to_string())?;
                i += 2;
            }
            "--connect" => {
                options.connects.push(value(i)?);
                i += 2;
            }
            "--seed" | "--addnode" => {
                options.seeds.push(value(i)?);
                i += 2;
            }
            "--rpc-cookie" => {
                options.rpc_cookie = true;
                i += 1;
            }
            "--no-seeds" => {
                options.no_seeds = true;
                i += 1;
            }
            flag if Network::is_flag(flag) => i += 1,
            "--max-peers" => {
                options.max_peers = value(i)?
                    .parse()
                    .ok()
                    .filter(|n| (1..=params::MAX_PEERS_LIMIT).contains(n))
                    .ok_or_else(|| format!("--max-peers takes a number from 1 to {}", params::MAX_PEERS_LIMIT))?;
                i += 2;
            }
            "--sync-sources" => {
                options.sync_sources = Some(
                    value(i)?
                        .parse()
                        .ok()
                        .filter(|n| (1..=8).contains(n))
                        .ok_or("--sync-sources takes a number from 1 to 8")?,
                );
                i += 2;
            }
            "--miner-lock" => {
                let text = value(i)?;
                options.miner_lock = Some(parse_miner_lock(&text)?);
                i += 2;
            }
            "--pow-budget" => {
                options.pow_budget =
                    Some(value(i)?.parse().map_err(|_| "--pow-budget takes a positive number".to_string())?);
                i += 2;
            }
            "--trust-loopback" => {
                options.trust_loopback = true;
                i += 1;
            }
            "--mine-while-behind" => {
                options.mine_while_behind = true;
                i += 1;
            }
            "--max-tip-age" => {
                let secs: u64 = value(i)?.parse().map_err(|_| "--max-tip-age takes seconds".to_string())?;
                if secs == 0 {
                    return Err("--max-tip-age takes a positive number of seconds".into());
                }
                options.max_tip_age = Some(secs);
                i += 2;
            }
            "--ledger" => {
                options.ledger = true;
                i += 1;
            }
            "--color" => {
                options.color = match value(i)?.as_str() {
                    "auto" => ColorMode::Auto,
                    "always" => ColorMode::Always,
                    "never" => ColorMode::Never,
                    _ => return Err("--color takes auto, always or never".into()),
                };
                i += 2;
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    Ok(options)
}

pub struct WorkHandle {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Drop for WorkHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Node {
    /// Starts the work-service listener: one thread accepts miner sessions
    /// and one thread per session serves it. The
    /// returned handle stops the accept loop when dropped; session threads end
    /// when their sockets close. The listener is non-blocking and polled every
    /// 50 ms so that the handle can stop it.
    pub fn start_work_service(&self, addr: SocketAddr, log: Arc<Log>, live: Arc<Live>) -> std::io::Result<WorkHandle> {
        self.start_listener(addr, log, live, false)
    }
    pub fn start_finder_service(
        &self,
        addr: SocketAddr,
        log: Arc<Log>,
        live: Arc<Live>,
    ) -> std::io::Result<WorkHandle> {
        assert!(addr.ip().is_loopback());
        self.start_listener(addr, log, live, true)
    }
    fn start_listener(
        &self,
        addr: SocketAddr,
        log: Arc<Log>,
        live: Arc<Live>,
        finder: bool,
    ) -> std::io::Result<WorkHandle> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let local = listener.local_addr()?;
        let node = self.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let join = std::thread::spawn(move || {
            // A fresh job when no block came for JOB_REFRESH_SECS, on its own thread so that a slow miner socket never
            // holds up the accept loop.
            let refresher = (!finder).then(|| {
                let (node, stop) = (node.clone(), stop2.clone());
                std::thread::spawn(move || {
                    let mut ticks = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(250));
                        node.refresh_miner_jobs(now());
                        // The held rounds every 5 s when they changed (a restart keeps them).
                        ticks += 1;
                        if ticks.is_multiple_of(20) {
                            node.save_rounds();
                        }
                    }
                })
            });
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let node = node.clone();
                        let log = log.clone();
                        let live = live.clone();
                        std::thread::spawn(move || serve_miner(stream, node, log, live, finder));
                    }
                    // No session waiting, a connection that ended before it was accepted, or no
                    // descriptor left for it: the listener still works, so wait a little and accept again.
                    Err(_) => std::thread::sleep(Duration::from_millis(50)),
                }
            }
            stop2.store(true, Ordering::Relaxed);
            if let Some(r) = refresher {
                let _ = r.join();
            }
        });
        Ok(WorkHandle { addr: local, stop, join: Some(join) })
    }
}

pub fn run(args: &[String]) -> i32 {
    // the model-access and replay-device options (crate::rpc_model)
    let (args, access) = match crate::rpc_model::take_args(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("nb-node --run: {e}");
            return 2;
        }
    };
    let evaluator = match crate::rpc_model::evaluator(&access) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("nb-node --run: {e}");
            return 1;
        }
    };
    let gpu_only = access.gpu_only;
    crate::rpc_model::configure(access);
    let options = match parse_options(&args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("nb-node --run: {e}");
            return 2;
        }
    };
    if options.ledger && options.miner_lock.is_some() {
        eprintln!("nb-node --run: a ledger node cannot mine (it holds no bound sum); drop --miner-lock or --ledger");
        return 2;
    }
    let lanes = options.lanes.clone().unwrap_or_else(|| format!("{}/lanes", options.datadir));
    let mut configured = match options.network.params_from(Some(std::path::Path::new(&lanes))) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("nb-node --run: cannot start {}: {e}", options.network.name());
            eprintln!("a local chain runs with --regtest");
            return 1;
        }
    };
    configured.p2p_port = options.p2p_port;
    configured.work_port = options.work_port;
    configured.rpc_port = options.rpc_port;
    configured.max_peers = options.max_peers;
    if let Some(n) = options.sync_sources {
        if n < configured.sync_min_sources {
            eprintln!("nb-node: --sync-sources {n}: a sync point needs only {n} network group(s); for test runs only");
        }
        configured.sync_min_sources = n;
    }
    if evaluator.is_some() {
        configured.chain.evaluator = evaluator;
    }
    configured.chain.gpu_only = gpu_only;
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), options.color));
    // A full node without a GPU (and without remote verifiers) checks every listed share on the CPU: on a chain whose
    // blocks list thousands of shares that takes hours, and the node looked stuck at this line. Say so, and the way out.
    if !options.ledger && configured.chain.evaluator.is_none() && options.network != Network::Regtest {
        log.note(
            "full node without a GPU: every listed share is checked on the CPU, which takes hours on this chain; to follow \
             the chain and use a wallet, run a ledger node (--ledger); to check on a GPU, use the CUDA build with --gpu 0",
        );
    }
    log.note("opening the stored chain: the blocks after the saved state are checked again, every block without one");
    let replay = std::time::Instant::now();
    let node = match Node::open(NodeConfig {
        network: configured.clone(),
        data_dir: options.datadir.clone().into(),
        verify_pow: true,
        ledger: options.ledger,
    }) {
        Ok(n) => match options.pow_budget {
            Some(b) => n.with_pow_budget(b),
            None => n,
        },
        Err(e) => {
            eprintln!("cannot open the chain store: {e}");
            return 1;
        }
    };
    // A chain shown invalid below the reorg limit: exit for a resync (the node rules).
    node.set_auto_resync(true);
    // A stored chain that disagrees with the release's checkpoints is synced again (exits for the supervisor).
    if !node.enforce_stored_checkpoints() {
        return 75;
    }
    // No mining work during the initial sync (as Bitcoin Core's and btcd's); regtest drives single nodes.
    node.set_catchup_gate(options.network != Network::Regtest && !options.mine_while_behind);
    if let Some(secs) = options.max_tip_age {
        node.set_max_tip_age(secs);
    }
    if options.mine_while_behind {
        log.note("--mine-while-behind: mining work is given even during the initial sync");
    }
    if let Some(lock) = options.miner_lock {
        node.set_miner_lock(lock);
    }
    if options.trust_loopback {
        node.trust_loopback();
    }
    let height = node.height();
    let genesis_id = node.chain_id();
    let (start, secs) = (node.start(), replay.elapsed().as_secs_f32());
    match start.loaded {
        Some(at) => log.note(&format!("state of block {at} read, replayed {} blocks in {secs:.0} s", start.replayed)),
        None => log.note(&format!("replayed {} blocks in {secs:.0} s", start.replayed)),
    }
    if !options.ledger {
        let n = node.restore_rounds();
        if n > 0 {
            log.note(&format!("{n} held share records of the current rounds read back"));
        }
    }
    log.startup(&configured, &hex(&genesis_id), height, &options.datadir, options.work_port);
    // askmodel: the tokenizer from the lanes or data directory, else downloaded in the background (not on regtest).
    crate::rpc_model::ensure_tokenizer(
        std::path::Path::new(&lanes),
        std::path::Path::new(&options.datadir),
        options.network != Network::Regtest,
    );
    match options.miner_lock {
        Some(lock) => log
            .note(&format!("miner coins go to {}", nb_chain::address::encode_address(configured.address_prefix, lock))),
        None => log.note("no --miner-lock: the work service refuses miners (relay mode)"),
    }

    let bind = format!("{}:{}", options.listen, options.p2p_port);
    let p2p = match node.start_p2p(bind.parse().expect("listen address")) {
        Ok(handle) => handle,
        Err(e) => {
            eprintln!("cannot listen for peers on {bind}: {e}");
            return 1;
        }
    };
    log.note(&format!("peer listener {}", p2p.addr));
    let rpc_bind = format!("127.0.0.1:{}", options.rpc_port);
    let cookie = if options.rpc_cookie {
        let path = std::path::Path::new(&options.datadir).join(".cookie");
        match crate::rpc::write_cookie(&path) {
            Ok(line) => {
                log.note(&format!("json-rpc cookie {}", path.display()));
                Some(line)
            }
            Err(e) => {
                eprintln!("cannot write the json-rpc cookie {}: {e}", path.display());
                return 1;
            }
        }
    } else {
        None
    };
    let rpc = match node.start_rpc_auth(rpc_bind.parse().expect("rpc address"), cookie.as_deref()) {
        Ok(handle) => handle,
        Err(e) => {
            eprintln!("cannot listen for json-rpc on {rpc_bind}: {e}");
            return 1;
        }
    };
    log.note(&format!("json-rpc {}", rpc.addr));
    for target in &options.connects {
        if !is_target(target) {
            eprintln!("nb-node --run: bad peer address {target}, expected HOST:PORT");
            return 2;
        }
        spawn_connector(node.clone(), target.clone());
    }
    let seeds: Vec<String> = if options.no_seeds || !options.connects.is_empty() || !options.seeds.is_empty() {
        options.seeds.clone()
    } else {
        options.network.default_seeds().iter().map(|s| s.to_string()).collect()
    };
    for target in &seeds {
        if !is_target(target) {
            eprintln!("nb-node --run: bad seed address {target}, expected HOST:PORT");
            return 2;
        }
        spawn_seed_connector(node.clone(), target.clone());
    }
    // The address book is dialled only by a node that takes its peers from the network.
    if !options.no_seeds && options.connects.is_empty() {
        crate::addrbook::spawn_book_connector(node.clone());
    }
    if let Some(wait) = node.job_wait(now()) {
        log.note(&starts_in(wait));
    }
    let tip = node.clone();
    log.spawn_status(move || tip.height());

    let work_bind = format!("127.0.0.1:{}", options.work_port);
    let work = match node.start_work_service(work_bind.parse().expect("work address"), log.clone(), live.clone()) {
        Ok(handle) => handle,
        Err(e) => {
            eprintln!("cannot listen for miners on {work_bind}: {e}");
            return 1;
        }
    };
    let _finder = if std::env::var("NB_FINDER").as_deref() == Ok("1") {
        match node.start_finder_service("127.0.0.1:17553".parse().unwrap(), log.clone(), live.clone()) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("finder listener: {e}");
                return 1;
            }
        }
    } else {
        None
    };
    // Stored blocks above the state file wait for the remote verifiers (`Node::open`): checked once one has said it is
    // ready, or after the grace (then the CPU fallback takes what they cannot).
    let deferred = node.deferred_count();
    if deferred > 0 {
        log.note(&format!("{deferred} stored block(s) above the saved state: checked once a GPU verifier is attached"));
        let node = node.clone();
        std::thread::spawn(move || {
            let r = crate::remote::remote();
            let until = std::time::Instant::now() + crate::remote::LINK_GRACE;
            while !r.usable() && std::time::Instant::now() < until {
                std::thread::sleep(Duration::from_millis(500));
            }
            node.connect_deferred();
        });
    }
    log.note(&format!("work service {}", work.addr));
    crate::startup::save_on_stop(&node);

    // The handles of the peer, rpc and work listeners stop their threads when
    // dropped, so this thread must keep them alive.
    loop {
        std::thread::park();
    }
}

/// True when `target` is `HOST:PORT` with a non-empty host (an IP address, a bracketed IPv6 address or a name) and a
/// port. Whether the name resolves is checked at every dial, not here: a seed may be published after the node starts.
fn is_target(target: &str) -> bool {
    match target.rsplit_once(':') {
        Some((host, port)) => {
            !host.is_empty() && !host.contains(char::is_whitespace) && port.parse::<u16>().is_ok_and(|p| p > 0)
        }
        None => false,
    }
}

/// The addresses that `target` names now; empty when the name does not resolve.
fn resolve(target: &str) -> Vec<SocketAddr> {
    target.to_socket_addrs().map(|addrs| addrs.collect()).unwrap_or_default()
}

/// Keeps a `--connect` peer connected, as Bitcoin Core's `-connect` does: dialled at start and again whenever the
/// connection is lost (the peer restarted, or `setnetworkactive` turned traffic back on), with the seed connector's
/// backoff. While traffic is off, dials are refused, so a partition stays a partition. (Dialling once only would leave
/// a node cut off for good when its peer restarts.)
fn spawn_connector(node: Node, target: String) {
    spawn_seed_connector(node, target);
}

// Optional local relay pacing. Never change ordinary DNS or public peer retries.
fn relay_interval(target: &str, rules: &str) -> Option<Duration> {
    let addr = target.parse::<SocketAddr>().ok()?;
    if !addr.ip().is_loopback() {
        return None;
    }
    rules.split(',').find_map(|rule| {
        let (name, value) = rule.trim().split_once('=')?;
        let seconds = value.parse::<u64>().ok()?;
        (name == target && (1..=3600).contains(&seconds)).then(|| Duration::from_secs(seconds))
    })
}

/// Keeps one seed peer dialled: a lost connection is re-dialled, and a dial
/// that fails (or a connection the peer cap refuses) backs off from 1 s,
/// doubling to 30 s. Only a completed handshake resets the delay. The name is
/// resolved again at every dial.
fn spawn_seed_connector(node: Node, target: String) {
    std::thread::spawn(move || {
        let interval = relay_interval(&target, &std::env::var("NB_LOCAL_RELAY_INTERVALS").unwrap_or_default());
        let mut delay = Duration::from_secs(1);
        loop {
            let addrs = resolve(&target);
            // A DNS seed name answers with many live nodes (nb-seeder): all of them go into the address book, whose
            // connector dials more of them, not only the one this connector keeps.
            if addrs.len() > 1 {
                node.address_book().learn(&addrs);
            }
            let mut attempted = false;
            let ready = dial_seed_addresses(&node, &addrs, Duration::from_secs(5), &mut attempted);
            if attempted && let Some(wait) = interval {
                // Count from the end of the handshake attempt. This also covers
                // discovery relays that close immediately after sending addresses.
                delay = Duration::from_secs(1);
                std::thread::sleep(wait);
                continue;
            }
            if ready {
                delay = Duration::from_secs(1);
                std::thread::sleep(Duration::from_secs(2));
                continue;
            }
            std::thread::sleep(delay);
            delay = (delay * 2).min(Duration::from_secs(30));
        }
    });
}

/// TCP registration alone does not make a usable seed. Give each new session a chance
/// to handshake, then try the next DNS answer. A slow session can still finish in the
/// background under the normal P2P timeout. Never redial an already registered socket.
fn dial_seed_addresses(node: &Node, addrs: &[SocketAddr], timeout: Duration, attempted: &mut bool) -> bool {
    if addrs.iter().any(|addr| node.peers.has_handshake(addr)) {
        return true;
    }
    for addr in addrs {
        if node.is_peer_connected(addr) {
            continue;
        }
        let Ok(worker) = node.dial_seed(*addr) else { continue };
        *attempted = true;
        if wait_handshake(node, addr, timeout, &worker) {
            return true;
        }
    }
    false
}

fn wait_handshake(node: &Node, addr: &SocketAddr, timeout: Duration, worker: &std::thread::JoinHandle<()>) -> bool {
    let deadline = std::time::Instant::now() + timeout;

    loop {
        if node.peers.has_handshake(addr) {
            return true;
        }
        // A fast close can register and disappear between samples.
        if worker.is_finished() || std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50).min(deadline.saturating_duration_since(std::time::Instant::now())));
    }
}

/// The line shown while the genesis time of the network is ahead: `wait` is `Node::job_wait`, which ends `MAX_FUTURE`
/// (600 s) before that time.
fn starts_in(wait: u64) -> String {
    let left = wait.saturating_add(600);
    format!("the network starts in {} h {:02} min: no block can be mined before then", left / 3600, left % 3600 / 60)
}

/// Sends the current job to one session, with the model frames in the same write when it lacks them, so the miner
/// never holds a job without the model it refers to.
fn send_job(node: &Node, session: u64, miner_lock: [u8; 32]) -> std::io::Result<()> {
    node.send_job_to(session, miner_lock)
}

fn send(writer: &MinerWriter, frame: &[u8]) -> std::io::Result<()> {
    crate::miners::write(writer, frame)
}

fn finder_hello(s: &mut TcpStream) -> Option<([u8; 32], u8)> {
    s.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
    let mut header = [0; 5];
    s.read_exact(&mut header).ok()?;
    let len = u32::from_le_bytes(header[..4].try_into().ok()?) as usize;
    if header[4] != MSG_HELLO || !(2..=256).contains(&len) {
        return None;
    }
    let mut p = vec![0; len - 1];
    s.read_exact(&mut p).ok()?;
    let h = Hello::decode(&p).ok()?;
    let (addr, worker) = h.name.split_once('.')?;
    if h.version != frames::PROTOCOL_VERSION
        || !addr.starts_with("neu1q")
        || addr.len() != 63
        || worker.is_empty()
        || worker.len() > 32
        || !worker.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
    {
        return None;
    }
    let key = nb_chain::address::decode_address("neu", addr).ok()?.lock_data;
    if nb_chain::address::encode_address("neu", key) != addr {
        return None;
    }
    s.set_read_timeout(None).ok()?;
    Some((key, h.lane))
}
fn serve_miner(mut stream: TcpStream, node: Node, log: Arc<Log>, live: Arc<Live>, finder: bool) {
    let peer = stream.peer_addr().map(|a| a.to_string()).unwrap_or_default();
    let Some(lock) = node.miner_lock() else {
        log.note(&format!(
            "refused the miner {peer}: start the node with --miner-lock (the lock printed by `nb-wallet lock`)"
        ));
        return;
    };
    let (lock, lane) = if finder {
        let Some(pair) = finder_hello(&mut stream) else { return };
        pair
    } else {
        (lock, nb_work::ANY_LANE)
    };
    live.miner_joined();
    log.miner_joined(&peer);
    // A result or a job is one small frame: it leaves at once, without waiting to be grouped with the next.
    let _ = stream.set_nodelay(true);
    // The clone below shares the socket, so the limit holds for every write to the session.
    let _ = stream.set_write_timeout(Some(crate::p2p::WRITE_TIMEOUT));
    let writer = match stream.try_clone() {
        Ok(w) => Arc::new(Mutex::new(w)),
        Err(_) => {
            live.miner_left();
            log.miner_left(&peer);
            return;
        }
    };
    let session = if finder {
        node.miners.add_for(writer.clone(), Some(lock), lane)
    } else {
        node.register_miner(writer.clone())
    };
    // Before the start of the network the session stays open without a job: the first one is pushed to it.
    if let Some(wait) = node.job_wait(now()) {
        log.note(&format!("the miner {peer} waits: {}", starts_in(wait)));
    } else {
        // The first job on its own thread: building it takes the node's lock, which a check waiting on remote replays
        // may hold, and this session's frames (a pool's MSG_VERIFY_OK, its answers) must be read meanwhile, or that
        // wait never ends. A failed send closes the socket, which ends the read loop below.
        let (n, log2) = (node.clone(), log.clone());
        let shut = stream.try_clone().ok();
        std::thread::spawn(move || {
            if let Err(e) = send_job(&n, session, lock) {
                log2.frame_error(&format!("send: {e}"));
                if let Some(s) = shut {
                    let _ = s.shutdown(std::net::Shutdown::Both);
                }
            }
        });
    }
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 8192];
    'read: loop {
        let n = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        buf.extend_from_slice(&tmp[..n]);
        loop {
            match frames::parse_frame(&buf) {
                Ok(FrameOut::Need(_)) => break,
                Ok(FrameOut::Message { msg_type, payload, consumed }) => {
                    let payload = payload.to_vec();
                    buf.drain(..consumed);
                    if finder && matches!(msg_type, frames::MSG_URL_OK | nb_work::verify::MSG_VERIFY_OK) {
                        continue;
                    }
                    if finder && !matches!(msg_type, MSG_SUBMIT | MSG_SHARE | frames::MSG_NEED) {
                        break 'read;
                    }
                    match msg_type {
                        MSG_HELLO => {
                            if let Ok(h) = Hello::decode(&payload) {
                                log.miner_named(&h.name, h.version);
                                if h.version < frames::PROTOCOL_VERSION {
                                    eprintln!(
                                        "nb-node: miner {} speaks work protocol {}, older than {}: upgrade the miner \
                                         (session closed)",
                                        h.name,
                                        h.version,
                                        frames::PROTOCOL_VERSION
                                    );
                                    if let Ok(w) = writer.lock() {
                                        let _ = w.shutdown(std::net::Shutdown::Both);
                                    }
                                    break 'read;
                                }
                                if h.lane != nb_work::ANY_LANE {
                                    node.set_miner_lane(session, h.lane);
                                    if node.job_wait(now()).is_none() {
                                        let _ = send_job(&node, session, lock);
                                    }
                                }
                            }
                        }
                        frames::MSG_NEED => {
                            // The miner could not use the model or bound sum it was sent (a coded update it could not
                            // apply): its job again, with the whole one.
                            if let Ok((kind, _)) = frames::decode_ref(&payload) {
                                node.miners.need(session, kind);
                                let _ = send_job(&node, session, lock);
                            }
                        }
                        nb_work::verify::MSG_VERIFY_OK => {
                            // The pool can run verification calls: with --remote-replay it becomes the node's backend.
                            if let Some(r) = crate::remote::active() {
                                r.attach(session, writer.clone());
                                // The verification link takes no jobs: a job push would send it whole models it never
                                // uses (hundreds of MB at S6), queued on the same socket ahead of the calls. A model a
                                // verifier lacks is sent on demand (`need`).
                                node.unregister_miner(session);
                            }
                        }
                        nb_work::verify::MSG_VERIFY_READY => {
                            if let (Some(r), Some(n)) =
                                (crate::remote::active(), nb_work::verify::parse_ready(&payload))
                            {
                                r.set_ready(session, n);
                            }
                        }
                        nb_work::verify::MSG_VSUM => {
                            if let (Some(r), Ok((id, _, bytes))) =
                                (crate::remote::active(), nb_work::verify::parse_sum_chunk(&payload))
                            {
                                r.sum_chunk(id, bytes);
                            }
                        }
                        nb_work::verify::MSG_VREPLY => match nb_work::verify::VReply::decode(&payload) {
                            Ok(rep) => {
                                if let Some(r) = crate::remote::active() {
                                    r.reply(rep);
                                }
                            }
                            Err(e) => log.frame_error(&format!("bad verification reply: {e}")),
                        },
                        MSG_SHARE => {
                            if let Ok(share) = ShareMsg::decode(&payload) {
                                if finder && !node.pays(share.id, lock) {
                                    continue;
                                }
                                let _ = node.accept_share(share.id, &share.extranonce, share.time, share.nonce);
                            }
                        }
                        MSG_SUBMIT => {
                            let sub = match Submit::decode(&payload) {
                                Ok(s) => s,
                                Err(e) => {
                                    log.frame_error(&format!("bad submission frame: {e}"));
                                    // Every submission gets an answer: a client matches them to its submissions in
                                    // order, and one left unanswered would shift every later answer.
                                    let _ = send(&writer, &ResultMsg { accepted: false, code: 1 }.encode());
                                    continue;
                                }
                            };
                            if finder && !node.pays(sub.id, lock) {
                                let _ = send(&writer, &ResultMsg { accepted: false, code: 1 }.encode());
                                continue;
                            }
                            match node.submit_current_work(sub.id, &sub.extranonce, sub.time, sub.nonce) {
                                Ok(height) => {
                                    let tip = hex(&node.tip_id());
                                    let seconds = live.block_seen();
                                    log.block(height, &tip, seconds);
                                    // A session that never finishes its handshake gets no block.
                                    if !node.peer_info().iter().any(|peer| peer.handshake) {
                                        log.note(NO_PEER);
                                    }
                                    // Connecting the block broadcast a fresh job
                                    // to every session, this one included.
                                    let _ = send(&writer, &ResultMsg { accepted: true, code: 0 }.encode());
                                }
                                Err(code) => {
                                    log.rejected(code);
                                    let _ = send(&writer, &ResultMsg { accepted: false, code }.encode());
                                    if let Err(e) = send_job(&node, session, lock) {
                                        log.frame_error(&format!("send: {e}"));
                                        break 'read;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Err(e) => {
                    log.frame_error(&format!("{e}"));
                    break 'read;
                }
            }
        }
    }
    node.unregister_miner(session);
    if let Some(r) = crate::remote::active() {
        r.detach(session);
    }
    live.miner_left();
    log.miner_left(&peer);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn local_relay_intervals_are_explicit_and_bounded() {
        let rules = "127.0.0.1:17351=900,127.0.0.1:17352=900,127.0.0.1:17354=180,192.0.2.1:1234=30";
        for (port, secs) in [(17351, 900), (17352, 900), (17354, 180)] {
            assert_eq!(relay_interval(&format!("127.0.0.1:{port}"), rules), Some(Duration::from_secs(secs)));
        }
        for target in ["127.0.0.1:17350", "127.0.0.1:17353", "192.0.2.1:1234", "example.com:7350"] {
            assert_eq!(relay_interval(target, rules), None);
        }
        for bad in ["", "0", "3601", "bad"] {
            assert_eq!(relay_interval("127.0.0.1:99", &format!("127.0.0.1:99={bad}")), None);
        }
    }

    #[test]
    fn closed_seed_falls_through_without_waiting_for_timeout() {
        let dir = std::env::temp_dir().join(format!("nb-closed-{}", std::process::id()));
        let client = Node::open(NodeConfig::new(crate::regtest(), dir.join("client"))).unwrap();
        let first = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = first.local_addr().unwrap();
        let closer = std::thread::spawn(move || drop(first.accept().unwrap()));
        let worker = client.dial_seed(addr).unwrap();
        closer.join().unwrap();
        let start = std::time::Instant::now();
        assert!(!wait_handshake(&client, &addr, Duration::from_secs(5), &worker));
        println!("closed seed elapsed {:?}", start.elapsed());
        assert!(start.elapsed() < Duration::from_secs(2));
        drop(client);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_tcp_only_seed_does_not_hide_a_working_alternate() {
        let dir = std::env::temp_dir().join(format!("nb-seed-fallback-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let client = Node::open(NodeConfig::new(crate::regtest(), dir.join("client"))).unwrap();
        let server = Node::open(NodeConfig::new(crate::regtest(), dir.join("server"))).unwrap();
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        let first = silent.local_addr().unwrap();
        let second = server.start_p2p("127.0.0.1:0".parse().unwrap()).unwrap();
        // The first listener completes TCP but never exchanges protocol messages.
        let mut attempted = false;
        assert!(
            !dial_seed_addresses(&client, &[first], Duration::from_millis(750), &mut attempted),
            "TCP alone is not ready"
        );
        assert!(attempted);
        assert!(client.is_peer_connected(&first), "the pending session should still exist");
        attempted = false;
        assert!(dial_seed_addresses(&client, &[first, second.addr], Duration::from_secs(5), &mut attempted));
        assert!(attempted);
        attempted = false;
        assert!(dial_seed_addresses(&client, &[second.addr], Duration::from_secs(5), &mut attempted));
        assert!(!attempted, "an existing handshake does not start a new cooldown");
        assert!(client.peer_info().iter().any(|p| p.address == second.addr.to_string() && p.handshake));
        assert_eq!(client.peer_count(), 2, "do not redial the pending session");
        client.set_network_active(false);
        server.set_network_active(false);
        drop(second);
        drop((client, server));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_peer_is_host_and_port() {
        for good in ["seed.example.org:3440", "127.0.0.1:3440", "[::1]:3440", "localhost:1"] {
            assert!(is_target(good), "{good}");
        }
        for bad in ["seed.example.org", "seed:", ":3440", "seed:port", "seed:70000", "seed:0", "see d:3440", ""] {
            assert!(!is_target(bad), "{bad}");
        }
        for net in [Network::Mainnet, Network::Testnet, Network::Regtest] {
            let port = format!(":{}", net.ports().0);
            for s in net.default_seeds() {
                assert!(is_target(s), "the default seeds are HOST:PORT: {s}");
                // v1.1.2 uses two TCP relays with assigned ports. Keep the ordinary
                // network port check for full nodes, other networks and older builds.
                let host = s.rsplit_once(':').unwrap().0;
                let expected = match (net, params::PROTOCOL_VERSION, host) {
                    (Network::Mainnet, 3, "seed1.neuralblockco.fun") => ":32704",
                    (Network::Mainnet, 3, "seed2.neuralblockco.fun") => ":49343",
                    _ => port.as_str(),
                };
                assert!(s.ends_with(expected), "expected {host}{expected}, got {s}");
            }
        }
        assert!(Network::Testnet.default_seeds().len() >= 2, "the testnet has default seeds");
    }

    #[test]
    fn a_name_is_resolved_at_the_dial() {
        assert!(resolve("localhost:3440").iter().all(|a| a.port() == 3440 && a.ip().is_loopback()));
        assert!(!resolve("localhost:3440").is_empty());
        assert!(resolve("no-such-host.invalid:3440").is_empty());
    }

    #[test]
    fn the_network_is_the_main_one_unless_the_test_network_is_asked() {
        let main = parse_options(&[]).unwrap();
        assert_eq!((main.network, main.datadir.as_str(), main.p2p_port), (Network::Mainnet, "nb-data", 7350));
        // the flag may stand anywhere, and an explicit data directory wins
        let test = parse_options(&args(&["--no-seeds", "--testnet"])).unwrap();
        assert_eq!((test.network, test.datadir.as_str()), (Network::Testnet, "nb-testnet-data"));
        let reg = parse_options(&args(&["--regtest"])).unwrap();
        assert_eq!((reg.network, reg.work_port), (Network::Regtest, 27351));
        let kept = parse_options(&args(&["--datadir", "d", "--testnet"])).unwrap();
        assert_eq!((kept.network, kept.datadir.as_str()), (Network::Testnet, "d"));
    }

    #[test]
    fn the_peer_cap_and_the_seed_switch_are_options() {
        let o = parse_options(&args(&["--max-peers", "256", "--no-seeds", "--seed", "a.example:3440"])).unwrap();
        assert_eq!((o.max_peers, o.no_seeds, o.seeds.len()), (256, true, 1));
        assert_eq!(parse_options(&[]).unwrap().max_peers, params::MAX_PEERS);
        for bad in ["0", "1025", "-1", "many"] {
            assert!(parse_options(&args(&["--max-peers", bad])).is_err(), "{bad}");
        }
        assert_eq!(parse_options(&args(&["--sync-sources", "1"])).unwrap().sync_sources, Some(1));
        assert!(!parse_options(&args(&["--testnet"])).unwrap().mine_while_behind, "the gate is on by default");
        assert!(parse_options(&args(&["--mine-while-behind"])).unwrap().mine_while_behind);
        assert_eq!(parse_options(&args(&["--max-tip-age", "3600"])).unwrap().max_tip_age, Some(3600));
        assert_eq!(parse_options(&args(&["--testnet"])).unwrap().max_tip_age, None);
        for bad in ["0", "-1", "x", ""] {
            assert!(parse_options(&args(&["--max-tip-age", bad])).is_err(), "{bad}");
        }
        assert!(parse_options(&args(&["--max-tip-age"])).is_err(), "needs a value");
        assert_eq!(parse_options(&[]).unwrap().sync_sources, None);
        for bad in ["0", "9", "x"] {
            assert!(parse_options(&args(&["--sync-sources", bad])).is_err(), "{bad}");
        }
    }
}
