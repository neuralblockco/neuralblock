//! Lock stress of a `--remote-replay` node (no GPU; every replay on a verifier session). While its checks wait for a
//! verifier that is gone, nothing else may wait with them: its own calls, the RPC, a new miner's first job, and a new
//! peer's handshake and block sync must all go on. Then verifiers come and go repeatedly while mining, and the chain
//! must keep growing and stay exact (a fresh node accepts every block). One test per binary: the remote backend is one
//! per process.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use nb_chain::demo;
use nb_node::style::{ColorMode, Live, Log};
use nb_node::{NetworkParams, Node, NodeConfig};
use nb_pow::neuralhash::eval::{Evaluator, HostResident, ReferenceEngine};
use nb_pow::neuralhash::{Dataset, Profile};
use nb_work::ANY_LANE;
use nb_work::frames::{self, FrameOut, Hello};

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

/// `f`'s result if it returns within `secs`.
fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(secs)).ok()
}

/// The node's height, failing the test if the call blocks (it takes the node's main lock).
fn height(n: &Node, what: &str) -> u32 {
    let n2 = n.clone();
    within(10, move || n2.height()).unwrap_or_else(|| {
        panic!("node.height() blocked for 10 s ({what}): the node lock is held by {:?}", n.lock_holder())
    })
}

/// Stops a miner session, failing the test if stopping blocks.
fn stop(m: nb_cpuminer::MinerHandle, what: &str) {
    if within(30, move || m.stop()).is_none() {
        panic!("stopping {what} blocked for 30 s");
    }
}

fn step(t0: Instant, what: &str) {
    eprintln!("STEP {:>6.1}s {what}", t0.elapsed().as_secs_f64());
}

fn network() -> NetworkParams {
    let mut network = nb_node::regtest();
    network.chain = demo::regtest_params_no_growth(network.chain.genesis_time);
    network.chain.anchor_bits = 0xE680_0000;
    network.chain.pow_limit_bits = 0xE680_0000;
    network.genesis.header.bits = 0xE680_0000;
    network.chain.share_ratio = [64, 64];
    network.magic = [0xAB, 0xCD, 0xEF, 0x0D];
    (network.p2p_port, network.work_port, network.rpc_port) = (0, 0, 0);
    network
}

fn open(tag: &str, evaluator: Option<Arc<dyn Evaluator>>) -> (Node, PathBuf) {
    let dir = std::env::temp_dir().join(format!("nb-remote-stress-{tag}-{}", std::process::id()));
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

fn verifier(addr: SocketAddr) -> nb_cpuminer::MinerHandle {
    nb_cpuminer::start_verifying(
        addr,
        "verifier",
        ANY_LANE,
        files(),
        Some(Arc::new(HostResident::new(Arc::new(ReferenceEngine))) as Arc<dyn Evaluator>),
        |_| Vec::new(),
    )
    .expect("verifier")
}

/// `getblockcount` over the RPC.
fn rpc_height(addr: SocketAddr) -> Option<u64> {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"getblockcount","params":[]}"#;
    let req = format!(
        "POST / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        addr.port(),
        body.len()
    );
    s.write_all(req.as_bytes()).ok()?;
    let mut out = String::new();
    s.read_to_string(&mut out).ok()?;
    let at = out.find("\"result\":")? + 9;
    out[at..].trim_start().split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

/// A brand-new work session's first frame type (a job or the model before it).
fn first_frame(addr: SocketAddr) -> Option<u8> {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    let hello = Hello { version: frames::PROTOCOL_VERSION, name: "probe".into(), lane: ANY_LANE };
    s.write_all(&frames::frame(frames::MSG_HELLO, &hello.encode())).ok()?;
    let mut buf = Vec::new();
    let mut tmp = [0u8; 65536];
    loop {
        if let Ok(FrameOut::Message { msg_type, .. }) = frames::parse_frame(&buf) {
            return Some(msg_type);
        }
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

#[test]
fn a_waiting_remote_replay_node_stays_responsive_and_survives_verifier_churn() {
    let remote = nb_node::remote::remote();
    let (a, dir_a) = open("a", Some(remote.clone() as Arc<dyn Evaluator>));
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    a.set_miner_lock(demo::MINER_LOCK);
    let work = a.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let rpc = a.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("p2p");

    // 1. Normal: a verifier, a miner, a few blocks.
    let v = verifier(work.addr);
    assert!(wait_for(|| remote.attached(), 30));
    let miner = nb_cpuminer::start(work.addr, files(), 1, ANY_LANE, "miner").expect("miner");
    assert!(wait_for(|| a.height() >= 3, 300), "no blocks (height {})", a.height());

    // 2. The verifier leaves: the node's checks wait. Nothing else may wait with them.
    v.stop();
    assert!(wait_for(|| !remote.attached(), 30));
    std::thread::sleep(Duration::from_secs(5)); // let the miner's shares and blocks pile up behind the wait
    let h = a.height();
    for round in 0..3 {
        let n = a.clone();
        assert!(
            within(1, move || (n.height(), n.tip_id(), n.miner_count())).is_some(),
            "node calls blocked (round {round})"
        );
        let addr = rpc.addr;
        assert_eq!(within(3, move || rpc_height(addr)).flatten(), Some(u64::from(a.height())), "the RPC blocked");
        let waddr = work.addr;
        assert!(within(8, move || first_frame(waddr)).flatten().is_some(), "a new miner got no first frame");
        std::thread::sleep(Duration::from_secs(1));
    }
    // A new peer connects and syncs over the network while the checks wait (the earlier failure).
    let (b, dir_b) = open("b", None);
    b.connect_peer(listen.addr).expect("b dials a");
    assert!(
        wait_for(|| b.height() >= h, 120),
        "a new peer did not sync from the waiting node (a {}, b {})",
        a.height(),
        b.height()
    );

    // 3. Churn: verifiers come and go while mining.
    let t0 = Instant::now();
    for k in 0..5 {
        let before = height(&a, "churn start");
        step(t0, &format!("churn {k}: height {before}, verifier connects"));
        let v = verifier(work.addr);
        assert!(wait_for(|| remote.attached(), 30), "verifier {k} did not attach");
        step(t0, &format!("churn {k}: attached"));
        let grew = wait_for(|| height(&a, "churn wait") > before, 60);
        step(t0, &format!("churn {k}: grew {grew}, height {}", height(&a, "churn after")));
        stop(v, &format!("churn verifier {k}"));
        step(t0, &format!("churn {k}: verifier stopped"));
        assert!(wait_for(|| !remote.attached(), 30), "the node kept churn verifier {k}");
        std::thread::sleep(Duration::from_millis(500));
    }
    let v = verifier(work.addr);
    assert!(wait_for(|| remote.attached(), 30));
    let before = height(&a, "after churn");
    step(t0, &format!("final verifier attached at height {before}"));
    assert!(
        wait_for(|| height(&a, "final") >= before + 2, 300),
        "the chain stopped after the churn (height {}; remote attached {}, pending {}, answered {}; miners {}; lock {:?})",
        a.height(),
        remote.attached(),
        remote.pending(),
        remote.answered(),
        a.miner_count(),
        a.lock_holder()
    );
    assert!(height(&a, "end") > h + 2, "the churn added too few blocks (from {h} to {})", a.height());

    // 4. Exact: a fresh node accepts every block, and B followed over the network.
    let (c, dir_c) = open("c", None);
    let top = a.height();
    for x in 1..=top {
        let block = a.block_at(x).expect("block");
        if let Err(e) = c.accept_block(block) {
            panic!("a fresh node refused block {x} of {top}: {e:?}");
        }
    }
    let tip = a.block_at(top).unwrap().id();
    assert!(wait_for(|| b.has_block(&tip), 120), "the peer did not follow the node's later blocks");

    stop(v, "the last verifier");
    stop(miner, "the miner");
    drop((work, rpc, listen, a, b, c));
    for d in [dir_a, dir_b, dir_c] {
        let _ = std::fs::remove_dir_all(&d);
    }
}
