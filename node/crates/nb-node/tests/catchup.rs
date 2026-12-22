//! No mining work while the node is behind the network (local policy, as Bitcoin Core's initial block download): a
//! node whose peers are ahead, or whose tip is older than `MAX_TIP_AGE` before it first caught up, gives its miners no
//! job and stops the one they hold, so they never build a branch of their own on a tip the network has passed. A node
//! that restarts on an empty data directory and hands out work at height 0 would have its miners build a chain from
//! genesis that, past the reorg limit, it could never leave.

mod common;

use std::fs;
use std::io::Read;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use common::{Builder, open, temp_dir, wait_for, wire};
use nb_chain::demo;
use nb_node::node::{JOB_REFRESH_SECS, MAX_TIP_AGE};
use nb_node::style::{ColorMode, Live, Log};
use nb_work::frames::{FrameOut, MSG_JOB, MSG_STOP, parse_frame};

fn tip_time(node: &nb_node::Node) -> u64 {
    node.header_at(node.height()).expect("tip header").time
}

/// The type of every work-service frame read within `window`.
fn frames_within(miner: &mut TcpStream, window: Duration) -> Vec<u8> {
    let end = std::time::Instant::now() + window;
    let (mut buf, mut out) = (Vec::new(), Vec::new());
    while let Some(left) = end.checked_duration_since(std::time::Instant::now()) {
        miner.set_read_timeout(Some(left.max(Duration::from_millis(10)))).unwrap();
        let mut chunk = [0u8; 65536];
        match miner.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
        while let Ok(FrameOut::Message { msg_type, consumed, .. }) = parse_frame(&buf) {
            out.push(msg_type);
            buf.drain(..consumed);
        }
    }
    out
}

#[test]
fn without_the_gate_a_node_gives_work_whatever_its_tip_age() {
    let dir = temp_dir("catchup-off");
    let node = open(&dir);
    let far = tip_time(&node) + 10 * MAX_TIP_AGE;
    assert_eq!(node.behind(far), None, "library use and regtest leave the gate off");
    assert!(node.make_job(demo::MINER_LOCK, 0, far).is_ok());
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn an_old_tip_holds_work_until_the_node_first_catches_up() {
    let dir = temp_dir("catchup-age");
    let node = open(&dir);
    let mut b = Builder::of(&node);
    for blk in b.blocks(3, 600) {
        node.accept_block(blk).expect("accept");
    }
    node.set_catchup_gate(true);
    let t = tip_time(&node);

    // A day and a second after the tip, before the node ever caught up: no work.
    let old = t + MAX_TIP_AGE + 1;
    let why = node.behind(old).expect("an old tip holds work back");
    assert!(why.contains("old"), "{why}");
    let err = node.make_job(demo::MINER_LOCK, 0, old).expect_err("no job on an old tip");
    assert!(err.contains("old"), "{err}");
    // Exactly a day is still recent (the limit is strict).
    assert_eq!(node.behind(t + MAX_TIP_AGE), None);

    // It caught up: from then on the tip's age no longer holds work back, as Bitcoin Core latches the end of its
    // initial download (a network whose blocks are slow for a day keeps its miners).
    assert!(node.make_job(demo::MINER_LOCK, 0, t + 60).is_ok());
    assert_eq!(node.behind(t + 30 * MAX_TIP_AGE), None);
    assert!(node.make_job(demo::MINER_LOCK, 0, t + 30 * MAX_TIP_AGE).is_ok());

    // Turned off (`--mine-while-behind`): work whatever happens.
    node.set_catchup_gate(false);
    assert_eq!(node.behind(t + 30 * MAX_TIP_AGE), None);
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_fresh_node_gives_no_work_at_genesis_long_after_it() {
    // The failure this gate prevents: a node started on an empty data directory, days after the genesis block.
    let dir = temp_dir("catchup-genesis");
    let node = open(&dir);
    node.set_catchup_gate(true);
    let later = tip_time(&node) + 3 * MAX_TIP_AGE;
    assert!(node.behind(later).is_some(), "the genesis block of a running network is no tip to mine on");
    assert!(node.make_job(demo::MINER_LOCK, 0, later).is_err());
    assert!(node.behind(later).is_some(), "still held: nothing was caught up");
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_peer_ahead_holds_work_stops_the_miners_and_its_departure_releases_them() {
    let dir = temp_dir("catchup-peer");
    let node = open(&dir);
    node.set_catchup_gate(true);
    // Caught up once (a recent tip), so only the peers decide below.
    let t = tip_time(&node);
    assert_eq!(node.behind(t + 60), None);

    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let mut miner = TcpStream::connect(work.addr).expect("miner dials the work service");
    assert!(frames_within(&mut miner, Duration::from_secs(5)).contains(&MSG_JOB), "work while nobody is ahead");

    // One block ahead may be in flight: still work.
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let near = wire::connect(&node, p2p.addr, 1, 1);
    assert!(wait_for(|| node.peer_count() == 1, 10));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(node.behind(t + 60), None, "a peer one block ahead does not hold work back");

    // A peer two blocks ahead: held, and the miners stop their job.
    let ahead = wire::connect(&node, p2p.addr, 1, 2);
    assert!(wait_for(|| node.behind(t + 60).is_some(), 10), "a peer two blocks ahead holds work back");
    let why = node.behind(t + 60).unwrap();
    assert!(why.contains("a peer shows 2"), "{why}");
    assert!(node.make_job(demo::MINER_LOCK, 0, t + 60).is_err());
    node.refresh_miner_jobs(nb_node::node::now() + JOB_REFRESH_SECS);
    let frames = frames_within(&mut miner, Duration::from_secs(3));
    assert!(frames.contains(&MSG_STOP), "the miners stop the job they hold: {frames:?}");
    assert!(!frames.contains(&MSG_JOB), "and get no new one while behind: {frames:?}");

    // The peer leaves (it showed a height it never served): work resumes with the next refresh.
    drop(ahead);
    assert!(wait_for(|| node.behind(t + 60).is_none(), 15), "released when no peer is ahead");
    node.refresh_miner_jobs(nb_node::node::now() + 2 * JOB_REFRESH_SECS);
    assert!(frames_within(&mut miner, Duration::from_secs(5)).contains(&MSG_JOB), "work again");

    drop(near);
    drop(p2p);
    drop(work);
    drop(miner);
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_node_that_syncs_gives_work_only_once_it_reached_its_peer() {
    // Two nodes: A holds 30 blocks, B is empty with the gate on. Once at A's height B gives work again, on A's tip:
    // catching up ends the hold (the hold itself is the test above).
    let (dir_a, dir_b) = (temp_dir("catchup-sync-a"), temp_dir("catchup-sync-b"));
    let a = open(&dir_a);
    let mut builder = Builder::of(&a);
    for blk in builder.blocks(30, 600) {
        a.accept_block(blk).expect("A accepts");
    }
    let b = open(&dir_b);
    b.set_catchup_gate(true);
    let t = tip_time(&a);
    let p2p = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(p2p.addr).expect("B dials A");
    assert!(wait_for(|| b.peer_count() == 1, 10));
    assert!(wait_for(|| b.height() == 30, 60), "B synced A's chain");
    assert_eq!(b.tip_id(), a.tip_id());
    assert_eq!(b.behind(t + 60), None, "caught up: work again");
    b.make_job(demo::MINER_LOCK, 0, t + 60).expect("a job once caught up");
    drop(p2p);
    drop(a);
    drop(b);
    for d in [dir_a, dir_b] {
        let _ = fs::remove_dir_all(d);
    }
}
