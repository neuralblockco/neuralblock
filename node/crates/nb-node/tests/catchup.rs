//! No mining work during the initial sync (local policy, as Bitcoin Core's and btcd's `getblocktemplate`): a node
//! whose tip is older than the maximum tip age, that is below the release's last checkpoint, or that is more than one
//! block below the height a majority of its peers show gives its miners no job and stops the one they hold, until it
//! leaves the initial sync for good. A node that restarts on an empty data directory and hands out work at height 0
//! would have its miners build a chain from genesis that, past the reorg limit, it could never leave.
//!
//! The tip-age steps mirror Bitcoin Core's test/functional/feature_maxtipage.py: tips 5..1 s older than the limit keep
//! the node in its initial sync, a tip exactly at the limit ends it. The latch mirrors `UpdateIBDStatus`.

mod common;

use std::fs;
use std::io::Read;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use common::{Builder, open, open_with, temp_dir, test_network, wait_for, wire};
use nb_chain::demo;
use nb_node::Node;
use nb_node::daemon::WorkHandle;
use nb_node::node::{JOB_REFRESH_SECS, MAX_TIP_AGE, now};
use nb_node::p2p::P2PHandle;
use nb_node::style::{ColorMode, Live, Log};
use nb_work::frames::{FrameOut, MSG_JOB, MSG_STOP, parse_frame};

/// The wait for the other peers after the first handshake in these tests (30 s in the daemon).
const SETTLE: Duration = Duration::from_secs(1);

fn tip_time(node: &Node) -> u64 {
    node.header_at(node.height()).expect("tip header").time
}

fn accept_all(node: &Node, blocks: &[nb_chain::Block]) {
    for b in blocks {
        node.accept_block(b.clone()).expect("accept");
    }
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

/// A node of the test network with the gate on, and its data directory.
fn gated(tag: &str) -> (Node, std::path::PathBuf) {
    let dir = temp_dir(tag);
    let node = open(&dir);
    node.set_catchup_gate(true);
    node.set_sync_settle(SETTLE);
    (node, dir)
}

/// A peer of `node` that shows the node's own height (handshake complete), and the node's listener.
fn level_peer(node: &Node) -> (P2PHandle, TcpStream) {
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let peer = wire::connect(node, p2p.addr, 1, node.height());
    assert!(wait_for(|| node.peer_count() == 1, 10), "the peer completed the handshake");
    std::thread::sleep(Duration::from_millis(200));
    let _ = node.behind(0); // starts the wait for the other peers, then lets it pass
    std::thread::sleep(SETTLE + Duration::from_millis(200));
    (p2p, peer)
}

/// The work service of `node` with one miner connected.
fn miner_of(node: &Node) -> (WorkHandle, TcpStream) {
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let miner = TcpStream::connect(work.addr).expect("miner dials the work service");
    (work, miner)
}

#[test]
fn without_the_gate_a_node_gives_work_whatever_its_state() {
    // Library use and regtest leave the gate off: an old tip, peers far ahead, nothing holds work back.
    let dir = temp_dir("catchup-off");
    let node = open(&dir);
    let far = tip_time(&node) + 10 * MAX_TIP_AGE;
    assert_eq!(node.behind(far), None);
    assert!(node.make_job(demo::MINER_LOCK, 0, far).is_ok());
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn tip_age_steps_as_bitcoin_cores_feature_maxtipage() {
    // The default and Bitcoin's test values (20, 10, 5, 2, 1 hours): 5..1 s past the limit hold, exactly at it releases.
    for age in [MAX_TIP_AGE, 20 * 3600, 10 * 3600, 5 * 3600, 2 * 3600, 3600] {
        let (node, dir) = gated("catchup-maxtipage");
        accept_all(&node, &Builder::of(&node).blocks(2, 600));
        let _peer = level_peer(&node);
        if age != MAX_TIP_AGE {
            node.set_max_tip_age(age);
        }
        let t = tip_time(&node);
        for delta in [5, 4, 3, 2, 1] {
            let why = node.behind(t + age + delta).expect("a tip older than the limit holds work back");
            assert!(why.contains("initial sync") && why.contains("old"), "{why}");
            assert!(node.initial_sync(t + age + delta).is_some());
            assert!(node.make_job(demo::MINER_LOCK, 0, t + age + delta).is_err());
        }
        assert_eq!(node.behind(t + age), None, "a tip exactly at the limit ends the initial sync (age {age})");
        assert!(node.make_job(demo::MINER_LOCK, 0, t + age).is_ok());
        drop(node);
        let _ = fs::remove_dir_all(dir);
    }
}

#[test]
fn leaving_the_initial_sync_is_latched() {
    let (node, dir) = gated("catchup-latch");
    let t = tip_time(&node);
    let (p2p, peer) = level_peer(&node);
    assert_eq!(node.initial_sync(t + 60), None);
    // The peer leaves: still out of the initial sync.
    drop((peer, p2p));
    assert!(wait_for(|| node.peer_count() == 0, 10));
    assert_eq!(node.initial_sync(t + 60), None);
    // A month without a block: still out of the initial sync, as Bitcoin Core's latch (a slow network keeps its miners).
    assert_eq!(node.behind(t + 30 * MAX_TIP_AGE), None);
    assert!(node.make_job(demo::MINER_LOCK, 0, t + 30 * MAX_TIP_AGE).is_ok());
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_fresh_node_long_after_launch_gives_no_work_at_genesis() {
    // The failure this gate prevents: an empty data directory, days after the genesis block. Not exempt at height 0.
    let (node, dir) = gated("catchup-genesis");
    let later = tip_time(&node) + 3 * MAX_TIP_AGE;
    for _ in 0..3 {
        assert!(node.behind(later).is_some(), "still held: nothing was caught up");
        assert!(node.make_job(demo::MINER_LOCK, 0, later).is_err());
        assert!(node.current_job(demo::MINER_LOCK, 0, later).is_err());
    }
    // At launch the genesis block is recent: a new network starts mining once its nodes are connected.
    let (fresh, dir2) = gated("catchup-launch");
    let _peer = level_peer(&fresh);
    assert_eq!(fresh.behind(tip_time(&fresh) + 60), None);
    drop(node);
    drop(fresh);
    let _ = fs::remove_dir_all(dir);
    let _ = fs::remove_dir_all(dir2);
}

#[test]
fn the_sync_height_is_the_one_a_majority_of_peers_show() {
    let (node, dir) = gated("catchup-majority");
    let t = tip_time(&node);
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    // One peer: its height is the majority. 50 blocks ahead holds work back.
    let liar = wire::connect(&node, p2p.addr, 1, 50);
    assert!(wait_for(|| node.behind(t + 60).is_some_and(|w| w.contains("most peers show 50")), 10));
    // Two more peers at the node's own height: one peer showing more than the rest no longer counts.
    let honest_a = wire::connect(&node, p2p.addr, 1, 0);
    let honest_b = wire::connect(&node, p2p.addr, 1, 0);
    assert!(wait_for(|| node.peer_count() == 3, 10));
    assert!(wait_for(|| node.behind(t + 60).is_none(), 10), "one peer of three cannot hold the node");
    drop((liar, honest_a, honest_b, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_majority_of_peers_ahead_holds_and_one_block_ahead_does_not() {
    let (node, dir) = gated("catchup-majority-ahead");
    node.set_sync_settle(Duration::from_secs(5)); // all three peers answer within it
    let t = tip_time(&node);
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    // Two of three peers two blocks ahead: held.
    let a = wire::connect(&node, p2p.addr, 1, 2);
    let b = wire::connect(&node, p2p.addr, 1, 2);
    let c = wire::connect(&node, p2p.addr, 1, 0);
    assert!(wait_for(|| node.peer_count() == 3, 10));
    assert!(wait_for(|| node.behind(t + 60).is_some(), 10), "most peers two blocks ahead hold work back");
    drop((a, b));
    // Now the peers are at most one block ahead (one may be in flight): released.
    let d = wire::connect(&node, p2p.addr, 1, 1);
    assert!(wait_for(|| node.peer_count() == 2, 10));
    assert!(wait_for(|| node.behind(t + 60).is_none(), 10), "a peer one block ahead does not hold work back");
    drop((c, d, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_synced_node_is_never_held_by_peers_ahead() {
    // A legitimately ahead peer (it just found blocks, or a branch of its own) never stops a node that has caught up:
    // only the reorg rules decide between branches.
    let (node, dir) = gated("catchup-synced");
    let t = tip_time(&node);
    let (p2p, level) = level_peer(&node);
    assert_eq!(node.behind(t + 60), None, "caught up: a recent tip and a peer at the same height");
    let far = wire::connect(&node, p2p.addr, 1, 10_000);
    let far2 = wire::connect(&node, p2p.addr, 1, 10_000);
    assert!(wait_for(|| node.peer_count() == 3, 10));
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(node.behind(t + 60), None);
    assert!(node.make_job(demo::MINER_LOCK, 0, t + 60).is_ok());
    drop((far, far2, level, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_syncing_node_gives_work_only_once_it_reached_its_peers() {
    // A holds 30 blocks; B is empty with the gate on. B learns height 30 from a peer, is held, syncs from A, and gives
    // work again only once at A's height, on A's chain.
    let (dir_a, dir_b) = (temp_dir("catchup-sync-a"), temp_dir("catchup-sync-b"));
    let a = open(&dir_a);
    accept_all(&a, &Builder::of(&a).blocks(30, 600));
    let (b, t) = (open(&dir_b), tip_time(&a));
    b.set_catchup_gate(true);
    b.set_sync_settle(SETTLE);
    let p2p_b = b.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let watcher = wire::connect(&b, p2p_b.addr, 1, 30);
    assert!(wait_for(|| b.behind(t + 60).is_some(), 10), "B is held before it downloads anything");
    let p2p_a = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(p2p_a.addr).expect("B dials A");
    assert!(wait_for(|| b.height() == 30, 90), "B synced A's chain");
    assert_eq!(b.tip_id(), a.tip_id());
    assert!(wait_for(|| b.behind(t + 60).is_none(), 10), "caught up: work again");
    assert!(b.make_job(demo::MINER_LOCK, 0, t + 60).is_ok());
    drop((watcher, p2p_a, p2p_b));
    drop(a);
    drop(b);
    for d in [dir_a, dir_b] {
        let _ = fs::remove_dir_all(d);
    }
}

#[test]
fn miners_get_a_stop_and_no_job_during_the_sync_and_work_once_it_ends() {
    let (node, dir) = gated("catchup-miners");
    node.set_catchup_gate(false);
    let (work, mut miner) = miner_of(&node);
    assert!(frames_within(&mut miner, Duration::from_secs(5)).contains(&MSG_JOB), "work with the gate off");
    // The gate on, the genesis tip days old (real time): the miner is told to stop and gets no job, its session open.
    node.set_catchup_gate(true);
    node.refresh_miner_jobs(now() + JOB_REFRESH_SECS);
    let frames = frames_within(&mut miner, Duration::from_secs(3));
    assert!(frames.contains(&MSG_STOP), "the miner stops the job it holds: {frames:?}");
    assert!(!frames.contains(&MSG_JOB), "and gets no new one: {frames:?}");
    node.refresh_miner_jobs(now() + 2 * JOB_REFRESH_SECS);
    assert!(!frames_within(&mut miner, Duration::from_secs(2)).contains(&MSG_JOB), "still none at the next refresh");
    assert_eq!(node.miner_count(), 1, "the session stays open");
    // A peer at the node's height, then a recent block: the initial sync ends and the push for the new tip brings the
    // miner work again.
    let _peer = level_peer(&node);
    let gap = now() - tip_time(&node) - 30;
    let recent = Builder::of(&node).next(gap);
    node.accept_block(recent).expect("a recent block");
    assert!(frames_within(&mut miner, Duration::from_secs(5)).contains(&MSG_JOB), "work after the sync");
    drop(work);
    drop(miner);
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_mainnet_node_without_a_peer_gives_no_work() {
    let dir = temp_dir("catchup-mainnet");
    let mut network = test_network();
    network.name = "mainnet";
    let node = open_with(&dir, network, false);
    node.set_catchup_gate(true);
    node.set_sync_settle(SETTLE);
    let t = tip_time(&node);
    let why = node.behind(t + 60).expect("not connected");
    assert!(why.contains("not connected"), "{why}");
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let peer = wire::connect(&node, p2p.addr, 1, 0);
    assert!(wait_for(|| node.behind(t + 60).is_none(), 10), "one peer at the same height: work");
    drop(peer);
    assert!(wait_for(|| node.peer_count() == 0, 10));
    assert!(node.behind(t + 60).unwrap().contains("not connected"), "the peer rule holds after the sync too");
    drop(p2p);
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn peers_on_a_branch_the_node_never_follows_keep_it_syncing_until_released() {
    // Gaming and risk: most peers show a height on a branch the node does not follow (more blocks and less work, or one
    // it refused). The node stays in its initial sync and says why; it never mines on a guess. The operator releases it
    // (`--mine-while-behind`).
    let (node, dir) = gated("catchup-stuck");
    let t = tip_time(&node);
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let a = wire::connect(&node, p2p.addr, 1, 500);
    let b = wire::connect(&node, p2p.addr, 1, 500);
    assert!(wait_for(|| node.peer_count() == 2, 10));
    std::thread::sleep(Duration::from_secs(2));
    let why = node.behind(t + 60).expect("held while most peers show more");
    assert!(why.contains("most peers show 500"), "{why}");
    node.set_catchup_gate(false);
    assert_eq!(node.behind(t + 60), None, "--mine-while-behind releases it");
    drop((a, b, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_node_with_a_recent_tip_waits_for_a_peer_before_it_leaves_the_sync() {
    // Critical: right after a restart no peer has answered yet, so none shows a height above the node's. A node that
    // restarted behind would leave its initial sync in its first second and mine on its old tip. It waits for a peer.
    let (node, dir) = gated("catchup-wait-peer");
    let t = tip_time(&node);
    for _ in 0..3 {
        let why = node.behind(t + 60).expect("no peer yet: still syncing");
        assert!(why.contains("waiting for a peer"), "{why}");
    }
    // The first peer shows 40 blocks more: still syncing, now for the height.
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let ahead = wire::connect(&node, p2p.addr, 1, 40);
    assert!(wait_for(|| node.behind(t + 60).is_some_and(|w| w.contains("most peers show 40")), 10));
    drop((ahead, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_lagging_first_peer_cannot_end_the_sync_before_the_others_answer() {
    // Critical: the first peer to answer is level with the node (itself lagging, or new); the peers that are ahead
    // answer a moment later. The node waits for them before it may leave, so it never latches on the first answer.
    let (node, dir) = gated("catchup-settle");
    node.set_sync_settle(Duration::from_secs(3));
    let t = tip_time(&node);
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let lagging = wire::connect(&node, p2p.addr, 1, 0);
    assert!(wait_for(|| node.peer_count() == 1, 10));
    std::thread::sleep(Duration::from_millis(200));
    let why = node.behind(t + 60).expect("still waiting for the other peers");
    assert!(why.contains("waiting") && why.contains("other peers"), "{why}");
    let a = wire::connect(&node, p2p.addr, 1, 40);
    let b = wire::connect(&node, p2p.addr, 1, 40);
    assert!(wait_for(|| node.peer_count() == 3, 10));
    std::thread::sleep(Duration::from_secs(4)); // past the wait
    let why = node.behind(t + 60).expect("most peers are 40 blocks ahead");
    assert!(why.contains("most peers show 40"), "{why}");
    drop((lagging, a, b, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn peers_below_the_node_do_not_lower_its_sync_height() {
    // Peers that are syncing themselves (below the node) say nothing about whether it is behind: one peer ahead with
    // three lagging ones still holds the node; with every peer below it, it has nothing to wait for.
    let (node, dir) = gated("catchup-below");
    accept_all(&node, &Builder::of(&node).blocks(5, 600));
    let t = tip_time(&node);
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let low: Vec<TcpStream> = (0..3).map(|_| wire::connect(&node, p2p.addr, 1, 1)).collect();
    let ahead = wire::connect(&node, p2p.addr, 1, 40);
    assert!(wait_for(|| node.peer_count() == 4, 10));
    std::thread::sleep(SETTLE + Duration::from_millis(500));
    let why = node.behind(t + 60).expect("the one peer at or above the node shows 40");
    assert!(why.contains("most peers show 40"), "{why}");
    drop(ahead);
    assert!(wait_for(|| node.peer_count() == 3, 10));
    assert!(wait_for(|| node.behind(t + 60).is_none(), 10), "every peer below the node: synced");
    drop((low, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn peers_announcing_impossible_heights_cannot_hold_the_node() {
    // Gaming: three distinct peers announce a height the chain cannot have reached yet (far past the schedule bound);
    // counted, they would be the majority and hold a new node in its initial sync, with no mining work, for as long
    // as they stay connected. Heights past the bound are not counted, so the one honest peer level with the node
    // decides. A plausible height from the same peers still holds it (the safe side while really behind).
    let (node, dir) = gated("catchup-impossible");
    accept_all(&node, &Builder::of(&node).blocks(5, 600));
    let t = tip_time(&node);
    let cap = node.schedule_cap();
    assert!(cap < 4_000_000_000, "the bound is far below the claim");
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let liars: Vec<TcpStream> = (0..3).map(|_| wire::connect(&node, p2p.addr, 1, 4_000_000_000)).collect();
    let honest = wire::connect(&node, p2p.addr, 1, 5);
    assert!(wait_for(|| node.peer_count() == 4, 10));
    std::thread::sleep(SETTLE + Duration::from_millis(500));
    assert_eq!(node.behind(t + 60), None, "impossible heights are not counted: released");
    drop((liars, honest, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);

    let (node, dir) = gated("catchup-plausible");
    accept_all(&node, &Builder::of(&node).blocks(5, 600));
    let t = tip_time(&node);
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let ahead: Vec<TcpStream> = (0..3).map(|_| wire::connect(&node, p2p.addr, 1, 30)).collect();
    let level = wire::connect(&node, p2p.addr, 1, 5);
    assert!(wait_for(|| node.peer_count() == 4, 10));
    std::thread::sleep(SETTLE + Duration::from_millis(500));
    let why = node.behind(t + 60).expect("three of four distinct peers 25 blocks ahead: held");
    assert!(why.contains("most peers show 30"), "{why}");
    drop((ahead, level, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn one_node_connected_twice_counts_once() {
    // The case seen on the testnet: at 157, one full peer at 163 and the same ledger node twice at 158 (an inbound and
    // an outbound session). Counted per session, 158 had the majority and the node left its initial sync six blocks
    // early; counted per node, the two distinct peers disagree and both must be reached.
    let (node, dir) = gated("catchup-twice");
    accept_all(&node, &Builder::of(&node).blocks(5, 600));
    let t = tip_time(&node);
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let full = wire::connect(&node, p2p.addr, 1, 11);
    let ledger_in = wire::connect_as(&node, p2p.addr, 0, 6, 0x1ED6_E700);
    let ledger_out = wire::connect_as(&node, p2p.addr, 0, 6, 0x1ED6_E700);
    assert!(wait_for(|| node.peer_count() == 3, 10));
    std::thread::sleep(SETTLE + Duration::from_millis(500));
    let why = node.behind(t + 60).expect("two distinct peers, one 6 blocks ahead: held");
    assert!(why.contains("most peers show 11"), "{why}");
    drop((full, ledger_in, ledger_out, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn with_two_distinct_peers_both_must_be_reached() {
    let (node, dir) = gated("catchup-two");
    let t = tip_time(&node);
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let level = wire::connect(&node, p2p.addr, 1, 0);
    let ahead = wire::connect(&node, p2p.addr, 1, 9);
    assert!(wait_for(|| node.peer_count() == 2, 10));
    std::thread::sleep(SETTLE + Duration::from_millis(500));
    let why = node.behind(t + 60).expect("one of two peers is ahead: held (the safe side)");
    assert!(why.contains("most peers show 9"), "{why}");
    // A third peer level with the node: now more than half are reached, and one peer ahead no longer holds it.
    let level2 = wire::connect(&node, p2p.addr, 1, 0);
    assert!(wait_for(|| node.peer_count() == 3, 10));
    assert!(wait_for(|| node.behind(t + 60).is_none(), 10), "two of three peers reached: released");
    drop((level, ahead, level2, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_node_counted_once_keeps_its_highest_height() {
    // The same node on two sessions reporting different heights (one session saw a newer block): it counts once, at
    // the higher one, so a stale session cannot lower the sync height.
    let (node, dir) = gated("catchup-once-highest");
    let t = tip_time(&node);
    let p2p = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let old = wire::connect_as(&node, p2p.addr, 1, 0, 0xA11CE);
    let new = wire::connect_as(&node, p2p.addr, 1, 20, 0xA11CE);
    assert!(wait_for(|| node.peer_count() == 2, 10));
    std::thread::sleep(SETTLE + Duration::from_millis(500));
    let why = node.behind(t + 60).expect("the one node shows 20: held");
    assert!(why.contains("most peers show 20"), "{why}");
    drop((old, new, p2p));
    drop(node);
    let _ = fs::remove_dir_all(dir);
}
