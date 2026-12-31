//! The node under the minimum share list (the consensus rules, the node rules): a job never lists fewer shares than
//! the minimum; a tip whose round lacks shares gives share-only sibling jobs (no sibling blocks to be orphaned); an
//! equal-work sibling never replaces the tip, whether its round is short or not.

mod common;

use std::fs;
use std::time::{Duration, Instant};

use common::{Builder, open_with, temp_dir, test_network};
use nb_chain::{Block, demo};
use nb_node::Node;
use nb_node::node::now;

/// The test network with the rule on and a ratio of 40 (a full round needs 20 shares).
fn net() -> nb_node::NetworkParams {
    let mut n = test_network();
    n.chain.share_ratio = [40, 20];
    n.chain.min_shares_from = Some(3);
    n
}

/// A node and a builder that share `n` blocks, each listing 40 shares of its parent's round, the newest blocks dated
/// so the tip is recent (its round 600 s long).
fn setup(tag: &str, n: usize) -> (Node, Builder, std::path::PathBuf, Vec<Block>) {
    let dir = temp_dir(tag);
    let node = open_with(&dir, net(), false);
    let mut b = Builder::with(net());
    b.shares = 40;
    let start = now().saturating_sub(600 * n as u64 + 60);
    let mut blocks = Vec::new();
    for i in 0..n {
        let gap = if i == 0 { start.saturating_sub(b.state.tip_time()).max(1) } else { 600 };
        blocks.push(b.next(gap));
    }
    for blk in &blocks {
        node.accept_block(blk.clone()).expect("accept");
    }
    (node, b, dir, blocks)
}

#[test]
fn a_job_never_lists_fewer_than_the_minimum() {
    let (node, b, dir, blocks) = setup("min-job", 6);
    let tip = blocks.last().unwrap();
    let t = now();
    let min = node.min_shares_next(t);
    assert_eq!(min.kmin, 20, "a full 600 s round");
    assert_eq!(node.round_held(), 0, "the node has none of the tip's round yet");
    // No shares of the round: the job is on a sibling of the tip, with the tip's own list.
    let id = node.make_job(demo::MINER_LOCK, 0, t).expect("a sibling job");
    let (parent, height, listed) = node.job_summary(id).unwrap();
    assert_eq!((parent, height, listed), (tip.header.parent, node.height(), tip.shares.len()), "sibling of the tip");
    assert_eq!(node.job_is_share_only(id), Some(true), "a sibling job finds shares, never a block");
    // The round's shares arrive: a job on the tip that lists at least the minimum (once its commitment is ready).
    node.accept_peer_shares(tip.header.parent, &b.pending, None, None).expect("shares of the round");
    assert!(node.round_held() >= 20);
    let deadline = Instant::now() + Duration::from_secs(60);
    let id = loop {
        match node.make_job(demo::MINER_LOCK, 0, now()) {
            Ok(id) if node.job_summary(id).unwrap().0 == tip.id() => break id,
            Ok(_) | Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(200)),
            other => panic!("no job on the tip: {other:?}"),
        }
    };
    let (parent, _, listed) = node.job_summary(id).unwrap();
    assert_eq!(parent, tip.id());
    assert!(listed >= 20, "{listed} listed: at least the minimum");
    assert_eq!(node.job_is_share_only(id), Some(false), "a job on the tip can find a block");
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn an_equal_work_sibling_never_replaces_the_tip_dead_or_live() {
    // Dead tip (the node holds none of its round): the sibling stays a side block. The round fills through share-only
    // sibling jobs; a sibling block replacing the tip only made the round later (a larger minimum) and was orphaned.
    let (node, _, dir, blocks) = setup("min-dead", 6);
    let (tip, below) = blocks.split_last().unwrap();
    let mut alt = Builder::with_on(net(), below);
    let (sibling, _) = demo::mine(&alt.state, 0, vec![], tip.shares.clone(), 700, 0);
    alt.state.connect_block(&sibling).expect("the sibling is valid");
    node.accept_block(sibling.clone()).expect("accept the sibling");
    assert_eq!(node.tip_id(), tip.id(), "a dead tip keeps its place on equal work (first seen)");
    drop(node);
    let _ = fs::remove_dir_all(dir);

    // Live tip: the same.
    let (node, b, dir, blocks) = setup("min-live", 6);
    let (tip, below) = blocks.split_last().unwrap();
    node.accept_peer_shares(tip.header.parent, &b.pending, None, None).expect("shares of the round");
    let alt = Builder::with_on(net(), below);
    let (sibling, _) = demo::mine(&alt.state, 0, vec![], tip.shares.clone(), 700, 0);
    node.accept_block(sibling).expect("accept the sibling");
    assert_eq!(node.tip_id(), tip.id(), "a live tip keeps its place on equal work");
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn held_shares_survive_a_restart_and_a_covering_commitment_gives_a_job_at_once() {
    let (node, b, dir, blocks) = setup("min-held", 6);
    let tip = blocks.last().unwrap().clone();
    // Part of the round arrives (more than the minimum of 20): its commitment is computed and a job lists it.
    let (first, rest) = b.pending.split_at(25);
    node.accept_peer_shares(tip.header.parent, first, None, None).expect("shares of the round");
    let deadline = Instant::now() + Duration::from_secs(60);
    let listed = loop {
        match node.make_job(demo::MINER_LOCK, 0, now()) {
            Ok(id) if node.job_summary(id).unwrap().0 == tip.id() => break node.job_summary(id).unwrap().2,
            Ok(_) | Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(200)),
            other => panic!("no job on the tip: {other:?}"),
        }
    };
    assert_eq!(listed, 25);
    // More shares arrive: the next job comes at once, listing the 25 its commitment covers (the full list's commitment
    // follows); before, the miners waited for the new commitment, which further shares could outrun again.
    node.accept_peer_shares(tip.header.parent, rest, None, None).expect("more shares of the round");
    let id = node.make_job(demo::MINER_LOCK, 0, now()).expect("a job at once, on the covering commitment");
    let (parent, _, listed) = node.job_summary(id).unwrap();
    assert_eq!((parent, listed), (tip.id(), 25));

    // A restart keeps the held records (`rounds.dat`): the next block need not wait for the round to fill again.
    let held = node.round_held();
    assert!(held >= 40);
    node.save_rounds();
    drop(node);
    let node = open_with(&dir, net(), false);
    assert_eq!(node.round_held(), 0, "not read back yet");
    assert!(node.restore_rounds() >= held);
    assert_eq!(node.round_held(), held, "every held record of the tip's round is back");
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

/// Waits up to 60 s for a job on the tip `tip` and returns how many shares it lists.
fn job_on(node: &Node, tip: [u8; 32]) -> usize {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match node.make_job(demo::MINER_LOCK, 0, now()) {
            Ok(id) if node.job_summary(id).unwrap().0 == tip => return node.job_summary(id).unwrap().2,
            Ok(_) | Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(100)),
            other => panic!("the chain stalled: no job on the tip after 60 s ({other:?})"),
        }
    }
}

#[test]
fn a_commitment_for_a_tip_that_moved_never_stalls_the_next_jobs() {
    // The commitment of the tip's list is computed off the lock; the tip moves while it runs (a block from a peer). The
    // old one is cancelled and the new tip's comes at once: before, the worker kept computing for the old tip (16
    // minutes on a CPU) and every job on the new tip waited for it.
    let (node, mut b, dir, blocks) = setup("min-moved", 6);
    let tip = blocks.last().unwrap().clone();
    node.accept_peer_shares(tip.header.parent, &b.pending, None, None).expect("shares of the round");
    // Asked for, not waited for: the commitment of the 40 shares starts.
    let _ = node.make_job(demo::MINER_LOCK, 0, now());
    // The next block arrives meanwhile, three times in a row, each with its round's shares.
    let mut last = tip.id();
    let mut parent = tip.header.parent;
    // 130 s apart (rounds above the short-round cut; three of them stay within the 600 s future limit).
    for _ in 0..3 {
        let next = b.next(130);
        node.accept_block(next.clone()).expect("the next block");
        let _ = node.make_job(demo::MINER_LOCK, 0, now());
        (parent, last) = (next.header.parent, next.id());
    }
    node.accept_peer_shares(parent, &b.pending, None, None).expect("shares of the new round");
    assert_eq!(node.tip_id(), last);
    let min = node.min_shares_next(now()).kmin;
    assert!(min > 0, "the rule applies to the next block");
    assert!(job_on(&node, last) >= min, "a job on the newest tip, listing at least the minimum");
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn records_of_rounds_that_are_not_current_are_not_read_back() {
    // A rounds.dat from an older tip (or another branch) brings nothing back: its records could only be listed by a
    // block that cannot be built now.
    let (node, b, dir, blocks) = setup("min-stale-rounds", 6);
    let old_round = blocks[2].header.parent;
    nb_node::roundsfile::save(&dir, &[(old_round, b.pending.clone()), ([9u8; 32], b.pending.clone())]);
    assert_eq!(node.restore_rounds(), 0, "no current round in the file");
    assert_eq!(node.round_held(), 0);
    // A damaged file brings nothing back either (and does not stop the node).
    std::fs::write(dir.join("rounds.dat"), b"NBRND001 not a file").unwrap();
    assert_eq!(node.restore_rounds(), 0);
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn simulation_rounds_of_every_length_never_leave_the_node_without_a_valid_job() {
    // 24 rounds: short (exempt), full, long, late; the round's shares arrive after the block. Before they arrive the job
    // is share-only on a sibling (or a block job when the round is exempt); after, a job on the tip lists at least the
    // minimum. At no point is there no job.
    let spacings: [u64; 24] = [
        600, 130, 60, 600, 900, 30, 600, 240, 600, 610, 125, 600, 45, 600, 300, 600, 119, 600, 600, 200, 600, 70, 600,
        600,
    ];
    let total: u64 = spacings.iter().sum();
    let dir = temp_dir("min-sim");
    let node = open_with(&dir, net(), false);
    let mut b = Builder::with(net());
    b.shares = 40;
    // Start far enough back that every block stays within the future limit.
    let start = now().saturating_sub(total + 600 * 4 + 120);
    let mut first = Vec::new();
    for i in 0..4 {
        let gap = if i == 0 { start.saturating_sub(b.state.tip_time()).max(1) } else { 600 };
        first.push(b.next(gap));
    }
    for blk in &first {
        node.accept_block(blk.clone()).expect("accept");
    }
    for (k, gap) in spacings.iter().enumerate() {
        let blk = b.next(*gap);
        node.accept_block(blk.clone()).expect("each block is valid");
        let t = now();
        let min = node.min_shares_next(t);
        let id = node.make_job(demo::MINER_LOCK, 0, t).unwrap_or_else(|e| panic!("round {k}: no job at all: {e}"));
        if min.kmin > 0 {
            assert_eq!(node.job_is_share_only(id), Some(true), "round {k}: none of the round held: share-only sibling");
        }
        node.accept_peer_shares(blk.header.parent, &b.pending, None, None).expect("the round's shares");
        let listed = job_on(&node, blk.id());
        assert!(listed >= min.kmin, "round {k} (gap {gap} s): {listed} listed, minimum {}", min.kmin);
    }
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn eligible_child_before_periodic_refresh() {
    use nb_node::style::{ColorMode, Live, Log};
    use nb_work::frames::{Job, MSG_JOB};
    use std::{io::Read, net::TcpStream, sync::Arc};
    let (node, b, dir, blocks) = setup("eligible-child", 6);
    let tip = blocks.last().unwrap();
    let live = Live::new();
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node
        .start_work_service("127.0.0.1:0".parse().unwrap(), Arc::new(Log::new(live.clone(), ColorMode::Never)), live)
        .unwrap();
    let mut stream = TcpStream::connect(work.addr).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    fn read(s: &mut TcpStream) -> Job {
        loop {
            let mut len = [0; 4];
            s.read_exact(&mut len).unwrap();
            let mut msg = vec![0u8; u32::from_le_bytes(len) as usize];
            s.read_exact(&mut msg).unwrap();
            if std::env::var("NB_SHARE_HANDOFF").as_deref() == Ok("1") {
                assert_ne!(msg[0], nb_work::MSG_STOP, "valid sibling interrupted during preparation");
            }
            if msg[0] == MSG_JOB {
                return Job::decode(&msg[1..]).unwrap();
            }
        }
    }
    let initial = read(&mut stream);
    assert_eq!(initial.target, [0; 32]);
    let min = node.min_shares_next(now()).kmin;
    assert_eq!(min, 20);
    node.accept_peer_shares(tip.header.parent, &b.pending[..min - 1], None, None).unwrap();
    stream.set_read_timeout(Some(Duration::from_millis(650))).unwrap();
    assert!(stream.read(&mut [0; 1]).is_err());
    let start = Instant::now();
    node.accept_peer_shares(tip.header.parent, &b.pending[min - 1..min], None, None).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    if std::env::var("NB_SHARE_HANDOFF").as_deref() != Ok("1") {
        stream.set_read_timeout(Some(Duration::from_millis(650))).unwrap();
        assert!(stream.read(&mut [0; 1]).is_err());
        stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        node.refresh_miner_jobs(now() + nb_node::node::JOB_REFRESH_SECS);
    }
    let child = read(&mut stream);
    assert_eq!(child.parent, tip.id());
    assert_ne!(child.target, [0; 32]);
    assert!(node.job_summary(child.id).unwrap().2 >= min);
    eprintln!("eligible to job {} ms", start.elapsed().as_millis());
    stream.set_read_timeout(Some(Duration::from_millis(650))).unwrap();
    assert!(stream.read(&mut [0; 1]).is_err());
    drop((stream, work, node));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn handoff_requires_a_live_share_job_and_exact_tip() {
    let (_, mut b, dir, blocks) = setup("handoff-guards", 6);
    let tip = blocks.last().unwrap();
    let t = now();
    let mempool = nb_work::Mempool::new();
    let mut work = nb_work::Work::new();
    work.inline_commit = Some(0);
    let id = work.make_job(&b.state, &mempool, demo::MINER_LOCK, 0, t).unwrap();
    let job = &work.job(id).unwrap().job;
    assert_eq!(job.target, [0; 32]);
    let expiry = job.expiry;
    let reserve = nb_node::node::JOB_REFRESH_SECS;
    work.add_records(&b.state.params, tip.header.parent, &b.pending[..19]);
    assert!(!work.request_share_handoff(&b.state, t, reserve));
    work.add_records(&b.state.params, tip.header.parent, &b.pending[19..20]);
    assert!(!work.request_share_handoff(&b.state, expiry, reserve));
    assert!(!work.request_share_handoff(&b.state, expiry - reserve, reserve));
    let mut alt = Builder::with_on(net(), &blocks[..5]);
    let (other, _) = demo::mine(&alt.state, 0, vec![], tip.shares.clone(), 700, 0);
    alt.state.connect_block(&other).unwrap();
    assert_ne!(alt.state.tip_id(), b.state.tip_id());
    assert!(!work.request_share_handoff(&alt.state, t, reserve));
    assert!(work.take_wanted().is_none());
    assert!(work.request_share_handoff(&b.state, t, reserve));
    let (on, records) = work.take_wanted().unwrap();
    assert_eq!((on, records.len()), (tip.id(), 20));
    assert!(!work.request_share_handoff(&b.state, t, reserve));
    assert_eq!(work.job(id).unwrap().job.expiry, expiry);
    assert_eq!(work.job(id).unwrap().job.target, [0; 32]);
    b.next(600);
    assert!(!work.request_share_handoff(&b.state, t, reserve));
    work.forget(id);
    assert!(!work.request_share_handoff(&alt.state, t, reserve));
    let _ = fs::remove_dir_all(dir);
}
