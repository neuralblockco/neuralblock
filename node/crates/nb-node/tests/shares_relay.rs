// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Two nodes, each with its own miner, with `verify_pow` enabled: the shares one miner finds reach the other node with
//! the `shares` message, and the next block lists the shares of both miners. The block of one node holds records of
//! headers that the other node's miner built, with another coinbase, and both nodes end on the same model.

mod common;

use std::path::Path;

use common::{temp_dir, wait_for};
use nb_block::Target;
use nb_chain::ShareRecord;
use nb_chain::block::share_root;
use nb_node::Node;
use nb_node::params::NetworkParams;
use nb_pow::neuralhash::bind::BoundSum;
use nb_pow::neuralhash::{Dataset, State};
use nb_work::frames::{
    BindAssembler, FrameOut, Job, MSG_BIND_BEGIN, MSG_BIND_CHUNK, MSG_BIND_END, MSG_JOB, MSG_MODEL_BEGIN,
    MSG_MODEL_CHUNK, MSG_MODEL_END, ModelAssembler, parse_frame,
};

/// The test network with a block target of 2^250 (about 1 attempt in 64 wins) and a share ratio of 16 (share target
/// 2^254, about 1 in 4; the cap is 20 records): some tickets miss, so the checks have something to refuse.
fn network() -> NetworkParams {
    let mut n = common::test_network();
    n.chain.anchor_bits = 0xE380_0000;
    n.chain.pow_limit_bits = 0xE380_0000;
    n.genesis.header.bits = 0xE380_0000;
    n.chain.share_ratio = [16, 16];
    n
}

fn open(dir: &Path) -> Node {
    common::open_with(dir, network(), true)
}

fn open_with(dir: &Path, verify_pow: bool) -> Node {
    common::open_with(dir, network(), verify_pow)
}

/// What a miner holds for a job: the model and the bound sum of its attempts (1.01 binding).
struct Mined {
    model: State,
    bsum: BoundSum,
}

/// The model, the bound sum and the job a miner receives for job `id`: the model frames, the bound-sum frames (none
/// for the empty sum), then the job frame.
fn work_of(node: &Node, id: u64) -> (Mined, Job) {
    let (frames, _) = node.work_frames(id, nb_node::miners::Have::default()).expect("the frames of the job");
    let mut asm = ModelAssembler::default();
    let mut basm = BindAssembler::default();
    let mut bsum = BoundSum::empty();
    let mut model = None;
    let mut at = 0;
    loop {
        let FrameOut::Message { msg_type, payload, consumed } = parse_frame(&frames[at..]).unwrap() else {
            panic!("incomplete frames")
        };
        at += consumed;
        match msg_type {
            MSG_MODEL_BEGIN => asm.begin(payload).unwrap(),
            MSG_MODEL_CHUNK => asm.chunk(payload).unwrap(),
            nb_work::frames::MSG_MODEL_ZCHUNK => asm.zchunk(payload).unwrap(),
            MSG_MODEL_END => model = Some(asm.end(payload).unwrap().1),
            MSG_BIND_BEGIN => basm.begin(payload).unwrap(),
            MSG_BIND_CHUNK => basm.chunk(payload).unwrap(),
            MSG_BIND_END => bsum = basm.end(payload).unwrap().1,
            MSG_JOB => {
                let job = Job::decode(payload).unwrap();
                assert_eq!(bsum.root(), job.bind_root, "the bound sum sent is the job's");
                let model = model.expect("a model before the job");
                return (Mined { model, bsum }, job);
            }
            other => panic!("frame {other}"),
        }
    }
}

fn ex0(job: &Job) -> Vec<u8> {
    vec![0u8; job.extranonce_size as usize]
}

/// The bound ticket: binding level from the job's `aflags`, on the job's bound sum.
fn ticket(m: &Mined, ds: &Dataset, job: &Job, nonce: u64) -> [u8; 32] {
    let level = match job.aflags & 3 {
        0 => 0,
        1 => 1,
        _ => 2,
    };
    let key = job.header(&ex0(job), job.time_start, nonce).attempt_key();
    m.model.attempt_bound(ds, &key, job.lane as usize, level, &m.bsum).ticket()
}

/// What a miner does with a job: the first `count` nonces whose ticket meets the share target, and the first nonce
/// that meets the block target.
fn scan(model: &Mined, job: &Job, ds: &Dataset, count: usize) -> (Vec<u64>, u64) {
    let (share, block) = (Target(job.share_target), Target(job.target));
    let (mut shares, mut winner) = (Vec::new(), None);
    for nonce in 0u64.. {
        let t = ticket(model, ds, job, nonce);
        if share.admits(&t) && shares.len() < count {
            shares.push(nonce);
        }
        if winner.is_none() && block.admits(&t) {
            winner = Some(nonce);
        }
        if shares.len() == count && winner.is_some() {
            break;
        }
    }
    (shares, winner.unwrap())
}

fn record_of(job: &Job, nonce: u64) -> ShareRecord {
    ShareRecord::of_header(&job.header(&ex0(job), job.time_start, nonce))
}

fn now() -> u64 {
    nb_node::node::now()
}

// The shares of node B's miner reach node A and are listed by the block A's miner finds; B accepts that block.
#[test]
fn the_block_of_one_node_lists_the_shares_that_the_miner_of_another_node_found() {
    let (dir_a, dir_b) = (temp_dir("relay-a"), temp_dir("relay-b"));
    let (a, b) = (open(&dir_a), open(&dir_b));
    let listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(listen.addr).expect("connect");
    assert!(
        wait_for(|| a.peer_info().iter().any(|p| p.handshake) && b.peer_info().iter().any(|p| p.handshake), 15),
        "no handshake"
    );
    let ds = a.network().chain.dataset(false, 1, 0, 1).clone();
    let start = a.model_root();

    // Two miners on the tip (the genesis block), with two coinbases.
    let (ja, jb) = (a.make_job([0x41; 32], 0, now()).unwrap(), b.make_job([0x42; 32], 0, now()).unwrap());
    let ((model_a, job_a), (model_b, job_b)) = (work_of(&a, ja), work_of(&b, jb));
    assert_eq!(job_a.parent, job_b.parent);
    assert_ne!(record_of(&job_a, 0).commit, record_of(&job_b, 0).commit, "two miners, two bodies");
    let (shares_a, winner_a) = scan(&model_a, &job_a, &ds, 6);
    let (shares_b, _) = scan(&model_b, &job_b, &ds, 6);

    // Each miner reports to its own node; the nodes relay to each other.
    let (ea, eb) = (ex0(&job_a), ex0(&job_b));
    for &n in &shares_a {
        assert_eq!(a.accept_share(ja, &ea, job_a.time_start, n), Ok(true));
    }
    assert_eq!(
        a.accept_share(ja, &ea, job_a.time_start, winner_a),
        Ok(!shares_a.contains(&winner_a)),
        "the winner is a share of its round"
    );
    for &n in &shares_b {
        assert_eq!(b.accept_share(jb, &eb, job_b.time_start, n), Ok(true));
    }
    assert_eq!(b.accept_share(jb, &eb, job_b.time_start, shares_b[0]), Ok(false), "a duplicate");
    // A nonce whose ticket is above the share target is refused, not trusted.
    let share = Target(job_b.share_target);
    let bad = (0u64..).find(|&n| !share.admits(&ticket(&model_b, &ds, &job_b, n))).unwrap();
    assert!(b.accept_share(jb, &eb, job_b.time_start, bad).is_err());

    // The records of both miners, in the key order of the round (parent: the genesis block).
    let key = |r: &ShareRecord| r.key(job_a.parent, job_a.bits);
    let mut expected: Vec<ShareRecord> = shares_a
        .iter()
        .map(|&n| record_of(&job_a, n))
        .chain([record_of(&job_a, winner_a)])
        .chain(shares_b.iter().map(|&n| record_of(&job_b, n)))
        .collect();
    expected.sort_by_key(key);
    expected.dedup();

    // A's miner finds block 1; B follows it.
    assert_eq!(a.accept_submit(ja, &ea, job_a.time_start, winner_a), Ok(1));
    assert!(wait_for(|| b.height() == 1 && b.tip_id() == a.tip_id(), 20), "B did not follow block 1");

    // The next job of each node lists the shares of both miners (the records of the round of block 1).
    let want = share_root(&expected);
    for node in [&a, &b] {
        let listed = wait_for(|| work_of(node, node.make_job([0x41; 32], 0, now()).unwrap()).1.share_root == want, 20);
        assert!(listed, "a node did not list the {} records of both miners", expected.len());
    }

    // A's miner finds block 2 with that list; B checks it with the real rules and ends on the same model.
    let job2 = a.make_job([0x41; 32], 0, now()).unwrap();
    let (model2, job_2) = work_of(&a, job2);
    let (_, winner2) = scan(&model2, &job_2, &ds, 0);
    assert_eq!(a.accept_submit(job2, &ex0(&job_2), job_2.time_start, winner2), Ok(2));
    assert!(wait_for(|| b.height() == 2 && b.tip_id() == a.tip_id(), 20), "B did not accept block 2");
    assert_eq!(a.block_at(2).unwrap().shares, expected, "the block lists the records of both miners");
    assert_eq!(a.model_root(), b.model_root(), "the same model");
    // Two-block delay: M(2) = M_next(1), and block 1 listed nothing; block 2's list steps M_next(2).
    assert_eq!(a.model_root(), start, "the model of block 2 is the genesis model");
    let (sa, sb) = (a.tip_state(), b.tip_state());
    assert_eq!((sa.next_root, sa.bind_next), (sb.next_root, sb.bind_next), "the same next model and bound sum");
    assert_ne!(sa.next_root, sa.model.weights_root(), "the shares move the next model");
    assert_ne!(sa.bind_next.root, [0; 32], "attempts on block 2 bind to the sum of its list");

    drop(listen);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// A peer that relays a record whose ticket is above the share target is banned, like a peer that sends a block with an
// invalid share. The record is not kept and not relayed.
#[test]
fn a_peer_that_relays_a_record_above_the_share_target_is_banned() {
    let (dir_a, dir_b) = (temp_dir("relay-ban-a"), temp_dir("relay-ban-b"));
    let a = open(&dir_a);
    let b = open_with(&dir_b, false); // B does not check what its miners report
    let listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(listen.addr).expect("connect");
    assert!(
        wait_for(|| a.peer_info().iter().any(|p| p.handshake) && b.peer_info().iter().any(|p| p.handshake), 15),
        "no handshake"
    );
    let ds = a.network().chain.dataset(false, 1, 0, 1).clone();

    let jb = b.make_job([0x42; 32], 0, now()).unwrap();
    let (model, job) = work_of(&b, jb);
    let share = Target(job.share_target);
    let bad = (0u64..).find(|&n| !share.admits(&ticket(&model, &ds, &job, n))).unwrap();
    assert_eq!(b.accept_share(jb, &ex0(&job), job.time_start, bad), Ok(true), "B keeps and relays what it was told");
    let loopback: std::net::IpAddr = "127.0.0.1".parse().unwrap();
    assert!(wait_for(|| a.is_banned(loopback), 15), "A did not ban the peer that relayed the record");
    assert!(wait_for(|| a.peer_count() == 0, 5), "A kept the session");
    // A kept nothing: its next job lists no record.
    let ja = a.make_job([0x41; 32], 0, now()).unwrap();
    assert_eq!(work_of(&a, ja).1.share_root, share_root(&[]));

    drop(listen);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}
