// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Work service job push: when the best block changes, every connected miner receives a fresh job (and the model when
//! its weights changed), whether the block came from a peer or from the miner's own submission.

mod common;

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use common::{Builder, open, temp_dir, wait_for};
use nb_chain::demo;
use nb_node::style::{ColorMode, Live, Log};
use nb_work::frames::{
    FrameOut, Job, MSG_BIND_BEGIN, MSG_DELTA_BEGIN, MSG_JOB, MSG_MODEL_BEGIN, MSG_NEED, MSG_RESULT, ModelChannel,
    ResultMsg, SEED_MODEL, Submit, Taken, parse_frame, ref_frame,
};

/// Reads one work-service frame off the miner socket. The buffer must live
/// across calls: a read may deliver more than one frame.
fn read_frame(stream: &mut TcpStream, buf: &mut Vec<u8>) -> (u8, Vec<u8>) {
    let mut tmp = [0u8; 4096];
    loop {
        match parse_frame(buf) {
            Ok(FrameOut::Message { msg_type, payload, consumed }) => {
                let payload = payload.to_vec();
                buf.drain(..consumed);
                return (msg_type, payload);
            }
            Ok(FrameOut::Need(_)) => {
                let n = stream.read(&mut tmp).expect("read a work-service frame");
                assert!(n > 0, "the work service closed the socket");
                buf.extend_from_slice(&tmp[..n]);
            }
            Err(e) => panic!("bad frame: {e}"),
        }
    }
}

/// How the model of a job arrived: not at all (held), whole, or as the coded update of a step; and the bytes of the
/// model frames and of the bound-sum frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Arrived {
    how: Option<u8>,
    model_bytes: usize,
    bind_bytes: usize,
}

thread_local! {
    /// The miner's models and sums across jobs (a coded update applies to the model held from an earlier job).
    static CHANNEL: std::cell::RefCell<ModelChannel> = std::cell::RefCell::new(ModelChannel::default());
}

/// The next job and how its model came (`MSG_MODEL_BEGIN` whole, `MSG_DELTA_BEGIN` stepped, `None` held); the model
/// and sum held afterwards are checked against the job's weights id and bind root.
fn read_job_arrived(stream: &mut TcpStream, buf: &mut Vec<u8>) -> (Job, Arrived) {
    let mut a = Arrived::default();
    let mut kind = 0u8;
    loop {
        let (msg_type, payload) = read_frame(stream, buf);
        if ModelChannel::carries(msg_type) {
            if matches!(msg_type, MSG_MODEL_BEGIN | MSG_DELTA_BEGIN | MSG_BIND_BEGIN) {
                kind = msg_type;
                if msg_type != MSG_BIND_BEGIN {
                    a.how = Some(msg_type);
                }
            }
            if kind == MSG_BIND_BEGIN {
                a.bind_bytes += 5 + payload.len()
            } else {
                a.model_bytes += 5 + payload.len()
            }
            let taken = CHANNEL.with(|c| c.borrow_mut().take(msg_type, &payload)).expect("a model-channel frame");
            assert!(!matches!(taken, Taken::DeltaUnusable { .. }), "a coded update that does not apply: {taken:?}");
            continue;
        }
        assert_eq!(msg_type, MSG_JOB, "unexpected frame type {msg_type} before a job");
        let job = Job::decode(&payload).expect("job decodes");
        CHANNEL.with(|c| {
            let c = c.borrow();
            assert!(c.model(&job.weights_id).is_some(), "the job's model is held");
            assert!(c.sum(&job.bind_root).is_some(), "the job's bound sum is held");
        });
        assert_eq!(job.aflags, 3, "VERIFY_BIND = 2 on regtest: both binding bits");
        return (job, a);
    }
}

/// The next job, and whether its model came with it (whole or stepped).
fn read_job_model(stream: &mut TcpStream, buf: &mut Vec<u8>) -> (Job, bool) {
    let (job, a) = read_job_arrived(stream, buf);
    (job, a.how.is_some())
}

fn read_job(stream: &mut TcpStream, buf: &mut Vec<u8>) -> Job {
    read_job_model(stream, buf).0
}

fn read_result(stream: &mut TcpStream, buf: &mut Vec<u8>) -> ResultMsg {
    let (msg_type, payload) = read_frame(stream, buf);
    assert_eq!(msg_type, MSG_RESULT, "expected a result frame");
    ResultMsg::decode(&payload).expect("result decodes")
}

// A miner that submitted nothing still gets a job on the new tip after a
// block arrives over the peer network.
#[test]
fn a_relayed_block_pushes_a_job_to_the_connected_miner() {
    let dir_a = temp_dir("work-a");
    let dir_b = temp_dir("work-b");
    let a = open(&dir_a);
    let b = open(&dir_b);

    // B holds block 1; the miner connects to A, which is still at the genesis block.
    let block = Builder::new().next(601);
    b.accept_block(block.clone()).expect("B connects its block");
    assert_eq!(b.height(), 1);
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    a.set_miner_lock(demo::MINER_LOCK);
    let work = a.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let mut miner = TcpStream::connect(work.addr).expect("miner dials the work service");
    miner.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut buf = Vec::new();
    let (first, model) = read_job_model(&mut miner, &mut buf);
    assert!(model, "a new session gets the model with its first job");
    assert_eq!(first.parent, a.tip_id());
    assert_eq!(first.height, 1);

    // A dials B and connects block 1; the next job reaches the miner
    // unsolicited and builds on it.
    let p2p = b.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    a.connect_peer(p2p.addr).expect("A dials B");
    assert!(wait_for(|| a.height() == 1 && a.tip_id() == block.id(), 15), "A did not sync the relayed block");
    let (second, model) = read_job_model(&mut miner, &mut buf);
    assert!(!model, "block 1 lists no share, so the model is unchanged and not sent again");
    assert_eq!(second.weights_id, first.weights_id);
    assert_eq!(second.parent, block.id(), "the fresh job follows the relayed block");
    assert_eq!(second.height, 2);
    assert_ne!(second.id, first.id, "the job must be a new one");
    assert_eq!(a.miner_count(), 1);

    drop(p2p);
    drop(work);
    drop(miner);
    drop(a);
    drop(b);
    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

// After a submission is connected, the miner receives the new job before the
// result frame, so it never mines on the old tip after "accepted".
#[test]
fn a_miners_own_submit_leaves_it_with_a_fresh_job() {
    let dir = temp_dir("work-submit");
    let node = open(&dir);
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let mut miner = TcpStream::connect(work.addr).expect("miner dials the work service");
    miner.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut buf = Vec::new();
    let first = read_job(&mut miner, &mut buf);

    let submit = Submit {
        id: first.id,
        extranonce: vec![0xAB; first.extranonce_size as usize],
        time: first.time_start,
        nonce: 7,
    };
    miner.write_all(&submit.encode()).expect("submit");
    // Connecting the block broadcasts the job; the result frame follows.
    let second = read_job(&mut miner, &mut buf);
    assert_eq!(second.parent, node.tip_id());
    assert_eq!(second.height, 2);
    assert_eq!(node.height(), 1);
    let result = read_result(&mut miner, &mut buf);
    assert!(result.accepted, "the submission must be accepted in this test");
    assert_eq!(result.code, 0);

    drop(work);
    drop(miner);
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// Every submission gets an answer, a malformed one included (code 1): a client matches the answers to its submissions
// in order, and one left unanswered would shift every later answer onto the wrong submission.
#[test]
fn a_malformed_submission_is_answered_and_the_next_answer_still_matches() {
    let dir = temp_dir("work-bad-submit");
    let node = open(&dir);
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let mut miner = TcpStream::connect(work.addr).expect("miner dials the work service");
    miner.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut buf = Vec::new();
    let first = read_job(&mut miner, &mut buf);
    // A flood of submit frames that are not submissions (every length from 0 to 24 bytes: a submission is at least 25): each is
    // answered, in order, and the session stays open.
    for len in 0..25usize {
        let junk: Vec<u8> = (0..len).map(|i| (i * 7 + len) as u8).collect();
        miner.write_all(&nb_work::frames::frame(nb_work::frames::MSG_SUBMIT, &junk)).expect("bad submit");
    }
    for len in 0..25 {
        let bad = read_result(&mut miner, &mut buf);
        assert_eq!((bad.accepted, bad.code), (false, 1), "malformed submission of {len} bytes answered");
    }
    // The next, valid submission gets its own answer (after the new job, as always).
    let submit = Submit {
        id: first.id,
        extranonce: vec![0xAB; first.extranonce_size as usize],
        time: first.time_start,
        nonce: 7,
    };
    miner.write_all(&submit.encode()).expect("submit");
    let _job = read_job(&mut miner, &mut buf);
    let good = read_result(&mut miner, &mut buf);
    assert!(good.accepted, "the valid submission's own answer");
    drop(work);
    drop(miner);
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// With no new block, the miner gets a fresh job on the same tip once JOB_REFRESH_SECS have passed.
#[test]
fn a_miner_gets_a_fresh_job_when_no_block_arrives() {
    let dir = temp_dir("work-refresh");
    let node = open(&dir);
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let mut miner = TcpStream::connect(work.addr).expect("miner dials the work service");
    let mut buf = Vec::new();
    miner.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let first = read_job(&mut miner, &mut buf);

    // Not due yet: nothing is sent.
    let now = nb_node::node::now();
    node.refresh_miner_jobs(now);
    miner.set_read_timeout(Some(Duration::from_millis(300))).unwrap();
    assert!(miner.read(&mut [0u8; 1]).is_err(), "no job before the refresh is due");

    miner.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    node.refresh_miner_jobs(now + nb_node::node::JOB_REFRESH_SECS);
    let second = read_job(&mut miner, &mut buf);
    assert_eq!(second.parent, first.parent, "same tip");
    assert_eq!(second.height, first.height);
    assert_ne!(second.id, first.id, "the job must be a new one");
    assert!(second.time_start > first.time_start, "a later time, so new nonces");

    drop(work);
    drop(miner);
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

// Without --miner-lock a node gives no work: a miner that connects is closed without a job, so no block can pay a
// lock that nobody chose.
#[test]
fn a_node_without_a_miner_lock_refuses_miners() {
    let dir = temp_dir("work-nolock");
    let node = open(&dir);
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let mut miner = TcpStream::connect(work.addr).expect("miner dials the work service");
    miner.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut buf = [0u8; 64];
    assert_eq!(miner.read(&mut buf).expect("the node closes the connection"), 0);
    assert_eq!(node.height(), 0);
    let _ = fs::remove_dir_all(&dir);
}

// a miner that holds the model before a step gets the step's coded update, not the whole model, and
// the bound sum packed; one that cannot apply an update asks for the whole model (MSG_NEED) and gets it.
#[test]
fn a_miner_that_holds_the_model_before_a_step_gets_only_its_coded_update() {
    let dir = temp_dir("work-delta");
    let a = open(&dir);
    let mut b = Builder::new();
    b.shares = 3;
    let blocks = b.blocks(4, 600);
    assert!(!blocks[1].shares.is_empty() && !blocks[2].shares.is_empty(), "the blocks list shares: the model steps");
    for blk in &blocks[..3] {
        a.accept_block(blk.clone()).expect("connects");
    }
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    a.set_miner_lock(demo::MINER_LOCK);
    let work = a.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let mut miner = TcpStream::connect(work.addr).expect("miner dials the work service");
    miner.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut buf = Vec::new();
    let (first, whole) = read_job_arrived(&mut miner, &mut buf);
    assert_eq!(whole.how, Some(MSG_MODEL_BEGIN), "a new session gets the whole model");
    assert!(whole.bind_bytes > 0, "and the bound sum");
    assert_eq!(first.height, 4);
    // Block 4 on block 3, which listed shares: the tip's model is block 3's model stepped.
    a.accept_block(blocks[3].clone()).expect("connects");
    let (second, step) = loop {
        let (j, arrived) = read_job_arrived(&mut miner, &mut buf);
        if j.height == 5 {
            break (j, arrived);
        }
    };
    assert_eq!(step.how, Some(MSG_DELTA_BEGIN), "the step's coded update, not the whole model: {step:?}");
    assert!(
        step.model_bytes * 4 < whole.model_bytes,
        "the coded update ({} bytes) is far smaller than the whole model ({} bytes)",
        step.model_bytes,
        whole.model_bytes
    );
    assert_ne!(second.weights_id, first.weights_id, "the model stepped");
    // The packed bound sum is smaller than its entries.
    let held = CHANNEL.with(|c| c.borrow().sum(&second.bind_root).expect("held"));
    assert!(held.leaves() > 0);
    assert!(
        step.bind_bytes < held.entries().len() * 4,
        "the bound sum is sent packed ({} bytes for {} bytes of entries)",
        step.bind_bytes,
        held.entries().len() * 4
    );
    // A miner that could not use the model asks for it whole, and gets it with its job.
    miner.write_all(&ref_frame(MSG_NEED, SEED_MODEL, &second.weights_id)).unwrap();
    let (again, resent) = read_job_arrived(&mut miner, &mut buf);
    assert_eq!(again.weights_id, second.weights_id);
    assert_eq!(resent.how, Some(MSG_MODEL_BEGIN), "MSG_NEED brings the whole model");
    drop(miner);
    drop(work);
    drop(a);
    let _ = fs::remove_dir_all(&dir);
}

// A miner speaking an older work protocol (before compressed model chunks and the verifier count) is refused at its
// Hello with the session closed, instead of failing later on a frame type it cannot read; a current miner gets jobs.
#[test]
fn a_miner_on_an_older_protocol_is_refused_and_a_current_one_is_served() {
    let dir = temp_dir("work-old-protocol");
    let node = open(&dir);
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let work = node.start_work_service("127.0.0.1:0".parse().unwrap(), log, live).expect("work service");
    let hello = |version: u16| {
        nb_work::frames::frame(
            nb_work::frames::MSG_HELLO,
            &nb_work::frames::Hello { version, name: "old".into(), lane: nb_work::frames::ANY_LANE }.encode(),
        )
    };
    let mut old = TcpStream::connect(work.addr).expect("dial");
    old.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    old.write_all(&hello(nb_work::frames::PROTOCOL_VERSION - 1)).unwrap();
    // The session ends: reads reach the end (after the first job pushed before the Hello was read, if any).
    let mut sink = [0u8; 1 << 16];
    let t = std::time::Instant::now();
    loop {
        match old.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(_) => assert!(t.elapsed() < Duration::from_secs(10), "the old miner's session stays open"),
        }
    }
    let mut current = TcpStream::connect(work.addr).expect("dial");
    current.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    current.write_all(&hello(nb_work::frames::PROTOCOL_VERSION)).unwrap();
    let mut buf = Vec::new();
    let job = read_job(&mut current, &mut buf);
    assert_eq!(job.parent, node.tip_id(), "a current miner gets its job");
    drop(work);
    drop(node);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn finder_split_and_refresh() {
    use nb_work::frames::{self, Hello};
    let dir = temp_dir("finder");
    let node = open(&dir);
    let live = Live::new();
    let log = Arc::new(Log::new(live.clone(), ColorMode::Never));
    node.set_miner_lock(demo::MINER_LOCK);
    let own = node.start_work_service("127.0.0.1:0".parse().unwrap(), log.clone(), live.clone()).unwrap();
    let guests = node.start_finder_service("127.0.0.1:0".parse().unwrap(), log, live).unwrap();
    let connect = |name: String| {
        let mut s = TcpStream::connect(guests.addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let hello = Hello { version: frames::PROTOCOL_VERSION, name, lane: nb_work::ANY_LANE };
        s.write_all(&frames::frame(frames::MSG_HELLO, &hello.encode())).unwrap();
        s
    };
    for bad in [
        "nb-miner-gpu 1.1.2".to_string(),
        "neu1qbad.rig".into(),
        "neu1q9g4z52329g4z52329g4z52329g4z52329g4z52329g4z52329g4qc8d3mx.rig".into(),
        format!("{}.", nb_chain::address::encode_address("neu", [8u8; 32])),
        format!("{}.bad.worker", nb_chain::address::encode_address("neu", [8u8; 32])),
        format!("{}.x", nb_chain::address::encode_address("tneu", [8u8; 32])),
    ] {
        let mut bad = connect(bad);
        assert_eq!(bad.read(&mut [0; 5]).unwrap(), 0);
    }
    let mut owner = TcpStream::connect(own.addr).unwrap();
    owner.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut ob = vec![];
    let mut oj = read_job(&mut owner, &mut ob);
    let guest = |k: u8| {
        let mut s = connect(format!("{}.rig", nb_chain::address::encode_address("neu", [k; 32])));
        s.write_all(&frames::frame(frames::MSG_URL_OK, &[])).unwrap();
        s.write_all(&frames::frame(nb_work::verify::MSG_VERIFY_OK, &[1])).unwrap();
        s
    };
    let mut a = guest(42);
    let mut ab = vec![];
    let mut aj = read_job(&mut a, &mut ab);
    let mut b = guest(43);
    let mut bb = vec![];
    let mut bj = read_job(&mut b, &mut bb);
    assert_ne!(aj.id, bj.id);
    a.write_all(&ref_frame(MSG_NEED, SEED_MODEL, &aj.weights_id)).unwrap();
    aj = read_job(&mut a, &mut ab);
    assert!(aj.coinbase_suffix.windows(32).any(|b| b == [42u8; 32]));
    let submit = |j: &Job| {
        Submit { id: j.id, extranonce: vec![0xAB; j.extranonce_size as usize], time: j.time_start, nonce: 7 }.encode()
    };
    assert_ne!(aj.id, bj.id);
    assert_ne!(aj.id, oj.id);
    a.write_all(&submit(&bj)).unwrap();
    assert!(!read_result(&mut a, &mut ab).accepted);
    for (index, key) in [[42u8; 32], [43u8; 32], demo::MINER_LOCK].into_iter().enumerate() {
        match index {
            0 => a.write_all(&submit(&aj)),
            1 => b.write_all(&submit(&bj)),
            _ => owner.write_all(&submit(&oj)),
        }
        .unwrap();
        oj = read_job(&mut owner, &mut ob);
        aj = read_job(&mut a, &mut ab);
        bj = read_job(&mut b, &mut bb);
        let r = match index {
            0 => read_result(&mut a, &mut ab),
            1 => read_result(&mut b, &mut bb),
            _ => read_result(&mut owner, &mut ob),
        };
        assert!(r.accepted);
        let block = node.block_at(index as u32 + 1).unwrap();
        assert_eq!(block.txs[0].outputs[0].lock_data, key);
        assert!(block.txs[0].outputs[0].amount > 0);
    }
    drop((a, b, owner, guests, own, node));
    let _ = fs::remove_dir_all(dir);
}
