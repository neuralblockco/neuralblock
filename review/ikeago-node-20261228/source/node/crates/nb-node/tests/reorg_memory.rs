//! What a full node keeps across reorganisations, and the miner work it refuses before any check (seen in testnet
//! runs: a reorganisation at heights 2 and 7, then the host memory ran out). A side state holds full models at S6 (about
//! 2 GB each with the bound sum), so their number must stay bounded however many reorganisations happen; the old tip
//! keeps its state, so a child of it needs no replay from the last checkpoint; and a miner's solution on a parent below
//! the tip's parent is refused without a check.

mod common;

use common::{Builder, extend, open, temp_dir};
use nb_chain::{Block, demo};
use nb_node::{BlockOutcome, Node};
use nb_work::frames::{FrameOut, Job, MSG_JOB, parse_frame};

/// `MAX_SIDE_MODELS` of the node.
const MAX_SIDE_STATES: usize = 4;

fn accept_all(node: &Node, blocks: &[Block]) -> BlockOutcome {
    let mut last = None;
    for b in blocks {
        last = Some(node.accept_block(b.clone()).expect("accept"));
    }
    last.expect("a block")
}

// Six reorganisations, each to a longer branch from block 1: the side states stay at most `MAX_SIDE_MODELS`, the old
// tip of each switch keeps its state, and a child of that old tip is accepted (as a side block) on it.
#[test]
fn side_states_stay_bounded_over_many_reorganisations() {
    let dir = temp_dir("reorg-memory");
    let main = Builder::new().blocks(3, 600);
    let node = open(&dir);
    accept_all(&node, &main);
    let mut old_chain = main.clone();
    for k in 1..=6u64 {
        let old_tip = node.tip_id();
        let branch = Builder::on(&main[..1]).blocks(2 + k as usize, 600 + k);
        let last = accept_all(&node, &branch);
        assert!(matches!(last, BlockOutcome::Reorged { .. } | BlockOutcome::Connected { .. }), "switch {k}: {last:?}");
        assert_eq!(node.tip_id(), branch.last().unwrap().id(), "switch {k}");
        let (count, kept) = node.side_states(&old_tip);
        assert!(count <= MAX_SIDE_STATES, "switch {k}: {count} side states");
        assert!(kept, "switch {k}: the old tip keeps its state");
        // A child of the old tip: less work, a side block, checked on the old tip's kept state.
        let child = Builder::on(&old_chain).next(700);
        assert!(matches!(node.accept_block(child), Ok(BlockOutcome::Side { .. })), "switch {k}: child of the old tip");
        assert!(node.side_states(&old_tip).0 <= MAX_SIDE_STATES);
        old_chain = [&main[..1], &branch[..]].concat();
    }
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The job `id` as a miner receives it (the last frame of its work frames).
fn job_of(node: &Node, id: u64) -> Job {
    let (frames, _) = node.work_frames(id, nb_node::miners::Have::default()).expect("the frames of the job");
    let mut at = 0;
    loop {
        let FrameOut::Message { msg_type, payload, consumed } = parse_frame(&frames[at..]).unwrap() else {
            panic!("incomplete frames")
        };
        at += consumed;
        if msg_type == MSG_JOB {
            return Job::decode(payload).unwrap();
        }
    }
}

// A solution on a job two blocks behind the tip is refused before any check (code 3, nothing kept); one on the tip's
// parent (a sibling of the tip, which may carry more share work) is still checked and kept as a side block.
#[test]
fn stale_solutions_below_the_tips_parent_are_refused_unchecked() {
    let dir = temp_dir("reorg-memory-stale");
    let node = open(&dir);
    accept_all(&node, &Builder::new().blocks(2, 600));
    let now = nb_node::node::now();

    let old = node.make_job(demo::MINER_LOCK, 0, now).expect("job");
    let old_job = job_of(&node, old);
    extend(&node, 2, 600);
    let before = node.side_states(&[0; 32]).0;
    let ex = vec![0u8; old_job.extranonce_size as usize];
    assert_eq!(node.accept_submit(old, &ex, old_job.time_start, 1), Err(3));
    assert_eq!(node.side_states(&[0; 32]).0, before, "the stale block was not checked or kept");
    assert_eq!(node.height(), 4);

    let sib = node.make_job(demo::MINER_LOCK, 0, now + 1).expect("job");
    let sib_job = job_of(&node, sib);
    extend(&node, 1, 600);
    let ex = vec![0u8; sib_job.extranonce_size as usize];
    assert_eq!(node.accept_submit(sib, &ex, sib_job.time_start, 1), Err(3), "a side block of equal work");
    assert_eq!(node.side_states(&[0; 32]).0, before + 1, "the sibling was checked and kept");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn work_socket_serializes_and_rechecks_winners() {
 let dir=temp_dir("serial");
 let n=open(&dir);
 let id=n.make_job(demo::MINER_LOCK,0,nb_node::node::now()).unwrap();
 let j=job_of(&n,id);
 let time=j.time_start;
 assert_eq!(n.submit_current_work(id,&[],time,1),Err(1));
 let sync=std::sync::Arc::new(std::sync::Barrier::new(6));
 let before=n.side_states(&[0;32]).0;
 let all:Vec<_>=(0..6).map(|i| {
    let node=n.clone();let wait=sync.clone();let e=vec![i;j.extranonce_size as usize];
    std::thread::spawn(move||{wait.wait();node.submit_current_work(id,&e,time,1)})
 }).collect();
 let results:Vec<_>=all.into_iter().map(|t|t.join().unwrap()).collect();
 assert_eq!(results.iter().filter(|v|**v==Ok(1)).count(),1);
 assert_eq!(results.iter().filter(|v|**v==Err(3)).count(),5);
 assert_eq!(n.side_states(&[0;32]).0,before);
 drop(n);let _=std::fs::remove_dir_all(dir);
}
