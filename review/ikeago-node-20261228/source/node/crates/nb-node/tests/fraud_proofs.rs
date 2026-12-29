// Compact fraud proofs (evidence kind 5, the node rules), attacked from every side: a forged block that a ledger
// node accepted below its sync point is proven bad by a full node's bundle and cut out of its chain; a fraud claim
// against an honest block, a bundle with weights of another state, a missing chunk proof or the wrong shape are all
// refused (the sender is banned); pieces nobody asked for, from another peer, or past the size cap are ignored; kind-2
// evidence about a block whose state holds no weights is not taken as proven. One test runs the proof over real
// sockets: announcement, download, check and cut.

mod common;

use std::path::Path;

use common::{Builder, open_with, temp_dir, wait_for};
use nb_block::Target;
use nb_chain::Block;
use nb_node::Node;
use nb_node::evidence::{Evidence, Verdict};
use nb_node::fraud::Step;
use nb_node::node::BlockOutcome;

/// The test network with a target that about half of all tickets meet: honest blocks mine in a few tries, and a nonce
/// whose attempt fails (a forged block) is found as quickly.
fn network() -> nb_node::params::NetworkParams {
    let mut n = common::test_network();
    let bits = 0xE780_0000;
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n
}

fn payload(frame: &[u8]) -> Vec<u8> {
    frame[24..].to_vec()
}

fn ledger(dir: &Path) -> Node {
    Node::open(nb_node::NodeConfig { network: network(), data_dir: dir.to_path_buf(), verify_pow: true, ledger: true })
        .expect("ledger node")
}

fn builder() -> Builder {
    let mut b = Builder::with(network());
    b.state.verify_pow = true;
    b.shares = 3;
    b
}

/// The next block on `b`'s tip with a nonce whose winning attempt fails its target (everything else valid).
fn forged(b: &Builder) -> Block {
    let shares = b.state.valid_shares(b.pending.clone());
    let (mut x, _) = nb_chain::demo::mine(&b.state, 0, vec![], shares, 600, 0);
    let st = b.state.tip_state();
    let h = b.state.height() + 1;
    let target = Target::from_bits(x.header.bits).unwrap();
    loop {
        let ticket = b.state.params.ticket(&st, h, x.header.lane as usize, &x.header.attempt_key());
        if !target.admits(&ticket) {
            return x;
        }
        x.header.nonce += 1;
    }
}

/// A ledger node that solicited a sync point far ahead from session 1 (so it connects blocks without attempt checks).
fn syncing_ledger(dir: &Path, a: &Node) -> Node {
    let l = ledger(dir);
    let mut info = payload(&a.serve_getwsnap().unwrap());
    info[..4].copy_from_slice(&1_000u32.to_le_bytes());
    assert!(l.sync_request(1, 2_000, false).is_some());
    assert!(l.take_wsnapinfo(&info, 1));
    l
}

/// Downloads the bundle of `id` from `a` into `l` (as session 1) and returns the verdict.
fn fetch(l: &Node, a: &Node, id: [u8; 32]) -> Verdict {
    let mut frames = vec![l.fraud_begin(id, 1).expect("the ledger node holds the block and starts the download")];
    for _ in 0..10_000 {
        let Some(f) = frames.pop() else { break };
        let reply = payload(&a.serve_getfraud(&payload(&f)).expect("the full node keeps the bundle"));
        match l.take_fraud(&reply, 1) {
            Step::More(more) => frames.extend(more),
            Step::Done(got, v) => {
                assert_eq!(got, id);
                return v;
            }
            Step::Ignore => panic!("a piece was ignored"),
        }
    }
    panic!("the download did not finish")
}

#[test]
fn a_forged_block_is_proven_bad_and_cut_out() {
    let (da, dl) = (temp_dir("fp-forged-a"), temp_dir("fp-forged-l"));
    let mut b = builder();
    let blocks = b.blocks(6, 600);
    let a = open_with(&da, network(), true);
    for blk in &blocks {
        assert!(matches!(a.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let x = forged(&b);
    assert!(a.accept_block(x.clone()).is_err(), "the full node finds the failing attempt and keeps the bundle");
    let l = syncing_ledger(&dl, &a);
    for blk in blocks.iter().chain([&x]) {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    assert_eq!(l.tip_id(), x.id(), "below its sync point the ledger node took the forged block");
    assert_eq!(fetch(&l, &a, x.id()), Verdict::Holds, "the bundle proves the attempt fails");
    l.reject_block(x.id());
    assert_eq!(l.tip_id(), blocks[5].id(), "the forged block is cut out");
    assert!(l.accept_block(x.clone()).is_err(), "and never taken again");
    assert_eq!(l.deep_invalid(), None);
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn false_or_tampered_bundles_are_refused() {
    let (da, dl) = (temp_dir("fp-false-a"), temp_dir("fp-false-l"));
    let mut b = builder();
    let blocks = b.blocks(6, 600);
    // The bundle of an honest block (6), made on the state of its parent as a full node holds it.
    let mut b5 = builder();
    let first5 = b5.blocks(5, 600);
    assert_eq!(first5.last().unwrap().id(), blocks[4].id());
    let st5 = b5.state.tip_state();
    let honest = nb_node::fraud::bundle(&b5.state.params, &blocks[5], 6, &st5);
    let a = open_with(&da, network(), true);
    for blk in &blocks {
        assert!(matches!(a.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let l = syncing_ledger(&dl, &a);
    for blk in &blocks {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let id = blocks[5].id();
    assert_eq!(l.check_fraud(&id, &honest), Verdict::False, "a claim against an honest block bans its sender");
    // Weights of another state: refused against tag 1.
    let mut other = honest.clone();
    let w0 = 7 + 4; // past stacked, lanes, weights length and res_e
    other[w0 + 8] ^= 1;
    assert_eq!(l.check_fraud(&id, &other), Verdict::False, "weights that tag 1 does not commit");
    // The wrong shape (stacked flag).
    let mut shape = honest.clone();
    shape[0] = 1;
    assert_eq!(l.check_fraud(&id, &shape), Verdict::False, "another shape");
    // A missing chunk proof (when the attempt read any): the attempt cannot be replayed.
    let wl = u32::from_le_bytes(honest[3..7].try_into().unwrap()) as usize;
    let at = 7 + wl;
    let count = u16::from_le_bytes(honest[at..at + 2].try_into().unwrap());
    if count > 0 {
        let mut short = honest[..at].to_vec();
        short.extend_from_slice(&(count - 1).to_le_bytes());
        let mut rest = &honest[at + 2..];
        let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        rest = &rest[4 + len..];
        short.extend_from_slice(rest);
        assert_eq!(l.check_fraud(&id, &short), Verdict::False, "a bundle without a chunk the attempt reads");
        let mut bad_proof = honest.clone();
        bad_proof[at + 2 + 4 + 10] ^= 1;
        assert_eq!(l.check_fraud(&id, &bad_proof), Verdict::False, "a chunk that does not prove against tag 2");
    }
    assert_eq!(l.check_fraud(&id, &honest[..honest.len() - 1]), Verdict::False, "a truncated bundle");
    assert_eq!(l.check_fraud(&[9u8; 32], &honest), Verdict::Unknown, "a block this node does not hold");
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn unasked_foreign_and_oversized_pieces_are_ignored() {
    let (da, dl) = (temp_dir("fp-pieces-a"), temp_dir("fp-pieces-l"));
    let mut b = builder();
    let blocks = b.blocks(4, 600);
    let a = open_with(&da, network(), true);
    for blk in &blocks {
        assert!(matches!(a.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let x = forged(&b);
    assert!(a.accept_block(x.clone()).is_err());
    let l = syncing_ledger(&dl, &a);
    for blk in blocks.iter().chain([&x]) {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let mut req = x.id().to_vec();
    req.extend_from_slice(&0u32.to_le_bytes());
    let piece = payload(&a.serve_getfraud(&req).unwrap());
    assert!(matches!(l.take_fraud(&piece, 1), Step::Ignore), "a piece of a download never started");
    assert!(l.fraud_begin(x.id(), 1).is_some());
    assert!(l.fraud_begin(x.id(), 1).is_none(), "one download per block");
    assert!(matches!(l.take_fraud(&piece, 2), Step::Ignore), "a piece from another peer is ignored");
    assert!(l.fraud_begin(x.id(), 1).is_none(), "and the download from the peer asked goes on");
    let mut huge = piece.clone();
    huge[36..40].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(l.take_fraud(&huge, 1), Step::Ignore), "a piece count past the cap ends the download from it");
    assert!(l.fraud_begin(x.id(), 1).is_some(), "with no other announcer left, a new announcement starts again");
    assert!(l.fraud_begin([7u8; 32], 1).is_none(), "no download for a block this node does not hold");
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn kind_two_evidence_on_a_state_without_weights_is_not_proven() {
    let (da, dl) = (temp_dir("fp-k2-a"), temp_dir("fp-k2-l"));
    let mut b = builder();
    let blocks = b.blocks(5, 600);
    let a = open_with(&da, network(), true);
    for blk in &blocks {
        assert!(matches!(a.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let l = syncing_ledger(&dl, &a);
    for blk in &blocks {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    // An honest block below the sync point: its parent state holds placeholder weights.
    let ev = Evidence::Proof { block: blocks[4].id() };
    assert_eq!(l.check_evidence(&ev), Verdict::Unknown, "a replay on placeholder weights proves nothing");
    assert!(l.handle_evidence(ev, Some(3)), "the sender is not banned, the block is not rejected");
    assert_eq!(l.tip_id(), blocks[4].id());
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// A block proven invalid stays refused across restarts; one too deep to cut back leaves the resync marker, and the next
// start syncs from genesis, keeps refusing it and takes the valid blocks before it.
#[test]
fn a_deep_invalid_chain_resyncs_and_stays_refused() {
    let dir = temp_dir("fp-resync");
    let mut b = builder();
    let blocks = b.blocks(30, 600);
    // Without proof-of-work checks: cutting back replays from checkpoints, which this test does not need to re-check.
    let node = open_with(&dir, network(), false);
    for blk in &blocks {
        assert!(matches!(node.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let bad = blocks[2].id(); // block 3, 27 blocks deep
    node.reject_block(bad);
    let deep = node.deep_invalid() == Some(bad);
    assert!(deep || node.height() < 3, "either cut back below the block or marked for a resync");
    let warnings = node.height();
    drop(node);
    let node = open_with(&dir, network(), false);
    if deep {
        assert_eq!(node.height(), 0, "the resync starts the chain again from genesis (was at {warnings})");
    }
    assert!(node.height() < 3);
    for blk in &blocks[node.height() as usize..2] {
        assert!(matches!(node.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    assert!(node.accept_block(blocks[2].clone()).is_err(), "the proven-invalid block is refused after the restart");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// The whole path over the wire: a ledger node joining through a sync point downloads blocks 1-6 from a full node without
// their attempt checks and is then handed a forged block 7. The full node refuses that block (its attempt fails),
// keeps the bundle and announces kind-5 evidence; the ledger node fetches the bundle with getfraud, checks it against
// tags 1 and 2 of block 5 and the replayed attempt, and cuts the block out. Its tip goes back to block 6 and it refuses
// the forged block from then on.
#[test]
fn a_fraud_proof_travels_over_the_wire() {
    let (da, dl) = (temp_dir("fp-wire-a"), temp_dir("fp-wire-l"));
    let mut b = builder();
    let blocks = b.blocks(6, 600);
    let x = forged(&b);
    let a = open_with(&da, network(), true);
    for blk in &blocks {
        assert!(matches!(a.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    // The ledger node's first session (id 1) is the full node; it asked it for a sync point far ahead.
    let l = syncing_ledger(&dl, &a);
    l.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| l.peer_info().iter().any(|p| p.handshake), 15), "no handshake");
    assert_eq!(l.peer_info()[0].id, 1);
    assert!(wait_for(|| l.height() == 6, 120), "the ledger node is at {} of 6", l.height());
    assert!(l.tip_state().assumed, "below its sync point");
    assert!(matches!(l.accept_block(x.clone()), Ok(BlockOutcome::Connected { .. })), "the forged block is taken");
    assert_eq!(l.tip_id(), x.id());
    // The ledger node passes on unchecked blocks only to full nodes, which check them: a second full node it reaches
    // (which asks it for blocks past its own tip, block 6) fetches the forged block, refuses it, and keeps the ledger
    // node, which could not check it. Ledger peers never get it.
    assert!(
        !l.may_serve_block(&x.id()) && !l.may_serve_block(&blocks[0].id()),
        "unchecked blocks: not to ledger peers"
    );
    let db = temp_dir("fp-wire-b");
    let full_b = open_with(&db, network(), true);
    for blk in &blocks {
        assert!(matches!(full_b.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let handle_b = full_b.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    l.connect_peer(handle_b.addr).expect("connect");
    assert!(wait_for(|| full_b.peer_info().iter().any(|p| p.handshake), 15), "no handshake with the second full node");
    std::thread::sleep(std::time::Duration::from_secs(5));
    assert_eq!(full_b.tip_id(), blocks[5].id(), "the second full node stays on the honest chain");
    assert!(
        full_b.peer_info().iter().any(|p| p.handshake && !p.full),
        "the second full node still has the ledger node as a peer (not banned)"
    );
    // A miner (not the ledger node) hands the forged block to the full node, which refuses it and announces the proof.
    assert!(a.accept_block(x.clone()).is_err());
    assert!(
        wait_for(|| l.tip_id() == blocks[5].id(), 120),
        "the ledger node did not cut the forged block out (tip at {})",
        l.height()
    );
    assert!(l.accept_block(x.clone()).is_err(), "and never takes it again");
    assert!(l.peer_info().iter().any(|p| p.handshake), "the full node was not banned");
    assert_eq!(l.deep_invalid(), None);
    assert!(full_b.peer_info().iter().any(|p| p.handshake), "the second full node kept the ledger node");
    drop((handle, handle_b));
    drop((a, l, full_b));
    for d in [da, dl, db] {
        let _ = std::fs::remove_dir_all(d);
    }
}
