//! Evidence (the node rules) and bound-sum transport (§8.2): true evidence is checked with one replay, rejects the
//! block and its descendants and travels ahead of other messages; false evidence bans its sender; `getwbind` answers
//! carry Merkle proofs against the committed root and are rate-limited.

mod common;

use std::net::IpAddr;
use std::path::Path;

use common::{Builder, temp_dir, wait_for};
use nb_block::Target;
use nb_chain::params::share_target;
use nb_chain::{Block, ShareRecord, demo};
use nb_node::evidence::{Evidence, Verdict, WBIND_CHUNKS_PER_WINDOW, WbindBudget};
use nb_node::params::NetworkParams;
use nb_node::{BlockOutcome, Node};
use nb_pow::neuralhash::bind::{BIND_CHUNK, verify_proof};

/// Block target 2^250 and share ratio 16 (share target 2^254): blocks can be mined and some share tickets miss.
fn network() -> NetworkParams {
    let mut n = common::test_network();
    let bits = 0xE380_0000;
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n.chain.share_ratio = [16, 16];
    n
}

fn open(dir: &Path, verify_pow: bool) -> Node {
    common::open_with(dir, network(), verify_pow)
}

fn loopback() -> IpAddr {
    "127.0.0.1".parse().unwrap()
}

/// Block 1, and block 2 listing one record of block 1's round whose bound ticket misses the share target.
fn bad_pair() -> (Block, Block) {
    let mut probe = Builder::with(network());
    probe.state.verify_pow = true;
    let first = probe.next(600);
    let s = &probe.state;
    let genesis = s.state_at(0).unwrap();
    let tip = s.tip().header;
    let bits = s.params.lane_bits(&genesis, 0).unwrap();
    let target = share_target(&Target::from_bits(bits).unwrap(), s.params.share_ratio(false, 0));
    let bad = (0u64..)
        .map(|nonce| ShareRecord { lane: 0, time: tip.time, nonce, commit: [0xAB; 28], rflags: 3 })
        .find(|r| !target.admits(&s.params.ticket(&genesis, 1, 0, &r.key(tip.parent, bits))))
        .unwrap();
    let (second, _) = demo::mine(s, 0, vec![], vec![bad], 600, 0);
    (first, second)
}

#[test]
fn evidence_encodings() {
    let r = ShareRecord { lane: 0, time: 5, nonce: 6, commit: [7; 28], rflags: 3 };
    for ev in [
        Evidence::Share { block: [1; 32], index: 3 },
        Evidence::Proof { block: [2; 32] },
        Evidence::Commitment { block: [3; 32] },
        Evidence::Relayed { parent: [4; 32], record: r },
    ] {
        let b = ev.encode();
        assert_eq!(b.len(), if matches!(ev, Evidence::Relayed { .. }) { 81 } else { 37 });
        assert_eq!(Evidence::decode(&b), Some(ev));
    }
    let mut kind2 = Evidence::Proof { block: [2; 32] }.encode();
    kind2[33] = 1;
    assert_eq!(Evidence::decode(&kind2), None, "kinds 2 and 3 carry index 0");
    assert_eq!(Evidence::decode(&[9; 37]), None);
    assert_eq!(Evidence::decode(&[1; 36]), None);
}

// True evidence about a listed share is checked with one replay: the block and its descendants are rejected and stay
// rejected. False evidence (a valid proof, an index out of range) is refused, which bans its sender.
#[test]
fn evidence_is_checked_with_one_replay() {
    let dir = temp_dir("evidence-check");
    let node = open(&dir, false); // takes the bad block without checking it
    let (first, second) = bad_pair();
    node.accept_block(first.clone()).unwrap();
    node.accept_block(second.clone()).unwrap();
    assert_eq!(node.height(), 2);
    let ev = Evidence::Share { block: second.id(), index: 0 };
    assert_eq!(node.check_evidence(&ev), Verdict::Holds);
    assert!(node.handle_evidence(ev, Some(7)), "true evidence: the sender is not banned");
    assert_eq!(node.height(), 1, "the block shown invalid left the best chain");
    assert!(node.is_rejected(&second.id(), &first.id()));
    let mut child = second.clone();
    child.header.parent = second.id();
    assert!(node.is_rejected(&child.id(), &second.id()), "a descendant is rejected too");
    assert!(node.accept_block(second.clone()).is_err(), "never reconsidered");

    let false_proof = Evidence::Proof { block: first.id() };
    assert_eq!(node.check_evidence(&false_proof), Verdict::False);
    assert!(!node.handle_evidence(false_proof, Some(7)), "false evidence bans its sender");
    let out_of_range = Evidence::Share { block: first.id(), index: 5 };
    assert_eq!(node.check_evidence(&out_of_range), Verdict::False);
    assert_eq!(node.check_evidence(&Evidence::Proof { block: [9; 32] }), Verdict::Unknown, "an unknown block");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// A full node that finds a bad share sends kind-1 evidence; a peer that took the block unchecked checks it and cuts its
// chain back, while the sender of the block is banned.
#[test]
fn true_evidence_propagates_and_rejects() {
    let (dir_a, dir_b) = (temp_dir("evidence-a"), temp_dir("evidence-b"));
    let a = open(&dir_a, true);
    let b = open(&dir_b, false);
    let (first, second) = bad_pair();
    b.accept_block(first.clone()).unwrap();
    b.accept_block(second.clone()).unwrap();
    assert_eq!(b.height(), 2);
    let listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(listen.addr).expect("connect");
    assert!(wait_for(|| a.is_banned(loopback()), 20), "A did not ban the sender of the bad block");
    assert_eq!(a.height(), 1);
    assert!(wait_for(|| b.height() == 1, 20), "B did not act on A's evidence: height {}", b.height());
    assert!(b.is_rejected(&second.id(), &first.id()));
    drop(listen);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// `getwbind`: chunks of a held bound sum with proofs against its root; an unknown root gets `count = 0`; a request of
// more than 64 chunks is malformed; a damaged proof is refused (its sender would be banned); the per-peer budget.
#[test]
fn getwbind_serves_proofs_and_is_rate_limited() {
    let dir = temp_dir("evidence-wbind");
    let node = open(&dir, true);
    let mut probe = Builder::with(network());
    probe.state.verify_pow = true;
    probe.shares = 3;
    for b in probe.blocks(4, 600) {
        assert!(matches!(node.accept_block(b), Ok(BlockOutcome::Connected { .. })));
    }
    let bind = node.tip_state().bind;
    assert!(bind.leaves > 0, "block 4's attempts bind to the sum of block 3's list");
    let ask = |root: [u8; 32], idx: &[u32]| {
        let mut p = root.to_vec();
        p.extend_from_slice(&(idx.len() as u16).to_le_bytes());
        for c in idx {
            p.extend_from_slice(&c.to_le_bytes());
        }
        p
    };
    let idx = [0u32, (bind.leaves / 2) as u32, (bind.leaves - 1) as u32];
    let reply = node.serve_wbind(&ask(bind.root, &idx)).expect("a reply");
    assert_eq!(&reply[..32], &bind.root);
    assert_eq!(u32::from_le_bytes(reply[32..36].try_into().unwrap()) as u64, bind.leaves);
    assert_eq!(u16::from_le_bytes(reply[36..38].try_into().unwrap()), 3);
    let mut at = 38;
    for &c in &idx {
        let nsib = reply[at + 4 + 4 * BIND_CHUNK] as usize;
        let len = 4 + 4 * BIND_CHUNK + 1 + 32 * nsib;
        let proof = &reply[at..at + len];
        assert_eq!(u32::from_le_bytes(proof[..4].try_into().unwrap()), c);
        assert!(verify_proof(proof, bind.leaves, &bind.root));
        at += len;
    }
    assert_eq!(at, reply.len());
    assert!(node.take_wbind(&reply), "a reply whose proofs hold is taken");
    let mut bad = reply.clone();
    bad[38 + 4 + 10] ^= 1;
    assert!(!node.take_wbind(&bad), "a damaged chunk fails its proof");
    // An unknown root: count 0.
    let none = node.serve_wbind(&ask([5; 32], &[0])).unwrap();
    assert_eq!(&none[32..], &[0, 0, 0, 0, 0, 0]);
    // More than 64 chunks, or none: malformed.
    assert!(node.serve_wbind(&ask(bind.root, &[0; 65])).is_none());
    assert!(node.serve_wbind(&ask(bind.root, &[])).is_none());
    // The per-peer budget: 4,096 chunks per 600 s.
    let mut budget = WbindBudget::default();
    assert!(budget.take(WBIND_CHUNKS_PER_WINDOW - 64));
    assert!(budget.take(64));
    assert!(!budget.take(1), "over the budget");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
