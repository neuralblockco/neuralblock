//! Evidence and compact fraud proofs under attack (the node rules): bundles that claim a shape the network
//! does not have (must not panic a session), a fraud claim against an honest block over the wire (bans the sender), a
//! download pinned to a peer that never answers, floods of evidence about unknown blocks (no ban, no chain change, no
//! relay), replayed evidence handled once, and false claims about real blocks.

mod common;

use std::net::IpAddr;
use std::time::Duration;

use common::{Builder, open_with, temp_dir, test_network, wait_for, wire};
use nb_block::Target;
use nb_chain::params::share_target;
use nb_chain::{Block, ShareRecord, demo};
use nb_node::evidence::{CMD_INVALID, Evidence, Verdict};
use nb_node::params::NetworkParams;
use nb_node::{BlockOutcome, Node, NodeConfig};

/// Block target 2^255.
fn network() -> NetworkParams {
    let mut n = test_network();
    let bits = 0xE780_0000;
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n
}

fn loopback() -> IpAddr {
    "127.0.0.1".parse().unwrap()
}

fn builder() -> Builder {
    let mut b = Builder::with(network());
    b.state.verify_pow = true;
    b.shares = 3;
    b
}

fn full_with(dir: &std::path::Path, blocks: &[Block]) -> Node {
    let a = open_with(dir, network(), true);
    for blk in blocks {
        assert!(matches!(a.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    a
}

/// `stacked (u8) ‖ lanes (u16) ‖ LE32 0 ‖ LE16 0`: a bundle of that shape with no weights and no proofs.
fn shape_only(stacked: u8, lanes: u16) -> Vec<u8> {
    let mut b = vec![stacked];
    b.extend_from_slice(&lanes.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    b
}

// A bundle's shape comes from its sender: an unstacked model with two lanes, a stacked one with 2^15 lanes or with 3
// lanes are refused (the sender is banned), never looked up in the network's profiles (which would panic).
#[test]
fn bundles_of_a_shape_the_network_does_not_have_are_refused() {
    let da = temp_dir("ef-shape");
    let blocks = builder().blocks(4, 600);
    let a = full_with(&da, &blocks);
    let id = blocks[3].id();
    for (stacked, lanes) in [(0u8, 2u16), (0, 3), (1, 1 << 15), (1, 3), (1, 0), (2, 1)] {
        assert_eq!(a.check_fraud(&id, &shape_only(stacked, lanes)), Verdict::False, "stacked {stacked} lanes {lanes}");
    }
    drop(a);
    let _ = std::fs::remove_dir_all(&da);
}

/// Answers every `getfraud` on `s` with the pieces of `bundle` (1 MiB each) until the node closes the session.
fn serve_bundle(s: &mut std::net::TcpStream, node: &Node, bundle: &[u8]) {
    let piece = 1usize << 20;
    let n = bundle.len().div_ceil(piece).max(1) as u32;
    while let Some((c, p)) = wire::read_frame(s) {
        if c != "getfraud" || p.len() != 36 {
            continue;
        }
        let i = u32::from_le_bytes(p[32..36].try_into().unwrap()) as usize;
        let mut out = p.clone();
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&bundle[(i * piece).min(bundle.len())..((i + 1) * piece).min(bundle.len())]);
        if !wire::send(s, node, "fraud", &out) {
            return;
        }
    }
}

fn kind5(block: [u8; 32]) -> Vec<u8> {
    Evidence::Fraud { block }.encode()
}

// Over the wire, a peer announces kind 5 about an honest block and serves a bundle of a shape the network does not
// have: the session ends (the sender is refused) and its slot is freed. A panic in the check would leave the slot
// taken for good.
#[test]
fn a_bad_shape_bundle_over_the_wire_ends_the_session_cleanly() {
    let da = temp_dir("ef-shape-wire");
    let blocks = builder().blocks(4, 600);
    let a = full_with(&da, &blocks);
    a.trust_loopback();
    let listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    for _ in 0..3 {
        let mut s = wire::connect(&a, listen.addr, 1, 4);
        assert!(wire::send(&mut s, &a, CMD_INVALID, &kind5(blocks[3].id())));
        serve_bundle(&mut s, &a, &shape_only(0, 2));
        drop(s);
        assert!(wait_for(|| a.peer_count() == 0, 30), "a session slot leaked ({} peers)", a.peer_count());
    }
    assert_eq!(a.height(), 4);
    drop(listen);
    drop(a);
    let _ = std::fs::remove_dir_all(&da);
}

// A fraud claim against an honest block, with the true weights of its parent's state: the attempt passes, the claim
// is false and its sender is banned; the block stays on the chain.
#[test]
fn a_fraud_claim_against_an_honest_block_bans_its_sender() {
    let da = temp_dir("ef-honest-wire");
    let blocks = builder().blocks(4, 600);
    let mut b3 = builder();
    b3.blocks(3, 600);
    let honest = nb_node::fraud::bundle(&b3.state.params, &blocks[3], 4, &b3.state.tip_state());
    let a = full_with(&da, &blocks);
    assert_eq!(a.check_fraud(&blocks[3].id(), &honest), Verdict::False);
    let listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let mut s = wire::connect(&a, listen.addr, 1, 4);
    assert!(wire::send(&mut s, &a, CMD_INVALID, &kind5(blocks[3].id())));
    serve_bundle(&mut s, &a, &honest);
    assert!(wait_for(|| a.is_banned(loopback()), 30), "the false claim did not ban its sender");
    assert_eq!(a.tip_id(), blocks[3].id(), "the honest block stays");
    drop((s, listen));
    drop(a);
    let _ = std::fs::remove_dir_all(&da);
}

fn forged(b: &Builder) -> Block {
    let shares = b.state.valid_shares(b.pending.clone());
    let (mut x, _) = demo::mine(&b.state, 0, vec![], shares, 600, 0);
    let st = b.state.tip_state();
    let h = b.state.height() + 1;
    let target = Target::from_bits(x.header.bits).unwrap();
    while target.admits(&b.state.params.ticket(&st, h, 0, &x.header.attempt_key())) {
        x.header.nonce += 1;
    }
    x
}

// Stalling a fraud proof: an attacker announces kind 5 first and never serves the bundle; a peer that holds it
// announces later. The node must be able to fetch the proof from the second peer (Bitcoin Core moves a stalled block
// download to another peer).
#[test]
fn a_silent_first_announcer_does_not_block_the_fraud_proof() {
    let (da, dl) = (temp_dir("ef-stall-a"), temp_dir("ef-stall-l"));
    let mut b = builder();
    let blocks = b.blocks(5, 600);
    let a = full_with(&da, &blocks);
    let x = forged(&b);
    assert!(a.accept_block(x.clone()).is_err(), "the full node keeps the bundle");
    let l = Node::open(NodeConfig { network: network(), data_dir: dl.clone(), verify_pow: true, ledger: true })
        .expect("ledger node");
    let mut info = a.serve_getwsnap().unwrap()[24..].to_vec();
    info[..4].copy_from_slice(&1_000u32.to_le_bytes());
    assert!(l.sync_request(1, 2_000, false).is_some());
    assert!(l.take_wsnapinfo(&info, 1));
    for blk in blocks.iter().chain([&x]) {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    assert!(l.fraud_begin(x.id(), 9).is_some(), "the silent attacker's announcement starts a download");
    assert!(
        wait_for(|| l.fraud_begin(x.id(), 1).is_some(), 90),
        "the peer holding the bundle is never asked while the silent one holds the download"
    );
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// Floods of evidence about blocks this node does not hold, of every kind: none bans its sender or moves the chain;
// evidence seen before is handled once; kind 4 about an unknown round is not provable; a false claim about a real block
// still bans, and so does an index past a block's list.
#[test]
fn evidence_floods_about_unknown_blocks_change_nothing() {
    let da = temp_dir("ef-flood");
    let blocks = builder().blocks(3, 600);
    let a = full_with(&da, &blocks);
    for i in 0..2_000u32 {
        let mut block = [0xC3u8; 32];
        block[..4].copy_from_slice(&i.to_le_bytes());
        let ev = match i % 4 {
            0 => Evidence::Share { block, index: i },
            1 => Evidence::Proof { block },
            2 => Evidence::Commitment { block },
            _ => Evidence::Fraud { block },
        };
        assert!(a.handle_evidence(ev, Some(5)), "evidence {i} about an unknown block banned its sender");
    }
    let again = Evidence::Proof { block: [0xC3; 32] };
    assert!(a.handle_evidence(again, Some(5)) && a.handle_evidence(again, Some(6)), "replayed evidence");
    let r = ShareRecord { lane: 0, time: 1, nonce: 2, commit: [0; 28], rflags: 3 };
    let unknown_round = Evidence::Relayed { parent: [0xD4; 32], record: r };
    assert_eq!(a.check_evidence(&unknown_round), Verdict::Unknown);
    assert!(a.handle_evidence(unknown_round, Some(5)));
    assert_eq!((a.height(), a.tip_id()), (3, blocks[2].id()), "the chain did not move");
    assert!(!a.handle_evidence(Evidence::Proof { block: blocks[2].id() }, Some(5)), "a false kind-2 claim");
    assert!(!a.handle_evidence(Evidence::Share { block: blocks[2].id(), index: 9_999 }, Some(5)), "past the list");
    assert_eq!(a.height(), 3);
    drop(a);
    let _ = std::fs::remove_dir_all(&da);
}

// Amplification: evidence about blocks nobody holds is not passed on. A peer sends 50 kind-2 claims about unknown
// blocks; a second peer of the node must not receive them (each would otherwise cross the whole network, ahead of
// every other message, at no cost to its sender).
#[test]
fn evidence_about_unknown_blocks_is_not_relayed() {
    let da = temp_dir("ef-relay");
    let blocks = builder().blocks(2, 600);
    let a = full_with(&da, &blocks);
    let listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let mut observer = wire::connect(&a, listen.addr, 1, 2);
    let mut seen = Vec::new();
    assert!(wire::still_open(&mut observer, &a, &mut seen));
    let mut attacker = wire::connect(&a, listen.addr, 1, 2);
    for i in 0..50u32 {
        let mut block = [0xE5u8; 32];
        block[..4].copy_from_slice(&i.to_le_bytes());
        assert!(wire::send(&mut attacker, &a, CMD_INVALID, &Evidence::Proof { block }.encode()));
    }
    let mut ignored = Vec::new();
    assert!(wire::still_open(&mut attacker, &a, &mut ignored), "the attacker's messages were all handled");
    std::thread::sleep(Duration::from_secs(1));
    let mut relayed = Vec::new();
    assert!(wire::still_open(&mut observer, &a, &mut relayed));
    let count = relayed.iter().filter(|c| *c == CMD_INVALID).count();
    assert_eq!(count, 0, "{count} claims about unknown blocks reached another peer");
    drop((observer, attacker, listen));
    drop(a);
    let _ = std::fs::remove_dir_all(&da);
}

/// Block target 2^250 and share ratio 16 (share target 2^254): a quarter of all share tickets miss.
fn share_network() -> NetworkParams {
    let mut n = test_network();
    let bits = 0xE380_0000;
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n.chain.share_ratio = [16, 16];
    n
}

// Kind-4 amplification: a claim about a share record this node never received computes no attempt, is not relayed
// and bans nobody; a record that failed in a `shares` message this node received is held, its evidence holds and is
// relayed to the other peers.
#[test]
fn kind_four_evidence_is_checked_only_for_records_this_node_holds() {
    let da = temp_dir("ef-kind4");
    let mut b = Builder::with(share_network());
    b.state.verify_pow = true;
    let blocks = b.blocks(2, 600);
    let a = open_with(&da, share_network(), true);
    for blk in &blocks {
        assert!(matches!(a.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let mut observer = wire::connect(&a, listen.addr, 1, 2);
    assert!(wire::still_open(&mut observer, &a, &mut Vec::new()));
    // A failing record of the tip's round.
    let s = &b.state;
    let (tip, st, h) = (s.tip_id(), s.tip_state(), s.height() + 1);
    let bits = s.params.lane_bits(&st, 0).unwrap();
    let target = share_target(&Target::from_bits(bits).unwrap(), s.params.share_ratio(false, 0));
    let rflags = s.params.bind_flags(h);
    let failing = |from: u64| {
        (from..)
            .map(|nonce| ShareRecord { lane: 0, time: s.tip_time(), nonce, commit: [0x4B; 28], rflags })
            .find(|r| !target.admits(&s.params.ticket(&st, h, 0, &r.key(tip, bits))))
            .unwrap()
    };
    let unknown = failing(0);
    let ev = Evidence::Relayed { parent: tip, record: unknown };
    assert_eq!(a.check_evidence(&ev), Verdict::Unknown, "a record this node does not hold is not checked");
    assert!(a.handle_evidence(ev, Some(7)), "and its sender is not banned");
    let mut seen = Vec::new();
    assert!(wire::still_open(&mut observer, &a, &mut seen));
    assert!(!seen.iter().any(|c| c == CMD_INVALID), "a claim about an unknown record was relayed: {seen:?}");
    // The same kind of record, received in a `shares` message: refused there, then held.
    let held = failing(unknown.nonce + 1);
    assert!(a.accept_peer_shares(tip, &[held], None, Some(9)).is_err(), "a failing record in a shares message");
    let ev = Evidence::Relayed { parent: tip, record: held };
    assert_eq!(a.check_evidence(&ev), Verdict::Holds, "a held failing record is checked and fails");
    std::thread::sleep(Duration::from_millis(500));
    let mut seen = Vec::new();
    assert!(wire::still_open(&mut observer, &a, &mut seen));
    assert!(seen.iter().any(|c| c == CMD_INVALID), "the evidence about the held record was not relayed: {seen:?}");
    drop((observer, listen));
    drop(a);
    let _ = std::fs::remove_dir_all(&da);
}
