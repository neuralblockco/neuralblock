// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! The proof budget and the ban, with `verify_pow` enabled on the receiving node: blocks
//! with an invalid proof or share get their sender banned, and a session pays one token per attempt evaluated.

mod common;

use std::io::Read;
use std::net::{IpAddr, TcpStream};
use std::num::NonZeroU32;
use std::path::Path;
use std::time::{Duration, Instant};

use common::{Builder, temp_dir, wait_for};
use nb_block::Target;
use nb_chain::params::share_target;
use nb_chain::{Block, ShareRecord, demo};
use nb_node::budget::TokenBucket;
use nb_node::params::NetworkParams;
use nb_node::{BlockOutcome, Node, NodeError};

/// `hard`: target 2^200, so a block with an arbitrary nonce passes the cheap checks and fails the proof check, as the
/// block of a hostile peer would. Otherwise: block target 2^250 and share ratio 16 (share target 2^254), so blocks can
/// be mined and some share tickets miss.
fn network(hard: bool) -> NetworkParams {
    let mut n = common::test_network();
    let bits = if hard { 0xB180_0000 } else { 0xE380_0000 };
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n.chain.share_ratio = [16, 16];
    n
}

fn open(dir: &Path, easy: bool, verify_pow: bool) -> Node {
    common::open_with(dir, network(!easy), verify_pow)
}

/// A block on the genesis with the right `bits` and time and an arbitrary nonce.
fn unproved_block(nonce: u64) -> Block {
    let mut b = Builder::with(network(true)).next(600);
    b.header.nonce = nonce;
    b
}

fn loopback() -> IpAddr {
    "127.0.0.1".parse().unwrap()
}

/// True when the node closes a fresh connection without sending a byte.
fn is_refused(addr: std::net::SocketAddr) -> bool {
    let mut stream = TcpStream::connect(addr).expect("tcp connect");
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut byte = [0u8; 1];
    match stream.read(&mut byte) {
        Ok(n) => n == 0,
        Err(e) => matches!(e.kind(), std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted),
    }
}

// Attack scenario: a peer serves a block with a valid header and an invalid
// proof. The receiver closes the session, bans the address for inbound and
// outbound use, and does not store the block.
#[test]
fn a_peer_that_has_a_block_with_an_invalid_proof_is_banned() {
    let dir_a = temp_dir("budget-pow-a");
    let dir_b = temp_dir("budget-pow-b");
    let a = open(&dir_a, false, true);
    let b = open(&dir_b, false, false);
    let bad = unproved_block(1);
    b.accept_block(bad.clone()).expect("B skips the proof check");
    let a_listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let b_listen = b.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");

    b.connect_peer(a_listen.addr).expect("connect");
    assert!(wait_for(|| a.is_banned(loopback()), 15), "A did not ban the sender");
    assert!(wait_for(|| a.peer_count() == 0, 5), "A kept the session");
    assert!(!a.has_block(&bad.id()));

    assert!(is_refused(a_listen.addr), "A accepted a banned address");
    let dial = a.connect_peer(b_listen.addr).expect_err("A dialled a banned address");
    assert_eq!(dial.kind(), std::io::ErrorKind::PermissionDenied);

    drop((a_listen, b_listen));
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// The same ban applies to a block relayed after the handshake, not only to
// blocks requested during synchronisation.
#[test]
fn a_block_announced_after_the_handshake_is_checked_too() {
    let dir_a = temp_dir("budget-ann-a");
    let dir_b = temp_dir("budget-ann-b");
    let a = open(&dir_a, false, true);
    let b = open(&dir_b, false, false);
    let a_listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(a_listen.addr).expect("connect");
    assert!(wait_for(|| a.peer_info().iter().any(|p| p.handshake), 15), "no handshake");

    let bad = unproved_block(2);
    b.accept_block(bad.clone()).expect("B skips the proof check");
    assert!(wait_for(|| a.is_banned(loopback()), 15), "A did not ban the sender");
    assert!(!a.has_block(&bad.id()));
    assert!(is_refused(a_listen.addr), "A accepted a banned address");

    drop(a_listen);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

/// Two mined blocks on the share network; the second lists `listed` of the first round (the records are chosen by the
/// caller from the genesis model). The second block is mined but not connected, so it may hold a bad record.
fn mined_pair(listed: impl Fn(&nb_chain::ChainState, bool) -> Vec<ShareRecord>, good: bool) -> (Block, Block) {
    let mut probe = Builder::with(network(false));
    probe.state.verify_pow = true;
    let first = probe.next(600);
    let shares = listed(&probe.state, good);
    let (second, _) = demo::mine(&probe.state, 0, vec![], shares, 600, 0);
    (first, second)
}

/// Records of the round of block 1 (share headers on the genesis) whose bound tickets on the genesis model meet the share
/// target (`good`) or miss it, `count` of them, in key order.
fn records(probe: &nb_chain::ChainState, good: bool, count: usize) -> Vec<ShareRecord> {
    let genesis = probe.state_at(0).unwrap();
    let tip = probe.tip().header;
    let bits = probe.params.lane_bits(&genesis, 0).unwrap();
    let target = share_target(&Target::from_bits(bits).unwrap(), probe.params.share_ratio(false, 0));
    // Bound tickets of height 1: on the genesis model, bound to the empty sum (no model step yet).
    let mut out: Vec<ShareRecord> = (0u64..)
        .map(|nonce| ShareRecord { lane: 0, time: tip.time, nonce, commit: [0xAB; 28], rflags: 3 })
        .filter(|r| target.admits(&probe.params.ticket(&genesis, 1, 0, &r.key(tip.parent, bits))) == good)
        .take(count)
        .collect();
    out.sort_by_key(|r| r.key(tip.parent, bits));
    out
}

// A block with a valid proof but one share that misses the share target is
// refused and its sender banned; the preceding valid block stays connected.
#[test]
fn a_peer_that_sends_a_block_with_an_invalid_share_is_banned() {
    let dir_a = temp_dir("budget-share-a");
    let dir_b = temp_dir("budget-share-b");
    let a = open(&dir_a, true, true);
    let b = open(&dir_b, true, false);
    // Height 2 lists a record of the round of block 1 whose ticket on the
    // model of the genesis misses the share target.
    let (first, second) = mined_pair(|probe, good| records(probe, good, 1), false);
    b.accept_block(first.clone()).expect("B skips the proof check");
    b.accept_block(second.clone()).expect("B skips the proof check");
    let a_listen = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(a_listen.addr).expect("connect");
    assert!(wait_for(|| a.is_banned(loopback()), 20), "A did not ban the sender");
    assert_eq!(a.height(), 1, "the valid block connected, the bad one did not");
    assert!(!a.has_block(&second.id()));
    drop(a_listen);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// Cost accounting at 1 token per second: tokens
// are spent only after the cheap checks pass.
#[test]
fn the_session_pays_one_token_for_the_block_and_one_for_each_share() {
    let dir = temp_dir("budget-tokens");
    let node = open(&dir, true, true);
    let (first, second) = mined_pair(|probe, good| records(probe, good, 2), true);
    assert_eq!(second.shares.len(), 2);
    // The bucket starts with one token: block 1 (one evaluation) is
    // immediate; block 2 needs three evaluations (proof and two shares).
    let mut budget = TokenBucket::new(NonZeroU32::new(1).unwrap(), Instant::now());
    let start = Instant::now();
    assert_eq!(node.accept_block_from(first, Some(&mut budget)).unwrap(), BlockOutcome::Connected { height: 1 });
    assert!(start.elapsed() < Duration::from_millis(900), "the first token is free");
    // a block that fails a cheap check does not take a token
    let mut orphan = second.clone();
    orphan.header.parent = [7u8; 32];
    let cheap = Instant::now();
    assert!(matches!(node.accept_block_from(orphan, Some(&mut budget)), Err(NodeError::Orphan)));
    assert!(cheap.elapsed() < Duration::from_millis(500), "a cheap failure waited");
    let before = Instant::now();
    assert_eq!(node.accept_block_from(second, Some(&mut budget)).unwrap(), BlockOutcome::Connected { height: 2 });
    assert!(
        before.elapsed() >= Duration::from_millis(2400),
        "three evaluations at one per second: {:?}",
        before.elapsed()
    );
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
