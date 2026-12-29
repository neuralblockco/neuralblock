//! Malformed, oversized, unsolicited, duplicated and early messages over real sockets, in the manner of Bitcoin Core's
//! `p2p_invalid_messages`, `p2p_invalid_block`, `p2p_dos_header_tree` and `p2p_timeouts`: no message of any command
//! may panic a session (a panicked session would keep its peer slot for good, which the tests detect), framing errors
//! close the session without a ban, messages before the handshake are ignored, a block sent twice or an orphan is not
//! punished, a block over the share cap bans its sender, and a peer that never completes the handshake is dropped.

mod common;

use std::io::Write;
use std::net::{IpAddr, TcpStream};
use std::time::Duration;

use common::{Builder, open_with, temp_dir, test_network, wait_for, wire};
use nb_chain::{Block, demo};
use nb_node::Node;

fn loopback() -> IpAddr {
    "127.0.0.1".parse().unwrap()
}

/// What a session should do with a message.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Expect {
    Open,
    Closed,
    Either,
}

fn varint_u64(v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    nb_codec::write_varint(&mut out, v);
    out
}

fn inv(entries: &[(u8, [u8; 32])]) -> Vec<u8> {
    let mut p = varint_u64(entries.len() as u64);
    for (k, id) in entries {
        p.push(*k);
        p.extend_from_slice(id);
    }
    p
}

/// One malformed or hostile payload per command, with what the session should do with it.
fn cases(node: &Node) -> Vec<(&'static str, &'static str, Vec<u8>, Expect)> {
    let tip = node.tip_id();
    let many_unknown: Vec<(u8, [u8; 32])> = (0..5_000u32)
        .map(|i| {
            let mut id = [0x9Au8; 32];
            id[..4].copy_from_slice(&i.to_le_bytes());
            (1u8, id)
        })
        .collect();
    let mut locator65 = varint_u64(65);
    locator65.extend(std::iter::repeat_n(0u8, 65 * 32));
    let mut shares_over = tip.to_vec();
    shares_over.push(0);
    shares_over.extend(varint_u64(16_385));
    let mut shares_flags = tip.to_vec();
    shares_flags.push(2);
    shares_flags.extend(varint_u64(0));
    let mut shares_reserved = tip.to_vec();
    shares_reserved.push(0);
    shares_reserved.extend(varint_u64(1));
    let mut rec = [0u8; 48];
    rec[1] = 1; // rversion
    shares_reserved.extend_from_slice(&rec);
    let mut shares_unsorted = tip.to_vec();
    shares_unsorted.push(0);
    shares_unsorted.extend(varint_u64(2));
    let (mut r1, mut r2) = ([0u8; 48], [0u8; 48]);
    r1[12] = 2;
    r2[12] = 1;
    shares_unsorted.extend_from_slice(&r1);
    shares_unsorted.extend_from_slice(&r2);
    let mut getwbind65 = [0u8; 32].to_vec();
    getwbind65.extend_from_slice(&65u16.to_le_bytes());
    getwbind65.extend(std::iter::repeat_n(0u8, 65 * 4));
    let mut getwbind_unknown = [0x31u8; 32].to_vec();
    getwbind_unknown.extend_from_slice(&1u16.to_le_bytes());
    getwbind_unknown.extend_from_slice(&u32::MAX.to_le_bytes());
    let mut kind2_index = vec![2u8];
    kind2_index.extend_from_slice(&tip);
    kind2_index.extend_from_slice(&1u32.to_le_bytes());
    let mut kind9 = kind2_index.clone();
    kind9[0] = 9;
    let mut wdinv_manifest_count = vec![0u8; 37];
    wdinv_manifest_count.extend_from_slice(&u16::MAX.to_le_bytes());
    let mut getfraud_far = [0x44u8; 32].to_vec();
    getfraud_far.extend_from_slice(&u32::MAX.to_le_bytes());
    let mut getwsnappc_far = 9u32.to_le_bytes().to_vec();
    getwsnappc_far.extend_from_slice(&tip);
    getwsnappc_far.extend_from_slice(&u32::MAX.to_le_bytes());
    let mut tx_huge_inputs = vec![1u8];
    tx_huge_inputs.extend(varint_u64(1_000_000));
    let mut block_short = vec![0u8; 124];
    block_short[0] = 1;
    vec![
        ("second version", "version", vec![1, 2, 3], Expect::Closed),
        ("ping of 7 bytes", "ping", vec![1; 7], Expect::Open),
        ("pong unasked", "pong", vec![], Expect::Open),
        ("second verack", "verack", vec![], Expect::Open),
        ("locator of 65", "getheaders", locator65.clone(), Expect::Closed),
        ("locator of 65", "getblocks", locator65, Expect::Closed),
        ("truncated locator", "getblocks", vec![1, 0, 0], Expect::Closed),
        ("non-canonical varint", "getblocks", vec![0xFD, 1, 0], Expect::Closed),
        ("unsolicited headers", "headers", vec![1; 50], Expect::Open),
        ("inv of 5,001", "inv", inv(&vec![(1, [1; 32]); 5_001]), Expect::Closed),
        ("inv of kind 3", "inv", inv(&[(3, [1; 32])]), Expect::Closed),
        ("truncated inv", "inv", vec![2, 1, 0, 0], Expect::Closed),
        ("getdata of 5,000 unknown", "getdata", inv(&many_unknown), Expect::Open),
        ("getdata of kind 0", "getdata", inv(&[(0, [1; 32])]), Expect::Closed),
        ("notfound garbage", "notfound", vec![0xFF; 9], Expect::Open),
        ("block of 10 bytes", "block", vec![0; 10], Expect::Closed),
        ("block without a body", "block", block_short, Expect::Closed),
        ("tx garbage", "tx", vec![1, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], Expect::Closed),
        ("tx of a million inputs", "tx", tx_huge_inputs, Expect::Closed),
        ("shares over the count", "shares", shares_over, Expect::Closed),
        ("shares with unknown flags", "shares", shares_flags, Expect::Closed),
        ("share reserved byte", "shares", shares_reserved, Expect::Closed),
        ("shares unsorted", "shares", shares_unsorted, Expect::Closed),
        ("invalid of 36 bytes", "invalid", vec![2; 36], Expect::Closed),
        ("invalid kind 9", "invalid", kind9, Expect::Closed),
        ("invalid kind 2 with an index", "invalid", kind2_index, Expect::Closed),
        ("getwbind of 33 bytes", "getwbind", vec![0; 33], Expect::Closed),
        ("getwbind of 65 chunks", "getwbind", getwbind65, Expect::Closed),
        ("getwbind of an unknown sum", "getwbind", getwbind_unknown, Expect::Open),
        ("wbind unasked and short", "wbind", vec![0; 10], Expect::Closed),
        ("getfraud of 35 bytes", "getfraud", vec![0; 35], Expect::Open),
        ("getfraud far piece", "getfraud", getfraud_far, Expect::Open),
        ("fraud unasked", "fraud", vec![0; 39], Expect::Open),
        ("fraud unasked 40", "fraud", vec![0x11; 60], Expect::Open),
        ("getwsnap with a payload", "getwsnap", vec![1, 2, 3], Expect::Open),
        ("wsnapinfo to a full node", "wsnapinfo", vec![0; 3], Expect::Open),
        ("getwsnappc of 39 bytes", "getwsnappc", vec![0; 39], Expect::Open),
        ("getwsnappc far piece", "getwsnappc", getwsnappc_far, Expect::Open),
        ("wsnappc to a full node", "wsnappc", vec![0; 10], Expect::Open),
        ("wdinv of 38 bytes", "wdinv", vec![0; 38], Expect::Closed),
        ("wdinv with the manifest count", "wdinv", wdinv_manifest_count, Expect::Closed),
        ("getwdelta of 34 bytes", "getwdelta", vec![0; 34], Expect::Open),
        ("wdelta short", "wdelta", vec![0; 34], Expect::Closed),
        ("wdelta of an unknown update", "wdelta", vec![0x22; 40], Expect::Open),
        ("addr unasked", "addr", vec![0xFF; 20], Expect::Open),
        ("getaddr with a payload", "getaddr", vec![1], Expect::Either),
        ("unknown command", "xyzzy", vec![1, 2, 3], Expect::Open),
    ]
}

// Every command with a malformed or hostile payload: the session stays open or closes as expected, no session panics
// (its slot is freed once the socket closes), and afterwards the node still takes a new peer and its chain is intact.
// Loopback is trusted, so a payload that would ban only ends the session.
#[test]
fn hostile_payloads_of_every_command_neither_panic_nor_leak_a_session() {
    let dir = temp_dir("dos-payloads");
    let node = open_with(&dir, test_network(), true);
    common::extend(&node, 3, 600);
    node.trust_loopback();
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    for (name, command, payload, expect) in cases(&node) {
        let mut s = wire::connect(&node, listen.addr, 1, 3);
        let mut seen = Vec::new();
        assert!(wire::still_open(&mut s, &node, &mut seen), "{name}: no handshake");
        let sent = wire::send(&mut s, &node, command, &payload);
        let open = sent && wire::still_open(&mut s, &node, &mut seen);
        match expect {
            Expect::Open => assert!(open, "{name}: the session closed"),
            Expect::Closed => assert!(!open, "{name}: the session stayed open"),
            Expect::Either => {}
        }
        drop(s);
        assert!(wait_for(|| node.peer_count() == 0, 30), "{name}: the session's slot was not freed");
    }
    let mut s = wire::connect(&node, listen.addr, 1, 3);
    assert!(wire::still_open(&mut s, &node, &mut Vec::new()), "a new peer after all of them");
    assert_eq!(node.height(), 3);
    drop((s, listen));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// Framing errors: a wrong magic, a length over 2 MiB, a bad checksum, a non-ASCII command and a payload cut short by a
// close all end the session; none bans (they prove nothing about a block) and none leaks a slot.
#[test]
fn framing_errors_close_the_session_without_a_ban() {
    let dir = temp_dir("dos-framing");
    let node = open_with(&dir, test_network(), false);
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let magic = node.network().magic;
    let good = nb_node::p2p::encode_message(magic, "ping", &[1; 8]).unwrap();
    let mut wrong_magic = good.clone();
    wrong_magic[0] ^= 0xFF;
    let mut oversized = good[..24].to_vec();
    oversized[16..20].copy_from_slice(&((2u32 << 20) + 1).to_le_bytes());
    let mut checksum = good.clone();
    checksum[20] ^= 1;
    let mut non_ascii = good.clone();
    non_ascii[4] = 0xC3;
    let cut = good[..28].to_vec();
    for (name, frame) in [
        ("magic", wrong_magic),
        ("oversized", oversized),
        ("checksum", checksum),
        ("non-ascii", non_ascii),
        ("cut", cut),
    ] {
        let mut s = wire::connect(&node, listen.addr, 1, 0);
        assert!(wire::still_open(&mut s, &node, &mut Vec::new()));
        let _ = s.write_all(&frame);
        if name == "cut" {
            let _ = s.shutdown(std::net::Shutdown::Write);
        }
        assert!(!wire::still_open(&mut s, &node, &mut Vec::new()), "{name}: the session stayed open");
        drop(s);
        assert!(wait_for(|| node.peer_count() == 0, 30), "{name}: slot not freed");
        assert!(!node.is_banned(loopback()), "{name}: a framing error banned the peer");
    }
    drop(listen);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// Before `verack` only version, verack, ping and pong are read: a valid block sent early is ignored, and the same block
// after the handshake connects.
#[test]
fn a_block_before_the_handshake_is_ignored() {
    let dir = temp_dir("dos-early");
    let node = open_with(&dir, test_network(), false);
    common::extend(&node, 2, 600);
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let next = Builder::of(&node).next(600);
    let mut s = TcpStream::connect(listen.addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    assert!(wire::send(&mut s, &node, "version", &wire::version(&node, 1, 2)));
    assert!(wire::send(&mut s, &node, "block", &next.encode()));
    assert!(wire::still_open(&mut s, &node, &mut Vec::new()));
    assert_eq!(node.height(), 2, "a block before the handshake was taken");
    assert!(wire::send(&mut s, &node, "verack", &[]));
    assert!(wire::send(&mut s, &node, "block", &next.encode()));
    assert!(wait_for(|| node.height() == 3, 30), "the block after the handshake did not connect");
    drop((s, listen));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// A block sent twice and an orphan (its parent unknown) are not punished: the duplicate is known, the orphan gets a
// `getblocks` back.
#[test]
fn duplicates_and_orphans_are_not_punished() {
    let dir = temp_dir("dos-dup");
    let node = open_with(&dir, test_network(), false);
    common::extend(&node, 2, 600);
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let mut b = Builder::of(&node);
    let ahead = b.blocks(2, 600);
    let mut s = wire::connect(&node, listen.addr, 1, 4);
    let mut seen = Vec::new();
    assert!(wire::still_open(&mut s, &node, &mut seen));
    seen.clear();
    assert!(wire::send(&mut s, &node, "block", &ahead[1].encode()));
    // A full node checks blocks on its session's worker thread, so the `getblocks` for the orphan can arrive after the
    // `pong` of the first ping: keep reading (each round sends a ping and collects what came before its pong).
    let t0 = std::time::Instant::now();
    while !seen.iter().any(|c| c == "getblocks") && t0.elapsed() < std::time::Duration::from_secs(10) {
        assert!(wire::still_open(&mut s, &node, &mut seen), "the session stays open for an orphan");
    }
    assert!(seen.iter().any(|c| c == "getblocks"), "an orphan is answered with getblocks: {seen:?}");
    for _ in 0..2 {
        assert!(wire::send(&mut s, &node, "block", &ahead[0].encode()));
    }
    assert!(wire::still_open(&mut s, &node, &mut Vec::new()));
    assert!(wait_for(|| node.height() >= 3, 30));
    assert!(!node.is_banned(loopback()), "a duplicate or an orphan banned the peer");
    drop((s, listen));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The next block of `node` listing one more share record than MAX_LISTED.
fn over_the_cap(node: &Node) -> Block {
    let mut b = Builder::of(node);
    b.shares = node.network().chain.max_listed(false, 0) + 4;
    b.blocks(2, 600).into_iter().for_each(|blk| {
        node.accept_block(blk).unwrap();
    });
    let s = &b.state;
    let q = s.tip().header.parent;
    let bits = s.params.lane_bits(&s.state_at(s.height() - 1).unwrap(), 0).unwrap();
    let mut v = b.pending.clone();
    v.sort_by_key(|r| r.key(q, bits));
    v.truncate(node.network().chain.max_listed(false, 0) + 1);
    demo::unmined(s, 0, vec![], v, 600)
}

// A block listing more than MAX_LISTED records is refused before any attempt and bans its sender (it cannot be
// valid); the banned address cannot connect again.
#[test]
fn a_block_over_the_share_cap_bans_its_sender() {
    let dir = temp_dir("dos-cap");
    let node = open_with(&dir, test_network(), false);
    let bad = over_the_cap(&node);
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let mut s = wire::connect(&node, listen.addr, 1, 3);
    assert!(wire::still_open(&mut s, &node, &mut Vec::new()));
    assert!(wire::send(&mut s, &node, "block", &bad.encode()));
    // The block is checked on the session's worker (the session keeps reading meanwhile): the ban comes with the check.
    assert!(wait_for(|| node.is_banned(loopback()), 10));
    assert!(!wire::still_open(&mut s, &node, &mut Vec::new()), "the session stayed open");
    let mut again = TcpStream::connect(listen.addr).unwrap();
    again.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    assert!(wire::read_frame(&mut again).is_none(), "a banned address got a session");
    assert_eq!(node.height(), 2);
    drop((s, again, listen));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// A peer that connects and never completes the handshake is dropped (handshake limit 10 s plus one idle read), and a
// slow peer that stops in the middle of a frame is dropped at the read timeout.
#[test]
fn silent_and_stalled_peers_are_dropped() {
    let dir = temp_dir("dos-silent");
    let node = open_with(&dir, test_network(), false);
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let silent = TcpStream::connect(listen.addr).unwrap();
    assert!(wait_for(|| node.peer_count() == 1, 10));
    let mut stalled = TcpStream::connect(listen.addr).unwrap();
    stalled.write_all(&node.network().magic).unwrap();
    assert!(wait_for(|| node.peer_count() == 0, if cfg!(debug_assertions) { 90 } else { 60 }), "a silent peer stayed");
    drop((silent, stalled, listen));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// An undecodable `wbind` or `wdelta` (too short) closes the session without a ban (the node rules); only a failing
// proof or piece hash bans.
#[test]
fn short_wbind_and_wdelta_close_without_a_ban() {
    let dir = temp_dir("dos-short");
    let node = open_with(&dir, test_network(), false);
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    for (command, len) in [("wbind", 37usize), ("wdelta", 34)] {
        let mut s = wire::connect(&node, listen.addr, 1, 0);
        assert!(wire::still_open(&mut s, &node, &mut Vec::new()));
        assert!(wire::send(&mut s, &node, command, &vec![0u8; len]));
        assert!(!wire::still_open(&mut s, &node, &mut Vec::new()), "{command}: the session stayed open");
        drop(s);
        assert!(wait_for(|| node.peer_count() == 0, 30));
        assert!(!node.is_banned(loopback()), "{command}: a short payload banned the peer");
    }
    drop(listen);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
