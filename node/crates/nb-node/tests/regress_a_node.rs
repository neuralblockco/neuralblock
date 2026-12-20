//! Regression tests (set A): node-level tests for findings of the review, on regtest without target comparison.
//! A test marked `#[ignore = "BUG: ..."]` states the behaviour the spec requires and fails on the current code.

mod common;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use common::{extend, open, open_with, temp_dir, test_network};
use nb_chain::ShareRecord;
use nb_json::Value;

/// One JSON-RPC call on its own connection; `None` when the server closed the connection without an answer.
fn raw_call(addr: SocketAddr, method: &str, params: Vec<Value>) -> Option<Value> {
    let mut req = BTreeMap::new();
    req.insert("id".to_string(), Value::Number(1));
    req.insert("method".to_string(), Value::String(method.into()));
    req.insert("params".to_string(), Value::Array(params));
    let body = Value::Object(req).to_string();
    let mut stream = TcpStream::connect(addr).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(60))).ok()?;
    let head = format!(
        "POST / HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).ok()?;
    stream.write_all(body.as_bytes()).ok()?;
    let mut response = Vec::new();
    let _ = stream.read_to_end(&mut response);
    let text = String::from_utf8(response).ok()?;
    let (_, body) = text.split_once("\r\n\r\n")?;
    nb_json::parse(body).ok()
}

fn error_code(response: &Value) -> Option<i64> {
    response.get("error").and_then(|e| e.get("code")).and_then(Value::as_i64)
}

// the consensus rules: a block may list MAX_LISTED = 2 · SHARE_RATIO records (17,600 at S6) and about 0.78 R are
// expected per round, so the work service must keep at least that many valid records of a round (it kept 4,096).
#[test]
fn a_round_keeps_as_many_records_as_a_block_may_list() {
    let dir = temp_dir("regress-a-round-cap");
    let mut network = test_network();
    network.chain.share_ratio = [5_000, 2_500];
    let node = open_with(&dir, network, false);
    extend(&node, 2, 600);
    assert_eq!(node.network().chain.max_listed(false), 10_000);
    // The round the next block (height 3) lists: share headers whose parent is block 1, attempts at height 2.
    let parent = node.block_at(1).expect("block 1").id();
    let rflags = node.network().chain.bind_flags(2);
    let records: Vec<ShareRecord> =
        (0..6_000u64).map(|nonce| ShareRecord { lane: 0, time: 1, nonce, commit: [0; 28], rflags }).collect();
    let new = node.accept_peer_shares(parent, &records, None, None).expect("records of the round");
    assert_eq!(new, records.len(), "valid records of a round were dropped below MAX_LISTED");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The bytes of the state file `name` once it names `height` or a later block (the node writes it on its own thread).
fn state_file_at(dir: &std::path::Path, name: &str, height: u32) -> Vec<u8> {
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    loop {
        if let Ok(bytes) = std::fs::read(dir.join(name))
            && nb_chain::state::ChainState::snapshot_height(&mut &bytes[..]).is_some_and(|h| h >= height)
        {
            return bytes;
        }
        assert!(std::time::Instant::now() < deadline, "no {name} of block {height}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

// Restart after a reorganisation that replaced the block of the newest state file (no checkpoint tip since): the
// node loads the previous checkpoint's file instead of replaying the chain from genesis.
#[test]
fn a_restart_after_a_reorganisation_uses_the_previous_state_file() {
    let dir = temp_dir("regress-a-prev-state");
    let node = open(&dir);
    extend(&node, 26, 600);
    state_file_at(&dir, "state.dat", 24);
    state_file_at(&dir, "state.prev.dat", 12);
    drop(node);

    // A heavier branch from block 22 (blocks 23..=27) replaces block 24.
    let other_dir = temp_dir("regress-a-prev-state-other");
    let other = open(&other_dir);
    let node = open(&dir);
    for h in 1..=22 {
        other.accept_block(node.block_at(h).unwrap()).unwrap();
    }
    extend(&other, 5, 601);
    for height in 23..=27 {
        node.accept_block(other.block_at(height).expect("block")).expect("branch block");
    }
    assert_eq!((node.height(), node.tip_id()), (27, other.tip_id()));
    let tip = node.tip_id();
    drop(node);

    let node = open(&dir);
    assert_eq!(node.start(), nb_node::startup::Start { loaded: Some(12), replayed: 15 });
    assert_eq!((node.height(), node.tip_id()), (27, tip));
    drop(node);
    drop(other);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&other_dir);
}

// RPC input validation: a 64-byte block hash that is not ASCII is an error answer (-8), not a panic of the request
// thread (`parse_hex32` slices the string at byte offsets that may fall inside a character).
#[test]
fn a_non_ascii_block_hash_is_an_error_answer() {
    let dir = temp_dir("regress-a-rpc-utf8");
    let node = open(&dir);
    extend(&node, 1, 600);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    // 1 + 31 · 2 + 1 = 64 bytes; byte 2 is inside the first 'é'.
    let hash = format!("a{}b", "é".repeat(31));
    assert_eq!(hash.len(), 64);
    let response = raw_call(rpc.addr, "getblock", vec![Value::String(hash)]);
    assert_eq!(response.as_ref().and_then(error_code), Some(-8), "no error answer: {response:?}");
    // A sign is not a hex digit (`from_str_radix` would take "+f").
    let signed = raw_call(rpc.addr, "getblock", vec![Value::String("+f".repeat(32))]);
    assert_eq!(signed.as_ref().and_then(error_code), Some(-8), "{signed:?}");
    // The server still answers.
    let count = raw_call(rpc.addr, "getblockcount", vec![]).expect("answer");
    assert_eq!(count.get("result").and_then(Value::as_i64), Some(1));
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
