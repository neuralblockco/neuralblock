// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Reorg recovery with signed ML-DSA payments on regtest.
//! `verify_pow` is false so that blocks need no ticket search.

mod common;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};

use common::{Builder, temp_dir};
use nb_chain::params::COINBASE_MATURITY;
use nb_chain::state::OutPoint;
use nb_chain::tx::{LOCK_MLDSA65, MlDsa65Key, Transaction, TxIn, TxOut};
use nb_json::Value;
use nb_node::Node;

fn lock_of(sk: &MlDsa65Key) -> [u8; 32] {
    sk.lock_data()
}

fn call(addr: SocketAddr, method: &str, params: Vec<Value>) -> Value {
    let mut req = BTreeMap::new();
    req.insert("jsonrpc".to_string(), Value::String("1.0".into()));
    req.insert("id".to_string(), Value::Number(7));
    req.insert("method".to_string(), Value::String(method.into()));
    req.insert("params".to_string(), Value::Array(params));
    let body = Value::Object(req).to_string();
    let mut stream = TcpStream::connect(addr).expect("connect");
    let head = format!(
        "POST / HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).unwrap();
    stream.write_all(body.as_bytes()).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    let text = String::from_utf8(response).unwrap();
    let (_, body) = text.split_once("\r\n\r\n").expect("http body");
    nb_json::parse(body).expect("json response")
}

fn result(response: &Value) -> &Value {
    response.get("result").expect("result")
}

fn error_code(response: &Value) -> i64 {
    response.get("error").and_then(|e| e.get("code")).and_then(Value::as_i64).expect("error code")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
#[test]
fn ledger_recovery() {
    exercise(true, 0)
}
#[test]
fn full_node_recovery() {
    exercise(false, 0)
}
#[test]
fn already_in_winning_chain() {
    exercise(true, 1)
}
#[test]
fn competing_spend() {
    exercise(true, 2)
}
#[test]
fn child_waits_for_parent() {
    exercise(true, 3)
}
#[test]
fn rebuild_after_torn_fork_metadata() {
    exercise(false, 4)
}
#[test]
fn spender_precedes_original_height() {
    exercise(true, 5)
}
fn exercise(ledger: bool, case: u8) {
    let sk = MlDsa65Key::from_seed([9u8; 32]);
    let dir = temp_dir(&format!("payment-{ledger}-{case}"));
    let reopen = || {
        Node::open(nb_node::NodeConfig {
            network: common::test_network(),
            data_dir: dir.clone(),
            verify_pow: false,
            ledger,
        })
        .unwrap()
    };
    let node = reopen();
    let mut b = Builder::new();
    let first = b.next_with(600, Some(lock_of(&sk)), Vec::new());
    node.accept_block(first.clone()).expect("block 1");
    for block in b.blocks(COINBASE_MATURITY as usize + 1, 600) {
        node.accept_block(block).expect("connect");
    }
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");

    let op = OutPoint { txid: first.txs[0].txid(), index: 0 };
    let spent = node.utxo(&op).expect("utxo").as_txout();
    let mut tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: op.txid, prev_index: op.index, witness: Vec::new() }],
        outputs: vec![TxOut { amount: spent.amount - 100_000_000, lock_type: LOCK_MLDSA65, lock_data: lock_of(&sk) }],
    };
    let msg = tx.sighash(&node.chain_id(), 0, &spent);
    tx.inputs[0].witness = sk.witness(&msg, [0u8; 32]);
    let txid = tx.txid();
    let sent = call(rpc.addr, "sendrawtransaction", vec![Value::String(hex(&tx.encode()))]);
    assert_eq!(result(&sent).as_str().unwrap(), hex(&txid));
    let pool_response = call(rpc.addr, "getrawmempool", vec![]);
    let pool = result(&pool_response);
    assert_eq!(pool.as_array().unwrap(), &[Value::String(hex(&txid))]);

    let pending = call(rpc.addr, "gettransaction", vec![Value::String(hex(&txid))]);
    assert_eq!(result(&pending).get("confirmations").unwrap().as_i64(), Some(0));
    let mut alternative = Builder::of(&node);
    if case == 5 {
        node.accept_block(b.next(600)).unwrap();
    }
    let payment = b.next_with(600, None, vec![tx.clone()]);
    let hash = payment.id();
    node.accept_block(payment).unwrap();
    let height = node.height();
    let mut child = tx.clone();
    child.inputs[0].prev_txid = txid;
    child.outputs[0].amount -= 100_000_000;
    let msg = child.sighash(&node.chain_id(), 0, &tx.outputs[0]);
    child.inputs[0].witness = sk.witness(&msg, [0; 32]);
    node.accept_block(b.next_with(600, None, if case == 3 { vec![child.clone()] } else { vec![] })).unwrap();
    let check = |addr| {
        let at = Value::Number(height as i64);
        let canonical = call(addr, "getblockhash", vec![at.clone()]);
        assert_eq!(result(&canonical).as_str(), Some(hex(&hash).as_str()));
        let tx = call(addr, "gettransaction", vec![Value::String(hex(&txid)), at]);
        let entry = result(&tx);
        assert_eq!(entry.get("confirmations").unwrap().as_i64(), Some(2));
        assert_eq!(
            entry.get("outputs").unwrap().as_array().unwrap()[0].get("amount").unwrap().as_i64(),
            Some((spent.amount - 100_000_000) as i64)
        );
    };
    check(rpc.addr);
    drop(rpc);
    drop(node);
    let restored = reopen();
    let rpc = restored.start_rpc("127.0.0.1:0".parse().unwrap()).unwrap();
    check(rpc.addr);
    let inspect = |addr, id: [u8; 32]| {
        result(&call(addr, "gettxchainstatus", vec![Value::String(hex(&id)), Value::Bool(true)])).clone()
    };
    let hinted =
        |hint: Value| call(rpc.addr, "gettxchainstatus", vec![Value::String(hex(&txid)), Value::Bool(true), hint]);
    let initial = inspect(rpc.addr, txid);
    assert_eq!(result(&hinted(Value::Number(height.into()))), &initial);
    assert_eq!(error_code(&hinted(Value::Number((height - 1).into()))), -5);
    assert_eq!(error_code(&hinted(Value::Number(-1))), -32602);
    assert_eq!(error_code(&hinted(Value::Number(i64::MAX))), -32602);
    assert_eq!(error_code(&hinted(Value::Number((height + 2).into()))), -8);
    let short = call(rpc.addr, "gettxchainstatus", vec![Value::String(hex(&txid)), Value::Number(height.into())]);
    assert!(result(&short).get("proof").is_none());
    assert_eq!(result(&short).get("height").unwrap().as_i64(), Some(height.into()));
    assert_eq!(initial.get("state").unwrap().as_str(), Some("confirmed"));
    let proof = initial.get("proof").unwrap();
    let anchor = restored.tip_id();
    let top = restored.height();
    use nb_node::receipt::verify;
    assert_eq!(verify(proof, txid, top, anchor).unwrap(), (tx.clone(), height));
    assert!(verify(proof, [1; 32], top, anchor).is_none());
    if case == 0
        && ledger
        && let Ok(dir) = std::env::var("NB_RECEIPT_TEST_VECTOR")
    {
        let path = std::path::Path::new(&dir);
        std::fs::write(path.join("proof.json"), proof.to_string()).unwrap();
        std::fs::write(path.join("anchor.txt"), format!("{} {} {}\n", hex(&txid), top, hex(&anchor))).unwrap();
    }
    for key in ["index", "count", "headers", "siblings", "signedtx", "format"] {
        let mut bad = proof.as_object().unwrap().clone();
        let v = bad.get_mut(key).unwrap();
        let flip = |s: &mut String| s.replace_range(0..1, if s.starts_with('0') { "1" } else { "0" });
        match v {
            Value::Number(n) => *n += 1,
            Value::String(s) => flip(s),
            Value::Array(a) => {
                if let Value::String(s) = a.last_mut().unwrap() {
                    flip(s)
                }
            }
            _ => panic!(),
        }
        assert!(verify(&Value::Object(bad), txid, top, anchor).is_none(), "{key}");
    }
    // A deposit once seen with two confirmations can be disconnected.
    // Check the old height again after a heavier branch and a cold restart.
    let replacement = match case {
        1 => alternative.next_with(601, None, vec![tx.clone()]),
        2 | 5 => {
            let mut other = tx.clone();
            other.outputs[0].lock_data = [0x33; 32];
            let msg = other.sighash(&restored.chain_id(), 0, &spent);
            other.inputs[0].witness = sk.witness(&msg, [0; 32]);
            alternative.next_with(601, None, vec![other])
        }
        _ => alternative.next(601),
    };
    let spender = replacement.txs.get(1).map(|tx| tx.txid());
    let other_hash = replacement.id();
    restored.accept_block(replacement).unwrap();
    for block in alternative.blocks(3, 600) {
        restored.accept_block(block).unwrap();
    }
    assert_eq!(restored.tip_id(), alternative.state.tip_id());
    let disconnected = |addr, n: &Node| {
        let current = inspect(addr, txid);
        assert_eq!(current.get("reorg_history").unwrap().as_array().unwrap().len(), 1);
        assert!(verify(proof, txid, n.height(), n.tip_id()).is_none());
        assert!(verify(proof, txid, top, anchor).is_some());
        assert_eq!(
            current.get("state").unwrap().as_str(),
            Some(match case {
                1 => "remined",
                2 | 5 => "conflicted",
                _ => "mempool",
            })
        );
        if matches!(case, 2 | 5) {
            let c = current.get("conflict").unwrap();
            assert_eq!(c.get("txid").unwrap().as_str(), Some(hex(&spender.unwrap()).as_str()));
            assert_eq!(c.get("prevtxid").unwrap().as_str(), Some(hex(&op.txid).as_str()));
            assert_eq!(c.get("vout").unwrap().as_i64(), Some(0));
        }
        if case == 3 {
            let c = inspect(addr, child.txid());
            assert_eq!(c.get("state").unwrap().as_str(), Some("waiting_parent"));
            assert!(c.get("conflict").unwrap().is_null());
        }
        if case == 1 {
            assert_eq!(verify(current.get("proof").unwrap(), txid, n.height(), n.tip_id()).unwrap().0, tx);
        } else {
            assert!(current.get("proof").is_none());
        }
        let feed = call(addr, "getreorgs", vec![]);
        let f = result(&feed);
        assert_eq!(f.get("degraded"), Some(&Value::Bool(false)));
        let events = f.get("events").unwrap().as_array().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].get("depth").unwrap().as_i64(), Some(if case == 5 { 3 } else { 2 }));
        assert_eq!(events[0].get("disconnected").unwrap().as_array().unwrap()[0].as_str(), Some(hex(&anchor).as_str()));
        assert_eq!(
            events[0].get("connected").unwrap().as_array().unwrap()[0].as_str(),
            Some(hex(&other_hash).as_str())
        );
        let after = call(addr, "getreorgs", vec![f.get("next").unwrap().clone()]);
        assert!(result(&after).get("events").unwrap().as_array().unwrap().is_empty());
        assert_eq!(result(&call(addr, "getreorgs", vec![Value::Number(999)])).get("gap"), Some(&Value::Bool(true)));
        assert_eq!(error_code(&call(addr, "getreorgs", vec![Value::Number(-1)])), -32602);
        let response = call(addr, "getreorgpayments", vec![]);
        let rows = result(&response).get("payments").unwrap().as_array().unwrap();
        assert_eq!(rows.len(), if case == 3 { 2 } else { 1 });
        if case == 3 {
            assert_eq!(rows[0].get("status").unwrap().as_str(), Some("waiting_parent"));
        }
        let rows = &rows[rows.len() - 1..];
        assert_eq!(
            rows[0].get("status").unwrap().as_str(),
            Some(["pending", "confirmed", "conflicted", "pending", "pending", "conflicted"][case as usize])
        );
        assert_eq!(rows[0].get("txid").unwrap().as_str(), Some(hex(&txid).as_str()));
        assert_eq!(rows[0].get("oldblock").unwrap().as_str(), Some(hex(&hash).as_str()));
        if matches!(case, 0 | 3 | 4) {
            let t = call(addr, "gettransaction", vec![Value::String(hex(&txid))]);
            assert_eq!(result(&t).get("hex").unwrap().as_str(), Some(hex(&tx.encode()).as_str()));
            assert_eq!(n.resend_unasked(), 1);
        } else {
            assert_eq!(n.resend_unasked(), 0);
        }
        if matches!(case, 2 | 5) {
            let c = rows[0].get("conflict").unwrap();
            assert_eq!(c.get("block").unwrap().as_str(), Some(hex(&other_hash).as_str()));
            assert_eq!(c.get("prevtxid").unwrap().as_str(), Some(hex(&op.txid).as_str()));
            assert_eq!(c.get("vout").unwrap().as_i64(), Some(0));
        }
        if matches!(case, 1 | 5) {
            return;
        }

        let at = Value::Number(height as i64);
        let canonical = call(addr, "getblockhash", vec![at.clone()]);
        assert_eq!(result(&canonical).as_str(), Some(hex(&other_hash).as_str()));
        let tx = call(addr, "gettransaction", vec![Value::String(hex(&txid)), at]);
        assert_eq!(error_code(&tx), -5);
    };
    disconnected(rpc.addr, &restored);
    drop(rpc);
    drop(restored);
    assert!(!dir.join("reorg-payments-v1").exists());
    if case == 4 || case == 2 {
        // Model the durable store with no metadata rename, then a torn log.
        let file = dir.join("fork-events-v1");
        let good = std::fs::read(&file).unwrap();
        std::fs::remove_file(&file).unwrap();
        if case == 4 {
            // A separate regtest directory with a complete disconnect run
            // and only the beginning of the next connect record.
            let partial = temp_dir("payment-torn-index");
            std::fs::create_dir_all(&partial).unwrap();
            for name in ["blocks.dat", "work.dat"] {
                std::fs::copy(dir.join(name), partial.join(name)).unwrap();
            }
            let index = std::fs::read(dir.join("index.dat")).unwrap();
            let mut end = 0;
            let mut seen = false;
            while end < index.len() {
                let event = index[end + 8];
                if event == nb_store::EVENT_CONNECT && seen {
                    break;
                }
                seen |= event == nb_store::EVENT_DISCONNECT;
                end += 12 + u32::from_le_bytes(index[end + 4..end + 8].try_into().unwrap()) as usize;
            }
            assert!(seen);
            std::fs::write(partial.join("index.dat"), &index[..end + 4]).unwrap();
            let n = Node::open(nb_node::NodeConfig {
                network: common::test_network(),
                data_dir: partial.clone(),
                verify_pow: false,
                ledger,
            })
            .unwrap();
            assert_eq!(n.height(), height - 1);
            assert_eq!(n.resend_unasked(), 0);
            let server = n.start_rpc("127.0.0.1:0".parse().unwrap()).unwrap();
            let response = call(server.addr, "getreorgs", vec![]);
            assert_eq!(result(&response).get("degraded"), Some(&Value::Bool(true)));
            let mut replacement = Builder::of(&n);
            n.accept_block(replacement.next(605)).unwrap();
            assert_eq!(n.resend_unasked(), 1);
            assert_eq!(inspect(server.addr, txid).get("state").unwrap().as_str(), Some("mempool"));
            drop(server);
            drop(n);
            let _ = std::fs::remove_dir_all(partial);
        }
        for stage in 0..2 {
            if stage == 1 {
                std::fs::write(&file, &good[..17]).unwrap()
            }
            let n = reopen();
            let server = n.start_rpc("127.0.0.1:0".parse().unwrap()).unwrap();
            let response = call(server.addr, "getreorgpayments", vec![]);
            assert_eq!(result(&response).get("degraded"), Some(&Value::Bool(true)));
            let status = inspect(server.addr, txid);
            assert_eq!(status.get("state").unwrap().as_str(), Some(if case == 4 { "mempool" } else { "conflicted" }));
            assert_eq!(n.resend_unasked(), usize::from(case == 4));
            let feed = call(server.addr, "getreorgs", vec![]);
            let row = &result(&feed).get("events").unwrap().as_array().unwrap()[0];
            assert!(row.get("at").unwrap().is_null());
            assert_eq!(row.get("reconstructed"), Some(&Value::Bool(true)));
            drop(server);
            drop(n);
        }
        std::fs::write(&file, good).unwrap();
    }
    let restored = reopen();
    let rpc = restored.start_rpc("127.0.0.1:0".parse().unwrap()).unwrap();
    disconnected(rpc.addr, &restored);
    let scan = call(rpc.addr, "getreorgpayments", vec![]);
    assert_eq!(
        result(&scan).get("startup_scan_from").unwrap().as_i64(),
        Some(i64::from(height) - i64::from(case == 5))
    );
    if case == 0 && !ledger {
        let d = temp_dir("payment-recipient");
        let peer = common::open(&d);
        for h in 1..=restored.height() {
            peer.accept_block(restored.block_at(h).unwrap()).unwrap();
        }
        let server = restored.start_p2p("127.0.0.1:0".parse().unwrap()).unwrap();
        peer.connect_peer(server.addr).unwrap();
        assert!(common::wait_for(|| restored.peer_info().iter().any(|p| p.handshake), 10));
        assert!(common::wait_for(
            || {
                restored.resend_unasked();
                peer.has_tx(&txid)
            },
            10
        ));
        assert_eq!(peer.mempool_tx(&txid).unwrap().encode(), tx.encode());
        assert_eq!(restored.resend_unasked(), 0);
        drop(server);
        drop(peer);
        let _ = std::fs::remove_dir_all(d);
    }

    if matches!(case, 0 | 3 | 4) {
        restored.accept_block(alternative.next_with(600, None, vec![tx.clone()])).unwrap();
        let remined = inspect(rpc.addr, txid);
        let stale = call(rpc.addr, "gettxchainstatus", vec![Value::String(hex(&txid)), Value::Number(height.into())]);
        assert_eq!(result(&stale).get("state").unwrap().as_str(), Some("remined"));
        assert_ne!(result(&stale).get("height").unwrap().as_i64(), Some(height.into()));
        assert_eq!(remined.get("state").unwrap().as_str(), Some("remined"));
        assert_eq!(verify(remined.get("proof").unwrap(), txid, restored.height(), restored.tip_id()).unwrap().0, tx);
        if case == 3 {
            assert_eq!(restored.resend_unasked(), 1);
            assert_eq!(restored.mempool_ids(), vec![child.txid()]);
            restored.accept_block(alternative.next_with(600, None, vec![child.clone()])).unwrap();
        }
        assert_eq!(restored.resend_unasked(), 0);
        let response = call(rpc.addr, "getreorgpayments", vec![]);
        let row = &result(&response).get("payments").unwrap().as_array().unwrap()[0];
        assert_eq!(row.get("confirmations").unwrap().as_i64(), Some(1));
        assert_eq!(row.get("status").unwrap().as_str(), Some("confirmed"));
    }
    drop(rpc);
    drop(restored);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn persistent_warning() {
    let dir = temp_dir("sticky-rebuild");
    let marker = dir.join("provenance-lost-v1");
    let mut b = Builder::new();
    let check = |node: &Node, lost: bool, height: Option<i64>| {
        let server = node.start_rpc("127.0.0.1:0".parse().unwrap()).unwrap();
        for (method, args) in [
            ("getreorgs", vec![]),
            ("getreorgpayments", vec![]),
            ("gettxchainstatus", vec![Value::String(hex(&[7; 32]))]),
        ] {
            let answer = call(server.addr, method, args);
            let row = result(&answer);
            assert_eq!(row.get("degraded"), Some(&Value::Bool(lost)), "{answer:?}");
            assert_eq!(row.get("provenance_lost"), Some(&Value::Bool(lost)));
            assert_eq!(row.get("provenance_lost_since_height"), Some(&height.map_or(Value::Null, Value::Number)));
            assert_eq!(row.get("provenance_lost_at").unwrap().is_null(), height.is_none());
        }
    };
    {
        let node = common::open(&dir);
        for _ in 0..4 {
            node.accept_block(b.next(600)).unwrap();
        }
        check(&node, false, None);
    }
    std::fs::remove_file(dir.join("index.dat")).unwrap();
    check(&common::open(&dir), true, Some(4));
    let first = std::fs::read(&marker).unwrap();
    {
        let node = common::open(&dir);
        check(&node, true, Some(4));
        node.accept_block(b.next(600)).unwrap();
    }
    std::fs::remove_file(dir.join("index.dat")).unwrap();
    check(&common::open(&dir), true, Some(4));
    assert_eq!(first, std::fs::read(&marker).unwrap());
    let mut corrupt = first;
    corrupt[0] ^= 1;
    std::fs::write(&marker, corrupt).unwrap();
    check(&common::open(&dir), true, None);
    std::fs::remove_file(marker).unwrap();
    check(&common::open(&dir), false, None);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn exact_window_boundary() {
    let dir = temp_dir("lookup-window");
    let node = common::open(&dir);
    let mut b = Builder::new();
    for _ in 0..4096 {
        node.accept_block(b.next(600)).unwrap();
    }
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).unwrap();
    let id = Value::String(hex(&[7; 32]));
    let query = |args| call(rpc.addr, "gettxchainstatus", args);
    result(&query(vec![id.clone()]));
    node.accept_block(b.next(600)).unwrap();
    let miss = query(vec![id.clone()]);
    assert_eq!(error_code(&miss), -5);
    assert!(format!("{miss:?}").contains("supply a height hint"));
    let exact = query(vec![id, Value::Number(1)]);
    assert_eq!(error_code(&exact), -5);
    assert!(format!("{exact:?}").contains("absent at hinted height"));
    drop(rpc);
    drop(node);
    std::fs::remove_dir_all(dir).unwrap();
}
