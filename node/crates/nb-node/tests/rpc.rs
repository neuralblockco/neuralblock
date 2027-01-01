// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! JSON-RPC server: the read methods, error codes, and `sendrawtransaction` with a real Ed25519 signature, on regtest.
//! `verify_pow` is false so that blocks need no ticket search.

mod common;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};

use common::{Builder, extend, open, temp_dir};
use nb_chain::Block;
use nb_chain::demo;
use nb_chain::params::COINBASE_MATURITY;
use nb_chain::state::OutPoint;
use nb_chain::tx::{LOCK_MLDSA65, MlDsa65Key, Transaction, TxIn, TxOut};
use nb_json::Value;
use nb_node::Node;

fn lock_of(sk: &MlDsa65Key) -> [u8; 32] {
    sk.lock_data()
}

/// Connects `count` blocks, 600 s apart.
fn add_chain(node: &Node, count: usize) -> Vec<Block> {
    extend(node, count, 600)
}

fn now() -> u64 {
    nb_node::node::now()
}

/// One request per connection, as the server expects (`Connection: close`).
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

// Every read method on a two-block chain, and the error codes for an
// out-of-range height and an unknown method.
#[test]
fn read_methods_and_errors() {
    let dir = temp_dir("rpc-read");
    let node = open(&dir);
    let blocks = add_chain(&node, 2);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    assert_eq!(result(&call(rpc.addr, "getblockcount", vec![])).as_i64(), Some(2));
    assert_eq!(result(&call(rpc.addr, "getbestblockhash", vec![])).as_str().unwrap(), hex(&blocks[1].id()));
    assert_eq!(result(&call(rpc.addr, "getblockhash", vec![Value::Number(1)])).as_str().unwrap(), hex(&blocks[0].id()));
    let block_response = call(rpc.addr, "getblock", vec![Value::String(hex(&blocks[0].id()))]);
    let block_hex = result(&block_response);
    assert_eq!(Block::decode(&decode_hex(block_hex.as_str().unwrap())).unwrap(), blocks[0]);
    let info_response = call(rpc.addr, "getinfo", vec![]);
    let info = result(&info_response);
    assert_eq!(info.get("blocks").unwrap().as_i64(), Some(2));
    assert_eq!(info.get("network").unwrap().as_str(), Some("regtest"));
    assert_eq!(info.get("modelroot").unwrap().as_str().unwrap(), hex(&node.model_root()));
    assert_eq!(info.get("lanes").unwrap().as_i64(), Some(1));
    assert_eq!(info.get("chainid").unwrap().as_str().unwrap(), hex(&node.chain_id()));
    assert_eq!(info.get("miners").unwrap().as_i64(), Some(0));
    assert_eq!(result(&call(rpc.addr, "getrawmempool", vec![])).as_array().unwrap().len(), 0);
    assert_eq!(result(&call(rpc.addr, "getpeerinfo", vec![])).as_array().unwrap().len(), 0);

    let missing = call(rpc.addr, "getblockhash", vec![Value::Number(99)]);
    assert_eq!(error_code(&missing), -8);
    let unknown = call(rpc.addr, "nope", vec![]);
    assert_eq!(error_code(&unknown), -32601);
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// getutxos lists the unspent outputs of a lock on the best chain, and nothing for a lock that holds none.
#[test]
fn getutxos_lists_the_outputs_of_a_lock() {
    let dir = temp_dir("rpc-utxos");
    let node = open(&dir);
    add_chain(&node, 2);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let response = call(rpc.addr, "getutxos", vec![Value::String(hex(&demo::MINER_LOCK))]);
    let outputs = result(&response).as_array().unwrap();
    let mut heights: Vec<i64> = outputs.iter().map(|o| o.get("height").unwrap().as_i64().unwrap()).collect();
    heights.sort_unstable();
    assert_eq!(heights, vec![1, 2], "the genesis output is unspendable");
    for output in outputs {
        let txid = output.get("txid").unwrap().as_str().unwrap();
        let op = OutPoint {
            txid: decode_hex(txid).try_into().unwrap(),
            index: output.get("index").unwrap().as_i64().unwrap() as u32,
        };
        let utxo = node.utxo(&op).expect("the output is unspent");
        assert_eq!(output.get("amount").unwrap().as_i64(), Some(utxo.amount as i64));
        assert_eq!(output.get("locktype").unwrap().as_i64(), Some(utxo.lock_type as i64));
        assert_eq!(output.get("coinbase").unwrap().as_bool(), Some(true));
        assert_eq!(utxo.lock_data, demo::MINER_LOCK);
    }
    // the node stops reading at the limit it is given
    assert_eq!(node.utxos_of(&demo::MINER_LOCK, None, 1).len(), 1);
    assert_eq!(node.utxos_of(&demo::MINER_LOCK, None, 20_000).len(), 2);
    // a lock type and a minimum amount narrow the pages; null stands for no page start
    let lock = Value::String(hex(&demo::MINER_LOCK));
    let filtered = |lock_type: Value, min: i64| {
        let params = vec![lock.clone(), Value::Number(10), Value::Null, Value::Null, lock_type, Value::Number(min)];
        result(&call(rpc.addr, "getutxos", params)).as_array().unwrap().len()
    };
    let smallest = node.utxos_of(&demo::MINER_LOCK, None, 3).iter().map(|(_, u)| u.amount).min().unwrap() as i64;
    assert_eq!(filtered(Value::Null, smallest), 2);
    assert_eq!(filtered(Value::Number(0), i64::MAX), 0);
    assert_eq!(filtered(Value::Number(200), 0), 0);
    let none = call(rpc.addr, "getutxos", vec![Value::String(hex(&[0x77; 32]))]);
    assert_eq!(result(&none).as_array().unwrap().len(), 0);
    assert_eq!(error_code(&call(rpc.addr, "getutxos", vec![Value::String("12".into())])), -8);
    assert_eq!(error_code(&call(rpc.addr, "getutxos", vec![])), -32602);
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// getmodel describes the model of the tip: its root (what getinfo reports and the next coinbase commits to), profile,
// growth state and lane targets.
#[test]
fn getmodel_describes_the_model_of_the_tip() {
    let dir = temp_dir("rpc-model");
    let node = open(&dir);
    let blocks = add_chain(&node, 2);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let response = call(rpc.addr, "getmodel", vec![]);
    let tip = result(&response);
    assert_eq!(tip.get("height").unwrap().as_i64(), Some(2));
    assert_eq!(tip.get("blockhash").unwrap().as_str().unwrap(), hex(&blocks[1].id()));
    assert_eq!(tip.get("modelroot").unwrap().as_str().unwrap(), hex(&node.model_root()));
    let st = node.tip_state();
    assert_eq!(tip.get("profile").unwrap().as_str().unwrap(), hex(&st.model.profile().hash()));
    assert_eq!(tip.get("layers").unwrap().as_i64(), Some(2));
    assert_eq!(tip.get("lanes").unwrap().as_i64(), Some(1));
    assert_eq!(tip.get("stacked").unwrap().as_bool(), Some(false));
    assert_eq!(tip.get("lanebits").unwrap().as_array().unwrap().len(), 1);
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

fn decode_hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2).map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap()).collect()
}

// A signed transaction enters the mempool through the RPC; block 1 pays the key and COINBASE_MATURITY + 1 blocks follow so that its
// coinbase has matured.
#[test]
fn sendrawtransaction_reaches_the_mempool() {
    let sk = MlDsa65Key::from_seed([9u8; 32]);
    let dir = temp_dir("rpc-send");
    let node = open(&dir);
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
        outputs: vec![TxOut { amount: spent.amount - 100_000_000, lock_type: LOCK_MLDSA65, lock_data: [0x55; 32] }],
    };
    let msg = tx.sighash(&node.chain_id(), 0, &spent);
    tx.inputs[0].witness = sk.witness(&msg, [0u8; 32]);
    let txid = tx.txid();
    let sent = call(rpc.addr, "sendrawtransaction", vec![Value::String(hex(&tx.encode()))]);
    assert_eq!(result(&sent).as_str().unwrap(), hex(&txid));
    let pool_response = call(rpc.addr, "getrawmempool", vec![]);
    let pool = result(&pool_response);
    assert_eq!(pool.as_array().unwrap(), &[Value::String(hex(&txid))]);
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// getblock with `true` gives the block as an object: where it stands, its header fields and its transactions.
// gettransaction reads a transaction in the block of the height it is given.
#[test]
fn getblock_verbose_and_gettransaction() {
    let dir = temp_dir("rpc-verbose");
    let node = open(&dir);
    let blocks = add_chain(&node, 3);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let id = Value::String(hex(&blocks[0].id()));

    let response = call(rpc.addr, "getblock", vec![id.clone(), Value::Bool(true)]);
    let block = result(&response);
    assert_eq!(block.get("hash").unwrap().as_str().unwrap(), hex(&blocks[0].id()));
    assert_eq!(block.get("height").unwrap().as_i64(), Some(1));
    assert_eq!(block.get("mainchain").unwrap().as_bool(), Some(true));
    assert_eq!(block.get("confirmations").unwrap().as_i64(), Some(3));
    assert_eq!(block.get("parent").unwrap().as_str().unwrap(), hex(&blocks[0].header.parent));
    assert_eq!(block.get("time").unwrap().as_i64(), Some(blocks[0].header.time as i64));
    assert_eq!(block.get("lane").unwrap().as_i64(), Some(0));
    assert_eq!(block.get("bits").unwrap().as_i64(), Some(i64::from(blocks[0].header.bits)));
    let txs = block.get("tx").unwrap().as_array().unwrap();
    assert_eq!(txs.len(), 1);
    let coinbase = &blocks[0].txs[0];
    assert_eq!(txs[0].get("txid").unwrap().as_str().unwrap(), hex(&coinbase.txid()));
    assert_eq!(txs[0].get("coinbase").unwrap().as_bool(), Some(true));
    assert_eq!(txs[0].get("inputs").unwrap().as_array().unwrap().len(), 0);
    let outputs = txs[0].get("outputs").unwrap().as_array().unwrap();
    assert_eq!(outputs.len(), coinbase.outputs.len());
    for (n, output) in outputs.iter().enumerate() {
        assert_eq!(output.get("index").unwrap().as_i64(), Some(n as i64));
        assert_eq!(output.get("amount").unwrap().as_i64(), Some(coinbase.outputs[n].amount as i64));
        assert_eq!(output.get("lock").unwrap().as_str().unwrap(), hex(&coinbase.outputs[n].lock_data));
    }
    // without the flag, or with false, the answer is the hex of 1.0.2
    let plain = call(rpc.addr, "getblock", vec![id.clone(), Value::Bool(false)]);
    assert_eq!(Block::decode(&decode_hex(result(&plain).as_str().unwrap())).unwrap(), blocks[0]);
    assert_eq!(error_code(&call(rpc.addr, "getblock", vec![id, Value::Number(1)])), -32602);

    let txid = Value::String(hex(&coinbase.txid()));
    let response = call(rpc.addr, "gettransaction", vec![txid.clone(), Value::Number(1)]);
    let tx = result(&response);
    assert_eq!(tx.get("height").unwrap().as_i64(), Some(1));
    assert_eq!(tx.get("blockhash").unwrap().as_str().unwrap(), hex(&blocks[0].id()));
    assert_eq!(tx.get("confirmations").unwrap().as_i64(), Some(3));
    assert_eq!(decode_hex(tx.get("hex").unwrap().as_str().unwrap()), coinbase.encode());
    // the wrong block, a height above the tip, and no height for a transaction that is not in the mempool
    assert_eq!(error_code(&call(rpc.addr, "gettransaction", vec![txid.clone(), Value::Number(2)])), -5);
    assert_eq!(error_code(&call(rpc.addr, "gettransaction", vec![txid.clone(), Value::Number(9)])), -8);
    assert_eq!(error_code(&call(rpc.addr, "gettransaction", vec![txid])), -5);
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// getutxos with a limit reads a lock by pages: each page starts after the last outpoint of the page before.
#[test]
fn getutxos_reads_a_lock_by_pages() {
    let dir = temp_dir("rpc-pages");
    let node = open(&dir);
    add_chain(&node, 6);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let lock = Value::String(hex(&demo::MINER_LOCK));
    let all_response = call(rpc.addr, "getutxos", vec![lock.clone()]);
    let all = result(&all_response).as_array().unwrap().to_vec();
    assert_eq!(all.len(), 6);

    let mut paged = Vec::new();
    let mut params = vec![lock.clone(), Value::Number(3)];
    loop {
        let response = call(rpc.addr, "getutxos", params.clone());
        let page = result(&response).as_array().unwrap().to_vec();
        assert!(page.len() <= 3);
        let short = page.len() < 3;
        if let Some(last) = page.last() {
            params = vec![
                lock.clone(),
                Value::Number(3),
                last.get("txid").unwrap().clone(),
                last.get("index").unwrap().clone(),
            ];
        }
        paged.extend(page);
        if short {
            break;
        }
    }
    assert_eq!(paged, all, "the pages are the whole list, in the same order");
    assert_eq!(error_code(&call(rpc.addr, "getutxos", vec![lock.clone(), Value::Number(0)])), -32602);
    assert_eq!(error_code(&call(rpc.addr, "getutxos", vec![lock.clone(), Value::Number(20_001)])), -32602);
    assert_eq!(
        error_code(&call(rpc.addr, "getutxos", vec![lock, Value::Number(3), Value::String("12".into())])),
        -32602
    );
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// submitshares hands share records to the node without a peer session: a record of the round of the tip is kept
// once, and a record for a parent that is not recent is ignored. The result counts the call's records the node holds
// for the round, new or already held: a pool asking three verifiers at once got 1 from the first and 0 from the
// others (which had the record by relay already), read that as stale, and its quorum never agreed.
#[test]
fn submitshares_keeps_the_records_of_a_recent_parent() {
    let dir = temp_dir("rpc-shares");
    let node = open(&dir);
    let blocks = add_chain(&node, 3);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let tip = Value::String(hex(&blocks[2].id()));
    let record = |n: u8| {
        let mut bytes = [n; 48];
        bytes[..4].copy_from_slice(&[0, 0, 0x03, 0]); // rflags 0x03: regtest binds from genesis
        bytes[4..12].copy_from_slice(&(blocks[2].header.time + 200).to_le_bytes());
        Value::String(hex(&bytes))
    };
    let two = Value::Array(vec![record(1), record(2)]);
    assert_eq!(result(&call(rpc.addr, "submitshares", vec![tip.clone(), two.clone()])).as_i64(), Some(2));
    assert_eq!(
        result(&call(rpc.addr, "submitshares", vec![tip.clone(), two.clone()])).as_i64(),
        Some(2),
        "records held already count: every verifier of a pool answers the same"
    );
    let old = Value::String(hex(&blocks[0].id()));
    assert_eq!(result(&call(rpc.addr, "submitshares", vec![old, two])).as_i64(), Some(0), "not a recent parent");

    assert_eq!(error_code(&call(rpc.addr, "submitshares", vec![tip.clone()])), -32602);
    assert_eq!(error_code(&call(rpc.addr, "submitshares", vec![tip.clone(), Value::Array(vec![])])), -32602);
    let short = Value::Array(vec![Value::String("00".repeat(47))]);
    assert_eq!(error_code(&call(rpc.addr, "submitshares", vec![tip, short])), -22);
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// submitblock connects a whole block handed over JSON-RPC, and getjob gives the transactions and the share list of a
// job of the work service. A submission on a job the node does not keep has its own result code.
#[test]
fn submitblock_and_getjob() {
    let dir = temp_dir("rpc-submitblock");
    let node = open(&dir);
    let blocks = add_chain(&node, 2);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");

    let next = Builder::on(&blocks).next(600);
    let sent = call(rpc.addr, "submitblock", vec![Value::String(hex(&next.encode()))]);
    assert_eq!(result(&sent).as_str().unwrap(), hex(&next.id()));
    assert_eq!(node.height(), 3);
    assert_eq!(node.tip_id(), next.id());
    // the same block again is known, not an error
    let again = call(rpc.addr, "submitblock", vec![Value::String(hex(&next.encode()))]);
    assert_eq!(result(&again).as_str().unwrap(), hex(&next.id()));
    assert_eq!(error_code(&call(rpc.addr, "submitblock", vec![Value::String("zz".into())])), -22);
    assert_eq!(error_code(&call(rpc.addr, "submitblock", vec![Value::String("00".into())])), -22);
    // a call that carries a block of the largest size is read: this one is answered, with the error of its content
    assert_eq!(error_code(&call(rpc.addr, "submitblock", vec![Value::String("00".repeat(1_000_000))])), -22);
    // a block whose parent the node does not have
    let mut orphan = Builder::on(&blocks).next(601);
    orphan.header.parent = [0x33; 32];
    assert_eq!(error_code(&call(rpc.addr, "submitblock", vec![Value::String(hex(&orphan.encode()))])), -26);

    let t = now();
    let id = node.make_job(demo::MINER_LOCK, 0, t).expect("job");
    let response = call(rpc.addr, "getjob", vec![Value::Number(id as i64)]);
    let job = result(&response);
    assert_eq!(job.get("id").unwrap().as_i64(), Some(id as i64));
    assert_eq!(job.get("height").unwrap().as_i64(), Some(4));
    assert_eq!(job.get("parent").unwrap().as_str().unwrap(), hex(&next.id()));
    assert_eq!(job.get("transactions").unwrap().as_array().unwrap().len(), 0);
    assert_eq!(job.get("shares").unwrap().as_array().unwrap().len(), 0);
    assert_eq!(error_code(&call(rpc.addr, "getjob", vec![Value::Number(id as i64 + 1000)])), -5);
    assert_eq!(error_code(&call(rpc.addr, "getjob", vec![])), -32602);

    // result code 4 for a job the node does not keep, 1 for a bad submission on a known job
    assert_eq!(node.accept_submit(id + 1000, &[0u8; 16], t, 1), Err(4));
    assert_eq!(node.accept_submit(id, &[0u8; 3], t, 1), Err(1));
    // a session that connects takes the newest job, and ids do not start at 1
    assert_eq!(node.current_job(demo::MINER_LOCK, 0, t + 5), Ok(id));
    assert_ne!(node.current_job(demo::MINER_LOCK, 0, t + 31), Ok(id), "an old job is replaced");
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// A call is served when it arrives: 100 calls in a row, each on its own connection, take well under the
// 5 s that a 50 ms wait before each accept would cost. Dropping the handle then ends the accept thread.
#[test]
fn calls_in_a_row_are_served_without_a_wait() {
    let sk = MlDsa65Key::from_seed([5u8; 32]);
    let dir = temp_dir("rpc-fast");
    let _ = lock_of(&sk);
    let node = open(&dir);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let start = std::time::Instant::now();
    for _ in 0..100 {
        assert_eq!(result(&call(rpc.addr, "getblockcount", vec![])).as_i64(), Some(0));
    }
    let took = start.elapsed();
    assert!(took < std::time::Duration::from_millis(2500), "100 calls took {took:?}");
    let addr = rpc.addr;
    drop(rpc);
    assert!(TcpStream::connect(addr).is_err(), "the listener is closed once the handle is dropped");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// getmodel's `syncing`: true while a peer has shown a height more than one block above the node's, as
// Bitcoin Core compares its blocks with the best header it knows; `peerheight` is that height. Meaning only "below a
// sync point", it would let a ledger node 30 blocks behind its peers report itself synced.
#[test]
fn getmodel_reports_syncing_while_a_peer_is_ahead() {
    let dir = temp_dir("rpc-syncing");
    let node = open(&dir);
    extend(&node, 3, 600);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let syncing = |addr| {
        let r = call(addr, "getmodel", vec![]);
        let m = r.get("result").cloned().expect("result");
        (m.get("syncing").and_then(Value::as_bool), m.get("peerheight").and_then(Value::as_i64))
    };
    assert_eq!(syncing(rpc.addr), (Some(false), Some(0)), "no peer: synced");
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let _peer = common::wire::connect(&node, listen.addr, 1, 50);
    assert!(
        common::wait_for(|| syncing(rpc.addr) == (Some(true), Some(50)), 15),
        "a peer at 50: {:?}",
        syncing(rpc.addr)
    );
    drop(_peer);
    drop(listen);
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// Exercise the exchange RPC lifecycle with an isolated regtest key and no
// external network. Consensus replay is tested by ledger_resync.
#[test]
fn ledger_payment_pending_confirmed_then_restarted() {
    payment_reorg(false);
}

#[test]
fn ledger_payment_with_ticket_validation_and_disk_reopen() {
    payment_reorg(true);
}

fn payment_reorg(check: bool) {
    let sk = MlDsa65Key::from_seed([9u8; 32]);
    let dir = temp_dir("ledger-payment");
    let reopen = || {
        Node::open(nb_node::NodeConfig {
            network: common::test_network(),
            data_dir: dir.clone(),
            verify_pow: check,
            ledger: true,
        })
        .unwrap()
    };
    let node = reopen();
    let mut b = Builder::new();
    b.state.verify_pow = check;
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
        outputs: vec![TxOut { amount: spent.amount - 100_000_000, lock_type: LOCK_MLDSA65, lock_data: [0x55; 32] }],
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
    let mut alternative = Builder::on(&(1..=node.height()).map(|h| node.block_at(h).unwrap()).collect::<Vec<_>>());
    alternative.state.verify_pow = check;
    let payment = b.next_with(600, None, vec![tx.clone()]);
    let hash = payment.id();
    node.accept_block(payment).unwrap();
    let height = node.height();
    node.accept_block(b.next(600)).unwrap();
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
    // A deposit once seen with two confirmations can be disconnected.
    // Check the old height again after a heavier branch and a cold restart.
    let replacement = alternative.next(601);
    let other_hash = replacement.id();
    restored.accept_block(replacement).unwrap();
    for block in alternative.blocks(3, 600) {
        restored.accept_block(block).unwrap();
    }
    assert_eq!(restored.tip_id(), alternative.state.tip_id());
    let disconnected = |addr| {
        let at = Value::Number(height as i64);
        let canonical = call(addr, "getblockhash", vec![at.clone()]);
        assert_eq!(result(&canonical).as_str(), Some(hex(&other_hash).as_str()));
        let tx = call(addr, "gettransaction", vec![Value::String(hex(&txid)), at]);
        assert_eq!(error_code(&tx), -5);
    };
    disconnected(rpc.addr);
    drop(rpc);
    drop(restored);
    let restored = reopen();
    let rpc = restored.start_rpc("127.0.0.1:0".parse().unwrap()).unwrap();
    disconnected(rpc.addr);
    let status = |addr| {
        let reply = call(addr, "gettxchainstatus", vec![Value::String(hex(&txid)), Value::Bool(true)]);
        result(&reply).clone()
    };
    assert_eq!(status(rpc.addr).get("confirmations").and_then(Value::as_i64), Some(0));
    let again = alternative.next_with(600, None, vec![tx]);
    let new_hash = again.id();
    restored.accept_block(again).unwrap();
    let receipt = status(rpc.addr);
    assert_eq!(receipt.get("block").and_then(Value::as_str), Some(hex(&new_hash).as_str()));
    assert_eq!(receipt.get("confirmations").and_then(Value::as_i64), Some(1));
    assert!(receipt.get("proof").and_then(Value::as_object).is_some());
    assert_ne!(new_hash, hash);
    drop(rpc);
    drop(restored);
    let _ = std::fs::remove_dir_all(dir);
}
