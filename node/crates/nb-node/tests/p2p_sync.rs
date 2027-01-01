// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Two-node tests of the peer-to-peer layer over loopback: initial block
//! download, reorganisation to a heavier branch, restart, transaction relay and
//! peer lookup by address. `verify_pow` is false so that blocks need no ticket
//! search; every other header and body rule runs.

mod common;

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use common::{Builder, extend, open, open_with, prefix_blocks, temp_dir, test_network, wait_for};
use nb_chain::params::COINBASE_MATURITY;
use nb_chain::state::OutPoint;
use nb_chain::tx::{LOCK_MLDSA65, MlDsa65Key, Transaction, TxIn, TxOut};
use nb_node::Node;

fn lock_of(sk: &MlDsa65Key) -> [u8; 32] {
    sk.lock_data()
}

// A fresh node downloads the whole chain from its peer through
// getblocks/inv/getdata/block, in batches.
#[test]
fn node_b_converges_on_node_a() {
    let dir_a = temp_dir("sync-a");
    let dir_b = temp_dir("sync-b");
    let a = open(&dir_a);
    let prefix = prefix_blocks(4);
    for block in &prefix {
        a.accept_block(block.clone()).expect("connect");
    }
    assert_eq!(a.height(), 4);
    let b = open(&dir_b);
    assert_eq!(b.height(), 0);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    let synced = wait_for(|| b.height() == 4 && b.tip_id() == a.tip_id(), 15);
    if !synced {
        eprintln!("A height {} tip {:02x?}", a.height(), &a.tip_id()[..4]);
        eprintln!("B height {} tip {:02x?}", b.height(), &b.tip_id()[..4]);
        eprintln!("B peers {:?}", b.peer_info());
        eprintln!("A peers {:?}", a.peer_info());
        eprintln!("B headers? block1 present {}", b.block(&prefix[0].id()).is_some());
    }
    assert!(synced, "B did not sync");
    assert_eq!(b.block_at(4).unwrap().id(), a.block_at(4).unwrap().id());
    drop(handle);
    drop(b);
    drop(a);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// A node on a shorter branch switches to the heavier branch of its peer and
// keeps the choice after a restart.
#[test]
fn a_longer_branch_replaces_the_tip() {
    let dir_a = temp_dir("reorg-a");
    let dir_b = temp_dir("reorg-b");
    let a = open(&dir_a);
    let b = open(&dir_b);
    let prefix = prefix_blocks(2);
    for block in &prefix {
        a.accept_block(block.clone()).expect("a prefix");
        b.accept_block(block.clone()).expect("b prefix");
    }
    // From the same fork, A builds two blocks and B builds three.
    extend(&a, 2, 601);
    extend(&b, 3, 602);
    assert_eq!(a.height(), 4);
    assert_eq!(b.height(), 5);
    assert_ne!(a.tip_id(), b.tip_id());
    let old_tip = a.tip_id();
    let handle = b.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    a.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| a.height() == 5 && a.tip_id() == b.tip_id(), 15), "A did not reorg");
    assert_ne!(a.tip_id(), old_tip);
    assert_eq!(a.block_at(5).unwrap().id(), b.block_at(5).unwrap().id());
    assert_eq!(a.block_at(2).unwrap().id(), prefix[1].id());
    let tip = b.tip_id();
    drop(handle);
    drop(a);
    drop(b);
    let a2 = open(&dir_a);
    assert_eq!(a2.height(), 5);
    assert_eq!(a2.tip_id(), tip);
    drop(a2);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// A relayed block whose parent the node lacks: the node asks its sender for the missing blocks. After a race, A and B
// are connected on the same tip; A then takes the other branch, whose first block it did not announce (a side block
// is not), and relays only the new tip.
#[test]
fn a_relayed_block_without_its_parent_brings_the_missing_blocks() {
    let dir_a = temp_dir("orphan-a");
    let dir_b = temp_dir("orphan-b");
    let a = open(&dir_a);
    let b = open(&dir_b);
    let mut blocks = prefix_blocks(2);
    blocks.push(Builder::on(&blocks).next(600));
    for block in &blocks {
        a.accept_block(block.clone()).expect("a");
        b.accept_block(block.clone()).expect("b");
    }
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| a.peer_info().iter().any(|p| p.handshake) && b.peer_info().iter().any(|p| p.handshake), 15));
    // the handshake asks for blocks once: let that exchange end, so that only the relay below can bring the branch
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(b.tip_id(), blocks[2].id());

    let mut side = Builder::on(&blocks[..2]);
    let other3 = side.next(601);
    let other4 = side.next(600);
    a.accept_block(other3).expect("side block");
    assert_eq!(a.tip_id(), blocks[2].id(), "equal work keeps the tip");
    a.accept_block(other4.clone()).expect("heavier branch");
    assert_eq!(a.tip_id(), other4.id());
    assert!(wait_for(|| b.tip_id() == other4.id(), 15), "B did not fetch the parent of the relayed block");
    assert_eq!(b.height(), 4);
    drop(handle);
    drop(a);
    drop(b);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// A peer that asks for headers in a loop and reads no answer does not delay the relay of a block to another peer.
#[test]
fn a_peer_that_reads_nothing_does_not_delay_the_relay_of_a_block() {
    use nb_node::p2p::encode_message;
    use std::io::Write;
    let dir_a = temp_dir("stall-a");
    let dir_b = temp_dir("stall-b");
    let a = open(&dir_a);
    let b = open(&dir_b);
    let blocks = prefix_blocks(40);
    for block in &blocks {
        a.accept_block(block.clone()).expect("a");
        b.accept_block(block.clone()).expect("b");
    }
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");

    // the first session of A: a version, a verack, then getheaders from the genesis block without end
    let magic = test_network().magic;
    let genesis = test_network().genesis.id();
    let mut version = Vec::new();
    version.extend_from_slice(&test_network().protocol_version.to_le_bytes());
    version.extend_from_slice(&0u32.to_le_bytes());
    version.extend_from_slice(&7u64.to_le_bytes());
    version.extend_from_slice(&genesis);
    version.extend_from_slice(&0u16.to_le_bytes());
    version.push(1); // services: a full node
    version.push(0); // empty user agent
    let mut locator = vec![1u8];
    locator.extend_from_slice(&genesis);
    let mut silent = std::net::TcpStream::connect(handle.addr).expect("dial");
    silent.write_all(&encode_message(magic, "version", &version).unwrap()).unwrap();
    silent.write_all(&encode_message(magic, "verack", &[]).unwrap()).unwrap();
    let ask = encode_message(magic, "getheaders", &locator).unwrap();
    // The listener handle stops accepting connections. Existing sessions own their sockets.
    let shutdown = silent.try_clone().expect("clone silent peer socket");
    let flood = std::thread::spawn(move || while silent.write_all(&ask).is_ok() {});
    assert!(wait_for(|| a.peer_info().iter().any(|p| p.handshake), 15));

    b.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| a.peer_info().iter().filter(|p| p.handshake).count() == 2, 15));
    // long enough for the answers to fill the socket of the silent peer and for its session to be held
    std::thread::sleep(Duration::from_secs(2));

    let next = Builder::on(&blocks).next(600);
    let sent = Instant::now();
    a.accept_block(next.clone()).expect("block 41");
    assert!(sent.elapsed() < Duration::from_millis(500), "accepting the block waited {:?}", sent.elapsed());
    assert!(wait_for(|| b.tip_id() == next.id(), 2), "the block reached B after more than 2 s");
    // Release a blocked writer only after both relay assertions have passed.
    let _ = shutdown.shutdown(std::net::Shutdown::Both);
    drop(handle);
    drop(a);
    drop(b);
    flood.join().expect("silent peer writer");
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// A relay with 200 peers that read and 5 that ask without end and read nothing: 30 blocks in a row reach every
// reading peer, and no block makes the node wait.
#[test]
fn a_relay_with_many_peers_delivers_every_block() {
    use nb_node::p2p::encode_message;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    const READERS: usize = 200;
    const BLOCKS: u32 = 30;
    let dir = temp_dir("load");
    let mut network = test_network();
    network.max_peers = 300;
    let a = open_with(&dir, network, false);
    let blocks = prefix_blocks(40);
    for block in &blocks {
        a.accept_block(block.clone()).expect("a");
    }
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let magic = test_network().magic;
    let genesis = test_network().genesis.id();
    let hello = |nonce: u64| {
        let mut version = Vec::new();
        version.extend_from_slice(&test_network().protocol_version.to_le_bytes());
        version.extend_from_slice(&40u32.to_le_bytes());
        version.extend_from_slice(&nonce.to_le_bytes());
        version.extend_from_slice(&genesis);
        version.extend_from_slice(&0u16.to_le_bytes());
        version.push(1); // services: a full node
        version.push(0); // empty user agent
        let mut stream = TcpStream::connect(handle.addr).expect("dial");
        stream.write_all(&encode_message(magic, "version", &version).unwrap()).unwrap();
        stream.write_all(&encode_message(magic, "verack", &[]).unwrap()).unwrap();
        stream
    };

    let mut locator = vec![1u8];
    locator.extend_from_slice(&genesis);
    let ask = encode_message(magic, "getheaders", &locator).unwrap();
    // a second handle on every socket, to close them at the end
    let mut sockets = Vec::new();
    let floods: Vec<_> = (0..5u64)
        .map(|i| {
            let (mut silent, ask) = (hello(1000 + i), ask.clone());
            sockets.push(silent.try_clone().unwrap());
            std::thread::spawn(move || while silent.write_all(&ask).is_ok() {})
        })
        .collect();

    // each reading peer counts the block announcements it receives
    let announced: Vec<Arc<AtomicUsize>> = (0..READERS).map(|_| Arc::new(AtomicUsize::new(0))).collect();
    let readers: Vec<_> = (0..READERS)
        .map(|i| {
            let (mut stream, count) = (hello(i as u64 + 1), announced[i].clone());
            sockets.push(stream.try_clone().unwrap());
            std::thread::spawn(move || {
                let mut header = [0u8; 24];
                while stream.read_exact(&mut header).is_ok() {
                    let mut payload = vec![0u8; u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize];
                    if stream.read_exact(&mut payload).is_err() {
                        break;
                    }
                    if &header[4..8] == b"inv " && payload.len() == 34 {
                        count.fetch_add(1, Ordering::Relaxed);
                    }
                }
            })
        })
        .collect();
    assert!(wait_for(|| a.peer_info().iter().filter(|p| p.handshake).count() == READERS + 5, 30), "handshakes");
    std::thread::sleep(Duration::from_secs(2));

    let mut more = Builder::on(&blocks);
    let mut slowest = Duration::ZERO;
    for _ in 0..BLOCKS {
        let block = more.next(600);
        let t = Instant::now();
        a.accept_block(block).expect("block");
        slowest = slowest.max(t.elapsed());
    }
    // The limit is for the relay, not the block check: an unoptimised (debug) build checks a block's attempt several
    // times slower, so it gets more room. A stalled relay would take seconds in either build.
    let limit = Duration::from_millis(if cfg!(debug_assertions) { 3_000 } else { 500 });
    assert!(slowest < limit, "one block made the node wait {slowest:?} (limit {limit:?})");
    let all = || announced.iter().all(|c| c.load(Ordering::Relaxed) == BLOCKS as usize);
    let got = wait_for(all, 10);
    let short = announced.iter().filter(|c| c.load(Ordering::Relaxed) != BLOCKS as usize).count();
    assert!(got, "{short} of {READERS} reading peers did not get the {BLOCKS} announcements");
    for socket in &sockets {
        let _ = socket.shutdown(std::net::Shutdown::Both);
    }
    drop(handle);
    drop(a);
    for t in floods.into_iter().chain(readers) {
        let _ = t.join();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// The block log replays to the same height.
#[test]
fn the_chain_survives_a_restart() {
    let dir = temp_dir("restart");
    {
        let node = open(&dir);
        let prefix = prefix_blocks(3);
        for block in prefix {
            node.accept_block(block).expect("connect");
        }
        assert_eq!(node.height(), 3);
    }
    let node = open(&dir);
    assert_eq!(node.height(), 3);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A node whose block 1 pays `sk`, with 101 more blocks so that the output is mature, a builder on its chain, and a
/// signed spend of that output.
fn node_with_a_spend(tag: &str, sk: &MlDsa65Key) -> (Node, PathBuf, Builder, Transaction) {
    let dir = temp_dir(tag);
    let node = open(&dir);
    let mut b = Builder::new();
    let first = b.next_with(600, Some(lock_of(sk)), Vec::new());
    node.accept_block(first.clone()).expect("connect");
    for block in b.blocks(COINBASE_MATURITY as usize + 1, 600) {
        node.accept_block(block).expect("connect");
    }
    let op = OutPoint { txid: first.txs[0].txid(), index: 0 };
    let spent = node.utxo(&op).expect("utxo").as_txout();
    let mut tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: op.txid, prev_index: op.index, witness: Vec::new() }],
        outputs: vec![TxOut {
            amount: spent.amount - 100_000_000,
            lock_type: LOCK_MLDSA65,
            lock_data: lock_of(&MlDsa65Key::from_seed([7u8; 32])),
        }],
    };
    tx.inputs[0].witness = sk.witness(&tx.sighash(&node.chain_id(), 0, &spent), [0u8; 32]);
    (node, dir, b, tx)
}

// A signed spend of the genesis output, accepted by A after COINBASE_MATURITY + 1 blocks (the
// coinbase has matured), is announced to B and fetched by `getdata`.
#[test]
fn a_transaction_relays_to_the_second_node() {
    let sk = MlDsa65Key::from_seed([9u8; 32]);
    let (a, dir_a, _, tx) = node_with_a_spend("tx-a", &sk);
    let dir_b = temp_dir("tx-b");
    let b = open(&dir_b);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| b.height() == COINBASE_MATURITY + 2, 20), "B did not sync");
    let txid = a.submit_tx(tx).expect("submit");
    assert!(wait_for(|| b.has_tx(&txid), 10), "transaction did not relay");
    drop(handle);
    drop(a);
    drop(b);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// A transaction handed to a node that has no peer is announced again, and is no longer once a peer asked for it.
#[test]
fn a_transaction_submitted_without_a_peer_is_announced_again() {
    let sk = MlDsa65Key::from_seed([9u8; 32]);
    let (a, dir_a, _, tx) = node_with_a_spend("resend-a", &sk);
    let txid = a.submit_tx(tx).expect("submit");
    let dir_b = temp_dir("resend-b");
    let b = open(&dir_b);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| b.height() == COINBASE_MATURITY + 2, 20), "B did not sync");
    assert!(!b.has_tx(&txid), "the only announcement was made before B connected");
    assert_eq!(a.resend_unasked(), 1);
    assert!(wait_for(|| b.has_tx(&txid), 10), "the transaction was not announced again");
    assert!(wait_for(|| a.resend_unasked() == 0, 10), "B asked for it: nothing is left to announce");
    drop(handle);
    drop(a);
    drop(b);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// The transaction of a block that a heavier branch removes returns to the mempool, and leaves it again when a block
// of the new branch holds it.
#[test]
fn a_transaction_of_a_removed_block_returns_to_the_mempool() {
    let sk = MlDsa65Key::from_seed([9u8; 32]);
    let (node, dir, mut chain, tx) = node_with_a_spend("reorg-tx", &sk);
    let txid = tx.txid();
    let mut side = Builder::of(&node);
    node.accept_block(chain.next_with(600, None, vec![tx.clone()])).expect("block with the transaction");
    assert!(!node.has_tx(&txid));
    // two blocks without it on the tip of node_with_a_spend (height COINBASE_MATURITY + 2)
    let other = side.next(601);
    let next = side.next(600);
    node.accept_block(other).expect("side block");
    node.accept_block(next.clone()).expect("heavier branch");
    assert_eq!((node.height(), node.tip_id()), (COINBASE_MATURITY + 4, next.id()));
    assert!(node.has_tx(&txid), "the transaction of the removed block is in the mempool again");
    node.accept_block(side.next_with(600, None, vec![tx])).expect("block with the transaction");
    assert!(!node.has_tx(&txid));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// The dialled address, not only the count, identifies a connected peer.
#[test]
fn a_dialled_peer_is_visible_by_address() {
    // The seed connector of the daemon polls `is_peer_connected` with the dialled address.
    let dir_a = temp_dir("addr-a");
    let dir_b = temp_dir("addr-b");
    let a = open(&dir_a);
    let b = open(&dir_b);
    let handle = b.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    assert!(!a.is_peer_connected(&handle.addr));
    a.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| a.is_peer_connected(&handle.addr), 10), "the dialled peer is not visible");
    drop(handle);
    drop(a);
    drop(b);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

// New blocks are announced with their headers (BIP 130): a peer's height follows them, not only the height it had at
// the handshake (otherwise a ledger node far behind would never learn how far, and never take a sync point).
#[test]
fn a_peers_height_follows_its_announced_headers() {
    let dir_a = temp_dir("hdr-a");
    let dir_b = temp_dir("hdr-b");
    let a = open(&dir_a);
    let b = open(&dir_b);
    let handle = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    b.connect_peer(handle.addr).expect("connect");
    assert!(wait_for(|| !b.peer_info().is_empty() && !a.peer_info().is_empty(), 15), "no session");
    assert!(b.peer_info().iter().all(|p| p.height == 0), "both start at height 0");
    for block in prefix_blocks(4) {
        a.accept_block(block).expect("connect");
    }
    assert!(
        wait_for(|| b.peer_info().iter().any(|p| p.height >= 4), 15),
        "B's view of A's height did not follow the announced headers: {:?}",
        b.peer_info().iter().map(|p| p.height).collect::<Vec<_>>()
    );
    drop(handle);
    drop(b);
    drop(a);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}
