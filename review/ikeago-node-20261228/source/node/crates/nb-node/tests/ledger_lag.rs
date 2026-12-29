//! Ledger nodes behind the tip (a test run: both ledger nodes stuck for good).
//!
//! 1. A ledger node checks block `X` with chunks of `Σ*(X)`, which a full node must still hold when the ledger node gets
//!    there. The chain keeps only the tip's and its parent's states, so a ledger node two or more blocks behind asked
//!    for a sum no full node held (`count = 0`) and never connected another block. A full node now keeps the sums of
//!    its last `MAX_REORG + 2` blocks on disk, across restarts.
//! 2. A full node served one session at most 900 sync-point pieces in all, so a ledger node that needed a fourth sync
//!    point of 242 pieces on the same session got nothing more. The limit is now per sync point.

mod common;

use std::path::Path;
use std::time::Duration;

use common::{Builder, extend, temp_dir, wait_for, wire};
use nb_node::params::NetworkParams;
use nb_node::{BlockOutcome, Node};
use nb_pow::neuralhash::bind::{BIND_CHUNK, verify_proof};

/// Block target 2^250 and share ratio 16 (as the evidence tests): blocks can be mined and list shares.
fn network() -> NetworkParams {
    let mut n = common::test_network();
    let bits = 0xE380_0000;
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n.chain.share_ratio = [16, 16];
    n
}

fn open(dir: &Path) -> Node {
    common::open_with(dir, network(), true)
}

/// A `getwbind` payload for chunks `idx` of the sum with root `root`.
fn ask(root: [u8; 32], idx: &[u32]) -> Vec<u8> {
    let mut p = root.to_vec();
    p.extend_from_slice(&(idx.len() as u16).to_le_bytes());
    for c in idx {
        p.extend_from_slice(&c.to_le_bytes());
    }
    p
}

/// True when `node` serves chunks `idx` of the sum (`root`, `leaves`) with proofs that hold.
fn serves(node: &Node, root: [u8; 32], leaves: u64, idx: &[u32]) -> bool {
    let Some(reply) = node.serve_wbind(&ask(root, idx)) else { return false };
    if u32::from_le_bytes(reply[32..36].try_into().unwrap()) as u64 != leaves {
        return false; // count 0: not held
    }
    let mut at = 38;
    for &c in idx {
        let nsib = reply[at + 4 + 4 * BIND_CHUNK] as usize;
        let len = 4 + 4 * BIND_CHUNK + 1 + 32 * nsib;
        let proof = &reply[at..at + len];
        if u32::from_le_bytes(proof[..4].try_into().unwrap()) != c || !verify_proof(proof, leaves, &root) {
            return false;
        }
        at += len;
    }
    at == reply.len()
}

#[test]
fn a_full_node_serves_the_bound_sums_of_blocks_well_behind_its_tip() {
    let dir = temp_dir("lag-bind");
    let node = open(&dir);
    let mut b = Builder::with(network());
    b.state.verify_pow = true;
    b.shares = 3;
    let mut sums = Vec::new();
    for _ in 0..14 {
        let blk = b.next(600);
        assert!(matches!(node.accept_block(blk), Ok(BlockOutcome::Connected { .. })));
        let bind = node.tip_state().bind;
        if bind.leaves > 0 {
            sums.push((node.height(), bind.root, bind.leaves));
        }
    }
    assert!(sums.len() >= 10, "most blocks bind to a non-empty sum: {}", sums.len());
    let (h, root, leaves) = sums[0];
    assert!(node.height() >= h + 8, "block {h} is well behind the tip {}", node.height());
    let idx = [0, (leaves / 2) as u32, (leaves - 1) as u32];
    assert!(
        wait_for(|| serves(&node, root, leaves, &idx), 20),
        "Σ* of block {h} is no longer served {} blocks later: a ledger node there is stuck",
        node.height() - h
    );
    // Every recent block's sum, not only the oldest.
    for &(h, root, leaves) in &sums {
        assert!(wait_for(|| serves(&node, root, leaves, &[0]), 20), "Σ* of block {h} not served");
    }
    // After a restart (the full-node crash drill), from disk.
    drop(node);
    let node = open(&dir);
    assert!(serves(&node, root, leaves, &idx), "Σ* of block {h} not served after a restart");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_bound_sum_store_keeps_only_the_recent_sums() {
    use nb_node::bindstore::{BindStore, KEEP};
    let dir = temp_dir("lag-store");
    let node = open(&dir);
    let mut b = Builder::with(network());
    b.state.verify_pow = true;
    b.shares = 3;
    for blk in b.blocks(KEEP + 6, 600) {
        assert!(matches!(node.accept_block(blk), Ok(BlockOutcome::Connected { .. })));
    }
    // The writes run on a worker: wait until none is in progress.
    let bind = dir.join("bind");
    let settled = || {
        let names: Vec<String> = std::fs::read_dir(&bind)
            .map(|d| d.flatten().filter_map(|e| e.file_name().into_string().ok()).collect())
            .unwrap_or_default();
        !names.is_empty() && names.iter().all(|n| n.ends_with(".sum")) && names.len() <= KEEP
    };
    assert!(wait_for(settled, 30), "the store settles at most {KEEP} sums");
    std::thread::sleep(Duration::from_secs(2));
    drop(node);
    let store = BindStore::open(&dir.join("bind"));
    let roots = store.roots();
    assert!(roots.len() <= KEEP, "{} sums kept, at most {KEEP}", roots.len());
    assert!(roots.len() >= KEEP - 2, "the recent sums are kept: {}", roots.len());
    let files = std::fs::read_dir(dir.join("bind")).unwrap().count();
    assert_eq!(files, roots.len(), "no stray files");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A `getwsnappc` payload: `LE32 height ‖ id ‖ LE32 piece`.
fn piece_request(height: u32, id: &[u8], piece: u32) -> Vec<u8> {
    let mut p = height.to_le_bytes().to_vec();
    p.extend_from_slice(id);
    p.extend_from_slice(&piece.to_le_bytes());
    p
}

#[test]
fn the_piece_limit_is_per_sync_point_not_per_session() {
    let dir = temp_dir("lag-serve");
    let node = common::open(&dir);
    extend(&node, 8, 600);
    let first = node.serve_getwsnap().expect("an offer");
    let (h0, id0) = (u32::from_le_bytes(first[24..28].try_into().unwrap()), first[28..60].to_vec());
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let mut s = wire::connect(&node, listen.addr, 0, 0);
    // More requests of one sync point than the limit: the first SERVE_LIMIT are served, the rest ignored.
    let limit = nb_node::sync::SERVE_LIMIT;
    for _ in 0..limit + 5 {
        assert!(wire::send(&mut s, &node, "getwsnappc", &piece_request(h0, &id0, 0)));
    }
    let mut served = 0;
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    while let Some((c, _)) = wire::read_frame(&mut s) {
        if c == "wsnappc" {
            served += 1;
            if served == limit {
                break;
            }
        }
    }
    assert_eq!(served, limit, "the first {limit} requests of a sync point are served");
    let extra = wire::commands_within(&mut s, Duration::from_secs(2)).iter().filter(|c| *c == "wsnappc").count();
    assert_eq!(extra, 0, "requests over the limit for that sync point are ignored");
    // A newer sync point on the same session is served again.
    extend(&node, 4, 600);
    let second = node.serve_getwsnap().expect("a newer offer");
    let (h1, id1) = (u32::from_le_bytes(second[24..28].try_into().unwrap()), second[28..60].to_vec());
    assert!(h1 > h0, "the offer moved to the tip ({h0} -> {h1})");
    assert!(wire::send(&mut s, &node, "getwsnappc", &piece_request(h1, &id1, 0)));
    let got = wire::commands_within(&mut s, Duration::from_secs(5)).iter().filter(|c| *c == "wsnappc").count();
    assert_eq!(got, 1, "a newer sync point is served on a session that used up an older one's limit");
    drop(s);
    drop(listen);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
