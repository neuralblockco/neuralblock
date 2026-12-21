// Adversarial checks of a ledger node's initial sync (the node rules): offers nobody asked for, offers from another
// peer, malformed offers, a piece count that does not fit, tampered pieces, weights that do not match the chain,
// pieces nobody asked for, and the rules that stay checked below the sync point (transactions, commitments, header).
// A sync point never reached, or reached with another block: tests/sync_deadline.rs (its own process, since it sets an
// environment variable).

mod common;

use std::path::Path;

use common::{Builder, open_with, temp_dir, test_network};
use nb_chain::Block;
use nb_node::Node;
use nb_node::node::BlockOutcome;

/// Frames carry a 24-byte header (magic, command, length, checksum).
fn payload(frame: &[u8]) -> Vec<u8> {
    frame[24..].to_vec()
}

fn full(dir: &Path) -> Node {
    open_with(dir, test_network(), true)
}

fn ledger(dir: &Path) -> Node {
    Node::open(nb_node::NodeConfig {
        network: test_network(),
        data_dir: dir.to_path_buf(),
        verify_pow: true,
        ledger: true,
    })
    .expect("ledger node")
}

fn chain(n: usize) -> Vec<Block> {
    let mut b = Builder::new();
    b.state.verify_pow = true;
    b.shares = 3;
    b.blocks(n, 600)
}

/// A full node holding `blocks`.
fn full_with(dir: &Path, blocks: &[Block]) -> Node {
    let a = full(dir);
    for b in blocks {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    a
}

/// `wsnapinfo` with its piece hashes replaced by `hashes`.
fn info_with(info: &[u8], hashes: &[[u8; 32]]) -> Vec<u8> {
    let mut p = info[..36].to_vec();
    p.extend_from_slice(&(hashes.len() as u32).to_le_bytes());
    for h in hashes {
        p.extend_from_slice(h);
    }
    p
}

/// The ledger node asks session `peer` and takes `info` from it.
fn solicit(b: &Node, peer: u64, info: &[u8]) {
    assert!(b.sync_request(peer, 1_000, false).is_some() || b.sync_height().is_some());
    assert!(b.take_wsnapinfo(info, peer));
}

// An offer is taken only as the answer to this node's own request to that peer; a malformed one closes the session.
#[test]
fn offers_nobody_asked_for_are_ignored() {
    let (da, db) = (temp_dir("sa-unasked-a"), temp_dir("sa-unasked-b"));
    let blocks = chain(6);
    let a = full_with(&da, &blocks);
    let info = payload(&a.serve_getwsnap().expect("a full node offers its tip"));
    let b = ledger(&db);
    assert!(b.serve_getwsnap().is_none(), "a ledger node offers no sync point");
    assert!(b.take_wsnapinfo(&info, 9));
    assert_eq!(b.sync_height(), None, "an unasked offer is ignored");
    assert!(b.sync_request(9, 100, false).is_some());
    assert!(b.sync_request(9, 100, false).is_none(), "at most one request per minute");
    assert!(b.take_wsnapinfo(&info, 8));
    assert_eq!(b.sync_height(), None, "an offer from another peer than the one asked is ignored");
    assert!(!b.take_wsnapinfo(&info[..39], 9), "a malformed offer closes the session");
    assert!(b.take_wsnapinfo(&info, 9));
    assert_eq!(b.sync_height(), Some(6));
    assert!(b.sync_request(9, 100, false).is_none(), "no new request while a sync point is held");
    drop((a, b));
    for d in [da, db] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// Below the sync point the money, commitment and header rules still hold: a block that overspends its coinbase, one
// with a wrong history root (tag 3) and one with wrong bits are refused while blocks are connected without their
// attempt checks.
#[test]
fn rules_still_hold_below_the_sync_point() {
    let (da, db) = (temp_dir("sa-rules-a"), temp_dir("sa-rules-b"));
    let blocks = chain(6);
    let a = full_with(&da, &blocks);
    let info = payload(&a.serve_getwsnap().unwrap());
    let b = ledger(&db);
    solicit(&b, 1, &info);
    for blk in &blocks[..3] {
        assert!(matches!(b.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    assert!(b.tip_state().assumed);
    let mut overspend = blocks[3].clone();
    overspend.txs[0].outputs[0].amount += 1;
    overspend.seal();
    assert!(b.accept_block(overspend).is_err(), "a coinbase over its reward is refused");
    let mut tag3 = blocks[3].clone();
    let w = &mut tag3.txs[0].inputs[0].witness;
    let at = w.windows(2).rposition(|p| p == [3, 32]).unwrap() + 2;
    w[at] ^= 1;
    tag3.seal();
    assert!(b.accept_block(tag3).is_err(), "a wrong history root is refused");
    let mut bits = blocks[3].clone();
    bits.header.bits ^= 1;
    assert!(b.accept_block(bits).is_err(), "wrong bits are refused");
    assert!(matches!(b.accept_block(blocks[3].clone()), Ok(BlockOutcome::Connected { .. })));
    drop((a, b));
    for d in [da, db] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// At the sync point: a piece count that does not fit the tip's shape is refused before any download; a piece that
// does not match its hash bans the sender; weights whose hashes an attacker chose but that do not match tag 1 are
// refused; a piece nobody asked for is ignored; the true weights are installed and the node checks fully again.
#[test]
fn the_sync_point_refuses_tampered_snapshots() {
    let (da, db) = (temp_dir("sa-tamper-a"), temp_dir("sa-tamper-b"));
    let blocks = chain(8);
    let a = full_with(&da, &blocks);
    let info = payload(&a.serve_getwsnap().unwrap());
    let n = u32::from_le_bytes(info[36..40].try_into().unwrap()) as usize;
    let hashes: Vec<[u8; 32]> = info[40..].chunks(32).map(|c| c.try_into().unwrap()).collect();
    let b = ledger(&db);

    // A piece count that does not fit: refused at the sync point.
    let mut more = hashes.clone();
    more.push([7; 32]);
    solicit(&b, 1, &info_with(&info, &more));
    for blk in &blocks {
        assert!(matches!(b.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    assert!(b.tip_state().assumed);
    assert!(b.sync_piece_requests().is_none());
    assert_eq!(b.sync_height(), None, "a piece count that does not fit the tip is refused");

    // A piece nobody asked for, then a tampered piece.
    let piece = |i: u32| {
        let mut req = info[..36].to_vec();
        req.extend_from_slice(&i.to_le_bytes());
        payload(&a.serve_getwsnappc(&req).expect("the full node serves its pieces"))
    };
    let true_piece = piece(0);
    // A fresh ledger node per case (a node asks at most once a minute).
    let dc = temp_dir("sa-tamper-c");
    let c = ledger(&dc);
    solicit(&c, 2, &info);
    for blk in &blocks {
        assert!(matches!(c.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let (from, frames) = c.sync_piece_requests().expect("at the sync point");
    assert_eq!(from, 2);
    assert_eq!(frames.len(), n.min(4));
    if n > 4 {
        let mut unasked = info[..36].to_vec();
        unasked.extend_from_slice(&(n as u32 - 1).to_le_bytes());
        unasked.extend_from_slice(&piece(n as u32 - 1)[40..]);
        assert_eq!(c.take_wsnappc(&unasked), Ok(false), "a piece nobody asked for is ignored");
    }
    let mut bad = true_piece.clone();
    let last = bad.len() - 1;
    bad[last] ^= 1;
    assert!(c.take_wsnappc(&bad).is_err(), "a piece that does not match its hash bans the sender");
    assert_eq!(c.sync_height(), None);
    drop(c);
    let _ = std::fs::remove_dir_all(&dc);

    // An attacker's own weights with matching hashes: refused against tag 1.
    let dd = temp_dir("sa-tamper-d");
    let d = ledger(&dd);
    let mut forged = true_piece.clone();
    let last = forged.len() - 1;
    forged[last] ^= 1;
    let mut forged_hashes = hashes.clone();
    forged_hashes[0] = *blake3::hash(&forged[40..]).as_bytes();
    solicit(&d, 3, &info_with(&info, &forged_hashes));
    for blk in &blocks {
        assert!(matches!(d.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let _ = d.sync_piece_requests().expect("at the sync point");
    let mut result = Ok(false);
    for i in 0..n as u32 {
        let p = if i == 0 { forged.clone() } else { piece(i) };
        result = d.take_wsnappc(&p);
        if i + 1 < n as u32 {
            let _ = d.sync_piece_requests();
        }
    }
    assert!(result.is_err(), "weights that do not match tag 1 are refused, whatever hashes were offered");
    assert!(d.tip_state().assumed);
    drop(d);
    let _ = std::fs::remove_dir_all(&dd);

    // The true weights install, and the node checks fully again.
    let de = temp_dir("sa-tamper-e");
    let e = ledger(&de);
    solicit(&e, 4, &info);
    for blk in &blocks {
        assert!(matches!(e.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let _ = e.sync_piece_requests().expect("at the sync point");
    let mut done = Ok(false);
    for i in 0..n as u32 {
        done = e.take_wsnappc(&piece(i));
        let _ = e.sync_piece_requests();
    }
    assert_eq!(done, Ok(true));
    assert!(!e.tip_state().assumed);
    assert_eq!(e.tip_state().model.weights_root(), a.tip_state().model.weights_root());
    drop((a, b, e));
    for d in [da, db, de] {
        let _ = std::fs::remove_dir_all(d);
    }
}
