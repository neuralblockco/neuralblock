//! A full node's sync-point offer follows its tip by time as well as by blocks (a test run: three ledger
//! nodes stuck one block below a stopped chain, offered a sync point at their own height for good).

mod common;

use common::{extend, open, temp_dir};

/// Height of a `wsnapinfo` frame (after the 24-byte message header): `LE32 height ‖ id ‖ …`.
fn offer(frame: &[u8]) -> (u32, [u8; 32]) {
    let p = &frame[24..];
    (u32::from_le_bytes(p[..4].try_into().unwrap()), p[4..36].try_into().unwrap())
}

/// A `getwsnappc` payload: `LE32 height ‖ id ‖ LE32 piece`.
fn piece_request(height: u32, id: &[u8; 32], piece: u32) -> Vec<u8> {
    let mut p = height.to_le_bytes().to_vec();
    p.extend_from_slice(id);
    p.extend_from_slice(&piece.to_le_bytes());
    p
}

// The offer moves to the tip once it is SNAP_REFRESH_SECS (120 s) old even when the tip moved by fewer than
// SNAP_REFRESH blocks, and the offer before stays servable for downloads that started on it.
#[test]
fn a_stale_offer_moves_to_the_tip_and_the_old_one_stays_servable() {
    let dir = temp_dir("sync-refresh");
    let node = open(&dir);
    extend(&node, 8, 600);
    let (h0, id0) = offer(&node.serve_getwsnap().expect("an offer"));
    assert_eq!(h0, 8);
    extend(&node, 1, 600);
    assert_eq!(offer(&node.serve_getwsnap().unwrap()).0, 8, "one block on: the offer stays");
    std::thread::sleep(std::time::Duration::from_secs(122));
    let (h1, id1) = offer(&node.serve_getwsnap().unwrap());
    assert_eq!(h1, 9, "a stale offer moves to the tip");
    assert!(node.serve_getwsnappc(&piece_request(h1, &id1, 0)).is_some(), "the new offer is served");
    assert!(node.serve_getwsnappc(&piece_request(h0, &id0, 0)).is_some(), "the offer before stays servable");
    assert!(node.serve_getwsnappc(&piece_request(7, &[0; 32], 0)).is_none(), "an offer never made is not");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// An offer whose block left the best chain (a reorganisation) is replaced at once: a test run kept
// offering block 36 after the chain switched to another block 36, every ledger node dropped it ("same block false")
// and asked again, and both stayed below a sync point they could never reach.
#[test]
fn an_offer_of_a_block_no_longer_on_the_chain_is_replaced_at_once() {
    let dir = temp_dir("sync-refresh-reorg");
    let node = open(&dir);
    let blocks = extend(&node, 8, 600);
    let (h0, id0) = offer(&node.serve_getwsnap().expect("an offer"));
    assert_eq!((h0, id0), (8, blocks[7].id()));
    // A heavier branch from block 7: 8' and 9' replace block 8.
    let mut b = common::Builder::on(&blocks[..7]);
    for blk in b.blocks(2, 601) {
        node.accept_block(blk).expect("the branch connects");
    }
    assert_eq!(node.height(), 9);
    assert_ne!(node.block_at(8).map(|b| b.id()), Some(id0), "block 8 was replaced");
    let (h1, id1) = offer(&node.serve_getwsnap().expect("an offer"));
    assert_eq!((h1, id1), (9, node.tip_id()), "the offer moves to the new tip at once, not 120 s later");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
