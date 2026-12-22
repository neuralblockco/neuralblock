//! Ledger-node sync edges (the node rules), in the manner of Bitcoin Core's `feature_assumevalid` and
//! `p2p_ibd_stalling`: a checked ledger node must not go back to unchecked blocks because a peer claims to be far
//! ahead, a restart in the middle of a sync, a restart after a deep-invalid resync, malformed and unusable offers,
//! pieces off the offer, the offer kept while the tip moves less than three blocks, and peer kinds as claimed in
//! `version` (who is asked for a sync point).

mod common;

use std::net::IpAddr;
use std::path::Path;
use std::time::Duration;

use common::{Builder, extend, open_with, temp_dir, test_network, wire};
use nb_block::Target;
use nb_chain::{Block, demo};
use nb_node::params::NetworkParams;
use nb_node::{BlockOutcome, Node, NodeConfig, NodeError};

fn payload(frame: &[u8]) -> Vec<u8> {
    frame[24..].to_vec()
}

/// Block target 2^255: a forged block (its attempt fails) is found in a few tries.
fn half_network() -> NetworkParams {
    let mut n = test_network();
    let bits = 0xE780_0000;
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n
}

fn ledger_of(dir: &Path, network: NetworkParams) -> Node {
    Node::open(NodeConfig { network, data_dir: dir.to_path_buf(), verify_pow: true, ledger: true })
        .expect("ledger node")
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

/// A chain without listed shares, mined on the 2^255 target, and a full node holding it: a ledger node checks such
/// blocks fully without any peer (no bound sum, no coded update).
fn checked_setup(tag: &str, n: usize) -> (Builder, Vec<Block>, Node, std::path::PathBuf) {
    let mut b = Builder::with(half_network());
    b.state.verify_pow = true;
    let blocks = b.blocks(n, 600);
    let da = temp_dir(tag);
    let a = open_with(&da, half_network(), true);
    for blk in &blocks {
        assert!(matches!(a.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    (b, blocks, a, da)
}

// Control: a ledger node that checked every block refuses a block whose winning attempt fails.
#[test]
fn a_checked_ledger_node_refuses_a_forged_block() {
    let (b, blocks, a, da) = checked_setup("es-control-a", 4);
    let dl = temp_dir("es-control-l");
    let l = ledger_of(&dl, half_network());
    for blk in &blocks {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    assert!(!l.tip_state().assumed, "every block was checked");
    assert!(matches!(l.accept_block(forged(&b)), Err(NodeError::BadProof(_))));
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// Sync-point poisoning: a ledger node that checks every block is told by one peer that it is a full node 1,000 blocks
// ahead. A node that keeps up with checked blocks asks nobody for a sync point, ignores the offer nobody asked for, and
// refuses a forged block on its tip.
#[test]
fn a_checked_ledger_node_keeps_checking_when_a_peer_claims_to_be_far_ahead() {
    let (b, blocks, a, da) = checked_setup("es-poison-a", 4);
    let dl = temp_dir("es-poison-l");
    let l = ledger_of(&dl, half_network());
    for blk in &blocks {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    assert!(!l.tip_state().assumed);
    let mut info = payload(&a.serve_getwsnap().unwrap());
    info[..4].copy_from_slice(&1_000u32.to_le_bytes());
    assert!(l.sync_request(7, 1_000, false).is_none(), "a node that keeps up asks no peer for a sync point");
    assert!(l.take_wsnapinfo(&info, 7));
    assert_eq!(l.sync_height(), None, "an offer nobody asked for is ignored");
    let x = forged(&b);
    assert!(matches!(l.accept_block(x), Err(NodeError::BadProof(_))), "the forged block is checked and refused");
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

fn quorum_network() -> NetworkParams {
    let mut n = test_network();
    n.sync_min_sources = 2;
    n
}

fn ip(s: &str) -> Option<IpAddr> {
    Some(s.parse().unwrap())
}

// SYNC_MIN_SOURCES = 2: one peer alone, or two peers in one /16, cannot set a sync point; an offer of another block at
// the same height does not count towards it; a second network group completes the quorum, and the pieces come from
// a peer that offered it.
#[test]
fn a_sync_point_needs_offers_from_distinct_network_groups() {
    let (da, dl) = (temp_dir("es-quorum-a"), temp_dir("es-quorum-l"));
    let blocks = Builder::new().blocks(6, 600);
    let a = open_with(&da, test_network(), false);
    for blk in &blocks {
        a.accept_block(blk.clone()).unwrap();
    }
    let info = payload(&a.serve_getwsnap().unwrap());
    let l = ledger_of(&dl, quorum_network());
    for peer in 1..=4 {
        assert!(l.sync_request(peer, 100, false).is_some(), "session {peer} is asked in the round");
    }
    assert!(l.take_wsnapinfo_from(&info, 1, ip("203.0.113.5")));
    assert_eq!(l.sync_height(), None, "one peer alone");
    assert!(l.take_wsnapinfo_from(&info, 2, ip("203.0.7.9")));
    assert_eq!(l.sync_height(), None, "two peers in one /16");
    let mut other = info.clone();
    other[4] ^= 1;
    assert!(l.take_wsnapinfo_from(&other, 3, ip("198.51.100.1")));
    assert_eq!(l.sync_height(), None, "another block at the same height counts apart");
    assert!(l.take_wsnapinfo_from(&info, 4, ip("198.51.100.2")));
    assert_eq!(l.sync_height(), Some(6), "two network groups agree");
    for blk in &blocks {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let (from, _) = l.sync_piece_requests().expect("at the sync point");
    assert!([1, 2, 4].contains(&from), "the pieces come from a peer that offered the sync point, not {from}");
    // Network groups: an IPv6 /32, and an IPv4-mapped address in its IPv4 /16.
    let g = |s: &str| nb_node::sync::netgroup(s.parse().unwrap());
    assert_eq!(g("2001:db8:1::1"), g("2001:db8:ffff::2"));
    assert_ne!(g("2001:db8::1"), g("2001:db9::1"));
    assert_eq!(g("::ffff:203.0.113.5"), g("203.0.9.9"));
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// The release's assume_valid anchor needs one offer: a sync point at the anchor's height and block is taken from a
// single peer even where the quorum is 2.
#[test]
fn the_assume_valid_anchor_needs_one_offer() {
    let (da, dl) = (temp_dir("es-anchor-a"), temp_dir("es-anchor-l"));
    let blocks = Builder::new().blocks(6, 600);
    let a = open_with(&da, test_network(), false);
    for blk in &blocks {
        a.accept_block(blk.clone()).unwrap();
    }
    let info = payload(&a.serve_getwsnap().unwrap());
    let mut n = quorum_network();
    n.assume_valid = Some((6, blocks[5].id()));
    let l = ledger_of(&dl, n);
    assert!(l.sync_request(1, 100, false).is_some());
    assert!(l.take_wsnapinfo_from(&info, 1, ip("203.0.113.5")));
    assert_eq!(l.sync_height(), Some(6));
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// Implausible heights are refused: u32::MAX, and anything past the tip plus twice the blocks the spacing allows since
// the tip's time plus MAX_REORG; a height just under that bound is taken.
#[test]
fn implausible_sync_heights_are_refused() {
    let (da, dl) = (temp_dir("es-far-a"), temp_dir("es-far-l"));
    let blocks = Builder::new().blocks(3, 600);
    let a = open_with(&da, test_network(), false);
    for blk in &blocks {
        a.accept_block(blk.clone()).unwrap();
    }
    let info = payload(&a.serve_getwsnap().unwrap());
    let l = ledger_of(&dl, test_network());
    let bound = l.plausible_sync_height();
    assert!(bound >= 18 && bound < u32::MAX as u64);
    let at = |h: u64| {
        let mut p = info.clone();
        p[..4].copy_from_slice(&(h as u32).to_le_bytes());
        p
    };
    for (peer, h) in [(1u64, u32::MAX as u64), (2, bound + 50)] {
        assert!(l.sync_request(peer, 100, false).is_some());
        assert!(l.take_wsnapinfo(&at(h), peer));
        assert_eq!(l.sync_height(), None, "height {h} past the bound {bound}");
    }
    assert!(l.sync_request(3, 100, false).is_some());
    assert!(l.take_wsnapinfo(&at(bound - 10), 3));
    assert_eq!(l.sync_height(), Some((bound - 10) as u32));
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// Blocks faster than this node's own spacing (an idle network catching up, as on the testnet): a sync point past the
// node's own plausible height is taken when two independent network groups agree on it and it stays within the time
// schedule; a lone peer cannot use that path, and nothing past the schedule cap is taken however many agree.
#[test]
fn a_sync_point_past_the_own_spacing_needs_two_groups_and_the_schedule() {
    let (da, dl) = (temp_dir("es-sched-a"), temp_dir("es-sched-l"));
    let blocks = Builder::new().blocks(3, 600);
    let a = open_with(&da, test_network(), false);
    for blk in &blocks {
        a.accept_block(blk.clone()).unwrap();
    }
    let info = payload(&a.serve_getwsnap().unwrap());
    let at = |h: u64| {
        let mut p = info.clone();
        p[..4].copy_from_slice(&(h as u32).to_le_bytes());
        p
    };
    // A chain whose genesis is a day old and whose tip is the genesis block: the node's own spacing allows about
    // 2 · 144 + 12 blocks, the schedule cap 144 + 480 (as a ledger node whose tip is recent while blocks came fast).
    let recent = |mut n: NetworkParams| {
        n.chain.genesis_time = nb_node::node::now() - 86_400;
        n.genesis = nb_chain::demo::genesis(&n.chain, b"recent genesis");
        n
    };
    let l = ledger_of(&dl, recent(quorum_network()));
    let own = l.plausible_sync_height();
    let cap = l.schedule_cap();
    assert!(cap > own + 100, "the schedule allows more than the node's own spacing ({own}, {cap})");
    let fast = own + 50;
    // A lone peer past the own spacing: recorded, not taken.
    for peer in 1..=4 {
        assert!(l.sync_request(peer, 100, false).is_some());
    }
    assert!(l.take_wsnapinfo_from(&at(fast), 1, ip("203.0.113.5")));
    assert_eq!(l.sync_height(), None, "one group alone cannot go past the own spacing");
    // A second group agrees: taken.
    assert!(l.take_wsnapinfo_from(&at(fast), 2, ip("198.51.100.7")));
    assert_eq!(l.sync_height(), Some(fast as u32), "two independent groups, within the schedule");
    drop(l);
    // Past the schedule cap: refused, whatever the agreement.
    let dl2 = temp_dir("es-sched-l2");
    let l2 = ledger_of(&dl2, recent(quorum_network()));
    let far = l2.schedule_cap() + 10;
    for peer in 1..=3 {
        assert!(l2.sync_request(peer, 100, false).is_some());
    }
    for (peer, addr) in [(1u64, "203.0.113.5"), (2, "198.51.100.7"), (3, "192.0.2.9")] {
        assert!(l2.take_wsnapinfo_from(&at(far), peer, ip(addr)));
    }
    assert_eq!(l2.sync_height(), None, "no agreement takes a sync point past the schedule cap");
    drop((a, l2));
    for d in [da, dl, dl2] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// The schedule cap follows the time since the genesis block: the expected heights plus 40 half-lives of blocks.
#[test]
fn the_schedule_cap_is_the_time_schedule_plus_forty_half_lives() {
    let dl = temp_dir("es-cap");
    let l = ledger_of(&dl, test_network());
    let c = &l.network().chain;
    let spacing = c.target_spacing as u64;
    let since = nb_node::node::now().saturating_sub(c.genesis_time);
    let expected = since / spacing + 40 * (c.half_life as u64).div_ceil(spacing);
    let cap = l.schedule_cap();
    assert!(cap == expected || cap == expected + 1, "{cap} vs {expected} (one block of clock drift allowed)");
    drop(l);
    let _ = std::fs::remove_dir_all(dl);
}

// Blocks faster than a download (as on the testnet: every 10-20 s): a full node replaces its offer every few blocks and
// kept only the one before, so a download in progress lost its offer and stalled. An offer still being downloaded is
// now served after two replacements; one nobody downloads is still let go.
#[test]
fn an_offer_being_downloaded_is_served_after_the_tip_moves_twice() {
    let da = temp_dir("es-retired-a");
    let mut builder = Builder::new();
    let a = open_with(&da, test_network(), false);
    for blk in builder.blocks(6, 600) {
        a.accept_block(blk).unwrap();
    }
    let info = payload(&a.serve_getwsnap().unwrap());
    let (height, id) = (u32::from_le_bytes(info[..4].try_into().unwrap()), info[4..36].to_vec());
    let n = u32::from_le_bytes(info[36..40].try_into().unwrap()) as usize;
    let ask = |piece: u32| {
        let mut p = height.to_le_bytes().to_vec();
        p.extend_from_slice(&id);
        p.extend_from_slice(&piece.to_le_bytes());
        a.serve_getwsnappc(&p)
    };
    assert!(ask(0).is_some(), "the current offer serves its pieces");
    // Two replacements (every SNAP_REFRESH = 3 blocks): the offer leaves `prev`.
    for _ in 0..2 {
        for blk in builder.blocks(3, 600) {
            a.accept_block(blk).unwrap();
        }
        let now = payload(&a.serve_getwsnap().unwrap());
        assert_ne!(u32::from_le_bytes(now[..4].try_into().unwrap()), height, "a newer offer");
    }
    assert!(ask((n.saturating_sub(1)) as u32).is_some(), "still served while its download goes on");
    // An offer never downloaded is let go after two replacements, as before.
    let idle = payload(&a.serve_getwsnap().unwrap());
    let idle_h = u32::from_le_bytes(idle[..4].try_into().unwrap());
    for _ in 0..2 {
        for blk in builder.blocks(3, 600) {
            a.accept_block(blk).unwrap();
        }
        let _ = a.serve_getwsnap().unwrap();
    }
    let mut p = idle_h.to_le_bytes().to_vec();
    p.extend_from_slice(&idle[4..36]);
    p.extend_from_slice(&0u32.to_le_bytes());
    assert!(a.serve_getwsnappc(&p).is_none(), "an offer nobody downloads is not kept");
    drop(a);
    let _ = std::fs::remove_dir_all(da);
}

// Gaming: a peer asks for one piece of every offer it has seen, each within the stall time, so every replaced offer
// counts as "being downloaded". Each one is a full copy of the weights; kept without a bound they would grow until the
// node runs out of memory. Only the RETIRED_MAX newest retired offers are kept: the oldest touched offer goes.
#[test]
fn a_peer_touching_every_old_offer_cannot_keep_them_all() {
    let da = temp_dir("es-retired-flood");
    let mut builder = Builder::new();
    let a = open_with(&da, test_network(), false);
    for blk in builder.blocks(6, 600) {
        a.accept_block(blk).unwrap();
    }
    let ask = |height: u32, id: &[u8], piece: u32| {
        let mut p = height.to_le_bytes().to_vec();
        p.extend_from_slice(id);
        p.extend_from_slice(&piece.to_le_bytes());
        a.serve_getwsnappc(&p)
    };
    let mut seen: Vec<(u32, Vec<u8>)> = Vec::new();
    let rounds = nb_node::sync::RETIRED_MAX + 4;
    for _ in 0..rounds {
        let info = payload(&a.serve_getwsnap().unwrap());
        seen.push((u32::from_le_bytes(info[..4].try_into().unwrap()), info[4..36].to_vec()));
        // The attacker touches every offer it has seen, each round.
        for (h, id) in &seen {
            let _ = ask(*h, id, 0);
        }
        for blk in builder.blocks(3, 600) {
            a.accept_block(blk).unwrap();
        }
    }
    let _ = a.serve_getwsnap().unwrap();
    let served = seen.iter().filter(|(h, id)| ask(*h, id, 0).is_some()).count();
    // The current offer, its `prev`, and at most RETIRED_MAX retired ones.
    assert!(served <= nb_node::sync::RETIRED_MAX + 2, "{served} offers still held of {}", seen.len());
    let (newest_h, newest_id) = seen.last().unwrap();
    assert!(ask(*newest_h, newest_id, 0).is_some(), "the newest touched offer is still served");
    let (oldest_h, oldest_id) = &seen[0];
    assert!(ask(*oldest_h, oldest_id, 0).is_none(), "the oldest one is let go despite the requests");
    drop(a);
    let _ = std::fs::remove_dir_all(da);
}

// Restart in the middle of a sync: a ledger node that connected 14 blocks below its sync point (a checkpoint at 12)
// and stops before reaching it must open again on its stored chain.
#[test]
fn a_ledger_node_reopens_in_the_middle_of_its_sync() {
    let mut b = Builder::new();
    b.shares = 3;
    let blocks = b.blocks(14, 600);
    let (da, dl) = (temp_dir("es-restart-a"), temp_dir("es-restart-l"));
    let a = open_with(&da, test_network(), false);
    for blk in &blocks {
        a.accept_block(blk.clone()).unwrap();
    }
    let l = ledger_of(&dl, test_network());
    let mut info = payload(&a.serve_getwsnap().unwrap());
    info[..4].copy_from_slice(&1_000u32.to_le_bytes());
    assert!(l.sync_request(1, 2_000, false).is_some());
    assert!(l.take_wsnapinfo(&info, 1));
    for blk in &blocks {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    assert!(l.tip_state().assumed);
    drop(l);
    let l = Node::open(NodeConfig { network: test_network(), data_dir: dl.clone(), verify_pow: true, ledger: true });
    let l = l.unwrap_or_else(|e| panic!("the syncing ledger node does not open again: {e}"));
    assert_eq!(l.height(), 14);
    assert!(l.tip_state().assumed, "still below its sync point");
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// Restart right after the sync weights were installed (the checkpoint at 12 still holds placeholder weights): the node
// opens at the sync point with the installed weights.
#[test]
fn a_ledger_node_reopens_after_installing_its_sync_weights() {
    let mut b = Builder::new();
    b.shares = 3;
    let blocks = b.blocks(14, 600);
    let (da, dl) = (temp_dir("es-installed-a"), temp_dir("es-installed-l"));
    let a = open_with(&da, test_network(), false);
    for blk in &blocks {
        a.accept_block(blk.clone()).unwrap();
    }
    let info = payload(&a.serve_getwsnap().unwrap());
    let n = u32::from_le_bytes(info[36..40].try_into().unwrap());
    let l = ledger_of(&dl, test_network());
    assert!(l.sync_request(1, 100, false).is_some());
    assert!(l.take_wsnapinfo(&info, 1));
    for blk in &blocks {
        assert!(matches!(l.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let mut done = Ok(false);
    for i in 0..n {
        let _ = l.sync_piece_requests();
        let mut req = info[..36].to_vec();
        req.extend_from_slice(&i.to_le_bytes());
        done = l.take_wsnappc(&payload(&a.serve_getwsnappc(&req).unwrap()));
    }
    assert_eq!(done, Ok(true));
    assert!(!l.tip_state().assumed);
    drop(l);
    let l = ledger_of(&dl, test_network());
    assert_eq!(l.height(), 14);
    assert!(!l.tip_state().assumed, "the recorded weights are installed again");
    assert_eq!(l.tip_state().model.weights_root(), a.tip_state().model.weights_root());
    assert_eq!(l.unchecked_upto(), 14);
    drop((a, l));
    for d in [da, dl] {
        let _ = std::fs::remove_dir_all(d);
    }
}

// Deep-invalid resync: the first start after the marker wipes the chain and keeps `invalid.dat`; the marker is gone,
// so a second start keeps the blocks synced since; the proven-invalid block stays refused across both.
#[test]
fn a_resync_happens_once_and_the_invalid_block_stays_refused() {
    let dir = temp_dir("es-resync-twice");
    let blocks = Builder::new().blocks(45, 600);
    let node = open_with(&dir, test_network(), false);
    for blk in &blocks {
        node.accept_block(blk.clone()).unwrap();
    }
    node.reject_block(blocks[2].id());
    assert_eq!(node.deep_invalid(), Some(blocks[2].id()), "42 blocks deep: past the undo data (37 blocks)");
    drop(node);
    let node = open_with(&dir, test_network(), false);
    assert_eq!(node.height(), 0, "the first start resyncs from genesis");
    for blk in &blocks[..2] {
        node.accept_block(blk.clone()).unwrap();
    }
    drop(node);
    let node = open_with(&dir, test_network(), false);
    assert_eq!(node.height(), 2, "the second start keeps the chain");
    assert!(node.accept_block(blocks[2].clone()).is_err(), "the proven-invalid block is refused");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

fn offer(height: u32, id: &[u8; 32], hashes: &[[u8; 32]]) -> Vec<u8> {
    let mut p = height.to_le_bytes().to_vec();
    p.extend_from_slice(id);
    p.extend_from_slice(&(hashes.len() as u32).to_le_bytes());
    for h in hashes {
        p.extend_from_slice(h);
    }
    p
}

// Offers (`wsnapinfo`) at their edges: shorter than 40 bytes, zero pieces and a length that does not match the count
// close the session; an offer at the node's own height whose tip was checked is not usable; an answer uses up the
// request, so a second offer from the same peer is ignored.
#[test]
fn malformed_and_unusable_offers() {
    let dl = temp_dir("es-offers");
    let l = ledger_of(&dl, test_network());
    assert!(!l.take_wsnapinfo(&[0u8; 39], 1), "short");
    assert!(!l.take_wsnapinfo(&offer(50, &[1; 32], &[]), 1), "zero pieces");
    let mut odd = offer(50, &[1; 32], &[[2; 32]]);
    odd[36..40].copy_from_slice(&2u32.to_le_bytes());
    assert!(!l.take_wsnapinfo(&odd, 1), "count and length disagree");
    assert!(l.sync_request(1, 100, false).is_some());
    assert!(l.take_wsnapinfo(&offer(0, &l.tip_id(), &[[2; 32]]), 1));
    assert_eq!(l.sync_height(), None, "an offer at the checked tip is not a sync point");
    assert!(l.take_wsnapinfo(&offer(50, &[1; 32], &[[2; 32]]), 1));
    assert_eq!(l.sync_height(), None, "the request was answered already");
    drop(l);
    let _ = std::fs::remove_dir_all(&dl);
}

// Pieces (`getwsnappc`) off the offer get nothing: before any offer, past the last piece, another height or block id,
// a payload of 39 or 41 bytes. The offer stays while the tip moves less than three blocks, then follows the tip; the
// offer before stays servable, and older ones while a download still uses them.
#[test]
fn pieces_off_the_offer_are_not_served() {
    let da = temp_dir("es-pieces");
    let a = open_with(&da, test_network(), true);
    extend(&a, 4, 600);
    let req = |h: u32, id: &[u8], piece: u32| {
        let mut p = h.to_le_bytes().to_vec();
        p.extend_from_slice(id);
        p.extend_from_slice(&piece.to_le_bytes());
        p
    };
    assert!(a.serve_getwsnappc(&req(4, &a.tip_id(), 0)).is_none(), "no offer yet");
    let info = payload(&a.serve_getwsnap().unwrap());
    let h = u32::from_le_bytes(info[..4].try_into().unwrap());
    let id = info[4..36].to_vec();
    let n = u32::from_le_bytes(info[36..40].try_into().unwrap());
    assert_eq!(h, 4);
    assert!(a.serve_getwsnappc(&req(h, &id, 0)).is_some());
    assert!(a.serve_getwsnappc(&req(h, &id, n - 1)).is_some());
    assert!(a.serve_getwsnappc(&req(h, &id, n)).is_none(), "past the last piece");
    assert!(a.serve_getwsnappc(&req(h, &id, u32::MAX)).is_none());
    assert!(a.serve_getwsnappc(&req(h + 1, &id, 0)).is_none(), "another height");
    assert!(a.serve_getwsnappc(&req(h, &[0u8; 32], 0)).is_none(), "another block");
    assert!(a.serve_getwsnappc(&req(h, &id, 0)[..39]).is_none());
    let mut longer = req(h, &id, 0);
    longer.push(0);
    assert!(a.serve_getwsnappc(&longer).is_none());
    extend(&a, 2, 600);
    assert_eq!(payload(&a.serve_getwsnap().unwrap()), info, "kept while the tip moved two blocks");
    extend(&a, 1, 600);
    let fresh = payload(&a.serve_getwsnap().unwrap());
    assert_eq!(u32::from_le_bytes(fresh[..4].try_into().unwrap()), 7, "a new offer at the tip three blocks on");
    // The offer before stays servable (a download that started on it finishes); the one before that is gone.
    assert!(a.serve_getwsnappc(&req(h, &id, 0)).is_some(), "the offer before is still served");
    let (h7, id7) = (u32::from_le_bytes(fresh[..4].try_into().unwrap()), fresh[4..36].to_vec());
    extend(&a, 3, 600);
    let newer = payload(&a.serve_getwsnap().unwrap());
    assert_eq!(u32::from_le_bytes(newer[..4].try_into().unwrap()), 10);
    assert!(a.serve_getwsnappc(&req(h7, &id7, 0)).is_some(), "the offer before (7) is served");
    // The one before that (4) served a piece a moment ago: a download still uses it, so it is kept (an offer nobody
    // downloads is let go: an_offer_being_downloaded_is_served_after_the_tip_moves_twice).
    assert!(a.serve_getwsnappc(&req(h, &id, 0)).is_some(), "the one before that (4) is kept while downloaded");
    drop(a);
    let _ = std::fs::remove_dir_all(&da);
}

// Peer kinds as claimed: a ledger node asks a peer for a sync point only if it says it is a full node (services bit
// 0); a peer far ahead that says it is a ledger node is never asked. Each claim shows in the peer list.
#[test]
fn only_peers_claiming_full_are_asked_for_a_sync_point() {
    let dl = temp_dir("es-kinds");
    let l = ledger_of(&dl, test_network());
    let listen = l.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");
    let mut quiet = wire::connect(&l, listen.addr, 0, 1_000);
    let seen = wire::commands_within(&mut quiet, Duration::from_secs(3));
    assert!(seen.iter().any(|c| c == "getblocks"), "{seen:?}");
    assert!(!seen.iter().any(|c| c == "getwsnap"), "a ledger peer was asked for a sync point: {seen:?}");
    let mut loud = wire::connect(&l, listen.addr, 1, 1_000);
    let seen = wire::commands_within(&mut loud, Duration::from_secs(3));
    assert!(seen.iter().any(|c| c == "getwsnap"), "a full peer far ahead was not asked: {seen:?}");
    let peers = l.peer_info();
    assert_eq!(peers.iter().filter(|p| p.handshake && p.full).count(), 1, "{peers:?}");
    assert_eq!(peers.iter().filter(|p| p.handshake && !p.full).count(), 1, "{peers:?}");
    drop((quiet, loud, listen));
    drop(l);
    let _ = std::fs::remove_dir_all(&dl);
}

// Blocks far faster than the target (the easy start): the plausible sync height follows the spacing this node has
// seen, not the target's. With the target spacing a ledger node stuck at 21 refused the real chain's sync point at 146
// for hours.
#[test]
fn the_plausible_sync_height_follows_the_observed_spacing() {
    let d = temp_dir("es-fast");
    let blocks = Builder::new().blocks(14, 20);
    let a = open_with(&d, test_network(), false);
    for blk in &blocks {
        a.accept_block(blk.clone()).unwrap();
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let elapsed = now.saturating_sub(a.tip_state().time);
    assert!(elapsed > 600, "the test needs a tip time well in the past ({elapsed} s)");
    let own = a.height() as u64;
    let with_target = own + 6u64.max(2 * elapsed / 600) + 12;
    let bound = a.plausible_sync_height();
    assert!(bound >= own + 2 * elapsed / 21 + 12, "bound {bound} with blocks every 20 s (target-based {with_target})");
    drop(a);
    let _ = std::fs::remove_dir_all(d);
}
