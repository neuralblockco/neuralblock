// The minimum share list (the consensus rules): the formula, every exemption, rejection below it, liveness through
// a sibling, and the gaming limits (fake short rounds, fake slow chains, the late halving).

use crate::block::{Block, ShareRecord};
use crate::demo;
use crate::state::{ChainState, HeaderError};

const T0: u64 = 1_900_000_000;
/// The tests' share ratio: a full round needs 20 shares (10 on a slow chain), fine enough to test the boundaries.
const RATIO: u64 = 40;

fn chain(from: Option<u32>) -> ChainState {
    let mut p = demo::regtest_params_no_growth(T0);
    p.share_ratio = [RATIO, RATIO / 2];
    p.min_shares_from = from;
    let mut s = demo::regtest_state(p);
    s.verify_pow = false;
    s
}

/// Mines a block `spacing` seconds after the tip, listing the first `list` of the `pending` records (its parent's
/// round), with `extra` records of its own round. Returns the block, the result of connecting it and its round's records.
fn next(
    s: &mut ChainState,
    pending: &[ShareRecord],
    list: usize,
    spacing: u64,
    extra: usize,
) -> (Block, bool, Vec<ShareRecord>) {
    let shares: Vec<ShareRecord> = s.valid_shares(pending.to_vec()).into_iter().take(list).collect();
    assert_eq!(shares.len(), list.min(pending.len()), "enough records to list");
    let (b, round) = demo::mine(s, 0, vec![], shares, spacing, extra);
    let ok = s.connect_block(&b).is_ok();
    (b, ok, round)
}

/// A chain of `n` honest blocks at `spacing`, each listing every share of its parent's round (`per` per round).
fn honest(s: &mut ChainState, n: usize, spacing: u64, per: usize) -> Vec<ShareRecord> {
    let mut pending = Vec::new();
    for _ in 0..n {
        let (_, ok, round) = next(s, &pending, pending.len(), spacing, per);
        assert!(ok, "an honest block at height {} connects", s.height() + 1);
        pending = round;
    }
    pending
}

/// The minimum of a block found `after` seconds after the tip.
fn kmin(s: &ChainState, after: u64) -> crate::MinShares {
    let h = s.height();
    s.params.min_shares(h + 1, s.tip_time() + after, &s.tip_state(), &s.state_at(h - 1).unwrap())
}

#[test]
fn the_minimum_scales_with_the_round_and_stops_at_a_full_round() {
    // Rounds of 300, 599, 600 and 1,000 s (the length of the tip's own round decides its child's minimum).
    for (secs, want) in [(300, 10), (599, 19), (600, 20), (1_000, 20)] {
        let (mut s, pending) = setup(4, 600);
        let (_, ok, _) = next(&mut s, &pending, 40, secs, 40);
        assert!(ok);
        let m = kmin(&s, 60);
        assert_eq!(
            (m.kmin, m.exempt, m.slow, m.late, m.round_secs),
            (want, None, false, false, secs as i64),
            "round {secs} s"
        );
    }
}

/// The same honest chain every time (block production is deterministic): `n` blocks at `spacing`.
fn setup(n: usize, spacing: u64) -> (ChainState, Vec<ShareRecord>) {
    let mut s = chain(Some(3));
    let p = honest(&mut s, n, spacing, 40);
    (s, p)
}

#[test]
fn a_block_below_the_minimum_is_invalid_and_at_it_is_valid() {
    let (mut s, pending) = setup(5, 600);
    assert_eq!(kmin(&s, 600).kmin, 20);
    let (_, ok, _) = next(&mut s, &pending, 19, 600, 0);
    assert!(!ok, "19 shares, one below the minimum: refused");
    let (_, ok, _) = next(&mut s, &pending, 0, 600, 0);
    assert!(!ok, "an empty list where shares were due: refused");
    let (b, ok, _) = next(&mut s, &pending, 20, 600, 0);
    assert!(ok, "exactly the minimum: valid");
    assert_eq!(b.shares.len(), 20);
    // The refusal names the rule.
    let mut t = chain(Some(3));
    let p = honest(&mut t, 5, 600, 40);
    let shares: Vec<ShareRecord> = t.valid_shares(p).into_iter().take(5).collect();
    let (b, _) = demo::mine(&t, 0, vec![], shares, 600, 0);
    let e = format!("{:?}", t.connect_block(&b).unwrap_err());
    assert!(e.contains("minimum share list"), "{e}");
}

#[test]
fn exemptions_early_chain_activation_height_and_short_rounds() {
    // Heights 1 and 2: no minimum. Below the activation height: no minimum.
    let mut s = chain(Some(3));
    let (_, ok, _) = next(&mut s, &[], 0, 600, 40);
    assert!(ok, "height 1");
    assert_eq!(kmin(&s, 600).exempt, Some("early"), "height 2");
    let mut late_on = chain(Some(10));
    let p = honest(&mut late_on, 6, 600, 40);
    let (_, ok, _) = next(&mut late_on, &p, 0, 600, 0);
    assert!(ok, "below MIN_SHARES_FROM an empty list is valid");
    // Off entirely (regtest default).
    let mut off = chain(None);
    let p = honest(&mut off, 6, 600, 40);
    assert!(next(&mut off, &p, 0, 600, 0).1, "no minimum when the rule is off");
    // A round shorter than 120 s: no minimum (its list may not be committed in time).
    let mut s = chain(Some(3));
    let p = honest(&mut s, 5, 600, 40);
    let (_, ok, p2) = next(&mut s, &p, 40, 119, 40);
    assert!(ok);
    assert_eq!(kmin(&s, 600).exempt, Some("short-round"));
    assert!(next(&mut s, &p2, 0, 600, 0).1, "after a 119 s round an empty list is valid");
    // 120 s exactly is not short.
    let mut s = chain(Some(3));
    let p = honest(&mut s, 5, 600, 40);
    let (_, _, _) = next(&mut s, &p, 40, 120, 40);
    assert_eq!(kmin(&s, 600).kmin, 4, "120 s: 20 × 120/600");
}

#[test]
fn a_parent_dated_before_its_own_parent_is_a_short_round() {
    // Timestamps need not increase (only the median rule): a negative round length counts as a short round.
    let mut s = chain(Some(3));
    let p = honest(&mut s, 12, 600, 40);
    let shares: Vec<ShareRecord> = s.valid_shares(p).into_iter().collect();
    let mut b = demo::unmined(&s, 0, vec![], shares, 600);
    b.header.time = s.tip_time() - 10;
    assert!(b.header.time > s.median_time(), "still above the median time");
    b.seal();
    s.connect_block(&b).expect("a block dated before its parent but after the median");
    let m = kmin(&s, 600);
    assert_eq!((m.exempt, m.round_secs), (Some("short-round"), -10));
}

#[test]
fn a_slow_chain_needs_a_quarter_round_and_a_late_block_half() {
    // Eleven intervals of 1,300 s (median above 2 × 600): a quarter round (10).
    let (mut s, p) = setup(13, 1_300);
    let m = kmin(&s, 600);
    assert_eq!((m.kmin, m.slow), (10, true), "slow chain: R/4 for a full round");
    assert!(!next(&mut s, &p, 9, 600, 0).1, "9 < 10: refused even on a slow chain");
    assert!(next(&mut s, &p, 10, 600, 0).1);
    // A block dated 2,400 s or more after its parent: half (5); never zero.
    let (mut s, p) = setup(13, 1_300);
    let m = kmin(&s, 2_400);
    assert_eq!((m.kmin, m.late, m.slow), (5, true, true), "slow and late: R/8");
    assert!(!next(&mut s, &p, 4, 2_400, 0).1, "4 < 5: still refused");
    assert!(next(&mut s, &p, 5, 2_400, 0).1);
    // Not slow, late: half of R/2.
    let mut s = chain(Some(3));
    let p = honest(&mut s, 13, 600, 40);
    let m = kmin(&s, 2_400);
    assert_eq!((m.kmin, m.late, m.slow), (10, true, false));
    assert!(!next(&mut s, &p, 0, 2_400, 0).1, "a late block still needs shares");
}

#[test]
fn growth_event_blocks_need_no_shares_with_the_rule_on() {
    // The stack event: blocks a − 1 and a must list none (§10); the minimum does not apply to them, and the chain
    // goes on through the event.
    let mut p = demo::regtest_params(T0);
    p.min_shares_from = Some(3);
    let mut s = demo::regtest_state(p);
    s.verify_pow = false;
    let mut pending: Vec<ShareRecord> = Vec::new();
    let mut saw_event = false;
    for _ in 0..40 {
        let st = s.tip_state();
        let shares = s.valid_shares(pending.clone());
        if st.event_applied {
            saw_event = true;
            assert!(shares.is_empty());
            assert_eq!(kmin(&s, 600).exempt, Some("growth"));
        }
        let (b, extra) = demo::mine(&s, 0, vec![], shares, 600, 4);
        s.connect_block(&b).expect("every block through the stack event connects");
        pending = extra;
        if s.tip_state().stacked && saw_event {
            break;
        }
    }
    assert!(saw_event, "the stack event happened");
}

#[test]
fn liveness_a_round_short_on_shares_is_extended_through_a_sibling() {
    // The tip P's round lost its shares (relay broken): no child of P can be valid. A sibling P' (same parent, P's own
    // list) mined later adds shares to that same round; a child of P' lists them, and the chain moves on through P'.
    let mut main = chain(Some(3));
    let mut fork = chain(Some(3));
    let mut pending = Vec::new();
    for _ in 0..6 {
        let shares: Vec<ShareRecord> = main.valid_shares(pending.clone());
        let (b, round) = demo::mine(&main, 0, vec![], shares, 600, 40);
        main.connect_block(&b).unwrap();
        fork.connect_block(&b).unwrap();
        pending = round;
    }
    let pp_height = main.height();
    let p_list: Vec<ShareRecord> = main.valid_shares(pending.clone());
    let (p, _lost) = demo::mine(&main, 0, vec![], p_list.clone(), 600, 0);
    main.connect_block(&p).unwrap();
    assert_eq!(kmin(&main, 600).kmin, 20);
    let (dead_child, _) = demo::mine(&main, 0, vec![], vec![], 600, 0);
    assert!(main.connect_block(&dead_child).is_err(), "no valid child of P without its round's shares");
    assert_eq!(main.tip_id(), p.id(), "a refused block changes nothing");
    // The sibling: P's list, 900 s after PP; its attempts are shares of the same round.
    let (sibling, round) = demo::mine(&fork, 0, vec![], p_list, 900, 40);
    assert_eq!(sibling.header.parent, p.header.parent);
    fork.connect_block(&sibling).expect("the sibling is valid (P's list, P's round)");
    let listed: Vec<ShareRecord> = fork.valid_shares(round).into_iter().take(30).collect();
    let (child, _) = demo::mine(&fork, 0, vec![], listed, 600, 0);
    fork.connect_block(&child).expect("a child of the sibling lists the round's shares");
    main.reorg(pp_height, &[sibling, child]).expect("the chain moves on through the sibling");
    assert_eq!(main.tip_id(), fork.tip_id());
}

#[test]
fn gaming_a_fake_short_round_is_bounded_and_costs_difficulty() {
    // A producer dates its block P 60 s after PP to exempt its next block. The median rule bounds how early P may be
    // dated, and ASERT makes the blocks after an early-dated one harder. The chain runs ahead of its schedule (500 s
    // blocks), so its target is below the easiest one and moves with the dates (at or behind schedule it stays at the
    // easiest target, regtest's anchor, whatever the date).
    let (mut honest_s, p) = setup(14, 500);
    let (mut cheat, _) = setup(14, 500);
    let shares: Vec<ShareRecord> = cheat.valid_shares(p.clone());
    let (early, _) = demo::mine(&cheat, 0, vec![], shares.clone(), 60, 0);
    cheat.connect_block(&early).unwrap();
    assert_eq!(kmin(&cheat, 600).exempt, Some("short-round"), "the cheat gets its exemption");
    let (fair, _) = demo::mine(&honest_s, 0, vec![], shares, 500, 0);
    honest_s.connect_block(&fair).unwrap();
    let t_cheat = nb_block::Target::from_bits(cheat.next_bits(0).unwrap()).unwrap();
    let t_fair = nb_block::Target::from_bits(honest_s.next_bits(0).unwrap()).unwrap();
    // Compared as 256-bit numbers (the target is little-endian): a smaller target is a harder one. Not by `Work`,
    // whose integer value is 1 for every target near regtest's easiest one.
    let big_endian = |t: &nb_block::Target| {
        let mut b = t.0;
        b.reverse();
        b
    };
    assert!(big_endian(&t_cheat) < big_endian(&t_fair), "early dating raises the difficulty");
    // And it cannot be dated at or below the median time.
    let mut h = demo::unmined(&cheat, 0, vec![], vec![], 1).header;
    h.time = cheat.median_time();
    assert!(matches!(cheat.check_header(&h, h.time + 60), Err(HeaderError::StaleTime)));
}

#[test]
fn gaming_a_fake_slow_chain_or_late_block_needs_timestamps_beyond_the_future_limit() {
    // Real blocks came every 600 s. Dating them 1,300 s apart (to reach the slow chain's smaller minimum) or dating a
    // block 2,400 s after its parent (the late halving) needs timestamps more than 600 s ahead of the node's clock.
    let mut s = chain(Some(3));
    let _ = honest(&mut s, 12, 600, 40);
    let now = s.tip_time() + 60; // the real clock: a minute after the tip
    let mut late = demo::unmined(&s, 0, vec![], vec![], 2_400).header;
    late.time = s.tip_time() + 2_400;
    assert!(matches!(s.check_header(&late, now), Err(HeaderError::FutureTime)), "a late date needs a real delay");
    let mut stretched = demo::unmined(&s, 0, vec![], vec![], 1_300).header;
    stretched.time = s.tip_time() + 1_300;
    assert!(
        matches!(s.check_header(&stretched, now), Err(HeaderError::FutureTime)),
        "stretched intervals run ahead of the clock"
    );
}

// The minimum-share list tracks a scheduled SHARE_RATIO change: `k_full = R/2` uses the grandparent's ratio
// (`share_ratio of the round block P`), so when the ratio is cut at an activation height the required minimum
// falls with it — the throughput cut must not leave the old, now-unmeetable minimum in force. Ratio 40 -> 20 at
// height 5, so a full 600 s round needs 20 shares while the grandparent is below 5 and 10 once it is at or above 5.
#[test]
fn the_minimum_tracks_a_ratio_activation() {
    let mut p = demo::regtest_params_no_growth(T0);
    p.share_ratio = [RATIO, RATIO / 2]; // 40 / 20
    p.share_ratio_at = Some((5, [RATIO / 2, RATIO / 4])); // 20 / 10 from height 5
    p.min_shares_from = Some(3);
    let mut s = demo::regtest_state(p);
    s.verify_pow = false;

    // Up to height 4: the grandparent (height 3) is below the activation, so the full-round minimum is still 20.
    let mut pending = honest(&mut s, 4, 600, 40);
    assert_eq!(s.height(), 4);
    assert_eq!(kmin(&s, 600).kmin, 20, "old ratio: full round needs R/2 = 20");

    // Grow past the activation, carrying each round forward; an honest chain stays valid across the change. From a
    // block whose grandparent is at height >= 5 the minimum is the new R/2 = 10.
    for _ in 0..3 {
        let (_, ok, round) = next(&mut s, &pending, pending.len(), 600, 40);
        assert!(ok, "honest block at height {} connects across the activation", s.height());
        pending = round;
    }
    assert!(s.height() >= 7);
    assert_eq!(kmin(&s, 600).kmin, 10, "new ratio: full round needs the new R/2 = 10");
}

#[test]
fn a_large_share_ratio_cut_caps_the_minimum_at_max_listed_on_the_straddle_block() {
    // A cut of more than 4x (mainnet: 8,800 -> 1,000) makes the old-ratio minimum exceed the NEW MAX_LISTED at the
    // activation block: that block lists its parent's round (old ratio) but may list at most 2 * new_ratio records.
    // The minimum is capped at MAX_LISTED so the straddle block stays minable (otherwise min > max = unminable).
    let mut p = demo::regtest_params_no_growth(T0);
    p.share_ratio = [RATIO, RATIO / 2]; // 40 / 20
    p.min_shares_from = Some(0);
    p.share_ratio_at = Some((6, [4, 2])); // 10x cut from height 6: new MAX_LISTED = 2 * 4 = 8
    let mut s = demo::regtest_state(p);
    s.verify_pow = false;

    // Honest chain to height 5 (one below the activation); below it the old ratio holds and the cap never binds.
    honest(&mut s, 5, 600, 40);
    assert_eq!(s.height(), 5);
    assert_eq!(s.params.max_listed(false, 5), 80, "below the activation MAX_LISTED = 2 * 40");

    // The next block (height 6) is the straddle. Its parent's round used ratio 40 -> uncapped full-round minimum 20,
    // but MAX_LISTED at height 6 is 2 * 4 = 8. The minimum must be capped at 8, not the unminable 20.
    assert_eq!(s.height() + 1, 6, "the next block is the activation height");
    assert_eq!(s.params.max_listed(false, 6), 8, "at the activation MAX_LISTED = 2 * 4");
    let m = kmin(&s, 600);
    assert_eq!(m.kmin, 8, "kmin capped at MAX_LISTED (8), not the old-ratio full-round 20");
    assert!(m.kmin <= s.params.max_listed(false, 6), "the minimum never exceeds what the block may list");
}
