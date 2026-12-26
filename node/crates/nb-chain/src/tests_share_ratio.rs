//! The scheduled `SHARE_RATIO` change (`share_ratio_at`) and the smaller state-checkpoint cadence, on regtest.
//!
//! These guard the mainnet change of 2026-12-26: from an activation height the share ratio drops (fewer shares per
//! block, so the node keeps up with submissions) and `checkpoint_every` falls to speed restarts. The change is
//! height-gated, so blocks below the activation stay valid at the old ratio. The danger is a chain split at the
//! boundary if producer and validator disagree on which ratio a block uses, so every test here mines a chain across
//! the activation and then revalidates it on a fresh node: the two must agree, block for block.

use crate::block::ShareRecord;
use crate::demo;
use crate::model::ProofError;
use crate::params::{ChainParams, MAX_REORG};
use crate::state::{ChainError, ChainState};

const T0: u64 = 1_900_000_000;

/// Regtest params with the base ratio `[4, 2]` and, optionally, a scheduled change to `[2, 1]` from `at`.
fn params(at: Option<u32>) -> ChainParams {
    let mut p = demo::regtest_params_no_growth(T0);
    p.share_ratio = [4, 2];
    p.share_ratio_at = at.map(|h| (h, [2, 1]));
    p
}

fn chain(at: Option<u32>) -> ChainState {
    let mut s = demo::regtest_state(params(at));
    s.verify_pow = false;
    s
}

// The three ratio-derived functions switch exactly at the activation height, for both the pre- and post-stack shape,
// and `None` keeps the base ratio for the whole chain.
#[test]
fn ratio_switches_at_activation() {
    let p = params(Some(5));
    // Below the activation: the base ratio 4 / 2.
    for h in [0, 1, 4] {
        assert_eq!(p.share_ratio(false, h), 4);
        assert_eq!(p.share_ratio(true, h), 2);
        assert_eq!(p.max_listed(false, h), 8);
        assert_eq!(p.max_listed(true, h), 4);
        assert_eq!(p.peer_attempt_budget(false, h), 2 * (1 + 4));
        assert_eq!(p.peer_attempt_budget(true, h), 2 * (1 + 2));
    }
    // At and above the activation: the new ratio 2 / 1.
    for h in [5, 6, 1000] {
        assert_eq!(p.share_ratio(false, h), 2);
        assert_eq!(p.share_ratio(true, h), 1);
        assert_eq!(p.max_listed(false, h), 4);
        assert_eq!(p.max_listed(true, h), 2);
        assert_eq!(p.peer_attempt_budget(false, h), 2 * (1 + 2));
    }
    // No schedule: the base ratio everywhere.
    let base = params(None);
    for h in [0, 5, 1000] {
        assert_eq!(base.share_ratio(false, h), 4);
        assert_eq!(base.max_listed(false, h), 8);
    }
}

// The list cap binds at exactly the activation height. A block's list is capped by its parent's height
// (`max_listed(st_p.stacked, st_p.height)`), and `valid_shares` keys off the tip (the next block's parent) the same
// way, so the two always agree. With the activation at 4, a block whose parent is at height < 4 may list up to 8
// (2 * 4) and one whose parent is at height >= 4 up to 4 (2 * 2). The rejection of an over-long list is covered by
// `tests::share_list_rules`; what is new here is that the cap *value* follows the height.
#[test]
fn list_cap_binds_at_activation() {
    let mut s = chain(Some(4));
    let mut pending: Vec<ShareRecord> = Vec::new();
    let mut saw_old = false;
    let mut saw_new = false;
    for _ in 0..7 {
        // The block about to be mined has the current tip as its parent, so the cap is the tip height's cap.
        let parent_h = s.height();
        let want = s.params.max_listed(false, parent_h);
        assert_eq!(want, if parent_h >= 4 { 4 } else { 8 }, "cap tracks the parent height {parent_h}");
        let listed = s.valid_shares(pending.clone());
        if pending.len() >= want {
            assert_eq!(listed.len(), want, "parent {parent_h}: round trimmed to the cap");
            if parent_h >= 4 {
                saw_new = true;
            } else if parent_h >= 1 {
                saw_old = true;
            }
        }
        // valid_shares already trimmed to the cap, so the producer's own list always connects.
        let (b, extra) = demo::mine(&s, 0, vec![], listed, 600, 12);
        s.connect_block(&b).expect("a list at the cap connects");
        pending = extra;
    }
    assert!(saw_old && saw_new, "exercised both the old cap (8) and the new cap (4) across the activation");
}

// The split-safety test: a chain mined across the activation on one node connects, block for block, on a fresh node.
// A fresh validator that never saw the producer must accept every block — the height-gate makes both sides pick the
// same ratio at every height, so there is no fork at the boundary.
#[test]
fn chain_across_activation_revalidates_on_a_fresh_node() {
    let mut producer = chain(Some(5));
    let mut blocks = Vec::new();
    let mut pending: Vec<ShareRecord> = Vec::new();
    for _ in 0..13 {
        let listed = producer.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&producer, 0, vec![], listed, 600, 6);
        producer.connect_block(&b).expect("producer connects");
        pending = extra;
        blocks.push(b);
    }
    assert!(producer.height() >= 6, "mined past the activation at 5");
    // A fresh node replays the same blocks from genesis.
    let mut validator = chain(Some(5));
    for (i, b) in blocks.iter().enumerate() {
        validator.connect_block(b).unwrap_or_else(|e| panic!("fresh node rejected block {} ({e:?})", i + 1));
    }
    assert_eq!(validator.tip_id(), producer.tip_id(), "same tip");
    assert_eq!(validator.tip_state().model_root, producer.tip_state().model_root, "same model");
    assert_eq!(validator.chain_work(), producer.chain_work(), "same work");
}

// A reorg whose fork point is below the activation and whose tip is above it resolves to one tip on every node — the
// churn we actually saw on mainnet (siblings and 1–3 block reorgs) must not fork the chain across the boundary.
#[test]
fn reorg_across_activation() {
    let mut main = chain(Some(5));
    let mut common = Vec::new();
    let mut pending = Vec::new();
    for _ in 0..13 {
        let listed = main.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&main, 0, vec![], listed, 600, 2);
        main.connect_block(&b).unwrap();
        pending = extra;
        common.push(b);
    }
    // A competing branch that shares only block 1 (below the activation) and diverges with different timing across it.
    let mut fork = chain(Some(5));
    fork.connect_block(&common[0]).unwrap();
    let mut branch = Vec::new();
    let mut fpending = Vec::new();
    for _ in 0..13 {
        let listed = fork.valid_shares(fpending.clone());
        let (b, extra) = demo::mine(&fork, 0, vec![], listed, 601, 2);
        fork.connect_block(&b).unwrap();
        fpending = extra;
        branch.push(b);
    }
    assert_eq!(main.height() - 1, MAX_REORG, "the deepest allowed reorg, fork point below the activation");
    let removed = main.reorg(1, &branch).expect("reorg across the activation");
    assert_eq!(removed.len() as u32, MAX_REORG);
    assert_eq!(main.tip_id(), fork.tip_id());
    assert_eq!(main.tip_state().model_root, fork.tip_state().model_root);
    assert_eq!(main.chain_work(), fork.chain_work());
}

// The smaller state-checkpoint cadence (mainnet's `checkpoint_every` falls from 12 to 6): checkpoints are written at
// multiples of the cadence and a reorg replays from the nearest one. Here the cadence is 6, so a 12-block reorg
// replays from the checkpoint at height 6, not 0 — the restart/reorg path the mainnet change speeds up.
#[test]
fn reorg_replays_from_a_cadence_6_checkpoint() {
    let mut p = params(None);
    p.checkpoint_every = 6;
    let build = |p: &ChainParams| {
        let mut s = demo::regtest_state(p.clone());
        s.verify_pow = false;
        s
    };
    let mut main = build(&p);
    let mut common = Vec::new();
    let mut pending = Vec::new();
    for _ in 0..13 {
        let listed = main.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&main, 0, vec![], listed, 600, 2);
        main.connect_block(&b).unwrap();
        pending = extra;
        common.push(b);
    }
    let mut fork = build(&p);
    fork.connect_block(&common[0]).unwrap();
    let mut branch = Vec::new();
    let mut fpending = Vec::new();
    for _ in 0..13 {
        let listed = fork.valid_shares(fpending.clone());
        let (b, extra) = demo::mine(&fork, 0, vec![], listed, 601, 2);
        fork.connect_block(&b).unwrap();
        fpending = extra;
        branch.push(b);
    }
    let removed = main.reorg(1, &branch).expect("12-block reorg with cadence 6");
    assert_eq!(removed.len() as u32, MAX_REORG);
    assert_eq!(main.tip_id(), fork.tip_id());
    assert_eq!(main.tip_state().model_root, fork.tip_state().model_root);
}

// Gaming check: after the activation a block cannot list more than the new, smaller cap by listing old-ratio-many
// shares. A canonically-ordered list one over `MAX_LISTED(parent height)` is refused once the parent is at or above
// the activation — the tighter cap binds, and the same list would have been fine at the old cap.
#[test]
fn a_list_over_the_new_cap_is_refused_after_activation() {
    // Activation at height 2, so after a few blocks every parent is at or above it (new cap 4 = 2 * new ratio 2).
    let mut s = chain(Some(2));
    let mut pending: Vec<ShareRecord> = Vec::new();
    for _ in 0..4 {
        let listed = s.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&s, 0, vec![], listed, 600, 12);
        s.connect_block(&b).expect("honest block connects");
        pending = extra;
    }
    let parent_h = s.height();
    let cap = s.params.max_listed(false, parent_h);
    assert_eq!(cap, 4, "parent {parent_h} >= activation: the new cap");
    // A canonically-ordered list of cap + 1 real records of the tip's round.
    let q = s.tip().header.parent;
    let bits = s.params.lane_bits(&s.state_at(s.height() - 1).unwrap(), 0).unwrap();
    let mut over = pending.clone();
    over.sort_by_key(|r| r.key(q, bits));
    assert!(over.len() > cap, "the round carries more than the cap");
    over.truncate(cap + 1);
    let (b, _) = demo::mine(&s, 0, vec![], over, 600, 0);
    assert!(
        matches!(s.connect_block(&b), Err(ChainError::Proof(ProofError::Shape(_)))),
        "{} shares, one over the new cap {cap}: refused",
        cap + 1
    );
}
