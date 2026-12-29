//! Tests of the NeuralBlock chain rules on regtest parameters (profile R): mining with shares and the model step,
//! coinbase and treasury, share list rules, header rules, reorganisations with checkpoint replay, growth events, lane
//! rules and a transaction spend. Tests that only need structure turn `verify_pow` off; the model step still runs.

use std::sync::Arc;

use nb_block::Target;

use crate::block::{Block, ShareRecord};
use crate::demo::{self, MINER_LOCK, TREASURY_LOCK};
use crate::model::{EventKind, ProofError};
use crate::params::{COINBASE_MATURITY, ChainParams, MAX_REORG, share_target, subsidy, treasury};
use crate::state::{ChainError, ChainState, HeaderError, OutPoint};
use crate::tests_tx::{key, lock_of, sign_single};
use crate::tx::{LOCK_MLDSA65, Transaction, TxIn, TxOut};
use crate::work::Work;

const T0: u64 = 1_900_000_000;

fn state(pow: bool) -> ChainState {
    let mut s = demo::regtest_state(demo::regtest_params_no_growth(T0));
    s.verify_pow = pow;
    s
}

/// Mines and connects `n` blocks on lane 0, each listing the extra shares of its parent's round. Returns the blocks.
fn grow_chain(s: &mut ChainState, n: usize, shares_per_round: usize) -> Vec<Block> {
    let mut out = Vec::new();
    let mut pending: Vec<ShareRecord> = Vec::new();
    for _ in 0..n {
        let lane = 0;
        let shares = s.valid_shares(pending.clone());
        let (b, extra) = demo::mine(s, lane, vec![], shares, 600, shares_per_round);
        s.connect_block(&b).expect("connect");
        pending = extra;
        out.push(b);
    }
    out
}

// Blocks with shares: the model moves only when shares are listed, chainwork counts the shares, the genesis output is
// unspendable, and the supply invariant holds.
#[test]
fn mining_with_shares_steps_the_model() {
    let mut s = state(true);
    let g_root = s.tip_state().model_root;
    let blocks = grow_chain(&mut s, 3, 3);
    assert_eq!(s.height(), 3);
    assert!(blocks[0].shares.is_empty() && blocks[1].shares.len() == 3 && blocks[2].shares.len() == 3);
    // Two-block delay: M(B) = M_next(P). Blocks 0 and 1 list nothing, so M(1) = M(2) = the genesis model; block 2's
    // list steps M(3) = M_next(2), and block 3's list steps M_next(3).
    assert_eq!(s.state_at(2).unwrap().steps, 0);
    assert_eq!(s.state_at(2).unwrap().model_root, g_root);
    assert_eq!(s.state_at(2).unwrap().bind, crate::ledger::BindRef::EMPTY, "no step yet: the empty bound sum");
    assert_eq!(s.tip_state().steps, 1);
    assert_eq!(s.tip_state().next_steps, 2);
    assert_ne!(s.tip_state().model_root, g_root);
    assert_ne!(s.tip_state().bind.root, [0; 32], "attempts on block 3 bind to the sum of block 2's list");
    assert_eq!(s.tip_state().bind, s.state_at(2).unwrap().bind_next);
    assert_eq!(s.tip_state().a_total, 1 + 4 + 4);
    // Work: three easiest targets (work 1) plus the share work of blocks 2 and 3, three clamped share targets of work 1
    // each, capped at work + floor(work / 4) = 1 per block (the consensus rules).
    let w = Work::of_bits(demo::EASIEST_BITS).unwrap();
    assert_eq!(s.chain_work(), w + w + w + Work([2, 0, 0, 0]));
    // No genesis output in the UTXO set; three coinbases of two outputs each.
    assert_eq!(s.utxos().len(), 6);
    assert_eq!(s.unspent_total(), 3 * subsidy(1) as u128);
    assert!(s.conservation());
}

// Two nodes connecting the same blocks reach identical states (models, roots, work).
#[test]
fn replaying_the_same_blocks_gives_the_same_state() {
    let mut a = state(true);
    let blocks = grow_chain(&mut a, 4, 2);
    let mut b = state(true);
    for blk in &blocks {
        b.check_header(&blk.header, blk.header.time).expect("header");
        b.connect_block(blk).expect("connect");
    }
    assert_eq!(a.tip_state().model_root, b.tip_state().model_root);
    assert_eq!(a.chain_work(), b.chain_work());
    assert_eq!(a.tip_state().model.vector_hash(), b.tip_state().model.vector_hash());
}

// The coinbase must commit to the height and model_root(P) and pay the treasury exactly.
#[test]
fn coinbase_commitment_and_treasury() {
    let mut s = state(false);
    grow_chain(&mut s, 1, 0);
    let h = s.height() + 1;
    let root = s.tip_state().model_root;
    let reward = subsidy(h);
    let t = treasury(h, reward);
    assert_eq!(t, 75 * crate::COIN / 10);
    let mk = |s: &ChainState, cb: Transaction| {
        let (mut b, _) = demo::mine(s, 0, vec![], vec![], 600, 0);
        b.txs[0] = cb;
        b.seal();
        b
    };
    let good = demo::coinbase_with(s.next_commitment(&[]).unwrap(), h, MINER_LOCK, reward - t, b"x");
    // The height and model_root(P) alone: the training commitment is missing (fail-closed).
    let bare = demo::coinbase(h, &root, MINER_LOCK, reward - t, b"x");
    assert!(matches!(s.connect_block(&mk(&s, bare)), Err(ChainError::Proof(ProofError::BadCommitment))));
    let wrong_root = demo::coinbase(h, &[9; 32], MINER_LOCK, reward - t, b"x");
    assert!(matches!(s.connect_block(&mk(&s, wrong_root)), Err(ChainError::BadCoinbase(_))));
    let wrong_height = demo::coinbase(h + 1, &root, MINER_LOCK, reward - t, b"x");
    assert!(matches!(s.connect_block(&mk(&s, wrong_height)), Err(ChainError::BadCoinbase(_))));
    let mut short = good.clone();
    short.outputs[1].amount -= 1;
    assert!(matches!(s.connect_block(&mk(&s, short)), Err(ChainError::BadCoinbase(_))));
    let mut no_treasury = good.clone();
    no_treasury.outputs.pop();
    assert!(matches!(s.connect_block(&mk(&s, no_treasury)), Err(ChainError::BadCoinbase(_))));
    let mut over = good.clone();
    over.outputs[0].amount += 1;
    assert!(matches!(s.connect_block(&mk(&s, over)), Err(ChainError::RewardTooHigh)));
    let mut bad_root = mk(&s, good.clone());
    bad_root.header.merkle_root[0] ^= 1;
    assert!(matches!(s.connect_block(&bad_root), Err(ChainError::BodyRootMismatch)));
    assert_eq!(s.height(), 1);
    let blk = mk(&s, good);
    s.connect_block(&blk).expect("good coinbase");
    assert_eq!(s.utxos().values().filter(|u| u.lock_data == TREASURY_LOCK).count(), 2);
}

// Share lists: key order, duplicates, cap, lanes, height 1, and a share whose ticket misses its target.
#[test]
fn share_list_rules() {
    let mut s = state(false);
    let (b1, extra1) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    // Height 1 lists no share.
    let (mut bad, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    bad.shares = vec![ShareRecord { lane: 0, time: 1, nonce: 1, commit: [0; 28], rflags: 3 }];
    bad.seal();
    assert!(matches!(s.connect_block(&bad), Err(ChainError::Proof(ProofError::Shape(_)))));
    assert!(extra1.is_empty());
    s.connect_block(&b1).unwrap();
    let (b2, extra2) = demo::mine(&s, 0, vec![], vec![], 600, 10);
    s.connect_block(&b2).unwrap();
    let ordered = s.valid_shares(extra2.clone());
    assert_eq!(ordered.len(), s.params.max_listed(false, 0)); // 8 of 10: the cap, 2 R
    let with = |s: &ChainState, list: Vec<ShareRecord>| {
        let (b, _) = demo::mine(s, 0, vec![], list, 600, 0);
        b
    };
    let mut reversed = ordered.clone();
    reversed.reverse();
    assert!(matches!(s.connect_block(&with(&s, reversed)), Err(ChainError::Proof(ProofError::Shape(_)))));
    let dup = vec![ordered[0], ordered[0]];
    assert!(matches!(s.connect_block(&with(&s, dup)), Err(ChainError::Proof(ProofError::Shape(_)))));
    let too_many = {
        let q = s.tip().header.parent;
        let bits = s.params.lane_bits(&s.state_at(s.height() - 1).unwrap(), 0).unwrap();
        let mut v = extra2.clone();
        v.sort_by_key(|r| r.key(q, bits));
        v
    };
    assert_eq!(too_many.len(), 10);
    assert!(matches!(s.connect_block(&with(&s, too_many)), Err(ChainError::Proof(ProofError::Shape(_)))));
    let wrong_lane = vec![ShareRecord { lane: 1, ..ordered[0] }];
    assert!(matches!(s.connect_block(&with(&s, wrong_lane)), Err(ChainError::Proof(ProofError::Shape(_)))));
    let blk = with(&s, ordered);
    s.connect_block(&blk).expect("ordered list");
}

// A share whose ticket is above its share target makes the block invalid (verify_pow on, a target that admits about
// half of all tickets, share ratio 1).
#[test]
fn a_share_above_its_target_is_refused() {
    let mut p = demo::regtest_params_no_growth(T0);
    p.anchor_bits = 0xE780_0000; // 2^255
    p.pow_limit_bits = 0xE780_0000;
    p.share_ratio = [1, 1];
    let mut s = demo::regtest_state(p);
    let (b1, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    s.connect_block(&b1).unwrap();
    let (b2, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    // An attempt of b2's round that misses the share target.
    let st = s.tip_state();
    let target = share_target(&Target::from_bits(b2.header.bits).unwrap(), 1);
    let mut h = b2.header;
    loop {
        h.nonce += 1;
        // The bound ticket of an attempt of height 2 (on M(1), bound to the empty sum Σ*(1)).
        if !target.admits(&s.params.ticket(&st, 2, 0, &h.attempt_key())) {
            break;
        }
    }
    let bad = ShareRecord::of_header(&h);
    s.connect_block(&b2).unwrap();
    let (b3, _) = demo::mine(&s, 0, vec![], vec![bad], 600, 0);
    assert!(matches!(s.connect_block(&b3), Err(ChainError::Proof(ProofError::BadShare(r))) if r == bad));
    // valid_shares filters it out.
    assert!(s.valid_shares([bad]).is_empty());
}

// Header rules: version, parent, lane, bits, median time past and the 600 s future limit.
#[test]
fn header_rules() {
    let mut s = state(false);
    grow_chain(&mut s, 3, 0);
    let (b, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    let now = b.header.time;
    s.check_header(&b.header, now).expect("good header");
    let mut h = b.header;
    h.version = 2;
    assert!(matches!(s.check_header(&h, now), Err(HeaderError::Version)));
    h = b.header;
    h.parent[0] ^= 1;
    assert!(matches!(s.check_header(&h, now), Err(HeaderError::UnknownParent)));
    h = b.header;
    h.lane = 1;
    assert!(matches!(s.check_header(&h, now), Err(HeaderError::BadLane)));
    h = b.header;
    h.bits = 0xE780_0000;
    assert!(matches!(s.check_header(&h, now), Err(HeaderError::BadBits)));
    h = b.header;
    h.time = s.median_time();
    assert!(matches!(s.check_header(&h, now), Err(HeaderError::StaleTime)));
    h = b.header;
    assert!(matches!(s.check_header(&h, now - 601), Err(HeaderError::FutureTime)));
    s.check_header(&h, now - 600).expect("exactly 600 s ahead is allowed");
}

// A 12-block reorganisation replays from a checkpoint and lands on exactly the state of a node that only ever saw
// the new branch; 13 blocks are refused; a failing branch restores the old chain.
// Deep-history checkpoint files: a pair written and read back gives the same states; a file of another chain, a
// flipped byte anywhere and a truncated file are refused (the node then replays from further down).
#[test]
fn checkpoint_files_round_trip_and_refuse_damage() {
    use crate::state::{read_checkpoint, write_checkpoint};
    let mut main = state(false);
    grow_chain(&mut main, 13, 2);
    let h = main.height();
    let (st, sp) = (main.tip_state(), main.state_at(h - 1).unwrap());
    let mut bytes = Vec::new();
    write_checkpoint(&mut bytes, &main.chain_id, h, &main.tip_id(), &st, &sp).unwrap();
    let (h2, id, st2, sp2) = read_checkpoint(&mut &bytes[..], &main.params, &main.chain_id).unwrap();
    assert_eq!((h2, id), (h, main.tip_id()));
    assert_eq!((st2.model_root, st2.next_root, st2.weights_id), (st.model_root, st.next_root, st.weights_id));
    assert_eq!((sp2.model_root, sp2.next_root), (sp.model_root, sp.next_root));
    assert!(read_checkpoint(&mut &bytes[..], &main.params, &[9; 32]).is_err(), "another chain's file");
    for at in [8, 40, bytes.len() / 3, bytes.len() / 2, bytes.len() - 40, bytes.len() - 1] {
        let mut bad = bytes.clone();
        bad[at] ^= 0x40;
        assert!(read_checkpoint(&mut &bad[..], &main.params, &main.chain_id).is_err(), "flipped byte at {at}");
    }
    assert!(read_checkpoint(&mut &bytes[..bytes.len() - 1], &main.params, &main.chain_id).is_err(), "truncated");
}

// The current checkpoint format (NBCKPT02): the child's model and bound sum are references to its parent's next ones,
// so the file is at least a quarter smaller than the previous format before compression, and they are shared again
// when read; a file of the previous format still reads to the same states; bytes after the digest, a damaged
// compressed body and a reference to a model that is not there are refused.
#[test]
fn checkpoint_files_dedup_compress_and_still_read_the_old_format() {
    use crate::state::{read_checkpoint, write_checkpoint, write_checkpoint_as};
    let mut main = state(false);
    grow_chain(&mut main, 13, 2);
    let h = main.height();
    let (st, sp) = (main.tip_state(), main.state_at(h - 1).unwrap());
    assert!(Arc::ptr_eq(&st.model, &sp.next) && Arc::ptr_eq(&st.bsum, &sp.bsum_next), "shared in memory");
    let (mut new, mut old) = (Vec::new(), Vec::new());
    write_checkpoint(&mut new, &main.chain_id, h, &main.tip_id(), &st, &sp).unwrap();
    write_checkpoint_as(&mut old, &main.chain_id, h, &main.tip_id(), &st, &sp, false).unwrap();
    assert_eq!(&new[..8], b"NBCKPT02");
    assert_eq!(&old[..8], b"NBCKPT01");
    assert!(new.len() * 4 < old.len() * 3, "new {} bytes, old {} bytes", new.len(), old.len());
    let (h2, id, st2, sp2) = read_checkpoint(&mut &new[..], &main.params, &main.chain_id).unwrap();
    assert_eq!((h2, id), (h, main.tip_id()));
    assert!(Arc::ptr_eq(&st2.model, &sp2.next), "the child's model is its parent's next model, once");
    assert!(Arc::ptr_eq(&st2.bsum, &sp2.bsum_next), "and its bound sum");
    for (a, b) in [(&st2, &st), (&sp2, &sp)] {
        assert_eq!((a.model_root, a.next_root, a.weights_id), (b.model_root, b.next_root, b.weights_id));
        assert_eq!((a.bind, a.bind_next, a.steps, a.time), (b.bind, b.bind_next, b.steps, b.time));
        assert_eq!(a.next.weights_root(), b.next.weights_root());
        assert_eq!(a.bsum.entries(), b.bsum.entries());
    }
    let (_, _, st1, sp1) = read_checkpoint(&mut &old[..], &main.params, &main.chain_id).expect("previous format");
    assert_eq!((st1.model_root, st1.next_root, sp1.model_root), (st.model_root, st.next_root, sp.model_root));
    let mut longer = new.clone();
    longer.push(0);
    assert!(read_checkpoint(&mut &longer[..], &main.params, &main.chain_id).is_err(), "a byte after the digest");
    // A flipped bit in the compressed body is refused, or falls on bits the decoder ignores (block padding) and reads
    // back the very same bytes: never a different state (the digest covers the uncompressed bytes).
    let mut refused = 0;
    for at in (80..new.len()).step_by(new.len() / 17 + 1) {
        let mut bad = new.clone();
        bad[at] ^= 0x10;
        match read_checkpoint(&mut &bad[..], &main.params, &main.chain_id) {
            Err(_) => refused += 1,
            Ok((_, _, s2, p2)) => {
                assert_eq!((s2.model_root, s2.next_root, s2.bind_next), (st.model_root, st.next_root, st.bind_next));
                assert_eq!((p2.model_root, p2.next_root, p2.bind_next), (sp.model_root, sp.next_root, sp.bind_next));
                assert_eq!(s2.bsum_next.entries(), st.bsum_next.entries(), "flipped byte at {at} read as other data");
            }
        }
    }
    assert!(refused > 0, "damage is detected");
}

#[test]
fn reorg_replays_from_checkpoints() {
    let mut main = state(false);
    let common = grow_chain(&mut main, 13, 2);
    let mut fork = state(false);
    for b in &common[..1] {
        fork.connect_block(b).unwrap();
    }
    // The fork starts at height 1 with different timing, so its blocks differ.
    let mut branch = Vec::new();
    let mut pending = Vec::new();
    for _ in 0..13 {
        let shares = fork.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&fork, 0, vec![], shares, 601, 1);
        fork.connect_block(&b).unwrap();
        pending = extra;
        branch.push(b);
    }
    let old_tip = main.tip_state().model_root;
    let old_history = main.tip_state().history.clone();
    // Removing 12 blocks (above height 1) is the deepest allowed.
    assert_eq!(main.height() - 1, MAX_REORG);
    let removed = main.reorg(1, &branch).expect("12-block reorg");
    assert_eq!(removed.len(), 12);
    assert_eq!(main.tip_id(), fork.tip_id());
    assert_eq!(main.tip_state().model_root, fork.tip_state().model_root);
    assert_eq!(main.chain_work(), fork.chain_work());
    assert_ne!(main.tip_state().model_root, old_tip);
    assert_eq!(main.utxos(), fork.utxos());
    // The history tree follows the new branch: equal to that of a node that only saw it, without the removed blocks,
    // and the next block must commit to its root (tag 3, the last field of the commitment).
    let new_history = main.tip_state().history.clone();
    assert_eq!(new_history, fork.tip_state().history);
    assert_eq!(new_history.leaves, main.height() as u64);
    assert_ne!(new_history.root(), old_history.root(), "the removed blocks are not in the tree");
    let next = main.next_commitment(&[]).unwrap();
    assert!(next.ends_with(&new_history.root()));
    // A reorganisation 13 blocks deep is refused.
    assert!(matches!(main.reorg(0, &branch), Err(ChainError::ReorgTooDeep | ChainError::ParentMismatch)));
    // A branch with a bad block restores the old chain.
    let mut bad = branch[1..3].to_vec();
    let tip_before = main.tip_id();
    bad[1].txs[0].outputs[0].amount += 1;
    bad[1].seal();
    assert!(main.reorg(2, &bad).is_err());
    assert_eq!(main.tip_id(), tip_before);
    assert_eq!(main.tip_state().model_root, fork.tip_state().model_root);
    assert_eq!(main.tip_state().history, new_history, "a failed reorganisation restores the tree");
}

// Every block's leaf is in the tree its descendants commit to: built from the chain's blocks, each leaf proves against
// the tip's root and against the tag 3 of the next block; a block with another tag 3 is refused.
#[test]
fn history_tree_commits_every_block() {
    use crate::history::{HistNode, prove, verify};
    let mut s = state(false);
    let mut leaves = Vec::new();
    let mut pending = Vec::new();
    for h in 1..=14u32 {
        let before = s.tip_state().history.clone();
        let shares = s.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&s, 0, vec![], shares, 600, 2);
        s.connect_block(&b).unwrap();
        pending = extra;
        let st = s.tip_state();
        let w = &b.txs[0].inputs[0].witness;
        let (t1, t2, t3) = crate::ledger::parse_commitment(w, h, s.params.verify_bind(h + 2) >= 1).unwrap();
        assert_eq!(t3, before.root(), "block {h} commits to the tree of the blocks before it");
        assert_eq!((t1, t2), (st.next_root, st.bind_next.root));
        let work = st.history.work() - before.work();
        leaves.push(HistNode::leaf(&b.id(), h, b.header.time, b.header.bits, b.header.lane, work, &t1, &t2));
        assert_eq!(st.history, before.push(*leaves.last().unwrap()));
    }
    let root = s.tip_state().history.root();
    for (j, l) in leaves.iter().enumerate() {
        assert!(verify(&root, l, &prove(&leaves, j as u64).unwrap()), "leaf {j}");
    }
    // A block whose tag 3 is wrong is invalid.
    let (mut b, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    let w = &mut b.txs[0].inputs[0].witness;
    let at = w.windows(2).rposition(|p| p == [3, 32]).unwrap() + 2;
    w[at] ^= 1;
    b.seal();
    assert!(matches!(s.connect_block(&b), Err(ChainError::Proof(ProofError::BadCommitment))));
}

// Disconnecting below the kept states rebuilds them from a checkpoint with the same roots as when first connected.
#[test]
fn disconnect_rebuilds_states() {
    let mut s = state(false);
    let mut roots = vec![s.tip_state().model_root];
    let mut pending = Vec::new();
    for _ in 0..26 {
        let shares = s.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&s, 0, vec![], shares, 600, 1);
        s.connect_block(&b).unwrap();
        pending = extra;
        roots.push(s.tip_state().model_root);
    }
    for h in [0u32, 1, 5, 12, 13, 20, 25, 26] {
        let (a, b) = s.states_at(h).unwrap();
        assert_eq!((a.model_root, b.model_root), (roots[h as usize], roots[h.saturating_sub(1) as usize]), "{h}");
    }
    while s.height() > 14 {
        s.disconnect_tip().unwrap();
        let h = s.height();
        assert_eq!(s.tip_state().model_root, roots[h as usize], "height {h}");
        assert_eq!(s.state_at(h - 1).unwrap().model_root, roots[h as usize - 1]);
    }
}

// Growth on regtest thresholds: the stack event fires and activates at a multiple of 12, the next block lists no
// shares, then two lane generations split the lanes with inherited anchors; the lane run cap applies.
#[test]
fn growth_events_and_lanes() {
    let mut s = demo::regtest_state(demo::regtest_params(T0));
    s.verify_pow = false;
    let mut pending: Vec<ShareRecord> = Vec::new();
    let mut lane: u8 = 0;
    let mut saw = (None, None, None);
    for _ in 0..60 {
        let st = s.tip_state();
        let k = st.lanes() as u8;
        // Alternate lanes once there are several, but never more than 6 in a row.
        lane = if k > 1 { (lane + 1) % k } else { 0 };
        let shares = s.valid_shares(pending.clone());
        if st.event_applied {
            assert!(shares.is_empty(), "the block after an event lists no shares");
        }
        let (b, extra) = demo::mine(&s, lane, vec![], shares, 600, 3);
        s.connect_block(&b).unwrap();
        pending = extra;
        let st = s.tip_state();
        // The block just before activation: the model is grown, the lanes switch, pending is cleared.
        if st.event_applied && st.pending.is_none() {
            let h = s.height();
            assert_eq!((h + 1) % s.params.checkpoint_every, 0, "events activate at a multiple of 12");
            if st.lanes() == 1 {
                assert!(st.stacked);
                assert_eq!(st.model.profile().layers(), 4);
                saw.0 = Some(h);
            } else if st.lanes() == 2 {
                saw.1 = Some(h);
                // Children inherit the parent lane's target, anchored at this block's time with a zero count.
                assert_eq!(st.anchors[0], st.anchors[1]);
                assert_eq!((st.anchors[0].time, st.anchors[0].count), (st.time, 0));
                // Each lane's half-life is K times HALF_LIFE (12 lane blocks): 24 lane blocks with no time passing is
                // two half-lives ahead at K = 2 (a quarter of the target), not four as a fixed half-life would give.
                let mut ahead = (*st).clone();
                ahead.anchors[0].count = 24;
                let at = |half_life: i64| {
                    nb_difficulty::Params {
                        spacing: 2 * s.params.target_spacing,
                        half_life,
                        pow_limit_bits: s.params.pow_limit_bits,
                        anchor_bits: st.anchors[0].bits,
                        anchor_time: st.anchors[0].time,
                    }
                    .next_bits(24, st.time)
                    .unwrap()
                };
                let got = s.params.lane_bits(&ahead, 0).unwrap();
                assert_eq!(got, at(2 * s.params.half_life));
                assert_ne!(got, at(s.params.half_life));
            } else {
                assert_eq!(st.lanes(), 4);
                saw.2 = Some(h);
            }
        }
        if saw.2.is_some() {
            break;
        }
    }
    let (stack, g1, g2) = (saw.0.expect("stack"), saw.1.expect("gen 1"), saw.2.expect("gen 2"));
    assert!(stack < g1 && g1 < g2, "{stack} {g1} {g2}");
    assert_eq!(s.tip_state().model.profile().lanes(), 4);
    assert_eq!(s.tip_state().generation, 2);
    // Lane run: 6 blocks of lane 3 pass, the 7th is refused.
    for _ in 0..6 {
        let (b, _) = demo::mine(&s, 3, vec![], vec![], 600, 0);
        s.connect_block(&b).unwrap();
    }
    let (b, _) = demo::mine(&s, 3, vec![], vec![], 600, 0);
    assert!(matches!(s.connect_block(&b), Err(ChainError::Proof(ProofError::Shape(_)))));
    let (b, _) = demo::mine(&s, 2, vec![], vec![], 600, 0);
    s.connect_block(&b).expect("another lane");
    assert!(matches!(s.tip_state().pending.map(|p| p.kind), None | Some(EventKind::Split)));
}

// A coinbase output matures after COINBASE_MATURITY blocks and can then be spent with its key; the fee goes to the next coinbase.
#[test]
fn coinbase_maturity_and_spend() {
    let sk = key(9);
    let mut s = state(false);
    // Block 1 pays its miner output to sk.
    let (mut b1, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    b1.txs[0].outputs[0].lock_data = lock_of(&sk);
    b1.seal();
    s.connect_block(&b1).unwrap();
    let op = OutPoint { txid: b1.txs[0].txid(), index: 0 };
    let amount = s.utxo(&op).unwrap().amount;
    let spend = |s: &ChainState| {
        let spent = s.utxo(&op).expect("utxo").as_txout();
        let mut tx = Transaction {
            version: 1,
            inputs: vec![TxIn { prev_txid: op.txid, prev_index: 0, witness: Vec::new() }],
            outputs: vec![TxOut { amount: amount - 1_000, lock_type: LOCK_MLDSA65, lock_data: lock_of(&sk) }],
        };
        tx.inputs[0].witness = sign_single(&sk, &tx, &s.chain_id, &spent);
        tx
    };
    let (b, _) = demo::mine(&s, 0, vec![spend(&s)], vec![], 600, 0);
    assert!(matches!(s.connect_block(&b), Err(ChainError::Immature(_))));
    while s.height() < COINBASE_MATURITY {
        let (b, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
        s.connect_block(&b).unwrap();
    }
    let (mut b, _) = demo::mine(&s, 0, vec![spend(&s)], vec![], 600, 0);
    b.txs[0].outputs[0].amount += 1_000;
    b.seal();
    s.connect_block(&b).expect("mature spend with fee");
    assert_eq!(s.fees_total(), 1_000);
    assert!(s.conservation());
}

// Genesis checks and the regtest genesis model are reproducible.
#[test]
fn genesis_rules() {
    let p = demo::regtest_params_no_growth(T0);
    let g = demo::genesis(&p, b"m");
    let mut bad = g.clone();
    bad.header.time += 1;
    assert!(matches!(ChainState::from_genesis(p.clone(), bad), Err(ChainError::Genesis(_))));
    let a = ChainState::from_genesis(p.clone(), g.clone()).unwrap();
    let b = ChainState::from_genesis(p, g).unwrap();
    assert_eq!(a.tip_state().model_root, b.tip_state().model_root);
    assert!(a.tip_state().model.gexp(0) != 0);
    let _ = Arc::clone(&a.tip_state());
    let _: &ChainParams = &a.params;
}

// A snapshot written at a checkpoint height reads back to the same state, which then connects the same blocks; a
// damaged or foreign snapshot is refused.
#[test]
fn snapshot_roundtrip() {
    let mut s = state(false);
    grow_chain(&mut s, 24, 2);
    assert!(s.at_checkpoint());
    let mut bytes = Vec::new();
    s.write_snapshot(&mut bytes).unwrap();
    assert_eq!(ChainState::snapshot_height(&mut &bytes[..]), Some(24));
    let blocks: Vec<Block> = (0..=24).map(|h| s.block_at(h).clone()).collect();
    let mut r = ChainState::read_snapshot(s.params.clone(), blocks.clone(), &mut &bytes[..]).unwrap();
    r.verify_pow = false;
    assert_eq!(r.tip_state().model_root, s.tip_state().model_root);
    assert_eq!(r.state_at(23).unwrap().model_root, s.state_at(23).unwrap().model_root);
    assert_eq!((r.chain_work(), r.utxos(), r.unspent_total()), (s.chain_work(), s.utxos(), s.unspent_total()));
    // Both connect the same next blocks to the same state; a reorg below the snapshot uses its older checkpoint.
    let more = grow_chain(&mut s, 3, 2);
    for b in &more {
        r.connect_block(b).unwrap();
    }
    assert_eq!(r.tip_state().model_root, s.tip_state().model_root);
    for _ in 0..10 {
        r.disconnect_tip().unwrap();
        s.disconnect_tip().unwrap();
        assert_eq!(r.tip_state().model_root, s.tip_state().model_root);
    }
    let mut bad = bytes.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 1;
    assert!(ChainState::read_snapshot(s.params.clone(), blocks.clone(), &mut &bad[..]).is_err());
    assert!(ChainState::read_snapshot(s.params.clone(), blocks[..24].to_vec(), &mut &bytes[..]).is_err());
    assert!(s.write_snapshot(&mut Vec::new()).is_err(), "height 17 is not a checkpoint");
}

// The state file in the current format (NBSTAT08) is smaller than the previous one, shares each checkpoint child's model
// with its parent when read back, and a file of the previous format (NBSTAT07) reads to the same state; its height
// is read from the raw header in both.
#[test]
fn snapshot_files_dedup_compress_and_still_read_the_old_format() {
    let mut s = state(false);
    grow_chain(&mut s, 24, 2);
    let snap = s.snapshot().unwrap();
    let (mut new, mut old) = (Vec::new(), Vec::new());
    snap.write_as(&mut new, true).unwrap();
    snap.write_as(&mut old, false).unwrap();
    assert!(new.len() * 4 < old.len() * 3, "new {} bytes, old {} bytes", new.len(), old.len());
    assert_eq!(ChainState::snapshot_height(&mut &new[..]), Some(24));
    assert_eq!(ChainState::snapshot_height(&mut &old[..]), Some(24));
    let blocks: Vec<Block> = (0..=24).map(|h| s.block_at(h).clone()).collect();
    for bytes in [&new, &old] {
        let r = ChainState::read_snapshot(s.params.clone(), blocks.clone(), &mut &bytes[..]).unwrap();
        assert_eq!(r.tip_state().model_root, s.tip_state().model_root);
        assert_eq!(r.tip_state().next_root, s.tip_state().next_root);
        assert_eq!(r.state_at(23).unwrap().model_root, s.state_at(23).unwrap().model_root);
        assert_eq!((r.chain_work(), r.utxos(), r.unspent_total()), (s.chain_work(), s.utxos(), s.unspent_total()));
    }
    let r = ChainState::read_snapshot(s.params.clone(), blocks.clone(), &mut &new[..]).unwrap();
    let (tip, parent) = (r.tip_state(), r.state_at(23).unwrap());
    assert!(Arc::ptr_eq(&tip.model, &parent.next), "one copy of the shared model after a read");
    let mut longer = new.clone();
    longer.extend_from_slice(&[0; 4]);
    assert!(ChainState::read_snapshot(s.params.clone(), blocks, &mut &longer[..]).is_err(), "bytes after the end");
}

// NB_STACK_OVERRIDE (test runs): a stack triggered after block 30 activates at 36, the next checkpoint multiple at
// least two blocks on, whatever the attempt counter says. The state switches at block 35 (a - 1): its model is already
// the grown one, so block 36 is the first mined on the stacked model.
#[test]
fn a_stack_at_height_triggers_the_stack_event_there() {
    let mut p = demo::regtest_params_no_growth(T0);
    p.stack_at = Some(30);
    let mut s = demo::regtest_state(p);
    s.verify_pow = false;
    grow_chain(&mut s, 30, 0);
    assert!(!s.tip_state().stacked);
    assert_eq!(s.tip_state().pending.map(|e| e.height), Some(36), "triggered after block 30, activates at 36");
    grow_chain(&mut s, 4, 0);
    assert!(!s.tip_state().stacked, "not stacked at block 34");
    grow_chain(&mut s, 1, 0);
    assert!(s.tip_state().stacked, "stacked at block 35, so block 36 is mined on the stacked model");
    assert_eq!(s.tip_state().model.profile().tensors().len(), s.params.profiles_stacked[0].tensors().len());
}

#[test]
fn prepared_reorg_matches_full_replay_and_rejects_stale_seed() {
    let mut main = state(false);
    main.params.checkpoint_every = 2;
    let common = grow_chain(&mut main, 8, 2);
    let mut fork = state(false);
    fork.connect_block(&common[0]).unwrap();
    let mut branch = Vec::new();
    let mut verified = Vec::new();
    for _ in 0..8 {
        let (b, _) = demo::mine(&fork, 0, vec![], vec![], 601, 0);
        let before = fork.chain_work();
        fork.connect_block(&b).unwrap();
        verified.push(Some((fork.tip_state(), fork.chain_work() - before)));
        branch.push(b);
    }
    let (p, pp) = main.states_at(1).unwrap();
    let old = main.tip_id();
    assert!(main.reorg_prepared(1, &branch, &verified, Some((old, p.clone(), pp.clone()))).is_err());
    assert_eq!(main.tip_id(), old);
    let key = main.id_at(1);
    main.reorg_prepared(1, &branch, &verified, Some((key, p, pp))).unwrap();
    assert_eq!(main.tip_id(), fork.tip_id());
    assert_eq!(main.tip_state().model_root, fork.tip_state().model_root);
    assert_eq!(main.chain_work(), fork.chain_work());
    assert_eq!(main.state_at(8).unwrap().model_root, fork.state_at(8).unwrap().model_root);
}

#[test]
fn recent_parent_pair_matches_cold_replay() {
    let mut chain = state(false);
    chain.params.checkpoint_every = 6;
    let blocks = grow_chain(&mut chain, 6, 2);
    let mut reference = state(false);
    reference.params.checkpoint_every = 6;
    for b in &blocks[..5] {
        reference.connect_block(b).unwrap();
    }
    let start = std::time::Instant::now();
    let kept = matches!(chain.states_at_plan(5).unwrap(), crate::state::StatesAt::Kept(_, _));
    let (p, pp) = chain.states_at(5).unwrap();
    println!("kept={kept} parent lookup {:?}", start.elapsed());
    assert_eq!(kept, std::env::var("NB_KEEP_GRANDPARENT").as_deref() == Ok("1"));
    assert_eq!(p.model_root, reference.tip_state().model_root);
    assert_eq!(pp.model_root, reference.state_at(4).unwrap().model_root);
    assert_eq!(p.bind_next.root, reference.tip_state().bind_next.root);
    assert!(chain.state_at(3).is_none());
    let original = chain.chain_work();
    chain.rewind_to(5).unwrap();
    chain.connect_block(&blocks[5]).unwrap();
    assert_eq!(chain.chain_work(), original);
    assert_eq!(chain.tip_id(), blocks[5].id());
}
