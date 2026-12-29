//! Network parameters the consensus rules depend on, and the emission
//! schedule. Every node of a network must agree on all of them; the node crate builds them for mainnet, testnet and
//! regtest.

use std::sync::Arc;

use nb_block::Target;
use nb_pow::neuralhash::eval::Evaluator;
use nb_pow::neuralhash::{Dataset, Profile};

use crate::tx::COIN;
use crate::work::Work;

/// Coinbase maturity in blocks, the same on mainnet, testnet and regtest (200).
pub const COINBASE_MATURITY: u32 = 200;
/// A switch that disconnects at most this many blocks needs only more work (the consensus rules, reorg cap).
pub const MAX_REORG: u32 = 12;
/// A node never disconnects more blocks than this; between `MAX_REORG` and this depth a branch needs
/// `DEEP_REORG_FACTOR` times the work of the blocks it replaces.
pub const MAX_DEEP_REORG: u32 = 36;
/// How much more work since the fork a branch needs to replace more than `MAX_REORG` blocks.
pub const DEEP_REORG_FACTOR: u32 = 2;

/// Whether the best chain may switch to a competing valid branch: `depth` best-chain blocks above the fork point
/// would be disconnected, `ours` is their cumulative block work and `theirs` that of the branch's blocks above the
/// fork. More work is always needed (ties stay with the first seen); a switch of more than `MAX_REORG` blocks needs
/// at least `DEEP_REORG_FACTOR` times the work, and one of more than `MAX_DEEP_REORG` blocks never happens (the
/// operator resyncs). Exact integer arithmetic: `ours` covers at most 36 blocks of at most 2^233 work each, so the
/// multiple cannot wrap.
pub fn reorg_allowed(depth: u32, ours: Work, theirs: Work) -> bool {
    if theirs <= ours {
        return false;
    }
    if depth <= MAX_REORG {
        return true;
    }
    if depth > MAX_DEEP_REORG {
        return false;
    }
    let mut needed = Work::ZERO;
    for _ in 0..DEEP_REORG_FACTOR {
        needed = needed + ours;
    }
    theirs >= needed
}
/// At most this many consecutive blocks of one lane once there are two lanes or more.
pub const MAX_LANE_RUN: u32 = 6;
/// Median time past window.
pub const MTP_WINDOW: usize = 11;

/// The datasets of a network: the root lane's files before and after the stack event, and the data tree for the
/// lane generations.
#[derive(Clone)]
pub struct DataTree {
    /// Root lane before the stack event (Comma's main mixture).
    pub root_a: Arc<Dataset>,
    /// Root lane from the stack event on (Comma's cool-down mixture).
    pub root_b: Arc<Dataset>,
    /// `tree[g - 1][l]`: the file of lane `l` at generation `g` (2^g lanes), for g = 1, 2, ...
    pub tree: Vec<Vec<Arc<Dataset>>>,
    /// Easy-data warm-up: the root lane trains on this file for attempts of blocks at heights `1..=height`, then on
    /// `root_a`. `None`: no warm-up.
    pub warmup: Option<(Arc<Dataset>, u32)>,
}

impl DataTree {
    /// One dataset for every lane and generation (regtest and tests).
    pub fn uniform(ds: Arc<Dataset>, generations: usize) -> DataTree {
        DataTree {
            root_a: ds.clone(),
            root_b: ds.clone(),
            tree: (1..=generations).map(|g| vec![ds.clone(); 1 << g]).collect(),
            warmup: None,
        }
    }
}

/// `MIN_SHARE_DIV`: a full round lists at least `SHARE_RATIO / MIN_SHARE_DIV` shares (the consensus rules).
pub const MIN_SHARE_DIV: u64 = 2;
/// `SLOW_SHARE_DIV`: on a slow chain, `SHARE_RATIO / SLOW_SHARE_DIV`.
pub const SLOW_SHARE_DIV: u64 = 4;
/// `SHORT_ROUND_SECS`: a round shorter than this needs no minimum.
pub const SHORT_ROUND_SECS: i64 = 120;
/// `SLOW_CHAIN_FACTOR`: the chain is slow while the median of its last 11 intervals exceeds this many spacings.
pub const SLOW_CHAIN_FACTOR: i64 = 2;
/// `LATE_PARENT_SECS`: a block dated at least this long after its parent needs half the minimum.
pub const LATE_PARENT_SECS: i64 = 2_400;
/// Block times kept in a block state for the slow-chain median (the block and its 11 predecessors: 11 intervals).
pub const RECENT_TIMES: usize = 12;

#[derive(Clone)]
pub struct ChainParams {
    /// `GENESIS_TIME`: the genesis block's time and the time base of lane 0's ASERT anchor.
    pub genesis_time: u64,
    /// Compact form of `anchor_target[0]`.
    pub anchor_bits: u32,
    /// Compact form of the easiest target ASERT may reach.
    pub pow_limit_bits: u32,
    /// Chain-average block spacing (600 s); a lane's spacing is `K` times this.
    pub target_spacing: i64,
    /// ASERT half-life with one lane (7,200 s); a lane of a `K`-lane chain uses `K` times this.
    pub half_life: i64,
    /// How far ahead of the node's clock a block's time may be.
    pub max_future: u64,
    /// `lock_data` of the lock the treasury output pays (an ML-DSA-65 single key on every network at launch).
    pub treasury_lock: [u8; 32],
    /// Lock type of the treasury output: ML-DSA-65 single key (3) or ML-DSA-65 multisig (4) (the node rules).
    pub treasury_lock_type: u8,
    /// `SHARE_RATIO` before and after the stack event.
    pub share_ratio: [u64; 2],
    /// A scheduled `SHARE_RATIO` change (settable per network; `None` keeps `share_ratio` for the whole chain): from
    /// the given height the ratio is this `[pre_stack, post_stack]` instead. Height-gated so blocks below the
    /// activation stay valid at the old ratio; `MAX_LISTED` and the minimum-share list track it automatically.
    pub share_ratio_at: Option<(u32, [u64; 2])>,
    pub stack_attempts: u64,
    /// Test runs only (testnet and regtest, `NB_STACK_OVERRIDE`; `None` on every network otherwise): the stack event also
    /// triggers after the block at this height, so a short run reaches it.
    pub stack_at: Option<u32>,
    pub root_split_attempts: u64,
    pub split_attempts: u64,
    pub max_lanes: usize,
    pub checkpoint_every: u32,
    /// `VERIFY_BIND` (1.01): 0 off, 1 bound ticket, 2 bound ticket and binding block.
    pub verify_bind: u8,
    /// `MAX_DELTA_BYTES`: the coded update per active set per block (1.01).
    pub max_delta_bytes: u64,
    /// `MIN_SHARES_FROM`: the first height at which the minimum share list is checked (the consensus rules); `None`:
    /// never (regtest, unless a test sets it).
    pub min_shares_from: Option<u32>,
    /// The attempt evaluator (`None`: the C reference on the CPU). Not a consensus value: every evaluator must agree.
    pub evaluator: Option<Arc<dyn Evaluator>>,
    /// Ledger mode (the node rules; `None`: a full node). Not a consensus value: a ledger node checks each block's
    /// winning attempt with fetched bound-sum chunks and takes the model step from the coded update, checked against
    /// the commitments.
    pub ledger: Option<Arc<dyn crate::ledger::LedgerSource>>,
    /// `--gpu-only` (the node rules, not a consensus value): when a device evaluator is out of service, a block check
    /// returns `Unavailable` (retry when the GPU is back) instead of falling to the CPU reference engine. With the
    /// 30 s device retest this bounds the wait; default false (the CPU reference stays the fallback).
    pub gpu_only: bool,
    /// The genesis profile (S6, one lane).
    pub profile_base: Arc<Profile>,
    /// The stacked profile at 2^g lanes, `g = 0, 1, ...` (S24).
    pub profiles_stacked: Vec<Arc<Profile>>,
    pub data: DataTree,
}

impl ChainParams {
    /// The share ratio of the model before (`false`) or after (`true`) the stack event, at chain `height`. Applies the
    /// scheduled change (`share_ratio_at`) from its activation height. `BlockState` does not store a height, so each
    /// consensus caller passes the height the spec keys to: a share check uses the round block `P`'s height (the shares
    /// of `P`'s round use `SHARE_RATIO(height(P))`, §5), and `max_listed` uses the listing block's own height
    /// `height(B)` (§5). Producer and validator derive the same height, so a block straddling the activation validates
    /// identically on every node.
    pub fn share_ratio(&self, stacked: bool, height: u32) -> u64 {
        match self.share_ratio_at {
            Some((at, r)) if height >= at => r[stacked as usize],
            _ => self.share_ratio[stacked as usize],
        }
    }

    /// Most share records a block may list: `MAX_LISTED = 2 · SHARE_RATIO` (the consensus rules).
    pub fn max_listed(&self, stacked: bool, height: u32) -> usize {
        (2 * self.share_ratio(stacked, height)) as usize
    }

    /// `PEER_ATTEMPT_BUDGET = 2 · (1 + SHARE_RATIO)` new attempt evaluations per peer per 600 s (§8.3).
    pub fn peer_attempt_budget(&self, stacked: bool, height: u32) -> u64 {
        2 * (1 + self.share_ratio(stacked, height))
    }

    /// The profile of a model with `lanes` lanes, before or after the stack event.
    pub fn profile(&self, stacked: bool, lanes: usize) -> &Arc<Profile> {
        if !stacked {
            assert_eq!(lanes, 1, "lanes exist only after the stack event");
            return &self.profile_base;
        }
        &self.profiles_stacked[lanes.trailing_zeros() as usize]
    }

    /// The dataset lane `lane` trains on for an attempt of the block at `height` (the height `verify_bind` takes).
    pub fn dataset(&self, stacked: bool, lanes: usize, lane: usize, height: u32) -> &Arc<Dataset> {
        if lanes == 1 {
            if !stacked
                && let Some((w, until)) = &self.data.warmup
                && height <= *until
            {
                return w;
            }
            return if stacked { &self.data.root_b } else { &self.data.root_a };
        }
        &self.data.tree[lanes.trailing_zeros() as usize - 1][lane]
    }
}

/// `min(target(bits) * ratio, 2^256 - 1)`.
pub fn share_target(target: &Target, ratio: u64) -> Target {
    target.mul_small(ratio).unwrap_or(Target([0xFF; 32]))
}

/// First epoch length and the cap on epoch lengths: with a first reward of 75 NEU, the schedule issues about 21M NEU.
pub const FIRST_EPOCH_BLOCKS: u64 = 6_756;
pub const EPOCH_CAP_BLOCKS: u64 = 6_756 << 10;
/// Reward of the first epoch in base units (75 NEU).
pub const FIRST_REWARD: u64 = 75 * COIN;

/// The block subsidy of height `height` in base units: 75 NEU, times 3/5 (integer) at each epoch boundary, epochs
/// doubling from 6,756 blocks up to 6,918,144. 44 non-zero epochs, exactly 20,996,644.26378240 NEU in all.
pub fn subsidy(height: u32) -> u64 {
    let (mut start, mut len, mut reward) = (0u64, FIRST_EPOCH_BLOCKS, FIRST_REWARD);
    while height as u64 >= start + len {
        start += len;
        reward = reward * 3 / 5;
        len = (2 * len).min(EPOCH_CAP_BLOCKS);
        if reward == 0 {
            return 0;
        }
    }
    reward
}

/// The treasury's part of the subsidy `reward`: `floor(reward / 10)`, 10% of every block for the life of the chain
///. Exactly 2,099,663.18111232 NEU in all. `height` is kept for
/// the callers and any later schedule; it does not change the share.
pub fn treasury(_height: u32, reward: u64) -> u64 {
    reward / 10
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emission_schedule() {
        assert_eq!(subsidy(0), 75 * COIN);
        assert_eq!(subsidy(6_755), 75 * COIN);
        assert_eq!(subsidy(6_756), 45 * COIN);
        assert_eq!(subsidy(20_267), 45 * COIN);
        assert_eq!(subsidy(20_268), 27 * COIN);
        assert_eq!(subsidy(47_292), 1_620_000_000);
        assert_eq!(subsidy(6_911_388), 45_349_632);
        assert_eq!(subsidy(13_829_532), 27_209_779);
        assert_eq!(treasury(5_000, subsidy(5_000)), 750_000_000); // 10% of 75 NEU, at every height
        assert_eq!(treasury(5_001, subsidy(5_001)), 750_000_000);
        // Total supply: the sum over all epochs is exactly 20,996,644.26378240 NEU.
        let (mut start, mut len, mut total, mut epochs) = (0u64, FIRST_EPOCH_BLOCKS, 0u128, 0);
        loop {
            let r = subsidy(start as u32);
            if r == 0 {
                break;
            }
            assert_eq!(subsidy((start + len - 1) as u32), r);
            total += r as u128 * len as u128;
            start += len;
            len = (2 * len).min(EPOCH_CAP_BLOCKS);
            epochs += 1;
        }
        assert_eq!(epochs, 44);
        assert_eq!(total, 2_099_664_426_378_240);
    }
}

#[cfg(test)]
mod warmup_tests {
    use super::*;
    use crate::demo;

    // The root lane trains on the warm-up file up to its last height, then on root-A; stacked and lane-era models
    // never use it.
    #[test]
    fn the_warmup_file_trains_heights_up_to_its_last_then_root_a() {
        let mut p = demo::regtest_params_no_growth(0);
        let root_a = p.data.root_a.clone();
        let w = Arc::new(Dataset::test(&p.profile_base, 4));
        p.data.warmup = Some((w.clone(), 10));
        assert!(Arc::ptr_eq(p.dataset(false, 1, 0, 1), &w));
        assert!(Arc::ptr_eq(p.dataset(false, 1, 0, 10), &w));
        assert!(Arc::ptr_eq(p.dataset(false, 1, 0, 11), &root_a));
        assert!(!Arc::ptr_eq(p.dataset(true, 1, 0, 5), &w), "the stacked root lane trains on root-B");
        p.data.warmup = None;
        assert!(Arc::ptr_eq(p.dataset(false, 1, 0, 1), &root_a));
    }
}

#[cfg(test)]
mod reorg_rule_tests {
    use super::*;

    fn w(n: u64) -> Work {
        Work([n, 0, 0, 0])
    }

    #[test]
    fn shallow_switch_needs_more_work_only() {
        assert!(reorg_allowed(1, w(100), w(101)));
        assert!(reorg_allowed(MAX_REORG, w(100), w(101)));
        assert!(!reorg_allowed(MAX_REORG, w(100), w(100)), "a tie stays with the first seen");
        assert!(!reorg_allowed(3, w(100), w(99)));
    }

    #[test]
    fn deep_switch_needs_twice_the_work() {
        let d = MAX_REORG + 1;
        assert!(!reorg_allowed(d, w(100), w(199)), "just under 2x is refused");
        assert!(reorg_allowed(d, w(100), w(200)), "exactly 2x is enough");
        assert!(reorg_allowed(MAX_DEEP_REORG, w(100), w(200)));
        assert!(!reorg_allowed(MAX_DEEP_REORG, w(100), w(150)));
    }

    #[test]
    fn deeper_than_the_window_never_switches() {
        assert!(!reorg_allowed(MAX_DEEP_REORG + 1, w(100), w(1_000_000)));
        assert!(!reorg_allowed(u32::MAX, w(1), w(u64::MAX)));
    }

    /// A stranded node: 18 blocks above the fork against a network branch of 54 at the
    /// same target. The old rule (more than 12 deep never) kept it stranded; the new one switches it.
    #[test]
    fn the_testnet_split_heals() {
        let per_block = Work::of_bits(0xE180_0000).unwrap();
        let blocks = |n: u64| (0..n).fold(Work::ZERO, |a, _| a + per_block);
        assert!(reorg_allowed(18, blocks(18), blocks(54)));
        assert!(!reorg_allowed(18, blocks(18), blocks(35)), "under 2x (35 vs 18) still waits");
        assert!(reorg_allowed(18, blocks(18), blocks(36)));
    }

    #[test]
    fn the_largest_works_do_not_wrap() {
        // MAX_DEEP_REORG blocks of the largest per-block work (target 2^23): doubling stays exact.
        let max_block = Work::of_target(&nb_block::Target::from_bits(0x0080_0000).unwrap());
        let ours = (0..MAX_DEEP_REORG).fold(Work::ZERO, |a, _| a + max_block);
        let twice = ours + ours;
        assert!(twice > ours);
        assert!(reorg_allowed(MAX_DEEP_REORG, ours, twice));
        assert!(!reorg_allowed(MAX_DEEP_REORG, ours, twice - Work([1, 0, 0, 0])));
    }
}
