//! Streaming replay bookkeeping of a full node (the node rules, node policy):
//!
//! - **Cache.** Every share record replayed at relay time (a peer's `shares`, a miner's share) leaves a verdict keyed by
//!   its attempt key in its round: `key → (valid, lane, hmax)` (`hmax` only when it is the evaluator's own result).
//!   Bounded: the newest `KEEP_ROUNDS` rounds of at most `max_stored_shares` verdicts each.
//! - **Budget.** A block is charged one token for its own attempt and one per listed share without a cached verdict
//!   (the consensus rules, the node rules).
//! - **Unseen deferral.** A block with more than `U` unseen listed shares (2,000 at S6, 1,000 at S24) is verified after
//!   competing blocks of the same parent with fewer (it waits while one of them is being verified); mining goes on on the
//!   current tip meanwhile.
//! - **Core sample.** After a block passes, `CORE_SAMPLE` (256) of its listed shares of the block's lane, drawn from
//!   `BLAKE3("nb-core" ‖ block id)`, are replayed again on a background thread and compared with their cached verdicts;
//!   a mismatch takes the replay device out of service (the node rules).
//! - **Statistics** for `getreplaystats`.
//!
//! The gradients themselves are kept by the evaluator (the node rules, resident round sums): relay-time replays go
//! into the round's resident sum on the device (`ChainParams::round_add`), and a block's list is reconciled from it
//! (`ChainParams::verify_block`, `Evaluator::resident_list`). An evaluator without resident sums replays whole lists.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nb_block::Target;
use nb_chain::Block;
use nb_chain::model::BlockState;
use nb_chain::params::share_target;
use nb_json::Value;

use crate::node::Node;

/// `U`: unseen listed shares above which a block is verified after competing blocks with fewer (S6, S24).
pub const UNSEEN_LIMIT: [usize; 2] = [2_000, 1_000];
/// `CORE_SAMPLE`: listed shares replayed again per block as a self-test of the cache path.
pub const CORE_SAMPLE: usize = 256;
/// Rounds whose verdicts are kept (the two live rounds and a few behind, for side branches).
const KEEP_ROUNDS: usize = 8;
/// Blocks whose listed and unseen counts `getreplaystats` reports.
const RECENT_BLOCKS: usize = 144;
/// The longest a block with many unseen shares waits for competing blocks.
const DEFER_MAX: Duration = Duration::from_secs(600);
/// The window of the replay duty.
const DUTY_WINDOW: Duration = Duration::from_secs(3600);

/// A cached verdict of one replayed share record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShareVerdict {
    pub valid: bool,
    pub lane: u8,
    /// The attempt's `hmax`, when the verdict is the evaluator's own result.
    pub hmax: Option<i64>,
}

/// Counters of `getreplaystats`.
#[derive(Default, Clone, Debug)]
pub struct ReplayStats {
    /// Attempts evaluated for relayed and miner records.
    pub relay_attempts: u64,
    /// Attempts evaluated for blocks (their own and every listed share: the list's gradient sum).
    pub block_attempts: u64,
    /// Listed shares that had a cached verdict when their block arrived.
    pub cache_hits: u64,
    /// Listed shares of the checked blocks.
    pub listed: u64,
    /// Blocks verified after competing ones for their many unseen shares.
    pub deferred: u64,
    /// The latest blocks: (id, listed, unseen).
    pub recent: VecDeque<([u8; 32], u32, u32)>,
    pub core_checked: u64,
    pub core_mismatches: u64,
    pub evidence_sent: u64,
    pub evidence_received: u64,
    /// Replay time in the last hour: (end, duration).
    pub busy: VecDeque<(Instant, Duration)>,
}

/// One round of cached verdicts: the parent of its share headers, and the verdict of each attempt key.
type Round = ([u8; 32], HashMap<[u8; 32], ShareVerdict>);

/// The cache, the blocks being verified per parent and the statistics.
#[derive(Default)]
pub struct ReplayBook {
    rounds: VecDeque<Round>,
    /// Blocks with at most `U` unseen shares being verified, per parent.
    light: HashMap<[u8; 32], usize>,
    pub stats: ReplayStats,
}

impl ReplayBook {
    /// Keeps a verdict of round `round` (at most `cap` per round, the newest `KEEP_ROUNDS` rounds).
    pub fn insert(&mut self, round: [u8; 32], key: [u8; 32], v: ShareVerdict, cap: usize) {
        if let Some((_, m)) = self.rounds.iter_mut().find(|(r, _)| *r == round) {
            if m.len() < cap || m.contains_key(&key) {
                m.insert(key, v);
            }
            return;
        }
        let mut m = HashMap::new();
        m.insert(key, v);
        self.rounds.push_back((round, m));
        while self.rounds.len() > KEEP_ROUNDS {
            self.rounds.pop_front();
        }
    }

    /// The cached verdict of `key` in round `round`.
    pub fn get(&self, round: &[u8; 32], key: &[u8; 32]) -> Option<ShareVerdict> {
        self.rounds.iter().find(|(r, _)| r == round).and_then(|(_, m)| m.get(key).copied())
    }

    fn note_busy(&mut self, d: Duration) {
        let now = Instant::now();
        self.stats.busy.push_back((now, d));
        while self.stats.busy.front().is_some_and(|(t, _)| now.duration_since(*t) > DUTY_WINDOW) {
            self.stats.busy.pop_front();
        }
    }

    /// Replay time over the last hour, in thousandths of the hour.
    pub fn duty_permille(&self) -> u64 {
        let total: Duration = self.stats.busy.iter().map(|(_, d)| *d).sum();
        (total.as_millis() * 1_000 / DUTY_WINDOW.as_millis()) as u64
    }
}

/// The indices of the core sample of a block (the node rules): `n` listed shares of the lane, for `i = 0, 1, …` the
/// index `LE64(BLAKE3(seed ‖ LE32(lane) ‖ LE32(i))[0..8]) mod n`, repeats skipped, until `CORE_SAMPLE` distinct ones
/// or all `n`; `seed = BLAKE3("nb-core" ‖ block hash)`.
pub fn core_sample(block_id: &[u8; 32], lane: u8, n: usize) -> Vec<usize> {
    let want = CORE_SAMPLE.min(n);
    let mut seed = blake3::Hasher::new();
    seed.update(b"nb-core");
    seed.update(block_id);
    let seed = *seed.finalize().as_bytes();
    let mut taken = vec![false; n];
    let mut out = Vec::with_capacity(want);
    let mut i: u32 = 0;
    while out.len() < want {
        let mut h = blake3::Hasher::new();
        h.update(&seed);
        h.update(&u32::from(lane).to_le_bytes());
        h.update(&i.to_le_bytes());
        let d = h.finalize();
        let x = u64::from_le_bytes(d.as_bytes()[..8].try_into().expect("8 bytes"));
        let idx = (x % n as u64) as usize;
        if !taken[idx] {
            taken[idx] = true;
            out.push(idx);
        }
        i = i.wrapping_add(1);
    }
    out
}

/// A block being verified with at most `U` unseen shares: counted for its parent until dropped.
pub struct Light {
    node: Node,
    parent: [u8; 32],
}

impl Drop for Light {
    fn drop(&mut self) {
        let mut book = self.node.replay.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = book.light.get_mut(&self.parent) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                book.light.remove(&self.parent);
            }
        }
    }
}

impl Node {
    /// Keeps the verdict of a record of round `round` that passed its replay.
    pub(crate) fn cache_verdict(&self, round: [u8; 32], key: [u8; 32], lane: u8, hmax: Option<i64>) {
        let cap = nb_work::template::max_stored_shares(&self.network.chain);
        self.replay.lock().expect("replay lock").insert(round, key, ShareVerdict { valid: true, lane, hmax }, cap);
    }

    /// Counts replay time and attempts (`relay` at relay time, `block` for a block).
    pub(crate) fn note_replay(&self, d: Duration, relay: u64, block: u64) {
        let mut book = self.replay.lock().expect("replay lock");
        book.stats.relay_attempts += relay;
        book.stats.block_attempts += block;
        book.note_busy(d);
    }

    /// Counts an evidence message sent (`from` none) or received.
    pub(crate) fn note_evidence(&self, sent: bool) {
        let mut book = self.replay.lock().expect("replay lock");
        if sent {
            book.stats.evidence_sent += 1;
        } else {
            book.stats.evidence_received += 1;
        }
    }

    /// The attempt keys of `block`'s listed shares (round `PP` = `parent.parent`, lane targets of children of `PP`),
    /// in list order; `None` for a record whose lane is out of range (the block fails its shape check anyway).
    pub(crate) fn listed_keys(&self, block: &Block, pp: &[u8; 32], st_pp: &BlockState) -> Vec<Option<[u8; 32]>> {
        let params = &self.network.chain;
        block
            .shares
            .iter()
            .map(|r| params.lane_bits(st_pp, r.lane as usize).ok().map(|bits| r.key(*pp, bits)))
            .collect()
    }

    /// Listed shares of `block` without a cached valid verdict.
    pub(crate) fn unseen_listed(&self, pp: &[u8; 32], keys: &[Option<[u8; 32]>]) -> usize {
        let book = self.replay.lock().expect("replay lock");
        keys.iter().filter(|k| k.is_none_or(|k| !book.get(pp, &k).is_some_and(|v| v.valid))).count()
    }

    /// Records of round `pp` with a cached valid verdict that the list `keys` leaves out: what the reconciliation of a
    /// resident sum replays again to subtract (an upper bound when the sum already moved to a competing list).
    pub(crate) fn seen_unlisted(&self, pp: &[u8; 32], keys: &[Option<[u8; 32]>]) -> usize {
        let listed: std::collections::HashSet<[u8; 32]> = keys.iter().flatten().copied().collect();
        let book = self.replay.lock().expect("replay lock");
        book.rounds
            .iter()
            .find(|(r, _)| r == pp)
            .map_or(0, |(_, m)| m.iter().filter(|(k, v)| v.valid && !listed.contains(*k)).count())
    }

    /// Before a block of `parent` with `unseen` unseen listed shares is verified: a block with at most `U` registers as
    /// light (the returned guard); one with more waits while light blocks of the same parent are being verified, at most
    /// `DEFER_MAX` (the node rules).
    pub fn replay_turn(&self, parent: [u8; 32], unseen: usize, stacked: bool) -> Option<Light> {
        if unseen <= UNSEEN_LIMIT[stacked as usize] {
            *self.replay.lock().expect("replay lock").light.entry(parent).or_default() += 1;
            return Some(Light { node: self.clone(), parent });
        }
        let start = Instant::now();
        let mut counted = false;
        while start.elapsed() < DEFER_MAX {
            let mut book = self.replay.lock().expect("replay lock");
            if !book.light.contains_key(&parent) {
                break;
            }
            if !counted {
                book.stats.deferred += 1;
                counted = true;
            }
            drop(book);
            std::thread::sleep(Duration::from_millis(50));
        }
        None
    }

    /// After a block passed its check: statistics, verdicts of its listed shares, and its core sample on a background
    /// thread (`st_pp`: the state the shares ran on, at `height - 1`).
    pub(crate) fn after_block_checked(
        &self,
        block: &Block,
        height: u32,
        keys: &[Option<[u8; 32]>],
        unseen: usize,
        st_pp: Arc<BlockState>,
        took: Duration,
    ) {
        let pp = {
            let inner = self.lock_inner();
            inner.blocks.get(&block.header.parent).map(|p| p.header.parent)
        };
        let Some(pp) = pp else { return };
        let id = block.id();
        let listed = block.shares.len();
        // The cached verdicts the core sample compares with, taken before this block's own verdicts are added.
        let sample: Vec<(usize, [u8; 32], ShareVerdict)> = {
            let book = self.replay.lock().expect("replay lock");
            let of_lane: Vec<usize> = (0..listed).filter(|&i| block.shares[i].lane == block.header.lane).collect();
            core_sample(&id, block.header.lane, of_lane.len())
                .into_iter()
                .filter_map(|j| {
                    let i = of_lane[j];
                    let key = keys.get(i).copied().flatten()?;
                    book.get(&pp, &key).filter(|v| v.hmax.is_some()).map(|v| (i, key, v))
                })
                .collect()
        };
        {
            let cap = nb_work::template::max_stored_shares(&self.network.chain);
            let mut book = self.replay.lock().expect("replay lock");
            book.stats.block_attempts += 1 + listed as u64;
            book.stats.listed += listed as u64;
            book.stats.cache_hits += listed.saturating_sub(unseen) as u64;
            book.stats.recent.push_back((id, listed as u32, unseen as u32));
            while book.stats.recent.len() > RECENT_BLOCKS {
                book.stats.recent.pop_front();
            }
            book.note_busy(took);
            for (r, k) in block.shares.iter().zip(keys) {
                if let Some(k) = k
                    && book.get(&pp, k).is_none()
                {
                    book.insert(pp, *k, ShareVerdict { valid: true, lane: r.lane, hmax: None }, cap);
                }
            }
        }
        if !self.verify_pow || sample.is_empty() {
            return;
        }
        let node = self.clone();
        let shares: Vec<_> = sample.iter().map(|(i, _, _)| block.shares[*i]).collect();
        std::thread::spawn(move || {
            let params = &node.network.chain;
            let ratio = params.share_ratio(st_pp.stacked, st_pp.height);
            let (mut checked, mut bad) = (0u64, 0u64);
            for ((_, key, v), r) in sample.iter().zip(&shares) {
                let lane = r.lane as usize;
                let Ok(bits) = params.lane_bits(&st_pp, lane) else { continue };
                let target = share_target(&Target::from_bits(bits).expect("lane bits are valid"), ratio);
                let o = params.outcome(&st_pp, height - 1, lane, key);
                checked += 1;
                if target.admits(&o.ticket) != v.valid || Some(o.hmax) != v.hmax {
                    bad += 1;
                }
            }
            if bad > 0 {
                let why =
                    format!("core sample of block {}: {bad} of {checked} replays differ from the cache", hex(&id));
                eprintln!("nb-node: {why}");
                params.report_mismatch(&why);
            }
            let mut book = node.replay.lock().expect("replay lock");
            book.stats.core_checked += checked;
            book.stats.core_mismatches += bad;
        });
    }

    /// `getreplaystats` (the node rules): replay duty over the last hour, cache hits of the recent blocks, unseen
    /// shares per block, core-sample results, evidence sent and received.
    pub fn replay_stats(&self) -> Value {
        let book = self.replay.lock().expect("replay lock");
        let s = &book.stats;
        let (listed, unseen) = s.recent.iter().fold((0u64, 0u64), |(l, u), (_, a, b)| (l + *a as u64, u + *b as u64));
        let recent: Vec<Value> = s
            .recent
            .iter()
            .rev()
            .take(12)
            .map(|(id, l, u)| {
                Value::Object(
                    [
                        ("hash".to_string(), Value::String(hex(id))),
                        ("listed".to_string(), Value::Number(*l as i64)),
                        ("unseen".to_string(), Value::Number(*u as i64)),
                    ]
                    .into_iter()
                    .collect(),
                )
            })
            .collect();
        let n = |x: u64| Value::Number(x.min(i64::MAX as u64) as i64);
        Value::Object(
            [
                ("dutypermille", n(book.duty_permille())),
                ("relayattempts", n(s.relay_attempts)),
                ("blockattempts", n(s.block_attempts)),
                ("listed", n(s.listed)),
                ("cachehits", n(s.cache_hits)),
                ("recentlisted", n(listed)),
                ("recentunseen", n(unseen)),
                ("cachehitpermille", n(((listed - unseen) * 1_000).checked_div(listed).unwrap_or(0))),
                ("deferred", n(s.deferred)),
                ("coresampled", n(s.core_checked)),
                ("coremismatches", n(s.core_mismatches)),
                ("evidencesent", n(s.evidence_sent)),
                ("evidencereceived", n(s.evidence_received)),
                ("recent", Value::Array(recent)),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
        )
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // the node rules: the core sample takes min(256, n) distinct indices below n, fixed by the block hash.
    #[test]
    fn the_core_sample_is_distinct_bounded_and_fixed() {
        let id = [7u8; 32];
        let s = core_sample(&id, 0, 1_000);
        assert_eq!(s.len(), CORE_SAMPLE);
        let mut d = s.clone();
        d.sort_unstable();
        d.dedup();
        assert_eq!(d.len(), CORE_SAMPLE);
        assert!(s.iter().all(|&i| i < 1_000));
        assert_eq!(s, core_sample(&id, 0, 1_000));
        assert_ne!(s, core_sample(&[8u8; 32], 0, 1_000));
        let all = core_sample(&id, 0, 10);
        assert_eq!(all.len(), 10);
        assert!(core_sample(&id, 0, 0).is_empty());
    }

    // The cache keeps at most `cap` verdicts per round and the newest `KEEP_ROUNDS` rounds.
    #[test]
    fn the_cache_is_bounded() {
        let mut b = ReplayBook::default();
        let v = ShareVerdict { valid: true, lane: 0, hmax: Some(1) };
        for i in 0..10u8 {
            b.insert([0; 32], [i; 32], v, 4);
        }
        assert_eq!((0..10u8).filter(|i| b.get(&[0; 32], &[*i; 32]).is_some()).count(), 4);
        for r in 1..=KEEP_ROUNDS as u8 {
            b.insert([r; 32], [0; 32], v, 4);
        }
        assert!(b.get(&[0; 32], &[0; 32]).is_none(), "the oldest round left");
        assert!(b.get(&[KEEP_ROUNDS as u8; 32], &[0; 32]).is_some());
    }
}
