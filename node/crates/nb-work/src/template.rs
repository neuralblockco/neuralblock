// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Block templates and jobs. `Work` builds the coinbase and the transaction set of the next block for a lane, hands
//! the miner a `Job`, keeps the share records that miners and peers report, and rebuilds the full block from a
//! submission.
//!
//! The miner never gets the coinbase whole. The node cuts the encoded coinbase
//! around the extranonce into a prefix and a suffix and sends the Merkle path of
//! the coinbase leaf, so a miner changes the extranonce and recomputes
//! `body_root` without parsing a transaction.
//!
//! A share is bound to the parent of its header. An attempt reported on a job becomes
//! the record of its header. Records are kept per parent, and a job for a child of the tip lists those kept for the
//! parent of the tip, whichever miner found them.
//!
//! `Work` has no lock of its own: the node calls it under its state lock. All
//! of it is local policy except the block it produces, which the chain checks
//! as any other block.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use nb_block::{Header, Target};

use crate::frames::Job;
use crate::mempool::Mempool;
use nb_chain::Block;
use nb_chain::block::{ShareRecord, merkle_root, share_root};
use nb_chain::model::BlockState;
use nb_chain::params::{ChainParams, share_target, subsidy, treasury};
use nb_chain::state::ChainState;
use nb_chain::tx::{LOCK_MLDSA65, Transaction, TxIn, TxOut, h};

/// Bytes of mempool transactions in a template (local policy): 920,000. With the rest of the block, 124 (header) + 5
/// (transaction count) + about 200 (coinbase with its extranonce and the training commitment) + 5 (share count) +
/// 48 · 17,600 (the largest share list, `MAX_LISTED` at S6) = 845,134 bytes, a block stays under 1.8 MB, well within
/// `MAX_BLOCK_BYTES` (4,000,000); `KEPT_JOBS` templates hold at most about 60 MB of transactions.
const BODY_BUDGET: usize = 1_000_000 - 80_000;
const _: () = assert!(BODY_BUDGET + 1_000_000 <= nb_chain::block::MAX_BLOCK_BYTES);
/// Share records kept for one parent: the largest list a block may list (`MAX_LISTED` of either shape, before or after
/// the stack event) plus one eighth for records that arrive late or that a chosen list leaves out. Memory stays bounded:
/// `KEPT_JOBS` rounds of at most this many 48-byte records (about 64 rounds · 19,800 records at S6, under 70 MB).
pub fn max_stored_shares(params: &ChainParams) -> usize {
    let listed = params.max_listed(false, 0).max(params.max_listed(true, 0));
    // At least `MIN_STORED_SHARES`, so a network with a small share ratio (regtest) still keeps a round's late records.
    (listed + listed / 8).max(MIN_STORED_SHARES)
}
/// The floor of `max_stored_shares`: 1,024 records of 48 bytes per round.
pub const MIN_STORED_SHARES: usize = 1_024;
/// Bytes of extranonce in the coinbase.
pub const DEFAULT_EXTRANONCE: u8 = 16;
/// Jobs, and share rounds, that the service keeps; the oldest goes first. A
/// `Submit` or `ShareMsg` for an older job is unknown. The bound limits memory:
/// a template holds up to 1 MB of transactions, so about 64 MB at most.
const KEPT_JOBS: usize = 64;
/// Jobs on the current tip kept at most (a job refresh every 30 s for each miner session: 512 covers hours).
const KEPT_TIP_JOBS: usize = 512;

/// Merkle leaf of a serialised transaction: `H("leaf", BLAKE3(bytes))`.
/// Seconds before a job can be given on a chain that has only its genesis block, `None` when one can. A block is
/// later than its parent and is refused when dated more than `MAX_FUTURE` ahead of the clock: while the genesis block
/// (`GENESIS_TIME`) is dated further ahead than that, every block 1 would be refused.
pub fn job_wait(state: &ChainState, now: u64) -> Option<u64> {
    let wait = state.tip_time().saturating_sub(now.saturating_add(state.params.max_future));
    (state.height() == 0 && wait > 0).then_some(wait)
}

fn leaf_of(bytes: &[u8]) -> [u8; 32] {
    h(b"leaf", &[blake3::hash(bytes).as_bytes()])
}

/// The transaction Merkle root over a non-empty leaf list: a
/// node is `H("node", left, right)` and an odd node at a level is promoted
/// unchanged, never duplicated. Panics on an empty list (a block has a coinbase).
pub fn merkle_root_of(leaves: &[[u8; 32]]) -> [u8; 32] {
    assert!(!leaves.is_empty());
    let mut level: Vec<[u8; 32]> = leaves.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i + 1 < level.len() {
            next.push(h(b"node", &[&level[i], &level[i + 1]]));
            i += 2;
        }
        if i < level.len() {
            next.push(level[i]);
        }
        level = next;
    }
    level[0]
}

/// The Merkle path of the coinbase leaf (position 0), siblings from the bottom
/// level up, given the leaves of the other transactions. The coinbase leaf is
/// unknown until the miner picks an extranonce, so the tree is built with a hole
/// at position 0 and only the nodes that do not depend on the hole are computed.
/// Folding any coinbase leaf with the path gives the root of `merkle_root_of`.
pub fn branch_for_coinbase(other_leaves: &[[u8; 32]]) -> Vec<[u8; 32]> {
    let mut level: Vec<Option<[u8; 32]>> = Vec::with_capacity(other_leaves.len() + 1);
    level.push(None); // the coinbase, not yet computed
    for l in other_leaves {
        level.push(Some(*l));
    }
    let mut branch = Vec::new();
    while level.len() > 1 {
        // The node paired with position 0 is the next entry of the path.
        if let Some(Some(s)) = level.get(1) {
            branch.push(*s);
        }
        let mut next: Vec<Option<[u8; 32]>> = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i + 1 < level.len() {
            next.push(match (level[i], level[i + 1]) {
                (None, _) => None, // the coinbase node, still unknown
                (Some(a), Some(b)) => Some(h(b"node", &[&a, &b])),
                (Some(_), None) => unreachable!("no hole exists outside index 0"),
            });
            i += 2;
        }
        if i < level.len() {
            next.push(level[i]);
        }
        level = next;
    }
    branch
}

/// The minimum share list of a child of the tip mined at `now` (the consensus rules); no minimum at height 0.
pub fn min_shares_next(state: &ChainState, now: u64) -> nb_chain::MinShares {
    let h = state.height();
    let time = now.max(state.median_time().saturating_add(1));
    match h.checked_sub(1).and_then(|p| state.state_at(p)) {
        Some(st_pp) => state.params.min_shares(h + 1, time, &state.tip_state(), &st_pp),
        None => nb_chain::MinShares { kmin: 0, exempt: Some("early"), slow: false, late: false, round_secs: 0 },
    }
}

/// A job together with the data to rebuild its block.
pub struct Template {
    pub job: Job,
    /// Transactions of the block. Index 0 is a coinbase with a zero extranonce
    /// that stands for the real one, which the miner supplies through the job
    /// prefix and suffix.
    pub txs: Vec<Transaction>,
    /// The share list of the block.
    pub shares: Vec<ShareRecord>,
    /// The state of the parent, which the job's attempts are evaluated on (its model goes to the miner on the model
    /// channel).
    pub on: Arc<BlockState>,
}

/// A share a miner reported, after its shape checks: its round (the parent of its header), its record, and what the
/// ticket check needs (the state of the job's parent, the attempt's height, lane and key, the job's share target).
pub struct MinerShare {
    pub parent: [u8; 32],
    pub record: ShareRecord,
    pub key: [u8; 32],
    pub on: Arc<BlockState>,
    pub height: u32,
    pub lane: usize,
    pub share_target: Target,
}

impl MinerShare {
    /// The ticket check (one attempt): needs no lock.
    pub fn check_ticket(&self, params: &ChainParams) -> Result<(), String> {
        if self.share_target.admits(&params.ticket(&self.on, self.height, self.lane, &self.key)) {
            Ok(())
        } else {
            Err("the ticket is above the share target".into())
        }
    }
}

/// The jobs handed out and the share records kept, newest `KEPT_JOBS` of each.
#[derive(Default)]
pub struct Work {
    jobs: BTreeMap<u64, Template>,
    next_id: u64,
    // Job and exact tip that produced the last share-only template.
    sibling: Option<(u64, [u8; 32])>,
    // At most one speculative commitment request for that template.
    handoff_requested: Option<u64>,

    /// Extranonce bytes of the jobs to come.
    pub extranonce_size: u8,
    /// The valid share records, by the parent of their share header: the ones
    /// miners reported and the ones peers relayed. A job for a child of the tip
    /// lists the records kept for the parent of the tip, so a block lists the shares of every miner that reaches
    /// the node.
    rounds: BTreeMap<[u8; 32], BTreeSet<ShareRecord>>,
    /// Parents in order of first record, oldest first.
    round_order: VecDeque<[u8; 32]>,
    /// Training commitments (coinbase prefixes) of share lists, by (tip id, share root), newest last: a list's
    /// commitment needs the replay of every listed share for its gradient sum (minutes at S6 for a full list), so it is
    /// computed once, off the node lock (`take_wanted`, `put_commitment`), and reused by every job on that tip.
    commitments: VecDeque<KeptCommitment>,
    /// The share list of the tip whose commitment a job wanted but did not have: the caller computes it.
    wanted: Option<([u8; 32], Vec<ShareRecord>)>,
    /// Lists up to this long have their commitment computed inline, under the node lock (`None`:
    /// `INLINE_COMMIT_SHARES`). A node whose replays are remote (a pool's miners) sets 0: an inline commitment would
    /// hold the node lock for round trips to the pool, or indefinitely while no verifier is attached.
    pub inline_commit: Option<usize>,
}

/// A kept training commitment: (tip id, share root), the coinbase prefix and the list it commits to.
type KeptCommitment = (([u8; 32], [u8; 32]), Vec<u8>, Vec<ShareRecord>);

/// Share lists up to this long have their commitment computed inline (a few attempts); longer ones off the node lock,
/// the jobs listing no share meanwhile.
pub const INLINE_COMMIT_SHARES: usize = 32;
/// Commitments kept.
const KEPT_COMMITMENTS: usize = 8;

/// The outputs of a coinbase: the miner's output, then the treasury output of `treasury` base units when it is not
/// zero.
pub(crate) fn coinbase_outputs(
    miner_amount: u64,
    treasury: u64,
    miner_lock: [u8; 32],
    treasury_lock: [u8; 32],
    treasury_lock_type: u8,
) -> Vec<TxOut> {
    let mut outputs = vec![TxOut { amount: miner_amount, lock_type: LOCK_MLDSA65, lock_data: miner_lock }];
    if treasury > 0 {
        outputs.push(TxOut { amount: treasury, lock_type: treasury_lock_type, lock_data: treasury_lock });
    }
    outputs
}

/// The block of a job for one extranonce, time and nonce. Fails, cheapest check
/// first, on an extranonce of another length than the job's, a time outside
/// `[time_start, time_start + time_window]`, or a coinbase that does not decode
/// or is not coinbase-shaped. The proof of work is not checked here.
fn build_block(
    job: &Job,
    txs: &[Transaction],
    shares: &[ShareRecord],
    extranonce: &[u8],
    time: u64,
    nonce: u64,
) -> Result<Block, String> {
    if extranonce.len() != job.extranonce_size as usize {
        return Err("extranonce length does not match the job".into());
    }
    if time < job.time_start || time > job.time_start.saturating_add(u64::from(job.time_window)) {
        return Err("time outside the job window".into());
    }
    let mut cb_bytes = Vec::with_capacity(job.coinbase_prefix.len() + extranonce.len() + job.coinbase_suffix.len());
    cb_bytes.extend_from_slice(&job.coinbase_prefix);
    cb_bytes.extend_from_slice(extranonce);
    cb_bytes.extend_from_slice(&job.coinbase_suffix);
    let coinbase = Transaction::decode(&cb_bytes).map_err(|e| format!("coinbase: {e}"))?;
    if !coinbase.is_coinbase() {
        return Err("the rebuilt transaction is not a coinbase".into());
    }
    // Index 0 of the template is the placeholder coinbase.
    let mut all = vec![coinbase];
    all.extend(txs[1..].iter().cloned());
    let header = Header {
        version: job.version,
        parent: job.parent,
        merkle_root: merkle_root(&all),
        share_root: share_root(shares),
        time,
        bits: job.bits,
        nonce,
        lane: job.lane,
        aflags: job.aflags,
    };
    Ok(Block { header, txs: all, shares: shares.to_vec() })
}

impl Work {
    /// An empty service with job id 1 next and the default extranonce size.
    pub fn new() -> Work {
        Work { next_id: 1, extranonce_size: DEFAULT_EXTRANONCE, ..Work::default() }
    }

    /// `new` with a first job id drawn at random, below 2^48: an id of an earlier run of the node then names no job of
    /// this run.
    pub fn for_run() -> Work {
        use std::hash::{BuildHasher, Hasher};
        let drawn = std::collections::hash_map::RandomState::new().build_hasher().finish();
        Work { next_id: (drawn >> 16).max(1), ..Work::new() }
    }

    /// The template of job `id` while it is among the newest `KEPT_JOBS`.
    pub fn job(&self, id: u64) -> Option<&Template> {
        self.jobs.get(&id)
    }

    /// The id of the newest job when it is still the job to work on: its block is a child of `tip` and it was made
    /// less than `max_age` seconds before `now`. A new session takes it instead of a job of its own, so sessions that
    /// come and go do not push the jobs of the others out of the `KEPT_JOBS` kept.
    pub fn current(&self, tip: &[u8; 32], lane: u8, now: u64, max_age: u64) -> Option<u64> {
        let (id, template) = self.jobs.iter().rev().find(|(_, t)| t.job.lane == lane)?;
        // `expiry` is the creation time plus 300 s
        let made = template.job.expiry.saturating_sub(300);
        (template.job.parent == *tip && now.saturating_sub(made) < max_age).then_some(*id)
    }

    /// A short round was serving shares only. The normal job builder still checks
    /// the full list and prepares the commitment before issuing a child.
    pub fn can_leave_share_only(&self, state: &ChainState, now: u64) -> bool {
        let Some((_, last)) = self.jobs.last_key_value() else {
            return false;
        };
        if last.job.target != [0; 32]
            || last.job.share_target == [0; 32]
            || last.job.height != state.height()
            || last.job.parent != state.tip().header.parent
        {
            return false;
        }
        let min = min_shares_next(state, now).kmin;
        if min == 0 {
            return true;
        }
        let Some(held) = self.rounds.get(&last.job.parent) else {
            return false;
        };
        held.len() >= min && state.listable_shares(held.iter().copied()).len() >= min
    }

    /// Queue only the commitment. A worker will recheck the tip and push the
    /// completed child through make_job. Never extend a job or change its target.
    pub fn request_share_handoff(&mut self, state: &ChainState, now: u64, reserve: u64) -> bool {
        let Some((&id, last)) = self.jobs.last_key_value() else { return false };
        let tip = state.tip_id();
        if self.sibling != Some((id, tip))
            || self.handoff_requested == Some(id)
            || self.wanted.is_some()
            || last.job.expiry <= now.saturating_add(reserve)
            || last.job.target != [0; 32]
            || last.job.share_target == [0; 32]
            || last.job.height != state.height()
            || last.job.parent != state.tip().header.parent
        {
            return false;
        }
        let min = min_shares_next(state, now).kmin;
        if min == 0 {
            return false;
        }
        let Some(held) = self.rounds.get(&last.job.parent) else { return false };
        if held.len() < min {
            return false;
        }
        let shares = state.listable_shares(held.iter().copied());
        if shares.len() < min
            || shares.len() <= self.inline_commit.unwrap_or(INLINE_COMMIT_SHARES)
            || self.covered_commitment(&tip, &shares, min).is_some()
        {
            return false;
        }
        self.handoff_requested = Some(id);
        self.wanted = Some((tip, shares));
        true
    }

    /// Drops job `id`; its share round is kept.
    pub fn forget(&mut self, id: u64) {
        self.jobs.remove(&id);
    }

    /// Builds the job for a child of the tip on `lane` and returns its id. The coinbase commits to the height and
    /// `model_root` of the tip, pays `miner_lock` the reward plus the fees minus the treasury share, and the treasury
    /// share to the network's lock. Transactions come from the mempool, highest fee first, within `BODY_BUDGET`
    /// bytes. The share list is the records kept for the parent of the tip, checked again on the chain, in key order
    /// and cut to the cap. `now` is the node's clock in Unix seconds.
    pub fn make_job(
        &mut self,
        state: &ChainState,
        mempool: &Mempool,
        miner_lock: [u8; 32],
        lane: u8,
        now: u64,
    ) -> Result<u64, String> {
        if let Some(wait) = job_wait(state, now) {
            return Err(format!("the chain starts in {wait} s: no job before then"));
        }
        let tip = state.tip_state();
        if lane as usize >= tip.lanes() {
            return Err(format!("lane {lane} is not a lane of the chain ({} lanes)", tip.lanes()));
        }
        let height = state.height() + 1;
        let reward = subsidy(height);
        let t_share = treasury(height, reward);
        let chosen = mempool.candidates(state, BODY_BUDGET);
        let fees: u128 = chosen
            .iter()
            .map(|tx| {
                let mut sum_in: u128 = 0;
                for input in &tx.inputs {
                    let op = nb_chain::OutPoint { txid: input.prev_txid, index: input.prev_index };
                    sum_in += state.utxo(&op).map(|u| u.amount as u128).unwrap_or(0);
                }
                let sum_out: u128 = tx.outputs.iter().map(|o| o.amount as u128).sum();
                sum_in.saturating_sub(sum_out)
            })
            .sum();
        let miner_amount = reward as u128 + fees - t_share as u128;
        if miner_amount > u64::MAX as u128 {
            return Err("reward plus fees overflows".into());
        }

        let outputs = coinbase_outputs(
            miner_amount as u64,
            t_share,
            miner_lock,
            state.params.treasury_lock,
            state.params.treasury_lock_type,
        );
        // The share list first: the coinbase commits to the model step it makes (the consensus rules).
        // The records kept were each checked when they arrived (a miner's ticket, a peer's replay), on the round's own
        // state, so they are not evaluated again here: under the node lock that cost one attempt per record per job.
        let kept = self.rounds.get(&state.tip().header.parent).cloned().unwrap_or_default();
        let mut shares = state.listable_shares(kept);
        // The minimum share list of the next block (the consensus rules): never a job that cannot be valid. When the
        // tip's round holds too few shares for any child, the miners work on a sibling of the tip instead, whose
        // attempts add to that same round (the node rules, minimum share list).
        let min = min_shares_next(state, now);
        if shares.len() < min.kmin {
            return self.make_sibling_job(state, miner_lock, lane, now);
        }
        let tip_id = state.tip_id();
        let prefix = match self.commitment(&tip_id, &shares) {
            Some(p) => p,
            None if shares.len() <= self.inline_commit.unwrap_or(INLINE_COMMIT_SHARES) => {
                let p = state.next_commitment(&shares).map_err(|e| e.to_string())?;
                self.put_commitment(tip_id, &shares, p.clone());
                p
            }
            None if min.kmin > 0 => {
                let n = shares.len();
                match self.covered_commitment(&tip_id, &shares, min.kmin) {
                    // An earlier commitment covers the minimum: list its shares now, the full list's comes next.
                    Some((p, listed)) => {
                        self.wanted = Some((tip_id, std::mem::replace(&mut shares, listed)));
                        p
                    }
                    // A list without it would be below the minimum: no job until its commitment is computed (off the
                    // lock by the caller; seconds with the round's running sum), then a job that lists it.
                    None => {
                        self.wanted = Some((tip_id, shares));
                        return Err(format!(
                            "waiting for the commitment of {n} listed shares (the minimum is {})",
                            min.kmin
                        ));
                    }
                }
            }
            None => {
                // Computed off the lock by the caller; this job lists no share meanwhile.
                self.wanted = Some((tip_id, std::mem::take(&mut shares)));
                match self.commitment(&tip_id, &shares) {
                    Some(p) => p,
                    None => {
                        let p = state.next_commitment(&shares).map_err(|e| e.to_string())?;
                        self.put_commitment(tip_id, &shares, p.clone());
                        p
                    }
                }
            }
        };
        let coinbase_tx = |ex: u8| {
            let mut witness = prefix.clone();
            witness.extend(std::iter::repeat_n(ex, self.extranonce_size as usize));
            Transaction {
                version: 1,
                inputs: vec![TxIn { prev_txid: [0u8; 32], prev_index: 0xFFFF_FFFF, witness }],
                outputs: outputs.clone(),
            }
        };
        // Encode the coinbase with extranonce bytes 0x00 and with 0xFF. The first differing byte starts the
        // extranonce; cutting its `n` bytes out gives the prefix and the suffix.
        let zeros = coinbase_tx(0x00);
        let ones = coinbase_tx(0xFF);
        let bytes_a = zeros.encode();
        let bytes_b = ones.encode();
        if bytes_a.len() != bytes_b.len() {
            return Err("placeholder changed the coinbase length".into());
        }
        let off = bytes_a
            .iter()
            .zip(bytes_b.iter())
            .position(|(a, b)| a != b)
            .ok_or("placeholder extranonce not found in the coinbase")?;
        let n = self.extranonce_size as usize;
        let coinbase_prefix = bytes_a[..off].to_vec();
        let coinbase_suffix = bytes_a[off + n..].to_vec();

        let other_leaves: Vec<[u8; 32]> = chosen.iter().map(|tx| leaf_of(&tx.encode())).collect();
        let branch = branch_for_coinbase(&other_leaves);

        let bits = state.next_bits(lane as usize).map_err(|e| e.to_string())?;
        let target = Target::from_bits(bits).map_err(|e| e.to_string())?;
        let round_target = share_target(&target, state.params.share_ratio(tip.stacked, height));
        // The later of the clock and the median time plus one, so the header time passes the median rule when the
        // clock lags. A job on the same tip as the newest one starts one second after it, so it gives new nonces even
        // when the clock has not moved; at most 60 s ahead of the clock.
        let after_newest = self
            .jobs
            .last_key_value()
            .filter(|(_, t)| t.job.parent == state.tip_id())
            .map_or(0, |(_, t)| t.job.time_start.saturating_add(1).min(now.saturating_add(60)));
        let starting_time = now.max(state.median_time().saturating_add(1)).max(after_newest);
        let id = self.next_id;
        self.next_id += 1;
        let tx_count = (chosen.len() + 1) as u32;
        let dataset = state.params.dataset(tip.stacked, tip.lanes(), lane as usize, height);
        let job = Job {
            id,
            clean: true,
            version: 1,
            parent: state.tip_id(),
            time_start: starting_time,
            time_window: 3600,
            lane,
            aflags: state.params.bind_flags(height),
            bits,
            target: target.0,
            share_target: round_target.0,
            coinbase_prefix,
            coinbase_suffix,
            extranonce_size: self.extranonce_size,
            branch,
            tx_count,
            share_root: share_root(&shares),
            height,
            expiry: now.saturating_add(300),
            weights_id: tip.weights_id,
            dataset_id: dataset.id(),
            // The root kept with the state since the block connected (`BindRef::of`), not `tip.bsum.root()`: that hashes
            // every chunk of the bound sum, seconds at S6, and this runs under the node lock for every job.
            bind_root: tip.bind.root,
        };
        let mut txs = vec![zeros];
        txs.extend(chosen);
        self.jobs.insert(id, Template { job, txs, shares, on: tip });
        // Jobs on the current tip stay (up to `KEPT_TIP_JOBS`) however many were made since: a miner may submit on any
        // of them until the next block, which at S6 can be far more than `KEPT_JOBS` refreshes away.
        let tip_id = state.tip_id();
        // Jobs on a parent below the tip's parent can only give side blocks, which the node refuses unchecked; each
        // holds its tip's state, and at S6 every state brings its own next model and bound sum (about 2 GB). They go.
        let tip_parent = state.tip().header.parent;
        self.jobs.retain(|_, t| t.job.parent == tip_id || t.job.parent == tip_parent);
        while self.jobs.len() > KEPT_JOBS {
            let on_tip = self.jobs.first_key_value().is_some_and(|(_, t)| t.job.parent == tip_id);
            if on_tip && self.jobs.len() <= KEPT_TIP_JOBS {
                break;
            }
            self.jobs.pop_first();
        }
        Ok(id)
    }

    /// A share-only job on a sibling of the tip (a child of the tip's parent) with the tip's own share list and
    /// commitment, for when the tip's round holds too few shares for any child (the node rules, minimum share list). A
    /// sibling has the tip's parent, height and model, so the tip's commitment is the sibling's too (`model_root` of the
    /// parent, tag 1 of the same step on the same list, tag 2 of its sum, tag 3 of the same history). Its attempts are
    /// shares of that same round, so mining it fills the round; it carries no transactions (the mempool is on the tip's
    /// UTXO set). Its block target is zero, so it finds no block: a sibling block would only compete with the tip at
    /// equal work and be orphaned (each one also cost the miners a new job), while the round fills the same way.
    fn make_sibling_job(
        &mut self,
        state: &ChainState,
        miner_lock: [u8; 32],
        lane: u8,
        now: u64,
    ) -> Result<u64, String> {
        let h = state.height();
        if h < 2 {
            return Err("the tip's round is short and there is no sibling below height 2".into());
        }
        let p = state.tip().clone();
        let st_pp = state.state_at(h - 1).ok_or("the tip's parent state is not kept")?;
        if lane as usize >= st_pp.lanes() {
            return Err(format!("lane {lane} is not a lane of the tip's parent"));
        }
        let witness = p
            .txs
            .first()
            .and_then(|cb| cb.inputs.first())
            .map(|i| i.witness.clone())
            .ok_or("the tip has no coinbase")?;
        let bind = state.params.verify_bind(h + 2) >= 1;
        nb_chain::ledger::parse_commitment(&witness, h, bind).ok_or("the tip's commitment does not parse")?;
        let prefix = witness[..40 + 2 + 34 * if bind { 3 } else { 2 }].to_vec();
        let reward = subsidy(h);
        let t_share = treasury(h, reward);
        let outputs = coinbase_outputs(
            reward - t_share,
            t_share,
            miner_lock,
            state.params.treasury_lock,
            state.params.treasury_lock_type,
        );
        let coinbase_tx = |ex: u8| {
            let mut witness = prefix.clone();
            witness.extend(std::iter::repeat_n(ex, self.extranonce_size as usize));
            Transaction {
                version: 1,
                inputs: vec![TxIn { prev_txid: [0u8; 32], prev_index: 0xFFFF_FFFF, witness }],
                outputs: outputs.clone(),
            }
        };
        let zeros = coinbase_tx(0x00);
        let (bytes_a, bytes_b) = (zeros.encode(), coinbase_tx(0xFF).encode());
        let off = bytes_a
            .iter()
            .zip(bytes_b.iter())
            .position(|(a, b)| a != b)
            .ok_or("placeholder extranonce not found in the coinbase")?;
        let n = self.extranonce_size as usize;
        let bits = state.params.lane_bits(&st_pp, lane as usize).map_err(|e| e.to_string())?;
        let target = Target::from_bits(bits).map_err(|e| e.to_string())?;
        let round_target = share_target(&target, state.params.share_ratio(st_pp.stacked, h));
        let id = self.next_id;
        self.next_id += 1;
        let dataset = state.params.dataset(st_pp.stacked, st_pp.lanes(), lane as usize, h);
        let job = Job {
            id,
            clean: true,
            version: 1,
            parent: p.header.parent,
            time_start: now.max(state.median_time().saturating_add(1)),
            time_window: 3600,
            lane,
            aflags: state.params.bind_flags(h),
            bits,
            // Share-only: no ticket meets a zero target.
            target: [0u8; 32],
            share_target: round_target.0,
            coinbase_prefix: bytes_a[..off].to_vec(),
            coinbase_suffix: bytes_a[off + n..].to_vec(),
            extranonce_size: self.extranonce_size,
            branch: branch_for_coinbase(&[]),
            tx_count: 1,
            share_root: share_root(&p.shares),
            height: h,
            expiry: now.saturating_add(300),
            weights_id: st_pp.weights_id,
            dataset_id: dataset.id(),
            bind_root: st_pp.bind.root,
        };
        self.sibling = Some((id, state.tip_id()));
        self.jobs.insert(id, Template { job, txs: vec![zeros], shares: p.shares.clone(), on: st_pp });
        Ok(id)
    }

    /// The kept commitment of `shares` on the tip `tip`.
    fn commitment(&self, tip: &[u8; 32], shares: &[ShareRecord]) -> Option<Vec<u8>> {
        let key = (*tip, share_root(shares));
        self.commitments.iter().find(|(k, _, _)| *k == key).map(|(_, p, _)| p.clone())
    }

    /// The newest kept commitment on `tip` of a list of at least `min` shares, all of them in `shares`: when more
    /// shares arrived while it was computed, a job lists those it covers at once (the larger list is computed for the
    /// next job), instead of waiting for a commitment that more shares may outrun again.
    fn covered_commitment(
        &self,
        tip: &[u8; 32],
        shares: &[ShareRecord],
        min: usize,
    ) -> Option<(Vec<u8>, Vec<ShareRecord>)> {
        if min == 0 {
            return None;
        }
        let have: BTreeSet<&ShareRecord> = shares.iter().collect();
        self.commitments
            .iter()
            .rev()
            .filter(|((t, _), _, list)| t == tip && list.len() >= min)
            .find(|(_, _, list)| list.iter().all(|r| have.contains(r)))
            .map(|(_, p, list)| (p.clone(), list.clone()))
    }

    /// Whether the commitment of `shares` on `tip` is kept (the node computes a missing one off its lock first).
    pub fn has_commitment(&self, tip: &[u8; 32], shares: &[ShareRecord]) -> bool {
        self.commitment(tip, shares).is_some()
    }

    /// Keeps the commitment `prefix` of `shares` on the tip `tip` (the newest `KEPT_COMMITMENTS`).
    pub fn put_commitment(&mut self, tip: [u8; 32], shares: &[ShareRecord], prefix: Vec<u8>) {
        let key = (tip, share_root(shares));
        self.commitments.retain(|(k, _, _)| *k != key);
        self.commitments.push_back((key, prefix, shares.to_vec()));
        while self.commitments.len() > KEPT_COMMITMENTS {
            self.commitments.pop_front();
        }
    }

    /// Tip awaiting an off-lock commitment, without consuming the pending request.
    pub fn wanted_tip(&self) -> Option<[u8; 32]> {
        self.wanted.as_ref().map(|(tip, _)| *tip)
    }

    /// The share list of a tip whose commitment a job wanted and did not have (once): the caller computes it without
    /// the node lock (`ChainParams::commitment_for`), keeps it with `put_commitment` and makes new jobs.
    pub fn take_wanted(&mut self) -> Option<([u8; 32], Vec<ShareRecord>)> {
        self.wanted.take()
    }

    /// Records a share that a miner reports on job `id`: the record of the attempt header with this extranonce, time
    /// and nonce, kept for the job's parent. Unless `check` is false, its ticket on the job's model must meet the
    /// job's share target (one attempt). Returns the parent and the record when the record is new, for the node to
    /// relay, and `None` for a duplicate or a full round. Fails on an unknown job, a malformed attempt or a ticket
    /// above the share target.
    pub fn add_share(
        &mut self,
        params: &ChainParams,
        id: u64,
        extranonce: &[u8],
        time: u64,
        nonce: u64,
        check: bool,
    ) -> Result<Option<([u8; 32], ShareRecord)>, String> {
        let share = self.share_check(id, extranonce, time, nonce)?;
        if check {
            share.check_ticket(params)?;
        }
        Ok(self.keep_share(params, &share))
    }

    /// The shape checks of a share a miner reports on job `id` (cheap: no attempt), and what its ticket check needs.
    /// A caller that holds a lock evaluates `MinerShare::check_ticket` without it, then calls `keep_share`.
    pub fn share_check(&self, id: u64, extranonce: &[u8], time: u64, nonce: u64) -> Result<MinerShare, String> {
        let template = self.jobs.get(&id).ok_or("unknown job")?;
        let job = &template.job;
        if extranonce.len() != job.extranonce_size as usize {
            return Err("extranonce length does not match the job".into());
        }
        if time < job.time_start || time > job.time_start.saturating_add(u64::from(job.time_window)) {
            return Err("time outside the job window".into());
        }
        let header = job.header(extranonce, time, nonce);
        Ok(MinerShare {
            parent: job.parent,
            record: ShareRecord::of_header(&header),
            key: header.attempt_key(),
            on: template.on.clone(),
            height: job.height,
            lane: job.lane as usize,
            share_target: Target(job.share_target),
        })
    }

    /// Keeps a checked miner share for its parent: `Some((parent, record))` when the record is new, `None` for a
    /// duplicate or a full round.
    pub fn keep_share(&mut self, params: &ChainParams, share: &MinerShare) -> Option<([u8; 32], ShareRecord)> {
        self.store(share.parent, share.record, max_stored_shares(params)).then_some((share.parent, share.record))
    }

    /// Whether `record` is already kept for `parent`.
    pub fn has_record(&self, parent: &[u8; 32], record: &ShareRecord) -> bool {
        self.rounds.get(parent).is_some_and(|r| r.contains(record))
    }

    /// Keeps records that the caller has checked (a `shares` message of a peer)
    /// for `parent`, at most `max_stored_shares(params)` per parent; returns the ones that were new, in the order given.
    pub fn add_records(&mut self, params: &ChainParams, parent: [u8; 32], records: &[ShareRecord]) -> Vec<ShareRecord> {
        let cap = max_stored_shares(params);
        records.iter().copied().filter(|r| self.store(parent, *r, cap)).collect()
    }

    /// The records kept for `parent`.
    pub fn records(&self, parent: &[u8; 32]) -> Vec<ShareRecord> {
        self.rounds.get(parent).map(|r| r.iter().copied().collect()).unwrap_or_default()
    }

    /// Inserts a record; false for a duplicate or a parent holding `cap` records. The oldest
    /// parents go first once more than `KEPT_JOBS` are kept.
    fn store(&mut self, parent: [u8; 32], record: ShareRecord, cap: usize) -> bool {
        if !self.rounds.contains_key(&parent) {
            self.round_order.push_back(parent);
            while self.round_order.len() > KEPT_JOBS {
                if let Some(old) = self.round_order.pop_front() {
                    self.rounds.remove(&old);
                }
            }
        }
        let round = self.rounds.entry(parent).or_default();
        if round.len() >= cap {
            return false;
        }
        round.insert(record)
    }

    /// Rebuilds the block of job `id` from a submission: the coinbase from the
    /// job's prefix, the extranonce and the job's suffix, then the job's other
    /// transactions and share list. Only the shape is checked (see
    /// `build_block`); the caller runs the header and block checks
    /// and connects the block.
    pub fn submit(&self, id: u64, extranonce: &[u8], time: u64, nonce: u64) -> Result<Block, String> {
        let template = self.jobs.get(&id).ok_or("unknown job")?;
        build_block(&template.job, &template.txs, &template.shares, extranonce, time, nonce)
    }
}
