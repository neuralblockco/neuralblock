// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Chain state: the UTXO set, connect and disconnect of blocks, the conservation invariant and reorganisations, plus
//! the block states (models, lane anchors, growth counters) of the recent best chain and its checkpoints
//!.
//!
//! Usage contract. `check_header` applies the header rules to a child of the tip. `connect_block` then checks the
//! body, the proof of work and the share list, and applies the transactions; callers that already verified a block
//! use `connect_verified`. `ChainState` is a single-owner value without locking. Everything is deterministic: ordered
//! maps only, no clock (the current time is a parameter), no floating point.
//!
//! Memory: a model state is large (about 1.2 GB at S6), so by default we keep the tip and its parent, plus
//! checkpoints at the last two heights divisible by `CHECKPOINT_EVERY`, each with its parent's state. A
//! reorganisation (at most `MAX_DEEP_REORG` blocks) or a disconnect replays from the newest checkpoint at or below the new
//! tip (two cover any 12-block reorganisation), or from the genesis state.
//! Set NB_KEEP_GRANDPARENT=1 to keep one more recent state in memory after a new block connects.
//! This lets a competing child reuse its parent and grandparent. Checkpoint files are unchanged.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use nb_block::{Header, Target};

use crate::block::{Block, MAX_BLOCK_BYTES, ShareRecord};
use crate::model::{BlockState, ProofError};
use crate::params::{COINBASE_MATURITY, ChainParams, MAX_DEEP_REORG, MTP_WINDOW, share_target, subsidy, treasury};
use crate::tx::{MAX_INPUTS, MAX_OUTPUTS, MAX_TX_BYTES, TxOut};
use crate::work::Work;

/// A block removed by a reorganisation: its id.
pub type RemovedBlock = [u8; 32];

/// Checkpoints kept in memory; older ones go to files in the checkpoint directory when one is set
/// (`set_checkpoint_dir`), back to `MAX_DEEP_REORG + checkpoint_every` blocks below the tip.
const CHECKPOINTS_KEPT: usize = 2;

/// The states of a block and of its parent (`ChainState::states_at_plan`): kept, or to be replayed.
pub enum StatesAt {
    Kept(Arc<BlockState>, Arc<BlockState>),
    Replay(StateReplay),
}

/// A replay of verified blocks on a known state: the state `p` of a block at `height` (its header `header`), its
/// parent's state `pp`, and the blocks to replay on it, oldest first, each the child of the one before. The proofs
/// were checked when the blocks were accepted, so no target is compared; the model updates still run.
pub struct StateReplay {
    // Capture the exact chain prefix. Disk reads and genesis expansion happen in run(), outside the node lock.
    disk: Option<Box<ReplayPrefix>>,
    height: u32,
    p: Arc<BlockState>,
    pp: Arc<BlockState>,
    header: Header,
    blocks: Vec<Block>,
}

type ReplayPrefix = (Option<std::path::PathBuf>, [u8; 32], Vec<Block>);

impl StateReplay {
    /// A replay on the states `p` (of the block at `height`, whose header is `header`) and `pp`, with no block yet.
    pub fn from_states(height: u32, p: Arc<BlockState>, pp: Arc<BlockState>, header: Header) -> StateReplay {
        StateReplay { disk: None, height, p, pp, header, blocks: Vec::new() }
    }

    /// Appends blocks to replay after the ones already planned (a side branch above its fork point).
    pub fn extend(&mut self, blocks: impl IntoIterator<Item = Block>) {
        self.blocks.extend(blocks);
    }

    /// The states of the last block and of its parent.
    pub fn run(self, params: &ChainParams) -> Result<(Arc<BlockState>, Arc<BlockState>), ProofError> {
        let (mut p, mut pp, mut parent, mut height) = (self.p, self.pp, self.header, self.height);
        let mut prefix = Vec::new();
        if let Some(source) = self.disk {
            let (dir, chain_id, blocks) = *source;
            let end = (blocks.len() - 1) as u32;
            let (base, a, b) = ChainState::load_for_branch(dir.as_deref(), params, &chain_id, &blocks, end)
                .unwrap_or_else(|| {
                    let g = Arc::new(params.genesis_state(&blocks[0].header));
                    (0, g.clone(), g)
                });
            height = base;
            parent = blocks[base as usize].header;
            p = a;
            pp = b;
            prefix = blocks;
        }
        let start = if prefix.is_empty() { 0 } else { height as usize + 1 };
        for block in prefix[start..].iter().chain(&self.blocks) {
            height += 1;
            let (next, _) = params.verify_block(false, false, block, &parent, height, &p, &pp)?;
            pp = p;
            p = Arc::new(next);
            parent = block.header;
        }
        Ok((p, pp))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct OutPoint {
    pub txid: [u8; 32],
    pub index: u32,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Utxo {
    pub amount: u64,
    pub lock_type: u8,
    pub lock_data: [u8; 32],
    pub height: u32,
    pub coinbase: bool,
}

impl Utxo {
    pub fn as_txout(&self) -> TxOut {
        TxOut { amount: self.amount, lock_type: self.lock_type, lock_data: self.lock_data }
    }
}

#[derive(Debug)]
/// Why a block cannot be connected. Any of them makes the block invalid for the current tip, except that
/// `Conservation` and `Genesis` indicate an internal inconsistency or bad parameters rather than a bad block.
pub enum ChainError {
    Decode(String),
    ParentMismatch,
    BadBody(&'static str),
    BodyRootMismatch,
    BodyTooLarge,
    TxTooLarge { index: usize },
    UnknownInput(OutPoint),
    DoubleSpend(OutPoint),
    Immature(OutPoint),
    Witness { index: usize, why: String },
    BadCoinbase(&'static str),
    RewardTooHigh,
    ReorgTooDeep,
    Conservation,
    Genesis(&'static str),
    Proof(ProofError),
}

impl std::fmt::Display for ChainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChainError::Decode(e) => write!(f, "decode: {e}"),
            ChainError::ParentMismatch => write!(f, "parent is not the tip"),
            ChainError::BadBody(why) => write!(f, "bad body: {why}"),
            ChainError::BodyRootMismatch => write!(f, "the header's roots do not match the body"),
            ChainError::BodyTooLarge => write!(f, "block larger than 4,000,000 bytes"),
            ChainError::TxTooLarge { index } => write!(f, "transaction {index} too large"),
            ChainError::UnknownInput(op) => write!(f, "unknown input {}:{}", hex(&op.txid), op.index),
            ChainError::DoubleSpend(op) => write!(f, "double spend of {}:{}", hex(&op.txid), op.index),
            ChainError::Immature(op) => write!(f, "immature coinbase output {}:{}", hex(&op.txid), op.index),
            ChainError::Witness { index, why } => write!(f, "input {index}: {why}"),
            ChainError::BadCoinbase(why) => write!(f, "bad coinbase: {why}"),
            ChainError::RewardTooHigh => write!(f, "coinbase pays more than the subsidy and fees"),
            ChainError::ReorgTooDeep => write!(f, "reorganisation deeper than 36 blocks"),
            ChainError::Conservation => write!(f, "conservation invariant violated"),
            ChainError::Genesis(why) => write!(f, "genesis: {why}"),
            ChainError::Proof(e) => write!(f, "proof: {e}"),
        }
    }
}

impl std::error::Error for ChainError {}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[derive(Debug)]
/// Header rules for a child of the tip, in the order they are checked.
pub enum HeaderError {
    Version,
    UnknownParent,
    BadLane,
    Difficulty(String),
    BadBits,
    StaleTime,
    FutureTime,
}

impl std::fmt::Display for HeaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HeaderError::Version => write!(f, "header version is not 1"),
            HeaderError::UnknownParent => write!(f, "parent is not the tip"),
            HeaderError::BadLane => write!(f, "lane is not a lane of the chain"),
            HeaderError::Difficulty(e) => write!(f, "difficulty: {e}"),
            HeaderError::BadBits => write!(f, "bits is not the lane's target"),
            HeaderError::StaleTime => write!(f, "time not after the median of the last 11"),
            HeaderError::FutureTime => write!(f, "time too far ahead of the node's clock"),
        }
    }
}

impl std::error::Error for HeaderError {}

mod coins;
mod snapshot;
#[cfg(test)]
pub(crate) use snapshot::write_checkpoint_as;
pub use snapshot::{Snapshot, read_checkpoint, write_checkpoint};

/// What a disconnect needs to undo one connected block. The block itself is kept in `ChainState::blocks`.
#[derive(Clone, Debug)]
struct Undo {
    spent: Vec<(OutPoint, Utxo)>,
    created: Vec<OutPoint>,
    coinbase_out: u128,
    fees: u128,
}

/// The best chain from the genesis block to the tip, with its UTXO set and recent block states.
pub struct ChainState {
    pub params: ChainParams,
    /// The genesis block id, used as `chain_id` in signature messages.
    pub chain_id: [u8; 32],
    /// When false the targets of the block and of its shares are not compared (tests of the other rules); the model
    /// step still runs. Always true in the node.
    pub verify_pow: bool,
    blocks: Vec<Block>,
    undos: Vec<Undo>,
    /// Cumulative chainwork up to each block (genesis: 0).
    works: Vec<Work>,
    /// States of the last blocks of the best chain, the tip last; at least the tip and its parent.
    states: VecDeque<Arc<BlockState>>,
    /// Checkpoints at the last heights divisible by `checkpoint_every`, oldest first: the height, its state and its
    /// parent's state (the grandparent of the first replayed block).
    checkpoints: VecDeque<(u32, Arc<BlockState>, Arc<BlockState>)>,
    /// Most recent installed ledger sync point. Its parent may still be assumed,
    /// so keep this out of the normal serialized checkpoint set.
    sync_anchor: Option<(u32, Arc<BlockState>, Arc<BlockState>)>,
    /// Where checkpoints older than the in-memory ones are written (local storage; `None`: not kept, so a fork point
    /// below the in-memory checkpoints is rebuilt from the genesis state).
    checkpoint_dir: Option<std::path::PathBuf>,
    utxos: coins::Coins,
    unspent_total: u128,
    coinbase_total: u128,
    fees_total: u128,
}

impl ChainState {
    /// Builds the state from the genesis block, whose header must carry the anchor target and `GENESIS_TIME` and
    /// whose body must match its roots. Its outputs are unspendable and enter no UTXO set; the initial model is derived from the genesis id.
    pub fn from_genesis(params: ChainParams, genesis: Block) -> Result<ChainState, ChainError> {
        if genesis.header.bits != params.anchor_bits {
            return Err(ChainError::Genesis("bits is not the anchor target"));
        }
        if genesis.header.time != params.genesis_time {
            return Err(ChainError::Genesis("time is not GENESIS_TIME"));
        }
        if genesis.header.lane != 0 || genesis.header.parent != [0; 32] {
            return Err(ChainError::Genesis("lane or parent is not zero"));
        }
        if !genesis.body_ok() {
            return Err(ChainError::Genesis("the roots do not commit to the body"));
        }
        if !genesis.txs.first().is_some_and(|t| t.is_coinbase()) || !genesis.shares.is_empty() {
            return Err(ChainError::Genesis("the body is not a single coinbase"));
        }
        let st = Arc::new(params.genesis_state(&genesis.header));
        Ok(ChainState {
            chain_id: genesis.id(),
            verify_pow: true,
            blocks: vec![genesis],
            undos: Vec::new(),
            works: vec![Work::ZERO],
            states: VecDeque::from([st.clone()]),
            checkpoints: VecDeque::from([(0, st.clone(), st)]),
            sync_anchor: None,
            checkpoint_dir: None,
            utxos: coins::Coins::default(),
            unspent_total: 0,
            coinbase_total: 0,
            fees_total: 0,
            params,
        })
    }

    /// Height of the tip; the genesis block has height 0.
    pub fn height(&self) -> u32 {
        (self.blocks.len() - 1) as u32
    }

    pub fn tip(&self) -> &Block {
        self.blocks.last().expect("genesis is always present")
    }

    pub fn tip_id(&self) -> [u8; 32] {
        self.tip().id()
    }

    pub fn tip_time(&self) -> u64 {
        self.tip().header.time
    }

    /// The block at `height` of the best chain; panics above the tip.
    pub fn block_at(&self, height: u32) -> &Block {
        &self.blocks[height as usize]
    }

    /// The id of the block at `height` of the best chain; panics above the tip.
    pub fn id_at(&self, height: u32) -> [u8; 32] {
        self.blocks[height as usize].id()
    }

    /// Cumulative chainwork of the best chain.
    pub fn chain_work(&self) -> Work {
        *self.works.last().expect("genesis is always present")
    }

    /// Cumulative chainwork up to `height`.
    pub fn work_at(&self, height: u32) -> Work {
        self.works[height as usize]
    }

    /// Median of the times of the last 11 blocks (all of them when fewer exist).
    pub fn median_time(&self) -> u64 {
        let mut times: Vec<u64> = self.blocks.iter().rev().take(MTP_WINDOW).map(|b| b.header.time).collect();
        times.sort_unstable();
        times[times.len() / 2]
    }

    pub fn utxo(&self, op: &OutPoint) -> Option<&Utxo> {
        self.utxos.get(op)
    }

    pub fn utxos(&self) -> &BTreeMap<OutPoint, Utxo> {
        self.utxos.map()
    }

    pub fn unspent_total(&self) -> u128 {
        self.unspent_total
    }

    pub fn coinbase_total(&self) -> u128 {
        self.coinbase_total
    }

    pub fn fees_total(&self) -> u128 {
        self.fees_total
    }

    /// Unspent amounts plus all fees equal all coinbase outputs.
    pub fn conservation(&self) -> bool {
        self.unspent_total + self.fees_total == self.coinbase_total
    }

    /// The state of the tip block.
    pub fn tip_state(&self) -> Arc<BlockState> {
        self.states.back().expect("the tip state is always present").clone()
    }

    /// The state of the block at `height` when it is among the kept states.
    pub fn state_at(&self, height: u32) -> Option<Arc<BlockState>> {
        let back = self.height().checked_sub(height)? as usize;
        let index = self.states.len().checked_sub(1 + back)?;
        self.states.get(index).cloned()
    }

    /// The states of the best-chain block at `height` and of its parent (equal at height 0): the kept ones near the
    /// tip, otherwise replayed from the newest checkpoint at or below `height` without changing this state. Used to
    /// check a side-branch block that forks at `height`. Fails above the tip or when no checkpoint is deep enough
    /// (then the genesis state is replayed from, which is always possible but slow).
    pub fn states_at(&self, height: u32) -> Result<(Arc<BlockState>, Arc<BlockState>), ChainError> {
        match self.states_at_plan(height)? {
            StatesAt::Kept(s, p) => Ok((s, p)),
            StatesAt::Replay(r) => r.run(&self.params).map_err(ChainError::Proof),
        }
    }

    fn replay_base(&self, height: u32) -> Option<(u32, Arc<BlockState>, Arc<BlockState>)> {
        // Replaying from genesis through the sync point would only recreate an
        // assumed placeholder. Prefer the installed weights on equal heights.
        self.checkpoints
            .iter()
            .chain(self.sync_anchor.iter())
            .filter(|(h, _, _)| *h <= height)
            .max_by_key(|(h, _, _)| *h)
            .cloned()
    }

    /// As `states_at`, without running the replay: the kept states, or the checkpoint and the blocks a replay runs on
    /// (`StateReplay::run`). A node takes the plan under its lock and replays without it: on a ledger node a replay
    /// reads coded updates, which may come from the network.
    pub fn states_at_plan(&self, height: u32) -> Result<StatesAt, ChainError> {
        if height > self.height() {
            return Err(ChainError::BadBody("height above the tip"));
        }
        if let (Some(s), Some(p)) = (self.state_at(height), self.state_at(height.saturating_sub(1))) {
            return Ok(StatesAt::Kept(s, p));
        }
        let found = self.replay_base(height);
        let Some((h0, p, pp)) = found else {
            // Only handles are retained for the unused starting pair.
            let st = self.tip_state();
            return Ok(StatesAt::Replay(StateReplay {
                disk: Some(Box::new((
                    self.checkpoint_dir.clone(),
                    self.chain_id,
                    self.blocks[..=height as usize].to_vec(),
                ))),
                ..StateReplay::from_states(0, st.clone(), st, self.blocks[0].header)
            }));
        };
        Ok(StatesAt::Replay(StateReplay {
            disk: None,
            height: h0,
            p,
            pp,
            header: self.blocks[h0 as usize].header,
            blocks: self.blocks[h0 as usize + 1..=height as usize].to_vec(),
        }))
    }

    /// The compact target of the next block of `lane`.
    pub fn next_bits(&self, lane: usize) -> Result<u32, HeaderError> {
        self.params.lane_bits(&self.tip_state(), lane).map_err(|e| HeaderError::Difficulty(e.into()))
    }

    /// Header rules for a child of the tip, cheapest first: version, parent, lane, bits, then the time window.
    /// `now` is the node's Unix time in seconds, a local input that only bounds how far ahead a block may be. The
    /// lane run, the proof of work and the shares are checked by `verify_block`.
    pub fn check_header(&self, header: &Header, now: u64) -> Result<(), HeaderError> {
        if header.version != 1 {
            return Err(HeaderError::Version);
        }
        if header.parent != self.tip_id() {
            return Err(HeaderError::UnknownParent);
        }
        if header.lane as usize >= self.tip_state().lanes() {
            return Err(HeaderError::BadLane);
        }
        if header.bits != self.next_bits(header.lane as usize)? {
            return Err(HeaderError::BadBits);
        }
        if header.time <= self.median_time() {
            return Err(HeaderError::StaleTime);
        }
        if header.time > now.saturating_add(self.params.max_future) {
            return Err(HeaderError::FutureTime);
        }
        Ok(())
    }

    /// The round whose share headers have the parent `q`: the state they are evaluated on (that of `q`) and the
    /// height of a child of `q`. `q` is the tip (the round the next block wins) or its parent (the round the next
    /// block lists); `None` for any other parent or when the needed state is not kept.
    pub fn share_round(&self, q: &[u8; 32]) -> Option<(Arc<BlockState>, u32)> {
        let height = self.height();
        if *q == self.tip_id() {
            Some((self.tip_state(), height + 1))
        } else if height >= 1 && *q == self.tip().header.parent {
            Some((self.state_at(height - 1)?, height))
        } else {
            None
        }
    }

    /// The records among `candidates` that are valid shares of the round the next block lists (headers whose parent
    /// is the tip's parent, evaluated on its state), in key order, without duplicate, at most the cap. Empty when
    /// the next block may list none (height 1, or right after a growth event). Costs one attempt per candidate when
    /// the proof of work is checked.
    pub fn valid_shares(&self, candidates: impl IntoIterator<Item = ShareRecord>) -> Vec<ShareRecord> {
        self.list_shares(candidates, self.verify_pow)
    }

    /// As `valid_shares` without the ticket of each record: for records already checked on their round's state when
    /// they arrived (a template's list, built under the node lock, the node rules local policy).
    pub fn listable_shares(&self, candidates: impl IntoIterator<Item = ShareRecord>) -> Vec<ShareRecord> {
        self.list_shares(candidates, false)
    }

    fn list_shares(&self, candidates: impl IntoIterator<Item = ShareRecord>, check: bool) -> Vec<ShareRecord> {
        let tip = self.tip_state();
        if self.height() == 0 || tip.event_applied {
            return Vec::new();
        }
        let q = self.tip().header.parent;
        let Some((st, h)) = self.share_round(&q) else { return Vec::new() };
        let ratio = self.params.share_ratio(st.stacked, h);
        let rflags = self.params.bind_flags(h);
        let mut keyed: Vec<([u8; 32], ShareRecord)> = Vec::new();
        for r in candidates {
            let l = r.lane as usize;
            let Ok(bits) = self.params.lane_bits(&st, l) else { continue };
            if r.rflags != rflags {
                continue;
            }
            let key = r.key(q, bits);
            if check {
                let t = share_target(&Target::from_bits(bits).expect("lane bits are valid"), ratio);
                if !t.admits(&self.params.ticket(&st, h, l, &key)) {
                    continue;
                }
            }
            keyed.push((key, r));
        }
        keyed.sort_unstable_by_key(|a| a.0);
        keyed.dedup_by(|a, b| a.0 == b.0);
        keyed.truncate(self.params.max_listed(tip.stacked, self.height() + 1));
        keyed.into_iter().map(|(_, r)| r).collect()
    }

    /// The coinbase training commitment of a child of the tip that lists `shares` (valid shares of the round the child
    /// lists, in key order): what its producer puts at the start of the coinbase witness, before the extranonce.
    pub fn next_commitment(&self, shares: &[ShareRecord]) -> Result<Vec<u8>, ChainError> {
        let height = self.height();
        let st_p = self.tip_state();
        let st_pp =
            if height >= 1 { self.state_at(height - 1).expect("the parent state is kept") } else { st_p.clone() };
        self.params
            .commitment_for(&st_p, &st_pp, self.tip().header.parent, height + 1, shares)
            .map_err(ChainError::Proof)
    }

    /// Ledger node, initial sync: installs the weights of `M(tip)` downloaded from a full node at the sync point
    /// (the node rules), checked against the parent's tag 1, which commits to them. From then on the node checks
    /// every block fully again. Fails unless the tip was connected below the sync point.
    pub fn install_sync_weights(&mut self, weights: nb_pow::neuralhash::State) -> Result<(), ChainError> {
        let tip = self.tip_state();
        if !tip.assumed {
            return Err(ChainError::BadBody("the tip is not waiting for sync weights"));
        }
        let height = self.height();
        let parent = self.state_at(height.saturating_sub(1)).ok_or(ChainError::BadBody("no parent state"))?;
        let shape = |m: &nb_pow::neuralhash::State| -> Vec<(usize, Option<usize>)> {
            m.profile().tensors().iter().map(|t| (t.len(), t.lane)).collect()
        };
        if shape(&weights) != shape(&tip.model) {
            return Err(ChainError::BadBody("the sync weights have another shape"));
        }
        if height == 0 || weights.weights_root() != parent.next_root {
            return Err(ChainError::BadBody("the sync weights do not match the parent's tag 1"));
        }
        let model = Arc::new(weights);
        let mut st = (*tip).clone();
        st.weights_id = model.weights_id();
        model.cool_weights();
        // M_next(tip): formed from the tip's coded update when it lists shares, else the same model (grown when an
        // event applies at the next height).
        st.next = if shape(&tip.next) != shape(&tip.model) {
            Arc::new(
                model
                    .grow(tip.next.profile().clone())
                    .map_err(|_| ChainError::BadBody("growth of the sync weights"))?,
            )
        } else {
            model.clone()
        };
        st.stepped = model.clone();
        st.model = model;
        st.next_pending = !self.tip().shares.is_empty();
        st.assumed = false;
        let st = Arc::new(st);
        self.sync_anchor = Some((height, st.clone(), parent));
        self.states.pop_back();
        self.states.push_back(st);
        Ok(())
    }

    /// Proof of work and share list of a child of the tip; returns the block's state and work without touching the
    /// chain state. This is the expensive part of validation: one attempt for the block and one per share.
    pub fn verify_block(&self, block: &Block) -> Result<(BlockState, Work), ChainError> {
        let height = self.height();
        let st_p = self.tip_state();
        let st_pp =
            if height >= 1 { self.state_at(height - 1).expect("the parent state is kept") } else { st_p.clone() };
        self.params
            .verify_block(self.verify_pow, true, block, &self.tip().header, height + 1, &st_p, &st_pp)
            .map_err(ChainError::Proof)
    }

    /// Connects a child of the tip: body checks, proof of work and shares, then the transactions, the coinbase and
    /// the conservation invariant. The caller has checked the header (see `check_header`). On error the state is
    /// unchanged.
    pub fn connect_block(&mut self, block: &Block) -> Result<(), ChainError> {
        self.check_body(block)?;
        let (st, work) = self.verify_block(block)?;
        self.apply_block(block, st, work)
    }

    /// As `connect_block` for a block whose proof and shares were already verified with the same tip.
    pub fn connect_verified(&mut self, block: &Block, st: BlockState, work: Work) -> Result<(), ChainError> {
        self.check_body(block)?;
        self.apply_block(block, st, work)
    }

    /// Checks that need no UTXO and no model, cheapest first: parent, roots, size, coinbase shape, the model
    /// commitment and the treasury output.
    fn check_body(&self, block: &Block) -> Result<(), ChainError> {
        let height = self.height() + 1;
        if block.header.parent != self.tip_id() {
            return Err(ChainError::ParentMismatch);
        }
        if block.txs.is_empty() {
            return Err(ChainError::BadBody("no transactions"));
        }
        if !block.body_ok() {
            return Err(ChainError::BodyRootMismatch);
        }
        if block.encode().len() > MAX_BLOCK_BYTES {
            return Err(ChainError::BodyTooLarge);
        }
        let coinbase = &block.txs[0];
        if !coinbase.is_coinbase() {
            return Err(ChainError::BadCoinbase("first transaction is not the coinbase"));
        }
        if block.txs[1..].iter().any(|tx| tx.is_coinbase()) {
            return Err(ChainError::BadCoinbase("a second coinbase-shaped transaction"));
        }
        // A ledger node holds no M32, so it checks the height and leaves `model_root(P)` to the full nodes.
        let prefix = if self.params.ledger.is_some() {
            (height as u64).to_le_bytes().to_vec()
        } else {
            ChainParams::coinbase_prefix(height, &self.tip_state().model_root)
        };
        if !coinbase.inputs[0].witness.starts_with(&prefix) {
            return Err(ChainError::BadCoinbase("the witness does not start with the height and model_root(P)"));
        }
        let t = treasury(height, subsidy(height));
        if t > 0 {
            let out = coinbase.outputs.get(1).ok_or(ChainError::BadCoinbase("no treasury output"))?;
            if out.amount != t
                || out.lock_type != self.params.treasury_lock_type
                || out.lock_data != self.params.treasury_lock
            {
                return Err(ChainError::BadCoinbase("the treasury output is wrong"));
            }
        }
        Ok(())
    }

    /// Transaction rules and state update. All checks run on the pre-block UTXO set before anything is changed, so
    /// an output created in this block cannot be spent in it. Every error except `Conservation` is returned before
    /// the state is changed.
    fn apply_block(&mut self, block: &Block, st: BlockState, work: Work) -> Result<(), ChainError> {
        self.apply_block_state(block, Arc::new(st), work)
    }

    /// As `apply_block`, with the block's state already shared (a kept or side state, not copied).
    fn apply_block_state(&mut self, block: &Block, st: Arc<BlockState>, work: Work) -> Result<(), ChainError> {
        let height = self.height() + 1;
        let coinbase = &block.txs[0];
        let reward = subsidy(height);

        // Ordinary transactions first: they produce the fees that the coinbase
        // may claim.
        let mut spend: Vec<(OutPoint, Utxo)> = Vec::new();
        let mut created: Vec<(OutPoint, Utxo)> = Vec::new();
        let mut fees: u128 = 0;
        let mut spent_here: Vec<OutPoint> = Vec::new();
        for (index, tx) in block.txs.iter().enumerate().skip(1) {
            if tx.version != 1 {
                return Err(ChainError::BadBody("transaction version is not 1"));
            }
            if tx.inputs.is_empty() || tx.inputs.len() > MAX_INPUTS {
                return Err(ChainError::BadBody("input count out of range"));
            }
            if tx.outputs.is_empty() || tx.outputs.len() > MAX_OUTPUTS {
                return Err(ChainError::BadBody("output count out of range"));
            }
            if tx.encode().len() > MAX_TX_BYTES {
                return Err(ChainError::TxTooLarge { index });
            }
            for out in &tx.outputs {
                if out.amount == 0 {
                    return Err(ChainError::BadBody("zero-amount output"));
                }
                if !crate::tx::known_lock_type(out.lock_type) {
                    return Err(ChainError::BadBody("unknown lock type"));
                }
            }
            let mut sum_in: u128 = 0;
            let mut sum_out: u128 = 0;
            for (i, input) in tx.inputs.iter().enumerate() {
                let op = OutPoint { txid: input.prev_txid, index: input.prev_index };
                if spent_here.contains(&op) {
                    return Err(ChainError::DoubleSpend(op));
                }
                let utxo = self.utxos.get(&op).cloned().ok_or(ChainError::UnknownInput(op))?;
                if utxo.coinbase && height < utxo.height + COINBASE_MATURITY {
                    return Err(ChainError::Immature(op));
                }
                tx.check_witness(&self.chain_id, i as u32, &utxo.as_txout())
                    .map_err(|why| ChainError::Witness { index: i, why })?;
                spent_here.push(op);
                sum_in += utxo.amount as u128;
                spend.push((op, utxo));
            }
            for out in &tx.outputs {
                sum_out += out.amount as u128;
            }
            if sum_out > sum_in {
                return Err(ChainError::BadBody("outputs above inputs"));
            }
            fees += sum_in - sum_out;
            let txid = tx.txid();
            for (index, out) in tx.outputs.iter().enumerate() {
                created.push((
                    OutPoint { txid, index: index as u32 },
                    Utxo {
                        amount: out.amount,
                        lock_type: out.lock_type,
                        lock_data: out.lock_data,
                        height,
                        coinbase: false,
                    },
                ));
            }
        }

        // The coinbase pays at most reward plus fees; the difference is
        // destroyed. Sums are u128: at most 255
        // inputs of u64 amounts per transaction cannot overflow.
        let mut coinbase_out: u128 = 0;
        for out in &coinbase.outputs {
            if out.amount == 0 {
                return Err(ChainError::BadCoinbase("zero-amount output"));
            }
            if !crate::tx::known_lock_type(out.lock_type) {
                return Err(ChainError::BadCoinbase("unknown lock type"));
            }
            coinbase_out += out.amount as u128;
        }
        if coinbase_out > reward as u128 + fees {
            return Err(ChainError::RewardTooHigh);
        }
        let cbid = coinbase.txid();
        for (index, out) in coinbase.outputs.iter().enumerate() {
            created.push((
                OutPoint { txid: cbid, index: index as u32 },
                Utxo { amount: out.amount, lock_type: out.lock_type, lock_data: out.lock_data, height, coinbase: true },
            ));
        }

        // A created outpoint that already exists (in the UTXO set after the
        // spent outputs leave it, or among the outputs of this block) is a
        // duplicate. It is detected before the
        // first mutation, so an error leaves the state unchanged.
        let spent_set: BTreeSet<OutPoint> = spend.iter().map(|(op, _)| *op).collect();
        let mut created_set: BTreeSet<OutPoint> = BTreeSet::new();
        for (op, _) in &created {
            if (self.utxos.contains_key(op) && !spent_set.contains(op)) || !created_set.insert(*op) {
                return Err(ChainError::DoubleSpend(*op));
            }
        }

        // Apply: remove the spent, add the created.
        for (op, _) in &spend {
            self.utxos.remove(op);
        }
        for (op, utxo) in &created {
            self.utxos.insert(*op, utxo.clone());
        }
        // Fees leave the UTXO set; the coinbase outputs, which may claim them,
        // enter it.
        self.unspent_total = self.unspent_total + coinbase_out - fees;
        self.coinbase_total += coinbase_out;
        self.fees_total += fees;
        if !self.conservation() {
            return Err(ChainError::Conservation);
        }
        self.undos.push(Undo {
            spent: spend,
            created: created.iter().map(|(op, _)| *op).collect(),
            coinbase_out,
            fees,
        });
        // Only the last MAX_DEEP_REORG blocks can be disconnected (the consensus rules, reorg cap).
        if self.undos.len() > MAX_DEEP_REORG as usize + 1 {
            self.undos.remove(0);
        }
        self.blocks.push(block.clone());
        let total = self.chain_work() + work;
        self.works.push(total);
        self.push_state(height, st);
        Ok(())
    }

    /// Appends the state of the new tip, keeps the tip and its parent, and records a checkpoint.
    fn push_state(&mut self, height: u32, st: Arc<BlockState>) {
        if self
            .sync_anchor
            .as_ref()
            .is_some_and(|(at, _, _)| height.saturating_sub(*at) > crate::params::MAX_DEEP_REORG + 1)
        {
            self.sync_anchor = None;
        }
        if height.is_multiple_of(self.params.checkpoint_every) {
            let parent = self.tip_state_before_push();
            self.checkpoints.push_back((height, st.clone(), parent));
            while self.checkpoints.len() > CHECKPOINTS_KEPT {
                if let Some((h, s, sp)) = self.checkpoints.pop_front() {
                    self.spill_checkpoint(h, s, sp, height);
                }
            }
        }
        self.states.push_back(st);
        let keep = if std::env::var("NB_KEEP_GRANDPARENT").as_deref() == Ok("1") { 3 } else { 2 };
        while self.states.len() > keep {
            self.states.pop_front();
        }
    }

    fn tip_state_before_push(&self) -> Arc<BlockState> {
        self.states.back().expect("the parent state is kept").clone()
    }

    /// Disconnects the blocks above `height` (at most `MAX_DEEP_REORG + 1`, the undo data kept) and rebuilds the kept states
    /// once, from the newest checkpoint at or below `height` when they are not kept (`invalidateblock` with no other
    /// branch to switch to). Returns the removed ids, tip first. Fails before changing anything when it is too deep.
    pub fn rewind_to(&mut self, height: u32) -> Result<Vec<RemovedBlock>, ChainError> {
        if height >= self.height() {
            return Ok(Vec::new());
        }
        if (self.height() - height) as usize > self.undos.len() {
            return Err(ChainError::ReorgTooDeep);
        }
        let removed: Vec<RemovedBlock> = (height + 1..=self.height()).rev().map(|h| self.id_at(h)).collect();
        while self.height() > height {
            self.disconnect_one()?;
        }
        self.ensure_states()?;
        Ok(removed)
    }

    /// Undoes the tip: the exact inverse of `connect_block` on the UTXO set and the sums. The kept states are
    /// rebuilt from a checkpoint when the parent's state is missing.
    pub fn disconnect_tip(&mut self) -> Result<(), ChainError> {
        self.disconnect_one()?;
        self.ensure_states()
    }

    fn disconnect_one(&mut self) -> Result<(), ChainError> {
        if self.height() == 0 {
            return Err(ChainError::BadBody("cannot disconnect the genesis"));
        }
        let undo = self.undos.pop().ok_or(ChainError::ReorgTooDeep)?;
        let height = self.height();
        self.blocks.pop().expect("height > 0");
        self.works.pop();
        self.states.pop_back();
        if self.sync_anchor.as_ref().is_some_and(|(at, _, _)| *at >= height) {
            self.sync_anchor = None;
        }
        while self.checkpoints.back().is_some_and(|(h, _, _)| *h >= height) {
            self.checkpoints.pop_back();
        }
        for op in &undo.created {
            if self.utxos.remove(op).is_none() {
                return Err(ChainError::Conservation);
            }
        }
        for (op, utxo) in undo.spent {
            if self.utxos.insert(op, utxo).is_some() {
                return Err(ChainError::Conservation);
            }
        }
        self.unspent_total = self.unspent_total - undo.coinbase_out + undo.fees;
        self.coinbase_total -= undo.coinbase_out;
        self.fees_total -= undo.fees;
        if !self.conservation() {
            return Err(ChainError::Conservation);
        }
        Ok(())
    }

    /// Makes sure the states of the tip and its parent are kept, replaying from the newest checkpoint at or below the
    /// tip (or the genesis state). The proofs were checked when the blocks were connected, so targets are not
    /// compared.
    fn ensure_states(&mut self) -> Result<(), ChainError> {
        let height = self.height();
        if self.states.len() >= 2.min(height as usize + 1) {
            return Ok(());
        }
        let found = self.replay_base(height);
        let (h0, mut p, mut pp) = match found.or_else(|| self.checkpoint_from_disk(height)) {
            Some((h, s, sp)) => (h, s, sp),
            None => {
                let g = Arc::new(self.params.genesis_state(&self.blocks[0].header));
                (0, g.clone(), g)
            }
        };
        let mut states = VecDeque::from([pp.clone(), p.clone()]);
        for h in h0 + 1..=height {
            let (next, _) = self
                .params
                .verify_block(false, false, &self.blocks[h as usize], &self.blocks[h as usize - 1].header, h, &p, &pp)
                .map_err(ChainError::Proof)?;
            pp = p;
            p = Arc::new(next);
            states.push_back(p.clone());
        }
        while states.len() > 2.min(height as usize + 1) {
            states.pop_front();
        }
        self.states = states;
        Ok(())
    }

    /// Replaces the blocks above `ancestor_height` by `branch`. The first branch block must name the ancestor as its
    /// parent; at most `MAX_DEEP_REORG` blocks may be removed (the caller decides by `params::reorg_allowed`). The branch blocks get the full `connect_block` checks,
    /// except the header rules. The caller decides by cumulative work whether to reorganise. When a branch block is
    /// invalid the former best chain is reconnected and the error returned. On success returns the removed blocks'
    /// ids, tip first.
    pub fn reorg(&mut self, ancestor_height: u32, branch: &[Block]) -> Result<Vec<RemovedBlock>, ChainError> {
        self.reorg_at(ancestor_height, branch).map_err(|(_, e)| e)
    }

    /// As `reorg`; the error also names the branch block that did not connect (`usize::MAX` when the fault is not a
    /// branch block's). When the old chain cannot be connected again (a ledger node that cannot fetch what a check
    /// needs), the state stays consistent on the part of it that connected: the caller compares the height.
    pub fn reorg_at(
        &mut self,
        ancestor_height: u32,
        branch: &[Block],
    ) -> Result<Vec<RemovedBlock>, (usize, ChainError)> {
        self.reorg_verified_at(ancestor_height, branch, &vec![None; branch.len()])
    }

    /// As `reorg_at`, with `verified[i]`, when it is known, the state and the work of `branch[i]` from its check on
    /// the same parent (a node's side state): that block connects with the body and transaction checks only, as
    /// `connect_verified`, so the reorganisation runs no attempt for it and, on a ledger node, fetches nothing. When
    /// the branch fails, the old chain connects again on the states still kept for it (the old tip and its parent)
    /// and with `connect_block` below them. A replay from a checkpoint runs only when a block must be checked again.
    pub fn reorg_verified_at(
        &mut self,
        ancestor_height: u32,
        branch: &[Block],
        verified: &[Option<(Arc<BlockState>, Work)>],
    ) -> Result<Vec<RemovedBlock>, (usize, ChainError)> {
        self.reorg_prepared(ancestor_height, branch, verified, None)
    }

    /// As reorg_verified_at, with an optional already verified common ancestor pair from the same chain.
    pub fn reorg_prepared(
        &mut self,
        ancestor_height: u32,
        branch: &[Block],
        verified: &[Option<(Arc<BlockState>, Work)>],
        seed: Option<([u8; 32], Arc<BlockState>, Arc<BlockState>)>,
    ) -> Result<Vec<RemovedBlock>, (usize, ChainError)> {
        let none = |e: ChainError| (usize::MAX, e);
        if ancestor_height >= self.height() {
            return Err(none(ChainError::BadBody("ancestor is not below the tip")));
        }
        // The node decides by work (`params::reorg_allowed`); the undo data reaches `MAX_DEEP_REORG` blocks.
        if self.height() - ancestor_height > MAX_DEEP_REORG {
            return Err(none(ChainError::ReorgTooDeep));
        }
        if branch.is_empty() {
            return Err(none(ChainError::BadBody("empty branch")));
        }
        if branch[0].header.parent != self.id_at(ancestor_height) {
            return Err(none(ChainError::ParentMismatch));
        }
        if seed.as_ref().is_some_and(|(id, _, _)| *id != self.id_at(ancestor_height)) {
            return Err(none(ChainError::ParentMismatch));
        }
        let old: Vec<Block> = self.blocks[ancestor_height as usize + 1..].to_vec();
        // The old blocks' kept states and works, to restore them without a check when the branch fails.
        let old_kept: Vec<Option<(Arc<BlockState>, Work)>> = (ancestor_height + 1..=self.height())
            .map(|h| self.state_at(h).map(|st| (st, self.works[h as usize] - self.works[h as usize - 1])))
            .collect();
        let removed: Vec<RemovedBlock> = (ancestor_height + 1..=self.height()).rev().map(|h| self.id_at(h)).collect();
        while self.height() > ancestor_height {
            self.disconnect_one().map_err(none)?;
        }
        if let Some((_, p, pp)) = seed {
            self.states.clear();
            if ancestor_height > 0 {
                self.states.push_back(pp);
            }
            self.states.push_back(p);
        }
        for (i, block) in branch.iter().enumerate() {
            if let Err(e) = self.connect_known(block, verified.get(i).cloned().flatten()) {
                while self.height() > ancestor_height {
                    self.disconnect_one().map_err(none)?;
                }
                for (b, kept) in old.iter().zip(old_kept) {
                    if self.connect_known(b, kept).is_err() {
                        break;
                    }
                }
                self.ensure_states().map_err(none)?;
                return Err((i, e));
            }
        }
        Ok(removed)
    }

    /// Connects a child of the tip: with its known state and work as `connect_verified` (the tip's state is replayed
    /// from a checkpoint only when none is kept), else with `connect_block` once the states of the tip and its parent
    /// are kept.
    pub fn connect_known(&mut self, block: &Block, known: Option<(Arc<BlockState>, Work)>) -> Result<(), ChainError> {
        match known {
            Some((st, work)) => {
                if self.states.is_empty() {
                    self.ensure_states()?;
                }
                self.check_body(block)?;
                self.apply_block_state(block, st, work)
            }
            _ => {
                self.ensure_states()?;
                self.connect_block(block)
            }
        }
    }
}
