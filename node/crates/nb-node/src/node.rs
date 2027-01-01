// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! The node object: the chain state, the block store, the mempool, the work
//! service jobs, the peer set and the ban list behind one mutex.
//!
//! The consensus rules are in `nb-chain`. This module adds what a rule cannot know: the index of known
//! blocks across side branches, the cheap header checks of blocks that do not
//! extend the tip, the proof budget of a peer, and the choice of the best
//! chain by cumulative work.
//!
//! Lock discipline: `NodeInner` is behind one mutex. It is never held while
//! waiting on the proof budget, writing to a socket, or verifying a block;
//! `accept_block_from` takes it twice and re-checks `blocks` in between.

use std::collections::BTreeMap;
use std::net::{IpAddr, SocketAddr};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use nb_block::Header;
use nb_chain::model::BlockState;
use nb_chain::params::{MAX_DEEP_REORG, reorg_allowed};
use nb_chain::state::{ChainState, HeaderError, StatesAt};
use nb_chain::{Block, Work as ChainWork};
use nb_store::BlockStore;
use nb_work::{Mempool, Work};

use crate::addrbook::AddrBook;
use crate::budget::{BanList, TokenBucket};
use crate::miners::{Have, MinerSet, MinerWriter};
use crate::p2p::{PeerInfo, PeerSet};
use crate::params::NetworkParams;

mod catchup;
pub use catchup::MAX_TIP_AGE;
mod chaintools;
mod checkpoints;
pub use chaintools::{ChainTip, Invalidated};
pub(crate) mod lookup;
use lookup::{branch_to, fork_height, locator_start, prune_side_models, states_plan};

/// Maximum entries of an `inv`, `getdata` or `notfound` message.
pub const MAX_INV: usize = 5_000;
/// Maximum headers of a `headers` message.
pub const HEADERS_BATCH: usize = 2_000;
/// Blocks announced per `getblocks` answer. Local policy.
pub const BLOCKS_BATCH: usize = 500;
/// Upper bound on the kept states of side-branch blocks. A state is the whole model (about 1.2 GB at S6), so only a
/// few are kept; a side block whose parent state is gone is checked again from a checkpoint when needed.
const MAX_SIDE_MODELS: usize = 4;

/// Seconds without a job push after which the miners get a fresh job on the same tip (local policy): new `time_start`,
/// so new nonces.
pub const JOB_REFRESH_SECS: u64 = 30;

#[derive(Debug)]
pub enum NodeError {
    Io(String),
    Store(String),
    Decode(String),
    Header(String),
    /// The block passed the cheap checks and its proof of work or one of its
    /// shares is invalid. The sending peer is banned.
    BadProof(String),
    Connect(String),
    Reorg(String),
    Orphan,
    Known,
}

impl std::fmt::Display for NodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NodeError::Io(e) => write!(f, "io: {e}"),
            NodeError::Store(e) => write!(f, "store: {e}"),
            NodeError::Decode(e) => write!(f, "decode: {e}"),
            NodeError::Header(e) => write!(f, "header: {e}"),
            NodeError::BadProof(e) => write!(f, "proof: {e}"),
            NodeError::Connect(e) => write!(f, "connect: {e}"),
            NodeError::Reorg(e) => write!(f, "reorg: {e}"),
            NodeError::Orphan => write!(f, "orphan block"),
            NodeError::Known => write!(f, "already known"),
        }
    }
}

impl std::error::Error for NodeError {}

impl From<std::io::Error> for NodeError {
    fn from(e: std::io::Error) -> Self {
        NodeError::Io(e.to_string())
    }
}

impl From<nb_store::StoreError> for NodeError {
    fn from(e: nb_store::StoreError) -> Self {
        NodeError::Store(e.to_string())
    }
}

#[derive(Clone)]
pub struct NodeConfig {
    pub network: NetworkParams,
    pub data_dir: PathBuf,
    /// Verifies the proof of work and the shares of every block. Must be true
    /// outside tests. When false, the ticket checks are skipped but the share
    /// lists still train the model and every other check runs.
    pub verify_pow: bool,
    /// A ledger node (the node rules): weights-only states, each block's winning attempt checked with fetched
    /// bound-sum chunks, the model kept through the coded update; it cannot mine.
    pub ledger: bool,
}

impl NodeConfig {
    pub fn new(network: NetworkParams, data_dir: impl AsRef<Path>) -> NodeConfig {
        NodeConfig { network, data_dir: data_dir.as_ref().to_path_buf(), verify_pow: true, ledger: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvKind {
    Block = 1,
    Tx = 2,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockOutcome {
    Connected { height: u32 },
    Side { height: u32 },
    Reorged { height: u32, disconnected: u32, connected: u32 },
    AlreadyKnown,
}

pub struct NodeInner {
    pub state: ChainState,
    pub mempool: Mempool,
    pub(crate) payment_journal: crate::recovery::PaymentJournal,
    pub(crate) forks: crate::forklog::Log,
    pub work: Work,
    pub store: BlockStore,
    /// Every known block, on the best chain or on a side branch.
    pub blocks: BTreeMap<[u8; 32], Block>,
    pub heights: BTreeMap<[u8; 32], u32>,
    /// Cumulative work of every known block: the sum of the work of the blocks
    /// from the genesis to it, both included.
    /// Each block's work counts its listed shares, so it is known once the block is
    /// checked: the best chain's from the chain state; a side block's from its check, or, after a restart, a lower
    /// bound from its header alone. Chain selection compares this value, never the height.
    pub block_work: BTreeMap<[u8; 32], ChainWork>,
    /// States of side-branch blocks whose proof and shares were checked, at most `MAX_SIDE_MODELS`. The states of
    /// the best chain are in `state`.
    pub side_models: BTreeMap<[u8; 32], Arc<BlockState>>,
    /// Block id to height for the blocks of the current best chain.
    pub best_index: BTreeMap<[u8; 32], u32>,
    /// Lock that the jobs pay (`--miner-lock`); without it the node gives no work to miners.
    pub miner_lock: Option<[u8; 32]>,
    pub last_block_at: u64,
    /// Monitoring notes of the newest checked blocks (`getblock`): first-seen time, minimum share list, unseen shares.
    pub block_notes: BTreeMap<[u8; 32], BlockNote>,
    pub note_order: std::collections::VecDeque<[u8; 32]>,
}

/// What a node noted about a block it checked, for monitoring (the node rules, minimum share list; not consensus).
#[derive(Clone, Copy, Debug)]
pub struct BlockNote {
    /// When the node first had the block (Unix seconds).
    pub received: u64,
    /// The block's minimum share list and why.
    pub min: nb_chain::MinShares,
    /// Listed shares the node had not seen in relay before the block.
    pub unseen: usize,
}

/// Blocks whose monitoring notes are kept.
pub const NOTES_KEPT: usize = 20_000;

/// What `save_rounds` wrote last: (first round, records, rounds).
pub(crate) type RoundsMark = (Option<[u8; 32]>, usize, usize);

/// The tip whose training commitment the commit worker computes, with the token that cancels it.
pub(crate) type Committing = Option<([u8; 32], Arc<std::sync::atomic::AtomicBool>)>;

#[derive(Clone)]
pub struct Node {
    pub(crate) inner: Arc<Mutex<NodeInner>>,
    /// Who holds `inner` now and since when (`lock_inner`): the lock watch.
    pub(crate) holder: Arc<Mutex<Option<(&'static std::panic::Location<'static>, std::time::Instant)>>>,
    pub(crate) peers: Arc<PeerSet>,
    pub(crate) miners: Arc<MinerSet>,
    /// Unix time of the last job push; held while a push runs, so pushes reach the miners in the order they were made.
    pub(crate) job_push: Arc<Mutex<u64>>,
    work_submit: Arc<Mutex<()>>,
    pub(crate) network: NetworkParams,
    pub(crate) verify_pow: bool,
    /// `--pow-budget`: attempts per window for one peer session; `None` follows the model's shape
    /// (`PEER_ATTEMPT_BUDGET`, the consensus rules, `Node::peer_budget`).
    pub(crate) pow_budget: Option<NonZeroU32>,
    pub(crate) bans: Arc<BanList>,
    pub(crate) book: Arc<AddrBook>,
    pub(crate) nonce: u64,
    pub(crate) start: crate::startup::Start,
    pub(crate) unasked: Arc<Mutex<crate::resend::Unasked>>,
    pub(crate) verifying: Arc<crate::verifying::Verifying>,
    /// Evidence and bound-sum requests (the node rules).
    pub(crate) evidence: Arc<Mutex<crate::evidence::EvidenceBook>>,
    /// Coded-update streams held or being fetched (the node rules).
    pub(crate) deltas: Arc<Mutex<crate::ledger::DeltaBook>>,
    /// What a ledger node fetches through; `None` on a full node.
    pub(crate) ledger: Option<Arc<crate::ledger::LedgerNet>>,
    /// A full node's offered sync point, kept while ledger nodes download it (the node rules).
    pub(crate) wsnap: Arc<Mutex<Option<Arc<crate::sync::SnapCache>>>>,
    /// Replaced offers still being downloaded (`crate::sync::Retired`).
    pub(crate) wsnap_retired: Arc<crate::sync::Retired>,
    /// The work service's frames of the current tip: whole model, coded update and packed bound sum (`FramesCache`).
    pub(crate) frames_cache: Arc<crate::miners::FramesCache>,
    /// A full node's bound sums of its recent blocks, for ledger nodes behind its tip (`crate::bindstore`).
    pub(crate) binds: Arc<crate::bindstore::BindStore>,
    /// Compact fraud proofs kept and being fetched (the node rules).
    pub(crate) fraud: Arc<Mutex<crate::fraud::FraudBook>>,
    /// Where the node keeps its files (the proven-invalid list and the resync marker among them).
    pub(crate) data_dir: PathBuf,
    /// The daemon exits for a resync when its chain is shown invalid below the reorg limit (off in tests).
    pub(crate) auto_resync: Arc<std::sync::atomic::AtomicBool>,
    /// A ledger node's sync point once its weights are installed: the blocks up to it were connected without their
    /// winning-attempt checks, so the node neither announces nor serves them (`syncpoint.dat`; 0 if none).
    pub(crate) synced_at: Arc<std::sync::atomic::AtomicU32>,
    /// A template commitment is being computed off the node lock (`compute_wanted_commitment`).
    /// The tip whose training commitment the commit worker computes, and its cancel token.
    pub(crate) committing: Arc<Mutex<Committing>>,
    /// Stored blocks above the state file that a node with remote replays checks once its verifiers attached
    /// (`connect_deferred`), in chain order.
    pub(crate) deferred: Arc<Mutex<Vec<Block>>>,
    /// While peers report a chain ahead: the height when the node last moved and when (`catchup::behind`).
    pub(crate) ahead_progress: Arc<Mutex<Option<(u32, u64)>>>,
    /// What `save_rounds` wrote last: (first round, records, rounds).
    pub(crate) rounds_saved: Arc<Mutex<Option<RoundsMark>>>,
    /// The replay cache and its statistics (the node rules, `crate::replay`).
    pub(crate) replay: Arc<Mutex<crate::replay::ReplayBook>>,
    /// Parents of the blocks this node's miners submitted that are being checked: no new job is pushed on such a parent
    /// meanwhile (a new job there, e.g. one listing the round once its commitment is in, let the miner find a heavier
    /// sibling of its own block, which then replaced it).
    pub(crate) submitting: Arc<Mutex<std::collections::BTreeSet<[u8; 32]>>>,
    /// A job push was skipped while a submitted block was checked: owed once that check ends without moving the tip.
    pub(crate) push_owed: Arc<std::sync::atomic::AtomicBool>,
    /// No mining work during the initial sync (`catchup`): on in the daemon for mainnet and testnet.
    pub(crate) catchup_gate: Arc<std::sync::atomic::AtomicBool>,
    /// The node left its initial sync (latched, `catchup`).
    pub(crate) caught_up: Arc<std::sync::atomic::AtomicBool>,
    /// Work is held back now (`catchup`): its changes are logged once.
    pub(crate) held_back: Arc<std::sync::atomic::AtomicBool>,
    /// The maximum tip age of the initial sync, seconds (`catchup`; `--max-tip-age`).
    pub(crate) max_tip_age: Arc<std::sync::atomic::AtomicU64>,
    /// One replay of states from a checkpoint at a time, and the last one's result (the parent id and its states): a
    /// replay at S6 holds two full states and allocates a gradient sum, a model copy and a bound sum per block (several
    /// GB), so replays running side by side (one per session or submission) could exhaust the host memory.
    pub(crate) replayed: Arc<Mutex<Option<ReplayedStates>>>,
}

/// The states a replay from a checkpoint gave: the block id, its state and its parent's.
pub(crate) type ReplayedStates = ([u8; 32], Arc<BlockState>, Arc<BlockState>);

/// Work-service tracing (`NB_TRACE_WORK`): job pushes, stops and submissions, on stderr.
pub(crate) fn trace_work(what: &str) {
    if std::env::var_os("NB_TRACE_WORK").is_some() {
        eprintln!("work trace: {what}");
    }
}

/// With `NB_TRACE_WORK`: the process's resident memory (Linux `/proc/self/statm`) at a step, to find where a block or a
/// reorganisation allocates (a test run: a reorganisation at height 13 took the full node from 5.6 to 18 GB).
pub(crate) fn trace_rss(step: &str) {
    if std::env::var_os("NB_TRACE_WORK").is_none() {
        return;
    }
    let rss = std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1).and_then(|p| p.parse::<u64>().ok()))
        .map_or("?".to_string(), |pages| format!("{} MB", pages * 4096 / (1 << 20)));
    eprintln!("work trace: rss {rss} at {step} [{:?}]", std::thread::current().id());
}

fn short(id: &[u8; 32]) -> String {
    format!("{:02x}{:02x}{:02x}{:02x}..", id[0], id[1], id[2], id[3])
}

/// Unix time in seconds. Used for the future-time rule (local policy: the result depends on the node's clock).
pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).expect("clock").as_secs()
}

/// Per-process value of the `version` message, to detect a connection to self.
/// Not secret, not random.
fn local_nonce() -> u64 {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).expect("clock").as_nanos() as u64;
    nanos ^ ((std::process::id() as u64) << 32)
}

/// A hold longer than this on the node lock is logged with where it was taken.
const SLOW_HOLD: std::time::Duration = std::time::Duration::from_secs(2);

/// The node lock, held: records where it was taken and logs a slow hold when released.
pub(crate) struct InnerGuard<'a> {
    guard: std::sync::MutexGuard<'a, NodeInner>,
    holder: &'a Mutex<Option<(&'static std::panic::Location<'static>, std::time::Instant)>>,
    at: &'static std::panic::Location<'static>,
    since: std::time::Instant,
}

impl std::ops::Deref for InnerGuard<'_> {
    type Target = NodeInner;
    fn deref(&self) -> &NodeInner {
        &self.guard
    }
}

impl std::ops::DerefMut for InnerGuard<'_> {
    fn deref_mut(&mut self) -> &mut NodeInner {
        &mut self.guard
    }
}

impl Drop for InnerGuard<'_> {
    fn drop(&mut self) {
        *self.holder.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let held = self.since.elapsed();
        if held >= SLOW_HOLD {
            eprintln!("nb-node: the node lock was held {held:?} at {}", self.at);
        }
    }
}

impl Node {
    /// Takes the node lock, recording the caller as its holder.
    #[track_caller]
    pub(crate) fn lock_inner(&self) -> InnerGuard<'_> {
        let at = std::panic::Location::caller();
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let since = std::time::Instant::now();
        *self.holder.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, since));
        InnerGuard { guard, holder: &self.holder, at, since }
    }

    /// Where the node lock is held now and for how long (`None` when it is free): for diagnostics and tests.
    pub fn lock_holder(&self) -> Option<(String, std::time::Duration)> {
        self.holder.lock().unwrap_or_else(|e| e.into_inner()).map(|(at, since)| (at.to_string(), since.elapsed()))
    }

    /// Opens the store, writing the genesis block into an empty one, and builds the state of the best chain: from
    /// the state file and the blocks after it, or by a replay from the genesis block (`startup.rs`). Heights and
    /// cumulative work of all stored blocks are recomputed from the headers. Fails when the store belongs to
    /// another genesis, a stored block does not connect, or a stored block has no parent in the store
    /// (`NodeError::Store`).
    pub fn open(mut config: NodeConfig) -> Result<Node, NodeError> {
        if config.ledger {
            // The weights live in a process-private disk scratch file, never in RAM. Create the directory if it does
            // not yet exist (the daemon defaults it under the data folder when NB_LEDGER_CACHE_DIR is unset).
            if let Some(dir) = std::env::var_os("NB_LEDGER_CACHE_DIR") {
                std::fs::create_dir_all(&dir).map_err(|e| {
                    NodeError::Io(format!("ledger cache dir {}: {e}", std::path::Path::new(&dir).display()))
                })?;
            }
            nb_pow::neuralhash::State::check_ledger_cache()
                .map_err(|e| NodeError::Io(format!("ledger cache unavailable ({e}). Refusing RAM fallback.")))?;
        }
        // Two allocator arenas and a fixed mmap threshold, before the node's threads allocate (crate::mem).
        crate::mem::limit_arenas();
        // A resync left by a chain shown invalid below the reorg limit: start the chain again from genesis.
        crate::fraud::resync_if_marked(&config.data_dir);
        let peers = Arc::new(PeerSet::new(config.network.max_peers));
        let evidence: Arc<Mutex<crate::evidence::EvidenceBook>> = Arc::default();
        evidence.lock().expect("evidence lock").invalid = crate::fraud::read_invalid(&config.data_dir);
        evidence.lock().expect("evidence lock").manual = chaintools::read_manual(&config.data_dir);
        let deltas: Arc<Mutex<crate::ledger::DeltaBook>> = Arc::default();
        let bans = Arc::new(BanList::default());
        let ledger = config.ledger.then(|| {
            Arc::new(crate::ledger::LedgerNet::new(
                peers.clone(),
                evidence.clone(),
                deltas.clone(),
                bans.clone(),
                config.network.magic,
                &config.data_dir,
            ))
        });
        if let Some(net) = &ledger {
            config.network.chain.ledger = Some(Arc::new(crate::ledger::Source(net.clone())));
        }
        // A ledger node replays the blocks it connected below a pending or installed sync point without their checks.
        if let Some(net) = &ledger {
            net.replay_floor.store(crate::sync::replay_floor(&config.data_dir), std::sync::atomic::Ordering::Relaxed);
        }
        let mut store = BlockStore::open_unresolved(&config.data_dir)?;
        let mut deferred: Vec<Block> = Vec::new();
        let genesis = config.network.genesis.clone();
        let (params, dir) = (&config.network.chain, &config.data_dir);
        let (state, start) = if store.needs_chain() {
            // The index is rebuilt on a chain that this node checks, not on the work of the headers alone.
            crate::startup::choose_chain(params, &mut store, &genesis, dir, config.verify_pow)?
        } else {
            if store.chain_blocks()?.is_empty() {
                store.connect(&genesis)?;
            }
            let chain = store.chain_blocks()?;
            if chain.first().map(|b| b.id()) != Some(genesis.id()) {
                return Err(NodeError::Store("the store belongs to a different genesis".into()));
            }
            // Replays on remote verifiers: the stored blocks above the state file wait for them (`connect_deferred`).
            let remote = !config.ledger && params.evaluator.as_ref().is_some_and(|e| e.is_remote());
            if remote {
                let (state, start) = crate::startup::open_state_deferred(params, &chain, dir, config.verify_pow)?;
                let h = state.height() as usize;
                if h + 1 < chain.len() {
                    deferred = chain[h + 1..].to_vec();
                    store.set_chain(&state.tip_id())?;
                }
                (state, start)
            } else {
                crate::startup::open_state(params, &chain, dir, config.verify_pow)?
            }
        };
        if let Some(net) = &ledger {
            net.replay_floor.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if state.at_checkpoint() {
            crate::startup::write_state(&config.data_dir, &state);
        }
        let missing_parent = || NodeError::Store("a stored block has no parent in the store".into());
        let mut blocks = BTreeMap::new();
        let mut heights = BTreeMap::new();
        // the store reads blocks from its log on demand (owned blocks)
        for block in store.all_blocks() {
            blocks.insert(block.id(), block);
        }
        // The deferred blocks and every stored block above them come back through `connect_deferred` and the peers.
        if !deferred.is_empty() {
            let mut gone: std::collections::BTreeSet<[u8; 32]> = deferred.iter().map(|b| b.id()).collect();
            loop {
                let more: Vec<[u8; 32]> = blocks
                    .iter()
                    .filter(|(id, b)| !gone.contains(*id) && gone.contains(&b.header.parent))
                    .map(|(id, _)| *id)
                    .collect();
                if more.is_empty() {
                    break;
                }
                gone.extend(more);
            }
            blocks.retain(|id, _| !gone.contains(id));
        }
        let ids: Vec<[u8; 32]> = blocks.keys().copied().collect();
        for id in ids {
            if heights.contains_key(&id) {
                continue;
            }
            let mut path = Vec::new();
            let mut cur = id;
            let base;
            loop {
                if let Some(h) = heights.get(&cur) {
                    base = *h;
                    break;
                }
                let block = blocks.get(&cur).ok_or_else(missing_parent)?;
                path.push(cur);
                if block.header.parent == [0u8; 32] {
                    base = 0;
                    break;
                }
                cur = block.header.parent;
            }
            let deepest = *path.last().expect("at least one block");
            let mut h: u32 = if blocks[&deepest].header.parent == [0u8; 32] { 0 } else { base + 1 };
            for p in path.iter().rev() {
                heights.insert(*p, h);
                h = h.saturating_add(1);
            }
        }
        // The best chain's work comes from the chain state (it counts listed shares); side blocks get their parent's
        // work plus their header's, a lower bound, until they are checked again.
        let mut block_work: BTreeMap<[u8; 32], ChainWork> = BTreeMap::new();
        for height in 0..=state.height() {
            block_work.insert(state.id_at(height), state.work_at(height));
        }
        let ids: Vec<[u8; 32]> = blocks.keys().copied().collect();
        for id in ids {
            if block_work.contains_key(&id) {
                continue;
            }
            let mut path = Vec::new();
            let mut cur = id;
            let base;
            loop {
                if let Some(w) = block_work.get(&cur) {
                    base = *w;
                    break;
                }
                let block = blocks.get(&cur).ok_or_else(missing_parent)?;
                path.push(cur);
                if block.header.parent == [0u8; 32] {
                    base = ChainWork::ZERO;
                    break;
                }
                cur = block.header.parent;
            }
            let mut w = base;
            for p in path.iter().rev() {
                let block = &blocks[p];
                let one = ChainWork::of_bits(block.header.bits)
                    .map_err(|e| NodeError::Header(format!("stored block bits: {e}")))?;
                w = w + one;
                block_work.insert(*p, w);
            }
        }
        let mut best_index = BTreeMap::new();
        for height in 0..=state.height() {
            best_index.insert(state.id_at(height), height);
        }
        let now = now();
        let mut inner = NodeInner {
            payment_journal: Default::default(),
            forks: Default::default(),
            state,
            mempool: Mempool::new(),
            work: {
                let mut w = Work::for_run();
                // Every share list's commitment is computed off the node lock (`compute_wanted_commitment`): inline, a
                // list of up to 32 shares held the lock for their replays and a model step on every tip (seconds on a
                // CPU, about a second at S6 on a GPU, indefinitely for remote replays). A job lists no share until it
                // is ready, a second or two after the tip; then a job listing them is pushed.
                w.inline_commit = Some(0);
                w
            },
            store,
            blocks,
            heights,
            block_work,
            side_models: BTreeMap::new(),
            block_notes: BTreeMap::new(),
            note_order: std::collections::VecDeque::new(),
            best_index,
            miner_lock: None,
            last_block_at: now,
        };
        let book = Arc::new(AddrBook::open(Some(config.data_dir.join("peers.txt"))));
        let miners = Arc::new(MinerSet::new());
        let removed = crate::forklog::init(&mut inner, &config.data_dir, &chaintools::read_manual(&config.data_dir));
        let recovered = crate::recovery::recover(&mut inner, &removed, None);
        let node = Node {
            inner: Arc::new(Mutex::new(inner)),
            holder: Arc::default(),
            peers,
            miners,
            job_push: Arc::new(Mutex::new(now)),
            work_submit: Arc::default(),
            network: config.network,
            verify_pow: config.verify_pow,
            pow_budget: None,
            bans,
            book,
            nonce: local_nonce(),
            start,
            unasked: Arc::default(),
            verifying: Arc::default(),
            evidence,
            deltas,
            ledger,
            wsnap: Arc::default(),
            wsnap_retired: Arc::default(),
            frames_cache: Arc::default(),
            binds: Arc::new(crate::bindstore::BindStore::open(&config.data_dir.join("bind"))),
            fraud: Arc::default(),
            data_dir: config.data_dir.clone(),
            auto_resync: Arc::default(),
            synced_at: Arc::new(crate::sync::read_syncpoint(&config.data_dir).into()),
            committing: Arc::default(),
            rounds_saved: Arc::default(),
            ahead_progress: Arc::default(),
            deferred: Arc::new(Mutex::new(deferred)),
            replay: Arc::default(),
            submitting: Arc::default(),
            push_owed: Arc::default(),
            catchup_gate: Arc::default(),
            caught_up: Arc::default(),
            held_back: Arc::default(),
            max_tip_age: Arc::new(catchup::MAX_TIP_AGE.into()),
            replayed: Arc::default(),
        };
        node.relay_recovered(recovered);
        Ok(node)
    }

    /// Sets the ticket evaluations per 600 s window (`BUDGET_WINDOW`) that one peer session may cost the node.
    pub fn with_pow_budget(mut self, per_window: NonZeroU32) -> Node {
        self.pow_budget = Some(per_window);
        self
    }

    /// Attempts per `BUDGET_WINDOW` one peer session may cost: `--pow-budget`, else `PEER_ATTEMPT_BUDGET =
    /// 2 · (1 + SHARE_RATIO)` of the tip's shape (17,602 at S6, 5,602 at S24; the consensus rules), at least
    /// `MIN_PEER_BUDGET` (it binds only on regtest, whose `SHARE_RATIO` of 4 would allow 10 attempts per window).
    pub fn peer_budget(&self) -> NonZeroU32 {
        self.pow_budget.unwrap_or_else(|| {
            let n = self.network.chain.peer_attempt_budget(self.tip_state().stacked, self.height());
            let n = n.max(crate::budget::MIN_PEER_BUDGET).min(u32::MAX as u64) as u32;
            NonZeroU32::new(n).unwrap_or(NonZeroU32::MIN)
        })
    }

    /// True while this address is banned for sending an invalid proof of work
    /// or share.
    pub fn is_banned(&self, ip: IpAddr) -> bool {
        self.bans.is_banned(ip)
    }

    pub fn network(&self) -> &NetworkParams {
        &self.network
    }

    pub fn chain_id(&self) -> [u8; 32] {
        self.network.genesis.id()
    }

    /// The best chain's work.
    pub fn chain_work(&self) -> nb_chain::Work {
        self.lock_inner().state.chain_work()
    }

    pub fn height(&self) -> u32 {
        self.lock_inner().state.height()
    }

    /// Seconds before the node gives its first job, on a chain whose genesis time is ahead (`nb_work::job_wait`).
    pub fn job_wait(&self, now: u64) -> Option<u64> {
        nb_work::job_wait(&self.lock_inner().state, now)
    }

    pub fn tip_id(&self) -> [u8; 32] {
        self.lock_inner().state.tip_id()
    }

    /// Brings the replay device's next self-test forward ("switch to GPU now", the `gpuretest` RPC): a device out of
    /// service re-tests at once instead of waiting out `RETEST_EVERY`. Returns whether a device evaluator was present.
    pub fn request_gpu_retest(&self) -> bool {
        match self.network.chain.evaluator.as_ref() {
            Some(ev) => {
                ev.request_retest();
                true
            }
            None => false,
        }
    }

    pub fn header_at(&self, height: u32) -> Option<Header> {
        let inner = self.lock_inner();
        if height > inner.state.height() {
            return None;
        }
        let id = inner.state.id_at(height);
        inner.blocks.get(&id).map(|b| b.header)
    }

    pub fn block(&self, id: &[u8; 32]) -> Option<Block> {
        self.lock_inner().blocks.get(id).cloned()
    }

    pub fn block_at(&self, height: u32) -> Option<Block> {
        let inner = self.lock_inner();
        if height > inner.state.height() {
            return None;
        }
        let id = inner.state.id_at(height);
        inner.blocks.get(&id).cloned()
    }

    pub fn has_block(&self, id: &[u8; 32]) -> bool {
        let inner = self.lock_inner();
        inner.blocks.contains_key(id)
    }

    pub fn utxo(&self, op: &nb_chain::OutPoint) -> Option<nb_chain::Utxo> {
        self.lock_inner().state.utxo(op).cloned()
    }

    pub fn has_tx(&self, id: &[u8; 32]) -> bool {
        self.lock_inner().mempool.tx(id).is_some()
    }

    pub fn mempool_ids(&self) -> Vec<[u8; 32]> {
        self.lock_inner().mempool.txids()
    }

    pub fn peer_info(&self) -> Vec<PeerInfo> {
        self.peers.info()
    }

    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    /// True when a session with this exact address is connected.
    pub fn is_peer_connected(&self, addr: &SocketAddr) -> bool {
        self.peers.is_connected(addr)
    }

    pub fn address_book(&self) -> &AddrBook {
        &self.book
    }

    pub fn nonce(&self) -> u64 {
        self.nonce
    }

    pub fn set_miner_lock(&self, lock: [u8; 32]) {
        self.lock_inner().miner_lock = Some(lock);
    }

    pub fn miner_lock(&self) -> Option<[u8; 32]> {
        self.lock_inner().miner_lock
    }

    /// Registers one miner session of the work service; the id unregisters
    /// it when the session ends.
    pub fn register_miner(&self, writer: MinerWriter) -> u64 {
        self.miners.add(writer)
    }

    pub fn unregister_miner(&self, id: u64) {
        self.miners.remove(id);
    }

    /// Records the lane a miner session asked for in its `Hello`.
    pub fn set_miner_lane(&self, id: u64, lane: u8) {
        self.miners.set_lane(id, lane);
    }

    /// The tip's lane count, and the lane whose next block the lane rule would refuse (it ended the last
    /// `MAX_LANE_RUN` blocks), if any: jobs for miners of any lane avoid it.
    fn lanes_for_jobs(&self) -> (usize, Option<u8>) {
        let st = self.tip_state();
        let blocked = (st.lanes() >= 2 && st.lane_run >= nb_chain::params::MAX_LANE_RUN).then_some(st.last_lane);
        (st.lanes(), blocked)
    }

    /// A fraud drill (regtest only, `forgeblock`): the next block on the tip, valid in every rule except that its
    /// winning attempt fails its target, so a node that checks the attempt refuses it with `BadPow` and keeps the
    /// kind-5 bundle. Not accepted here. At most `max_tries` nonces are tried.
    pub fn forge_block(&self, max_tries: u32) -> Result<Block, String> {
        // Regtest, and testnet only for private test runs (`NB_TEST_DRILLS=1`); never mainnet.
        let drills = self.network.name == "testnet" && std::env::var("NB_TEST_DRILLS").is_ok_and(|v| v == "1");
        if self.network.name != "regtest" && !drills {
            return Err("forgeblock is a regtest drill (testnet private runs: NB_TEST_DRILLS=1)".into());
        }
        if self.is_ledger() {
            return Err("forgeblock needs a full node (it computes the commitment and the attempt)".into());
        }
        let (lanes, blocked) = self.lanes_for_jobs();
        let mut tried = Vec::new();
        for lane in (0..lanes as u8).filter(|l| Some(*l) != blocked) {
            // The block and what its attempt needs are taken under the node lock; the nonce search runs without it.
            let (mut x, st, h, params) = {
                let inner = self.lock_inner();
                let state = &inner.state;
                let shares = state.valid_shares(Vec::new());
                let x = nb_chain::demo::unmined(state, lane, Vec::new(), shares, 1);
                (x, state.tip_state(), state.height() + 1, state.params.clone())
            };
            let target = nb_block::Target::from_bits(x.header.bits).map_err(|e| format!("tip bits: {e:?}"))?;
            for _ in 0..max_tries {
                if !target.admits(&params.ticket(&st, h, lane as usize, &x.header.attempt_key())) {
                    return Ok(x);
                }
                x.header.nonce += 1;
            }
            tried.push(format!("lane {lane} bits {:08x}", x.header.bits));
        }
        Err(format!("no failing nonce in {max_tries} tries on each of: {}", tried.join(", ")))
    }

    /// Sends one session its current job, with the model when it lacks the job's weights.
    pub fn send_job_to(&self, session: u64, miner_lock: [u8; 32]) -> std::io::Result<()> {
        let (lanes, blocked) = self.lanes_for_jobs();
        let tip = self.tip_id();
        self.miners.push_shared(
            lanes,
            blocked,
            Some(session),
            |lane, have| {
                let id = self.current_job(miner_lock, lane, now()).ok()?;
                self.work_parts(id, have)
            },
            || self.job_fresh(&tip),
        )
    }

    /// Whether a job made on `tip` may still go out: `tip` is the tip, and no block of this node's miners on it is
    /// being checked. Checked with the session's writer held, right before the frames are written.
    fn job_fresh(&self, tip: &[u8; 32]) -> bool {
        if self.tip_id() != *tip {
            return false; // the push for the new tip follows
        }
        if self.submitting.lock().unwrap_or_else(|e| e.into_inner()).contains(tip) {
            self.push_owed.store(true, std::sync::atomic::Ordering::SeqCst);
            return false;
        }
        true
    }

    /// `setnetworkactive`: false closes every peer session and refuses new ones; true allows them again.
    pub fn set_network_active(&self, on: bool) {
        self.peers.set_active(on);
    }

    /// Whether P2P traffic is on (`getnetworkinfo` `networkactive`).
    pub fn network_active(&self) -> bool {
        self.peers.is_active()
    }

    /// The side-branch states kept (at most `MAX_SIDE_MODELS`), and whether the block `id` is among them.
    pub fn side_states(&self, id: &[u8; 32]) -> (usize, bool) {
        let inner = self.lock_inner();
        (inner.side_models.len(), inner.side_models.contains_key(id))
    }

    /// Closes every work-service session (tests of the miners' reconnection; a node restart does the same).
    pub fn close_miner_sessions(&self) {
        self.miners.close_all();
    }

    /// The number of connected miner sessions.
    pub fn miner_count(&self) -> usize {
        self.miners.len()
    }

    /// Header rules that need no model, cheapest first: version, parent, lane, the lane's `bits`, time window. The
    /// lane's target comes from the parent's state (its lane anchors), which the caller has. An attacker pays nothing
    /// to be rejected here but must name a known parent and guess `bits`.
    fn check_header_cheap(
        &self,
        inner: &NodeInner,
        header: &Header,
        parent: &Header,
        parent_height: u32,
        st_p: &BlockState,
        now: u64,
    ) -> Result<(), NodeError> {
        if header.version != 1 {
            return Err(NodeError::Header(HeaderError::Version.to_string()));
        }
        if header.parent != parent.id() {
            return Err(NodeError::Header("parent does not match".into()));
        }
        if header.lane as usize >= st_p.lanes() {
            return Err(NodeError::Header(HeaderError::BadLane.to_string()));
        }
        let want = inner
            .state
            .params
            .lane_bits(st_p, header.lane as usize)
            .map_err(|e| NodeError::Header(format!("difficulty: {e}")))?;
        if header.bits != want {
            return Err(NodeError::Header(HeaderError::BadBits.to_string()));
        }
        // Median of the parent and up to ten predecessors; stops early near the genesis block.
        let mut times = vec![parent.time];
        let mut cur = *parent;
        let mut cur_height = parent_height;
        while times.len() < 11 && cur_height > 0 {
            let Some(next) = inner.blocks.get(&cur.parent).map(|b| b.header) else {
                break;
            };
            times.push(next.time);
            cur = next;
            cur_height -= 1;
        }
        times.sort_unstable();
        let median = times[times.len() / 2];
        if header.time <= median {
            return Err(NodeError::Header(HeaderError::StaleTime.to_string()));
        }
        if header.time > now.saturating_add(inner.state.params.max_future) {
            return Err(NodeError::Header(HeaderError::FutureTime.to_string()));
        }
        Ok(())
    }

    /// Accepts a block: connects it when it extends the tip, keeps it as a side branch otherwise, and reorganises
    /// when its branch carries strictly more cumulative work and passes the reorg cap (`params::reorg_allowed`: at
    /// most `MAX_REORG` blocks removed, or up to `MAX_DEEP_REORG` with twice the work since the fork). A local caller
    /// is not subject to a proof budget.
    pub fn accept_block(&self, block: Block) -> Result<BlockOutcome, NodeError> {
        self.accept_block_from(block, None)
    }

    /// As `accept_block`. A peer session passes its budget, spent only when the block reaches the proof check: one
    /// token per attempt (the block's and each share's). The proof and the shares are checked on the states of the
    /// parent and the grandparent: kept ones, the replay of a best-chain fork point from a checkpoint, or a kept
    /// side state; a block whose parent is unknown or whose parent state cannot be had is an orphan.
    ///
    /// Order of checks, cheap first: duplicate, known parent, parent state, header rules, share count, body
    /// commitment, budget, then `verify_block` (proof of work, shares, step). The transactions are checked when the
    /// block connects.
    pub fn accept_block_from(&self, block: Block, budget: Option<&mut TokenBucket>) -> Result<BlockOutcome, NodeError> {
        let id = block.id();
        let (parent, parent_height, plan) = {
            let inner = self.lock_inner();
            // Evidence first: a block shown invalid stays refused even while it is still stored.
            if self.is_rejected(&id, &block.header.parent) {
                return Err(NodeError::Connect("the block or an ancestor was shown invalid".into()));
            }
            if self.marked_by_operator(&inner, &id, &block.header.parent) {
                return Err(NodeError::Connect("the block or an ancestor was marked invalid (invalidateblock)".into()));
            }
            if inner.blocks.contains_key(&id) {
                // Known already: activated if its branch has more work than the tip (a branch whose switch waited for
                // data), else nothing to do.
                let heavier = inner
                    .block_work
                    .get(&id)
                    .zip(inner.block_work.get(&inner.state.tip_id()))
                    .is_some_and(|(w, best)| w > best);
                if !heavier {
                    return Ok(BlockOutcome::AlreadyKnown);
                }
                drop(inner);
                return match self.activate(id)? {
                    BlockOutcome::Side { .. } => Ok(BlockOutcome::AlreadyKnown),
                    other => Ok(other),
                };
            }
            let Some(parent) = inner.blocks.get(&block.header.parent).map(|b| b.header) else {
                return Err(NodeError::Orphan);
            };
            let parent_height = *inner.heights.get(&block.header.parent).ok_or(NodeError::Orphan)?;
            // The release's checkpoints, before any replay: a block they refuse costs nothing to turn away.
            if let Some(why) = self.checkpoint_refusal(&inner, parent_height + 1, &id) {
                return Err(NodeError::Header(why));
            }
            (parent, parent_height, states_plan(&inner, &block.header.parent).ok_or(NodeError::Orphan)?)
        };
        // The parent's states when they are not kept (a block whose parent is below the tip, such as a competing block
        // at the tip's height): replayed from a checkpoint without the node lock. On a ledger node the replay reads
        // coded updates, which may come from the peers whose sessions need the lock to deliver them.
        let (st_p, st_pp) = match plan {
            StatesAt::Kept(p, pp) => (p, pp),
            StatesAt::Replay(r) => {
                // One replay at a time, its result kept for the next block of the same parent (stale submissions and
                // peers' copies of a side block came one after another, each replaying the same blocks again).
                let mut last = self.replayed.lock().unwrap_or_else(|e| e.into_inner());
                match last.as_ref().filter(|(pid, _, _)| *pid == block.header.parent) {
                    Some((_, p, pp)) => (p.clone(), pp.clone()),
                    None => {
                        *last = None; // the old result's states are freed before the new replay allocates
                        let (p, pp) = r.run(&self.network.chain).map_err(|_| NodeError::Orphan)?;
                        // Installing sync weights changes the state without changing the block ID.
                        if !p.assumed {
                            *last = Some((block.header.parent, p.clone(), pp.clone()));
                        }
                        (p, pp)
                    }
                }
            }
        };
        let (height, parent, states) = {
            let inner = self.lock_inner();
            self.check_header_cheap(&inner, &block.header, &parent, parent_height, &st_p, now())?;
            if block.shares.len() > inner.state.params.max_listed(st_p.stacked, parent_height + 1) {
                return Err(NodeError::BadProof("too many share records".into()));
            }
            if !block.body_ok() {
                return Err(NodeError::Connect("the header's roots do not commit to the body".into()));
            }
            (parent_height + 1, parent, (st_p, st_pp))
        };
        // The node lock is released: waiting for tokens may take seconds. One token for the block's own attempt and
        // one per listed share without a cached verdict (the consensus rules, the node rules).
        let keys = self.listed_keys(&block, &parent.parent, &states.1);
        let unseen = self.unseen_listed(&parent.parent, &keys);
        {
            let min = self.network.chain.min_shares(height, block.header.time, &states.0, &states.1);
            let mut guard = self.lock_inner();
            let inner = &mut *guard;
            if let std::collections::btree_map::Entry::Vacant(e) = inner.block_notes.entry(id) {
                e.insert(BlockNote { received: now(), min, unseen });
                inner.note_order.push_back(id);
                while inner.note_order.len() > NOTES_KEPT {
                    if let Some(old) = inner.note_order.pop_front() {
                        inner.block_notes.remove(&old);
                    }
                }
            }
        }
        // With resident running sums, the records of the round that the block leaves out are replayed again to be
        // subtracted: charged to the block's sender too (the node rules, rule 4).
        let resident = self.network.chain.evaluator.as_ref().is_some_and(|e| e.has_resident_sums());
        let left_out = if resident { self.seen_unlisted(&parent.parent, &keys) } else { 0 };
        if let (true, Some(budget)) = (self.verify_pow, budget) {
            for _ in 0..1 + unseen + left_out {
                budget.wait();
            }
        }
        // A block with many unseen shares is verified after competing blocks of the same parent with fewer.
        // Not on a ledger node: it replays no listed share, so every listed share counts as unseen there and a block
        // with more than `U` of them would wait up to `DEFER_MAX` (600 s) behind any competing block of the same parent.
        let _turn =
            if self.is_ledger() { None } else { self.replay_turn(block.header.parent, unseen, states.1.stacked) };
        // One check per block: a session that brings a block another session is checking waits for its result.
        let _claim = self.verifying.claim(id);
        if self.lock_inner().blocks.contains_key(&id) {
            return Ok(BlockOutcome::AlreadyKnown);
        }
        let checked_at = std::time::Instant::now();
        trace_rss(&format!("block {} at height {height}: states ready, check starts", short(&id)));
        let (st, work) = self
            .network
            .chain
            .verify_block(
                self.verify_pow,
                block.header.parent == self.tip_id(),
                &block,
                &parent,
                height,
                &states.0,
                &states.1,
            )
            .map_err(|e| {
                // A ledger node that could not fetch what the check needs knows nothing about the block yet.
                if let nb_chain::ProofError::Unavailable(why) = e {
                    return NodeError::Connect(format!("not checked yet: {why}"));
                }
                // Fail-closed: the block is invalid here, and evidence goes to every peer ahead of other messages.
                if let Some(ev) = crate::evidence::Evidence::of_failure(&block, &e) {
                    // Kept across restarts too (`invalid.dat`): `reject_block` below finds the id already marked.
                    if self.evidence.lock().expect("evidence lock").invalid.insert(id) {
                        crate::fraud::append_invalid(&self.data_dir, &id);
                    }
                    self.handle_evidence(ev, None);
                    // A failing winning attempt: keep the bundle that lets any node check it (kind 5).
                    if matches!(e, nb_chain::ProofError::BadPow) {
                        self.keep_fraud(&block, height, states.0.clone());
                        self.handle_evidence(crate::evidence::Evidence::Fraud { block: id }, None);
                    }
                }
                NodeError::BadProof(e.to_string())
            })?;
        // The check's gradient sum, model copy and bound sum are freed: their pages go back to the system.
        crate::mem::trim();
        trace_rss(&format!("block {} at height {height}: checked", short(&id)));
        if !self.is_ledger() {
            let elapsed = checked_at.elapsed();
            if elapsed.as_millis() >= 100 {
                eprintln!(
                    "nb-node: validation height {height} shares {} elapsed {} ms",
                    block.shares.len(),
                    elapsed.as_millis()
                );
            }
            self.after_block_checked(&block, height, &keys, unseen, states.1.clone(), elapsed);
        }

        // Another thread may have accepted the same block while the lock was free.
        let mut inner = self.lock_inner();
        if inner.blocks.contains_key(&id) {
            return Ok(BlockOutcome::AlreadyKnown);
        }
        let parent_work = *inner.block_work.get(&block.header.parent).ok_or(NodeError::Orphan)?;
        let cumulative = parent_work + work;

        if inner.state.tip_id() == block.header.parent {
            inner.state.connect_verified(&block, st, work).map_err(|e| NodeError::Connect(e.to_string()))?;
            // the store ranks tips by consensus work (listed shares included), recorded before the block.
            inner.store.record_work(&block, work)?;
            inner.store.connect(&block)?;
            inner.blocks.insert(id, block.clone());
            inner.heights.insert(id, height);
            inner.block_work.insert(id, cumulative);
            inner.best_index.insert(id, height);
            inner.mempool.remove_confirmed(&block.txs);
            let recovered = crate::recovery::connected(&mut inner, &block, id);
            inner.last_block_at = now();
            let h = inner.state.height();
            let tip_state = inner.state.tip_state();
            drop(inner);
            trace_rss(&format!("connected {} at height {h}", short(&id)));
            self.spawn_publish(tip_state, h);
            // The verified tip is committed. Notify peers before preparing local jobs.
            self.announce(InvKind::Block, &[id], None);
            self.push_job_to_miners();
            self.relay_recovered(recovered);
            trace_rss("jobs pushed after the block");
            crate::startup::save_state(self, h, false);
            return Ok(BlockOutcome::Connected { height: h });
        }

        // Side branch: keep the block and its state, then compare cumulative work with the best chain. Equal work
        // keeps the tip. A branch that would remove more blocks than the reorg cap allows for its work stays a side branch.
        // the store ranks tips by consensus work (listed shares included), recorded before the block.
        inner.store.record_work(&block, work)?;
        inner.store.put_block(&block)?;
        inner.blocks.insert(id, block.clone());
        inner.heights.insert(id, height);
        inner.block_work.insert(id, cumulative);
        // A side block's Σ*_next is stored too: should its branch win, a ledger node checks the next block with it.
        if !self.is_ledger() {
            let (binds, sum) = (self.binds.clone(), st.bsum_next.clone());
            crate::mem::on_worker("bindstore", Box::new(move || binds.save(&sum)));
        }
        inner.side_models.insert(id, Arc::new(st));
        prune_side_models(&mut inner);

        drop(inner);
        self.activate(id)
    }

    /// Makes the known block `id` the tip when its branch has more work than the tip and leaves the best chain within
    /// the reorg cap (Bitcoin Core's `ActivateBestChain` for one candidate): branch blocks whose kept states were pruned
    /// are checked first, without the node lock (`prepare_branch`), and the decision is taken again on the chain as it
    /// stands. A branch block still without a state (its check needs data not here yet, or it did not check) is never
    /// checked under the lock: the block stays a side block and is activated when offered again (a later block of its
    /// branch, or the same one asked again once the data is in). Checking such blocks in `switch_to`, under the lock, would
    /// hold it as long as a fetch takes (minutes on a ledger node whose fetches wait for peer sessions that wait for it).
    fn activate(&self, id: [u8; 32]) -> Result<BlockOutcome, NodeError> {
        let mut prepared = false;
        let mut seed: Option<ReplayedStates> = None;
        loop {
            let inner = self.lock_inner();
            let height = *inner.heights.get(&id).ok_or(NodeError::Orphan)?;
            let work = *inner.block_work.get(&id).ok_or(NodeError::Orphan)?;
            let best_work = *inner.block_work.get(&inner.state.tip_id()).expect("the tip has work");
            // The reorg cap (the consensus rules): more work within MAX_REORG; between MAX_REORG and MAX_DEEP_REORG
            // blocks, at least twice the work of the blocks replaced; never deeper.
            let allowed = fork_height(&inner, &id).is_some_and(|f| {
                let fork_work = inner.block_work.get(&inner.state.id_at(f)).copied();
                fork_work
                    .is_some_and(|fw| reorg_allowed(inner.state.height().saturating_sub(f), best_work - fw, work - fw))
            });
            // Equal work keeps the tip (first seen), a sibling of a tip whose round is short included: the round fills
            // through share-only sibling jobs without the tip being replaced (the node rules, minimum share list).
            if work <= best_work || !allowed {
                return Ok(BlockOutcome::Side { height });
            }
            let missing = branch_to(&inner, id)
                .is_some_and(|(_, br)| br.iter().any(|b| !inner.side_models.contains_key(&b.id())));
            if !missing {
                let fork = fork_height(&inner, &id).ok_or(NodeError::Orphan)?;
                let fid = inner.state.id_at(fork);
                if inner.state.state_at(fork).is_some() {
                    return self.switch_to(inner, id);
                }
                if seed.as_ref().is_some_and(|(key, _, _)| *key == fid) {
                    return self.switch_prepared(inner, id, seed);
                }
                let plan = inner.state.states_at_plan(fork).map_err(|_| NodeError::Orphan)?;
                drop(inner);
                // Never take the replay mutex under the node lock. Recheck work, fork ID and branch states after replay.
                let mut last = self.replayed.lock().unwrap_or_else(|e| e.into_inner());
                if last.as_ref().is_none_or(|(key, _, _)| *key != fid) {
                    *last = None;
                    let (p, pp) = match plan {
                        StatesAt::Kept(p, pp) => (p, pp),
                        StatesAt::Replay(r) => match r.run(&self.network.chain) {
                            Ok(pair) => pair,
                            Err(_) => return Ok(BlockOutcome::Side { height }),
                        },
                    };
                    *last = Some((fid, p, pp));
                }
                seed = last.clone();
                continue;
            }
            drop(inner);
            if prepared {
                return Ok(BlockOutcome::Side { height });
            }
            self.prepare_branch(id);
            prepared = true;
        }
    }

    /// Checks, without the node lock, the blocks of the branch to `target` that have no kept side state, in order from
    /// the fork point, and keeps their states, so that `switch_to` connects the branch on kept states and checks nothing
    /// under the lock (re-checking two branch blocks would hold it for seconds). Bitcoin
    /// validates a reorganisation under `cs_main`, where checks are cheap; here they are NeuralHash replays, and on a
    /// remote-replay node round trips. A block that does not check, or a fork whose states are not kept, is left to
    /// `switch_to`, which checks it and handles a failure as before.
    fn prepare_branch(&self, target: [u8; 32]) {
        type Plan = (u32, Vec<Block>, StatesAt, nb_block::Header, Vec<Option<Arc<BlockState>>>);
        let plan: Option<Plan> = {
            let inner = self.lock_inner();
            branch_to(&inner, target).and_then(|(fork, branch)| {
                // The states to check the first branch block on: the fork block's and its parent's, kept or replayed
                // from a checkpoint (the replay runs below, without the lock), as for any block in `accept_block_from`.
                let fork_id = inner.state.id_at(fork);
                let at = states_plan(&inner, &fork_id)?;
                let fork_header = inner.blocks.get(&fork_id)?.header;
                let known = branch.iter().map(|b| inner.side_models.get(&b.id()).cloned()).collect();
                Some((fork, branch, at, fork_header, known))
            })
        };
        let Some((fork, branch, at, mut parent, known)) = plan else { return };
        let (mut p, mut pp) = match at {
            StatesAt::Kept(p, pp) => (p, pp),
            StatesAt::Replay(r) => match r.run(&self.network.chain) {
                Ok(x) => x,
                Err(_) => return,
            },
        };
        for (i, b) in branch.iter().enumerate() {
            let height = fork + 1 + i as u32;
            let st = match &known[i] {
                Some(st) => st.clone(),
                None => match self.network.chain.verify_block(self.verify_pow, false, b, &parent, height, &p, &pp) {
                    Ok((st, _)) => {
                        let st = Arc::new(st);
                        self.lock_inner().side_models.insert(b.id(), st.clone());
                        st
                    }
                    // Data not here yet (a ledger node's fetch): nothing is known about the block; tried again later.
                    Err(nb_chain::ProofError::Unavailable(_)) => return,
                    // Invalid: marked as `switch_to` would, so the branch is never switched to.
                    Err(_) => {
                        if self.evidence.lock().expect("evidence lock").invalid.insert(b.id()) {
                            crate::fraud::append_invalid(&self.data_dir, &b.id());
                        }
                        return;
                    }
                },
            };
            pp = std::mem::replace(&mut p, st);
            parent = b.header;
        }
    }

    /// Makes the known block `target` the tip: the blocks of the best chain above its fork point are disconnected and
    /// its branch connected, each branch block on its kept side state when there is one (no new check), else checked
    /// again. The caller has decided by work (or by `invalidateblock` / `reconsiderblock` / `preciousblock`). A branch
    /// whose fork is more than `MAX_DEEP_REORG` below the tip stays a side branch (`Side`). When a branch block does not
    /// connect the old chain is restored, the block is marked invalid (unless the check could not be done), and the
    /// error is returned.
    pub(crate) fn switch_to(&self, inner: InnerGuard<'_>, target: [u8; 32]) -> Result<BlockOutcome, NodeError> {
        self.switch_prepared(inner, target, None)
    }
    fn switch_prepared(
        &self,
        mut inner: InnerGuard<'_>,
        target: [u8; 32],
        seed: Option<ReplayedStates>,
    ) -> Result<BlockOutcome, NodeError> {
        let height = *inner.heights.get(&target).ok_or(NodeError::Orphan)?;
        let Some(fork_height) = fork_height(&inner, &target) else {
            drop(inner);
            return Ok(BlockOutcome::Side { height });
        };
        let depth = inner.state.height().saturating_sub(fork_height);
        if depth > MAX_DEEP_REORG || fork_height >= height {
            drop(inner);
            return Ok(BlockOutcome::Side { height });
        }
        let mut branch = Vec::new();
        let mut cur = target;
        loop {
            let Some(b) = inner.blocks.get(&cur).cloned() else {
                drop(inner);
                return Ok(BlockOutcome::Side { height });
            };
            let parent = b.header.parent;
            branch.push(b);
            if parent == inner.state.id_at(fork_height) {
                break;
            }
            cur = parent;
        }
        branch.reverse();
        let old_height = inner.state.height();
        let old_ids: Vec<[u8; 32]> = (fork_height + 1..=old_height).rev().map(|h| inner.state.id_at(h)).collect();
        // The old tip's state, kept as a side state after the switch: a child of the old tip (stale work of a miner, a
        // peer still on it) is then checked on it instead of a replay from the last checkpoint, which at S6 replays the
        // share list of every block since the checkpoint (minutes on the device, several GB per block).
        let old_tip_state = inner.state.tip_state();
        // The branch blocks were checked when they were accepted, on the same parents: their kept side states connect
        // them again without a new check. Before, the reorganisation checked each again under the node lock: one more
        // CPU attempt per block on a ledger node, plus the fetches of chunks and coded updates (up to 20 s and 60 s
        // each) from peers whose sessions waited for this lock, so the fetches could only end at their deadlines.
        let verified: Vec<Option<(Arc<BlockState>, ChainWork)>> = branch
            .iter()
            .map(|b| {
                let st = inner.side_models.get(&b.id())?.clone();
                let w = *inner.block_work.get(&b.id())? - *inner.block_work.get(&b.header.parent)?;
                Some((st, w))
            })
            .collect();
        let result = if old_ids.is_empty() {
            // The branch extends the tip (after `invalidateblock` cut the chain back, `reconsiderblock` brings it back).
            let mut r = Ok(Vec::new());
            for (i, b) in branch.iter().enumerate() {
                if let Err(e) = inner.state.connect_known(b, verified[i].clone()) {
                    r = Err((i, e));
                    break;
                }
            }
            r
        } else {
            inner.state.reorg_prepared(fork_height, &branch, &verified, seed)
        };
        if let Err((at, e)) = result {
            // A branch block that does not connect (its transactions, its body) is invalid for good, as Bitcoin Core
            // marks it failed: a block built on it is refused without another reorganisation. A check that could not
            // be done (a ledger node without the data) says nothing about the block.
            let unavailable = matches!(e, nb_chain::ChainError::Proof(nb_chain::ProofError::Unavailable(_)));
            if let Some(bad) = branch.get(at).filter(|_| !unavailable)
                && self.evidence.lock().expect("evidence lock").invalid.insert(bad.id())
            {
                crate::fraud::append_invalid(&self.data_dir, &bad.id());
            }
            // The old chain may not have connected again in full (a ledger node without the data): the store and
            // the index follow the state down to where it stands. Branch blocks connected before the failure (when
            // the branch extended the tip) are recorded as connected.
            let h = inner.state.height();
            for (k, old) in old_ids.iter().enumerate() {
                if old_height - k as u32 > h {
                    let _ = inner.store.disconnect(old);
                    inner.best_index.remove(old);
                }
            }
            if old_ids.is_empty() {
                for (offset, b) in branch.iter().enumerate().take(at.min(branch.len())) {
                    let bh = fork_height + 1 + offset as u32;
                    let _ = inner.store.connect(b);
                    inner.best_index.insert(b.id(), bh);
                    let w = inner.state.work_at(bh);
                    inner.block_work.insert(b.id(), w);
                    inner.side_models.remove(&b.id());
                }
            }
            return Err(NodeError::Reorg(e.to_string()));
        }
        // Disconnected blocks stay known as side blocks; only the old tip keeps its state (shared, not copied).
        for old in &old_ids {
            inner.store.disconnect(old)?;
            inner.best_index.remove(old);
        }
        for (offset, b) in branch.iter().enumerate() {
            let h = fork_height + 1 + offset as u32;
            inner.store.connect(b)?;
            inner.best_index.insert(b.id(), h);
            let w = inner.state.work_at(h);
            inner.block_work.insert(b.id(), w);
            inner.side_models.remove(&b.id());
            inner.mempool.remove_confirmed(&b.txs);
        }
        crate::forklog::record(&mut inner, &self.data_dir, fork_height, &old_ids);
        let recovered = crate::recovery::recover(&mut inner, &old_ids, Some(fork_height));
        if let Some(old_tip) = old_ids.first() {
            inner.side_models.insert(*old_tip, old_tip_state);
        }
        prune_side_models(&mut inner);
        inner.last_block_at = now();
        let new_height = inner.state.height();
        let connected = branch.len() as u32;
        let disconnected = old_ids.len() as u32;
        let tip = inner.state.tip_id();
        let tip_state = inner.state.tip_state();
        // The blocks below the new tip were side blocks: their coded updates were never published, and a ledger node
        // that follows the new branch needs each of them.
        // Their states are the ones the branch was connected with (`verified`): the chain itself keeps only the tip's
        // and its parent's, so before this a reorganisation deeper than two blocks published none of the blocks below
        // (the 7-block reorganisation of a test run left the ledger nodes without those updates).
        let below: Vec<(Arc<BlockState>, u32)> = (fork_height + 1..new_height)
            .filter_map(|h| {
                let kept = verified.get((h - fork_height - 1) as usize).cloned().flatten().map(|(s, _)| s);
                kept.or_else(|| inner.state.state_at(h)).map(|s| (s, h))
            })
            .collect();
        let side = inner.side_models.len();
        drop(inner);
        trace_rss(&format!("reorganised to {} at height {new_height} ({side} side states)", short(&tip)));
        for (st, h) in below {
            self.spawn_publish(st, h);
        }
        self.spawn_publish(tip_state, new_height);
        // The tip moved other than forward: the miners stop their old jobs (and clear a hold on a spent parent). Outside
        // the node lock. What each miner holds is kept: a miner holds the last model and bound sum it was sent, so the
        // next job sends them only when they differ (a coded update when the miner holds the parent's model), and a
        // miner that lost one says `MSG_NEED`. Forgetting them sent the whole model again after every sibling
        // (288 MB per job at P6).
        self.miners.broadcast(&nb_work::frame(nb_work::MSG_STOP, &[]));
        // The verified tip is committed. Notify peers before preparing local jobs.
        self.announce(InvKind::Block, &[tip], None);
        self.push_job_to_miners();
        self.relay_recovered(recovered);
        trace_rss("jobs pushed after the reorganisation");
        crate::startup::save_state(self, new_height, true);
        Ok(BlockOutcome::Reorged { height: new_height, disconnected, connected })
    }

    /// Builds a work-service job on the tip for the given miner lock and lane; `now` is Unix seconds and sets
    /// `time_start`. Returns the job id.
    pub fn make_job(&self, miner_lock: [u8; 32], lane: u8, now: u64) -> Result<u64, String> {
        self.make_job_tracking_wait(miner_lock, lane, now, &mut None)
    }
    fn make_job_tracking_wait(
        &self,
        miner_lock: [u8; 32],
        lane: u8,
        now: u64,
        waiting: &mut Option<[u8; 32]>,
    ) -> Result<u64, String> {
        if self.is_ledger() {
            return Err("a ledger node cannot mine: it holds no bound sum".into());
        }
        if let Some(why) = self.behind_logged(now) {
            return Err(why);
        }
        self.empty_commitment_off_lock();
        let r = {
            let mut inner = self.lock_inner();
            let NodeInner { state, mempool, work, .. } = &mut *inner;
            let result = work.make_job(state, mempool, miner_lock, lane, now);
            if result.is_err() {
                *waiting = work.wanted_tip();
            }
            result
        };
        self.compute_wanted_commitment();
        r
    }

    /// Job `id`'s parent, height and number of listed shares (monitoring and tests).
    pub fn job_summary(&self, id: u64) -> Option<([u8; 32], u32, usize)> {
        let inner = self.lock_inner();
        inner.work.job(id).map(|t| (t.job.parent, t.job.height, t.shares.len()))
    }

    /// Whether job `id` is share-only (a sibling job: no ticket meets its zero block target).
    pub fn job_is_share_only(&self, id: u64) -> Option<bool> {
        let inner = self.lock_inner();
        inner.work.job(id).map(|t| t.job.target == [0u8; 32] && t.job.share_target != [0u8; 32])
    }

    /// The minimum share list of a child of the tip found at `now` (the consensus rules).
    pub fn min_shares_next(&self, now: u64) -> nb_chain::MinShares {
        nb_work::template::min_shares_next(&self.lock_inner().state, now)
    }

    /// The listable shares held for the tip's round (those the next block lists).
    pub fn round_held(&self) -> usize {
        let inner = self.lock_inner();
        inner.state.listable_shares(inner.work.records(&inner.state.tip().header.parent)).len()
    }

    /// The commitment of the empty share list on the tip, computed without the node lock and kept, so a job finds it:
    /// even with no share it is a full model step and a hash of every weight (seconds at S6), and `Work::make_job`
    /// computed it under the lock for the first job of every tip (seconds).
    fn empty_commitment_off_lock(&self) {
        let need = {
            let inner = self.lock_inner();
            let tip = inner.state.tip_id();
            let h = inner.state.height();
            if inner.work.has_commitment(&tip, &[]) || h == 0 {
                None
            } else {
                let st_p = inner.state.tip_state();
                inner.state.state_at(h - 1).map(|st_pp| (tip, st_p, st_pp, inner.state.tip().header.parent, h + 1))
            }
        };
        let Some((tip, st_p, st_pp, pp, height)) = need else { return };
        let Ok(prefix) = self.network.chain.commitment_for(&st_p, &st_pp, pp, height, &[]) else { return };
        let mut inner = self.lock_inner();
        if inner.state.tip_id() == tip {
            inner.work.put_commitment(tip, &[], prefix);
        }
    }

    /// When a job wanted the training commitment of a share list it did not have (`Work::take_wanted`), computes it
    /// on its own thread without the node lock (the replay of the listed shares for their gradient sum: minutes at
    /// S6 for a full list), keeps it and pushes new jobs that list the shares. One computation at a time; a list
    /// wanted meanwhile is wanted again by the next job.
    pub(crate) fn compute_wanted_commitment(&self) {
        type Wanted = ([u8; 32], Vec<nb_chain::ShareRecord>, Arc<BlockState>, Arc<BlockState>, [u8; 32], u32);
        let wanted: Option<Wanted> = {
            let mut inner = self.lock_inner();
            match inner.work.take_wanted() {
                Some((tip, shares)) if inner.state.tip_id() == tip => {
                    let h = inner.state.height();
                    let st_p = inner.state.tip_state();
                    let st_pp = if h >= 1 { inner.state.state_at(h - 1) } else { Some(st_p.clone()) };
                    st_pp.map(|st_pp| (tip, shares, st_p, st_pp, inner.state.tip().header.parent, h + 1))
                }
                _ => None,
            }
        };
        let Some((tip, shares, st_p, st_pp, pp, height)) = wanted else { return };
        // One commitment per tip. One for a tip that is gone is cancelled (it stops at its next chunk, or its remote
        // call stops waiting) and this one is queued behind it on the same worker, so the current tip's starts at once
        // and never two are in memory: a commitment for an old tip kept the worker for 16 minutes on the CPU while
        // every job waited for the current one.
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let mut cur = self.committing.lock().expect("committing");
            match cur.as_ref() {
                Some((t, _)) if *t == tip => return,
                Some((t, old)) => {
                    old.store(true, std::sync::atomic::Ordering::SeqCst);
                    trace_work(&format!("commitment for tip {} cancelled: the tip moved", short(t)));
                }
                None => {}
            }
            *cur = Some((tip, cancel.clone()));
        }
        let node = self.clone();
        // On one long-lived thread, its memory trimmed after each (crate::mem): a new thread per commitment took a
        // new allocator arena each time, which kept the 2-4 GB the commitment had used.
        crate::mem::on_worker(
            "commit",
            Box::new(move || {
                let done = |node: &Node| {
                    let mut cur = node.committing.lock().expect("committing");
                    if cur.as_ref().is_some_and(|(t, _)| *t == tip) {
                        *cur = None;
                    }
                };
                if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                    done(&node);
                    return;
                }
                trace_rss(&format!("commitment of {} shares at height {height}: starts", shares.len()));
                nb_pow::neuralhash::eval::set_cancel(Some(cancel.clone()));
                let r = node.network.chain.commitment_for(&st_p, &st_pp, pp, height, &shares);
                nb_pow::neuralhash::eval::set_cancel(None);
                drop((st_p, st_pp));
                crate::mem::trim();
                if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                    trace_rss(&format!("commitment at height {height}: cancelled"));
                    done(&node);
                    return;
                }
                trace_rss(&format!("commitment at height {height}: done"));
                done(&node);
                let Ok(prefix) = r else { return };
                {
                    let mut inner = node.lock_inner();
                    if inner.state.tip_id() != tip {
                        return;
                    }
                    inner.work.put_commitment(tip, &shares, prefix);
                }
                node.push_job_to_miners();
            }),
        );
    }

    /// The frames a miner needs to work on job `id`, given what it holds (`have`), then the job, in one buffer so that
    /// a session never holds a job without its model and `Σ*`; also what the session holds afterwards.
    ///
    /// The model: nothing when the miner holds it; the coded update of the step that leads to it when the miner holds
    /// the model before the step (the tip's parent's, and the tip's model is that model stepped, with no growth); else
    /// the whole model. The bound sum: nothing when held or empty, else its frames, packed (`bind_frames_into`). Sending
    /// the whole model and the raw sum would cost 483 MB per tip at P6, about 1.1 GB at S6.
    pub fn work_frames(&self, id: u64, have: Have) -> Option<(Vec<u8>, Have)> {
        self.work_parts(id, have).map(|(parts, held)| {
            let mut all = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
            for part in parts {
                all.extend_from_slice(&part)
            }
            (all, held)
        })
    }

    // The child template still needs its commitment. A connected miner
    // already holding the parent can verify the tip's data in the meantime.
    // No job, target, payout or nonce range is created here.
    fn stage_verified_tip(&self, tip: [u8; 32], have: Have) -> Option<(crate::miners::Parts, Have)> {
        if have.model.is_none() || std::env::var("NB_STAGE_VERIFIED_TIP").as_deref() != Ok("1") {
            return None;
        }
        if self.committing.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_none_or(|(id, _)| *id != tip) {
            return None;
        }
        let (on, parent) = {
            let inner = self.lock_inner();
            let state = &inner.state;
            if state.tip_id() != tip {
                return None;
            }
            (state.tip_state(), state.state_at(state.height().checked_sub(1)?)?)
        };
        if have.model != Some(parent.weights_id) || !Arc::ptr_eq(&on.model, &parent.stepped) {
            return None;
        }
        let mut parts = vec![Arc::new(nb_work::frame(nb_work::MSG_STOP, &[]))];
        let mut held = have;
        if have.model != Some(on.weights_id) {
            if Arc::ptr_eq(&parent.stepped, &parent.model) {
                return None;
            }
            parts.push(self.frames_cache.ready_delta(parent.weights_id, on.weights_id, parent.steps)?);
            held.model = Some(on.weights_id);
        }
        if on.bind.root != [0; 32] && have.bind != Some(on.bind.root) {
            parts.push(self.frames_cache.ready_bind(on.bind.root)?);
            held.bind = Some(on.bind.root);
        }
        // push_shared rechecks job_fresh with the writer locked and records
        // the new inventory only on a complete write to this session revision.
        if parts.len() == 1 {
            return None;
        }
        trace_work("staging verified tip data before job");
        Some((parts, held))
    }

    fn work_parts(&self, id: u64, have: Have) -> Option<(crate::miners::Parts, Have)> {
        // Under the lock only the job and shared references to its state and its parent's; the frames are built after.
        let (job, weights_id, bind_root, on, parent) = {
            let inner = self.lock_inner();
            let template = inner.work.job(id)?;
            let st = &inner.state;
            let parent = (st.height() > 0 && Arc::ptr_eq(&st.tip_state(), &template.on))
                .then(|| st.state_at(st.height() - 1))
                .flatten();
            (template.job.encode(), template.job.weights_id, template.job.bind_root, template.on.clone(), parent)
        };
        let mut frames = Vec::new();
        let mut now = have;
        if have.model != Some(weights_id) {
            let base = parent.filter(|p| {
                have.model == Some(p.weights_id)
                    && Arc::ptr_eq(&on.model, &p.stepped)
                    && !Arc::ptr_eq(&p.stepped, &p.model)
            });
            match base {
                Some(p) => frames.push(self.frames_cache.delta(&p, weights_id)),
                None => frames.push(self.frames_cache.model(&on.model, weights_id)),
            }
            now.model = Some(weights_id);
        }
        if bind_root != [0; 32] && have.bind != Some(bind_root) {
            frames.push(self.frames_cache.bind(&on.bsum, bind_root));
            now.bind = Some(bind_root);
        }
        if !frames.is_empty() {
            trace_rss(&format!("work frames built ({} bytes)", frames.iter().map(|f| f.len()).sum::<usize>()));
        }
        frames.push(Arc::new(job));
        Some((frames, now))
    }

    /// Encodes and announces the coded update of a new tip that lists shares, on its own thread (full nodes only).
    fn spawn_publish(&self, st: Arc<BlockState>, height: u32) {
        if self.is_ledger() {
            return;
        }
        // Every block's Σ*_next goes to the bound-sum store, shares listed or not (a sum carried over is written once).
        {
            let (binds, sum) = (self.binds.clone(), st.bsum_next.clone());
            crate::mem::on_worker("bindstore", Box::new(move || binds.save(&sum)));
        }
        if Arc::ptr_eq(&st.stepped, &st.model) {
            return;
        }
        let node = self.clone();
        // One long-lived thread, trimmed after each update (crate::mem): the encoding added about 3 GB in a GPU trace.
        crate::mem::on_worker("publish", Box::new(move || node.publish_update(&st, height)));
    }

    /// The state of the tip.
    pub fn tip_state(&self) -> Arc<BlockState> {
        self.lock_inner().state.tip_state()
    }

    /// `model_root` of the tip's state: what the next block's coinbase commits to.
    pub fn model_root(&self) -> [u8; 32] {
        self.tip_state().model_root
    }

    /// Pushes one fresh job to every connected miner after the best block
    /// changes, whatever its origin, and every `JOB_REFRESH_SECS` while it does
    /// not.
    fn push_job_to_miners(&self) {
        // One push at a time: a job on an older tip never reaches the miners after a job on a newer one.
        let mut pushed_at = self.job_push.lock().expect("job push");
        *pushed_at = now();
        // Every new tip may end the initial sync, miners or not (Bitcoin Core updates it at ConnectTip).
        let _ = self.initial_sync(now());
        if self.miners.is_empty() {
            return;
        }
        let Some(lock) = self.miner_lock() else {
            return;
        };
        // In the initial sync: no job (`catchup`); the miners were told to stop. The push for the tip that ends it, or
        // the next refresh, brings them work again.
        if self.behind_logged(now()).is_some() {
            return;
        }
        let (tip, height) = {
            let inner = self.lock_inner();
            (inner.state.tip_id(), inner.state.height())
        };
        // A block of this node's miner on the tip is being checked: the miner stopped on its job, and a new job on the
        // same parent (a refresh, or the one listing the round once its commitment is in) would let it find a sibling
        // of its own block, heavier when it lists more shares, which then replaced it (testnet run, heights 2 and 7).
        if self.submitting.lock().unwrap_or_else(|e| e.into_inner()).contains(&tip) {
            self.push_owed.store(true, std::sync::atomic::Ordering::SeqCst);
            trace_work(&format!(
                "job push skipped: a submitted block on tip {} (height {height}) is checked",
                short(&tip)
            ));
            return;
        }
        let (lanes, blocked) = self.lanes_for_jobs();
        let started = std::time::Instant::now();
        let r = self.miners.push_shared(
            lanes,
            blocked,
            None,
            |lane, have: Have| {
                let mut waiting = None;
                let id = match self.make_job_tracking_wait(lock, lane, now(), &mut waiting) {
                    Ok(id) => id,
                    Err(_) if waiting == Some(tip) => return self.stage_verified_tip(tip, have),
                    Err(_) => return None,
                };
                let out = self.work_parts(id, have);
                let data = self.lock_inner().work.job(id).map(|t| t.job.dataset_id).unwrap_or_default();
                trace_work(&format!(
                    "job pushed: height {}, tip {}, lane {lane}, data {}, {} bytes{}",
                    height + 1,
                    short(&tip),
                    short(&data),
                    out.as_ref().map_or(0, |(f, _)| f.iter().map(|v| v.len()).sum::<usize>()),
                    match out.as_ref().map(|(_, now)| (now.model != have.model, now.bind != have.bind)) {
                        Some((true, true)) => " with the model and the bound sum",
                        Some((true, false)) => " with the model",
                        Some((false, true)) => " with the bound sum",
                        _ => "",
                    }
                ));
                out
            },
            || self.job_fresh(&tip),
        );
        if r.is_err() {
            trace_work(&format!(
                "job push on tip {} (height {height}): a write failed (the session closes)",
                short(&tip)
            ));
        }
        if started.elapsed().as_millis() >= 100 {
            eprintln!(
                "nb-node: dispatch height {height} sessions {} elapsed {} ms",
                self.miner_count(),
                started.elapsed().as_millis()
            );
        }
        // Deliberately keep queued references weak; superseded work cannot pin old models.
        let current = {
            let inner = self.lock_inner();
            (inner.state.tip_id() == tip).then(|| inner.state.tip_state())
        };
        if let Some(st) = current
            && st.model.profile().active_params() > 1_000_000
            && !st.next_pending
            && self.frames_cache.claim(tip)
        {
            let weak = Arc::downgrade(&st);
            let node = self.clone();
            crate::mem::on_worker(
                "frame-prep",
                Box::new(move || {
                    if let Some(st) = weak.upgrade()
                        && node.tip_id() == tip
                    {
                        node.frames_cache.prepare(&st);
                    }
                }),
            );
        }
        // The frames (up to 1.1 GB at S6 when the weights changed) are freed.
        crate::mem::trim();
    }

    /// Pushes a fresh job to the miners when none was pushed for `JOB_REFRESH_SECS` seconds before `now`.
    pub fn refresh_miner_jobs(&self, now: u64) {
        let due = self.job_push.lock().expect("job push").saturating_add(JOB_REFRESH_SECS) <= now;
        if due {
            self.push_job_to_miners();
            return;
        }
        if self.miners.is_empty()
            || std::env::var("NB_SHARE_HANDOFF").as_deref() != Ok("1")
            || self.is_ledger()
            || self.miner_lock().is_none()
        {
            return;
        }
        // Reuse the normal refresh tick. A worker in flight owns the next push.
        // Keep enforcing sync holds while miners finish their share-only jobs.
        if self.committing.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            self.behind_logged(now);
            return;
        }
        let tip = {
            let inner = self.lock_inner();
            if !inner.work.can_leave_share_only(&inner.state, now) {
                return;
            }
            inner.state.tip_id()
        };
        if self.behind_logged(now).is_some() || !self.job_fresh(&tip) {
            return;
        }
        let queued = {
            let mut inner = self.lock_inner();
            let NodeInner { state, work, .. } = &mut *inner;
            if state.tip_id() != tip {
                return;
            }
            work.request_share_handoff(state, now, JOB_REFRESH_SECS)
        };
        // Keep the regular refresh deadline even if the commitment stalls.
        if queued {
            self.compute_wanted_commitment();
        } else {
            self.push_job_to_miners();
        }
    }

    /// Give the first local solution a chance to finish before validating a competing
    /// submission. If that solution failed, the waiting miner can still win.
    pub fn submit_current_work(&self, id: u64, extranonce: &[u8], time: u64, nonce: u64) -> Result<u32, u8> {
        let _turn = self.work_submit.lock().unwrap_or_else(|e| e.into_inner());
        let (parent, _, _) = self.job_summary(id).ok_or(4u8)?;
        if parent != self.tip_id() {
            trace_work("work service skipped a superseded local submission");
            return Err(3);
        }
        self.accept_submit(id, extranonce, time, nonce)
    }

    /// Rebuilds a block from a work submission and accepts it. The error is a
    /// result code of the work service: 1 bad submission, 2 bad header
    /// (header rule, proof of work or share), 3 bad state, 4 unknown job. A block
    /// that connects as a side block is code 3.
    pub fn accept_submit(&self, id: u64, extranonce: &[u8], time: u64, nonce: u64) -> Result<u32, u8> {
        let block = {
            let inner = self.lock_inner();
            let known = inner.work.job(id).is_some();
            let block = inner.work.submit(id, extranonce, time, nonce).map_err(|_| if known { 1u8 } else { 4u8 })?;
            // Work on a parent below the tip's parent can only make a side block: refused before any check. Its check
            // needed the parent's states, which are not kept, so it replayed the share lists of every block since the
            // last checkpoint (minutes on the device and several GB at S6) for a block that cannot become the tip.
            let tip = inner.state.tip_id();
            let h = inner.state.height();
            if block.header.parent != tip && (h == 0 || block.header.parent != inner.state.tip().header.parent) {
                trace_work(&format!(
                    "solution refused as stale: parent {} is not the tip {} or its parent",
                    short(&block.header.parent),
                    short(&tip)
                ));
                return Err(3);
            }
            block
        };
        trace_work(&format!(
            "solution submitted: height {} on parent {}, block {}",
            block.txs.first().and_then(|cb| cb.inputs.first()).map_or(0, |i| {
                u64::from_le_bytes(i.witness.get(..8).and_then(|w| w.try_into().ok()).unwrap_or([0; 8]))
            }),
            short(&block.header.parent),
            short(&block.id())
        ));
        // No new job on this parent while the block is checked (`push_job_to_miners`). Afterwards the block's connection
        // pushes a job on the new tip; after a refusal the work service sends the session its current job (one job: a
        // second copy of it would be installed as a new unit with a new extranonce, and a solution found between the
        // two would be followed by an equal-work sibling, refused in turn).
        let parent = block.header.parent;
        self.submitting.lock().unwrap_or_else(|e| e.into_inner()).insert(parent);
        let outcome = self.accept_block(block);
        self.submitting.lock().unwrap_or_else(|e| e.into_inner()).remove(&parent);
        // A push skipped while the block was checked is owed when the block did not move the tip (stale, side, refused):
        // otherwise the miners kept their old jobs, perhaps on a dead tip, until another block arrived (the chain
        // could stop with the miner connected and idle). A block that moved the tip pushed already.
        let moved = matches!(outcome, Ok(BlockOutcome::Connected { .. } | BlockOutcome::Reorged { .. }));
        if self.push_owed.swap(false, std::sync::atomic::Ordering::SeqCst) && !moved {
            trace_work("owed job push after a submission that did not move the tip");
            self.push_job_to_miners();
        }
        match outcome {
            Ok(BlockOutcome::Connected { height }) => Ok(height),
            Ok(BlockOutcome::Reorged { height, .. }) => Ok(height),
            // Code 3 covers a valid block that did not become the tip; the log says which case it was.
            Ok(BlockOutcome::Side { height }) => {
                eprintln!("submission at height {height}: a side block (its parent is not the tip; stale work)");
                Err(3)
            }
            Ok(_) => {
                eprintln!("submission: the block is already known");
                Err(3)
            }
            Err(NodeError::Header(_) | NodeError::BadProof(_)) => Err(2),
            Err(e) => {
                eprintln!("submission refused: {e}");
                Err(3)
            }
        }
    }

    /// Sends an `inv` of `ids` to every peer except the session `except`.
    pub fn announce(&self, kind: InvKind, ids: &[[u8; 32]], except: Option<u64>) {
        // A node passes on only the blocks it checked itself (the node rules).
        let checked: Vec<[u8; 32]>;
        let ids = if matches!(kind, InvKind::Block) {
            checked = ids.iter().copied().filter(|id| self.may_serve_block(id)).collect();
            &checked[..]
        } else {
            ids
        };
        if ids.is_empty() {
            return;
        }
        if let Ok(frame) = crate::p2p::inv_frame(self.network.magic, kind, ids) {
            // Transactions are not sent on block-only sessions.
            match kind {
                InvKind::Block => self.peers.broadcast(&frame, except),
                _ => self.peers.broadcast_relay(&frame, except),
            }
        }
        // New blocks are also announced as headers (BIP 130): a peer learns their height, and so how far behind it
        // is, without fetching them.
        if matches!(kind, InvKind::Block) {
            let headers: Vec<nb_block::Header> = ids.iter().filter_map(|id| self.block(id)).map(|b| b.header).collect();
            if !headers.is_empty()
                && let Ok(frame) = crate::p2p::headers_frame(self.network.magic, &headers)
            {
                self.peers.broadcast(&frame, except);
            }
        }
    }

    /// The height of a known block (best chain or side branch), if known.
    pub fn block_height(&self, id: &[u8; 32]) -> Option<u32> {
        self.lock_inner().heights.get(id).copied()
    }

    /// The locator of the best chain, newest first: the last 10 heights one by
    /// one, then the gap doubles (2, 4, 8, ...), then height 0. At most 64 ids
    /// for any chain shorter than 2^54 blocks.
    pub fn locator(&self) -> Vec<[u8; 32]> {
        let inner = self.lock_inner();
        let mut heights = Vec::new();
        let mut h = inner.state.height();
        for _ in 0..10 {
            heights.push(h);
            if h == 0 {
                break;
            }
            h -= 1;
        }
        let mut step = 2u32;
        while h > 0 {
            heights.push(h);
            h = h.saturating_sub(step);
            step = step.saturating_mul(2);
        }
        if !heights.contains(&0) {
            heights.push(0);
        }
        heights.iter().map(|h| inner.state.id_at(*h)).collect()
    }

    /// Headers of the best chain after the first locator entry that is on it
    /// (the genesis block when none is), at most `max`.
    pub fn headers_after(&self, locator: &[[u8; 32]], max: usize) -> Vec<Header> {
        let inner = self.lock_inner();
        let start = locator_start(&inner, locator);
        let mut out = Vec::new();
        let mut h = start;
        while h <= inner.state.height() && out.len() < max {
            let id = inner.state.id_at(h);
            if let Some(block) = inner.blocks.get(&id) {
                out.push(block.header);
            }
            h += 1;
        }
        out
    }

    pub fn block_ids_after(&self, locator: &[[u8; 32]], max: usize) -> Vec<[u8; 32]> {
        let inner = self.lock_inner();
        let start = locator_start(&inner, locator);
        let mut out = Vec::new();
        let mut h = start;
        while h <= inner.state.height() && out.len() < max {
            out.push(inner.state.id_at(h));
            h += 1;
        }
        out
    }

    pub fn height_of(&self, id: &[u8; 32]) -> Option<u32> {
        self.lock_inner().heights.get(id).copied()
    }

    pub fn now(&self) -> u64 {
        now()
    }

    /// Stored blocks still waiting to be checked on the remote verifiers (`connect_deferred`).
    pub fn deferred_count(&self) -> usize {
        self.deferred.lock().expect("deferred").len()
    }

    /// Connects the stored blocks that `open` left for the remote verifiers, in order, through the normal path (their
    /// shares checked on the verifiers). A block that does not connect ends it: the peers' blocks decide from there.
    pub fn connect_deferred(&self) {
        let blocks = std::mem::take(&mut *self.deferred.lock().expect("deferred"));
        let n = blocks.len();
        for (i, b) in blocks.into_iter().enumerate() {
            let id = b.id();
            let t = std::time::Instant::now();
            match self.accept_block(b) {
                Ok(o) => trace_work(&format!(
                    "stored block {} ({} of {n}) checked again: {o:?} in {:.0} s",
                    short(&id),
                    i + 1,
                    t.elapsed().as_secs_f32()
                )),
                Err(e) => {
                    eprintln!("nb-node: stored block {} not connected again: {e}", short(&id));
                    break;
                }
            }
        }
        // The tip moved on: work again (the gate held it while blocks were deferred).
        self.push_job_to_miners();
    }

    /// The records held for the rounds the next blocks list: the tip's round (its parent's attempts) and the open round
    /// (the tip's own), for `rounds.dat`.
    pub fn held_rounds(&self) -> Vec<crate::roundsfile::Round> {
        let inner = self.lock_inner();
        if inner.state.height() == 0 {
            return Vec::new();
        }
        let (parent, tip) = (inner.state.tip().header.parent, inner.state.tip_id());
        [parent, tip].into_iter().map(|p| (p, inner.work.records(&p))).filter(|(_, r)| !r.is_empty()).collect()
    }

    /// Writes the held rounds to `rounds.dat` when they changed since the last write (by tip and count).
    pub fn save_rounds(&self) {
        let rounds = self.held_rounds();
        let mark = (rounds.first().map(|r| r.0), rounds.iter().map(|r| r.1.len()).sum::<usize>(), rounds.len());
        {
            let mut last = self.rounds_saved.lock().expect("rounds saved");
            if *last == Some(mark) {
                return;
            }
            *last = Some(mark);
        }
        crate::roundsfile::save(&self.data_dir, &rounds);
    }

    /// Reads `rounds.dat` back on start: the records of rounds that are still the tip's or the open one are held again,
    /// so the next block need not wait for a round to fill a second time. Returns how many were restored.
    pub fn restore_rounds(&self) -> usize {
        let rounds = crate::roundsfile::load(&self.data_dir);
        let mut inner = self.lock_inner();
        if inner.state.height() == 0 {
            return 0;
        }
        let current = [inner.state.tip().header.parent, inner.state.tip_id()];
        let params = inner.state.params.clone();
        let mut n = 0;
        for (parent, records) in rounds.into_iter().filter(|(p, _)| current.contains(p)) {
            n += inner.work.add_records(&params, parent, &records).len();
        }
        n
    }
}

#[test]
fn staging_only_sends_checked_cached_data_for_the_exact_tip() {
    use nb_chain::demo;
    use nb_work::frames::{FrameOut, ModelChannel, Taken, parse_frame};
    let mut network = crate::regtest();
    network.chain = demo::regtest_params_no_growth(network.chain.genesis_time);
    network.chain.share_ratio = [4, 2];
    network.chain.min_shares_from = Some(3);
    let mut state = ChainState::from_genesis(network.chain.clone(), network.genesis.clone()).unwrap();
    state.verify_pow = false;
    let dir = std::env::temp_dir().join(format!("nb-stage-{}-{}", std::process::id(), now()));
    std::fs::create_dir(&dir).unwrap();
    let node = Node::open(NodeConfig { network, data_dir: dir.clone(), verify_pow: false, ledger: false }).unwrap();
    let mut pending = vec![];
    for i in 0..4 {
        let spacing = if i == 0 { now().saturating_sub(1860 + state.tip_time()).max(1) } else { 600 };
        let (block, extra) = demo::mine(&state, 0, vec![], state.valid_shares(pending), spacing, 4);
        state.connect_block(&block).unwrap();
        node.accept_block(block).unwrap();
        pending = extra;
    }
    let tip = node.tip_id();
    let (parent, on) = {
        let inner = node.lock_inner();
        (inner.state.state_at(3).unwrap(), inner.state.tip_state())
    };
    let have = Have { model: Some(parent.weights_id), bind: Some(parent.bind.root) };
    assert!(node.stage_verified_tip(tip, have).is_none());
    *node.committing.lock().unwrap() = Some((tip, Arc::new(std::sync::atomic::AtomicBool::new(false))));
    assert!(node.stage_verified_tip(tip, have).is_none());
    node.frames_cache.prepare(&parent);
    assert!(node.stage_verified_tip(tip, Have::default()).is_none());
    assert!(node.stage_verified_tip([0; 32], have).is_none());
    assert!(node.stage_verified_tip(tip, Have { model: Some([2; 32]), bind: None }).is_none());
    let result = node.stage_verified_tip(tip, have);
    if std::env::var("NB_STAGE_VERIFIED_TIP").as_deref() == Ok("1") {
        let (parts, after) = result.unwrap();
        assert_eq!(*parts[0], nb_work::frame(nb_work::MSG_STOP, &[]));
        assert_eq!(after.model, Some(on.weights_id));
        assert_eq!(after.bind, Some(on.bind.root));
        let mut receiver = ModelChannel::default();
        receiver.add_model(parent.weights_id, parent.model.clone());
        for part in &parts[1..] {
            let mut data = part.as_slice();
            while !data.is_empty() {
                let FrameOut::Message { msg_type, payload, consumed } = parse_frame(data).unwrap() else {
                    panic!("incomplete frame")
                };
                assert!(ModelChannel::carries(msg_type));
                assert!(!matches!(receiver.take(msg_type, payload).unwrap(), Taken::DeltaUnusable { .. }));
                data = &data[consumed..];
            }
        }
        assert!(receiver.model(&on.weights_id).is_some());
        assert!(receiver.sum(&on.bind.root).is_some());
        assert!(node.stage_verified_tip(tip, after).is_none());
    } else {
        assert!(result.is_none());
    }
    // Hold the commitment pending for one dispatch. Simulate a miner that
    // already received the parent, then let the real worker finish the job.
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};
    node.set_miner_lock(demo::MINER_LOCK);
    node.accept_peer_shares(state.tip().header.parent, &pending, None, None).unwrap();
    let min = node.min_shares_next(now()).kmin;
    assert!(min > 0 && node.round_held() >= min);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let writer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let mut reader = listener.accept().unwrap().0;
    reader.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
    let session = node.register_miner(Arc::new(std::sync::Mutex::new(writer)));
    node.miners.push_shared(1, None, None, |_, _| Some((vec![], have)), || true).unwrap();
    node.push_job_to_miners();
    let mut receiver = ModelChannel::default();
    receiver.add_model(parent.weights_id, parent.model.clone());
    let mut read_frame = || {
        let mut len = [0; 4];
        reader.read_exact(&mut len).unwrap();
        let mut bytes = vec![0; u32::from_le_bytes(len) as usize];
        reader.read_exact(&mut bytes).unwrap();
        bytes
    };
    assert_eq!(read_frame(), vec![nb_work::MSG_STOP]);
    let enabled = std::env::var("NB_STAGE_VERIFIED_TIP").as_deref() == Ok("1");
    if enabled {
        while receiver.model(&on.weights_id).is_none() || receiver.sum(&on.bind.root).is_none() {
            let msg = read_frame();
            assert!(ModelChannel::carries(msg[0]));
            receiver.take(msg[0], &msg[1..]).unwrap();
        }
    }
    *node.committing.lock().unwrap() = None;
    node.push_job_to_miners();
    assert_eq!(read_frame(), vec![nb_work::MSG_STOP]);
    loop {
        let msg = read_frame();
        if !enabled && ModelChannel::carries(msg[0]) {
            receiver.take(msg[0], &msg[1..]).unwrap();
            continue;
        }
        assert_eq!(msg[0], nb_work::MSG_JOB);
        let job = nb_work::frames::Job::decode(&msg[1..]).unwrap();
        assert_eq!(job.parent, tip);
        assert!(node.job_summary(job.id).unwrap().2 >= min);
        assert!(receiver.model(&job.weights_id).is_some());
        assert!(receiver.sum(&job.bind_root).is_some());
        break;
    }
    node.unregister_miner(session);
    drop(node);
    std::fs::remove_dir_all(dir).unwrap();
}
