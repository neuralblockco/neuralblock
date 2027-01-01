// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! The chain state at the start of the node: read from the checkpoint snapshot of the data directory when that file
//! fits the stored chain, replayed from the genesis block otherwise.
//!
//! The file is `state.dat`, written by `ChainState::write_snapshot` whenever the tip reaches a checkpoint height (every
//! 12 blocks), so a start replays at most 11 blocks plus any reorganised ones. Nothing
//! depends on it: without the file, with a damaged one, or when a block stored after it does not connect on it, the
//! node replays its whole chain. A snapshot holds two checkpoint pairs of full models (about 4.8 GB at S6); it is
//! taken under the node lock (models shared, the rest copied), then streamed to a temporary file and renamed with the
//! lock released.

use std::fs;
use std::io::{BufReader, BufWriter};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use nb_chain::Block;
use nb_chain::params::{ChainParams, MAX_REORG};
use nb_chain::state::ChainState;
use nb_store::BlockStore;

use crate::node::{Node, NodeError};

const STATE_FILE: &str = "state.dat";
/// The state file of the checkpoint before, kept when a newer one is written. A reorganisation removes at most
/// `MAX_REORG` (12) blocks, so it never goes below the previous checkpoint: when it replaces the block of `state.dat`,
/// the next start loads `state.prev.dat` instead of replaying the chain from genesis.
const PREV_FILE: &str = "state.prev.dat";
/// An older state file, at least `MAX_DEEP_REORG` blocks below the newest: a rewind below both newer files (an
/// `invalidateblock` or a deep reorganisation) loads it instead of replaying from genesis (testnet: a rewind to 756 left
/// both files at 780 and 792, on the abandoned branch).
const DEEP_FILE: &str = "state.deep.dat";
/// The deep file before the last one: between them there is always a file at least `MAX_DEEP_REORG` below the tip.
const DEEP2_FILE: &str = "state.deep2.dat";
/// The state files, newest first.
const STATE_FILES: [&str; 4] = [STATE_FILE, PREV_FILE, DEEP_FILE, DEEP2_FILE];
/// One write at a time, as two would share the temporary file; holds the order number of the last snapshot written.
static WRITING: Mutex<u64> = Mutex::new(0);
/// Order numbers of snapshots, taken under the node lock: a write of a snapshot older than the last one written is
/// dropped (a slow write finishing after a newer one), whatever the heights (after a rewind the newer snapshot is lower).
static SNAPSHOT_ORDER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The order number of a snapshot taken now (under the node lock).
pub(crate) fn snapshot_order() -> u64 {
    SNAPSHOT_ORDER.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
}

/// The height the state file `name` of `dir` names, when there is one.
fn file_height(dir: &Path, name: &str) -> Option<u32> {
    let f = fs::File::open(dir.join(name)).ok()?;
    ChainState::snapshot_height(&mut BufReader::new(f))
}

/// The state of `chain` (from genesis to the file's height) read from the state file `name` of `dir`.
fn read_file(params: &ChainParams, chain: &[Block], dir: &Path, name: &str) -> Result<ChainState, String> {
    let f = fs::File::open(dir.join(name)).map_err(|e| e.to_string())?;
    ChainState::read_snapshot(params.clone(), chain.to_vec(), &mut BufReader::with_capacity(1 << 20, f))
}

/// How the state of a start was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Start {
    /// Height of the state file that was used; `None` when the chain was replayed from the genesis block.
    pub loaded: Option<u32>,
    /// Blocks that were checked again.
    pub replayed: u32,
}

/// A ledger node's installed sync weights (height, sync encoding): installed again when the replay reaches that
/// height on a state connected below the sync point.
type SyncInstall = Option<(u32, std::fs::File)>;

fn try_install(state: &mut ChainState, install: &SyncInstall) {
    let Some((h, bytes)) = install else { return };
    let tip = state.tip_state();
    if state.height() != *h || !tip.assumed {
        return;
    }
    let profile = tip.model.profile().clone();
    use std::io::{Seek, SeekFrom};
    let mut file = bytes;
    if file.seek(SeekFrom::Start(4)).is_err() {
        return;
    }
    if let Some(w) = nb_chain::ledger::read_weights(&profile, std::io::BufReader::new(file)) {
        let _ = state.install_sync_weights(w);
    }
}

fn connect_from(state: &mut ChainState, chain: &[Block], install: &SyncInstall) -> Result<(), NodeError> {
    try_install(state, install);
    for block in &chain[state.height() as usize + 1..] {
        state.connect_block(block).map_err(|e| NodeError::Connect(e.to_string()))?;
        try_install(state, install);
    }
    Ok(())
}

/// The state of the best chain `chain`, whose first block is the genesis block.
pub(crate) fn open_state(
    params: &ChainParams,
    chain: &[Block],
    dir: &Path,
    verify_pow: bool,
) -> Result<(ChainState, Start), NodeError> {
    // The genesis block and the parameters are checked on every path. A ledger node replays its stored blocks without
    // checking their winning attempts again (it checked them when it accepted them, and the chunks they need come from
    // peers it does not have yet); the model and every other rule are still checked.
    let replay_pow = verify_pow && params.ledger.is_none();
    let install = if params.ledger.is_some() { crate::sync::read_sync_weights(dir) } else { None };
    let mut replayed =
        ChainState::from_genesis(params.clone(), chain[0].clone()).map_err(|e| NodeError::Connect(e.to_string()))?;
    replayed.verify_pow = replay_pow;
    // Checkpoints older than the two in memory are kept as files, so a fork up to MAX_DEEP_REORG below the tip can be
    // rebuilt (the node rules, deep-history checkpoints).
    let checkpoints = dir.join("checkpoints");
    replayed.set_checkpoint_dir(checkpoints.clone());
    // The newest state file that fits the chain (the previous one after a reorganisation replaced the newest's block).
    for name in STATE_FILES {
        if let Some(height) = file_height(dir, name)
            && (height as usize) < chain.len()
            && let Ok(mut state) = read_file(params, &chain[..=height as usize], dir, name)
        {
            state.verify_pow = replay_pow;
            state.set_checkpoint_dir(checkpoints.clone());
            // A stored block that does not connect on the state of the file: the file is left aside and the chain
            // replayed, which also tells whether the stored chain itself is at fault.
            if connect_from(&mut state, chain, &install).is_ok() {
                state.verify_pow = verify_pow;
                let replayed = state.height() - height;
                return Ok((state, Start { loaded: Some(height), replayed }));
            }
        }
    }
    connect_from(&mut replayed, chain, &install)?;
    replayed.verify_pow = verify_pow;
    let height = replayed.height();
    Ok((replayed, Start { loaded: None, replayed: height }))
}

/// `open_state` without the replay of the stored blocks above the newest state file that fits the chain: the state of
/// that file and its height. A node whose replays run on remote verifiers checks those blocks once they have attached
/// (`Node::connect_deferred`): opened here they ran on the CPU, before any verifier could attach (hours for a few
/// blocks of full rounds). Without a fitting file, `open_state`.
pub(crate) fn open_state_deferred(
    params: &ChainParams,
    chain: &[Block],
    dir: &Path,
    verify_pow: bool,
) -> Result<(ChainState, Start), NodeError> {
    for name in STATE_FILES {
        if let Some(height) = file_height(dir, name)
            && (height as usize) < chain.len()
            && let Ok(mut state) = read_file(params, &chain[..=height as usize], dir, name)
        {
            state.verify_pow = verify_pow;
            state.set_checkpoint_dir(dir.join("checkpoints"));
            return Ok((state, Start { loaded: Some(height), replayed: 0 }));
        }
    }
    open_state(params, chain, dir, verify_pow)
}

/// The best chain of a store whose index is missing or damaged, with its state; the index is written for it.
///
/// The store offers its tips by decreasing work and the rules of the running node decide:
/// - a chain counts only when every block of it connects, as a replay tells;
/// - the state file names the last tip this node is known to have been on. The node was on the valid chain with the
///   most work among those that hold that block, and another chain replaces it only with strictly more work and by
///   removing at most `MAX_REORG` blocks;
/// - without a state file that fits a stored chain there is no such tip: the valid chain with the most work.
pub(crate) fn choose_chain(
    params: &ChainParams,
    store: &mut BlockStore,
    genesis: &Block,
    dir: &Path,
    verify_pow: bool,
) -> Result<(ChainState, Start), NodeError> {
    let genesis_id = genesis.id();
    let mut chains = Vec::new();
    for (tip, work) in store.candidate_tips()? {
        let ids = store.chain_to(&tip)?;
        if ids[0] == genesis_id {
            chains.push((ids, work));
        }
    }
    if chains.is_empty() {
        return Err(NodeError::Store("the store belongs to a different genesis".into()));
    }
    let blocks_of = |ids: &[[u8; 32]]| -> Vec<Block> {
        // the store reads blocks from its log on demand (an owned block)
        ids.iter().map(|id| store.block(id).expect("an id of the log")).collect()
    };
    // The height and the id of the block the state file names, when the file fits a stored chain.
    let trusted = STATE_FILES.iter().find_map(|name| {
        let height = file_height(dir, name)? as usize;
        chains.iter().filter(|(ids, _)| ids.len() > height).find_map(|(ids, _)| {
            read_file(params, &blocks_of(&ids[..=height]), dir, name).ok()?;
            Some((height, ids[height]))
        })
    });
    let on_trusted = |ids: &[[u8; 32]]| trusted.is_none_or(|(height, id)| ids.get(height) == Some(&id));
    let replay = |ids: &[[u8; 32]]| open_state(params, &blocks_of(ids), dir, verify_pow);

    let mut refused = None;
    let mut chosen = None;
    for (at, (ids, _)) in chains.iter().enumerate().filter(|(_, (ids, _))| on_trusted(ids)) {
        match replay(ids) {
            Ok(opened) => {
                chosen = Some((at, opened));
                break;
            }
            Err(e) => refused = Some(e),
        }
    }
    // The chains that leave the chain of the state file, or every other chain when none connects on that block.
    let base = chosen.as_ref().map(|(at, _)| chains[*at].clone());
    for (at, (ids, work)) in chains.iter().enumerate().filter(|(_, (ids, _))| !on_trusted(ids)) {
        if let Some((base_ids, base_work)) = &base {
            let common = ids.iter().zip(base_ids).take_while(|(a, b)| a == b).count();
            if work <= base_work || base_ids.len() - common > MAX_REORG as usize {
                continue;
            }
        }
        match replay(ids) {
            Ok(opened) => {
                chosen = Some((at, opened));
                break;
            }
            Err(e) => refused = Some(e),
        }
    }
    let (at, opened) = chosen.ok_or_else(|| refused.expect("a chain was replayed"))?;
    let tip = *chains[at].0.last().expect("a chain has its genesis block");
    store.set_chain(&tip)?;
    Ok(opened)
}

impl Node {
    /// How the state of this run was obtained.
    pub fn start(&self) -> Start {
        self.start
    }
}

/// Writes the state file when the tip is a checkpoint height: a temporary file that is synced, then renamed over the
/// old one, so a crash leaves either the old file or the new one. A failure is ignored: the next start replays more
/// blocks.
pub(crate) fn write_state(dir: &Path, state: &ChainState) {
    if !state.at_checkpoint() {
        return;
    }
    if let Ok(snap) = state.snapshot() {
        write_snapshot_file(dir, &snap, snapshot_order());
    }
}

/// Writes a snapshot at the current tip, checkpoint height or not (save-on-shutdown): the next start loads the tip
/// directly and replays nothing. The write rotates the previous checkpoint-aligned snapshot to `state.prev.dat`, so
/// if this tip snapshot ever fails to load the start falls back to it (at most one checkpoint interval of replay).
pub(crate) fn write_state_tip(dir: &Path, state: &ChainState) {
    if let Ok(snap) = state.snapshot_tip() {
        write_snapshot_file(dir, &snap, snapshot_order());
    }
}

/// Writes a taken snapshot (order number `order`, from `snapshot_order` when it was taken) as the state file. One write
/// at a time; a snapshot taken before the last one written is dropped. The files rotate: the newest is `state.dat`, the
/// one it replaces `state.prev.dat`, and `state.deep.dat` keeps one at least `MAX_DEEP_REORG` blocks below. Files at or
/// above the new height belong to a branch the node left (the snapshot is of its tip) and are replaced, not kept.
pub(crate) fn write_snapshot_file(dir: &Path, snap: &nb_chain::state::Snapshot, order: u64) {
    let mut last = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    if order < *last {
        return;
    }
    let tmp = dir.join("state.dat.tmp");
    let written = fs::File::create(&tmp).map_err(|e| e.to_string()).and_then(|f| {
        let mut w = BufWriter::with_capacity(1 << 20, f);
        snap.write(&mut w)?;
        let f = w.into_inner().map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())
    });
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
        return;
    }
    let h = snap.height();
    // Files at or above the new height are of a branch the node left: removed.
    for name in STATE_FILES {
        if file_height(dir, name).is_some_and(|x| x >= h) {
            let _ = fs::remove_file(dir.join(name));
        }
    }
    // The previous file is about to be replaced: kept as the deep one when that is missing or more than twice
    // `MAX_DEEP_REORG` old (the deep one before goes to `state.deep2.dat`), so some file stays at least
    // `MAX_DEEP_REORG` below the tip whatever the rewind.
    if file_height(dir, PREV_FILE).is_some() && file_height(dir, STATE_FILE).is_some() {
        let stale = h.saturating_sub(2 * nb_chain::params::MAX_DEEP_REORG);
        if file_height(dir, DEEP_FILE).is_none_or(|d| d < stale) {
            if file_height(dir, DEEP_FILE).is_some() {
                let _ = fs::rename(dir.join(DEEP_FILE), dir.join(DEEP2_FILE));
            }
            let _ = fs::rename(dir.join(PREV_FILE), dir.join(DEEP_FILE));
        }
    }
    if file_height(dir, STATE_FILE).is_some() {
        let _ = fs::rename(dir.join(STATE_FILE), dir.join(PREV_FILE));
    }
    let _ = fs::rename(&tmp, dir.join(STATE_FILE));
    *last = order;
    #[cfg(unix)]
    if let Ok(d) = fs::File::open(dir) {
        let _ = d.sync_all();
    }
}

// One background snapshot at most, including jobs waiting on the file lock.
// The normal synchronous path provides backpressure if storage falls behind.
static SNAPSHOT_BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct SnapshotSlot;
impl SnapshotSlot {
    fn acquire() -> Option<Self> {
        SNAPSHOT_BUSY.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).ok().map(|_| Self)
    }
}
impl Drop for SnapshotSlot {
    fn drop(&mut self) {
        SNAPSHOT_BUSY.store(false, Ordering::Release);
    }
}

#[test]
fn snapshot_slot_is_exclusive_and_reusable() {
    let first = SnapshotSlot::acquire().unwrap();
    assert!(SnapshotSlot::acquire().is_none());
    drop(first);
    assert!(SnapshotSlot::acquire().is_some());
}

/// Writes the state file when the block just connected at `height` is a checkpoint and is still the tip (a block that
/// connected in between moves the next write to the next checkpoint). The snapshot is taken under the node lock, so the
/// file holds exactly the checkpoint's state, and written after the lock is released. Only normal catch-up writes may run in the background.
/// `always` is kept for the callers after a reorganisation; the height rule decides.
pub(crate) fn save_state(node: &Node, height: u32, always: bool) {
    if height == 0 || !height.is_multiple_of(node.network.chain.checkpoint_every) {
        return;
    }
    // The snapshot is taken under the node lock (moments: models are shared, the rest copied) and written after it
    // is released: the multi-gigabyte write no longer holds RPC, peers, shares and job pushes.
    let (dir, snap) = {
        let inner = node.lock_inner();
        if inner.state.height() != height {
            return;
        }
        (inner.store.dir().to_path_buf(), inner.state.snapshot().map(|s| (s, snapshot_order())))
    };
    if let Ok((snap, order)) = snap {
        if !always
            && std::env::var("NB_BACKGROUND_CHECKPOINT").as_deref() == Ok("1")
            && node.peers.best_peer_height().saturating_sub(height) > 5
            && let Some(slot) = SnapshotSlot::acquire()
        {
            // Order was assigned under the chain lock. WRITING also serializes
            // shutdown and reorg saves and drops any superseded snapshot.
            crate::mem::on_worker(
                "snapshot",
                Box::new(move || {
                    let _slot = slot;
                    write_snapshot_file(&dir, &snap, order);
                }),
            );
        } else {
            write_snapshot_file(&dir, &snap, order);
        }
    }
}

/// Set by the handler of the stop signals.
#[cfg(unix)]
static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// On Unix, a stop asked with SIGTERM or SIGINT ends the process once no block is being connected, after writing a
/// snapshot at the current tip (checkpoint height or not, `write_state_tip`), so the next start loads the tip and
/// replays nothing (2026-12-27). The handler only sets a flag; a thread reads it, takes the node lock, which keeps any
/// later block out, and ends the process. A stop that cannot take the lock (a stuck check) or a SIGKILL skips the
/// save, and the start then replays from the last periodic checkpoint as before.
#[cfg(unix)]
pub(crate) fn save_on_stop(node: &Node) {
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    extern "C" fn on_stop(_signal: i32) {
        STOP.store(true, Ordering::SeqCst);
    }
    unsafe extern "C" {
        fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
    }
    // SAFETY: `signal` is the C library call of that name; `on_stop` has the type of a signal handler and does
    // one atomic store, which a handler may do.
    unsafe {
        signal(SIGTERM, on_stop);
        signal(SIGINT, on_stop);
    }
    let node = node.clone();
    std::thread::spawn(move || {
        while !STOP.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        // Anchors: the outbound peers of this run, block-only first, dialled first at the next start.
        let anchors: Vec<std::net::SocketAddr> = node.peers.outbound().into_iter().map(|(addr, _)| addr).collect();
        node.address_book().save_anchors(&anchors);
        let inner = node.lock_inner();
        // A periodic write can still be running even between checkpoint heights.
        // It owns its data and never needs the chain lock.
        while SNAPSHOT_BUSY.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        write_state_tip(inner.store.dir(), &inner.state);
        std::process::exit(0);
    });
}

#[cfg(not(unix))]
pub(crate) fn save_on_stop(_node: &Node) {}
