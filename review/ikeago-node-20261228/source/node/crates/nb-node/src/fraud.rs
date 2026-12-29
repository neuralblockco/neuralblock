//! Compact fraud proofs (the node rules): evidence kind 5, "block X's own winning attempt fails", that any node can
//! check for any block of its chain, however old, without trusting the sender.
//!
//! A full node that finds a block whose winning attempt fails keeps a **bundle** while it still holds the parent's
//! state: the weights of `M(P)` (sync encoding), the shape (stacked flag, lane count) and the Merkle proofs of the
//! chunks of `Σ*(P)` the attempt read. It announces kind 5 (37 bytes, like kinds 1-4) and serves the bundle in 1 MiB
//! pieces (`getfraud` / `fraud`). A node that holds block X downloads it and checks every part against its own chain:
//! the weights against tag 1 of the grandparent `PP` (which commits `M(P)`), each chunk proof against tag 2 of `PP`
//! (which commits `Σ*(P)`), then replays the attempt. A failing attempt rejects X and its descendants; a passing one,
//! or a bundle that does not match the chain, bans the sender. Ledger nodes need it for blocks below their sync point,
//! whose states hold no weights.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use nb_block::Target;
use nb_chain::Block;
use nb_chain::model::BlockState;
use nb_pow::neuralhash::bind::{BIND_CHUNK, BoundSum, verify_proof};

use std::path::Path;

use crate::evidence::Verdict;
use crate::node::Node;
use crate::p2p::encode_message;

pub const CMD_GETFRAUD: &str = "getfraud";
pub const CMD_FRAUD: &str = "fraud";
const PIECE: usize = 1 << 20;
/// Failing blocks a full node can still make a bundle for (each pins its parent's state while it is kept).
const KEEP: usize = 2;
/// Encoded bundles kept (each about one state's weights).
const KEEP_ENCODED: usize = 2;
/// A bundle is encoded only when a `getfraud` asks for it, and at most one per this interval (node policy): a block
/// that fails its attempt costs its sender nothing, so it must not buy an encoding of the weights either.
pub const BUILD_EVERY: std::time::Duration = std::time::Duration::from_secs(30);
/// Pieces in flight per download.
const IN_FLIGHT: u32 = 4;
/// A download that receives no piece for this long moves to the next peer that announced the block (node policy).
pub const FRAUD_STALL: std::time::Duration = std::time::Duration::from_secs(60);

#[derive(Default)]
pub struct FraudBook {
    /// A full node's failing blocks whose bundle it can make: the block, its height and its parent's state, oldest
    /// first (at most `KEEP`). Nothing is encoded until a peer asks.
    pub pending: VecDeque<(Block, u32, Arc<BlockState>)>,
    /// Encoded bundles, by block id, oldest first (at most `KEEP_ENCODED`).
    pub bundles: VecDeque<([u8; 32], Arc<Vec<u8>>)>,
    /// When the last bundle was encoded (`BUILD_EVERY`).
    pub last_build: Option<std::time::Instant>,
    /// Downloads in progress, by block id.
    pub fetches: HashMap<[u8; 32], Fetch>,
}

pub struct Fetch {
    /// The session the pieces are asked from: one of `announcers`.
    pub from: u64,
    pub n: Option<u32>,
    pub pieces: Vec<Option<Vec<u8>>>,
    pub asked: u32,
    /// Every session that announced kind 5 about the block, in order.
    pub announcers: Vec<u64>,
    /// The start of the download from `from`, or its last piece.
    pub progress: std::time::Instant,
}

impl Fetch {
    fn new(from: u64, announcers: Vec<u64>) -> Fetch {
        Fetch { from, n: None, pieces: Vec::new(), asked: 1, announcers, progress: std::time::Instant::now() }
    }
}

/// What a `fraud` piece leads to.
pub enum Step {
    /// Requests to send to the serving session.
    More(Vec<Vec<u8>>),
    /// The bundle is complete and checked.
    Done([u8; 32], Verdict),
    Ignore,
}

/// The bundle of block `block`'s failing attempt, from the parent's full state `st_p` at `height` (the block's height):
/// `stacked (u8) ‖ lanes (u16) ‖ LE32 weights length ‖ weights ‖ LE16 count ‖ (LE32 length ‖ proof)*`.
pub fn bundle(params: &nb_chain::ChainParams, block: &Block, height: u32, st_p: &BlockState) -> Vec<u8> {
    let lane = block.header.lane as usize;
    let key = block.header.attempt_key();
    let level = params.verify_bind(height);
    let mut used = Vec::new();
    if level > 0 && st_p.bind.leaves > 0 {
        let ds = params.dataset(st_p.stacked, st_p.lanes(), lane, height).clone();
        let mut fetch = |c: u64| {
            used.push(c);
            st_p.bsum.chunk_bytes(c)
        };
        let _ = st_p.model.attempt_fetch(&ds, &key, lane, level, st_p.bind.leaves, &mut fetch);
    }
    used.sort_unstable();
    used.dedup();
    let weights = nb_chain::ledger::encode_weights(&st_p.model.weights_only());
    let mut out = vec![st_p.stacked as u8];
    out.extend_from_slice(&(st_p.lanes() as u16).to_le_bytes());
    out.extend_from_slice(&(weights.len() as u32).to_le_bytes());
    out.extend_from_slice(&weights);
    let proofs: Vec<Vec<u8>> = used.iter().filter_map(|c| st_p.bsum.proof(*c)).collect();
    out.extend_from_slice(&(proofs.len() as u16).to_le_bytes());
    for p in proofs {
        out.extend_from_slice(&(p.len() as u32).to_le_bytes());
        out.extend_from_slice(&p);
    }
    out
}

/// The parts of a bundle.
struct Parts {
    stacked: bool,
    lanes: usize,
    weights: Vec<u8>,
    proofs: Vec<Vec<u8>>,
}

fn parse(b: &[u8]) -> Option<Parts> {
    let stacked = match *b.first()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let lanes = u16::from_le_bytes(b.get(1..3)?.try_into().ok()?) as usize;
    let wl = u32::from_le_bytes(b.get(3..7)?.try_into().ok()?) as usize;
    let weights = b.get(7..7 + wl)?.to_vec();
    let mut at = 7 + wl;
    let count = u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?) as usize;
    at += 2;
    let mut proofs = Vec::with_capacity(count);
    for _ in 0..count {
        let len = u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize;
        proofs.push(b.get(at + 4..at + 4 + len)?.to_vec());
        at += 4 + len;
    }
    (at == b.len() && lanes >= 1).then_some(Parts { stacked, lanes, weights, proofs })
}

fn getfraud(magic: [u8; 4], block: &[u8; 32], piece: u32) -> Option<Vec<u8>> {
    let mut p = block.to_vec();
    p.extend_from_slice(&piece.to_le_bytes());
    encode_message(magic, CMD_GETFRAUD, &p).ok()
}

impl Node {
    /// A full node keeps what the bundle of a block whose winning attempt failed needs (the block and its parent's
    /// state `st_p`); the bundle itself is encoded when a peer asks for it (`serve_getfraud`).
    pub(crate) fn keep_fraud(&self, block: &Block, height: u32, st_p: Arc<BlockState>) {
        if self.is_ledger() || st_p.assumed {
            return;
        }
        let id = block.id();
        let mut book = self.fraud.lock().expect("fraud lock");
        book.pending.retain(|(b, _, _)| b.id() != id);
        book.pending.push_back((block.clone(), height, st_p));
        while book.pending.len() > KEEP {
            book.pending.pop_front();
        }
    }

    /// The encoded bundle of block `id`: kept, or encoded now from a kept failing block when the last encoding is at
    /// least `BUILD_EVERY` old (else `None`: the asker's download stalls and asks again).
    fn bundle_of(&self, id: &[u8; 32]) -> Option<Arc<Vec<u8>>> {
        let (block, height, st_p) = {
            let mut book = self.fraud.lock().expect("fraud lock");
            if let Some((_, b)) = book.bundles.iter().find(|(b, _)| b == id) {
                return Some(b.clone());
            }
            let (block, height, st_p) = book.pending.iter().find(|(b, _, _)| b.id() == *id)?.clone();
            if book.last_build.is_some_and(|t| t.elapsed() < BUILD_EVERY) {
                return None;
            }
            book.last_build = Some(std::time::Instant::now());
            (block, height, st_p)
        };
        let b = Arc::new(bundle(&self.network.chain, &block, height, &st_p));
        let mut book = self.fraud.lock().expect("fraud lock");
        book.bundles.retain(|(x, _)| x != id);
        book.bundles.push_back((*id, b.clone()));
        while book.bundles.len() > KEEP_ENCODED {
            book.bundles.pop_front();
        }
        Some(b)
    }

    /// Kind-5 evidence about `block` from session `from`: starts its download when this node holds the block. The
    /// first request to send, if any.
    pub fn fraud_begin(&self, block: [u8; 32], from: u64) -> Option<Vec<u8>> {
        if !self.lock_inner().blocks.contains_key(&block)
            || self.evidence.lock().expect("evidence lock").invalid.contains(&block)
        {
            return None;
        }
        let mut book = self.fraud.lock().expect("fraud lock");
        if let Some(f) = book.fetches.get_mut(&block) {
            if !f.announcers.contains(&from) {
                f.announcers.push(from);
            }
            // A download that stalled moves to this announcer, which is there to be asked.
            if f.from == from || f.progress.elapsed() < FRAUD_STALL {
                return None;
            }
            let announcers = std::mem::take(&mut f.announcers);
            *f = Fetch::new(from, announcers);
            return getfraud(self.network.magic, &block, 0);
        }
        book.fetches.insert(block, Fetch::new(from, vec![from]));
        getfraud(self.network.magic, &block, 0)
    }

    /// Moves every download that received no piece for `FRAUD_STALL` to the next peer that announced its block (the
    /// request goes out here); a download with no other announcer asks its peer again.
    pub fn fraud_tick(&self) {
        let mut asks: Vec<(u64, Vec<u8>)> = Vec::new();
        {
            let mut book = self.fraud.lock().expect("fraud lock");
            for (block, f) in book.fetches.iter_mut() {
                if f.progress.elapsed() < FRAUD_STALL {
                    continue;
                }
                let at = f.announcers.iter().position(|a| *a == f.from).map_or(0, |i| i + 1);
                let next = f.announcers.get(at).or(f.announcers.first()).copied().unwrap_or(f.from);
                let announcers = std::mem::take(&mut f.announcers);
                *f = Fetch::new(next, announcers);
                if let Some(frame) = getfraud(self.network.magic, block, 0) {
                    asks.push((next, frame));
                }
            }
        }
        for (to, frame) in asks {
            self.peers.send_to(&[to], &frame);
        }
    }

    /// Drops session `from` as a source of block `id`'s bundle (it sent a piece that does not fit); the download goes
    /// on from the next announcer, or ends when none is left.
    fn drop_source(&self, book: &mut FraudBook, id: &[u8; 32], from: u64) {
        let Some(f) = book.fetches.get_mut(id) else { return };
        f.announcers.retain(|a| *a != from);
        let Some(&next) = f.announcers.first() else {
            book.fetches.remove(id);
            return;
        };
        let announcers = std::mem::take(&mut f.announcers);
        *f = Fetch::new(next, announcers);
        if let Some(frame) = getfraud(self.network.magic, id, 0) {
            self.peers.send_to(&[next], &frame);
        }
    }

    /// The `fraud` piece answering a `getfraud` (`id (32) ‖ LE32 piece`), when this node keeps that bundle.
    pub fn serve_getfraud(&self, p: &[u8]) -> Option<Vec<u8>> {
        if p.len() != 36 {
            return None;
        }
        let id: [u8; 32] = p[..32].try_into().ok()?;
        let piece = u32::from_le_bytes(p[32..36].try_into().ok()?) as usize;
        let bundle = self.bundle_of(&id)?;
        let n = bundle.len().div_ceil(PIECE) as u32;
        let data = bundle.get(piece * PIECE..((piece + 1) * PIECE).min(bundle.len()))?;
        let mut out = p.to_vec();
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(data);
        encode_message(self.network.magic, CMD_FRAUD, &out).ok()
    }

    /// A `fraud` piece (`id ‖ LE32 piece ‖ LE32 n ‖ data`) from session `from`.
    pub fn take_fraud(&self, p: &[u8], from: u64) -> Step {
        if p.len() < 40 {
            return Step::Ignore;
        }
        let id: [u8; 32] = p[..32].try_into().expect("32 bytes");
        let piece = u32::from_le_bytes(p[32..36].try_into().expect("4 bytes"));
        let n = u32::from_le_bytes(p[36..40].try_into().expect("4 bytes"));
        // The largest bundle of this network: the biggest model's weights plus the proofs (a cap on what is buffered).
        let cap = (self.max_weights_bytes() + 64 * (BIND_CHUNK * 4 + 1_024)).div_ceil(PIECE) as u32 + 1;
        let mut book = self.fraud.lock().expect("fraud lock");
        let Some(f) = book.fetches.get_mut(&id) else { return Step::Ignore };
        // A piece from another session than the one asked is ignored: it ends nothing.
        if f.from != from {
            return Step::Ignore;
        }
        if n == 0 || n > cap || f.n.is_some_and(|m| m != n) || piece >= n {
            self.drop_source(&mut book, &id, from);
            return Step::Ignore;
        }
        f.progress = std::time::Instant::now();
        if f.n.is_none() {
            f.n = Some(n);
            f.pieces = vec![None; n as usize];
        }
        f.pieces[piece as usize] = Some(p[40..].to_vec());
        if f.pieces.iter().any(Option::is_none) {
            let mut frames = Vec::new();
            while f.asked < n && f.asked - (f.pieces.iter().filter(|x| x.is_some()).count() as u32) < IN_FLIGHT {
                if let Some(fr) = getfraud(self.network.magic, &id, f.asked) {
                    frames.push(fr);
                }
                f.asked += 1;
            }
            return Step::More(frames);
        }
        let bytes: Vec<u8> = f.pieces.iter().flat_map(|x| x.clone().expect("complete")).collect();
        book.fetches.remove(&id);
        drop(book);
        Step::Done(id, self.check_fraud(&id, &bytes))
    }

    /// A block shown invalid too deep in the best chain to cut back below (the node must resync).
    pub fn deep_invalid(&self) -> Option<[u8; 32]> {
        self.evidence.lock().expect("evidence lock").deep_invalid
    }

    /// The largest weights encoding a state of this network can have.
    fn max_weights_bytes(&self) -> usize {
        let c = &self.network.chain;
        std::iter::once(&c.profile_base)
            .chain(c.profiles_stacked.iter())
            .map(|p| 4 + p.tensors().iter().map(|t| 4 + 3 * t.len()).sum::<usize>())
            .max()
            .unwrap_or(0)
    }

    /// Checks a bundle against this node's own chain: `Holds` when block `id`'s winning attempt fails, `False` when the
    /// bundle does not match the chain or the attempt passes, `Unknown` when the block cannot be placed.
    pub fn check_fraud(&self, id: &[u8; 32], bytes: &[u8]) -> Verdict {
        let params = self.network.chain.clone();
        let (x, h, pp, h_pp) = {
            let inner = self.lock_inner();
            let Some(x) = inner.blocks.get(id).cloned() else { return Verdict::Unknown };
            let Some(&h) = inner.heights.get(id) else { return Verdict::Unknown };
            let Some(p) = inner.blocks.get(&x.header.parent) else { return Verdict::Unknown };
            let Some(pp) = inner.blocks.get(&p.header.parent).cloned() else { return Verdict::Unknown };
            if h < 2 {
                return Verdict::Unknown;
            }
            (x, h, pp, h - 2)
        };
        let w = pp.txs.first().and_then(|cb| cb.inputs.first()).map(|i| &i.witness[..]).unwrap_or(&[]);
        let Some((tag1, tag2, _)) = nb_chain::ledger::parse_commitment(w, h_pp, params.verify_bind(h_pp + 2) >= 1)
        else {
            return Verdict::Unknown;
        };
        let Some(parts) = parse(bytes) else { return Verdict::False };
        // The claimed shape comes from the sender: one this network does not have would make the profile and dataset
        // lookups below panic (an unstacked model has one lane; a stacked one 2^g lanes with a profile and data).
        let shape_ok = parts.lanes.is_power_of_two()
            && if parts.stacked {
                let g = parts.lanes.trailing_zeros() as usize;
                g < params.profiles_stacked.len() && g <= params.data.tree.len()
            } else {
                parts.lanes == 1
            };
        if !shape_ok {
            return Verdict::False;
        }
        let profile = params.profile(parts.stacked, parts.lanes).clone();
        let Some(weights) = nb_chain::ledger::decode_weights(&profile, &parts.weights) else { return Verdict::False };
        // M(P) is committed by tag 1 of PP: weights of another state (or another shape) do not match it.
        if weights.weights_root() != tag1 {
            return Verdict::False;
        }
        let lane = x.header.lane as usize;
        if lane >= parts.lanes {
            return Verdict::False;
        }
        let level = params.verify_bind(h);
        let ds = params.dataset(parts.stacked, parts.lanes, lane, h).clone();
        let key = x.header.attempt_key();
        let a = if level == 0 || tag2 == [0u8; 32] {
            weights.attempt_bound_fast(&ds, &key, lane, level, &BoundSum::empty())
        } else {
            // Σ*(P) is committed by tag 2 of PP: every chunk must prove against it.
            let leaves = BoundSum::chunks_of(&profile);
            let chunk_len = BIND_CHUNK * 4;
            let mut chunks: HashMap<u64, Vec<u8>> = HashMap::new();
            for pr in &parts.proofs {
                if pr.len() < 4 + chunk_len || !verify_proof(pr, leaves, &tag2) {
                    return Verdict::False;
                }
                let c = u32::from_le_bytes(pr[..4].try_into().expect("4 bytes")) as u64;
                chunks.insert(c, pr[4..4 + chunk_len].to_vec());
            }
            let mut fetch = |c: u64| chunks.get(&c).cloned();
            weights.attempt_fetch(&ds, &key, lane, level, leaves, &mut fetch)
        };
        if a.bind_failed() {
            return Verdict::False; // the bundle lacks a chunk the attempt reads
        }
        let Ok(target) = Target::from_bits(x.header.bits) else { return Verdict::Holds };
        if target.admits(&a.ticket()) { Verdict::False } else { Verdict::Holds }
    }
}

const INVALID_FILE: &str = "invalid.dat";
const RESYNC_FILE: &str = "resync";

/// The blocks proven invalid that this node keeps refusing across restarts (`invalid.dat`: 32-byte ids).
pub(crate) fn read_invalid(dir: &Path) -> std::collections::HashSet<[u8; 32]> {
    std::fs::read(dir.join(INVALID_FILE)).map(|b| b.as_chunks::<32>().0.iter().copied().collect()).unwrap_or_default()
}

pub(crate) fn append_invalid(dir: &Path, id: &[u8; 32]) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(INVALID_FILE)) {
        let _ = f.write_all(id);
    }
}

/// At start, after a chain was shown invalid below the reorg limit: removes the chain state and the block store (the
/// proven-invalid list stays), so the node syncs again from genesis and refuses the bad block (the node rules).
pub(crate) fn resync_if_marked(dir: &Path) {
    if !dir.join(RESYNC_FILE).exists() {
        return;
    }
    for f in ["blocks.dat", "index.dat", "state.dat", "state.prev.dat", "state.dat.tmp"]
        .into_iter()
        .chain(crate::sync::SYNC_FILES)
    {
        let _ = std::fs::remove_file(dir.join(f));
    }
    let _ = std::fs::remove_dir_all(dir.join("wdelta"));
    let _ = std::fs::remove_file(dir.join(RESYNC_FILE));
    eprintln!("nb-node: resync from genesis: the stored chain was shown invalid (see invalid.dat)");
}

impl Node {
    /// Lets the daemon exit for a resync when its chain is shown invalid below the reorg limit.
    pub fn set_auto_resync(&self, on: bool) {
        self.auto_resync.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// The chain holds block `id`, shown invalid, below the reorg limit: leaves the resync marker, and the daemon exits
    /// (status 75) so that its supervisor (Docker's restart policy, systemd) starts it again on a fresh sync.
    pub(crate) fn mark_resync(&self, id: &[u8; 32]) {
        let _ = std::fs::write(self.data_dir.join(RESYNC_FILE), id);
        let hex: String = id.iter().map(|b| format!("{b:02x}")).collect();
        eprintln!("nb-node: block {hex} on the best chain was shown invalid below the reorg limit; a resync is due");
        if self.auto_resync.load(std::sync::atomic::Ordering::Relaxed) {
            eprintln!("nb-node: exiting for the resync (status 75); the supervisor restarts the node");
            std::process::exit(75);
        }
    }
}
