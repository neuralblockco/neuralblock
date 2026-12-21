//! Ledger nodes and the coded-update swarm (the node rules; node policy except where the rules say "must").
//!
//! - Full nodes encode the canonical coded update of each block that lists shares (the step `M(B) → M_next(B)`), cut
//!   each lane's stream into 1 MiB pieces and announce them with `wdinv`; they serve `getwdelta`.
//! - Ledger nodes (`--ledger`: weights-only states, no replay, cannot mine) fetch the pieces of the updates they need
//!   from several peers, check each piece against the manifest, re-serve what they hold, and hand the streams to
//!   `nb-chain`, which applies them and checks the result against the committed `weights_root`. They fetch the
//!   bound-sum chunks of each block's winning attempt with `getwbind` (proofs checked) and keep a small cache.
//!
//! Manifests are keyed by the tag-1 root they lead to (`weights_root(M_next(B))`), which is what a ledger node knows
//! of the update it needs. A `getwdelta` for piece `0xFFFF` asks for the manifest itself (local extension, so that a
//! node that missed the announcement can still ask for it).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nb_chain::BlockState;
use nb_chain::ledger::{LedgerSource, lane_stream, pieces};
use nb_pow::neuralhash::bind::{BIND_CHUNK, verify_proof};
use nb_pow::neuralhash::roots::merkle;

use crate::budget::BanList;
use crate::evidence::{CMD_GETWBIND, EvidenceBook};
use crate::node::Node;
use crate::p2p::{PeerSet, encode_message};

pub const CMD_WDINV: &str = "wdinv";
pub const CMD_GETWDELTA: &str = "getwdelta";
pub const CMD_WDELTA: &str = "wdelta";
/// The `getwdelta` piece index that asks for the manifest (local extension).
pub const MANIFEST_PIECE: u16 = u16::MAX;
/// Update streams kept in memory, one per (update, lane) (node policy: a few blocks).
const DELTA_KEEP: usize = 16;
/// Streams a ledger node keeps on disk, for a replay after a restart (node policy: more than two checkpoints).
const DISK_KEEP: usize = 64;
/// How long a ledger node waits for an update or a chunk (node policy).
const UPDATE_WAIT: Duration = Duration::from_secs(60);
const BIND_WAIT: Duration = Duration::from_secs(20);
/// Bound-sum chunks a ledger node keeps for reuse (node policy).
const CHUNK_CACHE: usize = 256;
/// After a chunk of a bound sum could not be had from any peer, the other chunks of that sum are not asked for this
/// long: a block check then costs one `BIND_WAIT`, not one per chunk (up to 12), and the block worker gets back in time
/// to notice it is stuck and join through a sync point.
const BIND_MISSING: Duration = Duration::from_secs(30);

/// A coded-update manifest (`wdinv`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    /// The tag-1 root the update leads to.
    pub to: [u8; 32],
    pub height: u32,
    pub lane: u8,
    pub hashes: Vec<[u8; 32]>,
    /// The expert roots of the other lanes of the result.
    pub others: Vec<[u8; 32]>,
}

impl Manifest {
    pub fn encode(&self) -> Vec<u8> {
        let mut p = self.to.to_vec();
        p.extend_from_slice(&self.height.to_le_bytes());
        p.push(self.lane);
        p.extend_from_slice(&(self.hashes.len() as u16).to_le_bytes());
        for h in self.hashes.iter().chain(&self.others) {
            p.extend_from_slice(h);
        }
        p
    }

    pub fn decode(p: &[u8]) -> Option<Manifest> {
        if p.len() < 39 {
            return None;
        }
        let count = u16::from_le_bytes(p[37..39].try_into().ok()?) as usize;
        let rest = &p[39..];
        if !rest.len().is_multiple_of(32) || rest.len() / 32 < count || count == MANIFEST_PIECE as usize {
            return None;
        }
        let all: Vec<[u8; 32]> = rest.chunks(32).map(|c| c.try_into().expect("32 bytes")).collect();
        Some(Manifest {
            to: p[..32].try_into().ok()?,
            height: u32::from_le_bytes(p[32..36].try_into().ok()?),
            lane: p[36],
            hashes: all[..count].to_vec(),
            others: all[count..].to_vec(),
        })
    }
}

struct Entry {
    manifest: Manifest,
    pieces: Vec<Option<Vec<u8>>>,
    /// Sessions that served the manifest or a piece (distrusted when the result fails the root check).
    servers: Vec<u64>,
}

impl Entry {
    fn complete(&self) -> bool {
        self.pieces.iter().all(Option::is_some)
    }

    fn stream(&self) -> Vec<u8> {
        self.pieces.iter().flatten().flat_map(|p| p.iter().copied()).collect()
    }
}

/// The update streams a node holds or is fetching.
#[derive(Default)]
pub struct DeltaBook {
    entries: HashMap<([u8; 32], u8), Entry>,
    order: VecDeque<([u8; 32], u8)>,
    /// Updates whose served data failed the root check: their manifests are not taken again from the same peers.
    rejected: HashSet<[u8; 32]>,
}

impl DeltaBook {
    fn insert(&mut self, e: Entry) {
        let key = (e.manifest.to, e.manifest.lane);
        if self.entries.contains_key(&key) {
            return;
        }
        self.entries.insert(key, e);
        self.order.push_back(key);
        while self.order.len() > DELTA_KEEP {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            }
        }
    }

    pub fn manifest(&self, to: &[u8; 32], lane: u8) -> Option<Manifest> {
        self.entries.get(&(*to, lane)).map(|e| e.manifest.clone())
    }

    pub fn piece(&self, to: &[u8; 32], lane: u8, i: u16) -> Option<Vec<u8>> {
        self.entries.get(&(*to, lane))?.pieces.get(i as usize)?.clone()
    }

    /// The whole stream of a complete entry.
    pub fn stream(&self, to: &[u8; 32], lane: u8) -> Option<Vec<u8>> {
        let e = self.entries.get(&(*to, lane))?;
        e.complete().then(|| e.stream())
    }
}

/// Asks the peers for chunks `indices` of the bound sum with root `root` and `n` chunks and waits up to `timeout` for a
/// reply whose proofs all hold (they are checked as the reply arrives, `Node::take_wbind`): `cbytes` of each chunk, in
/// the order asked.
pub(crate) fn fetch_bind_chunks(
    peers: &PeerSet,
    book: &Mutex<EvidenceBook>,
    magic: [u8; 4],
    root: [u8; 32],
    n: u64,
    indices: &[u64],
    timeout: Duration,
) -> Option<Vec<Vec<u8>>> {
    if indices.is_empty() || indices.len() > 64 || peers.is_empty() {
        return None;
    }
    let (tx, rx) = channel();
    let wait = {
        let mut b = book.lock().expect("evidence lock");
        b.next_wait += 1;
        let wait = b.next_wait;
        b.waiters.entry(root).or_default().push((wait, tx));
        wait
    };
    let mut p = root.to_vec();
    p.extend_from_slice(&(indices.len() as u16).to_le_bytes());
    for c in indices {
        p.extend_from_slice(&(*c as u32).to_le_bytes());
    }
    if let Ok(frame) = encode_message(magic, CMD_GETWBIND, &p) {
        peers.broadcast(&frame, None);
    }
    let deadline = Instant::now() + timeout;
    let chunk_len = BIND_CHUNK * 4;
    let mut out = None;
    while let Some(left) = deadline.checked_duration_since(Instant::now()) {
        let Ok((got_n, proofs)) = rx.recv_timeout(left) else { break };
        if got_n as u64 != n || proofs.len() != indices.len() {
            continue;
        }
        let ok = proofs.iter().zip(indices).all(|(pr, c)| {
            pr.len() >= 4 + chunk_len
                && u32::from_le_bytes(pr[..4].try_into().expect("4 bytes")) as u64 == *c
                && verify_proof(pr, n, &root)
        });
        if ok {
            out = Some(proofs.iter().map(|pr| pr[4..4 + chunk_len].to_vec()).collect());
            break;
        }
    }
    {
        let mut b = book.lock().expect("evidence lock");
        if let Some(w) = b.waiters.get_mut(&root) {
            w.retain(|(id, _)| *id != wait);
            if w.is_empty() {
                b.waiters.remove(&root);
            }
        }
    }
    out
}

/// What a ledger node's chain rules fetch through: the peers, the evidence book (for `wbind` replies), the update
/// book, and a directory for the streams it has used.
pub struct LedgerNet {
    pub(crate) peers: Arc<PeerSet>,
    pub(crate) evidence: Arc<Mutex<EvidenceBook>>,
    pub(crate) deltas: Arc<Mutex<DeltaBook>>,
    pub(crate) bans: Arc<BanList>,
    pub(crate) magic: [u8; 4],
    dir: PathBuf,
    chunks: Mutex<ChunkCache>,
    /// Bound sums whose chunks no peer served lately (bind root, when).
    missing: Mutex<HashMap<[u8; 32], Instant>>,
    /// Initial sync: the sync point and its pieces (crate::sync).
    pub(crate) sync: Mutex<crate::sync::SyncState>,
    /// While the node opens: the blocks up to this height were connected without their attempt checks (below a
    /// pending or installed sync point), so their replay skips them too. 0 once the node is open.
    pub(crate) replay_floor: std::sync::atomic::AtomicU32,
}

/// Fetched Σ* chunks by (bind root, chunk index).
type ChunkCache = HashMap<([u8; 32], u64), Vec<u8>>;

impl LedgerNet {
    pub(crate) fn new(
        peers: Arc<PeerSet>,
        evidence: Arc<Mutex<EvidenceBook>>,
        deltas: Arc<Mutex<DeltaBook>>,
        bans: Arc<BanList>,
        magic: [u8; 4],
        data_dir: &std::path::Path,
    ) -> LedgerNet {
        let dir = data_dir.join("wdelta");
        let _ = std::fs::create_dir_all(&dir);
        LedgerNet {
            peers,
            evidence,
            deltas,
            bans,
            magic,
            dir,
            chunks: Mutex::default(),
            missing: Mutex::default(),
            sync: Mutex::default(),
            replay_floor: std::sync::atomic::AtomicU32::new(0),
        }
    }

    fn file(&self, to: &[u8; 32], lane: usize) -> PathBuf {
        let hex: String = to.iter().map(|b| format!("{b:02x}")).collect();
        self.dir.join(format!("{hex}-{lane}.bin"))
    }

    /// Every lane's stream when all are held (in memory or on disk); writes the ones that came from memory to disk.
    fn complete_streams(&self, to: &[u8; 32], lanes: usize) -> Option<Vec<Vec<u8>>> {
        let mut out = Vec::with_capacity(lanes);
        let mut fresh = Vec::new();
        for l in 0..lanes {
            let mem = self.deltas.lock().expect("delta lock").stream(to, l as u8);
            match mem {
                Some(s) => {
                    fresh.push(l);
                    out.push(s);
                }
                None => out.push(std::fs::read(self.file(to, l)).ok()?),
            }
        }
        for l in fresh {
            let _ = std::fs::write(self.file(to, l), &out[l]);
        }
        self.prune_disk();
        Some(out)
    }

    fn prune_disk(&self) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return };
        let mut files: Vec<(std::time::SystemTime, PathBuf)> =
            rd.flatten().filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path()))).collect();
        if files.len() <= DISK_KEEP {
            return;
        }
        files.sort();
        for (_, p) in &files[..files.len() - DISK_KEEP] {
            let _ = std::fs::remove_file(p);
        }
    }

    /// Asks the peers for what is missing of the update `to`: the pieces of the manifests held, the manifests not.
    fn ask_missing(&self, to: &[u8; 32], lanes: usize) {
        let mut frames = Vec::new();
        {
            let book = self.deltas.lock().expect("delta lock");
            for l in 0..lanes {
                let lane = l as u8;
                match book.entries.get(&(*to, lane)) {
                    Some(e) => {
                        for (i, p) in e.pieces.iter().enumerate() {
                            if p.is_none() {
                                frames.push(getwdelta(to, lane, i as u16));
                            }
                        }
                    }
                    None if !self.file(to, l).exists() => frames.push(getwdelta(to, lane, MANIFEST_PIECE)),
                    None => {}
                }
            }
        }
        for p in frames {
            if let Ok(frame) = encode_message(self.magic, CMD_GETWDELTA, &p) {
                self.peers.broadcast(&frame, None);
            }
        }
    }
}

fn getwdelta(to: &[u8; 32], lane: u8, piece: u16) -> Vec<u8> {
    let mut p = to.to_vec();
    p.push(lane);
    p.extend_from_slice(&piece.to_le_bytes());
    p
}

/// The [`LedgerSource`] of a ledger node.
pub struct Source(pub Arc<LedgerNet>);

impl LedgerSource for Source {
    fn bind_chunk(&self, root: &[u8; 32], leaves: u64, c: u64) -> Option<Vec<u8>> {
        let net = &self.0;
        if let Some(b) = net.chunks.lock().expect("chunk lock").get(&(*root, c)) {
            return Some(b.clone());
        }
        {
            let mut missing = net.missing.lock().expect("missing lock");
            missing.retain(|_, t| t.elapsed() < BIND_MISSING);
            if missing.contains_key(root) {
                return None;
            }
        }
        let Some(got) = fetch_bind_chunks(&net.peers, &net.evidence, net.magic, *root, leaves, &[c], BIND_WAIT)
            .and_then(|mut v| v.pop())
        else {
            net.missing.lock().expect("missing lock").insert(*root, Instant::now());
            return None;
        };
        let mut cache = net.chunks.lock().expect("chunk lock");
        if cache.len() >= CHUNK_CACHE {
            cache.clear();
        }
        cache.insert((*root, c), got.clone());
        Some(got)
    }

    fn update_streams(&self, _block: &[u8; 32], _height: u32, to: &[u8; 32], lanes: usize) -> Option<Vec<Vec<u8>>> {
        let net = &self.0;
        let deadline = Instant::now() + UPDATE_WAIT;
        let mut asked: Option<Instant> = None;
        let t0 = Instant::now();
        crate::sync::trace(&format!("update {:02x}{:02x}..: waiting for the coded update", to[0], to[1]));
        loop {
            if let Some(s) = net.complete_streams(to, lanes) {
                crate::sync::trace(&format!("update {:02x}{:02x}..: complete after {:?}", to[0], to[1], t0.elapsed()));
                return Some(s);
            }
            // Without peers (a replay at start-up) only the streams on disk can serve.
            if net.peers.is_empty() || Instant::now() >= deadline {
                let held = {
                    let book = net.deltas.lock().expect("delta lock");
                    (0..lanes)
                        .map(|l| match book.entries.get(&(*to, l as u8)) {
                            Some(e) => {
                                format!("{}/{}", e.pieces.iter().filter(|p| p.is_some()).count(), e.pieces.len())
                            }
                            None => "no manifest".into(),
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                crate::sync::trace(&format!(
                    "update {:02x}{:02x}..: gave up after {:?} (peers {}, pieces held: {held})",
                    to[0],
                    to[1],
                    t0.elapsed(),
                    net.peers.len()
                ));
                return None;
            }
            if asked.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
                net.ask_missing(to, lanes);
                asked = Some(Instant::now());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn assumed(&self, height: u32) -> bool {
        height <= self.0.replay_floor.load(std::sync::atomic::Ordering::Relaxed)
            || self.0.sync.lock().expect("sync lock").target.as_ref().is_some_and(|t| height <= t.height)
    }

    fn reject_update(&self, to: &[u8; 32]) {
        let net = &self.0;
        let servers: Vec<u64> = {
            let mut book = net.deltas.lock().expect("delta lock");
            book.rejected.insert(*to);
            let keys: Vec<([u8; 32], u8)> = book.entries.keys().filter(|k| k.0 == *to).copied().collect();
            let mut s = Vec::new();
            for k in keys {
                if let Some(e) = book.entries.remove(&k) {
                    s.extend(e.servers);
                }
            }
            book.order.retain(|k| k.0 != *to);
            s
        };
        for id in servers {
            if let Some(ip) = net.peers.ip_of(id) {
                net.bans.ban(ip);
            }
        }
        for l in 0..=u8::MAX as usize {
            let f = net.file(to, l);
            if !f.exists() {
                break;
            }
            let _ = std::fs::remove_file(f);
        }
        // Peers whose manifests were rejected are banned; others may announce the right data again.
        net.deltas.lock().expect("delta lock").rejected.remove(to);
    }
}

impl Node {
    /// Whether this is a ledger node (the node rules).
    pub fn is_ledger(&self) -> bool {
        self.ledger.is_some()
    }

    /// A full node's announcement of the coded update of the block whose state is `st` at `height` (it lists shares):
    /// each lane's stream, its pieces and its manifest, kept to be served and announced with `wdinv`. Off the
    /// critical path: the caller runs it on its own thread.
    pub fn publish_update(&self, st: &BlockState, height: u32) {
        if self.is_ledger() || st.next_pending || Arc::ptr_eq(&st.stepped, &st.model) {
            return;
        }
        crate::node::trace_rss(&format!("coded update of height {height}: encoding starts"));
        let lanes = st.model.profile().lanes().max(1);
        // The expert roots of the result, for the manifests (only in the lane era).
        let experts: Vec<[u8; 32]> = if lanes > 1 {
            let roots = st.next.weights_tensor_roots();
            let mut per: Vec<Vec<[u8; 32]>> = vec![Vec::new(); st.next.profile().lanes()];
            for (r, t) in roots.iter().zip(st.next.profile().tensors()) {
                if let Some(l) = t.lane {
                    per[l].push(*r);
                }
            }
            per.into_iter().map(merkle).collect()
        } else {
            Vec::new()
        };
        for l in 0..lanes {
            let stream = lane_stream(&st.model, &st.stepped, l);
            let parts = pieces(&stream);
            let manifest = Manifest {
                to: st.next_root,
                height,
                lane: l as u8,
                hashes: parts.iter().map(|p| *blake3::hash(p).as_bytes()).collect(),
                others: experts.iter().enumerate().filter(|(k, _)| *k != l).map(|(_, r)| *r).collect(),
            };
            let frame = encode_message(self.network.magic, CMD_WDINV, &manifest.encode());
            self.deltas.lock().expect("delta lock").insert(Entry {
                manifest,
                pieces: parts.into_iter().map(Some).collect(),
                servers: Vec::new(),
            });
            if let Ok(frame) = frame {
                self.peers.broadcast(&frame, None);
            }
        }
        crate::node::trace_rss(&format!("coded update of height {height}: encoded"));
    }

    /// A `wdinv` from session `from`. A ledger node takes a manifest it does not hold, asks that peer for every piece
    /// (the frames returned are written to it) and relays the manifest to its other peers once. `None` for a malformed
    /// payload (the session closes).
    pub fn take_wdinv(&self, p: &[u8], from: u64) -> Option<Vec<Vec<u8>>> {
        let m = Manifest::decode(p)?;
        if !self.is_ledger() {
            return Some(Vec::new());
        }
        {
            let mut book = self.deltas.lock().expect("delta lock");
            if book.rejected.contains(&m.to) || book.entries.contains_key(&(m.to, m.lane)) {
                return Some(Vec::new());
            }
            book.insert(Entry { manifest: m.clone(), pieces: vec![None; m.hashes.len()], servers: vec![from] });
        }
        if let Ok(frame) = encode_message(self.network.magic, CMD_WDINV, p) {
            self.peers.broadcast(&frame, Some(from));
        }
        let mut out = Vec::with_capacity(m.hashes.len());
        for i in 0..m.hashes.len() {
            if let Ok(f) = encode_message(self.network.magic, CMD_GETWDELTA, &getwdelta(&m.to, m.lane, i as u16)) {
                out.push(f);
            }
        }
        Some(out)
    }

    /// The answer to a `getwdelta`: the piece (`wdelta`) or, for piece `0xFFFF`, the manifest (`wdinv`); `None` when
    /// it is not held or the payload is malformed.
    pub fn serve_getwdelta(&self, p: &[u8]) -> Option<Vec<u8>> {
        if p.len() != 35 {
            return None;
        }
        let to: [u8; 32] = p[..32].try_into().ok()?;
        let (lane, piece) = (p[32], u16::from_le_bytes([p[33], p[34]]));
        let book = self.deltas.lock().expect("delta lock");
        if piece == MANIFEST_PIECE {
            return encode_message(self.network.magic, CMD_WDINV, &book.manifest(&to, lane)?.encode()).ok();
        }
        let data = book.piece(&to, lane, piece)?;
        let mut out = getwdelta(&to, lane, piece);
        out.extend_from_slice(&data);
        encode_message(self.network.magic, CMD_WDELTA, &out).ok()
    }

    /// A `wdelta` from session `from`: stored when it matches the manifest held. Returns `false` when its hash differs
    /// (the sender is banned); an unasked piece is ignored.
    pub fn take_wdelta(&self, p: &[u8], from: u64) -> bool {
        if p.len() < 35 {
            return false;
        }
        let to: [u8; 32] = p[..32].try_into().expect("32 bytes");
        let (lane, piece) = (p[32], u16::from_le_bytes([p[33], p[34]]) as usize);
        let data = &p[35..];
        let mut book = self.deltas.lock().expect("delta lock");
        let Some(e) = book.entries.get_mut(&(to, lane)) else { return true };
        let Some(want) = e.manifest.hashes.get(piece) else { return false };
        if e.pieces[piece].is_some() {
            return true;
        }
        if blake3::hash(data).as_bytes() != want {
            return false;
        }
        e.pieces[piece] = Some(data.to_vec());
        if !e.servers.contains(&from) {
            e.servers.push(from);
        }
        true
    }
}
