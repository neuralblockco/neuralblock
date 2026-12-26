//! Evidence relay and bound-sum transport (the node rules, the consensus rules).
//!
//! - `invalid` (37 bytes, kind 4: 81 bytes): any node that finds a bad share or block sends it to every peer; every
//!   node that receives it must check it with one replay. If it holds, the block (or record) and its descendants are
//!   rejected for good and the message is relayed once per peer; if it does not, the sender is banned.
//! - `getwbind` / `wbind`: chunks of a bound sum `Σ*` with Merkle proofs against a committed `bind_root`, for ledger
//!   nodes checking a winning attempt or evidence, and for recovery. Rate-limited per peer (node policy).

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use nb_block::Target;
use nb_chain::ShareRecord;
use nb_chain::block::SHARE_RECORD_BYTES;
use nb_chain::model::ProofError;
use nb_chain::params::share_target;
use nb_pow::neuralhash::bind::{BoundSum, verify_proof};

use crate::node::Node;
use crate::node::lookup::states_of;

pub const CMD_INVALID: &str = "invalid";
pub const CMD_GETWBIND: &str = "getwbind";
pub const CMD_WBIND: &str = "wbind";
/// Chunks a peer may ask for per 600 s (node policy, about 66 MiB).
pub const WBIND_CHUNKS_PER_WINDOW: u32 = 4_096;

/// One piece of evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Evidence {
    /// Kind 1: listed share `index` of block `block` fails.
    Share { block: [u8; 32], index: u32 },
    /// Kind 2: block `block`'s own attempt fails.
    Proof { block: [u8; 32] },
    /// Kind 3: block `block`'s training commitment differs (only a full node can check it).
    Commitment { block: [u8; 32] },
    /// Kind 4: a relayed share record of the round `parent` fails.
    Relayed { parent: [u8; 32], record: ShareRecord },
    /// Kind 5 (compact fraud proof, crate::fraud): block `block`'s own attempt fails, with a bundle to check it by.
    Fraud { block: [u8; 32] },
}

impl Evidence {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(81);
        match self {
            Evidence::Share { block, index } => {
                out.push(1);
                out.extend_from_slice(block);
                out.extend_from_slice(&index.to_le_bytes());
            }
            Evidence::Proof { block } | Evidence::Commitment { block } | Evidence::Fraud { block } => {
                out.push(match self {
                    Evidence::Proof { .. } => 2,
                    Evidence::Commitment { .. } => 3,
                    _ => 5,
                });
                out.extend_from_slice(block);
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Evidence::Relayed { parent, record } => {
                out.push(4);
                out.extend_from_slice(parent);
                out.extend_from_slice(&record.to_bytes());
            }
        }
        out
    }

    pub fn decode(p: &[u8]) -> Option<Evidence> {
        let kind = *p.first()?;
        if kind == 4 {
            if p.len() != 1 + 32 + SHARE_RECORD_BYTES {
                return None;
            }
            let record = ShareRecord::from_bytes(p[33..].try_into().ok()?)?;
            return Some(Evidence::Relayed { parent: p[1..33].try_into().ok()?, record });
        }
        if p.len() != 37 {
            return None;
        }
        let block: [u8; 32] = p[1..33].try_into().ok()?;
        let index = u32::from_le_bytes(p[33..37].try_into().ok()?);
        match kind {
            1 => Some(Evidence::Share { block, index }),
            2 if index == 0 => Some(Evidence::Proof { block }),
            3 if index == 0 => Some(Evidence::Commitment { block }),
            5 if index == 0 => Some(Evidence::Fraud { block }),
            _ => None,
        }
    }

    /// The evidence for a block that failed its check, when the failure is one evidence names.
    pub fn of_failure(block: &nb_chain::Block, err: &ProofError) -> Option<Evidence> {
        let id = block.id();
        match err {
            ProofError::BadPow => Some(Evidence::Proof { block: id }),
            ProofError::BadCommitment => Some(Evidence::Commitment { block: id }),
            ProofError::BadShare(r) => {
                let index = block.shares.iter().position(|x| x == r)? as u32;
                Some(Evidence::Share { block: id, index })
            }
            ProofError::Shape(_) | ProofError::Unavailable(_) => None,
        }
    }
}

/// The verdict of a check.
#[derive(Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The evidence holds: reject and relay.
    Holds,
    /// It does not: ban the sender.
    False,
    /// This node cannot check it (unknown block, or kind 3 on a ledger node): relay, count no confirmations.
    Unknown,
}

/// Evidence remembered as handled (node policy): the newest this many.
pub const SEEN_CAP: usize = 65_536;
/// Share records this node found failing in `shares` messages, kept so that kind-4 evidence about them can be checked.
pub const FAILED_CAP: usize = 4_096;

/// A set that keeps its newest `cap` entries.
pub struct Bounded<T> {
    set: HashSet<T>,
    order: VecDeque<T>,
    cap: usize,
}

impl<T: Eq + Hash + Copy> Bounded<T> {
    pub fn new(cap: usize) -> Bounded<T> {
        Bounded { set: HashSet::new(), order: VecDeque::new(), cap: cap.max(1) }
    }

    /// Adds `v`; false when it was there. The oldest entries leave past the cap.
    pub fn insert(&mut self, v: T) -> bool {
        if !self.set.insert(v) {
            return false;
        }
        self.order.push_back(v);
        while self.order.len() > self.cap {
            if let Some(old) = self.order.pop_front() {
                self.set.remove(&old);
            }
        }
        true
    }

    pub fn contains(&self, v: &T) -> bool {
        self.set.contains(v)
    }

    pub fn len(&self) -> usize {
        self.set.len()
    }

    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }
}

/// Waiters for `wbind` replies of one bind root: each fetch has its own request id.
pub type Waiters = Vec<(u64, Sender<WbindReply>)>;

/// What the node remembers about evidence and bound-sum requests.
pub struct EvidenceBook {
    /// Blocks shown invalid, and their descendants as they arrive.
    pub invalid: HashSet<[u8; 32]>,
    /// Evidence already handled (relayed once per peer), the newest `SEEN_CAP`.
    pub seen: Bounded<Evidence>,
    /// Share records (with their round) this node found failing, the newest `FAILED_CAP`.
    pub failed: Bounded<([u8; 32], ShareRecord)>,
    /// Waiters for `wbind` replies, by bind root; concurrent fetches of one root each get every reply.
    pub waiters: HashMap<[u8; 32], Waiters>,
    /// The id of the next `wbind` fetch.
    pub next_wait: u64,
    /// A block shown invalid that is too deep in the best chain to cut back below (a ledger node that synced on a
    /// chain later shown bad): the node must resync; reported by `getinfo` as a warning.
    pub deep_invalid: Option<[u8; 32]>,
    /// Blocks the operator marked invalid with `invalidateblock` (with their descendants, by the path to the best
    /// chain); `reconsiderblock` removes them. Local only, kept in `invalid_manual.dat`, apart from `invalid`.
    pub manual: HashSet<[u8; 32]>,
    /// `preciousblock`: among tips of equal work, this one is preferred (not kept across restarts, as Bitcoin Core).
    pub precious: Option<[u8; 32]>,
}

impl Default for EvidenceBook {
    fn default() -> Self {
        EvidenceBook {
            invalid: HashSet::new(),
            seen: Bounded::new(SEEN_CAP),
            failed: Bounded::new(FAILED_CAP),
            waiters: HashMap::new(),
            next_wait: 0,
            deep_invalid: None,
            manual: HashSet::new(),
            precious: None,
        }
    }
}

/// A `wbind` reply: the sum's chunk count and the chunks with their proofs.
pub type WbindReply = (u32, Vec<Vec<u8>>);

/// A per-peer chunk budget for `getwbind` (node policy).
pub struct WbindBudget {
    used: u32,
    since: Instant,
}

impl Default for WbindBudget {
    fn default() -> Self {
        WbindBudget { used: 0, since: Instant::now() }
    }
}

impl WbindBudget {
    pub fn take(&mut self, n: u32) -> bool {
        if self.since.elapsed() >= Duration::from_secs(600) {
            *self = WbindBudget::default();
        }
        if self.used + n > WBIND_CHUNKS_PER_WINDOW {
            return false;
        }
        self.used += n;
        true
    }
}

impl Node {
    /// Checks evidence with one replay on the states this node holds.
    pub fn check_evidence(&self, ev: &Evidence) -> Verdict {
        let params = self.network.chain.clone();
        match *ev {
            // Checked when its bundle is in (crate::fraud): relayed meanwhile.
            Evidence::Fraud { .. } => Verdict::Unknown,
            Evidence::Relayed { parent, record } => {
                // Only a record this node holds (kept from a `shares` message, or found failing in one) is checked:
                // a claim about any other record would cost an attempt for nothing (the node rules).
                let inner = self.lock_inner();
                let kept = inner.work.has_record(&parent, &record);
                let Some((st, h)) = inner.state.share_round(&parent) else { return Verdict::Unknown };
                drop(inner);
                if !kept && !self.evidence.lock().expect("evidence lock").failed.contains(&(parent, record)) {
                    return Verdict::Unknown;
                }
                let l = record.lane as usize;
                let Ok(bits) = params.lane_bits(&st, l) else { return Verdict::Holds };
                if record.rflags != params.bind_flags(h) {
                    return Verdict::Holds;
                }
                let t = share_target(&Target::from_bits(bits).expect("lane bits"), params.share_ratio(st.stacked, st.height));
                let Some(ticket) = params.ticket_checked(&st, h, l, &record.key(parent, bits)) else {
                    return Verdict::Unknown;
                };
                if t.admits(&ticket) { Verdict::False } else { Verdict::Holds }
            }
            Evidence::Proof { block } | Evidence::Share { block, .. } | Evidence::Commitment { block } => {
                let (b, height, states, pp_id) = {
                    let inner = self.lock_inner();
                    let Some(b) = inner.blocks.get(&block).cloned() else { return Verdict::Unknown };
                    let Some(&height) = inner.heights.get(&block) else { return Verdict::Unknown };
                    let Some(states) = states_of(&inner, &b.header.parent) else { return Verdict::Unknown };
                    let pp = inner.blocks.get(&b.header.parent).map(|p| p.header.parent).unwrap_or([0; 32]);
                    (b, height, states, pp)
                };
                let (st_p, st_pp) = (&states.0, &states.1);
                // Below a ledger node's sync point the models are placeholders: an attempt replayed on them proves
                // nothing either way, so evidence about such a block cannot be checked here (kind 5 carries the data).
                if st_p.assumed || st_pp.assumed {
                    return Verdict::Unknown;
                }
                match *ev {
                    Evidence::Proof { .. } => {
                        let Ok(t) = Target::from_bits(b.header.bits) else { return Verdict::Holds };
                        let key = b.header.attempt_key();
                        let Some(ticket) = params.ticket_checked(st_p, height, b.header.lane as usize, &key) else {
                            return Verdict::Unknown;
                        };
                        if t.admits(&ticket) { Verdict::False } else { Verdict::Holds }
                    }
                    Evidence::Share { index, .. } => {
                        let Some(r) = b.shares.get(index as usize) else { return Verdict::False };
                        let l = r.lane as usize;
                        let Ok(bits) = params.lane_bits(st_pp, l) else { return Verdict::Holds };
                        let t = share_target(
                            &Target::from_bits(bits).expect("lane bits"),
                            params.share_ratio(st_pp.stacked, st_pp.height),
                        );
                        if r.rflags != params.bind_flags(height - 1) {
                            return Verdict::Holds;
                        }
                        let Some(ticket) = params.ticket_checked(st_pp, height - 1, l, &r.key(pp_id, bits)) else {
                            return Verdict::Unknown;
                        };
                        if t.admits(&ticket) { Verdict::False } else { Verdict::Holds }
                    }
                    // Kind 3 needs the update, which only a full node computes: a ledger node relays it.
                    _ if params.ledger.is_some() => Verdict::Unknown,
                    _ => {
                        let (parent, verified) = {
                            let inner = self.lock_inner();
                            // A block on the best chain or a kept side block passed this node's own check of its
                            // commitment (`verify_block`): the cached verdict answers (the node rules), no replay.
                            let verified =
                                inner.best_index.contains_key(&block) || inner.side_models.contains_key(&block);
                            (inner.blocks.get(&b.header.parent).map(|p| p.header), verified)
                        };
                        if verified {
                            return Verdict::False;
                        }
                        let Some(parent) = parent else { return Verdict::Unknown };
                        match params.verify_block(true, &b, &parent, height, st_p, st_pp) {
                            Err(ProofError::Unavailable(_)) => Verdict::Unknown,
                            Err(_) => Verdict::Holds,
                            Ok(_) => Verdict::False,
                        }
                    }
                }
            }
        }
    }

    /// Handles evidence from session `from` (or found by this node: `from` = `None`): checks it once, rejects the
    /// block and its descendants when it holds, relays it ahead of other messages. Returns `false` when the sender
    /// must be banned.
    pub fn handle_evidence(&self, ev: Evidence, from: Option<u64>) -> bool {
        if !self.evidence.lock().expect("evidence lock").seen.insert(ev) {
            return true;
        }
        self.note_evidence(from.is_none());
        let verdict = if from.is_none() { Verdict::Holds } else { self.check_evidence(&ev) };
        match verdict {
            Verdict::False => return false,
            Verdict::Holds => {
                if let Evidence::Proof { block } | Evidence::Share { block, .. } | Evidence::Commitment { block } = ev {
                    self.reject_block(block);
                }
            }
            // Evidence this node cannot check is passed on only about a block it holds (kinds 1, 2, 3 and 5): about
            // anything else it would cross the whole network at no cost to its sender.
            Verdict::Unknown => {
                let held = match ev {
                    Evidence::Proof { block }
                    | Evidence::Share { block, .. }
                    | Evidence::Commitment { block }
                    | Evidence::Fraud { block } => self.has_block(&block),
                    Evidence::Relayed { .. } => false,
                };
                if !held {
                    return true;
                }
            }
        }
        // Ahead of every other queued message (the node rules).
        if let Ok(frame) = crate::p2p::encode_message(self.network.magic, CMD_INVALID, &ev.encode()) {
            self.peers.broadcast_first(&frame, from);
        }
        true
    }

    /// Marks a block invalid for good; if it is on the best chain, the chain is cut back below it (within
    /// `MAX_REORG`).
    pub fn reject_block(&self, id: [u8; 32]) {
        if self.evidence.lock().expect("evidence lock").invalid.insert(id) {
            crate::fraud::append_invalid(&self.data_dir, &id);
        }
        let mut inner = self.lock_inner();
        let Some(&h) = inner.best_index.get(&id) else { return };
        while inner.state.height() >= h && inner.state.height() > 0 {
            let (tip, before) = (inner.state.tip_id(), inner.state.height());
            let ok = inner.state.disconnect_tip().is_ok();
            // The store's best chain follows the state's (else the next block would not extend the stored chain, and a
            // restart would replay the block shown invalid).
            if inner.state.height() < before {
                let _ = inner.store.disconnect(&tip);
                inner.best_index.remove(&tip);
            }
            if !ok {
                break;
            }
        }
        if inner.state.height() >= h {
            drop(inner);
            self.evidence.lock().expect("evidence lock").deep_invalid = Some(id);
            self.mark_resync(&id);
        }
    }

    /// Whether a block is known invalid or descends from one (its parent is); such a block is marked as well.
    pub fn is_rejected(&self, id: &[u8; 32], parent: &[u8; 32]) -> bool {
        let mut book = self.evidence.lock().expect("evidence lock");
        if book.invalid.contains(id) {
            return true;
        }
        if book.invalid.contains(parent) {
            book.invalid.insert(*id);
            return true;
        }
        false
    }

    /// A bound sum this node holds, by root: the sums of the kept states of the best chain.
    pub fn bound_sum(&self, root: &[u8; 32]) -> Option<Arc<BoundSum>> {
        {
            let inner = self.lock_inner();
            let h = inner.state.height();
            // The roots kept with each state (`bind`, `bind_next`, set when the block connected), not `s.root()`:
            // that hashes every chunk of the sum, seconds at S6, for every state under the node lock, and ledger nodes
            // ask for sums by root all the time (a testnet pool node held its lock up to 10 s per request).
            for k in 0..=h.min(nb_chain::params::MAX_REORG + 1) {
                let Some(st) = inner.state.state_at(h - k) else { continue };
                for (s, kept) in [(&st.bsum, &st.bind), (&st.bsum_next, &st.bind_next)] {
                    if s.leaves() > 0 && kept.leaves == s.leaves() && kept.root == *root {
                        return Some(s.clone());
                    }
                }
            }
        }
        // The chain keeps only the tip's and its parent's states: older sums come from the store, outside the lock.
        self.binds.load(root)
    }

    /// The `wbind` reply to a `getwbind` payload (`count = 0` when the sum is not held).
    pub fn serve_wbind(&self, p: &[u8]) -> Option<Vec<u8>> {
        if p.len() < 34 {
            return None;
        }
        let root: [u8; 32] = p[..32].try_into().ok()?;
        let count = u16::from_le_bytes(p[32..34].try_into().ok()?) as usize;
        if !(1..=64).contains(&count) || p.len() != 34 + 4 * count {
            return None;
        }
        let mut out = root.to_vec();
        let Some(sum) = self.bound_sum(&root) else {
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            return Some(out);
        };
        out.extend_from_slice(&(sum.leaves() as u32).to_le_bytes());
        out.extend_from_slice(&(count as u16).to_le_bytes());
        for i in 0..count {
            let c = u32::from_le_bytes(p[34 + 4 * i..38 + 4 * i].try_into().ok()?) as u64;
            out.extend_from_slice(&sum.proof(c)?);
        }
        Some(out)
    }

    /// Takes a `wbind` reply: checks every proof against the root and the chunk count, and hands the chunks to the
    /// waiter of that root. Returns `false` when a proof fails (the sender is banned).
    pub fn take_wbind(&self, p: &[u8]) -> bool {
        if p.len() < 38 {
            return false;
        }
        let root: [u8; 32] = p[..32].try_into().unwrap();
        let n = u32::from_le_bytes(p[32..36].try_into().unwrap());
        let count = u16::from_le_bytes(p[36..38].try_into().unwrap()) as usize;
        let mut at = 38;
        let mut chunks = Vec::with_capacity(count);
        let chunk_len = nb_pow::neuralhash::bind::BIND_CHUNK * 4;
        for _ in 0..count {
            let Some(&nsib) = p.get(at + 4 + chunk_len) else { return false };
            let len = 4 + chunk_len + 1 + 32 * nsib as usize;
            let Some(proof) = p.get(at..at + len) else { return false };
            if !verify_proof(proof, n as u64, &root) {
                return false;
            }
            chunks.push(proof.to_vec());
            at += len;
        }
        if at != p.len() {
            return false;
        }
        if let Some(waiters) = self.evidence.lock().expect("evidence lock").waiters.get(&root) {
            for (_, tx) in waiters {
                let _ = tx.send((n, chunks.clone()));
            }
        }
        true
    }

    /// Asks the peers for chunks `indices` of the sum with root `root` and `n` chunks and waits up to `timeout` for a
    /// verified reply: `cbytes` of each chunk, in the order asked. `None` when no peer serves them in time.
    pub fn fetch_bind_chunks(
        &self,
        root: [u8; 32],
        n: u64,
        indices: &[u64],
        timeout: Duration,
    ) -> Option<Vec<Vec<u8>>> {
        crate::ledger::fetch_bind_chunks(&self.peers, &self.evidence, self.network.magic, root, n, indices, timeout)
    }
}
