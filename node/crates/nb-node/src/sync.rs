//! Ledger-node initial sync (the node rules): a ledger node that is new (its tip is the genesis block) or stuck (its
//! block checks have been Unavailable for `STALE`) asks every full-node peer for a sync point (`getwsnap`); each answers
//! with its tip height, block id and the hashes of the 1 MiB pieces of `M(tip)`'s weights (`wsnapinfo`). The node takes
//! a sync point only when it is plausible for the time since its tip and the same offer came from at least
//! `sync_min_sources` peers in distinct network groups (or names the release's `assume_valid` anchor). Blocks up to
//! that height are connected below the sync point (no winning-attempt check, no model update: old blocks cannot have
//! them; transactions, header rules, commitments and the history tree are still checked). At the sync point the node
//! downloads the pieces (`getwsnappc` / `wsnappc`, four in flight) from the peers that offered it, checks each against
//! its hash and the whole against the tag 1 of the block before, checks the release's checkpoint and minimum chain
//! work, installs the weights and checks every block fully from then on.
//!
//! A full node keeps the encoded weights of the sync point it last offered while ledger nodes download them, so its
//! own tip can move on meanwhile. A ledger node keeps what a restart needs to replay its chain: the height of a pending
//! sync point (`synctarget.dat`), the installed one (`syncpoint.dat`) and its weights (`syncweights.dat`).

use std::collections::HashMap;
use std::net::IpAddr;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nb_chain::params::MAX_REORG;

use crate::node::Node;
use crate::p2p::encode_message;

pub const CMD_GETWSNAP: &str = "getwsnap";
pub const CMD_WSNAPINFO: &str = "wsnapinfo";
pub const CMD_GETWSNAPPC: &str = "getwsnappc";
pub const CMD_WSNAPPC: &str = "wsnappc";

/// Bytes of a weights piece.
pub const SNAP_PIECE: usize = 1 << 20;
/// A new ledger node at least this many blocks behind its peer joins through a sync point.
pub const SYNC_GAP: u32 = 6;
/// Pieces requested at once (four 1 MiB replies stay under the peer's outbox limit).
const IN_FLIGHT: usize = 4;
/// A full node offers a new sync point once its last one is this many blocks old.
const SNAP_REFRESH: u32 = 3;
/// ... or once the tip has moved and its last one is this old: a ledger node stuck just below the tip (whose next
/// block's bound-sum chunks the full node no longer holds) must get an offer above its height even when no new block
/// comes. The offer before stays servable, so a download in progress is not cut off.
const SNAP_REFRESH_SECS: u64 = 120;
/// An offer counts only if it answers this node's `getwsnap` to that peer within this many seconds; a round of
/// requests lasts as long.
const ASK_VALID_SECS: u64 = 120;

/// `ASK_VALID_SECS`, or `NB_SYNC_ASK_SECS` (tests, minimum 1).
fn ask_valid_secs() -> u64 {
    std::env::var("NB_SYNC_ASK_SECS").ok().and_then(|v| v.parse::<u64>().ok()).map_or(ASK_VALID_SECS, |v| v.max(1))
}
/// Pieces must keep coming: with no piece for this long the next peer that offered the sync point is asked, and the
/// sync point is dropped when none is left.
const PIECE_STALL_SECS: u64 = 120;
/// The sync point must be reached within this base time plus `PER_BLOCK_MS` per block to go; otherwise it is dropped,
/// so that a far-away (fake) sync point cannot keep the node connecting blocks without their checks.
const REACH_BASE_SECS: u64 = 600;
const PER_BLOCK_MS: u64 = 50;
/// Half-lives an offer backed by several independent full nodes may lead the time schedule (`schedule_cap`): every
/// half-life of blocks ahead of the schedule doubles the difficulty (ASERT), so 40 of them (2^40 times the anchor work)
/// is beyond any real network, honest or not.
const SCHEDULE_LEAD_HALF_LIVES: u64 = 40;
/// Seconds between two default log lines about ignored sync point offers.
const OFFER_LOG_SECS: u64 = 600;

/// Pieces a full node serves one session of one sync point: at least this many, and twice the sync point's piece count
/// (room for retries); further requests for it on the session are ignored. A newer sync point starts a new count.
pub const SERVE_LIMIT: usize = 900;

/// The encoded weights of a full node's offered sync point.
pub struct SnapCache {
    pub height: u32,
    pub id: [u8; 32],
    pub pieces: Vec<Vec<u8>>,
    pub hashes: Vec<[u8; 32]>,
    /// When it was made (`SNAP_REFRESH_SECS`).
    pub made: Instant,
    /// The offer this one replaced, still served to the downloads that started on it.
    pub prev: Option<Arc<SnapCache>>,
    /// When it last served a piece (Unix seconds, 0: never): an offer still being downloaded is kept after it is
    /// replaced (`retired`), so a download is not cut off when blocks come faster than it completes.
    pub served: std::sync::atomic::AtomicU64,
}

/// Offers replaced while ledger nodes were downloading them: kept and served until no piece of them was asked for
/// `PIECE_STALL_SECS`. With blocks every 10-20 s an offer was replaced twice (every `SNAP_REFRESH` blocks, the one
/// before kept) before a 242-piece download finished, and every download stalled.
pub(crate) type Retired = Mutex<Vec<Arc<SnapCache>>>;

/// The most retired offers kept, newest first kept: each holds a full copy of the encoded weights, and a peer that asks
/// for one piece of every old offer within `PIECE_STALL_SECS` would otherwise keep all of them in memory.
pub const RETIRED_MAX: usize = 2;

fn recently_served(c: &SnapCache) -> bool {
    let at = c.served.load(std::sync::atomic::Ordering::Relaxed);
    at != 0 && crate::node::now().saturating_sub(at) <= PIECE_STALL_SECS
}

/// A ledger node's sync point and the pieces it holds.
pub struct SyncTarget {
    pub height: u32,
    pub id: [u8; 32],
    pub hashes: Vec<[u8; 32]>,
    pub pieces: Vec<Option<Vec<u8>>>,
    /// The session asked for the pieces now: one of `sources`.
    pub from: u64,
    /// Every session that offered this sync point (the same height, block id and piece hashes).
    pub sources: Vec<u64>,
    pub asked: Vec<bool>,
    /// When the sync point must be reached by.
    pub deadline: Instant,
    /// The last progress at the sync point (reaching it, or a piece).
    pub progress: Instant,
}

/// One sync point offered in the current round, with the sessions that offered it and their network groups.
pub struct Offer {
    pub height: u32,
    pub id: [u8; 32],
    pub hashes: Vec<[u8; 32]>,
    pub sources: Vec<(u64, Vec<u8>)>,
}

#[derive(Default)]
pub struct SyncState {
    pub target: Option<SyncTarget>,
    /// When the current round of `getwsnap` requests was opened.
    pub last_ask: Option<Instant>,
    /// The sessions asked in the current round, each answer counted once.
    pub asked: HashMap<u64, Instant>,
    /// The offers of the current round.
    pub offers: Vec<Offer>,
    /// When an ignored offer was last logged by default (`OFFER_LOG_SECS`).
    pub offer_logged: Option<Instant>,
    /// When a stuck round was last logged by default (`OFFER_LOG_SECS`).
    pub stuck_logged: Option<Instant>,
    /// Since when a plausible sync point has been offered by fewer network groups than required, across ask rounds
    /// (`sync_lone_after_secs`); cleared when a sync point is taken.
    pub lone_since: Option<Instant>,
}

/// Where a ledger node records the height of its installed sync point (LE32).
const SYNCPOINT_FILE: &str = "syncpoint.dat";
/// The height of the sync point it is connecting blocks towards (LE32), until the weights are installed.
const SYNCTARGET_FILE: &str = "synctarget.dat";
/// The installed sync weights: LE32 height, then the weights in the sync encoding.
const SYNCWEIGHTS_FILE: &str = "syncweights.dat";

/// The files of a ledger node's sync, removed with the chain on a resync.
pub(crate) const SYNC_FILES: [&str; 3] = [SYNCPOINT_FILE, SYNCTARGET_FILE, SYNCWEIGHTS_FILE];

fn read_le32(dir: &Path, file: &str) -> u32 {
    std::fs::read(dir.join(file)).ok().and_then(|b| b.get(..4)?.try_into().ok()).map_or(0, u32::from_le_bytes)
}

/// Writes `bytes` to `dir/name` so that a crash leaves either the old file or the whole new one: a temporary file,
/// fsync, rename over the name, then fsync of the directory (the node rules restarts).
pub(crate) fn write_durable(dir: &Path, name: &str, bytes: &[u8]) -> std::io::Result<()> {
    write_parts(dir, name, std::iter::once(bytes))
}

fn write_parts<'a>(dir: &Path, name: &str, parts: impl Iterator<Item = &'a [u8]>) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = dir.join(format!("{name}.tmp"));
    let written = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        for bytes in parts {
            f.write_all(bytes)?;
        }
        f.sync_all()
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, dir.join(name))?;
    #[cfg(unix)]
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

/// The recorded sync point height; 0 when the node never joined through one.
pub(crate) fn read_syncpoint(dir: &Path) -> u32 {
    read_le32(dir, SYNCPOINT_FILE)
}

/// The highest height whose block a restart replays without its attempt check: the pending sync point's and the
/// installed one's (the node rules).
pub(crate) fn replay_floor(dir: &Path) -> u32 {
    read_le32(dir, SYNCTARGET_FILE).max(read_syncpoint(dir))
}

/// The installed sync weights and their height, for a restart that replays the blocks before them.
pub(crate) fn read_sync_weights(dir: &Path) -> Option<(u32, std::fs::File)> {
    use std::io::Read;
    let mut file = std::fs::File::open(dir.join(SYNCWEIGHTS_FILE)).ok()?;
    let mut header = [0; 4];
    file.read_exact(&mut header).ok()?;
    let h = u32::from_le_bytes(header);
    (h > 0 && h == read_syncpoint(dir)).then_some((h, file))
}

/// Bitcoin Core's network group of an address: the /16 of an IPv4 address (an IPv4-mapped IPv6 address counts as
/// IPv4), the /32 of an IPv6 address.
pub fn netgroup(ip: IpAddr) -> Vec<u8> {
    let v4 = |a: std::net::Ipv4Addr| vec![4, a.octets()[0], a.octets()[1]];
    match ip {
        IpAddr::V4(a) => v4(a),
        IpAddr::V6(a) => match a.to_ipv4_mapped() {
            Some(m) => v4(m),
            None => {
                let o = a.octets();
                vec![6, o[0], o[1], o[2], o[3]]
            }
        },
    }
}

impl Node {
    /// The height up to which this node connected blocks without checking their winning attempts: its tip while it is
    /// below a sync point, then the sync point's height; 0 on a full node and on a ledger node that checked every
    /// block.
    pub fn unchecked_upto(&self) -> u32 {
        if !self.is_ledger() {
            return 0;
        }
        let at = self.synced_at.load(std::sync::atomic::Ordering::Relaxed);
        if self.tip_state().assumed { at.max(self.height()) } else { at }
    }

    /// Whether this node may announce or serve block `id`: only a block it checked itself, as Bitcoin Core relays
    /// only validated blocks. A syncing ledger node that passed on an unchecked block that proves forged would be
    /// banned by the full nodes it reached, and rightly so for anyone else.
    pub fn may_serve_block(&self, id: &[u8; 32]) -> bool {
        let upto = self.unchecked_upto();
        upto == 0 || self.height_of(id).is_some_and(|h| h > upto)
    }
}

/// Ledger sync diagnostics on stderr when `NB_TRACE_LEDGER` is set.
pub(crate) fn trace(what: &str) {
    if std::env::var_os("NB_TRACE_LEDGER").is_some() {
        eprintln!("sync trace: {what}");
    }
}

fn header(height: u32, id: &[u8; 32]) -> Vec<u8> {
    let mut p = height.to_le_bytes().to_vec();
    p.extend_from_slice(id);
    p
}

impl Node {
    fn sync_state(&self) -> Option<&Mutex<SyncState>> {
        self.ledger.as_ref().map(|l| &l.sync)
    }

    /// The highest sync point this node takes: its tip height plus twice the blocks the chain-average spacing allows
    /// since the tip's time (at least `SYNC_GAP`), plus `MAX_REORG`. The chain-average spacing does not depend on the
    /// lane count (K lanes at K times the spacing each).
    ///
    /// The spacing is the target's, or the average of this node's own checked chain over its last 144 blocks when
    /// that is shorter: early blocks come far faster than the target (the easy start), and with the target spacing a
    /// ledger node that fell behind refused every sync point of the real chain for hours (a test run: stuck at 21 of 147).
    pub fn plausible_sync_height(&self) -> u64 {
        let (own, tip_time, observed) = {
            let inner = self.lock_inner();
            let st = &inner.state;
            let own = st.height();
            let tip_time = st.tip_state().time;
            // Over up to the last 144 blocks, never from the genesis block (its time can be long before block 1).
            let k = own.saturating_sub(1).min(144);
            let observed = (k >= 2).then(|| tip_time.saturating_sub(st.block_at(own - k).header.time) / k as u64);
            (own, tip_time, observed)
        };
        let target = self.network.chain.target_spacing.max(1) as u64;
        let spacing = observed.map_or(target, |s| s.clamp(1, target));
        let elapsed = crate::node::now().saturating_sub(tip_time);
        own as u64 + (SYNC_GAP as u64).max(2 * elapsed / spacing) + MAX_REORG as u64
    }

    /// The highest height the chain's time schedule allows now, whatever the block times so far: the heights ASERT
    /// expects since the genesis time (`target_spacing` each, the chain average at any lane count) plus
    /// `SCHEDULE_LEAD_HALF_LIVES` half-lives of blocks, since each half-life of blocks ahead of the schedule doubles the
    /// difficulty. Honest blocks may come far faster than the target for a while (an easy start, or a network that sat
    /// idle and catches up), so a ledger node's own spacing can refuse the real chain's sync points; this bound cannot.
    pub fn schedule_cap(&self) -> u64 {
        let c = &self.network.chain;
        let spacing = c.target_spacing.max(1) as u64;
        let since = crate::node::now().saturating_sub(c.genesis_time);
        let half_life_blocks = (c.half_life.max(1) as u64).div_ceil(spacing);
        since / spacing + SCHEDULE_LEAD_HALF_LIVES * half_life_blocks
    }

    /// A ledger node that is new (its tip is the genesis block, and `peer_height` is at least `SYNC_GAP`) or `stuck`
    /// (its block checks were Unavailable for `STALE`) asks for a sync point: the first call opens a round, which asks
    /// session `peer` (the frame returned, for the caller to write) and every other full-node peer (sent here); later
    /// calls in the round ask a peer not asked yet. A node that keeps up with checked blocks never asks, whatever a
    /// peer's `version` claims.
    pub fn sync_request(&self, peer: u64, peer_height: u32, stuck: bool) -> Option<Vec<u8>> {
        let sync = self.sync_state()?;
        let height = self.height();
        if !stuck && (height != 0 || peer_height < SYNC_GAP) {
            return None;
        }
        let frame = encode_message(self.network.magic, CMD_GETWSNAP, &[]).ok()?;
        let others: Vec<u64> = self.peers.full_sessions().into_iter().filter(|id| *id != peer).collect();
        let mut s = sync.lock().expect("sync lock");
        if s.target.is_some() {
            return None;
        }
        let now = Instant::now();
        if s.last_ask.is_some_and(|t| t.elapsed().as_secs() < ask_valid_secs()) {
            if s.asked.contains_key(&peer) {
                return None;
            }
            s.asked.insert(peer, now);
            trace(&format!("asks session {peer} too for a sync point"));
            return Some(frame);
        }
        s.last_ask = Some(now);
        s.asked.clear();
        s.offers.clear();
        if stuck && s.stuck_logged.is_none_or(|t| t.elapsed().as_secs() >= OFFER_LOG_SECS) {
            s.stuck_logged = Some(now);
            eprintln!(
                "nb-node: ledger sync: blocks above height {height} cannot be checked yet (no update or weights from \
                 the peers): asking {} full-node peer(s) for a sync point",
                others.len() + 1
            );
        }
        s.asked.insert(peer, now);
        for id in &others {
            s.asked.insert(*id, now);
        }
        drop(s);
        trace(&format!(
            "asks sessions {peer} and {others:?} for a sync point (height {height}, peer {peer_height}, stuck {stuck})"
        ));
        self.peers.send_to(&others, &frame);
        Some(frame)
    }

    /// A full node's answer to `getwsnap`: its sync point (`LE32 height ‖ id ‖ LE32 n ‖ n piece hashes`).
    pub fn serve_getwsnap(&self) -> Option<Vec<u8>> {
        if self.is_ledger() {
            return None;
        }
        let height = self.height();
        // The offer's block must still be on the best chain: after a reorganisation to another block at the same height
        // (or below it) an offer of a block no longer there would be dropped by every ledger node at the sync point and
        // asked for again, only to get the same offer.
        let on_chain = |s: &SnapCache| {
            let inner = self.lock_inner();
            s.height <= inner.state.height() && inner.state.id_at(s.height) == s.id
        };
        let cache = {
            let mut c = self.wsnap.lock().expect("snapshot lock");
            let stale = |s: &SnapCache| {
                s.height + SNAP_REFRESH <= height
                    || s.height > height
                    || (s.height < height && s.made.elapsed().as_secs() >= SNAP_REFRESH_SECS)
                    || !on_chain(s)
            };
            if c.as_deref().is_none_or(stale) {
                let st = self.tip_state();
                let bytes = nb_chain::ledger::encode_weights(&st.model);
                let pieces: Vec<Vec<u8>> = bytes.chunks(SNAP_PIECE).map(<[u8]>::to_vec).collect();
                let hashes = pieces.iter().map(|p| *blake3::hash(p).as_bytes()).collect();
                // The offer before the previous one leaves `prev` now: kept while a download still uses it.
                if let Some(gone) = c.as_ref().and_then(|cur| cur.prev.clone()).filter(|g| recently_served(g)) {
                    self.wsnap_retired.lock().expect("retired offers").push(gone);
                }
                {
                    let mut retired = self.wsnap_retired.lock().expect("retired offers");
                    retired.retain(|r| recently_served(r));
                    let over = retired.len().saturating_sub(RETIRED_MAX);
                    retired.drain(..over);
                }
                // Only the one before is kept as `prev` (its own `prev` dropped).
                let prev = c.take().map(|old| match Arc::try_unwrap(old) {
                    // Moved when nothing else holds it (no copy of its pieces).
                    Ok(mut o) => {
                        o.prev = None;
                        Arc::new(o)
                    }
                    Err(old) => Arc::new(SnapCache {
                        height: old.height,
                        id: old.id,
                        pieces: old.pieces.clone(),
                        hashes: old.hashes.clone(),
                        made: old.made,
                        prev: None,
                        served: std::sync::atomic::AtomicU64::new(
                            old.served.load(std::sync::atomic::Ordering::Relaxed),
                        ),
                    }),
                });

                *c = Some(Arc::new(SnapCache {
                    height,
                    id: self.tip_id(),
                    pieces,
                    hashes,
                    made: Instant::now(),
                    prev,
                    served: std::sync::atomic::AtomicU64::new(0),
                }));
            }
            c.clone().expect("set above")
        };
        let mut p = header(cache.height, &cache.id);
        p.extend_from_slice(&(cache.hashes.len() as u32).to_le_bytes());
        for h in &cache.hashes {
            p.extend_from_slice(h);
        }
        encode_message(self.network.magic, CMD_WSNAPINFO, &p).ok()
    }

    /// A ledger node takes an offer from session `from` (its address as the peer set records it). `false` for a
    /// malformed payload.
    pub fn take_wsnapinfo(&self, p: &[u8], from: u64) -> bool {
        self.take_wsnapinfo_from(p, from, self.peers.ip_of(from))
    }

    /// As `take_wsnapinfo`, with the sender's address given (`None`: unknown, counted as a network group of its own).
    /// The offer counts only as the answer to this node's request to that session in the current round, for a height
    /// above its tip that is plausible; it becomes the sync point once `sync_min_sources` sessions in distinct network
    /// groups offered the same height, block id and piece hashes, or at once when it names the release's
    /// `assume_valid` anchor.
    ///
    /// Plausible: within `plausible_sync_height` (the node's own spacing since its tip), or, for an offer that at least
    /// two distinct network groups (and `sync_min_sources`) agree on, within `schedule_cap`. The second path is the
    /// real chain after fast blocks (an idle network catching up): a lone peer cannot use it, and no chain can lead the
    /// schedule by that much.
    pub fn take_wsnapinfo_from(&self, p: &[u8], from: u64, ip: Option<IpAddr>) -> bool {
        let Some(sync) = self.sync_state() else { return true };
        if p.len() < 40 {
            return false;
        }
        let height = u32::from_le_bytes(p[..4].try_into().expect("4 bytes"));
        let id: [u8; 32] = p[4..36].try_into().expect("32 bytes");
        let n = u32::from_le_bytes(p[36..40].try_into().expect("4 bytes")) as usize;
        if n == 0 || p.len() != 40 + 32 * n {
            return false;
        }
        let hashes: Vec<[u8; 32]> = p[40..].chunks(32).map(|c| c.try_into().expect("32 bytes")).collect();
        let tip = self.tip_state();
        let own = self.height();
        let usable = height > own || (height == own && tip.assumed && self.tip_id() == id);
        let plausible = height as u64 <= self.plausible_sync_height();
        let within_schedule = height as u64 <= self.schedule_cap();
        let mut s = sync.lock().expect("sync lock");
        // Only an answer to this node's own recent request to that peer: an unasked offer could otherwise switch a
        // synced node back to connecting blocks without their checks.
        let asked = s.asked.get(&from).is_some_and(|t| t.elapsed().as_secs() < ask_valid_secs());
        if !asked {
            trace(&format!("ignores an offer of height {height} from session {from} (not asked)"));
            return true;
        }
        s.asked.remove(&from);
        if !usable || (!plausible && !within_schedule) {
            trace(&format!(
                "ignores an offer of height {height} from session {from} (usable {usable}, plausible {plausible}, \
                 within the schedule {within_schedule})"
            ));
            if usable && s.offer_logged.is_none_or(|t| t.elapsed().as_secs() >= OFFER_LOG_SECS) {
                s.offer_logged = Some(Instant::now());
                eprintln!(
                    "nb-node: ledger sync: ignored a sync point offer at height {height}: beyond what the time \
                     schedule allows (at most {})",
                    self.schedule_cap()
                );
            }
            return true;
        }
        if let Some(t) = s.target.as_mut() {
            // The sync point held: an offer of the same one adds a source of its pieces.
            if t.height == height && t.id == id && t.hashes == hashes && !t.sources.contains(&from) {
                t.sources.push(from);
            }
            return true;
        }
        let group = ip.map_or_else(
            || {
                let mut g = vec![0xFF];
                g.extend_from_slice(&from.to_le_bytes());
                g
            },
            netgroup,
        );
        let at = match s.offers.iter().position(|o| o.height == height && o.id == id && o.hashes == hashes) {
            Some(at) => at,
            None => {
                s.offers.push(Offer { height, id, hashes, sources: Vec::new() });
                s.offers.len() - 1
            }
        };
        let groups = {
            let o = &mut s.offers[at];
            if !o.sources.iter().any(|(sid, _)| *sid == from) {
                o.sources.push((from, group));
            }
            let mut g: Vec<&Vec<u8>> = o.sources.iter().map(|(_, g)| g).collect();
            g.sort();
            g.dedup();
            g.len()
        };
        let anchored = self.network.assume_valid == Some((height, id));
        // Past the node's own spacing, only an offer that independent full nodes agree on (at least two groups).
        let needed =
            if plausible { self.network.sync_min_sources.max(1) } else { self.network.sync_min_sources.max(2) };
        // A plausible offer heard from too few groups for `sync_lone_after_secs` is taken (a single full node in reach:
        // often on the testnet, and at a network's start). The weights are still checked against the chain's commitment before they are installed.
        let mut lone = false;
        if groups < needed && !anchored {
            let wait = self.network.sync_lone_after_secs.filter(|_| plausible);
            let since = *s.lone_since.get_or_insert_with(Instant::now);
            match wait {
                Some(w) if since.elapsed().as_secs() >= w => lone = true,
                _ => {
                    trace(&format!(
                        "offer of height {height} from session {from}: {groups} network group(s) so far (alone for {}                          s)",
                        since.elapsed().as_secs()
                    ));
                    return true;
                }
            }
        }
        s.lone_since = None;
        let offer = s.offers.swap_remove(at);
        s.offers.clear();
        let sources: Vec<u64> = offer.sources.iter().map(|(sid, _)| *sid).collect();
        trace(&format!("takes sync point {height} ({n} pieces) from sessions {sources:?} at height {own}"));
        eprintln!(
            "nb-node: ledger sync: takes the sync point at height {height} from {} network group(s){}",
            groups,
            if lone {
                " (no other source offered it within the wait)"
            } else if plausible {
                ""
            } else {
                " (blocks came faster than this node's own spacing: agreed by several sources)"
            }
        );
        let now = Instant::now();
        let to_go = height.saturating_sub(own) as u64;
        // Node policy; NB_SYNC_REACH_SECS overrides the base (tests).
        let base = std::env::var("NB_SYNC_REACH_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(REACH_BASE_SECS);
        let deadline = now + std::time::Duration::from_millis(base * 1000 + to_go * PER_BLOCK_MS);
        s.target = Some(SyncTarget {
            height,
            id,
            pieces: vec![None; n],
            asked: vec![false; n],
            hashes: offer.hashes,
            from: sources[0],
            sources,
            deadline,
            progress: now,
        });
        drop(s);
        // A restart replays the blocks up to here without their attempt checks.
        let _ = write_durable(&self.data_dir, SYNCTARGET_FILE, &height.to_le_bytes());
        true
    }

    /// A plausible sync point heard from too few network groups is waiting out `sync_lone_after_secs`: the node keeps
    /// asking, so the offer is heard again once the wait is over.
    pub fn sync_lone_waiting(&self) -> bool {
        self.network.sync_lone_after_secs.is_some()
            && self.sync_state().is_some_and(|s| {
                let s = s.lock().expect("sync lock");
                s.target.is_none() && s.lone_since.is_some()
            })
    }

    /// The height of the installed sync point (0 without one).
    pub fn sync_point(&self) -> u32 {
        self.synced_at.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The sync point height, if the node is below one.
    pub fn sync_height(&self) -> Option<u32> {
        self.sync_state()?.lock().expect("sync lock").target.as_ref().map(|t| t.height)
    }

    /// At the sync point: the piece requests to send to the serving session (up to four in flight). Drops the sync
    /// point when the chain reached its height with another block; moves to the next session that offered it when
    /// pieces stop coming.
    pub fn sync_piece_requests(&self) -> Option<(u64, Vec<Vec<u8>>)> {
        let sync = self.sync_state()?;
        let (height, tip_id, tip) = (self.height(), self.tip_id(), self.tip_state());
        let mut s = sync.lock().expect("sync lock");
        let t = s.target.as_mut()?;
        if height < t.height {
            if Instant::now() > t.deadline {
                trace(&format!("drops sync point {}: not reached in time (at {height})", t.height));
                s.target = None; // not reached in time: a fake or unreachable sync point
            }
            return None;
        }
        if height > t.height || tip_id != t.id || !tip.assumed {
            trace(&format!(
                "drops sync point {}: at {height}, same block {}, tip assumed {}",
                t.height,
                tip_id == t.id,
                tip.assumed
            ));
            s.target = None;
            return None;
        }
        // At the sync point the weights' exact size is known from the tip's shape: any other piece count is refused
        // before a byte is fetched.
        let want = nb_chain::ledger::weights_len(tip.model.profile()).div_ceil(SNAP_PIECE);
        if t.pieces.len() != want {
            trace(&format!("drops sync point {}: {} pieces offered, {want} fit", t.height, t.pieces.len()));
            s.target = None;
            return None;
        }
        let stall =
            std::env::var("NB_SYNC_PIECE_STALL_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(PIECE_STALL_SECS);
        if t.progress.elapsed().as_secs() >= stall.max(1) {
            let next = t.sources.iter().position(|x| *x == t.from).map(|i| i + 1).unwrap_or(0);
            let Some(&other) = t.sources.get(next) else {
                trace(&format!("drops sync point {}: no piece for {stall} s from any source", t.height));
                s.target = None;
                return None;
            };
            trace(&format!("sync point {}: session {} stalled, asks session {other}", t.height, t.from));
            t.from = other;
            t.progress = Instant::now();
            for (a, p) in t.asked.iter_mut().zip(&t.pieces) {
                if p.is_none() {
                    *a = false;
                }
            }
        }
        let in_flight = t.asked.iter().zip(&t.pieces).filter(|(a, p)| **a && p.is_none()).count();
        let mut frames = Vec::new();
        for i in 0..t.pieces.len() {
            if frames.len() + in_flight >= IN_FLIGHT {
                break;
            }
            if !t.asked[i] {
                t.asked[i] = true;
                let mut p = header(t.height, &t.id);
                p.extend_from_slice(&(i as u32).to_le_bytes());
                if let Ok(f) = encode_message(self.network.magic, CMD_GETWSNAPPC, &p) {
                    frames.push(f);
                }
            }
        }
        if !frames.is_empty() {
            trace(&format!("asks session {} for {} pieces of sync point {}", t.from, frames.len(), t.height));
        }
        Some((t.from, frames))
    }

    /// The piece count of the sync point named by `key` (`LE32 height ‖ id`) among the offers held; 0 if none.
    pub fn offered_pieces(&self, key: &[u8]) -> usize {
        let Some(current) = self.wsnap.lock().expect("snapshot lock").clone() else { return 0 };
        let matches = |c: &SnapCache| key.len() == 36 && key[..4] == c.height.to_le_bytes() && key[4..] == c.id;
        if matches(&current) {
            current.pieces.len()
        } else {
            current.prev.as_deref().filter(|c| matches(c)).map_or(0, |c| c.pieces.len())
        }
    }

    /// A full node's answer to `getwsnappc` (`LE32 height ‖ id ‖ LE32 piece`): the piece when it is of the sync point
    /// it offered.
    pub fn serve_getwsnappc(&self, p: &[u8]) -> Option<Vec<u8>> {
        if p.len() != 40 {
            return None;
        }
        let current = self.wsnap.lock().expect("snapshot lock").clone()?;
        let height = u32::from_le_bytes(p[..4].try_into().ok()?);
        let piece = u32::from_le_bytes(p[36..40].try_into().ok()?) as usize;
        let matches = |c: &SnapCache| height == c.height && p[4..36] == c.id;
        let cache = if matches(&current) {
            current
        } else if let Some(prev) = current.prev.clone().filter(|c| matches(c)) {
            prev
        } else if let Some(r) = self.wsnap_retired.lock().expect("retired offers").iter().find(|c| matches(c)).cloned()
        {
            r
        } else {
            trace(&format!("cannot serve a piece of sync point {height}: offers {} now", current.height));
            return None;
        };
        cache.served.store(crate::node::now(), std::sync::atomic::Ordering::Relaxed);
        let mut out = p.to_vec();
        out.extend_from_slice(cache.pieces.get(piece)?);
        encode_message(self.network.magic, CMD_WSNAPPC, &out).ok()
    }

    /// A ledger node takes a piece. `Err` names a fault of the sender (a piece that does not match its hash, or
    /// weights that do not match the chain), which bans it; `Ok(true)` when the weights were installed. A sync point
    /// that cannot be used for another reason (the tip moved, the release's anchors) is dropped without a ban.
    pub fn take_wsnappc(&self, p: &[u8]) -> Result<bool, String> {
        let Some(sync) = self.sync_state() else { return Ok(false) };
        if p.len() < 40 {
            return Err("short piece".into());
        }
        let height = u32::from_le_bytes(p[..4].try_into().expect("4 bytes"));
        let piece = u32::from_le_bytes(p[36..40].try_into().expect("4 bytes")) as usize;
        let bytes = {
            let mut s = sync.lock().expect("sync lock");
            let Some(t) = s.target.as_mut() else { return Ok(false) };
            if height != t.height || p[4..36] != t.id || piece >= t.pieces.len() || !t.asked[piece] {
                return Ok(false); // not a piece this node asked for
            }
            if t.pieces[piece].is_some() {
                return Ok(false); // already held (a late answer of a stalled source)
            }
            t.progress = Instant::now();
            if *blake3::hash(&p[40..]).as_bytes() != t.hashes[piece] {
                s.target = None;
                return Err("a sync piece does not match its hash".into());
            }
            t.pieces[piece] = Some(p[40..].to_vec());
            if t.pieces.iter().any(Option::is_none) {
                return Ok(false);
            }
            trace(&format!("has every piece of sync point {}", t.height));
            let bytes = std::mem::take(&mut t.pieces);
            s.target = None;
            bytes
        };
        // The release's anchors (as Bitcoin Core's assumevalid and minimum chain work): not the sender's fault.
        if let Some((h, id)) = self.network.assume_valid
            && height >= h
            && self.block_at(h).map(|b| b.id()) != Some(id)
        {
            return Ok(false);
        }
        if self.chain_work() < self.network.min_chain_work {
            return Ok(false);
        }
        let profile = self.tip_state().model.profile().clone();
        let pieces = || bytes.iter().map(|b| b.as_deref().expect("all pieces present"));
        let stream = PieceReader { chunks: pieces(), current: &[] };
        let weights = nb_chain::ledger::read_weights(&profile, stream).ok_or("the sync weights do not decode")?;
        let mut inner = self.lock_inner();
        if inner.state.height() != height {
            trace(&format!("cannot install at {height}: the tip is at {}", inner.state.height()));
            return Ok(false);
        }
        let r = inner.state.install_sync_weights(weights).map(|()| true).map_err(|e| e.to_string());
        drop(inner);
        if r.is_ok() {
            let at = self.synced_at.fetch_max(height, std::sync::atomic::Ordering::Relaxed).max(height);
            // A restart replays up to here without attempt checks and installs the same weights again. The weights
            // go to disk first and durably: `syncpoint.dat` must never name a height whose weights are not on disk.
            let header = height.to_le_bytes();
            if write_parts(&self.data_dir, SYNCWEIGHTS_FILE, std::iter::once(header.as_slice()).chain(pieces())).is_ok()
            {
                let _ = write_durable(&self.data_dir, SYNCPOINT_FILE, &at.to_le_bytes());
                let _ = std::fs::remove_file(self.data_dir.join(SYNCTARGET_FILE));
            }
        }
        trace(&format!("installs the weights at {height}: {r:?}"));
        r
    }
}

struct PieceReader<'a, I> {
    chunks: I,
    current: &'a [u8],
}
impl<'a, I: Iterator<Item = &'a [u8]>> std::io::Read for PieceReader<'a, I> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while self.current.is_empty() {
            let Some(chunk) = self.chunks.next() else { return Ok(0) };
            self.current = chunk;
        }
        self.current.read(buf)
    }
}
