//! No mining work during the initial sync, as Bitcoin Core's `getblocktemplate` (rpc/mining.cpp) and btcd's: a template
//! is refused while the node is not connected or is still syncing. A node that hands out work on a tip the network has
//! long passed has its miners build a branch of their own: blocks the network never takes, and past the reorg limit a
//! branch the node itself can never leave. Local policy only: no rule here affects consensus.
//!
//! The initial sync: the node is in it from start-up until all of these hold, then leaves it for good (latched, checked
//! at every new tip), as Bitcoin Core's `IsInitialBlockDownload`:
//! - its tip is recent: not older than the maximum tip age (Bitcoin Core's and btcd's 24 hours, `-maxtipage`);
//! - it has passed the release's last checkpoint (btcd: not current below the latest checkpoint);
//! - it has a peer that completed the handshake, so it knows a height to sync to, and `SYNC_SETTLE_SECS` have passed
//!   since the first one did, so its other peers have answered too: before they answer, a node that restarted behind
//!   would otherwise see no peer ahead, or only a lagging one, and leave at once (btcd: no sync peer, so probably
//!   current);
//! - it has reached the sync height: more than half of its distinct peers at or above its own height are at most one
//!   block (in flight) above it. Two sessions with the same `version` nonce are one node, counted once; peers below it
//!   are syncing themselves and say nothing about whether it is behind.
//!   Its own height counts only blocks it checked in full, every listed share replayed. btcd is not current below its
//!   sync peer's height; Bitcoin Core 0.10-0.13 stayed in its initial download while more than 144 blocks below
//!   its best header. The margin is one block because checking a block takes seconds to minutes here, and on a young
//!   chain every block is recent. Peer heights are claims (headers are not work-checked at relay): with three or
//!   more peers, one showing more than the rest cannot hold the node; with two, both must be reached (the safe side:
//!   not mining until `--mine-while-behind`).
//!
//! Once left, peer heights no longer count: a node that has caught up keeps giving work whatever its peers show, and
//! only the reorg rules decide between branches. A node that cannot reach the sync height (its peers show a branch it
//! does not follow) stays in it and says why in `getinfo`; `--mine-while-behind` releases it. On mainnet a node with no
//! connection gives no work either (Bitcoin Core's and btcd's "not connected").
//!
//! Bitcoin Core skips these checks on every test chain; here only regtest skips them (tests drive single nodes, and
//! library use leaves the gate off), while testnet keeps them: it rehearses mainnet. Unlike some implementations, a
//! node at height 0 is not exempt: the genesis block's time is the launch time, so a launch passes the tip-age rule.

use std::sync::atomic::Ordering;

use super::Node;

/// Seconds: a tip older than this means the node is still in its initial sync (Bitcoin Core's `DEFAULT_MAX_TIP_AGE`).
pub const MAX_TIP_AGE: u64 = 24 * 3600;

/// Seconds after the first peer's handshake before the node may leave its initial sync: its other peers (the seeds and
/// nodes it dialled at start) answer meanwhile.
pub const SYNC_SETTLE_SECS: u64 = 30;

impl Node {
    /// Turns the gate on or off (`--mine-while-behind` turns it off).
    pub fn set_catchup_gate(&self, on: bool) {
        self.catchup_gate.store(on, Ordering::Relaxed);
    }

    /// How long the node waits for its other peers after the first handshake (`SYNC_SETTLE_SECS` by default; tests).
    pub fn set_sync_settle(&self, wait: std::time::Duration) {
        self.sync_settle_ms.store(wait.as_millis() as u64, Ordering::Relaxed);
    }

    /// The maximum tip age in seconds (`--max-tip-age`, Bitcoin Core's `-maxtipage`; `MAX_TIP_AGE` by default).
    pub fn set_max_tip_age(&self, secs: u64) {
        self.max_tip_age.store(secs, Ordering::Relaxed);
    }

    /// Why the node is still in its initial sync at Unix time `now`, or `None` once it has left it. It leaves it for
    /// good (latched) the first time the tip is recent, the last checkpoint is passed and the sync height is reached.
    pub fn initial_sync(&self, now: u64) -> Option<String> {
        if self.caught_up.load(Ordering::Relaxed) {
            return None;
        }
        let (height, time) = {
            let inner = self.lock_inner();
            (inner.state.height(), inner.state.tip().header.time)
        };
        let max_age = self.max_tip_age.load(Ordering::Relaxed);
        if now > time.saturating_add(max_age) {
            return Some(format!("the tip (height {height}) is {} h old", (now - time) / 3600));
        }
        let checkpoint = self.last_checkpoint();
        if height < checkpoint {
            return Some(format!("height {height} is below the last checkpoint ({checkpoint})"));
        }
        if self.peers.handshaken() == 0 {
            return Some(format!("height {height}, waiting for a peer to show its height"));
        }
        let first =
            *self.first_peer_at.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(std::time::Instant::now);
        // Heights past the schedule bound (blocks the chain cannot have yet) are not counted: peers announcing them
        // would otherwise hold a new node in its initial sync for as long as they stay connected.
        let cap = u32::try_from(self.schedule_cap()).unwrap_or(u32::MAX);
        let target = self.peers.sync_height(height, cap);
        if target > height.saturating_add(1) {
            return Some(format!("height {height}, while most peers show {target}"));
        }
        let settle = std::time::Duration::from_millis(self.sync_settle_ms.load(Ordering::Relaxed));
        if first.elapsed() < settle {
            return Some(format!("height {height}, waiting {} s for the other peers to answer", settle.as_secs()));
        }
        self.caught_up.store(true, Ordering::Relaxed);
        eprintln!("nb-node: leaving the initial sync at height {height} (latched)");
        None
    }

    /// Why the node gives no mining work now, or `None` when it may: not connected (mainnet) or in its initial sync.
    /// `now` is Unix seconds.
    pub fn behind(&self, now: u64) -> Option<String> {
        if !self.catchup_gate.load(Ordering::Relaxed) {
            return None;
        }
        if self.network.name == "mainnet" && self.peers.is_empty() {
            return Some("not connected: no mining work without a peer".into());
        }
        self.initial_sync(now)
            .map(|why| format!("in initial sync and waiting for blocks ({why}): no mining work until it catches up"))
    }

    /// `behind`, logged once per change: the operator sees when the node stops and resumes giving work, and the miners
    /// stop their last job when it stops.
    pub(crate) fn behind_logged(&self, now: u64) -> Option<String> {
        let why = self.behind(now);
        let was = self.held_back.swap(why.is_some(), Ordering::Relaxed);
        match (&why, was) {
            (Some(w), false) => {
                eprintln!("nb-node: mining work held: {w}");
                // The miners stop their last job: on a tip the network has passed, it only builds a branch of theirs.
                self.miners.broadcast(&nb_work::frame(nb_work::MSG_STOP, &[]));
            }
            (None, true) => eprintln!("nb-node: mining work resumes"),
            _ => {}
        }
        why
    }
}
