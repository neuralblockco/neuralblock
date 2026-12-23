//! No mining work during the initial sync, as Bitcoin Core's `getblocktemplate` (rpc/mining.cpp) and btcd's: a template
//! is refused while the node is not connected or is still syncing. A node that hands out work on a tip the network has
//! long passed has its miners build a branch of their own: blocks the network never takes, and past the reorg limit a
//! branch the node itself can never leave. Local policy only: no rule here affects consensus.
//!
//! The initial sync is Bitcoin Core's `IsInitialBlockDownload`: the node is in it from start-up until both of these
//! hold, then leaves it for good (latched, checked at every new tip, as `UpdateIBDStatus`):
//! - its tip is recent: not older than the maximum tip age (Bitcoin Core's and btcd's 24 hours, `-maxtipage`);
//! - it has passed the release's last checkpoint (in place of Bitcoin Core's minimum chain work; btcd: not current
//!   below the latest checkpoint).
//!
//! Peer heights play no part, as in Bitcoin Core: they are claims a peer makes in its `version` message, and counting
//! them let peers announcing heights the node could not reach hold it without work for as long as they stayed
//! connected. A node a few blocks behind with a recent tip gives work at once, as Bitcoin Core does; it catches up while
//! its miners work, and the reorg rules decide between branches. On mainnet a node with no connection gives no work
//! either (Bitcoin Core's and btcd's "not connected").
//!
//! Bitcoin Core skips these checks on every test chain; here only regtest skips them (tests drive single nodes, and
//! library use leaves the gate off), while testnet keeps them: it rehearses mainnet. Unlike some implementations, a
//! node at height 0 is not exempt: the genesis block's time is the launch time, so a launch passes the tip-age rule.
//! `--mine-while-behind` turns the gate off.

use std::sync::atomic::Ordering;

use super::Node;

/// Seconds: a tip older than this means the node is still in its initial sync (Bitcoin Core's `DEFAULT_MAX_TIP_AGE`).
pub const MAX_TIP_AGE: u64 = 24 * 3600;

impl Node {
    /// Turns the gate on or off (`--mine-while-behind` turns it off).
    pub fn set_catchup_gate(&self, on: bool) {
        self.catchup_gate.store(on, Ordering::Relaxed);
    }

    /// The maximum tip age in seconds (`--max-tip-age`, Bitcoin Core's `-maxtipage`; `MAX_TIP_AGE` by default).
    pub fn set_max_tip_age(&self, secs: u64) {
        self.max_tip_age.store(secs, Ordering::Relaxed);
    }

    /// Why the node is still in its initial sync at Unix time `now`, or `None` once it has left it. It leaves it for
    /// good (latched) the first time the tip is recent and the last checkpoint is passed.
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
        self.caught_up.store(true, Ordering::Relaxed);
        eprintln!("nb-node: leaving the initial sync at height {height} (latched)");
        None
    }

    /// Why the node gives no mining work now, or `None` when it may: not connected (mainnet) or in its initial sync.
    /// `now` is Unix seconds.
    pub fn behind(&self, now: u64) -> Option<String> {
        // Stored blocks above the state file not checked yet: the tip is not the node's real tip (every network).
        let deferred = self.deferred_count();
        if deferred > 0 {
            return Some(format!(
                "checking {deferred} stored block(s) on the remote verifiers first: no mining work until then"
            ));
        }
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
