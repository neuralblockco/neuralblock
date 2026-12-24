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
//! Peer heights play only a bounded part (unlike Bitcoin Core, where they play none): they are claims, and counting them
//! without a bound let peers announcing heights the node could not reach hold it without work for as long as they
//! stayed connected. Here two peers from different addresses ahead by more than two blocks hold the work while the
//! node's height moves, and for at most `AHEAD_HOLD_SECS` without progress: a node restored from older data otherwise
//! gave work on its stale tip and its miners built a branch the network had left (testnet: 43 blocks). A node a few blocks behind with a recent tip gives work at once, as Bitcoin Core does; it catches up while
//! its miners work, and the reorg rules decide between branches. On mainnet a node with no connection gives no work
//! either (Bitcoin Core's and btcd's "not connected").
//!
//! Bitcoin Core skips these checks on every test chain; here only regtest skips them (tests drive single nodes, and
//! library use leaves the gate off), while testnet keeps them: it rehearses mainnet. Unlike some implementations, a
//! node at height 0 is not exempt: the genesis block's time is the launch time, so a launch passes the tip-age rule.
//! `--mine-while-behind` turns the gate off.

/// Blocks a peer may be ahead before it counts as ahead (a block or two in flight is normal).
pub const AHEAD_BLOCKS: u32 = 2;
/// Peers, from different addresses, that must be ahead for the node to give no work.
pub const AHEAD_PEERS: usize = 2;
/// Seconds without a new block after which peers' heights no longer hold the work (claims not backed by blocks).
pub const AHEAD_HOLD_SECS: u64 = 300;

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
        // Peers ahead: at least `AHEAD_PEERS` peers from different addresses report a chain more than `AHEAD_BLOCKS`
        // above this node's tip. Mining on the tip meanwhile builds a branch the network has left (a node restored from
        // older data gave work on its stale tip and mined 43 blocks of its own). One peer's claim never holds the work.
        // Heights are only claims, so the hold lasts while the node is catching up: as long as its height moves, or for
        // `AHEAD_HOLD_SECS` without progress; then the claims were not backed by blocks and work is given again (peers
        // announcing heights the node could not reach must not hold it without work).
        let height = self.height();
        let ahead = self.peers.peers_ahead(height, AHEAD_BLOCKS);
        let hold = {
            let mut progress = self.ahead_progress.lock().expect("ahead progress");
            let (hold, next) = ahead_hold(ahead, height, *progress, now);
            *progress = next;
            hold
        };
        if hold {
            return Some(format!(
                "{ahead} peers report a chain more than {AHEAD_BLOCKS} blocks above this node's tip (height {height}): no \
                 mining work while it fetches and checks it"
            ));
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

/// The decision of the peers-ahead hold: `ahead` peers (distinct addresses) above the tip by more than `AHEAD_BLOCKS`,
/// the node at `height` at time `now`, `progress` the height and time of the node's last move while held. Returns
/// whether to hold the work and the progress to keep.
pub fn ahead_hold(ahead: usize, height: u32, progress: Option<(u32, u64)>, now: u64) -> (bool, Option<(u32, u64)>) {
    if ahead < AHEAD_PEERS {
        return (false, None);
    }
    match progress {
        Some((h, since)) if h == height => (now.saturating_sub(since) < AHEAD_HOLD_SECS, Some((h, since))),
        _ => (true, Some((height, now))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peers_ahead_hold_the_work_while_the_node_catches_up_and_never_for_good() {
        // One address (or none) ahead: never held (a single peer's claim, or many sessions of one address).
        assert_eq!(ahead_hold(1, 100, None, 0), (false, None));
        // Two addresses ahead: held, the clock starts.
        let (hold, p) = ahead_hold(2, 100, None, 1_000);
        assert!(hold);
        // Catching up (the height moves): held, the clock restarts at each move.
        let (hold, p) = ahead_hold(2, 120, p, 1_000 + AHEAD_HOLD_SECS - 1);
        assert!(hold);
        assert_eq!(p, Some((120, 1_000 + AHEAD_HOLD_SECS - 1)));
        // No progress for AHEAD_HOLD_SECS: claims not backed by blocks, work is given (heights the node cannot reach must
        // not hold it without work for good).
        let since = 1_000 + AHEAD_HOLD_SECS - 1;
        assert!(ahead_hold(2, 120, p, since + AHEAD_HOLD_SECS - 1).0, "still within the hold");
        let (hold, p) = ahead_hold(2, 120, p, since + AHEAD_HOLD_SECS);
        assert!(!hold, "stalled for the whole hold: work again");
        assert!(!ahead_hold(6, 120, p, since + 10 * AHEAD_HOLD_SECS).0, "and it stays given while nothing moves");
        // The peers fall back (or the node caught up): the hold ends and forgets its clock.
        assert_eq!(ahead_hold(0, 140, p, since + 20 * AHEAD_HOLD_SECS), (false, None));
    }
}
