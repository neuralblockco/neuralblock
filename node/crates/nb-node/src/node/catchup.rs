//! No mining work while the node is catching up, as Bitcoin Core refuses `getblocktemplate` during its initial block
//! download. A node that hands out work on a tip its peers have long passed has its miners build a branch of their own:
//! blocks the network never takes, and past the reorg limit a branch the node itself can never leave. Local policy
//! only: no rule here affects consensus.
//!
//! The node is behind when either holds:
//! - a peer that completed the handshake has shown a height more than one block above the tip (one block may be in
//!   flight), as Bitcoin Core compares its blocks with the best header it knows;
//! - the tip is older than `MAX_TIP_AGE` (Bitcoin Core's `DEFAULT_MAX_TIP_AGE`, 24 hours), until the node first catches
//!   up: from then on only the first rule applies, as Bitcoin Core latches the end of its initial download.
//!
//! On mainnet a node with no peer at all gives no work either (Bitcoin Core's "not connected"). The daemon turns the
//! gate on for mainnet and testnet; regtest and library use (tests that drive one node alone) leave it off, and
//! `--mine-while-behind` turns it off for an operator who knows better (a peer that shows heights it never serves, a
//! network whose miners all stopped for more than a day).

use std::sync::atomic::Ordering;

use super::Node;

/// Seconds: a tip older than this means the node has not caught up yet (Bitcoin Core's `DEFAULT_MAX_TIP_AGE`).
pub const MAX_TIP_AGE: u64 = 24 * 3600;

impl Node {
    /// Turns the catch-up gate on or off (`--mine-while-behind` turns it off).
    pub fn set_catchup_gate(&self, on: bool) {
        self.catchup_gate.store(on, Ordering::Relaxed);
    }

    /// Why the node gives no mining work now, or `None` when it may: it is behind its peers or its tip is too old
    /// (module comment). `now` is Unix seconds.
    pub fn behind(&self, now: u64) -> Option<String> {
        if !self.catchup_gate.load(Ordering::Relaxed) {
            return None;
        }
        let (height, time) = {
            let inner = self.lock_inner();
            (inner.state.height(), inner.state.tip().header.time)
        };
        if self.network.name == "mainnet" && self.peers.is_empty() {
            return Some("no peer: no mining work until the node is connected".into());
        }
        let best = self.peers.best_peer_height();
        if best > height.saturating_add(1) {
            return Some(format!(
                "behind the network (height {height}, a peer shows {best}): no mining work until the node catches up"
            ));
        }
        if !self.caught_up.load(Ordering::Relaxed) {
            if now > time.saturating_add(MAX_TIP_AGE) {
                return Some(format!(
                    "the tip (height {height}) is {} h old: no mining work until the node catches up \
                     (--mine-while-behind to mine on it anyway)",
                    (now - time) / 3600
                ));
            }
            self.caught_up.store(true, Ordering::Relaxed);
        }
        None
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
            (None, true) => eprintln!("nb-node: caught up: mining work resumes"),
            _ => {}
        }
        why
    }
}
