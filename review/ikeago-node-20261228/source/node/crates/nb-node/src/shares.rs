// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Share records at the node: the ones its miners find and the ones its peers relay
//! with `shares`.
//!
//! A share is bound to the parent of its header, so a record is valid for a
//! parent whatever the block that wins the round. The node keeps the records of
//! two parents, the tip and the parent of the tip; the job for a child of the
//! tip lists the records of the second. Every record is evaluated once (one
//! ticket) and relayed once. Local policy only: no rule here affects consensus.

use nb_block::Target;
use nb_chain::block::ShareRecord;
use nb_chain::params::share_target;

use crate::budget::TokenBucket;
use crate::evidence::Evidence;
use crate::node::{Node, NodeError, NodeInner};

impl Node {
    /// The job a session works on: the newest job while it is on the tip and younger than `JOB_REFRESH_SECS`, or a
    /// new one. Sessions share it, each with its own extranonce.
    pub fn current_job(&self, miner_lock: [u8; 32], lane: u8, now: u64) -> Result<u64, String> {
        if self.is_ledger() {
            return Err("a ledger node cannot mine: it holds no bound sum".into());
        }
        if let Some(why) = self.behind_logged(now) {
            return Err(why);
        }
        let r = {
            let mut inner = self.lock_inner();
            let NodeInner { state, mempool, work, .. } = &mut *inner;
            match work.current(&state.tip_id(), lane, now, crate::node::JOB_REFRESH_SECS) {
                Some(id) if work.job(id).is_some_and(|t| t.txs[0].outputs[0].lock_data == miner_lock) => Ok(id),
                _ => work.make_job(state, mempool, miner_lock, lane, now),
            }
        };
        self.compute_wanted_commitment();
        r
    }

    /// Records a share a miner found on job `id` for the share list of a later
    /// block and relays it to the peers. True when the record is new.
    pub fn accept_share(&self, id: u64, extranonce: &[u8], time: u64, nonce: u64) -> Result<bool, String> {
        // The shape checks and what the ticket needs are taken under the node lock; the attempt runs without it (as in
        // `forge_block`), and the round is checked again under the lock before the record is kept.
        let (share, params, check) = {
            let inner = self.lock_inner();
            let share = inner.work.share_check(id, extranonce, time, nonce)?;
            (share, inner.state.params.clone(), inner.state.verify_pow)
        };
        if check {
            let t0 = std::time::Instant::now();
            // Into the round's resident running sum when the evaluator keeps one (the node rules).
            let o = match params.round_add(&share.parent, &share.on, share.height, &[(share.key, share.lane)]) {
                Some(o) if o.len() == 1 => o[0],
                _ => params.outcome(&share.on, share.height, share.lane, &share.key),
            };
            let passed = share.share_target.admits(&o.ticket);
            let valid =
                passed || !params.refusal_holds(&share.on, share.height, share.lane, &share.key, &share.share_target);
            self.note_replay(t0.elapsed(), 1, 0);
            if !valid {
                return Err("the ticket is above the share target".into());
            }
            // A cached verdict (with `hmax` only when it is the evaluator's own result): a block that lists this
            // record does not count it as unseen.
            self.cache_verdict(share.parent, share.key, share.record.lane, passed.then_some(o.hmax));
        }
        let new = {
            let mut inner = self.lock_inner();
            if inner.state.share_round(&share.parent).is_none() {
                // The chain moved two blocks or reorganised meanwhile: no block can list the record any more.
                return Ok(false);
            }
            let NodeInner { state, work, .. } = &mut *inner;
            work.keep_share(&state.params, &share)
        };
        match new {
            Some((parent, record)) => {
                self.announce_shares(&parent, &[record], None);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Records the share records of a `shares` message of a peer, whose headers
    /// have the parent `parent`. A parent that is neither the tip nor the parent
    /// of the tip is ignored. A record already kept costs nothing; every other
    /// one costs a ticket evaluation and a token of `budget` per model evaluated.
    /// The records that are new are relayed to the other peers
    /// (all except the session `from`). Returns how many were new. A record
    /// whose ticket is above the share target is an `Err(BadProof)`: the caller
    /// bans the peer, as for a block with an invalid share.
    /// How many of `records` the node holds for the round of `parent` (each passed its checks when it was kept); `None`
    /// when that round is no longer live (the parent is neither the tip nor the tip's parent).
    pub fn held_share_records(&self, parent: &[u8; 32], records: &[ShareRecord]) -> Option<usize> {
        let inner = self.lock_inner();
        inner.state.share_round(parent)?;
        let mut held: Vec<&ShareRecord> = records.iter().filter(|r| inner.work.has_record(parent, r)).collect();
        held.sort_unstable();
        held.dedup();
        Some(held.len())
    }

    pub fn accept_peer_shares(
        &self,
        parent: [u8; 32],
        records: &[ShareRecord],
        mut budget: Option<&mut TokenBucket>,
        from: Option<u64>,
    ) -> Result<usize, NodeError> {
        // A ledger node replays no share: it neither keeps nor relays them.
        if self.is_ledger() {
            return Ok(0);
        }
        let (st, h, params, fresh) = {
            let inner = self.lock_inner();
            let Some((st, h)) = inner.state.share_round(&parent) else {
                return Ok(0);
            };
            let mut fresh: Vec<ShareRecord> =
                records.iter().filter(|r| !inner.work.has_record(&parent, r)).copied().collect();
            fresh.sort_unstable();
            fresh.dedup();
            (st, h, inner.state.params.clone(), fresh)
        };
        if fresh.is_empty() {
            return Ok(0);
        }
        // The node lock is released: waiting for tokens and the attempts take time.
        let ratio = params.share_ratio(st.stacked, h);
        // The shape checks and the budget, record by record; then one replay of every new record.
        let mut todo: Vec<(&ShareRecord, [u8; 32], u32)> = Vec::new();
        for record in &fresh {
            let lane = record.lane as usize;
            let Ok(bits) = params.lane_bits(&st, lane) else {
                return Err(NodeError::BadProof("share lane out of range".into()));
            };
            if record.rflags != params.bind_flags(h) {
                self.evidence.lock().expect("evidence lock").failed.insert((parent, *record));
                self.handle_evidence(Evidence::Relayed { parent, record: *record }, None);
                return Err(NodeError::BadProof("share record rflags are not the binding bits of its round".into()));
            }
            if !self.verify_pow {
                continue;
            }
            if let Some(budget) = budget.as_deref_mut() {
                budget.wait();
            }
            todo.push((record, record.key(parent, bits), bits));
        }
        // Into the round's resident running sum when the evaluator keeps one (the node rules: the gradients stay
        // on the device for the block that lists the records), else the tickets alone.
        let t0 = std::time::Instant::now();
        let keys: Vec<([u8; 32], usize)> = todo.iter().map(|(r, k, _)| (*k, r.lane as usize)).collect();
        let outs = match params.round_add(&parent, &st, h, &keys) {
            Some(o) => o,
            None => keys.iter().map(|(k, l)| params.outcome(&st, h, *l, k)).collect(),
        };
        self.note_replay(t0.elapsed(), todo.len() as u64, 0);
        for ((record, key, bits), o) in todo.iter().zip(outs) {
            let (record, key, lane) = (*record, *key, record.lane as usize);
            let target = share_target(&Target::from_bits(*bits).expect("lane bits are valid"), ratio);
            // A refusal bans the sender: on a replay device it is confirmed first (hard rule 2). A pass is cached
            // (the node rules): a block that lists the record does not count it as unseen.
            let passed = target.admits(&o.ticket);
            let fails = !passed && params.refusal_holds(&st, h, lane, &key, &target);
            if !fails {
                self.cache_verdict(parent, key, record.lane, passed.then_some(o.hmax));
            }
            if fails {
                // Kind-4 evidence: the record fails on replay (the node rules).
                self.evidence.lock().expect("evidence lock").failed.insert((parent, *record));
                self.handle_evidence(Evidence::Relayed { parent, record: *record }, None);
                return Err(NodeError::BadProof(format!(
                    "share record (lane {}, time {}, nonce {}) does not meet its share target",
                    record.lane, record.time, record.nonce
                )));
            }
        }
        let new = self.lock_inner().work.add_records(&params, parent, &fresh);
        self.announce_shares(&parent, &new, from);
        Ok(new.len())
    }

    /// Sends the records, sorted and at most `SHARES_PER_MESSAGE` per message, to every peer
    /// except the session `except`.
    pub fn announce_shares(&self, parent: &[u8; 32], records: &[ShareRecord], except: Option<u64>) {
        let mut sorted = records.to_vec();
        sorted.sort_unstable();
        for chunk in sorted.chunks(crate::p2p::SHARES_PER_MESSAGE) {
            if let Ok(frame) = crate::p2p::shares_frame(self.network.magic, parent, chunk) {
                self.peers.broadcast_relay(&frame, except);
            }
        }
    }
}
