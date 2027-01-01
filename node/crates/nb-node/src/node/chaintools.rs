//! Chain operator tools, as Bitcoin Core's: `invalidateblock`, `reconsiderblock`, `getchaintips`, `preciousblock`
//! (the node rules). They change only this node's view of the chain, never a consensus rule: a block marked here is
//! refused by this node alone, and other nodes are not told.

use std::collections::HashSet;
use std::path::Path;

use nb_chain::Work as ChainWork;
use nb_chain::params::MAX_DEEP_REORG;

use super::lookup::{fork_height, prune_side_models};
use super::{BlockOutcome, InvKind, Node, NodeError, NodeInner, now, short, trace_rss};

/// The blocks marked with `invalidateblock`, kept across restarts (32-byte ids), apart from the proven-invalid list.
const MANUAL_FILE: &str = "invalid_manual.dat";

pub(crate) fn read_manual(dir: &Path) -> HashSet<[u8; 32]> {
    std::fs::read(dir.join(MANUAL_FILE)).map(|b| b.as_chunks::<32>().0.iter().copied().collect()).unwrap_or_default()
}

/// Rewrites the list (it is small: what an operator marked); written to a temporary file and renamed.
fn write_manual(dir: &Path, set: &HashSet<[u8; 32]>) {
    let mut ids: Vec<[u8; 32]> = set.iter().copied().collect();
    ids.sort_unstable();
    let bytes: Vec<u8> = ids.concat();
    let tmp = dir.join(format!("{MANUAL_FILE}.tmp"));
    if std::fs::write(&tmp, &bytes).is_ok() {
        let _ = std::fs::rename(&tmp, dir.join(MANUAL_FILE));
    }
}

/// One tip of `getchaintips`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainTip {
    pub height: u32,
    pub hash: [u8; 32],
    /// Blocks from the tip down to its fork point on the active chain (0 for the active tip).
    pub branchlen: u32,
    /// `active`, `valid-fork` or `invalid`. A node stores a block only after checking it, so Bitcoin Core's
    /// `valid-headers` and `headers-only` do not occur.
    pub status: &'static str,
}

/// What `invalidateblock` did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Invalidated {
    /// The block was not on the active chain: only marked.
    Marked,
    /// The active chain was cut back below the block (no valid branch with more work): the new tip's height.
    CutTo(u32),
    /// The node switched to another branch.
    Switched(BlockOutcome),
}

impl Node {
    /// Whether `id` or `parent` (or an ancestor of `parent` up to the active chain) is marked by `invalidateblock`.
    pub(crate) fn marked_by_operator(&self, inner: &NodeInner, id: &[u8; 32], parent: &[u8; 32]) -> bool {
        let book = self.evidence.lock().expect("evidence lock");
        if book.manual.is_empty() {
            return false;
        }
        if book.manual.contains(id) {
            return true;
        }
        let mut cur = *parent;
        loop {
            if book.manual.contains(&cur) {
                return true;
            }
            if inner.best_index.contains_key(&cur) {
                return false;
            }
            match inner.blocks.get(&cur) {
                Some(b) => cur = b.header.parent,
                None => return false,
            }
        }
    }

    /// Whether the known block `id` is marked invalid (by the operator or shown invalid), or descends from one: on its
    /// side path up to the active chain, or on the active chain at or below its fork point.
    fn invalid_path(&self, inner: &NodeInner, id: &[u8; 32], lowest_marked_best: Option<u32>) -> bool {
        let book = self.evidence.lock().expect("evidence lock");
        let mut cur = *id;
        loop {
            if book.manual.contains(&cur) || book.invalid.contains(&cur) {
                return true;
            }
            if let Some(h) = inner.best_index.get(&cur) {
                return lowest_marked_best.is_some_and(|m| *h >= m);
            }
            match inner.blocks.get(&cur) {
                Some(b) => cur = b.header.parent,
                None => return false,
            }
        }
    }

    /// The lowest height of a marked block on the active chain (an `invalidateblock` not yet applied).
    fn lowest_marked_best(&self, inner: &NodeInner) -> Option<u32> {
        let book = self.evidence.lock().expect("evidence lock");
        book.manual.iter().chain(book.invalid.iter()).filter_map(|id| inner.best_index.get(id).copied()).min()
    }

    /// The valid known block with the most work above `base` (or equal to it when it is the `preciousblock`), whose
    /// fork point is within `MAX_DEEP_REORG` of the tip.
    fn best_candidate(&self, inner: &NodeInner, base: ChainWork) -> Option<[u8; 32]> {
        let tip_h = inner.state.height();
        let floor = tip_h.saturating_sub(MAX_DEEP_REORG);
        let precious = self.evidence.lock().expect("evidence lock").precious;
        let marked = self.lowest_marked_best(inner);
        let mut best: Option<([u8; 32], ChainWork)> = None;
        for (id, &h) in &inner.heights {
            if h <= floor || inner.best_index.contains_key(id) {
                continue;
            }
            let Some(&w) = inner.block_work.get(id) else { continue };
            let is_precious = precious == Some(*id);
            if !(w > base || (w == base && is_precious)) {
                continue;
            }
            if let Some((_, bw)) = best
                && (w < bw || (w == bw && !is_precious))
            {
                continue;
            }
            if self.invalid_path(inner, id, marked) {
                continue;
            }
            let Some(f) = fork_height(inner, id) else { continue };
            if tip_h - f > MAX_DEEP_REORG || marked.is_some_and(|m| f >= m) {
                continue;
            }
            best = Some((*id, w));
        }
        best.map(|(id, _)| id)
    }

    /// Switches to the best valid branch with more work than `base`, trying the next one when a branch fails to
    /// connect (its bad block is then marked). `None` when there is none.
    fn activate_best(&self, base: ChainWork) -> Option<BlockOutcome> {
        for _ in 0..4 {
            let inner = self.lock_inner();
            let target = self.best_candidate(&inner, base)?;
            // The stop to the miners and the model reset come from the reorganisation, after the node lock is
            // released (a broadcast writes to every miner socket and must not wait on one under the lock).
            match self.switch_to(inner, target) {
                Ok(o @ BlockOutcome::Reorged { .. }) => return Some(o),
                Ok(_) => return None,
                Err(e) => eprintln!("chain tools: the switch to {} failed: {e}", short(&target)),
            }
        }
        None
    }

    /// `invalidateblock`: marks `id` (and so its descendants) invalid on this node, kept across restarts. On the active
    /// chain the node switches to the valid branch with the most work, or cuts the chain back to the block's parent.
    /// At most `MAX_DEEP_REORG` blocks can be disconnected (the undo data of older blocks is not kept): a deeper block is
    /// refused and nothing is marked.
    pub fn invalidate_block(&self, id: [u8; 32]) -> Result<Invalidated, String> {
        let inner = self.lock_inner();
        if !inner.blocks.contains_key(&id) {
            return Err("Block not found".into());
        }
        if id == inner.state.id_at(0) {
            return Err("the genesis block cannot be invalidated".into());
        }
        let tip_h = inner.state.height();
        let on_best = inner.best_index.get(&id).copied();
        if let Some(h) = on_best {
            let n = tip_h - h + 1;
            if n > MAX_DEEP_REORG {
                return Err(format!(
                    "the block is at height {h}, {n} blocks deep in the active chain: at most {MAX_DEEP_REORG} can be \
                     disconnected (the undo data and checkpoints of older blocks are not kept); nothing was marked"
                ));
            }
        }
        {
            let mut book = self.evidence.lock().expect("evidence lock");
            book.manual.insert(id);
            write_manual(&self.data_dir, &book.manual);
        }
        let Some(h) = on_best else { return Ok(Invalidated::Marked) };
        trace_rss(&format!("invalidateblock {} at height {h}", short(&id)));
        let base = *inner.block_work.get(&inner.state.id_at(h - 1)).expect("an active block has work");
        drop(inner);
        if let Some(o) = self.activate_best(base) {
            return Ok(Invalidated::Switched(o));
        }
        // No valid branch with more work than the parent: cut back to it.
        let inner = self.lock_inner();
        let Some(&h) = inner.best_index.get(&id) else {
            return Ok(Invalidated::CutTo(inner.state.height()));
        };
        self.cut_below(inner, h).map(Invalidated::CutTo).map_err(|e| e.to_string())
    }

    /// Disconnects the active blocks from height `h` up; the old tip keeps its state as a side state.
    fn cut_below(&self, mut inner: crate::node::InnerGuard<'_>, h: u32) -> Result<u32, NodeError> {
        let old_tip_state = inner.state.tip_state();
        let removed = inner.state.rewind_to(h - 1).map_err(|e| NodeError::Reorg(e.to_string()))?;
        for old in &removed {
            inner.store.disconnect(old)?;
            inner.best_index.remove(old);
        }
        crate::forklog::record(&mut inner, &self.data_dir, h - 1, &removed);
        crate::resend::return_txs(&mut inner, &removed);
        if let Some(old_tip) = removed.first() {
            inner.side_models.insert(*old_tip, old_tip_state);
        }
        prune_side_models(&mut inner);
        inner.last_block_at = now();
        let height = inner.state.height();
        let tip = inner.state.tip_id();
        let tip_state = inner.state.tip_state();
        drop(inner);
        trace_rss(&format!("chain cut back to {} at height {height}", short(&tip)));
        // Kept: what each miner holds (see `switch_to`).
        self.miners.broadcast(&nb_work::frame(nb_work::MSG_STOP, &[]));
        self.spawn_publish(tip_state, height);
        self.push_job_to_miners();
        self.announce(InvKind::Block, &[tip], None);
        crate::startup::save_state(self, height, true);
        // The peers' chains may go on from here: ask for them now.
        crate::p2p::ask_all_for_chain(self);
        Ok(height)
    }

    /// `reconsiderblock`: removes the marks of `invalidateblock` from the block, its descendants and its ancestors,
    /// then switches to the valid branch with the most work. Blocks shown invalid by a failed check or by evidence stay
    /// invalid. Returns how many marks were removed and the switch, if any.
    pub fn reconsider_block(&self, id: [u8; 32]) -> Result<(usize, Option<BlockOutcome>), String> {
        let inner = self.lock_inner();
        if !inner.blocks.contains_key(&id) {
            return Err("Block not found".into());
        }
        let removed = {
            let mut book = self.evidence.lock().expect("evidence lock");
            let related: Vec<[u8; 32]> = book
                .manual
                .iter()
                .copied()
                .filter(|m| *m == id || is_ancestor(&inner, m, &id) || is_ancestor(&inner, &id, m))
                .collect();
            for m in &related {
                book.manual.remove(m);
            }
            write_manual(&self.data_dir, &book.manual);
            related.len()
        };
        let base = *inner.block_work.get(&inner.state.tip_id()).expect("the tip has work");
        drop(inner);
        Ok((removed, self.activate_best(base)))
    }

    /// `preciousblock`: among tips of equal work, prefer `id` (switching to it now when it has the tip's work). Not kept
    /// across restarts.
    pub fn precious_block(&self, id: [u8; 32]) -> Result<Option<BlockOutcome>, String> {
        let inner = self.lock_inner();
        if !inner.blocks.contains_key(&id) {
            return Err("Block not found".into());
        }
        self.evidence.lock().expect("evidence lock").precious = Some(id);
        if inner.best_index.contains_key(&id) {
            return Ok(None);
        }
        let base = *inner.block_work.get(&inner.state.tip_id()).expect("the tip has work");
        drop(inner);
        Ok(self.activate_best(base))
    }

    /// `getchaintips`: every block without a known child, and the active tip, with its height, branch length and status.
    pub fn chain_tips(&self) -> Vec<ChainTip> {
        let inner = self.lock_inner();
        let parents: HashSet<[u8; 32]> = inner.blocks.values().map(|b| b.header.parent).collect();
        let active = inner.state.tip_id();
        let marked = self.lowest_marked_best(&inner);
        let mut tips = Vec::new();
        for (id, &height) in &inner.heights {
            if parents.contains(id) && *id != active {
                continue;
            }
            let fork = fork_height(&inner, id).unwrap_or(0);
            let status = if *id == active {
                "active"
            } else if self.invalid_path(&inner, id, marked) {
                "invalid"
            } else {
                "valid-fork"
            };
            tips.push(ChainTip { height, hash: *id, branchlen: height.saturating_sub(fork), status });
        }
        tips.sort_by(|a, b| b.height.cmp(&a.height).then(a.hash.cmp(&b.hash)));
        tips
    }
}

/// Whether `a` is a strict ancestor of `b` among the known blocks.
fn is_ancestor(inner: &NodeInner, a: &[u8; 32], b: &[u8; 32]) -> bool {
    let (Some(&ha), Some(&hb)) = (inner.heights.get(a), inner.heights.get(b)) else { return false };
    if ha >= hb {
        return false;
    }
    let mut cur = *b;
    for _ in ha..hb {
        match inner.blocks.get(&cur) {
            Some(blk) => cur = blk.header.parent,
            None => return false,
        }
    }
    cur == *a
}
