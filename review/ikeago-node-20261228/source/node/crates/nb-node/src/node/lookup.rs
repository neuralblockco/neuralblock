// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Lookups over the blocks the node knows: the fork point of a branch, the start of a locator, and the kept states of
//! side-branch blocks.

use std::sync::Arc;

use nb_chain::model::BlockState;
use nb_chain::params::{MAX_DEEP_REORG, MAX_REORG};
use nb_chain::state::{StateReplay, StatesAt};

use super::{MAX_SIDE_MODELS, NodeInner};
use nb_chain::Block;

/// The blocks from the fork point (exclusive) to `target`, oldest first, and the fork height, when `target` is a known
/// block whose branch leaves the best chain within `MAX_DEEP_REORG` of the tip (the branch `switch_to` connects).
pub(super) fn branch_to(inner: &NodeInner, target: [u8; 32]) -> Option<(u32, Vec<Block>)> {
    let height = *inner.heights.get(&target)?;
    let fork = fork_height(inner, &target)?;
    if inner.state.height().saturating_sub(fork) > MAX_DEEP_REORG || fork >= height {
        return None;
    }
    let mut branch = Vec::new();
    let mut cur = target;
    loop {
        let b = inner.blocks.get(&cur)?.clone();
        let parent = b.header.parent;
        branch.push(b);
        if parent == inner.state.id_at(fork) {
            break;
        }
        cur = parent;
    }
    branch.reverse();
    Some((fork, branch))
}

/// Height of the best-chain ancestor of `id` (the block itself when it is on
/// the best chain); `None` when an ancestor is unknown.
pub(super) fn fork_height(inner: &NodeInner, id: &[u8; 32]) -> Option<u32> {
    let mut cur = *id;
    loop {
        if let Some(h) = inner.best_index.get(&cur) {
            return Some(*h);
        }
        let header = inner.blocks.get(&cur)?.header;
        if header.parent == [0u8; 32] {
            return Some(0);
        }
        cur = header.parent;
    }
}

pub(super) fn locator_start(inner: &NodeInner, locator: &[[u8; 32]]) -> u32 {
    for id in locator {
        if let Some(h) = inner.best_index.get(id) {
            return h + 1;
        }
    }
    0
}

/// The states of a known block and of its parent, which a child is checked on. On the best chain: kept near the tip,
/// replayed from a checkpoint deeper down (in memory or on disk), within `MAX_DEEP_REORG` of the tip. On a side branch: the kept side states, or
/// else a replay of the side blocks from the branch's fork point on the best chain (the side blocks were checked when
/// they were accepted, so the replay compares no target). `None` when the fork is deeper than `MAX_DEEP_REORG` below the
/// tip (such a branch can never be reorganised to) or a block of the path is unknown. The replay runs here, under the
/// caller's node lock; `states_plan` lets a caller run it without the lock.
pub(crate) fn states_of(inner: &NodeInner, id: &[u8; 32]) -> Option<(Arc<BlockState>, Arc<BlockState>)> {
    match states_plan(inner, id)? {
        StatesAt::Kept(p, pp) => Some((p, pp)),
        StatesAt::Replay(r) => r.run(&inner.state.params).ok(),
    }
}

/// As `states_of`, without running the replay: the kept states, or a checkpoint and the blocks to replay on it
/// (`StateReplay::run`). On a ledger node a replay reads coded updates (from disk, or from peers for up to a minute
/// each) and copies the weights per step; under the node lock it stopped every session of the node, including the
/// one that had to deliver the update.
pub(crate) fn states_plan(inner: &NodeInner, id: &[u8; 32]) -> Option<StatesAt> {
    let floor = inner.state.height().saturating_sub(MAX_DEEP_REORG + 1);
    if let Some(height) = inner.best_index.get(id) {
        if *height < floor {
            return None;
        }
        return inner.state.states_at_plan(*height).ok();
    }
    if let Some(st) = inner.side_models.get(id) {
        let parent = inner.blocks.get(id)?.header.parent;
        let sp = match inner.best_index.get(&parent) {
            Some(h) => inner.state.state_at(*h),
            None => inner.side_models.get(&parent).cloned(),
        };
        // Without the parent's state (pruned, not kept, or disconnected by a reorganisation), replay the branch below.
        if let Some(sp) = sp {
            return Some(StatesAt::Kept(st.clone(), sp));
        }
    }
    // Replay: the side path from the fork point up to `id`, oldest first.
    let mut path = Vec::new();
    let mut cur = *id;
    let fork = loop {
        if let Some(h) = inner.best_index.get(&cur) {
            break *h;
        }
        let block = inner.blocks.get(&cur)?;
        path.push(block.clone());
        cur = block.header.parent;
    };
    if fork < floor {
        return None;
    }
    path.reverse();
    let mut replay = match inner.state.states_at_plan(fork).ok()? {
        StatesAt::Replay(r) => r,
        StatesAt::Kept(p, pp) => StateReplay::from_states(fork, p, pp, inner.state.block_at(fork).header),
    };
    replay.extend(path);
    Some(StatesAt::Replay(replay))
}

/// Drops side states (full models: memory) more than `MAX_REORG` levels below the tip; a deeper branch's blocks are
/// kept and re-checked from the fork point when it is activated (`prepare_branch`). Then drops the lowest blocks until at most
/// `MAX_SIDE_MODELS` remain. The bound limits the memory an attacker can pin with valid side-branch blocks.
pub(super) fn prune_side_models(inner: &mut NodeInner) {
    let floor = inner.state.height().saturating_sub(MAX_REORG + 1);
    let heights = &inner.heights;
    inner.side_models.retain(|id, _| heights.get(id).is_some_and(|h| *h >= floor));
    while inner.side_models.len() > MAX_SIDE_MODELS {
        let lowest = *inner.side_models.keys().min_by_key(|id| heights[*id]).expect("not empty");
        inner.side_models.remove(&lowest);
    }
}
