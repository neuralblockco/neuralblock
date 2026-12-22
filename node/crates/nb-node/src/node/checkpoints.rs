//! The release's checkpoints (`NetworkParams::checkpoints`, node policy): blocks of the network that every honest node
//! already holds, as Bitcoin Core's and btcd's checkpoints. A block at a checkpoint height must be that block; once the
//! node's chain has passed the last checkpoint, no block below it on another branch is taken; and a stored chain that
//! disagrees with a checkpoint is synced again from genesis. A node below the last checkpoint is in its initial sync and
//! gives no mining work (`catchup`). Only blocks below every fork the network has had are chosen, so a checkpoint never
//! picks between branches.

use super::{Node, NodeInner};

impl Node {
    /// The height of the last checkpoint (0 without any).
    pub fn last_checkpoint(&self) -> u32 {
        self.network.checkpoints.last().map_or(0, |c| c.0)
    }

    /// Why block `id` at `height` is refused by the checkpoints, if it is: not the checkpoint block at its height, or
    /// on a branch below the last checkpoint once the chain has passed it. `inner` is the locked node.
    pub(crate) fn checkpoint_refusal(&self, inner: &NodeInner, height: u32, id: &[u8; 32]) -> Option<String> {
        if let Some((_, want)) = self.network.checkpoints.iter().find(|c| c.0 == height)
            && want != id
        {
            return Some(format!("block at checkpoint height {height} is not the checkpoint block"));
        }
        let last = self.last_checkpoint();
        if height <= last && inner.state.height() >= last && inner.state.id_at(height) != *id {
            return Some(format!("block at height {height} forks below the last checkpoint ({last})"));
        }
        None
    }

    /// The first checkpoint the stored best chain disagrees with, as (height, the stored block id there).
    pub fn stored_checkpoint_conflict(&self) -> Option<(u32, [u8; 32])> {
        let inner = self.lock_inner();
        let height = inner.state.height();
        self.network
            .checkpoints
            .iter()
            .filter(|c| c.0 <= height)
            .map(|c| (c.0, c.1, inner.state.id_at(c.0)))
            .find(|(_, want, have)| want != have)
            .map(|(h, _, have)| (h, have))
    }

    /// At start: a stored chain that disagrees with a checkpoint is synced again from genesis (the resync marker; the
    /// daemon exits for its supervisor to start it again). True when the chain agrees.
    pub fn enforce_stored_checkpoints(&self) -> bool {
        match self.stored_checkpoint_conflict() {
            None => true,
            Some((h, have)) => {
                let hex: String = have.iter().map(|b| format!("{b:02x}")).collect();
                eprintln!("nb-node: the stored chain has {hex} at checkpoint height {h}, not the checkpoint block");
                self.mark_resync(&have);
                false
            }
        }
    }
}
