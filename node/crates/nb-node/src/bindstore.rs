//! A full node's recent bound sums on disk (node policy, the node rules).
//!
//! A ledger node checks block `X`'s winning attempt with chunks of `Σ*(X)` (`getwbind`), which a full node must still
//! hold when the ledger node gets to `X`. The chain keeps the states of the tip and its parent only, so without this a
//! ledger node more than a block or two behind (after a sync point, a restart, or while blocks come fast) asked for a
//! sum no full node held, and stayed stuck below that block for good (test runs: both ledger nodes, from
//! block 5 and block 46 on). Every connected block's `Σ*_next` (which is `Σ*` of its child) is written here; the
//! newest `KEEP` are kept, so a ledger node can be up to `MAX_REORG` blocks behind and still check every block.
//!
//! One file per sum, named by its root: `LE64 leaves ‖ leaves · BIND_CHUNK` LE i32 entries. A read is checked against
//! the root it is named by, and the last one read is cached (a ledger node asks for several chunks of one sum).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use nb_chain::params::MAX_REORG;
use nb_pow::neuralhash::bind::{BIND_CHUNK, BoundSum};

/// Sums kept: the chunks of every block within the reorg limit of the tip, and one more.
pub const KEEP: usize = MAX_REORG as usize + 2;

pub struct BindStore {
    dir: PathBuf,
    /// The roots on disk, oldest first.
    files: Mutex<VecDeque<[u8; 32]>>,
    /// The last sum read.
    cache: Mutex<Option<([u8; 32], Arc<BoundSum>)>>,
}

fn hex(root: &[u8; 32]) -> String {
    root.iter().map(|b| format!("{b:02x}")).collect()
}

impl BindStore {
    /// The store in `dir` (created on the first write). Files left by an earlier run are picked up, oldest first.
    pub fn open(dir: &Path) -> BindStore {
        let mut found: Vec<(std::time::SystemTime, [u8; 32])> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                let stem = name.strip_suffix(".sum")?;
                let bytes: Vec<u8> = (0..stem.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(stem.get(i..i + 2)?, 16).ok())
                    .collect::<Option<_>>()?;
                let root: [u8; 32] = bytes.try_into().ok()?;
                Some((e.metadata().ok()?.modified().ok()?, root))
            })
            .collect();
        found.sort();
        BindStore {
            dir: dir.to_path_buf(),
            files: Mutex::new(found.into_iter().map(|(_, r)| r).collect()),
            cache: Mutex::new(None),
        }
    }

    fn path(&self, root: &[u8; 32]) -> PathBuf {
        self.dir.join(format!("{}.sum", hex(root)))
    }

    /// Writes `sum` (nothing for the empty sum or one already held) and removes the oldest beyond `KEEP`.
    pub fn save(&self, sum: &BoundSum) {
        let leaves = sum.leaves();
        if leaves == 0 {
            return;
        }
        let root = sum.root();
        if self.files.lock().expect("bind store lock").contains(&root) {
            return;
        }
        let entries = sum.entries();
        let mut bytes = Vec::with_capacity(8 + entries.len() * 4);
        bytes.extend_from_slice(&leaves.to_le_bytes());
        for e in entries {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let _ = std::fs::create_dir_all(&self.dir);
        let tmp = self.dir.join(format!("{}.tmp", hex(&root)));
        if std::fs::write(&tmp, &bytes).is_err() || std::fs::rename(&tmp, self.path(&root)).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        let old: Vec<[u8; 32]> = {
            let mut f = self.files.lock().expect("bind store lock");
            f.push_back(root);
            let n = f.len().saturating_sub(KEEP);
            f.drain(..n).collect()
        };
        for r in old {
            let _ = std::fs::remove_file(self.path(&r));
        }
    }

    /// The sum with root `root`, if it is on disk and its entries give that root.
    pub fn load(&self, root: &[u8; 32]) -> Option<Arc<BoundSum>> {
        if let Some((r, s)) = self.cache.lock().expect("bind store lock").as_ref()
            && r == root
        {
            return Some(s.clone());
        }
        if !self.files.lock().expect("bind store lock").contains(root) {
            return None;
        }
        let bytes = std::fs::read(self.path(root)).ok()?;
        let leaves = u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?);
        let body = &bytes[8..];
        if leaves.checked_mul(BIND_CHUNK as u64 * 4) != Some(body.len() as u64) {
            return None;
        }
        let entries: Vec<i32> = body.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
        let sum = BoundSum::from_entries(leaves, &entries).ok()?;
        if sum.root() != *root {
            return None; // a damaged file
        }
        let sum = Arc::new(sum);
        *self.cache.lock().expect("bind store lock") = Some((*root, sum.clone()));
        Some(sum)
    }

    /// The roots held, oldest first (tests).
    pub fn roots(&self) -> Vec<[u8; 32]> {
        self.files.lock().expect("bind store lock").iter().copied().collect()
    }
}
