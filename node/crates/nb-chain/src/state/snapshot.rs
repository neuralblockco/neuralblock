// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! The chain state as a file, written at checkpoint heights, so that a node restarts from its newest checkpoint
//! instead of replaying the chain from genesis.
//!
//! The file holds what the blocks alone do not give at once: the cumulative work per height, the unspent outputs, the
//! three sums, the undo records of the last `MAX_DEEP_REORG` blocks, and the checkpoint pairs (full models with momentum,
//! `res_e` and `u_last`).
//! It is written only when the tip is a checkpoint height, so the newest pair is the tip and its parent. It names the
//! chain and the tip it belongs to and ends with a BLAKE3 hash of everything before it; it is streamed (a state at S6
//! is about 1.2 GB) and read back with every model root recomputed.
//!
//! Local storage only: no rule depends on these bytes. A reader that finds anything unexpected returns an error and
//! the caller replays the chain instead, which gives the same state.
//!
//! Format (state file `NBSTAT08`, checkpoint file `NBCKPT02`): the header (magic, chain, height, block id) raw, the
//! rest zstd-compressed. Large integer arrays are byte-shuffled (all first bytes, then all second bytes, ...), so the
//! small values of momentum and bound sums compress well. A pair is written parent first; a model or bound sum the
//! child shares with its parent (the child's model is always its parent's next model) is written once, as a one-byte
//! reference, and is shared again when read. The digest covers the uncompressed bytes. Files of the previous formats
//! (`NBSTAT07`, `NBCKPT01`: uncompressed, no references) are still read.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::sync::Arc;

use nb_pow::neuralhash::bind::BoundSum;
use nb_pow::neuralhash::{Profile, State};

use super::{ChainState, OutPoint, Undo, Utxo, coins};
use crate::block::Block;
use crate::ledger::{BindRef, parse_commitment};
use crate::model::{BlockState, EventKind, LaneAnchor, Pending};
use crate::params::ChainParams;
use crate::work::Work;

/// `NBSTAT07` since chainwork counts the listed shares' work capped at 1.25 times the block's (the consensus rules):
/// a file of the uncapped format is not read (the node replays its chain instead).
const MAGIC: &[u8; 8] = b"NBSTAT08";
/// The previous state file format (read only).
const MAGIC_V07: &[u8; 8] = b"NBSTAT07";
/// zstd level of state and checkpoint files: the fastest level; byte shuffling does most of the work.
const ZSTD_LEVEL: i32 = 1;

/// A writer that hashes what passes through it.
struct HashWriter<'a, W: Write> {
    inner: &'a mut W,
    hasher: blake3::Hasher,
    /// The current format (shuffled arrays, references); false writes the previous one (tests of the reader).
    v2: bool,
}

impl<W: Write> HashWriter<'_, W> {
    fn put(&mut self, b: &[u8]) -> std::io::Result<()> {
        self.hasher.update(b);
        self.inner.write_all(b)
    }

    /// An array of `width`-byte little-endian values, byte-shuffled in the current format.
    fn put_array(&mut self, b: &[u8], width: usize) -> std::io::Result<()> {
        if !self.v2 || width == 1 {
            return self.put(b);
        }
        self.put(&shuffle(b, width))
    }
}

/// Byte `j` of value `i` goes to `j * n + i` (`n` values of `width` bytes).
fn shuffle(b: &[u8], width: usize) -> Vec<u8> {
    let n = b.len() / width;
    let mut t = vec![0u8; b.len()];
    for (i, c) in b.chunks_exact(width).enumerate() {
        for (j, &x) in c.iter().enumerate() {
            t[j * n + i] = x;
        }
    }
    t
}

/// The inverse of `shuffle`.
fn unshuffle(t: &[u8], width: usize) -> Vec<u8> {
    let n = t.len() / width;
    let mut b = vec![0u8; t.len()];
    for (i, c) in b.chunks_exact_mut(width).enumerate() {
        for (j, x) in c.iter_mut().enumerate() {
            *x = t[j * n + i];
        }
    }
    b
}

/// A reader that hashes what passes through it.
struct HashReader<'a, R: Read> {
    inner: &'a mut R,
    hasher: blake3::Hasher,
    /// The file is in the current format (shuffled arrays, references).
    v2: bool,
}

impl<R: Read> HashReader<'_, R> {
    /// `n` bytes. The buffer grows only as bytes arrive (at most twice what the input still holds), so a damaged
    /// count cannot make the reader allocate more than the file has.
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, String> {
        let mut b = Vec::with_capacity(n.min(1 << 20));
        (&mut *self.inner).take(n as u64).read_to_end(&mut b).map_err(|e| format!("snapshot: {e}"))?;
        if b.len() != n {
            return Err("snapshot: unexpected end of file".into());
        }
        self.hasher.update(&b);
        Ok(b)
    }
    /// An array of `n` bytes of `width`-byte values (`put_array`).
    fn array(&mut self, n: usize, width: usize) -> Result<Vec<u8>, String> {
        let b = self.bytes(n)?;
        Ok(if self.v2 && width > 1 { unshuffle(&b, width) } else { b })
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], String> {
        Ok(self.bytes(N)?.try_into().unwrap())
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.arr::<1>()?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn u128(&mut self) -> Result<u128, String> {
        Ok(u128::from_le_bytes(self.arr()?))
    }
    /// A count that must not exceed `max` (bounds allocations on a damaged file).
    fn count(&mut self, max: u64) -> Result<usize, String> {
        let n = self.u64()?;
        if n > max {
            return Err("snapshot: count out of range".into());
        }
        Ok(n as usize)
    }
}

fn put_outpoint<W: Write>(w: &mut HashWriter<W>, op: &OutPoint) -> std::io::Result<()> {
    w.put(&op.txid)?;
    w.put(&op.index.to_le_bytes())
}

fn put_utxo<W: Write>(w: &mut HashWriter<W>, u: &Utxo) -> std::io::Result<()> {
    w.put(&u.amount.to_le_bytes())?;
    w.put(&[u.lock_type])?;
    w.put(&u.lock_data)?;
    w.put(&u.height.to_le_bytes())?;
    w.put(&[u.coinbase as u8])
}

fn get_outpoint<R: Read>(r: &mut HashReader<R>) -> Result<OutPoint, String> {
    Ok(OutPoint { txid: r.arr()?, index: r.u32()? })
}

fn get_utxo<R: Read>(r: &mut HashReader<R>) -> Result<Utxo, String> {
    Ok(Utxo { amount: r.u64()?, lock_type: r.u8()?, lock_data: r.arr()?, height: r.u32()?, coinbase: r.u8()? == 1 })
}

/// Writes model `m`: a reference byte in the current format (0: the model follows; `k`: the same model as `refs[k - 1]`),
/// then the model unless referenced.
fn put_model_ref<W: Write>(w: &mut HashWriter<W>, m: &Arc<State>, refs: &[Option<&Arc<State>>]) -> std::io::Result<()> {
    if !w.v2 {
        return put_model(w, m);
    }
    match refs.iter().position(|r| r.is_some_and(|r| Arc::ptr_eq(r, m))) {
        Some(k) => w.put(&[k as u8 + 1]),
        None => {
            w.put(&[0])?;
            put_model(w, m)
        }
    }
}

/// Writes bound sum `b` as `put_model_ref` writes a model.
fn put_bsum_ref<W: Write>(
    w: &mut HashWriter<W>,
    b: &Arc<BoundSum>,
    refs: &[Option<&Arc<BoundSum>>],
) -> std::io::Result<()> {
    if !w.v2 {
        return put_bsum(w, b);
    }
    match refs.iter().position(|r| r.is_some_and(|r| Arc::ptr_eq(r, b))) {
        Some(k) => w.put(&[k as u8 + 1]),
        None => {
            w.put(&[0])?;
            put_bsum(w, b)
        }
    }
}

/// Reads a model written by `put_model_ref`. A reference must name a model of the expected shape.
fn get_model_ref<R: Read>(
    r: &mut HashReader<R>,
    profile: &Arc<Profile>,
    ledger: bool,
    refs: &[Option<&Arc<State>>],
) -> Result<Arc<State>, String> {
    if !r.v2 {
        return Ok(Arc::new(get_model(r, profile, ledger)?));
    }
    match r.u8()? {
        0 => Ok(Arc::new(get_model(r, profile, ledger)?)),
        k => {
            let m = refs.get(k as usize - 1).copied().flatten().ok_or("snapshot: bad model reference")?;
            let p = m.profile();
            if p.layers() != profile.layers() || p.lanes() != profile.lanes() {
                return Err("snapshot: a referenced model of another shape".into());
            }
            Ok(m.clone())
        }
    }
}

/// Reads a bound sum written by `put_bsum_ref`.
fn get_bsum_ref<R: Read>(r: &mut HashReader<R>, refs: &[Option<&Arc<BoundSum>>]) -> Result<Arc<BoundSum>, String> {
    if !r.v2 {
        return Ok(Arc::new(get_bsum(r)?));
    }
    match r.u8()? {
        0 => Ok(Arc::new(get_bsum(r)?)),
        k => Ok(refs.get(k as usize - 1).copied().flatten().ok_or("snapshot: bad bound-sum reference")?.clone()),
    }
}

/// Writes a state; `parent`, when given, is the state written just before it (references to its models and sums).
fn put_state<W: Write>(w: &mut HashWriter<W>, st: &BlockState, parent: Option<&BlockState>) -> std::io::Result<()> {
    w.put(&[st.stacked as u8])?;
    w.put(&(st.lanes() as u64).to_le_bytes())?;
    for a in &st.anchors {
        w.put(&a.bits.to_le_bytes())?;
        w.put(&a.time.to_le_bytes())?;
        w.put(&a.count.to_le_bytes())?;
    }
    w.put(&st.a_total.to_le_bytes())?;
    w.put(&st.a_gen.to_le_bytes())?;
    w.put(&st.generation.to_le_bytes())?;
    w.put(&st.steps.to_le_bytes())?;
    match st.pending {
        None => w.put(&[0, 0, 0, 0, 0, 0])?,
        Some(p) => {
            w.put(&[1])?;
            w.put(&p.height.to_le_bytes())?;
            w.put(&[matches!(p.kind, EventKind::Split) as u8])?;
        }
    }
    w.put(&[st.event_applied as u8, st.last_lane])?;
    w.put(&st.lane_run.to_le_bytes())?;
    w.put(&st.time.to_le_bytes())?;
    w.put(&st.history.encode())?;
    w.put(&[st.assumed as u8])?;
    w.put(&st.model_root)?;
    w.put(&st.weights_id)?;
    put_model_ref(w, &st.model, &[parent.map(|p| &p.next), parent.map(|p| &p.model)])?;
    // 1.01: the next model (with its profile's shape: stacked flag and lanes), h' of it, its tag-1 root, and the two
    // bound sums.
    let np = st.next.profile();
    w.put(&[(np.layers() != st.model.profile().layers()) as u8])?;
    w.put(&(np.lanes() as u64).to_le_bytes())?;
    put_model_ref(w, &st.next, &[Some(&st.model)])?;
    w.put(&st.next_steps.to_le_bytes())?;
    w.put(&st.next_root)?;
    // The stepped model before growth, when it differs from the next model (a growth event applies), and whether a
    // ledger node still waits for the coded update.
    if Arc::ptr_eq(&st.stepped, &st.next) {
        w.put(&[0])?;
    } else {
        w.put(&[1])?;
        put_model(w, &st.stepped)?;
    }
    w.put(&[st.next_pending as u8])?;
    for b in [st.bind, st.bind_next] {
        w.put(&b.root)?;
        w.put(&b.leaves.to_le_bytes())?;
    }
    put_bsum_ref(w, &st.bsum, &[parent.map(|p| &p.bsum_next), parent.map(|p| &p.bsum)])?;
    put_bsum_ref(w, &st.bsum_next, &[Some(&st.bsum)])
}

/// A model: a kind byte (1 with M32, 0 weights only, a ledger node's), `res_e`, then per tensor GEXP, W16, M32 (kind
/// 1) and `u_last`.
fn put_model<W: Write>(w: &mut HashWriter<W>, m: &State) -> std::io::Result<()> {
    let full = !m.is_weights_only();
    w.put(&[full as u8])?;
    w.put(&m.res_e().to_le_bytes())?;
    for i in 0..m.profile().tensors().len() {
        w.put(&m.gexp(i).to_le_bytes())?;
        if m.disk_backed() {
            // Keep the identical whole-tensor byte-plane order, including
            // the unshuffled legacy format, with bounded scratch space.
            let mut buf = [0u8; 8192];
            for plane in 0..if w.v2 { 2 } else { 1 } {
                for src in m.weights(i).chunks(buf.len() / 2) {
                    if w.v2 {
                        for (out, x) in buf.iter_mut().zip(src) {
                            *out = x.to_le_bytes()[plane];
                        }
                        w.put(&buf[..src.len()])?;
                    } else {
                        for (out, x) in buf.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                            out.copy_from_slice(&x.to_le_bytes());
                        }
                        w.put(&buf[..2 * src.len()])?;
                    }
                }
            }
            for src in m.u_last(i).chunks(buf.len()) {
                for (out, x) in buf.iter_mut().zip(src) {
                    *out = *x as u8;
                }
                w.put(&buf[..src.len()])?;
            }
            continue;
        }
        let wb: Vec<u8> = m.weights(i).iter().flat_map(|x| x.to_le_bytes()).collect();
        w.put_array(&wb, 2)?;
        if full {
            let mb: Vec<u8> = m.momentum(i).iter().flat_map(|x| x.to_le_bytes()).collect();
            w.put_array(&mb, 4)?;
        }
        let ub: Vec<u8> = m.u_last(i).iter().map(|&x| x as u8).collect();
        w.put(&ub)?;
    }
    Ok(())
}

fn put_bsum<W: Write>(w: &mut HashWriter<W>, b: &BoundSum) -> std::io::Result<()> {
    w.put(&b.leaves().to_le_bytes())?;
    let eb: Vec<u8> = b.entries().iter().flat_map(|x| x.to_le_bytes()).collect();
    w.put_array(&eb, 4)
}

/// Reads a model. `weights_only`: the reader is a ledger node, which keeps no M32 (a full node's file is read and its
/// momentum dropped); a full node refuses a weights-only model.
fn get_model<R: Read>(r: &mut HashReader<R>, profile: &Arc<Profile>, weights_only: bool) -> Result<State, String> {
    let full = match r.u8()? {
        1 => true,
        0 if weights_only => false,
        _ => return Err("snapshot: a model without momentum".into()),
    };
    let mut model = if weights_only { State::empty_weights(profile.clone()) } else { State::empty(profile.clone()) };
    model.set_res_e(r.u32()? as i32);
    for (i, t) in profile.tensors().iter().enumerate() {
        let g = r.u32()? as i32;
        if model.disk_backed() {
            // The ledger consumes W16 and u_last. Stream past full-node
            // momentum, still hashing all of its original bytes.
            let mut fill = |buf: &mut [u8]| -> std::io::Result<()> {
                r.inner.read_exact(buf)?;
                r.hasher.update(buf);
                Ok(())
            };
            model.read_snapshot_tensor(i, g, r.v2, full, &mut fill).map_err(|e| format!("snapshot: {e}"))?;
            continue;
        }
        let wb = r.array(2 * t.len(), 2)?;
        let w: Vec<i16> = wb.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect();
        if full {
            let mb = r.array(4 * t.len(), 4)?;
            let m: Vec<i32> = mb.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
            model.set_tensor(i, &w, Some(&m), g)?;
        } else {
            model.set_tensor(i, &w, None, g)?;
        }
        let u: Vec<i8> = r.bytes(t.len())?.into_iter().map(|b| b as i8).collect();
        model.set_u_last(i, &u)?;
    }
    model.cool_weights();
    Ok(model)
}

fn get_bsum<R: Read>(r: &mut HashReader<R>) -> Result<BoundSum, String> {
    let leaves = r.count(1 << 24)? as u64;
    let eb = r.array(leaves as usize * nb_pow::neuralhash::bind::BIND_CHUNK * 4, 4)?;
    let e: Vec<i32> = eb.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
    BoundSum::from_entries(leaves, &e)
}

/// Reads a state written by `put_state` with the same `parent`.
fn get_state<R: Read>(
    r: &mut HashReader<R>,
    params: &ChainParams,
    parent: Option<&BlockState>,
) -> Result<BlockState, String> {
    let stacked = r.u8()? == 1;
    let lanes = r.count(params.max_lanes as u64)?;
    if lanes == 0 || !lanes.is_power_of_two() || (!stacked && lanes != 1) {
        return Err("snapshot: bad lane count".into());
    }
    let mut anchors = Vec::with_capacity(lanes);
    for _ in 0..lanes {
        anchors.push(LaneAnchor { bits: r.u32()?, time: r.u64()?, count: r.u64()? });
    }
    let (a_total, a_gen, generation, steps) = (r.u64()?, r.u64()?, r.u32()?, r.u32()?);
    let flag = r.u8()?;
    let ph = r.u32()?;
    let kind = r.u8()?;
    let pending = (flag == 1)
        .then_some(Pending { height: ph, kind: if kind == 1 { EventKind::Split } else { EventKind::Stack } });
    let event_applied = r.u8()? == 1;
    let last_lane = r.u8()?;
    let lane_run = r.u32()?;
    let time = r.u64()?;
    let history = {
        let leaves = r.u64()?;
        let count = r.u8()?;
        let mut enc = leaves.to_le_bytes().to_vec();
        enc.push(count);
        enc.extend(r.bytes(count as usize * (1 + crate::history::NODE_BYTES))?);
        crate::history::History::decode(&enc).ok_or("snapshot: history tree")?.0
    };
    let assumed = r.u8()? == 1;
    let model_root: [u8; 32] = r.arr()?;
    let weights_id: [u8; 32] = r.arr()?;
    let profile = params.profile(stacked, lanes).clone();
    let ledger = params.ledger.is_some();
    let model = get_model_ref(r, &profile, ledger, &[parent.map(|p| &p.next), parent.map(|p| &p.model)])?;
    if !ledger && model.model_root() != model_root {
        return Err("snapshot: a model does not match its root".into());
    }
    let grown = r.u8()? == 1;
    let next_lanes = r.count(params.max_lanes as u64)?;
    if next_lanes == 0 || !next_lanes.is_power_of_two() || (!(stacked || grown) && next_lanes != 1) {
        return Err("snapshot: bad lane count of the next model".into());
    }
    let next = get_model_ref(r, params.profile(stacked || grown, next_lanes), ledger, &[Some(&model)])?;
    let next_steps = r.u32()?;
    let next_root: [u8; 32] = r.arr()?;
    let stepped = match r.u8()? {
        0 => next.clone(),
        1 => Arc::new(get_model(r, &profile, ledger)?),
        _ => return Err("snapshot: bad stepped flag".into()),
    };
    let next_pending = r.u8()? == 1;
    if next_pending && !ledger {
        return Err("snapshot: a full node's state waits for an update".into());
    }
    if !next_pending && next.weights_root() != next_root {
        return Err("snapshot: the next model does not match its root".into());
    }
    let mut binds = [BindRef::EMPTY; 2];
    for b in &mut binds {
        *b = BindRef { root: r.arr()?, leaves: r.u64()? };
    }
    let mut bsum = get_bsum_ref(r, &[parent.map(|p| &p.bsum_next), parent.map(|p| &p.bsum)])?;
    let mut bsum_next = get_bsum_ref(r, &[Some(&bsum)])?;
    if ledger {
        // A ledger node keeps only the roots.
        bsum = Arc::new(BoundSum::empty());
        bsum_next = bsum.clone();
    } else if BindRef::of(&bsum) != binds[0] || BindRef::of(&bsum_next) != binds[1] {
        return Err("snapshot: a bound sum does not match its root".into());
    }
    Ok(BlockState {
        model,
        next,
        stepped,
        next_pending,
        next_steps,
        next_root,
        bsum,
        bsum_next,
        bind: binds[0],
        bind_next: binds[1],
        model_root,
        weights_id,
        stacked,
        anchors,
        a_total,
        a_gen,
        generation,
        steps,
        pending,
        event_applied,
        last_lane,
        lane_run,
        time,
        times: vec![time],
        history,
        assumed,
    })
}

impl ChainState {
    /// Keeps checkpoints older than the in-memory ones as files in `dir` (the node rules, deep-history checkpoints).
    pub fn set_checkpoint_dir(&mut self, dir: std::path::PathBuf) {
        self.checkpoint_dir = Some(dir);
    }

    /// Writes an evicted checkpoint pair to `<dir>/<height>.ckpt` on a thread of its own (a state is up to GB: never
    /// under the node's lock), then removes files below `tip - (MAX_DEEP_REORG + checkpoint_every)`, which no allowed
    /// reorganisation can need. Errors are only logged: a missing file means a deeper rebuild, never a wrong state.
    pub(super) fn spill_checkpoint(&self, height: u32, st: Arc<BlockState>, sp: Arc<BlockState>, tip: u32) {
        let Some(dir) = self.checkpoint_dir.clone() else {
            return;
        };
        if height == 0 {
            return;
        }
        let (chain_id, id) = (self.chain_id, self.id_at(height));
        let keep_from = tip.saturating_sub(crate::params::MAX_DEEP_REORG + self.params.checkpoint_every);
        std::thread::spawn(move || {
            let write = || -> Result<(), String> {
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let tmp = dir.join(format!("{height}.ckpt.tmp"));
                let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(|e| e.to_string())?);
                write_checkpoint(&mut f, &chain_id, height, &id, &st, &sp)?;
                let f = f.into_inner().map_err(|e| e.to_string())?;
                f.sync_all().map_err(|e| e.to_string())?;
                std::fs::rename(&tmp, dir.join(format!("{height}.ckpt"))).map_err(|e| e.to_string())
            };
            if let Err(e) = write() {
                eprintln!("nb-chain: checkpoint {height} not written: {e}");
            }
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for e in entries.flatten() {
                    let name = e.file_name();
                    let h = name.to_str().and_then(|n| n.strip_suffix(".ckpt")).and_then(|n| n.parse::<u32>().ok());
                    if h.is_some_and(|h| h < keep_from) {
                        let _ = std::fs::remove_file(e.path());
                    }
                }
            }
        });
    }

    /// The newest checkpoint file at or below `height` that belongs to this chain (its block id is the best chain's
    /// at its height; a ledger node also checks its commitments), or `None`.
    pub(super) fn checkpoint_from_disk(&self, height: u32) -> Option<(u32, Arc<BlockState>, Arc<BlockState>)> {
        Self::load_for_branch(self.checkpoint_dir.as_deref(), &self.params, &self.chain_id, &self.blocks, height)
    }

    pub(super) fn load_for_branch(
        dir: Option<&std::path::Path>,
        params: &crate::params::ChainParams,
        chain_id: &[u8; 32],
        blocks: &[crate::block::Block],
        height: u32,
    ) -> Option<(u32, Arc<BlockState>, Arc<BlockState>)> {
        let dir = dir?;
        let mut heights: Vec<u32> = std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .filter_map(|e| e.file_name().to_str()?.strip_suffix(".ckpt")?.parse::<u32>().ok())
            .filter(|h| *h > 0 && *h <= height)
            .collect();
        heights.sort_unstable();
        for h in heights.into_iter().rev() {
            let Ok(f) = std::fs::File::open(dir.join(format!("{h}.ckpt"))) else {
                continue;
            };
            let mut input = std::io::BufReader::new(f);
            match read_checkpoint(&mut input, params, chain_id) {
                Ok((h2, id, mut st, mut sp)) if h2 == h && id == blocks[h as usize].id() => {
                    st.times = times_at(blocks, h);
                    sp.times = times_at(blocks, h.saturating_sub(1));
                    if params.ledger.is_some() && check_ledger_checkpoint(params, blocks, h, &st, &sp).is_err() {
                        continue;
                    }
                    return Some((h, Arc::new(st), Arc::new(sp)));
                }
                _ => continue,
            }
        }
        None
    }

    /// Whether the tip is a checkpoint height, the only heights a snapshot is written at.
    pub fn at_checkpoint(&self) -> bool {
        self.height() > 0 && self.height().is_multiple_of(self.params.checkpoint_every)
    }

    /// Streams the snapshot to `out`. Fails (and writes nothing useful) unless the tip is a checkpoint height.
    pub fn write_snapshot<W: Write>(&self, out: &mut W) -> Result<(), String> {
        self.snapshot()?.write(out)
    }

    /// The checkpoint's snapshot as owned data: the models and sums shared (`Arc`), the UTXO set, undo records and
    /// chainwork copied. Taken under the node's lock in moments; written after it is released (`Snapshot::write`),
    /// so a multi-gigabyte write never holds the node. The bytes are
    /// those `write_snapshot` always wrote.
    pub fn snapshot(&self) -> Result<Snapshot, String> {
        if !self.at_checkpoint() || self.checkpoints.back().is_none_or(|(h, _, _)| *h != self.height()) {
            return Err("the tip is not a checkpoint".into());
        }
        Ok(Snapshot {
            chain_id: self.chain_id,
            height: self.height(),
            tip_id: self.tip_id(),
            works: self.works.clone(),
            utxos: self.utxos.map().iter().map(|(o, u)| (*o, u.clone())).collect(),
            totals: [self.unspent_total, self.coinbase_total, self.fees_total],
            undos: self.undos.clone(),
            checkpoints: self.checkpoints.iter().cloned().collect(),
        })
    }

    /// A snapshot at the current tip even when the tip is not a checkpoint height (save-on-shutdown, 2026-12-27): the
    /// tip's state is included as the newest checkpoint, so the next start loads it directly and replays nothing
    /// (`open_state`'s `connect_from` has no blocks to re-check). Only the newest `CHECKPOINTS_KEPT` checkpoints are
    /// kept, matching `read_snapshot`'s cap; deeper history stays in the spilled checkpoint files and the undos. Used
    /// for a clean stop only; `snapshot` (checkpoint-aligned) still backs the periodic snapshots, and the write
    /// rotates the previous checkpoint snapshot to `state.prev.dat`, which stays the fallback if this one does not load.
    pub fn snapshot_tip(&self) -> Result<Snapshot, String> {
        // Already a checkpoint-aligned tip: the ordinary snapshot.
        if self.at_checkpoint() && self.checkpoints.back().is_some_and(|(h, _, _)| *h == self.height()) {
            return self.snapshot();
        }
        let h = self.height();
        let tip = self.tip_state();
        let parent = if h >= 1 {
            self.state_at(h - 1).ok_or("snapshot_tip: the parent state is not kept")?
        } else {
            tip.clone()
        };
        let mut cps: Vec<(u32, Arc<BlockState>, Arc<BlockState>)> = self.checkpoints.iter().cloned().collect();
        cps.push((h, tip, parent));
        let start = cps.len().saturating_sub(super::CHECKPOINTS_KEPT);
        Ok(Snapshot {
            chain_id: self.chain_id,
            height: h,
            tip_id: self.tip_id(),
            works: self.works.clone(),
            utxos: self.utxos.map().iter().map(|(o, u)| (*o, u.clone())).collect(),
            totals: [self.unspent_total, self.coinbase_total, self.fees_total],
            undos: self.undos.clone(),
            checkpoints: cps[start..].to_vec(),
        })
    }
    /// The height a snapshot names, from its first bytes (to choose the blocks to pass to `read_snapshot`).
    pub fn snapshot_height<R: Read>(input: &mut R) -> Option<u32> {
        let mut head = [0u8; 8 + 32 + 4];
        input.read_exact(&mut head).ok()?;
        (&head[..8] == MAGIC || &head[..8] == MAGIC_V07).then(|| u32::from_le_bytes(head[40..44].try_into().unwrap()))
    }

    /// The state of `blocks` (the best chain from genesis to the snapshot's tip) read from a snapshot.
    pub fn read_snapshot<R: Read>(
        params: ChainParams,
        blocks: Vec<Block>,
        input: &mut R,
    ) -> Result<ChainState, String> {
        let genesis = blocks.first().ok_or("no blocks")?.clone();
        let chain_id = genesis.id();
        let mut r = HashReader { inner: &mut *input, hasher: blake3::Hasher::new(), v2: false };
        let v2 = match &r.arr::<8>()? {
            m if m == MAGIC => true,
            m if m == MAGIC_V07 => false,
            _ => return Err("snapshot: bad magic".into()),
        };
        if r.arr::<32>()? != chain_id {
            return Err("snapshot: another chain".into());
        }
        let height = r.u32()?;
        if height as usize + 1 != blocks.len() || r.arr::<32>()? != blocks[height as usize].id() {
            return Err("snapshot: another tip".into());
        }
        if !v2 {
            return Self::read_snapshot_body(params, blocks, chain_id, height, r);
        }
        let hasher = r.hasher;
        let mut dec = zstd::stream::read::Decoder::new(input).map_err(|e| format!("snapshot: {e}"))?;
        let r = HashReader { inner: &mut dec, hasher, v2 };
        Self::read_snapshot_body(params, blocks, chain_id, height, r)
    }

    /// The rest of `read_snapshot`, after the header.
    fn read_snapshot_body<R: Read>(
        params: ChainParams,
        blocks: Vec<Block>,
        chain_id: [u8; 32],
        height: u32,
        mut r: HashReader<R>,
    ) -> Result<ChainState, String> {
        let mut works = Vec::with_capacity(blocks.len());
        for _ in 0..=height {
            works.push(Work::from_le_bytes(&r.arr()?));
        }
        let mut utxos = coins::Coins::default();
        let n = r.count(u32::MAX as u64)?;
        for _ in 0..n {
            let op = get_outpoint(&mut r)?;
            utxos.insert(op, get_utxo(&mut r)?);
        }
        let (unspent_total, coinbase_total, fees_total) = (r.u128()?, r.u128()?, r.u128()?);
        let mut undos = Vec::new();
        for _ in 0..r.count(crate::params::MAX_DEEP_REORG as u64 + 1)? {
            let mut spent = Vec::new();
            for _ in 0..r.count(1 << 20)? {
                let op = get_outpoint(&mut r)?;
                spent.push((op, get_utxo(&mut r)?));
            }
            let mut created = Vec::new();
            for _ in 0..r.count(1 << 20)? {
                created.push(get_outpoint(&mut r)?);
            }
            undos.push(Undo { spent, created, coinbase_out: r.u128()?, fees: r.u128()? });
        }
        let mut checkpoints = VecDeque::new();
        for _ in 0..r.count(2)? {
            let h = r.u32()?;
            let (mut st, mut sp) = if r.v2 {
                let sp = get_state(&mut r, &params, None)?;
                (get_state(&mut r, &params, Some(&sp))?, sp)
            } else {
                (get_state(&mut r, &params, None)?, get_state(&mut r, &params, None)?)
            };
            if h as usize >= blocks.len() {
                return Err("snapshot: a checkpoint above the tip".into());
            }
            // The genesis checkpoint (a young chain's) is its own parent.
            st.times = times_at(&blocks, h);
            sp.times = times_at(&blocks, h.saturating_sub(1));
            checkpoints.push_back((h, Arc::new(st), Arc::new(sp)));
        }
        check_digest(r, "snapshot")?;
        let (h0, st, sp) = checkpoints.back().cloned().ok_or("snapshot: no checkpoint")?;
        if h0 != height {
            return Err("snapshot: the newest checkpoint is not the tip".into());
        }
        if params.ledger.is_some() {
            for (h, st, sp) in &checkpoints {
                check_ledger_checkpoint(&params, &blocks, *h, st, sp)?;
            }
        }
        let state = ChainState {
            params,
            chain_id,
            verify_pow: true,
            blocks,
            undos,
            works,
            states: VecDeque::from([sp, st]),
            checkpoints,
            sync_anchor: None,
            checkpoint_dir: None,
            utxos,
            unspent_total,
            coinbase_total,
            fees_total,
        };
        if !state.conservation() {
            return Err("snapshot: sums do not balance".into());
        }
        Ok(state)
    }
}

/// A ledger node's snapshot start (the node rules): the weights of the checkpoint `h` and of its parent are checked
/// against the tag-1 commitments of the blocks before them, the next model against tag 1 of block `h`, the bound-sum
/// roots against the tag-2 commitments, and GEXP against the genesis calibration carried through the growth events.
fn check_ledger_checkpoint(
    params: &ChainParams,
    blocks: &[Block],
    h: u32,
    st: &BlockState,
    sp: &BlockState,
) -> Result<(), String> {
    let tags = |height: u32| -> Result<crate::ledger::Tags, String> {
        let b = blocks.get(height as usize).ok_or("snapshot: block missing")?;
        let w = b.txs.first().and_then(|cb| cb.inputs.first()).map(|i| &i.witness[..]).unwrap_or(&[]);
        parse_commitment(w, height, params.verify_bind(height + 2) >= 1).ok_or_else(|| "snapshot: commitment".into())
    };
    if h < 2 {
        return Ok(());
    }
    let (t1_h, t2_h, t3_h) = tags(h)?;
    // Block h's tag 3 commits to the history up to its parent; the state of h adds h's own leaf.
    if sp.history.root() != t3_h || st.history.leaves != sp.history.leaves + 1 {
        return Err("snapshot: the history tree does not match tag 3".into());
    }
    let (t1_p, t2_p, _) = tags(h - 1)?;
    let (t1_pp, _, _) = tags(h - 2)?;
    if st.next_root != t1_h || st.bind_next.root != t2_h || st.bind.root != t2_p || sp.bind_next.root != t2_p {
        return Err("snapshot: the state does not match the commitments".into());
    }
    if st.model.weights_root() != t1_p || sp.model.weights_root() != t1_pp {
        return Err("snapshot: the weights do not match the tag-1 commitments".into());
    }
    let genesis = params.genesis_state(&blocks[0].header);
    for s in [&st.model, &sp.model] {
        let want = if s.profile().hash() == genesis.model.profile().hash() {
            genesis.model.clone()
        } else {
            Arc::new(genesis.model.grow(s.profile().clone())?)
        };
        if (0..s.profile().tensors().len()).any(|i| s.gexp(i) != want.gexp(i)) {
            return Err("snapshot: GEXP differs from the genesis calibration".into());
        }
    }
    Ok(())
}

/// A checkpoint's snapshot, owned (`ChainState::snapshot`).
pub struct Snapshot {
    chain_id: [u8; 32],
    height: u32,
    tip_id: [u8; 32],
    works: Vec<crate::work::Work>,
    utxos: Vec<(OutPoint, Utxo)>,
    totals: [u128; 3],
    undos: Vec<Undo>,
    checkpoints: Vec<(u32, Arc<BlockState>, Arc<BlockState>)>,
}

/// The times of the block at height `h` of `blocks` (the best chain from genesis) and of up to `RECENT_TIMES − 1`
/// predecessors, oldest first: a block state's `times`, which state files do not carry.
pub(crate) fn times_at(blocks: &[Block], h: u32) -> Vec<u64> {
    let h = h as usize;
    let from = (h + 1).saturating_sub(crate::params::RECENT_TIMES);
    blocks[from..=h].iter().map(|b| b.header.time).collect()
}

/// The first bytes of a checkpoint file (`write_checkpoint`).
const CKPT_MAGIC: &[u8; 8] = b"NBCKPT02";
/// The previous checkpoint format (read only).
const CKPT_MAGIC_V01: &[u8; 8] = b"NBCKPT01";

/// Writes one checkpoint pair (the state of block `id` at `height` and its parent's state) for chain `chain_id`, ending
/// with its BLAKE3 digest. Older checkpoints go to such files so a node can rebuild the state of a fork point up to
/// `MAX_DEEP_REORG` below its tip without holding them in memory (the node rules, deep-history checkpoints). Local
/// storage only.
pub fn write_checkpoint<W: Write>(
    out: &mut W,
    chain_id: &[u8; 32],
    height: u32,
    id: &[u8; 32],
    st: &BlockState,
    sp: &BlockState,
) -> Result<(), String> {
    write_checkpoint_as(out, chain_id, height, id, st, sp, true)
}

/// `write_checkpoint` in the current format (`v2`) or the previous one (tests of the reader).
pub(crate) fn write_checkpoint_as<W: Write>(
    out: &mut W,
    chain_id: &[u8; 32],
    height: u32,
    id: &[u8; 32],
    st: &BlockState,
    sp: &BlockState,
    v2: bool,
) -> Result<(), String> {
    let io = |e: std::io::Error| format!("checkpoint: {e}");
    let mut w = HashWriter { inner: &mut *out, hasher: blake3::Hasher::new(), v2 };
    w.put(if v2 { CKPT_MAGIC } else { CKPT_MAGIC_V01 }).map_err(io)?;
    w.put(chain_id).map_err(io)?;
    w.put(&height.to_le_bytes()).map_err(io)?;
    w.put(id).map_err(io)?;
    if !v2 {
        put_state(&mut w, st, None).map_err(io)?;
        put_state(&mut w, sp, None).map_err(io)?;
        let digest = *w.hasher.finalize().as_bytes();
        return w.inner.write_all(&digest).map_err(io);
    }
    let hasher = w.hasher;
    let mut enc = zstd::stream::Encoder::new(out, ZSTD_LEVEL).map_err(io)?;
    let mut w = HashWriter { inner: &mut enc, hasher, v2 };
    put_state(&mut w, sp, None).map_err(io)?;
    put_state(&mut w, st, Some(sp)).map_err(io)?;
    let digest = *w.hasher.finalize().as_bytes();
    w.inner.write_all(&digest).map_err(io)?;
    enc.finish().map_err(io)?;
    Ok(())
}

/// Checks the digest that ends a file against what was read, and that nothing follows it.
fn check_digest<R: Read>(r: HashReader<R>, what: &str) -> Result<(), String> {
    let digest = *r.hasher.finalize().as_bytes();
    let mut tail = [0u8; 32];
    r.inner.read_exact(&mut tail).map_err(|e| format!("{what}: {e}"))?;
    if tail != digest {
        return Err(format!("{what}: checksum"));
    }
    let mut more = [0u8; 1];
    if r.inner.read(&mut more).map_err(|e| format!("{what}: {e}"))? != 0 {
        return Err(format!("{what}: bytes after the end"));
    }
    Ok(())
}

/// Reads a checkpoint file: its height, block id, state and parent state. Fails on another chain, a bad digest or
/// anything unexpected (the caller then replays from an older checkpoint, which gives the same state).
pub fn read_checkpoint<R: Read>(
    input: &mut R,
    params: &ChainParams,
    chain_id: &[u8; 32],
) -> Result<(u32, [u8; 32], BlockState, BlockState), String> {
    let mut r = HashReader { inner: &mut *input, hasher: blake3::Hasher::new(), v2: false };
    let v2 = match &r.arr::<8>()? {
        m if m == CKPT_MAGIC => true,
        m if m == CKPT_MAGIC_V01 => false,
        _ => return Err("checkpoint: bad magic".into()),
    };
    if &r.arr::<32>()? != chain_id {
        return Err("checkpoint: another chain".into());
    }
    let height = r.u32()?;
    let id = r.arr::<32>()?;
    if !v2 {
        let st = get_state(&mut r, params, None)?;
        let sp = get_state(&mut r, params, None)?;
        check_digest(r, "checkpoint")?;
        return Ok((height, id, st, sp));
    }
    let hasher = r.hasher;
    let mut dec = zstd::stream::read::Decoder::new(input).map_err(|e| format!("checkpoint: {e}"))?;
    let mut r = HashReader { inner: &mut dec, hasher, v2 };
    let sp = get_state(&mut r, params, None)?;
    let st = get_state(&mut r, params, Some(&sp))?;
    check_digest(r, "checkpoint")?;
    Ok((height, id, st, sp))
}

impl Snapshot {
    /// The checkpoint height.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Streams it to `out`, ending with its BLAKE3 digest.
    pub fn write<W: Write>(&self, out: &mut W) -> Result<(), String> {
        self.write_as(out, true)
    }

    /// `write` in the current format (`v2`) or the previous one (tests of the reader).
    pub(crate) fn write_as<W: Write>(&self, out: &mut W, v2: bool) -> Result<(), String> {
        let io = |e: std::io::Error| format!("snapshot: {e}");
        let mut w = HashWriter { inner: &mut *out, hasher: blake3::Hasher::new(), v2 };
        w.put(if v2 { MAGIC } else { MAGIC_V07 }).map_err(io)?;
        w.put(&self.chain_id).map_err(io)?;
        w.put(&self.height.to_le_bytes()).map_err(io)?;
        w.put(&self.tip_id).map_err(io)?;
        if !v2 {
            self.write_body(&mut w)?;
            let digest = *w.hasher.finalize().as_bytes();
            return w.inner.write_all(&digest).map_err(io);
        }
        let hasher = w.hasher;
        let mut enc = zstd::stream::Encoder::new(out, ZSTD_LEVEL).map_err(io)?;
        let mut w = HashWriter { inner: &mut enc, hasher, v2 };
        self.write_body(&mut w)?;
        let digest = *w.hasher.finalize().as_bytes();
        w.inner.write_all(&digest).map_err(io)?;
        enc.finish().map_err(io)?;
        Ok(())
    }

    /// Everything after the header, without the digest.
    fn write_body<W: Write>(&self, w: &mut HashWriter<W>) -> Result<(), String> {
        let io = |e: std::io::Error| format!("snapshot: {e}");
        for wk in &self.works {
            w.put(&wk.to_le_bytes()).map_err(io)?;
        }
        w.put(&(self.utxos.len() as u64).to_le_bytes()).map_err(io)?;
        for (op, u) in &self.utxos {
            put_outpoint(w, op).map_err(io)?;
            put_utxo(w, u).map_err(io)?;
        }
        for t in self.totals {
            w.put(&t.to_le_bytes()).map_err(io)?;
        }
        w.put(&(self.undos.len() as u64).to_le_bytes()).map_err(io)?;
        for u in &self.undos {
            w.put(&(u.spent.len() as u64).to_le_bytes()).map_err(io)?;
            for (op, utxo) in &u.spent {
                put_outpoint(w, op).map_err(io)?;
                put_utxo(w, utxo).map_err(io)?;
            }
            w.put(&(u.created.len() as u64).to_le_bytes()).map_err(io)?;
            for op in &u.created {
                put_outpoint(w, op).map_err(io)?;
            }
            w.put(&u.coinbase_out.to_le_bytes()).map_err(io)?;
            w.put(&u.fees.to_le_bytes()).map_err(io)?;
        }
        w.put(&(self.checkpoints.len() as u64).to_le_bytes()).map_err(io)?;
        for (h, st, sp) in &self.checkpoints {
            w.put(&h.to_le_bytes()).map_err(io)?;
            if w.v2 {
                put_state(w, sp, None).map_err(io)?;
                put_state(w, st, Some(sp)).map_err(io)?;
            } else {
                put_state(w, st, None).map_err(io)?;
                put_state(w, sp, None).map_err(io)?;
            }
        }
        Ok(())
    }
}
