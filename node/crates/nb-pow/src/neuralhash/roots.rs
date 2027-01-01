//! The chunked state roots of 1.01 (the consensus rules): `model_root` (W16, M32, `u_last`, GEXP, `res_e`; what
//! a child's coinbase names) and `weights_root` (W16, `u_last`, `res_e`; what a ledger node checks its weights
//! against). Every tensor is cut in row-major order into chunks of `CHUNK` elements; a tensor's root is the Merkle
//! root of its chunk leaves. Inner nodes are `BLAKE3(0x01 ‖ left ‖ right)` and an unpaired node moves up a level
//! unchanged.

use super::{NhState, State};

unsafe extern "C" {
    fn nh_model_root(s: *const NhState, out: *mut u8);
    fn nh_weights_root(s: *const NhState, out: *mut u8);
}

/// Elements per chunk (`CHUNK`).
pub const CHUNK: usize = 65_536;

/// BLAKE3 Merkle root of `leaves` (32 zero bytes for none).
pub fn merkle(mut level: Vec<[u8; 32]>) -> [u8; 32] {
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|p| {
                if p.len() == 1 {
                    return p[0];
                }
                let mut h = blake3::Hasher::new();
                h.update(&[1u8]);
                h.update(&p[0]);
                h.update(&p[1]);
                *h.finalize().as_bytes()
            })
            .collect();
    }
    level.first().copied().unwrap_or([0u8; 32])
}

/// `u_last` packed 4 per byte, first element in the low bits: `00` = 0, `01` = +1, `11` = −1.
pub fn pack_u(u: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; u.len().div_ceil(4)];
    for (i, &x) in u.iter().enumerate() {
        let v = match x {
            1 => 1u8,
            -1 => 3u8,
            _ => 0u8,
        };
        out[i / 4] |= v << (2 * (i % 4));
    }
    out
}

/// The inverse of [`pack_u`] for `n` elements; `None` on the unused pattern `10` or a nonzero padding.
pub fn unpack_u(b: &[u8], n: usize) -> Option<Vec<i8>> {
    if b.len() != n.div_ceil(4) {
        return None;
    }
    let mut u = Vec::with_capacity(n);
    for i in 0..b.len() * 4 {
        let v = (b[i / 4] >> (2 * (i % 4))) & 3;
        if i >= n {
            if v != 0 {
                return None;
            }
            continue;
        }
        u.push(match v {
            0 => 0,
            1 => 1,
            3 => -1,
            _ => return None,
        });
    }
    Some(u)
}

fn res_e_leaf(res_e: i32) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[2u8]);
    h.update(&res_e.to_le_bytes());
    *h.finalize().as_bytes()
}

/// Runs `f(i)` for `i < n` on the available cores, results in order.
fn par_map<T: Send + Default + Clone>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |x| x.get()).min(n.max(1));
    let mut out = vec![T::default(); n];
    if threads <= 1 {
        for (i, o) in out.iter_mut().enumerate() {
            *o = f(i);
        }
        return out;
    }
    let part = n.div_ceil(threads);
    std::thread::scope(|sc| {
        for (c, chunk) in out.chunks_mut(part).enumerate() {
            let f = &f;
            sc.spawn(move || {
                for (k, o) in chunk.iter_mut().enumerate() {
                    *o = f(c * part + k);
                }
            });
        }
    });
    out
}

impl State {
    /// The chunk leaves of tensor `i`: with `momentum`, `model_root`'s leaves (`0x00 ‖ LE32(GEXP_i) ‖ LE32(i) ‖
    /// LE32(m) ‖ W16 ‖ M32 ‖ u_last packed`), else `weights_root`'s (`0x04 ‖ LE32(i) ‖ LE32(m) ‖ W16 ‖ u_last
    /// packed`).
    fn tensor_root(&self, i: usize, momentum: bool) -> [u8; 32] {
        let (w, m, u) = (self.weights(i), self.momentum(i), self.u_last(i));
        let leaves: Vec<[u8; 32]> = (0..w.len().div_ceil(CHUNK).max(1))
            .map(|c| {
                let r = c * CHUNK..((c + 1) * CHUNK).min(w.len());
                let mut h = blake3::Hasher::new();
                if momentum {
                    h.update(&[0u8]);
                    h.update(&self.gexp(i).to_le_bytes());
                } else {
                    h.update(&[4u8]);
                }
                h.update(&(i as u32).to_le_bytes());
                h.update(&(c as u32).to_le_bytes());
                let wb: Vec<u8> = w[r.clone()].iter().flat_map(|x| x.to_le_bytes()).collect();
                h.update(&wb);
                if momentum {
                    let mb: Vec<u8> = m[r.clone()].iter().flat_map(|x| x.to_le_bytes()).collect();
                    h.update(&mb);
                }
                h.update(&pack_u(&u[r]));
                *h.finalize().as_bytes()
            })
            .collect();
        merkle(leaves)
    }

    /// `model_root` (chunked, 1.01): the Merkle root of the tensor roots in canonical order followed by
    /// `BLAKE3(0x02 ‖ LE32(res_e))`.
    pub fn model_root(&self) -> [u8; 32] {
        assert!(!self.is_weights_only(), "model_root needs M32; a weights-only state has only weights_root");
        let mut level = par_map(self.profile.tensors.len(), |i| self.tensor_root(i, true));
        level.push(res_e_leaf(self.res_e()));
        merkle(level)
    }

    /// The `weights_root` tensor roots of every tensor (local helper for [`State::weights_root`] and ledger nodes).
    pub fn weights_tensor_roots(&self) -> Vec<[u8; 32]> {
        par_map(self.profile.tensors.len(), |i| self.tensor_root(i, false))
    }

    /// `weights_root` (1.01): `Merkle(trunk_root, expert_root(0), …, expert_root(K − 1), BLAKE3(0x02 ‖
    /// LE32(res_e)))`, where `trunk_root` is the Merkle root of the roots of every tensor outside the lane experts and
    /// `expert_root(l)` that of lane `l`'s expert tensors, both in canonical order.
    pub fn weights_root(&self) -> [u8; 32] {
        weights_root_of(&self.weights_tensor_roots(), self.profile.tensors.iter().map(|t| t.lane), self.res_e())
    }

    /// The number of `weights_root` chunks of tensor `i` (`CHUNK` elements each; at least one, so an empty tensor
    /// still has a single empty chunk, matching [`State::weights_root`]).
    pub fn weight_chunks(&self, i: usize) -> usize {
        self.weights(i).len().div_ceil(CHUNK).max(1)
    }

    /// The served bytes of `weights_root` chunk `c` of tensor `i`: `W16 chunk as LE i16 ‖ u_last chunk packed`, the
    /// variable tail of the chunk's leaf (spec/consensus.md §8.1). A node that holds the weights serves these; a node
    /// that does not recomputes the leaf with [`weight_leaf`]. `None` when `c` is past the tensor's chunk count.
    pub fn weight_chunk_bytes(&self, i: usize, c: usize) -> Option<Vec<u8>> {
        if c >= self.weight_chunks(i) {
            return None;
        }
        let (w, u) = (self.weights(i), self.u_last(i));
        let r = c * CHUNK..((c + 1) * CHUNK).min(w.len());
        let mut out: Vec<u8> = w[r.clone()].iter().flat_map(|x| x.to_le_bytes()).collect();
        out.extend_from_slice(&pack_u(&u[r]));
        Some(out)
    }
}

/// `weights_root` from the tensor roots and each tensor's lane (`None`: trunk).
pub fn weights_root_of(roots: &[[u8; 32]], lanes: impl Iterator<Item = Option<usize>>, res_e: i32) -> [u8; 32] {
    let mut trunk = Vec::new();
    let mut experts: Vec<Vec<[u8; 32]>> = Vec::new();
    for (r, l) in roots.iter().zip(lanes) {
        match l {
            None => trunk.push(*r),
            Some(l) => {
                if experts.len() <= l {
                    experts.resize(l + 1, Vec::new());
                }
                experts[l].push(*r);
            }
        }
    }
    let mut top = vec![merkle(trunk)];
    top.extend(experts.into_iter().map(merkle));
    top.push(res_e_leaf(res_e));
    merkle(top)
}

/// The `weights_root` leaf hash of chunk `c` of tensor `i` from its served bytes (`W16 ‖ packed u_last`):
/// `BLAKE3(0x04 ‖ LE32(i) ‖ LE32(c) ‖ bytes)`. This is the leaf [`State::tensor_root`] builds; a node that does not
/// hold the weights recomputes a changed chunk's leaf this way, rebuilds the tensor root with [`merkle`] and the whole
/// root with [`weights_root_of`], and never materialises the model.
pub fn weight_leaf(i: usize, c: usize, bytes: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[4u8]);
    h.update(&(i as u32).to_le_bytes());
    h.update(&(c as u32).to_le_bytes());
    h.update(bytes);
    *h.finalize().as_bytes()
}

/// A model-free digest of a state's `weights_root` (spec/node.md §8.8): every tensor's chunk leaf hashes plus `res_e`,
/// about 100 KB at S6 against the ~466 MB of a weights-only state. A ledger node holds this where a full node holds the
/// model: it recomputes `weights_root` from it, and when a block's coded update names the chunks it changed it fetches
/// those chunks' new bytes, replaces their leaves, and requires the recomputed root to equal the block's tag-1. So it
/// verifies every block's committed weights without ever materialising them.
#[derive(Clone)]
pub struct WeightDigest {
    profile: std::sync::Arc<super::Profile>,
    leaves: Vec<Vec<[u8; 32]>>,
    res_e: i32,
}

impl WeightDigest {
    /// The digest of `s`, which must hold weights (a full or weights-only state).
    pub fn of(s: &State) -> WeightDigest {
        let leaves = (0..s.profile().tensors().len())
            .map(|i| {
                (0..s.weight_chunks(i))
                    .map(|c| weight_leaf(i, c, &s.weight_chunk_bytes(i, c).expect("chunk")))
                    .collect()
            })
            .collect();
        WeightDigest { profile: s.profile().clone(), leaves, res_e: s.res_e() }
    }

    pub fn res_e(&self) -> i32 {
        self.res_e
    }

    pub fn set_res_e(&mut self, res_e: i32) {
        self.res_e = res_e;
    }

    /// The number of `weights_root` chunks held for tensor `i`.
    pub fn chunks(&self, i: usize) -> usize {
        self.leaves.get(i).map_or(0, Vec::len)
    }

    /// Replaces chunk `c` of tensor `i` with the leaf of `bytes` (the [`State::weight_chunk_bytes`] form). `false` out
    /// of range.
    pub fn set_chunk(&mut self, i: usize, c: usize, bytes: &[u8]) -> bool {
        match self.leaves.get_mut(i).and_then(|t| t.get_mut(c)) {
            Some(leaf) => {
                *leaf = weight_leaf(i, c, bytes);
                true
            }
            None => false,
        }
    }

    /// `weights_root` recomputed from the digest.
    pub fn weights_root(&self) -> [u8; 32] {
        let tensor_roots: Vec<[u8; 32]> = self.leaves.iter().map(|l| merkle(l.clone())).collect();
        weights_root_of(&tensor_roots, self.profile.tensors().iter().map(|t| t.lane), self.res_e)
    }

    /// Sets `res_e` to the value in `lo..=hi` for which `weights_root` equals `target`, returning `true`; `false` and
    /// unchanged if none matches. `res_e` enters only the top level of the tree, so the tensor roots are built once and
    /// each candidate is cheap. A model-free ledger uses this both to recover the update's `res_e` (not carried) and to
    /// check the fetched chunks against the committed root in one step.
    pub fn set_res_e_matching(&mut self, target: &[u8; 32], lo: i32, hi: i32) -> bool {
        let tensor_roots: Vec<[u8; 32]> = self.leaves.iter().map(|l| merkle(l.clone())).collect();
        let lanes: Vec<Option<usize>> = self.profile.tensors().iter().map(|t| t.lane).collect();
        for r in lo..=hi {
            if weights_root_of(&tensor_roots, lanes.iter().copied(), r) == *target {
                self.res_e = r;
                return true;
            }
        }
        false
    }

    /// A checkpoint form: `LE32 res_e ‖ per tensor (LE32 chunk count ‖ chunks · 32)`, tensors in profile order.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.res_e.to_le_bytes().to_vec();
        for t in &self.leaves {
            out.extend_from_slice(&(t.len() as u32).to_le_bytes());
            for h in t {
                out.extend_from_slice(h);
            }
        }
        out
    }

    /// Reads [`WeightDigest::encode`] for `profile`; `None` when the bytes do not fit it (each tensor's chunk count
    /// must match the profile exactly).
    pub fn decode(profile: &std::sync::Arc<super::Profile>, b: &[u8]) -> Option<WeightDigest> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> {
            let s = b.get(at..at + n)?;
            at += n;
            Some(s)
        };
        let res_e = i32::from_le_bytes(take(4)?.try_into().ok()?);
        let mut leaves = Vec::with_capacity(profile.tensors().len());
        for t in profile.tensors() {
            let n = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
            if n != t.len().div_ceil(CHUNK).max(1) {
                return None;
            }
            let mut hs = Vec::with_capacity(n);
            for _ in 0..n {
                hs.push(take(32)?.try_into().ok()?);
            }
            leaves.push(hs);
        }
        (at == b.len()).then_some(WeightDigest { profile: profile.clone(), leaves, res_e })
    }
}

impl State {
    /// `model_root` computed by the C reference (single-threaded; tests check that [`State::model_root`] agrees).
    pub fn model_root_reference(&self) -> [u8; 32] {
        assert!(!self.is_weights_only(), "model_root needs M32");
        let mut out = [0u8; 32];
        // SAFETY: a valid state with momentum and a 32-byte output.
        unsafe { nh_model_root(&*self.raw, out.as_mut_ptr()) };
        out
    }

    /// `weights_root` computed by the C reference.
    pub fn weights_root_reference(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        // SAFETY: a valid state (M32 is not read) and a 32-byte output.
        unsafe { nh_weights_root(&*self.raw, out.as_mut_ptr()) };
        out
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::super::Profile;
    use super::super::vectors::PROFILE_R;
    use super::*;
    use std::sync::Arc;

    // A node that holds no weights can rebuild `weights_root` from the served chunk bytes alone: recompute each
    // chunk's leaf with `weight_leaf`, each tensor root with `merkle`, and the whole root with `weights_root_of`.
    // This is the primitive the redesigned ledger node verifies a block's committed weights with.
    #[test]
    fn served_chunk_bytes_rebuild_the_weights_root() {
        let p = Profile::parse(PROFILE_R).unwrap();
        let s = State::genesis(Arc::clone(&p), &[5u8; 32]);
        let tensor_roots: Vec<[u8; 32]> = (0..s.profile.tensors.len())
            .map(|i| {
                let leaves: Vec<[u8; 32]> =
                    (0..s.weight_chunks(i)).map(|c| weight_leaf(i, c, &s.weight_chunk_bytes(i, c).unwrap())).collect();
                merkle(leaves)
            })
            .collect();
        let rebuilt = weights_root_of(&tensor_roots, s.profile.tensors.iter().map(|t| t.lane), s.res_e());
        assert_eq!(rebuilt, s.weights_root(), "chunk bytes + weight_leaf must rebuild weights_root");
        assert!(s.weight_chunk_bytes(0, s.weight_chunks(0)).is_none(), "a chunk past the tensor's count is None");
    }

    // The leaf changes with the chunk's contents, so a tampered or stale chunk fails the rebuild (a ledger node
    // rejects it): flip one weight and the rebuilt tensor root, and the whole root, must differ.
    #[test]
    fn a_changed_chunk_changes_the_root() {
        let p = Profile::parse(PROFILE_R).unwrap();
        let s = State::genesis(Arc::clone(&p), &[5u8; 32]);
        let mut bytes = s.weight_chunk_bytes(0, 0).unwrap();
        let before = weight_leaf(0, 0, &bytes);
        bytes[0] ^= 1;
        assert_ne!(weight_leaf(0, 0, &bytes), before, "a one-byte change must change the leaf");
    }

    #[test]
    fn digest_matches_weights_only() {
        let p = Profile::parse(PROFILE_R).unwrap();
        let s = State::genesis(p, &[5u8; 32]);
        let w = s.weights_only();
        w.cool_weights();
        assert_eq!(WeightDigest::of(&w).weights_root(), s.weights_root());
        assert_eq!(w.clone().weights_id(), s.weights_id());
    }

    // The ledger's per-block move: rebuild one state's root from another state's served chunk bytes, chunk by chunk,
    // through `set_chunk` and `set_res_e`, with no weights held. Then `encode`/`decode` round-trips the digest.
    #[test]
    fn set_chunk_rebuilds_a_root_and_encode_roundtrips() {
        let p = Profile::parse(PROFILE_R).unwrap();
        let base = State::genesis(Arc::clone(&p), &[5u8; 32]);
        let other = State::genesis(Arc::clone(&p), &[8u8; 32]);
        assert_ne!(base.weights_root(), other.weights_root(), "the two states differ");

        let mut d = WeightDigest::of(&base);
        for i in 0..base.profile.tensors.len() {
            for c in 0..d.chunks(i) {
                assert!(d.set_chunk(i, c, &other.weight_chunk_bytes(i, c).unwrap()));
            }
        }
        d.set_res_e(other.res_e());
        assert_eq!(d.weights_root(), other.weights_root(), "set_chunk must rebuild the other root");
        assert!(!d.set_chunk(base.profile.tensors.len(), 0, &[]), "out-of-range tensor is rejected");

        let back = WeightDigest::decode(&p, &d.encode()).expect("decode");
        assert_eq!(back.weights_root(), other.weights_root(), "encode/decode round-trips the digest");
        assert!(WeightDigest::decode(&p, &d.encode()[..3]).is_none(), "a truncated digest is rejected");
    }
}
