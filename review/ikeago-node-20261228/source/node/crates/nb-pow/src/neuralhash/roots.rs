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
