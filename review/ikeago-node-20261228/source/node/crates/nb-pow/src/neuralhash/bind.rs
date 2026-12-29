//! 1.01 pieces of the model step and of an attempt, all computed by the C reference: verification binding (the bound
//! sum `Σ*`, its root and Merkle proofs, attempts bound to it; the integer NeuralHash rules), the step under the
//! download cap with its deterministic fallback, the canonical coded update, and a ledger node's step from a decoded
//! update (the NeuralHash rules).

use std::ffi::{c_int, c_void};

use super::{Attempt, Dataset, GradSum, NhOpts, NhResult, NhState, Profile, RES_E_MIN, State, TensorInfo, zeroed_box};

/// Entries per bind chunk (`BIND_CHUNK`).
pub const BIND_CHUNK: usize = 4_096;

#[repr(C)]
struct NhBsum {
    n: i64,
    nleaves: i64,
    chunk: *mut i32,
}

unsafe extern "C" {
    fn nh_opts_default(o: *mut NhOpts, p: *const super::NhProfile);
    fn nh_attempt_ex(
        s: *const NhState,
        ds: *const super::NhDataset,
        key: *const u8,
        lane: c_int,
        o: *const NhOpts,
        r: *mut NhResult,
    ) -> c_int;
    fn nh_bind_nchunks(p: *const super::NhProfile) -> i64;
    fn nh_bsum_from_entries(b: *mut NhBsum, p: *const super::NhProfile, entries: *const i32, pm: *const i32);
    fn nh_bsum_alloc(b: *mut NhBsum, n: i64);
    fn nh_bsum_copy(dst: *mut NhBsum, src: *const NhBsum);
    fn nh_bsum_free(b: *mut NhBsum);
    fn nh_bsum_cbytes(b: *const NhBsum, c: i64, out: *mut u8);
    fn nh_bind_root(b: *const NhBsum, out: *mut u8);
    fn nh_bind_proof(b: *const NhBsum, c: i64, out: *mut u8) -> usize;
    fn nh_bind_verify(proof: *const u8, len: usize, nleaves: i64, root: *const u8) -> c_int;
    fn nh_step_capped(
        s: *mut NhState,
        g: *const *const i64,
        k: c_int,
        n_attempts: c_int,
        hprime: c_int,
        step_mul: i64,
        res_e_old: c_int,
        hmax: i64,
        res_e_min: c_int,
        max_delta: i64,
    ) -> c_int;
    fn nh_delta_sizes(s: *const NhState, g: *const *const i64, k: c_int, rho: c_int, lane_size: *mut i64) -> i64;
    fn nh_code_tensor(u: *const i8, p: *const i8, n: usize, out: *mut u8) -> usize;
    fn nh_apply_update(s: *mut NhState, u: *const *const i8, hprime: c_int, step_mul: i64, res_e_new: c_int);
}

/// A bound sum `Σ*`: the trunk part of a step's exact gradient sum in chunks of `BIND_CHUNK` entries, or the empty
/// sum (before the chain's first step).
pub struct BoundSum {
    raw: Box<NhBsum>,
    /// `bind_root`, computed once: the sum never changes after construction, and the root hashes every chunk (seconds
    /// at S6; it was computed again for every job, under the node lock).
    root: std::sync::OnceLock<[u8; 32]>,
}

// SAFETY: the sum owns its chunk array; it is read-only after construction.
unsafe impl Send for BoundSum {}
// SAFETY: as above.
unsafe impl Sync for BoundSum {}

impl Drop for BoundSum {
    fn drop(&mut self) {
        if !self.raw.chunk.is_null() {
            // SAFETY: the array was allocated by the C reference and is freed once.
            unsafe { nh_bsum_free(&mut *self.raw) };
        }
    }
}

impl Clone for BoundSum {
    fn clone(&self) -> BoundSum {
        let mut raw: Box<NhBsum> = zeroed_box();
        if self.raw.nleaves > 0 {
            // SAFETY: `self.raw` is a valid sum; `raw` is zeroed and receives a fresh copy.
            unsafe { nh_bsum_copy(&mut *raw, &*self.raw) };
        }
        BoundSum { raw, root: self.root.clone() }
    }
}

impl BoundSum {
    /// The empty sum: `W` is 32 zero bytes and the masks are unchanged.
    pub fn empty() -> BoundSum {
        BoundSum { raw: zeroed_box(), root: std::sync::OnceLock::new() }
    }

    /// `Σ*` of a step's gradient sum: its trunk tensors' entries, which must each fit an i32 (they do for at most
    /// 65,537 attempts). The empty sum for a sum of no attempts.
    pub fn of_sum(profile: &Profile, sum: &GradSum) -> BoundSum {
        if sum.count() == 0 {
            return BoundSum::empty();
        }
        let mut entries: Vec<i32> = Vec::new();
        for (t, s) in profile.tensors().iter().zip(&sum.sums) {
            if t.lane.is_some() {
                continue;
            }
            match s {
                Some(v) => entries.extend(v.iter().map(|&x| i32::try_from(x).expect("a bound entry fits an i32"))),
                None => entries.extend(std::iter::repeat_n(0, t.len())),
            }
        }
        let mut raw: Box<NhBsum> = zeroed_box();
        // SAFETY: `entries` holds every trunk entry of the profile in order; `raw` is zeroed and filled by the call.
        unsafe { nh_bsum_from_entries(&mut *raw, &*profile.raw, entries.as_ptr(), std::ptr::null()) };
        BoundSum { raw, root: std::sync::OnceLock::new() }
    }

    /// The chunk entries, `leaves() * BIND_CHUNK` of them (a checkpoint writes them).
    pub fn entries(&self) -> &[i32] {
        if self.raw.chunk.is_null() {
            return &[];
        }
        // SAFETY: the array holds `nleaves * BIND_CHUNK` entries owned by `self`.
        unsafe { std::slice::from_raw_parts(self.raw.chunk, self.raw.nleaves as usize * BIND_CHUNK) }
    }

    /// A sum of `leaves` chunks from its entries (reading a checkpoint; no signed part).
    pub fn from_entries(leaves: u64, entries: &[i32]) -> Result<BoundSum, String> {
        // checked: a wrapped product could match a short array and ask the C side for an absurd allocation
        if leaves.checked_mul(BIND_CHUNK as u64) != Some(entries.len() as u64) {
            return Err("bound sum of the wrong size".into());
        }
        let mut raw: Box<NhBsum> = zeroed_box();
        // SAFETY: `raw` is zeroed; the call allocates `leaves` chunks.
        unsafe { nh_bsum_alloc(&mut *raw, leaves as i64) };
        if leaves > 0 {
            // SAFETY: the array was just allocated with `entries.len()` entries.
            unsafe { std::slice::from_raw_parts_mut(raw.chunk, entries.len()) }.copy_from_slice(entries);
        }
        Ok(BoundSum { raw, root: std::sync::OnceLock::new() })
    }

    /// Chunks of the sum (0 for the empty sum).
    pub fn leaves(&self) -> u64 {
        self.raw.nleaves as u64
    }

    /// `bind_root`: 32 zero bytes for the empty sum.
    pub fn root(&self) -> [u8; 32] {
        *self.root.get_or_init(|| {
            let mut out = [0u8; 32];
            // SAFETY: a valid (possibly empty) sum and a 32-byte output.
            unsafe { nh_bind_root(&*self.raw, out.as_mut_ptr()) };
            out
        })
    }

    /// `cbytes(c)`: the 16,384 bytes of chunk `c`.
    pub fn chunk_bytes(&self, c: u64) -> Option<Vec<u8>> {
        if c >= self.leaves() {
            return None;
        }
        let mut out = vec![0u8; BIND_CHUNK * 4];
        // SAFETY: `c` is a chunk of the sum and `out` holds a whole chunk.
        unsafe { nh_bsum_cbytes(&*self.raw, c as i64, out.as_mut_ptr()) };
        Some(out)
    }

    /// The Merkle proof of chunk `c` (`LE32(c) ‖ cbytes(c) ‖ sibling count ‖ siblings`).
    pub fn proof(&self, c: u64) -> Option<Vec<u8>> {
        if c >= self.leaves() {
            return None;
        }
        // SAFETY: a valid sum; a null output asks for the length only.
        let len = unsafe { nh_bind_proof(&*self.raw, c as i64, std::ptr::null_mut()) };
        let mut out = vec![0u8; len];
        // SAFETY: `out` holds the length just returned.
        unsafe { nh_bind_proof(&*self.raw, c as i64, out.as_mut_ptr()) };
        Some(out)
    }

    /// The C sum (`nh_bsum`), for the device library and the fast CPU engine; valid while `self` lives.
    pub(crate) fn raw_ptr(&self) -> *const c_void {
        (&*self.raw as *const NhBsum).cast()
    }

    /// The number of chunks of a sum over `profile`'s trunk.
    pub fn chunks_of(profile: &Profile) -> u64 {
        // SAFETY: a parsed profile.
        unsafe { nh_bind_nchunks(&*profile.raw) as u64 }
    }
}

/// Whether `proof` proves a chunk of a sum of `leaves` chunks against `root`.
pub fn verify_proof(proof: &[u8], leaves: u64, root: &[u8; 32]) -> bool {
    // SAFETY: the C function reads `len` bytes of `proof` and 32 of `root`, and checks every length itself.
    unsafe { nh_bind_verify(proof.as_ptr(), proof.len(), leaves as i64, root.as_ptr()) == 1 }
}

impl State {
    /// One attempt at binding level `level` (`VERIFY_BIND` at the attempt's height: 0, 1 or 2) against `bsum`.
    pub fn attempt_bound(&self, dataset: &Dataset, key: &[u8; 32], lane: usize, level: u8, bsum: &BoundSum) -> Attempt {
        assert!(lane < self.profile.lanes(), "lane {lane} out of range");
        assert_eq!(dataset.t, self.profile.context(), "dataset context differs from the profile");
        let ds = dataset.raw();
        let mut opts: Box<NhOpts> = zeroed_box();
        // SAFETY: `opts` is a valid, writable struct and the profile is alive.
        unsafe { nh_opts_default(&mut *opts, &*self.profile.raw) };
        opts.bind_level = level as c_int;
        opts.bsum = if level > 0 { (&*bsum.raw as *const NhBsum).cast::<c_void>() } else { std::ptr::null() };
        let mut raw: Box<NhResult> = zeroed_box();
        // SAFETY: valid state, dataset, key, options (whose bound sum outlives the call) and a zeroed result.
        let rc = unsafe { nh_attempt_ex(&*self.raw, &ds, key.as_ptr(), lane as c_int, &*opts, &mut *raw) };
        assert_eq!(rc, 0, "nh_attempt failed");
        Attempt { raw, lens: self.profile.tensors.iter().map(TensorInfo::len).collect() }
    }

    /// [`State::attempt_bound`] on the process's fast CPU engine (`crate::cpu`, self-tested against the reference on
    /// first use) when it has one, else with the reference: the same result, in seconds instead of minutes at full
    /// size. For a ledger node's check of a block's winning attempt; the chain's evaluator stays the reference's.
    pub fn attempt_bound_fast(
        &self,
        dataset: &Dataset,
        key: &[u8; 32],
        lane: usize,
        level: u8,
        bsum: &BoundSum,
    ) -> Attempt {
        if let Some(e) = crate::cpu::engine() {
            let raw = if level > 0 { bsum.raw_ptr() } else { std::ptr::null() };
            // SAFETY: `raw` is the bound sum, alive for the call (null at level 0).
            if let Ok(a) = unsafe { e.attempt_bound_raw(self, dataset, key, lane, level, raw) } {
                return a;
            }
        }
        self.attempt_bound(dataset, key, lane, level, bsum)
    }

    fn sum_ptrs(&self, sum: &GradSum) -> Vec<*const i64> {
        assert_eq!(sum.sums.len(), self.profile.tensors.len(), "gradient sum of another profile");
        sum.sums.iter().map(|g| g.as_ref().map_or(std::ptr::null(), |v| v.as_ptr())).collect()
    }

    /// The model step under the download cap (`max_delta` bytes per active set): the C reference's `nh_step_capped`
    /// with one micro-step. Returns the fallback ratio `ρ_num` it applied (128: no fallback). A sum of no attempts
    /// leaves the state unchanged.
    pub fn step_capped(&mut self, sum: &GradSum, hprime: u32, step_mul: i64, max_delta: u64) -> u8 {
        assert!(!self.is_weights_only(), "a weights-only state cannot take a model step");
        let Some(res_e_old) = sum.res_e else { return 128 };
        let ptrs = self.sum_ptrs(sum);
        let n = sum.count.clamp(1, i32::MAX as usize) as c_int;
        // SAFETY: one pointer per tensor, null or to a sum of that tensor's length, alive for the call.
        let rho = unsafe {
            nh_step_capped(
                &mut *self.raw,
                ptrs.as_ptr(),
                1,
                n,
                hprime.min(i32::MAX as u32) as c_int,
                step_mul,
                res_e_old,
                sum.hmax,
                RES_E_MIN,
                max_delta.min(i64::MAX as u64) as i64,
            )
        };
        rho as u8
    }

    /// `delta_size` of every lane for the step with `sum` at fallback ratio `rho` (tests and diagnostics).
    pub fn delta_sizes(&self, sum: &GradSum, rho: u8) -> Vec<u64> {
        let ptrs = self.sum_ptrs(sum);
        let mut out = vec![0i64; self.profile.lanes().max(1)];
        // SAFETY: as in `step_capped`; `out` has one entry per lane.
        unsafe { nh_delta_sizes(&*self.raw, ptrs.as_ptr(), 1, rho as c_int, out.as_mut_ptr()) };
        out.into_iter().map(|x| x as u64).collect()
    }

    /// A ledger node's step: `u[i]` the decoded update of tensor `i` (`None`: untouched), applied with
    /// `STEP_t(hprime)`; `u_last = u` and `res_e = res_e_new`. M32 is not tracked.
    pub fn apply_update(&mut self, u: &[Option<Vec<i8>>], hprime: u32, res_e_new: i32) -> Result<(), String> {
        if u.len() != self.profile.tensors.len() {
            return Err("update of another profile".into());
        }
        for (t, x) in self.profile.tensors.iter().zip(u) {
            if x.as_ref().is_some_and(|x| x.len() != t.len() || x.iter().any(|v| !(-1..=1).contains(v))) {
                return Err(format!("{}: bad update", t.name));
            }
        }
        let ptrs: Vec<*const i8> = u.iter().map(|x| x.as_ref().map_or(std::ptr::null(), |v| v.as_ptr())).collect();
        // SAFETY: one pointer per tensor, null or to that tensor's length of values in {-1, 0, 1}.
        unsafe { nh_apply_update(&mut *self.raw, ptrs.as_ptr(), hprime.min(i32::MAX as u32) as c_int, 1, res_e_new) };
        Ok(())
    }
}

/// The canonical coded update of one tensor (the NeuralHash rules): the applied update `u` against the prediction
/// `p` (the previous `u_last`), chunk after chunk.
pub fn code_tensor(u: &[i8], p: &[i8]) -> Vec<u8> {
    assert_eq!(u.len(), p.len(), "update and prediction of different lengths");
    // SAFETY: both arrays hold `u.len()` values; a null output asks for the size only.
    let size = unsafe { nh_code_tensor(u.as_ptr(), p.as_ptr(), u.len(), std::ptr::null_mut()) };
    let mut out = vec![0u8; size + 2 * super::roots::CHUNK + 16]; // room for the encoder's scratch per chunk
    // SAFETY: `out` holds the coded size plus slack.
    let n = unsafe { nh_code_tensor(u.as_ptr(), p.as_ptr(), u.len(), out.as_mut_ptr()) };
    out.truncate(n);
    out
}

/// Decodes one coded tensor of `n` elements against the prediction `p` (non-consensus; a canonical stream ends with
/// the state `L` and no bytes left). `None` for a malformed or non-canonical stream.
pub fn decode_tensor(bytes: &[u8], p: &[i8]) -> Option<Vec<i8>> {
    const L: u32 = 1 << 23;
    let n = p.len();
    let mut u = Vec::with_capacity(n);
    let mut at = 0usize;
    let rd = |b: &[u8], at: usize, k: usize| -> Option<u64> {
        let s = b.get(at..at + k)?;
        Some(s.iter().rev().fold(0u64, |a, &x| (a << 8) | x as u64))
    };
    for k in (0..n.max(1)).step_by(super::roots::CHUNK) {
        if n == 0 {
            break;
        }
        let m = (n - k).min(super::roots::CHUNK);
        let plen = rd(bytes, at, 4)? as usize;
        let fa = [rd(bytes, at + 4, 2)? as u32, rd(bytes, at + 6, 2)? as u32];
        let fb = [rd(bytes, at + 8, 2)? as u32, rd(bytes, at + 10, 2)? as u32];
        let f =
            [[fa[0], fa[1], 4096u32.checked_sub(fa[0] + fa[1])?], [fb[0], fb[1], 4096u32.checked_sub(fb[0] + fb[1])?]];
        let payload = bytes.get(at + 12..at + 12 + plen)?;
        if plen < 4 {
            return None;
        }
        let mut x = rd(payload, 0, 4)? as u32;
        let mut pos = 4usize;
        for i in 0..m {
            let pi = p[k + i];
            let c = if pi != 0 { 0 } else { 1 };
            let slot = x % 4096;
            let (mut b, mut s) = (0u32, 3usize);
            for (sy, &fs) in f[c].iter().enumerate() {
                if slot < b + fs {
                    s = sy;
                    break;
                }
                b += fs;
            }
            if s == 3 {
                return None;
            }
            x = f[c][s] * (x / 4096) + slot - b;
            while x < L {
                x = (x << 8) | *payload.get(pos)? as u32;
                pos += 1;
            }
            u.push(match (pi != 0, s) {
                (true, 0) => pi,
                (true, 1) | (false, 0) => 0,
                (true, _) => -pi,
                (false, 1) => 1,
                (false, _) => -1,
            });
        }
        if x != L || pos != plen {
            return None;
        }
        at += 12 + plen;
    }
    (at == bytes.len()).then_some(u)
}

/// The chunk source of [`State::attempt_fetch`]: `cbytes(c)` already checked against the committed root, or `None`.
pub type FetchChunk<'a> = dyn FnMut(u64) -> Option<Vec<u8>> + 'a;

unsafe extern "C" fn fetch_trampoline(ctx: *mut c_void, c: i64, out: *mut u8) -> c_int {
    // SAFETY: `ctx` is the `&mut &mut FetchChunk` that `attempt_fetch` passes for the duration of the call.
    let f = unsafe { &mut *(ctx as *mut &mut FetchChunk) };
    match f(c as u64) {
        Some(b) if b.len() == BIND_CHUNK * 4 => {
            // SAFETY: the C reference passes a buffer of `BIND_CHUNK * 4` bytes.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), out, b.len()) };
            0
        }
        _ => 1,
    }
}

impl State {
    /// One attempt bound to a sum of `leaves` chunks that the caller does not hold: each chunk the attempt needs (the
    /// 8 of the binding block once layer 0 has run, then the 4 of the ticket once the digest exists) is asked from
    /// `fetch` (a ledger node: `getwbind` with Merkle proofs, the node rules). One replay; check
    /// [`Attempt::bind_failed`] before using the ticket.
    pub fn attempt_fetch(
        &self,
        dataset: &Dataset,
        key: &[u8; 32],
        lane: usize,
        level: u8,
        leaves: u64,
        fetch: &mut FetchChunk,
    ) -> Attempt {
        assert!(lane < self.profile.lanes(), "lane {lane} out of range");
        let ds = dataset.raw();
        let mut opts: Box<NhOpts> = zeroed_box();
        // SAFETY: `opts` is a valid, writable struct and the profile is alive.
        unsafe { nh_opts_default(&mut *opts, &*self.profile.raw) };
        let mut f: &mut FetchChunk = fetch;
        opts.bind_level = level as c_int;
        opts.bind_fetch = Some(fetch_trampoline);
        opts.bind_ctx = (&mut f as *mut &mut FetchChunk).cast::<c_void>();
        opts.bind_n = leaves as i64;
        let lens: Vec<usize> = self.profile.tensors.iter().map(TensorInfo::len).collect();
        let mut raw: Box<NhResult> = zeroed_box();
        // The process's fast CPU engine when it has one (the same code as the reference, self-tested against it),
        // else, or when the engine's attempt fails, the reference.
        let mut rc = -1;
        if let Some(entry) = crate::cpu::engine_entry() {
            // SAFETY: as the reference's call below; the engine's copy of the reference has the same contract.
            rc = unsafe { entry(&*self.raw, &ds, key.as_ptr(), lane as c_int, &*opts, &mut *raw) };
            if rc != 0 {
                drop(Attempt { raw, lens: lens.clone() }); // frees what the failed attempt allocated
                raw = zeroed_box();
            }
        }
        if rc != 0 {
            // SAFETY: valid state, dataset, key and options; the callback context outlives the call.
            rc = unsafe { nh_attempt_ex(&*self.raw, &ds, key.as_ptr(), lane as c_int, &*opts, &mut *raw) };
        }
        assert_eq!(rc, 0, "nh_attempt failed");
        Attempt { raw, lens }
    }
}

impl Attempt {
    /// A chunk fetch of [`State::attempt_fetch`] failed: the ticket is not valid.
    pub fn bind_failed(&self) -> bool {
        self.raw.bind_failed != 0
    }

    /// The layer-0 residual digest `r0` (level 2).
    pub fn r0(&self) -> [u8; 32] {
        self.raw.r0
    }

    /// The chunks the attempt read: the 8 of the binding block (level 2) and the 4 of the ticket (level 1).
    pub fn bind_positions(&self) -> ([i64; 8], [i64; 4]) {
        (self.raw.a_pos, self.raw.c_pos)
    }
}
