//! NeuralHash on CUDA devices: a safe wrapper of the device path in `pow/cuda` (`nbg_*`), compiled with the `cuda`
//! feature (or, as a host emulation with one device, with `cuda-emu`). The C reference stays the definition. The
//! guards of a device are the caller's, with the tools here:
//! - [`selftest`] of every kernel path at start-up (the pinned vectors regenerated on the device, byte for byte, the
//!   batched path against single attempts); a device that fails is not used;
//! - [`Workspace::recheck`]: a result re-evaluated on the device's other kernel path (tensor cores and dp4a share
//!   everything but the integer products), for every winning nonce before it is submitted;
//! - [`Auditor`]: sampled results recomputed on the reference engine (the self-tested CPU engine, else the C reference) on a background thread; a mismatch marks the
//!   device failed.
//!
//! Objects:
//! - [`GpuModel`]: the resident model of one device (W16, its int8 copies, GEXP and the lane file), shared by the
//!   device's workspaces behind an `RwLock` ([`SharedModel`]): an attempt holds the read lock, an upload the write
//!   lock, so the model never changes under an attempt.
//! - [`Workspace`]: one worker's buffers for up to `batch` attempts per launch sequence, on its own stream. Used by one
//!   thread at a time.
//!
//! Unsafe boundary: the C objects are opaque pointers owned by the wrappers and freed once in `Drop`. The profile, the
//! state's weights and the lane file a model was given are copied to the device during the upload call; the model
//! keeps its profile alive (an `Arc`), and each workspace keeps its model alive.

use std::ffi::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use crate::neuralhash::bind::BoundSum;
use crate::neuralhash::{Attempt, Dataset, GradSum, NhResult, Profile, State, zeroed_box};

#[repr(C)]
struct RawModel {
    _private: [u8; 0],
}
#[repr(C)]
struct RawCtx {
    _private: [u8; 0],
}

const NBG_NO_GRADS: u32 = 1;
const NBG_NO_MASK_HASH: u32 = 2;
const NBG_SUM_ADD: u32 = 8;
const NBG_SUM_SUB: u32 = 16;
const NBG_KERNEL_DP4A: c_int = 1;
const NBG_KERNEL_TC: c_int = 2;

/// `nbg_bind`: the binding level and the reference's bound sum (`nh_bsum`, which must outlive the attempts using it).
#[repr(C)]
struct RawBind {
    level: c_int,
    bsum: *const c_void,
}

unsafe extern "C" {
    fn nbg_model_upload_bind(m: *mut RawModel, b: *const RawBind) -> c_int;
    fn nbg_sum_reset(c: *mut RawCtx) -> c_int;
    fn nbg_sum_read(c: *mut RawCtx, out: *const *mut i64, touched: *mut u8, hmax: *mut i64, res_e: *mut c_int) -> i64;
    fn nbg_device_count() -> c_int;
    fn nbg_device_cc(device: c_int) -> c_int;
    fn nbg_auto_kernel(device: c_int) -> c_int;
    fn nbg_selftest_kernel(device: c_int, kernel: c_int, err: *mut c_char, len: usize) -> c_int;
    fn nbg_model_create(p: *const c_void, device: c_int) -> *mut RawModel;
    fn nbg_model_destroy(m: *mut RawModel);
    fn nbg_model_upload_state(m: *mut RawModel, s: *const c_void) -> c_int;
    fn nbg_model_upload_dataset(m: *mut RawModel, ds: *const c_void) -> c_int;
    fn nbg_create_shared_batch(m: *mut RawModel, batch: c_int) -> *mut RawCtx;
    fn nbg_destroy(c: *mut RawCtx);
    fn nbg_set_kernel(c: *mut RawCtx, kernel: c_int) -> c_int;
    fn nbg_attempt(
        c: *mut RawCtx,
        key: *const u8,
        lane: c_int,
        force_j: c_int,
        gclip: i64,
        r: *mut NhResult,
        gexp_out: *mut c_int,
        flags: u32,
    ) -> c_int;
    fn nbg_attempt_batch(
        c: *mut RawCtx,
        n: c_int,
        keys: *const [u8; 32],
        lane: c_int,
        gclip: i64,
        r: *mut NhResult,
        flags: u32,
    ) -> c_int;
    fn nbg_recheck_other_path(c: *mut RawCtx, key: *const u8, lane: c_int, gclip: i64, r: *const NhResult) -> c_int;
    fn nbg_model_bytes(p: *const c_void) -> usize;
    fn nbg_workspace_bytes(p: *const c_void, batch: c_int) -> usize;
    fn nbg_device_free(device: c_int) -> usize;
}

/// True when the library is the host emulation (`cuda-emu` without `cuda`): one device, both paths, slow.
pub const EMULATED: bool = cfg!(not(feature = "cuda"));

/// A kernel path of the integer products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// int8 tensor cores (sm_75 and later).
    Tc,
    /// `__dp4a` (sm_61 and later).
    Dp4a,
}

impl Kernel {
    fn raw(self) -> c_int {
        match self {
            Kernel::Tc => NBG_KERNEL_TC,
            Kernel::Dp4a => NBG_KERNEL_DP4A,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Kernel::Tc => "tc",
            Kernel::Dp4a => "dp4a",
        }
    }
    pub fn parse(s: &str) -> Option<Kernel> {
        match s {
            "tc" => Some(Kernel::Tc),
            "dp4a" => Some(Kernel::Dp4a),
            _ => None,
        }
    }
}

/// The compute capabilities the library is built for; other devices are refused.
pub const SUPPORTED: &str = "6.1 (GTX 10, dp4a only), 7.5 (RTX 20, T4), 8.0 (A100), 8.6 (RTX 30, A10), \
                             8.9 (RTX 40, L4), 9.0 (H100), 10.0 (B200), 12.0 (RTX 50)";

/// A CUDA device as the runtime reports it.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub index: usize,
    /// Compute capability, major * 10 + minor (0 in the emulation).
    pub cc: u32,
    /// The kernel paths the device runs, the default first (empty: unsupported, below sm_61).
    pub kernels: Vec<Kernel>,
}

impl DeviceInfo {
    /// A short label for logs, e.g. `GPU 1 (sm_89)`.
    pub fn label(&self) -> String {
        if EMULATED {
            format!("GPU {} (host emulation)", self.index)
        } else {
            format!("GPU {} (sm_{})", self.index, self.cc)
        }
    }

    /// Why this device is refused.
    pub fn unsupported(&self) -> String {
        format!(
            "{} has compute capability {}.{}, which is not supported; supported: {SUPPORTED}",
            self.label(),
            self.cc / 10,
            self.cc % 10
        )
    }

    /// The default kernel path (`None`: unsupported).
    pub fn default_kernel(&self) -> Option<Kernel> {
        self.kernels.first().copied()
    }

    /// The path a winning nonce is re-evaluated on when mining on `k` (`None`: the device has one path).
    pub fn second_path(&self, k: Kernel) -> Option<Kernel> {
        self.kernels.iter().copied().find(|&o| o != k)
    }
}

/// The devices of this machine (empty without a driver or a device).
pub fn devices() -> Vec<DeviceInfo> {
    // SAFETY: no arguments; returns a count (0 when CUDA is unavailable).
    let n = unsafe { nbg_device_count() }.max(0) as usize;
    (0..n)
        .map(|i| {
            // SAFETY: a device index below the count.
            let (cc, auto) = unsafe { (nbg_device_cc(i as c_int), nbg_auto_kernel(i as c_int)) };
            let kernels = match auto {
                _ if EMULATED => vec![Kernel::Dp4a, Kernel::Tc],
                NBG_KERNEL_TC => vec![Kernel::Tc, Kernel::Dp4a],
                NBG_KERNEL_DP4A => vec![Kernel::Dp4a],
                _ => Vec::new(),
            };
            DeviceInfo { index: i, cc: cc.max(0) as u32, kernels }
        })
        .collect()
}

fn cstr(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The start-up self-test of one kernel path of a device: the pinned vectors regenerated on the device and compared
/// byte for byte (R, R_s1, R_s2, the trace, R_bind, and S6, S6_bind, testnet's P6 and P6_bind in `cuda` builds; dev
/// builds may leave the full-size ones out with NB_CUDA_S6=0 or NBG_SKIP_S6, release builds never), and batched
/// attempts against single ones. A device that fails must not be used.
pub fn selftest(device: usize, kernel: Kernel) -> Result<(), String> {
    // The self-test regenerates its vectors with the C reference, which keeps whole profiles and states on its stack
    // (`nh_profile` alone is about 1.5 MB): it runs on its own thread with `SELFTEST_STACK`, whatever thread calls it
    // (a miner's per-device thread, the node, the periodic re-test of a device taken out of service).
    let run = move || {
        let mut err = [0 as c_char; 1024];
        // SAFETY: `err` has room for 1024 bytes; the C side writes a NUL-terminated message.
        let rc = unsafe { nbg_selftest_kernel(device as c_int, kernel.raw(), err.as_mut_ptr(), err.len()) };
        if rc == 0 { Ok(()) } else { Err(cstr(&err)) }
    };
    std::thread::Builder::new()
        .name(format!("gpu{device}-selftest"))
        .stack_size(SELFTEST_STACK)
        .spawn(run)
        .map_err(|e| format!("cannot start the self-test thread: {e}"))?
        .join()
        .map_err(|_| "the self-test thread panicked".to_string())?
}

/// Stack of the thread a device self-test runs on (the C reference's vector generation needs several MB).
pub const SELFTEST_STACK: usize = 64 << 20;

/// Self-tests every kernel path of `device`; returns the seconds each took, or the first failure.
pub fn selftest_device(device: &DeviceInfo) -> Result<Vec<(Kernel, f64)>, String> {
    if device.kernels.is_empty() {
        return Err(device.unsupported());
    }
    let mut out = Vec::new();
    for &k in &device.kernels {
        let t0 = Instant::now();
        selftest(device.index, k)
            .map_err(|e| format!("{}: self-test of the {} path failed: {e}", device.label(), k.name()))?;
        out.push((k, t0.elapsed().as_secs_f64()));
    }
    Ok(out)
}

/// Device memory of one model of `profile` (bytes).
pub fn model_bytes(profile: &Profile) -> usize {
    // SAFETY: a parsed profile; the call only counts allocations (no device memory is taken).
    unsafe { nbg_model_bytes(profile.raw_ptr()) }
}

/// Device memory of one workspace of `profile` for `batch` attempts per launch (bytes).
pub fn workspace_bytes(profile: &Profile, batch: usize) -> usize {
    // SAFETY: as `model_bytes`.
    unsafe { nbg_workspace_bytes(profile.raw_ptr(), batch.min(i32::MAX as usize) as c_int) }
}

/// Free memory of `device` now (bytes).
pub fn device_free(device: usize) -> usize {
    // SAFETY: a device index; returns 0 on error.
    unsafe { nbg_device_free(device as c_int) }
}

/// The largest batch, at most `max_batch`, for which one model and `workers` workspaces fit in the free memory of
/// `device` with `reserve` bytes left over (0: not even batch 1 fits). Call it before the device's model exists.
pub fn batch_that_fits(profile: &Profile, device: usize, workers: usize, max_batch: usize, reserve: usize) -> usize {
    let free = device_free(device);
    let model = model_bytes(profile);
    let mut b = max_batch.max(1);
    while b >= 1 {
        let ws = workspace_bytes(profile, b);
        if ws > 0 && model + reserve + workers.max(1) * ws <= free {
            return b;
        }
        b /= 2;
    }
    0
}

/// The resident model of one device.
pub struct GpuModel {
    raw: *mut RawModel,
    profile: Arc<Profile>,
    device: usize,
    /// The uploaded state's weights id and lane file (kept alive, compared by address).
    state_id: Option<[u8; 32]>,
    dataset: Option<Arc<Dataset>>,
    /// What the uploaded binding is (level 0 and no sum until one is uploaded): see [`GpuModel::upload_bind_raw`].
    bind: BindKey,
    /// The bound sum uploaded by [`GpuModel::upload_bind`], kept alive while the device library may read it.
    _bind_hold: Option<Arc<BoundSum>>,
}

/// The binding key of a job's bound sum held in an `Arc` (its address is stable while the model holds it).
fn job_bind_key(level: u8, bsum: &Arc<BoundSum>) -> BindKey {
    if level == 0 { BindKey::default() } else { BindKey { level, addr: Arc::as_ptr(bsum) as usize, print: [0; 32] } }
}

/// The identity of an uploaded binding: the level, the host address of the bound sum (the device library reads it
/// during attempts at level 1) and a fingerprint of its entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BindKey {
    pub(crate) level: u8,
    pub(crate) addr: usize,
    pub(crate) print: [u8; 32],
}

// SAFETY: the C model is changed only by uploads (`&mut self`, behind the write lock of `SharedModel`); attempts only
// read it, behind the read lock. The C side sets its device on every call.
unsafe impl Send for GpuModel {}
// SAFETY: as above.
unsafe impl Sync for GpuModel {}

/// A model behind the lock that keeps uploads and attempts apart.
pub type SharedModel = Arc<RwLock<GpuModel>>;

impl Drop for GpuModel {
    fn drop(&mut self) {
        // SAFETY: `raw` was made by `nbg_model_create` and is destroyed once; no workspace outlives the model, since
        // each holds the `Arc` of its `SharedModel`.
        unsafe { nbg_model_destroy(self.raw) };
    }
}

impl GpuModel {
    /// An empty model of `profile` on `device`.
    pub fn create(profile: Arc<Profile>, device: usize) -> Result<SharedModel, String> {
        // SAFETY: a parsed profile, kept alive by the `Arc` stored in the model.
        let raw = unsafe { nbg_model_create(profile.raw_ptr(), device as c_int) };
        if raw.is_null() {
            return Err(format!("cannot create a model on GPU {device} (out of memory?)"));
        }
        Ok(Arc::new(RwLock::new(GpuModel {
            raw,
            profile,
            device,
            state_id: None,
            dataset: None,
            bind: BindKey::default(),
            _bind_hold: None,
        })))
    }

    /// The identity of the uploaded binding.
    pub(crate) fn bind_key(&self) -> BindKey {
        self.bind
    }

    /// Uploads a binding (`bsum`: the reference's `nh_bsum` of the bound sum, null for level 0) unless `key` is the
    /// resident one.
    ///
    /// # Safety
    /// `bsum` must point to a valid `nh_bsum` (or be null) that stays alive and unchanged for every attempt made on
    /// this model until the next upload of a binding: the device library reads it on the host at level 1.
    pub(crate) unsafe fn upload_bind_raw(&mut self, key: BindKey, bsum: *const c_void) -> Result<(), String> {
        if self.bind == key {
            return Ok(());
        }
        let b = RawBind { level: key.level as c_int, bsum };
        // SAFETY: a live model; `b` is valid for the call and the caller keeps `bsum` alive as documented.
        if unsafe { nbg_model_upload_bind(self.raw, &b) } != 0 {
            self.bind = BindKey::default();
            return Err(format!("uploading the bound sum to GPU {} failed", self.device));
        }
        self.bind = key;
        Ok(())
    }

    /// Uploads a job's binding (`level` and its bound sum `Σ*`) unless it is resident; the model keeps the sum alive.
    pub fn upload_bind(&mut self, level: u8, bsum: &Arc<BoundSum>) -> Result<(), String> {
        let key = job_bind_key(level, bsum);
        if self.bind == key {
            return Ok(());
        }
        let raw = if level == 0 { std::ptr::null() } else { bsum.raw_ptr() };
        // SAFETY: `raw` is the sum kept in `_bind_hold` below (or null), alive until the next binding upload.
        unsafe { self.upload_bind_raw(key, raw)? };
        self._bind_hold = (level > 0).then(|| bsum.clone());
        Ok(())
    }

    /// True when the job's binding is the resident one.
    pub fn holds_bind(&self, level: u8, bsum: &Arc<BoundSum>) -> bool {
        self.bind == job_bind_key(level, bsum)
    }

    pub fn profile(&self) -> &Arc<Profile> {
        &self.profile
    }

    pub fn device(&self) -> usize {
        self.device
    }

    /// True when the state named `weights_id` and the lane file `dataset` are resident.
    pub fn holds(&self, weights_id: &[u8; 32], dataset: &Arc<Dataset>) -> bool {
        self.state_id == Some(*weights_id) && self.dataset.as_ref().is_some_and(|d| Arc::ptr_eq(d, dataset))
    }

    /// Uploads `state` (named by `weights_id`) unless it is resident.
    pub fn upload_state(&mut self, state: &State, weights_id: &[u8; 32]) -> Result<(), String> {
        if self.state_id == Some(*weights_id) {
            return Ok(());
        }
        if !Arc::ptr_eq(state.profile(), &self.profile) && state.profile().hash() != self.profile.hash() {
            return Err("the state has another profile than the device model".into());
        }
        self.state_id = None;
        // SAFETY: a live model and a state of its profile, read during the call (the device keeps a copy).
        if unsafe { nbg_model_upload_state(self.raw, state.raw_ptr()) } != 0 {
            return Err(format!("uploading the state to GPU {} failed", self.device));
        }
        self.state_id = Some(*weights_id);
        Ok(())
    }

    /// Uploads `dataset` unless it is resident.
    pub fn upload_dataset(&mut self, dataset: &Arc<Dataset>) -> Result<(), String> {
        if self.dataset.as_ref().is_some_and(|d| Arc::ptr_eq(d, dataset)) {
            return Ok(());
        }
        if dataset.context() != self.profile.context() {
            return Err("the lane file's context differs from the profile".into());
        }
        self.dataset = None;
        // SAFETY: a live model; the C view of the dataset is valid for the call and the device copies it.
        if dataset.with_raw(|ds| unsafe { nbg_model_upload_dataset(self.raw, ds) }) != 0 {
            return Err(format!("uploading the lane file to GPU {} failed", self.device));
        }
        self.dataset = Some(dataset.clone());
        Ok(())
    }
}

/// The outcome of a device attempt without gradients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuAttempt {
    pub record: u32,
    pub digest: [u8; 32],
    pub ticket: [u8; 32],
    /// The largest pre-clip residual magnitude (sets the next state's `res_e`).
    pub hmax: i64,
}

/// One worker's buffers on a device, bound to a [`SharedModel`].
pub struct Workspace {
    raw: *mut RawCtx,
    model: SharedModel,
    profile: Arc<Profile>,
    batch: usize,
    kernel: Kernel,
    results: Box<[NhResult]>,
}

// SAFETY: a workspace is used by one thread at a time (`&mut self`); it may move between threads (the C side sets
// its device and stream on every call). The result buffers hold no gradients (null pointers).
unsafe impl Send for Workspace {}

impl Drop for Workspace {
    fn drop(&mut self) {
        // SAFETY: `raw` was made by `nbg_create_shared_batch` and is destroyed once, before the model it points to
        // (the `Arc` in `self.model` is dropped after this).
        unsafe { nbg_destroy(self.raw) };
    }
}

impl Workspace {
    /// A workspace for up to `batch` attempts per launch on `model`, on kernel path `kernel`.
    pub fn new(model: &SharedModel, kernel: Kernel, batch: usize) -> Result<Workspace, String> {
        let batch = batch.clamp(1, 1024);
        let g = model.read().map_err(|_| "model lock poisoned")?;
        // SAFETY: a live model; the workspace keeps its `Arc`.
        let raw = unsafe { nbg_create_shared_batch(g.raw, batch as c_int) };
        if raw.is_null() {
            return Err(format!("cannot create a workspace of batch {batch} on GPU {} (out of memory?)", g.device));
        }
        // SAFETY: the zeroed `NhResult` is valid (integers, byte arrays and null pointers).
        let results = unsafe { Box::<[NhResult]>::new_zeroed_slice(batch).assume_init() };
        let ws = Workspace { raw, model: model.clone(), profile: g.profile.clone(), batch, kernel, results };
        drop(g);
        // SAFETY: a live workspace.
        if unsafe { nbg_set_kernel(ws.raw, kernel.raw()) } != kernel.raw() {
            return Err(format!("the device cannot run the {} path", kernel.name()));
        }
        Ok(ws)
    }

    pub fn model(&self) -> &SharedModel {
        &self.model
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    pub fn profile(&self) -> &Arc<Profile> {
        &self.profile
    }

    fn check_lane(&self, lane: usize) -> Result<(), String> {
        if lane >= self.profile.lanes() { Err(format!("lane {lane} out of range")) } else { Ok(()) }
    }

    /// Up to `batch` attempts on one lane in one launch sequence (digest and ticket; no gradients), on the state
    /// `weights_id` and the lane file `dataset`. `Ok(None)` when the model holds another state or lane file (another
    /// worker uploaded a newer job's): nothing was run.
    pub fn attempts(
        &mut self,
        weights_id: &[u8; 32],
        dataset: &Arc<Dataset>,
        (level, bsum): (u8, &Arc<BoundSum>),
        keys: &[[u8; 32]],
        lane: usize,
    ) -> Result<Option<Vec<GpuAttempt>>, String> {
        self.run(weights_id, dataset, Some(job_bind_key(level, bsum)), keys, lane, 0)
    }

    /// [`Workspace::attempts`], also adding (`sign` > 0) or subtracting (`sign` < 0) every attempt's clipped
    /// gradients into the workspace's running sum on the device ([`Workspace::sum_read`], [`Workspace::sum_reset`]).
    pub fn attempts_summed(
        &mut self,
        weights_id: &[u8; 32],
        dataset: &Arc<Dataset>,
        keys: &[[u8; 32]],
        lane: usize,
        sign: i8,
    ) -> Result<Option<Vec<GpuAttempt>>, String> {
        self.run(weights_id, dataset, None, keys, lane, if sign < 0 { NBG_SUM_SUB } else { NBG_SUM_ADD })
    }

    /// The batch on the resident state `weights_id`, lane file `dataset` and (when given) binding `bind`; `Ok(None)`
    /// when the model holds other ones (nothing was run).
    pub(crate) fn run(
        &mut self,
        weights_id: &[u8; 32],
        dataset: &Arc<Dataset>,
        bind: Option<BindKey>,
        keys: &[[u8; 32]],
        lane: usize,
        flags: u32,
    ) -> Result<Option<Vec<GpuAttempt>>, String> {
        self.check_lane(lane)?;
        if keys.is_empty() || keys.len() > self.batch {
            return Err(format!("{} attempts for a workspace of batch {}", keys.len(), self.batch));
        }
        let g = self.model.read().map_err(|_| "model lock poisoned")?;
        if !g.holds(weights_id, dataset) || bind.is_some_and(|b| b != g.bind_key()) {
            return Ok(None);
        }
        // SAFETY: a live workspace on a model with a state and a lane file (the read lock is held for the call);
        // `keys.len()` keys of 32 bytes and as many result structs; NBG_NO_GRADS leaves every `g` null (the running
        // sum stays on the device).
        let rc = unsafe {
            nbg_attempt_batch(
                self.raw,
                keys.len() as c_int,
                keys.as_ptr(),
                lane as c_int,
                self.profile.gclip(),
                self.results.as_mut_ptr(),
                NBG_NO_GRADS | NBG_NO_MASK_HASH | flags,
            )
        };
        drop(g);
        if rc != 0 {
            return Err("device attempt failed".into());
        }
        Ok(Some(
            self.results[..keys.len()]
                .iter()
                .map(|r| GpuAttempt { record: r.j, digest: r.digest, ticket: r.ticket, hmax: r.hmax })
                .collect(),
        ))
    }

    /// Empties the running sum.
    pub fn sum_reset(&mut self) -> Result<(), String> {
        // SAFETY: a live workspace.
        if unsafe { nbg_sum_reset(self.raw) } != 0 {
            return Err("clearing the running sum failed".into());
        }
        Ok(())
    }

    /// The running sum as a [`GradSum`]: the touched tensors' sums, the number of attempts added minus subtracted,
    /// the largest `hmax` of the attempts added or subtracted, and the `res_e` of their state (`None` when empty).
    pub fn sum_read(&mut self) -> Result<GradSum, String> {
        let tensors = self.profile.tensors();
        let mut bufs: Vec<Vec<i64>> = tensors.iter().map(|t| vec![0i64; t.len()]).collect();
        let ptrs: Vec<*mut i64> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let mut touched = vec![0u8; tensors.len()];
        let (mut hmax, mut res_e) = (0i64, 0 as c_int);
        // SAFETY: one array per tensor of the tensor's length and one flag per tensor, alive for the call.
        let n = unsafe { nbg_sum_read(self.raw, ptrs.as_ptr(), touched.as_mut_ptr(), &mut hmax, &mut res_e) };
        if n < 0 {
            return Err("reading the running sum failed".into());
        }
        let sums: Vec<Option<Vec<i64>>> = bufs.into_iter().zip(&touched).map(|(b, &t)| (t != 0).then_some(b)).collect();
        let any = sums.iter().any(Option::is_some);
        Ok(GradSum::from_parts(sums, n as usize, hmax, any.then_some(res_e)))
    }

    /// One attempt with its clipped gradients (a validating node's replay), as the reference's [`Attempt`], on the
    /// state `weights_id` and the lane file `dataset` (`Ok(None)`: the model holds others; nothing was run).
    pub fn attempt_full(
        &mut self,
        weights_id: &[u8; 32],
        dataset: &Arc<Dataset>,
        key: &[u8; 32],
        lane: usize,
    ) -> Result<Option<Attempt>, String> {
        self.check_lane(lane)?;
        let g = self.model.read().map_err(|_| "model lock poisoned")?;
        if !g.holds(weights_id, dataset) {
            return Ok(None);
        }
        let mut r: Box<NhResult> = zeroed_box();
        // SAFETY: as `attempts`, for one key; the gradient arrays are allocated with malloc by the C side and owned
        // by the returned `Attempt` (freed with `nh_result_free`).
        let rc = unsafe {
            nbg_attempt(
                self.raw,
                key.as_ptr(),
                lane as c_int,
                -1,
                self.profile.gclip(),
                &mut *r,
                std::ptr::null_mut(),
                NBG_NO_MASK_HASH,
            )
        };
        drop(g);
        let a = Attempt::from_raw(r, &self.profile);
        if rc != 0 {
            return Err("device attempt failed".into());
        }
        Ok(Some(a))
    }

    /// Re-evaluates an attempt on the device's other kernel path and compares record, digest and ticket:
    /// `Ok(Some(true))` if they agree, `Ok(Some(false))` if not (take the device out of service), `Ok(None)` if the
    /// model no longer holds `weights_id` and `dataset`, `Err` if the device has one path only or the call failed.
    pub fn recheck(
        &mut self,
        weights_id: &[u8; 32],
        dataset: &Arc<Dataset>,
        (level, bsum): (u8, &Arc<BoundSum>),
        key: &[u8; 32],
        lane: usize,
        a: &GpuAttempt,
    ) -> Result<Option<bool>, String> {
        self.check_lane(lane)?;
        let g = self.model.read().map_err(|_| "model lock poisoned")?;
        if !g.holds(weights_id, dataset) || !g.holds_bind(level, bsum) {
            return Ok(None);
        }
        let mut r: Box<NhResult> = zeroed_box();
        r.j = a.record;
        r.lane = lane as c_int;
        r.digest = a.digest;
        r.ticket = a.ticket;
        // SAFETY: a live workspace (its model's read lock held), a 32-byte key and a result struct without gradients.
        let rc = unsafe { nbg_recheck_other_path(self.raw, key.as_ptr(), lane as c_int, self.profile.gclip(), &*r) };
        drop(g);
        match rc {
            0 => Ok(Some(true)),
            1 => Ok(Some(false)),
            _ => Err("the device has no second kernel path".into()),
        }
    }
}

/// Counters of an auditor.
#[derive(Default, Debug)]
pub struct AuditStats {
    pub passed: AtomicU64,
    pub failed: AtomicU64,
    /// Samples not taken because the auditor was busy.
    pub skipped: AtomicU64,
}

/// One audit: recomputes a device result on the reference engine and says whether they agree.
type AuditJob = Box<dyn FnOnce() -> bool + Send>;

/// A background thread that recomputes sampled device results on the reference engine (never holding a device or a node lock), one at a time (a sample offered
/// while it is busy is skipped). A mismatch sets `failed`, which the caller treats as "out of service". The thread
/// ends when the auditor is dropped (after the audit in progress).
pub struct Auditor {
    tx: Option<SyncSender<AuditJob>>,
    thread: Option<std::thread::JoinHandle<()>>,
    busy: Arc<AtomicBool>,
    pub stats: Arc<AuditStats>,
    pub failed: Arc<AtomicBool>,
}

impl Auditor {
    /// Starts the thread; `label` prefixes its log lines.
    pub fn start(label: String) -> Auditor {
        let (tx, rx) = sync_channel::<AuditJob>(1);
        let stats = Arc::new(AuditStats::default());
        let failed = Arc::new(AtomicBool::new(false));
        let busy = Arc::new(AtomicBool::new(false));
        let (st, fl, bz) = (stats.clone(), failed.clone(), busy.clone());
        let thread = std::thread::spawn(move || {
            for job in rx {
                let t0 = Instant::now();
                if job() {
                    st.passed.fetch_add(1, Ordering::Relaxed);
                    eprintln!("{label}: reference audit: match ({:.0} s)", t0.elapsed().as_secs_f64());
                } else {
                    st.failed.fetch_add(1, Ordering::Relaxed);
                    fl.store(true, Ordering::SeqCst);
                    eprintln!("{label}: reference audit: MISMATCH; the device is out of service");
                }
                bz.store(false, Ordering::SeqCst);
            }
        });
        Auditor { tx: Some(tx), thread: Some(thread), busy, stats, failed }
    }

    /// True once an audit failed.
    pub fn has_failed(&self) -> bool {
        self.failed.load(Ordering::SeqCst)
    }

    /// True when a sample offered now would be taken (no audit in progress), so that a caller can skip preparing it.
    pub fn is_idle(&self) -> bool {
        !self.busy.load(Ordering::SeqCst)
    }

    /// Offers an audit: `check` recomputes a device result with the reference and returns whether they agree.
    /// Returns false if the auditor was busy (the sample is skipped).
    pub fn offer_check(&self, check: impl FnOnce() -> bool + Send + 'static) -> bool {
        let Some(tx) = &self.tx else { return false };
        if self.busy.swap(true, Ordering::SeqCst) {
            self.stats.skipped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        match tx.try_send(Box::new(check)) {
            Ok(()) => true,
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                self.busy.store(false, Ordering::SeqCst);
                self.stats.skipped.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Offers an unbound device attempt (binding level 0) for audit: record, digest and ticket must equal the
    /// reference's.
    pub fn offer(
        &self,
        state: Arc<State>,
        dataset: Arc<Dataset>,
        key: [u8; 32],
        lane: usize,
        device: GpuAttempt,
    ) -> bool {
        self.offer_check(move || {
            let r = crate::cpu::attempt(&state, &dataset, &key, lane);
            r.record() == device.record && r.digest() == device.digest && r.ticket() == device.ticket
        })
    }

    /// Waits for the audit in progress (and a queued one) and ends the thread.
    pub fn finish(mut self) {
        drop(self.tx.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Auditor {
    fn drop(&mut self) {
        // Do not wait for a reference attempt (minutes at full size) when dropped: the thread ends after it.
        drop(self.tx.take());
        drop(self.thread.take());
    }
}

mod eval;
pub use eval::GpuEvaluator;
