//! The devices and workers of the GPU miner.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use nb_cpuminer::{Session, Unit};
use nb_pow::cuda::{self, AuditStats, Auditor, DeviceInfo, GpuAttempt, GpuModel, Kernel, SharedModel, Workspace};

pub use nb_pow::cuda::{EMULATED, SUPPORTED, devices};

/// Consecutive failures to set up a job's model on a device before the device is taken out of service (a failure can
/// be transient while the workspaces of a previous profile are being freed).
const SETUP_RETRIES: u32 = 20;

/// How the devices mine.
#[derive(Clone, Debug)]
pub struct Config {
    /// Workers per device, each with its own workspace and stream.
    pub workers: usize,
    /// The largest number of attempts per launch sequence; a device uses the largest of `max_batch`, `max_batch / 2`,
    /// ... for which its model and workspaces fit.
    pub max_batch: usize,
    /// Device memory left free, in bytes.
    pub reserve: usize,
    /// One attempt in `audit_every` is offered to the reference auditor.
    pub audit_every: u64,
    /// The kernel path to mine on (`None`: each device's default, tensor cores where available).
    pub kernel: Option<Kernel>,
}

impl Default for Config {
    fn default() -> Config {
        Config { workers: 1, max_batch: 8, reserve: 512 << 20, audit_every: 64, kernel: None }
    }
}

/// The resident model of a device and the batch its workspaces use.
#[derive(Default)]
struct Slot {
    model: Option<SharedModel>,
    batch: usize,
}

/// One device in use: its model, counters and service state.
pub struct Device {
    pub info: DeviceInfo,
    /// The path the device mines on.
    pub kernel: Kernel,
    /// The path a winning nonce is re-evaluated on (`None`: one path only; the C reference decides).
    pub second: Option<Kernel>,
    cfg: Config,
    out: AtomicBool,
    pub attempts: AtomicU64,
    pub batches: AtomicU64,
    /// Winning nonces re-evaluated before submission, and how many were confirmed.
    pub rechecks: AtomicU64,
    pub rechecks_ok: AtomicU64,
    sampled: AtomicU64,
    slot: Mutex<Slot>,
    auditor: Auditor,
}

impl Device {
    /// A device mining on `cfg.kernel` (or its default path). It must have passed [`cuda::selftest_device`].
    pub fn new(info: DeviceInfo, cfg: Config) -> Result<Device, String> {
        let kernel = match cfg.kernel.or(info.default_kernel()) {
            Some(k) if info.kernels.contains(&k) => k,
            Some(k) => return Err(format!("{} cannot run the {} path", info.label(), k.name())),
            None => return Err(info.unsupported()),
        };
        Ok(Device {
            second: info.second_path(kernel),
            auditor: Auditor::start(info.label()),
            info,
            kernel,
            cfg,
            out: AtomicBool::new(false),
            attempts: AtomicU64::new(0),
            batches: AtomicU64::new(0),
            rechecks: AtomicU64::new(0),
            rechecks_ok: AtomicU64::new(0),
            sampled: AtomicU64::new(0),
            slot: Mutex::new(Slot::default()),
        })
    }

    /// True until a re-check or an audit disagreed, or the device failed.
    pub fn in_service(&self) -> bool {
        !self.out.load(Ordering::SeqCst) && !self.auditor.has_failed()
    }

    pub fn audits(&self) -> &Arc<AuditStats> {
        &self.auditor.stats
    }

    /// The batch of the device's workspaces (0 before the first job).
    pub fn batch(&self) -> usize {
        self.slot.lock().map_or(0, |s| s.batch)
    }

    fn take_out(&self, why: &str) {
        if !self.out.swap(true, Ordering::SeqCst) {
            eprintln!("{}: {why}; the device is out of service", self.info.label());
        }
    }

    /// The device's model holding the job's state and lane file (created or uploaded as needed), and the batch.
    fn model_for(&self, unit: &Unit) -> Result<(SharedModel, usize), String> {
        let profile = unit.model.profile();
        let mut slot = self.slot.lock().map_err(|_| "model slot poisoned")?;
        let same = slot.model.as_ref().is_some_and(|m| m.read().is_ok_and(|g| g.profile().hash() == profile.hash()));
        if !same {
            slot.model = None; // freed once the workspaces on it are gone
            let batch =
                cuda::batch_that_fits(profile, self.info.index, self.cfg.workers, self.cfg.max_batch, self.cfg.reserve);
            if batch == 0 {
                return Err(format!(
                    "the model of {} parameters and {} workspace(s) do not fit in the device memory",
                    profile.active_params(),
                    self.cfg.workers
                ));
            }
            slot.model = Some(GpuModel::create(profile.clone(), self.info.index)?);
            slot.batch = batch;
        }
        let (model, batch) = (slot.model.clone().expect("model"), slot.batch);
        drop(slot);
        let held = {
            let g = model.read().map_err(|_| "model lock poisoned")?;
            g.holds(&unit.job.weights_id, &unit.dataset) && g.holds_bind(unit.bind_level(), &unit.bsum)
        };
        if !held {
            let mut g = model.write().map_err(|_| "model lock poisoned")?;
            g.upload_state(&unit.model, &unit.job.weights_id)?;
            g.upload_dataset(&unit.dataset)?;
            g.upload_bind(unit.bind_level(), &unit.bsum)?;
        }
        Ok((model, batch))
    }
}

/// Prepares `info` for mining and returns the device with a line for the log, or why it is refused. The start-up
/// self-test of every kernel path runs only when `self_test` is set (opt-in, 2026-12-27 user decision); a normal
/// start skips it. Winning nonces are re-checked on a second path regardless, so a wrong device result never ships.
pub fn prepare(info: &DeviceInfo, cfg: &Config, self_test: bool) -> Result<(Device, String), String> {
    let tested = if self_test {
        let times = cuda::selftest_device(info)?;
        let parts: Vec<String> = times.iter().map(|(k, s)| format!("{} {s:.1} s", k.name())).collect();
        format!("self-test passed ({})", parts.join(", "))
    } else {
        "self-test skipped (run --selftest to verify the device)".to_string()
    };
    let device = Device::new(info.clone(), cfg.clone())?;
    let second = device.second.map_or_else(
        || match nb_pow::cpu::engine() {
            Some(e) => format!("the CPU engine ({} path)", e.path().name()),
            None => "the C reference".to_string(),
        },
        |k| format!("the {} path", k.name()),
    );
    let line = format!(
        "{}: {tested}; mining on the {} path, winning nonces re-checked on {second}",
        info.label(),
        device.kernel.name()
    );
    Ok((device, line))
}

/// Starts the device's workers on the session.
pub fn spawn_workers(session: &Session, device: &Arc<Device>) -> Vec<JoinHandle<()>> {
    (0..device.cfg.workers.max(1))
        .map(|w| {
            let (session, device) = (session.clone(), device.clone());
            thread::Builder::new()
                .name(format!("gpu{}-{w}", device.info.index))
                .spawn(move || work(&session, &device, w))
                .expect("spawn a GPU worker")
        })
        .collect()
}

fn work(session: &Session, device: &Device, worker: usize) {
    let mut ws: Option<Workspace> = None;
    let mut failures = 0u32;
    while !session.stopped() && device.in_service() {
        let Some(unit) = session.current() else {
            thread::sleep(Duration::from_millis(20));
            continue;
        };
        // A workspace of another profile is freed first, so that the new model fits.
        if ws.as_ref().is_some_and(|w| w.profile().hash() != unit.model.profile().hash()) {
            ws = None;
        }
        let (model, batch) = match device.model_for(&unit) {
            Ok(m) => m,
            Err(e) => {
                ws = None;
                failures += 1;
                if failures >= SETUP_RETRIES {
                    device.take_out(&format!("worker {worker}: {e}"));
                    return;
                }
                eprintln!("{} worker {worker}: {e}; retrying", device.info.label());
                thread::sleep(Duration::from_millis(500));
                continue;
            }
        };
        failures = 0;
        if ws.as_ref().is_none_or(|w| !Arc::ptr_eq(w.model(), &model)) {
            drop(ws.take()); // the old buffers are freed before the new ones are allocated
            match Workspace::new(&model, device.kernel, batch) {
                Ok(w) => ws = Some(w),
                Err(e) => {
                    device.take_out(&format!("worker {worker}: {e}"));
                    return;
                }
            }
        }
        drop(model);
        let Some(w) = ws.as_mut() else { continue };
        if !mine(session, device, &unit, w, worker) {
            return;
        }
    }
}

/// Mines `unit` until it is superseded, solved or the miner stops. False when the device was taken out of service.
fn mine(session: &Session, device: &Device, unit: &Unit, w: &mut Workspace, worker: usize) -> bool {
    let lane = unit.job.lane as usize;
    while !session.stopped() && device.in_service() && !session.superseded(unit) {
        let Some((start, n)) = unit.take_nonces(w.batch() as u64) else {
            thread::sleep(Duration::from_millis(20)); // solved: wait for the next job
            return true;
        };
        let keys: Vec<[u8; 32]> = (start..start + n).map(|nonce| unit.key(nonce)).collect();
        let bind = (unit.bind_level(), &unit.bsum);
        let results = match w.attempts(&unit.job.weights_id, &unit.dataset, bind, &keys, lane) {
            Ok(Some(r)) => r,
            Ok(None) => return true, // another worker moved the model to a newer job
            Err(e) => {
                device.take_out(&format!("worker {worker}: {e}"));
                return false;
            }
        };
        device.batches.fetch_add(1, Ordering::Relaxed);
        for (i, (a, key)) in results.iter().zip(&keys).enumerate() {
            let nonce = start + i as u64;
            device.attempts.fetch_add(1, Ordering::Relaxed);
            session.stats().attempts.fetch_add(1, Ordering::Relaxed);
            if device.sampled.fetch_add(1, Ordering::Relaxed).is_multiple_of(device.cfg.audit_every.max(1)) {
                let (st, ds, bs, k, level, a) =
                    (unit.model.clone(), unit.dataset.clone(), unit.bsum.clone(), *key, unit.bind_level(), *a);
                device.auditor.offer_check(move || {
                    let r = st.attempt_bound_fast(&ds, &k, lane, level, &bs);
                    r.record() == a.record && r.digest() == a.digest && r.ticket() == a.ticket
                });
            }
            if unit.share_target.admits(&a.ticket) {
                session.report_share(unit, nonce);
            }
            if unit.target.admits(&a.ticket) {
                device.rechecks.fetch_add(1, Ordering::Relaxed);
                match confirm(device, unit, w, key, nonce, a) {
                    Some(true) => {
                        device.rechecks_ok.fetch_add(1, Ordering::Relaxed);
                        session.report_solution(unit, nonce);
                    }
                    Some(false) => {
                        device.take_out("a winning nonce was not confirmed on the second kernel path");
                        return false;
                    }
                    None => return true, // the model moved on: the job is stale
                }
            }
        }
    }
    true
}

/// Re-evaluates a winning attempt before it is submitted: on the device's other kernel path, or, on a device with one
/// path (sm_61, dp4a only), on the CPU: the fast CPU engine (`nb_pow::cpu`, a separate implementation self-tested
/// against the C reference, seconds per attempt at full size), or the C reference itself when no engine path passed
/// its self-test (minutes). Either is a different implementation from the device kernel that found the attempt, as
/// hard rule 2 asks. `None` when the model no longer holds the job's state.
fn confirm(
    device: &Device,
    unit: &Unit,
    w: &mut Workspace,
    key: &[u8; 32],
    _nonce: u64,
    a: &GpuAttempt,
) -> Option<bool> {
    let lane = unit.job.lane as usize;
    if device.second.is_none() {
        let r = unit.model.attempt_bound_fast(&unit.dataset, key, lane, unit.bind_level(), &unit.bsum);
        return Some(r.record() == a.record && r.digest() == a.digest && r.ticket() == a.ticket);
    }
    match w.recheck(&unit.job.weights_id, &unit.dataset, (unit.bind_level(), &unit.bsum), key, lane, a) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{}: re-check failed: {e}", device.info.label());
            Some(false)
        }
    }
}
