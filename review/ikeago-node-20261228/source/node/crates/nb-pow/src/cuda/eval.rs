//! The device backend of the attempt evaluator ([`Evaluator`]): a validating node's replay of listed shares and its
//! relay-time share checks, in batches on one self-tested device, with the guards of the miner:
//! - every kernel path of the device passes the start-up self-test before the evaluator exists;
//! - one attempt in `audit_every` is recomputed on the reference engine (the CPU engine) on a background thread (ticket, digest, record
//!   and `hmax`, at the batch's binding); the first mismatch takes the device out of service;
//! - a device out of service, or any device error, makes every call return an [`EvalError`]: the caller then uses the
//!   reference;
//! - a refusal that rests on a device result is confirmed by the chain before the block is refused: a ticket above
//!   its target by one attempt on [`crate::neuralhash::eval::ReferenceEngine`], a commitment that differs by the
//!   device's second kernel path (`tickets_second`, `add_to_sum_second`, on a second workspace of the same model);
//!   a disagreement calls `report_mismatch`, which takes the device out of service. So nothing is refused on one
//!   device result alone.
//!
//! The running sum: `add_to_sum` evaluates each run of items that share a lane file in batches whose gradients go
//! into the workspace's sum on the device, reads it back after the run and merges it into the caller's [`GradSum`]
//! (added, or subtracted for `sign` < 0, whose `hmax` is then left alone as the reference does). The device copy
//! never outlives a call, so `read_sum` has nothing to do; keeping it on the device across calls needs an identity
//! for the caller's sum in the interface.
//!
//! The binding: the bound sum is uploaded when the level, its host address or a fingerprint of its entries changes;
//! at level 1 the device library reads it on the host during the attempts, so it is always the sum of the current
//! call (the address is part of the key).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::{
    AuditStats, Auditor, BindKey, DeviceInfo, GpuAttempt, GpuModel, Kernel, SharedModel, Workspace, batch_that_fits,
    selftest_device,
};
use crate::neuralhash::bind::{BIND_CHUNK, BoundSum};
use crate::neuralhash::eval::{Bind, EvalError, Evaluator, Item, Outcome, RESIDENT_ROUNDS, RoundBook, reconcile};
use crate::neuralhash::{GradSum, State};

/// Chunks of a bound sum that its fingerprint hashes (evenly spaced, plus the last).
const PRINT_CHUNKS: u64 = 64;

struct Inner {
    model: Option<SharedModel>,
    batch: usize,
    ws: Option<Workspace>,
    /// The workspace of the second kernel path (on the same model), made when a refusal is confirmed.
    ws2: Option<Workspace>,
    /// Copies kept for audits (made only when a sample is due and the auditor is idle; one per weights id / binding).
    audit_state: Option<([u8; 32], Arc<State>)>,
    audit_bind: Option<(BindKey, Arc<BoundSum>)>,
    /// Resident running sums of the live rounds, newest last (at most `RESIDENT_ROUNDS`; the node rules).
    rounds: std::collections::VecDeque<RoundSlot>,
    /// The device has no room for resident sums next to the rest: every list is replayed in full (logged once).
    resident_off: bool,
}

/// One round's resident running sum (the node rules): a model of its own holding the round's state, bound sum and
/// lane files, and a workspace whose device running sum holds the round's attempts in i32 (`NBG_SUM_ADD`), never read
/// back until a list is reconciled.
struct RoundSlot {
    book: RoundBook,
    model: SharedModel,
    ws: Workspace,
}

/// Device memory one resident round needs for `profile` at `batch`: the model (W16 and its two int8 copies), the bound
/// sum at level 2 (4 bytes per trunk entry, in whole chunks), the running sum (12 bytes per entry: the 4-byte i32 sum
/// plus the 8-byte-per-entry i64 buffer the step allocates during replay) and the workspace. Counting only the i32 sum
/// undercounted VRAM by ~8 bytes per entry, causing `cudaMalloc: out of memory` during replay. (external report, 2026-12-27)
pub fn round_bytes(profile: &crate::neuralhash::Profile, batch: usize) -> usize {
    let entries: usize = profile.tensors().iter().map(|t| t.len()).sum();
    let bind = BoundSum::chunks_of(profile) as usize * BIND_CHUNK * 4;
    super::model_bytes(profile) + bind + 12 * entries + super::workspace_bytes(profile, batch)
}

/// A self-tested device as an [`Evaluator`].
pub struct GpuEvaluator {
    device: DeviceInfo,
    kernel: Kernel,
    /// The device's other kernel path, if it has one: the second implementation that confirms a refusal.
    second: Option<Kernel>,
    max_batch: usize,
    reserve: usize,
    audit_every: u64,
    evaluated: AtomicU64,
    /// Summed runs seen; one in `audit_every * SUM_AUDIT_EVERY` offers one attempt's running-sum contribution for audit.
    summed: AtomicU64,
    out: AtomicBool,
    inner: Mutex<Inner>,
    auditor: Auditor,
    /// While out of service: when the self-test was last started again (`RETEST_EVERY`), whether one is running, and
    /// whether the last one passed (the node rules: a device returns once it passes its self-test again).
    retest_at: Mutex<Option<std::time::Instant>>,
    retesting: Arc<AtomicBool>,
    retest_passed: Arc<AtomicBool>,
}

/// A device out of service runs its start-up self-test again this often (on a background thread) and returns to
/// service when it passes.
pub const RETEST_EVERY: std::time::Duration = std::time::Duration::from_secs(30);
/// Summed runs per running-sum audit, in units of `audit_every`.
const SUM_AUDIT_EVERY: u64 = 8;

fn err(e: impl std::fmt::Display) -> EvalError {
    EvalError(e.to_string())
}

/// The identity of a binding: level, the sum's address and a fingerprint of its entries.
fn bind_key(bind: &Bind) -> BindKey {
    if bind.level == 0 {
        return BindKey::default();
    }
    let sum = bind.sum;
    let (leaves, e) = (sum.leaves(), sum.entries());
    let mut h = blake3::Hasher::new();
    h.update(&leaves.to_le_bytes());
    let mut buf = Vec::with_capacity(BIND_CHUNK * 4);
    let picks =
        (0..PRINT_CHUNKS.min(leaves)).map(|i| i * leaves / PRINT_CHUNKS.min(leaves)).chain(leaves.checked_sub(1));
    for c in picks {
        let c = c as usize;
        buf.clear();
        for x in &e[c * BIND_CHUNK..(c + 1) * BIND_CHUNK] {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        h.update(&(c as u64).to_le_bytes());
        h.update(&buf);
    }
    BindKey { level: bind.level, addr: sum as *const BoundSum as usize, print: *h.finalize().as_bytes() }
}

impl GpuEvaluator {
    /// Self-tests every kernel path of `device` and returns the evaluator replaying on `kernel` (or the device's
    /// default path), with batches of at most `max_batch` attempts, `reserve` bytes of device memory left
    /// free and one attempt in `audit_every` audited.
    pub fn new(
        device: &DeviceInfo,
        kernel: Option<Kernel>,
        max_batch: usize,
        reserve: usize,
        audit_every: u64,
        self_test: bool,
    ) -> Result<GpuEvaluator, String> {
        // Hard rule 2 relaxed (2026-12-27, user decision): the start-up self-test is opt-in (`self_test`); it no
        // longer runs on every start. The background reference audit and the second-path re-check of winning nonces
        // stay on, so a faulty kernel is still caught while in service. Run it on demand with `nb-node --gpu-selftest`
        // or `nb-miner-gpu --selftest`.
        if self_test {
            selftest_device(device)?;
        }
        let kernel = match kernel.or(device.default_kernel()) {
            Some(k) if device.kernels.contains(&k) => k,
            Some(k) => return Err(format!("{} cannot run the {} path", device.label(), k.name())),
            None => return Err(device.unsupported()),
        };
        Ok(GpuEvaluator {
            device: device.clone(),
            kernel,
            second: device.second_path(kernel),
            max_batch: max_batch.max(1),
            reserve,
            // 0 disables the background CPU reference audits. Was `.max(1)`, which turned `--audit-every 0` into an
            // audit on every attempt (50-80 s CPU reference stalls). The modulus sites below guard against 0.
            // (external report, 2026-12-27)
            audit_every,
            evaluated: AtomicU64::new(0),
            summed: AtomicU64::new(0),
            out: AtomicBool::new(false),
            retest_at: Mutex::new(None),
            retesting: Arc::new(AtomicBool::new(false)),
            retest_passed: Arc::new(AtomicBool::new(false)),
            inner: Mutex::new(Inner {
                model: None,
                batch: 0,
                ws: None,
                ws2: None,
                audit_state: None,
                audit_bind: None,
                rounds: std::collections::VecDeque::new(),
                resident_off: false,
            }),
            auditor: Auditor::start(format!("{} (replay)", device.label())),
        })
    }

    /// For logs, e.g. `GPU 0 (sm_89), tc`.
    pub fn name(&self) -> String {
        format!("{}, {}", self.device.label(), self.kernel.name())
    }

    pub fn audits(&self) -> &Arc<AuditStats> {
        &self.auditor.stats
    }

    /// False once an audit disagreed or the device failed: every call then returns an error.
    pub fn in_service(&self) -> bool {
        !self.out.load(Ordering::SeqCst) && !self.auditor.has_failed()
    }

    fn take_out(&self, why: &str) -> EvalError {
        if !self.out.swap(true, Ordering::SeqCst) {
            eprintln!(
                "{}: {why}; replay falls back to the reference engine until the device passes its self-test again",
                self.device.label()
            );
        }
        err(why)
    }

    /// While out of service: starts the self-test again on a background thread every `RETEST_EVERY`, and returns the
    /// device to service (with fresh buffers) once one passed. Called before every use.
    fn maybe_return(&self) {
        if self.in_service() {
            return;
        }
        if self.retest_passed.swap(false, Ordering::SeqCst) {
            if let Ok(mut inner) = self.inner.lock() {
                inner.ws = None;
                inner.ws2 = None;
                inner.model = None;
                inner.audit_state = None;
                inner.audit_bind = None;
                inner.rounds.clear();
            }
            self.auditor.failed.store(false, Ordering::SeqCst);
            self.out.store(false, Ordering::SeqCst);
            eprintln!("{}: the self-test passed again; the device is back in service", self.device.label());
            return;
        }
        let Ok(mut at) = self.retest_at.lock() else { return };
        if at.is_some_and(|t| t.elapsed() < RETEST_EVERY) || self.retesting.swap(true, Ordering::SeqCst) {
            return;
        }
        *at = Some(std::time::Instant::now());
        // Free the device buffers before the self-test, or its cudaMalloc fails OOM while this round's buffers are
        // still resident -- the retest would then never pass and the device would stay out of service for good.
        // (external report, 2026-12-27)
        if let Ok(mut inner) = self.inner.lock() {
            inner.ws = None;
            inner.ws2 = None;
            inner.model = None;
            inner.audit_state = None;
            inner.audit_bind = None;
            inner.rounds.clear();
        }
        let (device, running, passed) = (self.device.clone(), self.retesting.clone(), self.retest_passed.clone());
        std::thread::spawn(move || {
            match selftest_device(&device) {
                Ok(_) => passed.store(true, Ordering::SeqCst),
                Err(e) => eprintln!("{}: the self-test failed again: {e}", device.label()),
            }
            running.store(false, Ordering::SeqCst);
        });
    }

    /// Brings the next self-test of a device out of service forward to now (the `gpuretest` RPC, "switch to GPU
    /// now"): the next use re-tests immediately instead of waiting up to `RETEST_EVERY`. A no-op while in service.
    pub fn force_retest(&self) {
        if let Ok(mut at) = self.retest_at.lock() {
            *at = None;
        }
        self.maybe_return();
    }

    /// Offers the running-sum contribution of one attempt of a summed run for audit, when one is due and the auditor
    /// is idle: the device's sum of that attempt alone (its running-sum path, `NBG_SUM_ADD`) must equal the reference
    /// attempt's gradients, tensor by tensor, with its count and `hmax` (a fingerprint of each is compared). The
    /// workspace's running sum is reset; the caller has read it already.
    #[allow(clippy::too_many_arguments)]
    fn maybe_audit_sum(
        &self,
        inner: &mut Inner,
        ws_second: bool,
        state: &State,
        weights_id: &[u8; 32],
        item: &Item,
        bind: &Bind,
        key: BindKey,
    ) -> Result<(), String> {
        if self.audit_every == 0 {
            return Ok(()); // audits disabled (external report, 2026-12-27)
        }
        let every = self.audit_every.saturating_mul(SUM_AUDIT_EVERY).max(1);
        if !self.summed.fetch_add(1, Ordering::Relaxed).is_multiple_of(every) || !self.auditor.is_idle() {
            return Ok(());
        }
        let ws = (if ws_second { inner.ws2.as_mut() } else { inner.ws.as_mut() }).ok_or("no workspace")?;
        ws.sum_reset()?;
        match ws.run(weights_id, &item.dataset, Some(key), &[item.key], item.lane, super::NBG_SUM_ADD)? {
            Some(_) => {}
            None => return Ok(()), // the model changed: no sample this time
        }
        let device = ws.sum_read()?.fingerprint();
        if inner.audit_state.as_ref().is_none_or(|(id, _)| id != weights_id) {
            inner.audit_state = Some((*weights_id, Arc::new(state.clone())));
        }
        let st = inner.audit_state.as_ref().expect("audit state").1.clone();
        let bs = if bind.level == 0 {
            Arc::new(BoundSum::empty())
        } else {
            if inner.audit_bind.as_ref().is_none_or(|(k, _)| *k != key) {
                inner.audit_bind = Some((key, Arc::new(bind.sum.clone())));
            }
            inner.audit_bind.as_ref().expect("audit bind").1.clone()
        };
        let (ds, k, lane, level) = (item.dataset.clone(), item.key, item.lane, bind.level);
        self.auditor.offer_check(move || {
            let a = st.attempt_bound_fast(&ds, &k, lane, level, &bs);
            let mut s = GradSum::new(st.profile());
            s.add(&a);
            s.fingerprint() == device
        });
        Ok(())
    }

    /// The workspace (of the main kernel path, or of the second with `second`) on a model holding `state`, the lane
    /// file of `item` and the binding, and the binding's key.
    fn prepare<'a>(
        &self,
        inner: &'a mut Inner,
        state: &State,
        weights_id: &[u8; 32],
        item: &Item,
        bind: &Bind,
        second: bool,
    ) -> Result<(&'a mut Workspace, BindKey), String> {
        let kernel = if second { self.second.ok_or("the device has one kernel path")? } else { self.kernel };
        let profile = state.profile();
        let same = inner.model.as_ref().is_some_and(|m| m.read().is_ok_and(|g| g.profile().hash() == profile.hash()));
        if !same {
            inner.ws = None; // the old buffers are freed before the new ones are allocated
            inner.ws2 = None;
            inner.model = None;
            // Resident rounds of another profile (the model grew: a stack or a lane split) can never be used again, and
            // each holds a model, a bound sum and a workspace: freed first (testnet: after the stack a 24 GB card ran out
            // of memory with the old profile's rounds still resident).
            let before = inner.rounds.len();
            inner.rounds.retain(|r| r.model.read().is_ok_and(|g| g.profile().hash() == profile.hash()));
            if inner.rounds.len() != before {
                eprintln!(
                    "{}: {} resident round(s) of the previous model freed for the new one",
                    self.device.label(),
                    before - inner.rounds.len()
                );
            }
            let mut batch = batch_that_fits(profile, self.device.index, 1, self.max_batch, self.reserve);
            if batch == 0 && !inner.rounds.is_empty() {
                // The resident round sums leave no room for the general model: they give way (logged once), and
                // every list is replayed in full from then on.
                self.resident_off(inner, "the general model does not fit next to them");
                batch = batch_that_fits(profile, self.device.index, 1, self.max_batch, self.reserve);
            }
            if batch == 0 {
                return Err("the model does not fit in the device memory".into());
            }
            inner.model = Some(GpuModel::create(profile.clone(), self.device.index)?);
            inner.batch = batch;
        }
        let model = inner.model.clone().expect("model");
        let key = bind_key(bind);
        {
            let mut g = model.write().map_err(|_| "model lock poisoned")?;
            g.upload_state(state, weights_id)?;
            g.upload_dataset(&item.dataset)?;
            let raw: *const c_void = if bind.level == 0 { std::ptr::null() } else { bind.sum.raw_ptr() };
            // SAFETY: `raw` is the bound sum of this call (null at level 0); the device library reads it only during
            // the attempts of this call, all made while `bind.sum` is borrowed; a later call with another sum (or
            // another address) uploads its own.
            unsafe { g.upload_bind_raw(key, raw)? };
        }
        // The main path keeps its workspace at the sized batch. The second path (confirmations: mostly single attempts)
        // gets a small one beside it, so switching paths does not free and rebuild the main buffers each time; only
        // when the small one does not fit is the main workspace freed for it.
        let batch = if second { (inner.batch / 4).max(1) } else { inner.batch };
        let stale = |w: &Option<Workspace>| w.as_ref().is_none_or(|w| !Arc::ptr_eq(w.model(), &model));
        if second {
            if stale(&inner.ws2) {
                inner.ws2 = None;
                inner.ws2 = match Workspace::new(&model, kernel, batch) {
                    Ok(w) => Some(w),
                    Err(_) => {
                        inner.ws = None;
                        Some(Workspace::new(&model, kernel, batch)?)
                    }
                };
            }
            Ok((inner.ws2.as_mut().expect("workspace"), key))
        } else {
            if stale(&inner.ws) {
                inner.ws = None;
                inner.ws = match Workspace::new(&model, kernel, batch) {
                    Ok(w) => Some(w),
                    Err(_) => {
                        inner.ws2 = None;
                        Some(Workspace::new(&model, kernel, batch)?)
                    }
                };
            }
            Ok((inner.ws.as_mut().expect("workspace"), key))
        }
    }

    /// Offers one device result for audit, when one is due and the auditor is idle.
    fn maybe_audit(
        &self,
        inner: &mut Inner,
        state: &State,
        weights_id: &[u8; 32],
        item: &Item,
        bind: &Bind,
        (key, a): (BindKey, GpuAttempt),
    ) {
        if self.audit_every == 0
            || !self.evaluated.fetch_add(1, Ordering::Relaxed).is_multiple_of(self.audit_every)
            || !self.auditor.is_idle()
        {
            return;
        }
        if inner.audit_state.as_ref().is_none_or(|(id, _)| id != weights_id) {
            inner.audit_state = Some((*weights_id, Arc::new(state.clone())));
        }
        let st = inner.audit_state.as_ref().expect("audit state").1.clone();
        let bs = if bind.level == 0 {
            Arc::new(BoundSum::empty())
        } else {
            if inner.audit_bind.as_ref().is_none_or(|(k, _)| *k != key) {
                inner.audit_bind = Some((key, Arc::new(bind.sum.clone())));
            }
            inner.audit_bind.as_ref().expect("audit bind").1.clone()
        };
        let (ds, k, lane, level) = (item.dataset.clone(), item.key, item.lane, bind.level);
        self.auditor.offer_check(move || {
            let r = st.attempt_bound_fast(&ds, &k, lane, level, &bs);
            r.record() == a.record && r.digest() == a.digest && r.ticket() == a.ticket && r.hmax() == a.hmax
        });
    }

    /// Evaluates `items` in batches (runs of one lane file); with `sign`, their gradients summed on the device and
    /// returned (one part per run, merged).
    fn run(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: &Bind,
        sign: Option<i8>,
        second: bool,
    ) -> Result<(Vec<Outcome>, Option<GradSum>), EvalError> {
        self.maybe_return();
        if !self.in_service() {
            return Err(err(format!("{} is out of service", self.device.label())));
        }
        let mut inner = self.inner.lock().map_err(|_| err("evaluator lock poisoned"))?;
        let mut outcomes = Vec::with_capacity(items.len());
        let mut acc: Option<GradSum> = sign.map(|_| GradSum::new(state.profile()));
        let mut start = 0;
        while start < items.len() {
            let first = &items[start];
            let end = start
                + items[start..]
                    .iter()
                    .take_while(|it| it.lane == first.lane && Arc::ptr_eq(&it.dataset, &first.dataset))
                    .count();
            let run = &items[start..end];
            let (ws, key) =
                self.prepare(&mut inner, state, weights_id, first, bind, second).map_err(|e| self.take_out(&e))?;
            if sign.is_some() {
                ws.sum_reset().map_err(|e| self.take_out(&e))?;
            }
            let batch = ws.batch();
            let mut results = Vec::with_capacity(run.len());
            for chunk in run.chunks(batch) {
                let keys: Vec<[u8; 32]> = chunk.iter().map(|it| it.key).collect();
                let flags = if sign.is_some() { super::NBG_SUM_ADD } else { 0 };
                match ws.run(weights_id, &first.dataset, Some(key), &keys, first.lane, flags) {
                    Ok(Some(r)) => results.extend(r),
                    Ok(None) => return Err(self.take_out("the device model changed during a batch")),
                    Err(e) => return Err(self.take_out(&e)),
                }
            }
            if let Some(acc) = acc.as_mut() {
                let part = ws.sum_read().map_err(|e| self.take_out(&e))?;
                acc.merge(&part);
            }
            for (it, a) in run.iter().zip(&results) {
                outcomes.push(Outcome { ticket: a.ticket, hmax: a.hmax });
                self.maybe_audit(&mut inner, state, weights_id, it, bind, (key, *a));
            }
            if sign.is_some() {
                self.maybe_audit_sum(&mut inner, second, state, weights_id, first, bind, key)
                    .map_err(|e| self.take_out(&e))?;
            }
            start = end;
        }
        drop(inner);
        if !self.in_service() {
            return Err(err(format!("{} went out of service", self.device.label())));
        }
        Ok((outcomes, acc))
    }

    /// `add_to_sum` on the main path, or on the second with `second`.
    #[allow(clippy::too_many_arguments)]
    fn sum_on(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: &Bind,
        sum: &mut GradSum,
        second: bool,
    ) -> Result<Vec<Outcome>, EvalError> {
        let (outcomes, part) = self.run(state, weights_id, items, bind, Some(sign), second)?;
        if let Some(part) = part {
            if sign >= 0 {
                sum.merge(&part);
            } else {
                sum.merge_neg(&part);
            }
        }
        Ok(outcomes)
    }
}

impl GpuEvaluator {
    /// A new resident round on `state`: its own model and workspace, when they fit next to what the device holds (the
    /// general model is freed first if that makes room). `Err` when they do not fit: the caller turns resident sums
    /// off for this device (every list is then replayed in full).
    fn new_round(
        &self,
        inner: &mut Inner,
        round: &[u8; 32],
        state: &State,
        weights_id: &[u8; 32],
    ) -> Result<RoundSlot, String> {
        let profile = state.profile();
        let batch = if inner.batch > 0 {
            inner.batch
        } else {
            super::batch_that_fits(profile, self.device.index, 1, self.max_batch, self.reserve).max(1)
        };
        let need = round_bytes(profile, batch) + self.reserve;
        if super::device_free(self.device.index) < need {
            // The general model (blocks' own attempts on other states, confirmations) gives way to the round sums.
            inner.ws = None;
            inner.ws2 = None;
            inner.model = None;
            if super::device_free(self.device.index) < need {
                return Err(format!(
                    "a resident round sum needs {} MB of device memory, {} MB are free",
                    need >> 20,
                    super::device_free(self.device.index) >> 20
                ));
            }
        }
        let model = GpuModel::create(profile.clone(), self.device.index)?;
        let ws = Workspace::new(&model, self.kernel, batch)?;
        Ok(RoundSlot { book: RoundBook::new(*round, *weights_id), model, ws })
    }

    /// Evaluates `items` on a round's model, their gradients added (`sign` 1) into or subtracted (-1) from its
    /// resident sum, in runs of one lane file and batches of the workspace. Outcomes in order.
    #[allow(clippy::too_many_arguments)]
    fn round_apply(
        &self,
        model: &SharedModel,
        ws: &mut Workspace,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: &Bind,
        sign: i8,
    ) -> Result<Vec<Outcome>, String> {
        let key = bind_key(bind);
        let flags = if sign >= 0 { super::NBG_SUM_ADD } else { super::NBG_SUM_SUB };
        let mut outcomes = Vec::with_capacity(items.len());
        let mut start = 0;
        while start < items.len() {
            let first = &items[start];
            let end = start
                + items[start..]
                    .iter()
                    .take_while(|it| it.lane == first.lane && Arc::ptr_eq(&it.dataset, &first.dataset))
                    .count();
            {
                let mut g = model.write().map_err(|_| "model lock poisoned")?;
                // Unchanged state and bound sum are not uploaded again (an upload would refuse the running sum).
                g.upload_state(state, weights_id)?;
                g.upload_dataset(&first.dataset)?;
                let raw: *const c_void = if bind.level == 0 { std::ptr::null() } else { bind.sum.raw_ptr() };
                // SAFETY: `raw` is the bound sum of this call (null at level 0), alive while `bind.sum` is borrowed;
                // the device library reads it only during the attempts of this call.
                unsafe { g.upload_bind_raw(key, raw)? };
            }
            for chunk in items[start..end].chunks(ws.batch()) {
                let keys: Vec<[u8; 32]> = chunk.iter().map(|it| it.key).collect();
                match ws.run(weights_id, &first.dataset, Some(key), &keys, first.lane, flags)? {
                    Some(r) => outcomes.extend(r.iter().map(|a| Outcome { ticket: a.ticket, hmax: a.hmax })),
                    None => return Err("the round's model changed during a batch".into()),
                }
            }
            start = end;
        }
        Ok(outcomes)
    }

    /// Turns resident sums off for this device, with one log line.
    fn resident_off(&self, inner: &mut Inner, why: &str) {
        if !inner.resident_off {
            eprintln!(
                "{}: resident round sums are off on the device ({why}); a node keeps them on the host instead",
                self.device.label()
            );
        }
        inner.resident_off = true;
        inner.rounds.clear();
    }
}

impl Evaluator for GpuEvaluator {
    fn has_resident_sums(&self) -> bool {
        self.inner.lock().is_ok_and(|i| !i.resident_off)
    }

    fn resident_add(
        &self,
        round: &[u8; 32],
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.maybe_return();
        if !GpuEvaluator::in_service(self) {
            return Err(err(format!("{} is out of service", self.device.label())));
        }
        let mut inner = self.inner.lock().map_err(|_| err("evaluator lock poisoned"))?;
        if inner.resident_off {
            return Err(err("resident sums are off"));
        }
        let at = match inner.rounds.iter().position(|s| s.book.round == *round && s.book.weights_id == *weights_id) {
            Some(at) => at,
            None => {
                inner.rounds.retain(|s| s.book.round != *round);
                // Rounds of another profile first (see `workspace_for`): never usable again, and the new round needs
                // their memory.
                let profile_hash = state.profile().hash();
                inner.rounds.retain(|r| r.model.read().is_ok_and(|g| g.profile().hash() == profile_hash));
                while inner.rounds.len() >= RESIDENT_ROUNDS {
                    inner.rounds.pop_front();
                }
                let slot = match self.new_round(&mut inner, round, state, weights_id) {
                    Ok(s) => s,
                    Err(e) => {
                        self.resident_off(&mut inner, &e);
                        return Err(err(e));
                    }
                };
                inner.rounds.push_back(slot);
                inner.rounds.len() - 1
            }
        };
        let slot = &mut inner.rounds[at];
        let fresh: Vec<Item> = items.iter().filter(|it| !slot.book.held.contains_key(&it.key)).cloned().collect();
        match self.round_apply(&slot.model, &mut slot.ws, state, weights_id, &fresh, &bind, 1) {
            Ok(out) => {
                slot.book.added(&fresh, &out);
                let book = &slot.book;
                Ok(items.iter().map(|it| book.held.get(&it.key).map(|(_, o)| *o).expect("held")).collect())
            }
            Err(e) => {
                let r = *round;
                inner.rounds.retain(|s| s.book.round != r);
                drop(inner);
                Err(self.take_out(&e))
            }
        }
    }

    fn resident_list(
        &self,
        round: &[u8; 32],
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<(GradSum, Vec<Outcome>), EvalError> {
        if !GpuEvaluator::in_service(self) {
            return Err(err(format!("{} is out of service", self.device.label())));
        }
        let mut inner = self.inner.lock().map_err(|_| err("evaluator lock poisoned"))?;
        let at = inner
            .rounds
            .iter()
            .position(|s| s.book.round == *round && s.book.weights_id == *weights_id)
            .ok_or_else(|| err("no resident sum of this round"))?;
        let RoundSlot { book, model, ws } = &mut inner.rounds[at];
        // At least held - listed attempts must be subtracted. Rebuilding
        // the exact list costs listed attempts. Leave a margin for reset.
        if !items.is_empty()
            && book.held.len() > items.len().saturating_mul(2).saturating_add(32)
            && std::env::var("NB_SHORT_LIST_REPLAY").as_deref() == Ok("1")
        {
            let held = book.held.len();
            if let Err(e) = ws.sum_reset() {
                inner.rounds.remove(at);
                return Err(err(e));
            }
            book.held.clear();
            eprintln!("nb-node: rebuilding resident sum held={held} listed={}", items.len());
        }
        let ws = std::cell::RefCell::new(ws);
        let r = reconcile(
            book,
            state.profile(),
            items,
            |its, sign| self.round_apply(model, &mut ws.borrow_mut(), state, weights_id, its, &bind, sign).map_err(err),
            || ws.borrow_mut().sum_read().map_err(err),
        );
        if r.is_err() {
            let r0 = *round;
            inner.rounds.retain(|s| s.book.round != r0);
        }
        r
    }

    fn tickets(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Ok(self.run(state, weights_id, items, &bind, None, false)?.0)
    }

    fn add_to_sum(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.sum_on(state, weights_id, items, sign, &bind, sum, false)
    }

    fn has_second_path(&self) -> bool {
        self.second.is_some()
    }

    fn tickets_second(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        if self.second.is_none() {
            return Err(err("the device has one kernel path"));
        }
        Ok(self.run(state, weights_id, items, &bind, None, true)?.0)
    }

    fn add_to_sum_second(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        if self.second.is_none() {
            return Err(err("the device has one kernel path"));
        }
        self.sum_on(state, weights_id, items, sign, &bind, sum, true)
    }

    fn in_service(&self) -> bool {
        self.maybe_return();
        GpuEvaluator::in_service(self)
    }

    fn report_mismatch(&self, why: &str) {
        let _ = self.take_out(&format!("the reference disagreed with a device result ({why})"));
    }

    fn request_retest(&self) {
        self.force_retest();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neuralhash::eval::Reference;
    use crate::neuralhash::{Dataset, Profile};

    // The device backend against the reference on profile R: outcomes, and the model step from the summed gradients
    // (adding six attempts, then subtracting two), at binding levels 0 and 2. Minutes in the emulation (the self-test).
    #[test]
    #[ignore = "slow in the emulation: run with --include-ignored"]
    fn device_replay_equals_the_reference() {
        let text =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../params/regtest/profile_R.txt"))
                .expect("profile R");
        let profile = Profile::parse(&text).expect("profile R parses");
        let ds = Arc::new(Dataset::test(&profile, 16));
        let mut st = State::genesis(profile.clone(), &[9u8; 32]);
        st.calibrate(&ds);
        let wid = st.weights_id();
        let items: Vec<Item> =
            (0..6u8).map(|i| Item { key: *blake3::hash(&[i]).as_bytes(), lane: 0, dataset: ds.clone() }).collect();
        let device = super::super::devices().into_iter().next().expect("a device");
        let gpu = GpuEvaluator::new(&device, None, 4, 0, 1, true).expect("self-tested device");
        if std::env::var("NB_SHORT_LIST_REPLAY").as_deref() == Ok("1") {
            let empty = BoundSum::empty();
            let bind = Bind { level: 0, sum: &empty };
            let round = [35u8; 32];
            let held: Vec<_> =
                (0..64u8).map(|i| Item { key: *blake3::hash(&[i]).as_bytes(), lane: 0, dataset: ds.clone() }).collect();
            gpu.resident_add(&round, &st, &wid, &held, bind).unwrap();
            for list in [&held[60..], &held[58..63], &held[..42], &held[1..4]] {
                let (got, outcomes) = gpu.resident_list(&round, &st, &wid, list, bind).unwrap();
                let mut want = GradSum::new(&profile);
                let expected = Reference.add_to_sum(&st, &wid, list, 1, bind, &mut want).unwrap();
                assert_eq!(outcomes, expected);
                assert_eq!(got.count(), want.count());
                assert_eq!(got.hmax(), want.hmax());
                assert_eq!(got.fingerprint(), want.fingerprint());
            }
        }
        // a bound sum from the reference's sum of the six attempts
        let mut s0 = GradSum::new(&profile);
        Reference.add_to_sum(&st, &wid, &items, 1, Bind { level: 0, sum: &BoundSum::empty() }, &mut s0).unwrap();
        let bound = BoundSum::of_sum(&profile, &s0);
        for (level, bs) in [(0u8, BoundSum::empty()), (2u8, bound)] {
            let bind = Bind { level, sum: &bs };
            let (mut a, mut b) = (GradSum::new(&profile), GradSum::new(&profile));
            let oa = Reference.add_to_sum(&st, &wid, &items, 1, bind, &mut a).unwrap();
            let ob = gpu.add_to_sum(&st, &wid, &items, 1, bind, &mut b).unwrap();
            assert_eq!(oa, ob, "level {level}: tickets and hmax");
            Reference.add_to_sum(&st, &wid, &items[1..3], -1, bind, &mut a).unwrap();
            gpu.add_to_sum(&st, &wid, &items[1..3], -1, bind, &mut b).unwrap();
            assert_eq!(a.count(), b.count());
            assert_eq!(a.hmax(), b.hmax());
            let (mut ma, mut mb) = (st.clone(), st.clone());
            ma.step(&a, 1, 1);
            mb.step(&b, 1, 1);
            assert_eq!(ma.weights_id(), mb.weights_id(), "level {level}: the step from the summed gradients");
            assert_eq!(gpu.tickets(&st, &wid, &items, bind).unwrap(), oa, "level {level}: tickets alone");
        }
        assert!(gpu.in_service());
        assert_eq!(gpu.audits().failed.load(Ordering::Relaxed), 0);
    }
}
