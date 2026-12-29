//! gpu-only replay (the node rules, 2026-12-27): when a device evaluator is out of service, a block check waits for
//! the GPU — `verify_block` returns `Unavailable` and asks the device to re-test — rather than grinding the whole
//! list on the CPU reference engine. Replays (no check) are unaffected. These tests drive a mock device that can be
//! flipped out of service, as the mainnet RTX 5090 did on an h2d state-upload error, so no GPU is needed.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use nb_pow::neuralhash::eval::{Bind, EvalError, Evaluator, Item, Outcome, Reference};
use nb_pow::neuralhash::{GradSum, State};

use crate::block::ShareRecord;
use crate::demo;
use crate::model::ProofError;
use crate::state::ChainState;

const T0: u64 = 1_900_000_000;

/// A device that can be taken out of service and brought back, as the RTX 5090 did (an h2d upload error took it out;
/// a re-test returned it). In service it is exactly the reference; out of service every call errors, and we count the
/// calls that reach it while out (to prove gpu-only never runs the list on it or the CPU) and the retests asked of it.
struct FlakyDevice {
    up: AtomicBool,
    retests: AtomicUsize,
    calls_while_down: AtomicUsize,
}

impl FlakyDevice {
    fn new(up: bool) -> Arc<FlakyDevice> {
        Arc::new(FlakyDevice {
            up: AtomicBool::new(up),
            retests: AtomicUsize::new(0),
            calls_while_down: AtomicUsize::new(0),
        })
    }
    fn set_up(&self, up: bool) {
        self.up.store(up, Ordering::SeqCst);
    }
    fn guard(&self) -> Result<(), EvalError> {
        if self.up.load(Ordering::SeqCst) {
            Ok(())
        } else {
            self.calls_while_down.fetch_add(1, Ordering::SeqCst);
            Err(EvalError("device out of service (h2d)".into()))
        }
    }
}

impl Evaluator for FlakyDevice {
    fn tickets(&self, s: &State, w: &[u8; 32], i: &[Item], b: Bind) -> Result<Vec<Outcome>, EvalError> {
        self.guard()?;
        Reference.tickets(s, w, i, b)
    }
    fn add_to_sum(
        &self,
        s: &State,
        w: &[u8; 32],
        i: &[Item],
        g: i8,
        b: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        self.guard()?;
        Reference.add_to_sum(s, w, i, g, b, sum)
    }
    fn is_reference(&self) -> bool {
        false
    }
    fn in_service(&self) -> bool {
        self.up.load(Ordering::SeqCst)
    }
    fn request_retest(&self) {
        // The node asks the device to come back now ("switch to GPU"); a passing retest returns it to service.
        self.retests.fetch_add(1, Ordering::SeqCst);
        self.up.store(true, Ordering::SeqCst);
    }
}

fn chain_with(dev: Option<Arc<dyn Evaluator>>, gpu_only: bool) -> ChainState {
    let mut params = demo::regtest_params_no_growth(T0);
    params.evaluator = dev;
    params.gpu_only = gpu_only;
    let mut s = demo::regtest_state(params);
    s.verify_pow = true;
    s
}

/// Builds a chain with the given device/gpu-only, connects two blocks (device in service), and returns it plus a
/// freshly mined child `b` to verify, with the states `verify_block` takes.
fn chain_and_next(
    dev: Arc<FlakyDevice>,
    gpu_only: bool,
) -> (ChainState, crate::block::Block, Arc<crate::model::BlockState>, Arc<crate::model::BlockState>) {
    let ev: Arc<dyn Evaluator> = dev.clone();
    let mut chain = chain_with(Some(ev), gpu_only);
    let mut cands: Vec<ShareRecord> = Vec::new();
    for _ in 0..2 {
        let all = chain.valid_shares(cands.clone());
        let (b, extra) = demo::mine(&chain, 0, vec![], all, 600, 4);
        chain.connect_block(&b).expect("connect while the device is in service");
        cands = extra;
    }
    let all = chain.valid_shares(cands.clone());
    let (b, _) = demo::mine(&chain, 0, vec![], all, 600, 0);
    let st_p = chain.tip_state();
    let st_pp = chain.state_at(chain.height() - 1).expect("grandparent state");
    (chain, b, st_p, st_pp)
}

// Critical + simulation of the mainnet stall: a device out of service makes a block check (`check`) return
// `Unavailable` under gpu-only — the node defers and retries, not a CPU grind — and the check asks the device to
// re-test ("switch to GPU"). Once the retest returns it, the same check passes. The device's own call counter proves
// the list was never run while it was down.
#[test]
fn gpu_only_defers_a_check_when_out_then_a_retest_switches_back() {
    let dev = FlakyDevice::new(true);
    let (chain, b, st_p, st_pp) = chain_and_next(dev.clone(), true);
    let h = chain.height();
    let parent = chain.tip().header;

    // In service: the check runs and passes on the device.
    dev.set_up(true);
    chain.params.verify_block(true, false, &b, &parent, h + 1, &st_p, &st_pp).expect("in service, the check passes");

    // Out of service (the h2d blip): gpu-only defers with Unavailable and asks for a retest; the list is not run.
    dev.set_up(false);
    let before = dev.calls_while_down.load(Ordering::SeqCst);
    let r = chain.params.verify_block(true, false, &b, &parent, h + 1, &st_p, &st_pp);
    assert!(matches!(r, Err(ProofError::Unavailable(_))), "gpu-only: an out-of-service device defers the check");
    assert!(dev.retests.load(Ordering::SeqCst) >= 1, "the check asked the device to re-test");
    assert_eq!(
        dev.calls_while_down.load(Ordering::SeqCst),
        before,
        "the list was never run on the out-of-service device (no CPU grind)"
    );

    // The retest returned the device to service (set by request_retest): the same check now passes.
    let r2 = chain.params.verify_block(true, false, &b, &parent, h + 1, &st_p, &st_pp);
    assert!(r2.is_ok(), "after the retest the check passes on the device again");
}

// Critical: gpu-only must never block a replay (reorg, start, checkpoint). A replay is `check == false`, and it must
// proceed on the out-of-service device's fallback so the node can still sync, not return Unavailable.
#[test]
fn gpu_only_does_not_block_a_replay() {
    let dev = FlakyDevice::new(true);
    let (chain, b, st_p, st_pp) = chain_and_next(dev.clone(), true);
    let h = chain.height();
    let parent = chain.tip().header;
    dev.set_up(false);
    let r = chain.params.verify_block(false, false, &b, &parent, h + 1, &st_p, &st_pp);
    assert!(!matches!(r, Err(ProofError::Unavailable(_))), "a replay (check=false) is never deferred by gpu-only");
    assert!(r.is_ok(), "the replay completes");
}

// Regression / gaming: without gpu-only an out-of-service device still falls back to the CPU reference and the block
// is checked (never deferred) — the default behaviour is unchanged, so turning gpu-only off keeps the chain live even
// if an attacker could keep flipping the device.
#[test]
fn without_gpu_only_an_out_device_falls_back_to_cpu() {
    let dev = FlakyDevice::new(true);
    let (chain, b, st_p, st_pp) = chain_and_next(dev.clone(), false);
    let h = chain.height();
    let parent = chain.tip().header;
    dev.set_up(false);
    let r = chain.params.verify_block(true, false, &b, &parent, h + 1, &st_p, &st_pp);
    assert!(!matches!(r, Err(ProofError::Unavailable(_))), "no gpu-only: not deferred");
    assert!(r.is_ok(), "the CPU reference checks the block");
}
