//! GPU miner of the NeuralBlock work service (`nb-miner-gpu`, with the `cuda` feature; `cuda-emu` runs the same code
//! on the host emulation of the device path, for tests).
//!
//! The session (connection, frames, the model channel, jobs, share and block reports) is the CPU miner's
//! (`nb_cpuminer::start_with`); this crate supplies the workers. Per device:
//! - the start-up self-test of every kernel path the device has ([`prepare`]); a device that fails is refused and the
//!   others mine;
//! - one resident model (the state's weights and the lane file), uploaded again when a job names another weights id or
//!   lane file, behind a lock (an upload waits for the attempts in flight; an attempt checks, under the lock, that the
//!   model still holds its job's state, so no attempt runs on another job's weights);
//! - one or more workers, each with its own workspace and stream, taking `batch` nonces at a time from the job's shared
//!   counter and evaluating them in one launch sequence;
//! - every nonce that meets the block target is re-evaluated on the device's other kernel path (tensor cores and dp4a)
//!   before it is submitted; on a device with one path (sm_61) the self-tested CPU engine decides (seconds at full
//!   size; the C reference, minutes, when no engine path passed its self-test). A disagreement takes the device out of
//!   service;
//! - one attempt in `audit_every` is offered to a background thread that recomputes it with the C reference (one at a
//!   time; a sample offered while it is busy is skipped); a mismatch takes the device out of service.
//!
//! A device out of service stops mining until the miner is restarted (and passes its self-test again). Shares are
//! reported as found; the node replays every share it lists.

#[cfg(any(feature = "cuda", feature = "cuda-emu"))]
mod gpu;
#[cfg(any(feature = "cuda", feature = "cuda-emu"))]
pub use gpu::*;
