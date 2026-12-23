// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! The work service of the NeuralBlock node: frames,
//! the mempool, block templates and jobs, and submission rebuilding. This
//! crate is the protocol and the logic; the sockets are in `nb-node`.

pub mod frames;
pub mod mempool;
pub mod template;
pub mod verify;

#[cfg(test)]
mod tests;

pub use frames::{
    ANY_LANE, BindAssembler, CHUNK_VALUES, Hello, Job, MSG_BIND_BEGIN, MSG_BIND_CHUNK, MSG_BIND_END, MSG_DELTA_BEGIN,
    MSG_DELTA_CHUNK, MSG_DELTA_END, MSG_JOB, MSG_MODEL_BEGIN, MSG_MODEL_CHUNK, MSG_MODEL_END, MSG_MODEL_ZCHUNK,
    MSG_RESULT, MSG_SET_SHARE_TARGET, MSG_SHARE, MSG_STOP, MSG_SUBMIT, ModelAssembler, ModelChannel, PROTOCOL_VERSION,
    ResultMsg, ShareMsg, Submit, Taken, bind_frames, frame, model_frames, parse_frame, share_frame,
};
pub use mempool::{Mempool, MempoolError};
pub use template::{Work, job_wait};
