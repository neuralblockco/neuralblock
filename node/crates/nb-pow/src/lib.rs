// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! NeuralHash, NeuralBlock's proof of work. The C reference in
//! `pow/ref` is compiled by `build.rs` and wrapped by the [`neuralhash`] module, which also holds the lane datasets and
//! the vector replay. With the `cuda` (or `cuda-emu`) feature, the [`cuda`] module wraps the device path of
//! `pow/cuda`.

pub mod cpu;
pub mod neuralhash;

#[cfg(any(feature = "cuda", feature = "cuda-emu"))]
pub mod cuda;
