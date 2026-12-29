// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Chain state of the node: blocks, transactions, locks, the UTXO set, the model owned by the chain, its growth and
//! reorganisations.
//!
//! Module roles:
//!
//! - `block`: block encoding, share records, `merkle_root` and `share_root`.
//! - `tx`: transaction encoding, `txid`, `sighash`, lock verification.
//! - `work`: 256-bit cumulative work for chain selection.
//! - `params`: network parameters and the emission schedule.
//! - `model`: proof of work, share list, model step, lane targets and growth events of a block.
//! - `state`: UTXO set, connect, disconnect, reorganisation, header rules, block states and checkpoints.
//! - `ledger`: what a ledger node fetches (bound-sum chunks, coded updates) and the coded-update stream.
//! - `demo`: regtest parameters and block construction helpers for tests and tools.
//!
//! The crate performs no I/O and holds no clock: `check_header` receives the current time as an argument.
//! Everything it decides is consensus-critical and must give the same answer on every node. Amounts are u64 base
//! units of 10^-8 NEU; sums are taken in u128 and cannot overflow. The network layer and the choice between
//! competing branches belong to `nb-node`; persistence belongs to `nb-store`.

pub mod block;
pub mod demo;
pub mod history;
pub mod ledger;
pub mod model;
pub mod params;
pub mod state;
pub mod work;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_edge;
#[cfg(test)]
mod tests_gpu_only;
#[cfg(test)]
mod tests_h2;
#[cfg(test)]
mod tests_ledger;
#[cfg(test)]
mod tests_min_shares;
#[cfg(test)]
mod tests_regress_a;
#[cfg(test)]
mod tests_regress_b;
#[cfg(test)]
mod tests_share_ratio;
#[cfg(test)]
mod tests_tx;

// Transactions, locks and addresses live in `nb-tx` (pure Rust, also built for WebAssembly); these paths stay as before.
pub use nb_tx::{address, tx};

pub use block::{Block, ShareRecord};
pub use model::{BlockState, EventKind, LaneAnchor, MinShares, Pending, ProofError, slow_chain};
pub use params::{ChainParams, DataTree, subsidy, treasury};
pub use state::{ChainError, ChainState, HeaderError, OutPoint, Utxo};
pub use tx::{COIN, Lock, Transaction, TxIn, TxOut};
pub use work::Work;
