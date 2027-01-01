// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! The NeuralBlock node library: network parameters, the persistent chain, the
//! peer-to-peer layer, JSON-RPC and the work service
//! and the daemon entry points.
//!
//! The consensus rules live in `nb-chain`, `nb-block`, `nb-difficulty` and
//! `nb-pow`. This crate holds no consensus rule of its own: it feeds blocks
//! to those crates and decides only local policy (peers, budgets, bans,
//! storage, ports).

pub mod addrbook;
pub mod bindstore;
pub mod budget;
pub mod daemon;
pub mod evidence;
mod forklog;
pub mod fraud;
pub mod ledger;
pub mod mem;
pub mod miners;
pub mod node;
pub mod p2p;
pub mod params;
pub mod receipt;
mod recovery;
pub mod remote;
pub mod replay;
pub mod resend;
pub mod roundsfile;
pub mod rpc;
pub mod rpc_chain;
pub mod rpc_model;
pub mod shares;
pub mod startup;
pub mod style;
pub mod sync;
mod verifying;

pub use node::{BlockOutcome, Node, NodeConfig, NodeError};
pub use params::{Network, NetworkParams, regtest};
