// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Addresses: the chain's typed bech32m addresses (`nb_chain::address`).

pub use nb_chain::address::*;

use std::sync::OnceLock;

static PREFIX: OnceLock<&'static str> = OnceLock::new();

/// The address prefix of this process's network: `neu` (mainnet, the default), `tneu` (testnet) or `rneu` (regtest).
/// The command line sets it once, from `--testnet` / `--regtest`, before any key is loaded.
pub fn prefix() -> &'static str {
    PREFIX.get().copied().unwrap_or(ADDRESS_PREFIX)
}

/// Sets the network's address prefix for this process; `false` if it was already set.
pub fn set_prefix(prefix: &'static str) -> bool {
    PREFIX.set(prefix).is_ok()
}
