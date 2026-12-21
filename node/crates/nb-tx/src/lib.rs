//! Transactions, locks and witnesses (`tx`) and bech32m addresses (`address`) of NeuralBlock.
//!
//! This is the consensus code a wallet needs, and only that: it depends on no chain state, proof of work or C code, so
//! the same source builds for the node (re-exported by `nb-chain` as `nb_chain::tx` and `nb_chain::address`) and for
//! WebAssembly (`nb-wasm`, used by the web and desktop wallets). One source of truth, as for every consensus function.

pub mod address;
pub mod tx;

pub use tx::{COIN, Lock, Transaction, TxIn, TxOut};
