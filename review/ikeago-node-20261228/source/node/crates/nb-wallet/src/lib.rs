// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Library of the `nb-wallet` command: ML-DSA-65 (post-quantum) keys in a `.neuwallet` file (`nb-keystore`), `neu1q...`
//! addresses, a read of the node's unspent outputs for the wallet keys, largest-first coin
//! selection and transaction signing.
//!
//! The wallet keeps no state besides its key file. It reads blocks and submits
//! transactions through the node's JSON-RPC and
//! never decides validity: the node checks every submission. The
//! wallet trusts the node it asks and does not verify proofs of work.
//! The wallet recognises, signs and spends outputs with the ML-DSA-65 lock (type 3, the only lock type) of one of
//! its keys; the treasury output of the coinbase has the same form.

pub mod address;
pub mod display;
pub mod multisig;
pub mod payment;
pub mod rpc;
pub mod utxos;
pub mod wallet;

pub use address::{ADDRESS_PREFIX, decode_address, encode_address};
pub use payment::pay;
pub use rpc::RpcClient;
pub use utxos::{scan, scan_lock};
pub use wallet::{
    AmountError, FEE, OwnedUtxo, Scan, SelectError, Selection, Wallet, WalletError, WalletKey, build_payment,
    build_transaction, format_amount, parse_amount, replay, select,
};
