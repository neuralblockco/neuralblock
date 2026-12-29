//! Keys from a recovery phrase (the protocol rules): the master secret from the phrase's entropy and an optional
//! passphrase, then each key's 32-byte ML-DSA-65 seed from the master by network, account, chain and index, with
//! domain-separated BLAKE3 (`derive_key`).

use argon2::{Algorithm, Argon2, Params, Version};
use nb_tx::address::encode_address;
use nb_tx::tx::MlDsa65Key;
use zeroize::Zeroizing;

use crate::KeystoreError;

/// BLAKE3 `derive_key` context of the master secret.
pub const CONTEXT_MASTER: &str = "NeuralBlock 2026 nb-wallet master v1";
/// BLAKE3 `derive_key` context of the passphrase's Argon2id salt.
pub const CONTEXT_PASSPHRASE_SALT: &str = "NeuralBlock 2026 nb-wallet passphrase salt v1";
/// BLAKE3 `derive_key` context of a key's ML-DSA-65 seed.
pub const CONTEXT_SEED: &str = "NeuralBlock 2026 nb-wallet mldsa65 seed v1";
/// Argon2id cost of the passphrase stretch (fixed: it decides the keys, so it is not a setting).
pub const PASSPHRASE_MEMORY_KIB: u32 = 65_536;
pub const PASSPHRASE_PASSES: u32 = 3;
pub const PASSPHRASE_LANES: u32 = 1;

/// Chain 0: addresses given out to receive.
pub const CHAIN_RECEIVE: u32 = 0;
/// Chain 1: change outputs of the wallet's own payments.
pub const CHAIN_CHANGE: u32 = 1;
/// The only account version 1 uses (other values are reserved).
pub const ACCOUNT: u32 = 0;
/// Indexes run from 0 to `MAX_INDEX - 1` on each chain.
pub const MAX_INDEX: u32 = 10_000;

/// A NeuralBlock network: its name in files, its address prefix and its code in the derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Network {
    Mainnet,
    Testnet,
    Regtest,
}

impl Network {
    pub const ALL: [Network; 3] = [Network::Mainnet, Network::Testnet, Network::Regtest];

    pub fn name(self) -> &'static str {
        match self {
            Network::Mainnet => "mainnet",
            Network::Testnet => "testnet",
            Network::Regtest => "regtest",
        }
    }

    pub fn prefix(self) -> &'static str {
        match self {
            Network::Mainnet => "neu",
            Network::Testnet => "tneu",
            Network::Regtest => "rneu",
        }
    }

    /// The network's code in the seed derivation: 0, 1, 2.
    pub fn code(self) -> u32 {
        match self {
            Network::Mainnet => 0,
            Network::Testnet => 1,
            Network::Regtest => 2,
        }
    }

    pub fn from_name(name: &str) -> Option<Network> {
        Network::ALL.into_iter().find(|n| n.name() == name)
    }

    pub fn from_prefix(prefix: &str) -> Option<Network> {
        Network::ALL.into_iter().find(|n| n.prefix() == prefix)
    }
}

/// The master secret of a phrase's entropy and passphrase (UTF-8 bytes of its NFKC form; empty for none).
///
/// - no passphrase: `master = derive_key(CONTEXT_MASTER, entropy)`;
/// - a passphrase: `stretch = Argon2id(passphrase, salt = derive_key(CONTEXT_PASSPHRASE_SALT, entropy)[0..16],
///   64 MiB, 3 passes, 1 lane, 32 bytes)`, then `master = derive_key(CONTEXT_MASTER, entropy ‖ stretch)`.
pub fn master_secret(entropy: &[u8; 32], passphrase: &[u8]) -> Result<Zeroizing<[u8; 32]>, KeystoreError> {
    if passphrase.is_empty() {
        return Ok(Zeroizing::new(blake3::derive_key(CONTEXT_MASTER, entropy)));
    }
    let salt = blake3::derive_key(CONTEXT_PASSPHRASE_SALT, entropy);
    let params = Params::new(PASSPHRASE_MEMORY_KIB, PASSPHRASE_PASSES, PASSPHRASE_LANES, Some(32))
        .map_err(|e| KeystoreError::Kdf(e.to_string()))?;
    let mut input = Zeroizing::new([0u8; 64]);
    input[..32].copy_from_slice(entropy);
    Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
        .hash_password_into(passphrase, &salt[..16], &mut input[32..])
        .map_err(|e| KeystoreError::Kdf(e.to_string()))?;
    Ok(Zeroizing::new(blake3::derive_key(CONTEXT_MASTER, &input[..])))
}

/// The ML-DSA-65 seed of key `index` on `chain` of `account`, for `network`:
/// `derive_key(CONTEXT_SEED, master ‖ LE32(network code) ‖ LE32(account) ‖ LE32(chain) ‖ LE32(index))`.
pub fn derive_seed(master: &[u8; 32], network: Network, account: u32, chain: u32, index: u32) -> Zeroizing<[u8; 32]> {
    let mut input = Zeroizing::new([0u8; 48]);
    input[..32].copy_from_slice(master);
    input[32..36].copy_from_slice(&network.code().to_le_bytes());
    input[36..40].copy_from_slice(&account.to_le_bytes());
    input[40..44].copy_from_slice(&chain.to_le_bytes());
    input[44..48].copy_from_slice(&index.to_le_bytes());
    Zeroizing::new(blake3::derive_key(CONTEXT_SEED, &input[..]))
}

/// The type-3 lock data and the address of the key with `seed` on `network`.
pub fn key_address(seed: &[u8; 32], network: Network) -> ([u8; 32], String) {
    let key = MlDsa65Key::from_seed(*seed);
    (key.lock_data(), encode_address(network.prefix(), key.lock()))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Networks, accounts, chains and indexes each give other seeds; the same inputs the same seed.
    #[test]
    fn every_input_separates_the_seeds() {
        let master = [7u8; 32];
        let base = derive_seed(&master, Network::Mainnet, 0, 0, 0);
        assert_eq!(*base, *derive_seed(&master, Network::Mainnet, 0, 0, 0));
        for other in [
            derive_seed(&master, Network::Testnet, 0, 0, 0),
            derive_seed(&master, Network::Mainnet, 1, 0, 0),
            derive_seed(&master, Network::Mainnet, 0, 1, 0),
            derive_seed(&master, Network::Mainnet, 0, 0, 1),
            derive_seed(&[8u8; 32], Network::Mainnet, 0, 0, 0),
        ] {
            assert_ne!(*base, *other);
        }
        let (_, address) = key_address(&base, Network::Testnet);
        assert!(address.starts_with("tneu1q"));
    }

    // The empty passphrase is the plain derivation; a passphrase changes the master.
    #[test]
    fn the_passphrase_changes_the_master() {
        let entropy = [1u8; 32];
        let plain = master_secret(&entropy, b"").unwrap();
        assert_eq!(*plain, blake3::derive_key(CONTEXT_MASTER, &entropy));
        assert_ne!(*plain, *master_secret(&entropy, b"TREZOR").unwrap());
    }
}
