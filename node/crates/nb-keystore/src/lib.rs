//! NeuralBlock's wallet file and recovery phrase, written once for every wallet program (the protocol rules): the
//! command-line wallet uses this crate directly, the web wallet and the desktop wallet through `nb-wasm`.
//!
//! - `phrase`: the 24-word recovery phrase (BIP 39 words and checksum over 256 bits of entropy);
//! - `derive`: the master secret from the phrase and a passphrase, and each key's ML-DSA-65 seed from the master;
//! - `wallet`: the wallet (`WalletData`) and its canonical JSON payload;
//! - `container`: the `.neuwallet` v1 file: JSON header, Argon2id, XChaCha20-Poly1305;
//! - `legacy`: every older wallet file (key lines, the CLI's encrypted file, the web vault, the treasury signer vault)
//!   read and converted to v1.
//!
//! Nothing here draws randomness: salts, nonces and new entropy are arguments, so the crate builds for
//! `wasm32-unknown-unknown` without `getrandom`. Secrets are wiped (`zeroize`) when the values holding them drop.

pub mod container;
pub mod derive;
pub mod hex;
pub mod legacy;
pub mod phrase;
pub mod wallet;

pub use container::{KdfParams, KdfPolicy, open, seal};
pub use derive::{Network, derive_seed, key_address, master_secret};
pub use legacy::{Format, ReadOptions, detect, read_any};
pub use phrase::{PhraseError, entropy_from_phrase, phrase_from_entropy};
pub use wallet::{KeyEntry, Origin, WalletData};

/// A password or passphrase as the wallet file uses it (the protocol rules): its Unicode NFKC form, whose
/// UTF-8 bytes go into Argon2id. The browser wallets do the same with `String.prototype.normalize("NFKC")`.
pub fn nfkc(text: &str) -> zeroize::Zeroizing<String> {
    use unicode_normalization::UnicodeNormalization;
    zeroize::Zeroizing::new(text.nfkc().collect())
}

/// Everything that can go wrong opening, reading or writing a wallet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeystoreError {
    /// The recovery phrase is wrong.
    Phrase(PhraseError),
    /// The password is wrong, or the file was modified (the two cannot be told apart).
    Password,
    /// The file is encrypted and no password was given.
    PasswordNeeded,
    /// The file is not a wallet file this program reads, or breaks its format.
    Format(String),
    /// Argon2id parameters refused (below the minimum or above the ceiling), or Argon2id failed.
    Kdf(String),
    /// The file is for another network, or does not name one and none was given.
    Network(String),
}

impl std::fmt::Display for KeystoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KeystoreError::Phrase(e) => write!(f, "{e}"),
            KeystoreError::Password => write!(f, "wrong password, or the wallet file was modified"),
            KeystoreError::PasswordNeeded => write!(f, "the wallet file is encrypted: its password is needed"),
            KeystoreError::Format(e) => write!(f, "wallet file: {e}"),
            KeystoreError::Kdf(e) => write!(f, "wallet file: {e}"),
            KeystoreError::Network(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for KeystoreError {}

#[cfg(test)]
mod tests {
    // NFKC: compatibility characters fold (the fi ligature to "fi", a fullwidth A to "A"), decomposed accents compose.
    #[test]
    fn nfkc_matches_the_browser() {
        assert_eq!(super::nfkc("\u{fb01}x \u{ff21} e\u{301}").as_str(), "fix A \u{e9}");
        assert_eq!(super::nfkc("plain ascii").as_str(), "plain ascii");
    }
}
