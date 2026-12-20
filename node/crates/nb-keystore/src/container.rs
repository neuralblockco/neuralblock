//! The `.neuwallet` v1 container (the protocol rules): a small JSON header, readable without the password (magic,
//! version, network, the Argon2id parameters and salt, the AEAD and its nonce), and the payload sealed with
//! XChaCha20-Poly1305 under a key Argon2id derives from the password. The header's canonical JSON is the associated
//! data, so a changed header fails like a wrong password.

use argon2::{Algorithm, Argon2, Params, Version};
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use nb_json::Value;
use zeroize::Zeroizing;

use crate::KeystoreError;
use crate::derive::Network;
use crate::hex::{from_base64, from_hex_array, to_base64, to_hex};
use crate::wallet::{WalletData, members, number, string};

pub const MAGIC: &str = "neuwallet";
pub const VERSION: i64 = 1;
pub const KDF_NAME: &str = "argon2id";
pub const AEAD_NAME: &str = "xchacha20poly1305";
/// Largest wallet file read, in bytes.
pub const MAX_FILE_BYTES: usize = 16 << 20;
pub const SALT_BYTES: usize = 16;
pub const NONCE_BYTES: usize = 24;

/// Argon2id costs: memory in KiB, passes, lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KdfParams {
    pub memory_kib: u32,
    pub passes: u32,
    pub lanes: u32,
}

/// Which Argon2id costs a call accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KdfPolicy {
    /// At least 64 MiB and 3 passes: every file a person keeps.
    Production,
    /// Also the cheap test costs (`KdfParams::TEST`); only tests and test vectors pass this.
    AllowTest,
}

impl KdfParams {
    /// What a wallet writes: 64 MiB, 3 passes, 1 lane.
    pub const DEFAULT: KdfParams = KdfParams { memory_kib: 65_536, passes: 3, lanes: 1 };
    /// The test costs: 1 MiB, 1 pass, 1 lane (`KdfPolicy::AllowTest` only).
    pub const TEST: KdfParams = KdfParams { memory_kib: 1_024, passes: 1, lanes: 1 };
    /// Ceilings, checked before any derivation: a file from elsewhere must not demand unbounded work.
    pub const MAX_MEMORY_KIB: u32 = 1 << 20;
    pub const MAX_PASSES: u32 = 16;
    pub const MAX_LANES: u32 = 8;

    pub fn check(self, policy: KdfPolicy) -> Result<(), KeystoreError> {
        let (min_memory, min_passes) = match policy {
            KdfPolicy::Production => (KdfParams::DEFAULT.memory_kib, KdfParams::DEFAULT.passes),
            KdfPolicy::AllowTest => (8 * self.lanes.max(1), 1),
        };
        if self.lanes == 0 || self.lanes > KdfParams::MAX_LANES {
            return Err(KeystoreError::Kdf(format!("{} Argon2id lanes (1 to {})", self.lanes, KdfParams::MAX_LANES)));
        }
        if self.memory_kib < min_memory || self.passes < min_passes {
            return Err(KeystoreError::Kdf(format!(
                "Argon2id with {} KiB and {} passes is weaker than the minimum ({min_memory} KiB, {min_passes} passes)",
                self.memory_kib, self.passes
            )));
        }
        if self.memory_kib > KdfParams::MAX_MEMORY_KIB || self.passes > KdfParams::MAX_PASSES {
            return Err(KeystoreError::Kdf(format!(
                "Argon2id with {} KiB and {} passes is above the ceiling ({} KiB, {} passes)",
                self.memory_kib,
                self.passes,
                KdfParams::MAX_MEMORY_KIB,
                KdfParams::MAX_PASSES
            )));
        }
        Ok(())
    }
}

/// The 32-byte key Argon2id (version 0x13) derives from `password` and `salt`.
pub fn derive_key(password: &[u8], salt: &[u8], kdf: KdfParams) -> Result<Zeroizing<[u8; 32]>, KeystoreError> {
    let params = Params::new(kdf.memory_kib, kdf.passes, kdf.lanes, Some(32))
        .map_err(|e| KeystoreError::Kdf(format!("Argon2id parameters: {e}")))?;
    let mut key = Zeroizing::new([0u8; 32]);
    Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
        .hash_password_into(password, salt, &mut key[..])
        .map_err(|e| KeystoreError::Kdf(format!("Argon2id: {e}")))?;
    Ok(key)
}

/// The public header of a v1 file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub network: Network,
    pub kdf: KdfParams,
    pub salt: [u8; SALT_BYTES],
    pub nonce: [u8; NONCE_BYTES],
}

impl Header {
    fn value(&self) -> Value {
        let s = |t: &str| Value::String(t.to_string());
        let kdf = [
            ("name", s(KDF_NAME)),
            ("memory_kib", Value::Number(self.kdf.memory_kib as i64)),
            ("passes", Value::Number(self.kdf.passes as i64)),
            ("lanes", Value::Number(self.kdf.lanes as i64)),
            ("salt", s(&to_hex(&self.salt))),
        ];
        let aead = [("name", s(AEAD_NAME)), ("nonce", s(&to_hex(&self.nonce)))];
        let obj =
            |pairs: &[(&str, Value)]| Value::Object(pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect());
        obj(&[
            ("magic", s(MAGIC)),
            ("version", Value::Number(VERSION)),
            ("network", s(self.network.name())),
            ("kdf", obj(&kdf)),
            ("aead", obj(&aead)),
        ])
    }

    /// The associated data: the canonical JSON of the header (every member but `ciphertext`; sorted keys, no
    /// whitespace).
    pub fn associated_data(&self) -> String {
        self.value().to_string()
    }
}

/// True when `text` is a v1 file (a JSON object whose `magic` is `neuwallet`), whatever else it holds.
pub fn is_v1(text: &str) -> bool {
    text.trim_start().starts_with('{')
        && nb_json::parse(text).is_ok_and(|v| v.get("magic").and_then(Value::as_str) == Some(MAGIC))
}

/// Reads the header and the sealed payload of a v1 file, without the password.
pub fn read_header(text: &str) -> Result<(Header, Vec<u8>), KeystoreError> {
    if text.len() > MAX_FILE_BYTES {
        return Err(KeystoreError::Format(format!("a wallet file is at most {MAX_FILE_BYTES} bytes")));
    }
    let value = nb_json::parse(text).map_err(|e| KeystoreError::Format(format!("not a wallet file: {e}")))?;
    let top = members(&value, "the wallet file", &["magic", "version", "network", "kdf", "aead", "ciphertext"])?;
    if top["magic"].as_str() != Some(MAGIC) {
        return Err(KeystoreError::Format("not a .neuwallet file (magic)".into()));
    }
    if top["version"].as_i64() != Some(VERSION) {
        return Err(KeystoreError::Format(format!(
            "a .neuwallet file of version {} (this program reads version {VERSION}): use a newer program",
            top["version"]
        )));
    }
    let network = Network::from_name(string(&top["network"], "network")?)
        .ok_or_else(|| KeystoreError::Format("the network is not mainnet, testnet or regtest".into()))?;
    let kdf = members(&top["kdf"], "kdf", &["name", "memory_kib", "passes", "lanes", "salt"])?;
    if string(&kdf["name"], "kdf.name")? != KDF_NAME {
        return Err(KeystoreError::Format(format!("the KDF is not {KDF_NAME}")));
    }
    let params = KdfParams {
        memory_kib: number(&kdf["memory_kib"], "kdf.memory_kib", u32::MAX)?,
        passes: number(&kdf["passes"], "kdf.passes", u32::MAX)?,
        lanes: number(&kdf["lanes"], "kdf.lanes", u32::MAX)?,
    };
    let salt = from_hex_array::<SALT_BYTES>(string(&kdf["salt"], "kdf.salt")?)
        .ok_or_else(|| KeystoreError::Format("kdf.salt is not 16 bytes of lowercase hex".into()))?;
    let aead = members(&top["aead"], "aead", &["name", "nonce"])?;
    if string(&aead["name"], "aead.name")? != AEAD_NAME {
        return Err(KeystoreError::Format(format!("the AEAD is not {AEAD_NAME}")));
    }
    let nonce = from_hex_array::<NONCE_BYTES>(string(&aead["nonce"], "aead.nonce")?)
        .ok_or_else(|| KeystoreError::Format("aead.nonce is not 24 bytes of lowercase hex".into()))?;
    let sealed = from_base64(string(&top["ciphertext"], "ciphertext")?)
        .ok_or_else(|| KeystoreError::Format("ciphertext is not canonical base64".into()))?;
    if sealed.len() < 16 {
        return Err(KeystoreError::Format("ciphertext is shorter than its tag".into()));
    }
    Ok((Header { network, kdf: params, salt, nonce }, sealed.to_vec()))
}

/// Seals `data` into a v1 file with `password` (UTF-8 of its NFKC form), Argon2id costs `kdf`, and a fresh random
/// `salt` and `nonce` from the caller (never reuse them). The file is canonical JSON and a line feed.
pub fn seal(
    data: &WalletData,
    password: &[u8],
    kdf: KdfParams,
    salt: [u8; SALT_BYTES],
    nonce: [u8; NONCE_BYTES],
    policy: KdfPolicy,
) -> Result<String, KeystoreError> {
    if password.is_empty() {
        return Err(KeystoreError::Format("the password is empty".into()));
    }
    kdf.check(policy)?;
    let payload = data.to_json()?;
    let header = Header { network: data.network, kdf, salt, nonce };
    let aad = header.associated_data();
    let key = derive_key(password, &salt, kdf)?;
    let cipher = XChaCha20Poly1305::new(&(*key).into());
    let sealed = cipher
        .encrypt(&XNonce::from(nonce), Payload { msg: payload.as_bytes(), aad: aad.as_bytes() })
        .map_err(|_| KeystoreError::Format("the payload is too large to seal".into()))?;
    let mut value = header.value();
    if let Value::Object(map) = &mut value {
        map.insert("ciphertext".into(), Value::String(to_base64(&sealed)));
    }
    Ok(format!("{value}\n"))
}

/// Opens a v1 file with `password`. A wrong password and a modified file are the same error.
pub fn open(text: &str, password: &[u8], policy: KdfPolicy) -> Result<WalletData, KeystoreError> {
    let (header, sealed) = read_header(text)?;
    header.kdf.check(policy)?;
    let key = derive_key(password, &header.salt, header.kdf)?;
    let cipher = XChaCha20Poly1305::new(&(*key).into());
    let aad = header.associated_data();
    let plain = Zeroizing::new(
        cipher
            .decrypt(&XNonce::from(header.nonce), Payload { msg: &sealed, aad: aad.as_bytes() })
            .map_err(|_| KeystoreError::Password)?,
    );
    let text = std::str::from_utf8(&plain).map_err(|_| KeystoreError::Format("the payload is not UTF-8".into()))?;
    let data = WalletData::from_json(text)?;
    if data.network != header.network {
        return Err(KeystoreError::Format("the payload's network differs from the header's".into()));
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> WalletData {
        let mut d = WalletData::empty(Network::Regtest, "test", "2026-12-15T00:00:00Z");
        d.import([3u8; 32], "a").unwrap();
        d
    }

    // A sealed file opens with its password and gives the same payload; the secret is not in the file.
    #[test]
    fn seal_and_open() {
        let file = seal(&data(), b"pw", KdfParams::TEST, [1; 16], [2; 24], KdfPolicy::AllowTest).unwrap();
        assert!(is_v1(&file));
        assert!(!file.contains(&"03".repeat(32)));
        let back = open(&file, b"pw", KdfPolicy::AllowTest).unwrap();
        assert_eq!(*back.to_json().unwrap(), *data().to_json().unwrap());
        assert_eq!(open(&file, b"pX", KdfPolicy::AllowTest).err(), Some(KeystoreError::Password));
        // The test costs are refused without the test policy, to seal and to open.
        assert!(matches!(open(&file, b"pw", KdfPolicy::Production), Err(KeystoreError::Kdf(_))));
        assert!(seal(&data(), b"pw", KdfParams::TEST, [1; 16], [2; 24], KdfPolicy::Production).is_err());
    }

    // A changed header member (here the network) fails as a wrong password would; an unknown member is refused.
    #[test]
    fn the_header_is_authenticated() {
        let file = seal(&data(), b"pw", KdfParams::TEST, [1; 16], [2; 24], KdfPolicy::AllowTest).unwrap();
        let moved = file.replace("\"regtest\"", "\"testnet\"");
        assert_eq!(open(&moved, b"pw", KdfPolicy::AllowTest).err(), Some(KeystoreError::Password));
        let extra = file.replacen('{', "{\"comment\":\"x\",", 1);
        assert!(matches!(open(&extra, b"pw", KdfPolicy::AllowTest), Err(KeystoreError::Format(_))));
        let newer = file.replace("\"version\":1", "\"version\":2");
        assert!(matches!(read_header(&newer), Err(KeystoreError::Format(_))));
    }

    #[test]
    fn kdf_bounds() {
        assert!(KdfParams::DEFAULT.check(KdfPolicy::Production).is_ok());
        assert!(KdfParams { memory_kib: 65_536, passes: 2, lanes: 1 }.check(KdfPolicy::Production).is_err());
        assert!(KdfParams { memory_kib: 2 << 20, passes: 3, lanes: 1 }.check(KdfPolicy::Production).is_err());
        assert!(KdfParams { memory_kib: 65_536, passes: 3, lanes: 9 }.check(KdfPolicy::Production).is_err());
        assert!(KdfParams::TEST.check(KdfPolicy::AllowTest).is_ok());
    }
}
