//! Reading every wallet file NeuralBlock's programs wrote before v1, and converting it to a v1 wallet
//! (the protocol rules):
//!
//! - **key lines**: the command-line wallet's plain text, one `mldsa65:<64 hex>` per line (also the import format);
//! - **nb-wallet-encrypted 1**: the command-line wallet's encrypted text (Argon2id, XChaCha20-Poly1305);
//! - **web vault**: the web wallet's JSON vault (`org.neuralblock.webwallet.vault` 1, Argon2id, AES-256-GCM);
//! - **treasury signer vault**: NEU Treasury's JSON signer vault (`nb-treasury-signer` 1, Argon2id, AES-256-GCM).
//!
//! Every member of these formats is either carried into the v1 wallet or checked against what is carried (the web
//! vault's addresses, the treasury vault's public key); a file with anything else is refused, never half-read.

use nb_json::Value;
use nb_tx::tx::{MLDSA65_PK_BYTES, MlDsa65Key, mldsa65_lock_data};
use zeroize::Zeroizing;

use crate::KeystoreError;
use crate::container::{self, KdfParams, KdfPolicy, MAX_FILE_BYTES, derive_key};
use crate::derive::{Network, key_address};
use crate::hex::{from_base64, from_hex, from_hex_any_case, from_hex_array, to_hex};
use crate::wallet::{WalletData, check_text, members, number, string, wipe};

/// The prefix of a key line.
pub const KEY_PREFIX: &str = "mldsa65:";
/// The magic line of the command-line wallet's encrypted file.
pub const CLI_MAGIC: &str = "nb-wallet-encrypted 1";
const WEB_VAULT_SCHEMA: &str = "org.neuralblock.webwallet.vault";
const WEB_MATERIAL_SCHEMA: &str = "org.neuralblock.webwallet.material";
const WEB_MAX_KEYS: usize = 200;
const TREASURY_KIND: &str = "nb-treasury-signer";

/// AES-256-GCM (RustCrypto `aes-gcm`; 96-bit IV, 128-bit tag after the ciphertext, as WebCrypto writes it): opens
/// ciphertext ‖ tag, `None` when the tag does not match.
fn gcm_open(key: &[u8; 32], iv: &[u8; 12], aad: &[u8], sealed: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    use aes_gcm::aead::{Aead, KeyInit, Payload};
    let cipher = aes_gcm::Aes256Gcm::new_from_slice(key).ok()?;
    cipher.decrypt(aes_gcm::Nonce::from_slice(iv), Payload { msg: sealed, aad }).ok().map(Zeroizing::new)
}

/// AES-256-GCM sealing, for tests that build the older vaults.
#[cfg(test)]
fn gcm_seal(key: &[u8; 32], iv: &[u8; 12], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    use aes_gcm::aead::{Aead, KeyInit, Payload};
    let cipher = aes_gcm::Aes256Gcm::new_from_slice(key).expect("32-byte key");
    cipher.encrypt(aes_gcm::Nonce::from_slice(iv), Payload { msg: plaintext, aad }).expect("small message")
}

/// The kinds of wallet file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// `.neuwallet` v1.
    V1,
    /// The command-line wallet's encrypted file (`nb-wallet-encrypted 1`).
    CliEncrypted,
    /// Plain key lines (`mldsa65:<64 hex>`).
    KeyLines,
    /// The web wallet's vault.
    WebVault,
    /// NEU Treasury's signer vault.
    TreasuryVault,
}

impl Format {
    /// The name the CLI and the wasm interface use.
    pub fn name(self) -> &'static str {
        match self {
            Format::V1 => "neuwallet-v1",
            Format::CliEncrypted => "nb-wallet-encrypted-1",
            Format::KeyLines => "key-lines",
            Format::WebVault => "web-vault-1",
            Format::TreasuryVault => "treasury-signer-1",
        }
    }

    /// Whether opening it takes a password.
    pub fn needs_password(self) -> bool {
        self != Format::KeyLines
    }

    /// Whether the file names its network (the others take it from the caller).
    pub fn has_network(self) -> bool {
        matches!(self, Format::V1 | Format::WebVault)
    }
}

/// The meaningful lines of a text file: trimmed, without blank lines and `#` comments, with their 1-based numbers.
fn text_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines().enumerate().map(|(n, l)| (n + 1, l.trim())).filter(|(_, l)| !l.is_empty() && !l.starts_with('#'))
}

/// Which kind of wallet file `text` is. Anything that is none of them is an error.
pub fn detect(text: &str) -> Result<Format, KeystoreError> {
    if text.len() > MAX_FILE_BYTES {
        return Err(KeystoreError::Format(format!("a wallet file is at most {MAX_FILE_BYTES} bytes")));
    }
    if text.trim_start().starts_with('{') {
        let value = nb_json::parse(text).map_err(|e| KeystoreError::Format(format!("a damaged JSON file: {e}")))?;
        if value.get("magic").and_then(Value::as_str) == Some(container::MAGIC) {
            return Ok(Format::V1);
        }
        if value.get("schema").and_then(Value::as_str) == Some(WEB_VAULT_SCHEMA) {
            return Ok(Format::WebVault);
        }
        if value.get("kind").and_then(Value::as_str) == Some(TREASURY_KIND) {
            return Ok(Format::TreasuryVault);
        }
        return Err(KeystoreError::Format("a JSON file that is no NeuralBlock wallet this program knows".into()));
    }
    if text.lines().any(|l| l.trim() == CLI_MAGIC) {
        return Ok(Format::CliEncrypted);
    }
    if text_lines(text).next().is_some_and(|(_, l)| l.starts_with(KEY_PREFIX)) {
        return Ok(Format::KeyLines);
    }
    Err(KeystoreError::Format("not a wallet file: no neuwallet header and no mldsa65: key lines".into()))
}

/// The seeds of a key-line file, in file order (a repeated line is read once). A line that is not
/// `mldsa65:` and 64 hex characters is an error naming its number: a bare 64-hex line could be an Ed25519 secret of an
/// older wallet and is not taken for an ML-DSA-65 seed.
pub fn parse_key_lines(text: &str) -> Result<Vec<Zeroizing<[u8; 32]>>, KeystoreError> {
    let mut seeds: Vec<Zeroizing<[u8; 32]>> = Vec::new();
    for (n, line) in text_lines(text) {
        let seed = parse_key_line(line).map_err(|e| KeystoreError::Format(format!("line {n}: {e}")))?;
        if !seeds.iter().any(|s| **s == *seed) {
            seeds.push(seed);
        }
    }
    if seeds.is_empty() {
        return Err(KeystoreError::Format("no key lines".into()));
    }
    Ok(seeds)
}

/// The seed of one key line, `mldsa65:` and 64 hex characters (either case).
pub fn parse_key_line(line: &str) -> Result<Zeroizing<[u8; 32]>, String> {
    let hex = line
        .trim()
        .strip_prefix(KEY_PREFIX)
        .ok_or("a key line is mldsa65: and 64 hex characters (Ed25519 keys are not used on NeuralBlock)")?;
    let bytes = from_hex_any_case(hex).filter(|b| b.len() == 32).ok_or("a seed is 64 hex characters")?;
    let mut seed = Zeroizing::new([0u8; 32]);
    seed.copy_from_slice(&bytes);
    Ok(seed)
}

/// The key line of a seed (a secret).
pub fn key_line(seed: &[u8; 32]) -> Zeroizing<String> {
    Zeroizing::new(format!("{KEY_PREFIX}{}", to_hex(seed)))
}

/// What a migration needs besides the file: the password (if the format has one), the network (if the file does not
/// name it; when both do, they must agree), the time to record as `created` when the file has none, and the KDF policy.
pub struct ReadOptions<'a> {
    pub password: Option<&'a [u8]>,
    pub network: Option<Network>,
    pub created: &'a str,
    pub policy: KdfPolicy,
}

/// Reads a wallet file of any known format and returns it as a v1 wallet, with the format it was in.
pub fn read_any(text: &str, options: &ReadOptions) -> Result<(WalletData, Format), KeystoreError> {
    let format = detect(text)?;
    let password = || options.password.ok_or(KeystoreError::PasswordNeeded);
    let network = || {
        options.network.ok_or_else(|| {
            KeystoreError::Network(format!("a {} file does not say its network: choose one", format.name()))
        })
    };
    let data = match format {
        Format::V1 => container::open(text, password()?, options.policy)?,
        Format::KeyLines => from_seeds(parse_key_lines(text)?, network()?, options.created)?,
        Format::CliEncrypted => {
            let plain = cli_decrypt(text, password()?)?;
            from_seeds(parse_key_lines(&plain)?, network()?, options.created)?
        }
        Format::WebVault => web_vault(text, password()?, options.policy)?,
        Format::TreasuryVault => treasury_vault(text, password()?, network()?, options.policy)?,
    };
    if let Some(want) = options.network
        && want != data.network
    {
        return Err(KeystoreError::Network(format!("the wallet is for {}, not {}", data.network.name(), want.name())));
    }
    Ok((data, format))
}

fn from_seeds(seeds: Vec<Zeroizing<[u8; 32]>>, network: Network, created: &str) -> Result<WalletData, KeystoreError> {
    let mut data = WalletData::empty(network, "", created);
    for seed in seeds {
        data.import(*seed, "")?;
    }
    Ok(data)
}

/// Opens the command-line wallet's encrypted file and returns its plain key lines. The format:
/// `nb-wallet-encrypted 1`, `salt <32 hex>`, `nonce <48 hex>`, `data <hex>`; Argon2id 64 MiB, 3 passes, 1 lane over the
/// 16-byte salt; XChaCha20-Poly1305 with the magic line ‖ salt ‖ nonce as associated data.
pub fn cli_decrypt(text: &str, password: &[u8]) -> Result<Zeroizing<String>, KeystoreError> {
    use chacha20poly1305::aead::{Aead, KeyInit, Payload};
    use chacha20poly1305::{XChaCha20Poly1305, XNonce};
    let mut salt = None;
    let mut nonce = None;
    let mut data = None;
    for (n, line) in text_lines(text) {
        let slot = match line.split_once(' ') {
            _ if line == CLI_MAGIC => continue,
            Some(("salt", v)) => (&mut salt, v),
            Some(("nonce", v)) => (&mut nonce, v),
            Some(("data", v)) => (&mut data, v),
            _ => {
                return Err(KeystoreError::Format(format!("encrypted wallet file, line {n}: not salt, nonce or data")));
            }
        };
        if slot.0.replace(slot.1).is_some() {
            return Err(KeystoreError::Format(format!("encrypted wallet file, line {n}: a repeated field")));
        }
    }
    let field = |v: Option<&str>, what: &str, len: Option<usize>| {
        v.and_then(from_hex)
            .filter(|b| len.is_none_or(|l| b.len() == l))
            .ok_or_else(|| KeystoreError::Format(format!("encrypted wallet file: no valid {what} line")))
    };
    let salt = field(salt, "salt", Some(16))?;
    let nonce = field(nonce, "nonce", Some(24))?;
    let data = field(data, "data", None)?;
    let key = derive_key(password, &salt, KdfParams::DEFAULT)?;
    let aad = [CLI_MAGIC.as_bytes(), &salt[..], &nonce[..]].concat();
    let nonce: [u8; 24] = nonce.as_slice().try_into().expect("24 bytes, checked");
    let plain = XChaCha20Poly1305::new(&(*key).into())
        .decrypt(&XNonce::from(nonce), Payload { msg: &data, aad: &aad })
        .map_err(|_| KeystoreError::Password)?;
    String::from_utf8(plain).map(Zeroizing::new).map_err(|_| KeystoreError::Password)
}

/// `JSON.stringify` of a string (nb-json escapes as the browser does).
fn js(text: &str) -> String {
    Value::String(text.to_string()).to_string()
}

/// Opens the web wallet's vault. Its associated data is `JSON.stringify` of the public members in the order the web
/// wallet builds them (`walletName` left out when absent), so a reordered or edited file fails as a wrong password.
fn web_vault(text: &str, password: &[u8], policy: KdfPolicy) -> Result<WalletData, KeystoreError> {
    let value = nb_json::parse(text).map_err(|e| KeystoreError::Format(format!("web vault: {e}")))?;
    let has_name = value.get("walletName").is_some();
    let mut names =
        vec!["schema", "version", "walletId", "network", "addresses", "createdAt", "kdf", "cipher", "ciphertext"];
    if has_name {
        names.push("walletName");
    }
    let v = members(&value, "web vault", &names)?;
    let f = |text: String| KeystoreError::Format(format!("web vault: {text}"));
    if string(&v["schema"], "schema")? != WEB_VAULT_SCHEMA || v["version"].as_i64() != Some(1) {
        return Err(f("not version 1 of the vault".into()));
    }
    let wallet_id = string(&v["walletId"], "walletId")?;
    if !(8..=64).contains(&wallet_id.len()) || !wallet_id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-') {
        return Err(f("walletId is not 8 to 64 hex digits and dashes".into()));
    }
    let wallet_name = if has_name { Some(string(&v["walletName"], "walletName")?) } else { None };
    if let Some(n) = wallet_name
        && !(1..=40).contains(&n.trim().chars().count())
    {
        return Err(f("walletName is not 1 to 40 characters".into()));
    }
    let network = Network::from_name(string(&v["network"], "network")?).ok_or_else(|| f("unknown network".into()))?;
    let addresses: Vec<&str> = v["addresses"]
        .as_array()
        .ok_or_else(|| f("addresses is not an array".into()))?
        .iter()
        .map(|a| string(a, "an address"))
        .collect::<Result<_, _>>()?;
    if addresses.is_empty() || addresses.len() > WEB_MAX_KEYS {
        return Err(f(format!("1 to {WEB_MAX_KEYS} addresses")));
    }
    let created = string(&v["createdAt"], "createdAt")?;
    let kdf = members(&v["kdf"], "web vault kdf", &["name", "salt", "memoryKiB", "iterations", "parallelism"])?;
    if string(&kdf["name"], "kdf.name")? != "argon2id" {
        return Err(f("the KDF is not argon2id".into()));
    }
    let params = KdfParams {
        memory_kib: number(&kdf["memoryKiB"], "kdf.memoryKiB", u32::MAX)?,
        passes: number(&kdf["iterations"], "kdf.iterations", u32::MAX)?,
        lanes: number(&kdf["parallelism"], "kdf.parallelism", u32::MAX)?,
    };
    if params.lanes != 1 {
        return Err(f("kdf.parallelism is not 1".into()));
    }
    params.check(policy)?;
    let salt_text = string(&kdf["salt"], "kdf.salt")?;
    let salt =
        from_base64(salt_text).filter(|s| (8..=64).contains(&s.len())).ok_or_else(|| f("bad kdf.salt".into()))?;
    let cipher = members(&v["cipher"], "web vault cipher", &["name", "iv"])?;
    if string(&cipher["name"], "cipher.name")? != "AES-256-GCM" {
        return Err(f("the cipher is not AES-256-GCM".into()));
    }
    let iv_text = string(&cipher["iv"], "cipher.iv")?;
    let iv: [u8; 12] = from_base64(iv_text)
        .and_then(|b| b.as_slice().try_into().ok())
        .ok_or_else(|| f("cipher.iv is not 12 bytes of base64".into()))?;
    let sealed = from_base64(string(&v["ciphertext"], "ciphertext")?).ok_or_else(|| f("bad ciphertext".into()))?;

    let mut aad = format!("{{\"schema\":{},\"version\":1,\"walletId\":{}", js(WEB_VAULT_SCHEMA), js(wallet_id));
    if let Some(n) = wallet_name {
        aad += &format!(",\"walletName\":{}", js(n));
    }
    let list: Vec<String> = addresses.iter().map(|a| js(a)).collect();
    aad += &format!(
        ",\"network\":{},\"addresses\":[{}],\"createdAt\":{}",
        js(network.name()),
        list.join(","),
        js(created)
    );
    aad += &format!(
        ",\"kdf\":{{\"name\":\"argon2id\",\"salt\":{},\"memoryKiB\":{},\"iterations\":{},\"parallelism\":{}}}",
        js(salt_text),
        params.memory_kib,
        params.passes,
        params.lanes
    );
    aad += &format!(",\"cipher\":{{\"name\":\"AES-256-GCM\",\"iv\":{}}}}}", js(iv_text));

    let key = derive_key(password, &salt, params)?;
    let plain = gcm_open(&key, &iv, aad.as_bytes(), &sealed).ok_or(KeystoreError::Password)?;
    let plain = std::str::from_utf8(&plain).map_err(|_| KeystoreError::Password)?;
    let mut material = nb_json::parse(plain).map_err(|_| f("the decrypted material is not JSON".into()))?;
    let result = web_material(&material, wallet_id, network, &addresses);
    wipe(&mut material);
    let seeds = result?;
    let mut data = WalletData::empty(network, wallet_name.map(str::trim).unwrap_or(""), created);
    data.id = wallet_id.to_string();
    for seed in seeds {
        if !data.import(*seed, "")? {
            return Err(f("a key appears twice".into()));
        }
    }
    Ok(data)
}

/// The seeds of the web wallet's decrypted material, checked against the vault: same id, network and key count, and
/// each seed gives the vault's address at its place (a vault cannot show one address and hold another key).
fn web_material(
    material: &Value,
    wallet_id: &str,
    network: Network,
    addresses: &[&str],
) -> Result<Vec<Zeroizing<[u8; 32]>>, KeystoreError> {
    let f = |text: &str| KeystoreError::Format(format!("web vault material: {text}"));
    let m =
        members(material, "web vault material", &["schema", "version", "walletId", "network", "createdAt", "seeds"])?;
    if string(&m["schema"], "schema")? != WEB_MATERIAL_SCHEMA || m["version"].as_i64() != Some(1) {
        return Err(f("not version 1"));
    }
    if string(&m["walletId"], "walletId")? != wallet_id || string(&m["network"], "network")? != network.name() {
        return Err(f("its id or network differs from the vault's"));
    }
    let _ = string(&m["createdAt"], "createdAt")?;
    let seeds = m["seeds"].as_array().ok_or_else(|| f("seeds is not an array"))?;
    if seeds.len() != addresses.len() {
        return Err(f("one seed per address is required"));
    }
    let mut out = Vec::with_capacity(seeds.len());
    for (seed, address) in seeds.iter().zip(addresses) {
        let seed =
            Zeroizing::new(from_hex_array::<32>(string(seed, "a seed")?).ok_or_else(|| f("a seed is not 64 hex"))?);
        if key_address(&seed, network).1 != *address {
            return Err(f("the keys do not match the vault's addresses"));
        }
        out.push(seed);
    }
    Ok(out)
}

/// Opens NEU Treasury's signer vault: one seed, its label and public key. Associated data: the canonical JSON (sorted
/// keys) of every member but `cipher`.
fn treasury_vault(
    text: &str,
    password: &[u8],
    network: Network,
    policy: KdfPolicy,
) -> Result<WalletData, KeystoreError> {
    let value = nb_json::parse(text).map_err(|e| KeystoreError::Format(format!("treasury vault: {e}")))?;
    let names = ["version", "kind", "label", "publicKeyHash", "publicKey", "kdf", "createdAt", "cipher"];
    let v = members(&value, "treasury vault", &names)?;
    let f = |text: &str| KeystoreError::Format(format!("treasury vault: {text}"));
    if v["version"].as_i64() != Some(1) || string(&v["kind"], "kind")? != TREASURY_KIND {
        return Err(f("not version 1 of the signer vault"));
    }
    let label = string(&v["label"], "label")?;
    check_text(label, 200, "the treasury vault's label", false)?;
    let lock_hex = string(&v["publicKeyHash"], "publicKeyHash")?;
    let public_key: [u8; MLDSA65_PK_BYTES] = from_hex(string(&v["publicKey"], "publicKey")?)
        .and_then(|b| b.as_slice().try_into().ok())
        .ok_or_else(|| f("publicKey is not 1,952 bytes of lowercase hex"))?;
    if to_hex(&mldsa65_lock_data(&public_key)) != lock_hex {
        return Err(f("publicKeyHash does not match publicKey"));
    }
    let created = string(&v["createdAt"], "createdAt")?;
    let kdf = members(&v["kdf"], "treasury vault kdf", &["name", "salt", "memoryKiB", "iterations", "parallelism"])?;
    if string(&kdf["name"], "kdf.name")? != "argon2id" {
        return Err(f("the KDF is not argon2id"));
    }
    let params = KdfParams {
        memory_kib: number(&kdf["memoryKiB"], "kdf.memoryKiB", u32::MAX)?,
        passes: number(&kdf["iterations"], "kdf.iterations", u32::MAX)?,
        lanes: number(&kdf["parallelism"], "kdf.parallelism", u32::MAX)?,
    };
    params.check(policy)?;
    let salt = from_hex_array::<16>(string(&kdf["salt"], "kdf.salt")?).ok_or_else(|| f("kdf.salt is not 32 hex"))?;
    let cipher = members(&v["cipher"], "treasury vault cipher", &["name", "iv", "ciphertext"])?;
    if string(&cipher["name"], "cipher.name")? != "aes-256-gcm" {
        return Err(f("the cipher is not aes-256-gcm"));
    }
    let iv = from_hex_array::<12>(string(&cipher["iv"], "cipher.iv")?).ok_or_else(|| f("cipher.iv is not 24 hex"))?;
    let sealed = from_hex(string(&cipher["ciphertext"], "cipher.ciphertext")?).ok_or_else(|| f("bad ciphertext"))?;
    let header =
        Value::Object(v.iter().filter(|(k, _)| k.as_str() != "cipher").map(|(k, x)| (k.clone(), x.clone())).collect());
    let aad = header.to_string();

    let key = derive_key(password, &salt, params)?;
    let plain = gcm_open(&key, &iv, aad.as_bytes(), &sealed).ok_or(KeystoreError::Password)?;
    let plain = std::str::from_utf8(&plain).map_err(|_| KeystoreError::Password)?;
    let mut secret = nb_json::parse(plain).map_err(|_| f("the decrypted payload is not JSON"))?;
    let seed = treasury_secret(&secret);
    wipe(&mut secret);
    let seed = seed?;
    if MlDsa65Key::from_seed(*seed).lock_data() != mldsa65_lock_data(&public_key) {
        return Err(f("the seed does not give the vault's public key"));
    }
    let mut data = WalletData::empty(network, label, created);
    data.import(*seed, label)?;
    Ok(data)
}

fn treasury_secret(secret: &Value) -> Result<Zeroizing<[u8; 32]>, KeystoreError> {
    let s = members(secret, "treasury vault payload", &["v", "seed"])?;
    if s["v"].as_i64() != Some(1) {
        return Err(KeystoreError::Format("treasury vault payload: not version 1".into()));
    }
    from_hex_array::<32>(string(&s["seed"], "seed")?)
        .map(Zeroizing::new)
        .ok_or_else(|| KeystoreError::Format("treasury vault payload: the seed is not 64 hex".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hex::to_base64;

    const CREATED: &str = "2026-12-15T00:00:00Z";

    // AES-256-GCM smoke test: the GCM specification's test case 14 (zero key, IV and block).
    #[test]
    fn gcm_test_case_14() {
        let sealed = gcm_seal(&[0; 32], &[0; 12], b"", &[0; 16]);
        assert_eq!(to_hex(&sealed), "cea7403d4d606b6e074ec5d3baf39d18d0d1c8a799996bf0265b98b5d48ab919");
        assert_eq!(gcm_open(&[0; 32], &[0; 12], b"", &sealed).unwrap().as_slice(), &[0u8; 16]);
        assert!(gcm_open(&[1; 32], &[0; 12], b"", &sealed).is_none());
    }

    fn options(password: Option<&'static str>, network: Option<Network>) -> ReadOptions<'static> {
        ReadOptions { password: password.map(str::as_bytes), network, created: CREATED, policy: KdfPolicy::AllowTest }
    }

    // Key lines: order kept, repeats read once, a bare 64-hex line refused with its line number.
    #[test]
    fn key_lines() {
        let text = format!(
            "# comment\n{}\n\n{}\n{}\n",
            key_line(&[1; 32]).as_str(),
            key_line(&[2; 32]).as_str(),
            key_line(&[1; 32]).as_str()
        );
        assert_eq!(detect(&text).unwrap(), Format::KeyLines);
        let (data, format) = read_any(&text, &options(None, Some(Network::Mainnet))).unwrap();
        assert_eq!(format, Format::KeyLines);
        assert_eq!(data.imported.iter().map(|k| k.seed).collect::<Vec<_>>(), vec![[1; 32], [2; 32]]);
        let bad = format!("{}\n{}\n", key_line(&[1; 32]).as_str(), "02".repeat(32));
        assert!(
            matches!(read_any(&bad, &options(None, Some(Network::Mainnet))), Err(KeystoreError::Format(e)) if e.contains("line 2"))
        );
        assert!(matches!(read_any(&text, &options(None, None)), Err(KeystoreError::Network(_))));
        assert!(detect("hello\n").is_err());
    }

    // The command-line wallet's encrypted file, written as nb-wallet wrote it, opens with its password only.
    #[test]
    fn cli_encrypted() {
        use chacha20poly1305::aead::{Aead, KeyInit, Payload};
        use chacha20poly1305::{XChaCha20Poly1305, XNonce};
        let plain = format!("# NeuralBlock wallet\n{}\n", key_line(&[7; 32]).as_str());
        let (salt, nonce) = ([4u8; 16], [5u8; 24]);
        let key = derive_key(b"pw", &salt, KdfParams::DEFAULT).unwrap();
        let aad = [CLI_MAGIC.as_bytes(), &salt[..], &nonce[..]].concat();
        let data = XChaCha20Poly1305::new(&(*key).into())
            .encrypt(&XNonce::from(nonce), Payload { msg: plain.as_bytes(), aad: &aad })
            .unwrap();
        let file = format!(
            "# NeuralBlock wallet, encrypted with a password\n{CLI_MAGIC}\nsalt {}\nnonce {}\ndata {}\n",
            to_hex(&salt),
            to_hex(&nonce),
            to_hex(&data)
        );
        assert_eq!(detect(&file).unwrap(), Format::CliEncrypted);
        let (wallet, _) = read_any(&file, &options(Some("pw"), Some(Network::Testnet))).unwrap();
        assert_eq!(wallet.imported[0].seed, [7; 32]);
        assert_eq!(read_any(&file, &options(Some("px"), Some(Network::Testnet))).err(), Some(KeystoreError::Password));
        assert_eq!(read_any(&file, &options(None, Some(Network::Testnet))).err(), Some(KeystoreError::PasswordNeeded));
    }

    /// A web vault as the web wallet writes it (`JSON.stringify(vault, null, 2)`), sealed with test KDF costs.
    fn web_file(name: Option<&str>, seeds: &[[u8; 32]]) -> String {
        let network = Network::Testnet;
        let addresses: Vec<String> = seeds.iter().map(|s| key_address(s, network).1).collect();
        let salt = [6u8; 16];
        let iv = [8u8; 12];
        let (salt64, iv64) = (to_base64(&salt), to_base64(&iv));
        let id = "0123abcd-0000-4000-8000-0123456789ab";
        let list = addresses.iter().map(|a| js(a)).collect::<Vec<_>>().join(",");
        let name_member = name.map(|n| format!(",\"walletName\":{}", js(n))).unwrap_or_default();
        let kdf = format!(
            "{{\"name\":\"argon2id\",\"salt\":{},\"memoryKiB\":1024,\"iterations\":1,\"parallelism\":1}}",
            js(&salt64)
        );
        let cipher = format!("{{\"name\":\"AES-256-GCM\",\"iv\":{}}}", js(&iv64));
        let meta = format!(
            "{{\"schema\":\"{WEB_VAULT_SCHEMA}\",\"version\":1,\"walletId\":\"{id}\"{name_member},\"network\":\"testnet\",\"addresses\":[{list}],\"createdAt\":\"{CREATED}\",\"kdf\":{kdf},\"cipher\":{cipher}}}"
        );
        let seeds_json = seeds.iter().map(|s| js(&to_hex(s))).collect::<Vec<_>>().join(",");
        let material = format!(
            "{{\"schema\":\"{WEB_MATERIAL_SCHEMA}\",\"version\":1,\"walletId\":\"{id}\",\"network\":\"testnet\",\"createdAt\":\"{CREATED}\",\"seeds\":[{seeds_json}]}}"
        );
        let key = derive_key(b"web password", &salt, KdfParams::TEST).unwrap();
        let sealed = gcm_seal(&key, &iv, meta.as_bytes(), material.as_bytes());
        // The file: the same members, pretty-printed, plus the ciphertext.
        let file = format!("{},\n  \"ciphertext\": {}\n}}\n", &meta[..meta.len() - 1], js(&to_base64(&sealed)));
        file.replacen("{\"schema\"", "{\n  \"schema\"", 1)
    }

    #[test]
    fn web_vault_migrates() {
        let file = web_file(Some("Daily"), &[[1; 32], [2; 32]]);
        assert_eq!(detect(&file).unwrap(), Format::WebVault);
        let (data, _) = read_any(&file, &options(Some("web password"), None)).unwrap();
        assert_eq!((data.name.as_str(), data.network, data.created.as_str()), ("Daily", Network::Testnet, CREATED));
        assert_eq!(data.id, "0123abcd-0000-4000-8000-0123456789ab");
        assert_eq!(data.imported.iter().map(|k| k.seed).collect::<Vec<_>>(), vec![[1; 32], [2; 32]]);
        assert!(read_any(&web_file(None, &[[3; 32]]), &options(Some("web password"), None)).is_ok());
        assert_eq!(read_any(&file, &options(Some("nope"), None)).err(), Some(KeystoreError::Password));
        assert!(matches!(
            read_any(&file, &options(Some("web password"), Some(Network::Mainnet))),
            Err(KeystoreError::Network(_))
        ));
        // A changed public member (an address swapped for another key's) fails authentication.
        let other = key_address(&[9; 32], Network::Testnet).1;
        let swapped = file.replace(&key_address(&[2; 32], Network::Testnet).1, &other);
        assert_eq!(read_any(&swapped, &options(Some("web password"), None)).err(), Some(KeystoreError::Password));
        // An unknown member is refused before any decryption.
        let extra = file.replacen("\"version\":1", "\"version\":1,\"labels\":{}", 1);
        assert!(matches!(read_any(&extra, &options(Some("web password"), None)), Err(KeystoreError::Format(_))));
    }

    #[test]
    fn treasury_vault_migrates() {
        let seed = [12u8; 32];
        let key = MlDsa65Key::from_seed(seed);
        let salt = [13u8; 16];
        let iv = [14u8; 12];
        let mut header = std::collections::BTreeMap::new();
        let s = |t: &str| Value::String(t.to_string());
        header.insert("version".to_string(), Value::Number(1));
        header.insert("kind".to_string(), s(TREASURY_KIND));
        header.insert("label".to_string(), s("Council seat 2"));
        header.insert("publicKeyHash".to_string(), s(&to_hex(&key.lock_data())));
        header.insert("publicKey".to_string(), s(&to_hex(key.public_key())));
        header.insert("createdAt".to_string(), s(CREATED));
        let mut kdf = std::collections::BTreeMap::new();
        kdf.insert("name".to_string(), s("argon2id"));
        kdf.insert("salt".to_string(), s(&to_hex(&salt)));
        kdf.insert("memoryKiB".to_string(), Value::Number(1024));
        kdf.insert("iterations".to_string(), Value::Number(1));
        kdf.insert("parallelism".to_string(), Value::Number(1));
        header.insert("kdf".to_string(), Value::Object(kdf));
        let aad = Value::Object(header.clone()).to_string();
        let k = derive_key(b"treasury pw", &salt, KdfParams::TEST).unwrap();
        let sealed =
            gcm_seal(&k, &iv, aad.as_bytes(), format!("{{\"seed\":\"{}\",\"v\":1}}", to_hex(&seed)).as_bytes());
        let mut cipher = std::collections::BTreeMap::new();
        cipher.insert("name".to_string(), s("aes-256-gcm"));
        cipher.insert("iv".to_string(), s(&to_hex(&iv)));
        cipher.insert("ciphertext".to_string(), s(&to_hex(&sealed)));
        header.insert("cipher".to_string(), Value::Object(cipher));
        let file = Value::Object(header).to_string();
        assert_eq!(detect(&file).unwrap(), Format::TreasuryVault);
        let (data, _) = read_any(&file, &options(Some("treasury pw"), Some(Network::Mainnet))).unwrap();
        assert_eq!(data.imported[0].seed, seed);
        assert_eq!((data.imported[0].label.as_str(), data.name.as_str()), ("Council seat 2", "Council seat 2"));
        assert!(matches!(read_any(&file, &options(Some("treasury pw"), None)), Err(KeystoreError::Network(_))));
        let relabelled = file.replace("Council seat 2", "Council seat 3");
        assert_eq!(
            read_any(&relabelled, &options(Some("treasury pw"), Some(Network::Mainnet))).err(),
            Some(KeystoreError::Password)
        );
    }
}
