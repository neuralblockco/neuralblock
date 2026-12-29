//! The wallet file and the recovery phrase (`nb-keystore`, the protocol rules) for the web and desktop wallets: the
//! same code the command-line wallet runs, so a `.neuwallet` file opens in every wallet program.
//!
//! Passwords and passphrases arrive as the UTF-8 bytes of their NFKC form (the TypeScript wrapper normalises them).
//! Entropy, salts and nonces come from the caller (`crypto.getRandomValues`). Outputs that hold secrets (payloads,
//! seeds, phrases) are wiped from the module's memory by the next call or by `nb_out_wipe`.

use nb_json::Value;
use nb_keystore::container::{self, KdfParams, KdfPolicy, NONCE_BYTES, SALT_BYTES};
use nb_keystore::legacy::{self, ReadOptions};
use nb_keystore::wallet::Origin;
use nb_keystore::{Network, WalletData, derive_seed, entropy_from_phrase, master_secret, phrase_from_entropy};

use super::{arr32, bytes, finish, text};

/// Bytes of the sealing parameters of `wallet_seal`: salt (16) | nonce (24) | memory KiB (LE32) | passes (LE32) |
/// lanes (LE32) | flags (1: bit 0 allows the test KDF costs).
pub const SEAL_PARAMS: usize = SALT_BYTES + NONCE_BYTES + 13;
/// Bytes of one key record of `wallet_keys`: seed (32) | lock data (32) | origin (1: 0 receive, 1 change, 2 imported)
/// | index (LE32: the derivation index, or the place among the imported keys).
pub const KEY_RECORD: usize = 69;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn policy(allow_test: bool) -> KdfPolicy {
    if allow_test { KdfPolicy::AllowTest } else { KdfPolicy::Production }
}

fn network_of(name: &str) -> Result<Network, String> {
    Network::from_name(name).ok_or_else(|| format!("unknown network {name:?} (mainnet, testnet or regtest)"))
}

/// The 24 words of 32 bytes of entropy.
pub fn phrase_new(entropy: &[u8]) -> Result<Vec<u8>, String> {
    Ok(phrase_from_entropy(&arr32(entropy, "the entropy")?).as_bytes().to_vec())
}

/// The entropy of a phrase (32 bytes), after checking its words and checksum.
pub fn phrase_check(phrase: &str) -> Result<Vec<u8>, String> {
    Ok(entropy_from_phrase(phrase).map_err(err)?.to_vec())
}

/// The master secret of a phrase and a passphrase (empty for none).
pub fn phrase_master(phrase: &str, passphrase: &[u8]) -> Result<Vec<u8>, String> {
    let entropy = entropy_from_phrase(phrase).map_err(err)?;
    Ok(master_secret(&entropy, passphrase).map_err(err)?.to_vec())
}

/// The ML-DSA-65 seed of key `index` on `chain` of `account` for the network with code `network` (0, 1, 2).
pub fn seed_of(master: &[u8], network: u32, account: u32, chain: u32, index: u32) -> Result<Vec<u8>, String> {
    let network = Network::ALL.into_iter().find(|n| n.code() == network).ok_or("the network code is 0, 1 or 2")?;
    Ok(derive_seed(&arr32(master, "the master secret")?, network, account, chain, index).to_vec())
}

/// A new phrase wallet's payload. `options` is a JSON object: `network`, `name`, `created` (strings), `receive` and
/// `change` (key counts: 1 and 0 for a new wallet, 20 and 20 for a restored one).
pub fn wallet_from_phrase(phrase: &str, passphrase: &[u8], options: &str) -> Result<Vec<u8>, String> {
    let o = nb_json::parse(options).map_err(err)?;
    let s = |k: &str| o.get(k).and_then(Value::as_str).ok_or_else(|| format!("options.{k} is missing"));
    let n = |k: &str| {
        o.get(k)
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("options.{k} is missing"))
    };
    let data = WalletData::from_phrase(
        phrase,
        passphrase,
        network_of(s("network")?)?,
        s("name")?,
        s("created")?,
        n("receive")?,
        n("change")?,
    )
    .map_err(err)?;
    Ok(data.to_json().map_err(err)?.as_bytes().to_vec())
}

/// Checks a payload and returns it in canonical form.
pub fn wallet_check(payload: &str) -> Result<Vec<u8>, String> {
    Ok(WalletData::from_json(payload).map_err(err)?.to_json().map_err(err)?.as_bytes().to_vec())
}

/// Seals a payload into a v1 file (`SEAL_PARAMS` bytes of parameters).
pub fn wallet_seal(payload: &str, password: &[u8], params: &[u8]) -> Result<Vec<u8>, String> {
    if params.len() != SEAL_PARAMS {
        return Err(format!("the sealing parameters are {SEAL_PARAMS} bytes"));
    }
    let salt: [u8; SALT_BYTES] = params[..SALT_BYTES].try_into().expect("16 bytes");
    let nonce: [u8; NONCE_BYTES] = params[SALT_BYTES..SALT_BYTES + NONCE_BYTES].try_into().expect("24 bytes");
    let le = |at: usize| u32::from_le_bytes(params[at..at + 4].try_into().expect("4 bytes"));
    let at = SALT_BYTES + NONCE_BYTES;
    let kdf = KdfParams { memory_kib: le(at), passes: le(at + 4), lanes: le(at + 8) };
    let data = WalletData::from_json(payload).map_err(err)?;
    let file = container::seal(&data, password, kdf, salt, nonce, policy(params[at + 12] & 1 == 1)).map_err(err)?;
    Ok(file.into_bytes())
}

/// Opens a v1 file and returns its payload (canonical JSON).
pub fn wallet_open(file: &str, password: &[u8], allow_test: bool) -> Result<Vec<u8>, String> {
    let data = container::open(file, password, policy(allow_test)).map_err(err)?;
    Ok(data.to_json().map_err(err)?.as_bytes().to_vec())
}

/// The kind of a wallet file: `neuwallet-v1`, `nb-wallet-encrypted-1`, `key-lines`, `web-vault-1` or
/// `treasury-signer-1`.
pub fn wallet_detect(file: &str) -> Result<Vec<u8>, String> {
    Ok(legacy::detect(file).map_err(err)?.name().as_bytes().to_vec())
}

/// The public header of a v1 file as canonical JSON (network and KDF costs, readable before the password).
pub fn wallet_header(file: &str) -> Result<Vec<u8>, String> {
    let (header, _) = container::read_header(file).map_err(err)?;
    Ok(header.associated_data().into_bytes())
}

/// Reads a wallet file of any known kind and returns `format name` LF `payload` (the v1 wallet). `options` is a JSON
/// object: `password` (boolean: whether `password` is given), `network` (string, or null when the file must name
/// it), `created` (string, recorded for files without a time), `allow_test` (boolean).
pub fn wallet_read(file: &str, password: &[u8], options: &str) -> Result<Vec<u8>, String> {
    let o = nb_json::parse(options).map_err(err)?;
    let network = match o.get("network") {
        None | Some(Value::Null) => None,
        Some(v) => Some(network_of(v.as_str().ok_or("options.network is not a string")?)?),
    };
    let read = ReadOptions {
        password: (o.get("password").and_then(Value::as_bool) == Some(true)).then_some(password),
        network,
        created: o.get("created").and_then(Value::as_str).ok_or("options.created is missing")?,
        policy: policy(o.get("allow_test").and_then(Value::as_bool) == Some(true)),
    };
    let (data, format) = legacy::read_any(file, &read).map_err(err)?;
    let mut out = format.name().as_bytes().to_vec();
    out.push(b'\n');
    out.extend_from_slice(data.to_json().map_err(err)?.as_bytes());
    Ok(out)
}

/// The keys of a payload in wallet order (`KEY_RECORD` bytes each).
pub fn wallet_keys(payload: &str) -> Result<Vec<u8>, String> {
    let data = WalletData::from_json(payload).map_err(err)?;
    let mut out = Vec::new();
    for key in data.keys() {
        let (lock, _) = nb_keystore::key_address(&key.seed, data.network);
        let (origin, index) = match key.origin {
            Origin::Receive(i) => (0u8, i),
            Origin::Change(i) => (1, i),
            Origin::Imported(i) => (2, i as u32),
        };
        out.extend_from_slice(&key.seed);
        out.extend_from_slice(&lock);
        out.push(origin);
        out.extend_from_slice(&index.to_le_bytes());
    }
    Ok(out)
}

// ---- C ABI shims -------------------------------------------------------------------------------------------------

/// `phrase_new`.
///
/// # Safety
/// `e` must point to `el` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_phrase_new(e: *const u8, el: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(phrase_new(unsafe { bytes(e, el) }))
}

/// `phrase_check`.
///
/// # Safety
/// `p` must point to `pl` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_phrase_check(p: *const u8, pl: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(unsafe { text(p, pl) }.and_then(phrase_check))
}

/// `phrase_master`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_phrase_master(p: *const u8, pl: usize, s: *const u8, sl: usize) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (phrase, pass) = unsafe { (text(p, pl), bytes(s, sl)) };
    finish(phrase.and_then(|t| phrase_master(t, pass)))
}

/// `seed_of`.
///
/// # Safety
/// `m` must point to `ml` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_derive_seed(
    m: *const u8,
    ml: usize,
    network: u32,
    account: u32,
    chain: u32,
    index: u32,
) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(seed_of(unsafe { bytes(m, ml) }, network, account, chain, index))
}

/// `wallet_from_phrase`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_wallet_from_phrase(
    p: *const u8,
    pl: usize,
    s: *const u8,
    sl: usize,
    o: *const u8,
    ol: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (phrase, pass, opts) = unsafe { (text(p, pl), bytes(s, sl), text(o, ol)) };
    finish(phrase.and_then(|t| wallet_from_phrase(t, pass, opts?)))
}

/// `wallet_check`.
///
/// # Safety
/// `p` must point to `pl` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_wallet_check(p: *const u8, pl: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(unsafe { text(p, pl) }.and_then(wallet_check))
}

/// `wallet_seal`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_wallet_seal(
    p: *const u8,
    pl: usize,
    w: *const u8,
    wl: usize,
    s: *const u8,
    sl: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (payload, password, params) = unsafe { (text(p, pl), bytes(w, wl), bytes(s, sl)) };
    finish(payload.and_then(|t| wallet_seal(t, password, params)))
}

/// `wallet_open`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_wallet_open(f: *const u8, fl: usize, w: *const u8, wl: usize, allow_test: u32) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (file, password) = unsafe { (text(f, fl), bytes(w, wl)) };
    finish(file.and_then(|t| wallet_open(t, password, allow_test & 1 == 1)))
}

/// `wallet_detect`.
///
/// # Safety
/// `f` must point to `fl` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_wallet_detect(f: *const u8, fl: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(unsafe { text(f, fl) }.and_then(wallet_detect))
}

/// `wallet_header`.
///
/// # Safety
/// `f` must point to `fl` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_wallet_header(f: *const u8, fl: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(unsafe { text(f, fl) }.and_then(wallet_header))
}

/// `wallet_read`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_wallet_read(
    f: *const u8,
    fl: usize,
    w: *const u8,
    wl: usize,
    o: *const u8,
    ol: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (file, password, opts) = unsafe { (text(f, fl), bytes(w, wl), text(o, ol)) };
    finish(file.and_then(|t| wallet_read(t, password, opts?)))
}

/// `wallet_keys`.
///
/// # Safety
/// `p` must point to `pl` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_wallet_keys(p: *const u8, pl: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(unsafe { text(p, pl) }.and_then(wallet_keys))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZERO_PHRASE: &str = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon art";

    fn seal_params(allow_test: bool) -> Vec<u8> {
        let mut p = vec![1u8; SALT_BYTES];
        p.extend_from_slice(&[2u8; NONCE_BYTES]);
        for v in [KdfParams::TEST.memory_kib, KdfParams::TEST.passes, KdfParams::TEST.lanes] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.push(u8::from(allow_test));
        p
    }

    // Phrase, wallet, seal, open, keys: the same payload back, and the first key is receive 0 of the phrase.
    #[test]
    fn a_phrase_wallet_through_the_interface() {
        assert_eq!(phrase_new(&[0u8; 32]).unwrap(), ZERO_PHRASE.as_bytes());
        assert_eq!(phrase_check(ZERO_PHRASE).unwrap(), vec![0u8; 32]);
        assert!(phrase_check("abandon art").is_err());
        let options = r#"{"network":"testnet","name":"Web","created":"2026-12-15T00:00:00Z","receive":2,"change":1}"#;
        let payload = String::from_utf8(wallet_from_phrase(ZERO_PHRASE, b"", options).unwrap()).unwrap();
        assert_eq!(wallet_check(&payload).unwrap(), payload.as_bytes());
        let file = String::from_utf8(wallet_seal(&payload, b"pw", &seal_params(true)).unwrap()).unwrap();
        assert!(wallet_seal(&payload, b"pw", &seal_params(false)).is_err(), "test costs need the flag");
        assert_eq!(wallet_detect(&file).unwrap(), b"neuwallet-v1");
        assert!(String::from_utf8(wallet_header(&file).unwrap()).unwrap().contains("\"network\":\"testnet\""));
        assert_eq!(wallet_open(&file, b"pw", true).unwrap(), payload.as_bytes());
        assert!(wallet_open(&file, b"pw", false).is_err());
        let read =
            wallet_read(&file, b"pw", r#"{"password":true,"network":null,"created":"x","allow_test":true}"#).unwrap();
        assert_eq!(read, [b"neuwallet-v1\n".as_slice(), payload.as_bytes()].concat());
        let keys = wallet_keys(&payload).unwrap();
        assert_eq!(keys.len(), 3 * KEY_RECORD);
        let master = phrase_master(ZERO_PHRASE, b"").unwrap();
        assert_eq!(&keys[..32], seed_of(&master, 1, 0, 0, 0).unwrap().as_slice());
        assert_eq!((keys[64], keys[KEY_RECORD + 64], keys[2 * KEY_RECORD + 64]), (0, 0, 1));
    }
}
