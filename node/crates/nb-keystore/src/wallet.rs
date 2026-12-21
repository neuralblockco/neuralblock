//! The wallet itself, as the encrypted payload of a `.neuwallet` v1 file holds it (the protocol rules): name,
//! network, creation time and birth height, the master secret of a phrase wallet, imported seeds, the next derivation
//! indexes, labels and the address book, multisig descriptors and pending payments, and settings.
//!
//! The payload is canonical JSON (nb-json: sorted keys, no whitespace, integers only). Reading is strict: a member
//! that is missing, unknown or out of range is an error, so a file this version does not fully understand is refused
//! instead of being rewritten without the parts it did not know.

use std::collections::BTreeMap;

use nb_json::Value;
use nb_tx::address::decode_address;
use nb_tx::tx::{MLDSA65_PK_BYTES, multisig_lock_data};
use zeroize::{Zeroize, Zeroizing};

use crate::KeystoreError;
use crate::derive::{ACCOUNT, CHAIN_CHANGE, CHAIN_RECEIVE, MAX_INDEX, Network, derive_seed, master_secret};
use crate::hex::{from_hex, from_hex_array, to_hex};
use crate::phrase::{entropy_from_phrase, phrase_from_entropy};

/// The payload's own format number (`"format"`); a later payload format changes it together with the file version.
pub const PAYLOAD_FORMAT: i64 = 1;
/// The derivation scheme a phrase wallet records (`hd.scheme`).
pub const HD_SCHEME: &str = "nb-bip39-blake3-v1";
/// Limits of the payload (the protocol rules).
pub const MAX_NAME_CHARS: usize = 200;
pub const MAX_LABEL_CHARS: usize = 200;
pub const MAX_IMPORTED: usize = 10_000;
pub const MAX_ENTRIES: usize = 10_000;
pub const MAX_ATTACHED_BYTES: usize = 4 << 20;
/// Receive and change keys a restored wallet starts with on each chain (the gap a wallet scans past the last used key).
pub const RESTORE_GAP: u32 = 20;

fn format_error(text: impl Into<String>) -> KeystoreError {
    KeystoreError::Format(text.into())
}

/// The master secret of a phrase wallet.
#[derive(Clone)]
pub struct Hd {
    /// The phrase's entropy, kept so the wallet can show the words again; `None` if the file holds the master only.
    pub entropy: Option<[u8; 32]>,
    pub master: [u8; 32],
    /// Whether a passphrase went into the master (the passphrase itself is never stored).
    pub passphrase: bool,
}

impl Drop for Hd {
    fn drop(&mut self) {
        self.entropy.zeroize();
        self.master.zeroize();
    }
}

impl Hd {
    /// The 24 words, when the entropy is kept.
    pub fn phrase(&self) -> Option<Zeroizing<String>> {
        self.entropy.as_ref().map(phrase_from_entropy)
    }
}

/// A seed imported from a key line (`mldsa65:<64 hex>`) or an older wallet file, with its label.
#[derive(Clone)]
pub struct ImportedKey {
    pub seed: [u8; 32],
    pub label: String,
}

impl Drop for ImportedKey {
    fn drop(&mut self) {
        self.seed.zeroize();
    }
}

/// A named text the wallet carries: a multisig descriptor (`nb-multisig 1`) or a pending payment
/// (`nb-multisig-pending 1`), in the command-line wallet's text formats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attached {
    pub name: String,
    pub text: String,
}

/// Where a key of the wallet comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    Receive(u32),
    Change(u32),
    /// Position in `imported`.
    Imported(usize),
}

/// One key of the wallet: its ML-DSA-65 seed and origin.
pub struct KeyEntry {
    pub seed: [u8; 32],
    pub origin: Origin,
}

impl Drop for KeyEntry {
    fn drop(&mut self) {
        self.seed.zeroize();
    }
}

/// The decrypted wallet.
#[derive(Clone)]
pub struct WalletData {
    pub name: String,
    pub network: Network,
    /// RFC 3339 time of creation (as the creating program wrote it).
    pub created: String,
    /// Height of the chain when the wallet was made: no output of its keys is older. `None` when unknown.
    pub birth_height: Option<u32>,
    /// Free identifier (the web wallet's `walletId` survives migration here); may be empty.
    pub id: String,
    pub hd: Option<Hd>,
    /// Keys derived so far on the receive and change chains: indexes `0..next_receive` and `0..next_change`.
    pub next_receive: u32,
    pub next_change: u32,
    pub imported: Vec<ImportedKey>,
    /// Labels of the wallet's own addresses, by address.
    pub labels: BTreeMap<String, String>,
    /// Other people's addresses, by address, with a name.
    pub address_book: BTreeMap<String, String>,
    pub multisig: Vec<Attached>,
    pub pending: Vec<Attached>,
    /// Program settings, by key (`[a-z0-9_.-]`, at most 64 characters).
    pub settings: BTreeMap<String, String>,
    /// Data of other programs, by name: any JSON value (integers only, as nb-json reads it), kept and written back
    /// unchanged by every program, including those that do not use it.
    pub extra: BTreeMap<String, Value>,
}

impl WalletData {
    /// A wallet with no keys.
    pub fn empty(network: Network, name: &str, created: &str) -> WalletData {
        WalletData {
            name: name.to_string(),
            network,
            created: created.to_string(),
            birth_height: None,
            id: String::new(),
            hd: None,
            next_receive: 0,
            next_change: 0,
            imported: Vec::new(),
            labels: BTreeMap::new(),
            address_book: BTreeMap::new(),
            multisig: Vec::new(),
            pending: Vec::new(),
            settings: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }

    /// A phrase wallet: the master of `phrase` and `passphrase` (UTF-8 of its NFKC form, empty for none), with
    /// `receive` and `change` keys derived (1 and 0 for a new wallet, `RESTORE_GAP` each for a restored one).
    pub fn from_phrase(
        phrase: &str,
        passphrase: &[u8],
        network: Network,
        name: &str,
        created: &str,
        receive: u32,
        change: u32,
    ) -> Result<WalletData, KeystoreError> {
        let entropy = entropy_from_phrase(phrase).map_err(KeystoreError::Phrase)?;
        let master = master_secret(&entropy, passphrase)?;
        let mut data = WalletData::empty(network, name, created);
        data.hd = Some(Hd { entropy: Some(*entropy), master: *master, passphrase: !passphrase.is_empty() });
        data.next_receive = receive;
        data.next_change = change;
        data.validate()?;
        Ok(data)
    }

    /// The wallet's keys in order: receive `0..next_receive`, change `0..next_change`, then the imported seeds. The
    /// first key is the default one (the CLI's `address`, `lock`, `public-key`). An imported seed equal to a derived
    /// one is listed once, as derived.
    pub fn keys(&self) -> Vec<KeyEntry> {
        let mut out = Vec::new();
        if let Some(hd) = &self.hd {
            for index in 0..self.next_receive {
                out.push(KeyEntry {
                    seed: *derive_seed(&hd.master, self.network, ACCOUNT, CHAIN_RECEIVE, index),
                    origin: Origin::Receive(index),
                });
            }
            for index in 0..self.next_change {
                out.push(KeyEntry {
                    seed: *derive_seed(&hd.master, self.network, ACCOUNT, CHAIN_CHANGE, index),
                    origin: Origin::Change(index),
                });
            }
        }
        for (i, key) in self.imported.iter().enumerate() {
            if !out.iter().any(|k| k.seed == key.seed) {
                out.push(KeyEntry { seed: key.seed, origin: Origin::Imported(i) });
            }
        }
        out
    }

    /// Adds an imported seed; false if the wallet already has it (imported or derived).
    pub fn import(&mut self, seed: [u8; 32], label: &str) -> Result<bool, KeystoreError> {
        if self.keys().iter().any(|k| k.seed == seed) {
            return Ok(false);
        }
        if self.imported.len() >= MAX_IMPORTED {
            return Err(format_error(format!("a wallet holds at most {MAX_IMPORTED} imported keys")));
        }
        check_text(label, MAX_LABEL_CHARS, "a label", false)?;
        self.imported.push(ImportedKey { seed, label: label.to_string() });
        Ok(true)
    }

    /// Derives the next key of `chain` (receive or change) and returns its seed.
    pub fn derive_next(&mut self, chain: u32) -> Result<Zeroizing<[u8; 32]>, KeystoreError> {
        let hd =
            self.hd.as_ref().ok_or_else(|| format_error("this wallet has no recovery phrase to derive keys from"))?;
        let next = match chain {
            CHAIN_RECEIVE => &mut self.next_receive,
            CHAIN_CHANGE => &mut self.next_change,
            _ => return Err(format_error(format!("chain {chain} is reserved"))),
        };
        if *next >= MAX_INDEX {
            return Err(format_error(format!("at most {MAX_INDEX} keys per chain")));
        }
        let seed = derive_seed(&hd.master, self.network, ACCOUNT, chain, *next);
        *next += 1;
        Ok(seed)
    }

    /// Checks every rule of the payload (the same checks as reading it).
    pub fn validate(&self) -> Result<(), KeystoreError> {
        check_text(&self.name, MAX_NAME_CHARS, "the wallet name", false)?;
        check_token(&self.created, 64, "the creation time")?;
        check_token(&self.id, 64, "the wallet id")?;
        if let Some(hd) = &self.hd {
            if let Some(entropy) = &hd.entropy
                && !hd.passphrase
                && *master_secret(entropy, b"")? != hd.master
            {
                return Err(format_error("the master secret does not match the phrase"));
            }
        } else if self.next_receive != 0 || self.next_change != 0 {
            return Err(format_error("a wallet without a recovery phrase has no derived keys"));
        }
        if self.next_receive > MAX_INDEX || self.next_change > MAX_INDEX {
            return Err(format_error(format!("at most {MAX_INDEX} keys per chain")));
        }
        if self.imported.len() > MAX_IMPORTED {
            return Err(format_error(format!("at most {MAX_IMPORTED} imported keys")));
        }
        for (i, key) in self.imported.iter().enumerate() {
            check_text(&key.label, MAX_LABEL_CHARS, "a label", false)?;
            if self.imported[..i].iter().any(|k| k.seed == key.seed) {
                return Err(format_error("an imported key appears twice"));
            }
        }
        for (what, map) in [("labels", &self.labels), ("address_book", &self.address_book)] {
            if map.len() > MAX_ENTRIES {
                return Err(format_error(format!("at most {MAX_ENTRIES} entries in {what}")));
            }
            for (address, text) in map {
                decode_address(self.network.prefix(), address).map_err(|e| {
                    format_error(format!("{what}: {address} is not a {} address: {e}", self.network.name()))
                })?;
                check_text(text, MAX_LABEL_CHARS, what, false)?;
            }
        }
        for (what, list, check) in [
            ("multisig", &self.multisig, check_descriptor as fn(&str) -> Result<(), KeystoreError>),
            ("pending", &self.pending, check_pending),
        ] {
            if list.len() > MAX_ENTRIES {
                return Err(format_error(format!("at most {MAX_ENTRIES} entries in {what}")));
            }
            for item in list.iter() {
                check_text(&item.name, MAX_LABEL_CHARS, what, false)?;
                if item.text.len() > MAX_ATTACHED_BYTES {
                    return Err(format_error(format!(
                        "{what}: {} is larger than {MAX_ATTACHED_BYTES} bytes",
                        item.name
                    )));
                }
                check(&item.text).map_err(|e| format_error(format!("{what} {}: {e}", item.name)))?;
            }
        }
        if self.settings.len() > MAX_ENTRIES {
            return Err(format_error(format!("at most {MAX_ENTRIES} settings")));
        }
        for key in self.extra.keys() {
            if key.is_empty() || key.len() > 64 || key.chars().any(char::is_control) {
                return Err(format_error(format!("extra name {key:?}: 1 to 64 bytes, no control characters")));
            }
        }
        for (key, value) in &self.settings {
            if key.is_empty()
                || key.len() > 64
                || !key.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_.-".contains(&b))
            {
                return Err(format_error(format!("setting name {key:?}: [a-z0-9_.-], 1 to 64 characters")));
            }
            check_text(value, 1_000, "a setting", false)?;
        }
        Ok(())
    }

    /// The payload as canonical JSON (the protocol rules). The text holds the secrets: it is wiped when dropped.
    pub fn to_json(&self) -> Result<Zeroizing<String>, KeystoreError> {
        self.validate()?;
        let s = |t: &str| Value::String(t.to_string());
        let obj =
            |pairs: Vec<(&str, Value)>| Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
        let map = |m: &BTreeMap<String, String>| Value::Object(m.iter().map(|(k, v)| (k.clone(), s(v))).collect());
        let attached = |list: &[Attached], field: &str| {
            Value::Array(
                list.iter().map(|a| obj(vec![("name", s(&a.name)), (field, s(&a.text))])).collect::<Vec<Value>>(),
            )
        };
        let hd = match &self.hd {
            None => Value::Null,
            Some(hd) => obj(vec![
                ("scheme", s(HD_SCHEME)),
                ("entropy", hd.entropy.as_ref().map_or(Value::Null, |e| s(&to_hex(e)))),
                ("master", s(&to_hex(&hd.master))),
                ("passphrase", Value::Bool(hd.passphrase)),
            ]),
        };
        let mut value = Wiped(obj(vec![
            ("format", Value::Number(PAYLOAD_FORMAT)),
            (
                "wallet",
                obj(vec![
                    ("name", s(&self.name)),
                    ("network", s(self.network.name())),
                    ("created", s(&self.created)),
                    ("birth_height", self.birth_height.map_or(Value::Null, |h| Value::Number(h as i64))),
                    ("id", s(&self.id)),
                ]),
            ),
            ("hd", hd),
            (
                "next",
                obj(vec![
                    ("receive", Value::Number(self.next_receive as i64)),
                    ("change", Value::Number(self.next_change as i64)),
                ]),
            ),
            (
                "imported",
                Value::Array(
                    self.imported
                        .iter()
                        .map(|k| obj(vec![("seed", s(&to_hex(&k.seed))), ("label", s(&k.label))]))
                        .collect(),
                ),
            ),
            ("labels", map(&self.labels)),
            ("address_book", map(&self.address_book)),
            ("multisig", attached(&self.multisig, "descriptor")),
            ("pending", attached(&self.pending, "pending")),
            ("settings", map(&self.settings)),
            ("extra", Value::Object(self.extra.clone())),
        ]));
        let text = Zeroizing::new(value.0.to_string());
        wipe(&mut value.0);
        Ok(text)
    }

    /// Reads a payload. Every member must be present and known; see `validate` for the other rules.
    pub fn from_json(text: &str) -> Result<WalletData, KeystoreError> {
        let parsed = Wiped(nb_json::parse(text).map_err(|e| format_error(format!("the payload is not JSON: {e}")))?);
        let top = members(
            &parsed.0,
            "the payload",
            &[
                "format",
                "wallet",
                "hd",
                "next",
                "imported",
                "labels",
                "address_book",
                "multisig",
                "pending",
                "settings",
                "extra",
            ],
        )?;
        if top["format"].as_i64() != Some(PAYLOAD_FORMAT) {
            return Err(KeystoreError::Format(format!(
                "payload format {} (this program reads format {PAYLOAD_FORMAT})",
                top["format"]
            )));
        }
        let w = members(&top["wallet"], "wallet", &["name", "network", "created", "birth_height", "id"])?;
        let network = Network::from_name(string(&w["network"], "wallet.network")?)
            .ok_or_else(|| format_error("wallet.network is not mainnet, testnet or regtest"))?;
        let mut data =
            WalletData::empty(network, string(&w["name"], "wallet.name")?, string(&w["created"], "wallet.created")?);
        data.id = string(&w["id"], "wallet.id")?.to_string();
        data.birth_height = match &w["birth_height"] {
            Value::Null => None,
            v => Some(number(v, "wallet.birth_height", u32::MAX)?),
        };
        data.hd = match &top["hd"] {
            Value::Null => None,
            v => {
                let hd = members(v, "hd", &["scheme", "entropy", "master", "passphrase"])?;
                if string(&hd["scheme"], "hd.scheme")? != HD_SCHEME {
                    return Err(format_error(format!("hd.scheme is not {HD_SCHEME}")));
                }
                let entropy = match &hd["entropy"] {
                    Value::Null => None,
                    e => Some(secret(e, "hd.entropy")?),
                };
                Some(Hd {
                    entropy,
                    master: secret(&hd["master"], "hd.master")?,
                    passphrase: hd["passphrase"]
                        .as_bool()
                        .ok_or_else(|| format_error("hd.passphrase is not a boolean"))?,
                })
            }
        };
        let next = members(&top["next"], "next", &["receive", "change"])?;
        data.next_receive = number(&next["receive"], "next.receive", MAX_INDEX)?;
        data.next_change = number(&next["change"], "next.change", MAX_INDEX)?;
        for item in array(&top["imported"], "imported")? {
            let k = members(item, "an imported key", &["seed", "label"])?;
            data.imported.push(ImportedKey {
                seed: secret(&k["seed"], "imported.seed")?,
                label: string(&k["label"], "imported.label")?.to_string(),
            });
        }
        data.labels = string_map(&top["labels"], "labels")?;
        data.address_book = string_map(&top["address_book"], "address_book")?;
        data.settings = string_map(&top["settings"], "settings")?;
        data.extra = top["extra"].as_object().ok_or_else(|| format_error("extra is not an object"))?.clone();
        for (field, list, out) in
            [("descriptor", "multisig", &mut data.multisig), ("pending", "pending", &mut data.pending)]
        {
            for item in array(&top[list], list)? {
                let a = members(item, list, &["name", field])?;
                out.push(Attached {
                    name: string(&a["name"], list)?.to_string(),
                    text: string(&a[field], list)?.to_string(),
                });
            }
        }
        data.validate()?;
        Ok(data)
    }
}

/// A parsed JSON value whose strings are wiped when it is dropped (payloads hold secrets as hex strings).
struct Wiped(Value);

impl Drop for Wiped {
    fn drop(&mut self) {
        wipe(&mut self.0);
    }
}

/// Overwrites every string of `value` (and object keys are left: they are member names and addresses).
pub(crate) fn wipe(value: &mut Value) {
    match value {
        Value::String(s) => s.zeroize(),
        Value::Array(items) => items.iter_mut().for_each(wipe),
        Value::Object(map) => map.values_mut().for_each(wipe),
        _ => {}
    }
}

/// The members of an object, which must be exactly `names`.
pub(crate) fn members<'a>(
    value: &'a Value,
    what: &str,
    names: &[&str],
) -> Result<&'a BTreeMap<String, Value>, KeystoreError> {
    let map = value.as_object().ok_or_else(|| format_error(format!("{what} is not an object")))?;
    if let Some(unknown) = map.keys().find(|k| !names.contains(&k.as_str())) {
        return Err(format_error(format!("{what} has a member this program does not know: {unknown:?}")));
    }
    if let Some(missing) = names.iter().find(|n| !map.contains_key(**n)) {
        return Err(format_error(format!("{what} has no {missing:?}")));
    }
    Ok(map)
}

pub(crate) fn string<'a>(value: &'a Value, what: &str) -> Result<&'a str, KeystoreError> {
    value.as_str().ok_or_else(|| format_error(format!("{what} is not a string")))
}

pub(crate) fn number(value: &Value, what: &str, max: u32) -> Result<u32, KeystoreError> {
    value
        .as_i64()
        .filter(|n| (0..=max as i64).contains(n))
        .map(|n| n as u32)
        .ok_or_else(|| format_error(format!("{what} is not an integer from 0 to {max}")))
}

fn array<'a>(value: &'a Value, what: &str) -> Result<&'a [Value], KeystoreError> {
    value.as_array().ok_or_else(|| format_error(format!("{what} is not an array")))
}

fn secret(value: &Value, what: &str) -> Result<[u8; 32], KeystoreError> {
    from_hex_array::<32>(string(value, what)?).ok_or_else(|| format_error(format!("{what} is not 64 lowercase hex")))
}

fn string_map(value: &Value, what: &str) -> Result<BTreeMap<String, String>, KeystoreError> {
    let map = value.as_object().ok_or_else(|| format_error(format!("{what} is not an object")))?;
    map.iter().map(|(k, v)| Ok((k.clone(), string(v, what)?.to_string()))).collect()
}

/// Text a person reads: at most `max` characters, no control characters (line breaks only when `multiline`).
pub(crate) fn check_text(text: &str, max: usize, what: &str, multiline: bool) -> Result<(), KeystoreError> {
    if text.chars().count() > max {
        return Err(format_error(format!("{what} is longer than {max} characters")));
    }
    if text.chars().any(|c| c.is_control() && !(multiline && c == '\n')) {
        return Err(format_error(format!("{what} has a control character")));
    }
    Ok(())
}

/// A short printable-ASCII token (times, ids).
fn check_token(text: &str, max: usize, what: &str) -> Result<(), KeystoreError> {
    if text.len() > max || !text.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(format_error(format!("{what} is not printable ASCII of at most {max} characters")));
    }
    Ok(())
}

/// The meaningful lines of a text format: trimmed, without blank lines and `#` comments.
fn lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#'))
}

/// A multisig descriptor in the CLI's format: `nb-multisig 1`, `m <m>`, then `key <public key hex>` lines, with keys
/// and threshold the chain accepts.
pub fn check_descriptor(text: &str) -> Result<(), KeystoreError> {
    check_text(text, MAX_ATTACHED_BYTES, "a descriptor", true)?;
    let mut it = lines(text);
    if it.next() != Some("nb-multisig 1") {
        return Err(format_error("a descriptor starts with nb-multisig 1"));
    }
    let (mut m, mut keys) = (None, Vec::new());
    for line in it {
        match line.split_once(' ') {
            Some(("m", v)) if m.is_none() => m = v.parse::<u8>().ok(),
            Some(("key", v)) => {
                let key: [u8; MLDSA65_PK_BYTES] = from_hex(v)
                    .and_then(|b| b.as_slice().try_into().ok())
                    .ok_or_else(|| format_error("a descriptor key is 1,952 bytes of lowercase hex"))?;
                keys.push(key);
            }
            _ => return Err(format_error(format!("a descriptor line this program does not know: {line:.40}"))),
        }
    }
    let m = m.ok_or_else(|| format_error("a descriptor needs one m line"))?;
    multisig_lock_data(m, &keys).map(|_| ()).ok_or_else(|| format_error("the descriptor's m or keys are out of range"))
}

/// A pending payment in the CLI's format: it starts with `nb-multisig-pending 1` (the CLI checks the rest when it
/// signs or sends it).
pub fn check_pending(text: &str) -> Result<(), KeystoreError> {
    check_text(text, MAX_ATTACHED_BYTES, "a pending payment", true)?;
    if lines(text).next() != Some("nb-multisig-pending 1") {
        return Err(format_error("a pending payment starts with nb-multisig-pending 1"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::derive::key_address;

    const PHRASE: &str = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon art";

    fn sample() -> WalletData {
        let mut data =
            WalletData::from_phrase(PHRASE, b"", Network::Testnet, "Savings", "2026-12-15T10:00:00Z", 2, 1).unwrap();
        data.birth_height = Some(1234);
        data.id = "0f1e2d3c".into();
        data.import([5u8; 32], "old miner key").unwrap();
        let first = key_address(&data.keys()[0].seed, Network::Testnet).1;
        data.labels.insert(first, "donations \u{1f4e6}".into());
        let other = key_address(&[6u8; 32], Network::Testnet).1;
        data.address_book.insert(other, "Alice".into());
        data.settings.insert("rpc".into(), "http://127.0.0.1:17352".into());
        let mut ui = BTreeMap::new();
        ui.insert("theme".to_string(), Value::String("dark".into()));
        ui.insert("columns".to_string(), Value::Array(vec![Value::Number(1), Value::Bool(true), Value::Null]));
        data.extra.insert("web.ui".into(), Value::Object(ui));
        data
    }

    // The payload reads back to the same payload, with the keys in order: receive, change, imported.
    #[test]
    fn the_payload_round_trips() {
        let data = sample();
        let json = data.to_json().unwrap();
        let back = WalletData::from_json(&json).unwrap();
        assert_eq!(*back.to_json().unwrap(), *json);
        let origins: Vec<Origin> = back.keys().iter().map(|k| k.origin).collect();
        assert_eq!(origins, [Origin::Receive(0), Origin::Receive(1), Origin::Change(0), Origin::Imported(0)]);
        assert_eq!(back.hd.as_ref().unwrap().phrase().unwrap().as_str(), PHRASE);
        assert!(json.starts_with("{\"address_book\":"), "canonical: sorted keys");
    }

    // Unknown members, a missing member, a wrong format number, a bad address label and a mismatched master are refused.
    #[test]
    fn strict_reading() {
        let json = sample().to_json().unwrap();
        let with = |from: &str, to: &str| WalletData::from_json(&json.replacen(from, to, 1));
        assert!(with("\"format\":1", "\"format\":1,\"unknown\":1").is_err());
        assert!(with("\"format\":1", "\"format\":2").is_err());
        assert!(with("\"birth_height\":1234,", "").is_err());
        assert!(with("\"label\":\"old miner key\"", "\"label\":\"old miner key\",\"x\":0").is_err());
        assert!(with("\"Alice\"", "\"Alice\\u0007\"").is_err(), "a control character");
        let master = to_hex(&sample().hd.unwrap().master);
        assert!(with(&master, &"00".repeat(32)).is_err(), "the master must match the phrase");
        let mut data = sample();
        data.labels.insert("neu1notanaddress".into(), "x".into());
        assert!(data.to_json().is_err());
    }

    // Deriving the next receive key adds it to the key list; importing a key the wallet has is a no-op.
    #[test]
    fn derive_next_and_import() {
        let mut data = sample();
        let seed = data.derive_next(CHAIN_RECEIVE).unwrap();
        assert_eq!(data.next_receive, 3);
        assert!(data.keys().iter().any(|k| k.seed == *seed && k.origin == Origin::Receive(2)));
        assert!(!data.import(*seed, "").unwrap());
        assert!(!data.import([5u8; 32], "").unwrap());
        assert!(data.import([7u8; 32], "").unwrap());
        assert!(data.derive_next(2).is_err());
    }
}
