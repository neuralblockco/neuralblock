//! NeuralBlock's wallet core for WebAssembly: keys, addresses, transactions, sighashes, ML-DSA-65 signatures and
//! multisig witnesses, all from `nb-tx`, the same consensus code the node runs. The web wallet, the desktop treasury
//! wallet and the browser extension call these functions, so a wallet never re-implements an encoding, a hash or a
//! signature check in another language.
//!
//! # Interface
//! A plain C ABI with no dependencies (no `wasm-bindgen`), wrapped by a small TypeScript module on the JavaScript side:
//! - `nb_alloc(len)` / `nb_free(ptr, len)` hand out buffers in the module's memory for the arguments;
//! - every operation takes `(ptr, len)` pairs and small integers, and returns a status: 0 on success, 1 on an error;
//! - the output (or the error text, UTF-8) is then read from `nb_out_ptr()` / `nb_out_len()`, valid until the next
//!   call.
//!
//! Randomness never comes from inside the module: key seeds and the hedged-signing randomness `rnd` are arguments, so
//! the caller supplies them from `crypto.getRandomValues`. Seeds stay in the caller's memory only for the call.
//!
//! The safe functions (`key_from_seed`, `build_tx`, …) are the API; the `extern "C"` shims only move bytes.
//!
//! The `wallet` module adds the `.neuwallet` file and the 24-word recovery phrase from `nb-keystore` (interface
//! version 3), so the web and desktop wallets read and write exactly the files the command-line wallet does.

use std::cell::RefCell;

use zeroize::Zeroize;

use nb_tx::address::{decode_address, encode_address};
use nb_tx::tx::{
    LOCK_MLDSA65, LOCK_MLDSA65_MULTISIG, MLDSA65_PK_BYTES, MLDSA65_SIG_BYTES, MULTISIG_MAX_KEYS, MULTISIG_MAX_SIGS,
    MlDsa65Key, mldsa65_lock_data, mldsa65_verify, multisig_entry, multisig_lock_data, multisig_path,
};
use nb_tx::{Lock, Transaction, TxIn, TxOut};

/// Bytes of an input record of `build_tx`: previous txid (32) | previous output index (LE32).
pub const INPUT_RECORD: usize = 36;
/// Bytes of an output record of `build_tx`: amount (LE64) | lock type (1) | lock data (32).
pub const OUTPUT_RECORD: usize = 41;
/// Bytes of a spent output (`TxOut`) as `sighash` and `check_witness` take it: amount (LE64) | type (1) | data (32).
pub const SPENT_RECORD: usize = 41;
/// Bytes of one signature record of `multisig_witness`: signer index (1) | signature (3,309).
pub const SIG_RECORD: usize = 1 + MLDSA65_SIG_BYTES;

fn arr32(b: &[u8], what: &str) -> Result<[u8; 32], String> {
    b.try_into().map_err(|_| format!("{what} must be 32 bytes, not {}", b.len()))
}

fn spent_of(b: &[u8]) -> Result<TxOut, String> {
    if b.len() != SPENT_RECORD {
        return Err(format!("a spent output is {SPENT_RECORD} bytes, not {}", b.len()));
    }
    Ok(TxOut {
        amount: u64::from_le_bytes(b[..8].try_into().expect("8 bytes")),
        lock_type: b[8],
        lock_data: b[9..41].try_into().expect("32 bytes"),
    })
}

fn keys_of(b: &[u8]) -> Result<Vec<[u8; MLDSA65_PK_BYTES]>, String> {
    if b.is_empty() || !b.len().is_multiple_of(MLDSA65_PK_BYTES) {
        return Err(format!("public keys come in whole {MLDSA65_PK_BYTES}-byte keys"));
    }
    let keys: Vec<[u8; MLDSA65_PK_BYTES]> =
        b.chunks(MLDSA65_PK_BYTES).map(|k| k.try_into().expect("whole key")).collect();
    if keys.len() > MULTISIG_MAX_KEYS {
        return Err(format!("at most {MULTISIG_MAX_KEYS} keys"));
    }
    Ok(keys)
}

/// The public key (1,952 bytes) and type-3 lock data (32) of the ML-DSA-65 key with `seed`.
pub fn key_from_seed(seed: &[u8]) -> Result<Vec<u8>, String> {
    let key = MlDsa65Key::from_seed(arr32(seed, "a seed")?);
    let mut out = key.public_key().to_vec();
    out.extend_from_slice(&key.lock_data());
    Ok(out)
}

/// The type-3 lock data of a public key.
pub fn lock_of_key(public_key: &[u8]) -> Result<Vec<u8>, String> {
    let pk: [u8; MLDSA65_PK_BYTES] =
        public_key.try_into().map_err(|_| format!("a public key is {MLDSA65_PK_BYTES} bytes"))?;
    Ok(mldsa65_lock_data(&pk).to_vec())
}

/// The bech32m address of a lock for an address prefix (`neu`, `tneu` or `rneu`).
pub fn address_of(prefix: &str, lock_type: u8, lock_data: &[u8]) -> Result<Vec<u8>, String> {
    if lock_type != LOCK_MLDSA65 && lock_type != LOCK_MLDSA65_MULTISIG {
        return Err(format!("lock type {lock_type} has no address"));
    }
    Ok(encode_address(prefix, Lock::new(lock_type, arr32(lock_data, "lock data")?)).into_bytes())
}

/// The lock of an address for a prefix: type (1) | data (32). The checksum, the prefix and the type are all checked.
pub fn lock_of_address(prefix: &str, text: &str) -> Result<Vec<u8>, String> {
    let lock = decode_address(prefix, text).map_err(|e| e.to_string())?;
    let mut out = vec![lock.lock_type];
    out.extend_from_slice(&lock.lock_data);
    Ok(out)
}

/// An unsigned version-1 transaction (empty witnesses) from input records (`INPUT_RECORD` bytes each) and output
/// records (`OUTPUT_RECORD` bytes each), encoded as the chain encodes it.
pub fn build_tx(inputs: &[u8], outputs: &[u8]) -> Result<Vec<u8>, String> {
    if inputs.is_empty() || !inputs.len().is_multiple_of(INPUT_RECORD) {
        return Err(format!("inputs come in whole {INPUT_RECORD}-byte records"));
    }
    if outputs.is_empty() || !outputs.len().is_multiple_of(OUTPUT_RECORD) {
        return Err(format!("outputs come in whole {OUTPUT_RECORD}-byte records"));
    }
    let inputs = inputs
        .chunks(INPUT_RECORD)
        .map(|r| TxIn {
            prev_txid: r[..32].try_into().expect("32 bytes"),
            prev_index: u32::from_le_bytes(r[32..36].try_into().expect("4 bytes")),
            witness: Vec::new(),
        })
        .collect();
    let outputs = outputs.chunks(OUTPUT_RECORD).map(|r| spent_of(r).expect("whole record")).collect();
    Ok(Transaction { version: 1, inputs, outputs }.encode())
}

fn decode(tx: &[u8]) -> Result<Transaction, String> {
    let t = Transaction::decode(tx)?;
    if t.encode() != tx {
        return Err("the transaction bytes are not in the canonical encoding".into());
    }
    Ok(t)
}

/// The fields of an encoded transaction, read by the chain's own decoder (canonical bytes only):
/// `version (1) | input count (LE32) | per input: previous txid (32) | previous index (LE32) | witness length (LE32) |
/// witness | output count (LE32) | per output: amount (LE64) | lock type (1) | lock data (32)`.
pub fn decode_tx(tx: &[u8]) -> Result<Vec<u8>, String> {
    let t = decode(tx)?;
    let mut out = vec![t.version];
    out.extend_from_slice(&(t.inputs.len() as u32).to_le_bytes());
    for i in &t.inputs {
        out.extend_from_slice(&i.prev_txid);
        out.extend_from_slice(&i.prev_index.to_le_bytes());
        out.extend_from_slice(&(i.witness.len() as u32).to_le_bytes());
        out.extend_from_slice(&i.witness);
    }
    out.extend_from_slice(&(t.outputs.len() as u32).to_le_bytes());
    for o in &t.outputs {
        out.extend_from_slice(&o.amount.to_le_bytes());
        out.push(o.lock_type);
        out.extend_from_slice(&o.lock_data);
    }
    Ok(out)
}

/// The txid of an encoded transaction (witnesses excluded, as the chain computes it).
pub fn txid(tx: &[u8]) -> Result<Vec<u8>, String> {
    Ok(decode(tx)?.txid().to_vec())
}

/// The message input `index` signs: the chain's sighash of the transaction for that input and the output it spends.
pub fn sighash(tx: &[u8], chain_id: &[u8], index: u32, spent: &[u8]) -> Result<Vec<u8>, String> {
    let t = decode(tx)?;
    if index as usize >= t.inputs.len() {
        return Err("no such input".into());
    }
    Ok(t.sighash(&arr32(chain_id, "the chain id")?, index, &spent_of(spent)?).to_vec())
}

/// A type-3 witness (public key | signature) over `message` by the key with `seed`, hedged with `rnd`.
pub fn witness_single(seed: &[u8], message: &[u8], rnd: &[u8]) -> Result<Vec<u8>, String> {
    let key = MlDsa65Key::from_seed(arr32(seed, "a seed")?);
    Ok(key.witness(&arr32(message, "the message")?, arr32(rnd, "rnd")?))
}

/// One ML-DSA-65 signature (3,309 bytes) over `message` by the key with `seed`, hedged with `rnd`: a multisig
/// signer's part, collected into `multisig_witness`.
pub fn sign(seed: &[u8], message: &[u8], rnd: &[u8]) -> Result<Vec<u8>, String> {
    let key = MlDsa65Key::from_seed(arr32(seed, "a seed")?);
    Ok(key.sign(&arr32(message, "the message")?, arr32(rnd, "rnd")?).to_vec())
}

/// Whether `signature` is a valid signature of `message` by `public_key` (one byte: 1 or 0).
pub fn verify(public_key: &[u8], message: &[u8], signature: &[u8]) -> Result<Vec<u8>, String> {
    let pk: [u8; MLDSA65_PK_BYTES] =
        public_key.try_into().map_err(|_| format!("a public key is {MLDSA65_PK_BYTES} bytes"))?;
    let sig: [u8; MLDSA65_SIG_BYTES] =
        signature.try_into().map_err(|_| format!("a signature is {MLDSA65_SIG_BYTES} bytes"))?;
    Ok(vec![u8::from(mldsa65_verify(&pk, &arr32(message, "the message")?, &sig))])
}

/// The type-4 lock data of an `m`-of-n multisig over `keys` (n whole public keys, in the descriptor's order).
pub fn multisig_lock(m: u8, keys: &[u8]) -> Result<Vec<u8>, String> {
    let keys = keys_of(keys)?;
    if m == 0 || m as usize > keys.len() || m as usize > MULTISIG_MAX_SIGS {
        return Err(format!("m must be 1 to min(n, {MULTISIG_MAX_SIGS})"));
    }
    multisig_lock_data(m, &keys).map(|d| d.to_vec()).ok_or_else(|| "multisig parameters out of range".into())
}

/// A type-4 witness from `m` signature records (`SIG_RECORD` bytes each: signer index | signature) over the n `keys`.
/// The records may come in any order; the witness lists them by increasing index, as the chain requires. Each
/// signature is checked against `message` first, so a bad one is named here, not by the node.
pub fn multisig_witness(m: u8, keys: &[u8], message: &[u8], signatures: &[u8]) -> Result<Vec<u8>, String> {
    let keys = keys_of(keys)?;
    let message = arr32(message, "the message")?;
    if signatures.len() != m as usize * SIG_RECORD || m == 0 || m as usize > keys.len() {
        return Err(format!("exactly m = {m} signature records of {SIG_RECORD} bytes are needed"));
    }
    let mut records: Vec<(u8, [u8; MLDSA65_SIG_BYTES])> =
        signatures.chunks(SIG_RECORD).map(|r| (r[0], r[1..].try_into().expect("whole signature"))).collect();
    records.sort_by_key(|r| r.0);
    let mut w = vec![m, keys.len() as u8];
    let mut last: Option<u8> = None;
    for (index, sig) in &records {
        if last == Some(*index) {
            return Err(format!("signer {index} appears twice"));
        }
        last = Some(*index);
        let key = keys.get(*index as usize).ok_or_else(|| format!("signer {index} is not one of the keys"))?;
        if !mldsa65_verify(key, &message, sig) {
            return Err(format!("the signature of signer {index} does not verify"));
        }
        w.extend_from_slice(&multisig_entry(*index, key, sig, &multisig_path(&keys, *index as usize)));
    }
    Ok(w)
}

/// The transaction with the witness of input `index` set.
pub fn set_witness(tx: &[u8], index: u32, witness: &[u8]) -> Result<Vec<u8>, String> {
    let mut t = decode(tx)?;
    let input = t.inputs.get_mut(index as usize).ok_or("no such input")?;
    input.witness = witness.to_vec();
    Ok(t.encode())
}

/// Checks input `index`'s witness against the output it spends, as the chain does (empty output on success).
pub fn check_witness(tx: &[u8], chain_id: &[u8], index: u32, spent: &[u8]) -> Result<Vec<u8>, String> {
    let t = decode(tx)?;
    if index as usize >= t.inputs.len() {
        return Err("no such input".into());
    }
    t.check_witness(&arr32(chain_id, "the chain id")?, index, &spent_of(spent)?)?;
    Ok(Vec::new())
}

pub mod wallet;

// ---- C ABI shims -------------------------------------------------------------------------------------------------

thread_local! {
    static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn finish(r: Result<Vec<u8>, String>) -> u32 {
    let (status, bytes) = match r {
        Ok(b) => (0, b),
        Err(e) => (1, e.into_bytes()),
    };
    OUT.with(|o| {
        let mut out = o.borrow_mut();
        // The previous output may hold a secret (a seed, a payload): it is wiped before it is replaced.
        out.zeroize();
        *out = bytes;
    });
    status
}

/// Wipes the output of the last call (call it once a secret output was read).
#[unsafe(no_mangle)]
pub extern "C" fn nb_out_wipe() {
    OUT.with(|o| o.borrow_mut().zeroize());
}

/// A slice of the caller's buffer.
///
/// # Safety
/// `ptr` must point to `len` readable bytes (a buffer from `nb_alloc`, or null with `len` 0) for the call.
unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        return &[];
    }
    // SAFETY: the caller guarantees `ptr` points to `len` readable bytes for the duration of the call.
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

/// The caller's buffer as UTF-8.
///
/// # Safety
/// As `bytes`.
unsafe fn text<'a>(ptr: *const u8, len: usize) -> Result<&'a str, String> {
    // SAFETY: forwarded from the caller (see `bytes`).
    std::str::from_utf8(unsafe { bytes(ptr, len) }).map_err(|_| "text must be UTF-8".to_string())
}

/// A buffer of `len` bytes in the module's memory, for the caller to fill with an argument.
#[unsafe(no_mangle)]
pub extern "C" fn nb_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// Returns a buffer from `nb_alloc`.
///
/// # Safety
/// `ptr` and `len` must be exactly a pointer and length that `nb_alloc` returned and that was not freed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_free(ptr: *mut u8, len: usize) {
    // SAFETY: `ptr` came from `nb_alloc(len)` (capacity `len.max(1)`, length 0), as the caller guarantees.
    drop(unsafe { Vec::from_raw_parts(ptr, 0, len.max(1)) });
}

/// The output of the last call (or its error text).
#[unsafe(no_mangle)]
pub extern "C" fn nb_out_ptr() -> *const u8 {
    OUT.with(|o| o.borrow().as_ptr())
}

/// The length of the output of the last call.
#[unsafe(no_mangle)]
pub extern "C" fn nb_out_len() -> usize {
    OUT.with(|o| o.borrow().len())
}

/// The interface version of this module (bumped when a function changes).
#[unsafe(no_mangle)]
pub extern "C" fn nb_version() -> u32 {
    3
}

/// `key_from_seed`.
///
/// # Safety
/// `seed` must point to `seed_len` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_key_from_seed(seed: *const u8, seed_len: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(key_from_seed(unsafe { bytes(seed, seed_len) }))
}

/// `lock_of_key`.
///
/// # Safety
/// `pk` must point to `pk_len` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_lock_of_key(pk: *const u8, pk_len: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(lock_of_key(unsafe { bytes(pk, pk_len) }))
}

/// `address_of`.
///
/// # Safety
/// `prefix` and `data` must point to `prefix_len` and `data_len` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_address_of(
    prefix: *const u8,
    prefix_len: usize,
    lock_type: u8,
    data: *const u8,
    data_len: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    finish(unsafe { text(prefix, prefix_len) }.and_then(|p| address_of(p, lock_type, unsafe { bytes(data, data_len) })))
}

/// `lock_of_address`.
///
/// # Safety
/// `prefix` and `addr` must point to `prefix_len` and `addr_len` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_lock_of_address(
    prefix: *const u8,
    prefix_len: usize,
    addr: *const u8,
    addr_len: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let r = unsafe { text(prefix, prefix_len) }
        .and_then(|p| unsafe { text(addr, addr_len) }.and_then(|a| lock_of_address(p, a)));
    finish(r)
}

/// `build_tx`.
///
/// # Safety
/// `ins` and `outs` must point to `ins_len` and `outs_len` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_build_tx(ins: *const u8, ins_len: usize, outs: *const u8, outs_len: usize) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    finish(build_tx(unsafe { bytes(ins, ins_len) }, unsafe { bytes(outs, outs_len) }))
}

/// `txid`.
///
/// # Safety
/// `tx` must point to `tx_len` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_txid(tx: *const u8, tx_len: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(txid(unsafe { bytes(tx, tx_len) }))
}

/// `decode_tx`.
///
/// # Safety
/// `tx` must point to `tx_len` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_decode_tx(tx: *const u8, tx_len: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(decode_tx(unsafe { bytes(tx, tx_len) }))
}

/// `sighash`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_sighash(
    tx: *const u8,
    tx_len: usize,
    chain: *const u8,
    chain_len: usize,
    index: u32,
    spent: *const u8,
    spent_len: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (t, c, s) = unsafe { (bytes(tx, tx_len), bytes(chain, chain_len), bytes(spent, spent_len)) };
    finish(sighash(t, c, index, s))
}

/// `witness_single`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_witness_single(
    seed: *const u8,
    seed_len: usize,
    msg: *const u8,
    msg_len: usize,
    rnd: *const u8,
    rnd_len: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (s, m, r) = unsafe { (bytes(seed, seed_len), bytes(msg, msg_len), bytes(rnd, rnd_len)) };
    finish(witness_single(s, m, r))
}

/// `sign`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_sign(
    seed: *const u8,
    seed_len: usize,
    msg: *const u8,
    msg_len: usize,
    rnd: *const u8,
    rnd_len: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (s, m, r) = unsafe { (bytes(seed, seed_len), bytes(msg, msg_len), bytes(rnd, rnd_len)) };
    finish(sign(s, m, r))
}

/// `verify`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_verify(
    pk: *const u8,
    pk_len: usize,
    msg: *const u8,
    msg_len: usize,
    sig: *const u8,
    sig_len: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (p, m, s) = unsafe { (bytes(pk, pk_len), bytes(msg, msg_len), bytes(sig, sig_len)) };
    finish(verify(p, m, s))
}

/// `multisig_lock`.
///
/// # Safety
/// `keys` must point to `keys_len` readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_multisig_lock(m: u8, keys: *const u8, keys_len: usize) -> u32 {
    // SAFETY: the caller's buffer (see the safety section).
    finish(multisig_lock(m, unsafe { bytes(keys, keys_len) }))
}

/// `multisig_witness`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_multisig_witness(
    m: u8,
    keys: *const u8,
    keys_len: usize,
    msg: *const u8,
    msg_len: usize,
    sigs: *const u8,
    sigs_len: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (k, g, s) = unsafe { (bytes(keys, keys_len), bytes(msg, msg_len), bytes(sigs, sigs_len)) };
    finish(multisig_witness(m, k, g, s))
}

/// `set_witness`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_set_witness(
    tx: *const u8,
    tx_len: usize,
    index: u32,
    witness: *const u8,
    witness_len: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (t, w) = unsafe { (bytes(tx, tx_len), bytes(witness, witness_len)) };
    finish(set_witness(t, index, w))
}

/// `check_witness`.
///
/// # Safety
/// Each `(ptr, len)` pair must describe readable bytes for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nb_check_witness(
    tx: *const u8,
    tx_len: usize,
    chain: *const u8,
    chain_len: usize,
    index: u32,
    spent: *const u8,
    spent_len: usize,
) -> u32 {
    // SAFETY: the caller's buffers (see the safety section).
    let (t, c, s) = unsafe { (bytes(tx, tx_len), bytes(chain, chain_len), bytes(spent, spent_len)) };
    finish(check_witness(t, c, index, s))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spent(amount: u64, lock_type: u8, data: &[u8]) -> Vec<u8> {
        let mut s = amount.to_le_bytes().to_vec();
        s.push(lock_type);
        s.extend_from_slice(data);
        s
    }

    // A type-3 spend built, signed and checked through the module: the node's own check accepts it, and a wrong chain
    // id or amount is refused.
    #[test]
    fn a_single_key_spend_checks_as_the_chain_checks_it() {
        let seed = [7u8; 32];
        let kd = key_from_seed(&seed).unwrap();
        let (pk, lock) = (&kd[..MLDSA65_PK_BYTES], &kd[MLDSA65_PK_BYTES..]);
        assert_eq!(lock_of_key(pk).unwrap(), lock);
        let addr = String::from_utf8(address_of("neu", LOCK_MLDSA65, lock).unwrap()).unwrap();
        assert!(addr.starts_with("neu1q"));
        let back = lock_of_address("neu", &addr).unwrap();
        assert_eq!((back[0], &back[1..]), (LOCK_MLDSA65, lock));
        assert!(lock_of_address("tneu", &addr).is_err(), "another network's prefix");
        let mut ins = [3u8; 32].to_vec();
        ins.extend_from_slice(&1u32.to_le_bytes());
        let mut outs = 50_000u64.to_le_bytes().to_vec();
        outs.push(LOCK_MLDSA65);
        outs.extend_from_slice(lock);
        let tx = build_tx(&ins, &outs).unwrap();
        let chain = [9u8; 32];
        let sp = spent(80_000, LOCK_MLDSA65, lock);
        let msg = sighash(&tx, &chain, 0, &sp).unwrap();
        let w = witness_single(&seed, &msg, &[1u8; 32]).unwrap();
        let signed = set_witness(&tx, 0, &w).unwrap();
        assert_eq!(txid(&signed).unwrap(), txid(&tx).unwrap(), "the txid ignores witnesses");
        // The decoder gives back every field, the witness included.
        let d = decode_tx(&signed).unwrap();
        assert_eq!(d[0], 1, "version");
        assert_eq!(u32::from_le_bytes(d[1..5].try_into().unwrap()), 1, "one input");
        assert_eq!(&d[5..37], &[3u8; 32], "previous txid");
        assert_eq!(u32::from_le_bytes(d[37..41].try_into().unwrap()), 1, "previous index");
        let wl = u32::from_le_bytes(d[41..45].try_into().unwrap()) as usize;
        assert_eq!(&d[45..45 + wl], &w[..], "the witness");
        let o = 45 + wl;
        assert_eq!(u32::from_le_bytes(d[o..o + 4].try_into().unwrap()), 1, "one output");
        assert_eq!(u64::from_le_bytes(d[o + 4..o + 12].try_into().unwrap()), 50_000);
        assert_eq!((d[o + 12], &d[o + 13..o + 45]), (LOCK_MLDSA65, lock));
        assert_eq!(d.len(), o + 45);
        assert!(check_witness(&signed, &chain, 0, &sp).is_ok());
        assert!(check_witness(&signed, &[8u8; 32], 0, &sp).is_err(), "another chain");
        assert!(check_witness(&signed, &chain, 0, &spent(80_001, LOCK_MLDSA65, lock)).is_err(), "another amount");
    }

    // A 2-of-3 multisig: the lock matches nb-tx's, signatures in any order make a witness the chain accepts; a
    // signature over another message or a repeated signer is refused before the witness is built.
    #[test]
    fn a_two_of_three_multisig_spend_checks() {
        let seeds = [[1u8; 32], [2u8; 32], [3u8; 32]];
        let keys: Vec<u8> = seeds.iter().flat_map(|s| key_from_seed(s).unwrap()[..MLDSA65_PK_BYTES].to_vec()).collect();
        let lock = multisig_lock(2, &keys).unwrap();
        let addr = String::from_utf8(address_of("tneu", LOCK_MLDSA65_MULTISIG, &lock).unwrap()).unwrap();
        assert!(addr.starts_with("tneu1p"));
        let mut ins = [4u8; 32].to_vec();
        ins.extend_from_slice(&0u32.to_le_bytes());
        let mut outs = 90_000u64.to_le_bytes().to_vec();
        outs.push(LOCK_MLDSA65_MULTISIG);
        outs.extend_from_slice(&lock);
        let tx = build_tx(&ins, &outs).unwrap();
        let chain = [5u8; 32];
        let sp = spent(120_000, LOCK_MLDSA65_MULTISIG, &lock);
        let msg = sighash(&tx, &chain, 0, &sp).unwrap();
        let rec = |i: u8| {
            let mut r = vec![i];
            r.extend_from_slice(&sign(&seeds[i as usize], &msg, &[i; 32]).unwrap());
            r
        };
        let sigs = [rec(2), rec(0)].concat();
        let w = multisig_witness(2, &keys, &msg, &sigs).unwrap();
        let signed = set_witness(&tx, 0, &w).unwrap();
        assert!(check_witness(&signed, &chain, 0, &sp).is_ok());
        assert!(multisig_witness(2, &keys, &msg, &[rec(1), rec(1)].concat()).is_err(), "a signer twice");
        assert!(multisig_witness(2, &keys, &[0u8; 32], &sigs).is_err(), "signatures over another message");
        assert!(multisig_lock(0, &keys).is_err() && multisig_lock(4, &keys).is_err());
    }

    // Bad input is an error, never a panic: short records, non-canonical transactions, missing inputs.
    #[test]
    fn bad_input_is_an_error() {
        assert!(key_from_seed(&[0u8; 31]).is_err());
        assert!(build_tx(&[0u8; 35], &[0u8; OUTPUT_RECORD]).is_err());
        assert!(build_tx(&[0u8; INPUT_RECORD], &[0u8; 40]).is_err());
        assert!(txid(&[1, 2, 3]).is_err());
        let tx = build_tx(&[0u8; INPUT_RECORD], &[0u8; OUTPUT_RECORD]).unwrap();
        let mut longer = tx.clone();
        longer.push(0);
        assert!(txid(&longer).is_err(), "trailing bytes");
        assert!(sighash(&tx, &[0u8; 32], 1, &[0u8; SPENT_RECORD]).is_err(), "no input 1");
        assert!(address_of("neu", 1, &[0u8; 32]).is_err(), "the removed lock type 1");
        assert!(verify(&[0u8; 10], &[0u8; 32], &[0u8; MLDSA65_SIG_BYTES]).is_err());
    }

    // The C ABI moves the same bytes: a call through the shims gives the safe function's output.
    #[test]
    fn the_shims_return_the_same_bytes() {
        let seed = [7u8; 32];
        let p = nb_alloc(32);
        // SAFETY: `p` is a fresh 32-byte buffer from `nb_alloc`, filled and read here, then freed once.
        unsafe {
            std::ptr::copy_nonoverlapping(seed.as_ptr(), p, 32);
            assert_eq!(nb_key_from_seed(p, 32), 0);
            let out = std::slice::from_raw_parts(nb_out_ptr(), nb_out_len()).to_vec();
            assert_eq!(out, key_from_seed(&seed).unwrap());
            assert_eq!(nb_key_from_seed(p, 31), 1, "an error status");
            let err = String::from_utf8(std::slice::from_raw_parts(nb_out_ptr(), nb_out_len()).to_vec()).unwrap();
            assert!(err.contains("32 bytes"));
            nb_free(p, 32);
        }
        assert_eq!(nb_version(), 3);
    }
}
