// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Transaction-level tests: encoding, txid, ML-DSA-65 keys and witnesses.

use crate::tx::{
    LOCK_MLDSA65, LOCK_MLDSA65_MULTISIG, MAX_TX_BYTES, MLDSA65_PK_BYTES, MlDsa65Key, Transaction, TxIn, TxOut,
    multisig_entry, multisig_lock_data, multisig_path,
};

/// A test key from a one-byte seed.
pub(crate) fn key(seed: u8) -> MlDsa65Key {
    MlDsa65Key::from_seed([seed; 32])
}

pub(crate) fn lock_of(sk: &MlDsa65Key) -> [u8; 32] {
    sk.lock_data()
}

/// The witness of input 0 spending `spent` (deterministic signing: `rnd` = 0).
pub(crate) fn sign_single(sk: &MlDsa65Key, tx: &Transaction, chain_id: &[u8; 32], spent: &TxOut) -> Vec<u8> {
    sk.witness(&tx.sighash(chain_id, 0, spent), [0u8; 32])
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

// Key generation matches FIPS 204 on the NIST ACVP ML-DSA-65 keyGen vectors (seed to public key).
#[test]
fn mldsa65_keygen_matches_nist_vectors() {
    let text = include_str!("../../../../vectors/mldsa65/acvp_keygen.txt");
    let mut n = 0;
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let seed: [u8; 32] = unhex(parts[1]).try_into().unwrap();
        let pk = unhex(parts[2]);
        assert_eq!(pk.len(), MLDSA65_PK_BYTES);
        assert_eq!(MlDsa65Key::from_seed(seed).public_key().as_slice(), pk.as_slice(), "tcId {}", parts[0]);
        n += 1;
    }
    assert_eq!(n, 3);
}

// The txid excludes witnesses: changing a witness leaves it unchanged.
#[test]
fn tx_roundtrip_and_txid_ignores_witnesses() {
    let sk = key(7);
    let mut tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [3u8; 32], prev_index: 1, witness: vec![9u8; 96] }],
        outputs: vec![TxOut { amount: 5_000, lock_type: LOCK_MLDSA65, lock_data: lock_of(&sk) }],
    };
    let decoded = Transaction::decode(&tx.encode()).expect("decode");
    assert_eq!(decoded, tx);
    let id1 = tx.txid();
    tx.inputs[0].witness = vec![1u8; 96];
    assert_eq!(tx.txid(), id1);
    assert_eq!(Transaction::decode(&tx.encode()).unwrap(), tx);
}

// ML-DSA-65 lock: only the right key with a valid signature over the spent output passes; hedged and deterministic
// signatures both verify; any other lock type is refused.
#[test]
fn mldsa65_witness() {
    let sk = key(7);
    let other = key(8);
    let spent = TxOut { amount: 1_000, lock_type: LOCK_MLDSA65, lock_data: lock_of(&sk) };
    let tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [0u8; 32], prev_index: 0, witness: Vec::new() }],
        outputs: vec![TxOut { amount: 900, lock_type: LOCK_MLDSA65, lock_data: lock_of(&other) }],
    };
    let chain_id = [5u8; 32];
    let good = sign_single(&sk, &tx, &chain_id, &spent);
    assert_eq!(good.len(), 1952 + 3309);
    assert!(tx.check_witness(&chain_id, 0, &spent).is_err(), "empty witness");
    let mut signed = tx.clone();
    signed.inputs[0].witness = good;
    assert!(signed.check_witness(&chain_id, 0, &spent).is_ok());
    let mut hedged = tx.clone();
    hedged.inputs[0].witness = sk.witness(&tx.sighash(&chain_id, 0, &spent), [0x5a; 32]);
    assert!(hedged.check_witness(&chain_id, 0, &spent).is_ok(), "hedged signature");
    let mut bad = signed.clone();
    let n = bad.inputs[0].witness.len();
    bad.inputs[0].witness[n - 10] ^= 1;
    assert!(bad.check_witness(&chain_id, 0, &spent).is_err(), "tampered signature");
    let mut short = signed.clone();
    short.inputs[0].witness.pop();
    assert!(short.check_witness(&chain_id, 0, &spent).is_err(), "witness one byte short");
    let mut wrong_key = signed.clone();
    wrong_key.inputs[0].witness[..MLDSA65_PK_BYTES].copy_from_slice(other.public_key());
    assert!(wrong_key.check_witness(&chain_id, 0, &spent).is_err(), "key does not match the lock");
    // The signature is bound to the spent output and to the chain.
    let spent2 = TxOut { amount: 1_001, lock_type: LOCK_MLDSA65, lock_data: lock_of(&sk) };
    assert!(signed.check_witness(&chain_id, 0, &spent2).is_err());
    assert!(signed.check_witness(&[6u8; 32], 0, &spent).is_err());
    // Lock types 1 and 2 (Ed25519) do not exist.
    for t in [1u8, 2] {
        let legacy = TxOut { amount: spent.amount, lock_type: t, lock_data: spent.lock_data };
        assert!(signed.check_witness(&chain_id, 0, &legacy).is_err(), "lock type {t}");
    }
}

/// A multisig witness: `signers` (key indexes, increasing) sign `msg` for the m-of-n lock of `keys`.
fn multisig_witness(keys: &[MlDsa65Key], m: u8, signers: &[usize], msg: &[u8; 32]) -> Vec<u8> {
    let pks: Vec<[u8; MLDSA65_PK_BYTES]> = keys.iter().map(|k| *k.public_key()).collect();
    let mut w = vec![m, keys.len() as u8];
    for &i in signers {
        w.extend(multisig_entry(i as u8, &pks[i], &keys[i].sign(msg, [0u8; 32]), &multisig_path(&pks, i)));
    }
    w
}

fn multisig_spend(lock_data: [u8; 32]) -> (Transaction, TxOut) {
    let spent = TxOut { amount: 1_000, lock_type: LOCK_MLDSA65_MULTISIG, lock_data };
    let tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [0u8; 32], prev_index: 0, witness: Vec::new() }],
        outputs: vec![TxOut { amount: 500, lock_type: LOCK_MLDSA65, lock_data: [0u8; 32] }],
    };
    (tx, spent)
}

// 2-of-3 post-quantum multisig: any two signers in key order pass; one signature, a repeated signer, a wrong order,
// a bad path, a wrong threshold, a tampered signature and another chain all fail.
#[test]
fn multisig_two_of_three() {
    let keys: Vec<MlDsa65Key> = (1..=3).map(key).collect();
    let pks: Vec<[u8; MLDSA65_PK_BYTES]> = keys.iter().map(|k| *k.public_key()).collect();
    let lock_data = multisig_lock_data(2, &pks).unwrap();
    let (tx, spent) = multisig_spend(lock_data);
    let chain_id = [6u8; 32];
    let msg = tx.sighash(&chain_id, 0, &spent);
    let with = |w: Vec<u8>| {
        let mut t = tx.clone();
        t.inputs[0].witness = w;
        t
    };
    for pair in [[0, 1], [0, 2], [1, 2]] {
        assert!(with(multisig_witness(&keys, 2, &pair, &msg)).check_witness(&chain_id, 0, &spent).is_ok(), "{pair:?}");
    }
    assert!(with(multisig_witness(&keys, 1, &[0], &msg)).check_witness(&chain_id, 0, &spent).is_err(), "m = 1");
    assert!(with(multisig_witness(&keys, 2, &[0, 0], &msg)).check_witness(&chain_id, 0, &spent).is_err(), "repeat");
    assert!(with(multisig_witness(&keys, 2, &[2, 1], &msg)).check_witness(&chain_id, 0, &spent).is_err(), "order");
    let good = multisig_witness(&keys, 2, &[0, 2], &msg);
    let mut bad_path = good.clone();
    let n = bad_path.len();
    bad_path[n - 1] ^= 1;
    assert!(with(bad_path).check_witness(&chain_id, 0, &spent).is_err(), "path");
    let mut bad_sig = good.clone();
    bad_sig[2 + 1 + MLDSA65_PK_BYTES + 100] ^= 1;
    assert!(with(bad_sig).check_witness(&chain_id, 0, &spent).is_err(), "signature");
    let mut short = good.clone();
    short.pop();
    assert!(with(short).check_witness(&chain_id, 0, &spent).is_err(), "length");
    assert!(with(good.clone()).check_witness(&[7u8; 32], 0, &spent).is_err(), "another chain");
    // A key that is not one of the three, with its own valid path in another tree, does not match the lock.
    let others: Vec<MlDsa65Key> = (4..=6).map(key).collect();
    assert!(with(multisig_witness(&others, 2, &[0, 1], &msg)).check_witness(&chain_id, 0, &spent).is_err());
}

// Up to 100 keys and 16 signatures: a 16-of-100 spend fits one transaction; 17 signatures, 101 keys and a repeated
// key are refused when the lock is made.
#[test]
fn multisig_sixteen_of_one_hundred_fits_a_transaction() {
    let keys: Vec<MlDsa65Key> = (0..100u8).map(|i| MlDsa65Key::from_seed([i; 32])).collect();
    let pks: Vec<[u8; MLDSA65_PK_BYTES]> = keys.iter().map(|k| *k.public_key()).collect();
    assert!(multisig_lock_data(17, &pks).is_none());
    assert!(multisig_lock_data(0, &pks).is_none());
    let mut repeated = pks[..3].to_vec();
    repeated[2] = repeated[0];
    assert!(multisig_lock_data(2, &repeated).is_none());
    let mut many = pks.clone();
    many.push(*key(200).public_key());
    assert!(multisig_lock_data(2, &many).is_none());
    let lock_data = multisig_lock_data(16, &pks).unwrap();
    let (mut tx, spent) = multisig_spend(lock_data);
    let chain_id = [6u8; 32];
    let msg = tx.sighash(&chain_id, 0, &spent);
    let signers: Vec<usize> = (0..16).map(|i| i * 6 + 3).collect();
    tx.inputs[0].witness = multisig_witness(&keys, 16, &signers, &msg);
    assert!(tx.encode().len() <= MAX_TX_BYTES, "{} bytes", tx.encode().len());
    assert!(tx.check_witness(&chain_id, 0, &spent).is_ok());
    // One-of-one is a multisig too.
    let one = multisig_lock_data(1, &pks[..1]).unwrap();
    let (mut tx1, spent1) = multisig_spend(one);
    let msg1 = tx1.sighash(&chain_id, 0, &spent1);
    tx1.inputs[0].witness = multisig_witness(&keys[..1], 1, &[0], &msg1);
    assert!(tx1.check_witness(&chain_id, 0, &spent1).is_ok());
}
