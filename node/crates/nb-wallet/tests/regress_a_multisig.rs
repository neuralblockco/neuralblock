//! Regression tests (set A): the pending multisig file as an untrusted input.

use std::collections::BTreeMap;

use nb_chain::COIN;
use nb_chain::tx::{LOCK_MLDSA65, MLDSA65_SIG_BYTES, Transaction, TxIn, TxOut};
use nb_wallet::multisig::{Descriptor, Pending};
use nb_wallet::{Wallet, WalletKey};

fn wallet_of(seed: u8) -> Wallet {
    let mut wallet = Wallet::empty("");
    wallet.keys = vec![WalletKey::from_secret([seed; 32])];
    wallet
}

// Attack: a pending file whose descriptor names the victim's public key but whose input spends the victim's own
// single-key (type 3) coin, with that coin as its `spent` line. A signature of sighash(tx, input, spent) by the
// victim's key, with the public key, would be a complete type-3 witness. The wallet signs only inputs whose spent lock
// is the descriptor's.
#[test]
fn a_pending_spend_of_the_signers_own_coin_is_not_signed() {
    let victim = wallet_of(0x31);
    let attacker = WalletKey::from_secret([0x32; 32]);
    let descriptor = Descriptor::new(1, vec![*victim.keys[0].key.public_key(), *attacker.key.public_key()]).unwrap();
    let chain_id = [7u8; 32];
    let coin = TxOut { amount: 50 * COIN, lock_type: LOCK_MLDSA65, lock_data: victim.keys[0].lock_data };
    let tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [0x44; 32], prev_index: 0, witness: Vec::new() }],
        outputs: vec![TxOut { amount: 50 * COIN - 20_000, lock_type: LOCK_MLDSA65, lock_data: attacker.lock_data }],
    };
    let mut pending =
        Pending { descriptor, chain_id, tx: tx.clone(), spent: vec![coin.clone()], signatures: BTreeMap::new() };
    assert!(pending.sign(&victim, &chain_id).is_err(), "an input that does not spend the multisig must be refused");
    assert!(pending.signatures.is_empty());
    if let Some(sig) = pending.signatures.get(&(0, 0)) {
        let mut stolen = tx.clone();
        let mut witness = victim.keys[0].key.public_key().to_vec();
        witness.extend_from_slice(sig);
        stolen.inputs[0].witness = witness;
        assert!(stolen.check_witness(&chain_id, 0, &coin).is_err(), "the signature spends the signer's own coin");
    }
}

// Replay across chains: a pending file whose `chain` line is not the node's chain is not signed.
#[test]
fn a_pending_spend_of_another_chain_is_not_signed() {
    let signer = wallet_of(0x33);
    let other = WalletKey::from_secret([0x34; 32]);
    let descriptor = Descriptor::new(1, vec![*signer.keys[0].key.public_key(), *other.key.public_key()]).unwrap();
    let lock = descriptor.lock();
    let spent = TxOut { amount: COIN, lock_type: lock.lock_type, lock_data: lock.lock_data };
    let tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [0x46; 32], prev_index: 0, witness: Vec::new() }],
        outputs: vec![TxOut { amount: COIN - 20_000, lock_type: LOCK_MLDSA65, lock_data: other.lock_data }],
    };
    let mut pending = Pending { descriptor, chain_id: [8u8; 32], tx, spent: vec![spent], signatures: BTreeMap::new() };
    assert!(pending.sign(&signer, &[7u8; 32]).is_err());
    assert!(pending.signatures.is_empty());
    assert_eq!(pending.sign(&signer, &[8u8; 32]).unwrap(), 1);
}

// A tampered pending file (a `sig` line whose key index is n or more) makes `multisig-send` fail with an error, not
// panic with an index out of bounds in `finish`; an invalid signature does not crowd out a valid one.
#[test]
fn a_signature_index_beyond_the_keys_is_an_error() {
    let a = wallet_of(0x41);
    let b = WalletKey::from_secret([0x42; 32]);
    let descriptor = Descriptor::new(1, vec![*a.keys[0].key.public_key(), *b.key.public_key()]).unwrap();
    let lock = descriptor.lock();
    let spent = TxOut { amount: COIN, lock_type: lock.lock_type, lock_data: lock.lock_data };
    let tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [0x45; 32], prev_index: 0, witness: Vec::new() }],
        outputs: vec![TxOut { amount: COIN - 20_000, lock_type: LOCK_MLDSA65, lock_data: a.keys[0].lock_data }],
    };
    let mut signatures = BTreeMap::new();
    signatures.insert((0u32, 7u8), [0u8; MLDSA65_SIG_BYTES]);
    let pending = Pending { descriptor, chain_id: [7u8; 32], tx, spent: vec![spent], signatures };
    let parsed = Pending::parse(&pending.to_text()).expect("the file parses");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| parsed.finish()));
    assert!(matches!(r, Ok(Err(_))), "finish must return an error");

    // A junk signature of key 0 and a valid one of key 1: the valid one is used.
    let mut pending = pending;
    pending.signatures.clear();
    pending.signatures.insert((0u32, 0u8), [0u8; MLDSA65_SIG_BYTES]);
    let mut b_wallet = Wallet::empty("");
    b_wallet.keys = vec![WalletKey::from_secret([0x42; 32])];
    assert_eq!(pending.sign(&b_wallet, &[7u8; 32]).unwrap(), 1);
    assert_eq!(pending.signed(), 1);
    let tx = pending.finish().expect("the valid signature of key 1 is used");
    assert!(tx.check_witness(&[7u8; 32], 0, &pending.spent[0]).is_ok());
}
