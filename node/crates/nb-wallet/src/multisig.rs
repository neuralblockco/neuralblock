//! Post-quantum multisig (lock type 4): descriptors, and spends that several signers sign in turn.
//!
//! A **descriptor** is the threshold and the signers' ML-DSA-65 public keys in order; it gives the lock and the
//! `neu1p...` address. Text form, one item per line:
//!
//! ```text
//! nb-multisig 1
//! m 2
//! key <1,952-byte public key in hex>
//! key ...
//! ```
//!
//! A **pending spend** is an unsigned transaction with the outputs it spends, the chain id, the descriptor and the
//! signatures collected so far. Each signer adds signatures for the keys their wallet holds (`sign`); once every input
//! has `m` of them, `finish` builds the witnesses and checks them with the node's own routine. Text form:
//!
//! ```text
//! nb-multisig-pending 1
//! chain <chain id hex>
//! tx <unsigned transaction hex>
//! spent <amount> <lock type> <lock data hex>        (one per input, in input order)
//! sig <input> <key index> <signature hex>           (any number, in any order)
//! m 2
//! key ...                                            (the descriptor)
//! ```
//!
//! Every signer sees the outputs before signing (`summary`), and a signature covers the whole transaction and the
//! output it spends, so a file changed in transit only makes signatures that fail.

use std::collections::BTreeMap;

use nb_chain::tx::{
    LOCK_MLDSA65_MULTISIG, Lock, MLDSA65_PK_BYTES, MLDSA65_SIG_BYTES, MULTISIG_MAX_KEYS, Transaction, TxIn, TxOut,
    mldsa65_verify, multisig_depth, multisig_entry, multisig_lock_data, multisig_path,
};
use rand_core::{OsRng, RngCore};

use crate::address::encode_address;
use crate::wallet::{FEE, OwnedUtxo, Wallet, WalletError, hex, select};

fn unhex(text: &str) -> Result<Vec<u8>, String> {
    if !text.len().is_multiple_of(2) {
        return Err("odd number of hex characters".into());
    }
    if !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("not hex".into());
    }
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).map_err(|_| "not hex".into())).collect()
}

fn unhex_array<const N: usize>(text: &str) -> Result<[u8; N], String> {
    unhex(text)?.try_into().map_err(|_| format!("expected {N} bytes"))
}

/// An m-of-n multisig: the threshold and the signers' public keys, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub m: u8,
    pub keys: Vec<[u8; MLDSA65_PK_BYTES]>,
}

impl Descriptor {
    /// Checks the ranges (1 <= m <= n <= 100, m <= 16) and that no key repeats.
    pub fn new(m: u8, keys: Vec<[u8; MLDSA65_PK_BYTES]>) -> Result<Descriptor, String> {
        multisig_lock_data(m, &keys).ok_or_else(|| {
            format!(
                "a multisig needs 1 <= m <= n <= {MULTISIG_MAX_KEYS}, m <= 16 and distinct keys (m {m}, n {})",
                keys.len()
            )
        })?;
        Ok(Descriptor { m, keys })
    }

    pub fn lock(&self) -> Lock {
        Lock::new(LOCK_MLDSA65_MULTISIG, multisig_lock_data(self.m, &self.keys).expect("checked in new"))
    }

    pub fn address(&self) -> String {
        encode_address(crate::address::prefix(), self.lock())
    }

    /// Bytes of the witness of one input once `m` signers signed.
    pub fn witness_bytes(&self) -> usize {
        2 + self.m as usize * (1 + MLDSA65_PK_BYTES + MLDSA65_SIG_BYTES + 32 * multisig_depth(self.keys.len()))
    }

    fn lines(&self) -> String {
        let mut text = format!("m {}\n", self.m);
        for k in &self.keys {
            text.push_str(&format!("key {}\n", hex(k)));
        }
        text
    }

    pub fn to_text(&self) -> String {
        format!("nb-multisig 1\n{}", self.lines())
    }

    pub fn parse(text: &str) -> Result<Descriptor, String> {
        let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#'));
        if lines.next() != Some("nb-multisig 1") {
            return Err("not a multisig descriptor (first line nb-multisig 1)".into());
        }
        Descriptor::from_lines(lines)
    }

    fn from_lines<'a>(lines: impl Iterator<Item = &'a str>) -> Result<Descriptor, String> {
        let (mut m, mut keys) = (None, Vec::new());
        for line in lines {
            match line.split_once(' ') {
                Some(("m", v)) => m = Some(v.parse::<u8>().map_err(|_| "bad m")?),
                Some(("key", v)) => keys.push(unhex_array::<MLDSA65_PK_BYTES>(v)?),
                _ => {}
            }
        }
        Descriptor::new(m.ok_or("the descriptor has no m")?, keys)
    }
}

/// A spend from a multisig lock waiting for signatures.
#[derive(Clone, Debug)]
pub struct Pending {
    pub descriptor: Descriptor,
    pub chain_id: [u8; 32],
    /// The transaction without witnesses.
    pub tx: Transaction,
    /// The output each input spends, in input order.
    pub spent: Vec<TxOut>,
    /// Signatures by (input, key index).
    pub signatures: BTreeMap<(u32, u8), [u8; MLDSA65_SIG_BYTES]>,
}

impl Pending {
    /// Builds the spend of `utxos` of the descriptor's lock that pays `payments` (any address types) with the change
    /// back to the multisig. The fee is `FEE`, or the size of the signed transaction in bytes when that is larger.
    pub fn pay<L: Into<Lock> + Copy>(
        descriptor: &Descriptor,
        utxos: &[OwnedUtxo],
        payments: &[(L, u64)],
        chain_id: [u8; 32],
    ) -> Result<Pending, WalletError> {
        let lock = descriptor.lock();
        crate::payment::check_amounts(payments)?;
        let target = payments
            .iter()
            .try_fold(0u64, |sum, p| sum.checked_add(p.1))
            .filter(|t| *t > 0)
            .ok_or(WalletError::Select(crate::wallet::SelectError::ZeroTarget))?;
        let mine: Vec<OwnedUtxo> =
            utxos.iter().filter(|u| u.lock_type == lock.lock_type && u.lock_data == lock.lock_data).cloned().collect();
        let mut fee = FEE;
        for _ in 0..8 {
            let selection = select(&mine, target, fee).map_err(WalletError::Select)?;
            let inputs = selection
                .inputs
                .iter()
                .map(|u| TxIn { prev_txid: u.outpoint.txid, prev_index: u.outpoint.index, witness: Vec::new() })
                .collect();
            let mut outputs: Vec<TxOut> = payments
                .iter()
                .map(|&(l, amount)| {
                    let l = l.into();
                    TxOut { amount, lock_type: l.lock_type, lock_data: l.lock_data }
                })
                .collect();
            if selection.change > 0 {
                outputs.push(TxOut { amount: selection.change, lock_type: lock.lock_type, lock_data: lock.lock_data });
            }
            let tx = Transaction { version: 1, inputs, outputs };
            // Each witness length prefix grows from 1 to 3 bytes.
            let size = (tx.encode().len() + selection.inputs.len() * (descriptor.witness_bytes() + 2)) as u64;
            if size > nb_chain::tx::MAX_TX_BYTES as u64 {
                return Err(WalletError::Sign(format!(
                    "the spend needs {} inputs of {} bytes each, more than one transaction holds",
                    selection.inputs.len(),
                    descriptor.witness_bytes()
                )));
            }
            if selection.fee >= size {
                let spent = selection.inputs.iter().map(OwnedUtxo::as_txout).collect();
                return Ok(Pending {
                    descriptor: descriptor.clone(),
                    chain_id,
                    tx,
                    spent,
                    signatures: BTreeMap::new(),
                });
            }
            fee = size;
        }
        Err(WalletError::Sign("the fee of the spend did not settle".into()))
    }

    /// Checks the spend before anyone signs it: the file is for the chain `chain_id` (the node's), it has one spent
    /// output per input, and every input spends an output of this descriptor's lock. A file that fails could make a
    /// signer sign something else, such as a coin of their own single key, whose signature an attacker would complete.
    pub fn check(&self, chain_id: &[u8; 32]) -> Result<(), WalletError> {
        if &self.chain_id != chain_id {
            return Err(WalletError::Sign("the pending spend is for another chain".into()));
        }
        if self.spent.len() != self.tx.inputs.len() || self.tx.inputs.is_empty() {
            return Err(WalletError::Sign("the pending spend needs one spent output per input".into()));
        }
        let lock = self.descriptor.lock();
        if let Some(i) = self.spent.iter().position(|s| s.lock_type != lock.lock_type || s.lock_data != lock.lock_data)
        {
            return Err(WalletError::Sign(format!("input {i} does not spend an output of this multisig")));
        }
        Ok(())
    }

    /// The inputs as `(outpoint txid, index, amount, address of the spent output)`, for a signer to read.
    pub fn inputs(&self) -> Vec<([u8; 32], u32, u64, String)> {
        self.tx
            .inputs
            .iter()
            .zip(&self.spent)
            .map(|(i, s)| {
                (
                    i.prev_txid,
                    i.prev_index,
                    s.amount,
                    encode_address(crate::address::prefix(), Lock::new(s.lock_type, s.lock_data)),
                )
            })
            .collect()
    }

    /// The fee: spent amounts minus outputs (`None` when the outputs are larger).
    pub fn fee(&self) -> Option<u64> {
        let spent: u128 = self.spent.iter().map(|s| s.amount as u128).sum();
        let out: u128 = self.tx.outputs.iter().map(|o| o.amount as u128).sum();
        spent.checked_sub(out).and_then(|f| u64::try_from(f).ok())
    }

    /// Adds a signature on every input for each descriptor key that `wallet` holds, after `check` against the chain
    /// `chain_id`; returns how many were added.
    pub fn sign(&mut self, wallet: &Wallet, chain_id: &[u8; 32]) -> Result<usize, WalletError> {
        self.check(chain_id)?;
        let mut added = 0;
        for (index, public) in self.descriptor.keys.iter().enumerate() {
            let Some(key) = wallet.keys.iter().find(|k| k.key.public_key() == public) else { continue };
            for (input, spent) in self.spent.iter().enumerate() {
                let message = self.tx.sighash(&self.chain_id, input as u32, spent);
                let mut rnd = [0u8; 32];
                OsRng.fill_bytes(&mut rnd);
                if self.signatures.insert((input as u32, index as u8), key.key.sign(&message, rnd)).is_none() {
                    added += 1;
                }
            }
        }
        Ok(added)
    }

    /// The signatures of `input` that verify, in key order: a key index below n and a valid ML-DSA-65 signature of
    /// the input's signature message by that key. Others (from a damaged or tampered file) are ignored, so they cannot
    /// take the place of valid ones.
    fn valid_signatures(&self, input: usize) -> Vec<(u8, &[u8; MLDSA65_SIG_BYTES])> {
        let Some(spent) = self.spent.get(input) else { return Vec::new() };
        if input >= self.tx.inputs.len() {
            return Vec::new();
        }
        let message = self.tx.sighash(&self.chain_id, input as u32, spent);
        self.signatures
            .range((input as u32, 0)..=(input as u32, u8::MAX))
            .filter(|((_, i), s)| {
                self.descriptor.keys.get(*i as usize).is_some_and(|key| mldsa65_verify(key, &message, s))
            })
            .map(|((_, i), s)| (*i, s))
            .collect()
    }

    /// The number of valid signatures of the input that has the fewest.
    pub fn signed(&self) -> usize {
        (0..self.spent.len()).map(|input| self.valid_signatures(input).len()).min().unwrap_or(0)
    }

    /// The signed transaction: on every input the first `m` valid signatures in key order, each witness checked by the
    /// node's routine. Fails when a signature names a key index of n or more or an input that does not exist (a
    /// damaged file), when an input has fewer than `m` valid signatures, or when a witness does not verify.
    pub fn finish(&self) -> Result<Transaction, WalletError> {
        if self.spent.len() != self.tx.inputs.len() {
            return Err(WalletError::Sign("the pending spend needs one spent output per input".into()));
        }
        let n = self.descriptor.keys.len();
        if let Some((input, index)) =
            self.signatures.keys().find(|(input, index)| *index as usize >= n || *input as usize >= self.spent.len())
        {
            return Err(WalletError::Sign(format!(
                "a signature names key {index} of input {input}; the multisig has {n} keys and {} inputs",
                self.spent.len()
            )));
        }
        let mut tx = self.tx.clone();
        let m = self.descriptor.m as usize;
        for (input, spent) in self.spent.iter().enumerate() {
            let sigs: Vec<(u8, &[u8; MLDSA65_SIG_BYTES])> = self.valid_signatures(input).into_iter().take(m).collect();
            if sigs.len() < m {
                return Err(WalletError::Sign(format!("input {input} has {} of {m} signatures", sigs.len())));
            }
            let mut witness = vec![self.descriptor.m, self.descriptor.keys.len() as u8];
            for (i, sig) in sigs {
                let path = multisig_path(&self.descriptor.keys, i as usize);
                witness.extend(multisig_entry(i, &self.descriptor.keys[i as usize], sig, &path));
            }
            tx.inputs[input].witness = witness;
            tx.check_witness(&self.chain_id, input as u32, spent).map_err(|e| WalletError::Sign(e.to_string()))?;
        }
        Ok(tx)
    }

    /// The outputs as lines `address amount`, for a signer to read before signing.
    pub fn summary(&self) -> Vec<(String, u64)> {
        self.tx
            .outputs
            .iter()
            .map(|o| (encode_address(crate::address::prefix(), Lock::new(o.lock_type, o.lock_data)), o.amount))
            .collect()
    }

    pub fn to_text(&self) -> String {
        let mut text = format!("nb-multisig-pending 1\nchain {}\ntx {}\n", hex(&self.chain_id), hex(&self.tx.encode()));
        for s in &self.spent {
            text.push_str(&format!("spent {} {} {}\n", s.amount, s.lock_type, hex(&s.lock_data)));
        }
        for ((input, index), sig) in &self.signatures {
            text.push_str(&format!("sig {input} {index} {}\n", hex(sig)));
        }
        text.push_str(&self.descriptor.lines());
        text
    }

    pub fn parse(text: &str) -> Result<Pending, String> {
        let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
        if lines.first() != Some(&"nb-multisig-pending 1") {
            return Err("not a pending multisig spend (first line nb-multisig-pending 1)".into());
        }
        let (mut chain_id, mut tx, mut spent, mut signatures) = (None, None, Vec::new(), BTreeMap::new());
        for line in &lines[1..] {
            let parts: Vec<&str> = line.split(' ').collect();
            match parts.as_slice() {
                ["chain", h] => chain_id = Some(unhex_array::<32>(h)?),
                ["tx", h] => tx = Some(Transaction::decode(&unhex(h)?)?),
                ["spent", amount, lock_type, data] => spent.push(TxOut {
                    amount: amount.parse().map_err(|_| "bad amount")?,
                    lock_type: lock_type.parse().map_err(|_| "bad lock type")?,
                    lock_data: unhex_array::<32>(data)?,
                }),
                ["sig", input, index, h] => {
                    let key = (input.parse().map_err(|_| "bad input")?, index.parse().map_err(|_| "bad index")?);
                    signatures.insert(key, unhex_array::<MLDSA65_SIG_BYTES>(h)?);
                }
                _ => {}
            }
        }
        let descriptor = Descriptor::from_lines(lines[1..].iter().copied())?;
        let tx: Transaction = tx.ok_or("no tx line")?;
        if spent.len() != tx.inputs.len() {
            return Err("one spent line per input is needed".into());
        }
        Ok(Pending { descriptor, chain_id: chain_id.ok_or("no chain line")?, tx, spent, signatures })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wallet::WalletKey;
    use nb_chain::OutPoint;
    use nb_chain::tx::LOCK_MLDSA65;

    fn wallet_of(seed: u8) -> Wallet {
        let mut wallet = Wallet::empty("");
        wallet.keys = vec![WalletKey::from_secret([seed; 32])];
        wallet
    }

    // A 2-of-3 spend goes through text between signers: one signature is not enough, two are; the change returns to
    // the multisig and the signed transaction passes the node's check.
    #[test]
    fn two_of_three_signers_spend_through_the_pending_file() {
        let wallets: Vec<Wallet> = (1..=3).map(wallet_of).collect();
        let keys = wallets.iter().map(|w| *w.keys[0].key.public_key()).collect();
        let descriptor = Descriptor::new(2, keys).unwrap();
        assert!(descriptor.address().starts_with("neu1p"));
        assert_eq!(Descriptor::parse(&descriptor.to_text()).unwrap(), descriptor);
        let lock = descriptor.lock();
        let utxo = OwnedUtxo {
            outpoint: OutPoint { txid: [4u8; 32], index: 0 },
            amount: 1_000_000_000,
            lock_type: lock.lock_type,
            lock_data: lock.lock_data,
            height: 1,
            coinbase: false,
        };
        let recipient = Lock::new(LOCK_MLDSA65, [8u8; 32]);
        let mut pending = Pending::pay(&descriptor, &[utxo], &[(recipient, 300_000_000)], [7u8; 32]).unwrap();
        assert_eq!(pending.summary()[0].1, 300_000_000);
        assert_eq!(pending.tx.outputs[1].lock_type, LOCK_MLDSA65_MULTISIG);
        assert_eq!(pending.sign(&wallets[2], &[7u8; 32]).unwrap(), 1);
        assert!(pending.finish().is_err(), "one of two signatures");
        let mut pending = Pending::parse(&pending.to_text()).unwrap();
        assert_eq!(pending.sign(&wallet_of(9), &[7u8; 32]).unwrap(), 0, "a stranger's wallet adds nothing");
        assert_eq!(pending.sign(&wallets[0], &[7u8; 32]).unwrap(), 1);
        assert_eq!(pending.signed(), 2);
        let tx = Pending::parse(&pending.to_text()).unwrap().finish().unwrap();
        assert!(tx.check_witness(&[7u8; 32], 0, &pending.spent[0]).is_ok());
        let fee = 1_000_000_000 - tx.outputs.iter().map(|o| o.amount).sum::<u64>();
        assert!(fee >= tx.encode().len() as u64, "the fee pays the size");
        assert!(Descriptor::new(2, vec![*wallets[0].keys[0].key.public_key(); 2]).is_err(), "a repeated key");
    }

    // Files shared with the desktop treasury wallet. The desktop's extra descriptor lines (network,
    // name, member) are ignored here. With NB_MULTISIG_VECTOR_DIR set, the test writes a descriptor and a pending spend
    // signed by key 2 for the desktop's flow test to read; when the desktop has written `pending-desktop.txt` there
    // (signed by its own key), the spend is checked and finished here.
    #[test]
    fn files_shared_with_the_desktop_wallet() {
        let wallets: Vec<Wallet> = (1..=3).map(wallet_of).collect();
        let keys = wallets.iter().map(|w| *w.keys[0].key.public_key()).collect();
        let descriptor = Descriptor::new(2, keys).unwrap();
        let desktop =
            format!("nb-multisig 1\nnetwork testnet\nname Foundation reserve\nmember 0 Alice\n{}", descriptor.lines());
        assert_eq!(Descriptor::parse(&desktop).unwrap(), descriptor);
        let Ok(dir) = std::env::var("NB_MULTISIG_VECTOR_DIR") else { return };
        let dir = std::path::Path::new(&dir);
        std::fs::create_dir_all(dir).unwrap();
        let lock = descriptor.lock();
        let utxo = OwnedUtxo {
            outpoint: OutPoint { txid: [4u8; 32], index: 0 },
            amount: 1_000_000_000,
            lock_type: lock.lock_type,
            lock_data: lock.lock_data,
            height: 1,
            coinbase: false,
        };
        let recipient = Lock::new(LOCK_MLDSA65, [8u8; 32]);
        let mut pending = Pending::pay(&descriptor, &[utxo], &[(recipient, 300_000_000)], [7u8; 32]).unwrap();
        assert_eq!(pending.sign(&wallets[2], &[7u8; 32]).unwrap(), 1);
        std::fs::write(dir.join("descriptor.txt"), descriptor.to_text()).unwrap();
        std::fs::write(dir.join("pending-cli.txt"), pending.to_text()).unwrap();
        if let Ok(text) = std::fs::read_to_string(dir.join("pending-desktop.txt")) {
            let from_desktop = Pending::parse(&text).unwrap();
            from_desktop.check(&[7u8; 32]).unwrap();
            assert_eq!(from_desktop.signed(), 2);
            let tx = from_desktop.finish().unwrap();
            assert!(tx.check_witness(&[7u8; 32], 0, &from_desktop.spent[0]).is_ok());
        }
    }
}
