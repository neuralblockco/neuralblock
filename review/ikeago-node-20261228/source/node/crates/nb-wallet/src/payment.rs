// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! A payment to one or several recipients in one transaction, with a fee that covers its size.
//!
//! The node relays a transaction that pays at least one base unit per byte. The fee of
//! the wallet, `FEE`, covers 10,000 bytes: about 74 inputs. A payment that needs more inputs, or that has many
//! outputs, pays its size instead, so it is not refused.

use nb_chain::Transaction;
use nb_chain::tx::MAX_OUTPUTS;

use crate::wallet::{FEE, MIN_OUTPUT, OwnedUtxo, SelectError, Selection, Wallet, WalletError, build_payment, select};

/// Refuses a recipient amount below `MIN_OUTPUT`, which the network does not relay.
pub fn check_amounts<L>(payments: &[(L, u64)]) -> Result<(), WalletError> {
    match payments.iter().find(|p| p.1 < MIN_OUTPUT) {
        Some(p) => Err(WalletError::Sign(format!(
            "an amount of {} base units is below {MIN_OUTPUT}, the smallest output the network relays",
            p.1
        ))),
        None => Ok(()),
    }
}

/// Builds and signs the transaction that pays each (lock, amount) of `payments` from `utxos`, with the change to
/// `change_lock`. The fee is `FEE`, or the size of the transaction in bytes when that is larger. At most 254
/// recipients, which leaves an output for the change.
pub fn pay<L: Into<nb_chain::tx::Lock> + Copy>(
    wallet: &Wallet,
    utxos: &[OwnedUtxo],
    payments: &[(L, u64)],
    chain_id: &[u8; 32],
    change_lock: [u8; 32],
) -> Result<(Transaction, Selection), WalletError> {
    if payments.is_empty() || payments.len() >= MAX_OUTPUTS || payments.iter().any(|p| p.1 == 0) {
        return Err(WalletError::Select(SelectError::ZeroTarget));
    }
    check_amounts(payments)?;
    let target = payments
        .iter()
        .try_fold(0u64, |sum, p| sum.checked_add(p.1))
        .ok_or(WalletError::Select(SelectError::Insufficient { available: 0, needed: u64::MAX }))?;
    let mut fee = FEE;
    // A higher fee can take one more input, which makes the transaction larger: the size settles in a few rounds.
    for _ in 0..8 {
        let selection = select(utxos, target, fee).map_err(WalletError::Select)?;
        let tx = build_payment(wallet, &selection, payments, chain_id, change_lock)?;
        let size = tx.encode().len() as u64;
        if size > nb_chain::tx::MAX_TX_BYTES as u64 {
            // About 18 ML-DSA-65 inputs (5.3 KB each) fit one transaction.
            return Err(WalletError::Sign(format!(
                "the payment needs {} inputs, more than one transaction holds: pay a smaller amount first",
                selection.inputs.len()
            )));
        }
        if selection.fee >= size {
            return Ok((tx, selection));
        }
        fee = size;
    }
    Err(WalletError::Sign("the fee of the payment did not settle".into()))
}

#[cfg(test)]
mod tests {
    use nb_chain::OutPoint;
    use nb_chain::tx::LOCK_MLDSA65;

    use super::*;
    use crate::wallet::WalletKey;

    fn wallet() -> Wallet {
        let mut wallet = Wallet::empty("");
        wallet.keys = vec![WalletKey::from_secret([5u8; 32])];
        wallet
    }

    fn owned(wallet: &Wallet, n: u32, amount: u64) -> OwnedUtxo {
        OwnedUtxo {
            outpoint: OutPoint { txid: [4u8; 32], index: n },
            amount,
            lock_type: LOCK_MLDSA65,
            lock_data: wallet.keys[0].lock_data,
            height: 1,
            coinbase: false,
        }
    }

    #[test]
    fn one_transaction_pays_several_recipients_in_order() {
        let wallet = wallet();
        let change = wallet.keys[0].lock_data;
        let utxos = [owned(&wallet, 0, 1_000_000_000)];
        let payments = [([1u8; 32], 100_000_000), ([2u8; 32], 250_000_000), ([3u8; 32], MIN_OUTPUT)];
        let (tx, selection) = pay(&wallet, &utxos, &payments, &[7u8; 32], change).unwrap();
        assert_eq!(tx.outputs.len(), 4);
        for (output, payment) in tx.outputs.iter().zip(&payments) {
            assert_eq!((output.lock_data, output.amount), *payment);
        }
        assert_eq!(selection.fee, FEE);
        assert_eq!(tx.outputs[3].lock_data, change);
        assert_eq!(tx.outputs[3].amount, 1_000_000_000 - 350_000_000 - MIN_OUTPUT - FEE);
        assert!(tx.check_witness(&[7u8; 32], 0, &selection.inputs[0].as_txout()).is_ok());
    }

    // 15 ML-DSA-65 inputs make a transaction of about 80,000 bytes: the fixed fee of 10,000 base units would be
    // refused, so the payment pays its size.
    #[test]
    fn a_payment_with_many_inputs_pays_its_size() {
        let wallet = wallet();
        let utxos: Vec<OwnedUtxo> = (0..20).map(|n| owned(&wallet, n, 100_000_000)).collect();
        let payments = [([1u8; 32], 15 * 100_000_000 - 200_000)];
        let (tx, selection) = pay(&wallet, &utxos, &payments, &[7u8; 32], wallet.keys[0].lock_data).unwrap();
        let size = tx.encode().len() as u64;
        assert!(size > FEE, "the test needs a transaction larger than the fixed fee, got {size}");
        assert!(selection.fee >= size, "fee {} below one base unit per byte of {size}", selection.fee);
        let paid: u64 = tx.outputs.iter().map(|o| o.amount).sum();
        assert_eq!(paid + selection.fee, selection.inputs.iter().map(|u| u.amount).sum::<u64>());
    }

    // A payment that needs more inputs than one transaction holds (about 18) is refused with a clear error.
    #[test]
    fn a_payment_beyond_one_transaction_is_refused() {
        let wallet = wallet();
        let utxos: Vec<OwnedUtxo> = (0..30).map(|n| owned(&wallet, n, 100_000_000)).collect();
        let payments = [([1u8; 32], 25 * 100_000_000)];
        let err = pay(&wallet, &utxos, &payments, &[7u8; 32], wallet.keys[0].lock_data).unwrap_err();
        assert!(err.to_string().contains("more than one transaction holds"), "{err}");
    }

    #[test]
    fn a_payment_needs_recipients_and_amounts() {
        let wallet = wallet();
        let change = wallet.keys[0].lock_data;
        let utxos = [owned(&wallet, 0, 1_000_000_000)];
        assert!(pay::<[u8; 32]>(&wallet, &utxos, &[], &[7u8; 32], change).is_err());
        assert!(pay(&wallet, &utxos, &[([1u8; 32], 0)], &[7u8; 32], change).is_err());
        assert!(pay(&wallet, &utxos, &vec![([1u8; 32], 1); 255], &[7u8; 32], change).is_err());
        assert!(pay(&wallet, &utxos, &[([1u8; 32], 2_000_000_000)], &[7u8; 32], change).is_err());
        // Below the network's smallest relayed output.
        assert!(pay(&wallet, &utxos, &[([1u8; 32], MIN_OUTPUT - 1)], &[7u8; 32], change).is_err());
        assert!(pay(&wallet, &utxos, &[([1u8; 32], MIN_OUTPUT)], &[7u8; 32], change).is_ok());
    }
}
