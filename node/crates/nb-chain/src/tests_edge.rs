//! Edge cases of the chain rules on regtest parameters (profile R), in the manner of Bitcoin Core's `feature_block`
//! and `p2p_invalid_tx`: coinbase maturity at its boundary, the 10% treasury share and the epoch boundary,
//! duplicate inputs (CVE-2018-17144), value overflow and zero or unknown outputs, spends of outputs created in the same
//! block, the coinbase claim of fees, multisig limits and malleability (wrong leaf, reused signature, key order, tree
//! sizes at powers of two), history-tree proofs at the first, last and power-of-two leaves, share records bound to
//! their round, and the lane-run rule across a lane generation.

use nb_block::Target;

use crate::block::{Block, ShareRecord};
use crate::demo;
use crate::history::{HistNode, History, prove, verify};
use crate::model::ProofError;
use crate::params::{
    COINBASE_MATURITY, FIRST_EPOCH_BLOCKS, FIRST_REWARD, share_target, subsidy, treasury,
};
use crate::state::{ChainError, ChainState, OutPoint};
use crate::tx::{
    LOCK_MLDSA65, LOCK_MLDSA65_MULTISIG, MLDSA65_PK_BYTES, MULTISIG_MAX_KEYS, MULTISIG_MAX_SIGS, MlDsa65Key,
    Transaction, TxIn, TxOut, multisig_depth, multisig_entry, multisig_lock_data, multisig_path,
};
use crate::work::Work;

const T0: u64 = 1_900_000_000;

fn state() -> ChainState {
    let mut s = demo::regtest_state(demo::regtest_params_no_growth(T0));
    s.verify_pow = false;
    s
}

/// Mines and connects a block on lane 0 with `txs`; the error leaves the state unchanged.
fn try_next(s: &mut ChainState, txs: Vec<Transaction>) -> Result<Block, ChainError> {
    let (b, _) = demo::mine(s, 0, txs, vec![], 600, 0);
    s.connect_block(&b).map(|()| b)
}

/// Connects a block whose miner output pays `sk`; returns the outpoint of that output.
fn pay_coinbase_to(s: &mut ChainState, sk: &MlDsa65Key) -> OutPoint {
    let (mut b, _) = demo::mine(s, 0, vec![], vec![], 600, 0);
    b.txs[0].outputs[0].lock_data = sk.lock_data();
    b.seal();
    s.connect_block(&b).expect("coinbase block");
    OutPoint { txid: b.txs[0].txid(), index: 0 }
}

/// A version-1 transaction spending `inputs` (whose outputs are `spent`, in order) to `outputs`, every input signed by
/// `sk` (deterministic ML-DSA-65).
fn signed(
    chain_id: &[u8; 32],
    sk: &MlDsa65Key,
    inputs: &[OutPoint],
    spent: &[TxOut],
    outputs: Vec<TxOut>,
) -> Transaction {
    let mut tx = Transaction {
        version: 1,
        inputs: inputs
            .iter()
            .map(|op| TxIn { prev_txid: op.txid, prev_index: op.index, witness: Vec::new() })
            .collect(),
        outputs,
    };
    for (i, out) in spent.iter().enumerate() {
        let msg = tx.sighash(chain_id, i as u32, out);
        tx.inputs[i].witness = sk.witness(&msg, [0u8; 32]);
    }
    tx
}

fn out(amount: u64, sk: &MlDsa65Key) -> TxOut {
    TxOut { amount, lock_type: LOCK_MLDSA65, lock_data: sk.lock_data() }
}

// Coinbase maturity (200): an output of block h is spendable from height h + 200 on, not at h + 199; checked on two
// outputs one block apart so that one height sees one mature and one immature output.
#[test]
fn coinbase_maturity_at_its_boundary() {
    let sk = MlDsa65Key::from_seed([31; 32]);
    let mut s = state();
    let op1 = pay_coinbase_to(&mut s, &sk); // height 1
    let op2 = pay_coinbase_to(&mut s, &sk); // height 2
    let amount = s.utxo(&op1).unwrap().amount;
    while s.height() < COINBASE_MATURITY - 1 {
        try_next(&mut s, vec![]).unwrap();
    }
    let spend = |s: &ChainState, op: OutPoint| {
        let spent = s.utxo(&op).expect("utxo").as_txout();
        signed(&s.chain_id, &sk, &[op], &[spent], vec![out(amount - 10_000, &sk)])
    };
    // Height 200: the output of block 1 has 199 confirmations.
    let early = spend(&s, op1);
    assert!(matches!(try_next(&mut s, vec![early]), Err(ChainError::Immature(op)) if op == op1));
    try_next(&mut s, vec![]).unwrap();
    // Height 201: block 1's output is mature (200), block 2's is not (199).
    let (first, second) = (spend(&s, op1), spend(&s, op2));
    assert!(matches!(try_next(&mut s, vec![second.clone()]), Err(ChainError::Immature(op)) if op == op2));
    try_next(&mut s, vec![first]).expect("200 confirmations are enough");
    // Height 202: block 2's output is mature.
    try_next(&mut s, vec![second]).expect("block 2's output at 200 confirmations");
    assert!(s.conservation());
}

// Transaction rules that need the UTXO set, each refused without changing the state: duplicate inputs in one
// transaction (CVE-2018-17144), the same output spent by two transactions of a block, outputs above inputs even when
// their sum overflows u64, zero-amount and unknown-type outputs, a spend of an output created in the same block, and a
// coinbase that claims one base unit more than the subsidy plus the fees.
#[test]
fn duplicate_inputs_overflow_and_in_block_spends_are_refused() {
    let sk = MlDsa65Key::from_seed([32; 32]);
    let mut s = state();
    let op = pay_coinbase_to(&mut s, &sk);
    let amount = s.utxo(&op).unwrap().amount;
    while s.height() < COINBASE_MATURITY {
        try_next(&mut s, vec![]).unwrap();
    }
    let spent = s.utxo(&op).unwrap().as_txout();
    let id = s.chain_id;
    let (height, utxos) = (s.height(), s.utxos().len());

    // One transaction spending the same output twice, both signatures valid: the inputs would count it twice.
    let dup = signed(&id, &sk, &[op, op], &[spent.clone(), spent.clone()], vec![out(2 * amount - 10_000, &sk)]);
    assert!(matches!(try_next(&mut s, vec![dup]), Err(ChainError::DoubleSpend(o)) if o == op));
    // Two transactions of one block spending the same output.
    let a = signed(&id, &sk, &[op], std::slice::from_ref(&spent), vec![out(amount - 10_000, &sk)]);
    let b = signed(&id, &sk, &[op], std::slice::from_ref(&spent), vec![out(amount - 20_000, &sk)]);
    assert!(matches!(try_next(&mut s, vec![a.clone(), b]), Err(ChainError::DoubleSpend(_))));
    // Outputs whose sum overflows u64: compared as u128, refused as above the inputs (no wrap-around).
    let overflow = signed(&id, &sk, &[op], std::slice::from_ref(&spent), vec![out(u64::MAX, &sk), out(u64::MAX, &sk)]);
    assert!(matches!(try_next(&mut s, vec![overflow]), Err(ChainError::BadBody(_))));
    let one_over = signed(&id, &sk, &[op], std::slice::from_ref(&spent), vec![out(amount + 1, &sk)]);
    assert!(matches!(try_next(&mut s, vec![one_over]), Err(ChainError::BadBody(_))));
    // A zero-amount output and an output of a lock type that does not exist (1, the removed Ed25519 type).
    let zero = signed(&id, &sk, &[op], std::slice::from_ref(&spent), vec![out(0, &sk), out(amount - 10_000, &sk)]);
    assert!(matches!(try_next(&mut s, vec![zero]), Err(ChainError::BadBody(_))));
    let unknown = TxOut { amount: amount - 10_000, lock_type: 1, lock_data: sk.lock_data() };
    let legacy = signed(&id, &sk, &[op], std::slice::from_ref(&spent), vec![unknown]);
    assert!(matches!(try_next(&mut s, vec![legacy]), Err(ChainError::BadBody(_))));
    // A spend of an output created earlier in the same block: checked against the UTXO set before the block.
    let child_op = OutPoint { txid: a.txid(), index: 0 };
    let child = signed(&id, &sk, &[child_op], &[a.outputs[0].clone()], vec![out(amount - 30_000, &sk)]);
    assert!(matches!(try_next(&mut s, vec![a.clone(), child]), Err(ChainError::UnknownInput(o)) if o == child_op));
    // A transaction with no input, and one of version 2.
    let mut no_input = a.clone();
    no_input.inputs.clear();
    assert!(matches!(try_next(&mut s, vec![no_input]), Err(ChainError::BadBody(_))));
    let mut v2 = a.clone();
    v2.version = 2;
    assert!(matches!(try_next(&mut s, vec![v2]), Err(ChainError::BadBody(_))));
    assert_eq!((s.height(), s.utxos().len()), (height, utxos), "every refusal left the state unchanged");
    assert!(s.conservation());

    // The coinbase may claim the subsidy plus the fees (10,000) and not one base unit more.
    let (mut over, _) = demo::mine(&s, 0, vec![a.clone()], vec![], 600, 0);
    over.txs[0].outputs[0].amount += 10_001;
    over.seal();
    assert!(matches!(s.connect_block(&over), Err(ChainError::RewardTooHigh)));
    let (mut exact, _) = demo::mine(&s, 0, vec![a], vec![], 600, 0);
    exact.txs[0].outputs[0].amount += 10_000;
    exact.seal();
    s.connect_block(&exact).expect("the coinbase claims exactly the subsidy and the fees");
    assert_eq!(s.fees_total(), 10_000);
    assert!(s.conservation());
}

// Emission edges: the treasury takes 10 % of every block at every height, never more than the reward for any amount, and
// exactly 2,099,663.18111232 NEU in all; the first epoch boundary multiplies the subsidy by 3/5; far heights pay nothing.
#[test]
fn treasury_is_ten_percent_and_epoch_boundaries() {
    // 10% of every block, at every height.
    for h in [0, 1, 5_000, 5_001, 1_000_000, u32::MAX] {
        assert_eq!(treasury(h, FIRST_REWARD), 750_000_000, "height {h}");
    }
    assert_eq!(treasury(1, FIRST_REWARD), FIRST_REWARD / 10);
    for reward in [0u64, 1, 9, 10, 19, 20, 21, FIRST_REWARD, u64::MAX] {
        for h in [0, 1, 5_000, 5_001, u32::MAX] {
            assert!(treasury(h, reward) <= reward, "treasury above the reward at {h}");
        }
    }
    assert_eq!(treasury(5_000, 9), 0, "rounds down");
    assert_eq!(treasury(5_001, 19), 1, "rounds down");
    // The treasury's whole share over the life of the chain: exactly 2,099,663.18111232 NEU.
    let (mut total, mut len, mut reward) = (0u128, FIRST_EPOCH_BLOCKS, FIRST_REWARD);
    while reward > 0 {
        total += len as u128 * treasury(0, reward) as u128;
        reward = reward * 3 / 5;
        len = (2 * len).min(FIRST_EPOCH_BLOCKS << 10);
    }
    assert_eq!(total, 209_966_318_111_232);
    let first = FIRST_EPOCH_BLOCKS as u32;
    assert_eq!(subsidy(first - 1), FIRST_REWARD);
    assert_eq!(subsidy(first), FIRST_REWARD * 3 / 5);
    assert_eq!(subsidy(first + 2 * first - 1), FIRST_REWARD * 3 / 5, "the second epoch is twice as long");
    assert_eq!(subsidy(first + 2 * first), FIRST_REWARD * 3 / 5 * 3 / 5);
    assert_eq!(subsidy(u32::MAX), 0);
}

// The treasury output must be exactly the network's lock and amount at index 1: 5 % instead of 10 % is refused.
#[test]
fn a_coinbase_paying_less_than_the_treasury_share_is_refused() {
    let mut s = state();
    try_next(&mut s, vec![]).unwrap();
    let h = s.height() + 1;
    let (mut b, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    let t = treasury(h, subsidy(h));
    assert_eq!(b.txs[0].outputs[1].amount, t);
    b.txs[0].outputs[1].amount = subsidy(h) / 20;
    b.txs[0].outputs[0].amount += t - subsidy(h) / 20;
    b.seal();
    assert!(matches!(s.connect_block(&b), Err(ChainError::BadCoinbase(_))));
    let (mut swapped, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    swapped.txs[0].outputs.swap(0, 1);
    swapped.seal();
    assert!(matches!(s.connect_block(&swapped), Err(ChainError::BadCoinbase(_))), "the treasury output is index 1");
}

fn keys(n: usize, salt: u8) -> Vec<MlDsa65Key> {
    (0..n).map(|i| MlDsa65Key::from_seed([salt.wrapping_add(i as u8); 32])).collect()
}

fn pks(keys: &[MlDsa65Key]) -> Vec<[u8; MLDSA65_PK_BYTES]> {
    keys.iter().map(|k| *k.public_key()).collect()
}

/// A multisig witness declaring `m` of `n`, with one entry per `(index in the tree, key that signs)`, each with the path
/// of its index in the tree of `tree`.
fn msig(m: u8, tree: &[[u8; MLDSA65_PK_BYTES]], entries: &[(usize, &MlDsa65Key)], msg: &[u8; 32]) -> Vec<u8> {
    let mut w = vec![m, tree.len() as u8];
    for (i, k) in entries {
        w.extend(multisig_entry(*i as u8, k.public_key(), &k.sign(msg, [0u8; 32]), &multisig_path(tree, *i)));
    }
    w
}

fn msig_spend(lock_data: [u8; 32]) -> (Transaction, TxOut) {
    let spent = TxOut { amount: 50_000, lock_type: LOCK_MLDSA65_MULTISIG, lock_data };
    let tx = Transaction {
        version: 1,
        inputs: vec![
            TxIn { prev_txid: [1u8; 32], prev_index: 0, witness: Vec::new() },
            TxIn { prev_txid: [1u8; 32], prev_index: 1, witness: Vec::new() },
        ],
        outputs: vec![TxOut { amount: 40_000, lock_type: LOCK_MLDSA65, lock_data: [0u8; 32] }],
    };
    (tx, spent)
}

fn with_witness(tx: &Transaction, w: Vec<u8>) -> Transaction {
    let mut t = tx.clone();
    t.inputs[0].witness = w;
    t
}

// Multisig parameters come from the witness but are committed by the lock: m = 0, n = 0, m > n, n > 100 and m > 16
// are refused before any signature, as are a witness of two bytes and one with a trailing byte.
#[test]
fn multisig_parameter_limits_in_the_witness() {
    let ks = keys(3, 50);
    let tree = pks(&ks);
    let lock = multisig_lock_data(2, &tree).unwrap();
    let (tx, spent) = msig_spend(lock);
    let chain = [8u8; 32];
    let msg = tx.sighash(&chain, 0, &spent);
    let good = msig(2, &tree, &[(0, &ks[0]), (1, &ks[1])], &msg);
    assert!(with_witness(&tx, good.clone()).check_witness(&chain, 0, &spent).is_ok());
    for (m, n) in [(0u8, 3u8), (2, 0), (4, 3), (2, (MULTISIG_MAX_KEYS + 1) as u8), ((MULTISIG_MAX_SIGS + 1) as u8, 20)]
    {
        let mut w = good.clone();
        w[0] = m;
        w[1] = n;
        assert!(with_witness(&tx, w).check_witness(&chain, 0, &spent).is_err(), "m {m} n {n}");
    }
    assert!(with_witness(&tx, vec![2, 3]).check_witness(&chain, 0, &spent).is_err(), "no entries");
    assert!(with_witness(&tx, vec![2]).check_witness(&chain, 0, &spent).is_err(), "one byte");
    let mut longer = good.clone();
    longer.push(0);
    assert!(with_witness(&tx, longer).check_witness(&chain, 0, &spent).is_err(), "a trailing byte");
    // The declared m must be the lock's: a 1-of-3 witness of the same keys does not match a 2-of-3 lock.
    let one = msig(1, &tree, &[(0, &ks[0])], &msg);
    assert!(with_witness(&tx, one).check_witness(&chain, 0, &spent).is_err(), "another threshold");
    // m > 16 cannot be locked at all.
    let many = keys(17, 70);
    assert!(multisig_lock_data(17, &pks(&many)).is_none());
    assert!(multisig_lock_data(16, &pks(&many)).is_some());
}

// A signer must sit at its own leaf: a key presented at another index (with that index's path), an index at or past
// n (a padding leaf of the tree), and a valid key of another tree are refused.
#[test]
fn multisig_wrong_leaf_and_padding_index_are_refused() {
    let ks = keys(3, 90);
    let tree = pks(&ks);
    let lock = multisig_lock_data(1, &tree).unwrap();
    let (tx, spent) = msig_spend(lock);
    let chain = [8u8; 32];
    let msg = tx.sighash(&chain, 0, &spent);
    for (i, k) in ks.iter().enumerate().take(3) {
        assert!(with_witness(&tx, msig(1, &tree, &[(i, k)], &msg)).check_witness(&chain, 0, &spent).is_ok());
    }
    // Key 1 at index 0, with index 0's path.
    assert!(with_witness(&tx, msig(1, &tree, &[(0, &ks[1])], &msg)).check_witness(&chain, 0, &spent).is_err());
    // Index 3 is the zero padding leaf of a 3-key tree (4 leaves): never a signer.
    let mut padded = vec![1u8, 3];
    let path = multisig_path(&tree, 2); // a path of the right length
    padded.extend(multisig_entry(3, ks[2].public_key(), &ks[2].sign(&msg, [0u8; 32]), &path));
    assert!(with_witness(&tx, padded).check_witness(&chain, 0, &spent).is_err());
    let outsider = MlDsa65Key::from_seed([200; 32]);
    let mut foreign = tree.clone();
    foreign[0] = *outsider.public_key();
    assert!(with_witness(&tx, msig(1, &foreign, &[(0, &outsider)], &msg)).check_witness(&chain, 0, &spent).is_err());
}

// Signatures cannot be reused: one signer's signature under another signer's key, the signature of input 1 on input 0,
// a witness of one output on another output of the same lock and amount at another index, and a witness for one chain
// on another all fail.
#[test]
fn multisig_signatures_cannot_be_reused() {
    let ks = keys(3, 110);
    let tree = pks(&ks);
    let lock = multisig_lock_data(2, &tree).unwrap();
    let (tx, spent) = msig_spend(lock);
    let chain = [8u8; 32];
    let msg0 = tx.sighash(&chain, 0, &spent);
    let msg1 = tx.sighash(&chain, 1, &spent);
    assert_ne!(msg0, msg1, "the input index is signed");
    // Key 0's entry carrying key 1's signature.
    let mut w = vec![2u8, 3];
    w.extend(multisig_entry(0, ks[0].public_key(), &ks[1].sign(&msg0, [0u8; 32]), &multisig_path(&tree, 0)));
    w.extend(multisig_entry(1, ks[1].public_key(), &ks[1].sign(&msg0, [0u8; 32]), &multisig_path(&tree, 1)));
    assert!(with_witness(&tx, w).check_witness(&chain, 0, &spent).is_err());
    // Input 1's witness on input 0.
    let for_input1 = msig(2, &tree, &[(0, &ks[0]), (2, &ks[2])], &msg1);
    let mut moved = tx.clone();
    moved.inputs[1].witness = for_input1.clone();
    assert!(moved.check_witness(&chain, 1, &spent).is_ok());
    assert!(with_witness(&tx, for_input1).check_witness(&chain, 0, &spent).is_err());
    // Another output (amount) of the same lock, and another chain.
    let other = TxOut { amount: spent.amount + 1, ..spent.clone() };
    let good = msig(2, &tree, &[(0, &ks[0]), (2, &ks[2])], &msg0);
    assert!(with_witness(&tx, good.clone()).check_witness(&chain, 0, &spent).is_ok());
    assert!(with_witness(&tx, good.clone()).check_witness(&chain, 0, &other).is_err());
    assert!(with_witness(&tx, good).check_witness(&[9u8; 32], 0, &spent).is_err());
}

// The key order is part of the lock: the same keys in another order give another lock, and a spend built on the
// other order does not open it.
#[test]
fn multisig_key_order_is_committed() {
    let ks = keys(3, 130);
    let tree = pks(&ks);
    let swapped_keys = [&ks[1], &ks[0], &ks[2]];
    let swapped: Vec<[u8; MLDSA65_PK_BYTES]> = swapped_keys.iter().map(|k| *k.public_key()).collect();
    let lock = multisig_lock_data(2, &tree).unwrap();
    assert_ne!(lock, multisig_lock_data(2, &swapped).unwrap());
    let (tx, spent) = msig_spend(lock);
    let chain = [8u8; 32];
    let msg = tx.sighash(&chain, 0, &spent);
    let wrong = msig(2, &swapped, &[(0, swapped_keys[0]), (1, swapped_keys[1])], &msg);
    assert!(with_witness(&tx, wrong).check_witness(&chain, 0, &spent).is_err());
    let right = msig(2, &tree, &[(0, &ks[0]), (1, &ks[1])], &msg);
    assert!(with_witness(&tx, right).check_witness(&chain, 0, &spent).is_ok());
}

// Trees at and around powers of two (1, 2, 3, 4, 5, 8, 9, 16, 17 keys): the first and the last key each sign; the
// witness length follows the depth.
#[test]
fn multisig_tree_sizes_around_powers_of_two() {
    let chain = [8u8; 32];
    for n in [1usize, 2, 3, 4, 5, 8, 9, 16, 17] {
        let ks = keys(n, 150);
        let tree = pks(&ks);
        let lock = multisig_lock_data(1, &tree).unwrap();
        let (tx, spent) = msig_spend(lock);
        let msg = tx.sighash(&chain, 0, &spent);
        for i in [0, n - 1] {
            let w = msig(1, &tree, &[(i, &ks[i])], &msg);
            assert_eq!(w.len(), 2 + 1 + 1952 + 3309 + 32 * multisig_depth(n), "n {n}");
            assert!(with_witness(&tx, w).check_witness(&chain, 0, &spent).is_ok(), "n {n}, signer {i}");
        }
    }
}

fn hleaf(i: u64) -> HistNode {
    let mut id = [0u8; 32];
    id[..8].copy_from_slice(&i.to_le_bytes());
    HistNode::leaf(
        &id,
        i as u32 + 1,
        1_000 + 600 * i,
        0x2000_0000,
        (i % 4) as u8,
        Work([1 + i % 3, 0, 0, 0]),
        &[3; 32],
        &[4; 32],
    )
}

// History-tree proofs (tag 3) at the edges: the first leaf, the last, each power-of-two position and the one before
// it, for trees of sizes around powers of two; a proof does not verify with another leaf count, a neighbouring leaf,
// a missing or extra sibling or peak, or against the root of a tree one leaf larger.
#[test]
fn history_proofs_at_first_last_and_power_of_two_leaves() {
    for n in [1u64, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65] {
        let leaves: Vec<HistNode> = (0..n).map(hleaf).collect();
        let hist = leaves.iter().fold(History::default(), |h, l| h.push(*l));
        let root = hist.root();
        let bigger = hist.push(hleaf(n)).root();
        let mut idx = vec![0, n - 1];
        for k in 0..7 {
            for i in [(1u64 << k) - 1, 1u64 << k] {
                if i < n {
                    idx.push(i);
                }
            }
        }
        for i in idx {
            let p = prove(&leaves, i).unwrap();
            assert!(verify(&root, &leaves[i as usize], &p), "leaf {i} of {n}");
            assert!(!verify(&bigger, &leaves[i as usize], &p), "leaf {i} of {n} against a larger tree");
            if n > 1 {
                let j = if i + 1 < n { i + 1 } else { i - 1 };
                assert!(!verify(&root, &leaves[j as usize], &p), "a neighbouring leaf with leaf {i}'s proof");
            }
            if !p.siblings.is_empty() {
                let mut short = p.clone();
                short.siblings.pop();
                assert!(!verify(&root, &leaves[i as usize], &short), "a sibling missing");
                let mut tampered = p.clone();
                tampered.siblings[0].work = tampered.siblings[0].work + Work([1, 0, 0, 0]);
                assert!(!verify(&root, &leaves[i as usize], &tampered), "a sibling's work changed");
            }
            let mut extra = p.clone();
            extra.peaks.push(leaves[0]);
            assert!(!verify(&root, &leaves[i as usize], &extra), "an extra peak");
        }
        assert!(prove(&leaves, n).is_none(), "no proof past the last leaf");
        let mut past = prove(&leaves, n - 1).unwrap();
        past.index = n;
        assert!(!verify(&root, &leaves[(n - 1) as usize], &past));
        assert_eq!(hist.leaves, n);
        assert_eq!(hist.peaks.len() as u32, n.count_ones());
    }
    assert!(prove(&[], 0).is_none());
}

// A stored history is decoded only when its peak levels match its leaf count.
#[test]
fn history_decode_refuses_inconsistent_peaks() {
    let hist = (0..6).map(hleaf).fold(History::default(), |h, l| h.push(l));
    let bytes = hist.encode();
    assert_eq!(History::decode(&bytes), Some((hist.clone(), bytes.len())));
    let mut count = bytes.clone();
    count[0] = 7; // 7 leaves need three peaks
    assert!(History::decode(&count).is_none());
    let mut level = bytes.clone();
    level[9] ^= 1; // the first peak's level
    assert!(History::decode(&level).is_none());
    assert!(History::decode(&bytes[..bytes.len() - 1]).is_none());
    assert!(History::decode(&[]).is_none());
    let empty = History::default();
    assert_eq!(History::decode(&empty.encode()).map(|(h, _)| h), Some(empty));
}

// Each block's tag 3 commits to the history of the blocks before it, and the state's tree counts every block after
// genesis.
#[test]
fn tag_three_commits_the_history_before_the_block() {
    let mut s = state();
    for _ in 0..5 {
        let before = s.tip_state().history.root();
        let blk = try_next(&mut s, vec![]).unwrap();
        let h = s.height();
        let bind = s.params.verify_bind(h + 2) >= 1;
        let (_, _, tag3) = crate::ledger::parse_commitment(&blk.txs[0].inputs[0].witness, h, bind).expect("tags");
        assert_eq!(tag3, before, "block {h}");
    }
    assert_eq!(s.tip_state().history.leaves, 5);
}

// A history proof names the leaf count it was made for, which the root does not commit: a proof of a leaf in the first
// mountain of a 5-leaf tree also verifies as a proof in a 6-leaf tree (mountains 4 + 2 instead of 4 + 1). A caller
// that reads the leaf count (the chain length) from a proof can be misled; the leaf's own height is what binds.
#[test]
fn a_history_proof_with_another_leaf_count_does_not_verify() {
    let leaves: Vec<HistNode> = (0..5).map(hleaf).collect();
    let root = leaves.iter().fold(History::default(), |h, l| h.push(*l)).root();
    let mut p = prove(&leaves, 0).unwrap();
    assert!(verify(&root, &leaves[0], &p));
    p.leaves = 6;
    assert!(!verify(&root, &leaves[0], &p), "a proof claiming 6 leaves verifies against a 5-leaf root");
}

// A share record is bound to its round: a record that meets its share target in the tip's round (parent = the tip)
// but not in the round the next block lists (parent = the tip's parent) makes that block invalid. Target 2^255 and
// share ratio 1, so about half of all tickets meet it.
#[test]
fn a_share_of_another_round_is_refused() {
    let mut p = demo::regtest_params_no_growth(T0);
    p.anchor_bits = 0xE780_0000;
    p.pow_limit_bits = 0xE780_0000;
    p.share_ratio = [1, 1];
    let mut s = demo::regtest_state(p);
    for _ in 0..2 {
        let (b, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
        s.connect_block(&b).unwrap();
    }
    let (tip, tip_parent) = (s.tip_id(), s.tip().header.parent);
    let (st_tip, st_parent) = (s.tip_state(), s.state_at(s.height() - 1).unwrap());
    let h = s.height();
    let bits_tip = s.params.lane_bits(&st_tip, 0).unwrap();
    let bits_parent = s.params.lane_bits(&st_parent, 0).unwrap();
    let rflags = s.params.bind_flags(h);
    assert_eq!(rflags, s.params.bind_flags(h + 1), "the binding bits are the same in both rounds");
    let t_tip = share_target(&Target::from_bits(bits_tip).unwrap(), 1);
    let t_parent = share_target(&Target::from_bits(bits_parent).unwrap(), 1);
    let wrong = (0u64..)
        .map(|nonce| ShareRecord { lane: 0, time: s.tip_time(), nonce, commit: [0x5A; 28], rflags })
        .find(|r| {
            t_tip.admits(&s.params.ticket(&st_tip, h + 1, 0, &r.key(tip, bits_tip)))
                && !t_parent.admits(&s.params.ticket(&st_parent, h, 0, &r.key(tip_parent, bits_parent)))
        })
        .unwrap();
    let (b, _) = demo::mine(&s, 0, vec![], vec![wrong], 600, 0);
    assert!(matches!(s.connect_block(&b), Err(ChainError::Proof(ProofError::BadShare(r))) if r == wrong));
}

// Lane runs (MAX_LANE_RUN = 6) once there are two lanes: six blocks of one lane pass, the seventh is refused, a block
// of the other lane resets the run, and a lane past the lane count is refused. Growth stops after the first lane
// generation, so no split resets the run in the middle of the test.
#[test]
fn lane_runs_reset_on_another_lane() {
    let mut p = demo::regtest_params(T0);
    p.split_attempts = u64::MAX / 1_024;
    let mut s = demo::regtest_state(p);
    s.verify_pow = false;
    let mut pending: Vec<ShareRecord> = Vec::new();
    for _ in 0..80 {
        if s.tip_state().lanes() >= 2 {
            break;
        }
        let shares = s.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&s, 0, vec![], shares, 600, 3);
        s.connect_block(&b).unwrap();
        pending = extra;
    }
    assert_eq!(s.tip_state().lanes(), 2, "the first lane generation came");
    let mine_on = |s: &mut ChainState, lane: u8| {
        let (b, _) = demo::mine(s, lane, vec![], vec![], 600, 0);
        s.connect_block(&b)
    };
    for _ in 0..6 {
        mine_on(&mut s, 1).expect("six blocks of lane 1");
    }
    assert!(matches!(mine_on(&mut s, 1), Err(ChainError::Proof(ProofError::Shape(_)))), "a seventh");
    mine_on(&mut s, 0).expect("the other lane");
    for _ in 0..6 {
        mine_on(&mut s, 1).expect("the run starts again");
    }
    assert!(matches!(mine_on(&mut s, 1), Err(ChainError::Proof(ProofError::Shape(_)))));
    let (mut past, _) = demo::mine(&s, 0, vec![], vec![], 600, 0);
    past.header.lane = 2;
    assert!(matches!(s.connect_block(&past), Err(ChainError::Proof(ProofError::Shape(_)))), "lane 2 of 2");
}
