// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Transactions, locks and witnesses.
//!
//! Serialisation: `version (u8) | n_in (varint) | inputs | n_out (varint) |
//! outputs`; an input is `prev_txid (32) | prev_index (u32 LE) | witness_len
//! (varint) | witness`, an output `amount (u64 LE) | lock_type (u8) |
//! lock_data (32)`. `txid` commits to the serialisation without witnesses;
//! the block commits to the full bytes. A witness can thus be
//! re-encoded without changing the txid, which is why a signature covers the
//! txid and not the witness. Amounts are u64 base units of 10^-8 coin.
//!
//! This module checks the shape and the signatures of a transaction. Rules
//! that need the UTXO set (existence, maturity, fees) are in `state`.

use nb_codec::{Reader, write_varint};

/// One coin: 10^8 base units.
pub const COIN: u64 = 100_000_000;

/// Limits of an ordinary transaction; the
/// coinbase has exactly one input.
pub const MAX_INPUTS: usize = 255;
pub const MAX_OUTPUTS: usize = 255;
/// Serialised size in bytes, witnesses included.
pub const MAX_TX_BYTES: usize = 100_000;

/// Post-quantum single key, ML-DSA-65 (FIPS 204), the default lock: `lock_data = BLAKE3("nb-mldsa65" || public key)`
/// and the witness `public key (1,952) | signature (3,309)`. Types 1 and 2 (Ed25519 single key and multisig) do not
/// exist on NeuralBlock; values other than 3 and 4 are reserved for later lock types.
pub const LOCK_MLDSA65: u8 = 3;
/// Post-quantum m-of-n multisig of ML-DSA-65 keys, 1 <= m <= n <= 100 and m <= 16: the keys are the leaves of a Merkle
/// tree, so a spend reveals only the m keys that sign. See `multisig_lock_data` and `check_witness`.
pub const LOCK_MLDSA65_MULTISIG: u8 = 4;
/// Most keys of a multisig lock (as Quantus's multisig accounts).
pub const MULTISIG_MAX_KEYS: usize = 100;
/// Most signatures of one multisig spend: 16 entries of about 5.5 KB fit a transaction of `MAX_TX_BYTES`.
pub const MULTISIG_MAX_SIGS: usize = 16;
/// ML-DSA-65 public key and signature sizes in bytes (FIPS 204).
pub const MLDSA65_PK_BYTES: usize = 1952;
pub const MLDSA65_SIG_BYTES: usize = 3309;

/// True for the lock types an output may carry.
pub fn known_lock_type(lock_type: u8) -> bool {
    lock_type == LOCK_MLDSA65 || lock_type == LOCK_MLDSA65_MULTISIG
}

/// Depth of the key tree of a multisig of `n` keys: the smallest `d` with `2^d >= n` (0 for one key).
pub fn multisig_depth(n: usize) -> usize {
    let mut d = 0;
    while (1usize << d) < n {
        d += 1;
    }
    d
}

/// Leaf `index` of a multisig key tree: `H("nb-msig-leaf", index, lock data of the key)`.
pub fn multisig_leaf(index: u8, public_key: &[u8; MLDSA65_PK_BYTES]) -> [u8; 32] {
    h(b"nb-msig-leaf", &[&[index], &mldsa65_lock_data(public_key)])
}

fn multisig_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    h(b"nb-msig-node", &[left, right])
}

/// The levels of the key tree of `keys`, leaves first: `2^d` leaves, the places past `n` all-zero.
fn multisig_levels(keys: &[[u8; MLDSA65_PK_BYTES]]) -> Vec<Vec<[u8; 32]>> {
    let d = multisig_depth(keys.len());
    let mut level: Vec<[u8; 32]> =
        (0..1usize << d).map(|i| if i < keys.len() { multisig_leaf(i as u8, &keys[i]) } else { [0u8; 32] }).collect();
    let mut levels = vec![level.clone()];
    while level.len() > 1 {
        level = level.chunks(2).map(|p| multisig_node(&p[0], &p[1])).collect();
        levels.push(level.clone());
    }
    levels
}

/// `lock_data` of the m-of-n multisig of `keys` (in this order): `H("nb-msig", m, n, root of the key tree)`. `None` when
/// m or n is out of range or a key repeats.
pub fn multisig_lock_data(m: u8, keys: &[[u8; MLDSA65_PK_BYTES]]) -> Option<[u8; 32]> {
    let n = keys.len();
    if n == 0 || n > MULTISIG_MAX_KEYS || m == 0 || m as usize > n || m as usize > MULTISIG_MAX_SIGS {
        return None;
    }
    let mut ids: Vec<[u8; 32]> = keys.iter().map(mldsa65_lock_data).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    let root = multisig_levels(keys).last().expect("a root")[0];
    Some(h(b"nb-msig", &[&[m, n as u8], &root]))
}

/// The Merkle path of key `index` in the key tree of `keys`: the sibling hashes from the leaf up, `multisig_depth(n)`
/// of them.
pub fn multisig_path(keys: &[[u8; MLDSA65_PK_BYTES]], index: usize) -> Vec<[u8; 32]> {
    let levels = multisig_levels(keys);
    let mut i = index;
    let mut path = Vec::with_capacity(levels.len() - 1);
    for level in &levels[..levels.len() - 1] {
        path.push(level[i ^ 1]);
        i >>= 1;
    }
    path
}

/// One signer's entry of a multisig witness: `index (1) | public key (1,952) | signature (3,309) | path (32 · depth)`.
pub fn multisig_entry(
    index: u8,
    public_key: &[u8; MLDSA65_PK_BYTES],
    signature: &[u8; MLDSA65_SIG_BYTES],
    path: &[[u8; 32]],
) -> Vec<u8> {
    let mut e = Vec::with_capacity(1 + MLDSA65_PK_BYTES + MLDSA65_SIG_BYTES + 32 * path.len());
    e.push(index);
    e.extend_from_slice(public_key);
    e.extend_from_slice(signature);
    for p in path {
        e.extend_from_slice(p);
    }
    e
}

/// Whether `signature` is a valid pure ML-DSA-65 signature (empty context) of `message` by `public_key`: the check of
/// one signer of `check_witness`, for wallets that collect signatures before building a witness.
pub fn mldsa65_verify(
    public_key: &[u8; MLDSA65_PK_BYTES],
    message: &[u8; 32],
    signature: &[u8; MLDSA65_SIG_BYTES],
) -> bool {
    use fips204::ml_dsa_65;
    use fips204::traits::{SerDes, Verifier};
    ml_dsa_65::PublicKey::try_from_bytes(*public_key).is_ok_and(|pk| pk.verify(message, signature, &[]))
}

/// The lock data of an ML-DSA-65 public key.
pub fn mldsa65_lock_data(public_key: &[u8; MLDSA65_PK_BYTES]) -> [u8; 32] {
    h(b"nb-mldsa65", &[public_key])
}

/// An output's lock: its type and its 32 bytes of data. A bare 32-byte value is an ML-DSA-65 lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Lock {
    pub lock_type: u8,
    pub lock_data: [u8; 32],
}

impl Lock {
    pub fn new(lock_type: u8, lock_data: [u8; 32]) -> Lock {
        Lock { lock_type, lock_data }
    }
}

impl From<[u8; 32]> for Lock {
    fn from(lock_data: [u8; 32]) -> Lock {
        Lock { lock_type: LOCK_MLDSA65, lock_data }
    }
}

impl From<&[u8; 32]> for Lock {
    fn from(lock_data: &[u8; 32]) -> Lock {
        Lock { lock_type: LOCK_MLDSA65, lock_data: *lock_data }
    }
}

/// An ML-DSA-65 key from its 32-byte seed (FIPS 204 `ML-DSA.KeyGen_internal(seed)`): wallets keep only the seed.
pub struct MlDsa65Key {
    seed: [u8; 32],
    private: fips204::ml_dsa_65::PrivateKey,
    public: [u8; MLDSA65_PK_BYTES],
}

impl MlDsa65Key {
    pub fn from_seed(seed: [u8; 32]) -> MlDsa65Key {
        use fips204::traits::{KeyGen, SerDes};
        let (public, private) = fips204::ml_dsa_65::KG::keygen_from_seed(&seed);
        MlDsa65Key { seed, private, public: public.into_bytes() }
    }

    pub fn seed(&self) -> &[u8; 32] {
        &self.seed
    }

    pub fn public_key(&self) -> &[u8; MLDSA65_PK_BYTES] {
        &self.public
    }

    pub fn lock_data(&self) -> [u8; 32] {
        mldsa65_lock_data(&self.public)
    }

    pub fn lock(&self) -> Lock {
        Lock::new(LOCK_MLDSA65, self.lock_data())
    }

    /// Signs a 32-byte signature message (pure ML-DSA, empty context). `rnd` is FIPS 204's per-signature randomness:
    /// fresh random bytes (hedged signing, the default), or zeros for the deterministic variant.
    pub fn sign(&self, message: &[u8; 32], rnd: [u8; 32]) -> [u8; MLDSA65_SIG_BYTES] {
        use fips204::traits::Signer;
        self.private.try_sign_with_seed(&rnd, message, &[]).expect("an empty context is valid")
    }

    /// The witness that spends an output of this key's lock: public key then signature.
    pub fn witness(&self, message: &[u8; 32], rnd: [u8; 32]) -> Vec<u8> {
        let mut w = Vec::with_capacity(MLDSA65_PK_BYTES + MLDSA65_SIG_BYTES);
        w.extend_from_slice(&self.public);
        w.extend_from_slice(&self.sign(message, rnd));
        w
    }
}

/// `H(tag, parts...)`: BLAKE3 over the tag bytes
/// followed by the parts, without separator. The tags are distinct fixed
/// strings, so values of different kinds cannot collide.
pub fn h(tag: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(tag);
    for p in parts {
        hasher.update(p);
    }
    *hasher.finalize().as_bytes()
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TxIn {
    pub prev_txid: [u8; 32],
    pub prev_index: u32,
    /// Not interpreted for a coinbase; otherwise see `check_witness`.
    pub witness: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TxOut {
    pub amount: u64,
    pub lock_type: u8,
    pub lock_data: [u8; 32],
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Transaction {
    /// Must be 1 for an ordinary transaction.
    pub version: u8,
    pub inputs: Vec<TxIn>,
    pub outputs: Vec<TxOut>,
}

impl Transaction {
    /// Full serialisation, witnesses included: what the block commits to.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.version);
        write_varint(&mut out, self.inputs.len() as u64);
        for i in &self.inputs {
            out.extend_from_slice(&i.prev_txid);
            out.extend_from_slice(&i.prev_index.to_le_bytes());
            write_varint(&mut out, i.witness.len() as u64);
            out.extend_from_slice(&i.witness);
        }
        write_varint(&mut out, self.outputs.len() as u64);
        for o in &self.outputs {
            out.extend_from_slice(&o.amount.to_le_bytes());
            out.push(o.lock_type);
            out.extend_from_slice(&o.lock_data);
        }
        out
    }

    /// Serialisation without the witness fields: what `txid` commits to.
    pub fn encode_no_witness(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.version);
        write_varint(&mut out, self.inputs.len() as u64);
        for i in &self.inputs {
            out.extend_from_slice(&i.prev_txid);
            out.extend_from_slice(&i.prev_index.to_le_bytes());
        }
        write_varint(&mut out, self.outputs.len() as u64);
        for o in &self.outputs {
            out.extend_from_slice(&o.amount.to_le_bytes());
            out.push(o.lock_type);
            out.extend_from_slice(&o.lock_data);
        }
        out
    }

    /// `txid = H("txid", serialisation without witnesses)`. The coinbase is the exception: its witness (height and
    /// extranonce) is committed too, so that every coinbase txid is unique.
    /// A coinbase carries no signature, so there is no
    /// signature malleability to exclude.
    pub fn txid(&self) -> [u8; 32] {
        if self.is_coinbase() { h(b"txid", &[&self.encode()]) } else { h(b"txid", &[&self.encode_no_witness()]) }
    }

    /// Signature message of one input: binds the
    /// chain, the transaction, the input position and the exact output spent
    /// (amount, lock), so a signature cannot be replayed on another chain,
    /// input or output. Integers are little-endian.
    pub fn sighash(&self, chain_id: &[u8; 32], input_index: u32, spent: &TxOut) -> [u8; 32] {
        h(
            b"sighash",
            &[
                chain_id,
                &self.txid(),
                &input_index.to_le_bytes(),
                &spent.amount.to_le_bytes(),
                &[spent.lock_type],
                &spent.lock_data,
            ],
        )
    }

    /// Decodes one transaction that fills `buf` exactly.
    pub fn decode(buf: &[u8]) -> Result<Transaction, String> {
        let mut r = Reader::new(buf);
        let tx = Self::decode_from(&mut r)?;
        r.expect_done().map_err(|e| e.to_string())?;
        Ok(tx)
    }

    /// Reads one transaction, leaving the reader right after it (a block holds
    /// a sequence of transactions). Counts above 1 000 000 are refused early;
    /// the transaction limits are enforced by the caller. The vectors
    /// are preallocated for at most 4096 entries, whatever the count.
    pub fn decode_from(r: &mut Reader) -> Result<Transaction, String> {
        let version = r.read_u8().map_err(|e| e.to_string())?;
        let n_in = r.read_varint().map_err(|e| e.to_string())?;
        if n_in > 1_000_000 {
            return Err("input count out of range".into());
        }
        let mut inputs = Vec::with_capacity((n_in as usize).min(4096));
        for _ in 0..n_in {
            let prev_txid: [u8; 32] = r.read_exact(32).map_err(|e| e.to_string())?.try_into().unwrap();
            let prev_index = r.read_u32().map_err(|e| e.to_string())?;
            let wlen = r.read_varint().map_err(|e| e.to_string())?;
            let witness = r.read_exact(wlen as usize).map_err(|e| e.to_string())?.to_vec();
            inputs.push(TxIn { prev_txid, prev_index, witness });
        }
        let n_out = r.read_varint().map_err(|e| e.to_string())?;
        if n_out > 1_000_000 {
            return Err("output count out of range".into());
        }
        let mut outputs = Vec::with_capacity((n_out as usize).min(4096));
        for _ in 0..n_out {
            let amount = r.read_u64().map_err(|e| e.to_string())?;
            let lock_type = r.read_u8().map_err(|e| e.to_string())?;
            let lock_data: [u8; 32] = r.read_exact(32).map_err(|e| e.to_string())?.try_into().unwrap();
            outputs.push(TxOut { amount, lock_type, lock_data });
        }
        Ok(Transaction { version, inputs, outputs })
    }

    /// Coinbase shape test: one input with an all-zero
    /// `prev_txid` and `prev_index` 0xFFFFFFFF.
    pub fn is_coinbase(&self) -> bool {
        self.inputs.len() == 1 && self.inputs[0].prev_txid == [0u8; 32] && self.inputs[0].prev_index == 0xFFFF_FFFF
    }

    /// Checks the witness of input `input_index` against the output it spends. `chain_id` is the genesis block id.
    ///
    /// Every signature is pure ML-DSA-65 with an empty context over the 32-byte signature message (FIPS 204
    /// `ML-DSA.Verify`). Lengths and lock commitments are checked before any signature, because they are cheap and
    /// signatures are not.
    ///
    /// - Type 3: exactly 5,261 bytes, public key then signature.
    /// - Type 4: `m (1) | n (1) | m entries`, an entry being `index (1) | public key (1,952) | signature (3,309) |
    ///   path (32 · multisig_depth(n))`; 1 <= m <= n <= 100, m <= 16; indexes below n and strictly increasing; the m
    ///   keys distinct; every entry's leaf and path give the same root, and `H("nb-msig", m, n, root)` is the lock.
    pub fn check_witness(&self, chain_id: &[u8; 32], input_index: u32, spent: &TxOut) -> Result<(), String> {
        use fips204::ml_dsa_65;
        use fips204::traits::{SerDes, Verifier};
        let msg = self.sighash(chain_id, input_index, spent);
        let w = &self.inputs[input_index as usize].witness;
        let verify = |key: [u8; MLDSA65_PK_BYTES], sig: &[u8; MLDSA65_SIG_BYTES]| -> Result<(), String> {
            let pk = ml_dsa_65::PublicKey::try_from_bytes(key).map_err(|_| "malformed ML-DSA-65 public key")?;
            if pk.verify(&msg, sig, &[]) { Ok(()) } else { Err("signature does not verify".into()) }
        };
        match spent.lock_type {
            LOCK_MLDSA65 => {
                if w.len() != MLDSA65_PK_BYTES + MLDSA65_SIG_BYTES {
                    return Err("ML-DSA-65 witness must be 1,952 + 3,309 bytes".into());
                }
                let key: [u8; MLDSA65_PK_BYTES] = w[..MLDSA65_PK_BYTES].try_into().unwrap();
                let sig: [u8; MLDSA65_SIG_BYTES] = w[MLDSA65_PK_BYTES..].try_into().unwrap();
                if mldsa65_lock_data(&key) != spent.lock_data {
                    return Err("public key does not match the lock".into());
                }
                verify(key, &sig)
            }
            LOCK_MLDSA65_MULTISIG => {
                if w.len() < 2 {
                    return Err("multisig witness too short".into());
                }
                let (m, n) = (w[0] as usize, w[1] as usize);
                if n == 0 || n > MULTISIG_MAX_KEYS || m == 0 || m > n || m > MULTISIG_MAX_SIGS {
                    return Err("multisig parameters out of range".into());
                }
                let depth = multisig_depth(n);
                let entry = 1 + MLDSA65_PK_BYTES + MLDSA65_SIG_BYTES + 32 * depth;
                if w.len() != 2 + m * entry {
                    return Err("multisig witness length does not match m and n".into());
                }
                let mut root: Option<[u8; 32]> = None;
                let mut last: i16 = -1;
                let mut ids: Vec<[u8; 32]> = Vec::with_capacity(m);
                let mut signers = Vec::with_capacity(m);
                for e in w[2..].chunks(entry) {
                    let index = e[0];
                    if (index as i16) <= last || index as usize >= n {
                        return Err("signer indexes must increase and stay below n".into());
                    }
                    last = index as i16;
                    let key: [u8; MLDSA65_PK_BYTES] = e[1..1 + MLDSA65_PK_BYTES].try_into().unwrap();
                    let sig: [u8; MLDSA65_SIG_BYTES] =
                        e[1 + MLDSA65_PK_BYTES..1 + MLDSA65_PK_BYTES + MLDSA65_SIG_BYTES].try_into().unwrap();
                    let mut node = multisig_leaf(index, &key);
                    let mut i = index as usize;
                    for p in e[1 + MLDSA65_PK_BYTES + MLDSA65_SIG_BYTES..].chunks(32) {
                        let p: [u8; 32] = p.try_into().unwrap();
                        node = if i & 1 == 0 { multisig_node(&node, &p) } else { multisig_node(&p, &node) };
                        i >>= 1;
                    }
                    if root.is_some_and(|r| r != node) {
                        return Err("the signers' paths give different roots".into());
                    }
                    root = Some(node);
                    ids.push(mldsa65_lock_data(&key));
                    signers.push((key, sig));
                }
                ids.sort_unstable();
                if ids.windows(2).any(|p| p[0] == p[1]) {
                    return Err("a key signs twice".into());
                }
                if h(b"nb-msig", &[&[m as u8, n as u8], &root.expect("m >= 1")]) != spent.lock_data {
                    return Err("multisig keys and threshold do not match the lock".into());
                }
                for (key, sig) in signers {
                    verify(key, &sig)?;
                }
                Ok(())
            }
            _ => Err("unknown lock type".into()),
        }
    }
}
