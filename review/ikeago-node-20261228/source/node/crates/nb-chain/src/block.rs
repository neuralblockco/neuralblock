// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Blocks: the 124-byte header plus the body.
//!
//! Wire layout: `header (124) | tx_count (varint) | transactions | share_count (varint) | share records (48 bytes
//! each)`. `merkle_root` commits to the transactions (and so to the coinbase extranonce and the model commitment) and
//! `share_root` to the share list. Decoding enforces the shape rules that need no chain state; the rules that need
//! state (key order, lanes, count cap, tickets) are in `model`.

use crate::tx::{Transaction, h};
use nb_block::{COMMIT_SIZE, HEADER_SIZE, Header, attempt_header};
use nb_codec::{Reader, write_varint};

/// `MAX_BLOCK_BYTES`: limit on the serialised block (header and body) in bytes (the consensus rules).
pub const MAX_BLOCK_BYTES: usize = 4_000_000;

/// Most share records a block can list under any params: `MAX_LISTED` stays at or below 65,536 (the NeuralHash rules
/// §3.4). The cap of a given height is `2 · SHARE_RATIO`; `model::verify_block` checks it.
pub const MAX_SHARES_PER_BLOCK: usize = 65_536;

/// Bytes of a share record.
pub const SHARE_RECORD_BYTES: usize = 48;

/// A share of a round: the fields of an attempt header that the miner chooses. The
/// round fixes the rest (version 1, the parent and the bits of the lane), so the record reproduces the attempt key.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ShareRecord {
    pub lane: u8,
    pub time: u64,
    pub nonce: u64,
    pub commit: [u8; COMMIT_SIZE],
    /// `rflags` (1.01): the binding bits; the share header's `aflags`.
    pub rflags: u8,
}

impl ShareRecord {
    /// `lane (1) | rversion (1, 0) | rflags (1) | reserved zero (1) | LE64(time) | LE64(nonce) | commit (28)`.
    pub fn to_bytes(&self) -> [u8; SHARE_RECORD_BYTES] {
        let mut out = [0u8; SHARE_RECORD_BYTES];
        out[0] = self.lane;
        out[2] = self.rflags;
        out[4..12].copy_from_slice(&self.time.to_le_bytes());
        out[12..20].copy_from_slice(&self.nonce.to_le_bytes());
        out[20..].copy_from_slice(&self.commit);
        out
    }

    /// `None` when `rversion` or the reserved byte is not zero.
    pub fn from_bytes(buf: &[u8; SHARE_RECORD_BYTES]) -> Option<ShareRecord> {
        if buf[1] != 0 || buf[3] != 0 {
            return None;
        }
        Some(ShareRecord {
            lane: buf[0],
            time: u64::from_le_bytes(buf[4..12].try_into().unwrap()),
            nonce: u64::from_le_bytes(buf[12..20].try_into().unwrap()),
            commit: buf[20..].try_into().unwrap(),
            rflags: buf[2],
        })
    }

    /// The share header in the round whose headers have the parent `parent`, where lane `lane` has the bits `bits`.
    pub fn header(&self, parent: [u8; 32], bits: u32) -> Header {
        attempt_header(1, parent, &self.commit, self.time, bits, self.nonce, self.lane, self.rflags)
    }

    /// The attempt key of the record in that round.
    pub fn key(&self, parent: [u8; 32], bits: u32) -> [u8; 32] {
        self.header(parent, bits).id()
    }

    /// The record of a header (its parent, bits and version are fixed by the round).
    pub fn of_header(header: &Header) -> ShareRecord {
        ShareRecord {
            lane: header.lane,
            time: header.time,
            nonce: header.nonce,
            commit: header.commit(),
            rflags: header.aflags,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Block {
    pub header: Header,
    pub txs: Vec<Transaction>,
    /// Share records of the round of the parent, in strictly increasing order of their attempt keys.
    pub shares: Vec<ShareRecord>,
}

/// `BLAKE3("nb-shares" || LE32(count) || records)`.
pub fn share_root(shares: &[ShareRecord]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"nb-shares");
    hasher.update(&(shares.len() as u32).to_le_bytes());
    for r in shares {
        hasher.update(&r.to_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Merkle root of the transactions: leaves `H("leaf", BLAKE3(full transaction bytes))` (witnesses included), nodes
/// `H("node", left, right)`, an odd last node promoted unchanged; the result is `H("merkle", LE32(count), root)`,
/// which separates trees of different sizes.
pub fn merkle_root(txs: &[Transaction]) -> [u8; 32] {
    let mut level: Vec<[u8; 32]> = txs.iter().map(|t| h(b"leaf", &[blake3::hash(&t.encode()).as_bytes()])).collect();
    if level.is_empty() {
        return h(b"merkle", &[&0u32.to_le_bytes(), &[0u8; 32]]);
    }
    while level.len() > 1 {
        level = level.chunks(2).map(|p| if p.len() == 1 { p[0] } else { h(b"node", &[&p[0], &p[1]]) }).collect();
    }
    h(b"merkle", &[&(txs.len() as u32).to_le_bytes(), &level[0]])
}

impl Block {
    /// Serialised block; the length is what the size limit counts.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.header.encode().to_vec();
        write_varint(&mut out, self.txs.len() as u64);
        for tx in &self.txs {
            out.extend_from_slice(&tx.encode());
        }
        write_varint(&mut out, self.shares.len() as u64);
        for r in &self.shares {
            out.extend_from_slice(&r.to_bytes());
        }
        out
    }

    /// Decodes a complete block. Errors on a short header, non-zero reserved bytes, a transaction count of 0 or above
    /// u32::MAX, non-canonical varints, more than `MAX_SHARES_PER_BLOCK` records and trailing bytes. Does not check
    /// sizes, commitments or the order of the records.
    pub fn decode(buf: &[u8]) -> Result<Block, String> {
        if buf.len() < HEADER_SIZE {
            return Err("shorter than a header".into());
        }
        let header = Header::decode(buf[..HEADER_SIZE].try_into().unwrap()).ok_or("reserved header bytes")?;
        let mut r = Reader::new(&buf[HEADER_SIZE..]);
        let count = r.read_varint().map_err(|e| e.to_string())?;
        if count == 0 || count > u32::MAX as u64 {
            return Err("transaction count out of range".into());
        }
        // The count is untrusted: cap the preallocation. Each decode consumes input, so a false count fails at the
        // end of the buffer.
        let mut txs = Vec::with_capacity((count as usize).min(4096));
        for _ in 0..count {
            txs.push(Transaction::decode_from(&mut r)?);
        }
        let n = r.read_varint().map_err(|e| e.to_string())?;
        if n > MAX_SHARES_PER_BLOCK as u64 {
            return Err("too many share records".into());
        }
        let mut shares = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let bytes: [u8; SHARE_RECORD_BYTES] =
                r.read_exact(SHARE_RECORD_BYTES).map_err(|e| e.to_string())?.try_into().unwrap();
            shares.push(ShareRecord::from_bytes(&bytes).ok_or("reserved share record bytes")?);
        }
        r.expect_done().map_err(|e| e.to_string())?;
        Ok(Block { header, txs, shares })
    }

    pub fn id(&self) -> [u8; 32] {
        self.header.id()
    }

    /// Sets both roots of the header from the body.
    pub fn seal(&mut self) {
        self.header.merkle_root = merkle_root(&self.txs);
        self.header.share_root = share_root(&self.shares);
    }

    /// True when both roots of the header match the body.
    pub fn body_ok(&self) -> bool {
        self.header.merkle_root == merkle_root(&self.txs) && self.header.share_root == share_root(&self.shares)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tx::TxIn;

    fn coinbase() -> Transaction {
        Transaction {
            version: 1,
            inputs: vec![TxIn { prev_txid: [0; 32], prev_index: u32::MAX, witness: vec![1, 2, 3] }],
            outputs: vec![],
        }
    }

    #[test]
    fn record_roundtrip_and_key() {
        let r = ShareRecord { lane: 3, time: 1 << 40, nonce: 77, commit: [9; COMMIT_SIZE], rflags: 3 };
        let b = r.to_bytes();
        assert_eq!(ShareRecord::from_bytes(&b), Some(r));
        // rversion (byte 1) and the reserved byte 3 must be zero; rflags (byte 2) is checked against VERIFY_BIND later
        for i in [1, 3] {
            let mut bad = b;
            bad[i] = 1;
            assert_eq!(ShareRecord::from_bytes(&bad), None);
        }
        // A block header's attempt key equals the key of its share record in the same round.
        let mut blk = Block {
            header: Header {
                version: 1,
                parent: [5; 32],
                time: 9,
                bits: 0x2080_0000,
                nonce: 4,
                lane: 1,
                ..Default::default()
            },
            txs: vec![coinbase()],
            shares: vec![r],
        };
        blk.seal();
        let rec = ShareRecord::of_header(&blk.header);
        assert_eq!(rec.key(blk.header.parent, blk.header.bits), blk.header.attempt_key());
    }

    #[test]
    fn block_roundtrip_and_roots() {
        let mut blk = Block {
            header: Header { version: 1, ..Default::default() },
            txs: vec![coinbase()],
            shares: vec![ShareRecord { lane: 0, time: 1, nonce: 2, commit: [3; COMMIT_SIZE], rflags: 0 }],
        };
        assert!(!blk.body_ok());
        blk.seal();
        assert!(blk.body_ok());
        let enc = blk.encode();
        assert_eq!(Block::decode(&enc).unwrap(), blk);
        assert!(Block::decode(&enc[..enc.len() - 1]).is_err());
        let mut longer = enc.clone();
        longer.push(0);
        assert!(Block::decode(&longer).is_err());
        let mut other = blk.clone();
        other.shares.clear();
        assert_ne!(share_root(&other.shares), blk.header.share_root);
    }
}
