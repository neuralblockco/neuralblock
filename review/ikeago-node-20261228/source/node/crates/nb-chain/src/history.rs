//! The chain-history tree (the consensus rules, tag 3): a Merkle Mountain Range over every block after genesis, in
//! the manner of Zcash's ZIP 221. Block `B` commits to the root of the tree over the blocks before it, so a fully
//! checked recent block anchors the whole history: any older block, with its height, time, difficulty, work and model
//! commitments, is shown to be part of it by a short proof (`prove` / `verify`). Compact fraud proofs and work-weighted
//! sampling of old blocks (the node rules) point at blocks through it.
//!
//! A node carries the first and last height, time and `bits` of the blocks below it and the sum of their work. A leaf
//! hashes the block's id, height, time, `bits`, lane, work and its tags 1 and 2; a parent hashes its two children's
//! encodings and takes "first" from the left child, "last" from the right and the sum of the work. The peaks are
//! combined left to right into one root node, and the committed root is `H("nb-hist-root", root node)`; the empty
//! tree's root is 32 zero bytes.

use crate::tx::h;
use crate::work::Work;

/// Bytes of a node's encoding.
pub const NODE_BYTES: usize = 96;

/// A node of the history tree: a leaf (one block) or the root of a perfect subtree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistNode {
    pub hash: [u8; 32],
    pub h_first: u32,
    pub h_last: u32,
    pub t_first: u64,
    pub t_last: u64,
    pub bits_first: u32,
    pub bits_last: u32,
    /// The work of the blocks below (each block's own target's work and its listed shares').
    pub work: Work,
}

impl HistNode {
    /// The leaf of a block.
    #[allow(clippy::too_many_arguments)]
    pub fn leaf(
        id: &[u8; 32],
        height: u32,
        time: u64,
        bits: u32,
        lane: u8,
        work: Work,
        tag1: &[u8; 32],
        tag2: &[u8; 32],
    ) -> HistNode {
        let hash = h(
            b"nb-hist-leaf",
            &[
                id,
                &height.to_le_bytes(),
                &time.to_le_bytes(),
                &bits.to_le_bytes(),
                &[lane],
                &work.to_le_bytes(),
                tag1,
                tag2,
            ],
        );
        HistNode {
            hash,
            h_first: height,
            h_last: height,
            t_first: time,
            t_last: time,
            bits_first: bits,
            bits_last: bits,
            work,
        }
    }

    /// `hash ‖ LE32 h_first ‖ LE32 h_last ‖ LE64 t_first ‖ LE64 t_last ‖ LE32 bits_first ‖ LE32 bits_last ‖ LE256 work`.
    pub fn encode(&self) -> [u8; NODE_BYTES] {
        let mut out = [0u8; NODE_BYTES];
        out[..32].copy_from_slice(&self.hash);
        out[32..36].copy_from_slice(&self.h_first.to_le_bytes());
        out[36..40].copy_from_slice(&self.h_last.to_le_bytes());
        out[40..48].copy_from_slice(&self.t_first.to_le_bytes());
        out[48..56].copy_from_slice(&self.t_last.to_le_bytes());
        out[56..60].copy_from_slice(&self.bits_first.to_le_bytes());
        out[60..64].copy_from_slice(&self.bits_last.to_le_bytes());
        out[64..96].copy_from_slice(&self.work.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8; NODE_BYTES]) -> HistNode {
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().expect("4 bytes"));
        let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().expect("8 bytes"));
        HistNode {
            hash: b[..32].try_into().expect("32 bytes"),
            h_first: u32_at(32),
            h_last: u32_at(36),
            t_first: u64_at(40),
            t_last: u64_at(48),
            bits_first: u32_at(56),
            bits_last: u32_at(60),
            work: Work::from_le_bytes(b[64..96].try_into().expect("32 bytes")),
        }
    }

    /// The parent of two adjacent nodes, `left` before `right`.
    pub fn parent(left: &HistNode, right: &HistNode) -> HistNode {
        HistNode {
            hash: h(b"nb-hist-node", &[&left.encode(), &right.encode()]),
            h_first: left.h_first,
            h_last: right.h_last,
            t_first: left.t_first,
            t_last: right.t_last,
            bits_first: left.bits_first,
            bits_last: right.bits_last,
            work: left.work + right.work,
        }
    }
}

/// The tree's peaks, left to right, each with its level (a peak of level `k` covers `2^k` blocks), and the number of
/// leaves. The peaks are what a block state keeps: at most 64 of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct History {
    pub peaks: Vec<(u8, HistNode)>,
    pub leaves: u64,
}

impl History {
    /// The tree with one more leaf on the right.
    pub fn push(&self, leaf: HistNode) -> History {
        let mut peaks = self.peaks.clone();
        let mut node = (0u8, leaf);
        while let Some(&(level, left)) = peaks.last() {
            if level != node.0 {
                break;
            }
            peaks.pop();
            node = (level + 1, HistNode::parent(&left, &node.1));
        }
        peaks.push(node);
        History { peaks, leaves: self.leaves + 1 }
    }

    /// The root node: the peaks combined left to right. `None` for the empty tree.
    pub fn root_node(&self) -> Option<HistNode> {
        let mut it = self.peaks.iter().map(|(_, n)| *n);
        let first = it.next()?;
        Some(it.fold(first, |acc, n| HistNode::parent(&acc, &n)))
    }

    /// The committed root (tag 3 of the next block): `H("nb-hist-root", root node)`, or 32 zero bytes when empty.
    pub fn root(&self) -> [u8; 32] {
        self.root_node().map_or([0u8; 32], |n| h(b"nb-hist-root", &[&n.encode()]))
    }

    /// Total work of the blocks in the tree.
    pub fn work(&self) -> Work {
        self.root_node().map_or(Work::ZERO, |n| n.work)
    }

    /// `LE64 leaves ‖ count (1) ‖ (level (1) ‖ node (96))*`.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(9 + self.peaks.len() * (1 + NODE_BYTES));
        out.extend_from_slice(&self.leaves.to_le_bytes());
        out.push(self.peaks.len() as u8);
        for (level, n) in &self.peaks {
            out.push(*level);
            out.extend_from_slice(&n.encode());
        }
        out
    }

    /// Reads `encode`'s form; checks that the peak levels match the leaf count.
    pub fn decode(b: &[u8]) -> Option<(History, usize)> {
        let leaves = u64::from_le_bytes(b.get(..8)?.try_into().ok()?);
        let count = *b.get(8)? as usize;
        let mut peaks = Vec::with_capacity(count);
        let mut at = 9;
        for _ in 0..count {
            let level = *b.get(at)?;
            let n: [u8; NODE_BYTES] = b.get(at + 1..at + 1 + NODE_BYTES)?.try_into().ok()?;
            peaks.push((level, HistNode::decode(&n)));
            at += 1 + NODE_BYTES;
        }
        let want: Vec<u8> = (0..64u8).rev().filter(|k| leaves >> k & 1 == 1).collect();
        if peaks.iter().map(|(l, _)| *l).collect::<Vec<_>>() != want {
            return None;
        }
        Some((History { peaks, leaves }, at))
    }
}

/// A proof that a leaf is in the tree of `leaves` leaves with a given root: the leaf's siblings up to its peak, then
/// every other peak (left to right, its own peak left out).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistProof {
    pub index: u64,
    pub leaves: u64,
    pub siblings: Vec<HistNode>,
    pub peaks: Vec<HistNode>,
}

/// The proof of leaf `index` among `leaves` (all the tree's leaves, in order).
pub fn prove(leaves: &[HistNode], index: u64) -> Option<HistProof> {
    let n = leaves.len() as u64;
    if index >= n {
        return None;
    }
    // Mountains left to right: sizes are the set bits of n, largest first.
    let mut start = 0u64;
    let mut peaks = Vec::new();
    let mut siblings = Vec::new();
    let mut own = None;
    for k in (0..64u32).rev().filter(|k| n >> k & 1 == 1) {
        let size = 1u64 << k;
        let mut level: Vec<HistNode> = leaves[start as usize..(start + size) as usize].to_vec();
        if (start..start + size).contains(&index) {
            let mut i = (index - start) as usize;
            while level.len() > 1 {
                siblings.push(level[i ^ 1]);
                level = level.chunks(2).map(|p| HistNode::parent(&p[0], &p[1])).collect();
                i >>= 1;
            }
            own = Some(peaks.len());
            peaks.push(level[0]);
        } else {
            while level.len() > 1 {
                level = level.chunks(2).map(|p| HistNode::parent(&p[0], &p[1])).collect();
            }
            peaks.push(level[0]);
        }
        start += size;
    }
    let own = own?;
    peaks.remove(own);
    Some(HistProof { index, leaves: n, siblings, peaks })
}

/// True when `leaf` is leaf `proof.index` of the tree whose committed root is `root`.
pub fn verify(root: &[u8; 32], leaf: &HistNode, proof: &HistProof) -> bool {
    let n = proof.leaves;
    if proof.index >= n {
        return false;
    }
    let sizes: Vec<u32> = (0..64u32).rev().filter(|k| n >> k & 1 == 1).collect();
    let mut start = 0u64;
    let mut slot = None;
    for (j, k) in sizes.iter().enumerate() {
        let size = 1u64 << k;
        if (start..start + size).contains(&proof.index) {
            slot = Some((j, *k, proof.index - start));
            break;
        }
        start += size;
    }
    let Some((j, k, mut i)) = slot else { return false };
    if proof.siblings.len() != k as usize || proof.peaks.len() + 1 != sizes.len() {
        return false;
    }
    let mut node = *leaf;
    for s in &proof.siblings {
        node = if i & 1 == 0 { HistNode::parent(&node, s) } else { HistNode::parent(s, &node) };
        i >>= 1;
    }
    let mut peaks = proof.peaks.clone();
    peaks.insert(j, node);
    let mut it = peaks.into_iter();
    let Some(first) = it.next() else { return false };
    let root_node = it.fold(first, |acc, p| HistNode::parent(&acc, &p));
    // The leaf count the proof claims must be the root's: its first and last heights (blocks after genesis are
    // contiguous), which the root commits. Without it a proof of a 5-leaf tree also verified claiming 6.
    if root_node.h_last < root_node.h_first || (root_node.h_last - root_node.h_first) as u64 + 1 != n {
        return false;
    }
    h(b"nb-hist-root", &[&root_node.encode()]) == *root
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(i: u32) -> HistNode {
        HistNode::leaf(
            &[i as u8; 32],
            i,
            1_000 + i as u64,
            0x2000_0000 + i,
            0,
            Work([i as u64 + 1, 0, 0, 0]),
            &[1; 32],
            &[2; 32],
        )
    }

    // The peaks built by push give the same root as the tree built at once, every leaf of every size proves and only
    // under the right root, the encoding round-trips, and the total work is the sum.
    #[test]
    fn push_prove_verify() {
        let mut hist = History::default();
        assert_eq!(hist.root(), [0u8; 32]);
        let mut leaves = Vec::new();
        for i in 1..=37u32 {
            let l = leaf(i);
            leaves.push(l);
            hist = hist.push(l);
            assert_eq!(hist.peaks.len() as u32, (i as u64).count_ones());
            let root = hist.root();
            for (j, l) in leaves.iter().enumerate() {
                let p = prove(&leaves, j as u64).unwrap();
                assert!(verify(&root, l, &p), "leaf {j} of {i}");
                assert!(!verify(&[9u8; 32], l, &p));
                if leaves.len() > 1 {
                    let other = &leaves[(j + 1) % leaves.len()];
                    assert!(!verify(&root, other, &p), "another leaf does not prove at {j}");
                }
            }
            let (back, used) = History::decode(&hist.encode()).unwrap();
            assert_eq!((back, used), (hist.clone(), hist.encode().len()));
        }
        let total = leaves.iter().fold(Work::ZERO, |a, l| a + l.work);
        assert_eq!(hist.work(), total);
        let root = hist.root_node().unwrap();
        assert_eq!((root.h_first, root.h_last, root.t_first, root.t_last), (1, 37, 1_001, 1_037));
    }
}
