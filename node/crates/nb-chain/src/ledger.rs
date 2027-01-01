//! Ledger nodes (the node rules, the consensus rules): what a node without the replay needs from the
//! network, and the coded-update stream it is served.
//!
//! A ledger node keeps weights-only states (W16, GEXP, `res_e`, `u_last`; no M32, no bound sum). It checks each
//! block's winning attempt with one replay, fetching the chunks of the bound sum it needs (checked against the
//! committed `bind_root`), and forms `M(B) = M_next(P)` by applying the coded update of `P`'s step, checked against
//! `P`'s tag-1 commitment `weights_root(M_next(P))`. Both come from a [`LedgerSource`], which the node implements
//! over its peers (`getwbind` / `wbind`, `wdinv` / `getwdelta` / `wdelta`).
//!
//! The stream of lane `l` (the node rules): for every tensor of the trunk, then of lane `l`'s expert, in canonical
//! order, that the step touched, each chunk of its canonical coded update (the NeuralHash rules) prefixed by
//! `micro-step (u8) ‖ tensor (u32) ‖ chunk (u32)`. A tensor counts as touched when its applied update is non-zero
//! somewhere (node policy; an untouched tensor and a touched one with an all-zero update give the same state).

use nb_pow::neuralhash::State;
use nb_pow::neuralhash::bind::{BoundSum, code_tensor, decode_tensor};

/// Piece size of the coded-update swarm (the node rules).
pub const PIECE_BYTES: usize = 1 << 20;

/// A bound sum by reference: its `bind_root` and chunk count (32 zero bytes and 0 for the empty sum). What a ledger
/// node holds of `Σ*`, read from the tag-2 commitments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindRef {
    pub root: [u8; 32],
    pub leaves: u64,
}

impl BindRef {
    pub const EMPTY: BindRef = BindRef { root: [0; 32], leaves: 0 };

    pub fn of(sum: &BoundSum) -> BindRef {
        if sum.leaves() == 0 {
            return BindRef::EMPTY;
        }
        BindRef { root: sum.root(), leaves: sum.leaves() }
    }
}

/// What a ledger node fetches from its peers. Every answer is checked by the caller as well (chunks by their proofs
/// in the source, updates by the weights root in `nb-chain`).
pub trait LedgerSource: Send + Sync {
    /// `cbytes(c)` of the bound sum with root `root` and `leaves` chunks, its Merkle proof already checked; `None`
    /// when no peer served it in time.
    fn bind_chunk(&self, root: &[u8; 32], leaves: u64, c: u64) -> Option<Vec<u8>>;

    /// The streams of lanes `0 .. lanes` of the coded update of block `block` (at `height`), which leads to the
    /// weights committed by its tag 1, `to_root`. `None` when they cannot be had in time.
    fn update_streams(&self, block: &[u8; 32], height: u32, to_root: &[u8; 32], lanes: usize) -> Option<Vec<Vec<u8>>>;

    /// The streams served for `to_root` decoded to weights that do not match it: drop them (and distrust whoever
    /// served them, the node rules).
    fn reject_update(&self, to_root: &[u8; 32]);

    /// Initial sync: true for a height at or below the sync point, whose block is connected without its winning-attempt
    /// check and model update (the node rules). The node sets the sync point from a full-node peer's snapshot.
    fn assumed(&self, _height: u32) -> bool {
        false
    }
}

/// Byte length of a sync snapshot without allocating a copy of the model.
pub fn weights_len(profile: &nb_pow::neuralhash::Profile) -> usize {
    4 + profile.tensors().iter().map(|t| 4 + 3 * t.len()).sum::<usize>()
}

/// A weights-only model as the sync snapshot carries it (the node rules, `wsnap`): `LE32 res_e`, then per tensor
/// `LE32 GEXP ‖ W16 (LE16 each) ‖ u_last (i8 each)`, in profile order.
pub fn encode_weights(m: &State) -> Vec<u8> {
    let mut out = Vec::with_capacity(weights_len(m.profile()));
    out.extend_from_slice(&m.res_e().to_le_bytes());
    for i in 0..m.profile().tensors().len() {
        out.extend_from_slice(&m.gexp(i).to_le_bytes());
        for x in m.weights(i) {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.extend(m.u_last(i).iter().map(|&x| x as u8));
    }
    out
}

/// Reads `encode_weights`'s form for `profile`; `None` when the bytes do not fit it exactly.
pub fn decode_weights(profile: &std::sync::Arc<nb_pow::neuralhash::Profile>, b: &[u8]) -> Option<State> {
    if b.len() != weights_len(profile) {
        return None;
    }
    read_weights(profile, b)
}

/// Decode from files or ordered pieces with bounded temporary memory.
pub fn read_weights(profile: &std::sync::Arc<nb_pow::neuralhash::Profile>, mut r: impl std::io::Read) -> Option<State> {
    let mut m = State::empty_weights(profile.clone());
    let mut word = [0; 4];
    r.read_exact(&mut word).ok()?;
    m.set_res_e(i32::from_le_bytes(word));
    for (i, _) in profile.tensors().iter().enumerate() {
        r.read_exact(&mut word).ok()?;
        m.read_weight_tensor(i, i32::from_le_bytes(word), &mut r).ok()?;
    }
    (r.read(&mut [0u8; 1]).ok()? == 0).then_some(m)
}

/// The stream of lane `lane` for the step from `base` to `stepped` (before any growth transform).
pub fn lane_stream(base: &State, stepped: &State, lane: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, t) in base.profile().tensors().iter().enumerate() {
        if t.lane.is_some_and(|l| l != lane) {
            continue;
        }
        let u = stepped.u_last(i);
        if u.iter().all(|&x| x == 0) {
            continue;
        }
        let coded = code_tensor(u, base.u_last(i));
        let mut at = 0usize;
        let mut c = 0u32;
        while at < coded.len() {
            let plen = u32::from_le_bytes(coded[at..at + 4].try_into().expect("4 bytes")) as usize;
            let len = 12 + plen;
            out.push(0u8);
            out.extend_from_slice(&(i as u32).to_le_bytes());
            out.extend_from_slice(&c.to_le_bytes());
            out.extend_from_slice(&coded[at..at + len]);
            at += len;
            c += 1;
        }
    }
    out
}

/// The stream cut into pieces of `PIECE_BYTES` (no piece for an empty stream).
pub fn pieces(stream: &[u8]) -> Vec<Vec<u8>> {
    stream.chunks(PIECE_BYTES).map(<[u8]>::to_vec).collect()
}

/// The coded chunks of one lane's stream, grouped by tensor: `(tensor, concatenated chunk bytes)` in stream order.
/// `None` for a malformed stream: a micro-step other than 0, a tensor out of order or outside the trunk and the lane's
/// expert, or chunks not numbered `0, 1, …` without a gap.
fn parse_stream(base: &State, stream: &[u8], lane: usize) -> Option<Vec<(usize, Vec<u8>)>> {
    let tensors = base.profile().tensors();
    let mut out: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut next_chunk = 0u32;
    let mut at = 0usize;
    while at < stream.len() {
        let head = stream.get(at..at + 9)?;
        if head[0] != 0 {
            return None;
        }
        let ti = u32::from_le_bytes(head[1..5].try_into().ok()?) as usize;
        let c = u32::from_le_bytes(head[5..9].try_into().ok()?);
        let t = tensors.get(ti)?;
        if t.lane.is_some_and(|l| l != lane) {
            return None;
        }
        match out.last().map(|(t, _)| *t) {
            Some(last) if last == ti => {
                if c != next_chunk {
                    return None;
                }
            }
            Some(last) if last > ti => return None,
            _ => {
                if c != 0 {
                    return None;
                }
                out.push((ti, Vec::new()));
                next_chunk = 0;
            }
        }
        let plen = u32::from_le_bytes(stream.get(at + 9..at + 13)?.try_into().ok()?) as usize;
        let chunk = stream.get(at + 9..at + 9 + 12 + plen)?;
        out.last_mut().expect("pushed").1.extend_from_slice(chunk);
        next_chunk += 1;
        at += 9 + 12 + plen;
    }
    Some(out)
}

/// The applied update of every tensor of `base`'s profile from the streams of lanes `0 .. K` (`None` entries: not
/// in any stream, so `u = 0`). The trunk is read from lane 0's stream; lane `l`'s stream gives lane `l`'s expert.
/// `None` when a stream is malformed or a tensor does not decode canonically.
pub fn decode_streams(base: &State, streams: &[Vec<u8>]) -> Option<Vec<Option<Vec<i8>>>> {
    let tensors = base.profile().tensors();
    let mut u: Vec<Option<Vec<i8>>> = vec![None; tensors.len()];
    for (lane, stream) in streams.iter().enumerate() {
        for (ti, bytes) in parse_stream(base, stream, lane)? {
            if tensors[ti].lane.is_none() && lane > 0 {
                continue;
            }
            u[ti] = Some(decode_tensor(&bytes, base.u_last(ti))?);
        }
    }
    Some(u)
}

/// Tags 1, 2 and 3 of a commitment.
pub type Tags = ([u8; 32], [u8; 32], [u8; 32]);

/// The fields of a commitment (the consensus rules) as a ledger node reads them: `(tag 1, tag 2, tag 3)` from a
/// coinbase witness of block `height`, with tag 2 present iff `bind` (32 zero bytes otherwise). The `model_root(P)` it
/// carries is not checked here (a ledger node holds no M32). `None` for a malformed commitment.
pub fn parse_commitment(witness: &[u8], height: u32, bind: bool) -> Option<Tags> {
    if witness.get(..8)? != (height as u64).to_le_bytes() {
        return None;
    }
    let f = witness.get(40..)?;
    if f.first()? != &crate::model::COMMIT_VERSION || f.get(1)? != &(if bind { 3 } else { 2 }) {
        return None;
    }
    if f.get(2..4)? != [1, 32] {
        return None;
    }
    let tag1: [u8; 32] = f.get(4..36)?.try_into().ok()?;
    let (tag2, at) = if bind {
        if f.get(36..38)? != [2, 32] {
            return None;
        }
        (f.get(38..70)?.try_into().ok()?, 70)
    } else {
        ([0; 32], 36)
    };
    if f.get(at..at + 2)? != [3, 32] {
        return None;
    }
    Some((tag1, tag2, f.get(at + 2..at + 34)?.try_into().ok()?))
}
