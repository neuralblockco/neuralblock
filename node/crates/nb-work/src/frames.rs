// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Binary frames of the work service: the
//! framing, the message types and the codec of each payload. The node and the miners
//! share this code, so both sides decode the same bytes. The peer is a local
//! miner process, but every decoder bounds its allocations as for a hostile
//! peer.
//!
//! A frame is `length (u32) || type (u8) || payload`, little-endian, where
//! `length` counts the type byte and the payload. Every decoder is canonical:
//! it rejects a short payload, an out-of-range field and trailing bytes.
//! A framing error is fatal for the session (the receiver closes the
//! connection); the receivers are in `nb-node` (`daemon`) and `nb-cpuminer`.

use std::sync::Arc;

use nb_block::Header;
use nb_chain::tx::h;
use nb_codec::{Reader, write_varint};
use nb_pow::neuralhash::bind::{BIND_CHUNK, BoundSum};
use nb_pow::neuralhash::{Profile, State};

/// Version of the work service protocol in `Hello`. 5: model chunks compressed (`MSG_MODEL_ZCHUNK`) and the verifier
/// count on the verification link (`MSG_VERIFY_READY`); a node and a pool refuse an older miner, which could not read
/// them.
pub const PROTOCOL_VERSION: u16 = 5;

/// Frame types (miner to node: 1, 4, 6; node to miner: 2, 5, 7, 8, 9).
pub const MSG_HELLO: u8 = 1;
pub const MSG_JOB: u8 = 2;
/// Reserved: receivers ignore it.
pub const MSG_SET_SHARE_TARGET: u8 = 3;
pub const MSG_SUBMIT: u8 = 4;
pub const MSG_RESULT: u8 = 5;
pub const MSG_SHARE: u8 = 6;
/// The model channel: the weights a job's attempts use, sent once per `weights_id` and session.
pub const MSG_MODEL_BEGIN: u8 = 7;
pub const MSG_MODEL_CHUNK: u8 = 8;
pub const MSG_MODEL_END: u8 = 9;
/// A model chunk compressed (`model_frames_into`): same head as `MSG_MODEL_CHUNK`, then the values' low bytes, high
/// bytes and `u_last` (byte planes), zstd. The whole model goes from 254 to about 170 MB at P6.
pub const MSG_MODEL_ZCHUNK: u8 = 32;
/// zstd level of the model chunks (level 1 and 3 give the same size within 0.3% on the weights, 9 within 1%).
const MODEL_ZSTD_LEVEL: i32 = 1;
/// The bound sum `Σ*` of the jobs' attempts (1.01 binding), sent whenever the jobs' `bind_root` changes.
pub const MSG_BIND_BEGIN: u8 = 13;
pub const MSG_BIND_CHUNK: u8 = 14;
pub const MSG_BIND_END: u8 = 15;
/// Node to miner, empty payload: the tip moved and no job on it is ready yet (its commitment is still being computed),
/// so the miner stops its current job, whose parent is no longer the tip. Older miners ignore it.
pub const MSG_STOP: u8 = 16;
/// Frames from a URL (a pool's CDN): a miner that can download says so once after its hello (`MSG_URL_OK`, empty); a
/// pool then announces where the model or bound sum of a job can be downloaded (`Seeds`: kind, id, the URLs of its
/// parts in order; their concatenation holds the same `MSG_MODEL_*` or `MSG_BIND_*` frames, cut into parts of at most
/// 256 MiB so a CDN caches them) instead of sending them, and the miner uses it only when it
/// hashes to the announced id (the assemblers check the weights id and the bound-sum root). A miner that could not
/// get it asks for the frames (`MSG_NEED`, `kind ‖ id`). A node takes `MSG_NEED` too: it sends the whole model or bound sum named.
pub const MSG_URL_OK: u8 = 20;
pub const MSG_SEEDS: u8 = 21;
pub const MSG_NEED: u8 = 23;
/// A model step instead of the whole model : sent when the miner holds the model it applies to;
/// see [`Delta`]. A miner that cannot apply it asks for the whole model (`MSG_NEED`, `SEED_MODEL`, the delta's `to`).
pub const MSG_DELTA_BEGIN: u8 = 24;
pub const MSG_DELTA_CHUNK: u8 = 25;
pub const MSG_DELTA_END: u8 = 26;
/// `Seeds::kind` and the kind byte of `MSG_NEED`.
pub const SEED_MODEL: u8 = 0;
pub const SEED_BIND: u8 = 1;
/// Bind chunks per `BindChunk` frame: 64 × 16 KiB = 1 MiB before packing, so a frame stays under 2 MiB even when its
/// chunks do not compress.
pub const BIND_CHUNKS_PER_FRAME: usize = 64;

/// Largest `length` field, type byte included: 2 MiB. It bounds what a peer can make the receiver buffer; models are
/// sent in chunks of `CHUNK_VALUES` weights.
pub const MAX_FRAME: usize = 2 * 1024 * 1024;
/// Weights per model chunk (1 MiB of i16).
pub const CHUNK_VALUES: usize = 512 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    /// The length field is 0 or above `MAX_FRAME`, or a count or string exceeds its bound.
    TooLong,
    /// The type byte is not in 1..=9.
    BadType(u8),
    /// The payload does not decode.
    BadShape(String),
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameError::TooLong => write!(f, "frame over 2 MiB"),
            FrameError::BadType(t) => write!(f, "unknown frame type {t}"),
            FrameError::BadShape(e) => write!(f, "bad payload: {e}"),
        }
    }
}

impl std::error::Error for FrameError {}

/// Builds `length || type || payload` with `length = 1 + payload.len()`. The
/// caller keeps the payload below `MAX_FRAME`; the largest frames are the model chunks (about 1 MiB) and the model
/// header (the profile text, about 100 KB at S6).
pub fn frame(msg_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + payload.len());
    out.extend_from_slice(&((payload.len() + 1) as u32).to_le_bytes());
    out.push(msg_type);
    out.extend_from_slice(payload);
    out
}

/// The front of a receive buffer: a complete frame, or how much is missing.
pub enum FrameOut<'a> {
    /// Bytes still missing before the next call can make progress: first the
    /// 4-byte length field, then the rest of the frame.
    Need(usize),
    /// A complete frame; `consumed` (`4 + length`) is what to drop from the buffer.
    Message { msg_type: u8, payload: &'a [u8], consumed: usize },
}

/// Parses the first frame of `buf`, without copying. The length field is
/// checked as soon as its 4 bytes are present, so an oversized frame is refused
/// before its payload is waited for. The type byte is checked once the whole
/// frame has arrived.
pub fn parse_frame(buf: &[u8]) -> Result<FrameOut<'_>, FrameError> {
    if buf.len() < 4 {
        return Ok(FrameOut::Need(4 - buf.len()));
    }
    let len = u32::from_le_bytes(buf[..4].try_into().unwrap()) as usize;
    // Refuse before waiting for the payload: `len` counts the type byte, so 0
    // cannot be a frame, and a large `len` would make the receiver buffer it.
    if len == 0 || len > MAX_FRAME {
        return Err(FrameError::TooLong);
    }
    if buf.len() < 4 + len {
        return Ok(FrameOut::Need(4 + len - buf.len()));
    }
    let msg_type = buf[4];
    if !matches!(
        msg_type,
        MSG_HELLO..=MSG_MODEL_END
            | MSG_BIND_BEGIN..=MSG_BIND_END
            | MSG_STOP
            | MSG_URL_OK
            | MSG_SEEDS
            | MSG_NEED
            | MSG_DELTA_BEGIN..=MSG_DELTA_END
            | crate::verify::MSG_VERIFY_OK..=crate::verify::MSG_VERIFY_READY
            | MSG_MODEL_ZCHUNK
    ) {
        return Err(FrameError::BadType(msg_type));
    }
    Ok(FrameOut::Message { msg_type, payload: &buf[5..4 + len], consumed: 4 + len })
}

/// A varint length followed by that many bytes.
fn write_bytes(out: &mut Vec<u8>, b: &[u8]) {
    write_varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

/// Inverse of `write_bytes`; a length above `MAX_FRAME` is refused before the read.
fn read_bytes(r: &mut Reader) -> Result<Vec<u8>, FrameError> {
    let n = r.read_varint().map_err(|e| FrameError::BadShape(e.to_string()))?;
    if n > MAX_FRAME as u64 {
        return Err(FrameError::TooLong);
    }
    Ok(r.read_exact(n as usize).map_err(|e| FrameError::BadShape(e.to_string()))?.to_vec())
}

/// First frame of a miner: the protocol version (2), a name for the node log, and the lane it wants to mine
/// (`ANY_LANE` lets the node choose).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hello {
    pub version: u16,
    pub name: String,
    pub lane: u8,
}

/// `Hello::lane` when the miner takes whichever lane the node gives.
pub const ANY_LANE: u8 = 0xFF;

impl Hello {
    /// Payload only, without the frame header.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.version.to_le_bytes());
        write_bytes(&mut out, self.name.as_bytes());
        out.push(self.lane);
        out
    }
    pub fn decode(p: &[u8]) -> Result<Hello, FrameError> {
        let mut r = Reader::new(p);
        let shape = |e: nb_codec::CodecError| FrameError::BadShape(e.to_string());
        let version = r.read_u16().map_err(shape)?;
        let name = String::from_utf8(read_bytes(&mut r)?).map_err(|_| FrameError::BadShape("name not utf8".into()))?;
        let lane = r.read_u8().map_err(shape)?;
        r.expect_done().map_err(shape)?;
        Ok(Hello { version, name, lane })
    }
}

/// A job: everything a miner needs except its own extranonce, time and nonce. The coinbase is
/// `prefix || extranonce || suffix`; `branch` is the Merkle path of the coinbase leaf (position 0) through the other
/// transactions, folded in order with `H("node", h, s)`. The attempts use the weights named `weights_id` (sent on the
/// model channel) and the lane file named `dataset_id`. Times are Unix seconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    /// Names the job in `Submit` and `ShareMsg` frames.
    pub id: u64,
    pub clean: bool,
    /// Header version, 1.
    pub version: u32,
    pub parent: [u8; 32],
    /// A header time must lie in `[time_start, time_start + time_window]`.
    pub time_start: u64,
    pub time_window: u32,
    pub lane: u8,
    /// `aflags` of the job's headers: the binding bits at its height (1.01).
    pub aflags: u8,
    /// Compact target of the lane.
    pub bits: u32,
    /// `target(bits)` as a 256-bit little-endian integer.
    pub target: [u8; 32],
    /// The share target of the lane, same encoding.
    pub share_target: [u8; 32],
    pub coinbase_prefix: Vec<u8>,
    pub coinbase_suffix: Vec<u8>,
    /// Bytes of extranonce, 1 to 32.
    pub extranonce_size: u8,
    pub branch: Vec<[u8; 32]>,
    /// Transactions in the template, coinbase included.
    pub tx_count: u32,
    /// The commitment to the block's share list.
    pub share_root: [u8; 32],
    /// Height of the block that the job builds.
    pub height: u32,
    /// Unix time after which a miner stops using the job.
    pub expiry: u64,
    /// `State::weights_id` of the parent's model.
    pub weights_id: [u8; 32],
    /// `Dataset::id` of the lane's file.
    pub dataset_id: [u8; 32],
    /// `bind_root(Σ*(parent))`: the bound sum of the job's attempts (32 zero bytes for an empty sum).
    pub bind_root: [u8; 32],
}

impl Job {
    /// The `merkle_root` for this extranonce: the coinbase leaf folded with the branch, then
    /// `H("merkle", LE32(tx_count), root)` (as `nb_chain::block::merkle_root`).
    pub fn merkle_root(&self, extranonce: &[u8]) -> [u8; 32] {
        let mut coinbase =
            Vec::with_capacity(self.coinbase_prefix.len() + extranonce.len() + self.coinbase_suffix.len());
        coinbase.extend_from_slice(&self.coinbase_prefix);
        coinbase.extend_from_slice(extranonce);
        coinbase.extend_from_slice(&self.coinbase_suffix);
        let mut acc = h(b"leaf", &[blake3::hash(&coinbase).as_bytes()]);
        for sibling in &self.branch {
            acc = h(b"node", &[&acc, sibling]);
        }
        h(b"merkle", &[&self.tx_count.to_le_bytes(), &acc])
    }

    /// The header of an attempt; its `attempt_key()` is the key the miner evaluates.
    pub fn header(&self, extranonce: &[u8], time: u64, nonce: u64) -> Header {
        Header {
            version: self.version,
            parent: self.parent,
            merkle_root: self.merkle_root(extranonce),
            share_root: self.share_root,
            time,
            bits: self.bits,
            nonce,
            lane: self.lane,
            aflags: self.aflags,
        }
    }

    fn payload(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.id.to_le_bytes());
        out.push(self.clean as u8);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.parent);
        out.extend_from_slice(&self.time_start.to_le_bytes());
        out.extend_from_slice(&self.time_window.to_le_bytes());
        out.push(self.lane);
        out.push(self.aflags);
        out.extend_from_slice(&self.bits.to_le_bytes());
        out.extend_from_slice(&self.target);
        out.extend_from_slice(&self.share_target);
        write_bytes(&mut out, &self.coinbase_prefix);
        write_bytes(&mut out, &self.coinbase_suffix);
        out.push(self.extranonce_size);
        write_varint(&mut out, self.branch.len() as u64);
        for b in &self.branch {
            out.extend_from_slice(b);
        }
        out.extend_from_slice(&self.tx_count.to_le_bytes());
        out.extend_from_slice(&self.share_root);
        out.extend_from_slice(&self.height.to_le_bytes());
        out.extend_from_slice(&self.expiry.to_le_bytes());
        out.extend_from_slice(&self.weights_id);
        out.extend_from_slice(&self.dataset_id);
        out.extend_from_slice(&self.bind_root);
        out
    }

    /// The complete frame, header included.
    pub fn encode(&self) -> Vec<u8> {
        frame(MSG_JOB, &self.payload())
    }

    /// Rejects `clean` other than 0 or 1, `extranonce_size` outside 1..=32, a branch of more than 4096 entries,
    /// `tx_count` 0 and trailing bytes.
    pub fn decode(p: &[u8]) -> Result<Job, FrameError> {
        let mut r = Reader::new(p);
        let shape = |e: nb_codec::CodecError| FrameError::BadShape(e.to_string());
        let id = r.read_u64().map_err(shape)?;
        let clean = match r.read_u8().map_err(shape)? {
            0 => false,
            1 => true,
            _ => return Err(FrameError::BadShape("clean is not 0 or 1".into())),
        };
        let version = r.read_u32().map_err(shape)?;
        let parent: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        let time_start = r.read_u64().map_err(shape)?;
        let time_window = r.read_u32().map_err(shape)?;
        let lane = r.read_u8().map_err(shape)?;
        let aflags = r.read_u8().map_err(shape)?;
        let bits = r.read_u32().map_err(shape)?;
        let target: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        let share_target: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        let coinbase_prefix = read_bytes(&mut r)?;
        let coinbase_suffix = read_bytes(&mut r)?;
        let extranonce_size = r.read_u8().map_err(shape)?;
        if extranonce_size == 0 || extranonce_size > 32 {
            return Err(FrameError::BadShape("extranonce size out of range".into()));
        }
        let n = r.read_varint().map_err(shape)?;
        if n > 4096 {
            return Err(FrameError::TooLong);
        }
        let mut branch = Vec::with_capacity(n as usize);
        for _ in 0..n {
            branch.push(r.read_exact(32).map_err(shape)?.try_into().unwrap());
        }
        let tx_count = r.read_u32().map_err(shape)?;
        if tx_count == 0 {
            return Err(FrameError::BadShape("zero transactions".into()));
        }
        let share_root: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        let height = r.read_u32().map_err(shape)?;
        let expiry = r.read_u64().map_err(shape)?;
        let weights_id: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        let dataset_id: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        let bind_root: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        r.expect_done().map_err(shape)?;
        Ok(Job {
            id,
            clean,
            version,
            parent,
            time_start,
            time_window,
            lane,
            aflags,
            bits,
            target,
            share_target,
            coinbase_prefix,
            coinbase_suffix,
            extranonce_size,
            branch,
            tx_count,
            share_root,
            height,
            expiry,
            weights_id,
            dataset_id,
            bind_root,
        })
    }
}

/// An attempt on a job: the extranonce, time and nonce that complete job `id` into a header. As a `Submit` it claims
/// the block target, as a `ShareMsg` the share target. Decoding checks the shape only; the node checks the rest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Submit {
    pub id: u64,
    pub extranonce: Vec<u8>,
    pub time: u64,
    pub nonce: u64,
}

impl Submit {
    fn payload(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.id.to_le_bytes());
        write_bytes(&mut out, &self.extranonce);
        out.extend_from_slice(&self.time.to_le_bytes());
        out.extend_from_slice(&self.nonce.to_le_bytes());
        out
    }

    /// The complete frame, header included.
    pub fn encode(&self) -> Vec<u8> {
        frame(MSG_SUBMIT, &self.payload())
    }

    pub fn decode(p: &[u8]) -> Result<Submit, FrameError> {
        let mut r = Reader::new(p);
        let shape = |e: nb_codec::CodecError| FrameError::BadShape(e.to_string());
        let id = r.read_u64().map_err(shape)?;
        let extranonce = read_bytes(&mut r)?;
        if extranonce.len() > 32 {
            return Err(FrameError::BadShape("extranonce longer than 32 bytes".into()));
        }
        let time = r.read_u64().map_err(shape)?;
        let nonce = r.read_u64().map_err(shape)?;
        r.expect_done().map_err(shape)?;
        Ok(Submit { id, extranonce, time, nonce })
    }
}

/// The answer to a `Submit`; `code` 0 accepted, 1 bad submission, 2 bad header, 3 bad state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResultMsg {
    pub accepted: bool,
    pub code: u8,
}

impl ResultMsg {
    pub fn encode(&self) -> Vec<u8> {
        frame(MSG_RESULT, &[self.accepted as u8, self.code])
    }
    pub fn decode(p: &[u8]) -> Result<ResultMsg, FrameError> {
        if p.len() != 2 {
            return Err(FrameError::BadShape("result is two bytes".into()));
        }
        Ok(ResultMsg { accepted: p[0] == 1, code: p[1] })
    }
}

/// Where a model (`SEED_MODEL`, `id` = weights id) or a bound sum (`SEED_BIND`, `id` = root) can be downloaded: the
/// `http://` or `https://` URLs (at most 200 bytes each) of its parts, in order; at most 32 parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Seeds {
    pub kind: u8,
    pub id: [u8; 32],
    pub urls: Vec<String>,
}

impl Seeds {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![self.kind];
        out.extend_from_slice(&self.id);
        let urls: Vec<&String> = self.urls.iter().filter(|u| u.len() <= 200).take(32).collect();
        out.push(urls.len() as u8);
        for p in urls {
            out.push(p.len() as u8);
            out.extend_from_slice(p.as_bytes());
        }
        frame(MSG_SEEDS, &out)
    }

    pub fn decode(p: &[u8]) -> Result<Seeds, FrameError> {
        let bad = || FrameError::BadShape("seeds".into());
        let (&kind, rest) = p.split_first().ok_or_else(bad)?;
        if kind > SEED_BIND || rest.len() < 33 {
            return Err(bad());
        }
        let id: [u8; 32] = rest[..32].try_into().map_err(|_| bad())?;
        let n = rest[32] as usize;
        let mut at = 33;
        // Every URL the encoder writes (up to 32): reading only 8 refused any file of more than 8 parts.
        let mut urls = Vec::with_capacity(n.min(32));
        for _ in 0..n.min(32) {
            let len = *rest.get(at).ok_or_else(bad)? as usize;
            let text = rest.get(at + 1..at + 1 + len).ok_or_else(bad)?;
            urls.push(String::from_utf8(text.to_vec()).map_err(|_| bad())?);
            at += 1 + len;
        }
        if at != rest.len() {
            return Err(bad());
        }
        Ok(Seeds { kind, id, urls })
    }
}

/// `MSG_NEED`: a kind and an id.
pub fn ref_frame(msg_type: u8, kind: u8, id: &[u8; 32]) -> Vec<u8> {
    let mut p = vec![kind];
    p.extend_from_slice(id);
    frame(msg_type, &p)
}

/// The kind and id of a `MSG_NEED` payload.
pub fn decode_ref(p: &[u8]) -> Result<(u8, [u8; 32]), FrameError> {
    if p.len() != 33 || p[0] > SEED_BIND {
        return Err(FrameError::BadShape("need is a kind and a 32-byte id".into()));
    }
    Ok((p[0], p[1..].try_into().expect("32 bytes")))
}

/// A frame of the reserved type 3 with a 32-byte target.
pub fn set_share_target(target: &[u8; 32]) -> Vec<u8> {
    frame(MSG_SET_SHARE_TARGET, target)
}

/// A share found by a miner on a job (same fields as `Submit`). The node does not answer.
pub type ShareMsg = Submit;

/// Encodes a share frame.
pub fn share_frame(s: &ShareMsg) -> Vec<u8> {
    frame(MSG_SHARE, &s.payload())
}

/// Appends the frame of `msg_type` with the payload `parts` (concatenated) to `out`, without an intermediate copy.
fn frame_into(out: &mut Vec<u8>, msg_type: u8, parts: &[&[u8]]) {
    let len: usize = parts.iter().map(|p| p.len()).sum();
    out.extend_from_slice(&((len + 1) as u32).to_le_bytes());
    out.push(msg_type);
    for p in parts {
        out.extend_from_slice(p);
    }
}

/// The model frames of `state` followed by the bind frames of `sum`, into one buffer (see [`model_frames_into`] and
/// [`bind_frames_into`]).
pub fn model_and_bind_frames_into(state: &State, sum: &BoundSum, out: &mut Vec<u8>) {
    model_frames_into(state, out);
    bind_frames_into(sum, out);
}

fn model_begin(state: &State) -> Vec<u8> {
    let n = state.profile().tensors().len();
    let mut begin = state.weights_id().to_vec();
    write_bytes(&mut begin, state.profile().text().as_bytes());
    write_varint(&mut begin, n as u64);
    for i in 0..n {
        begin.extend_from_slice(&state.gexp(i).to_le_bytes());
    }
    begin.extend_from_slice(&state.res_e().to_le_bytes());
    begin
}

/// The model frames of `state` appended to `out` in one allocation of exactly their size (at S6 the model is about
/// 600 MB of frames; built as a list and copied, it needed several times that at once): `begin` (weights id, profile
/// text, GEXP per tensor, `res_e`), one `chunk` per `CHUNK_VALUES` weights of each tensor (weights id, tensor, offset,
/// count, W16 values, then the same weights' `u_last`, one byte each: a miner needs it to decode the next coded update,
/// [`MSG_DELTA_BEGIN`]), and `end` (weights id).
pub fn model_frames_into(state: &State, out: &mut Vec<u8>) {
    let id = state.weights_id();
    let n = state.profile().tensors().len();
    let begin = model_begin(state);
    let mut size = 5 + begin.len() + 5 + 32;
    for i in 0..n {
        let len = state.profile().tensors()[i].len();
        size += len.div_ceil(CHUNK_VALUES) * (5 + 32 + 12) + 3 * len;
    }
    // About two thirds of the plain size once compressed.
    out.reserve(size * 3 / 4);
    frame_into(out, MSG_MODEL_BEGIN, &[&begin]);
    // The chunks are compressed on every core, in order.
    let parts: Vec<(usize, usize, &[i16])> = (0..n)
        .flat_map(|i| {
            state.weights(i).chunks(CHUNK_VALUES).enumerate().map(move |(c, part)| (i, c * CHUNK_VALUES, part))
        })
        .collect();
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).clamp(1, 8);
    let per = parts.len().div_ceil(threads).max(1);
    let packed: Vec<Vec<u8>> = std::thread::scope(|scope| {
        let handles: Vec<_> = parts
            .chunks(per)
            .map(|group| {
                scope.spawn(move || {
                    group
                        .iter()
                        .map(|&(i, off, part)| {
                            let u = &state.u_last(i)[off..off + part.len()];
                            let mut planes = Vec::with_capacity(3 * part.len());
                            planes.extend(part.iter().map(|v| v.to_le_bytes()[0]));
                            planes.extend(part.iter().map(|v| v.to_le_bytes()[1]));
                            planes.extend(u.iter().map(|&x| x as u8));
                            zstd::bulk::compress(&planes, MODEL_ZSTD_LEVEL).expect("zstd compresses a buffer in memory")
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("model packing thread")).collect()
    });
    for (&(i, off, part), z) in parts.iter().zip(&packed) {
        let head = [(i as u32).to_le_bytes(), (off as u32).to_le_bytes(), (part.len() as u32).to_le_bytes()].concat();
        frame_into(out, MSG_MODEL_ZCHUNK, &[&id, &head, z]);
    }
    frame_into(out, MSG_MODEL_END, &[&id]);
}

/// The model frames of `state` as a list (see [`model_frames_into`]).
pub fn model_frames(state: &State) -> Vec<Vec<u8>> {
    let mut all = Vec::new();
    model_frames_into(state, &mut all);
    split_frames(&all)
}

/// The frames in a buffer of whole frames.
fn split_frames(all: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < all.len() {
        let len = u32::from_le_bytes(all[at..at + 4].try_into().expect("4 bytes")) as usize;
        out.push(all[at..at + 4 + len].to_vec());
        at += 4 + len;
    }
    out
}

/// Rebuilds a model from its frames on the miner side. `begin` starts a model (and drops a partial one), `chunk`
/// fills weights and `u_last`, `end` checks that every weight arrived and that the weights hash to the announced id.
/// The id covers what an attempt reads (not `u_last`): a damaged `u_last` shows when the next coded update applied to
/// it does not give that update's weights id, and the miner then asks for the whole model.
#[derive(Default)]
pub struct ModelAssembler {
    id: [u8; 32],
    profile: Option<Arc<Profile>>,
    gexp: Vec<i32>,
    res_e: i32,
    weights: Vec<Vec<i16>>,
    u_last: Vec<Vec<i8>>,
    filled: Vec<usize>,
}

impl ModelAssembler {
    pub fn begin(&mut self, p: &[u8]) -> Result<(), FrameError> {
        let mut r = Reader::new(p);
        let shape = |e: nb_codec::CodecError| FrameError::BadShape(e.to_string());
        let id: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        let text =
            String::from_utf8(read_bytes(&mut r)?).map_err(|_| FrameError::BadShape("profile not utf8".into()))?;
        let profile = Profile::parse(&text).map_err(FrameError::BadShape)?;
        let n = r.read_varint().map_err(shape)? as usize;
        if n != profile.tensors().len() {
            return Err(FrameError::BadShape("GEXP count differs from the profile".into()));
        }
        let mut gexp = Vec::with_capacity(n);
        for _ in 0..n {
            gexp.push(r.read_u32().map_err(shape)? as i32);
        }
        let res_e = r.read_u32().map_err(shape)? as i32;
        r.expect_done().map_err(shape)?;
        self.weights = profile.tensors().iter().map(|t| vec![0i16; t.len()]).collect();
        self.u_last = profile.tensors().iter().map(|t| vec![0i8; t.len()]).collect();
        self.filled = vec![0; n];
        self.id = id;
        self.gexp = gexp;
        self.res_e = res_e;
        self.profile = Some(profile);
        Ok(())
    }

    pub fn chunk(&mut self, p: &[u8]) -> Result<(), FrameError> {
        let mut r = Reader::new(p);
        let shape = |e: nb_codec::CodecError| FrameError::BadShape(e.to_string());
        let id: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        if self.profile.is_none() || id != self.id {
            return Err(FrameError::BadShape("chunk of a model that was not begun".into()));
        }
        let t = r.read_u32().map_err(shape)? as usize;
        let off = r.read_u32().map_err(shape)? as usize;
        let n = r.read_u32().map_err(shape)? as usize;
        if n > CHUNK_VALUES {
            return Err(FrameError::BadShape("chunk out of range".into()));
        }
        let bytes = r.read_exact(2 * n).map_err(shape)?;
        let u = r.read_exact(n).map_err(shape)?;
        r.expect_done().map_err(shape)?;
        let values: Vec<i16> = bytes.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        self.fill(t, off, &values, u)
    }

    /// A compressed chunk (`MSG_MODEL_ZCHUNK`).
    pub fn zchunk(&mut self, p: &[u8]) -> Result<(), FrameError> {
        let mut r = Reader::new(p);
        let shape = |e: nb_codec::CodecError| FrameError::BadShape(e.to_string());
        let id: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        if self.profile.is_none() || id != self.id {
            return Err(FrameError::BadShape("chunk of a model that was not begun".into()));
        }
        let t = r.read_u32().map_err(shape)? as usize;
        let off = r.read_u32().map_err(shape)? as usize;
        let n = r.read_u32().map_err(shape)? as usize;
        if n > CHUNK_VALUES {
            return Err(FrameError::BadShape("chunk out of range".into()));
        }
        let z = r.read_exact(p.len() - 44).map_err(shape)?;
        let planes = zstd::bulk::decompress(z, 3 * n)
            .ok()
            .filter(|x| x.len() == 3 * n)
            .ok_or(FrameError::BadShape("model chunk does not decompress".into()))?;
        let values: Vec<i16> = (0..n).map(|k| i16::from_le_bytes([planes[k], planes[n + k]])).collect();
        self.fill(t, off, &values, &planes[2 * n..])
    }

    /// Puts `values` and `u` of tensor `t` at `off`.
    fn fill(&mut self, t: usize, off: usize, values: &[i16], u: &[u8]) -> Result<(), FrameError> {
        let n = values.len();
        let w = self.weights.get_mut(t).ok_or(FrameError::BadShape("tensor out of range".into()))?;
        if off.checked_add(n).is_none_or(|e| e > w.len()) || n > CHUNK_VALUES || u.len() != n {
            return Err(FrameError::BadShape("chunk out of range".into()));
        }
        w[off..off + n].copy_from_slice(values);
        for (k, &x) in u.iter().enumerate() {
            let x = x as i8;
            if !(-1..=1).contains(&x) {
                return Err(FrameError::BadShape("u_last out of range".into()));
            }
            self.u_last[t][off + k] = x;
        }
        self.filled[t] += n;
        Ok(())
    }

    /// The completed state, and its weights id.
    pub fn end(&mut self, p: &[u8]) -> Result<([u8; 32], State), FrameError> {
        let id: [u8; 32] = p.try_into().map_err(|_| FrameError::BadShape("end is 32 bytes".into()))?;
        let profile = self.profile.take().ok_or(FrameError::BadShape("end of a model that was not begun".into()))?;
        if id != self.id || self.filled.iter().zip(&self.weights).any(|(f, w)| *f != w.len()) {
            return Err(FrameError::BadShape("model incomplete".into()));
        }
        let mut state =
            State::from_weights(profile, &self.weights, &self.gexp, self.res_e).map_err(FrameError::BadShape)?;
        for (i, u) in self.u_last.iter().enumerate() {
            state.set_u_last(i, u).map_err(FrameError::BadShape)?;
        }
        if state.weights_id() != id {
            return Err(FrameError::BadShape("weights do not match their id".into()));
        }
        self.weights.clear();
        self.u_last.clear();
        Ok((id, state))
    }
}

/// Bound-sum entries for the wire (node policy, not consensus: the receiver checks the whole sum against its root):
/// each LE i32 zigzag-coded, the bytes of the chunk group's values grouped by byte plane (the low bytes of every value,
/// then the next, ...), then zstd. The sums are mostly small values of either sign, so the high planes are nearly all
/// zero and compress away (the S6 a test run: a 299 MB sum gave 21-68 MB with plain zstd on the raw entries).
fn pack_entries(raw: &[u8]) -> Vec<u8> {
    let n = raw.len() / 4;
    let mut planes = vec![0u8; raw.len()];
    for (k, b) in raw.as_chunks::<4>().0.iter().enumerate() {
        let v = i32::from_le_bytes(*b);
        let z = ((v << 1) ^ (v >> 31)) as u32;
        for (plane, byte) in z.to_le_bytes().into_iter().enumerate() {
            planes[plane * n + k] = byte;
        }
    }
    zstd::bulk::compress(&planes, BIND_ZSTD_LEVEL).expect("zstd compresses a buffer in memory")
}

/// Inverse of [`pack_entries`] for exactly `n` entries; `None` for bytes that do not decode to that many.
fn unpack_entries(packed: &[u8], n: usize) -> Option<Vec<i32>> {
    let planes = zstd::bulk::decompress(packed, 4 * n).ok()?;
    if planes.len() != 4 * n {
        return None;
    }
    Some(
        (0..n)
            .map(|k| {
                let z = u32::from_le_bytes([planes[k], planes[n + k], planes[2 * n + k], planes[3 * n + k]]);
                ((z >> 1) as i32) ^ -((z & 1) as i32)
            })
            .collect(),
    )
}

/// zstd level of the bound-sum frames: fast enough to pack an S6 sum on a few cores in about a second.
const BIND_ZSTD_LEVEL: i32 = 3;

/// The bind frames of `sum` appended to `out`: `BindBegin` (root, chunk count), `BindChunk` frames of up to
/// `BIND_CHUNKS_PER_FRAME` chunks in order (root, first chunk, count, the chunks' entries packed by [`pack_entries`]),
/// `BindEnd` (root). Nothing for the empty sum (its root is 32 zero bytes and attempts need no chunk). The groups are
/// packed on all cores.
pub fn bind_frames_into(sum: &BoundSum, out: &mut Vec<u8>) {
    let n = sum.leaves();
    if n == 0 {
        return;
    }
    let root = sum.root();
    let groups: Vec<(u64, u64)> =
        (0..n).step_by(BIND_CHUNKS_PER_FRAME).map(|c| (c, (n - c).min(BIND_CHUNKS_PER_FRAME as u64))).collect();
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get()).clamp(1, 16);
    let packed: Vec<Vec<u8>> = std::thread::scope(|scope| {
        let per = groups.len().div_ceil(threads).max(1);
        let handles: Vec<_> = groups
            .chunks(per)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|&(c, k)| {
                            let mut raw = Vec::with_capacity(k as usize * BIND_CHUNK * 4);
                            for j in c..c + k {
                                raw.extend_from_slice(&sum.chunk_bytes(j).expect("chunk in range"));
                            }
                            pack_entries(&raw)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("packing thread")).collect()
    });
    frame_into(out, MSG_BIND_BEGIN, &[&root, &(n as u32).to_le_bytes()]);
    for ((c, k), z) in groups.iter().zip(&packed) {
        frame_into(out, MSG_BIND_CHUNK, &[&root, &(*c as u32).to_le_bytes(), &(*k as u16).to_le_bytes(), z]);
    }
    frame_into(out, MSG_BIND_END, &[&root]);
}

/// The bind frames of a bound sum as a list (see [`bind_frames_into`]).
pub fn bind_frames(sum: &BoundSum) -> Vec<Vec<u8>> {
    let mut all = Vec::new();
    bind_frames_into(sum, &mut all);
    split_frames(&all)
}

/// Rebuilds a bound sum on the miner side; `end` checks the chunk count and that the chunks hash to the root.
#[derive(Default)]
pub struct BindAssembler {
    root: [u8; 32],
    n: u64,
    next: u64,
    entries: Vec<i32>,
}

impl BindAssembler {
    pub fn begin(&mut self, p: &[u8]) -> Result<(), FrameError> {
        if p.len() != 36 {
            return Err(FrameError::BadShape("bind begin is 36 bytes".into()));
        }
        self.root = p[..32].try_into().unwrap();
        self.n = u32::from_le_bytes(p[32..36].try_into().unwrap()) as u64;
        if self.n == 0 || self.n > 1 << 20 {
            return Err(FrameError::BadShape("bind chunk count out of range".into()));
        }
        self.next = 0;
        // grows with the chunks that arrive: a begin frame alone does not reserve up to 16 GiB
        self.entries = Vec::with_capacity(self.n.min(1 << 16) as usize * BIND_CHUNK);
        Ok(())
    }

    pub fn chunk(&mut self, p: &[u8]) -> Result<(), FrameError> {
        if p.len() < 38 || p[..32] != self.root {
            return Err(FrameError::BadShape("chunk of a bound sum that was not begun".into()));
        }
        let first = u32::from_le_bytes(p[32..36].try_into().unwrap()) as u64;
        let k = u16::from_le_bytes(p[36..38].try_into().unwrap()) as usize;
        if first != self.next || k == 0 || k > BIND_CHUNKS_PER_FRAME || first + k as u64 > self.n {
            return Err(FrameError::BadShape("bind chunks out of order".into()));
        }
        let values =
            unpack_entries(&p[38..], k * BIND_CHUNK).ok_or(FrameError::BadShape("bind chunks do not unpack".into()))?;
        self.entries.extend_from_slice(&values);
        self.next += k as u64;
        Ok(())
    }

    /// The completed sum and its root.
    pub fn end(&mut self, p: &[u8]) -> Result<([u8; 32], BoundSum), FrameError> {
        if p != self.root || self.next != self.n {
            return Err(FrameError::BadShape("bound sum incomplete".into()));
        }
        let sum = BoundSum::from_entries(self.n, &std::mem::take(&mut self.entries)).map_err(FrameError::BadShape)?;
        if sum.root() != self.root {
            return Err(FrameError::BadShape("bound sum does not match its root".into()));
        }
        Ok((self.root, sum))
    }
}

/// Largest coded update the frames carry (bytes, all lanes): far above the expected 13-38 MB (S6-S24) and the
/// ledger nodes' cap `MAX_DELTA_BYTES` per active set, and below what a damaged `begin` could make a miner reserve.
pub const DELTA_MAX: usize = 256 << 20;
/// Bytes of coded update per `DeltaChunk` frame.
const DELTA_PIECE: usize = 1 << 20;

/// A model step for a miner that holds the model before it (before this: the whole model at every tip, 161 MB at
/// P6 and about 400 MB at S6, made a miner spend more time downloading than mining).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delta {
    /// The weights id of the model it applies to, and of the model it gives.
    pub from: [u8; 32],
    pub to: [u8; 32],
    /// `h'` of the step (`STEP_t(h')`), and the `res_e` of the result.
    pub hprime: u32,
    pub res_e: i32,
    /// The coded-update stream of each lane (`nb_chain::ledger::lane_stream`), as ledger nodes are served it.
    pub streams: Vec<Vec<u8>>,
}

impl Delta {
    /// The step from `base` (weights id `from`) to `stepped`, its `h'` being `hprime`: one stream per lane.
    pub fn of(base: &State, stepped: &State, hprime: u32) -> Delta {
        let lanes = base.profile().lanes().max(1);
        Delta {
            from: base.weights_id(),
            to: stepped.weights_id(),
            hprime,
            res_e: stepped.res_e(),
            streams: (0..lanes).map(|l| nb_chain::ledger::lane_stream(base, stepped, l)).collect(),
        }
    }

    fn body(&self) -> Vec<u8> {
        let mut b = (self.streams.len() as u16).to_le_bytes().to_vec();
        for s in &self.streams {
            b.extend_from_slice(&(s.len() as u32).to_le_bytes());
            b.extend_from_slice(s);
        }
        b
    }

    /// The model this step gives, applied to `base` (which must have weights id `from`): decoded as ledger nodes do,
    /// then checked against `to`.
    pub fn apply(&self, base: &State) -> Result<State, String> {
        if base.profile().lanes().max(1) != self.streams.len() {
            return Err("a coded update for another lane count".into());
        }
        let u = nb_chain::ledger::decode_streams(base, &self.streams).ok_or("the coded update does not decode")?;
        let mut m = base.clone();
        m.apply_update(&u, self.hprime, self.res_e)?;
        if m.weights_id() != self.to {
            return Err("the stepped model does not match its weights id".into());
        }
        Ok(m)
    }
}

/// The frames of `d` appended to `out`: `DeltaBegin` (from, to, `h'`, `res_e`, body length), `DeltaChunk` frames of up
/// to 1 MiB of the body (to, offset, bytes), `DeltaEnd` (to). The body is `LE16 lanes`, then per lane `LE32 length ‖
/// stream`.
pub fn delta_frames_into(d: &Delta, out: &mut Vec<u8>) {
    let body = d.body();
    let mut begin = d.from.to_vec();
    begin.extend_from_slice(&d.to);
    begin.extend_from_slice(&d.hprime.to_le_bytes());
    begin.extend_from_slice(&d.res_e.to_le_bytes());
    begin.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.reserve(body.len() + body.len().div_ceil(DELTA_PIECE) * (5 + 36) + 120);
    frame_into(out, MSG_DELTA_BEGIN, &[&begin]);
    for (k, piece) in body.chunks(DELTA_PIECE).enumerate() {
        frame_into(out, MSG_DELTA_CHUNK, &[&d.to, &((k * DELTA_PIECE) as u32).to_le_bytes(), piece]);
    }
    frame_into(out, MSG_DELTA_END, &[&d.to]);
}

/// Rebuilds a [`Delta`] from its frames.
/// A delta's `begin`: from, to, `h'`, `res_e`, body length.
type DeltaHead = ([u8; 32], [u8; 32], u32, i32, usize);

#[derive(Default)]
pub struct DeltaAssembler {
    head: Option<DeltaHead>,
    body: Vec<u8>,
}

impl DeltaAssembler {
    pub fn begin(&mut self, p: &[u8]) -> Result<(), FrameError> {
        if p.len() != 76 {
            return Err(FrameError::BadShape("delta begin is 76 bytes".into()));
        }
        let len = u32::from_le_bytes(p[72..76].try_into().unwrap()) as usize;
        if !(2..=DELTA_MAX).contains(&len) {
            return Err(FrameError::BadShape("delta length out of range".into()));
        }
        self.head = Some((
            p[..32].try_into().unwrap(),
            p[32..64].try_into().unwrap(),
            u32::from_le_bytes(p[64..68].try_into().unwrap()),
            i32::from_le_bytes(p[68..72].try_into().unwrap()),
            len,
        ));
        self.body = Vec::with_capacity(len.min(64 << 20));
        Ok(())
    }

    pub fn chunk(&mut self, p: &[u8]) -> Result<(), FrameError> {
        let Some((_, to, _, _, len)) = self.head else {
            return Err(FrameError::BadShape("delta chunk without a begin".into()));
        };
        if p.len() < 36 || p[..32] != to {
            return Err(FrameError::BadShape("chunk of another delta".into()));
        }
        let off = u32::from_le_bytes(p[32..36].try_into().unwrap()) as usize;
        if off != self.body.len() || off + (p.len() - 36) > len {
            return Err(FrameError::BadShape("delta chunks out of order".into()));
        }
        self.body.extend_from_slice(&p[36..]);
        Ok(())
    }

    pub fn end(&mut self, p: &[u8]) -> Result<Delta, FrameError> {
        let (from, to, hprime, res_e, len) =
            self.head.take().ok_or(FrameError::BadShape("delta end without a begin".into()))?;
        let body = std::mem::take(&mut self.body);
        if p != to || body.len() != len {
            return Err(FrameError::BadShape("delta incomplete".into()));
        }
        let bad = || FrameError::BadShape("delta body does not decode".into());
        let lanes = u16::from_le_bytes(body[..2].try_into().unwrap()) as usize;
        let mut at = 2;
        let mut streams = Vec::with_capacity(lanes.min(256));
        for _ in 0..lanes {
            let n = u32::from_le_bytes(body.get(at..at + 4).ok_or_else(bad)?.try_into().unwrap()) as usize;
            streams.push(body.get(at + 4..at + 4 + n).ok_or_else(bad)?.to_vec());
            at += 4 + n;
        }
        if at != body.len() {
            return Err(bad());
        }
        Ok(Delta { from, to, hprime, res_e, streams })
    }
}

/// What a frame of the model channel gave a [`ModelChannel`].
#[derive(Debug, PartialEq, Eq)]
pub enum Taken {
    /// Nothing complete yet (a begin or chunk).
    Nothing,
    /// A model, by weights id (a whole model, or one stepped by a delta).
    Model([u8; 32]),
    /// A bound sum, by root.
    Sum([u8; 32]),
    /// A delta that cannot be used: its base model is not held, or the result does not check. The receiver asks for
    /// the whole model it leads to (`MSG_NEED`, `SEED_MODEL`, `to`).
    DeltaUnusable { to: [u8; 32], why: String },
}

/// The models and bound sums a miner (or a pool) holds, and the assemblers of the model channel: every frame of the
/// channel goes through [`ModelChannel::take`]. Keeps the current and the previous model and the last three sums (the
/// empty sum always).
pub struct ModelChannel {
    models: Vec<([u8; 32], Arc<State>)>,
    sums: Vec<([u8; 32], Arc<BoundSum>)>,
    /// Models and sums kept (2 and 4 for mining; a verifier keeps more: `keep_for_verifying`).
    keep_models: usize,
    keep_sums: usize,
    model: ModelAssembler,
    bind: BindAssembler,
    delta: DeltaAssembler,
}

impl Default for ModelChannel {
    fn default() -> Self {
        ModelChannel {
            models: Vec::new(),
            sums: vec![([0; 32], Arc::new(BoundSum::empty()))],
            keep_models: 2,
            keep_sums: 4,
            model: ModelAssembler::default(),
            bind: BindAssembler::default(),
            delta: DeltaAssembler::default(),
        }
    }
}

impl ModelChannel {
    /// Whether `msg_type` belongs to the model channel.
    pub fn carries(msg_type: u8) -> bool {
        matches!(
            msg_type,
            MSG_MODEL_BEGIN..=MSG_MODEL_END
                | MSG_MODEL_ZCHUNK
                | MSG_BIND_BEGIN..=MSG_BIND_END
                | MSG_DELTA_BEGIN..=MSG_DELTA_END
        )
    }

    /// Takes one frame of the channel. A frame that does not decode is an error (fatal for the session); a delta that
    /// cannot be used is not.
    pub fn take(&mut self, msg_type: u8, p: &[u8]) -> Result<Taken, FrameError> {
        Ok(match msg_type {
            MSG_MODEL_BEGIN => self.model.begin(p).map(|_| Taken::Nothing)?,
            MSG_MODEL_CHUNK => self.model.chunk(p).map(|_| Taken::Nothing)?,
            MSG_MODEL_ZCHUNK => self.model.zchunk(p).map(|_| Taken::Nothing)?,
            MSG_MODEL_END => {
                let (id, m) = self.model.end(p)?;
                self.add_model(id, Arc::new(m));
                Taken::Model(id)
            }
            MSG_BIND_BEGIN => self.bind.begin(p).map(|_| Taken::Nothing)?,
            MSG_BIND_CHUNK => self.bind.chunk(p).map(|_| Taken::Nothing)?,
            MSG_BIND_END => {
                let (root, s) = self.bind.end(p)?;
                self.add_sum(root, Arc::new(s));
                Taken::Sum(root)
            }
            MSG_DELTA_BEGIN => self.delta.begin(p).map(|_| Taken::Nothing)?,
            MSG_DELTA_CHUNK => self.delta.chunk(p).map(|_| Taken::Nothing)?,
            MSG_DELTA_END => {
                let d = self.delta.end(p)?;
                if self.model(&d.to).is_some() {
                    return Ok(Taken::Model(d.to));
                }
                let Some(base) = self.model(&d.from) else {
                    return Ok(Taken::DeltaUnusable { to: d.to, why: "its base model is not held".into() });
                };
                match d.apply(&base) {
                    Ok(m) => {
                        self.add_model(d.to, Arc::new(m));
                        Taken::Model(d.to)
                    }
                    Err(why) => Taken::DeltaUnusable { to: d.to, why },
                }
            }
            t => return Err(FrameError::BadType(t)),
        })
    }

    /// A miner that also verifies keeps 4 models and 5 sums: verification calls name the tip's model, its parent's
    /// (block lists, commitments) and, around reorganisations, older ones; with 2 kept, supplying one evicted another
    /// still needed, and calls thrashed (one model could be re-sent hundreds of times).
    pub fn keep_for_verifying(&mut self) {
        self.keep_models = 4;
        self.keep_sums = 5;
    }

    pub fn model(&self, id: &[u8; 32]) -> Option<Arc<State>> {
        self.models.iter().find(|(i, _)| i == id).map(|(_, m)| m.clone())
    }

    pub fn sum(&self, root: &[u8; 32]) -> Option<Arc<BoundSum>> {
        self.sums.iter().find(|(r, _)| r == root).map(|(_, s)| s.clone())
    }

    /// Keeps `m` as the current model (the one before stays, for a job still on it).
    pub fn add_model(&mut self, id: [u8; 32], m: Arc<State>) {
        self.models.retain(|(i, _)| *i != id);
        self.models.push((id, m));
        while self.models.len() > self.keep_models {
            self.models.remove(0);
        }
    }

    /// Keeps `s` (the empty sum always stays).
    pub fn add_sum(&mut self, root: [u8; 32], s: Arc<BoundSum>) {
        if self.sums.iter().any(|(r, _)| *r == root) {
            return;
        }
        self.sums.push((root, s));
        while self.sums.len() > self.keep_sums {
            self.sums.remove(1);
        }
    }
}

#[cfg(test)]
mod seed_tests {
    use super::*;

    #[test]
    fn seeds_and_refs_round_trip() {
        let s = Seeds {
            kind: SEED_BIND,
            id: [7; 32],
            urls: vec!["https://cdn.example/frames/bind-07".into(), "http://pool.example:8400/frames/bind-07".into()],
        };
        let f = s.encode();
        let FrameOut::Message { msg_type, payload, .. } = parse_frame(&f).unwrap() else { panic!() };
        assert_eq!((msg_type, Seeds::decode(payload).unwrap()), (MSG_SEEDS, s));
        let r = ref_frame(MSG_NEED, SEED_MODEL, &[9; 32]);
        let FrameOut::Message { payload, .. } = parse_frame(&r).unwrap() else { panic!() };
        assert_eq!(decode_ref(payload).unwrap(), (SEED_MODEL, [9; 32]));
        assert!(decode_ref(&[2; 33]).is_err());
        assert!(Seeds::decode(&[0; 10]).is_err());
    }
}

#[cfg(test)]
mod frame_type_tests {
    use super::*;

    // Every frame type a node or miner sends parses (MSG_STOP was refused as "unknown frame type 16", which ended the
    // miner's session at every stop).
    #[test]
    fn every_frame_type_parses() {
        for t in [
            MSG_HELLO,
            MSG_JOB,
            MSG_SET_SHARE_TARGET,
            MSG_SUBMIT,
            MSG_RESULT,
            MSG_SHARE,
            MSG_MODEL_BEGIN,
            MSG_MODEL_CHUNK,
            MSG_MODEL_ZCHUNK,
            MSG_MODEL_END,
            MSG_BIND_BEGIN,
            MSG_BIND_CHUNK,
            MSG_BIND_END,
            MSG_STOP,
            MSG_URL_OK,
            MSG_SEEDS,
            MSG_NEED,
            MSG_DELTA_BEGIN,
            MSG_DELTA_CHUNK,
            MSG_DELTA_END,
        ] {
            assert!(
                matches!(parse_frame(&frame(t, &[1, 2, 3])), Ok(FrameOut::Message { msg_type, .. }) if msg_type == t),
                "type {t}"
            );
        }
        assert!(parse_frame(&frame(200, &[])).is_err());
    }
}
