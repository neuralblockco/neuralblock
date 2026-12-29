//! Verification jobs: a pool's full node hands each replay its checks need to the pool server, which runs it on miners
//! it picks. A call is one method of the node's replay interface
//! (`nb_pow::neuralhash::eval::Evaluator`) with the share keys it names; the answer is the outcomes and, for calls that
//! add to a sum, the gradient sum, packed and sent in chunks before the reply.
//!
//! Frames (work protocol, after `Hello`): a miner that can run calls says so with `MSG_VERIFY_OK` (one flags byte,
//! `VERIFY_GPU` for a GPU with two kernel paths; a pool sends calls only to those); the pool
//! sends `MSG_VCALL`; the verifier answers with zero or more `MSG_VSUM` chunks, then `MSG_VREPLY`. The node and the pool
//! use the same frames on the pool's work session. Every decoder bounds its allocations as for a hostile peer.

use nb_codec::{Reader, write_varint};
use nb_pow::neuralhash::GradSum;

/// `VCall::flags`: answer with the sum's hash only (a committee member that is not sending the sum's data).
pub const CALL_HASH_ONLY: u8 = 1;

/// The error of a call whose model (`SEED_MODEL`) or bound sum (`SEED_BIND`) the verifier does not hold: the sender
/// sends it that file's frames and the call again; not a fault, never a strike. Text: `need <kind> <id hex>`.
pub fn need_error(kind: u8, id: &[u8; 32]) -> String {
    let hex: String = id.iter().map(|b| format!("{b:02x}")).collect();
    format!("need {kind} {hex}")
}

/// The (kind, id) of a [`need_error`], if `error` is one.
pub fn parse_need(error: &str) -> Option<(u8, [u8; 32])> {
    let mut it = error.strip_prefix("need ")?.split(' ');
    let kind: u8 = it.next()?.parse().ok()?;
    let hex = it.next()?;
    if hex.len() != 64 || it.next().is_some() {
        return None;
    }
    let mut id = [0u8; 32];
    for (i, b) in id.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
    }
    Some((kind, id))
}

/// Miner to pool: "this miner can run verification calls" (payload: one flags byte, may be empty).
pub const MSG_VERIFY_OK: u8 = 27;
/// `MSG_VERIFY_OK` payload flag: the sender verifies on a GPU with two kernel paths (only GPU miners verify for a pool).
pub const VERIFY_GPU: u8 = 1;
/// A call: see [`VCall`].
pub const MSG_VCALL: u8 = 28;
/// A chunk of a packed gradient sum: `id (u64) ‖ seq (u32) ‖ bytes`.
pub const MSG_VSUM: u8 = 29;
/// The answer to a call: see [`VReply`].
pub const MSG_VREPLY: u8 = 30;
/// Pool to node on the verification link: how many GPU verifiers can run calls now (payload: count, u32 LE). Sent when
/// the link comes up and whenever the count changes, so a node whose link dropped (a pool restart) or whose verifiers
/// left waits for them to be back instead of checking on the CPU.
pub const MSG_VERIFY_READY: u8 = 31;

/// The payload of `MSG_VERIFY_READY`.
pub fn ready_payload(count: u32) -> [u8; 4] {
    count.to_le_bytes()
}

/// The count of a `MSG_VERIFY_READY` payload.
pub fn parse_ready(payload: &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(payload.get(..4)?.try_into().ok()?))
}

/// Share keys per call at most (66 bytes each: a call stays well under the 2 MiB frame limit).
pub const MAX_CALL_ITEMS: usize = 16_384;
/// Bytes of packed sum per `MSG_VSUM` frame.
pub const SUM_CHUNK: usize = 1 << 20;
/// A packed sum is at most this large (a 433M-weight S24 sum packs to well under it).
pub const MAX_SUM_BYTES: u64 = 4 << 30;

/// The replay method a call runs (the `Evaluator` methods a full node uses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallKind {
    /// `tickets`: outcomes only.
    Tickets = 0,
    /// `add_to_sum` with `sign`: outcomes and the sum of the items' gradients (from zero).
    AddToSum = 1,
    /// `resident_add` into the verifier's running sum of `round`: outcomes only.
    ResidentAdd = 2,
    /// `resident_list` of `round`: outcomes and the exact sum of the items (a block's list).
    ResidentList = 3,
    /// `tickets` on the miner's second kernel path, by other miners than the first answer's: the check of a refusal.
    TicketsSecond = 4,
    /// `add_to_sum` on the second kernel path, by other miners.
    AddToSumSecond = 5,
    /// `tickets` decided by a larger quorum (majority), when two answers disagree.
    TicketsTiebreak = 6,
    /// `add_to_sum` decided by a larger quorum (majority).
    AddToSumTiebreak = 7,
}

impl CallKind {
    fn from_u8(b: u8) -> Option<CallKind> {
        Some(match b {
            0 => CallKind::Tickets,
            1 => CallKind::AddToSum,
            2 => CallKind::ResidentAdd,
            3 => CallKind::ResidentList,
            4 => CallKind::TicketsSecond,
            5 => CallKind::AddToSumSecond,
            6 => CallKind::TicketsTiebreak,
            7 => CallKind::AddToSumTiebreak,
            _ => return None,
        })
    }

    /// Whether the answer carries a sum.
    pub fn has_sum(self) -> bool {
        matches!(
            self,
            CallKind::AddToSum | CallKind::ResidentList | CallKind::AddToSumSecond | CallKind::AddToSumTiebreak
        )
    }

    /// Whether the call runs on the second kernel path.
    pub fn second_path(self) -> bool {
        matches!(self, CallKind::TicketsSecond | CallKind::AddToSumSecond)
    }

    /// Whether a larger quorum decides it by majority.
    pub fn tiebreak(self) -> bool {
        matches!(self, CallKind::TicketsTiebreak | CallKind::AddToSumTiebreak)
    }
}

/// One replay call: `id (u64) ‖ kind (u8) ‖ sign (i8) ‖ round (32) ‖ weights_id (32) ‖ bind_level (u8) ‖ bind_root (32)
/// ‖ count (varint) ‖ (key (32) ‖ lane (u16) ‖ lane file id (32))*`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VCall {
    pub id: u64,
    pub kind: CallKind,
    pub sign: i8,
    pub round: [u8; 32],
    pub weights_id: [u8; 32],
    pub bind_level: u8,
    pub bind_root: [u8; 32],
    /// `CALL_HASH_ONLY`: answer with the sum's BLAKE3 only (`VReply::sum_hash`), no `MSG_VSUM` chunks.
    pub flags: u8,
    /// Each attempt's key, lane and lane file (`Dataset::id`).
    pub items: Vec<([u8; 32], u16, [u8; 32])>,
}

fn bad(what: &str) -> String {
    format!("verification frame: {what}")
}

impl VCall {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(140 + 66 * self.items.len());
        out.extend_from_slice(&self.id.to_le_bytes());
        out.push(self.kind as u8);
        out.push(self.sign as u8);
        out.extend_from_slice(&self.round);
        out.extend_from_slice(&self.weights_id);
        out.push(self.bind_level);
        out.extend_from_slice(&self.bind_root);
        out.push(self.flags);
        write_varint(&mut out, self.items.len() as u64);
        for (key, lane, file) in &self.items {
            out.extend_from_slice(key);
            out.extend_from_slice(&lane.to_le_bytes());
            out.extend_from_slice(file);
        }
        out
    }

    pub fn decode(p: &[u8]) -> Result<VCall, String> {
        let mut r = Reader::new(p);
        let e = |_| bad("short call");
        let id = r.read_u64().map_err(e)?;
        let kind = CallKind::from_u8(r.read_u8().map_err(e)?).ok_or_else(|| bad("unknown call kind"))?;
        let sign = r.read_u8().map_err(e)? as i8;
        if sign != 1 && sign != -1 {
            return Err(bad("sign"));
        }
        let round: [u8; 32] = r.read_exact(32).map_err(e)?.try_into().unwrap();
        let weights_id: [u8; 32] = r.read_exact(32).map_err(e)?.try_into().unwrap();
        let bind_level = r.read_u8().map_err(e)?;
        if bind_level > 2 {
            return Err(bad("bind level"));
        }
        let bind_root: [u8; 32] = r.read_exact(32).map_err(e)?.try_into().unwrap();
        let flags = r.read_u8().map_err(e)?;
        let n = r.read_varint().map_err(e)?;
        if n > MAX_CALL_ITEMS as u64 {
            return Err(bad("too many items"));
        }
        let mut items = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let key: [u8; 32] = r.read_exact(32).map_err(e)?.try_into().unwrap();
            let lane = r.read_u16().map_err(e)?;
            let file: [u8; 32] = r.read_exact(32).map_err(e)?.try_into().unwrap();
            items.push((key, lane, file));
        }
        r.expect_done().map_err(|_| bad("trailing bytes"))?;
        Ok(VCall { id, kind, sign, round, weights_id, bind_level, bind_root, flags, items })
    }
}

/// The answer to a call: `id (u64) ‖ status (u8: 0 ok, 1 error) ‖ message (varint length ≤ 256, utf8) ‖ count (varint) ‖
/// (ticket (32) ‖ hmax (i64))* ‖ sum length (u64; 0 when no sum)`. The sum's `MSG_VSUM` chunks come before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VReply {
    pub id: u64,
    pub error: Option<String>,
    pub outcomes: Vec<([u8; 32], i64)>,
    pub sum_len: u64,
    /// BLAKE3 of the packed sum (zero when there is none): with `CALL_HASH_ONLY` the only proof of the sum.
    pub sum_hash: [u8; 32],
}

impl VReply {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + 40 * self.outcomes.len());
        out.extend_from_slice(&self.id.to_le_bytes());
        out.push(self.error.is_some() as u8);
        let msg = self.error.as_deref().unwrap_or("").as_bytes();
        let msg = &msg[..msg.len().min(256)];
        write_varint(&mut out, msg.len() as u64);
        out.extend_from_slice(msg);
        write_varint(&mut out, self.outcomes.len() as u64);
        for (t, h) in &self.outcomes {
            out.extend_from_slice(t);
            out.extend_from_slice(&h.to_le_bytes());
        }
        out.extend_from_slice(&self.sum_len.to_le_bytes());
        out.extend_from_slice(&self.sum_hash);
        out
    }

    pub fn decode(p: &[u8]) -> Result<VReply, String> {
        let mut r = Reader::new(p);
        let e = |_| bad("short reply");
        let id = r.read_u64().map_err(e)?;
        let status = r.read_u8().map_err(e)?;
        let len = r.read_varint().map_err(e)?;
        if len > 256 {
            return Err(bad("message too long"));
        }
        let msg = String::from_utf8_lossy(r.read_exact(len as usize).map_err(e)?).into_owned();
        let n = r.read_varint().map_err(e)?;
        if n > MAX_CALL_ITEMS as u64 {
            return Err(bad("too many outcomes"));
        }
        let mut outcomes = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let t: [u8; 32] = r.read_exact(32).map_err(e)?.try_into().unwrap();
            let h = r.read_u64().map_err(e)? as i64;
            outcomes.push((t, h));
        }
        let sum_len = r.read_u64().map_err(e)?;
        if sum_len > MAX_SUM_BYTES {
            return Err(bad("sum too large"));
        }
        let sum_hash: [u8; 32] = r.read_exact(32).map_err(e)?.try_into().unwrap();
        r.expect_done().map_err(|_| bad("trailing bytes"))?;
        let error = match status {
            0 => None,
            1 => Some(msg),
            _ => return Err(bad("status")),
        };
        Ok(VReply { id, error, outcomes, sum_len, sum_hash })
    }
}

/// `MSG_VSUM` payloads for `packed` (the sum of call `id`), in order.
pub fn sum_chunks(id: u64, packed: &[u8]) -> Vec<Vec<u8>> {
    packed
        .chunks(SUM_CHUNK)
        .enumerate()
        .map(|(i, c)| {
            let mut p = Vec::with_capacity(12 + c.len());
            p.extend_from_slice(&id.to_le_bytes());
            p.extend_from_slice(&(i as u32).to_le_bytes());
            p.extend_from_slice(c);
            p
        })
        .collect()
}

/// Splits a `MSG_VSUM` payload into its call id, sequence number and bytes.
pub fn parse_sum_chunk(p: &[u8]) -> Result<(u64, u32, &[u8]), String> {
    if p.len() < 12 {
        return Err(bad("short sum chunk"));
    }
    let id = u64::from_le_bytes(p[..8].try_into().unwrap());
    let seq = u32::from_le_bytes(p[8..12].try_into().unwrap());
    Ok((id, seq, &p[12..]))
}

const SUM_ZSTD_LEVEL: i32 = 3;

/// A gradient sum as bytes: `count (u64) ‖ hmax (i64) ‖ res_e flag (u8) ‖ res_e (i32) ‖ tensors (u32) ‖ (present (u8) ‖
/// length (u64))* ‖ entries`, the entries of the present tensors in order as zigzag i64 in 8 byte planes, zstd-packed
/// (the sums are mostly small values of either sign, so the high planes compress away).
pub fn pack_sum(sum: &GradSum) -> Vec<u8> {
    let tensors = sum.tensor_sums();
    let mut out = Vec::new();
    out.extend_from_slice(&(sum.count() as u64).to_le_bytes());
    out.extend_from_slice(&sum.hmax().to_le_bytes());
    out.push(sum.res_e().is_some() as u8);
    out.extend_from_slice(&sum.res_e().unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    let mut n = 0usize;
    for t in tensors {
        out.push(t.is_some() as u8);
        let len = t.as_ref().map_or(0, |v| v.len());
        out.extend_from_slice(&(len as u64).to_le_bytes());
        n += len;
    }
    let mut planes = vec![0u8; 8 * n];
    for (k, v) in tensors.iter().flatten().flatten().enumerate() {
        let z = ((v << 1) ^ (v >> 63)) as u64;
        for (plane, byte) in z.to_le_bytes().into_iter().enumerate() {
            planes[plane * n + k] = byte;
        }
    }
    out.extend_from_slice(&zstd::bulk::compress(&planes, SUM_ZSTD_LEVEL).expect("zstd compresses in memory"));
    out
}

/// Inverse of [`pack_sum`]. `max_entries` bounds what a peer can make the receiver allocate (the profile's weight count).
pub fn unpack_sum(bytes: &[u8], max_entries: usize) -> Result<GradSum, String> {
    let mut r = Reader::new(bytes);
    let e = |_| bad("short sum");
    let count = r.read_u64().map_err(e)? as usize;
    let hmax = r.read_u64().map_err(e)? as i64;
    let has_res = r.read_u8().map_err(e)?;
    let res = r.read_u32().map_err(e)? as i32;
    let nt = r.read_u32().map_err(e)? as usize;
    if nt > 4096 {
        return Err(bad("too many tensors"));
    }
    let mut lens = Vec::with_capacity(nt);
    let mut n = 0usize;
    for _ in 0..nt {
        let present = r.read_u8().map_err(e)?;
        let len = r.read_u64().map_err(e)? as usize;
        n = n.checked_add(len).ok_or_else(|| bad("length overflow"))?;
        if n > max_entries {
            return Err(bad("more entries than the model has"));
        }
        lens.push((present == 1, len));
    }
    let packed = &bytes[bytes.len() - r.remaining()..];
    let planes = zstd::bulk::decompress(packed, 8 * n).map_err(|_| bad("sum does not unpack"))?;
    if planes.len() != 8 * n {
        return Err(bad("sum has the wrong size"));
    }
    let mut sums = Vec::with_capacity(nt);
    let mut k = 0;
    for (present, len) in lens {
        if !present {
            sums.push(None);
            continue;
        }
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            let mut b = [0u8; 8];
            for (plane, byte) in b.iter_mut().enumerate() {
                *byte = planes[plane * n + k];
            }
            let z = u64::from_le_bytes(b);
            v.push(((z >> 1) as i64) ^ -((z & 1) as i64));
            k += 1;
        }
        sums.push(Some(v));
    }
    Ok(GradSum::from_parts(sums, count, hmax, (has_res == 1).then_some(res)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_and_replies_round_trip() {
        let c = VCall {
            id: 7,
            kind: CallKind::ResidentList,
            sign: -1,
            round: [1; 32],
            weights_id: [2; 32],
            bind_level: 2,
            bind_root: [3; 32],
            flags: 0,
            items: vec![([4; 32], 0, [6; 32]), ([5; 32], 3, [7; 32])],
        };
        assert_eq!(VCall::decode(&c.encode()).unwrap(), c);
        let r = VReply {
            id: 7,
            error: None,
            outcomes: vec![([9; 32], -5), ([8; 32], 1 << 40)],
            sum_len: 12345,
            sum_hash: [0; 32],
        };
        assert_eq!(VReply::decode(&r.encode()).unwrap(), r);
        let e = VReply {
            id: 8,
            error: Some("device out of service".into()),
            outcomes: vec![],
            sum_len: 0,
            sum_hash: [0; 32],
        };
        assert_eq!(VReply::decode(&e.encode()).unwrap(), e);
        let mut long = c.encode();
        long.push(0);
        assert!(VCall::decode(&long).is_err(), "trailing bytes");
    }

    #[test]
    fn a_sum_packs_and_unpacks_exactly() {
        let sums = vec![Some(vec![0i64, -1, 1, i64::MAX, i64::MIN, 300, -70_000]), None, Some(vec![5; 1000])];
        let s = GradSum::from_parts(sums.clone(), 12, 99, Some(-3));
        let packed = pack_sum(&s);
        let back = unpack_sum(&packed, 2000).unwrap();
        assert_eq!(back.tensor_sums(), &sums[..]);
        assert_eq!((back.count(), back.hmax(), back.res_e()), (12, 99, Some(-3)));
        assert_eq!(back.fingerprint(), s.fingerprint());
        assert!(unpack_sum(&packed, 100).is_err(), "bounded by the model size");
        let chunks = sum_chunks(4, &packed);
        let joined: Vec<u8> = chunks.iter().flat_map(|c| parse_sum_chunk(c).unwrap().2.to_vec()).collect();
        assert_eq!(joined, packed);
    }
}
