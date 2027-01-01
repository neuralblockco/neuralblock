// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Peer-to-peer layer on `std::net`, one thread per
//! session, blocking sockets.
//!
//! Framing: `magic (4) || command (12) || length (u32 LE) ||
//! checksum (4) || payload`, the checksum being the first 4 bytes of
//! `BLAKE3(payload)`. A framing, checksum or decode error closes the session.
//! The handshake is `version` then `verack`; the session closes on a different
//! genesis id or protocol, or on the node's own nonce.
//!
//! Synchronisation is sequential: `getblocks` -> `inv` -> `getdata` for at most
//! `GETDATA_BLOCKS` blocks -> `block`, then `getblocks` again when the last
//! block of the batch was validated. A block needs the models of its two
//! ancestors, so blocks cannot be validated out of order. New blocks and transactions are relayed with `inv`, new share
//! records with `shares`.
//!
//! Local policy only: no rule here affects consensus. A peer is banned for
//! 24 hours only for a block with an invalid proof of work or share, or a
//! share record above the share target; the budget
//! of ticket evaluations is per session. With `--trust-loopback` a loopback
//! address is not banned: its session ends and it may connect again.

use std::collections::BTreeMap;
use std::io::{self, Read};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use nb_block::Header;
use nb_chain::Block;
use nb_chain::block::{SHARE_RECORD_BYTES, ShareRecord};
use nb_chain::tx::Transaction;
use nb_codec::{Reader, write_varint};

use crate::addrbook::{encode_addr, parse_addr};
use crate::budget::TokenBucket;
use crate::node::{BlockOutcome, InvKind, Node, NodeError};

mod outbox;
use outbox::Outbox;

/// Maximum payload of a message in bytes, every command but `block` (the node rules).
pub const MAX_PAYLOAD: usize = 2 * 1024 * 1024;
/// Maximum payload of a `block` message: a block may reach `MAX_BLOCK_BYTES` (the node rules, 1.01).
pub const MAX_BLOCK_PAYLOAD: usize = 8 * 1024 * 1024;
/// Share records per `shares` message (the node rules).
pub const SHARES_PER_MESSAGE: usize = 16_384;

/// The payload limit of `command`.
pub fn payload_limit(command: &str) -> usize {
    if command == CMD_BLOCK { MAX_BLOCK_PAYLOAD } else { MAX_PAYLOAD }
}
/// 4 magic + 12 command + 4 length + 4 checksum.
const HEADER_BYTES: usize = 24;

const CMD_VERSION: &str = "version";
const CMD_VERACK: &str = "verack";
const CMD_PING: &str = "ping";
const CMD_PONG: &str = "pong";
const CMD_GETADDR: &str = "getaddr";
const CMD_ADDR: &str = "addr";
const CMD_GETHEADERS: &str = "getheaders";
const CMD_HEADERS: &str = "headers";
/// Blocks requested per `getdata`; the next batch is requested after the last
/// block of this one was validated.
const GETDATA_BLOCKS: usize = 16;
const CMD_GETBLOCKS: &str = "getblocks";
const CMD_INV: &str = "inv";
const CMD_GETDATA: &str = "getdata";
const CMD_NOTFOUND: &str = "notfound";
const CMD_BLOCK: &str = "block";
const CMD_TX: &str = "tx";
const CMD_SHARES: &str = "shares";

#[derive(Clone, Debug)]
pub struct PeerInfo {
    pub id: u64,
    pub address: String,
    pub inbound: bool,
    pub version: u32,
    pub user_agent: String,
    pub height: u32,
    pub connected_secs: u64,
    pub handshake: bool,
    /// The peer said it is a full node (`version` services bit 0); a ledger node otherwise.
    pub full: bool,
    /// A block-only session (`version` services bit 1 on either side): blocks and what checking them needs, but no
    /// transactions, shares or addresses (as Bitcoin Core's block-relay-only connections).
    pub block_only: bool,
    /// The random nonce of the peer's `version`: one per node process, so two sessions with the same nonce are one
    /// node (an inbound and an outbound connection to the same peer). 0 before its `version`.
    pub nonce: u64,
}

/// One connected session. Relays from other threads and the session thread
/// add whole frames to the queue of the writer, so frames do not interleave.
struct PeerEntry {
    info: PeerInfo,
    writer: Arc<Outbox>,
    started: Instant,
    ip: std::net::IpAddr,
}

/// A write to a peer that makes no progress for this long ends the session (the node rules).
/// The work service uses the same limit for its sessions.
pub(crate) const WRITE_TIMEOUT: Duration = Duration::from_secs(30);
/// A peer that has not completed the handshake within this time is dropped.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// Slots kept for the outbound connections the node opens itself: the book's full-relay and block-only connections
/// (`addrbook::FULL_OUTBOUND` + `addrbook::BLOCK_ONLY_OUTBOUND`).
const OUTBOUND_RESERVED: usize = crate::addrbook::FULL_OUTBOUND + crate::addrbook::BLOCK_ONLY_OUTBOUND;
/// Inbound sessions accepted from one IP address (loopback excepted).
const MAX_INBOUND_PER_IP: usize = 2;

/// The connected sessions, at most `limit`; a session beyond the limit is
/// closed at once. Inbound sessions may use all but `OUTBOUND_RESERVED` slots,
/// at most `MAX_INBOUND_PER_IP` from one address.
pub struct PeerSet {
    limit: usize,
    next_id: AtomicU64,
    peers: Mutex<BTreeMap<u64, PeerEntry>>,
    /// `setnetworkactive`: false closes every session and refuses new ones, inbound and outbound.
    active: AtomicBool,
}

impl PeerSet {
    pub fn new(limit: usize) -> PeerSet {
        PeerSet { limit, next_id: AtomicU64::new(1), peers: Mutex::new(BTreeMap::new()), active: AtomicBool::new(true) }
    }

    /// Whether P2P traffic is on (`setnetworkactive`).
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    /// Turns P2P traffic on or off (`setnetworkactive`, as Bitcoin Core's): off closes every session at once and
    /// refuses new ones; on lets the node connect again (the daemon's connection loop dials its peers).
    pub fn set_active(&self, on: bool) {
        self.active.store(on, Ordering::SeqCst);
        if !on {
            let writers: Vec<Arc<Outbox>> =
                self.peers.lock().expect("peer lock").values().map(|e| e.writer.clone()).collect();
            for w in writers {
                w.close();
            }
        }
    }

    fn add(&self, peer: SocketAddr, inbound: bool, writer: Arc<Outbox>) -> Option<u64> {
        let mut peers = self.peers.lock().expect("peer lock");
        if !self.is_active() || self.limit == 0 || peers.len() >= self.limit {
            return None;
        }
        if inbound {
            let inbound_count = peers.values().filter(|e| e.info.inbound).count();
            let same_ip = peers.values().filter(|e| e.info.inbound && e.ip == peer.ip()).count();
            if inbound_count + OUTBOUND_RESERVED.min(self.limit.saturating_sub(1)) >= self.limit
                || (!peer.ip().is_loopback() && same_ip >= MAX_INBOUND_PER_IP)
            {
                return None;
            }
        }
        let address = peer.to_string();
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        peers.insert(
            id,
            PeerEntry {
                info: PeerInfo {
                    id,
                    address,
                    inbound,
                    version: 0,
                    user_agent: String::new(),
                    height: 0,
                    connected_secs: 0,
                    handshake: false,
                    full: false,
                    block_only: false,
                    nonce: 0,
                },
                writer,
                started: Instant::now(),
                ip: peer.ip(),
            },
        );
        Some(id)
    }

    fn remove(&self, id: u64) {
        // Also called while a session unwinds (`Slot`): a poisoned lock must not turn that into an abort.
        self.peers.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }

    fn update<F: FnOnce(&mut PeerInfo)>(&self, id: u64, f: F) {
        if let Some(entry) = self.peers.lock().expect("peer lock").get_mut(&id) {
            f(&mut entry.info);
        }
    }

    pub fn len(&self) -> usize {
        self.peers.lock().expect("peer lock").len()
    }

    /// True when a session with this exact address is connected.
    pub fn is_connected(&self, addr: &SocketAddr) -> bool {
        let text = addr.to_string();
        self.peers.lock().expect("peer lock").values().any(|e| e.info.address == text)
    }

    /// A pending session occupies a slot but cannot yet serve as a connected seed.
    pub(crate) fn has_handshake(&self, addr: &SocketAddr) -> bool {
        let text = addr.to_string();
        self.peers.lock().expect("peer lock").values().any(|e| e.info.handshake && e.info.address == text)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn info(&self) -> Vec<PeerInfo> {
        let peers = self.peers.lock().expect("peer lock");
        let mut out = Vec::with_capacity(peers.len());
        for entry in peers.values() {
            let mut info = entry.info.clone();
            info.connected_secs = entry.started.elapsed().as_secs();
            out.push(info);
        }
        out
    }

    /// The IP address of a session.
    /// The best height session `id` has shown (its `version`, then the blocks it announced or sent); 0 if unknown.
    pub(crate) fn height_of(&self, id: u64) -> u32 {
        self.peers.lock().expect("peer lock").get(&id).map_or(0, |e| e.info.height)
    }

    /// The best height any peer that completed the handshake has shown (0 with none): what the node's own height is
    /// compared with to tell whether it is behind, as Bitcoin Core compares its blocks with the best header it knows.
    pub fn best_peer_height(&self) -> u32 {
        self.peers
            .lock()
            .expect("peer lock")
            .values()
            .filter(|e| e.info.handshake)
            .map(|e| e.info.height)
            .max()
            .unwrap_or(0)
    }

    /// How many handshaken peers, counted once per address, report a height above `height` + `margin` (a peer's
    /// height is its claim from its headers; two of them from different addresses hold the work of a node behind).
    pub fn peers_ahead(&self, height: u32, margin: u32) -> usize {
        let peers = self.peers.lock().expect("peer lock");
        let mut ips: Vec<String> = peers
            .values()
            .filter(|e| e.info.handshake && e.info.height > height.saturating_add(margin))
            .map(|e| e.info.address.rsplit_once(':').map_or(e.info.address.clone(), |(ip, _)| ip.to_string()))
            .collect();
        ips.sort();
        ips.dedup();
        ips.len()
    }

    /// Whether session `id` said it is a full node.
    pub(crate) fn is_full(&self, id: u64) -> bool {
        self.peers.lock().expect("peer lock").get(&id).is_some_and(|e| e.info.full)
    }

    pub(crate) fn ip_of(&self, id: u64) -> Option<std::net::IpAddr> {
        self.peers.lock().expect("peer lock").get(&id).map(|e| e.ip)
    }

    /// The sessions that completed the handshake and said they are full nodes.
    pub(crate) fn full_sessions(&self) -> Vec<u64> {
        let peers = self.peers.lock().expect("peer lock");
        peers.iter().filter(|(_, e)| e.info.handshake && e.info.full).map(|(id, _)| *id).collect()
    }

    /// Queues one frame for each of the sessions `ids` (relay semantics: never waits).
    pub(crate) fn send_to(&self, ids: &[u64], frame: &[u8]) {
        if ids.is_empty() {
            return;
        }
        let frame: Arc<[u8]> = frame.into();
        let peers = self.peers.lock().expect("peer lock");
        for id in ids {
            if let Some(entry) = peers.get(id) {
                let _ = entry.writer.relay(&frame);
            }
        }
    }

    /// As `broadcast`, ahead of every frame already queued (evidence, the node rules).
    pub(crate) fn broadcast_first(&self, frame: &[u8], except: Option<u64>) {
        let frame: Arc<[u8]> = frame.into();
        let peers = self.peers.lock().expect("peer lock");
        for (_, entry) in peers.iter().filter(|(id, _)| Some(**id) != except) {
            let _ = entry.writer.relay_first(&frame);
        }
    }

    /// As `broadcast`, but not to block-only sessions: for transactions and shares.
    pub(crate) fn broadcast_relay(&self, frame: &[u8], except: Option<u64>) {
        let frame: Arc<[u8]> = frame.into();
        let peers = self.peers.lock().expect("peer lock");
        for (_, entry) in peers.iter().filter(|(id, e)| Some(**id) != except && !e.info.block_only) {
            let _ = entry.writer.relay(&frame);
        }
    }

    /// The outbound sessions that completed the handshake, block-only first (the anchors saved at shutdown).
    pub fn outbound(&self) -> Vec<(SocketAddr, bool)> {
        let peers = self.peers.lock().expect("peer lock");
        let mut v: Vec<(SocketAddr, bool)> = peers
            .values()
            .filter(|e| !e.info.inbound && e.info.handshake)
            .filter_map(|e| e.info.address.parse().ok().map(|a| (a, e.info.block_only)))
            .collect();
        v.sort_by_key(|(_, block_only)| !*block_only);
        v
    }

    /// Queues one frame for every session but `except` and returns at once:
    /// no peer can delay the relay to the others.
    pub(crate) fn broadcast(&self, frame: &[u8], except: Option<u64>) {
        let frame: Arc<[u8]> = frame.into();
        let peers = self.peers.lock().expect("peer lock");
        for (_, entry) in peers.iter().filter(|(id, _)| Some(**id) != except) {
            let _ = entry.writer.relay(&frame);
        }
    }
}

/// Queues one frame of a session for its peer; waits while the queue of that
/// peer is full, and fails when the peer is closed (see `outbox`).
fn write_all(writer: &Arc<Outbox>, frame: &[u8]) -> io::Result<()> {
    writer.send(frame)
}

fn command_bytes(command: &str) -> Result<[u8; 12], String> {
    let bytes = command.as_bytes();
    if bytes.len() > 12 || !bytes.is_ascii() {
        return Err("command must be at most 12 ASCII bytes".into());
    }
    let mut out = [0u8; 12];
    out[..bytes.len()].copy_from_slice(bytes);
    Ok(out)
}

/// Frames `payload` as a message of `command`.
/// Fails when the command exceeds 12 ASCII bytes or the payload its limit (8 MiB for `block`, 2 MiB otherwise).
pub fn encode_message(magic: [u8; 4], command: &str, payload: &[u8]) -> Result<Vec<u8>, String> {
    if payload.len() > payload_limit(command) {
        return Err(format!("{command} payload over its limit"));
    }
    let mut out = Vec::with_capacity(HEADER_BYTES + payload.len());
    out.extend_from_slice(&magic);
    out.extend_from_slice(&command_bytes(command)?);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&blake3::hash(payload).as_bytes()[..4]);
    out.extend_from_slice(payload);
    Ok(out)
}

/// Fills `buf`. Returns `Ok(false)` when the peer closed the connection. With
/// `idle_ok` a read timeout before the first byte is returned as the I/O
/// error; any other timeout is `InvalidData`.
fn read_full(stream: &mut TcpStream, buf: &mut [u8], idle_ok: bool) -> io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        match stream.read(&mut buf[filled..]) {
            Ok(0) => return Ok(false),
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => {
                if idle_ok && filled == 0 {
                    return Err(e);
                }
                return Err(io::Error::new(io::ErrorKind::InvalidData, "read timeout inside a message"));
            }
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

pub struct Message {
    pub command: String,
    pub payload: Vec<u8>,
}

/// Reads one message. `Ok(None)` is a clean close between messages. The order
/// of checks bounds the allocation: the length is checked against
/// `MAX_PAYLOAD` before the payload buffer exists, and magic before length.
/// A read timeout before the first byte of a message is returned as is (the
/// session is idle); a timeout after part of a header or payload was read is
/// an `InvalidData` error, because the stream is then in the middle of a frame.
pub fn read_message(stream: &mut TcpStream, magic: [u8; 4]) -> io::Result<Option<Message>> {
    let mut header = [0u8; HEADER_BYTES];
    if !read_full(stream, &mut header, true)? {
        return Ok(None);
    }
    if header[..4] != magic {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "wrong network magic"));
    }
    let command_end = header[4..16].iter().position(|b| *b == 0).unwrap_or(12);
    if !header[4..4 + command_end].is_ascii() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "command is not ASCII"));
    }
    let command = String::from_utf8(header[4..4 + command_end].to_vec()).unwrap();
    let len = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    if len > payload_limit(&command) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "payload over its command's limit"));
    }
    let mut payload = vec![0u8; len];
    if !read_full(stream, &mut payload, false)? {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    let checksum = u32::from_le_bytes(header[20..24].try_into().unwrap());
    if checksum != u32::from_le_bytes(blake3::hash(&payload).as_bytes()[..4].try_into().unwrap()) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "payload checksum"));
    }
    Ok(Some(Message { command, payload }))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionMsg {
    pub protocol: u32,
    pub height: u32,
    pub nonce: u64,
    pub genesis: [u8; 32],
    pub port: u16,
    /// Bit 0: a full node (replays the listed shares, holds the bound sums, serves `wbind`, sync points and fraud
    /// bundles); clear on a ledger node. Bit 1 (`SERVICE_BLOCK_ONLY`): a block-only session. Other bits are zero.
    pub services: u8,
    pub user_agent: String,
}

/// `services` bit 0 of a full node.
pub const SERVICE_FULL: u8 = 1;
/// `services` bit 1: the sender opened this session as block-only (blocks, model updates, evidence and sync; no
/// transactions, shares or addresses), as Bitcoin Core's block-relay-only connections. Local policy, per session.
pub const SERVICE_BLOCK_ONLY: u8 = 2;

impl VersionMsg {
    /// The payload of `version` (also used by `nb-seeder`'s crawler).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.protocol.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.extend_from_slice(&self.nonce.to_le_bytes());
        out.extend_from_slice(&self.genesis);
        out.extend_from_slice(&self.port.to_le_bytes());
        out.push(self.services);
        write_varint(&mut out, self.user_agent.len() as u64);
        out.extend_from_slice(self.user_agent.as_bytes());
        out
    }

    pub fn decode(payload: &[u8]) -> Result<VersionMsg, String> {
        let mut r = Reader::new(payload);
        let shape = |e: nb_codec::CodecError| e.to_string();
        let protocol = r.read_u32().map_err(shape)?;
        let height = r.read_u32().map_err(shape)?;
        let nonce = r.read_u64().map_err(shape)?;
        let genesis: [u8; 32] = r.read_exact(32).map_err(shape)?.try_into().unwrap();
        let port = r.read_u16().map_err(shape)?;
        let services = r.read_u8().map_err(shape)?;
        let n = r.read_varint().map_err(shape)?;
        // The length is checked before it is used to read, so it cannot
        // request an oversized read.
        if n > 256 {
            return Err("user agent too long".into());
        }
        let user_agent = String::from_utf8(r.read_exact(n as usize).map_err(shape)?.to_vec())
            .map_err(|_| "user agent is not utf8".to_string())?;
        r.expect_done().map_err(shape)?;
        Ok(VersionMsg { protocol, height, nonce, genesis, port, services, user_agent })
    }
}

/// Locator payload: `count (varint, at most 64) || ids (32 bytes each)`.
/// Asks every peer for headers and blocks after this node's locator: after the chain was cut back (invalidateblock with
/// no better branch held), a peer's longer chain is fetched without waiting for its next announcement (before, a node
/// cut back to an old block stayed there until its sessions were reopened).
pub(crate) fn ask_all_for_chain(node: &Node) {
    let magic = node.network().magic;
    let locator = locator_payload(&node.locator());
    for cmd in [CMD_GETHEADERS, CMD_GETBLOCKS] {
        if let Ok(frame) = encode_message(magic, cmd, &locator) {
            node.peers.broadcast(&frame, None);
        }
    }
}

fn locator_payload(locator: &[[u8; 32]]) -> Vec<u8> {
    let mut out = Vec::new();
    write_varint(&mut out, locator.len() as u64);
    for id in locator.iter().take(64) {
        out.extend_from_slice(id);
    }
    out
}

fn parse_locator(payload: &[u8]) -> Result<Vec<[u8; 32]>, String> {
    let mut r = Reader::new(payload);
    let n = r.read_varint().map_err(|e| e.to_string())?;
    if n > 64 {
        return Err("locator too long".into());
    }
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        out.push(r.read_exact(32).map_err(|e| e.to_string())?.try_into().unwrap());
    }
    r.expect_done().map_err(|e| e.to_string())?;
    Ok(out)
}

fn headers_payload(headers: &[Header]) -> Vec<u8> {
    let mut out = Vec::new();
    write_varint(&mut out, headers.len() as u64);
    for h in headers {
        out.extend_from_slice(&h.encode());
    }
    out
}

/// `inv`, `getdata` and `notfound` payload: `count (varint) || (kind (u8), id (32))*`.
fn inv_payload(entries: &[(u8, [u8; 32])]) -> Vec<u8> {
    let mut out = Vec::new();
    write_varint(&mut out, entries.len() as u64);
    for (kind, id) in entries {
        out.push(*kind);
        out.extend_from_slice(id);
    }
    out
}

fn parse_inv(payload: &[u8]) -> Result<Vec<(u8, [u8; 32])>, String> {
    let mut r = Reader::new(payload);
    let n = r.read_varint().map_err(|e| e.to_string())?;
    // 5000 entries of 33 bytes fit in `MAX_PAYLOAD`.
    if n > 5000 {
        return Err("inventory list over 5000".into());
    }
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let kind = r.read_u8().map_err(|e| e.to_string())?;
        if kind != InvKind::Block as u8 && kind != InvKind::Tx as u8 {
            return Err("unknown inventory kind".into());
        }
        let id: [u8; 32] = r.read_exact(32).map_err(|e| e.to_string())?.try_into().unwrap();
        out.push((kind, id));
    }
    r.expect_done().map_err(|e| e.to_string())?;
    Ok(out)
}

/// One `inv` message for the node's relay path.
pub fn inv_frame(magic: [u8; 4], kind: InvKind, ids: &[[u8; 32]]) -> Result<Vec<u8>, String> {
    let entries: Vec<(u8, [u8; 32])> = ids.iter().take(5000).map(|id| (kind as u8, *id)).collect();
    encode_message(magic, CMD_INV, &inv_payload(&entries))
}

/// `shares` payload: `parent (32) || flags (u8) || count (varint) || record (48)*`, the records in strictly
/// increasing order. This node sends no digests (flags 0).
fn shares_payload(parent: &[u8; 32], records: &[ShareRecord]) -> Vec<u8> {
    let mut out = parent.to_vec();
    out.push(0);
    write_varint(&mut out, records.len() as u64);
    for r in records {
        out.extend_from_slice(&r.to_bytes());
    }
    out
}

/// Decodes a `shares` payload. Refuses unknown flags, more than `SHARES_PER_MESSAGE` records, records that are not
/// strictly increasing and any trailing byte. Digests (flags bit 0) are read and not used: every record is replayed.
fn parse_shares(payload: &[u8]) -> Result<([u8; 32], Vec<ShareRecord>), String> {
    let mut r = Reader::new(payload);
    let parent: [u8; 32] = r.read_exact(32).map_err(|e| e.to_string())?.try_into().unwrap();
    let flags = r.read_u8().map_err(|e| e.to_string())?;
    if flags & !1 != 0 {
        return Err("unknown shares flags".into());
    }
    let n = r.read_varint().map_err(|e| e.to_string())?;
    if n > SHARES_PER_MESSAGE as u64 {
        return Err("too many share records".into());
    }
    let mut records = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let bytes: [u8; SHARE_RECORD_BYTES] =
            r.read_exact(SHARE_RECORD_BYTES).map_err(|e| e.to_string())?.try_into().unwrap();
        records.push(ShareRecord::from_bytes(&bytes).ok_or("reserved share record bytes")?);
        if flags & 1 != 0 {
            r.read_exact(32).map_err(|e| e.to_string())?;
        }
    }
    r.expect_done().map_err(|e| e.to_string())?;
    if records.windows(2).any(|w| w[0] >= w[1]) {
        return Err("share records are not strictly increasing".into());
    }
    Ok((parent, records))
}

/// One `shares` message for the relay path: at most `SHARES_PER_MESSAGE` records, sorted.
pub fn shares_frame(magic: [u8; 4], parent: &[u8; 32], records: &[ShareRecord]) -> Result<Vec<u8>, String> {
    let records = &records[..records.len().min(SHARES_PER_MESSAGE)];
    encode_message(magic, CMD_SHARES, &shares_payload(parent, records))
}

pub struct P2PHandle {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Drop for P2PHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Node {
    /// Starts the inbound listener. The returned handle stops the accept
    /// thread when dropped; peer threads end when their sockets close. A banned
    /// address is closed before any byte is read.
    pub fn start_p2p(&self, addr: SocketAddr) -> io::Result<P2PHandle> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let local = listener.local_addr()?;
        // A fresh full node has no cached update for the recovered tip.
        // Rebuild it off the listener thread so ledgers can check its child.
        if !self.is_ledger() {
            let (st, height) = {
                let inner = self.lock_inner();
                (inner.state.tip_state(), inner.state.height())
            };
            if height > 0
                && !st.next_pending
                && !Arc::ptr_eq(&st.stepped, &st.model)
                && self.deltas.lock().expect("delta lock").manifest(&st.next_root, 0).is_none()
            {
                let source = self.clone();
                crate::mem::on_worker("publish", Box::new(move || source.publish_update(&st, height)));
            }
        }
        self.book.set_listen(local);
        let node = self.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let join = thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, peer)) => {
                        if node.is_banned(peer.ip()) || !node.peers.is_active() {
                            continue;
                        }
                        let _ = stream.set_nonblocking(false);
                        let n = node.clone();
                        thread::spawn(move || serve_peer(n, stream, true, false, false, peer));
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(50));
                    }
                    // A transient error (too many open files, a reset connection) must not stop the listener.
                    Err(_) => thread::sleep(Duration::from_millis(200)),
                }
            }
        });
        Ok(P2PHandle { addr: local, stop, join: Some(join) })
    }

    /// Connects to one peer synchronously (the socket is opened here) and
    /// hands it to a peer thread. Returns an error when the connection fails
    /// or the peer is banned.
    pub fn connect_peer(&self, addr: SocketAddr) -> io::Result<()> {
        self.dial(addr, false, false)
    }

    /// As `connect_peer`, for a block-only session (`SERVICE_BLOCK_ONLY`): blocks only, no transactions, shares or
    /// addresses. Such peers are hard to see from outside and keep the node on the real chain if its other peers lie.
    pub fn connect_block_only(&self, addr: SocketAddr) -> io::Result<()> {
        self.dial(addr, false, true)
    }

    /// Dials an address for a handshake only: the session ends after `verack`, which marks the address good
    /// in the address book.
    pub fn probe_peer(&self, addr: SocketAddr) -> io::Result<()> {
        self.dial(addr, true, false)
    }

    fn dial(&self, addr: SocketAddr, probe: bool, block_only: bool) -> io::Result<()> {
        if self.is_banned(addr.ip()) {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "the peer is banned"));
        }
        if !self.peers.is_active() {
            return Err(io::Error::new(io::ErrorKind::NotConnected, "network activity is off (setnetworkactive)"));
        }
        let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
        let node = self.clone();
        thread::spawn(move || serve_peer(node, stream, false, probe, block_only, addr));
        Ok(())
    }
}

/// Sends `getblocks` with the locator of the best chain.
/// `headers` payload read back: at most `MAX_HEADERS` (2,000, as Bitcoin's `headers`).
fn parse_headers(payload: &[u8]) -> Result<Vec<Header>, String> {
    let mut r = Reader::new(payload);
    let n = r.read_varint().map_err(|e| e.to_string())?;
    if n > MAX_HEADERS as u64 {
        return Err("too many headers".into());
    }
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let raw: [u8; nb_block::HEADER_SIZE] =
            r.read_exact(nb_block::HEADER_SIZE).map_err(|e| e.to_string())?.try_into().unwrap();
        out.push(Header::decode(&raw).ok_or("a header that does not decode")?);
    }
    r.expect_done().map_err(|e| e.to_string())?;
    Ok(out)
}

/// The `headers` frame announcing `headers` (BIP 130's `sendheaders` announcement: the receiver learns the height).
pub(crate) fn headers_frame(magic: [u8; 4], headers: &[Header]) -> Result<Vec<u8>, String> {
    encode_message(magic, CMD_HEADERS, &headers_payload(headers))
}

/// Headers in one `headers` message, at most (Bitcoin's `MAX_HEADERS_RESULTS`).
const MAX_HEADERS: usize = 2000;
/// A session asks a peer for headers at most this often (headers-first height discovery).
const GETHEADERS_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

fn send_getheaders(node: &Node, writer: &Arc<Outbox>) {
    let magic = node.network().magic;
    if let Ok(frame) = encode_message(magic, CMD_GETHEADERS, &locator_payload(&node.locator())) {
        let _ = write_all(writer, &frame);
    }
}

fn send_getblocks(node: &Node, writer: &Arc<Outbox>) {
    let magic = node.network().magic;
    if let Ok(frame) = encode_message(magic, CMD_GETBLOCKS, &locator_payload(&node.locator())) {
        let _ = write_all(writer, &frame);
    }
}

fn is_read_timeout(kind: io::ErrorKind) -> bool {
    matches!(kind, io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
}

// An idle read is a keepalive opportunity only after the handshake. During
// negotiation the same socket timeout means the handshake ran out of time.
fn session_read(result: io::Result<Option<Message>>, established: bool) -> Result<Option<Message>, &'static str> {
    match result {
        Ok(Some(message)) => Ok(Some(message)),
        Ok(None) => Err("peer closed connection"),
        Err(e) if is_read_timeout(e.kind()) => {
            if established {
                Ok(None)
            } else {
                Err("timeout")
            }
        }
        Err(e) if e.kind() == io::ErrorKind::ConnectionReset => Err("connection reset"),
        Err(e) if e.kind() == io::ErrorKind::InvalidData => Err("invalid or incomplete message"),
        Err(_) => Err("read failed"),
    }
}

fn serve_peer(node: Node, mut stream: TcpStream, inbound: bool, probe: bool, block_only: bool, peer_addr: SocketAddr) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT));
    let Ok(writer) = stream.try_clone().and_then(|s| Outbox::start(s, WRITE_TIMEOUT)) else {
        return;
    };
    // Ends the writer on every way out of this function, so its thread and its socket never outlive the session.
    let _ending = Ending(writer.clone());
    let Some(peer_id) = node.peers.add(peer_addr, inbound, writer.clone()) else {
        return;
    };
    // Frees the peer slot on every way out, a panic included, so a session can never keep its slot for good.
    let _slot = Slot(node.peers.clone(), peer_id);
    let opened = Instant::now();
    let magic = node.network().magic;
    let version = VersionMsg {
        protocol: node.network().protocol_version,
        height: node.height(),
        nonce: node.nonce(),
        genesis: node.chain_id(),
        port: node.book.advertised_port(),
        services: (if node.is_ledger() { 0 } else { SERVICE_FULL }) | (if block_only { SERVICE_BLOCK_ONLY } else { 0 }),
        user_agent: node.network().user_agent.to_string(),
    };
    // Block-only when this node opened the session so, or the peer asks for it in its `version`.
    let mut block_only = block_only;
    if block_only {
        node.peers.update(peer_id, |info| info.block_only = true);
    }
    if let Ok(frame) = encode_message(magic, CMD_VERSION, &version.encode())
        && write_all(&writer, &frame).is_err()
    {
        node.peers.remove(peer_id);
        return;
    }
    // `batch_last` is the id of the last block requested in the current
    // `getdata`; its arrival triggers the next `getblocks`.
    let mut handshake_done = false;
    // Pieces served on this session of the sync point asked for last: the limit is per sync point, so a ledger node
    // that needs a newer one later is served again (a test run cut both ledger nodes off for good).
    let mut snap_served = (0usize, [0u8; 36]);
    let mut batch_last: Option<[u8; 32]> = None;
    // The peer's headers as this session has linked them (Bitcoin's best known block of a peer): the last header's id
    // and height, so the next `headers` batch continues it; and when headers were last asked for.
    let mut header_tip: Option<([u8; 32], u32)> = None;
    let mut asked_headers: Option<Instant> = None;
    let mut their_version: Option<VersionMsg> = None;
    let mut offered = false;
    // `PEER_ATTEMPT_BUDGET` per 600 s window (the node rules), not per second.
    let mut budget = TokenBucket::per_window(node.peer_budget(), crate::budget::BUDGET_WINDOW, Instant::now());
    // True from a keep-alive ping until the next message of any kind.
    let mut ping_unanswered = false;
    // `addr` is read once, after this node asked; `getaddr` is answered once.
    let (mut addr_asked, mut addr_given) = (false, false);
    let mut wbind_budget = crate::evidence::WbindBudget::default();
    // A ledger node checks blocks on a worker: the check fetches bound-sum chunks and coded updates from the peers,
    // this one included, whose replies this thread must keep reading meanwhile.
    let ledger_blocks = node.is_ledger().then(|| ledger_block_worker(node.clone(), writer.clone(), peer_id, peer_addr));
    // A full node checks blocks and share records on a worker per session, for the same reason.
    let checks = (!node.is_ledger()).then(|| check_worker(node.clone(), writer.clone(), peer_id, peer_addr, inbound));
    // And evidence on one worker per session with a bounded queue (its check may fetch chunks through this session).
    let ledger_evidence =
        node.is_ledger().then(|| ledger_evidence_worker(node.clone(), writer.clone(), peer_id, peer_addr));
    let report = |received_version: bool, reason: &str| {
        if !inbound && !probe {
            let stage = if received_version { "verack" } else { "version" };
            eprintln!("nb-node: outbound peer {peer_id} handshake failed waiting for {stage} ({reason})");
        }
    };
    'session: loop {
        if !handshake_done && opened.elapsed() > HANDSHAKE_TIMEOUT {
            report(their_version.is_some(), "timeout");
            break;
        }
        let read = read_message(&mut stream, magic);
        if !ping_unanswered && matches!(&read, Err(e) if is_read_timeout(e.kind())) {
            node.fraud_tick();
        }
        let message = match session_read(read, handshake_done) {
            Ok(Some(m)) => {
                ping_unanswered = false;
                m
            }
            // Idle for 60 s: keep-alive ping; idle for 60 s more: disconnect.
            Ok(None) => {
                if ping_unanswered {
                    break;
                }
                ping_unanswered = true;
                if let Ok(frame) = encode_message(magic, CMD_PING, &0u64.to_le_bytes()) {
                    let _ = write_all(&writer, &frame);
                }
                continue;
            }
            Err(reason) => {
                if !handshake_done {
                    report(their_version.is_some(), reason);
                }
                break;
            }
        };
        match message.command.as_str() {
            CMD_VERSION => {
                let Ok(v) = VersionMsg::decode(&message.payload) else {
                    if !handshake_done {
                        report(false, "invalid version message");
                    }
                    break;
                };
                let mismatch = if v.genesis != node.chain_id() {
                    Some("chain mismatch")
                } else if v.protocol != node.network().protocol_version {
                    Some("protocol mismatch")
                } else if v.nonce == node.nonce() {
                    Some("self-connection")
                } else {
                    None
                };
                if let Some(reason) = mismatch {
                    if !handshake_done {
                        report(false, reason);
                    }
                    break;
                }
                if inbound && v.port != 0 {
                    node.book.learn(&[SocketAddr::new(peer_addr.ip(), v.port)]);
                }
                block_only |= v.services & SERVICE_BLOCK_ONLY != 0;
                their_version = Some(v.clone());
                node.peers.update(peer_id, |info| {
                    info.block_only = block_only;
                    info.version = v.protocol;
                    info.height = v.height;
                    info.nonce = v.nonce;
                    info.user_agent = v.user_agent.clone();
                    info.full = v.services & SERVICE_FULL != 0;
                });
                if let Ok(frame) = encode_message(magic, CMD_VERACK, &[]) {
                    let _ = write_all(&writer, &frame);
                }
            }
            CMD_VERACK => {
                handshake_done = true;
                let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
                node.peers.update(peer_id, |info| info.handshake = true);
                if !inbound {
                    node.book.mark_good(peer_addr);
                    if probe {
                        break;
                    }
                    // A block-only session exchanges no addresses (it reveals nothing of the node's other peers).
                    if !block_only && let Ok(frame) = encode_message(magic, CMD_GETADDR, &[]) {
                        addr_asked = write_all(&writer, &frame).is_ok();
                    }
                }
                send_getblocks(&node, &writer);
                // A ledger node far behind joins through a sync point (crate::sync).
                let full_peer = their_version.as_ref().is_some_and(|v| v.services & SERVICE_FULL != 0);
                if full_peer
                    && let Some(f) = node.sync_request(peer_id, their_version.as_ref().map_or(0, |v| v.height), false)
                {
                    let _ = write_all(&writer, &f);
                }
            }
            CMD_PING => {
                if message.payload.len() == 8
                    && let Ok(frame) = encode_message(magic, CMD_PONG, &message.payload)
                {
                    let _ = write_all(&writer, &frame);
                }
            }
            CMD_PONG => {}
            // Before `verack`, only version, verack, ping and pong are processed.
            _ if !handshake_done => {}
            CMD_HEADERS => {
                // The peer's height from its headers (an announcement of a new block, or an answer to `getheaders`):
                // the first header links to a block this node knows, or continues the last batch; consecutive headers
                // count up from there. A header that links to nothing known means this node is behind: it asks for
                // headers from its locator (at most every `GETHEADERS_EVERY`), whose answer links. As Bitcoin tracks a
                // peer's best known block; unlike Bitcoin the headers' work is not checked here (NeuralHash is not
                // cheap), so the height is a claim that can only bring forward a sync-point request (which needs
                // agreeing sources), never get a block accepted.
                let Ok(headers) = parse_headers(&message.payload) else { continue };
                if let Some(first) = headers.first() {
                    let base = node
                        .block_height(&first.parent)
                        .or_else(|| header_tip.filter(|(id, _)| *id == first.parent).map(|(_, h)| h));
                    match base {
                        Some(h0) => {
                            let top = h0 + headers.len() as u32;
                            let last = headers.last().expect("non-empty").id();
                            header_tip = Some((last, top));
                            node.peers.update(peer_id, |info| info.height = info.height.max(top));
                            // A full batch: there is more; continue from its last header.
                            if headers.len() == MAX_HEADERS
                                && let Ok(frame) = encode_message(magic, CMD_GETHEADERS, &locator_payload(&[last]))
                            {
                                let _ = write_all(&writer, &frame);
                            }
                        }
                        None if asked_headers.is_none_or(|t| t.elapsed() >= GETHEADERS_EVERY) => {
                            asked_headers = Some(Instant::now());
                            send_getheaders(&node, &writer);
                        }
                        None => {}
                    }
                }
            }
            CMD_GETHEADERS => {
                let Ok(locator) = parse_locator(&message.payload) else { break };
                let headers = node.headers_after(&locator, 2000);
                if let Ok(frame) = encode_message(magic, CMD_HEADERS, &headers_payload(&headers)) {
                    let _ = write_all(&writer, &frame);
                }
            }
            CMD_GETBLOCKS => {
                let Ok(locator) = parse_locator(&message.payload) else { break };
                // A ledger peer gets only blocks this node checked itself (a syncing ledger node holds unchecked ones;
                // that peer would only receive orphans) and syncs from full nodes. A full node checks every block it
                // receives, so it gets them all: refused them, a full node behind a ledger's sync point had no source
                // when no other full node was online.
                let mut ids = node.block_ids_after(&locator, 500);
                let full_peer = their_version.as_ref().is_some_and(|v| v.services & SERVICE_FULL != 0);
                if !full_peer && ids.first().is_some_and(|id| !node.may_serve_block(id)) {
                    ids.clear();
                }
                let entries: Vec<(u8, [u8; 32])> = ids.iter().map(|id| (InvKind::Block as u8, *id)).collect();
                if let Ok(frame) = encode_message(magic, CMD_INV, &inv_payload(&entries)) {
                    let _ = write_all(&writer, &frame);
                }
                // The first locator ID is the peer's tip. Only offer to a handshaken
                // full peer on exactly this chain. Never send in response to a probe.
                if !offered
                    && handshake_done
                    && !probe
                    && full_peer
                    && !block_only
                    && !node.is_ledger()
                    && node.verify_pow
                    && std::env::var("NB_SHARE_BACKFILL").as_deref() == Ok("1")
                    && let Some(tip) = locator.first()
                    && *tip == node.tip_id()
                {
                    offered = true;
                    node.offer_current_shares(*tip, &writer);
                }
            }
            CMD_INV => {
                let Ok(entries) = parse_inv(&message.payload) else { break };
                // At most 500 entries are requested, of which at most
                // `GETDATA_BLOCKS` blocks.
                let mut wanted = Vec::new();
                let mut blocks_wanted = 0;
                for (kind, id) in entries {
                    if wanted.len() >= 500 {
                        break;
                    }
                    if kind == InvKind::Block as u8 {
                        if blocks_wanted < GETDATA_BLOCKS && !node.has_block(&id) {
                            wanted.push((kind, id));
                            blocks_wanted += 1;
                            batch_last = Some(id);
                        }
                    } else if !node.has_tx(&id) {
                        wanted.push((kind, id));
                    }
                }
                if !wanted.is_empty()
                    && let Ok(frame) = encode_message(magic, CMD_GETDATA, &inv_payload(&wanted))
                {
                    let _ = write_all(&writer, &frame);
                }
            }
            CMD_GETDATA => {
                let Ok(entries) = parse_inv(&message.payload) else { break };
                let mut missing = Vec::new();
                for (kind, id) in entries {
                    if kind == InvKind::Block as u8 {
                        // A block this node will not or cannot send is answered with `notfound`, so the asker never
                        // waits for it.
                        let full_peer = their_version.as_ref().is_some_and(|v| v.services & SERVICE_FULL != 0);
                        let frame = node
                            .block(&id)
                            .filter(|_| full_peer || node.may_serve_block(&id))
                            .and_then(|b| encode_message(magic, CMD_BLOCK, &b.encode()).ok());
                        match frame {
                            Some(frame) => {
                                let _ = write_all(&writer, &frame);
                            }
                            None => missing.push((kind, id)),
                        }
                    } else if let Some(tx) = node.mempool_tx(&id) {
                        if let Ok(frame) = encode_message(magic, CMD_TX, &tx.encode()) {
                            let _ = write_all(&writer, &frame);
                        }
                    } else {
                        missing.push((kind, id));
                    }
                }
                if !missing.is_empty()
                    && let Ok(frame) = encode_message(magic, CMD_NOTFOUND, &inv_payload(&missing))
                {
                    let _ = write_all(&writer, &frame);
                }
            }
            CMD_BLOCK => {
                let Ok(block) = Block::decode(&message.payload) else { break };
                // `solicited`: the block is the last one of the requested batch.
                let solicited = batch_last == Some(block.id());
                if solicited {
                    batch_last = None;
                }
                if let Some(tx) = &ledger_blocks {
                    // The height the block claims is noted before the queue: a full queue drops the block, and the
                    // newest announced blocks were the ones dropped while old ones were checked, so the peer's height
                    // stayed stale and "far behind" never fired (a test run: a ledger node 59 blocks behind
                    // kept checking one block at a time). Unchecked, it can only bring forward a sync-point request.
                    if let Some(h) = claimed_height(&block) {
                        node.peers.update(peer_id, |info| info.height = info.height.max(h));
                    }
                    // A full queue drops the block (memory stays bounded); it is asked for again from the locator.
                    match tx.try_send((block, solicited)) {
                        Ok(()) | Err(std::sync::mpsc::TrySendError::Full(_)) => {}
                        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => break 'session,
                    }
                    continue;
                }
                // A full node checks the block on this session's worker: the check can take long (a replay on the
                // CPU took up to an hour on the testnet without a GPU), and this thread keeps reading meanwhile, so
                // sync-point pieces, headers and pings are still answered (the testnet ledger got none all night).
                // (The peer's height is raised once the block connects, never from an unchecked claim: it feeds the
                // peers-ahead hold.)
                let full_peer = their_version.as_ref().is_some_and(|v| v.services & SERVICE_FULL != 0);
                if let Some(tx) = &checks {
                    // A full queue drops the block (memory stays bounded); it is asked for again from the locator.
                    let job = Check::Block { block, solicited, in_batch: batch_last.is_some(), full_peer };
                    match tx.try_send(job) {
                        Ok(()) | Err(std::sync::mpsc::TrySendError::Full(_)) => {}
                        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => break 'session,
                    }
                }
            }
            CMD_TX => {
                let Ok(tx) = Transaction::decode(&message.payload) else { break };
                let _ = node.accept_tx(tx);
            }
            CMD_SHARES => {
                let Ok((parent, records)) = parse_shares(&message.payload) else { break };
                // Keep the reader nonblocking. A full queue can lose a one-time relay.
                if let Some(tx) = &checks {
                    let count = records.len() as u64;
                    match tx.try_send(Check::Shares { parent, records }) {
                        Ok(()) => {}
                        Err(std::sync::mpsc::TrySendError::Full(_)) => {
                            node.replay.lock().expect("replay lock").stats.queue_drops += count;
                        }
                        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => break 'session,
                    }
                } else if let Err(NodeError::BadProof(_)) =
                    node.accept_peer_shares(parent, &records, Some(&mut budget), Some(peer_id))
                {
                    // A record with a ticket above the share target is as bad as a block with an invalid share.
                    node.bans.ban(peer_addr.ip());
                    break 'session;
                }
            }
            crate::evidence::CMD_INVALID => {
                let Some(ev) = crate::evidence::Evidence::decode(&message.payload) else { break };
                if let crate::evidence::Evidence::Fraud { block } = ev
                    && let Some(f) = node.fraud_begin(block, peer_id)
                {
                    let _ = write_all(&writer, &f);
                }
                if let Some(tx) = &ledger_evidence {
                    // The check may fetch chunks through this very session: it runs on the session's evidence
                    // worker. A full queue drops the message (every peer that holds the evidence announces it).
                    let _ = tx.try_send(ev);
                } else if !node.handle_evidence(ev, Some(peer_id)) {
                    node.bans.ban(peer_addr.ip());
                    break 'session;
                }
            }
            crate::evidence::CMD_GETWBIND => {
                let count = message.payload.get(32..34).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]) as u32);
                if !wbind_budget.take(count) {
                    continue;
                }
                let Some(reply) = node.serve_wbind(&message.payload) else { break };
                if let Ok(frame) = encode_message(magic, crate::evidence::CMD_WBIND, &reply) {
                    let _ = write_all(&writer, &frame);
                }
            }
            crate::evidence::CMD_WBIND => {
                // A payload too short to decode closes the session (the node rules); a proof that fails bans.
                if message.payload.len() < 38 {
                    break;
                }
                if !node.take_wbind(&message.payload) {
                    node.bans.ban(peer_addr.ip());
                    break 'session;
                }
            }
            crate::fraud::CMD_GETFRAUD => {
                if let Some(f) = node.serve_getfraud(&message.payload) {
                    let _ = write_all(&writer, &f);
                }
            }
            crate::fraud::CMD_FRAUD => match node.take_fraud(&message.payload, peer_id) {
                crate::fraud::Step::More(frames) => {
                    for f in frames {
                        let _ = write_all(&writer, &f);
                    }
                }
                crate::fraud::Step::Done(id, crate::evidence::Verdict::Holds) => node.reject_block(id),
                crate::fraud::Step::Done(_, crate::evidence::Verdict::False) => {
                    node.bans.ban(peer_addr.ip());
                    break 'session;
                }
                _ => {}
            },
            crate::sync::CMD_GETWSNAP => {
                if let Some(f) = node.serve_getwsnap() {
                    let _ = write_all(&writer, &f);
                }
            }
            crate::sync::CMD_WSNAPINFO => {
                if !node.take_wsnapinfo(&message.payload, peer_id) {
                    break;
                }
                if let Some((from, frames)) = node.sync_piece_requests()
                    && from == peer_id
                {
                    for f in frames {
                        let _ = write_all(&writer, &f);
                    }
                }
            }
            crate::sync::CMD_GETWSNAPPC => {
                if let Some(key) = message.payload.get(..36)
                    && key != snap_served.1
                {
                    snap_served = (0, key.try_into().expect("36 bytes"));
                }
                snap_served.0 += 1;
                let limit = crate::sync::SERVE_LIMIT.max(2 * node.offered_pieces(&snap_served.1));
                if snap_served.0 > limit {
                    if snap_served.0 == limit + 1 {
                        crate::sync::trace(&format!("session {peer_id}: piece limit reached for this sync point"));
                    }
                    continue; // per-sync-point serving limit
                }
                if let Some(f) = node.serve_getwsnappc(&message.payload) {
                    let _ = write_all(&writer, &f);
                }
            }
            crate::sync::CMD_WSNAPPC => match node.take_wsnappc(&message.payload) {
                Ok(true) => send_getblocks(&node, &writer),
                Ok(false) => {
                    if let Some((from, frames)) = node.sync_piece_requests()
                        && from == peer_id
                    {
                        for f in frames {
                            let _ = write_all(&writer, &f);
                        }
                    }
                }
                Err(_) => {
                    node.bans.ban(peer_addr.ip());
                    break 'session;
                }
            },
            crate::ledger::CMD_WDINV => {
                let Some(frames) = node.take_wdinv(&message.payload, peer_id) else { break };
                for f in frames {
                    let _ = write_all(&writer, &f);
                }
            }
            crate::ledger::CMD_GETWDELTA => {
                if let Some(f) = node.serve_getwdelta(&message.payload) {
                    let _ = write_all(&writer, &f);
                }
            }
            crate::ledger::CMD_WDELTA => {
                // As for `wbind`: undecodable closes the session, a piece that does not match its hash bans.
                if message.payload.len() < 35 {
                    break;
                }
                if !node.take_wdelta(&message.payload, peer_id) {
                    node.bans.ban(peer_addr.ip());
                    break 'session;
                }
            }
            CMD_GETADDR if !addr_given && !block_only => {
                addr_given = true;
                if let Ok(frame) = encode_message(magic, CMD_ADDR, &encode_addr(&node.book.sample(peer_addr.ip()))) {
                    let _ = write_all(&writer, &frame);
                }
            }
            CMD_ADDR if addr_asked => {
                addr_asked = false;
                let Ok(addrs) = parse_addr(&message.payload) else { break };
                node.book.learn(&addrs);
            }
            CMD_NOTFOUND => {
                let _ = parse_inv(&message.payload);
                // The batch will not complete; stop waiting for its last block.
                batch_last = None;
            }
            _ => {}
        }
        if let Some(v) = &their_version
            && handshake_done
        {
            node.peers.update(peer_id, |info| info.height = info.height.max(v.height));
        }
    }
    node.peers.remove(peer_id);
}

/// Blocks and share-record messages a full node's session keeps waiting for its check worker; more are dropped.
const CHECK_QUEUE: usize = 64;

/// A full node's check of what one session received, on the session's worker.
enum Check {
    /// `in_batch`: the session was in the middle of a requested batch when it arrived.
    Block {
        block: Block,
        solicited: bool,
        in_batch: bool,
        full_peer: bool,
    },
    Shares {
        parent: [u8; 32],
        records: Vec<ShareRecord>,
    },
}

// Optional policy for one operator-controlled loopback relay. A peer's advertised
// height alone never selects the extra budget. Invalid or absent settings opt out.
fn catchup_rate(inbound: bool, peer: SocketAddr, relay: &str, rate: &str) -> Option<std::num::NonZeroU32> {
    if inbound || !peer.ip().is_loopback() || relay.parse::<SocketAddr>().ok()? != peer {
        return None;
    }
    rate.parse().ok()
}

fn historical_extension(parent_is_tip: bool, remote: u32, local: u32) -> bool {
    parent_is_tip && remote.saturating_sub(local) > 5
}

#[test]
fn catchup_scope() {
    let relay = "127.0.0.1:12345";
    let addr = relay.parse().unwrap();
    assert_eq!(catchup_rate(false, addr, relay, "50").unwrap().get(), 50);
    assert!(catchup_rate(true, addr, relay, "50").is_none());
    assert!(catchup_rate(false, addr, "", "50").is_none());
    assert!(catchup_rate(false, addr, relay, "0").is_none());
    assert!(catchup_rate(false, addr, relay, "").is_none());
    assert!(catchup_rate(false, addr, "127.0.0.1:12346", "50").is_none());
    let public = "192.0.2.1:12345";
    assert!(catchup_rate(false, public.parse().unwrap(), public, "50").is_none());
    assert!(historical_extension(true, 16, 10));
    assert!(!historical_extension(true, 15, 10));
    assert!(!historical_extension(true, 1, 10));
    assert!(!historical_extension(false, 16, 10));
}

/// A full node's block and share checks for one session, in arrival order on one thread, under the session's budget
/// (`PEER_ATTEMPT_BUDGET` per window): the outcome is handled as it was on the session thread (relay, ban, `getblocks`
/// after a batch or an orphan). A ban ends the session through its writer.
fn check_worker(
    node: Node,
    writer: Arc<Outbox>,
    peer_id: u64,
    peer_addr: SocketAddr,
    inbound: bool,
) -> std::sync::mpsc::SyncSender<Check> {
    let (tx, rx) = std::sync::mpsc::sync_channel::<Check>(CHECK_QUEUE);
    thread::spawn(move || {
        let mut history = catchup_rate(
            inbound,
            peer_addr,
            &std::env::var("NB_CATCHUP_RELAY").unwrap_or_default(),
            &std::env::var("NB_CATCHUP_ATTEMPTS_PER_SEC").unwrap_or_default(),
        )
        .map(|rate| TokenBucket::new(rate, Instant::now()));
        let mut budget = TokenBucket::per_window(node.peer_budget(), crate::budget::BUDGET_WINDOW, Instant::now());
        // The tip of this node when it last answered a block without a known parent.
        let mut orphan_tip: Option<[u8; 32]> = None;
        // `NB_CHECK_DELAY_MS`: a pause before each check, for tests and drills that need a check as slow as a replay
        // on the CPU (unset: none).
        let delay = std::env::var("NB_CHECK_DELAY_MS").ok().and_then(|v| v.parse::<u64>().ok());
        while let Ok(job) = rx.recv() {
            if let Some(ms) = delay {
                thread::sleep(std::time::Duration::from_millis(ms));
            }
            // The budget follows the model's shape (S6 to S24 at the stack event).
            budget.set_capacity(node.peer_budget());
            match job {
                Check::Block { block, solicited, in_batch, full_peer } => {
                    let mut ask_more = false;
                    let bucket = history
                        .as_mut()
                        .filter(|_| {
                            historical_extension(
                                block.header.parent == node.tip_id(),
                                node.peers.height_of(peer_id),
                                node.height(),
                            )
                        })
                        .unwrap_or(&mut budget);
                    match node.accept_block_from(block, Some(bucket)) {
                        Ok(BlockOutcome::Connected { .. }) | Ok(BlockOutcome::Reorged { .. }) => {
                            let height = node.height();
                            node.peers.update(peer_id, |info| info.height = info.height.max(height));
                            node.announce(InvKind::Block, &[node.tip_id()], Some(peer_id));
                            ask_more = solicited;
                        }
                        Ok(_) => ask_more = solicited,
                        // Invalid proof or share: ban the address of a full peer, which checks every block before it
                        // passes it on. A ledger peer cannot check attempts and passes on unchecked blocks below its
                        // sync point (to full nodes, which check them): the block is refused and the peer kept, a few
                        // times per hour (`BanList::strike`), then banned.
                        Err(NodeError::BadProof(_)) => {
                            if full_peer || node.bans.strike(peer_addr.ip()) {
                                node.bans.ban(peer_addr.ip());
                                writer.finish();
                                return;
                            }
                        }
                        // The parent is unknown: the peer has blocks this node lacks, whether it relayed this one or
                        // sent it unasked. Ask for them, once per tip of this node, and not in the middle of a
                        // requested batch.
                        Err(NodeError::Orphan) => {
                            let tip = node.tip_id();
                            if !in_batch && orphan_tip != Some(tip) {
                                orphan_tip = Some(tip);
                                ask_more = true;
                            }
                        }
                        Err(_) => {}
                    }
                    if ask_more {
                        send_getblocks(&node, &writer);
                    }
                }
                Check::Shares { parent, records } => {
                    // Another connection may be checking this exact parent. Never
                    // wait on unknown parents, or on the socket reader.
                    let awaiting = node.lock_inner().state.share_round(&parent).is_none();
                    if awaiting {
                        node.verifying.wait_parent(&parent, Duration::from_secs(5));
                        if node.lock_inner().state.share_round(&parent).is_none() {
                            node.replay.lock().expect("replay lock").stats.wrong_round += records.len() as u64;
                            continue;
                        }
                    }
                    let result = node.accept_peer_shares(parent, &records, Some(&mut budget), Some(peer_id));
                    if let Ok(n) = &result
                        && awaiting
                    {
                        node.replay.lock().expect("replay lock").stats.parent_recovered += *n as u64;
                    }
                    if let Err(NodeError::BadProof(_)) = result {
                        node.bans.ban(peer_addr.ip());
                        writer.finish();
                        return;
                    }
                }
            }
        }
    });
    tx
}

/// A ledger node's block checks for one session, in arrival order: the outcome is handled as on the session thread
/// (relay, ban, `getblocks` after a batch or an orphan).
fn ledger_block_worker(
    node: Node,
    writer: Arc<Outbox>,
    peer_id: u64,
    peer_addr: SocketAddr,
) -> std::sync::mpsc::SyncSender<(Block, bool)> {
    // As Bitcoin Core's block download: a block that cannot be checked yet (its coded update or bound-sum chunks are
    // not in) is kept and tried again, not dropped, and a stale tip (no progress for `STALE` while blocks keep coming,
    // or an orphan) asks the peer again from the locator, so one missed announcement or late update never stalls the
    // node for good.
    const TICK: std::time::Duration = std::time::Duration::from_secs(10);
    const STALE: std::time::Duration = std::time::Duration::from_secs(30);
    const GAP_WINDOW: std::time::Duration = std::time::Duration::from_secs(60);
    let (tx, rx) = std::sync::mpsc::sync_channel::<(Block, bool)>(LEDGER_QUEUE);
    thread::spawn(move || {
        let mut orphan_tip: Option<[u8; 32]> = None;
        let mut waiting: Option<Block> = None;
        let mut progress = std::time::Instant::now();
        let mut behind = false;
        // Since when the next block could not be checked for want of data (its checks were Unavailable): the node is
        // stuck once this lasts `STALE`, the only case besides a new node in which it takes a sync point.
        let mut unavailable_since: Option<std::time::Instant> = None;
        // The gap to the peer's height and when it was measured, for "far behind and not catching up".
        let mut gap_seen: Option<(std::time::Instant, u32)> = None;
        // The tick runs every `TICK` whether or not blocks keep coming: run only after `TICK` without a
        // message, it would leave a node behind its peers, flooded with newer blocks it cannot connect yet, retrying
        // its waiting block and checking for being stuck only when the flood pauses.
        // Bitcoin Core's stall detection is a timer on progress in the same way.
        let mut last_tick = std::time::Instant::now();
        // `NB_CHECK_DELAY_MS`: a pause before each received block's check, as on the full node's worker (tests and
        // drills; unset: none), while no sync point is pending.
        let delay = std::env::var("NB_CHECK_DELAY_MS").ok().and_then(|v| v.parse::<u64>().ok());
        loop {
            // `retried`: a kept block tried again at a tick (it arrives unsolicited, but its successors are still to come).
            let got = match TICK.checked_sub(last_tick.elapsed()) {
                Some(left) if !left.is_zero() => rx.recv_timeout(left),
                _ => Err(std::sync::mpsc::RecvTimeoutError::Timeout),
            };
            let (block, solicited, retried) = match got {
                Ok((b, s)) => {
                    // (Not below a pending sync point: those blocks are connected without their checks.)
                    if let Some(ms) = delay.filter(|_| node.sync_height().is_none()) {
                        thread::sleep(std::time::Duration::from_millis(ms));
                    }
                    (b, s, false)
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    last_tick = std::time::Instant::now();
                    sync_pieces(&node, &writer, peer_id);
                    node.fraud_tick();
                    // Far behind a full peer (more blocks than full nodes keep the data to check: the bound sums of the
                    // newest `MAX_REORG + 2` blocks, the coded updates of recent tips) and not catching up: join through
                    // a sync point instead of checking old blocks one by one (test runs: a ledger node
                    // checking about one block per 40 s on a busy CPU fell further behind the easy start's 25-30 s
                    // blocks, though it never stopped). The gap is measured over `GAP_WINDOW`: a node more than
                    // `MAX_REORG` behind whose gap did not shrink in that time asks; a peer's claimed height alone, or a
                    // node that is catching up, never does.
                    let gap = node.peers.height_of(peer_id).saturating_sub(node.height());
                    let mut far_behind = false;
                    if gap > nb_chain::params::MAX_REORG {
                        match gap_seen {
                            Some((t, g)) if t.elapsed() >= GAP_WINDOW => {
                                far_behind = gap >= g;
                                gap_seen = Some((std::time::Instant::now(), gap));
                            }
                            Some(_) => {}
                            None => gap_seen = Some((std::time::Instant::now(), gap)),
                        }
                    } else {
                        gap_seen = None;
                    }
                    // An assumed tip with no sync point pending: the weights of the tip were never installed (a sync
                    // point dropped for want of pieces, then no new block came), so the model is an old one. Ask
                    // again; nothing else would on a quiet chain (testnet: a ledger node stayed assumed at 853 with
                    // the model of 826 after its sync point was dropped, through restarts, until a block came).
                    let assumed_idle = node.tip_state().assumed && node.sync_height().is_none();
                    // And while a sync point heard from one network group waits out `sync_lone_after_secs`.
                    let lone = node.sync_lone_waiting();
                    if far_behind || assumed_idle || lone || unavailable_since.is_some_and(|t| t.elapsed() >= STALE) {
                        // Stuck (old blocks whose chunks or updates no peer holds): join through a sync point.
                        if node.peers.is_full(peer_id)
                            && let Some(f) = node.sync_request(peer_id, 0, true)
                        {
                            let _ = write_all(&writer, &f);
                        }
                    }
                    match waiting.take() {
                        Some(b) => (b, false, true),
                        None => {
                            if behind && progress.elapsed() >= STALE {
                                progress = std::time::Instant::now();
                                send_getblocks(&node, &writer);
                            }
                            continue;
                        }
                    }
                }
            };
            let mut ask_more = false;
            let trace = std::env::var_os("NB_TRACE_LEDGER").is_some();
            let id = block.id();
            // The height this block claims (its coinbase starts with LE64(height)): what the peer has, so that
            // "far behind" is seen. Unchecked, but it can only bring forward a sync-point request, never a block.
            if let Some(h) = claimed_height(&block) {
                node.peers.update(peer_id, |info| info.height = info.height.max(h));
            }
            let kept = block.clone();
            if trace {
                eprintln!(
                    "ledger trace: block {:02x}{:02x}.. received (solicited {solicited}), checking",
                    id[0], id[1]
                );
            }
            let outcome = node.accept_block_from(block, None);
            if trace {
                eprintln!(
                    "ledger trace: block {:02x}{:02x}.. solicited {solicited} at height {}: {:?}",
                    id[0],
                    id[1],
                    node.height(),
                    outcome.as_ref().map(|_| ()).map_err(|e| e.to_string())
                );
            }
            match outcome {
                Ok(BlockOutcome::Connected { .. }) | Ok(BlockOutcome::Reorged { .. }) => {
                    let height = node.height();
                    node.peers.update(peer_id, |info| info.height = info.height.max(height));
                    node.announce(InvKind::Block, &[node.tip_id()], Some(peer_id));
                    progress = std::time::Instant::now();
                    unavailable_since = None;
                    // Still behind the peer, or a retried block connected (its successors came as orphans and were
                    // not kept): ask for the next blocks now. Without this a node that caught up with a retried block
                    // waited for a new announcement, which never comes when the peer has stopped mining.
                    let peer_height = node.peers.height_of(peer_id);
                    behind = peer_height > height;
                    ask_more = solicited || retried || behind;
                }
                Ok(_) => ask_more = solicited,
                Err(NodeError::BadProof(_)) => {
                    node.bans.ban(peer_addr.ip());
                    writer.finish();
                    return;
                }
                Err(NodeError::Orphan) => {
                    behind = true;
                    let tip = node.tip_id();
                    if orphan_tip != Some(tip) {
                        orphan_tip = Some(tip);
                        ask_more = true;
                    }
                }
                // Not checked yet (an update or chunk could not be had): kept, tried again at the next tick.
                // Any other refusal (a header rule, a block shown invalid, a reorganisation that failed) is final for
                // this block: it is not kept for another try.
                Err(e) => {
                    let unchecked = matches!(&e, NodeError::Connect(why) | NodeError::Reorg(why)
                        if why.contains("not checked yet"));
                    if unchecked {
                        unavailable_since.get_or_insert_with(std::time::Instant::now);
                        waiting = Some(kept);
                    }
                    behind = true;
                    // A block that cannot be checked yet is tried again at the tick; asking for it again at once got
                    // the same block back at network speed (2.6 million tries in a test run while a sync point loaded).
                    ask_more = solicited && !unchecked;
                }
            }
            sync_pieces(&node, &writer, peer_id);
            if ask_more {
                send_getblocks(&node, &writer);
            }
        }
    });
    tx
}

/// The height a block claims: the first 8 bytes of its coinbase input's witness (`LE64(height)`, the consensus rules
/// §8.1). Not checked here; `None` when the block has no such prefix.
fn claimed_height(block: &Block) -> Option<u32> {
    let w = &block.txs.first()?.inputs.first()?.witness;
    let h = u64::from_le_bytes(w.get(..8)?.try_into().ok()?);
    Some(h.min(u32::MAX as u64) as u32)
}

/// Blocks a ledger node's session keeps waiting for its block worker; more are dropped and fetched again.
const LEDGER_QUEUE: usize = 64;
/// Evidence messages a ledger node's session keeps waiting for its evidence worker; more are dropped.
const EVIDENCE_QUEUE: usize = 64;

/// A ledger node's evidence checks for one session, in arrival order on one thread: a check that does not hold bans
/// the peer and ends the session.
fn ledger_evidence_worker(
    node: Node,
    writer: Arc<Outbox>,
    peer_id: u64,
    peer_addr: SocketAddr,
) -> std::sync::mpsc::SyncSender<crate::evidence::Evidence> {
    let (tx, rx) = std::sync::mpsc::sync_channel::<crate::evidence::Evidence>(EVIDENCE_QUEUE);
    thread::spawn(move || {
        while let Ok(ev) = rx.recv() {
            if !node.handle_evidence(ev, Some(peer_id)) {
                node.bans.ban(peer_addr.ip());
                writer.finish();
                return;
            }
        }
    });
    tx
}

/// At the sync point, asks this session (when it offered the sync point) for the next weights pieces.
fn sync_pieces(node: &Node, writer: &Arc<Outbox>, peer_id: u64) {
    if let Some((from, frames)) = node.sync_piece_requests()
        && from == peer_id
    {
        for f in frames {
            let _ = write_all(writer, &f);
        }
    }
}

/// The peer slot of a session, freed when the session ends however it ends.
struct Slot(Arc<PeerSet>, u64);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.remove(self.1);
    }
}

struct Ending(Arc<Outbox>);

impl Drop for Ending {
    fn drop(&mut self) {
        self.0.finish();
    }
}

#[cfg(test)]
mod tests;

impl Node {
    // One offer per session, at most eight per minute across the node. Use
    // ordinary shares so existing receivers keep their usual checks and budget.
    fn offer_current_shares(&self, tip: [u8; 32], writer: &Arc<Outbox>) {
        {
            let mut book = self.replay.lock().expect("replay lock");
            while book.fills.front().is_some_and(|t| t.elapsed() >= Duration::from_secs(60)) {
                book.fills.pop_front();
            }
            if book.fills.len() >= 8 {
                return;
            }
            book.fills.push_back(Instant::now());
        }
        let cap = (self.peer_budget().get() as usize / 4).min(1024);
        let params = &self.network.chain;
        for (parent, records) in self.held_rounds() {
            let (state, h) = {
                let inner = self.lock_inner();
                if inner.state.tip_id() != tip {
                    return;
                }
                let Some(pair) = inner.state.share_round(&parent) else { continue };
                pair
            };
            let mut send = Vec::new();
            let mut bits = BTreeMap::new();
            for r in records {
                if send.len() >= cap / 2 {
                    break;
                }
                if r.rflags != params.bind_flags(h) {
                    continue;
                }
                let Some(b) = *bits.entry(r.lane).or_insert_with(|| params.lane_bits(&state, r.lane as usize).ok())
                else {
                    continue;
                };
                let key = r.key(parent, b);
                let v = self.replay.lock().expect("replay lock").get(&parent, &key);
                if v.is_some_and(|v| v.valid && v.lane == r.lane && v.hmax.is_some()) {
                    send.push(r);
                }
            }
            drop(state);
            send.sort_unstable();
            send.dedup();
            for batch in send.chunks(64) {
                if self.tip_id() != tip {
                    return;
                }
                let Ok(frame) = shares_frame(self.network.magic, &parent, batch) else {
                    return;
                };
                if writer.relay(&frame.into()).is_err() {
                    return;
                }
                self.replay.lock().expect("replay lock").stats.backfill_queued += batch.len() as u64;
            }
        }
    }
}
