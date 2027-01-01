// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! JSON-RPC over HTTP POST on `std::net` and the
//! `nb-json` reader, one thread per connection, one request per connection.
//! Responses carry both `result` and `error` (the "1.0" shape); the `jsonrpc`
//! member of a request is ignored and batch requests are not supported.
//!
//! The methods are the read path of an explorer or wallet plus
//! `sendrawtransaction`, which is validated as a mempool transaction.
//! The server has no authentication: the caller
//! binds it to loopback. Hex strings are lower-case on output and either case
//! on input.

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use nb_chain::tx::Transaction;
use nb_json::Value;

use crate::node::Node;
use crate::rpc_chain;

/// Largest accepted request body and header block, in bytes. The body holds a block of the largest size as
/// hexadecimal text for `submitblock`, and the rest of the call.
const MAX_BODY: usize = 2 * nb_chain::block::MAX_BLOCK_BYTES + 64 * 1024;
const MAX_HEADER: usize = 64 * 1024;

pub struct RpcHandle {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Drop for RpcHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // The accept thread blocks in `accept`: one connection to the listener wakes it, and it then reads
        // the flag. When that connection cannot be made the thread is left to end with the process.
        let woken = TcpStream::connect_timeout(&wake_addr(self.addr), Duration::from_secs(2)).is_ok();
        if let Some(join) = self.join.take()
            && woken
        {
            let _ = join.join();
        }
    }
}

/// The address that reaches a listener bound to `addr` from this machine: the loopback address of its
/// family when it is bound to every interface.
fn wake_addr(addr: SocketAddr) -> SocketAddr {
    let ip = match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        ip => ip,
    };
    SocketAddr::new(ip, addr.port())
}

/// The user name of cookie authentication (as Bitcoin Core's): the client sends HTTP Basic `__cookie__:<secret>`.
pub const COOKIE_USER: &str = "__cookie__";

/// Writes a fresh cookie file (`__cookie__:<64 hex>`, owner-only on Unix) and returns its line. The secret comes from
/// the operating system's randomness (std's hash keys are seeded from it).
pub fn write_cookie(path: &std::path::Path) -> io::Result<String> {
    use std::hash::{BuildHasher, Hasher};
    let mut h = blake3::Hasher::new();
    for i in 0..4u64 {
        let mut s = std::collections::hash_map::RandomState::new().build_hasher();
        s.write_u64(i);
        h.update(&s.finish().to_le_bytes());
    }
    h.update(&std::process::id().to_le_bytes());
    h.update(&format!("{:?}", std::time::SystemTime::now()).into_bytes());
    let line = format!("{COOKIE_USER}:{}", hex(h.finalize().as_bytes()));
    let tmp = path.with_extension("tmp");
    {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        let _ = std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
        let mut f = opts.open(&tmp)?;
        f.write_all(line.as_bytes())?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(line)
}

/// Standard base64 (RFC 4648, with padding) of `data`: the HTTP Basic credentials.
pub fn base64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = ((c[0] as u32) << 16) | ((*c.get(1).unwrap_or(&0) as u32) << 8) | (*c.get(2).unwrap_or(&0) as u32);
        for k in 0..4 {
            if k <= c.len() {
                out.push(A[(n >> (18 - 6 * k)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// What a request must carry besides the JSON body.
#[derive(Clone, Debug, Default)]
struct Guard {
    /// `Authorization` header value a request must carry (`Basic <base64(cookie line)>`), when cookie authentication
    /// is on.
    auth: Option<String>,
    /// The listener's port: a `Host` header must name a loopback host (`127.0.0.1`, `localhost`, `[::1]`) with it.
    port: u16,
}

impl Node {
    /// Starts the RPC listener without authentication; the handle stops the accept thread when dropped.
    pub fn start_rpc(&self, addr: SocketAddr) -> io::Result<RpcHandle> {
        self.start_rpc_auth(addr, None)
    }

    /// Starts the RPC listener; with `cookie` (the line of [`write_cookie`]) every request must authenticate with it.
    /// Requests are refused (HTTP 403) when they carry an `Origin` header (a browser page), name a non-loopback
    /// `Host`, or do not declare `Content-Type: application/json` (a web page could otherwise reach the loopback
    /// listener).
    pub fn start_rpc_auth(&self, addr: SocketAddr, cookie: Option<&str>) -> io::Result<RpcHandle> {
        let listener = TcpListener::bind(addr)?;
        let local = listener.local_addr()?;
        let guard = Guard { auth: cookie.map(|c| format!("Basic {}", base64(c.as_bytes()))), port: local.port() };
        let node = self.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let join = thread::spawn(move || {
            // A blocking accept: a call is served as soon as it arrives.
            loop {
                let accepted = listener.accept();
                if stop2.load(Ordering::Relaxed) {
                    break;
                }
                match accepted {
                    Ok((stream, _)) => {
                        let node = node.clone();
                        let guard = guard.clone();
                        thread::spawn(move || {
                            let _ = handle_connection(stream, node, &guard);
                        });
                    }
                    // A connection that ended before it was accepted, or no descriptor left for it:
                    // the listener still works, so wait a little and accept again.
                    Err(_) => thread::sleep(Duration::from_millis(50)),
                }
            }
        });
        Ok(RpcHandle { addr: local, stop, join: Some(join) })
    }
}

/// Serves one request. A malformed HTTP request is dropped without an answer;
/// a JSON-RPC error is an HTTP 200 with an `error` member. The 10 s timeouts bound a stalled client.
fn handle_connection(mut stream: TcpStream, node: Node, guard: &Guard) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let (request_line, headers, body) = match read_request(&mut stream) {
        Ok(v) => v,
        Err(_) => return Ok(()),
    };
    if !request_line.starts_with("POST ") {
        let response = "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        stream.write_all(response.as_bytes())?;
        return Ok(());
    }
    if let Some(status) = refused(&headers, guard) {
        let response = format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        stream.write_all(response.as_bytes())?;
        return Ok(());
    }
    let (result, id) = match nb_json::parse(std::str::from_utf8(&body).unwrap_or("")) {
        Ok(request) => {
            let id = request.get("id").cloned().unwrap_or(Value::Null);
            (dispatch(&node, &request), id)
        }
        Err(e) => (Err(RpcError::new(-32700, format!("parse error: {e}"))), Value::Null),
    };
    let response = jsonrpc_response(result, id);
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        response.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

/// Reads the request line and the body. Sizes are bounded before any
/// allocation that depends on the client: headers at `MAX_HEADER` while
/// scanning, then `Content-Length` against `MAX_BODY`.
/// The HTTP status a request is refused with, or `None` when it may be served: a browser's `Origin`, a `Host` that is
/// not the loopback listener, a body not declared as JSON (a cross-site form or `text/plain` post), or missing or
/// wrong credentials when cookie authentication is on.
fn refused(headers: &[(String, String)], guard: &Guard) -> Option<&'static str> {
    let get = |name: &str| headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str());
    if get("origin").is_some() {
        return Some("403 Forbidden");
    }
    let host_ok = get("host").is_none_or(|h| {
        let port = guard.port.to_string();
        let (name, p) = match h.rsplit_once(':') {
            Some((n, p)) if !n.ends_with(':') && p.bytes().all(|b| b.is_ascii_digit()) => (n, Some(p)),
            _ => (h, None),
        };
        matches!(name.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "[::1]") && p.is_none_or(|p| p == port)
    });
    if !host_ok {
        return Some("403 Forbidden");
    }
    let json = get("content-type")
        .is_some_and(|t| t.split(';').next().is_some_and(|m| m.trim().eq_ignore_ascii_case("application/json")));
    if !json {
        return Some("415 Unsupported Media Type");
    }
    if let Some(want) = &guard.auth
        && get("authorization") != Some(want.as_str())
    {
        return Some("401 Unauthorized");
    }
    None
}

/// A request as read: its method line, its headers and its body.
type Request = (String, Vec<(String, String)>, Vec<u8>);

fn read_request(stream: &mut TcpStream) -> io::Result<Request> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_bytes(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > MAX_HEADER {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "request headers too large"));
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short request"));
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let request_line = head.lines().next().unwrap_or("").trim().to_string();
    let mut content_length = 0usize;
    let mut headers = Vec::new();
    for line in head.lines().skip(1) {
        let Some((name, value)) = line.split_once(':') else { continue };
        if name.eq_ignore_ascii_case("content-length") {
            content_length =
                value.trim().parse().map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad content length"))?;
        }
        headers.push((name.trim().to_string(), value.trim().to_string()));
    }
    if content_length > MAX_BODY {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "request body too large"));
    }
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short body"));
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);
    Ok((request_line, headers, body))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// JSON-RPC error. Codes: -32700 parse error, -32600 invalid request, -32601
/// unknown method, -32602 invalid parameters (JSON-RPC specification); -5 not found, -8
/// out of range, -22 undecodable transaction, -26 transaction rejected (a
/// common numbering of these conditions).
#[derive(Debug, Clone)]
pub(crate) struct RpcError {
    code: i64,
    message: String,
}

impl RpcError {
    pub(crate) fn new(code: i64, message: impl Into<String>) -> RpcError {
        RpcError { code, message: message.into() }
    }
}

fn jsonrpc_response(result: Result<Value, RpcError>, id: Value) -> String {
    let mut out = BTreeMap::new();
    match result {
        Ok(value) => {
            out.insert("result".to_string(), value);
            out.insert("error".to_string(), Value::Null);
        }
        Err(e) => {
            out.insert("result".to_string(), Value::Null);
            let mut error = BTreeMap::new();
            error.insert("code".to_string(), Value::Number(e.code));
            error.insert("message".to_string(), Value::String(e.message));
            out.insert("error".to_string(), Value::Object(error));
        }
    }
    out.insert("id".to_string(), id);
    Value::Object(out).to_string()
}

fn params(request: &Value) -> &[Value] {
    request.get("params").and_then(Value::as_array).unwrap_or(&[])
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Hex digits only: no sign, no other character, so every slice below is at a character boundary.
pub(crate) fn is_hex(text: &str) -> bool {
    text.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn parse_hex32(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 || !is_hex(text) {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

pub(crate) fn parse_hex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) || !is_hex(text) {
        return None;
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    for i in 0..text.len() / 2 {
        out.push(u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?);
    }
    Some(out)
}

pub(crate) fn required_str<'a>(params: &'a [Value], index: usize, name: &str) -> Result<&'a str, RpcError> {
    params.get(index).and_then(Value::as_str).ok_or_else(|| RpcError::new(-32602, format!("{name} must be a string")))
}

/// The block hash of a chain tool's first parameter.
fn block_hash(params: &[Value]) -> Result<[u8; 32], RpcError> {
    let text = required_str(params, 0, "block hash")?;
    parse_hex32(text).ok_or_else(|| RpcError::new(-8, "block hash must be 64 hex characters"))
}

/// A chain tool's refusal: -5 for an unknown block (as Bitcoin Core), -8 otherwise (too deep, the genesis block).
fn tool_error(e: String) -> RpcError {
    RpcError::new(if e == "Block not found" { -5 } else { -8 }, e)
}

fn required_height(params: &[Value]) -> Result<u32, RpcError> {
    let value =
        params.first().and_then(Value::as_i64).ok_or_else(|| RpcError::new(-32602, "height must be an integer"))?;
    u32::try_from(value).map_err(|_| RpcError::new(-8, "block height out of range"))
}

fn dispatch(node: &Node, request: &Value) -> Result<Value, RpcError> {
    let method =
        request.get("method").and_then(Value::as_str).ok_or_else(|| RpcError::new(-32600, "method is missing"))?;
    let params = params(request);
    match method {
        "getblockcount" => Ok(Value::Number(node.height() as i64)),
        "getbestblockhash" => Ok(Value::String(hex(&node.tip_id()))),
        // Height 0..=tip of the best chain.
        "getblockhash" => {
            let height = required_height(params)?;
            if height > node.height() {
                return Err(RpcError::new(-8, "block height out of range"));
            }
            let block = node.block_at(height).ok_or_else(|| RpcError::new(-8, "block height out of range"))?;
            Ok(Value::String(hex(&block.id())))
        }
        // Any known block by id, side branches included; the result is the block
        // encoding in hex, or with a true second parameter
        // an object with its fields, where it stands and its transactions.
        "getblock" => {
            let text = required_str(params, 0, "block hash")?;
            let id = parse_hex32(text).ok_or_else(|| RpcError::new(-8, "block hash must be 64 hex characters"))?;
            let block = node.block(&id).ok_or_else(|| RpcError::new(-5, "block not found"))?;
            match params.get(1) {
                None | Some(Value::Bool(false)) => Ok(Value::String(hex(&block.encode()))),
                Some(Value::Bool(true)) => Ok(rpc_chain::block_json(node, &block)),
                Some(_) => Err(RpcError::new(-32602, "the second parameter of getblock is true or false")),
            }
        }
        "gettransaction" => rpc_chain::gettransaction(node, params),
        "getjob" => rpc_chain::getjob(node, params),
        "submitblock" => rpc_chain::submitblock(node, params),
        // Regtest fraud drill: a block whose winning attempt fails (hex), not accepted (the node rules).
        "forgeblock" => {
            let b = node.forge_block(1 << 16).map_err(|e| RpcError::new(-1, e))?;
            Ok(Value::String(hex(&b.encode())))
        }
        "submitshares" => rpc_chain::submitshares(node, params),
        "getreorgs" => crate::forklog::feed(node, params),
        "gettxchainstatus" => crate::recovery::status(node, params),
        "getreorgpayments" if params.is_empty() => Ok(crate::recovery::report(node)),
        "getreorgpayments" => Err(RpcError::new(-32602, "getreorgpayments takes no arguments")),
        "getrawmempool" => Ok(Value::Array(node.mempool_ids().iter().map(|id| Value::String(hex(id))).collect())),
        "getpeerinfo" => Ok(Value::Array(
            node.peer_info()
                .into_iter()
                .map(|p| {
                    let mut map = BTreeMap::new();
                    map.insert("id".to_string(), Value::Number(p.id as i64));
                    map.insert("addr".to_string(), Value::String(p.address));
                    map.insert("inbound".to_string(), Value::Bool(p.inbound));
                    map.insert("version".to_string(), Value::Number(p.version as i64));
                    map.insert("subver".to_string(), Value::String(p.user_agent));
                    map.insert("height".to_string(), Value::Number(p.height as i64));
                    map.insert("handshake".to_string(), Value::Bool(p.handshake));
                    map.insert("connected".to_string(), Value::Number(p.connected_secs as i64));
                    let kind = if !p.handshake {
                        "unknown"
                    } else if p.full {
                        "full"
                    } else {
                        "ledger"
                    };
                    map.insert("kind".to_string(), Value::String(kind.into()));
                    // As Bitcoin Core's connection_type: "block-relay-only" sessions carry no transactions or addresses.
                    map.insert("blockonly".to_string(), Value::Bool(p.block_only));
                    Value::Object(map)
                })
                .collect(),
        )),
        // `bits` is the compact target of the tip; `modelroot` the root of its model.
        "getinfo" => {
            let net = node.network();
            let mut map = BTreeMap::new();
            map.insert("version".to_string(), Value::String(env!("CARGO_PKG_VERSION").into()));
            map.insert("protocolversion".to_string(), Value::Number(net.protocol_version as i64));
            map.insert("network".to_string(), Value::String(net.name.into()));
            map.insert("testnet".to_string(), Value::Bool(net.name != "mainnet"));
            map.insert("blocks".to_string(), Value::Number(node.height() as i64));
            map.insert("bestblockhash".to_string(), Value::String(hex(&node.tip_id())));
            map.insert("chainid".to_string(), Value::String(hex(&node.chain_id())));
            map.insert("connections".to_string(), Value::Number(node.peer_count() as i64));
            let warning = match node.deep_invalid() {
                Some(id) => {
                    format!("block {} on the best chain was shown invalid below the reorg limit: resync", hex(&id))
                }
                None => String::new(),
            };
            map.insert("warnings".to_string(), Value::String(warning));
            map.insert("miners".to_string(), Value::Number(node.miner_count() as i64));
            // Why the node gives no mining work now (not connected, or in its initial sync), empty when it gives work;
            // and whether it is in its initial sync (Bitcoin Core's `initialblockdownload`).
            let t = crate::node::now();
            map.insert("workheld".to_string(), Value::String(node.behind(t).unwrap_or_default()));
            map.insert("initialsync".to_string(), Value::Bool(node.initial_sync(t).is_some()));
            // Ledger nodes: blocks connected without their checks while waiting for the weights at a sync point (the tip is
            // unchecked until they are installed), the pending sync point (0: none) and the installed one.
            map.insert("unchecked".to_string(), Value::Bool(node.tip_state().assumed));
            map.insert("synctarget".to_string(), Value::Number(node.sync_height().unwrap_or(0) as i64));
            map.insert("syncpoint".to_string(), Value::Number(node.sync_point() as i64));
            let bits = node.header_at(node.height()).map(|h| h.bits).unwrap_or(net.genesis.header.bits);
            map.insert("bits".to_string(), Value::Number(bits as i64));
            let st = node.tip_state();
            map.insert("modelroot".to_string(), Value::String(hex(&st.model_root)));
            map.insert("weightsid".to_string(), Value::String(hex(&st.weights_id)));
            map.insert("lanes".to_string(), Value::Number(st.lanes() as i64));
            map.insert("stacked".to_string(), Value::Bool(st.stacked));
            map.insert("attempts".to_string(), Value::Number(st.a_total.min(i64::MAX as u64) as i64));
            map.insert("workport".to_string(), Value::Number(net.work_port as i64));
            map.insert("p2pport".to_string(), Value::Number(net.p2p_port as i64));
            // The minimum share list of a block found now on the tip, and the listable shares held for it (pools pace
            // their share checks against these; the consensus rules).
            // The open round (attempts on the tip, listed by its grandchild): the shares held and the full-round minimum
            // it will need, which grows with its length up to a full round (`openkfull` at 600 s).
            let (min, held, open_held, open_full, tip_time) = {
                let inner = node.lock_inner();
                let min = nb_work::template::min_shares_next(&inner.state, t);
                let held = inner.state.listable_shares(inner.work.records(&inner.state.tip().header.parent)).len();
                let tip = inner.state.tip_state();
                let mut times = tip.times.clone();
                times.push(t);
                let over = times.len().saturating_sub(nb_chain::params::RECENT_TIMES);
                times.drain(..over);
                let slow = nb_chain::slow_chain(&times, inner.state.params.target_spacing.max(1));
                let ratio = inner.state.params.share_ratio(tip.stacked, inner.state.height());
                let div = if slow { nb_chain::params::SLOW_SHARE_DIV } else { nb_chain::params::MIN_SHARE_DIV };
                (min, held, inner.work.records(&inner.state.tip_id()).len(), ratio / div, tip.time)
            };
            map.insert("kmin".to_string(), Value::Number(min.kmin as i64));
            map.insert("kminexempt".to_string(), Value::String(min.exempt.unwrap_or("").into()));
            map.insert("slowchain".to_string(), Value::Bool(min.slow));
            map.insert("roundheld".to_string(), Value::Number(held as i64));
            map.insert("openheld".to_string(), Value::Number(open_held as i64));
            map.insert("openkfull".to_string(), Value::Number(open_full.min(i64::MAX as u64) as i64));
            map.insert("tiptime".to_string(), Value::Number(tip_time.min(i64::MAX as u64) as i64));
            let ratio = { node.network().chain.share_ratio(node.tip_state().stacked, node.height()) };
            map.insert("shareratio".to_string(), Value::Number(ratio.min(i64::MAX as u64) as i64));
            Ok(Value::Object(map))
        }
        // The model of the tip: its root (what the next coinbase commits to), profile, growth state and lane targets.
        // The weights themselves (hundreds of MB) are exported by a separate export tool. Read-only.
        "getmodel" => {
            let (id, st) = loop {
                // the tip is read again after its state, so both values belong to the same block
                let id = node.tip_id();
                let st = node.tip_state();
                if node.tip_id() == id {
                    break (id, st);
                }
            };
            let chain = &node.network().chain;
            let mut map = BTreeMap::new();
            map.insert("height".to_string(), Value::Number(node.height_of(&id).unwrap_or(0) as i64));
            map.insert("blockhash".to_string(), Value::String(hex(&id)));
            map.insert("modelroot".to_string(), Value::String(hex(&st.model_root)));
            map.insert("weightsid".to_string(), Value::String(hex(&st.weights_id)));
            // The weights this node holds for the tip (full and ledger nodes alike; hashes every weight).
            map.insert("weightsroot".to_string(), Value::String(hex(&st.model.weights_root())));
            map.insert("nodekind".to_string(), Value::String(if node.is_ledger() { "ledger" } else { "full" }.into()));
            // Syncing: below a sync point (the weights are not installed yet, the node rules), or more than one block
            // behind the best height a peer has shown (as Bitcoin Core's blocks against headers; one block may be in
            // flight). Counting only the first would let a node 30 blocks behind report itself synced.
            let best = node.peers.best_peer_height();
            let own = node.height_of(&id).unwrap_or(0);
            map.insert("syncing".to_string(), Value::Bool(st.assumed || best > own + 1));
            map.insert("peerheight".to_string(), Value::Number(best as i64));
            // The tip's own commitment: tag 1, the weights its children compute on (weights_root(M_next)), and tag 2,
            // the root of the bound sums they bind to (empty before the first commitment or without binding).
            let height = node.height_of(&id).unwrap_or(0);
            let tags = node.block(&id).and_then(|b| {
                let w = b.txs.first().and_then(|cb| cb.inputs.first()).map(|i| i.witness.clone()).unwrap_or_default();
                nb_chain::ledger::parse_commitment(&w, height, chain.verify_bind(height + 2) >= 1)
            });
            let tag = |t: Option<[u8; 32]>| Value::String(t.map(|t| hex(&t)).unwrap_or_default());
            map.insert("nextweightsroot".to_string(), tag(tags.map(|t| t.0)));
            map.insert("bindroot".to_string(), tag(tags.and_then(|t| (t.1 != [0; 32]).then_some(t.1))));
            map.insert("profile".to_string(), Value::String(hex(&st.model.profile().hash())));
            map.insert("layers".to_string(), Value::Number(st.model.profile().layers() as i64));
            map.insert("lanes".to_string(), Value::Number(st.lanes() as i64));
            map.insert("stacked".to_string(), Value::Bool(st.stacked));
            map.insert("generation".to_string(), Value::Number(st.generation as i64));
            map.insert("steps".to_string(), Value::Number(st.steps as i64));
            map.insert("attempts".to_string(), Value::Number(st.a_total.min(i64::MAX as u64) as i64));
            let bits: Vec<Value> =
                (0..st.lanes()).map(|l| Value::Number(chain.lane_bits(&st, l).map(i64::from).unwrap_or(0))).collect();
            map.insert("lanebits".to_string(), Value::Array(bits));
            Ok(Value::Object(map))
        }
        // The unspent outputs of the best chain with that lock data, for a wallet that keeps no copy of the chain.
        "getutxos" => rpc_chain::getutxos(node, params),
        // The chain's model answers a question; its size, training and level (local policy, not consensus).
        "askmodel" => crate::rpc_model::askmodel(node, params),
        "getmodelstats" => crate::rpc_model::getmodelstats(node),
        "getreplaystats" => Ok(node.replay_stats()),
        // Operator tool (the node rules, not consensus): bring the replay device's next self-test forward so a GPU
        // out of service returns without waiting out RETEST_EVERY. "switch to GPU now".
        "gpuretest" => Ok(Value::String(
            if node.request_gpu_retest() { "retest requested" } else { "no device evaluator configured" }.into(),
        )),
        // Chain operator tools (Bitcoin Core's; the node rules): this node's view only, never a consensus rule.
        "invalidateblock" => {
            let id = block_hash(params)?;
            node.invalidate_block(id).map(|_| Value::Null).map_err(tool_error)
        }
        "reconsiderblock" => {
            let id = block_hash(params)?;
            node.reconsider_block(id).map(|_| Value::Null).map_err(tool_error)
        }
        "preciousblock" => {
            let id = block_hash(params)?;
            node.precious_block(id).map(|_| Value::Null).map_err(tool_error)
        }
        "getroundstats" => crate::rpc_chain::getroundstats(node, params),
        "getchaintips" => Ok(Value::Array(
            node.chain_tips()
                .into_iter()
                .map(|t| {
                    let mut map = BTreeMap::new();
                    map.insert("height".to_string(), Value::Number(t.height as i64));
                    map.insert("hash".to_string(), Value::String(hex(&t.hash)));
                    map.insert("branchlen".to_string(), Value::Number(t.branchlen as i64));
                    map.insert("status".to_string(), Value::String(t.status.into()));
                    Value::Object(map)
                })
                .collect(),
        )),
        "setnetworkactive" => {
            let on = params
                .first()
                .and_then(Value::as_bool)
                .ok_or_else(|| RpcError::new(-32602, "setnetworkactive takes true or false"))?;
            node.set_network_active(on);
            Ok(Value::Bool(on))
        }
        "getnetworkinfo" => {
            let net = node.network();
            let mut map = BTreeMap::new();
            map.insert("version".to_string(), Value::String(env!("CARGO_PKG_VERSION").into()));
            map.insert("protocolversion".to_string(), Value::Number(net.protocol_version as i64));
            map.insert("networkactive".to_string(), Value::Bool(node.network_active()));
            map.insert("connections".to_string(), Value::Number(node.peer_count() as i64));
            Ok(Value::Object(map))
        }
        // Mempool admission only; the node announces
        // the transaction to its peers.
        "sendrawtransaction" => {
            let text = required_str(params, 0, "transaction hex")?;
            let bytes = parse_hex(text).ok_or_else(|| RpcError::new(-22, "transaction is not hex"))?;
            let tx = Transaction::decode(&bytes).map_err(|e| RpcError::new(-22, format!("decode: {e}")))?;
            let id = node.submit_tx(tx).map_err(|e| RpcError::new(-26, format!("rejected: {e}")))?;
            Ok(Value::String(hex(&id)))
        }
        _ => Err(RpcError::new(-32601, format!("method not found: {method}"))),
    }
}
