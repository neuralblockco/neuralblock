//! One crawl of one node: connect, complete the handshake as a light peer (`version` with services 0, port 0, so the
//! node does not add the seeder to its book), ask `getaddr`, read the `addr` answer, close. The node passes when its
//! `version` names this network's genesis and protocol; its height, services and user agent are recorded.

use std::io;
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use nb_node::addrbook::parse_addr;
use nb_node::p2p::{VersionMsg, encode_message, read_message};

/// What one network the seeder serves needs to talk to its nodes.
#[derive(Debug, Clone)]
pub struct NetId {
    pub magic: [u8; 4],
    pub genesis: [u8; 32],
    pub protocol: u32,
    pub port: u16,
}

/// What a crawl learned about a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    pub height: u32,
    pub services: u8,
    pub user_agent: String,
    /// The addresses it gave (none when it gave none in time: the node still passed).
    pub addrs: Vec<SocketAddr>,
}

pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// The whole conversation, handshake and `addr`, at most.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(20);
/// After `verack`, how long to wait for `addr` (a node with an empty book may send none).
const ADDR_WAIT: Duration = Duration::from_secs(8);

pub fn user_agent() -> String {
    format!("nb-seeder/{}", env!("CARGO_PKG_VERSION"))
}

/// Crawls `addr`. `Err` when the node is unreachable, on another network or protocol, or does not finish the
/// handshake in time.
pub fn probe(addr: SocketAddr, net: &NetId, nonce: u64) -> Result<Probe, String> {
    let mut s = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT).map_err(|e| format!("connect: {e}"))?;
    let _ = s.set_nodelay(true);
    s.set_read_timeout(Some(Duration::from_secs(2))).map_err(|e| e.to_string())?;
    s.set_write_timeout(Some(Duration::from_secs(5))).map_err(|e| e.to_string())?;
    let ours = VersionMsg {
        protocol: net.protocol,
        height: 0,
        nonce,
        genesis: net.genesis,
        port: 0,
        services: 0,
        user_agent: user_agent(),
    };
    send(&mut s, net, "version", &ours.encode())?;
    let start = Instant::now();
    let mut theirs: Option<VersionMsg> = None;
    let mut verack_at: Option<Instant> = None;
    loop {
        if start.elapsed() > PROBE_TIMEOUT {
            break;
        }
        if let Some(t) = verack_at
            && t.elapsed() > ADDR_WAIT
        {
            break;
        }
        let msg = match read_message(&mut s, net.magic) {
            Ok(Some(m)) => m,
            Ok(None) => break,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => continue,
            Err(e) => return finish(theirs, verack_at, Vec::new(), Some(e.to_string())),
        };
        match msg.command.as_str() {
            "version" => {
                let v = VersionMsg::decode(&msg.payload).map_err(|e| format!("version: {e}"))?;
                if v.genesis != net.genesis {
                    return Err("another network (genesis)".into());
                }
                if v.protocol != net.protocol {
                    return Err(format!("protocol {}", v.protocol));
                }
                theirs = Some(v);
                send(&mut s, net, "verack", &[])?;
            }
            "verack" => {
                verack_at = Some(Instant::now());
                send(&mut s, net, "getaddr", &[])?;
            }
            "ping" if msg.payload.len() == 8 => send(&mut s, net, "pong", &msg.payload)?,
            "addr" if verack_at.is_some() => {
                let addrs = parse_addr(&msg.payload).unwrap_or_default();
                return finish(theirs, verack_at, addrs, None);
            }
            _ => {} // blocks, inventories and sync messages a node sends a new peer: not for the seeder
        }
    }
    finish(theirs, verack_at, Vec::new(), None)
}

fn finish(
    theirs: Option<VersionMsg>,
    verack_at: Option<Instant>,
    addrs: Vec<SocketAddr>,
    err: Option<String>,
) -> Result<Probe, String> {
    match (theirs, verack_at) {
        (Some(v), Some(_)) => Ok(Probe { height: v.height, services: v.services, user_agent: v.user_agent, addrs }),
        _ => Err(err.unwrap_or_else(|| "no handshake".into())),
    }
}

fn send(s: &mut TcpStream, net: &NetId, command: &str, payload: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let frame = encode_message(net.magic, command, payload)?;
    s.write_all(&frame).map_err(|e| format!("send {command}: {e}"))
}
