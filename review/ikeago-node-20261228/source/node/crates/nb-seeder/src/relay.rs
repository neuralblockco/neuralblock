//! Address-relay mode (tooling, not consensus): a TCP listener that accepts inbound peer connections, completes the
//! `version`/`verack` handshake and answers one `getaddr` with the crawled good peers (the pinned nodes first). It lets
//! a platform that exposes only TCP -- no UDP/53 and no dedicated IP for DNS delegation -- still serve as a seed: a
//! node adds it as `--seed HOST:PORT` and learns peers from it exactly as from any other peer. Only this protocol's
//! peers complete the handshake, so (with `PROTOCOL_VERSION` bumped) it relays the upgraded network's peers alone.

use std::io::{self, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use nb_node::addrbook::encode_addr;
use nb_node::p2p::{VersionMsg, encode_message, read_message};

use crate::crawl::NetId;
use crate::db::{Rng, pick};

/// Most addresses one `getaddr` answer carries.
const RELAY_MAX: usize = 500;
/// A whole relay conversation ends by here whatever it is doing (a peer that stalls never ties up a thread).
const DEADLINE: Duration = Duration::from_secs(30);

fn send(s: &mut TcpStream, net: &NetId, command: &str, payload: &[u8]) -> bool {
    match encode_message(net.magic, command, payload) {
        Ok(frame) => s.write_all(&frame).is_ok(),
        Err(_) => false,
    }
}

/// Serves one inbound connection: expects this protocol's `version`, replies `version` then `verack`, answers one
/// `getaddr` with the pinned nodes and a draw of good peers, then closes. A wrong network or protocol closes at once.
pub fn serve(mut s: TcpStream, net: &NetId, pinned: &[SocketAddr], good: &[(SocketAddr, f64)], allow_local: bool) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
    let mut rng = Rng::new();
    let mut shook = false;
    let start = Instant::now();
    loop {
        if start.elapsed() > DEADLINE {
            break;
        }
        let msg = match read_message(&mut s, net.magic) {
            Ok(Some(m)) => m,
            Ok(None) => break,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => continue,
            Err(_) => break,
        };
        match msg.command.as_str() {
            "version" => {
                let Ok(v) = VersionMsg::decode(&msg.payload) else { break };
                if v.genesis != net.genesis || v.protocol != net.protocol {
                    break;
                }
                shook = true;
                let ours = VersionMsg {
                    protocol: net.protocol,
                    height: 0,
                    nonce: rng.next_u64(),
                    genesis: net.genesis,
                    port: 0,
                    services: 0,
                    user_agent: format!("nb-seeder/{}", env!("CARGO_PKG_VERSION")),
                };
                if !send(&mut s, net, "version", &ours.encode()) || !send(&mut s, net, "verack", &[]) {
                    break;
                }
            }
            "ping" if msg.payload.len() == 8 => {
                let _ = send(&mut s, net, "pong", &msg.payload);
            }
            "getaddr" if shook => {
                let mut addrs = pinned.to_vec();
                addrs.extend(pick(good, RELAY_MAX, allow_local, &mut rng));
                let _ = send(&mut s, net, "addr", &encode_addr(&addrs));
                break;
            }
            _ => {}
        }
    }
}
