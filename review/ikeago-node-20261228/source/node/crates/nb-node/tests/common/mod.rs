//! Helpers shared by the integration tests: a regtest network (profile R, no growth) with a test magic and free
//! ports, nodes in temporary directories, and blocks built on a local chain state, since a block commits to its
//! parent's `model_root` and can only be made from that state.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nb_chain::state::ChainState;
use nb_chain::tx::Transaction;
use nb_chain::{Block, ShareRecord, demo};
use nb_node::params::NetworkParams;
use nb_node::{Node, NodeConfig};

static SEQ: AtomicU64 = AtomicU64::new(0);

pub fn temp_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("nb-node-{tag}-{}-{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&p);
    p
}

/// The regtest network without growth, with a test magic and port 0 everywhere.
pub fn test_network() -> NetworkParams {
    let mut n = nb_node::regtest();
    n.chain = demo::regtest_params_no_growth(n.chain.genesis_time);
    n.magic = [0xAB, 0xCD, 0xEF, 0x01];
    n.p2p_port = 0;
    n.work_port = 0;
    n.rpc_port = 0;
    n
}

pub fn open_with(dir: &Path, network: NetworkParams, pow: bool) -> Node {
    Node::open(NodeConfig { network, data_dir: dir.to_path_buf(), verify_pow: pow, ledger: false }).expect("node")
}

/// A node of `test_network` without target comparison.
pub fn open(dir: &Path) -> Node {
    open_with(dir, test_network(), false)
}

pub fn wait_for<F: Fn() -> bool>(f: F, seconds: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < deadline {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    f()
}

/// A local chain that makes blocks for the tests.
pub struct Builder {
    pub network: NetworkParams,
    pub state: ChainState,
    /// Share records of the tip's round, for the next block to list (when `shares` is on).
    pub pending: Vec<ShareRecord>,
    /// Share records mined per block for the next one to list.
    pub shares: usize,
}

impl Builder {
    pub fn new() -> Builder {
        Builder::with(test_network())
    }

    /// A builder on the genesis of `network`.
    pub fn with(network: NetworkParams) -> Builder {
        let mut state = ChainState::from_genesis(network.chain.clone(), network.genesis.clone()).expect("genesis");
        state.verify_pow = false;
        Builder { network, state, pending: Vec::new(), shares: 0 }
    }

    /// A builder on the given chain (blocks 1.. of the test network).
    pub fn on(blocks: &[Block]) -> Builder {
        Builder::with_on(test_network(), blocks)
    }

    /// A builder of `network` on the given chain.
    pub fn with_on(network: NetworkParams, blocks: &[Block]) -> Builder {
        let mut b = Builder::with(network);
        for block in blocks {
            b.state.connect_block(block).expect("replay");
        }
        b
    }

    /// A builder on the best chain of `node`.
    pub fn of(node: &Node) -> Builder {
        let blocks: Vec<Block> = (1..=node.height()).map(|h| node.block_at(h).expect("block")).collect();
        Builder::with_on(node.network().clone(), &blocks)
    }

    /// Mines and connects the next block: `spacing` seconds after the tip, the miner output to `lock` (the demo lock
    /// when `None`), `txs` after the coinbase.
    pub fn next_with(&mut self, spacing: u64, lock: Option<[u8; 32]>, txs: Vec<Transaction>) -> Block {
        let shares = self.state.valid_shares(self.pending.clone());
        let (mut b, extra) = demo::mine(&self.state, 0, txs, shares, spacing, self.shares);
        if let Some(lock) = lock {
            b.txs[0].outputs[0].lock_data = lock;
            b.seal();
        }
        self.state.connect_block(&b).expect("connect");
        self.pending = extra;
        b
    }

    pub fn next(&mut self, spacing: u64) -> Block {
        self.next_with(spacing, None, Vec::new())
    }

    /// `n` blocks `spacing` seconds apart.
    pub fn blocks(&mut self, n: usize, spacing: u64) -> Vec<Block> {
        (0..n).map(|_| self.next(spacing)).collect()
    }
}

/// Blocks 1..=count of the test network, 600 s apart.
pub fn prefix_blocks(count: usize) -> Vec<Block> {
    Builder::new().blocks(count, 600)
}

/// Raw peer sessions for the adversarial tests: hand-built frames on a plain socket.
pub mod wire {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::{Duration, Instant};

    use nb_node::Node;
    use nb_node::p2p::encode_message;

    /// A `version` payload as `node`'s network expects it: protocol, height, a nonce of its own (each raw peer is a
    /// node of its own), genesis id, port 0, `services` (bit 0: a full node) and a short user agent.
    pub fn version(node: &Node, services: u8, height: u32) -> Vec<u8> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x5EED_0000_0000_0001);
        version_as(node, services, height, NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }

    /// As `version`, with the given nonce: two sessions with one nonce are one node connected twice.
    pub fn version_as(node: &Node, services: u8, height: u32, nonce: u64) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&node.network().protocol_version.to_le_bytes());
        v.extend_from_slice(&height.to_le_bytes());
        v.extend_from_slice(&nonce.to_le_bytes());
        v.extend_from_slice(&node.chain_id());
        v.extend_from_slice(&0u16.to_le_bytes());
        v.push(services);
        v.extend_from_slice(&[4, b'e', b'd', b'g', b'e']);
        v
    }

    /// Writes one frame of `command`; false when the peer has closed.
    pub fn send(s: &mut TcpStream, node: &Node, command: &str, payload: &[u8]) -> bool {
        let frame = encode_message(node.network().magic, command, payload).expect("frame");
        s.write_all(&frame).is_ok()
    }

    /// Reads one frame: its command and payload; `None` on a close, an error or the read timeout.
    pub fn read_frame(s: &mut TcpStream) -> Option<(String, Vec<u8>)> {
        let mut header = [0u8; 24];
        s.read_exact(&mut header).ok()?;
        let len = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
        let mut payload = vec![0u8; len];
        s.read_exact(&mut payload).ok()?;
        let command = String::from_utf8_lossy(&header[4..16]).trim_end_matches('\0').to_string();
        Some((command, payload))
    }

    /// Connects to `addr` and completes the handshake as a peer of the given kind and height (`version`, `verack`).
    pub fn connect(node: &Node, addr: SocketAddr, services: u8, height: u32) -> TcpStream {
        handshake(node, addr, &version(node, services, height))
    }

    /// As `connect`, as the node with the given `version` nonce (a second session of the same node).
    pub fn connect_as(node: &Node, addr: SocketAddr, services: u8, height: u32, nonce: u64) -> TcpStream {
        handshake(node, addr, &version_as(node, services, height, nonce))
    }

    fn handshake(node: &Node, addr: SocketAddr, version: &[u8]) -> TcpStream {
        let mut s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        assert!(send(&mut s, node, "version", version));
        assert!(send(&mut s, node, "verack", &[]));
        s
    }

    /// The commands of every frame read within `window`.
    pub fn commands_within(s: &mut TcpStream, window: Duration) -> Vec<String> {
        let end = Instant::now() + window;
        let mut out = Vec::new();
        while let Some(left) = end.checked_duration_since(Instant::now()) {
            s.set_read_timeout(Some(left.max(Duration::from_millis(10)))).unwrap();
            match read_frame(s) {
                Some((c, _)) => out.push(c),
                None => break,
            }
        }
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        out
    }

    /// Sends a `ping` and reads until its `pong`: true when the session is still open (every earlier message was
    /// handled), false when the node closed it. `seen` gets the commands read on the way.
    pub fn still_open(s: &mut TcpStream, node: &Node, seen: &mut Vec<String>) -> bool {
        if !send(s, node, "ping", &[0x77; 8]) {
            return false;
        }
        while let Some((c, p)) = read_frame(s) {
            if c == "pong" && p == [0x77; 8] {
                return true;
            }
            seen.push(c);
        }
        false
    }
}

/// Mines `count` blocks on the tip of `node` and accepts them; `spacing` makes branches differ.
pub fn extend(node: &Node, count: usize, spacing: u64) -> Vec<Block> {
    let mut b = Builder::of(node);
    let blocks = b.blocks(count, spacing);
    for block in &blocks {
        node.accept_block(block.clone()).expect("accept");
    }
    blocks
}
