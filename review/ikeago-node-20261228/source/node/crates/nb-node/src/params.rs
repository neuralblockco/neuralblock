// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Network parameters and genesis blocks of NeuralBlock's networks: mainnet, testnet
//! and regtest.
//!
//! The genesis block is a traditional hardcoded block (Bitcoin Core style): version 1, a zero parent, the network's
//! `GENESIS_TIME` and anchor target, nonce 0, and a single coinbase whose witness is the launch message and whose one
//! output is unspendable (genesis outputs enter no UTXO set). No Bitcoin block hash, no premine. The genesis id fixes
//! the initial model and the network magic.
//!
//! Mainnet and testnet train on the data tree, whose files are pinned by hash at
//! launch: until then a node refuses to start on them. Regtest trains the test profile R on the built-in test
//! dataset, with small growth thresholds, so the whole node runs locally.

use std::path::Path;
use std::sync::Arc;

use nb_block::Header;
use nb_chain::params::{ChainParams, DataTree};
use nb_chain::tx::{LOCK_MLDSA65, Transaction, TxIn, TxOut};
use nb_chain::{Block, ChainState};
use nb_pow::neuralhash::Profile;

/// The launch message in the genesis coinbase.
pub const LAUNCH_MESSAGE: &str = "NeuralBlock: the first decentralised, community-built model";

/// Regtest's block time from `NB_REGTEST_SPACING` (seconds, 1-600), if set.
fn regtest_spacing() -> Option<i64> {
    std::env::var("NB_REGTEST_SPACING").ok()?.parse::<i64>().ok().filter(|s| (1..=600).contains(s))
}

/// Mainnet `GENESIS_TIME`: 2026-12-25 21:00 UTC, announced in advance. Block 1 is not valid before it.
pub const MAINNET_GENESIS_TIME: u64 = 1_798_232_400;
/// Testnet `GENESIS_TIME`: 2026-12-18 00:00 UTC, the public testnet's. ASERT counts from it: each
/// day between it and block 1 makes the starting target twice as easy, so it moves to the launch time if launch slips.
pub const TESTNET_GENESIS_TIME: u64 = 1_797_552_000;
/// Regtest `GENESIS_TIME`: in the past, so a local chain can start at once.
pub const REGTEST_GENESIS_TIME: u64 = 1_790_000_000;

/// `anchor_target[0] = floor(2^256 / 4096) = 2^244`: `0x800000 << 221`.
pub const MAINNET_ANCHOR_BITS: u32 = 0xDD80_0000;
/// Testnet starts 16 times easier: 2^248.
pub const TESTNET_ANCHOR_BITS: u32 = 0xE180_0000;
/// `MIN_SHARES_FROM` (the consensus rules): the testnet checks the minimum share list from this height (after the
/// release that brings the rule is running on its block producers); mainnet from genesis (heights 1 and 2 have no
/// complete round and are exempt by the rule itself).
pub const TESTNET_MIN_SHARES_FROM: u32 = 800;
pub const MAINNET_MIN_SHARES_FROM: u32 = 0;

/// The treasury of mainnet: an ML-DSA-65 (post-quantum) single-key lock, `BLAKE3("nb-mldsa65" || public key)`
/// (address `neu1qu5ezc4f84khjqek55lme6m0hg0krhvm50vax3n9vchg4qj6vjmxsag34cg`).
/// The key is kept offline by the project; a later upgrade may move the treasury to a post-quantum multisig lock.
pub const MAINNET_TREASURY_LOCK: [u8; 32] = [
    0xe5, 0x32, 0x2c, 0x55, 0x27, 0xad, 0xaf, 0x20, 0x66, 0xd4, 0xa7, 0xf7, 0x9d, 0x6d, 0xf7, 0x43, 0xec, 0x3b, 0xb3,
    0x74, 0x7b, 0x3a, 0x68, 0xcc, 0xac, 0xc5, 0xd1, 0x50, 0x4b, 0x4c, 0x96, 0xcd,
];
/// The treasury of testnet: an ML-DSA-65 (post-quantum) single-key lock, `BLAKE3("nb-mldsa65" || public key)`
/// (address `neu1qgsphkqa53qc3kskn4xtzuvl62u46s0rwp2pfh6gugf7fk6hk5weqcphr4g`).
/// The key is kept offline by the project; a later upgrade may move the treasury to a post-quantum multisig lock.
pub const TESTNET_TREASURY_LOCK: [u8; 32] = [
    0x44, 0x03, 0x7b, 0x03, 0xb4, 0x88, 0x31, 0x1b, 0x42, 0xd3, 0xa9, 0x96, 0x2e, 0x33, 0xfa, 0x57, 0x2b, 0xa8, 0x3c,
    0x6e, 0x0a, 0x82, 0x9b, 0xe9, 0x1c, 0x42, 0x7c, 0x9b, 0x6a, 0xf6, 0xa3, 0xb2,
];
/// The treasury of regtest: an ML-DSA-65 (post-quantum) single-key lock, `BLAKE3("nb-mldsa65" || public key)`
/// (address `neu1qrznp9zws6ads6ej3veqxtctjd7zu78dx8sqsv5x9rqtert3fsu4sfnm7km`).
/// The key is kept offline by the project; a later upgrade may move the treasury to a post-quantum multisig lock.
pub const REGTEST_TREASURY_LOCK: [u8; 32] = [
    0x18, 0xa6, 0x12, 0x89, 0xd0, 0xd7, 0x5b, 0x0d, 0x66, 0x51, 0x66, 0x40, 0x65, 0xe1, 0x72, 0x6f, 0x85, 0xcf, 0x1d,
    0xa6, 0x3c, 0x01, 0x06, 0x50, 0xc5, 0x18, 0x17, 0x91, 0xae, 0x29, 0x87, 0x2b,
];

/// BLAKE3 of testnet's root-A lane file (`testnet-root-a.lane`: 203,915 records, 444,330,785 bytes; Comma v0.1 main
/// mixture, 5% instruction data and the NeuralBlock knowledge corpus, 1,176 pairs).
pub const TESTNET_ROOT_A: [u8; 32] = [
    0x96, 0xbe, 0xbc, 0x51, 0x2b, 0x08, 0x6f, 0x24, 0x58, 0x96, 0x3c, 0x62, 0x1a, 0x41, 0x6b, 0x21, 0xcd, 0xd7, 0x0d,
    0x3f, 0x83, 0xb8, 0xf1, 0x20, 0xc9, 0x78, 0x78, 0x12, 0xff, 0x71, 0xc9, 0xcb,
];

/// Testnet's easy-data warm-up: the BLAKE3 of its lane file and the last block height it trains (heights 1..=it),
/// then root-A. `testnet-warmup.lane`: 215,341 records, 469,228,039 bytes, 220,724,525 tokens (Simple English
/// Wikipedia 70.6M, easy Project Gutenberg books from Common Pile 150.1M); 288 blocks (about 4B tokens at P6).
pub const TESTNET_WARMUP: Option<([u8; 32], u32)> = Some((
    [
        0x7c, 0x46, 0x43, 0x92, 0x81, 0x02, 0xff, 0x80, 0x51, 0x4d, 0x5e, 0x92, 0x64, 0x16, 0xdb, 0x5e, 0x5c, 0xba,
        0x09, 0x20, 0x42, 0xb1, 0x45, 0x73, 0xce, 0x17, 0x61, 0x35, 0x5e, 0x32, 0x11, 0xcd,
    ],
    288,
));

/// BLAKE3 of mainnet's root-A lane file (`mainnet-root-a.lane`: 3,231,422 records, 7,041,268,538 bytes, 3.0B tokens:
/// the polished recipe of the consensus rules item 6, 58% model-written by tokens; published at
/// Hugging Face `neuralblockco/mainnet-lanes` commit ee2f5838b526579e7b5185c5f630fb9d05805aaf).
pub const MAINNET_ROOT_A: [u8; 32] = [
    0x17, 0x75, 0xdc, 0x47, 0xa0, 0xaf, 0xbe, 0xf3, 0xc3, 0x74, 0xa6, 0x3f, 0xe8, 0x3f, 0x30, 0xe0, 0x72, 0xb1, 0x74,
    0x65, 0xe6, 0xa9, 0x3c, 0x04, 0xff, 0xb1, 0x6a, 0xf7, 0xae, 0xe2, 0x16, 0xff,
];

/// Mainnet's easy-data warm-up: the BLAKE3 of its lane file and the last block height it trains (heights 1..=it), then
/// root-A. `mainnet-warmup.lane`: 394,726 records, 860,107,954 bytes, about 400M tokens (children's stories and simple
/// explainers, cleaned Simple English Wikipedia, easy Gutenberg, 12% simple chat); 57 blocks, about 0.4 day at about
/// 7M tokens a block (`neuralblockco/mainnet-lanes` commit 4fa46a2d8755df44eb5127ca4624c5fd8f41e32f).
pub const MAINNET_WARMUP: Option<([u8; 32], u32)> = Some((
    [
        0x26, 0xb8, 0xaf, 0xc0, 0xf5, 0x5a, 0x50, 0xe0, 0xe2, 0x2d, 0xa8, 0x6b, 0x7a, 0xbf, 0x96, 0x29, 0x28, 0x22,
        0xd2, 0x4b, 0x79, 0x42, 0x52, 0x0f, 0x98, 0xa9, 0x23, 0xb2, 0xc1, 0x22, 0x6a, 0x06,
    ],
    57,
));

/// Test runs on testnet and regtest only (never mainnet, which refuses to start with it set):
/// `NB_WARMUP_OVERRIDE=<lane file>:<last height>` replaces the warm-up file and its length, so a short run sees the
/// switch. Every node and miner of the run must use the same value.
pub const WARMUP_OVERRIDE: &str = "NB_WARMUP_OVERRIDE";

/// Test runs on testnet and regtest only (mainnet refuses to start with it set): `NB_STACK_OVERRIDE=<height>` also
/// triggers the stack event after the block at that height (it activates at the next multiple of `CHECKPOINT_EVERY`
/// at least `GRADIENT_DELAY` above, e.g. 36 for 30), so a short run sees it. Every node and miner of the run must use
/// the same value.
pub const STACK_OVERRIDE: &str = "NB_STACK_OVERRIDE";

fn stack_override() -> Result<Option<u32>, String> {
    let Ok(v) = std::env::var(STACK_OVERRIDE) else { return Ok(None) };
    v.parse().map(Some).map_err(|_| format!("{STACK_OVERRIDE}: a block height"))
}

fn warmup_override(context: usize, vocab: usize) -> Result<Option<(Arc<nb_pow::neuralhash::Dataset>, u32)>, String> {
    let Ok(v) = std::env::var(WARMUP_OVERRIDE) else { return Ok(None) };
    parse_warmup_override(&v, context, vocab).map(Some)
}

fn parse_warmup_override(
    v: &str,
    context: usize,
    vocab: usize,
) -> Result<(Arc<nb_pow::neuralhash::Dataset>, u32), String> {
    let (file, until) = v.rsplit_once(':').ok_or(format!("{WARMUP_OVERRIDE} is <lane file>:<last height>"))?;
    let until: u32 = until.parse().map_err(|_| format!("{WARMUP_OVERRIDE}: the last height is a number"))?;
    let ds = nb_pow::neuralhash::Dataset::open_lane(Path::new(file), context, vocab, None)
        .map_err(|e| format!("{WARMUP_OVERRIDE} {file}: {e}"))?;
    Ok((Arc::new(ds), until))
}

/// Testnet's growth thresholds in attempts (stack, first split, later splits): 1/100 of mainnet's, so the growth
/// events happen within a test period.
pub const TESTNET_GROWTH_ATTEMPTS: (u64, u64, u64) = (97_656, 146_484, 9_766);

/// Testnet's `SHARE_RATIO` (P6, P24): `floor(0.5 · 600 s / T_FLOOR / 100) · 100` with `T_FLOOR` 17 / 52 ms, estimated
/// from S6's measured split on an L4 (head 10 ms + 6 layers 23.4 ms): at width 512 the head (d · V) takes 5 ms and a
/// layer 0.5 of S6's (products 1/4, attention and element-wise passes 1/2), so P6 = 5 + 11.7 = 16.7 -> 17 ms and
/// P24 = 5 + 4 · 11.7 = 51.8 -> 52 ms. `MAX_LISTED` = 35,200 / 11,400 (<= 65,536; 1.7 MB of share records).
pub const TESTNET_SHARE_RATIO: [u64; 2] = [17_600, 5_700];
/// Testnet's `MAX_DELTA_BYTES`: the coded update scales with the parameters (P6 0.41 × S6, P24 0.33 × S24 at one
/// lane: about 5-7.4 / 9-12.4 MB expected, against S6's 13-18 under 64 MiB), so 32 MiB keeps S6's headroom.
pub const TESTNET_MAX_DELTA_BYTES: u64 = 32 << 20;

/// Context length of the full-size profiles (records of 1,025 tokens).
const PROFILE_CONTEXT: usize = 1024;
/// Vocabulary of the full-size profiles (S6, S24: 64,000 tokenizer IDs + 128 reserved; checked against profile S6 by a
/// test): every token of a pinned lane file is below it (the integer NeuralHash rules).
const PROFILE_VOCAB: usize = 64_128;

/// Finds the lane file with BLAKE3 `pin` in `dir` (any file whose size is a whole number of records) and loads it.
pub fn load_pinned(
    dir: &Path,
    pin: &[u8; 32],
    context: usize,
    vocab: usize,
) -> Result<nb_pow::neuralhash::Dataset, String> {
    let rec = 2 * (context + 1) + (context + 1).div_ceil(8);
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("cannot read the lane directory {}: {e}", dir.display()))?;
    let mut paths: Vec<_> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        let Ok(meta) = std::fs::metadata(&path) else { continue };
        if !meta.is_file() || meta.len() == 0 || meta.len() % rec as u64 != 0 {
            continue;
        }
        // hashed through a map and opened memory-mapped: a multi-gigabyte lane file is never read into memory
        let id = nb_pow::neuralhash::file_id(&path)?;
        if &id == pin {
            return nb_pow::neuralhash::Dataset::open_lane(&path, context, vocab, Some(id));
        }
    }
    Err(format!(
        "no lane file with BLAKE3 {} in {} (download it and check its hash)",
        pin.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        dir.display()
    ))
}

/// `SYNC_LONE_AFTER` of a network: a ledger node that has heard a sync point from one network group only for this long
/// takes it (the testnet has often had a single full node, and a mainnet will at its start: checking every block on a
/// CPU took about 12 hours at height 853). `None` on regtest, whose `SYNC_MIN_SOURCES` is 1.
pub fn sync_lone_after_secs(network: Network) -> Option<u64> {
    match network {
        Network::Mainnet | Network::Testnet => Some(600),
        Network::Regtest => None,
    }
}

/// `SYNC_MIN_SOURCES` of a network: 2 on mainnet and testnet; 1 on regtest, whose local runs have loopback peers only.
pub fn sync_min_sources(network: Network) -> usize {
    match network {
        Network::Mainnet | Network::Testnet => 2,
        Network::Regtest => 1,
    }
}

/// The treasury lock and lock type of a network: an ML-DSA-65 single key on every network.
pub fn treasury_of(network: Network) -> ([u8; 32], u8) {
    match network {
        Network::Mainnet => (MAINNET_TREASURY_LOCK, LOCK_MLDSA65),
        Network::Testnet => (TESTNET_TREASURY_LOCK, LOCK_MLDSA65),
        Network::Regtest => (REGTEST_TREASURY_LOCK, LOCK_MLDSA65),
    }
}

const PROFILE_S6: &str = include_str!("../../../../params/mainnet/profile_S6.txt");
const PROFILES_S24: [&str; 8] = [
    include_str!("../../../../params/mainnet/profile_S24_lanes1.txt"),
    include_str!("../../../../params/mainnet/profile_S24_lanes2.txt"),
    include_str!("../../../../params/mainnet/profile_S24_lanes4.txt"),
    include_str!("../../../../params/mainnet/profile_S24_lanes8.txt"),
    include_str!("../../../../params/mainnet/profile_S24_lanes16.txt"),
    include_str!("../../../../params/mainnet/profile_S24_lanes32.txt"),
    include_str!("../../../../params/mainnet/profile_S24_lanes64.txt"),
    include_str!("../../../../params/mainnet/profile_S24_lanes128.txt"),
];
/// Testnet's profiles: P6 (6 layers, width 512, 8 heads, 84,582,400 parameters) and P24 (`P6 --stack 24`).
const PROFILE_P6: &str = include_str!("../../../../params/testnet/profile_P6.txt");
const PROFILES_P24: [&str; 8] = [
    include_str!("../../../../params/testnet/profile_P24_lanes1.txt"),
    include_str!("../../../../params/testnet/profile_P24_lanes2.txt"),
    include_str!("../../../../params/testnet/profile_P24_lanes4.txt"),
    include_str!("../../../../params/testnet/profile_P24_lanes8.txt"),
    include_str!("../../../../params/testnet/profile_P24_lanes16.txt"),
    include_str!("../../../../params/testnet/profile_P24_lanes32.txt"),
    include_str!("../../../../params/testnet/profile_P24_lanes64.txt"),
    include_str!("../../../../params/testnet/profile_P24_lanes128.txt"),
];

/// Protocol number of the `version` message. A node of another protocol does not connect.
/// Bumped 2 -> 3 (2026-12-27, user): v3 nodes/seeders peer only with v3, isolating the upgraded
/// network from pre-upgrade (v2) peers at the handshake (p2p.rs rejects a mismatched protocol).
pub const PROTOCOL_VERSION: u32 = 3;
/// Maximum simultaneous peer sessions, inbound and outbound together. Local policy: 10 are kept for the node's own
/// outbound connections (8 full-relay, 2 block-only), the rest take inbound peers.
pub const MAX_PEERS: usize = 40;
/// Highest value of `--max-peers`: each session has its own threads.
pub const MAX_PEERS_LIMIT: usize = 1024;
pub const USER_AGENT: &str = concat!("nb-node/", env!("CARGO_PKG_VERSION"));

#[derive(Clone)]
pub struct NetworkParams {
    pub name: &'static str,
    pub magic: [u8; 4],
    pub p2p_port: u16,
    pub work_port: u16,
    pub rpc_port: u16,
    pub address_prefix: &'static str,
    pub protocol_version: u32,
    pub max_peers: usize,
    pub user_agent: &'static str,
    pub genesis: Block,
    pub chain: ChainParams,
    /// The release's checkpoint (height, block id) that a syncing ledger node's chain must pass through, as Bitcoin
    /// Core's assumevalid (the node rules). `None` until the network has a history worth anchoring.
    pub assume_valid: Option<(u32, [u8; 32])>,
    /// The least chain work a syncing ledger node accepts before installing its sync weights, as Bitcoin Core's
    /// minimum chain work. Zero until the network has a history.
    pub min_chain_work: nb_chain::Work,
    /// `SYNC_MIN_SOURCES`: full-node peers in distinct network groups that must offer the same sync point before a
    /// ledger node takes it (the node rules).
    pub sync_min_sources: usize,
    /// `SYNC_LONE_AFTER`: after this many seconds with a plausible sync point offered by one network group only, a
    /// ledger node takes it (`None`: never, `sync_min_sources` groups are required).
    pub sync_lone_after_secs: Option<u64>,
    /// The release's checkpoints, (height, block id), ascending (node policy, the node rules): a block at a checkpoint
    /// height must be that block, no branch may fork below the last one once the node has passed it, and a node below
    /// the last one gives no mining work. Only blocks every honest node already holds; empty on a new network.
    pub checkpoints: Vec<(u32, [u8; 32])>,
}

impl NetworkParams {
    /// The chain id is the genesis block id.
    pub fn chain_id(&self) -> [u8; 32] {
        self.genesis.id()
    }
}

/// The networks this build knows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Network {
    Mainnet,
    Testnet,
    Regtest,
}

impl Network {
    /// The network of a command line: `--testnet` or `--regtest`, mainnet without either.
    pub fn of_args(args: &[String]) -> Network {
        let has = |flag: &str| args.iter().any(|a| a == flag);
        if has("--regtest") {
            Network::Regtest
        } else if has("--testnet") {
            Network::Testnet
        } else {
            Network::Mainnet
        }
    }

    /// Whether `arg` is the flag of a test network.
    pub fn is_flag(arg: &str) -> bool {
        arg == "--testnet" || arg == "--regtest"
    }

    pub fn is_test(self) -> bool {
        self != Network::Mainnet
    }

    pub fn name(self) -> &'static str {
        match self {
            Network::Mainnet => "mainnet",
            Network::Testnet => "testnet",
            Network::Regtest => "regtest",
        }
    }

    pub fn default_datadir(self) -> &'static str {
        match self {
            Network::Mainnet => "nb-data",
            Network::Testnet => "nb-testnet-data",
            Network::Regtest => "nb-regtest-data",
        }
    }

    /// Ports: peer listener, work service (loopback), JSON-RPC (loopback).
    pub fn ports(self) -> (u16, u16, u16) {
        match self {
            Network::Mainnet => (7350, 7351, 7352),
            Network::Testnet => (17350, 17351, 17352),
            Network::Regtest => (27350, 27351, 27352),
        }
    }

    pub fn address_prefix(self) -> &'static str {
        match self {
            Network::Mainnet => "neu",
            Network::Testnet => "tneu",
            Network::Regtest => "rneu",
        }
    }

    /// Peers dialled when a node is given no `--connect`, no `--seed` and no `--no-seeds`: the DNS seeds (each name
    /// answers with several reachable nodes, and every address is dialled), then two long-running public nodes in
    /// case the DNS seeds cannot be reached.
    pub fn default_seeds(self) -> &'static [&'static str] {
        match self {
            Network::Mainnet => &[
                // seed1/seed2 are Railway-hosted relay seeders (nb-seeder --relay-listen); Railway's TCP proxy
                // assigns these ports, so they are not 7350. node/node2 are full nodes reachable on 7350.
                "seed1.neuralblockco.fun:32704",
                "seed2.neuralblockco.fun:49343",
                "node.neuralblockco.fun:7350",
                "node2.neuralblockco.fun:7350",
            ],
            Network::Testnet => &[
                "seed1.neuralblockco.fun:17350",
                "seed2.neuralblockco.fun:17350",
                "node.neuralblockco.fun:17350",
                "node2.neuralblockco.fun:17350",
            ],
            Network::Regtest => &[],
        }
    }

    fn genesis_time(self) -> u64 {
        match self {
            Network::Mainnet => MAINNET_GENESIS_TIME,
            Network::Testnet => TESTNET_GENESIS_TIME,
            Network::Regtest => REGTEST_GENESIS_TIME,
        }
    }

    fn anchor_bits(self) -> u32 {
        match self {
            Network::Mainnet => MAINNET_ANCHOR_BITS,
            Network::Testnet => TESTNET_ANCHOR_BITS,
            Network::Regtest => nb_chain::demo::EASIEST_BITS,
        }
    }

    /// The genesis block of the network.
    pub fn genesis(self) -> Block {
        let coinbase = Transaction {
            version: 1,
            inputs: vec![TxIn {
                prev_txid: [0u8; 32],
                prev_index: 0xFFFF_FFFF,
                witness: LAUNCH_MESSAGE.as_bytes().to_vec(),
            }],
            outputs: vec![TxOut { amount: 0, lock_type: LOCK_MLDSA65, lock_data: [0u8; 32] }],
        };
        let mut b = Block {
            header: Header { version: 1, time: self.genesis_time(), bits: self.anchor_bits(), ..Default::default() },
            txs: vec![coinbase],
            shares: Vec::new(),
        };
        b.seal();
        b
    }

    /// `BLAKE3("nb-<network>-magic" || genesis id)[..4]`. On regtest with `NB_REGTEST_SPACING` set, the spacing
    /// (LE32) is XORed into it: the spacing is a chain rule, so nodes of different spacings refuse each other at the
    /// first frame instead of splitting silently.
    pub fn magic(self) -> [u8; 4] {
        let mut h = blake3::Hasher::new();
        h.update(format!("nb-{}-magic", self.name()).as_bytes());
        h.update(&self.genesis().id());
        let mut m: [u8; 4] = h.finalize().as_bytes()[..4].try_into().unwrap();
        if let (Network::Regtest, Some(s)) = (self, regtest_spacing()) {
            for (b, x) in m.iter_mut().zip((s as u32).to_le_bytes()) {
                *b ^= x;
            }
        }
        m
    }

    /// The chain parameters without lane files: regtest only (mainnet and testnet need [`Network::chain_params_from`]).
    pub fn chain_params(self) -> Result<ChainParams, String> {
        self.chain_params_from(None)
    }

    /// The chain parameters, loading the network's pinned lane files from `lanes` (a directory) when it needs them.
    pub fn chain_params_from(self, lanes: Option<&Path>) -> Result<ChainParams, String> {
        match self {
            Network::Testnet => {
                let dir = lanes.ok_or("testnet needs its lane files (--lanes DIR)")?;
                let root_a = Arc::new(load_pinned(dir, &TESTNET_ROOT_A, PROFILE_CONTEXT, PROFILE_VOCAB)?);
                // Testnet only: the one root-A file stands in for root-B and every lane of the data tree.
                let mut tree = DataTree::uniform(root_a, 7);
                if let Some((hash, until)) = TESTNET_WARMUP {
                    tree.warmup = Some((Arc::new(load_pinned(dir, &hash, PROFILE_CONTEXT, PROFILE_VOCAB)?), until));
                }
                if let Some(w) = warmup_override(PROFILE_CONTEXT, PROFILE_VOCAB)? {
                    tree.warmup = Some(w);
                }
                let mut p = Network::mainnet_params_with(tree);
                p.stack_at = stack_override()?;
                p.genesis_time = TESTNET_GENESIS_TIME;
                (p.anchor_bits, p.pow_limit_bits) = (TESTNET_ANCHOR_BITS, TESTNET_ANCHOR_BITS);
                (p.treasury_lock, p.treasury_lock_type) = treasury_of(self);
                (p.stack_attempts, p.root_split_attempts, p.split_attempts) = TESTNET_GROWTH_ATTEMPTS;
                p.profile_base = Profile::parse(PROFILE_P6).expect("profile P6");
                p.profiles_stacked = PROFILES_P24.iter().map(|t| Profile::parse(t).expect("profile P24")).collect();
                (p.share_ratio, p.max_delta_bytes) = (TESTNET_SHARE_RATIO, TESTNET_MAX_DELTA_BYTES);
                p.share_ratio_at = None; // the mainnet SHARE_RATIO schedule does not apply to testnet's own chain
                p.min_shares_from = Some(TESTNET_MIN_SHARES_FROM);
                Ok(p)
            }
            Network::Regtest => {
                let (lock, lock_type) = treasury_of(self);
                let mut p = nb_chain::demo::regtest_params(REGTEST_GENESIS_TIME);
                (p.treasury_lock, p.treasury_lock_type) = (lock, lock_type);
                // Regtest only: `NB_REGTEST_SPACING` (1-600 s) sets the block time of a local test chain, so a GPU run
                // mines at a chosen pace instead of as fast as the easiest target allows. The half-life is three
                // blocks' time, so ASERT leaves the easy start within a few dozen blocks. Every node and miner of the
                // run must use the same value (it is part of the chain rules).
                if let Some(w) = warmup_override(p.profile_base.context(), p.profile_base.vocab())? {
                    p.data.warmup = Some(w);
                }
                if let Some(s) = regtest_spacing() {
                    (p.target_spacing, p.half_life) = (s, 3 * s);
                }
                p.stack_at = stack_override()?;
                Ok(p)
            }
            Network::Mainnet => {
                if std::env::var_os(STACK_OVERRIDE).is_some() {
                    return Err(format!(
                        "{STACK_OVERRIDE} is for testnet and regtest test runs only; unset it for mainnet"
                    ));
                }
                if std::env::var_os(WARMUP_OVERRIDE).is_some() {
                    return Err(format!(
                        "{WARMUP_OVERRIDE} is for testnet and regtest test runs only; unset it for mainnet"
                    ));
                }
                let dir = lanes.ok_or("mainnet needs its lane files (--lanes DIR)")?;
                let root_a = Arc::new(load_pinned(dir, &MAINNET_ROOT_A, PROFILE_CONTEXT, PROFILE_VOCAB)?);
                // At genesis the one root-A file serves root-B and every lane of the data tree, until the scheduled
                // data-refresh upgrade brings root-B and the lane files (the consensus rules).
                let mut tree = DataTree::uniform(root_a, 7);
                if let Some((hash, until)) = MAINNET_WARMUP {
                    tree.warmup = Some((Arc::new(load_pinned(dir, &hash, PROFILE_CONTEXT, PROFILE_VOCAB)?), until));
                }
                Ok(Network::mainnet_params_with(tree))
            }
        }
    }

    /// Mainnet's chain parameters around a given data tree (used once the tree is pinned, and by tests).
    pub fn mainnet_params_with(data: DataTree) -> ChainParams {
        ChainParams {
            genesis_time: MAINNET_GENESIS_TIME,
            anchor_bits: MAINNET_ANCHOR_BITS,
            pow_limit_bits: MAINNET_ANCHOR_BITS,
            target_spacing: nb_difficulty::TARGET_SPACING,
            half_life: nb_difficulty::HALF_LIFE,
            max_future: 600,
            treasury_lock: MAINNET_TREASURY_LOCK,
            treasury_lock_type: LOCK_MLDSA65,
            share_ratio: [8_800, 2_800],
            // Scheduled SHARE_RATIO cut: from the activation height the ratio is 1,000 (pre-stack) / 320 (post-stack),
            // so the node verifies ~8.8x fewer shares per block and keeps up with the submission rate. Height-gated so
            // blocks below it stay valid at 8,800. Settable: change the height/values here only. MAX_LISTED (2R) and
            // the minimum share list (R/2, R/4) track it automatically — the straddle block's minimum is capped at
            // MAX_LISTED so it stays minable (nb-chain). Activation 120 (2026-12-26): the node was paused at tip 119
            // and the cut set to the very next block, so mining resumes straight into R=1,000 — the harder share
            // target yields ~8.8x fewer shares per round, recovering the node from the 17,600-share R=8,800 rounds
            // that had stalled it. Blocks <=119 stay R=8,800 (matching the chain as built); 120 is the straddle.
            share_ratio_at: Some((120, [1_000, 320])),
            stack_attempts: 19_531_250,
            stack_at: None,
            root_split_attempts: 14_648_438,
            split_attempts: 976_563,
            max_lanes: 128,
            // State checkpoint / growth-alignment cadence. 6 (was 12): the node saves state and re-verifies only the
            // blocks since the last multiple of 6 on restart, halving restart re-verify time. Growth events still
            // activate at a multiple of this; none have occurred, so the alignment change is harmless.
            checkpoint_every: 6,
            verify_bind: 2,
            max_delta_bytes: 64 << 20,
            min_shares_from: Some(MAINNET_MIN_SHARES_FROM),
            evaluator: None,
            ledger: None,
            gpu_only: false,
            profile_base: Profile::parse(PROFILE_S6).expect("profile S6"),
            profiles_stacked: PROFILES_S24.iter().map(|t| Profile::parse(t).expect("profile S24")).collect(),
            data,
        }
    }

    pub fn params(self) -> Result<NetworkParams, String> {
        self.params_from(None)
    }

    /// The network parameters, loading pinned lane files from `lanes` when the network needs them.
    pub fn params_from(self, lanes: Option<&Path>) -> Result<NetworkParams, String> {
        let (p2p_port, work_port, rpc_port) = self.ports();
        Ok(NetworkParams {
            name: self.name(),
            magic: self.magic(),
            p2p_port,
            work_port,
            rpc_port,
            address_prefix: self.address_prefix(),
            protocol_version: PROTOCOL_VERSION,
            max_peers: MAX_PEERS,
            user_agent: USER_AGENT,
            genesis: self.genesis(),
            chain: self.chain_params_from(lanes)?,
            // Set in each release once the network has a history (as Bitcoin Core's assumevalid and minimum work).
            assume_valid: assume_valid(self),
            min_chain_work: nb_chain::Work::ZERO,
            sync_min_sources: sync_min_sources(self),
            sync_lone_after_secs: sync_lone_after_secs(self),
            checkpoints: checkpoints(self),
        })
    }
}

/// Testnet checkpoints: blocks of the public testnet that every branch it has had shares (node policy).
const TESTNET_CHECKPOINTS: [(u32, &str); 3] = [
    (40, "413dfcf63704478f8db47c718cabc66f32462fa21aad2b263bc25b1d9627c61c"),
    (100, "8c14e53ec271bb0c28434492f401415e56c653a8148a5595effeef61dfa6fcb4"),
    (140, "f79646bcdbba287bc639e3f4c4e651a2fc8a2a6d15ea7d799350308cb6b1f509"),
];

/// Mainnet checkpoints (node policy, the node rules): a block at a checkpoint height must have the given id, so a
/// node converges on the launched chain and refuses a fork that does not pass through them (a fork that diverged more
/// than `MAX_REORG` blocks back cannot be reorged to otherwise). Blocks 1/40/60/80/120/140/150/175 of the launched
/// chain, ascending. 150 and 175 added 2026-12-27 (user) so the ledger and other nodes converge on the producer's
/// chain rather than a competing fork they may have synced from another peer.
const MAINNET_CHECKPOINTS: [(u32, &str); 8] = [
    (1, "355e54217d5528f5a758cbd8d977b6f081629dcafba8937cb7b2fecf803f481d"),
    (40, "d350018335eade8423564efaca9a79135749fb7982093717cfb259fb9ac125dc"),
    (60, "eb2d0b5de48e1b02e19259e9df5673872a8dfe4351f181d603cb5927f090c2ed"),
    (80, "232e7ec241478092a3ad2b9d649d19952ab0ee605e5edb1d91db3fe30b6a8221"),
    (120, "1735f5cb2a918a268a5af7f38a0cdef60209828283ae6f1f9ee436354e5b545a"),
    (140, "5d29dc82c6503883b15db265ce1a291b4d9dd5989e4bfe5a0d92e2b4fd28268f"),
    (150, "d89141eedfc229907a102a9d31734e6dc2df996216c563e14c856e36dd316c36"),
    (175, "cda007ebfa3f97e2d557b92cae4c3efaad557f5c3d15f28381994b1c767f5026"),
];

/// The checkpoints of a network, ascending: testnet's and mainnet's; none on regtest.
fn checkpoints(network: Network) -> Vec<(u32, [u8; 32])> {
    let list: &[(u32, &str)] = match network {
        Network::Testnet => &TESTNET_CHECKPOINTS,
        Network::Mainnet => &MAINNET_CHECKPOINTS,
        Network::Regtest => &[],
    };
    list.iter()
        .map(|(h, id)| {
            let mut out = [0u8; 32];
            for (i, b) in out.iter_mut().enumerate() {
                *b = u8::from_str_radix(&id[2 * i..2 * i + 2], 16).expect("checkpoint id is hex");
            }
            (*h, out)
        })
        .collect()
}

/// The release's assumevalid anchor (Bitcoin Core style): the highest checkpoint, below which a syncing node need not
/// re-verify every share. Mainnet only; testnet and regtest keep full verification from genesis.
fn assume_valid(network: Network) -> Option<(u32, [u8; 32])> {
    match network {
        Network::Mainnet => checkpoints(network).last().copied(),
        Network::Testnet | Network::Regtest => None,
    }
}

/// The regtest network parameters (tests and local runs).
pub fn regtest() -> NetworkParams {
    Network::Regtest.params().expect("regtest parameters are built in")
}

/// Builds the chain state from the genesis block.
pub fn genesis_state(params: &NetworkParams) -> Result<ChainState, String> {
    ChainState::from_genesis(params.chain.clone(), params.genesis.clone()).map_err(|e| e.to_string())
}

/// Keeps `Arc` in scope for callers that build data trees.
pub type SharedDataset = Arc<nb_pow::neuralhash::Dataset>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_are_ascending_above_genesis() {
        for net in [Network::Testnet, Network::Mainnet] {
            let c = checkpoints(net);
            assert!(!c.is_empty());
            assert!(c.windows(2).all(|w| w[0].0 < w[1].0), "ascending");
            assert!(c.iter().all(|c| c.0 > 0 && c.1 != [0; 32]), "above the genesis block, real ids");
        }
        let t = checkpoints(Network::Testnet);
        assert_eq!(t.iter().map(|c| c.0).collect::<Vec<_>>(), vec![40, 100, 140]);
        let hex: String = t[2].1.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, TESTNET_CHECKPOINTS[2].1, "the id bytes are the hex as printed by getblockhash");
        assert!(checkpoints(Network::Regtest).is_empty());
    }

    // Mainnet carries the launched chain's checkpoints (1/40/60/80/120/140/150/175) and uses the highest as the
    // assumevalid anchor; testnet and regtest keep no assumevalid. The checkpoint ids round-trip to the hashes
    // getblockhash prints.
    #[test]
    fn mainnet_checkpoints_and_assume_valid() {
        let cp = checkpoints(Network::Mainnet);
        assert_eq!(cp.iter().map(|c| c.0).collect::<Vec<_>>(), vec![1, 40, 60, 80, 120, 140, 150, 175]);
        assert_eq!(hex(&cp[0].1), "355e54217d5528f5a758cbd8d977b6f081629dcafba8937cb7b2fecf803f481d");
        assert_eq!(hex(&cp[3].1), "232e7ec241478092a3ad2b9d649d19952ab0ee605e5edb1d91db3fe30b6a8221");
        assert_eq!(hex(&cp[5].1), "5d29dc82c6503883b15db265ce1a291b4d9dd5989e4bfe5a0d92e2b4fd28268f");
        assert_eq!(hex(&cp[7].1), "cda007ebfa3f97e2d557b92cae4c3efaad557f5c3d15f28381994b1c767f5026");
        assert_eq!(assume_valid(Network::Mainnet), cp.last().copied());
        assert_eq!(assume_valid(Network::Mainnet).map(|c| c.0), Some(175));
        assert_eq!(assume_valid(Network::Testnet), None);
        assert_eq!(assume_valid(Network::Regtest), None);
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    // The genesis layout on every network.
    #[test]
    fn genesis_blocks() {
        for n in [Network::Mainnet, Network::Testnet, Network::Regtest] {
            let g = n.genesis();
            assert_eq!(g, n.genesis());
            assert_eq!((g.header.version, g.header.parent, g.header.lane, g.header.nonce), (1, [0; 32], 0, 0));
            assert!(g.body_ok() && g.shares.is_empty() && g.txs.len() == 1);
            assert_eq!(g.txs[0].inputs[0].witness, LAUNCH_MESSAGE.as_bytes());
        }
        assert_ne!(Network::Mainnet.genesis().id(), Network::Testnet.genesis().id());
        assert_ne!(Network::Mainnet.magic(), Network::Regtest.magic());
    }

    // The anchor of mainnet is 2^244 = 2^256 / 4096, testnet's 2^248.
    #[test]
    fn anchor_targets() {
        let t = nb_block::Target::from_bits(MAINNET_ANCHOR_BITS).unwrap();
        let mut want = [0u8; 32];
        want[30] = 0x10; // bit 244 = byte 30, bit 4
        assert_eq!(t.0, want);
        let t = nb_block::Target::from_bits(TESTNET_ANCHOR_BITS).unwrap();
        let mut want = [0u8; 32];
        want[31] = 0x01; // bit 248
        assert_eq!(t.0, want);
    }

    // The test-run warm-up override reads `<lane file>:<last height>`; malformed values and wrong files are refused.
    #[test]
    fn the_warmup_override_reads_a_lane_file_and_a_height() {
        let profile = Profile::parse(nb_chain::demo::PROFILE_R).unwrap();
        let ds = nb_pow::neuralhash::Dataset::test(&profile, 3);
        let dir = std::env::temp_dir().join(format!("nb-warmup-override-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("w.lane");
        std::fs::write(&file, ds.to_file()).unwrap();
        let (got, until) =
            parse_warmup_override(&format!("{}:8", file.display()), profile.context(), profile.vocab()).unwrap();
        assert_eq!((got.id(), until), (ds.id(), 8));
        assert!(
            parse_warmup_override(&file.display().to_string(), profile.context(), profile.vocab()).is_err(),
            "no height"
        );
        assert!(parse_warmup_override(&format!("{}:x", file.display()), profile.context(), profile.vocab()).is_err());
        assert!(
            parse_warmup_override(&format!("{}:8", dir.join("missing").display()), profile.context(), profile.vocab())
                .is_err()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A pinned lane file is found by its hash among other files; a missing or changed file is refused.
    #[test]
    fn lane_files_are_found_by_their_pinned_hash() {
        let profile = Profile::parse(PROFILE_S6).unwrap();
        let ds = nb_pow::neuralhash::Dataset::test(&profile, 3);
        let dir = std::env::temp_dir().join(format!("nb-lanes-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let other = nb_pow::neuralhash::Dataset::test(&profile, 2);
        std::fs::write(dir.join("a-other.lane"), other.to_file()).unwrap();
        std::fs::write(dir.join("notes.txt"), b"not a lane file").unwrap();
        std::fs::write(dir.join("b-root.lane"), ds.to_file()).unwrap();
        let found = load_pinned(&dir, &ds.id(), PROFILE_CONTEXT, PROFILE_VOCAB).unwrap();
        assert_eq!(found.id(), ds.id());
        assert_eq!(profile.vocab(), PROFILE_VOCAB, "the pinned lane files are checked against the profiles' V");
        assert!(load_pinned(&dir, &[7u8; 32], PROFILE_CONTEXT, PROFILE_VOCAB).is_err());
        assert!(Network::Testnet.chain_params_from(None).is_err());
        assert!(Network::Testnet.chain_params_from(Some(&dir)).is_err(), "the pinned testnet file is not here");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // Regtest starts; mainnet and testnet refuse until their data tree is pinned.
    #[test]
    fn regtest_starts_and_mainnet_waits_for_its_data() {
        let p = regtest();
        let s = genesis_state(&p).unwrap();
        assert_eq!((s.height(), s.chain_id), (0, p.chain_id()));
        assert_eq!((p.p2p_port, p.work_port, p.rpc_port, p.address_prefix), (27350, 27351, 27352, "rneu"));
        assert!(Network::Mainnet.params().is_err());
        assert_eq!(Network::Mainnet.ports(), (7350, 7351, 7352));
        assert_eq!(Network::Mainnet.address_prefix(), "neu");
        assert_eq!(treasury_of(Network::Mainnet), (MAINNET_TREASURY_LOCK, LOCK_MLDSA65));
        assert_ne!(MAINNET_TREASURY_LOCK, TESTNET_TREASURY_LOCK);
        assert_ne!(TESTNET_TREASURY_LOCK, REGTEST_TREASURY_LOCK);
    }

    // The mainnet profiles parse, have the S6 and S24 sizes, and match each other's tensors.
    #[test]
    fn mainnet_profiles() {
        let ds = Arc::new(nb_pow::neuralhash::Dataset::test(&Profile::parse(PROFILE_S6).unwrap(), 1));
        let p = Network::mainnet_params_with(DataTree::uniform(ds, 7));
        let s6: usize = p.profile_base.tensors().iter().map(|t| t.len()).sum();
        assert_eq!(s6, 206_913_536);
        let s24 = &p.profiles_stacked[0];
        let n24: usize = s24.tensors().iter().map(|t| t.len()).sum();
        assert_eq!(s24.layers(), 24);
        assert_eq!(n24, 433_645_568);
        assert_eq!(p.profiles_stacked[7].lanes(), 128);
        let _ = hex(&p.profile_base.hash());
    }

    // Testnet's profiles parse with the P6 and P24 sizes, on the vocabulary and context of the lane files.
    #[test]
    fn testnet_profiles() {
        let p6 = Profile::parse(PROFILE_P6).unwrap();
        let n: usize = p6.tensors().iter().map(|t| t.len()).sum();
        assert_eq!((p6.layers(), p6.width(), p6.lanes(), n), (6, 512, 1, 84_582_400));
        assert_eq!((p6.vocab(), p6.context()), (PROFILE_VOCAB, PROFILE_CONTEXT));
        for (g, t) in PROFILES_P24.iter().enumerate() {
            let s = Profile::parse(t).unwrap();
            assert_eq!((s.layers(), s.width(), s.lanes(), s.vocab()), (24, 512, 1 << g, PROFILE_VOCAB));
        }
        let n24: usize = Profile::parse(PROFILES_P24[0]).unwrap().tensors().iter().map(|t| t.len()).sum();
        assert_eq!(n24, 141_325_312);
        assert!(2 * TESTNET_SHARE_RATIO[0] as usize <= nb_chain::block::MAX_SHARES_PER_BLOCK);
    }
}
