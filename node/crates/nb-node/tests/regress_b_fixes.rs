//! Regression tests (set B, fixes): node-level tests of the fixes. Helpers are copies of tests/common (that file stays
//! as it is). Regtest, profile R, no growth.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nb_block::Target;
use nb_chain::state::ChainState;
use nb_chain::{Block, ShareRecord, demo};
use nb_node::params::NetworkParams;
use nb_node::{BlockOutcome, Node, NodeConfig};
use nb_pow::neuralhash::eval::{Bind, EvalError, Evaluator, Item, Outcome, Reference};
use nb_pow::neuralhash::{GradSum, State};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("nb-node-{tag}-{}-{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&p);
    p
}

/// The regtest network without growth, with a test magic and port 0 everywhere.
fn test_network() -> NetworkParams {
    let mut n = nb_node::regtest();
    n.chain = demo::regtest_params_no_growth(n.chain.genesis_time);
    n.magic = [0xAB, 0xCD, 0xEF, 0x03];
    n.p2p_port = 0;
    n.work_port = 0;
    n.rpc_port = 0;
    n
}

fn open_with(dir: &Path, network: NetworkParams, pow: bool) -> Node {
    Node::open(NodeConfig { network, data_dir: dir.to_path_buf(), verify_pow: pow, ledger: false }).expect("node")
}

/// A local chain that makes blocks (no evaluator: the C reference).
struct Builder {
    state: ChainState,
    pending: Vec<ShareRecord>,
    shares: usize,
}

impl Builder {
    fn with(network: &NetworkParams, shares: usize) -> Builder {
        let mut state = ChainState::from_genesis(network.chain.clone(), network.genesis.clone()).expect("genesis");
        state.verify_pow = false;
        Builder { state, pending: Vec::new(), shares }
    }

    fn next(&mut self) -> Block {
        let shares = self.state.valid_shares(self.pending.clone());
        let (b, extra) = demo::mine(&self.state, 0, Vec::new(), shares, 600, self.shares);
        self.state.connect_block(&b).expect("connect");
        self.pending = extra;
        b
    }
}

fn wait_for<F: Fn() -> bool>(f: F, seconds: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < deadline {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    f()
}

// the node rules (unseen deferral): a block with more than U unseen shares waits while a competing block of the
// same parent with fewer is being verified, and goes on once that check ends.
#[test]
fn a_block_with_many_unseen_shares_waits_for_a_lighter_competitor() {
    let dir = temp_dir("regress-b-defer");
    let node = open_with(&dir, test_network(), false);
    let parent = [5u8; 32];
    let light = node.replay_turn(parent, 10, false).expect("a light block registers");
    let n2 = node.clone();
    let heavy = std::thread::spawn(move || {
        let t0 = Instant::now();
        let turn = n2.replay_turn(parent, 5_000, false);
        (turn.is_none(), t0.elapsed())
    });
    std::thread::sleep(Duration::from_millis(500));
    drop(light);
    let (none, waited) = heavy.join().unwrap();
    assert!(none, "a heavy block holds no light turn");
    assert!(waited >= Duration::from_millis(400), "the heavy block went ahead after {waited:?}");
    assert!(waited < Duration::from_secs(60), "the heavy block waited {waited:?} after the light one ended");
    // Another parent is not held back.
    let t0 = Instant::now();
    let _held = node.replay_turn(parent, 10, false).expect("light");
    assert!(node.replay_turn([6u8; 32], 5_000, false).is_none());
    assert!(t0.elapsed() < Duration::from_secs(5));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// the node rules (`getreplaystats`): records replayed at relay time are cached, so a block that lists them
// counts no unseen share, and the statistics say so.
#[test]
fn a_block_of_cached_shares_counts_no_unseen_share() {
    let dir = temp_dir("regress-b-cache");
    let network = test_network();
    let node = open_with(&dir, network.clone(), true);
    let mut b = Builder::with(&network, 3);
    for _ in 0..2 {
        node.accept_block(b.next()).expect("valid block");
    }
    let parent = node.block_at(1).expect("block 1").id();
    let records = b.state.valid_shares(b.pending.clone());
    assert_eq!(records.len(), 3);
    assert_eq!(node.accept_peer_shares(parent, &records, None, None).expect("valid records"), 3);
    let block = b.next();
    assert_eq!(block.shares.len(), 3);
    assert!(matches!(node.accept_block(block.clone()), Ok(BlockOutcome::Connected { height: 3 })));
    let stats = node.replay_stats();
    let get = |k: &str| stats.get(k).and_then(nb_json::Value::as_i64).unwrap_or(-1);
    assert!(get("relayattempts") >= 3, "{stats:?}");
    // `recentunseen` and `cachehitpermille` sum the recent blocks, block 2 included (its 3 shares were never relayed):
    // this block's own entry, the newest, has no unseen share, and its 3 shares are the cache hits.
    let newest = stats.get("recent").and_then(nb_json::Value::as_array).and_then(|r| r.first()).expect("recent blocks");
    assert_eq!(newest.get("listed").and_then(nb_json::Value::as_i64), Some(3), "{stats:?}");
    assert_eq!(newest.get("unseen").and_then(nb_json::Value::as_i64), Some(0), "{stats:?}");
    assert_eq!(get("cachehits"), 3, "{stats:?}");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The test network with a target that about half of all tickets meet (as in tests/fraud_proofs.rs): a nonce whose
/// attempt fails is found in a few tries.
fn half_network() -> NetworkParams {
    let mut n = test_network();
    let bits = 0xE780_0000;
    n.chain.anchor_bits = bits;
    n.chain.pow_limit_bits = bits;
    n.genesis.header.bits = bits;
    n
}

/// The next block on `b`'s tip with a nonce whose winning attempt fails its target; `skip` failing nonces are passed
/// over (distinct forged blocks).
fn forged(b: &Builder, skip: usize) -> Block {
    let shares = b.state.valid_shares(b.pending.clone());
    let (mut x, _) = demo::mine(&b.state, 0, vec![], shares, 600, 0);
    let st = b.state.tip_state();
    let h = b.state.height() + 1;
    let target = Target::from_bits(x.header.bits).unwrap();
    let mut left = skip;
    loop {
        let ticket = b.state.params.ticket(&st, h, x.header.lane as usize, &x.header.attempt_key());
        if !target.admits(&ticket) {
            if left == 0 {
                return x;
            }
            left -= 1;
        }
        x.header.nonce += 1;
    }
}

// the node rules (H1 of the review): a block that fails its attempt does not make the node encode its weights; the
// bundle is encoded when a `getfraud` asks, at most one every 30 s, and an encoded bundle is served again at once.
#[test]
fn fraud_bundles_are_encoded_on_request_and_rate_limited() {
    let dir = temp_dir("regress-b-lazy-bundle");
    let network = half_network();
    let mut b = Builder::with(&network, 0);
    b.state.verify_pow = true;
    let blocks: Vec<Block> = (0..3).map(|_| b.next()).collect();
    let node = open_with(&dir, network, true);
    for blk in &blocks {
        assert!(matches!(node.accept_block(blk.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let (x1, x2) = (forged(&b, 0), forged(&b, 1));
    assert_ne!(x1.id(), x2.id());
    assert!(node.accept_block(x1.clone()).is_err());
    assert!(node.accept_block(x2.clone()).is_err());
    let ask = |id: [u8; 32]| {
        let mut p = id.to_vec();
        p.extend_from_slice(&0u32.to_le_bytes());
        node.serve_getfraud(&p)
    };
    assert!(ask(x1.id()).is_some(), "the first bundle is encoded when asked");
    assert!(ask(x2.id()).is_none(), "a second encoding within 30 s waits");
    assert!(ask(x1.id()).is_some(), "an encoded bundle is served again");
    assert!(ask([9u8; 32]).is_none(), "no bundle of a block that did not fail here");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A correct single-path device that is slow: `per_ticket` per attempt without gradients, `per_sum` per summed attempt.
struct SlowDevice {
    per_ticket: Duration,
    per_sum: Duration,
}

impl Evaluator for SlowDevice {
    fn tickets(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        std::thread::sleep(self.per_ticket * items.len() as u32);
        Reference.tickets(state, weights_id, items, bind)
    }

    fn add_to_sum(
        &self,
        state: &State,
        weights_id: &[u8; 32],
        items: &[Item],
        sign: i8,
        bind: Bind,
        sum: &mut GradSum,
    ) -> Result<Vec<Outcome>, EvalError> {
        std::thread::sleep(self.per_sum * items.len() as u32);
        Reference.add_to_sum(state, weights_id, items, sign, bind, sum)
    }
}

// The S6 testnet stall (review 3): a job was built under the node lock with one attempt per kept record and the replay
// of the whole list for its commitment, so with thousands of records the node stopped answering for half an hour and
// every submission met an expired job. A job is now made at once (the list's commitment is computed on its own thread,
// the job lists no share meanwhile), and a block is accepted while that computation runs.
#[test]
fn jobs_and_blocks_do_not_wait_for_a_long_share_list() {
    let dir = temp_dir("regress-b-template");
    let mut network = test_network();
    network.chain.share_ratio = [100, 50];
    let mut node_network = network.clone();
    node_network.chain.evaluator =
        Some(Arc::new(SlowDevice { per_ticket: Duration::from_millis(20), per_sum: Duration::from_millis(150) }));
    let node = open_with(&dir, node_network, true);
    let mut b = Builder::with(&network, 40);
    node.accept_block(b.next()).expect("block 1");
    // Block 2 lists no shares here (its builder lists none of block 1's round), so the node's checks stay short.
    let mut b2 = Builder::with(&network, 40);
    let blk1 = node.block_at(1).unwrap();
    b2.state.connect_block(&blk1).unwrap();
    let blk2 = {
        let (x, extra) = demo::mine(&b2.state, 0, Vec::new(), Vec::new(), 600, 40);
        b2.state.connect_block(&x).unwrap();
        b2.pending = extra;
        x
    };
    node.accept_block(blk2).expect("block 2");
    let parent = node.block_at(1).unwrap().id();
    let records = b2.state.valid_shares(b2.pending.clone());
    assert!(records.len() > 32, "{} records", records.len());
    let kept = node.accept_peer_shares(parent, &records, None, None).expect("valid records");
    assert_eq!(kept, records.len());
    // Old behaviour: 40 tickets (0.8 s) and 40 summed attempts (6 s) under the node lock. Now: at once.
    let t0 = Instant::now();
    node.make_job([7u8; 32], 0, nb_node::node::now()).expect("a job");
    assert!(t0.elapsed() < Duration::from_secs(3), "make_job took {:?}", t0.elapsed());
    // While the list's commitment is computed (about 6 s), the node answers: a block is accepted.
    let blk3 = b2.next();
    let t1 = Instant::now();
    assert!(matches!(node.accept_block(blk3), Ok(BlockOutcome::Connected { height: 3 })));
    assert!(t1.elapsed() < Duration::from_secs(60), "the block took {:?}", t1.elapsed());
    assert!(wait_for(|| node.height() == 3, 5));
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
