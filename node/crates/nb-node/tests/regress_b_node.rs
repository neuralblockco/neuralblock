//! Regression tests (set B): node-level tests for findings of the review, on regtest (profile R, no growth).
//! A test marked `#[ignore = "BUG: ..."]` states the behaviour the spec requires and fails on the current code.
//! The helpers are copies of tests/common (not shared, so that file stays as it is).

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use nb_chain::state::ChainState;
use nb_chain::{Block, ShareRecord, demo};
use nb_node::budget::TokenBucket;
use nb_node::evidence::Evidence;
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
    n.magic = [0xAB, 0xCD, 0xEF, 0x02];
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
    fn new(shares: usize) -> Builder {
        let network = test_network();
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

/// A replay device with a silent fault on its main path: every ticket is all-ones (above any target). Gradients are
/// the reference's. One kernel path, never taken out of service here.
#[derive(Default)]
struct FaultyDevice {
    mismatches: AtomicUsize,
}

impl Evaluator for FaultyDevice {
    fn tickets(
        &self,
        _state: &State,
        _weights_id: &[u8; 32],
        items: &[Item],
        _bind: Bind,
    ) -> Result<Vec<Outcome>, EvalError> {
        Ok(items.iter().map(|_| Outcome { ticket: [0xFF; 32], hmax: 0 }).collect())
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
        Reference.add_to_sum(state, weights_id, items, sign, bind, sum)
    }

    fn report_mismatch(&self, _why: &str) {
        self.mismatches.fetch_add(1, Ordering::SeqCst);
    }
}

// Hard rule 2 (nothing is refused on a device result alone) and the node rules (evidence that does not check out
// bans its sender): a full node checks kind-2 evidence with `ticket_checked`, which runs on the device and is not
// confirmed. A faulty device makes the node accept a peer's false evidence against a valid tip and cut it.
#[test]
fn false_evidence_does_not_cut_a_valid_block_on_a_faulty_device() {
    let dir = temp_dir("regress-b-evidence-device");
    let mut network = test_network();
    let device = Arc::new(FaultyDevice::default());
    network.chain.evaluator = Some(device.clone());
    let node = open_with(&dir, network, false);
    let mut b = Builder::new(0);
    for _ in 0..3 {
        let block = b.next();
        node.accept_block(block).expect("valid block");
    }
    let (tip, height) = (node.tip_id(), node.height());
    assert_eq!(height, 3);
    // A peer claims that the tip's own attempt fails. The reference passes it: the claim is false.
    let keep_peer = node.handle_evidence(Evidence::Proof { block: tip }, Some(7));
    assert_eq!((node.height(), node.tip_id()), (height, tip), "a valid tip was cut on the device's word");
    assert!(!keep_peer, "the sender of false evidence is banned");
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

// the consensus rules and the node rules: "An attempt counts once, against the first peer that sent it; cached
// verdicts ... are not charged" and "A block takes one token for its own attempt and one per listed share not already
// verified". `accept_block_from` charges `1 + shares.len()` whatever was verified at relay time, so a peer that relays
// a round's shares and then the block listing them pays for those shares twice.
#[test]
fn a_block_is_not_charged_for_shares_already_verified() {
    let dir = temp_dir("regress-b-budget-cached");
    let node = open_with(&dir, test_network(), true);
    let mut b = Builder::new(3);
    for _ in 0..2 {
        node.accept_block(b.next()).expect("valid block");
    }
    // The records of the round the next block lists: share headers whose parent is block 1 (the tip's parent).
    let parent = node.block_at(1).expect("block 1").id();
    let records = b.state.valid_shares(b.pending.clone());
    assert_eq!(records.len(), 3);
    assert_eq!(node.accept_peer_shares(parent, &records, None, None).expect("valid records"), 3);
    let block = b.next();
    assert_eq!(block.shares.len(), 3);
    // Ten tokens per 600 s: a block whose three shares are cached costs one token, so nine stay (the refill during the
    // test, one token per 60 s, can only add).
    let mut bucket = TokenBucket::per_window(NonZeroU32::new(10).unwrap(), Duration::from_secs(600), Instant::now());
    let outcome = node.accept_block_from(block, Some(&mut bucket)).expect("valid block");
    assert!(matches!(outcome, BlockOutcome::Connected { height: 3 }), "{outcome:?}");
    let mut left = 0;
    while left < 20 && bucket.take_at(Instant::now()).is_ok() {
        left += 1;
    }
    assert!(left >= 9, "the block cost {} tokens for one unseen attempt", 10 - left);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}
