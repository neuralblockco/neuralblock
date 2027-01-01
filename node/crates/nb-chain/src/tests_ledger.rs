//! A ledger node's chain rules (the node rules): weights-only states that follow a full node's chain through the
//! coded updates and fetched bound-sum chunks, checked against the commitments; a bad update or an unavailable chunk
//! is reported as such; a ledger snapshot reads back with its weights checked against tag 1.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nb_pow::neuralhash::bind::BoundSum;

use crate::block::{Block, ShareRecord};
use crate::demo;
use crate::ledger::{BindRef, LedgerSource, decode_streams, lane_stream, parse_commitment};
use crate::model::ProofError;
use crate::state::{ChainError, ChainState};

const T0: u64 = 1_900_000_000;

/// Serves what a full node's peers would: the lane streams of each update by its tag-1 root, and bound-sum chunks.
#[derive(Default)]
struct Mock {
    streams: Mutex<HashMap<[u8; 32], Vec<Vec<u8>>>>,
    sums: Mutex<HashMap<[u8; 32], Arc<BoundSum>>>,
    rejected: Mutex<Vec<[u8; 32]>>,
    chunks: AtomicUsize,
    /// Serve no chunk (a ledger node without peers).
    silent: std::sync::atomic::AtomicBool,
    /// Initial sync: heights up to this one are below the sync point (0: none).
    sync_upto: std::sync::atomic::AtomicU32,
}

impl LedgerSource for Mock {
    fn bind_chunk(&self, root: &[u8; 32], leaves: u64, c: u64) -> Option<Vec<u8>> {
        if self.silent.load(Ordering::Relaxed) {
            return None;
        }
        let sums = self.sums.lock().unwrap();
        let s = sums.get(root)?;
        assert_eq!(s.leaves(), leaves, "the chunk count follows the profile the sum was computed on");
        self.chunks.fetch_add(1, Ordering::Relaxed);
        s.chunk_bytes(c)
    }
    fn update_streams(&self, _b: &[u8; 32], _h: u32, to: &[u8; 32], lanes: usize) -> Option<Vec<Vec<u8>>> {
        let s = self.streams.lock().unwrap().get(to).cloned()?;
        assert_eq!(s.len(), lanes);
        Some(s)
    }
    fn reject_update(&self, to: &[u8; 32]) {
        self.rejected.lock().unwrap().push(*to);
    }
    fn assumed(&self, height: u32) -> bool {
        height <= self.sync_upto.load(Ordering::Relaxed)
    }
}

/// A full chain of `n` blocks (proof of work checked, `shares` extra shares per round), with what its peers would
/// serve recorded in `mock`.
fn full_chain(n: usize, shares: usize, mock: &Mock) -> (ChainState, Vec<Block>) {
    let mut s = demo::regtest_state(demo::regtest_params_no_growth(T0));
    let mut pending: Vec<ShareRecord> = Vec::new();
    let mut blocks = Vec::new();
    record(&s, mock);
    for _ in 0..n {
        let list = s.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&s, 0, vec![], list, 600, shares);
        s.connect_block(&b).expect("connect");
        record(&s, mock);
        pending = extra;
        blocks.push(b);
    }
    (s, blocks)
}

fn record(s: &ChainState, mock: &Mock) {
    let st = s.tip_state();
    if !Arc::ptr_eq(&st.stepped, &st.model) {
        let lanes = st.model.profile().lanes().max(1);
        let streams = (0..lanes).map(|l| lane_stream(&st.model, &st.stepped, l)).collect();
        mock.streams.lock().unwrap().insert(st.next_root, streams);
    }
    for b in [&st.bsum, &st.bsum_next] {
        if b.leaves() > 0 {
            mock.sums.lock().unwrap().insert(b.root(), b.clone());
        }
    }
}

fn ledger_state(mock: Arc<Mock>) -> ChainState {
    let mut p = demo::regtest_params_no_growth(T0);
    p.ledger = Some(mock);
    demo::regtest_state(p)
}

#[test]
fn a_ledger_node_follows_the_full_chain() {
    let mock = Arc::new(Mock::default());
    let (full, blocks) = full_chain(6, 3, &mock);
    let mut l = ledger_state(mock.clone());
    assert!(l.tip_state().model.is_weights_only());
    for b in &blocks {
        l.connect_block(b).expect("the ledger node accepts every block of the full chain");
    }
    let (a, b) = (l.tip_state(), full.tip_state());
    assert_eq!(a.model.weights_root(), b.model.weights_root());
    assert_eq!(a.model.weights_id(), b.model.weights_id(), "same W16, GEXP and res_e: the same attempts");
    assert_eq!((a.next_root, a.bind_next, a.bind), (b.next_root, b.bind_next, b.bind));
    assert_eq!(a.steps, b.steps);
    assert!(a.next_pending, "the tip lists shares: its update is fetched when a child arrives");
    assert!(mock.chunks.load(Ordering::Relaxed) > 0, "winning attempts on a non-empty sum fetched chunks");
    assert_eq!(l.chain_work(), full.chain_work());
    assert!(mock.rejected.lock().unwrap().is_empty());
    // The commitments a ledger node reads are the ones the full node computed.
    let w = &blocks[5].txs[0].inputs[0].witness;
    assert_eq!(parse_commitment(w, 6, true).map(|(t1, t2, _)| (t1, t2)), Some((b.next_root, b.bind_next.root)));
}

#[test]
fn a_bad_update_or_a_missing_chunk_is_not_a_verdict() {
    let mock = Arc::new(Mock::default());
    let (_, blocks) = full_chain(5, 3, &mock);
    // Corrupt the update that leads to M(4) (listed by block 3): flip one coded byte of its stream.
    let mut l = ledger_state(mock.clone());
    for b in &blocks[..3] {
        l.connect_block(b).unwrap();
    }
    let to = l.tip_state().next_root;
    let good = mock.streams.lock().unwrap().get(&to).cloned().unwrap();
    let mut bad = good.clone();
    let last = bad[0].len() - 1;
    bad[0][last] ^= 0x55;
    mock.streams.lock().unwrap().insert(to, bad);
    assert!(matches!(l.connect_block(&blocks[3]), Err(ChainError::Proof(ProofError::Unavailable(_)))));
    assert_eq!(mock.rejected.lock().unwrap().as_slice(), &[to]);
    assert_eq!(l.height(), 3, "nothing connected");
    // The right data later: the block connects.
    mock.streams.lock().unwrap().insert(to, good);
    l.connect_block(&blocks[3]).unwrap();
    // No chunk to be had: the winning attempt cannot be checked yet.
    mock.silent.store(true, Ordering::Relaxed);
    assert!(l.tip_state().bind.leaves > 0);
    assert!(matches!(l.connect_block(&blocks[4]), Err(ChainError::Proof(ProofError::Unavailable(_)))));
    mock.silent.store(false, Ordering::Relaxed);
    l.connect_block(&blocks[4]).unwrap();
}

#[test]
fn a_ledger_node_rejects_a_wrong_carried_tag() {
    let mock = Arc::new(Mock::default());
    let (_, blocks) = full_chain(4, 2, &mock);
    let mut l = ledger_state(mock.clone());
    for b in &blocks[..3] {
        l.connect_block(b).unwrap();
    }
    // A share-less block must carry its parent's tag 2 (and tag 1): a ledger node checks that without any replay.
    let st = l.tip_state();
    assert_ne!(st.bind_next, BindRef::EMPTY);
    let mut forged = blocks[3].clone();
    forged.shares.clear();
    let w = &mut forged.txs[0].inputs[0].witness;
    let tag2_at = 8 + 32 + 2 + 2 + 32 + 2;
    w[tag2_at] ^= 1;
    forged.seal();
    assert!(l.connect_block(&forged).is_err(), "a share-less block must carry its parent's tag 2");
}

#[test]
fn ledger_snapshot_start() {
    let mock = Arc::new(Mock::default());
    let (full, blocks) = full_chain(24, 2, &mock);
    let mut l = ledger_state(mock.clone());
    for b in &blocks {
        l.connect_block(b).unwrap();
    }
    assert!(l.at_checkpoint());
    let all: Vec<Block> = (0..=24).map(|h| full.block_at(h).clone()).collect();
    // The ledger node's own file.
    let mut bytes = Vec::new();
    l.write_snapshot(&mut bytes).unwrap();
    let r = ChainState::read_snapshot(l.params.clone(), all.clone(), &mut &bytes[..]).unwrap();
    assert_eq!(r.tip_state().model.weights_root(), l.tip_state().model.weights_root());
    assert!(r.tip_state().model.is_weights_only());
    // A full node's file: the momentum and the sums are dropped, the weights checked against tag 1.
    let mut fb = Vec::new();
    full.write_snapshot(&mut fb).unwrap();
    let r = ChainState::read_snapshot(l.params.clone(), all.clone(), &mut &fb[..]).unwrap();
    assert!(r.tip_state().model.is_weights_only());
    assert_eq!(r.tip_state().bind_next, full.tip_state().bind_next);
    assert_eq!(r.tip_state().model.weights_root(), full.tip_state().model.weights_root());
    // A full node refuses a weights-only file.
    assert!(ChainState::read_snapshot(full.params.clone(), all, &mut &bytes[..]).is_err());
}

#[test]
fn decoding_the_streams_gives_the_step() {
    let mock = Mock::default();
    let (full, _) = full_chain(4, 3, &mock);
    let st = full.tip_state();
    let streams: Vec<Vec<u8>> = vec![lane_stream(&st.model, &st.stepped, 0)];
    let u = decode_streams(&st.model, &streams).unwrap();
    let mut w = st.model.weights_only();
    w.apply_update(&u, st.steps, st.stepped.res_e()).unwrap();
    assert_eq!(w.weights_root(), st.next_root);
    // A stream with a chunk out of order is refused.
    let mut bad = streams.clone();
    bad[0][5] ^= 1;
    assert!(decode_streams(&st.model, &bad).is_none());
}

// Initial sync (the node rules): a ledger node with no chunks and no updates for old blocks connects blocks 1-14
// below the sync point, keeping the history tree and the commitments; the next block waits for the sync weights; the
// weights of M(14) are refused when they do not match tag 1 of block 13 and installed when they do (through the sync
// encoding); blocks 15-20 are then checked fully and the node ends on the full node's weights and history.
#[test]
fn a_ledger_node_joins_at_a_sync_point() {
    let mock = Arc::new(Mock::default());
    let mut full = demo::regtest_state(demo::regtest_params_no_growth(T0));
    let (mut pending, mut blocks, mut sync_weights) = (Vec::new(), Vec::new(), None);
    for h in 1..=20u32 {
        let list = full.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&full, 0, vec![], list, 600, 3);
        full.connect_block(&b).expect("connect");
        if h >= 14 {
            record(&full, &mock); // a full node serves only what it holds near its tip
        }
        if h == 14 {
            sync_weights = Some(crate::ledger::encode_weights(&full.tip_state().model.weights_only()));
        }
        pending = extra;
        blocks.push(b);
    }
    let mut l = ledger_state(mock.clone());
    mock.sync_upto.store(14, Ordering::Relaxed);
    for b in &blocks[..14] {
        l.connect_block(b).expect("connected below the sync point without chunks or updates");
    }
    assert!(l.tip_state().assumed);
    assert_eq!(mock.chunks.load(Ordering::Relaxed), 0, "no chunk was needed below the sync point");
    mock.sync_upto.store(0, Ordering::Relaxed);
    assert!(
        matches!(l.connect_block(&blocks[14]), Err(ChainError::Proof(ProofError::Unavailable(_)))),
        "the next block waits for the sync weights"
    );
    let profile = l.tip_state().model.profile().clone();
    let good = crate::ledger::decode_weights(&profile, sync_weights.as_ref().unwrap()).expect("decodes");
    let mut bad = good.clone();
    bad.set_res_e(bad.res_e() + 1);
    assert!(l.install_sync_weights(bad).is_err(), "weights that do not match tag 1 are refused");
    let installed_root = good.weights_root();
    l.install_sync_weights(good).expect("installed");
    l.connect_block(&blocks[14]).expect("first checked child");
    let (anchor, _) = l.states_at(14).expect("resolve a sibling's parent");
    assert!(!anchor.assumed);
    assert_eq!(anchor.model.weights_root(), installed_root);
    l.disconnect_tip().expect("disconnect back to the installed point");
    assert!(!l.tip_state().assumed);
    assert_eq!(l.tip_state().model.weights_root(), installed_root);
    for b in &blocks[14..] {
        l.connect_block(b).expect("checked fully after the sync point");
    }
    let (a, f) = (l.tip_state(), full.tip_state());
    assert!(!a.assumed);
    assert_eq!(a.model.weights_root(), f.model.weights_root());
    assert_eq!(a.history, f.history);
    assert!(mock.chunks.load(Ordering::Relaxed) > 0, "blocks after the sync point fetched chunks");
}

#[test]
fn streamed_weights_are_exact_and_require_eof() {
    use crate::ledger::{encode_weights, read_weights, weights_len};
    let state = ledger_state(Arc::new(Mock::default()));
    let tip = state.tip_state();
    let model = &tip.model;
    let bytes = encode_weights(model);
    assert_eq!(weights_len(model.profile()), bytes.len());
    for split in [1, 5, bytes.len() / 2, bytes.len() - 1] {
        use std::io::Read;
        let decoded = read_weights(model.profile(), bytes[..split].chain(&bytes[split..])).unwrap();
        assert_eq!(decoded.weights_id(), model.weights_id());
        assert_eq!(decoded.weights_root(), model.weights_root());
        assert_eq!(encode_weights(&decoded), bytes);
    }
    assert!(read_weights(model.profile(), &bytes[..bytes.len() - 1]).is_none());
    assert!(read_weights(model.profile(), [bytes, vec![0]].concat().as_slice()).is_none());
}

#[test]
fn ledger_matches_full_through_stack_and_lane_split() {
    let mock = Arc::new(Mock::default());
    let mut full = demo::regtest_state(demo::regtest_params(T0));
    let mut params = demo::regtest_params(T0);
    params.ledger = Some(mock.clone());
    let mut ledger = demo::regtest_state(params);
    // This test isolates profile changes. Ticket replay is covered separately.
    full.verify_pow = false;
    ledger.verify_pow = false;
    let mut pending = vec![];
    let mut lane = 0;
    for _ in 0..60 {
        lane = (lane + 1) % full.tip_state().lanes() as u8;
        let list = full.valid_shares(pending);
        let (block, extra) = demo::mine(&full, lane, vec![], list, 600, 3);
        full.connect_block(&block).unwrap();
        record(&full, &mock);
        ledger.connect_block(&block).unwrap();
        let a = full.tip_state();
        let b = ledger.tip_state();
        assert_eq!(a.weights_id, b.weights_id, "height {}", full.height());
        assert_eq!(a.model.weights_root(), b.model.weights_root());
        assert_eq!(a.lanes(), b.lanes());
        if a.lanes() > 1 {
            return;
        }
        pending = extra;
    }
    panic!("expected a lane split");
}
