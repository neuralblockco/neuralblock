// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Tests of the work service: frame codecs and the model channel, mempool admission, the Merkle path of the coinbase,
//! templates, submissions and share bookkeeping, on regtest parameters (`nb_chain::demo`, profile R).

use crate::frames::{
    ANY_LANE, FrameOut, Hello, Job, MSG_JOB, MSG_MODEL_BEGIN, MSG_MODEL_CHUNK, MSG_MODEL_END, MSG_SHARE,
    ModelAssembler, ResultMsg, Submit, model_frames, parse_frame, share_frame,
};
use crate::mempool::{Mempool, MempoolError};
use crate::template::{
    MIN_STORED_SHARES, Work, branch_for_coinbase, coinbase_outputs, job_wait, max_stored_shares, merkle_root_of,
};
use nb_block::Target;
use nb_chain::ShareRecord;
use nb_chain::demo;
use nb_chain::params::COINBASE_MATURITY;
use nb_chain::params::{subsidy, treasury};
use nb_chain::state::{ChainState, OutPoint};
use nb_chain::tx::{LOCK_MLDSA65, MlDsa65Key, Transaction, TxIn, TxOut, h};

const T0: u64 = 1_900_000_000;

#[test]
fn the_coinbase_has_one_output_when_the_treasury_share_is_zero() {
    assert_eq!(coinbase_outputs(19, 0, [1; 32], [2; 32], LOCK_MLDSA65).len(), 1);
    let two = coinbase_outputs(15, 4, [1; 32], [2; 32], LOCK_MLDSA65);
    assert_eq!((two.len(), two[1].amount, two[1].lock_data), (2, 4, [2; 32]));
}

fn key(seed: u8) -> MlDsa65Key {
    MlDsa65Key::from_seed([seed; 32])
}

fn lock_of(sk: &MlDsa65Key) -> [u8; 32] {
    sk.lock_data()
}

fn new_state(pow: bool) -> ChainState {
    let mut s = demo::regtest_state(demo::regtest_params_no_growth(T0));
    s.verify_pow = pow;
    s
}

/// Connects one block whose miner output pays `lock`; returns that output.
fn block_paying(state: &mut ChainState, lock: [u8; 32]) -> OutPoint {
    let (mut b, _) = demo::mine(state, 0, vec![], vec![], 600, 0);
    b.txs[0].outputs[0].lock_data = lock;
    b.seal();
    state.connect_block(&b).expect("connect");
    OutPoint { txid: b.txs[0].txid(), index: 0 }
}

/// Connects `n` plain blocks.
fn plain_blocks(state: &mut ChainState, n: u32) {
    for _ in 0..n {
        let (b, _) = demo::mine(state, 0, vec![], vec![], 600, 0);
        state.connect_block(&b).expect("connect");
    }
}

/// A chain (target comparison off) where `sk` holds two mature coinbase outputs.
fn chain_with_two_outputs(sk: &MlDsa65Key) -> (ChainState, OutPoint, OutPoint) {
    let mut state = new_state(false);
    let a = block_paying(&mut state, lock_of(sk));
    let b = block_paying(&mut state, lock_of(sk));
    plain_blocks(&mut state, COINBASE_MATURITY);
    (state, a, b)
}

fn sign_single(sk: &MlDsa65Key, tx: &Transaction, chain_id: &[u8; 32], spent: &TxOut) -> Vec<u8> {
    sk.witness(&tx.sighash(chain_id, 0, spent), [0u8; 32])
}

/// A signed transaction spending `op` (locked to `sk`) into one output.
fn spend(state: &ChainState, op: OutPoint, sk: &MlDsa65Key, out_amount: u64) -> Transaction {
    let spent = state.utxo(&op).expect("utxo").as_txout();
    let mut tx = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: op.txid, prev_index: op.index, witness: Vec::new() }],
        outputs: vec![TxOut { amount: out_amount, lock_type: LOCK_MLDSA65, lock_data: lock_of(sk) }],
    };
    tx.inputs[0].witness = sign_single(sk, &tx, &state.chain_id, &spent);
    tx
}

fn leaf_of(bytes: &[u8]) -> [u8; 32] {
    h(b"leaf", &[blake3::hash(bytes).as_bytes()])
}

fn payload_of(frame: &[u8]) -> (u8, Vec<u8>) {
    match parse_frame(frame).unwrap() {
        FrameOut::Message { msg_type, payload, consumed } => {
            assert_eq!(consumed, frame.len());
            (msg_type, payload.to_vec())
        }
        FrameOut::Need(_) => panic!("incomplete frame"),
    }
}

// Every frame type decodes to what was encoded; partial input asks for more bytes; a bad type or length is an error.
#[test]
fn frames_roundtrip() {
    let hello = Hello { version: 2, name: "m".into(), lane: ANY_LANE };
    assert_eq!(Hello::decode(&hello.encode()).unwrap(), hello);
    let job = Job {
        id: 7,
        clean: true,
        version: 1,
        parent: [1; 32],
        time_start: 1 << 33,
        time_window: 3600,
        lane: 2,
        aflags: 3,
        bits: 0x2080_0000,
        target: [3; 32],
        share_target: [4; 32],
        coinbase_prefix: vec![5; 10],
        coinbase_suffix: vec![6; 20],
        extranonce_size: 16,
        branch: vec![[7; 32], [8; 32]],
        tx_count: 3,
        share_root: [9; 32],
        height: 42,
        expiry: 1 << 34,
        weights_id: [10; 32],
        dataset_id: [11; 32],
        bind_root: [12; 32],
    };
    let f = job.encode();
    let (t, p) = payload_of(&f);
    assert_eq!(t, MSG_JOB);
    assert_eq!(Job::decode(&p).unwrap(), job);
    assert!(Job::decode(&p[..p.len() - 1]).is_err());
    assert!(matches!(parse_frame(&f[..10]).unwrap(), FrameOut::Need(_)));
    let s = Submit { id: 7, extranonce: vec![1; 16], time: 5, nonce: u64::MAX };
    let (_, p) = payload_of(&s.encode());
    assert_eq!(Submit::decode(&p).unwrap(), s);
    let (t, p) = payload_of(&share_frame(&s));
    assert_eq!((t, Submit::decode(&p).unwrap()), (MSG_SHARE, s));
    let r = ResultMsg { accepted: true, code: 0 };
    assert_eq!(ResultMsg::decode(&payload_of(&r.encode()).1).unwrap(), r);
    let mut bad = crate::frame(MSG_JOB, &[]);
    bad[4] = 10;
    assert!(parse_frame(&bad).is_err());
    assert!(parse_frame(&[0, 0, 0, 0]).is_err());
    assert!(parse_frame(&((3u32 << 20).to_le_bytes())).is_err());
}

// The model channel carries the weights a job names; the miner's copy gives the same tickets; damage is detected.
#[test]
fn the_model_channel_rebuilds_the_weights() {
    let state = new_state(false);
    let st = state.tip_state();
    let frames = model_frames(&st.model);
    let mut asm = ModelAssembler::default();
    let mut got = None;
    for f in &frames {
        let (t, p) = payload_of(f);
        match t {
            MSG_MODEL_BEGIN => asm.begin(&p).unwrap(),
            MSG_MODEL_CHUNK => asm.chunk(&p).unwrap(),
            crate::frames::MSG_MODEL_ZCHUNK => asm.zchunk(&p).unwrap(),
            MSG_MODEL_END => got = Some(asm.end(&p).unwrap()),
            _ => unreachable!(),
        }
    }
    let (id, model) = got.unwrap();
    assert_eq!(id, st.weights_id);
    let ds = state.params.dataset(false, 1, 0, 1);
    assert_eq!(model.attempt(ds, &[5; 32], 0).ticket(), st.model.attempt(ds, &[5; 32], 0).ticket());
    // A damaged weight is caught at the end (the chunk's weights start after its id and 12 bytes of head); a missing
    // chunk too. A u_last value outside -1..=1 is refused at once (a damaged u_last inside the range shows when the
    // next coded update does not give its weights id, and the miner then asks for the whole model).
    // The chunks go compressed (work protocol 5): head (id, tensor, offset, count) then zstd of the byte planes.
    let unz = |p: &[u8]| -> (Vec<u8>, Vec<u8>) {
        let n = u32::from_le_bytes(p[40..44].try_into().unwrap()) as usize;
        (p[..44].to_vec(), zstd::bulk::decompress(&p[44..], 3 * n).unwrap())
    };
    let rez = |head: &[u8], planes: &[u8]| [head, &zstd::bulk::compress(planes, 1).unwrap()].concat();
    let (head, planes) = unz(&payload_of(&frames[1]).1);
    let n = planes.len() / 3;
    let rest = || frames[2..frames.len() - 1].iter().map(|f| payload_of(f).1).collect::<Vec<_>>();
    // A u_last outside -1..=1 is refused at once.
    let mut asm = ModelAssembler::default();
    asm.begin(&payload_of(&frames[0]).1).unwrap();
    let mut bad = planes.clone();
    bad[3 * n - 1] = 5;
    assert!(asm.zchunk(&rez(&head, &bad)).is_err(), "u_last out of range");
    // A damaged weight is caught at the end (the weights do not hash to the id).
    let mut asm = ModelAssembler::default();
    asm.begin(&payload_of(&frames[0]).1).unwrap();
    let mut bad = planes.clone();
    bad[0] ^= 1;
    asm.zchunk(&rez(&head, &bad)).unwrap();
    for p in rest() {
        asm.zchunk(&p).unwrap();
    }
    assert!(asm.end(&payload_of(frames.last().unwrap()).1).is_err());
    // A missing chunk too.
    let mut asm = ModelAssembler::default();
    asm.begin(&payload_of(&frames[0]).1).unwrap();
    assert!(asm.end(&payload_of(frames.last().unwrap()).1).is_err());
    // Hostile chunks are refused, never a panic or an allocation beyond the chunk's size: bytes that are not zstd,
    // planes shorter or longer than the count says, a count above CHUNK_VALUES (a decompression bomb is bounded by it),
    // a tensor or offset out of range, a chunk of another model.
    let mut asm = ModelAssembler::default();
    asm.begin(&payload_of(&frames[0]).1).unwrap();
    assert!(asm.zchunk(&[head.as_slice(), b"not zstd at all"].concat()).is_err());
    assert!(asm.zchunk(&rez(&head, &planes[..planes.len() - 3])).is_err(), "planes too short");
    assert!(asm.zchunk(&rez(&head, &[planes.as_slice(), &[0, 0, 0]].concat())).is_err(), "planes too long");
    let mut big = head.clone();
    big[40..44].copy_from_slice(&((crate::CHUNK_VALUES + 1) as u32).to_le_bytes());
    assert!(asm.zchunk(&rez(&big, &vec![0u8; 3 * (crate::CHUNK_VALUES + 1)])).is_err(), "count above the limit");
    let mut far = head.clone();
    far[32..36].copy_from_slice(&999u32.to_le_bytes());
    assert!(asm.zchunk(&rez(&far, &planes)).is_err(), "tensor out of range");
    let mut far = head.clone();
    far[36..40].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(asm.zchunk(&rez(&far, &planes)).is_err(), "offset out of range");
    let mut other = head.clone();
    other[0] ^= 1;
    assert!(asm.zchunk(&rez(&other, &planes)).is_err(), "a chunk of another model");
    assert!(asm.zchunk(&head[..20]).is_err(), "a cut head");
    // The plain chunk of the same values is still read (work protocol 4 frames on disk).
    let mut plain = head.clone();
    for k in 0..n {
        plain.extend_from_slice(&[planes[k], planes[n + k]]);
    }
    plain.extend_from_slice(&planes[2 * n..]);
    let mut asm = ModelAssembler::default();
    asm.begin(&payload_of(&frames[0]).1).unwrap();
    asm.chunk(&plain).unwrap();
    for p in rest() {
        asm.zchunk(&p).unwrap();
    }
    assert_eq!(asm.end(&payload_of(frames.last().unwrap()).1).unwrap().0, st.weights_id);
    // Compressed: smaller than the plain frames.
    let packed: usize = frames.iter().map(Vec::len).sum();
    let plain_size: usize = st.model.profile().tensors().iter().map(|t| 3 * t.len()).sum();
    assert!(packed < plain_size, "{packed} bytes of frames for {plain_size} bytes of values");
}

// A spend of a coinbase output that the next block cannot spend yet is left out of a template.
#[test]
fn a_spend_that_is_not_mature_is_left_out_of_a_template() {
    let sk = key(9);
    let mut long = new_state(false);
    let out = block_paying(&mut long, lock_of(&sk));
    plain_blocks(&mut long, COINBASE_MATURITY);
    let mut pool = Mempool::with_limit(10_000_000);
    let amount = long.utxo(&out).unwrap().amount;
    pool.accept(&long, &spend(&long, out, &sk, amount - 10_000)).expect("mature in the next block");
    assert_eq!(pool.candidates(&long, 1_000_000).len(), 1);
    let mut short = new_state(false);
    block_paying(&mut short, lock_of(&sk));
    plain_blocks(&mut short, COINBASE_MATURITY - 2);
    assert!(pool.candidates(&short, 1_000_000).is_empty());
}

// Each admission rule has its own error; the accepted transaction reports its fee.
#[test]
fn mempool_accept_and_reject() {
    let sk = key(9);
    let (state, out, _) = chain_with_two_outputs(&sk);
    let amount = state.utxo(&out).unwrap().amount;
    let mut pool = Mempool::with_limit(10_000_000);
    let mut bad = spend(&state, out, &sk, amount - 10_000);
    let n = bad.inputs[0].witness.len();
    bad.inputs[0].witness[n - 1] ^= 1;
    assert!(matches!(pool.accept(&state, &bad), Err(MempoolError::Witness { .. })));
    let mut over = spend(&state, out, &sk, amount);
    over.outputs[0].amount = amount + 1;
    let spent = state.utxo(&out).unwrap().as_txout();
    over.inputs[0].witness = sign_single(&sk, &over, &state.chain_id, &spent);
    assert_eq!(pool.accept(&state, &over), Err(MempoolError::Overspend));
    let tx_unknown = Transaction {
        version: 1,
        inputs: vec![TxIn { prev_txid: [7u8; 32], prev_index: 0, witness: vec![0u8; 96] }],
        outputs: vec![TxOut { amount: 1, lock_type: LOCK_MLDSA65, lock_data: lock_of(&sk) }],
    };
    assert!(matches!(pool.accept(&state, &tx_unknown), Err(MempoolError::UnknownInput(_))));
    let cb = demo::coinbase(5, &[0; 32], demo::MINER_LOCK, 1, &[]);
    assert_eq!(pool.accept(&state, &cb), Err(MempoolError::CoinbaseShaped));
    let tx = spend(&state, out, &sk, amount - 100_000_000);
    assert_eq!(pool.accept(&state, &tx).expect("accept"), 100_000_000);
    assert_eq!(pool.accept(&state, &tx), Err(MempoolError::Duplicate(tx.txid())));
    let conflict = spend(&state, out, &sk, amount - 200_000_000);
    assert!(matches!(pool.accept(&state, &conflict), Err(MempoolError::Conflict(_))));
}

// A miner folding its coinbase leaf with the branch must get the node's Merkle root for any transaction count.
#[test]
fn branch_matches_the_full_root_for_every_size() {
    for n in 1..40usize {
        let leaves: Vec<[u8; 32]> = (0..n).map(|i| leaf_of(&[i as u8, 7])).collect();
        let branch = branch_for_coinbase(&leaves[1..]);
        let mut acc = leaves[0];
        for s in &branch {
            acc = h(b"node", &[&acc, s]);
        }
        assert_eq!(acc, merkle_root_of(&leaves), "{n} leaves");
    }
}

// No job while the genesis is dated more than MAX_FUTURE ahead of the clock.
#[test]
fn no_job_before_the_start_of_the_chain() {
    let state = new_state(false);
    assert_eq!(job_wait(&state, T0 - 1_000), Some(400));
    assert_eq!(job_wait(&state, T0 - 600), None);
    let mut work = Work::new();
    assert!(work.make_job(&state, &Mempool::with_limit(1_000), [1; 32], 0, T0 - 1_000).is_err());
    assert!(work.make_job(&state, &Mempool::with_limit(1_000), [1; 32], 1, T0).is_err(), "lane 1 does not exist");
}

// The header a miner assembles from a job equals the header of the block the node rebuilds from the submission, and
// that block connects; it carries the mempool transaction and the coinbase commitment.
#[test]
fn template_submit_roundtrip_connects() {
    let sk = key(9);
    let (mut state, out, _) = chain_with_two_outputs(&sk);
    state.verify_pow = true;
    let mut pool = Mempool::with_limit(10_000_000);
    let amount = state.utxo(&out).unwrap().amount;
    pool.accept(&state, &spend(&state, out, &sk, amount - 50_000)).unwrap();
    let mut work = Work::new();
    let now = state.tip_time() + 600;
    let id = work.make_job(&state, &pool, [3; 32], 0, now).unwrap();
    let job = work.job(id).unwrap().job.clone();
    assert_eq!(job.weights_id, state.tip_state().weights_id);
    assert_eq!(job.tx_count, 2);
    let extranonce = vec![0xAB; job.extranonce_size as usize];
    // Mine: search the nonce until the ticket meets the job's target (the easiest target: almost always nonce 0).
    let target = Target(job.target);
    let st = state.tip_state();
    let ds = state.params.dataset(false, 1, 0, 1);
    let mut nonce = 0;
    while !target
        .admits(&st.model.attempt(ds, &job.header(&extranonce, job.time_start, nonce).attempt_key(), 0).ticket())
    {
        nonce += 1;
    }
    let header = job.header(&extranonce, job.time_start, nonce);
    let block = work.submit(id, &extranonce, job.time_start, nonce).unwrap();
    assert_eq!(block.header, header);
    state.check_header(&block.header, now).unwrap();
    state.connect_block(&block).expect("connects");
    let h = state.height();
    assert_eq!(
        state.utxo(&OutPoint { txid: block.txs[0].txid(), index: 0 }).unwrap().amount,
        subsidy(h) - treasury(h, subsidy(h)) + 50_000
    );
    // Bad shapes are refused before any check of the chain.
    assert!(work.submit(id, &extranonce[1..], job.time_start, 0).is_err());
    assert!(work.submit(id, &extranonce, job.time_start - 1, 0).is_err());
    assert!(work.submit(id, &extranonce, job.time_start + 3601, 0).is_err());
    assert!(work.submit(id + 1, &extranonce, job.time_start, 0).is_err());
}

// Shares reported on a job are checked (one attempt each), kept by parent, and listed by the next job in key order; a
// share above the share target is refused; the round is bounded.
#[test]
fn reported_shares_are_checked_kept_and_listed() {
    let mut p = demo::regtest_params_no_growth(T0);
    p.anchor_bits = 0xE780_0000; // 2^255: about half of all tickets
    p.pow_limit_bits = 0xE780_0000;
    p.share_ratio = [1, 1];
    let mut state = demo::regtest_state(p);
    let pool = Mempool::with_limit(1_000);
    let mut work = Work::new();
    // Block 1, then a job for block 2 whose shares block 3 will list.
    let (b1, _) = demo::mine(&state, 0, vec![], vec![], 600, 0);
    state.connect_block(&b1).unwrap();
    let now = state.tip_time() + 600;
    let id = work.make_job(&state, &pool, [3; 32], 0, now).unwrap();
    let job = work.job(id).unwrap().job.clone();
    let st = state.tip_state();
    let ex = vec![1; job.extranonce_size as usize];
    let (mut good, mut bad) = (Vec::new(), None);
    for nonce in 0..40u64 {
        let key = job.header(&ex, job.time_start, nonce).attempt_key();
        let ok = Target(job.share_target).admits(&state.params.ticket(&st, job.height, 0, &key));
        if ok {
            good.push(nonce);
        } else if bad.is_none() {
            bad = Some(nonce);
        }
    }
    assert!(good.len() >= 3 && bad.is_some());
    for &n in &good[..3] {
        let got = work.add_share(&state.params, id, &ex, job.time_start, n, true).unwrap();
        assert!(got.is_some_and(|(parent, _)| parent == state.tip_id()));
    }
    assert_eq!(work.add_share(&state.params, id, &ex, job.time_start, good[0], true).unwrap(), None, "duplicate");
    assert!(work.add_share(&state.params, id, &ex, job.time_start, bad.unwrap(), true).is_err());
    assert!(work.add_share(&state.params, id, &ex[1..], job.time_start, 0, false).is_err());
    // Block 2 from the job, then the next job lists two of the three shares (the cap).
    let mut nonce = 0;
    while !Target(job.target).admits(&state.params.ticket(
        &st,
        job.height,
        0,
        &job.header(&ex, job.time_start, nonce).attempt_key(),
    )) {
        nonce += 1;
    }
    let b2 = work.submit(id, &ex, job.time_start, nonce).unwrap();
    state.connect_block(&b2).unwrap();
    let id2 = work.make_job(&state, &pool, [3; 32], 0, state.tip_time() + 600).unwrap();
    let listed = &work.job(id2).unwrap().shares;
    assert_eq!(listed.len(), 2, "the cap MAX_LISTED = 2 x SHARE_RATIO = 2 applies");
    // The round of a parent is bounded.
    let cap = max_stored_shares(&state.params);
    assert_eq!(cap, 9.max(MIN_STORED_SHARES), "MAX_LISTED (8) plus an eighth, at least MIN_STORED_SHARES");
    for n in 0..(cap as u64 + 10) {
        let r = ShareRecord { lane: 0, time: n, nonce: n, commit: [0; 28], rflags: 3 };
        work.add_records(&state.params, [9; 32], &[r]);
    }
    assert_eq!(work.records(&[9; 32]).len(), cap);
}

// A job's bind root is the root kept with the tip's state (no hashing under the node lock): on a chain whose blocks list
// shares, so the bound sums are not empty, it equals the root computed afresh from the sum's entries, at every tip.
#[test]
fn a_jobs_bind_root_is_the_tip_bound_sum_root() {
    use nb_pow::neuralhash::bind::BoundSum;
    let mut state = new_state(false);
    let pool = Mempool::with_limit(1_000);
    let mut work = Work::new();
    let mut pending = Vec::new();
    let mut nonempty = 0;
    for _ in 0..6 {
        let shares = state.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&state, 0, vec![], shares, 600, 3);
        state.connect_block(&b).unwrap();
        pending = extra;
        let st = state.tip_state();
        let fresh = BoundSum::from_entries(st.bsum.leaves(), st.bsum.entries()).unwrap().root();
        assert_eq!(st.bind.root, fresh, "the kept root is the bound sum's root");
        assert_eq!(st.bind.leaves, st.bsum.leaves());
        let id = work.make_job(&state, &pool, [3; 32], 0, state.tip_time() + 600).unwrap();
        assert_eq!(work.job(id).unwrap().job.bind_root, fresh, "the job names that root");
        if st.bsum.leaves() > 0 {
            nonempty += 1;
        }
    }
    assert!(nonempty >= 2, "the chain had non-empty bound sums ({nonempty})");
}

// The root of a bound sum is computed once and kept: again, and on a clone, it is the same.
#[test]
fn a_bound_sum_keeps_its_root() {
    use nb_pow::neuralhash::GradSum;
    use nb_pow::neuralhash::bind::BoundSum;
    let state = new_state(true);
    let st = state.tip_state();
    let ds = state.params.dataset(false, 1, 0, 1);
    let mut sum = GradSum::new(st.model.profile());
    sum.add(&st.model.attempt(ds, &[5; 32], 0));
    let b = BoundSum::of_sum(st.model.profile(), &sum);
    let first = b.root();
    assert_ne!(first, [0; 32]);
    assert_eq!(b.root(), first);
    assert_eq!(b.clone().root(), first);
    assert_eq!(BoundSum::from_entries(b.leaves(), b.entries()).unwrap().root(), first);
    assert_eq!(BoundSum::empty().root(), [0; 32]);
}

// A transaction pays at least one base unit per byte; the fee of the wallet passes.
#[test]
fn mempool_refuses_a_fee_below_the_minimum() {
    let sk = key(9);
    let (state, out, _) = chain_with_two_outputs(&sk);
    let amount = state.utxo(&out).unwrap().amount;
    let mut pool = Mempool::with_limit(10_000_000);
    assert_eq!(pool.accept(&state, &spend(&state, out, &sk, amount)), Err(MempoolError::LowFee));
    assert_eq!(pool.accept(&state, &spend(&state, out, &sk, amount - 10)), Err(MempoolError::LowFee));
    assert_eq!(pool.accept(&state, &spend(&state, out, &sk, amount - 10_000)), Ok(10_000));
}

// An output below what its spend costs is not taken; the smallest amount that is taken passes.
#[test]
fn mempool_refuses_an_output_below_the_minimum() {
    let sk = key(9);
    let (state, out, _) = chain_with_two_outputs(&sk);
    let mut pool = Mempool::with_limit(10_000_000);
    let small = spend(&state, out, &sk, crate::mempool::MIN_OUTPUT - 1);
    assert_eq!(pool.accept(&state, &small), Err(MempoolError::SmallOutput));
    assert!(pool.accept(&state, &spend(&state, out, &sk, crate::mempool::MIN_OUTPUT)).is_ok());
}

// A full pool takes a transaction of a higher fee rate by evicting the lowest one, and refuses a lower one.
#[test]
fn a_full_mempool_evicts_the_lowest_fee_rate() {
    let sk = key(9);
    let (state, a, b) = chain_with_two_outputs(&sk);
    let (amount_a, amount_b) = (state.utxo(&a).unwrap().amount, state.utxo(&b).unwrap().amount);
    // An ML-DSA-65 spend is about 5,350 bytes: fees from 5,500 up pay at least one base unit per byte.
    let low = spend(&state, a, &sk, amount_a - 6_000);
    let size = low.encode().len();
    let mut pool = Mempool::with_limit(size + size / 2);
    pool.accept(&state, &low).expect("room for one");
    assert_eq!(pool.accept(&state, &spend(&state, b, &sk, amount_b - 5_500)), Err(MempoolError::Full));
    let high = spend(&state, b, &sk, amount_b - 50_000);
    assert_eq!(pool.accept(&state, &high), Ok(50_000));
    assert!(pool.tx(&low.txid()).is_none());
    assert!(pool.tx(&high.txid()).is_some());
    assert_eq!((pool.len(), pool.bytes()), (1, high.encode().len()));
    let again = spend(&state, a, &sk, amount_a - 100_000);
    assert_eq!(pool.accept(&state, &again), Ok(100_000));
}

// A confirmed block removes the pool transactions that spend its inputs and frees their index entries.
#[test]
fn a_confirmed_spend_removes_the_conflicting_pool_transaction() {
    let sk = key(9);
    let (state, a, b) = chain_with_two_outputs(&sk);
    let amount_a = state.utxo(&a).unwrap().amount;
    let mut pool = Mempool::with_limit(10_000_000);
    let pending = spend(&state, a, &sk, amount_a - 10_000);
    pool.accept(&state, &pending).expect("accept");
    pool.accept(&state, &spend(&state, b, &sk, state.utxo(&b).unwrap().amount - 10_000)).expect("accept");
    let confirmed = spend(&state, a, &sk, amount_a - 20_000);
    pool.remove_confirmed(&[confirmed]);
    assert!(pool.tx(&pending.txid()).is_none());
    assert_eq!(pool.len(), 1);
    assert_eq!(pool.accept(&state, &pending), Ok(10_000));
}

// 1.01 binding: the bound-sum frames rebuild the sum exactly (root checked); frames out of order, a damaged chunk or a
// missing chunk are refused; the empty sum sends no frame.
#[test]
fn bind_frames_rebuild_the_bound_sum() {
    use crate::frames::{BindAssembler, MSG_BIND_BEGIN, MSG_BIND_CHUNK, MSG_BIND_END, bind_frames};
    use nb_pow::neuralhash::GradSum;
    use nb_pow::neuralhash::bind::BoundSum;
    assert!(bind_frames(&BoundSum::empty()).is_empty());
    let state = new_state(true);
    let st = state.tip_state();
    let ds = state.params.dataset(false, 1, 0, 1);
    let mut sum = GradSum::new(st.model.profile());
    for k in 0..2u8 {
        sum.add(&st.model.attempt(ds, &[k; 32], 0));
    }
    let b = BoundSum::of_sum(st.model.profile(), &sum);
    let frames: Vec<(u8, Vec<u8>)> = bind_frames(&b).iter().map(|f| payload_of(f)).collect();
    assert_eq!(frames.first().map(|f| f.0), Some(MSG_BIND_BEGIN));
    assert_eq!(frames.last().map(|f| f.0), Some(MSG_BIND_END));
    let rebuild = |fs: &[(u8, Vec<u8>)]| -> Result<BoundSum, ()> {
        let mut asm = BindAssembler::default();
        let mut out = None;
        for (t, p) in fs {
            match *t {
                MSG_BIND_BEGIN => asm.begin(p).map_err(|_| ())?,
                MSG_BIND_CHUNK => asm.chunk(p).map_err(|_| ())?,
                MSG_BIND_END => out = Some(asm.end(p).map_err(|_| ())?.1),
                _ => return Err(()),
            }
        }
        out.ok_or(())
    };
    let got = rebuild(&frames).expect("the sum is rebuilt");
    assert_eq!((got.root(), got.leaves(), got.entries()), (b.root(), b.leaves(), b.entries()));
    let chunks: Vec<usize> = (0..frames.len()).filter(|&i| frames[i].0 == MSG_BIND_CHUNK).collect();
    // A damaged entry: the root check fails.
    let mut bad = frames.clone();
    let last = bad[chunks[0]].1.len() - 1;
    bad[chunks[0]].1[last] ^= 1;
    assert!(rebuild(&bad).is_err());
    // A missing chunk frame: incomplete.
    let mut missing = frames.clone();
    missing.remove(chunks[0]);
    assert!(rebuild(&missing).is_err());
    // Out of order (when there are several chunk frames).
    if chunks.len() >= 2 {
        let mut swapped = frames.clone();
        swapped.swap(chunks[0], chunks[1]);
        assert!(rebuild(&swapped).is_err());
    }
}

// The frames a node writes to a miner in one buffer are byte for byte the model frames followed by the bind frames,
// and the buffer is sized exactly (no reallocation of a 1 GB buffer at S6).
#[test]
fn model_and_bind_frames_in_one_buffer_equal_the_frame_lists() {
    use crate::frames::{bind_frames, model_and_bind_frames_into};
    use nb_pow::neuralhash::GradSum;
    use nb_pow::neuralhash::bind::BoundSum;
    let state = new_state(true);
    let st = state.tip_state();
    let ds = state.params.dataset(false, 1, 0, 1);
    let mut sum = GradSum::new(st.model.profile());
    for k in 0..2u8 {
        sum.add(&st.model.attempt(ds, &[k; 32], 0));
    }
    for b in [BoundSum::empty(), BoundSum::of_sum(st.model.profile(), &sum)] {
        let want: Vec<u8> = model_frames(&st.model).into_iter().chain(bind_frames(&b)).flatten().collect();
        let mut got = Vec::new();
        model_and_bind_frames_into(&st.model, &b, &mut got);
        assert_eq!(got, want);
        assert_eq!(got.len(), want.len());
    }
}

// The easy-data warm-up switch: jobs for blocks at heights 1..=3 name the warm-up file, from height 4 on root-A; a
// block mined on a warm-up job connects, and so does the first block after the switch.
#[test]
fn jobs_name_the_warmup_file_up_to_its_last_height_then_root_a() {
    let mut params = demo::regtest_params_no_growth(T0);
    let root_a = params.data.root_a.id();
    let warm = std::sync::Arc::new(nb_pow::neuralhash::Dataset::test(&params.profile_base, 4));
    assert_ne!(warm.id(), root_a, "a distinct warm-up file");
    params.data.warmup = Some((warm.clone(), 3));
    let mut state = demo::regtest_state(params);
    state.verify_pow = false;
    let pool = Mempool::with_limit(10_000_000);
    for height in 1..=5u32 {
        assert_eq!(state.height() + 1, height);
        let mut work = Work::new();
        let id = work.make_job(&state, &pool, [3; 32], 0, state.tip_time() + 600).unwrap();
        let named = work.job(id).unwrap().job.dataset_id;
        let want = if height <= 3 { warm.id() } else { root_a };
        assert_eq!(
            named,
            want,
            "the job for height {height} names the {} file",
            if height <= 3 { "warm-up" } else { "root-A" }
        );
        assert!(std::sync::Arc::ptr_eq(
            state.params.dataset(false, 1, 0, height),
            if height <= 3 { &warm } else { &state.params.data.root_a }
        ));
        plain_blocks(&mut state, 1);
    }
    assert_eq!(state.height(), 5);
}

/// A chain of `n` blocks that list shares from the second on (each block's round has `per` records): its tip's model
/// steps.
fn stepping_state(n: usize, per: usize) -> ChainState {
    let mut state = new_state(false);
    let mut pending: Vec<ShareRecord> = Vec::new();
    for _ in 0..n {
        let shares = state.valid_shares(pending.clone());
        let (b, extra) = demo::mine(&state, 0, vec![], shares, 600, per);
        state.connect_block(&b).expect("connect");
        pending = extra;
    }
    state
}

fn all_frames(buf: &[u8]) -> Vec<(u8, Vec<u8>)> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < buf.len() {
        let FrameOut::Message { msg_type, payload, consumed } = parse_frame(&buf[at..]).expect("a frame") else {
            panic!("a whole frame")
        };
        out.push((msg_type, payload.to_vec()));
        at += consumed;
    }
    out
}

// Fix 1: a miner that holds the model before a step applies the step's coded update and gets exactly the
// stepped model (its weights id and its tickets); the whole model carries u_last, which the update is decoded against;
// a damaged update or one whose base is not held is refused, never applied wrong.
#[test]
fn a_coded_update_steps_the_miners_model() {
    use crate::frames::{Delta, ModelChannel, Taken, delta_frames_into, model_frames_into};
    let state = stepping_state(4, 3);
    let st = state.tip_state();
    assert!(!std::sync::Arc::ptr_eq(&st.stepped, &st.model), "the tip listed shares: its model steps");
    let mut whole = Vec::new();
    model_frames_into(&st.model, &mut whole);
    let mut ch = ModelChannel::default();
    let mut got = Taken::Nothing;
    for (t, p) in all_frames(&whole) {
        got = ch.take(t, &p).expect("a whole-model frame");
    }
    assert_eq!(got, Taken::Model(st.weights_id));
    let held = ch.model(&st.weights_id).unwrap();
    for i in 0..st.model.profile().tensors().len() {
        assert_eq!(held.u_last(i), st.model.u_last(i), "u_last of tensor {i} travels with the model");
    }
    assert!((0..st.model.profile().tensors().len()).any(|i| st.model.u_last(i).iter().any(|&x| x != 0)));

    let d = Delta::of(&st.model, &st.stepped, st.steps);
    assert_eq!((d.from, d.to), (st.weights_id, st.stepped.weights_id()));
    let mut step = Vec::new();
    delta_frames_into(&d, &mut step);
    assert!(
        step.len() * 4 < whole.len(),
        "the update ({} bytes) is far smaller than the model ({} bytes)",
        step.len(),
        whole.len()
    );
    let frames = all_frames(&step);
    for (t, p) in &frames {
        got = ch.take(*t, p).expect("a delta frame");
    }
    assert_eq!(got, Taken::Model(d.to));
    let stepped = ch.model(&d.to).expect("the stepped model is held");
    assert_eq!(stepped.weights_id(), st.stepped.weights_id());
    let ds = state.params.dataset(false, 1, 0, 1);
    assert_eq!(stepped.attempt(ds, &[7; 32], 0).ticket(), st.stepped.attempt(ds, &[7; 32], 0).ticket());

    // Without its base: not applied, the whole model is asked for.
    let mut fresh = ModelChannel::default();
    let mut last = Taken::Nothing;
    for (t, p) in &frames {
        last = fresh.take(*t, p).expect("well-formed frames");
    }
    assert!(matches!(last, Taken::DeltaUnusable { to, .. } if to == d.to), "{last:?}");
    // Damaged: not applied.
    let mut base = ModelChannel::default();
    for (t, p) in all_frames(&whole) {
        base.take(t, &p).unwrap();
    }
    let mut bad = frames.clone();
    let k = bad.iter().rposition(|(t, _)| *t == crate::frames::MSG_DELTA_CHUNK).unwrap();
    let n = bad[k].1.len();
    bad[k].1[n - 1] ^= 0x5A;
    for (t, p) in &bad {
        last = base.take(*t, p).expect("well-formed frames");
    }
    assert!(matches!(last, Taken::DeltaUnusable { .. }), "a damaged update is refused: {last:?}");
    assert!(base.model(&d.to).is_none());
}

// Fix 2: the bound sum goes packed (zigzag, byte planes, zstd), smaller than its entries, and rebuilds
// exactly.
#[test]
fn bound_sums_are_sent_packed() {
    use crate::frames::{ModelChannel, Taken, bind_frames_into};
    use nb_pow::neuralhash::GradSum;
    use nb_pow::neuralhash::bind::BoundSum;
    let state = new_state(false);
    let st = state.tip_state();
    let ds = state.params.dataset(false, 1, 0, 1);
    let mut sum = GradSum::new(st.model.profile());
    for k in 0..4u8 {
        sum.add(&st.model.attempt(ds, &[k; 32], 0));
    }
    let b = BoundSum::of_sum(st.model.profile(), &sum);
    let mut packed = Vec::new();
    bind_frames_into(&b, &mut packed);
    let raw = b.entries().len() * 4;
    assert!(packed.len() * 2 < raw, "packed {} bytes for {raw} bytes of entries", packed.len());
    let mut ch = ModelChannel::default();
    let mut got = Taken::Nothing;
    for (t, p) in all_frames(&packed) {
        got = ch.take(t, &p).expect("a bind frame");
    }
    assert_eq!(got, Taken::Sum(b.root()));
    assert_eq!(ch.sum(&b.root()).unwrap().entries(), b.entries());
}
