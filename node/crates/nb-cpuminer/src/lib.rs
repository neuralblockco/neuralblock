// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! CPU miner client of the work service.
//!
//! The node sends the model of a job on the model channel (once per weights id: `MODEL_BEGIN`, `MODEL_ZCHUNK`s,
//! `MODEL_END`), then the job, and a new job whenever the best block changes. An attempt is one nonce of the job's
//! header with this miner's extranonce and the job's `time_start`: `key = attempt_key(header)` and
//! `ticket = NeuralHash(model, lane file, key)`. A ticket that meets the share target
//! is reported with a share frame; one that meets the block target is also submitted. Because the share target is
//! easier, a solution is always reported as a share first, so the next block lists it.
//!
//! The lane file of a job is named by its `dataset_id` (the BLAKE3 of the file); the miner is given the files it may
//! need. One reader thread parses frames; worker threads take chunks of the nonce space from a shared counter, so no
//! nonce is tried twice per job. A worker abandons a job as soon as a newer one is installed.
//!
//! The session (connection, frames, current job, counters) is separate from the workers: [`start_with`] gives a
//! [`Session`] to the caller, who supplies the workers. The attempts here use the C reference (`nb-pow`), as the node
//! does; GPU kernels come with the CUDA miner.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nb_block::Target;
use nb_pow::cpu::Engine;
use nb_pow::neuralhash::bind::BoundSum;
use nb_pow::neuralhash::{Dataset, State};
use nb_work::frames::{
    self, BindAssembler, FrameOut, Hello, Job, MSG_BIND_BEGIN, MSG_BIND_CHUNK, MSG_BIND_END, MSG_DELTA_BEGIN,
    MSG_DELTA_END, MSG_JOB, MSG_MODEL_BEGIN, MSG_MODEL_CHUNK, MSG_MODEL_END, MSG_NEED, MSG_RESULT, MSG_SEEDS, MSG_STOP,
    MSG_URL_OK, ModelAssembler, ModelChannel, PROTOCOL_VERSION, ResultMsg, SEED_BIND, SEED_MODEL, Seeds, ShareMsg,
    Submit, Taken,
};

/// Nonces a thread takes from the shared counter at a time: an attempt takes milliseconds or more, so a small chunk
/// leaves a stale job quickly.
const CHUNK: u64 = 2;

/// The lane files a miner holds, by `Dataset::id`.
pub type Datasets = Arc<HashMap<[u8; 32], Arc<Dataset>>>;

/// A map of lane files from a list.
pub fn datasets(list: Vec<Arc<Dataset>>) -> Datasets {
    Arc::new(list.into_iter().map(|d| (d.id(), d)).collect())
}

pub mod dashboard;
mod term;
pub mod verifier;

/// A block that this miner submitted.
#[derive(Clone, Debug)]
pub struct FoundBlock {
    pub height: u32,
    pub nonce: u64,
    pub id: [u8; 32],
    /// Unix time of the submission.
    pub found_at: u64,
    /// Seconds from the arrival of the job to the solution.
    pub seconds: f64,
    /// The node accepted the block.
    pub accepted: bool,
}

/// Counters shown by the status line.
#[derive(Default)]
pub struct Stats {
    pub attempts: AtomicU64,
    pub shares: AtomicU64,
    pub blocks: AtomicU64,
    pub accepted: AtomicU64,
    pub rejected: AtomicU64,
    pub jobs: AtomicU64,
}

impl Stats {
    /// What a miner prints when the connection ends. Ended before the first job: a node without `--miner-lock`, a
    /// pool restarting, or a model download that failed (the trace says which).
    pub fn disconnect_message(&self) -> &'static str {
        if self.jobs.load(Ordering::Relaxed) == 0 {
            "the connection closed before the first job: a node gives work only with --miner-lock (the lock printed \
             by `nb-wallet lock`); a pool may be restarting or the model download failed (NB_TRACE_WORK=1 shows why)"
        } else {
            "the node closed the connection"
        }
    }
}

/// A job with the model and lane file it is mined on. `generation` numbers the installed jobs; a worker compares it with
/// `Shared::generation` to detect a newer job.
pub struct Unit {
    generation: u64,
    pub job: Job,
    pub model: Arc<State>,
    pub dataset: Arc<Dataset>,
    /// `Σ*` of the job's tip (1.01 binding; the empty sum until the node sends one).
    pub bsum: Arc<BoundSum>,
    extranonce: Vec<u8>,
    pub target: Target,
    pub share_target: Target,
    next_nonce: AtomicU64,
    /// A solution was submitted; the workers stop until the node sends the next job (also after a rejection).
    found: AtomicBool,
    installed: Instant,
}

impl Unit {
    /// Takes up to `count` nonces that no worker has tried on this job: `(first, length)`. `None` when a solution
    /// was submitted.
    pub fn take_nonces(&self, count: u64) -> Option<(u64, u64)> {
        if self.found.load(Ordering::Relaxed) {
            return None;
        }
        let start = self.next_nonce.fetch_add(count, Ordering::Relaxed);
        Some((start, count))
    }

    /// The ticket of `nonce`, and whether it meets the share and the block target.
    pub fn attempt(&self, nonce: u64) -> (bool, bool) {
        let ticket = self.reference_ticket(nonce);
        (self.share_target.admits(&ticket), self.target.admits(&ticket))
    }

    /// The binding level of the job's attempts (`VERIFY_BIND` at its height, from the job's flags).
    pub fn bind_level(&self) -> u8 {
        match self.job.aflags & 3 {
            0 => 0,
            1 => 1,
            _ => 2,
        }
    }

    /// The attempt key of `nonce`: the key of the header with this miner's extranonce and the job's `time_start`.
    pub fn key(&self, nonce: u64) -> [u8; 32] {
        self.job.header(&self.extranonce, self.job.time_start, nonce).attempt_key()
    }

    /// The ticket of `nonce` computed with the C reference, bound to the job's `Σ*`.
    pub fn reference_ticket(&self, nonce: u64) -> [u8; 32] {
        let lane = self.job.lane as usize;
        self.model.attempt_bound(&self.dataset, &self.key(nonce), lane, self.bind_level(), &self.bsum).ticket()
    }
}

struct Shared {
    current: Mutex<Option<Arc<Unit>>>,
    generation: AtomicU64,
    stop: AtomicBool,
    writer: Mutex<TcpStream>,
    stats: Arc<Stats>,
    /// Blocks submitted by this miner, oldest first.
    blocks: Mutex<Vec<FoundBlock>>,
    /// Height of the tip of the last job plus one; 0 before the first job.
    tip: AtomicU64,
    bits: AtomicU32,
    /// The parent of a submitted block whose result has not come yet. Jobs on that parent are not mined meanwhile: the
    /// node can send a second job on it before it reads the submission (at S6 a job listing the round follows the
    /// first once its commitment is computed), and a block found there would only compete with this miner's own (a
    /// side block when it carries no more work, refused; or one that replaces it). The result, or a job on another
    /// parent, ends the wait.
    /// The parent of a submitted block awaiting its result, and when it was submitted.
    awaiting: Mutex<Option<([u8; 32], Instant)>>,
    /// The verifier thread of a miner that runs verification calls (remote replay), when it has a replay backend.
    verify: Mutex<Option<std::sync::mpsc::Sender<verifier::Task>>>,
}

/// The connection to the work service as seen by a worker.
#[derive(Clone)]
pub struct Session {
    shared: Arc<Shared>,
}

impl Session {
    /// The job to mine, once the node has sent a model and a job.
    pub fn current(&self) -> Option<Arc<Unit>> {
        self.shared.current.lock().expect("current job").clone()
    }

    /// True when the connection ended or the miner is stopping.
    pub fn stopped(&self) -> bool {
        self.shared.stop.load(Ordering::Relaxed)
    }

    /// Stops the miner because its results cannot be trusted: says why, and closes the connection.
    pub fn abort(&self, why: &str) {
        if !self.shared.stop.swap(true, Ordering::SeqCst) {
            eprintln!("nb-miner: {why}; the miner stops");
        }
        let _ = self.shared.writer.lock().expect("writer").shutdown(std::net::Shutdown::Both);
    }

    /// True when the node has sent a job newer than `unit`.
    pub fn superseded(&self, unit: &Unit) -> bool {
        self.shared.generation.load(Ordering::Relaxed) != unit.generation
    }

    pub fn stats(&self) -> &Arc<Stats> {
        &self.shared.stats
    }

    /// The blocks this miner submitted, oldest first. A block that the node refused is removed.
    pub fn found_blocks(&self) -> Vec<FoundBlock> {
        self.shared.blocks.lock().expect("blocks").clone()
    }

    /// Height of the tip that the last job builds on.
    pub fn tip_height(&self) -> Option<u32> {
        self.shared.tip.load(Ordering::Relaxed).checked_sub(1).map(|h| h as u32)
    }

    /// Compact target of the last job.
    pub fn bits(&self) -> Option<u32> {
        self.tip_height().map(|_| self.shared.bits.load(Ordering::Relaxed))
    }

    /// Reports a nonce whose ticket meets the share target of `unit`.
    pub fn report_share(&self, unit: &Unit, nonce: u64) {
        self.shared.stats.shares.fetch_add(1, Ordering::Relaxed);
        let share = ShareMsg { id: unit.job.id, extranonce: unit.extranonce.clone(), time: unit.job.time_start, nonce };
        send(&self.shared, &frames::share_frame(&share));
    }

    /// Submits a nonce whose ticket meets the block target of `unit`. Only the
    /// first solution of a job is submitted; the workers stop on this job.
    pub fn report_solution(&self, unit: &Unit, nonce: u64) {
        // A job dropped meanwhile (new weights, a stop, a newer job): its parent is no longer the node's tip, so the
        // block could only be a side block, or replace the node's own new tip.
        if self.superseded(unit) {
            trace_work(&format!("solution dropped: job {} at height {} was superseded", unit.job.id, unit.job.height));
            return;
        }
        {
            let mut awaiting = self.shared.awaiting.lock().expect("awaiting");
            if awaiting.is_some_and(|(p, at)| p == unit.job.parent && at.elapsed() < AWAIT_RESULT) {
                // A block on this parent is already submitted (from another job on it): its result decides.
                unit.found.store(true, Ordering::Relaxed);
                trace_work(&format!(
                    "solution held back: job {} at height {}, a block on its parent awaits its result",
                    unit.job.id, unit.job.height
                ));
                return;
            }
            if unit.found.swap(true, Ordering::Relaxed) {
                return;
            }
            *awaiting = Some((unit.job.parent, Instant::now()));
        }
        trace_work(&format!(
            "solution submitted: job {} at height {} on parent {}",
            unit.job.id,
            unit.job.height,
            short(&unit.job.parent)
        ));
        self.shared.stats.blocks.fetch_add(1, Ordering::Relaxed);
        let id = unit.job.header(&unit.extranonce, unit.job.time_start, nonce).id();
        let found_at = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        self.shared.blocks.lock().expect("blocks").push(FoundBlock {
            height: unit.job.height,
            nonce,
            id,
            found_at,
            seconds: unit.installed.elapsed().as_secs_f64(),
            accepted: false,
        });
        let submit = Submit { id: unit.job.id, extranonce: unit.extranonce.clone(), time: unit.job.time_start, nonce };
        send(&self.shared, &submit.encode());
    }
}

pub struct MinerHandle {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl MinerHandle {
    pub fn stats(&self) -> &Arc<Stats> {
        &self.shared.stats
    }

    pub fn session(&self) -> Session {
        Session { shared: self.shared.clone() }
    }

    /// True once the connection to the node has ended.
    pub fn stopped(&self) -> bool {
        self.shared.stop.load(Ordering::Relaxed)
    }

    pub fn stop(self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        let _ = self.shared.writer.lock().expect("writer").shutdown(std::net::Shutdown::Both);
        for t in self.threads {
            let _ = t.join();
        }
    }
}

/// Connects to the work service, sends the hello frame (asking for `lane`, or `ANY_LANE`), and starts the reader and
/// `threads` CPU workers (at least one). The miner stops when the connection closes or on a malformed frame; see
/// `MinerHandle::stopped`.
pub fn start(
    node: impl ToSocketAddrs,
    datasets: Datasets,
    threads: usize,
    lane: u8,
    name: &str,
) -> io::Result<MinerHandle> {
    start_engine(node, datasets, threads, lane, name, None)
}

/// [`start`] with the attempts on the fast CPU engine (`nb_pow::cpu`, self-tested by its constructor) when `engine` is
/// given: every nonce that meets the block target is then re-evaluated on the engine's second path before it is
/// submitted, and a disagreement stops the miner.
pub fn start_engine(
    node: impl ToSocketAddrs,
    datasets: Datasets,
    threads: usize,
    lane: u8,
    name: &str,
    engine: Option<Engine>,
) -> io::Result<MinerHandle> {
    start_engine_verifying(node, datasets, threads, lane, name, engine, None)
}

/// [`start_engine`], and a verifier of a pool's calls when `verify` is given (remote replay).
pub fn start_engine_verifying(
    node: impl ToSocketAddrs,
    datasets: Datasets,
    threads: usize,
    lane: u8,
    name: &str,
    engine: Option<Engine>,
    verify: Option<Arc<dyn nb_pow::neuralhash::eval::Evaluator>>,
) -> io::Result<MinerHandle> {
    start_verifying(node, name, lane, datasets, verify, |session| {
        (0..threads.max(1))
            .map(|_| {
                let session = session.clone();
                thread::spawn(move || work(&session, engine))
            })
            .collect()
    })
}

/// Connects to the work service, sends the hello frame, starts the reader and
/// the worker threads that `spawn` returns for the session.
pub fn start_with(
    node: impl ToSocketAddrs,
    name: &str,
    lane: u8,
    datasets: Datasets,
    spawn: impl FnOnce(&Session) -> Vec<JoinHandle<()>>,
) -> io::Result<MinerHandle> {
    start_verifying(node, name, lane, datasets, None, spawn)
}

/// [`start_with`], and with `verify` (a replay backend) this miner also runs a pool's verification calls: it says
/// `MSG_VERIFY_OK` after its hello (flag `VERIFY_GPU` when the backend has a second kernel path; a pool sends calls only
/// to those) and answers each `MSG_VCALL` on a thread of its own.
pub fn start_verifying(
    node: impl ToSocketAddrs,
    name: &str,
    lane: u8,
    datasets: Datasets,
    verify: Option<Arc<dyn nb_pow::neuralhash::eval::Evaluator>>,
    spawn: impl FnOnce(&Session) -> Vec<JoinHandle<()>>,
) -> io::Result<MinerHandle> {
    let mut stream = TcpStream::connect(node)?;
    stream.set_nodelay(true)?;
    stream.write_all(&frame_hello(name, lane))?;
    // This miner can download a job's model and bound sum from URLs a pool announces (a node ignores the frame).
    stream.write_all(&frames::frame(MSG_URL_OK, &[]))?;
    if let Some(ev) = &verify {
        let flags = if ev.has_second_path() { nb_work::verify::VERIFY_GPU } else { 0 };
        stream.write_all(&frames::frame(nb_work::verify::MSG_VERIFY_OK, &[flags]))?;
    }
    let reader = stream.try_clone()?;
    let shared = Arc::new(Shared {
        current: Mutex::new(None),
        generation: AtomicU64::new(0),
        stop: AtomicBool::new(false),
        writer: Mutex::new(stream),
        stats: Arc::new(Stats::default()),
        blocks: Mutex::new(Vec::new()),
        tip: AtomicU64::new(0),
        bits: AtomicU32::new(0),
        awaiting: Mutex::new(None),
        verify: Mutex::new(None),
    });
    if let Some(eval) = verify {
        *shared.verify.lock().expect("verify") = Some(verifier::spawn(shared.clone(), eval));
    }
    let mut handles = Vec::new();
    {
        let shared = shared.clone();
        handles.push(thread::spawn(move || {
            read_frames(reader, &shared, &datasets);
            shared.stop.store(true, Ordering::Relaxed);
        }));
    }
    handles.extend(spawn(&Session { shared: shared.clone() }));
    Ok(MinerHandle { shared, threads: handles })
}

/// After the node closed a session: connects again with `connect`, waiting 1 s, then doubling up to 30 s between tries,
/// until it succeeds or `stopping` says to stop (then `None`). A miner never exits because the node dropped it (a
/// restart of the node, a session closed after a refused frame): it comes back on its own.
pub fn reconnect(
    what: &str,
    mut connect: impl FnMut() -> io::Result<MinerHandle>,
    stopping: impl Fn() -> bool,
) -> Option<MinerHandle> {
    let mut wait = Duration::from_secs(1);
    loop {
        eprintln!("{what}: connecting again in {} s", wait.as_secs());
        let until = Instant::now() + wait;
        while Instant::now() < until {
            if stopping() {
                return None;
            }
            thread::sleep(Duration::from_millis(50));
        }
        match connect() {
            Ok(m) => {
                eprintln!("{what}: connected again");
                return Some(m);
            }
            Err(e) => {
                eprintln!("{what}: cannot connect: {e}");
                wait = (wait * 2).min(Duration::from_secs(30));
            }
        }
    }
}

fn frame_hello(name: &str, lane: u8) -> Vec<u8> {
    frames::frame(frames::MSG_HELLO, &Hello { version: PROTOCOL_VERSION, name: name.to_string(), lane }.encode())
}

/// Reader loop: models arrive on the model channel and are kept by weights id (the current and the previous one); a
/// job is installed when its model and its lane file are held. A bad frame or a model that does not check ends the
/// session; a job whose lane file this miner lacks is skipped (the workers wait for the next job).
fn read_frames(mut stream: TcpStream, shared: &Shared, datasets: &Datasets) {
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = vec![0u8; 1 << 20];
    // The models and bound sums held, and the assemblers of the model channel (whole models, coded updates, packed
    // bound sums).
    let mut channel = ModelChannel::default();
    if shared.verify.lock().expect("verify").is_some() {
        channel.keep_for_verifying();
    }
    // A model or bound sum asked for with MSG_NEED (a failed download, a coded update that could not be applied): jobs
    // on it are skipped (not a reason to reconnect) until the frames arrive.
    let mut needed: Vec<[u8; 32]> = Vec::new();
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => {
                trace_work("session ends: the node closed the connection");
                return;
            }
            Err(e) => {
                trace_work(&format!("session ends: read: {e}"));
                return;
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
        loop {
            match frames::parse_frame(&buf) {
                Ok(FrameOut::Need(_)) => break,
                Ok(FrameOut::Message { msg_type, payload, consumed }) => {
                    match msg_type {
                        t if ModelChannel::carries(t) => {
                            // New weights mean the tip moved: the current job's parent is no longer the tip, so a
                            // block found on it could only be a side block. It goes on share-only now (its attempts
                            // are shares of the next block's round), not when the transfer ends.
                            // A new bound sum alone does not: on the same tip the current job's attempts are still
                            // shares of the same round and a block found on it is valid, so the device keeps mining
                            // while the sum arrives and is unpacked on the CPU, and the new job replaces it when ready
                            // (stopping here idled the device 10-20 s for every bound sum).
                            if matches!(t, MSG_MODEL_BEGIN | MSG_DELTA_BEGIN) {
                                retire_to_shares(shared);
                            }
                            match channel.take(t, payload) {
                                Ok(Taken::Nothing) => {}
                                Ok(Taken::Model(id)) => {
                                    if t == MSG_DELTA_END {
                                        trace_work(&format!("model {}.. stepped by its coded update", short_id(&id)));
                                    }
                                    needed.retain(|x| *x != id);
                                }
                                Ok(Taken::Sum(root)) => needed.retain(|x| *x != root),
                                Ok(Taken::DeltaUnusable { to, why }) => {
                                    trace_work(&format!(
                                        "coded update to {}.. not applied ({why}): asking for the whole model",
                                        short_id(&to)
                                    ));
                                    needed.push(to);
                                    send(shared, &frames::ref_frame(MSG_NEED, SEED_MODEL, &to));
                                }
                                Err(e) => {
                                    trace_work(&format!("session ends: model channel: {e}"));
                                    return;
                                }
                            }
                        }
                        MSG_SEEDS => {
                            let Ok(s) = Seeds::decode(payload) else {
                                trace_work("session ends: a seeds frame that does not decode");
                                return;
                            };
                            // As for the frames: only new weights stop the current job; a bound sum is downloaded while
                            // the device keeps mining.
                            if s.kind == SEED_MODEL {
                                retire_to_shares(shared);
                            }
                            let have = if s.kind == SEED_MODEL {
                                channel.model(&s.id).is_some()
                            } else {
                                channel.sum(&s.id).is_some()
                            };
                            if !have {
                                match download(&s) {
                                    Ok(Got::Model(id, model)) => {
                                        trace_work(&format!(
                                            "downloaded model {}.. ({} parts)",
                                            short_id(&id),
                                            s.urls.len()
                                        ));
                                        channel.add_model(id, Arc::new(model));
                                    }
                                    Ok(Got::Sum(root, sum)) => {
                                        trace_work(&format!(
                                            "downloaded bound sum {}.. ({} parts)",
                                            short_id(&root),
                                            s.urls.len()
                                        ));
                                        channel.add_sum(root, Arc::new(sum));
                                    }
                                    Err(e) => {
                                        trace_work(&format!("download failed ({e}): asking the pool for the frames"));
                                        needed.push(s.id);
                                        send(shared, &frames::ref_frame(MSG_NEED, s.kind, &s.id));
                                    }
                                }
                            }
                        }
                        MSG_STOP => {
                            trace_work("stop received");
                            retire(shared);
                            // The node's tip changed outside the usual order (invalidateblock cut the chain back to the
                            // parent of this miner's last block, a reorganisation): the jobs that follow are on the
                            // node's tip, even on a parent this miner already spent, so they are mined, not held.
                            *shared.awaiting.lock().expect("awaiting") = None;
                        }
                        MSG_JOB => {
                            let Ok(job) = Job::decode(payload) else {
                                trace_work("session ends: a job frame that does not decode");
                                return;
                            };
                            let model = channel.model(&job.weights_id);
                            let bsum = channel.sum(&job.bind_root);
                            // A lane file with a token beyond the model's vocabulary is never mined on (the integer NeuralHash rules
                            // §7.1): the loaders admit any token, since they do not know the profile yet.
                            let ds = datasets
                                .get(&job.dataset_id)
                                .filter(|d| model.as_ref().is_none_or(|m| d.max_token() < m.profile().vocab()));
                            match (model, bsum, ds) {
                                (Some(model), Some(bsum), Some(ds)) => install(shared, job, model, bsum, ds.clone()),
                                (None, _, _) | (_, None, _)
                                    if needed.contains(&job.weights_id) || needed.contains(&job.bind_root) =>
                                {
                                    // Frames asked for after a failed download are on their way, then this job again.
                                    trace_work(&format!("job {} waits for frames asked for", job.id));
                                }
                                (None, _, _) | (_, None, _) => {
                                    // A job on weights or a bound sum this session no longer holds: end the session,
                                    // so the miner connects again and the node sends them with the next job.
                                    trace_work(&format!(
                                        "job {} needs weights or a bound sum not held: reconnecting",
                                        job.id
                                    ));
                                    return;
                                }
                                (Some(_), Some(_), None) => *shared.current.lock().expect("current job") = None,
                            }
                        }
                        nb_work::verify::MSG_VCALL => {
                            let call = match nb_work::verify::VCall::decode(payload) {
                                Ok(c) => c,
                                Err(e) => {
                                    trace_work(&format!("session ends: a verification call that does not decode: {e}"));
                                    return;
                                }
                            };
                            let tx = shared.verify.lock().expect("verify").clone();
                            let task = match (&tx, channel.model(&call.weights_id), channel.sum(&call.bind_root)) {
                                (None, _, _) => Err("this miner is not a verifier".to_string()),
                                // Not held (a miner that joined after that model's job): the sender supplies it.
                                (_, None, _) => Err(nb_work::verify::need_error(frames::SEED_MODEL, &call.weights_id)),
                                (_, _, None) => Err(nb_work::verify::need_error(frames::SEED_BIND, &call.bind_root)),
                                (Some(_), Some(state), Some(sum)) => verifier::items_of(&call, datasets)
                                    .map(|items| verifier::Task { call: call.clone(), state, sum, items }),
                            };
                            match (task, tx) {
                                (Ok(task), Some(tx)) => {
                                    let _ = tx.send(task);
                                }
                                (Err(why), _) => verifier::refuse(shared, call.id, &why),
                                (Ok(_), None) => verifier::refuse(shared, call.id, "this miner is not a verifier"),
                            }
                        }
                        MSG_RESULT => {
                            if let Ok(result) = ResultMsg::decode(payload) {
                                let counter =
                                    if result.accepted { &shared.stats.accepted } else { &shared.stats.rejected };
                                counter.fetch_add(1, Ordering::Relaxed);
                                answer_latest(shared, result.accepted);
                                // A refused block: jobs on its parent may be mined again (the node then sends its
                                // current job, which installs unheld). An accepted one spends its parent: a job on it
                                // still in the socket (made before the block connected) stays held until a job on a
                                // newer parent arrives (a test run: such a job, installed after the result, gave a second
                                // block 13 that replaced the first).
                                if !result.accepted {
                                    *shared.awaiting.lock().expect("awaiting") = None;
                                }
                            }
                        }
                        _ => {}
                    }
                    buf.drain(..consumed);
                }
                Err(e) => {
                    trace_work(&format!("session ends: a frame that does not parse: {e}"));
                    return;
                }
            }
        }
    }
}

/// A result frame answers the latest submitted block that has no answer yet; a miner submits one solution per job.
fn answer_latest(shared: &Shared, accepted: bool) {
    let mut blocks = shared.blocks.lock().expect("blocks");
    if let Some(i) = blocks.iter().rposition(|b| !b.accepted) {
        if accepted {
            blocks[i].accepted = true;
        } else {
            blocks.remove(i);
        }
    }
}

/// Drops the current job: workers see a newer generation and wait for the next job. Called when a model or bound-sum
/// transfer begins, since one is sent only when the job's parent changed.
fn retire(shared: &Shared) {
    if let Some(old) = shared.current.lock().expect("current job").take() {
        shared.generation.fetch_add(1, Ordering::SeqCst);
        trace_work(&format!("retired: job {} at height {}", old.job.id, old.job.height));
    }
}

/// The tip moved (new weights are coming): the current job's parent is no longer the tip, so a block found on it would be
/// a stale sibling, but its attempts are still shares of the round the next block lists (the new tip's round is the
/// attempts on its parent, which is this job's parent). The job goes on share-only (block target zero) until the next
/// job is installed: the device keeps working while the new model and bound sum arrive (it idled 10-20 s after every
/// block, 7% GPU use between blocks).
fn retire_to_shares(shared: &Shared) {
    let mut cur = shared.current.lock().expect("current job");
    let Some(old) = cur.take() else { return };
    if old.target.0 == [0u8; 32] {
        *cur = Some(old);
        return;
    }
    let generation = shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
    let unit = Unit {
        generation,
        job: old.job.clone(),
        model: old.model.clone(),
        dataset: old.dataset.clone(),
        bsum: old.bsum.clone(),
        extranonce: old.extranonce.clone(),
        target: Target([0u8; 32]),
        share_target: old.share_target,
        next_nonce: AtomicU64::new(old.next_nonce.load(Ordering::Relaxed)),
        found: AtomicBool::new(old.found.load(Ordering::Relaxed)),
        installed: old.installed,
    };
    trace_work(&format!("share-only until the next job: job {} at height {}", old.job.id, old.job.height));
    *cur = Some(Arc::new(unit));
}

/// Work-service tracing (`NB_TRACE_WORK`): jobs installed and retired, solutions submitted, on stderr.
pub fn trace_work(what: &str) {
    if std::env::var_os("NB_TRACE_WORK").is_some() {
        eprintln!("work trace: {what}");
    }
}

fn short(id: &[u8; 32]) -> String {
    format!("{:02x}{:02x}{:02x}{:02x}..", id[0], id[1], id[2], id[3])
}

/// How long a held job waits for the result of a submitted block before mining again: a result lost with a closed
/// session (a node restart, a reorganisation) must not stop the miner.
const AWAIT_RESULT: Duration = Duration::from_secs(30);

/// Makes `job` current. Workers notice the new generation between attempts. The extranonce is drawn per job, so two
/// miners of one node never repeat each other's headers.
fn install(shared: &Shared, job: Job, model: Arc<State>, bsum: Arc<BoundSum>, dataset: Arc<Dataset>) {
    let seed = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos()) ^ (std::process::id() as u128);
    let mut extranonce = blake3::hash(&seed.to_le_bytes()).as_bytes().to_vec();
    extranonce.truncate(job.extranonce_size as usize);
    // A job on the parent of a submitted block still awaiting its result is held, not mined (`Shared::awaiting`); a
    // job on another parent means the tip moved, and ends the wait.
    let hold = {
        let mut awaiting = shared.awaiting.lock().expect("awaiting");
        // Another parent (the tip moved), or no result within AWAIT_RESULT (lost with a closed session): the wait ends.
        if awaiting.is_some_and(|(p, at)| p != job.parent || at.elapsed() >= AWAIT_RESULT) {
            *awaiting = None;
        }
        awaiting.is_some_and(|(p, _)| p == job.parent)
    };
    if hold {
        trace_work(&format!(
            "job held: job {} at height {}, a block on its parent awaits its result",
            job.id, job.height
        ));
    }
    let generation = shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
    trace_work(&format!("job installed: job {} at height {} on parent {}", job.id, job.height, short(&job.parent)));
    shared.bits.store(job.bits, Ordering::Relaxed);
    shared.tip.store(job.height as u64, Ordering::Relaxed);
    let unit = Unit {
        generation,
        target: Target(job.target),
        share_target: Target(job.share_target),
        job,
        model,
        dataset,
        bsum,
        extranonce,
        next_nonce: AtomicU64::new(0),
        found: AtomicBool::new(hold),
        installed: Instant::now(),
    };
    *shared.current.lock().expect("current job") = Some(Arc::new(unit));
    shared.stats.jobs.fetch_add(1, Ordering::Relaxed);
}

fn short_id(id: &[u8; 32]) -> String {
    id[..4].iter().map(|b| format!("{b:02x}")).collect()
}

/// A downloaded and checked model or bound sum.
enum Got {
    Model([u8; 32], State),
    Sum([u8; 32], BoundSum),
}

/// The most a part may hold (a CDN caches files up to 512 MB) and the whole file.
const PART_MAX: u64 = 256 << 20;
const FILE_MAX: usize = 4 << 30;

/// Downloads the parts of `s` in order (http or https) and assembles them: the result is used only when it is the
/// announced model or bound sum (the assemblers check the weights id and the root), so a wrong or tampered file is
/// refused, never mined on. A part fails only when no data comes for `STALL` (however long a slow link takes for the
/// whole part: a total limit of 120 s per part made a 254 MB model impossible to fetch below about 17 Mbit/s, and the
/// miner then never started), and each part is tried `PART_TRIES` times.
fn download(s: &Seeds) -> Result<Got, String> {
    if s.urls.is_empty() {
        return Err("no URL".into());
    }
    if let Some(url) = s.urls.iter().find(|u| !(u.starts_with("https://") || u.starts_with("http://"))) {
        return Err(format!("not an http(s) URL: {url}"));
    }
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(30)).timeout_read(STALL).build();
    let n = s.urls.len();
    // At most `PARALLEL_PARTS` parts at once: a weak link split 16 ways stalled every part (a VPN that paused for a
    // minute failed parts mid-way); each part retried resumes from its last byte (`fetch_part`).
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<PartSlot> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..PARALLEL_PARTS.min(n) {
            let (agent, next, slots, urls) = (agent.clone(), &next, &slots, &s.urls);
            scope.spawn(move || {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        return;
                    }
                    let r = fetch_part(&agent, &urls[i], i, n);
                    *slots[i].lock().expect("download slot") = Some(r);
                }
            });
        }
    });
    let parts: Vec<Result<Vec<u8>, String>> = slots
        .into_iter()
        .map(|m| m.into_inner().expect("download slot").unwrap_or_else(|| Err("a part was not fetched".into())))
        .collect();
    let mut raw: Vec<u8> = Vec::new();
    for (url, part) in s.urls.iter().zip(parts) {
        let part = part?;
        if part.len() as u64 > PART_MAX || raw.len() + part.len() > FILE_MAX {
            return Err(format!("{url}: larger than a part may be"));
        }
        raw.extend_from_slice(&part);
    }
    assemble(&raw, s.kind, &s.id)
}

/// One part's result, filled by the download thread that fetched it.
type PartSlot = std::sync::Mutex<Option<Result<Vec<u8>, String>>>;

/// A download part fails when no data comes for this long (some VPNs pause for about a minute).
const STALL: Duration = Duration::from_secs(120);
/// Parts downloaded at once.
const PARALLEL_PARTS: usize = 4;

/// Part `i` of `n` at `url`: `PART_TRIES` tries, each after the first resuming where the last one stopped (an HTTP range
/// request; a server that answers with the whole part again replaces what was kept). At most `PART_MAX` bytes.
fn fetch_part(agent: &ureq::Agent, url: &str, i: usize, n: usize) -> Result<Vec<u8>, String> {
    let mut part: Vec<u8> = Vec::new();
    let mut last = String::new();
    for attempt in 1..=PART_TRIES {
        let req = agent.get(url);
        let req = if part.is_empty() { req } else { req.set("Range", &format!("bytes={}-", part.len())) };
        match req.call() {
            Ok(resp) => {
                // 206: the rest of the part; 200: the whole part (no range support), so start again.
                if resp.status() != 206 {
                    part.clear();
                }
                let room = PART_MAX + 1 - part.len() as u64;
                match resp.into_reader().take(room).read_to_end(&mut part) {
                    Ok(_) => return Ok(part),
                    Err(e) => {
                        trace_work(&format!(
                            "part {} of {n}: try {attempt} stopped after {} bytes ({url}: {e}); resuming",
                            i + 1,
                            part.len()
                        ));
                        last = format!("{url}: {e}");
                    }
                }
            }
            Err(e) => {
                trace_work(&format!("part {} of {n}: try {attempt} failed ({url}: {e})", i + 1));
                last = format!("{url}: {e}");
            }
        }
    }
    Err(last)
}
/// Tries of each part before the miner asks the pool for the frames instead.
const PART_TRIES: u32 = 3;

/// The model or bound sum in `raw` (`MSG_MODEL_*` or `MSG_BIND_*` frames), when it is exactly the one with `id`.
fn assemble(raw: &[u8], kind: u8, id: &[u8; 32]) -> Result<Got, String> {
    let mut asm = ModelAssembler::default();
    let mut basm = BindAssembler::default();
    let mut at = 0;
    while at < raw.len() {
        let FrameOut::Message { msg_type, payload, consumed } =
            frames::parse_frame(&raw[at..]).map_err(|e| e.to_string())?
        else {
            return Err("the file ends inside a frame".into());
        };
        let last = at + consumed == raw.len();
        let done = match (kind, msg_type) {
            (SEED_MODEL, MSG_MODEL_BEGIN) => asm.begin(payload).map(|_| None),
            (SEED_MODEL, MSG_MODEL_CHUNK) => asm.chunk(payload).map(|_| None),
            (SEED_MODEL, frames::MSG_MODEL_ZCHUNK) => asm.zchunk(payload).map(|_| None),
            (SEED_MODEL, MSG_MODEL_END) => asm.end(payload).map(|(i, st)| Some(Got::Model(i, st))),
            (SEED_BIND, MSG_BIND_BEGIN) => basm.begin(payload).map(|_| None),
            (SEED_BIND, MSG_BIND_CHUNK) => basm.chunk(payload).map(|_| None),
            (SEED_BIND, MSG_BIND_END) => basm.end(payload).map(|(r, sum)| Some(Got::Sum(r, sum))),
            _ => return Err(format!("unexpected frame type {msg_type} in the file")),
        }
        .map_err(|e| e.to_string())?;
        at += consumed;
        if let Some(got) = done {
            let got_id = match &got {
                Got::Model(i, _) | Got::Sum(i, _) => *i,
            };
            if got_id != *id || !last {
                return Err("the file is not the announced one".into());
            }
            return Ok(got);
        }
    }
    Err("the file ends before its last frame".into())
}

fn send(shared: &Shared, frame: &[u8]) {
    let _ = shared.writer.lock().expect("writer").write_all(frame);
}

/// CPU worker loop: attempts with the C reference, or the engine, on the shared job.
fn work(session: &Session, engine: Option<Engine>) {
    let Some(engine) = engine else { return work_reference(session) };
    while !session.stopped() {
        let Some(unit) = session.current() else {
            thread::sleep(Duration::from_millis(20));
            continue;
        };
        let Some((start, len)) = unit.take_nonces(CHUNK) else {
            thread::sleep(Duration::from_millis(20));
            continue;
        };
        let lane = unit.job.lane as usize;
        for nonce in start..start + len {
            if session.superseded(&unit) {
                break;
            }
            let key = unit.key(nonce);
            let a = match engine.attempt_bound(&unit.model, &unit.dataset, &key, lane, unit.bind_level(), &unit.bsum) {
                Ok(a) => a,
                Err(e) => {
                    session.abort(&format!("the CPU engine failed: {e}"));
                    return;
                }
            };
            session.stats().attempts.fetch_add(1, Ordering::Relaxed);
            let ticket = a.ticket();
            if unit.share_target.admits(&ticket) {
                session.report_share(&unit, nonce);
            }
            if unit.target.admits(&ticket) {
                match engine.recheck(&unit.model, &unit.dataset, &key, lane, (unit.bind_level(), &unit.bsum), &a) {
                    Ok(true) => session.report_solution(&unit, nonce),
                    Ok(false) => {
                        session.abort("a winning nonce was not confirmed on the engine's second path");
                        return;
                    }
                    Err(e) => {
                        session.abort(&format!("the re-check failed: {e}"));
                        return;
                    }
                }
            }
        }
    }
}

/// The worker loop with the C reference.
fn work_reference(session: &Session) {
    while !session.stopped() {
        let Some(unit) = session.current() else {
            thread::sleep(Duration::from_millis(20));
            continue;
        };
        let Some((start, len)) = unit.take_nonces(CHUNK) else {
            thread::sleep(Duration::from_millis(20));
            continue;
        };
        for nonce in start..start + len {
            if session.superseded(&unit) {
                break;
            }
            let (share, block) = unit.attempt(nonce);
            session.stats().attempts.fetch_add(1, Ordering::Relaxed);
            if share {
                session.report_share(&unit, nonce);
            }
            if block {
                session.report_solution(&unit, nonce);
            }
        }
    }
}

#[cfg(test)]
mod download_tests {
    use super::*;

    // A downloaded file is used only when it is exactly the announced model: a tampered byte, another id, or trailing
    // data is refused (the miner then asks the pool for the frames).
    #[test]
    fn only_the_announced_model_is_accepted() {
        let state = nb_chain::demo::regtest_state(nb_chain::demo::regtest_params_no_growth(1_800_000_000));
        let st = state.tip_state();
        let raw: Vec<u8> = frames::model_frames(&st.model).concat();
        let id = st.model.weights_id();
        assert!(matches!(assemble(&raw, SEED_MODEL, &id), Ok(Got::Model(i, _)) if i == id));
        assert!(assemble(&raw, SEED_MODEL, &[1; 32]).is_err(), "another id");
        assert!(assemble(&raw, SEED_BIND, &id).is_err(), "the wrong kind");
        let mut tampered = raw.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0x55;
        assert!(assemble(&tampered, SEED_MODEL, &id).is_err(), "a changed byte");
        let mut longer = raw.clone();
        longer.extend_from_slice(&frames::frame(MSG_STOP, &[]));
        assert!(assemble(&longer, SEED_MODEL, &id).is_err(), "data after the model");
        assert!(assemble(&raw[..raw.len() - 10], SEED_MODEL, &id).is_err(), "a truncated file");
    }

    /// How the test server answers.
    #[derive(Clone, Copy)]
    enum Serve {
        /// The first answer to each part stops after half of it (the connection closes); later ones honour `Range`.
        CutThenResume,
        /// As `CutThenResume`, but `Range` is ignored: the whole part again (status 200).
        CutThenWhole,
        /// Every request for part 1 is refused (404).
        RefusePart1,
        /// Plain: every part whole.
        Plain,
    }

    /// A one-file HTTP server: `parts` served at `/0` … `/n-1`, answering as `mode`; also the most parts it served at
    /// once.
    fn server(parts: Vec<Vec<u8>>, mode: Serve) -> (String, Arc<AtomicU64>) {
        use std::io::{BufRead, BufReader, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        let parts = Arc::new(parts);
        let seen: Arc<Mutex<std::collections::HashSet<usize>>> = Arc::default();
        let (busy, peak) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let peak2 = peak.clone();
        std::thread::spawn(move || {
            for conn in l.incoming().flatten() {
                let (parts, seen, busy, peak) = (parts.clone(), seen.clone(), busy.clone(), peak.clone());
                std::thread::spawn(move || {
                    let now = busy.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    let mut r = BufReader::new(conn.try_clone().unwrap());
                    let (mut path, mut range) = (String::new(), None::<usize>);
                    let mut line = String::new();
                    while r.read_line(&mut line).is_ok_and(|n| n > 0) {
                        let l = line.trim_end().to_string();
                        if l.is_empty() {
                            break;
                        }
                        if let Some(rest) = l.strip_prefix("GET ") {
                            path = rest.split(' ').next().unwrap_or("").to_string();
                        }
                        if let Some(v) = l.to_ascii_lowercase().strip_prefix("range: bytes=") {
                            range = v.trim_end_matches('-').parse().ok();
                        }
                        line.clear();
                    }
                    // Slow enough that the parts overlap in time (the parallelism is measured).
                    std::thread::sleep(Duration::from_millis(50));
                    let i: usize = path.trim_start_matches('/').parse().unwrap_or(usize::MAX);
                    let mut w = conn;
                    let Some(body) = parts.get(i) else {
                        let _ =
                            w.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
                        busy.fetch_sub(1, Ordering::SeqCst);
                        return;
                    };
                    let first = seen.lock().unwrap().insert(i);
                    let refuse = matches!(mode, Serve::RefusePart1) && i == 1;
                    let cut = first && matches!(mode, Serve::CutThenResume | Serve::CutThenWhole);
                    if refuse {
                        let _ =
                            w.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
                    } else if let (Some(from), Serve::CutThenResume) = (range, mode) {
                        let rest = &body[from.min(body.len())..];
                        let _ = write!(
                            w,
                            "HTTP/1.1 206 Partial Content\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                            rest.len()
                        );
                        let _ = w.write_all(rest);
                    } else {
                        let _ =
                            write!(w, "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len());
                        // A cut: half the body, then the connection closes (a reset or a VPN drop).
                        let _ = w.write_all(if cut { &body[..body.len() / 2] } else { body });
                    }
                    let _ = w.flush();
                    busy.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        (base, peak2)
    }

    fn model_parts(n: usize) -> (Vec<Vec<u8>>, [u8; 32]) {
        let state = nb_chain::demo::regtest_state(nb_chain::demo::regtest_params_no_growth(1_800_000_000));
        let st = state.tip_state();
        let raw: Vec<u8> = frames::model_frames(&st.model).concat();
        let size = raw.len().div_ceil(n);
        (raw.chunks(size).map(<[u8]>::to_vec).collect(), st.model.weights_id())
    }

    // A slow or unstable link (a VPN that pauses or drops mid-part): a part cut half-way is resumed from its last byte
    // (or fetched whole again from a server without range support); at most PARALLEL_PARTS parts are fetched at once;
    // a part the server refuses fails the download (the miner then asks the pool); the result is always the announced
    // model or nothing.
    #[test]
    fn downloads_resume_cut_parts_fetch_few_at_once_and_never_accept_a_wrong_file() {
        let (parts, id) = model_parts(12);
        let n = parts.len();
        for mode in [Serve::Plain, Serve::CutThenResume, Serve::CutThenWhole] {
            let (base, peak) = server(parts.clone(), mode);
            let seeds = Seeds { kind: SEED_MODEL, id, urls: (0..n).map(|i| format!("{base}/{i}")).collect() };
            let got = download(&seeds).expect("the model despite cut parts");
            assert!(matches!(got, Got::Model(i, _) if i == id));
            assert!(peak.load(Ordering::SeqCst) as usize <= PARALLEL_PARTS, "at most {PARALLEL_PARTS} parts at once");
        }
        // A part refused on every try: the download fails (no partial or wrong model is used).
        let (base, _) = server(parts.clone(), Serve::RefusePart1);
        let seeds = Seeds { kind: SEED_MODEL, id, urls: (0..n).map(|i| format!("{base}/{i}")).collect() };
        assert!(download(&seeds).is_err());
        // The parts in the wrong order (a CDN serving stale parts of another layout): refused.
        let (base, _) = server(parts.iter().rev().cloned().collect(), Serve::Plain);
        let seeds = Seeds { kind: SEED_MODEL, id, urls: (0..n).map(|i| format!("{base}/{i}")).collect() };
        assert!(download(&seeds).is_err(), "pieces that do not fit are refused");
        // Another file's id: refused.
        let (base, _) = server(parts.clone(), Serve::Plain);
        let seeds = Seeds { kind: SEED_MODEL, id: [7; 32], urls: (0..n).map(|i| format!("{base}/{i}")).collect() };
        assert!(download(&seeds).is_err());
    }
}
