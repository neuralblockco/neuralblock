//! Model access over JSON-RPC (the model-access rules-8): `askmodel` (a question answered by the chain's current model)
//! and `getmodelstats` (size, training so far and the measured level). **Local policy, not consensus:** the answers
//! use floating point (`nb-infer`) and read the tip's model state; nothing here touches a block.
//!
//! Options of `nb-node --run` (taken out before the daemon parses the rest):
//! - `--tokenizer FILE`: the Comma v0.1 `tokenizer.json`; without it, `tokenizer.json` in the lanes directory or the
//!   data directory is used when its SHA-256 is `TOKENIZER_SHA256`; with none, a testnet or mainnet node downloads it
//!   in the background on start (`TOKENIZER_URLS`, checked against the hash, kept in the data directory) and
//!   `askmodel` answers once it is there;
//! - `--no-tokenizer-download`: never downloads it;
//! - `--no-ask`: turns `askmodel` off;
//! - `--eval-suite DIR`: the pinned evaluation suite (`nb_infer::eval`); the level is measured in the background on
//!   the tip's model when none is cached and then every `EVAL_EVERY` blocks;
//! - `--gpu N` (builds with the `cuda` feature): replay listed shares on CUDA device N (self-tested at start; the C
//!   reference stays the fallback);
//! - `--remote-replay`: no GPU; replays go to remote verifiers over a work session (`crate::remote`); calls they
//!   cannot answer are checked on the CPU reference engine unless `--no-cpu-fallback`.
//!
//! Differences from the model-access rules, for now: the answer comes from the tip's raw state (no checkpoint averaging,
//! so `height` must be the tip's); the lane is the one asked for, or lane 0 (the router is not built yet); JSON
//! numbers are integers in this node, so `temperature` is given as an integer or a decimal string (`"0.7"`) and the
//! time is returned in milliseconds.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use nb_infer::eval::Evaluation;
use nb_infer::{IM_END, Model, Sampling, Tokenizer};
use nb_json::Value;

use crate::node::Node;
use crate::rpc::RpcError;

/// Blocks between two measurements of the level (one day).
pub const EVAL_EVERY: u32 = 144;
/// Requests waiting behind the one being answered.
const QUEUE: usize = 8;
const MAX_TOKENS: i64 = 2_048;
/// Longest question plus system text (bytes) `askmodel` accepts: far beyond any context of the model (the tokenizer's
/// cost grows with the text, and the turn lock is held meanwhile).
const MAX_PROMPT_BYTES: usize = 64 * 1024;

/// SHA-256 of the Comma v0.1 `tokenizer.json` (common-pile/comma-v0.1-2t, copied to NeuralBlock's dataset repository
/// with the lane files). A file of that name in the lanes directory is used only with this hash.
pub const TOKENIZER_SHA256: &str = "76d0632a5107c94f5e64b8bb40d5091d72b8452cf514189d9a569bc0a10f649a";

/// The file name of the tokenizer in the lanes and data directories.
pub const TOKENIZER_FILE: &str = "tokenizer.json";

/// Where a node fetches the tokenizer when it has none: NeuralBlock's dataset repository at a fixed commit (any copy
/// with `TOKENIZER_SHA256` is as good, so a mirror may be added).
pub const TOKENIZER_URLS: &[&str] = &[
    "https://huggingface.co/datasets/neuralblockco/testnet-lanes/resolve/9ad8c6d5fa987fffbd2c4e0ad6cae6b8e485ff8e/tokenizer.json",
];

/// The largest tokenizer file read or downloaded (the pinned one is 4.5 MB).
const TOKENIZER_MAX_BYTES: u64 = 32 << 20;

/// The model-access options of the daemon.
#[derive(Clone, Debug, Default)]
pub struct AccessConfig {
    pub tokenizer: Option<PathBuf>,
    /// The `--lanes` directory (left in the daemon's arguments too): where `tokenizer.json` is looked for.
    pub lanes: Option<PathBuf>,
    pub no_ask: bool,
    /// `--no-tokenizer-download`.
    pub no_tokenizer_download: bool,
    pub eval_suite: Option<PathBuf>,
    /// CUDA device for the replay of listed shares.
    pub gpu: Option<usize>,
    /// Replays sent to remote verifiers (`crate::remote`): they are this node's GPU (excludes `gpu`).
    pub remote_replay: bool,
    /// `--no-cpu-fallback`: calls the remote verifiers cannot answer wait for them instead of running on the CPU.
    pub no_cpu_fallback: bool,
    /// `--audit-every N`: one attempt in N is recomputed on the reference engine as a background self-check. `None`
    /// uses `AUDIT_EVERY_DEFAULT`. Larger is lighter: a reference recompute is a full attempt (tens of seconds at S6),
    /// so a small value keeps the auditor perpetually busy and starves the per-block work on a single card.
    pub audit_every: Option<u64>,
    /// `--self-test`: run the CUDA backend's start-up self-test against the C reference before use. Opt-in
    /// (2026-12-27 user decision); off by default so a node starts without the one-to-two-minute check. Run it on
    /// demand with `nb-node --gpu-selftest`.
    pub self_test: bool,
    /// `--gpu-only`: when the device is out of service a block check returns `Unavailable` (retry when the GPU is
    /// back) instead of falling back to the slow CPU reference engine. Pairs with the 30 s `RETEST_EVERY`.
    pub gpu_only: bool,
}

/// Default `--audit-every`: about one background audit per full block list at S6 (a faulty device is also caught by
/// the second-path re-evaluation of every winning nonce, so the background audit is a secondary net).
pub const AUDIT_EVERY_DEFAULT: u64 = 20_000;

/// Takes the model-access options out of `args`; returns the other arguments and the options.
pub fn take_args(args: &[String]) -> Result<(Vec<String>, AccessConfig), String> {
    let mut cfg = AccessConfig::default();
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().ok_or_else(|| format!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--tokenizer" => cfg.tokenizer = Some(value()?.into()),
            "--lanes" => {
                // Seen here, and left for the daemon.
                cfg.lanes = args.get(i + 1).map(PathBuf::from);
                rest.push(args[i].clone());
                i += 1;
                continue;
            }
            "--eval-suite" => cfg.eval_suite = Some(value()?.into()),
            "--gpu" => cfg.gpu = Some(value()?.parse().map_err(|_| "--gpu takes a device number".to_string())?),
            "--no-tokenizer-download" => {
                cfg.no_tokenizer_download = true;
                i += 1;
                continue;
            }
            "--no-ask" => {
                cfg.no_ask = true;
                i += 1;
                continue;
            }
            "--self-test" => {
                cfg.self_test = true;
                i += 1;
                continue;
            }
            "--gpu-only" => {
                cfg.gpu_only = true;
                i += 1;
                continue;
            }
            "--remote-replay" => {
                cfg.remote_replay = true;
                i += 1;
                continue;
            }
            "--no-cpu-fallback" => {
                cfg.no_cpu_fallback = true;
                i += 1;
                continue;
            }
            "--cpu-fallback" => {
                cfg.no_cpu_fallback = false;
                i += 1;
                continue;
            }
            "--audit-every" => {
                cfg.audit_every = Some(value()?.parse().map_err(|_| "--audit-every takes a number".to_string())?)
            }
            _ => {
                rest.push(args[i].clone());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    Ok((rest, cfg))
}

/// The remote replay backend with the CPU fallback of `cfg` (on unless `--no-cpu-fallback`).
fn remote_backend(cfg: &AccessConfig) -> Arc<dyn nb_pow::neuralhash::eval::Evaluator> {
    let r = crate::remote::remote();
    r.set_stall(cfg.no_cpu_fallback);
    if cfg.no_cpu_fallback {
        eprintln!("replay of listed shares by remote verifiers (--remote-replay); no CPU fallback: waits for them");
    } else {
        eprintln!(
            "replay of listed shares by remote verifiers (--remote-replay); CPU fallback when they cannot answer"
        );
    }
    r
}

/// The replay backend of `cfg`: the self-tested CUDA device of `--gpu`, or `None` (the C reference).
#[cfg(feature = "cuda")]
pub fn evaluator(cfg: &AccessConfig) -> Result<Option<Arc<dyn nb_pow::neuralhash::eval::Evaluator>>, String> {
    if cfg.remote_replay {
        // Remote verifiers are this node's GPU: a node has either its own GPU or remote verifiers, never both.
        if cfg.gpu.is_some() {
            return Err("--remote-replay and --gpu exclude each other: the remote verifiers are this node's GPU".into());
        }
        return Ok(Some(remote_backend(cfg)));
    }
    let Some(index) = cfg.gpu else { return Ok(None) };
    eprintln!("GPU {index}: finding the device");
    let device =
        nb_pow::cuda::devices().into_iter().find(|d| d.index == index).ok_or(format!("there is no GPU {index}"))?;
    // Opt-in self-test (2026-12-27): only with `--self-test` does every kernel path run against the reference before
    // use (a minute or two). Otherwise the device is used at once and the background audit catches a faulty kernel.
    if cfg.self_test {
        eprintln!("GPU {index}: testing it against the reference implementation before use (a minute or two)...");
    }
    let audit_every = cfg.audit_every.unwrap_or(AUDIT_EVERY_DEFAULT);
    // VRAM reserve raised 512 -> 1536 MiB: headroom for the i64 step buffer and allocation spikes during replay, so
    // the device does not hit cudaMalloc OOM under memory pressure. (external report, 2026-12-27)
    let ev = nb_pow::cuda::GpuEvaluator::new(&device, None, 8, 1536 << 20, audit_every, cfg.self_test)?;
    eprintln!("replay of listed shares on {}", ev.name());
    // The round's running sums stay on the device while it has room, else on the host around the same device (a miner
    // sharing the card leaves no room): either way a block's list is summed while its round runs.
    Ok(Some(Arc::new(nb_pow::neuralhash::eval::HostFallback::new(Arc::new(ev)))))
}

/// Without the `cuda` feature `--gpu` is refused.
#[cfg(not(feature = "cuda"))]
pub fn evaluator(cfg: &AccessConfig) -> Result<Option<Arc<dyn nb_pow::neuralhash::eval::Evaluator>>, String> {
    if cfg.remote_replay {
        return Ok(Some(remote_backend(cfg)));
    }
    match cfg.gpu {
        Some(_) => Err("--gpu needs a node built with the cuda feature".into()),
        None => Ok(None),
    }
}

struct Access {
    cfg: AccessConfig,
    /// Set once: at start, or later when it is found or downloaded (`ensure_tokenizer`).
    tokenizer: OnceLock<Tokenizer>,
    /// Requests running or waiting, and the turn of the one running.
    queued: Mutex<usize>,
    turn: Mutex<()>,
    /// The last measurement: the height and model root it was made on.
    eval: Mutex<Option<LastEval>>,
    eval_running: AtomicBool,
    /// Bits per byte of the genesis model on the suite (the untrained reference), by suite hash: measured once with the
    /// first evaluation and kept in `eval-baseline.txt` in the data directory.
    baseline: Mutex<Option<([u8; 32], f64)>>,
}

/// The last measurement: height, model root and result.
type LastEval = (u32, [u8; 32], Result<Evaluation, String>);

static ACCESS: OnceLock<Access> = OnceLock::new();

/// Installs the options (once per process); a tokenizer that does not load is reported and `askmodel` stays off.
/// The tokenizer text of `cfg`: the `--tokenizer` file as given, else `tokenizer.json` in the lanes directory when its
/// SHA-256 is `TOKENIZER_SHA256` (`Ok(None)` when there is none).
pub fn tokenizer_text(cfg: &AccessConfig) -> Result<Option<String>, String> {
    if let Some(p) = &cfg.tokenizer {
        return std::fs::read_to_string(p).map(Some).map_err(|e| format!("{}: {e}", p.display()));
    }
    match cfg.lanes.as_ref().map(|d| d.join(TOKENIZER_FILE)).filter(|p| p.exists()) {
        Some(p) => pinned_text(&std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?)
            .map(Some)
            .map_err(|e| format!("{}: {e}", p.display())),
        None => Ok(None),
    }
}

/// The text of tokenizer bytes whose SHA-256 is `TOKENIZER_SHA256`, else an error.
pub fn pinned_text(bytes: &[u8]) -> Result<String, String> {
    use sha2::Digest;
    let digest: String = sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
    if digest != TOKENIZER_SHA256 {
        return Err(format!("SHA-256 {digest}, expected {TOKENIZER_SHA256}"));
    }
    String::from_utf8(bytes.to_vec()).map_err(|e| e.to_string())
}

/// After start: when no tokenizer is loaded yet, `tokenizer.json` in the lanes or data directory (with the pinned
/// hash), else, when `download`, a background download from `TOKENIZER_URLS` into the data directory (checked against
/// the hash, written whole, then loaded). Never blocks the node; a failure is logged and leaves askmodel off.
pub fn ensure_tokenizer(lanes: &std::path::Path, datadir: &std::path::Path, download: bool) {
    let acc = access();
    if acc.cfg.no_ask || acc.tokenizer.get().is_some() {
        return;
    }
    for dir in [lanes, datadir] {
        let p = dir.join(TOKENIZER_FILE);
        if let Ok(bytes) = std::fs::read(&p) {
            match pinned_text(&bytes).and_then(|t| Tokenizer::from_json(&t)) {
                Ok(t) => {
                    install_tokenizer(t, &p.display().to_string());
                    return;
                }
                Err(e) => eprintln!("nb-node: {} not used: {e}", p.display()),
            }
        }
    }
    if !download || acc.cfg.no_tokenizer_download {
        return;
    }
    let dest = datadir.join(TOKENIZER_FILE);
    std::thread::spawn(move || {
        for (try_no, url) in TOKENIZER_URLS.iter().cycle().take(3 * TOKENIZER_URLS.len()).enumerate() {
            if try_no > 0 {
                std::thread::sleep(std::time::Duration::from_secs(30));
            }
            match download_tokenizer(url, &dest) {
                Ok(t) => {
                    install_tokenizer(t, "the download");
                    return;
                }
                Err(e) => eprintln!("nb-node: tokenizer download failed ({e}); askmodel stays off for now"),
            }
        }
    });
}

/// Downloads the tokenizer from `url`, checks its hash, writes it to `dest` (a temporary file renamed into place) and
/// parses it.
fn download_tokenizer(url: &str, dest: &std::path::Path) -> Result<Tokenizer, String> {
    use std::io::Read;
    let agent = ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(120)).build();
    let resp = agent.get(url).call().map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    resp.into_reader().take(TOKENIZER_MAX_BYTES + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > TOKENIZER_MAX_BYTES {
        return Err("the file is too large".into());
    }
    let text = pinned_text(&bytes)?;
    let tok = Tokenizer::from_json(&text)?;
    let tmp = dest.with_extension("json.part");
    std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, dest)).map_err(|e| e.to_string())?;
    Ok(tok)
}

/// Makes `t` the tokenizer (once).
fn install_tokenizer(t: Tokenizer, from: &str) {
    if access().tokenizer.set(t).is_ok() {
        eprintln!("nb-node: tokenizer loaded from {from}: askmodel is on");
    }
}

pub fn configure(cfg: AccessConfig) {
    let tokenizer = OnceLock::new();
    match tokenizer_text(&cfg).and_then(|t| t.map(|t| Tokenizer::from_json(&t)).transpose()) {
        Ok(Some(t)) => {
            eprintln!("nb-node: tokenizer loaded: askmodel is on");
            let _ = tokenizer.set(t);
        }
        Ok(None) => {}
        Err(e) => eprintln!("nb-node: cannot load the tokenizer ({e}): askmodel is off"),
    }
    let _ = ACCESS.set(Access {
        cfg,
        tokenizer,
        queued: Mutex::new(0),
        turn: Mutex::new(()),
        eval: Mutex::new(None),
        eval_running: AtomicBool::new(false),
        baseline: Mutex::new(None),
    });
}

fn access() -> &'static Access {
    ACCESS.get_or_init(|| Access {
        cfg: AccessConfig::default(),
        tokenizer: OnceLock::new(),
        queued: Mutex::new(0),
        turn: Mutex::new(()),
        eval: Mutex::new(None),
        eval_running: AtomicBool::new(false),
        baseline: Mutex::new(None),
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn num(n: u64) -> Value {
    Value::Number(n.min(i64::MAX as u64) as i64)
}

/// A temperature from an integer or a decimal string, within [0, 2].
fn temperature(v: Option<&Value>) -> Result<f32, RpcError> {
    let t = match v {
        None | Some(Value::Null) => 0.7,
        Some(Value::Number(n)) => *n as f32,
        Some(Value::String(s)) => {
            s.parse::<f32>().map_err(|_| RpcError::new(-32602, "temperature must be a number"))?
        }
        Some(_) => return Err(RpcError::new(-32602, "temperature must be a number or a decimal string")),
    };
    if !(0.0..=2.0).contains(&t) {
        return Err(RpcError::new(-32602, "temperature must be between 0 and 2"));
    }
    Ok(t)
}

/// The level of the cached measurement: `("L2", reason)`, or `("unrated", why)`.
fn level_text() -> (String, String) {
    let acc = access();
    if acc.cfg.eval_suite.is_none() {
        return ("unrated".into(), "no evaluation suite configured (--eval-suite)".into());
    }
    match acc.eval.lock().expect("eval lock").as_ref() {
        None => ("unrated".into(), "the first measurement is running".into()),
        Some((_, _, Err(e))) => ("unrated".into(), format!("the measurement failed: {e}")),
        Some((h, _, Ok(ev))) => (format!("L{}", ev.level), format!("{} (height {h})", ev.reason)),
    }
}

/// Starts a measurement of the level in the background when one is due.
fn evaluate_if_due(node: &Node) {
    let acc = access();
    let (Some(suite), Some(_)) = (acc.cfg.eval_suite.clone(), acc.tokenizer.get()) else { return };
    // Never a measurement of an older model (a ledger node below its sync point): it measured block 826's model at
    // block 852 and reported it as the tip's.
    if node.tip_state().assumed {
        return;
    }
    let height = node.height();
    let due = match acc.eval.lock().expect("eval lock").as_ref() {
        None => true,
        Some((h, _, _)) => height >= h + EVAL_EVERY,
    };
    if !due || acc.eval_running.swap(true, Ordering::SeqCst) {
        return;
    }
    let st = node.tip_state();
    // A model-free ledger node holds no resident model: it cannot measure the level.
    if st.model.is_digest() {
        return;
    }
    let genesis = node.network().chain.genesis_state(&node.network().genesis.header);
    let dir = node.data_dir.clone();
    std::thread::spawn(move || {
        let acc = access();
        let tok = acc.tokenizer.get().expect("tokenizer");
        let result = Model::new(st.model.clone(), 0).and_then(|m| nb_infer::eval::evaluate(&m, tok, &suite));
        // The untrained reference, once per suite: the genesis model on the same suite (kept on disk).
        if let Ok(ev) = &result {
            let known = acc.baseline.lock().expect("baseline lock").is_some_and(|(h, _)| h == ev.suite_hash)
                || read_baseline(&dir, &ev.suite_hash)
                    .inspect(|b| {
                        *acc.baseline.lock().expect("baseline lock") = Some((ev.suite_hash, *b));
                    })
                    .is_some();
            if !known {
                let g = genesis.model.clone();
                if let Ok(Some(b)) = Model::new(g, 0)
                    .and_then(|m| nb_infer::eval::evaluate(&m, tok, &suite))
                    .map(|e| e.scores.bits_per_byte)
                {
                    write_baseline(&dir, &ev.suite_hash, b);
                    *acc.baseline.lock().expect("baseline lock") = Some((ev.suite_hash, b));
                }
            }
        }
        *acc.eval.lock().expect("eval lock") = Some((height, st.weights_id, result));
        acc.eval_running.store(false, Ordering::SeqCst);
    });
}

/// `askmodel`: `[{question, system?, lane?, max_tokens?, temperature?, seed?, height?}]` or `[question, max_tokens?]`.
pub(crate) fn askmodel(node: &Node, params: &[Value]) -> Result<Value, RpcError> {
    let acc = access();
    if acc.cfg.no_ask {
        return Err(RpcError::new(-32601, "askmodel is turned off on this node (--no-ask)"));
    }
    let tok = acc.tokenizer.get().ok_or_else(|| {
        RpcError::new(-32603, "no tokenizer yet: it is being downloaded, or start the node with --tokenizer FILE")
    })?;
    let (obj, positional) = match params.first() {
        Some(Value::Object(m)) => (Some(m), None),
        Some(Value::String(q)) => (None, Some(q.as_str())),
        _ => return Err(RpcError::new(-32602, "askmodel takes a question or an object of parameters")),
    };
    let field = |k: &str| obj.and_then(|m| m.get(k));
    let question = match positional {
        Some(q) => q,
        None => {
            field("question").and_then(Value::as_str).ok_or_else(|| RpcError::new(-32602, "question is missing"))?
        }
    };
    let system = field("system").and_then(Value::as_str);
    if question.len() + system.map_or(0, str::len) > MAX_PROMPT_BYTES {
        return Err(RpcError::new(-32602, "the question and system text are limited to 65,536 bytes"));
    }
    let max_tokens = match positional {
        Some(_) => params.get(1).and_then(Value::as_i64),
        None => field("max_tokens").and_then(Value::as_i64),
    }
    .unwrap_or(256);
    if !(1..=MAX_TOKENS).contains(&max_tokens) {
        return Err(RpcError::new(-32602, "max_tokens must be between 1 and 2,048"));
    }
    let temperature = temperature(field("temperature"))?;
    let seed = field("seed").and_then(Value::as_u64).unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
    });
    {
        let mut q = acc.queued.lock().expect("queue lock");
        if *q > QUEUE {
            return Err(RpcError::new(-32000, "the node is busy answering other questions; try again"));
        }
        *q += 1;
    }
    struct Leave;
    impl Drop for Leave {
        fn drop(&mut self) {
            *access().queued.lock().expect("queue lock") -= 1;
        }
    }
    let _leave = Leave;
    let _turn = acc.turn.lock().expect("turn lock");
    let st = node.tip_state();
    // A model-free ledger node holds no resident model: inference is a full-node service.
    if st.model.is_digest() {
        return Err(RpcError::new(-32601, "askmodel is a full-node service; this ledger node holds no model"));
    }
    // A ledger node below its sync point connects blocks without their model update: its model is an older one. It
    // says so instead of answering with that model (the wallet's answers came from a model hundreds of steps old).
    if st.assumed {
        return Err(RpcError::new(
            -32603,
            "the model on this node is still syncing (the weights of its sync point are not installed yet); try again \
             shortly or ask a node that has synced",
        ));
    }
    let height = node.height_of(&node.tip_id()).unwrap_or_else(|| node.height());
    if let Some(h) = field("height").and_then(Value::as_i64)
        && h != height as i64
    {
        return Err(RpcError::new(-8, "this node answers from the tip's model only"));
    }
    let lane = field("lane").and_then(Value::as_i64).unwrap_or(0);
    if lane < 0 || lane as usize >= st.lanes() {
        return Err(RpcError::new(-8, format!("lane out of range ({} lanes)", st.lanes())));
    }
    let t0 = Instant::now();
    let model = Model::new(st.model.clone(), lane as usize).map_err(|e| RpcError::new(-32603, e))?;
    // The chat format needs the reserved ChatML ids (64,000 and up); a model without them (regtest's profile R, 512
    // ids) gets the same turns as plain text and stops at `max_tokens`.
    let chat = (IM_END as usize) < model.vocab();
    let (prompt, stop) = if chat {
        (nb_infer::chat_prompt(tok, system, question), IM_END)
    } else {
        let text = match system {
            Some(s) => format!("system: {s}\nuser: {question}\nassistant:"),
            None => format!("user: {question}\nassistant:"),
        };
        (tok.encode(&text), u32::MAX)
    };
    if let Some(t) = prompt.iter().find(|&&t| t as usize >= model.vocab()) {
        return Err(RpcError::new(-32603, format!("the tokenizer gave id {t}, beyond this model's vocabulary")));
    }
    let out = model
        .generate(&prompt, max_tokens as usize, stop, Sampling { temperature, seed })
        .map_err(|e| RpcError::new(-32603, e))?;
    let ms = t0.elapsed().as_millis() as u64;
    evaluate_if_due(node);
    let (level, why) = level_text();
    let mut map = BTreeMap::new();
    map.insert("answer".to_string(), Value::String(tok.decode(&out.tokens)));
    map.insert("lane".to_string(), Value::Number(lane));
    map.insert("height".to_string(), Value::Number(height as i64));
    map.insert("model_root".to_string(), Value::String(hex(&st.model_root)));
    map.insert("tokens".to_string(), num(out.tokens.len() as u64));
    map.insert("stopped".to_string(), Value::Bool(out.stopped));
    map.insert("ms".to_string(), num(ms));
    map.insert("size".to_string(), Value::String(nb_infer::stats::size_string(st.model.profile())));
    map.insert("level".to_string(), Value::String(level));
    map.insert("level_reason".to_string(), Value::String(why));
    map.insert("averaged".to_string(), Value::Bool(false));
    Ok(Value::Object(map))
}

/// `getmodelstats`: size, training so far, the next growth event and the level with its scores.
pub(crate) fn getmodelstats(node: &Node) -> Result<Value, RpcError> {
    evaluate_if_due(node);
    let st = node.tip_state();
    let chain = &node.network().chain;
    let profile = st.model.profile();
    let (total, active) = nb_infer::stats::params(profile);
    let mut map = BTreeMap::new();
    map.insert("params_total".to_string(), num(total));
    map.insert("params_active".to_string(), num(active));
    map.insert("size".to_string(), Value::String(nb_infer::stats::size_string(profile)));
    map.insert("layers".to_string(), num(profile.layers() as u64));
    map.insert("width".to_string(), num(profile.width() as u64));
    map.insert("lanes".to_string(), num(st.lanes() as u64));
    map.insert("generation".to_string(), num(st.generation as u64));
    map.insert("stacked".to_string(), Value::Bool(st.stacked));
    map.insert("tokens_trained".to_string(), num(st.a_total.saturating_mul(1024)));
    map.insert("steps".to_string(), num(st.steps as u64));
    map.insert("height".to_string(), num(node.height() as u64));
    map.insert("model_root".to_string(), Value::String(hex(&st.model_root)));
    // The weights the model answers with: the fingerprint to compare between nodes (a ledger node keeps no model root,
    // which needs the momentum it does not hold).
    map.insert("weights_id".to_string(), Value::String(hex(&st.weights_id)));
    // Whether the model is the tip's: false on a ledger node below its sync point (blocks connected without their
    // model update), whose size, steps and root are then those of an older model.
    map.insert("model_current".to_string(), Value::Bool(!st.assumed));
    let mut next = BTreeMap::new();
    match st.pending {
        Some(p) => {
            next.insert("kind".to_string(), Value::String(format!("{:?}", p.kind).to_lowercase()));
            next.insert("activates_at".to_string(), num(p.height as u64));
        }
        None if !st.stacked => {
            next.insert("kind".to_string(), Value::String("stack".into()));
            next.insert("attempts_needed".to_string(), num(chain.stack_attempts.saturating_sub(st.a_total)));
        }
        None if st.lanes() < chain.max_lanes => {
            let need =
                if st.generation == 0 { chain.root_split_attempts } else { st.lanes() as u64 * chain.split_attempts };
            next.insert("kind".to_string(), Value::String("split".into()));
            next.insert("attempts_needed".to_string(), num(need.saturating_sub(st.a_gen)));
        }
        None => {
            next.insert("kind".to_string(), Value::String("none".into()));
        }
    }
    map.insert("next_event".to_string(), Value::Object(next));
    let (level, why) = level_text();
    map.insert("level".to_string(), Value::String(level));
    map.insert("level_reason".to_string(), Value::String(why));
    if let Some((h, root, Ok(ev))) = access().eval.lock().expect("eval lock").as_ref() {
        let mut e = BTreeMap::new();
        e.insert("height".to_string(), num(*h as u64));
        // The weights measured (the fingerprint to compare between nodes; a ledger keeps no model root).
        e.insert("weights_id".to_string(), Value::String(hex(root)));
        e.insert("suite_hash".to_string(), Value::String(hex(&ev.suite_hash)));
        let milli = |x: f64| Value::Number((x * 1000.0).round() as i64);
        if let Some(b) = ev.scores.bits_per_byte {
            e.insert("bits_per_byte_milli".to_string(), milli(b));
        }
        // The genesis model on the same suite: the untrained reference the result is compared with.
        if let Some((h, b)) = *access().baseline.lock().expect("baseline lock")
            && h == ev.suite_hash
        {
            e.insert("baseline_bits_per_byte_milli".to_string(), milli(b));
        }
        if let Some(q) = ev.scores.quiz {
            e.insert("quiz_permille".to_string(), milli(q));
        }
        let benches = ev
            .scores
            .benchmarks
            .iter()
            .map(|b| {
                let mut m = BTreeMap::new();
                m.insert("name".to_string(), Value::String(b.name.clone()));
                m.insert("accuracy_permille".to_string(), milli(b.accuracy));
                m.insert("chance_permille".to_string(), milli(b.chance));
                m.insert("for_level".to_string(), Value::Bool(b.for_level));
                m.insert("items".to_string(), num(b.items as u64));
                Value::Object(m)
            })
            .collect();
        e.insert("benchmarks".to_string(), Value::Array(benches));
        map.insert("evaluation".to_string(), Value::Object(e));
    }
    Ok(Value::Object(map))
}

/// The baseline file: `<suite hash hex> <bits per byte>`.
const BASELINE_FILE: &str = "eval-baseline.txt";

fn read_baseline(dir: &std::path::Path, suite: &[u8; 32]) -> Option<f64> {
    let text = std::fs::read_to_string(dir.join(BASELINE_FILE)).ok()?;
    let (h, b) = text.trim().split_once(' ')?;
    (h == hex(suite)).then(|| b.parse().ok()).flatten()
}

fn write_baseline(dir: &std::path::Path, suite: &[u8; 32], bpb: f64) {
    let _ = std::fs::write(dir.join(BASELINE_FILE), format!("{} {bpb}\n", hex(suite)));
}

#[cfg(test)]
mod tokenizer_tests {
    use super::*;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("nb-tok-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    // `--lanes` is seen by the model-access options and still reaches the daemon.
    #[test]
    fn the_lanes_option_is_kept_for_the_daemon() {
        let args: Vec<String> =
            ["--testnet", "--lanes", "/data/lanes", "--tokenizer", "/t.json"].map(String::from).into();
        let (rest, cfg) = take_args(&args).unwrap();
        assert_eq!(rest, ["--testnet", "--lanes", "/data/lanes"]);
        assert_eq!(cfg.lanes, Some(PathBuf::from("/data/lanes")));
        assert_eq!(cfg.tokenizer, Some(PathBuf::from("/t.json")));
    }

    // `--audit-every N` sets the background audit rate and is taken out of the daemon's arguments; without it the
    // option is None (the call site applies AUDIT_EVERY_DEFAULT), and a non-number is rejected.
    #[test]
    fn audit_every_option() {
        let (rest, cfg) = take_args(&["--run", "--audit-every", "50000"].map(String::from)).unwrap();
        assert_eq!(cfg.audit_every, Some(50_000));
        assert_eq!(rest, ["--run"]);
        let (_, none) = take_args(&["--run"].map(String::from)).unwrap();
        assert_eq!(none.audit_every, None);
        const _: () = assert!(AUDIT_EVERY_DEFAULT >= 1);
        assert!(take_args(&["--audit-every", "lots"].map(String::from)).is_err());
    }

    // Risk: a tokenizer.json in the lanes directory that is not the pinned file (damaged, or another tokenizer that
    // would turn the model's tokens into the wrong text) is refused; none at all leaves askmodel off; a file given
    // with --tokenizer is the operator's choice and is read as given.
    #[test]
    fn the_lanes_tokenizer_must_have_the_pinned_hash() {
        let d = dir("pin");
        let cfg = AccessConfig { lanes: Some(d.clone()), ..Default::default() };
        assert_eq!(tokenizer_text(&cfg), Ok(None), "no file: askmodel off");
        std::fs::write(d.join(TOKENIZER_FILE), b"{\"model\":{}}").unwrap();
        let e = tokenizer_text(&cfg).expect_err("another file is refused");
        assert!(e.contains("expected") && e.contains(TOKENIZER_SHA256), "{e}");
        let given = AccessConfig { tokenizer: Some(d.join(TOKENIZER_FILE)), ..Default::default() };
        assert_eq!(tokenizer_text(&given), Ok(Some("{\"model\":{}}".to_string())), "--tokenizer is read as given");
        let _ = std::fs::remove_dir_all(d);
    }

    // Gaming: a download source (a mirror, or a redirect) serving another file than the pinned tokenizer: refused
    // before anything is written, so a node never loads a tokenizer that turns the model's tokens into other text.
    #[test]
    fn a_downloaded_file_that_is_not_the_pinned_tokenizer_is_refused() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/tokenizer.json", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            if let Ok((mut c, _)) = listener.accept() {
                let mut req = [0u8; 1024];
                let _ = c.read(&mut req);
                let body = b"{\"model\":{\"vocab\":{}}}";
                let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = c.write_all(body);
            }
        });
        let d = dir("dl");
        let dest = d.join(TOKENIZER_FILE);
        let e = download_tokenizer(&url, &dest).err().expect("another file is refused");
        assert!(e.contains("expected"), "{e}");
        assert!(!dest.exists() && !dest.with_extension("json.part").exists(), "nothing written");
        let _ = std::fs::remove_dir_all(d);
    }
}
