//! Model access over JSON-RPC (the model-access rules-8): `askmodel` (a question answered by the chain's current model)
//! and `getmodelstats` (size, training so far and the measured level). **Local policy, not consensus:** the answers
//! use floating point (`nb-infer`) and read the tip's model state; nothing here touches a block.
//!
//! Options of `nb-node --run` (taken out before the daemon parses the rest):
//! - `--tokenizer FILE`: the Comma v0.1 `tokenizer.json`; without it, `tokenizer.json` in the `--lanes` directory is
//!   used when its SHA-256 is `TOKENIZER_SHA256` (fetched with the lane files); with neither, `askmodel` is off;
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

/// The file name of the tokenizer in the lanes directory.
pub const TOKENIZER_FILE: &str = "tokenizer.json";

/// The model-access options of the daemon.
#[derive(Clone, Debug, Default)]
pub struct AccessConfig {
    pub tokenizer: Option<PathBuf>,
    /// The `--lanes` directory (left in the daemon's arguments too): where `tokenizer.json` is looked for.
    pub lanes: Option<PathBuf>,
    pub no_ask: bool,
    pub eval_suite: Option<PathBuf>,
    /// CUDA device for the replay of listed shares.
    pub gpu: Option<usize>,
    /// Replays sent to remote verifiers (`crate::remote`): they are this node's GPU (excludes `gpu`).
    pub remote_replay: bool,
    /// `--no-cpu-fallback`: calls the remote verifiers cannot answer wait for them instead of running on the CPU.
    pub no_cpu_fallback: bool,
}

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
            "--no-ask" => {
                cfg.no_ask = true;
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
    let device =
        nb_pow::cuda::devices().into_iter().find(|d| d.index == index).ok_or(format!("there is no GPU {index}"))?;
    let ev = nb_pow::cuda::GpuEvaluator::new(&device, None, 8, 512 << 20, 64)?;
    eprintln!("replay of listed shares on {}", ev.name());
    Ok(Some(Arc::new(ev)))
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
    tokenizer: Option<Tokenizer>,
    /// Requests running or waiting, and the turn of the one running.
    queued: Mutex<usize>,
    turn: Mutex<()>,
    /// The last measurement: the height and model root it was made on.
    eval: Mutex<Option<LastEval>>,
    eval_running: AtomicBool,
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
    let Some(p) = cfg.lanes.as_ref().map(|d| d.join(TOKENIZER_FILE)).filter(|p| p.exists()) else {
        return Ok(None);
    };
    let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    use sha2::Digest;
    let digest: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if digest != TOKENIZER_SHA256 {
        return Err(format!("{}: SHA-256 {digest}, expected {TOKENIZER_SHA256}", p.display()));
    }
    String::from_utf8(bytes).map(Some).map_err(|e| format!("{}: {e}", p.display()))
}

pub fn configure(cfg: AccessConfig) {
    let tokenizer = match tokenizer_text(&cfg).and_then(|t| t.map(|t| Tokenizer::from_json(&t)).transpose()) {
        Ok(Some(t)) => {
            eprintln!("nb-node: tokenizer loaded: askmodel is on");
            Some(t)
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("nb-node: cannot load the tokenizer ({e}): askmodel is off");
            None
        }
    };
    let _ = ACCESS.set(Access {
        cfg,
        tokenizer,
        queued: Mutex::new(0),
        turn: Mutex::new(()),
        eval: Mutex::new(None),
        eval_running: AtomicBool::new(false),
    });
}

fn access() -> &'static Access {
    ACCESS.get_or_init(|| Access {
        cfg: AccessConfig::default(),
        tokenizer: None,
        queued: Mutex::new(0),
        turn: Mutex::new(()),
        eval: Mutex::new(None),
        eval_running: AtomicBool::new(false),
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
    let (Some(suite), Some(_)) = (acc.cfg.eval_suite.clone(), acc.tokenizer.as_ref()) else { return };
    let height = node.height();
    let due = match acc.eval.lock().expect("eval lock").as_ref() {
        None => true,
        Some((h, _, _)) => height >= h + EVAL_EVERY,
    };
    if !due || acc.eval_running.swap(true, Ordering::SeqCst) {
        return;
    }
    let st = node.tip_state();
    std::thread::spawn(move || {
        let acc = access();
        let result = Model::new(st.model.clone(), 0)
            .and_then(|m| nb_infer::eval::evaluate(&m, acc.tokenizer.as_ref().expect("tokenizer"), &suite));
        *acc.eval.lock().expect("eval lock") = Some((height, st.model_root, result));
        acc.eval_running.store(false, Ordering::SeqCst);
    });
}

/// `askmodel`: `[{question, system?, lane?, max_tokens?, temperature?, seed?, height?}]` or `[question, max_tokens?]`.
pub(crate) fn askmodel(node: &Node, params: &[Value]) -> Result<Value, RpcError> {
    let acc = access();
    if acc.cfg.no_ask {
        return Err(RpcError::new(-32601, "askmodel is turned off on this node (--no-ask)"));
    }
    let tok = acc.tokenizer.as_ref().ok_or_else(|| RpcError::new(-32603, "no tokenizer loaded (--tokenizer)"))?;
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
        e.insert("model_root".to_string(), Value::String(hex(root)));
        e.insert("suite_hash".to_string(), Value::String(hex(&ev.suite_hash)));
        let milli = |x: f64| Value::Number((x * 1000.0).round() as i64);
        if let Some(b) = ev.scores.bits_per_byte {
            e.insert("bits_per_byte_milli".to_string(), milli(b));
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
}
