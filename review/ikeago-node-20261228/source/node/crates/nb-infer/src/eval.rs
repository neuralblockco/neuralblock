//! The evaluation of a model on a pinned suite directory (the model-access rules), for the level.
//!
//! The suite is a directory with a manifest `suite.txt` (lines; `#` starts a comment):
//!
//! ```text
//! nb-eval-suite 1
//! pythia160m <average accuracy, per mille>          # thresholds of L3 and L4, measured on this suite
//! pythia410m <average accuracy, per mille>
//! bpb <lane file> <records>                         # held-out records (the lane-file format), bits per byte
//! bench <name> <file.jsonl> <chance, per mille> <1: counts for the level, 0: reported only> [items]
//! quiz <file.jsonl> [items]                         # the held-out NeuralBlock quiz
//! ```
//!
//! A JSON-lines file holds one item per line, `{"context": "...", "choices": ["...", ...], "answer": i}`; an item is
//! scored zero-shot by the log-probability of each choice after `<|begin_of_text|>` and the context, divided by the
//! choice's length in bytes, and counts as correct when the answer has the largest value. The suite's hash is the
//! BLAKE3 of the manifest followed by every file it names, in order, so anyone can recompute a level from the same
//! files. (HumanEval's pass@1 needs code execution and is not run here.)

use std::path::Path;

use crate::json::{self, Json};
use crate::model::{Model, log_softmax_at};
use crate::stats::{Bench, Scores, Thresholds};
use crate::{BOS, Tokenizer};

/// The result of one evaluation.
#[derive(Clone, Debug)]
pub struct Evaluation {
    pub scores: Scores,
    pub thresholds: Thresholds,
    /// BLAKE3 of the suite (see the module comment).
    pub suite_hash: [u8; 32],
    pub level: u8,
    pub reason: String,
}

struct Item {
    context: String,
    choices: Vec<String>,
    answer: usize,
}

fn read_items(path: &Path, limit: usize) -> Result<Vec<Item>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()).take(limit) {
        let v = json::parse(line).map_err(|e| format!("{} line {}: {e}", path.display(), n + 1))?;
        let context = v.get("context").and_then(Json::as_str).ok_or("an item has no context")?.to_string();
        let choices: Vec<String> = v
            .get("choices")
            .and_then(Json::as_arr)
            .ok_or("an item has no choices")?
            .iter()
            .map(|c| c.as_str().map(str::to_string).ok_or("a choice is not a string"))
            .collect::<Result<_, _>>()?;
        let answer = v.get("answer").and_then(Json::as_f64).ok_or("an item has no answer")? as usize;
        if choices.len() < 2 || answer >= choices.len() {
            return Err(format!("{} line {}: bad choices or answer", path.display(), n + 1));
        }
        out.push(Item { context, choices, answer });
    }
    Ok(out)
}

/// The fraction of `items` the model answers correctly.
fn accuracy(model: &Model, tok: &Tokenizer, items: &[Item]) -> Result<f64, String> {
    let mut right = 0usize;
    for it in items {
        let mut ctx = vec![BOS];
        ctx.extend(tok.encode(&it.context));
        let longest = it.choices.iter().map(|c| tok.encode(c).len()).max().unwrap_or(0);
        let room = model.context().saturating_sub(longest + 1).max(1);
        if ctx.len() > room {
            ctx.drain(..ctx.len() - room);
        }
        let mut cache = model.cache();
        let mut logits = Vec::new();
        for &t in &ctx {
            logits = model.step(&mut cache, t)?;
        }
        let mut best = (f64::NEG_INFINITY, 0usize);
        for (ci, choice) in it.choices.iter().enumerate() {
            let ids = tok.encode(choice);
            let (mut c, mut lg, mut lp) = (cache.clone(), logits.clone(), 0f64);
            for (k, &t) in ids.iter().enumerate() {
                lp += log_softmax_at(&lg, t as usize) as f64;
                if k + 1 < ids.len() {
                    lg = model.step(&mut c, t)?;
                }
            }
            let score = lp / choice.len().max(1) as f64;
            if score > best.0 {
                best = (score, ci);
            }
        }
        right += (best.1 == it.answer) as usize;
    }
    Ok(right as f64 / items.len().max(1) as f64)
}

/// Bits per byte of the model on `records` records of a lane file.
fn bits_per_byte(model: &Model, tok: &Tokenizer, path: &Path, records: usize) -> Result<f64, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let t = model.context();
    let rec = 2 * (t + 1) + (t + 1).div_ceil(8);
    if bytes.is_empty() || !bytes.len().is_multiple_of(rec) {
        return Err(format!("{}: not a lane file of context {t}", path.display()));
    }
    // Records are independent: measured on every core at once (one record at a time took 40 minutes for 64 records of
    // a 141M-parameter model on one core). Summed in record order, so the result does not depend on the thread count.
    let recs: Vec<&[u8]> = bytes.chunks_exact(rec).take(records).collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8).min(recs.len().max(1));
    let per_record: Vec<Result<(f64, usize), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|k| {
                let recs = &recs;
                scope.spawn(move || {
                    recs.iter()
                        .enumerate()
                        .filter(|(i, _)| i % threads == k)
                        .map(|(i, r)| {
                            let ids: Vec<u32> = r[..2 * (t + 1)]
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|b| u16::from_le_bytes(*b) as u32)
                                .collect();
                            let lp = model.log_probs(&ids)?;
                            let bits = -lp.iter().map(|&x| x as f64).sum::<f64>() / std::f64::consts::LN_2;
                            Ok((i, (bits, tok.byte_len(&ids[1..]))))
                        })
                        .collect::<Vec<Result<(usize, (f64, usize)), String>>>()
                })
            })
            .collect();
        let mut all: Vec<Option<Result<(f64, usize), String>>> = (0..recs.len()).map(|_| None).collect();
        for h in handles {
            for r in h.join().unwrap_or_else(|_| vec![Err("a measurement thread failed".into())]) {
                match r {
                    Ok((i, v)) => all[i] = Some(Ok(v)),
                    Err(e) => return vec![Err(e)],
                }
            }
        }
        all.into_iter().map(|x| x.unwrap_or_else(|| Err("a record was not measured".into()))).collect()
    });
    let (mut bits, mut nbytes) = (0f64, 0usize);
    for r in per_record {
        let (b, n) = r?;
        bits += b;
        nbytes += n;
    }
    if nbytes == 0 {
        return Err("the held-out records hold no text".into());
    }
    Ok(bits / nbytes as f64)
}

fn per_mille(s: &str) -> Result<f64, String> {
    s.parse::<u32>().map(|x| x as f64 / 1000.0).map_err(|_| format!("{s} is not a per-mille integer"))
}

/// Evaluates `model` on the suite in `dir`.
pub fn evaluate(model: &Model, tok: &Tokenizer, dir: &Path) -> Result<Evaluation, String> {
    let manifest_path = dir.join("suite.txt");
    let manifest = std::fs::read_to_string(&manifest_path).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(manifest.as_bytes());
    let mut scores = Scores::default();
    let mut th = Thresholds::default();
    let mut header = false;
    let hash_file = |name: &str, h: &mut blake3::Hasher| -> Result<std::path::PathBuf, String> {
        let p = dir.join(name);
        h.update(&std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?);
        Ok(p)
    };
    for line in manifest.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            [] => {}
            ["nb-eval-suite", "1"] => header = true,
            ["pythia160m", v] => th.pythia_160m = Some(per_mille(v)?),
            ["pythia410m", v] => th.pythia_410m = Some(per_mille(v)?),
            ["bpb", file, records] => {
                let p = hash_file(file, &mut hasher)?;
                let n = records.parse::<usize>().map_err(|_| "bpb records is not a number")?;
                scores.bits_per_byte = Some(bits_per_byte(model, tok, &p, n)?);
            }
            ["bench", name, file, chance, level, rest @ ..] => {
                let p = hash_file(file, &mut hasher)?;
                let limit = rest.first().and_then(|x| x.parse::<usize>().ok()).unwrap_or(usize::MAX);
                let items = read_items(&p, limit)?;
                scores.benchmarks.push(Bench {
                    name: name.to_string(),
                    accuracy: accuracy(model, tok, &items)?,
                    chance: per_mille(chance)?,
                    for_level: *level == "1",
                    items: items.len(),
                });
            }
            ["quiz", file, rest @ ..] => {
                let p = hash_file(file, &mut hasher)?;
                let limit = rest.first().and_then(|x| x.parse::<usize>().ok()).unwrap_or(usize::MAX);
                scores.quiz = Some(accuracy(model, tok, &read_items(&p, limit)?)?);
            }
            _ => return Err(format!("{}: bad line {line:?}", manifest_path.display())),
        }
    }
    if !header {
        return Err(format!("{}: not an nb-eval-suite 1 manifest", manifest_path.display()));
    }
    let (level, reason) = scores.level(&th);
    Ok(Evaluation { scores, thresholds: th, suite_hash: *hasher.finalize().as_bytes(), level, reason })
}
