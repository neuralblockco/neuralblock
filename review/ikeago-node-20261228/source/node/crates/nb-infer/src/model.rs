//! The chain's model in `f32` on the CPU: trunk plus one lane's expert, read from the state's `W16` weights without a
//! copy (each tensor's scale `2^(e_t − 8)` is applied as it is read).
//!
//! Layout (the NeuralHash rules, as the C reference computes it in integers): `h = emb[token]`; per layer, with
//! `a = LN1(h)` and `m = LN2(h)`, `h += Attn(a) + MLP(m)`; then `LNf` and the untied head. Attention: `qkv = a ·
//! W_qkv + b` with q, k, v in column blocks of `d` and head `j` at columns `64 j`; rotary on dimensions 0-15 of each
//! head, as pairs `(i, i + 8)` with angle `t · 10000^(−i/8)`; scores `q · k / 8`, causal softmax. MLP: GELU of the
//! trunk and expert halves, each projected down, plus the shared bias. LayerNorm: `(x − μ) / σ · γ + β`.

use std::collections::HashMap;
use std::sync::Arc;

use nb_pow::neuralhash::State;

/// One tensor of the state: its index and the scale of its entries.
#[derive(Clone, Copy)]
struct T {
    idx: usize,
    rows: usize,
    cols: usize,
    scale: f32,
}

struct Layer {
    ln1: (T, T),
    ln2: (T, T),
    qkv: (T, T),
    o: (T, T),
    fc1t: (T, T),
    fc2t: T,
    fc2b: T,
    fc1e: (T, T),
    fc2e: T,
}

/// A model state ready for inference on one lane.
pub struct Model {
    state: Arc<State>,
    lane: usize,
    d: usize,
    vocab: usize,
    context: usize,
    emb: T,
    head: T,
    lnf: (T, T),
    layers: Vec<Layer>,
    threads: usize,
}

/// The keys and values of the positions so far, per layer.
#[derive(Clone)]
pub struct Cache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

/// How tokens are chosen.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0: greedy (reproducible); otherwise the softmax temperature.
    pub temperature: f32,
    pub seed: u64,
}

/// A generated answer.
#[derive(Clone, Debug)]
pub struct Generation {
    pub tokens: Vec<u32>,
    /// True when the stop token ended it (false: `max_tokens` or the context length).
    pub stopped: bool,
}

/// SplitMix64: the sampler's random numbers (not consensus, not cryptographic).
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

impl Model {
    /// The model of `state` for `lane`.
    pub fn new(state: Arc<State>, lane: usize) -> Result<Model, String> {
        let profile = state.profile().clone();
        if lane >= profile.lanes() {
            return Err(format!("lane {lane} out of range ({} lanes)", profile.lanes()));
        }
        let by_name: HashMap<&str, usize> =
            profile.tensors().iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect();
        let get = |name: &str| -> Result<T, String> {
            let &idx = by_name.get(name).ok_or_else(|| format!("the profile has no tensor {name}"))?;
            let t = &profile.tensors()[idx];
            Ok(T { idx, rows: t.rows, cols: t.cols, scale: (2.0f32).powi(t.exp - 8) })
        };
        let pair = |a: &str, b: &str| -> Result<(T, T), String> { Ok((get(a)?, get(b)?)) };
        let mut layers = Vec::with_capacity(profile.layers());
        for l in 0..profile.layers() {
            let n = |s: &str| format!("l{l}.{s}");
            let x = |s: &str| format!("l{l}.x{lane}.{s}");
            layers.push(Layer {
                ln1: pair(&n("ln1.w"), &n("ln1.b"))?,
                ln2: pair(&n("ln2.w"), &n("ln2.b"))?,
                qkv: pair(&n("qkv.w"), &n("qkv.b"))?,
                o: pair(&n("o.w"), &n("o.b"))?,
                fc1t: pair(&n("fc1t.w"), &n("fc1t.b"))?,
                fc2t: get(&n("fc2t.w"))?,
                fc2b: get(&n("fc2.b"))?,
                fc1e: pair(&x("fc1e.w"), &x("fc1e.b"))?,
                fc2e: get(&x("fc2e.w"))?,
            });
        }
        let d = profile.width();
        if !d.is_multiple_of(64) {
            return Err("the width is not a multiple of the head width 64".into());
        }
        Ok(Model {
            emb: get("emb")?,
            head: get("head")?,
            lnf: pair("lnf.w", "lnf.b")?,
            d,
            vocab: profile.vocab(),
            context: profile.context(),
            layers,
            lane,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()).min(32),
            state,
        })
    }

    pub fn lane(&self) -> usize {
        self.lane
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// An empty cache.
    pub fn cache(&self) -> Cache {
        Cache { k: vec![Vec::new(); self.layers.len()], v: vec![Vec::new(); self.layers.len()], len: 0 }
    }

    fn w(&self, t: T) -> &[i16] {
        self.state.weights(t.idx)
    }

    /// `x · W` for `W` of `[rows][cols]`, split over threads by columns when it is large.
    fn matvec(&self, x: &[f32], t: T) -> Vec<f32> {
        let w = self.w(t);
        let (rows, cols) = (t.rows, t.cols);
        debug_assert_eq!(x.len(), rows);
        let part = |c0: usize, c1: usize| {
            let mut y = vec![0f32; c1 - c0];
            for (r, &xr) in x.iter().enumerate() {
                if xr == 0.0 {
                    continue;
                }
                let row = &w[r * cols + c0..r * cols + c1];
                for (yc, &wc) in y.iter_mut().zip(row) {
                    *yc += xr * wc as f32;
                }
            }
            y
        };
        let mut y = if rows * cols < (1 << 20) || self.threads == 1 {
            part(0, cols)
        } else {
            let step = cols.div_ceil(self.threads);
            std::thread::scope(|s| {
                let hs: Vec<_> =
                    (0..cols).step_by(step).map(|c0| s.spawn(move || part(c0, (c0 + step).min(cols)))).collect();
                hs.into_iter().flat_map(|h| h.join().expect("a matvec thread panicked")).collect::<Vec<f32>>()
            })
        };
        for v in &mut y {
            *v *= t.scale;
        }
        y
    }

    fn add_bias(&self, y: &mut [f32], b: T) {
        for (v, &bb) in y.iter_mut().zip(self.w(b)) {
            *v += bb as f32 * b.scale;
        }
    }

    fn layer_norm(&self, x: &[f32], (g, b): (T, T)) -> Vec<f32> {
        let n = x.len() as f32;
        let mu = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        let (gw, bw) = (self.w(g), self.w(b));
        x.iter().enumerate().map(|(i, &v)| (v - mu) * inv * gw[i] as f32 * g.scale + bw[i] as f32 * b.scale).collect()
    }

    fn rope(v: &mut [f32], pos: usize) {
        for i in 0..8 {
            let theta = pos as f32 * 10000f32.powf(-(i as f32) / 8.0);
            let (s, c) = theta.sin_cos();
            let (a, b) = (v[i], v[i + 8]);
            v[i] = a * c - b * s;
            v[i + 8] = b * c + a * s;
        }
    }

    /// The logits after `token` at the next position of `cache` (which it extends).
    pub fn step(&self, cache: &mut Cache, token: u32) -> Result<Vec<f32>, String> {
        let (d, pos) = (self.d, cache.len);
        if token as usize >= self.vocab {
            return Err(format!("token {token} out of the vocabulary"));
        }
        if pos >= self.context {
            return Err("the context is full".into());
        }
        let er = &self.w(self.emb)[token as usize * d..(token as usize + 1) * d];
        let mut h: Vec<f32> = er.iter().map(|&x| x as f32 * self.emb.scale).collect();
        for (l, ly) in self.layers.iter().enumerate() {
            let a = self.layer_norm(&h, ly.ln1);
            let m = self.layer_norm(&h, ly.ln2);
            let mut qkv = self.matvec(&a, ly.qkv.0);
            self.add_bias(&mut qkv, ly.qkv.1);
            for j in 0..d / 64 {
                Model::rope(&mut qkv[64 * j..64 * j + 64], pos);
                Model::rope(&mut qkv[d + 64 * j..d + 64 * j + 64], pos);
            }
            cache.k[l].extend_from_slice(&qkv[d..2 * d]);
            cache.v[l].extend_from_slice(&qkv[2 * d..3 * d]);
            let (ks, vs) = (&cache.k[l], &cache.v[l]);
            let mut att = vec![0f32; d];
            let mut sc = vec![0f32; pos + 1];
            for j in 0..d / 64 {
                let q = &qkv[64 * j..64 * j + 64];
                for (t, s) in sc.iter_mut().enumerate() {
                    let k = &ks[t * d + 64 * j..t * d + 64 * j + 64];
                    *s = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / 8.0;
                }
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0f32;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    z += *s;
                }
                let o = &mut att[64 * j..64 * j + 64];
                for (t, &p) in sc.iter().enumerate() {
                    let v = &vs[t * d + 64 * j..t * d + 64 * j + 64];
                    for (oc, &vc) in o.iter_mut().zip(v) {
                        *oc += p / z * vc;
                    }
                }
            }
            let mut attn = self.matvec(&att, ly.o.0);
            self.add_bias(&mut attn, ly.o.1);
            let mut ut = self.matvec(&m, ly.fc1t.0);
            self.add_bias(&mut ut, ly.fc1t.1);
            let mut ue = self.matvec(&m, ly.fc1e.0);
            self.add_bias(&mut ue, ly.fc1e.1);
            ut.iter_mut().for_each(|x| *x = gelu(*x));
            ue.iter_mut().for_each(|x| *x = gelu(*x));
            let mut mlp = self.matvec(&ut, ly.fc2t);
            let me = self.matvec(&ue, ly.fc2e);
            self.add_bias(&mut mlp, ly.fc2b);
            for (((hv, a), m), e) in h.iter_mut().zip(&attn).zip(&mlp).zip(&me) {
                *hv += a + m + e;
            }
        }
        cache.len += 1;
        let hf = self.layer_norm(&h, self.lnf);
        Ok(self.matvec(&hf, self.head))
    }

    /// Generates up to `max_tokens` after `prompt`, stopping at `stop`. The prompt is cut from the front to leave room
    /// for the answer within the context length.
    pub fn generate(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        stop: u32,
        sampling: Sampling,
    ) -> Result<Generation, String> {
        let max_tokens = max_tokens.min(self.context.saturating_sub(1)).max(1);
        let keep = self.context.saturating_sub(max_tokens).max(1);
        let prompt = if prompt.len() > keep { &prompt[prompt.len() - keep..] } else { prompt };
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        let mut cache = self.cache();
        let mut logits = Vec::new();
        for &t in prompt {
            logits = self.step(&mut cache, t)?;
        }
        let mut rng = Rng(sampling.seed);
        let mut out = Vec::new();
        while out.len() < max_tokens {
            let next = pick(&logits, sampling.temperature, &mut rng);
            if next == stop {
                return Ok(Generation { tokens: out, stopped: true });
            }
            out.push(next);
            if cache.len >= self.context {
                break;
            }
            logits = self.step(&mut cache, next)?;
        }
        Ok(Generation { tokens: out, stopped: false })
    }

    /// The natural-log probability of each token of `tokens[1..]` given the ones before it (`tokens` within the context
    /// length).
    pub fn log_probs(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut cache = self.cache();
        let mut out = Vec::with_capacity(tokens.len().saturating_sub(1));
        for w in tokens.windows(2) {
            let logits = self.step(&mut cache, w[0])?;
            out.push(log_softmax_at(&logits, w[1] as usize));
        }
        Ok(out)
    }
}

/// `log softmax(logits)[i]`.
pub fn log_softmax_at(logits: &[f32], i: usize) -> f32 {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = logits.iter().map(|&x| (x - mx).exp()).sum();
    logits[i] - mx - z.ln()
}

fn pick(logits: &[f32], temperature: f32, rng: &mut Rng) -> u32 {
    if temperature <= 0.0 {
        let mut best = 0;
        for (i, &x) in logits.iter().enumerate() {
            if x > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f32> = logits.iter().map(|&x| ((x - mx) / temperature).exp()).collect();
    let total: f32 = p.iter().sum();
    let mut r = rng.next_f32() * total;
    for (i, &pi) in p.iter().enumerate() {
        r -= pi;
        if r <= 0.0 {
            return i as u32;
        }
    }
    (p.len() - 1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use nb_pow::neuralhash::Profile;

    fn regtest_model() -> Model {
        let text =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../params/regtest/profile_R.txt"))
                .expect("profile R");
        let profile = Profile::parse(&text).expect("profile R parses");
        Model::new(Arc::new(State::genesis(profile, &[7u8; 32])), 0).expect("model")
    }

    #[test]
    fn greedy_generation_is_reproducible_and_bounded() {
        let m = regtest_model();
        let s = Sampling { temperature: 0.0, seed: 1 };
        let a = m.generate(&[2, 10, 20], 12, u32::MAX, s).unwrap();
        let b = m.generate(&[2, 10, 20], 12, u32::MAX, s).unwrap();
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.tokens.len(), 12);
        assert!(a.tokens.iter().all(|&t| (t as usize) < m.vocab()));
    }

    #[test]
    fn log_probs_are_probabilities() {
        let m = regtest_model();
        let lp = m.log_probs(&[2, 5, 6, 7]).unwrap();
        assert_eq!(lp.len(), 3);
        assert!(lp.iter().all(|&x| x <= 0.0 && x.is_finite()));
    }
}
