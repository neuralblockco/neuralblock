//! Replays `vectors/neuralhash/R.txt`, `R_s1.txt` and `R_s2.txt` through the Rust wrapper: the same scenarios as
//! `pow/tests/gen_neuralhash_vectors.c`, compared line by line.

use std::sync::Arc;

use super::vectors::{PROFILE_R, Variant, generate, pinned};
use super::{Dataset, GradSum, Profile, RES_E_MIN, State, Store, file_id, res_e_next};

fn same_lines(v: Variant) {
    let (got, want) = (generate(v), pinned(v));
    for (i, (a, b)) in got.lines().zip(want.lines()).enumerate() {
        assert_eq!(a, b, "{v:?} line {}", i + 1);
    }
    assert_eq!(got, want);
}

#[test]
fn vectors_r() {
    same_lines(Variant::R);
}

#[test]
fn vectors_r_s1() {
    same_lines(Variant::S1);
}

#[test]
fn vectors_r_s2() {
    same_lines(Variant::S2);
}

#[test]
fn residual_exponent() {
    assert_eq!(res_e_next(-16, 0, RES_E_MIN), -16);
    assert_eq!(res_e_next(-16, 1, RES_E_MIN), -16);
    assert_eq!(res_e_next(0, 1 << 28, RES_E_MIN), 0);
    assert_eq!(res_e_next(0, (1 << 28) + 1, RES_E_MIN), 1);
    let p = Profile::parse(PROFILE_R).unwrap();
    let ds = Dataset::test(&p, 4);
    let mut s = State::genesis(Arc::clone(&p), &[5u8; 32]);
    assert_eq!(s.res_e(), RES_E_MIN);
    s.calibrate(&ds);
    let a = s.attempt(&ds, &[2; 32], 0);
    let mut sum = GradSum::new(&p);
    sum.add(&a);
    let before = s.model_root();
    let mut t = s.clone();
    t.step(&GradSum::new(&p), 0, 1);
    assert_eq!(t.model_root(), before, "a step without attempts changes nothing");
    assert!((0..p.tensors().len()).all(|i| s.u_last(i).iter().all(|&u| u == 0)), "u_last is 0 at genesis");
    s.step(&sum, 0, 1);
    assert_eq!(s.res_e(), res_e_next(RES_E_MIN, a.hmax(), RES_E_MIN));
    assert!(s.u_last(0).iter().any(|&u| u != 0), "a step records the update it applied");
    assert_eq!(s.clone().u_last(0), s.u_last(0), "copies keep u_last");
    let mut r = s.clone();
    r.set_res_e(s.res_e() + 1);
    assert_ne!(r.model_root(), s.model_root(), "model_root covers res_e");
    assert_ne!(r.weights_id(), s.weights_id(), "weights_id covers res_e");
}

#[test]
fn weights_roundtrip() {
    let p = Profile::parse(PROFILE_R).unwrap();
    let ds = Dataset::test(&p, 4);
    let mut s = State::genesis(Arc::clone(&p), &[3u8; 32]);
    s.calibrate(&ds);
    let w: Vec<Vec<i16>> = (0..p.tensors().len()).map(|i| s.weights(i).to_vec()).collect();
    let g: Vec<i32> = (0..p.tensors().len()).map(|i| s.gexp(i)).collect();
    let r = State::from_weights(Arc::clone(&p), &w, &g, s.res_e()).unwrap();
    assert_eq!(r.weights_id(), s.weights_id());
    assert_eq!(r.attempt(&ds, &[1; 32], 0).ticket(), s.attempt(&ds, &[1; 32], 0).ticket());
    assert!(State::from_weights(p, &w[1..], &g[1..], RES_E_MIN).is_err());
}

#[test]
fn clone_and_model_root() {
    let p = Profile::parse(PROFILE_R).unwrap();
    let s = State::genesis(Arc::clone(&p), &[7u8; 32]);
    let c = s.clone();
    assert_eq!(s.vector_hash(), c.vector_hash());
    assert_eq!(s.model_root(), c.model_root());
    assert_ne!(s.model_root(), State::genesis(p, &[8u8; 32]).model_root());
}

#[test]
fn lane_file_roundtrip() {
    let p = Profile::parse(PROFILE_R).unwrap();
    let ds = Dataset::test(&p, 3);
    let mut bytes = Vec::new();
    let mb = (p.context() + 1).div_ceil(8);
    for r in 0..3 {
        for i in 0..=p.context() {
            bytes.extend_from_slice(&ds.tok.as_slice()[r * (p.context() + 1) + i].to_le_bytes());
        }
        bytes.extend_from_slice(&ds.mask.as_slice()[r * mb..(r + 1) * mb]);
    }
    assert_eq!(bytes.len(), 3 * p.record_bytes());
    let back = Dataset::from_file(&bytes, p.context(), p.vocab()).unwrap();
    assert_eq!((back.tok.as_slice(), back.mask.as_slice()), (ds.tok.as_slice(), ds.mask.as_slice()));
    assert!(Dataset::from_file(&bytes[1..], p.context(), p.vocab()).is_err());
}

// 1.01: the canonical coded update decodes back, `u_last` packs losslessly, and the coder's sizes are what the cap
// counts.
#[test]
fn coded_update_round_trip() {
    use super::bind::{code_tensor, decode_tensor};
    use super::roots::{CHUNK, pack_u, unpack_u};
    let mut x = 7u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for &n in &[0usize, 1, 5, 4096, CHUNK, CHUNK + 3, 2 * CHUNK + 17] {
        for mode in 0..4 {
            let p: Vec<i8> = (0..n).map(|_| (next() % 3) as i8 - 1).collect();
            let u: Vec<i8> = match mode {
                0 => vec![0; n],                                                        // all zero
                1 => p.clone(),                                                         // repeats the prediction
                2 => (0..n).map(|_| (next() % 3) as i8 - 1).collect(),                  // dense random
                _ => (0..n).map(|i| if next() % 50 == 0 { p[i] } else { 0 }).collect(), // sparse
            };
            let bytes = code_tensor(&u, &p);
            assert_eq!(decode_tensor(&bytes, &p).as_deref(), Some(&u[..]), "n {n} mode {mode}");
            if n > 0 {
                let mut bad = bytes.clone();
                bad.push(0);
                assert_eq!(decode_tensor(&bad, &p), None, "trailing byte");
            }
        }
        let u: Vec<i8> = (0..n).map(|_| (next() % 3) as i8 - 1).collect();
        assert_eq!(unpack_u(&pack_u(&u), n).as_deref(), Some(&u[..]));
    }
    assert_eq!(unpack_u(&[0b10], 1), None, "the unused pattern 10");
    assert_eq!(unpack_u(&[0b0100], 1), None, "nonzero padding");
}

// 1.01: model_root covers M32 and u_last, weights_root covers W16 and u_last but not M32; a step moves both.
#[test]
fn chunked_roots() {
    let p = Profile::parse(PROFILE_R).unwrap();
    let ds = Dataset::test(&p, 4);
    let mut s = State::genesis(Arc::clone(&p), &[5u8; 32]);
    s.calibrate(&ds);
    let (mr, wr) = (s.model_root(), s.weights_root());
    let mut t = s.clone();
    let m: Vec<i32> = t.momentum(0).iter().map(|x| x + 1).collect();
    let w = t.weights(0).to_vec();
    t.set_tensor(0, &w, Some(&m), s.gexp(0)).unwrap();
    assert_ne!(t.model_root(), mr, "model_root covers M32");
    assert_eq!(t.weights_root(), wr, "weights_root does not cover M32");
    let mut u = t.u_last(1).to_vec();
    u[0] = 1;
    t.set_u_last(1, &u).unwrap();
    assert_ne!(t.weights_root(), wr, "weights_root covers u_last");
    let mut sum = GradSum::new(&p);
    sum.add(&s.attempt(&ds, &[3; 32], 0));
    let mut stepped = s.clone();
    let rho = stepped.step_capped(&sum, 0, 1, u64::MAX);
    assert_eq!(rho, 128, "no fallback under an unbounded cap");
    let mut plain = s.clone();
    plain.step(&sum, 0, 1);
    assert_eq!(stepped.model_root(), plain.model_root(), "the capped step is the step when the cap does not bind");
    assert_ne!(stepped.weights_root(), wr);
}

// 1.01: the fallback ladder stops at the first ratio that fits, and the coded update then decodes to the applied u.
#[test]
fn download_cap_fallback() {
    use super::bind::{code_tensor, decode_tensor};
    let p = Profile::parse(PROFILE_R).unwrap();
    let ds = Dataset::test(&p, 4);
    let mut s = State::genesis(Arc::clone(&p), &[5u8; 32]);
    s.calibrate(&ds);
    let mut sum = GradSum::new(&p);
    for k in 0..3u8 {
        sum.add(&s.attempt(&ds, &[k; 32], 0));
    }
    let full = s.delta_sizes(&sum, 128)[0];
    let none = s.delta_sizes(&sum, 0)[0];
    assert!(none < full, "dropping updates shrinks the code");
    let cap = (full + none) / 2;
    let mut t = s.clone();
    let rho = t.step_capped(&sum, 0, 1, cap);
    assert!(rho < 128, "the cap binds");
    assert!(s.delta_sizes(&sum, rho)[0] <= cap, "the applied ratio fits");
    for (i, _) in p.tensors().iter().enumerate() {
        let (u, prev) = (t.u_last(i), s.u_last(i));
        assert_eq!(decode_tensor(&code_tensor(u, prev), prev).as_deref(), Some(u));
    }
}

// 1.01: a bound sum's root, proofs and the empty sum.
#[test]
fn bound_sum_proofs() {
    use super::bind::{BoundSum, verify_proof};
    let p = Profile::parse(PROFILE_R).unwrap();
    let ds = Dataset::test(&p, 4);
    let mut s = State::genesis(Arc::clone(&p), &[5u8; 32]);
    s.calibrate(&ds);
    assert_eq!(BoundSum::empty().root(), [0; 32]);
    let mut sum = GradSum::new(&p);
    sum.add(&s.attempt(&ds, &[9; 32], 0));
    let b = BoundSum::of_sum(&p, &sum);
    assert_eq!(b.leaves(), BoundSum::chunks_of(&p));
    let root = b.root();
    for c in [0, b.leaves() / 2, b.leaves() - 1] {
        let proof = b.proof(c).unwrap();
        assert!(verify_proof(&proof, b.leaves(), &root));
        let mut bad = proof.clone();
        bad[8] ^= 1;
        assert!(!verify_proof(&bad, b.leaves(), &root));
    }
    let copy = BoundSum::from_entries(b.leaves(), b.entries()).unwrap();
    assert_eq!(copy.root(), root);
    // A bound attempt differs from an unbound one, and level 2 from level 1.
    let (a0, a1, a2) = (
        s.attempt(&ds, &[1; 32], 0),
        s.attempt_bound(&ds, &[1; 32], 0, 1, &b),
        s.attempt_bound(&ds, &[1; 32], 0, 2, &b),
    );
    assert_ne!(a0.ticket(), a1.ticket());
    assert_eq!(a0.digest(), a1.digest(), "level 1 binds the ticket only");
    assert_ne!(a1.digest(), a2.digest(), "level 2 changes the masks of layers 1 and up");
}

// 1.01: the Rust roots (parallel) agree with the C reference's, for one lane and two, before and after a step; a
// weights-only state has the same weights root and takes the coded update to the stepped weights.
#[test]
fn roots_match_the_reference_and_weights_only_states() {
    use super::bind::{code_tensor, decode_tensor};
    let p = Profile::parse(PROFILE_R).unwrap();
    let ds = Dataset::test(&p, 4);
    let mut s = State::genesis(Arc::clone(&p), &[5u8; 32]);
    s.calibrate(&ds);
    let mut sum = GradSum::new(&p);
    for k in 0..3u8 {
        sum.add(&s.attempt(&ds, &[k; 32], 0));
    }
    let mut t = s.clone();
    t.step(&sum, 0, 1);
    for st in [&s, &t] {
        assert_eq!(st.model_root(), st.model_root_reference());
        assert_eq!(st.weights_root(), st.weights_root_reference());
    }
    let p2 = Profile::parse(super::vectors::PROFILE_R_LANES2).unwrap();
    let split = t.grow(Arc::clone(&p2)).unwrap();
    assert_eq!(split.weights_root(), split.weights_root_reference(), "two expert roots");
    assert_eq!(split.model_root(), split.model_root_reference());

    let w = s.weights_only();
    assert!(w.is_weights_only() && w.momentum(0).is_empty());
    assert_eq!(w.weights_root(), s.weights_root());
    assert_eq!(w.weights_id(), s.weights_id());
    assert_eq!(w.attempt(&ds, &[7; 32], 0).ticket(), s.attempt(&ds, &[7; 32], 0).ticket(), "attempts read no M32");
    let u: Vec<Option<Vec<i8>>> =
        (0..p.tensors().len()).map(|i| decode_tensor(&code_tensor(t.u_last(i), s.u_last(i)), s.u_last(i))).collect();
    let mut applied = w.clone();
    assert!(applied.is_weights_only(), "a clone stays weights-only");
    applied.apply_update(&u, 0, t.res_e()).unwrap();
    assert_eq!(applied.weights_root(), t.weights_root(), "the coded update gives the stepped weights");
    assert_eq!(applied.weights_root_reference(), t.weights_root());
}

// 1.01: an attempt whose bound-sum chunks are fetched one by one gives the ticket of the attempt with the held sum;
// a failed fetch is reported.
#[test]
fn fetched_bound_sum_equals_held() {
    use super::bind::BoundSum;
    let p = Profile::parse(PROFILE_R).unwrap();
    let ds = Dataset::test(&p, 4);
    let mut s = State::genesis(Arc::clone(&p), &[5u8; 32]);
    s.calibrate(&ds);
    let mut sum = GradSum::new(&p);
    sum.add(&s.attempt(&ds, &[9; 32], 0));
    let b = BoundSum::of_sum(&p, &sum);
    let mut t = s.clone();
    t.step(&sum, 0, 1);
    let w = t.weights_only();
    for level in [1u8, 2] {
        let held = t.attempt_bound(&ds, &[4; 32], 0, level, &b);
        let mut asked = Vec::new();
        let mut fetch = |c: u64| {
            asked.push(c);
            b.chunk_bytes(c)
        };
        let got = w.attempt_fetch(&ds, &[4; 32], 0, level, b.leaves(), &mut fetch);
        assert!(!got.bind_failed());
        assert_eq!(got.ticket(), held.ticket(), "level {level}");
        assert_eq!(asked.len(), if level == 2 { 12 } else { 4 });
        let (a, c) = held.bind_positions();
        let want: Vec<u64> = if level == 2 {
            a.iter().chain(c.iter()).map(|&x| x as u64).collect()
        } else {
            c.iter().map(|&x| x as u64).collect()
        };
        assert_eq!(asked, want);
    }
    let mut n = 0;
    let mut failing = |c: u64| {
        n += 1;
        if n == 3 { None } else { b.chunk_bytes(c) }
    };
    assert!(w.attempt_fetch(&ds, &[4; 32], 0, 2, b.leaves(), &mut failing).bind_failed());
}

/// A lane file of `n` records of context `t` with pseudo-random tokens below `v` and mask bytes.
fn lane_bytes(n: usize, t: usize, v: u16, seed: u8) -> Vec<u8> {
    let mb = (t + 1).div_ceil(8);
    let ks = blake3::Hasher::new().update(&[seed]).finalize_xof().fill_vec(n * (2 * (t + 1) + mb));
    let mut out = Vec::with_capacity(ks.len());
    for r in 0..n {
        let rec = &ks[r * (2 * (t + 1) + mb)..(r + 1) * (2 * (t + 1) + mb)];
        for i in 0..=t {
            out.extend_from_slice(&(u16::from_le_bytes([rec[2 * i], rec[2 * i + 1]]) % v).to_le_bytes());
        }
        out.extend_from_slice(&rec[2 * (t + 1)..]);
    }
    out
}

trait FillVec {
    fn fill_vec(self, n: usize) -> Vec<u8>;
}
impl FillVec for blake3::OutputReader {
    fn fill_vec(mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.fill(&mut v);
        v
    }
}

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("nb-pow-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn memory_mapped_lane_matches_the_in_memory_loader() {
    let (t, n, v) = (63usize, 257usize, 1000u16);
    let bytes = lane_bytes(n, t, v, 7);
    let dir = scratch("mmap");
    let path = dir.join("lane.bin");
    std::fs::write(&path, &bytes).unwrap();
    let owned = Dataset::from_file(&bytes, t, v as usize).unwrap();
    for pass in 0..2 {
        // pass 0 writes the split cache, pass 1 maps the existing one
        let mapped = Dataset::open_lane(&path, t, v as usize, None).unwrap();
        assert!(matches!(mapped.tok, Store::Mapped(..)), "pass {pass}: the dataset is memory-mapped");
        assert_eq!(mapped.records(), n);
        assert_eq!(mapped.max_token(), owned.max_token());
        assert_eq!(mapped.to_file(), bytes, "pass {pass}: records and masks are byte-identical");
        assert_eq!(mapped.id(), *blake3::hash(&bytes).as_bytes(), "the id is the lane file's BLAKE3");
        assert_eq!(mapped.tok.as_slice(), owned.tok.as_slice());
        assert_eq!(mapped.mask.as_slice(), owned.mask.as_slice());
    }
    assert_eq!(file_id(&path).unwrap(), *blake3::hash(&bytes).as_bytes());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_damaged_split_cache_is_rebuilt_never_used() {
    let (t, n, v) = (31usize, 100usize, 500u16);
    let bytes = lane_bytes(n, t, v, 9);
    let dir = scratch("damaged");
    let path = dir.join("lane.bin");
    std::fs::write(&path, &bytes).unwrap();
    let id = *blake3::hash(&bytes).as_bytes();
    Dataset::open_lane(&path, t, v as usize, Some(id)).unwrap();
    let hex: String = id.iter().map(|b| format!("{b:02x}")).collect();
    for ext in ["tok", "mask"] {
        let p = dir.join(".nbcache").join(format!("{hex}.{ext}"));
        let mut c = std::fs::read(&p).unwrap();
        c[17] ^= 0x40; // one flipped bit, same size
        std::fs::write(&p, &c).unwrap();
        let ds = Dataset::open_lane(&path, t, v as usize, Some(id)).unwrap();
        assert_eq!(ds.to_file(), bytes, "a {ext} cache with a flipped bit is detected and rebuilt from the lane file");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn memory_mapped_lane_refuses_bad_files() {
    let (t, n) = (31usize, 10usize);
    let dir = scratch("refuse");
    let path = dir.join("lane.bin");
    std::fs::write(&path, lane_bytes(n, t, 1000, 3)).unwrap();
    let err = Dataset::open_lane(&path, t, 10, None).err().unwrap();
    assert!(err.contains("beyond the vocabulary"), "a token at or beyond V is refused: {err}");
    let mut short = std::fs::read(&path).unwrap();
    short.pop();
    std::fs::write(&path, &short).unwrap();
    assert!(
        Dataset::open_lane(&path, t, 1000, None).is_err(),
        "a size that is not a whole number of records is refused"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
