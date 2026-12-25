//! The NeuralHash test vectors, generated through this wrapper: the same
//! scenarios as `pow/tests/gen_neuralhash_vectors.c` (the integer NeuralHash rules). The node's
//! `--neuralhash-selftest` and the tests compare the result with `vectors/neuralhash/R.txt`, `R_s1.txt` and
//! `R_s2.txt`.

use std::fmt::Write;
use std::sync::Arc;

use super::{Attempt, Dataset, GradSum, Profile, RES_E_MIN, State};

/// The pinned vector files.
pub const R_TXT: &str = include_str!("../../../../../vectors/neuralhash/R.txt");
pub const R_S1_TXT: &str = include_str!("../../../../../vectors/neuralhash/R_s1.txt");
pub const R_S2_TXT: &str = include_str!("../../../../../vectors/neuralhash/R_s2.txt");

pub const PROFILE_R: &str = include_str!("../../../../../vectors/neuralhash/profile_R.txt");
const PROFILE_STACK: &str = include_str!("../../../../../vectors/neuralhash/profile_R_stack4.txt");
pub const PROFILE_R_LANES2: &str = PROFILE_LANES;
const PROFILE_LANES: &str = include_str!("../../../../../vectors/neuralhash/profile_R_lanes2.txt");

/// A vector variant: `R`, `R_s1` or `R_s2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    R,
    S1,
    S2,
}

struct Cfg {
    name: &'static str,
    gclip: i64,
    step_mul: i64,
    res_e_min: i32,
    res_e_init: i32,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn test_key(x: &str, s: u32, k: u32) -> [u8; 32] {
    let mut b = b"nb-test-".to_vec();
    b.extend_from_slice(x.as_bytes());
    b.extend_from_slice(&s.to_le_bytes());
    b.extend_from_slice(&k.to_le_bytes());
    *blake3::hash(&b).as_bytes()
}

fn state_line(out: &mut String, scen: &str, label: &str, st: &State) {
    writeln!(out, "state {scen} {label} res_e {} {}", st.res_e(), hex(&st.vector_hash())).unwrap();
}

/// One step: the attempts `(label, dataset, lane, k)` on `st`, printed with their checks, then the model step.
/// Returns the summed old-delta failures.
fn run_step(
    out: &mut String,
    scen: &str,
    s: u32,
    st: &mut State,
    atts: &[(&str, &Dataset, usize, u32)],
    c: &Cfg,
    hp: u32,
) -> i64 {
    let mut sum = GradSum::new(st.profile());
    let mut old = 0;
    for &(x, ds, lane, k) in atts {
        let a: Attempt = st.attempt_checked(ds, &test_key(x, s, k), lane, c.gclip);
        writeln!(
            out,
            "attempt {x} {s} {k} lane {lane} j {} mask {} hmax {} rsat {} digest {} ticket {}",
            a.record(),
            hex(&a.mask_hash()),
            a.hmax(),
            a.rsat(),
            hex(&a.digest()),
            hex(&a.ticket())
        )
        .unwrap();
        assert!(a.dsrow_ok(), "dS row-sum bound failed on attempt {x} {s} {k}");
        writeln!(out, "check {x} {s} {k} dsrow ok rmax {}", a.rmax()).unwrap();
        old += a.olddelta_fails();
        sum.add(&a);
    }
    st.step_with(&sum, hp, c.step_mul, c.res_e_min);
    state_line(out, scen, &s.to_string(), st);
    old
}

#[allow(clippy::too_many_arguments)]
fn steps_on(
    out: &mut String,
    scen: &str,
    s: u32,
    st: &mut State,
    ds: &Dataset,
    lanes: &[usize],
    c: &Cfg,
    hp: u32,
) -> i64 {
    let atts: Vec<(&str, &Dataset, usize, u32)> =
        lanes.iter().enumerate().map(|(k, &l)| (scen, ds, l, k as u32)).collect();
    run_step(out, scen, s, st, &atts, c, hp)
}

/// A one-record dataset with record `r` of `ds`.
fn one_record(ds: &Dataset, r: usize) -> Dataset {
    let (t, mb) = (ds.t, (ds.t + 1).div_ceil(8));
    Dataset::new(
        t,
        ds.tok.as_slice()[r * (t + 1)..(r + 1) * (t + 1)].to_vec(),
        ds.mask.as_slice()[r * mb..(r + 1) * mb].to_vec(),
    )
}

/// The text of `R.txt`, `R_s1.txt` or `R_s2.txt`.
pub fn generate(v: Variant) -> String {
    let c = match v {
        Variant::R => Cfg { name: "R", gclip: 32767, step_mul: 1, res_e_min: RES_E_MIN, res_e_init: RES_E_MIN },
        Variant::S1 => Cfg { name: "R_s1", gclip: 64, step_mul: 512, res_e_min: RES_E_MIN, res_e_init: RES_E_MIN },
        // Test values (the integer NeuralHash rules allows changing them so that all four events occur).
        Variant::S2 => Cfg { name: "R_s2", gclip: 64, step_mul: 512, res_e_min: -34, res_e_init: 8 },
    };
    let (pr, pb, pc) = (
        Profile::parse(PROFILE_R).unwrap(),
        Profile::parse(PROFILE_STACK).unwrap(),
        Profile::parse(PROFILE_LANES).unwrap(),
    );
    let ds = Dataset::test(&pr, 16);
    let mut out = String::new();
    writeln!(
        out,
        "nb-neuralhash-vectors 2\nvariant {} gclip {} step_mul {} res_e_min {} res_e_init {}",
        c.name, c.gclip, c.step_mul, c.res_e_min, c.res_e_init
    )
    .unwrap();
    let mut a = State::genesis(Arc::clone(&pr), blake3::hash(b"nb-test-genesis").as_bytes());
    a.calibrate(&ds);
    let g: Vec<String> = (0..pr.tensors().len()).map(|i| a.gexp(i).to_string()).collect();
    writeln!(out, "gexp {}", g.join(" ")).unwrap();
    a.set_res_e(c.res_e_init);
    state_line(&mut out, "A", "init", &a);
    for (s, &n) in [4usize, 1, 3, 4, 2, 4].iter().enumerate() {
        steps_on(&mut out, "A", s as u32, &mut a, &ds, &vec![0; n], &c, s as u32);
    }
    if v == Variant::S2 {
        return out;
    }
    // B: stack to 4 layers.
    let mut b = a.grow(pb).unwrap();
    state_line(&mut out, "B", "init", &b);
    for s in 0..2 {
        steps_on(&mut out, "B", s, &mut b, &ds, &[0, 0, 0], &c, s);
    }
    // C: split to 2 lanes.
    let mut cc = a.grow(pc).unwrap();
    state_line(&mut out, "C", "init", &cc);
    steps_on(&mut out, "C", 0, &mut cc, &ds, &[0, 1, 0, 1], &c, 6);
    // D: coverage records, one step of six attempts.
    let (dm, dz, mut dv) = (one_record(&ds, 3), one_record(&ds, 5), one_record(&ds, 0));
    let t = pr.context();
    let dt = dv.tok.owned_mut();
    assert!(dt.len() > t, "a record holds T + 1 tokens");
    for (i, tok) in dt.iter_mut().enumerate().take(t + 1) {
        *tok = if i < 250 { (128 * (i % 4) + i / 4) as u16 } else { 0 };
    }
    for i in 250..=t {
        dt[i] = dt[1];
    }
    dv.mask.owned_mut().iter_mut().for_each(|m| *m = 0xff);
    let mut d = a.clone();
    state_line(&mut out, "D", "init", &d);
    let atts = [
        ("D-mask", &dm, 0, 0),
        ("D-mask", &dm, 0, 1),
        ("D-zero", &dz, 0, 0),
        ("D-zero", &dz, 0, 1),
        ("D-vocab", &dv, 0, 0),
        ("D-vocab", &dv, 0, 1),
    ];
    run_step(&mut out, "D", 0, &mut d, &atts, &c, 6);
    if v == Variant::S1 {
        return out;
    }
    // E: a large common key component.
    let mut e = a.clone();
    let dd = pr.width();
    for l in 0..pr.layers() {
        let wi = pr.tensors().iter().position(|x| x.name == format!("l{l}.qkv.w")).unwrap();
        let bi = pr.tensors().iter().position(|x| x.name == format!("l{l}.qkv.b")).unwrap();
        let mut w = e.weights(wi).to_vec();
        let mut bias = e.weights(bi).to_vec();
        for col in dd..2 * dd {
            for k in 0..dd {
                let x = &mut w[k * 3 * dd + col];
                *x = (*x as i32 + 32).div_euclid(64) as i16;
            }
            if (col - dd) % 64 >= 16 {
                bias[col] = 32767;
            }
        }
        let (mw, mb) = (e.momentum(wi).to_vec(), e.momentum(bi).to_vec());
        let (gw, gb) = (e.gexp(wi), e.gexp(bi));
        e.set_tensor(wi, &w, Some(&mw), gw).unwrap();
        e.set_tensor(bi, &bias, Some(&mb), gb).unwrap();
    }
    state_line(&mut out, "E", "init", &e);
    let old = steps_on(&mut out, "E", 0, &mut e, &ds, &[0, 0, 0, 0], &c, 6);
    assert!(old >= 1, "scenario E does not reject the old delta rule");
    writeln!(out, "check E olddelta fails {old}").unwrap();
    out
}

/// The pinned text of a variant.
pub fn pinned(v: Variant) -> &'static str {
    match v {
        Variant::R => R_TXT,
        Variant::S1 => R_S1_TXT,
        Variant::S2 => R_S2_TXT,
    }
}
