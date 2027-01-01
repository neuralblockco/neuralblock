//! Linux-only measurement of one S6 state. No network, private data or live node.
use nb_pow::neuralhash::{Profile, State, roots::WeightDigest};
use std::time::Instant;
fn rss(step: &str) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    println!(
        "{step} {}",
        status
            .lines()
            .filter(|s| s.starts_with("VmRSS:") || s.starts_with("RssAnon:") || s.starts_with("VmHWM:"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}
fn main() {
    let p = Profile::parse(include_str!("../../../../params/mainnet/profile_S6.txt")).unwrap();
    let s = State::genesis(p.clone(), &[5; 32]);
    let root = s.weights_root();
    let id = s.weights_id();
    let start = Instant::now();
    let w = s.weights_only();
    assert_eq!(w.disk_backed(), std::env::var_os("NB_LEDGER_CACHE_DIR").is_some());
    drop(s);
    let digest = WeightDigest::of(&w);
    assert_eq!(root, digest.weights_root());
    w.cool_weights();
    println!("mapped={} digest={} initial_ms={}", w.disk_backed(), digest.encode().len(), start.elapsed().as_millis());
    rss("retained");
    let start = Instant::now();
    let copy = w.clone();
    assert_eq!(copy.weights_root(), root);
    assert_eq!(copy.weights_id(), id);
    copy.cool_weights();
    w.cool_weights();
    println!("copy_verify_ms={}", start.elapsed().as_millis());
    rss("pair");
    assert!(w.disk_backed() && copy.disk_backed());
    let mut states = vec![w, copy];
    for _ in 2..6 {
        let copy = states.last().unwrap().clone();
        assert!(copy.disk_backed());
        states.last().unwrap().cool_weights();
        copy.cool_weights();
        states.push(copy);
    }
    for i in [5, 0, 3, 1, 4, 2] {
        assert_eq!(states[i].weights_root(), root);
        assert_eq!(states[i].weights_id(), id);
        states[i].cool_weights();
        println!("verified state {i}");
    }
    rss("six");
    std::hint::black_box(states);
}
