//! Regression tests (set C): the documented input domain of `Params::next_bits`.

use nb_difficulty::{HALF_LIFE, Params, TARGET_SPACING};

fn params() -> Params {
    Params {
        spacing: TARGET_SPACING,
        half_life: HALF_LIFE,
        pow_limit_bits: 0xE8FF_FFFF,
        anchor_bits: 0xE8FF_FFFF,
        anchor_time: 1_800_000_000,
    }
}

// `Params::next_bits` doc: "Errors only on invalid parameters; any counts and times are accepted." Extreme counts and
// times must clamp (to the pow limit or the minimum target), never panic.
#[test]
fn extreme_inputs_clamp_instead_of_panicking() {
    let p = params();
    for (h, t) in [(u64::MAX, 0u64), (0, u64::MAX), (u64::MAX, u64::MAX), (1 << 40, 1_800_000_000)] {
        let r = std::panic::catch_unwind(|| p.next_bits(h, t));
        assert!(r.is_ok(), "next_bits({h}, {t}) panicked");
    }
    // Far ahead of the schedule: the smallest compact target; far behind: the pow limit.
    assert_eq!(p.next_bits(u64::MAX, 0).unwrap(), nb_difficulty::MIN_TARGET_BITS);
    assert_eq!(p.next_bits(0, u64::MAX).unwrap(), 0xE8FF_FFFF);
}

// A drift far behind schedule but inside the precondition clamps to the pow limit.
#[test]
fn large_but_bounded_drift_clamps_to_the_limit() {
    let p = params();
    assert_eq!(p.next_bits(1, 1_800_000_000 + 400 * 86_400).unwrap(), 0xE8FF_FFFF);
}
