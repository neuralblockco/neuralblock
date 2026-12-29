//! Regression tests (set C): lane files and the vocabulary range the C reference and the CUDA kernels index with.

use nb_pow::neuralhash::{ANY_VOCAB, Dataset, Profile};

const PROFILE_R: &str = include_str!("../../../../params/regtest/profile_R.txt");

// the integer NeuralHash rules: the tokens of a record index the embedding rows and the head columns (V of them).
// The C reference reads emb[tok * d + c] and cnt[tok] (pow/ref/neuralhash.c, nh_attempt_ex) and the CUDA path
// ycnt[z * V + y] and w8f[y * d + k] with no range check, so a lane file with a token >= V must be refused when it is
// loaded (Dataset::from_file, nb-node params::load_pinned), never reach an attempt (out-of-bounds reads: undefined
// behaviour that can differ between machines).
#[test]
fn a_lane_file_with_a_token_beyond_the_vocabulary_is_refused() {
    let p = Profile::parse(PROFILE_R).unwrap();
    let t = p.context();
    let mut bytes = vec![0u8; p.record_bytes()];
    bytes[..2 * (t + 1)].fill(0xFF); // every token 65535 >= V
    assert!(p.vocab() < 65535);
    assert!(Dataset::from_file(&bytes, t, p.vocab()).is_err(), "token 65535 with V = {}", p.vocab());
    // A loader that does not know the profile yet admits it and reports the largest token for the later check.
    let any = Dataset::from_file(&bytes, t, ANY_VOCAB).unwrap();
    assert_eq!(any.max_token(), 65535);
    // The reference refuses an attempt on such a record instead of reading out of bounds.
    let st = nb_pow::neuralhash::State::genesis(p.clone(), &[1u8; 32]);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| st.attempt(&any, &[2u8; 32], 0))).is_err());
}

// the integer NeuralHash rules: the test dataset's tokens are reduced mod V, so they are always in range.
#[test]
fn the_test_dataset_is_in_range() {
    let p = Profile::parse(PROFILE_R).unwrap();
    let bytes = Dataset::test(&p, 16).to_file();
    for r in bytes.chunks(p.record_bytes()) {
        for c in r[..2 * (p.context() + 1)].chunks(2) {
            assert!((u16::from_le_bytes([c[0], c[1]]) as usize) < p.vocab());
        }
    }
}
