//! Regression tests (set C): the tokenizer's cost on one very long word (an `askmodel` question) stays linear.

use nb_infer::Tokenizer;
use nb_infer::tokenizer::MAX_BPE_WORD;

fn toy() -> Tokenizer {
    let text = r#"{"model": {"type": "BPE", "vocab": {"h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "he": 5,
        "ll": 6, "hell": 7, "hello": 8, "Ġh": 9},
        "merges": ["h e", "l l", "he ll", "hell o", "Ġ h"]},
        "added_tokens": []}"#;
    Tokenizer::from_json(text).expect("toy tokenizer")
}

// A word beyond MAX_BPE_WORD bytes is encoded byte by byte (no quadratic merge loop); a short word still
// takes the merges.
#[test]
fn a_very_long_word_is_encoded_byte_by_byte() {
    let t = toy();
    assert_eq!(t.encode("hello"), vec![8]);
    let long = "he".repeat(400_000); // 800,000 bytes, one pre-token
    let start = std::time::Instant::now();
    let ids = t.encode(&long);
    assert_eq!(ids.len(), long.len(), "one id per byte symbol");
    assert!(ids.iter().step_by(2).all(|&i| i == 0) && ids.iter().skip(1).step_by(2).all(|&i| i == 1));
    assert!(start.elapsed().as_secs() < 30, "linear time");
    let edge = "h".repeat(MAX_BPE_WORD);
    assert_eq!(t.encode(&edge).len(), MAX_BPE_WORD);
}
