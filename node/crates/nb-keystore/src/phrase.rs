//! The 24-word recovery phrase (the protocol rules): BIP 39 with 256 bits of entropy and the standard English
//! wordlist. 32 bytes of entropy and the first byte of their SHA-256 make 264 bits, read as 24 big-endian 11-bit
//! indexes into the list. Any BIP 39 tool reads and checks the words; the keys behind them are NeuralBlock's own
//! (`derive`), not BIP 32's.

use zeroize::Zeroizing;

use sha2::{Digest, Sha256};

/// SHA-256 (RustCrypto `sha2`): the checksum of the phrase and the fingerprint of the wordlist.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

/// The BIP 39 English wordlist, unchanged (2,048 lines, sorted; SHA-256 in `WORDLIST_SHA256`).
pub const WORDLIST: &str = include_str!("bip39-english.txt");
/// SHA-256 of `WORDLIST` as published in bitcoin/bips (bip-0039/english.txt).
pub const WORDLIST_SHA256: &str = "2f5eed53a4727b4bf8880d8f3f199efc90e58503646d9ff8eff3a2ed3b24dbda";
/// Words in a phrase.
pub const WORDS: usize = 24;
/// Bytes of entropy behind a phrase.
pub const ENTROPY_BYTES: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhraseError {
    /// Not 24 words.
    WordCount(usize),
    /// Word `position` (1-based) is not in the list (the text is the word as typed, lowercased).
    UnknownWord { position: usize, word: String },
    /// Every word is in the list but the checksum does not match: a word is wrong or two are swapped.
    Checksum,
}

impl std::fmt::Display for PhraseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PhraseError::WordCount(n) => write!(f, "a recovery phrase has {WORDS} words, not {n}"),
            PhraseError::UnknownWord { position, word } => {
                write!(f, "word {position} (\"{word}\") is not in the BIP 39 English wordlist")
            }
            PhraseError::Checksum => {
                write!(
                    f,
                    "the words do not check out: one is wrong, or two are swapped (the last word holds a checksum)"
                )
            }
        }
    }
}

impl std::error::Error for PhraseError {}

/// Word `index` (0..2048) of the list.
pub fn word(index: usize) -> Option<&'static str> {
    WORDLIST.lines().nth(index)
}

/// The index of `word` in the list.
pub fn index_of(word: &str) -> Option<usize> {
    WORDLIST.lines().position(|w| w == word)
}

/// The 24 words of `entropy`, separated by single spaces.
pub fn phrase_from_entropy(entropy: &[u8; ENTROPY_BYTES]) -> Zeroizing<String> {
    let checksum = sha256(entropy)[0];
    let mut bits = Zeroizing::new([0u8; ENTROPY_BYTES + 1]);
    bits[..ENTROPY_BYTES].copy_from_slice(entropy);
    bits[ENTROPY_BYTES] = checksum;
    let mut out = Zeroizing::new(String::with_capacity(WORDS * 9));
    for i in 0..WORDS {
        let mut index = 0usize;
        for bit in 11 * i..11 * i + 11 {
            index = (index << 1) | ((bits[bit / 8] >> (7 - bit % 8)) & 1) as usize;
        }
        if i > 0 {
            out.push(' ');
        }
        out.push_str(word(index).expect("an 11-bit index is below 2,048"));
    }
    out
}

/// The entropy of a phrase. Words are separated by any whitespace and compared in lowercase ASCII; each must be a
/// whole word of the list, and the checksum must match.
pub fn entropy_from_phrase(text: &str) -> Result<Zeroizing<[u8; ENTROPY_BYTES]>, PhraseError> {
    let words: Vec<Zeroizing<String>> =
        text.split_ascii_whitespace().map(|w| Zeroizing::new(w.to_ascii_lowercase())).collect();
    if words.len() != WORDS {
        return Err(PhraseError::WordCount(words.len()));
    }
    let mut bits = Zeroizing::new([0u8; ENTROPY_BYTES + 1]);
    for (i, w) in words.iter().enumerate() {
        let index = index_of(w).ok_or_else(|| PhraseError::UnknownWord { position: i + 1, word: w.to_string() })?;
        for k in 0..11 {
            if (index >> (10 - k)) & 1 == 1 {
                let bit = 11 * i + k;
                bits[bit / 8] |= 0x80 >> (bit % 8);
            }
        }
    }
    let mut entropy = Zeroizing::new([0u8; ENTROPY_BYTES]);
    entropy.copy_from_slice(&bits[..ENTROPY_BYTES]);
    if sha256(&entropy[..])[0] != bits[ENTROPY_BYTES] {
        return Err(PhraseError::Checksum);
    }
    Ok(entropy)
}

/// The phrase in its canonical form (lowercase, single spaces), after checking it.
pub fn normalize_phrase(text: &str) -> Result<Zeroizing<String>, PhraseError> {
    Ok(phrase_from_entropy(&*entropy_from_phrase(text)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hex::to_hex;

    // SHA-256 smoke test (FIPS 180-4 example "abc").
    #[test]
    fn sha256_abc() {
        assert_eq!(to_hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    // The list in the repository is the published one, sorted, 2,048 distinct words.
    #[test]
    fn the_wordlist_is_the_published_bip39_list() {
        assert_eq!(to_hex(&sha256(WORDLIST.as_bytes())), WORDLIST_SHA256);
        let words: Vec<&str> = WORDLIST.lines().collect();
        assert_eq!(words.len(), 2048);
        assert!(words.windows(2).all(|w| w[0] < w[1]), "sorted and distinct");
        assert_eq!((words[0], words[2047]), ("abandon", "zoo"));
    }

    // The 256-bit vectors of the reference BIP 39 test set (trezor/python-mnemonic vectors.json).
    #[test]
    fn bip39_reference_vectors() {
        let cases: [([u8; 32], &str); 4] = [
            (
                [0x00; 32],
                "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon art",
            ),
            (
                [0x7f; 32],
                "legal winner thank year wave sausage worth useful legal winner thank year wave sausage worth useful legal winner thank year wave sausage worth title",
            ),
            (
                [0x80; 32],
                "letter advice cage absurd amount doctor acoustic avoid letter advice cage absurd amount doctor acoustic avoid letter advice cage absurd amount doctor acoustic bless",
            ),
            (
                [0xff; 32],
                "zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo vote",
            ),
        ];
        for (entropy, words) in cases {
            assert_eq!(phrase_from_entropy(&entropy).as_str(), words);
            assert_eq!(*entropy_from_phrase(words).unwrap(), entropy);
        }
    }

    // Case and spacing do not matter; a wrong count, an unknown word and a bad checksum are named.
    #[test]
    fn checks_and_errors() {
        let words = phrase_from_entropy(&[0x42; 32]);
        let messy = format!("  {}\n", words.to_uppercase().replace(' ', " \t "));
        assert_eq!(*entropy_from_phrase(&messy).unwrap(), [0x42; 32]);
        assert_eq!(normalize_phrase(&messy).unwrap().as_str(), words.as_str());
        assert_eq!(entropy_from_phrase("abandon abandon").unwrap_err(), PhraseError::WordCount(2));
        let unknown = words.replacen(words.split(' ').nth(3).unwrap(), "bitcoinx", 1);
        assert!(matches!(entropy_from_phrase(&unknown), Err(PhraseError::UnknownWord { .. })));
        // The last word of the all-zero entropy is "art"; "abandon" there is a checksum failure.
        let bad = ["abandon"; 24].join(" ");
        assert_eq!(entropy_from_phrase(&bad).unwrap_err(), PhraseError::Checksum);
    }
}
