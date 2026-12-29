//! Hexadecimal and base64 (RFC 4648, standard alphabet, padded) text for the wallet files.

use zeroize::Zeroizing;

/// Lowercase hex of `bytes`.
pub fn to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 15) as usize] as char);
    }
    out
}

fn nibble(c: u8, upper_ok: bool) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' if upper_ok => Some(c - b'A' + 10),
        _ => None,
    }
}

fn decode_hex(text: &str, upper_ok: bool) -> Option<Zeroizing<Vec<u8>>> {
    let t = text.as_bytes();
    if !t.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Zeroizing::new(Vec::with_capacity(t.len() / 2));
    for pair in t.as_chunks::<2>().0 {
        out.push((nibble(pair[0], upper_ok)? << 4) | nibble(pair[1], upper_ok)?);
    }
    Some(out)
}

/// Bytes of lowercase hex (the canonical form the wallet file uses); `None` for anything else.
pub fn from_hex(text: &str) -> Option<Zeroizing<Vec<u8>>> {
    decode_hex(text, false)
}

/// Bytes of hex in either case (key lines typed or pasted by people).
pub fn from_hex_any_case(text: &str) -> Option<Zeroizing<Vec<u8>>> {
    decode_hex(text, true)
}

/// Exactly `N` bytes of lowercase hex.
pub fn from_hex_array<const N: usize>(text: &str) -> Option<[u8; N]> {
    let v = from_hex(text)?;
    v.as_slice().try_into().ok()
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Base64 of `bytes`, standard alphabet, with `=` padding.
pub fn to_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(B64[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn sextet(c: u8) -> Option<u32> {
    B64.iter().position(|&x| x == c).map(|p| p as u32)
}

/// Bytes of padded standard base64 in its canonical form (the form `to_base64` and the browser's `btoa` write): the
/// length a multiple of 4, `=` only at the end, unused bits zero. Anything else is `None`.
pub fn from_base64(text: &str) -> Option<Zeroizing<Vec<u8>>> {
    let t = text.as_bytes();
    if !t.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Zeroizing::new(Vec::with_capacity(t.len() / 4 * 3));
    let quads = t.len() / 4;
    for (q, quad) in t.as_chunks::<4>().0.iter().enumerate() {
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && q + 1 != quads) {
            return None;
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = (n << 6) | sextet(c)?;
        }
        n <<= 6 * pad as u32;
        let bytes = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        // Unused low bits of a padded quad must be zero.
        if (pad == 1 && bytes[2] != 0) || (pad == 2 && (bytes[1] != 0 || bytes[2] != 0)) {
            return None;
        }
        out.extend_from_slice(&bytes[..3 - pad]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // RFC 4648 §10 examples, both ways; non-canonical text is refused.
    #[test]
    fn base64_rfc4648_examples() {
        for (plain, coded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(to_base64(plain.as_bytes()), coded);
            assert_eq!(from_base64(coded).unwrap().as_slice(), plain.as_bytes());
        }
        for bad in ["Zg", "Zg=", "Zh==", "Z===", "Zg==Zg==", "Zm9v\n", "Zm-v"] {
            assert!(from_base64(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn hex_round_trip_and_case() {
        assert_eq!(to_hex(&[0, 0xab, 0xff]), "00abff");
        assert_eq!(from_hex("00abff").unwrap().as_slice(), &[0, 0xab, 0xff]);
        assert!(from_hex("00ABFF").is_none());
        assert_eq!(from_hex_any_case("00ABFF").unwrap().as_slice(), &[0, 0xab, 0xff]);
        assert!(from_hex("0").is_none() && from_hex("zz").is_none());
        assert_eq!(from_hex_array::<2>("0102"), Some([1, 2]));
        assert_eq!(from_hex_array::<3>("0102"), None);
    }
}
