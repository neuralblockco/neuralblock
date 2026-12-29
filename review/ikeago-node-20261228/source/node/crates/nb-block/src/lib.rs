// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! Block header and compact target.
//!
//! The header is 124 bytes with little-endian fields at fixed offsets, so its
//! encoding is canonical by construction. The block id is BLAKE3(header); the
//! attempt key is BLAKE3 of the attempt header, in which the two roots are
//! replaced by a 28-byte commitment, so that a share record (48 bytes) can
//! reproduce the key of the attempt it reports. This crate checks only the
//! shape of a header and a target; the rules that need chain context (parent,
//! time, bits, lane) belong to nb-chain.

/// Header size in bytes: 4 + 32 + 32 + 32 + 8 + 4 + 8 + 1 + 3.
pub const HEADER_SIZE: usize = 124;

/// Bytes of the commitment to the two roots that the attempt key covers.
pub const COMMIT_SIZE: usize = 28;

/// A block header.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Header {
    pub version: u32,
    pub parent: [u8; 32],
    /// Merkle root of the transactions.
    pub merkle_root: [u8; 32],
    /// Root of the listed share records.
    pub share_root: [u8; 32],
    pub time: u64,
    pub bits: u32,
    pub nonce: u64,
    pub lane: u8,
    /// `aflags` (1.01): the binding bits of the attempt (bit 0 `VERIFY_BIND >= 1`, bit 1 `VERIFY_BIND >= 2`).
    pub aflags: u8,
}

impl Header {
    /// Layout: version 0..4, parent 4..36, merkle_root 36..68, share_root
    /// 68..100, time 100..108, bits 108..112, nonce 112..120, lane 120,
    /// aflags 121, reserved 122..124 (zero); integers little-endian.
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut out = [0u8; HEADER_SIZE];
        out[0..4].copy_from_slice(&self.version.to_le_bytes());
        out[4..36].copy_from_slice(&self.parent);
        out[36..68].copy_from_slice(&self.merkle_root);
        out[68..100].copy_from_slice(&self.share_root);
        out[100..108].copy_from_slice(&self.time.to_le_bytes());
        out[108..112].copy_from_slice(&self.bits.to_le_bytes());
        out[112..120].copy_from_slice(&self.nonce.to_le_bytes());
        out[120] = self.lane;
        out[121] = self.aflags;
        out
    }

    /// Decodes a header; `None` when the reserved bytes are not zero.
    pub fn decode(buf: &[u8; HEADER_SIZE]) -> Option<Header> {
        if buf[122..124] != [0, 0] {
            return None;
        }
        Some(Header {
            version: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            parent: buf[4..36].try_into().unwrap(),
            merkle_root: buf[36..68].try_into().unwrap(),
            share_root: buf[68..100].try_into().unwrap(),
            time: u64::from_le_bytes(buf[100..108].try_into().unwrap()),
            bits: u32::from_le_bytes(buf[108..112].try_into().unwrap()),
            nonce: u64::from_le_bytes(buf[112..120].try_into().unwrap()),
            lane: buf[120],
            aflags: buf[121],
        })
    }

    /// Block id: BLAKE3 of the 124 encoded bytes.
    pub fn id(&self) -> [u8; 32] {
        *blake3::hash(&self.encode()).as_bytes()
    }

    /// `commit`: the first 28 bytes of `BLAKE3("nb-commit" || merkle_root || share_root)`.
    pub fn commit(&self) -> [u8; COMMIT_SIZE] {
        commit_of(&self.merkle_root, &self.share_root)
    }

    /// The attempt header of this header.
    pub fn attempt_header(&self) -> Header {
        attempt_header(
            self.version,
            self.parent,
            &self.commit(),
            self.time,
            self.bits,
            self.nonce,
            self.lane,
            self.aflags,
        )
    }

    /// The attempt key: BLAKE3 of the attempt header.
    pub fn attempt_key(&self) -> [u8; 32] {
        self.attempt_header().id()
    }
}

/// The first 28 bytes of `BLAKE3("nb-commit" || merkle_root || share_root)`.
pub fn commit_of(merkle_root: &[u8; 32], share_root: &[u8; 32]) -> [u8; COMMIT_SIZE] {
    let mut h = blake3::Hasher::new();
    h.update(b"nb-commit");
    h.update(merkle_root);
    h.update(share_root);
    h.finalize().as_bytes()[..COMMIT_SIZE].try_into().unwrap()
}

/// The attempt header: `merkle_root = commit || 0x00000000`, `share_root = 0`.
#[allow(clippy::too_many_arguments)]
pub fn attempt_header(
    version: u32,
    parent: [u8; 32],
    commit: &[u8; COMMIT_SIZE],
    time: u64,
    bits: u32,
    nonce: u64,
    lane: u8,
    aflags: u8,
) -> Header {
    let mut merkle_root = [0u8; 32];
    merkle_root[..COMMIT_SIZE].copy_from_slice(commit);
    Header { version, parent, merkle_root, share_root: [0u8; 32], time, bits, nonce, lane, aflags }
}

/// `bits = (shift << 24) | mantissa`, `shift` in 0..=232. The largest target
/// is 0xFFFFFF << 232, which has 256 bits.
pub const SHIFT_MAX: u32 = 232;
/// `mantissa` in 0x800000..=0xFFFFFF (top bit of the 24 set). With this range
/// each target has one encoding, and there is no sign bit.
pub const MANTISSA_MIN: u32 = 0x0080_0000;
pub const MANTISSA_MAX: u32 = 0x00FF_FFFF;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetError {
    /// `shift` above `SHIFT_MAX`.
    ShiftTooLarge,
    /// `mantissa` outside `MANTISSA_MIN..=MANTISSA_MAX`.
    MantissaOutOfRange,
    /// The value is below 2^23 and has no normalised compact form.
    NotNormalizable,
}

impl std::fmt::Display for TargetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TargetError::ShiftTooLarge => write!(f, "shift above 232"),
            TargetError::MantissaOutOfRange => write!(f, "mantissa outside 0x800000..=0xFFFFFF"),
            TargetError::NotNormalizable => write!(f, "target has no normalised compact form"),
        }
    }
}

impl std::error::Error for TargetError {}

/// A 256-bit target as a little-endian byte array.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Target(pub [u8; 32]);

impl Target {
    /// Decodes the compact form `mantissa << shift`. Out-of-range shift or
    /// mantissa is an error, so only the normalised form decodes.
    pub fn from_bits(bits: u32) -> Result<Target, TargetError> {
        let shift = bits >> 24;
        let mantissa = bits & MANTISSA_MAX;
        if shift > SHIFT_MAX {
            return Err(TargetError::ShiftTooLarge);
        }
        if !(MANTISSA_MIN..=MANTISSA_MAX).contains(&mantissa) {
            return Err(TargetError::MantissaOutOfRange);
        }
        // The residual shift is below 8, so acc has at most 24 + 7 = 31 bits;
        // the byte loop cannot pass index 31 because shift <= 232.
        let mut out = [0u8; 32];
        let mut acc = (mantissa as u64) << (shift % 8);
        let mut idx = (shift / 8) as usize;
        while acc != 0 {
            out[idx] = (acc & 0xFF) as u8;
            acc >>= 8;
            idx += 1;
        }
        Ok(Target(out))
    }

    /// The normalised compact form, or an error for targets below 2^23.
    /// Bits below the 24-bit mantissa are dropped, so the result is exact
    /// only for targets that came from `from_bits`.
    pub fn to_bits(&self) -> Result<u32, TargetError> {
        let top = self.0.iter().rposition(|&b| b != 0).ok_or(TargetError::NotNormalizable)?;
        // Index of the highest set bit; the mantissa keeps it as bit 23.
        let topbits = 8 * top as u32 + (7 - self.0[top].leading_zeros());
        if topbits < 23 {
            return Err(TargetError::NotNormalizable);
        }
        let shift = topbits - 23;
        let mantissa = self.shr_small(shift) as u32;
        Ok((shift << 24) | mantissa)
    }

    /// True when the 256-bit little-endian value `hash` does not exceed this
    /// target (valid when `ticket <= target`).
    /// Compares from the most significant byte (index 31) down.
    pub fn admits(&self, hash: &[u8; 32]) -> bool {
        for i in (0..32).rev() {
            if hash[i] != self.0[i] {
                return hash[i] < self.0[i];
            }
        }
        true
    }

    /// This target times 2^n, or `None` when the product needs more than 256
    /// bits. The zero target maps to itself.
    pub fn shifted_left(&self, n: u32) -> Option<Target> {
        let Some(top) = self.0.iter().rposition(|&b| b != 0) else {
            return Some(*self);
        };
        let bit_len = 8 * top as u32 + (8 - self.0[top].leading_zeros());
        if bit_len + n > 256 {
            return None;
        }
        let (bytes, bits) = ((n / 8) as usize, n % 8);
        let mut out = [0u8; 32];
        for i in 0..32 - bytes {
            out[i + bytes] |= self.0[i] << bits;
            if bits > 0 && i + bytes + 1 < 32 {
                out[i + bytes + 1] |= self.0[i] >> (8 - bits);
            }
        }
        Some(Target(out))
    }

    /// This target times `f`, or `None` when the product needs more than 256 bits (/// the share target is `min(target * SHARE_RATIO, 2^256 - 1)`).
    pub fn mul_small(&self, f: u64) -> Option<Target> {
        let mut out = [0u8; 32];
        let mut carry: u128 = 0;
        for i in 0..4 {
            let limb = u64::from_le_bytes(self.0[8 * i..8 * i + 8].try_into().unwrap()) as u128;
            let v = limb * f as u128 + carry;
            out[8 * i..8 * i + 8].copy_from_slice(&(v as u64).to_le_bytes());
            carry = v >> 64;
        }
        (carry == 0).then_some(Target(out))
    }

    /// The 48 bits of this target starting at bit `n`, shifted down. Callers
    /// need 24 bits, so 6 bytes cover any bit offset within a byte.
    fn shr_small(&self, n: u32) -> u64 {
        let byte = (n / 8) as usize;
        let bit = n % 8;
        let mut acc: u64 = 0;
        for i in (0..6).rev() {
            let idx = byte + i;
            let b = if idx < 32 { self.0[idx] } else { 0 };
            acc = (acc << 8) | b as u64;
        }
        acc >> bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Byte offsets and little-endian order of every header field.
    #[test]
    fn header_encoding_offsets() {
        let mut h = Header {
            version: 0x0102_0304,
            time: 0x1122_3344_5566_7788,
            bits: 0x9988_7766,
            nonce: 0xA1A2_A3A4_DDEE_FF00,
            lane: 7,
            ..Header::default()
        };
        h.parent[0] = 0xAA;
        h.merkle_root[31] = 0xBB;
        h.share_root[0] = 0xCC;
        let b = h.encode();
        assert_eq!(&b[0..4], &[0x04, 0x03, 0x02, 0x01]);
        assert_eq!(b[4], 0xAA);
        assert_eq!(b[67], 0xBB);
        assert_eq!(b[68], 0xCC);
        assert_eq!(&b[100..108], &[0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]);
        assert_eq!(&b[108..112], &[0x66, 0x77, 0x88, 0x99]);
        assert_eq!(&b[112..120], &[0x00, 0xFF, 0xEE, 0xDD, 0xA4, 0xA3, 0xA2, 0xA1]);
        assert_eq!(&b[120..124], &[7, 0, 0, 0]);
        h.aflags = 3;
        assert_eq!(&h.encode()[120..124], &[7, 3, 0, 0]);
    }

    #[test]
    fn header_roundtrip_and_reserved() {
        let mut h = Header {
            version: 1,
            time: 1_800_000_000,
            bits: 0x0080_0000,
            nonce: u64::MAX,
            lane: 3,
            ..Header::default()
        };
        for i in 0..32 {
            h.parent[i] = i as u8;
            h.merkle_root[i] = 255 - i as u8;
            h.share_root[i] = 7 * i as u8;
        }
        let mut buf = h.encode();
        assert_eq!(Header::decode(&buf), Some(h));
        buf[122] = 1;
        assert_eq!(Header::decode(&buf), None);
    }

    // The attempt key depends on the roots only through the commitment, and on every other field.
    #[test]
    fn attempt_key_covers_fields_through_the_commit() {
        let h = Header { version: 1, time: 5, bits: 0x2080_0000, nonce: 9, lane: 1, ..Header::default() };
        let mut g = h;
        g.merkle_root[0] = 1;
        assert_ne!(h.attempt_key(), g.attempt_key());
        assert_eq!(g.attempt_header().merkle_root[..COMMIT_SIZE], g.commit());
        assert_eq!(g.attempt_header().share_root, [0u8; 32]);
        let mut l = h;
        l.lane = 2;
        assert_ne!(h.attempt_key(), l.attempt_key());
        assert_ne!(h.attempt_key(), h.id());
        assert_eq!(Header::default().id(), *blake3::hash(&[0u8; HEADER_SIZE]).as_bytes());
    }

    #[test]
    fn mul_small_multiplies_or_reports_overflow() {
        let t = Target::from_bits(0x0080_0000 | (8 << 24)).unwrap(); // 2^31
        let p = t.mul_small(1280).unwrap();
        assert_eq!(u64::from_le_bytes(p.0[..8].try_into().unwrap()), 1280u64 << 31);
        assert_eq!(Target([0xFF; 32]).mul_small(1), Some(Target([0xFF; 32])));
        assert_eq!(Target([0xFF; 32]).mul_small(2), None);
        let mut top = [0u8; 32];
        top[31] = 0x01;
        assert!(Target(top).mul_small(255).is_some());
        assert!(Target(top).mul_small(256).is_none());
    }

    #[test]
    fn target_from_bits_hand_cases() {
        let t = Target::from_bits(0x0080_0000).unwrap();
        assert_eq!(t.0[2], 0x80);
        assert!(t.0[..2].iter().all(|&b| b == 0) && t.0[3..].iter().all(|&b| b == 0));

        let t = Target::from_bits(0x0180_0000).unwrap(); // shift 1
        assert_eq!(t.0[3], 0x01);
        assert!(t.0[..3].iter().all(|&b| b == 0) && t.0[4..].iter().all(|&b| b == 0));

        let t = Target::from_bits(0xE8FF_FFFF).unwrap(); // shift 232, max mantissa
        assert_eq!(&t.0[29..32], &[0xFF, 0xFF, 0xFF]);
        assert!(t.0[..29].iter().all(|&b| b == 0));

        // 0x800000 << 212 = 2^235: the only set bit is bit 3 of byte 29.
        let t = Target::from_bits(0xD480_0000).unwrap();
        assert_eq!(t.0[29], 0x08);
        assert!(t.0.iter().enumerate().all(|(i, &b)| i == 29 || b == 0));
    }

    // Non-normalised or out-of-range bits are invalid, so a target has one encoding.
    #[test]
    fn target_rejects_bad_bits() {
        assert_eq!(Target::from_bits(0xE980_0000), Err(TargetError::ShiftTooLarge));
        assert_eq!(Target::from_bits(0x007F_FFFF), Err(TargetError::MantissaOutOfRange));
        assert_eq!(Target::from_bits(0x0000_0001), Err(TargetError::MantissaOutOfRange));
        assert_eq!(Target::from_bits(0x0000_0000), Err(TargetError::MantissaOutOfRange));
    }

    // decode then encode is the identity on normalised bits.
    #[test]
    fn target_roundtrips_through_bits() {
        for bits in [0x0080_0000u32, 0x00FF_FFFF, 0x0180_0000, 0x5AC0_0001, 0xE8FF_FFFF, 0x01FF_FFFF, 0xE880_0000] {
            let t = Target::from_bits(bits).unwrap();
            assert_eq!(t.to_bits(), Ok(bits), "bits {bits:#010x}");
        }
    }

    // Values below 2^23 cannot fill the 24-bit mantissa.
    #[test]
    fn target_below_2_pow_23_is_not_normalizable() {
        assert_eq!(
            Target([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                .to_bits(),
            Err(TargetError::NotNormalizable)
        );
        assert_eq!(Target([0u8; 32]).to_bits(), Err(TargetError::NotNormalizable));
    }

    // Overflow past 256 bits returns None instead of wrapping.
    #[test]
    fn shifted_left_multiplies_or_reports_overflow() {
        let t = Target::from_bits(0x0180_0000).unwrap(); // 0x800000 << 1
        assert_eq!(t.shifted_left(5).unwrap(), Target::from_bits(0x0680_0000).unwrap());
        assert_eq!(t.shifted_left(0).unwrap(), t);
        assert_eq!(Target::from_bits(0xE880_0000).unwrap().shifted_left(1), None);
        // 2^242 has 243 bits: shifting by 13 reaches 2^255 (256 bits), by 14 overflows.
        let big = Target::from_bits(0xDB80_0000).unwrap(); // 0x800000 << 219 = 2^242
        assert_eq!(big.shifted_left(13).unwrap(), Target::from_bits(0xE880_0000).unwrap());
        assert_eq!(big.shifted_left(14), None);
        // A shift that is not a whole number of bytes carries across byte borders.
        let odd = Target::from_bits(0x0080_0001).unwrap();
        assert_eq!(odd.shifted_left(3).unwrap().to_bits().unwrap(), 0x0380_0001);
    }

    // Equality passes (ticket <= target); order is decided by the highest differing byte.
    #[test]
    fn target_admits() {
        let t = Target::from_bits(0x0080_0000).unwrap(); // target = 0x800000
        let equal = {
            let mut h = [0u8; 32];
            h[2] = 0x80;
            h
        };
        let below = {
            let mut h = [0u8; 32];
            h[2] = 0x7F;
            h[0] = 0xFF; // low bytes do not matter once a higher byte is smaller
            h
        };
        let above = {
            let mut h = [0u8; 32];
            h[2] = 0x80;
            h[3] = 0x01;
            h
        };
        assert!(t.admits(&equal));
        assert!(t.admits(&below));
        assert!(!t.admits(&above));
    }
}
