//! The share records a full node holds for the rounds its next blocks list, on disk (node policy, the node rules,
//! minimum share list).
//!
//! A block lists at least `kmin` shares of its parent's round (up to half a round's worth). Those records live in
//! memory; a node that restarted lost them, and its next block had to wait for the round to fill again. The node
//! writes the records of the tip's round and of the open round (the tip's own) to `rounds.dat` every few seconds when
//! they changed, and reads them back on start for the rounds that are still current.
//!
//! Format: `NBRND001`, then per round `parent (32) ‖ LE32(n) ‖ n × record (48)`, then BLAKE3 of everything before.
//! Written to a temporary file, synced and renamed over the old one. Local storage only: the records were each
//! checked when they arrived; a file that does not end in its digest is ignored.

use std::path::Path;

use nb_chain::ShareRecord;
use nb_chain::block::SHARE_RECORD_BYTES;

const FILE: &str = "rounds.dat";
const MAGIC: &[u8; 8] = b"NBRND001";

/// One round: its parent (the block the attempts were made on) and its records.
pub type Round = ([u8; 32], Vec<ShareRecord>);

/// The file's bytes for `rounds`.
pub fn encode(rounds: &[Round]) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    for (parent, records) in rounds {
        out.extend_from_slice(parent);
        out.extend_from_slice(&(records.len() as u32).to_le_bytes());
        for r in records {
            out.extend_from_slice(&r.to_bytes());
        }
    }
    let digest = *blake3::hash(&out).as_bytes();
    out.extend_from_slice(&digest);
    out
}

/// The rounds of the file's bytes; `None` for anything unexpected.
pub fn decode(bytes: &[u8]) -> Option<Vec<Round>> {
    let body_len = bytes.len().checked_sub(32)?;
    let (body, digest) = bytes.split_at(body_len);
    if body.get(..8)? != MAGIC || blake3::hash(body).as_bytes() != digest {
        return None;
    }
    let mut rest = &body[8..];
    let mut rounds = Vec::new();
    while !rest.is_empty() {
        let parent: [u8; 32] = rest.get(..32)?.try_into().ok()?;
        let n = u32::from_le_bytes(rest.get(32..36)?.try_into().ok()?) as usize;
        rest = &rest[36..];
        let len = n.checked_mul(SHARE_RECORD_BYTES)?;
        let raw = rest.get(..len)?;
        let records = raw
            .chunks_exact(SHARE_RECORD_BYTES)
            .map(|c| ShareRecord::from_bytes(c.try_into().expect("a record's bytes")))
            .collect::<Option<Vec<_>>>()?;
        rest = &rest[len..];
        rounds.push((parent, records));
    }
    Some(rounds)
}

/// Writes `rounds` to the data directory (a failure is ignored: the records are only lost on a restart).
pub fn save(dir: &Path, rounds: &[Round]) {
    let tmp = dir.join("rounds.dat.tmp");
    let write = || -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        std::io::Write::write_all(&mut f, &encode(rounds))?;
        f.sync_all()?;
        std::fs::rename(&tmp, dir.join(FILE))
    };
    if write().is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// The rounds of the data directory's file; none when it is missing or damaged.
pub fn load(dir: &Path) -> Vec<Round> {
    std::fs::read(dir.join(FILE)).ok().and_then(|b| decode(&b)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(n: u64) -> ShareRecord {
        ShareRecord { lane: 0, time: 1_000 + n, nonce: n, commit: [n as u8; nb_block::COMMIT_SIZE], rflags: 3 }
    }

    #[test]
    fn rounds_survive_the_file_and_a_damaged_file_is_ignored() {
        let rounds = vec![([1u8; 32], (0..300).map(record).collect()), ([2u8; 32], vec![record(7)])];
        let bytes = encode(&rounds);
        assert_eq!(decode(&bytes), Some(rounds.clone()));
        for cut in [0, 8, 40, bytes.len() / 2, bytes.len() - 1] {
            assert_eq!(decode(&bytes[..cut]), None, "a file cut at {cut} is ignored");
        }
        let mut bad = bytes.clone();
        bad[100] ^= 1;
        assert_eq!(decode(&bad), None, "a changed byte is ignored");

        let dir = std::env::temp_dir().join(format!("nb-rounds-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        save(&dir, &rounds);
        assert_eq!(load(&dir), rounds);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
