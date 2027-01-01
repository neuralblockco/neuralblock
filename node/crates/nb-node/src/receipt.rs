//! Offline inclusion against a separately validated (height, block ID).
//! Neither the receipt nor the RPC supplying it chooses the trusted chain.
use crate::rpc::{hex, parse_hex, parse_hex32};
use nb_block::Header;
use nb_chain::{Transaction, tx::h};
use nb_json::Value;
type Id = [u8; 32];
pub const MAX_HEADERS: usize = 4096;
pub const MAX_RECEIPT_BYTES: usize = 10_000_000;

fn leaf(tx: &Transaction) -> Id {
    h(b"leaf", &[blake3::hash(&tx.encode()).as_bytes()])
}
fn pair(a: &Id, b: &Id) -> Id {
    h(b"node", &[a, b])
}
pub(crate) fn build(txs: &[Transaction], index: usize, headers: &[Header]) -> Value {
    let mut path = vec![];
    let mut level: Vec<_> = txs.iter().map(leaf).collect();
    let mut pos = index;
    while level.len() > 1 {
        if let Some(s) = level.get(pos ^ 1) {
            path.push(Value::String(hex(s)))
        }
        level = level.chunks(2).map(|p| if p.len() == 2 { pair(&p[0], &p[1]) } else { p[0] }).collect();
        pos /= 2;
    }
    Value::Object(
        [
            ("format", Value::String("neu-headers-v1".into())),
            ("signedtx", Value::String(hex(&txs[index].encode()))),
            ("index", Value::Number(index as i64)),
            ("count", Value::Number(txs.len() as i64)),
            ("siblings", Value::Array(path)),
            ("headers", Value::Array(headers.iter().map(|x| Value::String(hex(&x.encode()))).collect())),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v))
        .collect(),
    )
}

/// Returns the verified transaction and its height. The caller supplies the expected
/// txid and an independent validated anchor on the intended network. Check outputs
/// and confirmation policy separately. A historical anchor proves historical inclusion.
pub fn verify(proof: &Value, expected: Id, anchor_height: u32, anchor: Id) -> Option<(Transaction, u32)> {
    if proof.as_object()?.len() != 6 || proof.get("format")?.as_str()? != "neu-headers-v1" {
        return None;
    }
    let mut i = u32::try_from(proof.get("index")?.as_u64()?).ok()?;
    let mut n = u32::try_from(proof.get("count")?.as_u64()?).ok()?;
    if i == 0 || i >= n || n as usize > nb_chain::block::MAX_BLOCK_BYTES {
        return None;
    }
    let raw = proof.get("signedtx")?.as_str()?;
    if raw.len() > 2 * nb_chain::block::MAX_BLOCK_BYTES {
        return None;
    }
    let bytes = parse_hex(raw)?;
    let tx = Transaction::decode(&bytes).ok()?;
    if tx.is_coinbase() || tx.txid() != expected || tx.encode() != bytes {
        return None;
    }
    let count = n.to_le_bytes();
    let mut acc = leaf(&tx);
    let mut siblings = proof.get("siblings")?.as_array()?.iter();
    while n > 1 {
        if i ^ 1 < n {
            let sibling = parse_hex32(siblings.next()?.as_str()?)?;
            acc = if i % 2 == 1 { pair(&sibling, &acc) } else { pair(&acc, &sibling) };
        }
        i /= 2;
        n = n.div_ceil(2);
    }
    if siblings.next().is_some() {
        return None;
    }
    let root = h(b"merkle", &[&count, &acc]);
    let path = proof.get("headers")?.as_array()?;
    if path.is_empty() || path.len() > MAX_HEADERS {
        return None;
    }
    let height = anchor_height.checked_sub((path.len() - 1) as u32)?;
    if height == 0 {
        return None;
    }
    let mut parent = None;
    for item in path {
        let text = item.as_str()?;
        if text.len() != nb_block::HEADER_SIZE * 2 {
            return None;
        }
        let buf = parse_hex(text)?.try_into().ok()?;
        let hd = Header::decode(&buf)?;
        if hd.encode() != buf
            || match parent {
                None => hd.merkle_root != root,
                Some(id) => hd.parent != id,
            }
        {
            return None;
        }
        parent = Some(hd.id());
    }
    (parent == Some(anchor)).then_some((tx, height))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nb_chain::{TxIn, TxOut};
    #[test]
    fn paths_match_consensus_for_odd_and_even_trees() {
        for n in 2..=17 {
            let txs: Vec<_> = (0..n)
                .map(|i| Transaction {
                    version: 1,
                    inputs: vec![TxIn { prev_txid: [i; 32], prev_index: 0, witness: vec![i; 12] }],
                    outputs: vec![TxOut { amount: 10, lock_data: [5; 32], lock_type: 3 }],
                })
                .collect();
            let hd = Header { merkle_root: nb_chain::block::merkle_root(&txs), ..Header::default() };
            for i in 1..txs.len() {
                let proof = build(&txs, i, &[hd]);
                assert_eq!(verify(&proof, txs[i].txid(), 12, hd.id()), Some((txs[i].clone(), 12)));
                let mut changed = txs[i].clone();
                changed.inputs[0].witness[0] ^= 1;
                assert_eq!(changed.txid(), txs[i].txid());
                let mut bad = proof.as_object().unwrap().clone();
                bad.insert("signedtx".into(), Value::String(hex(&changed.encode())));
                assert!(verify(&Value::Object(bad), changed.txid(), 12, hd.id()).is_none());
            }
        }
    }
}
