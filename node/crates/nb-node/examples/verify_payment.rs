//! Read only the nested proof object from standard input.
use nb_node::receipt::{MAX_RECEIPT_BYTES, verify};
use std::io::Read;
fn run() -> Option<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [txid, height, anchor] = args.as_slice() else { return None };
    let mut input = String::new();
    std::io::stdin().take(MAX_RECEIPT_BYTES as u64 + 1).read_to_string(&mut input).ok()?;
    if input.len() > MAX_RECEIPT_BYTES {
        return None;
    }
    let proof = nb_json::parse(&input).ok()?;
    let anchor_height = height.parse::<u32>().ok()?;
    let (tx, h) = verify(
        &proof,
        *blake3::Hash::from_hex(txid).ok()?.as_bytes(),
        anchor_height,
        *blake3::Hash::from_hex(anchor).ok()?.as_bytes(),
    )?;
    println!("inclusion verified at height {h} with {} confirmations at supplied anchor", anchor_height - h + 1);
    for (i, out) in tx.outputs.iter().enumerate() {
        println!(
            "index={i} amount_base_units={} locktype={} lock={}",
            out.amount,
            out.lock_type,
            blake3::Hash::from(out.lock_data).to_hex()
        )
    }
    Some(())
}
fn main() {
    if run().is_none() {
        eprintln!("unverified. Expected verify_payment TXID TRUSTED_HEIGHT TRUSTED_HASH < proof.json");
        std::process::exit(1)
    }
}
