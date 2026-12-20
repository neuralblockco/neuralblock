//! The shared wallet vectors (`vectors/wallet/wallet-vectors.json`, the protocol rules): phrases, derivation and a
//! sealed file, which `@neuralblock/core`'s tests check through WebAssembly too.
//!
//! `NB_WRITE_WALLET_VECTORS=1 cargo test -p nb-keystore --test vectors` writes the file from this code; without the
//! variable the test checks that the file is exactly what this code computes. The BIP 39 phrases also match the
//! reference test set (`phrase::tests`).

use nb_json::Value;
use nb_keystore::container::{KdfParams, KdfPolicy};
use nb_keystore::derive::{ACCOUNT, CHAIN_CHANGE, CHAIN_RECEIVE};
use nb_keystore::hex::to_hex;
use nb_keystore::wallet::Attached;
use nb_keystore::{Network, WalletData, derive_seed, key_address, master_secret, open, phrase_from_entropy, seal};
use nb_tx::tx::MlDsa65Key;

const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../vectors/wallet/wallet-vectors.json");
const PASSWORD: &str = "vector password \u{fc}";

fn s(t: &str) -> Value {
    Value::String(t.to_string())
}

fn obj(pairs: Vec<(&str, Value)>) -> Value {
    Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn phrases() -> Value {
    let entropies: [[u8; 32]; 6] =
        [[0x00; 32], [0x7f; 32], [0x80; 32], [0xff; 32], [0x42; 32], core::array::from_fn(|i| i as u8)];
    Value::Array(
        entropies
            .iter()
            .map(|e| obj(vec![("entropy", s(&to_hex(e))), ("phrase", s(&phrase_from_entropy(e)))]))
            .collect(),
    )
}

fn derivation() -> Value {
    let cases: [([u8; 32], &str); 3] = [([0x00; 32], ""), ([0x7f; 32], ""), ([0x80; 32], "TREZOR")];
    let mut out = Vec::new();
    for (entropy, passphrase) in cases {
        let master = master_secret(&entropy, passphrase.as_bytes()).unwrap();
        let mut keys = Vec::new();
        for network in Network::ALL {
            for (chain, index) in [(CHAIN_RECEIVE, 0), (CHAIN_RECEIVE, 1), (CHAIN_CHANGE, 0)] {
                let seed = derive_seed(&master, network, ACCOUNT, chain, index);
                let (lock, address) = key_address(&seed, network);
                keys.push(obj(vec![
                    ("network", s(network.name())),
                    ("chain", Value::Number(chain as i64)),
                    ("index", Value::Number(index as i64)),
                    ("seed", s(&to_hex(&seed[..]))),
                    ("lock_data", s(&to_hex(&lock))),
                    ("address", s(&address)),
                ]));
            }
        }
        out.push(obj(vec![
            ("phrase", s(&phrase_from_entropy(&entropy))),
            ("passphrase", s(passphrase)),
            ("master", s(&to_hex(&master[..]))),
            ("keys", Value::Array(keys)),
        ]));
    }
    Value::Array(out)
}

/// A wallet that uses every member of the payload.
fn full_wallet() -> WalletData {
    let phrase = phrase_from_entropy(&[0x42; 32]);
    let mut w =
        WalletData::from_phrase(&phrase, b"", Network::Testnet, "Vector wallet", "2026-12-15T12:00:00.000Z", 2, 1)
            .unwrap();
    w.birth_height = Some(4321);
    w.id = "5f0e1d2c-3b4a-4958-8776-a5b4c3d2e1f0".into();
    w.import([0x51; 32], "imported miner key").unwrap();
    let first = key_address(&w.keys()[0].seed, Network::Testnet).1;
    w.labels.insert(first, "donations".into());
    w.address_book.insert(key_address(&[0x61; 32], Network::Testnet).1, "Alice".into());
    let pk = |b: u8| to_hex(MlDsa65Key::from_seed([b; 32]).public_key());
    w.multisig.push(Attached {
        name: "council".into(),
        text: format!("nb-multisig 1\nm 2\nkey {}\nkey {}\nkey {}\n", pk(1), pk(2), pk(3)),
    });
    w.pending.push(Attached { name: "rent".into(), text: "nb-multisig-pending 1\nchain 00\n".into() });
    w.settings.insert("rpc".into(), "http://127.0.0.1:17352".into());
    w.extra.insert(
        "web.ui".into(),
        obj(vec![
            ("theme", s("dark")),
            ("columns", Value::Array(vec![Value::Number(2), Value::Bool(true), Value::Null])),
        ]),
    );
    w.extra.insert("desktop.window".into(), obj(vec![("width", Value::Number(1280)), ("height", Value::Number(800))]));
    w
}

fn container() -> Value {
    let wallet = full_wallet();
    let file =
        seal(&wallet, PASSWORD.as_bytes(), KdfParams::TEST, [0x11; 16], [0x22; 24], KdfPolicy::AllowTest).unwrap();
    let reopened = open(&file, PASSWORD.as_bytes(), KdfPolicy::AllowTest).unwrap();
    let reseal =
        seal(&reopened, PASSWORD.as_bytes(), KdfParams::TEST, [0x33; 16], [0x44; 24], KdfPolicy::AllowTest).unwrap();
    let addresses = wallet.keys().iter().map(|k| s(&key_address(&k.seed, wallet.network).1)).collect();
    obj(vec![
        ("password", s(PASSWORD)),
        (
            "kdf",
            obj(vec![
                ("memory_kib", Value::Number(KdfParams::TEST.memory_kib as i64)),
                ("passes", Value::Number(KdfParams::TEST.passes as i64)),
                ("lanes", Value::Number(KdfParams::TEST.lanes as i64)),
            ]),
        ),
        ("salt", s(&to_hex(&[0x11; 16]))),
        ("nonce", s(&to_hex(&[0x22; 24]))),
        ("payload", s(&wallet.to_json().unwrap())),
        ("file", s(&file)),
        ("addresses", Value::Array(addresses)),
        (
            "reseal",
            obj(vec![("salt", s(&to_hex(&[0x33; 16]))), ("nonce", s(&to_hex(&[0x44; 24]))), ("file", s(&reseal))]),
        ),
    ])
}

fn build() -> Value {
    obj(vec![
        ("generated", Value::Bool(true)),
        ("wordlist_sha256", s(nb_keystore::phrase::WORDLIST_SHA256)),
        ("phrases", phrases()),
        ("derivation", derivation()),
        ("container", container()),
    ])
}

#[test]
fn the_wallet_vectors_are_what_the_code_computes() {
    let built = build();
    if std::env::var_os("NB_WRITE_WALLET_VECTORS").is_some() {
        std::fs::write(PATH, format!("{built}\n")).expect("write the vectors");
        return;
    }
    let text = std::fs::read_to_string(PATH).expect("read the vectors");
    let file = nb_json::parse(&text).expect("the vectors are JSON");
    assert_eq!(
        file.get("generated").and_then(Value::as_bool),
        Some(true),
        "generate the vectors: NB_WRITE_WALLET_VECTORS=1 cargo test -p nb-keystore --test vectors"
    );
    assert!(file == built, "the vectors differ from what the code computes (a change of the format needs new vectors)");
}

// The round trip of the vectors: the file re-saved through core-js (reseal.file, which core-js's test reproduces byte
// for byte) opens in Rust to the same payload, every member and the extra map included.
#[test]
fn the_resaved_file_opens_to_the_same_wallet() {
    let c = container();
    let field = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).unwrap().to_string();
    let payload = field(&c, "payload");
    let resaved = field(c.get("reseal").unwrap(), "file");
    let back = open(&resaved, PASSWORD.as_bytes(), KdfPolicy::AllowTest).unwrap();
    assert_eq!(*back.to_json().unwrap(), payload);
    assert_eq!(back.extra["web.ui"].get("theme"), Some(&s("dark")));
}
