// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! End-to-end wallet test against a real node and its JSON-RPC server.
//! `verify_pow` is false so that blocks need no
//! ticket search.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use nb_chain::demo;
use nb_chain::params::{COINBASE_MATURITY, FIRST_REWARD, treasury};
use nb_chain::state::ChainState;
use nb_chain::tx::MlDsa65Key;
use nb_chain::{COIN, ShareRecord};
use nb_node::params::NetworkParams;
use nb_node::{Node, NodeConfig};
use nb_wallet::{ADDRESS_PREFIX, FEE, RpcClient, Wallet, build_transaction, replay, scan, select};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("nb-wallet-e2e-{tag}-{}-{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&p);
    p
}

fn lock_of(sk: &MlDsa65Key) -> [u8; 32] {
    sk.lock_data()
}

/// The key file line of a key: `mldsa65:` and its seed in hex.
fn key_line(sk: &MlDsa65Key) -> String {
    format!("mldsa65:{}\n", sk.seed().iter().map(|b| format!("{b:02x}")).collect::<String>())
}

/// Regtest without growth, paying the treasury share to `treasury_lock`.
fn network(treasury_lock: [u8; 32]) -> NetworkParams {
    let mut n = nb_node::regtest();
    n.chain = demo::regtest_params_no_growth(n.chain.genesis_time);
    n.chain.treasury_lock = treasury_lock;
    n.magic = [9, 9, 9, 9];
    n.p2p_port = 0;
    n.work_port = 0;
    n.rpc_port = 0;
    n
}

fn open(dir: &std::path::Path, network: NetworkParams) -> Node {
    Node::open(NodeConfig { network, data_dir: dir.to_path_buf(), verify_pow: false, ledger: false }).expect("node")
}

/// Mines `count` blocks on a local state and gives them to `node`: the miner output of block 1 to `first_lock` (the
/// demo lock otherwise), the treasury output of every block to the network's treasury lock.
fn mine_chain(node: &Node, count: u32, first_lock: Option<[u8; 32]>) {
    mine_chain_to(node, count, first_lock.map(nb_chain::tx::Lock::from));
}

/// As `mine_chain`, with block 1's miner output paying `first` of any lock type.
fn mine_chain_to(node: &Node, count: u32, first: Option<nb_chain::tx::Lock>) {
    let n = node.network().clone();
    let mut state = ChainState::from_genesis(n.chain.clone(), n.genesis.clone()).expect("genesis");
    state.verify_pow = false;
    for i in 0..count {
        let (mut b, _) = demo::mine(&state, 0, vec![], Vec::<ShareRecord>::new(), 600, 0);
        if i == 0
            && let Some(lock) = first
        {
            b.txs[0].outputs[0].lock_type = lock.lock_type;
            b.txs[0].outputs[0].lock_data = lock.lock_data;
        }
        if let Some(t) = b.txs[0].outputs.get_mut(1) {
            t.lock_data = n.chain.treasury_lock;
        }
        b.seal();
        state.connect_block(&b).expect("connect");
        node.accept_block(b).expect("node connects");
    }
}

// The wallet finds the output of block 1 through getutxos, as a replay of the blocks does, spends part of it with a
// signature bound to the chain id, and the node accepts the transaction. COINBASE_MATURITY + 1 blocks make that coinbase mature; the
// balance is the reward of block 1 less the 10% treasury share: 67.5 NEU.
#[test]
fn wallet_scans_signs_and_submits() {
    let sk = MlDsa65Key::from_seed([9u8; 32]);
    let dir = temp_dir("node");
    let wallet_dir = temp_dir("wallet");
    std::fs::create_dir_all(&wallet_dir).unwrap();
    let wallet_path = wallet_dir.join("wallet.txt");
    std::fs::write(&wallet_path, key_line(&sk)).unwrap();
    let wallet = Wallet::load(&wallet_path).expect("wallet");
    assert_eq!(wallet.keys[0].lock_data, lock_of(&sk));

    let node = open(&dir, network(demo::TREASURY_LOCK));
    mine_chain(&node, COINBASE_MATURITY + 1, Some(lock_of(&sk)));
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let client = RpcClient::new(format!("http://{}", rpc.addr)).expect("client");

    let scan = scan(&client, &wallet).expect("scan");
    assert_eq!(scan.tip_height, COINBASE_MATURITY + 1);
    assert_eq!(scan.mature_balance(), FIRST_REWARD - treasury(1, FIRST_REWARD));
    assert_eq!(scan.utxos, replay(&client, &wallet).expect("replay").utxos);
    let recipient = nb_wallet::address::encode_address(ADDRESS_PREFIX, [0x33; 32]);
    assert!(recipient.starts_with("neu1"));
    let recipient_lock = nb_wallet::decode_address(ADDRESS_PREFIX, &recipient).unwrap().lock_data;
    let selection = select(&scan.mature(), 5 * 100_000_000, FEE).expect("select");
    let chain_id = node.chain_id();
    let tx = build_transaction(&wallet, &selection, recipient_lock, &chain_id, wallet.keys[0].lock_data).expect("tx");
    let txid =
        client.send_raw_transaction(&tx.encode().iter().map(|b| format!("{b:02x}")).collect::<String>()).expect("send");
    assert_eq!(txid.len(), 64);
    assert!(node.has_tx(&tx.txid()));
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&wallet_dir);
}

// The treasury share is an ML-DSA-65 output of the coinbase. A wallet that holds the treasury key sees the share
// once it is mature (COINBASE_MATURITY blocks), and spends it with a witness that the node accepts: blocks 1 and 2 of a
// chain give two mature shares of 15 NEU each.
#[test]
fn wallet_with_the_treasury_key_sees_and_spends_the_treasury_share() {
    let sk = MlDsa65Key::from_seed([11u8; 32]);
    let project_lock = lock_of(&sk);
    let dir = temp_dir("treasury-node");
    let wallet_dir = temp_dir("treasury-wallet");
    std::fs::create_dir_all(&wallet_dir).unwrap();
    let wallet_path = wallet_dir.join("wallet.txt");
    std::fs::write(&wallet_path, key_line(&sk)).unwrap();
    let wallet = Wallet::load(&wallet_path).expect("wallet");
    assert_eq!(wallet.keys[0].lock_data, project_lock);

    let node = open(&dir, network(project_lock));
    mine_chain(&node, COINBASE_MATURITY + 1, None);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let client = RpcClient::new(format!("http://{}", rpc.addr)).expect("client");

    let scan = scan(&client, &wallet).expect("scan");
    assert_eq!(scan.utxos.len(), (COINBASE_MATURITY + 1) as usize);
    assert_eq!(scan.balance(), (COINBASE_MATURITY as u64 + 1) * treasury(1, FIRST_REWARD));
    assert_eq!(scan.mature_balance(), 2 * treasury(1, FIRST_REWARD));
    // Two ML-DSA-65 inputs make about 10,700 bytes: a fee of 20,000 pays one base unit per byte.
    // More than one treasury output holds, so both mature outputs are spent.
    let selection = select(&scan.mature(), treasury(1, FIRST_REWARD) + COIN, 2 * FEE).expect("select");
    assert_eq!(selection.inputs.len(), 2);
    let recipient_lock =
        nb_wallet::decode_address(ADDRESS_PREFIX, &nb_wallet::address::encode_address(ADDRESS_PREFIX, [0x44; 32]))
            .unwrap()
            .lock_data;
    let tx =
        build_transaction(&wallet, &selection, recipient_lock, &node.chain_id(), wallet.keys[0].lock_data).expect("tx");
    let txid =
        client.send_raw_transaction(&tx.encode().iter().map(|b| format!("{b:02x}")).collect::<String>()).expect("send");
    assert_eq!(txid.len(), 64);
    assert!(node.has_tx(&tx.txid()));
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&wallet_dir);
}

// A created wallet file (.neuwallet v1) reads back with its key; on Unix it is readable by its owner only.
#[test]
fn a_created_key_file_reads_back_and_is_private() {
    let dir = temp_dir("keyfile");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("wallet.neuwallet");
    let created = Wallet::create_encrypted(&path, "pw").expect("create");
    assert_eq!(Wallet::format_of(&path).unwrap(), nb_keystore::Format::V1);
    let loaded = Wallet::load_with_password(&path, "pw").expect("load");
    assert_eq!(loaded.keys.len(), 1);
    assert_eq!(loaded.keys[0].lock_data, created.keys[0].lock_data);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

// The lock hex printed by `nb-wallet lock` is the lock behind the address: 64 hex characters.
#[test]
fn the_lock_hex_matches_the_address() {
    let key = nb_wallet::wallet::WalletKey::generate();
    let text = key.lock_hex();
    assert_eq!(text.len(), 64);
    assert!(text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    let decoded = nb_wallet::decode_address(nb_wallet::ADDRESS_PREFIX, &key.address).unwrap();
    let bytes: Vec<u8> = (0..32).map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap()).collect();
    assert_eq!(bytes, decoded.lock_data.to_vec());
}

// An encrypted key file holds no secret in clear, opens with its password only, and stays encrypted when a key is
// added. A plain file can be encrypted afterwards.
#[test]
fn an_encrypted_key_file_needs_its_password() {
    let dir = temp_dir("encrypted");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("wallet.txt");
    let created = Wallet::create_encrypted(&path, "pw one").expect("create");
    let secret = created.keys[0].secret_hex();
    assert!(!std::fs::read_to_string(&path).unwrap().contains(&secret));
    assert!(Wallet::is_encrypted(&path).unwrap());
    assert!(matches!(Wallet::load(&path), Err(nb_wallet::WalletError::Encrypted)));
    assert!(Wallet::load_with_password(&path, "pw two").is_err());
    let mut wallet = Wallet::load_with_password(&path, "pw one").expect("open");
    assert_eq!(wallet.keys[0].lock_data, created.keys[0].lock_data);
    wallet.keys.push(nb_wallet::WalletKey::generate());
    wallet.save().unwrap();
    assert!(Wallet::is_encrypted(&path).unwrap());
    assert_eq!(Wallet::load_with_password(&path, "pw one").unwrap().keys.len(), 2);

    // A plain key-line file is read as it is, and its first write makes it an encrypted v1 file after a backup copy.
    let plain = dir.join("plain.txt");
    std::fs::write(&plain, key_line(&MlDsa65Key::from_seed([31u8; 32]))).unwrap();
    let mut wallet = Wallet::load(&plain).expect("plain key lines");
    assert!(matches!(wallet.save(), Err(nb_wallet::WalletError::NeedsPassword)));
    wallet.encrypt("pw three").unwrap();
    assert!(Wallet::is_encrypted(&plain).unwrap());
    let backup = dir.join("plain.txt.v0-backup");
    assert!(Wallet::is_encrypted(&backup).unwrap());
    assert_eq!(Wallet::load_with_password(&backup, "pw three").unwrap().keys[0].lock_data, wallet.keys[0].lock_data);
    assert_eq!(Wallet::load_with_password(&plain, "pw three").unwrap().keys[0].lock_data, wallet.keys[0].lock_data);
    std::fs::remove_dir_all(&dir).unwrap();
}

// The phrase: `new` saves 24 words, `restore` from them on another file gives the same first address and 20 + 20
// keys, `new-address` derives the next one, and `upgrade` turns a plain key-line file into v1 with a backup.
#[test]
fn the_command_line_restores_from_the_phrase_and_upgrades_old_files() {
    let dir = temp_dir("cli-phrase");
    std::fs::create_dir_all(&dir).unwrap();
    let run = |file: &str, command: &[&str], env: &[(&str, &str)]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_nb-wallet"))
            .args(["--regtest", "--wallet", dir.join(file).to_str().unwrap()])
            .args(command)
            .env("NB_WALLET_PASSWORD", "pw words")
            .envs(env.iter().copied())
            .output()
            .expect("nb-wallet runs");
        assert!(out.status.success(), "{command:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    #[cfg(unix)]
    let phrase = {
        use std::os::unix::fs::PermissionsExt;
        let file = dir.join("words");
        let created = run("a.neuwallet", &["new", "--phrase-file", file.to_str().unwrap()], &[]);
        let phrase = std::fs::read_to_string(&file).unwrap().trim().to_string();
        assert!(!created.contains(&phrase));
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        phrase
    };
    #[cfg(not(unix))]
    let phrase = {
        let phrase = nb_keystore::phrase_from_entropy(&[9; 32]);
        run("a.neuwallet", &["restore"], &[("NB_WALLET_PHRASE", phrase.as_str())]);
        phrase.to_string()
    };
    assert_eq!(phrase.split(' ').count(), 24);
    let first = run("a.neuwallet", &["address"], &[]);
    assert!(first.starts_with("rneu1q"));
    run("b.neuwallet", &["restore"], &[("NB_WALLET_PHRASE", phrase.to_uppercase().as_str())]);
    assert_eq!(run("b.neuwallet", &["address"], &[]), first);
    assert_eq!(run("b.neuwallet", &["list"], &[]).lines().count(), 40);
    let next = run("a.neuwallet", &["new-address"], &[]);
    let list = run("a.neuwallet", &["list"], &[]);
    assert_eq!(list.lines().nth(if cfg!(unix) { 1 } else { 20 }).map(|a| format!("address {a}\n")), Some(next.clone()));
    let rotate = |old: &str, new: &str| {
        std::process::Command::new(env!("CARGO_BIN_EXE_nb-wallet"))
            .args(["--regtest", "--wallet", dir.join("a.neuwallet").to_str().unwrap(), "change-password"])
            .env("NB_WALLET_PASSWORD", old)
            .env("NB_WALLET_NEW_PASSWORD", new)
            .output()
            .unwrap()
            .status
            .success()
    };
    let path = dir.join("a.neuwallet");
    let original = std::fs::read(&path).unwrap();
    assert!(!rotate("incorrect", "next"));
    assert!(!rotate("pw words", ""));
    assert!(std::fs::read(&path).unwrap() == original);
    assert!(rotate("pw words", "next"));
    assert!(!rotate("pw words", "again"));
    assert_eq!(run("a.neuwallet", &["list"], &[("NB_WALLET_PASSWORD", "next")]), list);
    // A passphrase gives another wallet.
    run(
        "c.neuwallet",
        &["restore", "--passphrase"],
        &[("NB_WALLET_PHRASE", phrase.as_str()), ("NB_WALLET_PASSPHRASE", "extra")],
    );
    assert_ne!(run("c.neuwallet", &["address"], &[]), first);
    // An older plain file: readable, then upgraded with a backup copy.
    std::fs::write(dir.join("old.txt"), key_line(&MlDsa65Key::from_seed([41u8; 32]))).unwrap();
    let before = run("old.txt", &["address"], &[]);
    run("old.txt", &["upgrade"], &[]);
    assert_eq!(Wallet::format_of(dir.join("old.txt")).unwrap(), nb_keystore::Format::V1);
    assert!(dir.join("old.txt.v0-backup").exists());
    assert_eq!(run("old.txt", &["address"], &[]), before);
    std::fs::remove_dir_all(&dir).unwrap();
}

// The command line: `new` with NB_WALLET_PASSWORD writes an encrypted file, `lock` opens it with the same variable
// and refuses a wrong password.
#[test]
fn the_command_line_encrypts_a_new_wallet() {
    let dir = temp_dir("cli");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("wallet.txt");
    let run = |password: &str, command: &str| {
        std::process::Command::new(env!("CARGO_BIN_EXE_nb-wallet"))
            .args(["--wallet", path.to_str().unwrap(), command])
            .env("NB_WALLET_PASSWORD", password)
            .output()
            .expect("nb-wallet runs")
    };
    let blocked = run("secret words", "new");
    assert!(!blocked.status.success() && !path.exists());
    assert!(blocked.stdout.is_empty());
    let created = std::process::Command::new(env!("CARGO_BIN_EXE_nb-wallet"))
        .args(["--wallet", path.to_str().unwrap(), "restore"])
        .env("NB_WALLET_PASSWORD", "secret words")
        .env("NB_WALLET_PHRASE", nb_keystore::phrase_from_entropy(&[7; 32]).as_str())
        .output()
        .unwrap();
    assert!(created.status.success());
    assert!(Wallet::is_encrypted(&path).unwrap());
    let lock = run("secret words", "lock");
    assert!(lock.status.success());
    assert_eq!(String::from_utf8(lock.stdout).unwrap().trim().len(), 64);
    let wrong = run("other words", "lock");
    assert!(!wrong.status.success());
    assert!(String::from_utf8(wrong.stderr).unwrap().contains("wrong password"));
    std::fs::remove_dir_all(&dir).unwrap();
}

// A lock with more outputs than one getutxos page: the wallet reads every page, and finds what a replay of the blocks
// finds. The wallet key is the treasury key, so each of the 1,100 blocks adds one output.
#[test]
fn wallet_reads_a_large_lock_by_pages() {
    let sk = MlDsa65Key::from_seed([13u8; 32]);
    let project_lock = lock_of(&sk);
    let dir = temp_dir("pages-node");
    let wallet_dir = temp_dir("pages-wallet");
    std::fs::create_dir_all(&wallet_dir).unwrap();
    let wallet_path = wallet_dir.join("wallet.txt");
    std::fs::write(&wallet_path, key_line(&sk)).unwrap();
    let wallet = Wallet::load(&wallet_path).expect("wallet");

    let node = open(&dir, network(project_lock));
    mine_chain(&node, 1100, None);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let client = RpcClient::new(format!("http://{}", rpc.addr)).expect("client");

    let scan = scan(&client, &wallet).expect("scan");
    assert_eq!((scan.tip_height, scan.utxos.len()), (1100, 1100));
    assert_eq!(scan.mature_balance(), (1101 - COINBASE_MATURITY as u64) * treasury(1, FIRST_REWARD));
    assert_eq!(scan.utxos, replay(&client, &wallet).expect("replay").utxos);
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&wallet_dir);
}

// A 2-of-3 post-quantum multisig receives block 1's reward; once it matures, a spend built from the node's outputs
// travels between two of the three signers as a pending file and the node accepts it.
#[test]
fn a_two_of_three_multisig_spends_through_the_node() {
    use nb_wallet::multisig::{Descriptor, Pending};
    let keys: Vec<nb_wallet::wallet::WalletKey> =
        (21..=23).map(|s| nb_wallet::wallet::WalletKey::from_secret([s; 32])).collect();
    let descriptor = Descriptor::new(2, keys.iter().map(|k| *k.key.public_key()).collect()).unwrap();
    let dir = temp_dir("multisig-node");
    let node = open(&dir, network(demo::TREASURY_LOCK));
    mine_chain_to(&node, COINBASE_MATURITY + 1, Some(descriptor.lock()));
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let client = RpcClient::new(format!("http://{}", rpc.addr)).expect("client");
    let scan = nb_wallet::scan_lock(&client, descriptor.lock()).expect("scan");
    assert_eq!(scan.mature().len(), 1);
    let recipient = nb_chain::tx::Lock::from([0x66u8; 32]);
    let mut pending = Pending::pay(&descriptor, &scan.mature(), &[(recipient, 10 * COIN)], node.chain_id()).unwrap();
    for k in [&keys[0], &keys[2]] {
        let wallet = Wallet::load_with_password(write_key(k), "").unwrap_or_else(|_| panic!("wallet"));
        pending = Pending::parse(&pending.to_text()).unwrap();
        assert_eq!(pending.sign(&wallet, &node.chain_id()).unwrap(), 1);
    }
    let tx = pending.finish().expect("two of three");
    let txid = client.send_raw_transaction(&tx.encode().iter().map(|b| format!("{b:02x}")).collect::<String>());
    assert_eq!(txid.expect("send").len(), 64);
    assert!(node.has_tx(&tx.txid()));
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Writes a one-key wallet file for `key` in a fresh directory and returns its path.
fn write_key(key: &nb_wallet::wallet::WalletKey) -> std::path::PathBuf {
    let dir = temp_dir("multisig-signer");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("wallet.txt");
    std::fs::write(&path, format!("{}\n", key.secret_hex())).unwrap();
    path
}

// The network flags: the same key prints a neu1q address by default, tneu1q with --testnet and rneu1q with --regtest;
// `lock-of` takes only an address of the selected network; a command that needs a node refuses one on another network.
#[test]
fn the_command_line_follows_the_network_flag() {
    let dir = temp_dir("cli-network");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("wallet.txt");
    std::fs::write(&path, key_line(&MlDsa65Key::from_seed([21u8; 32]))).unwrap();
    let run = |flags: &[&str], command: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_nb-wallet"))
            .args(flags)
            .args(["--wallet", path.to_str().unwrap()])
            .args(command)
            .output()
            .expect("nb-wallet runs");
        (
            out.status.success(),
            String::from_utf8(out.stdout).unwrap().trim().to_string(),
            String::from_utf8(out.stderr).unwrap(),
        )
    };
    let (ok, main_addr, _) = run(&[], &["address"]);
    assert!(ok && main_addr.starts_with("neu1q"), "{main_addr}");
    let (ok, test_addr, _) = run(&["--testnet"], &["address"]);
    assert!(ok && test_addr.starts_with("tneu1q"), "{test_addr}");
    let (ok, reg_addr, _) = run(&["--regtest"], &["address"]);
    assert!(ok && reg_addr.starts_with("rneu1q"), "{reg_addr}");
    // The same lock under every prefix.
    let lock = |flags: &[&str], a: &str| run(flags, &["lock-of", a]);
    let (ok, l_main, _) = lock(&[], &main_addr);
    let (ok2, l_reg, _) = lock(&["--regtest"], &reg_addr);
    assert!(ok && ok2 && l_main == l_reg && l_main.len() == 64);
    let (ok, _, err) = lock(&["--regtest"], &main_addr);
    assert!(!ok, "a mainnet address on regtest is refused: {err}");

    // A regtest node: a mainnet command (no flag) refuses it, --regtest talks to it.
    let node_dir = temp_dir("cli-network-node");
    let node = open(&node_dir, network(lock_of(&MlDsa65Key::from_seed([22u8; 32]))));
    mine_chain(&node, 3, None);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let url = format!("http://{}", rpc.addr);
    let (ok, _, err) = run(&["--rpc", &url], &["balance"]);
    assert!(!ok && err.contains("regtest"), "the wrong network is named: {err}");
    let (ok, out, err) = run(&["--regtest", "--rpc", &url], &["balance"]);
    assert!(ok, "--regtest reaches the node: {out} {err}");
    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&node_dir);
}

// Both samples report the same height. Discard the first scan and retry on the new tip.
#[test]
fn scan_retries_a_same_height_reorg() {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let client = RpcClient::new(listener.local_addr().unwrap().to_string()).unwrap();
    let server = std::thread::spawn(move || {
        for (index, tip) in [Some(1), None, Some(2), None, Some(2)].into_iter().enumerate() {
            let (mut stream, _) = listener.accept().unwrap();
            stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
            let mut req = Vec::new();
            let mut buf = [0; 2048];
            while !req.ends_with(b"}") {
                let n = stream.read(&mut buf).unwrap();
                assert!(n > 0);
                req.extend_from_slice(&buf[..n]);
            }
            let req = String::from_utf8(req).unwrap();
            let result = if let Some(id) = tip {
                assert!(req.contains("getinfo"));
                format!(r#"{{"blocks":12,"bestblockhash":"{id:064x}"}}"#)
            } else {
                assert!(req.contains("getutxos"));
                format!(
                    r#"[{{"txid":"{index:064x}","index":0,"amount":{index},"locktype":3,"height":1,"coinbase":false}}]"#
                )
            };
            let body = format!(r#"{{"result":{result},"error":null}}"#);
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        }
    });
    let scan = nb_wallet::scan_lock(&client, [0u8; 32].into()).unwrap();
    assert_eq!(scan.tip_height, 12);
    assert_eq!(scan.utxos.len(), 1);
    assert_eq!(scan.utxos[0].amount, 3);
    server.join().unwrap();
}

#[test]
fn import_uses_a_pipe_and_never_echoes_the_key() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let dir = temp_dir("import-pipe");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("imported.neuwallet");
    let cmd = || {
        let mut c = Command::new(env!("CARGO_BIN_EXE_nb-wallet"));
        c.arg("--wallet").arg(&file).arg("import").env("NB_WALLET_PASSWORD", "test only");
        c
    };
    let rejected = cmd().arg("placeholder").output().unwrap();
    assert!(!rejected.status.success() && !file.exists());
    let key = key_line(&MlDsa65Key::from_seed([42; 32]));
    let mut child =
        cmd().arg("--stdin").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(key.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    for output in [out.stdout, out.stderr] {
        assert!(!String::from_utf8_lossy(&output).contains(key.trim().trim_start_matches("mldsa65:")));
    }
    assert_eq!(
        Wallet::load_with_password(&file, "test only").unwrap().keys[0].lock_data,
        lock_of(&MlDsa65Key::from_seed([42; 32]))
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn noninteractive_send_requires_explicit_approval() {
    let dir = temp_dir("confirm");
    let node = open(&dir, network(demo::TREASURY_LOCK));
    let sk = MlDsa65Key::from_seed([28u8; 32]);
    mine_chain(&node, COINBASE_MATURITY + 1, Some(lock_of(&sk)));
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).unwrap();
    let path = dir.join("test-wallet.txt");
    std::fs::write(&path, key_line(&sk)).unwrap();
    let recipient = nb_wallet::address::encode_address("rneu", [0x42; 32]);
    let send = |approve: bool| {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_nb-wallet"));
        cmd.arg("--regtest").arg("--wallet").arg(&path).arg("--rpc").arg(rpc.addr.to_string()).arg("send");
        if approve {
            cmd.arg("--yes");
        }
        cmd.arg(&recipient).arg("1").output().unwrap()
    };
    let rejected = send(false);
    assert!(!rejected.status.success());
    assert!(
        String::from_utf8_lossy(&rejected.stderr).contains("confirmation requires"),
        "{}",
        String::from_utf8_lossy(&rejected.stderr)
    );
    let preview = String::from_utf8(rejected.stdout).unwrap();
    assert!(preview.contains(&recipient) && preview.contains("change") && preview.contains("fee"));
    let approved = send(true);
    assert!(approved.status.success(), "{}", String::from_utf8_lossy(&approved.stderr));
    assert!(String::from_utf8_lossy(&approved.stdout).contains("txid"));
    drop(rpc);
    drop(node);
    std::fs::remove_dir_all(dir).unwrap();
}
