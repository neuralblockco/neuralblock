// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! `nb-wallet` command line: argument parsing and output only. Keys, scanning,
//! selection and signing are in the library.
//!
//! `--wallet` and `--rpc` come before the command. An error prints
//! `nb-wallet: <error>` on stderr and exits with status 1.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use nb_keystore::legacy::Format;
use nb_wallet::display::{Look, Row};
use nb_wallet::wallet::WalletKey;
use nb_wallet::{Wallet, decode_address, format_amount, parse_amount, pay, scan};
use rand_core::{OsRng, RngCore};
use zeroize::Zeroizing;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("nb-wallet: {e}");
            std::process::exit(1);
        }
    }
}

fn usage() -> String {
    "usage: nb-wallet [--testnet | --regtest] [--wallet FILE] [--rpc URL] [--rpc-cookie FILE] COMMAND\n\
     \n\
     commands:\n\
       new [--passphrase] [--phrase-file FILE]  create a wallet from a new 24-word recovery phrase (shown once), encrypted with a\n\
                           password; --passphrase adds a passphrase to the phrase\n\
       restore [--passphrase]  rebuild a wallet from its 24 words (20 receive and 20 change keys)\n\
       import [--stdin]    read a private key from a hidden prompt or a private pipe\n\
       new-address         derive the next receive address of a phrase wallet\n\
       upgrade             rewrite an older wallet file (key lines, nb-wallet-encrypted, web or treasury vault)\n\
                           as .neuwallet v1, keeping an encrypted backup\n\
       change-password     re-encrypt an existing v1 wallet with a new password\n\
       encrypt             write a plain key-line file as an encrypted .neuwallet file\n\
       list                print the addresses\n\
       address             print the first address\n\
       lock                print the lock of the first key, for nb-node --miner-lock\n\
       lock-of ADDRESS     print the lock data of a neu1q address, for nb-node --miner-lock\n\
       public-key          print the ML-DSA-65 public key of the first key (hex), for a multisig\n\
       balance             scan the node and print the balance\n\
       send [--yes] ADDRESS AMOUNT send coins to a neu1q or neu1p address; more ADDRESS AMOUNT pairs pay\n\
                           several addresses with one transaction\n\
     \n\
     post-quantum multisig (m of up to 100 keys, m <= 16; address neu1p):\n\
       multisig-create M PUBKEY-FILE... [--out FILE]   descriptor of the signers' public keys (from\n\
                           public-key), written to FILE (default multisig.neutreasury); prints the address\n\
       multisig-address DESCRIPTOR                      print the address of a descriptor\n\
       multisig-balance DESCRIPTOR                      the balance of the multisig\n\
       multisig-pay DESCRIPTOR ADDRESS AMOUNT... [--out FILE]   an unsigned spend (default pending.neupay)\n\
       multisig-sign [--yes] PENDING                            add this wallet's signatures (shows the outputs)\n\
       multisig-send [--yes] PENDING                            submit once every input has M signatures\n\
       ask QUESTION        the chain's model answers (options --lane L, --max-tokens N)\n\
       model               the size, training and level of the chain's model\n\
     \n\
     networks: mainnet by default; --testnet or --regtest (address prefix tneu or rneu, node port 17352 or 27352)\n\
     files: wallets .neuwallet (v1, the protocol rules; older wallet files are read and upgraded on the next write,\n\
            after a backup copy), multisig descriptors .neutreasury, pending payments .neupay\n\
     defaults: --wallet wallet.neuwallet (or an existing wallet.txt) --rpc http://127.0.0.1:7352 (17352 testnet, 27352 regtest)\n\
     The password is asked on the terminal, or read from NB_WALLET_PASSWORD; restore reads the words from\n\
     NB_WALLET_PHRASE and a passphrase from NB_WALLET_PASSPHRASE when they are set."
        .to_string()
}

const PASSWORD_ENV: &str = "NB_WALLET_PASSWORD";

/// The default wallet file: `wallet.neuwallet`, or `wallet.txt` when only that older name exists (wallets made before
/// the `.neuwallet` extension keep working without a flag).
fn default_wallet() -> PathBuf {
    let current = PathBuf::from("wallet.neuwallet");
    let older = PathBuf::from("wallet.txt");
    if !current.exists() && older.exists() {
        eprintln!("nb-wallet: using wallet.txt (rename it to wallet.neuwallet; the name is all that changed)");
        return older;
    }
    current
}

/// Opens the wallet file, asking for the password when the file is encrypted.
fn open(path: &Path) -> Result<Wallet, String> {
    if !Wallet::is_encrypted(path).map_err(|e| e.to_string())? {
        return Wallet::load(path).map_err(|e| e.to_string());
    }
    let password = Zeroizing::new(match std::env::var(PASSWORD_ENV) {
        Ok(p) => p,
        Err(_) => rpassword::prompt_password("wallet password: ").map_err(|e| format!("password: {e}"))?,
    });
    Wallet::load_with_password(path, &password).map_err(|e| e.to_string())
}

/// A secret typed twice on the terminal, or read from `env`. The wallet file takes the UTF-8 of the NFKC form of a
/// password or passphrase; the wallet library normalises it (`nb_keystore::nfkc`), as the web and desktop wallets do.
fn new_secret(env: &str, what: &str, allow_empty: bool) -> Result<Zeroizing<String>, String> {
    let secret = Zeroizing::new(match std::env::var(env) {
        Ok(p) => p,
        Err(_) => {
            let first = Zeroizing::new(
                rpassword::prompt_password(format!("new {what}: ")).map_err(|e| format!("{what}: {e}"))?,
            );
            let again = Zeroizing::new(rpassword::prompt_password("again: ").map_err(|e| format!("{what}: {e}"))?);
            if first != again {
                return Err(format!("the two {what}s differ"));
            }
            first.to_string()
        }
    });
    if secret.is_empty() && !allow_empty {
        return Err(format!("the {what} is empty"));
    }
    Ok(secret)
}

/// The password of a new wallet file.
fn new_password() -> Result<Zeroizing<String>, String> {
    new_secret(PASSWORD_ENV, "wallet password", false)
}

/// The passphrase of `new --passphrase` / `restore --passphrase`, or none.
fn passphrase(flag: bool) -> Result<Zeroizing<String>, String> {
    if !flag {
        return Ok(Zeroizing::new(String::new()));
    }
    new_secret("NB_WALLET_PASSPHRASE", "passphrase", false)
}

/// Automated creation never writes recovery material to stdout. Refuse to
/// overwrite a file and require a platform with owner-only creation modes.
fn show_phrase(phrase: &str, destination: Option<&Path>, network: Network) -> Result<(), String> {
    if let Some(path) = destination {
        #[cfg(unix)]
        {
            use std::io::Write;
            use std::os::unix::fs::OpenOptionsExt;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)
                .map_err(|e| format!("phrase file: {e}"))?;
            writeln!(file, "{phrase}").and_then(|_| file.sync_all()).map_err(|e| format!("phrase file: {e}"))?;
            eprintln!("Plaintext recovery file created. Move it to secure offline storage.");
            return Ok(());
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            return Err("use an interactive terminal for wallet creation on this platform".into());
        }
    }
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() || std::env::var_os(PASSWORD_ENV).is_some() {
        if network == Network::Regtest {
            eprintln!("Disposable regtest wallet created without exporting recovery words.");
            return Ok(());
        }
        return Err("use a private terminal without NB_WALLET_PASSWORD or specify --phrase-file FILE on Unix".into());
    }
    let words: Vec<&str> = phrase.split(' ').collect();
    println!("Your recovery phrase. Write the 24 words down, in order, and keep them offline:");
    for (i, row) in words.chunks(4).enumerate() {
        let cells: Vec<String> = row.iter().enumerate().map(|(k, w)| format!("{:>2}. {w:<9}", 4 * i + k + 1)).collect();
        println!("  {}", cells.join(" "));
    }
    println!("Anyone with these words can spend the wallet's coins. They are not shown again.");
    let mut line = String::new();
    print!("Press Enter once they are written down. ");
    std::io::Write::flush(&mut std::io::stdout()).map_err(|e| e.to_string())?;
    std::io::stdin().read_line(&mut line).map_err(|e| e.to_string())?;
    // Clear the words from the screen (ANSI), then check three of them.
    print!("\x1b[2J\x1b[H");
    let mut pick = [0u8; 3];
    OsRng.fill_bytes(&mut pick);
    let mut positions: Vec<usize> = Vec::new();
    for b in pick {
        let mut p = b as usize % 24;
        while positions.contains(&p) {
            p = (p + 1) % 24;
        }
        positions.push(p);
    }
    positions.sort_unstable();
    for p in positions {
        let typed = Zeroizing::new(
            rpassword::prompt_password(format!("word {}: ", p + 1)).map_err(|e| format!("confirmation: {e}"))?,
        );
        if typed.trim().to_ascii_lowercase() != words[p] {
            return Err("that word does not match: nothing was written; run new again".into());
        }
    }
    Ok(())
}

/// The network a command works on: its address prefix and the node's default RPC port.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Network {
    Mainnet,
    Testnet,
    Regtest,
}

impl Network {
    fn name(self) -> &'static str {
        match self {
            Network::Mainnet => "mainnet",
            Network::Testnet => "testnet",
            Network::Regtest => "regtest",
        }
    }

    fn prefix(self) -> &'static str {
        match self {
            Network::Mainnet => "neu",
            Network::Testnet => "tneu",
            Network::Regtest => "rneu",
        }
    }

    fn rpc_port(self) -> u16 {
        match self {
            Network::Mainnet => 7352,
            Network::Testnet => 17352,
            Network::Regtest => 27352,
        }
    }

    /// The network whose address prefix is in use (set from the command line in `run`).
    fn current() -> Network {
        match nb_wallet::address::prefix() {
            "tneu" => Network::Testnet,
            "rneu" => Network::Regtest,
            _ => Network::Mainnet,
        }
    }
}

/// The RPC client of `url`, authenticated with the node's cookie file when one is given (`nb-node --rpc-cookie`).
/// The node must be on this command's network (its `getinfo` says which), so a payment to a testnet address is never
/// built against a mainnet node, or the reverse.
fn client_of(url: &str, cookie: Option<&std::path::Path>) -> Result<nb_wallet::RpcClient, String> {
    let client = nb_wallet::RpcClient::new(url.to_string())?;
    let client = match cookie {
        Some(path) => client.with_cookie_file(path)?,
        None => client,
    };
    let want = Network::current();
    let info = client.call("getinfo", vec![])?;
    let theirs = info.get("network").and_then(nb_json::Value::as_str).unwrap_or("");
    if theirs != want.name() {
        let flag = match theirs {
            "testnet" => " (add --testnet)",
            "regtest" => " (add --regtest)",
            _ => "",
        };
        return Err(format!("the node at {url} is on {theirs}, this command on {}{flag}", want.name()));
    }
    Ok(client)
}

fn confirmation_args(args: &[String]) -> (bool, &[String]) {
    match args {
        [flag, rest @ ..] if flag == "--yes" => (true, rest),
        _ => (false, args),
    }
}

fn confirm(action: &str, approved: bool) -> Result<(), String> {
    if approved {
        return Ok(());
    }
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err(
            "confirmation requires a terminal; explicitly pass --yes after the command for unattended use".into()
        );
    }
    print!("Type {action} to confirm or press Enter to cancel: ");
    std::io::Write::flush(&mut std::io::stdout()).map_err(|e| e.to_string())?;
    let mut reply = String::new();
    std::io::stdin().read_line(&mut reply).map_err(|e| e.to_string())?;
    if reply.trim() != action {
        return Err("cancelled".into());
    }
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    let mut wallet_path: Option<PathBuf> = None;
    let mut rpc_url: Option<String> = None;
    let mut network = Network::Mainnet;
    let mut cookie: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wallet" => {
                wallet_path = Some(PathBuf::from(args.get(i + 1).ok_or("--wallet needs a value")?));
                i += 2;
            }
            "--rpc" => {
                rpc_url = Some(args.get(i + 1).ok_or("--rpc needs a value")?.clone());
                i += 2;
            }
            "--testnet" => {
                network = Network::Testnet;
                i += 1;
            }
            "--regtest" => {
                network = Network::Regtest;
                i += 1;
            }
            "--rpc-cookie" => {
                cookie = Some(PathBuf::from(args.get(i + 1).ok_or("--rpc-cookie needs a value")?));
                i += 2;
            }
            "--help" | "-h" => {
                println!("{}", usage());
                return Ok(());
            }
            _ => break,
        }
    }
    let wallet_path = wallet_path.unwrap_or_else(default_wallet);
    // The network fixes the address prefix (before any key is loaded) and the default RPC port.
    nb_wallet::address::set_prefix(network.prefix());
    let rpc_url = rpc_url.unwrap_or_else(|| format!("http://127.0.0.1:{}", network.rpc_port()));
    let command = args.get(i).map(String::as_str).unwrap_or("");
    match command {
        "new" | "restore" => {
            let restore = command == "restore";
            let options = &args[(i + 1).min(args.len())..];
            let mut with_passphrase = false;
            let mut destination = None;
            let mut flags = options.iter();
            while let Some(option) = flags.next() {
                match option.as_str() {
                    "--passphrase" if !with_passphrase => with_passphrase = true,
                    "--phrase-file" if !restore && destination.is_none() => {
                        let file = Path::new(flags.next().ok_or("--phrase-file requires a new file")?);
                        if file == wallet_path {
                            return Err("use separate wallet and phrase paths".into());
                        }
                        destination = Some(file);
                    }
                    _ => return Err("invalid or duplicate wallet creation option".into()),
                }
            }
            if std::fs::metadata(&wallet_path).map(|m| m.len()).unwrap_or(0) > 0 {
                return Err(format!("{} already exists", wallet_path.display()));
            }
            let phrase = if restore {
                let typed = Zeroizing::new(match std::env::var("NB_WALLET_PHRASE") {
                    Ok(p) => p,
                    Err(_) => rpassword::prompt_password("recovery phrase (24 words): ")
                        .map_err(|e| format!("phrase: {e}"))?,
                });
                nb_keystore::phrase::normalize_phrase(&typed).map_err(|e| e.to_string())?
            } else {
                let mut entropy = Zeroizing::new([0u8; 32]);
                OsRng.fill_bytes(&mut entropy[..]);
                nb_keystore::phrase_from_entropy(&entropy)
            };
            let passphrase = passphrase(with_passphrase)?;
            let password = new_password()?;
            if !restore {
                show_phrase(&phrase, destination, network)?;
            }
            let wallet = Wallet::create_from_phrase(&wallet_path, &phrase, &passphrase, &password, restore)
                .map_err(|e| e.to_string())?;
            let first: Vec<String> = wallet.keys.iter().take(1).map(|k| k.address.clone()).collect();
            print!("{}", Look::detect().created(&wallet.path, &first));
            if restore {
                let data = wallet.data();
                println!("keys    {} receive and {} change keys derived", data.next_receive, data.next_change);
            }
            Ok(())
        }
        "change-password" => {
            if args.len() != i + 1 {
                return Err("change-password takes no arguments".into());
            }
            if Wallet::format_of(&wallet_path).map_err(|e| e.to_string())? != Format::V1 {
                return Err("upgrade the wallet to v1 first".into());
            }
            let mut wallet = open(&wallet_path)?;
            let next = new_secret("NB_WALLET_NEW_PASSWORD", "wallet password", false)?;
            wallet.encrypt(&next).map_err(|e| e.to_string())?;
            println!("Password changed. Update any saved password separately. Existing backups are unchanged.");
            Ok(())
        }
        "encrypt" | "upgrade" => {
            let format = Wallet::format_of(&wallet_path).map_err(|e| e.to_string())?;
            if format == Format::V1 {
                return Err(format!("{} is already a .neuwallet v1 file", wallet_path.display()));
            }
            if command == "encrypt" && format != Format::KeyLines {
                return Err(format!("the wallet is already encrypted ({}): use upgrade", format.name()));
            }
            let mut wallet = open(&wallet_path)?;
            // A plain key-line file gets a new password; an encrypted one keeps the password it was opened with.
            if !wallet.has_password() {
                wallet.set_password(&new_password()?);
            }
            wallet.save().map_err(|e| e.to_string())?;
            println!("{} is now a .neuwallet v1 file (it was {})", wallet.path, format.name());
            Ok(())
        }
        "new-address" => {
            let mut wallet = open(&wallet_path)?;
            let address = wallet.new_address().map_err(|e| e.to_string())?.address.clone();
            if !wallet.has_password() {
                wallet.set_password(&new_password()?);
            }
            wallet.save().map_err(|e| e.to_string())?;
            println!("address {address}");
            Ok(())
        }
        "import" => {
            let secret = match &args[i + 1..] {
                [] => Zeroizing::new(rpassword::prompt_password("private key: ").map_err(|e| e.to_string())?),
                [flag] if flag == "--stdin" && !std::io::stdin().is_terminal() => {
                    let mut line = Zeroizing::new(String::new());
                    std::io::stdin().read_line(&mut line).map_err(|e| e.to_string())?;
                    line
                }
                _ => {
                    return Err(
                        "import takes no secret arguments. Use the hidden prompt or --stdin with a private pipe".into(),
                    );
                }
            };
            let raw = secret.trim();
            let line = Zeroizing::new(format!(
                "{}{}",
                nb_wallet::wallet::KEY_PREFIX,
                raw.strip_prefix(nb_wallet::wallet::KEY_PREFIX).unwrap_or(raw)
            ));
            let key = WalletKey::from_text(&line).map_err(|e| e.to_string())?;
            let address = key.address.clone();
            let mut wallet = if wallet_path.exists() {
                open(&wallet_path)?
            } else {
                Wallet::empty(wallet_path.display().to_string())
            };
            if wallet.key_for_lock(&key.lock_data).is_none() {
                wallet.keys.push(key);
                if !wallet.has_password() {
                    wallet.set_password(&new_password()?);
                }
                wallet.save().map_err(|e| e.to_string())?;
            }
            println!("address {address}");
            Ok(())
        }
        "list" => {
            let wallet = open(&wallet_path)?;
            for key in &wallet.keys {
                println!("{}", key.address);
            }
            Ok(())
        }
        "address" => {
            let wallet = open(&wallet_path)?;
            let key = wallet.keys.first().ok_or("wallet has no keys")?;
            println!("{}", key.address);
            Ok(())
        }
        "lock" => {
            let wallet = open(&wallet_path)?;
            let key = wallet.keys.first().ok_or("wallet has no keys")?;
            println!("{}", key.lock_hex());
            Ok(())
        }
        "public-key" => {
            let wallet = open(&wallet_path)?;
            let key = wallet.keys.first().ok_or("wallet has no keys")?;
            println!("{}", key.public_hex());
            Ok(())
        }
        "lock-of" => {
            let address = args.get(i + 1).ok_or("lock-of needs an address")?;
            let lock = decode_address(nb_wallet::address::prefix(), address).map_err(|e| e.to_string())?.lock_data;
            println!("{}", lock.iter().map(|b| format!("{b:02x}")).collect::<String>());
            Ok(())
        }
        "ask" => {
            // nb-wallet ask "question" [--lane L] [--max-tokens N]: the chain's model answers through the node
            let question = args.get(i + 1).ok_or("ask needs a question")?;
            let mut req = std::collections::BTreeMap::new();
            req.insert("question".to_string(), nb_json::Value::String(question.clone()));
            let mut k = i + 2;
            while k < args.len() {
                let v = args.get(k + 1).ok_or_else(|| format!("{} needs a value", args[k]))?;
                let n: i64 = v.parse().map_err(|_| format!("{} needs a number", args[k]))?;
                match args[k].as_str() {
                    "--lane" => req.insert("lane".to_string(), nb_json::Value::Number(n)),
                    "--max-tokens" => req.insert("max_tokens".to_string(), nb_json::Value::Number(n)),
                    other => return Err(format!("unknown option {other}")),
                };
                k += 2;
            }
            let client = client_of(&rpc_url, cookie.as_deref())?;
            let r = client.call_timeout(
                "askmodel",
                vec![nb_json::Value::Object(req)],
                std::time::Duration::from_secs(900),
            )?;
            let s = |key: &str| r.get(key).and_then(nb_json::Value::as_str).unwrap_or("?").to_string();
            let n = |key: &str| r.get(key).and_then(nb_json::Value::as_i64).unwrap_or(0);
            println!("{}", s("answer"));
            println!(
                "\n-- the chain's model at height {}, lane {}, size {}, level {} ({}); {} tokens in {:.1} s",
                n("height"),
                n("lane"),
                s("size"),
                s("level"),
                s("level_reason"),
                n("tokens"),
                n("ms") as f64 / 1000.0
            );
            if s("level") == "L0" || s("level") == "unrated" {
                println!("-- the model is trained from scratch by mining and is still weak: expect little sense yet");
            }
            Ok(())
        }
        "model" => {
            // nb-wallet model: size, training so far and level of the chain's model
            let client = client_of(&rpc_url, cookie.as_deref())?;
            let r = client.call("getmodelstats", Vec::new())?;
            let s = |key: &str| r.get(key).and_then(nb_json::Value::as_str).unwrap_or("?").to_string();
            let n = |key: &str| r.get(key).and_then(nb_json::Value::as_i64).unwrap_or(0);
            println!("size            {} ({} parameters, {} active)", s("size"), n("params_total"), n("params_active"));
            println!(
                "layout          {} layers, width {}, {} lane(s), generation {}",
                n("layers"),
                n("width"),
                n("lanes"),
                n("generation")
            );
            println!("tokens trained  {}", n("tokens_trained"));
            println!("model steps     {}", n("steps"));
            println!("height          {}", n("height"));
            println!("level           {} ({})", s("level"), s("level_reason"));
            if let Some(e) = r.get("evaluation") {
                let en = |key: &str| e.get(key).and_then(nb_json::Value::as_i64);
                if let Some(b) = en("bits_per_byte_milli") {
                    println!("bits per byte   {:.3}", b as f64 / 1000.0);
                }
                if let Some(q) = en("quiz_permille") {
                    println!("NeuralBlock quiz {:.1}%", q as f64 / 10.0);
                }
                for b in e.get("benchmarks").and_then(nb_json::Value::as_array).unwrap_or(&[]) {
                    let name = b.get("name").and_then(nb_json::Value::as_str).unwrap_or("?");
                    let acc = b.get("accuracy_permille").and_then(nb_json::Value::as_i64).unwrap_or(0);
                    let ch = b.get("chance_permille").and_then(nb_json::Value::as_i64).unwrap_or(0);
                    println!("  {name:<14} {:.1}% (chance {:.1}%)", acc as f64 / 10.0, ch as f64 / 10.0);
                }
                if let Some(h) = e.get("suite_hash").and_then(nb_json::Value::as_str) {
                    println!("suite           {h}");
                }
            }
            Ok(())
        }
        "balance" => {
            let wallet = open(&wallet_path)?;
            let client = client_of(&rpc_url, cookie.as_deref())?;
            let scan = scan(&client, &wallet).map_err(|e| e.to_string())?;
            let next = scan.tip_height + 1;
            let mut rows = Vec::new();
            for key in &wallet.keys {
                let confirmed: u64 = scan
                    .utxos
                    .iter()
                    .filter(|u| key.controls(u.lock_type, &u.lock_data) && u.mature(next))
                    .map(|u| u.amount)
                    .sum();
                // coinbase outputs younger than COINBASE_MATURITY blocks
                let pending: u64 = scan
                    .utxos
                    .iter()
                    .filter(|u| key.controls(u.lock_type, &u.lock_data) && !u.mature(next))
                    .map(|u| u.amount)
                    .sum();
                rows.push(Row {
                    address: key.address.clone(),
                    confirmed: format_amount(confirmed),
                    immature: (pending > 0).then(|| format_amount(pending)),
                });
            }
            print!("{}", Look::detect().balance(scan.tip_height, &rows, &format_amount(scan.mature_balance())));
            Ok(())
        }
        "send" => {
            // one or several pairs: ADDRESS AMOUNT [ADDRESS AMOUNT ...], all paid by one transaction
            let (approved, pairs) = confirmation_args(&args[i + 1..]);
            if pairs.is_empty() || !pairs.len().is_multiple_of(2) {
                return Err("send needs an address and an amount for each recipient".into());
            }
            let mut payments = Vec::with_capacity(pairs.len() / 2);
            for pair in pairs.chunks(2) {
                let lock =
                    decode_address(nb_wallet::address::prefix(), &pair[0]).map_err(|e| format!("{}: {e}", pair[0]))?;
                let amount = parse_amount(&pair[1]).map_err(|e| format!("{}: {e}", pair[1]))?;
                payments.push((lock, amount));
            }
            let wallet = open(&wallet_path)?;
            let change = wallet.keys.first().ok_or("wallet has no keys")?.lock_data;
            let client = client_of(&rpc_url, cookie.as_deref())?;
            let scan = scan(&client, &wallet).map_err(|e| e.to_string())?;
            // The scan reads blocks only, not the mempool: an output spent by a
            // pending transaction can be selected again, and the node refuses a
            // payment that spends it a second time.
            // the chain id is the genesis block id
            let chain_id_text = client.block_hash(0)?;
            let chain_id = decode_hex32(&chain_id_text).ok_or("bad genesis hash")?;
            let (tx, selection) =
                pay(&wallet, &scan.mature(), &payments, &chain_id, change).map_err(|e| e.to_string())?;
            println!("network  {}", network.name());
            for (lock, amount) in &payments {
                println!(
                    "pays     {} NEU to {}",
                    format_amount(*amount),
                    nb_wallet::address::encode_address(network.prefix(), *lock)
                );
            }
            println!("total    {} NEU before fees", format_amount(selection.target));
            println!("change   {} NEU to {}", format_amount(selection.change), wallet.keys[0].address);
            println!("fee      {} NEU", format_amount(selection.fee));
            confirm("SEND", approved)?;
            let txid = client.send_raw_transaction(&hex(&tx.encode()))?;
            println!("txid     {txid}");
            Ok(())
        }
        command if command.starts_with("multisig-") => {
            multisig(command, &args[i + 1..], &wallet_path, &rpc_url, cookie.as_deref())
        }
        "" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown command {other}")),
    }
}

/// The `--out FILE` option among `rest` (default `default`), and the other arguments.
fn split_out(rest: &[String], default: &str) -> Result<(PathBuf, Vec<String>), String> {
    let mut out = PathBuf::from(default);
    let mut others = Vec::new();
    let mut k = 0;
    while k < rest.len() {
        if rest[k] == "--out" {
            out = PathBuf::from(rest.get(k + 1).ok_or("--out needs a file")?);
            k += 2;
        } else {
            others.push(rest[k].clone());
            k += 1;
        }
    }
    Ok((out, others))
}

fn read(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

/// Writes a new file; refuses to replace one.
fn write_new(path: &Path, text: &str) -> Result<(), String> {
    if path.exists() {
        return Err(format!("{} already exists", path.display()));
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn multisig(
    command: &str,
    rest: &[String],
    wallet_path: &Path,
    rpc_url: &str,
    cookie: Option<&Path>,
) -> Result<(), String> {
    use nb_wallet::multisig::{Descriptor, Pending};
    let descriptor_at = |k: usize| -> Result<Descriptor, String> {
        Descriptor::parse(&read(rest.get(k).ok_or("a descriptor file is needed")?)?)
    };
    match command {
        "multisig-create" => {
            let (out, args) = split_out(rest, "multisig.neutreasury")?;
            let m: u8 = args.first().and_then(|t| t.parse().ok()).ok_or("multisig-create needs M first")?;
            let mut keys = Vec::new();
            for file in &args[1..] {
                let text = read(file)?;
                let text = text.trim();
                if !text.len().is_multiple_of(2) || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(format!("{file}: not a hex public key"));
                }
                let bytes: Vec<u8> = (0..text.len() / 2)
                    .map(|k| u8::from_str_radix(text.get(2 * k..2 * k + 2).unwrap_or("zz"), 16))
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("{file}: not a hex public key"))?;
                keys.push(bytes.try_into().map_err(|_| format!("{file}: not a 1,952-byte ML-DSA-65 public key"))?);
            }
            let descriptor = Descriptor::new(m, keys)?;
            write_new(&out, &descriptor.to_text())?;
            println!("{m}-of-{} multisig written to {}", descriptor.keys.len(), out.display());
            println!("address {}", descriptor.address());
            Ok(())
        }
        "multisig-address" => {
            println!("{}", descriptor_at(0)?.address());
            Ok(())
        }
        "multisig-balance" => {
            let descriptor = descriptor_at(0)?;
            let client = client_of(rpc_url, cookie)?;
            let scan = nb_wallet::scan_lock(&client, descriptor.lock()).map_err(|e| e.to_string())?;
            println!("address   {}", descriptor.address());
            println!(
                "balance   {} NEU (spendable at height {})",
                format_amount(scan.mature_balance()),
                scan.tip_height + 1
            );
            Ok(())
        }
        "multisig-pay" => {
            let (out, args) = split_out(rest, "pending.neupay")?;
            let descriptor = descriptor_at(0)?;
            let pairs = &args[1.min(args.len())..];
            if pairs.is_empty() || !pairs.len().is_multiple_of(2) {
                return Err("multisig-pay needs an address and an amount for each recipient".into());
            }
            let mut payments = Vec::new();
            for pair in pairs.chunks(2) {
                let lock =
                    decode_address(nb_wallet::address::prefix(), &pair[0]).map_err(|e| format!("{}: {e}", pair[0]))?;
                payments.push((lock, parse_amount(&pair[1]).map_err(|e| format!("{}: {e}", pair[1]))?));
            }
            let client = client_of(rpc_url, cookie)?;
            let scan = nb_wallet::scan_lock(&client, descriptor.lock()).map_err(|e| e.to_string())?;
            let chain_id = decode_hex32(&client.block_hash(0)?).ok_or("bad genesis hash")?;
            let pending = Pending::pay(&descriptor, &scan.mature(), &payments, chain_id).map_err(|e| e.to_string())?;
            write_new(&out, &pending.to_text())?;
            println!(
                "unsigned spend written to {}: {} inputs; each signer runs multisig-sign on it",
                out.display(),
                pending.tx.inputs.len()
            );
            Ok(())
        }
        "multisig-sign" => {
            let (approved, rest) = confirmation_args(rest);
            let [path] = rest else {
                return Err("multisig-sign needs one pending file".into());
            };
            let mut pending = Pending::parse(&read(path)?)?;
            // The spend must be for the node's chain and spend only this multisig's outputs before anything is shown
            // or signed.
            let client = client_of(rpc_url, cookie)?;
            let chain_id = decode_hex32(&client.block_hash(0)?).ok_or("bad genesis hash")?;
            pending.check(&chain_id).map_err(|e| e.to_string())?;
            println!(
                "multisig  {}-of-{} {}",
                pending.descriptor.m,
                pending.descriptor.keys.len(),
                pending.descriptor.address()
            );
            for (txid, index, amount, address) in pending.inputs() {
                println!("spends    {} NEU of {address} ({}:{index})", format_amount(amount), hex(&txid));
            }
            for (address, amount) in pending.summary() {
                println!("pays      {} NEU to {address}", format_amount(amount));
            }
            let fee = pending.fee().ok_or("the outputs are larger than the inputs")?;
            println!("fee       {} NEU", format_amount(fee));
            let wallet = open(wallet_path)?;
            confirm("SIGN", approved)?;
            let added = pending.sign(&wallet, &chain_id).map_err(|e| e.to_string())?;
            if added == 0 {
                return Err("this wallet holds none of the multisig's keys (or has signed already)".into());
            }
            std::fs::write(path, pending.to_text()).map_err(|e| format!("{path}: {e}"))?;
            println!("signatures added {added}; {} of {} on every input", pending.signed(), pending.descriptor.m);
            Ok(())
        }
        "multisig-send" => {
            let (approved, rest) = confirmation_args(rest);
            let [path] = rest else {
                return Err("multisig-send needs one pending file".into());
            };
            let pending = Pending::parse(&read(path)?)?;
            let client = client_of(rpc_url, cookie)?;
            let chain_id = decode_hex32(&client.block_hash(0)?).ok_or("bad genesis hash")?;
            pending.check(&chain_id).map_err(|e| e.to_string())?;
            let tx = pending.finish().map_err(|e| e.to_string())?;
            println!("network  {}", Network::current().name());
            for (address, amount) in pending.summary() {
                println!("pays      {} NEU to {address}", format_amount(amount));
            }
            println!("fee       {} NEU", format_amount(pending.fee().ok_or("invalid fee")?));
            confirm("SEND", approved)?;
            let txid = client.send_raw_transaction(&hex(&tx.encode()))?;
            println!("txid     {txid}");
            Ok(())
        }
        other => Err(format!("unknown command {other}")),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn decode_hex32(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}
