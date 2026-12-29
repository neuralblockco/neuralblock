// NeuralBlock DNS seeder (tooling, not consensus).
//! `nb-seeder --zone seed1.example.org --ns ns1.example.org --mbox hostmaster.example.org --pin full.example.org:7350`
//!
//! Options:
//! - `--testnet` / `--regtest`: the network (mainnet by default);
//! - `--zone NAME`: the seed name answered (required); `--ns NAME`: its name server (required); `--mbox NAME`: the SOA
//!   mailbox (default `hostmaster.` + the zone);
//! - `--pin HOST:PORT` (repeatable): always in every answer, first (the project's full node);
//! - `--seed HOST:PORT` (repeatable): where the crawl starts besides the pinned nodes;
//! - `--listen ADDR` (default `0.0.0.0:53`; port 53 needs root or `CAP_NET_BIND_SERVICE`);
//! - `--db FILE` (default `nb-seeder-NETWORK.txt`): the crawled book, saved every 5 minutes and read at start;
//! - `--threads N` (default 32): crawls at once; `--ttl SECONDS` (default 60);
//! - `--allow-local`: test runs only: hand out loopback and private addresses on any port.
//!
//! DNS setup: delegate the zone to this host, e.g. `seed1.example.org. NS ns1.example.org.` and
//! `ns1.example.org. A <this host's IPv4>`. Nodes then use `seed1.example.org:7350` as a seed.

use std::net::SocketAddr;
use std::time::Duration;

use nb_node::params::{Network, PROTOCOL_VERSION};
use nb_seeder::crawl::NetId;
use nb_seeder::dns::Zone;
use nb_seeder::{Config, Seeder};

fn usage() -> ! {
    eprintln!(
        "usage: nb-seeder [--testnet|--regtest] --zone NAME --ns NAME [--mbox NAME] [--pin HOST:PORT]... \
         [--seed HOST:PORT]... [--listen ADDR] [--relay-listen ADDR] [--db FILE] [--threads N] [--ttl SECONDS]"
    );
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut network = Network::Mainnet;
    let (mut zone, mut ns, mut mbox, mut db) = (None, None, None, None);
    let (mut pinned, mut seeds) = (Vec::new(), Vec::new());
    let (mut listen, mut threads, mut ttl) = ("0.0.0.0:53".to_string(), 32usize, 60u32);
    let mut allow_local = false;
    let mut relay_listen: Option<SocketAddr> = None;
    let mut i = 0;
    let value = |i: usize| args.get(i + 1).cloned().unwrap_or_else(|| usage());
    while i < args.len() {
        match args[i].as_str() {
            "--testnet" => network = Network::Testnet,
            "--regtest" => network = Network::Regtest,
            "--allow-local" => allow_local = true,
            "--zone" => zone = Some(value(i).trim_end_matches('.').to_ascii_lowercase()),
            "--ns" => ns = Some(value(i).trim_end_matches('.').to_ascii_lowercase()),
            "--mbox" => mbox = Some(value(i).trim_end_matches('.').to_ascii_lowercase()),
            "--pin" => pinned.push(value(i)),
            "--seed" => seeds.push(value(i)),
            "--listen" => listen = value(i),
            "--db" => db = Some(value(i)),
            "--threads" => threads = value(i).parse().unwrap_or_else(|_| usage()),
            "--ttl" => ttl = value(i).parse().unwrap_or_else(|_| usage()),
            "--relay-listen" => {
                relay_listen = Some(value(i).parse().unwrap_or_else(|_| {
                    eprintln!("nb-seeder: --relay-listen takes an address such as 0.0.0.0:7350");
                    std::process::exit(2)
                }))
            }
            "-h" | "--help" => usage(),
            other => {
                eprintln!("nb-seeder: unknown option {other}");
                usage()
            }
        }
        i += if matches!(args[i].as_str(), "--testnet" | "--regtest" | "--allow-local") { 1 } else { 2 };
    }
    let (Some(zone_name), Some(ns)) = (zone, ns) else { usage() };
    let mbox = mbox.unwrap_or_else(|| format!("hostmaster.{zone_name}"));
    let (port, _, _) = network.ports();
    let net = NetId { magic: network.magic(), genesis: network.genesis().id(), protocol: PROTOCOL_VERSION, port };
    let listen = listen.parse().unwrap_or_else(|_| {
        eprintln!("nb-seeder: --listen takes an address such as 0.0.0.0:53");
        std::process::exit(2)
    });
    let cfg = Config {
        net,
        zone: Zone { name: zone_name.clone(), ns, mbox, ttl },
        listen,
        pinned: pinned.clone(),
        seeds,
        db_path: Some(db.unwrap_or_else(|| format!("nb-seeder-{}.txt", network.name())).into()),
        threads,
        allow_local,
        refresh: Duration::from_secs(5),
        relay_listen,
    };
    let seeder = Seeder::new(cfg);
    match seeder.start() {
        Ok(addr) => println!("nb-seeder {}: {} on {addr}, pinned {:?}", env!("CARGO_PKG_VERSION"), zone_name, pinned),
        Err(e) => {
            eprintln!("nb-seeder: cannot listen on {listen}: {e}");
            std::process::exit(1)
        }
    }
    loop {
        std::thread::sleep(Duration::from_secs(60));
        let (known, good) = seeder.counts();
        println!("{} known, {} good", known, good);
    }
}
