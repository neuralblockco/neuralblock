// NeuralBlock DNS seeder (tooling, not consensus).
//! `nb-seeder`: a DNS seeder for NeuralBlock, in the manner of Bitcoin's `bitcoin-seeder`.
//!
//! It crawls the peer-to-peer network (a handshake and `getaddr` with every node it hears of, again every few
//! minutes) and answers DNS queries for its seed name (`seed1.example.org`) with a rotating set of nodes that are
//! reachable now, on the right network and protocol, listening on the network's default port and near the tip. New
//! nodes resolve the name and put every address in their address book.
//!
//! **Pinned nodes** (`--pin HOST:PORT`, the project's own full node) are always in an answer, first, so a node that
//! finds nothing else still reaches the network. They are crawled too, and their peers are learned.
//!
//! Responsiveness: answers come from a list refreshed every few seconds, never from a crawl in progress; a node is
//! handed out only if it answered a crawl in the last 30 minutes, and good nodes are crawled again every 8 minutes,
//! so a node that goes away leaves the answers quickly; the TTL is 60 s, so resolvers ask again and clients get fresh
//! nodes; answers rotate (a weighted random draw, reliable long-running nodes more often) and take at most one node per
//! network group, so load spreads and no provider dominates.

pub mod crawl;
pub mod db;
pub mod dns;
pub mod relay;

use std::net::{IpAddr, SocketAddr, TcpListener, ToSocketAddrs, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::Duration;

use crawl::{NetId, probe};
use db::{Db, Rng, now, pick};
use dns::{Records, Zone};

#[derive(Debug, Clone)]
pub struct Config {
    pub net: NetId,
    pub zone: Zone,
    /// The UDP address to answer DNS on (port 53 in production: needs root or CAP_NET_BIND_SERVICE).
    pub listen: SocketAddr,
    /// Always in every answer, first: `HOST:PORT`, resolved again every few minutes.
    pub pinned: Vec<String>,
    /// Where the crawl starts besides the pinned nodes.
    pub seeds: Vec<String>,
    pub db_path: Option<PathBuf>,
    /// Crawls running at once.
    pub threads: usize,
    /// Tests: hand out loopback and private addresses on any port.
    pub allow_local: bool,
    /// How often the answer list is rebuilt from the book.
    pub refresh: Duration,
    /// A TCP address to serve addresses on over the p2p protocol (relay mode, for hosts that expose only TCP -- no
    /// UDP/53 DNS). `None` to not run it.
    pub relay_listen: Option<SocketAddr>,
}

/// The state the DNS thread answers from: the pinned addresses and the good nodes, best first.
#[derive(Default)]
struct Answers {
    pinned: Vec<SocketAddr>,
    good: Vec<(SocketAddr, f64)>,
    serial: u32,
}

pub struct Seeder {
    cfg: Config,
    db: Arc<Mutex<Db>>,
    answers: Arc<RwLock<Answers>>,
    stop: Arc<AtomicBool>,
}

fn resolve(target: &str) -> Vec<SocketAddr> {
    target.to_socket_addrs().map(|a| a.collect()).unwrap_or_default()
}

impl Seeder {
    pub fn new(cfg: Config) -> Seeder {
        let mut db = Db::new(cfg.net.port);
        db.allow_local = cfg.allow_local;
        if let Some(p) = &cfg.db_path {
            db.load(p);
        }
        Seeder {
            cfg,
            db: Arc::new(Mutex::new(db)),
            answers: Arc::new(RwLock::new(Answers::default())),
            stop: Arc::default(),
        }
    }

    /// The addresses one answer would carry now (pinned first, then a rotating draw of good nodes).
    pub fn current_answer(&self, rng: &mut Rng) -> Records {
        build_records(&self.answers.read().expect("answers"), self.cfg.allow_local, rng)
    }

    /// Known addresses and good ones (for status and tests).
    pub fn counts(&self) -> (usize, usize) {
        let db = self.db.lock().expect("db");
        (db.entries.len(), db.good(now()).len())
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    /// Starts the crawler, the answer refresher, the saver and the DNS server; returns the DNS socket's address.
    pub fn start(&self) -> std::io::Result<SocketAddr> {
        let socket = UdpSocket::bind(self.cfg.listen)?;
        let local = socket.local_addr()?;
        // Bootstrap: the pinned nodes and the seeds, resolved now.
        {
            let mut db = self.db.lock().expect("db");
            for t in self.cfg.pinned.iter().chain(&self.cfg.seeds) {
                let addrs = resolve(t);
                // The command-line nodes are learned even when local (the operator named them).
                for a in addrs {
                    db.entries.entry(a).or_insert(db::Entry { first_seen: now(), ..db::Entry::default() });
                }
            }
        }
        self.spawn_crawlers();
        self.spawn_refresher();
        self.spawn_dns(socket);
        if let Some(ra) = self.cfg.relay_listen {
            self.spawn_relay(TcpListener::bind(ra)?);
        }
        Ok(local)
    }

    /// Serves addresses over the p2p protocol on a TCP listener (relay mode): one thread accepts, each connection is
    /// served on its own and answered from the current `answers` (the pinned nodes and the good peers).
    fn spawn_relay(&self, listener: TcpListener) {
        let (net, answers, allow_local, stop) =
            (self.cfg.net.clone(), self.answers.clone(), self.cfg.allow_local, self.stop.clone());
        thread::spawn(move || {
            for conn in listener.incoming() {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(stream) = conn else { continue };
                let (net, answers) = (net.clone(), answers.clone());
                thread::spawn(move || {
                    let (pinned, good) = {
                        let a = answers.read().expect("answers");
                        (a.pinned.clone(), a.good.clone())
                    };
                    crate::relay::serve(stream, &net, &pinned, &good, allow_local);
                });
            }
        });
    }

    fn spawn_crawlers(&self) {
        // Workers take due addresses from a shared queue, so a slow node never holds up the others.
        let queue: Arc<Mutex<Vec<SocketAddr>>> = Arc::default();
        let in_flight: Arc<Mutex<Vec<SocketAddr>>> = Arc::default();
        for _ in 0..self.cfg.threads.max(1) {
            let (db, net, stop, queue, in_flight) =
                (self.db.clone(), self.cfg.net.clone(), self.stop.clone(), queue.clone(), in_flight.clone());
            thread::spawn(move || {
                let mut rng = Rng::new();
                while !stop.load(Ordering::SeqCst) {
                    let next = queue.lock().expect("queue").pop();
                    let Some(addr) = next else {
                        thread::sleep(Duration::from_millis(200));
                        continue;
                    };
                    let result = probe(addr, &net, rng.next_u64());
                    let t = now();
                    let mut d = db.lock().expect("db");
                    match result {
                        Ok(p) => {
                            d.record(addr, t, Some((p.height, p.services, p.user_agent)));
                            d.learn(&p.addrs, t);
                        }
                        Err(_) => d.record(addr, t, None),
                    }
                    drop(d);
                    in_flight.lock().expect("in flight").retain(|a| *a != addr);
                }
            });
        }
        // The scheduler: every second, queue what is due and not already being crawled.
        let (db, stop, threads) = (self.db.clone(), self.stop.clone(), self.cfg.threads.max(1));
        thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                let busy = in_flight.lock().expect("in flight").clone();
                let room = (threads * 4).saturating_sub(queue.lock().expect("queue").len());
                if room > 0 {
                    let due = db.lock().expect("db").due(now(), room + busy.len());
                    let mut q = queue.lock().expect("queue");
                    let mut f = in_flight.lock().expect("in flight");
                    let fresh: Vec<SocketAddr> =
                        due.into_iter().filter(|a| !busy.contains(a) && !q.contains(a)).take(room).collect();
                    for a in fresh {
                        // Mark tried now, so the scheduler does not queue it again while it waits.
                        if let Some(e) = db.lock().expect("db").entries.get_mut(&a) {
                            e.last_try = e.last_try.max(1);
                        }
                        q.insert(0, a);
                        f.push(a);
                    }
                }
                thread::sleep(Duration::from_secs(1));
            }
        });
    }

    fn spawn_refresher(&self) {
        let (db, answers, stop, cfg) = (self.db.clone(), self.answers.clone(), self.stop.clone(), self.cfg.clone());
        thread::spawn(move || {
            let mut last_pin = None::<std::time::Instant>;
            let mut last_save = std::time::Instant::now();
            let mut pinned: Vec<SocketAddr> = Vec::new();
            while !stop.load(Ordering::SeqCst) {
                if last_pin.is_none_or(|t| t.elapsed() > Duration::from_secs(300)) {
                    let fresh: Vec<SocketAddr> = cfg.pinned.iter().flat_map(|t| resolve(t)).collect();
                    if !fresh.is_empty() {
                        pinned = fresh;
                    }
                    last_pin = Some(std::time::Instant::now());
                }
                let t = now();
                let good = {
                    let mut d = db.lock().expect("db");
                    d.prune(t, &pinned);
                    d.good(t)
                };
                {
                    let mut a = answers.write().expect("answers");
                    a.pinned = pinned.clone();
                    a.good = good.into_iter().filter(|(g, _)| !pinned.contains(g)).collect();
                    a.serial = t as u32;
                }
                if let Some(p) = &cfg.db_path
                    && last_save.elapsed() > Duration::from_secs(300)
                {
                    let _ = db.lock().expect("db").save(p);
                    last_save = std::time::Instant::now();
                }
                thread::sleep(cfg.refresh);
            }
            if let Some(p) = &cfg.db_path {
                let _ = db.lock().expect("db").save(p);
            }
        });
    }

    fn spawn_dns(&self, socket: UdpSocket) {
        let (answers, stop, zone, allow_local) =
            (self.answers.clone(), self.stop.clone(), self.cfg.zone.clone(), self.cfg.allow_local);
        let _ = socket.set_read_timeout(Some(Duration::from_millis(500)));
        thread::spawn(move || {
            let mut rng = Rng::new();
            let mut buf = [0u8; 1500];
            while !stop.load(Ordering::SeqCst) {
                let Ok((n, from)) = socket.recv_from(&mut buf) else { continue };
                let out = match dns::parse_query(&buf[..n]) {
                    Ok(q) => {
                        let a = answers.read().expect("answers");
                        let recs = build_records(&a, allow_local, &mut rng);
                        dns::reply(&q, &zone, &recs, a.serial)
                    }
                    Err(Some(id)) => dns::error_reply(id, dns::RCODE_FORMERR),
                    Err(None) => continue,
                };
                let _ = socket.send_to(&out, from);
            }
        });
    }
}

/// Pinned addresses first, then a rotating draw of good nodes, split into IPv4 and IPv6 up to the answer limits.
fn build_records(a: &Answers, allow_local: bool, rng: &mut Rng) -> Records {
    let mut recs = Records::default();
    let push = |ip: IpAddr, recs: &mut Records| match ip {
        IpAddr::V4(v4) if recs.v4.len() < dns::MAX_A && !recs.v4.contains(&v4) => recs.v4.push(v4),
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) if recs.v4.len() < dns::MAX_A && !recs.v4.contains(&v4) => recs.v4.push(v4),
            None if recs.v6.len() < dns::MAX_AAAA && !recs.v6.contains(&v6) => recs.v6.push(v6),
            _ => {}
        },
        _ => {}
    };
    for p in &a.pinned {
        push(p.ip(), &mut recs);
    }
    for g in pick(&a.good, dns::MAX_A + dns::MAX_AAAA, allow_local, rng) {
        push(g.ip(), &mut recs);
    }
    recs
}
