//! The seeder's view of the network: every address heard of, when it was last tried and reached, what it reported,
//! and how reliable it has been. A node is **good** (handed out) when it answered a crawl within `GOOD_WINDOW`, is on
//! the network's default port (DNS cannot carry a port), and is within `MAX_LAG` blocks of the tip the seeder sees.
//! Pinned nodes (the project's full node) are always in an answer, first, whatever their last crawl said.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// A node handed out must have answered a crawl this recently.
pub const GOOD_WINDOW: Duration = Duration::from_secs(30 * 60);
/// A good node is crawled again this often, so a node that goes away leaves the answers within minutes.
pub const RECHECK_GOOD: Duration = Duration::from_secs(8 * 60);
/// First retry delay of a node that failed; it doubles per failure in a row up to `MAX_BACKOFF`.
pub const RETRY_BASE: Duration = Duration::from_secs(10 * 60);
pub const MAX_BACKOFF: Duration = Duration::from_secs(8 * 3600);
/// A node is forgotten after this long without one successful crawl (and at least `FORGET_FAILS` failures).
pub const FORGET_AFTER: Duration = Duration::from_secs(3 * 86_400);
pub const FORGET_FAILS: u32 = 5;
/// At most this many blocks behind the tip (the network's reorg limit).
pub const MAX_LAG: u32 = 12;
/// Addresses kept at most, and per network group (a /16 of IPv4, a /32 of IPv6) so one provider cannot fill it.
pub const MAX_KNOWN: usize = 20_000;
pub const MAX_PER_GROUP: usize = 64;

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Entry {
    pub first_seen: u64,
    pub last_try: u64,
    pub last_ok: u64,
    /// Failures in a row (0 after a success).
    pub fails: u32,
    pub height: u32,
    pub services: u8,
    pub user_agent: String,
    /// Reliability over about a day: an average of crawl results (1 = answered) weighted towards recent crawls.
    pub reliability: f64,
    /// Since when the node has answered every crawl (0 when it last failed).
    pub up_since: u64,
}

/// The network group of an address: a /16 of IPv4 or a /32 of IPv6. `None` for loopback and private addresses, which
/// are never handed out unless `allow_local` (tests).
pub fn group(ip: IpAddr) -> Option<[u8; 4]> {
    match ip {
        IpAddr::V4(v4) => {
            if v4.is_loopback() || v4.is_private() || v4.is_link_local() || v4.is_unspecified() || v4.is_broadcast() {
                return None;
            }
            let o = v4.octets();
            Some([4, o[0], o[1], 0])
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return group(IpAddr::V4(v4));
            }
            if v6.is_loopback() || v6.is_unspecified() || (v6.segments()[0] & 0xfe00) == 0xfc00 {
                return None;
            }
            let s = v6.segments();
            Some([6, (s[0] >> 8) as u8, s[0] as u8, s[1] as u8])
        }
    }
}

/// A small random source: BLAKE3 of a seed and a counter (no extra dependency; not for keys).
pub struct Rng {
    key: [u8; 32],
    n: u64,
}

impl Rng {
    pub fn new() -> Rng {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let mut h = blake3::Hasher::new();
        h.update(&t.to_le_bytes());
        h.update(&std::process::id().to_le_bytes());
        Rng { key: *h.finalize().as_bytes(), n: 0 }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.n += 1;
        let h = blake3::keyed_hash(&self.key, &self.n.to_le_bytes());
        u64::from_le_bytes(h.as_bytes()[..8].try_into().expect("eight bytes"))
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Default for Rng {
    fn default() -> Self {
        Rng::new()
    }
}

pub struct Db {
    pub entries: HashMap<SocketAddr, Entry>,
    /// The network's default port: only nodes listening on it are handed out by DNS.
    pub port: u16,
    /// Tests: hand out loopback and private addresses, and ignore the port and group rules.
    pub allow_local: bool,
}

impl Db {
    pub fn new(port: u16) -> Db {
        Db { entries: HashMap::new(), port, allow_local: false }
    }

    /// Adds addresses heard of (from `addr` answers or the command line); known ones are untouched.
    pub fn learn(&mut self, addrs: &[SocketAddr], at: u64) -> usize {
        let mut added = 0;
        for a in addrs {
            if self.entries.contains_key(a) || self.entries.len() >= MAX_KNOWN {
                continue;
            }
            if !self.allow_local {
                let Some(g) = group(a.ip()) else { continue };
                if self.entries.keys().filter(|k| group(k.ip()) == Some(g)).count() >= MAX_PER_GROUP {
                    continue;
                }
            }
            self.entries.insert(*a, Entry { first_seen: at, ..Entry::default() });
            added += 1;
        }
        added
    }

    /// When `e` is next due for a crawl.
    pub fn due_at(e: &Entry) -> u64 {
        if e.last_try == 0 {
            return 0;
        }
        if e.fails == 0 {
            return e.last_try + RECHECK_GOOD.as_secs();
        }
        let backoff = RETRY_BASE.as_secs().saturating_mul(1 << (e.fails - 1).min(10)).min(MAX_BACKOFF.as_secs());
        e.last_try + backoff
    }

    /// The addresses due now, the longest-waiting first, at most `n`.
    pub fn due(&self, at: u64, n: usize) -> Vec<SocketAddr> {
        let mut v: Vec<(u64, SocketAddr)> =
            self.entries.iter().map(|(a, e)| (Db::due_at(e), *a)).filter(|(d, _)| *d <= at).collect();
        v.sort();
        v.into_iter().take(n).map(|(_, a)| a).collect()
    }

    /// Records a crawl result.
    pub fn record(&mut self, addr: SocketAddr, at: u64, ok: Option<(u32, u8, String)>) {
        let Some(e) = self.entries.get_mut(&addr) else { return };
        e.last_try = at;
        // An average of results, each crawl weighing 1/48 (good nodes are crawled every 8 minutes: about 6 hours).
        let w = 1.0 / 48.0;
        match ok {
            Some((height, services, ua)) => {
                e.reliability = e.reliability * (1.0 - w) + w;
                if e.fails > 0 || e.up_since == 0 {
                    e.up_since = at;
                }
                e.fails = 0;
                e.last_ok = at;
                e.height = height;
                e.services = services;
                e.user_agent = ua;
            }
            None => {
                e.reliability *= 1.0 - w;
                e.fails += 1;
                e.up_since = 0;
            }
        }
    }

    /// Forgets addresses that have not answered for `FORGET_AFTER` and failed `FORGET_FAILS` times in a row.
    pub fn prune(&mut self, at: u64, keep: &[SocketAddr]) {
        self.entries.retain(|a, e| {
            keep.contains(a)
                || e.fails < FORGET_FAILS
                || at.saturating_sub(e.last_ok.max(e.first_seen)) < FORGET_AFTER.as_secs()
        });
    }

    /// The tip as the crawled nodes see it: the highest height reported by at least two nodes that answered within
    /// `GOOD_WINDOW` (one node alone cannot claim a tip and push every other node out of the answers).
    pub fn tip(&self, at: u64) -> u32 {
        let mut hs: Vec<u32> = self
            .entries
            .values()
            .filter(|e| e.last_ok > 0 && at.saturating_sub(e.last_ok) <= GOOD_WINDOW.as_secs())
            .map(|e| e.height)
            .collect();
        hs.sort_unstable_by(|a, b| b.cmp(a));
        match hs.len() {
            0 => 0,
            1 => hs[0],
            _ => hs[1],
        }
    }

    pub fn is_good(&self, addr: &SocketAddr, e: &Entry, at: u64, tip: u32) -> bool {
        e.last_ok > 0
            && at.saturating_sub(e.last_ok) <= GOOD_WINDOW.as_secs()
            && e.height + MAX_LAG >= tip
            && (self.allow_local || (addr.port() == self.port && group(addr.ip()).is_some()))
    }

    /// The good nodes, best first: those up the longest and most reliable.
    pub fn good(&self, at: u64) -> Vec<(SocketAddr, f64)> {
        let tip = self.tip(at);
        let mut v: Vec<(SocketAddr, f64)> = self
            .entries
            .iter()
            .filter(|(a, e)| self.is_good(a, e, at, tip))
            .map(|(a, e)| {
                let up_days = if e.up_since > 0 { at.saturating_sub(e.up_since) as f64 / 86_400.0 } else { 0.0 };
                (*a, e.reliability + up_days.min(7.0) / 7.0)
            })
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    /// Writes the book, one `ADDRESS first_seen last_try last_ok fails height services reliability up_since` per line.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut out = String::new();
        for (a, e) in &self.entries {
            out.push_str(&format!(
                "{a} {} {} {} {} {} {} {:.6} {}\n",
                e.first_seen, e.last_try, e.last_ok, e.fails, e.height, e.services, e.reliability, e.up_since
            ));
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, out)?;
        std::fs::rename(tmp, path)
    }

    /// Reads a book written by `save`; malformed lines are skipped.
    pub fn load(&mut self, path: &std::path::Path) -> usize {
        let Ok(text) = std::fs::read_to_string(path) else { return 0 };
        let mut n = 0;
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() != 9 {
                continue;
            }
            let (
                Ok(a),
                Ok(first_seen),
                Ok(last_try),
                Ok(last_ok),
                Ok(fails),
                Ok(height),
                Ok(services),
                Ok(rel),
                Ok(up),
            ) = (
                f[0].parse::<SocketAddr>(),
                f[1].parse::<u64>(),
                f[2].parse::<u64>(),
                f[3].parse::<u64>(),
                f[4].parse::<u32>(),
                f[5].parse::<u32>(),
                f[6].parse::<u8>(),
                f[7].parse::<f64>(),
                f[8].parse::<u64>(),
            )
            else {
                continue;
            };
            let e = Entry {
                first_seen,
                last_try,
                last_ok,
                fails,
                height,
                services,
                user_agent: String::new(),
                reliability: rel.clamp(0.0, 1.0),
                up_since: up,
            };
            self.entries.insert(a, e);
            n += 1;
        }
        n
    }
}

/// Picks up to `n` addresses from `good` (best first) for one DNS answer: a weighted random draw, the better nodes more
/// likely, at most one per network group unless `allow_local`, so answers rotate and spread over providers.
pub fn pick(good: &[(SocketAddr, f64)], n: usize, allow_local: bool, rng: &mut Rng) -> Vec<SocketAddr> {
    let mut pool: Vec<(SocketAddr, f64)> = good.iter().map(|(a, s)| (*a, s.max(0.0) + 0.05)).collect();
    let mut out = Vec::new();
    let mut groups = Vec::new();
    while out.len() < n && !pool.is_empty() {
        let total: f64 = pool.iter().map(|(_, w)| w).sum();
        let mut x = rng.unit() * total;
        let mut i = pool.len() - 1;
        for (j, (_, w)) in pool.iter().enumerate() {
            if x < *w {
                i = j;
                break;
            }
            x -= w;
        }
        let (a, _) = pool.swap_remove(i);
        if !allow_local {
            let g = group(a.ip());
            if groups.contains(&g) {
                continue;
            }
            groups.push(g);
        }
        out.push(a);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sa(s: &str) -> SocketAddr {
        s.parse().unwrap()
    }

    #[test]
    fn good_nodes_are_recent_on_the_port_and_near_the_tip() {
        let mut db = Db::new(7350);
        let t = 1_000_000;
        let nodes = ["8.8.1.1:7350", "9.9.1.1:7350", "7.7.1.1:7350", "6.6.1.1:9999", "5.5.1.1:7350"];
        db.learn(&nodes.map(sa), t);
        for (n, h) in [(0, 100), (1, 100), (2, 80), (3, 100)] {
            db.record(sa(nodes[n]), t, Some((h, 1, "nb-node".into())));
        }
        db.record(sa(nodes[4]), t, None);
        assert_eq!(db.tip(t), 100);
        let good: Vec<SocketAddr> = db.good(t).into_iter().map(|(a, _)| a).collect();
        assert_eq!(good.len(), 2, "{good:?}: behind, wrong port and failed nodes are left out");
        assert!(good.contains(&sa(nodes[0])) && good.contains(&sa(nodes[1])));
        // Half an hour later without a new crawl nobody is good: a node that went away leaves the answers.
        assert!(db.good(t + GOOD_WINDOW.as_secs() + 1).is_empty());
    }

    #[test]
    fn one_node_cannot_claim_the_tip() {
        let mut db = Db::new(7350);
        let t = 5_000;
        db.learn(&[sa("8.8.1.1:7350"), sa("9.9.1.1:7350"), sa("7.7.1.1:7350")], t);
        db.record(sa("8.8.1.1:7350"), t, Some((1_000_000, 1, String::new())));
        db.record(sa("9.9.1.1:7350"), t, Some((50, 1, String::new())));
        db.record(sa("7.7.1.1:7350"), t, Some((50, 1, String::new())));
        assert_eq!(db.tip(t), 50);
        assert_eq!(db.good(t).len(), 3, "the honest nodes stay good");
    }

    #[test]
    fn crawl_schedule_and_backoff() {
        let mut db = Db::new(7350);
        let a = sa("8.8.1.1:7350");
        db.learn(&[a], 0);
        assert_eq!(db.due(0, 10), [a], "a new address is crawled at once");
        db.record(a, 100, Some((1, 1, String::new())));
        assert_eq!(Db::due_at(&db.entries[&a]), 100 + RECHECK_GOOD.as_secs());
        db.record(a, 200, None);
        db.record(a, 300, None);
        assert_eq!(Db::due_at(&db.entries[&a]), 300 + 2 * RETRY_BASE.as_secs(), "backoff doubles");
        for i in 0..20 {
            db.record(a, 400 + i, None);
        }
        assert_eq!(Db::due_at(&db.entries[&a]), 419 + MAX_BACKOFF.as_secs());
        db.prune(419 + FORGET_AFTER.as_secs(), &[]);
        assert!(db.entries.is_empty(), "a dead address is forgotten");
    }

    #[test]
    fn local_addresses_and_crowded_groups_are_refused() {
        let mut db = Db::new(7350);
        assert_eq!(db.learn(&[sa("127.0.0.1:7350"), sa("192.168.1.2:7350"), sa("10.0.0.1:7350")], 0), 0);
        let many: Vec<SocketAddr> = (0..100u8).map(|i| sa(&format!("8.8.{i}.1:7350"))).collect();
        assert_eq!(db.learn(&many, 0), MAX_PER_GROUP);
    }

    #[test]
    fn answers_rotate_and_spread_over_groups() {
        let good: Vec<(SocketAddr, f64)> = (0..60u8).map(|i| (sa(&format!("{}.1.1.1:7350", i + 1)), 1.0)).collect();
        let mut rng = Rng::new();
        let a = pick(&good, 25, false, &mut rng);
        let b = pick(&good, 25, false, &mut rng);
        assert_eq!(a.len(), 25);
        assert_ne!(a, b, "answers rotate");
        let same: Vec<(SocketAddr, f64)> = (0..10u8).map(|i| (sa(&format!("8.8.1.{i}:7350")), 1.0)).collect();
        assert_eq!(pick(&same, 25, false, &mut rng).len(), 1, "one address per /16");
    }

    #[test]
    fn the_book_survives_a_restart() {
        let mut db = Db::new(7350);
        db.learn(&[sa("8.8.1.1:7350"), sa("[2001:db8::1]:7350")], 10);
        db.record(sa("8.8.1.1:7350"), 20, Some((5, 1, "x".into())));
        let path = std::env::temp_dir().join(format!("nb-seeder-db-{}.txt", std::process::id()));
        db.save(&path).unwrap();
        let mut back = Db::new(7350);
        assert_eq!(back.load(&path), 2);
        let e = &back.entries[&sa("8.8.1.1:7350")];
        assert_eq!((e.last_ok, e.height, e.services), (20, 5, 1));
        let _ = std::fs::remove_file(path);
    }
}
