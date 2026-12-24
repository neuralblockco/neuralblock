//! What one peer may make the node spend: a budget of attempt evaluations per window
//! for each session (one for the proof of a block, one for each of its shares and each relayed share), and a ban on
//! the addresses that send a block with an invalid proof of work or share.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::num::NonZeroU32;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The window of `PEER_ATTEMPT_BUDGET`: one block interval.
pub const BUDGET_WINDOW: Duration = Duration::from_secs(600);
/// `PEER_ATTEMPT_BUDGET = 2 * (1 + SHARE_RATIO)` at S6 on mainnet, `2 * (1 + 8,800) = 17,602` (the consensus rules).
/// For reference only: a node takes the value of its network and shape from `ChainParams::peer_attempt_budget`
/// (`Node::peer_budget`), or `--pow-budget`.
pub const DEFAULT_POW_BUDGET: u32 = 17_602;
/// The smallest peer budget a node uses (node policy): regtest's scaled-down `SHARE_RATIO` would give 10.
pub const MIN_PEER_BUDGET: u64 = 1_024;
/// Duration of a ban for sending a block with an invalid proof of work or share.
pub const BAN_TIME: Duration = Duration::from_secs(24 * 60 * 60);

/// One token, counted in millionths so that the arithmetic stays exact.
const TOKEN: u128 = 1_000_000;

/// A token bucket that holds at most `capacity` tokens and refills `capacity` tokens per `window`, so a session may
/// spend a whole window's budget at once and then the steady rate.
pub struct TokenBucket {
    capacity: u128,
    window_us: u128,
    tokens: u128,
    last: Instant,
}

impl TokenBucket {
    /// `rate` tokens per second, at most `rate` at once.
    pub fn new(rate: NonZeroU32, now: Instant) -> TokenBucket {
        TokenBucket::per_window(rate, Duration::from_secs(1), now)
    }

    /// `capacity` tokens per `window`, at most `capacity` at once; starts full.
    pub fn per_window(capacity: NonZeroU32, window: Duration, now: Instant) -> TokenBucket {
        let capacity = u128::from(capacity.get());
        TokenBucket { capacity, window_us: window.as_micros().max(1), tokens: capacity * TOKEN, last: now }
    }

    /// Changes the capacity (tokens per window, and at most at once) to `capacity`, keeping the tokens held up to it:
    /// the peer budget follows the model's shape (the consensus rules).
    pub fn set_capacity(&mut self, capacity: NonZeroU32) {
        let capacity = u128::from(capacity.get());
        if capacity != self.capacity {
            self.capacity = capacity;
            self.tokens = self.tokens.min(capacity * TOKEN);
        }
    }

    /// Takes one token, or returns how long until one is available.
    pub fn take_at(&mut self, now: Instant) -> Result<(), Duration> {
        let elapsed = now.saturating_duration_since(self.last).as_micros().min(self.window_us);
        self.last = self.last.max(now);
        let full = self.capacity * TOKEN;
        self.tokens = (self.tokens + elapsed * full / self.window_us).min(full);
        if self.tokens >= TOKEN {
            self.tokens -= TOKEN;
            Ok(())
        } else {
            let us = ((TOKEN - self.tokens) * self.window_us).div_ceil(full);
            Err(Duration::from_micros(us.min(u64::MAX as u128) as u64))
        }
    }

    /// Blocks the calling thread until a token is taken.
    pub fn wait(&mut self) {
        while let Err(delay) = self.take_at(Instant::now()) {
            std::thread::sleep(delay);
        }
    }
}

/// Banned peer addresses with the time each ban ends. The list lives in
/// memory only. Expired entries are dropped when a new ban is added.
#[derive(Default)]
pub struct BanList {
    until: Mutex<BTreeMap<IpAddr, Instant>>,
    /// Bad blocks relayed by ledger peers, by address: (count, start of the window). See `strike`.
    strikes: Mutex<BTreeMap<IpAddr, (u32, Instant)>>,
    /// Set by `--trust-loopback`: a loopback address is then never banned.
    trust_loopback: AtomicBool,
}

impl crate::node::Node {
    /// From now on a loopback address is never banned (`--trust-loopback`): software of the operator that sends
    /// an invalid block or share record loses its session and may connect again. Other addresses are banned as before.
    pub fn trust_loopback(&self) {
        self.bans.trust_loopback.store(true, Ordering::Relaxed);
    }
}

impl BanList {
    pub fn ban(&self, ip: IpAddr) {
        if ip.is_loopback() && self.trust_loopback.load(Ordering::Relaxed) {
            return;
        }
        self.ban_at(ip, Instant::now());
    }

    pub fn is_banned(&self, ip: IpAddr) -> bool {
        self.is_banned_at(ip, Instant::now())
    }

    pub fn ban_at(&self, ip: IpAddr, now: Instant) {
        let mut until = self.until.lock().expect("ban lock");
        until.retain(|_, end| *end > now);
        until.insert(ip, now + BAN_TIME);
    }

    pub fn is_banned_at(&self, ip: IpAddr, now: Instant) -> bool {
        self.until.lock().expect("ban lock").get(&ip).is_some_and(|end| *end > now)
    }

    /// A bad block relayed by a ledger peer, which cannot check attempts: up to `LEDGER_STRIKES` per `STRIKE_WINDOW`
    /// per address are forgiven (an honest ledger node passes on a forged block once, then its fraud proof stops it);
    /// the next one bans the address. Returns whether it is banned now. Each bad block costs the receiver a replay,
    /// so a peer that only claims to be a ledger node cannot use the rule to make it replay without end.
    pub fn strike(&self, ip: IpAddr) -> bool {
        self.strike_at(ip, Instant::now())
    }

    pub fn strike_at(&self, ip: IpAddr, now: Instant) -> bool {
        let over = {
            let mut strikes = self.strikes.lock().expect("strike lock");
            strikes.retain(|_, (_, start)| now.duration_since(*start) < STRIKE_WINDOW);
            let e = strikes.entry(ip).or_insert((0, now));
            e.0 += 1;
            e.0 > LEDGER_STRIKES
        };
        if over {
            self.ban_at(ip, now);
        }
        over
    }
}

/// Bad blocks a ledger peer may relay per `STRIKE_WINDOW` before its address is banned.
pub const LEDGER_STRIKES: u32 = 3;
/// The window of `LEDGER_STRIKES`.
pub const STRIKE_WINDOW: Duration = Duration::from_secs(3_600);

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn a_ledger_peer_relaying_bad_blocks_is_forgiven_a_few_times_per_hour_then_banned() {
        let bans = BanList::default();
        let (ip, other): (IpAddr, IpAddr) = ("192.0.2.7".parse().unwrap(), "192.0.2.8".parse().unwrap());
        let t0 = Instant::now();
        for i in 0..LEDGER_STRIKES {
            assert!(!bans.strike_at(ip, t0 + Duration::from_secs(i as u64)), "strike {i} is forgiven");
            assert!(!bans.is_banned_at(ip, t0 + Duration::from_secs(i as u64)));
        }
        assert!(bans.strike_at(ip, t0 + Duration::from_secs(10)), "one more bans");
        assert!(bans.is_banned_at(ip, t0 + Duration::from_secs(10)));
        // Other addresses are counted apart, and a new window forgives again.
        assert!(!bans.strike_at(other, t0 + Duration::from_secs(10)));
        let later = t0 + STRIKE_WINDOW + BAN_TIME + Duration::from_secs(20);
        assert!(!bans.is_banned_at(ip, later));
        assert!(!bans.strike_at(ip, later), "a new window");
    }

    #[test]
    fn the_bucket_allows_a_burst_then_the_rate() {
        let t0 = Instant::now();
        let mut bucket = TokenBucket::new(NonZeroU32::new(20).unwrap(), t0);
        for _ in 0..20 {
            assert_eq!(bucket.take_at(t0), Ok(()));
        }
        // 20 tokens per second: one token every 50 ms
        assert_eq!(bucket.take_at(t0), Err(ms(50)));
        assert_eq!(bucket.take_at(t0 + ms(20)), Err(ms(30)));
        assert_eq!(bucket.take_at(t0 + ms(50)), Ok(()));
        assert_eq!(bucket.take_at(t0 + ms(50)), Err(ms(50)));
        // a long idle period refills one second of tokens, not more
        let later = t0 + Duration::from_secs(60);
        for _ in 0..20 {
            assert_eq!(bucket.take_at(later), Ok(()));
        }
        assert!(bucket.take_at(later).is_err());
    }

    #[test]
    fn a_ban_ends_after_a_day() {
        let t0 = Instant::now();
        let bans = BanList::default();
        let ip: IpAddr = "192.0.2.7".parse().unwrap();
        let other: IpAddr = "192.0.2.8".parse().unwrap();
        assert!(!bans.is_banned_at(ip, t0));
        bans.ban_at(ip, t0);
        assert!(bans.is_banned_at(ip, t0 + BAN_TIME - ms(1)));
        assert!(!bans.is_banned_at(ip, t0 + BAN_TIME));
        assert!(!bans.is_banned_at(other, t0));
    }

    #[test]
    fn a_trusted_loopback_address_is_not_banned() {
        let local: IpAddr = "127.0.0.1".parse().unwrap();
        let remote: IpAddr = "192.0.2.7".parse().unwrap();
        let bans = BanList::default();
        bans.ban(local);
        assert!(bans.is_banned(local), "without the option a loopback address is banned like any other");

        let bans = BanList::default();
        bans.trust_loopback.store(true, Ordering::Relaxed);
        bans.ban(local);
        bans.ban("::1".parse().unwrap());
        bans.ban(remote);
        assert!(!bans.is_banned(local));
        assert!(!bans.is_banned("::1".parse().unwrap()));
        assert!(bans.is_banned(remote), "the option leaves other addresses alone");
    }
}
