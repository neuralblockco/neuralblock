//! Separate local fork log, with monotonically increasing event numbers.
use crate::node::{Node, NodeInner, now};
use crate::rpc::{RpcError, hex};
use nb_json::Value;
use std::{collections::VecDeque, io::Read, path::Path};
type Id = [u8; 32];
const NAME: &str = "fork-events-v1";
const MAX: usize = 256;
const SIZE: usize = 84;
#[derive(Default)]
pub(crate) struct Log {
    rows: VecDeque<Event>,
    pub(crate) bad: bool,
    pub(crate) lost: bool,
    pub(crate) since: Option<u32>,
    pub(crate) at: Option<u64>,
    pending: Vec<Id>,
}
struct Event {
    seq: u64,
    at: u64,
    base: u32,
    old: Id,
    new: Id,
}
fn num(n: u64) -> Value {
    Value::Number(n as i64)
}
fn branch(inner: &NodeInner, mut id: Id, base: u32) -> Option<(Id, Vec<Id>)> {
    let height = *inner.heights.get(&id)?;
    if height < base {
        return None;
    }
    let mut path = Vec::new();
    for _ in base..height {
        path.push(id);
        id = inner.blocks.get(&id)?.header.parent;
    }
    Some((id, path))
}
impl Event {
    fn paths(&self, inner: &NodeInner) -> Option<(Id, Vec<Id>, Vec<Id>)> {
        let (a, old) = branch(inner, self.old, self.base)?;
        let (b, mut new) = branch(inner, self.new, self.base)?;
        new.reverse();
        (a == b && !old.is_empty()).then_some((a, old, new))
    }
}
impl Log {
    fn load(dir: &Path, inner: &NodeInner) -> Option<Self> {
        let mut data = vec![];
        match std::fs::File::open(dir.join(NAME)) {
            Ok(f) => {
                f.take((MAX * SIZE + 33) as u64).read_to_end(&mut data).ok()?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(Self::default()),
            Err(_) => return None,
        }
        let (body, checksum) = data.split_at_checked(data.len().checked_sub(32)?)?;
        let (rows, left) = body.as_chunks::<SIZE>();
        if rows.is_empty() || rows.len() > MAX || !left.is_empty() || blake3::hash(body).as_bytes() != checksum {
            return None;
        }
        let mut log = Self::default();
        for r in rows {
            let e = Event {
                seq: u64::from_le_bytes(r[..8].try_into().ok()?),
                at: u64::from_le_bytes(r[8..16].try_into().ok()?),
                base: u32::from_le_bytes(r[16..20].try_into().ok()?),
                old: r[20..52].try_into().ok()?,
                new: r[52..].try_into().ok()?,
            };
            if e.seq == 0 || e.seq >= i64::MAX as u64 || log.rows.back().is_some_and(|prev| prev.seq + 1 != e.seq) {
                return None;
            }
            e.paths(inner)?;
            log.rows.push_back(e);
        }
        Some(log)
    }
    fn save(&mut self, dir: &Path) {
        if self.bad && !self.rows.iter().any(|e| e.at == 0) {
            return;
        }
        let mut data = Vec::new();
        for r in &self.rows {
            data.extend(r.seq.to_le_bytes());
            data.extend(r.at.to_le_bytes());
            data.extend(r.base.to_le_bytes());
            data.extend(r.old);
            data.extend(r.new);
        }
        data.extend(*blake3::hash(&data).as_bytes());
        if let Err(err) = crate::sync::write_durable(dir, NAME, &data) {
            self.bad = true;
            eprintln!("fork log write failed: {err}");
        }
    }
}
/// Reconcile the optional timing file against validated store events.
/// Never infer previous inclusion simply from the existence of a side block.
pub(crate) fn init(inner: &mut NodeInner, dir: &Path, manual: &std::collections::HashSet<Id>) -> Vec<Id> {
    let saved = Log::load(dir, inner);
    let (runs, lost) = inner.store.startup_forks();
    let marker = nb_store::provenance_loss(dir);
    let degraded = lost || !matches!(marker, Ok(None));
    let details = marker.ok().flatten();
    let mut log = Log {
        bad: lost || saved.is_none(),
        lost: degraded,
        since: details.map(|v| v.0),
        at: details.map(|v| v.1),
        ..Log::default()
    };
    let saved = saved.unwrap_or_default();
    if saved.rows.back().is_some_and(|e| runs.back().is_none_or(|r| r.sequence < e.seq)) {
        log.bad = true;
    }
    let mut removed = Vec::new();
    for r in runs.iter().rev() {
        let Some((base, old)) = branch(inner, r.old, r.base) else {
            log.bad = true;
            continue;
        };
        let matching = saved.rows.iter().find(|e| {
            e.seq == r.sequence
                && e.old == r.old
                && e.base == r.base
                && e.paths(inner).is_some_and(|(_, _, new)| new.is_empty() || new.first() == r.first.as_ref())
        });
        let (at, new) = matching.map_or((0, r.first.unwrap_or(base)), |e| (e.at, e.new));
        if at == 0 {
            log.bad = true;
        }
        // A cut with no confirmed replacement is not authority to relay.
        if new != base && r.first.is_some() && !old.iter().any(|id| manual.contains(id)) {
            removed.extend(old);
        } else if at == 0 && r.first.is_none() && !old.iter().any(|id| manual.contains(id)) {
            log.pending = old;
        }
        log.rows.push_front(Event { seq: r.sequence, at, base: r.base, old: r.old, new });
    }
    inner.forks = log;
    removed
}
/// A torn switch can stop at the common ancestor. Do not relay until a
/// validated block connects. No timestamp can be inferred for this event.
pub(crate) fn resume(inner: &mut NodeInner, id: Id) -> Option<(Vec<Id>, u32)> {
    let log = &mut inner.forks;
    if log.pending.is_empty() {
        return None;
    }
    let event = log.rows.back_mut()?;
    event.new = id;
    Some((std::mem::take(&mut log.pending), event.base))
}
pub(crate) fn replacements(inner: &NodeInner) -> std::collections::BTreeMap<Id, Option<Id>> {
    let mut map = std::collections::BTreeMap::new();
    for event in &inner.forks.rows {
        if let Some((_, ids, _)) = event.paths(inner) {
            for id in ids {
                map.insert(id, (event.at != 0).then_some(event.new));
            }
        }
    }
    map
}
pub(crate) fn record(inner: &mut NodeInner, dir: &Path, base: u32, old: &[Id]) {
    let Some(&old) = old.first() else { return };
    let log = &mut inner.forks;
    log.pending.clear();
    let seq = log.rows.back().map_or(1, |r| r.seq + 1);
    if log.rows.len() == MAX {
        log.rows.pop_front();
    }
    log.rows.push_back(Event { seq, at: now(), base, old, new: inner.state.tip_id() });
    log.save(dir);
}
fn ids(path: &[Id]) -> Value {
    Value::Array(path.iter().map(|x| Value::String(hex(x))).collect())
}
pub(crate) fn feed(node: &Node, p: &[Value]) -> Result<Value, RpcError> {
    let since = match p {
        [] => 0,
        [s] => s.as_u64().ok_or_else(|| RpcError::new(-32602, "expected a nonnegative sequence"))?,
        _ => return Err(RpcError::new(-32602, "getreorgs [since]")),
    };
    let inner = node.lock_inner();
    let log = &inner.forks;
    let first = log.rows.front().map_or(0, |r| r.seq);
    let latest = log.rows.back().map_or(0, |r| r.seq);
    let mut next = since;
    let mut events = vec![];
    for r in log.rows.iter().filter(|r| r.seq > since).take(16) {
        let (base, old, new) = r.paths(&inner).ok_or_else(|| RpcError::new(-1, "fork block unavailable"))?;
        next = r.seq;
        events.push(Value::Object(
            [
                ("sequence", num(r.seq)),
                ("at", if r.at == 0 { Value::Null } else { num(r.at) }),
                ("reconstructed", Value::Bool(r.at == 0)),
                ("forkheight", num(r.base.into())),
                ("ancestor", Value::String(hex(&base))),
                ("depth", num(old.len() as u64)),
                ("disconnected", ids(&old)),
                ("connected", ids(&new)),
            ]
            .into_iter()
            .map(|(k, v)| (k.into(), v))
            .collect(),
        ));
    }
    Ok(Value::Object(
        [
            ("events", Value::Array(events)),
            ("next", num(next)),
            ("latest", num(latest)),
            ("tip", Value::String(hex(&inner.state.tip_id()))),
            ("degraded", Value::Bool(log.bad || log.lost)),
            ("provenance_lost", Value::Bool(log.lost)),
            ("provenance_lost_since_height", log.since.map_or(Value::Null, |h| Value::Number(h.into()))),
            ("provenance_lost_at", log.at.map_or(Value::Null, |t| Value::Number(t as i64))),
            ("gap", Value::Bool(since > latest || since.saturating_add(1) < first)),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v))
        .collect(),
    ))
}

// Include prior disconnections even if a transaction moved more than once.
pub(crate) fn movements(inner: &NodeInner, id: &Id) -> Value {
    let mut rows = Vec::new();
    for e in &inner.forks.rows {
        let Some((_, old, new)) = e.paths(inner) else { continue };
        let contains =
            |bid: &&Id| inner.blocks.get(*bid).is_some_and(|b| b.txs.iter().skip(1).any(|t| t.txid() == *id));
        let Some(from) = old.iter().find(contains) else { continue };
        let to = new.iter().find(contains);
        rows.push(Value::Object(
            [
                ("sequence".into(), num(e.seq)),
                ("at".into(), if e.at == 0 { Value::Null } else { num(e.at) }),
                ("disconnected_from".into(), Value::String(hex(from))),
                ("in_replacement".into(), to.map_or(Value::Null, |b| Value::String(hex(b)))),
            ]
            .into_iter()
            .collect(),
        ));
    }
    Value::Array(rows)
}
