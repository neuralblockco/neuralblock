//! Local recovery of payments removed by chain selection. No wallet, signing or consensus changes.
use crate::node::{Node, NodeInner};
use crate::rpc::hex;
use nb_json::Value;
use nb_work::MempoolError;
use std::collections::{BTreeMap, VecDeque};

type Id = [u8; 32];

const LIMIT: usize = 1024;

struct Entry {
    id: Id,
    old: Id,
    index: u32,
    replacement: Option<Id>,
    included: Option<Id>,
    outcome: &'static str,
}
#[derive(Default)]
pub(crate) struct PaymentJournal {
    entries: VecDeque<Entry>,
    conflicts: BTreeMap<Id, Spend>,
    scan_from: Option<u32>,
    truncated: bool,
    degraded: bool,
}
fn object<const N: usize>(items: [(&str, Value); N]) -> Value {
    Value::Object(items.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}
fn hash(id: &Id) -> Value {
    Value::String(hex(id))
}

struct Spend {
    spender: Id,
    block: Id,
    prev: Id,
    vout: u32,
}
impl Spend {
    fn json(&self, inner: &NodeInner) -> Option<Value> {
        let height = inner.best_index.get(&self.block)?;
        Some(object([
            ("txid", hash(&self.spender)),
            ("block", hash(&self.block)),
            ("height", Value::Number((*height).into())),
            ("prevtxid", hash(&self.prev)),
            ("vout", Value::Number(self.vout.into())),
        ]))
    }
}
// The winning spend may predate the orphan's height. Walk only displaced
// ancestors, stopping at the first common block. A restored old block also
// needs to be checked for inclusion at its own height.
fn lower_bound(inner: &NodeInner, old: Id) -> Option<u32> {
    if let Some(height) = inner.best_index.get(&old) {
        return Some(*height);
    }
    let mut cur = old;
    for _ in 0..=*inner.heights.get(&old)? {
        cur = inner.blocks.get(&cur)?.header.parent;
        if let Some(h) = inner.best_index.get(&cur) {
            return h.checked_add(1);
        }
    }
    None
}
impl PaymentJournal {
    fn note_spends(&mut self, inner: &NodeInner, block: &nb_chain::Block, bid: Id) {
        if block.txs.len() < 2 || self.entries.is_empty() {
            return;
        }
        let spent: BTreeMap<_, _> = block
            .txs
            .iter()
            .skip(1)
            .flat_map(|tx| {
                let id = tx.txid();
                tx.inputs.iter().map(move |i| ((i.prev_txid, i.prev_index), id))
            })
            .collect();
        for e in &self.entries {
            let Some(tx) = inner.blocks.get(&e.old).and_then(|b| b.txs.get(e.index as usize)) else {
                self.degraded = true;
                continue;
            };
            for input in &tx.inputs {
                let key = (input.prev_txid, input.prev_index);
                if let Some(&spender) = spent.get(&key)
                    && spender != e.id
                {
                    self.conflicts.insert(e.id, Spend { spender, block: bid, prev: key.0, vout: key.1 });
                    break;
                }
            }
        }
    }
}
fn retry(inner: &mut NodeInner, e: &mut Entry, send: &mut Vec<Id>) {
    if e.included.is_some() {
        return;
    }
    let Some(tx) = inner.blocks.get(&e.old).and_then(|b| b.txs.get(e.index as usize)) else {
        e.outcome = "source_missing";
        return;
    };
    if inner.mempool.tx(&e.id).is_some() {
        e.outcome = "present";
        return;
    }
    e.outcome = match inner.mempool.accept(&inner.state, tx) {
        Ok(_) => {
            send.push(e.id);
            "requeued"
        }
        Err(MempoolError::UnknownInput(_)) => "waiting_parent",
        Err(MempoolError::Immature(_)) => "immature",
        Err(MempoolError::Conflict(_)) => "mempool_conflict",
        Err(MempoolError::Full) => "pool_full",
        Err(_) => "policy_or_validation_refused",
    };
}

pub(crate) fn recover(inner: &mut NodeInner, old: &[Id], fork: Option<u32>) -> Vec<Id> {
    let starting = fork.is_none();
    let mut h = std::mem::take(&mut inner.payment_journal);
    if starting {
        h.truncated = inner.store.startup_forks().0.front().is_some_and(|e| e.sequence > 1);
    }
    let mut send = Vec::new();
    let tip = inner.state.tip_id();

    let restored = starting.then(|| crate::forklog::replacements(inner));
    let mut locations: BTreeMap<Id, Id> = BTreeMap::new();
    for e in &h.entries {
        if let Some(id) = e.included.filter(|id| inner.best_index.contains_key(id)) {
            locations.insert(e.id, id);
        }
    }
    // New entries must be present before scanning for competing spends.
    let mut overflow = Vec::new();
    for id in old.iter().rev() {
        let Some(block) = inner.blocks.get(id) else {
            h.degraded = true;
            continue;
        };
        for (index, tx) in block.txs.iter().enumerate().skip(1) {
            if tx.is_coinbase() {
                continue;
            }

            let txid = tx.txid();
            h.entries.retain(|e| e.id != txid);
            if h.entries.len() == LIMIT {
                // Retention must never cap ordinary mempool return.
                if let Some(removed) = h.entries.pop_front()
                    && !starting
                    && removed.outcome == "pending"
                {
                    overflow.push(removed);
                }
                h.truncated = true;
            }
            h.entries.push_back(Entry {
                id: txid,
                old: *id,
                index: index as u32,
                replacement: restored.as_ref().map_or(Some(tip), |m| m.get(id).copied().flatten()),
                included: None,
                outcome: "pending",
            });
        }
    }
    let tracked: std::collections::BTreeSet<_> = h.entries.iter().map(|e| e.id).collect();
    h.conflicts.retain(|id, c| tracked.contains(id) && inner.best_index.contains_key(&c.block));
    if !h.entries.is_empty() {
        let start = if let Some(f) = fork {
            f.saturating_add(1)
        } else {
            h.entries.iter().map(|e| lower_bound(inner, e.old).unwrap_or(1)).min().unwrap_or(1)
        };
        if starting {
            h.scan_from = Some(start)
        }
        for height in start..=inner.state.height() {
            let bid = inner.state.id_at(height);
            let Some(b) = inner.blocks.get(&bid) else {
                h.degraded = true;
                continue;
            };
            h.note_spends(inner, b, bid);
            for tx in b.txs.iter().skip(1) {
                let tid = tx.txid();
                if tracked.contains(&tid) || !overflow.is_empty() {
                    locations.insert(tid, bid);
                }
            }
        }
        for mut removed in overflow {
            if !locations.contains_key(&removed.id) {
                retry(inner, &mut removed, &mut send)
            }
        }
        for e in &mut h.entries {
            e.included = locations.get(&e.id).copied();
            if e.included.is_some() {
                e.outcome = "confirmed";
                continue;
            }
            if h.conflicts.contains_key(&e.id) {
                e.outcome = "conflicted";
                continue;
            }
            retry(inner, e, &mut send);
        }
    }

    inner.payment_journal = h;
    send
}

pub(crate) fn connected(inner: &mut NodeInner, block: &nb_chain::Block, id: Id) -> Vec<Id> {
    if let Some((old, base)) = crate::forklog::resume(inner, id) {
        return recover(inner, &old, Some(base));
    }
    let mut send = Vec::new();
    if inner.payment_journal.entries.is_empty() {
        return send;
    }
    let mut h = std::mem::take(&mut inner.payment_journal);
    h.note_spends(inner, block, id);
    let ids: std::collections::BTreeSet<_> = block.txs.iter().map(|tx| tx.txid()).collect();
    for e in &mut h.entries {
        if ids.contains(&e.id) {
            e.included = Some(id);
            e.outcome = "confirmed";
            continue;
        }
        if e.included.is_some() {
            continue;
        }
        if h.conflicts.contains_key(&e.id) {
            e.outcome = "conflicted";
            continue;
        }
        let parent = e.outcome == "waiting_parent"
            && inner
                .blocks
                .get(&e.old)
                .and_then(|b| b.txs.get(e.index as usize))
                .is_some_and(|tx| tx.inputs.iter().any(|i| ids.contains(&i.prev_txid)));
        if parent || e.outcome == "immature" {
            retry(inner, e, &mut send)
        }
    }
    inner.payment_journal = h;
    send
}

pub(crate) fn report(node: &Node) -> Value {
    let inner = node.lock_inner();
    let h = &inner.payment_journal;
    let payments = h
        .entries
        .iter()
        .rev()
        .map(|e| {
            let confirmed = e.included.and_then(|id| inner.best_index.get(&id).map(|height| (id, *height)));
            let pending = inner.mempool.tx(&e.id).is_some();
            let conflict = h.conflicts.get(&e.id).and_then(|c| c.json(&inner));
            let status = if confirmed.is_some() {
                "confirmed"
            } else if conflict.is_some() {
                "conflicted"
            } else if pending {
                "pending"
            } else if e.outcome == "waiting_parent" && !h.degraded {
                "waiting_parent"
            } else {
                "held"
            };
            object([
                ("txid", hash(&e.id)),
                ("oldblock", hash(&e.old)),
                ("replacementtip", e.replacement.as_ref().map_or(Value::Null, hash)),
                ("conflict", conflict.unwrap_or(Value::Null)),
                ("status", Value::String(status.into())),
                ("lastresult", Value::String(e.outcome.into())),
                ("blockhash", confirmed.map_or(Value::Null, |(id, _)| hash(&id))),
                (
                    "confirmations",
                    Value::Number(confirmed.map_or(0, |(_, height)| i64::from(inner.state.height() - height) + 1)),
                ),
            ])
        })
        .collect();
    object([
        ("tip", hash(&inner.state.tip_id())),
        ("height", Value::Number(inner.state.height().into())),
        ("truncated", Value::Bool(h.truncated)),
        ("degraded", Value::Bool(h.degraded || inner.forks.bad || inner.forks.lost)),
        ("provenance_lost", Value::Bool(inner.forks.lost)),
        ("provenance_lost_since_height", inner.forks.since.map_or(Value::Null, |h| Value::Number(h.into()))),
        ("provenance_lost_at", inner.forks.at.map_or(Value::Null, |t| Value::Number(t as i64))),
        ("startup_scan_from", h.scan_from.map_or(Value::Null, |v| Value::Number(v.into()))),
        ("payments", Value::Array(payments)),
    ])
}

// Resolve untracked IDs on demand, releasing the lock between blocks. Trusted
// journal hits skip the history walk. Never mix two tips in one answer.
fn locate(
    node: &Node,
    id: Id,
    hint: Option<u32>,
) -> Result<(crate::node::InnerGuard<'_>, Option<(u32, u32)>), crate::rpc::RpcError> {
    let mut g = node.lock_inner();
    let tip = g.state.tip_id();
    if let Some(e) = g.payment_journal.entries.iter().find(|e| e.id == id) {
        if let Some(b) = e.included
            && let Some(&height) = g.best_index.get(&b)
            && let Some(pos) = g.blocks.get(&b).and_then(|b| b.txs.iter().position(|t| t.txid() == id))
        {
            return Ok((g, Some((height, pos as u32))));
        }
        if !g.payment_journal.degraded {
            return Ok((g, None));
        }
    }
    if g.mempool.tx(&id).is_some() {
        return Ok((g, None));
    }
    // For untracked payments a hint is an exact lookup. No expensive
    // fallback or misleading absence claim when the remembered height moved.
    if let Some(height) = hint {
        if height > g.state.height() {
            return Err(crate::rpc::RpcError::new(-8, "height above tip"));
        }
        let block =
            g.blocks.get(&g.state.id_at(height)).ok_or_else(|| crate::rpc::RpcError::new(-1, "missing block"))?;
        let pos = block
            .txs
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, t)| t.txid() == id)
            .map(|(i, _)| i as u32)
            .ok_or_else(|| crate::rpc::RpcError::new(-5, "payment absent at hinted height; retry without hint"))?;
        return Ok((g, Some((height, pos))));
    }
    let start = g.state.height().saturating_sub(crate::receipt::MAX_HEADERS as u32 - 1).max(1);
    for height in (start..=g.state.height()).rev() {
        let block =
            g.blocks.get(&g.state.id_at(height)).ok_or_else(|| crate::rpc::RpcError::new(-1, "missing block"))?;
        if let Some((pos, _)) = block.txs.iter().enumerate().skip(1).find(|(_, t)| t.txid() == id) {
            return Ok((g, Some((height, pos as u32))));
        }
        drop(g);
        g = node.lock_inner();
        if g.state.tip_id() != tip {
            return Err(crate::rpc::RpcError::new(-1, "tip changed during lookup; retry"));
        }
    }
    if start > 1 {
        return Err(crate::rpc::RpcError::new(-5, "payment not found in recent blocks; supply a height hint"));
    }
    Ok((g, None))
}
pub(crate) fn status(node: &Node, params: &[Value]) -> Result<Value, crate::rpc::RpcError> {
    use crate::rpc::{RpcError, parse_hex32};
    let error = || RpcError::new(-32602, "gettxchainstatus txid [include_proof] [height]");
    let height = |v: &Value| v.as_u64().and_then(|x| u32::try_from(x).ok()).filter(|h| *h > 0).ok_or_else(error);
    let (want, hint) = match params {
        [_] => (false, None),
        [_, Value::Bool(v)] => (*v, None),
        [_, n] => (false, Some(height(n)?)),
        [_, Value::Bool(v), n] => (*v, Some(height(n)?)),
        _ => return Err(error()),
    };
    let id = params[0].as_str().and_then(parse_hex32).ok_or_else(error)?;
    let (inner, location_hint) = locate(node, id, hint)?;
    let history = &inner.payment_journal;

    let old = history.entries.iter().find(|e| e.id == id);
    let tip = inner.state.tip_id();
    let top = inner.state.height();
    let mut location = Value::Null;
    let mut blockhash = Value::Null;
    let mut confirmations = 0;
    let mut proof_input = None;
    let conflict = history.conflicts.get(&id).and_then(|c| c.json(&inner));
    let state = if let Some((height, pos)) = location_hint {
        let bid = inner.state.id_at(height);
        location = Value::Number(height.into());
        blockhash = hash(&bid);
        confirmations = i64::from(top - height) + 1;
        if want {
            if confirmations > crate::receipt::MAX_HEADERS as i64 {
                return Err(RpcError::new(-8, "anchor distance exceeds 4096 headers"));
            }
            let txs = inner.blocks.get(&bid).ok_or_else(|| RpcError::new(-1, "missing body"))?.txs.clone();
            if txs.get(pos as usize).map(|tx| tx.txid()) != Some(id) {
                return Err(RpcError::new(-1, "index needs rebuild"));
            }
            let headers = (height..=top)
                .map(|h| inner.blocks.get(&inner.state.id_at(h)).map(|b| b.header))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| RpcError::new(-1, "missing header"))?;
            proof_input = Some((txs, pos as usize, headers));
        }
        if old.is_some_and(|e| e.old != bid) { "remined" } else { "confirmed" }
    } else if conflict.is_some() {
        "conflicted"
    } else if inner.mempool.tx(&id).is_some() {
        "mempool"
    } else if !history.degraded && old.is_some_and(|e| e.outcome == "waiting_parent") {
        "waiting_parent"
    } else if old.is_some() {
        "held"
    } else {
        "unknown"
    };
    let mut values = BTreeMap::from([
        ("txid".to_owned(), hash(&id)),
        ("state".into(), Value::String(state.into())),
        ("height".into(), location),
        ("block".into(), blockhash),
        ("confirmations".into(), Value::Number(confirmations)),
        ("tip".into(), hash(&tip)),
        ("tipheight".into(), Value::Number(top.into())),
        ("conflict".into(), conflict.unwrap_or(Value::Null)),
        ("disconnected_from".into(), old.map_or(Value::Null, |e| hash(&e.old))),
        ("lastresult".into(), old.map_or(Value::Null, |e| Value::String(e.outcome.into()))),
        ("truncated".into(), Value::Bool(history.truncated)),
        ("degraded".into(), Value::Bool(history.degraded || inner.forks.bad || inner.forks.lost)),
        ("provenance_lost".into(), Value::Bool(inner.forks.lost)),
        ("provenance_lost_since_height".into(), inner.forks.since.map_or(Value::Null, |h| Value::Number(h.into()))),
        ("provenance_lost_at".into(), inner.forks.at.map_or(Value::Null, |t| Value::Number(t as i64))),
    ]);
    if old.is_some() {
        values.insert("reorg_history".into(), crate::forklog::movements(&inner, &id));
    }
    drop(inner);
    if let Some((txs, pos, headers)) = proof_input {
        let proof = crate::receipt::build(&txs, pos, &headers);
        if crate::receipt::verify(&proof, id, top, tip).is_none() {
            return Err(RpcError::new(-1, "inclusion self-check failed"));
        }
        if node.tip_id() != tip {
            return Err(RpcError::new(-1, "tip changed during proof generation; retry"));
        }
        values.insert("proof".into(), proof);
    }
    Ok(Value::Object(values))
}
