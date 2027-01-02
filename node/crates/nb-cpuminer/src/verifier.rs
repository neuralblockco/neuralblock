//! The verifier role of a miner: a GPU miner says `MSG_VERIFY_OK` (with `VERIFY_GPU`) after its hello, and the pool may then send it verification calls (`MSG_VCALL`): replays of other
//! miners' shares on the round's model and bound sum, which this miner already holds to mine. One thread runs the calls
//! in order with the backend (the same self-tested GPU kernels as mining, both paths; a two-path stand-in in tests) and answers with
//! the packed sum, if any, then `MSG_VREPLY`. Mining goes on meanwhile; the pool picks which miners get calls and
//! sends them at the pace of the split it chose (50% by default).

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;

use nb_pow::neuralhash::GradSum;
use nb_pow::neuralhash::bind::BoundSum;
use nb_pow::neuralhash::eval::{Bind, Evaluator, Item, Outcome};
use nb_pow::neuralhash::{Dataset, State};
use nb_work::frames::frame;
use nb_work::verify::{CallKind, MSG_VREPLY, MSG_VSUM, VCall, VReply, pack_sum, sum_chunks};

use super::{Datasets, Shared, send, trace_work};

/// A call ready to run: its model, bound sum and items resolved by the reader thread.
pub(crate) struct Task {
    pub call: VCall,
    pub state: Arc<State>,
    pub sum: Arc<BoundSum>,
    pub items: Vec<Item>,
}

/// The items of `call` with their lane files, or the first lane file this miner lacks.
pub(crate) fn items_of(call: &VCall, datasets: &Datasets) -> Result<Vec<Item>, String> {
    call.items
        .iter()
        .map(|(key, lane, file)| {
            let ds: &Arc<Dataset> = datasets.get(file).ok_or_else(|| "a lane file this verifier lacks".to_string())?;
            Ok(Item { key: *key, lane: *lane as usize, dataset: ds.clone() })
        })
        .collect()
}

/// Answers call `id` with an error (no sum).
pub(crate) fn refuse(shared: &Shared, id: u64, why: &str) {
    let r = VReply { id, error: Some(why.to_string()), outcomes: Vec::new(), sum_len: 0, sum_hash: [0; 32] };
    send(shared, &frame(MSG_VREPLY, &r.encode()));
}

/// Starts the thread that runs the calls; the reader hands them over through the returned sender.
pub(crate) fn spawn(shared: Arc<Shared>, eval: Arc<dyn Evaluator>) -> Sender<Task> {
    let (tx, rx): (Sender<Task>, Receiver<Task>) = channel();
    // Shared owns the sender. Holding it strongly while waiting would keep the
    // channel, verifier thread and socket alive after every disconnect.
    let shared = Arc::downgrade(&shared);
    thread::spawn(move || {
        for task in rx {
            let Some(shared) = shared.upgrade() else { break };
            if shared.stop.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let id = task.call.id;
            let started = std::time::Instant::now();
            match run(&*eval, &task) {
                Ok((outcomes, sum)) => {
                    let packed = sum.as_ref().map(pack_sum).unwrap_or_default();
                    // A committee member asked for the hash only does not send the sum (another member does).
                    let sum_hash = if packed.is_empty() { [0; 32] } else { *blake3::hash(&packed).as_bytes() };
                    if task.call.flags & nb_work::verify::CALL_HASH_ONLY == 0 {
                        for chunk in sum_chunks(id, &packed) {
                            send(&shared, &frame(MSG_VSUM, &chunk));
                        }
                    }
                    let outcomes = outcomes.into_iter().map(|o| (o.ticket, o.hmax)).collect();
                    let r = VReply { id, error: None, outcomes, sum_len: packed.len() as u64, sum_hash };
                    send(&shared, &frame(MSG_VREPLY, &r.encode()));
                    trace_work(&format!(
                        "verified call {id} ({:?}, {} items, sum {} bytes) in {:?}",
                        task.call.kind,
                        task.items.len(),
                        packed.len(),
                        started.elapsed()
                    ));
                }
                Err(why) => refuse(&shared, id, &why),
            }
            if shared.stop.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
        }
    });
    tx
}

fn run(eval: &dyn Evaluator, t: &Task) -> Result<(Vec<Outcome>, Option<GradSum>), String> {
    let c = &t.call;
    let bind = Bind { level: c.bind_level, sum: &t.sum };
    let e = |e: nb_pow::neuralhash::eval::EvalError| e.0;
    let second = |what: &str| -> Result<(), String> {
        if eval.has_second_path() { Ok(()) } else { Err(format!("{what}: this verifier has one kernel path")) }
    };
    Ok(match c.kind {
        // A tiebreak runs as the main call; the pool decides by majority over the answers.
        CallKind::Tickets | CallKind::TicketsTiebreak => {
            (eval.tickets(&t.state, &c.weights_id, &t.items, bind).map_err(e)?, None)
        }
        CallKind::TicketsSecond => {
            second("tickets")?;
            (eval.tickets_second(&t.state, &c.weights_id, &t.items, bind).map_err(e)?, None)
        }
        CallKind::AddToSumSecond => {
            second("sum")?;
            let mut sum = GradSum::new(t.state.profile());
            let out = eval.add_to_sum_second(&t.state, &c.weights_id, &t.items, 1, bind, &mut sum).map_err(e)?;
            eval.read_sum(&mut sum).map_err(e)?;
            (out, Some(sum))
        }
        CallKind::AddToSum | CallKind::AddToSumTiebreak => {
            // Always the positive sum of the items: the node applies the call's sign.
            let mut sum = GradSum::new(t.state.profile());
            let out = eval.add_to_sum(&t.state, &c.weights_id, &t.items, 1, bind, &mut sum).map_err(e)?;
            eval.read_sum(&mut sum).map_err(e)?;
            (out, Some(sum))
        }
        CallKind::ResidentAdd => {
            if !eval.has_resident_sums() {
                return Err("this verifier keeps no running sums".into());
            }
            (eval.resident_add(&c.round, &t.state, &c.weights_id, &t.items, bind).map_err(e)?, None)
        }
        CallKind::ResidentList => {
            if !eval.has_resident_sums() {
                return Err("this verifier keeps no running sums".into());
            }
            let (sum, out) = eval.resident_list(&c.round, &t.state, &c.weights_id, &t.items, bind).map_err(e)?;
            (out, Some(sum))
        }
    })
}
