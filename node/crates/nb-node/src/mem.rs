//! Process memory policy (local, not consensus).
//!
//! At S6 a block's check, a template's commitment, the coded update and the miner frames each allocate and free
//! gigabytes, from different threads. glibc gives each thread an arena (up to 8 per core) and raises its mmap threshold
//! up to 32 MB after the first large free, so the 1-30 MB tensors of a model copy, a gradient sum or a bound sum came
//! from the arenas, and their memory stayed with the process after they were freed: a test run's full node went from
//! 2.7 GB to 10-15 GB in ten blocks, with a new thread per commitment (`work trace: rss` lines). This module limits the
//! arenas, keeps the mmap threshold fixed (large blocks go back to the system when freed) and trims the heaps after each
//! large phase. Elsewhere these are no-ops.

/// Sets the allocator policy once, at start: at most two arenas, a fixed 1 MiB mmap threshold.
pub fn limit_arenas() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if !tuning_off() {
        use std::sync::Once;
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            const M_MMAP_THRESHOLD: i32 = -3;
            const M_ARENA_MAX: i32 = -8;
            unsafe extern "C" {
                fn mallopt(param: i32, value: i32) -> i32;
            }
            // SAFETY: `mallopt` is glibc's, with these documented parameter numbers; it only changes the allocator's
            // tuning and is safe to call at any time (blocks already allocated are unaffected).
            unsafe {
                mallopt(M_ARENA_MAX, 2);
                mallopt(M_MMAP_THRESHOLD, 1 << 20);
            }
        });
    }
}

/// Returns the free memory of every arena to the system (after a block check, a commitment, the frames of a job).
pub fn trim() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if !tuning_off() {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: `malloc_trim` is glibc's; it walks the arenas under their locks and releases free pages, and may be
        // called from any thread at any time.
        unsafe {
            malloc_trim(0);
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// Runs `job` on the long-lived worker thread named `name` (one per name, started on first use), in order, then trims
/// the heaps. The node's commitments and coded updates ran on a new thread each, so each could take a new arena.
/// The allocator tuning (arena cap, mmap threshold, trims) is off unless `NB_MALLOC_TUNING=1`: on the L4 with the CUDA
/// evaluator it crashed the node in libcuda on the commit worker after a reorganisation (two runs; none with it off),
/// and the node's memory stays bounded without it (fewer pinned states, exact frame buffers, cached dataset ids).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn tuning_off() -> bool {
    std::env::var("NB_MALLOC_TUNING").map_or(true, |v| v != "1")
}

pub fn on_worker(name: &'static str, job: Job) {
    use std::collections::HashMap;
    use std::sync::mpsc::{Sender, channel};
    use std::sync::{Mutex, OnceLock};
    static WORKERS: OnceLock<Mutex<HashMap<&'static str, Sender<Job>>>> = OnceLock::new();
    let workers = WORKERS.get_or_init(Mutex::default);
    let mut map = workers.lock().unwrap_or_else(|e| e.into_inner());
    let tx = map.entry(name).or_insert_with(|| {
        let (tx, rx) = channel::<Job>();
        let spawned = std::thread::Builder::new().name(format!("nb-{name}")).spawn(move || {
            while let Ok(job) = rx.recv() {
                job();
                trim();
            }
        });
        if spawned.is_err() {
            eprintln!("nb-node: the {name} worker thread could not start");
        }
        tx
    });
    if let Err(std::sync::mpsc::SendError(job)) = tx.send(job) {
        // The worker ended (a job panicked): start another one for the next jobs, and run this one here.
        map.remove(name);
        drop(map);
        job();
        trim();
    }
}

/// The resident memory of this process in MB (Linux `/proc/self/statm`), when known.
pub fn rss_mb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = s.split_whitespace().nth(1)?.parse().ok()?;
    Some(pages * 4096 / (1 << 20))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;

    // The jobs of one worker run in order on one long-lived thread (no new thread, so no new allocator arena, per
    // job); the allocator calls can be made at any time.
    #[test]
    fn a_worker_runs_its_jobs_in_order_on_one_thread() {
        limit_arenas();
        let (tx, rx) = channel();
        for i in 0..8 {
            let tx = tx.clone();
            on_worker("mem-test", Box::new(move || tx.send((i, std::thread::current().id())).expect("send")));
        }
        let got: Vec<_> = (0..8).map(|_| rx.recv().expect("a job ran")).collect();
        assert_eq!(got.iter().map(|(i, _)| *i).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
        assert!(got.iter().all(|(_, t)| *t == got[0].1), "one thread");
        assert_ne!(got[0].1, std::thread::current().id());
        trim();
        if cfg!(target_os = "linux") {
            assert!(rss_mb().is_some_and(|m| m > 0));
        }
    }
}
