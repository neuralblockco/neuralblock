//! A full node keeps answering a session while it checks a block that session sent. On the testnet a full node without
//! a GPU checked blocks on its CPU for up to an hour inside the session's read loop; a ledger node connected through
//! that session asked it for sync-point pieces all night and got none, and dropped the sync point every few minutes.
//! Here the check is made slow (`NB_CHECK_DELAY_MS`) and the session must still answer at once.

mod common;

use std::time::{Duration, Instant};

use common::{Builder, open_with, temp_dir, test_network, wait_for, wire};
use nb_node::BlockOutcome;

#[test]
fn a_full_node_answers_a_session_while_it_checks_a_block_from_that_session() {
    // SAFETY: this test binary runs this one test; the variable is set before any node thread starts.
    unsafe { std::env::set_var("NB_CHECK_DELAY_MS", "20000") };
    let dir = temp_dir("busy-session");
    let mut x = Builder::new();
    let blocks = x.blocks(7, 600);
    let a = open_with(&dir, test_network(), false);
    for b in &blocks[..6] {
        assert!(matches!(a.accept_block(b.clone()), Ok(BlockOutcome::Connected { .. })));
    }
    let h = a.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");

    // A ledger peer (services 0) sends the next block, whose check takes 20 s, then asks on the same session.
    let mut s = wire::connect(&a, h.addr, 0, 6);
    assert!(wire::send(&mut s, &a, "block", &blocks[6].encode()));
    let asked = Instant::now();
    let mut seen = Vec::new();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    assert!(wire::still_open(&mut s, &a, &mut seen), "no answer on the session while its block is checked");
    assert!(
        asked.elapsed() < Duration::from_secs(5),
        "answered after {:?}: the check held the session",
        asked.elapsed()
    );
    assert_eq!(a.height(), 6, "the slow check is still running");

    // Another full session is answered too, and the check completes.
    let mut t = wire::connect(&a, h.addr, 1, 6);
    t.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    assert!(wire::still_open(&mut t, &a, &mut seen), "a second session is not answered during the check");
    assert!(wait_for(|| a.height() == 7, 60), "the block was checked and connected (at {})", a.height());

    drop((s, t, h, a));
    let _ = std::fs::remove_dir_all(dir);
}
