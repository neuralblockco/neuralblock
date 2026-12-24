//! State files across a rewind (node policy): a node keeps saved states at and below its tip, one of them at least
//! `MAX_DEEP_REORG` blocks below, and after a rewind the next checkpoint it reaches is saved (files of the abandoned
//! branch are replaced, not kept above it). A restart after a rewind loads a saved state, never replays from genesis (testnet: a rewind to
//! 756 left both files at 780 and 792 on the abandoned branch, and no new one could be written below them).

mod common;

use std::fs;

use common::{Builder, open, temp_dir};
use nb_node::node::Invalidated;

fn heights(dir: &std::path::Path) -> Vec<(String, u32)> {
    let mut out = Vec::new();
    for name in ["state.dat", "state.prev.dat", "state.deep.dat", "state.deep2.dat"] {
        if let Ok(f) = fs::File::open(dir.join(name))
            && let Some(h) = nb_chain::state::ChainState::snapshot_height(&mut std::io::BufReader::new(f))
        {
            out.push((name.to_string(), h));
        }
    }
    out
}

#[test]
fn a_rewind_of_up_to_the_deepest_reorganisation_restarts_from_a_saved_state() {
    let dir = temp_dir("state-files");
    let blocks = Builder::new().blocks(72, 600);
    {
        let node = open(&dir);
        for b in &blocks {
            node.accept_block(b.clone()).expect("accept");
        }
        assert_eq!(node.height(), 72);
        let files = heights(&dir);
        assert!(files.iter().any(|(n, h)| n == "state.dat" && *h == 72), "{files:?}");
        let low = files.iter().map(|(_, h)| *h).min().unwrap();
        assert!(
            low + nb_chain::params::MAX_DEEP_REORG <= 72,
            "a file at least MAX_DEEP_REORG below the tip: {files:?}"
        );
        // Rewind 30 blocks: cut back to 42 (the files above stay until the next checkpoint replaces them, and are
        // skipped on a start as they do not fit the chain).
        let cut = node.invalidate_block(blocks[42].id()).expect("invalidate");
        assert!(matches!(cut, Invalidated::CutTo(42)), "{cut:?}");
    }
    // A restart loads a saved state at or below 42: never a replay from genesis.
    let node = open(&dir);
    let start = node.start();
    assert!(start.loaded.is_some_and(|h| h <= 42), "{:?} replayed {}", start.loaded, start.replayed);
    assert_eq!(node.height(), 42);
    drop(node);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn files_stay_at_and_below_the_tip_and_one_deep_through_a_long_chain() {
    let dir = temp_dir("state-files-long");
    let blocks = Builder::new().blocks(120, 600);
    let node = open(&dir);
    for (i, b) in blocks.iter().enumerate() {
        node.accept_block(b.clone()).expect("accept");
        let h = (i + 1) as u32;
        if h.is_multiple_of(12) && h >= 48 {
            let files = heights(&dir);
            assert!(files.iter().all(|(_, x)| *x <= h), "at {h}: {files:?}");
            let low = files.iter().map(|(_, x)| *x).min().unwrap();
            assert!(low + nb_chain::params::MAX_DEEP_REORG <= h, "at {h}: a file at least 36 below: {files:?}");
        }
    }
    drop(node);
    let _ = fs::remove_dir_all(dir);
}
