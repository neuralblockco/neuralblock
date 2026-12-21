//! Regression tests (set C): crash safety of the block log and the work the store ranks tips by.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

use nb_chain::block::ShareRecord;
use nb_chain::demo;
use nb_store::BlockStore;

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("nb-store-regress-c-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn genesis() -> nb_chain::Block {
    demo::block(
        [0u8; 32],
        1_800_000_000u64,
        0xC280_0000,
        0u64,
        vec![demo::coinbase(0, &[0; 32], demo::MINER_LOCK, 1, &[])],
    )
}

fn child(parent: [u8; 32], nonce: u64) -> nb_chain::Block {
    demo::block(
        parent,
        1_800_000_600u64,
        0xC280_0000,
        nonce,
        vec![demo::coinbase(1, &[0; 32], demo::MINER_LOCK, 1, &[])],
    )
}

// Module doc of nb-store: "a crash leaves at most one torn record at the end of a file. Opening the store drops that
// tail". A crash during an append can leave the file extended by zero bytes (data not yet written on several file
// systems); open must drop that tail too, not report corruption.
#[test]
fn a_zero_filled_torn_tail_is_dropped() {
    let dir = temp_dir("zero-tail");
    let g = genesis();
    {
        let mut store = BlockStore::open(&dir).unwrap();
        store.connect(&g).unwrap();
    }
    let path = dir.join("blocks.dat");
    let len = fs::metadata(&path).unwrap().len();
    OpenOptions::new().append(true).open(&path).unwrap().write_all(&[0u8; 64]).unwrap();
    let store = BlockStore::open(&dir).expect("a torn zero tail must be dropped");
    assert_eq!(store.chain_blocks().unwrap(), vec![g]);
    assert_eq!(fs::metadata(&path).unwrap().len(), len);
    drop(store);
    let _ = fs::remove_dir_all(&dir);
}

// the consensus rules: chainwork = work(target) + min(share work, 1.25 work(target)). The store's candidate tips (used
// by nb-node's startup chain choice, startup.rs choose_chain) must rank a branch that lists shares above an
// equal-bits branch that lists none.
#[test]
fn candidate_tips_count_listed_share_work() {
    let dir = temp_dir("share-work");
    let g = genesis();
    let plain = child(g.id(), 1);
    let mut with_shares = child(g.id(), 2);
    with_shares.shares = vec![ShareRecord { lane: 0, time: 1_800_000_000, nonce: 7, commit: [3u8; 28], rflags: 0 }];
    with_shares.seal();
    {
        let mut store = BlockStore::open(&dir).unwrap();
        store.connect(&g).unwrap();
        store.put_block(&plain).unwrap();
        // The node records each checked block's consensus work (here: header work plus as much share work).
        let h = nb_chain::Work::of_bits(0xC280_0000).unwrap();
        store.record_work(&with_shares, nb_chain::Work::block_work(h, h)).unwrap();
        store.put_block(&with_shares).unwrap();
        // A value beyond the share cap is refused.
        assert!(store.record_work(&plain, nb_chain::Work::block_work(h, h) + h).is_err());
        let tips = store.candidate_tips().unwrap();
        let work_of = |id: [u8; 32]| tips.iter().find(|(t, _)| *t == id).unwrap().1;
        assert_ne!(work_of(with_shares.id()), work_of(plain.id()), "share work must count toward chainwork");
        assert_eq!(tips[0].0, with_shares.id());
    }
    let _ = fs::remove_dir_all(&dir);
}

// The recorded work survives a reopen, so the startup chain choice (candidate_tips) sees it.
#[test]
fn recorded_work_survives_a_reopen() {
    let dir = temp_dir("work-reopen");
    let g = genesis();
    let b = child(g.id(), 3);
    let h = nb_chain::Work::of_bits(0xC280_0000).unwrap();
    let w = nb_chain::Work::block_work(h, h);
    {
        let mut store = BlockStore::open(&dir).unwrap();
        store.connect(&g).unwrap();
        store.record_work(&b, w).unwrap();
        store.connect(&b).unwrap();
    }
    let store = BlockStore::open(&dir).unwrap();
    assert_eq!(store.recorded_work(&b.id()), Some(w));
    assert_eq!(store.chain_blocks().unwrap(), vec![g.clone(), b.clone()]);
    let tips = store.candidate_tips().unwrap();
    assert_eq!(tips[0], (b.id(), h + w));
    drop(store);
    let _ = fs::remove_dir_all(&dir);
}
