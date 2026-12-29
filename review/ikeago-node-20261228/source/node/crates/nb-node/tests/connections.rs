//! Outbound connections (the node rules, peer policy; as Bitcoin Core): the connector keeps 8 full-relay and 2
//! block-only peers, replaces a lost one within a few seconds, a block-only session carries blocks but no transactions
//! or addresses, and the anchors of one run are dialled first at the next start.

mod common;

use std::net::SocketAddr;
use std::path::Path;
use std::time::Duration;

use common::{temp_dir, wait_for, wire};
use nb_node::Node;
use nb_node::addrbook::{BLOCK_ONLY_OUTBOUND, FULL_OUTBOUND, Outbound, dial_from_book};
use nb_node::node::InvKind;
use nb_node::p2p::{P2PHandle, SERVICE_BLOCK_ONLY};

fn open(dir: &Path) -> Node {
    let node = common::open(dir);
    node.address_book().allow_local();
    node
}

#[test]
fn a_block_only_session_gets_blocks_but_no_transactions_or_addresses() {
    let dir = temp_dir("conn-blockonly");
    let node = open(&dir);
    let listen = node.start_p2p("127.0.0.1:0".parse().unwrap()).expect("listen");

    let mut block_only = wire::connect(&node, listen.addr, SERVICE_BLOCK_ONLY, 0);
    let mut normal = wire::connect(&node, listen.addr, 0, 0);
    assert!(wait_for(|| node.peer_info().iter().filter(|p| p.handshake).count() == 2, 10));
    assert_eq!(node.peer_info().iter().filter(|p| p.block_only).count(), 1, "the session is marked block-only");
    wire::commands_within(&mut block_only, Duration::from_millis(500));
    wire::commands_within(&mut normal, Duration::from_millis(500));

    node.announce(InvKind::Tx, &[[7u8; 32]], None);
    assert!(
        wire::commands_within(&mut normal, Duration::from_secs(2)).iter().any(|c| c == "inv"),
        "a full session gets the tx"
    );
    assert!(
        !wire::commands_within(&mut block_only, Duration::from_secs(2)).iter().any(|c| c == "inv"),
        "a block-only session gets no transaction"
    );
    node.announce(InvKind::Block, &[node.tip_id()], None);
    assert!(
        wire::commands_within(&mut block_only, Duration::from_secs(2)).iter().any(|c| c == "inv"),
        "a block-only session still gets blocks"
    );

    // It answers no `getaddr` on a block-only session.
    assert!(wire::send(&mut block_only, &node, "getaddr", &[]));
    assert!(!wire::commands_within(&mut block_only, Duration::from_secs(2)).iter().any(|c| c == "addr"));
}

/// `n` nodes, each in its own network group (127.N.0.1: a /16 each), since the book keeps at most 8 addresses of one
/// group and the connector takes one connection per group.
fn peers(n: usize, tag: &str) -> Vec<(Node, P2PHandle)> {
    (0..n)
        .map(|i| {
            let node = open(&temp_dir(&format!("{tag}-{i}")));
            let at = format!("127.{}.0.1:0", i + 1);
            let h = node.start_p2p(at.parse().unwrap()).expect("listen");
            (node, h)
        })
        .collect()
}

#[test]
fn the_connector_keeps_eight_full_and_two_block_only_peers_and_replaces_a_lost_one_fast() {
    let others = peers(FULL_OUTBOUND + BLOCK_ONLY_OUTBOUND + 1, "conn-fill");
    let node = open(&temp_dir("conn-fill-me"));
    for (_, h) in &others {
        node.address_book().mark_good(h.addr);
    }
    let mut out = Outbound::default();
    // At most three dials per round: four rounds open the ten connections.
    for _ in 0..8 {
        dial_from_book(&node, &mut out, false);
        std::thread::sleep(Duration::from_millis(500));
    }
    assert_eq!(
        (out.full.len(), out.block_only.len()),
        (FULL_OUTBOUND, BLOCK_ONLY_OUTBOUND),
        "{out:?}; peers {:?}; book {:?}",
        node.peer_info(),
        node.address_book().addresses()
    );
    assert!(wait_for(|| node.peer_info().iter().filter(|p| p.handshake).count() == 10, 15), "{:?}", node.peer_info());
    assert_eq!(node.peer_info().iter().filter(|p| p.block_only).count(), BLOCK_ONLY_OUTBOUND);

    // One full peer goes away: the next round replaces it with the spare address.
    let lost: SocketAddr = out.full[0];
    let (gone, _) = others.iter().find(|(_, h)| h.addr == lost).expect("the lost peer");
    gone.set_network_active(false);
    assert!(wait_for(|| !node.is_peer_connected(&lost), 10), "the session did not close");
    dial_from_book(&node, &mut out, false);
    assert_eq!(out.full.len(), FULL_OUTBOUND, "replaced in one round");
    assert!(!out.full.contains(&lost));
}

#[test]
fn anchors_are_dialled_first_and_read_once() {
    let dir = temp_dir("conn-anchors");
    let node = open(&dir);
    let a: SocketAddr = "127.0.0.1:41001".parse().unwrap();
    let b: SocketAddr = "127.0.0.1:41002".parse().unwrap();
    node.address_book().save_anchors(&[a, b, "127.0.0.1:41003".parse().unwrap()]);
    assert_eq!(node.address_book().take_anchors(), [a, b], "at most two anchors, in order");
    assert!(node.address_book().take_anchors().is_empty(), "the file is read once");
    assert!(!dir.join("anchors.txt").exists());
}
