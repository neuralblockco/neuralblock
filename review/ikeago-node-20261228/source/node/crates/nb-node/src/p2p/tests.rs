use super::*;
use std::io::Write;

fn pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    server.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
    (client, server)
}

// A timeout before the first byte is idle; a timeout inside a header or payload is a framing error.
#[test]
fn a_timeout_inside_a_message_is_not_idle() {
    let magic = [1, 2, 3, 4];
    let (_quiet, mut server) = pair();
    let err = read_message(&mut server, magic).err().expect("timeout");
    assert!(matches!(err.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut));

    let frame = encode_message(magic, CMD_PING, &[0u8; 8]).unwrap();
    for cut in [10, HEADER_BYTES + 3] {
        let (mut client, mut server) = pair();
        client.write_all(&frame[..cut]).unwrap();
        let err = read_message(&mut server, magic).err().expect("timeout");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "cut at {cut}");
    }

    let (mut client, mut server) = pair();
    client.write_all(&frame).unwrap();
    assert_eq!(read_message(&mut server, magic).unwrap().unwrap().command, CMD_PING);
}

// Inbound sessions leave room for outbound ones and are capped per address; loopback is not capped.
#[test]
fn inbound_peers_leave_room_for_outbound_and_are_capped_per_address() {
    let writer = || Outbox::start(pair().0, WRITE_TIMEOUT).unwrap();
    let at = |a: &str| a.parse::<SocketAddr>().unwrap();
    // Two inbound slots beside the `OUTBOUND_RESERVED` (8 full-relay + 2 block-only) kept for outbound sessions.
    let set = PeerSet::new(OUTBOUND_RESERVED + 2);
    assert!(set.add(at("10.0.0.1:1"), true, writer()).is_some());
    assert!(set.add(at("10.0.0.1:2"), true, writer()).is_some());
    assert!(set.add(at("10.0.0.1:3"), true, writer()).is_none(), "a third session from one address");
    assert!(set.add(at("10.0.0.2:1"), true, writer()).is_none(), "the other slots are for outbound sessions");
    for i in 0..OUTBOUND_RESERVED {
        assert!(set.add(at(&format!("10.0.1.{i}:1")), false, writer()).is_some(), "outbound {i}");
    }
    assert!(set.add(at("10.0.0.5:1"), false, writer()).is_none(), "all slots taken");
    let set = PeerSet::new(OUTBOUND_RESERVED + 6);
    for port in 1..=6 {
        assert!(set.add(at(&format!("127.0.0.1:{port}")), true, writer()).is_some(), "loopback session {port}");
    }
}

// `max_peers` 0 takes no session and does not underflow.
#[test]
fn a_peer_set_without_slots_takes_nothing() {
    let writer = || Outbox::start(pair().0, WRITE_TIMEOUT).unwrap();
    let at = |a: &str| a.parse::<SocketAddr>().unwrap();
    let set = PeerSet::new(0);
    assert!(set.add(at("10.0.0.1:1"), true, writer()).is_none());
    assert!(set.add(at("10.0.0.1:2"), false, writer()).is_none());
    let one = PeerSet::new(1);
    assert!(one.add(at("10.0.0.1:3"), false, writer()).is_some());
}

// A session thread that panics frees its peer slot (a slot kept for good would let repeated panics fill the set).
#[test]
fn a_panicking_session_frees_its_slot() {
    let set = Arc::new(PeerSet::new(4));
    let writer = Outbox::start(pair().0, WRITE_TIMEOUT).unwrap();
    let id = set.add("10.0.0.1:1".parse().unwrap(), false, writer).unwrap();
    let guard_set = set.clone();
    let joined = std::thread::spawn(move || {
        let _slot = Slot(guard_set, id);
        panic!("a session that panics");
    })
    .join();
    assert!(joined.is_err());
    assert!(set.is_empty(), "the slot was freed while the session unwound");
}

#[test]
fn handshake_timeout_is_not_a_keepalive() {
    for kind in [io::ErrorKind::TimedOut, io::ErrorKind::WouldBlock] {
        assert!(matches!(session_read(Err(kind.into()), false), Err("timeout")));
        assert!(matches!(session_read(Err(kind.into()), true), Ok(None)));
    }
    let magic = [1, 2, 3, 4];
    let (mut client, mut server) = pair();
    assert!(matches!(session_read(read_message(&mut server, magic), false), Err("timeout")));
    client.write_all(&encode_message(magic, CMD_VERACK, &[]).unwrap()).unwrap();
    assert_eq!(session_read(read_message(&mut server, magic), false).unwrap().unwrap().command, CMD_VERACK);
    drop(client);
    assert!(matches!(session_read(read_message(&mut server, magic), false), Err("peer closed connection")));
}
