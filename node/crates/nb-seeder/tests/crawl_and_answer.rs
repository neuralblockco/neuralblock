//! The seeder against real nodes on loopback: it starts from one seed, learns the rest of the network through
//! `getaddr`, crawls every node, and answers DNS queries with the pinned node first; a node of another network is never
//! handed out.

use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use nb_chain::demo;
use nb_node::params::NetworkParams;
use nb_node::{Node, NodeConfig};
use nb_seeder::crawl::{NetId, probe};
use nb_seeder::db::Rng;
use nb_seeder::dns::Zone;
use nb_seeder::{Config, Seeder};

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("nb-seeder-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

fn network(magic: [u8; 4]) -> NetworkParams {
    let mut n = nb_node::regtest();
    n.chain = demo::regtest_params_no_growth(n.chain.genesis_time);
    n.magic = magic;
    (n.p2p_port, n.work_port, n.rpc_port) = (0, 0, 0);
    n
}

fn open(tag: &str, net: NetworkParams) -> Node {
    let node = Node::open(NodeConfig { network: net, data_dir: temp_dir(tag), verify_pow: false, ledger: false })
        .expect("node");
    node.address_book().allow_local();
    node
}

fn wait_for(f: impl Fn() -> bool, seconds: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < deadline {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    f()
}

fn net_id(node: &Node) -> NetId {
    NetId { magic: node.network().magic, genesis: node.chain_id(), protocol: node.network().protocol_version, port: 0 }
}

fn query(id: u16, name: &str, qtype: u16) -> Vec<u8> {
    let mut p = vec![(id >> 8) as u8, id as u8, 0x01, 0x00, 0, 1, 0, 0, 0, 0, 0, 0];
    for l in name.split('.') {
        p.push(l.len() as u8);
        p.extend_from_slice(l.as_bytes());
    }
    p.push(0);
    p.extend_from_slice(&qtype.to_be_bytes());
    p.extend_from_slice(&1u16.to_be_bytes());
    p
}

/// The IPv4 addresses of an `A` answer, in order.
fn a_records(reply: &[u8], qlen: usize) -> Vec<Ipv4Addr> {
    let n = u16::from_be_bytes([reply[6], reply[7]]) as usize;
    let mut at = 12 + qlen;
    let mut out = Vec::new();
    for _ in 0..n {
        let rdlen = u16::from_be_bytes([reply[at + 10], reply[at + 11]]) as usize;
        if rdlen == 4 {
            out.push(Ipv4Addr::new(reply[at + 12], reply[at + 13], reply[at + 14], reply[at + 15]));
        }
        at += 12 + rdlen;
    }
    out
}

#[test]
fn a_crawl_reaches_a_node_and_reads_its_peers() {
    let magic = [0x5E, 0xED, 0x00, 0x01];
    let (a, b) = (open("probe-a", network(magic)), open("probe-b", network(magic)));
    let la = a.start_p2p("127.0.0.4:0".parse().unwrap()).expect("listen a");
    let lb = b.start_p2p("127.0.0.2:0".parse().unwrap()).expect("listen b");
    b.connect_peer(la.addr).expect("b dials a");
    assert!(wait_for(|| b.address_book().addresses().contains(&(la.addr, true)), 10), "b did not prove a");
    let p = probe(lb.addr, &net_id(&b), 42).expect("probe b");
    assert_eq!(p.height, b.height());
    assert_eq!(p.services & 1, 1, "a full node");
    assert!(p.addrs.contains(&la.addr), "b gave a: {:?}", p.addrs);

    // A node of another network (another magic, so another genesis id here) is refused.
    let other = open("probe-other", network([0x5E, 0xED, 0x00, 0x02]));
    let lo = other.start_p2p("127.0.0.3:0".parse().unwrap()).expect("listen other");
    assert!(probe(lo.addr, &net_id(&b), 43).is_err(), "another network passed");
}

#[test]
fn the_seeder_learns_the_network_and_answers_with_the_pinned_node_first() {
    let magic = [0x5E, 0xED, 0x00, 0x03];
    let (a, b, c) = (open("net-a", network(magic)), open("net-b", network(magic)), open("net-c", network(magic)));
    let la = a.start_p2p("127.0.0.4:0".parse().unwrap()).expect("listen a");
    let lb = b.start_p2p("127.0.0.2:0".parse().unwrap()).expect("listen b");
    let lc = c.start_p2p("127.0.0.3:0".parse().unwrap()).expect("listen c");
    // B knows A and C (it dialled both), so a crawl of B alone finds the whole network.
    b.connect_peer(la.addr).expect("b dials a");
    b.connect_peer(lc.addr).expect("b dials c");
    assert!(wait_for(
        || {
            let book = b.address_book().addresses();
            book.contains(&(la.addr, true)) && book.contains(&(lc.addr, true))
        },
        10
    ));

    let seeder = Seeder::new(Config {
        net: net_id(&a),
        zone: Zone { name: "seed.test".into(), ns: "ns.test".into(), mbox: "hostmaster.test".into(), ttl: 60 },
        listen: "127.0.0.1:0".parse().unwrap(),
        pinned: vec![la.addr.to_string()],
        seeds: vec![lb.addr.to_string()],
        db_path: None,
        threads: 4,
        allow_local: true,
        refresh: Duration::from_millis(200),
        relay_listen: None,
    });
    let dns_addr: SocketAddr = seeder.start().expect("seeder");
    assert!(wait_for(|| seeder.counts().1 >= 3, 60), "the seeder did not find the three nodes: {:?}", seeder.counts());

    // The answer: the pinned node first. (The nodes listen on 127.0.0.2-4: a node never gives an asker the addresses
    // of the asker's own IP, and the crawler connects from 127.0.0.1.)
    // The answer list is rebuilt from the crawl every `refresh` (200 ms here): wait for it to carry all three.
    let mut rng = Rng::new();
    assert!(
        wait_for(|| seeder.current_answer(&mut Rng::new()).v4.len() == 3, 10),
        "the answers did not catch up: {:?}",
        seeder.current_answer(&mut Rng::new()).v4
    );
    let recs = seeder.current_answer(&mut rng);
    assert_eq!(recs.v4.first(), Some(&Ipv4Addr::new(127, 0, 0, 4)), "the pinned node leads: {:?}", recs.v4);
    for ip in [[127, 0, 0, 2], [127, 0, 0, 3]] {
        assert!(recs.v4.contains(&Ipv4Addr::from(ip)), "{ip:?} missing from {:?}", recs.v4);
    }

    // Over UDP, as a resolver asks.
    let client = UdpSocket::bind("127.0.0.1:0").unwrap();
    client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let q = query(0x1234, "seed.test", 1);
    client.send_to(&q, dns_addr).unwrap();
    let mut buf = [0u8; 600];
    let (n, _) = client.recv_from(&mut buf).expect("a DNS reply");
    assert!(n <= 512, "{n} bytes");
    assert_eq!(&buf[0..2], &[0x12, 0x34]);
    assert_eq!(buf[3] & 0x0F, 0, "NOERROR");
    let ips = a_records(&buf[..n], q.len() - 12);
    assert_eq!(ips.first(), Some(&Ipv4Addr::new(127, 0, 0, 4)));
    assert_eq!(ips.len(), 3, "{ips:?}");

    // A name the seeder does not serve is refused (it is not an open resolver).
    client.send_to(&query(7, "example.com", 1), dns_addr).unwrap();
    let (n, _) = client.recv_from(&mut buf).expect("a reply");
    assert_eq!(buf[3] & 0x0F, 5, "REFUSED");
    assert!(n < 100);
    seeder.stop();
}
