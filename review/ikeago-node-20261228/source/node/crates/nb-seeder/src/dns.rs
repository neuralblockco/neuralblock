//! A minimal authoritative DNS responder for the seed name (RFC 1035): one question per query, class IN, answers for
//! `A`, `AAAA`, `NS` and `SOA` of the zone, `REFUSED` for names outside it and `NXDOMAIN` for other names inside it.
//! Every answer fits a 512-byte UDP datagram (at most `MAX_A` / `MAX_AAAA` records), so there is no truncation and no
//! TCP, and a reply is never much larger than its query (no amplification). Additional records of the query (EDNS
//! `OPT`) are ignored; the reply carries none.

use std::net::{Ipv4Addr, Ipv6Addr};

pub const TYPE_A: u16 = 1;
pub const TYPE_NS: u16 = 2;
pub const TYPE_SOA: u16 = 6;
pub const TYPE_AAAA: u16 = 28;
pub const TYPE_ANY: u16 = 255;
const CLASS_IN: u16 = 1;
pub const RCODE_OK: u8 = 0;
pub const RCODE_FORMERR: u8 = 1;
pub const RCODE_NXDOMAIN: u8 = 3;
pub const RCODE_NOTIMP: u8 = 4;
pub const RCODE_REFUSED: u8 = 5;

/// Records of one answer: 25 `A` (16 bytes each) or 15 `AAAA` (28 bytes each) stay under 512 bytes with any
/// question name up to 100 bytes.
pub const MAX_A: usize = 25;
pub const MAX_AAAA: usize = 15;

/// A parsed query: its id, recursion-desired bit, the question name (lower case, without the final dot), type and
/// class, and the bytes of the question section to echo back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Query {
    pub id: u16,
    pub rd: bool,
    pub name: String,
    pub qtype: u16,
    pub qclass: u16,
    question: Vec<u8>,
}

/// Parses a query. `Err(Some(id))` is a malformed query whose id is known (answered with `FORMERR`); `Err(None)`
/// cannot be answered (too short, or a response).
pub fn parse_query(packet: &[u8]) -> Result<Query, Option<u16>> {
    if packet.len() < 12 {
        return Err(None);
    }
    let id = u16::from_be_bytes([packet[0], packet[1]]);
    let flags = u16::from_be_bytes([packet[2], packet[3]]);
    if flags & 0x8000 != 0 {
        return Err(None); // a response, not a query: never answer (no reflection loops)
    }
    let opcode = (flags >> 11) & 0xF;
    let qdcount = u16::from_be_bytes([packet[4], packet[5]]);
    if opcode != 0 || qdcount != 1 {
        return Err(Some(id));
    }
    let mut at = 12;
    let mut labels = Vec::new();
    loop {
        let len = *packet.get(at).ok_or(Some(id))? as usize;
        at += 1;
        if len == 0 {
            break;
        }
        if len > 63 {
            return Err(Some(id)); // no compression in a question
        }
        let label = packet.get(at..at + len).ok_or(Some(id))?;
        labels.push(String::from_utf8_lossy(label).to_ascii_lowercase());
        at += len;
        if at - 12 > 255 {
            return Err(Some(id));
        }
    }
    let rest = packet.get(at..at + 4).ok_or(Some(id))?;
    let qtype = u16::from_be_bytes([rest[0], rest[1]]);
    let qclass = u16::from_be_bytes([rest[2], rest[3]]);
    at += 4;
    Ok(Query { id, rd: flags & 0x0100 != 0, name: labels.join("."), qtype, qclass, question: packet[12..at].to_vec() })
}

/// The zone this server answers for, and what it answers.
#[derive(Debug, Clone)]
pub struct Zone {
    /// The seed name, e.g. `seed1.example.org` (lower case, no final dot).
    pub name: String,
    /// The name server of the zone (the `NS` record), e.g. `ns1.example.org`.
    pub ns: String,
    /// The `SOA` mailbox, e.g. `hostmaster.example.org`.
    pub mbox: String,
    /// Time to live of the node records, in seconds: short, so resolvers ask again and clients get fresh nodes.
    pub ttl: u32,
}

/// The addresses to put in one answer.
#[derive(Debug, Clone, Default)]
pub struct Records {
    pub v4: Vec<Ipv4Addr>,
    pub v6: Vec<Ipv6Addr>,
}

fn put_name(out: &mut Vec<u8>, name: &str) {
    for label in name.split('.').filter(|l| !l.is_empty()) {
        let bytes = label.as_bytes();
        out.push(bytes.len().min(63) as u8);
        out.extend_from_slice(&bytes[..bytes.len().min(63)]);
    }
    out.push(0);
}

/// One resource record whose owner is the question name (compression pointer to offset 12).
fn put_rr(out: &mut Vec<u8>, rtype: u16, ttl: u32, rdata: &[u8]) {
    out.extend_from_slice(&[0xC0, 0x0C]);
    out.extend_from_slice(&rtype.to_be_bytes());
    out.extend_from_slice(&CLASS_IN.to_be_bytes());
    out.extend_from_slice(&ttl.to_be_bytes());
    out.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
    out.extend_from_slice(rdata);
}

fn header(id: u16, rd: bool, aa: bool, rcode: u8, qd: u16, an: u16) -> Vec<u8> {
    // QR=1, opcode 0, AA, RD echoed, RA=0 (not a recursive resolver).
    let flags: u16 = 0x8000 | if aa { 0x0400 } else { 0 } | if rd { 0x0100 } else { 0 } | rcode as u16;
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(&id.to_be_bytes());
    out.extend_from_slice(&flags.to_be_bytes());
    out.extend_from_slice(&qd.to_be_bytes());
    out.extend_from_slice(&an.to_be_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]); // NS and AR counts
    out
}

/// A reply carrying only `rcode` (for a malformed query whose id is known).
pub fn error_reply(id: u16, rcode: u8) -> Vec<u8> {
    header(id, false, false, rcode, 0, 0)
}

fn soa_rdata(zone: &Zone, serial: u32) -> Vec<u8> {
    let mut r = Vec::new();
    put_name(&mut r, &zone.ns);
    put_name(&mut r, &zone.mbox);
    for v in [serial, 600, 600, 86_400, zone.ttl] {
        r.extend_from_slice(&v.to_be_bytes());
    }
    r
}

/// The reply to `q` for `zone`, with `records` as the node addresses (already chosen and rotated by the caller).
/// `serial` is the `SOA` serial (the time of the last address-list refresh, for example).
pub fn reply(q: &Query, zone: &Zone, records: &Records, serial: u32) -> Vec<u8> {
    if q.qclass != CLASS_IN {
        return with_question(q, RCODE_REFUSED, false, &[]);
    }
    let in_zone = q.name == zone.name || q.name.ends_with(&format!(".{}", zone.name));
    if !in_zone {
        return with_question(q, RCODE_REFUSED, false, &[]);
    }
    if q.name != zone.name {
        return with_question(q, RCODE_NXDOMAIN, true, &[]);
    }
    let mut answers: Vec<(u16, u32, Vec<u8>)> = Vec::new();
    match q.qtype {
        TYPE_A | TYPE_ANY => {
            answers.extend(records.v4.iter().take(MAX_A).map(|a| (TYPE_A, zone.ttl, a.octets().to_vec())));
        }
        TYPE_AAAA => {
            answers.extend(records.v6.iter().take(MAX_AAAA).map(|a| (TYPE_AAAA, zone.ttl, a.octets().to_vec())));
        }
        TYPE_NS => {
            let mut r = Vec::new();
            put_name(&mut r, &zone.ns);
            answers.push((TYPE_NS, 86_400, r));
        }
        TYPE_SOA => answers.push((TYPE_SOA, zone.ttl, soa_rdata(zone, serial))),
        _ => {} // no data of that type: an empty NOERROR answer
    }
    with_question(q, RCODE_OK, true, &answers)
}

fn with_question(q: &Query, rcode: u8, aa: bool, answers: &[(u16, u32, Vec<u8>)]) -> Vec<u8> {
    let mut out = header(q.id, q.rd, aa, rcode, 1, answers.len() as u16);
    out.extend_from_slice(&q.question);
    for (t, ttl, rdata) in answers {
        put_rr(&mut out, *t, *ttl, rdata);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(id: u16, name: &str, qtype: u16) -> Vec<u8> {
        let mut p = vec![(id >> 8) as u8, id as u8, 0x01, 0x00, 0, 1, 0, 0, 0, 0, 0, 0];
        put_name(&mut p, name);
        p.extend_from_slice(&qtype.to_be_bytes());
        p.extend_from_slice(&CLASS_IN.to_be_bytes());
        p
    }

    fn zone() -> Zone {
        Zone {
            name: "seed1.example.org".into(),
            ns: "ns1.example.org".into(),
            mbox: "hostmaster.example.org".into(),
            ttl: 60,
        }
    }

    fn answers(reply: &[u8]) -> (u8, u16) {
        (reply[3] & 0x0F, u16::from_be_bytes([reply[6], reply[7]]))
    }

    #[test]
    fn a_query_gets_the_nodes_in_one_small_datagram() {
        let q = parse_query(&query(7, "Seed1.Example.ORG", TYPE_A)).unwrap();
        assert_eq!((q.id, q.name.as_str(), q.qtype), (7, "seed1.example.org", TYPE_A));
        let recs = Records { v4: (0..40).map(|i| Ipv4Addr::new(10, 0, i, 1)).collect(), v6: vec![] };
        let r = reply(&q, &zone(), &recs, 1);
        assert_eq!(answers(&r), (RCODE_OK, MAX_A as u16), "at most 25 A records");
        assert!(r.len() <= 512, "{} bytes", r.len());
        assert_eq!(&r[0..2], &7u16.to_be_bytes());
        assert_ne!(r[2] & 0x04, 0, "authoritative");
        // The first record: pointer to the question name, type A, class IN, TTL 60, 4 bytes, 10.0.0.1.
        let first = 12 + q.question.len();
        assert_eq!(&r[first..first + 16], &[0xC0, 0x0C, 0, 1, 0, 1, 0, 0, 0, 60, 0, 4, 10, 0, 0, 1]);
    }

    #[test]
    fn aaaa_ns_soa_and_other_types() {
        let recs =
            Records { v4: vec![], v6: (0..20).map(|i| Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, i)).collect() };
        let r = reply(&parse_query(&query(1, "seed1.example.org", TYPE_AAAA)).unwrap(), &zone(), &recs, 1);
        assert_eq!(answers(&r), (RCODE_OK, MAX_AAAA as u16));
        assert!(r.len() <= 512);
        for t in [TYPE_NS, TYPE_SOA] {
            let r = reply(&parse_query(&query(1, "seed1.example.org", t)).unwrap(), &zone(), &recs, 1);
            assert_eq!(answers(&r), (RCODE_OK, 1), "type {t}");
        }
        let r = reply(&parse_query(&query(1, "seed1.example.org", 16)).unwrap(), &zone(), &recs, 1);
        assert_eq!(answers(&r), (RCODE_OK, 0), "TXT: no data");
    }

    #[test]
    fn names_outside_or_below_the_zone() {
        let recs = Records::default();
        let r = reply(&parse_query(&query(1, "www.google.com", TYPE_A)).unwrap(), &zone(), &recs, 1);
        assert_eq!(answers(&r), (RCODE_REFUSED, 0), "not an open resolver");
        let r = reply(&parse_query(&query(1, "x.seed1.example.org", TYPE_A)).unwrap(), &zone(), &recs, 1);
        assert_eq!(answers(&r), (RCODE_NXDOMAIN, 0));
    }

    #[test]
    fn malformed_and_response_packets() {
        assert_eq!(parse_query(&[0; 5]), Err(None));
        let mut resp = query(9, "seed1.example.org", TYPE_A);
        resp[2] |= 0x80;
        assert_eq!(parse_query(&resp), Err(None), "a response is never answered");
        let mut cut = query(9, "seed1.example.org", TYPE_A);
        cut.truncate(20);
        assert_eq!(parse_query(&cut), Err(Some(9)));
        assert_eq!(error_reply(9, RCODE_FORMERR)[3] & 0x0F, RCODE_FORMERR);
    }
}
