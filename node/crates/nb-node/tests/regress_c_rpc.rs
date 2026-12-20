//! Fourth review: the JSON-RPC listener refuses browser requests (an `Origin`, a foreign `Host`, a body not declared as
//! JSON) and, with cookie authentication, requests without the cookie.

mod common;

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};

use common::{open, temp_dir};

/// The status line of one raw request with the given extra header lines.
fn status(addr: SocketAddr, headers: &str) -> String {
    let body = r#"{"id":1,"method":"getblockcount","params":[]}"#;
    let mut stream = TcpStream::connect(addr).expect("connect");
    let head = format!("POST / HTTP/1.1\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    stream.write_all(head.as_bytes()).unwrap();
    stream.write_all(body.as_bytes()).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    String::from_utf8_lossy(&response).lines().next().unwrap_or("").to_string()
}

// review 4 (CSRF / DNS rebinding): a request a web page could send is refused; a well-formed local call is served.
#[test]
fn browser_shaped_requests_are_refused() {
    let dir = temp_dir("regress-c-rpc");
    let node = open(&dir);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");
    let a = rpc.addr;
    let ok = format!("Host: {a}\r\nContent-Type: application/json\r\n");
    assert!(status(a, &ok).contains("200"), "a local JSON call is served");
    assert!(status(a, &format!("{ok}Origin: http://evil.example\r\n")).contains("403"));
    assert!(
        status(a, &format!("Host: evil.example:{}\r\nContent-Type: application/json\r\n", a.port())).contains("403")
    );
    assert!(status(a, &format!("Host: {a}\r\nContent-Type: text/plain\r\n")).contains("415"));
    assert!(status(a, &format!("Host: {a}\r\n")).contains("415"));
    assert!(
        status(a, &format!("Host: localhost:{}\r\nContent-Type: application/json; charset=utf-8\r\n", a.port()))
            .contains("200")
    );
}

// review 4: with cookie authentication only the cookie's Basic credentials are served.
#[test]
fn cookie_authentication() {
    let dir = temp_dir("regress-c-cookie");
    let node = open(&dir);
    let line = nb_node::rpc::write_cookie(&dir.join(".cookie")).expect("cookie");
    assert!(line.starts_with("__cookie__:") && line.len() == 11 + 64);
    let rpc = node.start_rpc_auth("127.0.0.1:0".parse().unwrap(), Some(&line)).expect("rpc");
    let a = rpc.addr;
    let base = format!("Host: {a}\r\nContent-Type: application/json\r\n");
    assert!(status(a, &base).contains("401"));
    assert!(
        status(a, &format!("{base}Authorization: Basic {}\r\n", nb_node::rpc::base64(b"__cookie__:wrong")))
            .contains("401")
    );
    let auth = format!("{base}Authorization: Basic {}\r\n", nb_node::rpc::base64(line.as_bytes()));
    assert!(status(a, &auth).contains("200"));
    assert_eq!(nb_node::rpc::base64(b"foobar"), "Zm9vYmFy");
    assert_eq!(nb_node::rpc::base64(b"fooba"), "Zm9vYmE=");
}
