//! `askmodel` and `getmodelstats` end to end over the JSON-RPC server, on regtest (profile R: 512 ids, so the plain-text
//! prompt), with a small BPE tokenizer whose ids fit the model. One test: the model access is configured once per
//! process.

mod common;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};

use common::{extend, open, temp_dir};
use nb_json::Value;

/// One request per connection, as the server expects (`Connection: close`).
fn call(addr: SocketAddr, method: &str, params: Vec<Value>) -> Value {
    let mut req = BTreeMap::new();
    req.insert("jsonrpc".to_string(), Value::String("1.0".into()));
    req.insert("id".to_string(), Value::Number(7));
    req.insert("method".to_string(), Value::String(method.into()));
    req.insert("params".to_string(), Value::Array(params));
    let body = Value::Object(req).to_string();
    let mut stream = TcpStream::connect(addr).expect("connect");
    let head = format!(
        "POST / HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).unwrap();
    stream.write_all(body.as_bytes()).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    let text = String::from_utf8(response).unwrap();
    let (_, body) = text.split_once("\r\n\r\n").expect("http body");
    nb_json::parse(body).expect("json response")
}

fn error_code(response: &Value) -> Option<i64> {
    response.get("error").and_then(|e| e.get("code")).and_then(Value::as_i64)
}

fn obj(fields: &[(&str, Value)]) -> Value {
    Value::Object(fields.iter().map(|(k, v)| (k.to_string(), v.clone())).collect())
}

const TOKENIZER: &str = r#"{"model": {"type": "BPE", "vocab": {"h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "he": 5,
    "ll": 6, "hell": 7, "hello": 8, "Ġh": 9, "u": 10, "s": 11, "r": 12, ":": 13, "a": 14, "i": 15, "t": 16, "n": 17,
    "Ċ": 18, "y": 19, "m": 20, "w": 21, "?": 22, "c": 23, "k": 24},
    "merges": ["h e", "l l", "he ll", "hell o", "Ġ h"]},
    "added_tokens": []}"#;

// The model RPC methods answer on a chain's tip model: askmodel returns an answer with its size, height and model root;
// bad parameters are refused with JSON-RPC errors, not panics; getmodelstats reports size, training and the next event.
#[test]
fn askmodel_and_getmodelstats_answer_over_rpc() {
    let dir = temp_dir("model-rpc");
    // The tokenizer sits beside the data directory (temp_dir only names a path; the node creates its own directory).
    let path = dir.with_extension("tokenizer.json");
    std::fs::write(&path, TOKENIZER).unwrap();
    nb_node::rpc_model::configure(nb_node::rpc_model::AccessConfig { tokenizer: Some(path), ..Default::default() });
    let node = open(&dir);
    extend(&node, 3, 600);
    let rpc = node.start_rpc("127.0.0.1:0".parse().unwrap()).expect("rpc");

    // A question as a plain string, then as an object with a seed: answers come back with the tip's model.
    let r = call(rpc.addr, "askmodel", vec![Value::String("hello".into()), Value::Number(8)]);
    assert_eq!(error_code(&r), None, "{r}");
    let a = r.get("result").expect("result");
    assert!(a.get("answer").and_then(Value::as_str).is_some(), "{r}");
    let tokens = a.get("tokens").and_then(Value::as_i64).unwrap();
    assert!((1..=8).contains(&tokens), "{r}");
    assert_eq!(a.get("height").and_then(Value::as_i64), Some(3));
    assert_eq!(a.get("model_root").and_then(Value::as_str).map(str::len), Some(64));
    assert!(a.get("size").and_then(Value::as_str).is_some());
    let ask = |seed: i64| {
        call(
            rpc.addr,
            "askmodel",
            vec![obj(&[
                ("question", Value::String("hello hello".into())),
                ("max_tokens", Value::Number(6)),
                ("seed", Value::Number(seed)),
            ])],
        )
    };
    let (x, y) = (ask(42), ask(42));
    assert_eq!(error_code(&x), None, "{x}");
    assert_eq!(
        x.get("result").and_then(|v| v.get("answer")).and_then(Value::as_str),
        y.get("result").and_then(|v| v.get("answer")).and_then(Value::as_str),
        "the same seed gives the same answer"
    );

    // Bad input: each an error answer.
    let bad = [
        vec![],                                                                                  // no question
        vec![Value::Number(5)],                                                                  // not a question
        vec![obj(&[("max_tokens", Value::Number(4))])],                                          // question missing
        vec![Value::String("hello".into()), Value::Number(0)],                                   // max_tokens below 1
        vec![Value::String("hello".into()), Value::Number(5_000)], // max_tokens above 2,048
        vec![Value::String("h".repeat(70_000))],                   // over 64 KiB
        vec![obj(&[("question", Value::String("hello".into())), ("lane", Value::Number(3))])], // no such lane
        vec![obj(&[("question", Value::String("hello".into())), ("height", Value::Number(1))])], // not the tip
    ];
    for params in bad {
        let r = call(rpc.addr, "askmodel", params.clone());
        assert!(error_code(&r).is_some(), "refused: {params:?} -> {r}");
    }

    // getmodelstats: size, training so far and the next growth event.
    let s = call(rpc.addr, "getmodelstats", vec![]);
    assert_eq!(error_code(&s), None, "{s}");
    let s = s.get("result").expect("result");
    for k in ["params_total", "params_active", "layers", "width", "lanes", "steps", "height", "tokens_trained"] {
        assert!(s.get(k).and_then(Value::as_i64).is_some(), "getmodelstats {k}: {s}");
    }
    assert_eq!(s.get("height").and_then(Value::as_i64), Some(3));
    assert!(s.get("size").and_then(Value::as_str).is_some());
    assert!(s.get("next_event").and_then(|e| e.get("kind")).and_then(Value::as_str).is_some(), "{s}");

    drop(rpc);
    drop(node);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(dir.with_extension("tokenizer.json"));
}
