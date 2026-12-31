// Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
//! JSON-RPC client of the wallet: one HTTP/1.1 POST
//! per call, each on a new TCP connection.
//!
//! The node answers every request with status 200 and a `Content-Length` body
//! whose `error` member carries the failure, then closes the connection. The
//! client therefore reads to end of stream and never inspects the status line;
//! chunked bodies and keep-alive are not supported.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use nb_json::Value;

#[derive(Clone)]
pub struct RpcClient {
    url: String,
    host: SocketAddr,
    /// `Authorization` header value with cookie authentication (`nb-node --rpc-cookie`).
    auth: Option<String>,
}

impl std::fmt::Debug for RpcClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RpcClient").field("host", &self.host).finish_non_exhaustive()
    }
}

impl RpcClient {
    /// Accepts `http://127.0.0.1:7352` or `127.0.0.1:7352`; a path or another
    /// scheme is an error.
    pub fn new(url: impl Into<String>) -> Result<RpcClient, String> {
        let url = url.into();
        let host = url.strip_prefix("http://").unwrap_or(&url).trim_end_matches('/').to_string();
        if host.is_empty() || host.contains('/') {
            return Err("rpc url must be http://host:port".into());
        }
        // Connect to the same numeric address we checked. Pin localhost without DNS.
        let host = host.strip_prefix("localhost:").map(|p| format!("127.0.0.1:{p}")).unwrap_or(host);
        let host: SocketAddr = host
            .parse()
            .map_err(|_| "wallet RPC requires a loopback address and port; use an SSH tunnel for remote nodes")?;
        if !host.ip().is_loopback() || host.port() == 0 {
            return Err("wallet RPC requires loopback; forward the remote port over SSH".into());
        }
        Ok(RpcClient { url, host, auth: None })
    }

    /// Authenticates every call with the node's cookie file (`<datadir>/.cookie` of `nb-node --rpc-cookie`).
    pub fn with_cookie_file(mut self, path: &std::path::Path) -> Result<RpcClient, String> {
        let line = std::fs::read_to_string(path).map_err(|e| format!("cookie {}: {e}", path.display()))?;
        let line = line.trim();
        if !line.starts_with("__cookie__:") {
            return Err(format!("cookie {}: not a cookie file", path.display()));
        }
        self.auth = Some(format!("Basic {}", base64(line.as_bytes())));
        Ok(self)
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    /// Returns the `result` member. A JSON-RPC error becomes `"message (code N)"`.
    /// Reads and writes time out after 30 s; the connect has no timeout of its
    /// own.
    pub fn call(&self, method: &str, params: Vec<Value>) -> Result<Value, String> {
        self.call_timeout(method, params, Duration::from_secs(30))
    }

    /// [`RpcClient::call`] with another read and write timeout (`askmodel` can take minutes on a CPU).
    pub fn call_timeout(&self, method: &str, params: Vec<Value>, timeout: Duration) -> Result<Value, String> {
        let mut request = BTreeMap::new();
        request.insert("jsonrpc".to_string(), Value::String("1.0".into()));
        request.insert("id".to_string(), Value::Number(1));
        request.insert("method".to_string(), Value::String(method.into()));
        request.insert("params".to_string(), Value::Array(params));
        let body = Value::Object(request).to_string();
        let mut stream = TcpStream::connect(self.host).map_err(|e| format!("connect {}: {e}", self.host))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let head = format!(
            "POST / HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.auth.as_ref().map(|a| format!("Authorization: {a}\r\n")).unwrap_or_default(),
            body.len()
        );
        stream.write_all(head.as_bytes()).map_err(|e| e.to_string())?;
        stream.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
        stream.flush().map_err(|e| e.to_string())?;
        let mut response = Vec::new();
        stream.read_to_end(&mut response).map_err(|e| e.to_string())?;
        let text = String::from_utf8(response).map_err(|_| "response is not utf8".to_string())?;
        let (_, body) = text.split_once("\r\n\r\n").ok_or("response has no body")?;
        let value = nb_json::parse(body).map_err(|e| e.to_string())?;
        if let Some(error) = value.get("error")
            && !error.is_null()
        {
            let message = error.get("message").and_then(Value::as_str).unwrap_or("rpc error");
            let code = error.get("code").and_then(Value::as_i64).unwrap_or(0);
            return Err(format!("{message} (code {code})"));
        }
        value.get("result").cloned().ok_or_else(|| "response has no result".to_string())
    }

    pub fn block_count(&self) -> Result<u64, String> {
        self.call("getblockcount", vec![])?.as_u64().ok_or_else(|| "block count is not an integer".to_string())
    }

    pub fn block_hash(&self, height: u32) -> Result<String, String> {
        self.call("getblockhash", vec![Value::Number(height as i64)])?
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| "block hash is not a string".to_string())
    }

    pub fn block_hex(&self, hash: &str) -> Result<String, String> {
        self.call("getblock", vec![Value::String(hash.to_string())])?
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| "block is not a string".to_string())
    }

    pub fn send_raw_transaction(&self, hex: &str) -> Result<String, String> {
        self.call("sendrawtransaction", vec![Value::String(hex.to_string())])?
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| "transaction id is not a string".to_string())
    }
}

/// Standard base64 (RFC 4648, with padding): the HTTP Basic credentials.
fn base64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = ((c[0] as u32) << 16) | ((*c.get(1).unwrap_or(&0) as u32) << 8) | (*c.get(2).unwrap_or(&0) as u32);
        for k in 0..4 {
            out.push(if k <= c.len() { A[(n >> (18 - 6 * k)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // The URL reduces to host:port; a path is refused.
    #[test]
    fn url_parsing() {
        let c = RpcClient::new("http://127.0.0.1:8332").unwrap();
        assert_eq!(c.host.to_string(), "127.0.0.1:8332");
        assert_eq!(RpcClient::new("localhost:8332").unwrap().host, c.host);
        assert!(RpcClient::new("[::1]:8332").is_ok());
        for invalid in ["192.0.2.1:7352", "example.org:7352", "127.0.0.1:0", "0.0.0.0:7352"] {
            assert!(RpcClient::new(invalid).is_err());
        }
        assert!(RpcClient::new("http://127.0.0.1:8332/path").is_err());
    }

    // RFC 4648 test vectors of the Basic credentials encoding.
    #[test]
    fn base64_vectors() {
        for (i, o) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(i.as_bytes()), o);
        }
    }
}
