#![cfg(target_os = "linux")]
mod common;
use nb_node::{Node, NodeConfig, NodeError};
use nb_pow::neuralhash::{Profile, State};
use std::{env, fs, process::Command};

#[test]
fn ledger_disk_policy() {
    const KEY: &str = "NB_LEDGER_CACHE_DIR";
    if let Some(case) = env::var_os("NB_TEST_DISK_CASE") {
        let dir = env::current_dir().unwrap().join("store");
        let node = Node::open(NodeConfig {
            network: common::test_network(),
            data_dir: dir.clone(),
            verify_pow: true,
            ledger: true,
        });
        if case == "reject" {
            // Either the disk-cache probe refused a RAM fallback, or the path could not be made a directory
            // (a plain file sits there): both keep the node from opening, and neither creates the data dir.
            assert!(
                matches!(node,Err(NodeError::Io(ref s)) if s.contains("Refusing RAM fallback") || s.contains("ledger cache dir"))
            );
            assert!(!dir.exists());
            return;
        }
        let _node = node.unwrap();
        let p = Profile::parse(include_str!("../../../../params/regtest/profile_R.txt")).unwrap();
        let w = State::empty_weights(p);
        assert!(w.disk_backed());
        w.cool_weights();
        if case == "lost" {
            fs::rename("scratch", "retired").unwrap();
            std::thread::spawn(move || drop(w.clone())).join().unwrap();
            panic!("cache loss was ignored");
        }
        assert!(w.clone().disk_backed());
        return;
    }
    let base = env::var_os(KEY).map(std::path::PathBuf::from).unwrap_or_else(env::temp_dir);
    let root = base.canonicalize().unwrap().join(format!("nb-policy-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for (i, (case, cache)) in [
        ("reject", None),
        ("reject", Some("")),
        ("ok", Some("missing")),
        ("reject", Some("file")),
        ("reject", Some("/dev/shm")),
        ("ok", Some("scratch")),
        ("lost", Some("scratch")),
    ]
    .into_iter()
    .enumerate()
    {
        let dir = root.join(i.to_string());
        fs::create_dir_all(dir.join("scratch")).unwrap();
        fs::write(dir.join("file"), b"x").unwrap();
        let mut cmd = Command::new(env::current_exe().unwrap());
        cmd.current_dir(&dir)
            .args(["--exact", "ledger_disk_policy", "--nocapture"])
            .env("NB_TEST_DISK_CASE", case)
            .env_remove(KEY);
        if let Some(path) = cache {
            cmd.env(KEY, path);
        }
        let out = cmd.output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        if case == "lost" {
            assert_eq!(out.status.code(), Some(1), "{err}");
            assert!(err.contains("fatal ledger cache allocate failure"), "{err}");
        } else {
            assert!(out.status.success(), "{case} {cache:?}: {err}");
        }
        println!("PASS {case} {cache:?}");
    }
    fs::remove_dir_all(root).unwrap();
}
