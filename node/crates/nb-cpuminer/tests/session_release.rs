use nb_cpuminer::{datasets, start_verifying};
use nb_pow::neuralhash::eval::ReferenceEngine;
use std::{
    net::TcpListener,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

#[test]
fn idle_verifier_releases_backend_after_reconnect() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let backend = Arc::new(ReferenceEngine);
    for _ in 0..128 {
        let miner = start_verifying(
            listener.local_addr().unwrap(),
            "test",
            0,
            datasets(vec![]),
            Some(backend.clone()),
            |_| vec![],
        )
        .unwrap();
        let (client, _) = listener.accept().unwrap();
        drop(client);
        miner.stop();
        let end = Instant::now() + Duration::from_secs(2);
        while Arc::strong_count(&backend) > 1 && Instant::now() < end {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(Arc::strong_count(&backend), 1);
    }
}
