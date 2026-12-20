//! `nb-miner-gpu --node HOST:PORT (--data DIR [--context T] | --regtest) [--devices 0,1,...] [--kernel tc|dp4a]
//!  [--workers N] [--batch N] [--reserve-mib N] [--audit-every N] [--lane L]` and
//! `nb-miner-gpu --selftest [--devices 0,1,...]`
//!
//! The GPU miner of the work service. Every listed device (all by default) is self-tested at start on every kernel
//! path it has, in parallel; a device that fails is refused and the others mine. Prints a status line every 10 s
//! (attempts per second per device, shares, blocks, re-checks and audits). SIGINT or SIGTERM stops it cleanly: the
//! workers finish their batch, the device memory is freed and the connection is closed.
//!
//! Exit code: 0 after a passing `--selftest` or a stop by signal, 1 when the node closes the connection or cannot be
//! reached, no device is usable or every device went out of service, 2 on a usage error or a build without CUDA.

#[cfg(any(feature = "cuda", feature = "cuda-emu"))]
mod run;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(any(feature = "cuda", feature = "cuda-emu"))]
    std::process::exit(run::run(&args));
    #[cfg(not(any(feature = "cuda", feature = "cuda-emu")))]
    {
        let _ = args;
        eprintln!(
            "nb-miner-gpu was built without CUDA: build it with `cargo build --release -p nb-gpuminer --features cuda`"
        );
        std::process::exit(2);
    }
}
