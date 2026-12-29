#!/bin/bash
# Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
# Release build: source paths (the repository, the dependencies and the toolchain) are mapped to fixed prefixes. On Linux
# this makes nb-node, nb-wallet and nb-miner-cpu byte-identical between builds; Windows binaries are not yet.
# Usage: scripts/release-build.sh            (the binaries are in node/target/release, or in $CARGO_TARGET_DIR)
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# cargo needs native paths in --remap-path-prefix; cygpath converts them under Git Bash on Windows
native() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }
# the last matching prefix wins: the general one first
flags=""
for pair in "$HOME=/home" "${RUSTUP_HOME:-$HOME/.rustup}=/rustup" "${CARGO_HOME:-$HOME/.cargo}=/cargo" "$root=/src"; do
  flags="$flags --remap-path-prefix=$(native "${pair%=*}")=${pair##*=}"
done
# NB_TARGET picks a target triple (Windows: x86_64-pc-windows-gnu); the binaries are then in node/target/$NB_TARGET/release.
# RUSTFLAGS replaces node/.cargo/config.toml, so the static linking of Windows is repeated here
target="${NB_TARGET:-$(rustc -vV | sed -n 's/^host: //p')}"
case "$target" in *windows-gnu) flags="$flags -C target-feature=+crt-static -C link-arg=-static" ;; esac
cd "$root/node"
# NB_CARGO_ARGS replaces the default (the whole workspace), e.g. the CUDA build:
#   NB_CARGO_ARGS="-p nb-node -p nb-gpuminer --features nb-node/cuda,nb-gpuminer/cuda"
# shellcheck disable=SC2086
RUSTFLAGS="$flags" cargo build --release --locked ${NB_TARGET:+--target "$NB_TARGET"} ${NB_CARGO_ARGS:-}
