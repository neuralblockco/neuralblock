#!/usr/bin/env bash
# Run from the repository root with GCC and libgomp. Compare complete outputs.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for test in edge bind; do
    flags=()
    for mode in serial parallel; do
        if [[ $mode == parallel ]]; then flags=(-fopenmp -DNB_PARALLEL_STEP); fi
        gcc -O2 -pthread "${flags[@]}" -Ipow/ref "pow/tests/parallel_$test.c" \
            pow/ref/{neuralhash,blake3_min,chacha8}.c -o "$tmp/$mode"
        "$tmp/$mode" params/mainnet/profile_S6.txt >"$tmp/$mode.out"
    done
    cmp "$tmp/serial.out" "$tmp/parallel.out"
    echo "$test matched"
done
