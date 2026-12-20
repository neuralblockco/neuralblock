#!/bin/bash
# NeuralHash v1.1: regenerates the profiles with scripts/profile.py, rebuilds the C reference, regenerates
# vectors/neuralhash/R.txt, R_s1.txt, R_s2.txt, R_trace.txt, units.txt, R_bind.txt and R_101.txt and compares them byte for byte
# with the pinned files (S6.txt and S6_bind.txt too when S6=1: about 12 minutes of CPU and 4-5 GB of memory; testnet's
# P6.txt and P6_bind.txt when P6=1, and their oracle runs when ORACLE_FULL=1), then has the independent Python
# oracle (pow/oracle/neuralhash_oracle.py) produce the files again and compares those too.
# SKIP_ORACLE=1 runs only the C part. BUILD=DIR puts binaries and regenerated files in DIR (default: build).
set -euo pipefail
cd "$(dirname "$0")/../.."
BUILD="${BUILD:-build}"
CC="${CC:-cc}"
mkdir -p "$BUILD"
V=vectors/neuralhash
python3 -B -I scripts/profile.py R > "$BUILD/profile_R.txt"
python3 -B -I scripts/profile.py R --stack 4 > "$BUILD/profile_R_stack4.txt"
python3 -B -I scripts/profile.py R --lanes 2 > "$BUILD/profile_R_lanes2.txt"
for p in profile_R profile_R_stack4 profile_R_lanes2; do cmp "$BUILD/$p.txt" "$V/$p.txt"; done
python3 -B -I scripts/profile.py S6 > "$BUILD/profile_S6.txt"
cmp "$BUILD/profile_S6.txt" params/mainnet/profile_S6.txt
# testnet's profiles: P6 and its stacked P24 at 1-128 lanes
python3 -B -I scripts/profile.py P6 > "$BUILD/profile_P6.txt"
cmp "$BUILD/profile_P6.txt" params/testnet/profile_P6.txt
for k in 1 2 4 8 16 32 64 128; do
  python3 -B -I scripts/profile.py P6 --stack 24 --lr 7e-5 --lanes $k > "$BUILD/profile_P24_lanes$k.txt"
  cmp "$BUILD/profile_P24_lanes$k.txt" params/testnet/profile_P24_lanes$k.txt
done
echo "PASS scripts/profile.py reproduces the pinned profiles"
SRC="pow/tests/gen_neuralhash_vectors.c pow/ref/neuralhash.c pow/ref/chacha8.c pow/ref/blake3_min.c"
$CC -std=c11 -O2 -Wall -Wextra -Werror -Ipow/ref $SRC -o "$BUILD/gen_neuralhash_vectors"
G="$BUILD/gen_neuralhash_vectors"
P3="$V/profile_R.txt $V/profile_R_stack4.txt $V/profile_R_lanes2.txt"
for v in R R_s1 R_s2; do
  $G $v $P3 2>/dev/null > "$BUILD/$v.regen.txt"
  cmp "$BUILD/$v.regen.txt" "$V/$v.txt"
done
$G trace $P3 2>/dev/null > "$BUILD/R_trace.regen.txt"
cmp "$BUILD/R_trace.regen.txt" "$V/R_trace.txt"
$G units 2>/dev/null > "$BUILD/units.regen.txt"
cmp "$BUILD/units.regen.txt" "$V/units.txt"
$G R_bind "$V/profile_R.txt" "$V/profile_R_stack4.txt" 2>/dev/null > "$BUILD/R_bind.regen.txt"
cmp "$BUILD/R_bind.regen.txt" "$V/R_bind.txt"
# 1.01 state roots, coded update, download cap, ledger step and fetched bound sum. The first run on a machine with
# the C toolchain writes the file (to be pinned in the integer NeuralHash rules after the oracle reproduces it).
$G R_101 "$V/profile_R.txt" "$V/profile_R_lanes2.txt" 2>/dev/null > "$BUILD/R_101.regen.txt"
if [ -f "$V/R_101.txt" ]; then
  cmp "$BUILD/R_101.regen.txt" "$V/R_101.txt"
else
  cp "$BUILD/R_101.regen.txt" "$V/R_101.txt"
  echo "NOTE wrote $V/R_101.txt (not pinned yet): sha256 $(python3 -B -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$V/R_101.txt")"
fi
if [ "${S6:-0}" = "1" ]; then
  $G S6 params/mainnet/profile_S6.txt 2>/dev/null > "$BUILD/S6.regen.txt"
  cmp "$BUILD/S6.regen.txt" "$V/S6.txt"
  $G S6_bind params/mainnet/profile_S6.txt 2>/dev/null > "$BUILD/S6_bind.regen.txt"
  cmp "$BUILD/S6_bind.regen.txt" "$V/S6_bind.txt"
fi
# P6=1: testnet's P6 files (a few minutes of CPU with the C reference)
if [ "${P6:-0}" = "1" ]; then
  $G P6 params/testnet/profile_P6.txt 2>/dev/null > "$BUILD/P6.regen.txt"
  cmp "$BUILD/P6.regen.txt" "$V/P6.txt"
  $G P6_bind params/testnet/profile_P6.txt 2>/dev/null > "$BUILD/P6_bind.regen.txt"
  cmp "$BUILD/P6_bind.regen.txt" "$V/P6_bind.txt"
  echo "PASS C reference reproduces $V/P6.txt, P6_bind.txt"
fi
echo "PASS C reference reproduces $V/{R,R_s1,R_s2,R_trace,units,R_bind,R_101}.txt${S6:+ and S6.txt, S6_bind.txt}"
if [ "${SKIP_ORACLE:-0}" != "1" ]; then
  O="python3 -B -I pow/oracle/neuralhash_oracle.py"
  $O --selftest | tail -1
  $O --variant R --profile "$V/profile_R.txt" --out "$BUILD/R.oracle.txt" --trace-out "$BUILD/R_trace.oracle.txt" 2>/dev/null
  $O --variant R_s1 --profile "$V/profile_R.txt" --out "$BUILD/R_s1.oracle.txt" 2>/dev/null
  $O --variant R_s2 --profile "$V/profile_R.txt" --out "$BUILD/R_s2.oracle.txt" 2>/dev/null
  $O --variant R_bind --profile "$V/profile_R.txt" --out "$BUILD/R_bind.oracle.txt" 2>/dev/null
  $O --variant R_101 --profile "$V/profile_R.txt" --out "$BUILD/R_101.oracle.txt" 2>/dev/null
  $O --units-out "$BUILD/units.oracle.txt"
  for f in R R_s1 R_s2 R_trace units R_bind R_101; do cmp "$BUILD/$f.oracle.txt" "$V/$f.txt"; done
  echo "PASS Python oracle reproduces $V/{R,R_s1,R_s2,R_trace,units,R_bind,R_101}.txt"
  # ORACLE_FULL=1: the oracle also writes the full-size files (P6: about 40 minutes per file on one core)
  if [ "${ORACLE_FULL:-0}" = "1" ]; then
    for f in P6 P6_bind; do
      $O --variant $f --profile params/testnet/profile_P6.txt --out "$BUILD/$f.oracle.txt" 2>/dev/null
      cmp "$BUILD/$f.oracle.txt" "$V/$f.txt"
    done
    echo "PASS Python oracle reproduces $V/P6.txt, P6_bind.txt"
  fi
fi
echo "NEURALHASH VECTORS PASSED"
