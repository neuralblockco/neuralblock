#!/bin/bash
# Builds the NeuralHash v1.1 device path and its test harness into $BUILD (default build/cuda).
#   bash pow/cuda/build.sh cuda    nvcc: libnbcuda.a, test_cuda and test_cuda_neg (negative control). CUDA_ARCHS
#                                  (default "61 75 80 86 89 90 100 120") gives the SASS targets, plus compute_<last>
#                                  PTX for JIT on newer devices. Needs CUDA 12.8 or 12.9 (sm_100/sm_120 need 12.8+,
#                                  sm_61 is gone in 13.0). NBG_S6=1 embeds the S6 vectors in the self-test.
#   bash pow/cuda/build.sh emu     the same sources as plain C++ on the host (no GPU): test_emu
#   bash pow/cuda/build.sh ubsan   emu with -fsanitize=undefined (trap on any UB): test_ubsan. Rebuild and rerun it
#                                  after every change that narrows a type or a shift.
#   bash pow/cuda/build.sh ptx     device-side syntax and semantic check with clang's NVPTX back end (no CUDA
#                                  toolkit needed; a stub runtime header): every kernel instantiated for sm_61, sm_75,
#                                  sm_80, sm_89 and sm_120, PTX written to $BUILD/ptx (not assembled: no ptxas here),
#                                  plus a host-pass syntax check of the CUDA build's host code
#   bash pow/cuda/build.sh emucheck   the emulator's own robustness: an emu build with the embedded S6 data (NBG_S6=1)
#                                  runs units with NBG_EMU_THREADS = 1, 2, 3, 4, 8, 16 and vectors R threaded (Linux
#                                  places each thread's static TLS on its stack: this catches oversized TLS and
#                                  emulation stacks)
#   bash pow/cuda/build.sh resources  compile-only register / spill / shared-memory gate (nvcc + ptxas + cuobjdump, no
#                                  GPU): neuralhash_cuda.cu per architecture of CUDA_ARCHS (default all eight; NB_JOBS
#                                  parallel compiles, default 4) into $BUILD/res, then scripts/gpu/resources.py (fails on
#                                  spills, local memory, stack outside cold paths, registers beyond the launch bounds,
#                                  static shared memory beyond 48 KB) and scripts/gpu/sass_mix.py (instruction mix of each
#                                  GEMM's inner loop; fails above 8 non-IMMA instructions per IMMA or any LDL/STL)
set -euo pipefail
cd "$(dirname "$0")/../.."
MODE="${1:-cuda}"
BUILD="${BUILD:-build/cuda}"
mkdir -p "$BUILD"
CC="${CC:-cc}"
SRC="pow/cuda/neuralhash_cuda.cu pow/cuda/selftest_cuda.cu"
S6DEF=""
if [ "${NBG_S6:-0}" = "1" ]; then S6DEF="-DNBG_SELFTEST_S6"; fi
# test harness builds may skip the S6 vectors at run time (NBG_SKIP_S6); nb-pow release builds never can
S6DEF="$S6DEF -DNBG_ALLOW_SKIP_S6"
# Counters of the attention backward's exact fallbacks (test_cuda attnstats): always in the host test builds; in CUDA
# builds with NBG_ATTN_STATS=1 (they add atomics: never for timing or production).
if [ "${NBG_ATTN_STATS:-0}" = "1" ] || [ "$MODE" = emu ] || [ "$MODE" = ubsan ]; then S6DEF="$S6DEF -DNBG_ATTN_STATS"; fi
# NBG_H2_PL=1: head pass 2 also on the 128 x 256 tile (NBG_PTILE=llll; it spills, measurement only)
if [ "${NBG_H2_PL:-0}" = "1" ]; then S6DEF="$S6DEF -DNBG_H2_PL"; fi
# Every build of this script is a test or benchmark tool: the result-affecting knobs (NBG_KERNEL, NBG_DW_BENCH,
# NBG_SUM_LIMIT) are read; the node and miners (nb-pow's build.rs) never define it, so their environment cannot
# change a result.
S6DEF="$S6DEF -DNBG_TEST_KNOBS"
# The reference's vector generator, compiled unmodified for the self-test: its attempts, calibration, profile loading,
# output and exit go to the device hooks of selftest_cuda.cu.
GENDEF="-Dnh_attempt_ex=nbg_gen_attempt_ex -Dnh_attempt=nbg_gen_attempt -Dnh_calibrate=nbg_gen_calibrate \
  -Dnh_profile_load=nbg_gen_profile_load -Dmain=nbg_gen_main -Dfprintf=nbg_gen_fprintf -Dfflush=nbg_gen_fflush \
  -Dexit=nbg_gen_exit -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0"
ref_objs() { # $1 = extra C flags
  for f in neuralhash chacha8 blake3_min; do $CC -std=c11 -O2 -Wall -Wextra $1 -c pow/ref/$f.c -o "$BUILD/$f$2.o"; done
  $CC -std=c11 -O2 -Wall -Wextra $1 $GENDEF -c pow/tests/gen_neuralhash_vectors.c -o "$BUILD/gen_dev$2.o"
  REF="$BUILD/neuralhash$2.o $BUILD/chacha8$2.o $BUILD/blake3_min$2.o $BUILD/gen_dev$2.o"
}
if [ "$MODE" = emu ]; then
  ref_objs "" ""
  ${CXX:-c++} -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -pthread $S6DEF -x c++ $SRC pow/cuda/test_cuda.cu -x none $REF \
    -o "$BUILD/test_emu"
  echo "built $BUILD/test_emu"
  exit 0
fi
if [ "$MODE" = emucheck ]; then
  ref_objs "" ""
  ${CXX:-c++} -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -pthread -DNBG_SELFTEST_S6 -DNBG_TEST_KNOBS -x c++ $SRC pow/cuda/test_cuda.cu \
    -x none $REF -o "$BUILD/test_emu_s6"
  rc=0
  for t in 1 2 3 4 8 16; do
    if (cd "$BUILD" && NBG_EMU_THREADS=$t ./test_emu_s6 units > /dev/null 2>&1); then echo "emucheck: units, $t threads: ok"
    else echo "emucheck: units, $t threads: FAIL"; rc=1; fi
  done
  if (cd "$BUILD" && NBG_EMU_THREADS=4 NBG_KERNEL=tc ./test_emu_s6 vectors R 2>&1 | grep -q "^PASS R"); then echo "emucheck: vectors R, 4 threads: ok"
  else echo "emucheck: vectors R, 4 threads: FAIL"; rc=1; fi
  exit $rc
fi
if [ "$MODE" = ubsan ]; then
  U="-fsanitize=undefined -fno-sanitize-recover=undefined"
  ref_objs "$U" "_u"
  ${CXX:-c++} -std=c++17 -O1 -g -Wall -pthread $U $S6DEF -x c++ $SRC pow/cuda/test_cuda.cu -x none $REF \
    -o "$BUILD/test_ubsan"
  echo "built $BUILD/test_ubsan"
  exit 0
fi
if [ "$MODE" = resources ]; then
  R="$BUILD/res"
  mkdir -p "$R"
  JOBS="${NB_JOBS:-4}"
  pids=""
  n=0
  for a in ${CUDA_ARCHS:-61 75 80 86 89 90 100 120}; do
    (
      o="$R/neuralhash_sm$a.o"
      nvcc -std=c++17 -O3 --extended-lambda -Wno-deprecated-gpu-targets -Xcompiler -Wall $S6DEF \
        -gencode arch=compute_$a,code=sm_$a -Xptxas -v,-warn-spills,-warn-lmem-usage --resource-usage \
        -c pow/cuda/neuralhash_cuda.cu -o "$o" > "$R/ptxas_sm$a.log" 2>&1 || { echo "nvcc failed for sm_$a"; tail -30 "$R/ptxas_sm$a.log"; exit 1; }
      cuobjdump --dump-resource-usage "$o" > "$R/res_sm$a.txt"
      cuobjdump -sass "$o" > "$R/sass_sm$a.txt"
      echo "sm_$a compiled"
    ) &
    pids="$pids $!"
    n=$((n + 1))
    if [ $((n % JOBS)) -eq 0 ]; then for p in $pids; do wait $p; done; pids=""; fi
  done
  for p in $pids; do wait $p; done
  rc=0
  python3 scripts/gpu/resources.py "$R" || rc=1
  python3 scripts/gpu/sass_mix.py "$R" || rc=1
  exit $rc
fi
if [ "$MODE" = ptx ]; then
  CLANG="${CLANG:-$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v clang++)}"
  mkdir -p "$BUILD/ptx"
  for a in 61 75 80 89 120; do
    "$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch=sm_$a -nocudainc -nocudalib -std=c++17 -O2 \
      -include pow/cuda/stub/cuda_stub.h -Ipow/cuda/stub -Wno-unknown-cuda-version -Xclang -target-feature -Xclang +ptx87 -S \
      pow/cuda/neuralhash_cuda.cu -o "$BUILD/ptx/neuralhash_sm$a.ptx"
    echo "sm_$a: $(grep -c '^.visible .entry' "$BUILD/ptx/neuralhash_sm$a.ptx") kernels," \
      "$(grep -c 'mma.sync' "$BUILD/ptx/neuralhash_sm$a.ptx") mma.sync, $(grep -c 'ldmatrix' "$BUILD/ptx/neuralhash_sm$a.ptx") ldmatrix," \
      "$(grep -c 'dp4a' "$BUILD/ptx/neuralhash_sm$a.ptx") dp4a, $(grep -c 'cp.async' "$BUILD/ptx/neuralhash_sm$a.ptx") cp.async"
  done
  for f in neuralhash_cuda selftest_cuda test_cuda; do # host pass of the CUDA build (streams, graphs, launches)
    "$CLANG" -x cuda --cuda-host-only --cuda-gpu-arch=sm_89 -nocudainc -nocudalib -std=c++17 -fsyntax-only \
      -include pow/cuda/stub/cuda_stub.h -Ipow/cuda/stub -Wno-unknown-cuda-version pow/cuda/$f.cu
    echo "host pass: $f.cu ok"
  done
  exit 0
fi
ref_objs "" ""
GEN=""
LAST=""
for a in ${CUDA_ARCHS:-61 75 80 86 89 90 100 120}; do GEN="$GEN -gencode arch=compute_$a,code=sm_$a"; LAST=$a; done
GEN="$GEN -gencode arch=compute_$LAST,code=compute_$LAST"
NVFLAGS="-std=c++17 -O3 --extended-lambda -Xptxas -warn-spills -Wno-deprecated-gpu-targets -Xcompiler -Wall $GEN $S6DEF"
OBJ=""
for s in $SRC; do
  o="$BUILD/$(basename "$s" .cu).cu.o"
  log="$BUILD/$(basename "$s" .cu).nvcc.log"
  rm -f "$o" # a failed compile must not leave an older object in its place
  nvcc $NVFLAGS ${NB_PTXAS_V:+-Xptxas -v} -c "$s" -o "$o" > "$log" 2>&1 || true
  grep -E "error" "$log" | grep -v "spill" || true          # every error, unfiltered
  grep -E "warning|spill|Used [0-9]+ registers" "$log" | sort | uniq -c | sort -rn | head -60 || true
  test -f "$o" || { echo "nvcc failed for $s; last lines:"; tail -40 "$log"; exit 1; }
  OBJ="$OBJ $o"
done
ar rcs "$BUILD/libnbcuda.a" $OBJ $REF
nvcc $NVFLAGS pow/cuda/test_cuda.cu "$BUILD/libnbcuda.a" -o "$BUILD/test_cuda"
# negative control: a deliberately wrong clip; its self-test must fail
nvcc $NVFLAGS -DNBG_NEGATIVE_CONTROL pow/cuda/neuralhash_cuda.cu pow/cuda/selftest_cuda.cu pow/cuda/test_cuda.cu $REF \
  -o "$BUILD/test_cuda_neg"
echo "built $BUILD/libnbcuda.a, $BUILD/test_cuda and $BUILD/test_cuda_neg"
