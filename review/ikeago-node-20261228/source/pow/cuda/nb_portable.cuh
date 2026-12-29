/* Portability layer of the NeuralHash v1.1 CUDA kernels. The same kernel bodies compile with nvcc (one CUDA thread
 * per lane) and as plain C++ on the host (NB_EMU, `build.sh emu`), so the whole decomposition of an attempt, including
 * the tensor-core fragment layouts, is testable without a GPU. Integer arithmetic only.
 *
 * Kernels are written as CTA functors in "phase" form:
 *   TLOOP(NT, tid) { ... }   per thread (loads into shared memory)
 *   WLOOP(NW, w) { ... }     per warp; inside it, LLOOP(l) { ... } per lane, and warp collectives (ldm4, mma_c)
 *   SYNC();                  __syncthreads()
 * On the device each loop runs once for the calling thread (its tid, warp, lane). On the host the loops run over all
 * threads, warps and lanes of the CTA in order, which is one legal interleaving of the CTA (phases are separated by
 * SYNC, and warp collectives see every lane's operands). Values that live in registers across phases are declared
 * with a warp and a lane dimension, WD(NW) and NL: `int acc[WD(8)][NL][...]`, indexed [WI][LI]; on the device both
 * dimensions are 1 and the index is the constant 0, so they stay in registers. */
#pragma once
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef long long i64;
typedef unsigned long long u64;
typedef unsigned int u32;

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <mutex>
#define NB_D __device__ __forceinline__
#define NB_HDM __device__
#define NB_DM __device__ __forceinline__
#define NB_NOINL __device__ __noinline__
#define NB_LAMBDA [=] __device__
#define NB_SMEM __shared__
#define NB_KREG
#define NB_TI(tid) 0
#define TD(n) 1
#define NL 1
#define WD(n) 1
#define TLOOP(NT, tid) for (int tid = (int)threadIdx.x, tid##_once = 0; tid##_once < 1; tid##_once++, (void)tid)
#define WLOOP(NW, w) for (int w = (int)(threadIdx.x >> 5), WI = 0; WI < 1; WI++, (void)w)
#define LLOOP(l) for (int l = (int)(threadIdx.x & 31), LI = 0; LI < 1; LI++, (void)l)
#define SYNC() __syncthreads()
#define NB_UNROLL _Pragma("unroll")
#define NB_NOUNROLL _Pragma("unroll 1")
#else
#define NB_D static inline
#define NB_HDM inline
#define NB_DM inline
#define NB_NOINL inline
#define NB_LAMBDA [=]
#define NB_SMEM static thread_local
#define NB_KREG /* automatic: on the emulation thread's stack (nb_emu_parallel gives workers 64 MB) */
#define NB_TI(tid) (tid)
#define TD(n) (n)
#define NL 32
#define WD(n) (n)
#define TLOOP(NT, tid) for (int tid = 0; tid < (NT); tid++)
#define WLOOP(NW, w) for (int w = 0, WI = 0; w < (NW); w++, WI++)
#define LLOOP(l) for (int l = 0, LI = 0; l < 32; l++, LI++)
#define SYNC() ((void)0)
#define NB_UNROLL
#define NB_NOUNROLL
#endif

#include "nh_scalar.h"

/* "Dead" block exponent: a block with no nonzero entry. It is smaller than every live exponent, so maxima over
 * blocks skip it, and a shift computed against it is clamped (its values are all zero). */
#define EDEAD (-(1 << 28))

/* ------------------------------------------------------------------ atomics (global memory: exact integer ops) */
NB_D void at_maxi(int *p, int v) {
#ifdef __CUDA_ARCH__
    atomicMax(p, v);
#else
    int o = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v > o && !__atomic_compare_exchange_n(p, &o, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
#endif
}
NB_D void at_maxl(i64 *p, i64 v) {
#ifdef __CUDA_ARCH__
    atomicMax((long long *)p, (long long)v);
#else
    i64 o = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v > o && !__atomic_compare_exchange_n(p, &o, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
#endif
}
NB_D void at_addu(u32 *p, u32 v) {
#ifdef __CUDA_ARCH__
    atomicAdd(p, v);
#else
    __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}
NB_D void at_addi(int *p, int v) {
#ifdef __CUDA_ARCH__
    atomicAdd(p, v);
#else
    __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}
/* 64-bit two's complement add (exact modulo 2^64; every sum here is bounded well below 2^63) */
NB_D void at_addl(i64 *p, i64 v) {
#ifdef __CUDA_ARCH__
    atomicAdd((unsigned long long *)p, (unsigned long long)v);
#else
    __atomic_fetch_add((u64 *)p, (u64)v, __ATOMIC_RELAXED);
#endif
}
/* shared memory (one CTA: a single host thread in the emulation) */
NB_D void sm_maxi(int *p, int v) {
#ifdef __CUDA_ARCH__
    atomicMax(p, v);
#else
    if (v > *p) *p = v;
#endif
}
NB_D void sm_maxl(i64 *p, i64 v) {
#ifdef __CUDA_ARCH__
    atomicMax((long long *)p, (long long)v);
#else
    if (v > *p) *p = v;
#endif
}
NB_D void sm_addl(i64 *p, i64 v) {
#ifdef __CUDA_ARCH__
    atomicAdd((unsigned long long *)p, (unsigned long long)v);
#else
    *p = (i64)((u64)*p + (u64)v);
#endif
}
NB_D void sm_addu(u32 *p, u32 v) {
#ifdef __CUDA_ARCH__
    atomicAdd(p, v);
#else
    *p += v;
#endif
}

/* ------------------------------------------------------------------ warp-level int8 products
 * Fragments of mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (PTX ISA, "Matrix Fragments for mma.m16n8k32"),
 * lane = 4 g + tg:
 *   A 16x32 (row-major): x[0] row g, k 4tg..4tg+3; x[1] row g+8, same k; x[2] row g, k 16+4tg..; x[3] row g+8, k 16+..
 *   B 32x8 (column n = g): x[0] k 4tg..4tg+3; x[1] k 16+4tg..
 *   C 16x8: x[0] (g, 2tg), x[1] (g, 2tg+1), x[2] (g+8, 2tg), x[3] (g+8, 2tg+1)
 * Every int32 accumulation in this code is bounded below 2^31, so no .satfinite is needed and sums are exact. */
struct FA {
    u32 x[4];
};
struct FB {
    u32 x[2];
};
struct FC {
    int x[4];
};

NB_D int sb8(u32 w, int i) { return (int)(signed char)(unsigned char)(w >> (8 * i)); }
NB_D int dp4a_(u32 a, u32 b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a((int)a, (int)b, c);
#else
    return c + sb8(a, 0) * sb8(b, 0) + sb8(a, 1) * sb8(b, 1) + sb8(a, 2) * sb8(b, 2) + sb8(a, 3) * sb8(b, 3);
#endif
}

/* c[l] += A * B for the 32 lanes' fragments (lane arrays with element strides cs, as, bs; NL = 1 on the device). */
NB_D void mma_c(FC *c, int cs, const FA *a, int as, const FB *b, int bs) {
#ifdef __CUDACC__
    (void)cs;
    (void)as;
    (void)bs;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c->x[0]), "+r"(c->x[1]), "+r"(c->x[2]), "+r"(c->x[3])
        : "r"(a->x[0]), "r"(a->x[1]), "r"(a->x[2]), "r"(a->x[3]), "r"(b->x[0]), "r"(b->x[1]));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    /* Turing: the same 16x8x32 tile as four m8n8k16 products (rows g / g+8, k 0-15 / 16-31), same fragments */
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c->x[0]), "+r"(c->x[1])
                 : "r"(a->x[0]), "r"(b->x[0]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c->x[0]), "+r"(c->x[1])
                 : "r"(a->x[2]), "r"(b->x[1]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c->x[2]), "+r"(c->x[3])
                 : "r"(a->x[1]), "r"(b->x[0]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c->x[2]), "+r"(c->x[3])
                 : "r"(a->x[3]), "r"(b->x[1]));
#elif defined(__CUDA_ARCH__)
    __trap(); /* the tensor-core path is never selected below sm_75 */
#endif
#else
    int A[16][32], B[32][8], C[16][8];
    for (int l = 0; l < 32; l++) {
        int g = l >> 2, tg = l & 3;
        for (int rg = 0; rg < 4; rg++)
            for (int by = 0; by < 4; by++) A[g + 8 * (rg & 1)][16 * (rg >> 1) + 4 * tg + by] = sb8(a[l * as].x[rg], by);
        for (int rg = 0; rg < 2; rg++)
            for (int by = 0; by < 4; by++) B[16 * rg + 4 * tg + by][g] = sb8(b[l * bs].x[rg], by);
    }
    for (int r = 0; r < 16; r++)
        for (int n = 0; n < 8; n++) {
            int s = 0;
            for (int k = 0; k < 32; k++) s += A[r][k] * B[k][n];
            C[r][n] = s;
        }
    for (int l = 0; l < 32; l++) {
        int g = l >> 2, tg = l & 3;
        for (int q = 0; q < 4; q++) c[l * cs].x[q] += C[g + 8 * (q >> 1)][2 * tg + (q & 1)];
    }
#endif
}

/* c[l] = A * B (zero C operand: the first product of a chunk needs no zeroed accumulator; RZ in SASS) */
NB_D void mma_z(FC *c, int cs, const FA *a, int as, const FB *b, int bs) {
#ifdef __CUDACC__
    (void)cs;
    (void)as;
    (void)bs;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c->x[0]), "=r"(c->x[1]), "=r"(c->x[2]), "=r"(c->x[3])
        : "r"(a->x[0]), "r"(a->x[1]), "r"(a->x[2]), "r"(a->x[3]), "r"(b->x[0]), "r"(b->x[1]), "r"(0), "r"(0), "r"(0),
          "r"(0));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(c->x[0]), "=r"(c->x[1])
                 : "r"(a->x[0]), "r"(b->x[0]), "r"(0), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c->x[0]), "+r"(c->x[1])
                 : "r"(a->x[2]), "r"(b->x[1]));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(c->x[2]), "=r"(c->x[3])
                 : "r"(a->x[1]), "r"(b->x[0]), "r"(0), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c->x[2]), "+r"(c->x[3])
                 : "r"(a->x[3]), "r"(b->x[1]));
#elif defined(__CUDA_ARCH__)
    c->x[0] = c->x[1] = c->x[2] = c->x[3] = 0;
    __trap();
#endif
#else
    for (int l = 0; l < 32; l++) c[l * cs].x[0] = c[l * cs].x[1] = c[l * cs].x[2] = c[l * cs].x[3] = 0;
    mma_c(c, cs, a, as, b, bs);
#endif
}

#ifdef __CUDACC__
__device__ __forceinline__ unsigned smem_u32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
#endif

/* The CTA's dynamic shared memory (16-byte aligned). The host build gives each emulation thread one buffer of the
 * largest per-CTA size of any architecture (CTAs of one thread run one after another). */
#define NB_DSMEM_EMU_BYTES 232448
#ifdef __CUDACC__
NB_D unsigned char *nb_dsmem() {
    extern __shared__ __align__(16) unsigned char nb_dsm[];
    return nb_dsm;
}
#else
NB_D unsigned char *nb_dsmem() {
    alignas(16) static thread_local unsigned char b[NB_DSMEM_EMU_BYTES];
    return b;
}
#endif
/* ldmatrix.sync.aligned.m8n8.x4.shared.b16: lane i gives the address of row i % 8 of matrix i / 8 (16 bytes); register
 * j of lane l receives bytes 4 (l % 4) .. 4 (l % 4) + 3 of row l / 4 of matrix j. addr[] is a lane array. */
NB_D void ldm4(u32 (*out)[4], const int8_t *const *addr) {
#ifdef __CUDACC__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(out[0][0]), "=r"(out[0][1]), "=r"(out[0][2]), "=r"(out[0][3])
                 : "r"(smem_u32(addr[0])));
#elif defined(__CUDA_ARCH__)
    out[0][0] = out[0][1] = out[0][2] = out[0][3] = 0;
    __trap();
#endif
#else
    for (int l = 0; l < 32; l++)
        for (int j = 0; j < 4; j++) memcpy(&out[l][j], addr[8 * j + (l >> 2)] + 4 * (l & 3), 4);
#endif
}

/* Shared-memory tiles: rows of nc 16-byte chunks (nc = 4: 64 bytes, nc = 8: 128 bytes), chunk index XOR-swizzled by
 * the row so that ldmatrix's eight rows of one chunk fall in eight different bank groups. */
NH_HD int swz(int row, int nc) { return nc >= 8 ? (row & 7) : (nc == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)); }
NH_HD int soff(int row, int ch, int nc) { return row * nc * 16 + ((ch ^ swz(row, nc)) << 4); }
NH_HD int sbyte(int row, int k, int nc) { return soff(row, k >> 4, nc) + (k & 15); }
/* Shared-memory byte offsets of the GEMM engine's accesses (64-byte rows), shared with the host layout tests:
 * lane l's ldmatrix.x4 row address for A fragment mi and for B fragments nj, nj + 1 of k-step ks of a warp tile at
 * rows ar0 / br0, and the 16-byte copy slot j of thread tid in a stage (RPT rows between a thread's slots). */
NH_HD int wt_a_off(int ar0, int mi, int ks, int l) { return soff(ar0 + mi * 16 + (l & 7) + ((l >> 3) & 1) * 8, 2 * ks + (l >> 4), 4); }
NH_HD int wt_b_off(int br0, int nj, int ks, int l) { return soff(br0 + (nj + (l >> 4)) * 8 + (l & 7), 2 * ks + ((l >> 3) & 1), 4); }
NH_HD int ld_dst_off(int tid, int j, int rpt) { return soff((tid >> 2) + j * rpt, tid & 3, 4); }

/* A 4-byte word of a shared tile (memcpy on the host: no aliasing assumptions). */
NB_D u32 ld32s(const int8_t *p) {
#ifdef __CUDACC__
    return *(const u32 *)p;
#else
    u32 v;
    memcpy(&v, p, 4);
    return v;
#endif
}

/* One 32-wide k step of a warp tile: acc[l][mi][nj] += A[ar0 + 16 mi ..][32 k] * B[br0 + 8 nj ..][32 k]^T, both read
 * from swizzled shared tiles (A rows of nca chunks, B rows of ncb chunks); ch0 is the first 16-byte chunk of the step.
 * BK = 1: ldmatrix + mma.sync; BK = 0: dp4a on the same tiles, producing the same C fragments. */
template <int BK, int MI, int NJ>
NB_D void wstep(FC (*acc)[MI][NJ], const int8_t *sA, int nca, int ar0, const int8_t *sB, int ncb, int br0, int ch0) {
    if (BK) {
        FA a[NL][MI];
        FB b[NL][NJ];
        NB_UNROLL for (int mi = 0; mi < MI; mi++) {
            const int8_t *ad[NL];
            u32 rr[NL][4];
            LLOOP(l) {
                int r = ar0 + mi * 16 + (l & 7) + ((l >> 3) & 1) * 8;
                ad[LI] = sA + soff(r, ch0 + (l >> 4), nca);
            }
            ldm4(rr, ad);
            LLOOP(l) for (int j = 0; j < 4; j++) a[LI][mi].x[j] = rr[LI][j];
        }
        NB_UNROLL for (int nj = 0; nj < NJ; nj += 2) {
            const int8_t *ad[NL];
            u32 rr[NL][4];
            LLOOP(l) {
                int r = br0 + (nj + (l >> 4)) * 8 + (l & 7);
                ad[LI] = sB + soff(r, ch0 + ((l >> 3) & 1), ncb);
            }
            ldm4(rr, ad);
            LLOOP(l) {
                b[LI][nj].x[0] = rr[LI][0];
                b[LI][nj].x[1] = rr[LI][1];
                b[LI][nj + 1].x[0] = rr[LI][2];
                b[LI][nj + 1].x[1] = rr[LI][3];
            }
        }
        NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int nj = 0; nj < NJ; nj++)
            mma_c(&acc[0][mi][nj], MI * NJ, &a[0][mi], MI, &b[0][nj], NJ);
    } else {
        LLOOP(l) {
            int g = l >> 2, tg = l & 3;
            NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                int rw = ar0 + mi * 16 + g + 8 * h;
                u32 av[8];
                NB_UNROLL for (int q = 0; q < 8; q++) av[q] = ld32s(sA + soff(rw, ch0 + (q >> 2), nca) + 4 * (q & 3));
                NB_UNROLL for (int nj = 0; nj < NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    int rb = br0 + nj * 8 + 2 * tg + e;
                    int s = acc[LI][mi][nj].x[2 * h + e];
                    NB_UNROLL for (int q = 0; q < 8; q++)
                        s = dp4a_(av[q], ld32s(sB + soff(rb, ch0 + (q >> 2), ncb) + 4 * (q & 3)), s);
                    acc[LI][mi][nj].x[2 * h + e] = s;
                }
            }
        }
    }
}

/* Coordinates of accumulator element (mi, nj, q) of lane l in a warp tile: row 16 mi + g + 8 (q >> 1), column
 * 8 nj + 2 tg + (q & 1). */
NB_D int frow(int l, int mi, int q) { return mi * 16 + (l >> 2) + 8 * (q >> 1); }
NB_D int fcol(int l, int nj, int q) { return nj * 8 + 2 * (l & 3) + (q & 1); }

/* ------------------------------------------------------------------ global -> shared copies */
NB_D void cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
#elif defined(__CUDA_ARCH__)
    *(uint4 *)dst = __ldg((const uint4 *)src);
#elif defined(__CUDACC__)
    (void)dst; /* host pass of a CUDA build: device-only function */
    (void)src;
#else
    memcpy(dst, src, 16);
#endif
}
/* 4-byte global -> shared copy (an exponent), in the same cp.async group as the tile copies */
NB_D void cp4(void *dst, const void *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
#elif defined(__CUDA_ARCH__)
    *(int *)dst = __ldg((const int *)src);
#elif defined(__CUDACC__)
    (void)dst; /* host pass of a CUDA build: device-only function */
    (void)src;
#else
    memcpy(dst, src, 4);
#endif
}
/* Arithmetic right shift of x by t >= 0, where every t >= 31 acts as 31 (the result is then 0 or -1, as for any
 * larger amount). On the device one shr.s32, which clamps amounts above 32 by definition. */
NB_D int sra_c(int x, int t) {
#ifdef __CUDA_ARCH__
    int r;
    asm("shr.s32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(t));
    return r;
#else
    return x >> (t < 31 ? t : 31);
#endif
}
/* 16-byte shared-memory store / load of four ints (p 16-byte aligned) */
NB_D void st_i4(void *p, const int *v) {
#ifdef __CUDA_ARCH__
    *(int4 *)p = make_int4(v[0], v[1], v[2], v[3]);
#elif defined(__CUDACC__)
    (void)p; /* host pass of a CUDA build: device-only function */
    (void)v;
#else
    memcpy(p, v, 16);
#endif
}
NB_D void ld_i4(int *v, const void *p) {
#ifdef __CUDA_ARCH__
    int4 t = *(const int4 *)p;
    v[0] = t.x;
    v[1] = t.y;
    v[2] = t.z;
    v[3] = t.w;
#elif defined(__CUDACC__)
    (void)v; /* host pass of a CUDA build: device-only function */
    (void)p;
#else
    memcpy(v, p, 16);
#endif
}
/* CTA-wide AND of one flag per thread (a lane array fl[TD(NT)]); a barrier on the device */
template <int NT> NB_D int nb_cta_and(const int *fl) {
#ifdef __CUDA_ARCH__
    return __syncthreads_and(fl[0]);
#elif defined(__CUDACC__)
    (void)fl; /* host pass of a CUDA build: device-only function */
    return 0;
#else
    int a = 1;
    for (int t = 0; t < NT; t++) a &= fl[t] != 0;
    return a;
#endif
}
NB_D void zero16(void *dst) {
#ifdef __CUDA_ARCH__
    *(uint4 *)dst = make_uint4(0, 0, 0, 0);
#elif defined(__CUDACC__)
    (void)dst; /* host pass of a CUDA build: device-only function */
#else
    memset(dst, 0, 16);
#endif
}
NB_D void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N> NB_D void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

/* ------------------------------------------------------------------ launchers and memory */
extern thread_local int g_nb_err; /* per thread: one worker thread per device */
extern thread_local int g_nb_dry; /* memory estimate: allocations are only counted */
extern thread_local size_t g_nb_bytes;
int nb_emu_threads(void);
/* Records the first failure of the calling thread with its location (printed to stderr once per thread). */
#define NB_FAIL(what) do { if (!g_nb_err) fprintf(stderr, "nbg: failure at %s:%d: %s\n", __FILE__, __LINE__, (what)); g_nb_err = 1; } while (0)
#ifdef __CUDACC__
extern thread_local cudaStream_t g_nb_stream; /* the calling worker's stream (0: per-thread default stream) */
/* One lock per process between CUDA graph capture and every device-wide operation (allocation with its zeroing and
 * device sync, free, the set-up syncs): a device-wide sync or free while another thread captures fails both ("operation
 * not permitted when stream is capturing"). A process with two engines (a miner that also verifies) can hit it.
 * Recursive: a capture's sequence may allocate. The kernels and their results are unchanged. */
extern std::recursive_mutex g_nb_dev_mtx;
static inline void nb_check_launch(void) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        NB_FAIL(cudaGetErrorString(e));
    }
}
/* Kernel functors are read in place from the parameter space: without __grid_constant__ (sm_70+), taking the address
 * of a parameter (every member function call does) makes the compiler copy the whole functor into local memory. */
#if defined(NB_NO_GRID_CONSTANT) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
#define NB_GRIDC
#else
#define NB_GRIDC __grid_constant__
#endif
template <class F> __global__ void k_for(i64 n, F f) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x, st = (i64)gridDim.x * blockDim.x;
    for (; i < n; i += st) f(i);
}
template <int NT, int MINB, class K> __global__ void __launch_bounds__(NT, MINB) k_cta(const NB_GRIDC K k) {
    k((int)blockIdx.x, (int)blockIdx.y, (int)blockIdx.z);
}
template <class F> static void nb_for(i64 n, F f) {
    if (n <= 0) return;
    i64 b = (n + 255) / 256;
    if (b > (1 << 18)) b = 1 << 18;
    k_for<<<(unsigned)b, 256, 0, g_nb_stream>>>(n, f);
    nb_check_launch();
}
/* One CTA of NT threads per grid point (gx, gy, gz), at least MINB CTAs resident per SM (a register budget). */
template <int NT, int MINB, class K> static void nb_cta_mb(int gx, int gy, int gz, const K &k) {
    if (gx <= 0 || gy <= 0 || gz <= 0) return;
    k_cta<NT, MINB, K><<<dim3((unsigned)gx, (unsigned)gy, (unsigned)gz), NT, 0, g_nb_stream>>>(k);
    nb_check_launch();
}
template <int NT, class K> static void nb_cta(int gx, int gy, int gz, const K &k) { nb_cta_mb<NT, 1>(gx, gy, gz, k); }
/* The same with `smem` bytes of dynamic shared memory: the first launch per device raises the kernel's dynamic limit
 * (beyond 48 KB needs the opt-in) and asks for the largest shared-memory carveout. */
template <int NT, int MINB, class K> static void nb_cta_dyn(int gx, int gy, int gz, int smem, const K &k) {
    if (gx <= 0 || gy <= 0 || gz <= 0) return;
    /* the dynamic limit set so far per device ordinal (< 64): raised again whenever a launch needs more, so a
     * later, larger launch of the same kernel succeeds */
    static int done[64] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    int *slot = &done[dev & 63];
    if (__atomic_load_n(slot, __ATOMIC_ACQUIRE) < smem) {
        static std::mutex mu; /* the limit only grows: two threads never set a smaller one after a larger */
        std::lock_guard<std::mutex> lk(mu);
        if (__atomic_load_n(slot, __ATOMIC_ACQUIRE) < smem) {
            if (cudaFuncSetAttribute((const void *)k_cta<NT, MINB, K>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     smem) != cudaSuccess ||
                cudaFuncSetAttribute((const void *)k_cta<NT, MINB, K>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     100) != cudaSuccess) {
                NB_FAIL("cudaFuncSetAttribute (dynamic shared memory)");
                return;
            }
            __atomic_store_n(slot, smem, __ATOMIC_RELEASE);
        }
    }
    k_cta<NT, MINB, K><<<dim3((unsigned)gx, (unsigned)gy, (unsigned)gz), NT, (size_t)smem, g_nb_stream>>>(k);
    nb_check_launch();
}
static inline void *dmalloc(size_t n) {
    void *p = NULL;
    g_nb_bytes += (n + 255) & ~(size_t)255;
    if (g_nb_dry) return (void *)256;
    std::lock_guard<std::recursive_mutex> dev_lock(g_nb_dev_mtx);
    cudaError_t e = cudaMalloc(&p, n ? n : 16);
    if (e != cudaSuccess) {
        char msg[160];
        snprintf(msg, sizeof msg, "cudaMalloc of %zu bytes: %s", n, cudaGetErrorString(e));
        NB_FAIL(msg);
        return NULL;
    }
    /* The zeroing runs on the legacy default stream, which the contexts' non-blocking streams do not wait for: it
     * must be finished before the buffer is used, or a late memset can overwrite results (seen with two processes
     * sharing one GPU, where the timing shifts). Allocation is rare, so the wait costs nothing per attempt. */
    if (cudaMemset(p, 0, n ? n : 16) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        NB_FAIL(cudaGetErrorString(cudaGetLastError()));
        return NULL;
    }
    return p;
}
static inline void dfree(void *p) {
    if (p && !g_nb_dry) {
        std::lock_guard<std::recursive_mutex> dev_lock(g_nb_dev_mtx);
        cudaFree(p);
    }
}
static inline void h2d(void *d, const void *h, size_t n) {
    /* Report the real CUDA error, not a bare "h2d": cudaMemcpyAsync returns the (often deferred) status of an earlier
     * async op, so the string names the actual fault (out of memory / illegal access / invalid argument / ...). */
    if (n && !g_nb_dry) {
        cudaError_t e = cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, g_nb_stream);
        if (e != cudaSuccess) {
            char msg[160];
            snprintf(msg, sizeof msg, "h2d of %zu bytes: %s", n, cudaGetErrorString(e));
            NB_FAIL(msg);
        }
    }
}
static inline void d2h(void *h, const void *d, size_t n) {
    if (n && (cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, g_nb_stream) != cudaSuccess ||
              cudaStreamSynchronize(g_nb_stream) != cudaSuccess))
        NB_FAIL(cudaGetErrorString(cudaGetLastError()));
}
static inline void dzero(void *d, size_t n) {
    if (n && cudaMemsetAsync(d, 0, n, g_nb_stream) != cudaSuccess) NB_FAIL("dzero");
}
static inline void dsync(void) {
    if (cudaStreamSynchronize(g_nb_stream) != cudaSuccess) NB_FAIL(cudaGetErrorString(cudaGetLastError()));
}
#else
void nb_emu_parallel(i64 n, void (*fn)(void *, i64, i64), void *ctx);
template <class F> static void nb_for(i64 n, F f) {
    if (n <= 0) return;
    if (n < 4096 || nb_emu_threads() <= 1) {
        for (i64 i = 0; i < n; i++) f(i);
        return;
    }
    nb_emu_parallel(n, [](void *c, i64 a, i64 b) { for (i64 i = a; i < b; i++) (*(F *)c)(i); }, (void *)&f);
}
template <int NT, int MINB, class K> static void nb_cta_mb(int gx, int gy, int gz, const K &k);
template <int NT, class K> static void nb_cta(int gx, int gy, int gz, const K &k) {
    i64 n = (i64)gx * gy * gz;
    if (n <= 0) return;
    struct C {
        const K *k;
        int gx, gy;
    } c = {&k, gx, gy};
    auto run = [](void *cp, i64 a, i64 b) {
        C *cc = (C *)cp;
        for (i64 i = a; i < b; i++) (*cc->k)((int)(i % cc->gx), (int)((i / cc->gx) % cc->gy), (int)(i / ((i64)cc->gx * cc->gy)));
    };
    if (n < 2 || nb_emu_threads() <= 1)
        run(&c, 0, n);
    else
        nb_emu_parallel(n, run, &c);
}
template <int NT, int MINB, class K> static void nb_cta_mb(int gx, int gy, int gz, const K &k) { nb_cta<NT>(gx, gy, gz, k); }
template <int NT, int MINB, class K> static void nb_cta_dyn(int gx, int gy, int gz, int smem, const K &k) {
    if (smem > NB_DSMEM_EMU_BYTES) {
        NB_FAIL("dynamic shared memory beyond the emulation buffer");
        return;
    }
    nb_cta<NT>(gx, gy, gz, k);
}
static inline void *dmalloc(size_t n) {
    g_nb_bytes += (n + 255) & ~(size_t)255;
    if (g_nb_dry) return (void *)256;
    void *p = calloc(1, n ? n : 16);
    if (!p) NB_FAIL("calloc");
    return p;
}
static inline void dfree(void *p) {
    if (!g_nb_dry) free(p);
}
static inline void h2d(void *d, const void *h, size_t n) {
    if (n && !g_nb_dry) memcpy(d, h, n);
}
static inline void d2h(void *h, const void *d, size_t n) {
    if (n) memcpy(h, d, n);
}
static inline void dzero(void *d, size_t n) {
    if (n) memset(d, 0, n);
}
static inline void dsync(void) {}
#endif
