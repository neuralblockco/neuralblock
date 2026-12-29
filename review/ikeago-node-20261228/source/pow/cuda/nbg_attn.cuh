/* Attention, FlashAttention-2 style: scores, probabilities and dS are recomputed tile by tile in registers and never
 * stored as T x T arrays.
 *
 * Every CTA has 8 warps and one 128-token block of one head of one attempt. Warps own rows: in the query-stationary
 * kernels (KAttnF, KAttnD, KAttnS) warp w owns queries 16w .. 16w + 15 of the block and walks the causal key tiles
 * (64 keys) up to the diagonal, so row maxima, Z, delta and the o row exponents stay inside the warp (quad
 * shuffles); in the key-stationary kernels (KAttnV, KAttnKQ) warp w owns keys 16w .. 16w + 15 and walks the query
 * blocks from the diagonal down in sub-tiles of 32 queries, so the dV and dK sums are warp-private.
 *
 * Fragment reuse: the operand whose index becomes the next product's reduction (K in the forward, Q and dO in the
 * key-stationary kernels) is loaded with its rows permuted inside each 32-row group (at_perm), so that a lane's
 * score-tile accumulators are exactly its A-fragment entries of the next product (p8 V in the forward, P16^T dO and
 * dS16^T qc in the backward): the values are packed into A fragments in registers, with no shared-memory round
 * trip. The other factor (vcT, docT, qcT) is read in natural token order.
 *
 * Products over tokens (PV, dV, dK, dQ) are csum chunks over one 128-token block each, shifted against an alignment
 * exponent known before the kernel starts (rank-1 bounds from block exponent tables) and added in int32: the same
 * bits in any tile order. Q16 operands enter as two int8 digit planes (255 hi + lo), folded per chunk by Horner order
 * (hi products, times 255, lo products) into one int32 accumulator; dV, Q16 x Q16, keeps 255 hh + hl + lh and ll.
 *
 * Kernels (one causal T x T x 64 product = 1 unit):
 *   KAttnF    forward: scores twice (row maximum, then exp, Z, p8) and PV; o8 per (token, head)     3 units
 *   KAttnD    delta (the exact P-weighted row sum of dP) and the P tile exponents ep                3 units
 *   KAttnS    the dS tile exponents eds                                                            3 units
 *   KAttnV    dV = P16^T dO (four digit-plane products)                                            5 units
 *   KAttnKQ   dK = dS16^T qc in registers, dQ = dS16 kc through shared memory, aligned per key
 *             block and added to the dQ sums with integer atomics                                  7 units
 *   KAttnQfin dQ rows: req to Q30, rotary backward
 * Every CTA fits 48 KB of static shared memory (every architecture class). */
#pragma once

struct AttnP {
    int T, d, H, NB, B; /* tokens, width, heads, token blocks, attempts */
    i64 Td;             /* T * d (batch stride of [T][d] arrays) */
    int WdPV, WdV, WdQK;
    /* forward values (per attempt z: + z * stride) */
    const int8_t *q8, *k8, *v8;   /* [T][d] */
    const int *eq8, *ek8, *ev8;   /* [H][T], EDEAD when the 64 values are all zero */
    const int8_t *vcT, *qcT, *kcT; /* [d][T] */
    const int *evc, *eqc, *ekc;   /* [d][NB] */
    /* forward outputs */
    int8_t *o8;   /* [T][d] */
    int *eo8;     /* [T][H] */
    i64 *mrow, *Zrow; /* [H][T] */
    /* backward inputs */
    const int8_t *do16; /* [2][T][d]: hi plane, lo plane */
    const int *Edo;     /* [H][T] */
    const int8_t *docT; /* [2][d][T] */
    const int *edoc;    /* [d][NB] */
    const int *Ev;      /* [H][T]: prefix maximum of the live ev8 */
    i64 *Dv;            /* [H][T] delta value (0: the zero entry) */
    int *De;            /* [H][T] */
    int *ep, *eds;      /* [H][NB][NB] tile exponents (EDEAD: empty tile; tiles bj > bi are set by the caller) */
    int *dq;            /* [T][3d] qkv gradient values (the dQ part accumulates aligned terms until KAttnQfin) */
    int *EQK;           /* [T][2][H] exponents of the dQ, dK rows */
    int *rmxP;          /* [H][NB] dV row-bound per key block (written by KAttnV) */
    int *cmxdoc;        /* [d] */
    const int32_t *rope_c, *rope_s; /* [T][8] */
    u32 *Pr;            /* [H][T][2] the division by Z_i as one product (nh_prow: R, sh), written by KAttnD */
    uint16_t *Pst;      /* the stored P of the attempts of one launch group (NULL: every kernel recomputes P), see at_pp */
    i64 Phs;            /* its entries per head */
    int t32;            /* largest logit exponent shift of the 32-bit form (AT_T32; tests lower it to force the other) */
    int *edh;           /* [H][NB][NB] upper ends of the eds bracket (KAttnSf; eds holds the lower ends until KAttnSp) */
    int fx;             /* 1 (tests): every short form of dS and delta takes its exact fallback */
    i64 *cnt;           /* [AT_NCNT] fallback counters (builds with NBG_ATTN_STATS), or NULL */
    i64 *rmaxp;         /* [B] or NULL: max_i |2^15 - sum_j P_ij| (the row-sum check diagnostic) */
    /* trace (test builds; NULL otherwise): per head, row-major over (i, j <= i) as full [H][T][T] arrays */
    i64 *dbg_x, *dbg_P, *dbg_dPv, *dbg_dSv;
    int *dbg_dSe;
    i64 *dbg_ov;
    int *dbg_oe;
};

#define AT_NT 256
#define AT_NT4 128 /* 4-warp CTAs (KAttnF, KAttnD, KAttnS, KAttnV) */
#define AT_MB4 3   /* their resident CTAs per SM: a register cap of 170 (KAttnD, KAttnV and the trace variants: 2) */
#define AT_NBMAX 64 /* token blocks (T <= 8192) */
#define AT_EL(NJ) NB_UNROLL for (int nj = 0; nj < (NJ); nj++) NB_UNROLL for (int q = 0; q < 4; q++)
/* Counters of the exact fallbacks (builds with NBG_ATTN_STATS only): delta tiles per warp and the exact ones; dS-exponent
 * tiles (64 queries x 128 keys) and the ones recomputed; dS16 elements with j <= i in live tiles and the ones near a
 * tie; dS16 warp sub-tiles (16 keys x 32 queries), the ones redone for a near tie and for a range check. */
enum { AC_DT, AC_DX, AC_ST, AC_SX, AC_QE, AC_QT, AC_QW, AC_QWT, AC_QWR, AT_NCNT };
#ifdef NBG_ATTN_STATS
#define AT_COUNT(k, v) do { if (a.cnt) at_addl(&a.cnt[k], (i64)(v)); } while (0)
#else
#define AT_COUNT(k, v) ((void)0)
#endif
/* static shared arrays filled by 16-byte copies */
#ifdef __CUDACC__
#define AT_SMEM16 __shared__ __align__(16)
#else
#define AT_SMEM16 alignas(16) static thread_local
#endif

/* ------------------------------------------------------------------ fragment permutation
 * Physical row r = 8 n + 2 t + e of a 32-row group holds logical row 16 (n >> 1) + 4 t + 2 (n & 1) + e. Score
 * fragment nj (columns 8 nj + 2 t + e) of lane 4 g + t then holds logical columns 4 t .. 4 t + 3 (nj 0, 1) and
 * 16 + 4 t .. 16 + 4 t + 3 (nj 2, 3) of its 32-group at rows g, g + 8: the A fragment of an m16n8k32 product whose
 * reduction runs over those columns in natural order. */
NH_HD int at_perm(int r) { return 16 * ((r >> 4) & 1) + 4 * ((r >> 1) & 3) + 2 * ((r >> 3) & 1) + (r & 1); }
/* logical column of accumulator (nj, q) of lane l in a tile of permuted columns */
NB_D int at_pcol(int l, int nj, int q) { return 32 * (nj >> 2) + 16 * ((nj >> 1) & 1) + 4 * (l & 3) + 2 * (nj & 1) + (q & 1); }
/* int8 value v of accumulator (nj & 3, q) into its A fragment (zeroed beforehand) */
NB_D void at_pack(FA *f, int nj, int q, int v) {
    f->x[(q >> 1) + 2 * ((nj >> 1) & 1)] |= (u32)(uint8_t)(int8_t)v << (8 * (2 * (nj & 1) + (q & 1)));
}
/* digit planes of a Q16 value: v = 255 hi + lo, hi = floor((v + 127) / 255), both within [-127, 127] */
NB_D int at_hi(int v) { return (int)((unsigned)(v + 127 + 255 * 128) / 255u) - 128; }

/* ------------------------------------------------------------------ copies into shared memory */
/* rows [r0, r0 + n) of a [rows][ld] int8 array, 64 bytes at column offset c0, into a swizzled tile of nc = 4 */
template <int NT = AT_NT> NB_D void at_load64(int8_t *s, const int8_t *g, i64 ld, int r0, int n, int c0) {
    TLOOP(NT, tid) for (int i = tid; i < n * 4; i += NT) {
        int rr = i >> 2, ch = i & 3;
        cp16(s + soff(rr, ch, 4), g + (i64)(r0 + rr) * ld + c0 + ch * 16);
    }
}
/* the same with the rows permuted in groups of 32 (n a multiple of 32) */
template <int NT = AT_NT> NB_D void at_ldp(int8_t *s, const int8_t *g, i64 ld, int r0, int n, int c0) {
    TLOOP(NT, tid) for (int i = tid; i < n * 4; i += NT) {
        int rr = i >> 2, ch = i & 3;
        cp16(s + soff(rr, ch, 4), g + (i64)(r0 + (rr & ~31) + at_perm(rr & 31)) * ld + c0 + ch * 16);
    }
}
/* rows [r0, r0 + n) of a [rows][ld] int8 array, nc 16-byte chunks from column c0, into a swizzled tile of nc chunks */
template <int NT = AT_NT> NB_D void at_load(int8_t *s, int nc, const int8_t *g, i64 ld, int r0, int n, int c0) {
    TLOOP(NT, tid) for (int i = tid; i < n * nc; i += NT) {
        int rr = i / nc, ch = i % nc;
        cp16(s + soff(rr, ch, nc), g + (i64)(r0 + rr) * ld + c0 + ch * 16);
    }
}
/* digit planes of a Q16 value (the dO row and column blocks of nbg_kernels.cuh) */
NB_D int8_t q16hi(int q) { return (int8_t)nh_fdiv(q + 127, 255); }
NB_D int8_t q16lo(int q) { return (int8_t)(q - 255 * (int)nh_fdiv(q + 127, 255)); }
NB_D void at_commit() { TLOOP(AT_NT, tid) if (tid >= 0) cp_commit(); /* every thread commits its copies */ }
NB_D void at_wait() {
    cp_wait<0>();
    SYNC();
}

/* ------------------------------------------------------------------ the stored P (Q15 probabilities)
 * KAttnD writes every P_ij it forms; KAttnSp, KAttnV and KAttnKQ read them back instead of recomputing the scores and P.
 * 0 <= P_ij <= 2^15 (Z_i is a sum of the row's ex and holds ex_ij, so ex 2^15 / Z <= 2^15 and rounding an integer bound
 * keeps it), so uint16_t holds every value exactly. Rows are cut at their 64-query block: block qb (queries 64 qb ..
 * 64 qb + 63) holds 64 (qb + 1) keys per row, entries j > i stored as 0; blocks follow each other, so a head takes
 * 2048 n (n + 1) entries, n = T / 64. The launch code runs a few attempts at a time through one buffer, so that it
 * stays in the L2 cache between the kernels. */
NB_D uint16_t *at_pp(const AttnP &a, int z, int h, int qb) {
    return a.Pst + ((i64)z * a.H + h) * a.Phs + (i64)2048 * qb * (qb + 1);
}
/* 16-byte shared -> global copy (both 16-byte aligned) */
NB_D void at_out16(void *dst, const void *src) {
#ifdef __CUDA_ARCH__
    *(uint4 *)dst = *(const uint4 *)src;
#elif defined(__CUDACC__)
    (void)dst; /* host pass of a CUDA build: device-only function */
    (void)src;
#else
    memcpy(dst, src, 16);
#endif
}
/* 4-byte store into, 2-byte load from a shared tile */
NB_D void at_st32(int8_t *p, u32 v) {
#ifdef __CUDACC__
    *(u32 *)p = v;
#else
    memcpy(p, &v, 4);
#endif
}
NB_D int at_ldu16(const int8_t *p) {
#ifdef __CUDACC__
    return (int)*(const uint16_t *)p;
#else
    uint16_t v;
    memcpy(&v, p, 2);
    return (int)v;
#endif
}
/* the 64 x 64 tile of query block qb and keys 64 kt .. + 63 (rows of 128 bytes, swizzled): out of and into shared memory */
NB_D void at_pout(const AttnP &a, int z, int h, int qb, int kt, const int8_t *sP) {
    uint16_t *p = at_pp(a, z, h, qb) + 64 * kt;
    TLOOP(AT_NT4, tid) for (int i = tid; i < 64 * 8; i += AT_NT4) {
        const int rr = i >> 3, ch = i & 7;
        at_out16(p + (i64)rr * 64 * (qb + 1) + 8 * ch, sP + soff(rr, ch, 8));
    }
}
/* rows [qs, qs + n) (inside one 64-query block) x 8 nc keys from k0, rows of nc chunks (nc >= 8). Keys past the stored
 * row (only on the diagonal, where they come after every query) read some other stored entry: the caller masks j > i. */
template <int NT> NB_D void at_pin(const AttnP &a, int z, int h, int qs, int n, int k0, int nc, int8_t *sP) {
    const int qb = qs >> 6;
    const uint16_t *p = at_pp(a, z, h, qb) + (i64)(qs & 63) * 64 * (qb + 1) + k0;
    TLOOP(NT, tid) for (int i = tid; i < n * nc; i += NT) {
        const int rr = i / nc, ch = i % nc;
        cp16(sP + soff(rr, ch, nc), p + (i64)rr * 64 * (qb + 1) + 8 * ch);
    }
}

/* ------------------------------------------------------------------ warp collectives on lane arrays
 * (element of lane l at v[l * st]; on the device v[0]). Quad: the 4 lanes that share an accumulator row. */
NB_D void at_qmaxl(i64 *v, int st) {
#ifdef __CUDACC__
    (void)st;
    i64 x = v[0];
    NB_UNROLL for (int o = 1; o <= 2; o <<= 1) {
        i64 y = __shfl_xor_sync(0xffffffffu, x, o);
        x = y > x ? y : x;
    }
    v[0] = x;
#else
    for (int g = 0; g < 8; g++) {
        i64 m = v[4 * g * st];
        for (int k = 1; k < 4; k++) m = v[(4 * g + k) * st] > m ? v[(4 * g + k) * st] : m;
        for (int k = 0; k < 4; k++) v[(4 * g + k) * st] = m;
    }
#endif
}
NB_D void at_qaddl(i64 *v, int st) {
#ifdef __CUDACC__
    (void)st;
    i64 x = v[0];
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    v[0] = x;
#else
    for (int g = 0; g < 8; g++) {
        i64 s = 0;
        for (int k = 0; k < 4; k++) s += v[(4 * g + k) * st];
        for (int k = 0; k < 4; k++) v[(4 * g + k) * st] = s;
    }
#endif
}
NB_D void at_qaddi(int *v, int st) {
#ifdef __CUDACC__
    (void)st;
    int x = v[0];
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    v[0] = x;
#else
    for (int g = 0; g < 8; g++) {
        int s = 0;
        for (int k = 0; k < 4; k++) s += v[(4 * g + k) * st];
        for (int k = 0; k < 4; k++) v[(4 * g + k) * st] = s;
    }
#endif
}
NB_D void at_qmaxi(int *v, int st) {
#ifdef __CUDACC__
    (void)st;
    int x = v[0];
    x = imax(x, __shfl_xor_sync(0xffffffffu, x, 1));
    x = imax(x, __shfl_xor_sync(0xffffffffu, x, 2));
    v[0] = x;
#else
    for (int g = 0; g < 8; g++) {
        int m = v[4 * g * st];
        for (int k = 1; k < 4; k++) m = imax(m, v[(4 * g + k) * st]);
        for (int k = 0; k < 4; k++) v[(4 * g + k) * st] = m;
    }
#endif
}
/* the whole warp (stride 1) */
NB_D void at_wmaxi(int *v) {
#ifdef __CUDACC__
    int x = v[0];
    NB_UNROLL for (int o = 1; o < 32; o <<= 1) x = imax(x, __shfl_xor_sync(0xffffffffu, x, o));
    v[0] = x;
#else
    int m = v[0];
    for (int l = 1; l < 32; l++) m = imax(m, v[l]);
    for (int l = 0; l < 32; l++) v[l] = m;
#endif
}
/* whether any lane's v is nonzero (stride 1) */
NB_D int at_wany(const int *v) {
#ifdef __CUDACC__
    return __any_sync(0xffffffffu, v[0]);
#else
    int x = 0;
    for (int l = 0; l < 32; l++) x |= v[l] != 0;
    return x;
#endif
}
/* out[l] = v[l xor o] (i64 lane arrays, stride 1) */
NB_D void at_xorl(i64 *out, const i64 *v, int o) {
#ifdef __CUDACC__
    out[0] = __shfl_xor_sync(0xffffffffu, v[0], o);
#else
    for (int l = 0; l < 32; l++) out[l] = v[l ^ o];
#endif
}
/* Word k (bytes 4k .. 4k + 3) of rows g and g + 8 of the A fragment a (lane stride as) seen by lane l = 4 g + t:
 * lane 4 g + k % 4 holds it in x[0] (row g) and x[1] (row g + 8) for k < 4, in x[2] and x[3] otherwise. A warp
 * collective on the device (every lane calls it with the same k). */
NB_D void at_aword(const FA *a, int as, int l, int k, u32 *a0, u32 *a1) {
    const int src = (l & ~3) | (k & 3);
#ifdef __CUDACC__
    (void)as;
    *a0 = __shfl_sync(0xffffffffu, k < 4 ? a[0].x[0] : a[0].x[2], src);
    *a1 = __shfl_sync(0xffffffffu, k < 4 ? a[0].x[1] : a[0].x[3], src);
#else
    const FA &f = a[src * as];
    *a0 = k < 4 ? f.x[0] : f.x[2];
    *a1 = k < 4 ? f.x[1] : f.x[3];
#endif
}

/* A 4-byte word of a shared tile for the dp4a products. On the device a volatile ld.shared: consecutive products that
 * read the same B tile (dP's two digit planes, dV's four) would otherwise have their loads merged and the whole tile's
 * words kept live in registers between them. */
NB_D u32 at_lds(const int8_t *p) {
#ifdef __CUDA_ARCH__
    u32 v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)));
    return v;
#else
    return ld32s(p);
#endif
}

/* ------------------------------------------------------------------ warp products with A in registers
 * A fragment (16 rows x 32 k) of shared rows ar0 .. ar0 + 15, k from chunk ch0 of a tile of nca chunks per row. */
template <int BK> NB_D void at_ldA(FA *a, int as, const int8_t *sA, int nca, int ar0, int ch0) {
    if (BK) {
        const int8_t *ad[NL];
        u32 rr[NL][4];
        LLOOP(l) ad[LI] = sA + soff(ar0 + (l & 7) + ((l >> 3) & 1) * 8, ch0 + (l >> 4), nca);
        ldm4(rr, ad);
        LLOOP(l) NB_UNROLL for (int j = 0; j < 4; j++) a[LI * as].x[j] = rr[LI][j];
    } else {
        LLOOP(l) {
            const int g = l >> 2, t4 = 4 * (l & 3);
            a[LI * as].x[0] = ld32s(sA + soff(ar0 + g, ch0, nca) + t4);
            a[LI * as].x[1] = ld32s(sA + soff(ar0 + g + 8, ch0, nca) + t4);
            a[LI * as].x[2] = ld32s(sA + soff(ar0 + g, ch0 + 1, nca) + t4);
            a[LI * as].x[3] = ld32s(sA + soff(ar0 + g + 8, ch0 + 1, nca) + t4);
        }
    }
}
/* acc[l][nj] += A (16 x 32, registers, lane stride as) * B[8 nj ..][32 k]^T with B rows 0 .. 8 NJ - 1 of a shared tile
 * of ncb chunks per row, k from chunk ch0. BK = 1: ldmatrix + mma.sync; BK = 0: dp4a, one k word at a time (the quad's
 * A words by shuffles). Both give the same C fragments (exact int32 sums). */
template <int BK, int NJ> NB_D void at_mmaA(FC (*acc)[NJ], const FA *a, int as, const int8_t *sB, int ncb, int ch0) {
    if (BK) {
        NB_UNROLL for (int nj = 0; nj < NJ; nj += 2) {
            const int8_t *ad[NL];
            u32 rr[NL][4];
            LLOOP(l) ad[LI] = sB + soff((nj + (l >> 4)) * 8 + (l & 7), ch0 + ((l >> 3) & 1), ncb);
            ldm4(rr, ad);
            FB b[NL][2];
            LLOOP(l) {
                b[LI][0].x[0] = rr[LI][0];
                b[LI][0].x[1] = rr[LI][1];
                b[LI][1].x[0] = rr[LI][2];
                b[LI][1].x[1] = rr[LI][3];
            }
            mma_c(&acc[0][nj], NJ, a, as, &b[0][0], 2);
            mma_c(&acc[0][nj + 1], NJ, a, as, &b[0][1], 2);
        }
    } else {
        LLOOP(l) {
            const int tg = l & 3;
            NB_NOUNROLL for (int k = 0; k < 8; k++) { /* one 4-byte k word at a time: 2 A words, 1 B word live */
                u32 a0, a1;
                at_aword(a, as, l, k, &a0, &a1);
                const int ch = ch0 + (k >> 2), o4 = 4 * (k & 3);
                NB_UNROLL for (int nj = 0; nj < NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    const u32 bw = at_lds(sB + soff(nj * 8 + 2 * tg + e, ch, ncb) + o4);
                    acc[LI][nj].x[e] = dp4a_(a0, bw, acc[LI][nj].x[e]);
                    acc[LI][nj].x[2 + e] = dp4a_(a1, bw, acc[LI][nj].x[2 + e]);
                }
            }
        }
    }
}
/* acc[l][0][nj] += A[ar0 .. ar0 + 15][32 k] * B[8 nj ..][32 k]^T, both from shared tiles (A rows of nca chunks, B rows
 * br0 .. br0 + 8 NJ - 1 of ncb chunks), k from chunk ch0: wstep on the tensor-core path; on the dp4a path the same C fragments,
 * one k word at a time (a loop that is not unrolled, so only that word's operands are live). */
template <int BK, int NJ>
NB_D void at_mmaS(FC (*acc)[1][NJ], const int8_t *sA, int nca, int ar0, const int8_t *sB, int ncb, int br0, int ch0) {
    if (BK) {
        wstep<1, 1, NJ>(acc, sA, nca, ar0, sB, ncb, br0, ch0);
    } else {
        LLOOP(l) {
            const int g = l >> 2, tg = l & 3;
            NB_NOUNROLL for (int k = 0; k < 8; k++) { /* one 4-byte k word at a time: 2 A words, 1 B word live */
                const int cha = ch0 + (k >> 2), o4 = 4 * (k & 3);
                const u32 a0 = at_lds(sA + soff(ar0 + g, cha, nca) + o4), a1 = at_lds(sA + soff(ar0 + g + 8, cha, nca) + o4);
                NB_UNROLL for (int nj = 0; nj < NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    const u32 bw = at_lds(sB + soff(br0 + nj * 8 + 2 * tg + e, cha, ncb) + o4);
                    acc[LI][0][nj].x[e] = dp4a_(a0, bw, acc[LI][0][nj].x[e]);
                    acc[LI][0][nj].x[2 + e] = dp4a_(a1, bw, acc[LI][0][nj].x[2 + e]);
                }
            }
        }
    }
}
/* The four digit-plane products of one 32-query step of the dV block end, 16 channels (rows 0 .. 15 of the docT planes
 * D0 = hi, D1 = lo: tiles of 8 chunks per row, queries from chunk ch0): H += Ph D0, M += Ph D1 + Pl D0, L += Pl D1 with
 * ph, pl the A fragments of P16's hi and lo planes (lane stride as). Each B fragment (or word, BK = 0) is read once. */
template <int BK>
NB_D void at_mmaDD(FC (*H)[2], FC (*M)[2], FC (*L)[2], const FA *ph, const FA *pl, int as, const int8_t *D0,
                   const int8_t *D1, int ch0) {
    if (BK) {
        NB_UNROLL for (int p = 0; p < 2; p++) { /* one docT plane's fragments live at a time */
            FB b[NL][2];
            const int8_t *ad[NL];
            u32 rr[NL][4];
            LLOOP(l) ad[LI] = (p ? D1 : D0) + soff((l >> 4) * 8 + (l & 7), ch0 + ((l >> 3) & 1), 8);
            ldm4(rr, ad);
            LLOOP(l) {
                b[LI][0].x[0] = rr[LI][0];
                b[LI][0].x[1] = rr[LI][1];
                b[LI][1].x[0] = rr[LI][2];
                b[LI][1].x[1] = rr[LI][3];
            }
            NB_UNROLL for (int nj = 0; nj < 2; nj++) {
                if (p) {
                    mma_c(&M[0][nj], 2, ph, as, &b[0][nj], 2);
                    mma_c(&L[0][nj], 2, pl, as, &b[0][nj], 2);
                } else {
                    mma_c(&H[0][nj], 2, ph, as, &b[0][nj], 2);
                    mma_c(&M[0][nj], 2, pl, as, &b[0][nj], 2);
                }
            }
        }
    } else {
        LLOOP(l) {
            const int tg = l & 3;
            NB_NOUNROLL for (int k = 0; k < 8; k++) { /* one 4-byte k word at a time */
                u32 h[2], o[2]; /* that word of rows g and g + 8: hi and lo plane */
                at_aword(ph, as, l, k, &h[0], &h[1]);
                at_aword(pl, as, l, k, &o[0], &o[1]);
                NB_UNROLL for (int nj = 0; nj < 2; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    const int off = soff(nj * 8 + 2 * tg + e, ch0 + (k >> 2), 8) + 4 * (k & 3);
                    const u32 b0 = at_lds(D0 + off), b1 = at_lds(D1 + off);
                    NB_UNROLL for (int r = 0; r < 2; r++) {
                        H[LI][nj].x[2 * r + e] = dp4a_(h[r], b0, H[LI][nj].x[2 * r + e]);
                        M[LI][nj].x[2 * r + e] = dp4a_(o[r], b0, dp4a_(h[r], b1, M[LI][nj].x[2 * r + e]));
                        L[LI][nj].x[2 * r + e] = dp4a_(o[r], b1, L[LI][nj].x[2 * r + e]);
                    }
                }
            }
        }
    }
}
template <int NJ> NB_D void at_zero(FC (*acc)[NJ]) {
    LLOOP(l) AT_EL(NJ) acc[LI][nj].x[q] = 0;
}
template <int NJ> NB_D void at_x255(FC (*acc)[NJ]) {
    LLOOP(l) AT_EL(NJ) acc[LI][nj].x[q] *= 255;
}

/* ------------------------------------------------------------------ per-element recomputation */
/* Score accumulators are turned in place into nx = min(m - x, 40 2^16), x = the score's Q16 logit (exponent shift
 * t = eq8 + ek8 + 13) and m the row maximum. A key after the query (m - x < 0) gives some value in [0, 40 2^16] that
 * the caller discards. Two forms, chosen per lane and tile outside the element loop:
 *   32-bit  when every t of the tile is at most AT_T32 and |m| < 2^30: then |x| < 2^30 (nh_x32);
 *   64-bit  otherwise (nh_x16).
 * The choice uses at_tb(t base, m): the t base, or a value no exponent brings back below AT_T32. */
#define AT_T32 10
NB_D int at_tb(int t, i64 m) { return m < ((i64)1 << 30) && m > -((i64)1 << 30) ? t : 1 << 29; }
NB_D int at_nx32(int S, int t, int m) {
    const unsigned dm = (unsigned)(m - nh_x32(S, AT_T32 - t)); /* a negative m - x is above the limit too */
    return (int)(dm < (unsigned)X40 ? dm : (unsigned)X40);
}
NB_D int at_nx64(int S, int t, i64 m) {
    const i64 dm = m - nh_x16(S, t);
    return (int)(dm <= 0 ? 0 : (dm >= X40 ? X40 : dm));
}
/* query-stationary: lane l's tile S of 64 keys (PM: permuted columns) with the keys' ek8 in sEk, its two rows' t bases
 * rt and maxima rm */
template <int PM> NB_D void at_nxq(FC *S, int l, int fast, const int *sEk, const int *rt, const i64 *rm) {
    if (fast) {
        AT_EL(8) S[nj].x[q] = at_nx32(S[nj].x[q], rt[q >> 1] + sEk[PM ? at_pcol(l, nj, q) : fcol(l, nj, q)], (int)rm[q >> 1]);
    } else {
        AT_EL(8) S[nj].x[q] = at_nx64(S[nj].x[q], rt[q >> 1] + sEk[PM ? at_pcol(l, nj, q) : fcol(l, nj, q)], rm[q >> 1]);
    }
}
/* key-stationary: lane l's tile S of 32 queries (permuted columns) with their t bases and maxima in sEq, sM, and the
 * ek8 of its two keys */
NB_D void at_nxk(FC *S, int l, int fast, const int *sEq, const i64 *sM, const int *rEk) {
    if (fast) {
        AT_EL(4) S[nj].x[q] = at_nx32(S[nj].x[q], sEq[at_pcol(l, nj, q)] + rEk[q >> 1], (int)sM[at_pcol(l, nj, q)]);
    } else {
        AT_EL(4) S[nj].x[q] = at_nx64(S[nj].x[q], sEq[at_pcol(l, nj, q)] + rEk[q >> 1], sM[at_pcol(l, nj, q)]);
    }
}
/* P = rdiv(iexp(-nx) 2^15, Z) with the row's (R, sh) of nh_prow(Z) */
NB_D int at_Pn(int nx, u32 R, int sh) { return nh_pq(nh_iexp32((unsigned)nx), R, sh); }
/* out[w] = max of e[32 w .. 32 w + 31], w < 2 (global exponents, read by warps 0 and 1 of a 4-warp CTA) */
NB_D void at_max64(const int *e, int *out) {
    WLOOP(4, w) if (w < 2) {
        int v[NL];
        LLOOP(l) v[LI] = e[32 * w + l];
        at_wmaxi(v);
        LLOOP(l) if (l == 0) out[w] = v[LI];
    }
}
/* the per-row delta operands of nh_dsw: -D and the "largest term" exponent Edelta + bitlen|D| */
NB_D int at_mb(i64 D, int De) { return D ? De + bl64((u64)(D < 0 ? -D : D)) : NH_MNONE; }

/* out[w] = max over the live e of -e, over e[32 w .. 32 w + 31], w < 2 (-2^29 when all are EDEAD): minus the smallest
 * live exponent of a 64-key tile */
NB_D void at_maxneg64(const int *e, int *out) {
    WLOOP(4, w) if (w < 2) {
        int v[NL];
        LLOOP(l) v[LI] = e[32 * w + l] == EDEAD ? -(1 << 29) : -e[32 * w + l];
        at_wmaxi(v);
        LLOOP(l) if (l == 0) out[w] = v[LI];
    }
}
/* Chunk alignment without branches: shift(p, ta + tb - Wd) = al_term(p, at_amul(Wd), ta + tb + at_aoff(Wd)) (nbg_gemm.cuh:
 * |p| 2^max(Wd, 0) < 2^30 by the definition of the window Wd, shift counts clamped) */
NB_D int at_amul(int Wd) { return 1 << (1 + imax(Wd, 0)); }
NB_D int at_aoff(int Wd) { return imax(-Wd, 0); }
/* shift(p, s) of a dV chunk partial: |p| <= 128 32512^2 < 2^37 and s = ta + tb - Wd >= 7 (Wd = -7 - clog2 of the number of
 * chunks), so p >> (s - 1) is at most 128 32512^2 / 64 < 2^31 - 1 */
NB_D int at_term64(i64 p, int s) { return ((int)(p >> imin(s - 1, 63)) + 1) >> 1; }

/* ------------------------------------------------------------------ forward */
/* key tile kt (64 keys, rows permuted) with its exponents (sEm: their maxima, at_max64) and the PV chunk shift of its
 * key block per column */
NB_D void at_fload(const AttnP &a, int z, int h, int kt, int8_t *sK, int8_t *sV, int *sEk, int *sEm, int *sSh,
                   const int *sCmx) {
    const i64 zo = ((i64)z * a.H + h) * a.T;
    at_ldp<AT_NT4>(sK, a.k8 + z * a.Td, a.d, 64 * kt, 64, h * 64);
    at_load<AT_NT4>(sV, 4, a.vcT + z * a.Td, a.T, h * 64, 64, 64 * kt);
    TLOOP(AT_NT4, tid) if (tid < 64) {
        cp4(&sEk[tid], &a.ek8[zo + 64 * kt + tid]);
        sSh[tid] = clsh(sCmx[tid] - a.evc[((i64)z * a.d + h * 64 + tid) * a.NB + (kt >> 1)]) + at_aoff(a.WdPV);
    }
    at_max64(&a.ek8[zo + 64 * kt], sEm);
}

template <int BK, int TR> struct KAttnF { /* TR: trace build (the dbg arrays are set) */
    AttnP a;
    NB_HDM void operator()(int bx, int h, int z) const {
        AT_SMEM16 int8_t sQ[64 * 64], sK[2][64 * 64], sV[2][64 * 64];
        NB_SMEM int sEk[2][64], sEm[2][2], sSh[2][64], sCmx[64];
        NB_KREG FC S[WD(4)][NL][1][8];
        NB_KREG FC O[WD(4)][NL][8];  /* PV partial of the current key block */
        NB_KREG FC Os[WD(4)][NL][8]; /* aligned PV sum */
        NB_KREG FA Pa[WD(4)][NL][2];
        NB_KREG i64 rm[WD(4)][NL][2];
        NB_KREG int rq[WD(4)][NL][2], rz[WD(4)][NL][2];
        /* 64 queries q0 .. q0 + 63 (heaviest first) against the 64-key tiles 0 .. q0 / 64 */
        const int T = a.T, d = a.d, H = a.H, NB = a.NB, q0 = 64 * (2 * NB - 1 - bx), nkt = q0 / 64 + 1;
        const i64 zo = ((i64)z * H + h) * T;
        at_load64<AT_NT4>(sQ, a.q8 + z * a.Td, d, q0, 64, h * 64);
        TLOOP(AT_NT4, tid) if (tid < 64) {
            int mx = EDEAD;
            for (int b = 0; b < NB; b++) mx = imax(mx, a.evc[((i64)z * d + h * 64 + tid) * NB + b]);
            sCmx[tid] = mx;
        }
        at_fload(a, z, h, 0, sK[0], sV[0], sEk[0], sEm[0], sSh[0], sCmx);
        at_commit();
        WLOOP(4, w) LLOOP(l) {
            NB_UNROLL for (int r = 0; r < 2; r++) {
                rq[WI][LI][r] = a.eq8[zo + q0 + 16 * w + (l >> 2) + 8 * r] + 13; /* logit shift base */
                rm[WI][LI][r] = LLONG_MIN;
                rz[WI][LI][r] = 0;
            }
            AT_EL(8) {
                O[WI][LI][nj].x[q] = 0;
                Os[WI][LI][nj].x[q] = 0;
            }
        }
        /* pass 0 (u < nkt): row maxima of the Q16 scores over keys j <= i; pass 1: exp, Z, p8 (exponent -7) and PV */
        for (int u = 0; u < 2 * nkt; u++) {
            const int pass = u >= nkt, kt = u - pass * nkt, b = u & 1;
            at_wait();
            if (u + 1 < 2 * nkt) {
                const int nk = u + 1 >= nkt ? u + 1 - nkt : u + 1;
                at_fload(a, z, h, nk, sK[b ^ 1], sV[b ^ 1], sEk[b ^ 1], sEm[b ^ 1], sSh[b ^ 1], sCmx);
            }
            at_commit();
            WLOOP(4, w) {
                const int r0 = q0 + 16 * w;
                if (pass && kt == 0) {
                    at_qmaxl(&rm[WI][0][0], 2);
                    at_qmaxl(&rm[WI][0][1], 2);
                }
                if (64 * kt <= r0 + 15) { /* some key of the tile is visible to the warp's rows */
                    LLOOP(l) AT_EL(8) S[WI][LI][0][nj].x[q] = 0;
                    at_mmaS<BK, 8>(S[WI], sQ, 4, 16 * w, sK[b], 4, 0, 0);
                    at_mmaS<BK, 8>(S[WI], sQ, 4, 16 * w, sK[b], 4, 0, 2);
                    const int em = imax(sEm[b][0], sEm[b][1]);
                    if (!pass) {
                        LLOOP(l) {
                            i64 mx[2] = {rm[WI][LI][0], rm[WI][LI][1]};
                            /* trace: element (i, j) at row base + compile-time offset (no per-element addresses) */
                            const i64 tb = (zo + r0 + (l >> 2)) * T + 64 * kt + 4 * (l & 3);
                            if (imax(rq[WI][LI][0], rq[WI][LI][1]) + em <= a.t32) { /* every |x| < 2^30: 32-bit maxima */
                                int m32[2] = {INT_MIN, INT_MIN};
                                AT_EL(8) {
                                    const int jl = at_pcol(l, nj, q), j = 64 * kt + jl, i = r0 + (l >> 2) + 8 * (q >> 1);
                                    const int x = nh_x32(S[WI][LI][0][nj].x[q], AT_T32 - (rq[WI][LI][q >> 1] + sEk[b][jl]));
                                    m32[q >> 1] = imax(m32[q >> 1], j <= i ? x : INT_MIN);
                                    if (TR && j <= i) a.dbg_x[tb + 8 * (q >> 1) * T + (jl - 4 * (l & 3))] = x;
                                }
                                NB_UNROLL for (int r = 0; r < 2; r++) {
                                    const i64 v = m32[r] == INT_MIN ? LLONG_MIN : (i64)m32[r];
                                    mx[r] = v > mx[r] ? v : mx[r];
                                }
                            } else {
                                AT_EL(8) {
                                    const int jl = at_pcol(l, nj, q), j = 64 * kt + jl, i = r0 + (l >> 2) + 8 * (q >> 1);
                                    const i64 x = nh_x16(S[WI][LI][0][nj].x[q], rq[WI][LI][q >> 1] + sEk[b][jl]);
                                    mx[q >> 1] = j <= i && x > mx[q >> 1] ? x : mx[q >> 1];
                                    if (TR && j <= i) a.dbg_x[tb + 8 * (q >> 1) * T + (jl - 4 * (l & 3))] = x;
                                }
                            }
                            rm[WI][LI][0] = mx[0];
                            rm[WI][LI][1] = mx[1];
                        }
                    } else {
                        LLOOP(l) {
                            NB_UNROLL for (int f = 0; f < 2; f++) NB_UNROLL for (int k = 0; k < 4; k++) Pa[WI][LI][f].x[k] = 0;
                            int zs[2] = {0, 0};
                            const int tm = imax(at_tb(rq[WI][LI][0], rm[WI][LI][0]), at_tb(rq[WI][LI][1], rm[WI][LI][1]));
                            at_nxq<1>(S[WI][LI][0], l, tm + em <= a.t32, sEk[b], rq[WI][LI], rm[WI][LI]);
                            AT_EL(8) {
                                const int jl = at_pcol(l, nj, q), j = 64 * kt + jl, i = r0 + (l >> 2) + 8 * (q >> 1);
                                const int ex0 = nh_iexp32((unsigned)S[WI][LI][0][nj].x[q]), ex = j <= i ? ex0 : 0;
                                zs[q >> 1] += ex;
                                at_pack(&Pa[WI][LI][nj >> 2], nj & 3, q, imin(127, (ex + 256) >> 9)); /* p8 = rshift(ex, 9) */
                            }
                            rz[WI][LI][0] += zs[0];
                            rz[WI][LI][1] += zs[1];
                        }
                        at_mmaA<BK, 8>(O[WI], &Pa[WI][0][0], 2, sV[b], 4, 0);
                        at_mmaA<BK, 8>(O[WI], &Pa[WI][0][1], 2, sV[b], 4, 2);
                    }
                }
                if (pass && ((kt & 1) || kt == nkt - 1)) /* key block done: its chunk partial, rounded on its own, into the sum */
                    LLOOP(l) AT_EL(8) {
                        Os[WI][LI][nj].x[q] += al_term(O[WI][LI][nj].x[q], at_amul(a.WdPV), sSh[b][fcol(l, nj, q)]);
                        O[WI][LI][nj].x[q] = 0;
                    }
            }
        }
        /* o = (rdiv(C 2^32, Z), X - 16), X = -7 + cmx - Wd; then each (token, head) row of 64 to Q8 */
        WLOOP(4, w) {
            int rE[NL][2];
            at_qaddi(&rz[WI][0][0], 2);
            at_qaddi(&rz[WI][0][1], 2);
            LLOOP(l) {
                const u64 inv[2] = {nh_rinv(rz[WI][LI][0]), nh_rinv(rz[WI][LI][1])};
                int e[2] = {INT_MIN, INT_MIN};
                AT_EL(8) { /* o's value is kept for the second sweep in the (now free) score and partial registers */
                    const i64 ov = rdiv_inv_s((i64)Os[WI][LI][nj].x[q] * ((i64)1 << 32), rz[WI][LI][q >> 1], inv[q >> 1]);
                    S[WI][LI][0][nj].x[q] = (int)(u32)(u64)ov;
                    O[WI][LI][nj].x[q] = (int)(ov >> 32);
                    if (ov) e[q >> 1] = imax(e[q >> 1], req_cand(ov, -7 + sCmx[fcol(l, nj, q)] - a.WdPV - 16, Q8, 7));
                }
                rE[LI][0] = e[0];
                rE[LI][1] = e[1];
            }
            at_qmaxi(&rE[0][0], 2);
            at_qmaxi(&rE[0][1], 2);
            LLOOP(l) {
                AT_EL(8) {
                    const int c = fcol(l, nj, q), t = q0 + 16 * w + (l >> 2) + 8 * (q >> 1);
                    const i64 ov = (i64)(((u64)(u32)O[WI][LI][nj].x[q] << 32) | (u32)S[WI][LI][0][nj].x[q]);
                    const int oe = -7 + sCmx[c] - a.WdPV - 16;
                    a.o8[z * a.Td + (i64)t * d + h * 64 + c] = (int8_t)(ov ? shf(ov, rE[LI][q >> 1] - oe) : 0);
                    if (a.dbg_ov) {
                        a.dbg_ov[z * a.Td + (i64)t * d + h * 64 + c] = ov;
                        a.dbg_oe[z * a.Td + (i64)t * d + h * 64 + c] = ov ? oe : 0;
                    }
                }
                if ((l & 3) == 0)
                    NB_UNROLL for (int r = 0; r < 2; r++) {
                        const int t = q0 + 16 * w + (l >> 2) + 8 * r;
                        a.eo8[((i64)z * T + t) * H + h] = rE[LI][r] == INT_MIN ? EDEAD : rE[LI][r];
                        a.mrow[zo + t] = rm[WI][LI][r];
                        a.Zrow[zo + t] = rz[WI][LI][r];
                    }
            }
        }
    }
};

/* ------------------------------------------------------------------ backward, query-stationary passes
 * MODE 0 (KAttnD): delta per query (D, Edelta) and the P tile exponents ep; it also clears the head's dQ sums.
 * MODE 1 (KAttnS): the dS tile exponents eds. MODE 2 (KAttnPt, trace builds only): the P and dP trace, kept out of
 * KAttnD so that its 64-bit delta sums and the trace stores are never live together. All recompute S, P and
 * dP = 255 (do_hi v8^T) + (do_lo v8^T) per 64-key tile (one accumulator by Horner order: |255 hi| < 2^28.1,
 * |dPv| < 2^28). */
NB_D void at_rload(const AttnP &a, int z, int h, int kt, int8_t *sK, int8_t *sV, int *sEk, int *sEm, int *sEv, int *sVm) {
    const i64 zo = ((i64)z * a.H + h) * a.T;
    at_load64<AT_NT4>(sK, a.k8 + z * a.Td, a.d, 64 * kt, 64, h * 64);
    at_load64<AT_NT4>(sV, a.v8 + z * a.Td, a.d, 64 * kt, 64, h * 64);
    TLOOP(AT_NT4, tid) if (tid < 64) {
        cp4(&sEk[tid], &a.ek8[zo + 64 * kt + tid]);
        cp4(&sEv[tid], &a.ev8[zo + 64 * kt + tid]);
    }
    at_max64(&a.ek8[zo + 64 * kt], sEm);
    at_maxneg64(&a.ev8[zo + 64 * kt], sVm);
}

/* WP (MODE 0 only): every P also goes to the stored P, through a double-buffered shared tile copied out after the next
 * barrier (at_pout). */
template <int BK, int MODE, int TR, int WP> NB_DM void at_rowpass(const AttnP &a, int bx, int h, int z) {
    AT_SMEM16 int8_t sQ[64 * 64], sDh[64 * 64], sDl[64 * 64], sK[2][64 * 64], sV[2][64 * 64], sP[2][WP ? 64 * 128 : 16];
    NB_SMEM int sEk[2][64], sEm[2][2], sVm[2][2], sEv[2][64], sMx[AT_NBMAX][4];
    NB_KREG FC S[WD(4)][NL][1][8];
    NB_KREG FC Pd[WD(4)][NL][1][8];
    NB_KREG i64 rm[WD(4)][NL][2], rD[WD(4)][NL][2];
    NB_KREG u32 rR[WD(4)][NL][2];
    NB_KREG int rH[WD(4)][NL][2], rq[WD(4)][NL][2], rEdo[WD(4)][NL][2], rEv[WD(4)][NL][2], rDe[WD(4)][NL][2], rPs[WD(4)][NL][2];
    NB_KREG int rMb[WD(4)][NL][2];
    NB_KREG int tmx[WD(4)][NL];
    /* 64 queries q0 .. q0 + 63 (heaviest first, half of query block bi) against the 64-key tiles 0 .. q0 / 64 */
    const int T = a.T, d = a.d, H = a.H, NB = a.NB, q0 = 64 * (2 * NB - 1 - bx), bi = q0 >> 7, nkt = q0 / 64 + 1;
    const i64 zo = ((i64)z * H + h) * T;
    const int idm = MODE == 1 ? INT_MIN : 0; /* identity of the tile maximum */
    at_load64<AT_NT4>(sQ, a.q8 + z * a.Td, d, q0, 64, h * 64);
    at_load64<AT_NT4>(sDh, a.do16 + 2 * z * a.Td, d, q0, 64, h * 64);
    at_load64<AT_NT4>(sDl, a.do16 + (2 * z + 1) * a.Td, d, q0, 64, h * 64);
    at_rload(a, z, h, 0, sK[0], sV[0], sEk[0], sEm[0], sEv[0], sVm[0]);
    at_commit();
    if (!MODE) /* the dQ sums of the block's queries (KAttnKQ adds into them) */
        TLOOP(AT_NT4, tid) for (int k = tid; k < 64 * 16; k += AT_NT4) {
            int *p = a.dq + ((i64)z * T + q0 + (k >> 4)) * 3 * d + h * 64 + 4 * (k & 15);
            p[0] = p[1] = p[2] = p[3] = 0;
        }
    WLOOP(4, w) LLOOP(l) {
        NB_UNROLL for (int r = 0; r < 2; r++) {
            const i64 o = zo + q0 + 16 * w + (l >> 2) + 8 * r;
            rm[WI][LI][r] = a.mrow[o];
            if (MODE == 0) { /* the rows' division by Z, kept for the other backward kernels */
                nh_prow((unsigned)a.Zrow[o], &rR[WI][LI][r], &rH[WI][LI][r]);
                if ((l & 3) == 0) {
                    a.Pr[2 * o] = rR[WI][LI][r];
                    a.Pr[2 * o + 1] = (u32)rH[WI][LI][r];
                }
            } else {
                rR[WI][LI][r] = a.Pr[2 * o];
                rH[WI][LI][r] = (int)a.Pr[2 * o + 1];
            }
            rq[WI][LI][r] = a.eq8[o] + 13; /* logit shift base */
            rEdo[WI][LI][r] = a.Edo[o];
            rEv[WI][LI][r] = a.Ev[o];
            /* MODE 0: the delta sum; MODE 1: -D, Edelta and the delta term's largest exponent */
            rD[WI][LI][r] = MODE == 1 ? -a.Dv[o] : 0;
            rDe[WI][LI][r] = MODE == 1 ? a.De[o] : 0;
            rMb[WI][LI][r] = MODE == 1 ? at_mb(a.Dv[o], a.De[o]) : 0;
            rPs[WI][LI][r] = 0;
        }
        tmx[WI][LI] = idm;
    }
    for (int kt = 0; kt < nkt; kt++) {
        const int b = kt & 1;
        at_wait();
        if (WP && kt) at_pout(a, z, h, q0 >> 6, kt - 1, sP[b ^ 1]); /* refilled after the next barrier */
        if (kt + 1 < nkt) at_rload(a, z, h, kt + 1, sK[b ^ 1], sV[b ^ 1], sEk[b ^ 1], sEm[b ^ 1], sEv[b ^ 1], sVm[b ^ 1]);
        at_commit();
        WLOOP(4, w) {
            const int r0 = q0 + 16 * w;
            if (64 * kt <= r0 + 15) {
                LLOOP(l) AT_EL(8) {
                    S[WI][LI][0][nj].x[q] = 0;
                    Pd[WI][LI][0][nj].x[q] = 0;
                }
                at_mmaS<BK, 8>(S[WI], sQ, 4, 16 * w, sK[b], 4, 0, 0);
                at_mmaS<BK, 8>(S[WI], sQ, 4, 16 * w, sK[b], 4, 0, 2);
                at_mmaS<BK, 8>(Pd[WI], sDh, 4, 16 * w, sV[b], 4, 0, 0);
                at_mmaS<BK, 8>(Pd[WI], sDh, 4, 16 * w, sV[b], 4, 0, 2);
                LLOOP(l) AT_EL(8) Pd[WI][LI][0][nj].x[q] *= 255;
                at_mmaS<BK, 8>(Pd[WI], sDl, 4, 16 * w, sV[b], 4, 0, 0);
                at_mmaS<BK, 8>(Pd[WI], sDl, 4, 16 * w, sV[b], 4, 0, 2);
                const int em = imax(sEm[b][0], sEm[b][1]);
                LLOOP(l) {
                    const int tm = imax(at_tb(rq[WI][LI][0], rm[WI][LI][0]), at_tb(rq[WI][LI][1], rm[WI][LI][1]));
                    at_nxq<0>(S[WI][LI][0], l, tm + em <= a.t32, sEk[b], rq[WI][LI], rm[WI][LI]);
                    int pm = tmx[WI][LI];
                    i64 D[2] = {rD[WI][LI][0], rD[WI][LI][1]};
                    /* trace: element (i, j) at row base + compile-time offset (no per-element addresses) */
                    const i64 tb = (zo + r0 + (l >> 2)) * T + 64 * kt + 2 * (l & 3);
                    int ps[2] = {rPs[WI][LI][0], rPs[WI][LI][1]};
                    u32 pw[8][2] = {}; /* WP: the lane's P values, two per word (columns 2 t, 2 t + 1 of fragment nj) */
                    AT_EL(8) { /* the probabilities, in place of the scores (0 for keys after the query) */
                        const int hr = q >> 1, P0 = at_Pn(S[WI][LI][0][nj].x[q], rR[WI][LI][hr], rH[WI][LI][hr]);
                        const int P = 64 * kt + fcol(l, nj, q) <= r0 + (l >> 2) + 8 * hr ? P0 : 0;
                        S[WI][LI][0][nj].x[q] = P;
                        if (MODE == 0) pm = imax(pm, P);
                        if (WP) pw[nj][hr] |= (u32)P << (16 * (q & 1));
                    }
                    if (MODE == 0) {
                        /* delta: the exact products P_ij dPv_ij, each shifted on its own against Ev_i - ev8_j - DG (a
                         * nonzero product has live do16_i and v8_j, and ev8_j <= Ev_i; a zero one adds 0). Short form
                         * (nh_dhalf) when no live key of the tile is more than 15 below the rows' Ev. */
                        const int fd = !a.fx && imax(rEv[WI][LI][0], rEv[WI][LI][1]) + imax(sVm[b][0], sVm[b][1]) <= 15;
                        if (fd) {
                            i64 Hd[2] = {0, 0};
                            AT_EL(8)
                                Hd[q >> 1] += nh_dhalf(S[WI][LI][0][nj].x[q], Pd[WI][LI][0][nj].x[q],
                                                       15 - rEv[WI][LI][q >> 1] + sEv[b][fcol(l, nj, q)]);
                            D[0] += 2 * Hd[0];
                            D[1] += 2 * Hd[1];
                        } else {
                            AT_EL(8)
                                D[q >> 1] += nh_shf64((i64)S[WI][LI][0][nj].x[q] * Pd[WI][LI][0][nj].x[q],
                                                      rEv[WI][LI][q >> 1] - sEv[b][fcol(l, nj, q)] - NH_DG);
                        }
                        if (l == 0) {
                            AT_COUNT(AC_DT, 1);
                            AT_COUNT(AC_DX, !fd);
                        }
                        if (a.rmaxp) AT_EL(8) ps[q >> 1] += S[WI][LI][0][nj].x[q]; /* the row-sum diagnostic */
                    }
                    if (MODE) AT_EL(8) {
                        const int c = fcol(l, nj, q), j = 64 * kt + c, hr = q >> 1, i = r0 + (l >> 2) + 8 * hr;
                        const int P = S[WI][LI][0][nj].x[q], dPv = Pd[WI][LI][0][nj].x[q];
                        const i64 o = tb + 8 * hr * T + (c - 2 * (l & 3));
                        if (MODE == 2) {
                            if (j <= i) {
                                a.dbg_P[o] = P;
                                a.dbg_dPv[o] = dPv;
                            }
                        } else {
                            int E;
                            const i64 dw = nh_dsw(P, dPv, rEdo[WI][LI][hr] + sEv[b][c], D[hr], rDe[WI][LI][hr], rMb[WI][LI][hr], &E);
                            pm = dw ? imax(pm, nh_reqc16(dw, E - 18)) : pm;
                            if (TR && j <= i) {
                                a.dbg_dSv[o] = dw;
                                a.dbg_dSe[o] = dw ? E - 18 : 0;
                            }
                        }
                    }
                    if (WP)
                        NB_UNROLL for (int nj = 0; nj < 8; nj++) NB_UNROLL for (int hr = 0; hr < 2; hr++)
                            at_st32(sP[b] + soff(16 * w + (l >> 2) + 8 * hr, nj, 8) + 4 * (l & 3), pw[nj][hr]);
                    tmx[WI][LI] = pm;
                    if (!MODE) {
                        rD[WI][LI][0] = D[0];
                        rD[WI][LI][1] = D[1];
                        rPs[WI][LI][0] = ps[0];
                        rPs[WI][LI][1] = ps[1];
                    }
                }
            }
            if ((kt & 1) || kt == nkt - 1) { /* key block kt / 2 done (for these queries): the warp's maximum */
                at_wmaxi(&tmx[WI][0]);
                LLOOP(l) {
                    if (l == 0) sMx[kt >> 1][w] = tmx[WI][LI];
                    tmx[WI][LI] = idm;
                }
            }
        }
    }
    SYNC();
    if (WP) at_pout(a, z, h, q0 >> 6, nkt - 1, sP[(nkt - 1) & 1]);
    /* tile exponents of the query block (EDEAD-initialized; the two 64-query halves combine by integer maxima):
     * ep = req of the tile's largest P (req is monotone in |P|), eds = the largest req candidate of its dS entries */
    if (MODE < 2)
        TLOOP(AT_NT4, tid) if (tid <= bi) {
            int mx = idm;
            for (int w = 0; w < 4; w++) mx = imax(mx, sMx[tid][w]);
            int *e = (MODE ? a.eds : a.ep) + (((i64)z * H + h) * NB + bi) * NB + tid;
            if (MODE ? mx != INT_MIN : mx > 0) at_maxi(e, MODE ? mx : req_cand(mx, -15, Q16, 15));
        }
    if (!MODE) /* delta of each row: (D, Edo - 15 + Ev - DG), the zero entry if do16 or every v8_j is empty */
        WLOOP(4, w) {
            at_qaddl(&rD[WI][0][0], 2);
            at_qaddl(&rD[WI][0][1], 2);
            at_qaddi(&rPs[WI][0][0], 2);
            at_qaddi(&rPs[WI][0][1], 2);
            LLOOP(l) if ((l & 3) == 0) NB_UNROLL for (int r = 0; r < 2; r++) {
                const i64 o = zo + q0 + 16 * w + (l >> 2) + 8 * r;
                const int Edo = rEdo[WI][LI][r], Ev = rEv[WI][LI][r];
                const i64 D = rD[WI][LI][r];
                const int live = Edo != EDEAD && Ev != EDEAD && D;
                a.Dv[o] = live ? D : 0;
                a.De[o] = live ? Edo - 15 + Ev - NH_DG : 0;
                if (a.rmaxp) at_maxl(&a.rmaxp[z], iabs_(32768 - (i64)rPs[WI][LI][r]));
            }
        }
}
template <int BK, int WP> struct KAttnD {
    AttnP a;
    NB_HDM void operator()(int bx, int h, int z) const { at_rowpass<BK, 0, 0, WP>(a, bx, h, z); }
};
template <int BK> struct KAttnPt {
    AttnP a;
    NB_HDM void operator()(int bx, int h, int z) const { at_rowpass<BK, 2, 1, 0>(a, bx, h, z); }
};
template <int BK, int TR> struct KAttnS {
    AttnP a;
    NB_HDM void operator()(int bx, int h, int z) const { at_rowpass<BK, 1, TR, 0>(a, bx, h, z); }
};

/* The dS tile exponents from the stored P, in two kernels without the scores and the probabilities. KAttnSf brackets
 * each tile's exponent from the extremes of dS in short arithmetic (nh_dshi, nh_dscand): the lower ends go to eds, the
 * upper ends to edh, as integer maxima over rows, warps and the tile's two 64-query halves (a maximum of brackets
 * brackets the maximum). Where both ends agree, eds is the exponent. KAttnSp then recomputes only the other tiles
 * exactly; its maxima go into eds too, which holds at most the true exponent, so the result is exact. A CTA with no open
 * tile ends at once. The trace variant recomputes every tile.
 * The do16 planes stay in registers as A fragments (staged once through the second P buffer), so a CTA needs 26 KB of
 * shared memory. P is stored as 0 for keys after the query, so dS is 0 there without a mask. */
NB_D void at_spload(const AttnP &a, int z, int h, int q0, int kt, int8_t *sP, int8_t *sV, int *sEv) {
    const i64 zo = ((i64)z * a.H + h) * a.T;
    at_pin<AT_NT4>(a, z, h, q0, 64, 64 * kt, 8, sP);
    at_load64<AT_NT4>(sV, a.v8 + z * a.Td, a.d, 64 * kt, 64, h * 64);
    TLOOP(AT_NT4, tid) if (tid < 64) cp4(&sEv[tid], &a.ev8[zo + 64 * kt + tid]);
}
template <int BK> struct KAttnSf {
    AttnP a;
    NB_HDM void operator()(int bx, int h, int z) const {
        AT_SMEM16 int8_t sP[2][64 * 128], sV[2][64 * 64];
        NB_SMEM int sEv[2][64], sVm[2][2], sMl[AT_NBMAX][4], sMh[AT_NBMAX][4];
        NB_KREG FA Da[WD(4)][NL][2][2]; /* do16 plane (hi, lo), k step */
        NB_KREG FC Pd[WD(4)][NL][8];
        NB_KREG i64 rN[WD(4)][NL][2];                       /* -D >> 14 */
        NB_KREG int rT[WD(4)][NL][2], rB[WD(4)][NL][2];     /* 17 - Ev; Edo + Ev - 31 (NH_MNONE: an empty row) */
        NB_KREG int hx[WD(4)][NL][2], hn[WD(4)][NL][2];     /* extremes of h over the key block */
        NB_KREG int bad[WD(4)][NL];                         /* a tile outside the short form's range */
        const int T = a.T, d = a.d, H = a.H, NB = a.NB, q0 = 64 * (2 * NB - 1 - bx), bi = q0 >> 7, nkt = q0 / 64 + 1;
        const i64 zo = ((i64)z * H + h) * T;
        at_load64<AT_NT4>(sP[1], a.do16 + 2 * z * a.Td, d, q0, 64, h * 64);
        at_load64<AT_NT4>(sP[1] + 64 * 64, a.do16 + (2 * z + 1) * a.Td, d, q0, 64, h * 64);
        at_spload(a, z, h, q0, 0, sP[0], sV[0], sEv[0]);
        at_maxneg64(&a.ev8[zo], sVm[0]);
        at_commit();
        WLOOP(4, w) LLOOP(l) {
            NB_UNROLL for (int r = 0; r < 2; r++) {
                const i64 o = zo + q0 + 16 * w + (l >> 2) + 8 * r;
                const int Edo = a.Edo[o], Ev = a.Ev[o], dead = Edo == EDEAD || Ev == EDEAD;
                rN[WI][LI][r] = -a.Dv[o] >> 14;
                rT[WI][LI][r] = dead ? 1 << 20 : 17 - Ev; /* an empty row fits any key */
                rB[WI][LI][r] = dead ? NH_MNONE : Edo + Ev - 31;
                hx[WI][LI][r] = hn[WI][LI][r] = 0;
            }
            bad[WI][LI] = 0;
        }
        at_wait();
        WLOOP(4, w) NB_UNROLL for (int p = 0; p < 2; p++) NB_UNROLL for (int ks = 0; ks < 2; ks++)
            at_ldA<BK>(&Da[WI][0][p][ks], 4, sP[1] + 64 * 64 * p, 4, 16 * w, 2 * ks);
        for (int kt = 0; kt < nkt; kt++) {
            const int b = kt & 1;
            at_wait(); /* also: every warp is done with the staged do16 planes */
            if (kt + 1 < nkt) {
                at_spload(a, z, h, q0, kt + 1, sP[b ^ 1], sV[b ^ 1], sEv[b ^ 1]);
                at_maxneg64(&a.ev8[zo + 64 * (kt + 1)], sVm[b ^ 1]);
            }
            at_commit();
            WLOOP(4, w) {
                at_zero<8>(Pd[WI]);
                at_mmaA<BK, 8>(Pd[WI], &Da[WI][0][0][0], 4, sV[b], 4, 0);
                at_mmaA<BK, 8>(Pd[WI], &Da[WI][0][0][1], 4, sV[b], 4, 2);
                at_x255<8>(Pd[WI]);
                at_mmaA<BK, 8>(Pd[WI], &Da[WI][0][1][0], 4, sV[b], 4, 0);
                at_mmaA<BK, 8>(Pd[WI], &Da[WI][0][1][1], 4, sV[b], 4, 2);
                LLOOP(l) {
                    /* every live key within 17 of the rows' Ev: 17 - Ev + (smallest live ev8) >= 0 */
                    if (!a.fx && imin(rT[WI][LI][0], rT[WI][LI][1]) >= imax(sVm[b][0], sVm[b][1])) {
                        int x[2] = {hx[WI][LI][0], hx[WI][LI][1]}, n[2] = {hn[WI][LI][0], hn[WI][LI][1]};
                        NB_UNROLL for (int nj = 0; nj < 8; nj++) NB_UNROLL for (int hr = 0; hr < 2; hr++) {
                            const u32 pw = ld32s(sP[b] + soff(16 * w + (l >> 2) + 8 * hr, nj, 8) + 4 * (l & 3));
                            NB_UNROLL for (int e = 0; e < 2; e++) {
                                const int v = nh_dshi((int)(e ? pw >> 16 : pw & 0xffff), Pd[WI][LI][nj].x[2 * hr + e],
                                                      rT[WI][LI][hr] + sEv[b][fcol(l, nj, e)], rN[WI][LI][hr]);
                                x[hr] = imax(x[hr], v);
                                n[hr] = imin(n[hr], v);
                            }
                        }
                        NB_UNROLL for (int r = 0; r < 2; r++) {
                            hx[WI][LI][r] = x[r];
                            hn[WI][LI][r] = n[r];
                        }
                    } else {
                        bad[WI][LI] = 1;
                    }
                }
                if ((kt & 1) || kt == nkt - 1) { /* key block kt / 2 done (for these queries): the warp's bracket */
                    int lo[NL], hi[NL];
                    LLOOP(l) {
                        lo[LI] = hi[LI] = NH_MNONE;
                        NB_UNROLL for (int r = 0; r < 2; r++) {
                            int cl, ch;
                            nh_dscand(hx[WI][LI][r], hn[WI][LI][r], rB[WI][LI][r], &cl, &ch);
                            if (rB[WI][LI][r] != NH_MNONE) {
                                lo[LI] = imax(lo[LI], cl);
                                hi[LI] = imax(hi[LI], ch);
                            }
                            hx[WI][LI][r] = hn[WI][LI][r] = 0;
                        }
                        if (bad[WI][LI]) hi[LI] = 1 << 28; /* leaves the tile open */
                        bad[WI][LI] = 0;
                    }
                    at_wmaxi(lo);
                    at_wmaxi(hi);
                    LLOOP(l) if (l == 0) {
                        sMl[kt >> 1][w] = lo[LI];
                        sMh[kt >> 1][w] = hi[LI];
                    }
                }
            }
        }
        SYNC();
        TLOOP(AT_NT4, tid) if (tid <= bi) { /* below EDEAD (no live row): leaves the EDEAD-initialized entries */
            int lo = NH_MNONE, hi = NH_MNONE;
            for (int w = 0; w < 4; w++) {
                lo = imax(lo, sMl[tid][w]);
                hi = imax(hi, sMh[tid][w]);
            }
            const i64 o = (((i64)z * H + h) * NB + bi) * NB + tid;
            at_maxi(a.eds + o, lo);
            at_maxi(a.edh + o, hi);
        }
    }
};
template <int BK, int TR> struct KAttnSp {
    AttnP a;
    NB_HDM void operator()(int bx, int h, int z) const {
        AT_SMEM16 int8_t sP[2][64 * 128], sV[2][64 * 64];
        NB_SMEM int sEv[2][64], sMx[AT_NBMAX][4], sTl[2 * AT_NBMAX], sNt;
        NB_KREG FA Da[WD(4)][NL][2][2]; /* do16 plane (hi, lo), k step */
        NB_KREG FC Pd[WD(4)][NL][8];
        NB_KREG i64 rD[WD(4)][NL][2];
        NB_KREG int rEdo[WD(4)][NL][2], rDe[WD(4)][NL][2], rMb[WD(4)][NL][2];
        NB_KREG int tmx[WD(4)][NL];
        const int T = a.T, d = a.d, H = a.H, NB = a.NB, q0 = 64 * (2 * NB - 1 - bx), bi = q0 >> 7, nkt = q0 / 64 + 1;
        const i64 zo = ((i64)z * H + h) * T;
        /* the key tiles of the open key blocks: one thread reads the brackets (other CTAs raise eds meanwhile; a tile that
         * closes that way has reached its upper end, the exponent) and every thread follows its list */
        TLOOP(AT_NT4, tid) if (tid == 0) {
            const i64 o = (((i64)z * H + h) * NB + bi) * NB;
            int n = 0;
            for (int bj = 0; bj <= bi; bj++)
                if (TR || a.eds[o + bj] != a.edh[o + bj]) {
                    sTl[n++] = 2 * bj;
                    if (2 * bj + 1 < nkt) sTl[n++] = 2 * bj + 1;
                    AT_COUNT(AC_SX, 1);
                }
            sNt = n;
            AT_COUNT(AC_ST, bi + 1);
        }
        SYNC();
        const int nt = sNt;
        if (!nt) return;
        at_load64<AT_NT4>(sP[1], a.do16 + 2 * z * a.Td, d, q0, 64, h * 64);
        at_load64<AT_NT4>(sP[1] + 64 * 64, a.do16 + (2 * z + 1) * a.Td, d, q0, 64, h * 64);
        at_spload(a, z, h, q0, sTl[0], sP[0], sV[0], sEv[0]);
        at_commit();
        WLOOP(4, w) LLOOP(l) {
            NB_UNROLL for (int r = 0; r < 2; r++) {
                const i64 o = zo + q0 + 16 * w + (l >> 2) + 8 * r;
                rEdo[WI][LI][r] = a.Edo[o];
                rD[WI][LI][r] = -a.Dv[o];
                rDe[WI][LI][r] = a.De[o];
                rMb[WI][LI][r] = at_mb(a.Dv[o], a.De[o]);
            }
            tmx[WI][LI] = INT_MIN;
        }
        at_wait();
        WLOOP(4, w) NB_UNROLL for (int p = 0; p < 2; p++) NB_UNROLL for (int ks = 0; ks < 2; ks++)
            at_ldA<BK>(&Da[WI][0][p][ks], 4, sP[1] + 64 * 64 * p, 4, 16 * w, 2 * ks);
        for (int u = 0; u < nt; u++) {
            const int b = u & 1, kt = sTl[u];
            at_wait(); /* also: every warp is done with the staged do16 planes */
            if (u + 1 < nt) at_spload(a, z, h, q0, sTl[u + 1], sP[b ^ 1], sV[b ^ 1], sEv[b ^ 1]);
            at_commit();
            WLOOP(4, w) {
                const int r0 = q0 + 16 * w;
                at_zero<8>(Pd[WI]);
                at_mmaA<BK, 8>(Pd[WI], &Da[WI][0][0][0], 4, sV[b], 4, 0);
                at_mmaA<BK, 8>(Pd[WI], &Da[WI][0][0][1], 4, sV[b], 4, 2);
                at_x255<8>(Pd[WI]);
                at_mmaA<BK, 8>(Pd[WI], &Da[WI][0][1][0], 4, sV[b], 4, 0);
                at_mmaA<BK, 8>(Pd[WI], &Da[WI][0][1][1], 4, sV[b], 4, 2);
                LLOOP(l) {
                    int pm = tmx[WI][LI];
                    const i64 tb = (zo + r0 + (l >> 2)) * T + 64 * kt + 2 * (l & 3); /* trace row base, as at_rowpass */
                    NB_UNROLL for (int nj = 0; nj < 8; nj++) NB_UNROLL for (int hr = 0; hr < 2; hr++) {
                        const u32 pw = ld32s(sP[b] + soff(16 * w + (l >> 2) + 8 * hr, nj, 8) + 4 * (l & 3));
                        NB_UNROLL for (int e = 0; e < 2; e++) {
                            const int c = fcol(l, nj, e), P = (int)(e ? pw >> 16 : pw & 0xffff);
                            int E;
                            const i64 dw = nh_dsw(P, Pd[WI][LI][nj].x[2 * hr + e], rEdo[WI][LI][hr] + sEv[b][c], rD[WI][LI][hr],
                                                  rDe[WI][LI][hr], rMb[WI][LI][hr], &E);
                            pm = dw ? imax(pm, nh_reqc16(dw, E - 18)) : pm;
                            if (TR && 64 * kt + c <= r0 + (l >> 2) + 8 * hr) {
                                const i64 o = tb + 8 * hr * T + (c - 2 * (l & 3));
                                a.dbg_dSv[o] = dw;
                                a.dbg_dSe[o] = dw ? E - 18 : 0;
                            }
                        }
                    }
                    tmx[WI][LI] = pm;
                }
                if ((kt & 1) || kt == nkt - 1) { /* key block kt / 2 done (for these queries): the warp's maximum */
                    at_wmaxi(&tmx[WI][0]);
                    LLOOP(l) {
                        if (l == 0) sMx[kt >> 1][w] = tmx[WI][LI];
                        tmx[WI][LI] = INT_MIN;
                    }
                }
            }
        }
        SYNC();
        TLOOP(AT_NT4, tid) if (tid < nt) { /* as at_rowpass: integer maxima over the tile's two 64-query halves */
            const int kt = sTl[tid];
            if ((kt & 1) || kt == nkt - 1) {
                int mx = INT_MIN;
                for (int w = 0; w < 4; w++) mx = imax(mx, sMx[kt >> 1][w]);
                if (mx != INT_MIN) at_maxi(a.eds + (((i64)z * H + h) * NB + bi) * NB + (kt >> 1), mx);
            }
        }
    }
};

/* ------------------------------------------------------------------ backward, key-stationary
 * Sub-tile u of key block bj: query block bi = bj + u / 4, queries qs = 128 bi + 32 (u % 4) .. + 31, rows permuted.
 * Per query (logical order), to recompute P (not SP): m, the division by Z (R, sh), eq8 + 13, and per sub-tile the
 * largest t base E[2] of its queries (at_tb); for KAttnKQ, Edo, -D, De and the largest exponent of the delta term; per
 * sub-tile the tile exponent E[0] (ep or eds of (bi, bj)) and, for KAttnKQ, E[1] = the dQ row shift
 * clsh(max_b eds[bi][b] - eds[bi][bj]). With the stored P (SP) the sub-tile's P rows replace the query rows (at_pin),
 * and KAttnKQ gets the constants of the short dS16 form per query, sF[4 i] = (t, s, kap, -) and sN[2 i] = (nD >> G,
 * half) of nh_ds16p, with E[2] = the largest -t: a live key below that (or any key, when a query has no short form) sends
 * the warp to the exact form. */
template <int NT, int SP>
NB_D void at_sload(const AttnP &a, int z, int h, int bj, int u, int kq, int8_t *sQ, int8_t *sDh, int8_t *sDl, i64 *sM,
                   u32 *sR, int *sH, int *sEq, int *sEdo, i64 *sD, int *sDe, int *sMb, int *sE, int *sF, i64 *sN) {
    const int NB = a.NB, bi = bj + (u >> 2), qs = bi * 128 + 32 * (u & 3);
    const i64 zo = ((i64)z * a.H + h) * a.T;
    if (!SP) at_ldp<NT>(sQ, a.q8 + z * a.Td, a.d, qs, 32, h * 64);
    if (kq) {
        at_ldp<NT>(sDh, a.do16 + 2 * z * a.Td, a.d, qs, 32, h * 64);
        at_ldp<NT>(sDl, a.do16 + (2 * z + 1) * a.Td, a.d, qs, 32, h * 64);
    }
    TLOOP(NT, tid) {
        if (tid < 32) {
            const i64 o = zo + qs + tid;
            if (!SP) {
                sM[tid] = a.mrow[o];
                sR[tid] = a.Pr[2 * o];
                sH[tid] = (int)a.Pr[2 * o + 1];
                sEq[tid] = a.eq8[o] + 13; /* logit shift base */
            }
            if (kq) { /* dS operands: Edo, -D, Edelta and the delta term's largest exponent */
                sEdo[tid] = a.Edo[o];
                sD[tid] = -a.Dv[o];
                sDe[tid] = a.De[o];
                sMb[tid] = at_mb(a.Dv[o], a.De[o]);
            }
        }
        if (tid == 32) {
            const int *e = (kq ? a.eds : a.ep) + (((i64)z * a.H + h) * NB + bi) * NB;
            sE[0] = e[bj];
            if (kq) {
                int mx = EDEAD;
                for (int b = 0; b <= bi; b++) mx = imax(mx, e[b]);
                sE[1] = clsh(mx - e[bj]);
            }
        }
    }
    WLOOP(NT / 32, w) if (w == 0 && (!SP || kq)) {
        int v[NL];
        LLOOP(l) {
            const i64 o = zo + qs + l;
            if (!SP) {
                v[LI] = at_tb(a.eq8[o] + 13, a.mrow[o]);
            } else {
                const int Edo = a.Edo[o], Ev = a.Ev[o], Eds = a.eds[(((i64)z * a.H + h) * NB + bi) * NB + bj];
                int f[4] = {0, 0, 0, 0};
                i64 nd, hf;
                const int ok = nh_ds16p(Edo == EDEAD || Ev == EDEAD || Eds == EDEAD, Edo, Ev, Eds, -a.Dv[o], &f[0], &f[1], &f[2],
                                        &nd, &hf);
                st_i4(sF + 4 * l, f);
                sN[2 * l] = nd;
                sN[2 * l + 1] = hf;
                v[LI] = ok ? -f[0] : 1 << 30;
            }
        }
        at_wmaxi(v);
        LLOOP(l) if (l == 0) sE[2] = v[LI];
    }
}

/* dV = P16^T dO per key block: warp w's 16 keys against 32-query sub-tiles; per sub-tile the P16 digit planes stay
 * in registers as A fragments (shifted in, four per query block), and at the block's end its chunk partial
 * p = 255^2 hh + 255 (hl + lh) + ll is formed from the sums hh, hl + lh and ll (255 hh + hl + lh in i32, < 2^29.1; p
 * in i64, < 2^37), 16 channels at a time with each docT fragment read once, and rounded against X on its own. */
template <int BK, int SP> struct KAttnV { /* SP: P from the stored P */
    AttnP a;
    NB_HDM void operator()(int bx, int h, int z) const {
        enum { NQ = SP ? 16 : 32 * 64, NR = SP ? 1 : 32 }; /* what only the recomputation of P needs */
        AT_SMEM16 int8_t sK[SP ? 16 : 64 * 64], sQ[2][NQ], sP[2][SP ? 32 * 128 : 16], sDo[2][64 * 128];
        NB_SMEM i64 sM[2][NR];
        NB_SMEM u32 sR[2][NR];
        NB_SMEM int sH[2][NR], sEq[2][NR], sE[2][3], sCmx[64], sShd[64], sRmx;
        NB_KREG FA Pf[WD(4)][NL][4][2]; /* sub-tile s of the current query block: hi, lo planes */
        NB_KREG FC Acc[WD(4)][NL][8];
        NB_KREG int rEk[WD(4)][NL][2];
        /* keys kb0 .. kb0 + 63: half of key block bj (heaviest first) */
        const int T = a.T, d = a.d, H = a.H, NB = a.NB, bj = bx >> 1, kb0 = bj * 128 + 64 * (bx & 1), nu = 4 * (NB - bj);
        const i64 zo = ((i64)z * H + h) * T;
        const int *ep = a.ep + ((i64)z * H + h) * NB * NB;
        if (!SP) at_load64<AT_NT4>(sK, a.k8 + z * a.Td, d, kb0, 64, h * 64);
        TLOOP(AT_NT4, tid) {
            if (tid < 64) {
                int mx = EDEAD;
                for (int b = 0; b < NB; b++) mx = imax(mx, a.edoc[((i64)z * d + h * 64 + tid) * NB + b]);
                sCmx[tid] = mx;
                a.cmxdoc[(i64)z * d + h * 64 + tid] = mx;
            }
            if (tid == 64) {
                int mx = EDEAD;
                for (int b = bj; b < NB; b++) mx = imax(mx, ep[(i64)b * NB + bj]);
                sRmx = mx;
                a.rmxP[((i64)z * H + h) * NB + bj] = mx;
            }
        }
        at_sload<AT_NT4, SP>(a, z, h, bj, 0, 0, sQ[0], NULL, NULL, sM[0], sR[0], sH[0], sEq[0], NULL, NULL, NULL, NULL, sE[0], NULL, NULL);
        if (SP) at_pin<AT_NT4>(a, z, h, bj * 128, 32, kb0, 8, sP[0]);
        at_commit();
        at_wait();
        WLOOP(4, w) {
            LLOOP(l) {
                NB_UNROLL for (int r = 0; r < 2; r++) rEk[WI][LI][r] = a.ek8[zo + kb0 + 16 * w + (l >> 2) + 8 * r];
                AT_EL(8) Acc[WI][LI][nj].x[q] = 0;
                NB_UNROLL for (int k = 0; k < 4; k++) NB_UNROLL for (int p = 0; p < 2; p++) Pf[WI][LI][k][p] = FA{{0, 0, 0, 0}};
            }
        }
        for (int u = 0; u < nu; u++) {
            const int b = u & 1, bi = bj + (u >> 2), s = u & 3, qs = bi * 128 + 32 * s;
            at_wait();
            if (s == 0) { /* the query block's docT planes and per-column shifts (used at its end) */
                at_load<AT_NT4>(sDo[0], 8, a.docT + 2 * z * a.Td, T, h * 64, 64, bi * 128);
                at_load<AT_NT4>(sDo[1], 8, a.docT + (2 * z + 1) * a.Td, T, h * 64, 64, bi * 128);
                TLOOP(AT_NT4, tid) if (tid < 64) sShd[tid] = clsh(sCmx[tid] - a.edoc[((i64)z * d + h * 64 + tid) * NB + bi]);
            }
            if (u + 1 < nu) {
                at_sload<AT_NT4, SP>(a, z, h, bj, u + 1, 0, sQ[b ^ 1], NULL, NULL, sM[b ^ 1], sR[b ^ 1], sH[b ^ 1], sEq[b ^ 1], NULL,
                                     NULL, NULL, NULL, sE[b ^ 1], NULL, NULL);
                if (SP) at_pin<AT_NT4>(a, z, h, qs + 32, 32, kb0, 8, sP[b ^ 1]);
            }
            at_commit();
            WLOOP(4, w) {
                const int kb = kb0 + 16 * w, Ep = sE[b][0], live = qs + 31 >= kb && Ep != EDEAD;
                FC Sx[NL][4];
                if (!SP) at_zero<4>(Sx);
                if (!SP && live) /* the K fragments are read per step: 8 registers fewer across the whole kernel */
                    NB_UNROLL for (int ks = 0; ks < 2; ks++) {
                        FA Ka[NL];
                        at_ldA<BK>(Ka, 1, sK, 4, 16 * w, 2 * ks);
                        at_mmaA<BK, 4>(Sx, Ka, 1, sQ[b], 4, 2 * ks);
                    }
                LLOOP(l) {
                    NB_UNROLL for (int k = 0; k < 3; k++) NB_UNROLL for (int p = 0; p < 2; p++) Pf[WI][LI][k][p] = Pf[WI][LI][k + 1][p];
                    NB_UNROLL for (int p = 0; p < 2; p++) NB_UNROLL for (int k = 0; k < 4; k++) Pf[WI][LI][3][p].x[k] = 0;
                    if (!SP)
                        at_nxk(Sx[LI], l, sE[b][2] + imax(rEk[WI][LI][0], rEk[WI][LI][1]) <= a.t32, sEq[b], sM[b], rEk[WI][LI]);
                    AT_EL(4) {
                        const int hr = q >> 1, ql = at_pcol(l, nj, q), i = qs + ql, j = kb + (l >> 2) + 8 * hr;
                        const int P = SP ? at_ldu16(sP[b] + sbyte(ql, 2 * (16 * w + (l >> 2) + 8 * hr), 8))
                                         : at_Pn(Sx[LI][nj].x[q], sR[b][ql], sH[b][ql]);
                        const int v = live && j <= i ? nh_shf32(P, Ep + 15) : 0; /* P16 = shift(P, ep + 15) */
                        const int hi = at_hi(v);
                        at_pack(&Pf[WI][LI][3][0], nj, q, hi);
                        at_pack(&Pf[WI][LI][3][1], nj, q, v - 255 * hi);
                    }
                }
                if (s == 3) /* query block bi done; channels 16 qf .. 16 qf + 15 at a time (rows 16 qf of the
                             * 8-chunk tiles: the same swizzle 2,048 bytes further) */
                    NB_UNROLL for (int qf = 0; qf < 4; qf++) {
                        FC Hh[NL][2], M[NL][2], L[NL][2];
                        at_zero<2>(Hh);
                        at_zero<2>(M);
                        at_zero<2>(L);
                        NB_UNROLL for (int k = 0; k < 4; k++)
                            at_mmaDD<BK>(Hh, M, L, &Pf[WI][0][k][0], &Pf[WI][0][k][1], 8, sDo[0] + 2048 * qf,
                                         sDo[1] + 2048 * qf, 2 * k);
                        LLOOP(l) AT_EL(2) {
                            const i64 p = 255 * (i64)(255 * Hh[LI][nj].x[q] + M[LI][nj].x[q]) + L[LI][nj].x[q];
                            Acc[WI][LI][2 * qf + nj].x[q] +=
                                at_term64(p, clsh(sRmx - Ep) + sShd[fcol(l, 2 * qf + nj, q)] - a.WdV);
                        }
                    }
            }
        }
        WLOOP(4, w) LLOOP(l) AT_EL(8) {
            const int t = kb0 + 16 * w + (l >> 2) + 8 * (q >> 1), c = fcol(l, nj, q);
            a.dq[((i64)z * T + t) * 3 * d + 2 * d + h * 64 + c] = Acc[WI][LI][nj].x[q];
        }
    }
};

/* dK = dS16^T qc and dQ = dS16 kc per key block. Per 32-query sub-tile, warp w recomputes S^T, P^T and
 * dP^T = v8 do16^T for its 16 keys (K and V fragments in registers), forms dS16 against the tile exponent and keeps
 * its digit planes as A fragments (dK: hi products of the query block's four sub-tiles, times 255, then the lo
 * products: |p| < 2^29.1) and writes them to shared memory as [query][key] planes; the CTA then forms the dQ chunk
 * partial of the 32 queries over the block's 128 keys, rounds it against X and adds it to the dQ sums (exact integer
 * atomics: any order gives the same sum). With the stored P (SP) the two 32 x 128 P tiles in flight sit in 16 KB of
 * dynamic shared memory (more than 48 KB per CTA in all: not for sm_61), and the dQ terms go straight to the atomics
 * (staging them by rows measured no faster). */
enum { AT_KQ_DYN = 2 * 32 * 256 };
template <int BK, int SP> struct KAttnKQ {
    AttnP a;
    NB_HDM void operator()(int bx, int h, int z) const {
        enum { NQ = SP ? 16 : 32 * 64, NR = SP ? 1 : 32 }; /* what only the recomputation of P needs */
        AT_SMEM16 int8_t sStg[2][128 * 64]; /* k8, v8 rows of the block; then qcT of the query block and the dS16 planes */
        AT_SMEM16 int8_t sKc[64 * 128], sQ[2][NQ], sDh[2][32 * 64], sDl[2][32 * 64];
        NB_SMEM i64 sM[2][NR], sD[2][32];
        NB_SMEM u32 sR[2][NR];
        NB_SMEM int sH[2][NR], sEq[2][NR];
        NB_SMEM int sEdo[2][32], sDe[2][32], sMb[2][32], sE[2][3], sCq[64], sShq[64], sShk[64], sRmx;
        AT_SMEM16 int sF[2][SP ? 4 * 32 : 4]; /* SP: the short dS16 form's constants per query (at_sload) */
        AT_SMEM16 i64 sN[2][SP ? 2 * 32 : 2];
        NB_SMEM int sQd[SP ? 1 : 32 * 65]; /* the sub-tile's aligned dQ terms, rows of 65 (conflict-free fragment stores) */
        int8_t *sP = SP ? (int8_t *)nb_dsmem() : sQ[0]; /* SP: [2][32 queries][128 keys] u16, rows of 16 chunks */
        NB_KREG FA Ka[WD(8)][NL][2], Va[WD(8)][NL][2];
        NB_KREG FA Df[WD(8)][NL][4][2]; /* dS16^T of sub-tile s of the current query block: hi, lo planes */
        NB_KREG FC Acc[WD(8)][NL][8];
        NB_KREG int rEk[WD(8)][NL][2], rEv[WD(8)][NL][2];
        const int T = a.T, d = a.d, H = a.H, NB = a.NB, bj = bx, nu = 4 * (NB - bj);
        const i64 zo = ((i64)z * H + h) * T;
        const int *eds = a.eds + ((i64)z * H + h) * NB * NB;
        int8_t *sQc = sStg[0], *sSh = sStg[1], *sSl = sStg[1] + 32 * 128;
        if (!SP) at_load64(sStg[0], a.k8 + z * a.Td, d, bj * 128, 128, h * 64);
        at_load64(sStg[1], a.v8 + z * a.Td, d, bj * 128, 128, h * 64);
        at_load(sKc, 8, a.kcT + z * a.Td, T, h * 64, 64, bj * 128);
        TLOOP(AT_NT, tid) {
            if (tid < 64) {
                const int *eq = a.eqc + ((i64)z * d + h * 64 + tid) * NB, *ek = a.ekc + ((i64)z * d + h * 64 + tid) * NB;
                int mq = EDEAD, mk = EDEAD;
                for (int b = 0; b < NB; b++) {
                    mq = imax(mq, eq[b]);
                    mk = imax(mk, ek[b]);
                }
                sCq[tid] = mq;
                sShk[tid] = clsh(mk - ek[bj]);
            }
            if (tid == 64) {
                int mx = EDEAD;
                for (int b = bj; b < NB; b++) mx = imax(mx, eds[(i64)b * NB + bj]);
                sRmx = mx;
            }
        }
        at_sload<AT_NT, SP>(a, z, h, bj, 0, 1, sQ[0], sDh[0], sDl[0], sM[0], sR[0], sH[0], sEq[0], sEdo[0], sD[0], sDe[0], sMb[0],
                            sE[0], sF[0], sN[0]);
        if (SP) at_pin<AT_NT>(a, z, h, bj * 128, 32, bj * 128, 16, sP);
        at_commit();
        at_wait();
        WLOOP(8, w) {
            if (!SP) {
                at_ldA<BK>(&Ka[WI][0][0], 2, sStg[0], 4, 16 * w, 0);
                at_ldA<BK>(&Ka[WI][0][1], 2, sStg[0], 4, 16 * w, 2);
            }
            at_ldA<BK>(&Va[WI][0][0], 2, sStg[1], 4, 16 * w, 0);
            at_ldA<BK>(&Va[WI][0][1], 2, sStg[1], 4, 16 * w, 2);
            LLOOP(l) {
                NB_UNROLL for (int r = 0; r < 2; r++) {
                    const i64 o = zo + bj * 128 + 16 * w + (l >> 2) + 8 * r;
                    rEk[WI][LI][r] = a.ek8[o];
                    rEv[WI][LI][r] = a.ev8[o];
                }
                AT_EL(8) Acc[WI][LI][nj].x[q] = 0;
                NB_UNROLL for (int k = 0; k < 4; k++) NB_UNROLL for (int p = 0; p < 2; p++) Df[WI][LI][k][p] = FA{{0, 0, 0, 0}};
            }
        }
        for (int u = 0; u < nu; u++) {
            const int b = u & 1, bi = bj + (u >> 2), s = u & 3, qs = bi * 128 + 32 * s;
            at_wait(); /* also: every warp is done with the staged k8, v8 rows and the previous dS16 planes */
            if (s == 0) { /* the query block's qcT and per-column dK shifts (used at its end) */
                at_load(sQc, 8, a.qcT + z * a.Td, T, h * 64, 64, bi * 128);
                TLOOP(AT_NT, tid) if (tid < 64) sShq[tid] = clsh(sCq[tid] - a.eqc[((i64)z * d + h * 64 + tid) * NB + bi]);
            }
            if (u + 1 < nu) {
                at_sload<AT_NT, SP>(a, z, h, bj, u + 1, 1, sQ[b ^ 1], sDh[b ^ 1], sDl[b ^ 1], sM[b ^ 1], sR[b ^ 1], sH[b ^ 1],
                                    sEq[b ^ 1], sEdo[b ^ 1], sD[b ^ 1], sDe[b ^ 1], sMb[b ^ 1], sE[b ^ 1], sF[b ^ 1], sN[b ^ 1]);
                if (SP) at_pin<AT_NT>(a, z, h, qs + 32, 32, bj * 128, 16, sP + 32 * 256 * (b ^ 1));
            }
            at_commit();
            WLOOP(8, w) {
                const int kb = bj * 128 + 16 * w, Eds = sE[b][0], live = qs + 31 >= kb && Eds != EDEAD;
                FC Sx[NL][4], Px[NL][4];
                if (!SP) at_zero<4>(Sx);
                at_zero<4>(Px);
                if (live) {
                    if (!SP) {
                        at_mmaA<BK, 4>(Sx, &Ka[WI][0][0], 2, sQ[b], 4, 0);
                        at_mmaA<BK, 4>(Sx, &Ka[WI][0][1], 2, sQ[b], 4, 2);
                    }
                    at_mmaA<BK, 4>(Px, &Va[WI][0][0], 2, sDh[b], 4, 0);
                    at_mmaA<BK, 4>(Px, &Va[WI][0][1], 2, sDh[b], 4, 2);
                    at_x255<4>(Px);
                    at_mmaA<BK, 4>(Px, &Va[WI][0][0], 2, sDl[b], 4, 0);
                    at_mmaA<BK, 4>(Px, &Va[WI][0][1], 2, sDl[b], 4, 2);
                }
                /* dS16 of the sub-tile into Sx. With the stored P in short arithmetic (nh_ds16f); if any lane has an element
                 * near a rounding tie or a key outside the short form's range, the whole warp takes the exact form. */
                int redo[NL];
                if (SP) LLOOP(l) {
                    int near = 0, nt = 0, ne = 0;
                    NB_UNROLL for (int nj = 0; nj < 4; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                        const int ql = at_pcol(l, nj, e);
                        const i64 nd = sN[b][2 * ql], hf = sN[b][2 * ql + 1];
                        int f[4];
                        ld_i4(f, &sF[b][4 * ql]);
                        NB_UNROLL for (int hr = 0; hr < 2; hr++) {
                            const int kr = (l >> 2) + 8 * hr, in = live && kb + kr <= qs + ql;
                            const int P0 = at_ldu16(sP + 32 * 256 * b + sbyte(ql, 2 * (16 * w + kr), 16));
                            int s1 = 0;
                            Sx[LI][nj].x[2 * hr + e] = nh_ds16f(in ? P0 : 0, Px[LI][nj].x[2 * hr + e], f[0] + rEv[WI][LI][hr],
                                                                f[1], f[2], nd, hf, &s1);
                            near |= s1;
#ifdef NBG_ATTN_STATS
                            nt += s1;
                            ne += in;
#endif
                        }
                    }
                    /* -t <= ev8 for both keys' live ev8 */
                    const int e0 = rEv[WI][LI][0], e1 = rEv[WI][LI][1];
                    const int far = sE[b][2] > imin(e0 == EDEAD ? 1 << 29 : e0, e1 == EDEAD ? 1 << 29 : e1);
                    redo[LI] = live ? (a.fx || far ? 2 : near) : 0;
                    if (ne) AT_COUNT(AC_QE, ne);
                    if (nt) AT_COUNT(AC_QT, nt);
                } else LLOOP(l) redo[LI] = 1;
                const int again = at_wany(redo);
#ifdef NBG_ATTN_STATS
                if (SP) {
                    at_wmaxi(redo);
                    LLOOP(l) if (l == 0 && live) {
                        AT_COUNT(AC_QW, 1);
                        AT_COUNT(AC_QWT, redo[LI] == 1);
                        AT_COUNT(AC_QWR, redo[LI] == 2);
                    }
                }
#endif
                if (again) LLOOP(l) {
                    if (!SP)
                        at_nxk(Sx[LI], l, sE[b][2] + imax(rEk[WI][LI][0], rEk[WI][LI][1]) <= a.t32, sEq[b], sM[b], rEk[WI][LI]);
                    AT_EL(4) {
                        const int hr = q >> 1, ql = at_pcol(l, nj, q), i = qs + ql, kr = (l >> 2) + 8 * hr, j = kb + kr;
                        const int P0 = SP ? at_ldu16(sP + 32 * 256 * b + sbyte(ql, 2 * (16 * w + kr), 16))
                                          : at_Pn(Sx[LI][nj].x[q], sR[b][ql], sH[b][ql]);
                        int E;
                        const i64 dw = nh_dsw(live && j <= i ? P0 : 0, Px[LI][nj].x[q], sEdo[b][ql] + rEv[WI][LI][hr], sD[b][ql],
                                              sDe[b][ql], sMb[b][ql], &E);
                        Sx[LI][nj].x[q] = (int)nh_shf64(dw, Eds + 18 - E); /* against the tile exponent; 0 for dw = 0 */
                    }
                }
                LLOOP(l) {
                    NB_UNROLL for (int k = 0; k < 3; k++) NB_UNROLL for (int p = 0; p < 2; p++) Df[WI][LI][k][p] = Df[WI][LI][k + 1][p];
                    NB_UNROLL for (int p = 0; p < 2; p++) NB_UNROLL for (int k = 0; k < 4; k++) Df[WI][LI][3][p].x[k] = 0;
                    AT_EL(4) {
                        const int ql = at_pcol(l, nj, q), kr = (l >> 2) + 8 * (q >> 1);
                        const int v = Sx[LI][nj].x[q], hi = at_hi(v), lo = v - 255 * hi;
                        at_pack(&Df[WI][LI][3][0], nj, q, hi);
                        at_pack(&Df[WI][LI][3][1], nj, q, lo);
                        sSh[sbyte(ql, 16 * w + kr, 8)] = (int8_t)hi;
                        sSl[sbyte(ql, 16 * w + kr, 8)] = (int8_t)lo;
                    }
                }
            }
            SYNC();
            /* dQ: warp w forms queries 16 (w & 1) .. + 15 x channels 16 (w >> 1) .. + 15 over the block's 128 keys */
            WLOOP(8, w) {
                const int wm = w & 1, wn = w >> 1;
                FC Qp[NL][1][2];
                LLOOP(l) NB_UNROLL for (int nj = 0; nj < 2; nj++) NB_UNROLL for (int q = 0; q < 4; q++) Qp[LI][0][nj].x[q] = 0;
                NB_UNROLL for (int ks = 0; ks < 4; ks++) at_mmaS<BK, 2>(Qp, sSh, 8, 16 * wm, sKc, 8, 16 * wn, 2 * ks);
                LLOOP(l) NB_UNROLL for (int nj = 0; nj < 2; nj++) NB_UNROLL for (int q = 0; q < 4; q++) Qp[LI][0][nj].x[q] *= 255;
                NB_UNROLL for (int ks = 0; ks < 4; ks++) at_mmaS<BK, 2>(Qp, sSl, 8, 16 * wm, sKc, 8, 16 * wn, 2 * ks);
                LLOOP(l) NB_UNROLL for (int nj = 0; nj < 2; nj++) NB_UNROLL for (int q = 0; q < 4; q++) {
                    const int p = Qp[LI][0][nj].x[q], r = 16 * wm + frow(l, 0, q), c = 16 * wn + fcol(l, nj, q);
                    const int v = al_term(p, at_amul(a.WdQK), sE[b][1] + sShk[c] + at_aoff(a.WdQK));
                    if (!SP)
                        sQd[r * 65 + c] = v;
                    else
                        at_addi(&a.dq[((i64)z * T + qs + r) * 3 * d + h * 64 + c], v);
                }
            }
            if (!SP) {
                SYNC();
                /* added to the dQ sums row by row: 64 consecutive columns per row, one per thread */
                TLOOP(AT_NT, tid) for (int k = 0; k < 8; k++) {
                    const int r = (tid >> 6) + 4 * k, c = tid & 63, v = sQd[r * 65 + c];
                    if (v) at_addi(&a.dq[((i64)z * T + qs + r) * 3 * d + h * 64 + c], v);
                }
            }
            if (s == 3) /* query block bi done: dK chunk partial (Horner over the four sub-tiles' planes) */
                WLOOP(8, w) NB_UNROLL for (int hf = 0; hf < 2; hf++) { /* channels 32 hf .. 32 hf + 31 */
                    const int8_t *Qc = sQc + 4096 * hf;
                    FC A[NL][4];
                    at_zero<4>(A);
                    NB_UNROLL for (int k = 0; k < 4; k++) at_mmaA<BK, 4>(A, &Df[WI][0][k][0], 8, Qc, 8, 2 * k);
                    at_x255<4>(A);
                    NB_UNROLL for (int k = 0; k < 4; k++) at_mmaA<BK, 4>(A, &Df[WI][0][k][1], 8, Qc, 8, 2 * k);
                    const int Eds = sE[b][0];
                    LLOOP(l) AT_EL(4)
                        Acc[WI][LI][4 * hf + nj].x[q] +=
                            al_term(A[LI][nj].x[q], at_amul(a.WdQK),
                                    clsh(sRmx - Eds) + sShq[fcol(l, 4 * hf + nj, q)] + at_aoff(a.WdQK));
                }
        }
        /* dK rows: entries (C, X = rmx + cmx - Wd) -> req(., Q30) -> rotary backward (columns c, c + 8 for c < 8 are
         * fragments 0 and 1 of the same lane) */
        WLOOP(8, w) {
            const int Xr = sRmx - a.WdQK;
            int rE[NL][2];
            LLOOP(l) {
                int e[2] = {INT_MIN, INT_MIN};
                AT_EL(8) {
                    const int C = Acc[WI][LI][nj].x[q];
                    e[q >> 1] = imax(e[q >> 1], C ? nh_reqc30(C, Xr + sCq[fcol(l, nj, q)]) : INT_MIN);
                }
                rE[LI][0] = e[0];
                rE[LI][1] = e[1];
            }
            at_qmaxi(&rE[0][0], 2);
            at_qmaxi(&rE[0][1], 2);
            LLOOP(l) NB_UNROLL for (int hr = 0; hr < 2; hr++) {
                const int t = bj * 128 + 16 * w + (l >> 2) + 8 * hr, E = rE[LI][hr] == INT_MIN ? 0 : rE[LI][hr];
                i64 v[8][2]; /* |C| <= 2^30 and at most Q30 after the shift */
                NB_UNROLL for (int nj = 0; nj < 8; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
                    v[nj][e] = nh_shf32(Acc[WI][LI][nj].x[2 * hr + e], E - (Xr + sCq[fcol(l, nj, e)]));
                NB_UNROLL for (int e = 0; e < 2; e++) {
                    const int i = 2 * (l & 3) + e;
                    const i64 Cr = a.rope_c[t * 8 + i], Sn = a.rope_s[t * 8 + i], x0 = v[0][e], x1 = v[1][e];
                    v[0][e] = rsh(x0 * Cr + x1 * Sn, 14);
                    v[1][e] = rsh(x1 * Cr - x0 * Sn, 14);
                }
                NB_UNROLL for (int nj = 0; nj < 8; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
                    a.dq[((i64)z * T + t) * 3 * d + d + h * 64 + fcol(l, nj, e)] = (int)v[nj][e];
                if ((l & 3) == 0) a.EQK[(((i64)z * T + t) * 2 + 1) * H + h] = E;
            }
        }
    }
};

/* dQ rows of one query block: the sums (C, X = rmx_bi + cmx_kc - Wd) -> req(., Q30) -> rotary backward. Warp w handles
 * columns 32 (w & 1) .. + 31 (one per lane: coalesced rows) of rows (w >> 1) + 4 k; the row exponent is a warp
 * maximum per half, then a shared maximum of the two halves. */
struct KAttnQfin {
    AttnP a;
    NB_HDM void operator()(int bx, int h, int z) const {
        NB_SMEM int sC[64], sE[128], sX;
        const int T = a.T, d = a.d, H = a.H, NB = a.NB, bi = bx, q0 = bi * 128;
        TLOOP(AT_NT, tid) {
            if (tid < 64) {
                int mx = EDEAD;
                for (int b = 0; b < NB; b++) mx = imax(mx, a.ekc[((i64)z * d + h * 64 + tid) * NB + b]);
                sC[tid] = mx;
            }
            if (tid == 64) {
                const int *e = a.eds + (((i64)z * H + h) * NB + bi) * NB;
                int mx = EDEAD;
                for (int b = 0; b <= bi; b++) mx = imax(mx, e[b]);
                sX = mx - a.WdQK;
            }
            if (tid < 128) sE[tid] = INT_MIN;
        }
        SYNC();
        WLOOP(8, w) for (int k = 0; k < 32; k++) {
            const int r = (w >> 1) + 4 * k;
            const int *row = a.dq + ((i64)z * T + q0 + r) * 3 * d + h * 64 + 32 * (w & 1);
            int cm[NL];
            LLOOP(l) {
                const int C = row[l];
                cm[LI] = C ? nh_reqc30(C, sX + sC[32 * (w & 1) + l]) : INT_MIN;
            }
            at_wmaxi(cm);
            LLOOP(l) if (l == 0 && cm[LI] != INT_MIN) sm_maxi(&sE[r], cm[LI]);
        }
        SYNC();
        WLOOP(8, w) for (int k = 0; k < 32; k++) {
            const int r = (w >> 1) + 4 * k, t = q0 + r, E = sE[r] == INT_MIN ? 0 : sE[r], c0 = 32 * (w & 1);
            int *row = a.dq + ((i64)z * T + t) * 3 * d + h * 64 + c0;
            i64 v[NL], vp[NL];
            LLOOP(l) v[LI] = nh_shf32(row[l], E - (sX + sC[c0 + l]));
            at_xorl(vp, v, 8); /* rotary partner: column c xor 8 */
            LLOOP(l) {
                i64 o = v[LI];
                if (c0 == 0 && l < 16) { /* rotary pairs (i, i + 8), i < 8 */
                    const int i = l & 7;
                    const i64 Cr = a.rope_c[t * 8 + i], Sn = a.rope_s[t * 8 + i];
                    o = l < 8 ? rsh(v[LI] * Cr + vp[LI] * Sn, 14) : rsh(v[LI] * Cr - vp[LI] * Sn, 14);
                }
                row[l] = (int)o;
                if (c0 == 0 && l == 0) a.EQK[(((i64)z * T + t) * 2) * H + h] = E;
            }
        }
    }
};
