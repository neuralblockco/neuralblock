/* The chunked integer product (csum) as one tiled kernel, for every linear-layer
 * and head product of an attempt (the attention products live in nbg_attn.cuh).
 *
 *   C[r][c] = sum_q shift(p_q[r][c], X[r][c] - eA[r][q] - eB[c][q]),  p_q = sum over chunk q of A[r][k] B[c][k]
 *   X[r][c] = rmxA[r] + rmxB[c] - Wd   (rmx = the largest live block exponent of the row / column)
 *
 * Operands are int8 rows with the reduction contiguous: A [R][K], B [N][K] (B is the transposed right factor). A
 * block with no nonzero entry carries the exponent EDEAD; its values are all zero, so its partials are zero whatever
 * shift it is given. Each chunk's int32 partial is rounded on its own against X, which is fixed before the main loop,
 * and the rounded integers are added in int32 (|C| <= 2^30), so the result is the reference's bit for bit in any
 * order, tiling or kernel path. A one-chunk product is a plain int32 sum with exponent eA[r] + eB[c].
 *
 * Launch configurations (tile, warps, stages, shared memory) come from nbg_config.cuh. The batch is folded into the
 * row dimension: the grid enumerates (attempt, row tile) pairs as one row space, walked row tile first inside a group
 * of g.rg column tiles, so a weight tile (the B operand shared by every attempt) is read from DRAM once per batch and
 * served from L2 to every row tile. Row tiles never straddle attempts.
 *
 * Main loop per 64-byte k-tile: cp.async of a later k-tile into a free stage, then both 32-wide mma steps of the
 * current one with the fragments of both loaded first; a chunk's first k-tile takes a zero C operand. Chunked
 * products align each chunk's partials into the int32 sums after its last k-tile with per-row parameters that one
 * thread per row (and per column) prepared one k-tile ahead in a ring.
 * The forms of a term and their exactness are at al_row (B's exponent constant along the reduction), al_col (split
 * weights) and al_r1 (rank 1) below. */
#pragma once
#include "nbg_config.cuh"

#define GT_KT 64 /* the k-tile of configuration P and the granule of every reduction length */

/* An int8 operand [rows][K] with its block exponents. Segments: mode 1 splits the rows (rows >= split come from p1,
 * e1), mode 2 splits the reduction (k >= split from p1; chunks q >= split / cz use e1). */
struct Opnd {
    const int8_t *p0, *p1;
    i64 ld0, ld1; /* row strides (bytes) */
    i64 zs0, zs1; /* batch strides (bytes; 0 for weights shared by every attempt) */
    int split, mode;
    const int *e0, *e1; /* exponent of (row r, chunk q): e[z * ezs + r * er + q * eq] */
    int er, eq;
    i64 ezs;
    const int *rmx; /* largest live exponent of each row (z * rzs + r), or NULL when the exponent is constant along
                       the reduction (weights): then rmx = e(r, 0), or the larger of the two segments' (mode 2) */
    i64 rzs;
};

NB_D const int8_t *op_ptr(const Opnd &o, int z, int r, int k) {
    if (o.mode == 1 && r >= o.split) return o.p1 + (i64)z * o.zs1 + (i64)(r - o.split) * o.ld1 + k;
    if (o.mode == 2 && k >= o.split) return o.p1 + (i64)z * o.zs1 + (i64)r * o.ld1 + (k - o.split);
    return o.p0 + (i64)z * o.zs0 + (i64)r * o.ld0 + k;
}
NB_D int op_e(const Opnd &o, int z, int r, int q, int qsplit) {
    if (o.mode == 1 && r >= o.split) return o.e1[(i64)z * o.ezs + (i64)(r - o.split) * o.er + (i64)q * o.eq];
    if (o.mode == 2 && q >= qsplit) return o.e1[(i64)z * o.ezs + (i64)r * o.er + (i64)(q - qsplit) * o.eq];
    return o.e0[(i64)z * o.ezs + (i64)r * o.er + (i64)q * o.eq];
}
NB_D int op_rmx(const Opnd &o, int z, int r) {
    if (o.rmx) return o.rmx[(i64)z * o.rzs + r];
    if (o.mode == 2) return imax(o.e0[(i64)z * o.ezs + (i64)r * o.er], o.e1[(i64)z * o.ezs + (i64)r * o.er]);
    return op_e(o, z, r, 0, 1 << 30);
}

struct GemmP {
    int R, N, K, cz, Wd; /* rows of A, rows of B (output columns), reduction, chunk (bytes), window */
    Opnd A, B;
    Opnd A2, B2; /* the auxiliary one-chunk product (fc2 input gradient): same R and N, reduction K2 */
    int K2;
    int nz; /* attempts (A, the result and per-attempt operands have nz copies; row tiles per attempt: ceil(R / BM)) */
    int rg; /* column tiles per raster group (>= 1) */
};

/* Exponent of result element (r, c): X = rmxA + rmxB - Wd (Wd = 0 for one-chunk products, whose exponents are
 * constant along the reduction, so that this is eA[r] + eB[c]). */
NB_D int g_X(const GemmP &g, int z, int r, int c) { return op_rmx(g.A, z, r) + op_rmx(g.B, z, c) - g.Wd; }
NB_D int clsh(int x) { return x < 0 ? 0 : (x > 63 ? 63 : x); }
/* shift(p, s) of an int32 partial (|p| < 2^31): exact left shift (s >= -Wd, bounded), or rshift */
NB_D int shp32(int p, int s) {
    if (s <= 0) return p * (1 << (-s));
    if (s >= 32) return 0;
    return (p >> s) + ((p >> (s - 1)) & 1);
}
/* the address of exponent (row r, chunk q) of an operand (qsplit: the first chunk of a reduction split's segment 1) */
NB_D const int *op_ep(const Opnd &o, int z, int r, int q, int qsplit) {
    if (o.mode == 1 && r >= o.split) return o.e1 + (i64)z * o.ezs + (i64)(r - o.split) * o.er + (i64)q * o.eq;
    if (o.mode == 2 && q >= qsplit) return o.e1 + (i64)z * o.ezs + (i64)r * o.er + (i64)(q - qsplit) * o.eq;
    return o.e0 + (i64)z * o.ezs + (i64)r * o.er + (i64)q * o.eq;
}

/* Chunk alignment of one accumulator element. With s = ta + tb - Wd the shift of the chunk partial p (ta = rmxA - eA >= 0,
 * tb = rmxB - eB >= 0), P = max(Wd, 0) and t = s + P = ta' + tb, ta' = ta + max(-Wd, 0):
 *   term = shift(p, s) = floor(p 2^(P-t) + 1/2) = floor((p 2^(P+1) + 2^t) / 2^(t+1))
 * for s >= 1 (a rounding right shift) and for s <= 0 alike (an exact left shift: the quotient is an integer plus 1/2).
 * The bound |p| 2^P < 2^(30 - clog2 nq) holds for every product. The numerator times 2^(31-t), divided by 2^32, is a
 * multiply-high; both factors are negated, since 2^31 (t = 0) is not an int32 and -2^31 is. From t = 31 on the term is 0.
 *   al_col  tb <= P + 1 in every column (or a dead block, whose partial is 0): the column factor 2^(P+1-tb) is exact, so
 *           v = p mc + bn with mc = -2^(P+1-tb) (0: dead), bn = -2^ta', and the term is mulhi(v, mr), mr = -2^(31-ta').
 *           |v| < 2^31: |p| 2^(P+1) < 2^30 and 2^ta' <= 2^30 for nq >= 2; for one chunk ta' = 0 (or p = 0).
 *   al_r1   any tb: v = -p 2^(P+1), m = mr >> tb (arithmetic), term = high word of v m + 2^31.
 *   al_row  B's exponent constant along the reduction (tb = 0). The term is (p mul + bias) >> sh, with
 *             s <= 0:       mul = 2^-s, bias = 0, sh = 0     (exact: |p| 2^-s <= |p| 2^Wd < 2^30)
 *             1 <= s <= 31: mul = 1, bias = 2^(s-1), sh = s  (|p| + 2^30 < 2^31)
 *             s >= 32:      mul = 0, bias = 0, sh = 0        (0, since |p| <= 2^21 < 2^(s-1))
 *           or p mul alone when sh = 0 in every row of the lane. The multiply-high form would take as many
 *           instructions here (it trades a shift for a multiply; test_cuda pipebench times both). */
struct alignas(16) AlP { /* one row's parameters: the row-only form's, or the rank-1 and column forms' */
    union {
        int mul;
        int bn;
    };
    union {
        int bias;
        int mr;
    };
    int sh, pad;
};
template <int AF> NB_D AlP al_prep(int ta, int Wd) {
    AlP P;
    P.sh = P.pad = 0;
    if (AF == 0) {
        const int s = ta - Wd, neg = s <= 0, mid = s >= 1 && s <= 31; /* selects, no branches */
        P.mul = neg ? 1 << (-s < 30 ? -s : 30) : (mid ? 1 : 0);       /* -s <= Wd < 30 */
        P.bias = mid ? 1 << ((s - 1) & 31) : 0;
        P.sh = mid ? s : 0;
    } else {
        const int t = ta + (Wd < 0 ? -Wd : 0), live = t <= 30;
        P.bn = live ? -(1 << (t & 31)) : 0;
        P.mr = live ? (-2147483647 - 1) >> (t & 31) : 0;
    }
    return P;
}
NB_D int al_row(int p, int mul, int bias, int sh) { return (p * mul + bias) >> sh; }
/* Chunk alignment of one accumulator element in the rank-1 form. With s = ta + tb - Wd the shift of the chunk partial
 * p (ta = rmxA - eA >= 0, tb = rmxB - eB >= 0) and P = max(Wd, 0): v = p 2^(P+1) (|v| < 2^31, since |p| 2^P < 2^30),
 * t = s + P = ta + tb + max(-Wd, 0) >= 0, x = v >> min(t, 31) = floor(p / 2^(s-1)) (or 0 / -1 once t >= 32, where
 * shift(p, s) = 0), and ceil(x / 2) = x - (x >> 1) = floor((p + 2^(s-1)) / 2^s) = rshift(p, s) for s >= 1, or
 * p 2^-s exactly for s <= 0. So the term is (x - (x >> 1)), with the multiplier 2^(P+1) per product and
 * t = ta' + tb, ta' = ta + max(-Wd, 0) per row. */
NB_D int al_term(int p, int mul, int t) {
    int x = sra_c(p * mul, t);
    return x - (x >> 1);
}

/* the column factor of al_col, for a live tb <= P1 = P + 1 (else 0) */
NB_D int al_mc(int tb, int P1) { return tb <= P1 ? -(1 << (P1 - tb)) : 0; }
NB_D int al_col(int p, int mc, int bn, int mr) { return nh_mulhi(p * mc + bn, mr); }
NB_D int al_r1(int p, int mc, int mr, int tb) { return nh_madhi(p * mc, nh_sra(mr, tb), 0, 0x80000000u); }

/* ------------------------------------------------------------------ engine shared-memory layout
 * A stage holds the A k-tile (BM rows) then the B k-tile (BN rows), rows of KT bytes = NC 16-byte chunks, the chunk
 * index XOR-swizzled by the row (soff). The lane offsets below are the engine's only address formulas; the host
 * layout test checks them against soff and for bank conflicts. */
/* the 16-byte copy slot j of thread tid in a stage: row tid / NC + j RPT, chunk tid % NC (RPT = NT / NC) */
template <int NC> NB_HDF int eng_dst(int tid, int j, int rpt) { return soff(tid / NC + j * rpt, tid % NC, NC); }
/* lane l's ldmatrix.x4 offset of k-step 0 for fragment mi = 0 of a warp tile at row ar0 (A), and for the fragment
 * pair nj = 0, 1 at row br0 (B). With ar0, br0 multiples of 16 and 8, k-step ks is at offset ^ (ks << 5) (the chunk
 * 2 ks + c with c in {0, 1} is (2 ks) ^ c, and the swizzle is an XOR on the chunk bits), fragment mi at + 16 KT mi
 * and pair nj / 2 at + 16 KT (nj / 2) (16 rows further: the swizzle repeats) */
template <int NC> NB_HDF int eng_a_off(int ar0, int l) { return soff(ar0 + (l & 7) + ((l >> 3) & 1) * 8, l >> 4, NC); }
template <int NC> NB_HDF int eng_b_off(int br0, int l) { return soff(br0 + (l >> 4) * 8 + (l & 7), (l >> 3) & 1, NC); }

/* ldmatrix.x4 of every lane at byte offset off[lane] of a shared tile (device: one 32-bit shared address) */
NB_D void ldm4_off(u32 (*out)[4], const int8_t *base, const int *off) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(out[0][0]), "=r"(out[0][1]), "=r"(out[0][2]), "=r"(out[0][3])
                 : "r"(smem_u32(base) + (u32)off[0]));
#else
    (void)base;
    (void)off;
    out[0][0] = out[0][1] = out[0][2] = out[0][3] = 0;
    __trap();
#endif
#else
    const int8_t *ad[NL];
    LLOOP(l) ad[LI] = base + off[LI];
    ldm4(out, ad);
#endif
}
/* a 16-byte global -> shared copy, or 16 zero bytes when ok = 0 (one cp.async with source size 0 on sm_80+; src is
 * then not read) */
NB_D void cp16z(void *dst, const void *src, int ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
#elif defined(__CUDA_ARCH__) || !defined(__CUDACC__)
    if (ok)
        cp16(dst, src);
    else
        zero16(dst);
#else
    (void)dst; /* host pass of a CUDA build: device-only function */
    (void)src;
    (void)ok;
#endif
}

/* k-steps KS0 .. KS0 + NKS - 1 (32 bytes each) of a warp tile from one stage (rows of KT bytes); ZC: the first of
 * them takes a zero C operand (a chunk's first k-step); FDB: the fragments of all NKS steps are loaded before the
 * first product, else one step at a time. ao, bo: the lanes' eng_a_off / eng_b_off within the stage's A / B tile. */
template <int BK, int MI, int NJ, int KT, int KS0, int NKS, bool ZC, bool FDB>
NB_D void wtile(FC (*acc)[MI][NJ], const int8_t *sA, int ar0, const int8_t *sB, int br0, const int *ao, const int *bo) {
    if (BK) {
        (void)ar0;
        (void)br0;
        FA a[FDB ? NKS : 1][NL][MI];
        FB b[FDB ? NKS : 1][NL][NJ];
        NB_UNROLL for (int s = 0; s < NKS; s++) {
            const int ks = KS0 + s, fs = FDB ? s : 0;
            NB_UNROLL for (int mi = 0; mi < MI; mi++) {
                int off[NL];
                u32 rr[NL][4];
                LLOOP(l) off[LI] = (ao[LI] ^ (ks << 5)) + mi * 16 * KT;
                ldm4_off(rr, sA, off);
                LLOOP(l) for (int j = 0; j < 4; j++) a[fs][LI][mi].x[j] = rr[LI][j];
            }
            NB_UNROLL for (int nj = 0; nj < NJ; nj += 2) {
                int off[NL];
                u32 rr[NL][4];
                LLOOP(l) off[LI] = (bo[LI] ^ (ks << 5)) + (nj >> 1) * 16 * KT;
                ldm4_off(rr, sB, off);
                LLOOP(l) {
                    b[fs][LI][nj].x[0] = rr[LI][0];
                    b[fs][LI][nj].x[1] = rr[LI][1];
                    b[fs][LI][nj + 1].x[0] = rr[LI][2];
                    b[fs][LI][nj + 1].x[1] = rr[LI][3];
                }
            }
            if (!FDB) NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int nj = 0; nj < NJ; nj++) {
                if (ZC && s == 0)
                    mma_z(&acc[0][mi][nj], MI * NJ, &a[0][0][mi], MI, &b[0][0][nj], NJ);
                else
                    mma_c(&acc[0][mi][nj], MI * NJ, &a[0][0][mi], MI, &b[0][0][nj], NJ);
            }
        }
        if (FDB) NB_UNROLL for (int s = 0; s < NKS; s++) NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int nj = 0; nj < NJ; nj++) {
            if (ZC && s == 0)
                mma_z(&acc[0][mi][nj], MI * NJ, &a[FDB ? s : 0][0][mi], MI, &b[FDB ? s : 0][0][nj], NJ);
            else
                mma_c(&acc[0][mi][nj], MI * NJ, &a[FDB ? s : 0][0][mi], MI, &b[FDB ? s : 0][0][nj], NJ);
        }
    } else {
        /* dp4a: 4-byte k-slices; per slice the lane's A words (2 MI rows) are loaded once and each B column's word
         * once, so at most 2 MI + 1 operand registers are live besides the accumulators. With ar0 and br0 multiples
         * of 8, every row the lane reads has a fixed swizzle: A rows ar0 + 16 mi + 8 h + g: (g >> 1) & 3 (NC 4) or g
         * (NC 8); B rows br0 + 8 nj + 2 tg + e: tg (NC 4) or 2 tg + e (NC 8). Addresses are a per-lane base, a
         * constant and one XOR per slice. */
        enum { NC = KT / 16 };
        (void)ao;
        (void)bo;
        /* The 16-byte chunks are a rolled loop (four 4-byte slices unrolled inside): less code and fewer values live
         * across slices than a fully unrolled k-tile; a chunk's first k-step zeroes the accumulators first. */
        LLOOP(l) {
            const int g = l >> 2, tg = l & 3;
            const int xa = (NC == 8 ? g : (g >> 1) & 3) << 4;
            const int xb0 = (NC == 8 ? 2 * tg : tg) << 4, xb1 = (NC == 8 ? 2 * tg + 1 : tg) << 4;
            const int8_t *pa = sA + (ar0 + g) * KT, *pb = sB + (br0 + 2 * tg) * KT;
            if (ZC) NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int nj = 0; nj < NJ; nj++)
                NB_UNROLL for (int q = 0; q < 4; q++) acc[LI][mi][nj].x[q] = 0;
            NB_NOUNROLL for (int ch = KS0 * 2; ch < (KS0 + NKS) * 2; ch++) {
                const int ka = (ch << 4) ^ xa, kb0 = (ch << 4) ^ xb0, kb1 = (ch << 4) ^ xb1;
                NB_UNROLL for (int j = 0; j < 4; j++) {
                    u32 av[MI][2];
                    NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++)
                        av[mi][h] = ld32s(pa + (mi * 16 + h * 8) * KT + ka + 4 * j);
                    NB_UNROLL for (int nj = 0; nj < NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                        const u32 bv = ld32s(pb + (nj * 8 + e) * KT + (e ? kb1 : kb0) + 4 * j);
                        NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++)
                            acc[LI][mi][nj].x[2 * h + e] = dp4a_(av[mi][h], bv, acc[LI][mi][nj].x[2 * h + e]);
                    }
                }
            }
        }
    }
}

/* The tiled kernel: BK = 1 tensor cores, 0 dp4a; AC the architecture class and KIND the configuration (GK_P, GK_C,
 * GK_C64; nbg_config.cuh); CKT = the chunk in 64-byte units (1: cz = 64, 2: cz = 128; 0: one chunk, no alignment);
 * AUX = the auxiliary one-chunk product A2 B2 (fc2 input gradient): 0 none, 1 with the chunked sums parked in shared
 * memory, 2 into a third register set; RK = the chunk alignment form of the main product: 0 row-only (B's exponent
 * constant along the reduction), 1 rank-1 (B an activation), 2 B weights split along the reduction (the column form
 * when colform() holds, else rank 1); the host checks it. The epilogue sees the finished tile in registers.
 * k-tiles are Cfg::KT bytes (64 or 128): a chunk spans one or two k-tiles, or a k-tile holds two chunks; the
 * parameters of the chunks that start in k-tile kt + 1 are prepared during k-tile kt (a ring of Cfg::RS slots). A
 * last partial k-tile (K not a multiple of KT) is zero-filled beyond K, and its chunks beyond K are skipped. */
template <int BK, int AC, int KIND, int CKT, int AUX, class Epi, int RK = 0> struct KGemm {
    typedef GCfg<AC, KIND> Cfg;
    typedef typename Cfg::L L;
    enum { NT = L::NT, NW = L::NW, MI = L::MI, NJ = L::NJ, BM = Cfg::BM, BN = Cfg::BN, ST = Cfg::ST, RS = Cfg::RS };
    static_assert(CKT >= 0 && CKT <= 2 && (CKT == 0) == !Cfg::CHUNKED, "chunked products use configuration C");
    static_assert(AUX == 0 || CKT > 0, "the auxiliary product follows a chunked one");
    /* chunk parameters: item j < BM is row j, BM <= j < BM + BN column j - BM; thread tid prepares items tid + NT i */
    enum { PI = (BM + BN + NT - 1) / NT };
    static_assert(!CKT || PI <= 2, "at most two parameter rows or columns per thread");
    static_assert(L::WM % 16 == 0 && L::WN % 8 == 0, "warp tiles at multiples of 16 rows and 8 columns");
    static constexpr int SMEM = nb_imax(nb_imax((int)Cfg::MAIN, AUX == 1 ? (int)Cfg::PARKED : 0), Epi::template smem<L>());
    GemmP g;
    Epi ep;

    typedef FC Acc[NL][MI][NJ];
    /* per-thread main-loop state (lane-array form for the host emulation) */
    struct Ctx {
        const Opnd *A, *B;
        int R, N, K, z, r0, n0, nkt, nq, qsB, sa, sb, kb;
        unsigned char *st0; /* stage 0; stage s at st0 + s STG: A tile then B tile */
        AlP *ring;          /* [RS][BM] */
        int *cring;         /* [RS][BN] */
        const int8_t *pa[TD(NT)], *pb[TD(NT)];
        const int *pq[TD(NT)][PI]; /* the exponent of chunk 0 (or of B's segment-1 chunk qsB) of each item */
        int na[TD(NT)], nb[TD(NT)], prmx[TD(NT)][PI], pe[TD(NT)][PI][2];
        int eqA, eqB, qoB; /* exponent strides per chunk; B's chunk offset of the current segment */
        int ao[WD(NW)][NL], bo[WD(NW)][NL]; /* ldmatrix lane offsets of k-step 0 (wtile) */
    };

    /* the copies of k-tile kt into stage kt % S (rows beyond R or N and bytes beyond K are zero) */
    template <int S, int KT> NB_DM void load(Ctx &x, int kt) const {
        enum { NC = KT / 16, RPT = NT / NC, CA = BM * NC / NT, CB = BN * NC / NT, STG = (BM + BN) * KT };
        static_assert(CA >= 1 && CB >= 1 && CA * NT == BM * NC && CB * NT == BN * NC, "copy slots");
        const int k = kt * KT;
        const Opnd &B = *x.B;
        if (B.mode == 2 && k == B.split) { /* B's second reduction segment starts here */
            TLOOP(NT, tid) if (x.nb[NB_TI(tid)]) x.pb[NB_TI(tid)] = op_ptr(B, x.z, x.n0 + tid / NC, B.split + (tid % NC) * 16);
            x.sb = (int)(B.ld1 * RPT);
            x.kb = B.split;
        }
        int8_t *sA = (int8_t *)(x.st0 + (kt % S) * STG), *sB = sA + BM * KT;
        /* B's row segments (trunk and expert columns) meeting inside this tile: each slot's own pointer */
        const int bx = B.mode == 1 && x.n0 < B.split && x.n0 + BN > B.split;
        TLOOP(NT, tid) {
            const int kin = k + (tid % NC) * 16 < x.K;
            const int8_t *pa = x.pa[NB_TI(tid)] + k, *pb = x.pb[NB_TI(tid)] + (k - x.kb);
            NB_UNROLL for (int j = 0; j < CA; j++) {
                const int ok = kin && j < x.na[NB_TI(tid)];
                cp16z(sA + eng_dst<NC>(tid, j, RPT), ok ? pa + (i64)j * x.sa : x.A->p0, ok);
            }
            if (bx) NB_UNROLL for (int j = 0; j < CB; j++) {
                const int ok = kin && j < x.nb[NB_TI(tid)];
                cp16z(sB + eng_dst<NC>(tid, j, RPT), ok ? op_ptr(B, x.z, x.n0 + tid / NC + j * RPT, k + (tid % NC) * 16) : B.p0, ok);
            } else NB_UNROLL for (int j = 0; j < CB; j++) {
                const int ok = kin && j < x.nb[NB_TI(tid)];
                cp16z(sB + eng_dst<NC>(tid, j, RPT), ok ? pb + (i64)j * x.sb : B.p0, ok);
            }
            cp_commit();
        }
    }
    /* the exponents of chunks q0 .. q0 + n - 1 (< nq): one thread per row (tid < BM) and, when B's exponent changes
     * along the reduction, one per column; loaded before a k-tile's products, turned into parameters after them */
    template <int AF> NB_DM void prep_load(Ctx &x, int q0, int n) const {
        if (AF && x.B->mode == 2 && q0 == x.qsB) { /* B's second reduction segment: its own exponent table */
            TLOOP(NT, tid) NB_UNROLL for (int p = 0; p < PI; p++) {
                const int j = tid + NT * p;
                if (j >= BM && j < BM + BN && x.n0 + j - BM < x.N) x.pq[NB_TI(tid)][p] = op_ep(*x.B, x.z, x.n0 + j - BM, x.qsB, x.qsB);
            }
            x.qoB = x.qsB;
        }
        TLOOP(NT, tid) NB_UNROLL for (int p = 0; p < PI; p++) NB_UNROLL for (int i = 0; i < 2; i++) {
            const int j = tid + NT * p;
            int e = 0;
            if (i < n) {
                if (j < BM) {
                    if (x.r0 + j < x.R) e = x.pq[NB_TI(tid)][p][(i64)(q0 + i) * x.eqA];
                } else if (AF && j < BM + BN) {
                    if (x.n0 + j - BM < x.N) e = x.pq[NB_TI(tid)][p][(i64)(q0 + i - x.qoB) * x.eqB];
                }
            }
            x.pe[NB_TI(tid)][p][i] = e;
        }
    }
    template <int AF> NB_DM void prep_store(Ctx &x, int q0, int n, int Wd) const {
        const int P1 = 1 + imax(Wd, 0);
        TLOOP(NT, tid) NB_UNROLL for (int p = 0; p < PI; p++) NB_UNROLL for (int i = 0; i < 2; i++) {
            if (i >= n) continue;
            const int slot = (q0 + i) % RS, j = tid + NT * p;
            if (j < BM) {
                /* rows beyond R have p = 0: any parameters */
                const AlP P = al_prep<AF>(x.r0 + j < x.R ? x.prmx[NB_TI(tid)][p] - x.pe[NB_TI(tid)][p][i] : 0, Wd);
                x.ring[slot * BM + j] = P;
            } else if (AF && j < BM + BN) {
                const int tb = x.n0 + j - BM < x.N ? x.prmx[NB_TI(tid)][p] - x.pe[NB_TI(tid)][p][i] : 0;
                x.cring[slot * BN + j - BM] = AF == 2 ? al_mc(tb, P1) : tb;
            }
        }
    }
    /* chunk q's partials (acc) into the sums: AF 0 row-only (al_row), AF 1 rank 1 (al_r1), AF 2 the column form (al_col;
     * tb <= P + 1 in every live column of the CTA: colform) */
    template <int AF> NB_DM void align(const Ctx &x, int q, int Wd, Acc *acc, Acc *sum) const {
        const int slot = q % RS, M = -(1 << (1 + imax(Wd, 0))); /* M: al_r1's factor of p */
        (void)M;
        WLOOP(NW, w) LLOOP(l) {
            const int wm = w / L::WGN, wn = w % L::WGN;
            const AlP *rp = x.ring + slot * BM + wm * L::WM + (l >> 2);
            if (AF == 0) {
                AlP P[MI][2];
                int sh = 0;
                NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                    P[mi][h] = rp[mi * 16 + h * 8];
                    sh |= P[mi][h].sh;
                }
                if (!sh) { /* every row of the lane exact (or 0): one multiply-add per element */
                    NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++)
                        NB_UNROLL for (int nj = 0; nj < NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
                            sum[WI][LI][mi][nj].x[2 * h + e] += acc[WI][LI][mi][nj].x[2 * h + e] * P[mi][h].mul;
                } else {
                    NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++)
                        NB_UNROLL for (int nj = 0; nj < NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
                            sum[WI][LI][mi][nj].x[2 * h + e] += al_row(acc[WI][LI][mi][nj].x[2 * h + e], P[mi][h].mul, P[mi][h].bias, P[mi][h].sh);
                }
            } else {
                const int *cp = x.cring + slot * BN + wn * L::WN + 2 * (l & 3);
                int cv[NJ][2]; /* AF 2: the column factors; AF 1: tb */
                NB_UNROLL for (int nj = 0; nj < NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) cv[nj][e] = cp[nj * 8 + e];
                NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                    const int bn = rp[mi * 16 + h * 8].bn, mr = rp[mi * 16 + h * 8].mr;
                    NB_UNROLL for (int nj = 0; nj < NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                        const int p = acc[WI][LI][mi][nj].x[2 * h + e];
                        sum[WI][LI][mi][nj].x[2 * h + e] += AF == 2 ? al_col(p, cv[nj][e], bn, mr) : al_r1(p, M, mr, cv[nj][e]);
                    }
                }
            }
        }
    }
    /* the products of k-steps KS0 .. KS0 + NKS - 1 of the current stage for every warp */
    template <int KT, int KS0, int NKS, bool ZC> NB_DM void prod(Ctx &x, const int8_t *sA, Acc *acc) const {
        const int8_t *sB = sA + BM * KT;
        WLOOP(NW, w) wtile<BK, MI, NJ, KT, KS0, NKS, ZC, (bool)Cfg::FDB>(acc[WI], sA, (w / L::WGN) * L::WM, sB, (w % L::WGN) * L::WN, x.ao[WI], x.bo[WI]);
    }
    /* one k-tile: barrier, the next copies, the products; for chunked products (CK = cz / 64) the parameters of the
     * chunks starting in the next k-tile and the alignment of each chunk that ends in this one. ZC (with TPC = 2 or a
     * one-chunk product): this k-tile starts the chunk. */
    template <bool ZC, int CK, int S, int AF, int KT> NB_DM void step(Ctx &x, int kt, int Wd, Acc *acc, Acc *sum) const {
        enum { KS = KT / 32, CKS = 2 * (CK ? CK : 1), CPT = (CK && KS >= CKS) ? KS / CKS : 1, TPC = (CK && CKS > KS) ? CKS / KS : 1, STG = (BM + BN) * KT };
        cp_wait<S - 2>();
        SYNC();
        if (kt + S - 1 < x.nkt)
            load<S, KT>(x, kt + S - 1);
        else
            TLOOP(NT, tid) cp_commit();
        /* the chunks starting in k-tile kt + 1 */
        int qn = -1, nn = 0;
        if (CK && kt + 1 < x.nkt && (kt + 1) % TPC == 0) {
            qn = (kt + 1) / TPC * CPT;
            nn = imin(CPT, x.nq - qn);
            if (nn > 0)
                prep_load<AF>(x, qn, nn);
            else
                qn = -1;
        }
        const int8_t *sA = (const int8_t *)(x.st0 + (kt % S) * STG);
        if (!CK) {
            prod<KT, 0, KS, ZC>(x, sA, acc);
        } else if (TPC > 1) {
            prod<KT, 0, KS, ZC>(x, sA, acc);
            if (qn >= 0) prep_store<AF>(x, qn, nn, Wd);
            if (kt % TPC == TPC - 1) align<AF>(x, kt / TPC, Wd, acc, sum);
        } else {
            prod<KT, 0, CKS, true>(x, sA, acc);
            if (kt * CPT < x.nq) align<AF>(x, kt * CPT, Wd, acc, sum);
            if (CPT > 1) {
                prod<KT, (CPT > 1 ? CKS : 0), (CPT > 1 ? CKS : 1), true>(x, sA, acc);
                if (kt * CPT + 1 < x.nq) align<AF>(x, kt * CPT + 1, Wd, acc, sum);
            }
            if (qn >= 0) prep_store<AF>(x, qn, nn, Wd);
        }
    }
    /* one main loop of A B over K into acc (one chunk, CK = 0) or the sums (chunked, CK = cz / 64), S stages of KT
     * bytes at st0 */
    template <int CK, int S, int AF, int KT>
    NB_DM void loop(const Opnd &A, const Opnd &B, int K, int Wd, int z, int r0, int n0, unsigned char *st0, Acc *acc,
                    Acc *sum) const {
        enum { NC = KT / 16, RPT = NT / NC, KS = KT / 32, CKD = CK ? CK : 1, CKS = 2 * CKD, CPT = (CK && KS >= CKS) ? KS / CKS : 1, TPC = (CK && CKS > KS) ? CKS / KS : 1 };
        static_assert(!CK || RS >= 2 * CPT, "parameter ring slots");
        Ctx x;
        x.A = &A;
        x.B = &B;
        x.R = g.R;
        x.N = g.N;
        x.K = K;
        x.z = z;
        x.r0 = r0;
        x.n0 = n0;
        x.nkt = (K + KT - 1) / KT;
        x.nq = CK ? K / (64 * CKD) : 1;
        x.qsB = B.mode == 2 && CK ? B.split / (64 * CKD) : 0;
        x.sa = (int)((A.mode == 1 && r0 >= A.split ? A.ld1 : A.ld0) * RPT);
        x.sb = (int)((B.mode == 1 && n0 >= B.split ? B.ld1 : B.ld0) * RPT);
        x.kb = 0;
        x.eqA = A.eq;
        x.eqB = B.eq;
        x.qoB = 0;
        x.st0 = st0;
        x.ring = (AlP *)(st0 + S * (BM + BN) * KT);
        x.cring = (int *)(x.ring + RS * BM);
        TLOOP(NT, tid) {
            const int row = tid / NC, ck = tid % NC, ra = r0 + row, rb = n0 + row;
            x.na[NB_TI(tid)] = ra < g.R ? imin(BM * NC / NT, (g.R - ra + RPT - 1) / RPT) : 0;
            x.nb[NB_TI(tid)] = rb < g.N ? imin(BN * NC / NT, (g.N - rb + RPT - 1) / RPT) : 0;
            x.pa[NB_TI(tid)] = ra < g.R ? op_ptr(A, z, ra, ck * 16) : A.p0;
            x.pb[NB_TI(tid)] = rb < g.N ? op_ptr(B, z, rb, ck * 16) : B.p0;
            NB_UNROLL for (int p = 0; p < PI; p++) {
                const int j = tid + NT * p;
                int m = 0;
                const int *e0 = A.e0;
                if (CK) {
                    if (j < BM) {
                        if (r0 + j < g.R) {
                            m = op_rmx(A, z, r0 + j);
                            e0 = op_ep(A, z, r0 + j, 0, 1 << 30);
                        }
                    } else if (AF && j < BM + BN) {
                        if (n0 + j - BM < g.N) {
                            m = op_rmx(B, z, n0 + j - BM);
                            e0 = op_ep(B, z, n0 + j - BM, 0, x.qsB);
                        }
                    }
                }
                x.prmx[NB_TI(tid)][p] = m;
                x.pq[NB_TI(tid)][p] = e0;
            }
        }
        WLOOP(NW, w) LLOOP(l) {
            x.ao[WI][LI] = eng_a_off<NC>((w / L::WGN) * L::WM, l);
            x.bo[WI][LI] = eng_b_off<NC>((w % L::WGN) * L::WN, l);
        }
        for (int s = 0; s < S - 1; s++) {
            if (s < x.nkt)
                load<S, KT>(x, s);
            else
                TLOOP(NT, tid) cp_commit();
        }
        if (CK) WLOOP(NW, w) LLOOP(l) NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int nj = 0; nj < NJ; nj++)
            NB_UNROLL for (int q = 0; q < 4; q++) sum[WI][LI][mi][nj].x[q] = 0;
        if (CK) { /* the chunks of k-tile 0 */
            const int n0q = imin(CPT, x.nq);
            prep_load<AF>(x, 0, n0q);
            prep_store<AF>(x, 0, n0q, Wd);
        }
        if (CK == 0) {
            step<true, 0, S, AF, KT>(x, 0, Wd, acc, sum);
            for (int kt = 1; kt < x.nkt; kt++) step<false, 0, S, AF, KT>(x, kt, Wd, acc, sum);
        } else if (TPC == 1) {
            for (int kt = 0; kt < x.nkt; kt++) step<true, CK, S, AF, KT>(x, kt, Wd, acc, sum);
        } else {
            for (int kt = 0; kt < x.nkt; kt += 2) {
                step<true, CK, S, AF, KT>(x, kt, Wd, acc, sum);
                step<false, CK, S, AF, KT>(x, kt + 1, Wd, acc, sum);
            }
        }
        cp_wait<0>();
        SYNC();
    }

    /* RK 2 (B: weights split along the reduction, exponent fixed per column and segment): whether every column of
     * the CTA has tb = rmxB - eB <= P + 1 in both segments (or a dead segment), so that the column form is exact in
     * every chunk (one CTA-wide vote before the main loop; otherwise the rank-1 loop) */
    NB_DM int colform(int z, int n0) const {
        const int P1 = 1 + imax(g.Wd, 0);
        int fl[TD(NT)];
        TLOOP(NT, tid) {
            int ok = 1;
            for (int i = tid; i < BN; i += NT) { /* every column of the CTA by some thread */
                const int c = n0 + i;
                if (c >= g.N) continue;
                const Opnd &B = g.B;
                const int m = op_rmx(B, z, c), e0 = *op_ep(B, z, c, 0, 1), e1 = *op_ep(B, z, c, 1, 1);
                ok &= (e0 == EDEAD || m - e0 <= P1) && (e1 == EDEAD || m - e1 <= P1);
            }
            fl[NB_TI(tid)] = ok;
        }
        return nb_cta_and<NT>(fl);
    }
    NB_DM void body(int bx) const {
        unsigned char *sm = nb_dsmem();
        NB_KREG FC acc[WD(NW)][NL][MI][NJ];
        NB_KREG FC sum[WD(NW)][NL][MI][CKT ? NJ : 1];
        NB_KREG FC acc2[WD(NW)][NL][MI][AUX == 2 ? NJ : 1];
        /* tile: groups of rg column tiles, row tiles (attempt-major) first inside a group */
        const int tpz = (g.R + BM - 1) / BM, nct = (g.N + BN - 1) / BN, nrt = g.nz * tpz, G = g.rg > 0 ? g.rg : 1;
        const int grp = bx / (G * nrt), rem = bx - grp * G * nrt, gw = imin(G, nct - grp * G);
        const int ct = grp * G + rem % gw, rt = rem / gw, z = rt / tpz, r0 = (rt - z * tpz) * BM, n0 = ct * BN;
        Acc *res = CKT ? (Acc *)sum : (Acc *)acc;
        if (RK == 2 && colform(z, n0))
            loop<CKT, ST, 2, Cfg::KT>(g.A, g.B, g.K, g.Wd, z, r0, n0, sm, (Acc *)acc, res);
        else
            loop<CKT, ST, RK == 2 ? 1 : RK, Cfg::KT>(g.A, g.B, g.K, g.Wd, z, r0, n0, sm, (Acc *)acc, res);
        if (AUX == 1) { /* park the sums (one int4 per fragment, lane-contiguous), the auxiliary product into acc */
            WLOOP(NW, w) LLOOP(l) NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int nj = 0; nj < NJ; nj++)
                st_i4(sm + (((w * MI + mi) * NJ + nj) * 32 + l) * 16, sum[WI][LI][mi][nj].x);
            loop<0, 2, 0, 64>(g.A2, g.B2, g.K2, 0, z, r0, n0, sm + Cfg::PARK, (Acc *)acc, (Acc *)acc);
            WLOOP(NW, w) LLOOP(l) NB_UNROLL for (int mi = 0; mi < MI; mi++) NB_UNROLL for (int nj = 0; nj < NJ; nj++)
                ld_i4(sum[WI][LI][mi][nj].x, sm + (((w * MI + mi) * NJ + nj) * 32 + l) * 16);
            SYNC();
        } else if (AUX == 2) {
            loop<0, ST, 0, Cfg::KT>(g.A2, g.B2, g.K2, 0, z, r0, n0, sm, (Acc *)acc2, (Acc *)acc2);
        }
        ep.template run<L>(g, z, r0, n0, res, AUX == 1 ? (Acc *)acc : (Acc *)acc2, sm);
    }
    NB_HDM void operator()(int bx, int, int) const {
#ifdef __CUDA_ARCH__
        if constexpr (nb_ac_of(NB_SM) != AC) {
            (void)bx;
            __trap();
        } else {
            static_assert(NbResCheck<NB_SM, NT, Cfg::MINB, SMEM, 0, Cfg::ACC_REGS + Cfg::FRAG_REGS>::ok, "resources");
            body(bx);
        }
#else
        body(bx);
#endif
    }
};
/* the number of CTAs of a product */
template <class Cfg> static inline int gemm_ctas(const GemmP &g) {
    return g.nz * ((g.R + Cfg::BM - 1) / Cfg::BM) * ((g.N + Cfg::BN - 1) / Cfg::BN);
}

/* Coordinates of accumulator element (mi, nj, q) in the attention kernels' 128 x 64 tiles (warps 4 x 2 of 32 x NJ*8) */
#define EP_FOR(NJ) \
    NB_UNROLL for (int mi = 0; mi < 2; mi++) NB_UNROLL for (int nj = 0; nj < (NJ); nj++) NB_UNROLL for (int q = 0; q < 4; q++)

/* ------------------------------------------------------------------ epilogue helpers (layout L of nbg_config.cuh) */
/* Exponents of a lane's accumulator elements: X(mi, nj, q) = a[mi][q >> 1] + b[nj][q & 1] = rmxA[r] + rmxB[c] - Wd
 * (g_X), read once per lane. Rows beyond R and columns beyond N get 0 (their values are 0). */
template <class L> struct XT {
    int a[L::MI][2], b[L::NJ][2];
    NB_DM void load(const Opnd &A, const Opnd &B, int Wd, int R, int N, int z, int r0, int n0, int w, int l) {
        NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
            int r = r0 + L::row(w, l, mi, 2 * h);
            a[mi][h] = r < R ? op_rmx(A, z, r) - Wd : 0;
        }
        NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
            int c = n0 + L::col(w, l, nj, e);
            b[nj][e] = c < N ? op_rmx(B, z, c) : 0;
        }
    }
    NB_DM void load(const GemmP &g, int z, int r0, int n0, int w, int l) { load(g.A, g.B, g.Wd, g.R, g.N, z, r0, n0, w, l); }
    NB_DM int at(int mi, int nj, int q) const { return a[mi][q >> 1] + b[nj][q & 1]; }
};

/* Row and column maxima of a lane's tile elements (2 MI rows, 2 NJ columns), gathered per lane before one shared
 * atomic per row and column (INT_MIN: none). sR, sC are indexed by the local row and column. */
template <class L> struct RCMax {
    int r[L::MI][2], c[L::NJ][2];
    NB_DM void init() {
        NB_UNROLL for (int mi = 0; mi < L::MI; mi++) r[mi][0] = r[mi][1] = INT_MIN;
        NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) c[nj][0] = c[nj][1] = INT_MIN;
    }
    NB_DM void row(int mi, int q, int v) { r[mi][q >> 1] = imax(r[mi][q >> 1], v); }
    NB_DM void col(int nj, int q, int v) { c[nj][q & 1] = imax(c[nj][q & 1], v); }
    NB_DM void flush(int *sR, int *sC, int w, int l) const {
        NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++)
            if (sR && r[mi][h] != INT_MIN) sm_maxi(&sR[L::row(w, l, mi, 2 * h)], r[mi][h]);
        NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
            if (sC && c[nj][e] != INT_MIN) sm_maxi(&sC[L::col(w, l, nj, e)], c[nj][e]);
    }
};

/* Rolled epilogue sweeps. A sweep that processes row block 0 of a lane's tile and then rotates the MI row blocks
 * (block mi takes block mi + 1, block 0 goes last) visits every block once in MI steps of a rolled loop and leaves the
 * tile in its original order: the element code exists once (one row block: 16 independent elements, fully unrolled)
 * instead of MI times, with no dynamic register indexing. Fully unrolled element sweeps were too large for the
 * instruction cache (Nsight: about a third of the epilogue stalls were instruction fetch). Per-row values that go with
 * the blocks rotate with them. */
template <int MI, int NJ> NB_D void ep_rot(FC (&t)[MI][NJ]) {
    FC f[NJ];
    NB_UNROLL for (int nj = 0; nj < NJ; nj++) f[nj] = t[0][nj];
    NB_UNROLL for (int mi = 0; mi + 1 < MI; mi++) NB_UNROLL for (int nj = 0; nj < NJ; nj++) t[mi][nj] = t[mi + 1][nj];
    NB_UNROLL for (int nj = 0; nj < NJ; nj++) t[MI - 1][nj] = f[nj];
}
template <int MI> NB_D void ep_rot(int (&a)[MI][2]) {
    const int f0 = a[0][0], f1 = a[0][1];
    NB_UNROLL for (int mi = 0; mi + 1 < MI; mi++) {
        a[mi][0] = a[mi + 1][0];
        a[mi][1] = a[mi + 1][1];
    }
    a[MI - 1][0] = f0;
    a[MI - 1][1] = f1;
}

/* Wide warp tiles (GK_PL: 64 columns, NJ = 8) are swept in EP_HV(L) column parts of EP_JB(L) fragments each: the
 * active part sits at fragments 0 .. JB-1 of the lane's tile, so a sweep keeps the per-column values of one part live
 * (2 JB of them); after a part, ep_part moves the next one there (after EP_HV parts the tile is back in order). Within
 * a part the row blocks rotate as in ep_rot. With 32-column warp tiles (every other configuration) HV = 1 and the part
 * loop is one pass; with 64 columns the parts are 16 columns, since the 128 accumulators leave few registers for the
 * per-entry chains. Column nj of the active part hp is L::col(w, l, nj + JB hp, e). */
#define EP_JB(L) ((L::NJ) > 4 ? 2 : (int)(L::NJ))
#define EP_HV(L) ((int)(L::NJ) / EP_JB(L))
template <int JB, int MI, int NJ> NB_D void ep_rotp(FC (&t)[MI][NJ]) {
    FC f[JB];
    NB_UNROLL for (int nj = 0; nj < JB; nj++) f[nj] = t[0][nj];
    NB_UNROLL for (int mi = 0; mi + 1 < MI; mi++) NB_UNROLL for (int nj = 0; nj < JB; nj++) t[mi][nj] = t[mi + 1][nj];
    NB_UNROLL for (int nj = 0; nj < JB; nj++) t[MI - 1][nj] = f[nj];
}
template <int JB, int MI, int NJ> NB_D void ep_part(FC (&t)[MI][NJ]) {
    if (NJ > JB) NB_UNROLL for (int mi = 0; mi < MI; mi++) {
        FC f[JB];
        NB_UNROLL for (int nj = 0; nj < JB; nj++) f[nj] = t[mi][nj];
        NB_UNROLL for (int nj = 0; nj + JB < NJ; nj++) t[mi][nj] = t[mi][nj + JB];
        NB_UNROLL for (int nj = 0; nj < JB; nj++) t[mi][NJ - JB + nj] = f[nj];
    }
}
/* rmxB of the active part's columns (0 beyond N), the b values of XT for part hp */
template <class L, int JB> NB_D void xt_part(const Opnd &B, int N, int z, int n0, int w, int l, int hp, int (*xb)[2]) {
    NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
        const int c = n0 + L::col(w, l, nj + JB * hp, e);
        xb[nj][e] = c < N ? op_rmx(B, z, c) : 0;
    }
}

/* Epilogue shared memory: a bump allocator over the CTA's (then free) pipeline buffers, 16-byte granules. */
template <class T> NB_CX int sm_sz(int n) { return nb_al16((int)sizeof(T) * n); }
struct SmBump {
    unsigned char *p;
    template <class T> NB_DM T *take(int n) {
        T *r = (T *)p;
        p += sm_sz<T>(n);
        return r;
    }
};

/* Epilogue element coordinates and loops in layout L */
#define EP_ARGS const GemmP &g, int z, int r0, int n0, FC(*res)[NL][L::MI][L::NJ], FC(*aux)[NL][L::MI][L::NJ], unsigned char *sm
#define EP_VAL(mi, nj, q) res[WI][LI][mi][nj].x[q]
#define EL_ROW(w, l, mi, q) (r0 + L::row((w), (l), (mi), (q)))
#define EL_COL(w, l, nj, q) (n0 + L::col((w), (l), (nj), (q)))
#define EL_FOR \
    NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int q = 0; q < 4; q++)
