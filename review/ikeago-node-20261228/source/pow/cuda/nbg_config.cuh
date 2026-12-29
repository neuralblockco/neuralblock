/* Per-architecture resources and the launch configurations of the GEMM engine (nbg_gemm.cuh). Every kernel takes its
 * thread count, resident CTAs per SM, pipeline stages, tile shape and shared-memory size from here; nothing else
 * computes them. Each configuration is checked at compile time against the resources of the architecture it is
 * compiled for (nb_res_check, evaluated in each device pass), and the host checks the live device's limits before
 * the first launch (nbg_check_device in neuralhash_cuda.cu).
 *
 * Architecture classes (AC): 0 = sm_80 and newer (cp.async, ldmatrix, at least 99 KB of shared memory per CTA by
 * opt-in), 1 = sm_75 (ldmatrix, no cp.async, 64 KB opt-in), 2 = sm_61 (dp4a only, 48 KB). A kernel instantiated for
 * one class compiles to a trap stub for the others, so each architecture carries one full body per kernel. */
#pragma once

#if defined(__CUDA_ARCH__)
#define NB_SM (__CUDA_ARCH__ / 10)
#else
#define NB_SM 0
#endif

/* host + device, inline (member functions and host layout tests) */
#ifdef __CUDACC__
#define NB_CX __host__ __device__ constexpr /* compile-time helpers usable in device code */
#define NB_HDF __host__ __device__ __forceinline__
#else
#define NB_CX constexpr
#define NB_HDF inline
#endif

NB_CX int nb_ac_of(int sm) { return sm >= 80 ? 0 : (sm >= 75 ? 1 : 2); }
/* the table row of a compute capability (the nearest listed one at or below it) */
NB_CX int nb_sm_row(int sm) {
    return sm >= 120 ? 120 : sm >= 100 ? 100 : sm >= 90 ? 90 : sm >= 89 ? 89 : sm >= 86 ? 86 : sm >= 80 ? 80 : sm >= 75 ? 75 : 61;
}
NB_CX int nb_imax(int a, int b) { return a > b ? a : b; }
NB_CX int nb_imin(int a, int b) { return a < b ? a : b; }
NB_CX int nb_al16(int b) { return (b + 15) & ~15; }

/* Resources per SM and per CTA (bytes, threads). The host re-checks the shared-memory limits on the live device. */
template <int SM> struct ArchR;
#define NB_ARCH_R(SM, SMEM_SM, OPTIN, RESV, MAXT, MAXCTA, CPA)                                                         \
    template <> struct ArchR<SM> {                                                                                     \
        enum {                                                                                                         \
            SMEM_PER_SM = SMEM_SM, SMEM_PER_BLOCK_OPTIN = OPTIN, SMEM_RESERVED_PER_BLOCK = RESV,                     \
            MAX_THREADS_PER_SM = MAXT, MAX_CTAS_PER_SM = MAXCTA, REGS_PER_SM = 65536, MAX_REGS_PER_THREAD = 255,      \
            HAS_CP_ASYNC = CPA                                                                                         \
        };                                                                                                             \
    };
NB_ARCH_R(61, 98304, 49152, 0, 2048, 32, 0)
NB_ARCH_R(75, 65536, 65536, 0, 1024, 16, 0)
NB_ARCH_R(80, 167936, 166912, 1024, 2048, 32, 1)
NB_ARCH_R(86, 102400, 101376, 1024, 1536, 16, 1)
NB_ARCH_R(89, 102400, 101376, 1024, 1536, 24, 1)
NB_ARCH_R(90, 233472, 232448, 1024, 2048, 32, 1)
NB_ARCH_R(100, 233472, 232448, 1024, 2048, 32, 1)
NB_ARCH_R(120, 102400, 101376, 1024, 1536, 32, 1)
#undef NB_ARCH_R

/* The largest dynamic shared memory any kernel of class AC asks for (host check against the device's opt-in limit) */
NB_CX int nb_ac_smem_max(int ac) { return ac == 0 ? 101376 : (ac == 1 ? 65536 : 49152); }

/* Compile-time resource check of one kernel configuration on architecture SM: shared memory per CTA within the
 * opt-in limit, MINB resident CTAs within the SM's shared memory (with the per-CTA reservation) and threads, static
 * shared memory within 48 KB, and the register budget (REGS: accumulator and fragment registers the tile needs) leaving
 * at least 55 registers for addresses, loop state and the epilogue under the cap MINB CTAs impose. */
template <int SM, int NT, int MINB, int SMEM_DYN, int SMEM_STATIC, int REGS> struct NbResCheck {
    typedef ArchR<nb_sm_row(SM)> A;
    static constexpr int CAP = nb_imin(A::MAX_REGS_PER_THREAD, A::REGS_PER_SM / (MINB * NT));
    static_assert(SMEM_DYN + SMEM_STATIC <= A::SMEM_PER_BLOCK_OPTIN, "shared memory per CTA beyond the opt-in limit");
    static_assert(MINB * (SMEM_DYN + SMEM_STATIC + A::SMEM_RESERVED_PER_BLOCK) <= A::SMEM_PER_SM,
                  "MINB CTAs do not fit the SM's shared memory");
    static_assert(MINB * NT <= A::MAX_THREADS_PER_SM, "MINB CTAs exceed the SM's threads");
    static_assert(MINB <= A::MAX_CTAS_PER_SM, "MINB beyond the resident-CTA limit");
    static_assert(SMEM_STATIC <= 49152, "static shared memory beyond 48 KB");
    static_assert(SMEM_DYN + SMEM_STATIC <= nb_ac_smem_max(nb_ac_of(SM)), "beyond the class's host-checked limit");
    static_assert(REGS <= 200 && REGS + 55 <= CAP, "register budget: accumulators + fragments too large for MINB CTAs");
    static constexpr bool ok = true;
};

/* Warp layout of a BM x BN CTA tile: NW warps as WGM (rows) x WGN (columns), warp tile WM x WN of MI x NJ
 * m16n8 fragments. Lane l of warp w holds element (mi, nj, q) at local row row(w, l, mi, q), column col(...). */
template <int NT_, int WGM_, int WGN_, int BM_, int BN_> struct Lay {
    enum {
        NT = NT_, NW = NT_ / 32, WGM = WGM_, WGN = WGN_, BM = BM_, BN = BN_, WM = BM_ / WGM_, WN = BN_ / WGN_,
        MI = WM / 16, NJ = WN / 8
    };
    static_assert(WGM_ * WGN_ == NT_ / 32 && WM % 16 == 0 && WN % 8 == 0 && NJ % 2 == 0, "warp layout");
    NB_HDF static int row(int w, int l, int mi, int q) { return (w / WGN) * WM + mi * 16 + (l >> 2) + 8 * (q >> 1); }
    NB_HDF static int col(int w, int l, int nj, int q) { return (w % WGN) * WN + nj * 8 + 2 * (l & 3) + (q & 1); }
};

/* GEMM engine configurations. Every configuration but GK_PL has 64 x 32 warp tiles (64 int32 accumulators per thread): a
 * 64 x 64 warp tile (128 accumulators) plus two k-steps of fragments (64 registers) leaves about 60 registers for the
 * copy pointers, ldmatrix addresses, loop state and the epilogue, and spills in the main loop already (ptxas, sm_89 and
 * sm_120); with 64 accumulators the plain products keep both k-steps in flight and the chunked ones, which hold 64 sums
 * besides, load one k-step at a time.
 *   GK_P   plain (one chunk): CTA 128 x 128, 8 warps (2 x 4), 1 CTA per SM; 64-byte k-tiles, 3 cp.async stages on
 *          AC 0 (48 KB: a second CTA of another kernel still fits beside it), 2 on AC 1-2; fragments of both k-steps
 *          in flight.
 *   GK_C   chunked: the same tile and warps; on AC 0 128-byte k-tiles in 2 stages (64 KB: the per-k-tile work, the
 *          barrier, copies and parameter preparation, is spread over 64 mma per warp instead of 32), a ring of 4
 *          parameter slots (a k-tile holds up to two 64-entry chunks); on AC 1-2 64-byte k-tiles in 2 stages and 2
 *          slots; one k-step of fragments at a time.
 *   GK_C64 chunked, CTA 128 x 64, 8 warps of 64 x 16: the fc2 input gradient on AC 1-2, where the auxiliary product's
 *          accumulators stay in registers (on AC 0 the chunked sums are parked in shared memory instead).
 * A stage holds the A and B k-tiles. */
enum { GK_P = 0, GK_C = 1, GK_C64 = 2, GK_PN = 3, GK_PM = 4, GK_PL = 5, GK_CN = 6 };
/* Further configurations (the choice per product: gemm_p64 .. gemm_c, NBG_PTILE and NBG_CTILE):
 *   GK_PL  plain, CTA 128 x 256, 8 warps of 64 x 64 (128 accumulators per thread), 1 CTA per SM, 3 stages (72 KB); one
 *          k-step of fragments at a time (with both in flight the accumulators and fragments alone take 192
 *          registers). The epilogues run over column halves of the warp tile (ep_halves).
 *   GK_PN  plain, CTA 128 x 64, 4 warps of 64 x 32, 2 CTAs per SM: one CTA's epilogue overlaps the other's main loop.
 *   GK_PM  plain, CTA 64 x 128, 4 warps, 2 CTAs per SM.
 *   GK_CN  chunked, CTA 128 x 64, 4 warps of 64 x 32, 2 CTAs per SM, 64-byte k-tiles in 3 stages: the per-chunk
 *          alignment of one CTA overlaps the products of the other. */
NB_CX int nb_gplain(int kind) { return kind == GK_P || kind == GK_PN || kind == GK_PM || kind == GK_PL; }
NB_CX int nb_gkt(int ac, int kind) { return ac == 0 && kind == GK_C ? 128 : 64; } /* k-tile bytes */
NB_CX int nb_gbm(int kind) { return kind == GK_PM ? 64 : 128; }
NB_CX int nb_gbn(int kind) { return kind == GK_C64 || kind == GK_PN || kind == GK_CN ? 64 : (kind == GK_PL ? 256 : 128); }
template <int AC, int KIND> struct GCfg {
    enum {
        BM = nb_gbm(KIND), BN = nb_gbn(KIND),
        NT = KIND == GK_PN || KIND == GK_PM || KIND == GK_CN ? 128 : 256, MINB = NT == 128 ? 2 : 1,
        FDB = nb_gplain(KIND) && KIND != GK_PL, /* fragments of both k-steps */
        KT = nb_gkt(AC, KIND), ST = AC == 0 ? (nb_gplain(KIND) || KIND == GK_CN ? 3 : (KT == 128 ? 2 : 4)) : 2,
        STAGE = (BM + BN) * KT, CHUNKED = !nb_gplain(KIND), RS = KT == 128 ? 4 : 2, /* parameter ring slots */
        RING = CHUNKED ? RS * (BM * 16 + BN * 4) : 0, /* per-row AlP and per-column int */
        MAIN = ST * STAGE + RING
    };
    typedef Lay<NT, BM / 64, NT / 32 / (BM / 64), BM, BN> L;
    enum {
        ACC_REGS = (CHUNKED ? 2 : 1) * L::MI * L::NJ * 4 + (KIND == GK_C64 ? L::MI * L::NJ * 4 : 0),
        FRAG_REGS = (FDB ? 2 : 1) * (L::MI * 4 + L::NJ * 2)
    };
    /* the parked chunked sums (AC 0, fc2 input gradient): one int4 per (mi, nj) per thread, then a 2-stage pipeline
     * of 64-byte k-tiles for the auxiliary one-chunk product behind them */
    enum { PARK = NT * L::MI * L::NJ * 16, PARKED = PARK + 2 * (BM + BN) * 64 };
};
