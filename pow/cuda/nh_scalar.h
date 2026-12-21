/* NeuralHash v1.1 scalar integer helpers shared by the GPU back ends: the per-entry arithmetic of
 * pow/ref/neuralhash.c (rounding shifts, saturating shifts, floor and rounding divisions, isqrt, iexp, GELU, asum of a
 * few terms, the req candidate, Q16 logits, residual terms), written without a 128-bit type so that they run on GPUs. Plain C (C99 or C++); the only qualifier is
 * NH_HD, which expands to __host__ __device__ under nvcc and to static inline otherwise (a Metal or other port defines
 * NH_HD and, if needed, NH_CLZ64 before including this header). Integer arithmetic only: arithmetic right shifts of
 * signed values are assumed, as in the reference. */
#ifndef NB_NH_SCALAR_H
#define NB_NH_SCALAR_H

#ifndef NH_HD
#if defined(__CUDACC__)
#define NH_HD __host__ __device__ __forceinline__
#else
#define NH_HD static inline
#endif
#endif

typedef long long nh_i64;
typedef unsigned long long nh_u64;

#ifndef NH_CLZ64
#if defined(__CUDA_ARCH__)
#define NH_CLZ64(v) __clzll((long long)(v))
#elif defined(__GNUC__) || defined(__clang__)
#define NH_CLZ64(v) __builtin_clzll(v)
#endif
#endif

/* bitlen(v): the number of binary digits of v (0 for 0). */
NH_HD int bl64(nh_u64 v) {
#ifdef NH_CLZ64
    return v ? 64 - (int)NH_CLZ64(v) : 0;
#else
    int n = 0;
    while (v) {
        n++;
        v >>= 1;
    }
    return n;
#endif
}
NH_HD nh_i64 iabs_(nh_i64 x) { return x < 0 ? -x : x; }
NH_HD nh_i64 clip_(nh_i64 x, nh_i64 lo, nh_i64 hi) { return x < lo ? lo : (x > hi ? hi : x); }
NH_HD int sign_(nh_i64 x) { return (x > 0) - (x < 0); }
NH_HD int imax(int a, int b) { return a > b ? a : b; }
NH_HD int imin(int a, int b) { return a < b ? a : b; }
/* rshift(x, s) = floor((x + 2^(s-1)) / 2^s): (x >> s) plus bit s-1 of x (arithmetic shifts); 0 for s >= 64. */
NH_HD nh_i64 rsh(nh_i64 x, int s) {
    if (s <= 0) return x;
    if (s >= 64) return 0;
    return (x >> s) + ((x >> (s - 1)) & 1);
}
NH_HD nh_i64 shf(nh_i64 x, int s) { return s >= 0 ? rsh(x, s) : (nh_i64)((nh_u64)x << (-s)); }
NH_HD nh_i64 sats(nh_i64 x, int s, nh_i64 lim) {
    if (s >= 0) return clip_(rsh(x, s), -lim, lim);
    if (!x) return 0;
    int k = -s;
    if (k >= 62) return x > 0 ? lim : -lim;
    nh_i64 m = lim >> k;
    if (x > m) return lim;
    if (x < -m) return -lim;
    return (nh_i64)((nh_u64)x << k);
}
NH_HD nh_i64 nh_fdiv(nh_i64 a, nh_i64 b) {
    nh_i64 q = a / b;
    if ((a % b) != 0 && ((a < 0) != (b < 0))) q--;
    return q;
}
/* floor((2a + b) / 2b) for b > 0 without forming 2a. */
NH_HD nh_i64 rdiv_(nh_i64 a, nh_i64 b) {
    nh_i64 q = nh_fdiv(a, b), r = a - q * b;
    return q + (2 * r >= b ? 1 : 0);
}
NH_HD nh_i64 isqrt_(nh_i64 v) {
    nh_u64 x = (nh_u64)v, r = 0, bit = (nh_u64)1 << 62;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return (nh_i64)r;
}
#define LN2_Q16 45426
#define A_E 23495
#define B_E 88670
#define C_E 22544
NH_HD nh_i64 iexp_(nh_i64 x) {
    if (x < -40 * 65536) x = -40 * 65536;
    nh_i64 z = nh_fdiv(-x, LN2_Q16);
    nh_i64 p = x + z * LN2_Q16;
    nh_i64 L = rsh((nh_i64)A_E * (p + B_E) * (p + B_E), 32) + C_E;
    return rsh(L, (int)z);
}
/* iexp_ for x <= 0 in 32-bit steps (the same value): -x is clamped below 40 2^16 < 2^22, so z = floor(-x / LN2) is a
 * 32-bit division by a constant; L < 2^17 and rshift(L, z) = ((2L >> min(z, 31)) + 1) >> 1 (2L < 2^18; z >= 31 gives
 * 0, as rshift does). Falls back to iexp_ for x > 0. */
NH_HD nh_i64 iexp_np(nh_i64 x) {
    if (x > 0) return iexp_(x);
    unsigned nx = x < -40 * 65536 ? 40u * 65536u : (unsigned)(-x);
    unsigned z = nx / (unsigned)LN2_Q16;
    int pb = B_E - (int)(nx - z * (unsigned)LN2_Q16); /* p + B_E, p = x + z LN2 in (-LN2, 0] */
    nh_u64 t = (nh_u64)A_E * (nh_u64)((nh_u64)pb * (nh_u64)pb);
    int L = (int)((t >> 32) + ((t >> 31) & 1)) + C_E;
    int zc = z < 31 ? (int)z : 31;
    return (((2 * L) >> zc) + 1) >> 1;
}
/* rdiv_(a, b) for a < 2^32 and 0 < b < 2^31 with inv = floor((2^32 - 1) / b) (nh_rinv32): q0 = floor(a inv / 2^32)
 * lies in (a / b - 2, a / b], so floor(a / b) is q0 plus at most two corrections; then the rounding bit. */
NH_HD unsigned nh_rinv32(unsigned b) { return 0xffffffffu / b; }
NH_HD nh_i64 rdiv_inv32(unsigned a, unsigned b, unsigned inv) {
    unsigned q = (unsigned)(((nh_u64)a * inv) >> 32), r = a - q * b;
    if (r >= b) {
        q++;
        r -= b;
    }
    if (r >= b) {
        q++;
        r -= b;
    }
    return (nh_i64)q + (r >= b - r ? 1 : 0);
}
/* high 64 bits of a 64 x 64-bit unsigned product */
NH_HD nh_u64 nh_mulhi64(nh_u64 a, nh_u64 b) {
#if defined(__CUDA_ARCH__)
    nh_u64 h;
    asm("mul.hi.u64 %0, %1, %2;" : "=l"(h) : "l"(a), "l"(b));
    return h;
#else
    nh_u64 al = a & 0xffffffffu, ah = a >> 32, bl = b & 0xffffffffu, bh = b >> 32;
    nh_u64 ll = al * bl, lh = al * bh, hl = ah * bl, hh = ah * bh;
    nh_u64 mid = (ll >> 32) + (lh & 0xffffffffu) + (hl & 0xffffffffu);
    return hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
#endif
}
/* rdiv_(a, b) for 0 <= a < 2^63 and b > 0 with inv = floor((2^64 - 1) / b) precomputed (nh_rinv): q0 = mulhi(a, inv)
 * is floor(a / b) or one less (a inv / 2^64 lies in (a / b - 1, a / b]), corrected once; then the rounding bit. */
NH_HD nh_u64 nh_rinv(nh_i64 b) { return ~(nh_u64)0 / (nh_u64)b; }
NH_HD nh_i64 rdiv_inv(nh_i64 a, nh_i64 b, nh_u64 inv) {
    nh_u64 q = nh_mulhi64((nh_u64)a, inv), r = (nh_u64)a - q * (nh_u64)b;
    if (r >= (nh_u64)b) {
        q++;
        r -= (nh_u64)b;
    }
    return (nh_i64)q + (r >= (nh_u64)b - r ? 1 : 0);
}
/* rdiv_(a, b) for |a| < 2^63 and b > 0 with inv = nh_rinv(b). For a = -(q b + r), 0 <= r < b:
 * floor(-a' / b + 1/2) = -q - [2r > b] (a tie rounds up, toward -q). */
NH_HD nh_i64 rdiv_inv_s(nh_i64 a, nh_i64 b, nh_u64 inv) {
    if (a >= 0) return rdiv_inv(a, b, inv);
    nh_u64 aa = (nh_u64)0 - (nh_u64)a, q = nh_mulhi64(aa, inv), r = aa - q * (nh_u64)b;
    if (r >= (nh_u64)b) {
        q++;
        r -= (nh_u64)b;
    }
    return -(nh_i64)q - (r > (nh_u64)b - r ? 1 : 0);
}
#define S2_G 46341
#define A_G (-18927)
#define B_G 115933
NH_HD void gelu_parts(nh_i64 x, int E, nh_i64 *Ls, nh_i64 *w, nh_i64 *u) {
    nh_i64 uu = sats(iabs_(x) * S2_G, -E, B_G);
    nh_i64 ww = uu - B_G;
    nh_i64 La = rsh((nh_i64)A_G * ww * ww, 32) + 65536;
    *Ls = sign_(x) * La;
    *w = ww;
    *u = uu;
}
NH_HD nh_i64 gelu_D(nh_i64 x, int E) {
    nh_i64 L, w, u;
    gelu_parts(x, E, &L, &w, &u);
    nh_i64 Lp = u < B_G ? rsh(2 * (nh_i64)A_G * w, 16) : 0;
    nh_i64 xq = sats(x, -(E + 16), (nh_i64)1 << 40);
    return rsh(65536 + L, 1) + rsh(rsh(rsh(xq * Lp, 16) * S2_G, 16), 1);
}
/* asum of n (value, exponent) terms (exact definition; small n). */
NH_HD void asum_n(const nh_i64 *v, const int *e, int n, nh_i64 *ov, int *oe) {
    int have = 0, M = 0;
    for (int i = 0; i < n; i++) {
        if (!v[i]) continue;
        int m = e[i] + bl64((nh_u64)iabs_(v[i]));
        if (!have || m > M) M = m;
        have = 1;
    }
    if (!have) {
        *ov = 0;
        *oe = 0;
        return;
    }
    int E = M - 46;
    nh_i64 s = 0;
    for (int i = 0; i < n; i++)
        if (v[i]) s += shf(v[i], E - e[i]);
    *ov = s;
    *oe = E;
}
/* req candidate of one nonzero entry: the smallest exponent at which it fits in Q (bq = bitlen(Q)). The
 * check of delta = 0 is made whatever the direction of the shift. */
NH_HD int req_cand(nh_i64 v, int e, nh_i64 Q, int bq) {
    int c = e + bl64((nh_u64)iabs_(v)) - bq;
    if (iabs_(shf(v, c - e)) > Q) c++;
    return c;
}

#ifndef Q8
#define Q8 ((nh_i64)127)
#define Q16 ((nh_i64)32512)
#define Q30 ((nh_i64)((1 << 30) - 1))
#endif
#define X40 ((nh_i64)40 * 65536)
#define NH_GF_ 16
#define NH_GLIM_ ((nh_i64)1 << 47)
#define NH_RTERM_ ((nh_i64)1 << 31)
#define NH_RMAX_ ((nh_i64)1073741823)

/* ------------------------------------------------------------------ branch-free forms (attention per-element code)
 * Each equals the general helper on the stated domain (unit-tested exhaustively or on dense grids). */
NH_HD unsigned nh_umulhi(unsigned a, unsigned b) {
#if defined(__CUDA_ARCH__)
    return __umulhi(a, b);
#else
    return (unsigned)(((nh_u64)a * b) >> 32);
#endif
}
/* bitlen of a 32-bit magnitude */
NH_HD int nh_bl32(unsigned v) {
#if defined(__CUDA_ARCH__)
    return 32 - __clz((int)v);
#else
    return v ? 32 - __builtin_clz(v) : 0;
#endif
}
/* iexp_(-nx) for 0 <= nx <= 40 2^16. z = floor(nx / LN2) = floor(nx M / 2^37) with M = ceil(2^37 / 45426) = 3025558:
 * 45426 M = 2^37 + 44236 and nx 44236 < 2^37 on the domain, so the excess stays below 1 / 45426. pb = p + B_E in
 * (B_E - LN2, B_E], w = A_E pb < 2^31, so A_E pb^2 = w pb and rshift(w pb, 32) = (w pb + 2^31) >> 32; L < 2^17 and
 * rshift(L, z) = ((2L >> z) + 1) >> 1 (z <= 57: a shift by 32 or more gives 0, as PTX shr.u32 does). */
NH_HD int nh_iexp32(unsigned nx) {
    const unsigned z = nh_umulhi(nx, 3025558u) >> 5, pb = (unsigned)B_E - nx + z * 45426u, w = (unsigned)A_E * pb;
    const unsigned L2 = 2 * ((unsigned)(((nh_u64)w * pb + 0x80000000u) >> 32) + (unsigned)C_E);
#if defined(__CUDA_ARCH__)
    unsigned y;
    asm("shr.u32 %0, %1, %2;" : "=r"(y) : "r"(L2), "r"(z));
#else
    const unsigned y = L2 >> (z < 31 ? z : 31);
#endif
    return (int)((y + 1) >> 1);
}
/* P = rdiv(ex 2^15, Z) for 0 <= ex <= 65554 = iexp(0) and 65554 <= Z < 2^31 (a row sum holds its largest term iexp(0))
 * as one high product: nh_prow gives the row's R - 2^32 and sh, nh_pq the quotient
 *   (ex R + 2^(k-1)) >> k,  k = 32 + sh = bl + 17,  bl = bitlen(Z - 1) (so Z <= 2^bl),  R ~ N / Z, N = 2^(32 + bl),
 * where 2^32 <= R < 2^33, so ex R + 2^(k-1) = 2^32 (ex + 2^(sh-1)) + ex (R - 2^32) and the low word drops out (floor).
 * Exactness: rdiv = floor(q), q = (ex 2^16 + Z) / (2 Z). With R = (N + r') / Z the value floored is q + ex r' / (Z 2^k).
 *   Z even, R = ceil(N / Z), 0 <= r' < Z: q's numerator is even, so q is at least 1/Z below the next integer, and
 *     ex r' < 2^17 2^bl = 2^k;
 *   Z odd, R = the nearer of floor and ceil, |r'| < Z / 2: q is at least 1 / (2Z) below the next integer, and it is
 *     never an integer (that needs Z | ex and then an odd quotient ex 2^16 / Z), so it is also at least 1 / (2Z) above
 *     the last one; 2 ex |r'| < 65554 Z < 2^k. */
NH_HD void nh_prow(unsigned Z, unsigned *R, int *sh) {
    const int bl = nh_bl32(Z - 1);
    const nh_u64 N = (nh_u64)1 << (32 + bl);
    nh_u64 q = N / Z;
    const nh_u64 r = N - q * Z;
    if (r && (!(Z & 1) || 2 * r > Z)) q++;
    *R = (unsigned)q; /* q - 2^32 */
    *sh = bl - 15;
}
NH_HD int nh_pq(int ex, unsigned R, int sh) {
    return (int)(((unsigned)ex + nh_umulhi((unsigned)ex, R) + (1u << (sh - 1))) >> sh);
}
/* rshift(x, s) for s >= 0 and shift(x, s) for s < 0 of an i32 x with |x| < 2^30 (|x 2^-s| < 2^31 when s < 0):
 * both sides computed, then selected; shift counts clamped (rshift by 31 or more of such x is 0) */
NH_HD int nh_shf32(int x, int s) {
    const int sl = s < 0 ? (-s < 31 ? -s : 31) : 0, sr = s > 1 ? (s - 1 < 31 ? s - 1 : 31) : 0;
    const int l = (int)((unsigned)x << sl), r = s >= 1 ? ((x >> sr) + 1) >> 1 : x;
    return s < 0 ? l : r;
}
/* the same for an i64 x with |x| < 2^62 (|x 2^-s| < 2^63 when s < 0; a zero x may take any s) */
NH_HD nh_i64 nh_shf64(nh_i64 x, int s) {
    const int sl = s < 0 ? (-s < 63 ? -s : 63) : 0, sr = s > 1 ? (s - 1 < 63 ? s - 1 : 63) : 0;
    const nh_i64 l = (nh_i64)((nh_u64)x << sl), r = s >= 1 ? ((x >> sr) + 1) >> 1 : x;
    return s < 0 ? l : r;
}
/* q16l(S, t - 16) of a score |S| < 2^20 (t = its exponent + 16): rshift(S, -t) for t <= 0, else S 2^min(t, 40)
 * clipped to +-2^40 (a left shift by 40 or more of a nonzero S saturates) */
NH_HD nh_i64 nh_x16(int S, int t) {
    const nh_i64 l = (nh_i64)S * ((nh_i64)1 << (t > 0 ? (t < 40 ? t : 40) : 0));
    const nh_i64 v = t > 0 ? l : (nh_i64)nh_shf32(S, -t), lim = (nh_i64)1 << 40;
    return v > lim ? lim : (v < -lim ? -lim : v);
}
/* nh_x16(S, t) in 32 bits for t <= 10, given s = 10 - t >= 0 (|S| < 2^20, so |S 2^11| < 2^31 and the result is below
 * 2^30): S 2^t = (S 2^10) 2^-s, and rshift(v, s) = (floor(2 v / 2^s) + 1) >> 1 for every s >= 0. Shift counts above 31
 * act as 31 (PTX shr.s32 clamps them by definition). */
NH_HD int nh_x32(int S, int s) {
    const int v = S * 2048;
#if defined(__CUDA_ARCH__)
    int y;
    asm("shr.s32 %0, %1, %2;" : "=r"(y) : "r"(v), "r"(s));
#else
    const int y = v >> (s < 31 ? s : 31);
#endif
    return (y + 1) >> 1;
}
/* "no term" of nh_dsw's maxima (keeps the exponent arithmetic far from overflow) */
#define NH_MNONE (-(1 << 29))
/* dS of one attention element as at_dS: u = asum(dP, -delta) with dP = (a, ea), |a| < 2^28, and the row's delta given
 * as nD = -D (|D| < 2^60), eb = Edelta, Mb = D ? eb + bitlen|D| : NH_MNONE; returns P u.v (0 for a zero result) and
 * sets *E = u.e (the dS exponent is u.e - 18). Each term is shifted on its own against u.e = max(Ma, Mb) - 46. */
NH_HD nh_i64 nh_dsw(int P, int a, int ea, nh_i64 nD, int eb, int Mb, int *E) {
    const int Ma = a ? ea + nh_bl32(a < 0 ? 0u - (unsigned)a : (unsigned)a) : NH_MNONE, e = (Ma > Mb ? Ma : Mb) - 46;
    *E = e;
    return (nh_i64)P * (nh_shf64(a, e - ea) + nh_shf64(nD, e - eb));
}
/* ------------------------------------------------------------------ dS in short arithmetic, with exact fallbacks
 * One query i, key j <= i. a = dPv (|a| < 2^28), 0 <= P <= 2^15, nD = -D_i (|D_i| < 2^60), dl = Ev_i - ev8_j >= 0 for a
 * live v8_j (a = 0 otherwise), eb = Edo_i + Ev_i - 31 the exponent of delta, so that dP has exponent eb + 31 - dl.
 * The exact dS is T* 2^(eb + G - 18) with T* = P u 2^(u.e - eb - G), u = asum(dP, -delta). For 0 <= G <= 14 and
 * dl <= 31 - G let
 *     U = a 2^(31 - G - dl) + floor(nD / 2^G)       (one widening multiply-add; |U| < 2^(61 - G)).
 * BOUND: |T* - P U| <= P 2^(15 - G).
 *   u rounds each of its two terms to the grid 2^(u.e), each by at most half a unit (by nothing for a left shift), so
 *   it is within 2^(u.e) of the exact dP - delta; u.e = M - 46 with M <= max((eb + 31 - dl) + 28, eb + 60) = eb + 60,
 *   so that error is at most 2^(eb + 14), that is 2^(14 - G) units of 2^(eb + G). The floor in U loses less than one
 *   unit, and 1 <= 2^(14 - G). Together at most 2^(15 - G) units, times P.
 * Shift counts are taken modulo 32 (one wrapping shift on the device): outside dl's range the caller has a = 0 (an empty
 * v8_j) or P = 0 (j > i), and the product with P stays right whatever the count gives. */
NH_HD nh_i64 nh_dsu(int a, int t, nh_i64 nDG) { return (nh_i64)a * (int)(1u << (t & 31)) + nDG; }

/* dS's delta term in three operations: shift(P a, dl - 16) = 2 (P << (15 - dl)) a for 0 <= dl <= 15 (an exact left
 * shift by 16 - dl; P 2^(15 - dl) <= 2^30). Returns half the term, for a 64-bit sum that is doubled once. */
NH_HD nh_i64 nh_dhalf(int P, int a, int t) { return (nh_i64)(int)((unsigned)P << (t & 31)) * a; } /* t = 15 - dl */

/* The extremes of dS (tile exponents): h = floor(P U / 2^32) with G = 14, t = 17 - dl, nD14 = nD >> 14. |P U| < 2^62,
 * so h is an i32. By the bound above, |T* - P U| <= 2 P <= 2^16, so h - 1 < T* / 2^32 < h + 2. */
NH_HD int nh_dshi(int P, int a, int t, nh_i64 nD14) {
    const nh_u64 U = (nh_u64)nh_dsu(a, t, nD14);
    return (int)((unsigned)(((nh_u64)(unsigned)P * (unsigned)U) >> 32) + (unsigned)P * (unsigned)(U >> 32));
}
/* Bounds of the largest req candidate (Q16) of a set of dS entries of one row, from the largest h and the smallest h
 * (hx, hn) of the set: the largest |T*| / 2^32 lies in (max(hx - 1, -hn - 2), max(hx + 2, -hn + 1)).
 * The candidate of a magnitude m 2^(eb + 28) (= |T*| 2^(eb + 14 - 18)) is c0 = eb + 28 + bitlen(m) - 15, plus one
 * if m 2^-(bitlen - 15) does not round to at most 32512: at 32512.5 or more for a positive value, above 32512.5 for
 * a negative one (rounding half up). In the top-aligned word n = m 2^(32 - bitlen) the limit is 32512.5 2^17 =
 * 0xFE010000. The candidate grows with m, so evaluating the upper end with the positive rule and the lower end with
 * the negative rule brackets it: *lo <= c <= *hi. *lo is NH_MNONE when the lower end is not positive. */
NH_HD void nh_dscand(int hx, int hn, int eb, int *lo, int *hi) {
    const int u0 = hx + 2, u1 = 1 - hn, l0 = hx - 1, l1 = -2 - hn;
    const unsigned mu = (unsigned)(u0 > u1 ? u0 : u1); /* >= 2 */
    const int ml = l0 > l1 ? l0 : l1, bu = nh_bl32(mu), bl = nh_bl32((unsigned)(ml > 0 ? ml : 1));
    *hi = eb + 13 + bu + ((mu << (32 - bu)) >= 0xFE010000u ? 1 : 0);
    *lo = ml > 0 ? eb + 13 + bl + (((unsigned)ml << (32 - bl)) > 0xFE010000u ? 1 : 0) : NH_MNONE;
}

/* dS16 = shift(dS, against the tile exponent Eds) = floor(T* / 2^R + 1/2), R = Eds + 18 - eb - G. nh_ds16p prepares one
 * row against one tile: G = 14, or less so that R = 32 when the tile's values are small; s = R - 32 in [0, 30];
 * returns 0 when no 1 <= G <= 14 gives such an R (the caller uses the exact form). dead: do16_i or every v8_j is
 * empty (then a = nD = 0 and the result is 0). *t is the row's part of the shift count 31 - G - dl = *t + ev8_j. */
NH_HD int nh_ds16p(int dead, int Edo, int Ev, int Eds, nh_i64 nD, int *t, int *s, int *kap, nh_i64 *nDG, nh_i64 *half) {
    const int r = Eds + 18 - (Edo + Ev - 31), G = r >= 46 ? 14 : r - 32, ok = !dead && r >= 33 && r <= 76;
    const int s1 = ok ? r - G - 32 : 0, kb = ok ? 15 - G - s1 : 0;
    *t = ok ? 31 - G - Ev : 1 << 20;
    *s = s1;
    *kap = kb > 0 ? 1 << kb : 1;
    *nDG = ok ? nD >> G : 0;
    *half = (nh_i64)1 << (31 + s1); /* 2^(R - 1) */
    return ok || dead;
}
/* The value, from x = P U + 2^(R-1): v = floor(x / 2^R) = (high word of x) >> s. It equals floor(T* / 2^R + 1/2) unless
 * a multiple of 2^R lies within e = P 2^(15 - G) of x. With f = the 32 fraction bits of x / 2^R below the point and
 * K = P kap >= e / 2^s (kap = max(1, 2^(15 - G - s))): K <= f <= 2^32 - 1 - K implies e <= x mod 2^R and
 * (x mod 2^R) + e < 2^R, so the result is certain; otherwise (f + K mod 2^32 < 2 K) *sus is set and the caller redoes the
 * element exactly. K <= 2^29. x fits: |T*| / 2^R <= 32512.5 for every entry of the tile, and R + 16 <= 63 for G = 14
 * needs only |P U| < 2^62; for G < 14, R = 32. */
NH_HD int nh_ds16f(int P, int a, int t, int s, int kap, nh_i64 nDG, nh_i64 half, int *sus) {
    const nh_u64 U = (nh_u64)nh_dsu(a, t, nDG), lo = (nh_u64)(unsigned)P * (unsigned)U + (nh_u64)half;
    const unsigned hi = (unsigned)(lo >> 32) + (unsigned)P * (unsigned)(U >> 32);
    const unsigned f = (unsigned)((((nh_u64)hi << 32) | (unsigned)lo) >> s), K = (unsigned)P * (unsigned)kap;
    *sus |= f + K < 2 * K;
    return (int)hi >> s;
}
/* req(., Q30) candidate of an i32 sum 0 < |C| <= 2^30 with exponent X: C 2^(30 - bitlen) stays below 2^30 (or is 2^29
 * after the one right shift of |C| = 2^30), so the first try always fits: X + bitlen - 30. */
NH_HD int nh_reqc30(int C, int X) { return X + nh_bl32(C < 0 ? 0u - (unsigned)C : (unsigned)C) - 30; }

/* req_cand(w, e, Q16, 15) of a nonzero |w| < 2^62 */
NH_HD int nh_reqc16(nh_i64 w, int e) {
    const int bl = bl64((nh_u64)(w < 0 ? -w : w)), c = e + bl - 15;
    const nh_i64 q = nh_shf64(w, bl - 15);
    return c + ((q < 0 ? -q : q) > 32512 ? 1 : 0);
}

/* the Q16 value of an entry, saturated at 2^40 (0 for a zero entry). */
NH_HD nh_i64 q16l(nh_i64 v, int e) { return v ? sats(v, -(e + 16), (nh_i64)1 << 40) : 0; }
/* asum of two entries, zero terms ignored. */
NH_HD void asum2(nh_i64 v0, int e0, nh_i64 v1, int e1, nh_i64 *ov, int *oe) {
    nh_i64 tv[2] = {v0, v1};
    int te[2] = {e0, e1};
    asum_n(tv, te, 2, ov, oe);
}
/* the GELU input requantized on its own, (x, E) = req({u}, Q30); (0, 0) for a zero element. */
NH_HD void gelu_in(nh_i64 v, int e, nh_i64 *x, int *E) {
    if (!v) {
        *x = 0;
        *E = 0;
        return;
    }
    int c = req_cand(v, e, Q30, 30);
    *x = shf(v, c - e);
    *E = c;
}
/* forward: the entry (x (2^16 + L), E - 17). */
NH_HD void gelu_fwd(nh_i64 u, int ue, nh_i64 *v, int *e) {
    nh_i64 x, L, w, w0;
    int E;
    gelu_in(u, ue, &x, &E);
    gelu_parts(x, E, &L, &w, &w0);
    *v = x * (65536 + L);
    *e = *v ? E - 17 : 0;
}
/* derivative D at the same input. */
NH_HD nh_i64 gelu_Du(nh_i64 u, int ue) {
    nh_i64 x;
    int E;
    gelu_in(u, ue, &x, &E);
    return gelu_D(x, E);
}
/* term_s(v, e) = sat_shift(v', E_H - e', RTERM) with (v', e') = drop_s(v, e) (keep_scale ks, keep_shift kh). */
NH_HD nh_i64 rterm(nh_i64 v, int e, int keep, int EH, int ks, int kh) {
    if (!keep || !v) return 0;
    return sats(v * ks, EH - (e - kh), NH_RTERM_);
}
/* one gfin term on the grid 2^-(GEXP + GF), saturated at GLIM. */
NH_HD nh_i64 gterm(nh_i64 v, int e, int gexp) { return v ? sats(v, -(e + gexp + NH_GF_), NH_GLIM_) : 0; }
/* finalization: clip(rshift(F, GF), +-gclip). */
NH_HD int gfinal(nh_i64 F, nh_i64 gclip) { return (int)clip_(rsh(F, NH_GF_), -gclip, gclip); }
/* digest term of gradient entry idx. */
NH_HD unsigned dig_term(int g, unsigned idx) { return (unsigned)(g + 32768) ^ (idx * 0x9E3779B1u); }
/* GEXP calibration value of a nonzero asum result (V, E): E + bitlen(|V| - 1). */
NH_HD int cal_val(nh_i64 V, int E) { return E + bl64((nh_u64)(iabs_(V) - 1)); }

/* ---- multiply-high rounding. One wide multiply-add takes the high word of a b + {hi:lo}: with b a power of two and
 * lo the rounding constant, a rounding right shift (floor(x / 2^s + 1/2)) by any per-entry amount is one instruction,
 * whose addend {hi:lo} is the same register pair for every entry. The shifts below clamp: an amount of 32 or more
 * (taken as unsigned, so also a negative one) gives 0, or the sign for the arithmetic shift, as the PTX shifts do. */
NH_HD unsigned nh_srl(unsigned x, int s) {
#if defined(__CUDA_ARCH__)
    unsigned r;
    asm("shr.u32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(s));
    return r;
#else
    return (unsigned)s > 31u ? 0u : x >> s;
#endif
}
NH_HD int nh_sra(int x, int s) {
#if defined(__CUDA_ARCH__)
    int r;
    asm("shr.s32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(s));
    return r;
#else
    return x >> ((unsigned)s > 31u ? 31 : s);
#endif
}
/* high word of a b + 2^32 hi + lo (signed product; the sum fits 64 bits in every use) */
NH_HD int nh_madhi(int a, int b, int hi, unsigned lo) {
    const nh_i64 c = (nh_i64)(((nh_u64)(unsigned)hi << 32) | lo);
#if defined(__CUDA_ARCH__)
    nh_i64 r;
    asm("mad.wide.s32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c));
    return (int)(r >> 32);
#else
    return (int)(((nh_i64)a * b + c) >> 32);
#endif
}
NH_HD nh_u64 nh_umad64(unsigned a, unsigned b, nh_u64 c) {
#if defined(__CUDA_ARCH__)
    nh_u64 r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c));
    return r;
#else
    return (nh_u64)a * b + c;
#endif
}
NH_HD unsigned nh_umadhi(unsigned a, unsigned b, unsigned hi, unsigned lo) {
    return (unsigned)(nh_umad64(a, b, ((nh_u64)hi << 32) | lo) >> 32);
}
NH_HD int nh_mulhi(int a, int b) {
#if defined(__CUDA_ARCH__)
    return __mulhi(a, b);
#else
    return (int)(((nh_i64)a * b) >> 32);
#endif
}

/* ---- 32-bit forms of the helpers above for the GEMM epilogues' fast paths (each equal to its 64-bit form on the
 * stated domain; unit-tested against it) */
/* rsh of an int32 by s >= 0: (x >> s) plus bit s-1, with both shift counts clamped at 31 (for s >= 32 the sum is
 * 0 + 0 or -1 + 1 = 0, as rsh gives for |x| < 2^31) */
NH_HD int rsh32(int x, int s) {
    if (s <= 0) return x;
    const int a = s < 31 ? s : 31, b = s - 1 < 31 ? s - 1 : 31;
    return (x >> a) + ((x >> b) & 1);
}
/* shf of an int32: rsh32 for s >= 0, an exact left shift for s < 0 (the caller bounds |x| 2^-s < 2^31) */
NH_HD int shf32(int x, int s) { return s >= 0 ? rsh32(x, s) : (int)((unsigned)x << (-s)); }
/* iexp_np(-nx) for nx >= 0 (nx clamped at 40 2^16): z = floor(nx / LN2) <= 57, pb = p + B_E in (B_E - LN2, B_E],
 * w = A_E pb < 2^31; L = rsh(w pb, 32) + C_E is one wide multiply-add (the rounding bit 2^31 and C_E in its addend);
 * L < 2^17 and rsh(L, z) = floor(2L 2^(31-z) / 2^32 + 1/2) is another (the multiplier is 0 from z = 32 on, and so is
 * the result) */
NH_HD int iexp_nx(unsigned nx) {
    nx = nx < 40u * 65536u ? nx : 40u * 65536u;
    const unsigned z = nx / (unsigned)LN2_Q16, pb = (unsigned)B_E - nx + z * (unsigned)LN2_Q16;
    const unsigned L = nh_umadhi((unsigned)A_E * pb, pb, (unsigned)C_E, 0x80000000u);
    return (int)nh_umadhi(2 * L, nh_srl(0x80000000u, (int)z), 0, 0x80000000u);
}
/* rdiv_(ex 2^24, Z) for 0 <= ex < 2^17 and 2^16 <= Z < 2^38 with inv = nh_rinv80(Z) = min(ceil(2^80 / Z), 2^64 - 1):
 * the value is floor((2^8 ex inv + 2^63) / 2^64), two 32 x 32-bit multiply-adds. The error of 2^8 ex inv / 2^64
 * against y = ex 2^24 / Z is in [0, 2^25 / 2^64) = [0, 2^-39), and y + 1/2 lies at least 1 / (2 Z) > 2^-39 below the
 * next integer, so the floor is exact. Z = 2^16 is the one clamped inverse: y = 2^8 ex is an integer and the error is
 * in (-2^-39, 0], which the 1/2 absorbs. inv = 0 gives 0 (rows outside the loss). */
NH_HD nh_u64 nh_rinv80(nh_i64 Z) {
    const nh_u64 z = (nh_u64)Z, q = ((nh_u64)1 << 63) / z, r = (((nh_u64)1 << 63) - q * z) << 17; /* r < 2^55 */
    const nh_u64 t = r / z, up = t * z != r;
    return z <= 65536 ? ~(nh_u64)0 : (q << 17) + t + up;
}
NH_HD int rdiv80(unsigned ex, nh_u64 inv) {
    const unsigned a = ex << 8;
    const nh_u64 lo = nh_umad64(a, (unsigned)inv, (nh_u64)1 << 63);
    return (int)(nh_umad64(a, (unsigned)(inv >> 32), lo >> 32) >> 32);
}
/* req_cand(s, e, Q8, 7) - e for 0 < s < 2^31 */
NH_HD int reqc8(int s) {
    int c = bl64((nh_u64)(unsigned)s) - 7;
    if (c > 0 && (s >> c) + ((s >> (c - 1)) & 1) > 127) c++;
    return c;
}
/* gfinal(gterm(C, e, gexp), gclip) of one int32 term, with j = e + gexp and 0 <= gclip < 2^31: k = j + GF is the
 * term's left shift. j >= 0: the term C 2^k (or its GLIM saturation) gives clip(C 2^j) (GLIM >> GF = 2^31 > gclip, so
 * saturation cannot change the clipped value); 0 <= k < GF: the term is exact and rsh(C 2^k, GF) = rsh(C, GF - k);
 * k < 0: two roundings, rsh(rsh(C, -k), GF). */
NH_HD int gfin32(int C, int j, int gclip) {
    if (j >= 0) {
        if (j >= 31) return C > 0 ? gclip : (C < 0 ? -gclip : 0);
        const int lim = gclip >> j;
        return C > lim ? gclip : (C < -lim ? -gclip : (int)((unsigned)C << j));
    }
    const int k = j + NH_GF_;
    const int v = k >= 0 ? rsh32(C, NH_GF_ - k) : rsh32(rsh32(C, -k), NH_GF_);
    return v > gclip ? gclip : (v < -gclip ? -gclip : v);
}

/* rdiv_(a, b) for |a| < 2^63 and b > 0 with inv = nh_rinv(b) (both signs): for a < 0, -a = q b + r (rdiv_inv's
 * quotient and one correction), so floor(a / b) = -q with remainder 0 when r = 0, else -q - 1 with remainder b - r;
 * then the rounding bit */
NH_HD nh_i64 rdiv_s(nh_i64 a, nh_i64 b, nh_u64 inv) {
    if (a >= 0) return rdiv_inv(a, b, inv);
    nh_u64 n = (nh_u64)0 - (nh_u64)a, q = nh_mulhi64(n, inv), r = n - q * (nh_u64)b;
    if (r >= (nh_u64)b) {
        q++;
        r -= (nh_u64)b;
    }
    if (!r) return -(nh_i64)q;
    const nh_u64 rf = (nh_u64)b - r;
    return -(nh_i64)q - 1 + (rf >= (nh_u64)b - rf ? 1 : 0);
}

/* An entry (v, e) cut to the bits a later Q8 requantization can see, packed in one int32. With b = bitlen(|v|) and
 * p = b - 9 > 0, v' = v >> p (floor), e' = e + p: |v'| < 2^9, and for every shift s >= b - 7 (every req exponent of
 * a block containing the entry is at least its own candidate, e + b - 7) rsh(v, s) = (v >> s) + bit s-1 of v =
 * rsh(v', s - p), since s - 1 > p and floor shifts compose (the candidates are taken from (v, e): for a negative v,
 * |v'| may have one bit more). For b <= 9 nothing is cut. Packed as e' 2^10 + (v' mod 2^10), v' in [-2^9, 2^9); 0
 * for a zero entry (never the packing of a nonzero one, whose v' is nonzero). */
NH_HD int cut_pack(nh_i64 v, int e) {
    if (!v) return 0;
    const int p = bl64((nh_u64)iabs_(v)) - 9;
    if (p > 0) {
        v >>= p;
        e += p;
    }
    return (int)((unsigned)e << 10) | ((int)v & 1023);
}
NH_HD int cut_v(int pk) { return (int)((unsigned)pk << 22) >> 22; }
NH_HD int cut_e(int pk) { return pk >> 10; }

/* ---- fused forms for the linear-layer epilogues (each equal to the composition of the helpers above that it names;
 * unit-tested against it) */
/* bitlen of a 32-bit magnitude */
NH_HD int bl32(unsigned v) {
#if defined(__CUDA_ARCH__)
    return 32 - __clz((int)v);
#elif defined(__GNUC__) || defined(__clang__)
    return v ? 32 - __builtin_clz(v) : 0;
#else
    return bl64(v);
#endif
}
NH_HD unsigned uabs32(int v) { return v < 0 ? 0u - (unsigned)v : (unsigned)v; }
/* rsh of an i64 by 1 <= s <= 63 */
NH_HD nh_i64 rsh64p(nh_i64 x, int s) { return (x >> s) + ((x >> (s - 1)) & 1); }
/* asum2(C, C ? X : 0, b, -16, ...) of an int32 csum value C at exponent X and an int16 bias b at -16: with
 * M = max(X + bitlen|C|, -16 + bitlen|b|) over the nonzero terms and E = M - 46, each term is shifted by its exponent
 * minus E: a left shift (the result below 2^46) or a right shift of an int32 (rsh32: 0 from 32 on). (0, 0) when both
 * terms are 0. */
NH_HD void asum_cb(int C, int X, int b, nh_i64 *ov, int *oe) {
    if (!C && !b) {
        *ov = 0;
        *oe = 0;
        return;
    }
    const int mc = C ? X + bl32(uabs32(C)) : -2147483647 - 1, mb = b ? -16 + bl32(uabs32(b)) : -2147483647 - 1;
    const int E = (mc > mb ? mc : mb) - 46, sc = E - X, sb = E + 16;
    nh_i64 s = 0;
    if (C) s += sc > 0 ? (nh_i64)rsh32(C, sc) : (nh_i64)((nh_u64)(nh_i64)C << (-sc));
    if (b) s += sb > 0 ? (nh_i64)rsh32(b, sb) : (nh_i64)((nh_u64)(nh_i64)b << (-sb));
    *ov = s;
    *oe = E;
}
/* gelu_in(u, ue, &x, &E) (req({u}, Q30)): x = shf(u, bitlen|u| - 30), one step further when the rounding reaches 2^30;
 * returns x, |x| <= Q30 */
NH_HD int req30(nh_i64 u, int ue, int *E) {
    if (!u) {
        *E = 0;
        return 0;
    }
    const int s = bl64((nh_u64)(u < 0 ? -u : u)) - 30;
    nh_i64 x = s > 0 ? rsh64p(u, s) : (nh_i64)((nh_u64)u << (-s));
    int c = ue + s;
    if (x > Q30 || x < -Q30) { /* only after rounding up to 2^30 (s >= 1) */
        x = rsh64p(u, s + 1);
        c++;
    }
    *E = c;
    return (int)x;
}
/* gelu_parts of a req30 output x (|x| <= Q30) at E: uu = sats(|x| S2_G, -E, B_G) (|x| S2_G < 2^46), ww = uu - B_G,
 * L = sign(x) (rsh(A_G ww^2, 32) + 65536) (A_G ww^2 in (-2^49, 0]) */
NH_HD int gelu_uu30(int x, int E) {
    const nh_u64 a = (nh_u64)uabs32(x) * (nh_u64)S2_G;
    if (!a) return 0;
    if (E <= 0) {
        const int s = -E;
        const nh_u64 r = s == 0 ? a : (s >= 48 ? 0 : (a >> s) + ((a >> (s - 1)) & 1));
        return r > (nh_u64)B_G ? B_G : (int)r;
    }
    if (E >= 17) return B_G;                                   /* B_G >> E = 0 < a */
    return a > (nh_u64)(B_G >> E) ? B_G : (int)(a << E);
}
NH_HD int gelu_L30(int x, int uu) {
    const int ww = uu - B_G;
    const nh_i64 t = (nh_i64)A_G * ((nh_i64)ww * ww);
    const int La = (int)rsh64p(t, 32) + 65536;
    return x > 0 ? La : (x < 0 ? -La : 0);
}
/* gelu_fwd(u, ue, &v, &e) after (x, E) = req30(u, ue): v = x (65536 + L), e = E - 17 (0 when v = 0) */
NH_HD void gelu_fwd30(int x, int E, nh_i64 *v, int *e) {
    const int L = gelu_L30(x, gelu_uu30(x, E));
    *v = (nh_i64)x * (65536 + L);
    *e = *v ? E - 17 : 0;
}
/* gelu_D(x, E) of a req30 output: rsh(65536 + L, 1) + rsh(rsh(rsh(xq Lp, 16) S2_G, 16), 1) with Lp = rsh(2 A_G ww, 16)
 * when uu < B_G (else 0, and the second term is 0). uu < B_G means |x| S2_G 2^E < B_G + 1/2, so |x 2^(E+16)| < 2^18:
 * xq = sats(x, -(E + 16), 2^40) is then the exact or rounded shift with no saturation, and every product below fits
 * one 64-bit multiply (|xq Lp| < 2^35, |p1 S2_G| < 2^35). */
NH_HD nh_i64 gelu_D30(int x, int E) {
    const int uu = gelu_uu30(x, E), L = gelu_L30(x, uu);
    const int d0 = rsh32(65536 + L, 1);
    if (uu >= B_G) return d0;
    const int Lp = (int)rsh64p((nh_i64)2 * A_G * (uu - B_G), 16);
    const int k = E + 16;
    const nh_i64 xq = k >= 0 ? (nh_i64)((nh_u64)(nh_i64)x << k) : (nh_i64)rsh32(x, -k);
    const nh_i64 p1 = rsh64p(xq * Lp, 16), p2 = rsh64p(p1 * S2_G, 16);
    return d0 + rsh64p(p2, 1);
}
/* req_cand(v, e, Q8, 7) (cand) and cut_pack(v, e) (returned) of a nonzero entry, one bitlength */
NH_HD int req8_cut(nh_i64 v, int e, int *cand) {
    const int b = bl64((nh_u64)(v < 0 ? -v : v)), s = b - 7;
    int c = e + s;
    if (s > 0) {
        const nh_i64 q = rsh64p(v, s);
        if (q > 127 || q < -127) c++;
    }
    *cand = c;
    const int p = b - 9;
    const nh_i64 vv = p > 0 ? v >> p : v;
    return (int)((unsigned)(p > 0 ? e + p : e) << 10) | ((int)vv & 1023);
}
/* req_cand(v, e, Q, bq) of a nonzero int32 entry */
NH_HD int req_cand32(int v, int e, int Q, int bq) {
    const int s = bl32(uabs32(v)) - bq;
    const int q = s > 0 ? rsh32(v, s) : (int)((unsigned)v << (-s));
    return e + s + (q > Q || q < -Q ? 1 : 0);
}

/* ---- one-instruction rounding shifts of the epilogues, with exponents X = a + b split into a row value (prepared
 * once per row) and a column value */
/* gfin32(C, j, gclip) + 2^15 for j = e + gexp <= -2 (every |C| < 2^31), given m = 2^(32+j) (0 for j < -32). The two
 * roundings rsh(rsh(C, s - 16), 16), s = -j > 16, compose: floor((C + 2^(s-17) + 2^(s-1)) / 2^s); times 2^(32-s) the
 * addend is 2^31 + 2^15 for every s, and for s <= 16 (one rounding, addend 2^31) C 2^(32-s) is a multiple of 2^16, so
 * the extra 2^15 changes nothing. The digest adds 2^15 to the entry: it is the addend's high word. lo, hi: the clip
 * bounds 2^15 -+ gclip. */
NH_HD int gfin_hi(int C, int m, int lo, int hi) {
    const int v = nh_madhi(C, m, 32768, 0x80008000u);
    return v < lo ? lo : (v > hi ? hi : v);
}
/* m of gfin_hi from t = -2 - j >= 0, in two steps (row part, then column part): shifts of 2^30 compose */
#define NH_GFIN_M0 (1u << 30)
/* shift(C, -j) for j <= cap with |C| 2^(cap+1) < 2^31, given Cs = -C 2^(cap+1) and m = -2^31 >> (cap - j) (arithmetic,
 * clamped at -1): floor(C 2^j + 1/2) */
NH_HD int shf_hi(int Cs, int m) { return nh_madhi(Cs, m, 0, 0x80000000u); }
/* shf32(s, c) for 0 <= s < 2^25 and the exponent c = reqc8 of a block maximum, -6 <= c <= 25, with m = 2^(25-c):
 * floor(s 2^-c + 1/2) */
NH_HD unsigned q8_mul(int c) { return nh_srl(1u << 31, c + 6); }
NH_HD int q8_hi(int s, unsigned m) { return (int)nh_umadhi((unsigned)s << 7, m, 0, 0x80000000u); }
/* shf32(cut_v(pk), E - cut_e(pk)) (0 for pk = 0) for a block exponent E at or above the entry's own req exponent: the
 * shift s = E - cut_e is at least -6; v 2^22 (the packed word shifted up) times 2^(10-s), 0 from s = 11 on, where
 * |v| <= 2^9 rounds to 0 */
NH_HD int cut_q(int pk, int E) {
    return nh_madhi((int)((unsigned)pk << 22), (int)nh_srl(1u << 16, (int)((unsigned)E + 6u - (unsigned)(pk >> 10))), 0, 0x80000000u);
}

/* ---- the fc1 output u = asum(C 2^X, b 2^-16) as one int32 on a common grid 2^g0, -30 <= g0 <= -16 (g0 <= X; the
 * caller bounds |u| < 2^30). asum, req(., Q30) and the GELU of the general path depend only on the value of u while no
 * bit is lost, and none is: asum's shift exponent is at least 16 below the grid, and normalizing to 30 bits is a left
 * shift. */
/* the number of redundant sign bits of w (the left shift that brings it to 31 magnitude bits), w not 0 or -1 */
NH_HD int nh_nsb(int w) {
#if defined(__CUDA_ARCH__)
    int r;
    asm("bfind.shiftamt.s32 %0, %1;" : "=r"(r) : "r"(w));
    return r - 1;
#else
    const unsigned v = (unsigned)(w ^ (w >> 31));
    return v ? 31 - bl32(v) : 0;
#endif
}
/* h = 65536 - La of gelu_parts (La = rsh(A_G ww^2, 32) + 65536), ww = B_G - uu, with uu = min(rsh(|u| S2_G 2^g0), B_G)
 * from S = S2_G 2^(32+g0) (< 2^32); rsh(-y, 32) = -floor((y + 2^31 - 1) / 2^32) */
NH_HD unsigned gelu_h(int u, unsigned S, unsigned *ww) {
    const unsigned uu = nh_umadhi(uabs32(u), S, 0, 0x80000000u), w = (unsigned)B_G - (uu < (unsigned)B_G ? uu : (unsigned)B_G);
    *ww = w;
    return nh_umadhi((unsigned)(-A_G) * w, w, 0, 0x7fffffffu);
}
/* 65536 + L: the forward entry is (u F, g0 - 17) */
NH_HD int gelu_F(int u, unsigned S) {
    unsigned w;
    const int h = (int)gelu_h(u, S, &w);
    return u > 0 ? 131072 - h : h;
}
/* gelu_D of the same input; k0 = -16 - g0 in [0, 14]. |D| < 2^18. With uu = B_G, Lp = 0 and the second part is 0. */
NH_HD int gelu_Dg(int u, unsigned S, int k0) {
    unsigned w;
    const int h = (int)gelu_h(u, S, &w), F = u > 0 ? 131072 - h : (u < 0 ? h : 65536);
    const int Lp = (int)(((unsigned)(-A_G) * w + 16384u) >> 15); /* rsh(2 A_G (uu - B_G), 16) */
    const int xq = (u + ((1 << k0) >> 1)) >> k0;                /* |xq| <= 2^18 when Lp > 0 */
    const int p1 = (int)(((nh_i64)xq * Lp + 32768) >> 16);
    return ((F + 1) >> 1) + (int)(((nh_i64)p1 * S2_G + 98304) >> 17); /* rsh(rsh(., 16), 1) in one rounding */
}
/* The entry a b 2^e in cut form (a value equal to cut_pack's for every later requantization) and its req candidate
 * for Q8; |a| < 2^31, bs = b 2^sh with sh >= 12 and |bs| <= 2^30. a is normalized to 31 bits, so the high word w of
 * the product has at least 10 bits unless the entry is zero, and holds the floor of its top bits; v is its top 9
 * (or -2^9), and the candidate is one higher when rsh(v, 2) leaves [-127, 127]. Returns 0 and INT_MIN for a zero entry. */
NH_HD int cut_prod(int a, int bs, int sh, int e, int *cand) {
    const int n1 = 31 - bl32(uabs32(a) | 1u), w = nh_mulhi((int)((unsigned)a << n1), bs), n2 = nh_nsb(w);
    const int v = (int)((unsigned)w << (n2 & 31)) >> 22, ep = e + 54 - sh - n1 - n2;
    *cand = w ? ep + 2 + ((unsigned)(v + 510) > 1019u ? 1 : 0) : -2147483647 - 1;
    return w ? (int)((unsigned)ep << 10) | (v & 1023) : 0;
}

#endif
