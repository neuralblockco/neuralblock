/* Kernels of a NeuralHash v1.1 attempt other than the product main loops: row kernels (LayerNorm, the head's
 * log-sum-exp combine, row-block requantizations), column-block requantizations, dropout, embedding, gradient
 * finalization and digest, and the fused epilogues of the GEMM engine (nbg_gemm.cuh). Each mirrors one step of
 * pow/ref/neuralhash.c with the per-entry helpers of nh_scalar.h. */
#pragma once

/* ------------------------------------------------------------------ warp reductions over lane arrays */
NB_D int w_maxi(const int *v) {
#ifdef __CUDACC__
    int x = v[0];
    for (int o = 16; o; o >>= 1) x = imax(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
#else
    int x = v[0];
    for (int l = 1; l < 32; l++) x = imax(x, v[l]);
    return x;
#endif
}
NB_D i64 w_maxl(const i64 *v) {
#ifdef __CUDACC__
    i64 x = v[0];
    for (int o = 16; o; o >>= 1) {
        i64 y = __shfl_xor_sync(0xffffffffu, x, o);
        x = y > x ? y : x;
    }
    return x;
#else
    i64 x = v[0];
    for (int l = 1; l < 32; l++) x = v[l] > x ? v[l] : x;
    return x;
#endif
}
NB_D i64 w_suml(const i64 *v) {
#ifdef __CUDACC__
    i64 x = v[0];
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
#else
    i64 x = 0;
    for (int l = 0; l < 32; l++) x += v[l];
    return x;
#endif
}

/* ------------------------------------------------------------------ ChaCha8 (pow/ref/chacha8.c layout, zero IV) */
NB_D u32 rotl32_(u32 v, int n) { return (v << n) | (v >> (32 - n)); }
#define NB_QR(a, b, c, d)            \
    x[a] += x[b];                    \
    x[d] = rotl32_(x[d] ^ x[a], 16); \
    x[c] += x[d];                    \
    x[b] = rotl32_(x[b] ^ x[c], 12); \
    x[a] += x[b];                    \
    x[d] = rotl32_(x[d] ^ x[a], 8);  \
    x[c] += x[d];                    \
    x[b] = rotl32_(x[b] ^ x[c], 7);
NB_D void cc8_block(const u32 *key, u64 counter, u32 *out) {
    u32 s[16], x[16];
    s[0] = 0x61707865u;
    s[1] = 0x3320646eu;
    s[2] = 0x79622d32u;
    s[3] = 0x6b206574u;
    for (int i = 0; i < 8; i++) s[4 + i] = key[i];
    s[12] = (u32)counter;
    s[13] = (u32)(counter >> 32);
    s[14] = 0;
    s[15] = 0;
    for (int i = 0; i < 16; i++) x[i] = s[i];
    for (int r = 0; r < 4; r++) {
        NB_QR(0, 4, 8, 12) NB_QR(1, 5, 9, 13) NB_QR(2, 6, 10, 14) NB_QR(3, 7, 11, 15)
        NB_QR(0, 5, 10, 15) NB_QR(1, 6, 11, 12) NB_QR(2, 7, 8, 13) NB_QR(3, 4, 9, 14)
    }
    for (int i = 0; i < 16; i++) out[i] = x[i] + s[i];
}

/* ------------------------------------------------------------------ gradient accumulation
 * A column accumulator for gradient entries made of many per-token terms (biases, LayerNorm parameters):
 *   mode 0: F += gterm(v, e)                       (the gfin sum on the fixed grid)
 *   mode 1: M = max(e + bitlen |v|)                (GEXP calibration, pass 1: the asum exponent)
 *   mode 2: S += shift(v, M - 46 - e)              (GEXP calibration, pass 2: the asum value)
 * Every mode is order-independent (exact integer sums, maxima), so per-CTA partials and atomics are exact. */
struct GAcc {
    i64 *F;
    int *M;
    i64 *S;
    int mode, gexp;
};
NB_D i64 ga_val(const GAcc &g, int col, i64 v, int e) {
    if (!v) return g.mode == 1 ? (i64)INT_MIN : 0;
    if (g.mode == 0) return gterm(v, e, g.gexp);
    if (g.mode == 1) return (i64)(e + bl64((u64)iabs_(v)));
    return shf(v, g.M[col] - 46 - e);
}
NB_D i64 ga_red(int mode, i64 a, i64 b) { return mode == 1 ? (a > b ? a : b) : a + b; }
NB_D i64 ga_zero(int mode) { return mode == 1 ? (i64)INT_MIN : 0; }
NB_D void ga_put(const GAcc &g, int col, i64 x) {
    if (g.mode == 0) {
        if (x) at_addl(&g.F[col], x);
    } else if (g.mode == 1) {
        if (x != (i64)INT_MIN) at_maxi(&g.M[col], (int)x);
    } else if (x) {
        at_addl(&g.S[col], x);
    }
}

/* Gradient output of one tensor for one attempt: digest base index, optional clipped-gradient store, calibration. */
struct GOut {
    int *G;      /* [K][N] clipped gradients, or NULL */
    u32 *dig;    /* [8] digest lanes of the attempt */
    int *cal;    /* calibration maximum of the tensor, or NULL */
    u32 base;    /* digest index of entry 0 */
    int gexp, mode; /* mode as GAcc (0 normal; 1 calibration pass 1; 2 calibration pass 2: matrices do nothing) */
    i64 gclip;
    void *S;        /* [K][N] running sum of the workspace (nbg_sum_*), i32 or i64 (s64), or NULL */
    int s64, sgn;   /* its width and the sign the batch's gradients are added with (+1 or -1) */
};
/* entry i of a running sum += sgn g, every attempt of the batch into the same sum: exact integer atomics, so any
 * order gives the same bits (the i32 form only while the workspace's bound keeps every partial sum below 2^31) */
NB_D void gsum(void *S, int s64, int sgn, i64 i, int g) {
    if (!S || !g) return;
    if (s64)
        at_addl((i64 *)S + i, (i64)(sgn * g));
    else
        at_addi((int *)S + i, sgn * g);
}
NB_D int gclipv(i64 gclip) {
#ifdef NBG_NEGATIVE_CONTROL /* test build only: a wrong clip that the self-test must catch */
    return (int)gclip - 1;
#else
    return (int)gclip;
#endif
}

/* ------------------------------------------------------------------ embedding (site 0)
 * h = clip(term_0(W_emb[tok_t][c]), +-RMAX) per entry, with the hmax / rsat / tsat statistics reduced per warp
 * before one atomic each (max and sums: order-free). Grid (ceil(Td / 2048), 1, B); a thread takes 8 entries 256 apart. */
struct KEmb {
    const int16_t *we;
    const int *tokz; /* [B][T + 1] */
    const u32 *keepw; i64 kzs;
    int *h;
    i64 *hmax, *rsat, *tsat;
    int T, d, ee, EH, ks, kh;
    i64 Td;
    NB_HDM void operator()(int bx, int, int z) const {
        WLOOP(8, w) {
            i64 pm[NL], pr[NL], pt[NL];
            LLOOP(l) {
                i64 hm = 0, rs = 0, ts = 0;
                NB_UNROLL for (int k = 0; k < 8; k++) {
                    const i64 e = (i64)bx * 2048 + k * 256 + w * 32 + l;
                    if (e >= Td) continue;
                    const int t = (int)(e / d), cc = (int)(e % d);
                    const int kp = (keepw[z * kzs + (e >> 5)] >> (e & 31)) & 1;
                    const i64 r = rterm(we[(i64)tokz[(i64)z * (T + 1) + t] * d + cc], ee, kp, EH, ks, kh);
                    const i64 a = iabs_(r);
                    ts += a == NH_RTERM_;
                    hm = a > hm ? a : hm;
                    rs += a > NH_RMAX_;
                    h[(i64)z * Td + e] = (int)clip_(r, -NH_RMAX_, NH_RMAX_);
                }
                pm[LI] = hm;
                pr[LI] = rs;
                pt[LI] = ts;
            }
            const i64 hm = w_maxl(pm), rs = w_suml(pr), ts = w_suml(pt);
            LLOOP(l) if (l == 0) {
                if (ts) at_addl(&tsat[z], ts);
                if (hm) at_maxl(&hmax[z], hm);
                if (rs) at_addl(&rsat[z], rs);
            }
        }
    }
};

/* ------------------------------------------------------------------ setup: tokens, mask bits, sorted positions */
struct KSort {
    const int *tokz; /* [B][T + 1] */
    const unsigned char *inb; /* [B][T] */
    int *tsorted, *ysorted;   /* [B][T] */
    int T;
    NB_HDM void operator()(int, int, int z) const {
        NB_SMEM int key[8192];
        const int T = this->T;
        for (int pass = 0; pass < 2; pass++) {
            TLOOP(256, tid) for (int i = tid; i < T; i += 256) {
                if (pass == 0)
                    key[i] = (tokz[(i64)z * (T + 1) + i] << 14) | i;
                else
                    key[i] = inb[(i64)z * T + i] ? ((tokz[(i64)z * (T + 1) + i + 1] << 14) | i) : INT_MAX;
            }
            SYNC();
            for (int k = 2; k <= T; k <<= 1)
                for (int j = k >> 1; j > 0; j >>= 1) {
                    TLOOP(256, tid) for (int i = tid; i < T; i += 256) {
                        int ixj = i ^ j;
                        if (ixj > i) {
                            int up = (i & k) == 0, a = key[i], b = key[ixj];
                            if ((a > b) == up) {
                                key[i] = b;
                                key[ixj] = a;
                            }
                        }
                    }
                    SYNC();
                }
            TLOOP(256, tid) for (int i = tid; i < T; i += 256)(pass ? ysorted : tsorted)[(i64)z * T + i] = key[i];
            SYNC();
        }
    }
};

/* ------------------------------------------------------------------ LayerNorm forward
 * Input: the residual row h (int32, exponent EH) -> req(., Q16) -> x; mu, sigma, xh; up to two outputs (LN1, LN2
 * share x, mu, sigma and xh) as Q8 rows. Saves xh (int32), sigma and the input exponent for the backward pass.
 * A CTA takes 8 rows, all 256 threads on one row at a time, thread tid holding entries c = tid + 256 k (k < LN_EPT,
 * d <= 256 LN_EPT) in registers: x (|x| <= Q16), xh, and each output's cut form (cut_pack: exact for the row's Q8
 * requantization, which is at or above every entry's candidate); row statistics by warp shuffles plus one exchange
 * of 8 warp values. */
#ifndef LN_EPT
#define LN_EPT 8
#endif
struct KLnF {
    const int *h;
    int EH, T, d, nrows, nout;
    const int16_t *g0, *b0, *g1, *b1;
    int8_t *o0, *o1;
    int *E0, *E1;
    int *xh, *sig, *Ex;
    NB_HDM void operator()(int bx, int, int) const {
        NB_SMEM int sWi[8][2];
        NB_SMEM i64 sWl[8];
        int xv[WD(8)][NL][LN_EPT], pk[WD(8)][NL][2][LN_EPT];
        for (int i = 0; i < 8; i++) {
            const i64 row = (i64)bx * 8 + i;
            if (row >= nrows) break; /* uniform per CTA */
            const int *hr = h + row * d;
            /* 1. the Q16 exponent */
            WLOOP(8, w) {
                int pm[NL];
                LLOOP(l) {
                    int m = INT_MIN;
                    NB_UNROLL for (int k = 0; k < LN_EPT; k++) {
                        const int c = w * 32 + l + 256 * k;
                        if (c < d && hr[c]) m = imax(m, req_cand32(hr[c], EH, (int)Q16, 15));
                    }
                    pm[LI] = m;
                }
                const int mm = w_maxi(pm);
                LLOOP(l) if (l == 0) sWi[w][0] = mm;
            }
            SYNC();
            int E = INT_MIN;
            for (int w = 0; w < 8; w++) E = imax(E, sWi[w][0]);
            if (E == INT_MIN) E = 0;
            /* 2. x and the mean */
            WLOOP(8, w) {
                i64 ps[NL];
                LLOOP(l) {
                    i64 s = 0;
                    NB_UNROLL for (int k = 0; k < LN_EPT; k++) {
                        const int c = w * 32 + l + 256 * k;
                        const int x = c < d ? (int)shf(hr[c], E - EH) : 0;
                        xv[WI][LI][k] = x;
                        s += x;
                    }
                    ps[LI] = s;
                }
                const i64 sw = w_suml(ps);
                LLOOP(l) if (l == 0) sWl[w] = sw;
            }
            SYNC();
            i64 su = 0;
            for (int w = 0; w < 8; w++) su += sWl[w];
            const i64 mu = rdiv_(su, d);
            SYNC(); /* sWl is reused */
            /* 3. the variance */
            WLOOP(8, w) {
                i64 ps[NL];
                LLOOP(l) {
                    i64 s = 0;
                    NB_UNROLL for (int k = 0; k < LN_EPT; k++) {
                        const int c = w * 32 + l + 256 * k;
                        if (c < d) {
                            const i64 x = xv[WI][LI][k] - mu;
                            s += x * x;
                        }
                    }
                    ps[LI] = s;
                }
                const i64 sw = w_suml(ps);
                LLOOP(l) if (l == 0) sWl[w] = sw;
            }
            SYNC();
            i64 sv = 0;
            for (int w = 0; w < 8; w++) sv += sWl[w];
            i64 sg = isqrt_(nh_fdiv(sv, d));
            if (sg < 1) sg = 1;
            const u64 inv = nh_rinv(sg); /* the per-entry divisions by sigma: rdiv_s */
            /* 4. xh, the outputs (cut forms) and their Q8 exponents */
            WLOOP(8, w) {
                int pm[2][NL];
                LLOOP(l) {
                    int m0 = INT_MIN, m1 = INT_MIN;
                    NB_UNROLL for (int k = 0; k < LN_EPT; k++) {
                        const int c = w * 32 + l + 256 * k;
                        pk[WI][LI][0][k] = pk[WI][LI][1][k] = 0;
                        if (c >= d) continue;
                        const i64 xhv = rdiv_s((xv[WI][LI][k] - mu) * 4096, sg, inv);
                        xh[row * d + c] = (int)xhv;
                        i64 yv;
                        int ye;
                        int cq = 0;
                        asum2(xhv * g0[c], -25, b0[c], -16, &yv, &ye);
                        pk[WI][LI][0][k] = yv ? req8_cut(yv, ye, &cq) : 0;
                        if (yv) m0 = imax(m0, cq);
                        if (nout > 1) {
                            asum2(xhv * g1[c], -25, b1[c], -16, &yv, &ye);
                            pk[WI][LI][1][k] = yv ? req8_cut(yv, ye, &cq) : 0;
                            if (yv) m1 = imax(m1, cq);
                        }
                    }
                    pm[0][LI] = m0;
                    pm[1][LI] = m1;
                }
                const int a0 = w_maxi(pm[0]), a1 = w_maxi(pm[1]);
                LLOOP(l) if (l == 0) {
                    sWi[w][0] = a0;
                    sWi[w][1] = a1;
                }
            }
            SYNC();
            int Eo0 = INT_MIN, Eo1 = INT_MIN;
            for (int w = 0; w < 8; w++) {
                Eo0 = imax(Eo0, sWi[w][0]);
                Eo1 = imax(Eo1, sWi[w][1]);
            }
            if (Eo0 == INT_MIN) Eo0 = 0;
            if (Eo1 == INT_MIN || nout < 2) Eo1 = 0;
            /* 5. the Q8 rows */
            WLOOP(8, w) LLOOP(l) {
                NB_UNROLL for (int k = 0; k < LN_EPT; k++) {
                    const int c = w * 32 + l + 256 * k;
                    if (c >= d) continue;
                    const int p0 = pk[WI][LI][0][k];
                    o0[row * d + c] = (int8_t)(p0 ? shf32(cut_v(p0), Eo0 - cut_e(p0)) : 0);
                    if (nout > 1) {
                        const int p1 = pk[WI][LI][1][k];
                        o1[row * d + c] = (int8_t)(p1 ? shf32(cut_v(p1), Eo1 - cut_e(p1)) : 0);
                    }
                }
                if (w == 0 && l == 0) {
                    E0[row] = Eo0;
                    if (nout > 1) E1[row] = Eo1;
                    sig[row] = (int)sg;
                    Ex[row] = E;
                }
            }
            SYNC(); /* the exchange buffers are reused by the next row */
        }
    }
};

/* A RAW csum result (int32 value, exponent rr[row] + cc(col) - Wd, cc the larger of two column tables when cc1 is
 * set), or a general entry array. */
struct RawE {
    const int *C;
    i64 czs;     /* batch stride of C */
    int ld;      /* row stride of C */
    const int *rr; /* [B][T] */
    i64 rzs;
    const int *cc0, *cc1; /* column exponents (shared by every attempt) */
    int Wd;
    NB_DM void get(int z, int t, int c, i64 &v, int &e) const {
        v = C[(i64)z * czs + (i64)t * ld + c];
        e = rr[(i64)z * rzs + t] + (cc1 ? imax(cc0[c], cc1[c]) : cc0[c]) - Wd;
    }
};

/* ------------------------------------------------------------------ LayerNorm backward of one LN on one row */
struct LnB {
    i64 m1, m2;
    int E16;
};
/* the per-row statistics of LN_bwd for entries src (row t) with weights g, saved xh */
template <class S> NB_D void lnb_stats(const S &src, int z, int t, int d, const int16_t *g, const int *xh, LnB *o, int (*pm)[NL], i64 (*ps)[NL]) {
    (void)pm;
    (void)ps;
    int pmax[NL];
    LLOOP(l) {
        int m = INT_MIN;
        for (int c = l; c < d; c += 32) {
            i64 v;
            int e;
            src.get(z, t, c, v, e);
            if (v) m = imax(m, req_cand(v, e, Q16, 15));
        }
        pmax[LI] = m;
    }
    int E16 = w_maxi(pmax);
    if (E16 == INT_MIN) E16 = 0;
    i64 s1[NL], s2[NL];
    LLOOP(l) {
        i64 a = 0, b = 0;
        for (int c = l; c < d; c += 32) {
            i64 v;
            int e;
            src.get(z, t, c, v, e);
            i64 dy = v ? shf(v, E16 - e) : 0, gg = dy * g[c];
            a += gg;
            b += gg * xh[c];
        }
        s1[LI] = a;
        s2[LI] = b;
    }
    o->E16 = E16;
    o->m1 = rdiv_(w_suml(s1), d);
    o->m2 = rdiv_(w_suml(s2), (i64)d * 4096);
}
/* dx_c (entry) and dy16_c for element c (inv = nh_rinv(sg)) */
template <class S>
NB_D void lnb_elem(const S &src, int z, int t, int c, const int16_t *g, const int *xh, i64 sg, u64 inv, int Ex,
                   const LnB &st, i64 *dxv, int *dxe, i64 *dy16) {
    i64 v;
    int e;
    src.get(z, t, c, v, e);
    i64 dy = v ? shf(v, st.E16 - e) : 0, gg = dy * g[c];
    i64 tt = gg - st.m1 - rsh((i64)xh[c] * st.m2, 12);
    *dxv = rdiv_s(tt * 4096, sg, inv);
    *dxe = *dxv ? st.E16 - 25 - Ex : 0;
    *dy16 = dy;
}
/* The LN parameter-gradient terms of one or two LNs for the LN_ROWS rows of a CTA (one attempt), with the threads
 * owning columns: each folds its columns' terms over the rows (exact: order-free sums or maxima) and puts them once.
 * dy16 = shf(v, E16 - e) of the source entry, weight term (dy16 xh, E16 - 12), bias term (dy16, E16). */
#define LN_ROWS 32
template <class S>
NB_D void lnb_cols(const S &src, int z, int t0, int d, const int *xh /* row t0 */, const int *sE16, const GAcc &gw,
                   const GAcc &gb) {
    TLOOP(256, tid) for (int c = tid; c < d; c += 256) {
        i64 aw = ga_zero(gw.mode), ab = ga_zero(gb.mode);
        const int zc = z * d + c;
        for (int i = 0; i < LN_ROWS; i++) {
            i64 v;
            int e;
            src.get(z, t0 + i, c, v, e);
            const int E16 = sE16[i];
            const i64 dy = v ? shf(v, E16 - e) : 0;
            aw = ga_red(gw.mode, aw, ga_val(gw, zc, dy * xh[(i64)i * d + c], E16 - 12));
            ab = ga_red(gb.mode, ab, ga_val(gb, zc, dy, E16));
        }
        ga_put(gw, zc, aw);
        ga_put(gb, zc, ab);
    }
}

/* Layer backward norms and residual: dx1 = LN1_bwd(da1), dx2 = LN2_bwd(da2),
 * dh <- req({asum(dh, dx1, dx2)}, Q30); parameter-gradient terms into four column accumulators. A CTA takes LN_ROWS
 * rows of one attempt: the warps do the rows (statistics, dh), then the threads fold the parameter terms per column
 * (lnb_cols: one atomic per column and CTA instead of one per entry). */
struct KLnB {
    RawE da1, da2;
    const int *xh, *sig, *Ex; /* [B][T][d], [B][T], [B][T] */
    const int16_t *g1, *g2;
    int *dh, *Edh; /* in place */
    int T, d, nrows;
    GAcc gw1, gb1, gw2, gb2;
    NB_HDM void operator()(int bx, int, int) const {
        NB_SMEM int sE[2][LN_ROWS];
        const i64 rb = (i64)bx * LN_ROWS;
        WLOOP(8, w) for (int i = w; i < LN_ROWS; i += 8) {
            const i64 row = rb + i;
            const int z = (int)(row / T), t = (int)(row % T);
            const int *xr = xh + row * d;
            const i64 sg = sig[row];
            const u64 inv = nh_rinv(sg);
            const int ex = Ex[row], Eold = Edh[row];
            LnB s1, s2;
            lnb_stats(da1, z, t, d, g1, xr, &s1, nullptr, nullptr);
            lnb_stats(da2, z, t, d, g2, xr, &s2, nullptr, nullptr);
            int pm[NL];
            LLOOP(l) {
                int m = INT_MIN;
                for (int c = l; c < d; c += 32) {
                    i64 x1, x2, dy, rv;
                    int e1, e2, re;
                    lnb_elem(da1, z, t, c, g1, xr, sg, inv, ex, s1, &x1, &e1, &dy);
                    lnb_elem(da2, z, t, c, g2, xr, sg, inv, ex, s2, &x2, &e2, &dy);
                    i64 tv[3] = {dh[row * d + c], x1, x2};
                    int te[3] = {Eold, e1, e2};
                    asum_n(tv, te, 3, &rv, &re);
                    if (rv) m = imax(m, req_cand(rv, re, Q30, 30));
                }
                pm[LI] = m;
            }
            int E = w_maxi(pm);
            if (E == INT_MIN) E = 0;
            LLOOP(l) {
                for (int c = l; c < d; c += 32) {
                    i64 x1, x2, d1, d2, rv;
                    int e1, e2, re;
                    lnb_elem(da1, z, t, c, g1, xr, sg, inv, ex, s1, &x1, &e1, &d1);
                    lnb_elem(da2, z, t, c, g2, xr, sg, inv, ex, s2, &x2, &e2, &d2);
                    i64 tv[3] = {dh[row * d + c], x1, x2};
                    int te[3] = {Eold, e1, e2};
                    asum_n(tv, te, 3, &rv, &re);
                    dh[row * d + c] = (int)(rv ? shf(rv, E - re) : 0);
                }
                if (l == 0) {
                    Edh[row] = E;
                    sE[0][i] = s1.E16;
                    sE[1][i] = s2.E16;
                }
            }
        }
        SYNC();
        const int z = (int)(rb / T), t0 = (int)(rb % T);
        lnb_cols(da1, z, t0, d, xh + rb * d, sE[0], gw1, gb1);
        lnb_cols(da2, z, t0, d, xh + rb * d, sE[1], gw2, gb2);
    }
};

/* Entries of the head's d_af: value dafv, exponent dafe */
struct EntE {
    const i64 *v;
    const int *e;
    i64 zs;
    int ld;
    NB_DM void get(int z, int t, int c, i64 &vv, int &ee) const {
        vv = v[(i64)z * zs + (i64)t * ld + c];
        ee = e[(i64)z * zs + (i64)t * ld + c];
    }
};
/* LNf backward and dh = req(LNf_bwd(d_af), Q30); LN_ROWS rows per CTA as KLnB. */
struct KLnFB {
    EntE src;
    const int *xh, *sig, *Ex;
    const int16_t *g;
    int *dh, *Edh;
    int T, d, nrows;
    GAcc gw, gb;
    NB_HDM void operator()(int bx, int, int) const {
        NB_SMEM int sE[LN_ROWS];
        const i64 rb = (i64)bx * LN_ROWS;
        WLOOP(8, w) for (int i = w; i < LN_ROWS; i += 8) {
            const i64 row = rb + i;
            const int z = (int)(row / T), t = (int)(row % T);
            const int *xr = xh + row * d;
            const i64 sg = sig[row];
            const u64 inv = nh_rinv(sg);
            const int ex = Ex[row];
            LnB s;
            lnb_stats(src, z, t, d, g, xr, &s, nullptr, nullptr);
            int pm[NL];
            LLOOP(l) {
                int m = INT_MIN;
                for (int c = l; c < d; c += 32) {
                    i64 x, dy;
                    int e;
                    lnb_elem(src, z, t, c, g, xr, sg, inv, ex, s, &x, &e, &dy);
                    if (x) m = imax(m, req_cand(x, e, Q30, 30));
                }
                pm[LI] = m;
            }
            int E = w_maxi(pm);
            if (E == INT_MIN) E = 0;
            LLOOP(l) {
                for (int c = l; c < d; c += 32) {
                    i64 x, dy;
                    int e;
                    lnb_elem(src, z, t, c, g, xr, sg, inv, ex, s, &x, &e, &dy);
                    dh[row * d + c] = (int)(x ? shf(x, E - e) : 0);
                }
                if (l == 0) {
                    Edh[row] = E;
                    sE[i] = s.E16;
                }
            }
        }
        SYNC();
        lnb_cols(src, (int)(rb / T), (int)(rb % T), d, xh + rb * d, sE, gw, gb);
    }
};

/* ------------------------------------------------------------------ the head's log-sum-exp combine
 * Per position: m = max m_c, Z = sum rshift(Z_c iexp(m_c - m), 16), the target's logit x_y (a d-term dot product
 * with the forward copy), g_y. One warp per position. */
struct KComb {
    const i64 *mcz; /* [B][T][NC][2] */
    const int8_t *af8; const int *Eaf;
    const int8_t *w8f; const int *ewf; /* head forward copy [V][d], [V] */
    const int *tokz; const unsigned char *inb;
    i64 *mrow, *Zrow, *gy;
    int T, d, NC, nrows, eg;
    NB_HDM void operator()(int bx, int, int) const {
        WLOOP(8, w) {
            const i64 row = (i64)bx * 8 + w;
            if (row >= nrows) continue;
            const int z = (int)(row / T), t = (int)(row % T);
            const i64 *mc = mcz + row * NC * 2;
            i64 pm[NL], ps[NL];
            LLOOP(l) {
                i64 m = LLONG_MIN;
                for (int c = l; c < NC; c += 32) m = mc[2 * c] > m ? mc[2 * c] : m;
                pm[LI] = m;
            }
            const i64 m = w_maxl(pm);
            LLOOP(l) {
                i64 s = 0;
                for (int c = l; c < NC; c += 32) {
                    i64 dm = m - mc[2 * c];
                    s += rsh(mc[2 * c + 1] * iexp_(-(dm < X40 ? dm : X40)), 16);
                }
                ps[LI] = s;
            }
            const i64 Z = w_suml(ps);
            const int y = tokz[(i64)z * (T + 1) + t + 1];
            LLOOP(l) {
                i64 s = 0;
                for (int k = l; k < d; k += 32) s += (i64)af8[row * d + k] * w8f[(i64)y * d + k];
                ps[LI] = s;
            }
            const i64 P = w_suml(ps);
            LLOOP(l) if (l == 0) {
                i64 xy = q16l(P, Eaf[row] + ewf[y]), dm = m - xy;
                i64 exy = iexp_(-(dm < X40 ? dm : X40));
                mrow[row] = m;
                Zrow[row] = Z;
                gy[row] = inb[row] ? rdiv_((exy - Z) * ((i64)1 << 24), Z) : 0;
            }
        }
    }
};

/* ------------------------------------------------------------------ row-block requantization (rblk,)
 * One warp per (row, 64-entry block): entries from Src -> int8 (Q8) or two int8 digit planes (Q16, 255 hi + lo).
 * Exponent of block (z, t, b) at e[z * ezs + t * et + b * eb] (EDEAD when the block is empty). */
template <class Src, int QW> struct KRowQ {
    Src s;
    int T, N, nitems;
    int8_t *out; i64 ozs, opl; int old; /* value (z, t, n) at out[z * ozs + t * old + n]; plane 1 at + opl */
    int *eo; i64 ezs; int et, eb;
    NB_HDM void operator()(int bx, int, int) const {
        const int nb = N / 64;
        WLOOP(8, w) {
            const i64 it = (i64)bx * 8 + w;
            if (it >= nitems) continue;
            const int b = (int)(it % nb), t = (int)((it / nb) % T), z = (int)(it / ((i64)nb * T));
            i64 v[NL][2];
            int e[NL][2], pm[NL];
            LLOOP(l) {
                int m = INT_MIN;
                NB_UNROLL for (int k = 0; k < 2; k++) {
                    s.get(z, t, b * 64 + l + 32 * k, v[LI][k], e[LI][k]);
                    if (v[LI][k]) m = imax(m, req_cand(v[LI][k], e[LI][k], QW == 8 ? Q8 : Q16, QW == 8 ? 7 : 15));
                }
                pm[LI] = m;
            }
            const int E = w_maxi(pm);
            LLOOP(l) {
                NB_UNROLL for (int k = 0; k < 2; k++) {
                    int n = b * 64 + l + 32 * k;
                    int q = v[LI][k] ? (int)shf(v[LI][k], E - e[LI][k]) : 0;
                    i64 o = (i64)z * ozs + (i64)t * old + n;
                    if (QW == 8) {
                        out[o] = (int8_t)q;
                    } else {
                        out[o] = q16hi(q);
                        out[o + opl] = q16lo(q);
                    }
                }
                if (l == 0) eo[(i64)z * ezs + (i64)t * et + (i64)b * eb] = E == INT_MIN ? EDEAD : E;
            }
        }
    }
};

/* ------------------------------------------------------------------ column-block requantization (cblk,)
 * One warp per (column n, token block b): the 128 entries -> transposed int8 [n][T] (Q8) or two planes (Q16), with
 * the block exponent at e[z * ezs + n * NB + b]; optionally the column's gradient terms into a GAcc (bias
 * gradients: the per-token terms of column n are the same entries). */
template <class Src, int QW> struct KColQ {
    Src s;
    int T, N, NB, nitems;
    int8_t *out; i64 ozs, opl; /* (z, n, t) at out[z * ozs + n * T + t]; plane 1 at + opl */
    int *eo; i64 ezs;
    GAcc ga; int gon; int gN; /* gradient terms of columns [0, gN) (gN < N: only the first gN columns) */
    NB_HDM void operator()(int bx, int by, int z) const {
        WLOOP(8, w) {
            const int n = bx * 8 + w;
            if (n >= N) continue;
            const int b = by;
            i64 v[NL][4];
            int e[NL][4], pm[NL];
            LLOOP(l) {
                int m = INT_MIN;
                NB_UNROLL for (int k = 0; k < 4; k++) {
                    s.get(z, b * 128 + l + 32 * k, n, v[LI][k], e[LI][k]);
                    if (v[LI][k]) m = imax(m, req_cand(v[LI][k], e[LI][k], QW == 8 ? Q8 : Q16, QW == 8 ? 7 : 15));
                }
                pm[LI] = m;
            }
            const int E = w_maxi(pm);
            LLOOP(l) {
                NB_UNROLL for (int k = 0; k < 4; k++) {
                    int t = b * 128 + l + 32 * k;
                    int q = v[LI][k] ? (int)shf(v[LI][k], E - e[LI][k]) : 0;
                    i64 o = (i64)z * ozs + (i64)n * T + t;
                    if (QW == 8) {
                        out[o] = (int8_t)q;
                    } else {
                        out[o] = q16hi(q);
                        out[o + opl] = q16lo(q);
                    }
                }
                if (l == 0) eo[(i64)z * ezs + (i64)n * NB + b] = E == INT_MIN ? EDEAD : E;
            }
            if (gon && n < gN) {
                i64 ps[NL];
                LLOOP(l) {
                    i64 a = ga_zero(ga.mode);
                    NB_UNROLL for (int k = 0; k < 4; k++) a = ga_red(ga.mode, a, ga_val(ga, z * gN + n, v[LI][k], e[LI][k]));
                    ps[LI] = a;
                }
                i64 r = ga.mode == 1 ? w_maxl(ps) : w_suml(ps);
                LLOOP(l) if (l == 0) ga_put(ga, z * gN + n, r);
            }
        }
    }
};

/* The same column-block requantization as KColQ, tiled: one CTA per (32 columns, 128-token block, attempt), grid
 * (ceil(N / 32), NB, B). Thread (w, l) reads column n0 + l at tokens w + 8 k (k < 16), so a warp reads 32 adjacent
 * entries of a row; the column maxima go through shared memory; the int8 copies are staged transposed in rows padded
 * to 132 bytes (a warp's byte stores of one token fall in distinct banks) and written as 4-byte words, 128 contiguous
 * bytes per column. Gradient terms (gon) are folded per thread, then per column. */
template <class Src, int QW> struct KColT {
    Src s;
    int T, N, NB;
    int8_t *out; i64 ozs, opl; /* (z, n, t) at out[z * ozs + n * T + t]; plane 1 at + opl */
    int *eo; i64 ezs;
    GAcc ga; int gon; int gN; /* gradient terms of columns [0, gN) */
    enum { RP = 132, NP = QW == 8 ? 1 : 2 };
    NB_HDM void operator()(int bx, int by, int z) const {
        NB_SMEM int sM[8][32];
        NB_SMEM i64 sG[8][32];
        NB_SMEM int sE[32];
        NB_SMEM u32 stw[NP][32 * RP / 4]; /* word-aligned staged rows */
        int8_t(*st)[32 * RP] = (int8_t(*)[32 * RP])stw;
        const int n0 = bx * 32, t0 = by * 128;
        WLOOP(8, w) LLOOP(l) {
            const int n = n0 + l;
            int m = INT_MIN;
            i64 a = ga_zero(ga.mode);
            if (n < N) NB_UNROLL for (int k = 0; k < 16; k++) {
                i64 v;
                int e;
                s.get(z, t0 + w + 8 * k, n, v, e);
                if (v) m = imax(m, req_cand(v, e, QW == 8 ? Q8 : Q16, QW == 8 ? 7 : 15));
                if (gon && n < gN) a = ga_red(ga.mode, a, ga_val(ga, z * gN + n, v, e));
            }
            sM[w][l] = m;
            sG[w][l] = a;
        }
        SYNC();
        TLOOP(256, tid) if (tid < 32) {
            int m = INT_MIN;
            i64 a = ga_zero(ga.mode);
            for (int w = 0; w < 8; w++) {
                m = imax(m, sM[w][tid]);
                a = ga_red(ga.mode, a, sG[w][tid]);
            }
            sE[tid] = m;
            const int n = n0 + tid;
            if (n < N) {
                eo[(i64)z * ezs + (i64)n * NB + by] = m == INT_MIN ? EDEAD : m;
                if (gon && n < gN) ga_put(ga, z * gN + n, a);
            }
        }
        SYNC();
        WLOOP(8, w) LLOOP(l) {
            const int n = n0 + l, E = sE[l];
            NB_UNROLL for (int k = 0; k < 16; k++) {
                const int tt = w + 8 * k;
                int q = 0;
                if (n < N) {
                    i64 v;
                    int e;
                    s.get(z, t0 + tt, n, v, e);
                    q = v ? (int)shf(v, E - e) : 0;
                }
                if (QW == 8) {
                    st[0][l * RP + tt] = (int8_t)q;
                } else {
                    st[0][l * RP + tt] = q16hi(q);
                    st[NP - 1][l * RP + tt] = q16lo(q);
                }
            }
        }
        SYNC();
        TLOOP(256, tid) for (int i = tid; i < 32 * 32; i += 256) {
            const int cl = i >> 5, wd = i & 31, n = n0 + cl;
            if (n >= N) continue;
            NB_UNROLL for (int p = 0; p < NP; p++) {
                int8_t *dst = out + (i64)z * ozs + (i64)p * opl + (i64)n * T + t0 + 4 * wd;
#ifdef __CUDA_ARCH__
                *(u32 *)dst = *(const u32 *)&st[p][cl * RP + 4 * wd]; /* 4-byte aligned: T, ozs, opl multiples of 4 */
#else
                memcpy(dst, &st[p][cl * RP + 4 * wd], 4);
#endif
            }
        }
    }
};

/* Sources of entries for the requantization kernels */
struct SrcDrop { /* drop_s(dh): (dh keep_scale, Edh - keep_shift) where kept */
    const int *dh, *Edh;
    const u32 *keepw; i64 kzs; /* site words of attempt z at keepw + z * kzs */
    int T, d, ks, kh;
    NB_DM void get(int z, int t, int c, i64 &v, int &e) const {
        i64 i = (i64)t * d + c;
        int x = dh[(i64)z * T * d + i];
        int kp = (keepw[(i64)z * kzs + (i >> 5)] >> (i & 31)) & 1;
        v = kp && x ? (i64)x * ks : 0;
        e = v ? Edh[(i64)z * T + t] - kh : 0;
    }
};
struct SrcAct8 { /* an int8 activation with per-(token, 64-block) exponents (or one per token: nbk = 0) */
    const int8_t *x; i64 zs; int ld;
    const int *ex; i64 ezs; int et, nbk;
    NB_DM void get(int z, int t, int c, i64 &v, int &e) const {
        v = x[(i64)z * zs + (i64)t * ld + c];
        e = ex[(i64)z * ezs + (i64)t * et + (nbk ? c / 64 : 0)];
    }
};
struct SrcRaw { /* a RAW csum result */
    RawE r;
    NB_DM void get(int z, int t, int c, i64 &v, int &e) const { r.get(z, t, c, v, e); }
};
struct SrcDq { /* the qkv gradient row: dQ, dK (row exponent per head) and dV (csum entries) */
    const int *dq; const int *EQK; const int *rmxP; const int *cmxdoc;
    int T, d, H, NB, WdV;
    NB_DM void get(int z, int t, int n, i64 &v, int &e) const {
        v = dq[((i64)z * T + t) * 3 * d + n];
        int part = n / d, h = (n % d) / 64;
        if (part < 2)
            e = EQK[(((i64)z * T + t) * 2 + part) * H + h];
        else
            e = rmxP[((i64)z * H + h) * NB + t / 128] + cmxdoc[(i64)z * d + (n - 2 * d)] - WdV;
    }
};

/* ------------------------------------------------------------------ embedding gradient
 * Row r, column c is gfin(drop_0(dh_t)[c] : tok_t = r); rows no position reads stay 0 (their digest terms are the
 * precomputed all-zero contribution, corrected here for the rows that are read). Positions are sorted by token, so
 * each run's first position handles its row. */
struct KEmbG {
    const int *tsorted; /* [B][T] keys tok << 14 | t */
    SrcDrop src;        /* site 0 */
    int T, d;
    GOut go; i64 gzs;   /* G (if any) is [V][d]; per-attempt digest/cal/G stride: dig + 8 z */
    NB_HDM void operator()(int bx, int, int z) const {
        NB_SMEM u32 sdig[8];
        NB_SMEM int scal;
        TLOOP(256, tid) {
            if (tid < 8) sdig[tid] = 0;
            if (tid == 0) scal = INT_MIN;
        }
        SYNC();
        TLOOP(256, tid) {
            int cm = INT_MIN;
            i64 id = (i64)bx * 256 + tid, n = (i64)T * d;
            if (id < n) {
                int s = (int)(id / d), c = (int)(id % d);
                const int *ks = tsorted + (i64)z * T;
                int key = ks[s], r = key >> 14;
                if (s == 0 || (ks[s - 1] >> 14) != r) {
                    if (go.mode == 0) {
                        i64 F = 0;
                        for (int a = s; a < T && (ks[a] >> 14) == r; a++) {
                            i64 v;
                            int e;
                            src.get(z, ks[a] & 16383, c, v, e);
                            F += gterm(v, e, go.gexp);
                        }
                        int g = gfinal(F, gclipv(go.gclip));
                        u32 idx = go.base + (u32)r * (u32)d + (u32)c;
                        sm_addu(&sdig[idx & 7], dig_term(g, idx) - dig_term(0, idx));
                        if (go.G) go.G[(i64)z * gzs + (i64)r * d + c] = g;
                        gsum(go.S, go.s64, go.sgn, (i64)r * d + c, g);
                    } else if (go.mode == 1) {
                        int M = INT_MIN;
                        for (int a = s; a < T && (ks[a] >> 14) == r; a++) {
                            i64 v;
                            int e;
                            src.get(z, ks[a] & 16383, c, v, e);
                            if (v) M = imax(M, e + bl64((u64)iabs_(v)));
                        }
                        if (M != INT_MIN) {
                            i64 S = 0;
                            for (int a = s; a < T && (ks[a] >> 14) == r; a++) {
                                i64 v;
                                int e;
                                src.get(z, ks[a] & 16383, c, v, e);
                                if (v) S += shf(v, M - 46 - e);
                            }
                            if (S) cm = cal_val(S, M - 46);
                        }
                    }
                }
            }
            if (cm != INT_MIN) sm_maxi(&scal, cm);
        }
        SYNC();
        TLOOP(256, tid) {
            if (tid < 8 && sdig[tid]) at_addu(&go.dig[8 * z + tid], sdig[tid]);
            if (tid == 0 && scal != INT_MIN && go.cal) at_maxi(go.cal, scal);
        }
    }
};

/* ------------------------------------------------------------------ column-gradient finalization
 * Every vector tensor (biases, LayerNorm parameters) of the attempt in one launch: column i of the concatenation
 * belongs to tensor k with off[k] <= i < off[k + 1]. */
struct GFinTab {
    int n;
    const int *off;      /* [n + 1] column offsets */
    const u32 *base;     /* [n] digest base */
    const int *gexp;     /* [n] */
    int *const *G;       /* [n] gradient output pointers (or NULL entries) */
    int *const *cal;     /* [n] calibration slots */
    const int *ti;       /* [n] tensor index (for G) */
    void *const *Sum;    /* [n] running-sum pointers (or NULL entries) */
};
struct KGFin {
    GFinTab tb;
    const i64 *F, *S; const int *M; /* tensor k's accumulators are [nzb][N_k] at nzb * off[k] */
    int total, mode, nzb, s64, sgn;
    i64 gclip;
    u32 *dig;
    NB_HDM void operator()(int bx, int, int z) const {
        NB_SMEM u32 sdig[8];
        TLOOP(256, tid) if (tid < 8) sdig[tid] = 0;
        SYNC();
        TLOOP(256, tid) {
            i64 i = (i64)bx * 256 + tid;
            if (i < total) {
                int lo = 0, hi = tb.n - 1;
                while (lo < hi) {
                    int mid = (lo + hi + 1) / 2;
                    if (tb.off[mid] <= i)
                        lo = mid;
                    else
                        hi = mid - 1;
                }
                int k = lo, col = (int)(i - tb.off[k]), Nk = tb.off[k + 1] - tb.off[k];
                i64 zi = (i64)nzb * tb.off[k] + (i64)z * Nk + col;
                if (mode == 0) {
                    int g = gfinal(F[zi], gclipv(gclip));
                    u32 idx = tb.base[k] + (u32)col;
                    sm_addu(&sdig[idx & 7], dig_term(g, idx));
                    if (tb.G[k] && z == 0) tb.G[k][col] = g;
                    gsum(tb.Sum[k], s64, sgn, col, g);
                } else if (mode == 2 && S[zi]) {
                    at_maxi(tb.cal[k], cal_val(S[zi], M[zi] - 46));
                }
            }
        }
        SYNC();
        TLOOP(256, tid) if (tid < 8 && sdig[tid]) at_addu(&dig[8 * z + tid], sdig[tid]);
    }
};

/* ======================================================================== GEMM epilogues
 * Each epilogue receives the finished BM x BN tile in registers (res: value C of element (r, c); its exponent is
 * g_X(g, z, r, c), hoisted per lane by XT) in the warp layout L of the launch configuration (nbg_config.cuh), and the
 * CTA's shared memory at sm (the pipeline buffers, free once the main loop is done): smem<L>() bytes. Rows >= g.R and
 * columns >= g.N of a partial tile are skipped. */

/* RAW: the int32 csum values (input gradients: their exponents are rank-1 tables). Optional trace exponents. */
struct EpRaw {
    int *out; i64 ozs; int ld;
    int *dbg_e;
    template <class L> static NB_CX int smem() { return 0; }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        (void)sm;
        WLOOP(L::NW, w) LLOOP(l) EL_FOR {
            int r = EL_ROW(w, l, mi, q), c = EL_COL(w, l, nj, q);
            if (r >= g.R || c >= g.N) continue;
            int C = EP_VAL(mi, nj, q);
            out[(i64)z * ozs + (i64)r * ld + c] = C;
            if (dbg_e) dbg_e[(i64)z * ozs + (i64)r * ld + c] = C ? g_X(g, z, r, c) : 0;
        }
    }
};

/* Residual terms: y = asum(C, b); the o-projection stores term_{1+2l}(y) (int64); the MLP output adds
 * term_{2+2l}(y) and the stored attention term to h, with the hmax / rsat / tsat statistics. */
struct EpRes {
    const int16_t *bias;
    const u32 *keepw; i64 kzs;
    int EH, ks, kh, T, d;
    i64 *ta;  /* [B][T][d] */
    int *h;   /* NULL: store ta (o-projection); else residual update */
    i64 *hmax, *rsat, *tsat; /* [B] */
    u32 *r0d; /* [B][8] or NULL: the layer-0 residual digest of level-2 binding, summed here */
    i64 *dbg_v; int *dbg_e;
    template <class L> static NB_CX int smem() { return sm_sz<i64>(3) + sm_sz<u32>(8); }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        SmBump sb{sm};
        i64 *sh = sb.take<i64>(3);
        u32 *sr0 = sb.take<u32>(8);
        TLOOP(L::NT, tid) {
            if (tid < 3) sh[tid] = 0;
            if (tid < 8) sr0[tid] = 0;
        }
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            XT<L> X;
            X.load(g, z, r0, n0, w, l);
            i64 hm = 0, rs = 0, tsn = 0;
            u32 ra[2] = {0, 0}; /* lane (t d + c) mod 8 = (2 tg + (q & 1)) mod 8: two lanes per thread */
            int bv[L::NJ][2];
            NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                const int c = EL_COL(w, l, nj, e);
                bv[nj][e] = c < g.N ? bias[c] : 0;
            }
            /* rolled over the row blocks (ep_rot: block 0 is block it) */
            NB_NOUNROLL for (int it = 0; it < L::MI; it++) {
                NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int q = 0; q < 4; q++) {
                    const int r = EL_ROW(w, l, it, q), c = EL_COL(w, l, nj, q);
                    if (c >= g.N) continue;
                    const int C = EP_VAL(0, nj, q);
                    i64 yv;
                    int ye;
                    asum_cb(C, X.a[0][q >> 1] + X.b[nj][q & 1], bv[nj][q & 1], &yv, &ye);
                    i64 i = (i64)r * d + c;
                    int kp = (keepw[(i64)z * kzs + (i >> 5)] >> (i & 31)) & 1;
                    i64 tv = rterm(yv, ye, kp, EH, ks, kh);
                    if (tv == NH_RTERM_ || tv == -NH_RTERM_) tsn++;
                    i64 o = (i64)z * T * d + i;
                    if (dbg_v) {
                        dbg_v[o] = yv;
                        dbg_e[o] = ye;
                    }
                    if (!h) {
                        ta[o] = tv;
                    } else {
                        i64 rr = (i64)h[o] + ta[o] + tv, a = iabs_(rr);
                        if (a > hm) hm = a;
                        if (a > NH_RMAX_) rs++;
                        int hv = (int)clip_(rr, -NH_RMAX_, NH_RMAX_);
                        h[o] = hv;
                        if (r0d) ra[q & 1] += (u32)hv ^ ((u32)i * 0x9E3779B1u);
                    }
                }
                ep_rot(res[WI][LI]);
                ep_rot(X.a);
            }
            if (r0d) NB_UNROLL for (int e = 0; e < 2; e++) sm_addu(&sr0[(2 * (l & 3) + e) & 7], ra[e]);
            if (hm) sm_maxl(&sh[0], hm);
            if (rs) sm_addl(&sh[1], rs);
            if (tsn) sm_addl(&sh[2], tsn);
        }
        SYNC();
        TLOOP(L::NT, tid) {
            if (tid == 0 && sh[0]) at_maxl(&hmax[z], sh[0]);
            if (tid == 1 && sh[1]) at_addl(&rsat[z], sh[1]);
            if (tid == 2 && sh[2]) at_addl(&tsat[z], sh[2]);
            if (r0d && tid < 8) at_addu(&r0d[8 * z + tid], sr0[tid]);
        }
    }
};

/* Staged 128 x 128 byte tiles of the epilogues: row-major [128][128] with the 16-byte chunks XOR-swizzled by
 * row & 7 (a transposed copy uses the same layout with row and column exchanged), so that a warp's stores of one
 * fragment row fall in distinct banks; copied out as 16-byte vectors. */
NB_HDF int h2_off(int r, int c) { return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15); }
/* Staged byte tiles of one 64-column head unit of the qkv epilogue (BM = 128 tokens): rows [128][64] with the 16-byte
 * chunks XOR-swizzled by (row >> 1) & 3, and columns [64][128] with the chunks swizzled by column & 7, so that a
 * warp's byte stores of one fragment row (8 rows / 4 column pairs) fall in distinct banks; both are copied out as
 * 16-byte vectors. */
NB_HDF int qkv_ro(int r, int c) { return r * 64 + ((((c >> 4) ^ (r >> 1)) & 3) << 4) + (c & 15); }
NB_D int qkv_co(int c, int r) { return c * 128 + ((((r >> 4) ^ c) & 7) << 4) + (r & 15); }
/* Row tile [128][BN] of a staged epilogue output: 64-byte rows (qkv_ro), 128-byte rows (h2_off), or two 128-column
 * halves of 128-byte rows for 256 columns. Chunk ch (16 bytes) of row r starts at ep_ro<BN>(r, 16 ch). */
template <int BN> NB_HDF int ep_ro(int r, int c) {
    return BN == 64 ? qkv_ro(r, c) : (BN == 128 ? h2_off(r, c) : (c >> 7) * 16384 + h2_off(r, c & 127));
}
/* The staged addresses of a lane's elements from one address: element (mi, h, nj, e) is row rl + 16 mi + 8 h, column
 * cl + 8 nj + e, where rl = row(w, l, 0, 0) (a multiple of 64 plus l >> 2) and cl = col(w, l, 0 of a 32-column part, 0)
 * (a multiple of 32 plus 2 (l & 3)). The swizzles are XORs on the chunk bits, so a step of 16 columns (or rows, in the
 * transposed tile) is an XOR and everything else a constant offset (layout unit test).
 *   a0 = ep_ro<BN>(rl, cl): the row tile;  b0 = h2_off(cl, rl): the transposed tile (128-byte rows). */
template <int BN> NB_HDF int ep_ra(int a0, int mi, int h, int nj, int e) {
    return (a0 ^ ((nj >> 1) << 4)) + (2 * mi + h) * 8 * (BN == 64 ? 64 : 128) + 8 * (nj & 1) + e;
}
NB_HDF int ep_ca(int b0, int mi, int h, int nj, int e) { return (b0 ^ ((mi ^ e) << 4)) + 128 * (8 * nj + e) + 8 * h; }


/* The common grid of a lane's fc1 outputs u = asum(C, b) (gelu_F): with a live range of row exponents [a0, a1] and column
 * exponents [b0, b1] (all-zero blocks, whose C is 0, left out), g0 = min(a0 + b0, -16); u = C 2^(X-g0) + b 2^(-16-g0)
 * with |C| < 2^14 K, so both terms stay below 2^29 when X - g0 <= kq16_cap(K) - 1 and g0 >= -30. The factor of C is a
 * row factor times a column factor. */
#define NB_XDEAD (EDEAD / 2) /* a live exponent is above it */
struct UGrid {
    int ok, g0, b0;
    u32 S;
    NB_DM int mr(int a) const { return a > NB_XDEAD ? 1 << ((a + b0 - g0) & 31) : 0; }
    NB_DM int mc(int b) const { return b > NB_XDEAD ? 1 << ((b - b0) & 31) : 0; }
    NB_DM int bias(int b) const { return b * (1 << (-16 - g0)); }
};
template <class L> NB_D UGrid u_grid(const XT<L> &X, int K) {
    int a0 = INT_MAX, a1 = INT_MIN, b0 = INT_MAX, b1 = INT_MIN, c = 0;
    NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
        const int a = X.a[mi][h], v = a > NB_XDEAD;
        a0 = v ? imin(a0, a) : a0;
        a1 = v ? imax(a1, a) : a1;
    }
    NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
        const int b = X.b[nj][e], v = b > NB_XDEAD;
        b0 = v ? imin(b0, b) : b0;
        b1 = v ? imax(b1, b) : b1;
    }
    while ((1 << c) < K) c++;
    UGrid u;
    const int live = a0 <= a1 && b0 <= b1, lo = live ? a0 + b0 : -16;
    u.g0 = lo < -16 ? lo : -16;
    u.b0 = live ? b0 : 0;
    u.ok = live && u.g0 >= -30 && a1 + b1 - u.g0 <= 15 - c;
    if (!u.ok) u.g0 = -16; /* defined shifts */
    u.S = (u32)S2_G << (32 + u.g0);
    return u;
}

/* fc1: u = asum(C, b) (trunk columns < F, expert columns >= F), GELU forward, then each 64-entry row block to Q8
 * (a warp's columns lie in one block: WN divides 64). Sweep 1 evaluates GELU once per entry and keeps its cut form
 * (cut_pack) in the result register; sweep 2 quantizes from it into a staged tile, written as 16-byte vectors. A lane
 * whose outputs fit the common grid (u_grid) evaluates them in 32 bits, unrolled over the column parts (16 columns on the
 * 128 x 256 tile, whose 128 accumulators leave few registers); other lanes and the trace take the general forms, rolled. */
struct EpGelu {
    const int16_t *b0, *b1;
    int F, T, N2; /* N2 = 2F */
    int8_t *f8; int *ef8; /* [B][T][2F], [B][T][2F/64] */
    i64 *dbg_uv; int *dbg_ue; i64 *dbg_fv; int *dbg_fe;
    template <class L> static NB_CX int smem() { return sm_sz<int>(L::BM * (L::BN / 64)) + L::BM * L::BN; }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        static_assert(64 % L::WN == 0 && L::BN % 64 == 0 && L::BM == 128, "a warp's columns in one row block");
        enum { JB = EP_JB(L), HV = EP_HV(L), JF = JB, HF = HV }; /* fast path: the same 16- or 32-column parts */
        SmBump sb{sm};
        int *sRE = sb.take<int>(L::BM * (L::BN / 64)); /* [block][row] */
        int8_t *st = sb.take<int8_t>(L::BM * L::BN);
        TLOOP(L::NT, tid) for (int i = tid; i < L::BM * (L::BN / 64); i += L::NT) sRE[i] = INT_MIN;
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            const int blk = L::col(w, l, 0, 0) >> 6;
            XT<L> X;
            X.load(g, z, r0, n0, w, l);
            const UGrid ug = u_grid(X, g.K);
            if (ug.ok && !dbg_uv && n0 + L::BN <= g.N) {
                int rm[L::MI][2]; /* row maxima over the parts */
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) rm[mi][0] = rm[mi][1] = INT_MIN;
                NB_NOUNROLL for (int hf = 0; hf < HF; hf++) {
                    int mc[JF][2], bb[JF][2];
                    xt_part<L, JF>(g.B, g.N, z, n0, w, l, hf, mc);
                    NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                        const int c = EL_COL(w, l, nj + JF * hf, e);
                        mc[nj][e] = ug.mc(mc[nj][e]);
                        bb[nj][e] = ug.bias(c < F ? b0[c] : b1[c - F]);
                    }
                    NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                        const int mr = ug.mr(X.a[mi][h]);
                        NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                            const int u = EP_VAL(mi, nj, 2 * h + e) * mr * mc[nj][e] + bb[nj][e];
                            int cq;
                            EP_VAL(mi, nj, 2 * h + e) = cut_prod(u, gelu_F(u, ug.S) * 8192, 13, ug.g0 - 17, &cq);
                            rm[mi][h] = imax(rm[mi][h], cq);
                        }
                    }
                    ep_part<JF>(res[WI][LI]);
                }
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++)
                    if (rm[mi][h] != INT_MIN) sm_maxi(&sRE[blk * L::BM + L::row(w, l, mi, 2 * h)], rm[mi][h]);
                continue;
            }
            /* column parts (ep_part), each rolled over the row blocks (ep_rotp: block 0 is row block it) */
            NB_NOUNROLL for (int hp = 0; hp < HV; hp++) {
                int xb[JB][2], bias[JB][2]; /* the part's column exponents and biases */
                xt_part<L, JB>(g.B, g.N, z, n0, w, l, hp, xb);
                NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    const int c = EL_COL(w, l, nj + JB * hp, e);
                    bias[nj][e] = c >= g.N ? 0 : (c < F ? b0[c] : b1[c - F]);
                }
                NB_NOUNROLL for (int it = 0; it < L::MI; it++) {
                    int m[2] = {INT_MIN, INT_MIN};
                    NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int q = 0; q < 4; q++) {
                        const int c = EL_COL(w, l, nj + JB * hp, q);
                        if (c >= g.N) {
                            EP_VAL(0, nj, q) = 0;
                            continue;
                        }
                        /* u = asum(C, b), x = req(u, Q30), f = GELU(x): the fused forms (asum_cb, req30, gelu_fwd30) */
                        i64 fv, uv;
                        int fe, ue, E30;
                        asum_cb(EP_VAL(0, nj, q), X.a[0][q >> 1] + xb[nj][q & 1], bias[nj][q & 1], &uv, &ue);
                        const int x30 = req30(uv, ue, &E30);
                        gelu_fwd30(x30, E30, &fv, &fe);
                        if (dbg_uv) {
                            i64 o = ((i64)z * T + EL_ROW(w, l, it, q)) * N2 + c;
                            dbg_uv[o] = uv;
                            dbg_ue[o] = ue;
                            dbg_fv[o] = fv;
                            dbg_fe[o] = fe;
                        }
                        int cq = 0;
                        EP_VAL(0, nj, q) = fv ? req8_cut(fv, fe, &cq) : 0;
                        if (fv) m[q >> 1] = imax(m[q >> 1], cq);
                    }
                    NB_UNROLL for (int h = 0; h < 2; h++)
                        if (m[h] != INT_MIN) sm_maxi(&sRE[blk * L::BM + L::row(w, l, it, 2 * h)], m[h]);
                    ep_rotp<JB>(res[WI][LI]);
                    ep_rot(X.a);
                }
                ep_part<JB>(res[WI][LI]);
            }
        }
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            const int blk = L::col(w, l, 0, 0) >> 6;
            const int rl = L::row(w, l, 0, 0);
            NB_NOUNROLL for (int hf = 0; hf < HF; hf++) {
                const int ra = ep_ro<L::BN>(rl, L::col(w, l, JF * hf, 0));
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                    const int E = sRE[blk * L::BM + rl + 16 * mi + 8 * h];
                    NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
                        st[ep_ra<L::BN>(ra, mi, h, nj, e)] = (int8_t)cut_q(EP_VAL(mi, nj, 2 * h + e), E);
                }
                ep_part<JF>(res[WI][LI]);
            }
        }
        SYNC();
        TLOOP(L::NT, tid) {
            enum { RC = L::BN / 16 }; /* 16-byte chunks per staged row */
            for (int i = tid; i < L::BM * RC; i += L::NT) {
                const int rl = i / RC, ch = i % RC;
                if (n0 + ch * 16 >= g.N) continue;
                int v[4];
                ld_i4(v, st + ep_ro<L::BN>(rl, ch * 16));
                st_i4(f8 + ((i64)z * T + r0 + rl) * N2 + n0 + ch * 16, v);
            }
            for (int i = tid; i < L::BM * (L::BN / 64); i += L::NT) {
                const int b = i / L::BM, rl = i % L::BM;
                if (n0 + 64 * b < g.N)
                    ef8[((i64)z * T + r0 + rl) * (N2 / 64) + n0 / 64 + b] = sRE[i] == INT_MIN ? EDEAD : sRE[i];
            }
        }
    }
};

/* qkv: y = asum(C, b). q and k: req(head row, Q30), rotary, then req(., Q8) per token (q8, k8) and cblk per
 * column per 128 tokens (qc, kc); v: req(., Q8) per token (v8) and cblk (vc). Each 64-column unit of the tile is one
 * head of q, k or v (a warp's columns lie in one unit: WN divides 64). The int8 results are staged in shared memory
 * and written as 16-byte vectors (row copies [token][d], column copies [d][T]). */
struct EpQkv {
    const int16_t *bias;
    const int32_t *rope_c, *rope_s;
    int T, d, H, NB;
    int8_t *q8, *k8, *v8;       /* [B][T][d] */
    int *eq8, *ek8, *ev8;       /* [B][H][T] */
    int8_t *qcT, *kcT, *vcT;    /* [B][d][T] */
    int *eqc, *ekc, *evc;       /* [B][d][NB] */
    i64 *dbg_v; int *dbg_e;     /* qkv entries [B][T][3d] */
    i64 *dbg_r; int *dbg_re;    /* qr, kr entries [B][2][T][d] */
    template <class L> static NB_CX int smem() {
        return 2 * sm_sz<int>(L::BM * (L::BN / 64)) + sm_sz<int>(L::BN) + (L::BN / 64) * 2 * 64 * L::BM;
    }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        enum { U = L::BN / 64, BM = L::BM, UST = 2 * 64 * L::BM /* staged bytes per unit */, JB = EP_JB(L), HV = EP_HV(L) };
        static_assert(L::WN <= 64 && 64 % L::WN == 0 && L::BN % 64 == 0 && L::NJ >= 2, "head units");
        static_assert(L::BM == 128, "one token block per CTA (staged column copies of 128 tokens)");
        SmBump sb{sm};
        int *s30 = sb.take<int>(U * BM), *s8 = sb.take<int>(U * BM), *sc = sb.take<int>(L::BN); /* [unit][row], [column] */
        int8_t *stg = sb.take<int8_t>(U * UST); /* unit u: rows at u UST, columns 64 BM further */
        const int b = r0 / 128;
        TLOOP(L::NT, tid) {
            for (int i = tid; i < U * BM; i += L::NT) s30[i] = s8[i] = INT_MIN;
            for (int i = tid; i < L::BN; i += L::NT) sc[i] = INT_MIN;
        }
        SYNC();
        /* sweep 1: q, k row maxima at Q30; v row and column maxima at Q8. Every sweep runs over the column parts of
         * the warp tile (ep_part) and, within a part, rolls over the row blocks (ep_rotp: block 0 is row block it). */
        WLOOP(L::NW, w) LLOOP(l) {
            const int u = L::col(w, l, 0, 0) >> 6, un0 = n0 + 64 * u, part = un0 / d;
            if (un0 >= g.N) continue;
            XT<L> X;
            X.load(g, z, r0, n0, w, l);
            int *srow = (part < 2 ? s30 : s8) + u * BM;
            NB_NOUNROLL for (int hp = 0; hp < HV; hp++) {
                int xb[JB][2], bv[JB][2], cm[JB][2]; /* column exponents, biases, v column maxima of the part */
                xt_part<L, JB>(g.B, g.N, z, n0, w, l, hp, xb);
                NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    bv[nj][e] = bias[EL_COL(w, l, nj + JB * hp, e)];
                    cm[nj][e] = INT_MIN;
                }
                NB_NOUNROLL for (int it = 0; it < L::MI; it++) {
                    int m[2] = {INT_MIN, INT_MIN};
                    NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int q = 0; q < 4; q++) {
                        const int c = EL_COL(w, l, nj + JB * hp, q);
                        i64 yv;
                        int ye;
                        asum_cb(EP_VAL(0, nj, q), X.a[0][q >> 1] + xb[nj][q & 1], bv[nj][q & 1], &yv, &ye);
                        if (dbg_v) {
                            const i64 o = ((i64)z * T + EL_ROW(w, l, it, q)) * 3 * d + c;
                            dbg_v[o] = yv;
                            dbg_e[o] = ye;
                        }
                        if (!yv) continue;
                        int cq;
                        if (part < 2) {
                            (void)req30(yv, ye, &cq); /* req_cand(y, Q30) */
                        } else {
                            (void)req8_cut(yv, ye, &cq); /* req_cand(y, Q8) */
                            cm[nj][q & 1] = imax(cm[nj][q & 1], cq);
                        }
                        m[q >> 1] = imax(m[q >> 1], cq);
                    }
                    NB_UNROLL for (int h = 0; h < 2; h++)
                        if (m[h] != INT_MIN) sm_maxi(&srow[L::row(w, l, it, 2 * h)], m[h]);
                    ep_rotp<JB>(res[WI][LI]);
                    ep_rot(X.a);
                }
                if (part == 2) NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
                    if (cm[nj][e] != INT_MIN) sm_maxi(&sc[L::col(w, l, nj + JB * hp, e)], cm[nj][e]);
                ep_part<JB>(res[WI][LI]);
            }
        }
        SYNC();
        /* sweep 2: v staged; q and k results replaced in place by their rotated Q30 values: x = shf(y, E30 - ye)
         * (|x| <= Q30 by the choice of E30), then rotary on the pairs (i, i + 8), i < 8 of the unit's columns
         * (fragments nj = 0 and 1 of part 0 of the warp that starts the unit): with the Q14 table (|C|, |S| <= 2^14,
         * checked when the model is created) |rsh(a0 C - a1 S, 14)| <= |a0| + |a1| <= 2^31 - 2, so every value fits the
         * int32 register it replaces; then their Q8 row and column maxima */
        WLOOP(L::NW, w) LLOOP(l) {
            const int u = L::col(w, l, 0, 0) >> 6, un0 = n0 + 64 * u, part = un0 / d;
            const int rot = (L::col(w, l, 0, 0) & 63 & ~7) == 0; /* the warp's columns start the unit */
            if (un0 >= g.N) continue;
            XT<L> X;
            X.load(g, z, r0, n0, w, l);
            int8_t *sr = stg + u * UST, *scl = sr + 64 * BM;
            NB_NOUNROLL for (int hp = 0; hp < HV; hp++) {
                int xb[JB][2], bv[JB][2], cm[JB][2];
                xt_part<L, JB>(g.B, g.N, z, n0, w, l, hp, xb);
                NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    bv[nj][e] = bias[EL_COL(w, l, nj + JB * hp, e)];
                    cm[nj][e] = INT_MIN;
                }
                NB_NOUNROLL for (int it = 0; it < L::MI; it++) {
                    if (part == 2) {
                        NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int q = 0; q < 4; q++) {
                            const int rl = L::row(w, l, it, q), cl = L::col(w, l, nj + JB * hp, q) - 64 * u;
                            i64 yv;
                            int ye;
                            asum_cb(EP_VAL(0, nj, q), X.a[0][q >> 1] + xb[nj][q & 1], bv[nj][q & 1], &yv, &ye);
                            sr[qkv_ro(rl, cl)] = (int8_t)(yv ? shf(yv, s8[u * BM + rl] - ye) : 0);
                            scl[qkv_co(cl, rl)] = (int8_t)(yv ? shf(yv, sc[64 * u + cl] - ye) : 0);
                        }
                    } else {
                        NB_UNROLL for (int h2 = 0; h2 < 2; h2++) {
                            const int rl = L::row(w, l, it, 2 * h2), r = r0 + rl, E30 = s30[u * BM + rl];
                            NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                                i64 yv;
                                int ye;
                                asum_cb(EP_VAL(0, nj, 2 * h2 + e), X.a[0][h2] + xb[nj][e], bv[nj][e], &yv, &ye);
                                EP_VAL(0, nj, 2 * h2 + e) = yv ? (int)shf(yv, E30 - ye) : 0;
                            }
                            if (rot && hp == 0) NB_UNROLL for (int e = 0; e < 2; e++) {
                                const int i = 2 * (l & 3) + e;
                                const i64 Cr = rope_c[r * 8 + i], Sr = rope_s[r * 8 + i], a0 = EP_VAL(0, 0, 2 * h2 + e), a1 = EP_VAL(0, 1, 2 * h2 + e);
                                EP_VAL(0, 0, 2 * h2 + e) = (int)rsh(a0 * Cr - a1 * Sr, 14);
                                EP_VAL(0, 1, 2 * h2 + e) = (int)rsh(a1 * Cr + a0 * Sr, 14);
                            }
                            int m = INT_MIN;
                            NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                                const int xv = EP_VAL(0, nj, 2 * h2 + e);
                                if (xv) {
                                    const int cq = req_cand32(xv, E30, (int)Q8, 7);
                                    m = imax(m, cq);
                                    cm[nj][e] = imax(cm[nj][e], cq);
                                }
                            }
                            if (m != INT_MIN) sm_maxi(&s8[u * BM + rl], m);
                        }
                    }
                    ep_rotp<JB>(res[WI][LI]);
                    ep_rot(X.a);
                }
                if (part < 2) NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
                    if (cm[nj][e] != INT_MIN) sm_maxi(&sc[L::col(w, l, nj + JB * hp, e)], cm[nj][e]);
                ep_part<JB>(res[WI][LI]);
            }
        }
        SYNC();
        /* sweep 3: q and k staged */
        WLOOP(L::NW, w) LLOOP(l) {
            const int u = L::col(w, l, 0, 0) >> 6, un0 = n0 + 64 * u, part = un0 / d, hh = (un0 % d) / 64;
            if (un0 >= g.N || part == 2) continue;
            int8_t *sr = stg + u * UST, *scl = sr + 64 * BM;
            NB_NOUNROLL for (int hp = 0; hp < HV; hp++) {
                int ec[JB][2]; /* the part's column exponents */
                NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) ec[nj][e] = sc[L::col(w, l, nj + JB * hp, e)];
                NB_NOUNROLL for (int it = 0; it < L::MI; it++) {
                    NB_UNROLL for (int h2 = 0; h2 < 2; h2++) {
                        const int rl = L::row(w, l, it, 2 * h2), E30 = s30[u * BM + rl], E8 = s8[u * BM + rl];
                        NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                            const int cl = L::col(w, l, nj + JB * hp, e) - 64 * u, xv = EP_VAL(0, nj, 2 * h2 + e);
                            sr[qkv_ro(rl, cl)] = (int8_t)(xv ? shf32(xv, E8 - E30) : 0);
                            scl[qkv_co(cl, rl)] = (int8_t)(xv ? shf32(xv, ec[nj][e] - E30) : 0);
                            if (dbg_r) {
                                i64 o = (((i64)z * 2 + part) * T + r0 + rl) * d + hh * 64 + cl;
                                dbg_r[o] = xv;
                                dbg_re[o] = xv ? E30 : 0;
                            }
                        }
                    }
                    ep_rotp<JB>(res[WI][LI]);
                }
                ep_part<JB>(res[WI][LI]);
            }
        }
        SYNC();
        /* the staged tiles as 16-byte vectors, and the exponents */
        TLOOP(L::NT, tid) {
            for (int i = tid; i < U * BM * 4; i += L::NT) {
                const int u = i / (BM * 4), rl = (i >> 2) % BM, ch = i & 3, un0 = n0 + 64 * u, part = un0 / d, hh = (un0 % d) / 64;
                if (un0 >= g.N) continue;
                int v[4];
                ld_i4(v, stg + u * UST + rl * 64 + (((ch ^ (rl >> 1)) & 3) << 4));
                st_i4((part == 0 ? q8 : (part == 1 ? k8 : v8)) + ((i64)z * T + r0 + rl) * d + hh * 64 + ch * 16, v);
            }
            for (int i = tid; i < U * 64 * 8; i += L::NT) {
                const int u = i / 512, cl = (i >> 3) & 63, ch = i & 7, un0 = n0 + 64 * u, part = un0 / d, hh = (un0 % d) / 64;
                if (un0 >= g.N) continue;
                int v[4];
                ld_i4(v, stg + u * UST + 64 * BM + cl * 128 + (((ch ^ cl) & 7) << 4));
                st_i4((part == 0 ? qcT : (part == 1 ? kcT : vcT)) + ((i64)z * d + hh * 64 + cl) * T + r0 + ch * 16, v);
            }
            for (int i = tid; i < U * BM; i += L::NT) {
                const int u = i / BM, rl = i % BM, un0 = n0 + 64 * u, part = un0 / d, hh = (un0 % d) / 64;
                if (un0 >= g.N) continue;
                int *er = part == 0 ? eq8 : (part == 1 ? ek8 : ev8);
                er[((i64)z * H + hh) * T + r0 + rl] = s8[i] == INT_MIN ? EDEAD : s8[i];
            }
            for (int i = tid; i < L::BN; i += L::NT) {
                const int un0 = n0 + (i & ~63), part = un0 / d, hh = (un0 % d) / 64;
                if (un0 >= g.N) continue;
                int *ec = part == 0 ? eqc : (part == 1 ? ekc : evc);
                ec[((i64)z * d + hh * 64 + (i & 63)) * NB + b] = sc[i] == INT_MIN ? EDEAD : sc[i];
            }
        }
    }
};

/* ---- head epilogues: 32-bit fast paths. A lane's Q16 logits x = q16l(C, X) are exact int32 values
 * x = shf32(C, -(X + 16)) when X + 16 <= kq16_cap(K) for all its elements: |C| <= 2^14 K, so |x| <= 2^30 and the
 * 2^40 saturation never applies. The test is per lane, from the exponent tables (XT); a lane that fails it takes the
 * 64-bit path, which is exact everywhere. */
NB_D int kq16_cap(int K) {
    int c = 0;
    while ((1 << c) < K) c++;
    return 16 - c;
}
template <class L> NB_D int xt_hi(const XT<L> &X) {
    int a = INT_MIN, b = INT_MIN;
    NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) a = imax(a, X.a[mi][h]);
    NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) b = imax(b, X.b[nj][e]);
    return a + b;
}
/* Multiply-high form of such a lane's logits (shf_hi): Cs = C cs with cs = -2^(cap+1) (|C| < 2^14 K), and the factor
 * -2^31 >> (cap - 16 - X) in a row step and a column step, both amounts >= 0 (bm: the largest b of the lane) */
NB_D int lg_row(int cap, int a, int bm) { return nh_sra(-2147483647 - 1, cap - 16 - a - bm); }
NB_D int lg_val(int C, int cs, int mr, int db) { return shf_hi(C * cs, nh_sra(mr, db)); }
template <class L> NB_D int xt_bm(const XT<L> &X) {
    int b = INT_MIN;
    NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) b = imax(b, X.b[nj][e]);
    return b;
}
/* A row maximum m of int32-path logits, clamped for the 32-bit difference: with x >= -2^30 and mc = min(m, MCAP),
 * MCAP = 2^30 + 40 2^16, the unsigned mc - x equals m - x whenever that is below 40 2^16 and is at least 40 2^16
 * otherwise, so iexp_nx(mc - x) = iexp_np(-min(m - x, X40)) */
#define NB_MCAP ((1 << 30) + 40 * 65536)
NB_D int mclamp(i64 m) { return m < NB_MCAP ? (int)m : NB_MCAP; }

/* Head pass 1: Q16 logits of the CTA's vocabulary chunks (128 columns each); per position and chunk m_c and Z_c.
 * 32-bit lanes replace their results by the logits and keep row maxima and sums in int32 shared atomics (a row's Z_c
 * is below 128 iexp(0) < 2^24); 64-bit lanes use a separate 64-bit maximum. Both sweeps run over the column parts of
 * the warp tile (ep_part); the 64-bit ones roll over the row blocks (ep_rotp: block 0 is row block it). */
struct EpHead1 {
    i64 *mcz; int T, NC;
    template <class L> static NB_CX int smem() { return 2 * sm_sz<int>(L::BM * (L::BN / 128)) + 2 * sm_sz<i64>(L::BM * (L::BN / 128)); }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        static_assert(L::BN % 128 == 0 && 128 % L::WN == 0, "a warp's columns in one vocabulary chunk");
        enum { CH = L::BN / 128, NR = L::BM * CH, JB = EP_JB(L), HV = EP_HV(L) };
        SmBump sb{sm};
        int *sM32 = sb.take<int>(NR), *sZ = sb.take<int>(NR); /* [chunk][row] */
        i64 *sM64 = sb.take<i64>(NR), *sM = sb.take<i64>(NR);
        const int cap = kq16_cap(g.K);
        TLOOP(L::NT, tid) for (int i = tid; i < NR; i += L::NT) {
            sM32[i] = INT_MIN;
            sZ[i] = 0;
            sM64[i] = LLONG_MIN;
        }
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            const int cb = (L::col(w, l, 0, 0) >> 7) * L::BM; /* the warp's chunk */
            XT<L> X;
            X.load(g, z, r0, n0, w, l);
            const int fast = xt_hi(X) + 16 <= cap;
            if (fast) { /* a few instructions per entry: unrolled over the row blocks (rolling them would only add moves),
                         * one column part at a time, row maxima in registers until the end */
                enum { JF = JB, HF = HV }; /* 16-column parts on the 128 x 256 tile, 32 on the others */
                const int bm = xt_bm(X), cs = -(1 << (cap + 1));
                int rm[L::MI][2];
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) rm[mi][0] = rm[mi][1] = INT_MIN;
                NB_NOUNROLL for (int hf = 0; hf < HF; hf++) {
                    int xb[JF][2];
                    xt_part<L, JF>(g.B, g.N, z, n0, w, l, hf, xb);
                    NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++) xb[nj][e] = bm - xb[nj][e];
                    NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                        const int mr = lg_row(cap, X.a[mi][h], bm);
                        int m0 = INT_MIN, m1 = INT_MIN; /* two independent maxima per row */
                        NB_UNROLL for (int nj = 0; nj < JF; nj++) {
                            const int x0 = lg_val(EP_VAL(mi, nj, 2 * h), cs, mr, xb[nj][0]), x1 = lg_val(EP_VAL(mi, nj, 2 * h + 1), cs, mr, xb[nj][1]);
                            EP_VAL(mi, nj, 2 * h) = x0;
                            EP_VAL(mi, nj, 2 * h + 1) = x1;
                            m0 = imax(m0, x0);
                            m1 = imax(m1, x1);
                        }
                        rm[mi][h] = imax(rm[mi][h], imax(m0, m1));
                    }
                    ep_part<JF>(res[WI][LI]);
                }
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++)
                    sm_maxi(&sM32[cb + L::row(w, l, mi, 2 * h)], rm[mi][h]);
                continue;
            }
            NB_NOUNROLL for (int hp = 0; hp < HV; hp++) {
                int xb[JB][2];
                xt_part<L, JB>(g.B, g.N, z, n0, w, l, hp, xb);
                NB_NOUNROLL for (int it = 0; it < L::MI; it++) {
                    NB_UNROLL for (int h = 0; h < 2; h++) {
                        const int rl = cb + L::row(w, l, it, 2 * h);
                        i64 m = LLONG_MIN;
                        NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                            const int C = EP_VAL(0, nj, 2 * h + e);
                            const i64 x = q16l(C, C ? X.a[0][h] + xb[nj][e] : 0);
                            m = x > m ? x : m;
                        }
                        sm_maxl(&sM64[rl], m);
                    }
                    ep_rotp<JB>(res[WI][LI]);
                    ep_rot(X.a);
                }
                ep_part<JB>(res[WI][LI]);
            }
        }
        SYNC();
        TLOOP(L::NT, tid) for (int i = tid; i < NR; i += L::NT) sM[i] = sM64[i] > (i64)sM32[i] ? sM64[i] : (i64)sM32[i];
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            const int cb = (L::col(w, l, 0, 0) >> 7) * L::BM;
            XT<L> X;
            X.load(g, z, r0, n0, w, l);
            const int fast = xt_hi(X) + 16 <= cap;
            if (fast) { /* the same column parts; row sums in registers over the parts, the row maxima re-read from
                         * shared memory in each part (keeping them too would spill on the large tile) */
                int zr[L::MI][2];
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) zr[mi][0] = zr[mi][1] = 0;
                NB_NOUNROLL for (int hp = 0; hp < HV; hp++) {
                    NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                        const unsigned mc = (unsigned)mclamp(sM[cb + L::row(w, l, mi, 2 * h)]);
                        int z0 = 0, z1 = 0;
                        NB_UNROLL for (int nj = 0; nj < JB; nj++) {
                            z0 += iexp_nx(mc - (unsigned)EP_VAL(mi, nj, 2 * h));
                            z1 += iexp_nx(mc - (unsigned)EP_VAL(mi, nj, 2 * h + 1));
                        }
                        zr[mi][h] += z0 + z1;
                    }
                    ep_part<JB>(res[WI][LI]);
                }
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++)
                    sm_addu((u32 *)&sZ[cb + L::row(w, l, mi, 2 * h)], (u32)zr[mi][h]);
                continue;
            }
            NB_NOUNROLL for (int hp = 0; hp < HV; hp++) {
                int xb[JB][2];
                xt_part<L, JB>(g.B, g.N, z, n0, w, l, hp, xb);
                NB_NOUNROLL for (int it = 0; it < L::MI; it++) {
                    NB_UNROLL for (int h = 0; h < 2; h++) {
                        const int rl = cb + L::row(w, l, it, 2 * h);
                        int zs = 0;
                        const i64 m = sM[rl];
                        NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                            const int C = EP_VAL(0, nj, 2 * h + e);
                            const i64 dm = m - q16l(C, C ? X.a[0][h] + xb[nj][e] : 0);
                            zs += (int)iexp_np(-(dm < X40 ? dm : X40));
                        }
                        sm_addu((u32 *)&sZ[rl], (u32)zs);
                    }
                    ep_rotp<JB>(res[WI][LI]);
                    ep_rot(X.a);
                }
                ep_part<JB>(res[WI][LI]);
            }
        }
        SYNC();
        TLOOP(L::NT, tid) for (int i = tid; i < NR; i += L::NT) {
            const int ch = i / L::BM, rl = i % L::BM;
            if (n0 + 128 * ch >= g.N) continue; /* a last tile beyond the vocabulary (V = 128 mod 256) */
            i64 o = (((i64)z * T + r0 + rl) * NC + n0 / 128 + ch) * 2;
            mcz[o] = sM[i];
            mcz[o + 1] = sZ[i];
        }
    }
};

/* Head pass 2: the soft part s (target entry 0, masked positions 0) of the CTA's vocabulary chunks, as 1 x 128 row
 * blocks (sx, for d_af) and 128-token column blocks (swT, for dW_head). One iexp per element: sweep 1 replaces each
 * result by s = rdiv(iexp(x - m) 2^24, Z) (at most 2^24: an int32) and takes the row and column maxima of s; the req
 * candidate of every s at the exponent eg is reqc8(s), which does not decrease with s, so the block's candidate is
 * reqc8 of its maximum. Sweep 2 quantizes from the registers into the staged tiles. Every live row has
 * Z >= rsh(iexp(0)^2, 16) >= 2^16 (its maximum chunk contributes rsh(Z_c iexp(0), 16) with Z_c >= iexp(0);
 * unit-tested), so the division is rdiv80's; a row outside the loss has the inverse 0, which gives 0. Both sweeps are
 * unrolled over 32-column halves (about 20 instructions per entry); a lane outside the 32-bit logit range evaluates its
 * exponentials in a rolled pass of its own (ep_rotp, ep_part) that leaves them in the result registers. */
struct EpHead2 {
    const i64 *mrow, *Zrow;
    const int *tokz; const unsigned char *inb;
    int T, V, NC, NB, eg;
    int8_t *sx; int *esx;   /* [B][T][V], [B][T][NC] */
    int8_t *swT; int *esw;  /* [B][V][T], [B][V][NB] */
    i64 *dbg_s;
    template <class L> static NB_CX int smem() {
        return sm_sz<int>(L::BM * (L::BN / 128)) + 2 * sm_sz<int>(L::BM) + sm_sz<int>(L::BN) + sm_sz<i64>(L::BM) +
               sm_sz<u64>(L::BM) + 2 * L::BM * L::BN;
    }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        static_assert(L::BN % 128 == 0 && 128 % L::WN == 0 && L::BM == 128, "vocabulary chunks and one token block per CTA");
        enum { CH = L::BN / 128, JB = EP_JB(L), HV = EP_HV(L), JF = L::NJ < 4 ? (int)L::NJ : 4, HF = L::NJ / JF };
        SmBump sb{sm};
        int *sR = sb.take<int>(L::BM * CH); /* [chunk][row]: the largest s of each 1 x 128 block */
        int *sY = sb.take<int>(L::BM), *sMc = sb.take<int>(L::BM);
        int *sC = sb.take<int>(L::BN); /* the largest s of each column block */
        i64 *sM = sb.take<i64>(L::BM);
        u64 *sInv = sb.take<u64>(L::BM);
        int8_t *stR = sb.take<int8_t>(L::BM * L::BN), *stC = sb.take<int8_t>(L::BM * L::BN);
        const int cap = kq16_cap(g.K);
        TLOOP(L::NT, tid) {
            for (int i = tid; i < L::BM * CH; i += L::NT) sR[i] = 0;
            for (int i = tid; i < L::BN; i += L::NT) sC[i] = 0;
            for (int i = tid; i < L::BM; i += L::NT) {
                i64 t = (i64)z * T + r0 + i;
                int live = r0 + i < T && inb[t]; /* Z = 0 marks a row outside the loss */
                const i64 Z = live ? Zrow[t] : 0;
                sM[i] = live ? mrow[t] : 0;
                sMc[i] = mclamp(sM[i]);
                sInv[i] = Z ? nh_rinv80(Z) : 0;
                sY[i] = live ? tokz[(i64)z * (T + 1) + r0 + i + 1] : -1;
            }
        }
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            const int cb = (L::col(w, l, 0, 0) >> 7) * L::BM; /* the warp's chunk */
            if (n0 + L::col(w, l, 0, 0) >= g.N) { /* a chunk beyond the vocabulary (V = 128 mod 256): no entries */
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int nj = 0; nj < L::NJ; nj++)
                    NB_UNROLL for (int q = 0; q < 4; q++) EP_VAL(mi, nj, q) = 0;
                continue;
            }
            XT<L> X;
            X.load(g, z, r0, n0, w, l);
            const int fast = xt_hi(X) + 16 <= cap, bm = xt_bm(X), cs = -(1 << (cap + 1));
            if (!fast) NB_NOUNROLL for (int hp = 0; hp < HV; hp++) { /* the exponentials by the general path */
                int xb[JB][2];
                xt_part<L, JB>(g.B, g.N, z, n0, w, l, hp, xb);
                NB_NOUNROLL for (int it = 0; it < L::MI; it++) {
                    NB_UNROLL for (int h = 0; h < 2; h++) {
                        const i64 m = sM[L::row(w, l, it, 2 * h)];
                        NB_UNROLL for (int nj = 0; nj < JB; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                            const int C = EP_VAL(0, nj, 2 * h + e);
                            const i64 dm = m - q16l(C, C ? X.a[0][h] + xb[nj][e] : 0);
                            EP_VAL(0, nj, 2 * h + e) = (int)iexp_np(-(dm < X40 ? dm : X40));
                        }
                    }
                    ep_rotp<JB>(res[WI][LI]);
                    ep_rot(X.a);
                }
                ep_part<JB>(res[WI][LI]);
            }
            NB_NOUNROLL for (int hf = 0; hf < HF; hf++) {
                const int c0 = L::col(w, l, JF * hf, 0); /* column of (nj, e) in this half: c0 + 8 nj + e */
                int xb[JF][2], cm[JF][2];
                xt_part<L, JF>(g.B, g.N, z, n0, w, l, hf, xb);
                NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    xb[nj][e] = bm - xb[nj][e];
                    cm[nj][e] = 0;
                }
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                    const int rl = L::row(w, l, mi, 2 * h), y = sY[rl] - n0 - c0, mr = fast ? lg_row(cap, X.a[mi][h], bm) : 0;
                    const unsigned mc = (unsigned)sMc[rl];
                    const u64 inv = sInv[rl];
                    int m = 0;
                    NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                        const int C = EP_VAL(mi, nj, 2 * h + e);
                        const int ex = fast ? iexp_nx(mc - (unsigned)lg_val(C, cs, mr, xb[nj][e])) : C;
                        const int s0 = rdiv80((unsigned)ex, inv), sv = y == 8 * nj + e ? 0 : s0; /* the target entry is 0 */
                        EP_VAL(mi, nj, 2 * h + e) = sv;
                        m = imax(m, sv);
                        cm[nj][e] = imax(cm[nj][e], sv);
                    }
                    if (m) sm_maxi(&sR[cb + rl], m);
                    if (dbg_s) NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
                        dbg_s[((i64)z * T + r0 + rl) * V + n0 + c0 + 8 * nj + e] = EP_VAL(mi, nj, 2 * h + e);
                }
                NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++)
                    if (cm[nj][e]) sm_maxi(&sC[c0 + 8 * nj + e], cm[nj][e]);
                ep_part<JF>(res[WI][LI]);
            }
        }
        SYNC();
        /* the req exponents relative to eg: reqc8 of the block maxima (INT_MIN: no entry) */
        TLOOP(L::NT, tid) {
            for (int i = tid; i < L::BM * CH; i += L::NT) sR[i] = sR[i] ? reqc8(sR[i]) : INT_MIN;
            for (int i = tid; i < L::BN; i += L::NT) sC[i] = sC[i] ? reqc8(sC[i]) : INT_MIN;
        }
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            const int cb = (L::col(w, l, 0, 0) >> 7) * L::BM, rl = L::row(w, l, 0, 0);
            NB_NOUNROLL for (int hf = 0; hf < HF; hf++) {
                const int c0 = L::col(w, l, JF * hf, 0), ra = ep_ro<L::BN>(rl, c0), ca = h2_off(c0, rl);
                unsigned qc[JF][2];
                NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++) qc[nj][e] = q8_mul(sC[c0 + 8 * nj + e]);
                NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                    const unsigned qr = q8_mul(sR[cb + rl + 16 * mi + 8 * h]);
                    NB_UNROLL for (int nj = 0; nj < JF; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                        const int sv = EP_VAL(mi, nj, 2 * h + e);
                        stR[ep_ra<L::BN>(ra, mi, h, nj, e)] = (int8_t)q8_hi(sv, qr);
                        stC[ep_ca(ca, mi, h, nj, e)] = (int8_t)q8_hi(sv, qc[nj][e]);
                    }
                }
                ep_part<JF>(res[WI][LI]);
            }
        }
        SYNC();
        TLOOP(L::NT, tid) {
            enum { RC = L::BN / 16 };
            for (int i = tid; i < L::BM * RC; i += L::NT) {
                const int rl = i / RC, ch = i % RC;
                if (n0 + ch * 16 >= g.N) continue;
                int v[4];
                ld_i4(v, stR + ep_ro<L::BN>(rl, ch * 16));
                st_i4(sx + ((i64)z * T + r0 + rl) * V + n0 + ch * 16, v);
            }
            for (int i = tid; i < L::BN * 8; i += L::NT) {
                const int cl = i >> 3, ch = i & 7;
                if (n0 + cl >= g.N) continue;
                int v[4];
                ld_i4(v, stC + h2_off(cl, ch * 16));
                st_i4(swT + ((i64)z * V + n0 + cl) * T + r0 + ch * 16, v);
            }
            for (int i = tid; i < L::BM * CH; i += L::NT)
                if (n0 + 128 * (i / L::BM) < g.N)
                    esx[((i64)z * T + r0 + i % L::BM) * NC + n0 / 128 + i / L::BM] = sR[i] == INT_MIN ? EDEAD : sR[i] + eg;
            for (int i = tid; i < L::BN; i += L::NT)
                if (n0 + i < g.N) esw[((i64)z * V + n0 + i) * NB + r0 / 128] = sC[i] == INT_MIN ? EDEAD : sC[i] + eg;
        }
    }
};

/* A block of the reduction of a chunked product: the sums so far, kept in an int32 buffer between blocks (head dX). */
struct EpPart {
    int *part; int T, d, first; /* [B][T][d] */
    template <class L> static NB_CX int smem() { return 0; }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        (void)sm;
        WLOOP(L::NW, w) LLOOP(l) {
            NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                const int r = EL_ROW(w, l, mi, 2 * h);
                if (r >= g.R) continue;
                int *const o = part + ((i64)z * T + r) * d + EL_COL(w, l, 0, 0);
                NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    if (EL_COL(w, l, nj, e) >= g.N) continue;
                    const int C = EP_VAL(mi, nj, 2 * h + e);
                    o[8 * nj + e] = first ? C : o[8 * nj + e] + C;
                }
            }
        }
    }
};
/* Head dX: d_af = asum(csum(sx, W8b_head), g_y Wc[k][y]) with the centred head column of the target. With part set,
 * the reduction ran in blocks (EpPart) and this is the last one: dafe holds the sums of the earlier blocks. */
struct EpHeadDx {
    const int16_t *w16; const i64 *wbar; /* head W16 [d][V], row means [d] */
    const int *tokz; const unsigned char *inb; const i64 *gy;
    int T, d, V, eg, ehead, part;
    i64 *dafv; int *dafe; /* [B][T][d] */
    template <class L> static NB_CX int smem() { return 0; }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        (void)sm;
        WLOOP(L::NW, w) LLOOP(l) {
            XT<L> X;
            X.load(g, z, r0, n0, w, l);
            EL_FOR {
                int r = EL_ROW(w, l, mi, q), c = EL_COL(w, l, nj, q);
                if (c >= g.N) continue;
                i64 t = (i64)z * T + r, tv = 0;
                const int C = EP_VAL(mi, nj, q) + (part ? dafe[t * d + c] : 0);
                if (inb[t]) {
                    int y = tokz[(i64)z * (T + 1) + r + 1];
                    tv = gy[t] * ((i64)w16[(i64)c * V + y] - wbar[c]);
                }
                i64 v;
                int e;
                asum2(C, C ? X.at(mi, nj, q) : 0, tv, eg + ehead - 8, &v, &e);
                dafv[t * d + c] = v;
                dafe[t * d + c] = e;
            }
        }
    }
};

/* Weight gradient: gfin of the csum entry, folded into the digest in the epilogue; optional gradient store. Rows
 * beyond R (a partial last row tile) and columns beyond N are skipped.
 *   - A lane whose largest left shift j = X + GEXP is at most -2 (the usual case) takes fast(): two
 *     instructions for the entry (gfin_hi), two for the clip, one index add, one xor-and-mask, one accumulation, on the
 *     whole tile at once. Any other lane takes the general gfin32, rolled over the row blocks.
 *   - head dW: an entry of a column that has head target terms (ycnt > 0, about 2 columns in 128) stores its csum value C
 *     in tgC at the target's slot (yfirst, unique per distinct target) instead, and KDWTgt finishes it exactly (gterm
 *     of C plus the target terms, gfin, digest, store); fast() masks such columns out of the digest, so that a warp
 *     does not leave the fast path for them.
 *   - GEXP calibration (mode 1) is EpDWCal, a separate kernel; mode 2 does nothing for matrices. */
#define NB_DIGM 0x9E3779B1u /* dig_term's index multiplier: idx NB_DIGM splits into a row and a column part mod 2^32 */
struct EpDW {
    GOut go; i64 gzs;
    /* head extra terms: positions sorted by target; column j has ycnt[j] of them from yfirst[j] */
    const int *ysorted, *yfirst, *ycnt; const i64 *gy; const int8_t *af8; const int *Eaf;
    int *tgC; /* [B][T][R]: C of the entries of target columns, at slot yfirst (head dW) */
    int T, d, eg, N;
    template <class L> static NB_CX int smem() { return sm_sz<u32>(8); }
    /* ST: store the gradients; t0 = -2 - GEXP - bm, bm the largest column exponent of the lane; mk: all ones for an
     * ordinary column, 0 for a target column or one beyond N */
    template <bool ST, class L> NB_DM void fast(const GemmP &g, int z, int r0, int n0, int w, int l, const FC (&t)[L::MI][L::NJ],
                                                const XT<L> &X, int t0, int bm, const u32 (&mk)[L::NJ][2], u32 (&da)[2][2]) const {
        const int gcl = gclipv(go.gclip), lo = 32768 - gcl, hi = 32768 + gcl;
        u32 ic[L::NJ][2];
        int sb[L::NJ][2];
        NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
            ic[nj][e] = (u32)EL_COL(w, l, nj, e) * NB_DIGM;
            sb[nj][e] = bm - X.b[nj][e];
        }
        NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
            const int r = EL_ROW(w, l, mi, 2 * h);
            if (r >= g.R) continue;
            const u32 ir = (go.base + (u32)r * (u32)g.N) * NB_DIGM, mr = nh_srl(NH_GFIN_M0, t0 - X.a[mi][h]);
            NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                const int gv = gfin_hi(t[mi][nj].x[2 * h + e], (int)nh_srl(mr, sb[nj][e]), lo, hi);
                da[h][e] += ((u32)gv ^ (ir + ic[nj][e])) & mk[nj][e];
                if (ST && mk[nj][e]) {
                    const i64 gi = (i64)r * g.N + EL_COL(w, l, nj, e);
                    if (go.G) go.G[(i64)z * gzs + gi] = gv - 32768;
                    gsum(go.S, go.s64, go.sgn, gi, gv - 32768);
                }
            }
        }
    }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        SmBump sb{sm};
        u32 *sdig = sb.take<u32>(8);
        TLOOP(L::NT, tid) if (tid < 8) sdig[tid] = 0;
        SYNC();
        if (go.mode != 0) return;
        WLOOP(L::NW, w) LLOOP(l) {
            /* digest lane of entry (r, c) is (base + r N + c) mod 8 = (base + 2 tg + e) mod 8 (N, n0 and the warp and
             * fragment column offsets are multiples of 8), so a lane accumulates two lanes only: da[e] */
            u32 da[2][2] = {{0, 0}, {0, 0}}; /* [row half][digest lane]: independent partial sums */
            XT<L> Xt;
            Xt.load(g, z, r0, n0, w, l);
            const int gcl = gclipv(go.gclip);
            int na[L::NJ][2];
            NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                const int c = EL_COL(w, l, nj, e);
                na[nj][e] = c >= g.N ? -1 : (ysorted ? ycnt[(i64)z * N + c] : 0); /* -1: beyond N */
            }
            int am = INT_MIN, bm = INT_MIN;
            NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) am = imax(am, Xt.a[mi][h]);
            NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) bm = imax(bm, Xt.b[nj][e]);
            const int t0 = -2 - go.gexp - bm;
            if (t0 >= am) {
                u32 mk[L::NJ][2];
                int tg = 0;
                NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    mk[nj][e] = na[nj][e] ? 0u : ~0u;
                    tg |= na[nj][e] > 0;
                }
                if (go.G || go.S) /* stores: the gradient output and/or the running sum */
                    fast<true, L>(g, z, r0, n0, w, l, res[WI][LI], Xt, t0, bm, mk, da);
                else
                    fast<false, L>(g, z, r0, n0, w, l, res[WI][LI], Xt, t0, bm, mk, da);
                if (tg) NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    if (na[nj][e] <= 0) continue;
                    int *const o = tgC + ((i64)z * T + yfirst[(i64)z * N + EL_COL(w, l, nj, e)]) * g.R;
                    NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                        const int r = EL_ROW(w, l, mi, 2 * h);
                        if (r < g.R) o[r] = EP_VAL(mi, nj, 2 * h + e);
                    }
                }
            } else NB_NOUNROLL for (int it = 0; it < L::MI; it++) { /* rolled (ep_rot: block 0 is row block it) */
                NB_UNROLL for (int h = 0; h < 2; h++) {
                    const int r = EL_ROW(w, l, it, 2 * h), ja = Xt.a[0][h] + go.gexp;
                    if (r >= g.R) continue;
                    const u32 ib = go.base + (u32)r * (u32)g.N;
                    NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                        const int c = EL_COL(w, l, nj, e), C = EP_VAL(0, nj, 2 * h + e);
                        if (na[nj][e] < 0) continue;
                        if (na[nj][e]) { /* head target column: finished by KDWTgt */
                            tgC[((i64)z * T + yfirst[(i64)z * N + c]) * g.R + r] = C;
                            continue;
                        }
                        const int gv = gfin32(C, ja + Xt.b[nj][e], gcl);
                        da[h][e] += dig_term(gv, ib + (u32)c);
                        if (go.G) go.G[(i64)z * gzs + (i64)r * g.N + c] = gv;
                        gsum(go.S, go.s64, go.sgn, (i64)r * g.N + c, gv);
                    }
                }
                ep_rot(res[WI][LI]);
                ep_rot(Xt.a);
            }
            NB_UNROLL for (int e = 0; e < 2; e++) {
                const u32 de = da[0][e] + da[1][e];
                if (de) sm_addu(&sdig[(go.base + 2 * (l & 3) + e) & 7], de);
            }
        }
        SYNC();
        TLOOP(L::NT, tid) if (tid < 8 && sdig[tid]) at_addu(&go.dig[8 * z + tid], sdig[tid]);
    }
};
/* GEXP calibration pass 1 of a weight gradient (go.mode = 1): the largest cal_val of the entries' asum, head target
 * terms included. */
struct EpDWCal : EpDW {
    template <class L> static NB_CX int smem() { return sm_sz<int>(1); }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)aux;
        int *scal = SmBump{sm}.take<int>(1);
        TLOOP(L::NT, tid) if (tid == 0) *scal = INT_MIN;
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            int cm = INT_MIN;
            XT<L> Xt;
            Xt.load(g, z, r0, n0, w, l);
            EL_FOR {
                int r = EL_ROW(w, l, mi, q), c = EL_COL(w, l, nj, q);
                if (r >= g.R || c >= g.N) continue;
                int C = EP_VAL(mi, nj, q), X = C ? Xt.at(mi, nj, q) : 0;
                int a0 = 0, na = 0;
                if (ysorted) {
                    na = ycnt[(i64)z * N + c];
                    a0 = na ? yfirst[(i64)z * N + c] : 0;
                }
                int M = C ? X + bl64((u64)iabs_(C)) : INT_MIN;
                for (int a = a0; a < a0 + na; a++) {
                    int t = ysorted[(i64)z * T + a] & 16383;
                    i64 zt = (i64)z * T + t, v = gy[zt] * af8[zt * d + r];
                    if (v) M = imax(M, eg + Eaf[zt] + bl64((u64)iabs_(v)));
                }
                if (M != INT_MIN) {
                    i64 S = C ? shf(C, M - 46 - X) : 0;
                    for (int a = a0; a < a0 + na; a++) {
                        int t = ysorted[(i64)z * T + a] & 16383;
                        i64 zt = (i64)z * T + t, v = gy[zt] * af8[zt * d + r];
                        if (v) S += shf(v, M - 46 - (eg + Eaf[zt]));
                    }
                    if (S) cm = imax(cm, cal_val(S, M - 46));
                }
            }
            if (cm != INT_MIN) sm_maxi(scal, cm);
        }
        SYNC();
        TLOOP(L::NT, tid) if (tid == 0 && *scal != INT_MIN && go.cal) at_maxi(go.cal, *scal);
    }
};
/* The head dW entries of target columns (EpDW left their C in tgC): F = gterm(C, X) + the target terms
 * gterm(g_y af8[t][r], eg + Eaf[t]) of every position t with target y, G = gfinal(F), digest and store. One CTA per
 * (sorted position s, attempt); only the first position of each target's run has work, one thread per row r. X =
 * rmxA[r] + rmxB[y] - Wd as in the product. */
struct KDWTgt {
    GOut go; i64 gzs;
    const int *ysorted, *ycnt, *tgC; const i64 *gy; const int8_t *af8; const int *Eaf;
    const int *rmxA, *rmxB; i64 rzs; /* row maxima of the product's operands, attempt z at + z rzs */
    int T, R, N, Wd, eg;
    NB_HDM void operator()(int s, int, int z) const {
        NB_SMEM u32 sdig[8];
        const int key = ysorted[(i64)z * T + s], y = key >> 14;
        const int first = key != INT_MAX && (s == 0 || (ysorted[(i64)z * T + s - 1] >> 14) != y);
        if (!first) return; /* uniform per CTA */
        const int na = ycnt[(i64)z * N + y], gcl = gclipv(go.gclip);
        TLOOP(256, tid) if (tid < 8) sdig[tid] = 0;
        SYNC();
        TLOOP(256, tid) for (int r = tid; r < R; r += 256) {
            const int C = tgC[((i64)z * T + s) * R + r];
            const int X = rmxA[(i64)z * rzs + r] + rmxB[(i64)z * rzs + y] - Wd;
            i64 F = gterm(C, C ? X : 0, go.gexp);
            for (int a = s; a < s + na; a++) {
                const int t = ysorted[(i64)z * T + a] & 16383;
                const i64 zt = (i64)z * T + t;
                F += gterm(gy[zt] * af8[zt * R + r], eg + Eaf[zt], go.gexp);
            }
            const int gv = gfinal(F, gcl);
            const u32 idx = go.base + (u32)r * (u32)N + (u32)y;
            sm_addu(&sdig[idx & 7], dig_term(gv, idx));
            if (go.G) go.G[(i64)z * gzs + (i64)r * N + y] = gv;
            gsum(go.S, go.s64, go.sgn, (i64)r * N + y, gv);
        }
        SYNC();
        TLOOP(256, tid) if (tid < 8 && sdig[tid]) at_addu(&go.dig[8 * z + tid], sdig[tid]);
    }
};

/* fc2 input gradient with the GELU derivative: dft = csum(dM, W8b_fc2) (main product), u = the fc1
 * output recomputed by the auxiliary one-chunk product a2 W8f_fc1 (plus bias), dut = (C D(u), X - 16); then the
 * 64-entry row blocks (fc1 dX operand), the 128-token column block (fc1 dW operand) and the bias terms. The tile's
 * columns lie in one segment (F is a multiple of 128). */
struct EpFc2Dx {
    const int16_t *b0, *b1; /* fc1t.b, fc1e.b */
    int F, T, N2, NB;
    int8_t *gU8; int *egU;   /* [B][T][2F], [B][T][2F/64] */
    int8_t *gUcT; int *egUc; /* [B][2F][T], [B][2F][NB] */
    GAcc ga0, ga1;           /* bias terms of fc1t.b (columns < F) and fc1e.b */
    i64 *dbg_dv; int *dbg_de; i64 *dbg_uv; int *dbg_ue; /* dft/dfe and dut/due entries [B][T][2F] */
    /* dut = (C D(u), X - 16) with u = asum(Pu, b) the recomputed fc1 output: the fused forms (asum_cb, req30,
     * gelu_D30) of asum2, gelu_in and gelu_D */
    NB_DM void ent(int C, int Pu, int b, int X, int Xu, i64 *v, int *e) const {
        if (!C) {
            *v = 0;
            *e = 0;
            return;
        }
        i64 uv;
        int ue, E30;
        asum_cb(Pu, Xu, b, &uv, &ue);
        const int x30 = req30(uv, ue, &E30);
        *v = (i64)C * gelu_D30(x30, E30);
        *e = *v ? X - 16 : 0;
    }
    /* staged tiles: rows [BM][BN] (ep_ro), columns [BN][BM] (h2_off) */
    /* with 128-column tiles (sm_80+) the auxiliary results are staged in shared memory, [element][thread] (no
     * conflicts), instead of rotating 64 more registers through the rolled sweep */
    template <class L> static NB_CX int aux_sm() { return L::BN == 128 ? L::MI * L::NJ * 4 * L::NT : 0; }
    template <class L> static NB_CX int smem() {
        return sm_sz<int>(L::BM * (L::BN / 64)) + sm_sz<int>(L::BN) + sm_sz<i64>(L::BN) + 2 * L::BM * L::BN +
               sm_sz<int>(aux_sm<L>());
    }
    /* Sweep 1 evaluates each entry once (asum, GELU'), takes its req candidates and bias term, and keeps the cut form
     * (cut_pack) in the result register; sweep 2 quantizes from it into the staged tiles, written as 16-byte vectors. A
     * lane whose recomputed fc1 outputs fit the common grid (u_grid), and whose bias terms are right shifts, takes the
     * 32-bit forms; other lanes, the calibration modes and the trace take the general ones, rolled. */
    template <class L> NB_DM void run(EP_ARGS) const {
        static_assert(L::WN <= 64 && 64 % L::WN == 0 && L::BN % 64 == 0, "row blocks");
        static_assert(L::BM == 128 && (L::BN == 128 || L::BN == 64), "staged tiles");
        SmBump sb{sm};
        int *sR = sb.take<int>(L::BM * (L::BN / 64)), *sC = sb.take<int>(L::BN); /* [block][row], [column] */
        i64 *sG = sb.take<i64>(L::BN);
        int8_t *stR = sb.take<int8_t>(L::BM * L::BN), *stC = sb.take<int8_t>(L::BM * L::BN);
        int *sAux = sb.take<int>(aux_sm<L>()); /* [(mi NJ + nj) 4 + q][thread] */
        enum { AUXSM = aux_sm<L>() > 0 };
        if (AUXSM) WLOOP(L::NW, w) LLOOP(l) NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int nj = 0; nj < L::NJ; nj++)
            NB_UNROLL for (int q = 0; q < 4; q++) sAux[((mi * L::NJ + nj) * 4 + q) * L::NT + w * 32 + l] = aux[WI][LI][mi][nj].x[q];
        const int seg = n0 >= F;
        const GAcc &ga = seg ? ga1 : ga0;
        TLOOP(L::NT, tid) {
            for (int i = tid; i < L::BM * (L::BN / 64); i += L::NT) sR[i] = INT_MIN;
            for (int i = tid; i < L::BN; i += L::NT) {
                sC[i] = INT_MIN;
                sG[i] = ga_zero(ga.mode);
            }
        }
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            const int blk = L::col(w, l, 0, 0) >> 6;
            XT<L> X, Xu;
            X.load(g, z, r0, n0, w, l);
            Xu.load(g.A2, g.B2, 0, g.R, g.N, z, r0, n0, w, l);
            int cm[L::NJ][2], bias[L::NJ][2]; /* column maxima; biases per column, loaded once */
            i64 gc[L::NJ][2];
            NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                const int c = EL_COL(w, l, nj, e);
                cm[nj][e] = INT_MIN;
                gc[nj][e] = ga_zero(ga.mode);
                bias[nj][e] = c >= g.N ? 0 : (c < F ? b0[c] : b1[c - F]);
            }
            const UGrid ug = u_grid(Xu, g.K2);
            /* the bias term of entry C D 2^(X - 16) is rsh(C D, -(X + GEXP)): never saturated from a shift of 1 on, since
             * |C D| < 2^48 */
            if (ug.ok && !dbg_dv && ga.mode == 0 && n0 + L::BN <= g.N && xt_hi(X) + ga.gexp <= -1) {
                int mc[L::NJ][2];
                NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    mc[nj][e] = ug.mc(Xu.b[nj][e]);
                    bias[nj][e] = ug.bias(bias[nj][e]);
                }
                /* rolled over the row blocks like the general path (ep_rot: block 0 is row block it): the whole tile at
                 * once needs more registers than the sums leave */
                NB_NOUNROLL for (int it = 0; it < L::MI; it++) {
                    NB_UNROLL for (int h = 0; h < 2; h++) {
                        const int mr = ug.mr(Xu.a[0][h]);
                        int m = INT_MIN;
                        NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                            const int q = 2 * h + e, C = EP_VAL(0, nj, q), x = X.at(0, nj, q);
                            const int Pu = AUXSM ? sAux[((it * L::NJ + nj) * 4 + q) * L::NT + w * 32 + l] : aux[WI][LI][0][nj].x[q];
                            const int D = gelu_Dg(Pu * mr * mc[nj][e] + bias[nj][e], ug.S, -16 - ug.g0);
                            int cq;
                            EP_VAL(0, nj, q) = cut_prod(C, D * 4096, 12, x - 16, &cq);
                            m = imax(m, cq);
                            cm[nj][e] = imax(cm[nj][e], cq);
                            const int sg = imin(-(x + ga.gexp), 62); /* an all-zero block: C = 0, the term is 0 */
                            gc[nj][e] += ((i64)C * D + ((i64)1 << (sg - 1))) >> sg;
                        }
                        if (m != INT_MIN) sm_maxi(&sR[blk * L::BM + L::row(w, l, it, 2 * h)], m);
                    }
                    ep_rot(res[WI][LI]);
                    if (!AUXSM) ep_rot(aux[WI][LI]);
                    ep_rot(X.a);
                    ep_rot(Xu.a);
                }
            } else NB_NOUNROLL for (int it = 0; it < L::MI; it++) { /* rolled over the row blocks (ep_rot: block 0 is row
                                                                      * block it; the auxiliary results are read from
                                                                      * shared memory, or rotate with the blocks) */
                int m[2] = {INT_MIN, INT_MIN};
                NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int q = 0; q < 4; q++) {
                    const int c = EL_COL(w, l, nj, q), C = EP_VAL(0, nj, q);
                    if (c >= g.N) {
                        EP_VAL(0, nj, q) = 0;
                        continue;
                    }
                    i64 v;
                    int e;
                    const int Pu = AUXSM ? sAux[((it * L::NJ + nj) * 4 + q) * L::NT + w * 32 + l] : aux[WI][LI][0][nj].x[q];
                    ent(C, Pu, bias[nj][q & 1], X.at(0, nj, q), Xu.at(0, nj, q), &v, &e);
                    if (dbg_dv) {
                        i64 o = ((i64)z * T + EL_ROW(w, l, it, q)) * N2 + c;
                        dbg_dv[o] = C;
                        dbg_de[o] = C ? X.at(0, nj, q) : 0;
                        dbg_uv[o] = v;
                        dbg_ue[o] = e;
                    }
                    int cq = 0;
                    EP_VAL(0, nj, q) = v ? req8_cut(v, e, &cq) : 0;
                    if (!v) continue;
                    m[q >> 1] = imax(m[q >> 1], cq);
                    cm[nj][q & 1] = imax(cm[nj][q & 1], cq);
                    const i64 gv = ga_val(ga, z * F + (c - seg * F), v, e);
                    if (ga.mode == 1)
                        gc[nj][q & 1] = gv > gc[nj][q & 1] ? gv : gc[nj][q & 1];
                    else
                        gc[nj][q & 1] += gv;
                }
                NB_UNROLL for (int h = 0; h < 2; h++)
                    if (m[h] != INT_MIN) sm_maxi(&sR[blk * L::BM + L::row(w, l, it, 2 * h)], m[h]);
                ep_rot(res[WI][LI]);
                if (!AUXSM) ep_rot(aux[WI][LI]);
                ep_rot(X.a);
                ep_rot(Xu.a);
            }
            NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                const int cl = L::col(w, l, nj, e);
                if (cm[nj][e] != INT_MIN) sm_maxi(&sC[cl], cm[nj][e]);
                if (ga.mode == 1)
                    sm_maxl(&sG[cl], gc[nj][e]);
                else if (gc[nj][e])
                    sm_addl(&sG[cl], gc[nj][e]);
            }
        }
        SYNC();
        WLOOP(L::NW, w) LLOOP(l) {
            const int blk = L::col(w, l, 0, 0) >> 6;
            const int rl = L::row(w, l, 0, 0), c0 = L::col(w, l, 0, 0), ra = ep_ro<L::BN>(rl, c0), ca = h2_off(c0, rl);
            int ec[L::NJ][2]; /* column exponents, loaded once */
            NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) ec[nj][e] = sC[L::col(w, l, nj, e)];
            NB_UNROLL for (int mi = 0; mi < L::MI; mi++) NB_UNROLL for (int h = 0; h < 2; h++) {
                const int E = sR[blk * L::BM + rl + 16 * mi + 8 * h];
                NB_UNROLL for (int nj = 0; nj < L::NJ; nj++) NB_UNROLL for (int e = 0; e < 2; e++) {
                    const int pk = EP_VAL(mi, nj, 2 * h + e);
                    stR[ep_ra<L::BN>(ra, mi, h, nj, e)] = (int8_t)cut_q(pk, E);
                    stC[ep_ca(ca, mi, h, nj, e)] = (int8_t)cut_q(pk, ec[nj][e]);
                }
            }
        }
        SYNC();
        TLOOP(L::NT, tid) {
            enum { RC = L::BN / 16 }; /* 16-byte chunks per staged row */
            for (int i = tid; i < L::BM * RC; i += L::NT) {
                const int rl = i / RC, ch = i % RC;
                if (n0 + ch * 16 >= g.N) continue;
                int v[4];
                ld_i4(v, stR + ep_ro<L::BN>(rl, ch * 16));
                st_i4(gU8 + ((i64)z * T + r0 + rl) * N2 + n0 + ch * 16, v);
            }
            for (int i = tid; i < L::BN * 8; i += L::NT) {
                const int cl = i >> 3, ch = i & 7;
                if (n0 + cl >= g.N) continue;
                int v[4];
                ld_i4(v, stC + h2_off(cl, ch * 16));
                st_i4(gUcT + ((i64)z * N2 + n0 + cl) * T + r0 + ch * 16, v);
            }
            for (int i = tid; i < L::BM * (L::BN / 64); i += L::NT) {
                const int b = i / L::BM, rl = i % L::BM;
                if (n0 + 64 * b < g.N)
                    egU[((i64)z * T + r0 + rl) * (N2 / 64) + n0 / 64 + b] = sR[i] == INT_MIN ? EDEAD : sR[i];
            }
            for (int i = tid; i < L::BN; i += L::NT) {
                if (n0 + i >= g.N) continue;
                egUc[((i64)z * N2 + n0 + i) * NB + r0 / 128] = sC[i] == INT_MIN ? EDEAD : sC[i];
                ga_put(ga, z * F + (n0 + i - seg * F), sG[i]);
            }
        }
    }
};

/* ======================================================================== verification binding
 * BLAKE3 of a message of at most 1024 bytes (one chunk; pow/ref/blake3_min.c's chunk_cv with the ROOT flag), for the
 * level-2 seed BLAKE3("nb-bind-a" || key || r0) on the device. */
NB_D u32 b3_rotr(u32 x, int n) { return (x >> n) | (x << (32 - n)); }
NB_D void b3_g(u32 *s, int a, int b, int c, int d, u32 mx, u32 my) {
    s[a] = s[a] + s[b] + mx;
    s[d] = b3_rotr(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = b3_rotr(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = b3_rotr(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = b3_rotr(s[b] ^ s[c], 7);
}
NB_D void b3_compress(u32 *cv, const uint8_t *blk, u32 blen, u32 flags) {
    const u32 IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
    const int P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    u32 m[16], s[16], t[16];
    for (int i = 0; i < 16; i++)
        m[i] = (u32)blk[4 * i] | ((u32)blk[4 * i + 1] << 8) | ((u32)blk[4 * i + 2] << 16) | ((u32)blk[4 * i + 3] << 24);
    for (int i = 0; i < 8; i++) {
        s[i] = cv[i];
        s[8 + i] = i < 4 ? IV[i] : 0;
    }
    s[12] = 0; /* chunk counter 0 */
    s[13] = 0;
    s[14] = blen;
    s[15] = flags;
    for (int r = 0; r < 7; r++) {
        b3_g(s, 0, 4, 8, 12, m[0], m[1]);
        b3_g(s, 1, 5, 9, 13, m[2], m[3]);
        b3_g(s, 2, 6, 10, 14, m[4], m[5]);
        b3_g(s, 3, 7, 11, 15, m[6], m[7]);
        b3_g(s, 0, 5, 10, 15, m[8], m[9]);
        b3_g(s, 1, 6, 11, 12, m[10], m[11]);
        b3_g(s, 2, 7, 8, 13, m[12], m[13]);
        b3_g(s, 3, 4, 9, 14, m[14], m[15]);
        if (r < 6) {
            for (int i = 0; i < 16; i++) t[i] = m[P[i]];
            for (int i = 0; i < 16; i++) m[i] = t[i];
        }
    }
    for (int i = 0; i < 8; i++) cv[i] = s[i] ^ s[i + 8];
}
NB_D void b3_small(const uint8_t *in, int len, uint8_t out[32]) {
    u32 cv[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
    int nb = len == 0 ? 1 : (len + 63) / 64;
    for (int b = 0; b < nb; b++) {
        uint8_t blk[64];
        int off = b * 64, bl = len - off < 64 ? len - off : 64;
        for (int i = 0; i < 64; i++) blk[i] = i < bl ? in[off + i] : 0;
        u32 fl = (b == 0 ? 1u : 0u) | (b == nb - 1 ? 2u | 8u : 0u); /* CHUNK_START, CHUNK_END | ROOT */
        b3_compress(cv, blk, (u32)bl, fl);
    }
    for (int i = 0; i < 8; i++)
        for (int k = 0; k < 4; k++) out[4 * i + k] = (uint8_t)(cv[i] >> (8 * k));
}
/* pos(seed, i, n) = floordiv(LE32(seed[4i .. 4i + 4]) n, 2^32) */
NB_D int b3_pos(const uint8_t *seed, int i, int n) {
    u32 u = (u32)seed[4 * i] | ((u32)seed[4 * i + 1] << 8) | ((u32)seed[4 * i + 2] << 16) | ((u32)seed[4 * i + 3] << 24);
    return (int)(((u64)u * (u64)n) >> 32);
}
/* X16[k] of the binding block of attempt z: u16 k of cbytes(a_{k >> 13}); the bound sum's chunks are stored
 * zero-padded to 4096 LE i32 entries (the reference's nh_bsum layout) */
NB_D u32 bind_x16(const int32_t *chunks, const int *apos, int k) {
    u32 v = (u32)chunks[(i64)apos[k >> 13] * 4096 + ((k & 8191) >> 1)];
    return (k & 1) ? (v >> 16) : (v & 0xffffu);
}
