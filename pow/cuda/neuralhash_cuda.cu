/* NeuralHash v1.1 attempt on a CUDA device (see neuralhash_cuda.h): the steps of nh_attempt() in
 * pow/ref/neuralhash.c as a sequence of fused kernels over a batch of attempts that share one resident model.
 *
 * Kernel map of one attempt (S6: T = 1024, d = 1024, V = 64128):
 *   setup        record sampling (host), tokens and mask bits, positions sorted by token and by target, dropout keep
 *                bits (ChaCha8 per 32 elements, packed), embedding (site 0) into the int32 residual h at res_e
 *   per layer    KLnF (LN1 and LN2 of one row,) -> qkv GEMM (one chunk) with the fused EpQkv (bias, req per
 *                head to Q30, rotary, q8/k8/v8 and their 128-token column copies) -> KAttnF (FlashAttention-style
 *                forward, o8 per (token, head)) -> o GEMM (csum, cz 64) with EpRes (term_{1+2l}) -> fc1 GEMM (trunk ||
 *                expert, one chunk) with EpGelu (GELU, f8 per 64-block) -> fc2 GEMM (csum over trunk || expert) with
 *                EpRes (term_{2+2l}, residual update, hmax)
 *   head         KLnF (LNf) -> head pass 1 GEMM (BN 128, EpHead1: per-chunk m_c, Z_c; logits never stored) ->
 *                KComb (m, Z, g_y) -> head pass 2 GEMM (EpHead2: soft part s as 1x128 row blocks and 128-token
 *                column blocks) -> head dX GEMM (csum over 501 chunks, EpHeadDx: exact centred target term) ->
 *                head dW GEMM (EpDW: gfin, digest; KDWTgt: the entries with exact target terms) -> KLnFB
 *   per layer    KRowQ/KColQ of drop(dh) -> fc2 dX GEMM with the auxiliary fc1 product (EpFc2Dx: GELU', row and
 *   backward     column blocks, fc1 bias terms) -> dW fc2t, fc2e -> fc1 dX GEMM (RAW) -> dW fc1t, fc1e -> o dX GEMM
 *                (RAW) -> dW o -> dO row/column blocks (Q16 planes) -> KAttnD (delta, P tile exponents) ->
 *                KAttnS, or KAttnSf and KAttnSp (dS tile exponents) -> KAttnV (dV) -> KAttnKQ (dK; dQ sums) -> KAttnQfin (dQ rows;
 *                these from KAttnD on over a few attempts at a time when P is stored, nbg_set_attn_group) ->
 *                qkv-gradient row/column blocks (+ qkv bias terms) -> qkv dX GEMM (RAW) -> dW qkv
 *                -> KLnB (LN1, LN2 backward, residual gradient, LN parameter terms)
 *   finish       KEmbG (embedding gradient), KGFin (every bias / LayerNorm gradient), digest, ticket (host)
 * Every gradient entry is rounded, clipped and folded into the digest where it is produced; nothing per attempt is
 * proportional to the parameter count except the optional gradient copy-back of tests and validators. */
#include "neuralhash_cuda.h"

#include <time.h>

#include <vector>

#ifdef __cplusplus
extern "C" {
#endif
#include "../ref/blake3_min.h"
#include "../ref/chacha8.h"
#ifdef __cplusplus
}
#endif
#include "nb_portable.cuh"
#include "nbg_gemm.cuh"
#include "nbg_attn.cuh"
#include "nbg_kernels.cuh"
#include "nbg_vectors.h"

#ifndef __CUDACC__
#include <pthread.h>
#endif

thread_local int g_nb_err = 0;
thread_local int g_nb_dry = 0;
thread_local size_t g_nb_bytes = 0;
#ifdef __CUDACC__
thread_local cudaStream_t g_nb_stream = 0;
std::recursive_mutex g_nb_dev_mtx;
int nb_emu_threads(void) { return 1; }
#else
static int g_emu_threads = -1;
int nb_emu_threads(void) {
    if (g_emu_threads < 0) {
        const char *e = getenv("NBG_EMU_THREADS");
        g_emu_threads = e ? atoi(e) : 1;
        if (g_emu_threads < 1) g_emu_threads = 1;
    }
    return g_emu_threads;
}
/* Worker threads with explicit 64 MB stacks: an emulated CTA keeps its register arrays (all lanes of all warps) on
 * the stack, a few hundred KB, beyond the default stack of secondary threads (512 KB on macOS). */
struct EmuJob {
    void (*fn)(void *, i64, i64);
    void *ctx;
    i64 a, b;
};
static void *emu_run(void *p) {
    EmuJob *j = (EmuJob *)p;
    j->fn(j->ctx, j->a, j->b);
    return NULL;
}
void nb_emu_parallel(i64 n, void (*fn)(void *, i64, i64), void *ctx) {
    int nt = nb_emu_threads();
    if (nt > n) nt = (int)n;
    std::vector<pthread_t> th((size_t)nt);
    std::vector<EmuJob> jobs((size_t)nt);
    std::vector<int> started((size_t)nt, 0);
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, (size_t)64 << 20);
    for (int k = 0; k < nt; k++) {
        jobs[k] = EmuJob{fn, ctx, n * k / nt, n * (k + 1) / nt};
        started[k] = pthread_create(&th[k], &at, emu_run, &jobs[k]) == 0;
        if (!started[k]) emu_run(&jobs[k]); /* no thread: run the range here */
    }
    pthread_attr_destroy(&at);
    for (int k = 0; k < nt; k++)
        if (started[k]) pthread_join(th[k], NULL);
}
#endif

static int clog2i(i64 n) { return bl64((u64)(n - 1)); }
/* Wd of a csum: 30 - bitlen(cz QA QB) - clog2(nq) */
static int wdof(int cz, i64 QA, i64 QB, int nq) { return 30 - bl64((u64)((i64)cz * QA * QB)) - clog2i(nq); }

/* ------------------------------------------------------------------ device data */
struct DevW {
    int K, N, kind;
    int16_t *w16;          /* [K][N] */
    int8_t *w8f; int *ewf; /* forward copy, transposed [N][K]; exponent per output column (EDEAD: all-zero column) */
    int8_t *w8b; int *ewb; /* backward copy [K][N]; exponent per input row (centred for the head) */
    i64 *wbar;             /* head: row means over the vocabulary */
};

struct nbg_model {
    const nh_profile *p;
    int dev;
    DevW *w;
    int *gexp;  /* host */
    int res_e;
    int32_t *rope_c, *rope_s;
    /* the lane file stays in host memory (memory-mapped by the caller); only each batch's records go to the device */
    const uint16_t *htok;
    const uint8_t *hmask;
    int N, mb;
    int state_ok, ds_ok, version;
    /* bumped by state and bound-sum uploads only: a running sum holds the attempts of one state and one bound sum, and
     * may mix lane files (a round's shares of every lane; a lane-file upload changes `version`, not this) */
    int sum_version;
    u32 dig_emb0[8]; /* digest lanes of an all-zero embedding gradient (emb is tensor 0, digest base 0) */
    int i_emb, i_lnfw, i_lnfb, i_head;
    /* verification binding: level, chunk count, the bound sum (host for level 1, device for level 2) */
    int bind_level, bind_n;    /* bind_n: the bound sum's leaves (n, or 2n with the signed sum; 0: empty) */
    const nh_bsum *bind_sum;   /* host copy (level-1 ticket chunks) */
    int32_t *d_sum;            /* device copy of the padded chunks (level 2) */
    size_t d_sum_n;
};

struct LBuf {
    int *xh, *sig, *Ex;
    int8_t *a1, *a2;
    int *Ea1, *Ea2;
    int8_t *q8, *k8, *v8;
    int *eq8, *ek8, *ev8;
    int8_t *qcT, *kcT;
    int *eqc, *ekc;
    i64 *mrow, *Zrow;
    int8_t *o8;
    int *eo8;
    int8_t *f8;
    int *ef8;
};

struct LIdx {
    int ln1w, ln1b, ln2w, ln2b, qkvw, qkvb, ow, ob, fc1tw, fc1tb, fc2tw, fc2b, fc1ew, fc1eb, fc2ew;
};

struct Dbg { /* trace buffers (one attempt) */
    i64 *qkv_v, *r_v, *x, *P, *dPv, *dSv, *ov, *att_v, *mlp_v, *u_v, *f_v, *s, *dft_v, *dut_v;
    int *qkv_e, *r_e, *dSe, *oe, *att_e, *mlp_e, *u_e, *f_e, *dft_e, *dut_e, *da2_e, *dO_e, *da1_e;
};

/* The products whose tile is chosen at run time, in the order of the letters of NBG_PTILE (one chunk) and NBG_CTILE
 * (chunked): qkv, fc1, head pass 1, head pass 2; o and fc2 forward, the layers' dX (fc1, qkv, o), head dX, the layers'
 * dW, head dW. (fc2 dX, with its auxiliary product, has one configuration per architecture class.) */
enum { PT_QKV = 0, PT_FC1, PT_HEAD1, PT_HEAD2, NPT };
enum { CT_FWD = 0, CT_DX, CT_HEAD_DX, CT_DW, CT_HEAD_DW, NCT };
#define NBG_PTILE_DEF "lllp"
#define NBG_CTILE_DEF "ccccc"

struct nbg_ctx {
    nbg_model *m;
    int own_model;
    const nh_profile *p;
    int dev, cc, ac, rg, kernel, timing, graph, Bcap; /* ac: architecture class (nbg_config.cuh); rg: raster group */
    int hdxb;            /* head dX: blocks of the reduction (NBG_HDX_BLOCKS; 0: by the size of the weights) */
    int dwbench, in_dwb; /* NBG_DW_BENCH (tests): time every weight-gradient product n times on the attempt's data */
    char ptile[NPT], ctile[NCT]; /* production tile of each product (NBG_PTILE, NBG_CTILE; tile_letters) */
    int T, d, V, L, H, F, D3, NB, NC, nsites, logT, eg, maxN;
    std::vector<void *> allocs;
    LBuf *lb;
    int *bj;
    uint16_t *stok; /* the batch's records (tokens), staged from the host lane file (fixed: graphs replay it) */
    uint8_t *smask;
    uint16_t *hstok; /* host staging, page-locked and allocated once per workspace: one packed copy per batch */
    uint8_t *hsmask;
    u32 *bkeys;
    int *tokz;
    unsigned char *inb;
    int *tsorted, *ysorted, *yfirst, *ycnt, *tgC;
    u32 *keepw;
    int *h;
    i64 *ta;
    int8_t *vcT;
    int *evc;
    int *rmxA, *rmxW0, *rmxW1, *rmx_gU, *rmx_gq, *rmx_gA;
    int8_t *af8;
    int *Eaf, *xhf, *sigf, *Exf;
    i64 *mcz, *mrowh, *Zrowh, *gy;
    int8_t *sx, *swT, *xcT;
    int *esx, *esw, *exc;
    i64 *dafv;
    int *dafe;
    int *dh, *Edh;
    int8_t *gA8, *gM8, *gAcT, *gMcT, *gU8, *gUcT, *fcT;
    int *egA, *egM, *egAc, *egMc, *egU, *egUc, *efc;
    int *da1, *da2, *dO;
    int8_t *do16, *docT;
    int *Edo, *edoc, *Ev, *De, *ep, *eds;
    i64 *Dv;
    int *dq, *EQK, *rmxP, *cmxdoc;
    u32 *Pr;
    uint16_t *Pst;   /* the stored P of attn_p attempts (attention backward; own allocation, see attn_p_set) */
    size_t Pst_cap;  /* its size (entries) */
    int attn_p, t64; /* attempts per stored-P launch group (0: every kernel recomputes P); t64 (tests): 64-bit logits */
    int *edh, afx;   /* upper ends of the dS exponent brackets; afx (tests): the exact form of every dS and delta term */
    i64 *acnt;       /* [AT_NCNT] fallback counters (builds with NBG_ATTN_STATS) */
    int8_t *gq8, *gqcT;
    int *egq, *egqc;
    i64 *gF, *gS;
    int *gM;
    u32 *dig;
    i64 *hmax, *rsat, *tsat, *rmaxp;
    int *cal, check;
    uint8_t *bkey; /* [B][32] raw keys (level-2 seed) */
    u32 *r0buf;    /* [B][8] */
    int *apos;     /* [B][8] level-2 chunk positions */
    /* per-lane tables (rebuilt when the lane changes) */
    int lane_tab;
    LIdx *li;
    int *touched;
    u32 *base;    /* host: digest base per tensor */
    int *goff;    /* host: column offset per tensor in the gradient pool (-1: not a pooled vector tensor) */
    int gtotal, ngt;
    int *t_off, *t_gexp, *t_ti;
    u32 *t_base;
    int **t_G, **t_cal;
    int **G;      /* device gradient buffers per tensor (one attempt), allocated on first use */
    int G_on;
    /* the running sum (nbg_sum_*): per tensor, i32 while s_bound (the sum of |sign| gclip over the summed attempts)
     * is at most INT32_MAX, i64 after that; allocated on first use */
    void **S;
    void **t_S;                 /* device: the pooled vector tensors' entries of S, for KGFin */
    uint8_t *s_touched;         /* host: tensors any summed attempt touched */
    int S_on, s64, s_sgn, s_res_e, s_version;
    i64 s_bound, s_count, s_hmax, s_attempts, s_gen; /* s_gen: changes whenever the S pointers or their width do */
    i64 s_limit;                /* the i32 bound: INT32_MAX (NBG_SUM_LIMIT lowers it in tests) */
    nh_trace_fn tr;
    void *trctx;
    Dbg dbg;
    int dbg_on;
    nbg_timing tm;
    const nbg_bind *bind;
#ifdef __CUDACC__
    cudaStream_t stream;
    cudaGraphExec_t gexec;
    int g_ok, g_n, g_lane, g_version, g_kernel;
    /* the batch size of the previous call: a graph is captured only for a size already run once without one, so that
     * every buffer of that size is allocated outside the capture (an allocation inside a capture fails: verification
     * calls of new sizes hit it on a test GPU). Mining keeps one size, so it is captured as before. */
    int g_seen_n;
    i64 g_gclip, g_sum; /* g_sum: the running-sum setting the graph was captured with (sum_key) */
#endif
};

/* Tile letters of n products: the defaults, overridden by env (one letter for every product, or one per product in
 * order; any other character keeps that product's default) */
static void tile_letters(char *t, int n, const char *def, const char *env, const char *allowed) {
    const int len = env ? (int)strlen(env) : 0;
    for (int i = 0; i < n; i++) {
        const char e = len == 1 ? env[0] : (i < len ? env[i] : '-');
        t[i] = strchr(allowed, e) && e ? e : def[i];
    }
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
static double tmark(nbg_ctx *c) {
    if (!c->timing) return 0;
    dsync();
    return now_ms();
}

extern "C" int nbg_device_count(void) {
#ifdef __CUDACC__
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
#else
    return 1;
#endif
}
extern "C" int nbg_device_cc(int device) {
#ifdef __CUDACC__
    cudaDeviceProp pr;
    if (cudaGetDeviceProperties(&pr, device) != cudaSuccess) return 0;
    return pr.major * 10 + pr.minor;
#else
    (void)device;
    return 0;
#endif
}
extern "C" int nbg_auto_kernel(int device) {
#ifdef __CUDACC__
    int cc = nbg_device_cc(device);
    return cc >= 75 ? NBG_KERNEL_TC : (cc >= 61 ? NBG_KERNEL_DP4A : -1);
#else
    (void)device;
    return NBG_KERNEL_DP4A;
#endif
}

/* The architecture class of the GEMM configurations (nbg_config.cuh) for compute capability cc; the host build
 * emulates class NBG_EMU_AC (default 0). */
static int nbg_arch_class(int cc) {
#ifdef __CUDACC__
    return nb_ac_of(cc);
#else
    (void)cc;
    const char *e = getenv("NBG_EMU_AC");
    int ac = e ? atoi(e) : 0;
    return ac >= 0 && ac <= 2 ? ac : -1;
#endif
}
/* Refuses a device whose per-CTA shared-memory opt-in limit is below what the class's kernels may use. 0: fits. */
static int nbg_check_device(int dev, int ac) {
#ifdef __CUDACC__
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return -1;
    if (optin < nb_ac_smem_max(ac)) {
        fprintf(stderr, "nbg: device %d allows %d bytes of shared memory per CTA; its kernels need up to %d\n", dev, optin,
                nb_ac_smem_max(ac));
        return -1;
    }
#else
    (void)dev;
    (void)ac;
#endif
    return 0;
}

#define DALLOC(ptr, type, n) ((ptr) = (type *)dmalloc(sizeof(type) * (size_t)(n)))

static int tidx(const nh_profile *p, int layer, int lane, const char *suffix) {
    char name[64];
    if (lane >= 0)
        snprintf(name, sizeof name, "l%d.x%d.%s", layer, lane, suffix);
    else
        snprintf(name, sizeof name, "l%d.%s", layer, suffix);
    return nh_tensor_index(p, name);
}

/* ------------------------------------------------------------------ the model */
extern "C" nbg_model *nbg_model_create(const nh_profile *p, int device) {
#ifdef __CUDACC__
    if (cudaSetDevice(device) != cudaSuccess) return NULL;
    if (nbg_auto_kernel(device) < 0) return NULL;
#endif
    if (p->T > 8192) return NULL; /* the in-shared-memory position sort (KSort) */
    if (p->d > 256 * LN_EPT) return NULL; /* LayerNorm forward: a row's entries in a CTA's registers */
    /* the Q14 rotary table: |entries| <= 2^14 keeps the rotated q, k values of the qkv epilogue within int32
     * (|a0 C - a1 S| <= (|a0| + |a1|) 2^14 with |a0|, |a1| <= Q30); a profile outside that bound is refused */
    for (int i = 0; i < p->T * 8; i++)
        if (p->rope_c[i] < -16384 || p->rope_c[i] > 16384 || p->rope_s[i] < -16384 || p->rope_s[i] > 16384) return NULL;
    g_nb_err = 0;
#ifdef __CUDACC__
    g_nb_stream = 0; /* uploads run on the per-thread default stream until a context sets its own */
#endif
    nbg_model *m = (nbg_model *)calloc(1, sizeof(nbg_model));
    m->p = p;
    m->dev = device;
    m->w = (DevW *)calloc((size_t)p->ntensors, sizeof(DevW));
    m->gexp = (int *)calloc((size_t)p->ntensors, sizeof(int));
    m->i_emb = nh_tensor_index(p, "emb");
    m->i_lnfw = nh_tensor_index(p, "lnf.w");
    m->i_lnfb = nh_tensor_index(p, "lnf.b");
    m->i_head = nh_tensor_index(p, "head");
    if (m->i_emb != 0 || m->i_lnfw < 0 || m->i_lnfb < 0 || m->i_head < 0) {
        free(m->w);
        free(m->gexp);
        free(m);
        return NULL;
    }
    for (int ti = 0; ti < p->ntensors; ti++) {
        const nh_tensor_info *t = &p->t[ti];
        DevW *w = &m->w[ti];
        w->K = t->K;
        w->N = t->N;
        w->kind = t->kind;
        size_t n = (size_t)t->K * t->N;
        DALLOC(w->w16, int16_t, n);
        if (t->kind == NH_MAT && ti != m->i_emb) {
            DALLOC(w->w8f, int8_t, n);
            DALLOC(w->ewf, int, t->N);
            DALLOC(w->w8b, int8_t, n);
            DALLOC(w->ewb, int, t->K);
            if (ti == m->i_head) DALLOC(w->wbar, i64, t->K);
        }
    }
    DALLOC(m->rope_c, int32_t, p->T * 8);
    DALLOC(m->rope_s, int32_t, p->T * 8);
    h2d(m->rope_c, p->rope_c, sizeof(int32_t) * p->T * 8);
    h2d(m->rope_s, p->rope_s, sizeof(int32_t) * p->T * 8);
#ifdef __CUDACC__
    /* the uploads above run on the per-thread default stream: finished before any context's stream uses them */
    if (!g_nb_dry) {
        std::lock_guard<std::recursive_mutex> dev_lock(g_nb_dev_mtx);
        if (cudaDeviceSynchronize() != cudaSuccess) NB_FAIL(cudaGetErrorString(cudaGetLastError()));
    }
#endif
    /* the digest of an all-zero embedding gradient (entries 0 .. V d - 1 of every attempt) */
    if (!g_nb_dry) {
        u32 n = (u32)p->t[0].K * (u32)p->t[0].N;
        for (u32 i = 0; i < n; i++) m->dig_emb0[i & 7] += dig_term(0, i);
    }
    if (g_nb_err) {
        nbg_model_destroy(m);
        return NULL;
    }
    return m;
}

extern "C" void nbg_model_destroy(nbg_model *m) {
    if (!m) return;
#ifdef __CUDACC__
    cudaSetDevice(m->dev);
#endif
    for (int ti = 0; ti < m->p->ntensors; ti++) {
        DevW *w = &m->w[ti];
        dfree(w->w16);
        dfree(w->w8f);
        dfree(w->ewf);
        dfree(w->w8b);
        dfree(w->ewb);
        dfree(w->wbar);
    }
    dfree(m->rope_c);
    dfree(m->rope_s);
    dfree(m->d_sum);
    free(m->w);
    free(m->gexp);
    free(m);
}

/* compute copies, one warp per column (forward copy) or row (backward copy): the smallest s >= 0 with
 * max |rshift(W, s)| <= 127, the copy rshift(W, s) and the exponent e_t - 8 + s (EDEAD for an all-zero line). */
NB_D int fit8(i64 mx, i64 mn) {
    int s = 0;
    while (iabs_(rsh(mx, s)) > 127 || iabs_(rsh(mn, s)) > 127) s++;
    return s;
}
struct KWCopy {
    const int16_t *w16;
    const i64 *wbar; /* backward copy of the head: centred rows */
    int K, N, et, fwd;
    int8_t *out;
    int *eo;
    NB_HDM void operator()(int bx, int, int) const {
        WLOOP(8, w) {
            const int line = bx * 8 + w, nl = fwd ? N : K, len = fwd ? K : N;
            if (line >= nl) continue;
            i64 pmx[NL], pmn[NL];
            LLOOP(l) {
                i64 mx = 0, mn = 0;
                for (int i = l; i < len; i += 32) {
                    i64 v = fwd ? w16[(i64)i * N + line] : (i64)w16[(i64)line * N + i] - (wbar ? wbar[line] : 0);
                    mx = v > mx ? v : mx;
                    mn = v < mn ? v : mn;
                }
                pmx[LI] = mx;
                pmn[LI] = -mn;
            }
            const i64 mx = w_maxl(pmx), mn = -w_maxl(pmn);
            const int s = fit8(mx, mn);
            LLOOP(l) {
                for (int i = l; i < len; i += 32) {
                    i64 v = fwd ? w16[(i64)i * N + line] : (i64)w16[(i64)line * N + i] - (wbar ? wbar[line] : 0);
                    out[(i64)line * len + i] = (int8_t)rsh(v, s);
                }
                if (l == 0) eo[line] = (mx || mn) ? et - 8 + s : EDEAD;
            }
        }
    }
};
struct KWbar { /* head row means: rdiv(sum_n W16[k][n], V) */
    const int16_t *w16;
    int K, N;
    i64 *wbar;
    NB_HDM void operator()(int bx, int, int) const {
        WLOOP(8, w) {
            const int k = bx * 8 + w;
            if (k >= K) continue;
            i64 ps[NL];
            LLOOP(l) {
                i64 s = 0;
                for (int n = l; n < N; n += 32) s += w16[(i64)k * N + n];
                ps[LI] = s;
            }
            const i64 s = w_suml(ps);
            LLOOP(l) if (l == 0) wbar[k] = rdiv_(s, N);
        }
    }
};

extern "C" int nbg_model_upload_state(nbg_model *m, const nh_state *s) {
#ifdef __CUDACC__
    if (cudaSetDevice(m->dev) != cudaSuccess) return -1;
    /* Model uploads have no owning worker stream. A previous context used on
     * this thread may already have been released by a different thread. */
    g_nb_stream = 0;
#endif
    const nh_profile *p = m->p;
    if (s->p->ntensors != p->ntensors) return -1;
    g_nb_err = 0;
    m->res_e = s->res_e;
    for (int ti = 0; ti < p->ntensors; ti++) {
        const nh_tensor_info *t = &p->t[ti];
        DevW &w = m->w[ti];
        h2d(w.w16, s->w[ti], (size_t)t->K * t->N * sizeof(int16_t));
        m->gexp[ti] = s->gexp[ti];
        if (!w.w8f) continue;
        if (w.wbar) nb_cta<256>((t->K + 7) / 8, 1, 1, KWbar{w.w16, t->K, t->N, w.wbar});
        nb_cta<256>((t->N + 7) / 8, 1, 1, KWCopy{w.w16, NULL, t->K, t->N, t->e, 1, w.w8f, w.ewf});
        nb_cta<256>((t->K + 7) / 8, 1, 1, KWCopy{w.w16, w.wbar, t->K, t->N, t->e, 0, w.w8b, w.ewb});
    }
    dsync();
    m->state_ok = !g_nb_err;
    m->version++;
    m->sum_version++; /* another state: a running sum is refused across it */
    return g_nb_err ? -1 : 0;
}

extern "C" int nbg_model_upload_dataset(nbg_model *m, const nh_dataset *ds) {
#ifdef __CUDACC__
    cudaSetDevice(m->dev);
#endif
    if (ds->T != m->p->T || ds->N < 1) return -1;
    /* §7.1: tokens index embedding rows and head columns (KEmb, KComb, the target counts): a lane file with a token
     * >= V is refused here, before any kernel can read out of bounds */
    for (size_t i = 0, n = (size_t)ds->N * (m->p->T + 1); i < n; i++)
        if (ds->tok[i] >= m->p->V) return -1;
    /* No device copy: the host view is kept (the caller keeps it valid until the model is destroyed or another lane
     * file is set) and every batch copies only its attempts' records to the device (nbg_run). A lane file of any size
     * then fits a card of any memory size. */
    m->htok = ds->tok;
    m->hmask = ds->mask;
    m->N = ds->N;
    m->mb = (m->p->T + 1 + 7) / 8;
    m->ds_ok = 1;
    m->version++;
    return 0;
}

/* ------------------------------------------------------------------ workspaces */
template <class T> static T *wal(nbg_ctx *c, size_t n) {
    void *p = dmalloc(sizeof(T) * (n ? n : 1));
    c->allocs.push_back(p);
    return (T *)p;
}

/* Entries of the stored P per head: 64-query blocks of 64 (qb + 1) keys per row (nbg_attn.cuh). */
static i64 attn_p_head(const nbg_ctx *c) { return (i64)2048 * (2 * c->NB) * (2 * c->NB + 1); }
/* The default launch group of the stored P: as many attempts as keep it within three quarters of the L2 cache (S6:
 * 17.8 MB per attempt; one on 32 MB, two on 48 MB), or 0 (recompute) when not even one fits or below sm_80, whose parts
 * have a few MB of L2. NBG_ATTN_P=n overrides it. The host build stores P for two attempts on class 0 and recomputes on
 * the others, so the tests cover both. */
static int attn_p_default(const nbg_ctx *c) {
    const char *e = getenv("NBG_ATTN_P");
    if (e && *e) return atoi(e) > 0 ? atoi(e) : 0;
    if (c->ac != 0) return 0;
#ifdef __CUDACC__
    cudaDeviceProp pr;
    if (cudaGetDeviceProperties(&pr, c->dev) != cudaSuccess) return 0;
    const i64 bytes = attn_p_head(c) * c->H * (i64)sizeof(uint16_t);
    return (int)((i64)pr.l2CacheSize / 4 * 3 / bytes);
#else
    return 2;
#endif
}
/* Sets the launch group (clamped to the batch; sm_61 always recomputes: the stored-P dK / dQ kernel needs more than its
 * 48 KB of shared memory), growing the buffer and dropping the captured graph. Returns the group in use, -1 on error. */
static int attn_p_set(nbg_ctx *c, int n) {
    n = c->ac == 2 || n < 0 ? 0 : (n < c->Bcap ? n : c->Bcap);
    const size_t need = (size_t)n * c->H * (size_t)attn_p_head(c);
#ifdef __CUDACC__
    if (!g_nb_dry) dsync();
    if (c->g_ok) cudaGraphExecDestroy(c->gexec);
    c->g_ok = 0;
#endif
    if (need > c->Pst_cap) {
        dfree(c->Pst);
        c->Pst_cap = 0;
        DALLOC(c->Pst, uint16_t, need);
        if (!c->Pst) {
            c->attn_p = 0;
            return -1;
        }
        c->Pst_cap = need;
    }
    return c->attn_p = n;
}

/* A knob that changes what a context computes or which path it takes (a test or benchmark switch): read only in the
 * builds of pow/cuda/build.sh (NBG_TEST_KNOBS). The node and the miners never define it, so their environment cannot
 * change a result or bypass the kernel path the caller chose. */
static const char *test_knob(const char *name) {
#ifdef NBG_TEST_KNOBS
    return getenv(name);
#else
    (void)name;
    return NULL;
#endif
}

static nbg_ctx *ctx_new(nbg_model *m, int own, int batch) {
    const nh_profile *p = m->p;
#ifdef __CUDACC__
    if (cudaSetDevice(m->dev) != cudaSuccess) return NULL;
#endif
    if (batch < 1) return NULL;
    g_nb_err = 0;
    nbg_ctx *c = new nbg_ctx();
    c->m = m;
    c->own_model = own;
    c->p = p;
    c->dev = m->dev;
    c->cc = nbg_device_cc(m->dev);
    c->ac = nbg_arch_class(c->cc);
    {
        const char *rge = getenv("NBG_RASTER");
        c->rg = rge && atoi(rge) > 0 ? atoi(rge) : 1;
    }
    if (c->ac < 0 || nbg_check_device(m->dev, c->ac)) {
        delete c;
        return NULL;
    }
    c->Bcap = batch;
    c->kernel = nbg_auto_kernel(m->dev);
    c->lane_tab = -1;
    {
        const char *dwe = test_knob("NBG_DW_BENCH"); /* timing only: the repeated products change the digest */
        c->dwbench = dwe ? atoi(dwe) : 0;
        const char *hb = getenv("NBG_HDX_BLOCKS");
        c->hdxb = hb && atoi(hb) > 0 ? atoi(hb) : 0;
        c->in_dwb = 0;
        const char *sl = test_knob("NBG_SUM_LIMIT"); /* tests: a smaller i32 bound of the running sum, to widen early */
        c->s_limit = sl && atoll(sl) > 0 && atoll(sl) < INT_MAX ? atoll(sl) : INT_MAX;
        const char *pt = getenv("NBG_PTILE"), *ct = getenv("NBG_CTILE");
        tile_letters(c->ptile, NPT, NBG_PTILE_DEF, pt, "lpn");
        tile_letters(c->ctile, NCT, NBG_CTILE_DEF, ct, "cn");
    }
    const char *env = test_knob("NBG_KERNEL");
    if (env && !strcmp(env, "dp4a")) nbg_set_kernel(c, NBG_KERNEL_DP4A);
    if (env && !strcmp(env, "tc")) nbg_set_kernel(c, NBG_KERNEL_TC);
#ifdef __CUDACC__
    env = getenv("NBG_GRAPH");
    c->graph = !(env && *env == '0');
    if (!g_nb_dry && cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking) != cudaSuccess) NB_FAIL("stream create");
    g_nb_stream = c->stream;
#endif
    const int T = p->T, d = p->d, V = p->V, L = p->L, H = d / 64, F = 2 * d, D3 = 3 * d, NB = T / 128, NC = V / 128;
    const int B = batch;
    c->T = T;
    c->d = d;
    c->V = V;
    c->L = L;
    c->H = H;
    c->F = F;
    c->D3 = D3;
    c->NB = NB;
    c->NC = NC;
    c->nsites = 2 * L + 1;
    c->logT = bl64((u64)T) - 1;
    c->eg = -24 - c->logT;
    c->maxN = V > D3 ? V : D3;
    if (F * 2 > c->maxN) c->maxN = 2 * F;
    const size_t Td = (size_t)T * d, TF2 = (size_t)T * 2 * F, BTd = (size_t)B * Td;
    c->lb = (LBuf *)calloc((size_t)L, sizeof(LBuf));
    for (int l = 0; l < L; l++) {
        LBuf *b = &c->lb[l];
        b->xh = wal<int>(c, BTd);
        b->sig = wal<int>(c, (size_t)B * T);
        b->Ex = wal<int>(c, (size_t)B * T);
        b->a1 = wal<int8_t>(c, BTd);
        b->a2 = wal<int8_t>(c, BTd);
        b->Ea1 = wal<int>(c, (size_t)B * T);
        b->Ea2 = wal<int>(c, (size_t)B * T);
        b->q8 = wal<int8_t>(c, BTd);
        b->k8 = wal<int8_t>(c, BTd);
        b->v8 = wal<int8_t>(c, BTd);
        b->eq8 = wal<int>(c, (size_t)B * H * T);
        b->ek8 = wal<int>(c, (size_t)B * H * T);
        b->ev8 = wal<int>(c, (size_t)B * H * T);
        b->qcT = wal<int8_t>(c, BTd);
        b->kcT = wal<int8_t>(c, BTd);
        b->eqc = wal<int>(c, (size_t)B * d * NB);
        b->ekc = wal<int>(c, (size_t)B * d * NB);
        b->mrow = wal<i64>(c, (size_t)B * H * T);
        b->Zrow = wal<i64>(c, (size_t)B * H * T);
        b->o8 = wal<int8_t>(c, BTd);
        b->eo8 = wal<int>(c, (size_t)B * T * H);
        b->f8 = wal<int8_t>(c, (size_t)B * TF2);
        b->ef8 = wal<int>(c, (size_t)B * T * (2 * F / 64));
    }
    c->bj = wal<int>(c, B);
    c->stok = wal<uint16_t>(c, (size_t)B * (T + 1));      /* this batch's records: tokens */
    c->smask = wal<uint8_t>(c, (size_t)B * ((T + 1 + 7) / 8)); /* and mask bits */
    if (!g_nb_dry) { /* the host side of the staging, reused by every batch of this workspace */
        size_t ht = sizeof(uint16_t) * (size_t)B * (T + 1), hm = (size_t)B * ((T + 1 + 7) / 8);
#ifdef __CUDACC__
        if (cudaHostAlloc((void **)&c->hstok, ht, cudaHostAllocDefault) != cudaSuccess) c->hstok = NULL;
        if (cudaHostAlloc((void **)&c->hsmask, hm, cudaHostAllocDefault) != cudaSuccess) c->hsmask = NULL;
#else
        c->hstok = (uint16_t *)malloc(ht);
        c->hsmask = (uint8_t *)malloc(hm);
#endif
        if (!c->hstok || !c->hsmask) NB_FAIL("host staging");
    }
    c->bkeys = wal<u32>(c, (size_t)B * c->nsites * 8);
    c->tokz = wal<int>(c, (size_t)B * (T + 1));
    c->inb = wal<unsigned char>(c, (size_t)B * T);
    c->tsorted = wal<int>(c, (size_t)B * T);
    c->ysorted = wal<int>(c, (size_t)B * T);
    c->yfirst = wal<int>(c, (size_t)B * V);
    c->ycnt = wal<int>(c, (size_t)B * V);
    c->tgC = wal<int>(c, (size_t)B * T * d); /* head dW: C of target-column entries, [B][T][d] */
    c->keepw = wal<u32>(c, (size_t)B * c->nsites * Td / 32);
    c->h = wal<int>(c, BTd);
    c->ta = wal<i64>(c, BTd);
    c->vcT = wal<int8_t>(c, BTd);
    c->evc = wal<int>(c, (size_t)B * d * NB);
    c->rmxA = wal<int>(c, (size_t)B * T);
    c->rmxW0 = wal<int>(c, (size_t)B * c->maxN);
    c->rmxW1 = wal<int>(c, (size_t)B * c->maxN);
    c->rmx_gU = wal<int>(c, (size_t)B * T);
    c->rmx_gq = wal<int>(c, (size_t)B * T);
    c->rmx_gA = wal<int>(c, (size_t)B * T);
    c->af8 = wal<int8_t>(c, BTd);
    c->Eaf = wal<int>(c, (size_t)B * T);
    c->xhf = wal<int>(c, BTd);
    c->sigf = wal<int>(c, (size_t)B * T);
    c->Exf = wal<int>(c, (size_t)B * T);
    c->mcz = wal<i64>(c, (size_t)B * T * NC * 2);
    c->mrowh = wal<i64>(c, (size_t)B * T);
    c->Zrowh = wal<i64>(c, (size_t)B * T);
    c->gy = wal<i64>(c, (size_t)B * T);
    c->sx = wal<int8_t>(c, (size_t)B * T * V);
    c->esx = wal<int>(c, (size_t)B * T * NC);
    c->swT = wal<int8_t>(c, (size_t)B * T * V);
    c->esw = wal<int>(c, (size_t)B * V * NB);
    c->xcT = wal<int8_t>(c, BTd);
    c->exc = wal<int>(c, (size_t)B * d * NB);
    c->dafv = wal<i64>(c, BTd);
    c->dafe = wal<int>(c, BTd);
    c->dh = wal<int>(c, BTd);
    c->Edh = wal<int>(c, (size_t)B * T);
    c->gA8 = wal<int8_t>(c, BTd);
    c->gM8 = wal<int8_t>(c, BTd);
    c->egA = wal<int>(c, (size_t)B * T * (d / 64));
    c->egM = wal<int>(c, (size_t)B * T * (d / 64));
    c->gAcT = wal<int8_t>(c, BTd);
    c->gMcT = wal<int8_t>(c, BTd);
    c->egAc = wal<int>(c, (size_t)B * d * NB);
    c->egMc = wal<int>(c, (size_t)B * d * NB);
    c->gU8 = wal<int8_t>(c, (size_t)B * TF2);
    c->egU = wal<int>(c, (size_t)B * T * (2 * F / 64));
    c->gUcT = wal<int8_t>(c, (size_t)B * TF2);
    c->egUc = wal<int>(c, (size_t)B * 2 * F * NB);
    c->fcT = wal<int8_t>(c, (size_t)B * TF2);
    c->efc = wal<int>(c, (size_t)B * 2 * F * NB);
    c->da1 = wal<int>(c, BTd);
    c->da2 = wal<int>(c, BTd);
    c->dO = wal<int>(c, BTd);
    c->do16 = wal<int8_t>(c, 2 * BTd);
    c->docT = wal<int8_t>(c, 2 * BTd);
    c->Edo = wal<int>(c, (size_t)B * H * T);
    c->edoc = wal<int>(c, (size_t)B * d * NB);
    c->Ev = wal<int>(c, (size_t)B * H * T);
    c->Dv = wal<i64>(c, (size_t)B * H * T);
    c->De = wal<int>(c, (size_t)B * H * T);
    c->ep = wal<int>(c, (size_t)B * H * NB * NB);
    c->eds = wal<int>(c, (size_t)B * H * NB * NB);
    c->dq = wal<int>(c, (size_t)B * T * D3);
    c->EQK = wal<int>(c, (size_t)B * T * 2 * H);
    c->rmxP = wal<int>(c, (size_t)B * H * NB);
    c->cmxdoc = wal<int>(c, (size_t)B * d);
    c->Pr = wal<u32>(c, (size_t)B * H * T * 2);
    {
        const char *te = getenv("NBG_ATTN_T64");
        c->t64 = te && *te == '1';
        te = getenv("NBG_ATTN_EXACT");
        c->afx = te && *te == '1';
        c->edh = wal<int>(c, (size_t)B * H * NB * NB);
#ifdef NBG_ATTN_STATS
        c->acnt = wal<i64>(c, AT_NCNT);
#endif
        attn_p_set(c, attn_p_default(c));
    }
    c->gq8 = wal<int8_t>(c, (size_t)B * T * D3);
    c->egq = wal<int>(c, (size_t)B * T * (D3 / 64));
    c->gqcT = wal<int8_t>(c, (size_t)B * T * D3);
    c->egqc = wal<int>(c, (size_t)B * D3 * NB);
    /* gradient pool of the vector tensors (biases, LayerNorm parameters) of one lane: L (3d + d + 2F + d + 4d) + 2d */
    size_t pool = (size_t)L * (D3 + d + 2 * F + d + 4 * d) + 2 * d;
    c->gF = wal<i64>(c, (size_t)B * pool);
    c->gS = wal<i64>(c, (size_t)B * pool);
    c->gM = wal<int>(c, (size_t)B * pool);
    c->dig = wal<u32>(c, (size_t)B * 8);
    c->hmax = wal<i64>(c, B);
    c->rsat = wal<i64>(c, B);
    c->tsat = wal<i64>(c, B);
    c->rmaxp = wal<i64>(c, B);
    c->bkey = wal<uint8_t>(c, (size_t)B * 32);
    c->r0buf = wal<u32>(c, (size_t)B * 8);
    c->apos = wal<int>(c, (size_t)B * 8);
    c->cal = wal<int>(c, p->ntensors);
    c->t_off = wal<int>(c, p->ntensors + 1);
    c->t_gexp = wal<int>(c, p->ntensors);
    c->t_ti = wal<int>(c, p->ntensors);
    c->t_base = wal<u32>(c, p->ntensors);
    c->t_G = wal<int *>(c, p->ntensors);
    c->t_cal = wal<int *>(c, p->ntensors);
    c->t_S = wal<void *>(c, p->ntensors);
    c->S = (void **)calloc((size_t)p->ntensors, sizeof(void *));
    c->s_touched = (uint8_t *)calloc((size_t)p->ntensors, 1);
    c->li = (LIdx *)calloc((size_t)L, sizeof(LIdx));
    c->touched = (int *)calloc((size_t)p->ntensors, sizeof(int));
    c->base = (u32 *)calloc((size_t)p->ntensors, sizeof(u32));
    c->goff = (int *)calloc((size_t)p->ntensors, sizeof(int));
    c->G = (int **)calloc((size_t)p->ntensors, sizeof(int *));
#ifdef __CUDACC__
    /* everything the set-up queued, on any stream, is finished before the first attempt */
    if (!g_nb_dry) {
        std::lock_guard<std::recursive_mutex> dev_lock(g_nb_dev_mtx);
        if (cudaDeviceSynchronize() != cudaSuccess) NB_FAIL(cudaGetErrorString(cudaGetLastError()));
    }
#endif
    if (g_nb_err) {
        nbg_destroy(c);
        return NULL;
    }
    return c;
}

extern "C" void nbg_destroy(nbg_ctx *c) {
    if (!c) return;
#ifdef __CUDACC__
    cudaSetDevice(c->dev);
    if (c->g_ok) cudaGraphExecDestroy(c->gexec);
    if (g_nb_stream == c->stream) g_nb_stream = 0; /* never keep a destroyed stream as the thread's stream */
    if (c->stream && !g_nb_dry) cudaStreamDestroy(c->stream);
#endif
    for (void *a : c->allocs) dfree(a);
#ifdef __CUDACC__
    if (c->hstok) cudaFreeHost(c->hstok);
    if (c->hsmask) cudaFreeHost(c->hsmask);
#else
    free(c->hstok);
    free(c->hsmask);
#endif
    dfree(c->Pst);
    if (c->G)
        for (int ti = 0; ti < c->p->ntensors; ti++) dfree(c->G[ti]);
    if (c->S)
        for (int ti = 0; ti < c->p->ntensors; ti++) dfree(c->S[ti]);
    free(c->S);
    free(c->s_touched);
    free(c->lb);
    free(c->li);
    free(c->touched);
    free(c->base);
    free(c->goff);
    free(c->G);
    if (c->own_model) nbg_model_destroy(c->m);
    delete c;
}

extern "C" nbg_ctx *nbg_create_shared_batch(nbg_model *m, int batch) { return m ? ctx_new(m, 0, batch) : NULL; }
extern "C" nbg_ctx *nbg_create_shared(nbg_model *m) { return nbg_create_shared_batch(m, 1); }
extern "C" nbg_ctx *nbg_create(const nh_profile *p, int device) {
    nbg_model *m = nbg_model_create(p, device);
    if (!m) return NULL;
    nbg_ctx *c = ctx_new(m, 1, 1);
    if (!c) nbg_model_destroy(m);
    return c;
}
extern "C" int nbg_upload_state(nbg_ctx *c, const nh_state *s) { return nbg_model_upload_state(c->m, s); }
extern "C" int nbg_upload_dataset(nbg_ctx *c, const nh_dataset *ds) { return nbg_model_upload_dataset(c->m, ds); }
extern "C" void nbg_set_timing(nbg_ctx *c, int on) { c->timing = on; }
extern "C" void nbg_get_timing(const nbg_ctx *c, nbg_timing *t) { *t = c->tm; }
extern "C" int nbg_set_graph(nbg_ctx *c, int on) {
    int o = c->graph;
    c->graph = on;
    return o;
}
extern "C" int nbg_set_attn_group(nbg_ctx *c, int attempts) {
    if (attempts < 0) return c->attn_p;
#ifdef __CUDACC__
    cudaSetDevice(c->dev);
    g_nb_stream = c->stream;
#endif
    g_nb_err = 0;
    return attn_p_set(c, attempts);
}
extern "C" void nbg_set_trace(nbg_ctx *c, nh_trace_fn fn, void *ctx) {
    c->tr = fn;
    c->trctx = ctx;
}
extern "C" int nbg_model_upload_bind(nbg_model *m, const nbg_bind *b) {
#ifdef __CUDACC__
    if (cudaSetDevice(m->dev) != cudaSuccess) return -1;
    /* Model uploads have no owning worker stream. A previous context used on
     * this thread may already have been released by a different thread. */
    g_nb_stream = 0;
#endif
    g_nb_err = 0;
    m->bind_level = b ? b->level : 0;
    m->bind_n = 0;
    m->bind_sum = NULL;
    if (m->bind_level < 0 || m->bind_level > 2) return -1;
    if (b && b->bsum && b->bsum->nleaves > 0 && m->bind_level > 0) {
        if (b->bsum->nleaves > INT_MAX / 8192) return -1;
        m->bind_n = (int)b->bsum->nleaves;
        m->bind_sum = b->bsum;
        if (m->bind_level >= 2) {
            size_t ne = (size_t)m->bind_n * 4096;
            if (ne != m->d_sum_n) { /* the device buffer is reused while the shape is unchanged */
                dfree(m->d_sum);
                DALLOC(m->d_sum, int32_t, ne);
                m->d_sum_n = ne;
            }
            if (g_nb_err) return -1;
            h2d(m->d_sum, b->bsum->chunk, sizeof(int32_t) * ne);
            dsync();
        }
    }
    m->version++;
    m->sum_version++; /* another bound sum changes the gradients: a running sum is refused across it */
    return g_nb_err ? -1 : 0;
}
extern "C" int nbg_upload_bind(nbg_ctx *c, const nbg_bind *b) { return nbg_model_upload_bind(c->m, b); }
extern "C" int nbg_set_kernel(nbg_ctx *c, int kernel) {
    if (kernel == NBG_KERNEL_AUTO) kernel = nbg_auto_kernel(c->dev);
#ifdef __CUDACC__
    if ((kernel == NBG_KERNEL_TC && c->cc < 75) || (kernel == NBG_KERNEL_DP4A && c->cc < 61) ||
        (kernel != NBG_KERNEL_TC && kernel != NBG_KERNEL_DP4A))
        return -1;
#else
    if (kernel == NBG_KERNEL_PORTABLE) kernel = NBG_KERNEL_DP4A;
    if (kernel != NBG_KERNEL_TC && kernel != NBG_KERNEL_DP4A) return -1;
#endif
    c->kernel = kernel;
    return kernel;
}
extern "C" int nbg_get_kernel(const nbg_ctx *c) { return c->kernel; }

/* ------------------------------------------------------------------ per-lane tables */
static void lane_tables(nbg_ctx *c, int lane) {
    if (c->lane_tab == lane) return;
    const nh_profile *p = c->p;
    for (int l = 0; l < c->L; l++) {
        LIdx &x = c->li[l];
        x.ln1w = tidx(p, l, -1, "ln1.w");
        x.ln1b = tidx(p, l, -1, "ln1.b");
        x.ln2w = tidx(p, l, -1, "ln2.w");
        x.ln2b = tidx(p, l, -1, "ln2.b");
        x.qkvw = tidx(p, l, -1, "qkv.w");
        x.qkvb = tidx(p, l, -1, "qkv.b");
        x.ow = tidx(p, l, -1, "o.w");
        x.ob = tidx(p, l, -1, "o.b");
        x.fc1tw = tidx(p, l, -1, "fc1t.w");
        x.fc1tb = tidx(p, l, -1, "fc1t.b");
        x.fc2tw = tidx(p, l, -1, "fc2t.w");
        x.fc2b = tidx(p, l, -1, "fc2.b");
        x.fc1ew = tidx(p, l, lane, "fc1e.w");
        x.fc1eb = tidx(p, l, lane, "fc1e.b");
        x.fc2ew = tidx(p, l, lane, "fc2e.w");
    }
    u32 idx = 0;
    int off = 0, k = 0;
    int *h_off = (int *)malloc(sizeof(int) * (p->ntensors + 1)), *h_ti = (int *)malloc(sizeof(int) * p->ntensors);
    u32 *h_base = (u32 *)malloc(sizeof(u32) * p->ntensors);
    for (int ti = 0; ti < p->ntensors; ti++) {
        const nh_tensor_info *t = &p->t[ti];
        c->touched[ti] = t->lane < 0 || t->lane == lane;
        c->base[ti] = idx;
        c->goff[ti] = -1;
        if (!c->touched[ti]) continue;
        idx += (u32)t->K * (u32)t->N;
        if (t->kind != NH_MAT) {
            c->goff[ti] = off;
            h_off[k] = off;
            h_ti[k] = ti;
            h_base[k] = c->base[ti];
            off += t->N;
            k++;
        }
    }
    h_off[k] = off;
    c->gtotal = off;
    c->ngt = k;
    h2d(c->t_off, h_off, sizeof(int) * (k + 1));
    h2d(c->t_ti, h_ti, sizeof(int) * k);
    h2d(c->t_base, h_base, sizeof(u32) * k);
    dsync();
    free(h_off);
    free(h_ti);
    free(h_base);
    c->lane_tab = lane;
}

/* ------------------------------------------------------------------ launch helpers */
/* One product on the context's kernel path and architecture class. KIND = a plain configuration (one chunk, CKT = 0;
 * GK_PL needs class 0's shared memory and becomes GK_P elsewhere) or a chunked one (CKT = cz / 64); KIND = AUX = -1:
 * the fc2 input gradient (configuration C with the sums parked in shared memory on class 0, C64 with the auxiliary
 * accumulators in registers otherwise). */
template <int BK, int AC, int KIND, int CKT, int AUX, int RK, class Epi> static void gemm_go(const GemmP &g, const Epi &ep) {
    constexpr int KD = KIND >= 0 ? (KIND == GK_PL && AC != 0 ? (int)GK_P : KIND) : (AC == 0 ? GK_C : GK_C64);
    constexpr int AX = AUX >= 0 ? AUX : (AC == 0 ? 1 : 2);
    typedef KGemm<BK, AC, KD, CKT, AX, Epi, RK> KG;
    typedef GCfg<AC, KD> Cfg;
    nb_cta_dyn<Cfg::NT, Cfg::MINB>(gemm_ctas<Cfg>(g), 1, 1, KG::SMEM, KG{g, ep});
}
/* The raster group of a product with nz attempts and BN-column tiles: with a large A (beyond about a third of a
 * consumer card's L2) every column tile of a row tile runs together, so A is read from DRAM once; else rg */
static int raster_group(const GemmP &g, int nz, int BN, int rg) {
    const i64 abytes = (i64)g.R * g.K * nz;
    return abytes > ((i64)16 << 20) ? (g.N + BN - 1) / BN : rg;
}
template <int KIND, int CKT, int AUX, int RK, class Epi> static void gemm(nbg_ctx *c, GemmP g, const Epi &ep, int nz) {
    const int kd = KIND >= 0 ? (KIND == GK_PL && c->ac != 0 ? (int)GK_P : KIND) : (c->ac == 0 ? GK_C : GK_C64);
    const int BN = nb_gbn(kd), KT = nb_gkt(c->ac, kd), cz = CKT * GT_KT; /* the configuration's tile and k-tile */
    const char *bad = NULL;
    if (g.N % 64 || g.K % GT_KT || (CKT ? g.cz != cz : g.cz != 0) || (AUX && g.K2 % GT_KT))
        bad = "bad product shape";
    else if (g.A.mode)
        bad = "A operand split";
    else if ((g.B.mode == 1 && g.B.split % 64) || (g.B.mode == 2 && g.B.split % nb_imax(cz, KT)))
        bad = "B segment split not tile-aligned";
    else if (CKT && RK != (g.B.rmx ? 1 : (g.B.mode == 2 ? 2 : 0)))
        bad = "chunk alignment form (RK) does not match the B operand";
    if (bad) {
        char msg[128];
        snprintf(msg, sizeof msg, "%s: %d x %d x %d, cz %d", bad, g.R, g.N, g.K, g.cz);
        NB_FAIL(msg);
        return;
    }
    g.nz = nz;
    if (!g.rg) g.rg = raster_group(g, nz, BN, c->rg); /* a product may set its own */
    const int bk = c->kernel == NBG_KERNEL_TC;
    switch (c->ac * 2 + bk) {
    case 0: gemm_go<0, 0, KIND, CKT, AUX, RK>(g, ep); break;
    case 1: gemm_go<1, 0, KIND, CKT, AUX, RK>(g, ep); break;
    case 2: gemm_go<0, 1, KIND, CKT, AUX, RK>(g, ep); break;
    case 3: gemm_go<1, 1, KIND, CKT, AUX, RK>(g, ep); break;
    case 4: gemm_go<0, 2, KIND, CKT, AUX, RK>(g, ep); break;
    default: NB_FAIL("tensor-core path on architecture class 2");
    }
}
/* The production tile of each product, chosen by its letter. One-chunk products: l 128 x 256 (GK_PL; GK_P below sm_80),
 * p 128 x 128, n two 4-warp CTAs per SM (128 x 64 for qkv and fc1, 64 x 128 for head pass 1). Head pass 2, whose
 * statistics span 128 rows, runs on 128 x 128: its epilogue does not fit the registers the large tile leaves, so that
 * variant is only compiled in measurement builds (NBG_H2_PL). Chunked products: c 128 x 128 (GK_C), n 128 x 64 with two
 * CTAs per SM (GK_CN). The tile never changes a result: it only decides which CTA computes an entry. */
template <class Epi> static void gemm_p64(nbg_ctx *c, int pt, const GemmP &g, const Epi &ep, int nz) { /* 64-column units */
    switch (c->ptile[pt]) {
    case 'p': gemm<GK_P, 0, 0, 0>(c, g, ep, nz); break;
    case 'n': gemm<GK_PN, 0, 0, 0>(c, g, ep, nz); break;
    default: gemm<GK_PL, 0, 0, 0>(c, g, ep, nz);
    }
}
static void gemm_head1(nbg_ctx *c, const GemmP &g, const EpHead1 &ep, int nz) { /* row statistics of 128 columns */
    switch (c->ptile[PT_HEAD1]) {
    case 'p': gemm<GK_P, 0, 0, 0>(c, g, ep, nz); break;
    case 'n': gemm<GK_PM, 0, 0, 0>(c, g, ep, nz); break;
    default: gemm<GK_PL, 0, 0, 0>(c, g, ep, nz);
    }
}
static void gemm_head2(nbg_ctx *c, const GemmP &g, const EpHead2 &ep, int nz) { /* 128 x 128 blocks */
#ifdef NBG_H2_PL
    if (c->ptile[PT_HEAD2] == 'l') {
        gemm<GK_PL, 0, 0, 0>(c, g, ep, nz);
        return;
    }
#endif
    gemm<GK_P, 0, 0, 0>(c, g, ep, nz);
}
template <int CKT, int RK, class Epi> static void gemm_c(nbg_ctx *c, int ct, const GemmP &g, const Epi &ep, int nz) {
    if (c->ctile[ct] == 'n')
        gemm<GK_CN, CKT, 0, RK>(c, g, ep, nz);
    else
        gemm<GK_C, CKT, 0, RK>(c, g, ep, nz);
}

/* attention kernels (K1: tensor-core path, K0: dp4a): NT threads per CTA, MINB resident CTAs per SM (the register
 * budget), dyn bytes of dynamic shared memory */
template <int NT, int MINB, class K1, class K0> static void attn(nbg_ctx *c, int gx, int nz, const AttnP &a, int dyn = 0) {
    if (c->kernel == NBG_KERNEL_TC) {
        if (dyn)
            nb_cta_dyn<NT, MINB>(gx, a.H, nz, dyn, K1{a});
        else
            nb_cta_mb<NT, MINB>(gx, a.H, nz, K1{a});
    } else {
        if (dyn)
            nb_cta_dyn<NT, MINB>(gx, a.H, nz, dyn, K0{a});
        else
            nb_cta_mb<NT, MINB>(gx, a.H, nz, K0{a});
    }
}
/* the backward parameters of the attempts from z on (the stored P is one buffer, reused by every launch group) */
static AttnP attn_from(AttnP a, int z) {
    if (!z) return a;
    const i64 s = z, HT = (i64)a.H * a.T, dN = (i64)a.d * a.NB, hN = (i64)a.H * a.NB;
    a.q8 += s * a.Td;
    a.k8 += s * a.Td;
    a.v8 += s * a.Td;
    a.eq8 += s * HT;
    a.ek8 += s * HT;
    a.ev8 += s * HT;
    a.qcT += s * a.Td;
    a.kcT += s * a.Td;
    a.eqc += s * dN;
    a.ekc += s * dN;
    a.mrow += s * HT;
    a.Zrow += s * HT;
    a.do16 += 2 * s * a.Td;
    a.Edo += s * HT;
    a.docT += 2 * s * a.Td;
    a.edoc += s * dN;
    a.Ev += s * HT;
    a.Dv += s * HT;
    a.De += s * HT;
    a.ep += s * hN * a.NB;
    a.eds += s * hN * a.NB;
    a.edh += s * hN * a.NB;
    a.dq += 3 * s * a.Td;
    a.EQK += 2 * s * HT;
    a.rmxP += s * hN;
    a.cmxdoc += s * a.d;
    a.Pr += 2 * s * HT;
    if (a.rmaxp) a.rmaxp += s;
    return a; /* the trace arrays hold one attempt: never used with z > 0 */
}
/* the same for kernels with a trace variant (tr: the trace arrays are set; the trace variants, which only test builds
 * run, keep 2 CTAs per SM: their stores need more registers) */
template <int NT, int MINB, template <int, int> class K>
static void attn_tr(nbg_ctx *c, int gx, int nz, const AttnP &a, int tr) {
    if (c->kernel == NBG_KERNEL_TC) {
        if (tr)
            nb_cta_mb<NT, 2>(gx, a.H, nz, K<1, 1>{a});
        else
            nb_cta_mb<NT, MINB>(gx, a.H, nz, K<1, 0>{a});
    } else {
        if (tr)
            nb_cta_mb<NT, 2>(gx, a.H, nz, K<0, 1>{a});
        else
            nb_cta_mb<NT, MINB>(gx, a.H, nz, K<0, 0>{a});
    }
}
/* largest exponent of each row r over its chunks q (EDEAD-padded tables): out[z * ozs + r] */
static void rowmax(int nz, int R, int nq, const int *e, i64 ezs, int er, int eq, int *out, i64 ozs) {
    nb_for((i64)nz * R, NB_LAMBDA(i64 i) {
        int z = (int)(i / R), r = (int)(i % R), m = EDEAD;
        for (int q = 0; q < nq; q++) m = imax(m, e[(i64)z * ezs + (i64)r * er + (i64)q * eq]);
        out[(i64)z * ozs + r] = m;
    });
}
static Opnd op_act(const int8_t *x, i64 zs, int ld, const int *e, i64 ezs, int er, int eq, const int *rmx, i64 rzs) {
    Opnd o;
    memset(&o, 0, sizeof o);
    o.p0 = x;
    o.ld0 = ld;
    o.zs0 = zs;
    o.e0 = e;
    o.er = er;
    o.eq = eq;
    o.ezs = ezs;
    o.rmx = rmx;
    o.rzs = rzs;
    return o;
}
static Opnd op_wf(const DevW &a, const DevW *b, int mode) { /* forward copies; mode 1: N-split, 2: K-split */
    Opnd o;
    memset(&o, 0, sizeof o);
    o.p0 = a.w8f;
    o.ld0 = a.K;
    o.e0 = a.ewf;
    o.er = 1;
    if (b) {
        o.mode = mode;
        o.p1 = b->w8f;
        o.ld1 = b->K;
        o.e1 = b->ewf;
        o.split = mode == 1 ? a.N : a.K;
    }
    return o;
}
static Opnd op_wb(const DevW &a, const DevW *b, int mode) { /* backward copies [K][N]: rows are output columns */
    Opnd o;
    memset(&o, 0, sizeof o);
    o.p0 = a.w8b;
    o.ld0 = a.N;
    o.e0 = a.ewb;
    o.er = 1;
    if (b) {
        o.mode = mode;
        o.p1 = b->w8b;
        o.ld1 = b->N;
        o.e1 = b->ewb;
        o.split = mode == 1 ? a.K : a.N;
    }
    return o;
}

static GOut gout(nbg_ctx *c, int ti, int mode, i64 gclip) {
    GOut g;
    memset(&g, 0, sizeof g);
    g.G = c->G_on ? c->G[ti] : NULL;
    g.dig = c->dig;
    g.cal = mode ? c->cal + ti : NULL;
    g.base = c->base[ti];
    g.gexp = c->m->gexp[ti];
    g.mode = mode;
    g.gclip = gclip;
    g.S = c->S_on ? c->S[ti] : NULL;
    g.s64 = c->s64;
    g.sgn = c->s_sgn;
    return g;
}
static GAcc gacc(nbg_ctx *c, int ti, int mode) {
    GAcc a;
    size_t o = (size_t)c->Bcap * c->goff[ti];
    a.F = c->gF + o;
    a.M = c->gM + o;
    a.S = c->gS + o;
    a.mode = mode;
    a.gexp = c->m->gexp[ti];
    return a;
}

/* Weight gradient of tensor ti: A = cblk copy of the input [K][T] (exponents [K][NB]), B = cblk copy of dY [N][T]. */
static void dw(nbg_ctx *c, int nz, int ti, const int8_t *A, i64 azs, const int *eA, i64 eazs, int K,
               const int8_t *Bm, i64 bzs, const int *eB, i64 ebzs, int N, int mode, i64 gclip, const EpDW *proto) {
    const int T = c->T, NB = c->NB;
    if (c->dwbench > 0 && !c->graph && !c->in_dwb && mode == 0) {
        /* tests (NBG_DW_BENCH=n with NBG_GRAPH=0): this product on the attempt's real operands, n times with the
         * epilogue returning at once (mode 2: main loop, prologue and launch) and n times in full (mode 0); the digest
         * is then not valid */
        c->in_dwb = 1;
        for (int pass = 0; pass < 2; pass++) {
            dsync();
            const double t0 = now_ms();
            for (int i = 0; i < c->dwbench; i++)
                dw(c, nz, ti, A, azs, eA, eazs, K, Bm, bzs, eB, ebzs, N, pass ? 0 : 2, gclip, proto);
            dsync();
            const double ms = (now_ms() - t0) / c->dwbench;
            const double tops = 2.0 * K * N * (double)T * nz / (ms * 1e-3) / 1e12;
            fprintf(stderr, "dwbench tensor %d: %d x %d x %d, %d attempts, %s: %.3f ms (%.1f TOPS)\n", ti, K, N, T, nz,
                    pass ? "full epilogue" : "main loop only", ms, tops);
        }
        c->in_dwb = 0;
    }
    if (N % 8) { /* EpDW's digest-lane rule needs N % 8 == 0 (every v1.1 profile has it) */
        NB_FAIL("dW with N % 8 != 0");
        return;
    }
    rowmax(nz, K, NB, eA, eazs, NB, 1, c->rmxW0, c->maxN);
    rowmax(nz, N, NB, eB, ebzs, NB, 1, c->rmxW1, c->maxN);
    GemmP g;
    memset(&g, 0, sizeof g);
    g.R = K;
    g.N = N;
    g.K = T;
    g.cz = 128;
    g.Wd = wdof(128, Q8, Q8, NB);
    g.A = op_act(A, azs, T, eA, eazs, NB, 1, c->rmxW0, c->maxN);
    g.B = op_act(Bm, bzs, T, eB, ebzs, NB, 1, c->rmxW1, c->maxN);
    EpDW ep;
    if (proto)
        ep = *proto;
    else
        memset(&ep, 0, sizeof ep);
    ep.go = gout(c, ti, mode, gclip);
    ep.gzs = 0;
    ep.T = T;
    ep.d = c->d;
    ep.eg = c->eg;
    ep.N = N;
    const int ct = proto ? CT_HEAD_DW : CT_DW; /* only the head passes a prototype */
    if (mode == 1) { /* GEXP calibration: its own epilogue (the production one stays small) */
        EpDWCal cal;
        memset(&cal, 0, sizeof cal);
        (EpDW &)cal = ep;
        gemm_c<2, 1>(c, ct, g, cal, nz);
        return;
    }
    ep.tgC = ep.ysorted ? c->tgC : NULL;
    gemm_c<2, 1>(c, ct, g, ep, nz);
    if (ep.ysorted && mode == 0) { /* the head dW entries of target columns */
        KDWTgt k;
        memset(&k, 0, sizeof k);
        k.go = ep.go;
        k.gzs = ep.gzs;
        k.ysorted = ep.ysorted;
        k.ycnt = ep.ycnt;
        k.tgC = c->tgC;
        k.gy = ep.gy;
        k.af8 = ep.af8;
        k.Eaf = ep.Eaf;
        k.rmxA = c->rmxW0;
        k.rmxB = c->rmxW1;
        k.rzs = c->maxN;
        k.T = T;
        k.R = K;
        k.N = N;
        k.Wd = g.Wd;
        k.eg = c->eg;
        nb_cta<256>(T, 1, nz, k);
    }
}

/* cblk copy of an int8 activation [T][N] with per-(token, 64-block) or per-token exponents -> out [N][T], eo [N][NB] */
static void colq_act(nbg_ctx *c, int nz, const int8_t *x, i64 zs, int ld, const int *ex, i64 ezs, int et, int nbk,
                     int N, int8_t *out, int *eo) {
    KColT<SrcAct8, 8> k;
    memset(&k, 0, sizeof k);
    k.s = SrcAct8{x, zs, ld, ex, ezs, et, nbk};
    k.T = c->T;
    k.N = N;
    k.NB = c->NB;
    k.out = out;
    k.ozs = (i64)N * c->T;
    k.eo = eo;
    k.ezs = (i64)N * c->NB;
    nb_cta<256>((N + 31) / 32, c->NB, nz, k);
}

/* ------------------------------------------------------------------ trace (tests) */
struct TBuf {
    std::vector<uint8_t> b;
    void i64v(i64 v) {
        for (int i = 0; i < 8; i++) b.push_back((uint8_t)((u64)v >> (8 * i)));
    }
    void ent(i64 v, int e) {
        if (!v)
            e = 0;
        else
            while (!(v & 1)) {
                v /= 2;
                e++;
            }
        i64v(v);
        for (int i = 0; i < 4; i++) b.push_back((uint8_t)((u32)e >> (8 * i)));
    }
};
static void tr_emit(nbg_ctx *c, const char *name, int layer, TBuf &t) {
    std::vector<uint8_t> all(name, name + strlen(name));
    all.insert(all.end(), t.b.begin(), t.b.end());
    uint8_t h[32];
    blake3_hash(all.data(), all.size(), h);
    c->tr(c->trctx, name, layer, h);
}
template <class T> static std::vector<T> dl(const T *d, size_t n) {
    std::vector<T> v(n);
    d2h(v.data(), d, sizeof(T) * n);
    return v;
}
static void tr_i32(nbg_ctx *c, const char *name, int layer, const int *d, size_t n) {
    if (!c->tr) return;
    auto v = dl(d, n);
    TBuf t;
    for (size_t i = 0; i < n; i++) t.i64v(v[i]);
    tr_emit(c, name, layer, t);
}
static void tr_i64(nbg_ctx *c, const char *name, int layer, const i64 *d, size_t n) {
    if (!c->tr) return;
    auto v = dl(d, n);
    TBuf t;
    for (size_t i = 0; i < n; i++) t.i64v(v[i]);
    tr_emit(c, name, layer, t);
}
static void tr_ents(nbg_ctx *c, const char *name, int layer, const i64 *dv, const int *de, size_t n) {
    if (!c->tr) return;
    auto v = dl(dv, n);
    auto e = dl(de, n);
    TBuf t;
    for (size_t i = 0; i < n; i++) t.ent(v[i], e[i]);
    tr_emit(c, name, layer, t);
}
static void tr_ents32(nbg_ctx *c, const char *name, int layer, const int *dv, const int *de, size_t n) {
    if (!c->tr) return;
    auto v = dl(dv, n);
    auto e = dl(de, n);
    TBuf t;
    for (size_t i = 0; i < n; i++) t.ent(v[i], e[i]);
    tr_emit(c, name, layer, t);
}
/* int8 rows [T][n] with one exponent per row */
static void tr_q8rows(nbg_ctx *c, const char *name, int layer, const int8_t *dq, const int *dE, int T, int n) {
    if (!c->tr) return;
    auto q = dl(dq, (size_t)T * n);
    auto E = dl(dE, (size_t)T);
    TBuf t;
    for (int r = 0; r < T; r++)
        for (int k = 0; k < n; k++) t.ent(q[(size_t)r * n + k], E[r]);
    tr_emit(c, name, layer, t);
}
/* entries [T][d] hashed head by head (each head [t][c]) */
static void tr_heads(nbg_ctx *c, const char *name, int layer, const std::vector<i64> &v, const std::vector<int> &e) {
    const int T = c->T, d = c->d, H = c->H;
    TBuf t;
    for (int h = 0; h < H; h++)
        for (int r = 0; r < T; r++)
            for (int k = 0; k < 64; k++) t.ent(v[(size_t)r * d + h * 64 + k], e[(size_t)r * d + h * 64 + k]);
    tr_emit(c, name, layer, t);
}
/* (i, j <= i) arrays [H][T][T] */
static void tr_tri(nbg_ctx *c, const char *name, int layer, const i64 *dv, const int *de, const std::vector<int> *eA,
                   const std::vector<int> *eB) {
    const int T = c->T, H = c->H;
    auto v = dl(dv, (size_t)H * T * T);
    std::vector<int> e;
    if (de) e = dl(de, (size_t)H * T * T);
    TBuf t;
    for (int h = 0; h < H; h++)
        for (int i = 0; i < T; i++)
            for (int j = 0; j <= i; j++) {
                size_t o = ((size_t)h * T + i) * T + j;
                if (de)
                    t.ent(v[o], e[o]);
                else if (eA)
                    t.ent(v[o], (*eA)[(size_t)h * T + i] + (*eB)[(size_t)h * T + j]);
                else
                    t.i64v(v[o]);
            }
    tr_emit(c, name, layer, t);
}

static void dbg_alloc(nbg_ctx *c) {
    const size_t T = c->T, d = c->d, H = c->H, F2 = 2 * c->F, V = c->V;
    Dbg &b = c->dbg;
    DALLOC(b.qkv_v, i64, T * 3 * d);
    DALLOC(b.qkv_e, int, T * 3 * d);
    DALLOC(b.r_v, i64, 2 * T * d);
    DALLOC(b.r_e, int, 2 * T * d);
    DALLOC(b.x, i64, H * T * T);
    DALLOC(b.P, i64, H * T * T);
    DALLOC(b.dPv, i64, H * T * T);
    DALLOC(b.dSv, i64, H * T * T);
    DALLOC(b.dSe, int, H * T * T);
    DALLOC(b.ov, i64, T * d);
    DALLOC(b.oe, int, T * d);
    DALLOC(b.att_v, i64, T * d);
    DALLOC(b.att_e, int, T * d);
    DALLOC(b.mlp_v, i64, T * d);
    DALLOC(b.mlp_e, int, T * d);
    DALLOC(b.u_v, i64, T * F2);
    DALLOC(b.u_e, int, T * F2);
    DALLOC(b.f_v, i64, T * F2);
    DALLOC(b.f_e, int, T * F2);
    DALLOC(b.s, i64, T * V);
    DALLOC(b.dft_v, i64, T * F2);
    DALLOC(b.dft_e, int, T * F2);
    DALLOC(b.dut_v, i64, T * F2);
    DALLOC(b.dut_e, int, T * F2);
    DALLOC(b.da2_e, int, T * d);
    DALLOC(b.dO_e, int, T * d);
    DALLOC(b.da1_e, int, T * d);
    c->dbg_on = 1;
}
static void dbg_free(nbg_ctx *c) {
    void **p = (void **)&c->dbg;
    for (size_t i = 0; i < sizeof(Dbg) / sizeof(void *); i++) dfree(p[i]);
    memset(&c->dbg, 0, sizeof c->dbg);
    c->dbg_on = 0;
}
/* split [T][2F] entries into two [T][F] hashes */
static void tr_split(nbg_ctx *c, const char *n0, const char *n1, int layer, const i64 *dv, const int *de) {
    if (!c->tr) return;
    const size_t T = c->T, F = c->F;
    auto v = dl(dv, T * 2 * F);
    auto e = dl(de, T * 2 * F);
    for (int s = 0; s < 2; s++) {
        TBuf t;
        for (size_t r = 0; r < T; r++)
            for (size_t k = 0; k < F; k++) t.ent(v[r * 2 * F + s * F + k], e[r * 2 * F + s * F + k]);
        tr_emit(c, s ? n1 : n0, layer, t);
    }
}

/* ------------------------------------------------------------------ the batch: one launch sequence */
struct RunArgs {
    int n, lane, gmode; /* gmode: 0 normal, 1 / 2 GEXP calibration passes */
    i64 gclip;
};

static void layer_forward(nbg_ctx *c, int l, const RunArgs &ra) {
    const nh_profile *p = c->p;
    const nbg_model *m = c->m;
    const int n = ra.n, T = c->T, d = c->d, H = c->H, F = c->F, D3 = c->D3, NB = c->NB;
    const LIdx &x = c->li[l];
    LBuf &b = c->lb[l];
    const i64 Td = (i64)T * d, TF2 = (i64)T * 2 * F;
    const DevW *W = m->w;
    const int EH = m->res_e;
    double t0 = tmark(c);
    /* norms */
    {
        KLnF k;
        memset(&k, 0, sizeof k);
        k.h = c->h;
        k.EH = EH;
        k.T = T;
        k.d = d;
        k.nrows = n * T;
        k.nout = 2;
        k.g0 = W[x.ln1w].w16;
        k.b0 = W[x.ln1b].w16;
        k.g1 = W[x.ln2w].w16;
        k.b1 = W[x.ln2b].w16;
        k.o0 = b.a1;
        k.o1 = b.a2;
        k.E0 = b.Ea1;
        k.E1 = b.Ea2;
        k.xh = b.xh;
        k.sig = b.sig;
        k.Ex = b.Ex;
        nb_cta<256>((n * T + 7) / 8, 1, 1, k);
    }
    if (c->tr) {
        tr_q8rows(c, "a1", l, b.a1, b.Ea1, T, d);
        tr_q8rows(c, "a2", l, b.a2, b.Ea2, T, d);
    }
    /* qkv */
    {
        GemmP g;
        memset(&g, 0, sizeof g);
        g.R = T;
        g.N = D3;
        g.K = d;
        g.A = op_act(b.a1, Td, d, b.Ea1, T, 1, 0, NULL, 0);
        g.B = op_wf(W[x.qkvw], NULL, 0);
        EpQkv ep;
        memset(&ep, 0, sizeof ep);
        ep.bias = W[x.qkvb].w16;
        ep.rope_c = m->rope_c;
        ep.rope_s = m->rope_s;
        ep.T = T;
        ep.d = d;
        ep.H = H;
        ep.NB = NB;
        ep.q8 = b.q8;
        ep.k8 = b.k8;
        ep.v8 = b.v8;
        ep.eq8 = b.eq8;
        ep.ek8 = b.ek8;
        ep.ev8 = b.ev8;
        ep.qcT = b.qcT;
        ep.kcT = b.kcT;
        ep.vcT = c->vcT;
        ep.eqc = b.eqc;
        ep.ekc = b.ekc;
        ep.evc = c->evc;
        if (c->dbg_on) {
            ep.dbg_v = c->dbg.qkv_v;
            ep.dbg_e = c->dbg.qkv_e;
            ep.dbg_r = c->dbg.r_v;
            ep.dbg_re = c->dbg.r_e;
        }
        gemm_p64(c, PT_QKV, g, ep, n);
    }
    double t1 = tmark(c);
    if (c->tr) {
        tr_ents(c, "qkv", l, c->dbg.qkv_v, c->dbg.qkv_e, (size_t)T * D3);
        auto rv = dl(c->dbg.r_v, 2 * (size_t)Td);
        auto re = dl(c->dbg.r_e, 2 * (size_t)Td);
        std::vector<i64> v0(rv.begin(), rv.begin() + Td), v1(rv.begin() + Td, rv.end());
        std::vector<int> e0(re.begin(), re.begin() + Td), e1(re.begin() + Td, re.end());
        tr_heads(c, "qr", l, v0, e0);
        tr_heads(c, "kr", l, v1, e1);
    }
    /* attention forward */
    AttnP a;
    memset(&a, 0, sizeof a);
    a.T = T;
    a.d = d;
    a.H = H;
    a.NB = NB;
    a.B = n;
    a.Td = Td;
    a.WdPV = wdof(128, Q8, Q8, NB);
    a.t32 = c->t64 ? INT_MIN : AT_T32;
    a.q8 = b.q8;
    a.k8 = b.k8;
    a.v8 = b.v8;
    a.eq8 = b.eq8;
    a.ek8 = b.ek8;
    a.ev8 = b.ev8;
    a.vcT = c->vcT;
    a.evc = c->evc;
    a.o8 = b.o8;
    a.eo8 = b.eo8;
    a.mrow = b.mrow;
    a.Zrow = b.Zrow;
    if (c->dbg_on) {
        a.dbg_x = c->dbg.x;
        a.dbg_ov = c->dbg.ov;
        a.dbg_oe = c->dbg.oe;
    }
    attn_tr<AT_NT4, AT_MB4, KAttnF>(c, 2 * NB, n, a, a.dbg_x != NULL);
    double t2 = tmark(c);
    if (c->tr) {
        tr_tri(c, "x", l, c->dbg.x, NULL, NULL, NULL);
        tr_i64(c, "m", l, b.mrow, (size_t)H * T);
        tr_i64(c, "Z", l, b.Zrow, (size_t)H * T);
        tr_heads(c, "o", l, dl(c->dbg.ov, (size_t)Td), dl(c->dbg.oe, (size_t)Td));
    }
    /* o projection: att term */
    rowmax(n, T, H, b.eo8, (i64)T * H, H, 1, c->rmxA, T);
    {
        GemmP g;
        memset(&g, 0, sizeof g);
        g.R = T;
        g.N = d;
        g.K = d;
        g.cz = 64;
        g.Wd = wdof(64, Q8, Q8, H);
        g.A = op_act(b.o8, Td, d, b.eo8, (i64)T * H, H, 1, c->rmxA, T);
        g.B = op_wf(W[x.ow], NULL, 0);
        EpRes ep;
        memset(&ep, 0, sizeof ep);
        ep.bias = W[x.ob].w16;
        ep.keepw = c->keepw + (size_t)(1 + 2 * l) * Td / 32;
        ep.kzs = (i64)c->nsites * Td / 32;
        ep.EH = EH;
        ep.ks = p->keep_scale;
        ep.kh = p->keep_shift;
        ep.T = T;
        ep.d = d;
        ep.ta = c->ta;
        ep.hmax = c->hmax;
        ep.rsat = c->rsat;
        ep.tsat = c->tsat;
        if (c->dbg_on) {
            ep.dbg_v = c->dbg.att_v;
            ep.dbg_e = c->dbg.att_e;
        }
        gemm_c<1, 0>(c, CT_FWD, g, ep, n);
    }
    if (c->tr) tr_ents(c, "att", l, c->dbg.att_v, c->dbg.att_e, (size_t)Td);
    /* fc1 (trunk || expert) and GELU */
    {
        GemmP g;
        memset(&g, 0, sizeof g);
        g.R = T;
        g.N = 2 * F;
        g.K = d;
        g.A = op_act(b.a2, Td, d, b.Ea2, T, 1, 0, NULL, 0);
        g.B = op_wf(W[x.fc1tw], &W[x.fc1ew], 1);
        EpGelu ep;
        memset(&ep, 0, sizeof ep);
        ep.b0 = W[x.fc1tb].w16;
        ep.b1 = W[x.fc1eb].w16;
        ep.F = F;
        ep.T = T;
        ep.N2 = 2 * F;
        ep.f8 = b.f8;
        ep.ef8 = b.ef8;
        if (c->dbg_on) {
            ep.dbg_uv = c->dbg.u_v;
            ep.dbg_ue = c->dbg.u_e;
            ep.dbg_fv = c->dbg.f_v;
            ep.dbg_fe = c->dbg.f_e;
        }
        gemm_p64(c, PT_FC1, g, ep, n);
    }
    if (c->tr) {
        tr_split(c, "ut", "ue", l, c->dbg.u_v, c->dbg.u_e);
        tr_split(c, "ft", "fe", l, c->dbg.f_v, c->dbg.f_e);
    }
    /* fc2 (trunk ; expert) and the residual update */
    rowmax(n, T, 2 * F / 64, b.ef8, (i64)T * (2 * F / 64), 2 * F / 64, 1, c->rmxA, T);
    {
        GemmP g;
        memset(&g, 0, sizeof g);
        g.R = T;
        g.N = d;
        g.K = 2 * F;
        g.cz = 64;
        g.Wd = wdof(64, Q8, Q8, 2 * F / 64);
        g.A = op_act(b.f8, TF2, 2 * F, b.ef8, (i64)T * (2 * F / 64), 2 * F / 64, 1, c->rmxA, T);
        g.B = op_wf(W[x.fc2tw], &W[x.fc2ew], 2);
        EpRes ep;
        memset(&ep, 0, sizeof ep);
        ep.bias = W[x.fc2b].w16;
        ep.keepw = c->keepw + (size_t)(2 + 2 * l) * Td / 32;
        ep.kzs = (i64)c->nsites * Td / 32;
        ep.EH = EH;
        ep.ks = p->keep_scale;
        ep.kh = p->keep_shift;
        ep.T = T;
        ep.d = d;
        ep.ta = c->ta;
        ep.h = c->h;
        ep.r0d = (l == 0 && m->bind_level >= 2) ? c->r0buf : NULL;
        ep.hmax = c->hmax;
        ep.rsat = c->rsat;
        ep.tsat = c->tsat;
        if (c->dbg_on) {
            ep.dbg_v = c->dbg.mlp_v;
            ep.dbg_e = c->dbg.mlp_e;
        }
        gemm_c<1, 2>(c, CT_FWD, g, ep, n);
    }
    double t3 = tmark(c);
    if (c->tr) {
        tr_ents(c, "mlp", l, c->dbg.mlp_v, c->dbg.mlp_e, (size_t)Td);
        tr_i32(c, "h", l, c->h, (size_t)Td);
    }
    if (c->timing) {
        c->tm.attn_fwd += t2 - t1;
        c->tm.lin_fwd += (t1 - t0) + (t3 - t2);
    }
}

static void head(nbg_ctx *c, const RunArgs &ra) {
    const nbg_model *m = c->m;
    const DevW *W = m->w;
    const int n = ra.n, T = c->T, d = c->d, V = c->V, NB = c->NB, NC = c->NC;
    const i64 Td = (i64)T * d;
    const int ih = m->i_head;
    double t0 = tmark(c);
    {
        KLnF k;
        memset(&k, 0, sizeof k);
        k.h = c->h;
        k.EH = m->res_e;
        k.T = T;
        k.d = d;
        k.nrows = n * T;
        k.nout = 1;
        k.g0 = W[m->i_lnfw].w16;
        k.b0 = W[m->i_lnfb].w16;
        k.o0 = c->af8;
        k.E0 = c->Eaf;
        k.xh = c->xhf;
        k.sig = c->sigf;
        k.Ex = c->Exf;
        nb_cta<256>((n * T + 7) / 8, 1, 1, k);
    }
    if (c->tr) tr_q8rows(c, "af", -1, c->af8, c->Eaf, T, d);
    GemmP g;
    memset(&g, 0, sizeof g);
    g.R = T;
    g.N = V;
    g.K = d;
    g.A = op_act(c->af8, Td, d, c->Eaf, T, 1, 0, NULL, 0);
    g.B = op_wf(W[ih], NULL, 0);
    gemm_head1(c, g, EpHead1{c->mcz, T, NC}, n);
    {
        KComb k;
        memset(&k, 0, sizeof k);
        k.mcz = c->mcz;
        k.af8 = c->af8;
        k.Eaf = c->Eaf;
        k.w8f = W[ih].w8f;
        k.ewf = W[ih].ewf;
        k.tokz = c->tokz;
        k.inb = c->inb;
        k.mrow = c->mrowh;
        k.Zrow = c->Zrowh;
        k.gy = c->gy;
        k.T = T;
        k.d = d;
        k.NC = NC;
        k.nrows = n * T;
        k.eg = c->eg;
        nb_cta<256>((n * T + 7) / 8, 1, 1, k);
    }
    {
        EpHead2 ep;
        memset(&ep, 0, sizeof ep);
        ep.mrow = c->mrowh;
        ep.Zrow = c->Zrowh;
        ep.tokz = c->tokz;
        ep.inb = c->inb;
        ep.T = T;
        ep.V = V;
        ep.NC = NC;
        ep.NB = NB;
        ep.eg = c->eg;
        ep.sx = c->sx;
        ep.esx = c->esx;
        ep.swT = c->swT;
        ep.esw = c->esw;
        if (c->dbg_on) ep.dbg_s = c->dbg.s;
        gemm_head2(c, g, ep, n);
    }
    double t1 = tmark(c);
    if (c->tr) {
        tr_i64(c, "mc_Zc", -1, c->mcz, (size_t)T * NC * 2);
        tr_i64(c, "m", -1, c->mrowh, (size_t)T);
        tr_i64(c, "Z", -1, c->Zrowh, (size_t)T);
        tr_i64(c, "s", -1, c->dbg.s, (size_t)T * V);
        tr_i64(c, "g_y", -1, c->gy, (size_t)T);
    }
    /* d_af = soft part through the centred copy + exact target term */
    rowmax(n, T, NC, c->esx, (i64)T * NC, NC, 1, c->rmxA, T);
    {
        GemmP h;
        memset(&h, 0, sizeof h);
        h.R = T;
        h.N = d;
        h.K = V;
        h.cz = 128;
        h.Wd = wdof(128, Q8, Q8, NC);
        EpHeadDx ep;
        memset(&ep, 0, sizeof ep);
        ep.w16 = W[ih].w16;
        ep.wbar = W[ih].wbar;
        ep.tokz = c->tokz;
        ep.inb = c->inb;
        ep.gy = c->gy;
        ep.T = T;
        ep.d = d;
        ep.V = V;
        ep.eg = c->eg;
        ep.ehead = c->p->t[ih].e;
        ep.dafv = c->dafv;
        ep.dafe = c->dafe;
        /* The reduction runs over the vocabulary, so one pass streams the whole weight copy (d V bytes, beyond a
         * consumer card's L2) once per wave of CTAs. In blocks of about 16 MB of weights, every row tile of the batch
         * reads a block from L2 before the next one starts; the int32 sums wait in dafe in between. The chunk terms
         * are added in any order, and the exponents (rmx, Wd) are those of the whole product. */
        const int nb = imax(1, imin(c->hdxb ? c->hdxb : (int)(((i64)d * V + (16 << 20) - 1) >> 24), NC));
        for (int b = 0; b < nb; b++) {
            const int q0 = (int)((i64)NC * b / nb), q1 = (int)((i64)NC * (b + 1) / nb);
            h.K = (q1 - q0) * 128;
            h.A = op_act(c->sx + (size_t)q0 * 128, (i64)T * V, V, c->esx + q0, (i64)T * NC, NC, 1, c->rmxA, T);
            h.B = op_wb(W[ih], NULL, 0);
            h.B.p0 += (size_t)q0 * 128;
            ep.part = b > 0;
            if (b + 1 < nb)
                gemm_c<2, 0>(c, CT_HEAD_DX, h, EpPart{c->dafe, T, d, b == 0}, n);
            else
                gemm_c<2, 0>(c, CT_HEAD_DX, h, ep, n);
        }
    }
    if (c->tr) tr_ents(c, "d_af", -1, c->dafv, c->dafe, (size_t)Td);
    /* dW_head = gfin(csum(cblk(af8)^T, cblk(s)) + exact target terms) */
    colq_act(c, n, c->af8, Td, d, c->Eaf, T, 1, 0, d, c->xcT, c->exc);
    {
        EpDW proto;
        memset(&proto, 0, sizeof proto);
        proto.ysorted = c->ysorted;
        proto.yfirst = c->yfirst;
        proto.ycnt = c->ycnt;
        proto.gy = c->gy;
        proto.af8 = c->af8;
        proto.Eaf = c->Eaf;
        dw(c, n, ih, c->xcT, Td, c->exc, (i64)d * NB, d, c->swT, (i64)V * T, c->esw, (i64)V * NB, V, ra.gmode, ra.gclip,
           &proto);
    }
    double t2 = tmark(c);
    /* dh = req(LNf_bwd(d_af), Q30) */
    {
        KLnFB k;
        memset(&k, 0, sizeof k);
        k.src = EntE{c->dafv, c->dafe, Td, d};
        k.xh = c->xhf;
        k.sig = c->sigf;
        k.Ex = c->Exf;
        k.g = W[m->i_lnfw].w16;
        k.dh = c->dh;
        k.Edh = c->Edh;
        k.T = T;
        k.d = d;
        k.nrows = n * T;
        k.gw = gacc(c, m->i_lnfw, ra.gmode);
        k.gb = gacc(c, m->i_lnfb, ra.gmode);
        nb_cta<256>(n * T / LN_ROWS, 1, 1, k);
    }
    if (c->tr) {
        auto v = dl(c->dh, (size_t)Td);
        auto E = dl(c->Edh, (size_t)T);
        TBuf t;
        for (int r = 0; r < T; r++)
            for (int k = 0; k < d; k++) t.ent(v[(size_t)r * d + k], E[r]);
        tr_emit(c, "dh", -1, t);
    }
    if (c->timing) {
        c->tm.head_fwd += t1 - t0;
        c->tm.head_bwd += tmark(c) - t1;
        (void)t2;
    }
}

static void trace_drop(nbg_ctx *c, const char *name, int l, int site) {
    if (!c->tr) return;
    const int T = c->T, d = c->d;
    auto v = dl(c->dh, (size_t)T * d);
    auto E = dl(c->Edh, (size_t)T);
    auto kw = dl(c->keepw + (size_t)site * T * d / 32, (size_t)T * d / 32);
    TBuf t;
    for (int r = 0; r < T; r++)
        for (int k = 0; k < d; k++) {
            size_t i = (size_t)r * d + k;
            int kp = (kw[i >> 5] >> (i & 31)) & 1;
            i64 x = kp && v[i] ? (i64)v[i] * c->p->keep_scale : 0;
            t.ent(x, x ? E[r] - c->p->keep_shift : 0);
        }
    tr_emit(c, name, l, t);
}

static void layer_backward(nbg_ctx *c, int l, const RunArgs &ra) {
    const nh_profile *p = c->p;
    const nbg_model *m = c->m;
    const int n = ra.n, T = c->T, d = c->d, H = c->H, F = c->F, D3 = c->D3, NB = c->NB;
    const LIdx &x = c->li[l];
    LBuf &b = c->lb[l];
    const i64 Td = (i64)T * d, TF2 = (i64)T * 2 * F;
    const DevW *W = m->w;
    double t0 = tmark(c);
    trace_drop(c, "dA", l, 1 + 2 * l);
    trace_drop(c, "dM", l, 2 + 2 * l);
    /* 1. dropout masks: row blocks (dX operands), column blocks (dW operands) and the bias terms of o.b, fc2.b */
    for (int s = 0; s < 2; s++) {
        SrcDrop src{c->dh, c->Edh, c->keepw + (size_t)(1 + 2 * l + s) * Td / 32, (i64)c->nsites * Td / 32, T, d,
                    p->keep_scale, p->keep_shift};
        KRowQ<SrcDrop, 8> kr;
        memset(&kr, 0, sizeof kr);
        kr.s = src;
        kr.T = T;
        kr.N = d;
        kr.nitems = n * T * (d / 64);
        kr.out = s ? c->gM8 : c->gA8;
        kr.ozs = Td;
        kr.old = d;
        kr.eo = s ? c->egM : c->egA;
        kr.ezs = (i64)T * (d / 64);
        kr.et = d / 64;
        kr.eb = 1;
        nb_cta<256>((kr.nitems + 7) / 8, 1, 1, kr);
        KColT<SrcDrop, 8> kc;
        memset(&kc, 0, sizeof kc);
        kc.s = src;
        kc.T = T;
        kc.N = d;
        kc.NB = NB;
        kc.out = s ? c->gMcT : c->gAcT;
        kc.ozs = Td;
        kc.eo = s ? c->egMc : c->egAc;
        kc.ezs = (i64)d * NB;
        kc.ga = gacc(c, s ? x.fc2b : x.ob, ra.gmode);
        kc.gon = 1;
        kc.gN = d;
        nb_cta<256>((d + 31) / 32, NB, n, kc);
    }
    /* 2. MLP: fc2 dX with GELU' (the fc1 output recomputed by the auxiliary product) */
    rowmax(n, T, d / 64, c->egM, (i64)T * (d / 64), d / 64, 1, c->rmxA, T);
    {
        GemmP g;
        memset(&g, 0, sizeof g);
        g.R = T;
        g.N = 2 * F;
        g.K = d;
        g.cz = 64;
        g.Wd = wdof(64, Q8, Q8, d / 64);
        g.A = op_act(c->gM8, Td, d, c->egM, (i64)T * (d / 64), d / 64, 1, c->rmxA, T);
        g.B = op_wb(W[x.fc2tw], &W[x.fc2ew], 1);
        g.A2 = op_act(b.a2, Td, d, b.Ea2, T, 1, 0, NULL, 0);
        g.B2 = op_wf(W[x.fc1tw], &W[x.fc1ew], 1);
        g.K2 = d;
        EpFc2Dx ep;
        memset(&ep, 0, sizeof ep);
        ep.b0 = W[x.fc1tb].w16;
        ep.b1 = W[x.fc1eb].w16;
        ep.F = F;
        ep.T = T;
        ep.N2 = 2 * F;
        ep.NB = NB;
        ep.gU8 = c->gU8;
        ep.egU = c->egU;
        ep.gUcT = c->gUcT;
        ep.egUc = c->egUc;
        ep.ga0 = gacc(c, x.fc1tb, ra.gmode);
        ep.ga1 = gacc(c, x.fc1eb, ra.gmode);
        if (c->dbg_on) {
            ep.dbg_dv = c->dbg.dft_v;
            ep.dbg_de = c->dbg.dft_e;
            ep.dbg_uv = c->dbg.dut_v;
            ep.dbg_ue = c->dbg.dut_e;
        }
        gemm<-1, 1, -1, 0>(c, g, ep, n);
    }
    if (c->tr) {
        tr_split(c, "dft", "dfe", l, c->dbg.dft_v, c->dbg.dft_e);
        tr_split(c, "dut", "due", l, c->dbg.dut_v, c->dbg.dut_e);
    }
    /* dW fc2t, fc2e: inputs ft8 || fe8 (column blocks), dY = dM */
    colq_act(c, n, b.f8, TF2, 2 * F, b.ef8, (i64)T * (2 * F / 64), 2 * F / 64, 1, 2 * F, c->fcT, c->efc);
    dw(c, n, x.fc2tw, c->fcT, TF2, c->efc, (i64)2 * F * NB, F, c->gMcT, Td, c->egMc, (i64)d * NB, d, ra.gmode, ra.gclip,
       NULL);
    dw(c, n, x.fc2ew, c->fcT + (size_t)F * T, TF2, c->efc + (size_t)F * NB, (i64)2 * F * NB, F, c->gMcT, Td, c->egMc,
       (i64)d * NB, d, ra.gmode, ra.gclip, NULL);
    /* fc1 dX over both segments -> da2 */
    rowmax(n, T, 2 * F / 64, c->egU, (i64)T * (2 * F / 64), 2 * F / 64, 1, c->rmx_gU, T);
    {
        GemmP g;
        memset(&g, 0, sizeof g);
        g.R = T;
        g.N = d;
        g.K = 2 * F;
        g.cz = 64;
        g.Wd = wdof(64, Q8, Q8, 2 * F / 64);
        g.A = op_act(c->gU8, TF2, 2 * F, c->egU, (i64)T * (2 * F / 64), 2 * F / 64, 1, c->rmx_gU, T);
        g.B = op_wb(W[x.fc1tw], &W[x.fc1ew], 2);
        gemm_c<1, 2>(c, CT_DX, g, EpRaw{c->da2, Td, d, c->dbg_on ? c->dbg.da2_e : NULL}, n);
    }
    if (c->tr) tr_ents32(c, "da2", l, c->da2, c->dbg.da2_e, (size_t)Td);
    /* dW fc1t, fc1e: input a2 (column blocks), dY = dut, due */
    colq_act(c, n, b.a2, Td, d, b.Ea2, T, 1, 0, d, c->xcT, c->exc);
    dw(c, n, x.fc1tw, c->xcT, Td, c->exc, (i64)d * NB, d, c->gUcT, TF2, c->egUc, (i64)2 * F * NB, F, ra.gmode, ra.gclip,
       NULL);
    dw(c, n, x.fc1ew, c->xcT, Td, c->exc, (i64)d * NB, d, c->gUcT + (size_t)F * T, TF2, c->egUc + (size_t)F * NB,
       (i64)2 * F * NB, F, ra.gmode, ra.gclip, NULL);
    double t1 = tmark(c);
    /* 3. attention: o dX -> dO, dW o */
    rowmax(n, T, d / 64, c->egA, (i64)T * (d / 64), d / 64, 1, c->rmx_gA, T);
    const int WdO = wdof(64, Q8, Q8, d / 64);
    {
        GemmP g;
        memset(&g, 0, sizeof g);
        g.R = T;
        g.N = d;
        g.K = d;
        g.cz = 64;
        g.Wd = WdO;
        g.A = op_act(c->gA8, Td, d, c->egA, (i64)T * (d / 64), d / 64, 1, c->rmx_gA, T);
        g.B = op_wb(W[x.ow], NULL, 0);
        gemm_c<1, 0>(c, CT_DX, g, EpRaw{c->dO, Td, d, c->dbg_on ? c->dbg.dO_e : NULL}, n);
    }
    colq_act(c, n, b.o8, Td, d, b.eo8, (i64)T * H, H, 1, d, c->xcT, c->exc);
    dw(c, n, x.ow, c->xcT, Td, c->exc, (i64)d * NB, d, c->gAcT, Td, c->egAc, (i64)d * NB, d, ra.gmode, ra.gclip, NULL);
    if (c->tr) tr_ents32(c, "dO", l, c->dO, c->dbg.dO_e, (size_t)Td);
    /* dO per head: req(., Q16) per token (do16 planes, Edo [H][T]) and cblk(., Q16) per column (docT planes) */
    RawE dOe{c->dO, Td, d, c->rmx_gA, T, W[x.ow].ewb, NULL, WdO};
    {
        KRowQ<SrcRaw, 16> kr;
        memset(&kr, 0, sizeof kr);
        kr.s = SrcRaw{dOe};
        kr.T = T;
        kr.N = d;
        kr.nitems = n * T * H;
        kr.out = c->do16;
        kr.ozs = 2 * Td;
        kr.opl = Td;
        kr.old = d;
        kr.eo = c->Edo;
        kr.ezs = (i64)H * T;
        kr.et = 1;
        kr.eb = T;
        nb_cta<256>((kr.nitems + 7) / 8, 1, 1, kr);
        KColQ<SrcRaw, 16> kc;
        memset(&kc, 0, sizeof kc);
        kc.s = SrcRaw{dOe};
        kc.T = T;
        kc.N = d;
        kc.NB = NB;
        kc.out = c->docT;
        kc.ozs = 2 * Td;
        kc.opl = Td;
        kc.eo = c->edoc;
        kc.ezs = (i64)d * NB;
        nb_cta<256>((d + 7) / 8, NB, n, kc);
    }
    /* Ev: prefix maximum of the live ev8 per head; tile exponents reset (the kernels write the tiles bj <= bi) */
    {
        const int *ev8 = b.ev8;
        int *Ev = c->Ev;
        nb_for((i64)n * H, NB_LAMBDA(i64 i) {
            int m = EDEAD;
            for (int t = 0; t < T; t++) {
                m = imax(m, ev8[i * T + t]);
                Ev[i * T + t] = m;
            }
        });
        int *ep = c->ep, *eds = c->eds, *edh = c->edh;
        nb_for((i64)n * H * NB * NB, NB_LAMBDA(i64 i) {
            ep[i] = EDEAD;
            eds[i] = EDEAD;
            edh[i] = EDEAD;
        });
    }
    AttnP a;
    memset(&a, 0, sizeof a);
    a.T = T;
    a.d = d;
    a.H = H;
    a.NB = NB;
    a.B = n;
    a.Td = Td;
    a.WdV = wdof(128, Q16, Q16, NB);
    a.WdQK = wdof(128, Q16, Q8, NB);
    a.t32 = c->t64 ? INT_MIN : AT_T32;
    a.Pr = c->Pr;
    a.Pst = c->attn_p ? c->Pst : NULL;
    a.Phs = attn_p_head(c);
    a.edh = c->edh;
    a.fx = c->afx;
    a.cnt = c->acnt;
    a.q8 = b.q8;
    a.k8 = b.k8;
    a.v8 = b.v8;
    a.eq8 = b.eq8;
    a.ek8 = b.ek8;
    a.ev8 = b.ev8;
    a.qcT = b.qcT;
    a.kcT = b.kcT;
    a.eqc = b.eqc;
    a.ekc = b.ekc;
    a.mrow = b.mrow;
    a.Zrow = b.Zrow;
    a.do16 = c->do16;
    a.Edo = c->Edo;
    a.docT = c->docT;
    a.edoc = c->edoc;
    a.Ev = c->Ev;
    a.Dv = c->Dv;
    a.De = c->De;
    a.ep = c->ep;
    a.eds = c->eds;
    a.dq = c->dq;
    a.EQK = c->EQK;
    a.rmxP = c->rmxP;
    a.cmxdoc = c->cmxdoc;
    a.rope_c = m->rope_c;
    a.rope_s = m->rope_s;
    a.rmaxp = c->check ? c->rmaxp : NULL;
    if (c->dbg_on) {
        a.dbg_P = c->dbg.P;
        a.dbg_dPv = c->dbg.dPv;
        a.dbg_dSv = c->dbg.dSv;
        a.dbg_dSe = c->dbg.dSe;
    }
    double t2 = tmark(c);
    /* With the stored P the kernels run over attn_p attempts at a time, so that P is still in the L2 cache when they read
     * it; without it over the whole batch. KAttnD and KAttnV: 2 CTAs per SM (delta's 64-bit sums; dV's
     * sums and P16 fragments: both spill under the cap of 3). */
    const int group = a.Pst ? c->attn_p : n, trc = a.dbg_P != NULL;
    for (int z0 = 0; z0 < n; z0 += group) {
        const int nz = n - z0 < group ? n - z0 : group;
        const AttnP az = attn_from(a, z0);
        if (a.Pst)
            attn<AT_NT4, 2, KAttnD<1, 1>, KAttnD<0, 1>>(c, 2 * NB, nz, az);
        else
            attn<AT_NT4, 2, KAttnD<1, 0>, KAttnD<0, 0>>(c, 2 * NB, nz, az);
        if (trc) attn<AT_NT4, 2, KAttnPt<1>, KAttnPt<0>>(c, 2 * NB, nz, az); /* the P and dP trace (test builds) */
        if (a.Pst) {
            attn<AT_NT4, AT_MB4, KAttnSf<1>, KAttnSf<0>>(c, 2 * NB, nz, az); /* brackets the tile exponents of dS */
            attn_tr<AT_NT4, AT_MB4, KAttnSp>(c, 2 * NB, nz, az, trc);        /* the tiles left open, exactly */
            attn<AT_NT4, 2, KAttnV<1, 1>, KAttnV<0, 1>>(c, 2 * NB, nz, az);
            attn<AT_NT, 1, KAttnKQ<1, 1>, KAttnKQ<0, 1>>(c, NB, nz, az, AT_KQ_DYN);
        } else {
            attn_tr<AT_NT4, AT_MB4, KAttnS>(c, 2 * NB, nz, az, trc);
            attn<AT_NT4, 2, KAttnV<1, 0>, KAttnV<0, 0>>(c, 2 * NB, nz, az);
            attn<AT_NT, 1, KAttnKQ<1, 0>, KAttnKQ<0, 0>>(c, NB, nz, az);
        }
        nb_cta<AT_NT>(NB, H, nz, KAttnQfin{az});
    }
    double t3 = tmark(c);
    if (c->tr) {
        tr_tri(c, "P", l, c->dbg.P, NULL, NULL, NULL);
        auto Edo = dl(c->Edo, (size_t)H * T), ev8 = dl(b.ev8, (size_t)H * T);
        tr_tri(c, "dP", l, c->dbg.dPv, NULL, &Edo, &ev8);
        tr_ents(c, "delta", l, c->Dv, c->De, (size_t)H * T);
        tr_tri(c, "dS", l, c->dbg.dSv, c->dbg.dSe, NULL, NULL);
        auto dq = dl(c->dq, (size_t)T * D3);
        auto EQK = dl(c->EQK, (size_t)T * 2 * H);
        auto rP = dl(c->rmxP, (size_t)H * NB), cd = dl(c->cmxdoc, (size_t)d);
        const int WdV = a.WdV;
        const char *nm[3] = {"dV", "dQ", "dK"};
        const int part[3] = {2, 0, 1};
        for (int s = 0; s < 3; s++) {
            TBuf t;
            for (int h = 0; h < H; h++)
                for (int r = 0; r < T; r++)
                    for (int k = 0; k < 64; k++) {
                        int pt = part[s];
                        i64 v = dq[(size_t)r * D3 + pt * d + h * 64 + k];
                        int e = pt < 2 ? EQK[((size_t)r * 2 + pt) * H + h] : rP[(size_t)h * NB + r / 128] + cd[h * 64 + k] - WdV;
                        t.ent(v, e);
                    }
            tr_emit(c, nm[s], l, t);
        }
    }
    /* the qkv gradient row: row blocks (qkv dX), column blocks (dW qkv) and the qkv bias terms */
    SrcDq sdq{c->dq, c->EQK, c->rmxP, c->cmxdoc, T, d, H, NB, a.WdV};
    {
        KRowQ<SrcDq, 8> kr;
        memset(&kr, 0, sizeof kr);
        kr.s = sdq;
        kr.T = T;
        kr.N = D3;
        kr.nitems = n * T * (D3 / 64);
        kr.out = c->gq8;
        kr.ozs = (i64)T * D3;
        kr.old = D3;
        kr.eo = c->egq;
        kr.ezs = (i64)T * (D3 / 64);
        kr.et = D3 / 64;
        kr.eb = 1;
        nb_cta<256>((kr.nitems + 7) / 8, 1, 1, kr);
        KColT<SrcDq, 8> kc;
        memset(&kc, 0, sizeof kc);
        kc.s = sdq;
        kc.T = T;
        kc.N = D3;
        kc.NB = NB;
        kc.out = c->gqcT;
        kc.ozs = (i64)T * D3;
        kc.eo = c->egqc;
        kc.ezs = (i64)D3 * NB;
        kc.ga = gacc(c, x.qkvb, ra.gmode);
        kc.gon = 1;
        kc.gN = D3;
        nb_cta<256>((D3 + 31) / 32, NB, n, kc);
    }
    rowmax(n, T, D3 / 64, c->egq, (i64)T * (D3 / 64), D3 / 64, 1, c->rmx_gq, T);
    const int Wd1 = wdof(64, Q8, Q8, D3 / 64);
    {
        GemmP g;
        memset(&g, 0, sizeof g);
        g.R = T;
        g.N = d;
        g.K = D3;
        g.cz = 64;
        g.Wd = Wd1;
        g.A = op_act(c->gq8, (i64)T * D3, D3, c->egq, (i64)T * (D3 / 64), D3 / 64, 1, c->rmx_gq, T);
        g.B = op_wb(W[x.qkvw], NULL, 0);
        gemm_c<1, 0>(c, CT_DX, g, EpRaw{c->da1, Td, d, c->dbg_on ? c->dbg.da1_e : NULL}, n);
    }
    colq_act(c, n, b.a1, Td, d, b.Ea1, T, 1, 0, d, c->xcT, c->exc);
    dw(c, n, x.qkvw, c->xcT, Td, c->exc, (i64)d * NB, d, c->gqcT, (i64)T * D3, c->egqc, (i64)D3 * NB, D3, ra.gmode,
       ra.gclip, NULL);
    if (c->tr) tr_ents32(c, "da1", l, c->da1, c->dbg.da1_e, (size_t)Td);
    /* 4. norms and residual */
    {
        KLnB k;
        memset(&k, 0, sizeof k);
        k.da1 = RawE{c->da1, Td, d, c->rmx_gq, T, W[x.qkvw].ewb, NULL, Wd1};
        k.da2 = RawE{c->da2, Td, d, c->rmx_gU, T, W[x.fc1tw].ewb, W[x.fc1ew].ewb, wdof(64, Q8, Q8, 2 * F / 64)};
        k.xh = b.xh;
        k.sig = b.sig;
        k.Ex = b.Ex;
        k.g1 = W[x.ln1w].w16;
        k.g2 = W[x.ln2w].w16;
        k.dh = c->dh;
        k.Edh = c->Edh;
        k.T = T;
        k.d = d;
        k.nrows = n * T;
        k.gw1 = gacc(c, x.ln1w, ra.gmode);
        k.gb1 = gacc(c, x.ln1b, ra.gmode);
        k.gw2 = gacc(c, x.ln2w, ra.gmode);
        k.gb2 = gacc(c, x.ln2b, ra.gmode);
        nb_cta<256>(n * T / LN_ROWS, 1, 1, k);
    }
    double t4 = tmark(c);
    if (c->tr) {
        auto v = dl(c->dh, (size_t)Td);
        auto E = dl(c->Edh, (size_t)T);
        TBuf t;
        for (int r = 0; r < T; r++)
            for (int k = 0; k < d; k++) t.ent(v[(size_t)r * d + k], E[r]);
        tr_emit(c, "dh", l, t);
    }
    if (c->timing) {
        c->tm.attn_bwd += t3 - t2;
        c->tm.lin_bwd += (t1 - t0) + (t2 - t1) + (t4 - t3);
    }
}

/* Dropout keep bits of sites [s0, s1): element i of site s is kept iff the u16 at bytes 2i of
 * ChaCha8(drop key s), XORed for level-2 binding with X16[i mod 65536] of the attempt's binding block (sites >= 3),
 * is at least the threshold. Packed 32 per word, which is the byte order of the mask hash. */
static void dropout_sites(nbg_ctx *c, int n, int s0, int s1, int withx) {
    if (s1 <= s0) return;
    const nbg_model *m = c->m;
    const u32 *keys = c->bkeys;
    u32 *keepw = c->keepw;
    const int nsites = c->nsites, ns = s1 - s0;
    const i64 nw = (i64)c->T * c->d / 32;
    const u32 thr = (u32)c->p->drop_threshold;
    const int32_t *sum = withx ? m->d_sum : NULL;
    const int *apos = c->apos;
    nb_for((i64)n * ns * nw, NB_LAMBDA(i64 i) {
        i64 wi = i % nw, zs = i / nw;
        int z = (int)(zs / ns), site = s0 + (int)(zs % ns);
        u32 out[16];
        cc8_block(keys + ((i64)z * nsites + site) * 8, (u64)wi, out);
        u32 bits = 0;
        NB_UNROLL for (int q = 0; q < 32; q++) {
            u32 u = (out[q >> 1] >> (16 * (q & 1))) & 0xffffu;
            if (sum) u ^= bind_x16(sum, apos + 8 * z, (int)((wi * 32 + q) & 65535));
            bits |= (u32)(u >= thr) << q;
        }
        keepw[((i64)z * nsites + site) * nw + wi] = bits;
    });
}

/* The launch sequence of one batch (everything between the parameter upload and the result download). */
static void sequence(nbg_ctx *c, const RunArgs &ra) {
    const nh_profile *p = c->p;
    const nbg_model *m = c->m;
    const int n = ra.n, T = c->T, d = c->d, V = c->V, L = c->L, nsites = c->nsites;
    const i64 Td = (i64)T * d;
    double t0 = tmark(c);
    /* tokens and mask bits of each attempt's record */
    {
        /* attempt z's record was staged in slot z (nbg_run copies the batch's records from the host lane file) */
        const int mb = m->mb;
        const uint16_t *tok = c->stok;
        const uint8_t *mask = c->smask;
        int *tokz = c->tokz;
        unsigned char *inb = c->inb;
        nb_for((i64)n * (T + 1), NB_LAMBDA(i64 i) {
            int z = (int)(i / (T + 1)), t = (int)(i % (T + 1));
            tokz[i] = tok[i];
            if (t < T) {
                int bit = t + 1;
                inb[(i64)z * T + t] = (mask[(i64)z * mb + bit / 8] >> (bit % 8)) & 1;
            }
        });
    }
    nb_cta<256>(1, 1, n, KSort{c->tokz, c->inb, c->tsorted, c->ysorted, T});
    dzero(c->ycnt, sizeof(int) * (size_t)n * V);
    {
        const int *ys = c->ysorted;
        int *yf = c->yfirst, *yc = c->ycnt;
        nb_for((i64)n * T, NB_LAMBDA(i64 i) {
            int z = (int)(i / T), s = (int)(i % T), key = ys[i];
            if (key == INT_MAX) return;
            int y = key >> 14;
            if (s > 0 && (ys[i - 1] >> 14) == y) return;
            int e = s;
            while (e < T && ys[(i64)z * T + e] != INT_MAX && (ys[(i64)z * T + e] >> 14) == y) e++;
            yf[(i64)z * V + y] = s;
            yc[(i64)z * V + y] = e - s;
        });
    }
    /* dropout keep bits of sites [0, s_hi); with level-2 binding (and a non-empty bound sum) the sites of layers
     * 1 and up are made after layer 0, once r0 has selected the binding block */
    const int bind2 = m->bind_level >= 2 && m->bind_n > 0;
    dropout_sites(c, n, 0, bind2 ? (nsites < 3 ? nsites : 3) : nsites, 0);
    dzero(c->r0buf, sizeof(u32) * 8 * n);
    dzero(c->dig, sizeof(u32) * 8 * n);
    dzero(c->hmax, sizeof(i64) * n);
    dzero(c->rsat, sizeof(i64) * n);
    dzero(c->tsat, sizeof(i64) * n);
    dzero(c->rmaxp, sizeof(i64) * n);
    {
        const size_t pool = (size_t)c->Bcap * c->gtotal;
        if (ra.gmode == 0) dzero(c->gF, sizeof(i64) * pool);
        if (ra.gmode == 1) {
            int *M = c->gM;
            nb_for((i64)pool, NB_LAMBDA(i64 i) { M[i] = INT_MIN; });
        }
        if (ra.gmode == 2) dzero(c->gS, sizeof(i64) * pool);
    }
    /* embedding (site 0) */
    {
        const int16_t *we = m->w[m->i_emb].w16;
        const int *tokz = c->tokz;
        const u32 *keepw = c->keepw;
        int *h = c->h;
        i64 *hmax = c->hmax, *rsat = c->rsat, *tsat = c->tsat;
        const int ee = p->t[m->i_emb].e - 8, EH = m->res_e, ks = p->keep_scale, kh = p->keep_shift;
        const i64 kzs = (i64)nsites * Td / 32;
        nb_cta<256>((int)((Td + 2047) / 2048), 1, n, KEmb{we, tokz, keepw, kzs, h, hmax, rsat, tsat, T, d, ee, EH, ks, kh, Td});
    }
    double t1 = tmark(c);
    if (c->tr) tr_i32(c, "h", -1, c->h, (size_t)Td);
    for (int l = 0; l < L; l++) {
        layer_forward(c, l, ra);
        if (l == 0 && bind2) {
            /* level 2: seedA = BLAKE3("nb-bind-a" || key || r0), a_i = pos(seedA, i, n), then the masks of the
             * sites of layers 1 and up with the binding block X */
            const uint8_t *bkey = c->bkey;
            const u32 *r0 = c->r0buf;
            int *apos = c->apos;
            const int nb = m->bind_n;
            nb_for(n, NB_LAMBDA(i64 z) {
                uint8_t msg[73], sd[32];
                const char *tag = "nb-bind-a";
                for (int i = 0; i < 9; i++) msg[i] = (uint8_t)tag[i];
                for (int i = 0; i < 32; i++) msg[9 + i] = bkey[z * 32 + i];
                for (int i = 0; i < 32; i++) msg[41 + i] = (uint8_t)(r0[z * 8 + i / 4] >> (8 * (i % 4)));
                b3_small(msg, 73, sd);
                for (int i = 0; i < 8; i++) apos[z * 8 + i] = b3_pos(sd, i, nb);
            });
            dropout_sites(c, n, 3, nsites, 1);
        }
    }
    double t2 = tmark(c);
    head(c, ra);
    double t3 = tmark(c);
    for (int l = L - 1; l >= 0; l--) layer_backward(c, l, ra);
    double t4 = tmark(c);
    /* embedding gradient and the vector tensors' gradients */
    {
        KEmbG k;
        memset(&k, 0, sizeof k);
        k.tsorted = c->tsorted;
        k.src = SrcDrop{c->dh, c->Edh, c->keepw, (i64)nsites * Td / 32, T, d, p->keep_scale, p->keep_shift};
        k.T = T;
        k.d = d;
        k.go = gout(c, m->i_emb, ra.gmode, ra.gclip);
        k.gzs = 0;
        if (ra.gmode == 2) k.go.mode = 3; /* nothing in pass 2 */
        nb_cta<256>((int)((Td + 255) / 256), 1, n, k);
    }
    if (ra.gmode != 1) {
        KGFin k;
        memset(&k, 0, sizeof k);
        k.tb = GFinTab{c->ngt, c->t_off, c->t_base, c->t_gexp, c->t_G, c->t_cal, c->t_ti, c->t_S};
        k.s64 = c->s64;
        k.sgn = c->s_sgn;
        k.F = c->gF;
        k.S = c->gS;
        k.M = c->gM;
        k.total = c->gtotal;
        k.mode = ra.gmode;
        k.nzb = c->Bcap;
        k.gclip = ra.gclip;
        k.dig = c->dig;
        nb_cta<256>((c->gtotal + 255) / 256, 1, n, k);
    }
    double t5 = tmark(c);
    if (c->timing) {
        c->tm.setup += t1 - t0;
        c->tm.layers_fwd += t2 - t1;
        c->tm.head_fwd += 0;
        c->tm.layers_bwd += t4 - t3;
        c->tm.emb_grad += t5 - t4;
        (void)t3;
    }
}

/* The ticket: BLAKE3(digest || key) at level 0;
 * with binding level >= 1, BLAKE3(digest || key || W), W = BLAKE3("nb-bind-w" || seed || cbytes(c_0..c_3)),
 * seed = BLAKE3("nb-bind" || key || digest), c_i = pos(seed, i, n); W = 32 zero bytes for an empty bound sum. */
static void nbg_ticket(const nbg_model *m, const uint8_t digest[32], const uint8_t key[32], nh_result *r) {
    uint8_t buf[96];
    memcpy(buf, digest, 32);
    memcpy(buf + 32, key, 32);
    if (m->bind_level < 1) {
        blake3_hash(buf, 64, r->ticket);
        return;
    }
    memset(r->W, 0, 32);
    const int n = m->bind_n;
    if (n > 0) {
        uint8_t msg[71], seed[32];
        memcpy(msg, "nb-bind", 7);
        memcpy(msg + 7, key, 32);
        memcpy(msg + 39, digest, 32);
        blake3_hash(msg, 71, seed);
        std::vector<uint8_t> wm(9 + 32 + NH_BIND_W * 16384, 0);
        memcpy(wm.data(), "nb-bind-w", 9);
        memcpy(wm.data() + 9, seed, 32);
        for (int i = 0; i < NH_BIND_W; i++) {
            u32 u = (u32)seed[4 * i] | ((u32)seed[4 * i + 1] << 8) | ((u32)seed[4 * i + 2] << 16) | ((u32)seed[4 * i + 3] << 24);
            int64_t cc = (int64_t)(((u64)u * (u64)n) >> 32);
            r->c_pos[i] = cc;
            nh_bsum_cbytes(m->bind_sum, cc, wm.data() + 41 + (size_t)i * 16384);
        }
        blake3_hash(wm.data(), wm.size(), r->W);
    }
    memcpy(buf + 64, r->W, 32);
    blake3_hash(buf, 96, r->ticket);
}

static void subkey_idx(const uint8_t key[32], const char *prefix, uint32_t idx, uint8_t out[32]) {
    uint8_t tag[64];
    size_t n = strlen(prefix);
    memcpy(tag, prefix, n);
    for (int i = 0; i < 4; i++) tag[n + i] = (uint8_t)(idx >> (8 * i));
    nh_subkey(key, tag, n + 4, out);
}

/* The running sum from i32 to i64 (each allocated tensor's entries copied, sign-extended): before a batch that could
 * take a partial sum beyond the i32 range. */
static void sum_widen(nbg_ctx *c) {
    const nh_profile *p = c->p;
    for (int ti = 0; ti < p->ntensors; ti++)
        if (c->S[ti]) {
            const i64 ne = (i64)p->t[ti].K * p->t[ti].N;
            i64 *w = (i64 *)dmalloc(sizeof(i64) * (size_t)ne);
            const int *s = (const int *)c->S[ti];
            nb_for(ne, NB_LAMBDA(i64 i) { w[i] = s[i]; });
            dsync();
            dfree(c->S[ti]);
            c->S[ti] = w;
        }
    c->s64 = 1;
    c->s_gen++;
}

static int run_batch(nbg_ctx *c, int n, const uint8_t (*keys)[32], int lane, int force_j, int64_t gclip, nh_result *r,
                     int *gexp_out, unsigned flags) {
    const nh_profile *p = c->p;
    nbg_model *m = c->m;
    if (!m->state_ok || !m->ds_ok || lane < 0 || lane >= p->lanes || n < 1 || n > c->Bcap) return -1;
    if ((n > 1 || c->tr) && gexp_out) return -1;
    if (n > 1 && !(flags & NBG_NO_GRADS)) return -1;
#ifdef __CUDACC__
    cudaSetDevice(c->dev);
    g_nb_stream = c->stream;
#endif
    g_nb_err = 0;
    memset(&c->tm, 0, sizeof c->tm);
    c->tm.batch = n;
    double tA = now_ms();
    lane_tables(c, lane);
    const int T = c->T, d = c->d, nsites = c->nsites;
    /* host part of the setup: record index and dropout subkeys of each attempt */
    std::vector<int> hj(n);
    std::vector<u32> hk((size_t)n * nsites * 8);
    for (int z = 0; z < n; z++) {
        uint8_t k[32], u4[4];
        nh_subkey(keys[z], (const uint8_t *)"nb-sample", 9, k);
        chacha8_stream(k, u4, 4);
        uint32_t u = (uint32_t)u4[0] | ((uint32_t)u4[1] << 8) | ((uint32_t)u4[2] << 16) | ((uint32_t)u4[3] << 24);
        uint32_t j = (uint32_t)(((uint64_t)u * (uint64_t)m->N) >> 32);
        if (force_j >= 0) j = (uint32_t)force_j;
        if ((int)j >= m->N) return -1;
        hj[z] = (int)j;
        for (int s = 0; s < nsites; s++) {
            uint8_t sk[32];
            subkey_idx(keys[z], "nb-drop-", (uint32_t)s, sk);
            for (int i = 0; i < 8; i++)
                hk[((size_t)z * nsites + s) * 8 + i] =
                    (u32)sk[4 * i] | ((u32)sk[4 * i + 1] << 8) | ((u32)sk[4 * i + 2] << 16) | ((u32)sk[4 * i + 3] << 24);
        }
    }
    h2d(c->bj, hj.data(), sizeof(int) * n);
    {   /* stage this batch's records (n of T + 1 tokens and their mask bytes) from the host lane file: packed into the
         * workspace's page-locked buffers, then one copy per array for the n slots in use */
        const size_t tw = (size_t)T + 1, mb = (size_t)m->mb;
        for (int z = 0; z < n; z++) {
            memcpy(c->hstok + (size_t)z * tw, m->htok + (size_t)hj[z] * tw, sizeof(uint16_t) * tw);
            memcpy(c->hsmask + (size_t)z * mb, m->hmask + (size_t)hj[z] * mb, mb);
        }
        h2d(c->stok, c->hstok, sizeof(uint16_t) * (size_t)n * tw);
        h2d(c->smask, c->hsmask, (size_t)n * mb);
    }
    h2d(c->bkeys, hk.data(), sizeof(u32) * hk.size());
    h2d(c->bkey, keys, (size_t)32 * n);
    /* gradient outputs */
    int want_g = !(flags & NBG_NO_GRADS) && !gexp_out;
    c->G_on = want_g;
    if (want_g) {
        for (int ti = 0; ti < p->ntensors; ti++)
            if (c->touched[ti]) {
                size_t ne = (size_t)p->t[ti].K * p->t[ti].N;
                if (!c->G[ti]) DALLOC(c->G[ti], int, ne);
                if (ti == m->i_emb) dzero(c->G[ti], sizeof(int) * ne);
            }
    }
    /* the running sum: one state per sum (refused across an upload), the width chosen so that no partial sum can
     * leave its type (every summed entry is within +-gclip) */
    const int sum_on = (flags & (NBG_SUM_ADD | NBG_SUM_SUB)) != 0 && !gexp_out;
    c->S_on = sum_on;
    c->s_sgn = (flags & NBG_SUM_SUB) ? -1 : 1;
    if (sum_on) {
        if (c->s_attempts > 0 && (c->s_version != m->sum_version || c->s_res_e != m->res_e)) return -1;
        if (gclip <= 0 || gclip > INT_MAX) return -1;
        if (!c->s64 && c->s_bound + (i64)n * gclip > c->s_limit) sum_widen(c);
        for (int ti = 0; ti < p->ntensors; ti++)
            if (c->touched[ti] && !c->S[ti]) {
                const size_t nb = (size_t)p->t[ti].K * p->t[ti].N * (c->s64 ? sizeof(i64) : sizeof(int));
                c->S[ti] = dmalloc(nb);
                dzero(c->S[ti], nb);
                c->s_gen++; /* new pointers: a captured graph of the sum is stale */
            }
        if (g_nb_err) return -1;
    }
    {
        std::vector<int> hg(c->ngt);
        std::vector<int *> hG(c->ngt), hC(c->ngt);
        std::vector<void *> hS(c->ngt);
        for (int ti = 0, k = 0; ti < p->ntensors; ti++)
            if (c->goff[ti] >= 0) {
                hg[k] = m->gexp[ti];
                hG[k] = want_g ? c->G[ti] : NULL;
                hC[k] = c->cal + ti;
                hS[k] = sum_on ? c->S[ti] : NULL;
                k++;
            }
        h2d(c->t_gexp, hg.data(), sizeof(int) * c->ngt);
        h2d(c->t_G, hG.data(), sizeof(int *) * c->ngt);
        h2d(c->t_cal, hC.data(), sizeof(int *) * c->ngt);
        h2d(c->t_S, hS.data(), sizeof(void *) * c->ngt);
    }
    if (c->tr && !c->dbg_on) dbg_alloc(c);
    c->check = (flags & NBG_CHECK) != 0;
    RunArgs ra{n, lane, 0, gclip};
    if (gexp_out) {
        std::vector<int> ci(p->ntensors, INT_MIN);
        h2d(c->cal, ci.data(), sizeof(int) * p->ntensors);
        ra.gmode = 1;
        sequence(c, ra);
        ra.gmode = 2;
        sequence(c, ra);
    } else {
#ifdef __CUDACC__
        int use_graph = c->graph && !c->tr && !c->timing && !want_g && !c->check;
        /* a size not run before goes without a graph this time (its buffers are allocated on this run) */
        const int seen = c->g_seen_n == (int)n;
        c->g_seen_n = (int)n;
        if (use_graph && !seen && !(c->g_ok && c->g_n == (int)n)) use_graph = 0;
        /* the sum's pointers, width and sign are kernel parameters: part of the graph's key */
        const i64 skey = sum_on ? 1 + (c->s_sgn > 0) + 2 * c->s64 + 4 * c->s_gen : 0;
        if (use_graph && (!c->g_ok || c->g_n != n || c->g_lane != lane || c->g_version != m->version ||
                          c->g_kernel != c->kernel || c->g_gclip != gclip || c->g_sum != skey)) {
            if (c->g_ok) cudaGraphExecDestroy(c->gexec);
            c->g_ok = 0;
            cudaGraph_t gr;
            /* no device-wide operation of another thread (another engine in this process) during the capture */
            std::lock_guard<std::recursive_mutex> dev_lock(g_nb_dev_mtx);
            if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                sequence(c, ra);
                if (cudaStreamEndCapture(c->stream, &gr) == cudaSuccess && !g_nb_err) {
                    if (cudaGraphInstantiate(&c->gexec, gr, 0) == cudaSuccess) {
                        c->g_ok = 1;
                        c->g_n = n;
                        c->g_lane = lane;
                        c->g_version = m->version;
                        c->g_kernel = c->kernel;
                        c->g_gclip = gclip;
                        c->g_sum = skey;
                    }
                    cudaGraphDestroy(gr);
                }
            }
            cudaGetLastError();
            g_nb_err = 0;
        }
        if (use_graph && c->g_ok) {
            if (cudaGraphLaunch(c->gexec, c->stream) != cudaSuccess) NB_FAIL("graph launch");
        } else {
            sequence(c, ra);
        }
#else
        sequence(c, ra);
#endif
    }
    /* results */
    std::vector<u32> dig((size_t)8 * n);
    std::vector<i64> hm(n), rs(n), ts(n), rx(n);
    d2h(rx.data(), c->rmaxp, sizeof(i64) * n);
    std::vector<u32> r0v((size_t)8 * n);
    std::vector<int> av((size_t)8 * n);
    if (m->bind_level >= 2) {
        d2h(r0v.data(), c->r0buf, sizeof(u32) * 8 * n);
        if (m->bind_n) d2h(av.data(), c->apos, sizeof(int) * 8 * n);
    }
    d2h(dig.data(), c->dig, sizeof(u32) * 8 * n);
    d2h(hm.data(), c->hmax, sizeof(i64) * n);
    d2h(rs.data(), c->rsat, sizeof(i64) * n);
    d2h(ts.data(), c->tsat, sizeof(i64) * n);
    for (int z = 0; z < n; z++) {
        nh_result *rr = &r[z];
        memset(rr, 0, sizeof *rr);
        rr->j = (uint32_t)hj[z];
        rr->lane = lane;
        rr->res_e = m->res_e;
        rr->hmax = hm[z];
        rr->rsat = rs[z];
        rr->tsat = ts[z];
        rr->dsrow_ok = 1;
        rr->rmax = rx[z];
        if (m->bind_level >= 2) {
            for (int i = 0; i < 32; i++) rr->r0[i] = (uint8_t)(r0v[(size_t)8 * z + i / 4] >> (8 * (i % 4)));
            if (m->bind_n)
                for (int i = 0; i < NH_BIND_WA; i++) rr->a_pos[i] = av[(size_t)8 * z + i];
        }
        if (!gexp_out) {
            for (int q = 0; q < 8; q++) {
                u32 a = dig[(size_t)8 * z + q] + m->dig_emb0[q];
                for (int b = 0; b < 4; b++) rr->digest[4 * q + b] = (uint8_t)(a >> (8 * b));
            }
            nbg_ticket(m, rr->digest, keys[z], rr);
        }
        if (!(flags & NBG_NO_MASK_HASH)) {
            size_t nb = (size_t)nsites * T * d / 8;
            std::vector<uint8_t> pk(nb);
            d2h(pk.data(), c->keepw + (size_t)z * nsites * T * d / 32, nb);
            blake3_hash(pk.data(), nb, rr->mask_hash);
        }
    }
    if (sum_on && !g_nb_err) {
        if (c->s_attempts == 0) {
            c->s_version = m->sum_version;
            c->s_res_e = m->res_e;
        }
        c->s_attempts += n;
        c->s_count += c->s_sgn * n;
        c->s_bound += (i64)n * gclip;
        for (int z = 0; z < n; z++) c->s_hmax = hm[z] > c->s_hmax ? hm[z] : c->s_hmax;
        for (int ti = 0; ti < p->ntensors; ti++) c->s_touched[ti] |= c->touched[ti] ? 1 : 0;
    }
    if (gexp_out) {
        std::vector<int> ci(p->ntensors);
        d2h(ci.data(), c->cal, sizeof(int) * p->ntensors);
        for (int ti = 0; ti < p->ntensors; ti++) gexp_out[ti] = (c->touched[ti] && ci[ti] != INT_MIN) ? 11 - ci[ti] : 0;
    }
    if (want_g) {
        for (int ti = 0; ti < p->ntensors; ti++)
            if (c->touched[ti]) {
                size_t ne = (size_t)p->t[ti].K * p->t[ti].N;
                r[0].g[ti] = (int32_t *)malloc(sizeof(int32_t) * ne);
                d2h(r[0].g[ti], c->G[ti], sizeof(int) * ne);
            }
        if (c->tr)
            for (int ti = 0; ti < p->ntensors; ti++)
                if (c->touched[ti]) {
                    size_t ne = (size_t)p->t[ti].K * p->t[ti].N;
                    TBuf t;
                    for (size_t i = 0; i < ne; i++) t.i64v(r[0].g[ti][i]);
                    tr_emit(c, "g", -2 - ti, t);
                }
    }
    if (c->dbg_on && !c->tr) dbg_free(c);
    dsync();
    c->tm.total = now_ms() - tA;
    return g_nb_err ? -1 : 0;
}

extern "C" int nbg_attempt(nbg_ctx *c, const uint8_t key[32], int lane, int force_j, int64_t gclip, nh_result *r,
                           int *gexp_out, unsigned flags) {
    uint8_t k[1][32];
    memcpy(k[0], key, 32);
    int rc = run_batch(c, 1, k, lane, force_j, gclip, r, gexp_out, flags);
    if (c->tr) {
        dbg_free(c);
        c->tr = NULL;
    }
    return rc;
}
extern "C" int nbg_attempt_batch(nbg_ctx *c, int n, const uint8_t (*keys)[32], int lane, int64_t gclip, nh_result *r,
                                 unsigned flags) {
    return run_batch(c, n, keys, lane, -1, gclip, r, NULL, flags);
}

/* ------------------------------------------------------------------ the running sum */
static void sum_bind(nbg_ctx *c) {
#ifdef __CUDACC__
    cudaSetDevice(c->dev);
    g_nb_stream = c->stream;
#else
    (void)c;
#endif
}
extern "C" int nbg_sum_reset(nbg_ctx *c) {
    if (!c) return -1;
    sum_bind(c);
    g_nb_err = 0;
    const nh_profile *p = c->p;
    for (int ti = 0; ti < p->ntensors; ti++)
        if (c->S[ti]) {
            if (c->s64) { /* back to i32: freed, allocated again on first use */
                dfree(c->S[ti]);
                c->S[ti] = NULL;
            } else {
                dzero(c->S[ti], sizeof(int) * (size_t)p->t[ti].K * p->t[ti].N);
            }
        }
    if (c->s64) c->s_gen++;
    c->s64 = 0;
    c->s_bound = c->s_count = c->s_hmax = c->s_attempts = 0;
    memset(c->s_touched, 0, (size_t)p->ntensors);
    dsync();
    return g_nb_err ? -1 : 0;
}
extern "C" int64_t nbg_sum_read(nbg_ctx *c, int64_t *const *out, uint8_t *touched, int64_t *hmax, int *res_e) {
    if (!c) return -1;
    sum_bind(c);
    g_nb_err = 0;
    dsync();
    const nh_profile *p = c->p;
    // Reuse at most 1 MiB of host scratch per read, even for a large embedding.
    constexpr size_t tile = 1024 * 1024 / sizeof(int);
    std::vector<int> scratch;
    for (int ti = 0; ti < p->ntensors; ti++) {
        const int t = c->s_touched[ti] && c->S[ti];
        if (touched) touched[ti] = (uint8_t)t;
        if (!t || !out || !out[ti]) continue;
        const size_t ne = (size_t)p->t[ti].K * p->t[ti].N;
        if (c->s64) {
            d2h(out[ti], c->S[ti], sizeof(int64_t) * ne);
        } else {
            const int *src = static_cast<const int *>(c->S[ti]);
            if (scratch.empty()) scratch.resize(tile);
            for (size_t off = 0; off < ne; off += tile) {
                const size_t count = ne - off < tile ? ne - off : tile;
                d2h(scratch.data(), src + off, sizeof(int) * count);
                if (g_nb_err) return -1;
                for (size_t i = 0; i < count; i++) out[ti][off + i] = scratch[i];
            }
        }
    }
    if (hmax) *hmax = c->s_hmax;
    if (res_e) *res_e = c->s_attempts ? c->s_res_e : c->m->res_e;
    return g_nb_err ? -1 : c->s_count;
}
extern "C" int64_t nbg_sum_attempts(const nbg_ctx *c) { return c ? c->s_attempts : -1; }

/* ------------------------------------------------------------------ memory, guards */
extern "C" size_t nbg_model_bytes(const nh_profile *p) {
    g_nb_dry = 1;
    g_nb_bytes = 0;
    nbg_model *m = nbg_model_create(p, 0);
    size_t total = g_nb_bytes;
    nbg_model_destroy(m);
    g_nb_dry = 0;
    return m ? total : 0;
}
extern "C" size_t nbg_workspace_bytes(const nh_profile *p, int batch) {
    g_nb_dry = 1;
    nbg_model *m = nbg_model_create(p, 0);
    g_nb_bytes = 0;
    nbg_ctx *c = m ? ctx_new(m, 0, batch) : NULL;
    size_t total = g_nb_bytes;
    nbg_destroy(c);
    nbg_model_destroy(m);
    g_nb_dry = 0;
    return c ? total : 0;
}
extern "C" size_t nbg_memory_bytes(const nh_profile *p) {
    size_t g = 0;
    for (int ti = 0; ti < p->ntensors; ti++)
        if (p->t[ti].lane <= 0) g += ((size_t)p->t[ti].K * p->t[ti].N * sizeof(int) + 255) & ~(size_t)255;
    return nbg_model_bytes(p) + nbg_workspace_bytes(p, 1) + g;
}
extern "C" size_t nbg_device_free(int device) {
#ifdef __CUDACC__
    size_t fr = 0, tot = 0;
    cudaSetDevice(device);
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 0;
    return fr;
#else
    (void)device;
    return (size_t)8 << 30;
#endif
}
extern "C" int nbg_workers_that_fit(const nh_profile *p, int device, int batch, size_t reserve) {
    size_t model = nbg_model_bytes(p), ws = nbg_workspace_bytes(p, batch), fr = nbg_device_free(device);
    if (!ws || fr < model + reserve) return 0;
    return (int)((fr - model - reserve) / ws);
}

extern "C" int nbg_audit(const nh_state *s, const nh_dataset *ds, const uint8_t key[32], int lane, int64_t gclip,
                         const nbg_bind *bind, const nh_result *dr) {
    nh_result r;
    nh_opts o;
    nh_opts_default(&o, s->p);
    o.gclip = gclip;
    if (bind) { /* the attempt's binding (the integer NeuralHash rules): without it the ticket and masks differ */
        o.bind_level = bind->level;
        o.bsum = bind->bsum;
    }
    if (nh_attempt_ex(s, ds, key, lane, &o, &r)) return 1;
    int bad = r.j != dr->j || memcmp(r.digest, dr->digest, 32) || memcmp(r.ticket, dr->ticket, 32);
    for (int ti = 0; ti < s->p->ntensors && !bad; ti++)
        if (dr->g[ti] && r.g[ti]) bad = memcmp(dr->g[ti], r.g[ti], sizeof(int32_t) * (size_t)s->p->t[ti].K * s->p->t[ti].N) != 0;
    nh_result_free(&r);
    return bad;
}

extern "C" int nbg_recheck_other_path(nbg_ctx *c, const uint8_t key[32], int lane, int64_t gclip, const nh_result *r) {
    int cur = c->kernel, other = cur == NBG_KERNEL_TC ? NBG_KERNEL_DP4A : NBG_KERNEL_TC;
    if (nbg_set_kernel(c, other) < 0) return -1;
    nh_result rr;
    memset(&rr, 0, sizeof rr); /* run_batch can return before it fills rr; nh_result_free then sees null pointers */
    int rc = nbg_attempt(c, key, lane, -1, gclip, &rr, NULL, NBG_NO_GRADS | NBG_NO_MASK_HASH);
    nbg_set_kernel(c, cur);
    int bad = rc || rr.j != r->j || memcmp(rr.digest, r->digest, 32) || memcmp(rr.ticket, r->ticket, 32);
    nh_result_free(&rr);
    return bad ? 1 : 0;
}

/* ------------------------------------------------------------------ unit hooks (tests) */
/* csum of int8 operands through the GEMM engine on kernel path `kernel`, with the reference unit interface of
 * nh_u_csum (A [R][K], Bt [N][K], exponents eA[r * nq + q], eB[n * nq + q], liveness lA, lB). The operands are padded
 * into whole tiles (zero rows and columns, dead blocks). Returns 0 on success, 2 if the path does not exist here. */
int nbg_unit_csum(int kernel, int R, int N, int K, int cz, const int16_t *A, const int32_t *eA,
                             const uint8_t *lA, const int16_t *Bt, const int32_t *eB, const uint8_t *lB, int64_t *Cv,
                             int32_t *Ce, int split) {
    nbg_ctx cc;
    cc.kernel = kernel;
    cc.ac = nbg_arch_class(nbg_device_cc(0));
    cc.rg = 1;
    tile_letters(cc.ptile, NPT, NBG_PTILE_DEF, NULL, "lpn");
    tile_letters(cc.ctile, NCT, NBG_CTILE_DEF, NULL, "cn");
    if (cc.ac < 0) return -1;
    if (kernel == NBG_KERNEL_TC && cc.ac == 2) return 2; /* no tensor-core path on this class */
    nbg_ctx *c = &cc;
    const int nq = K / cz, Rp = (R + 127) / 128 * 128, Np = (N + 63) / 64 * 64, one = nq == 1;
    if (K % 64 || (cz != 64 && cz != 128 && !one)) return -1;
    if (split && (one || cz != 64 || nq % 2 || (K / 2) % 64)) return -1;
    g_nb_err = 0;
    int8_t *dA = (int8_t *)dmalloc((size_t)Rp * K), *dB = (int8_t *)dmalloc((size_t)Np * K);
    int *deA = (int *)dmalloc(sizeof(int) * (size_t)Rp * nq), *deB = (int *)dmalloc(sizeof(int) * (size_t)Np * nq);
    int *rA = (int *)dmalloc(sizeof(int) * Rp), *rB = (int *)dmalloc(sizeof(int) * Np), *out = (int *)dmalloc(sizeof(int) * (size_t)Rp * Np);
    std::vector<int8_t> hA((size_t)Rp * K, 0), hB((size_t)Np * K, 0);
    std::vector<int> heA((size_t)Rp * nq, EDEAD), heB((size_t)Np * nq, EDEAD), hrA(Rp, EDEAD), hrB(Np, EDEAD);
    for (int r = 0; r < R; r++) {
        for (int k = 0; k < K; k++) hA[(size_t)r * K + k] = (int8_t)A[(size_t)r * K + k];
        for (int q = 0; q < nq; q++)
            if (lA[r * nq + q]) heA[(size_t)r * nq + q] = eA[r * nq + q];
    }
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) hB[(size_t)n * K + k] = (int8_t)Bt[(size_t)n * K + k];
        for (int q = 0; q < nq; q++)
            if (lB[n * nq + q]) heB[(size_t)n * nq + q] = eB[n * nq + q];
    }
    for (int r = 0; r < Rp; r++)
        for (int q = 0; q < nq; q++) hrA[r] = imax(hrA[r], heA[(size_t)r * nq + q]);
    for (int n = 0; n < Np; n++)
        for (int q = 0; q < nq; q++) hrB[n] = imax(hrB[n], heB[(size_t)n * nq + q]);
    h2d(dA, hA.data(), hA.size());
    h2d(dB, hB.data(), hB.size());
    h2d(deA, heA.data(), sizeof(int) * heA.size());
    h2d(deB, heB.data(), sizeof(int) * heB.size());
    h2d(rA, hrA.data(), sizeof(int) * Rp);
    h2d(rB, hrB.data(), sizeof(int) * Np);
    GemmP g;
    memset(&g, 0, sizeof g);
    g.R = Rp;
    g.N = Np;
    g.K = K;
    g.cz = one ? 0 : cz;
    g.Wd = one ? 0 : wdof(cz, Q8, Q8, nq);
    g.A = op_act(dA, 0, K, deA, 0, nq, 1, rA, 0);
    g.B = op_act(dB, 0, K, deB, 0, nq, 1, rB, 0);
    int *dsE = NULL;
    int8_t *dB1 = NULL;
    if (split) { /* B as split weights: segment j holds reduction half j with exponent e_j[n] (chunk 0 of the half) */
        const int Kh = K / 2;
        std::vector<int8_t> h0((size_t)Np * Kh), h1((size_t)Np * Kh);
        std::vector<int> hs(2 * (size_t)Np);
        for (int n = 0; n < Np; n++) {
            memcpy(&h0[(size_t)n * Kh], &hB[(size_t)n * K], Kh);
            memcpy(&h1[(size_t)n * Kh], &hB[(size_t)n * K + Kh], Kh);
            hs[n] = heB[(size_t)n * nq];
            hs[Np + n] = heB[(size_t)n * nq + nq / 2];
        }
        dB1 = (int8_t *)dmalloc(2 * (size_t)Np * Kh);
        dsE = (int *)dmalloc(sizeof(int) * 2 * (size_t)Np);
        h2d(dB1, h0.data(), h0.size());
        h2d(dB1 + (size_t)Np * Kh, h1.data(), h1.size());
        h2d(dsE, hs.data(), sizeof(int) * hs.size());
        Opnd b;
        memset(&b, 0, sizeof b);
        b.p0 = dB1;
        b.p1 = dB1 + (size_t)Np * Kh;
        b.ld0 = b.ld1 = Kh;
        b.e0 = dsE;
        b.e1 = dsE + Np;
        b.er = 1;
        b.mode = 2;
        b.split = Kh;
        g.B = b;
    }
    /* every configuration that can run the product: P, PL, PN, PM for one chunk, C and CN for chunked products; the
     * results must agree entry by entry (the tile never changes a result) */
    auto run = [&](int k) {
        const EpRaw e{out, 0, Np, NULL};
        if (split)
            k ? gemm<GK_CN, 1, 0, 2>(c, g, e, 1) : gemm<GK_C, 1, 0, 2>(c, g, e, 1);
        else if (one)
            k == 0 ? gemm<GK_P, 0, 0, 0>(c, g, e, 1) : k == 1 ? gemm<GK_PL, 0, 0, 0>(c, g, e, 1)
            : k == 2 ? gemm<GK_PN, 0, 0, 0>(c, g, e, 1) : gemm<GK_PM, 0, 0, 0>(c, g, e, 1);
        else if (cz == 64)
            k ? gemm<GK_CN, 1, 0, 1>(c, g, e, 1) : gemm<GK_C, 1, 0, 1>(c, g, e, 1);
        else
            k ? gemm<GK_CN, 2, 0, 1>(c, g, e, 1) : gemm<GK_C, 2, 0, 1>(c, g, e, 1);
    };
    std::vector<int> ho((size_t)Rp * Np), hk;
    int tile_bad = 0;
    for (int k = 0; k < (one ? 4 : 2); k++) {
        run(k);
        std::vector<int> &hx = k ? hk : ho;
        hx.resize((size_t)Rp * Np);
        d2h(hx.data(), out, sizeof(int) * hx.size());
        if (k && hk != ho) {
            fprintf(stderr, "csum unit: configuration %d differs from the 128 x 128 tile (%d x %d x %d, cz %d%s)\n", k, R, N, K,
                    cz, split ? ", split" : "");
            tile_bad = 1;
        }
    }
    for (int r = 0; r < R; r++)
        for (int n = 0; n < N; n++) {
            int v = ho[(size_t)r * Np + n];
            Cv[(size_t)r * N + n] = v;
            Ce[(size_t)r * N + n] = v ? hrA[r] + hrB[n] - g.Wd : 0;
        }
    dfree(dB1);
    dfree(dsE);
    dfree(dA);
    dfree(dB);
    dfree(deA);
    dfree(deB);
    dfree(rA);
    dfree(rB);
    dfree(out);
    return g_nb_err || tile_bad ? -1 : 0;
}

/* The engine's chunk alignment forms on the device, as KGemm::align computes them from al_prep(ta[i], wd[i]):
 * out_row[i] = al_row (and al_col with the factor of tb = 0 must agree, else INT_MIN); out_r1[i] = al_r1 with tb[i]; out_col[i] =
 * al_col with the column factor of tb[i] (0 if tb > P + 1). */
int nbg_unit_align2(int n, const int *p, const int *ta, const int *tb, const int *wd, int *out_row, int *out_r1,
                    int *out_col) {
    g_nb_err = 0;
    int *d = (int *)dmalloc(sizeof(int) * 7 * (size_t)n);
    h2d(d, p, sizeof(int) * n);
    h2d(d + n, ta, sizeof(int) * n);
    h2d(d + 2 * (size_t)n, tb, sizeof(int) * n);
    h2d(d + 3 * (size_t)n, wd, sizeof(int) * n);
    nb_for(n, NB_LAMBDA(i64 i) {
        const int W = d[3 * (i64)n + i], P1 = 1 + imax(W, 0), M = -(1 << P1), tbv = d[2 * (i64)n + i], v = d[i];
        const AlP R = al_prep<0>(d[(i64)n + i], W), P = al_prep<1>(d[(i64)n + i], W);
        const int row = al_row(v, R.mul, R.bias, R.sh);
        d[4 * (i64)n + i] = row == al_col(v, M, P.bn, P.mr) ? row : INT_MIN;
        d[5 * (i64)n + i] = al_r1(v, M, P.mr, tbv);
        d[6 * (i64)n + i] = al_col(v, al_mc(tbv, P1), P.bn, P.mr);
    });
    d2h(out_row, d + 4 * (size_t)n, sizeof(int) * n);
    d2h(out_r1, d + 5 * (size_t)n, sizeof(int) * n);
    d2h(out_col, d + 6 * (size_t)n, sizeof(int) * n);
    dfree(d);
    return g_nb_err ? -1 : 0;
}

/* Attention fragment reuse (tests): S = qA kK^T with the key rows permuted, once with A from shared memory (wstep) and
 * once with A in registers (at_ldA, at_mmaA); then a small int8 function of each score packed into A fragments in
 * registers and multiplied by vT (at_mmaA). Outputs in logical key / channel order. */
NH_HD int at_unit_map(int s) { return ((s % 251) + 251) % 251 - 125; }
template <int BK> struct KAttnUnit {
    const int8_t *qA, *kK, *vT; /* [16][64] queries, [64][64] keys, [64][64] channels x keys */
    int *S1, *S2, *O;           /* [16][64] each */
    NB_HDM void operator()(int, int, int) const {
        NB_SMEM int8_t sA[16 * 64], sK[64 * 64], sV[64 * 64];
        NB_KREG FC Sa[WD(8)][NL][1][8];
        NB_KREG FC Sb[WD(8)][NL][8];
        NB_KREG FC Oa[WD(8)][NL][8];
        NB_KREG FA Pa[WD(8)][NL][2], Qa[WD(8)][NL][2];
        at_load64(sA, qA, 64, 0, 16, 0);
        at_ldp(sK, kK, 64, 0, 64, 0);
        at_load(sV, 4, vT, 64, 0, 64, 0);
        at_commit();
        at_wait();
        WLOOP(8, w) if (w == 0) {
            LLOOP(l) AT_EL(8) {
                Sa[WI][LI][0][nj].x[q] = 0;
                Sb[WI][LI][nj].x[q] = 0;
                Oa[WI][LI][nj].x[q] = 0;
            }
            wstep<BK, 1, 8>(Sa[WI], sA, 4, 0, sK, 4, 0, 0);
            wstep<BK, 1, 8>(Sa[WI], sA, 4, 0, sK, 4, 0, 2);
            at_ldA<BK>(&Qa[WI][0][0], 2, sA, 4, 0, 0);
            at_ldA<BK>(&Qa[WI][0][1], 2, sA, 4, 0, 2);
            at_mmaA<BK, 8>(Sb[WI], &Qa[WI][0][0], 2, sK, 4, 0);
            at_mmaA<BK, 8>(Sb[WI], &Qa[WI][0][1], 2, sK, 4, 2);
            LLOOP(l) {
                NB_UNROLL for (int f = 0; f < 2; f++) NB_UNROLL for (int k = 0; k < 4; k++) Pa[WI][LI][f].x[k] = 0;
                AT_EL(8) at_pack(&Pa[WI][LI][nj >> 2], nj & 3, q, at_unit_map(Sa[WI][LI][0][nj].x[q]));
            }
            at_mmaA<BK, 8>(Oa[WI], &Pa[WI][0][0], 2, sV, 4, 0);
            at_mmaA<BK, 8>(Oa[WI], &Pa[WI][0][1], 2, sV, 4, 2);
            LLOOP(l) AT_EL(8) {
                const int r = frow(l, 0, q), j = at_pcol(l, nj, q);
                S1[r * 64 + j] = Sa[WI][LI][0][nj].x[q];
                S2[r * 64 + j] = Sb[WI][LI][nj].x[q];
                O[r * 64 + fcol(l, nj, q)] = Oa[WI][LI][nj].x[q];
            }
        }
    }
};
/* The fallback counters of the attention backward since the context was created or last asked (AT_NCNT of them, in the
 * order of nbg_attn.cuh's enum); 0 without NBG_ATTN_STATS in the build. */
int nbg_attn_stats(nbg_ctx *c, int64_t *out) {
#ifdef NBG_ATTN_STATS
#ifdef __CUDACC__
    cudaSetDevice(c->dev);
    g_nb_stream = c->stream;
#endif
    i64 v[AT_NCNT];
    d2h(v, c->acnt, sizeof v);
    dzero(c->acnt, sizeof v);
    dsync();
    for (int i = 0; i < AT_NCNT; i++) out[i] = v[i];
    return AT_NCNT;
#else
    (void)c;
    (void)out;
    return 0;
#endif
}
/* 0: pass, 1: mismatch, 2: kernel path not available on device 0, -1: error */
int nbg_unit_attn(int kernel) {
    const int ac = nbg_arch_class(nbg_device_cc(0));
    if (ac < 0) return -1;
    if (kernel == NBG_KERNEL_TC && ac == 2) return 2;
    g_nb_err = 0;
    std::vector<int8_t> h(3 * 64 * 64);
    uint32_t st = 12345u;
    for (size_t i = 0; i < h.size(); i++) {
        st = st * 1664525u + 1013904223u;
        h[i] = (int8_t)((int)(st >> 24) % 255 - 127);
    }
    const int8_t *qA = h.data(), *kK = qA + 64 * 64, *vT = kK + 64 * 64; /* qA uses its first 16 rows */
    int8_t *d8 = (int8_t *)dmalloc(h.size());
    int *d32 = (int *)dmalloc(sizeof(int) * 3 * 16 * 64);
    h2d(d8, h.data(), h.size());
    if (kernel == NBG_KERNEL_TC)
        nb_cta<AT_NT>(1, 1, 1, KAttnUnit<1>{d8, d8 + 64 * 64, d8 + 2 * 64 * 64, d32, d32 + 1024, d32 + 2048});
    else
        nb_cta<AT_NT>(1, 1, 1, KAttnUnit<0>{d8, d8 + 64 * 64, d8 + 2 * 64 * 64, d32, d32 + 1024, d32 + 2048});
    std::vector<int> out(3 * 16 * 64);
    d2h(out.data(), d32, sizeof(int) * out.size());
    dfree(d8);
    dfree(d32);
    /* the 32-bit logit against the general form on the device: t in [-69, 10] and t = -2^29, scores of every size */
    int *dbad = (int *)dmalloc(sizeof(int)), nbad = 0;
    nb_for(81 * 4096, NB_LAMBDA(i64 i) {
        const int tt = (int)(i / 4096) - 70, t = tt == -70 ? -(1 << 29) : tt, k = (int)(i % 4096);
        const int S = ((k - 2048) * 511 + (k & 7)) >> (k % 20);
        if ((i64)nh_x32(S, 10 - t) != nh_x16(S, t)) at_addi(dbad, 1);
    });
    /* the 32-bit exponential on its whole domain, and P's one-product division, on the device */
    nb_for(40 * 65536 + 1, NB_LAMBDA(i64 i) {
        if ((i64)nh_iexp32((unsigned)i) != iexp_(-i)) at_addi(dbad, 1);
        const unsigned Z = 65554u + (unsigned)((u64)i * 819u); /* up to 2^31 - 2^20 */
        unsigned R;
        int sh;
        nh_prow(Z, &R, &sh);
        const int ex = (int)((u64)i * 7919u % 65555u);
        if ((i64)nh_pq(ex, R, sh) != rdiv_((i64)ex * 32768, (i64)Z)) at_addi(dbad, 1);
    });
    d2h(&nbad, dbad, sizeof(int));
    dfree(dbad);
    if (g_nb_err) return -1;
    int bad = nbad != 0;
    for (int i = 0; i < 16; i++) {
        int v[64];
        for (int j = 0; j < 64; j++) {
            int s = 0;
            for (int c = 0; c < 64; c++) s += qA[i * 64 + c] * kK[j * 64 + c];
            bad |= out[i * 64 + j] != s || out[1024 + i * 64 + j] != s;
            v[j] = at_unit_map(s);
        }
        for (int c = 0; c < 64; c++) {
            int o = 0;
            for (int j = 0; j < 64; j++) o += v[j] * vT[c * 64 + j];
            bad |= out[2048 + i * 64 + c] != o;
        }
    }
    return bad;
}

/* ------------------------------------------------------------------ host layout tests */
/* Shared-memory wavefronts of one warp-wide access: lane byte addresses addr[32] of w-byte accesses (w = 4, 8, 16:
 * phases of 32, 16, 8 lanes; ldmatrix.x4 is four phases of eight row addresses). Distinct words in one bank cost one
 * wavefront each; equal words are broadcast. Conflict-free: one wavefront per phase. */
static int sm_waves(const int *addr, int w) {
    const int lp = w == 16 ? 8 : (w == 8 ? 16 : 32);
    int waves = 0;
    for (int p0 = 0; p0 < 32; p0 += lp) {
        int mx = 0;
        for (int b = 0; b < 32; b++) {
            int words[128], nw = 0;
            for (int l = p0; l < p0 + lp; l++)
                for (int k = 0; k < w / 4; k++) {
                    int wd = addr[l] / 4 + k, seen = 0;
                    if ((wd & 31) != b) continue;
                    for (int i = 0; i < nw; i++) seen |= words[i] == wd;
                    if (!seen) words[nw++] = wd;
                }
            mx = nw > mx ? nw : mx;
        }
        waves += mx;
    }
    return waves;
}
static int layout_bad(const char *cfg, const char *what, int w, int x, int waves, int want) {
    if (waves == want) return 0;
    fprintf(stderr, "layout %s: %s (warp %d, %d): got %d, want %d\n", cfg, what, w, x, waves, want);
    return 1;
}
/* every shared-memory access pattern of a GEMM configuration's main loop */
template <class Cfg> static int layout_cfg(const char *nm) {
    typedef typename Cfg::L L;
    enum { KT = Cfg::KT, NC = KT / 16 };
    const int RPT = L::NT / NC, CS = nb_imax(Cfg::BM * NC / L::NT, Cfg::BN * NC / L::NT);
    int bad = 0, a[32];
    for (int w = 0; w < L::NW; w++) {
        const int wm = w / L::WGN, wn = w % L::WGN, ar0 = wm * L::WM, br0 = wn * L::WN;
        for (int j = 0; j < CS; j++) { /* cp.async / staged 16-byte copies into a stage */
            for (int l = 0; l < 32; l++) a[l] = eng_dst<NC>(w * 32 + l, j, RPT);
            bad += layout_bad(nm, "copy slot", w, j, sm_waves(a, 16), 4);
        }
        for (int ks = 0; ks < KT / 32; ks++) {
            /* the engine's derived offsets against the direct swizzle: k-step ks at ^ (ks << 5), fragment mi at
             * + 16 KT mi, pair nj / 2 at + 16 KT (nj / 2) */
            for (int l = 0; l < 32; l++) {
                for (int mi = 0; mi < L::MI; mi++) {
                    const int want = soff(ar0 + mi * 16 + (l & 7) + ((l >> 3) & 1) * 8, 2 * ks + (l >> 4), NC);
                    bad += layout_bad(nm, "A offset", w, mi, (eng_a_off<NC>(ar0, l) ^ (ks << 5)) + mi * 16 * KT, want);
                }
                for (int nj = 0; nj < L::NJ; nj += 2) {
                    const int want = soff(br0 + (nj + (l >> 4)) * 8 + (l & 7), 2 * ks + ((l >> 3) & 1), NC);
                    bad += layout_bad(nm, "B offset", w, nj, (eng_b_off<NC>(br0, l) ^ (ks << 5)) + (nj >> 1) * 16 * KT, want);
                }
            }
            for (int mi = 0; mi < L::MI; mi++) {
                for (int l = 0; l < 32; l++) a[l] = (eng_a_off<NC>(ar0, l) ^ (ks << 5)) + mi * 16 * KT;
                bad += layout_bad(nm, "ldmatrix A", w, mi, sm_waves(a, 16), 4);
            }
            for (int nj = 0; nj < L::NJ; nj += 2) {
                for (int l = 0; l < 32; l++) a[l] = (eng_b_off<NC>(br0, l) ^ (ks << 5)) + (nj >> 1) * 16 * KT;
                bad += layout_bad(nm, "ldmatrix B", w, nj, sm_waves(a, 16), 4);
            }
        }
        { /* dp4a: the 4-byte words of one slice (A: rows 16 mi + 8 h + g, B: rows 8 nj + 2 tg + e) against soff */
            for (int sl = 0; sl < KT / 4; sl++)
                for (int l = 0; l < 32; l++) {
                    const int g = l >> 2, tg = l & 3, xa = (NC == 8 ? g : (g >> 1) & 3) << 4;
                    const int ka = (((sl >> 2) << 4) ^ xa) + 4 * (sl & 3);
                    for (int mi = 0; mi < L::MI; mi++)
                        for (int h = 0; h < 2; h++) {
                            const int r = ar0 + mi * 16 + h * 8 + g;
                            bad += layout_bad(nm, "dp4a A word", w, sl, (ar0 + g) * KT + (mi * 16 + h * 8) * KT + ka, soff(r, sl >> 2, NC) + 4 * (sl & 3));
                        }
                    for (int e = 0; e < 2; e++) {
                        const int xb = (NC == 8 ? 2 * tg + e : tg) << 4, kb = (((sl >> 2) << 4) ^ xb) + 4 * (sl & 3);
                        for (int nj = 0; nj < L::NJ; nj++) {
                            const int r = br0 + nj * 8 + 2 * tg + e;
                            bad += layout_bad(nm, "dp4a B word", w, sl, (br0 + 2 * tg) * KT + (nj * 8 + e) * KT + kb, soff(r, sl >> 2, NC) + 4 * (sl & 3));
                        }
                    }
                }
        }
        if (Cfg::CHUNKED) {
            for (int mi = 0; mi < L::MI; mi++)
                for (int h = 0; h < 2; h++) { /* the row-parameter ring (16 bytes per row, broadcast within a quad) */
                    for (int l = 0; l < 32; l++) a[l] = L::row(w, l, mi, 2 * h) * 16;
                    bad += layout_bad(nm, "row parameters", w, mi, sm_waves(a, 16), 4);
                }
            for (int nj = 0; nj < L::NJ; nj++)
                for (int e = 0; e < 2; e++) { /* the column ring */
                    for (int l = 0; l < 32; l++) a[l] = L::col(w, l, nj, e) * 4;
                    bad += layout_bad(nm, "column offsets", w, nj, sm_waves(a, 4), 1);
                }
            for (int v = 0; v < L::MI * L::NJ; v++) { /* parked sums */
                for (int l = 0; l < 32; l++) a[l] = ((w * L::MI * L::NJ + v) * 32 + l) * 16;
                bad += layout_bad(nm, "park", w, v, sm_waves(a, 16), 4);
            }
        }
    }
    return bad;
}
/* the epilogues' derived staged addresses (ep_ra, ep_ca) against ep_ro and h2_off */
template <class Cfg> static int layout_staged(const char *nm) {
    typedef typename Cfg::L L;
    int bad = 0;
    for (int JF = 2; JF <= (L::NJ < 4 ? (int)L::NJ : 4); JF *= 2) /* 16- and 32-column parts */
    for (int w = 0; w < L::NW; w++)
        for (int l = 0; l < 32; l++)
            for (int hf = 0; hf < L::NJ / JF; hf++) {
                const int rl = L::row(w, l, 0, 0), c0 = L::col(w, l, JF * hf, 0);
                const int a0 = ep_ro<L::BN>(rl, c0), b0 = h2_off(c0, rl);
                for (int mi = 0; mi < L::MI; mi++)
                    for (int h = 0; h < 2; h++)
                        for (int nj = 0; nj < JF; nj++)
                            for (int e = 0; e < 2; e++) {
                                const int r = L::row(w, l, mi, 2 * h), c = L::col(w, l, JF * hf + nj, e);
                                bad += layout_bad(nm, "staged row address", w, l, ep_ra<L::BN>(a0, mi, h, nj, e), ep_ro<L::BN>(r, c));
                                bad += layout_bad(nm, "staged column address", w, l, ep_ca(b0, mi, h, nj, e), h2_off(c, r));
                            }
            }
    return bad;
}
/* Bank conflicts of every configuration's access patterns (0: none). */
int nbg_unit_layout(void) {
    return layout_staged<GCfg<0, GK_P>>("P") + layout_staged<GCfg<0, GK_PL>>("PL") + layout_staged<GCfg<0, GK_PN>>("PN") +
           layout_staged<GCfg<0, GK_C>>("C") + layout_staged<GCfg<1, GK_C64>>("C64") +
           layout_cfg<GCfg<0, GK_P>>("P") + layout_cfg<GCfg<0, GK_C>>("C") + layout_cfg<GCfg<1, GK_C64>>("C64") +
           layout_cfg<GCfg<1, GK_P>>("P (class 1)") + layout_cfg<GCfg<1, GK_C>>("C (class 1)") +
           layout_cfg<GCfg<0, GK_PL>>("PL") + layout_cfg<GCfg<0, GK_PN>>("PN") + layout_cfg<GCfg<0, GK_PM>>("PM") +
           layout_cfg<GCfg<0, GK_CN>>("CN") + layout_cfg<GCfg<1, GK_PN>>("PN (class 1)") + layout_cfg<GCfg<1, GK_CN>>("CN (class 1)");
}

/* ------------------------------------------------------------------ GEMM microbenchmark (tests) */
/* Epilogue of the benchmark: every value is folded into one checksum (keeps the products alive; order-free). */
struct EpSink {
    u32 *sum;
    template <class L> static constexpr int smem() { return 0; }
    template <class L> NB_DM void run(EP_ARGS) const {
        (void)g;
        (void)z;
        (void)aux;
        (void)sm;
        WLOOP(L::NW, w) LLOOP(l) {
            u32 a = 0;
            EL_FOR {
                u32 r = (u32)EL_ROW(w, l, mi, q), c = (u32)EL_COL(w, l, nj, q);
                a += (u32)res[WI][LI][mi][nj].x[q] * (r * 2654435761u + c * 40503u + 1u);
            }
            at_addu(sum, a);
        }
    }
};
/* Tile candidates on a product: plain (one chunk) and chunked (cz 64 or 128; alignment form rk 0 row-only, as with
 * weights, or 1 rank 1, both operands token-blocked), each with the production raster rule */
template <int BK, int AC, int KIND, int CKT, int RK> static void bench_go(const GemmP &g, u32 *sum) {
    if constexpr (KIND == GK_PL && AC != 0) { /* the large tile needs class 0's shared memory */
        NB_FAIL("configuration not available on this architecture class");
    } else {
        typedef KGemm<BK, AC, KIND, CKT, 0, EpSink, RK> KG;
        typedef GCfg<AC, KIND> Cfg;
        nb_cta_dyn<Cfg::NT, Cfg::MINB>(gemm_ctas<Cfg>(g), 1, 1, KG::SMEM, KG{g, EpSink{sum}});
    }
}
enum { BK_P = 0, BK_PL, BK_PN, BK_PM, BK_C, BK_CN, NBCFG };
static const char *const g_bcfg_name[NBCFG] = {"P  128 x 128, 8 warps", "PL 128 x 256, 8 warps of 64 x 64",
                                               "PN 128 x 64, 2 CTAs per SM", "PM 64 x 128, 2 CTAs per SM",
                                               "C  128 x 128, 8 warps", "CN 128 x 64, 2 CTAs per SM"};
static int bcfg_kind(int cfg) {
    static const int k[NBCFG] = {GK_P, GK_PL, GK_PN, GK_PM, GK_C, GK_CN};
    return k[cfg];
}
template <int BK, int AC> static void bench_ac(const GemmP &g, int cfg, int rk, u32 *sum) {
    switch (cfg * 4 + (g.cz == 128) * 2 + rk) {
    case BK_P * 4: bench_go<BK, AC, GK_P, 0, 0>(g, sum); break;
    case BK_PL * 4: bench_go<BK, AC, GK_PL, 0, 0>(g, sum); break;
    case BK_PN * 4: bench_go<BK, AC, GK_PN, 0, 0>(g, sum); break;
    case BK_PM * 4: bench_go<BK, AC, GK_PM, 0, 0>(g, sum); break;
    case BK_C * 4: bench_go<BK, AC, GK_C, 1, 0>(g, sum); break;
    case BK_C * 4 + 1: bench_go<BK, AC, GK_C, 1, 1>(g, sum); break;
    case BK_C * 4 + 2: bench_go<BK, AC, GK_C, 2, 0>(g, sum); break;
    case BK_C * 4 + 3: bench_go<BK, AC, GK_C, 2, 1>(g, sum); break;
    case BK_CN * 4: bench_go<BK, AC, GK_CN, 1, 0>(g, sum); break;
    case BK_CN * 4 + 1: bench_go<BK, AC, GK_CN, 1, 1>(g, sum); break;
    case BK_CN * 4 + 2: bench_go<BK, AC, GK_CN, 2, 0>(g, sum); break;
    case BK_CN * 4 + 3: bench_go<BK, AC, GK_CN, 2, 1>(g, sum); break;
    default: NB_FAIL("bench configuration");
    }
}

volatile int nbg_bench_active = 0;
/* Times tile configuration `cfg` (-1: how many there are) on a product of nz attempts, each R x N x K with chunk cz
 * (0: one chunk) and alignment form rk: A per attempt (contiguous), B shared by the attempts (weights) or per attempt
 * (bper, weight gradients). Returns the milliseconds per product and the checksum (equal for every configuration), or
 * -1 when the configuration does not take the product. The product first runs for about a second untimed (clock and
 * power settle: a power-capped card drops well below its boost clock), then for at least two seconds and iters runs
 * with nbg_bench_active set. */
double nbg_gemm_bench(int cfg, int kernel, int R, int N, int K, int cz, int rk, int nz, int bper, int iters, uint32_t *checksum,
                      const char **name) {
    if (cfg < 0) return NBCFG;
    if (cfg >= NBCFG) return -1;
    if (name) *name = g_bcfg_name[cfg];
    const int plain = cfg < BK_C, ac = nbg_arch_class(nbg_device_cc(0));
    if (plain != !cz || (cfg == BK_PL && ac != 0)) return -1;
    if (N % 64 || K % 64 || (cz && cz != 64 && cz != 128) || (cz && K % cz)) return -1;
    g_nb_err = 0;
    const int nq = cz ? K / cz : 1, nB = bper ? nz : 1;
    const size_t RA = (size_t)R * nz, NB_ = (size_t)N * nB;
    std::vector<int8_t> hA(RA * K), hB(NB_ * K);
    std::vector<int> heA(RA * nq), heB(NB_ * nq), hrA(RA, EDEAD), hrB(NB_, EDEAD);
    uint64_t x = 88172645463325252ull;
    auto rnd = [&]() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return x;
    };
    for (auto &v : hA) v = (int8_t)((int)(rnd() % 255) - 127);
    for (auto &v : hB) v = (int8_t)((int)(rnd() % 255) - 127);
    for (size_t r = 0; r < RA; r++)
        for (int q = 0; q < nq; q++) hrA[r] = imax(hrA[r], heA[r * nq + q] = (int)(rnd() % 13) - 6);
    for (size_t n = 0; n < NB_; n++)
        for (int q = 0; q < nq; q++) hrB[n] = imax(hrB[n], heB[n * nq + q] = (int)(rnd() % 13) - 6);
    int8_t *dA = (int8_t *)dmalloc(hA.size()), *dB = (int8_t *)dmalloc(hB.size());
    int *deA = (int *)dmalloc(sizeof(int) * heA.size()), *deB = (int *)dmalloc(sizeof(int) * heB.size());
    int *drA = (int *)dmalloc(sizeof(int) * RA), *drB = (int *)dmalloc(sizeof(int) * NB_);
    u32 *dsum = (u32 *)dmalloc(sizeof(u32));
    h2d(dA, hA.data(), hA.size());
    h2d(dB, hB.data(), hB.size());
    h2d(deA, heA.data(), sizeof(int) * heA.size());
    h2d(deB, heB.data(), sizeof(int) * heB.size());
    h2d(drA, hrA.data(), sizeof(int) * RA);
    h2d(drB, hrB.data(), sizeof(int) * NB_);
    GemmP g;
    memset(&g, 0, sizeof g);
    g.R = R;
    g.N = N;
    g.K = K;
    g.cz = cz;
    g.Wd = cz ? wdof(cz, Q8, Q8, nq) : 0;
    g.nz = nz;
    const i64 zk = (i64)N * K, zq = (i64)N * nq;
    g.A = op_act(dA, (i64)R * K, K, deA, (i64)R * nq, nq, cz ? 1 : 0, cz ? drA : NULL, R);
    if (cz && !rk) /* row-only: one exponent per row of B, constant along the reduction */
        g.B = op_act(dB, bper ? zk : 0, K, deB, bper ? zq : 0, nq, 0, NULL, 0);
    else
        g.B = op_act(dB, bper ? zk : 0, K, deB, bper ? zq : 0, nq, cz ? 1 : 0, cz ? drB : NULL, bper ? N : 0);
    g.rg = raster_group(g, nz, nb_gbn(bcfg_kind(cfg)), 1);
    const int sel = ac * 2 + (kernel == NBG_KERNEL_TC ? 1 : 0);
    auto run = [&]() {
        switch (sel) {
        case 0: bench_ac<0, 0>(g, cfg, rk, dsum); break;
        case 1: bench_ac<1, 0>(g, cfg, rk, dsum); break;
        case 2: bench_ac<0, 1>(g, cfg, rk, dsum); break;
        case 3: bench_ac<1, 1>(g, cfg, rk, dsum); break;
        case 4: bench_ac<0, 2>(g, cfg, rk, dsum); break;
        default: NB_FAIL("tensor-core path on architecture class 2");
        }
    };
    dzero(dsum, sizeof(u32));
    run();
    dsync();
    d2h(checksum, dsum, sizeof(u32));
    /* one synchronized run sizes the blocks, so that the queue never holds more than about a tenth of a second */
    double t0 = now_ms();
    run();
    dsync();
    const double one = now_ms() - t0;
    const int blk = one >= 100 ? 1 : (int)(100 / (one > 0.01 ? one : 0.01)) + 1;
    auto block = [&]() {
        for (int i = 0; i < blk; i++) run();
        dsync();
    };
    for (t0 = now_ms(); now_ms() - t0 < 1000;) block();
    long long n = 0;
    nbg_bench_active = 1;
    for (t0 = now_ms(); now_ms() - t0 < 2000 || n < iters; n += blk) block();
    const double ms = (now_ms() - t0) / (double)n;
    nbg_bench_active = 0;
    dfree(dA);
    dfree(dB);
    dfree(deA);
    dfree(deB);
    dfree(drA);
    dfree(drB);
    dfree(dsum);
    return g_nb_err ? -1 : ms;
}

/* ------------------------------------------------------------------ issue-rate microbenchmark (tests) */
/* Chains of one integer operation (or two alternating ones) on eight live registers, every input a recent result of
 * another chain, so that neither compiler stage can fold them and the dependent distance (eight) hides the latency:
 * the time per operation is the issue interval of its pipe. The alignment entries are one element's term and add. */
enum { PB_ADD = 0, PB_LOP, PB_SHF, PB_MNX, PB_MAD, PB_HI, PB_WIDE, PB_ADD_LOP, PB_ADD_MAD, PB_SHF_WIDE, PB_AL_ROW, PB_AL_SHIFT, PB_AL_COL, PB_AL_R1, NPB };
static const struct { const char *name; int ops; } g_pb[NPB] = {
    {"IADD3", 1}, {"LOP3", 1}, {"SHF (variable)", 1}, {"IMNMX", 1}, {"IMAD", 1}, {"IMAD.HI", 1}, {"IMAD.WIDE (rounded high word)", 1},
    {"IADD3, LOP3 alternating", 1}, {"IADD3, IMAD alternating", 1}, {"SHF, IMAD.WIDE alternating", 1},
    {"chunk alignment al_row (3 operations)", 3}, {"chunk alignment, rank 1 by shifts (5 operations)", 5}, {"chunk alignment al_col (3 operations)", 3},
    {"chunk alignment al_r1 (4 operations)", 4}};
template <int OP> NB_D u32 pb_op(u32 a, u32 b, u32 c, int i) {
    switch (OP) {
    case PB_ADD: return a + b;
    case PB_LOP: return (a ^ b) | c;
    case PB_SHF: return nh_srl(a, (int)b);
    case PB_MNX: return (u32)imin((int)a, (int)b);
    case PB_MAD: return a * b + c;
    case PB_HI: return (u32)nh_mulhi((int)a, (int)b);
    case PB_WIDE: return nh_umadhi(a, b, 0, 0x80000000u);
    case PB_ADD_LOP: return i & 1 ? a + b : (a ^ b) | c;
    case PB_ADD_MAD: return i & 1 ? a + b : a * b + c;
    case PB_SHF_WIDE: return i & 1 ? nh_srl(a, (int)b) : nh_umadhi(a, b, 0, 0x80000000u);
    case PB_AL_ROW: return a + (u32)al_row((int)b, (int)c, (int)(c + 1), i + 1);
    case PB_AL_SHIFT: {
        const int x = nh_sra((int)(b * c), (int)(c & 15) + i);
        return a + (u32)(x - (x >> 1));
    }
    case PB_AL_COL: return a + (u32)al_col((int)b, (int)c, (int)(c + 1), (int)(c + 2));
    default: return a + (u32)al_r1((int)b, (int)c, (int)(c + 1), (int)(c & 15) + i);
    }
}
template <int OP> struct KPipe {
    int n;
    u32 k; /* the alignment entries' parameters (a launch constant, so that they are not folded) */
    u32 *out;
    NB_HDM void operator()(int bx, int, int) const {
        enum { AL = OP >= PB_AL_ROW };
        TLOOP(256, tid) {
            u32 v[8];
            NB_UNROLL for (int i = 0; i < 8; i++) v[i] = (u32)(bx * 256 + tid) * 2654435761u + (u32)i * 40503u + k;
            const u32 kp = (u32)tid * k + 3u;
            NB_NOUNROLL for (int it = 0; it < n; it++) NB_UNROLL for (int r = 0; r < 8; r++) NB_UNROLL for (int i = 0; i < 8; i++)
                v[i] = pb_op<OP>(v[i], v[(i + 3) & 7], AL ? kp : v[(i + 5) & 7], i);
            u32 s = 0;
            NB_UNROLL for (int i = 0; i < 8; i++) s ^= v[i];
            at_addu(out, s);
        }
    }
};
template <int OP> static void pb_go(int op, int ctas, int n, u32 *out) {
    if constexpr (OP < NPB) {
        if (op == OP)
            nb_cta<256>(ctas, 1, 1, KPipe<OP>{n, 77u, out});
        else
            pb_go<OP + 1>(op, ctas, n, out);
    } else {
        NB_FAIL("pipe benchmark operation");
    }
}
/* Nanoseconds per operation and warp scheduler (four per SM) of operation op, *ops source operations per chain step;
 * times the SM clock: the issue interval in cycles. op < 0: the number of operations. -1 on error. */
double nbg_pipe_bench(int op, const char **name, int *ops) {
    if (op < 0) return NPB;
    if (op >= NPB) return -1;
    g_nb_err = 0;
    int sms = 1, n = 4;
#ifdef __CUDACC__
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) return -1;
    n = 20000;
#endif
    *name = g_pb[op].name;
    *ops = g_pb[op].ops;
    u32 *out = (u32 *)dmalloc(sizeof(u32));
    const int ctas = 4 * sms; /* 32 warps per SM, all resident */
    double t0;
    for (t0 = now_ms(); now_ms() - t0 < 300;) {
        pb_go<0>(op, ctas, n, out);
        dsync();
    }
    long long runs = 0;
    nbg_bench_active = 1;
    for (t0 = now_ms(); now_ms() - t0 < 1000; runs++) {
        pb_go<0>(op, ctas, n, out);
        dsync();
    }
    const double ns = (now_ms() - t0) * 1e6 / (double)runs / (8.0 * 64.0 * n); /* 8 warps per scheduler, 64 steps each */
    nbg_bench_active = 0;
    dfree(out);
    return g_nb_err ? -1 : ns;
}
