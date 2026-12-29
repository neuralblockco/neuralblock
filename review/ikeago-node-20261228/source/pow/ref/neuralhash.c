/* NeuralHash C reference, v1.1. Section numbers (§) refer to the integer NeuralHash rules, which is normative; this
 * file follows it operation by operation. Products are written as plain loops over int16 operands with int32 chunk
 * sums, so that the compiler vectorizes them; nothing here depends on the order of a reduction except where the
 * rules say the reduction is exact. */
#include "neuralhash.h"

#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "blake3_min.h"
#include "chacha8.h"

typedef int64_t i64;
typedef __int128 i128;
typedef unsigned __int128 u128;

#define Q8 ((i64)127)
#define Q16 ((i64)32512)
#define Q30 ((i64)((1 << 30) - 1))
#define X40 ((i64)40 * 65536)
#define TB NH_TB
#define KB NH_KB
#define VB NH_VB

/* Allocation. A failure ends the process with a message: the functions of the reference have no partial result to
 * return, and a null pointer is never used. The check stays when NDEBUG removes the asserts. A size of zero is
 * allocated as one byte, so a successful call never returns null. The contents are as malloc / calloc / realloc
 * give them, so no result depends on these wrappers. */
static void oom_(size_t n) {
    fprintf(stderr, "neuralhash: out of memory (%zu bytes)\n", n);
    abort();
}
static void *xmalloc_raw(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) oom_(n);
    return p;
}
static void *xcalloc(size_t k, size_t size) {
    void *p = calloc(k ? k : 1, size ? size : 1);
    if (!p) oom_(k * size);
    return p;
}
static void *xrealloc(void *q, size_t n) {
    void *p = realloc(q, n ? n : 1);
    if (!p) oom_(n);
    return p;
}
static void *xmalloc(size_t n) { return xcalloc(1, n); }
#define NEW(type, n) ((type *)xmalloc(sizeof(type) * (size_t)(n)))

/* An arena: every allocation is freed by arena_free. */
typedef struct {
    void **p;
    size_t n, cap;
} arena_t;
static void *arena_new(arena_t *a, size_t bytes) {
    if (a->n == a->cap) {
        a->cap = a->cap ? 2 * a->cap : 64;
        a->p = xrealloc(a->p, a->cap * sizeof(void *));
        assert(a->p);
    }
    return a->p[a->n++] = xmalloc(bytes);
}
static void arena_free(arena_t *a) {
    for (size_t i = 0; i < a->n; i++) free(a->p[i]);
    free(a->p);
    memset(a, 0, sizeof *a);
}
#define ANEW(a, type, n) ((type *)arena_new((a), sizeof(type) * (size_t)(n)))

static int64_t bind_pos(const uint8_t seed[32], int i, int64_t n);
void nh_bsum_cbytes(const nh_bsum *b, int64_t c, uint8_t out[NH_BIND_CHUNK * 4]);
/* cbytes(c) of the attempt's bound sum: from o->bsum, or from o->bind_fetch (a failed fetch sets r->bind_failed and
 * leaves zeros; the ticket is then not valid) */
static void bind_chunk(const nh_opts *o, const nh_bsum *bs, int64_t c, uint8_t *out, nh_result *r) {
    if (bs) {
        nh_bsum_cbytes(bs, c, out);
        return;
    }
    memset(out, 0, NH_BIND_CHUNK * 4);
    if (o->bind_fetch(o->bind_ctx, c, out) != 0) r->bind_failed = 1;
}

/* ---------------------------------------------------------------- §1 primitives */
static i64 floordiv128(i128 a, i128 b) {
    i128 q = a / b;
    if ((a % b) != 0 && ((a < 0) != (b < 0))) q--;
    assert(q == (i64)q);
    return (i64)q;
}
static i64 floordiv(i64 a, i64 b) { return floordiv128(a, b); }

/* rshift(x, s) = floor((x + 2^(s-1)) / 2^s); 0 whenever |x| < 2^(s-1), so large s are clamped. */
static i64 rshift_(i64 x, int s) {
    if (s <= 0) return x;
    if (s >= 100) return 0;
    i128 y = (i128)x + ((i128)1 << (s - 1));
    return floordiv128(y, (i128)1 << s);
}

static i64 shift_(i64 x, int s) {
    if (s >= 0) return rshift_(x, s);
    if (x == 0) return 0;
    assert(-s < 64);
    i128 y = (i128)x * ((i128)1 << (-s));
    assert(y == (i64)y);
    return (i64)y;
}

static i64 clip(i64 x, i64 lo, i64 hi) { return x < lo ? lo : (x > hi ? hi : x); }

static i64 sat_shift(i64 x, int s, i64 lim) {
    if (x == 0) return 0;
    if (s >= 0) return clip(rshift_(x, s), -lim, lim);
    if (-s >= 62) return x > 0 ? lim : -lim; /* every lim used is <= 2^47 */
    i128 y = (i128)x * ((i128)1 << (-s));
    if (y > lim) return lim;
    if (y < -lim) return -lim;
    return (i64)y;
}

static i64 rdiv(i64 a, i64 b) { return floordiv128((i128)2 * a + b, (i128)2 * b); }
static i64 tdiv(i64 a, int k) { return a / ((i64)1 << k); }
static int sign_(i64 x) { return (x > 0) - (x < 0); }
static i64 iabs(i64 x) { return x < 0 ? -x : x; }

static int bitlen(uint64_t v) {
    int n = 0;
    while (v) {
        n++;
        v >>= 1;
    }
    return n;
}
static int clog2(i64 n) { return bitlen((uint64_t)(n - 1)); }

static i64 isqrt_(i64 v) {
    uint64_t x = (uint64_t)v, r = 0, bit = (uint64_t)1 << 62;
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
    return (i64)r;
}

/* Exact int32 dot product of two int16 vectors (the rules' bounds keep every use below 2^31). */
static int32_t dot16(const int16_t *restrict a, const int16_t *restrict b, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}

/* The same in 64 bits: the one Q16 x Q16 product (attention dV), whose 128-entry chunk partials reach 2^37. A kernel
 * forms the same exact integer from four int8 digit planes (§2.4 item 1). */
static int64_t dot16w(const int16_t *restrict a, const int16_t *restrict b, int n) {
    int64_t s = 0;
    for (int i = 0; i < n; i++) s += (int64_t)a[i] * (int64_t)b[i];
    return s;
}

/* ---------------------------------------------------------------- §2.1 asum, §2.2 req */
static i64 asum_(const i64 *v, const int32_t *e, int n, int32_t *E_out) {
    int have = 0, M = 0;
    for (int i = 0; i < n; i++) {
        if (!v[i]) continue;
        int m = e[i] + bitlen((uint64_t)iabs(v[i]));
        if (!have || m > M) M = m;
        have = 1;
    }
    if (!have) {
        *E_out = 0;
        return 0;
    }
    int E = M - 46;
    i64 s = 0;
    for (int i = 0; i < n; i++)
        if (v[i]) s += shift_(v[i], E - e[i]);
    *E_out = E;
    return s;
}

/* The exponent of req: entries v[i * sv] with exponents e[i * se] (se = 0: one exponent for all). Returns 1 when the
 * set is not empty; an empty set gets E = 0. */
static int req_E(const i64 *v, long sv, const int32_t *e, long se, int n, i64 Q, int32_t *E_out) {
    int have = 0, E = 0, bq = bitlen((uint64_t)Q);
    for (int i = 0; i < n; i++) {
        i64 x = v[i * sv];
        if (!x) continue;
        int ei = e[i * se];
        int c = ei + bitlen((uint64_t)iabs(x)) - bq;
        if (iabs(shift_(x, c - ei)) > Q) c++;
        if (!have || c > E) E = c;
        have = 1;
    }
    *E_out = have ? E : 0;
    return have;
}

static int req_(const i64 *v, long sv, const int32_t *e, long se, int n, i64 Q, i64 *q, long sq, int32_t *E_out) {
    int live = req_E(v, sv, e, se, n, Q, E_out);
    for (int i = 0; i < n; i++) q[i * sq] = v[i * sv] ? shift_(v[i * sv], *E_out - e[i * se]) : 0;
    return live;
}

static int req16(const i64 *v, long sv, const int32_t *e, long se, int n, i64 Q, int16_t *q, long sq, int32_t *E_out) {
    int live = req_E(v, sv, e, se, n, Q, E_out);
    for (int i = 0; i < n; i++) q[i * sq] = (int16_t)(v[i * sv] ? shift_(v[i * sv], *E_out - e[i * se]) : 0);
    return live;
}

/* ---------------------------------------------------------------- §2.3 blocks */
/* rblk: each run of B entries of each row of [T][N] entries; exponents and liveness [T][N/B]. */
static void rblk(int T, int N, int B, const i64 *v, const int32_t *e, i64 Q, int16_t *q, int32_t *eq, uint8_t *lq) {
    int nb = N / B;
    for (int t = 0; t < T; t++)
        for (int b = 0; b < nb; b++) {
            size_t o = (size_t)t * N + (size_t)b * B;
            lq[t * nb + b] = (uint8_t)req16(v + o, 1, e + o, 1, B, Q, q + o, 1, &eq[t * nb + b]);
        }
}

/* cblk, written transposed: column n over token block b of [T][N] entries -> qT [N][T], exponents [N][T/TB]. */
static void cblkT(int T, int N, const i64 *v, const int32_t *e, i64 Q, int16_t *qT, int32_t *eq, uint8_t *lq) {
    int nb = T / TB;
    for (int n = 0; n < N; n++)
        for (int b = 0; b < nb; b++) {
            size_t o = (size_t)b * TB * N + n;
            lq[n * nb + b] =
                (uint8_t)req16(v + o, N, e + o, N, TB, Q, qT + (size_t)n * T + (size_t)b * TB, 1, &eq[n * nb + b]);
        }
}

/* tblk: TB x TB tiles of a [T][T] matrix of entries (e NULL: one exponent ec for all); exponents [T/TB][T/TB]. */
static void tblk(int T, const i64 *v, const int32_t *e, int32_t ec, i64 Q, int16_t *q, int32_t *eq, uint8_t *lq) {
    int nb = T / TB;
    i64 *tv = NEW(i64, TB * TB);
    int32_t *te = NEW(int32_t, TB * TB);
    int16_t *tq = NEW(int16_t, TB * TB);
    for (int bi = 0; bi < nb; bi++)
        for (int bj = 0; bj < nb; bj++) {
            for (int a = 0; a < TB; a++)
                for (int c = 0; c < TB; c++) {
                    size_t o = (size_t)(bi * TB + a) * T + (size_t)(bj * TB + c);
                    tv[a * TB + c] = v[o];
                    te[a * TB + c] = e ? e[o] : ec;
                }
            lq[bi * nb + bj] = (uint8_t)req16(tv, 1, te, 1, TB * TB, Q, tq, 1, &eq[bi * nb + bj]);
            for (int a = 0; a < TB; a++)
                for (int c = 0; c < TB; c++) q[(size_t)(bi * TB + a) * T + (size_t)(bj * TB + c)] = tq[a * TB + c];
        }
    free(tv);
    free(te);
    free(tq);
}

/* ---------------------------------------------------------------- §2.4 csum */
/* C[r][n] = sum_k A[r][k] B[k][n], B given transposed (Bt [N][K]); chunk q holds k in [cz q, cz q + cz). Block
 * exponents eA[r*nq+q] (liveness lA) and eB[n*nq+q] (lB). Result entries (Cv, Ce); a zero result is (0, 0). */
static void csum(int R, int N, int K, int cz, const int16_t *A, const int32_t *eA, const uint8_t *lA,
                 const int16_t *Bt, const int32_t *eB, const uint8_t *lB, i64 QA, i64 QB, i64 *Cv, int32_t *Ce) {
    int nq = K / cz;
    assert(nq * cz == K && nq >= 1);
    assert(nq >= 2 || (i64)cz * QA * QB <= (i64)INT32_MAX);
    if (nq == 1) {
        for (int r = 0; r < R; r++)
            for (int n = 0; n < N; n++) {
                i64 p = dot16(A + (size_t)r * K, Bt + (size_t)n * K, K);
                int live = lA[r] && lB[n];
                Cv[(size_t)r * N + n] = live ? p : 0;
                Ce[(size_t)r * N + n] = (live && p) ? eA[r] + eB[n] : 0;
            }
        return;
    }
    int Wd = 30 - bitlen((uint64_t)(cz * QA * QB)) - clog2(nq);
    int wide = (i64)cz * QA * QB > (i64)INT32_MAX; /* chunk partials beyond 32 bits: Q16 x Q16 */
    int *rmx = NEW(int, R), *cmx = NEW(int, N);
    uint8_t *rl = NEW(uint8_t, R), *cl = NEW(uint8_t, N);
    for (int r = 0; r < R; r++)
        for (int q = 0; q < nq; q++)
            if (lA[r * nq + q] && (!rl[r] || eA[r * nq + q] > rmx[r])) {
                rmx[r] = eA[r * nq + q];
                rl[r] = 1;
            }
    for (int n = 0; n < N; n++)
        for (int q = 0; q < nq; q++)
            if (lB[n * nq + q] && (!cl[n] || eB[n * nq + q] > cmx[n])) {
                cmx[n] = eB[n * nq + q];
                cl[n] = 1;
            }
    for (int r = 0; r < R; r++)
        for (int n = 0; n < N; n++) {
            size_t o = (size_t)r * N + n;
            Cv[o] = 0;
            Ce[o] = 0;
            if (!rl[r] || !cl[n]) continue;
            int X = rmx[r] + cmx[n] - Wd;
            i64 C = 0;
            for (int q = 0; q < nq; q++) {
                const int16_t *a = A + (size_t)r * K + (size_t)q * cz, *b = Bt + (size_t)n * K + (size_t)q * cz;
                i64 p = wide ? dot16w(a, b, cz) : dot16(a, b, cz);
                if (!p) continue; /* a nonzero partial implies both blocks are live */
                int s = X - eA[r * nq + q] - eB[n * nq + q];
                assert(s >= -Wd);
                C += shift_(p, s);
            }
            assert(iabs(C) <= ((i64)1 << 30));
            if (C) {
                Cv[o] = C;
                Ce[o] = X;
            }
        }
    free(rmx);
    free(cmx);
    free(rl);
    free(cl);
}

/* ---------------------------------------------------------------- profile */
static void parse_name(nh_tensor_info *t) {
    int l, x;
    t->layer = -1;
    t->lane = -1;
    if (sscanf(t->name, "l%d.x%d.", &l, &x) == 2) {
        t->layer = l;
        t->lane = x;
    } else if (sscanf(t->name, "l%d.", &l) == 1) {
        t->layer = l;
    }
}

int nh_profile_load(nh_profile *p, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *text = n < 0 ? NULL : malloc((size_t)n + 1);
    if (!text) { /* the function's own error path */
        fclose(f);
        return -1;
    }
    size_t got = fread(text, 1, (size_t)n, f);
    fclose(f);
    text[got] = 0;
    int rc = nh_profile_parse(p, text);
    free(text);
    return rc;
}

int nh_profile_parse(nh_profile *p, const char *text) {
    memset(p, 0, sizeof *p);
    char line[1024];
    int nrope = 0, first = 1, version_ok = 0, consts11_ok = 0;
    long long bind_chunks = -1;
    while (*text) {
        size_t len = strcspn(text, "\n");
        if (len >= sizeof line) return -1;
        memcpy(line, text, len);
        line[len] = 0;
        text += len + (text[len] == '\n');
        if (first) {
            version_ok = !strcmp(line, "nb-profile 2");
            first = 0;
        } else if (!strncmp(line, "name ", 5)) {
            sscanf(line + 5, "%63s", p->name);
        } else if (!strncmp(line, "dims ", 5)) {
            if (p->rope_c) return -1;
            if (sscanf(line, "dims L %d d %d V %d T %d lanes %d", &p->L, &p->d, &p->V, &p->T, &p->lanes) != 5) return -1;
            if (p->T < 256 || p->T > 16384 || (p->T & (p->T - 1)) || p->d < 64 || p->d > 16384 || p->d % 64 ||
                p->V < 128 || p->V > 65536 || p->V % 128 || p->L < 1 || p->lanes < 1)
                return -1;
            p->rope_c = xcalloc((size_t)p->T * 8, sizeof(int32_t));
            p->rope_s = xcalloc((size_t)p->T * 8, sizeof(int32_t));
        } else if (!strncmp(line, "consts11 ", 9)) {
            int kb, tb, vb, rem, rh, gf, dg;
            long long rmax, rterm, glim;
            if (sscanf(line,
                       "consts11 kb %d tb %d vb %d res_e_min %d res_head %d rmax %lld rterm %lld gf %d dg %d glim %lld",
                       &kb, &tb, &vb, &rem, &rh, &rmax, &rterm, &gf, &dg, &glim) != 10)
                return -1;
            consts11_ok = kb == NH_KB && tb == NH_TB && vb == NH_VB && rem == NH_RES_E_MIN && rh == NH_RES_HEAD &&
                          rmax == NH_RMAX && rterm == NH_RTERM && gf == NH_GF && dg == NH_DG && glim == NH_GLIM;
        } else if (!strncmp(line, "bind_chunks ", 12)) {
            if (sscanf(line, "bind_chunks %lld", &bind_chunks) != 1) return -1;
        } else if (!strncmp(line, "consts ", 7)) {
            long long gc;
            if (sscanf(line, "consts drop_threshold %d keep_scale %d keep_shift %d gclip %lld warmup %d",
                       &p->drop_threshold, &p->keep_scale, &p->keep_shift, &gc, &p->warmup) != 5)
                return -1;
            p->gclip = gc;
        } else if (!strncmp(line, "tensor ", 7)) {
            if (p->ntensors >= NH_MAX_TENSORS) return -1;
            nh_tensor_info *t = &p->t[p->ntensors++];
            char kind[16];
            long long im, st;
            if (sscanf(line, "tensor %47s %15s %d %d e %d init_mul %lld step %lld", t->name, kind, &t->K, &t->N, &t->e,
                       &im, &st) != 7)
                return -1;
            /* a shape the dims could not hold: every buffer size below is K N, in size_t and int */
            if (t->K < 1 || t->N < 1 || (long long)t->K * t->N > INT_MAX) return -1;
            t->init_mul = im;
            t->step = st;
            t->kind = !strcmp(kind, "mat") ? NH_MAT : (!strcmp(kind, "ln_w") ? NH_LNW : NH_BIAS);
            parse_name(t);
        } else if (!strncmp(line, "rope ", 5)) {
            int tt, v[16];
            if (!p->rope_c) return -1;
            if (sscanf(line, "rope %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d", &tt, &v[0], &v[1], &v[2], &v[3],
                       &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &v[10], &v[11], &v[12], &v[13], &v[14], &v[15]) != 17 ||
                tt < 0 || tt >= p->T)
                return -1;
            for (int i = 0; i < 8; i++) {
                p->rope_c[tt * 8 + i] = v[i];
                p->rope_s[tt * 8 + i] = v[8 + i];
            }
            nrope++;
        }
    }
    if (!(version_ok && consts11_ok && p->ntensors > 0 && nrope == p->T && p->gclip == NH_GCLIP)) return -1;
    return bind_chunks == nh_bind_nchunks(p) ? 0 : -1; /* the file repeats n (§6.1) */
}

void nh_profile_free(nh_profile *p) {
    free(p->rope_c);
    free(p->rope_s);
    p->rope_c = p->rope_s = NULL;
}

int nh_tensor_index(const nh_profile *p, const char *name) {
    for (int i = 0; i < p->ntensors; i++)
        if (!strcmp(p->t[i].name, name)) return i;
    return -1;
}

static size_t numel(const nh_tensor_info *t) { return (size_t)t->K * (size_t)t->N; }

/* ---------------------------------------------------------------- state, §8 */
void nh_subkey(const uint8_t key[32], const uint8_t *tag, size_t tag_len, uint8_t out[32]) {
    uint8_t buf[32 + 64];
    assert(tag_len <= 64);
    memcpy(buf, key, 32);
    memcpy(buf + 32, tag, tag_len);
    blake3_hash(buf, 32 + tag_len, out);
}

static void subkey_idx(const uint8_t key[32], const char *prefix, uint32_t idx, uint8_t out[32]) {
    uint8_t tag[64];
    size_t n = strlen(prefix);
    memcpy(tag, prefix, n);
    for (int i = 0; i < 4; i++) tag[n + i] = (uint8_t)(idx >> (8 * i));
    nh_subkey(key, tag, n + 4, out);
}

void nh_state_alloc(nh_state *s, const nh_profile *p) {
    memset(s, 0, sizeof *s);
    s->p = p;
    s->res_e = NH_RES_E_MIN;
    for (int i = 0; i < p->ntensors; i++) {
        s->w[i] = xcalloc(numel(&p->t[i]), sizeof(int16_t));
        s->m[i] = xcalloc(numel(&p->t[i]), sizeof(int32_t));
        s->u[i] = xcalloc(numel(&p->t[i]), sizeof(int8_t));
    }
}

void nh_state_alloc_weights(nh_state *s, const nh_profile *p) {
    memset(s, 0, sizeof *s);
    s->p = p;
    s->res_e = NH_RES_E_MIN;
    for (int i = 0; i < p->ntensors; i++) {
        s->w[i] = xcalloc(numel(&p->t[i]), sizeof(int16_t));
        s->u[i] = xcalloc(numel(&p->t[i]), sizeof(int8_t));
    }
}

void nh_state_free(nh_state *s) {
    for (int i = 0; i < s->p->ntensors; i++) {
        free(s->w[i]);
        free(s->m[i]);
        free(s->u[i]);
    }
}

void nh_state_init(nh_state *s, const uint8_t genesis_id[32]) {
    const nh_profile *p = s->p;
    s->res_e = NH_RES_E_MIN;
    for (int ti = 0; ti < p->ntensors; ti++) {
        const nh_tensor_info *t = &p->t[ti];
        size_t n = numel(t);
        memset(s->m[ti], 0, n * sizeof(int32_t));
        memset(s->u[ti], 0, n * sizeof(int8_t));
        s->gexp[ti] = 0;
        if (t->kind == NH_LNW) {
            for (size_t i = 0; i < n; i++) s->w[ti][i] = 8192;
        } else if (t->kind == NH_BIAS) {
            memset(s->w[ti], 0, n * sizeof(int16_t));
        } else {
            uint8_t k[32];
            subkey_idx(genesis_id, "nb-init-", (uint32_t)ti, k);
            uint8_t *ks = xmalloc_raw(8 * n);
            chacha8_stream(k, ks, 8 * n);
            for (size_t i = 0; i < n; i++) {
                i64 sum = 0;
                for (int j = 0; j < 4; j++) sum += (i64)(ks[8 * i + 2 * j] | (ks[8 * i + 2 * j + 1] << 8)) - 32768;
                s->w[ti][i] = (int16_t)clip(rshift_(sum * t->init_mul, 24), -32767, 32767);
            }
            free(ks);
        }
    }
}

void nh_state_hash(const nh_state *s, uint8_t out[32]) {
    const nh_profile *p = s->p;
    size_t total = 8 + 4;
    for (int i = 0; i < p->ntensors; i++) total += numel(&p->t[i]) * 6 + (numel(&p->t[i]) + 3) / 4;
    uint8_t *buf = xmalloc_raw(total), *b = buf;
    assert(buf);
    memcpy(b, "nb-state", 8);
    b += 8;
    for (int i = 0; i < p->ntensors; i++) {
        size_t n = numel(&p->t[i]);
        for (size_t k = 0; k < n; k++) {
            uint16_t v = (uint16_t)s->w[i][k];
            *b++ = (uint8_t)v;
            *b++ = (uint8_t)(v >> 8);
        }
        for (size_t k = 0; k < n; k++) {
            uint32_t v = (uint32_t)s->m[i][k];
            for (int j = 0; j < 4; j++) *b++ = (uint8_t)(v >> (8 * j));
        }
        /* u_last packed 4 per byte, first element in the low bits: 00 = 0, 01 = +1, 11 = -1 (the consensus rules) */
        for (size_t k = 0; k < n; k += 4) {
            uint8_t byte = 0;
            for (size_t q = 0; q < 4 && k + q < n; q++) {
                int u = s->u[i][k + q];
                byte |= (uint8_t)((u == 1 ? 1 : (u == -1 ? 3 : 0)) << (2 * q));
            }
            *b++ = byte;
        }
    }
    uint32_t re = (uint32_t)s->res_e;
    for (int j = 0; j < 4; j++) *b++ = (uint8_t)(re >> (8 * j));
    blake3_hash(buf, total, out);
    free(buf);
}

int nh_state_grow(nh_state *dst, const nh_state *src) {
    const nh_profile *dp = dst->p, *sp = src->p;
    if (dp->L < sp->L || dp->L % sp->L || dp->lanes < sp->lanes || dp->lanes % sp->lanes) return -1;
    for (int ti = 0; ti < dp->ntensors; ti++) {
        const nh_tensor_info *t = &dp->t[ti];
        char name[64];
        if (t->layer >= 0) {
            int sl = t->layer % sp->L;
            const char *rest = strchr(t->name, '.') + 1;
            if (t->lane >= 0) {
                int slane = t->lane * sp->lanes / dp->lanes;
                snprintf(name, sizeof name, "l%d.x%d.%s", sl, slane, strchr(rest, '.') + 1);
            } else {
                snprintf(name, sizeof name, "l%d.%s", sl, rest);
            }
        } else {
            snprintf(name, sizeof name, "%s", t->name);
        }
        int si = nh_tensor_index(sp, name);
        if (si < 0 || numel(&sp->t[si]) != numel(t)) return -1;
        memcpy(dst->w[ti], src->w[si], numel(t) * sizeof(int16_t));
        if (dst->m[ti]) { /* a weights-only destination keeps no momentum; a weights-only source gives zeros */
            if (src->m[si]) memcpy(dst->m[ti], src->m[si], numel(t) * sizeof(int32_t));
            else memset(dst->m[ti], 0, numel(t) * sizeof(int32_t));
        }
        memcpy(dst->u[ti], src->u[si], numel(t) * sizeof(int8_t));
        dst->gexp[ti] = src->gexp[si];
    }
    /* §8: a stack to L' layers adds clog2(L'/L) to res_e; a lane split or a copy leaves it unchanged. */
    dst->res_e = src->res_e + clog2(dp->L / sp->L);
    return 0;
}

/* ---------------------------------------------------------------- §3 compute copies */
typedef struct {
    int K, N;
    int16_t *ft; /* W8f transposed [N][K]: one exponent per output column n */
    int32_t *ef;
    uint8_t *lf;
    int16_t *b; /* W8b [K][N]: one exponent per input row k (from Wc for the head) */
    int32_t *eb;
    uint8_t *lb;
    int32_t *wc; /* head only: the centred Wc [K][N] */
} wcopy_t;

static int fit8(i64 mx, i64 mn) {
    int s = 0;
    while (iabs(rshift_(mx, s)) > 127 || iabs(rshift_(mn, s)) > 127) s++;
    return s;
}

static void wcopy_make(wcopy_t *c, const int16_t *w16, const nh_tensor_info *t, int centred) {
    int K = t->K, N = t->N;
    c->K = K;
    c->N = N;
    c->ft = NEW(int16_t, (size_t)K * N);
    c->ef = NEW(int32_t, N);
    c->lf = NEW(uint8_t, N);
    c->b = NEW(int16_t, (size_t)K * N);
    c->eb = NEW(int32_t, K);
    c->lb = NEW(uint8_t, K);
    c->wc = NULL;
    for (int n = 0; n < N; n++) {
        i64 mx = 0, mn = 0;
        for (int k = 0; k < K; k++) {
            i64 v = w16[(size_t)k * N + n];
            if (v > mx) mx = v;
            if (v < mn) mn = v;
        }
        int s = fit8(mx, mn);
        c->ef[n] = t->e - 8 + s;
        c->lf[n] = mx != 0 || mn != 0;
        for (int k = 0; k < K; k++) c->ft[(size_t)n * K + k] = (int16_t)rshift_(w16[(size_t)k * N + n], s);
    }
    if (centred) {
        c->wc = NEW(int32_t, (size_t)K * N);
        for (int k = 0; k < K; k++) {
            i64 sum = 0;
            for (int n = 0; n < N; n++) sum += w16[(size_t)k * N + n];
            i64 wbar = rdiv(sum, N);
            for (int n = 0; n < N; n++) c->wc[(size_t)k * N + n] = (int32_t)(w16[(size_t)k * N + n] - wbar);
        }
    }
    for (int k = 0; k < K; k++) {
        i64 mx = 0, mn = 0;
        for (int n = 0; n < N; n++) {
            i64 v = centred ? c->wc[(size_t)k * N + n] : w16[(size_t)k * N + n];
            if (v > mx) mx = v;
            if (v < mn) mn = v;
        }
        int s = fit8(mx, mn);
        c->eb[k] = t->e - 8 + s;
        c->lb[k] = mx != 0 || mn != 0;
        for (int n = 0; n < N; n++) {
            i64 v = centred ? c->wc[(size_t)k * N + n] : w16[(size_t)k * N + n];
            c->b[(size_t)k * N + n] = (int16_t)rshift_(v, s);
        }
    }
}

static void wcopy_free(wcopy_t *c) {
    free(c->ft);
    free(c->ef);
    free(c->lf);
    free(c->b);
    free(c->eb);
    free(c->lb);
    free(c->wc);
}

/* ---------------------------------------------------------------- trace (§11) */
typedef struct {
    uint8_t *b;
    size_t n, cap;
} tbuf;

static void tb_put(tbuf *t, const void *p, size_t n) {
    if (t->n + n > t->cap) {
        while (t->n + n > t->cap) t->cap = t->cap ? 2 * t->cap : 4096;
        t->b = xrealloc(t->b, t->cap);
        assert(t->b);
    }
    memcpy(t->b + t->n, p, n);
    t->n += n;
}
static void tb_init(tbuf *t, const char *name) {
    memset(t, 0, sizeof *t);
    tb_put(t, name, strlen(name));
}
static void tb_i64(tbuf *t, i64 v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)((uint64_t)v >> (8 * i));
    tb_put(t, b, 8);
}
/* An entry normalized to (0, 0) or an odd mantissa. */
static void tb_ent(tbuf *t, i64 v, int32_t e) {
    if (!v) {
        e = 0;
    } else {
        while (!(v & 1)) {
            v /= 2;
            e++;
        }
    }
    tb_i64(t, v);
    uint8_t b[4];
    for (int i = 0; i < 4; i++) b[i] = (uint8_t)((uint32_t)e >> (8 * i));
    tb_put(t, b, 4);
}

typedef struct {
    const nh_opts *o;
    int on;
} trace_t;

static void tr_emit(const trace_t *tr, const char *name, int layer, tbuf *t) {
    uint8_t h[32];
    blake3_hash(t->b, t->n, h);
    tr->o->trace(tr->o->trace_ctx, name, layer, h);
    free(t->b);
    memset(t, 0, sizeof *t);
}
/* Entry array (e per element, or one exponent per row of `rowlen` when erow is set). */
static void tr_ents(const trace_t *tr, const char *name, int layer, const i64 *v, const int32_t *e, size_t n) {
    if (!tr->on) return;
    tbuf t;
    tb_init(&t, name);
    for (size_t i = 0; i < n; i++) tb_ent(&t, v[i], e[i]);
    tr_emit(tr, name, layer, &t);
}
/* Q-rows: int16 values [T][n] with exponents E[t * nb + c / B]. */
static void tr_q16(const trace_t *tr, const char *name, int layer, const int16_t *q, const int32_t *E, int T, int n,
                   int B) {
    if (!tr->on) return;
    tbuf t;
    tb_init(&t, name);
    for (int r = 0; r < T; r++)
        for (int c = 0; c < n; c++) tb_ent(&t, q[(size_t)r * n + c], E[r * (n / B) + c / B]);
    tr_emit(tr, name, layer, &t);
}
static void tr_i32(const trace_t *tr, const char *name, int layer, const int32_t *v, size_t n) {
    if (!tr->on) return;
    tbuf t;
    tb_init(&t, name);
    for (size_t i = 0; i < n; i++) tb_i64(&t, v[i]);
    tr_emit(tr, name, layer, &t);
}

/* ---------------------------------------------------------------- gradient finalization (§2.5, §6) */
typedef struct {
    const nh_state *s;
    nh_result *r;
    int64_t gclip;
    int calib;
    int *cal_max;
    uint8_t *cal_have;
#ifdef NH_DEBUG_DUMP
    i64 **dv; /* test hook: asum of every entry's terms (the unrounded gradient) */
    int32_t **de;
#endif
} gctx_t;

static void gfin_entry(gctx_t *g, int ti, size_t idx, const i64 *v, const int32_t *e, int n) {
#ifdef NH_DEBUG_DUMP
    if (g->dv && g->dv[ti]) g->dv[ti][idx] = asum_(v, e, n, &g->de[ti][idx]);
#endif
    if (g->calib) {
        int32_t E;
        i64 V = asum_(v, e, n, &E);
        if (V) {
            int c = E + bitlen((uint64_t)(iabs(V) - 1));
            if (!g->cal_have[ti] || c > g->cal_max[ti]) g->cal_max[ti] = c;
            g->cal_have[ti] = 1;
        }
        return;
    }
    int ge = g->s->gexp[ti];
    i64 F = 0;
    for (int j = 0; j < n; j++) F += sat_shift(v[j], -(e[j] + ge + NH_GF), NH_GLIM);
    g->r->g[ti][idx] = (int32_t)clip(rshift_(F, NH_GF), -g->gclip, g->gclip);
}

/* gfin of a strided column: terms v[t * stride], e[t * stride], t < n. */
static void gfin_col(gctx_t *g, int ti, size_t idx, const i64 *v, const int32_t *e, size_t stride, int n, i64 *tv,
                     int32_t *te) {
    for (int t = 0; t < n; t++) {
        tv[t] = v[(size_t)t * stride];
        te[t] = e[(size_t)t * stride];
    }
    gfin_entry(g, ti, idx, tv, te, n);
}

/* ---------------------------------------------------------------- §4 linear layers */
/* §4.1: x Q8 rows int16 [T][K] with exponent Ex[t]; output entries [T][N]. */
static void lin1(int T, int K, int N, const int16_t *x, const int32_t *Ex, const wcopy_t *w, const int16_t *bias,
                 i64 *yv, int32_t *ye) {
    for (int t = 0; t < T; t++)
        for (int n = 0; n < N; n++) {
            i64 P = dot16(x + (size_t)t * K, w->ft + (size_t)n * K, K);
            i64 tv[2];
            int32_t te[2];
            int m = 0;
            if (P) {
                tv[m] = P;
                te[m++] = Ex[t] + w->ef[n];
            }
            if (bias && bias[n]) {
                tv[m] = bias[n];
                te[m++] = -16;
            }
            size_t o = (size_t)t * N + n;
            yv[o] = asum_(tv, te, m, &ye[o]);
        }
}

/* A segment of a chunked product: int16 values [T][K] with block exponents and liveness [T][K / KB], and the weight
 * copy whose forward (lin_chunked) or backward (lin_dx) side it multiplies. */
typedef struct {
    const int16_t *q;
    const int32_t *e;
    const uint8_t *l;
    int K;
    const wcopy_t *w;
} seg_t;

/* §4.2: y = asum(csum([x_0 || x_1], [W8f_0 ; W8f_1]), bias). */
static void lin_chunked(int T, int N, const seg_t *sg, int ns, const int16_t *bias, i64 *yv, int32_t *ye) {
    int Kt = 0;
    for (int s = 0; s < ns; s++) Kt += sg[s].K;
    int nq = Kt / KB;
    int16_t *A = NEW(int16_t, (size_t)T * Kt), *Bt = NEW(int16_t, (size_t)N * Kt);
    int32_t *eA = NEW(int32_t, (size_t)T * nq), *eB = NEW(int32_t, (size_t)N * nq);
    uint8_t *lA = NEW(uint8_t, (size_t)T * nq), *lB = NEW(uint8_t, (size_t)N * nq);
    for (int s = 0, off = 0; s < ns; off += sg[s].K, s++) {
        int K = sg[s].K, nqs = K / KB, qo = off / KB;
        assert(sg[s].w->K == K && sg[s].w->N == N);
        for (int t = 0; t < T; t++) {
            memcpy(A + (size_t)t * Kt + off, sg[s].q + (size_t)t * K, sizeof(int16_t) * K);
            for (int q = 0; q < nqs; q++) {
                eA[t * nq + qo + q] = sg[s].e[t * nqs + q];
                lA[t * nq + qo + q] = sg[s].l[t * nqs + q];
            }
        }
        for (int n = 0; n < N; n++) {
            memcpy(Bt + (size_t)n * Kt + off, sg[s].w->ft + (size_t)n * K, sizeof(int16_t) * K);
            for (int q = 0; q < nqs; q++) {
                eB[n * nq + qo + q] = sg[s].w->ef[n];
                lB[n * nq + qo + q] = sg[s].w->lf[n];
            }
        }
    }
    i64 *Cv = NEW(i64, (size_t)T * N);
    int32_t *Ce = NEW(int32_t, (size_t)T * N);
    csum(T, N, Kt, KB, A, eA, lA, Bt, eB, lB, Q8, Q8, Cv, Ce);
    for (int t = 0; t < T; t++)
        for (int n = 0; n < N; n++) {
            size_t o = (size_t)t * N + n;
            i64 tv[2] = {Cv[o], bias[n]};
            int32_t te[2] = {Ce[o], -16};
            yv[o] = asum_(tv, te, 2, &ye[o]);
        }
    free(A);
    free(Bt);
    free(eA);
    free(eB);
    free(lA);
    free(lB);
    free(Cv);
    free(Ce);
}

/* §4.3 input gradient: dX [T][K] = csum([gx_0 || gx_1], [W8b_0 || W8b_1]^T); segment s has gx [T][N_s] (sg.K = N_s)
 * and a copy of shape [K][N_s]. */
static void lin_dx(int T, int K, const seg_t *sg, int ns, i64 *dv, int32_t *de) {
    int Nt = 0;
    for (int s = 0; s < ns; s++) Nt += sg[s].K;
    int nq = Nt / KB;
    int16_t *A = NEW(int16_t, (size_t)T * Nt), *Bt = NEW(int16_t, (size_t)K * Nt);
    int32_t *eA = NEW(int32_t, (size_t)T * nq), *eB = NEW(int32_t, (size_t)K * nq);
    uint8_t *lA = NEW(uint8_t, (size_t)T * nq), *lB = NEW(uint8_t, (size_t)K * nq);
    for (int s = 0, off = 0; s < ns; off += sg[s].K, s++) {
        int Ns = sg[s].K, nqs = Ns / KB, qo = off / KB;
        assert(sg[s].w->K == K && sg[s].w->N == Ns);
        for (int t = 0; t < T; t++) {
            memcpy(A + (size_t)t * Nt + off, sg[s].q + (size_t)t * Ns, sizeof(int16_t) * Ns);
            for (int q = 0; q < nqs; q++) {
                eA[t * nq + qo + q] = sg[s].e[t * nqs + q];
                lA[t * nq + qo + q] = sg[s].l[t * nqs + q];
            }
        }
        for (int k = 0; k < K; k++) {
            memcpy(Bt + (size_t)k * Nt + off, sg[s].w->b + (size_t)k * Ns, sizeof(int16_t) * Ns);
            for (int q = 0; q < nqs; q++) {
                eB[k * nq + qo + q] = sg[s].w->eb[k];
                lB[k * nq + qo + q] = sg[s].w->lb[k];
            }
        }
    }
    csum(T, K, Nt, KB, A, eA, lA, Bt, eB, lB, Q8, Q8, dv, de);
    free(A);
    free(Bt);
    free(eA);
    free(eB);
    free(lA);
    free(lB);
}

/* Optional exact extra terms of the head's weight gradient (§7.3). */
typedef struct {
    const int *first; /* [N + 1]: positions with target j are list[first[j] .. first[j + 1]) */
    const int *list;
    const i64 *gy;     /* [T] */
    const int16_t *x8; /* af8 [T][K] */
    const int32_t *Ex; /* E_af [T] */
    int32_t eg;        /* -24 - log2 T */
} dw_extra_t;

/* §4.3 weight gradient: dW[k][n] = gfin(csum(cblk(x)^T, cblk(dY))), x and dY entries [T][K], [T][N]. */
static void lin_dw(gctx_t *g, int ti, int T, int K, int N, const i64 *xv, const int32_t *xe, const i64 *dv,
                   const int32_t *de, const dw_extra_t *ex) {
    int nb = T / TB;
    int16_t *xcT = NEW(int16_t, (size_t)K * T), *gcT = NEW(int16_t, (size_t)N * T);
    int32_t *exc = NEW(int32_t, (size_t)K * nb), *egc = NEW(int32_t, (size_t)N * nb);
    uint8_t *lxc = NEW(uint8_t, (size_t)K * nb), *lgc = NEW(uint8_t, (size_t)N * nb);
    cblkT(T, K, xv, xe, Q8, xcT, exc, lxc);
    cblkT(T, N, dv, de, Q8, gcT, egc, lgc);
    int RB = 16;
    i64 *Cv = NEW(i64, (size_t)RB * N);
    int32_t *Ce = NEW(int32_t, (size_t)RB * N);
    i64 tv[1 + 16384];
    int32_t te[1 + 16384];
    for (int k0 = 0; k0 < K; k0 += RB) {
        int rb = K - k0 < RB ? K - k0 : RB;
        csum(rb, N, T, TB, xcT + (size_t)k0 * T, exc + (size_t)k0 * nb, lxc + (size_t)k0 * nb, gcT, egc, lgc, Q8, Q8,
             Cv, Ce);
        for (int kk = 0; kk < rb; kk++)
            for (int n = 0; n < N; n++) {
                int k = k0 + kk, m = 1;
                tv[0] = Cv[(size_t)kk * N + n];
                te[0] = Ce[(size_t)kk * N + n];
                if (ex)
                    for (int a = ex->first[n]; a < ex->first[n + 1]; a++) {
                        int t = ex->list[a];
                        tv[m] = ex->gy[t] * ex->x8[(size_t)t * K + k];
                        te[m++] = ex->eg + ex->Ex[t];
                    }
                gfin_entry(g, ti, (size_t)k * N + n, tv, te, m);
            }
    }
    free(xcT);
    free(gcT);
    free(exc);
    free(egc);
    free(lxc);
    free(lgc);
    free(Cv);
    free(Ce);
}

/* Bias gradient: db[n] = gfin(dY_t[n] for all t). */
static void lin_db(gctx_t *g, int ti, int T, int N, const i64 *dv, const int32_t *de) {
    i64 *tv = NEW(i64, T);
    int32_t *te = NEW(int32_t, T);
    for (int n = 0; n < N; n++) gfin_col(g, ti, (size_t)n, dv + n, de + n, (size_t)N, T, tv, te);
    free(tv);
    free(te);
}

/* Expands int16 values [T][K] with exponents E[t * (K / B) + k / B] into entries. */
static void expand(int T, int K, int B, const int16_t *q, const int32_t *E, i64 *v, int32_t *e) {
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            v[(size_t)t * K + k] = q[(size_t)t * K + k];
            e[(size_t)t * K + k] = E[t * (K / B) + k / B];
        }
}

/* ---------------------------------------------------------------- §5 nonlinear functions */
#define LN2_Q16 45426
#define A_E 23495
#define B_E 88670
#define C_E 22544

static i64 iexp_(i64 x) {
    if (x < -X40) x = -X40;
    i64 z = floordiv(-x, LN2_Q16);
    i64 p = x + z * LN2_Q16;
    i64 L = rshift_(A_E * (p + B_E) * (p + B_E), 32) + C_E;
    return rshift_(L, (int)z);
}

static i64 q16_logit(i64 v, int32_t e) { return v ? sat_shift(v, -(e + 16), (i64)1 << 40) : 0; }

/* §5.2 loss at one position: x[V] Q16 logits. Writes s[V], the chunk table (mc, Zc; may be NULL), m and Z, and
 * returns g_y. A position with mask bit 0 gets s = 0 and g_y = 0 (m, Z and the table are still formed). */
static i64 loss_row(int V, const i64 *x, int y, int in, i64 *s, i64 *mc, i64 *Zc, i64 *m_out, i64 *Z_out) {
    int nc = V / VB;
    i64 m = 0, Z = 0;
    i64 *cm = NEW(i64, nc), *cz = NEW(i64, nc);
    for (int c = 0; c < nc; c++) {
        i64 mm = x[c * VB];
        for (int j = c * VB; j < c * VB + VB; j++)
            if (x[j] > mm) mm = x[j];
        i64 zz = 0;
        for (int j = c * VB; j < c * VB + VB; j++) zz += iexp_(-(mm - x[j] < X40 ? mm - x[j] : X40));
        cm[c] = mm;
        cz[c] = zz;
        if (c == 0 || mm > m) m = mm;
    }
    for (int c = 0; c < nc; c++) Z += rshift_(cz[c] * iexp_(-(m - cm[c] < X40 ? m - cm[c] : X40)), 16);
    if (mc)
        for (int c = 0; c < nc; c++) {
            mc[c] = cm[c];
            Zc[c] = cz[c];
        }
    free(cm);
    free(cz);
    *m_out = m;
    *Z_out = Z;
    if (!in) {
        memset(s, 0, sizeof(i64) * V);
        return 0;
    }
    i64 gy = 0;
    for (int j = 0; j < V; j++) {
        i64 ex = iexp_(-(m - x[j] < X40 ? m - x[j] : X40));
        if (j == y) {
            s[j] = 0;
            gy = rdiv((ex - Z) * ((i64)1 << 24), Z);
        } else {
            s[j] = rdiv(ex * ((i64)1 << 24), Z);
        }
    }
    return gy;
}

typedef struct {
    i64 *xh;     /* [T][n] */
    i64 *sig;    /* [T] */
    int32_t *Ex; /* [T] */
} ln_save_t;

/* LayerNorm input: req({(h_t[c], E_H)}, Q16) per row. */
static void ln_input(int T, int d, const int32_t *h, int EH, i64 *x, int32_t *Ex) {
    i64 *hv = NEW(i64, d);
    int32_t e1 = EH;
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < d; c++) hv[c] = h[(size_t)t * d + c];
        req_(hv, 1, &e1, 0, d, Q16, x + (size_t)t * d, 1, &Ex[t]);
    }
    free(hv);
}

/* §5.3 forward: Q16 rows x [T][n] with exponents Ex -> Q8 rows. */
static void ln_fwd(int T, int n, const i64 *x, const int32_t *Ex, const int16_t *g, const int16_t *b, int16_t *out,
                   int32_t *Eout, ln_save_t *sv) {
    i64 *yv = NEW(i64, n);
    int32_t *ye = NEW(int32_t, n);
    for (int t = 0; t < T; t++) {
        const i64 *xr = x + (size_t)t * n;
        i64 sum = 0;
        for (int i = 0; i < n; i++) sum += xr[i];
        i64 mu = rdiv(sum, n), ss = 0;
        for (int i = 0; i < n; i++) ss += (xr[i] - mu) * (xr[i] - mu);
        i64 sig = isqrt_(floordiv(ss, n));
        if (sig < 1) sig = 1;
        sv->sig[t] = sig;
        sv->Ex[t] = Ex[t];
        for (int i = 0; i < n; i++) {
            i64 xh = rdiv((xr[i] - mu) * 4096, sig);
            sv->xh[(size_t)t * n + i] = xh;
            i64 tv[2] = {xh * g[i], b[i]};
            int32_t te[2] = {-25, -16};
            yv[i] = asum_(tv, te, 2, &ye[i]);
        }
        req16(yv, 1, ye, 1, n, Q8, out + (size_t)t * n, 1, &Eout[t]);
    }
    free(yv);
    free(ye);
}

/* §5.3 backward: entries dy [T][n] -> entries dx [T][n]; the parameter gradients of tensors tig (gamma), tib (beta). */
static void ln_bwd(gctx_t *gc, int T, int n, const ln_save_t *sv, const int16_t *g, int tig, int tib, const i64 *dyv,
                   const int32_t *dye, i64 *dxv, int32_t *dxe) {
    i64 *dy16 = NEW(i64, n), *gg = NEW(i64, n);
    i64 *tgv = NEW(i64, (size_t)T * n), *tbv = NEW(i64, (size_t)T * n);
    int32_t *tge = NEW(int32_t, (size_t)T * n), *tbe = NEW(int32_t, (size_t)T * n);
    for (int t = 0; t < T; t++) {
        int32_t E16;
        req_(dyv + (size_t)t * n, 1, dye + (size_t)t * n, 1, n, Q16, dy16, 1, &E16);
        const i64 *xh = sv->xh + (size_t)t * n;
        i64 s1 = 0, s2 = 0;
        for (int i = 0; i < n; i++) {
            gg[i] = dy16[i] * g[i];
            s1 += gg[i];
            s2 += gg[i] * xh[i];
        }
        i64 m1 = rdiv(s1, n), m2 = rdiv(s2, (i64)n * 4096);
        for (int i = 0; i < n; i++) {
            size_t o = (size_t)t * n + i;
            i64 tt = gg[i] - m1 - rshift_(xh[i] * m2, 12);
            dxv[o] = rdiv(tt * 4096, sv->sig[t]);
            dxe[o] = dxv[o] ? E16 - 25 - sv->Ex[t] : 0;
            tgv[o] = dy16[i] * xh[i];
            tge[o] = E16 - 12;
            tbv[o] = dy16[i];
            tbe[o] = E16;
        }
    }
    i64 *tv = NEW(i64, T);
    int32_t *te = NEW(int32_t, T);
    for (int i = 0; i < n; i++) {
        gfin_col(gc, tig, (size_t)i, tgv + i, tge + i, (size_t)n, T, tv, te);
        gfin_col(gc, tib, (size_t)i, tbv + i, tbe + i, (size_t)n, T, tv, te);
    }
    free(tv);
    free(te);
    free(dy16);
    free(gg);
    free(tgv);
    free(tbv);
    free(tge);
    free(tbe);
}

#define S2 46341
#define A_G (-18927)
#define B_G 115933

/* §5.4: the element requantized on its own, (x, E) = req({u}, Q30); (0, 0) for a zero element. */
static void gelu_in(i64 v, int32_t e, i64 *x, int32_t *E) {
    if (!v) {
        *x = 0;
        *E = 0;
        return;
    }
    req_(&v, 1, &e, 0, 1, Q30, x, 1, E);
}

static void gelu_parts(i64 x, int E, i64 *L_signed, i64 *w_out, i64 *w0_out) {
    i64 w0 = sat_shift(iabs(x) * S2, -E, B_G);
    i64 w = w0 - B_G;
    i64 La = rshift_(A_G * w * w, 32) + 65536;
    *L_signed = sign_(x) * La;
    *w_out = w;
    *w0_out = w0;
}

static void gelu_fwd(i64 u, int32_t ue, i64 *v, int32_t *e) {
    i64 x, L, w, w0;
    int32_t E;
    gelu_in(u, ue, &x, &E);
    gelu_parts(x, E, &L, &w, &w0);
    *v = x * (65536 + L);
    *e = *v ? E - 17 : 0;
}

static i64 gelu_D(i64 u, int32_t ue) {
    i64 x, L, w, w0;
    int32_t E;
    gelu_in(u, ue, &x, &E);
    gelu_parts(x, E, &L, &w, &w0);
    i64 Lp = w0 < B_G ? rshift_(2 * A_G * w, 16) : 0;
    i64 xq = sat_shift(x, -(E + 16), (i64)1 << 40);
    return rshift_(65536 + L, 1) + rshift_(rshift_(rshift_(xq * Lp, 16) * S2, 16), 1);
}

static void rope_fwd(i64 *x, const int32_t *C, const int32_t *S) {
    for (int i = 0; i < 8; i++) {
        i64 a = x[i], b = x[i + 8];
        x[i] = rshift_(a * C[i] - b * S[i], 14);
        x[i + 8] = rshift_(b * C[i] + a * S[i], 14);
    }
}

static void rope_bwd(i64 *d, const int32_t *C, const int32_t *S) {
    for (int i = 0; i < 8; i++) {
        i64 a = d[i], b = d[i + 8];
        d[i] = rshift_(a * C[i] + b * S[i], 14);
        d[i + 8] = rshift_(b * C[i] - a * S[i], 14);
    }
}

/* §5.7 term_s(v, e) = sat_shift(v', E_H - e', RTERM), (v', e') = drop_s(v, e). */
static i64 term_(i64 v, int32_t e, int keep, int EH, const nh_profile *p) {
    if (!keep || !v) return 0;
    return sat_shift(v * p->keep_scale, EH - (e - p->keep_shift), NH_RTERM);
}

/* §7.3 delta of one query row over its n = i + 1 keys. Returns 1 when some v8_j is non-empty (Ev_out is then set). */
static int delta_row(int n, const i64 *P, const i64 *dPv, const int32_t *ev8, const uint8_t *lv8, int do_live,
                     int32_t Edo, i64 *Dv, int32_t *De, int32_t *Ev_out) {
    int have = 0;
    int32_t Ev = 0;
    for (int j = 0; j < n; j++)
        if (lv8[j] && (!have || ev8[j] > Ev)) {
            Ev = ev8[j];
            have = 1;
        }
    *Dv = 0;
    *De = 0;
    *Ev_out = Ev;
    if (!have || !do_live) return have;
    i64 D = 0;
    for (int j = 0; j < n; j++) {
        if (!lv8[j] || !P[j] || !dPv[j]) continue;
        D += shift_(P[j] * dPv[j], Ev - ev8[j] - NH_DG);
    }
    if (D) {
        *Dv = D;
        *De = Edo - 15 + Ev - NH_DG;
    }
    return have;
}

/* ---------------------------------------------------------------- §11 dS row-sum check (exact) */
typedef struct {
    i128 v;
    int e;
} bterm_t;

static void big_add(uint64_t *a, int nl, u128 m, int sh) {
    int li = sh / 64, off = sh % 64;
    uint64_t w0 = (uint64_t)m, w1 = (uint64_t)(m >> 64);
    uint64_t p[3] = {w0 << off, off ? (w1 << off) | (w0 >> (64 - off)) : w1, off ? w1 >> (64 - off) : 0};
    unsigned carry = 0;
    for (int i = 0; li + i < nl; i++) {
        uint64_t add = i < 3 ? p[i] : 0;
        if (i >= 3 && !carry) break;
        uint64_t s = a[li + i] + add;
        unsigned c1 = s < add;
        uint64_t s2 = s + carry;
        unsigned c2 = s2 < s;
        a[li + i] = s2;
        carry = c1 | c2;
    }
    assert(!carry);
}

/* Is |sum_k v_k 2^(e_k)| <= 2^b ?  Exact, in a big integer at the smallest exponent. */
static int bound_holds(const bterm_t *t, int n, int b) {
    int emin = b, emax = b + 2;
    for (int k = 0; k < n; k++)
        if (t[k].v) {
            if (t[k].e < emin) emin = t[k].e;
            if (t[k].e + 130 > emax) emax = t[k].e + 130;
        }
    int nl = (emax - emin) / 64 + 4;
    uint64_t *P = NEW(uint64_t, nl), *N = NEW(uint64_t, nl);
    for (int k = 0; k < n; k++)
        if (t[k].v) {
            u128 m = t[k].v < 0 ? (u128)(-t[k].v) : (u128)t[k].v;
            big_add(t[k].v < 0 ? N : P, nl, m, t[k].e - emin);
        }
    int c = 0;
    for (int i = nl - 1; i >= 0 && !c; i--) c = P[i] > N[i] ? 1 : (P[i] < N[i] ? -1 : 0);
    uint64_t *big = c >= 0 ? P : N, *sm = c >= 0 ? N : P;
    unsigned borrow = 0;
    for (int i = 0; i < nl; i++) {
        uint64_t x = big[i], y = sm[i];
        uint64_t d = x - y - borrow;
        borrow = (x < y) || (x == y && borrow);
        big[i] = d;
    }
    int B = b - emin, hb = -1, pop = 0;
    for (int i = nl - 1; i >= 0; i--)
        for (int k = 63; k >= 0; k--)
            if ((big[i] >> k) & 1) {
                if (hb < 0) hb = i * 64 + k;
                pop++;
            }
    free(P);
    free(N);
    return hb < B || (hb == B && pop == 1);
}

/* ---------------------------------------------------------------- §7 the attempt */
typedef struct {
    int ln1w, ln1b, ln2w, ln2b, qkvw, qkvb, ow, ob, fc1tw, fc1tb, fc2tw, fc2b, fc1ew, fc1eb, fc2ew;
} layer_idx_t;

typedef struct {
    ln_save_t ln1, ln2;
    int16_t *a1, *a2; /* Q8 rows [T][d] */
    int32_t *Ea1, *Ea2;
    int16_t *q8, *k8, *v8; /* [T][d]: per token per head */
    int32_t *eq8, *ek8, *ev8;
    uint8_t *lq8, *lk8, *lv8; /* [H][T] */
    int16_t *qcT, *kcT;       /* [d][T] */
    int32_t *eqc, *ekc;
    uint8_t *lqc, *lkc;       /* [d][T/TB] */
    i64 *mx, *Z;              /* [H][T] */
    i64 *ov;                  /* o entries [T][d] */
    int32_t *oe;
    int16_t *o8; /* [T][d], blocks [T][d/KB] */
    int32_t *eo8;
    uint8_t *lo8;
    i64 *utv, *uev; /* GELU inputs [T][F] */
    int32_t *ute, *uee;
    int16_t *ft8, *fe8; /* [T][F], blocks [T][F/KB] */
    int32_t *eft8, *efe8;
    uint8_t *lft8, *lfe8;
} lfwd_t;

static int find_idx(const nh_profile *p, int layer, int lane, const char *suffix) {
    char name[64];
    if (lane >= 0)
        snprintf(name, sizeof name, "l%d.x%d.%s", layer, lane, suffix);
    else
        snprintf(name, sizeof name, "l%d.%s", layer, suffix);
    int i = nh_tensor_index(p, name);
    assert(i >= 0);
    return i;
}

void nh_opts_default(nh_opts *o, const nh_profile *p) {
    memset(o, 0, sizeof *o);
    o->gclip = p->gclip;
    o->force_j = -1;
}

/* One residual write (§5.7): the statistic, the clip count and the clip. */
static int32_t res_write(i64 r, nh_result *res) {
    i64 a = iabs(r);
    if (a > res->hmax) res->hmax = a;
    if (a > NH_RMAX) res->rsat++;
    return (int32_t)clip(r, -NH_RMAX, NH_RMAX);
}

int nh_attempt_ex(const nh_state *s, const nh_dataset *ds, const uint8_t key[32], int lane, const nh_opts *o,
                  nh_result *r) {
    const nh_profile *p = s->p;
    const int T = p->T, d = p->d, V = p->V, L = p->L, H = d / 64, F = 2 * d, D3 = 3 * d, NB = T / TB;
    const int logT = bitlen((uint64_t)T) - 1, EH = s->res_e, eg = -24 - logT;
    assert(ds->T == T && lane >= 0 && lane < p->lanes);
    memset(r, 0, sizeof *r);
    r->lane = lane;
    r->res_e = EH;
    r->dsrow_ok = 1;
    trace_t tr = {o, o->trace != NULL};
    arena_t ar = {0};

    /* 7.1: sample */
    uint8_t k[32], u4[4];
    nh_subkey(key, (const uint8_t *)"nb-sample", 9, k);
    chacha8_stream(k, u4, 4);
    uint32_t u = (uint32_t)u4[0] | ((uint32_t)u4[1] << 8) | ((uint32_t)u4[2] << 16) | ((uint32_t)u4[3] << 24);
    uint32_t j = (uint32_t)(((uint64_t)u * (uint64_t)ds->N) >> 32);
    if (o->force_j >= 0) j = (uint32_t)o->force_j;
    r->j = j;
    if (j >= (uint32_t)ds->N) return -1;
    const uint16_t *tok = ds->tok + (size_t)j * (T + 1);
    /* §7.1: every token indexes an embedding row and a head column, so a record with a token >= V is refused before
     * any of them is read (lane files are checked when loaded; this keeps the reference safe on any input) */
    for (int t = 0; t <= T; t++)
        if (tok[t] >= V) return -1;
    const uint8_t *mbits = ds->mask + (size_t)j * ((T + 1 + 7) / 8);
#define MASKBIT(i) ((mbits[(i) / 8] >> ((i) % 8)) & 1)

    /* 5.6: dropout keep bits, sites 0 .. 2L */
    int nsites = 2 * L + 1;
    const nh_bsum *bs = (o->bind_level >= 1 && o->bsum && o->bsum->nleaves > 0) ? o->bsum : NULL;
    /* chunks of the bound sum: from bs, or fetched one by one (a ledger node holds only the chunks it needs) */
    const int64_t bn = bs ? bs->nleaves : (o->bind_level >= 1 && o->bind_fetch ? o->bind_n : 0);
    const int bind2 = o->bind_level >= 2;
    uint8_t *keep = ANEW(&ar, uint8_t, (size_t)nsites * T * d);
    uint16_t *ks3 = NULL; /* the keystream u16 of sites >= 3, kept for the level-2 XOR (§5.6) */
    if (bind2 && bn > 0 && nsites > 3) ks3 = ANEW(&ar, uint16_t, (size_t)(nsites - 3) * T * d);
    {
        uint8_t *ks = NEW(uint8_t, (size_t)2 * T * d);
        for (int site = 0; site < nsites; site++) {
            subkey_idx(key, "nb-drop-", (uint32_t)site, k);
            chacha8_stream(k, ks, (size_t)2 * T * d);
            for (size_t i = 0; i < (size_t)T * d; i++) {
                uint16_t v = (uint16_t)(ks[2 * i] | (ks[2 * i + 1] << 8));
                keep[(size_t)site * T * d + i] = v >= p->drop_threshold;
                if (ks3 && site >= 3) ks3[(size_t)(site - 3) * T * d + i] = v;
            }
        }
        free(ks);
    }
#define KEEP(site, t, c) (keep[((size_t)(site) * T + (t)) * d + (c)])

    /* tensors, compute copies, gradient context */
    layer_idx_t *li = ANEW(&ar, layer_idx_t, L);
    for (int l = 0; l < L; l++) {
        li[l].ln1w = find_idx(p, l, -1, "ln1.w");
        li[l].ln1b = find_idx(p, l, -1, "ln1.b");
        li[l].ln2w = find_idx(p, l, -1, "ln2.w");
        li[l].ln2b = find_idx(p, l, -1, "ln2.b");
        li[l].qkvw = find_idx(p, l, -1, "qkv.w");
        li[l].qkvb = find_idx(p, l, -1, "qkv.b");
        li[l].ow = find_idx(p, l, -1, "o.w");
        li[l].ob = find_idx(p, l, -1, "o.b");
        li[l].fc1tw = find_idx(p, l, -1, "fc1t.w");
        li[l].fc1tb = find_idx(p, l, -1, "fc1t.b");
        li[l].fc2tw = find_idx(p, l, -1, "fc2t.w");
        li[l].fc2b = find_idx(p, l, -1, "fc2.b");
        li[l].fc1ew = find_idx(p, l, lane, "fc1e.w");
        li[l].fc1eb = find_idx(p, l, lane, "fc1e.b");
        li[l].fc2ew = find_idx(p, l, lane, "fc2e.w");
    }
    int i_emb = nh_tensor_index(p, "emb"), i_lnfw = nh_tensor_index(p, "lnf.w"), i_lnfb = nh_tensor_index(p, "lnf.b"),
        i_head = nh_tensor_index(p, "head");
    assert(i_emb >= 0 && i_lnfw >= 0 && i_lnfb >= 0 && i_head >= 0);
    wcopy_t *wq = ANEW(&ar, wcopy_t, p->ntensors);
    int *touched = ANEW(&ar, int, p->ntensors);
    for (int ti = 0; ti < p->ntensors; ti++) {
        touched[ti] = p->t[ti].lane < 0 || p->t[ti].lane == lane;
        if (touched[ti] && p->t[ti].kind == NH_MAT && ti != i_emb) wcopy_make(&wq[ti], s->w[ti], &p->t[ti], ti == i_head);
    }
    gctx_t gc;
    memset(&gc, 0, sizeof gc);
    gc.s = s;
    gc.r = r;
    gc.gclip = o->gclip;
    gc.calib = o->gexp_out != NULL;
    gc.cal_max = ANEW(&ar, int, p->ntensors);
    gc.cal_have = ANEW(&ar, uint8_t, p->ntensors);
    if (!gc.calib)
        for (int ti = 0; ti < p->ntensors; ti++)
            if (touched[ti]) r->g[ti] = NEW(int32_t, numel(&p->t[ti]));
#ifdef NH_DEBUG_DUMP
    const char *dump_path = gc.calib ? NULL : getenv("NH_DUMP");
    if (dump_path) {
        gc.dv = ANEW(&ar, i64 *, p->ntensors);
        gc.de = ANEW(&ar, int32_t *, p->ntensors);
        for (int ti = 0; ti < p->ntensors; ti++)
            if (touched[ti]) {
                gc.dv[ti] = ANEW(&ar, i64, numel(&p->t[ti]));
                gc.de[ti] = ANEW(&ar, int32_t, numel(&p->t[ti]));
            }
    }
#endif

    /* ---- 7.2 forward ---- */
    int32_t *h = ANEW(&ar, int32_t, (size_t)T * d);
    {
        const nh_tensor_info *te = &p->t[i_emb];
        for (int t = 0; t < T; t++)
            for (int c = 0; c < d; c++) {
                i64 rv = term_(s->w[i_emb][(size_t)tok[t] * d + c], te->e - 8, KEEP(0, t, c), EH, p);
                if (iabs(rv) == NH_RTERM) r->tsat++;
                h[(size_t)t * d + c] = res_write(rv, r);
            }
    }
    tr_i32(&tr, "h", -1, h, (size_t)T * d);

    lfwd_t *lf = ANEW(&ar, lfwd_t, L);
    i64 *xq = ANEW(&ar, i64, (size_t)T * d);
    int32_t *Ex = ANEW(&ar, int32_t, T);
    for (int l = 0; l < L; l++) {
        lfwd_t *f = &lf[l];
        const layer_idx_t *x = &li[l];
        arena_t tmp = {0};
        /* norms */
        ln_input(T, d, h, EH, xq, Ex);
        ln_save_t *lns[2] = {&f->ln1, &f->ln2};
        for (int q = 0; q < 2; q++) {
            lns[q]->xh = ANEW(&ar, i64, (size_t)T * d);
            lns[q]->sig = ANEW(&ar, i64, T);
            lns[q]->Ex = ANEW(&ar, int32_t, T);
        }
        f->a1 = ANEW(&ar, int16_t, (size_t)T * d);
        f->a2 = ANEW(&ar, int16_t, (size_t)T * d);
        f->Ea1 = ANEW(&ar, int32_t, T);
        f->Ea2 = ANEW(&ar, int32_t, T);
        ln_fwd(T, d, xq, Ex, s->w[x->ln1w], s->w[x->ln1b], f->a1, f->Ea1, &f->ln1);
        ln_fwd(T, d, xq, Ex, s->w[x->ln2w], s->w[x->ln2b], f->a2, f->Ea2, &f->ln2);
        tr_q16(&tr, "a1", l, f->a1, f->Ea1, T, d, d);
        tr_q16(&tr, "a2", l, f->a2, f->Ea2, T, d, d);

        /* qkv */
        i64 *qkvv = ANEW(&tmp, i64, (size_t)T * D3);
        int32_t *qkve = ANEW(&tmp, int32_t, (size_t)T * D3);
        lin1(T, d, D3, f->a1, f->Ea1, &wq[x->qkvw], s->w[x->qkvb], qkvv, qkve);
        tr_ents(&tr, "qkv", l, qkvv, qkve, (size_t)T * D3);

        /* attention, per head */
        f->q8 = ANEW(&ar, int16_t, (size_t)T * d);
        f->k8 = ANEW(&ar, int16_t, (size_t)T * d);
        f->v8 = ANEW(&ar, int16_t, (size_t)T * d);
        f->eq8 = ANEW(&ar, int32_t, (size_t)H * T);
        f->ek8 = ANEW(&ar, int32_t, (size_t)H * T);
        f->ev8 = ANEW(&ar, int32_t, (size_t)H * T);
        f->lq8 = ANEW(&ar, uint8_t, (size_t)H * T);
        f->lk8 = ANEW(&ar, uint8_t, (size_t)H * T);
        f->lv8 = ANEW(&ar, uint8_t, (size_t)H * T);
        f->qcT = ANEW(&ar, int16_t, (size_t)d * T);
        f->kcT = ANEW(&ar, int16_t, (size_t)d * T);
        f->eqc = ANEW(&ar, int32_t, (size_t)d * NB);
        f->ekc = ANEW(&ar, int32_t, (size_t)d * NB);
        f->lqc = ANEW(&ar, uint8_t, (size_t)d * NB);
        f->lkc = ANEW(&ar, uint8_t, (size_t)d * NB);
        f->mx = ANEW(&ar, i64, (size_t)H * T);
        f->Z = ANEW(&ar, i64, (size_t)H * T);
        f->ov = ANEW(&ar, i64, (size_t)T * d);
        f->oe = ANEW(&ar, int32_t, (size_t)T * d);
        {
            i64 *qr = ANEW(&tmp, i64, (size_t)T * 64), *kr = ANEW(&tmp, i64, (size_t)T * 64);
            int32_t *Eq = ANEW(&tmp, int32_t, T), *Ek = ANEW(&tmp, int32_t, T);
            i64 *ev = ANEW(&tmp, i64, (size_t)T * 64);
            int32_t *ee = ANEW(&tmp, int32_t, (size_t)T * 64), *er = ANEW(&tmp, int32_t, (size_t)T * 64);
            int16_t *vcT = ANEW(&tmp, int16_t, (size_t)64 * T), *p8 = ANEW(&tmp, int16_t, (size_t)T * T);
            int32_t *evc = ANEW(&tmp, int32_t, (size_t)64 * NB), *ep8 = ANEW(&tmp, int32_t, (size_t)T * NB);
            uint8_t *lvc = ANEW(&tmp, uint8_t, (size_t)64 * NB), *lp8 = ANEW(&tmp, uint8_t, (size_t)T * NB);
            i64 *xrow = ANEW(&tmp, i64, T), *exr = ANEW(&tmp, i64, T);
            i64 *Cv = ANEW(&tmp, i64, (size_t)T * 64);
            int32_t *Ce = ANEW(&tmp, int32_t, (size_t)T * 64);
            tbuf tq, tk, tx, tm, tz, to;
            if (tr.on) {
                tb_init(&tq, "qr");
                tb_init(&tk, "kr");
                tb_init(&tx, "x");
                tb_init(&tm, "m");
                tb_init(&tz, "Z");
                tb_init(&to, "o");
            }
            for (int i = 0; i < T * NB; i++) ep8[i] = -7;
            for (int hh = 0; hh < H; hh++) {
                for (int t = 0; t < T; t++) {
                    size_t oq = (size_t)t * D3 + 64 * hh, ok_ = oq + d, ovv = oq + 2 * d;
                    req_(qkvv + oq, 1, qkve + oq, 1, 64, Q30, qr + (size_t)t * 64, 1, &Eq[t]);
                    rope_fwd(qr + (size_t)t * 64, p->rope_c + t * 8, p->rope_s + t * 8);
                    req_(qkvv + ok_, 1, qkve + ok_, 1, 64, Q30, kr + (size_t)t * 64, 1, &Ek[t]);
                    rope_fwd(kr + (size_t)t * 64, p->rope_c + t * 8, p->rope_s + t * 8);
                    f->lq8[hh * T + t] = (uint8_t)req16(qr + (size_t)t * 64, 1, &Eq[t], 0, 64, Q8,
                                                        f->q8 + (size_t)t * d + 64 * hh, 1, &f->eq8[hh * T + t]);
                    f->lk8[hh * T + t] = (uint8_t)req16(kr + (size_t)t * 64, 1, &Ek[t], 0, 64, Q8,
                                                        f->k8 + (size_t)t * d + 64 * hh, 1, &f->ek8[hh * T + t]);
                    f->lv8[hh * T + t] = (uint8_t)req16(qkvv + ovv, 1, qkve + ovv, 1, 64, Q8,
                                                        f->v8 + (size_t)t * d + 64 * hh, 1, &f->ev8[hh * T + t]);
                    for (int c = 0; c < 64; c++) {
                        ev[(size_t)t * 64 + c] = qkvv[ovv + c];
                        ee[(size_t)t * 64 + c] = qkve[ovv + c];
                    }
                }
                if (tr.on)
                    for (int t = 0; t < T; t++)
                        for (int c = 0; c < 64; c++) tb_ent(&tq, qr[(size_t)t * 64 + c], Eq[t]);
                if (tr.on)
                    for (int t = 0; t < T; t++)
                        for (int c = 0; c < 64; c++) tb_ent(&tk, kr[(size_t)t * 64 + c], Ek[t]);
                /* column copies per 128 tokens */
                for (int t = 0; t < T; t++)
                    for (int c = 0; c < 64; c++) er[(size_t)t * 64 + c] = Eq[t];
                cblkT(T, 64, qr, er, Q8, f->qcT + (size_t)64 * hh * T, f->eqc + (size_t)64 * hh * NB,
                      f->lqc + (size_t)64 * hh * NB);
                for (int t = 0; t < T; t++)
                    for (int c = 0; c < 64; c++) er[(size_t)t * 64 + c] = Ek[t];
                cblkT(T, 64, kr, er, Q8, f->kcT + (size_t)64 * hh * T, f->ekc + (size_t)64 * hh * NB,
                      f->lkc + (size_t)64 * hh * NB);
                cblkT(T, 64, ev, ee, Q8, vcT, evc, lvc);
                /* scores and softmax */
                const int16_t *q8 = f->q8 + 64 * hh, *k8 = f->k8 + 64 * hh;
                const int32_t *eq8 = f->eq8 + hh * T, *ek8 = f->ek8 + hh * T;
                memset(lp8, 0, (size_t)T * NB);
                for (int i = 0; i < T; i++) {
                    i64 m = 0, Z = 0;
                    for (int jj = 0; jj <= i; jj++) {
                        i64 sc = dot16(q8 + (size_t)i * d, k8 + (size_t)jj * d, 64);
                        xrow[jj] = q16_logit(sc, eq8[i] + ek8[jj] - 3);
                        if (jj == 0 || xrow[jj] > m) m = xrow[jj];
                    }
                    for (int jj = 0; jj <= i; jj++) {
                        exr[jj] = iexp_(-(m - xrow[jj] < X40 ? m - xrow[jj] : X40));
                        Z += exr[jj];
                    }
                    for (int jj = 0; jj < T; jj++) {
                        i64 pv = jj <= i ? rshift_(exr[jj], 9) : 0;
                        if (pv > 127) pv = 127;
                        p8[(size_t)i * T + jj] = (int16_t)pv;
                        if (pv) lp8[i * NB + jj / TB] = 1;
                    }
                    f->mx[hh * T + i] = m;
                    f->Z[hh * T + i] = Z;
                    if (tr.on) {
                        for (int jj = 0; jj <= i; jj++) tb_i64(&tx, xrow[jj]);
                        tb_i64(&tm, m);
                        tb_i64(&tz, Z);
                    }
                }
                csum(T, 64, T, TB, p8, ep8, lp8, vcT, evc, lvc, Q8, Q8, Cv, Ce);
                for (int i = 0; i < T; i++)
                    for (int c = 0; c < 64; c++) {
                        i64 C = Cv[(size_t)i * 64 + c];
                        size_t oo = (size_t)i * d + 64 * hh + c;
                        f->ov[oo] = C ? rdiv(C * ((i64)1 << 32), f->Z[hh * T + i]) : 0;
                        f->oe[oo] = f->ov[oo] ? Ce[(size_t)i * 64 + c] - 16 : 0;
                        if (tr.on) tb_ent(&to, f->ov[oo], f->oe[oo]);
                    }
            }
            if (tr.on) {
                tr_emit(&tr, "qr", l, &tq);
                tr_emit(&tr, "kr", l, &tk);
                tr_emit(&tr, "x", l, &tx);
                tr_emit(&tr, "m", l, &tm);
                tr_emit(&tr, "Z", l, &tz);
                tr_emit(&tr, "o", l, &to);
            }
        }
        /* o operand and attention output */
        f->o8 = ANEW(&ar, int16_t, (size_t)T * d);
        f->eo8 = ANEW(&ar, int32_t, (size_t)T * (d / KB));
        f->lo8 = ANEW(&ar, uint8_t, (size_t)T * (d / KB));
        rblk(T, d, KB, f->ov, f->oe, Q8, f->o8, f->eo8, f->lo8);
        i64 *attv = ANEW(&tmp, i64, (size_t)T * d);
        int32_t *atte = ANEW(&tmp, int32_t, (size_t)T * d);
        {
            seg_t sg = {f->o8, f->eo8, f->lo8, d, &wq[x->ow]};
            lin_chunked(T, d, &sg, 1, s->w[x->ob], attv, atte);
        }
        tr_ents(&tr, "att", l, attv, atte, (size_t)T * d);

        /* MLP */
        f->utv = ANEW(&ar, i64, (size_t)T * F);
        f->uev = ANEW(&ar, i64, (size_t)T * F);
        f->ute = ANEW(&ar, int32_t, (size_t)T * F);
        f->uee = ANEW(&ar, int32_t, (size_t)T * F);
        lin1(T, d, F, f->a2, f->Ea2, &wq[x->fc1tw], s->w[x->fc1tb], f->utv, f->ute);
        lin1(T, d, F, f->a2, f->Ea2, &wq[x->fc1ew], s->w[x->fc1eb], f->uev, f->uee);
        tr_ents(&tr, "ut", l, f->utv, f->ute, (size_t)T * F);
        tr_ents(&tr, "ue", l, f->uev, f->uee, (size_t)T * F);
        i64 *ftv = ANEW(&tmp, i64, (size_t)T * F), *fev = ANEW(&tmp, i64, (size_t)T * F);
        int32_t *fte = ANEW(&tmp, int32_t, (size_t)T * F), *fee = ANEW(&tmp, int32_t, (size_t)T * F);
        for (size_t i = 0; i < (size_t)T * F; i++) {
            gelu_fwd(f->utv[i], f->ute[i], &ftv[i], &fte[i]);
            gelu_fwd(f->uev[i], f->uee[i], &fev[i], &fee[i]);
        }
        tr_ents(&tr, "ft", l, ftv, fte, (size_t)T * F);
        tr_ents(&tr, "fe", l, fev, fee, (size_t)T * F);
        f->ft8 = ANEW(&ar, int16_t, (size_t)T * F);
        f->fe8 = ANEW(&ar, int16_t, (size_t)T * F);
        f->eft8 = ANEW(&ar, int32_t, (size_t)T * (F / KB));
        f->efe8 = ANEW(&ar, int32_t, (size_t)T * (F / KB));
        f->lft8 = ANEW(&ar, uint8_t, (size_t)T * (F / KB));
        f->lfe8 = ANEW(&ar, uint8_t, (size_t)T * (F / KB));
        rblk(T, F, KB, ftv, fte, Q8, f->ft8, f->eft8, f->lft8);
        rblk(T, F, KB, fev, fee, Q8, f->fe8, f->efe8, f->lfe8);
        i64 *mlpv = ANEW(&tmp, i64, (size_t)T * d);
        int32_t *mlpe = ANEW(&tmp, int32_t, (size_t)T * d);
        {
            seg_t sg[2] = {{f->ft8, f->eft8, f->lft8, F, &wq[x->fc2tw]}, {f->fe8, f->efe8, f->lfe8, F, &wq[x->fc2ew]}};
            lin_chunked(T, d, sg, 2, s->w[x->fc2b], mlpv, mlpe);
        }
        tr_ents(&tr, "mlp", l, mlpv, mlpe, (size_t)T * d);

        /* residual (§5.7) */
        for (int t = 0; t < T; t++)
            for (int c = 0; c < d; c++) {
                size_t i = (size_t)t * d + c;
                i64 ta = term_(attv[i], atte[i], KEEP(1 + 2 * l, t, c), EH, p);
                i64 tm = term_(mlpv[i], mlpe[i], KEEP(2 + 2 * l, t, c), EH, p);
                if (iabs(ta) == NH_RTERM) r->tsat++;
                if (iabs(tm) == NH_RTERM) r->tsat++;
                h[i] = res_write((i64)h[i] + ta + tm, r);
            }
        if (l == 0 && bind2) {
            /* §5.7 r0, then §6.1 level 2: the binding block X modifies the masks of sites >= 3 (§5.6) */
            uint32_t b8[8] = {0};
            for (size_t i = 0; i < (size_t)T * d; i++) b8[i % 8] += (uint32_t)h[i] ^ (uint32_t)((uint32_t)i * 0x9E3779B1u);
            for (int q = 0; q < 8; q++)
                for (int bb = 0; bb < 4; bb++) r->r0[4 * q + bb] = (uint8_t)(b8[q] >> (8 * bb));
            if (bn > 0) {
                uint8_t buf[9 + 32 + 32], seedA[32];
                memcpy(buf, "nb-bind-a", 9);
                memcpy(buf + 9, key, 32);
                memcpy(buf + 41, r->r0, 32);
                blake3_hash(buf, sizeof buf, seedA);
                uint8_t *X = NEW(uint8_t, (size_t)NH_BIND_WA * NH_BIND_CHUNK * 4);
                for (int a = 0; a < NH_BIND_WA; a++) {
                    r->a_pos[a] = bind_pos(seedA, a, bn);
                    bind_chunk(o, bs, r->a_pos[a], X + (size_t)a * NH_BIND_CHUNK * 4, r);
                }
                for (int site = 3; site < nsites; site++)
                    for (size_t i = 0; i < (size_t)T * d; i++) {
                        size_t xi = i % 65536;
                        uint16_t x16 = (uint16_t)(X[2 * xi] | (X[2 * xi + 1] << 8));
                        keep[(size_t)site * T * d + i] = (ks3[(size_t)(site - 3) * T * d + i] ^ x16) >= p->drop_threshold;
                    }
                free(X);
            }
        }
        tr_i32(&tr, "h", l, h, (size_t)T * d);
        arena_free(&tmp);
    }

    {
        /* the mask hash covers the masks as used (with the level-2 XOR at sites >= 3) */
        size_t nbits = (size_t)nsites * T * d;
        uint8_t *packed = NEW(uint8_t, nbits / 8);
        for (size_t i = 0; i < nbits; i++)
            if (keep[i]) packed[i / 8] |= (uint8_t)(1u << (i % 8));
        blake3_hash(packed, nbits / 8, r->mask_hash);
        free(packed);
    }

    /* final norm, head and loss; head backward (§7.2 item 3, §7.3 "Head") */
    ln_save_t lnf = {ANEW(&ar, i64, (size_t)T * d), ANEW(&ar, i64, T), ANEW(&ar, int32_t, T)};
    int16_t *af8 = ANEW(&ar, int16_t, (size_t)T * d);
    int32_t *Eaf = ANEW(&ar, int32_t, T);
    ln_input(T, d, h, EH, xq, Ex);
    ln_fwd(T, d, xq, Ex, s->w[i_lnfw], s->w[i_lnfb], af8, Eaf, &lnf);
    tr_q16(&tr, "af", -1, af8, Eaf, T, d, d);
    i64 *dafv = ANEW(&ar, i64, (size_t)T * d);
    int32_t *dafe = ANEW(&ar, int32_t, (size_t)T * d);
    i64 *gy = ANEW(&ar, i64, T);
    int16_t *swT = ANEW(&ar, int16_t, (size_t)V * T);
    int32_t *esw = ANEW(&ar, int32_t, (size_t)V * NB);
    uint8_t *lsw = ANEW(&ar, uint8_t, (size_t)V * NB);
    {
        const wcopy_t *wh = &wq[i_head];
        const int nc = V / VB;
        i64 *xrow = NEW(i64, V), *sblk = NEW(i64, (size_t)TB * V), *mc = NEW(i64, nc), *Zc = NEW(i64, nc);
        int32_t *sbe = NEW(int32_t, (size_t)TB * V);
        int16_t *sx = NEW(int16_t, V);
        int32_t *esx = NEW(int32_t, nc), *ebr = NEW(int32_t, (size_t)d * nc);
        uint8_t *lsx = NEW(uint8_t, nc), *lbr = NEW(uint8_t, (size_t)d * nc);
        i64 *Cv = NEW(i64, d);
        int32_t *Ce = NEW(int32_t, d);
        for (int kk = 0; kk < d; kk++)
            for (int c = 0; c < nc; c++) {
                ebr[kk * nc + c] = wh->eb[kk];
                lbr[kk * nc + c] = wh->lb[kk];
            }
        for (size_t i = 0; i < (size_t)TB * V; i++) sbe[i] = eg;
        tbuf tmc, tm, tz, ts, tg;
        if (tr.on) {
            tb_init(&tmc, "mc_Zc");
            tb_init(&tm, "m");
            tb_init(&tz, "Z");
            tb_init(&ts, "s");
            tb_init(&tg, "g_y");
        }
        for (int b = 0; b < NB; b++) {
            for (int a = 0; a < TB; a++) {
                int t = b * TB + a, in = MASKBIT(t + 1), y = tok[t + 1];
                for (int jj = 0; jj < V; jj++) {
                    i64 P = dot16(af8 + (size_t)t * d, wh->ft + (size_t)jj * d, d);
                    xrow[jj] = q16_logit(P, Eaf[t] + wh->ef[jj]);
                }
                i64 m, Z;
                i64 *srow = sblk + (size_t)a * V;
                gy[t] = loss_row(V, xrow, y, in, srow, mc, Zc, &m, &Z);
                if (tr.on) {
                    for (int c = 0; c < nc; c++) {
                        tb_i64(&tmc, mc[c]);
                        tb_i64(&tmc, Zc[c]);
                    }
                    tb_i64(&tm, m);
                    tb_i64(&tz, Z);
                    for (int jj = 0; jj < V; jj++) tb_i64(&ts, srow[jj]);
                    tb_i64(&tg, gy[t]);
                }
                /* d_af: soft part through the centred copy, exact target term */
                rblk(1, V, VB, srow, sbe, Q8, sx, esx, lsx);
                csum(1, d, V, VB, sx, esx, lsx, wh->b, ebr, lbr, Q8, Q8, Cv, Ce);
                for (int kk = 0; kk < d; kk++) {
                    i64 tv[2] = {Cv[kk], in ? gy[t] * wh->wc[(size_t)kk * V + y] : 0};
                    int32_t te[2] = {Ce[kk], eg + p->t[i_head].e - 8};
                    dafv[(size_t)t * d + kk] = asum_(tv, te, 2, &dafe[(size_t)t * d + kk]);
                }
            }
            /* the soft part's token-block copy for dW */
            for (int jj = 0; jj < V; jj++)
                lsw[jj * NB + b] = (uint8_t)req16(sblk + jj, V, sbe, V, TB, Q8, swT + (size_t)jj * T + (size_t)b * TB,
                                                  1, &esw[jj * NB + b]);
        }
        if (tr.on) {
            tr_emit(&tr, "mc_Zc", -1, &tmc);
            tr_emit(&tr, "m", -1, &tm);
            tr_emit(&tr, "Z", -1, &tz);
            tr_emit(&tr, "s", -1, &ts);
            tr_emit(&tr, "g_y", -1, &tg);
        }
        free(xrow);
        free(sblk);
        free(sbe);
        free(mc);
        free(Zc);
        free(sx);
        free(esx);
        free(lsx);
        free(ebr);
        free(lbr);
        free(Cv);
        free(Ce);
    }
    tr_ents(&tr, "d_af", -1, dafv, dafe, (size_t)T * d);
    {
        /* dW_head = gfin(csum(cblk(af8)^T, cblk(s)) + exact target terms) */
        int *first = NEW(int, V + 1), *list = NEW(int, T), *cnt = NEW(int, V);
        for (int t = 0; t < T; t++)
            if (MASKBIT(t + 1)) cnt[tok[t + 1]]++;
        for (int jj = 0; jj < V; jj++) first[jj + 1] = first[jj] + cnt[jj];
        memset(cnt, 0, sizeof(int) * V);
        for (int t = 0; t < T; t++)
            if (MASKBIT(t + 1)) list[first[tok[t + 1]] + cnt[tok[t + 1]]++] = t;
        i64 *afv = NEW(i64, (size_t)T * d);
        int32_t *afe = NEW(int32_t, (size_t)T * d);
        expand(T, d, d, af8, Eaf, afv, afe);
        int16_t *afcT = NEW(int16_t, (size_t)d * T);
        int32_t *eafc = NEW(int32_t, (size_t)d * NB);
        uint8_t *lafc = NEW(uint8_t, (size_t)d * NB);
        cblkT(T, d, afv, afe, Q8, afcT, eafc, lafc);
        dw_extra_t ex = {first, list, gy, af8, Eaf, eg};
        int RB = 16;
        i64 *Cv = NEW(i64, (size_t)RB * V);
        int32_t *Ce = NEW(int32_t, (size_t)RB * V);
        i64 *tv = NEW(i64, T + 1);
        int32_t *te = NEW(int32_t, T + 1);
        for (int k0 = 0; k0 < d; k0 += RB) {
            int rb = d - k0 < RB ? d - k0 : RB;
            csum(rb, V, T, TB, afcT + (size_t)k0 * T, eafc + (size_t)k0 * NB, lafc + (size_t)k0 * NB, swT, esw, lsw, Q8,
                 Q8, Cv, Ce);
            for (int kk = 0; kk < rb; kk++)
                for (int jj = 0; jj < V; jj++) {
                    int kx = k0 + kk, m = 1;
                    tv[0] = Cv[(size_t)kk * V + jj];
                    te[0] = Ce[(size_t)kk * V + jj];
                    for (int a = ex.first[jj]; a < ex.first[jj + 1]; a++) {
                        int t = ex.list[a];
                        tv[m] = gy[t] * af8[(size_t)t * d + kx];
                        te[m++] = eg + Eaf[t];
                    }
                    gfin_entry(&gc, i_head, (size_t)kx * V + jj, tv, te, m);
                }
        }
        free(first);
        free(list);
        free(cnt);
        free(afv);
        free(afe);
        free(afcT);
        free(eafc);
        free(lafc);
        free(Cv);
        free(Ce);
        free(tv);
        free(te);
    }
    /* dh = req(LNf_bwd(d_af), Q30) */
    i64 *dh = ANEW(&ar, i64, (size_t)T * d);
    int32_t *Edh = ANEW(&ar, int32_t, T);
    {
        i64 *dxv = NEW(i64, (size_t)T * d);
        int32_t *dxe = NEW(int32_t, (size_t)T * d);
        ln_bwd(&gc, T, d, &lnf, s->w[i_lnfw], i_lnfw, i_lnfb, dafv, dafe, dxv, dxe);
        for (int t = 0; t < T; t++)
            req_(dxv + (size_t)t * d, 1, dxe + (size_t)t * d, 1, d, Q30, dh + (size_t)t * d, 1, &Edh[t]);
        free(dxv);
        free(dxe);
    }
    if (tr.on) {
        tbuf tb;
        tb_init(&tb, "dh");
        for (int t = 0; t < T; t++)
            for (int c = 0; c < d; c++) tb_ent(&tb, dh[(size_t)t * d + c], Edh[t]);
        tr_emit(&tr, "dh", -1, &tb);
    }

    /* ---- 7.3 backward through the layers ---- */
    for (int l = L - 1; l >= 0; l--) {
        lfwd_t *f = &lf[l];
        const layer_idx_t *x = &li[l];
        arena_t tmp = {0};
        size_t Td = (size_t)T * d, TF = (size_t)T * F;
        /* 1. dropout masks */
        i64 *dAv = ANEW(&tmp, i64, Td), *dMv = ANEW(&tmp, i64, Td);
        int32_t *dAe = ANEW(&tmp, int32_t, Td), *dMe = ANEW(&tmp, int32_t, Td);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < d; c++) {
                size_t i = (size_t)t * d + c;
                int ka = KEEP(1 + 2 * l, t, c) && dh[i], km = KEEP(2 + 2 * l, t, c) && dh[i];
                dAv[i] = ka ? dh[i] * p->keep_scale : 0;
                dAe[i] = ka ? Edh[t] - p->keep_shift : 0;
                dMv[i] = km ? dh[i] * p->keep_scale : 0;
                dMe[i] = km ? Edh[t] - p->keep_shift : 0;
            }
        tr_ents(&tr, "dA", l, dAv, dAe, Td);
        tr_ents(&tr, "dM", l, dMv, dMe, Td);

        /* 2. MLP */
        int16_t *gM8 = ANEW(&tmp, int16_t, Td);
        int32_t *egM = ANEW(&tmp, int32_t, (size_t)T * (d / KB));
        uint8_t *lgM = ANEW(&tmp, uint8_t, (size_t)T * (d / KB));
        rblk(T, d, KB, dMv, dMe, Q8, gM8, egM, lgM);
        i64 *dftv = ANEW(&tmp, i64, TF), *dfev = ANEW(&tmp, i64, TF);
        int32_t *dfte = ANEW(&tmp, int32_t, TF), *dfee = ANEW(&tmp, int32_t, TF);
        {
            seg_t st = {gM8, egM, lgM, d, &wq[x->fc2tw]}, se = {gM8, egM, lgM, d, &wq[x->fc2ew]};
            lin_dx(T, F, &st, 1, dftv, dfte);
            lin_dx(T, F, &se, 1, dfev, dfee);
        }
        tr_ents(&tr, "dft", l, dftv, dfte, TF);
        tr_ents(&tr, "dfe", l, dfev, dfee, TF);
        {
            i64 *xv = NEW(i64, TF);
            int32_t *xe = NEW(int32_t, TF);
            expand(T, F, KB, f->ft8, f->eft8, xv, xe);
            lin_dw(&gc, x->fc2tw, T, F, d, xv, xe, dMv, dMe, NULL);
            expand(T, F, KB, f->fe8, f->efe8, xv, xe);
            lin_dw(&gc, x->fc2ew, T, F, d, xv, xe, dMv, dMe, NULL);
            free(xv);
            free(xe);
        }
        lin_db(&gc, x->fc2b, T, d, dMv, dMe);
        i64 *dutv = ANEW(&tmp, i64, TF), *duev = ANEW(&tmp, i64, TF);
        int32_t *dute = ANEW(&tmp, int32_t, TF), *duee = ANEW(&tmp, int32_t, TF);
        for (size_t i = 0; i < TF; i++) {
            dutv[i] = dftv[i] ? dftv[i] * gelu_D(f->utv[i], f->ute[i]) : 0;
            dute[i] = dutv[i] ? dfte[i] - 16 : 0;
            duev[i] = dfev[i] ? dfev[i] * gelu_D(f->uev[i], f->uee[i]) : 0;
            duee[i] = duev[i] ? dfee[i] - 16 : 0;
        }
        tr_ents(&tr, "dut", l, dutv, dute, TF);
        tr_ents(&tr, "due", l, duev, duee, TF);
        i64 *da2v = ANEW(&tmp, i64, Td);
        int32_t *da2e = ANEW(&tmp, int32_t, Td);
        {
            int16_t *gt = NEW(int16_t, TF), *ge = NEW(int16_t, TF);
            int32_t *egt = NEW(int32_t, (size_t)T * (F / KB)), *ege = NEW(int32_t, (size_t)T * (F / KB));
            uint8_t *lgt = NEW(uint8_t, (size_t)T * (F / KB)), *lge = NEW(uint8_t, (size_t)T * (F / KB));
            rblk(T, F, KB, dutv, dute, Q8, gt, egt, lgt);
            rblk(T, F, KB, duev, duee, Q8, ge, ege, lge);
            seg_t sg[2] = {{gt, egt, lgt, F, &wq[x->fc1tw]}, {ge, ege, lge, F, &wq[x->fc1ew]}};
            lin_dx(T, d, sg, 2, da2v, da2e);
            free(gt);
            free(ge);
            free(egt);
            free(ege);
            free(lgt);
            free(lge);
        }
        tr_ents(&tr, "da2", l, da2v, da2e, Td);
        {
            i64 *xv = NEW(i64, Td);
            int32_t *xe = NEW(int32_t, Td);
            expand(T, d, d, f->a2, f->Ea2, xv, xe);
            lin_dw(&gc, x->fc1tw, T, d, F, xv, xe, dutv, dute, NULL);
            lin_dw(&gc, x->fc1ew, T, d, F, xv, xe, duev, duee, NULL);
            free(xv);
            free(xe);
        }
        lin_db(&gc, x->fc1tb, T, F, dutv, dute);
        lin_db(&gc, x->fc1eb, T, F, duev, duee);

        /* 3. attention */
        i64 *dOv = ANEW(&tmp, i64, Td);
        int32_t *dOe = ANEW(&tmp, int32_t, Td);
        {
            int16_t *gA8 = NEW(int16_t, Td);
            int32_t *egA = NEW(int32_t, (size_t)T * (d / KB));
            uint8_t *lgA = NEW(uint8_t, (size_t)T * (d / KB));
            rblk(T, d, KB, dAv, dAe, Q8, gA8, egA, lgA);
            seg_t sg = {gA8, egA, lgA, d, &wq[x->ow]};
            lin_dx(T, d, &sg, 1, dOv, dOe);
            free(gA8);
            free(egA);
            free(lgA);
            i64 *xv = NEW(i64, Td);
            int32_t *xe = NEW(int32_t, Td);
            expand(T, d, KB, f->o8, f->eo8, xv, xe);
            lin_dw(&gc, x->ow, T, d, d, xv, xe, dAv, dAe, NULL);
            free(xv);
            free(xe);
        }
        lin_db(&gc, x->ob, T, d, dAv, dAe);
        tr_ents(&tr, "dO", l, dOv, dOe, Td);

        i64 *dqv = ANEW(&tmp, i64, (size_t)T * D3);
        int32_t *dqe = ANEW(&tmp, int32_t, (size_t)T * D3);
        {
            size_t TT = (size_t)T * T;
            i64 *Pm = ANEW(&tmp, i64, TT), *dSv = ANEW(&tmp, i64, TT), *dPr = ANEW(&tmp, i64, T);
            int32_t *dSe = ANEW(&tmp, int32_t, TT);
            int16_t *do16 = ANEW(&tmp, int16_t, (size_t)T * 64);
            i64 *do64 = ANEW(&tmp, i64, 64);
            int32_t *Edo = ANEW(&tmp, int32_t, T);
            uint8_t *ldo = ANEW(&tmp, uint8_t, T);
            int16_t *docT = ANEW(&tmp, int16_t, (size_t)64 * T);
            int32_t *edoc = ANEW(&tmp, int32_t, (size_t)64 * NB);
            uint8_t *ldoc = ANEW(&tmp, uint8_t, (size_t)64 * NB);
            i64 *hv = ANEW(&tmp, i64, (size_t)T * 64);
            int32_t *he = ANEW(&tmp, int32_t, (size_t)T * 64);
            int16_t *dsq = ANEW(&tmp, int16_t, TT), *dsqT = ANEW(&tmp, int16_t, TT);
            int16_t *p16b = ANEW(&tmp, int16_t, TT), *p16bT = ANEW(&tmp, int16_t, TT);
            int32_t *eds = ANEW(&tmp, int32_t, (size_t)NB * NB), *ep = ANEW(&tmp, int32_t, (size_t)NB * NB);
            uint8_t *lds = ANEW(&tmp, uint8_t, (size_t)NB * NB), *lp = ANEW(&tmp, uint8_t, (size_t)NB * NB);
            int32_t *eA = ANEW(&tmp, int32_t, (size_t)T * NB);
            uint8_t *lA = ANEW(&tmp, uint8_t, (size_t)T * NB);
            i64 *Cv = ANEW(&tmp, i64, (size_t)T * 64), *rq = ANEW(&tmp, i64, 64);
            int32_t *Ce = ANEW(&tmp, int32_t, (size_t)T * 64);
            bterm_t *bt = ANEW(&tmp, bterm_t, (size_t)T + 1);
            tbuf tP, tdP, tdl, tdS, tdV, tdQ, tdK;
            if (tr.on) {
                tb_init(&tP, "P");
                tb_init(&tdP, "dP");
                tb_init(&tdl, "delta");
                tb_init(&tdS, "dS");
                tb_init(&tdV, "dV");
                tb_init(&tdQ, "dQ");
                tb_init(&tdK, "dK");
            }
            for (int hh = 0; hh < H; hh++) {
                const int16_t *q8 = f->q8 + 64 * hh, *k8 = f->k8 + 64 * hh, *v8 = f->v8 + 64 * hh;
                const int32_t *eq8 = f->eq8 + hh * T, *ek8 = f->ek8 + hh * T, *ev8 = f->ev8 + hh * T;
                const uint8_t *lv8 = f->lv8 + hh * T;
                for (int t = 0; t < T; t++) {
                    size_t oo = (size_t)t * d + 64 * hh;
                    ldo[t] = (uint8_t)req16(dOv + oo, 1, dOe + oo, 1, 64, Q16, do16 + (size_t)t * 64, 1, &Edo[t]);
                    for (int c = 0; c < 64; c++) {
                        hv[(size_t)t * 64 + c] = dOv[oo + c];
                        he[(size_t)t * 64 + c] = dOe[oo + c];
                    }
                }
                cblkT(T, 64, hv, he, Q16, docT, edoc, ldoc);
                memset(Pm, 0, sizeof(i64) * TT);
                memset(dSv, 0, sizeof(i64) * TT);
                memset(dSe, 0, sizeof(int32_t) * TT);
                for (int i = 0; i < T; i++) {
                    i64 m = f->mx[hh * T + i], Z = f->Z[hh * T + i];
                    i64 *Prow = Pm + (size_t)i * T;
                    for (int jj = 0; jj <= i; jj++) {
                        i64 sc = dot16(q8 + (size_t)i * d, k8 + (size_t)jj * d, 64);
                        i64 xv = q16_logit(sc, eq8[i] + ek8[jj] - 3);
                        i64 ex = iexp_(-(m - xv < X40 ? m - xv : X40));
                        Prow[jj] = rdiv(ex * 32768, Z);
                        dPr[jj] = dot16(do16 + (size_t)i * 64, v8 + (size_t)jj * d, 64);
                    }
                    i64 Dv;
                    int32_t De, Ev;
                    int vlive = delta_row(i + 1, Prow, dPr, ev8, lv8, ldo[i], Edo[i], &Dv, &De, &Ev);
                    for (int jj = 0; jj <= i; jj++) {
                        i64 tv[2] = {dPr[jj], -Dv};
                        int32_t te[2] = {Edo[i] + ev8[jj], De};
                        int32_t ue;
                        i64 uv = asum_(tv, te, 2, &ue);
                        size_t o2 = (size_t)i * T + jj;
                        dSv[o2] = Prow[jj] * uv;
                        dSe[o2] = dSv[o2] ? ue - 18 : 0;
                    }
                    if (tr.on) {
                        for (int jj = 0; jj <= i; jj++) tb_i64(&tP, Prow[jj]);
                        for (int jj = 0; jj <= i; jj++) tb_ent(&tdP, dPr[jj], Edo[i] + ev8[jj]);
                        tb_ent(&tdl, Dv, De);
                        for (int jj = 0; jj <= i; jj++) tb_ent(&tdS, dSv[(size_t)i * T + jj], dSe[(size_t)i * T + jj]);
                    }
                    if (o->check) {
                        i64 sP = 0;
                        for (int jj = 0; jj <= i; jj++) sP += Prow[jj];
                        i64 ri = 32768 - sP;
                        if (iabs(ri) > r->rmax) r->rmax = iabs(ri);
                        if (ldo[i] && vlive) {
                            int b = Edo[i] + Ev - 16, n = 0;
                            for (int jj = 0; jj <= i; jj++) {
                                size_t o2 = (size_t)i * T + jj;
                                if (dSv[o2]) bt[n++] = (bterm_t){dSv[o2], dSe[o2] + 3};
                            }
                            if (Dv) bt[n++] = (bterm_t){-(i128)Dv * ri, De - 15};
                            if (!bound_holds(bt, n, b)) r->dsrow_ok = 0;
                            /* the superseded rule delta' = do16 . o16 */
                            size_t oo = (size_t)i * d + 64 * hh;
                            int32_t Eo16;
                            int olive = req_(f->ov + oo, 1, f->oe + oo, 1, 64, Q16, do64, 1, &Eo16);
                            i64 dd = 0;
                            for (int c = 0; c < 64; c++) dd += (i64)do16[(size_t)i * 64 + c] * do64[c];
                            int32_t Ed = (olive && dd) ? Edo[i] + Eo16 : 0;
                            if (!olive) dd = 0;
                            n = 0;
                            for (int jj = 0; jj <= i; jj++) {
                                i64 tv[2] = {dPr[jj], -dd};
                                int32_t te[2] = {Edo[i] + ev8[jj], Ed};
                                int32_t ue;
                                i64 uv = asum_(tv, te, 2, &ue);
                                if (Prow[jj] != 0 && uv != 0) bt[n++] = (bterm_t){(i128)Prow[jj] * uv, ue - 18 + 3};
                            }
                            if (dd) bt[n++] = (bterm_t){-(i128)dd * ri, Ed - 15};
                            if (!bound_holds(bt, n, b)) r->olddelta_fails++;
                        }
                    }
                }
                /* tiles */
                tblk(T, dSv, dSe, 0, Q16, dsq, eds, lds);
                tblk(T, Pm, NULL, -15, Q16, p16b, ep, lp); /* P for dV: Q16 per tile */
                for (int a = 0; a < T; a++)
                    for (int c = 0; c < T; c++) {
                        dsqT[(size_t)c * T + a] = dsq[(size_t)a * T + c];
                        p16bT[(size_t)c * T + a] = p16b[(size_t)a * T + c];
                    }
                /* dV_j = sum_i P_ij dO_i (reducing over queries) */
                for (int jj = 0; jj < T; jj++)
                    for (int b = 0; b < NB; b++) {
                        eA[jj * NB + b] = ep[b * NB + jj / TB];
                        lA[jj * NB + b] = lp[b * NB + jj / TB];
                    }
                csum(T, 64, T, TB, p16bT, eA, lA, docT, edoc, ldoc, Q16, Q16, Cv, Ce);
                for (int t = 0; t < T; t++)
                    for (int c = 0; c < 64; c++) {
                        size_t o2 = (size_t)t * D3 + 2 * d + 64 * hh + c;
                        dqv[o2] = Cv[(size_t)t * 64 + c];
                        dqe[o2] = Ce[(size_t)t * 64 + c];
                        if (tr.on) tb_ent(&tdV, dqv[o2], dqe[o2]);
                    }
                /* dQ_i = sum_j dS_ij k_j (reducing over keys) */
                for (int i = 0; i < T; i++)
                    for (int b = 0; b < NB; b++) {
                        eA[i * NB + b] = eds[(i / TB) * NB + b];
                        lA[i * NB + b] = lds[(i / TB) * NB + b];
                    }
                csum(T, 64, T, TB, dsq, eA, lA, f->kcT + (size_t)64 * hh * T, f->ekc + (size_t)64 * hh * NB,
                     f->lkc + (size_t)64 * hh * NB, Q16, Q8, Cv, Ce);
                for (int t = 0; t < T; t++) {
                    int32_t Eq;
                    req_(Cv + (size_t)t * 64, 1, Ce + (size_t)t * 64, 1, 64, Q30, rq, 1, &Eq);
                    rope_bwd(rq, p->rope_c + t * 8, p->rope_s + t * 8);
                    for (int c = 0; c < 64; c++) {
                        size_t o2 = (size_t)t * D3 + 64 * hh + c;
                        dqv[o2] = rq[c];
                        dqe[o2] = rq[c] ? Eq : 0;
                        if (tr.on) tb_ent(&tdQ, dqv[o2], dqe[o2]);
                    }
                }
                /* dK_j = sum_i dS_ij q_i (reducing over queries) */
                for (int jj = 0; jj < T; jj++)
                    for (int b = 0; b < NB; b++) {
                        eA[jj * NB + b] = eds[b * NB + jj / TB];
                        lA[jj * NB + b] = lds[b * NB + jj / TB];
                    }
                csum(T, 64, T, TB, dsqT, eA, lA, f->qcT + (size_t)64 * hh * T, f->eqc + (size_t)64 * hh * NB,
                     f->lqc + (size_t)64 * hh * NB, Q16, Q8, Cv, Ce);
                for (int t = 0; t < T; t++) {
                    int32_t Ek;
                    req_(Cv + (size_t)t * 64, 1, Ce + (size_t)t * 64, 1, 64, Q30, rq, 1, &Ek);
                    rope_bwd(rq, p->rope_c + t * 8, p->rope_s + t * 8);
                    for (int c = 0; c < 64; c++) {
                        size_t o2 = (size_t)t * D3 + d + 64 * hh + c;
                        dqv[o2] = rq[c];
                        dqe[o2] = rq[c] ? Ek : 0;
                        if (tr.on) tb_ent(&tdK, dqv[o2], dqe[o2]);
                    }
                }
            }
            if (tr.on) {
                tr_emit(&tr, "P", l, &tP);
                tr_emit(&tr, "dP", l, &tdP);
                tr_emit(&tr, "delta", l, &tdl);
                tr_emit(&tr, "dS", l, &tdS);
                tr_emit(&tr, "dV", l, &tdV);
                tr_emit(&tr, "dQ", l, &tdQ);
                tr_emit(&tr, "dK", l, &tdK);
            }
        }
        i64 *da1v = ANEW(&tmp, i64, Td);
        int32_t *da1e = ANEW(&tmp, int32_t, Td);
        {
            int16_t *gq = NEW(int16_t, (size_t)T * D3);
            int32_t *egq = NEW(int32_t, (size_t)T * (D3 / KB));
            uint8_t *lgq = NEW(uint8_t, (size_t)T * (D3 / KB));
            rblk(T, D3, KB, dqv, dqe, Q8, gq, egq, lgq);
            seg_t sg = {gq, egq, lgq, D3, &wq[x->qkvw]};
            lin_dx(T, d, &sg, 1, da1v, da1e);
            free(gq);
            free(egq);
            free(lgq);
            i64 *xv = NEW(i64, Td);
            int32_t *xe = NEW(int32_t, Td);
            expand(T, d, d, f->a1, f->Ea1, xv, xe);
            lin_dw(&gc, x->qkvw, T, d, D3, xv, xe, dqv, dqe, NULL);
            free(xv);
            free(xe);
        }
        lin_db(&gc, x->qkvb, T, D3, dqv, dqe);
        tr_ents(&tr, "da1", l, da1v, da1e, Td);

        /* 4. norms and residual */
        i64 *dx1v = ANEW(&tmp, i64, Td), *dx2v = ANEW(&tmp, i64, Td);
        int32_t *dx1e = ANEW(&tmp, int32_t, Td), *dx2e = ANEW(&tmp, int32_t, Td);
        ln_bwd(&gc, T, d, &f->ln1, s->w[x->ln1w], x->ln1w, x->ln1b, da1v, da1e, dx1v, dx1e);
        ln_bwd(&gc, T, d, &f->ln2, s->w[x->ln2w], x->ln2w, x->ln2b, da2v, da2e, dx2v, dx2e);
        {
            i64 *rv = NEW(i64, d);
            int32_t *re = NEW(int32_t, d);
            for (int t = 0; t < T; t++) {
                for (int c = 0; c < d; c++) {
                    size_t i = (size_t)t * d + c;
                    i64 tv[3] = {dh[i], dx1v[i], dx2v[i]};
                    int32_t te[3] = {Edh[t], dx1e[i], dx2e[i]};
                    rv[c] = asum_(tv, te, 3, &re[c]);
                }
                req_(rv, 1, re, 1, d, Q30, dh + (size_t)t * d, 1, &Edh[t]);
            }
            free(rv);
            free(re);
        }
        if (tr.on) {
            tbuf tb;
            tb_init(&tb, "dh");
            for (int t = 0; t < T; t++)
                for (int c = 0; c < d; c++) tb_ent(&tb, dh[(size_t)t * d + c], Edh[t]);
            tr_emit(&tr, "dh", l, &tb);
        }
        arena_free(&tmp);
    }

    /* embedding gradient: row r, column c is gfin(drop_0(dh_t)[c] : tok_t = r) */
    {
        int *first = NEW(int, V + 1), *list = NEW(int, T), *cnt = NEW(int, V);
        for (int t = 0; t < T; t++) cnt[tok[t]]++;
        for (int rr = 0; rr < V; rr++) first[rr + 1] = first[rr] + cnt[rr];
        memset(cnt, 0, sizeof(int) * V);
        for (int t = 0; t < T; t++) list[first[tok[t]] + cnt[tok[t]]++] = t;
        i64 *tv = NEW(i64, T);
        int32_t *te = NEW(int32_t, T);
        for (int rr = 0; rr < V; rr++) {
            if (first[rr + 1] == first[rr]) continue; /* rows no position reads stay 0 */
            for (int c = 0; c < d; c++) {
                int n = 0;
                for (int a = first[rr]; a < first[rr + 1]; a++) {
                    int t = list[a];
                    int kp = KEEP(0, t, c) && dh[(size_t)t * d + c];
                    tv[n] = kp ? dh[(size_t)t * d + c] * p->keep_scale : 0;
                    te[n++] = kp ? Edh[t] - p->keep_shift : 0;
                }
                gfin_entry(&gc, i_emb, (size_t)rr * d + c, tv, te, n);
            }
        }
        free(first);
        free(list);
        free(cnt);
        free(tv);
        free(te);
    }

#ifdef NH_DEBUG_DUMP
    /* Test hook (not consensus): the record, keep bits, weights, res_e and unrounded gradient entries for the float
     * gradient check (pow/tests/check_neuralhash_grad.py). */
    if (dump_path) {
        FILE *df = fopen(dump_path, "w");
        if (df) {
            fprintf(df, "j %u lane %d res_e %d\ntok", j, lane, EH);
            for (int t = 0; t <= T; t++) fprintf(df, " %d", tok[t]);
            fprintf(df, "\nmask");
            for (int t = 0; t <= T; t++) fprintf(df, " %d", MASKBIT(t));
            fprintf(df, "\n");
            for (int site = 0; site < nsites; site++) {
                fprintf(df, "keep %d ", site);
                for (size_t i = 0; i < (size_t)T * d; i++) fputc('0' + keep[(size_t)site * T * d + i], df);
                fprintf(df, "\n");
            }
            for (int ti = 0; ti < p->ntensors; ti++) {
                if (!touched[ti]) continue;
                fprintf(df, "w %s", p->t[ti].name);
                for (size_t i = 0; i < numel(&p->t[ti]); i++) fprintf(df, " %d", s->w[ti][i]);
                fprintf(df, "\ng %s", p->t[ti].name);
                for (size_t i = 0; i < numel(&p->t[ti]); i++)
                    fprintf(df, " %lld %d", (long long)gc.dv[ti][i], gc.de[ti][i]);
                fprintf(df, "\n");
            }
            fclose(df);
        }
    }
#endif
    /* ---- §6 GEXP calibration, or digest and ticket ---- */
    if (gc.calib) {
        for (int ti = 0; ti < p->ntensors; ti++)
            o->gexp_out[ti] = (touched[ti] && gc.cal_have[ti]) ? 11 - gc.cal_max[ti] : 0;
    } else {
        uint32_t a[8] = {0};
        uint32_t idx = 0;
        for (int ti = 0; ti < p->ntensors; ti++) {
            if (!touched[ti]) continue;
            size_t n = numel(&p->t[ti]);
            if (tr.on) {
                tbuf tb;
                tb_init(&tb, "g");
                for (size_t i = 0; i < n; i++) tb_i64(&tb, r->g[ti][i]);
                tr_emit(&tr, "g", -2 - ti, &tb);
            }
            for (size_t i = 0; i < n; i++, idx++)
                a[idx % 8] += (uint32_t)(r->g[ti][i] + 32768) ^ (uint32_t)(idx * 0x9E3779B1u);
        }
        for (int q = 0; q < 8; q++)
            for (int b = 0; b < 4; b++) r->digest[4 * q + b] = (uint8_t)(a[q] >> (8 * b));
        if (o->bind_level >= 1) {
            /* §6.1 level 1: the bound ticket */
            if (bn > 0) {
                uint8_t sb[7 + 64], seed[32];
                memcpy(sb, "nb-bind", 7);
                memcpy(sb + 7, key, 32);
                memcpy(sb + 39, r->digest, 32);
                blake3_hash(sb, sizeof sb, seed);
                size_t wl = 9 + 32 + (size_t)NH_BIND_W * NH_BIND_CHUNK * 4;
                uint8_t *wb = NEW(uint8_t, wl);
                memcpy(wb, "nb-bind-w", 9);
                memcpy(wb + 9, seed, 32);
                for (int c = 0; c < NH_BIND_W; c++) {
                    r->c_pos[c] = bind_pos(seed, c, bn);
                    bind_chunk(o, bs, r->c_pos[c], wb + 41 + (size_t)c * NH_BIND_CHUNK * 4, r);
                }
                blake3_hash(wb, wl, r->W);
                free(wb);
            } /* else W stays 32 zero bytes */
            uint8_t buf[96];
            memcpy(buf, r->digest, 32);
            memcpy(buf + 32, key, 32);
            memcpy(buf + 64, r->W, 32);
            blake3_hash(buf, 96, r->ticket);
        } else {
            uint8_t buf[64];
            memcpy(buf, r->digest, 32);
            memcpy(buf + 32, key, 32);
            blake3_hash(buf, 64, r->ticket);
        }
    }

    for (int ti = 0; ti < p->ntensors; ti++)
        if (touched[ti] && p->t[ti].kind == NH_MAT && ti != i_emb) wcopy_free(&wq[ti]);
    arena_free(&ar);
    return 0;
#undef KEEP
#undef MASKBIT
}

int nh_attempt(const nh_state *s, const nh_dataset *ds, const uint8_t key[32], int lane, int64_t gclip, nh_result *r) {
    nh_opts o;
    nh_opts_default(&o, s->p);
    o.gclip = gclip;
    return nh_attempt_ex(s, ds, key, lane, &o, r);
}

void nh_calibrate(nh_state *s, const nh_dataset *ds) {
    uint8_t ck[32];
    blake3_hash((const uint8_t *)"nb-gexp-calibration", 19, ck);
    nh_opts o;
    nh_opts_default(&o, s->p);
    o.force_j = 0;
    int *g = xcalloc((size_t)s->p->ntensors, sizeof(int));
    o.gexp_out = g;
    nh_result r;
    nh_attempt_ex(s, ds, ck, 0, &o, &r);
    nh_result_free(&r);
    memcpy(s->gexp, g, sizeof(int) * (size_t)s->p->ntensors);
    free(g);
}

void nh_result_free(nh_result *r) {
    for (int i = 0; i < NH_MAX_TENSORS; i++) {
        free(r->g[i]);
        r->g[i] = NULL;
    }
}

/* ---------------------------------------------------------------- §8 model step */
int nh_res_e_next(int res_e_old, int64_t hmax, int res_e_min) {
    if (hmax <= 0) return res_e_min;
    int e = res_e_old + bitlen((uint64_t)(hmax - 1)) + NH_RES_HEAD - 30;
    return e > res_e_min ? e : res_e_min;
}

int nh_micro_group(const uint8_t key[32], int k) {
    uint32_t v = (uint32_t)key[0] | ((uint32_t)key[1] << 8) | ((uint32_t)key[2] << 16) | ((uint32_t)key[3] << 24);
    return (int)(v % (uint32_t)k);
}

void nh_step_micro(nh_state *s, nh_result *const *rs, const uint8_t (*keys)[32], int n, int k, int hprime,
                   int64_t step_mul, int res_e_min) {
    if (n <= 0) return;
    const nh_profile *p = s->p;
    int nt = p->ntensors;
    int64_t **G = xcalloc((size_t)k * nt, sizeof(int64_t *));
    i64 hmax = 0;
    for (int a = 0; a < n; a++) {
        assert(rs[a]->res_e == rs[0]->res_e);
        if (rs[a]->hmax > hmax) hmax = rs[a]->hmax;
        int j = k > 1 ? nh_micro_group(keys[a], k) : 0;
        for (int ti = 0; ti < nt; ti++) {
            if (!rs[a]->g[ti]) continue;
            int64_t **gp = &G[(size_t)j * nt + ti];
            if (!*gp) *gp = xcalloc(numel(&p->t[ti]), sizeof(int64_t));
            for (size_t i = 0; i < numel(&p->t[ti]); i++) (*gp)[i] += rs[a]->g[ti][i];
        }
    }
    nh_step_groups(s, (const int64_t *const *)G, k, n, hprime, step_mul, rs[0]->res_e, hmax, res_e_min);
    for (size_t i = 0; i < (size_t)k * nt; i++) free(G[i]);
    free(G);
}

void nh_step(nh_state *s, nh_result *const *rs, int n, int hprime, int64_t step_mul, int res_e_min) {
    nh_step_micro(s, rs, NULL, n, 1, hprime, step_mul, res_e_min);
}

static i64 step_size(const nh_profile *p, int ti, int hprime, int64_t step_mul) {
    i64 W = p->warmup, st = p->t[ti].step * step_mul;
    i64 hw = hprime + 1 < W ? hprime + 1 : W;
    i64 step = floordiv(st * hw, W);
    return step < 1 ? 1 : step;
}

void nh_step_groups(nh_state *s, const int64_t *const *G, int k, int n_attempts, int hprime, int64_t step_mul,
                    int res_e_old, int64_t hmax, int res_e_min) {
    if (n_attempts <= 0) return;
    const nh_profile *p = s->p;
    for (int j = 0; j < k; j++)
        for (int ti = 0; ti < p->ntensors; ti++) {
            const int64_t *g = G[(size_t)j * p->ntensors + ti];
            size_t n = numel(&p->t[ti]);
            if (!g) { /* untouched: unchanged, momentum included; u = 0 */
                if (j == k - 1) memset(s->u[ti], 0, n);
                continue;
            }
            i64 step = step_size(p, ti, hprime, step_mul);
#ifdef NB_PARALLEL_STEP
            // Each entry reads its own momentum and gradient only. Finish each micro-step before the next.
#pragma omp parallel for schedule(static) num_threads(12) if(n >= 1048576)
#endif
            for (size_t i = 0; i < n; i++) {
                i64 gi = g[i]; /* i64 arithmetic throughout (the NeuralHash rules) */
                i64 M = s->m[ti][i];
                i64 c = M + tdiv(gi - M, 4);
                int u = sign_(c);
                s->w[ti][i] = (int16_t)clip(s->w[ti][i] - step * u, -32767, 32767);
                s->m[ti][i] = (int32_t)(M + tdiv(gi - M, 7));
                if (j == k - 1) s->u[ti][i] = (int8_t)u;
            }
        }
    s->res_e = nh_res_e_next(res_e_old, hmax, res_e_min);
}

void nh_step_sum(nh_state *s, const int64_t *const *G, int n_attempts, int hprime, int64_t step_mul, int res_e_old,
                 int64_t hmax, int res_e_min) {
    nh_step_groups(s, G, 1, n_attempts, hprime, step_mul, res_e_old, hmax, res_e_min);
}

/* ---------------------------------------------------------------- 1.01 download cap (the NeuralHash rules) */
/* Symbol of an applied update u against its prediction p: context A (p != 0): 0 u = p, 1 u = 0, 2 u = -p; context B
 * (p = 0): 0 u = 0, 1 u = +1, 2 u = -1. */
static int code_ctx(int p) { return p != 0 ? 0 : 1; }
static int code_sym(int u, int p) {
    if (p != 0) return u == p ? 0 : (u == 0 ? 1 : 2);
    return u == 0 ? 0 : (u > 0 ? 1 : 2);
}
static void code_freqs(const uint64_t n[3], uint32_t f[3]) {
    uint64_t N = n[0] + n[1] + n[2];
    if (N == 0) {
        f[0] = 4096, f[1] = 0, f[2] = 0;
        return;
    }
    int64_t sum = 0;
    for (int x = 0; x < 3; x++) {
        uint64_t v = n[x] * 4096 / N;
        f[x] = n[x] == 0 ? 0 : (uint32_t)(v < 1 ? 1 : v);
        sum += f[x];
    }
    int big = 0;
    for (int x = 1; x < 3; x++)
        if (f[x] > f[big]) big = x;
    f[big] = (uint32_t)((int64_t)f[big] + 4096 - sum);
}
size_t nh_code_chunk(const int8_t *u, const int8_t *p, size_t m, uint8_t *out) {
    uint64_t n[2][3] = {{0}};
    for (size_t i = 0; i < m; i++) n[code_ctx(p[i])][code_sym(u[i], p[i])]++;
    uint32_t f[2][3], b[2][3];
    for (int c = 0; c < 2; c++) {
        code_freqs(n[c], f[c]);
        b[c][0] = 0, b[c][1] = f[c][0], b[c][2] = f[c][0] + f[c][1];
    }
    uint8_t *em = out ? xmalloc_raw(2 * m + 16) : NULL;
    size_t ne = 0;
    uint32_t x = (uint32_t)1 << 23;
    for (size_t k = m; k-- > 0;) {
        const int c = code_ctx(p[k]), sy = code_sym(u[k], p[k]);
        const uint32_t fs = f[c][sy], bs = b[c][sy];
        while ((uint64_t)x >= ((uint64_t)fs << 19)) {
            if (em) em[ne] = (uint8_t)(x & 255);
            ne++;
            x >>= 8;
        }
        x = (x / fs) * 4096 + x % fs + bs;
    }
    const size_t size = 16 + ne;
    if (out) {
        const uint32_t plen = (uint32_t)(4 + ne);
        for (int i = 0; i < 4; i++) out[i] = (uint8_t)(plen >> (8 * i));
        const uint32_t hf[4] = {f[0][0], f[0][1], f[1][0], f[1][1]};
        for (int i = 0; i < 4; i++) out[4 + 2 * i] = (uint8_t)hf[i], out[5 + 2 * i] = (uint8_t)(hf[i] >> 8);
        for (int i = 0; i < 4; i++) out[12 + i] = (uint8_t)(x >> (8 * i));
        for (size_t i = 0; i < ne; i++) out[16 + i] = em[ne - 1 - i];
        free(em);
    }
    return size;
}
size_t nh_code_tensor(const int8_t *u, const int8_t *p, size_t n, uint8_t *out) {
    size_t size = 0;
    for (size_t k = 0; k < n; k += NH_CHUNK) {
        const size_t m = n - k < NH_CHUNK ? n - k : NH_CHUNK;
        size += nh_code_chunk(u + k, p + k, m, out ? out + size : NULL);
    }
    return size;
}
/* The applied updates of tensor ti over the k micro-steps of a step, under the fallback ratio rho (of 128):
 * u[j * n + i]; touched[j] says whether micro-step j touched the tensor. The state is not changed: the momentum is
 * followed in a scratch copy. Kept entries: the floor(rho nnz(s) / 128) largest |c| with s != 0, ties to the lower
 * index. */
static void tensor_updates(const nh_state *s, const int64_t *const *G, int k, int ti, int rho, int8_t *u, int *touched) {
    const nh_profile *p = s->p;
    const size_t n = numel(&p->t[ti]);
    int32_t *M = xmalloc_raw(n * sizeof(int32_t));
    i64 *c = rho < 128 ? xmalloc_raw(n * sizeof(i64)) : NULL;
    memcpy(M, s->m[ti], n * sizeof(int32_t));
    for (int j = 0; j < k; j++) {
        const int64_t *g = G[(size_t)j * p->ntensors + ti];
        int8_t *uj = u + (size_t)j * n;
        touched[j] = g != NULL;
        if (!g) {
            memset(uj, 0, n);
            continue;
        }
        size_t nnz = 0;
        for (size_t i = 0; i < n; i++) {
            const i64 Mi = M[i], ci = Mi + tdiv(g[i] - Mi, 4);
            uj[i] = (int8_t)sign_(ci);
            nnz += ci != 0;
            if (c) c[i] = ci < 0 ? -ci : ci;
            M[i] = (int32_t)(Mi + tdiv(g[i] - Mi, 7));
        }
        if (c) { /* keep the n_keep largest |c|: threshold T by bisection, then ties by index */
            const size_t keep = (size_t)((uint64_t)rho * nnz / 128);
            i64 lo = 0, hi = (i64)1 << 40; /* |c| < 2^33 */
            while (lo < hi) {             /* the largest T with count(|c| >= T) >= keep */
                const i64 mid = lo + (hi - lo + 1) / 2;
                size_t cnt = 0;
                for (size_t i = 0; i < n; i++) cnt += uj[i] != 0 && c[i] >= mid;
                if (cnt >= keep) lo = mid; else hi = mid - 1;
            }
            size_t above = 0;
            for (size_t i = 0; i < n; i++) above += uj[i] != 0 && c[i] > lo;
            size_t ties = keep - above;
            for (size_t i = 0; i < n; i++) {
                if (!uj[i] || c[i] > lo) continue;
                if (c[i] == lo && ties > 0 && keep > 0) {
                    ties--;
                    continue;
                }
                uj[i] = 0;
            }
            if (keep == 0) memset(uj, 0, n);
        }
    }
    free(M);
    free(c);
}
/* The coded size of tensor ti's updates over the step's micro-steps (0 for a micro-step that did not touch it). */
static size_t tensor_coded(const nh_state *s, int k, int ti, const int8_t *u, const int *touched) {
    const size_t n = numel(&s->p->t[ti]);
    size_t size = 0;
    for (int j = 0; j < k; j++)
        if (touched[j]) size += nh_code_tensor(u + (size_t)j * n, j ? u + (size_t)(j - 1) * n : s->u[ti], n, NULL);
    return size;
}
static const int RHO_LADDER[] = {128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 4, 2, 1, 0};
int64_t nh_delta_sizes(const nh_state *s, const int64_t *const *G, int k, int rho, int64_t *lane_size) {
    const nh_profile *p = s->p;
    int64_t trunk = 0;
    for (int l = 0; l < p->lanes; l++) lane_size[l] = 0;
    int *touched = xmalloc_raw((size_t)k * sizeof(int));
    for (int ti = 0; ti < p->ntensors; ti++) {
        const size_t n = numel(&p->t[ti]);
#ifdef NB_PARALLEL_STEP
        // The first cap trial with one micro-step has no cross-entry ranking.
        // Use the original independent codec chunks, adding their integer byte counts.
        if (k == 1 && rho == 128 && n >= 1048576) {
            const int64_t *g = G[ti];
            if (!g) continue;
            int64_t bytes = 0;
#pragma omp parallel for schedule(static) num_threads(12) reduction(+:bytes)
            for (size_t c = 0; c < n; c += NH_CHUNK) {
                int8_t chunk[NH_CHUNK];
                const size_t m = n - c < NH_CHUNK ? n - c : NH_CHUNK;
                for (size_t z = 0; z < m; ++z) {
                    const i64 mi = s->m[ti][c + z];
                    chunk[z] = (int8_t)sign_(mi + tdiv(g[c + z] - mi, 4));
                }
                bytes += (int64_t)nh_code_chunk(chunk, s->u[ti] + c, m, NULL);
            }
            if (p->t[ti].lane < 0) trunk += bytes; else lane_size[p->t[ti].lane] += bytes;
            continue;
        }
#endif
        int8_t *u = xmalloc_raw((size_t)k * n);
        tensor_updates(s, G, k, ti, rho, u, touched);
        const int64_t sz = (int64_t)tensor_coded(s, k, ti, u, touched);
        if (p->t[ti].lane < 0) trunk += sz; else lane_size[p->t[ti].lane] += sz;
        free(u);
    }
    free(touched);
    int64_t worst = 0;
    for (int l = 0; l < p->lanes; l++) {
        lane_size[l] += trunk;
        if (lane_size[l] > worst) worst = lane_size[l];
    }
    return worst;
}
int nh_step_capped(nh_state *s, const int64_t *const *G, int k, int n_attempts, int hprime, int64_t step_mul,
                   int res_e_old, int64_t hmax, int res_e_min, int64_t max_delta) {
    if (n_attempts <= 0) return 128;
    const nh_profile *p = s->p;
    int64_t *ls = xmalloc_raw((size_t)(p->lanes > 0 ? p->lanes : 1) * sizeof(int64_t));
    int rho = 0;
    for (size_t r = 0; r < sizeof RHO_LADDER / sizeof RHO_LADDER[0]; r++)
        if (nh_delta_sizes(s, G, k, RHO_LADDER[r], ls) <= max_delta) {
            rho = RHO_LADDER[r];
            break;
        }
    free(ls);
    if (rho == 128) {
        nh_step_groups(s, G, k, n_attempts, hprime, step_mul, res_e_old, hmax, res_e_min);
        return rho;
    }
    int *touched = xmalloc_raw((size_t)k * sizeof(int));
    for (int ti = 0; ti < p->ntensors; ti++) {
        const size_t n = numel(&p->t[ti]);
        int8_t *u = xmalloc_raw((size_t)k * n);
        tensor_updates(s, G, k, ti, rho, u, touched);
        const i64 step = step_size(p, ti, hprime, step_mul);
        for (int j = 0; j < k; j++) {
            const int64_t *g = G[(size_t)j * p->ntensors + ti];
            if (!g) continue;
            for (size_t i = 0; i < n; i++) {
                const i64 Mi = s->m[ti][i];
                s->w[ti][i] = (int16_t)clip(s->w[ti][i] - step * u[(size_t)j * n + i], -32767, 32767);
                s->m[ti][i] = (int32_t)(Mi + tdiv(g[i] - Mi, 7));
            }
        }
        memcpy(s->u[ti], u + (size_t)(k - 1) * n, n); /* 0 where the last micro-step did not touch it */
        free(u);
    }
    free(touched);
    s->res_e = nh_res_e_next(res_e_old, hmax, res_e_min);
    return rho;
}

void nh_apply_update(nh_state *s, const int8_t *const *u, int hprime, int64_t step_mul, int res_e_new) {
    const nh_profile *p = s->p;
    for (int ti = 0; ti < p->ntensors; ti++) {
        const size_t n = numel(&p->t[ti]);
        if (!u[ti]) {
            memset(s->u[ti], 0, n);
            continue;
        }
        const i64 step = step_size(p, ti, hprime, step_mul);
        for (size_t i = 0; i < n; i++) s->w[ti][i] = (int16_t)clip(s->w[ti][i] - step * u[ti][i], -32767, 32767);
        memcpy(s->u[ti], u[ti], n);
    }
    s->res_e = res_e_new;
}

void nh_state_predict(nh_state *dst, const nh_state *src, int nj, int hprime, int64_t step_mul, int form) {
    const nh_profile *p = src->p;
    assert(dst->p == p || dst->p->ntensors == p->ntensors);
    for (int ti = 0; ti < p->ntensors; ti++) {
        size_t n = numel(&p->t[ti]);
        i64 step = step_size(p, ti, hprime, step_mul);
        for (size_t i = 0; i < n; i++) {
            int v = form ? sign_(src->m[ti][i]) : src->u[ti][i];
            dst->w[ti][i] = (int16_t)clip(src->w[ti][i] - (i64)nj * step * v, -32767, 32767);
        }
        memcpy(dst->m[ti], src->m[ti], n * sizeof(int32_t));
        memcpy(dst->u[ti], src->u[ti], n);
        dst->gexp[ti] = src->gexp[ti];
    }
    dst->res_e = src->res_e;
}

/* ---------------------------------------------------------------- §6.1 verification binding */
static int is_trunk(const nh_tensor_info *t) { return t->lane < 0; }

/* ---------------------------------------------------------------- 1.01 chunked state roots (the consensus rules) */
/* BLAKE3 Merkle root of n leaves (h is overwritten): inner node BLAKE3(0x01 || l || r), an unpaired node moves up a
 * level unchanged; 32 zero bytes for no leaf. */
static void root_merkle(uint8_t (*h)[32], size_t n, uint8_t out[32]) {
    if (n == 0) {
        memset(out, 0, 32);
        return;
    }
    while (n > 1) {
        size_t k = 0;
        for (size_t i = 0; i + 1 < n; i += 2) {
            uint8_t b[65];
            b[0] = 1;
            memcpy(b + 1, h[i], 32);
            memcpy(b + 33, h[i + 1], 32);
            blake3_hash(b, 65, h[k++]);
        }
        if (n % 2) memcpy(h[k++], h[n - 1], 32);
        n = k;
    }
    memcpy(out, h[0], 32);
}
void nh_tensor_root(int i, int gexp, const int16_t *w, const int32_t *m, const int8_t *u, size_t n, uint8_t out[32]) {
    const size_t nc = n ? (n + NH_CHUNK - 1) / NH_CHUNK : 1;
    uint8_t(*h)[32] = xmalloc_raw(nc * 32);
    uint8_t *buf = xmalloc_raw(13 + (size_t)NH_CHUNK * 6 + NH_CHUNK / 4 + 1);
    assert(h && buf);
    for (size_t c = 0; c < nc; c++) {
        const size_t a = c * NH_CHUNK, b = n < a + NH_CHUNK ? n : a + NH_CHUNK;
        uint8_t *q = buf;
        *q++ = m ? 0x00 : 0x04;
        if (m)
            for (int k = 0; k < 4; k++) *q++ = (uint8_t)((uint32_t)gexp >> (8 * k));
        for (int k = 0; k < 4; k++) *q++ = (uint8_t)((uint32_t)i >> (8 * k));
        for (int k = 0; k < 4; k++) *q++ = (uint8_t)((uint32_t)c >> (8 * k));
        for (size_t x = a; x < b; x++) {
            const uint16_t v = (uint16_t)w[x];
            *q++ = (uint8_t)v;
            *q++ = (uint8_t)(v >> 8);
        }
        if (m)
            for (size_t x = a; x < b; x++)
                for (int k = 0; k < 4; k++) *q++ = (uint8_t)((uint32_t)m[x] >> (8 * k));
        for (size_t x = a; x < b; x += 4) { /* u_last packed: 00 = 0, 01 = +1, 11 = -1, first element low */
            uint8_t byte = 0;
            for (size_t y = x; y < x + 4 && y < b; y++)
                byte |= (uint8_t)((u[y] == 1 ? 1 : u[y] == -1 ? 3 : 0) << (2 * (y - x)));
            *q++ = byte;
        }
        blake3_hash(buf, (size_t)(q - buf), h[c]);
    }
    root_merkle(h, nc, out);
    free(h);
    free(buf);
}
static void res_e_leaf(int res_e, uint8_t out[32]) {
    uint8_t b[5] = {2, (uint8_t)res_e, (uint8_t)((uint32_t)res_e >> 8), (uint8_t)((uint32_t)res_e >> 16),
                    (uint8_t)((uint32_t)res_e >> 24)};
    blake3_hash(b, 5, out);
}
void nh_model_root(const nh_state *s, uint8_t out[32]) {
    const nh_profile *p = s->p;
    uint8_t(*h)[32] = xmalloc_raw(((size_t)p->ntensors + 1) * 32);
    for (int i = 0; i < p->ntensors; i++) nh_tensor_root(i, s->gexp[i], s->w[i], s->m[i], s->u[i], numel(&p->t[i]), h[i]);
    res_e_leaf(s->res_e, h[p->ntensors]);
    root_merkle(h, (size_t)p->ntensors + 1, out);
    free(h);
}
void nh_weights_root(const nh_state *s, uint8_t out[32]) {
    const nh_profile *p = s->p;
    const size_t nt = (size_t)p->ntensors;
    uint8_t(*all)[32] = xmalloc_raw(nt * 32), (*grp)[32] = xmalloc_raw((nt + 1) * 32), (*top)[32] = xmalloc_raw(((size_t)p->lanes + 2) * 32);
    for (int i = 0; i < p->ntensors; i++) nh_tensor_root(i, 0, s->w[i], NULL, s->u[i], numel(&p->t[i]), all[i]);
    size_t ntop = 0, k = 0;
    for (int i = 0; i < p->ntensors; i++)
        if (p->t[i].lane < 0) memcpy(grp[k++], all[i], 32);
    root_merkle(grp, k, top[ntop++]);
    for (int l = 0; l < p->lanes; l++) {
        k = 0;
        for (int i = 0; i < p->ntensors; i++)
            if (p->t[i].lane == l) memcpy(grp[k++], all[i], 32);
        if (k) root_merkle(grp, k, top[ntop++]);
    }
    res_e_leaf(s->res_e, top[ntop++]);
    root_merkle(top, ntop, out);
    free(all);
    free(grp);
    free(top);
}

int64_t nh_bind_nchunks(const nh_profile *p) {
    int64_t n = 0;
    for (int ti = 0; ti < p->ntensors; ti++)
        if (is_trunk(&p->t[ti])) n += (int64_t)((numel(&p->t[ti]) + NH_BIND_CHUNK - 1) / NH_BIND_CHUNK);
    return n;
}

static void bsum_fill(int32_t *dst, const nh_profile *p, const int32_t *entries) {
    size_t off = 0, c = 0;
    for (int ti = 0; ti < p->ntensors; ti++) {
        if (!is_trunk(&p->t[ti])) continue;
        size_t n = numel(&p->t[ti]);
        for (size_t k = 0; k < n; k += NH_BIND_CHUNK, c++) {
            size_t m = n - k < NH_BIND_CHUNK ? n - k : NH_BIND_CHUNK;
            memcpy(dst + c * NH_BIND_CHUNK, entries + off + k, m * sizeof(int32_t)); /* the rest stays 0 */
        }
        off += n;
    }
}

void nh_bsum_alloc(nh_bsum *b, int64_t n) {
    b->n = n;
    b->nleaves = n;
    b->chunk = n ? xcalloc((size_t)n * NH_BIND_CHUNK, sizeof(int32_t)) : NULL;
    assert(b->chunk || !n);
}

void nh_bsum_from_entries(nh_bsum *b, const nh_profile *p, const int32_t *entries, const int32_t *pm) {
    b->n = nh_bind_nchunks(p);
    b->nleaves = pm ? 2 * b->n : b->n;
    b->chunk = xcalloc((size_t)b->nleaves * NH_BIND_CHUNK, sizeof(int32_t));
    assert(b->chunk || !b->nleaves);
    bsum_fill(b->chunk, p, entries);
    if (pm) bsum_fill(b->chunk + (size_t)b->n * NH_BIND_CHUNK, p, pm);
}

void nh_bsum_from_results(nh_bsum *b, const nh_profile *p, nh_result *const *rs, const uint8_t (*keys)[32], int n,
                          int signed_sum) {
    size_t total = 0;
    for (int ti = 0; ti < p->ntensors; ti++)
        if (is_trunk(&p->t[ti])) total += numel(&p->t[ti]);
    i64 *s1 = xcalloc(total ? total : 1, sizeof(i64)), *s2 = xcalloc(total ? total : 1, sizeof(i64));
    for (int a = 0; a < n; a++) {
        int eps = 1;
        if (signed_sum) {
            uint8_t buf[12 + 32], h[32];
            memcpy(buf, "nb-bind-sign", 12);
            memcpy(buf + 12, keys[a], 32);
            blake3_hash(buf, sizeof buf, h);
            eps = (h[0] & 1) ? -1 : 1;
        }
        size_t off = 0;
        for (int ti = 0; ti < p->ntensors; ti++) {
            if (!is_trunk(&p->t[ti])) continue;
            size_t m = numel(&p->t[ti]);
            assert(rs[a]->g[ti]);
            for (size_t i = 0; i < m; i++) {
                s1[off + i] += rs[a]->g[ti][i];
                s2[off + i] += eps * rs[a]->g[ti][i];
            }
            off += m;
        }
    }
    int32_t *e1 = xmalloc_raw(sizeof(int32_t) * (total ? total : 1)), *e2 = xmalloc_raw(sizeof(int32_t) * (total ? total : 1));
    for (size_t i = 0; i < total; i++) {
        assert(s1[i] == (int32_t)s1[i] && s2[i] == (int32_t)s2[i]);
        e1[i] = (int32_t)s1[i];
        e2[i] = (int32_t)s2[i];
    }
    nh_bsum_from_entries(b, p, e1, signed_sum ? e2 : NULL);
    free(s1);
    free(s2);
    free(e1);
    free(e2);
}

void nh_bsum_copy(nh_bsum *dst, const nh_bsum *src) {
    *dst = *src;
    dst->chunk = xmalloc_raw(sizeof(int32_t) * (size_t)(src->nleaves ? src->nleaves : 1) * NH_BIND_CHUNK);
    memcpy(dst->chunk, src->chunk, sizeof(int32_t) * (size_t)src->nleaves * NH_BIND_CHUNK);
}

void nh_bsum_free(nh_bsum *b) {
    free(b->chunk);
    memset(b, 0, sizeof *b);
}

void nh_bsum_cbytes(const nh_bsum *b, int64_t c, uint8_t out[NH_BIND_CHUNK * 4]) {
    const int32_t *v = b->chunk + (size_t)c * NH_BIND_CHUNK;
    for (int i = 0; i < NH_BIND_CHUNK; i++)
        for (int q = 0; q < 4; q++) out[4 * i + q] = (uint8_t)((uint32_t)v[i] >> (8 * q));
}

static void bind_leaf(const nh_bsum *b, int64_t c, uint8_t out[32]) {
    uint8_t *buf = xmalloc_raw(5 + NH_BIND_CHUNK * 4);
    buf[0] = 0x05;
    for (int q = 0; q < 4; q++) buf[1 + q] = (uint8_t)((uint64_t)c >> (8 * q));
    nh_bsum_cbytes(b, c, buf + 5);
    blake3_hash(buf, 5 + NH_BIND_CHUNK * 4, out);
    free(buf);
}

static void bind_node(const uint8_t l[32], const uint8_t r[32], uint8_t out[32]) {
    uint8_t buf[65];
    buf[0] = 0x01;
    memcpy(buf + 1, l, 32);
    memcpy(buf + 33, r, 32);
    blake3_hash(buf, 65, out);
}

static void bind_top(int64_t nleaves, const uint8_t root[32], uint8_t out[32]) {
    uint8_t buf[37];
    buf[0] = 0x06;
    for (int q = 0; q < 4; q++) buf[1 + q] = (uint8_t)((uint64_t)nleaves >> (8 * q));
    memcpy(buf + 5, root, 32);
    blake3_hash(buf, 37, out);
}

/* The levels of the Merkle tree: level 0 = leaves; an unpaired node moves up unchanged. */
static uint8_t (*bind_levels(const nh_bsum *b, int *nlev, int64_t **widths))[32] {
    int64_t w = b->nleaves, total = 0;
    int L = 0;
    for (int64_t x = w;; x = (x + 1) / 2) {
        total += x;
        L++;
        if (x <= 1) break;
    }
    uint8_t(*h)[32] = xmalloc_raw(32 * (size_t)total);
    int64_t *ws = xmalloc_raw(sizeof(int64_t) * L);
#ifdef NB_PARALLEL_STEP
    // Independent leaves with disjoint destinations. Join before building the ordered levels.
#pragma omp parallel for schedule(static) num_threads(12) if(w >= 1024)
#endif
    for (int64_t c = 0; c < w; c++) bind_leaf(b, c, h[c]);
    int64_t base = 0, x = w;
    for (int l = 0; l < L; l++) {
        ws[l] = x;
        if (l == L - 1) break;
        int64_t nx = (x + 1) / 2;
        for (int64_t q = 0; q < nx; q++) {
            if (2 * q + 1 < x)
                bind_node(h[base + 2 * q], h[base + 2 * q + 1], h[base + x + q]);
            else
                memcpy(h[base + x + q], h[base + 2 * q], 32);
        }
        base += x;
        x = nx;
    }
    *nlev = L;
    *widths = ws;
    return h;
}

void nh_bind_root(const nh_bsum *b, uint8_t out[32]) {
    if (!b || b->nleaves == 0) {
        memset(out, 0, 32);
        return;
    }
    int L;
    int64_t *ws;
    uint8_t(*h)[32] = bind_levels(b, &L, &ws);
    int64_t base = 0;
    for (int l = 0; l < L - 1; l++) base += ws[l];
    bind_top(b->nleaves, h[base], out);
    free(h);
    free(ws);
}

size_t nh_bind_proof(const nh_bsum *b, int64_t c, uint8_t *out) {
    int L;
    int64_t *ws;
    uint8_t(*h)[32] = bind_levels(b, &L, &ws);
    size_t len = 4 + NH_BIND_CHUNK * 4 + 1;
    int nsib = 0;
    int64_t base = 0, pidx = c;
    uint8_t sib[64][32];
    for (int l = 0; l < L - 1; l++) {
        int64_t w = ws[l];
        if (pidx & 1)
            memcpy(sib[nsib++], h[base + pidx - 1], 32);
        else if (pidx + 1 < w)
            memcpy(sib[nsib++], h[base + pidx + 1], 32);
        base += w;
        pidx /= 2;
    }
    len += 32 * (size_t)nsib;
    if (out) {
        for (int q = 0; q < 4; q++) out[q] = (uint8_t)((uint64_t)c >> (8 * q));
        nh_bsum_cbytes(b, c, out + 4);
        out[4 + NH_BIND_CHUNK * 4] = (uint8_t)nsib;
        memcpy(out + 5 + NH_BIND_CHUNK * 4, sib, 32 * (size_t)nsib);
    }
    free(h);
    free(ws);
    return len;
}

int nh_bind_verify(const uint8_t *proof, size_t len, int64_t nleaves, const uint8_t root[32]) {
    const size_t head = 4 + NH_BIND_CHUNK * 4 + 1;
    if (len < head) return 0;
    int64_t c = (int64_t)((uint32_t)proof[0] | ((uint32_t)proof[1] << 8) | ((uint32_t)proof[2] << 16) |
                          ((uint32_t)proof[3] << 24));
    int nsib = proof[head - 1];
    if (c >= nleaves || len != head + 32 * (size_t)nsib) return 0;
    uint8_t buf[5 + NH_BIND_CHUNK * 4], h[32];
    buf[0] = 0x05;
    memcpy(buf + 1, proof, 4 + NH_BIND_CHUNK * 4);
    blake3_hash(buf, sizeof buf, h);
    int64_t pidx = c, w = nleaves;
    int used = 0;
    while (w > 1) {
        if (pidx & 1) {
            if (used >= nsib) return 0;
            bind_node(proof + head + 32 * used++, h, h);
        } else if (pidx + 1 < w) {
            if (used >= nsib) return 0;
            bind_node(h, proof + head + 32 * used++, h);
        }
        pidx /= 2;
        w = (w + 1) / 2;
    }
    if (used != nsib) return 0;
    uint8_t top[32];
    bind_top(nleaves, h, top);
    return !memcmp(top, root, 32);
}

/* pos(seed, i, n) = floordiv(LE32(seed[4i .. 4i + 4]) * n, 2^32). */
static int64_t bind_pos(const uint8_t seed[32], int i, int64_t n) {
    uint64_t v = (uint64_t)seed[4 * i] | ((uint64_t)seed[4 * i + 1] << 8) | ((uint64_t)seed[4 * i + 2] << 16) |
                 ((uint64_t)seed[4 * i + 3] << 24);
    return (int64_t)((v * (uint64_t)n) >> 32);
}

/* ---------------------------------------------------------------- unit interface */
void nh_u_csum(int R, int N, int K, int cz, const int16_t *A, const int32_t *eA, const uint8_t *lA, const int16_t *Bt,
               const int32_t *eB, const uint8_t *lB, int64_t QA, int64_t QB, int64_t *Cv, int32_t *Ce) {
    csum(R, N, K, cz, A, eA, lA, Bt, eB, lB, QA, QB, Cv, Ce);
}
int nh_u_req(const int64_t *v, const int32_t *e, int n, int64_t Q, int64_t *q, int32_t *E) {
    return req_(v, 1, e, 1, n, Q, q, 1, E);
}
int64_t nh_u_gfin(const int64_t *v, const int32_t *e, int n, int gexp, int64_t gclip) {
    i64 F = 0;
    for (int j = 0; j < n; j++) F += sat_shift(v[j], -(e[j] + gexp + NH_GF), NH_GLIM);
    return clip(rshift_(F, NH_GF), -gclip, gclip);
}
void nh_u_delta(int n, const int64_t *P, const int64_t *dPv, const int32_t *ev8, const uint8_t *lv8, int do_live,
                int32_t Edo, int64_t *Dv, int32_t *De) {
    int32_t Ev;
    delta_row(n, P, dPv, ev8, lv8, do_live, Edo, Dv, De, &Ev);
}
int64_t nh_u_iexp(int64_t x) { return iexp_(x); }
int64_t nh_u_loss(int V, const int64_t *x, int y, int masked_in, int64_t *s, int64_t *m, int64_t *Z) {
    return loss_row(V, x, y, masked_in, s, NULL, NULL, m, Z);
}
int64_t nh_u_term(int64_t v, int32_t e, int keep, int E_H) {
    if (!keep || !v) return 0;
    return sat_shift(v * 16913, E_H - (e - 14), NH_RTERM);
}
