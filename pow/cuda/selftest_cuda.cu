/* Start-up self-test of the NeuralHash device path. The pinned vector files (R.txt, R_s1.txt, R_s2.txt, R_trace.txt,
 * R_bind.txt and, in NBG_S6 builds, S6.txt and S6_bind.txt) are regenerated with the reference's own vector generator
 * (pow/tests/gen_neuralhash_vectors.c, compiled unmodified into this library with its attempts, GEXP calibration,
 * profile loading, output and exit routed to the hooks below), so every scenario, step, bound sum, Merkle proof and
 * key search is the generator's, and every attempt and calibration runs on the device. The texts are compared byte
 * for byte with the copies in selftest_data.h. The batched path is checked against single attempts.
 *
 * Two fields are generator checks, not attempt outputs: "dsrow ok" (the exact dS row-sum check) and the superseded
 * delta rule counted in "check E olddelta fails". For those the hook takes the C reference's diagnostics of the same
 * attempt (variants R and trace); every other byte, including rmax, r0, the binding positions, W and the bound ticket, is
 * the device's. */
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mutex>
#include <string>

#ifdef __cplusplus
extern "C" {
#endif
#include "../ref/blake3_min.h"
#include "../ref/chacha8.h"
#ifdef __cplusplus
}
#endif
#include "nbg_vectors.h"
#include "neuralhash_cuda.h"
#include "selftest_data.h"

static void bhash_str(const char *s, uint8_t out[32]) { blake3_hash((const uint8_t *)s, strlen(s), out); }

void nbg_test_key(const char *X, uint32_t s, uint32_t k, uint8_t out[32]) {
    uint8_t buf[64];
    size_t n = 8;
    memcpy(buf, "nb-test-", 8);
    memcpy(buf + n, X, strlen(X));
    n += strlen(X);
    for (int i = 0; i < 4; i++) buf[n++] = (uint8_t)(s >> (8 * i));
    for (int i = 0; i < 4; i++) buf[n++] = (uint8_t)(k >> (8 * i));
    blake3_hash(buf, n, out);
}

void nbg_make_dataset(const char *tag, int N, int T, int V, int masks, nh_dataset *ds) {
    const int mb = (T + 1 + 7) / 8;
    uint16_t *tok = (uint16_t *)calloc((size_t)N * (T + 1), sizeof(uint16_t));
    uint8_t *mask = (uint8_t *)calloc((size_t)N * mb, 1);
    uint8_t k[32];
    bhash_str(tag, k);
    size_t nb = (size_t)2 * N * (T + 1);
    uint8_t *ks = (uint8_t *)malloc(nb);
    chacha8_stream(k, ks, nb);
    for (int r = 0; r < N; r++)
        for (int i = 0; i <= T; i++) {
            size_t o = 2 * ((size_t)r * (T + 1) + i);
            tok[(size_t)r * (T + 1) + i] = (uint16_t)((ks[o] | (ks[o + 1] << 8)) % V);
            int bit = 1;
            if (masks && r == 3) bit = (i % 2) == 1;
            if (masks && r == 5) bit = 0;
            if (bit) mask[(size_t)r * mb + i / 8] |= (uint8_t)(1u << (i % 8));
        }
    free(ks);
    ds->N = N;
    ds->T = T;
    ds->tok = tok;
    ds->mask = mask;
}
void nbg_test_dataset(const nh_profile *p, int N, nh_dataset *ds) { nbg_make_dataset("nb-test-dataset", N, p->T, p->V, 1, ds); }

static void free_ds(nh_dataset *d) {
    free((void *)d->tok);
    free((void *)d->mask);
}

int nbg_compare_results(const nh_profile *p, const nh_result *a, const nh_result *b, char *err, size_t errlen) {
    if (a->j != b->j || a->lane != b->lane) {
        snprintf(err, errlen, "j/lane differ (%u/%d vs %u/%d)", a->j, a->lane, b->j, b->lane);
        return 1;
    }
    if (a->hmax != b->hmax || a->rsat != b->rsat) {
        snprintf(err, errlen, "hmax/rsat differ (%lld/%lld vs %lld/%lld)", (long long)a->hmax, (long long)a->rsat,
                 (long long)b->hmax, (long long)b->rsat);
        return 1;
    }
    for (int ti = 0; ti < p->ntensors; ti++) {
        if (!a->g[ti] || !b->g[ti]) continue;
        size_t n = (size_t)p->t[ti].K * p->t[ti].N;
        for (size_t i = 0; i < n; i++)
            if (a->g[ti][i] != b->g[ti][i]) {
                snprintf(err, errlen, "gradient %s[%zu]: %d vs %d", p->t[ti].name, i, a->g[ti][i], b->g[ti][i]);
                return 1;
            }
    }
    if (memcmp(a->digest, b->digest, 32) || memcmp(a->ticket, b->ticket, 32)) {
        snprintf(err, errlen, "digest/ticket differ");
        return 1;
    }
    return 0;
}

void nbg_first_diff(const char *a, const char *b, char *err, size_t errlen) {
    int ln = 1;
    while (*a && *b) {
        size_t na = strcspn(a, "\n"), nb = strcspn(b, "\n");
        if (na != nb || memcmp(a, b, na)) {
            snprintf(err, errlen, "line %d differs:\n  device: %.*s\n  pinned: %.*s", ln, (int)(na > 200 ? 200 : na), a,
                     (int)(nb > 200 ? 200 : nb), b);
            return;
        }
        a += na + (a[na] == '\n');
        b += nb + (b[nb] == '\n');
        ln++;
    }
    snprintf(err, errlen, "texts differ in length at line %d", ln);
}

/* ------------------------------------------------------------------ the generator's hooks */
extern "C" int nbg_gen_main(int argc, char **argv);

static std::mutex g_gen_mu; /* the generator keeps file-scope state: one run at a time */
static struct {
    int device, kernel, diag;
    nbg_ctx *c;
    const nh_profile *cp;
    std::string out;
    jmp_buf jb;
    char err[600];
    const char *s6prof; /* text of the S6 profile (embedded or read from a file), or NULL */
} G;

static void gen_fail(const char *msg) {
    if (!G.err[0]) snprintf(G.err, sizeof G.err, "%s", msg);
    longjmp(G.jb, 1);
}

extern "C" int nbg_gen_fprintf(FILE *f, const char *fmt, ...) {
    if (f != stdout) return 0; /* the generator's diagnostics on stderr are not part of a file */
    char tmp[4096];
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (k < 0 || k >= (int)sizeof tmp) gen_fail("generator line too long");
    G.out.append(tmp, (size_t)k);
    return k;
}
extern "C" int nbg_gen_fflush(FILE *f) {
    (void)f;
    return 0;
}
extern "C" void nbg_gen_exit(int code) {
    char m[64];
    snprintf(m, sizeof m, "the generator stopped (exit %d): a check failed", code);
    gen_fail(m);
    abort(); /* not reached */
}
extern "C" int nbg_gen_profile_load(nh_profile *p, const char *path) {
    const char *txt = NULL;
    if (!strcmp(path, "R")) txt = NBG_PROFILE_R;
    if (!strcmp(path, "R_stack4")) txt = NBG_PROFILE_R_STACK4;
    if (!strcmp(path, "R_lanes2")) txt = NBG_PROFILE_R_LANES2;
    if (!strcmp(path, "S6") || !strcmp(path, "P6")) txt = G.s6prof; /* the full-size profile of this run */
    if (txt) return nh_profile_parse(p, txt);
    return nh_profile_load(p, path);
}

static nbg_ctx *gen_ctx(const nh_profile *p) {
    if (G.c && G.cp == p) return G.c;
    nbg_destroy(G.c);
    G.c = nbg_create(p, G.device);
    G.cp = p;
    if (!G.c || (G.kernel != NBG_KERNEL_AUTO && nbg_set_kernel(G.c, G.kernel) < 0)) gen_fail("cannot create a device context");
    return G.c;
}

/* The generator's nh_attempt_ex: the same inputs and outputs, computed on the device. */
extern "C" int nbg_gen_attempt_ex(const nh_state *s, const nh_dataset *ds, const uint8_t key[32], int lane,
                                  const nh_opts *o, nh_result *r) {
    const nh_profile *p = s->p;
    nbg_ctx *c = gen_ctx(p);
    nbg_bind b = {o->bind_level, o->bsum};
    if (nbg_upload_dataset(c, ds) || nbg_upload_state(c, s) || nbg_upload_bind(c, &b)) gen_fail("device upload failed");
    if (o->trace) nbg_set_trace(c, o->trace, o->trace_ctx);
    size_t ne = 0;
    for (int ti = 0; ti < p->ntensors; ti++) ne += (size_t)p->t[ti].K * p->t[ti].N;
    unsigned flags = (o->check ? NBG_CHECK : 0u) | ((ne > ((size_t)1 << 24) || o->gexp_out) ? NBG_NO_GRADS : 0u);
    if (nbg_attempt(c, key, lane, o->force_j, o->gclip, r, o->gexp_out, flags)) gen_fail("device attempt failed");
    if (o->check && G.diag && !o->gexp_out) { /* generator-only diagnostics of the same attempt, from the reference */
        nh_result rr;
        nh_opts od = *o;
        od.trace = NULL; /* the trace is the device's */
        nh_attempt_ex(s, ds, key, lane, &od, &rr);
        r->dsrow_ok = rr.dsrow_ok;
        r->olddelta_fails = rr.olddelta_fails;
        nh_result_free(&rr);
    }
    return 0;
}
extern "C" int nbg_gen_attempt(const nh_state *s, const nh_dataset *ds, const uint8_t key[32], int lane, int64_t gclip,
                               nh_result *r) {
    nh_opts o;
    nh_opts_default(&o, s->p);
    o.gclip = gclip;
    return nbg_gen_attempt_ex(s, ds, key, lane, &o, r);
}
/* The generator's nh_calibrate: the GEXP calibration on the device. */
extern "C" void nbg_gen_calibrate(nh_state *s, const nh_dataset *ds) {
    uint8_t ck[32];
    bhash_str("nb-gexp-calibration", ck);
    nh_opts o;
    nh_opts_default(&o, s->p);
    o.force_j = 0;
    int *g = (int *)calloc((size_t)s->p->ntensors, sizeof(int));
    o.gexp_out = g;
    nh_result r;
    nbg_gen_attempt_ex(s, ds, ck, 0, &o, &r);
    nh_result_free(&r);
    memcpy(s->gexp, g, sizeof(int) * (size_t)s->p->ntensors);
    free(g);
}

/* The running sum of a context (NBG_SUM_ADD, nbg_sum_*) after the three attempts `keys` on lane 0, against the C
 * reference's clipped gradients of the same attempts on state `s` bound to `bs` at level 2, summed in 64 bits: count,
 * hmax, the touched tensors and every entry. The context's model holds `s`, `ds` and the binding. 0 when they agree. */
static int check_running_sum(const nh_profile *p, const nh_state *s, const nh_dataset *ds, const nh_bsum *bs, nbg_ctx *c,
                             uint8_t keys[3][32], char *err, size_t errlen) {
    nh_opts o;
    nh_opts_default(&o, p);
    o.gclip = NH_GCLIP;
    o.bind_level = 2;
    o.bsum = bs;
    nh_result rr[3];
    int64_t hmax = 0;
    for (int k = 0; k < 3; k++) {
        nh_attempt_ex(s, ds, keys[k], 0, &o, &rr[k]);
        if (rr[k].hmax > hmax) hmax = rr[k].hmax;
    }
    const int nt = p->ntensors;
    int64_t **out = (int64_t **)calloc((size_t)nt, sizeof(int64_t *));
    uint8_t *touched = (uint8_t *)calloc((size_t)nt, 1);
    for (int ti = 0; ti < nt; ti++) out[ti] = (int64_t *)calloc((size_t)p->t[ti].K * p->t[ti].N, sizeof(int64_t));
    int rc = 0;
    nh_result rb[3];
    if (nbg_sum_reset(c) ||
        nbg_attempt_batch(c, 3, (const uint8_t(*)[32])keys, 0, NH_GCLIP, rb, NBG_NO_GRADS | NBG_NO_MASK_HASH | NBG_SUM_ADD)) {
        snprintf(err, errlen, "running sum: the summed batch failed");
        rc = 1;
    }
    int64_t hm = -1;
    int re = 0;
    if (!rc) {
        const int64_t n = nbg_sum_read(c, out, touched, &hm, &re);
        if (n != 3 || hm != hmax || re != s->res_e) {
            snprintf(err, errlen, "running sum: count %lld (want 3), hmax %lld (want %lld), res_e %d (want %d)",
                     (long long)n, (long long)hm, (long long)hmax, re, s->res_e);
            rc = 1;
        }
    }
    for (int ti = 0; ti < nt && !rc; ti++) {
        const int any = rr[0].g[ti] != NULL || rr[1].g[ti] != NULL || rr[2].g[ti] != NULL;
        if ((touched[ti] != 0) != any) {
            snprintf(err, errlen, "running sum: tensor %s touched %d, want %d", p->t[ti].name, touched[ti], any);
            rc = 1;
            break;
        }
        if (!any) continue;
        const size_t n = (size_t)p->t[ti].K * p->t[ti].N;
        for (size_t i = 0; i < n; i++) {
            int64_t want = 0;
            for (int k = 0; k < 3; k++)
                if (rr[k].g[ti]) want += rr[k].g[ti][i];
            if (out[ti][i] != want) {
                snprintf(err, errlen, "running sum: tensor %s entry %zu is %lld, want %lld", p->t[ti].name, i,
                         (long long)out[ti][i], (long long)want);
                rc = 1;
                break;
            }
        }
    }
    /* a resident round sum (the node rules): it survives a lane-file upload, and the reconciliation's subtraction
     * (NBG_SUM_SUB) of attempt 1 leaves exactly the sum of attempts 0 and 2 */
    if (!rc && (nbg_upload_dataset(c, ds) ||
                nbg_attempt_batch(c, 1, (const uint8_t(*)[32])(keys + 1), 0, NH_GCLIP, rb,
                                  NBG_NO_GRADS | NBG_NO_MASK_HASH | NBG_SUM_SUB))) {
        snprintf(err, errlen, "running sum: the subtraction after a lane-file upload was refused");
        rc = 1;
    }
    if (!rc) {
        const int64_t n = nbg_sum_read(c, out, touched, &hm, &re);
        if (n != 2) {
            snprintf(err, errlen, "running sum after a subtraction: count %lld (want 2)", (long long)n);
            rc = 1;
        }
    }
    for (int ti = 0; ti < nt && !rc; ti++) {
        if (!touched[ti]) continue;
        const size_t n = (size_t)p->t[ti].K * p->t[ti].N;
        for (size_t i = 0; i < n; i++) {
            int64_t want = 0;
            for (int k = 0; k < 3; k += 2)
                if (rr[k].g[ti]) want += rr[k].g[ti][i];
            if (out[ti][i] != want) {
                snprintf(err, errlen, "running sum after a subtraction: tensor %s entry %zu is %lld, want %lld",
                         p->t[ti].name, i, (long long)out[ti][i], (long long)want);
                rc = 1;
                break;
            }
        }
    }
    for (int ti = 0; ti < nt; ti++) free(out[ti]);
    free(out);
    free(touched);
    for (int k = 0; k < 3; k++) nh_result_free(&rr[k]);
    nbg_sum_reset(c);
    return rc;
}

/* The text of one vector file with every attempt on the device: variant R, R_s1, R_s2, trace, R_bind, S6, S6_bind, P6
 * or P6_bind (the full-size variants need s6_profile, the text of profile_S6.txt or, for P6 and P6_bind, of testnet's
 * profile_P6.txt). NULL on failure (message in err). */
char *nbg_gen_vectors(const char *variant, const char *s6_profile, int device, int kernel, char *err, size_t errlen) {
    std::lock_guard<std::mutex> lk(g_gen_mu);
    G.device = device;
    G.kernel = kernel;
    G.diag = !strcmp(variant, "R") || !strcmp(variant, "trace"); /* the generator counts olddelta in both */
    G.c = NULL;
    G.cp = NULL;
    G.out.clear();
    G.err[0] = 0;
    G.s6prof = s6_profile;
    char a0[] = "gen", a1[16], pr[] = "R", ps[] = "R_stack4", pl[] = "R_lanes2", p6[] = "S6", pp6[] = "P6";
    snprintf(a1, sizeof a1, "%s", variant);
    char *argv5[] = {a0, a1, pr, ps, pl, NULL};
    char *argvb[] = {a0, a1, pr, ps, NULL};
    char *argv6[] = {a0, a1, p6, NULL};
    char *argvp6[] = {a0, a1, pp6, NULL};
    int rc = 1;
    if (!setjmp(G.jb)) {
        if (!strcmp(variant, "R_bind"))
            rc = nbg_gen_main(4, argvb);
        else if (!strcmp(variant, "S6") || !strcmp(variant, "S6_bind"))
            rc = s6_profile ? nbg_gen_main(3, argv6) : 2;
        else if (!strcmp(variant, "P6") || !strcmp(variant, "P6_bind"))
            rc = s6_profile ? nbg_gen_main(3, argvp6) : 2;
        else
            rc = nbg_gen_main(5, argv5);
        if (rc && !G.err[0]) snprintf(G.err, sizeof G.err, "the generator returned %d", rc);
    }
    nbg_destroy(G.c);
    G.c = NULL;
    if (G.err[0]) {
        snprintf(err, errlen, "%s", G.err);
        return NULL;
    }
    return strdup(G.out.c_str());
}

/* ------------------------------------------------------------------ the start-up self-test */
static int check_file(const char *name, const char *s6prof, const char *pinned, int device, int kernel, char *err,
                      size_t errlen) {
    char e[600];
    char *txt = nbg_gen_vectors(name, s6prof, device, kernel, e, sizeof e);
    if (!txt) {
        snprintf(err, errlen, "%s: %s", name, e);
        return 1;
    }
    int bad = strcmp(txt, pinned) != 0;
    if (bad) {
        char d[700];
        nbg_first_diff(txt, pinned, d, sizeof d);
        snprintf(err, errlen, "%s: %s", name, d);
    }
    free(txt);
    return bad;
}

extern "C" int nbg_selftest_kernel(int device, int kernel, char *err, size_t errlen) {
    const char *names[5] = {"R", "R_s1", "R_s2", "trace", "R_bind"};
    const char *pinned[5] = {NBG_VECTORS_R, NBG_VECTORS_R_S1, NBG_VECTORS_R_S2, NBG_VECTORS_TRACE, NBG_VECTORS_R_BIND};
    for (int v = 0; v < 5; v++)
        if (check_file(names[v], NULL, pinned[v], device, kernel, err, errlen)) return 1;
    /* the batched path: 3 attempts per launch (with level-2 binding) equal the same attempts one by one */
    {
        nh_profile *pr = (nh_profile *)calloc(1, sizeof(nh_profile));
        if (nh_profile_parse(pr, NBG_PROFILE_R)) {
            snprintf(err, errlen, "embedded profile R does not parse");
            free(pr);
            return 1;
        }
        nh_state a;
        nh_state_alloc(&a, pr);
        uint8_t gid[32];
        bhash_str("nb-test-genesis", gid);
        nh_state_init(&a, gid);
        nh_dataset ds;
        nbg_test_dataset(pr, 16, &ds);
        int64_t ne = nh_bind_nchunks(pr) * NH_BIND_CHUNK;
        int32_t *e = (int32_t *)malloc(sizeof(int32_t) * (size_t)ne);
        for (int64_t i = 0; i < ne; i++) e[i] = (int32_t)((uint32_t)i * 2654435761u) >> 9;
        nh_bsum bs;
        nh_bsum_from_entries(&bs, pr, e, NULL);
        free(e);
        nbg_bind bind = {2, &bs};
        int rc = 0;
        nbg_model *m = nbg_model_create(pr, device);
        nbg_ctx *c = m ? nbg_create_shared_batch(m, 3) : NULL;
        if (!c || (kernel != NBG_KERNEL_AUTO && nbg_set_kernel(c, kernel) < 0) || nbg_model_upload_dataset(m, &ds) ||
            nbg_model_upload_state(m, &a) || nbg_model_upload_bind(m, &bind)) {
            snprintf(err, errlen, "cannot set up a batched context");
            rc = 1;
        } else {
            uint8_t keys[3][32];
            for (int k = 0; k < 3; k++) nbg_test_key("batch", 0, (uint32_t)k, keys[k]);
            nh_result rb[3], r1;
            if (nbg_attempt_batch(c, 3, (const uint8_t(*)[32])keys, 0, NH_GCLIP, rb, NBG_NO_GRADS)) {
                snprintf(err, errlen, "batched attempt failed");
                rc = 1;
            }
            for (int k = 0; k < 3 && !rc; k++) {
                if (nbg_attempt(c, keys[k], 0, -1, NH_GCLIP, &r1, NULL, NBG_NO_GRADS) || memcmp(r1.digest, rb[k].digest, 32) ||
                    memcmp(r1.ticket, rb[k].ticket, 32) || memcmp(r1.mask_hash, rb[k].mask_hash, 32) ||
                    memcmp(r1.r0, rb[k].r0, 32) || r1.hmax != rb[k].hmax) {
                    snprintf(err, errlen, "batched attempt %d differs from the single attempt", k);
                    rc = 1;
                }
            }
            /* the running sum (NBG_SUM_ADD), the path a validating node's replay sums a share list with: the device's
             * sum of the three attempts against the reference's clipped gradients of the same attempts (bound at level
             * 2) summed in 64 bits, with the count, hmax and the touched tensors */
            if (!rc) rc = check_running_sum(pr, &a, &ds, &bs, c, keys, err, errlen);
        }
        nbg_destroy(c);
        nbg_model_destroy(m);
        nh_bsum_free(&bs);
        free_ds(&ds);
        nh_state_free(&a);
        nh_profile_free(pr);
        free(pr);
        if (rc) return 1;
    }
#ifdef NBG_SELFTEST_S6
    /* NBG_SKIP_S6 is honoured only in test and dev builds (NBG_ALLOW_SKIP_S6); a release build always checks
     * the full-size vectors (every kernel path self-tests against the reference) */
#ifdef NBG_ALLOW_SKIP_S6
    if (!getenv("NBG_SKIP_S6"))
#endif
    {
        if (check_file("S6", NBG_PROFILE_S6, NBG_VECTORS_S6, device, kernel, err, errlen)) return 1;
        if (check_file("S6_bind", NBG_PROFILE_S6, NBG_VECTORS_S6_BIND, device, kernel, err, errlen)) return 1;
        /* testnet's profile P6 (width 512, 8 heads) */
        if (check_file("P6", NBG_PROFILE_P6, NBG_VECTORS_P6, device, kernel, err, errlen)) return 1;
        if (check_file("P6_bind", NBG_PROFILE_P6, NBG_VECTORS_P6_BIND, device, kernel, err, errlen)) return 1;
    }
#endif
    return 0;
}

extern "C" int nbg_selftest(int device, char *err, size_t errlen) {
    int cc = nbg_device_cc(device);
#ifdef __CUDACC__
    if (cc < 61) {
        snprintf(err, errlen, "device %d: compute capability %d.%d is below 6.1", device, cc / 10, cc % 10);
        return 1;
    }
    int paths[2] = {NBG_KERNEL_DP4A, NBG_KERNEL_TC}, np = cc >= 75 ? 2 : 1;
#else
    (void)cc;
    int paths[2] = {NBG_KERNEL_DP4A, NBG_KERNEL_TC}, np = 2;
#endif
    for (int i = 0; i < np; i++) {
        char e[900];
        if (nbg_selftest_kernel(device, paths[i], e, sizeof e)) {
            snprintf(err, errlen, "%s path: %s", paths[i] == NBG_KERNEL_TC ? "tensor-core" : "dp4a", e);
            return 1;
        }
    }
    return 0;
}
