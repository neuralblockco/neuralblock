/* Test harness of the NeuralHash v1.1 device path (pow/cuda). Kernel path: NBG_KERNEL=tc|dp4a (both run in the host
 * build: tc emulates ldmatrix and mma.sync fragment by fragment). Emulation threads: NBG_EMU_THREADS=n.
 *
 *   test_cuda selftest                     the start-up self-test of device 0, every kernel path
 *   test_cuda devices                      the start-up self-test of every device, as a multi-GPU miner runs it
 *   test_cuda vectors [R|R_s1|R_s2|trace|R_bind|S6|S6_bind|P6|P6_bind|all] [--s6 profile_S6.txt]
 *                     [--p6 profile_P6.txt] [--vec DIR]
 *                                          regenerate pinned vector files with the reference's generator and device
 *                                          attempts; compare byte for byte (first differing line on failure)
 *   test_cuda case <profile> [--keys n] [--lanes]
 *                                          device vs C reference, every gradient entry, random keys on the test data
 *   test_cuda batch <profile> <n>          a batch of n attempts vs the same attempts one by one
 *   test_cuda bench <profile> [attempts] [batch]
 *                                          ms per attempt with a per-phase breakdown (timing on), then without
 *   test_cuda throughput <profile> <seconds> <batch> <workers>...
 *                                          attempts per second with W workers of batch B on device 0
 *   test_cuda mem <profile>...             device memory per profile (model, workspace per batch size)
 *   test_cuda gemmbench [iters] [peak] [shape]
 *                                          the GEMM engine alone in every benchmark configuration (tile, stages, CTAs
 *                                          per SM, aligned or plain int32) on the S6 head shape (1024 x 64128 x 1024,
 *                                          one chunk) and 1024^3 with one chunk, 64-entry and 128-entry chunks; prints
 *                                          ms, TOPS and % of peak (default 242.5, the L4); exact variants must agree
 *   test_cuda attnbench <profile> [batch] [group]...
 *                                          the attention backward with P recomputed (0) and stored for each group of
 *                                          attempts (default 0 1 2 4 8): ms per attempt; all digests must agree
 *   test_cuda attnstats <profile> [attempts]
 *                                          how often the short forms of dS and delta fall back to the exact ones, per
 *                                          element, warp and tile (builds with NBG_ATTN_STATS: the host builds, or CUDA
 *                                          with NBG_ATTN_STATS=1)
 *   test_cuda units                        the csum shapes of units.txt through the GEMM engine (both kernel paths)
 *                                          and the device scalar helpers (req, gfin, iexp, term, shifts) against the
 *                                          reference's unit interface, on the units' edge cases and random inputs */
#include <limits.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
#include "nbg_vectors.h"
#include "neuralhash_cuda.h"
#include "nh_scalar.h"
#include "selftest_data.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int env_kernel(void) {
    const char *e = getenv("NBG_KERNEL");
    if (e && !strcmp(e, "tc")) return NBG_KERNEL_TC;
    if (e && !strcmp(e, "dp4a")) return NBG_KERNEL_DP4A;
    return NBG_KERNEL_AUTO;
}
static const char *kname(int k) { return k == NBG_KERNEL_TC ? "tc" : (k == NBG_KERNEL_DP4A ? "dp4a" : "auto"); }

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = (char *)malloc((size_t)n + 1);
    size_t got = fread(s, 1, (size_t)n, f);
    fclose(f);
    s[got] = 0;
    return s;
}

/* vectors [R|R_s1|R_s2|trace|R_bind|S6|S6_bind|P6|P6_bind|all] [--s6 profile_S6.txt --p6 profile_P6.txt --vec DIR]:
 * regenerate with the device. The S6 and P6 files need their profile (embedded in NBG_S6 builds, or --s6 / --p6) and
 * the pinned files (embedded, or --vec DIR). */
static int cmd_vectors(int argc, char **argv) {
    const char *which = argc > 2 && argv[2][0] != '-' ? argv[2] : "all";
    char *s6p = NULL, *p6p = NULL, *dir = NULL;
    for (int i = 2; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--s6")) s6p = read_file(argv[++i]);
        else if (!strcmp(argv[i], "--p6")) p6p = read_file(argv[++i]);
        else if (!strcmp(argv[i], "--vec")) dir = argv[++i];
    }
    const char *names[9] = {"R", "R_s1", "R_s2", "trace", "R_bind", "S6", "S6_bind", "P6", "P6_bind"};
    const char *files[9] = {"R.txt", "R_s1.txt", "R_s2.txt", "R_trace.txt", "R_bind.txt", "S6.txt", "S6_bind.txt",
                            "P6.txt", "P6_bind.txt"};
    const char *emb[9] = {NBG_VECTORS_R, NBG_VECTORS_R_S1, NBG_VECTORS_R_S2, NBG_VECTORS_TRACE, NBG_VECTORS_R_BIND,
                          NULL, NULL, NULL, NULL};
#ifdef NBG_SELFTEST_S6
    if (!s6p) s6p = strdup(NBG_PROFILE_S6);
    if (!p6p) p6p = strdup(NBG_PROFILE_P6);
    emb[5] = NBG_VECTORS_S6;
    emb[6] = NBG_VECTORS_S6_BIND;
    emb[7] = NBG_VECTORS_P6;
    emb[8] = NBG_VECTORS_P6_BIND;
#endif
    int fails = 0, kernel = env_kernel(), ran = 0;
    for (int v = 0; v < 9; v++) {
        int all = !strcmp(which, "all");
        const char *prof = v >= 7 ? p6p : s6p; /* the full-size profile of variant v (unused below 5) */
        if (!all && strcmp(which, names[v])) continue;
        if (all && v >= 5 && !prof) continue; /* "all" covers S6 and P6 only when their profiles are available */
        char *pinned = NULL;
        if (dir) {
            char path[1024];
            snprintf(path, sizeof path, "%s/%s", dir, files[v]);
            pinned = read_file(path);
        } else if (emb[v]) {
            pinned = strdup(emb[v]);
        }
        if (!pinned) {
            printf("FAIL %s: no pinned file (use --vec DIR)\n", names[v]);
            fails++;
            continue;
        }
        ran++;
        char err[1000];
        double t0 = now_s();
        char *txt = nbg_gen_vectors(names[v], prof, 0, kernel, err, sizeof err);
        double t1 = now_s();
        if (!txt) {
            printf("FAIL %s (%s): %s\n", names[v], kname(kernel), err);
            fails++;
        } else if (strcmp(txt, pinned)) {
            nbg_first_diff(txt, pinned, err, sizeof err);
            printf("FAIL %s (%s): %s\n", names[v], kname(kernel), err);
            char path[64];
            snprintf(path, sizeof path, "device_%s.txt", names[v]);
            FILE *f = fopen(path, "w");
            if (f) {
                fputs(txt, f);
                fclose(f);
                printf("  device output written to %s\n", path);
            }
            fails++;
        } else {
            printf("PASS %s (%s path): byte-identical to the pinned file (%.1f s)\n", names[v], kname(kernel), t1 - t0);
        }
        free(txt);
        free(pinned);
    }
    if (!ran) fails++;
    return fails ? 1 : 0;
}

static int cmd_case(int argc, char **argv) {
    nh_profile *p = (nh_profile *)calloc(1, sizeof(nh_profile));
    if (nh_profile_load(p, argv[2])) {
        fprintf(stderr, "cannot read %s\n", argv[2]);
        return 2;
    }
    int keys = 2, lanes = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--keys")) keys = atoi(argv[++i]);
        if (!strcmp(argv[i], "--lanes")) lanes = 1;
    }
    nh_state s;
    nh_state_alloc(&s, p);
    uint8_t gid[32];
    blake3_hash((const uint8_t *)"nb-test-genesis", 15, gid);
    nh_state_init(&s, gid);
    nh_dataset ds;
    nbg_test_dataset(p, 8, &ds);
    nh_calibrate(&s, &ds);
    nbg_ctx *c = nbg_create(p, 0);
    if (!c || (env_kernel() && nbg_set_kernel(c, env_kernel()) < 0) || nbg_upload_dataset(c, &ds) ||
        nbg_upload_state(c, &s)) {
        fprintf(stderr, "cannot create the device context\n");
        return 2;
    }
    int fails = 0;
    for (int k = 0; k < keys; k++) {
        int lane = lanes ? k % p->lanes : 0;
        uint8_t key[32];
        nbg_test_key("case", 0, (uint32_t)k, key);
        nh_result r, rr;
        double t0 = now_s();
        if (nbg_attempt(c, key, lane, -1, p->gclip, &r, NULL, 0)) {
            printf("FAIL key %d: device error\n", k);
            fails++;
            continue;
        }
        double t1 = now_s();
        nh_attempt(&s, &ds, key, lane, p->gclip, &rr);
        double t2 = now_s();
        char err[400];
        int bad = nbg_compare_results(p, &rr, &r, err, sizeof err) || memcmp(rr.mask_hash, r.mask_hash, 32);
        printf("%s %s key %d lane %d j %u: %s (device %.2f s, reference %.2f s)\n", bad ? "FAIL" : "PASS", p->name, k,
               lane, r.j, bad ? err : "every gradient entry, digest and ticket equal", t1 - t0, t2 - t1);
        fails += bad;
        nh_result_free(&r);
        nh_result_free(&rr);
    }
    nbg_destroy(c);
    return fails ? 1 : 0;
}

static int cmd_batch(int argc, char **argv) {
    nh_profile *p = (nh_profile *)calloc(1, sizeof(nh_profile));
    if (nh_profile_load(p, argv[2])) return 2;
    int n = argc > 3 ? atoi(argv[3]) : 4;
    nh_state s;
    nh_state_alloc(&s, p);
    uint8_t gid[32];
    blake3_hash((const uint8_t *)"nb-test-genesis", 15, gid);
    nh_state_init(&s, gid);
    nh_dataset ds;
    nbg_test_dataset(p, 8, &ds);
    nh_calibrate(&s, &ds);
    nbg_model *m = nbg_model_create(p, 0);
    nbg_ctx *c = m ? nbg_create_shared_batch(m, n) : NULL;
    if (!c || (env_kernel() && nbg_set_kernel(c, env_kernel()) < 0) || nbg_model_upload_dataset(m, &ds) ||
        nbg_model_upload_state(m, &s))
        return 2;
    uint8_t (*keys)[32] = (uint8_t(*)[32])malloc((size_t)32 * n);
    nh_result *rb = (nh_result *)calloc((size_t)n, sizeof(nh_result));
    for (int k = 0; k < n; k++) nbg_test_key("batch", 0, (uint32_t)k, keys[k]);
    if (nbg_attempt_batch(c, n, (const uint8_t(*)[32])keys, 0, p->gclip, rb, NBG_NO_GRADS | NBG_NO_MASK_HASH)) return 1;
    int fails = 0;
    for (int k = 0; k < n; k++) {
        nh_result r;
        nh_attempt(&s, &ds, keys[k], 0, p->gclip, &r);
        int bad = memcmp(r.digest, rb[k].digest, 32) || memcmp(r.ticket, rb[k].ticket, 32) || r.hmax != rb[k].hmax;
        printf("%s batch slot %d j %u\n", bad ? "FAIL" : "PASS", k, rb[k].j);
        fails += bad;
        nh_result_free(&r);
    }
    nbg_destroy(c);
    nbg_model_destroy(m);
    return fails ? 1 : 0;
}

static int setup_bench(const char *path, nh_profile **pp, nbg_model **mm, nh_state *s) {
    nh_profile *p = (nh_profile *)calloc(1, sizeof(nh_profile));
    if (nh_profile_load(p, path)) return 2;
    nh_state_alloc(s, p);
    uint8_t gid[32];
    blake3_hash((const uint8_t *)"nb-test-genesis", 15, gid);
    nh_state_init(s, gid);
    for (int i = 0; i < p->ntensors; i++) s->gexp[i] = 18; /* timing only: any GEXP */
    nh_dataset ds;
    nbg_make_dataset("nb-test-dataset-S6", 4, p->T, p->V, 0, &ds);
    nbg_model *m = nbg_model_create(p, 0);
    if (!m || nbg_model_upload_dataset(m, &ds) || nbg_model_upload_state(m, s)) return 2;
    *pp = p;
    *mm = m;
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    nh_profile *p;
    nbg_model *m;
    nh_state s;
    if (setup_bench(argv[2], &p, &m, &s)) return 2;
    int n = argc > 3 ? atoi(argv[3]) : 5, B = argc > 4 ? atoi(argv[4]) : 1;
    nbg_ctx *c = nbg_create_shared_batch(m, B);
    if (!c || (env_kernel() && nbg_set_kernel(c, env_kernel()) < 0)) return 2;
    uint8_t (*keys)[32] = (uint8_t(*)[32])malloc((size_t)32 * B);
    nh_result *r = (nh_result *)calloc((size_t)B, sizeof(nh_result));
    printf("%s, kernel %s, batch %d\n", p->name, kname(nbg_get_kernel(c)), B);
    nbg_set_timing(c, 1);
    for (int it = 0; it < 2; it++) {
        for (int k = 0; k < B; k++) nbg_test_key("bench", (uint32_t)it, (uint32_t)k, keys[k]);
        nbg_attempt_batch(c, B, (const uint8_t(*)[32])keys, 0, p->gclip, r, NBG_NO_GRADS | NBG_NO_MASK_HASH);
        nbg_timing t;
        nbg_get_timing(c, &t);
        printf("  timed batch: total %.2f ms (%.2f ms/attempt): setup %.2f, layers fwd %.2f (linear %.2f, attention "
               "%.2f), head fwd %.2f, head bwd %.2f, layers bwd %.2f (linear %.2f, attention %.2f), emb+finish %.2f\n",
               t.total, t.total / B, t.setup, t.layers_fwd, t.lin_fwd, t.attn_fwd, t.head_fwd, t.head_bwd, t.layers_bwd,
               t.lin_bwd, t.attn_bwd, t.emb_grad);
    }
    nbg_set_timing(c, 0);
    double t0 = now_s();
    for (int it = 0; it < n; it++) {
        for (int k = 0; k < B; k++) nbg_test_key("bench", (uint32_t)(100 + it), (uint32_t)k, keys[k]);
        if (nbg_attempt_batch(c, B, (const uint8_t(*)[32])keys, 0, p->gclip, r, NBG_NO_GRADS | NBG_NO_MASK_HASH)) {
            printf("device error\n");
            return 1;
        }
    }
    double dt = now_s() - t0;
    printf("  untimed: %d batches of %d in %.3f s: %.2f ms per attempt, %.1f attempts/s\n", n, B, dt, dt * 1e3 / (n * B),
           n * B / dt);
    nbg_destroy(c);
    return 0;
}

/* How often the attention backward's short forms fall back to the exact ones (builds with NBG_ATTN_STATS). */
static int cmd_attnstats(int argc, char **argv) {
    nh_profile *p;
    nbg_model *m;
    nh_state s;
    if (setup_bench(argv[2], &p, &m, &s)) return 2;
    const int n = argc > 3 ? atoi(argv[3]) : 1;
    nbg_ctx *c = nbg_create_shared_batch(m, 1);
    if (!c || (env_kernel() && nbg_set_kernel(c, env_kernel()) < 0)) return 2;
    if (!nbg_set_attn_group(c, -1)) nbg_set_attn_group(c, 1); /* the short dS forms read the stored P */
    if (!nbg_set_attn_group(c, -1)) printf("note: this device recomputes P; only the delta counters apply\n");
    int64_t v[16] = {0};
    for (int k = 0; k < n; k++) {
        uint8_t key[1][32];
        nh_result r;
        nbg_test_key("attnstats", 0, (uint32_t)k, key[0]);
        if (nbg_attempt_batch(c, 1, (const uint8_t(*)[32])key, 0, p->gclip, &r, NBG_NO_GRADS | NBG_NO_MASK_HASH)) return 1;
    }
    if (!nbg_attn_stats(c, v)) {
        printf("no counters: build with NBG_ATTN_STATS=1\n");
        return 2;
    }
    const struct { const char *what; int part, all; } rows[] = {
        {"delta: warp tiles (16 queries x 64 keys) in the exact form", 1, 0},
        {"dS exponents: tiles (64 queries x 128 keys) recomputed exactly", 3, 2},
        {"dS16: elements near a rounding tie", 5, 4},
        {"dS16: warp sub-tiles (16 keys x 32 queries) redone for a near tie", 7, 6},
        {"dS16: warp sub-tiles redone for a range check", 8, 6}};
    printf("%s, kernel %s, %d attempt(s), every layer:\n", p->name, kname(nbg_get_kernel(c)), n);
    for (size_t i = 0; i < sizeof rows / sizeof rows[0]; i++)
        printf("  %-68s %12lld of %12lld  (%.5f%%)\n", rows[i].what, (long long)v[rows[i].part], (long long)v[rows[i].all],
               v[rows[i].all] ? 100.0 * (double)v[rows[i].part] / (double)v[rows[i].all] : 0.0);
    nbg_destroy(c);
    nbg_model_destroy(m);
    return 0;
}

/* Every setting of the stored P on the same attempts of one workspace: phase times with timing on (best of 3 after a
 * warm-up batch), then untimed batches (captured graph), and the digests against the recomputing kernels'. */
static int cmd_attnbench(int argc, char **argv) {
    nh_profile *p;
    nbg_model *m;
    nh_state s;
    if (setup_bench(argv[2], &p, &m, &s)) return 2;
    const int B = argc > 3 ? atoi(argv[3]) : 8;
    std::vector<int> gs;
    for (int i = 4; i < argc; i++) gs.push_back(atoi(argv[i]));
    if (gs.empty()) gs = {0, 1, 2, 4, 8};
    nbg_ctx *c = nbg_create_shared_batch(m, B);
    if (!c || (env_kernel() && nbg_set_kernel(c, env_kernel()) < 0)) return 2;
    std::vector<uint8_t> kb((size_t)32 * B), ref;
    uint8_t (*keys)[32] = (uint8_t(*)[32])kb.data();
    for (int k = 0; k < B; k++) nbg_test_key("attnbench", 0, (uint32_t)k, keys[k]);
    std::vector<nh_result> r((size_t)B);
    const unsigned fl = NBG_NO_GRADS | NBG_NO_MASK_HASH;
    int fails = 0;
    printf("%s, kernel %s, batch %d, default group %d\n", p->name, kname(nbg_get_kernel(c)), B, nbg_set_attn_group(c, -1));
    gs.insert(gs.begin(), 0); /* the reference digests, and a warm-up */
    for (size_t gi = 0; gi < gs.size(); gi++) {
        const int g = nbg_set_attn_group(c, gs[gi]);
        double bwd = 1e30, tot = 1e30;
        int rc = g < 0;
        nbg_set_timing(c, 1);
        for (int it = 0; it < 4 && !rc; it++) {
            rc |= nbg_attempt_batch(c, B, (const uint8_t(*)[32])keys, 0, p->gclip, r.data(), fl);
            nbg_timing t;
            nbg_get_timing(c, &t);
            if (it && t.attn_bwd < bwd) bwd = t.attn_bwd;
        }
        nbg_set_timing(c, 0);
        for (int it = 0; it < 6 && !rc; it++) {
            double t0 = now_s();
            rc |= nbg_attempt_batch(c, B, (const uint8_t(*)[32])keys, 0, p->gclip, r.data(), fl);
            double dt = (now_s() - t0) * 1e3;
            if (it && dt < tot) tot = dt;
        }
        std::vector<uint8_t> dg;
        for (int k = 0; k < B; k++) dg.insert(dg.end(), r[k].digest, r[k].digest + 32);
        if (!gi) ref = dg;
        const int bad = rc || dg != ref;
        fails += bad;
        if (gi || bad)
            printf("  %s group %d (asked %d): attention backward %.3f ms/attempt, whole attempt %.3f ms\n", bad ? "FAIL" : "PASS", g,
                   gs[gi], bwd / B, tot / B);
    }
    nbg_destroy(c);
    nbg_model_destroy(m);
    return fails ? 1 : 0;
}

typedef struct {
    nbg_model *m;
    int B, kernel;
    double secs;
    long done;
    const nh_profile *p;
    int id;
} worker_t;
static void *worker(void *arg) {
    worker_t *w = (worker_t *)arg;
    nbg_ctx *c = nbg_create_shared_batch(w->m, w->B);
    if (!c) return NULL;
    if (w->kernel) nbg_set_kernel(c, w->kernel);
    uint8_t (*keys)[32] = (uint8_t(*)[32])malloc((size_t)32 * w->B);
    nh_result *r = (nh_result *)calloc((size_t)w->B, sizeof(nh_result));
    double t0 = now_s();
    uint32_t it = 0;
    while (now_s() - t0 < w->secs) {
        for (int k = 0; k < w->B; k++) nbg_test_key("tp", (uint32_t)w->id, it * w->B + k, keys[k]);
        if (nbg_attempt_batch(c, w->B, (const uint8_t(*)[32])keys, 0, w->p->gclip, r, NBG_NO_GRADS | NBG_NO_MASK_HASH)) break;
        w->done += w->B;
        it++;
    }
    nbg_destroy(c);
    free(keys);
    free(r);
    return NULL;
}
static int cmd_throughput(int argc, char **argv) {
    nh_profile *p;
    nbg_model *m;
    nh_state s;
    if (setup_bench(argv[2], &p, &m, &s)) return 2;
    double secs = atof(argv[3]);
    int B = atoi(argv[4]);
    for (int ai = 5; ai < argc; ai++) {
        int W = atoi(argv[ai]);
        worker_t *ws = (worker_t *)calloc((size_t)W, sizeof(worker_t));
        pthread_t *th = (pthread_t *)calloc((size_t)W, sizeof(pthread_t));
        double t0 = now_s();
        pthread_attr_t at; /* the host build emulates CTAs on the worker's stack */
        pthread_attr_init(&at);
        pthread_attr_setstacksize(&at, (size_t)64 << 20);
        for (int i = 0; i < W; i++) {
            ws[i] = (worker_t){m, B, env_kernel(), secs, 0, p, i};
            pthread_create(&th[i], &at, worker, &ws[i]);
        }
        pthread_attr_destroy(&at);
        long tot = 0;
        for (int i = 0; i < W; i++) {
            pthread_join(th[i], NULL);
            tot += ws[i].done;
        }
        double dt = now_s() - t0;
        printf("%s batch %d workers %d: %ld attempts in %.1f s = %.1f attempts/s (%.2f ms per attempt)\n", p->name, B, W,
               tot, dt, tot / dt, dt * 1e3 / (tot ? tot : 1));
        free(ws);
        free(th);
    }
    return 0;
}

/* ------------------------------------------------------------------ units */
static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static uint64_t rng(void) {
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return rng_s;
}
static int64_t rin(int64_t lo, int64_t hi) { return lo + (int64_t)(rng() % (uint64_t)(hi - lo + 1)); }

typedef struct {
    const char *name;
    int R, N, K, cz, S;
    int emptyA, emptyB, seg, tie;
    int split; /* B as weights split along the reduction at K / 2, one exponent per column and segment: 1 segments within
                  2 of each other (the column form), 2 some columns 20 apart (the rank-1 fallback), 3 as 1 with column 1's
                  second segment dead */
} csum_case;

static int unit_csum(const csum_case *cs, int kernel) {
    const int R = cs->R, N = cs->N, K = cs->K, cz = cs->cz, nq = K / cz;
    int16_t *A = (int16_t *)calloc((size_t)R * K, 2), *Bt = (int16_t *)calloc((size_t)N * K, 2);
    int32_t *eA = (int32_t *)calloc((size_t)R * nq, 4), *eB = (int32_t *)calloc((size_t)N * nq, 4);
    uint8_t *lA = (uint8_t *)malloc((size_t)R * nq), *lB = (uint8_t *)malloc((size_t)N * nq);
    memset(lA, 1, (size_t)R * nq);
    memset(lB, 1, (size_t)N * nq);
    if (cs->tie) {
        A[0] = 1;
        A[64] = 1;
        Bt[0] = 1;
        Bt[K] = 1;
        Bt[64] = 3;
        Bt[K + 64] = -3;
        eB[0] = 10;
        eB[nq] = 10;
    } else {
        for (int i = 0; i < R * K; i++) A[i] = (int16_t)rin(-127, 127);
        for (int i = 0; i < N * K; i++) Bt[i] = (int16_t)rin(-127, 127);
        for (int i = 0; i < R * nq; i++) eA[i] = (int32_t)rin(-cs->S, cs->S);
        for (int i = 0; i < N * nq; i++) eB[i] = (int32_t)rin(-cs->S, cs->S);
        if (cs->seg)
            for (int n = 0; n < N; n++)
                for (int q = 0; q < nq; q++) eB[n * nq + q] = eB[n * nq + (q < 2 ? 0 : 2)];
        if (cs->split)
            for (int n = 0; n < N; n++) {
                const int e1 = eB[n * nq] + (cs->split == 2 ? (n % 3 != 0 ? 20 : -2) : (int)rin(-2, 2));
                for (int q = 0; q < nq; q++) eB[n * nq + q] = q < nq / 2 ? eB[n * nq] : e1;
            }
        if (cs->split == 3 && N > 1)
            for (int q = nq / 2; q < nq; q++) {
                lB[1 * nq + q] = 0;
                for (int k = q * cz; k < q * cz + cz; k++) Bt[(size_t)1 * K + k] = 0;
            }
        if (cs->emptyA) { /* blocks (0,1), (0,3), all of row 2 (or row 1 for one chunk) */
            int(*list)[2] = (int(*)[2])malloc(sizeof(int) * 2 * (size_t)(nq + 3)), m = 0;
            if (nq > 1) {
                list[m][0] = 0, list[m++][1] = 1;
                if (nq > 3) list[m][0] = 0, list[m++][1] = 3;
                for (int q = 0; q < nq; q++) list[m][0] = 2, list[m++][1] = q;
            } else {
                list[m][0] = 1, list[m++][1] = 0;
            }
            for (int i = 0; i < m && list[i][0] < R; i++) {
                int r = list[i][0], q = list[i][1];
                lA[r * nq + q] = 0;
                for (int k = q * cz; k < q * cz + cz; k++) A[(size_t)r * K + k] = 0;
            }
            free(list);
        }
        if (cs->emptyB) {
            int(*list)[2] = (int(*)[2])malloc(sizeof(int) * 2 * (size_t)(nq + 3)), m = 0;
            if (nq > 1) {
                list[m][0] = 1, list[m++][1] = 0;
                if (nq > 2) list[m][0] = 1, list[m++][1] = 2;
                for (int q = 0; q < nq && N > 3; q++) list[m][0] = 3, list[m++][1] = q;
            } else {
                list[m][0] = 2, list[m++][1] = 0;
            }
            for (int i = 0; i < m && list[i][0] < N; i++) {
                int n = list[i][0], q = list[i][1];
                lB[n * nq + q] = 0;
                for (int k = q * cz; k < q * cz + cz; k++) Bt[(size_t)n * K + k] = 0;
            }
            free(list);
        }
        if (cs->seg) /* column 1's second segment empty */
            for (int q = 2; q < nq; q++) {
                lB[1 * nq + q] = 0;
                for (int k = q * cz; k < q * cz + cz; k++) Bt[(size_t)1 * K + k] = 0;
            }
    }
    int64_t *Cr = (int64_t *)calloc((size_t)R * N, 8), *Cd = (int64_t *)calloc((size_t)R * N, 8);
    int32_t *Er = (int32_t *)calloc((size_t)R * N, 4), *Ed = (int32_t *)calloc((size_t)R * N, 4);
    nh_u_csum(R, N, K, cz, A, eA, lA, Bt, eB, lB, 127, 127, Cr, Er);
    int rc = nbg_unit_csum(kernel, R, N, K, cz, A, eA, lA, Bt, eB, lB, Cd, Ed, cs->split != 0);
    int bad = rc != 0 && rc != 2;
    for (int i = 0; i < R * N && !bad && rc != 2; i++) {
        /* compare real values: normalize */
        int64_t a = Cr[i], b = Cd[i];
        int ea = a ? Er[i] : 0, eb = b ? Ed[i] : 0;
        while (a && !(a & 1)) a /= 2, ea++;
        while (b && !(b & 1)) b /= 2, eb++;
        if (a != b || ea != eb) bad = 1;
    }
    if (cs->tie && !bad && rc != 2) bad = !(Cd[0] == 514 && Ed[0] == 1 && Cd[1] == 511 && Ed[1] == 1);
    printf("%s unit %-13s (%s path)\n", rc == 2 ? "SKIP" : (bad ? "FAIL" : "PASS"), cs->name, kname(kernel));
    free(A);
    free(Bt);
    free(eA);
    free(eB);
    free(lA);
    free(lB);
    free(Cr);
    free(Cd);
    free(Er);
    free(Ed);
    return bad;
}

static int dev_req(const int64_t *v, const int32_t *e, int n, int64_t Q, int64_t *q, int32_t *E) {
    int bq = bl64((nh_u64)Q), M = INT_MIN;
    for (int i = 0; i < n; i++)
        if (v[i]) M = imax(M, req_cand(v[i], e[i], Q, bq));
    if (M == INT_MIN) {
        *E = 0;
        for (int i = 0; i < n; i++) q[i] = 0;
        return 0;
    }
    *E = M;
    for (int i = 0; i < n; i++) q[i] = v[i] ? shf(v[i], M - e[i]) : 0;
    return 1;
}

/* The running sum (NBG_SUM_ADD / NBG_SUM_SUB, nbg_sum_*) against the reference's gradients of the same attempts summed
 * in 64 bits, on profile R: three attempts added (read in i32), three more (the bound, lowered by NBG_SUM_LIMIT to four
 * attempts, widens the sum to i64 first), one of the first three subtracted, then a reset and the first three again.
 * Every kernel path of every architecture class (the host build emulates classes 0, 1 and 2; a CUDA build tests its
 * device's). */
static int unit_sum(void) {
    nh_profile *p = (nh_profile *)calloc(1, sizeof(nh_profile));
    if (nh_profile_parse(p, NBG_PROFILE_R)) {
        printf("FAIL unit running sum: profile R does not parse\n");
        free(p);
        return 1;
    }
    nh_state s;
    nh_state_alloc(&s, p);
    uint8_t gid[32];
    blake3_hash((const uint8_t *)"nb-test-genesis", 15, gid);
    nh_state_init(&s, gid);
    nh_dataset ds;
    nbg_test_dataset(p, 16, &ds);
    nh_calibrate(&s, &ds);
    const int NK = 6;
    uint8_t keys[NK][32];
    nh_result rr[NK];
    for (int k = 0; k < NK; k++) {
        nbg_test_key("sum", 0, (uint32_t)k, keys[k]);
        nh_attempt(&s, &ds, keys[k], 0, p->gclip, &rr[k]);
    }
    const int nt = p->ntensors;
    std::vector<std::vector<int64_t>> out(nt);
    std::vector<int64_t *> op(nt);
    for (int ti = 0; ti < nt; ti++) {
        out[ti].assign((size_t)p->t[ti].K * p->t[ti].N, 0);
        op[ti] = out[ti].data();
    }
    /* the device sum against the reference sum of the attempts in mask (bit k: key k), count and hmax */
    auto check = [&](nbg_ctx *c, unsigned mask, int64_t count, int64_t hmax_all, char *why, size_t wl) -> int {
        std::vector<uint8_t> touched(nt, 0);
        int64_t hm = -1;
        int re = 0;
        const int64_t n = nbg_sum_read(c, op.data(), touched.data(), &hm, &re);
        if (n != count || hm != hmax_all || re != s.res_e) {
            snprintf(why, wl, "count %lld (want %lld), hmax %lld (want %lld), res_e %d", (long long)n, (long long)count,
                     (long long)hm, (long long)hmax_all, re);
            return 1;
        }
        for (int ti = 0; ti < nt; ti++) {
            int any = 0;
            for (int k = 0; k < NK; k++) any |= rr[k].g[ti] != NULL;
            if ((touched[ti] != 0) != (any != 0)) {
                snprintf(why, wl, "tensor %s: touched %d", p->t[ti].name, touched[ti]);
                return 1;
            }
            if (!touched[ti]) continue;
            for (size_t i = 0; i < out[ti].size(); i++) {
                int64_t want = 0;
                for (int k = 0; k < NK; k++)
                    if ((mask >> k) & 1 && rr[k].g[ti]) want += rr[k].g[ti][i];
                if (out[ti][i] != want) {
                    snprintf(why, wl, "tensor %s entry %zu: %lld, want %lld", p->t[ti].name, i, (long long)out[ti][i],
                             (long long)want);
                    return 1;
                }
            }
        }
        return 0;
    };
    int64_t h3 = 0, h6 = 0;
    for (int k = 0; k < NK; k++) {
        if (k < 3) h3 = rr[k].hmax > h3 ? rr[k].hmax : h3;
        h6 = rr[k].hmax > h6 ? rr[k].hmax : h6;
    }
    int fails = 0;
    const char *ac0 = getenv("NBG_EMU_AC"), *sl0 = getenv("NBG_SUM_LIMIT");
    char *ac_saved = ac0 ? strdup(ac0) : NULL, *sl_saved = sl0 ? strdup(sl0) : NULL;
    char lim[32];
    snprintf(lim, sizeof lim, "%lld", (long long)(4 * p->gclip));
    setenv("NBG_SUM_LIMIT", lim, 1);
#ifdef __CUDACC__
    const int nclass = 1;
#else
    const int nclass = 3;
#endif
    for (int ac = 0; ac < nclass; ac++) {
#ifndef __CUDACC__
        char a[8];
        snprintf(a, sizeof a, "%d", ac);
        setenv("NBG_EMU_AC", a, 1);
#endif
        for (int kp = 0; kp < 2; kp++) {
            const int kernel = kp ? NBG_KERNEL_TC : NBG_KERNEL_DP4A;
#ifdef __CUDACC__
            if (kernel == NBG_KERNEL_TC && nbg_device_cc(0) < 75) continue;
#else
            if (kernel == NBG_KERNEL_TC && ac == 2) continue; /* class 2 (sm_61) has no tensor-core path */
#endif
            char why[300] = "";
            int bad = 0;
            nbg_model *m = nbg_model_create(p, 0);
            nbg_ctx *c = m ? nbg_create_shared_batch(m, 3) : NULL;
            if (!c || nbg_set_kernel(c, kernel) < 0 || nbg_model_upload_dataset(m, &ds) || nbg_model_upload_state(m, &s)) {
                snprintf(why, sizeof why, "cannot set up the context");
                bad = 1;
            }
            nh_result rb[3];
            const unsigned fl = NBG_NO_GRADS | NBG_NO_MASK_HASH;
            if (!bad && nbg_attempt_batch(c, 3, (const uint8_t(*)[32])keys, 0, p->gclip, rb, fl | NBG_SUM_ADD)) {
                snprintf(why, sizeof why, "first batch failed");
                bad = 1;
            }
            if (!bad) bad = check(c, 07, 3, h3, why, sizeof why);
            if (!bad && (nbg_attempt_batch(c, 3, (const uint8_t(*)[32])(keys + 3), 0, p->gclip, rb, fl | NBG_SUM_ADD) ||
                         nbg_attempt_batch(c, 1, (const uint8_t(*)[32])(keys + 1), 0, p->gclip, rb, fl | NBG_SUM_SUB))) {
                snprintf(why, sizeof why, "second batch or the subtraction failed");
                bad = 1;
            }
            if (!bad && nbg_sum_attempts(c) != 7) {
                snprintf(why, sizeof why, "%lld attempts summed, want 7", (long long)nbg_sum_attempts(c));
                bad = 1;
            }
            if (!bad) bad = check(c, 075, 5, h6, why, sizeof why);
            if (!bad && (nbg_sum_reset(c) ||
                         nbg_attempt_batch(c, 3, (const uint8_t(*)[32])keys, 0, p->gclip, rb, fl | NBG_SUM_ADD))) {
                snprintf(why, sizeof why, "reset or the batch after it failed");
                bad = 1;
            }
            if (!bad) bad = check(c, 07, 3, h3, why, sizeof why);
            printf("%s unit running sum (class %d, %s path)%s%s\n", bad ? "FAIL" : "PASS", ac,
                   kernel == NBG_KERNEL_TC ? "tensor-core" : "dp4a", bad ? ": " : "", bad ? why : "");
            fails += bad;
            nbg_destroy(c);
            nbg_model_destroy(m);
        }
    }
    if (ac_saved) setenv("NBG_EMU_AC", ac_saved, 1); else unsetenv("NBG_EMU_AC");
    if (sl_saved) setenv("NBG_SUM_LIMIT", sl_saved, 1); else unsetenv("NBG_SUM_LIMIT");
    free(ac_saved);
    free(sl_saved);
    for (int k = 0; k < NK; k++) nh_result_free(&rr[k]);
    nh_state_free(&s);
    free((void *)ds.tok);
    free((void *)ds.mask);
    nh_profile_free(p);
    free(p);
    return fails;
}

static int cmd_units(void) {
    int fails = 0;
    fails += unit_sum();
    const csum_case cases[] = {{"csum-align", 4, 4, 512, 64, 20, 0, 0, 0, 0, 0},   {"csum-emptyA", 4, 4, 256, 64, 12, 1, 0, 0, 0, 0},
                               {"csum-emptyB", 4, 4, 256, 64, 12, 0, 1, 0, 0, 0},  {"csum-emptyAB", 4, 4, 256, 64, 12, 1, 1, 0, 0, 0},
                               {"csum-nq1", 3, 3, 64, 64, 8, 1, 1, 0, 0, 0},       {"csum-seg", 3, 3, 256, 64, 10, 0, 0, 1, 0, 0},
                               {"csum-nq3", 2, 3, 192, 64, 10, 0, 0, 0, 0, 0},     {"csum-nq501", 2, 2, 64128, 128, 6, 0, 0, 0, 0, 0},
                               {"csum-tie", 1, 2, 128, 64, 0, 0, 0, 0, 1, 0},      {"csum-tile", 200, 130, 1024, 128, 25, 0, 0, 0, 0, 0},
                               {"csum-wide", 130, 70, 4096, 64, 40, 1, 1, 0, 0, 0},
                               {"csum-split", 130, 130, 512, 64, 10, 0, 0, 0, 0, 1},
                               {"csum-splitfb", 130, 130, 512, 64, 10, 0, 0, 0, 0, 2},
                               {"csum-splitdead", 70, 70, 256, 64, 10, 1, 0, 0, 0, 3}};
    for (int kp = 0; kp < 2; kp++)
        for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++)
            fails += unit_csum(&cases[i], kp ? NBG_KERNEL_TC : NBG_KERNEL_DP4A);
    /* req: the boundary sets of units.txt, extremes and random sets */
    {
        int bad = 0;
        struct { int64_t v[2]; int32_t e[2]; int n; int64_t Q; } sets[] = {
            {{255, 0}, {-1, 0}, 1, 127},       {{254, 0}, {-1, 0}, 1, 127},        {{-255, 0}, {-1, 0}, 1, 127},
            {{-256, 0}, {-1, 0}, 1, 127},      {{-257, 0}, {-1, 0}, 1, 127},       {{127, -128}, {0, 0}, 2, 127},
            {{65025, 0}, {-1, 0}, 1, 32512},   {{65024, 0}, {-1, 0}, 1, 32512},    {{-65025, 0}, {-1, 0}, 1, 32512},
            {{-65026, 0}, {-1, 0}, 1, 32512},  {{-65027, 0}, {-1, 0}, 1, 32512},   {{32512, -32513}, {0, 0}, 2, 32512},
            {{-(1LL << 62), 5}, {3, -60}, 2, 127}, {{(1LL << 62) - 1, 0}, {0, 0}, 1, 32512}, {{0, 0}, {5, -3}, 2, 127}};
        for (size_t s = 0; s < sizeof sets / sizeof sets[0]; s++) {
            int64_t q1[2], q2[2];
            int32_t E1, E2;
            int l1 = nh_u_req(sets[s].v, sets[s].e, sets[s].n, sets[s].Q, q1, &E1);
            int l2 = dev_req(sets[s].v, sets[s].e, sets[s].n, sets[s].Q, q2, &E2);
            if (l1 != l2 || E1 != E2 || memcmp(q1, q2, sizeof(int64_t) * sets[s].n)) bad = 1;
        }
        for (int it = 0; it < 200000 && !bad; it++) {
            int n = (int)rin(1, 64);
            int64_t v[64], q1[64], q2[64], Q = (rng() & 1) ? 127 : ((rng() & 1) ? 32512 : ((1LL << 30) - 1));
            int32_t e[64], E1, E2;
            for (int i = 0; i < n; i++) {
                int sh = (int)rin(0, 46);
                v[i] = (rng() % 5 == 0) ? 0 : (int64_t)rin(-32768, 32768) * (1LL << sh);
                e[i] = (int32_t)rin(-60, 60);
            }
            int l1 = nh_u_req(v, e, n, Q, q1, &E1), l2 = dev_req(v, e, n, Q, q2, &E2);
            if (l1 != l2 || E1 != E2 || memcmp(q1, q2, sizeof(int64_t) * n)) bad = 1;
        }
        printf("%s unit req (boundary sets, extremes, 200000 random sets)\n", bad ? "FAIL" : "PASS");
        fails += bad;
    }
    /* gfin */
    {
        int bad = 0;
        for (int it = 0; it < 200000 && !bad; it++) {
            int n = (int)rin(1, 40), gexp = (int)rin(-5, 25);
            int64_t v[40], F = 0, gclip = (rng() & 1) ? 32767 : 64;
            int32_t e[40];
            for (int i = 0; i < n; i++) {
                v[i] = (rng() % 7 == 0) ? 0 : (int64_t)rin(-65536, 65536) * (1LL << rin(0, 40));
                e[i] = (int32_t)rin(-40, 30);
                F += gterm(v[i], e[i], gexp);
            }
            if (nh_u_gfin(v, e, n, gexp, gclip) != gfinal(F, gclip)) bad = 1;
        }
        printf("%s unit gfin (200000 random term sets, GCLIP 32767 and 64, saturated terms)\n", bad ? "FAIL" : "PASS");
        fails += bad;
    }
    /* iexp, term */
    {
        int bad = 0;
        const int64_t LN2 = 45426;
        int64_t xs[4] = {0, -1, -40LL * 65536, -40LL * 65536 - 5};
        for (int i = 0; i < 4; i++) bad |= nh_u_iexp(xs[i]) != iexp_(xs[i]);
        for (int k = 1; k <= 58; k++)
            for (int dd = -1; dd <= 1; dd++) bad |= nh_u_iexp(-k * LN2 + dd) != iexp_(-k * LN2 + dd);
        for (int it = 0; it < 1000000; it++) {
            int64_t x = -(int64_t)rin(0, 41LL * 65536);
            bad |= nh_u_iexp(x) != iexp_(x);
        }
        for (int64_t x = -41LL * 65536; x <= 5 && !bad; x++) bad |= iexp_np(x) != iexp_(x);
        for (int it = 0; it < 1000000 && !bad; it++) {
            int64_t a = (int64_t)(rng() >> (rng() % 62 + 2)), b = (int64_t)(rng() >> (rng() % 62 + 2)) + 1;
            bad |= rdiv_inv(a, b, nh_rinv(b)) != rdiv_(a, b);
        }
        for (int it = 0; it < 2000000 && !bad; it++) { /* the 32-bit form, edges included */
            uint32_t a = it < 8 ? (uint32_t)(0xffffffffu - (uint32_t)it) : (uint32_t)rng();
            uint32_t b = it % 3 == 0 ? (uint32_t)rin(1, 1 << 17) : (uint32_t)(rng() >> (rng() % 31 + 1)) + 1;
            if (b >= (1u << 31)) b = (1u << 31) - 1;
            bad |= rdiv_inv32(a, b, nh_rinv32(b)) != rdiv_((int64_t)a, (int64_t)b);
        }
        { /* exhaustive over the attention numerators ex 2^15, ex in [0, iexp(0) = 65554], on a grid of row sums Z: every
           * power of two and its neighbours below 2^31, and a dense run of small and of large Z */
            std::vector<uint32_t> zs;
            for (int k = 0; k <= 30; k++)
                for (int dd = -1; dd <= 1; dd++) {
                    int64_t z = ((int64_t)1 << k) + dd;
                    if (z >= 1 && z < ((int64_t)1 << 31)) zs.push_back((uint32_t)z);
                }
            for (uint32_t z = 2; z < 200; z++) zs.push_back(z);
            for (uint32_t z = 65500; z < 65600; z++) zs.push_back(z);
            for (uint32_t z = (1u << 31) - 64; z < (1u << 31); z++) zs.push_back(z);
            for (uint32_t z : zs) {
                const uint32_t inv = nh_rinv32(z);
                for (uint32_t ex = 0; ex <= 65554 && !bad; ex++)
                    bad |= rdiv_inv32(ex * 32768u, z, inv) != rdiv_((int64_t)ex * 32768, (int64_t)z);
            }
        }
        printf("%s unit iexp (LN2 steps, 10^6 random inputs, the 32-bit form on every x in [-41 2^16, 5]), rdiv_inv, rdiv_inv32 (exhaustive on attention numerators)\n", bad ? "FAIL" : "PASS");
        fails += bad;
        bad = 0;
        struct { int64_t v; int32_t e; int keep, EH; } ts[] = {{1LL << 40, 0, 1, -16}, {-(1LL << 40), 0, 1, -16}, {1LL << 40, 0, 0, -16},
                                                              {12345, -20, 1, -16}, {-12345, -40, 1, -30}, {1LL << 30, -14, 1, -14}};
        for (size_t i = 0; i < sizeof ts / sizeof ts[0]; i++)
            bad |= nh_u_term(ts[i].v, ts[i].e, ts[i].keep, ts[i].EH) != rterm(ts[i].v, ts[i].e, ts[i].keep, ts[i].EH, 16913, 14);
        for (int it = 0; it < 1000000; it++) {
            int64_t v = (int64_t)rin(-(1LL << 30), 1LL << 30) * (1LL << rin(0, 16));
            int32_t e = (int32_t)rin(-60, 20);
            int EH = (int)rin(-40, 10), kp = (int)(rng() & 1);
            bad |= nh_u_term(v, e, kp, EH) != rterm(v, e, kp, EH, 16913, 14);
        }
        printf("%s unit term (the cases of units.txt and 10^6 random inputs, RTERM saturation)\n", bad ? "FAIL" : "PASS");
        fails += bad;
    }
    { /* the epilogues' 32-bit fast-path helpers against their 64-bit forms */
        int bad = 0;
        auto rv31 = [&]() -> int64_t { /* a random int32 of a random bit length, either sign */
            const int64_t v = (int64_t)(rng() & ((1ULL << rin(0, 31)) - 1));
            return (rng() & 1) ? -v : v;
        };
        const int64_t e0 = iexp_(0);
        /* iexp(0) > 2^16 makes every live row sum Z >= rsh(Z_c iexp(0), 16) >= rsh(iexp(0)^2, 16) >= 2^16 (rdiv80) */
        bad |= !(e0 > 65536 && rsh(e0 * e0, 16) >= 65536 && e0 < (1 << 17));
        for (uint32_t nx = 0; nx <= 41u * 65536u && !bad; nx++) bad |= iexp_nx(nx) != iexp_(-(int64_t)nx);
        bad |= iexp_nx(0xffffffffu) != iexp_(-40LL * 65536);
        if (bad) fprintf(stderr, "unit fast: iexp_nx\n");
        { /* rdiv80: exhaustive over ex in [0, iexp(0)] on a grid of Z in [2^16, 2^38) */
            std::vector<int64_t> zs;
            for (int k = 16; k <= 37; k++)
                for (int dd = -1; dd <= 1; dd++)
                    if (((int64_t)1 << k) + dd >= 65536) zs.push_back(((int64_t)1 << k) + dd);
            for (int64_t z = 65536; z < 65800; z++) zs.push_back(z);
            for (int it = 0; it < 200; it++) zs.push_back((int64_t)rin(65536, 1LL << 36));
            for (int64_t z : zs) {
                const uint64_t inv = nh_rinv80(z);
                for (uint32_t ex = 0; ex <= (uint32_t)e0 && !bad; ex++)
                    if (rdiv80(ex, inv) != rdiv_((int64_t)ex << 24, z)) {
                        fprintf(stderr, "unit fast: rdiv80 ex %u Z %lld\n", ex, (long long)z);
                        bad = 1;
                    }
            }
        }
        for (int s = 1; s <= (1 << 21) && !bad; s++) bad |= reqc8(s) != req_cand(s, 0, Q8, 7);
        for (int s = 2; s <= (1 << 26) && !bad; s++) bad |= reqc8(s) < reqc8(s - 1); /* non-decreasing: a block's
                                                                                  * candidate is reqc8 of its maximum */
        for (int it = 0; it < 1000000 && !bad; it++) {
            const int s = (int)(rng() >> (rng() % 31 + 33)) | 1;
            bad |= reqc8(s) != req_cand(s, -9, Q8, 7) + 9;
        }
        if (bad) fprintf(stderr, "unit fast: reqc8\n");
        for (int it = 0; it < 2000000 && !bad; it++) { /* rsh32 / shf32 */
            const int x = it < 6 ? (int[6]){INT_MIN, INT_MAX, 0, 1, -1, -(1 << 30)}[it] : (int)(uint32_t)rng() >> (rng() % 31);
            const int s = (int)rin(0, 70);
            bad |= rsh32(x, s) != rsh(x, s);
            const int k = (int)rin(1, 30), xl = x >> (k + 1);
            bad |= shf32(xl, -k) != shf(xl, -k);
        }
        if (bad) fprintf(stderr, "unit fast: rsh32/shf32\n");
        for (int it = 0; it < 4000000 && !bad; it++) { /* gfin32 */
            const int C = it < 8 ? (int[8]){INT_MIN, INT_MAX, 0, 1, -1, 1 << 30, -(1 << 30), 65535}[it]
                                 : (int)(uint32_t)rng() >> (rng() % 31);
            const int gexp = (int)rin(-5, 25), j = (int)rin(-70, 45), e = j - gexp;
            const int gclip = (rng() & 1) ? 32767 : (int)rin(0, 70000);
            if (gfin32(C, j, gclip) != gfinal(gterm(C, e, gexp), gclip)) {
                fprintf(stderr, "unit fast: gfin32 C %d j %d gclip %d\n", C, j, gclip);
                bad = 1;
            }
        }
        bad |= rdiv80((uint32_t)e0, 0) != 0;
        for (int it = 0; it < 4000000 && !bad; it++) { /* gfin_hi: every j <= -2, the row and column split of m */
            const int C = it < 8 ? (int[8]){INT_MIN, INT_MAX, 0, 1, -1, 1 << 30, -(1 << 30), 65535}[it & 7]
                                 : (int)(uint32_t)rng() >> (rng() % 31);
            const int j = it < 4096 ? -2 - (it >> 3) % 48 : (int)rin(-70, -2), t = -2 - j, tr = (int)rin(0, t);
            const int gclip = (rng() & 1) ? 32767 : (int)rin(0, 70000);
            const int m = (int)nh_srl(nh_srl(NH_GFIN_M0, tr), t - tr);
            if (gfin_hi(C, m, 32768 - gclip, 32768 + gclip) - 32768 != gfin32(C, j, gclip)) {
                fprintf(stderr, "unit fast: gfin_hi C %d j %d gclip %d\n", C, j, gclip);
                bad = 1;
            }
        }
        for (int it = 0; it < 4000000 && !bad; it++) { /* shf_hi: |C| 2^(cap+1) < 2^31, j <= cap */
            const int cap = (int)rin(0, 16), b = (int)rin(0, 30 - cap), j = cap - (int)rin(0, 60), t = cap - j, tr = (int)rin(0, t);
            const int C = (it % 5 ? (int)rin(0, (1LL << b) - 1) : (1 << b) - 1) * ((rng() & 1) ? 1 : -1);
            if (shf_hi(C * -(1 << (cap + 1)), nh_sra(nh_sra(INT_MIN, tr), t - tr)) != shf(C, -j)) {
                fprintf(stderr, "unit fast: shf_hi C %d j %d cap %d\n", C, j, cap);
                bad = 1;
            }
        }
        for (int it = 0; it < 4000000 && !bad; it++) { /* q8_hi: every block exponent at or above the entry's own */
            const int s = it < 70000 ? it : (int)rin(0, (1 << 25) - 1), c = s ? reqc8(s) : -6;
            for (int k = c; k <= 25 && !bad; k++) bad |= q8_hi(s, q8_mul(k)) != shf32(s, k);
            bad |= q8_hi(0, q8_mul(INT_MIN)) != 0;
            if (bad) fprintf(stderr, "unit fast: q8_hi s %d\n", s);
        }
        for (int it = 0; it < 3000000 && !bad; it++) { /* cut_q against the general requantization */
            const int bits = (int)rin(0, 47), e = (int)rin(-80, 40);
            const int64_t v = it < 4 ? (int64_t[4]){1, -1, (1LL << 47) - 1, -((1LL << 47) - 1)}[it]
                                     : (int64_t)(rng() & ((1ULL << bits) - 1)) * ((rng() & 1) ? -1 : 1);
            const int pk = cut_pack(v, e);
            if (!v) {
                bad |= cut_q(pk, e) != 0 || cut_q(pk, INT_MIN) != 0;
                continue;
            }
            const int c = req_cand(v, e, Q8, 7);
            for (int E = c; E <= c + 40 && !bad; E++) bad |= cut_q(pk, E) != shf(v, E - e);
            if (bad) fprintf(stderr, "unit fast: cut_q v %lld e %d\n", (long long)v, e);
        }
        for (int it = 0; it < 6000000 && !bad; it++) { /* the common-grid GELU and the cut products */
            const int g0 = -30 + it % 15, bits = (int)rin(0, 30);
            int u = (int)(rng() & ((1u << bits) - 1)) * ((rng() & 1) ? -1 : 1);
            if (it % 4 == 0) { /* around the clip |u| 2^g0 S2 = B_G */
                const int64_t w = (int64_t)(2.5017 * (double)(1LL << -g0)) + rin(-40, 40);
                u = w < (1LL << 30) ? (int)w * ((rng() & 1) ? -1 : 1) : u;
            }
            const unsigned S = (unsigned)S2_G << (32 + g0);
            int E, fe, c1 = 0, c2 = 0;
            nh_i64 fv;
            const int x = req30(u, u ? g0 : 0, &E);
            gelu_fwd30(x, E, &fv, &fe);
            const int F = gelu_F(u, S), D = gelu_Dg(u, S, -16 - g0);
            if (D != gelu_D30(x, E) || (u && (int64_t)u * F != shf(fv, (g0 - 17) - (E - 17)))) {
                fprintf(stderr, "unit fast: common-grid GELU u %d g0 %d\n", u, g0);
                bad = 1;
                break;
            }
            /* forward entry u F 2^(g0-17), derivative entry C D 2^e: the same candidate, and the same Q8 value at every
             * exponent from it */
            const int C = (int)rv31(), e = (int)rin(-60, 10), pf = cut_prod(u, F * 8192, 13, g0 - 17, &c1), pd = cut_prod(C, D * 4096, 12, e, &c2);
            const int64_t vf = (int64_t)u * F, vd = (int64_t)C * D;
            bad |= vf ? c1 != req_cand(vf, g0 - 17, Q8, 7) : (pf != 0 || c1 != INT_MIN);
            bad |= vd ? c2 != req_cand(vd, e, Q8, 7) : (pd != 0 || c2 != INT_MIN);
            for (int k = 0; k <= 12 && !bad; k++) {
                if (vf) bad |= cut_q(pf, c1 + k) != shf(vf, c1 + k - (g0 - 17));
                if (vd) bad |= cut_q(pd, c2 + k) != shf(vd, c2 + k - e);
            }
            if (bad) fprintf(stderr, "unit fast: cut_prod u %d g0 %d C %d e %d\n", u, g0, C, e);
        }
        for (int it = 0; it < 3000000 && !bad; it++) { /* rdiv_s: both signs, ties included */
            int64_t b = it % 4 == 0 ? (int64_t)rin(1, 64) : (int64_t)(rng() >> (rng() % 62 + 2)) + 1;
            int64_t a = (int64_t)(rng() >> (rng() % 62 + 2));
            if (it % 5 == 0 && b < (1LL << 40)) a = (a % 1000) * b + (it % 3 == 0 ? b / 2 : 0); /* exact multiples, half ties */
            if (rng() & 1) a = -a;
            if (rdiv_s(a, b, nh_rinv(b)) != rdiv_(a, b)) {
                fprintf(stderr, "unit fast: rdiv_s a %lld b %lld\n", (long long)a, (long long)b);
                bad = 1;
            }
        }
        for (int it = 0; it < 3000000 && !bad; it++) { /* cut_pack: every requantization shift at or above the candidate */
            const int bits = (int)rin(0, 47);
            int64_t v = it < 4 ? (int64_t[4]){1, -1, (1LL << 47) - 1, -((1LL << 47) - 1)}[it]
                               : (int64_t)(rng() & ((1ULL << bits) - 1)) * ((rng() & 1) ? -1 : 1);
            const int e = (int)rin(-80, 40), pk = cut_pack(v, e);
            if (!v) {
                bad |= pk != 0;
                continue;
            }
            const int b = bl64((uint64_t)(v < 0 ? -v : v)), dv = cut_e(pk) - e;
            bad |= pk == 0 || cut_v(pk) < -512 || cut_v(pk) > 511;
            bad |= cut_e(pk) + bl64((uint64_t)(cut_v(pk) < 0 ? -cut_v(pk) : cut_v(pk))) < e + b; /* never below */
            for (int s = b - 7; s <= b + 40 && !bad; s++)
                if (shf32(cut_v(pk), s - dv) != shf(v, s)) {
                    fprintf(stderr, "unit fast: cut_pack v %lld e %d s %d\n", (long long)v, e, s);
                    bad = 1;
                }
        }
        { /* the fused linear-layer helpers against the compositions they replace */
            auto rv64 = [&](int maxbits) -> int64_t { /* a random value of a random bit length, either sign */
                const int bits = (int)rin(0, maxbits);
                const int64_t v = (int64_t)(rng() & ((bits ? (1ULL << bits) : 1ULL) - 1));
                return (rng() & 1) ? -v : v;
            };
            for (int it = 0; it < 4000000 && !bad; it++) { /* asum_cb */
                int C = it % 7 == 0 ? 0 : (int)rv64(31), b = it % 5 == 0 ? 0 : (int)rv64(15);
                if (it < 4) C = (int[4]){INT_MIN + 1, INT_MAX, 1, -1}[it];
                const int X = (int)rin(-90, 40);
                nh_i64 v0, v1;
                int e0, e1;
                asum2(C, C ? X : 0, b, -16, &v0, &e0);
                asum_cb(C, X, b, &v1, &e1);
                if (v0 != v1 || e0 != e1) {
                    fprintf(stderr, "unit fused: asum_cb C %d X %d b %d\n", C, X, b);
                    bad = 1;
                }
            }
            for (int it = 0; it < 4000000 && !bad; it++) { /* req30 = gelu_in; gelu_fwd30 / gelu_D30 after it */
                int64_t u = rv64(47);
                if (it % 3 == 0) { /* values that round up to 2^30 at their shift */
                    const int s = (int)rin(1, 16);
                    u = (((1LL << 30) - 1) << s) + (int64_t)rin(0, (1LL << s) - 1);
                    if (rng() & 1) u = -u;
                }
                const int ue = (int)rin(-90, 30);
                nh_i64 x0, fv0, fv1;
                int E0, E1, fe0, fe1;
                gelu_in(u, ue, &x0, &E0);
                const int x1 = req30(u, ue, &E1);
                gelu_fwd(u, ue, &fv0, &fe0);
                gelu_fwd30(x1, E1, &fv1, &fe1);
                if (x0 != x1 || E0 != E1 || fv0 != fv1 || fe0 != fe1 || gelu_Du(u, ue) != gelu_D30(x1, E1)) {
                    fprintf(stderr, "unit fused: req30/gelu u %lld ue %d\n", (long long)u, ue);
                    bad = 1;
                }
            }
            for (int E = -60; E <= 20 && !bad; E++) /* gelu_D30 / gelu_fwd30 on dense x around the uu = B_G edge */
                for (int it = 0; it < 40000 && !bad; it++) {
                    /* the x with |x 2^E| about 2.5 (uu near B_G) */
                    int64_t xs = E <= 0 ? (-E < 31 ? (5LL << -E) / 2 : (int64_t)Q30) : 2;
                    if (xs > Q30) xs = Q30;
                    int x = (int)(it % 2 ? rin(-xs - 64, xs + 64) : rin(-Q30, Q30));
                    if (x > Q30) x = (int)Q30;
                    if (x < -Q30) x = -(int)Q30;
                    nh_i64 L, w, uu, fv1;
                    int fe1;
                    gelu_parts(x, E, &L, &w, &uu);
                    const nh_i64 fv0 = (nh_i64)x * (65536 + L);
                    gelu_fwd30(x, E, &fv1, &fe1);
                    if (fv0 != fv1 || (fv0 ? E - 17 : 0) != fe1 || gelu_D(x, E) != gelu_D30(x, E)) {
                        fprintf(stderr, "unit fused: gelu x %d E %d\n", x, E);
                        bad = 1;
                    }
                }
            for (int it = 0; it < 4000000 && !bad; it++) { /* req8_cut */
                int64_t v = rv64(60);
                if (!v) v = 1;
                const int e = (int)rin(-90, 40);
                int cand;
                const int pk = req8_cut(v, e, &cand);
                if (cand != req_cand(v, e, Q8, 7) || pk != cut_pack(v, e)) {
                    fprintf(stderr, "unit fused: req8_cut v %lld e %d\n", (long long)v, e);
                    bad = 1;
                }
            }
            for (int it = 0; it < 4000000 && !bad; it++) { /* req_cand32 */
                int v = (int)rv64(31);
                if (!v) v = it & 1 ? 1 : INT_MIN + 1;
                const int e = (int)rin(-90, 40), k = it % 3; /* Q8, Q16, Q30 */
                const int64_t Q = k == 0 ? Q8 : (k == 1 ? Q16 : Q30);
                const int bq = k == 0 ? 7 : (k == 1 ? 15 : 30);
                if (req_cand32(v, e, (int)Q, bq) != req_cand(v, e, Q, bq)) {
                    fprintf(stderr, "unit fused: req_cand32 v %d e %d\n", v, e);
                    bad = 1;
                }
            }
        }
        printf("%s unit fast paths (iexp_nx on every argument, rdiv80 exhaustive on a Z grid, reqc8, rsh32/shf32, gfin32, cut_pack, rdiv_s; fused asum_cb, req30, gelu_fwd30, gelu_D30, req8_cut, req_cand32; multiply-high gfin_hi, shf_hi, q8_hi, cut_q, gelu_F, gelu_Dg, cut_prod)\n",
               bad ? "FAIL" : "PASS");
        fails += bad;
    }
    { /* the engine's chunk alignment forms against shift(p, s): the row-only form for every window
       * Wd in [-12, 12] and row offset ta in [0, 48] (s = ta - Wd in [-12, 60]) on every p in [-4096, 4096] and every
       * power-of-two boundary in |p| <= 2^21; the rank-1 form with clamped shifts for tb in [0, 40] and far beyond. As in the
       * engine, |p| 2^max(Wd, 0) < 2^29 (at least two chunks), or < 2^30 with ta = 0 (one chunk) */
        std::vector<int> pv;
        for (int p = -4096; p <= 4096; p++) pv.push_back(p);
        for (int k = 12; k <= 21; k++)
            for (int dd = -2; dd <= 2; dd++) {
                if ((1 << k) + dd <= (1 << 21)) pv.push_back((1 << k) + dd);
                if ((1 << k) - dd <= (1 << 21)) pv.push_back(-(1 << k) + dd);
            }
        pv.push_back(1 << 21);
        pv.push_back(-(1 << 21));
        std::vector<int> pb; /* boundary subset for the rank-1 sweep */
        for (int k = 0; k <= 21; k++)
            for (int dd = -1; dd <= 1; dd++) {
                pb.push_back((1 << k) + dd);
                pb.push_back(-(1 << k) - dd);
            }
        const int tbs[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20, 21, 22, 23, 29, 30, 31, 32, 33, 40, 100, 1 << 20, 1 << 28};
        int bad = 0;
        long long nchk = 0, ncol = 0;
        for (int W = -12; W <= 12 && !bad; W++) {
            std::vector<int> P, TA, TB, WD;
            for (int ta = 0; ta <= 48; ta++) {
                const int lim = 1 << ((ta ? 29 : 30) - (W > 0 ? W : 0));
                for (int p : pv)
                    if (p < lim && -p < lim) P.push_back(p), TA.push_back(ta), TB.push_back(0), WD.push_back(W);
                for (int tb : tbs)
                    for (int p : pb)
                        if (p < lim && -p < lim && p <= (1 << 21) && -p <= (1 << 21))
                            P.push_back(p), TA.push_back(ta), TB.push_back(tb), WD.push_back(W);
            }
            std::vector<int> orow(P.size()), or1(P.size()), ocol(P.size());
            if (nbg_unit_align2((int)P.size(), P.data(), TA.data(), TB.data(), WD.data(), orow.data(), or1.data(), ocol.data()))
                bad = 1;
            const int P1 = 1 + (W > 0 ? W : 0);
            for (size_t i = 0; i < P.size() && !bad; i++) {
                int64_t rr = TB[i] ? orow[i] : shf(P[i], TA[i] - W);         /* row form: only tb = 0 rows */
                int64_t r1 = shf(P[i], (int)((int64_t)TA[i] + TB[i] - W > 80 ? 80 : TA[i] + TB[i] - W));
                int64_t rc = TB[i] <= P1 ? r1 : ocol[i];                     /* column form: tb <= P + 1 */
                if (orow[i] != rr || or1[i] != r1 || ocol[i] != rc) {
                    fprintf(stderr, "align2: p %d ta %d tb %d Wd %d: row %d (want %lld), rank-1 %d, column %d (want %lld)\n",
                            P[i], TA[i], TB[i], W, orow[i], (long long)rr, or1[i], ocol[i], (long long)r1);
                    bad = 1;
                }
                ncol += TB[i] <= P1;
            }
            nchk += (long long)P.size();
        }
        printf("%s unit chunk alignment forms (row-only, rank-1 and column form; %lld cases, %lld with tb <= P+1)\n",
               bad ? "FAIL" : "PASS", nchk, ncol);
        fails += bad;
        int lb = nbg_unit_layout();
        printf("%s unit shared-memory layout (copies, ldmatrix, parameter rings, park: one wavefront per phase)\n",
               lb ? "FAIL" : "PASS");
        fails += lb != 0;
    }
    { /* attention: the fragment permutation and register-A products on both kernel paths; the signed reciprocal
       * division of the forward output rdiv(C 2^32, Z) */
        for (int kp = 0; kp < 2; kp++) {
            const int k = kp ? NBG_KERNEL_TC : NBG_KERNEL_DP4A, rc = nbg_unit_attn(k);
            printf("%s unit attention fragments (permuted rows, C -> A fragment reuse, register-A products; %s path)\n",
                   rc == 2 ? "SKIP" : (rc ? "FAIL" : "PASS"), kname(k));
            fails += rc != 0 && rc != 2;
        }
        int bad = 0;
        for (int it = 0; it < 2000000 && !bad; it++) {
            const int64_t C = it < 6 ? (int64_t[6]){0, 1, -1, (1 << 30), -(1 << 30), -3}[it] : rin(-(1LL << 30), 1LL << 30);
            const int64_t Z = it % 4 == 0 ? rin(65554, 1LL << 20) : (it % 4 == 1 ? (int64_t)2 * rin(32777, 1LL << 29)
                                                                                : rin(65554, (1LL << 31) - 1));
            const int64_t a = it % 8 == 5 ? -(Z / 2) * (2 * rin(0, 1000) + 1) : C * ((int64_t)1 << 32); /* ties too */
            bad |= rdiv_inv_s(a, Z, nh_rinv(Z)) != rdiv_(a, Z);
        }
        printf("%s unit rdiv_inv_s (signed numerators below 2^62, row sums Z < 2^31, ties)\n", bad ? "FAIL" : "PASS");
        fails += bad;
    }
    { /* the short forms of dS and delta against the exact ones, on cases built around every boundary */
        int bad = 0, sure = 0, unsure = 0, wrong = 0;
        /* delta: every shift of the short form's range, the largest operands and random ones */
        for (int dl = 0; dl <= 15; dl++)
            for (int it = 0; it < 20000; it++) {
                const int P = it < 4 ? 32768 : (int)rin(0, 32768) >> (int)rin(0, 15);
                const int a = it < 2 ? (it ? -1 : 1) * ((1 << 28) - 1) : (int)(rin(-(1 << 28) + 1, (1 << 28) - 1) >> rin(0, 27));
                bad |= 2 * nh_dhalf(P, a, 15 - dl) != shf((nh_i64)P * a, dl - 16);
            }
        const int b1 = bad;
        /* dS16: X = the exact dP - delta in units of 2^eb; chosen so that P X is a rounding tie (v + 1/2) 2^r plus a
         * small offset, for every r, or at random; the delta then follows from a random dP */
        for (int it = 0; it < 6000000; it++) {
            const int P = it % 11 == 0 ? (int)rin(0, 3) : 1 + ((int)rin(0, 32767) >> (int)rin(0, 14)), dl = (int)rin(0, 17);
            const int r = (int)rin(33, 76), Edo = (int)rin(-60, 20), Ev = (int)rin(-40, 10), eb = Edo + Ev - 31;
            const int a = it % 13 == 0 ? 0 : (int)(rin(-(1 << 28) + 1, (1 << 28) - 1) >> rin(0, 24));
            nh_i64 X;
            if (it % 4 && P) {
                const int vb = imin(15, 61 - r); /* (2 v + 1) 2^(r - 1) below 2^62 */
                if (vb < 0) continue;
                const nh_i64 v = rin(-((1LL << vb) - 1), (1LL << vb) - 1);
                const nh_i64 lim = 1LL << rin(0, 40), off = it % 4 == 1 ? rin(-2, 2) : rin(-lim, lim);
                X = (2 * v + 1) * (1LL << (r - 1)) / P + off;
            } else {
                X = rin(-(1LL << 60), 1LL << 60) >> rin(0, 59);
            }
            const nh_i64 nD = X - (nh_i64)a * (1LL << (31 - dl));
            if (nD <= -(1LL << 60) || nD >= (1LL << 60)) continue;
            const int Mb = nD ? eb + bl64((nh_u64)(nD < 0 ? -nD : nD)) : NH_MNONE, Eds = r - 18 + eb;
            int E, t, s, kap, sus = 0;
            const nh_i64 w = nh_dsw(P, a, eb + 31 - dl, nD, eb, Mb, &E);
            if (w && nh_reqc16(w, E - 18) > Eds) continue; /* not a tile with this entry */
            const int ev = (int)nh_shf64(w, Eds + 18 - E);
            nh_i64 nd, hf;
            if (!nh_ds16p(0, Edo, Ev, Eds, nD, &t, &s, &kap, &nd, &hf)) {
                bad = 1;
                continue;
            }
            const int v = nh_ds16f(P, a, t + (Ev - dl), s, kap, nd, hf, &sus);
            if (sus) {
                unsure++;
                wrong += v != ev;
            } else {
                sure++;
                bad |= v != ev;
            }
        }
        bad |= sure < 100000 || unsure < 1000 || !wrong; /* both outcomes, and ties the short form alone would miss */
        const int b2 = bad;
        /* the range of nh_ds16p and empty rows */
        for (int r = 0; r < 120; r++) {
            int t, s, kap;
            nh_i64 nd, hf;
            const int ok = nh_ds16p(0, -10, -5, r - 18 - 46, 12345, &t, &s, &kap, &nd, &hf);
            bad |= ok != (r >= 33 && r <= 76) || (ok && (s < 0 || s > 30 || t + (-5 - 17) < 0 || t - 5 > 30));
            int sus = 0;
            bad |= !nh_ds16p(1, -(1 << 28), -5, r, 0, &t, &s, &kap, &nd, &hf) || nh_ds16f(777, 0, t, s, kap, nd, hf, &sus) || sus;
        }
        /* the req candidate bracket: |P X| around 32512.5 2^q (both signs), where the candidate steps, and at random */
        int closed = 0, open = 0;
        for (int it = 0; it < 4000000; it++) {
            const int P = 1 + ((int)rin(0, 32767) >> (int)rin(0, 14)), dl = (int)rin(0, 17), eb = (int)rin(-90, 10);
            const int a = it % 13 == 0 ? 0 : (int)(rin(-(1 << 28) + 1, (1 << 28) - 1) >> rin(0, 24));
            nh_i64 X;
            if (it % 4) {
                const nh_i64 lim = 1LL << rin(0, 44), off = it % 4 == 1 ? rin(-2, 2) : rin(-lim, lim);
                X = 65025 * (1LL << rin(0, 46)) / P * (it & 8 ? -1 : 1) + off;
            } else {
                X = rin(-(1LL << 60), 1LL << 60) >> rin(0, 59);
            }
            const nh_i64 nD = X - (nh_i64)a * (1LL << (31 - dl));
            if (nD <= -(1LL << 60) || nD >= (1LL << 60)) continue;
            const int Mb = nD ? eb + bl64((nh_u64)(nD < 0 ? -nD : nD)) : NH_MNONE;
            int E, lo, hi;
            const nh_i64 w = nh_dsw(P, a, eb + 31 - dl, nD, eb, Mb, &E);
            const int hh = nh_dshi(P, a, 17 - dl, nD >> 14);
            nh_dscand(hh > 0 ? hh : 0, hh < 0 ? hh : 0, eb, &lo, &hi);
            if (!w) {
                bad |= lo != NH_MNONE;
                continue;
            }
            const int c = nh_reqc16(w, E - 18);
            bad |= lo > c || hi < c;
            if (lo == hi) closed++;
            else open++;
        }
        bad |= closed < 100000 || open < 1000;
        const int b3 = bad;
        for (int it = 0; it < 2000000; it++) {
            const int C = it < 4 ? (int[4]){1 << 30, -(1 << 30), 1, -1}[it] : (int)(rin(-(1LL << 30), 1LL << 30) >> rin(0, 30));
            const int X = (int)rin(-100, 100);
            if (C) bad |= nh_reqc30(C, X) != req_cand(C, X, Q30, 30);
        }
        printf("%s unit attention short forms (delta%s; dS16: %d sure, %d left to the exact form, %d of them needed it%s; dS "
               "exponent brackets: %d closed, %d open%s; Q30 candidate%s)\n",
               bad ? "FAIL" : "PASS", b1 ? " FAIL" : "", sure, unsure, wrong, b2 != b1 ? " FAIL" : "", closed, open,
               b3 != b2 ? " FAIL" : "", bad != b3 ? " FAIL" : "");
        fails += bad;
    }
    { /* every attention variant on the trace and the profile-R vectors, byte for byte: P recomputed or stored (one and
       * two attempts per group), each with the 64-bit logit form and the exact form of dS and delta forced */
        const char *names[2] = {"trace", "R"}, *pinned[2] = {NBG_VECTORS_TRACE, NBG_VECTORS_R};
        const char *cfg[5][3] = {{"0", "0", "0"}, {"0", "1", "1"}, {"2", "1", "0"}, {"1", "0", "0"}, {"1", "0", "1"}};
        /* NBG_ATTN_P, NBG_ATTN_T64, NBG_ATTN_EXACT */
        const char *op = getenv("NBG_ATTN_P"), *ot = getenv("NBG_ATTN_T64"), *ox = getenv("NBG_ATTN_EXACT");
        char *sp = op ? strdup(op) : NULL, *st = ot ? strdup(ot) : NULL, *sx = ox ? strdup(ox) : NULL;
        for (int kp = 0; kp < 2; kp++) {
            const int k = kp ? NBG_KERNEL_TC : NBG_KERNEL_DP4A;
            if (nbg_unit_attn(k) == 2) continue; /* path not available */
            for (int i = 0; i < 5; i++) {
                setenv("NBG_ATTN_P", cfg[i][0], 1);
                setenv("NBG_ATTN_T64", cfg[i][1], 1);
                setenv("NBG_ATTN_EXACT", cfg[i][2], 1);
                int bad = 0;
                char err[1000] = "";
                for (int v = 0; v < 2 && !bad; v++) {
                    char *txt = nbg_gen_vectors(names[v], NULL, 0, k, err, sizeof err);
                    bad = !txt || strcmp(txt, pinned[v]);
                    if (txt && bad) nbg_first_diff(txt, pinned[v], err, sizeof err);
                    free(txt);
                }
                printf("%s unit attention vectors (%s path, stored-P group %s, %s logits, %s dS and delta)%s%s\n",
                       bad ? "FAIL" : "PASS", kname(k), cfg[i][0], cfg[i][1][0] == '1' ? "64-bit" : "32-bit",
                       cfg[i][2][0] == '1' ? "exact" : "short", bad ? ": " : "", bad ? err : "");
                fails += bad;
            }
        }
        if (sp) setenv("NBG_ATTN_P", sp, 1); else unsetenv("NBG_ATTN_P");
        if (st) setenv("NBG_ATTN_T64", st, 1); else unsetenv("NBG_ATTN_T64");
        if (sx) setenv("NBG_ATTN_EXACT", sx, 1); else unsetenv("NBG_ATTN_EXACT");
        free(sp);
        free(st);
        free(sx);
    }
    { /* the branch-free attention forms against the general helpers */
        int bad = 0;
        for (int64_t nx = 0; nx <= 40LL * 65536 && !bad; nx++) bad |= nh_iexp32((unsigned)nx) != iexp_(-nx);
        { /* nh_prow / nh_pq against rdiv: every ex on row sums around each power of two, small sums and the top of the
           * range; then the only candidates for a tight rounding margin, Z dividing ex 2^16 + c for c in [-2, 2], at
           * every ex above 2^16 (all cofactors) and random pairs */
            std::vector<uint32_t> zs;
            for (int k = 16; k <= 31; k++)
                for (int dd = -40; dd <= 40; dd++) {
                    const int64_t z = ((int64_t)1 << k) + dd;
                    if (z >= 65554 && z < ((int64_t)1 << 31)) zs.push_back((uint32_t)z);
                }
            for (uint32_t z = 65554; z < 65700; z++) zs.push_back(z);
            for (uint32_t z : zs) {
                uint32_t R;
                int sh;
                nh_prow(z, &R, &sh);
                for (int ex = 0; ex <= 65554 && !bad; ex++) bad |= nh_pq(ex, R, sh) != rdiv_((int64_t)ex * 32768, z);
            }
            for (int ex = 65536; ex <= 65554; ex++)
                for (int c = -2; c <= 2; c++) {
                    const int64_t v = (int64_t)ex * 65536 + c;
                    for (int64_t f = 2; f <= v / 65554 && !bad; f++)
                        if (v % f == 0 && v / f < ((int64_t)1 << 31)) {
                            uint32_t R;
                            int sh;
                            nh_prow((uint32_t)(v / f), &R, &sh);
                            bad |= nh_pq(ex, R, sh) != rdiv_((int64_t)ex * 32768, v / f);
                        }
                }
            for (int it = 0; it < 3000000 && !bad; it++) {
                const uint32_t z = (uint32_t)rin(65554, (1LL << rin(17, 31)) - 1);
                const int ex = (int)rin(it % 4 ? 0 : 65000, 65554);
                uint32_t R;
                int sh;
                nh_prow(z, &R, &sh);
                bad |= nh_pq(ex, R, sh) != rdiv_((int64_t)ex * 32768, z);
            }
            printf("%s unit nh_pq (P = rdiv(ex 2^15, Z) as one high product)\n", bad ? "FAIL" : "PASS");
        }
        int b1 = bad;
        for (int t = -70; t <= 70; t++)
            for (int it = 0; it < 20000; it++) {
                const int S = it < 8 ? (int[8]){0, 1, -1, (1 << 20) - 1, -(1 << 20) + 1, 3, -3, 1 << 19}[it] : (int)rin(-(1 << 20) + 1, (1 << 20) - 1) >> (int)rin(0, 19);
                bad |= nh_x16(S, t) != q16l(S, t - 16);
                if (t <= 10) bad |= nh_x32(S, 10 - t) != q16l(S, t - 16);
            }
        int b2 = bad;
        for (int it = 0; it < 4000000; it++) {
            const int bits = (int)rin(0, 61), s = (int)rin(-70, 70);
            const int64_t x = it % 50 == 0 ? 0 : rin(-(1LL << bits), (1LL << bits) - 1);
            const int bl = bl64((uint64_t)(x < 0 ? -x : x));
            if (s < -62 || (x && s < 0 && bl - s > 62)) continue; /* outside nh_shf64's domain (and shf's: a left
                                                                     * shift by 64 or more) */
            bad |= nh_shf64(x, s) != shf(x, s);
            if (bits <= 29 && !(x && s < 0 && bl - s > 30)) bad |= nh_shf32((int)x, s) != shf(x, s);
        }
        int b3 = bad;
        for (int it = 0; it < 4000000; it++) {
            const int P = it % 7 == 0 ? 0 : (int)rin(0, 32768);
            const int a = it % 5 == 0 ? 0 : (int)(rin(-(1LL << 27), (1LL << 27)) >> rin(0, 27));
            const int64_t D = it % 6 == 0 ? 0 : (int64_t)(rin(-(1LL << 59), 1LL << 59) >> rin(0, 59));
            const int ea = (int)rin(-120, 40), eb = ea + (int)rin(-80, 80);
            int E;
            const int64_t w = nh_dsw(P, a, ea, -D, eb, D ? eb + bl64((uint64_t)(D < 0 ? -D : D)) : NH_MNONE, &E);
            nh_i64 uv;
            int ue;
            asum2(a, ea, -D, eb, &uv, &ue);
            bad |= w != (int64_t)P * uv || (w && E != ue);
            if (w) bad |= nh_reqc16(w, E - 18) != req_cand(w, E - 18, Q16, 15);
        }
        printf("%s unit attention element forms (iexp32 exhaustive%s, x16%s, shf32/64%s, dS and its req candidate%s)\n",
               bad ? "FAIL" : "PASS", b1 ? " FAIL" : "", b2 != b1 ? " FAIL" : "", b3 != b2 ? " FAIL" : "", bad != b3 ? " FAIL" : "");
        fails += bad;
    }
    return fails ? 1 : 0;
}

/* Samples the SM clock every 20 ms while nbg_bench_active is set (NVML, loaded at run time; nothing without it). */
struct ClkSampler {
    typedef int (*fn_init)(void);
    typedef int (*fn_dev)(unsigned, void **);
    typedef int (*fn_clk)(void *, int, unsigned *);
    void *lib = NULL, *dev = NULL;
    fn_clk clk = NULL, maxclk = NULL;
    volatile int stop = 0;
    unsigned long long sum = 0;
    unsigned n = 0, lo = 0, hi = 0, maxc = 0;
    pthread_t th;
    int on = 0;
    static void *loop(void *p) {
        ClkSampler *s = (ClkSampler *)p;
        while (!s->stop) {
            unsigned c = 0;
            if (nbg_bench_active && !s->clk(s->dev, 1 /* SM */, &c)) {
                s->sum += c;
                s->n++;
                s->lo = s->n == 1 || c < s->lo ? c : s->lo;
                s->hi = c > s->hi ? c : s->hi;
            }
            struct timespec ts = {0, 20 * 1000 * 1000};
            nanosleep(&ts, NULL);
        }
        return NULL;
    }
    int start() {
        lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (!lib) return 0;
        fn_init init = (fn_init)dlsym(lib, "nvmlInit_v2");
        fn_dev getdev = (fn_dev)dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
        clk = (fn_clk)dlsym(lib, "nvmlDeviceGetClockInfo");
        maxclk = (fn_clk)dlsym(lib, "nvmlDeviceGetMaxClockInfo");
        if (!init || !getdev || !clk || !maxclk || init() || getdev(0, &dev) || maxclk(dev, 1, &maxc)) return 0;
        on = !pthread_create(&th, NULL, loop, this);
        return on;
    }
    void reset() { sum = n = lo = hi = 0; }
    void finish() {
        if (!on) return;
        stop = 1;
        pthread_join(th, NULL);
    }
};

static int cmd_gemmbench(int argc, char **argv) {
    int iters = argc > 2 ? atoi(argv[2]) : 10;
    double peak = argc > 3 ? atof(argv[3]) : 242.5;
    /* the production products of a batch of 8 S6 attempts with their real layouts (R, N, K, cz, alignment form, B per
     * attempt) on every tile configuration; "fc2 forward" and "fc1 dX" have split weights in production (column form) */
    struct Shape { const char *name; int R, N, K, cz, rk, bper; };
    static const Shape shapes[] = {
        {"qkv forward", 1024, 3072, 1024, 0, 0, 0},
        {"fc1 forward (and its recomputation)", 1024, 4096, 1024, 0, 0, 0},
        {"head pass 1 and 2", 1024, 64128, 1024, 0, 0, 0},
        {"o forward, o dX", 1024, 1024, 1024, 64, 0, 0},
        {"fc2 forward, fc1 dX (K 4096)", 1024, 1024, 4096, 64, 0, 0},
        {"qkv dX (K 3072)", 1024, 1024, 3072, 64, 0, 0},
        {"fc2 dX main product", 1024, 4096, 1024, 64, 0, 0},
        {"head dX", 1024, 1024, 64128, 128, 0, 0},
        {"o dW", 1024, 1024, 1024, 128, 1, 1},
        {"qkv dW", 1024, 3072, 1024, 128, 1, 1},
        {"fc1 dW, fc2 dW (trunk or expert)", 2048, 1024, 1024, 128, 1, 1},
        {"head dW", 1024, 64128, 1024, 128, 1, 1},
        {"o dW with one shared B (control for per-attempt B)", 1024, 1024, 1024, 128, 1, 0},
    };
    const int nsh = (int)(sizeof shapes / sizeof shapes[0]), nz = 8;
    const int ncfg = (int)nbg_gemm_bench(-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL, NULL);
    int fails = 0;
    const int kernel = env_kernel() ? env_kernel() : nbg_auto_kernel(0);
    const int only = argc > 4 ? atoi(argv[4]) : -1; /* one shape only */
    ClkSampler clk;
    if (clk.start())
        printf("SM clock sampled during the timed runs; the percentages at that clock use the peak %.1f TOPS at %u MHz\n", peak, clk.maxc);
    for (int s = 0; s < nsh; s++) {
        const Shape &h = shapes[s];
        if (only >= 0 && s != only) continue;
        printf("%2d %s: %d x (%d x %d x %d), cz %d, %s%s (%s path)\n", s, h.name, nz, h.R, h.N, h.K, h.cz,
               h.rk ? "rank 1" : "row-only", h.bper ? ", B per attempt" : "", kname(kernel));
        uint32_t ref = 0;
        int have = 0;
        for (int c = 0; c < ncfg; c++) {
            uint32_t ck = 0;
            const char *nm = "";
            clk.reset();
            double ms = nbg_gemm_bench(c, kernel, h.R, h.N, h.K, h.cz, h.rk, nz, h.bper, iters, &ck, &nm);
            if (ms < 0) continue; /* configuration not applicable */
            const double tops = 2.0 * h.R * h.N * (double)h.K * nz / (ms * 1e-3) / 1e12;
            const char *flag = "";
            if (!have) {
                ref = ck;
                have = 1;
            } else if (ck != ref) {
                flag = "  CHECKSUM DIFFERS";
                fails++;
            }
            char at[96] = "";
            if (clk.n && clk.maxc) {
                const double f = (double)clk.sum / clk.n;
                snprintf(at, sizeof at, ", %5.1f%% at %.0f MHz (%u-%u)", 100 * tops / (peak * f / clk.maxc), f, clk.lo, clk.hi);
            }
            printf("  %-36s %9.3f ms %8.1f TOPS %5.1f%%%s%s\n", nm, ms, tops, 100 * tops / peak, at, flag);
            fflush(stdout);
        }
    }
    clk.finish();
    return fails ? 1 : 0;
}

/* Issue interval of the integer instructions, alone and mixed: whether the shift/logic/add pipe and the multiply pipe
 * each take one warp instruction every two cycles, and whether they run side by side. */
static int cmd_pipebench(void) {
    ClkSampler clk;
    const int on = clk.start(), n = (int)nbg_pipe_bench(-1, NULL, NULL);
    int fails = 0;
    printf("%-46s %10s %9s %14s %12s\n", "operation", "ns/step", "MHz", "cycles/step", "cycles/op");
    for (int op = 0; op < n; op++) {
        const char *nm = "";
        int ops = 1;
        clk.reset();
        const double ns = nbg_pipe_bench(op, &nm, &ops);
        if (ns < 0) {
            fails++;
            continue;
        }
        const double mhz = on && clk.n ? (double)clk.sum / clk.n : 0;
        printf("%-46s %10.4f %9.0f %14.2f %12.2f\n", nm, ns, mhz, ns * mhz * 1e-3, ns * mhz * 1e-3 / ops);
        fflush(stdout);
    }
    clk.finish();
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: see the comment at the top of test_cuda.cu\n");
        return 2;
    }
    if (!strcmp(argv[1], "mem")) {
        for (int i = 2; i < argc; i++) {
            nh_profile *p = (nh_profile *)calloc(1, sizeof(nh_profile));
            if (nh_profile_load(p, argv[i])) continue;
            printf("%s: model %.0f MB; workspace batch 1 %.0f MB, batch 4 %.0f MB, batch 8 %.0f MB\n", p->name,
                   nbg_model_bytes(p) / 1e6, nbg_workspace_bytes(p, 1) / 1e6, nbg_workspace_bytes(p, 4) / 1e6,
                   nbg_workspace_bytes(p, 8) / 1e6);
            nh_profile_free(p);
            free(p);
        }
        return 0;
    }
    if (!strcmp(argv[1], "devices")) {
        int n = nbg_device_count(), bad = 0;
        for (int d = 0; d < n; d++) {
            char err[1000];
            int rc = nbg_selftest(d, err, sizeof err);
            printf("device %d (cc %d): %s%s\n", d, nbg_device_cc(d), rc ? "REFUSED: " : "ok", rc ? err : "");
            bad += rc != 0;
        }
        return bad ? 1 : 0;
    }
    if (!strcmp(argv[1], "selftest")) {
        char err[1000];
        double t0 = now_s();
        int rc = nbg_selftest(0, err, sizeof err);
        printf("selftest: %s%s (%.1f s)\n", rc ? "FAIL: " : "PASS", rc ? err : "", now_s() - t0);
        return rc;
    }
    if (!strcmp(argv[1], "vectors")) return cmd_vectors(argc, argv);
    if (!strcmp(argv[1], "units")) return cmd_units();
    if (!strcmp(argv[1], "gemmbench")) return cmd_gemmbench(argc, argv);
    if (!strcmp(argv[1], "pipebench")) return cmd_pipebench();
    if (!strcmp(argv[1], "case") && argc >= 3) return cmd_case(argc, argv);
    if (!strcmp(argv[1], "batch") && argc >= 3) return cmd_batch(argc, argv);
    if (!strcmp(argv[1], "bench") && argc >= 3) return cmd_bench(argc, argv);
    if (!strcmp(argv[1], "attnbench") && argc >= 3) return cmd_attnbench(argc, argv);
    if (!strcmp(argv[1], "attnstats") && argc >= 3) return cmd_attnstats(argc, argv);
    if (!strcmp(argv[1], "throughput") && argc >= 6) return cmd_throughput(argc, argv);
    fprintf(stderr, "unknown command\n");
    return 2;
}
