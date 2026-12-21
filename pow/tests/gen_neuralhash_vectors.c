/* Writes the NeuralHash v1.1 test vectors (the integer NeuralHash rules) with the C reference.
 *
 *   gen_neuralhash_vectors R      profile_R profile_R_stack4 profile_R_lanes2 > R.txt
 *   gen_neuralhash_vectors R_s1   profile_R profile_R_stack4 profile_R_lanes2 > R_s1.txt
 *   gen_neuralhash_vectors R_s2   profile_R profile_R_stack4 profile_R_lanes2 > R_s2.txt
 *   gen_neuralhash_vectors trace  profile_R profile_R_stack4 profile_R_lanes2 > R_trace.txt
 *   gen_neuralhash_vectors units                                                > units.txt
 *   gen_neuralhash_vectors S6     profile_S6                                    > S6.txt
 *   gen_neuralhash_vectors R_bind profile_R profile_R_stack4                    > R_bind.txt   (1.01 binding)
 *   gen_neuralhash_vectors S6_bind profile_S6                                   > S6_bind.txt
 *   gen_neuralhash_vectors P6     profile_P6                                    > P6.txt       (testnet's profile)
 *   gen_neuralhash_vectors P6_bind profile_P6                                   > P6_bind.txt
 *
 * Every file starts with "nb-neuralhash-vectors 2". Diagnostics go to stderr. The generator checks the properties of
 * §11 (dS row sums on every attempt, scenario E's old-delta discrimination, the four R_s2 events) and exits with
 * status 1 without writing the file's remaining lines if one fails.
 *
 * Choices this generator makes where §11 leaves room (the oracle must make the same ones):
 *  - Scenario labels in attempt/check/state lines are A, B, C, D, E (D's attempt and check lines carry the dataset
 *    label X = D-mask, D-zero, D-vocab, the label used in its keys). D is ONE step of six attempts on A's final
 *    state: k = 0, 1 on D-mask, then k = 0, 1 on D-zero, then k = 0, 1 on D-vocab, all with s = 0, followed by
 *    "state D 0". Every scenario prints "state X init" before its first attempt.
 *  - h' (steps since genesis/stack): A uses s; B (after the stack) uses s; C, D and E use 6.
 *  - The checks are also run on the S6 and P6 attempts.
 *  - Trace lines: "trace <A|E> <name> <layer|-> <hash>"; gradient lines use name "g" and the tensor's profile name
 *    in the layer field. The hash is BLAKE3(name || data). See pow/ref/neuralhash.c (the tr_* calls) for the array
 *    layouts: [T][n] row-major for row arrays; per-head arrays (qr, kr, x, m, Z, o, P, dP, delta, dS, dV, dQ, dK)
 *    head by head, each head row-major ([t][c] or (i, j <= i) or [i]); the attention m and Z are formed for every
 *    query, the loss m, Z and mc_Zc for every position (also masked ones); mc_Zc is, per position, per chunk,
 *    LE64(m_c) || LE64(Z_c); dQ and dK are hashed after req(., Q30) and rotary backward (the values entering the qkv
 *    gradient row); a1, a2 and af are hashed as entries with the row exponent.
 *  - Units: see the comment above units() below. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ref/blake3_min.h"
#include "../ref/chacha8.h"
#include "../ref/neuralhash.h"

static void hex(FILE *f, const uint8_t *b, int n) {
    for (int i = 0; i < n; i++) fprintf(f, "%02x", b[i]);
}
static void bhash_str(const char *s, uint8_t out[32]) { blake3_hash((const uint8_t *)s, strlen(s), out); }

static void test_key(const char *X, uint32_t s, uint32_t k, uint8_t out[32]) {
    uint8_t buf[64];
    size_t n = 0;
    memcpy(buf, "nb-test-", 8);
    n = 8;
    memcpy(buf + n, X, strlen(X));
    n += strlen(X);
    for (int i = 0; i < 4; i++) buf[n++] = (uint8_t)(s >> (8 * i));
    for (int i = 0; i < 4; i++) buf[n++] = (uint8_t)(k >> (8 * i));
    blake3_hash(buf, n, out);
}

typedef struct {
    const char *variant;
    int64_t gclip, step_mul;
    int res_e_min, res_e_init;
} cfg_t;

typedef struct {
    int fails;            /* a check failed */
    int64_t olddelta;     /* scenario E: rows violating the bound under the old rule */
    int fell, rose, rsat, tsat;
    long n_g, n_clip;
} stats_t;

static FILE *OUT;
static FILE *TRACE; /* not NULL: trace attempts A 0 0 and E 0 0 */

typedef struct {
    const char *scen;
    FILE *f;
} trace_ctx_t;
static const nh_profile *TRACE_PROFILE;
static void trace_cb(void *ctx, const char *name, int layer, const uint8_t hash[32]) {
    trace_ctx_t *t = ctx;
    fprintf(t->f, "trace %s %s ", t->scen, name);
    if (layer == -1)
        fprintf(t->f, "-");
    else if (layer <= -2)
        fprintf(t->f, "%s", TRACE_PROFILE->t[-2 - layer].name);
    else
        fprintf(t->f, "%d", layer);
    fprintf(t->f, " ");
    hex(t->f, hash, 32);
    fprintf(t->f, "\n");
}

static void print_state(const char *scen, const char *label, const nh_state *s) {
    uint8_t h[32];
    nh_state_hash(s, h);
    if (!OUT) return;
    fprintf(OUT, "state %s %s res_e %d ", scen, label, s->res_e);
    hex(OUT, h, 32);
    fprintf(OUT, "\n");
}

typedef struct {
    const char *X;   /* key label */
    const nh_dataset *ds;
    int lane;
    uint32_t k;
} att_t;

/* One step of attempts on st, printed, then the model step. */
static void run_step(const char *scen, int sidx, nh_state *st, const att_t *at, int n, const cfg_t *c, int hprime,
                     stats_t *S, int trace_first) {
    nh_result *rs = calloc((size_t)n, sizeof(nh_result));
    nh_result **rp = calloc((size_t)n, sizeof(nh_result *));
    for (int a = 0; a < n; a++) {
        uint8_t key[32];
        test_key(at[a].X, (uint32_t)sidx, at[a].k, key);
        nh_opts o;
        nh_opts_default(&o, st->p);
        o.gclip = c->gclip;
        o.check = 1;
        trace_ctx_t tc = {scen, TRACE};
        if (trace_first && a == 0 && TRACE) {
            TRACE_PROFILE = st->p;
            o.trace = trace_cb;
            o.trace_ctx = &tc;
        }
        nh_attempt_ex(st, at[a].ds, key, at[a].lane, &o, &rs[a]);
        rp[a] = &rs[a];
        nh_result *r = &rs[a];
        if (OUT) {
            fprintf(OUT, "attempt %s %d %u lane %d j %u mask ", at[a].X, sidx, at[a].k, at[a].lane, r->j);
            hex(OUT, r->mask_hash, 32);
            fprintf(OUT, " hmax %lld rsat %lld digest ", (long long)r->hmax, (long long)r->rsat);
            hex(OUT, r->digest, 32);
            fprintf(OUT, " ticket ");
            hex(OUT, r->ticket, 32);
            fprintf(OUT, "\n");
        }
        if (!r->dsrow_ok) {
            fprintf(stderr, "CHECK FAILED: dS row-sum bound, attempt %s %d %u\n", at[a].X, sidx, at[a].k);
            S->fails++;
            exit(1);
        }
        if (OUT) fprintf(OUT, "check %s %d %u dsrow ok rmax %lld\n", at[a].X, sidx, at[a].k, (long long)r->rmax);
        if (!strcmp(scen, "E")) S->olddelta += r->olddelta_fails;
        S->rsat += r->rsat > 0;
        S->tsat += r->tsat > 0;
        for (int ti = 0; ti < st->p->ntensors; ti++)
            if (r->g[ti])
                for (int i = 0; i < st->p->t[ti].K * st->p->t[ti].N; i++) {
                    S->n_g++;
                    S->n_clip += r->g[ti][i] == c->gclip || r->g[ti][i] == -c->gclip;
                }
        fprintf(stderr, "  %s %d %u: j %u hmax %lld rsat %lld tsat %lld rmax %lld olddelta_fails %lld\n", at[a].X, sidx,
                at[a].k, r->j, (long long)r->hmax, (long long)r->rsat, (long long)r->tsat, (long long)r->rmax,
                (long long)r->olddelta_fails);
    }
    int before = st->res_e;
    nh_step(st, rp, n, hprime, c->step_mul, c->res_e_min);
    S->fell += st->res_e < before;
    S->rose += st->res_e > before;
    char label[16];
    snprintf(label, sizeof label, "%d", sidx);
    print_state(scen, label, st);
    for (int a = 0; a < n; a++) nh_result_free(&rs[a]);
    free(rs);
    free(rp);
}

static void steps_on(const char *scen, int sidx, nh_state *st, const nh_dataset *ds, const int *lanes, int n,
                     const cfg_t *c, int hprime, stats_t *S, int trace_first) {
    att_t at[16];
    for (int a = 0; a < n; a++) at[a] = (att_t){scen, ds, lanes[a], (uint32_t)a};
    run_step(scen, sidx, st, at, n, c, hprime, S, trace_first);
}

/* The test dataset: N records of T + 1 tokens from ChaCha8(BLAKE3(tag)); mask rules of §11 when masks is set. */
static nh_dataset make_dataset(const char *tag, int N, int T, int V, int masks) {
    const int mb = (T + 1 + 7) / 8;
    uint16_t *tok = calloc((size_t)N * (T + 1), sizeof(uint16_t));
    uint8_t *mask = calloc((size_t)N * mb, 1);
    uint8_t k[32];
    bhash_str(tag, k);
    size_t nb = (size_t)2 * N * (T + 1);
    uint8_t *ks = malloc(nb);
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
    return (nh_dataset){N, T, tok, mask};
}

/* A one-record dataset holding record r of ds. */
static nh_dataset one_record(const nh_dataset *ds, int r) {
    int T = ds->T, mb = (T + 1 + 7) / 8;
    uint16_t *tok = malloc(sizeof(uint16_t) * (T + 1));
    uint8_t *mask = malloc((size_t)mb);
    memcpy(tok, ds->tok + (size_t)r * (T + 1), sizeof(uint16_t) * (T + 1));
    memcpy(mask, ds->mask + (size_t)r * mb, (size_t)mb);
    return (nh_dataset){1, T, tok, mask};
}

static void free_ds(nh_dataset *d) {
    free((void *)d->tok);
    free((void *)d->mask);
}

static int run_r(const cfg_t *c, const char *fa, const char *fb, const char *fc, int trace_mode) {
    static nh_profile pr, pb, pc; /* large: kept off the stack */
    if (nh_profile_load(&pr, fa) || nh_profile_load(&pb, fb) || nh_profile_load(&pc, fc)) {
        fprintf(stderr, "cannot read profiles\n");
        return 1;
    }
    int is_r = !strcmp(c->variant, "R"), is_s2 = !strcmp(c->variant, "R_s2");
    stats_t S = {0};
    nh_dataset ds = make_dataset("nb-test-dataset", 16, pr.T, pr.V, 1);
    if (OUT) {
        fprintf(OUT, "nb-neuralhash-vectors 2\n");
        fprintf(OUT, "variant %s gclip %lld step_mul %lld res_e_min %d res_e_init %d\n", c->variant,
                (long long)c->gclip, (long long)c->step_mul, c->res_e_min, c->res_e_init);
    }
    static nh_state a;
    nh_state_alloc(&a, &pr);
    uint8_t gid[32];
    bhash_str("nb-test-genesis", gid);
    nh_state_init(&a, gid);
    nh_calibrate(&a, &ds); /* at RES_E_MIN = -16, the same in every variant */
    if (OUT) {
        fprintf(OUT, "gexp");
        for (int i = 0; i < pr.ntensors; i++) fprintf(OUT, " %d", a.gexp[i]);
        fprintf(OUT, "\n");
    }
    a.res_e = c->res_e_init;
    print_state("A", "init", &a);
    const int counts[6] = {4, 1, 3, 4, 2, 4};
    const int zeros[8] = {0};
    for (int s = 0; s < 6; s++) steps_on("A", s, &a, &ds, zeros, counts[s], c, s, &S, s == 0 && trace_mode);
    if (is_s2) {
        fprintf(stderr, "R_s2: res_e fell in %d steps, rose in %d; %d attempts with rsat > 0, %d with a term at RTERM\n",
                S.fell, S.rose, S.rsat, S.tsat);
        if (!S.fell || !S.rose || !S.rsat || !S.tsat) {
            fprintf(stderr, "CHECK FAILED: R_s2 lacks a required event; change its test constants\n");
            return 1;
        }
    }
    if (!is_s2) {
        if (!trace_mode) {
            /* B: stack to 4 layers */
            static nh_state b;
            nh_state_alloc(&b, &pb);
            if (nh_state_grow(&b, &a)) return 1;
            print_state("B", "init", &b);
            for (int s = 0; s < 2; s++) steps_on("B", s, &b, &ds, zeros, 3, c, s, &S, 0);
            nh_state_free(&b);
            /* C: split to 2 lanes */
            static nh_state cc;
            nh_state_alloc(&cc, &pc);
            if (nh_state_grow(&cc, &a)) return 1;
            print_state("C", "init", &cc);
            const int lanes[4] = {0, 1, 0, 1};
            steps_on("C", 0, &cc, &ds, lanes, 4, c, 6, &S, 0);
            nh_state_free(&cc);
            /* D: coverage records, one step of six attempts */
            nh_dataset dm = one_record(&ds, 3), dz = one_record(&ds, 5), dv = one_record(&ds, 0);
            {
                uint16_t *t = (uint16_t *)dv.tok;
                for (int i = 0; i <= pr.T; i++) t[i] = (uint16_t)(i < 250 ? 128 * (i % 4) + i / 4 : 0);
                for (int i = 250; i <= pr.T; i++) t[i] = t[1];
                memset((void *)dv.mask, 0xff, (size_t)(pr.T + 1 + 7) / 8);
            }
            static nh_state dd;
            nh_state_alloc(&dd, &pr);
            nh_state_grow(&dd, &a);
            print_state("D", "init", &dd);
            att_t at[6] = {{"D-mask", &dm, 0, 0}, {"D-mask", &dm, 0, 1}, {"D-zero", &dz, 0, 0},
                           {"D-zero", &dz, 0, 1}, {"D-vocab", &dv, 0, 0}, {"D-vocab", &dv, 0, 1}};
            run_step("D", 0, &dd, at, 6, c, 6, &S, 0);
            nh_state_free(&dd);
            free_ds(&dm);
            free_ds(&dz);
            free_ds(&dv);
        }
        if (is_r || trace_mode) {
            /* E: a large common key component */
            static nh_state e;
            nh_state_alloc(&e, &pr);
            nh_state_grow(&e, &a);
            int d = pr.d;
            for (int l = 0; l < pr.L; l++) {
                char nm[64];
                snprintf(nm, sizeof nm, "l%d.qkv.w", l);
                int wi = nh_tensor_index(&pr, nm);
                snprintf(nm, sizeof nm, "l%d.qkv.b", l);
                int bi = nh_tensor_index(&pr, nm);
                for (int hh = 0; hh < d / 64; hh++)
                    for (int cc = 0; cc < 64; cc++) {
                        int col = d + 64 * hh + cc;
                        for (int kk = 0; kk < d; kk++) {
                            int16_t *w = &e.w[wi][(size_t)kk * 3 * d + col];
                            int v = *w; /* rshift(W16, 6) = floor((v + 32) / 64) */
                            *w = (int16_t)((v + 32 - (((v + 32) % 64) + 64) % 64) / 64);
                        }
                        if (cc >= 16) e.w[bi][col] = 32767;
                    }
            }
            print_state("E", "init", &e);
            steps_on("E", 0, &e, &ds, zeros, 4, c, 6, &S, trace_mode);
            nh_state_free(&e);
            if (is_r) {
                if (S.olddelta < 1) {
                    fprintf(stderr, "CHECK FAILED: scenario E does not reject the old delta rule\n");
                    return 1;
                }
                if (OUT) fprintf(OUT, "check E olddelta fails %lld\n", (long long)S.olddelta);
            }
        }
    }
    fprintf(stderr, "%s: %ld of %ld gradient entries clipped; E old-delta failures %lld\n", c->variant, S.n_clip, S.n_g,
            (long long)S.olddelta);
    nh_state_free(&a);
    nh_profile_free(&pr);
    nh_profile_free(&pb);
    nh_profile_free(&pc);
    free_ds(&ds);
    return 0;
}

/* A full-size profile's file (S6.txt, P6.txt): X is the variant name and the label of its lines, dataset and keys. */
static int run_s6(const char *fp, const char *X) {
    static nh_profile p;
    if (nh_profile_load(&p, fp)) {
        fprintf(stderr, "cannot read profile\n");
        return 1;
    }
    cfg_t c = {X, p.gclip, 1, NH_RES_E_MIN, NH_RES_E_MIN};
    char dtag[64];
    snprintf(dtag, sizeof dtag, "nb-test-dataset-%s", X);
    stats_t S = {0};
    nh_dataset ds = make_dataset(dtag, 4, p.T, p.V, 0);
    fprintf(OUT, "nb-neuralhash-vectors 2\n");
    fprintf(OUT, "variant %s gclip %lld step_mul 1 res_e_min %d res_e_init %d\n", X, (long long)c.gclip, c.res_e_min,
            c.res_e_init);
    static nh_state a;
    nh_state_alloc(&a, &p);
    uint8_t gid[32];
    bhash_str("nb-test-genesis", gid);
    nh_state_init(&a, gid);
    nh_calibrate(&a, &ds);
    fprintf(OUT, "gexp");
    for (int i = 0; i < p.ntensors; i++) fprintf(OUT, " %d", a.gexp[i]);
    fprintf(OUT, "\n");
    print_state(X, "init", &a);
    /* two attempts on the initial state, no step */
    for (uint32_t k = 0; k < 2; k++) {
        att_t at = {X, &ds, 0, k};
        uint8_t key[32];
        test_key(X, 0, k, key);
        nh_opts o;
        nh_opts_default(&o, &p);
        o.check = 1;
        nh_result r;
        nh_attempt_ex(&a, &ds, key, 0, &o, &r);
        fprintf(OUT, "attempt %s 0 %u lane 0 j %u mask ", X, k, r.j);
        hex(OUT, r.mask_hash, 32);
        fprintf(OUT, " hmax %lld rsat %lld digest ", (long long)r.hmax, (long long)r.rsat);
        hex(OUT, r.digest, 32);
        fprintf(OUT, " ticket ");
        hex(OUT, r.ticket, 32);
        fprintf(OUT, "\n");
        if (!r.dsrow_ok) {
            fprintf(stderr, "CHECK FAILED: dS row sums on %s\n", X);
            return 1;
        }
        fprintf(OUT, "check %s 0 %u dsrow ok rmax %lld\n", X, k, (long long)r.rmax);
        fflush(OUT);
        (void)at;
        nh_result_free(&r);
    }
    (void)S;
    nh_state_free(&a);
    nh_profile_free(&p);
    free_ds(&ds);
    return 0;
}


/* ---------------------------------------------------------------- 1.01 binding vectors (R_bind.txt, S6_bind.txt)
 * Layout pinned in the integer NeuralHash rules "1.01 binding vectors". */
static void hexs(FILE *f, const uint8_t *b) { hex(f, b, 32); }
static const nh_dataset *BDS; /* the test dataset of the binding scenarios */

/* short[c]: chunk c of the profile's trunk is the short last chunk of its tensor. */
static uint8_t *short_chunks(const nh_profile *p) {
    int64_t n = nh_bind_nchunks(p), c = 0;
    uint8_t *sh = calloc((size_t)n, 1);
    for (int ti = 0; ti < p->ntensors; ti++) {
        if (p->t[ti].lane >= 0) continue;
        int64_t m = (int64_t)p->t[ti].K * p->t[ti].N;
        for (int64_t k = 0; k < m; k += NH_BIND_CHUNK, c++) sh[c] = m - k < NH_BIND_CHUNK;
    }
    return sh;
}

typedef struct {
    int short_hit, rep_c, rep_a, stack_ok;
} bstats_t;

static void bind_attempt_line(const char *X, int s, uint32_t k, int group, const nh_result *r, int level,
                              const nh_bsum *bs) {
    fprintf(OUT, "attempt %s %d %u lane %d j %u", X, s, k, r->lane, r->j);
    if (group >= 0) fprintf(OUT, " group %d", group);
    fprintf(OUT, " mask ");
    hexs(OUT, r->mask_hash);
    fprintf(OUT, " hmax %lld rsat %lld digest ", (long long)r->hmax, (long long)r->rsat);
    hexs(OUT, r->digest);
    int empty = !bs || bs->nleaves == 0;
    if (level >= 2) {
        fprintf(OUT, " r0 ");
        hexs(OUT, r->r0);
        fprintf(OUT, " a");
        if (empty)
            fprintf(OUT, " -");
        else
            for (int i = 0; i < NH_BIND_WA; i++) fprintf(OUT, " %lld", (long long)r->a_pos[i]);
    }
    fprintf(OUT, " c");
    if (empty)
        fprintf(OUT, " -");
    else
        for (int i = 0; i < NH_BIND_W; i++) fprintf(OUT, " %lld", (long long)r->c_pos[i]);
    fprintf(OUT, " W ");
    hexs(OUT, r->W);
    fprintf(OUT, " ticket ");
    hexs(OUT, r->ticket);
    fprintf(OUT, "\n");
}

static void proof_line(const char *scen, int s, const nh_bsum *b, const uint8_t root[32], int64_t c, int bad) {
    size_t len = nh_bind_proof(b, c, NULL);
    uint8_t *pf = calloc(len + 32, 1);
    nh_bind_proof(b, c, pf);
    const size_t head = 4 + NH_BIND_CHUNK * 4 + 1;
    const char *kind = "ok";
    if (bad == 1) { /* a wrong sibling: first sibling's byte 0 XOR 1 */
        pf[head] ^= 1;
        kind = "bad-sibling";
    } else if (bad == 2) { /* a missing sibling: the last one dropped */
        pf[head - 1]--;
        len -= 32;
        kind = "missing-sibling";
    } else if (bad == 3) { /* an extra sibling: 32 zero bytes appended */
        pf[head - 1]++;
        len += 32;
        kind = "extra-sibling";
    }
    int ok = nh_bind_verify(pf, len, b->nleaves, root);
    if (ok != (bad == 0)) {
        fprintf(stderr, "CHECK FAILED: proof of chunk %lld (%s) %s\n", (long long)c, kind, ok ? "accepted" : "rejected");
        exit(1);
    }
    uint8_t h[32];
    blake3_hash(pf, len, h);
    fprintf(OUT, "proof %s %d %lld %s %s len %zu hash ", scen, s, (long long)c, kind, ok ? "accepted" : "rejected",
            len);
    hexs(OUT, h);
    fprintf(OUT, "\n");
    free(pf);
}

static void sum_lines(const char *scen, int s, const nh_state *st, const nh_bsum *b, const char *tag) {
    uint8_t root[32], h[32];
    nh_bind_root(b, root);
    nh_state_hash(st, h);
    int init = tag && !strcmp(tag, "init");
    if (init)
        fprintf(OUT, "state %s init res_e %d ", scen, st->res_e);
    else
        fprintf(OUT, "state %s %d res_e %d ", scen, s, st->res_e);
    hexs(OUT, h);
    fprintf(OUT, " n %lld leaves %lld bind_root ", (long long)b->n, (long long)b->nleaves);
    hexs(OUT, root);
    if (tag && !init) fprintf(OUT, " %s", tag);
    fprintf(OUT, "\n");
    if (b->nleaves == 0 || tag) return;
    int64_t cs[3] = {0, b->nleaves - 1, b->nleaves / 2};
    for (int i = 0; i < 3; i++) proof_line(scen, s, b, root, cs[i], 0);
    for (int bad = 1; bad <= 3; bad++) proof_line(scen, s, b, root, cs[2], bad);
}

/* One bound step: n attempts (keys X, s, 0 .. n - 1) on st bound to `bound` at `level`, with k micro-step groups
 * (k >= 2: attempts of group j run on the predicted weights with n_j = GRADIENT_DELAY * k + j, last-update form),
 * then the step (on st, with h'), and the new bound sum (signed if signed_next) printed with its proofs. */
static const char *BKEY; /* key label of the next bind_step (NULL: the scenario's) */
static void bind_step(const char *scen, int s, nh_state *st, const nh_bsum *bound, int n, int level, int hprime,
                      int k, int signed_next, nh_bsum *next, const uint8_t *sh_bound, bstats_t *B) {
    nh_result *rs = calloc((size_t)n, sizeof(nh_result));
    nh_result **rp = calloc((size_t)n, sizeof(nh_result *));
    uint8_t(*keys)[32] = calloc((size_t)n, 32);
    static nh_state pred[4];
    if (k >= 2)
        for (int j = 0; j < k; j++) {
            nh_state_alloc(&pred[j], st->p);
            nh_state_predict(&pred[j], st, NH_GRADIENT_DELAY * k + j, hprime, 1, 0);
        }
    int groups_seen[4] = {0};
    for (int a = 0; a < n; a++) {
        test_key(BKEY ? BKEY : scen, (uint32_t)s, (uint32_t)a, keys[a]);
        int g = k >= 2 ? nh_micro_group(keys[a], k) : -1;
        nh_opts o;
        nh_opts_default(&o, st->p);
        o.check = 1;
        o.bind_level = level;
        o.bsum = bound;
        nh_attempt_ex(k >= 2 ? &pred[g] : st, BDS, keys[a], 0, &o, &rs[a]);
        rp[a] = &rs[a];
        if (g >= 0) groups_seen[g]++;
        bind_attempt_line(scen, s, (uint32_t)a, g, &rs[a], level, bound);
        if (!rs[a].dsrow_ok) {
            fprintf(stderr, "CHECK FAILED: dS row sums, %s %d %d\n", scen, s, a);
            exit(1);
        }
        fprintf(OUT, "check %s %d %d dsrow ok rmax %lld\n", scen, s, a, (long long)rs[a].rmax);
        if (bound && bound->nleaves) {
            for (int i = 0; i < NH_BIND_W; i++) {
                int64_t c = rs[a].c_pos[i] % bound->n;
                B->short_hit |= sh_bound[c];
                for (int q = 0; q < i; q++) B->rep_c |= rs[a].c_pos[q] == rs[a].c_pos[i];
            }
            if (level >= 2)
                for (int i = 0; i < NH_BIND_WA; i++) {
                    int64_t c = rs[a].a_pos[i] % bound->n;
                    B->short_hit |= sh_bound[c];
                    for (int q = 0; q < i; q++) B->rep_a |= rs[a].a_pos[q] == rs[a].a_pos[i];
                }
        }
    }
    if (k >= 2)
        for (int j = 0; j < k; j++) {
            if (!groups_seen[j]) {
                fprintf(stderr, "CHECK FAILED: micro-step group %d is empty\n", j);
                exit(1);
            }
            nh_state_free(&pred[j]);
        }
    if (signed_next) {
        for (int a = 0; a < n; a++) {
            uint8_t buf[12 + 32], h[32];
            memcpy(buf, "nb-bind-sign", 12);
            memcpy(buf + 12, keys[a], 32);
            blake3_hash(buf, sizeof buf, h);
            fprintf(OUT, "sign %s %d %d %s\n", scen, s, a, (h[0] & 1) ? "-1" : "+1");
        }
    }
    nh_bsum_from_results(next, st->p, rp, (const uint8_t(*)[32])keys, n, signed_next);
    nh_step_micro(st, rp, (const uint8_t(*)[32])keys, n, k, hprime, 1, NH_RES_E_MIN);
    sum_lines(scen, s, st, next, NULL);
    for (int a = 0; a < n; a++) nh_result_free(&rs[a]);
    free(rs);
    free(rp);
    free(keys);
}


static int run_bind(const char *fa, const char *fb) {
    static nh_profile pr, pb;
    if (nh_profile_load(&pr, fa) || nh_profile_load(&pb, fb)) {
        fprintf(stderr, "cannot read profiles\n");
        return 1;
    }
    nh_dataset ds = make_dataset("nb-test-dataset", 16, pr.T, pr.V, 1);
    BDS = &ds;
    uint8_t *sh = short_chunks(&pr), *shb = short_chunks(&pb);
    bstats_t B = {0};
    fprintf(OUT, "nb-neuralhash-vectors 2\n");
    fprintf(OUT, "variant R_bind gclip %lld step_mul 1 res_e_min %d res_e_init %d bind_chunk %d bind_w %d bind_wa %d "
                 "gradient_delay %d\n",
            (long long)pr.gclip, NH_RES_E_MIN, NH_RES_E_MIN, NH_BIND_CHUNK, NH_BIND_W, NH_BIND_WA, NH_GRADIENT_DELAY);
    static nh_state a0;
    nh_state_alloc(&a0, &pr);
    uint8_t gid[32];
    bhash_str("nb-test-genesis", gid);
    nh_state_init(&a0, gid);
    nh_calibrate(&a0, &ds);
    fprintf(OUT, "gexp");
    for (int i = 0; i < pr.ntensors; i++) fprintf(OUT, " %d", a0.gexp[i]);
    fprintf(OUT, "\n");
    const int counts[6] = {4, 1, 3, 4, 2, 4};
    nh_bsum empty = {0, 0, NULL};
    /* F1 and F2: scenario A's chain at VERIFY_BIND = 1, then 2 */
    static nh_state X;
    nh_bsum SX = {0, 0, NULL};
    int hX = 0;
    for (int level = 1; level <= 2; level++) {
        const char *scen = level == 1 ? "F1" : "F2";
        static nh_state st;
        nh_state_alloc(&st, &pr);
        nh_state_grow(&st, &a0);
        sum_lines(scen, -1, &st, &empty, "init");
        nh_bsum bound = {0, 0, NULL}, next;
        int hp = 0;
        BKEY = "A"; /* F1 and F2 use scenario A's keys */
        for (int s = 0; s < 6; s++, hp++) {
            bind_step(scen, s, &st, &bound, counts[s], level, hp, 1, 0, &next, sh, &B);
            nh_bsum_free(&bound);
            bound = next;
        }
        if (level == 2) {
            /* carry-over: step 6 lists nothing (no model step; the bound sum stays step 5's), step 7 binds to it */
            sum_lines(scen, 6, &st, &bound, "carry");
            bind_step(scen, 7, &st, &bound, 2, level, hp, 1, 0, &next, sh, &B);
            BKEY = NULL;
            hp++;
            nh_bsum_free(&bound);
            bound = next;
            X = st;
            SX = bound;
            hX = hp;
        } else {
            BKEY = NULL;
            nh_bsum_free(&bound);
            nh_state_free(&st);
        }
    }
    /* FB: the stack. The first attempts bind to the last pre-stack sum (n = 50); the step switches to n = 82. */
    {
        static nh_state st;
        nh_state_alloc(&st, &pb);
        nh_state_grow(&st, &X);
        sum_lines("FB", -1, &st, &SX, "init");
        nh_bsum n1, n2;
        bind_step("FB", 0, &st, &SX, 3, 2, 0, 1, 0, &n1, sh, &B);
        B.stack_ok = n1.n == nh_bind_nchunks(&pb) && SX.n == nh_bind_nchunks(&pr);
        bind_step("FB", 1, &st, &n1, 3, 2, 1, 1, 0, &n2, shb, &B);
        nh_bsum_free(&n1);
        nh_bsum_free(&n2);
        nh_state_free(&st);
    }
    /* FM: one step of k = 2 micro-steps (last-update prediction) */
    {
        static nh_state st;
        nh_state_alloc(&st, &pr);
        nh_state_grow(&st, &X);
        sum_lines("FM", -1, &st, &SX, "init");
        nh_bsum n1;
        bind_step("FM", 0, &st, &SX, 4, 2, hX, 2, 0, &n1, sh, &B);
        nh_bsum_free(&n1);
        nh_state_free(&st);
    }
    /* FS: the signed sum. Step 0's sum is built with Sigma+- (2n leaves); step 1's attempts bind to it. */
    {
        static nh_state st;
        nh_state_alloc(&st, &pr);
        nh_state_grow(&st, &X);
        sum_lines("FS", -1, &st, &SX, "init");
        nh_bsum n1, n2;
        bind_step("FS", 0, &st, &SX, 3, 2, hX, 1, 1, &n1, sh, &B);
        bind_step("FS", 1, &st, &n1, 3, 2, hX + 1, 1, 0, &n2, sh, &B);
        nh_bsum_free(&n1);
        nh_bsum_free(&n2);
        nh_state_free(&st);
    }
    /* FR: the first keys with a repeated ticket position and with a repeated binding-block position */
    for (int which = 0; which < 2; which++) {
        const char *scen = which ? "FRa" : "FRc";
        for (uint32_t k = 0;; k++) {
            uint8_t key[32];
            test_key(scen, 0, k, key);
            nh_opts o;
            nh_opts_default(&o, &pr);
            o.check = 1;
            o.bind_level = 2;
            o.bsum = &SX;
            nh_result r;
            nh_attempt_ex(&X, &ds, key, 0, &o, &r);
            int rep = 0;
            int nw = which ? NH_BIND_WA : NH_BIND_W;
            const int64_t *pp = which ? r.a_pos : r.c_pos;
            for (int i = 0; i < nw; i++)
                for (int q = 0; q < i; q++) rep |= pp[q] == pp[i];
            if (rep) {
                fprintf(OUT, "search %s k %u\n", scen, k);
                bind_attempt_line(scen, 0, k, -1, &r, 2, &SX);
                if (!r.dsrow_ok) exit(1);
                fprintf(OUT, "check %s 0 %u dsrow ok rmax %lld\n", scen, k, (long long)r.rmax);
                if (which) B.rep_a = 1; else B.rep_c = 1;
                nh_result_free(&r);
                break;
            }
            nh_result_free(&r);
        }
    }
    fprintf(stderr, "R_bind: short chunk selected %d, repeated c %d, repeated a %d, stack n switch %d\n", B.short_hit,
            B.rep_c, B.rep_a, B.stack_ok);
    if (!B.short_hit || !B.rep_c || !B.rep_a || !B.stack_ok) {
        fprintf(stderr, "CHECK FAILED: R_bind lacks a required case\n");
        return 1;
    }
    nh_bsum_free(&SX);
    nh_state_free(&X);
    nh_state_free(&a0);
    free(sh);
    free(shb);
    free_ds(&ds);
    nh_profile_free(&pr);
    nh_profile_free(&pb);
    return 0;
}

/* A full-size profile's binding file (S6_bind.txt, P6_bind.txt): X is the profile label (S6, P6); the variant is
 * "<X>_bind", the attempt label "<X>-bind", the bound sum's stream "nb-test-bind-<X>". */
static int run_s6_bind(const char *fp, const char *X) {
    static nh_profile p;
    if (nh_profile_load(&p, fp)) return 1;
    char dtag[64], btag[64], XB[32];
    snprintf(dtag, sizeof dtag, "nb-test-dataset-%s", X);
    snprintf(btag, sizeof btag, "nb-test-bind-%s", X);
    snprintf(XB, sizeof XB, "%s-bind", X);
    nh_dataset ds = make_dataset(dtag, 4, p.T, p.V, 0);
    fprintf(OUT, "nb-neuralhash-vectors 2\n");
    fprintf(OUT, "variant %s_bind gclip %lld step_mul 1 res_e_min %d res_e_init %d bind_chunk %d bind_w %d bind_wa %d "
                 "gradient_delay %d\n",
            X, (long long)p.gclip, NH_RES_E_MIN, NH_RES_E_MIN, NH_BIND_CHUNK, NH_BIND_W, NH_BIND_WA, NH_GRADIENT_DELAY);
    static nh_state a;
    nh_state_alloc(&a, &p);
    uint8_t gid[32];
    bhash_str("nb-test-genesis", gid);
    nh_state_init(&a, gid);
    nh_calibrate(&a, &ds);
    fprintf(OUT, "gexp");
    for (int i = 0; i < p.ntensors; i++) fprintf(OUT, " %d", a.gexp[i]);
    fprintf(OUT, "\n");
    /* the pseudo-random bound sum: trunk entry i = floordiv(LE i32 at bytes 4i of ChaCha8(BLAKE3("nb-test-bind-<X>")), 2^12) */
    size_t total = 0;
    for (int ti = 0; ti < p.ntensors; ti++)
        if (p.t[ti].lane < 0) total += (size_t)p.t[ti].K * p.t[ti].N;
    uint8_t k[32];
    bhash_str(btag, k);
    uint8_t *ks = malloc(4 * total);
    chacha8_stream(k, ks, 4 * total);
    int32_t *e = malloc(sizeof(int32_t) * total);
    for (size_t i = 0; i < total; i++) {
        int32_t v = (int32_t)((uint32_t)ks[4 * i] | ((uint32_t)ks[4 * i + 1] << 8) | ((uint32_t)ks[4 * i + 2] << 16) |
                              ((uint32_t)ks[4 * i + 3] << 24));
        e[i] = (int32_t)(v >= 0 ? v / 4096 : -((-(int64_t)v + 4095) / 4096)); /* floordiv(v, 2^12) */
    }
    free(ks);
    nh_bsum bs;
    nh_bsum_from_entries(&bs, &p, e, NULL);
    free(e);
    sum_lines(X, -1, &a, &bs, "init");
    uint8_t key[32];
    test_key(XB, 0, 0, key);
    nh_opts o;
    nh_opts_default(&o, &p);
    o.check = 1;
    o.bind_level = 2;
    o.bsum = &bs;
    nh_result r;
    nh_attempt_ex(&a, &ds, key, 0, &o, &r);
    bind_attempt_line(XB, 0, 0, -1, &r, 2, &bs);
    if (!r.dsrow_ok) return 1;
    fprintf(OUT, "check %s 0 0 dsrow ok rmax %lld\n", XB, (long long)r.rmax);
    nh_result_free(&r);
    nh_bsum_free(&bs);
    nh_state_free(&a);
    nh_profile_free(&p);
    free_ds(&ds);
    return 0;
}

/* ---------------------------------------------------------------- units
 * Every case writes "unit <case> <hash>" with hash = BLAKE3(case name || data). Inputs come from the stream
 * U = ChaCha8(BLAKE3("nb-unit-" || case name)); u(i) is the little-endian u16 at bytes 2i of U, read in order with a
 * running index starting at 0 for each case. A value in [-Q, Q] is (u mod (2Q + 1)) - Q; an exponent with spread S is
 * (u mod (2S + 1)) - S. Entries are hashed normalized (0 -> (0, 0), otherwise odd mantissa) as LE64(v) || LE32(e);
 * integers as LE64.
 *
 * csum cases (§2.4), parameters (R, N, K, cz, QA, QB, S): read A[r][k] (r-major) in [-QA, QA], then B[k][n] (k-major)
 * in [-QB, QB], then eA[r][q] (r-major) and eB[n][q] (n-major) with spread S; every block is live except the
 * listed empty ones, whose values are set to 0 after reading (their exponents are read but unused). Output: the
 * R x N result entries, row-major.
 *   csum-align (4,4,512,64,Q8,Q8,20); csum-emptyA: (4,4,256,64,Q8,Q8,12), A blocks (0,1),(0,3) and all of row 2 empty;
 *   csum-emptyB: same shape, B blocks (n=1,q=0),(n=1,q=2) and all of column 3 empty; csum-emptyAB: both sets;
 *   csum-nq1 (3,3,64,64,Q8,Q8,8), row 1 and column 2 empty; csum-q16a (3,3,512,128,Q16,Q8,10);
 *   csum-q16b (3,3,512,128,Q8,Q16,10); csum-q16q16 (3,3,512,128,Q16,Q16,10); csum-seg (3,3,256,64,Q8,Q8,10) with eB[n][q] for q >= 2 replaced by
 *   eB[n][2] and for q < 2 by eB[n][0] (two segments with one exponent each), and column 1's second segment empty;
 *   csum-nq3 (2,3,192,64,Q8,Q8,10); csum-nq501 (2,2,64128,128,Q8,Q8,6).
 *   csum-tie: R = 1, N = 2, K = 128, cz = 64 (no stream): A[0][0] = 1, A[0][64] = 1, all else 0; B[0][n] = 1,
 *   B[64][0] = 3, B[64][1] = -3; eA = (0, 0); eB[n] = (10, 0): X = 1, the second chunk is 3/2 -> 2 and -3/2 -> -1.
 * req cases (§2.2): each set is req'ed, data = for each set LE32(live) || LE32(E) || LE64(q_i) ...:
 *   req-bounds (Q8): {(255,-1)}, {(254,-1)}, {(-255,-1)}, {(-256,-1)}, {(-257,-1)}, {(127,0),(-128,0)};
 *   then (Q16): {(65025,-1)}, {(65024,-1)}, {(-65025,-1)}, {(-65026,-1)}, {(-65027,-1)}, {(32512,0),(-32513,0)};
 *   req-extreme (Q8 then Q16): {(-2^62,3),(5,-60)}, {(2^62-1,0)}, {(0,5),(0,-3)} (empty), and 64 stream entries with
 *   value u(i) - 32768 (scaled by 2^(u mod 40)) and exponent spread 30 (values first, then exponents).
 * gfin (§2.5), data = LE64 of each result: (2^40, e 0, gexp 10, gclip 32767); (32767, e -10, gexp 10);
 *   (-32767, e -10, gexp 10); (1, e -1, gexp 0); (-1, e -1, gexp 0); (2^47 at e 0 with gexp 20, twice: saturates each);
 *   then 300 stream terms (value in [-2^15, 2^15] times 2^(u mod 32), exponent spread 30) with gexp 12 and gclip
 *   32767, and the same terms with gclip 64.
 * delta (§7.3), data = the entry (D, E) of each row: rows (P, dPv, ev8, lv8) listed in units() below.
 * iexp (§5.1), data = LE64 iexp(x) for x = 0, -1, -40*2^16, -40*2^16 - 5, and for k = 1 .. 58: -k*LN2, -k*LN2 + 1,
 *   -k*LN2 - 1.
 * loss (§5.2), V = 512: x_j = (u(j) mod 2^20) - 2^19, except chunk 2 (j in 256 .. 383) where x_j = -30*2^16 +
 *   (u(j) mod 2^16) - 2^20; target 5. Data: for mask 1 then mask 0: LE64 of s[0..V), m, Z, g_y.
 * term (§5.7), data = LE64 of: (2^40, 0, keep, -16), (-2^40, 0, keep, -16), (2^40, 0, dropped, -16),
 *   (12345, -20, keep, -16), (-12345, -40, keep, -30), (2^30, -14, keep, -14).
 * res_e (§8), data = LE32 of nh_res_e_next(old, hmax, -16) for old in (-16, 0, -30) and hmax in
 *   (0, 1, 2^28, 2^28 + 1, 2^33 - 1), old-major. */
typedef struct {
    uint8_t *ks;
    size_t n;
    size_t i;
} ustream;
static ustream us_open(const char *name, size_t nvals) {
    uint8_t k[32], buf[64] = "nb-unit-";
    size_t l = strlen(name);
    memcpy(buf + 8, name, l);
    blake3_hash(buf, 8 + l, k);
    ustream u = {malloc(2 * nvals), nvals, 0};
    chacha8_stream(k, u.ks, 2 * nvals);
    return u;
}
static int64_t us_u(ustream *u) {
    if (u->i >= u->n) {
        fprintf(stderr, "unit stream exhausted\n");
        exit(1);
    }
    int64_t v = u->ks[2 * u->i] | (u->ks[2 * u->i + 1] << 8);
    u->i++;
    return v;
}
static int64_t us_val(ustream *u, int64_t Q) { return us_u(u) % (2 * Q + 1) - Q; }

typedef struct {
    uint8_t *b;
    size_t n, cap;
} hb_t;
static void hb_put(hb_t *h, const void *p, size_t n) {
    if (h->n + n > h->cap) {
        while (h->n + n > h->cap) h->cap = h->cap ? 2 * h->cap : 1024;
        h->b = realloc(h->b, h->cap);
    }
    memcpy(h->b + h->n, p, n);
    h->n += n;
}
static void hb_i64(hb_t *h, int64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)((uint64_t)v >> (8 * i));
    hb_put(h, b, 8);
}
static void hb_i32(hb_t *h, int32_t v) {
    uint8_t b[4];
    for (int i = 0; i < 4; i++) b[i] = (uint8_t)((uint32_t)v >> (8 * i));
    hb_put(h, b, 4);
}
static void hb_ent(hb_t *h, int64_t v, int32_t e) {
    if (!v)
        e = 0;
    else
        while (!(v & 1)) {
            v /= 2;
            e++;
        }
    hb_i64(h, v);
    hb_i32(h, e);
}
static void hb_start(hb_t *h, const char *name) {
    memset(h, 0, sizeof *h);
    hb_put(h, name, strlen(name));
}
static void hb_done(hb_t *h, const char *name) {
    uint8_t out[32];
    blake3_hash(h->b, h->n, out);
    fprintf(OUT, "unit %s ", name);
    hex(OUT, out, 32);
    fprintf(OUT, "\n");
    free(h->b);
}

typedef struct {
    int r, q;
} blk_t;

static void csum_case(const char *name, int R, int N, int K, int cz, int64_t QA, int64_t QB, int S, const blk_t *ea,
                      int nea, const blk_t *eb, int neb, int seg) {
    int nq = K / cz;
    ustream u = us_open(name, (size_t)R * K + (size_t)K * N + (size_t)(R + N) * nq + 16);
    int16_t *A = calloc((size_t)R * K, 2), *Bt = calloc((size_t)N * K, 2);
    int32_t *eA = calloc((size_t)R * nq, 4), *eB = calloc((size_t)N * nq, 4);
    uint8_t *lA = malloc((size_t)R * nq), *lB = malloc((size_t)N * nq);
    for (int r = 0; r < R; r++)
        for (int k = 0; k < K; k++) A[(size_t)r * K + k] = (int16_t)us_val(&u, QA);
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) Bt[(size_t)n * K + k] = (int16_t)us_val(&u, QB);
    for (int i = 0; i < R * nq; i++) eA[i] = (int32_t)us_val(&u, S);
    for (int i = 0; i < N * nq; i++) eB[i] = (int32_t)us_val(&u, S);
    memset(lA, 1, (size_t)R * nq);
    memset(lB, 1, (size_t)N * nq);
    if (seg)
        for (int n = 0; n < N; n++)
            for (int q = 0; q < nq; q++) eB[n * nq + q] = eB[n * nq + (q >= 2 ? 2 : 0)];
    for (int i = 0; i < nea; i++) {
        int r = ea[i].r;
        for (int q = 0; q < nq; q++)
            if (ea[i].q == q || ea[i].q < 0) {
                lA[r * nq + q] = 0;
                for (int k = q * cz; k < q * cz + cz; k++) A[(size_t)r * K + k] = 0;
            }
    }
    for (int i = 0; i < neb; i++) {
        int n = eb[i].r;
        for (int q = 0; q < nq; q++)
            if (eb[i].q == q || eb[i].q < 0 || (eb[i].q == 100 && q >= 2)) {
                lB[n * nq + q] = 0;
                for (int k = q * cz; k < q * cz + cz; k++) Bt[(size_t)n * K + k] = 0;
            }
    }
    int64_t *Cv = malloc(sizeof(int64_t) * R * N);
    int32_t *Ce = malloc(sizeof(int32_t) * R * N);
    nh_u_csum(R, N, K, cz, A, eA, lA, Bt, eB, lB, QA, QB, Cv, Ce);
    hb_t h;
    hb_start(&h, name);
    for (int i = 0; i < R * N; i++) hb_ent(&h, Cv[i], Ce[i]);
    hb_done(&h, name);
    free(A);
    free(Bt);
    free(eA);
    free(eB);
    free(lA);
    free(lB);
    free(Cv);
    free(Ce);
    free(u.ks);
}

static void req_set(hb_t *h, const int64_t *v, const int32_t *e, int n, int64_t Q) {
    int64_t q[128];
    int32_t E;
    int live = nh_u_req(v, e, n, Q, q, &E);
    hb_i32(h, live);
    hb_i32(h, E);
    for (int i = 0; i < n; i++) hb_i64(h, q[i]);
}

static void delta_case(hb_t *h, int n, const int64_t *P, const int64_t *dPv, const int32_t *ev8, const uint8_t *lv8,
                       int do_live, int32_t Edo) {
    int64_t D;
    int32_t E;
    nh_u_delta(n, P, dPv, ev8, lv8, do_live, Edo, &D, &E);
    hb_ent(h, D, E);
}

static int units(void) {
    const int64_t Q8 = 127, Q16 = 32512;
    fprintf(OUT, "nb-neuralhash-vectors 2\n");
    /* csum */
    csum_case("csum-align", 4, 4, 512, 64, Q8, Q8, 20, NULL, 0, NULL, 0, 0);
    blk_t ea[3] = {{0, 1}, {0, 3}, {2, -1}}, eb[3] = {{1, 0}, {1, 2}, {3, -1}};
    csum_case("csum-emptyA", 4, 4, 256, 64, Q8, Q8, 12, ea, 3, NULL, 0, 0);
    csum_case("csum-emptyB", 4, 4, 256, 64, Q8, Q8, 12, NULL, 0, eb, 3, 0);
    csum_case("csum-emptyAB", 4, 4, 256, 64, Q8, Q8, 12, ea, 3, eb, 3, 0);
    blk_t ea1[1] = {{1, -1}}, eb1[1] = {{2, -1}};
    csum_case("csum-nq1", 3, 3, 64, 64, Q8, Q8, 8, ea1, 1, eb1, 1, 0);
    csum_case("csum-q16a", 3, 3, 512, 128, Q16, Q8, 10, NULL, 0, NULL, 0, 0);
    csum_case("csum-q16b", 3, 3, 512, 128, Q8, Q16, 10, NULL, 0, NULL, 0, 0);
    csum_case("csum-q16q16", 3, 3, 512, 128, Q16, Q16, 10, NULL, 0, NULL, 0, 0);
    blk_t ebs[1] = {{1, 100}};
    csum_case("csum-seg", 3, 3, 256, 64, Q8, Q8, 10, NULL, 0, ebs, 1, 1);
    csum_case("csum-nq3", 2, 3, 192, 64, Q8, Q8, 10, NULL, 0, NULL, 0, 0);
    csum_case("csum-nq501", 2, 2, 64128, 128, Q8, Q8, 6, NULL, 0, NULL, 0, 0);
    {
        int16_t A[128] = {0}, Bt[256] = {0};
        A[0] = 1;
        A[64] = 1;
        Bt[0] = 1;
        Bt[128] = 1;
        Bt[64] = 3;
        Bt[128 + 64] = -3;
        int32_t eA[2] = {0, 0}, eB[4] = {10, 0, 10, 0};
        uint8_t lA[2] = {1, 1}, lB[4] = {1, 1, 1, 1};
        int64_t Cv[2];
        int32_t Ce[2];
        nh_u_csum(1, 2, 128, 64, A, eA, lA, Bt, eB, lB, Q8, Q8, Cv, Ce);
        hb_t h;
        hb_start(&h, "csum-tie");
        for (int i = 0; i < 2; i++) hb_ent(&h, Cv[i], Ce[i]);
        hb_done(&h, "csum-tie");
        fprintf(stderr, "csum-tie: (%lld, %d) (%lld, %d)\n", (long long)Cv[0], Ce[0], (long long)Cv[1], Ce[1]);
    }
    /* req */
    {
        hb_t h;
        hb_start(&h, "req-bounds");
        int64_t s8[][2] = {{255, 0}, {254, 0}, {-255, 0}, {-256, 0}, {-257, 0}};
        int32_t em1 = -1;
        for (int i = 0; i < 5; i++) req_set(&h, &s8[i][0], &em1, 1, Q8);
        int64_t v2[2] = {127, -128};
        int32_t e2[2] = {0, 0};
        req_set(&h, v2, e2, 2, Q8);
        int64_t s16[] = {65025, 65024, -65025, -65026, -65027};
        for (int i = 0; i < 5; i++) req_set(&h, &s16[i], &em1, 1, Q16);
        int64_t v3[2] = {32512, -32513};
        req_set(&h, v3, e2, 2, Q16);
        hb_done(&h, "req-bounds");
    }
    {
        hb_t h;
        hb_start(&h, "req-extreme");
        ustream u = us_open("req-extreme", 256);
        int64_t rv[64];
        int32_t re[64];
        for (int i = 0; i < 64; i++) {
            int64_t m = us_u(&u) - 32768;
            int sh = (int)(us_u(&u) % 40);
            rv[i] = m * ((int64_t)1 << sh);
        }
        for (int i = 0; i < 64; i++) re[i] = (int32_t)us_val(&u, 30);
        for (int pass = 0; pass < 2; pass++) {
            int64_t Q = pass ? Q16 : Q8;
            int64_t a[2] = {-((int64_t)1 << 62), 5};
            int32_t ae[2] = {3, -60};
            req_set(&h, a, ae, 2, Q);
            int64_t b = ((int64_t)1 << 62) - 1;
            int32_t be = 0;
            req_set(&h, &b, &be, 1, Q);
            int64_t z[2] = {0, 0};
            int32_t ze[2] = {5, -3};
            req_set(&h, z, ze, 2, Q);
            req_set(&h, rv, re, 64, Q);
        }
        hb_done(&h, "req-extreme");
        free(u.ks);
    }
    /* gfin */
    {
        hb_t h;
        hb_start(&h, "gfin");
        int64_t v;
        int32_t e;
        v = (int64_t)1 << 40, e = 0;
        hb_i64(&h, nh_u_gfin(&v, &e, 1, 10, 32767));
        v = 32767, e = -10;
        hb_i64(&h, nh_u_gfin(&v, &e, 1, 10, 32767));
        v = -32767, e = -10;
        hb_i64(&h, nh_u_gfin(&v, &e, 1, 10, 32767));
        v = 1, e = -1;
        hb_i64(&h, nh_u_gfin(&v, &e, 1, 0, 32767));
        v = -1, e = -1;
        hb_i64(&h, nh_u_gfin(&v, &e, 1, 0, 32767));
        int64_t vv[2] = {(int64_t)1 << 47, (int64_t)1 << 47};
        int32_t ee[2] = {0, 0};
        hb_i64(&h, nh_u_gfin(vv, ee, 2, 20, 32767));
        ustream u = us_open("gfin", 1024);
        int64_t tv[300];
        int32_t te[300];
        for (int i = 0; i < 300; i++) {
            int64_t m = us_val(&u, 32768);
            int sh = (int)(us_u(&u) % 32);
            tv[i] = m * ((int64_t)1 << sh);
        }
        for (int i = 0; i < 300; i++) te[i] = (int32_t)us_val(&u, 30);
        hb_i64(&h, nh_u_gfin(tv, te, 300, 12, 32767));
        hb_i64(&h, nh_u_gfin(tv, te, 300, 12, 64));
        hb_done(&h, "gfin");
        free(u.ks);
    }
    /* delta */
    {
        hb_t h;
        hb_start(&h, "delta");
        /* spread over more than DG bits, an exact tie (+3/2 and -3/2), negative products */
        int64_t P1[6] = {1, 1, 1, 20000, 32768, 7};
        int64_t d1[6] = {1, 3, -3, -123456, 99, -100000};
        int32_t e1[6] = {10, -7, -7, -30, 2, 10};
        uint8_t l1[6] = {1, 1, 1, 1, 1, 1};
        delta_case(&h, 6, P1, d1, e1, l1, 1, -5);
        delta_case(&h, 6, P1, d1, e1, l1, 0, -5);         /* empty do16 */
        uint8_t l0[6] = {0, 0, 0, 0, 0, 0};
        int64_t dz[6] = {0, 0, 0, 0, 0, 0};
        delta_case(&h, 6, P1, dz, e1, l0, 1, -5);         /* only empty v8 */
        int64_t P2[2] = {2, 1}, d2[2] = {1, -2};
        int32_t e2[2] = {4, 4};
        uint8_t l2[2] = {1, 1};
        delta_case(&h, 2, P2, d2, e2, l2, 1, 3);          /* cancels to D = 0 */
        int64_t P3[3] = {0, 5, 9}, d3[3] = {77, 0, -4};
        int32_t e3[3] = {50, -50, 0};
        uint8_t l3[3] = {1, 0, 1};
        delta_case(&h, 3, P3, d3, e3, l3, 1, 0);          /* empty middle key with the largest exponent first */
        hb_done(&h, "delta");
    }
    /* iexp */
    {
        hb_t h;
        hb_start(&h, "iexp");
        const int64_t LN2 = 45426;
        int64_t xs[4] = {0, -1, -40 * 65536, -40 * 65536 - 5};
        for (int i = 0; i < 4; i++) hb_i64(&h, nh_u_iexp(xs[i]));
        for (int k = 1; k <= 58; k++) {
            hb_i64(&h, nh_u_iexp(-k * LN2));
            hb_i64(&h, nh_u_iexp(-k * LN2 + 1));
            hb_i64(&h, nh_u_iexp(-k * LN2 - 1));
        }
        hb_done(&h, "iexp");
    }
    /* loss */
    {
        hb_t h;
        hb_start(&h, "loss");
        ustream u = us_open("loss", 512);
        int64_t x[512], s[512], m, Z;
        for (int j = 0; j < 512; j++) {
            int64_t r = us_u(&u);
            x[j] = (j >= 256 && j < 384) ? -30 * 65536 + (r % 65536) - (1 << 20) : (r % (1 << 20)) - (1 << 19);
        }
        for (int in = 1; in >= 0; in--) {
            int64_t gy = nh_u_loss(512, x, 5, in, s, &m, &Z);
            for (int j = 0; j < 512; j++) hb_i64(&h, s[j]);
            hb_i64(&h, m);
            hb_i64(&h, Z);
            hb_i64(&h, gy);
        }
        hb_done(&h, "loss");
        free(u.ks);
    }
    /* term */
    {
        hb_t h;
        hb_start(&h, "term");
        hb_i64(&h, nh_u_term((int64_t)1 << 40, 0, 1, -16));
        hb_i64(&h, nh_u_term(-((int64_t)1 << 40), 0, 1, -16));
        hb_i64(&h, nh_u_term((int64_t)1 << 40, 0, 0, -16));
        hb_i64(&h, nh_u_term(12345, -20, 1, -16));
        hb_i64(&h, nh_u_term(-12345, -40, 1, -30));
        hb_i64(&h, nh_u_term((int64_t)1 << 30, -14, 1, -14));
        hb_done(&h, "term");
    }
    /* residual exponent */
    {
        hb_t h;
        hb_start(&h, "res_e");
        int olds[3] = {-16, 0, -30};
        int64_t hs[5] = {0, 1, (int64_t)1 << 28, ((int64_t)1 << 28) + 1, ((int64_t)1 << 33) - 1};
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 5; b++) hb_i32(&h, nh_res_e_next(olds[a], hs[b], -16));
        hb_done(&h, "res_e");
    }
    return 0;
}

#ifdef NH_DEBUG_DUMP
/* Test hook: dumps one attempt (key X = "G") on the calibrated initial state and one after scenario A's six steps,
 * for pow/tests/check_neuralhash_grad.py. */
static int gradcheck(const char *fa, const char *dir) {
    static nh_profile pr;
    if (nh_profile_load(&pr, fa)) return 1;
    nh_dataset ds = make_dataset("nb-test-dataset", 16, pr.T, pr.V, 1);
    static nh_state a;
    nh_state_alloc(&a, &pr);
    uint8_t gid[32], key[32];
    bhash_str("nb-test-genesis", gid);
    nh_state_init(&a, gid);
    nh_calibrate(&a, &ds);
    char path[1024];
    nh_result r;
    for (int phase = 0; phase < 2; phase++) {
        for (uint32_t k = 0; k < 3; k++) {
            snprintf(path, sizeof path, "%s/dump_%s_%u.txt", dir, phase ? "a6" : "init", k);
            setenv("NH_DUMP", path, 1);
            test_key("G", (uint32_t)(6 * phase), k, key);
            nh_attempt(&a, &ds, key, 0, pr.gclip, &r);
            nh_result_free(&r);
            unsetenv("NH_DUMP");
        }
        if (!phase) {
            cfg_t c = {"R", NH_GCLIP, 1, NH_RES_E_MIN, NH_RES_E_MIN};
            stats_t S = {0};
            const int counts[6] = {4, 1, 3, 4, 2, 4};
            const int zeros[8] = {0};
            OUT = NULL;
            for (int s = 0; s < 6; s++) steps_on("A", s, &a, &ds, zeros, counts[s], &c, s, &S, 0);
        }
    }
    return 0;
}
#endif

/* ---------------------------------------------------------------- R_101.txt (1.01 state roots, coded update,
 * download cap, ledger step, fetched bound sum; the integer NeuralHash rules) */
static size_t numel_of(const nh_tensor_info *t) { return (size_t)t->K * (size_t)t->N; }
static void stream_bytes(const char *tag, uint8_t *out, size_t n) {
    uint8_t k[32];
    bhash_str(tag, k);
    chacha8_stream(k, out, n);
}
static void roots_line(const char *label, const nh_state *s) {
    uint8_t mr[32], wr[32];
    nh_model_root(s, mr);
    nh_weights_root(s, wr);
    fprintf(OUT, "roots %s res_e %d model ", label, s->res_e);
    hexs(OUT, mr);
    fprintf(OUT, " weights ");
    hexs(OUT, wr);
    fprintf(OUT, "\n");
}
static void chunk_line(const char *name, const int8_t *u, const int8_t *pr, size_t m) {
    size_t size = nh_code_chunk(u, pr, m, NULL);
    uint8_t *b = malloc(size + 2 * m + 16);
    if (nh_code_chunk(u, pr, m, b) != size) {
        fprintf(stderr, "CHECK FAILED: chunk %s size\n", name);
        exit(1);
    }
    unsigned f[4];
    for (int i = 0; i < 4; i++) f[i] = (unsigned)(b[4 + 2 * i] | (b[5 + 2 * i] << 8));
    uint8_t h[32];
    blake3_hash(b, size, h);
    fprintf(OUT, "chunk %s m %zu fA %u %u %u fB %u %u %u size %zu hash ", name, m, f[0], f[1], 4096 - f[0] - f[1], f[2],
            f[3], 4096 - f[2] - f[3], size);
    hexs(OUT, h);
    fprintf(OUT, "\n");
    free(b);
}
static int64_t FETCHED[64];
static int NFETCHED, FAIL_AT;
static const nh_bsum *FETCH_SUM;
static int fetch_cb(void *ctx, int64_t c, uint8_t *out) {
    (void)ctx;
    if (NFETCHED < 64) FETCHED[NFETCHED] = c;
    NFETCHED++;
    if (FAIL_AT > 0 && NFETCHED == FAIL_AT) return 1;
    nh_bsum_cbytes(FETCH_SUM, c, out);
    return 0;
}
static nh_result attempt_on(const nh_state *st, const nh_dataset *ds, const char *X, uint32_t sx, uint32_t k,
                            int level, const nh_bsum *bs, int fetch) {
    nh_opts o;
    nh_opts_default(&o, st->p);
    o.bind_level = level;
    if (fetch) {
        o.bsum = NULL;
        o.bind_fetch = fetch_cb;
        o.bind_ctx = NULL;
        o.bind_n = bs->nleaves;
        FETCH_SUM = bs;
        NFETCHED = 0;
    } else {
        o.bsum = bs;
    }
    uint8_t key[32];
    test_key(X, sx, k, key);
    nh_result r;
    memset(&r, 0, sizeof r);
    if (nh_attempt_ex(st, ds, key, 0, &o, &r) != 0) {
        fprintf(stderr, "CHECK FAILED: attempt %s\n", X);
        exit(1);
    }
    return r;
}
static int run_101(const char *fa, const char *fl) {
    static nh_profile pr, pl;
    if (nh_profile_load(&pr, fa) || nh_profile_load(&pl, fl)) {
        fprintf(stderr, "cannot read profiles\n");
        return 1;
    }
    nh_dataset ds = make_dataset("nb-test-dataset", 16, pr.T, pr.V, 1);
    fprintf(OUT, "nb-neuralhash-vectors 2\n");
    fprintf(OUT, "variant R_101 gclip %lld step_mul 1 res_e_min %d res_e_init %d chunk %d gradient_delay %d\n",
            (long long)pr.gclip, NH_RES_E_MIN, NH_RES_E_MIN, NH_CHUNK, NH_GRADIENT_DELAY);
    /* 1. synthetic tensor roots: tensor index 7, GEXP -3 */
    {
        const size_t ns[5] = {1, 1000, 65536, 65537, 131073};
        const size_t nmax = 131073;
        uint8_t *bw = malloc(2 * nmax), *bm = malloc(4 * nmax), *bu = malloc(nmax);
        stream_bytes("nb-test-troot-w", bw, 2 * nmax);
        stream_bytes("nb-test-troot-m", bm, 4 * nmax);
        stream_bytes("nb-test-troot-u", bu, nmax);
        int16_t *w = malloc(2 * nmax);
        int32_t *m = malloc(4 * nmax);
        int8_t *u = malloc(nmax);
        for (size_t x = 0; x < nmax; x++) {
            w[x] = (int16_t)(bw[2 * x] | (bw[2 * x + 1] << 8));
            if (w[x] == -32768) w[x] = -32767;
            m[x] = (int32_t)((uint32_t)bm[4 * x] | ((uint32_t)bm[4 * x + 1] << 8) | ((uint32_t)bm[4 * x + 2] << 16) |
                             ((uint32_t)bm[4 * x + 3] << 24));
            u[x] = (int8_t)(bu[x] % 3) - 1;
        }
        for (int c = 0; c < 5; c++) {
            uint8_t mr[32], wr[32];
            nh_tensor_root(7, -3, w, m, u, ns[c], mr);
            nh_tensor_root(7, -3, w, NULL, u, ns[c], wr);
            fprintf(OUT, "troot %zu model ", ns[c]);
            hexs(OUT, mr);
            fprintf(OUT, " weights ");
            hexs(OUT, wr);
            fprintf(OUT, "\n");
        }
        free(bw), free(bm), free(bu), free(w), free(m), free(u);
    }
    /* 2. a chain: S0 (calibrated), S1 = step of 4 attempts (keys "G", s 0), S2 = step of 3 attempts (s 1) */
    static nh_state s0, s1, s2, sc, sl, sw;
    uint8_t gid[32];
    bhash_str("nb-test-genesis", gid);
    nh_state_alloc(&s0, &pr);
    nh_state_init(&s0, gid);
    nh_calibrate(&s0, &ds);
    fprintf(OUT, "gexp");
    for (int i = 0; i < pr.ntensors; i++) fprintf(OUT, " %d", s0.gexp[i]);
    fprintf(OUT, "\n");
    nh_result r0[4], r1[3];
    nh_result *p0[4], *p1[3];
    for (int a = 0; a < 4; a++) r0[a] = attempt_on(&s0, &ds, "G", 0, (uint32_t)a, 0, NULL, 0), p0[a] = &r0[a];
    nh_state_alloc(&s1, &pr);
    nh_state_grow(&s1, &s0);
    nh_step(&s1, p0, 4, 0, 1, NH_RES_E_MIN);
    for (int a = 0; a < 3; a++) r1[a] = attempt_on(&s1, &ds, "G", 1, (uint32_t)a, 0, NULL, 0), p1[a] = &r1[a];
    nh_state_alloc(&s2, &pr);
    nh_state_grow(&s2, &s1);
    nh_step(&s2, p1, 3, 1, 1, NH_RES_E_MIN);
    print_state("G", "0", &s1);
    print_state("G", "1", &s2);
    roots_line("S0", &s0);
    roots_line("S1", &s1);
    roots_line("S2", &s2);
    nh_state_alloc(&sl, &pl);
    if (nh_state_grow(&sl, &s2) != 0) {
        fprintf(stderr, "CHECK FAILED: split\n");
        return 1;
    }
    roots_line("S2-lanes2", &sl);
    /* 3. coded update of each tensor for S0 -> S1 (context B only) and S1 -> S2 (both contexts) */
    for (int step = 1; step <= 2; step++) {
        const nh_state *from = step == 1 ? &s0 : &s1, *to = step == 1 ? &s1 : &s2;
        for (int ti = 0; ti < pr.ntensors; ti++) {
            size_t n = numel_of(&pr.t[ti]);
            size_t size = nh_code_tensor(to->u[ti], from->u[ti], n, NULL);
            uint8_t *b = malloc(size + 2 * NH_CHUNK + 16);
            nh_code_tensor(to->u[ti], from->u[ti], n, b);
            uint8_t h[32];
            blake3_hash(b, size, h);
            fprintf(OUT, "code S%d %d size %zu hash ", step, ti, size);
            hexs(OUT, h);
            fprintf(OUT, "\n");
            free(b);
        }
    }
    /* 4. synthetic chunks */
    {
        const size_t M = 65536;
        int8_t *u = malloc(M), *pp = malloc(M);
        uint8_t *bb = malloc(2 * M);
        stream_bytes("nb-test-code-dense", bb, 2 * M);
        for (size_t i = 0; i < M; i++) pp[i] = (int8_t)(bb[2 * i] % 3) - 1, u[i] = (int8_t)(bb[2 * i + 1] % 3) - 1;
        chunk_line("dense", u, pp, M);
        stream_bytes("nb-test-code-sparse", bb, 2 * M);
        for (size_t i = 0; i < M; i++) {
            pp[i] = (int8_t)(bb[2 * i] % 3) - 1;
            u[i] = bb[2 * i + 1] < 8 ? (bb[2 * i + 1] & 1 ? 1 : -1) : 0;
        }
        chunk_line("sparse", u, pp, M);
        memset(u, 0, M), memset(pp, 0, M);
        chunk_line("zero", u, pp, M);
        memset(u, 1, 4096), memset(pp, 1, 4096);
        chunk_line("single", u, pp, 4096);
        const int8_t au[10] = {0, 1, -1, -1, -1, 1, 1, 0, 0, -1}, ap[10] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
        chunk_line("adjust", au, ap, 10);
        stream_bytes("nb-test-code-short", bb, 2000);
        for (size_t i = 0; i < 1000; i++) pp[i] = (int8_t)(bb[2 * i] % 3) - 1, u[i] = (int8_t)(bb[2 * i + 1] % 3) - 1;
        chunk_line("short", u, pp, 1000);
        free(u), free(pp), free(bb);
    }
    /* 5. delta sizes of the step S1 -> S2 at every ratio of the ladder, and the capped step */
    const int ladder[20] = {128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 4, 2, 1, 0};
    int64_t **G = calloc((size_t)pr.ntensors, sizeof(int64_t *));
    for (int ti = 0; ti < pr.ntensors; ti++) {
        for (int a = 0; a < 3; a++) {
            if (!r1[a].g[ti]) continue;
            if (!G[ti]) G[ti] = calloc(numel_of(&pr.t[ti]), sizeof(int64_t));
            for (size_t i = 0; i < numel_of(&pr.t[ti]); i++) G[ti][i] += r1[a].g[ti][i];
        }
    }
    int64_t hm = 0;
    for (int a = 0; a < 3; a++) hm = r1[a].hmax > hm ? r1[a].hmax : hm;
    int64_t size[20], ls[8];
    for (int r = 0; r < 20; r++) {
        size[r] = nh_delta_sizes(&s1, (const int64_t *const *)G, 1, ladder[r], ls);
        fprintf(OUT, "delta rho %d lane 0 size %lld\n", ladder[r], (long long)ls[0]);
    }
    int pick = 19;
    for (int r = 1; r < 19; r++) {
        int below = 1;
        for (int q = 0; q < r; q++) below &= size[r] < size[q];
        if (below) {
            pick = r;
            break;
        }
    }
    nh_state_alloc(&sc, &pr);
    nh_state_grow(&sc, &s1);
    int rho = nh_step_capped(&sc, (const int64_t *const *)G, 1, 3, 1, 1, s1.res_e, hm, NH_RES_E_MIN, size[pick]);
    if (rho != ladder[pick] || rho == 128 || rho == 0) {
        fprintf(stderr, "CHECK FAILED: the capped step stopped at rho %d, not an intermediate %d\n", rho, ladder[pick]);
        return 1;
    }
    fprintf(OUT, "capped max_delta %lld rho %d\n", (long long)size[pick], rho);
    print_state("capped", "0", &sc);
    roots_line("capped", &sc);
    /* 6. a ledger node's step: S1's weights with the capped update applied give the capped weights root */
    nh_state_alloc_weights(&sw, &pr);
    nh_state_grow(&sw, &s1);
    nh_apply_update(&sw, (const int8_t *const *)sc.u, 1, 1, sc.res_e);
    {
        uint8_t a[32], b[32];
        nh_weights_root(&sw, a);
        nh_weights_root(&sc, b);
        if (memcmp(a, b, 32)) {
            fprintf(stderr, "CHECK FAILED: the applied update does not give the capped weights\n");
            return 1;
        }
        fprintf(OUT, "apply weights ");
        hexs(OUT, a);
        fprintf(OUT, "\n");
    }
    /* 7. the i64 step: G - M32 beyond 2^31 on tensor 0 (65,537 attempts' worth) */
    {
        static nh_state si;
        nh_state_alloc(&si, &pr);
        nh_state_grow(&si, &s1);
        int64_t **Gi = calloc((size_t)pr.ntensors, sizeof(int64_t *));
        size_t n0 = numel_of(&pr.t[0]);
        Gi[0] = calloc(n0, sizeof(int64_t));
        for (size_t i = 0; i < n0; i++) Gi[0][i] = (int64_t)((i * 2654435761u) % (1ull << 33)) - (1ll << 32);
        nh_step_sum(&si, (const int64_t *const *)Gi, 65537, 1, 1, s1.res_e, 0, NH_RES_E_MIN);
        print_state("i64", "0", &si);
        free(Gi[0]);
        free(Gi);
    }
    /* 8. an attempt with a fetched bound sum equals the attempt with the held sum (level 2, on S2, sum of S1's step) */
    {
        nh_bsum b1 = {0, 0, NULL};
        nh_bsum_from_results(&b1, &pr, p1, NULL, 3, 0);
        for (uint32_t k = 0; k < 2; k++) {
            nh_result held = attempt_on(&s2, &ds, "H", 0, k, 2, &b1, 0);
            FAIL_AT = 0;
            nh_result got = attempt_on(&s2, &ds, "H", 0, k, 2, &b1, 1);
            if (memcmp(held.ticket, got.ticket, 32) || got.bind_failed || NFETCHED != NH_BIND_WA + NH_BIND_W) {
                fprintf(stderr, "CHECK FAILED: the fetched attempt differs from the held one\n");
                return 1;
            }
            fprintf(OUT, "fetch H 0 %u ticket ", k);
            hexs(OUT, got.ticket);
            fprintf(OUT, " fetched");
            for (int i = 0; i < NFETCHED; i++) fprintf(OUT, " %lld", (long long)FETCHED[i]);
            fprintf(OUT, "\n");
            nh_result_free(&held);
            nh_result_free(&got);
        }
        FAIL_AT = NH_BIND_WA + 2;
        nh_result bad = attempt_on(&s2, &ds, "H", 0, 0, 2, &b1, 1);
        fprintf(OUT, "fetch-fail H 0 0 at %d bind_failed %d\n", FAIL_AT, bad.bind_failed);
        if (!bad.bind_failed) {
            fprintf(stderr, "CHECK FAILED: a failed fetch was not reported\n");
            return 1;
        }
        FAIL_AT = 0;
        nh_result_free(&bad);
        nh_bsum_free(&b1);
    }
    for (int a = 0; a < 4; a++) nh_result_free(&r0[a]);
    for (int a = 0; a < 3; a++) nh_result_free(&r1[a]);
    for (int ti = 0; ti < pr.ntensors; ti++) free(G[ti]);
    free(G);
    return 0;
}

int main(int argc, char **argv) {
    OUT = stdout;
#ifdef NH_DEBUG_DUMP
    if (argc == 4 && !strcmp(argv[1], "gradcheck")) return gradcheck(argv[2], argv[3]);
#endif
    if (argc >= 2 && !strcmp(argv[1], "units")) return units();
    if (argc == 3 && (!strcmp(argv[1], "S6") || !strcmp(argv[1], "P6"))) return run_s6(argv[2], argv[1]);
    if (argc == 3 && !strcmp(argv[1], "S6_bind")) return run_s6_bind(argv[2], "S6");
    if (argc == 3 && !strcmp(argv[1], "P6_bind")) return run_s6_bind(argv[2], "P6");
    if (argc == 4 && !strcmp(argv[1], "R_bind")) return run_bind(argv[2], argv[3]);
    if (argc == 4 && !strcmp(argv[1], "R_101")) return run_101(argv[2], argv[3]);
    if (argc != 5) {
        fprintf(stderr, "usage: %s <R|R_s1|R_s2|trace> profile_R profile_R_stack4 profile_R_lanes2 | units | S6|S6_bind|P6|P6_bind profile\n",
                argv[0]);
        return 2;
    }
    cfg_t c;
    if (!strcmp(argv[1], "R") || !strcmp(argv[1], "trace"))
        c = (cfg_t){"R", NH_GCLIP, 1, NH_RES_E_MIN, NH_RES_E_MIN};
    else if (!strcmp(argv[1], "R_s1"))
        c = (cfg_t){"R_s1", 64, 512, NH_RES_E_MIN, NH_RES_E_MIN};
    else if (!strcmp(argv[1], "R_s2"))
        c = (cfg_t){"R_s2", 64, 512, -34, 8}; /* test values; §11 allows changing them (it names -12) */
    else
        return 2;
    if (!strcmp(argv[1], "trace")) {
        TRACE = stdout;
        OUT = NULL;
        fprintf(TRACE, "nb-neuralhash-vectors 2\n");
        return run_r(&c, argv[2], argv[3], argv[4], 1);
    }
    return run_r(&c, argv[2], argv[3], argv[4], 0);
}
