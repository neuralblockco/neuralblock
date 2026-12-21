/* NeuralHash C reference, v1.1 (the integer NeuralHash rules). Consensus-critical: one attempt
 * (forward, loss, backward, gradient rounding, digest, ticket), the model step with the residual-exponent update,
 * the initial state and the growth events (stack, lane split). Portable C11 with 64-bit integers and a 128-bit type
 * for a few intermediates; no floating point. Written for exactness and readability: fast kernels must match it bit
 * for bit. */
#ifndef NB_NEURALHASH_H
#define NB_NEURALHASH_H
#include <stddef.h>
#include <stdint.h>

/* v1.1 constants (the integer NeuralHash rules). The profile file repeats them and the parser checks them. */
#define NH_KB 64
#define NH_TB 128
#define NH_VB 128
#define NH_RES_E_MIN (-16)
#define NH_RES_HEAD 2
#define NH_RMAX ((int64_t)1073741823)      /* 2^30 - 1 */
#define NH_RTERM ((int64_t)1 << 31)
#define NH_GF 16
#define NH_DG 16
#define NH_GLIM ((int64_t)1 << 47)
#define NH_GCLIP ((int64_t)32767)

/* 1.01 verification binding (the integer NeuralHash rules) and gradient delay. */
#define NH_BIND_CHUNK 4096
#define NH_BIND_W 4
#define NH_BIND_WA 8
#define NH_GRADIENT_DELAY 2

#define NH_MAX_TENSORS 16384
enum { NH_MAT = 0, NH_LNW = 1, NH_BIAS = 2 };

typedef struct {
    char name[48];
    int kind;          /* NH_MAT, NH_LNW, NH_BIAS */
    int K, N;          /* shape [K, N]; vectors are [1, N] */
    int e;             /* per-tensor exponent e_t */
    int64_t init_mul;  /* INIT_MUL_t (matrices) */
    int64_t step;      /* STEP_t plateau */
    int layer;         /* layer index, or -1 for emb, lnf, head */
    int lane;          /* expert lane, or -1 for trunk tensors */
} nh_tensor_info;

typedef struct {
    char name[64];
    int L, d, V, T, lanes;
    int drop_threshold, keep_scale, keep_shift;
    int64_t gclip;
    int warmup;
    int ntensors;
    nh_tensor_info t[NH_MAX_TENSORS];
    int32_t *rope_c, *rope_s; /* [T][8], Q14 */
} nh_profile;

typedef struct {
    const nh_profile *p;
    int16_t *w[NH_MAX_TENSORS];
    int32_t *m[NH_MAX_TENSORS];
    int gexp[NH_MAX_TENSORS];
    int res_e; /* residual exponent (v1.1, §5.7 and §8) */
    int8_t *u[NH_MAX_TENSORS]; /* u_last (1.01): the update the last model step applied, in {-1, 0, +1} */
} nh_state;

typedef struct {
    int N, T;
    const uint16_t *tok; /* [N][T + 1] */
    const uint8_t *mask; /* [N][(T + 1 + 7) / 8], bit i = bit i%8 of byte i/8 */
} nh_dataset;

/* A bound sum (the integer NeuralHash rules): the trunk part of a step's exact gradient sum, cut into chunks of
 * BIND_CHUNK entries per tensor and zero-padded; with the signed sum, its chunks follow (leaves n .. 2n - 1). */
typedef struct {
    int64_t n;       /* chunks of the sum (0: empty sum) */
    int64_t nleaves; /* n, or 2n with the signed sum */
    int32_t *chunk;  /* [nleaves][BIND_CHUNK] */
} nh_bsum;

typedef struct {
    uint32_t j;
    int lane;
    int res_e;          /* res_e of the state the attempt ran on */
    uint8_t mask_hash[32], digest[32], ticket[32];
    int64_t hmax;       /* largest pre-clip residual magnitude (§5.7), in units of 2^res_e */
    int64_t rsat;       /* residual writes clipped at RMAX (diagnostic) */
    int64_t tsat;       /* residual terms at +-RTERM (diagnostic) */
    /* §11 checks, filled only when nh_opts.check is set (diagnostics, not consensus): */
    int dsrow_ok;            /* every row of dS met the bound of §10.1 */
    int64_t rmax;            /* max_i |r_i| over layers, heads and rows */
    int64_t olddelta_fails;  /* rows violating the bound under the superseded delta' = do16 . o16 */
    /* 1.01 binding (filled when nh_opts.bind_level >= 1; positions only with a non-empty sum): */
    uint8_t r0[32];      /* layer-0 residual digest (level 2) */
    int64_t a_pos[NH_BIND_WA]; /* binding-block positions (level 2) */
    int64_t c_pos[NH_BIND_W];  /* ticket positions (level 1) */
    uint8_t W[32];       /* the bound chunks' hash (32 zero bytes for an empty sum) */
    int32_t *g[NH_MAX_TENSORS]; /* clipped gradients of touched tensors; NULL for other lanes' experts */
    int bind_failed; /* a bind_fetch failed: the ticket is not valid */
} nh_result;

/* Trace callback: one hash per intermediate (the integer NeuralHash rules "Trace"); layer -1 for values outside the
 * layers, -2 - ti for the gradient of tensor ti. */
typedef void (*nh_trace_fn)(void *ctx, const char *name, int layer, const uint8_t hash[32]);

typedef struct {
    int64_t gclip;     /* GCLIP (the profile's; 64 in the _s1 vectors) */
    int force_j;       /* >= 0 overrides the sampled record (calibration only) */
    int *gexp_out;     /* not NULL: calibrate GEXP into gexp_out[tensor] instead of producing a digest */
    int check;         /* compute the §11 checks into the result */
    nh_trace_fn trace; /* not NULL: report the trace hashes */
    void *trace_ctx;
    int bind_level;      /* VERIFY_BIND at the attempt's height: 0, 1 or 2 */
    const nh_bsum *bsum; /* the bound sum (NULL or n = 0: empty) */
    /* with bsum NULL: the chunks of a sum of bind_n chunks, fetched by chunk index (a ledger node: the node rules
     * §8.8); returns 0 when out holds cbytes(c) checked against the committed root */
    int (*bind_fetch)(void *ctx, int64_t c, uint8_t *out);
    void *bind_ctx;
    int64_t bind_n;
} nh_opts;

int nh_profile_load(nh_profile *p, const char *path);
/* The same from the text of a profile file (NUL-terminated). Checks the format version, the v1.1 constants and the
 * profile validity rules of §9; returns 0 on success. */
int nh_profile_parse(nh_profile *p, const char *text);
void nh_profile_free(nh_profile *p);
int nh_tensor_index(const nh_profile *p, const char *name);

void nh_state_alloc(nh_state *s, const nh_profile *p);
/* A weights-only state (a ledger node, the node rules): W16, GEXP, res_e and u_last, no M32 (m[i] = NULL). Only
 * attempts, nh_state_grow and nh_apply_update may be used on it. */
void nh_state_alloc_weights(nh_state *s, const nh_profile *p);
void nh_state_free(nh_state *s);
/* Initial state: W16 by the init rule, M32 = 0, GEXP = 0 (until calibrated), res_e = RES_E_MIN. */
void nh_state_init(nh_state *s, const uint8_t genesis_id[32]);
/* BLAKE3("nb-state" || per tensor: W16 LE i16, M32 LE i32 || LE32(res_e)). */
void nh_state_hash(const nh_state *s, uint8_t out[32]);
/* Stack, lane split or copy: fills dst (allocated for the grown profile) from src by the name mapping of the stack
 * and lane-split rules; a stack adds clog2(L'/L) to res_e. Returns 0 on success. */
int nh_state_grow(nh_state *dst, const nh_state *src);
/* GEXP calibration (§6): one attempt on record 0, lane 0, key BLAKE3("nb-gexp-calibration"); sets s->gexp. */
void nh_calibrate(nh_state *s, const nh_dataset *ds);

void nh_opts_default(nh_opts *o, const nh_profile *p);
/* One attempt with options. Returns 0, or -1 (r zeroed, nothing allocated) when the selected record is outside the
 * dataset or holds a token >= V (the integer NeuralHash rules). */
int nh_attempt_ex(const nh_state *s, const nh_dataset *ds, const uint8_t key[32], int lane, const nh_opts *o,
                  nh_result *r);
/* One attempt with default options and the given GCLIP. */
int nh_attempt(const nh_state *s, const nh_dataset *ds, const uint8_t key[32], int lane, int64_t gclip, nh_result *r);
void nh_result_free(nh_result *r);

/* Residual exponent after a step whose attempts ran with res_e_old and had largest hmax (§8). */
int nh_res_e_next(int res_e_old, int64_t hmax, int res_e_min);
/* Model step over n attempt results (all evaluated on one state); hprime = steps since genesis or the last stack;
 * step_mul scales STEP_t (1 normally, 512 for the _s1 vectors); res_e_min is RES_E_MIN (-16 except in R_s2). With
 * n = 0 the state is unchanged. */
void nh_step(nh_state *s, nh_result *const *rs, int n, int hprime, int64_t step_mul, int res_e_min);
/* The same from summed gradients: G[tensor] is the sum over the step's attempts that touched the tensor, or NULL
 * when none did (the tensor is then unchanged). n_attempts = 0 leaves the state unchanged; otherwise res_e becomes
 * nh_res_e_next(res_e_old, hmax, res_e_min). */
void nh_step_sum(nh_state *s, const int64_t *const *G, int n_attempts, int hprime, int64_t step_mul, int res_e_old,
                 int64_t hmax, int res_e_min);
/* The step as k micro-steps (the NeuralHash rules): G[j * ntensors + t] is group j's sum for tensor t (or NULL).
 * Micro-step j runs §4.1 steps 1-5 on the result of micro-step j - 1, all with STEP_t(hprime); then res_e (once) and
 * u_last = the last micro-step's u (0 for tensors it did not touch). k = 1 is nh_step_sum. All i64 arithmetic. */
void nh_step_groups(nh_state *s, const int64_t *const *G, int k, int n_attempts, int hprime, int64_t step_mul,
                    int res_e_old, int64_t hmax, int res_e_min);
/* nh_step with k micro-step groups: attempt a goes to group nh_micro_group(keys[a], k) (keys may be NULL for k = 1). */
void nh_step_micro(nh_state *s, nh_result *const *rs, const uint8_t (*keys)[32], int n, int k, int hprime,
                   int64_t step_mul, int res_e_min);
/* The micro-step group of an attempt key: LE32(key[0..4]) mod k. */
int nh_micro_group(const uint8_t key[32], int k);
/* ---- 1.01 download cap and canonical coded update (the NeuralHash rules) ---- */
#define NH_CHUNK 65536
/* One chunk (m <= NH_CHUNK elements) of applied updates u against predictions p, both in {-1, 0, +1}: returns its
 * coded size and, with out not NULL, writes its bytes (out holds at least 2 m + 16 bytes). */
size_t nh_code_chunk(const int8_t *u, const int8_t *p, size_t m, uint8_t *out);
/* The chunks of a tensor of n elements, concatenated. */
size_t nh_code_tensor(const int8_t *u, const int8_t *p, size_t n, uint8_t *out);
/* delta_size of every lane (lane_size[l], trunk included) for the step with group sums G (as nh_step_groups) under
 * fallback ratio rho / 128; returns the largest. The state is not changed. */
int64_t nh_delta_sizes(const nh_state *s, const int64_t *const *G, int k, int rho, int64_t *lane_size);
/* nh_step_groups under the cap: the first rho of the ladder (128, 120, ..., 8, 4, 2, 1, 0) whose delta_size fits
 * max_delta in every lane, then the step with the kept entries (the others get u = 0, momentum as usual). Returns rho. */
int nh_step_capped(nh_state *s, const int64_t *const *G, int k, int n_attempts, int hprime, int64_t step_mul,
                   int res_e_old, int64_t hmax, int res_e_min, int64_t max_delta);
/* A ledger node's step (one micro-step): W16 = clip(W16 - STEP_t(hprime) u, -32767, 32767) with the decoded update u
 * (u[t] NULL: untouched, u = 0), u_last = u, res_e = res_e_new; M32 is not kept by ledger nodes and is left as is. */
void nh_apply_update(nh_state *s, const int8_t *const *u, int hprime, int64_t step_mul, int res_e_new);
/* Predicted weights (the NeuralHash rules): dst (allocated for src's profile) = src with
 * W16 = clip(W16 - nj * STEP_t(hprime) * v, -32767, 32767), v = u_last (form 0, last-update) or sign(M32) (form 1). */
void nh_state_predict(nh_state *dst, const nh_state *src, int nj, int hprime, int64_t step_mul, int form);

/* ---- 1.01 chunked state roots (the consensus rules) ---- */
/* The root of one tensor's chunk leaves: with m, model_root's (0x00 || LE32(gexp) || LE32(i) || LE32(c) || W16 ||
 * M32 || u_last packed); with m NULL, weights_root's (0x04 || LE32(i) || LE32(c) || W16 || u_last packed). */
void nh_tensor_root(int i, int gexp, const int16_t *w, const int32_t *m, const int8_t *u, size_t n, uint8_t out[32]);
/* model_root (needs M32) and weights_root (trunk_root, one expert_root per lane, the res_e leaf). */
void nh_model_root(const nh_state *s, uint8_t out[32]);
void nh_weights_root(const nh_state *s, uint8_t out[32]);

/* ---- 1.01 verification binding (the integer NeuralHash rules) ---- */
/* Number of bind chunks of a profile's trunk. */
int64_t nh_bind_nchunks(const nh_profile *p);
/* Builds the bound sum of attempts rs (keys for the signs of the signed sum) over p's trunk; signed_sum adds Sigma+-. */
void nh_bsum_from_results(nh_bsum *b, const nh_profile *p, nh_result *const *rs, const uint8_t (*keys)[32], int n,
                          int signed_sum);
/* The same from the trunk entries in profile order, row-major (pm: the signed sum's, or NULL). */
void nh_bsum_from_entries(nh_bsum *b, const nh_profile *p, const int32_t *entries, const int32_t *pm);
/* A zero sum of n chunks (no signed part), to be filled chunk by chunk (reading a checkpoint). */
void nh_bsum_alloc(nh_bsum *b, int64_t n);
void nh_bsum_copy(nh_bsum *dst, const nh_bsum *src);
void nh_bsum_free(nh_bsum *b);
/* cbytes(c): 16,384 bytes. */
void nh_bsum_cbytes(const nh_bsum *b, int64_t c, uint8_t out[NH_BIND_CHUNK * 4]);
void nh_bind_root(const nh_bsum *b, uint8_t out[32]);
/* Merkle proof of chunk c (LE32(c) || cbytes(c) || sibling count || siblings); returns its length (out may be NULL). */
size_t nh_bind_proof(const nh_bsum *b, int64_t c, uint8_t *out);
/* 1 iff the proof is valid against root and the leaf count. */
int nh_bind_verify(const uint8_t *proof, size_t len, int64_t nleaves, const uint8_t root[32]);

void nh_subkey(const uint8_t key[32], const uint8_t *tag, size_t tag_len, uint8_t out[32]);

/* ---- Primitive interface for the unit vectors (pow/tests/gen_neuralhash_vectors.c). Not used by the node. ---- */
/* csum (§2.4): A [R][K] (row stride K), Bt = B transposed [N][K]; exponents/liveness eA[r*nq+q], lA, eB[n*nq+q], lB. */
void nh_u_csum(int R, int N, int K, int cz, const int16_t *A, const int32_t *eA, const uint8_t *lA, const int16_t *Bt,
               const int32_t *eB, const uint8_t *lB, int64_t QA, int64_t QB, int64_t *Cv, int32_t *Ce);
/* req (§2.2) of n entries to width Q; returns 1 if the set is non-empty. */
int nh_u_req(const int64_t *v, const int32_t *e, int n, int64_t Q, int64_t *q, int32_t *E);
/* gfin (§2.5) of n terms with GEXP gexp and clip gclip. */
int64_t nh_u_gfin(const int64_t *v, const int32_t *e, int n, int gexp, int64_t gclip);
/* delta (§7.3) of one row of n keys: P[j], dPv[j], ev8[j], lv8[j]; do16 row live flag and Edo. Returns the entry. */
void nh_u_delta(int n, const int64_t *P, const int64_t *dPv, const int32_t *ev8, const uint8_t *lv8, int do_live,
                int32_t Edo, int64_t *Dv, int32_t *De);
int64_t nh_u_iexp(int64_t x);
/* Loss of one position (§5.2): Q16 logits x[V], target y, mask bit, log2 T. Writes s[V], m, Z and returns g_y. */
int64_t nh_u_loss(int V, const int64_t *x, int y, int masked_in, int64_t *s, int64_t *m, int64_t *Z);
/* term_s with the dropout applied by keep (§5.7): sat_shift(v', E_H - e', RTERM). */
int64_t nh_u_term(int64_t v, int32_t e, int keep, int E_H);
#endif
