/* NeuralHash v1.1 on a CUDA device: the attempt of pow/ref/neuralhash.c (nh_attempt), bit for bit, with the model's
 * weights, their per-channel int8 compute copies and the lane dataset kept resident on the device, and several
 * attempts (nonces) evaluated per launch over one resident model.
 *
 * Not a consensus definition: the C reference is. A caller must
 *   1. run nbg_selftest() once per device at start-up and refuse to use the device if it fails;
 *   2. re-check every winning nonce on the other kernel path (nbg_recheck_other_path) before broadcast, or with the C
 *      reference (nbg_audit) on a device with one path, and keep sampled C-reference audits of the shared code;
 *   3. accept other miners' shares only on an exact match, recomputing any mismatch or claimed block with the
 *      reference.
 *
 * The same sources build without CUDA (plain C++ on the host, `build.sh emu`): every kernel body, including the
 * tensor-core fragment layouts (emulated ldmatrix and mma.sync), runs on the CPU for exactness tests. */
#ifndef NB_NEURALHASH_CUDA_H
#define NB_NEURALHASH_CUDA_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#include "../ref/neuralhash.h"

typedef struct nbg_ctx nbg_ctx;
typedef struct nbg_model nbg_model;

/* Flags of nbg_attempt / nbg_attempt_batch. */
#define NBG_NO_GRADS 1u     /* do not copy the clipped gradients back into r->g (mining: digest and ticket only) */
#define NBG_NO_MASK_HASH 2u /* skip r->mask_hash (a test-vector field; not part of the digest or the ticket) */
#define NBG_CHECK 4u        /* fill r->rmax, the check diagnostic (row residues of the Q15 probabilities) */
#define NBG_SUM_ADD 8u      /* add every attempt's clipped gradients into the workspace's running sum (nbg_sum_*) */
#define NBG_SUM_SUB 16u     /* subtract them instead (a share left out of a block); not with NBG_SUM_ADD */

/* Wall time of the phases of the last batch, in milliseconds (device events; filled when timing is on). */
typedef struct {
    double setup, embed, layers_fwd, head_fwd, head_bwd, layers_bwd, emb_grad, finish, total;
    double lin_fwd, attn_fwd, lin_bwd, attn_bwd, rows; /* sub-totals inside the layer phases */
    int batch;
} nbg_timing;

/* Kernel paths of the integer products (everything else is shared):
 *   NBG_KERNEL_TC       int8 tensor cores, mma.sync (m16n8k32 on sm_80+, four m8n8k16 on sm_75-sm_79);
 *   NBG_KERNEL_DP4A     __dp4a on the same shared-memory tiles (sm_61+), producing the same fragments;
 *   NBG_KERNEL_PORTABLE the host build (the dp4a kernels as plain C++; NBG_KERNEL=tc selects the emulated tensor-core
 *                       kernels, including ldmatrix and mma.sync fragment layouts).
 * NBG_KERNEL_AUTO picks TC on sm_75+, DP4A on sm_61+. All paths give the reference's bits. */
#define NBG_KERNEL_AUTO 0
#define NBG_KERNEL_DP4A 1
#define NBG_KERNEL_TC 2
#define NBG_KERNEL_PORTABLE 3

/* Number of CUDA devices (0 without CUDA; 1 in the host build). */
int nbg_device_count(void);
/* Compute capability major*10+minor of a device (0 if none). */
int nbg_device_cc(int device);

/* Throughput layout: one resident model per device (W16, the per-channel int8 copies W8f/W8b and their exponents,
 * the head's row means, GEXP, res_e, the lane dataset), shared by several workspaces, each driven by its own host
 * thread on its own stream. A workspace evaluates up to `batch` attempts per launch sequence (one lane per batch).
 * Upload a new state or dataset only while no worker is in an attempt.
 *
 *   nbg_model *m = nbg_model_create(p, dev); nbg_model_upload_state(m, s); nbg_model_upload_dataset(m, ds);
 *   per worker thread: nbg_ctx *c = nbg_create_shared_batch(m, 8); ... nbg_attempt_batch(c, ...) ...; nbg_destroy(c);
 *   nbg_model_destroy(m) after every workspace is destroyed. */
nbg_model *nbg_model_create(const nh_profile *p, int device);
void nbg_model_destroy(nbg_model *m);
int nbg_model_upload_state(nbg_model *m, const nh_state *s);
/* The lane file stays on the host: the model keeps `ds->tok` and `ds->mask` (not a copy), and each launch copies only
 * its attempts' records to the device, so a lane file of any size fits any card. The caller keeps that host memory
 * valid (memory-mapped is fine) until the model is destroyed or another dataset is uploaded. */
int nbg_model_upload_dataset(nbg_model *m, const nh_dataset *ds);
/* A workspace on a shared model for up to `batch` attempts per launch (not thread-safe: one per thread). */
nbg_ctx *nbg_create_shared_batch(nbg_model *m, int batch);
nbg_ctx *nbg_create_shared(nbg_model *m); /* batch 1 */
/* A workspace with its own model (a single-attempt verifier). The profile must outlive it. NULL on failure. */
nbg_ctx *nbg_create(const nh_profile *p, int device);
void nbg_destroy(nbg_ctx *c);
int nbg_upload_state(nbg_ctx *c, const nh_state *s);
int nbg_upload_dataset(nbg_ctx *c, const nh_dataset *ds);

/* One attempt with the same inputs and outputs as nh_attempt(): r gets j, lane, res_e, hmax, rsat, tsat, mask_hash,
 * digest, ticket and (unless NBG_NO_GRADS) r->g for every touched tensor, allocated with malloc and freed by
 * nh_result_free(). With gexp_out the attempt calibrates GEXP instead. Returns 0 on success. */
int nbg_attempt(nbg_ctx *c, const uint8_t key[32], int lane, int force_j, int64_t gclip, nh_result *r, int *gexp_out,
                unsigned flags);
/* n attempts (n <= batch) on one lane in one launch sequence; r[i] as nbg_attempt. NBG_NO_GRADS is required for
 * n > 1. Returns 0 on success. */
int nbg_attempt_batch(nbg_ctx *c, int n, const uint8_t (*keys)[32], int lane, int64_t gclip, nh_result *r,
                      unsigned flags);

/* The running sum of a workspace (a validating node's round sum of listed shares): with NBG_SUM_ADD (NBG_SUM_SUB) a
 * batch adds (subtracts) every attempt's clipped gradients, exactly as the reference's nh_result g arrays summed in
 * 64 bits, into a sum kept on the device: per touched tensor, in i32 while the sum of gclip over the summed attempts
 * stays within INT32_MAX (65,538 attempts at GCLIP 32767), in i64 after that (widened before the batch that would
 * need it). NBG_NO_GRADS is still required for n > 1. One sum holds attempts on one state and one bound sum: a batch
 * after a state or bound-sum upload is refused (-1) until nbg_sum_reset; lane-file uploads are allowed between batches
 * (a round's resident sum holds the shares of every lane). Device memory: 4 (then 8) bytes per entry of every touched tensor,
 * outside nbg_workspace_bytes. nbg_sum_reset empties it (back to i32). nbg_sum_read copies the sums of the touched
 * tensors into out[ti] (host arrays of the tensor's K N entries; NULL entries or out = NULL skip the copy), sets
 * touched[ti] (if given), the largest hmax of the attempts added or subtracted (if given; removal does not lower it)
 * and the res_e of their state, and returns the number of attempts added minus subtracted (-1 on error).
 * nbg_sum_attempts: the attempts added plus subtracted since the reset. */
int nbg_sum_reset(nbg_ctx *c);
int64_t nbg_sum_read(nbg_ctx *c, int64_t *const *out, uint8_t *touched, int64_t *hmax, int *res_e);
int64_t nbg_sum_attempts(const nbg_ctx *c);

/* Verification binding (1.01). The bound sum
 * Sigma*(X) of the tip an attempt is mined on is part of the model: upload it whenever the tip changes (like the state).
 *   level 0: ticket = BLAKE3(digest || key) (VERIFY_BIND = 0);
 *   level 1: ticket = BLAKE3(digest || key || W), W from four chunks of Sigma* selected by the digest (host, ~64 KiB of
 *            BLAKE3 per attempt);
 *   level 2: also the binding block X: after layer 0 the residual digest r0 selects eight chunks (128 KiB) that are
 *            XORed into the dropout keystream of sites >= 3, all on the device (Sigma* resident in device memory).
 * The bound sum is the reference's nh_bsum (chunks zero-padded to 4096 entries; positions over nleaves, 2n with the
 * signed sum); NULL or nleaves = 0 is the empty sum (W = 32 zero bytes, masks unchanged). The host copy must stay
 * valid while attempts use it. Results carry r0, a_pos, c_pos and W as nh_attempt_ex fills them. Covered by
 * R_bind.txt and S6_bind.txt in the self-test. */
typedef struct {
    int level;           /* VERIFY_BIND at the attempts' height: 0, 1 or 2 */
    const nh_bsum *bsum; /* the bound sum of the tip (the reference's padded chunks), NULL or empty: no chunks */
} nbg_bind;
int nbg_model_upload_bind(nbg_model *m, const nbg_bind *b);
int nbg_upload_bind(nbg_ctx *c, const nbg_bind *b);

/* Trace (tests): the hashes "Trace" for the next single attempt, in the reference's
 * names and layouts (nh_trace_fn of neuralhash.h). Costs extra device memory and copies; NULL turns it off. */
void nbg_set_trace(nbg_ctx *c, nh_trace_fn fn, void *ctx);

/* Turn per-phase timing on or off (adds device synchronisation; off by default) and read the last batch's timing. */
void nbg_set_timing(nbg_ctx *c, int on);
void nbg_get_timing(const nbg_ctx *c, nbg_timing *t);
/* Use a captured CUDA graph for the launch sequence of full batches (default on in CUDA builds; NBG_GRAPH=0 turns
 * it off). Returns the previous setting. */
int nbg_set_graph(nbg_ctx *c, int on);
/* Attention backward: the attempts whose probabilities P are stored at a time (the kernels after the first read P back
 * instead of recomputing it, over this many attempts per launch, so that P stays in the L2 cache); 0: every kernel
 * recomputes P over the whole batch. Same bits either way. The default fits the device's L2 cache (0 below sm_80);
 * NBG_ATTN_P=n sets it for new contexts. Clamped to the batch, always 0 on sm_61. Returns the setting in use (-1 on an
 * allocation failure); attempts < 0 only reads it. */
int nbg_set_attn_group(nbg_ctx *c, int attempts);
/* Choose the kernel path (NBG_KERNEL_*); returns the path in use, or -1 if the device cannot run the requested one.
 * The environment variable NBG_KERNEL=tc|dp4a sets the default of new contexts (an override for tests). */
int nbg_set_kernel(nbg_ctx *c, int kernel);
int nbg_get_kernel(const nbg_ctx *c);
/* The kernel path NBG_KERNEL_AUTO selects on a device (by compute capability), or -1 if unsupported (below sm_61). */
int nbg_auto_kernel(int device);
/* Device memory of a model, of one workspace for `batch` attempts, and of both (bytes). */
size_t nbg_model_bytes(const nh_profile *p);
size_t nbg_workspace_bytes(const nh_profile *p, int batch);
size_t nbg_memory_bytes(const nh_profile *p);
/* Free device memory now (bytes), and the number of batch-sized workspaces that fit next to one model. */
size_t nbg_device_free(int device);
int nbg_workers_that_fit(const nh_profile *p, int device, int batch, size_t reserve);

/* Start-up self-test of a device, for every kernel path it supports (TC and DP4A on sm_75+): regenerates the pinned
 * test vectors (R.txt, R_s1.txt and R_s2.txt: every scenario, including the GEXP calibration) with every attempt on
 * the device and compares them byte for byte with copies compiled into the library, then compares full results
 * (every gradient entry) of a set of attempts with the C reference, and checks the batched path against single
 * attempts. Returns 0 if the device matches, nonzero otherwise, with a message in err. A device that fails must not
 * be used. */
int nbg_selftest(int device, char *err, size_t errlen);
int nbg_selftest_kernel(int device, int kernel, char *err, size_t errlen);

/* Re-evaluate an attempt on the OTHER kernel path of the same device (tensor cores <-> dp4a) and compare j, digest
 * and ticket with r. Returns 0 if they agree, 1 if they differ (take the device out of service), -1 if the device has
 * only one path (below sm_75: use nbg_audit instead). The paths share everything but the products, so keep sampled
 * C-reference audits of the shared code. Intended use: every winning nonce before broadcast. */
int nbg_recheck_other_path(nbg_ctx *c, const uint8_t key[32], int lane, int64_t gclip, const nh_result *r);

/* Re-evaluate an attempt with the C reference and compare it with a device result: returns 0 if j, digest and ticket
 * (and r->g, when the device result has it) agree. `bind` is the binding the device attempt ran with (the model's
 * nbg_upload_bind); NULL only for VERIFY_BIND = 0. */
int nbg_audit(const nh_state *s, const nh_dataset *ds, const uint8_t key[32], int lane, int64_t gclip,
              const nbg_bind *bind, const nh_result *device_result);

#ifdef __cplusplus
}
#endif
#endif
