/* NeuralHash fast CPU engine: the weight gradient over row blocks in parallel. Included by the engine's copy of the C
 * reference right before the reference's lin_dw (renamed lin_dw_ref), which the GEXP calibration still uses: its
 * running maximum is shared by all entries. The body is the reference's lin_dw with the loop over row blocks of 16
 * run as pool items; each entry's terms, and so its gradient, are the same (gfin_entry writes one entry and reads
 * only its terms). */
static void lin_dw_ref(gctx_t *g, int ti, int T, int K, int N, const i64 *xv, const int32_t *xe, const i64 *dv,
                       const int32_t *de, const dw_extra_t *ex);

typedef struct {
    gctx_t *g;
    int ti, T, K, N, nb, RB;
    const int16_t *xcT, *gcT;
    const int32_t *exc, *egc;
    const uint8_t *lxc, *lgc;
    const dw_extra_t *ex;
} dw_job_t;

static void dw_item(void *ctx, int item) {
    const dw_job_t *j = (const dw_job_t *)ctx;
    const int k0 = item * j->RB, rb = j->K - k0 < j->RB ? j->K - k0 : j->RB, N = j->N, K = j->K;
    i64 *Cv = NEW(i64, (size_t)rb * N);
    int32_t *Ce = NEW(int32_t, (size_t)rb * N);
    i64 *tv = NEW(i64, 1 + 16384);
    int32_t *te = NEW(int32_t, 1 + 16384);
    csum(rb, N, j->T, TB, j->xcT + (size_t)k0 * j->T, j->exc + (size_t)k0 * j->nb, j->lxc + (size_t)k0 * j->nb, j->gcT,
         j->egc, j->lgc, Q8, Q8, Cv, Ce);
    for (int kk = 0; kk < rb; kk++)
        for (int n = 0; n < N; n++) {
            int k = k0 + kk, m = 1;
            tv[0] = Cv[(size_t)kk * N + n];
            te[0] = Ce[(size_t)kk * N + n];
            if (j->ex)
                for (int a = j->ex->first[n]; a < j->ex->first[n + 1]; a++) {
                    int t = j->ex->list[a];
                    tv[m] = j->ex->gy[t] * j->ex->x8[(size_t)t * K + k];
                    te[m++] = j->ex->eg + j->ex->Ex[t];
                }
            gfin_entry(j->g, j->ti, (size_t)k * N + n, tv, te, m);
        }
    free(Cv);
    free(Ce);
    free(tv);
    free(te);
}

static void lin_dw(gctx_t *g, int ti, int T, int K, int N, const i64 *xv, const int32_t *xe, const i64 *dv,
                   const int32_t *de, const dw_extra_t *ex) {
    if (g->calib || nhc_thread_count() <= 1 || nhc_tl_worker) {
        lin_dw_ref(g, ti, T, K, N, xv, xe, dv, de, ex);
        return;
    }
    int nb = T / TB;
    int16_t *xcT = NEW(int16_t, (size_t)K * T), *gcT = NEW(int16_t, (size_t)N * T);
    int32_t *exc = NEW(int32_t, (size_t)K * nb), *egc = NEW(int32_t, (size_t)N * nb);
    uint8_t *lxc = NEW(uint8_t, (size_t)K * nb), *lgc = NEW(uint8_t, (size_t)N * nb);
    cblkT(T, K, xv, xe, Q8, xcT, exc, lxc);
    cblkT(T, N, dv, de, Q8, gcT, egc, lgc);
    dw_job_t j = {g, ti, T, K, N, nb, 16, xcT, gcT, exc, egc, lxc, lgc, ex};
    nhc_parallel((K + j.RB - 1) / j.RB, dw_item, &j);
    free(xcT);
    free(gcT);
    free(exc);
    free(egc);
    free(lxc);
    free(lgc);
}
