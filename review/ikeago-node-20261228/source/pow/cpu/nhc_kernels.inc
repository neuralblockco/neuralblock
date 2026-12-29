/* NeuralHash fast CPU engine: the kernels and the thread pool. Included by the engine's copy of the C reference
 * (generated at build time from pow/ref/neuralhash.c, see pow/cpu/README of the build script), at the point where the
 * reference defines lin1, so every helper and type of the reference is in scope here.
 *
 * What the engine changes, and only this:
 *   - dot16 / dot16w (the exact int32 / int64 dot products of int16 operands) run on SIMD: AVX2 (vpmaddwd),
 *     AVX-512 BW (vpmaddwd, 512 bits), AVX-512 VNNI (vpdpwssd), NEON (smlal); every pairwise product sum fits int32
 *     because every operand is within +-Q16 = 32512 (2 * 32512^2 < 2^31), and the int32 lane sums wrap modulo 2^32,
 *     so the result is the reference's whenever the reference's own sum fits (the rules' bounds);
 *   - csum and lin1 run the reference's own functions (csum_ref, lin1_ref) on blocks of rows or columns in parallel:
 *     each output entry depends only on its row, its column and exponents computed per row and per column, so any
 *     partition gives the same entries;
 *   - lin_dw (in nhc_lin_dw.inc) runs its row blocks in parallel.
 * Everything else is the reference's code, unchanged. The engine is self-tested against the reference at start-up
 * (nb-pow's cpu module) on every path, and refuses to run on a mismatch. */
#include <pthread.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define NHC_X86 1
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#define NHC_ARM 1
#endif

/* Paths (nhc_paths reports the ones this CPU runs). */
#define NHC_SCALAR 0
#define NHC_AVX2 1
#define NHC_AVX512 2
#define NHC_AVX512VNNI 3
#define NHC_NEON 4
#define NHC_NPATHS 5

/* The path of the calling thread (-1: the default); workers of the pool take their job's. */
static _Thread_local int nhc_tl_path = -1;
static _Thread_local int nhc_tl_worker = 0;
static int nhc_default_path = 0;
static int nhc_threads = 0; /* 0: not set yet (all online CPUs) */

/* ---------------------------------------------------------------- dot products per path */
#ifdef NHC_X86
__attribute__((target("avx2"))) static int32_t dot16_avx2(const int16_t *a, const int16_t *b, int n) {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 16 <= n; i += 16)
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(a + i)),
                                                      _mm256_loadu_si256((const __m256i *)(b + i))));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    uint32_t r = (uint32_t)_mm_cvtsi128_si32(s);
    for (; i < n; i++) r += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);
    return (int32_t)r;
}
__attribute__((target("avx2"))) static int64_t dot16w_avx2(const int16_t *a, const int16_t *b, int n) {
    __m256i acc = _mm256_setzero_si256(); /* 4 x int64 */
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i p = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(a + i)),
                                      _mm256_loadu_si256((const __m256i *)(b + i)));
        acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p)));
        acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p, 1)));
    }
    int64_t t[4];
    _mm256_storeu_si256((__m256i *)t, acc);
    int64_t r = t[0] + t[1] + t[2] + t[3];
    for (; i < n; i++) r += (int64_t)a[i] * (int64_t)b[i];
    return r;
}
__attribute__((target("avx512f,avx512bw"))) static int32_t dot16_avx512(const int16_t *a, const int16_t *b, int n) {
    __m512i acc = _mm512_setzero_si512();
    int i = 0;
    for (; i + 32 <= n; i += 32)
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_loadu_si512((const void *)(a + i)),
                                                      _mm512_loadu_si512((const void *)(b + i))));
    uint32_t r = (uint32_t)_mm512_reduce_add_epi32(acc);
    for (; i < n; i++) r += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);
    return (int32_t)r;
}
__attribute__((target("avx512f,avx512bw"))) static int64_t dot16w_avx512(const int16_t *a, const int16_t *b, int n) {
    __m512i acc = _mm512_setzero_si512(); /* 8 x int64 */
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i p = _mm512_madd_epi16(_mm512_loadu_si512((const void *)(a + i)), _mm512_loadu_si512((const void *)(b + i)));
        acc = _mm512_add_epi64(acc, _mm512_cvtepi32_epi64(_mm512_castsi512_si256(p)));
        acc = _mm512_add_epi64(acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(p, 1)));
    }
    int64_t r = _mm512_reduce_add_epi64(acc);
    for (; i < n; i++) r += (int64_t)a[i] * (int64_t)b[i];
    return r;
}
__attribute__((target("avx512f,avx512bw,avx512vnni"))) static int32_t dot16_vnni(const int16_t *a, const int16_t *b,
                                                                                    int n) {
    __m512i acc = _mm512_setzero_si512();
    int i = 0;
    for (; i + 32 <= n; i += 32)
        acc = _mm512_dpwssd_epi32(acc, _mm512_loadu_si512((const void *)(a + i)), _mm512_loadu_si512((const void *)(b + i)));
    uint32_t r = (uint32_t)_mm512_reduce_add_epi32(acc);
    for (; i < n; i++) r += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);
    return (int32_t)r;
}
#endif

#ifdef NHC_ARM
static int32_t dot16_neon(const int16_t *a, const int16_t *b, int n) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int16x8_t x = vld1q_s16(a + i), y = vld1q_s16(b + i);
        a0 = vmlal_s16(a0, vget_low_s16(x), vget_low_s16(y));
        a1 = vmlal_high_s16(a1, x, y);
    }
    uint32_t r = (uint32_t)vaddvq_s32(vaddq_s32(a0, a1));
    for (; i < n; i++) r += (uint32_t)((int32_t)a[i] * (int32_t)b[i]);
    return (int32_t)r;
}
static int64_t dot16w_neon(const int16_t *a, const int16_t *b, int n) {
    int64x2_t a0 = vdupq_n_s64(0), a1 = vdupq_n_s64(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int16x8_t x = vld1q_s16(a + i), y = vld1q_s16(b + i);
        a0 = vpadalq_s32(a0, vmull_s16(vget_low_s16(x), vget_low_s16(y)));
        a1 = vpadalq_s32(a1, vmull_high_s16(x, y));
    }
    int64_t r = vaddvq_s64(vaddq_s64(a0, a1));
    for (; i < n; i++) r += (int64_t)a[i] * (int64_t)b[i];
    return r;
}
#endif

static int nhc_path(void) { return nhc_tl_path >= 0 ? nhc_tl_path : nhc_default_path; }

static int32_t dot16(const int16_t *restrict a, const int16_t *restrict b, int n) {
    switch (nhc_path()) {
#ifdef NHC_X86
    case NHC_AVX2: return dot16_avx2(a, b, n);
    case NHC_AVX512: return dot16_avx512(a, b, n);
    case NHC_AVX512VNNI: return dot16_vnni(a, b, n);
#endif
#ifdef NHC_ARM
    case NHC_NEON: return dot16_neon(a, b, n);
#endif
    default: return dot16_ref(a, b, n);
    }
}

static int64_t dot16w(const int16_t *restrict a, const int16_t *restrict b, int n) {
    switch (nhc_path()) {
#ifdef NHC_X86
    case NHC_AVX2: return dot16w_avx2(a, b, n);
    case NHC_AVX512:
    case NHC_AVX512VNNI: return dot16w_avx512(a, b, n);
#endif
#ifdef NHC_ARM
    case NHC_NEON: return dot16w_neon(a, b, n);
#endif
    default: return dot16w_ref(a, b, n);
    }
}

/* ---------------------------------------------------------------- thread pool */
/* One parallel region at a time for the whole process: a caller that finds the pool busy (another attempt's region,
 * or a worker of the pool itself) runs its items on its own thread, in order. Items are taken from a shared counter. */
typedef void (*nhc_fn)(void *ctx, int item);
static pthread_mutex_t nhc_mu = PTHREAD_MUTEX_INITIALIZER, nhc_region = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t nhc_cv_go = PTHREAD_COND_INITIALIZER, nhc_cv_done = PTHREAD_COND_INITIALIZER;
static int nhc_nworkers = 0, nhc_busy = 0;
static unsigned long nhc_gen = 0;
static struct {
    nhc_fn fn;
    void *ctx;
    int n, path, next;
} nhc_job;

static int nhc_take(void) {
    int i = -1;
    pthread_mutex_lock(&nhc_mu);
    if (nhc_job.next < nhc_job.n) i = nhc_job.next++;
    pthread_mutex_unlock(&nhc_mu);
    return i;
}

static void *nhc_worker(void *arg) {
    (void)arg;
    nhc_tl_worker = 1;
    unsigned long seen = 0;
    for (;;) {
        pthread_mutex_lock(&nhc_mu);
        while (nhc_gen == seen) pthread_cond_wait(&nhc_cv_go, &nhc_mu);
        seen = nhc_gen;
        pthread_mutex_unlock(&nhc_mu);
        nhc_tl_path = nhc_job.path;
        for (int i; (i = nhc_take()) >= 0;) nhc_job.fn(nhc_job.ctx, i);
        pthread_mutex_lock(&nhc_mu);
        if (--nhc_busy == 0) pthread_cond_signal(&nhc_cv_done);
        pthread_mutex_unlock(&nhc_mu);
    }
    return NULL;
}

static int nhc_thread_count(void) {
    if (nhc_threads > 0) return nhc_threads;
#ifdef _WIN32
    long n = (long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    return n > 0 ? (int)(n > 256 ? 256 : n) : 1;
}

/* Runs fn(ctx, i) for i in [0, n). */
static void nhc_parallel(int n, nhc_fn fn, void *ctx) {
    int want = nhc_thread_count();
    if (n <= 1 || want <= 1 || nhc_tl_worker || pthread_mutex_trylock(&nhc_region) != 0) {
        for (int i = 0; i < n; i++) fn(ctx, i);
        return;
    }
    pthread_mutex_lock(&nhc_mu);
    while (nhc_nworkers < want - 1) {
        pthread_t t;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setstacksize(&at, (size_t)8 << 20);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        int ok = pthread_create(&t, &at, nhc_worker, NULL) == 0;
        pthread_attr_destroy(&at);
        if (!ok) break;
        nhc_nworkers++;
    }
    nhc_job.fn = fn;
    nhc_job.ctx = ctx;
    nhc_job.n = n;
    nhc_job.next = 0;
    nhc_job.path = nhc_path();
    nhc_busy = nhc_nworkers;
    nhc_gen++;
    pthread_cond_broadcast(&nhc_cv_go);
    pthread_mutex_unlock(&nhc_mu);
    nhc_tl_worker = 1; /* the caller takes items too; nothing it runs opens a region of its own */
    for (int i; (i = nhc_take()) >= 0;) fn(ctx, i);
    nhc_tl_worker = 0;
    pthread_mutex_lock(&nhc_mu);
    while (nhc_busy > 0) pthread_cond_wait(&nhc_cv_done, &nhc_mu);
    pthread_mutex_unlock(&nhc_mu);
    pthread_mutex_unlock(&nhc_region);
}

/* ---------------------------------------------------------------- csum and lin1 over blocks */
static void csum_ref(int R, int N, int K, int cz, const int16_t *A, const int32_t *eA, const uint8_t *lA,
                     const int16_t *Bt, const int32_t *eB, const uint8_t *lB, i64 QA, i64 QB, i64 *Cv, int32_t *Ce);

typedef struct {
    int R, N, K, cz, nq, by_rows, step;
    const int16_t *A, *Bt;
    const int32_t *eA, *eB;
    const uint8_t *lA, *lB;
    i64 QA, QB;
    i64 *Cv;
    int32_t *Ce;
} csum_job_t;

static void csum_item(void *ctx, int item) {
    const csum_job_t *j = (const csum_job_t *)ctx;
    if (j->by_rows) {
        int r0 = item * j->step, rb = j->R - r0 < j->step ? j->R - r0 : j->step;
        csum_ref(rb, j->N, j->K, j->cz, j->A + (size_t)r0 * j->K, j->eA + (size_t)r0 * j->nq, j->lA + (size_t)r0 * j->nq,
                 j->Bt, j->eB, j->lB, j->QA, j->QB, j->Cv + (size_t)r0 * j->N, j->Ce + (size_t)r0 * j->N);
        return;
    }
    int n0 = item * j->step, nb = j->N - n0 < j->step ? j->N - n0 : j->step;
    i64 *cv = NEW(i64, (size_t)j->R * nb);
    int32_t *ce = NEW(int32_t, (size_t)j->R * nb);
    csum_ref(j->R, nb, j->K, j->cz, j->A, j->eA, j->lA, j->Bt + (size_t)n0 * j->K, j->eB + (size_t)n0 * j->nq,
             j->lB + (size_t)n0 * j->nq, j->QA, j->QB, cv, ce);
    for (int r = 0; r < j->R; r++) {
        memcpy(j->Cv + (size_t)r * j->N + n0, cv + (size_t)r * nb, sizeof(i64) * nb);
        memcpy(j->Ce + (size_t)r * j->N + n0, ce + (size_t)r * nb, sizeof(int32_t) * nb);
    }
    free(cv);
    free(ce);
}

static void csum(int R, int N, int K, int cz, const int16_t *A, const int32_t *eA, const uint8_t *lA,
                 const int16_t *Bt, const int32_t *eB, const uint8_t *lB, i64 QA, i64 QB, i64 *Cv, int32_t *Ce) {
    const int th = nhc_thread_count();
    if (th <= 1 || nhc_tl_worker || (i64)R * N * K < ((i64)1 << 22)) {
        csum_ref(R, N, K, cz, A, eA, lA, Bt, eB, lB, QA, QB, Cv, Ce);
        return;
    }
    csum_job_t j = {R, N, K, cz, K / cz, R >= 4 * th, 0, A, Bt, eA, eB, lA, lB, QA, QB, Cv, Ce};
    int total = j.by_rows ? R : N, parts = 4 * th;
    j.step = (total + parts - 1) / parts;
    if (!j.by_rows && j.step < 16) j.step = 16;
    nhc_parallel((total + j.step - 1) / j.step, csum_item, &j);
}

static void lin1_ref(int T, int K, int N, const int16_t *x, const int32_t *Ex, const wcopy_t *w, const int16_t *bias,
                     i64 *yv, int32_t *ye);

typedef struct {
    int T, K, N, step;
    const int16_t *x;
    const int32_t *Ex;
    const wcopy_t *w;
    const int16_t *bias;
    i64 *yv;
    int32_t *ye;
} lin1_job_t;

static void lin1_item(void *ctx, int item) {
    const lin1_job_t *j = (const lin1_job_t *)ctx;
    int t0 = item * j->step, tb = j->T - t0 < j->step ? j->T - t0 : j->step;
    lin1_ref(tb, j->K, j->N, j->x + (size_t)t0 * j->K, j->Ex + t0, j->w, j->bias, j->yv + (size_t)t0 * j->N,
             j->ye + (size_t)t0 * j->N);
}

static void lin1(int T, int K, int N, const int16_t *x, const int32_t *Ex, const wcopy_t *w, const int16_t *bias,
                 i64 *yv, int32_t *ye) {
    const int th = nhc_thread_count();
    if (th <= 1 || nhc_tl_worker || T < 2) {
        lin1_ref(T, K, N, x, Ex, w, bias, yv, ye);
        return;
    }
    lin1_job_t j = {T, K, N, (T + 4 * th - 1) / (4 * th), x, Ex, w, bias, yv, ye};
    nhc_parallel((T + j.step - 1) / j.step, lin1_item, &j);
}

/* ---------------------------------------------------------------- engine API */
#ifdef NHC_X86
#include <cpuid.h>
/* The CPU's features from cpuid, and whether the operating system saves the registers they use (xgetbv, XCR0), read
 * directly: GCC, Clang, Apple Clang and MinGW all provide <cpuid.h>, while __builtin_cpu_supports needs a compiler
 * runtime Apple's toolchain does not ship. This only chooses the path; every path is checked against the reference. */
static unsigned long long nhc_xcr0(void) {
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long)hi << 32) | lo;
}
static unsigned nhc_x86_paths(void) {
    unsigned a, b, c, d, m = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    const int osxsave = (c >> 27) & 1, avx = (c >> 28) & 1;
    if (!osxsave || !avx) return 0;
    const unsigned long long xcr0 = nhc_xcr0();
    const int ymm_os = (xcr0 & 0x6) == 0x6;    /* SSE and AVX state */
    const int zmm_os = (xcr0 & 0xE6) == 0xE6;  /* plus the opmask and the upper ZMM state */
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    if (ymm_os && ((b >> 5) & 1)) m |= 1u << NHC_AVX2;                                   /* AVX2 */
    if (zmm_os && ((b >> 16) & 1) && ((b >> 30) & 1)) m |= 1u << NHC_AVX512;             /* AVX-512F and BW */
    if (((m >> NHC_AVX512) & 1) && ((c >> 11) & 1)) m |= 1u << NHC_AVX512VNNI;            /* AVX-512 VNNI */
    return m;
}
#endif
/* The paths this CPU runs: bit p set for path p (the scalar path always). */
unsigned nhc_paths(void) {
    unsigned m = 1u << NHC_SCALAR;
#ifdef NHC_X86
    m |= nhc_x86_paths();
#endif
#ifdef NHC_ARM
    m |= 1u << NHC_NEON;
#endif
    return m;
}

/* The path of the calling thread's attempts (-1: the process default). Returns -1 for a path this CPU lacks. */
int nhc_set_thread_path(int path) {
    if (path >= 0 && (path >= NHC_NPATHS || !((nhc_paths() >> path) & 1))) return -1;
    nhc_tl_path = path;
    return 0;
}

/* The process default path. Returns -1 for a path this CPU lacks. */
int nhc_set_default_path(int path) {
    if (path < 0 || path >= NHC_NPATHS || !((nhc_paths() >> path) & 1)) return -1;
    nhc_default_path = path;
    return 0;
}

/* Threads per attempt (the pool's size plus the caller); 0: all online CPUs. Call before the first attempt. */
void nhc_set_threads(int n) { nhc_threads = n < 0 ? 0 : n; }
int nhc_get_threads(void) { return nhc_thread_count(); }
