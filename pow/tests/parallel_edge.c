// Differential fixture for check_parallel_step.sh. Emit all changed arrays.
#include "neuralhash.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static nh_profile p;
static nh_state a;
static int64_t *g[2 * NH_MAX_TENSORS];

int main(int argc, char **argv) {
    if (argc < 2 || nh_profile_load(&p, argv[1])) return 2;
    // Include the parallel threshold, partial final chunks and small tensors.
    for (int i = 0; i < p.ntensors; i++) {
        p.t[i].K = 1;
        p.t[i].N = i < 3 ? 1048576 + i * 17 : 37;
    }
    nh_state_alloc(&a, &p);
    unsigned x = 1;
    for (int i = 0; i < p.ntensors; i++) {
        size_t n = (size_t)p.t[i].K * p.t[i].N;
        memset(a.u[i], 0, n);
        for (int j = 0; j < 2; j++) {
            if ((i + j) % 9 == 1) continue; // untouched in this micro-step
            int64_t *v = g[i + j * p.ntensors] = malloc(n * sizeof(*v));
            if (!v) return 3;
            for (size_t z = 0; z < n; z++) {
                x = x * 1664525 + 1013904223;
                v[z] = (int)(x >> 16) - 32768;
            }
        }
        for (size_t z = 0; z < n; z++) {
            a.m[i][z] = (int)(z % 27) - 13;
            a.w[i][z] = z % 111;
        }
    }
    for (int l = 0; l < 6; l++) {
        int cap = l < 2 ? 1000000000 : l < 4 ? 340000 : 0;
        int rho = nh_step_capped(&a, (const int64_t *const *)g, 1 + l % 2, 100, 388, 1, -16, 600, -16, cap);
        printf("%d %d\n", rho, a.res_e);
        for (int i = 0; i < p.ntensors; i++) {
            size_t n = (size_t)p.t[i].K * p.t[i].N;
            if (fwrite(a.w[i], sizeof(*a.w[i]), n, stdout) != n ||
                fwrite(a.m[i], sizeof(*a.m[i]), n, stdout) != n ||
                fwrite(a.u[i], sizeof(*a.u[i]), n, stdout) != n) return 4;
        }
    }
    return fflush(stdout) != 0;
}
