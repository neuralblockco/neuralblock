// Compare ordered binding roots around the parallel loop threshold.
#include "neuralhash.h"
#include <stdio.h>

int main(void) {
    const int sizes[] = {0, 1, 17, 1023, 1024, 1025, 40333};
    for (size_t j = 0; j < sizeof(sizes) / sizeof(sizes[0]); j++) {
        nh_bsum b = {0};
        int n = sizes[j];
        uint8_t out[32];
        if (n) nh_bsum_alloc(&b, n);
        for (size_t i = 0; i < (size_t)n * NH_BIND_CHUNK; i++) b.chunk[i] = (int32_t)(i * 45121u + 17u);
        nh_bind_root(&b, out);
        if (fwrite(out, 1, sizeof(out), stdout) != sizeof(out)) return 1;
        if (n) nh_bsum_free(&b);
    }
    return fflush(stdout) != 0;
}
