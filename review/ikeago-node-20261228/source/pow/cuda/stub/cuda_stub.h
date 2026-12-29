/* Minimal CUDA runtime declarations for the device-side syntax check of `build.sh ptx` (clang's NVPTX back end without
 * a CUDA toolkit). Not used by real builds: nvcc provides the runtime. Host-side runtime calls are declared so that
 * the host parts of the file parse; nothing is linked. */
#pragma once
#include <stddef.h>
#define __CUDACC__ 1
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __grid_constant__ __attribute__((grid_constant))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#ifdef __cplusplus
#include <string>
#include <thread>
#include <vector>
#endif
#define __noinline__ __attribute__((noinline))
#define __align__(n) __attribute__((aligned(n)))
#include "__clang_cuda_builtin_vars.h"
struct dim3 {
    unsigned x, y, z;
    __host__ __device__ dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct uint4 {
    unsigned x, y, z, w;
};
__device__ static inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return uint4{a, b, c, d}; }
struct __attribute__((aligned(16))) int4 {
    int x, y, z, w;
};
__device__ static inline int4 make_int4(int a, int b, int c, int d) { return int4{a, b, c, d}; }
typedef int cudaError_t;
typedef struct CUstream_st *cudaStream_t;
typedef struct CUgraph_st *cudaGraph_t;
typedef struct CUgraphExec_st *cudaGraphExec_t;
enum { cudaSuccess = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaStreamNonBlocking = 1,
       cudaStreamCaptureModeThreadLocal = 1, cudaDevAttrMultiProcessorCount = 16,
       cudaDevAttrMaxSharedMemoryPerBlockOptin = 97, cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
       cudaFuncAttributePreferredSharedMemoryCarveout = 9 };
struct cudaDeviceProp {
    int major, minor, l2CacheSize;
};
extern "C" {
cudaError_t cudaGetDeviceCount(int *);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp *, int);
cudaError_t cudaSetDevice(int);
cudaError_t cudaGetDevice(int *);
cudaError_t cudaDeviceGetAttribute(int *, int, int);
cudaError_t cudaFuncSetAttribute(const void *, int, int);
cudaError_t cudaMalloc(void **, size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMemset(void *, int, size_t);
cudaError_t cudaMemsetAsync(void *, int, size_t, cudaStream_t);
cudaError_t cudaMemcpyAsync(void *, const void *, size_t, int, cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *, unsigned);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamBeginCapture(cudaStream_t, int);
cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t *);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t *, cudaGraph_t, unsigned long long);
cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
cudaError_t cudaGraphDestroy(cudaGraph_t);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t);
cudaError_t cudaGetLastError(void);
cudaError_t cudaMemGetInfo(size_t *, size_t *);
const char *cudaGetErrorString(cudaError_t);
}
extern "C" int cudaConfigureCall(dim3 g, dim3 b, size_t sh = 0, cudaStream_t s = 0);
/* device intrinsics used by the kernels (clang provides the builtins) */
__device__ static inline int __dp4a(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ static inline unsigned long long __cvta_generic_to_shared(const void *p) {
    unsigned long long r;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(r) : "l"(p));
    return r;
}
__device__ static inline int __clzll(long long x) { return __builtin_clzll((unsigned long long)x) * (x != 0) + 64 * (x == 0); }
__device__ static inline int __clz(int x) { return x ? __builtin_clz((unsigned)x) : 32; }
__device__ static inline unsigned __umulhi(unsigned a, unsigned b) { return (unsigned)(((unsigned long long)a * b) >> 32); }
__device__ static inline void __trap() { __builtin_trap(); }
template <class T> __device__ static inline T __ldg(const T *p) { return *p; }
__device__ int atomicMax(int *, int);
__device__ long long atomicMax(long long *, long long);
__device__ unsigned atomicAdd(unsigned *, unsigned);
__device__ int atomicAdd(int *, int);
__device__ unsigned long long atomicAdd(unsigned long long *, unsigned long long);
__device__ int __shfl_xor_sync(unsigned, int, int);
__device__ int __syncthreads_and(int);
__device__ int __any_sync(unsigned, int);
__device__ long long __shfl_xor_sync(unsigned, long long, int);
__device__ int __shfl_sync(unsigned, int, int);
__device__ unsigned __shfl_sync(unsigned, unsigned, int);
__device__ long long __shfl_sync(unsigned, long long, int);
template <class F, class... A> static inline void launch_stub(F, A...) {}
#define cudaStreamPerThread ((cudaStream_t)2)
