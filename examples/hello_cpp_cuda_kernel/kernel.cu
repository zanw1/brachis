// CUDA multi-language `aegraph`/`eqsat` starter kernel.
// Demonstrates `__global__` / `__device__` lifting, nested loop hotness ranking,
// and automatic unsigned (`uint32_t`, `uint64_t`) domain-fact inference.

#include <stdint.h>

__device__ uint64_t mix_bitmask(uint64_t a, uint64_t b) {
    uint64_t cleared = a & ~b;
    uint64_t doubled = cleared * 2ULL;
    return doubled;
}

__global__ void bitmask_reduce_kernel(
    const uint64_t* masks,
    uint64_t* out,
    uint32_t n,
    uint32_t stride
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }
    uint64_t acc = 0ULL;
    for (uint32_t i = tid; i < n; i += stride) {
        uint64_t low_mask = (1ULL << 6) - 1ULL;
        uint64_t base = masks[i];
        for (uint32_t k = 0; k < 4; k++) {
            uint64_t step = (base * 2ULL) ^ (i % 4);
            uint64_t masked = step & low_mask;
            acc += masked;
        }
    }
    out[tid] = acc;
}
