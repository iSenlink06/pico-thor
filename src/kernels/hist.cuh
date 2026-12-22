#pragma once

// Zero-loss 16-bank shared-memory expert histogram + warp prefix sum for large prefill batches (T >= 512).
__global__ void k_pp_hist(const int* __restrict__ ids,
                          int* cnt,
                          int* off,
                          int* cur,
                          int* active,
                          int* num,
                          int n) {
    constexpr unsigned mask = 0xffffffffu;
    const int e = threadIdx.x, lane = e % 32, warp = e / 32;
    __shared__ unsigned bins[16][256];
    __shared__ unsigned sums[8];
    for (int j = e; j < 4096; j += 512) bins[j / 256][j % 256] = 0;
    __syncthreads();
    for (int i = e; i < n; i += 512) atomicAdd(&bins[warp][ids[i]], 1u);
    __syncthreads();
    const int col = e % 256;
    unsigned c = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) c += bins[j][col];
    unsigned pack = c + (c ? 65536u : 0), v = pack;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned x = __shfl_up_sync(mask, v, d);
        if (lane >= d) v += x;
    }
    if (e < 256 && lane == 31) sums[warp] = v;
    __syncthreads();
    if (e >= 256) return;
    unsigned add = (lane < warp) ? sums[lane] : 0u;
#pragma unroll
    for (int d = 4; d; d >>= 1) add += __shfl_xor_sync(mask, add, d);
    v += __shfl_sync(mask, add, 0);
    unsigned prev = v - pack;
    cnt[e] = c;
    off[e] = cur[e] = prev & 65535u;
    if (c) active[prev >> 16] = e;
    if (e == 255) {
        off[256] = v & 65535u;
        *num = v >> 16;
    }
}
