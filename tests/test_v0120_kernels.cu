#include "common.cuh"
#include "weights.cuh"
#include "kernels/dense.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace pico;

namespace {

void* test_alloc(void* ctx, size_t bytes) {
    auto* ptrs = static_cast<std::vector<void*>*>(ctx);
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, (bytes + 255ull) & ~255ull));
    ptrs->push_back(p);
    return p;
}

__global__ void k_test_ld_v8_ef(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n_v8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_v8) return;
    uint32_t w[8];
    ld_v8_ef_u32(src + (size_t)i * 32, w);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst + (size_t)i * 32);
#pragma unroll
    for (int j = 0; j < 8; ++j) d32[j] = w[j];
}

__global__ void k_quant_bf16_to_fp8_ref(const __nv_bfloat16* __restrict__ src,
                                        uint8_t* __restrict__ dst,
                                        float* __restrict__ rscale,
                                        int N, int K) {
    int r = blockIdx.x;
    if (r >= N) return;
    float mx = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        mx = fmaxf(mx, fabsf(bf16_to_f32(src[(size_t)r * K + k])));
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    mx = warp_reduce_max(mx);
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_max((lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float sc = (sm[0] > 1e-12f) ? (sm[0] / 448.0f) : 1.0f;
    float inv = 1.0f / sc;
    if (threadIdx.x == 0) rscale[r] = sc;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        dst[(size_t)r * K + k] = f32_to_fp8_e4m3(bf16_to_f32(src[(size_t)r * K + k]) * inv);
    }
}

__global__ void k_exact_ref_fp32_dot(const uint8_t* __restrict__ w_fp8,
                                     const float* __restrict__ row_s,
                                     const __nv_bfloat16* __restrict__ w_bf16,
                                     bool is_fp8,
                                     const __nv_bfloat16* __restrict__ X,
                                     float* __restrict__ logits,
                                     int M, int N, int K) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (r >= N || m >= M) return;
    double acc = 0.0;
    const __nv_bfloat16* xm = X + (size_t)m * K;
    if (is_fp8) {
        const uint8_t* wr = w_fp8 + (size_t)r * K;
        float sc = row_s[r];
        for (int k = 0; k < K; ++k) {
            acc += (double)(fp8_e4m3_to_f32(wr[k]) * sc) * (double)bf16_to_f32(xm[k]);
        }
    } else {
        const __nv_bfloat16* wr = w_bf16 + (size_t)r * K;
        for (int k = 0; k < K; ++k) {
            acc += (double)bf16_to_f32(wr[k]) * (double)bf16_to_f32(xm[k]);
        }
    }
    logits[(size_t)m * N + r] = (float)acc;
}

bool test_ld_v8_ef() {
    const int n_v8 = 4096;
    const size_t bytes = (size_t)n_v8 * 32;
    std::vector<uint8_t> h_src(bytes), h_dst(bytes, 0);
    for (size_t i = 0; i < bytes; ++i) h_src[i] = (uint8_t)((i * 131 + 17) & 0xFF);
    uint8_t *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), bytes, cudaMemcpyHostToDevice));
    k_test_ld_v8_ef<<<(n_v8 + 255) / 256, 256>>>(d_src, d_dst, n_v8);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    if (h_src != h_dst) {
        fprintf(stderr, "[FAIL] test_ld_v8_ef mismatch\n");
        return false;
    }
    printf("[PASS] test_ld_v8_ef (n_v8=%d bit-exact)\n", n_v8);
    return true;
}

bool test_cert_lmhead_case(cublasHandle_t cublas, int N, int K, bool use_fp8, bool flat_mode) {
    std::mt19937 rng(use_fp8 ? (flat_mode ? 101 : 102) : (flat_mode ? 201 : 202));
    std::normal_distribution<float> nd(0.0f, 0.02f);

    std::vector<__nv_bfloat16> h_w((size_t)N * K);
    for (size_t i = 0; i < (size_t)N * K; ++i) h_w[i] = __float2bfloat16(nd(rng));

    // Prepare M=16 query vectors in realistic scale (RMS~2 -> ||x|| ~ 90)
    const int kMaxTestM = 16;
    std::vector<__nv_bfloat16> h_x((size_t)kMaxTestM * K);
    std::normal_distribution<float> xd(0.0f, 2.0f);
    for (int m = 0; m < kMaxTestM; ++m) {
        for (int k = 0; k < K; ++k) h_x[(size_t)m * K + k] = __float2bfloat16(xd(rng));
    }

    if (!flat_mode) {
        // Plant distinct strong target rows matching real LLM logit margin (+15..+30 over noise)
        // Plus near-runner-up rows separated by only 0.05..0.5 to stress-test 0-ULP!
        for (int m = 0; m < kMaxTestM; ++m) {
            int win_r = (m * 997 + 123) % N;
            int run_r = (win_r + 7) % N;
            for (int k = 0; k < K; ++k) {
                float xk = __bfloat162float(h_x[(size_t)m * K + k]);
                h_w[(size_t)win_r * K + k] = __float2bfloat16(0.008f * xk);
                h_w[(size_t)run_r * K + k] = __float2bfloat16(0.0079f * xk);
            }
        }
    }

    __nv_bfloat16* d_w_bf16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w_bf16, (size_t)N * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_w_bf16, h_w.data(), (size_t)N * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    DenseMat lm{};
    lm.N = N;
    lm.K = K;
    std::vector<void*> allocs;
    if (use_fp8) {
        lm.dtype = DenseDType::FP8;
        lm.fp8 = static_cast<uint8_t*>(test_alloc(&allocs, (size_t)N * K));
        lm.row_scale = static_cast<float*>(test_alloc(&allocs, (size_t)N * sizeof(float)));
        k_quant_bf16_to_fp8_ref<<<N, 256>>>(d_w_bf16, lm.fp8, lm.row_scale, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_w_bf16));
        d_w_bf16 = nullptr;
    } else {
        lm.dtype = DenseDType::BF16;
        lm.bf16 = d_w_bf16;
    }

    if (!cert_build_nvfp4_lm_head(lm, test_alloc, &allocs, 0)) {
        fprintf(stderr, "[FAIL] cert_build_nvfp4_lm_head failed\n");
        return false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    __nv_bfloat16* d_X = nullptr;
    __nv_bfloat16* d_scratch = nullptr;
    void* d_aux = nullptr;
    float* d_logits = nullptr;
    float* d_ref_logits = nullptr;
    int32_t* d_cert_out = nullptr;
    int32_t* d_ref_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, (size_t)kMaxTestM * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_X, h_x.data(), (size_t)kMaxTestM * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_scratch, 16ull << 20));
    CUDA_CHECK(cudaMalloc(&d_aux, 8ull << 20));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)kMaxTestM * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_logits, (size_t)kMaxTestM * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cert_out, kMaxTestM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ref_out, kMaxTestM * sizeof(int32_t)));

    // Compute exact ground-truth FP32 logits & argmax
    dim3 rg((N + 255) / 256, kMaxTestM);
    k_exact_ref_fp32_dot<<<rg, 256>>>(lm.fp8, lm.row_scale, lm.bf16, use_fp8, d_X, d_ref_logits, kMaxTestM, N, K);
    argmax_rows_f32(d_ref_logits, d_ref_out, kMaxTestM, N, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_ref(kMaxTestM);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_out, kMaxTestM * sizeof(int32_t), cudaMemcpyDeviceToHost));

    const int ms[] = {1, 2, 4, 6, 8, 11, 16};
    for (int M : ms) {
        lm_head_argmax_f32(cublas, lm, d_X, d_cert_out, M, d_scratch, d_aux, d_logits, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> h_cert(M);
        CUDA_CHECK(cudaMemcpy(h_cert.data(), d_cert_out, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            if (h_cert[m] != h_ref[m]) {
                fprintf(stderr, "[FAIL] cert mismatch (%s flat=%d M=%d m=%d): cert=%d vs exact_ref=%d\n",
                        use_fp8 ? "FP8" : "BF16", (int)flat_mode, M, m, h_cert[m], h_ref[m]);
                return false;
            }
        }
    }

    // Read survivor counts for M=1..16 right out of d_aux (layout: 4 * 256B aligned header)
    uint32_t h_surv[16] = {};
    CUDA_CHECK(cudaMemcpy(h_surv, static_cast<uint8_t*>(d_aux) + 3 * 256, 16 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("[PASS] cert_lmhead (%s flat=%d N=%d K=%d M={1,2,4,6,8,11,16}): 0 mismatches! (last M=16 surv[0]=%u)\n",
           use_fp8 ? "FP8" : "BF16", (int)flat_mode, N, K, h_surv[0]);

    for (void* p : allocs) CUDA_CHECK(cudaFree(p));
    if (d_w_bf16) CUDA_CHECK(cudaFree(d_w_bf16));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_aux));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_ref_logits));
    CUDA_CHECK(cudaFree(d_cert_out));
    CUDA_CHECK(cudaFree(d_ref_out));
    return true;
}

bool bench_full_vocab(cublasHandle_t cublas) {
    // Full Qwen3.5 vocab N=248320, K=2048 latency comparison on local GPU
    const int N = 248320, K = 2048;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<__nv_bfloat16> h_w((size_t)N * K);
    for (size_t i = 0; i < (size_t)N * K; ++i) h_w[i] = __float2bfloat16(nd(rng));

    std::vector<__nv_bfloat16> h_x((size_t)11 * K);
    std::normal_distribution<float> xd(0.0f, 2.0f);
    for (int m = 0; m < 11; ++m) {
        for (int k = 0; k < K; ++k) h_x[(size_t)m * K + k] = __float2bfloat16(xd(rng));
        int win = (m * 7919 + 42) % N;
        for (int k = 0; k < K; ++k) h_w[(size_t)win * K + k] = __float2bfloat16(0.008f * __bfloat162float(h_x[(size_t)m * K + k]));
    }

    __nv_bfloat16* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, (size_t)N * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), (size_t)N * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    DenseMat lm{};
    lm.N = N; lm.K = K; lm.dtype = DenseDType::FP8;
    std::vector<void*> allocs;
    lm.fp8 = static_cast<uint8_t*>(test_alloc(&allocs, (size_t)N * K));
    lm.row_scale = static_cast<float*>(test_alloc(&allocs, (size_t)N * sizeof(float)));
    k_quant_bf16_to_fp8_ref<<<N, 256>>>(d_w, lm.fp8, lm.row_scale, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_w));

    if (!cert_build_nvfp4_lm_head(lm, test_alloc, &allocs, 0)) return false;
    CUDA_CHECK(cudaDeviceSynchronize());

    __nv_bfloat16 *d_X = nullptr, *d_scratch = nullptr;
    void* d_aux = nullptr;
    float* d_logits = nullptr;
    int32_t *d_out_cert = nullptr, *d_out_base = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, (size_t)11 * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_X, h_x.data(), (size_t)11 * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_scratch, 16ull << 20));
    CUDA_CHECK(cudaMalloc(&d_aux, 8ull << 20));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)11 * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_cert, 11 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_base, 11 * sizeof(int32_t)));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    for (int M : {1, 4, 8}) {
        // Verify exact match vs baseline lm_head_f32 + argmax_rows_f32
        lm_head_f32(cublas, lm, d_X, d_logits, M, d_scratch, 0);
        argmax_rows_f32(d_logits, d_out_base, M, N, 0);
        lm_head_argmax_f32(cublas, lm, d_X, d_out_cert, M, d_scratch, d_aux, d_logits, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t surv0 = 0;
        CUDA_CHECK(cudaMemcpy(&surv0, static_cast<uint8_t*>(d_aux) + 3 * 256, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        std::vector<int32_t> hb(M), hc(M);
        CUDA_CHECK(cudaMemcpy(hb.data(), d_out_base, M * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hc.data(), d_out_cert, M * 4, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            if (hb[m] != hc[m]) {
                fprintf(stderr, "[FAIL] Full vocab mismatch M=%d m=%d: cert=%d vs base=%d\n", M, m, hc[m], hb[m]);
                return false;
            }
        }

        // Time baseline vs cert
        auto bench = [&](auto fn) {
            fn(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(e0));
            for (int i = 0; i < 20; ++i) fn();
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return ms / 20.0f;
        };
        float ms_base = bench([&]() {
            lm_head_f32(cublas, lm, d_X, d_logits, M, d_scratch, 0);
            argmax_rows_f32(d_logits, d_out_base, M, N, 0);
        });
        float ms_cert = bench([&]() {
            lm_head_argmax_f32(cublas, lm, d_X, d_out_cert, M, d_scratch, d_aux, d_logits, 0);
        });
        printf("[BENCH sm_86 full 248320x2048 M=%d] base=%.3f ms vs cert=%.3f ms (%.2fx, surv[0]=%u/%.1f%%)\n",
               M, ms_base, ms_cert, ms_base / ms_cert, surv0, 100.0 * surv0 / N);
    }

    for (void* p : allocs) CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_aux));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_out_cert));
    CUDA_CHECK(cudaFree(d_out_base));
    return true;
}

} // namespace

int main() {
    setenv("PICO_CERT_MAX_M", "16", 1);
    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));

    if (!test_ld_v8_ef()) return 1;
    if (!test_cert_lmhead_case(cublas, 16384, 2048, /*fp8=*/true,  /*flat=*/false)) return 1;
    if (!test_cert_lmhead_case(cublas, 16384, 2048, /*fp8=*/true,  /*flat=*/true))  return 1;
    if (!test_cert_lmhead_case(cublas, 16384, 2048, /*fp8=*/false, /*flat=*/false)) return 1;
    if (!test_cert_lmhead_case(cublas, 16384, 2048, /*fp8=*/false, /*flat=*/true))  return 1;
    if (!bench_full_vocab(cublas)) return 1;

    CUBLAS_CHECK(cublasDestroy(cublas));
    printf("ALL v0.12.0 CUDA KERNEL TESTS PASSED!\n");
    return 0;
}
