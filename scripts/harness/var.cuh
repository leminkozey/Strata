// tools/vision/own/vit_attn_cuda.cuh - the fused attention of the CUDA tower (STRATA_VIT_FA=1, sm80+): scores, online softmax and P*V in one kernel.
#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace strata_vit {
namespace cuda_attn {

constexpr int kQueries = 64, kKeys = 64, kThreads = 128;

// fragment layouts: https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_bf(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

__device__ __forceinline__ uint32_t pack_bf162(float lo, float hi) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    uint32_t u;
    memcpy(&u, &h, sizeof u);
    return u;
}

__device__ __forceinline__ uint32_t pair(const uint16_t* p) { return *(const uint32_t*) p; }

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    uint32_t u;
    memcpy(&u, &h, sizeof u);
    return u;
}

// q comes scaled by 1 / sqrt(hd), as in the GEMM path
template <int DP, int V>
__global__ void __launch_bounds__(kThreads) attention(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                                    const uint16_t* __restrict__ v, float* __restrict__ out,
                                                    int n, int q0, int qc, int width, int hd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // + 8: rows stay aligned to 16 bytes, and the eight rows of a fragment read fall on different banks
    __shared__ __align__(16) uint16_t keys[kKeys][DP + 8];
    __shared__ __align__(16) uint16_t values[kKeys][DP + 8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = lane / 4, col = 2 * (lane % 4);
    const int qw = q0 + blockIdx.x * kQueries + warp * 16;
    const size_t hoff = (size_t) blockIdx.y * hd;
    uint32_t qa[DP / 16][4] = {};
#pragma unroll
    for (int d = 0; d < DP / 16; ++d) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int qi = qw + row + (a % 2) * 8, dim = d * 16 + col + (a / 2) * 8;
            if (qi < q0 + qc && dim < hd) qa[d][a] = pair(q + (size_t) qi * width + hoff + dim);
        }
    }
    float o[DP / 8][4] = {};
    float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0, 0};
    for (int k0 = 0; k0 < n; k0 += kKeys) {
        __syncthreads();
        for (int i = threadIdx.x; i < kKeys * (DP / 8); i += kThreads) {
            const int key = i / (DP / 8), dim = (i % (DP / 8)) * 8;
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + key < n && dim < hd) {
                const size_t g = (size_t) (k0 + key) * width + hoff + dim;
                kk = *(const uint4*) (k + g);
                vv = *(const uint4*) (v + g);
                if (V == 2) {
                    uint16_t* h = (uint16_t*) &vv;
                    for (int x = 0; x < 8; x += 2) {
                        const uint32_t b = pack_bf162(__half2float(__ushort_as_half(h[x])), __half2float(__ushort_as_half(h[x + 1])));
                        memcpy(&h[x], &b, 4);
                    }
                }
            }
            *(uint4*) &keys[key][dim] = kk;
            *(uint4*) &values[key][dim] = vv;
        }
        __syncthreads();
        float s[kKeys / 8][4] = {};
#pragma unroll
        for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
            for (int d = 0; d < DP / 16; ++d)
                mma(s[j], qa[d], pair(&keys[j * 8 + row][d * 16 + col]), pair(&keys[j * 8 + row][d * 16 + col + 8]));
            // F16 scores, as the GEMM path's score product writes them
#pragma unroll
            for (int e = 0; e < 4; ++e)
                s[j][e] = k0 + j * 8 + col + e % 2 < n ? (V == 0 ? __half2float(__float2half_rn(s[j][e])) : s[j][e]) : -INFINITY;
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float tile_max = -INFINITY;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) tile_max = fmaxf(tile_max, fmaxf(s[j][2*r], s[j][2*r+1]));
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1, 4));
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2, 4));
            const float next = fmaxf(mx[r], tile_max), correction = V == 4 ? ex2((mx[r] - next) * 1.44269504f) : expf(mx[r] - next);
            float tile_sum = 0;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    s[j][2*r+e] = V == 4 ? ex2(fmaf(s[j][2*r+e], 1.44269504f, -next * 1.44269504f)) : expf(s[j][2*r+e] - next);
                    tile_sum += s[j][2*r+e];
                }
            }
            tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 1, 4);
            tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 2, 4);
            sum[r] = sum[r] * correction + tile_sum;
            mx[r] = next;
#pragma unroll
            for (int d = 0; d < DP / 8; ++d) { o[d][2*r] *= correction; o[d][2*r+1] *= correction; }
        }
        // the C fragments of two score blocks of 8 keys are the A fragment of 16 keys of P, so P stays in registers
#pragma unroll
        for (int t = 0; t < kKeys / 16; ++t) {
            uint32_t pa[4], pl[4];
            for (int x = 0; x < 4; ++x) {
                const float a = s[2*t + x / 2][(x % 2) * 2], b = s[2*t + x / 2][(x % 2) * 2 + 1];
                if (V == 2) { pa[x] = pack_bf162(a, b); continue; }
                pa[x] = pack_half2(a, b);
                const __half2 h = *(const __half2*) &pa[x];
                pl[x] = pack_half2(a - __low2float(h), b - __high2float(h));
            }
            // ldmatrix .trans reads V, stored by key, as the B fragments of P*V: no transposed copy of V
            const uint16_t* vrow = &values[t * 16 + (lane & 15)][(lane >> 4) * 8];
#pragma unroll
            for (int d = 0; d < DP / 8; d += 2) {
                uint32_t vb[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(vb[0]), "=r"(vb[1]), "=r"(vb[2]), "=r"(vb[3])
                             : "r"((uint32_t) __cvta_generic_to_shared(vrow + d * 8)));
                if (V == 2) {
                    mma_bf(o[d], pa, vb[0], vb[1]);
                    mma_bf(o[d + 1], pa, vb[2], vb[3]);
                    continue;
                }
                mma(o[d], pa, vb[0], vb[1]);
                mma(o[d + 1], pa, vb[2], vb[3]);
                if (V == 3) {
                    mma(o[d], pl, vb[0], vb[1]);
                    mma(o[d + 1], pl, vb[2], vb[3]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int qi = qw + row + r * 8;
        if (qi >= q0 + qc) continue;
#pragma unroll
        for (int d = 0; d < DP / 8; ++d) {
#pragma unroll
            for (int e = 0; e < 2; ++e) if (d * 8 < hd) out[(size_t) qi * width + hoff + d * 8 + col + e] = o[d][2*r+e] / sum[r];
        }
    }
#endif
}

using Kernel = void (*)(const uint16_t*, const uint16_t*, const uint16_t*, float*, int, int, int, int, int);

template <int V>
inline Kernel kernel_for_v(int hd) {
    switch ((hd + 15) / 16) {
        case 1: return attention<16, V>;
        case 2: return attention<32, V>;
        case 3: return attention<48, V>;
        case 4: return attention<64, V>;
        case 5: return attention<80, V>;
        case 6: return attention<96, V>;
    }
    return nullptr;
}

inline Kernel kernel_for(int hd) {
    if (hd % 8 != 0) return nullptr;
    static const int var = std::getenv("STRATA_VIT_FA_VAR") ? std::atoi(std::getenv("STRATA_VIT_FA_VAR")) : 0;
    switch (var) {
        case 1: return kernel_for_v<1>(hd);
        case 2: return kernel_for_v<2>(hd);
        case 3: return kernel_for_v<3>(hd);
        case 4: return kernel_for_v<4>(hd);
    }
    return kernel_for_v<0>(hd);
}

// on the current device.  ptxVersion is the __CUDA_ARCH__ the body was compiled for: below 80 the kernel is empty, also on a newer card
inline bool available(int hd) {
    const Kernel f = kernel_for(hd);
    cudaFuncAttributes a{};
    if (f && cudaFuncGetAttributes(&a, f) == cudaSuccess) return a.ptxVersion >= 80;
    (void) cudaGetLastError();
    return false;
}

inline void launch(const uint16_t* q, const uint16_t* k, const uint16_t* v, float* out, int n, int q0, int qc, int width, int hd) {
    kernel_for(hd)<<<dim3((qc + kQueries - 1) / kQueries, width / hd), kThreads>>>(q, k, v, out, n, q0, qc, width, hd);
}

}  // namespace cuda_attn
}  // namespace strata_vit
