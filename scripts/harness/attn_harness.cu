// Measurement only (not part of the repo): the attention of one dumped layer (q, k, v as the GPU reader had them, F16, and the
// reader's own attention output) recomputed by the kernel variants and compared with the exact attention of the same F16 inputs
// (double precision).  attn_harness <L.bin> ...
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace alt {
#include "var.cuh"
}
namespace neu {
#include "final.cuh"
}
namespace c1 {
#include "c1.cuh"
}

__device__ __forceinline__ double h2d(uint16_t x) { return (double) __half2float(__ushort_as_half(x)); }

// one warp per (query, head): max and sum of the exact scores, then the weighted sum of v
__global__ void exact(const uint16_t* q, const uint16_t* k, const uint16_t* v, double* out, int n, int hd, int width) {
    const int qi = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    __shared__ double qs[96];
    __shared__ double red[32][97];
    __shared__ double ML[2];
    for (int d = t; d < hd; d += 32) qs[d] = h2d(q[(size_t) qi * width + h * hd + d]);
    __syncthreads();
    double m = -INFINITY, l = 0;
    for (int j = t; j < n; j += 32) {
        double s = 0;
        for (int d = 0; d < hd; ++d) s += qs[d] * h2d(k[(size_t) j * width + h * hd + d]);
        if (s > m) { l = l * exp(m - s) + 1; m = s; } else l += exp(s - m);
    }
    red[t][0] = m;
    red[t][1] = l;
    __syncthreads();
    if (t == 0) {
        double M = -INFINITY, L = 0;
        for (int i = 0; i < 32; ++i) M = fmax(M, red[i][0]);
        for (int i = 0; i < 32; ++i) L += red[i][1] * exp(red[i][0] - M);
        ML[0] = M;
        ML[1] = L;
    }
    __syncthreads();
    double o[96];
    for (int d = 0; d < hd; ++d) o[d] = 0;
    for (int j = t; j < n; j += 32) {
        double s = 0;
        for (int d = 0; d < hd; ++d) s += qs[d] * h2d(k[(size_t) j * width + h * hd + d]);
        const double p = exp(s - ML[0]);
        for (int d = 0; d < hd; ++d) o[d] += p * h2d(v[(size_t) j * width + h * hd + d]);
    }
    for (int d = 0; d < hd; ++d) red[t][d] = o[d];
    __syncthreads();
    for (int d = t; d < hd; d += 32) {
        double acc = 0;
        for (int i = 0; i < 32; ++i) acc += red[i][d];
        out[(size_t) qi * width + h * hd + d] = acc / ML[1];
    }
}

static void report(const char* name, const std::vector<float>& x, const std::vector<double>& ref, int n, int heads, int hd) {
    const int width = heads * hd;
    double dd = 0, rr = 0, tokmin = 2, rowmax = 0, bias = 0, refabs = 0;
    for (int t = 0; t < n; ++t) {
        double ab = 0, aa = 0, bb = 0;
        for (int h = 0; h < heads; ++h) {
            double rd = 0, rn = 0;
            for (int d = 0; d < hd; ++d) {
                const size_t i = (size_t) t * width + h * hd + d;
                const double a = ref[i], b = x[i];
                ab += a * b; aa += a * a; bb += b * b;
                rd += (a - b) * (a - b); rn += a * a;
                bias += (b - a) * (a > 0 ? 1 : -1);
                refabs += std::fabs(a);
            }
            dd += rd; rr += rn;
            if (rn > 0) rowmax = std::fmax(rowmax, std::sqrt(rd / rn));
        }
        tokmin = std::fmin(tokmin, ab / std::sqrt(aa * bb));
    }
    std::printf("  %-10s rel_rms %.3e  tokmin %.9f  worst head row %.3e  shrink %+.2e\n", name, std::sqrt(dd / rr), tokmin, rowmax, bias / refabs);
}

int main(int argc, char** argv) {
    for (int a = 1; a < argc; ++a) {
        FILE* f = std::fopen(argv[a], "rb");
        int32_t hdr[3];
        if (!f || std::fread(hdr, sizeof hdr, 1, f) != 1) { std::printf("cannot read %s\n", argv[a]); return 1; }
        const int n = hdr[0], heads = hdr[1], hd = hdr[2], width = heads * hd;
        const size_t elems = (size_t) n * width;
        std::vector<uint16_t> h16(3 * elems);
        std::vector<float> fa0(elems), got(elems + (size_t) 64 * width);
        std::fread(h16.data(), 2, h16.size(), f);
        std::fread(fa0.data(), 4, fa0.size(), f);
        std::fclose(f);
        uint16_t* dq;
        float* dout;
        double* dref;
        cudaMalloc(&dq, h16.size() * 2);
        cudaMalloc(&dout, got.size() * 4);
        cudaMalloc(&dref, elems * 8);
        cudaMemcpy(dq, h16.data(), h16.size() * 2, cudaMemcpyHostToDevice);
        const uint16_t *dk = dq + elems, *dv = dq + 2 * elems;
        exact<<<dim3(n, heads), 32>>>(dq, dk, dv, dref, n, hd, width);
        std::vector<double> ref(elems);
        cudaMemcpy(ref.data(), dref, elems * 8, cudaMemcpyDeviceToHost);
        std::printf("%s: n=%d heads=%d hd=%d (%s)\n", argv[a], n, heads, hd, cudaGetErrorString(cudaGetLastError()));
        report("reader", fa0, ref, n, heads, hd);
        const dim3 grid((n + 63) / 64, heads);
        auto run = [&](const char* name, auto launch) {
            cudaMemset(dout, 0, got.size() * 4);
            launch();
            cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
            report(name, got, ref, n, heads, hd);
        };
        run("old", [&] { alt::strata_vit::cuda_attn::attention<80, 0><<<grid, 128>>>(dq, dk, dv, dout, n, 0, n, width, hd); });
        run("numerics", [&] { c1::strata_vit::cuda_attn::launch(dq, dk, dv, dout, n, 0, n, width, hd); });
        run("final", [&] { neu::strata_vit::cuda_attn::launch(dq, dk, dv, dout, n, 0, neu::strata_vit::cuda_attn::tiles(n) * heads, width, hd); });
        cudaFree(dq);
        cudaFree(dout);
        cudaFree(dref);
    }
    return 0;
}
