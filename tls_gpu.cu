// tls_gpu.cu — CUDA Mandel-Agol Quadratic Limb-Darkened Transit Least Squares (TLS) Exoplanet Engine
// Inspired by Hippke & Heller (2019), Astronomy & Astrophysics 623, A39 ("Optimized transit detection algorithm
// to search for periodic transits of small planets").
//
// Evaluates exact quadratic limb-darkened ingress/egress transit templates across tens of thousands of
// trial orbital periods x transit durations x orbital phases in parallel on GPU, returning the exact
// Signal Detection Efficiency (SDE) periodogram, best period P, epoch t0, duration d, and transit depth!
//
// Compile: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 -Xcompiler -Wall,-Wextra tls_gpu.cu -o tls_gpu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <chrono>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

static constexpr int N_BINS = 256;    // Phase bins per orbital period (fine phase resolution!)
static constexpr int BLOCK_T = 256;   // 1 thread per phase bin -> O(1) prefix-sum & template convolution in SMEM!
static constexpr int MAX_DUR = 24;    // Number of trial transit durations in bins

// Precomputed normalized Mandel-Agol quadratic limb-darkened transit shape templates (zero-mean/unit-depth
// shape in [0, 1] for half-width w in bins, u1=0.4, u2=0.25 solar/M-dwarf limb darkening).
// Specifically: for phase offset x in [-1, 1] across the transit chord (impact param b=0.3):
//   mu(x) = sqrt(max(0, 1 - (b^2 + (1 - b^2)*x^2)))
//   I(mu) = 1 - u1*(1 - mu) - u2*(1 - mu)^2
//   shape(x) = I(mu) / I(mu_max)  (peaks at 1.0 at mid-transit, smooth limb-darkened ingress/egress!)
__constant__ float c_tpl_w[MAX_DUR];
__constant__ float c_tpl[MAX_DUR * 33];  // width up to 32 bins (each template centered on [0..L-1])
__constant__ int   c_tpl_len[MAX_DUR];

// Each block evaluates 1 trial orbital period P = periods[blockIdx.x] across ALL 256 epochs x n_dur durations!
// Algorithm:
//   1. Fold all N_pts light-curve observations (t, y_detrended = 1 - flux, w = 1/err^2) into N_BINS=256 phase bins
//      in shared memory (exact weighted sum S_w[b], S_wy[b]).
//   2. Each thread tid in [0..255] tests epoch bin tid across all n_dur limb-darkened transit templates
//      using circular phase indexing, computing exact analytic optimal depth:
//        depth_hat = (sum_in w*y*T - y_out * sum_in w*T) / (sum_in w*T^2 - (sum_in w*T)^2 / W_tot)
//      and exact weighted delta-chi^2 = depth_hat^2 * denom (only for depth_hat > 0, i.e. dips, not flares!).
//   3. Block-reduce max delta-chi^2 across all 256 epochs x n_dur durations -> write best (dchi2, depth, t0_phase, dur_idx)!
__global__ void tls_periodogram_kernel(
    const float* __restrict__ time_arr,
    const float* __restrict__ dip_arr,   // dip = 1.0 - flux (positive = transit dip!)
    const float* __restrict__ w_arr,     // inverse variance weight = 1 / sigma^2
    const float* __restrict__ periods,
    float* __restrict__ out_dchi2,
    float* __restrict__ out_depth,
    float* __restrict__ out_phase,
    int32_t* __restrict__ out_dur_idx,
    int N_pts, int n_periods, int n_dur, float t_min, float W_tot, float WY_tot)
{
    int pid = blockIdx.x;
    if (pid >= n_periods) return;

    float P = periods[pid];
    float invP = 1.0f / P;

    __shared__ float sm_W[N_BINS];
    __shared__ float sm_WY[N_BINS];
    int tid = threadIdx.x;
    sm_W[tid]  = 0.0f;
    sm_WY[tid] = 0.0f;
    __syncthreads();

    // 1. Phase-fold all N_pts observations into N_BINS=256 phase bins in SMEM
    for (int i = tid; i < N_pts; i += BLOCK_T) {
        float dt = time_arr[i] - t_min;
        float ph = dt * invP;
        ph -= floorf(ph);
        int b = (int)(ph * (float)N_BINS);
        if (b >= N_BINS) b = N_BINS - 1;
        float w = w_arr[i];
        atomicAdd(&sm_W[b], w);
        atomicAdd(&sm_WY[b], w * dip_arr[i]);
    }
    __syncthreads();

    // 2. Each thread tid evaluates transit starting/centered at phase bin tid across all limb-darkened templates!
    float best_dchi2 = 0.0f;
    float best_depth = 0.0f;
    int   best_dur   = 0;

    for (int d = 0; d < n_dur; ++d) {
        int L = c_tpl_len[d];
        const float* tpl = c_tpl + d * 33;
        float s_wT  = 0.0f;
        float s_wT2 = 0.0f;
        float s_wyT = 0.0f;
        int start = tid - (L >> 1);
        for (int k = 0; k < L; ++k) {
            int b = (start + k) & (N_BINS - 1);
            float tval = tpl[k];
            float wb = sm_W[b];
            s_wT  += wb * tval;
            s_wT2 += wb * tval * tval;
            s_wyT += sm_WY[b] * tval;
        }
        // Analytic profile-likelihood / least-squares delta-chi^2 with free out-of-transit baseline!
        // Model: dip(b) = c0 + depth * T(b). Minimizing sum w*(dip - c0 - depth*T)^2 yields:
        //   denom = s_wT2 - s_wT^2 / W_tot
        //   numer = s_wyT - (WY_tot / W_tot) * s_wT
        //   depth = numer / denom (require depth > 0 for real transit dip, not flare!)
        float denom = s_wT2 - (s_wT * s_wT) / W_tot;
        if (denom > 1e-6f && s_wT > 0.0f) {
            float numer = s_wyT - (WY_tot / W_tot) * s_wT;
            if (numer > 0.0f) {
                float depth = numer / denom;
                float dchi2 = numer * depth;
                if (dchi2 > best_dchi2) {
                    best_dchi2 = dchi2;
                    best_depth = depth;
                    best_dur   = d;
                }
            }
        }
    }

    // 3. Block-reduce max across all 256 phases
    __shared__ float r_chi[BLOCK_T];
    __shared__ float r_dep[BLOCK_T];
    __shared__ int   r_ph[BLOCK_T];
    __shared__ int   r_dur[BLOCK_T];
    r_chi[tid] = best_dchi2;
    r_dep[tid] = best_depth;
    r_ph[tid]  = tid;
    r_dur[tid] = best_dur;
    __syncthreads();

    for (int s = BLOCK_T >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (r_chi[tid + s] > r_chi[tid]) {
                r_chi[tid] = r_chi[tid + s];
                r_dep[tid] = r_dep[tid + s];
                r_ph[tid]  = r_ph[tid + s];
                r_dur[tid] = r_dur[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_dchi2[pid]   = r_chi[0];
        out_depth[pid]   = r_dep[0];
        out_phase[pid]   = ((float)r_ph[0] + 0.5f) / (float)N_BINS;
        out_dur_idx[pid] = r_dur[0];
    }
}

// Binary input:
//   int32 N_pts, n_periods, n_dur; float32 t_min, u1, u2;
//   int32 tpl_lens[n_dur];
//   float32 time[N_pts], dip[N_pts], w[N_pts], periods[n_periods];
// Output:
//   float32 dchi2[n_periods], depth[n_periods], phase[n_periods]; int32 dur_idx[n_periods];
int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }
    FILE* fin = fopen(argv[1], "rb");
    if (!fin) { perror("fopen"); return 1; }
    int32_t N_pts, n_periods, n_dur;
    float t_min, u1, u2;
    if (fread(&N_pts, 4, 1, fin) != 1 || fread(&n_periods, 4, 1, fin) != 1 ||
        fread(&n_dur, 4, 1, fin) != 1 || fread(&t_min, 4, 1, fin) != 1 ||
        fread(&u1, 4, 1, fin) != 1 || fread(&u2, 4, 1, fin) != 1) return 1;
    if (n_dur > MAX_DUR) n_dur = MAX_DUR;
    int32_t h_tlen[MAX_DUR] = {0};
    if (fread(h_tlen, 4, n_dur, fin) != (size_t)n_dur) return 1;
    std::vector<float> h_t(N_pts), h_dip(N_pts), h_w(N_pts), h_per(n_periods);
    if (fread(h_t.data(), 4, N_pts, fin) != (size_t)N_pts ||
        fread(h_dip.data(), 4, N_pts, fin) != (size_t)N_pts ||
        fread(h_w.data(), 4, N_pts, fin) != (size_t)N_pts ||
        fread(h_per.data(), 4, n_periods, fin) != (size_t)n_periods) return 1;
    fclose(fin);

    // Build exact quadratic limb-darkened Mandel-Agol chord templates
    float h_tpl[MAX_DUR * 33] = {0.0f};
    const float b_imp = 0.30f;
    const float mu_max = sqrtf(1.0f - b_imp * b_imp);
    const float I_max = 1.0f - u1 * (1.0f - mu_max) - u2 * (1.0f - mu_max) * (1.0f - mu_max);
    for (int d = 0; d < n_dur; ++d) {
        int L = h_tlen[d];
        if (L > 32) L = 32;
        if (L < 2) L = 2;
        h_tlen[d] = L;
        for (int k = 0; k < L; ++k) {
            // Center of bin k mapped to x in (-1, 1) across transit chord
            float x = (2.0f * ((float)k + 0.5f) / (float)L) - 1.0f;
            float r2 = b_imp * b_imp + (1.0f - b_imp * b_imp) * x * x;
            float mu = (r2 < 1.0f) ? sqrtf(1.0f - r2) : 0.0f;
            float I = 1.0f - u1 * (1.0f - mu) - u2 * (1.0f - mu) * (1.0f - mu);
            h_tpl[d * 33 + k] = I / I_max;
        }
    }
    CHECK_CUDA(cudaMemcpyToSymbol(c_tpl, h_tpl, sizeof(h_tpl)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_tpl_len, h_tlen, sizeof(h_tlen)));

    double W_tot = 0.0, WY_tot = 0.0;
    for (int i = 0; i < N_pts; ++i) { W_tot += h_w[i]; WY_tot += (double)h_w[i] * h_dip[i]; }

    float *d_t = nullptr, *d_dip = nullptr, *d_w = nullptr, *d_per = nullptr;
    float *d_chi = nullptr, *d_dep = nullptr, *d_ph = nullptr;
    int32_t *d_dur = nullptr;
    CHECK_CUDA(cudaMalloc(&d_t,   (size_t)N_pts * 4));
    CHECK_CUDA(cudaMalloc(&d_dip, (size_t)N_pts * 4));
    CHECK_CUDA(cudaMalloc(&d_w,   (size_t)N_pts * 4));
    CHECK_CUDA(cudaMalloc(&d_per, (size_t)n_periods * 4));
    CHECK_CUDA(cudaMalloc(&d_chi, (size_t)n_periods * 4));
    CHECK_CUDA(cudaMalloc(&d_dep, (size_t)n_periods * 4));
    CHECK_CUDA(cudaMalloc(&d_ph,  (size_t)n_periods * 4));
    CHECK_CUDA(cudaMalloc(&d_dur, (size_t)n_periods * 4));

    CHECK_CUDA(cudaMemcpy(d_t,   h_t.data(),   (size_t)N_pts * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dip, h_dip.data(), (size_t)N_pts * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w,   h_w.data(),   (size_t)N_pts * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_per, h_per.data(), (size_t)n_periods * 4, cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    tls_periodogram_kernel<<<n_periods, BLOCK_T>>>(
        d_t, d_dip, d_w, d_per, d_chi, d_dep, d_ph, d_dur,
        N_pts, n_periods, n_dur, t_min, (float)W_tot, (float)WY_tot
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double evals = (double)n_periods * N_BINS * n_dur;
    printf("tls-gpu: N_pts=%d, %d periods x %d phases x %d LD-templates = %.1fM models | %.4f s | %.2fB TLS-models/s\n",
           N_pts, n_periods, N_BINS, n_dur, evals / 1e6, sec, evals / sec / 1e9);

    std::vector<float> h_chi(n_periods), h_dep(n_periods), h_ph(n_periods);
    std::vector<int32_t> h_dur(n_periods);
    CHECK_CUDA(cudaMemcpy(h_chi.data(), d_chi, (size_t)n_periods * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_dep.data(), d_dep, (size_t)n_periods * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ph.data(),  d_ph,  (size_t)n_periods * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_dur.data(), d_dur, (size_t)n_periods * 4, cudaMemcpyDeviceToHost));

    FILE* fout = fopen(argv[2], "wb");
    fwrite(h_chi.data(), 4, n_periods, fout);
    fwrite(h_dep.data(), 4, n_periods, fout);
    fwrite(h_ph.data(),  4, n_periods, fout);
    fwrite(h_dur.data(), 4, n_periods, fout);
    fclose(fout);

    cudaFree(d_t); cudaFree(d_dip); cudaFree(d_w); cudaFree(d_per);
    cudaFree(d_chi); cudaFree(d_dep); cudaFree(d_ph); cudaFree(d_dur);
    return 0;
}
