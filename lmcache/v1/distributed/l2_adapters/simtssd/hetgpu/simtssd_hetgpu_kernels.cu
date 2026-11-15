/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * SIMT SSD hetgpu kernels: the in-storage compute fabric of the SIMT
 * SSD, expressed as CUDA kernels and shipped as PTX. FEMU's controller
 * (and the host-side emulator) load this PTX through the CUDA driver
 * API and launch it on a real GPU, so the functional execution runs on
 * hardware while the SSD-side timing (NAND pages, channels, SRAM
 * reduction) stays in the device model.
 *
 * Semantics must stay bit-compatible with the host interpreter in
 * lmcache/v1/distributed/l2_adapters/simtssd/emulator.py (fp32,
 * globally normalized softmax, jagged causal mask).
 */

/*
 * Compiled at runtime via NVRTC (no host-compiler headers involved),
 * so the fixed-width types are declared here instead of including
 * <stdint.h>.
 */
typedef unsigned char uint8_t;

__device__ static int hkvd_lookup(const long long *positions, int n_hkvd,
                                  int token) {
    for (int j = 0; j < n_hkvd; j++) {
        if (positions[j] == (long long)token) {
            return j;
        }
    }
    return -1;
}

/*
 * Stream filter merge: out[h, t, d] merges pre[h, t, d] with app
 * rows. Row t >= n_ctx is an appended query row; otherwise a HKVD
 * position pulls the recomputed app row, everything else keeps the
 * precomputed value.
 */
extern "C" __global__ void simtssd_filter_merge(
    const float *pre, const float *app, const long long *positions,
    float *out, int n_ctx, int n_hkvd, int n_q, int heads, int d) {
    int total = n_ctx + n_q;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)total * heads * d;
    for (; idx < n; idx += (long long)gridDim.x * blockDim.x) {
        int t = (int)(idx / ((long long)heads * d));
        int rem = (int)(idx % ((long long)heads * d));
        int h = rem / d;
        int dd = rem % d;
        const float *src;
        int row;
        int src_rows;
        if (t >= n_ctx) {
            src = app;
            row = n_hkvd + (t - n_ctx);
            src_rows = n_hkvd + n_q;
        } else {
            int j = hkvd_lookup(positions, n_hkvd, t);
            if (j >= 0) {
                src = app;
                row = j;
                src_rows = n_hkvd + n_q;
            } else {
                src = pre;
                row = t;
                src_rows = n_ctx;
            }
        }
        out[((long long)h * total + t) * d + dd] =
            src[((long long)h * src_rows + row) * d + dd];
    }
}

/*
 * Head-batched matmul: out[h, m, n] = scale * a[h, m, k] @ b. When
 * trans_b is set, b is [h, n, k]; otherwise [h, k, n].
 */
extern "C" __global__ void simtssd_matmul(const float *a, const float *b,
                                          float *out, int heads, int m,
                                          int k, int n, int trans_b,
                                          float scale) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)heads * m * n;
    for (; idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int h = (int)(idx / ((long long)m * n));
        int rem = (int)(idx % ((long long)m * n));
        int row = rem / n;
        int col = rem % n;
        const float *ap = a + (long long)h * m * k + (long long)row * k;
        const float *bp = b + (long long)h * (trans_b ? (long long)n * k
                                                      : (long long)k * n);
        float acc = 0.0f;
        for (int i = 0; i < k; i++) {
            float bv = trans_b ? bp[(long long)col * k + i] : bp[(long long)i * n + col];
            acc += ap[i] * bv;
        }
        out[idx] = acc * scale;
    }
}

/*
 * Masked row softmax over the last axis (globally normalized, matching
 * the host interpreter). mask is uint8 [q, n], broadcast over heads.
 */
extern "C" __global__ void simtssd_softmax_masked(const float *x,
                                                  const uint8_t *mask,
                                                  float *out, int heads,
                                                  int q, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * q) {
        return;
    }
    int h = idx / q;
    int row = idx % q;
    const float *xp = x + (long long)idx * n;
    float *op = out + (long long)idx * n;
    float m = -1.0f / 0.0f;
    for (int j = 0; j < n; j++) {
        if (mask[(long long)row * n + j]) {
            m = fmaxf(m, xp[j]);
        }
    }
    if (isinf(m)) {
        m = 0.0f;
    }
    float denom = 0.0f;
    for (int j = 0; j < n; j++) {
        float v = mask[(long long)row * n + j] ? expf(xp[j] - m) : 0.0f;
        op[j] = v;
        denom += v;
    }
    float inv = 1.0f / fmaxf(denom, 1e-30f);
    for (int j = 0; j < n; j++) {
        op[j] *= inv;
    }
}
