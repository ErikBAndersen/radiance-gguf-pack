/* ggx_ops.hip -- the gfx1201 rows gguf_exact_qwen4 needs beside the GGUF block family:
 *
 *   unit_transpose       the pack's own op (kernels/common/ggx_schemas.h): y[m, j, i, :] = x[m, i, j, :]
 *                        over each row's [outer, inner] grid of n-wide bf16 units, a copy
 *   embed_lookup_planes  stock's op, for a table whose codes are packed ints of 1 to 7 bits (Q5_0's i5),
 *                        which stock's row declines (it reads 4- and 8-bit codes)
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen. unit_transpose is the series' kernel (8fbdc2f5, libgeneric/gen_model_bf16.hip);
 * the gather is the packed-code case of the series' embed_planes_run (libr4d/r4d_ds41_elem.hip, derived from
 * Radiance's, Copyright 2026 Deadcode and the radiance contributors, Apache-2.0).
 *
 * One thread an output element in both.
 */
#include "r4d_plugin.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"

namespace {

constexpr int kThreads = 256;

/* IEEE half -> float, exactly. */
__device__ __forceinline__ float half_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, f = h & 1023u;
    if (e == 0) {
        const float v = (float)f * 5.9604644775390625e-8f;   /* 2^-24 */
        return s ? -v : v;
    }
    const uint32_t b = s | (e == 31 ? 0x7f800000u : (e + 112u) << 23) | (f << 13);
    float v;
    memcpy(&v, &b, 4);
    return v;
}

__global__ __launch_bounds__(kThreads) void ggx_unit_transpose_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, uint32_t n, uint32_t outer,
    uint32_t inner, uint32_t x_ld, uint32_t y_ld, uint64_t total) {
    const uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
    if (t >= total) return;
    const uint32_t W = n * outer * inner;
    const uint64_t m = t / W;
    const uint32_t e = (uint32_t)(t % W), u = e / n, c = e % n;
    const uint32_t j = u / outer, i = u % outer;
    y[m * y_ld + e] = x[m * x_ld + (i * inner + j) * n + c];
}

/* x[m, i] = code * scale[id, i / G] * mult; a padding or out-of-range id writes a zero row. The scale is
 * bf16 or f32 (`sf32`), or IEEE f16. */
__global__ __launch_bounds__(kThreads) void ggx_embed_packed_kernel(
    const int32_t* __restrict__ tok, long ts, const uint8_t* __restrict__ codes, long rb, int bits, int sgn,
    const void* __restrict__ scale, uint32_t sdt, long sp, uint16_t* __restrict__ x, long xp, int E, int G,
    long V, long voff, float mult, long M) {
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= E) return;
    for (long m = blockIdx.y; m < M; m += gridDim.y) {
        const long id = (long)tok[m * ts] - voff;
        float val = 0.0f;
        if (id >= 0 && id < V) {
            const uint8_t* row = codes + id * rb;
            const long o = (long)i * bits;
            const int sh = (int)(o & 7), h = 1 << (bits - 1);
            uint32_t w = row[o >> 3];
            if (sh + bits > 8) w |= (uint32_t)row[(o >> 3) + 1] << 8;
            const int u = (int)((w >> sh) & ((1u << bits) - 1u));
            const int code = sgn ? (u ^ h) - h : u;
            const long at = id * sp + i / G;
            const float sc = sdt == RAD_F32 ? ((const float*)scale)[at]
                : sdt == RAD_BF16 ? bf16_to_f32(((const uint16_t*)scale)[at])
                                  : half_to_f32(((const uint16_t*)scale)[at]);
            val = (float)code * sc * mult;
        }
        x[m * xp + i] = f32_to_bf16(val);
    }
}

}  /* namespace */

int ggx_rad_embed_packed(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5 || !a->t[0].data || !a->t[1].data || !a->t[2].data || !a->t[4].data) return RAD_E_INVAL;
    const RadTensor &tok = a->t[0], &cd = a->t[1], &sc = a->t[2], &x = a->t[4];
    const long long E = r4d_geti_or(a, "n_embd", 0), V = r4d_geti_or(a, "n_vocab", 0), G = r4d_geti_or(a, "group", 0),
                    voff = r4d_geti_or(a, "vocab_offset", 0);
    if (E <= 0 || E > INT32_MAX || V <= 0 || G <= 0 || E % G || voff < 0 || cd.rank != 2 || cd.shape[0] < V ||
        cd.shape[1] != E || sc.rank != 2 || sc.shape[0] < V || sc.shape[1] != E / G || sc.stride[1] != 1)
        return RAD_E_SHAPE;
    int sgn = 0;
    const int bits = rad_dtype_packed_int(cd.dtype, &sgn);
    if (bits < 1 || bits > 7 || a->t[3].data || tok.dtype != RAD_I32 || x.dtype != RAD_BF16 ||
        (sc.dtype != RAD_F32 && sc.dtype != RAD_F16 && sc.dtype != RAD_BF16))
        return RAD_E_DTYPE;
    long long M = 0, nt = 0;
    const long long xp = r4d_rows_pitch(&x, E, &M), ts = r4d_rows_pitch(&tok, 1, &nt);
    if (xp < 0 || M <= 0 || ts < 0 || nt < M) return RAD_E_SHAPE;
    const unsigned gy = (unsigned)(M < 1024 ? M : 1024);
    return R4D_EMIT(stream, ggx_embed_packed_kernel, dim3((unsigned)((E + kThreads - 1) / kThreads), gy),
                    dim3(kThreads), 0, (const int32_t*)tok.data, (long)ts, (const uint8_t*)cd.data,
                    (long)rad_dtype_bytes(cd.dtype, E), bits, sgn, (const void*)sc.data, sc.dtype,
                    (long)sc.stride[0], (uint16_t*)x.data, (long)xp, (int)E, (int)G, (long)V, (long)voff,
                    (float)r4d_getf(a, "mult", 1.0), (long)M) == 0 ? RAD_OK : RAD_E_DEVICE;
}

int ggx_rad_unit_transpose(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2 || !a->t[0].data || !a->t[1].data) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", 0), O = r4d_geti_or(a, "outer", 0), I = r4d_geti_or(a, "inner", 0);
    if (n <= 0 || O <= 0 || I <= 0 || n * O * I > INT32_MAX) return RAD_E_SHAPE;
    const long long W = n * O * I;
    long long rx = 0, ry = 0;
    const long long x_ld = r4d_rows_pitch(x, W, &rx), y_ld = r4d_rows_pitch(y, W, &ry);
    if (x_ld < 0 || y_ld < 0) return RAD_E_STRIDE;
    if (ry <= 0 || rx < ry || ry > INT32_MAX) return RAD_E_SHAPE;
    const uint64_t total = (uint64_t)ry * (uint64_t)W;
    return R4D_EMIT(stream, ggx_unit_transpose_kernel, dim3((uint32_t)((total + kThreads - 1) / kThreads)),
                    dim3(kThreads), 0, (const uint16_t*)x->data, (uint16_t*)y->data, (uint32_t)n,
                    (uint32_t)O, (uint32_t)I, (uint32_t)x_ld, (uint32_t)y_ld, total) == 0
               ? RAD_OK : RAD_E_DEVICE;
}
