// r4d_ggml_q4kw.hip -- gemm_nt_ggml / logits_gemm_ggml over q4_K blocks at decode heights (M <= 48) with
// the bf16 WMMA, gfx1201 (called from r4d_ds41_ggml's gg_gemm ahead of the multi-row form and the stock
// gemv, which stay the fallbacks). The weight is llama.cpp's q4_K blocks row after row (144 bytes a 256
// values: d, dmin, scales[12], qs[128]); x is bf16, y bf16 (gemm) or f32 (logits).
//
// Why: the decode band's stock and multi-row kernels form every product with scalar f32 VALU work, about
// 34 VALU operations a weight value at 16 rows: a DFlash2 verify pass (16 rows) of Muse Glimmer's trunk
// costs 4.5x a decode pass with the multi-row form, 7x without. The matrix unit takes the rows for free:
// the kernel streams the weight once a 16-row pass and is bound by that stream at every M of the band.
//
// The arithmetic. Block value k of sub-block s (32 values) is w = d1 q - m1, d1 = d sc and m1 = dmin m
// exactly as libref forms them (f16 widened exactly, 6-bit factors: both products exact in f32). The
// WMMA takes the nibble q itself (0..15, exact in bf16) as the B operand and x as A, so each product is
// exact; per sub-block P = sum q x and Sx = sum x (a WMMA against ones, which puts Sx in the D layout)
// fold into the f32 accumulator as acc = fma(P, d1, acc); acc = fma(Sx, -m1, acc). Products in order of
// the sub-blocks, the sub-block's 32 inside two WMMAs, so every output's operations depend on K (and N,
// through the K split below) alone: a row's bits are the same at every M of the band, M = 1 included (the
// band's promise; S and D generate from the same logits). Against libref's sum (d1 q - m1) x the values
// differ within ggcheck's decode bounds (2^-16 sum |x w| a probe group, 2^-8 |y| + 2^-10 sum |x w| dense).
// Non-finite input: an infinite x meets q = 0 in the WMMA (inf * 0 = NaN) where libref has inf * -m1; an
// output is non-finite either way, as in the prefill kernel (gg_wm_kernel).
//
// The layout. B: lane (n = lane % 16, half h = lane / 16) holds 8 k of column n; a lane half takes bytes
// 16h .. 16h + 15 of a chunk's 32 qs bytes, whose low nibbles are values 16h .. 16h + 15 of sub-block 2j
// and high nibbles the same of sub-block 2j + 1: WMMA step t (0, 1) of a sub-block, element e is the
// sub-block's value 16h + 8t + e, and A's lane (row = lane % 16, h) element e holds x[row][the same value].
// A wave owns two column tiles (32 weight rows) and a run of K: K in 128-value half blocks (U = K / 128),
// part p of KS taking [p U / KS, (p + 1) U / KS). A block is 8 waves = 8 / KS column groups x KS parts; the
// parts meet in LDS and add in part order from 0.0f. KS (1, 2, 4, 8) depends on N and K only. Rows in passes
// of 16 (a launch each; one 16-row tile a launch, the weight read once a pass), a 1D grid, the chained form.
//
// Where it runs: from a measured crossover M of the shape on. At M = 1 a multi-row form (one decode a value, a
// scalar product a row) beats the WMMA, which spends a 16-row tile, the conversion and the Sx sums on one row
// (card, glq4kf q1: Muse Glimmer's trunk at M = 1 x0.79 with q4kw at every M, decode 23.0 against 29.2 tok/s).
// kKwFrom lists, per (N, K), the first M this kernel takes; below it gg_gemm's old path (the multi-row form or
// the stock gemv) serves the call. A shape not listed: from kKwFromOther on (4, the largest first M measured), so
// an unmeasured shape keeps the one-row paths at decode and gets this kernel for a drafter's verify pass. The
// choice is a function of (M, N, K) alone, so a call repeats its path and its bits.
// Bits across the crossover: each path keeps a row's bits at every M it serves (here: K-only sum order; the old
// path: the multi-row forms are the stock gemv's bytes, r4d_selftest --mrcheck), but a row computed below the
// crossover and the same row computed above it may differ in the last bits (both within ggcheck's decode
// bounds of libref). The engine allows that: a kernel's reduction may depend on M (spec.md, "Determinism":
// the fp8 GEMM's split count from M), a run repeats, and a prefix hit under prefix-resume: exact replays the
// cold run's chunks, so it takes the same paths. What it costs: a DFlash2 verify pass (M = 16) and a decode
// step (M = 1) no longer give the same logits for the same row, so drafter on and off can part on a near-tie.
//
// RADIANCE_GG_Q4K_WMMA: 1 (the default) this kernel from the measured crossover on, 0 off (the multi-row form /
// stock gemv at every M, as before), 2 this kernel at every M of the band (no crossover; for A/B and the
// selftest); read once and logged once (stderr) with the crossover table, any other value logged as unknown
// and the default kept. r4d_gg_q4kw_set overrides it (r4d_selftest: --mrcheck / --perfmr compare the
// multi-row form with the stock gemv with it off; --q4kwcheck runs both paths and the crossover).
#include "r4d.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
typedef float kw_v8f __attribute__((ext_vector_type(8)));
#if defined(RAD_HIP_STRICT_BUILTINS)   // the builtin names its bf16 operands short
typedef short kw_v8bf __attribute__((ext_vector_type(8)));
#else
typedef __bf16 kw_v8bf __attribute__((ext_vector_type(8)));
#endif
typedef unsigned kw_u4 __attribute__((ext_vector_type(4)));
constexpr int kKwWaves = 8, kKwNT = 2, kKwBB = 144, kKwMaxM = 48;

/* The measured crossover: the first M (of 1..48) this kernel takes at (N, K); below it the multi-row form / stock
 * gemv. Card perfgg, glq4kf q1 (R9700, gfx1201, us a call, weights rotated past 256 MiB, mean of 50): old = the
 * multi-row forms of r4d_ds41_gg_mr_forms.h (or the stock gemv where it lists none), kw = this kernel. A tie
 * (within 1 %) goes to this kernel, so one path serves every M from there on; M = 3 was not measured (the
 * neighbours decide it). */
struct KwFrom { int N, K, from; };
constexpr KwFrom kKwFrom[] = {
    { 4096, 6656, 2 },     /* Glimmer attn_q / attn gate: M1 old 69.6 kw 79.0; M2 73.0 / 55.6; M4 94.4 / 56.5 */
    { 256, 6656, 3 },      /* Glimmer attn_k / attn_v: M1 8.0 / 10.9; M2 10.3 / 10.7; M4 15.3 / 10.8 */
    { 6656, 4096, 4 },     /* Glimmer attn_o: M1 51.9 (stock) / 56.9; M2 43.2 / 48.8; M4 60.4 / 50.5; M3 the M2 form */
    { 6656, 19968, 2 },    /* Glimmer ffn_down: M1 154.0 / 221.1; M2 194.0 / 194.7 (tie); M4 262.9 / 196.4 */
    { 39936, 6656, 2 },    /* Glimmer ffn_gate_up: M1 287.1 / 365.4; M2 362.0 / 359.3 (tie); M4 457.8 / 360.6 */
    { 202048, 6656, 2 },   /* Glimmer head (f32 out): not timed on the card; M1 taken as gate_up's (same K) */
};
constexpr int kKwFromN = (int)(sizeof kKwFrom / sizeof kKwFrom[0]);
/* The first M for a shape the table does not list: the largest crossover measured. In the pack the path below it
 * at M = 1 is the one-row GEMV (r4d_ggml_k1.hip), which the table's card run did not race. */
constexpr int kKwFromOther = 4;
/* The table the entry reads (tests/r4d_emu includes this unit and points it at its own). */
const KwFrom* g_kw_tab = kKwFrom;
int g_kw_tab_n = kKwFromN;
/* The first M this kernel takes at (N, K) by the table: kKwFromOther for a shape it does not list. */
int kw_from_tab(int N, int K) {
    for (int i = 0; i < g_kw_tab_n; ++i)
        if (g_kw_tab[i].N == N && g_kw_tab[i].K == K) return g_kw_tab[i].from;
    return kKwFromOther;
}

struct KwArgs {
    const uint8_t* w;
    const uint16_t* x;
    void* y;
    long long w_ld, x_ld, y_ld;
    int M, N, K, KS;
};

/* IEEE half -> float exactly (subnormals, infinities, NaN payloads), as r4d_ds41_ggml's gg_h2f. */
__device__ __forceinline__ float kw_h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    const float sub = __uint_as_float(__float_as_uint((float)m * 0x1p-24f) | s);
    const uint32_t nb = e == 0x1fu ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    return e == 0u ? sub : __uint_as_float(nb);
}
__device__ __forceinline__ uint32_t kw_byte(uint32_t w, int i) { return (w >> (8 * i)) & 0xffu; }
/* Bytes I, I + 1 of v (each 0..15) as a bf16 pair, exactly: v_cvt_f32_ubyte, then the high halves paired. */
template <int I>
__device__ __forceinline__ uint32_t kw_bf2(uint32_t v) {
    const float f0 = (float)((v >> (8 * I)) & 0xffu), f1 = (float)((v >> (8 * I + 8)) & 0xffu);
    return __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
}
/* The B fragment of one WMMA step: 8 nibbles of qs dwords d0 (elements 0..3) and d1 (4..7), the low
 * nibbles (sub-block 2j) or the high ones (2j + 1). */
template <int HI>
__device__ __forceinline__ kw_u4 kw_frag(uint32_t d0, uint32_t d1) {
    const uint32_t v0 = (HI ? d0 >> 4 : d0) & 0x0F0F0F0Fu, v1 = (HI ? d1 >> 4 : d1) & 0x0F0F0F0Fu;
    kw_u4 b;
    b.x = kw_bf2<0>(v0); b.y = kw_bf2<2>(v0);
    b.z = kw_bf2<0>(v1); b.w = kw_bf2<2>(v1);
    return b;
}
__device__ __forceinline__ kw_v8f kw_mma(kw_u4 a, kw_u4 b, kw_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(kw_v8bf, a),
                                                              __builtin_bit_cast(kw_v8bf, b), c);
}
__device__ __forceinline__ void kw_put(uint16_t* p, float v) { *p = (uint16_t)(bf16_hi_rne_nan(v) >> 16); }
__device__ __forceinline__ void kw_put(float* p, float v) { *p = v; }

/* MR: the accumulator values a lane folds (rows 8h .. 8h + MR - 1 of the tile): min(M, 8) rounded up to a
 * power of two; a row's operations are the same at every MR that holds it. */
template <int MR, typename OT, class CH>
__global__ __launch_bounds__(kKwWaves * 32) void q4kw_kernel(KwArgs A) {
    if (CH::on) r4d_chain_wait();
    __shared__ float sP[kKwWaves][kKwNT][16][16];
    const int lane = (int)threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int KS = A.KS, GPB = kKwWaves / KS;
    const int grp = (int)blockIdx.x * GPB + wave / KS, part = wave % KS;
    const int U = A.K >> 7;
    const int u0 = part * U / KS, u1 = (part + 1) * U / KS;
    /* My columns (a column past N reads row N - 1 and is never written). */
    const uint8_t* rw[kKwNT];
#pragma unroll
    for (int t = 0; t < kKwNT; ++t) {
        int n = grp * 32 + 16 * t + c;
        n = n < A.N ? n : A.N - 1;
        rw[t] = A.w + (size_t)n * (size_t)A.w_ld;
    }
    /* My activation row (a row past M: zeros, no loads). */
    const bool xl = c < A.M;
    const uint16_t* xr = A.x + (size_t)(xl ? c : 0) * (size_t)A.x_ld + 16 * h;
    kw_v8f acc[kKwNT];
#pragma unroll
    for (int t = 0; t < kKwNT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t][e] = 0.f;
    const kw_v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const kw_u4 ones = {0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u};
    /* A half block's words, one ahead: the header (d, dmin, scales) and the lane's 16 qs bytes of each
     * of the two chunks, per tile. */
    kw_u4 Hn[kKwNT], Qn[kKwNT][2];
    auto load = [&](int u) {
        const int b = u >> 1, hb = u & 1;
#pragma unroll
        for (int t = 0; t < kKwNT; ++t) {
            const uint8_t* p = rw[t] + (size_t)b * kKwBB;
            Hn[t] = *(const kw_u4*)(const void*)p;
            Qn[t][0] = *(const kw_u4*)(const void*)(p + 16 + 64 * hb + 16 * h);
            Qn[t][1] = *(const kw_u4*)(const void*)(p + 48 + 64 * hb + 16 * h);
        }
    };
    if (u0 < u1) load(u0);
    for (int u = u0; u < u1; ++u) {
        kw_u4 Hc[kKwNT], Qc[kKwNT][2];
#pragma unroll
        for (int t = 0; t < kKwNT; ++t) { Hc[t] = Hn[t]; Qc[t][0] = Qn[t][0]; Qc[t][1] = Qn[t][1]; }
        if (u + 1 < u1) load(u + 1);
        const int hb = u & 1;
        float dd[kKwNT], dm[kKwNT];
#pragma unroll
        for (int t = 0; t < kKwNT; ++t) { dd[t] = kw_h2f(Hc[t].x & 0xffffu); dm[t] = kw_h2f(Hc[t].x >> 16); }
#pragma unroll
        for (int G = 0; G < 4; ++G) {   /* sub-block 4 hb + G: chunk G >> 1, nibbles G & 1 */
            const int k0 = 128 * u + 32 * G;
            kw_u4 a0 = {0u, 0u, 0u, 0u}, a1 = {0u, 0u, 0u, 0u};
            if (xl) {
                a0 = *(const kw_u4*)(const void*)(xr + k0);
                a1 = *(const kw_u4*)(const void*)(xr + k0 + 8);
            }
            kw_v8f sx = kw_mma(a0, ones, zero);
            sx = kw_mma(a1, ones, sx);
#pragma unroll
            for (int t = 0; t < kKwNT; ++t) {
                const kw_u4 q = Qc[t][G >> 1];
                const kw_u4 b0 = (G & 1) ? kw_frag<1>(q.x, q.y) : kw_frag<0>(q.x, q.y);
                const kw_u4 b1 = (G & 1) ? kw_frag<1>(q.z, q.w) : kw_frag<0>(q.z, q.w);
                kw_v8f p = kw_mma(a0, b0, zero);
                p = kw_mma(a1, b1, p);
                /* scale_min_k4(4 hb + G): q[G], q[G + 4], q[G + 8] are byte G of header words 1, 2, 3 */
                const uint32_t qa = kw_byte(Hc[t].y, G), qb = kw_byte(Hc[t].z, G), qc = kw_byte(Hc[t].w, G);
                const uint32_t sc = hb ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
                const uint32_t mn = hb ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
                const float d1 = dd[t] * (float)sc, nm1 = -(dm[t] * (float)mn);
#pragma unroll
                for (int e = 0; e < MR; ++e) {
                    acc[t][e] = __builtin_fmaf(p[e], d1, acc[t][e]);
                    acc[t][e] = __builtin_fmaf(sx[e], nm1, acc[t][e]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kKwNT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) sP[wave][t][8 * h + e][c] = acc[t][e];
    __syncthreads();
    /* The parts of each column group in order, row r < M of column n < N written. */
    for (int i = (int)threadIdx.x; i < GPB * kKwNT * 256; i += kKwWaves * 32) {
        const int g = i / (kKwNT * 256), t = (i >> 8) % kKwNT, r = (i >> 4) & 15, cc = i & 15;
        const int n = ((int)blockIdx.x * GPB + g) * 32 + 16 * t + cc;
        if (r >= A.M || n >= A.N) continue;
        float sum = 0.f;
        for (int p = 0; p < KS; ++p) sum += sP[g * KS + p][t][r][cc];
        kw_put((OT*)A.y + (size_t)r * (size_t)A.y_ld + n, sum);
    }
    if (CH::on) r4d_chain_done();
}

/* K parts a column group: the fewest of 1, 2, 4, 8 that give 2048 waves (16 a SIMD on 128 SIMDs), at most
 * one half block a part. Depends on N and K alone (never M): the sum order of a row with it. */
int kw_ks(int N, int K) {
    const long long NG = (N + 31) / 32;
    const int U = K >> 7;
    int ks = 1;
    while (ks < kKwWaves && NG * ks < 2048 && 2 * ks <= U) ks *= 2;
    return ks;
}

template <typename OT, class CH>
int kw_launch(const KwArgs& A0, RadStream s) {
    KwArgs A = A0;
    const int GPB = kKwWaves / A.KS;
    const long long NG = (A0.N + 31) / 32, nb = (NG + GPB - 1) / GPB;
    const dim3 g((unsigned)nb), b(kKwWaves * 32);
    for (int m0 = 0; m0 < A0.M; m0 += 16) {
        A.M = A0.M - m0 < 16 ? A0.M - m0 : 16;
        A.x = A0.x + (size_t)m0 * (size_t)A0.x_ld;
        A.y = (void*)((OT*)A0.y + (size_t)m0 * (size_t)A0.y_ld);
        int rc;
#define KW_L(MR) R4D_EMIT(s, (q4kw_kernel<MR, OT, CH>), g, b, 0, A)
        rc = A.M == 1 ? KW_L(1) : A.M <= 2 ? KW_L(2) : A.M <= 4 ? KW_L(4) : KW_L(8);
#undef KW_L
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

int kw_run(const KwArgs& A, int f32out, int chain, RadStream s) {
    if (f32out) return chain ? kw_launch<float, r4dchain>(A, s) : kw_launch<float, R4dUnchained>(A, s);
    return chain ? kw_launch<uint16_t, r4dchain>(A, s) : kw_launch<uint16_t, R4dUnchained>(A, s);
}

/* The switch: RADIANCE_GG_Q4K_WMMA read once (logged with the path it picks), r4d_gg_q4kw_set over it.
 * 0 off, 1 from the measured crossover, 2 every M of the band. */
int g_kw_set = -1;   /* -1: the environment's value; else 0, 1 or 2 */
int kw_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_GG_Q4K_WMMA");
        int r = 1;
        if (e && *e) {
            if (!std::strcmp(e, "0")) r = 0;
            else if (!std::strcmp(e, "1")) r = 1;
            else if (!std::strcmp(e, "2")) r = 2;
            else std::fprintf(stderr, "ggx_r4d: RADIANCE_GG_Q4K_WMMA=%s: unknown value (0, 1 or 2); the default 1 kept\n", e);
        }
        std::string tab;
        if (r == 1) {
            for (int i = 0; i < kKwFromN; ++i) {
                char b[48];
                std::snprintf(b, sizeof b, "%s%dx%d M>=%d", i ? ", " : "", kKwFrom[i].N, kKwFrom[i].K, kKwFrom[i].from);
                tab += b;
            }
        }
        const char* what = r == 0 ? "off: the multi-row form / stock gemv"
                         : r == 2 ? "on the bf16 WMMA (q4kw) at every M (no crossover)"
                                  : "on the bf16 WMMA (q4kw) from the measured crossover";
        std::fprintf(stderr, "ggx_r4d: RADIANCE_GG_Q4K_WMMA=%s: q4_K decode band (M <= 48) %s%s%s%s\n", e && *e ? e : "(unset)", what,
                     r == 1 ? " (N x K: the first M it takes; " : "", tab.c_str(),
                     r == 1 ? "; below it the multi-row form / stock gemv; other shapes M>=4)" : "");
        return r;
    }();
    return v;
}
int kw_mode() { return g_kw_set >= 0 ? g_kw_set : kw_env(); }
/* The first M the kernel takes at (N, K) in mode m (past the band when off). */
int kw_from(int m, int N, int K) { return m == 0 ? kKwMaxM + 1 : m == 2 ? 1 : kw_from_tab(N, K); }
}  // namespace

/* 1 when the switch is on, either way (the environment, unless r4d_gg_q4kw_set overrode it). */
extern "C" int r4d_gg_q4kw_on() { return kw_mode() != 0; }
/* The switch: 0 off, 1 from the measured crossover, 2 every M of the band. */
extern "C" int r4d_gg_q4kw_mode() { return kw_mode(); }
/* r4d_selftest's hook: 0 off, 1 the crossover, 2 every M, -1 (or any other value) back to the environment's. */
extern "C" void r4d_gg_q4kw_set(int v) { g_kw_set = v == 0 || v == 1 || v == 2 ? v : -1; }
/* The K split the kernel takes at (N, K) (r4d_selftest's lines). */
extern "C" int r4d_gg_q4kw_ks(int N, int K) { return kw_ks(N, K); }
/* The first M the kernel takes at (N, K) under the switch as it stands: 1 .. 48, or 49 when off. A call at a
 * smaller M is the multi-row form's / stock gemv's (r4d_selftest compares each row with its path's). */
extern "C" int r4d_gg_q4kw_from(int N, int K) { return kw_from(kw_mode(), N, K); }

/* 1 when the call is not served here (the caller runs the multi-row form / stock gemv), else RAD_OK or an
 * error. w: q4_K blocks, w_ld their row bytes (K / 256 * 144), 16-byte aligned; x bf16 16-byte aligned with
 * x_ld % 8 == 0; y bf16, or f32 with f32out. `chain`: the chained form (r4d_chain.h). */
extern "C" int r4d_gg_q4kw_gemm(const void* w, long long w_ld, const void* x, long long x_ld, void* y,
                                long long y_ld, int f32out, int M, int N, int K, RadStream s, int chain) {
    if (M < kw_from(kw_mode(), N, K)) return 1;   /* off, or below the shape's crossover: the old path */
    if (M < 1 || M > kKwMaxM || N < 1 || K < 256 || K % 256 || w_ld != (long long)(K / 256) * kKwBB) return 1;
    if (((uintptr_t)w & 15u) || ((uintptr_t)x & 15u) || (x_ld & 7) || x_ld < K || y_ld < N) return 1;
    KwArgs A{};
    A.w = (const uint8_t*)w; A.x = (const uint16_t*)x; A.y = y;
    A.w_ld = w_ld; A.x_ld = x_ld; A.y_ld = y_ld;
    A.M = M; A.N = N; A.K = K; A.KS = kw_ks(N, K);
    return kw_run(A, f32out, chain, s);
}
