/* r4d_ggml_k1.hip -- gemm_nt_ggml at one activation row (a decode step's GEMV) over Q4_K and Q6_K blocks, with each
 * sub-block's scale applied once to its partial sum instead of to every weight value. Called by the decode band's
 * entry (r4d_ds41_ggml_mr.hip, r4d_gg_mr_gemm) for a call the multi-row form's table does not take, ahead of the
 * stock kernel; it declines every other call.
 *
 * ---- why
 *
 * The stock decode kernel (gg_gemv_kernel) dequantises every weight value to f32 by llama.cpp's formula (Q4_K:
 * d1 * q - m1, Q6_K: d * sc * (q - 32)), then multiplies it by the activation and adds it: about nine VALU
 * operations a value with the scale decode, more than an R9700 issues at its memory rate. On Mistral-7B Q4_K_M
 * its ffn gate|up (28672 x 4096, Q4_K) read 463 GB/s and the 4096 x 4096 projections ~320 GB/s; Q6_K, with 1.5x
 * the bytes a value, read ~600 GB/s at the head's width (per-op device times, profile-ops).
 *
 * Measured on one R9700 (exact lane, llama_gguf, chained launches): Mistral-7B Q4_K_M decode 84 -> 114 tok/s
 * (llama.cpp HIP 105), Llama-3.2-1B Q4_K_M 369 -> 442; against llama.cpp's logits on 16 prompts x 64 tokens,
 * Mistral-7B top-1 1018 -> 1019 of 1024, greedy 11 -> 12 of 16, KL 0.00029 -> 0.00027; Llama-3.2-1B top-1 1014
 * -> 1013, greedy 10 of 16 both, KL 0.00033 -> 0.00032.
 *
 * ---- the form
 *
 * The sum of a sub-block is factored: sum_i x_i (d1 q_i - m1) = d1 sum_i x_i q_i - m1 sum_i x_i, and for Q6_K
 * sum_i x_i d sc (q_i - 32) = d sc (sum_i x_i q_i - 32 sum_i x_i). The integer codes go to f32 exactly (a byte
 * conversion), each value costs one FMA, and the activation sums are computed once a block from the staged row.
 * The technique is llama.cpp's (ggml-cuda vecdotq.cuh, vec_dot_q4_K_q8_1 / vec_dot_q6_K_q8_1: integer dots
 * a sub-block, the scale and min applied to the dot and to the activation's sum; MIT, the ggml authors), used as
 * a design reference only: here the activation stays bf16 widened to f32 (llama.cpp rounds it to q8_1), the dot
 * is an f32 FMA chain, and no code is copied.
 *
 *  - A block of 8 waves owns 8 weight rows, a wave one row. A wave walks the row four GGUF blocks at a time,
 *    eight lanes a block: Q4_K lane t takes the 16 bytes qs[16 t .. 16 t + 15] (32 values: 16 of sub-block 2j
 *    and the 16 above them in sub-block 2j + 1, j = t / 2) and the block's 16-byte head; Q6_K lane t takes the
 *    l-range l0 = 8 (t & 3) of half h = t / 4 over the four quarter planes (ql 2 x 8 bytes, qh 8, the scales 8,
 *    d 2), as llama.cpp's dequantize_row_q6_K walks them.
 *  - The activation row is staged once a block into LDS as bf16 (as read), with the f32 sum of every SEG values
 *    (Q4_K 16, Q6_K 8: the pieces a lane dots); the weight words of the first two groups are requested before
 *    the chained wait and the staging, so their DRAM round trip overlaps both.
 *  - Groups of two iterations double-buffered (the next group's words requested before the current one is
 *    computed); a wave butterfly (r4d_wave_sum) closes the row, rounded once to bf16.
 *
 * ---- numbers
 *
 * Not the stock kernel's bits: the same weight values in exact arithmetic, another rounding order (each
 * sub-block's dot is summed before its scale multiplies it; FMA). The decode step's outputs differ from the
 * stock kernel's in the last bits. A pass of 2..48 rows (a short prefill, a speculative verify pass) still runs
 * the stock or the multi-row kernel, so for these two types a row alone no longer has the bytes it has inside a
 * 2..48-row call (r4d_selftest --mrcheck reports that property as MRINFO; it never held against the WMMA prefill
 * above 48 rows). R4D_GG_K1=0 (read once a process) declines every call, for A/B runs.
 */
#define R4D_GG_BLOCKS_ONLY 1
#include "r4d_ds41_ggml.hip"

#include <cstdlib>

namespace {

/* Eight rows a block, a wave each. Sixteen measured +0.1% on Mistral-7B Q4_K_M and -1.2% on Llama-3.2-1B Q4_K_M
 * (one R9700, decode tok/s); sixteen only where the staged row passes 16 KiB, +0.3% on Mistral-7B. */
constexpr int kK1Waves = 8;
constexpr int kK1Threads = 32 * kK1Waves;
constexpr int kK1Lds = 65536;

struct GgK1Args {
    const uint16_t* x;                   /* the activation row, K bf16 */
    const uint8_t* w;                    /* N rows of NB blocks, w_ld bytes a row */
    long long w_ld;
    uint16_t* y;                         /* N bf16 */
    int N, K, NB;                        /* NB blocks a row */
    int x_al;                            /* x 16-byte aligned */
};

__device__ __forceinline__ float k1_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float k1_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
/* Byte i of w as f32 (one v_cvt_f32_ubyte). */
template <int I>
__device__ __forceinline__ float k1_b(uint32_t w) { return (float)((w >> (8 * I)) & 0xffu); }

/* A 16-byte word at a 16-byte-aligned address. */
__device__ __forceinline__ r4d_u32x4 k1_ld128(const uint8_t* p) { return *(gg_gu128)(const void*)p; }
/* An 8-byte word at a 2-byte-aligned address (the device runs with unaligned access enabled, as mr_b64). */
__device__ __forceinline__ gg_u32x2 k1_ld64(const uint8_t* p) { return *(gg_gu64a2)(const void*)p; }

/* ------------------------------------------------------------------ the weight words a lane reads a block */
template <int T> struct K1;

/* Q4_K (144 bytes: d, dmin, scales[12], qs[128]); lane t of the block's eight. */
template <> struct K1<GG_Q4_K> {
    static constexpr int BB = 144, SEG = 16;
    struct Raw { r4d_u32x4 h, q; };
    __device__ static __forceinline__ void load(const uint8_t* b, int t, Raw& r) {
        r.h = k1_ld128(b);
        r.q = k1_ld128(b + 16 + 16 * t);
    }
    /* The lane's 32 values against the staged row: xs = the row's bf16 words from this block's first value,
     * xsum = the row's 16-value sums from the same place. llama.cpp's get_scale_min_k4 for sub-blocks 2j and
     * 2j + 1. */
    __device__ static __forceinline__ float dot(const Raw& r, int t, const uint32_t* xs, const float* xsum) {
        const int j = t >> 1, l0 = 16 * (t & 1);
        const int sh = 16 * (j & 1);                 /* bytes 2j, 2j + 1 (j < 2) or 2j - 4, 2j - 3 of a word */
        const uint32_t a = r.h[1] >> sh, bm = r.h[2] >> sh, c = r.h[3] >> sh;
        uint32_t sc0, sc1, m0, m1;
        if (j < 2) {
            sc0 = a & 63u; sc1 = (a >> 8) & 63u; m0 = bm & 63u; m1 = (bm >> 8) & 63u;
        } else {
            sc0 = (c & 0xFu) | (((a >> 6) & 3u) << 4);
            sc1 = ((c >> 8) & 0xFu) | (((a >> 14) & 3u) << 4);
            m0 = ((c >> 4) & 0xFu) | (((bm >> 6) & 3u) << 4);
            m1 = ((c >> 12) & 0xFu) | (((bm >> 14) & 3u) << 4);
        }
        const float d = gg_h2f(r.h[0] & 0xffffu), dmin = gg_h2f(r.h[0] >> 16);
        /* values 64 j + l0 + 0..15 (low nibbles) and 64 j + 32 + l0 + 0..15 (high nibbles) */
        const int k0 = 64 * j + l0;
        uint32_t xa[8], xb[8];                       /* the 16 low-nibble and 16 high-nibble activations, as words */
        {
            const r4d_u32x4 a0 = *(const r4d_u32x4*)(xs + (k0 >> 1)), a1 = *(const r4d_u32x4*)(xs + (k0 >> 1) + 4);
            const r4d_u32x4 b0 = *(const r4d_u32x4*)(xs + ((k0 + 32) >> 1)), b1 = *(const r4d_u32x4*)(xs + ((k0 + 32) >> 1) + 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) { xa[e] = a0[e]; xa[4 + e] = a1[e]; xb[e] = b0[e]; xb[4 + e] = b1[e]; }
        }
        float s0 = 0.0f, s1 = 0.0f;
        gg_for<4>([&](auto ki) {
            constexpr int k = decltype(ki)::value;
            const uint32_t q = r.q[k], lo = q & 0x0F0F0F0Fu, hi = (q >> 4) & 0x0F0F0F0Fu;
            const uint32_t xa_a = xa[2 * k], xa_b = xa[2 * k + 1], xb_a = xb[2 * k], xb_b = xb[2 * k + 1];
            s0 = __builtin_fmaf(k1_lo(xa_a), k1_b<0>(lo), s0);
            s1 = __builtin_fmaf(k1_lo(xb_a), k1_b<0>(hi), s1);
            s0 = __builtin_fmaf(k1_hi(xa_a), k1_b<1>(lo), s0);
            s1 = __builtin_fmaf(k1_hi(xb_a), k1_b<1>(hi), s1);
            s0 = __builtin_fmaf(k1_lo(xa_b), k1_b<2>(lo), s0);
            s1 = __builtin_fmaf(k1_lo(xb_b), k1_b<2>(hi), s1);
            s0 = __builtin_fmaf(k1_hi(xa_b), k1_b<3>(lo), s0);
            s1 = __builtin_fmaf(k1_hi(xb_b), k1_b<3>(hi), s1);
        });
        const float X0 = xsum[k0 >> 4], X1 = xsum[(k0 + 32) >> 4];
        const float d0 = d * (float)sc0, d1 = d * (float)sc1, n0 = dmin * (float)m0, n1 = dmin * (float)m1;
        float v = d0 * s0;
        v = __builtin_fmaf(-n0, X0, v);
        v = __builtin_fmaf(d1, s1, v);
        v = __builtin_fmaf(-n1, X1, v);
        return v;
    }
};

/* Q6_K (210 bytes: ql[128], qh[64], scales[16] int8, d); lane t of the block's eight: half h = t / 4, l-range
 * l0 = 8 (t & 3), scale index is = l0 / 16; quarter q: ql[64 h + 32 (q & 1) + l] nibble (q >> 1), qh[32 h + l]
 * bits 2q, scale sc[8 h + is + 2 q]. */
template <> struct K1<GG_Q6_K> {
    static constexpr int BB = 210, SEG = 8;
    struct Raw { gg_u32x2 a, b, h, s; uint32_t d; };
    __device__ static __forceinline__ void load(const uint8_t* b, int t, Raw& r) {
        const int h = t >> 2, l0 = 8 * (t & 3);
        r.a = k1_ld64(b + 64 * h + l0);
        r.b = k1_ld64(b + 64 * h + 32 + l0);
        r.h = k1_ld64(b + 128 + 32 * h + l0);
        r.s = k1_ld64(b + 192 + 8 * h);
        r.d = gg_u16(b + 208);
    }
    __device__ static __forceinline__ float dot(const Raw& r, int t, const uint32_t* xs, const float* xsum) {
        const int h = t >> 2, l0 = 8 * (t & 3), is = (t & 3) >> 1;
        const float d = gg_h2f(r.d);
        float v = 0.0f;
        gg_for<4>([&](auto qi) {
            constexpr int q = decltype(qi)::value;
            const gg_u32x2 ql = (q & 1) ? r.b : r.a;
            const int k0 = 128 * h + 32 * q + l0;    /* the quarter's eight values */
            const r4d_u32x4 xv = *(const r4d_u32x4*)(xs + (k0 >> 1));
            float s = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const uint32_t nib = ((q >> 1) ? (ql[wi] >> 4) : ql[wi]) & 0x0F0F0F0Fu;
                const uint32_t hb = (r.h[wi] >> (2 * q)) & 0x03030303u;
                const uint32_t c = nib | (hb << 4);  /* q6 + 32 in each byte, 0..63 */
                s = __builtin_fmaf(k1_lo(xv[2 * wi]), k1_b<0>(c), s);
                s = __builtin_fmaf(k1_hi(xv[2 * wi]), k1_b<1>(c), s);
                s = __builtin_fmaf(k1_lo(xv[2 * wi + 1]), k1_b<2>(c), s);
                s = __builtin_fmaf(k1_hi(xv[2 * wi + 1]), k1_b<3>(c), s);
            }
            const int si = is + 2 * q;               /* byte si of the half's eight scales */
            const float ds = d * (float)gg_sbyte(si < 4 ? r.s[0] : r.s[1], si & 3);
            v = __builtin_fmaf(ds, __builtin_fmaf(-32.0f, xsum[k0 >> 3], s), v);
        });
        return v;
    }
};

/* The row staged as bf16 words (K / 2 of them) at xs, and the f32 sum of every SEG values at xsum. */
template <int SEG>
__device__ __forceinline__ void k1_stage(const GgK1Args& A, uint32_t* xs, float* xsum) {
    const int nseg = A.K / SEG;
    for (int i = (int)threadIdx.x; i < nseg; i += kK1Threads) {
        const int k = i * SEG;
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < SEG / 8; ++p) {
            uint32_t q[4];
            gg_x8raw(A.x + k + 8 * p, A.x_al != 0, q);
            *(r4d_u32x4*)(xs + ((k + 8 * p) >> 1)) = r4d_u32x4{ q[0], q[1], q[2], q[3] };
#pragma unroll
            for (int e = 0; e < 4; ++e) s = (s + k1_lo(q[e])) + k1_hi(q[e]);
        }
        xsum[i] = s;
    }
}

/* CH `r4dchain`: the chained form (r4d_chain.h); every block reaches the add. */
template <int T, class CH = R4dUnchained>
__global__ __launch_bounds__(kK1Threads) void gg_k1_kernel(GgK1Args A) {
    using B = K1<T>;
    extern __shared__ __attribute__((aligned(16))) uint8_t k1_smem[];
    uint32_t* xs = (uint32_t*)k1_smem;
    float* xsum = (float*)(k1_smem + 2 * (long long)A.K);
    const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5;
    const int n = (int)blockIdx.x * kK1Waves + wave;
    const bool live = n < A.N;                       /* wave-uniform */
    const uint8_t* wr = A.w + (long long)(live ? n : A.N - 1) * A.w_ld;
    const int sub = lane >> 3, t = lane & 7;         /* the block of the four a lane reads, its eighth */
    const int NI = (A.NB + 3) >> 2;                  /* iterations: four blocks each */
    typename B::Raw ra[2], rb[2];
    auto load = [&](int it, typename B::Raw& r) {
        const int b = 4 * it + sub;
        if (it < NI && b < A.NB) B::load(wr + (long long)b * B::BB, t, r);
    };
    auto dot = [&](int it, const typename B::Raw& r) -> float {
        const int b = 4 * it + sub;
        if (it < NI && b < A.NB) return B::dot(r, t, xs + 128 * b, xsum + 256 / B::SEG * b);
        return 0.0f;
    };
    /* the first two groups' words: requested before the wait and the staging */
    load(0, ra[0]); load(1, ra[1]);
    load(2, rb[0]); load(3, rb[1]);
    if (CH::on) r4d_chain_wait();
    k1_stage<B::SEG>(A, xs, xsum);
    lds_barrier();
    float acc = 0.0f;
    for (int g = 0; g < NI; g += 4) {
        acc += dot(g, ra[0]);
        acc += dot(g + 1, ra[1]);
        load(g + 4, ra[0]); load(g + 5, ra[1]);
        acc += dot(g + 2, rb[0]);
        acc += dot(g + 3, rb[1]);
        load(g + 6, rb[0]); load(g + 7, rb[1]);
    }
    const float v = r4d_wave_sum(acc);
    if (live && lane == 0) gg_put(A.y + n, v);
    if (CH::on) r4d_chain_done();
}

int k1_on() {
    static const int on = [] {
        const char* e = std::getenv("R4D_GG_K1");
        return e && e[0] == '0' && e[1] == 0 ? 0 : 1;
    }();
    return on;
}

template <int T>
int k1_emit(RadStream s, bool chain, int N, unsigned lds, const GgK1Args& A) {
    const unsigned grid = (unsigned)((N + kK1Waves - 1) / kK1Waves);
    return chain ? R4D_EMIT(s, (gg_k1_kernel<T, r4dchain>), dim3(grid), dim3(kK1Threads), lds, A)
                 : R4D_EMIT(s, (gg_k1_kernel<T>), dim3(grid), dim3(kK1Threads), lds, A);
}

}  // namespace

int r4d_gg_k1_gemm(RadStream s, const R4dGgMrCall& c) {
    if (!k1_on() || c.M != 1 || c.f32out || c.N < 1 || c.K < 256 || c.K % 256) return R4D_GG_MR_DECLINE;
    if (c.ty != GG_Q4_K && c.ty != GG_Q6_K) return R4D_GG_MR_DECLINE;
    const int seg = c.ty == GG_Q4_K ? 16 : 8, bb = c.ty == GG_Q4_K ? 144 : 210;
    const long long lds = 2LL * c.K + 4LL * (c.K / seg);
    if (lds > kK1Lds) return R4D_GG_MR_DECLINE;
    const int NB = c.K / 256;
    if (c.w_ld != (long long)NB * bb) return R4D_GG_MR_DECLINE;
    /* Q4_K's 16-byte words need a 16-byte-aligned weight (rows are 144 NB bytes, a multiple of 16); Q6_K reads
     * 2-byte-aligned words, as its blocks sit. */
    if (c.ty == GG_Q4_K && ((uintptr_t)c.w & 15u)) return R4D_GG_MR_DECLINE;
    if (c.ty == GG_Q6_K && ((uintptr_t)c.w & 1u)) return R4D_GG_MR_DECLINE;
    if (((uintptr_t)c.x & 1u) || ((uintptr_t)c.y & 1u)) return R4D_GG_MR_DECLINE;
    GgK1Args A{};
    A.x = c.x; A.w = c.w; A.w_ld = c.w_ld; A.y = (uint16_t*)c.y;
    A.N = c.N; A.K = c.K; A.NB = NB; A.x_al = c.x_al;
    return c.ty == GG_Q4_K ? k1_emit<GG_Q4_K>(s, c.chain, c.N, (unsigned)lds, A)
                           : k1_emit<GG_Q6_K>(s, c.chain, c.N, (unsigned)lds, A);
}
