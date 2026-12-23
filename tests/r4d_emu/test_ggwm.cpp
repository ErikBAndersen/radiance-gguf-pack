/* tests/r4d_emu: the q4_K prefill kernel (gg_wm_kernel<GG_Q4_K>, r4d_ds41_ggml.hip: every M above the decode band)
 * on the host SIMT emulator, at prefill heights (M = 2048 and ragged counts).
 *
 *   - golden: the bytes of every case (bf16 and f32 out, the strides' padding included) hash to the values recorded
 *     from the kernel as it was at ebf59b05 (3 row tiles a block, the scale and min words formed in registers by
 *     every lane), on this emulator. A change that keeps gg_wm's bits keeps these hashes;
 *   - forms: every form the launcher can pick (2, 3 or 4 row tiles a block; the scale and min words in registers or
 *     through LDS; see kForms) gives the bytes of that first form in the same run;
 *   - reference: f32 out within ggcheck's dense-pre bound (2^-8 |y| + 2^-10 sum |x w|) of a double-precision sum
 *     over libref's weight values (w = d1 q - m1 in f32, as lq::ggml dequantises q4_K);
 *   - outputs past N and rows past M untouched (the sentinels are part of the hashed bytes).
 * Shapes: M = 2048 at N = 256 with a short K, M = 2048 with a partial column block, a ragged M, K = 4096 at a small
 * M, one row past the decode band (every form, both outputs); and Muse Glimmer 1.5's attn_k / attn_v as a prefill
 * chunk serves it (M 2048, N 256, K 6656; bf16 out, the forms the launcher picks by default and the reference).
 * The emulator's WMMA sums in k order, not the card's internal order: this proves the index math, the staging and
 * that two forms do the same operations per output; the card's ggcheck (dense-pre) proves the hardware's bits.
 *
 *   r4d_emu_ggwm            every case
 *   r4d_emu_ggwm golden     print the hash table (to record it from a reference build)
 *   r4d_emu_ggwm rule [expect=a,b,c]   print the row tiles gg_wm_mt picks for q4_K at Muse Glimmer's attn_k / attn_v
 *                           (M 2048, N 256, K 6656), at attn_q (M 2048, N 4096, K 6656) and at attn_k / attn_v with
 *                           M 1024; with expect=, fail unless they match */
/* The unit itself, so this file reaches gg_wm_kernel's launcher; the emulator's hooks are in emu/hip/hip_runtime.h,
 * none in the kernel source. */
#include "r4d_ds41_ggml.hip"

/* The other units' decode-band entries the unit's rows call (r4d_ggml_q4kw.hip, r4d_ggml_wmma.hip,
 * r4d_ds41_ggml_mr.hip): not linked here and never reached (this test launches the prefill kernel itself). */
extern "C" int r4d_gg_q4kw_gemm(const void*, long long, const void*, long long, void*, long long, int, int, int, int,
                                RadStream, int) { std::abort(); }
extern "C" int r4d_ggml_wmma_gemm(int, const void*, long long, const void*, long long, void*, long long, int, int, int,
                                  int, RadStream, int) { std::abort(); }
extern "C" int r4d_ggml_wmma_moe(const void*, const void* const*, long long, long long, const void*, long long,
                                 const int32_t*, const int32_t*, int, int, int, int, int, void*, long long, int, int,
                                 RadStream, int) { std::abort(); }
int r4d_gg_mr_on() { return 0; }
int r4d_gg_mr_gemm(RadStream, const R4dGgMrCall&) { std::abort(); }

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

/* The forms: {row tiles a block, the scale and min words through LDS (gg_wm_kernel's SW)}. The first is the
 * reference form (ebf59b05's default). */
struct Form { int mt, sw, dflt; const char* name; };   /* dflt: a form the launcher picks by default (and the reference) */
const Form kForms[] = { { 3, 0, 1, "mt3" }, { 2, 0, 0, "mt2" }, { 4, 0, 1, "mt4" }, { 3, 1, 1, "mt3-sw" }, { 2, 1, 0, "mt2-sw" }, { 4, 1, 1, "mt4-sw" } };

int wm_emu(const Form& f, bool f32out, const GgTiledArgs& A0) {
    GgTiledArgs A = A0;
    const int bm = 16 * f.mt;
    const long long gx = (A.M + bm - 1) / bm, gy = (A.N + kWmBN - 1) / kWmBN;
    A.gx = (int)gx;
    const dim3 grid((unsigned)(gx * gy));
    switch (10 * f.mt + f.sw) {
    case 20: return gg_launch_wm_t<GG_Q4_K, 2>(false, f32out, nullptr, A, grid);
    case 30: return gg_launch_wm_t<GG_Q4_K, 3>(false, f32out, nullptr, A, grid);
    case 40: return gg_launch_wm_t<GG_Q4_K, 4>(false, f32out, nullptr, A, grid);
    case 21: return gg_launch_wm_t<GG_Q4_K, 2, 1>(false, f32out, nullptr, A, grid);
    case 31: return gg_launch_wm_t<GG_Q4_K, 3, 1>(false, f32out, nullptr, A, grid);
    case 41: return gg_launch_wm_t<GG_Q4_K, 4, 1>(false, f32out, nullptr, A, grid);
    }
    return -1;
}

uint64_t g_rs = 0x9E3779B97F4A7C15ull;
uint64_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }

uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
double bf2d(uint16_t b) { const uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
float h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) { float f = (float)m * 0x1p-24f; std::memcpy(&u, &f, 4); u |= s; }
    else if (e == 0x1f) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}
/* a random finite f16 scale: mostly normal 2^-10 .. 2^-3, some subnormal or zero */
uint16_t rnd_f16() {
    const uint32_t k = (uint32_t)(rnd() % 100);
    const uint16_t sign = (uint16_t)((rnd() & 1) << 15);
    const uint16_t e = k < 5 ? 0 : (uint16_t)(5 + rnd() % 8);
    return (uint16_t)(sign | (e << 10) | (uint16_t)(rnd() & 0x3ff));
}
void* aalloc(size_t n) { void* p = std::aligned_alloc(64, (n + 63) / 64 * 64); std::memset(p, 0, (n + 63) / 64 * 64); return p; }

/* libref's q4_K values of a row (lq::ggml: d1 = d * sc, m1 = dmin * m, y = d1 * q - m1, all f32) */
void dequant_row(const uint8_t* row, int K, float* out) {
    for (int b = 0; b < K / 256; ++b) {
        const uint8_t* blk = row + (size_t)b * 144;
        const float d = h2f((uint32_t)blk[0] | ((uint32_t)blk[1] << 8)), dmin = h2f((uint32_t)blk[2] | ((uint32_t)blk[3] << 8));
        const uint8_t* q = blk + 4;
        const uint8_t* qs = blk + 16;
        for (int j = 0; j < 4; ++j)
            for (int hi = 0; hi < 2; ++hi) {
                const int is = 2 * j + hi;
                uint32_t sc, m;
                if (is < 4) { sc = q[is] & 63u; m = q[is + 4] & 63u; }
                else { sc = (q[is + 4] & 0xFu) | ((q[is - 4] >> 6) << 4); m = (q[is + 4] >> 4) | ((q[is] >> 6) << 4); }
                const float d1 = d * (float)sc, m1 = dmin * (float)m;
                for (int l = 0; l < 32; ++l) {
                    const uint32_t nib = hi ? (qs[32 * j + l] >> 4) : (qs[32 * j + l] & 0xFu);
                    out[(size_t)b * 256 + 64 * j + 32 * hi + l] = d1 * (float)nib - m1;
                }
            }
    }
}

uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

/* full 0: bf16 out and the default forms only (the long case). */
struct Case { const char* name; int M, N, K, full; uint64_t gold_bf16, gold_f32; };
/* The hashes of the ebf59b05 kernel's output (form mt3) on this emulator: `r4d_emu_ggwm golden` on that build. */
const Case kCases[] = {
    { "m2048-n256-k512", 2048, 256, 512, 1, 0xcda3bdae9dd8758full, 0xf42186576cd4f8d1ull },
    { "m2048-n300-k768", 2048, 300, 768, 1, 0x15f5c21a6e0db9abull, 0x8f050e25d3e1c3daull },
    { "m2000-n40-k256", 2000, 40, 256, 1, 0xdc4426722ae14ee5ull, 0xb09a81c8997de1c5ull },
    { "m96-n272-k4096", 96, 272, 4096, 1, 0x0642474502ec1660ull, 0xba755dff855c7ef8ull },
    { "m49-n16-k256", 49, 16, 256, 1, 0x951ad18e26b386c1ull, 0xaa774b7ec5e46e4cull },
    /* Muse Glimmer 1.5's attn_k / attn_v as served: 2048 rows of a prefill chunk, N 256, K 6656 */
    { "glimmer-attn_kv-m2048-n256-k6656", 2048, 256, 6656, 0, 0x9a517458ef297b55ull, 0ull },
};

int g_fail = 0;
void bad(const char* fmt, const char* a, const char* b, const char* c) {
    if (++g_fail <= 20) { std::fprintf(stderr, "FAIL: "); std::fprintf(stderr, fmt, a, b, c); std::fprintf(stderr, "\n"); }
}

void run_case(const Case& c, bool golden) {
    g_rs = 0x9E3779B97F4A7C15ull ^ ((uint64_t)c.M << 40) ^ ((uint64_t)c.N << 20) ^ (uint64_t)c.K;
    const long long w_ld = (long long)(c.K / 256) * 144, x_ld = c.K + 24, y_ld = c.N + 5;
    uint8_t* w = (uint8_t*)aalloc((size_t)c.N * w_ld);
    for (int n = 0; n < c.N; ++n)
        for (int b = 0; b < c.K / 256; ++b) {
            uint8_t* blk = w + (size_t)n * w_ld + (size_t)b * 144;
            const uint16_t d = rnd_f16(), dm = rnd_f16();
            blk[0] = (uint8_t)d; blk[1] = (uint8_t)(d >> 8); blk[2] = (uint8_t)dm; blk[3] = (uint8_t)(dm >> 8);
            for (int i = 4; i < 144; ++i) blk[i] = (uint8_t)rnd();
        }
    uint16_t* x = (uint16_t*)aalloc((size_t)c.M * x_ld * 2);
    for (int r = 0; r < c.M; ++r) {
        const int kind = r % 97 == 13 ? 1 : r % 61 == 7 ? 2 : 0;   /* a zero row, a sparse row */
        for (int k = 0; k < c.K; ++k) {
            float v = (float)((double)(int64_t)(rnd() % 20001 - 10000) * 1e-4);
            const uint32_t t = (uint32_t)(rnd() % 64);
            if (t == 0) v = 0.0f;
            else if (t == 1) v = -0.0f;
            else if (t == 2) v *= 0x1p-120f;
            else if (t == 3) v *= 300.0f;
            if (kind == 1 || (kind == 2 && (k / 32) != 3)) v = 0.0f;
            x[(size_t)r * x_ld + k] = f2bf(v);
        }
    }
    GgTiledArgs A{};
    A.x = x; A.x_ld = x_ld; A.w = w; A.wtab = nullptr; A.w_ld = w_ld; A.w_es = 0;
    A.y_ld = y_ld; A.M = c.M; A.N = c.N; A.K = c.K; A.x_al = 1; A.tab_bytes = 0;
    std::vector<float> wf;
    for (int f32out = 0; f32out < (c.full ? 2 : 1); ++f32out) {
        const size_t es = f32out ? 4 : 2, yb = (size_t)(c.M + 2) * y_ld * es;
        std::vector<uint8_t> ref;
        uint64_t h0 = 0;
        for (size_t fi = 0; fi < sizeof(kForms) / sizeof(kForms[0]); ++fi) {
            const Form& f = kForms[fi];
            if (!c.full && !f.dflt) continue;
            uint8_t* y = (uint8_t*)aalloc(yb);
            std::memset(y, 0xA5, yb);
            A.y = y;
            const int rc = wm_emu(f, f32out != 0, A);
            const uint64_t h = fnv(y, yb);
            if (rc != 0) bad("%s %s %s: the launch failed", c.name, f.name, f32out ? "f32" : "bf16");
            if (fi == 0) {
                h0 = h;
                ref.assign(y, y + yb);
                /* untouched: outputs past N, rows past M */
                bool pad_ok = true;
                for (int r = 0; r < c.M + 2 && pad_ok; ++r)
                    for (long long n = (r < c.M ? c.N : 0); n < y_ld && pad_ok; ++n)
                        for (size_t b = 0; b < es; ++b)
                            if (y[((size_t)r * y_ld + n) * es + b] != 0xA5) pad_ok = false;
                if (!pad_ok) bad("%s %s %s: an output past N or a row past M was written", c.name, f.name, f32out ? "f32" : "bf16");
                if (f32out) {
                    wf.resize((size_t)c.N * c.K);
                    for (int n = 0; n < c.N; ++n) dequant_row(w + (size_t)n * w_ld, c.K, &wf[(size_t)n * c.K]);
                    double worst = 0.0;
                    for (int r = 0; r < c.M; r += (c.M > 200 ? 37 : 1))
                        for (int n = 0; n < c.N; ++n) {
                            double sum = 0.0, sa = 0.0;
                            for (int k = 0; k < c.K; ++k) {
                                const double p = bf2d(x[(size_t)r * x_ld + k]) * (double)wf[(size_t)n * c.K + k];
                                sum += p; sa += std::fabs(p);
                            }
                            float v; std::memcpy(&v, y + ((size_t)r * y_ld + n) * 4, 4);
                            const double err = std::fabs((double)v - sum), bound = 0x1p-8 * std::fabs(sum) + 0x1p-10 * sa;
                            if (!(err <= bound)) { bad("%s %s %s: an output is outside the dense-pre bound", c.name, f.name, "f32"); r = c.M; break; }
                            if (sa > 0 && err / sa > worst) worst = err / sa;
                        }
                    std::printf("  %s f32: worst |y - ref| / sum |x w| = %.3g (bound 2^-8 |y| + 2^-10 sum |x w|)\n", c.name, worst);
                }
                if (golden) {
                    std::printf("GOLD %s %s 0x%016llxull\n", c.name, f32out ? "f32" : "bf16", (unsigned long long)h);
                } else {
                    const uint64_t g = f32out ? c.gold_f32 : c.gold_bf16;
                    if (h != g) bad("%s %s %s: the bytes are not the ebf59b05 kernel's (golden hash)", c.name, f.name, f32out ? "f32" : "bf16");
                }
            } else if (h != h0 || std::memcmp(y, ref.data(), yb) != 0) {
                bad("%s %s %s: the bytes differ from the first form's", c.name, f.name, f32out ? "f32" : "bf16");
            }
            std::free(y);
            if (golden) break;
        }
        std::printf("%s %s: %016llx  %s\n", c.name, f32out ? "f32 " : "bf16", (unsigned long long)h0, golden ? "(recorded)" : g_fail ? "FAIL" : c.full ? "ok: golden, every form" : "ok: golden, the default forms");
        std::fflush(stdout);
    }
    std::free(x);
    std::free(w);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "rule") {
        const int a = gg_wm_mt(GG_Q4_K, false, 2048, 0, 256, 6656), b = gg_wm_mt(GG_Q4_K, false, 2048, 0, 4096, 6656),
                  c = gg_wm_mt(GG_Q4_K, false, 1024, 0, 256, 6656);
        char got[32];
        std::snprintf(got, sizeof got, "%d,%d,%d", a, b, c);
        std::printf("q4_K row tiles a block: M 2048 N 256 K 6656 -> %d; M 2048 N 4096 K 6656 -> %d; M 1024 N 256 K 6656 -> %d\n", a, b, c);
        if (argc > 2 && !std::strncmp(argv[2], "expect=", 7) && std::strcmp(argv[2] + 7, got) != 0) {
            std::fprintf(stderr, "FAIL: expected %s, got %s\n", argv[2] + 7, got);
            return 1;
        }
        return 0;
    }
    const bool golden = mode == "golden";
    for (const Case& c : kCases) run_case(c, golden);
    if (g_fail) { std::fprintf(stderr, "r4d_emu_ggwm: %d failure(s)\n", g_fail); return 1; }
    std::printf(golden ? "r4d_emu_ggwm: hashes printed\n" : "r4d_emu_ggwm: PASS (%zu cases, %zu forms)\n",
                sizeof(kCases) / sizeof(kCases[0]), sizeof(kForms) / sizeof(kForms[0]));
    return 0;
}
