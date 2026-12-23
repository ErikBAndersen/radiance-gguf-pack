/* tests/r4d_emu: the q4_K decode band on the bf16 WMMA (r4d_ggml_q4kw.hip) on the host SIMT emulator.
 *
 * Against a double-precision sum over libref's weight values (w = d1 q - m1 in f32, as lq::ggml dequantises q4_K):
 *   - dense rows within ggcheck's dense-dec bound, 2^-8 |y| + 2^-10 sum |x w| (the worst ratio to 2^-16 sum |x w|
 *     is printed as information), probe rows (one 32-value group nonzero) within 2^-16 sum |x w| (f32 out; bf16
 *     out adds 2^-8 |y|), zero rows exactly zero;
 *   - each row's bytes at every M of the band equal to the same row alone (M = 1), at every K split (KS 1, 2, 4,
 *     8) and both outputs (f32, bf16): the band's promise;
 *   - a row with an infinity: every output of the row non-finite;
 *   - strides: x_ld and y_ld past the row, outputs past N and rows past M untouched;
 *   - the public entry (r4d_gg_q4kw_gemm, the K split by rule) equal to the same split's call, and its declines
 *     (x or w misaligned, x_ld % 8, K % 256, a w_ld that is not the blocks', M past 48, the switch off) return 1
 *     with y untouched;
 *   - the crossover (a test table in place of kKwFrom): below the shape's first M the entry declines (y untouched:
 *     the caller's old path), from it on it serves the rule split's bytes; switch 2 serves every M, switch 0 none;
 *     the compiled table's rule through r4d_gg_q4kw_from in every mode, and a listed shape's M = 1 declined; an unlisted
 *     shape served from kKwFromOther (4) on.
 * Shapes: Muse Glimmer 1.5's K (4096 6656 19968) and short K, N with partial column tiles and groups.
 *
 *   r4d_emu_q4kw [quick]       quick: fewer M, the 19968 shape at a few M
 *   r4d_emu_q4kw env [expect=on|off|all]   prints the switch (RADIANCE_GG_Q4K_WMMA: on = 1, the crossover; all = 2,
 *                                      every M; off = 0) and whether a small call and a listed shape's M = 1 are
 *                                      served; with expect=, fails unless they match */
/* The unit itself, so this file reaches kw_run (the K split given); the emulator's hooks are in
 * emu/hip/hip_runtime.h, none in the kernel source. */
#include "r4d_ggml_q4kw.hip"

#include "rad_abi.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* A call with the K split given (1, 2, 4 or 8; at most K / 128), past the switch. */
int r4d_gg_q4kw_emu_ks(const void* w, const void* x, long long x_ld, void* y, long long y_ld, int f32out, int M,
                       int N, int K, int ks) {
    KwArgs A{};
    A.w = (const uint8_t*)w; A.x = (const uint16_t*)x; A.y = y;
    A.w_ld = (long long)(K / 256) * kKwBB; A.x_ld = x_ld; A.y_ld = y_ld;
    A.M = M; A.N = N; A.K = K; A.KS = ks;
    return kw_run(A, f32out, 0, nullptr);
}

namespace {

uint64_t g_rs = 0x2545F4914F6CDD1Dull;
uint64_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }

uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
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
/* a random finite f16 scale: mostly normal 2^-10 .. 2^-3, some subnormal, a few up to 2^15 */
uint16_t rnd_f16() {
    const uint32_t k = (uint32_t)(rnd() % 100);
    const uint16_t sign = (uint16_t)((rnd() & 1) << 15);
    uint16_t e;
    if (k < 6) e = 0;
    else if (k < 9) e = (uint16_t)(28 + rnd() % 3);
    else e = (uint16_t)(5 + rnd() % 8);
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
                    const float p = d1 * (float)nib;
                    out[(size_t)b * 256 + 64 * j + 32 * hi + l] = p - m1;
                }
            }
    }
}

int g_fail = 0;
long long g_checked = 0;
double g_worst_dense = 0, g_worst_dense16 = 0, g_worst_probe = 0;
void fail(const std::string& s) { if (g_fail < 40) std::printf("FAIL %s\n", s.c_str()); ++g_fail; }

enum RowKind { DENSE = 0, PROBE, ZERO, SUBN, INFROW };

struct Case {
    int N, K;
    uint8_t* w = nullptr;               /* N rows of K / 256 blocks */
    std::vector<float> wf;               /* libref's values */
    uint16_t* x = nullptr;               /* 48 rows, x_ld */
    long long x_ld = 0;
    std::vector<int> kind;
    std::vector<double> ref, l1;         /* [48][N] */
};

void build(Case& c) {
    const long long rb = (long long)c.K / 256 * 144;
    c.w = (uint8_t*)aalloc((size_t)(c.N * rb));
    for (long long i = 0; i < c.N * rb; ++i) c.w[i] = (uint8_t)rnd();
    for (long long b = 0; b < (long long)c.N * (c.K / 256); ++b) {
        const uint16_t d = rnd_f16(), dm = rnd_f16();
        std::memcpy(c.w + b * 144, &d, 2);
        std::memcpy(c.w + b * 144 + 2, &dm, 2);
    }
    c.wf.assign((size_t)c.N * c.K, 0.f);
    for (int n = 0; n < c.N; ++n) dequant_row(c.w + (size_t)n * rb, c.K, &c.wf[(size_t)n * c.K]);
    c.x_ld = c.K + 24;   /* past the row, % 8 == 0 */
    c.x = (uint16_t*)aalloc((size_t)(48 * c.x_ld) * 2);
    c.kind.assign(48, DENSE);
    for (int r = 0; r < 48; ++r) {
        const int kd = r == 5 || r == 21 || r == 40 ? PROBE : r == 13 ? ZERO : r == 30 ? SUBN : r == 9 || r == 44 ? INFROW : DENSE;
        c.kind[r] = kd;
        uint16_t* xr = c.x + (size_t)r * c.x_ld;
        for (long long k = c.K; k < c.x_ld; ++k) xr[k] = 0x7fc0;   /* NaN past the row: must not be read */
        if (kd == ZERO) { for (int k = 0; k < c.K; ++k) xr[k] = (rnd() & 1) ? 0x8000 : 0x0000; continue; }
        if (kd == PROBE) {
            const int g = (int)(rnd() % (uint64_t)(c.K / 32));
            for (int k = 0; k < c.K; ++k) xr[k] = 0;
            for (int k = 0; k < 32; ++k) {
                const float v = (float)((int)(rnd() % 1900) + 100) / 1000.0f;
                xr[32 * g + k] = f2bf(rnd() & 1 ? -v : v);
            }
            continue;
        }
        for (int k = 0; k < c.K; ++k) {
            const uint32_t u = (uint32_t)(rnd() % 1000);
            if (u < 5) xr[k] = 0x0000;
            else if (u < 10) xr[k] = 0x8000;
            else if (kd == SUBN || u < 15) xr[k] = (uint16_t)((rnd() & 1 ? 0x8000 : 0) | (rnd() % 0x7f + 1));
            else xr[k] = f2bf((float)((int)(rnd() % 20001) - 10000) / 2500.0f);
        }
        if (kd == INFROW) xr[rnd() % (uint64_t)c.K] = (uint16_t)((rnd() & 1 ? 0x8000 : 0) | 0x7f80);
    }
    c.ref.assign((size_t)48 * c.N, 0); c.l1.assign((size_t)48 * c.N, 0);
    for (int r = 0; r < 48; ++r) {
        if (c.kind[r] == INFROW) continue;
        const uint16_t* xr = c.x + (size_t)r * c.x_ld;
        for (int n = 0; n < c.N; ++n) {
            const float* wr = &c.wf[(size_t)n * c.K];
            double s = 0, a = 0;
            for (int k = 0; k < c.K; ++k) { const double p = bf2d(xr[k]) * (double)wr[k]; s += p; a += std::fabs(p); }
            c.ref[(size_t)r * c.N + n] = s; c.l1[(size_t)r * c.N + n] = a;
        }
    }
}

/* the output of row r (f32 or bf16 values) against the reference */
void check_row(const Case& c, int r, const float* got, const char* tag, bool bf) {
    for (int n = 0; n < c.N; ++n) {
        const double g = got[n];
        const size_t i = (size_t)r * c.N + n;
        ++g_checked;
        if (c.kind[r] == INFROW) {
            if (std::isfinite(g)) { fail(std::string(tag) + " row " + std::to_string(r) + " (an infinity) col " + std::to_string(n) + ": finite " + std::to_string(g)); return; }
            continue;
        }
        if (c.kind[r] == ZERO) {
            if (g != 0) { fail(std::string(tag) + " zero row col " + std::to_string(n) + ": " + std::to_string(g)); return; }
            continue;
        }
        if (!std::isfinite(g)) { fail(std::string(tag) + " row " + std::to_string(r) + " col " + std::to_string(n) + ": non-finite"); return; }
        const double e = std::fabs(g - c.ref[i]);
        if (c.kind[r] == PROBE) {
            const double tol = 0x1p-16 * c.l1[i] + (bf ? 0x1p-8 * std::fabs(c.ref[i]) : 0) + 1e-30;
            if (!bf && e / tol > g_worst_probe) g_worst_probe = e / tol;
            if (e > tol) { fail(std::string(tag) + " probe row " + std::to_string(r) + " col " + std::to_string(n) + ": err " + std::to_string(e / tol) + " of 2^-16 sum|xw|"); return; }
        } else {
            const double tol = 0x1p-8 * std::fabs(c.ref[i]) + 0x1p-10 * c.l1[i] + 1e-30;
            if (e / tol > g_worst_dense) g_worst_dense = e / tol;
            if (!bf && c.kind[r] == DENSE && e / (0x1p-16 * c.l1[i] + 1e-30) > g_worst_dense16) g_worst_dense16 = e / (0x1p-16 * c.l1[i] + 1e-30);
            if (e > tol) { fail(std::string(tag) + " row " + std::to_string(r) + " col " + std::to_string(n) + ": err " + std::to_string(e / tol) + " of the dense-dec bound"); return; }
        }
    }
}

/* one call with K split ks: rows [0, M) of x into a fresh y (y_ld = N + 5, sentinel 0xAB bytes); returns the M x N
 * outputs as floats and checks the sentinels */
bool run(const Case& c, const uint16_t* x, int M, int ks, bool f32, std::vector<float>& out, std::vector<uint8_t>& raw,
         const char* tag) {
    const long long y_ld = c.N + 5;
    const size_t es = f32 ? 4 : 2, rows = (size_t)M + 2;
    uint8_t* y = (uint8_t*)aalloc(rows * (size_t)y_ld * es);
    std::memset(y, 0xAB, rows * (size_t)y_ld * es);
    const int rc = r4d_gg_q4kw_emu_ks(c.w, x, c.x_ld, y, y_ld, f32 ? 1 : 0, M, c.N, c.K, ks);
    if (rc != 0) { fail(std::string(tag) + ": rc " + std::to_string(rc)); std::free(y); return false; }
    out.assign((size_t)M * c.N, 0.f);
    raw.assign((size_t)M * c.N * es, 0);
    bool ok = true;
    for (size_t r = 0; r < rows; ++r)
        for (long long n = 0; n < y_ld; ++n) {
            const uint8_t* p = y + (r * (size_t)y_ld + (size_t)n) * es;
            if ((long long)r < M && n < c.N) {
                std::memcpy(&raw[(r * (size_t)c.N + (size_t)n) * es], p, es);
                if (f32) std::memcpy(&out[r * (size_t)c.N + (size_t)n], p, 4);
                else { uint16_t b; std::memcpy(&b, p, 2); out[r * (size_t)c.N + (size_t)n] = (float)bf2d(b); }
            } else {
                for (size_t z = 0; z < es; ++z)
                    if (p[z] != 0xAB && ok) { fail(std::string(tag) + ": wrote past N or M (row " + std::to_string(r) + " col " + std::to_string(n) + ")"); ok = false; }
            }
        }
    std::free(y);
    return ok;
}

void test_case(Case& c, const std::vector<int>& Ms, bool alone_all) {
    const int U = c.K / 128, rule = r4d_gg_q4kw_ks(c.N, c.K);
    std::vector<int> kss;
    for (int ks = 1; ks <= 8 && ks <= U; ks *= 2) kss.push_back(ks);
    std::printf("shape N=%d K=%d: K splits", c.N, c.K);
    for (int ks : kss) std::printf(" %d", ks);
    std::printf(" (rule %d)\n", rule);
    int maxM = 1;
    for (int M : Ms) maxM = M > maxM ? M : maxM;
    for (int f = 0; f < 2; ++f) {
        const bool f32 = f == 0;
        const size_t es = f32 ? 4 : 2;
        for (int ks : kss) {
            char tag[96];
            /* each row alone (M = 1) */
            std::vector<std::vector<uint8_t>> alone((size_t)maxM);
            for (int r = 0; r < maxM; ++r) {
                if (!alone_all && r > 3 && r != maxM - 1 && r % 7) continue;
                std::snprintf(tag, sizeof tag, "N=%d K=%d ks=%d %s alone row %d", c.N, c.K, ks, f32 ? "f32" : "bf16", r);
                std::vector<float> o; std::vector<uint8_t> raw;   /* row r as the call's row 0 */
                if (!run(c, c.x + (size_t)r * c.x_ld, 1, ks, f32, o, raw, tag)) continue;
                alone[(size_t)r] = raw;
                check_row(c, r, o.data(), tag, !f32);
            }
            for (int M : Ms) {
                std::snprintf(tag, sizeof tag, "N=%d K=%d ks=%d %s M=%d", c.N, c.K, ks, f32 ? "f32" : "bf16", M);
                std::vector<float> o; std::vector<uint8_t> raw;
                if (!run(c, c.x, M, ks, f32, o, raw, tag)) continue;
                for (int r = 0; r < M; ++r) {
                    check_row(c, r, &o[(size_t)r * c.N], tag, !f32);
                    const std::vector<uint8_t>& a = alone[(size_t)r];
                    if (a.empty()) continue;
                    if (std::memcmp(a.data(), &raw[(size_t)r * c.N * es], (size_t)c.N * es)) {
                        fail(std::string(tag) + ": row " + std::to_string(r) + " differs from the row alone (M = 1)");
                        break;
                    }
                }
            }
        }
        /* the crossover: a test table puts this shape's first q4kw M at 3 */
        if (maxM >= 3) {
            const KwFrom tab[] = { { c.N, c.K, 3 } };
            const KwFrom* const t0 = g_kw_tab;
            const int n0 = g_kw_tab_n;
            g_kw_tab = tab; g_kw_tab_n = 1;
            const int Mx = maxM < 9 ? maxM : 9;
            std::vector<float> o; std::vector<uint8_t> raw;
            char tag[112];
            std::snprintf(tag, sizeof tag, "N=%d K=%d crossover %s M=%d", c.N, c.K, f32 ? "f32" : "bf16", Mx);
            if (run(c, c.x, Mx, rule, f32, o, raw, tag)) {
                const long long y_ld = c.N + 1;
                const size_t yb = (size_t)Mx * (size_t)y_ld * es;
                uint8_t* y = (uint8_t*)aalloc(yb);
                for (int mode : { 1, 2, 0 }) {
                    r4d_gg_q4kw_set(mode);
                    const int from = mode == 0 ? 49 : mode == 2 ? 1 : 3;
                    if (r4d_gg_q4kw_from(c.N, c.K) != from)
                        fail(std::string(tag) + ": mode " + std::to_string(mode) + " r4d_gg_q4kw_from " + std::to_string(r4d_gg_q4kw_from(c.N, c.K)) + " (want " + std::to_string(from) + ")");
                    for (int M : { 1, 2, 3, Mx }) {
                        if (M > Mx) continue;
                        std::memset(y, 0xC3, yb);
                        const int rc = r4d_gg_q4kw_gemm(c.w, (long long)c.K / 256 * 144, c.x, c.x_ld, y, y_ld, f32 ? 1 : 0, M, c.N, c.K, nullptr, 0);
                        const std::string mt = std::string(tag) + " mode " + std::to_string(mode) + " at M=" + std::to_string(M);
                        if (M < from) {
                            bool touched = false;
                            for (size_t i = 0; i < yb; ++i) touched |= y[i] != 0xC3;
                            if (rc != 1 || touched) fail(mt + ": rc " + std::to_string(rc) + (touched ? ", y written" : "") + " (want declined, 1, y untouched)");
                        } else if (rc != 0) {
                            fail(mt + ": rc " + std::to_string(rc) + " (want served, 0)");
                        } else {
                            for (int r = 0; r < M; ++r)
                                if (std::memcmp(y + (size_t)r * (size_t)y_ld * es, &raw[(size_t)r * c.N * es], (size_t)c.N * es)) {
                                    fail(mt + ": row " + std::to_string(r) + " differs from the rule split's call"); break;
                                }
                        }
                    }
                }
                std::free(y);
            }
            r4d_gg_q4kw_set(-1);
            g_kw_tab = t0; g_kw_tab_n = n0;
        }
        /* the public entry: the rule's split, the same bytes */
        {
            const int M = maxM < 17 ? maxM : 17;
            std::vector<float> o; std::vector<uint8_t> raw;
            char tag[96];
            std::snprintf(tag, sizeof tag, "N=%d K=%d entry %s M=%d", c.N, c.K, f32 ? "f32" : "bf16", M);
            if (!run(c, c.x, M, rule, f32, o, raw, tag)) continue;
            const long long y_ld = c.N + 1;
            uint8_t* y = (uint8_t*)aalloc((size_t)M * (size_t)y_ld * es);
            const int rc = r4d_gg_q4kw_gemm(c.w, (long long)c.K / 256 * 144, c.x, c.x_ld, y, y_ld, f32 ? 1 : 0, M, c.N, c.K, nullptr, 0);
            if (rc != 0) fail(std::string(tag) + ": rc " + std::to_string(rc) + " (want served, 0)");
            else
                for (int r = 0; r < M; ++r)
                    if (std::memcmp(y + (size_t)r * (size_t)y_ld * es, &raw[(size_t)r * c.N * es], (size_t)c.N * es)) {
                        fail(std::string(tag) + ": row " + std::to_string(r) + " differs from the rule split's call"); break;
                    }
            std::free(y);
        }
    }
}

void test_declines(const Case& c) {
    const long long w_ld = (long long)c.K / 256 * 144;
    const int N = c.N, K = c.K;
    std::vector<uint8_t> ybuf((size_t)(4 * N * 4 + 64), 0x5A);
    uint8_t* y = ybuf.data();
    struct D { const char* what; const void* w; long long w_ld; const void* x; long long x_ld; int M, N, K; };
    const D ds[] = {
        { "x 2 bytes off 16", c.w, w_ld, c.x + 1, c.x_ld, 4, N, K },
        { "x_ld % 8", c.w, w_ld, c.x, c.x_ld - 4, 4, N, K },
        { "w 4 bytes off 16", c.w + 4, w_ld, c.x, c.x_ld, 4, N, K },
        { "w_ld not the blocks'", c.w, w_ld + 16, c.x, c.x_ld, 4, N, K },
        { "K % 256", c.w, (long long)(K - 128) / 256 * 144, c.x, c.x_ld, 4, N, K - 128 },
        { "M 49", c.w, w_ld, c.x, c.x_ld, 49, N, K },
        { "M 0", c.w, w_ld, c.x, c.x_ld, 0, N, K },
        { "N 0", c.w, w_ld, c.x, c.x_ld, 4, 0, K },
    };
    for (const D& d : ds) {
        const int rc = r4d_gg_q4kw_gemm(d.w, d.w_ld, d.x, d.x_ld, y, N, 1, d.M, d.N, d.K, nullptr, 0);
        bool touched = false;
        for (uint8_t b : ybuf) touched |= b != 0x5A;
        if (rc != 1 || touched) fail(std::string("decline '") + d.what + "': rc " + std::to_string(rc) + (touched ? ", y written" : ""));
    }
    r4d_gg_q4kw_set(0);
    {
        const int rc = r4d_gg_q4kw_gemm(c.w, w_ld, c.x, c.x_ld, y, N, 1, 4, N, K, nullptr, 0);
        bool touched = false;
        for (uint8_t b : ybuf) touched |= b != 0x5A;
        if (rc != 1 || touched || r4d_gg_q4kw_on()) fail("r4d_gg_q4kw_set(0): rc " + std::to_string(rc) + (touched ? ", y written" : "") + ", on " + std::to_string(r4d_gg_q4kw_on()));
    }
    r4d_gg_q4kw_set(1);
    /* a shape the table does not list: declined below kKwFromOther, served from it on */
    for (int M = 1; M <= 4; ++M) {
        const int rc = r4d_gg_q4kw_gemm(c.w, w_ld, c.x, c.x_ld, y, N, 1, M, N, K, nullptr, 0);
        if (rc != (M < kKwFromOther ? 1 : 0)) fail("unlisted shape at M=" + std::to_string(M) + ": rc " + std::to_string(rc));
    }
    r4d_gg_q4kw_set(-1);
    std::printf("declines: %zu cases + the switch off\n", sizeof ds / sizeof ds[0]);
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false, env = false;
    int expect = -1;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "quick")) quick = true;
        else if (!std::strcmp(argv[i], "env")) env = true;
        else if (!std::strcmp(argv[i], "expect=on")) expect = 1;
        else if (!std::strcmp(argv[i], "expect=off")) expect = 0;
        else if (!std::strcmp(argv[i], "expect=all")) expect = 2;
        else { std::fprintf(stderr, "r4d_emu_q4kw: unknown argument '%s' (quick, env [expect=on|off|all])\n", argv[i]); return 2; }
    }
    if (env) {
        Case c; c.N = 24; c.K = 512; build(c);
        std::vector<float> y((size_t)4 * c.N, 0.f);
        const int rc = r4d_gg_q4kw_gemm(c.w, (long long)c.K / 256 * 144, c.x, c.x_ld, y.data(), c.N, 1, 4, c.N, c.K, nullptr, 0);
        const int mode = r4d_gg_q4kw_mode(), on = r4d_gg_q4kw_on();
        /* a listed shape (the compiled table's first entry) at M = 1, below its crossover in mode 1: the entry must
         * decline before it reads anything (pointers that are never dereferenced) */
        const KwFrom& t = kKwFrom[0];
        uint16_t ysent[8] = { 0x5A5A, 0x5A5A, 0x5A5A, 0x5A5A, 0x5A5A, 0x5A5A, 0x5A5A, 0x5A5A };
        const int rl = mode == 1 && t.from > 1
            ? r4d_gg_q4kw_gemm((const void*)16, (long long)t.K / 256 * 144, (const void*)16, t.K, ysent, t.N, 0, 1, t.N, t.K, nullptr, 0) : -9;
        bool touched = false;
        for (uint16_t v : ysent) touched |= v != 0x5A5A;
        std::printf("Q4KW switch %s (mode %d); a small call %s; %dx%d: q4kw from M=%d%s\n", on ? "on" : "off", mode,
                    rc == 0 ? "served" : rc == 1 ? "declined" : "FAILED", t.N, t.K, r4d_gg_q4kw_from(t.N, t.K),
                    rl == -9 ? "" : rl == 1 && !touched ? ", its M=1 declined" : ", its M=1 NOT declined");
        if (rc != 0 && rc != 1) return 1;
        const int want_from = mode == 0 ? 49 : mode == 2 ? 1 : t.from;
        if (r4d_gg_q4kw_from(t.N, t.K) != want_from || (rl != -9 && (rl != 1 || touched))) { std::printf("Q4KW ENV: FAIL (the crossover rule)\n"); return 1; }
        if (expect >= 0 && (mode != (expect == 0 ? 0 : expect == 2 ? 2 : 1) || rc != (expect ? 0 : 1))) {
            std::printf("Q4KW ENV: FAIL (want %s)\n", expect == 2 ? "all" : expect ? "on" : "off");
            return 1;
        }
        return 0;
    }
    std::vector<int> Ms;
    if (quick) Ms = { 1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 31, 33, 48 };
    else for (int m = 1; m <= 48; ++m) Ms.push_back(m);
    struct S { int N, K; bool big; };
    const S shapes[] = { { 72, 4096, false }, { 40, 6656, false }, { 24, 19968, true }, { 33, 256, false }, { 520, 512, false } };
    for (const S& s : shapes) {
        Case c; c.N = s.N; c.K = s.K;
        build(c);
        std::vector<int> ms = Ms;
        if (s.big && quick) ms = { 1, 3, 16, 17, 48 };
        test_case(c, ms, !quick || !s.big);
        if (s.K == 4096) test_declines(c);
        std::free(c.w); std::free(c.x);
    }
    std::printf("checked %lld outputs; worst dense %.3g of the dense-dec bound (%.3g of 2^-16 sum|xw|), worst probe %.3g of 2^-16 sum|xw|\n",
                g_checked, g_worst_dense, g_worst_dense16, g_worst_probe);
    if (g_fail) { std::printf("Q4KW EMU: FAIL (%d)\n", g_fail); return 1; }
    std::printf("Q4KW EMU: PASS\n");
    return 0;
}
