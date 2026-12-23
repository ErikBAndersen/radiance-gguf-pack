/* tests/r4d_emu: every row entry of the GGUF block family (r4d_ds41_ggml.hip with the units it calls) at every
 * block type it reads, on the host SIMT emulator.
 *
 * For each of the 21 types: gemm_nt_ggml at M = 1 and 3 (the decode band) and 60 (prefill), logits_gemm_ggml at
 * M = 2, moe_gemm_ggml over 5 experts at 4 tokens (decode) and 150 (prefill), embed_lookup_ggml. Each case:
 *   - reference: every output within 2^-8 |y| + 2^-10 sum |x w| of a double-precision sum over libquant's
 *     dequantised values (ggcheck's dense bound); embeddings equal to the dequantised row rounded once;
 *   - golden (`check FILE`): the output's hash equals the one FILE names. The file was printed by `golden` from a
 *     build of this test against the units of the GGUF fork (gguf-2.13.0, libr4d/), so the vendored kernel keeps
 *     the fork's bits at every type. Run it with RADIANCE_GG_Q4K_WMMA=0, RADIANCE_GG_Q4K_WM_MT=3 and R4D_GG_K1=0:
 *     the paths the fork does not have are off.
 * Without an argument only the reference is checked, on whatever paths the environment leaves on.
 *
 *   r4d_emu_ggall [golden | check FILE] */
#include "r4d_plugin.h"

#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"
#include "rad_abi.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

/* r4d_ggml_wmma.hip (q8_0 and iq2_xxs at M <= 48) does not run on this emulator: its entries decline, so those
 * types take the kernels behind it. The file itself is stock's in the pack and in the fork. */
extern "C" int r4d_ggml_wmma_gemm(int, const void*, long long, const void*, long long, void*, long long, int, int, int,
                                  int, RadStream, int) { return 1; }
extern "C" int r4d_ggml_wmma_moe(const void*, const void* const*, long long, long long, const void*, long long,
                                 const int32_t*, const int32_t*, int, int, int, int, int, void*, long long, int, int,
                                 RadStream, int) { return 1; }

namespace {

struct Ty { const char* name; uint32_t id; int qk, bb; };
const Ty kTypes[] = {
    { "q8_0", 8, 32, 34 },      { "q4_0", 2, 32, 18 },     { "q4_1", 3, 32, 20 },      { "q5_0", 6, 32, 22 },
    { "q5_1", 7, 32, 24 },      { "q2_K", 10, 256, 84 },   { "q3_K", 11, 256, 110 },   { "q4_K", 12, 256, 144 },
    { "q5_K", 13, 256, 176 },   { "q6_K", 14, 256, 210 },  { "iq2_xxs", 16, 256, 66 }, { "iq2_xs", 17, 256, 74 },
    { "iq3_xxs", 18, 256, 98 }, { "iq1_s", 19, 256, 50 },  { "iq4_nl", 20, 32, 18 },   { "iq3_s", 21, 256, 110 },
    { "iq2_s", 22, 256, 82 },   { "iq4_xs", 23, 256, 136 }, { "iq1_m", 29, 256, 56 },   { "q2_0", 0, 64, 18 },
    { "q1_0", 0, 128, 18 },
};

uint64_t g_rs;
uint64_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }
uint64_t fnv(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}
uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
double bf2d(uint16_t b) { const uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
struct Buf {   /* 256-byte aligned, padded */
    std::vector<uint8_t> v; uint8_t* p;
    explicit Buf(size_t n, int fill = 0) : v(n + 1024, (uint8_t)fill) { p = (uint8_t*)(((uintptr_t)v.data() + 255) & ~(uintptr_t)255); }
};

/* Random blocks with finite scales. A block's f16 scales are the only bytes that can hold an infinity or a NaN;
 * where they sit differs by type, so a block is drawn again until its dequantised values are finite and moderate. */
void make_blocks(const Ty& t, uint32_t id, uint8_t* w, int64_t nblk) {
    const auto dq = lq::ggml::dequant_of(id);
    std::vector<float> f((size_t)t.qk);
    for (int64_t b = 0; b < nblk; ++b) {
        uint8_t* p = w + b * t.bb;
        for (int tries = 0;; ++tries) {
            for (int i = 0; i < t.bb; ++i) p[i] = (uint8_t)rnd();
            dq(p, f.data(), t.qk);
            bool ok = true;
            for (float x : f) ok = ok && std::isfinite(x) && std::fabs(x) < 4096.0f;
            if (ok) break;
            if (tries > 100000) { std::fprintf(stderr, "%s: no finite block found\n", t.name); std::exit(2); }
        }
    }
}

RadTensor ten(void* d, uint32_t dt, std::vector<int64_t> sh) {
    RadTensor t; std::memset(&t, 0, sizeof t);
    t.data = d; t.dtype = dt; t.rank = (uint32_t)sh.size();
    int64_t st = 1;
    for (int i = (int)sh.size() - 1; i >= 0; --i) { t.shape[i] = sh[(size_t)i]; t.stride[i] = st; st *= sh[(size_t)i]; }
    return t;
}
RadParam pi(const char* k, long long v) { RadParam p; std::memset(&p, 0, sizeof p); p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam ps(const char* k, const char* v) { RadParam p; std::memset(&p, 0, sizeof p); p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

int g_fail = 0, g_cases = 0;
double g_worst = 0;
bool g_golden = false;
std::map<std::string, uint64_t> g_gold;
void fail(const std::string& m) { if (++g_fail <= 40) std::printf("FAIL %s\n", m.c_str()); }

void done(const std::string& tag, const void* y, size_t n) {
    ++g_cases;
    const uint64_t h = fnv(y, n);
    if (g_golden) std::printf("GOLD %s %016llx\n", tag.c_str(), (unsigned long long)h);
    if (!g_gold.empty()) {
        const auto it = g_gold.find(tag);
        if (it == g_gold.end()) fail(tag + ": no golden hash of that name");
        else if (it->second != h) fail(tag + ": the bytes are not the fork's");
    }
}
/* one output against the double sum */
void check(const std::string& tag, int r, int n, double got, const uint16_t* x, const float* w, int K) {
    double sum = 0, sa = 0;
    for (int k = 0; k < K; ++k) { const double p = bf2d(x[k]) * (double)w[k]; sum += p; sa += std::fabs(p); }
    const double err = std::fabs(got - sum), bound = 0x1p-8 * std::fabs(sum) + 0x1p-10 * sa + 1e-30;
    if (!(err <= bound)) fail(tag + ": row " + std::to_string(r) + " output " + std::to_string(n) + ": " + std::to_string(got) + ", want " + std::to_string(sum));
    if (err / bound > g_worst) g_worst = err / bound;
}
std::vector<uint16_t> acts(int M, int K, Buf& b) {
    std::vector<uint16_t> x((size_t)M * K);
    for (auto& e : x) e = f2bf((float)((int)(rnd() % 20001) - 10000) / 4000.0f);
    std::memcpy(b.p, x.data(), x.size() * 2);
    return x;
}
int call(int (*fn)(const RadArgs*, RadStream), std::vector<RadTensor> t, std::vector<RadParam> p) {
    RadArgs a; std::memset(&a, 0, sizeof a);
    a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size();
    return fn(&a, nullptr);
}

void run_type(const Ty& t, uint32_t id) {
    const int K = 512, N = 45;
    const int64_t rb = (int64_t)K / t.qk * t.bb;
    const auto dq = lq::ggml::dequant_of(id);
    g_rs = 0x9E3779B97F4A7C15ull ^ ((uint64_t)id << 32) ^ (uint64_t)t.bb;
    const int NE = 5;
    Buf w((size_t)(NE * N * rb));
    make_blocks(t, id, w.p, (int64_t)NE * N * (K / t.qk));
    std::vector<float> wf((size_t)NE * N * K);
    for (int n = 0; n < NE * N; ++n) dq(w.p + n * rb, &wf[(size_t)n * K], K);
    for (int logits = 0; logits < 2; ++logits)
        for (int M : { 1, 3, 60 }) {
            if (logits && M != 3) continue;
            const std::string tag = std::string(t.name) + (logits ? " logits" : " gemm") + " M=" + std::to_string(M);
            Buf xb((size_t)M * K * 2), y((size_t)M * N * 4, 0xA5);
            const std::vector<uint16_t> x = acts(M, K, xb);
            const char *nN = logits ? "n_vocab" : "N", *nK = logits ? "n_embd" : "K";
            auto fn = logits ? (M <= 16 ? r4d_rad_logits_gemm_ggml_gemv : r4d_rad_logits_gemm_ggml_tiled)
                             : (M <= 16 ? r4d_rad_gemm_nt_ggml_gemv : r4d_rad_gemm_nt_ggml_tiled);
            const int rc = call(fn, { ten(xb.p, RAD_BF16, { M, K }), ten(w.p, RAD_U8, { N, rb }), ten(y.p, logits ? RAD_F32 : RAD_BF16, { M, N }) },
                                { pi("M", M), pi(nN, N), pi(nK, K), ps("type", t.name), ps("dtype", "bf16") });
            if (rc != 0) { fail(tag + ": rc " + std::to_string(rc)); continue; }
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    double g;
                    if (logits) { float f; std::memcpy(&f, y.p + ((size_t)m * N + n) * 4, 4); g = f; }
                    else { uint16_t b; std::memcpy(&b, y.p + ((size_t)m * N + n) * 2, 2); g = bf2d(b); }
                    check(tag, m, n, g, &x[(size_t)m * K], &wf[(size_t)n * K], K);
                }
            done(tag, y.p, (size_t)M * N * (logits ? 4 : 2));
        }
    /* the routed form: `tokens` tokens, top_k 2 of 5 experts, rows sorted by expert (stable in token order) */
    for (int tokens : { 4, 150 }) {
        const int top_k = 2, T = tokens * top_k;
        const std::string tag = std::string(t.name) + " moe T=" + std::to_string(tokens);
        Buf xb((size_t)tokens * K * 2), y((size_t)T * N * 2, 0xA5), so((size_t)T * 4), of((size_t)(NE + 1) * 4);
        const std::vector<uint16_t> x = acts(tokens, K, xb);
        std::vector<std::vector<int>> of_e((size_t)NE);
        for (int k = 0; k < tokens; ++k) {
            const int e0 = (int)(rnd() % NE), e1 = (e0 + 1 + (int)(rnd() % (NE - 1))) % NE;
            of_e[(size_t)e0].push_back(k * top_k); of_e[(size_t)e1].push_back(k * top_k + 1);
        }
        int32_t *S = (int32_t*)so.p, *O = (int32_t*)of.p;
        int at = 0;
        std::vector<int> exp((size_t)T);
        for (int e = 0; e < NE; ++e) { O[e] = at; for (int r : of_e[(size_t)e]) { exp[(size_t)at] = e; S[at++] = r; } }
        O[NE] = at;
        const int rc = call(tokens <= 16 ? r4d_rad_moe_gemm_ggml_gemv : r4d_rad_moe_gemm_ggml_tiled,
                            { ten(xb.p, RAD_BF16, { tokens, K }), ten(w.p, RAD_U8, { NE, N, rb }), ten(so.p, RAD_I32, { T }),
                              ten(of.p, RAD_I32, { NE + 1 }), ten(y.p, RAD_BF16, { T, N }) },
                            { pi("M", tokens), pi("N", N), pi("K", K), pi("n_expert", NE), pi("top_k", top_k), ps("a_order", "token"),
                              ps("type", t.name), ps("dtype", "bf16") });
        if (rc != 0) { fail(tag + ": rc " + std::to_string(rc)); continue; }
        for (int i = 0; i < T; ++i)
            for (int n = 0; n < N; ++n) {
                uint16_t b; std::memcpy(&b, y.p + ((size_t)i * N + n) * 2, 2);
                check(tag, i, n, bf2d(b), &x[(size_t)(S[i] / top_k) * K], &wf[((size_t)exp[(size_t)i] * N + n) * K], K);
            }
        done(tag, y.p, (size_t)T * N * 2);
    }
    {
        const std::string tag = std::string(t.name) + " embed";
        const int M = 4;
        Buf tk((size_t)M * 4), y((size_t)M * K * 2, 0xA5);
        const int32_t ids[4] = { 7, 0, N - 1, -1 };
        std::memcpy(tk.p, ids, sizeof ids);
        RadParam mu; std::memset(&mu, 0, sizeof mu); mu.key = "mult"; mu.kind = RAD_P_F64; mu.dval = 1.0;
        const int rc = call(r4d_rad_embed_lookup_ggml, { ten(tk.p, RAD_I32, { M }), ten(w.p, RAD_U8, { N, rb }), ten(y.p, RAD_BF16, { M, K }) },
                            { pi("M", M), pi("n_vocab", N), pi("n_embd", K), ps("type", t.name), ps("dtype", "bf16"), mu });
        if (rc != 0) { fail(tag + ": rc " + std::to_string(rc)); return; }
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k) {
                uint16_t b; std::memcpy(&b, y.p + ((size_t)m * K + k) * 2, 2);
                const uint16_t want = ids[m] < 0 ? 0 : f2bf(wf[(size_t)ids[m] * K + k]);
                if (b != want && bf2d(b) != bf2d(want)) { fail(tag + ": row " + std::to_string(m) + " value " + std::to_string(k)); m = M; break; }
            }
        done(tag, y.p, (size_t)M * K * 2);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "golden")) g_golden = true;
    else if (argc == 3 && !std::strcmp(argv[1], "check")) {
        FILE* f = std::fopen(argv[2], "r");
        if (!f) { std::printf("cannot open %s\n", argv[2]); return 2; }
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            std::string s(line);
            if (s.compare(0, 5, "GOLD ")) continue;
            while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
            const size_t sp = s.rfind(' ');
            g_gold[s.substr(5, sp - 5)] = std::strtoull(s.c_str() + sp + 1, nullptr, 16);
        }
        std::fclose(f);
        if (g_gold.empty()) { std::printf("%s names no hash\n", argv[2]); return 2; }
    } else if (argc != 1) { std::printf("usage: r4d_emu_ggall [golden | check FILE]\n"); return 2; }
    for (const Ty& t : kTypes) {
        uint32_t id = t.id;
        if (!id) id = !std::strcmp(t.name, "q2_0") ? (uint32_t)lq::ggml::GGML_TYPE_Q2_0 : (uint32_t)lq::ggml::GGML_TYPE_Q1_0;
        run_type(t, id);
        std::fflush(stdout);
    }
    if (!g_gold.empty() && (int)g_gold.size() != g_cases) fail("the golden file names " + std::to_string(g_gold.size()) + " cases, this run made " + std::to_string(g_cases));
    std::printf("%s: %zu types, %d cases, %d failures; worst error %.3g of the bound\n", g_fail ? "FAIL" : "PASS",
                sizeof kTypes / sizeof kTypes[0], g_cases, g_fail, g_worst);
    return g_fail ? 1 : 0;
}
