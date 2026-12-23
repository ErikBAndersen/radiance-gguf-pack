/* tests/r4d_emu: the two rows of ggx_ops.hip on the host emulator, and the host library's (ggx_host.so, named on
 * the command line) beside them, against the definitions written out here.
 *
 *   r4d_emu_ops [GGX_HOST.so]
 */
#include "r4d_plugin.h"
#include "rad_abi.h"
#include "rad_plugin.h"

#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int ggx_rad_unit_transpose(const RadArgs*, RadStream);
int ggx_rad_embed_packed(const RadArgs*, RadStream);

namespace {

int g_cases = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_cases;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}
uint32_t g_r = 1;
uint32_t rnd() { g_r = g_r * 1664525u + 1013904223u; return g_r >> 8; }
uint16_t bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
RadTensor ten(void* d, uint32_t dt, int64_t r, int64_t c, int64_t ld) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c; t.stride[0] = ld; t.stride[1] = 1;
    return t;
}
RadParam pi(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = p.ihi = v; return p; }

using Fn = int (*)(const RadArgs*, RadStream);

void transpose(Fn fn, const char* who) {
    struct G { int M, n, O, I, pad; };
    for (const G& g : { G{ 1, 128, 16, 2, 0 }, G{ 7, 128, 16, 3, 0 }, G{ 65, 128, 16, 2, 64 }, G{ 2, 3, 5, 4, 1 } }) {
        const int W = g.n * g.O * g.I, ld = W + g.pad;
        std::vector<uint16_t> x((size_t)ld * g.M), y((size_t)ld * g.M, 0xdead);
        for (auto& v : x) v = (uint16_t)(rnd() & 0x3fff);
        RadTensor t[2] = { ten(x.data(), RAD_BF16, g.M, W, ld), ten(y.data(), RAD_BF16, g.M, W, ld) };
        RadParam p[] = { pi("M", g.M), pi("n", g.n), pi("outer", g.O), pi("inner", g.I) };
        RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = 4; a.world_size = 1;
        bool ok = fn(&a, nullptr) == RAD_OK;
        for (int m = 0; ok && m < g.M; ++m) {
            for (int j = 0; j < g.I; ++j)
                for (int i = 0; i < g.O; ++i)
                    for (int c = 0; c < g.n; ++c)
                        ok = ok && y[(size_t)m * ld + (j * g.O + i) * g.n + c] == x[(size_t)m * ld + (i * g.I + j) * g.n + c];
            for (int c = W; c < ld; ++c) ok = ok && y[(size_t)m * ld + c] == 0xdead;
        }
        check(ok, std::string(who) + " unit_transpose M=" + std::to_string(g.M) + " W=" + std::to_string(W));
    }
}

/* codes i5 (Q5_0's), i3 and u6 at rows of 160 and 128; scales f16 (as the files have), bf16 and f32 */
void gather(Fn fn, const char* who) {
    for (const uint32_t cdt : { (uint32_t)RAD_I5, (uint32_t)RAD_I3, (uint32_t)RAD_U6 })
        for (const uint32_t sdt : { (uint32_t)RAD_F16, (uint32_t)RAD_BF16, (uint32_t)RAD_F32 })
            for (const int E : { 160, 128 }) {
                const int V = 300, G = 32, M = 41;
                int sg = 0;
                const int bits = rad_dtype_packed_int(cdt, &sg);
                const int64_t rb = rad_dtype_bytes(cdt, E);
                std::vector<uint8_t> codes((size_t)(rb * V), 0);
                std::vector<int> code((size_t)E * V);
                std::vector<float> sv((size_t)(E / G) * V);
                std::vector<uint8_t> sb(sv.size() * 4);
                for (int r = 0; r < V; ++r)
                    for (int i = 0; i < E; ++i) {
                        const int u = (int)(rnd() & ((1u << bits) - 1u));
                        for (int k = 0; k < bits; ++k)
                            if (u >> k & 1) codes[(size_t)(r * rb + ((i * bits + k) >> 3))] |= (uint8_t)(1 << ((i * bits + k) & 7));
                        code[(size_t)r * E + i] = sg && (u >> (bits - 1)) ? u - (1 << bits) : u;
                    }
                for (size_t i = 0; i < sv.size(); ++i) {
                    /* a value exact in all three: 1 + k/64 times a power of two; one f16 subnormal */
                    sv[i] = i == 5 && sdt != RAD_BF16 ? std::ldexp(3.0f, -24)
                                                      : std::ldexp(1.0f + (float)(rnd() & 63) / 64.0f, -(int)(rnd() % 12));
                    if (sdt == RAD_F32) std::memcpy(&sb[i * 4], &sv[i], 4);
                    else {
                        const _Float16 h = (_Float16)sv[i];
                        const uint16_t b = bf(sv[i]);
                        std::memcpy(&sb[i * 2], sdt == RAD_F16 ? (const void*)&h : (const void*)&b, 2);
                    }
                }
                std::vector<int32_t> tok((size_t)M);
                for (auto& v : tok) v = (int32_t)(rnd() % (uint32_t)V);
                tok[3] = -1; tok[4] = V - 1;
                std::vector<uint16_t> x((size_t)M * E, 0xdead);
                RadTensor t[5] = {};
                t[0] = ten(tok.data(), RAD_I32, M, 1, 1); t[0].rank = 1; t[0].stride[0] = 1;
                t[1] = ten(codes.data(), cdt, V, E, E);
                t[2] = ten(sb.data(), sdt, V, E / G, E / G);
                t[4] = ten(x.data(), RAD_BF16, M, E, E);
                RadParam p[] = { pi("M", M), pi("n_embd", E), pi("n_vocab", V), pi("group", G), pi("vocab_offset", 0) };
                RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 5; a.world_size = 1;
                const int rc = fn(&a, nullptr);
                bool ok = rc == RAD_OK;
                for (int m = 0; ok && m < M; ++m)
                    for (int i = 0; i < E; ++i) {
                        const int id = tok[(size_t)m];
                        const float v = id < 0 ? 0.0f : (float)code[(size_t)id * E + i] * sv[(size_t)id * (E / G) + i / G];
                        ok = ok && x[(size_t)m * E + i] == bf(v);
                    }
                check(ok, std::string(who) + " embed_lookup_planes " + rad_dtype_name(cdt) + " scale " +
                          rad_dtype_name(sdt) + " E=" + std::to_string(E) + " rc " + std::to_string(rc));
            }
    /* 4-bit codes stay stock's: nothing here reads a codebook, and a codebook is refused */
    uint8_t b[64] = {}; uint16_t s[8] = {}, x[32]; int32_t id = 0; float cb[32] = {};
    RadTensor t[5] = { ten(&id, RAD_I32, 1, 1, 1), ten(b, RAD_U5, 1, 32, 32), ten(s, RAD_F16, 1, 1, 1),
                       ten(cb, RAD_F32, 1, 32, 32), ten(x, RAD_BF16, 1, 32, 32) };
    RadParam p[] = { pi("M", 1), pi("n_embd", 32), pi("n_vocab", 1), pi("group", 32), pi("vocab_offset", 0) };
    RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 5; a.world_size = 1;
    check(fn(&a, nullptr) == RAD_E_DTYPE, std::string(who) + " a codebook is refused");
}

}  // namespace

int main(int argc, char** argv) {
    transpose(ggx_rad_unit_transpose, "card kernel:");
    gather(ggx_rad_embed_packed, "card kernel:");
    if (argc > 1) {
        void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!h) { std::printf("%s\n", dlerror()); return 1; }
        const auto count = (int (*)())dlsym(h, "rad_kernel_count");
        const auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        int seen = 0;
        for (int i = 0; count && at && i < count(); ++i) {
            const RadKernelInfo* k = at(i);
            if (!std::strcmp(k->op, "unit_transpose")) { transpose(k->launch, "host library:"); ++seen; }
            if (!std::strcmp(k->op, "embed_lookup_planes")) { gather(k->launch, "host library:"); ++seen; }
        }
        check(seen == 2, "the host library has both rows");
    }
    std::printf("%d cases, %d failed\n", g_cases, g_fail);
    return g_fail != 0;
}
