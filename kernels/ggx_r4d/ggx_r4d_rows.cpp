/* ggx_r4d_rows.cpp -- ggx_r4d, the pack's RDNA4 (gfx1201) kernel library: gemm_nt_ggml,
 * moe_gemm_ggml, logits_gemm_ggml and embed_lookup_ggml over llama.cpp's GGUF blocks, on the card.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen. Derived from Radiance's libr4d (libr4d/r4d_rows.cpp, Copyright 2026
 * Deadcode and the radiance contributors, Apache-2.0); see NOTICE.
 *
 * The four ops are stock's own (abi/rad_op_schemas.h); this library adds rows under them, and
 * two for gguf_exact_qwen4 (ggx_ops.hip): a gather from an n-gram table of packed codes
 * (embed_lookup_planes) and the pack's own op unit_transpose. The GGUF rows are libr4d's GGUF block family as our series has it (pack/vendor/libr4d: r4d_ds41_ggml.hip,
 * r4d_ggml_wmma.hip, the multi-row decode form, the one-row Q4_K / Q6_K GEMV, and the row table
 * r4d_ds41_ggml.inc), included here unchanged and renamed ggx_<row> so no row name is shared with
 * stock libr4d. Against stock 2.14.0 they add:
 *
 *   - 12 block types stock does not read (K1, 48b1f031): q4_0 q4_1 q5_0 q2_K q3_K iq4_xs iq2_xs
 *     iq2_s iq3_s iq1_m q2_0 q1_0, on the decode, tiled, WMMA and lookup kernels (q4_K and q5_1 are
 *     stock's too since 2.14.0);
 *   - [rows..., K] inputs and [rows..., N] outputs for gemm_nt_ggml (K2, 9c22bbbe);
 *   - q8_0, q6_K and q5_K experts to the WMMA kernel at prefill (K1);
 *   - Q4_K at up to 48 rows on the bf16 WMMA, from a crossover row count of the shape on
 *     (r4d_ggml_q4kw.hip), and Q4_K windows of 3 and 4 rows on one matmul
 *     (RADIANCE_GG_Q4K_WMMA=0 and RADIANCE_GG_Q4K_WM_MT=3 turn them off);
 *   - the one-row Q4_K / Q6_K decode GEMV, each sub-block's scale applied to its partial sum
 *     (31e55371, r4d_ggml_k1.hip; R4D_GG_K1=0 turns it off). Its outputs are not the stock
 *     kernel's bits; against llama.cpp's logits it measured closer than the stock kernel on
 *     Mistral-7B Q4_K_M (KL 0.00029 -> 0.00027).
 *
 * The rows take every GGUF type stock libr4d's rows take as well, so with the pack's directory
 * ahead of the image's on RADIANCE_HOME this library serves every gemm_nt_ggml / moe_gemm_ggml /
 * logits_gemm_ggml / embed_lookup_ggml on the card (the first library with an accepted row wins,
 * docs/PLUGIN.md section 2), stock's deepseek41 and nemotronh GGUF containers included. A
 * `kernels:` list without ggx_r4d keeps stock's rows.
 *
 * Chaining (rad_kernel_chain) follows stock libr4d's rule for these rows: the embedding always,
 * the decode GEMVs only at RADIANCE_DS41_CHAIN=1; at RADIANCE_GGML_CHAIN=1 the tiled rows too, whose
 * launches run the decode kernels at decode heights (the series' 5e3ad296).
 */
#include "r4d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"
#include "ggx_schemas.h"

#include <dirent.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef GGUF_PACK_VERSION
#error "GGUF_PACK_VERSION is set by pack/CMakeLists.txt"
#endif
#ifndef R4D_HAVE_GGML
#error "ggx_r4d needs libquant's GGUF block definitions (R4D_HAVE_GGML, pack/CMakeLists.txt)"
#endif

int ggx_rad_unit_transpose(const RadArgs*, RadStream);   /* ggx_ops.hip */
int ggx_rad_embed_packed(const RadArgs*, RadStream);

/* r4d_emit.h's dispatch log (stock defines it in r4d_rows.cpp; nothing sets it here). */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

/* The row table's constraint specs, as stock r4d_rows.cpp includes them. */
#define R4D_DS41_SPECS
#include "r4d_ds41_ggml.inc"
#undef R4D_DS41_SPECS

namespace {

/* The rows as the vendored table names them. */
const RadKernelInfo kUpstreamRows[] = {
#define R4D_DS41_ROWS
#include "r4d_ds41_ggml.inc"
#undef R4D_DS41_ROWS
};
constexpr int kNUpstream = (int)(sizeof(kUpstreamRows) / sizeof(kUpstreamRows[0]));

/* The pack's rows behind them (ggx_schemas.h, ggx_ops.hip): a gather from a table of packed codes under
 * stock's embed_lookup_planes, and the pack's own unit_transpose. */
const RadConstraint cPacked[] = { C_GE("M", 1), C_EQ("vocab_offset", 0), C_IN("dtype", "bf16") };
const RadConstraint cTranspose[] = { C_IN("dtype", "bf16") };
const RadKernelInfo kOwn[] = {
    { "ggx_embed_lookup_packed_bf16", "embed_lookup_planes", "vocab",
      "embedding gather from a table of packed 1- to 7-bit codes and a scale a group, read in place",
      "any M, n_embd a multiple of group; one thread an element of a gathered row",
      "i1..i7 u1..u7 codes; f32 f16 bf16 scale; no codebook; i32 tokens; bf16 x",
      RAD_DOMAIN_DEVICE, 0, ROW(cPacked), NOTUNE, nullptr, nullptr, ggx_rad_embed_packed, nullptr,
      nullptr, nullptr, ggx::embed_packed_shape, nullptr, nullptr, 0 },
    { "ggx_unit_transpose_bf16", "unit_transpose", "elem",
      "y[m, j, i, :] = x[m, i, j, :] over each row's [outer, inner] grid of n-wide units",
      "any M; source and destination row pitches are read off the operands", "bf16",
      RAD_DOMAIN_DEVICE, 0, ROW(cTranspose), NOTUNE, nullptr, nullptr, ggx_rad_unit_transpose, nullptr,
      nullptr, nullptr, ggx::unit_transpose_shape, nullptr, nullptr, 0 },
};
constexpr int kNRows = kNUpstream + 2;

/* The same rows under the pack's names. */
struct Rows {
    std::string   names[kNRows];
    RadKernelInfo info[kNRows];
    Rows() {
        info[kNUpstream] = kOwn[0];
        info[kNUpstream + 1] = kOwn[1];
        for (int i = 0; i < kNUpstream; ++i) {
            names[i] = std::string("ggx_") + kUpstreamRows[i].name;
            info[i] = kUpstreamRows[i];
            info[i].name = names[i].c_str();
        }
    }
};
const Rows& rows() {
    static const Rows r;
    return r;
}

const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "ggx_r4d", GGUF_PACK_VERSION,
    "the radiance-gguf pack's RDNA4 (gfx1201) rows for llama.cpp's GGUF blocks: gemm_nt_ggml, "
    "moe_gemm_ggml, logits_gemm_ggml and embed_lookup_ggml over q8_0 q4_0 q4_1 q5_0 q5_1 q2_K q3_K "
    "q4_K q5_K q6_K iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q2_0 q1_0",
    "gfx1201",
};

const std::vector<const RadOpSchema*>& plugin_schemas() {
    static const std::vector<const RadOpSchema*> v = ggx::schemas_with_transpose(rows().info, kNUpstream + 1);
    return v;
}

/* The upstream name of row i (the key of stock libr4d's chain lists). */
const char* upstream_name(int i) { return i < kNUpstream ? kUpstreamRows[i].name : ""; }

}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

/* As stock libr4d: stay loaded where KFD lists no card (rad-convert, rad-info and the host backend
 * in a container given no /dev/kfd); decline a machine with no gfx1201 card, the one target this
 * library is compiled for (stock libr4d also takes the rest of gfx12 through gfx12-generic), so no
 * row of this library is offered where its code objects do not run. */
extern "C" int rad_plugin_open(void) {
    /* 2.13.0: the topology may be listed where the device node cannot be opened (a container given
     * /sys and no /dev/kfd); nothing can launch there, so there is nothing to decline. */
    if (::access("/dev/kfd", R_OK | W_OK) != 0) return RAD_OK;
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    bool card = false, gfx1201 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2) {
            if (std::strcmp(key, "gfx_target_version") || v == 0) continue;   /* 0: a CPU node */
            card = true;
            if (v == 120001ull) gfx1201 = true;   /* major 12, minor 0, stepping 1 */
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx1201 ? RAD_E_UNSUPPORTED : RAD_OK;
}

extern "C" int rad_kernel_schema_count(void) { return (int)plugin_schemas().size(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < (int)plugin_schemas().size() ? plugin_schemas()[(size_t)i] : nullptr;
}
extern "C" int rad_kernel_count(void) { return kNRows; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < kNRows ? &rows().info[i] : nullptr;
}

/* Every row touches only its operands and scratch (none is in stock libr4d's stateful list). */
extern "C" int rad_kernel_concurrent(int i) { return i >= 0 && i < kNRows ? 1 : 0; }

/* Stock libr4d's rule for these rows (r4d_rows.cpp, rad_kernel_chain): the GGUF embedding chains
 * always; the decode GEMVs (gemm_nt, logits and grouped) only at RADIANCE_DS41_CHAIN=1, "until
 * every plugin issuing them is measured"; the tiled rows keep their barrier. The series' switch
 * RADIANCE_GGML_CHAIN=1 chains both bands: gguf_exact_qwen4 declares its GGUF ops over prefill heights as
 * well, so they resolve to the tiled rows, whose launches run the same decode kernels at decode heights (the
 * series measured decode 111.0 -> 114.3 tok/s with it on Qwen4-35B-A3B, 2.11.0, logprobs bit-identical;
 * part of that is stock's gated_quant_fp8 row, which this library does not have). Every chained form
 * ends its wait in r4d_chain_acquire, so the answer is 2, as stock's.
 * RADIANCE_R4D_CHAIN_SKIP=row,row keeps the named rows (this library's names) plain for one run. */
extern "C" int rad_kernel_chain(int i) {
    if (i < 0 || i >= kNRows) return 0;
    const char* name = rows().info[i].name;
    if (const char* skip = std::getenv("RADIANCE_R4D_CHAIN_SKIP")) {
        const size_t n = std::strlen(name);
        for (const char* p = skip; (p = std::strstr(p, name)) != nullptr; p += n)
            if ((p == skip || p[-1] == ',') && (p[n] == ',' || p[n] == '\0')) return 0;
    }
    static const bool ds41_shared = [] {
        const char* s = std::getenv("RADIANCE_DS41_CHAIN");
        return s && !std::strcmp(s, "1");
    }();
    static const bool ggml_chain = [] {
        const char* s = std::getenv("RADIANCE_GGML_CHAIN");
        return s && !std::strcmp(s, "1");
    }();
    const char* up = upstream_name(i);
    static const char* const kAlways[] = { "embed_lookup_ggml_qk256", "embed_lookup_ggml_qk32" };
    static const char* const kShared[] = {
        "gemm_nt_ggml_qk256_gemv", "gemm_nt_ggml_qk32_gemv", "logits_gemm_ggml_qk256_gemv",
        "logits_gemm_ggml_qk32_gemv", "moe_gemm_ggml_qk256_gemv", "moe_gemm_ggml_qk32_gemv",
    };
    for (const char* p : kAlways)
        if (!std::strcmp(up, p)) return 2;
    static const char* const kTiled[] = {
        "gemm_nt_ggml_qk256_tiled", "gemm_nt_ggml_qk32_tiled", "logits_gemm_ggml_qk256_tiled",
        "logits_gemm_ggml_qk32_tiled", "moe_gemm_ggml_qk256_tiled", "moe_gemm_ggml_qk32_tiled",
    };
    if (ds41_shared || ggml_chain)
        for (const char* p : kShared)
            if (!std::strcmp(up, p)) return 2;
    if (ggml_chain)
        for (const char* p : kTiled)
            if (!std::strcmp(up, p)) return 2;
    return 0;
}

extern "C" int rad_kernel_collective(int) { return 0; }
