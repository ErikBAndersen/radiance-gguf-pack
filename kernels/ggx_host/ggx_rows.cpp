/* ggx_rows.cpp -- ggx_host, the pack's host kernel library: gemm_nt_ggml, logits_gemm_ggml,
 * embed_lookup_ggml and moe_gemm_ggml for the llama.cpp block types stock cannot rebuild from their
 * planes, and q4_K and q5_1.
 *
 * The ops are stock's own (abi/rad_op_schemas.h); this library adds rows under them, constrained
 * to the types below, so stock libavx keeps every other type it serves and a file in one of these
 * types reaches these rows. Since 2.14.0 stock reads q4_K and q5_1 too; its sums run in another
 * order, so these rows keep both and their outputs stay what they were. The kernels are stock libref's ref_ggml.cpp unchanged (pack/vendor/libref);
 * what changes is the libquant they are compiled with: the series' K1 (48b1f031), whose pack_of and
 * dequant_of cover these types, so the layout hook rebuilds their native blocks from the planes
 * stock rad-convert imported and every weight value is llama.cpp's dequantize_row_<type>.
 *
 * A production library, not a reference one (no rad_plugin_reference): the engine serves with it
 * without server.debug-accept-reference-kernels. The arithmetic is the reference's (f32, index
 * order, OpenMP over output rows), so it is slow; libavx's tiled rows over the same libquant are
 * the faster successor.
 */
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_plugin.h"

#include "ref_common.h"
#include "ref_ops.h"
#include "ggx_schemas.h"

extern "C" int ref_ggml_layout(const RadParam*, int, int, const RadEncoding*, const int*,
                               const RadTensor*, int, RadLayout*);
extern "C" int ref_ggml_relayout(const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, void*, int64_t);
extern "C" int ref_ggml_unrelayout(const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);
int ref_gemm_nt_ggml(const RadArgs*, RadStream);
int ref_logits_gemm_ggml(const RadArgs*, RadStream);
int ref_embed_lookup_ggml(const RadArgs*, RadStream);
int ref_moe_gemm_ggml(const RadArgs*, RadStream);

/* unit_transpose, the pack's own op (ggx_schemas.h): the series' ref_unit_transpose (8fbdc2f5). */
static int ggx_unit_transpose(const RadArgs* a, RadStream) {
    using namespace ref;
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    const int64_t n = p_int(a, "n", 0), O = p_int(a, "outer", 0), I = p_int(a, "inner", 0);
    int64_t W = 0;
    if (!mul3_ok(n, O, I, &W)) return RAD_E_SHAPE;
    const int64_t rows = rows_of(y, W);
    if (rows <= 0 || rows_of(x, W) < rows) return RAD_E_SHAPE;
    const int64_t xs = laststride(x), ys = laststride(y);
    for (int64_t m = 0; m < rows; ++m) {
        const int64_t xb = rowoff(x, m, W), yb = rowoff(y, m, W);
        for (int64_t j = 0; j < I; ++j)
            for (int64_t i = 0; i < O; ++i)
                for (int64_t c = 0; c < n; ++c)
                    stt(y, yb + ((j * O + i) * n + c) * ys, ldt(x, xb + ((i * I + j) * n + c) * xs));
    }
    return RAD_OK;
}

/* embed_lookup_planes over packed 1- to 7-bit codes (Q5_0's i5): the series' ref_embed_lookup_planes, that
 * case of it. */
static int ggx_embed_packed(const RadArgs* a, RadStream) {
    using namespace ref;
    if (a->n_t < 5 || !rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 2) || !rad_arg_in(a, 4))
        return RAD_E_INVAL;
    const RadTensor &tok = a->t[0], &cd = a->t[1], &sc = a->t[2], &x = a->t[4];
    const int64_t E = p_int(a, "n_embd", 0), V = p_int(a, "n_vocab", 0), G = p_int(a, "group", 0);
    const int64_t voff = p_int(a, "vocab_offset", 0);
    const float mult = p_f32(a, "mult", 1.0f);
    if (E <= 0 || V <= 0 || G <= 0 || E % G || voff < 0 || cd.rank != 2 || cd.shape[0] < V ||
        cd.shape[1] != E || sc.rank != 2 || sc.shape[0] < V || sc.shape[1] != E / G)
        return RAD_E_SHAPE;
    int sgn = 0;
    const int bits = rad_dtype_packed_int(cd.dtype, &sgn);
    if (bits < 1 || bits > 7 || a->t[3].data) return RAD_E_DTYPE;
    const int64_t rb = rad_dtype_bytes(cd.dtype, E), M = numel(&x) / E;
    if (rb <= 0 || M <= 0 || numel(&tok) < M) return RAD_E_SHAPE;
    for (int64_t m = 0; voff == 0 && m < M; ++m)
        if (ld_int(tok.dtype, tok.data, offlin(&tok, m)) >= V) return RAD_E_INVAL;
    REF_PAR_FOR(M * E)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t id = ld_int(tok.dtype, tok.data, offlin(&tok, m)) - voff;
        const int64_t xb = rowoff(&x, m, E), xs = laststride(&x);
        const bool in = id >= 0 && id < V;
        const uint8_t* row = in ? (const uint8_t*)cd.data + id * rb : nullptr;
        const int64_t sb = in ? rowoff(&sc, id, E / G) : 0, ss = laststride(&sc);
        for (int64_t i = 0; i < E; ++i) {
            float v = 0.0f;
            if (in) {
                const int u = (int)rad_load_bits(row, bits, i), h = 1 << (bits - 1);
                v = (float)(sgn ? (u ^ h) - h : u) * ldt(&sc, sb + (i / G) * ss) * mult;
            }
            stt(&x, xb + i * xs, v);
        }
    }
    return RAD_OK;
}

namespace {

/* The types K1's libquant packs and stock's does not (stock 2.14.0: q8_0 q4_K q5_K q6_K q5_1 iq4_nl
 * iq2_xxs iq3_xxs iq1_s), and q4_K and q5_1 (above). */
#define GGX_TYPES "q4_0 q4_1 q5_0 q5_1 q4_K q2_K q3_K iq4_xs iq2_xs iq2_s iq3_s iq1_m q2_0 q1_0"

const RadConstraint cTypes[] = { RAD_CIN("type", GGX_TYPES) };
const RadConstraint cPacked[] = { { "vocab_offset", RAD_C_EQ, 0, nullptr } };

#define GGX_ROW(nm, opname, fam, what, fn)                                                       \
    { nm, opname, fam, what, "any shape the op allows", "bf16 f16 f32 activations; u8 blocks",  \
      RAD_DOMAIN_HOST, 0, cTypes, 1, nullptr, 0, nullptr, nullptr, nullptr, fn, nullptr,         \
      ref_ggml_layout, ref_ggml_relayout, nullptr, ref_ggml_unrelayout, nullptr, 0 }

const RadKernelInfo kKernels[] = {
    GGX_ROW("ggx_gemm_nt_ggml", "gemm_nt_ggml", "gemm",
            "llama.cpp native-block linear (K1 types)", ref_gemm_nt_ggml),
    GGX_ROW("ggx_logits_gemm_ggml", "logits_gemm_ggml", "vocab",
            "lm_head over llama.cpp native blocks (K1 types)", ref_logits_gemm_ggml),
    GGX_ROW("ggx_embed_lookup_ggml", "embed_lookup_ggml", "vocab",
            "embedding gather from llama.cpp native blocks (K1 types)", ref_embed_lookup_ggml),
    GGX_ROW("ggx_moe_gemm_ggml", "moe_gemm_ggml", "moe",
            "grouped GEMM over llama.cpp native-block experts (K1 types)", ref_moe_gemm_ggml),
    { "ggx_embed_lookup_packed", "embed_lookup_planes", "vocab",
      "embedding gather from a table of packed 1- to 7-bit codes and a scale a group",
      "any shape the op allows", "i1..i7 u1..u7 codes; bf16 f16 f32", RAD_DOMAIN_HOST, 0, cPacked, 1,
      nullptr, 0, nullptr, nullptr, nullptr, ggx_embed_packed, nullptr, nullptr, nullptr,
      ggx::embed_packed_shape, nullptr, nullptr, 0 },
    { "ggx_unit_transpose", "unit_transpose", "elem",
      "y[m, j, i, :] = x[m, i, j, :] over each row's [outer, inner] grid of n-wide units",
      "any shape the op allows", "bf16 f16 f32", RAD_DOMAIN_HOST, 0, nullptr, 0, nullptr, 0, nullptr,
      nullptr, nullptr, ggx_unit_transpose, nullptr, nullptr, nullptr, ggx::unit_transpose_shape, nullptr,
      nullptr, 0 },
};

const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "ggx_host", GGUF_PACK_VERSION,
    "the radiance-gguf pack's host rows for llama.cpp block types (" GGX_TYPES ")",
    "host"
};

const std::vector<const RadOpSchema*>& plugin_schemas() {
    static const std::vector<const RadOpSchema*> v =
        ggx::schemas_with_transpose(kKernels, (int)(sizeof(kKernels) / sizeof(kKernels[0])) - 1);
    return v;
}

}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_kernel_schema_count(void) { return (int)plugin_schemas().size(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < (int)plugin_schemas().size() ? plugin_schemas()[(size_t)i] : nullptr;
}
extern "C" int rad_kernel_count(void) { return (int)(sizeof(kKernels) / sizeof(kKernels[0])); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? &kKernels[i] : nullptr;
}
