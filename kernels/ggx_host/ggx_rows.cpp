/* ggx_rows.cpp -- ggx_host, the pack's host kernel library: gemm_nt_ggml, logits_gemm_ggml,
 * embed_lookup_ggml and moe_gemm_ggml for the llama.cpp block types stock 2.12.1 cannot rebuild from
 * their planes.
 *
 * The ops are stock's own (abi/rad_op_schemas.h); this library adds rows under them, constrained
 * to the types below, so stock libavx keeps every type it serves and a file in one of these types
 * reaches these rows. The kernels are stock libref's ref_ggml.cpp unchanged (pack/vendor/libref);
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

#include "ref_ops.h"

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

namespace {

/* The types K1's libquant packs and stock's does not (stock: q8_0 q5_K q6_K iq4_nl iq2_xxs
 * iq3_xxs iq1_s). */
#define GGX_TYPES "q4_0 q4_1 q5_0 q5_1 q4_K q2_K q3_K iq4_xs iq2_xs iq2_s iq3_s iq1_m q2_0 q1_0"

const RadConstraint cTypes[] = { RAD_CIN("type", GGX_TYPES) };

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
};

const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "ggx_host", GGUF_PACK_VERSION,
    "the radiance-gguf pack's host rows for llama.cpp block types stock 2.12.1 does not rebuild "
    "(" GGX_TYPES ")",
    "host"
};

const RadKernelSchemaSubset& plugin_schemas() {
    static const RadKernelSchemaSubset sub =
        rad_build_kernel_schema_subset(kKernels, (int)(sizeof(kKernels) / sizeof(kKernels[0])));
    return sub;
}

}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_kernel_schema_count(void) { return plugin_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const RadKernelSchemaSubset& sub = plugin_schemas();
    return i >= 0 && i < sub.count ? sub.items[i] : nullptr;
}
extern "C" int rad_kernel_count(void) { return (int)(sizeof(kKernels) / sizeof(kKernels[0])); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? &kKernels[i] : nullptr;
}
