/* gguf_exact -- a llama.cpp GGUF of a dense llama or qwen3 model, served from its blocks as stored,
 * by an architecture plugin built OUT OF TREE against an unmodified Radiance 2.13.0 install.
 *
 * ============================== WHY THIS FILE EXISTS ==============================
 *
 * The trial of the plugin packaging (GGUF-DESIGN.md, appendix C): can the "exact lane" ship as a
 * plugin directory mounted beside the stock image, as keptn42/radiance-ktq ships KTQ? This is the
 * smallest piece of it: the in-tree arch/qwen3 of our series (up210-gguf-convert 36710aae, plus
 * the llama build the up2101-gguf-llama branch adds) rewritten so that it needs nothing the stock
 * 2.13.0 core and ABI do not already provide. It compiles against the installed headers alone
 * (pack/CMakeLists.txt), with libquant's GGUF block definitions compiled in (pack/vendor/libquant,
 * as rad_add_arch_ggml_plugin does in tree), and is loaded by the stock engine and rad-convert
 * through $RADIANCE_HOME.
 *
 * ============================== WHAT IT SERVES ==============================
 *
 * A llama.cpp GGUF of architecture `qwen3` (dense Qwen3) or `llama` (LlamaForCausalLM and its
 * derivatives: SmolLM2, Llama 3.x, Mistral 7B), in llama.cpp's tensor names. The graph is
 * llama.cpp's src/models/qwen3.cpp and src/models/llama.cpp:
 *
 *   x = token_embd[ids]
 *   each layer   h = rmsnorm(x) * attn_norm;   q | k | v = h . attn_q | attn_k | attn_v
 *                qwen3: q = rope(rmsnorm_head(q) * attn_q_norm), k likewise (NeoX pairs)
 *                llama: q = rope(q), k = rope(k), adjacent pairs (llama.cpp's LLAMA_ROPE_TYPE_NORM:
 *                       its converter permutes q's and k's rows for it, so the rows are read as
 *                       stored with AttnQ's mode "gptj"), with Llama 3's frequency scaling where
 *                       the file has rope_freqs.weight (below)
 *                x += attention(q, k, v) . attn_output
 *                h = rmsnorm(x) * ffn_norm;   x += (silu(h . ffn_gate) * (h . ffn_up)) . ffn_down
 *   logits = (rmsnorm(x) * output_norm) . output        (token_embd where the file has none)
 *
 * ============================== HOW IT IS SELECTED ==============================
 *
 * The container is stamped at conversion with its own quantisation descriptor, as radiance-ktq
 * stamps its containers:
 *
 *   rad-convert model.gguf --set quantization_config.quant_method=gguf_exact -o model.rad
 *
 * and this plugin claims ("llama", "gguf_exact") and ("qwen3", "gguf_exact") only. So no stock
 * plugin is shadowed, a stock claim never meets this one (stock llama_fp8 keeps ("llama", "") and
 * ("llama", "fp8_e4m3"); stock qwen4exp_fp8 keeps its "gguf_ftype_15"), and a container converted
 * without the stamp is refused by the stock engine by name ("no architecture plugin claims ...").
 *
 * ============================== WHAT THE IN-TREE VERSION GOT FROM THE CORE ==============================
 *
 * Our in-tree plugin relies on core changes stock 2.13.0 does not have. Each is replaced here:
 *
 *   - gguf_source, tie_word_embeddings, gguf_fused_qkv (the series' meta_from_gguf qwen3 / llama
 *     cases, C4 and the llama reader): the stock reader passes every non-tokenizer GGUF key
 *     through to the plugin, so general.architecture says the source is a GGUF; whether the file
 *     has output.weight, attn_qkv, biases or rope_freqs is asked through probe name maps
 *     (rad_weight_encoding answers RAD_E_NOTFOUND for a tensor the file lacks), as stock inkling2
 *     probes its checkpoint prefix.
 *   - The reader's refusals (keys and values of two widths, a partial rotary, biases) are made
 *     here, by name, before anything is declared.
 *   - Llama 3's rope_freqs.weight (the series' llama reader, 1ecb53ae, turned it into rope_scaling
 *     llama3 keys): a plugin cannot read a tensor's values at declare, so the pack's converter
 *     (tools/gguf-exact-convert.py) recovers the four parameters from the tensor, checks every
 *     entry recomputes from them within 1e-5, and passes them to stock rad-convert as --set
 *     rope_scaling.*. This plugin serves them (yarn_from's llama3_ok, vendored from 96c45390) and
 *     refuses a file with rope_freqs.weight and no such keys, or keys and no tensor.
 *   - rad_decl_dtype_wanted (K5, an ABI function stock does not export; dlopen with RTLD_NOW would
 *     fail on it): an F16 or F32 token table is refused naming the recipe rule that stores it
 *     (`cast dtype=bf16`), which is what the series' auto-cast would have written.
 *   - The file-type fallback in startup.cpp (K5): not needed, the descriptor is our own.
 *   - The converter's report of unread GGUF keys (C5): this plugin reports, once, the keys of the
 *     file it does not account for (the owner's rule: nothing ignored silently).
 *
 * ============================== WHICH BLOCK TYPES ==============================
 *
 * A linear in a GGUF block type is stock LinearQ's ggml branch (gemm_nt_ggml over the bf16
 * activation); the token table and the head in one are read by embed_lookup_ggml and
 * logits_gemm_ggml. Stock rad-convert imports a GGUF tensor as its planes without a recipe for
 * Q8_0, Q4_K, Q6_K, IQ2_XXS and Q5_1 (core/format/checkpoint.cpp, ggml_plane_encoding); this
 * plugin compiles in the series' K1 libquant (pack/vendor/libquant), whose pack_of rebuilds those
 * and K1's other types from their planes, so ggml_type_of names them all. What a file needs, then:
 * every linear and vocabulary edge in a block type (or bf16), norms f32. llama.cpp's Q8_0, Q6_K
 * and Q4_K_M files of models whose widths are multiples of 256 need nothing more. A type stock
 * rad-convert imports only through a recipe rule (q5_0, q5_K, q4_0, q3_K, iq4_xs, ...) gets its
 * planes from the pack's importer quantiser, the rule `* ggx src=FILE.gguf`
 * (quant/ggx_import, which tools/gguf-exact-convert.py adds): the file's blocks unpacked into
 * K1's planes, nothing quantised. Without that rule such a tensor is refused at declare, naming
 * the tensor and the rule, never read as something else. The importer finds a weight's tensors by
 * the names this plugin declares; quant/ggx_import/ggx_names.h states them and must follow any
 * change to the names here (the probes' `probe.<tag>`, the fused and part names of rad_linear.h).
 *
 * A fused projection whose parts share a block type is read as one weight (the stock core joins
 * only those). A Q4_K_M-style mix of types inside q|k|v or gate|up (attn_v at q6_K beside q4_K q
 * and k) is read part by part, `<base>.part<i>.weight`, each by a gemm_nt_ggml of its own into its
 * columns of the output: the series' K7 (926954e6) in LinearQ, vendored in
 * pack/vendor/radiance/arch/rad_linear.h.
 *
 * On a card, the pack's device library ggx_r4d (pack/kernels/ggx_r4d: the series' libr4d GGUF
 * block rows, K1 + K2) reads every type above and the rest of K1's; on the host, stock libavx and
 * libref read stock's types and the pack's ggx_host K1's.
 *
 * Not served: an embedding or reranking GGUF (pooling_type), MoE files, speculation.
 */
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include <arch/rad_arch.h>
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_mlp_q.h>

#ifndef RAD_ARCH_HAVE_GGML
#error "gguf_exact needs libquant's GGUF block definitions compiled in (pack/CMakeLists.txt)"
#endif

namespace gguf_exact {

using namespace rad::arch;

/* The descriptor the container is stamped with at conversion. */
static const char* const kQuant = "gguf_exact";

struct Layer {
    AttnQ attn;
    MlpQ  mlp;
};

struct Model {
    Names   nm{""};
    Geom    g{};
    bool    llama = false;     /* arch_id "llama": no head norms, adjacent-pair rotary */
    int64_t n_rot = 0;
    bool    from_file = false; /* declared against the GGUF (rad-convert), not a container */
    bool    tied = false;
    bool    fused_qkv = false;

    rad_kvgroup kv_full = 0;

    rad_buf b_x = 0, b_hout = 0, b_logits = 0;
    rad_buf b_qkv = 0, b_q = 0, b_k = 0, b_gate_up = 0;
    ActQ    a_h{}, a_attn{}, a_ffn{};

    rad_weight w_tok = 0, w_out_norm = 0, w_lm_head = 0;
    /* The GGUF block type the token table and the head are stored in, read by embed_lookup_ggml
     * and logits_gemm_ggml; null for a bf16 one. */
    const char* tok_ggml = nullptr;
    const char* head_ggml = nullptr;
    rad_op op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_gather = 0, op_logits = 0;

    std::vector<Layer> layers;
};

static Model g_model[MAX_SLOTS];

/* llama.cpp's name of the GGUF block type whose planes `e` is exactly, for ANY type libquant has
 * planes for (not only the ones a stock kernel can rebuild), so a refusal can name it. */
static const char* ggml_any_type_of(const RadEncoding& e) {
    for (uint32_t t = 0; t < 64; ++t) {
        const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(t);
        if (!k) continue;
        const RadEncoding want = lq::ggml::encoding_of(k->type);
        if (rad_enc_equal(&e, &want)) return k->name;
    }
    return nullptr;
}

/* What a stored weight is, in words, for a message. */
static std::string enc_words(const RadEncoding& e) {
    if (const char* t = ggml_any_type_of(e)) return std::string("GGUF ") + t;
    char buf[256];
    rad_enc_format(&e, buf, sizeof buf);
    return buf;
}

/* Probe a checkpoint tensor through a name map entry of its own (stock inkling2 does the same).
 * RAD_OK with its encoding when the engine has a stored form for it; RAD_E_NOTFOUND when the file
 * does not hold it; any other status when the file holds it but rad-convert cannot plan it (a GGUF
 * type stock imports only through a recipe rule, converted without the pack's `ggx` rule:
 * rad-convert's plan names the type). */
static int probe_tensor(RadBuilder* b, Names& nm, const char* tag, const char* ckpt,
                        RadEncoding* e) {
    const int mst = map_copy(b, nm.f("probe.%s", tag), ckpt);
    if (mst != RAD_OK) return mst;
    RadEncoding tmp{};
    return rad_weight_encoding(b, nm.f("probe.%s", tag), e ? e : &tmp, nullptr, nullptr);
}

/* Whether the file holds the tensor at all, whatever its stored form. */
static bool file_has(RadBuilder* b, Names& nm, const char* tag, const char* ckpt) {
    return probe_tensor(b, nm, tag, ckpt, nullptr) != RAD_E_NOTFOUND;
}

/* The keys of the file this plugin accounts for: read by the stock GGUF reader into the geometry
 * (core/format/checkpoint.cpp, meta_from_gguf), or checked here. Anything else under the
 * architecture's prefix is reported once, as is general.sampling.*, which the stock reader does
 * not carry into the engine's sampler defaults. */
static bool key_accounted(const std::string& arch, const char* key) {
    static const char* const kArchKeys[] = {
        "block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
        "attention.key_length", "attention.value_length", "feed_forward_length",
        "context_length", "attention.layer_norm_rms_epsilon", "rope.freq_base",
        "rope.dimension_count", "vocab_size", "rope.scaling.type", "rope.scaling.factor",
        "rope.scale_linear", "rope.scaling.original_context_length",
        "rope.scaling.attn_factor", "rope.scaling.yarn_attn_factor",
        "rope.scaling.yarn_log_multiplier", "rope.scaling.yarn_ext_factor",
        "rope.scaling.yarn_beta_fast", "rope.scaling.yarn_beta_slow", "expert_count",
        "expert_used_count", "expert_shared_count", "pooling_type",
    };
    /* The engine's own geometry keys, which rad-convert writes beside the file's, and the keys
     * the engine reads itself (the descriptor, rad-convert's own, a --set generation.*). */
    static const char* const kEngineKeys[] = {
        "n_layers", "n_embd", "n_head", "n_head_kv", "head_dim", "n_ff", "n_vocab",
        "n_ctx_train", "n_expert", "n_expert_used", "n_expert_shared", "rms_eps", "rope_theta",
    };
    for (const char* k : kEngineKeys)
        if (!std::strcmp(key, k)) return true;
    /* rope_scaling.*: the stock reader's copy of <arch>.rope.scaling.*, which yarn_from reads. */
    for (const char* p : { "quantization_config.", "radiance.", "generation.", "rope_scaling." })
        if (!std::strncmp(key, p, std::strlen(p))) return true;
    const std::string pre = arch + ".";
    if (std::strncmp(key, pre.c_str(), pre.size()) != 0) return false;   /* nobody's: reported */
    for (const char* k : kArchKeys)
        if (!std::strcmp(key + pre.size(), k)) return true;
    return false;
}

static void report_unread(const RadModelMeta* meta, const std::string& arch, int rank) {
    if (rank != 0) return;
    std::string arch_left, sampling;
    int descriptive = 0, provenance = 0;
    for (int i = 0; i < meta->n_kv; ++i) {
        const char* k = meta->kv_key[i];
        if (!k) continue;
        if (!std::strncmp(k, "quantize.", 9)) {
            ++provenance;   /* llama-quantize's imatrix file, dataset and counts */
        } else if (!std::strncmp(k, "general.sampling.", 17)) {
            sampling += (sampling.empty() ? "" : ", ") + std::string(k + 8) + "=" +
                        (meta->kv_val[i] ? meta->kv_val[i] : "");
        } else if (!std::strncmp(k, "general.", 8)) {
            /* general.architecture, general.file_type and general.name are read; the rest
             * (name, size_label, license, base_model.*, ...) describe the release. */
            if (std::strcmp(k, "general.architecture") && std::strcmp(k, "general.file_type") &&
                std::strcmp(k, "general.name"))
                ++descriptive;
        } else if (!key_accounted(arch, k)) {
            arch_left += (arch_left.empty() ? "" : ", ") + std::string(k);
        }
    }
    if (!arch_left.empty())
        fprintf(stderr, "radiance: gguf_exact: keys of the file this plugin does not read: %s\n",
                arch_left.c_str());
    if (!sampling.empty())
        fprintf(stderr, "radiance: gguf_exact: the file's sampling defaults are not applied by "
                        "stock 2.13.0 (%s); state them at conversion as --set "
                        "generation.temperature=... etc. to have them served\n",
                sampling.c_str());
    if (descriptive)
        fprintf(stderr, "radiance: gguf_exact: %d descriptive general.* keys (release name, "
                        "license, base model ...) are carried in the container and not read\n",
                descriptive);
    if (provenance)
        fprintf(stderr, "radiance: gguf_exact: %d quantize.* keys (llama-quantize's importance "
                        "matrix: file, dataset, counts) are carried in the container and not "
                        "read\n", provenance);
}

/* The selection key is our descriptor; a container routed here another way (`--arch`) is checked
 * anyway, so a plugin handed the wrong one says which half disagrees. */
static int check_format(const RadModelMeta* meta, std::string* arch) {
    const char* q = meta->quant ? meta->quant : "";
    const char* src = rad_meta_gets(meta, "general.architecture", nullptr);
    *arch = meta->arch_id ? meta->arch_id : "";
    if (std::strcmp(q, kQuant) != 0 || !src) {
        fprintf(stderr, "radiance: gguf_exact serves a llama.cpp GGUF converted with --set "
                        "quantization_config.quant_method=%s; this checkpoint declares "
                        "quantisation '%s'%s\n",
                kQuant, q, src ? "" : " and is not a GGUF (no general.architecture)");
        return RAD_E_UNSUPPORTED;
    }
    if (*arch != src) {
        fprintf(stderr, "radiance: gguf_exact: the container's architecture is '%s' and the GGUF "
                        "it came from states general.architecture '%s'\n", arch->c_str(), src);
        return RAD_E_UNSUPPORTED;
    }
    if (*arch != "llama" && *arch != "qwen3") {
        fprintf(stderr, "radiance: gguf_exact serves llama and qwen3 GGUFs, not '%s'\n",
                arch->c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (meta->n_expert > 0) {
        fprintf(stderr, "radiance: gguf_exact: this %s GGUF declares %lld experts; the plugin has "
                        "no routed feed-forward\n", arch->c_str(), (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }
    const std::string pool = *arch + ".pooling_type";
    if (const char* p = rad_meta_gets(meta, pool.c_str(), nullptr)) {
        fprintf(stderr, "radiance: gguf_exact: this GGUF states %s %s, an embedding or reranking "
                        "model; this plugin generates text\n", pool.c_str(), p);
        return RAD_E_UNSUPPORTED;
    }
    /* What the series' reader refused, refused here from the same keys. */
    const int64_t hd = meta->head_dim;
    const int64_t vl = rad_meta_geti(meta, (*arch + ".attention.value_length").c_str(), hd);
    const int64_t rot = rad_meta_geti(meta, (*arch + ".rope.dimension_count").c_str(), hd);
    if (vl != hd || rot != hd) {
        fprintf(stderr, "radiance: gguf_exact: key_length %lld, value_length %lld and "
                        "rope.dimension_count %lld are not one width; llama.cpp's graph rotates "
                        "the whole head and this plugin reads keys and values of one width\n",
                (long long)hd, (long long)vl, (long long)rot);
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* A linear's stored form, checked before LinearQ declares it: a block type a stock kernel reads,
 * or bf16. Anything else is refused here, naming the tensor and what would serve it. */
static int check_linear(RadBuilder* b, Names& nm, bool from_file, const char* tag,
                        const char* ckpt, const char** type_out) {
    RadEncoding e{};
    /* Against the GGUF, the checkpoint tensor through a probe map; against a container this
     * plugin wrote, the container's entry, whose name is `ckpt` here (the logical name). */
    const int pst = from_file ? probe_tensor(b, nm, tag, ckpt, &e)
                              : rad_weight_encoding(b, ckpt, &e, nullptr, nullptr);
    if (pst == RAD_E_NOTFOUND) {
        fprintf(stderr, "radiance: gguf_exact: the %s has no %s\n",
                from_file ? "file" : "container", ckpt);
        return RAD_E_NOTFOUND;
    }
    /* Held but not plannable: a GGUF type stock rad-convert imports only through a recipe rule.
     * No planes with RAD_OK is the same answer from a builder that could not say. */
    if (pst != RAD_OK || e.n_planes == 0) {
        fprintf(stderr, "radiance: gguf_exact: the %s has %s, but rad-convert has no stored form "
                        "for it (%s): a GGUF block type stock 2.13.0 imports only through a recipe "
                        "rule. The pack's importer writes its blocks as they are: convert with "
                        "--quant '*=ggx:src=FILE.gguf' (tools/gguf-exact-convert.py adds it); "
                        "rad-convert's plan below names the type\n",
                from_file ? "file" : "container", ckpt,
                rad_strerror(pst != RAD_OK ? pst : RAD_E_UNSUPPORTED));
        return pst != RAD_OK ? pst : RAD_E_UNSUPPORTED;
    }
    *type_out = ggml_type_of(e);
    if (*type_out) return RAD_OK;
    if (rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16) {
        *type_out = "bf16";
        return RAD_OK;
    }
    const char* any = ggml_any_type_of(e);
    if (any)
        fprintf(stderr, "radiance: gguf_exact: %s is GGUF %s, which this plugin's libquant "
                        "cannot rebuild from its planes (no pack function for the type)\n",
                ckpt, any);
    else
        fprintf(stderr, "radiance: gguf_exact: %s is stored as %s, neither llama.cpp's blocks as "
                        "the file holds them nor bf16; an exact container keeps every linear as "
                        "the file's blocks (for a GGUF type stock rad-convert imports only "
                        "through a recipe rule, that rule is the pack's importer: --quant "
                        "'*=ggx:src=FILE.gguf')\n",
                ckpt, enc_words(e).c_str());
    return RAD_E_DTYPE;
}

/* A vocabulary edge's stored form: its GGUF block type in `*ggml` (null for bf16), and the weight
 * declared at its codes' dtype, row-sharded with the vocabulary. A block's values run along
 * n_embd, so a row is whole blocks and the vocabulary's row split is unchanged. */
static rad_weight decl_vocab_edge(RadBuilder* b, const Geom& g, const char* name,
                                  const char** ggml) {
    RadEncoding e{};
    int64_t blk = 0;
    const bool known = weight_enc(b, name, &e);
    *ggml = known ? ggml_type_of(e, &blk) : nullptr;
    if (!*ggml && known &&
        !(rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16)) {
        /* The series named the dtype it wanted (rad_decl_dtype_wanted) and its rad-convert added
         * the cast; stock has neither, so the recipe rule is named instead. */
        const char* any = ggml_any_type_of(e);
        if (rad_enc_is(&e, "plain") && e.n_planes == 1 &&
            (e.plane[0].dtype == RAD_F16 || e.plane[0].dtype == RAD_F32))
            fprintf(stderr, "radiance: gguf_exact: %s is %s; a vocabulary edge is read as "
                            "llama.cpp's blocks or bf16: convert with the recipe rule "
                            "'%s  cast dtype=bf16' (this one table is then not the file's "
                            "bytes)\n", name, rad_dtype_name(e.plane[0].dtype), name);
        else
            fprintf(stderr, "radiance: gguf_exact: %s is %s, which no kernel of stock 2.13.0 "
                            "or of this pack reads as a vocabulary edge%s\n", name,
                    enc_words(e).c_str(),
                    any ? " (a GGUF type without a pack function in the pack's libquant)" : "");
        return 0;
    }
    if (*ggml && g.n_embd % blk) {
        fprintf(stderr, "radiance: gguf_exact: %s is GGUF %s, whose blocks do not divide n_embd "
                        "%lld\n", name, *ggml, (long long)g.n_embd);
        return 0;
    }
    return decl_w(b, name, *ggml ? ggml_codes_dtype(e) : (uint32_t)RAD_BF16,
                  {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    std::string arch;
    RAD_ARCH_TRY(check_format(meta, &arch));
    m.llama = arch == "llama";
    /* "bf16" is the activation dtype: everything but the block GEMMs' weights runs at it. */
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

    Geom&  g  = m.g;
    Names& nm = m.nm;
    report_unread(meta, arch, g.rank);

    /* ---- what the file holds, asked through probe name maps (no core marker needed). Only
     * rad-convert (or a GGUF served as it stands) answers them: a container holds the declared
     * weights alone, so a probe there is not found whatever the GGUF held. token_embd.weight is
     * in every llama/qwen3 GGUF, so its probe tells the two apart. A container this plugin wrote
     * passed the refusals below at its conversion; its weights are checked by their own names. */
    m.from_file = probe_tensor(b, nm, "token_embd", "token_embd.weight", nullptr) != RAD_E_NOTFOUND;
    if (m.from_file) {
        /* A tied head only when the file has no output.weight: one it holds in a form
         * rad-convert cannot plan is refused by name by decl_vocab_edge, never read as tied. */
        m.tied = !file_has(b, nm, "output", "output.weight");
        m.fused_qkv = file_has(b, nm, "blk.0.attn_qkv", "blk.0.attn_qkv.weight");
        for (const char* t : { "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias",
                               "ffn_gate.bias", "ffn_up.bias", "ffn_down.bias",
                               "attn_qkv.bias" }) {
            const std::string n = std::string("blk.0.") + t;
            if (file_has(b, nm, n.c_str(), n.c_str())) {
                fprintf(stderr, "radiance: gguf_exact: the file has %s; llama.cpp adds it and "
                                "this plugin reads no bias, so it is refused rather than served "
                                "without\n", n.c_str());
                return RAD_E_UNSUPPORTED;
            }
        }
        /* Llama 3's frequency scaling: the file holds it as rope_freqs.weight, whose values a
         * plugin cannot read at declare; tools/gguf-exact-convert.py recovers the four llama3
         * parameters from it, checks them entry for entry and states them with --set
         * rope_scaling.*. Served only with both, so a file is never served unscaled and keys
         * never scale a file that has no tensor. */
        const bool freqs = file_has(b, nm, "rope_freqs", "rope_freqs.weight");
        const char* rt = rad_meta_gets(meta, "rope_scaling.rope_type", nullptr);
        if (!rt) rt = rad_meta_gets(meta, "rope_scaling.type", nullptr);
        const bool l3 = rt && !std::strcmp(rt, "llama3");
        if (freqs && !(m.llama && l3)) {
            fprintf(stderr, "radiance: gguf_exact: the file stores Llama 3's frequency scaling "
                            "as rope_freqs.weight and the conversion states no rope_scaling "
                            "llama3; convert with the pack's tools/gguf-exact-convert.py, which "
                            "recovers the four parameters from the tensor and passes them as "
                            "--set rope_scaling.*, so the file is not served unscaled\n");
            return RAD_E_UNSUPPORTED;
        }
        if (l3 && !freqs) {
            fprintf(stderr, "radiance: gguf_exact: the conversion states rope_scaling llama3 and "
                            "the file has no rope_freqs.weight, which llama.cpp would read; the "
                            "file is not served with a scaling llama.cpp does not apply\n");
            return RAD_E_UNSUPPORTED;
        }
        if (m.llama && file_has(b, nm, "blk.0.attn_q_norm", "blk.0.attn_q_norm.weight")) {
            fprintf(stderr, "radiance: gguf_exact: a llama file with per-head q/k norms "
                            "(blk.0.attn_q_norm.weight) is not llama.cpp's llama graph\n");
            return RAD_E_UNSUPPORTED;
        }
    }

    /* The whole head rotates (check_format refuses a narrower rope.dimension_count): NeoX-style
     * for qwen3, adjacent pairs for llama, with YaRN where the file names it. */
    m.n_rot = g.head_dim;
    if (m.n_rot <= 0 || (m.n_rot & 1)) {
        fprintf(stderr, "radiance: gguf_exact: head_dim %lld is not an even rotary width\n",
                (long long)g.head_dim);
        return RAD_E_INVAL;
    }
    /* llama3 only for llama (yarn_from's llama3_ok, vendored from the series' 96c45390): a
     * container keeps the rope_scaling keys its conversion stated. */
    RAD_ARCH_TRY(yarn_from(g, meta, "", m.n_rot, /*llama3_ok=*/m.llama));

    /* ---- the KV cache. One group: every layer is full attention. */
    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    fd.n_head_kv = g.n_head_kv;
    fd.head_dim  = g.head_dim;
    m.kv_full = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);
    if (!m.kv_full) return RAD_E_INVAL;
    g.kv_dtype = rad_dtype_name(fd.dtype);

    /* ---- activations: bf16 planes only (no code pair is read by any linear). */
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
    m.b_x       = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.a_h.x     = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_qkv     = decl_b(b, nm.f("attn_qkv"), g.act_dtype, {g.max_tok, q_dim + 2 * kv_dim});
    m.b_q       = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, q_dim});
    m.b_k       = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, kv_dim});
    m.a_attn.x  = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, q_dim});
    m.b_gate_up = decl_b(b, nm.f("gate_up"),  g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.a_ffn.x   = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});
    m.b_hout    = decl_b(b, nm.f("h_out"),    g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.b_logits  = decl_b(b, nm.f("logits"),   RAD_F32,     {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the vocabulary edges. A tied head reads the token table. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("token_embd.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("output_norm.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"),
                          nm.ckpt(m.tied ? "token_embd.weight" : "output.weight")));
    m.w_tok = decl_vocab_edge(b, g, nm.f("token_embd.weight"), &m.tok_ggml);
    m.w_lm_head = decl_vocab_edge(b, g, nm.f("output.weight"), &m.head_ggml);
    if (!m.w_tok || !m.w_lm_head) return RAD_E_DTYPE;
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());

    m.op_embed = m.tok_ggml
        ? rw(b, RAD_OP(b, "embed_lookup_ggml",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                            RAD_INT("n_vocab", g.n_vocab), RAD_STR("type", m.tok_ggml),
                            RAD_STR("dtype", g.dtype), RAD_INT("vocab_offset", g.vocab_off)),
                 RAD_WEIGHTS(m.w_tok)),
             {}, {m.b_x})
        : rw(b, RAD_OP(b, "embed_lookup",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                            RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                            RAD_INT("vocab_offset", g.vocab_off)),
                 RAD_WEIGHTS(m.w_tok)),
             {}, {m.b_x});
    /* Always exact: each token's embedding comes from one rank and the others contribute zero. */
    if (g.world > 1) m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);

    AttnQ::Wire aw{};
    aw.x = m.b_x; aw.h = m.a_h; aw.qkv = m.b_qkv; aw.q = m.b_q; aw.k = m.b_k; aw.attn = m.a_attn;
    MlpQ::Wire mw{};
    mw.x = m.b_x; mw.h = m.a_h; mw.gate_up = m.b_gate_up; mw.ffn = m.a_ffn;

    int64_t n_ggml = 0, n_bf16 = 0, n_mixed = 0;
    std::set<std::string> types;
    m.layers.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        const long long ll = (long long)l;

        /* Every linear of the layer, checked before it is declared: a type a stock kernel reads,
         * and one type across the parts read as one projection (q|k|v, gate|up). */
        struct Part { const char* tag; const char* t; };
        std::vector<Part> qkv, gu;
        const char* o_t = nullptr;
        const char* d_t = nullptr;
        if (!m.from_file) {
            /* A container holds q|k|v and gate|up as the one weight each that was declared, or,
             * where the file's parts differ in type, as <base>.part<i>.weight (LinearQ's parts). */
            const char* t = nullptr;
            for (const char* base : { "attn_qkv", "ffn_gate_up" }) {
                std::vector<Part>& grp = !std::strcmp(base, "attn_qkv") ? qkv : gu;
                const std::string whole = nm.f("blk.%lld.%s.weight", ll, base);
                RadEncoding e{};
                if (rad_weight_encoding(b, whole.c_str(), &e, nullptr, nullptr) != RAD_E_NOTFOUND) {
                    RAD_ARCH_TRY(check_linear(b, nm, false, nullptr, whole.c_str(), &t));
                    grp.push_back({ base, t });
                    continue;
                }
                for (int i = 0; i < 8; ++i) {
                    const std::string pn = nm.f("blk.%lld.%s.part%d.weight", ll, base, i);
                    if (i > 0 &&
                        rad_weight_encoding(b, pn.c_str(), &e, nullptr, nullptr) == RAD_E_NOTFOUND)
                        break;
                    RAD_ARCH_TRY(check_linear(b, nm, false, nullptr, pn.c_str(), &t));
                    grp.push_back({ base, t });
                }
            }
            RAD_ARCH_TRY(check_linear(b, nm, false, nullptr,
                                      nm.f("blk.%lld.attn_output.weight", ll), &o_t));
            RAD_ARCH_TRY(check_linear(b, nm, false, nullptr,
                                      nm.f("blk.%lld.ffn_down.weight", ll), &d_t));
        } else {
            if (m.fused_qkv) {
                const char* t = nullptr;
                RAD_ARCH_TRY(check_linear(b, nm, true, nm.f("l%lld.qkv", ll),
                                          nm.ckpt("blk.%lld.attn_qkv.weight", ll), &t));
                qkv.push_back({ "attn_qkv", t });
            } else {
                for (const char* s : { "attn_q", "attn_k", "attn_v" }) {
                    const char* t = nullptr;
                    RAD_ARCH_TRY(check_linear(b, nm, true, nm.f("l%lld.%s", ll, s),
                                              nm.ckpt("blk.%lld.%s.weight", ll, s), &t));
                    qkv.push_back({ s, t });
                }
            }
            for (const char* s : { "ffn_gate", "ffn_up" }) {
                const char* t = nullptr;
                RAD_ARCH_TRY(check_linear(b, nm, true, nm.f("l%lld.%s", ll, s),
                                          nm.ckpt("blk.%lld.%s.weight", ll, s), &t));
                gu.push_back({ s, t });
            }
            RAD_ARCH_TRY(check_linear(b, nm, true, nm.f("l%lld.attn_output", ll),
                                      nm.ckpt("blk.%lld.attn_output.weight", ll), &o_t));
            RAD_ARCH_TRY(check_linear(b, nm, true, nm.f("l%lld.ffn_down", ll),
                                      nm.ckpt("blk.%lld.ffn_down.weight", ll), &d_t));
        }
        for (const std::vector<Part>* grp : { &qkv, &gu }) {
            bool mixed = false;
            for (const Part& p : *grp) mixed |= std::strcmp(p.t, grp->front().t) != 0;
            if (mixed) {
                /* LinearQ reads them part by part (a gemm_nt_ggml a part); a bf16 part beside
                 * blocks has no such read. */
                for (const Part& p : *grp)
                    if (!std::strcmp(p.t, "bf16")) {
                        fprintf(stderr, "radiance: gguf_exact: layer %lld stores %s of %s as bf16 "
                                        "beside GGUF blocks; parts of different types are read "
                                        "only as GGUF blocks\n", ll, p.tag,
                                grp == &qkv ? "q|k|v" : "gate|up");
                        return RAD_E_UNSUPPORTED;
                    }
                ++n_mixed;
            }
            for (const Part& p : *grp) {
                (std::strcmp(p.t, "bf16") ? n_ggml : n_bf16)++;
                types.insert(p.t);
            }
        }
        for (const char* t : { o_t, d_t }) {
            (std::strcmp(t, "bf16") ? n_ggml : n_bf16)++;
            types.insert(t);
        }

        /* q | k | v as one projection: the three tensors' rows in order, or a fused file's
         * attn_qkv read whole (mapped here, so AttnQ does not map the three). */
        AttnQ::Src as{};
        as.norm = nm.ckpt("blk.%lld.attn_norm.weight", ll);
        as.q    = nm.ckpt("blk.%lld.attn_q.weight", ll);
        as.k    = nm.ckpt("blk.%lld.attn_k.weight", ll);
        as.v    = nm.ckpt("blk.%lld.attn_v.weight", ll);
        as.o    = nm.ckpt("blk.%lld.attn_output.weight", ll);
        if (!m.llama) {
            as.q_norm = nm.ckpt("blk.%lld.attn_q_norm.weight", ll);
            as.k_norm = nm.ckpt("blk.%lld.attn_k_norm.weight", ll);
        }
        /* llama.cpp's llama rotary pairs 2j and 2j+1 over q's and k's rows as stored. */
        lay.attn.mode = m.llama ? "gptj" : "neox";
        if (m.fused_qkv)
            RAD_ARCH_TRY(lay.attn.qkv.probe(b, nm, g, nm.f("blk.%lld.attn_qkv", ll),
                                            { nm.ckpt("blk.%lld.attn_qkv.weight", ll) }));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_full));
        /* llama folds each residual add into the norm after it (NormQuant's add_norm, the
         * series' e98236e8, vendored in rad_linear.h: one add_rmsnorm launch where a library
         * serves it, stock libgeneric's add_rmsnorm_bf16 byte-identical to the add and the norm):
         * a block's delta stays in h and the next block's norm adds it into x; the last
         * feed-forward adds its own, for the final norm. qwen3 is unchanged. */
        const bool fold = m.llama;
        lay.attn.nq_h.add_norm = lay.mlp.nq_h.add_norm = fold;
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as,
                                      fold && l > 0, !fold, kArNone, false));

        MlpQ::Src ms{};
        ms.norm = nm.ckpt("blk.%lld.ffn_norm.weight", ll);
        ms.gate = nm.ckpt("blk.%lld.ffn_gate.weight", ll);
        ms.up   = nm.ckpt("blk.%lld.ffn_up.weight", ll);
        ms.down = nm.ckpt("blk.%lld.ffn_down.weight", ll);
        /* The product in its bf16 plane, which the down projection reads. */
        lay.mlp.gq_ffn.silu_only = true;
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms, fold,
                                     !fold || l == g.n_layer - 1, kArNone, false));
    }

    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.a_h.x});
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.a_h.x}, {m.b_hout});
    m.op_logits = m.head_ggml
        ? rw(b, RAD_OP(b, "logits_gemm_ggml",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                            RAD_INT("n_embd", g.n_embd), RAD_STR("type", m.head_ggml),
                            RAD_STR("dtype", g.dtype)),
                 RAD_WEIGHTS(m.w_lm_head)),
             {m.b_hout}, {m.b_logits})
        : rw(b, RAD_OP(b, "logits_gemm",
                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                            RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                 RAD_WEIGHTS(m.w_lm_head)),
             {m.b_hout}, {m.b_logits});

    std::string tl;
    for (const std::string& t : types) tl += (tl.empty() ? "" : " ") + t;
    rad_note(b, "NOTE: this serves a GGUF's own blocks. It is meant for comparing engines on one file "
                "and for models that have no native container yet, and it is slower: Mistral-7B "
                "decodes 115 tok/s this way and 141 from a native 4-bit container (one R9700). For "
                "everyday use, convert the model's BF16 release with rad-convert and a recipe.");
    rad_note(b, "gguf_exact (out-of-tree pack): %s from a llama.cpp GGUF, rank %d/%d: %lld "
                "full-attention layers, n_head=%lld n_head_kv=%lld head_dim=%lld, %s, %s rotary "
                "over the whole head at theta %g%s, n_ff=%lld, vocab=[%lld,%lld)",
             m.llama ? "Llama" : "Qwen3", g.rank, g.world, (long long)g.n_layer,
             (long long)g.n_head, (long long)g.n_head_kv, (long long)g.head_dim,
             m.llama ? "no head norms" : "per-head q/k norms",
             m.llama ? "GPT-J (adjacent pairs)" : "NeoX", (double)g.theta,
             g.yarn.factor != 0.0f    ? " with static YaRN"
             : g.llama3.factor != 0.0f ? " with Llama 3 frequency scaling"
                                       : "",
             (long long)g.n_ff,
             (long long)g.vocab_off, (long long)(g.vocab_off + g.n_vocab));
    rad_note(b, "gguf_exact: %lld linears read from the file's blocks by gemm_nt_ggml, %lld bf16 "
                "(types: %s)%s%s; the token table %s, the head %s%s; norms as stored (wadd 0)",
             (long long)n_ggml, (long long)n_bf16, tl.c_str(),
             m.fused_qkv ? "; q|k|v the file's fused attn_qkv" : "",
             n_mixed ? "; projections of mixed types read part by part" : "",
             m.tok_ggml ? m.tok_ggml : "bf16", m.head_ggml ? m.head_ggml : "bf16",
             !m.from_file ? " (from the container)" : m.tied ? " (tied: the token table)" : "");
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    if (batch->draft_pass) {
        rad_step_fail(c, "gguf_exact has no drafter");
        return;
    }
    const int64_t T = batch->n_tok;
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, T * m.g.n_embd, brows(m.b_x, T), RAD_NONE);
    for (const Layer& lay : m.layers) {
        lay.attn.step(c, batch);
        lay.mlp.step(c, batch);
    }
    RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.a_h.x, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.a_h.x, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out, brows(m.b_hout, batch->n_out),
                    RAD_W(m.w_lm_head), brows(m.b_logits, batch->n_out));
    }
}

/* No draft head: a GGUF of these architectures carries none. A llama file chains its launches
 * (RAD_CHAIN_ALWAYS; the series' ad595823): stock libgeneric's norms, adds, rotary, cache store and
 * SwiGLU product and stock libr4d's decode attention have chained forms, and the pack's ggx_r4d
 * GGUF rows join them under RADIANCE_DS41_CHAIN=1, as libr4d's do. Measured in the fork on one
 * R9700 with logits bit-equal to the unchained step. qwen3 keeps the barrier until measured. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
    if (meta->arch_id && !std::strcmp(meta->arch_id, "llama")) out->chain_pays = RAD_CHAIN_ALWAYS;
    return RAD_OK;
}

}  /* namespace gguf_exact */

/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(gguf_exact)
/* Only our own descriptor, never a stock one and never an import: a container is ours because
 * rad-convert was told so (--set quantization_config.quant_method=gguf_exact). */
RAD_ARCH_PLUGIN_CLAIMS(gguf_exact, GGUF_PACK_VERSION,
                       "llama.cpp GGUFs of dense llama and qwen3 models, their blocks as stored "
                       "(out-of-tree pack for stock Radiance 2.13.0)",
                       { "llama", "gguf_exact", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "qwen3", "gguf_exact", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
