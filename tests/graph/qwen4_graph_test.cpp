/* qwen4_graph_test.cpp -- gguf_exact_qwen4's graph over llama.cpp's blocks, declared and stepped against
 * Radiance's own fake engine (tests/arch_fakes.h of a source checkout, GGUF_PACK_RADIANCE_SRC): every
 * issue's operands and parameters are linted against the schemas, buffers against their use, and the
 * cases check that each weight is read in the type the file stores.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen. The cases are the series' own (tests/arch_test.cpp, qwen4exp over a
 * GGUF), with the connections' matrices bf16, as the pack's recipe casts them, and the last one, the
 * tensors of Unsloth's Qwen4-35B-A3B UD-Q4_K_XL as stock rad-convert presents them, is the pack's.
 */
#include "arch_fakes.h"

#include <array>
#include <map>
#include <set>
#include <string>
#include <vector>

#define GGUF_PACK_VERSION "test"
#include "gguf_exact_qwen4.cpp"

using namespace rad::arch;

namespace {

void declare_test_ple(RadBuilder& b, rad::arch::PleLayer& ple, rad::arch::PleLayer::Config& pc,
                      int max_spec = 3, int embed_dim = 32) {
    using namespace rad::arch;
    Names nm("");
    Geom g{};
    g.n_layer = 1; g.n_embd = 64; g.max_tok = 64; g.max_seqs = 4; g.max_spec = max_spec;
    RadBufDecl hd{};
    hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = g.max_tok; hd.shape[1] = 4 * g.n_embd;
    PleLayer::Wire w{};
    w.h = rad_decl_buffer(&b, "h", &hd);
    pc = {};
    pc.hc = 4; pc.embed_dim = embed_dim; pc.heads = 4; pc.ngram = 3; pc.eos = 7; pc.rows = 1000;
    pc.shards = 2; pc.conv_width = 4; pc.dilation = 3;
    PleLayer::Src src{};
    src.shard_prefix = "ple.shard_"; src.shard_suffix = ".weight"; src.mult = "ple.mult";
    src.vocab_sizes = "ple.vsz"; src.offsets = "ple.off"; src.key_proj = "ple.k";
    src.value_proj = "ple.v"; src.norm_key = "ple.nk"; src.norm_query = "ple.nq";
    src.norm_conv = "ple.nc"; src.conv1d = "ple.conv";
    CHECK_OK(ple.declare(&b, nm, g, pc, 0, w, src));
}

/* A DFlash2 drafter merged under `draft.`: two layers reading trunk layers 1, 3 and 5, a block
 * of 8 (seven drafts), the selector of rank 64 over 8 candidates. */
MetaKV with_dflash2(MetaKV k) {
    k.set("draft.architectures", "DFlash2DraftModel")
     .set("draft.num_hidden_layers", "2")
     .set("draft.head_dim", "128")
     .set("draft.num_attention_heads", "32")
     .set("draft.num_key_value_heads", "8")
     .set("draft.intermediate_size", "8192")
     .set("draft.rms_norm_eps", "1e-06")
     .set("draft.rope_theta", "10000000")
     .set("draft.vocab_size", "248320")
     .set("draft.dflash_config.target_layer_ids", "1 3 5")
     .set("draft.dflash_config.block_size", "8")
     .set("draft.dflash_config.mask_token_id", "248070")
     .set("draft.dflash_config.selector_rank", "64")
     .set("draft.dflash_config.selector_top_k", "8")
     .set("draft.dflash_config.conv_kernel_size", "2")
     .set("draft.dflash_config.conv_group_size", "16");
    return k;
}

/* Flash-Next's metadata, cut to eight layers. */
const char* q4_keys[] = {
    "full_attention_interval", "hc_count", "hc_lowrank", "heads_per_ngram",
    "hidden_act", "indexer_budget", "indexer_compress_ratio", "indexer_head_dim",
    "indexer_n_heads", "layer_types", "linear_conv_kernel_dim", "linear_key_head_dim",
    "linear_num_key_heads", "linear_num_value_heads", "linear_value_head_dim",
    "make_ngram_vocab_size_divisible_by",
    "moe_intermediate_size", "mtp_num_hidden_layers", "ngram_size", "ngram_vocab_size_base",
    "num_experts", "num_experts_per_tok", "output_gate_type", "partial_rotary_factor",
    "ple_conv_kernel_size", "ple_embed_dim", "ple_layer_ids", "shared_expert_intermediate_size",
    "split_ngram_parts", "rope_parameters.partial_rotary_factor", "eos_token_id",
};
const char* q4_vals[] = {
    "4", "4", "320", "8",
    "silu", "2048", "4", "128",
    "4",
    "linear_attention linear_attention linear_attention full_attention "
    "linear_attention linear_attention linear_attention full_attention",
    "4", "128",
    "16", "48", "128", "128",
    "640", "1", "3", "20000000",
    "512", "10", "sigmoid", "0.25",
    "4", "2560", "2", "640",
    "128", "0.25", "248044",
};

RadModelMeta qwen4exp_meta() {
    RadModelMeta m{};
    m.arch_id     = "qwen4exp";
    m.name        = "test-q38-flashnext";
    m.quant       = "";
    m.n_layers    = 8;
    m.n_embd      = 2560;
    m.n_head      = 24;
    m.n_head_kv   = 2;
    m.head_dim    = 256;
    m.n_ff        = 640;
    m.n_vocab     = 248320;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e7f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)(sizeof(q4_keys) / sizeof(q4_keys[0]));
    m.kv_key      = q4_keys;
    m.kv_val      = q4_vals;
    return m;
}

RadBuildCtx qwen4exp_ctx(int rank = 0, int world = 1, int64_t max_tok = 64,
                         int64_t max_seqs = 4, int max_spec = 3, int64_t max_ctx = 200000) {
    RadBuildCtx c = build_ctx(rank, world);
    c.max_tok  = max_tok;
    c.max_seqs = max_seqs;
    c.max_spec = max_spec;
    c.max_ctx  = max_ctx;
    return c;
}

void declare_qwen4exp(RadBuilder& b, const RadModelMeta& meta, int rank = 0, int world = 1,
                      int64_t max_tok = 64, int64_t max_seqs = 4, int max_spec = 3,
                      int64_t max_ctx = 200000) {
    RadBuildCtx c = qwen4exp_ctx(rank, world, max_tok, max_seqs, max_spec, max_ctx);
    REQUIRE_EQ(gguf_exact_qwen4::declare(&b, &meta, &c), RAD_OK);
}

}  /* namespace */

/* An n-gram table in one of llama.cpp's block types: the table is that type's planes (codes, an f16
 * scale a 32 of a row, IQ4_NL's 16-entry codebook), gathered by embed_lookup_planes over a view of
 * each plane and issued with them in the schema's order; no hint ops, since a table held in RAM has
 * no reads to warm. Unknown, bf16 and E4M3 tables still declare embed_lookup_q as before. */
TEST(the_ple_gathers_a_gguf_block_table_by_its_planes) {
    using namespace rad::arch;
    RadEncoding q8{}, nl{};
    rad_enc_clear(&q8);
    rad_enc_copy_str(q8.scheme, "affine");
    rad_enc_add_plane(&q8, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&q8, "scale", RAD_F16, 1, 32);
    rad_enc_clear(&nl);
    rad_enc_copy_str(nl.scheme, "affine");
    rad_enc_add_plane(&nl, "codes", RAD_U4, 1, 1);
    rad_enc_add_table(&nl, "table", RAD_I8, 1, 16);
    rad_enc_add_plane(&nl, "scale", RAD_F16, 1, 32);
    for (const bool book : { false, true }) {
        RadBuilder b;
        b.encs = { { "ple_ngram", book ? nl : q8 } };
        PleLayer ple;
        PleLayer::Config pc{};
        declare_test_ple(b, ple, pc, /*max_spec=*/3, /*embed_dim=*/128);   /* head_dim 32 */
        CHECK(!ple.table_bf16);
        CHECK_EQ(ple.table_group, (int64_t)32);
        CHECK_EQ(count_op(b, "embed_lookup_planes"), 1);
        CHECK_EQ(count_op(b, "embed_lookup_q"), 0);
        CHECK_EQ(count_op(b, "ngram_hint"), 0);
        const RecOp* g = find_op(b, "embed_lookup_planes");
        REQUIRE(g != nullptr);
        CHECK_EQ(pint(g, "group"), 32ll);
        CHECK_EQ(pint(g, "n_embd"), 32ll);
        CHECK(pint(g, "vocab_offset") != 0);       /* not stated: stock's row reads 8- and 4-bit codes */
        CHECK_EQ(pint(g, "n_vocab"), (long long)pc.rows);
        REQUIRE_EQ(g->w.size(), (size_t)(book ? 3 : 2));
        CHECK_EQ(g->w[0], ple.w_table);
        CHECK_EQ(g->w[1], ple.w_scale);
        if (book) CHECK_EQ(g->w[2], ple.w_book);
        const RecWeight* codes = find_w(b, "blk.0.ple_ngram.weight");
        const RecWeight* scale = find_w(b, "blk.0.ple_ngram.scale");
        REQUIRE(codes != nullptr && scale != nullptr);
        CHECK_EQ(codes->d.dtype, (uint32_t)(book ? RAD_U4 : RAD_I8));
        CHECK_EQ(codes->d.shape[0], pc.rows);
        CHECK_EQ(codes->d.shape[1], (int64_t)32);
        CHECK_EQ(std::string(codes->d.planes), std::string("codes"));
        CHECK_EQ(scale->d.dtype, (uint32_t)RAD_F16);
        CHECK_EQ(scale->d.shape[0], pc.rows);
        CHECK_EQ(scale->d.shape[1], (int64_t)1);
        CHECK_EQ(scale->d.access, (int)RAD_ACCESS_VOCAB);
        const RecWeight* tab = find_w(b, "blk.0.ple_ngram.table");
        CHECK_EQ(tab != nullptr, book);
        if (tab) {
            CHECK_EQ(tab->d.dtype, (uint32_t)RAD_I8);
            CHECK_EQ(tab->d.shape[0], (int64_t)1);
            CHECK_EQ(tab->d.shape[1], (int64_t)16);
        }

        /* A decode step issues it once, tokens, codes, scale, codebook (or none), rows. */
        static const int32_t tok[4] = { 1, 2, 3, 4 };
        static const int32_t cu[2]  = { 0, 4 };
        static const int32_t ctxl[1] = { 40 };
        static const int32_t nacc[1] = { 2 };
        static int32_t tk_idx[1] = { 5 }, cv_idx[1] = { 1 };
        RadKVGroupBatch kv[2]{};
        kv[0].group = ple.kv_tok;  kv[0].state_index = tk_idx;
        kv[1].group = ple.kv_conv; kv[1].state_index = cv_idx;
        RadBatch dec{};
        dec.phase = RAD_PHASE_DECODE;
        dec.n_tok = 4; dec.n_seq = 1; dec.n_seq_decode = 1; dec.n_tok_decode = 4;
        dec.token_ids = tok; dec.cu_seqlens = cu; dec.ctx_lens = ctxl; dec.num_accepted = nacc;
        dec.n_kv_groups = 2; dec.kv = kv;
        RadCtx c{ .b = &b, .batch = &dec };
        ple.ids(&c, &dec);
        ple.step(&c, &dec);
        CHECK_EQ(count_issued(issued_ops(b, c), "embed_lookup_planes"), 1);
        for (const RecIssue& is : c.issues) {
            if (is.op != ple.op_gather) continue;
            REQUIRE_EQ(is.opd.size(), (size_t)5);
            CHECK_EQ(is.n, (int64_t)(4 * pc.heads));
            CHECK(is.opd[1].kind == RAD_OPK_WEIGHT && is.opd[1].handle == ple.w_table);
            CHECK(is.opd[2].kind == RAD_OPK_WEIGHT && is.opd[2].handle == ple.w_scale);
            if (book) CHECK(is.opd[3].kind == RAD_OPK_WEIGHT && is.opd[3].handle == ple.w_book);
            else      CHECK(is.opd[3].kind == RAD_OPK_NONE);
        }
    }
    /* The forms the container holds: embed_lookup_q, one weight for bf16, two otherwise. */
    for (const int form : { 0, 1, 2 }) {
        RadBuilder b;
        if (form == 1) b.encs = { { "ple_ngram", rad_enc_plain(RAD_BF16) } };
        if (form == 2) {
            RadEncoding e4{};
            rad_enc_clear(&e4);
            rad_enc_copy_str(e4.scheme, "affine");
            rad_enc_add_plane(&e4, "codes", RAD_F8E4M3, 1, 1);
            rad_enc_add_plane(&e4, "scale", RAD_BF16, 0, 0);
            b.encs = { { "ple_ngram", e4 } };
        }
        PleLayer ple;
        PleLayer::Config pc{};
        declare_test_ple(b, ple, pc, /*max_spec=*/3, /*embed_dim=*/128);
        CHECK_EQ(ple.table_group, (int64_t)0);
        CHECK_EQ(count_op(b, "embed_lookup_planes"), 0);
        const RecOp* g = find_op(b, "embed_lookup_q");
        REQUIRE(g != nullptr);
        CHECK_EQ(g->w.size(), (size_t)(form == 1 ? 1 : 2));
    }
}

/* Qwen4-35B-A3B from llama.cpp's Q5_K_M GGUF (gguf_source), served from its blocks as stored:
 *   - the embedding and the head are Q8_0, read by embed_lookup_ggml and logits_gemm_ggml at their
 *     codes' dtype, with no plain lookup or head beside them;
 *   - the fused spellings map whole or as row views: ssm_inz is attn_qkv_gate itself, ssm_ab is
 *     ssm_beta_alpha's alpha rows then its beta rows, and each connection's down and inject are
 *     rows [0, 256) and [256, 260) of hc_*_down_inject;
 *   - layer 0 keeps its ups Q8_0 beside Q5_K gates, so its gate and up are tables of their own
 *     (slots 0 and 1, down 2), each read by a moe_gemm_ggml at its type, and act_mul's silu(gate) *
 *     up feeds the down GEMM; layers whose two types agree keep the fused gate_up.
 * A decode step issues layer 0's gate, up and product in that order and lints clean. */
TEST(a_qwen4exp_gguf_serves_its_llama_cpp_blocks_as_stored) {
    static const char* keys[] = {
        "gguf_source", "hc_count", "hc_lowrank", "full_attention_interval",
        "partial_rotary_factor", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "output_gate_type", "num_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "ple_layer_ids", "ple_embed_dim",
        "ngram_size", "heads_per_ngram", "eos_token_id", "split_ngram_parts",
        "ple_conv_kernel_size", "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by", "indexer_budget",
        "indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim",
        "rope_parameters.mrope_interleaved", "rope_parameters.mrope_section",
    };
    static const char* vals[] = {
        "1", "4", "256", "4",
        "0.25", "16", "32",
        "128", "128", "4",
        "sigmoid", "256", "8",
        "512", "2", "2048",
        "3", "8", "248044", "1",
        "4", "10000000",
        "512", "2048",
        "4", "4", "128",
        "true", "11 11 10",
    };
    RadModelMeta meta{};
    meta.arch_id     = "qwen4exp";
    meta.name        = "test-qwen4-35b-a3b-gguf";
    meta.quant       = "gguf_ftype_17";
    meta.n_layers    = 4;
    meta.n_embd      = 2048;
    meta.n_head      = 16;
    meta.n_head_kv   = 2;
    meta.head_dim    = 256;
    meta.n_ff        = 512;
    meta.n_vocab     = 248320;
    meta.n_ctx_train = 1048576;
    meta.rms_eps     = 1e-6f;
    meta.rope_theta  = 1e7f;
    meta.rope_scale  = 1.0f;
    meta.n_kv        = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key      = keys;
    meta.kv_val      = vals;

    const RadEncoding q8 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    const RadEncoding q5 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q5_K);
    RadBuilder b;
    b.encs_after_map = true;     /* a GGUF is asked through the name maps */
    /* First key a name contains wins: layer 0's ups before every other layer's. */
    b.encs = {
        { "blk.0.ffn_up_exps", q8 },      { "ffn_up_exps", q5 },        { "ffn_gate_exps", q5 },
        { "ffn_gate_up_exps", q5 },       { "ffn_down_exps", q8 },
        { "attn_qkv_gate", q8 },          { "down_inject", rad_enc_plain(RAD_BF16) },
        { "ssm_beta_alpha", rad_enc_plain(RAD_F32) },
        { "ssm_inz", q8 },                { "ssm_out", q8 },            { "attn_qg", q8 },
        { "attn_k.", q8 },                { "attn_v.", q8 },            { "attn_output", q8 },
        { "ffn_gate_up_shexp", q8 },      { "ffn_down_shexp", q8 },
        { "ple_key", q8 },                { "ple_value", q8 },          { "ple_ngram", q8 },
        { "token_embd", q8 },             { "output.weight", q8 },
    };
    RadBuildCtx build = build_ctx(0, 1);
    build.max_tok = 64; build.max_seqs = 2; build.max_spec = 0; build.max_ctx = 65536;
    REQUIRE_EQ(gguf_exact_qwen4::declare(&b, &meta, &build), RAD_OK);

    /* The vocabulary edges. */
    CHECK_EQ(count_op(b, "embed_lookup"), 0);
    CHECK_EQ(count_op(b, "logits_gemm"), 0);
    REQUIRE_EQ(count_op(b, "embed_lookup_ggml"), 1);
    REQUIRE_EQ(count_op(b, "logits_gemm_ggml"), 1);
    CHECK_EQ(pstr(find_op(b, "embed_lookup_ggml"), "type"), std::string("q8_0"));
    CHECK_EQ(pstr(find_op(b, "logits_gemm_ggml"), "type"), std::string("q8_0"));
    for (const char* n : { "token_embd.weight", "output.weight" }) {
        const RecWeight* w = find_w(b, n);
        REQUIRE(w != nullptr);
        CHECK_EQ(w->d.dtype, (uint32_t)RAD_I8);
    }

    /* The fused spellings' maps. */
    auto rows_map = [&](const char* declared, std::vector<std::string> src,
                        std::vector<int> first, std::vector<int64_t> rows) {
        const RecMap* m = find_map(b, declared);
        REQUIRE(m != nullptr);
        CHECK_EQ(m->mode, (int)RAD_MAP_ROWS);
        CHECK(m->src == src);
        CHECK(m->src_index == first);
        CHECK(m->src_rows == rows);
    };
    {
        const RecMap* m = find_map(b, "blk.0.ssm_inz.weight");
        REQUIRE(m != nullptr);
        CHECK_EQ(m->mode, (int)RAD_MAP_COPY);
        CHECK(m->src == std::vector<std::string>{ "blk.0.attn_qkv_gate.weight" });
    }
    rows_map("blk.0.ssm_ab.weight", { "blk.0.ssm_beta_alpha.weight", "blk.0.ssm_beta_alpha.weight" },
             { 32, 0 }, { 32, 32 });
    /* A fused [down|inject] is one weight, issued as two runs of its rows (rad_block_hc.h). */
    for (const char* n : { "blk.0.attn_hc_down_inject.weight", "blk.3.ffn_hc_down_inject.weight" }) {
        const RecMap* m = find_map(b, n);
        REQUIRE(m != nullptr);
        CHECK_EQ(m->mode, (int)RAD_MAP_COPY);
        REQUIRE(find_w(b, n) != nullptr);
        CHECK_EQ(find_w(b, n)->d.shape[0], (int64_t)260);
    }
    CHECK(find_w(b, "blk.0.attn_hc_down.weight") == nullptr);

    /* Layer 0 apart, the others fused. */
    int gate = 0, up = 0, fused0 = 0;
    for (const RecWeight& w : b.weights) {
        if (w.name.rfind("blk.0.ffn_gate_exps.", 0) == 0) {
            ++gate;
            CHECK_EQ(w.d.dtype, (uint32_t)RAD_U5);
            CHECK_EQ(w.d.shape[0], (int64_t)512);
            CHECK_EQ(w.d.group.slot, 0);
        } else if (w.name.rfind("blk.0.ffn_up_exps.", 0) == 0) {
            ++up;
            CHECK_EQ(w.d.dtype, (uint32_t)RAD_I8);
            CHECK_EQ(w.d.shape[0], (int64_t)512);
            CHECK_EQ(w.d.group.slot, 1);
        } else if (w.name.rfind("blk.0.ffn_down_exps.", 0) == 0) {
            CHECK_EQ(w.d.group.slot, 2);
        } else if (w.name.rfind("blk.0.ffn_gate_up_exps.", 0) == 0) {
            ++fused0;
        }
    }
    CHECK_EQ(gate, 256);
    CHECK_EQ(up, 256);
    CHECK_EQ(fused0, 0);
    {
        const RecWeight* w = find_w(b, "blk.1.ffn_gate_up_exps.7.weight");
        REQUIRE(w != nullptr);
        CHECK_EQ(w->d.shape[0], (int64_t)1024);
        CHECK_EQ(w->d.dtype, (uint32_t)RAD_U5);
        CHECK(find_w(b, "blk.1.ffn_gate_exps.7.weight") == nullptr);
        CHECK_EQ(find_w(b, "blk.1.ffn_down_exps.7.weight")->d.group.slot, 1);
    }
    std::map<std::string, int> moe;
    for (const RecOp& o : b.ops)
        if (o.op == "moe_gemm_ggml")
            moe[pstr(&o, "type") + " N=" + std::to_string(pint(&o, "N"))] += 1;
    CHECK_EQ(moe["q5_K N=512"], 1);     /* layer 0's gates */
    CHECK_EQ(moe["q8_0 N=512"], 1);     /* layer 0's ups */
    CHECK_EQ(moe["q5_K N=1024"], 3);    /* layers 1-3's gate_up */
    CHECK_EQ(moe["q8_0 N=2048"], 4);    /* every down */
    CHECK_EQ(moe.size(), (size_t)4);
    const gguf_exact_qwen4::Layer& l0 = gguf_exact_qwen4::g_model[0].layers[0];
    REQUIRE(l0.mlp.gu_apart);
    CHECK(!gguf_exact_qwen4::g_model[0].layers[1].mlp.gu_apart);
    const RecOp* act = b.op_of(l0.mlp.op_act);
    REQUIRE(act != nullptr);
    CHECK_EQ(act->op, std::string("act_mul"));
    CHECK_EQ(pstr(act, "act"), std::string("silu"));
    CHECK_EQ(pint(act, "n"), 512ll);
    CHECK(act->writes == std::vector<rad_buf>{ l0.mlp.w.eff.x });

    /* A decode step: layer 0's gate, up and product, in order, over the step's routed rows. */
    auto k = kit(b, { 1 }, {});
    auto v = run_passes(b, gguf_exact_qwen4::step, { k.get() });
    CHECK_PASSES(b, v);
    std::vector<size_t> at;
    for (size_t i = 0; i < v[0]->issues.size(); ++i) {
        const rad_op o = v[0]->issues[i].op;
        if (o == l0.mlp.op_gu || o == l0.mlp.op_up || o == l0.mlp.op_act) at.push_back(i);
    }
    REQUIRE_EQ(at.size(), (size_t)3);
    CHECK_EQ(v[0]->issues[at[0]].op, l0.mlp.op_gu);
    CHECK_EQ(v[0]->issues[at[1]].op, l0.mlp.op_up);
    CHECK_EQ(v[0]->issues[at[2]].op, l0.mlp.op_act);
    CHECK_EQ(v[0]->issues[at[2]].n, (int64_t)8);   /* one token at top 8 */
}

/* The MTP block of llama.cpp's Qwen4 GGUF (blk.<n_layer>, Q4_0 in the Q4_K_M and Q5_K_M files) as the
 * draft head, when the reader states qwen4exp.mtp_num_hidden_layers and the deployment speculates:
 *   - the entry's two matrices are the ones stock's reader cuts from nextn.eh_proj
 *     (nextn.fc_embedding, nextn.fc_hidden), its norms nextn.enorm and nextn.hnorm;
 *   - the head's connections are the two the reader cuts from each hc_*_down_inject, its mixer
 *     nextn.hc_head_*, its attention and indexer the full-attention layer's spellings;
 *   - its projections and experts are read as stored: gemm_nt_ggml and moe_gemm_ggml at q4_0.
 * A decode step lints clean. */
TEST(a_qwen4exp_gguf_serves_its_mtp_block_as_the_draft_head) {
    static const char* keys[] = {
        "gguf_source", "hc_count", "hc_lowrank", "full_attention_interval",
        "partial_rotary_factor", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "output_gate_type", "num_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "ple_layer_ids", "ple_embed_dim",
        "ngram_size", "heads_per_ngram", "eos_token_id", "split_ngram_parts",
        "ple_conv_kernel_size", "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by", "indexer_budget",
        "indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim",
        "rope_parameters.mrope_interleaved", "rope_parameters.mrope_section",
        "mtp_num_hidden_layers",
    };
    static const char* vals[] = {
        "1", "4", "256", "4",
        "0.25", "16", "32",
        "128", "128", "4",
        "sigmoid", "256", "8",
        "512", "2", "2048",
        "3", "8", "248044", "1",
        "4", "10000000",
        "512", "2048",
        "4", "4", "128",
        "true", "11 11 10",
        "1",
    };
    RadModelMeta meta{};
    meta.arch_id     = "qwen4exp";
    meta.name        = "test-qwen4-35b-a3b-gguf-mtp";
    meta.quant       = "gguf_ftype_17";
    meta.n_layers    = 4;
    meta.n_embd      = 2048;
    meta.n_head      = 16;
    meta.n_head_kv   = 2;
    meta.head_dim    = 256;
    meta.n_ff        = 512;
    meta.n_vocab     = 248320;
    meta.n_ctx_train = 1048576;
    meta.rms_eps     = 1e-6f;
    meta.rope_theta  = 1e7f;
    meta.rope_scale  = 1.0f;
    meta.n_kv        = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key      = keys;
    meta.kv_val      = vals;

    const RadEncoding q8 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    const RadEncoding q5 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q5_K);
    const RadEncoding q4 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q4_0);
    RadBuilder b;
    b.encs_after_map = true;     /* a GGUF is asked through the name maps */
    /* First key a name contains wins: the head's (blk.4's) before the trunk's. */
    b.encs = {
        { "blk.4.ffn_gate_up_exps", q4 }, { "blk.4.ffn_gate_exps", q4 }, { "blk.4.ffn_up_exps", q4 },
        { "blk.4.ffn_down_exps", q4 },    { "blk.4.ffn_gate_up_shexp", q4 },
        { "blk.4.ffn_down_shexp", q4 },   { "blk.4.attn_qg", q4 },      { "blk.4.attn_k.", q4 },
        { "blk.4.attn_v.", q4 },          { "blk.4.attn_output", q4 },
        { "ffn_gate_up_exps", q5 },       { "ffn_gate_exps", q5 },      { "ffn_up_exps", q5 },
        { "ffn_down_exps", q8 },
        { "attn_qkv_gate", q8 },          { "down_inject", rad_enc_plain(RAD_BF16) },
        { "ssm_beta_alpha", rad_enc_plain(RAD_F32) },
        { "ssm_inz", q8 },                { "ssm_out", q8 },            { "attn_qg", q8 },
        { "attn_k.", q8 },                { "attn_v.", q8 },            { "attn_output", q8 },
        { "ffn_gate_up_shexp", q8 },      { "ffn_down_shexp", q8 },
        { "ple_key", q8 },                { "ple_value", q8 },          { "ple_ngram", q8 },
        { "token_embd", q8 },             { "output.weight", q8 },
    };
    RadBuildCtx build = build_ctx(0, 1);
    build.max_tok = 64; build.max_seqs = 2; build.max_spec = 2; build.max_ctx = 65536;
    REQUIRE_EQ(gguf_exact_qwen4::declare(&b, &meta, &build), RAD_OK);
    REQUIRE(gguf_exact_qwen4::g_model[0].have_mtp);

    auto map_is = [&](const char* declared, int mode, std::vector<std::string> src,
                      std::vector<int> first = {}, std::vector<int64_t> rows = {}) {
        const RecMap* m = find_map(b, declared);
        REQUIRE(m != nullptr);
        CHECK_EQ(m->mode, mode);
        CHECK(m->src == src);
        if (!first.empty()) CHECK(m->src_index == first);
        if (!rows.empty()) CHECK(m->src_rows == rows);
    };
    /* The entry. */
    map_is("mtp.fc_embedding.weight", RAD_MAP_COPY, { "blk.4.nextn.fc_embedding.weight" });
    map_is("mtp.fc_hidden.weight", RAD_MAP_COPY, { "blk.4.nextn.fc_hidden.weight" });
    map_is("mtp.pre_fc_norm_hidden.weight", RAD_MAP_COPY, { "blk.4.nextn.hnorm.weight" });
    map_is("mtp.pre_fc_norm_embedding.weight", RAD_MAP_COPY, { "blk.4.nextn.enorm.weight" });
    /* The connections and the mixer. */
    map_is("mtp.attn_hc_down.weight", RAD_MAP_COPY, { "blk.4.hc_attn_down.weight" });
    map_is("mtp.attn_hc_inject.weight", RAD_MAP_COPY, { "blk.4.hc_attn_inject.weight" });
    map_is("mtp.ffn_hc_down.weight", RAD_MAP_COPY, { "blk.4.hc_ffn_down.weight" });
    map_is("mtp.ffn_hc_inject.weight", RAD_MAP_COPY, { "blk.4.hc_ffn_inject.weight" });
    map_is("mtp.attn_hc_up.weight", RAD_MAP_COPY, { "blk.4.hc_attn_up.weight" });
    map_is("mtp.output_hc_down.weight", RAD_MAP_COPY, { "blk.4.nextn.hc_head_down.weight" });
    map_is("mtp.output_hc_up.weight", RAD_MAP_COPY, { "blk.4.nextn.hc_head_up.weight" });
    map_is("mtp.output_hc_norm.weight", RAD_MAP_COPY, { "blk.4.nextn.hc_head_norm.weight" });
    /* The attention, read as stored. */
    map_is("blk.4.attn_qg.weight", RAD_MAP_COPY, { "blk.4.attn_q.weight" });
    map_is("blk.4.attn_output.weight", RAD_MAP_COPY, { "blk.4.attn_output.weight" });

    std::map<std::string, int> moe, gemm;
    for (const RecOp& o : b.ops) {
        if (o.op == "moe_gemm_ggml") moe[pstr(&o, "type")] += 1;
        if (o.op == "gemm_nt_ggml") gemm[pstr(&o, "type")] += 1;
    }
    CHECK_EQ(moe["q4_0"], 2);           /* the head's gate_up and down */
    CHECK(gemm["q4_0"] >= 4);           /* its qg, k, v and output, and its shared expert's */
    /* The head's own lookup and logits read the trunk's Q8_0 table and head as stored, as the
     * trunk's do: no plain lookup or head anywhere. */
    CHECK_EQ(count_op(b, "embed_lookup"), 0);
    CHECK_EQ(count_op(b, "logits_gemm"), 0);
    CHECK_EQ(count_op(b, "embed_lookup_ggml"), 2);
    CHECK_EQ(count_op(b, "logits_gemm_ggml"), 2);

    auto k = kit(b, { 1 }, {});
    auto v = run_passes(b, gguf_exact_qwen4::step, { k.get() });
    CHECK_PASSES(b, v);
}

/* Unsloth's UD-Q4_K_XL of Qwen4-35B-A3B keeps its token table IQ4_NL (its head Q6_K, a Q8_0 trunk,
 * Q4_K gates and ups, Q5_K downs and MTP block). The table is read as stored: the trunk's lookup
 * and the draft head's are embed_lookup_ggml at iq4_nl over the table's u4 codes, the logits
 * logits_gemm_ggml at q6_K, and a decode step lints clean. */
TEST(a_qwen4exp_gguf_reads_an_iq4_nl_token_table_as_stored) {
    static const char* keys[] = {
        "gguf_source", "hc_count", "hc_lowrank", "full_attention_interval",
        "partial_rotary_factor", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "output_gate_type", "num_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "ple_layer_ids", "ple_embed_dim",
        "ngram_size", "heads_per_ngram", "eos_token_id", "split_ngram_parts",
        "ple_conv_kernel_size", "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by", "indexer_budget",
        "indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim",
        "rope_parameters.mrope_interleaved", "rope_parameters.mrope_section",
        "mtp_num_hidden_layers",
    };
    static const char* vals[] = {
        "1", "4", "256", "4",
        "0.25", "16", "32",
        "128", "128", "4",
        "sigmoid", "256", "8",
        "512", "2", "2048",
        "3", "8", "248044", "1",
        "4", "10000000",
        "512", "2048",
        "4", "4", "128",
        "true", "11 11 10",
        "1",
    };
    RadModelMeta meta{};
    meta.arch_id     = "qwen4exp";
    meta.name        = "test-qwen4-35b-a3b-gguf-ud-q4kxl";
    meta.quant       = "gguf_ftype_15";
    meta.n_layers    = 4;
    meta.n_embd      = 2048;
    meta.n_head      = 16;
    meta.n_head_kv   = 2;
    meta.head_dim    = 256;
    meta.n_ff        = 512;
    meta.n_vocab     = 248320;
    meta.n_ctx_train = 1048576;
    meta.rms_eps     = 1e-6f;
    meta.rope_theta  = 1e7f;
    meta.rope_scale  = 1.0f;
    meta.n_kv        = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key      = keys;
    meta.kv_val      = vals;

    const RadEncoding q8 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    const RadEncoding q4k = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q4_K);
    const RadEncoding q5 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q5_K);
    const RadEncoding q6 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q6_K);
    const RadEncoding nl = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_IQ4_NL);
    RadBuilder b;
    b.encs_after_map = true;     /* a GGUF is asked through the name maps */
    /* First key a name contains wins: the head's (blk.4's) before the trunk's. */
    b.encs = {
        { "blk.4.ffn_gate_up_exps", q5 }, { "blk.4.ffn_gate_exps", q5 }, { "blk.4.ffn_up_exps", q5 },
        { "blk.4.ffn_down_exps", q5 },    { "blk.4.ffn_gate_up_shexp", q5 },
        { "blk.4.ffn_down_shexp", q5 },   { "blk.4.attn_qg", q5 },      { "blk.4.attn_k.", q5 },
        { "blk.4.attn_v.", q5 },          { "blk.4.attn_output", q5 },
        { "ffn_gate_up_exps", q4k },      { "ffn_gate_exps", q4k },     { "ffn_up_exps", q4k },
        { "ffn_down_exps", q5 },
        { "attn_qkv_gate", q8 },          { "down_inject", rad_enc_plain(RAD_BF16) },
        { "ssm_beta_alpha", rad_enc_plain(RAD_F32) },
        { "ssm_inz", q8 },                { "ssm_out", q8 },            { "attn_qg", q8 },
        { "attn_k.", q8 },                { "attn_v.", q8 },            { "attn_output", q8 },
        { "ffn_gate_up_shexp", q8 },      { "ffn_down_shexp", q8 },
        { "ple_key", q8 },                { "ple_value", q8 },          { "ple_ngram", q8 },
        { "token_embd", nl },             { "output.weight", q6 },
    };
    RadBuildCtx build = build_ctx(0, 1);
    build.max_tok = 64; build.max_seqs = 2; build.max_spec = 2; build.max_ctx = 65536;
    REQUIRE_EQ(gguf_exact_qwen4::declare(&b, &meta, &build), RAD_OK);
    REQUIRE(gguf_exact_qwen4::g_model[0].have_mtp);

    CHECK_EQ(count_op(b, "embed_lookup"), 0);
    CHECK_EQ(count_op(b, "logits_gemm"), 0);
    REQUIRE_EQ(count_op(b, "embed_lookup_ggml"), 2);
    REQUIRE_EQ(count_op(b, "logits_gemm_ggml"), 2);
    for (const RecOp& o : b.ops) {
        if (o.op == "embed_lookup_ggml") {
            CHECK_EQ(pstr(&o, "type"), std::string("iq4_nl"));
            CHECK_EQ(pint(&o, "n_embd"), 2048ll);
        }
        if (o.op == "logits_gemm_ggml") CHECK_EQ(pstr(&o, "type"), std::string("q6_K"));
    }
    const RecWeight* tok = find_w(b, "token_embd.weight");
    REQUIRE(tok != nullptr);
    CHECK_EQ(tok->d.dtype, (uint32_t)RAD_U4);
    CHECK_EQ(tok->d.shape[0], (int64_t)248320);
    CHECK_EQ(tok->d.shape[1], (int64_t)2048);
    const RecWeight* head = find_w(b, "output.weight");
    REQUIRE(head != nullptr);
    CHECK_EQ(head->d.dtype, (uint32_t)RAD_I6);

    auto k = kit(b, { 1 }, {});
    auto v = run_passes(b, gguf_exact_qwen4::step, { k.get() });
    CHECK_PASSES(b, v);
}

/* QUASAR-QAT's Q4_K_M of Qwen4-35B-A3B (and Unsloth's UD-Q4_K_M) keeps most experts' gates and ups
 * IQ4_XS, with Q4_K and Q5_K downs and here and there a Q4_K gate beside an IQ4_XS up. The IQ4_XS
 * experts are read as stored: a layer whose gate and up are both IQ4_XS keeps its fused gate_up, read
 * by one moe_gemm_ggml at iq4_xs over the u4 codes; a layer with a Q4_K gate and an IQ4_XS up
 * serves them apart (slots 0 and 1, down 2), each by a moe_gemm_ggml at its own type, act_mul's
 * silu(gate) * up feeding the down GEMM. A decode step and a prefill pass lint clean. */
TEST(a_qwen4exp_gguf_serves_iq4_xs_experts_as_stored) {
    static const char* keys[] = {
        "gguf_source", "hc_count", "hc_lowrank", "full_attention_interval",
        "partial_rotary_factor", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "output_gate_type", "num_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "ple_layer_ids", "ple_embed_dim",
        "ngram_size", "heads_per_ngram", "eos_token_id", "split_ngram_parts",
        "ple_conv_kernel_size", "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by", "indexer_budget",
        "indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim",
        "rope_parameters.mrope_interleaved", "rope_parameters.mrope_section",
    };
    static const char* vals[] = {
        "1", "4", "256", "4",
        "0.25", "16", "32",
        "128", "128", "4",
        "sigmoid", "256", "8",
        "512", "2", "2048",
        "3", "8", "248044", "1",
        "4", "10000000",
        "512", "2048",
        "4", "4", "128",
        "true", "11 11 10",
    };
    RadModelMeta meta{};
    meta.arch_id     = "qwen4exp";
    meta.name        = "test-qwen4-35b-a3b-gguf-quasar-q4km";
    meta.quant       = "gguf_ftype_7";   /* QUASAR-QAT's files say Q8_0 */
    meta.n_layers    = 4;
    meta.n_embd      = 2048;
    meta.n_head      = 16;
    meta.n_head_kv   = 2;
    meta.head_dim    = 256;
    meta.n_ff        = 512;
    meta.n_vocab     = 248320;
    meta.n_ctx_train = 1048576;
    meta.rms_eps     = 1e-6f;
    meta.rope_theta  = 1e7f;
    meta.rope_scale  = 1.0f;
    meta.n_kv        = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key      = keys;
    meta.kv_val      = vals;

    const RadEncoding q8 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    const RadEncoding q4k = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q4_K);
    const RadEncoding q6 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q6_K);
    const RadEncoding xs = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_IQ4_XS);
    RadBuilder b;
    b.encs_after_map = true;     /* a GGUF is asked through the name maps */
    /* First key a name contains wins: layer 1's gates before every other layer's. */
    b.encs = {
        { "blk.1.ffn_gate_exps", q4k },   { "ffn_gate_exps", xs },      { "ffn_up_exps", xs },
        { "ffn_gate_up_exps", xs },       { "ffn_down_exps", q4k },
        { "attn_qkv_gate", q8 },          { "down_inject", rad_enc_plain(RAD_BF16) },
        { "ssm_beta_alpha", rad_enc_plain(RAD_F32) },
        { "ssm_inz", q8 },                { "ssm_out", q8 },            { "attn_qg", q8 },
        { "attn_k.", q8 },                { "attn_v.", q8 },            { "attn_output", q8 },
        { "ffn_gate_up_shexp", q8 },      { "ffn_down_shexp", q8 },
        { "ple_key", q8 },                { "ple_value", q8 },          { "ple_ngram", q8 },
        { "token_embd", q6 },             { "output.weight", q6 },
    };
    RadBuildCtx build = build_ctx(0, 1);
    build.max_tok = 64; build.max_seqs = 2; build.max_spec = 0; build.max_ctx = 65536;
    REQUIRE_EQ(gguf_exact_qwen4::declare(&b, &meta, &build), RAD_OK);

    /* Layer 1 apart (a q4_K gate, an iq4_xs up), the others fused at iq4_xs. */
    int gate = 0, up = 0, fused1 = 0;
    for (const RecWeight& w : b.weights) {
        if (w.name.rfind("blk.1.ffn_gate_exps.", 0) == 0) {
            ++gate;
            CHECK_EQ(w.d.dtype, (uint32_t)RAD_U4);
            CHECK_EQ(w.d.shape[0], (int64_t)512);
            CHECK_EQ(w.d.group.slot, 0);
        } else if (w.name.rfind("blk.1.ffn_up_exps.", 0) == 0) {
            ++up;
            CHECK_EQ(w.d.dtype, (uint32_t)RAD_U4);
            CHECK_EQ(w.d.shape[0], (int64_t)512);
            CHECK_EQ(w.d.group.slot, 1);
        } else if (w.name.rfind("blk.1.ffn_down_exps.", 0) == 0) {
            CHECK_EQ(w.d.group.slot, 2);
        } else if (w.name.rfind("blk.1.ffn_gate_up_exps.", 0) == 0) {
            ++fused1;
        }
    }
    CHECK_EQ(gate, 256);
    CHECK_EQ(up, 256);
    CHECK_EQ(fused1, 0);
    for (const char* n : { "blk.0.ffn_gate_up_exps.7.weight", "blk.3.ffn_gate_up_exps.255.weight" }) {
        const RecWeight* w = find_w(b, n);
        REQUIRE(w != nullptr);
        CHECK_EQ(w->d.shape[0], (int64_t)1024);
        CHECK_EQ(w->d.dtype, (uint32_t)RAD_U4);
    }
    CHECK(find_w(b, "blk.0.ffn_gate_exps.7.weight") == nullptr);
    std::map<std::string, int> moe;
    for (const RecOp& o : b.ops)
        if (o.op == "moe_gemm_ggml")
            moe[pstr(&o, "type") + " N=" + std::to_string(pint(&o, "N"))] += 1;
    CHECK_EQ(moe["iq4_xs N=1024"], 3);   /* layers 0, 2 and 3's gate_up */
    CHECK_EQ(moe["q4_K N=512"], 1);      /* layer 1's gates */
    CHECK_EQ(moe["iq4_xs N=512"], 1);    /* layer 1's ups */
    CHECK_EQ(moe["q4_K N=2048"], 4);     /* every down */
    CHECK_EQ(moe.size(), (size_t)4);
    const gguf_exact_qwen4::Layer& l1 = gguf_exact_qwen4::g_model[0].layers[1];
    REQUIRE(l1.mlp.gu_apart);
    CHECK(!gguf_exact_qwen4::g_model[0].layers[0].mlp.gu_apart);
    CHECK(!gguf_exact_qwen4::g_model[0].layers[2].mlp.gu_apart);
    const RecOp* gu = b.op_of(l1.mlp.op_gu);
    const RecOp* upo = b.op_of(l1.mlp.op_up);
    REQUIRE(gu != nullptr);
    REQUIRE(upo != nullptr);
    CHECK_EQ(pstr(gu, "type"), std::string("q4_K"));
    CHECK_EQ(pstr(upo, "type"), std::string("iq4_xs"));
    const RecOp* act = b.op_of(l1.mlp.op_act);
    REQUIRE(act != nullptr);
    CHECK_EQ(act->op, std::string("act_mul"));
    CHECK_EQ(pstr(act, "act"), std::string("silu"));

    /* A decode step (layer 1's gate, up and product in order) and a prefill pass. */
    auto k = kit(b, { 1 }, {});
    auto v = run_passes(b, gguf_exact_qwen4::step, { k.get() });
    CHECK_PASSES(b, v);
    std::vector<size_t> at;
    for (size_t i = 0; i < v[0]->issues.size(); ++i) {
        const rad_op o = v[0]->issues[i].op;
        if (o == l1.mlp.op_gu || o == l1.mlp.op_up || o == l1.mlp.op_act) at.push_back(i);
    }
    REQUIRE_EQ(at.size(), (size_t)3);
    CHECK_EQ(v[0]->issues[at[0]].op, l1.mlp.op_gu);
    CHECK_EQ(v[0]->issues[at[1]].op, l1.mlp.op_up);
    CHECK_EQ(v[0]->issues[at[2]].op, l1.mlp.op_act);
    auto kp = kit(b, {}, { 64 }, 100);
    auto vp = run_passes(b, gguf_exact_qwen4::step, { kp.get() });
    CHECK_PASSES(b, vp);
}

/* llama.cpp's Q4_K_M .. Q6_K files of Qwen4-35B-A3B (lmstudio's, mradermacher's, LeanQwen's) keep
 * ssm_out in a K-quant, whose 256-value blocks span two 128-wide value heads, so the reader keeps
 * it in llama.cpp's tiled head order as ssm_tiled_out (core/format/checkpoint.cpp). The delta net
 * then puts the gated norm's output into that order -- unit_transpose over 16 key heads of 2 value
 * heads of 128, gdn_o into gdn_o_tiled -- and the out projection is gemm_nt_ggml at q4_K over
 * gdn_o_tiled, the file's blocks as stored. A layer whose ssm_out is Q8_0 (blk.2 here, as a file
 * mixing types by layer has) keeps the grouped path: no transposition, ssm_out over gdn_o.
 * Decode, prefill and mixed steps lint clean. */
TEST(a_qwen4exp_gguf_reads_a_k_quant_ssm_out_in_llama_cpp_head_order) {
    static const char* keys[] = {
        "gguf_source", "hc_count", "hc_lowrank", "full_attention_interval",
        "partial_rotary_factor", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "output_gate_type", "num_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "ple_layer_ids", "ple_embed_dim",
        "ngram_size", "heads_per_ngram", "eos_token_id", "split_ngram_parts",
        "ple_conv_kernel_size", "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by", "indexer_budget",
        "indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim",
        "rope_parameters.mrope_interleaved", "rope_parameters.mrope_section",
    };
    static const char* vals[] = {
        "1", "4", "256", "4",
        "0.25", "16", "32",
        "128", "128", "4",
        "sigmoid", "256", "8",
        "512", "2", "2048",
        "3", "8", "248044", "1",
        "4", "10000000",
        "512", "2048",
        "4", "4", "128",
        "true", "11 11 10",
    };
    RadModelMeta meta{};
    meta.arch_id     = "qwen4exp";
    meta.name        = "test-qwen4-35b-a3b-gguf-q4km-tiled-out";
    meta.quant       = "gguf_ftype_15";
    meta.n_layers    = 4;
    meta.n_embd      = 2048;
    meta.n_head      = 16;
    meta.n_head_kv   = 2;
    meta.head_dim    = 256;
    meta.n_ff        = 512;
    meta.n_vocab     = 248320;
    meta.n_ctx_train = 1048576;
    meta.rms_eps     = 1e-6f;
    meta.rope_theta  = 1e7f;
    meta.rope_scale  = 1.0f;
    meta.n_kv        = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key      = keys;
    meta.kv_val      = vals;

    const RadEncoding q8 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    const RadEncoding q4k = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q4_K);
    const RadEncoding q6 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q6_K);
    RadBuilder b;
    b.encs_after_map = true;     /* a GGUF is asked through the name maps */
    b.encs = {
        { "ffn_gate_up_exps", q4k },          { "ffn_gate_exps", q4k },     { "ffn_up_exps", q4k },
        { "ffn_down_exps", q6 },
        { "attn_qkv_gate", q8 },              { "down_inject", rad_enc_plain(RAD_BF16) },
        { "ssm_beta_alpha", rad_enc_plain(RAD_F32) },
        { "blk.0.ssm_tiled_out", q4k },       { "blk.1.ssm_tiled_out", q4k },
        /* the source as stock's reader presents such a tensor: f32, in the release's head order */
        { "blk.0.ssm_out", rad_enc_plain(RAD_F32) }, { "blk.1.ssm_out", rad_enc_plain(RAD_F32) },
        { "ssm_inz", q8 },                    { "ssm_out", q8 },            { "attn_qg", q8 },
        { "attn_k.", q8 },                    { "attn_v.", q8 },            { "attn_output", q8 },
        { "ffn_gate_up_shexp", q8 },          { "ffn_down_shexp", q8 },
        { "ple_key", q8 },                    { "ple_value", q8 },          { "ple_ngram", q8 },
        { "token_embd", q8 },                 { "output.weight", q6 },
    };
    RadBuildCtx build = build_ctx(0, 1);
    build.max_tok = 64; build.max_seqs = 2; build.max_ctx = 65536;
    REQUIRE_EQ(gguf_exact_qwen4::declare(&b, &meta, &build), RAD_OK);

    auto buf = [&](rad_buf h) -> std::string {
        return h > 0 && h <= b.bufs.size() ? b.bufs[h - 1].name : std::string("?");
    };
    REQUIRE_EQ(count_op(b, "unit_transpose"), 2);
    for (const RecOp& o : b.ops) {
        if (o.op != "unit_transpose") continue;
        CHECK_EQ(pint(&o, "n"), 128ll);
        CHECK_EQ(pint(&o, "outer"), 16ll);
        CHECK_EQ(pint(&o, "inner"), 2ll);
        CHECK_EQ(pstr(&o, "dtype"), std::string("bf16"));
        REQUIRE_EQ(o.reads.size(), (size_t)1);
        REQUIRE_EQ(o.writes.size(), (size_t)1);
        CHECK_EQ(buf(o.reads[0]), std::string("gdn_o"));
        CHECK_EQ(buf(o.writes[0]), std::string("gdn_o_tiled"));
    }
    /* The projections: the two tiled layers' q4_K over gdn_o_tiled, blk.2's Q8_0 over gdn_o. */
    int tiled = 0, grouped = 0;
    for (const RecOp& o : b.ops) {
        if (o.op != "gemm_nt_ggml" || o.w.empty() || o.reads.empty()) continue;
        const std::string& wn = b.weights[o.w[0] - 1].name;
        if (wn.find("ssm_tiled_out") != std::string::npos) {
            ++tiled;
            CHECK_EQ(pstr(&o, "type"), std::string("q4_K"));
            CHECK_EQ(pint(&o, "K"), 4096ll);
            CHECK_EQ(buf(o.reads[0]), std::string("gdn_o_tiled"));
        } else if (wn.find("ssm_out") != std::string::npos) {
            ++grouped;
            CHECK_EQ(wn, std::string("blk.2.ssm_out.weight"));
            CHECK_EQ(pstr(&o, "type"), std::string("q8_0"));
            CHECK_EQ(buf(o.reads[0]), std::string("gdn_o"));
        }
    }
    CHECK_EQ(tiled, 2);
    CHECK_EQ(grouped, 1);
    for (int l = 0; l < 3; ++l) {
        const std::string t = "blk." + std::to_string(l) + ".ssm_tiled_out.weight";
        const std::string g = "blk." + std::to_string(l) + ".ssm_out.weight";
        CHECK_EQ(find_w(b, t) != nullptr, l < 2);
        CHECK_EQ(find_w(b, g) != nullptr, l == 2);
    }
    const RecWeight* w0 = find_w(b, "blk.0.ssm_tiled_out.weight");
    REQUIRE(w0 != nullptr);
    /* mapped from the tensor the reader has; the importer answers for the tiled name */
    for (const RecMap& mp : b.maps)
        if (mp.declared == "blk.0.ssm_tiled_out.weight")
            CHECK_EQ(mp.src[0], std::string("blk.0.ssm_out.weight"));
    CHECK_EQ(w0->d.dtype, rad_enc_plane(&q4k, "codes")->dtype);
    CHECK_EQ(w0->d.shape[0], (int64_t)2048);
    CHECK_EQ(w0->d.shape[1], (int64_t)4096);

    auto dk = kit(b, { 1 }, {});
    auto dv = run_passes(b, gguf_exact_qwen4::step, { dk.get() });
    CHECK_PASSES(b, dv);
    auto pk = kit(b, {}, { 8 });
    auto pv = run_passes(b, gguf_exact_qwen4::step, { pk.get() });
    CHECK_PASSES(b, pv);
    auto mk = kit(b, { 1 }, { 6 }, 12);
    auto mv = run_passes(b, gguf_exact_qwen4::step, { mk.get() });
    CHECK_PASSES(b, mv);
    /* Each tiled projection is issued right behind its layer's transposition, over the same
     * rows. */
    for (const auto* v : { &dv, &pv, &mv }) {
        const RadCtx& c = *(*v)[0];
        int tiles = 0, behind = 0;
        for (size_t i = 0; i < c.issues.size(); ++i) {
            const RecOp* o = b.op_of(c.issues[i].op);
            if (!o) continue;
            tiles += o->op == "unit_transpose";
            if (o->op != "gemm_nt_ggml" || o->w.empty() ||
                b.weights[o->w[0] - 1].name.find("ssm_tiled_out") == std::string::npos)
                continue;
            const RecOp* p = i > 0 ? b.op_of(c.issues[i - 1].op) : nullptr;
            behind += p && p->op == "unit_transpose" && c.issues[i - 1].n == c.issues[i].n;
        }
        CHECK_EQ(tiles, 2);
        CHECK_EQ(behind, 2);
    }
}

/* Unsloth's Qwen3.8-Flash-Next UD-Q4_K_XL as the reader gives it (four split files and the MTP file
 * added): 48 layers of 2560 (12 full-attention, 36 delta nets of 16 key and 48 value heads of 128),
 * 512 experts of 640 at top 10, a 640 shared expert, four connections of rank 320, the QSA indexer,
 * PLE at layer 1 with an iq4_nl table of 320,001,536 rows of 160, and the MTP block blk.48. llama.cpp's
 * separate spellings (attn_qkv and attn_gate, ssm_alpha and ssm_beta, hc_*_down and hc_*_inject). The
 * down experts are q5_1 but in layers 2, 4, 30, 46 and 47 (q8_0), gates and ups q4_K but layer 2's
 * (q5_K); the MTP block's experts q8_0. Every routed GEMM reads its type as stored (moe_gemm_ggml),
 * the q5_1 downs at K = 640; decode, prefill and mixed steps lint clean at max_spec 0 (no head) and 2
 * (the head declared, its experts q8_0). */
TEST(a_qwen4exp_gguf_at_the_flash_next_geometry_lints_clean) {
    static const char* keys[] = {
        "gguf_source", "hc_count", "hc_lowrank", "full_attention_interval",
        "partial_rotary_factor", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "output_gate_type", "num_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "ple_layer_ids", "ple_embed_dim",
        "ngram_size", "heads_per_ngram", "eos_token_id", "split_ngram_parts",
        "ple_conv_kernel_size", "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by", "indexer_budget",
        "indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim",
        "rope_parameters.mrope_interleaved", "rope_parameters.mrope_section",
        "mtp_num_hidden_layers",
    };
    static const char* vals[] = {
        "1", "4", "320", "4",
        "0.25", "16", "48",
        "128", "128", "4",
        "sigmoid", "512", "10",
        "640", "2", "2560",
        "3", "8", "248044", "1",
        "4", "20000003",
        "128", "2048",
        "4", "4", "128",
        "true", "11 11 10",
        "1",
    };
    RadModelMeta meta{};
    meta.arch_id     = "qwen4exp";
    meta.name        = "test-qwen3.8-flash-next-gguf";
    meta.quant       = "gguf_ftype_15";
    meta.n_layers    = 48;
    meta.n_embd      = 2560;
    meta.n_head      = 24;
    meta.n_head_kv   = 2;
    meta.head_dim    = 256;
    meta.n_ff        = 640;
    meta.n_vocab     = 248320;
    meta.n_ctx_train = 262144;
    meta.rms_eps     = 1e-6f;
    meta.rope_theta  = 1e7f;
    meta.rope_scale  = 1.0f;
    meta.n_kv        = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key      = keys;
    meta.kv_val      = vals;

    const RadEncoding q8 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    const RadEncoding q51 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q5_1);
    const RadEncoding q4k = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q4_K);
    const RadEncoding q5k = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q5_K);
    const RadEncoding nl = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_IQ4_NL);
    for (const int spec : { 0, 2 }) {
        RadBuilder b;
        /* First key a name contains wins: the MTP block's and the odd layers' before the rest. */
        b.encs = {
            { "blk.48.ffn_gate_up_exps", q8 }, { "blk.48.ffn_gate_exps", q8 }, { "blk.48.ffn_up_exps", q8 },
            { "blk.48.ffn_down_exps", q8 },
            { "blk.2.ffn_gate_up_exps", q5k }, { "blk.2.ffn_gate_exps", q5k }, { "blk.2.ffn_up_exps", q5k },
            { "blk.2.ffn_down_exps", q8 },     { "blk.4.ffn_down_exps", q8 },  { "blk.30.ffn_down_exps", q8 },
            { "blk.46.ffn_down_exps", q8 },    { "blk.47.ffn_down_exps", q8 },
            { "ffn_gate_up_exps", q4k },       { "ffn_gate_exps", q4k },       { "ffn_up_exps", q4k },
            { "ffn_down_exps", q51 },
            { "ssm_inz", q8 },                 { "ssm_out", q8 },              { "attn_qg", q8 },
            { "attn_k.", q8 },                 { "attn_v.", q8 },              { "attn_output", q8 },
            { "ffn_gate_up_shexp", q8 },       { "ffn_down_shexp", q8 },
            { "ple_key", q8 },                 { "ple_value", q8 },            { "ple_ngram", nl },
            { "token_embd", q8 },              { "output.weight", q8 },
        };
        RadBuildCtx build = spec_ctx(0, 1, spec);
        build.max_ctx = 65536;
        REQUIRE_EQ(gguf_exact_qwen4::declare(&b, &meta, &build), RAD_OK);
        CHECK_EQ(gguf_exact_qwen4::g_model[0].have_mtp, spec > 0);

        const RecWeight* ple = find_w(b, "blk.1.ple_ngram.weight");
        REQUIRE(ple != nullptr);
        CHECK_EQ(ple->d.shape[0], (int64_t)320001536);
        CHECK_EQ(ple->d.shape[1], (int64_t)160);

        std::map<std::string, int> moe;
        for (const RecOp& o : b.ops)
            if (o.op == "moe_gemm_ggml")
                moe[pstr(&o, "type") + " N=" + std::to_string(pint(&o, "N")) + " K=" + std::to_string(pint(&o, "K"))] += 1;
        const size_t kinds = moe.size();
        if (kinds != (size_t)(spec ? 5 : 4))
            for (const auto& [k, n] : moe) fprintf(stderr, "    moe_gemm_ggml %s: %d\n", k.c_str(), n);
        CHECK_EQ(kinds, (size_t)(spec ? 5 : 4));
        CHECK_EQ(moe["q5_1 N=2560 K=640"], 43);              /* the q5_1 downs */
        CHECK_EQ(moe["q8_0 N=2560 K=640"], 5 + (spec ? 1 : 0));   /* the q8_0 downs (and the head's) */
        CHECK_EQ(moe["q4_K N=1280 K=2560"], 47);             /* the fused gate_up */
        CHECK_EQ(moe["q5_K N=1280 K=2560"], 1);              /* layer 2's */
        CHECK_EQ(moe["q8_0 N=1280 K=2560"], spec ? 1 : 0);   /* the head's */

        const auto dec = kit(b, { 1, 1, 1, 1 }, {});
        const auto pre = kit(b, {}, { 32, 32 });
        const auto mix = kit(b, { 1, 1 }, { 6 }, 12);
        for (const Kit* k : { dec.get(), pre.get(), mix.get() }) {
            const auto v = run_passes(b, gguf_exact_qwen4::step, { k });
            CHECK_PASSES(b, v);
        }
    }
}

/* ukisai's Swift 1.5 Qwen3.8-Flash-Next Q4_K_M (a fine-tune of Flash-Next, three split files) with the
 * base model's MTP file added, as the reader and rad-convert give it: Flash-Next's geometry with
 * llama.cpp's Q4_K_M mix, where every row that is not whole 256-value blocks fell back from q4_K to
 * q5_0 (and from q6_K to q8_0): the down experts are q5_0 but in 24 layers (0-5, every third from 8,
 * 42-47: q8_0), gates and ups q4_K, the n-gram table q5_0 (i5 codes, a scale per 32), token_embd
 * q4_K, output q6_K, the shared experts q8_0 or q6_K, ssm_out q8_0 or q4_K (kept in llama.cpp's
 * tiled order as ssm_tiled_out where its blocks span two value heads), attn_q q4_K or q6_K,
 * attn_output q5_K. Its delta nets' attn_qkv (q6_K) and attn_gate (q4_K) cannot join as one block
 * weight, so ssm_inz is the bf16 rad-convert's --quant cast gives (plain here). At max_spec 0 and
 * 2: every routed GEMM reads its stored type, the q5_0 downs at K = 640; decode, prefill and mixed
 * steps lint clean. */
TEST(a_qwen4exp_gguf_at_swift_1_5_flash_next_q4_k_m_lints_clean) {
    static const char* keys[] = {
        "gguf_source", "hc_count", "hc_lowrank", "full_attention_interval",
        "partial_rotary_factor", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "output_gate_type", "num_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "ple_layer_ids", "ple_embed_dim",
        "ngram_size", "heads_per_ngram", "eos_token_id", "split_ngram_parts",
        "ple_conv_kernel_size", "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by", "indexer_budget",
        "indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim",
        "rope_parameters.mrope_interleaved", "rope_parameters.mrope_section",
        "mtp_num_hidden_layers",
    };
    static const char* vals[] = {
        "1", "4", "320", "4",
        "0.25", "16", "48",
        "128", "128", "4",
        "sigmoid", "512", "10",
        "640", "2", "2560",
        "3", "8", "248044", "1",
        "4", "20000003",
        "128", "2048",
        "4", "4", "128",
        "true", "11 11 10",
        "1",
    };
    RadModelMeta meta{};
    meta.arch_id     = "qwen4exp";
    meta.name        = "test-swift-1.5-flash-next-q4km";
    meta.quant       = "gguf_ftype_15";
    meta.n_layers    = 48;
    meta.n_embd      = 2560;
    meta.n_head      = 24;
    meta.n_head_kv   = 2;
    meta.head_dim    = 256;
    meta.n_ff        = 640;
    meta.n_vocab     = 248320;
    meta.n_ctx_train = 262144;
    meta.rms_eps     = 1e-6f;
    meta.rope_theta  = 1e7f;
    meta.rope_scale  = 1.0f;
    meta.n_kv        = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key      = keys;
    meta.kv_val      = vals;

    using namespace lq::ggml;
    const RadEncoding q8 = encoding_of(GGML_TYPE_Q8_0), q50 = encoding_of(GGML_TYPE_Q5_0);
    const RadEncoding q4k = encoding_of(GGML_TYPE_Q4_K), q5k = encoding_of(GGML_TYPE_Q5_K);
    const RadEncoding q6k = encoding_of(GGML_TYPE_Q6_K);
    /* The q8_0 down layers (Q4_K_M's "more bits" layers), the delta nets whose ssm_out is q4_K,
     * the full-attention layers whose attn_q is q6_K and the layers whose shared experts are q8_0,
     * as the three files' headers list them; every other layer's as the general rule below says. */
    const std::vector<int> down8 = { 0, 1, 2, 3, 4, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41,
                                     42, 43, 44, 45, 46, 47 };
    const std::vector<int> out4k = { 5, 6, 9, 10, 13, 14, 17, 18, 21, 22, 25, 26, 29, 30, 33, 34,
                                     37, 38 };
    const std::vector<int> q6 = { 3, 15, 27, 39, 43, 47 };
    std::vector<int> sh8 = { 0, 1, 2, 3, 4, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41,
                             42, 43, 44, 45, 46, 47 };
    for (const int spec : { 0, 2 }) {
        RadBuilder b;
        b.encs_after_map = true;     /* a GGUF is asked through the name maps */
        /* First key a name contains wins: the MTP block's and the listed layers' before the rest. */
        b.encs = {
            { "blk.48.ffn_gate_up_exps", q8 }, { "blk.48.ffn_gate_exps", q8 }, { "blk.48.ffn_up_exps", q8 },
            { "blk.48.ffn_down_exps", q8 },    { "blk.48.attn_qg", q8 },       { "blk.48.attn_output", q8 },
            { "blk.48.ffn_gate_up_shexp", q8 },
        };
        for (int l : down8) b.encs.push_back({ "blk." + std::to_string(l) + ".ffn_down_exps", q8 });
        for (int l : out4k) b.encs.push_back({ "blk." + std::to_string(l) + ".ssm_tiled_out", q4k });
        for (int l : out4k) b.encs.push_back({ "blk." + std::to_string(l) + ".ssm_out", rad_enc_plain(RAD_F32) });
        for (int l : q6) b.encs.push_back({ "blk." + std::to_string(l) + ".attn_qg", q6k });
        for (int l : sh8) b.encs.push_back({ "blk." + std::to_string(l) + ".ffn_gate_up_shexp", q8 });
        const std::vector<std::pair<std::string, RadEncoding>> rest = {
            { "ffn_gate_up_exps", q4k }, { "ffn_gate_exps", q4k }, { "ffn_up_exps", q4k },
            { "ffn_down_exps", q50 },
            { "ssm_out", q8 },           { "attn_qg", q4k },       { "attn_k.", q8 },
            { "attn_v.", q8 },           { "attn_output", q5k },   { "ffn_gate_up_shexp", q6k },
            { "ffn_down_shexp", q8 },    { "ple_key", q4k },       { "ple_value", q4k },
            { "ple_ngram", q50 },        { "token_embd", q4k },    { "output.weight", q6k },
        };
        b.encs.insert(b.encs.end(), rest.begin(), rest.end());
        RadBuildCtx build = spec_ctx(0, 1, spec);
        build.max_ctx = 65536;
        REQUIRE_EQ(gguf_exact_qwen4::declare(&b, &meta, &build), RAD_OK);
        CHECK_EQ(gguf_exact_qwen4::g_model[0].have_mtp, spec > 0);

        const RecWeight* ple = find_w(b, "blk.1.ple_ngram.weight");
        REQUIRE(ple != nullptr);
        CHECK_EQ(ple->d.shape[0], (int64_t)320001536);
        CHECK_EQ(ple->d.shape[1], (int64_t)160);
        /* The table's codes are q5_0's i5, gathered by embed_lookup_planes. */
        int gathers = 0;
        for (const RecOp& o : b.ops)
            if (o.op == "embed_lookup_planes") {
                ++gathers;
                /* stated only for packed codes: it is what picks the pack's row (ggx_schemas.h) */
                CHECK_EQ(pint(&o, "vocab_offset"), 0ll);
            }
        CHECK(gathers >= 1);
        CHECK(find_w(b, "blk.5.ssm_tiled_out.weight") != nullptr);
        CHECK(find_w(b, "blk.4.ssm_tiled_out.weight") == nullptr);
        CHECK(find_w(b, "blk.41.ssm_tiled_out.weight") == nullptr);

        std::map<std::string, int> moe;
        for (const RecOp& o : b.ops)
            if (o.op == "moe_gemm_ggml")
                moe[pstr(&o, "type") + " N=" + std::to_string(pint(&o, "N")) + " K=" + std::to_string(pint(&o, "K"))] += 1;
        const size_t kinds = moe.size();
        if (kinds != (size_t)(spec ? 4 : 3))
            for (const auto& [k, n] : moe) fprintf(stderr, "    moe_gemm_ggml %s: %d\n", k.c_str(), n);
        CHECK_EQ(kinds, (size_t)(spec ? 4 : 3));
        CHECK_EQ(moe["q5_0 N=2560 K=640"], 24);              /* the q5_0 downs */
        CHECK_EQ(moe["q8_0 N=2560 K=640"], 24 + (spec ? 1 : 0));  /* the q8_0 downs (and the head's) */
        CHECK_EQ(moe["q4_K N=1280 K=2560"], 48);             /* the fused gate_up */
        CHECK_EQ(moe["q8_0 N=1280 K=2560"], spec ? 1 : 0);   /* the head's */

        const auto dec = kit(b, { 1, 1, 1, 1 }, {});
        const auto pre = kit(b, {}, { 32, 32 });
        const auto mix = kit(b, { 1, 1 }, { 6 }, 12);
        for (const Kit* k : { dec.get(), pre.get(), mix.get() }) {
            const auto v = run_passes(b, gguf_exact_qwen4::step, { k });
            CHECK_PASSES(b, v);
        }
    }
}

/* A plain indexer projection is read as bf16 only: an f32 one, as LeanQwen-35B-A3B's GGUFs keep
 * indexer.q_proj and k_proj, is refused at declare by name, which is why
 * qwen4exp-gguf-native.recipe casts qsa_qk to bf16. */
TEST(a_plain_f32_indexer_is_refused_by_name) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx c = qwen4exp_ctx(0, 1, 2048, 8, 3, 200000);
    RadBuilder b;
    b.encs_after_map = true;     /* a GGUF is asked through the name maps */
    b.encs = { { "qsa_qk", rad_enc_plain(RAD_F32) } };
    int rc = RAD_OK;
    const std::string log = stderr_of([&] { rc = gguf_exact_qwen4::declare(&b, &meta, &c); });
    CHECK_EQ(rc, (int)RAD_E_DTYPE);
    CHECK(log.find(".qsa_qk.weight' is f32, which this model's linears do not read") !=
          std::string::npos);
}

/* A DFlash2 drafter merged beside a GGUF target (rad-convert --draft-model over a GGUF), whose
 * token table and head are imported as their Q8_0 blocks' planes:
 *   - the query block embeds by embed_lookup_ggml at q8_0, the table read as the trunk reads it
 *     (embed_lookup over those planes has no card kernel);
 *   - no logit_rerank is declared over the Q8_0 head, which no logit_rerank kernel reads: the
 *     candidates are the draft head's own top-K.
 * An int8 head (i8, a bf16 scale a 128 of K) over a plain table keeps both as they were: the
 * plain lookup and the rerank. Each declares and lints clean through a verify and the drafter's
 * context and query passes, the query pass issuing the drafter's lookup. */
TEST(a_qwen4exp_drafter_reads_a_gguf_table_as_stored_and_reranks_only_a_head_it_can_read) {
    const RadEncoding q8 = lq::ggml::encoding_of(lq::ggml::GGML_TYPE_Q8_0);
    for (const bool gguf : { true, false }) {
        MetaKV mk = with_dflash2(MetaKV(qwen4exp_meta()));
        RadBuilder b;
        b.encs_after_map = true;     /* a GGUF is asked through the name maps */
        /* The fake matches by substring, first key first: the attention outputs (the trunk's and
         * the drafter's) stay plain bf16 before "output.weight" names the head. */
        const RadEncoding bf = rad_enc_plain(RAD_BF16);
        if (gguf)
            b.encs = { { "attn_output", bf }, { "token_embd", q8 }, { "output.weight", q8 } };
        else
            b.encs = { { "attn_output", bf },
                       { "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) } };
        declare_qwen4exp(b, *mk.meta(), 0, 1, 64, 4, 7, 200000);
        const gguf_exact_qwen4::Model& m = gguf_exact_qwen4::g_model[0];
        REQUIRE(m.have_df);
        const RecOp* e = b.op_of(m.df.op_embed);
        REQUIRE(e != nullptr);
        if (gguf) {
            CHECK_EQ(e->op, std::string("embed_lookup_ggml"));
            CHECK_EQ(pstr(e, "type"), std::string("q8_0"));
            CHECK_EQ(count_op(b, "embed_lookup"), 0);
            CHECK_EQ(count_op(b, "logit_rerank"), 0);
            CHECK_EQ(m.df.w_lm, (rad_weight)0);
        } else {
            CHECK_EQ(e->op, std::string("embed_lookup"));
            CHECK_EQ(count_op(b, "embed_lookup_ggml"), 0);
            CHECK_EQ(count_op(b, "logit_rerank"), 1);
            CHECK_EQ(m.df.w_lm, m.w_lm_head);
        }
        auto k_ver = kit(b, { 8 }, {});
        auto k_ctx = context_pass(b, *k_ver);
        auto k_qry = query_pass(b, 1, 8, 7);
        const auto v = run_passes(b, gguf_exact_qwen4::step, { k_ver.get(), k_ctx.get(), k_qry.get() });
        CHECK_PASSES(b, v);
        int n_embed = 0;
        for (const auto& c : v)
            for (const RecIssue& is : c->issues)
                if (is.op == m.df.op_embed) ++n_embed;
        CHECK_EQ(n_embed, 1);
    }
}

/* Unsloth's Qwen4-35B-A3B UD-Q4_K_XL (41 blocks, the last the MTP head's) as stock 2.14.0's
 * rad-convert presents it with the pack's recipe: every encoding is the one `rad-convert --plan-only`
 * answered for the real file on 2.13.0. Nothing is fused, in the trunk or in the head (the reader
 * cuts both). A container of the pack's 2.13.0 release holds the head's connections with their
 * [down|inject] whole; it is served from the one matrix's two runs of rows. */
TEST(qwen4_35b_a3b_ud_q4_k_xl_as_stock_converts_it_lints_clean) {
    static const char* keys[] = {
        "gguf_source", "hc_count", "hc_lowrank", "full_attention_interval",
        "partial_rotary_factor", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "output_gate_type", "num_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "ple_layer_ids", "ple_embed_dim",
        "ngram_size", "heads_per_ngram", "eos_token_id", "split_ngram_parts",
        "ple_conv_kernel_size", "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by", "indexer_budget",
        "indexer_compress_ratio", "indexer_n_heads", "indexer_head_dim",
        "rope_parameters.mrope_interleaved", "rope_parameters.mrope_section",
        "mtp_num_hidden_layers",
    };
    static const char* vals[] = {
        "1", "4", "256", "4",
        "0.25", "16", "32",
        "128", "128", "4",
        "sigmoid", "256", "8",
        "512", "2", "2048",
        "3", "8", "248044", "1",
        "4", "10000000",
        "512", "2048",
        "4", "4", "128",
        "true", "11 11 10",
        "1",
    };
    RadModelMeta meta{};
    meta.arch_id     = "qwen4exp";
    meta.name        = "test-qwen4-35b-a3b-gguf";
    meta.quant       = "gguf_exact";
    meta.n_layers    = 40;
    meta.n_embd      = 2048;
    meta.n_head      = 16;
    meta.n_head_kv   = 2;
    meta.head_dim    = 256;
    meta.n_ff        = 512;
    meta.n_vocab     = 248320;
    meta.n_ctx_train = 1048576;
    meta.rms_eps     = 1e-6f;
    meta.rope_theta  = 1e7f;
    meta.rope_scale  = 1.0f;
    meta.n_kv        = (int)(sizeof(keys) / sizeof(keys[0]));
    meta.kv_key      = keys;
    meta.kv_val      = vals;

    using namespace lq::ggml;
    const RadEncoding q8 = encoding_of(GGML_TYPE_Q8_0), q6 = encoding_of(GGML_TYPE_Q6_K),
                      q5 = encoding_of(GGML_TYPE_Q5_K), q4 = encoding_of(GGML_TYPE_Q4_K),
                      nl = encoding_of(GGML_TYPE_IQ4_NL), bf = rad_enc_plain(RAD_BF16);
    struct Form { int spec; bool whole; };
    for (const auto& [spec, whole] : { Form{ 0, false }, Form{ 2, false }, Form{ 2, true } }) {
        RadBuilder b;
        b.encs_after_map = true;     /* a GGUF is asked through the name maps */
        if (whole)
            for (const char* n : { "mtp.attn_hc_down_inject.weight", "mtp.ffn_hc_down_inject.weight" }) {
                RecMap held;
                held.declared = n;
                b.maps.push_back(held);
            }
        auto put = [&](const std::string& k, const RadEncoding& e) { b.encs.push_back({ k, e }); };
        put("_hc_down", bf); put("_hc_inject", bf); put("_hc_up", bf);
        put("mtp.fc_", bf);  put("ssm_ab", bf);     put("ple_", bf);   put("qsa_qk", bf);
        for (int l = 0; l < 41; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const RadEncoding& up = l >= 24 ? q5 : q4;
            const RadEncoding& dn = l <= 15 || l == 40 ? q5 : q6;
            put(p + "ffn_gate_up_exps", up); put(p + "ffn_gate_exps", up); put(p + "ffn_up_exps", up);
            put(p + "ffn_down_exps", dn);
            for (const char* t : { "attn_qg", "attn_q.", "attn_k.", "attn_v.", "attn_output.", "ffn_gate_up_shexp",
                                   "ffn_up_shexp", "ffn_down_shexp" })
                put(p + t, l == 40 ? q5 : q8);
        }
        put("ssm_inz", q8); put("ssm_out", q8);
        put("token_embd", nl); put("output.weight", q6);
        /* before the "ple_" rule: the table alone is in blocks */
        b.encs.insert(b.encs.begin(), { "ple_ngram", q8 });

        RadBuildCtx build = spec_ctx(0, 1, spec);
        build.max_ctx = 262144;
        REQUIRE_EQ(gguf_exact_qwen4::declare(&b, &meta, &build), RAD_OK);
        CHECK_EQ(gguf_exact_qwen4::g_model[0].have_mtp, spec > 0);

        const RecWeight* ple = find_w(b, "blk.1.ple_ngram.weight");
        REQUIRE(ple != nullptr);
        CHECK_EQ(ple->d.shape[0], (int64_t)160003584);
        CHECK_EQ(ple->d.shape[1], (int64_t)128);
        const RecWeight* emb = find_w(b, "token_embd.weight");
        REQUIRE(emb != nullptr);
        CHECK_EQ(emb->d.dtype, rad_enc_plane(&nl, "codes")->dtype);

        std::map<std::string, int> moe;
        for (const RecOp& o : b.ops)
            if (o.op == "moe_gemm_ggml")
                moe[pstr(&o, "type") + " N=" + std::to_string(pint(&o, "N")) + " K=" + std::to_string(pint(&o, "K"))] += 1;
        CHECK_EQ(moe["q4_K N=1024 K=2048"], 24);
        CHECK_EQ(moe["q5_K N=1024 K=2048"], 16 + (spec ? 1 : 0));
        CHECK_EQ(moe["q5_K N=2048 K=512"], 16 + (spec ? 1 : 0));
        CHECK_EQ(moe["q6_K N=2048 K=512"], 24);
        CHECK_EQ(count_op(b, "unit_transpose"), 0);

        const RecWeight* di = find_w(b, "mtp.attn_hc_down_inject.weight");
        CHECK_EQ(di != nullptr, whole);
        if (di) CHECK_EQ(di->d.shape[0], (int64_t)260);
        const RecWeight *dn = find_w(b, "mtp.attn_hc_down.weight"), *in = find_w(b, "mtp.attn_hc_inject.weight");
        CHECK_EQ(dn != nullptr && in != nullptr, spec > 0 && !whole);
        if (dn && in) {
            CHECK_EQ(dn->d.shape[0], (int64_t)256);
            CHECK_EQ(in->d.shape[0], (int64_t)4);
        }
        const auto dec = kit(b, { 1, 1, 1, 1 }, {});
        const auto pre = kit(b, {}, { 32, 32 });
        const auto mix = kit(b, { 1, 1 }, { 6 }, 12);
        int down = 0, inject = 0;
        auto check = [&](const std::vector<const Kit*>& passes) {
            const auto v = run_passes(b, gguf_exact_qwen4::step, passes);
            CHECK_PASSES(b, v);
            /* A fused matrix is issued as its two runs of rows. */
            for (const auto& c : v)
                for (const RecIssue& is : c->issues)
                    for (const RadOperand& od : is.opd) {
                        if (od.kind != RAD_OPK_WEIGHT || !od.handle ||
                            b.weights[od.handle - 1].name.find("_down_inject") == std::string::npos)
                            continue;
                        CHECK((od.offset == 0 && od.rows == 256) || (od.offset == 256 * 8192 && od.rows == 4));
                        (od.offset ? inject : down) += 1;
                    }
        };
        check({ dec.get() });
        check({ pre.get() });
        check({ mix.get() });
        if (spec) {
            const auto ver = kit(b, { 3, 3 }, {});
            const auto his = history_pass(b, *ver);
            const auto r2 = round_pass(b, 2, 2);      /* round 1 rides on the history pass */
            check({ ver.get(), his.get(), r2.get() });
        }
        CHECK_EQ(down > 0 && inject > 0, whole);
    }
}

RAD_TEST_MAIN()
