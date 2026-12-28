/* ggx_names.h -- from a weight name the pack's architecture plugins declare to the GGUF tensor
 * rows it is made of.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen
 *
 * A quantiser is told only a weight's declared name (abi/rad_quant.h, RadQuantWeight), and the
 * pack's architecture plugins do not declare every weight under its GGUF tensor's name. The rules
 * below are those plugins' (arch/gguf_exact/gguf_exact.cpp, arch/gguf_exact_qwen4/, and the
 * vendored blocks), kept in this one place for the importer and the pack's tests; a name they do
 * not cover resolves to nothing, and the importer then declines the weight:
 *
 *   NAME                                  the tensor of that name, where the file has one
 *   probe.l<N>.qkv                        blk.<N>.attn_qkv.weight        (gguf_exact's probes: the
 *   probe.l<N>.<part>                     blk.<N>.<part>.weight           plugin asks about a tensor
 *   probe.<tensor>                        <tensor>.weight                 through a map of its own)
 *   probe.<name>.weight                   what <name>.weight resolves to
 *   model.embed_tokens.weight             token_embd.weight (gguf_exact's token table of a llama file)
 *   output.weight                         token_embd.weight, in a file with no output.weight
 *   mtp.draft_head.weight                 output.weight (the 2-bit draft head a recipe may make)
 *   blk.<N>.attn_qkv.weight               attn_q | attn_k | attn_v of the layer, row-joined
 *   blk.<N>.ffn_gate_up.weight            ffn_gate | ffn_up, row-joined
 *   blk.<N>.ffn_gate_up_shexp.weight      ffn_gate_shexp | ffn_up_shexp, row-joined
 *   blk.<N>.ssm_inz.weight                attn_qkv | attn_gate, row-joined
 *   <a joined name>.part<i>.weight        the i-th of its tensors
 *   blk.<N>.ffn_{gate,up,down}_exps.<E>.weight   expert E's rows of the layer's stack
 *   blk.<N>.ffn_gate_up_exps.<E>.weight   expert E's gate rows | its up rows
 *   blk.<N>.attn_qg.weight                attn_q (a gated attention's q projection, its gate in it)
 *   blk.<N>.ffn_gate_shexp.weight         ffn_gate_inp_shexp, where the file has that tensor
 *   blk.<N>.ple_ngram.weight              per_layer_token_embd.weight
 *   blk.<N>.ssm_tiled_out.weight          ssm_out in the file's own column order (below)
 *
 * llama. Stock rad-convert (since 2.14.0) presents a llama file as the release's
 * (core/format/checkpoint.cpp, llama_cpp_layouts): under its names, which only the plugin's name
 * maps see, and with the rows of attn_q and attn_k back in the release's rotary order. llama.cpp's
 * converter interleaves each head's two halves, so row h*hd + i*hd/2 + j of the weight is row
 * h*hd + 2j + i of the file, and the same rows are named here.
 *
 * qwen4exp. Stock rad-convert presents this architecture's trunk in the release's layout
 * (core/format/checkpoint.cpp, qwen4exp_layouts), and the same rows are named here: what newer
 * files fuse is cut apart (attn_qkv_gate, ssm_beta_alpha, hc_{attn,ffn}_down_inject, the last in
 * the MTP block behind the trunk too), and the delta
 * net's value heads, which llama.cpp stores tiled over the key heads, are grouped by key head: the
 * value rows of attn_qkv, attn_gate, ssm_conv1d, ssm_alpha and ssm_beta, and the columns of
 * ssm_out. Where a block of ssm_out spans two heads its columns cannot move: ssm_out.weight then
 * resolves to nothing, and ssm_tiled_out.weight is the tensor as the file orders it.
 *
 * A probe `probe.l<N>.*` or `probe.<tensor>` is looked up exactly: whether the file has
 * output.weight or blk.0.attn_qkv.weight is what the plugin is asking.
 */
#pragma once

#include "ggx_gguf.h"

#include <cstdlib>
#include <string>
#include <vector>

namespace ggx {

/* `count` rows of a tensor from row `first`. */
struct Rows {
    const GgufTensor* t = nullptr;
    int64_t           first = 0, count = 0;
};

/* What a weight is made of. */
struct Made {
    std::vector<Rows> rows;                 /* in the weight's row order; empty: nothing */
    /* The columns in units of `unit` values: the converter's unit j is the file's unit from[j].
     * Empty: the file's own order. With `move` the weight is written in the converter's order
     * (whole blocks move); without, in the file's, and only the comparison goes through `from`. */
    int64_t              unit = 0;
    std::vector<int64_t> from;
    bool                 move = false;
};

/* GGUF types whose block is a 256-value super-block: a 128-wide head's columns are half a block. */
inline int64_t type_block(uint32_t t) {
    switch (t) {
        case 0: case 1: case 24: case 25: case 26: case 27: case 28: case 30: return 1;
        case 2: case 3: case 6: case 7: case 8: case 9: case 20: case 39: return 32;
        case 41: return 128;                 /* q1_0 */
        case 42: return 64;                  /* q2_0 */
        default: return 256;
    }
}

namespace detail {

inline bool starts_with(const std::string& s, const char* p) {
    return s.compare(0, std::strlen(p), p) == 0;
}
inline bool ends_with(const std::string& s, const char* p) {
    const size_t n = std::strlen(p);
    return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}

/* "blk.<N>.<rest>" -> N and rest; false for any other name. */
inline bool layer_name(const std::string& s, const char* lead, long long* n, std::string* rest) {
    if (!starts_with(s, lead)) return false;
    const size_t a = std::strlen(lead);
    size_t b = a;
    while (b < s.size() && s[b] >= '0' && s[b] <= '9') ++b;
    if (b == a || b - a > 9 || b >= s.size() || s[b] != '.') return false;
    *n = std::atoll(s.substr(a, b - a).c_str());
    *rest = s.substr(b + 1);
    return true;
}

/* The delta net's heads and the connections' widths, from a qwen4exp file's keys. */
struct Qwen4 {
    bool    on = false;
    int64_t trunk = 0;                       /* layers below this are in the release's layout */
    int64_t mtp = 0;                         /* blocks behind them; of one, the connections are cut */
    int64_t hk = 0, hv = 0, inner = 0, low_rank = 0;
    bool    regroup() const { return hk > 0 && hv > hk && hv % hk == 0 && inner > 0 && inner % hv == 0; }
    /* The file's head at the grouped order's head g. */
    int64_t head(int64_t g) const { const int64_t R = hv / hk; return (g % R) * hk + g / R; }
};
inline Qwen4 qwen4_of(const GgufFile& f) {
    Qwen4 q;
    if (f.architecture() != "qwen4exp") return q;
    q.on = true;
    uint64_t v = 0;
    if (f.get("qwen4exp.block_count", &v)) q.trunk = (int64_t)v;
    if (f.get("qwen4exp.nextn_predict_layers", &v)) q.trunk -= q.mtp = (int64_t)v;
    if (f.get("qwen4exp.ssm.group_count", &v)) q.hk = (int64_t)v;
    if (f.get("qwen4exp.ssm.time_step_rank", &v)) q.hv = (int64_t)v;
    if (f.get("qwen4exp.ssm.inner_size", &v)) q.inner = (int64_t)v;
    if (f.get("qwen4exp.hyper_connection.low_rank", &v)) q.low_rank = (int64_t)v;
    return q;
}

/* The width of a llama file's attention heads and their count in tensor blk.<n>.<part>.weight, for
 * the two parts whose rows the reader puts back in the release's order; 0 for any other. */
inline int64_t llama_heads(const GgufFile& f, const std::string& part, int64_t* hd) {
    if (f.architecture() != "llama" || (part != "attn_q" && part != "attn_k")) return 0;
    uint64_t heads = 0, kv = 0, width = 0, embd = 0;
    if (!f.get("llama.attention.head_count", &heads) || !heads) return 0;
    if (!f.get("llama.attention.head_count_kv", &kv) || !kv) kv = heads;
    if (!f.get("llama.attention.key_length", &width) || !width)
        width = f.get("llama.embedding_length", &embd) ? embd / heads : 0;
    *hd = (int64_t)width;
    return width && width % 2 == 0 ? (int64_t)(part == "attn_q" ? heads : kv) : 0;
}

/* The rows of tensor blk.<n>.<part>.weight as stock rad-convert presents it; false when the file
 * has neither it nor a tensor it is cut from. */
inline bool layer_rows(const GgufFile& f, const Qwen4& q, long long n, const std::string& part,
                       std::vector<Rows>* out) {
    const std::string lead = "blk." + std::to_string(n) + ".";
    const bool trunk = q.on && n < q.trunk;
    const GgufTensor* t = f.find(lead + part + ".weight");
    int64_t first = 0, count = t ? t->rows() : 0;
    if (!t && (trunk || (q.on && q.mtp == 1 && n == q.trunk && starts_with(part, "hc_")))) {
        struct Cut { const char* part; const char* fused; int64_t at; bool second; };
        const Cut cuts[] = {
            { "attn_qkv", "attn_qkv_gate", -q.inner, false }, { "attn_gate", "attn_qkv_gate", -q.inner, true },
            { "ssm_beta", "ssm_beta_alpha", q.hv, false },    { "ssm_alpha", "ssm_beta_alpha", q.hv, true },
            { "hc_attn_down", "hc_attn_down_inject", q.low_rank, false },
            { "hc_attn_inject", "hc_attn_down_inject", q.low_rank, true },
            { "hc_ffn_down", "hc_ffn_down_inject", q.low_rank, false },
            { "hc_ffn_inject", "hc_ffn_down_inject", q.low_rank, true },
        };
        for (const Cut& c : cuts) {
            if (part != c.part || !(t = f.find(lead + c.fused + ".weight"))) continue;
            const int64_t all = t->rows(), at = c.at < 0 ? all + c.at : c.at;
            if (at <= 0 || at >= all) return false;
            first = c.second ? at : 0;
            count = c.second ? all - at : at;
            break;
        }
    }
    if (!t) return false;
    /* The value rows of a delta net's tensor: its last `vals`, hv heads of them. */
    int64_t vals = 0;
    if (trunk && q.regroup() && f.find(lead + "ssm_out.weight")) {
        if (part == "attn_qkv" || part == "attn_gate" || part == "ssm_conv1d") vals = q.inner;
        else if (part == "ssm_alpha" || part == "ssm_beta") vals = q.hv;
    }
    int64_t hd = 0;
    if (const int64_t heads = llama_heads(f, part, &hd)) {
        if (count != heads * hd) return false;
        for (int64_t h = 0; h < heads; ++h)
            for (int64_t i = 0; i < 2; ++i)
                for (int64_t j = 0; j < hd / 2; ++j) out->push_back({ t, h * hd + 2 * j + i, 1 });
        return true;
    }
    if (vals > count) return false;
    if (count > vals) out->push_back({ t, first, count - vals });
    const int64_t unit = vals / (q.hv > 0 ? q.hv : 1);
    for (int64_t g = 0; vals && g < q.hv; ++g)
        out->push_back({ t, first + count - vals + q.head(g) * unit, unit });
    return true;
}

/* "<base>.part<i>" -> i and base; -1 for a name with no part. */
inline int part_of(std::string* s) {
    const size_t n = s->size();
    if (n < 7 || s->compare(n - 6, 5, ".part") != 0 || (*s)[n - 1] < '0' || (*s)[n - 1] > '9') return -1;
    const int i = (*s)[n - 1] - '0';
    s->resize(n - 6);
    return i;
}

}  /* namespace detail */

/* What the declared weight `name` is made of; Made::rows is empty when the file has none for it. */
inline Made resolve(const GgufFile& f, const std::string& name) {
    using namespace detail;
    Made m;
    auto whole = [&](const std::string& tensor) {
        if (const GgufTensor* t = f.find(tensor)) m.rows.push_back({ t, 0, t->rows() });
    };
    long long n = 0;
    std::string rest;
    if (starts_with(name, "probe.")) {
        const std::string tag = name.substr(6);
        if (ends_with(tag, ".weight")) return resolve(f, tag);
        if (layer_name(tag, "l", &n, &rest))
            whole("blk." + std::to_string(n) + "." + (rest == "qkv" ? "attn_qkv" : rest) + ".weight");
        else
            whole(tag + ".weight");
        return m;
    }
    if (!layer_name(name, "blk.", &n, &rest) || !ends_with(rest, ".weight")) {
        const std::string at = name == "mtp.draft_head.weight" ? "output.weight"
                             : name == "model.embed_tokens.weight" ? "token_embd.weight" : name;
        whole(at);
        if (m.rows.empty() && at == "output.weight") whole("token_embd.weight");
        return m;
    }
    rest.resize(rest.size() - 7);
    const Qwen4 q = qwen4_of(f);
    const std::string lead = "blk." + std::to_string(n) + ".";

    /* names that are not their tensor's */
    if (rest == "ple_ngram") {
        whole("per_layer_token_embd.weight");
        return m;
    }
    if (rest == "ffn_gate_shexp" && f.find(lead + "ffn_gate_inp_shexp.weight")) {
        whole(lead + "ffn_gate_inp_shexp.weight");
        return m;
    }
    if (rest == "ssm_out" || rest == "ssm_tiled_out") {
        const GgufTensor* t = f.find(lead + "ssm_out.weight");
        if (!t) return m;
        const bool heads = q.on && n < q.trunk && q.regroup() && (int64_t)t->dims[0] == q.inner;
        const int64_t dv = heads ? q.inner / q.hv : 0;
        const bool spans = heads && dv % type_block(t->type) != 0;
        if (spans != (rest == "ssm_tiled_out")) return m;
        m.rows.push_back({ t, 0, t->rows() });
        if (heads) {
            m.unit = dv;
            m.move = !spans;
            for (int64_t g = 0; g < q.hv; ++g) m.from.push_back(q.head(g));
        }
        return m;
    }

    /* one expert of the layer's stacks */
    static const struct { const char* lead; const char* t[2]; } kStacks[] = {
        { "ffn_gate_up_exps.", { "ffn_gate_exps", "ffn_up_exps" } },
        { "ffn_gate_exps.",    { "ffn_gate_exps", nullptr } },
        { "ffn_up_exps.",      { "ffn_up_exps", nullptr } },
        { "ffn_down_exps.",    { "ffn_down_exps", nullptr } },
    };
    for (const auto& k : kStacks) {
        if (!starts_with(rest, k.lead)) continue;
        const std::string e = rest.substr(std::strlen(k.lead));
        if (e.empty() || e.size() > 6 || e.find_first_not_of("0123456789") != std::string::npos) return m;
        const int64_t E = std::atoll(e.c_str());
        for (const char* s : k.t) {
            if (!s) continue;
            const GgufTensor* t = f.find(lead + s + ".weight");
            if (!t || t->dims.size() != 3 || E >= (int64_t)t->dims[2]) return Made{};
            m.rows.push_back({ t, E * (int64_t)t->dims[1], (int64_t)t->dims[1] });
        }
        return m;
    }

    /* the tensor itself, or one stock's reader cuts from a fused one */
    if (layer_rows(f, q, n, rest, &m.rows)) return m;
    if (rest == "attn_qg") {
        layer_rows(f, q, n, "attn_q", &m.rows);
        return m;
    }

    /* tensors joined by rows, or one of them */
    static const struct { const char* name; const char* t[3]; } kJoins[] = {
        { "attn_qkv",         { "attn_q", "attn_k", "attn_v" } },
        { "ffn_gate_up",      { "ffn_gate", "ffn_up", nullptr } },
        { "ffn_gate_up_shexp", { "ffn_gate_shexp", "ffn_up_shexp", nullptr } },
        { "ssm_inz",          { "attn_qkv", "attn_gate", nullptr } },
    };
    const int part = part_of(&rest);
    for (const auto& j : kJoins) {
        if (rest != j.name) continue;
        for (int i = 0; i < 3; ++i)
            if (j.t[i] && (part < 0 || part == i) && !layer_rows(f, q, n, j.t[i], &m.rows)) return Made{};
        return m;
    }
    return m;
}

}  /* namespace ggx */
