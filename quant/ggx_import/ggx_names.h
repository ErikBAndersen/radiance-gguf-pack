/* ggx_names.h -- from a weight name gguf_exact declares to the GGUF tensors it is made of.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen
 *
 * A quantiser is told only a weight's declared name (abi/rad_quant.h, RadQuantWeight), and the
 * pack's architecture plugin does not declare every weight under its GGUF tensor's name. The
 * rules below are that plugin's (arch/gguf_exact/gguf_exact.cpp and the vendored blocks), kept in
 * this one place for the importer and the pack's tests; a name they do not cover resolves to
 * nothing, and the importer then declines the weight:
 *
 *   NAME                                  the tensor of that name, where the file has one
 *   probe.l<N>.qkv                        blk.<N>.attn_qkv.weight        (gguf_exact's probes: the
 *   probe.l<N>.<part>                     blk.<N>.<part>.weight           plugin asks about a tensor
 *   probe.<tensor>                        <tensor>.weight                 through a map of its own)
 *   output.weight                         token_embd.weight, in a file with no output.weight
 *   blk.<N>.attn_qkv.weight               attn_q | attn_k | attn_v of the layer, row-joined
 *   blk.<N>.attn_qkv.part<i>.weight       the i-th of those
 *   blk.<N>.ffn_gate_up.weight            ffn_gate | ffn_up, row-joined
 *   blk.<N>.ffn_gate_up.part<i>.weight    the i-th of those
 *
 * A probe is looked up exactly: whether the file has output.weight or blk.0.attn_qkv.weight is
 * what the plugin is asking.
 */
#pragma once

#include "ggx_gguf.h"

#include <cstdlib>
#include <string>
#include <vector>

namespace ggx {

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

}  /* namespace detail */

/* The tensors `name` is made of, in row order; empty when the file has none for it. */
inline std::vector<const GgufTensor*> resolve(const GgufFile& f, const std::string& name) {
    using namespace detail;
    std::vector<const GgufTensor*> out;
    if (starts_with(name, "probe.")) {
        const std::string tag = name.substr(6);
        long long n = 0;
        std::string rest;
        std::string tensor;
        if (layer_name(tag, "l", &n, &rest))
            tensor = "blk." + std::to_string(n) + "." + (rest == "qkv" ? "attn_qkv" : rest) + ".weight";
        else
            tensor = tag + ".weight";
        if (const GgufTensor* t = f.find(tensor)) out.push_back(t);
        return out;
    }
    if (const GgufTensor* t = f.find(name)) {
        out.push_back(t);
        return out;
    }
    if (name == "output.weight") {
        if (const GgufTensor* t = f.find("token_embd.weight")) out.push_back(t);
        return out;
    }
    long long n = 0;
    std::string rest;
    if (!layer_name(name, "blk.", &n, &rest) || !ends_with(rest, ".weight")) return out;
    rest.resize(rest.size() - 7);
    static const char* const kQkv[] = { "attn_q", "attn_k", "attn_v" };
    static const char* const kGu[] = { "ffn_gate", "ffn_up" };
    const char* const* parts = nullptr;
    int n_parts = 0;
    std::string tail;
    if (starts_with(rest, "attn_qkv")) {
        parts = kQkv; n_parts = 3; tail = rest.substr(8);
    } else if (starts_with(rest, "ffn_gate_up")) {
        parts = kGu; n_parts = 2; tail = rest.substr(11);
    } else {
        return out;
    }
    const std::string lead = "blk." + std::to_string(n) + ".";
    if (tail.empty()) {
        for (int i = 0; i < n_parts; ++i) {
            const GgufTensor* t = f.find(lead + parts[i] + ".weight");
            if (!t) return {};
            out.push_back(t);
        }
        return out;
    }
    if (!starts_with(tail, ".part") || tail.size() != 6 || tail[5] < '0' || tail[5] > '9') return out;
    const int i = tail[5] - '0';
    if (i >= n_parts) return out;
    if (const GgufTensor* t = f.find(lead + parts[i] + ".weight")) out.push_back(t);
    return out;
}

}  /* namespace ggx */
