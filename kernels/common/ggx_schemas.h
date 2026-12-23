/* ggx_schemas.h -- what the pack's kernel libraries share beside the GGUF block rows: the op the pack adds to
 * stock's vocabulary, with the schema exports, and the constraints of its embed_lookup_planes rows.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen
 *
 * unit_transpose: each row of x an [outer, inner] grid of n-wide units, y the same row as its
 * [inner, outer] transpose: y[m, j, i, :] = x[m, i, j, :], a copy. gguf_exact_qwen4 puts it in front of
 * an ssm_out whose blocks span two value heads (q4_K, q5_K, q6_K at a 128-wide head), which is served
 * in the file's tiled head order. Its parameters and operands are those of the series' own op
 * (8fbdc2f5), so a build that has both agrees with itself.
 *
 * embed_lookup_planes is stock's op. The pack's rows read tables of packed 1- to 7-bit codes (Q5_0's i5), which
 * stock's decline at launch, where it is too late to choose another. The codes' dtype is no parameter, so the
 * rows are told apart by `vocab_offset`: optional, 0 when absent, and no stock plugin names it on this op.
 * gguf_exact_qwen4 passes 0 where a table's codes are packed; every other lookup keeps stock's rows.
 */
#pragma once

#include "rad_abi.h"
#include "rad_op_schemas.h"
#include "rad_plugin.h"

#include <vector>

namespace ggx {

inline const RadOpSchema& unit_transpose_schema() {
    static const RadParamSpec p[] = {
        { "M", RAD_P_INT, RAD_REQUIRED, 0 },     { "n", RAD_P_INT, RAD_REQUIRED, 0 },
        { "outer", RAD_P_INT, RAD_REQUIRED, 0 }, { "inner", RAD_P_INT, RAD_REQUIRED, 0 },
        { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
    };
    static const RadOperandSpec o[] = { { "x", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
    static const RadOpSchema s = {
        "unit_transpose", p, 5, o, 2,
        "each row of x an [outer, inner] grid of n-wide units, y the same row as its [inner, outer] "
        "transpose: y[m, j, i, :] = x[m, i, j, :], a copy. A delta net's value heads from the grouped "
        "order (outer the key heads, inner the value heads of each) to llama.cpp's tiled one, in front of "
        "a GGUF's ssm_out whose blocks span heads."
    };
    return s;
}

/* The operands of embed_lookup_planes over packed codes. */
inline int embed_packed_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const long long M = rad_param_geti(p, n_p, "M", 0), E = rad_param_geti(p, n_p, "n_embd", 0),
                    V = rad_param_geti(p, n_p, "n_vocab", 0), G = rad_param_geti(p, n_p, "group", 0);
    if (M <= 0 || E <= 0 || V <= 0 || G <= 0 || E % G) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand > 4 || !out) return RAD_E_INVAL;
    *out = RadOpdDesc{};
    out->idx_const = -1;
    out->rank = 2;
    out->shape[0] = V;
    switch (operand) {
        case 0: out->dtype = RAD_I32; out->rank = 1; out->shape[0] = M; out->fill = RAD_FILL_INDEX;
                out->idx_max = V; break;
        case 1: out->dtype = RAD_I5; out->shape[1] = E; break;
        case 2: out->dtype = RAD_F16; out->shape[1] = E / G; break;
        case 3: *out = RadOpdDesc{}; out->flags = RAD_OPD_F_ABSENT; break;
        default: out->dtype = rad_dtype_parse(rad_param_gets(p, n_p, "dtype", "bf16")); out->shape[0] = M;
                 out->shape[1] = E; break;
    }
    return RAD_OK;
}

/* The schemas of a library whose first `n_stock` rows are of stock's ops and which adds rows of
 * unit_transpose behind them. */
inline std::vector<const RadOpSchema*> schemas_with_transpose(const RadKernelInfo* rows, int n_stock) {
    static RadKernelSchemaSubset sub;
    sub = rad_build_kernel_schema_subset(rows, n_stock);
    std::vector<const RadOpSchema*> v(sub.items, sub.items + sub.count);
    v.push_back(&unit_transpose_schema());
    return v;
}

/* The operands: x and y, M rows of outer * inner * n activations. */
inline int unit_transpose_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const long long M = rad_param_geti(p, n_p, "M", 0), n = rad_param_geti(p, n_p, "n", 0),
                    O = rad_param_geti(p, n_p, "outer", 0), I = rad_param_geti(p, n_p, "inner", 0);
    if (M <= 0 || n <= 0 || O <= 0 || I <= 0) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand > 1 || !out) return RAD_E_INVAL;
    *out = RadOpdDesc{};
    out->dtype = rad_dtype_parse(rad_param_gets(p, n_p, "dtype", "bf16"));
    out->rank = 2;
    out->shape[0] = M;
    out->shape[1] = O * I * n;
    return RAD_OK;
}

}  /* namespace ggx */
