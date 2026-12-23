/* ggx_import.cpp -- ggx, the pack's importer quantiser: a GGUF tensor's own blocks, written as
 * their planes by stock rad-convert.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen
 *
 * Stock rad-convert writes a GGUF tensor's blocks as their planes by itself for five block types
 * (q8_0, q4_K, q6_K, q5_1, iq2_xxs; core/format/checkpoint.cpp, ggml_plane_encoding). Every other
 * type reaches a container only through a recipe rule, and a rule that quantises starts from the
 * dequantised f32, so the blocks would be chosen a second time. This quantiser is a rule that
 * chooses nothing:
 *
 *     rad-convert model.gguf --quant '*=ggx:src=/path/model.gguf' \
 *         --set quantization_config.quant_method=gguf_exact -o model.rad
 *
 * For each weight the rule reaches, it finds the GGUF tensors the weight is made of by name
 * (ggx_names.h), in the file `src` names, and writes their blocks as the planes libquant's plane
 * table gives that type (the pack's copy, vendor/libquant/lq_ggml_planes.cpp: the planes stock's
 * own `ggml` quantiser and its GGUF import write). Unpacking a block into planes moves bits and
 * rounds nothing, so the container holds the file's values exactly. radiance-ktq's ktqi imports
 * its trellises the same way (a quantiser that reads its own source by name).
 *
 * The f32 the converter hands over is not used to make anything. It is a check: stock rad-convert
 * dequantised it from the tensors its own name map resolved, and each row is compared with the
 * pack's dequantisation of the blocks this quantiser is about to write. A row that differs means
 * the two did not read the same tensor rows, and the weight is refused by name.
 *
 * Declined (RAD_E_UNSUPPORTED). rad-convert asks the first rule whose pattern matches and no
 * other; when that rule declines, a plain float weight is kept as it is, and a GGUF block tensor
 * is an error (tools/rad_convert.cpp, plan_weight: keeping its planes would hide that the rule
 * did not apply). So under `*` the floats pass through and every block tensor must be one of the
 * types below:
 *   - a weight ggx_names.h resolves to no tensor of the file (a norm under another name, a probe
 *     of a tensor the file lacks);
 *   - a tensor that is not block-coded (f32, f16, bf16, the integer types), and any 1-d tensor;
 *   - a joined weight whose tensors are of different block types (gguf_exact asks about and
 *     declares those part by part, each part one tensor; it never asks about the joined name);
 *   - q2_0 and q1_0: the pack has their planes, but stock 2.13.0 has no dequantiser for them
 *     (libquant/lq_ggml_dequant.cpp), so the converter fails reading the weight before any
 *     quantiser is called (core/format/quantise.cpp). Said once on stderr.
 *
 * Refused, by name: a missing or unreadable `src`, a split named by another part than its first or
 * with a part missing beside it, and a tensor whose shape is not the weight's.
 *
 * The types written: q4_0 q4_1 q5_0 q5_1 q8_0 q2_K q3_K q4_K q5_K q6_K iq4_nl iq4_xs iq2_xxs
 * iq2_xs iq2_s iq3_xxs iq3_s iq1_s iq1_m.
 */
#include "ggx_gguf.h"
#include "ggx_names.h"

#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"

#include "rad_abi_layout.h"
#include "rad_plugin.h"
#include "rad_quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifndef GGUF_PACK_VERSION
#error "GGUF_PACK_VERSION is set by pack/CMakeLists.txt"
#endif

namespace {

using lq::ggml::PlaneKind;

/* ---------------------------------------------------------------- the source file, opened once */

struct Source {
    ggx::GgufFile file;
    bool          ok = false;
    std::string   why;
};

std::mutex g_mu;
std::vector<std::pair<std::string, std::unique_ptr<Source>>> g_sources;
bool g_said_undecodable = false;

const Source* source_of(const char* path) {
    std::lock_guard<std::mutex> lock(g_mu);
    for (const auto& s : g_sources)
        if (s.first == path) return s.second.get();
    std::unique_ptr<Source> s(new Source);
    s->ok = s->file.open(path, &s->why);
    g_sources.emplace_back(path, std::move(s));
    return g_sources.back().second.get();
}

int refuse(const RadQuantWeight* w, int st, const std::string& msg) {
    std::fprintf(stderr, "ggx: %s: %s\n", w && w->name ? w->name : "(weight)", msg.c_str());
    return st;
}

/* Whether stock 2.13.0's converter can hand the type to a quantiser at all: its dequantiser list
 * (libquant/lq_ggml_dequant.cpp, kDequant). The pack's own list is longer. */
bool stock_decodes(uint32_t t) {
    using namespace lq::ggml;
    switch (t) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

/* ---------------------------------------------------------------- a weight's tensors */

struct Pieces {
    ggx::Made        m;                       /* the tensor rows, in the weight's row order */
    const PlaneKind* kind = nullptr;
    int64_t          row_bytes = 0;           /* one row's blocks */
};

/* RAD_OK with `p` filled; RAD_E_UNSUPPORTED to decline; any other status is a refusal already
 * reported. */
int pieces_of(const RadParam* o, int n_o, const RadQuantWeight* w, Pieces* p) {
    if (!w || !w->name) return RAD_E_INVAL;
    const char* path = rad_param_gets(o, n_o, "src", nullptr);
    if (!path || !*path)
        return refuse(w, RAD_E_INVAL, "src= is required: the GGUF file whose blocks are written");
    const Source* s = source_of(path);
    if (!s->ok) return refuse(w, RAD_E_IO, s->why);
    if (w->rank < 2 || w->rows <= 0 || w->cols <= 0) return RAD_E_UNSUPPORTED;

    p->m = ggx::resolve(s->file, w->name);
    if (p->m.rows.empty()) return RAD_E_UNSUPPORTED;
    const uint32_t type = p->m.rows.front().t->type;
    for (const ggx::Rows& x : p->m.rows)
        if (x.t->type != type || x.t->dims.size() < 2) return RAD_E_UNSUPPORTED;
    p->kind = lq::ggml::plane_kind(type);
    if (!p->kind) return RAD_E_UNSUPPORTED;   /* f32, f16, bf16: read as they are */
    if (!stock_decodes(type) || !lq::ggml::dequant_of(type)) {
        std::lock_guard<std::mutex> lock(g_mu);
        if (!g_said_undecodable) {
            g_said_undecodable = true;
            std::fprintf(stderr, "ggx: %s is GGUF %s, which stock rad-convert cannot dequantise and so "
                                 "cannot hand to a quantiser; ggx leaves such tensors alone\n",
                         w->name, p->kind->name);
        }
        return RAD_E_UNSUPPORTED;
    }

    int64_t rows = 0;
    for (const ggx::Rows& x : p->m.rows) {
        const ggx::GgufTensor* t = x.t;
        if ((int64_t)t->dims[0] != w->cols)
            return refuse(w, RAD_E_SHAPE, "the weight has rows of " + std::to_string(w->cols) +
                                          " values and GGUF tensor '" + t->name + "' rows of " +
                                          std::to_string(t->dims[0]));
        rows += x.count;
    }
    if (rows != w->rows)
        return refuse(w, RAD_E_SHAPE, "the weight has " + std::to_string(w->rows) +
                                      " rows and its GGUF tensors hold " + std::to_string(rows) +
                                      " (first: '" + p->m.rows.front().t->name + "')");
    if (w->cols % p->kind->block)
        return refuse(w, RAD_E_SHAPE, std::string("GGUF ") + p->kind->name + " blocks cover " +
                                      std::to_string(p->kind->block) + " values, which do not "
                                      "divide the row length " + std::to_string(w->cols));
    p->row_bytes = (w->cols / p->kind->block) * (int64_t)p->kind->block_bytes;
    for (const ggx::Rows& x : p->m.rows)
        if ((uint64_t)x.t->rows() * (uint64_t)p->row_bytes > x.t->room)
            return refuse(w, RAD_E_FORMAT, "GGUF tensor '" + x.t->name + "' runs past the end of the file");
    if (!p->m.from.empty() && ((int64_t)p->m.from.size() * p->m.unit != w->cols ||
                               (p->m.move && p->m.unit % p->kind->block)))
        return refuse(w, RAD_E_SHAPE, "its value heads are not whole blocks of a row");
    return RAD_OK;
}

/* ---------------------------------------------------------------- the quantiser */

int ggx_encoding(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out) {
    Pieces p;
    const int st = pieces_of(o, n_o, w, &p);
    if (st != RAD_OK) return st;
    *out = lq::ggml::encoding_of(p.kind->type);
    return RAD_OK;
}

/* A block never spans rows in any type. */
int64_t ggx_row_block(const RadParam*, int, const RadQuantWeight*) { return 1; }

/* Whether the converter's f32 and ours are one value: the same bits, or within a few units in the
 * last place (the two dequantisers are one source compiled twice, and a compiler may fuse a
 * multiply and an add in one build and not in the other). */
bool same_value(float a, float b, bool* inexact) {
    if (std::memcmp(&a, &b, 4) == 0) return true;
    if (std::isnan(a) && std::isnan(b)) return true;
    const float d = std::fabs(a - b), m = std::fmax(std::fabs(a), std::fabs(b));
    if (d <= 1e-5f * m + 1e-30f) {
        *inexact = true;
        return true;
    }
    return false;
}

int ggx_quantize(const RadParam* o, int n_o, const RadQuantWeight* w, float* src, int64_t row0,
                 int64_t rows, void* const* planes) {
    Pieces p;
    const int st = pieces_of(o, n_o, w, &p);
    if (st == RAD_E_UNSUPPORTED)
        return refuse(w, RAD_E_STATE, "asked to write a weight ggx declined");
    if (st != RAD_OK) return st;
    if (row0 < 0 || rows < 0 || row0 + rows > w->rows) return RAD_E_SHAPE;

    const RadEncoding e = lq::ggml::encoding_of(p.kind->type);
    const int64_t C = w->cols, nb = C / p.kind->block;
    int64_t row_bytes[RAD_ENC_MAX_PLANES] = {};
    bool per_row[RAD_ENC_MAX_PLANES] = {};
    for (int i = 0; i < e.n_planes; ++i) {
        const RadEncPlane& pl = e.plane[i];
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&pl, w->rows, C, &pr, &pc);
        row_bytes[i] = rad_enc_row_bytes(pl.dtype, pc);
        per_row[i] = pl.kind == RAD_PLANE_TILED && pl.block[0] == 1;
    }
    lq::ggml::write_shared(p.kind->type, e, planes);

    /* The first row of each run of tensor rows in the weight. */
    const std::vector<ggx::Rows>& from = p.m.rows;
    std::vector<int64_t> first(from.size() + 1, 0);
    for (size_t k = 0; k < from.size(); ++k) first[k + 1] = first[k] + from[k].count;
    /* Columns in another order than the file's (ggx_names.h, Made). */
    const bool heads = !p.m.from.empty(), move = heads && p.m.move;
    const int64_t unit = p.m.unit, unit_bytes = move ? unit / p.kind->block * (int64_t)p.kind->block_bytes : 0;

    const lq::ggml::DequantFn dq = lq::ggml::dequant_of((uint32_t)p.kind->type);
    int64_t bad_row = -1, bad_col = -1, n_inexact = 0;
    float bad_ours = 0, bad_theirs = 0;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<float> ours((size_t)C), tmp(heads && !move ? (size_t)C : 0);
        std::vector<uint8_t> moved(move ? (size_t)p.row_bytes : 0);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t lr = row0 + r;
            size_t k = 0;
            while (lr >= first[k + 1]) ++k;
            const uint8_t* blocks = from[k].t->data + (from[k].first + lr - first[k]) * p.row_bytes;
            if (move) {
                for (size_t j = 0; j < p.m.from.size(); ++j)
                    std::memcpy(moved.data() + (int64_t)j * unit_bytes, blocks + p.m.from[j] * unit_bytes,
                                (size_t)unit_bytes);
                blocks = moved.data();
            }

            dq(blocks, ours.data(), C);
            if (heads && !move) {             /* compared in the converter's order */
                for (size_t j = 0; j < p.m.from.size(); ++j)
                    std::memcpy(tmp.data() + (int64_t)j * unit, ours.data() + p.m.from[j] * unit,
                                (size_t)unit * sizeof(float));
                ours.swap(tmp);
            }
            const float* theirs = src + r * C;
            int64_t col = -1, inexact_here = 0;
            for (int64_t c = 0; c < C; ++c) {
                bool inexact = false;
                if (!same_value(ours[(size_t)c], theirs[c], &inexact)) {
                    col = c;
                    break;
                }
                inexact_here += inexact;
            }
            if (col >= 0 || inexact_here) {
#ifdef _OPENMP
#pragma omp critical(ggx_check)
#endif
                {
                    n_inexact += inexact_here;
                    if (col >= 0 && (bad_row < 0 || lr < bad_row)) {
                        bad_row = lr;
                        bad_col = col;
                        bad_ours = ours[(size_t)col];
                        bad_theirs = theirs[col];
                    }
                }
            }

            uint8_t* row[RAD_ENC_MAX_PLANES] = {};
            for (int i = 0; i < e.n_planes; ++i)
                if (per_row[i]) row[i] = (uint8_t*)planes[i] + r * row_bytes[i];
            p.kind->unpack(blocks, nb, row);
        }
    }
    if (bad_row >= 0) {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "row %lld, column %lld: the converter read %.9g and the GGUF %s block of '%s' "
                      "holds %.9g; the converter and ggx did not read the same tensor rows, so "
                      "nothing is written for this weight",
                      (long long)bad_row, (long long)bad_col, (double)bad_theirs, p.kind->name,
                      from.front().t->name.c_str(), (double)bad_ours);
        return refuse(w, RAD_E_FORMAT, buf);
    }
    if (n_inexact) {
        std::lock_guard<std::mutex> lock(g_mu);
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr, "ggx: %s: %lld value(s) of rows [%lld, %lld) agree with the converter's "
                                 "f32 to the last few bits only (two builds of one dequantiser); the "
                                 "planes written are the file's blocks either way. Said once.\n",
                         w->name, (long long)n_inexact, (long long)row0, (long long)(row0 + rows));
        }
    }
    return RAD_OK;
}

const RadQuantOption kOptions[] = {
    { "src", RAD_P_STR, nullptr,
      "the GGUF file whose blocks are written: the file being converted (a split's first part, the "
      "others beside it), by the path rad-convert sees it at" },
};

const RadQuantizerInfo kQuant[] = {
    { "ggx",
      "the radiance-gguf pack's importer: a GGUF tensor's own blocks as their planes, exactly "
      "(q4_0 q4_1 q5_0 q5_1 q8_0 q2_K q3_K q4_K q5_K q6_K iq4_nl iq4_xs iq2_xxs iq2_xs iq2_s "
      "iq3_xxs iq3_s iq1_s iq1_m); nothing is quantised, the f32 handed over is a check",
      kOptions, (int)(sizeof kOptions / sizeof kOptions[0]),
      ggx_encoding, ggx_row_block, ggx_quantize, nullptr },
};

const RadPluginInfo kInfo = {
    RAD_PLUGIN_QUANT, "ggx_import", GGUF_PACK_VERSION,
    "the radiance-gguf pack's importer quantiser `ggx`: writes a llama.cpp GGUF's blocks as their "
    "planes through stock rad-convert, for the block types stock imports only through a recipe "
    "rule",
    "host",
};

}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_quant_count(void) { return (int)(sizeof kQuant / sizeof kQuant[0]); }
extern "C" const RadQuantizerInfo* rad_quant_at(int i) {
    return i >= 0 && i < rad_quant_count() ? &kQuant[i] : nullptr;
}
