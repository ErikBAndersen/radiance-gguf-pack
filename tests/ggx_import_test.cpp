/* ggx_import_test.cpp -- host test of the pack's importer quantiser (quant/ggx_import).
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen
 *
 *   ggx_import_test PLUGIN.so
 *       Writes a small GGUF with a tensor of every block type the pack's libquant has planes for,
 *       loads the plugin with dlopen and drives it as rad-convert does (encoding, then quantize
 *       in row bands with the plane buffers laid out as core/format/quantise.cpp lays them out).
 *       For every type the planes it wrote, packed back with libquant's pack function, must be
 *       the file's block bytes, every byte. Also: the names gguf_exact declares, what is
 *       declined, what is refused, and the f32 check.
 *
 *   ggx_import_test --container FILE.rad FILE.gguf
 *       For a container stock rad-convert wrote through the plugin: every entry the `ggx`
 *       quantiser wrote, packed back from the container's planes, must be the block bytes of the
 *       GGUF tensors its name resolves to. Prints one line per block type and a total.
 *   ggx_import_test --container-all FILE.rad FILE.gguf
 *       The same over every entry in GGUF block planes, stock's own imports too.
 *
 *   ggx_import_test --same-planes A.rad B.rad
 *       Every weight of A is in B under the same name with the same encoding and the same plane
 *       bytes, and B has no other weight (the quantiser's name on the entry may differ): what
 *       stock's own GGUF import wrote against what the plugin wrote from the same file.
 *
 *   ggx_import_test --blocks TYPE N SEED OUT.bin
 *       N random blocks of the type that dequantise to finite values, for the tests that write a
 *       GGUF elsewhere (tests/test_ggx_convert.py).
 *
 * It needs no model and no engine; the libquant it links is the pack's own copy.
 */
#include "ggx_gguf.h"
#include "ggx_names.h"

#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"

#include "rad_format.h"
#include "rad_plugin.h"
#include "rad_quant.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

using lq::ggml::PlaneKind;

int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_fail;                                                           \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);           \
            std::fprintf(stderr, __VA_ARGS__);                                  \
            std::fprintf(stderr, "\n");                                         \
        }                                                                       \
    } while (0)

/* ---------------------------------------------------------------- a GGUF writer */

struct WTensor {
    std::string          name;
    std::vector<uint64_t> dims;
    uint32_t             type;
    std::vector<uint8_t> data;
};

void put(std::vector<uint8_t>& o, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    o.insert(o.end(), b, b + n);
}
void put_u32(std::vector<uint8_t>& o, uint32_t v) { put(o, &v, 4); }
void put_u64(std::vector<uint8_t>& o, uint64_t v) { put(o, &v, 8); }
void put_str(std::vector<uint8_t>& o, const std::string& s) {
    put_u64(o, s.size());
    put(o, s.data(), s.size());
}

using Keys = std::vector<std::pair<std::string, uint32_t>>;
bool write_gguf(const std::string& path, const std::vector<WTensor>& ts, int split_count,
                const char* arch = "llama", const Keys& more = {}) {
    std::vector<uint8_t> o;
    put(o, "GGUF", 4);
    put_u32(o, 3);
    put_u64(o, ts.size());
    put_u64(o, (split_count ? 4 : 3) + more.size());
    put_str(o, "general.architecture"); put_u32(o, 8); put_str(o, arch);
    put_str(o, "general.alignment");    put_u32(o, 4); put_u32(o, 32);
    /* an array of strings and one of u16, which the reader must walk over */
    put_str(o, "tokenizer.ggml.tokens"); put_u32(o, 9); put_u32(o, 8); put_u64(o, 2);
    put_str(o, "a"); put_str(o, "bc");
    if (split_count) {
        put_str(o, "split.count"); put_u32(o, 2);
        const uint16_t c = (uint16_t)split_count;
        put(o, &c, 2);
    }
    for (const auto& k : more) {
        put_str(o, k.first); put_u32(o, 4); put_u32(o, k.second);
    }
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const WTensor& t : ts) {
        offs.push_back(off);
        off += (t.data.size() + 31) / 32 * 32;
    }
    for (size_t i = 0; i < ts.size(); ++i) {
        put_str(o, ts[i].name);
        put_u32(o, (uint32_t)ts[i].dims.size());
        for (uint64_t d : ts[i].dims) put_u64(o, d);
        put_u32(o, ts[i].type);
        put_u64(o, offs[i]);
    }
    while (o.size() % 32) o.push_back(0);
    for (const WTensor& t : ts) {
        put(o, t.data.data(), t.data.size());
        size_t pad = (t.data.size() + 31) / 32 * 32 - t.data.size();
        while (pad--) o.push_back(0);
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(o.data(), 1, o.size(), f) == o.size();
    return std::fclose(f) == 0 && ok;
}

/* `rows` rows of `cols` values as blocks of `pk`: random bytes, each block drawn again until it
 * dequantises to finite values (a random half is an infinity or a NaN once in 32). */
std::vector<uint8_t> random_blocks(const PlaneKind* pk, int64_t rows, int64_t cols, std::mt19937& rng) {
    const int64_t nb = rows * (cols / pk->block);
    std::vector<uint8_t> out((size_t)nb * pk->block_bytes);
    const lq::ggml::DequantFn dq = lq::ggml::dequant_of((uint32_t)pk->type);
    std::vector<float> y((size_t)pk->block);
    for (int64_t b = 0; b < nb; ++b) {
        uint8_t* p = out.data() + (size_t)b * pk->block_bytes;
        for (int tries = 0; tries < 1000; ++tries) {
            for (size_t i = 0; i < pk->block_bytes; ++i) p[i] = (uint8_t)rng();
            if (!dq) break;
            dq(p, y.data(), pk->block);
            bool finite = true;
            for (float v : y) finite = finite && v == v && v - v == 0.0f;
            if (finite) break;
        }
    }
    return out;
}

/* ---------------------------------------------------------------- driving the quantiser */

struct Run {
    int                               st = RAD_OK;
    RadEncoding                       enc{};
    std::vector<std::vector<uint8_t>> plane;   /* each plane, whole */
};

/* As rad-convert: `encoding`, then `quantize` over row bands of `band` rows, the planes laid out as
 * core/format/quantise.cpp does (a TILED plane with block rows gets a band buffer, any other its
 * whole extent). `f32` is the weight as the converter would hand it over. */
Run run_quant(const RadQuantizerInfo* q, const char* src, const char* name, int64_t rows, int64_t cols,
              const std::vector<float>* f32, int64_t band) {
    Run r;
    RadParam o[1];
    int n_o = 0;
    if (src) o[n_o++] = RadParam{ "src", RAD_P_STR, 0, 0, src, 0.0 };
    RadQuantWeight w{};
    w.name = name;
    w.rank = 2;
    w.shape[0] = rows;
    w.shape[1] = cols;
    w.rows = rows;
    w.cols = cols;
    w.layer = -1;
    w.expert = -1;
    r.st = q->encoding(o, n_o, &w, &r.enc);
    if (r.st != RAD_OK || !f32) return r;
    const int np = r.enc.n_planes;
    std::vector<int64_t> prow((size_t)np), pband((size_t)np);
    r.plane.resize((size_t)np);
    for (int k = 0; k < np; ++k) {
        const RadEncPlane& p = r.enc.plane[k];
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&p, rows, cols, &pr, &pc);
        prow[(size_t)k] = rad_enc_row_bytes(p.dtype, pc);
        pband[(size_t)k] = p.kind == RAD_PLANE_TILED && p.block[0] > 0 ? p.block[0] : 0;
        r.plane[(size_t)k].assign((size_t)(pr * prow[(size_t)k]), 0);
    }
    const int64_t rb = q->row_block(o, n_o, &w);
    if (rb != 1) {
        r.st = RAD_E_STATE;
        return r;
    }
    for (int64_t r0 = 0; r0 < rows; r0 += band) {
        const int64_t n = std::min(band, rows - r0);
        std::vector<float> f(f32->begin() + r0 * cols, f32->begin() + (r0 + n) * cols);
        std::vector<std::vector<uint8_t>> bandbuf((size_t)np);
        std::vector<void*> ptr((size_t)np);
        for (int k = 0; k < np; ++k) {
            if (!pband[(size_t)k]) {
                ptr[(size_t)k] = r.plane[(size_t)k].data();
                continue;
            }
            const int64_t rows_k = (n + pband[(size_t)k] - 1) / pband[(size_t)k];
            bandbuf[(size_t)k].assign((size_t)(rows_k * prow[(size_t)k]), 0);
            ptr[(size_t)k] = bandbuf[(size_t)k].data();
        }
        r.st = q->quantize(o, n_o, &w, f.data(), r0, n, ptr.data());
        if (r.st != RAD_OK) return r;
        for (int k = 0; k < np; ++k)
            if (pband[(size_t)k])
                std::memcpy(r.plane[(size_t)k].data() + (r0 / pband[(size_t)k]) * prow[(size_t)k],
                            bandbuf[(size_t)k].data(), bandbuf[(size_t)k].size());
    }
    return r;
}

/* The planes of a [rows, cols] weight of type `pk`, packed back to blocks. `plane[i]` is plane
 * i's start. */
std::vector<uint8_t> pack_planes(const PlaneKind* pk, const RadEncoding& e,
                                 const std::vector<const uint8_t*>& plane, int64_t rows, int64_t cols) {
    const int64_t nb = cols / pk->block;
    const size_t rsz = (size_t)nb * pk->block_bytes;
    std::vector<uint8_t> out((size_t)rows * rsz);
    const lq::ggml::PackFn pack = lq::ggml::pack_of((uint32_t)pk->type);
    if (!pack) return {};
    int64_t prow[RAD_ENC_MAX_PLANES] = {};
    bool per_row[RAD_ENC_MAX_PLANES] = {};
    for (int i = 0; i < e.n_planes; ++i) {
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&e.plane[i], rows, cols, &pr, &pc);
        prow[i] = rad_enc_row_bytes(e.plane[i].dtype, pc);
        per_row[i] = e.plane[i].kind == RAD_PLANE_TILED && e.plane[i].block[0] == 1;
    }
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* row[RAD_ENC_MAX_PLANES] = {};
        for (int i = 0; i < e.n_planes; ++i)
            if (per_row[i]) row[i] = plane[(size_t)i] + r * prow[i];
        pack(row, nb, out.data() + (size_t)r * rsz);
    }
    return out;
}

std::vector<float> dequant(const PlaneKind* pk, const std::vector<uint8_t>& blocks, int64_t rows,
                           int64_t cols) {
    std::vector<float> out((size_t)(rows * cols));
    const size_t rsz = (size_t)(cols / pk->block) * pk->block_bytes;
    const lq::ggml::DequantFn dq = lq::ggml::dequant_of((uint32_t)pk->type);
    for (int64_t r = 0; r < rows; ++r) dq(blocks.data() + (size_t)r * rsz, out.data() + r * cols, cols);
    return out;
}

const PlaneKind* kind_named(const char* name) {
    for (uint32_t t = 0; t < 64; ++t) {
        const PlaneKind* pk = lq::ggml::plane_kind(t);
        if (pk && !std::strcmp(pk->name, name)) return pk;
    }
    return nullptr;
}

/* The block type an encoding is the planes of, or null. */
const PlaneKind* kind_of_encoding(const RadEncoding& e) {
    for (uint32_t t = 0; t < 64; ++t) {
        const PlaneKind* pk = lq::ggml::plane_kind(t);
        if (!pk) continue;
        const RadEncoding x = lq::ggml::encoding_of(pk->type);
        if (rad_enc_equal(&x, &e)) return pk;
    }
    return nullptr;
}

/* ---------------------------------------------------------------- gguf_exact_qwen4's names */

/* A two-part qwen4exp split: 2 trunk layers and the MTP head's. 2 key heads and 4 value heads of 128, so the
 * release's (grouped) heads 0 1 2 3 are the file's (tiled) heads 0 2 1 3; written out here, not computed. With
 * `four` every tensor states four dimensions, as llama-quantize writes them since llama.cpp 70c67e1cf. */
void qwen4_names(const RadQuantizerInfo* q, const std::string& base, std::mt19937& rng, bool four) {
    const int64_t C = 512, DV = 128, HV = 4;
    const int64_t kFile[4] = { 0, 2, 1, 3 };
    const PlaneKind *q8 = kind_named("q8_0"), *q4k = kind_named("q4_K"), *q5k = kind_named("q5_K");
    std::map<std::string, std::vector<uint8_t>> blocks;
    std::vector<WTensor> part[2];
    auto add = [&](int p, const char* name, const PlaneKind* pk, int64_t rows, int64_t n3) {
        WTensor t;
        t.name = name;
        t.dims = { (uint64_t)C, (uint64_t)rows };
        if (n3) t.dims.push_back((uint64_t)n3);
        if (four) t.dims.resize(4, 1);
        t.type = (uint32_t)pk->type;
        t.data = random_blocks(pk, rows * (n3 ? n3 : 1), C, rng);
        blocks[name] = t.data;
        part[p].push_back(std::move(t));
    };
    add(0, "blk.0.attn_qkv_gate.weight", q8, 8 + 2 * C, 0);     /* q|k 8 rows, v, then the gate */
    add(0, "blk.0.ssm_beta_alpha.weight", q8, 2 * HV, 0);
    add(0, "blk.0.hc_attn_down_inject.weight", q8, 10, 0);      /* low rank 6, 4 streams */
    add(0, "blk.0.ssm_out.weight", q4k, 5, 0);                  /* a block spans two heads */
    add(0, "blk.1.ssm_out.weight", q8, 5, 0);                   /* whole blocks a head */
    add(0, "blk.0.ffn_gate_exps.weight", q4k, 2, 3);
    add(1, "blk.0.ffn_up_exps.weight", q4k, 2, 3);
    add(1, "blk.0.ffn_down_exps.weight", q5k, 2, 3);
    add(1, "blk.2.hc_attn_down_inject.weight", q5k, 10, 0);     /* the MTP head's, cut like the trunk's */
    add(1, "blk.2.attn_q.weight", q5k, 3, 0);
    add(1, "per_layer_token_embd.weight", q8, 6, 0);
    add(1, "output.weight", q5k, 4, 0);
    const Keys keys = { { "qwen4exp.block_count", 3 },          { "qwen4exp.nextn_predict_layers", 1 },
                        { "qwen4exp.ssm.group_count", 2 },      { "qwen4exp.ssm.time_step_rank", 4 },
                        { "qwen4exp.ssm.inner_size", (uint32_t)C }, { "qwen4exp.hyper_connection.low_rank", 6 } };
    std::string path[2];
    for (int p = 0; p < 2; ++p) {
        /* the plugin keeps a file it has opened: another name for the second pair */
        path[p] = base + (four ? "/f-0000" : "/q-0000") + std::to_string(p + 1) + "-of-00002.gguf";
        Keys k = p ? Keys{} : keys;
        k.push_back({ "split.no", (uint32_t)p });
        CHECK(write_gguf(path[p], part[p], 2, "qwen4exp", k), "wrote %s", path[p].c_str());
    }
    auto rows_of = [&](const char* n, const PlaneKind* pk, int64_t first, int64_t count) {
        const size_t rb = (size_t)(C / pk->block) * pk->block_bytes;
        const std::vector<uint8_t>& b = blocks[n];
        return std::vector<uint8_t>(b.begin() + (long)((size_t)first * rb), b.begin() + (long)((size_t)(first + count) * rb));
    };
    auto cat = [](std::vector<std::vector<uint8_t>> v) {
        std::vector<uint8_t> o;
        for (const auto& x : v) o.insert(o.end(), x.begin(), x.end());
        return o;
    };
    /* v's (or the gate's) rows from `first` on, the file's heads in the release's order */
    auto heads = [&](int64_t first) {
        std::vector<std::vector<uint8_t>> v;
        for (int64_t g = 0; g < HV; ++g) v.push_back(rows_of("blk.0.attn_qkv_gate.weight", q8, first + kFile[g] * DV, DV));
        return cat(v);
    };
    const char *gate = "blk.0.ffn_gate_exps.weight", *up = "blk.0.ffn_up_exps.weight";
    struct Case { const char* name; const PlaneKind* pk; int64_t rows; std::vector<uint8_t> want; };
    const std::vector<Case> cases = {
        { "blk.0.ssm_inz.weight", q8, 8 + 2 * C,
          cat({ rows_of("blk.0.attn_qkv_gate.weight", q8, 0, 8), heads(8), heads(8 + C) }) },
        { "blk.0.ssm_inz.part1.weight", q8, C, heads(8 + C) },
        { "blk.0.hc_attn_down.weight", q8, 6, rows_of("blk.0.hc_attn_down_inject.weight", q8, 0, 6) },
        { "blk.0.hc_attn_inject.weight", q8, 4, rows_of("blk.0.hc_attn_down_inject.weight", q8, 6, 4) },
        { "blk.0.ffn_gate_up_exps.1.weight", q4k, 4, cat({ rows_of(gate, q4k, 2, 2), rows_of(up, q4k, 2, 2) }) },
        { "blk.0.ffn_down_exps.2.weight", q5k, 2, rows_of("blk.0.ffn_down_exps.weight", q5k, 4, 2) },
        { "blk.2.hc_attn_down_inject.weight", q5k, 10, blocks["blk.2.hc_attn_down_inject.weight"] },
        { "blk.2.hc_attn_down.weight", q5k, 6, rows_of("blk.2.hc_attn_down_inject.weight", q5k, 0, 6) },
        { "blk.2.hc_attn_inject.weight", q5k, 4, rows_of("blk.2.hc_attn_down_inject.weight", q5k, 6, 4) },
        { "blk.2.attn_qg.weight", q5k, 3, blocks["blk.2.attn_q.weight"] },
        { "blk.1.ple_ngram.weight", q8, 6, blocks["per_layer_token_embd.weight"] },
        { "mtp.draft_head.weight", q5k, 4, blocks["output.weight"] },
        { "probe.blk.0.ffn_down_exps.0.weight", q5k, 2, rows_of("blk.0.ffn_down_exps.weight", q5k, 0, 2) },
    };
    auto planes_are = [&](const char* name, const PlaneKind* pk, int64_t rows, const std::vector<float>& f,
                          const std::vector<uint8_t>& want) {
        const Run r = run_quant(q, path[0].c_str(), name, rows, C, &f, 7);
        CHECK(r.st == RAD_OK, "%s: status %d", name, r.st);
        if (r.st != RAD_OK) return;
        std::vector<const uint8_t*> pl;
        for (const auto& p : r.plane) pl.push_back(p.data());
        CHECK(pack_planes(pk, r.enc, pl, rows, C) == want, "%s: the planes are its tensors' blocks", name);
    };
    for (const Case& c : cases) planes_are(c.name, c.pk, c.rows, dequant(c.pk, c.want, c.rows, C), c.want);

    /* ssm_out: the converter hands over the release's column order either way. */
    auto columns = [&](const std::vector<float>& f) {
        std::vector<float> o(f.size());
        for (int64_t r = 0; r < 5; ++r)
            for (int64_t g = 0; g < HV; ++g)
                std::copy_n(f.begin() + r * C + kFile[g] * DV, DV, o.begin() + r * C + g * DV);
        return o;
    };
    const std::vector<uint8_t>& k_out = blocks["blk.0.ssm_out.weight"];
    planes_are("blk.0.ssm_tiled_out.weight", q4k, 5, columns(dequant(q4k, k_out, 5, C)), k_out);
    CHECK(run_quant(q, path[0].c_str(), "blk.0.ssm_tiled_out.weight", 5, C, nullptr, 1).st == RAD_OK, "tiled asked");
    {
        const std::vector<float> f = dequant(q4k, k_out, 5, C);      /* the file's order: not what the converter reads */
        CHECK(run_quant(q, path[0].c_str(), "blk.0.ssm_tiled_out.weight", 5, C, &f, 5).st == RAD_E_FORMAT,
              "a tiled ssm_out in the file's order is refused");
    }
    CHECK(run_quant(q, path[0].c_str(), "blk.0.ssm_out.weight", 5, C, nullptr, 1).st == RAD_E_UNSUPPORTED,
          "an ssm_out whose blocks span heads is declined under its own name");
    CHECK(run_quant(q, path[0].c_str(), "blk.1.ssm_tiled_out.weight", 5, C, nullptr, 1).st == RAD_E_UNSUPPORTED,
          "one whose blocks do not is declined under the tiled name");
    std::vector<uint8_t> moved;
    const std::vector<uint8_t>& w_out = blocks["blk.1.ssm_out.weight"];
    const size_t head_b = (size_t)(DV / q8->block) * q8->block_bytes;
    for (int64_t r = 0; r < 5; ++r)
        for (int64_t g = 0; g < HV; ++g) {
            const auto at = w_out.begin() + (long)((size_t)(r * HV + kFile[g]) * head_b);
            moved.insert(moved.end(), at, at + (long)head_b);
        }
    planes_are("blk.1.ssm_out.weight", q8, 5, columns(dequant(q8, w_out, 5, C)), moved);

    CHECK(run_quant(q, path[0].c_str(), "blk.0.ffn_down_exps.3.weight", 2, C, nullptr, 1).st == RAD_E_UNSUPPORTED,
          "an expert past the last is declined");
    CHECK(run_quant(q, path[1].c_str(), "output.weight", 4, C, nullptr, 1).st == RAD_E_IO, "a second part is refused");
    std::remove(path[1].c_str());
    CHECK(run_quant(q, (path[0] + "x").c_str(), "output.weight", 4, C, nullptr, 1).st == RAD_E_IO, "no such file");
    std::remove(path[0].c_str());
}

/* A llama file's q and k: 2 heads of 4 rows and 1 of 4, whose rows the converter hands over in the
 * release's rotary order. llama.cpp's converter writes a head's rows a0 a1 b0 b1 (the halves a and b
 * of its rotary pairs) as a0 b0 a1 b1, so the release's rows are the file's 0 2 1 3; written out here,
 * not computed. */
void llama_names(const RadQuantizerInfo* q, const std::string& base, std::mt19937& rng) {
    const int64_t C = 512;
    const PlaneKind* q5k = kind_named("q5_K");
    const size_t rb = (size_t)(C / q5k->block) * q5k->block_bytes;
    auto picked = [&](const std::vector<uint8_t>& b, std::initializer_list<int> rows) {
        std::vector<uint8_t> o;
        for (int r : rows) o.insert(o.end(), b.begin() + (long)((size_t)r * rb), b.begin() + (long)((size_t)(r + 1) * rb));
        return o;
    };
    std::vector<WTensor> ts;
    auto add = [&](const char* name, int64_t rows) {
        ts.push_back({ name, { (uint64_t)C, (uint64_t)rows }, (uint32_t)q5k->type, random_blocks(q5k, rows, C, rng) });
        return ts.back().data;
    };
    const std::vector<uint8_t> tq = add("blk.0.attn_q.weight", 8), tk = add("blk.0.attn_k.weight", 4),
                               tv = add("blk.0.attn_v.weight", 4);
    const std::string path = base + "/llama.gguf";
    CHECK(write_gguf(path, ts, 0, "llama", { { "llama.attention.head_count", 2 },
                                             { "llama.attention.head_count_kv", 1 },
                                             { "llama.attention.key_length", 4 } }), "wrote %s", path.c_str());
    const std::vector<uint8_t> wq = picked(tq, { 0, 2, 1, 3, 4, 6, 5, 7 }), wk = picked(tk, { 0, 2, 1, 3 });
    std::vector<uint8_t> all = wq;
    all.insert(all.end(), wk.begin(), wk.end());
    all.insert(all.end(), tv.begin(), tv.end());
    struct Case { const char* name; int64_t rows; const std::vector<uint8_t>& want; };
    for (const Case& c : { Case{ "blk.0.attn_qkv.weight", 16, all }, Case{ "blk.0.attn_qkv.part0.weight", 8, wq },
                           Case{ "blk.0.attn_qkv.part1.weight", 4, wk }, Case{ "blk.0.attn_qkv.part2.weight", 4, tv },
                           Case{ "probe.blk.0.attn_qkv.part1.weight", 4, wk } }) {
        const std::vector<float> f = dequant(q5k, c.want, c.rows, C);
        const Run r = run_quant(q, path.c_str(), c.name, c.rows, C, &f, 3);
        CHECK(r.st == RAD_OK, "llama %s: status %d", c.name, r.st);
        if (r.st != RAD_OK) continue;
        std::vector<const uint8_t*> pl;
        for (const auto& p : r.plane) pl.push_back(p.data());
        CHECK(pack_planes(q5k, r.enc, pl, c.rows, C) == c.want, "llama %s: the release's row order", c.name);
    }
    const std::vector<float> f = dequant(q5k, tq, 8, C);      /* the file's order: not what the converter reads */
    CHECK(run_quant(q, path.c_str(), "blk.0.attn_qkv.part0.weight", 8, C, &f, 8).st == RAD_E_FORMAT,
          "a llama q in the file's order is refused");
    std::remove(path.c_str());
}

/* ---------------------------------------------------------------- the unit test */

int unit(const char* plugin) {
    void* h = dlopen(plugin, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "cannot load %s: %s\n", plugin, dlerror());
        return 1;
    }
    typedef int (*CountFn)(void);
    typedef const RadQuantizerInfo* (*AtFn)(int);
    typedef uint32_t (*AbiFn)(void);
    typedef const RadPluginInfo* (*InfoFn)(void);
    CountFn count = (CountFn)dlsym(h, "rad_quant_count");
    AtFn at = (AtFn)dlsym(h, "rad_quant_at");
    AbiFn abi = (AbiFn)dlsym(h, "rad_plugin_abi_version");
    InfoFn info = (InfoFn)dlsym(h, "rad_plugin_info");
    CHECK(count && at && abi && info && dlsym(h, "rad_plugin_abi_layout"), "the plugin exports");
    if (!count || !at || !abi || !info) return 1;
    CHECK(abi() == RAD_ABI_VERSION, "plugin ABI %u, headers %u", abi(), (unsigned)RAD_ABI_VERSION);
    CHECK(info()->kind == RAD_PLUGIN_QUANT && !std::strcmp(info()->name, "ggx_import"), "plugin info");
    CHECK(count() == 1, "one quantiser");
    const RadQuantizerInfo* q = at(0);
    CHECK(q && !std::strcmp(q->name, "ggx") && q->n_options == 1 && !std::strcmp(q->options[0].key, "src") &&
              q->options[0].type == RAD_P_STR && !q->decode,
          "the quantiser is ggx with the one option src");
    if (!q) return 1;

    const char* tmp = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/ggx_import_test.XXXXXX";
    char* dir = mkdtemp(&tmpl[0]);
    if (!dir) {
        std::fprintf(stderr, "mkdtemp %s failed\n", tmpl.c_str());
        return 1;
    }
    const std::string base = dir;
    std::mt19937 rng(20261223);
    const int64_t R = 5, C = 512;

    /* One tensor of every type with planes here, named t.<type>.weight. */
    static const char* const kStock[] = { "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_K", "q3_K", "q4_K",
                                          "q5_K", "q6_K", "iq4_nl", "iq4_xs", "iq2_xxs", "iq2_xs",
                                          "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m", "q1_0", "q2_0" };
    std::vector<WTensor> ts;
    std::map<std::string, std::vector<uint8_t>> blocks;
    auto add = [&](const std::string& name, const PlaneKind* pk, int64_t rows) {
        WTensor t;
        t.name = name;
        t.dims = { (uint64_t)C, (uint64_t)rows };
        t.type = (uint32_t)pk->type;
        t.data = random_blocks(pk, rows, C, rng);
        blocks[name] = t.data;
        ts.push_back(std::move(t));
    };
    for (const char* n : kStock) {
        const PlaneKind* pk = kind_named(n);
        CHECK(pk != nullptr, "the pack's libquant has planes for %s", n);
        if (pk) add(std::string("t.") + n + ".weight", pk, R);
    }
    const PlaneKind* q4k = kind_named("q4_K");
    const PlaneKind* q5k = kind_named("q5_K");
    const PlaneKind* q6k = kind_named("q6_K");
    /* layer 0: q|k|v and gate|up of one type each; layer 1: q of another type than k and v */
    add("blk.0.attn_q.weight", q5k, 4); add("blk.0.attn_k.weight", q5k, 2); add("blk.0.attn_v.weight", q5k, 2);
    add("blk.0.ffn_gate.weight", q4k, 3); add("blk.0.ffn_up.weight", q4k, 3);
    add("blk.0.attn_output.weight", q6k, 4);
    add("blk.1.attn_q.weight", q4k, 4); add("blk.1.attn_k.weight", q5k, 2); add("blk.1.attn_v.weight", q5k, 2);
    add("token_embd.weight", q6k, 7);
    {
        WTensor f;   /* a float matrix and a norm: not block-coded */
        f.name = "blk.0.float.weight";
        f.dims = { (uint64_t)C, 2 };
        f.type = 0;
        f.data.assign((size_t)(C * 2 * 4), 0);
        ts.push_back(f);
        WTensor n;
        n.name = "output_norm.weight";
        n.dims = { (uint64_t)C };
        n.type = 0;
        n.data.assign((size_t)(C * 4), 0);
        ts.push_back(n);
    }
    const std::string path = base + "/t.gguf";
    CHECK(write_gguf(path, ts, 0), "wrote %s", path.c_str());

    /* Every stock-decodable type: the encoding is libquant's, and the planes pack back to the
     * file's bytes, in bands of 2 rows and in one call. */
    for (const char* n : kStock) {
        const PlaneKind* pk = kind_named(n);
        if (!pk) continue;
        const std::string name = std::string("t.") + n + ".weight";
        const std::vector<float> f = dequant(pk, blocks[name], R, C);
        for (int64_t band : { (int64_t)2, R }) {
            const Run r = run_quant(q, path.c_str(), name.c_str(), R, C, &f, band);
            CHECK(r.st == RAD_OK, "%s (band %lld): status %d", n, (long long)band, r.st);
            if (r.st != RAD_OK) continue;
            const RadEncoding want = lq::ggml::encoding_of(pk->type);
            CHECK(rad_enc_equal(&want, &r.enc), "%s: the encoding is libquant's for the type", n);
            std::vector<const uint8_t*> pl;
            for (const auto& p : r.plane) pl.push_back(p.data());
            const std::vector<uint8_t> back = pack_planes(pk, r.enc, pl, R, C);
            CHECK(back == blocks[name], "%s (band %lld): the planes pack back to the file's %zu bytes", n,
                  (long long)band, blocks[name].size());
        }
        /* the check: one value off by a visible amount is refused, the last bit is not */
        std::vector<float> g = f;
        g[(size_t)(3 * C + 17)] += 0.25f + 0.25f * std::fabs(g[(size_t)(3 * C + 17)]);
        const Run bad = run_quant(q, path.c_str(), name.c_str(), R, C, &g, R);
        CHECK(bad.st == RAD_E_FORMAT, "%s: a differing f32 is refused (status %d)", n, bad.st);
    }

    /* gguf_exact's names. */
    auto joined = [&](std::initializer_list<const char*> names) {
        std::vector<uint8_t> b;
        for (const char* n : names) b.insert(b.end(), blocks[n].begin(), blocks[n].end());
        return b;
    };
    struct Case { const char* name; const PlaneKind* pk; int64_t rows; std::vector<uint8_t> want; };
    const std::vector<Case> cases = {
        { "blk.0.attn_qkv.weight", q5k, 8,
          joined({ "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight" }) },
        { "blk.0.attn_qkv.part0.weight", q5k, 4, blocks["blk.0.attn_q.weight"] },
        { "blk.0.attn_qkv.part2.weight", q5k, 2, blocks["blk.0.attn_v.weight"] },
        { "blk.0.ffn_gate_up.weight", q4k, 6, joined({ "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight" }) },
        { "blk.0.ffn_gate_up.part1.weight", q4k, 3, blocks["blk.0.ffn_up.weight"] },
        { "blk.0.attn_output.weight", q6k, 4, blocks["blk.0.attn_output.weight"] },
        { "blk.1.attn_qkv.part0.weight", q4k, 4, blocks["blk.1.attn_q.weight"] },
        { "blk.1.attn_qkv.part1.weight", q5k, 2, blocks["blk.1.attn_k.weight"] },
        { "probe.l0.attn_q", q5k, 4, blocks["blk.0.attn_q.weight"] },
        { "probe.l1.attn_q", q4k, 4, blocks["blk.1.attn_q.weight"] },
        { "probe.l0.attn_output", q6k, 4, blocks["blk.0.attn_output.weight"] },
        { "probe.token_embd", q6k, 7, blocks["token_embd.weight"] },
        { "token_embd.weight", q6k, 7, blocks["token_embd.weight"] },
        { "model.embed_tokens.weight", q6k, 7, blocks["token_embd.weight"] },
        { "output.weight", q6k, 7, blocks["token_embd.weight"] },   /* a tied head */
    };
    for (const Case& c : cases) {
        const std::vector<float> f = dequant(c.pk, c.want, c.rows, C);
        const Run r = run_quant(q, path.c_str(), c.name, c.rows, C, &f, 3);
        CHECK(r.st == RAD_OK, "%s: status %d", c.name, r.st);
        if (r.st != RAD_OK) continue;
        std::vector<const uint8_t*> pl;
        for (const auto& p : r.plane) pl.push_back(p.data());
        CHECK(pack_planes(c.pk, r.enc, pl, c.rows, C) == c.want, "%s: the planes are its tensors' blocks",
              c.name);
    }
    /* a joined weight handed the rows of another order is refused by the check */
    {
        const std::vector<uint8_t> wrong = joined({ "blk.0.attn_k.weight", "blk.0.attn_q.weight",
                                                    "blk.0.attn_v.weight" });
        const std::vector<float> f = dequant(q5k, wrong, 8, C);
        const Run r = run_quant(q, path.c_str(), "blk.0.attn_qkv.weight", 8, C, &f, 8);
        CHECK(r.st == RAD_E_FORMAT, "rows in another order are refused (status %d)", r.st);
    }

    /* Declined. */
    struct Decl { const char* name; int64_t rows; const char* what; };
    for (const Decl& d : { Decl{ "blk.1.attn_qkv.weight", 8, "a join of two block types" },
                           Decl{ "blk.2.attn_qkv.weight", 8, "a layer the file lacks" },
                           Decl{ "blk.0.float.weight", 2, "an f32 matrix" },
                           Decl{ "output_norm.weight", 1, "a 1-d tensor" },
                           Decl{ "probe.output", 7, "a probe of a tensor the file lacks" },
                           Decl{ "probe.l0.qkv", 8, "a probe of a fused tensor the file lacks" },
                           Decl{ "probe.blk.0.attn_qkv", 8, "the plugin's fused-qkv probe" },
                           Decl{ "blk.0.attn_qkv.part3.weight", 2, "a part past the last" },
                           Decl{ "something.else", 5, "a name the rules do not cover" } }) {
        const Run r = run_quant(q, path.c_str(), d.name, d.rows, C, nullptr, 1);
        CHECK(r.st == RAD_E_UNSUPPORTED, "%s (%s) is declined (status %d)", d.name, d.what, r.st);
    }

    /* Refused. */
    CHECK(run_quant(q, path.c_str(), "t.q4_K.weight", R + 1, C, nullptr, 1).st == RAD_E_SHAPE,
          "a weight of other rows is refused");
    CHECK(run_quant(q, path.c_str(), "t.q4_K.weight", R * 2, C / 2, nullptr, 1).st == RAD_E_SHAPE,
          "a weight of another row length is refused");
    CHECK(run_quant(q, nullptr, "t.q4_K.weight", R, C, nullptr, 1).st == RAD_E_INVAL, "no src is refused");
    CHECK(run_quant(q, (base + "/absent.gguf").c_str(), "t.q4_K.weight", R, C, nullptr, 1).st == RAD_E_IO,
          "a missing file is refused");
    {
        const std::string sp = base + "/t-00001-of-00003.gguf";
        CHECK(write_gguf(sp, ts, 3), "wrote %s", sp.c_str());
        CHECK(run_quant(q, sp.c_str(), "t.q4_K.weight", R, C, nullptr, 1).st == RAD_E_IO,
              "a part of a split is refused");
        const std::string junk = base + "/junk.gguf";
        FILE* f = std::fopen(junk.c_str(), "wb");
        if (f) {
            std::fputs("this is not a GGUF file, only some text of the right length", f);
            std::fclose(f);
        }
        CHECK(run_quant(q, junk.c_str(), "t.q4_K.weight", R, C, nullptr, 1).st == RAD_E_IO,
              "a file that is not a GGUF is refused");
        std::remove(sp.c_str());
        std::remove(junk.c_str());
    }
    std::remove(path.c_str());
    llama_names(q, base, rng);
    qwen4_names(q, base, rng, false);
    qwen4_names(q, base, rng, true);
    rmdir(dir);
    std::printf("ggx_import_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

/* ---------------------------------------------------------------- a container against its GGUF */

/* A container's tables, mapped. */
struct Rad {
    const uint8_t*       m = nullptr;
    const RadFileHeader* h = nullptr;
    const char*          strs = nullptr;
    const RadFileEntry*  dir = nullptr;
    const RadFilePlane*  planes = nullptr;
    const RadEncoding*   encs = nullptr;

    bool open(const char* path) {
        struct stat st {};
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0 || fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(RadFileHeader)) {
            if (fd >= 0) ::close(fd);
            std::fprintf(stderr, "cannot open %s\n", path);
            return false;
        }
        m = (const uint8_t*)mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) {
            std::fprintf(stderr, "cannot map %s\n", path);
            return false;
        }
        h = (const RadFileHeader*)m;
        if (h->magic != RAD_MAGIC || h->version != RAD_FORMAT_VER) {
            std::fprintf(stderr, "%s is not a .rad container of format %u\n", path, (unsigned)RAD_FORMAT_VER);
            return false;
        }
        strs = (const char*)m + h->str_off;
        dir = (const RadFileEntry*)(m + h->dir_off);
        planes = (const RadFilePlane*)(m + h->plane_off);
        encs = (const RadEncoding*)(m + h->enc_off);
        return true;
    }
};

int same_planes(const char* pa, const char* pb) {
    Rad a, b;
    if (!a.open(pa) || !b.open(pb)) return 1;
    std::map<std::string, const RadFileEntry*> in_b;
    for (uint64_t i = 0; i < b.h->dir_count; ++i) in_b[b.strs + b.dir[i].name] = &b.dir[i];
    long long n = 0, bad = 0, bytes = 0, by_other = 0;
    for (uint64_t i = 0; i < a.h->dir_count; ++i) {
        const RadFileEntry& ea = a.dir[i];
        const char* name = a.strs + ea.name;
        const auto it = in_b.find(name);
        ++n;
        if (it == in_b.end()) {
            ++bad;
            std::fprintf(stderr, "FAIL %s: not in %s\n", name, pb);
            continue;
        }
        const RadFileEntry& eb = *it->second;
        in_b.erase(it);
        if (ea.enc >= a.h->enc_count || eb.enc >= b.h->enc_count ||
            !rad_enc_equal(&a.encs[ea.enc], &b.encs[eb.enc]) || ea.n_planes != eb.n_planes ||
            ea.rank != eb.rank || std::memcmp(ea.shape, eb.shape, sizeof ea.shape) != 0) {
            ++bad;
            std::fprintf(stderr, "FAIL %s: another encoding or shape\n", name);
            continue;
        }
        bool same = true;
        for (uint32_t k = 0; k < ea.n_planes && same; ++k) {
            const RadFilePlane& xa = a.planes[ea.plane_first + k];
            const RadFilePlane& xb = b.planes[eb.plane_first + k];
            same = xa.bytes == xb.bytes && std::memcmp(a.m + xa.offset, b.m + xb.offset, xa.bytes) == 0;
            if (!same) std::fprintf(stderr, "FAIL %s: plane %u differs\n", name, k);
            else bytes += (long long)xa.bytes;
        }
        if (!same) ++bad;
        if (std::strcmp(a.strs + ea.quantizer, b.strs + eb.quantizer) != 0) ++by_other;
    }
    for (const auto& kv : in_b) {
        ++bad;
        std::fprintf(stderr, "FAIL %s: only in %s\n", kv.first.c_str(), pb);
    }
    std::printf("ggx-same-planes: %lld weight(s), %lld plane bytes identical, %lld failed; %lld of them "
                "written by different quantisers in the two containers\n", n, bytes, bad, by_other);
    return bad || !n ? 1 : 0;
}

int blocks(const char* type, const char* count, const char* seed, const char* out) {
    const PlaneKind* pk = kind_named(type);
    const long long n = std::atoll(count);
    if (!pk || n <= 0 || n > (1 << 22)) {
        std::fprintf(stderr, "--blocks: no block type '%s' here, or a count out of range\n", type);
        return 2;
    }
    std::mt19937 rng((uint32_t)std::atoll(seed));
    const std::vector<uint8_t> b = random_blocks(pk, 1, n * pk->block, rng);
    FILE* f = std::fopen(out, "wb");
    if (!f) return 1;
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    return std::fclose(f) == 0 && ok ? 0 : 1;
}

int container(const char* rad, const char* gguf, bool all) {
    ggx::GgufFile g;
    std::string why;
    if (!g.open(gguf, &why)) {
        std::fprintf(stderr, "%s\n", why.c_str());
        return 1;
    }
    Rad R;
    if (!R.open(rad)) return 1;
    const uint8_t* m = R.m;
    const RadFileHeader* h = R.h;
    const char* strs = R.strs;
    const RadFileEntry* dir = R.dir;
    const RadFilePlane* planes = R.planes;
    const RadEncoding* encs = R.encs;

    struct Tally { long long weights = 0, bytes = 0; };
    std::map<std::string, Tally> by_type;
    long long n_ggx = 0, n_bad = 0, n_other_blocks = 0;
    for (uint64_t i = 0; i < h->dir_count; ++i) {
        const RadFileEntry& e = dir[i];
        const char* name = strs + e.name;
        const char* quant = strs + e.quantizer;
        if (e.enc >= h->enc_count) continue;
        const RadEncoding& enc = encs[e.enc];
        const PlaneKind* pk = kind_of_encoding(enc);
        if (std::strcmp(quant, "ggx") != 0 && !(pk && all)) {
            if (pk) ++n_other_blocks;
            continue;
        }
        ++n_ggx;
        int64_t rows = 0, cols = 0;
        rad_enc_view(e.rank, e.shape, &rows, &cols);
        const ggx::Made src = ggx::resolve(g, name);
        if (!pk || src.rows.empty() || !lq::ggml::pack_of((uint32_t)pk->type)) {
            ++n_bad;
            std::fprintf(stderr, "FAIL %s: written by ggx, but %s\n", name,
                         !pk ? "its encoding is no block type's planes" : "no GGUF tensor resolves to it");
            continue;
        }
        const size_t rsz = (size_t)(cols / pk->block) * pk->block_bytes;
        std::vector<uint8_t> want;
        bool shape_ok = true;
        int64_t src_rows = 0;
        for (const ggx::Rows& x : src.rows) {
            const ggx::GgufTensor* t = x.t;
            shape_ok = shape_ok && t->type == (uint32_t)pk->type && t->dims.size() >= 2 &&
                       (int64_t)t->dims[0] == cols && (uint64_t)t->rows() * rsz <= t->room;
            if (!shape_ok) break;
            const uint8_t* at = t->data + (size_t)x.first * rsz;
            want.insert(want.end(), at, at + (size_t)x.count * rsz);
            src_rows += x.count;
        }
        if (shape_ok && src.move) {
            const size_t ub = (size_t)(src.unit / pk->block) * pk->block_bytes;
            std::vector<uint8_t> w(want.size());
            for (size_t r = 0; r * rsz < want.size(); ++r)
                for (size_t j = 0; j < src.from.size(); ++j)
                    std::memcpy(&w[r * rsz + j * ub], &want[r * rsz + (size_t)src.from[j] * ub], ub);
            want.swap(w);
        }
        if (!shape_ok || src_rows != rows || (int)e.n_planes != enc.n_planes) {
            ++n_bad;
            std::fprintf(stderr, "FAIL %s: its GGUF tensors are not its type and shape\n", name);
            continue;
        }
        std::vector<const uint8_t*> pl;
        for (uint32_t k = 0; k < e.n_planes; ++k) pl.push_back(m + planes[e.plane_first + k].offset);
        const std::vector<uint8_t> back = pack_planes(pk, enc, pl, rows, cols);
        if (back != want) {
            ++n_bad;
            size_t at = 0;
            while (at < back.size() && back[at] == want[at]) ++at;
            std::fprintf(stderr, "FAIL %s (%s): byte %zu of %zu differs from the GGUF's blocks\n", name,
                         pk->name, at, want.size());
            continue;
        }
        Tally& t = by_type[pk->name];
        ++t.weights;
        t.bytes += (long long)want.size();
    }
    for (const auto& kv : by_type)
        std::printf("ggx-container: %-8s %5lld weight(s), %12lld block bytes identical to the GGUF's\n",
                    kv.first.c_str(), kv.second.weights, kv.second.bytes);
    std::printf("ggx-container: %lld weight(s) %s, %lld failed; %lld block-coded weight(s) "
                "written by another quantiser or stock's own import (not checked here)\n",
                n_ggx, all ? "in GGUF blocks" : "written by ggx", n_bad, n_other_blocks);
    return n_bad || !n_ggx ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && !std::strcmp(argv[1], "--container")) return container(argv[2], argv[3], false);
    if (argc == 4 && !std::strcmp(argv[1], "--container-all")) return container(argv[2], argv[3], true);
    if (argc == 4 && !std::strcmp(argv[1], "--same-planes")) return same_planes(argv[2], argv[3]);
    if (argc == 6 && !std::strcmp(argv[1], "--blocks")) return blocks(argv[2], argv[3], argv[4], argv[5]);
    if (argc == 2 && argv[1][0] != '-') return unit(argv[1]);
    std::fprintf(stderr, "usage: %s PLUGIN.so | --container[-all] FILE.rad FILE.gguf | --same-planes A.rad B.rad | "
                         "--blocks TYPE N SEED OUT.bin\n", argv[0]);
    return 2;
}
