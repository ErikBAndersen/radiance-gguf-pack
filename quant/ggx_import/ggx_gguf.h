/* ggx_gguf.h -- the little of a GGUF file the pack's importer needs: where each tensor's bytes are.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen
 *
 * The file is mapped read-only and its header walked once: of the key/value section the integer
 * scalars and general.architecture are kept, and each tensor's name, dimensions, type and data
 * offset. Nothing is decoded here; a tensor's bytes are the file's own.
 *
 * A split is opened by its first part, `<base>-00001-of-0000N.gguf`; the other parts are taken from
 * beside it by llama.cpp's naming (as stock rad-convert does) and their tensors join the first's.
 * GGUF versions 2 and 3, little-endian. Header-only, standard library and POSIX only, so the
 * plugin and the pack's tests share it.
 */
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ggx {

struct GgufTensor {
    std::string           name;
    std::vector<uint64_t> dims;      /* dims[0] is the row length; of four stated, trailing 1s are left out */
    uint32_t              type = 0;  /* the GGUF tensor-type number */
    uint64_t              offset = 0;
    const uint8_t*        data = nullptr;
    uint64_t              room = 0;  /* bytes from `data` to the end of the file */

    /* Rows of dims[0] values, over every further dimension. */
    int64_t rows() const {
        int64_t n = dims.empty() ? 0 : 1;
        for (size_t i = 1; i < dims.size(); ++i) n *= (int64_t)dims[i];
        return n;
    }
};

class GgufFile {
public:
    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    ~GgufFile() {
        if (map_ && map_ != MAP_FAILED) munmap((void*)map_, size_);
    }

    /* False with `why` set when the file is not a GGUF this reader walks, or one part of a split
     * that is not the first or whose other parts are not beside it. */
    bool open(const std::string& path, std::string* why) {
        if (!open_one(path, why)) return false;
        const uint64_t n = split_count();
        if (n <= 1) return true;
        char lead[40], tail[40];
        std::snprintf(lead, sizeof lead, "-00001-of-%05llu.gguf", (unsigned long long)n);
        const size_t ll = std::strlen(lead);
        uint64_t no = 0;
        get("split.no", &no);
        if (n > 1000 || no != 0 || path.size() < ll || path.compare(path.size() - ll, ll, lead) != 0)
            return fail(why, "one part of a GGUF split into " + std::to_string(n) + " files; name the first, "
                             "...-00001-of-....gguf, with the others beside it");
        const std::string base = path.substr(0, path.size() - ll);
        for (uint64_t i = 1; i < n; ++i) {
            std::snprintf(tail, sizeof tail, "-%05llu-of-%05llu.gguf", (unsigned long long)(i + 1),
                          (unsigned long long)n);
            std::unique_ptr<GgufFile> part(new GgufFile);
            if (!part->open_one(base + tail, why)) return false;
            uint64_t pn = 0;
            if (!part->get("split.no", &pn) || pn != i || part->split_count() != n)
                return fail(why, base + tail + " does not say it is part " + std::to_string(i + 1) + " of " +
                                 std::to_string(n));
            for (const GgufTensor& t : part->tensors_) {
                if (index_.count(t.name))
                    return fail(why, "tensor '" + t.name + "' is in two parts of the split");
                index_[t.name] = tensors_.size();
                tensors_.push_back(t);
            }
            parts_.push_back(std::move(part));
        }
        return true;
    }

    /* An integer scalar of the (first part's) key/value section; false when it states none. */
    bool get(const std::string& key, uint64_t* v) const {
        const auto it = ints_.find(key);
        if (it == ints_.end()) return false;
        *v = it->second;
        return true;
    }
    const std::string& architecture() const { return arch_; }

    /* One file, as it is. */
    bool open_one(const std::string& path, std::string* why) {
        path_ = path;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return fail(why, std::string("cannot open: ") + std::strerror(errno));
        struct stat st {};
        if (fstat(fd, &st) != 0 || st.st_size < 24) {
            ::close(fd);
            return fail(why, "too short to be a GGUF file");
        }
        size_ = (size_t)st.st_size;
        map_ = (const uint8_t*)mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (map_ == MAP_FAILED) {
            map_ = nullptr;
            return fail(why, std::string("cannot map: ") + std::strerror(errno));
        }
        pos_ = 0;
        if (std::memcmp(map_, "GGUF", 4) != 0) return fail(why, "not a GGUF file (no GGUF magic)");
        pos_ = 4;
        uint32_t ver = 0;
        uint64_t n_t = 0, n_kv = 0;
        if (!u32(&ver) || !u64(&n_t) || !u64(&n_kv)) return fail(why, "truncated header");
        if (ver != 2 && ver != 3)
            return fail(why, "GGUF version " + std::to_string(ver) + " (2 and 3 are read)");
        if (n_t > (1u << 24) || n_kv > (1u << 24)) return fail(why, "implausible header counts");
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t t = 0;
            if (!str(&key) || !u32(&t)) return fail(why, "truncated key/value section");
            uint64_t num = 0;
            bool is_num = false;
            if (key == "general.architecture" && t == 8) {
                if (!str(&arch_)) return fail(why, "truncated key/value section");
                continue;
            }
            if (!value(t, &num, &is_num, 0))
                return fail(why, "key '" + key + "': a value this reader cannot walk");
            if (is_num) ints_[key] = num;
        }
        get("general.alignment", &align_);
        if (align_ == 0 || (align_ & (align_ - 1)) || align_ > (1u << 20))
            return fail(why, "general.alignment " + std::to_string(align_) + " is not a small power of two");
        tensors_.resize((size_t)n_t);
        for (uint64_t i = 0; i < n_t; ++i) {
            GgufTensor& t = tensors_[(size_t)i];
            uint32_t nd = 0;
            if (!str(&t.name) || !u32(&nd) || nd > 8) return fail(why, "truncated tensor table");
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d)
                if (!u64(&t.dims[d])) return fail(why, "truncated tensor table");
            /* llama.cpp's writer states all four since its 70c67e1cf, an expert stack as [K, N, E, 1] */
            while (nd == 4 && t.dims.size() > 1 && t.dims.back() == 1) t.dims.pop_back();
            if (!u32(&t.type) || !u64(&t.offset)) return fail(why, "truncated tensor table");
        }
        data_start_ = (pos_ + align_ - 1) / align_ * align_;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            GgufTensor& t = tensors_[i];
            if (data_start_ > size_ || t.offset > size_ - data_start_)
                return fail(why, "tensor '" + t.name + "' starts past the end of the file");
            t.data = map_ + data_start_ + t.offset;
            t.room = size_ - data_start_ - t.offset;
            index_[t.name] = i;
        }
        return true;
    }

    const std::string& path() const { return path_; }
    /* split.count as the file states it; 0 or 1 for a single file. */
    uint64_t split_count() const {
        uint64_t n = 0;
        get("split.count", &n);
        return n;
    }
    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const GgufTensor* find(const std::string& name) const {
        const auto it = index_.find(name);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    }

private:
    bool fail(std::string* why, const std::string& msg) {
        if (why) *why = path_ + ": " + msg;
        return false;
    }
    bool take(void* dst, size_t n) {
        if (n > size_ - pos_) return false;
        std::memcpy(dst, map_ + pos_, n);
        pos_ += n;
        return true;
    }
    bool skip(uint64_t n) {
        if (n > size_ - pos_) return false;
        pos_ += (size_t)n;
        return true;
    }
    bool u32(uint32_t* v) { return take(v, 4); }
    bool u64(uint64_t* v) { return take(v, 8); }
    bool str(std::string* s) {
        uint64_t n = 0;
        if (!u64(&n) || n > size_ - pos_) return false;
        s->assign((const char*)map_ + pos_, (size_t)n);
        pos_ += (size_t)n;
        return true;
    }
    /* Walk one value of GGUF value type `t`. An integer scalar is also returned in *num. */
    bool value(uint32_t t, uint64_t* num, bool* is_num, int depth) {
        static const int kSize[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
        if (t > 12) return false;
        if (t == 8) {
            uint64_t n = 0;
            return u64(&n) && skip(n);
        }
        if (t == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (depth > 4 || !u32(&et) || !u64(&n) || et > 12) return false;
            if (et != 8 && et != 9) return n <= (size_ - pos_) / (uint64_t)kSize[et] && skip(n * (uint64_t)kSize[et]);
            for (uint64_t i = 0; i < n; ++i)
                if (!value(et, nullptr, nullptr, depth + 1)) return false;
            return true;
        }
        uint64_t raw = 0;
        if (!take(&raw, (size_t)kSize[t])) return false;
        /* unsigned and signed integers and bool; a negative value is not a count */
        if (num && is_num && t != 6 && t != 12) {
            const bool neg = (t == 1 && (int8_t)raw < 0) || (t == 3 && (int16_t)raw < 0) ||
                             (t == 5 && (int32_t)raw < 0) || (t == 11 && (int64_t)raw < 0);
            if (!neg) {
                *num = raw;
                *is_num = true;
            }
        }
        return true;
    }

    std::string             path_;
    const uint8_t*          map_ = nullptr;
    size_t                  size_ = 0, pos_ = 0;
    uint64_t                align_ = 32, data_start_ = 0;
    std::vector<GgufTensor> tensors_;
    std::map<std::string, size_t> index_;
    std::map<std::string, uint64_t> ints_;
    std::string             arch_;
    std::vector<std::unique_ptr<GgufFile>> parts_;   /* a split's other files, which hold the maps */
};

}  /* namespace ggx */
