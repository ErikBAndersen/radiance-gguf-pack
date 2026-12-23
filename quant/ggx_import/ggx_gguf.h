/* ggx_gguf.h -- the little of a GGUF file the pack's importer needs: where each tensor's bytes are.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen
 *
 * The file is mapped read-only and its header walked once: the key/value section is skipped
 * except for general.alignment and split.count, and each tensor's name, dimensions, type and
 * data offset are kept. Nothing is decoded here; a tensor's bytes are the file's own.
 * GGUF versions 2 and 3, little-endian. Header-only, standard library and POSIX only, so the
 * plugin and the pack's tests share it.
 */
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ggx {

struct GgufTensor {
    std::string           name;
    std::vector<uint64_t> dims;      /* as the file states them: dims[0] is the row length */
    uint32_t              type = 0;  /* the GGUF tensor-type number */
    uint64_t              offset = 0;
    const uint8_t*        data = nullptr;
    uint64_t              room = 0;  /* bytes from `data` to the end of the file */
};

class GgufFile {
public:
    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    ~GgufFile() {
        if (map_ && map_ != MAP_FAILED) munmap((void*)map_, size_);
    }

    /* False with `why` set when the file is not a GGUF this reader walks. */
    bool open(const std::string& path, std::string* why) {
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
            if (!value(t, &num, &is_num, 0))
                return fail(why, "key '" + key + "': a value this reader cannot walk");
            if (is_num && key == "general.alignment") align_ = num;
            if (is_num && key == "split.count") split_count_ = num;
        }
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
    uint64_t split_count() const { return split_count_; }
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
    uint64_t                align_ = 32, split_count_ = 0, data_start_ = 0;
    std::vector<GgufTensor> tensors_;
    std::map<std::string, size_t> index_;
};

}  /* namespace ggx */
