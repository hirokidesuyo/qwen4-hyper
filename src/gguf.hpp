#pragma once
// Zero-copy Windows memory-mapped GGUF v3 reader for Qwen4-35B-A3B.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

enum GgmlType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0    = 2,
    GGML_Q8_0    = 8,
    GGML_Q8_1    = 9,
    GGML_Q2_K    = 10,
    GGML_Q3_K    = 11,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_Q8_K    = 15,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS  = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ1_S   = 19,
    GGML_IQ4_NL  = 20,
    GGML_IQ3_S   = 21,
    GGML_IQ2_S   = 22,
    GGML_IQ4_XS  = 23,
    GGML_IQ1_M   = 29,
    GGML_BF16    = 30,
};

inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case GGML_F32:     return "F32";
        case GGML_F16:     return "F16";
        case GGML_Q4_0:    return "Q4_0";
        case GGML_Q8_0:    return "Q8_0";
        case GGML_Q8_1:    return "Q8_1";
        case GGML_Q2_K:    return "Q2_K";
        case GGML_Q3_K:    return "Q3_K";
        case GGML_Q4_K:    return "Q4_K";
        case GGML_Q5_K:    return "Q5_K";
        case GGML_Q6_K:    return "Q6_K";
        case GGML_Q8_K:    return "Q8_K";
        case GGML_IQ2_XXS: return "IQ2_XXS";
        case GGML_IQ2_XS:  return "IQ2_XS";
        case GGML_IQ3_XXS: return "IQ3_XXS";
        case GGML_IQ1_S:   return "IQ1_S";
        case GGML_IQ4_NL:  return "IQ4_NL";
        case GGML_IQ3_S:   return "IQ3_S";
        case GGML_IQ2_S:   return "IQ2_S";
        case GGML_IQ4_XS:  return "IQ4_XS";
        case GGML_IQ1_M:   return "IQ1_M";
        case GGML_BF16:    return "BF16";
        default:           return "UNKNOWN";
    }
}

inline size_t ggml_block_elems(uint32_t t) {
    switch (t) {
        case GGML_F32: case GGML_F16: case GGML_BF16: return 1;
        case GGML_Q4_0: case GGML_Q8_0: case GGML_Q8_1: case GGML_IQ4_NL: return 32;
        default: return 256; // K-quants & IQ1/2/3/4_XS
    }
}

inline size_t ggml_type_size(uint32_t t) {
    switch (t) {
        case GGML_F32:     return 4;
        case GGML_F16:     return 2;
        case GGML_BF16:    return 2;
        case GGML_Q4_0:    return 18;
        case GGML_IQ4_NL:  return 18;
        case GGML_Q8_0:    return 34;
        case GGML_Q8_1:    return 36;
        case GGML_Q4_K:    return 144;
        case GGML_Q5_K:    return 176;
        case GGML_Q6_K:    return 210;
        case GGML_Q8_K:    return 292;
        case GGML_IQ2_XXS: return 66;
        case GGML_IQ2_XS:  return 74;
        case GGML_IQ2_S:   return 82;
        case GGML_IQ3_XXS: return 98;
        case GGML_IQ3_S:   return 110;
        case GGML_IQ4_XS:  return 136;
        case GGML_IQ1_S:   return 50;
        case GGML_IQ1_M:   return 56;
        default: throw std::runtime_error(
            std::string("Unsupported GGML quantization type: ") + ggml_type_name(t) + " (id=" + std::to_string(t) + ")");
    }
}

inline size_t ggml_row_bytes(uint32_t t, size_t n_cols) {
    return (n_cols / ggml_block_elems(t)) * ggml_type_size(t);
}

struct TensorInfo {
    std::string name;
    uint32_t ndim = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0; // relative to data_start
    const uint8_t* ptr = nullptr;
    size_t nbytes = 0;
};

struct MappedFile {
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap  = nullptr;
    const uint8_t* base = nullptr;
    size_t size = 0;

    void open(const std::string& path) {
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hFile == INVALID_HANDLE_VALUE)
            throw std::runtime_error("Cannot open file: " + path);
        LARGE_INTEGER li{};
        GetFileSizeEx(hFile, &li);
        size = (size_t)li.QuadPart;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; throw std::runtime_error("CreateFileMapping failed: " + path); }
        base = (const uint8_t*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!base) { CloseHandle(hMap); CloseHandle(hFile); hMap = nullptr; hFile = INVALID_HANDLE_VALUE; throw std::runtime_error("MapViewOfFile failed: " + path); }
    }
    void close() {
        if (base) { UnmapViewOfFile(base); base = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
    }
    ~MappedFile() { close(); }
};

struct GgufFile {
    MappedFile mf;
    uint64_t data_start = 0;
    std::unordered_map<std::string, TensorInfo> tensors;

    // Metadata extracted for Qwen4 + Tokenizer
    std::vector<std::string> vocab_tokens;
    std::vector<std::string> vocab_merges;
    std::vector<int32_t>     vocab_token_types;
    std::vector<uint64_t>    ple_mult;
    std::vector<uint64_t>    ple_offsets;
    std::vector<uint64_t>    ple_vocab_sizes;

    void load(const std::string& path, bool load_vocab = false) {
        mf.open(path);
        const uint8_t* p = mf.base;
        const uint8_t* end = mf.base + mf.size;
        auto rd = [&](void* dst, size_t n) {
            if (p + n > end) throw std::runtime_error("GGUF EOF");
            std::memcpy(dst, p, n);
            p += n;
        };
        auto rd_u32 = [&]() { uint32_t v; rd(&v, 4); return v; };
        auto rd_u64 = [&]() { uint64_t v; rd(&v, 8); return v; };
        auto rd_str = [&]() {
            uint64_t n = rd_u64();
            std::string s((const char*)p, (size_t)n);
            p += n;
            return s;
        };
        auto skip_val = [&](uint32_t vt, auto& self) -> void {
            switch (vt) {
                case 0: case 1: case 7: p += 1; break;
                case 2: case 3: p += 2; break;
                case 4: case 5: case 6: p += 4; break;
                case 8: { uint64_t n = rd_u64(); p += n; break; }
                case 10: case 11: case 12: p += 8; break;
                case 9: {
                    uint32_t et = rd_u32();
                    uint64_t cnt = rd_u64();
                    if (et == 0 || et == 1 || et == 7) p += cnt;
                    else if (et == 2 || et == 3) p += cnt * 2;
                    else if (et == 4 || et == 5 || et == 6) p += cnt * 4;
                    else if (et == 10 || et == 11 || et == 12) p += cnt * 8;
                    else if (et == 8) { for (uint64_t i = 0; i < cnt; ++i) { uint64_t n = rd_u64(); p += n; } }
                    else { for (uint64_t i = 0; i < cnt; ++i) self(et, self); }
                    break;
                }
                default: throw std::runtime_error("Unknown GGUF kv type: " + std::to_string(vt));
            }
        };

        char magic[4]; rd(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file: " + path);
        uint32_t ver = rd_u32();
        uint64_t ntensors = rd_u64();
        uint64_t nkv = rd_u64();
        (void)ver;

        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = rd_str();
            uint32_t vt = rd_u32();
            if (load_vocab && k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = rd_u32(); uint64_t cnt = rd_u64(); (void)et;
                vocab_tokens.resize((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) vocab_tokens[(size_t)j] = rd_str();
            } else if (load_vocab && k == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = rd_u32(); uint64_t cnt = rd_u64(); (void)et;
                vocab_merges.resize((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) vocab_merges[(size_t)j] = rd_str();
            } else if (load_vocab && k == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t et = rd_u32(); uint64_t cnt = rd_u64(); (void)et;
                vocab_token_types.resize((size_t)cnt);
                rd(vocab_token_types.data(), (size_t)cnt * 4);
            } else if ((k == "qwen4exp.ple.layer_multipliers" || k == "qwen4exp.ple.head_offsets" || k == "qwen4exp.ple.head_vocab_sizes") && vt == 9) {
                uint32_t et = rd_u32(); uint64_t cnt = rd_u64();
                std::vector<uint64_t> v((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (et == 10 || et == 11) v[(size_t)j] = rd_u64();
                    else if (et == 4 || et == 5) v[(size_t)j] = rd_u32();
                    else throw std::runtime_error("Unexpected PLE array element type");
                }
                if (k == "qwen4exp.ple.layer_multipliers") ple_mult = std::move(v);
                else if (k == "qwen4exp.ple.head_offsets") ple_offsets = std::move(v);
                else ple_vocab_sizes = std::move(v);
            } else {
                skip_val(vt, skip_val);
            }
        }

        std::vector<TensorInfo> list;
        list.reserve((size_t)ntensors);
        for (uint64_t i = 0; i < ntensors; ++i) {
            TensorInfo ti;
            ti.name = rd_str();
            ti.ndim = rd_u32();
            for (uint32_t d = 0; d < ti.ndim; ++d) ti.dims[d] = rd_u64();
            ti.type = rd_u32();
            ti.offset = rd_u64();
            uint64_t rows = 1;
            for (uint32_t d = 1; d < ti.ndim; ++d) rows *= ti.dims[d];
            ti.nbytes = rows * ggml_row_bytes(ti.type, ti.dims[0]);
            list.push_back(std::move(ti));
        }

        size_t pos = (size_t)(p - mf.base);
        data_start = (pos + 31) & ~size_t(31);
        for (auto& ti : list) {
            ti.ptr = mf.base + data_start + ti.offset;
            tensors[ti.name] = ti;
        }
    }

    const TensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }
    const TensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};
