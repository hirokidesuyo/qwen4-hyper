#pragma once
// Fast native C++ GPT-2 Byte-Level BPE Tokenizer for Qwen4-35B-A3B (loaded directly from GGUF).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "gguf.hpp"

class Qwen4Tokenizer {
public:
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;
    std::vector<std::pair<std::string, int32_t>> special_tokens;

    // GPT-2 byte <-> unicode char (UTF-8) maps
    std::string byte_to_u8[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte;

    int32_t eos_id = 248046;   // <|im_end|>
    int32_t eot_id = 248044;   // <|endoftext|>

    void init_byte_maps() {
        auto is_direct = [](int b) {
            return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        };
        auto cp_to_u8 = [](int cp) -> std::string {
            std::string s;
            if (cp < 0x80) { s.push_back((char)cp); }
            else if (cp < 0x800) {
                s.push_back((char)(0xC0 | (cp >> 6)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                s.push_back((char)(0xE0 | (cp >> 12)));
                s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            int cp = is_direct(b) ? b : (256 + n++);
            std::string u = cp_to_u8(cp);
            byte_to_u8[b] = u;
            u8_to_byte[u] = (uint8_t)b;
        }
    }

    void load_from_gguf(const GgufFile& gg) {
        init_byte_maps();
        id_to_token = gg.vocab_tokens;
        token_to_id.reserve(id_to_token.size() * 2);
        for (size_t i = 0; i < id_to_token.size(); ++i) {
            token_to_id[id_to_token[i]] = (int32_t)i;
            if (i < gg.vocab_token_types.size() && gg.vocab_token_types[i] == 3) {
                special_tokens.push_back({id_to_token[i], (int32_t)i});
            }
        }
        // Sort special tokens longest-first
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        merge_rank.reserve(gg.vocab_merges.size() * 2);
        for (size_t i = 0; i < gg.vocab_merges.size(); ++i) {
            merge_rank[gg.vocab_merges[i]] = (int32_t)i;
        }
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= id_to_token.size()) return "";
        const std::string& tok = id_to_token[(size_t)id];
        // Check if special token
        if (tok.size() >= 3 && tok[0] == '<' && tok.back() == '>') return tok;
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = (unsigned char)tok[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > tok.size()) len = tok.size() - i;
            auto it = u8_to_byte.find(tok.substr(i, len));
            if (it != u8_to_byte.end()) out.push_back((char)it->second);
            else out.append(tok, i, len);
            i += len;
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string s;
        for (int32_t id : ids) s += decode_token(id);
        return s;
    }

    void bpe_encode_chunk(const std::string& raw, std::vector<int32_t>& out) const {
        if (raw.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(raw.size());
        for (unsigned char b : raw) syms.push_back(byte_to_u8[b]);

        while (syms.size() > 1) {
            int32_t best_rank = INT32_MAX;
            size_t best_pos = SIZE_MAX;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair = syms[i] + " " + syms[i + 1];
                auto it = merge_rank.find(pair);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = i;
                }
            }
            if (best_pos == SIZE_MAX) break;
            syms[best_pos] += syms[best_pos + 1];
            syms.erase(syms.begin() + (ptrdiff_t)best_pos + 1);
        }
        for (const auto& s : syms) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) out.push_back(it->second);
        }
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> out;
        size_t pos = 0;
        std::string buf;
        while (pos < text.size()) {
            // Match special tokens first
            bool matched = false;
            if (text[pos] == '<') {
                for (const auto& sp : special_tokens) {
                    if (text.compare(pos, sp.first.size(), sp.first) == 0) {
                        if (!buf.empty()) { bpe_encode_chunk(buf, out); buf.clear(); }
                        out.push_back(sp.second);
                        pos += sp.first.size();
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                // Split on newlines / spaces for faster BPE while preserving exact bytes
                char ch = text[pos++];
                if (ch == '\n') {
                    if (!buf.empty()) { bpe_encode_chunk(buf, out); buf.clear(); }
                    bpe_encode_chunk("\n", out);
                } else if (ch == ' ' && !buf.empty()) {
                    bpe_encode_chunk(buf, out);
                    buf.clear();
                    buf.push_back(' ');
                } else {
                    buf.push_back(ch);
                }
            }
        }
        if (!buf.empty()) bpe_encode_chunk(buf, out);
        return out;
    }

    std::string apply_chat_template(const std::string& user_msg, bool enable_thinking = false) const {
        std::string s = "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
        if (!enable_thinking) s += "<think>\n\n</think>\n\n";
        return s;
    }
};
