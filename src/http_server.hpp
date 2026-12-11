#pragma once
// Zero-dependency OpenAI-compatible HTTP/1.1 + SSE server for Qwen4-Hyper (Windows Winsock2)
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (SSE streaming & non-streaming, prefix KV/GDN/BasinKV reuse)
//   POST /v1/completions       (SSE streaming & non-streaming)
//   OPTIONS *                  (full CORS preflight)
#pragma comment(lib, "ws2_32.lib")

#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "engine.hpp"
#include "webui.hpp"
#include "web_tools.hpp"

namespace q4http {

// ============================================================================
// Minimal RFC 8259 JSON parser & serializer (full UTF-8 + \uXXXX surrogates)
// ============================================================================
struct JsonVal {
    enum Type { JNULL, JBOOL, JNUM, JSTR, JARR, JOBJ } type = JNULL;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal* get(const std::string& key) const {
        if (type != JOBJ) return nullptr;
        for (const auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    std::string str(const std::string& def = "") const { return (type == JSTR) ? s : def; }
    double num(double def = 0.0) const { return (type == JNUM) ? n : def; }
    bool boolean(bool def = false) const { return (type == JBOOL) ? b : def; }
};

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

struct JsonParser {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    bool parse_hex4(uint32_t& out) {
        if (end - p < 4) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            uint32_t v = 0;
            if (c >= '0' && c <= '9') v = (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v = (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v = (uint32_t)(c - 'A' + 10);
            else return false;
            out = (out << 4) | v;
        }
        return true;
    }
    bool parse_string(std::string& out) {
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_value(JsonVal& v, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            v.type = JsonVal::JSTR;
            return parse_string(v.s);
        }
        if (c == '{') {
            ++p;
            v.type = JsonVal::JOBJ;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal val;
                if (!parse_value(val, depth + 1)) return false;
                v.obj.emplace_back(std::move(k), std::move(val));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            v.type = JsonVal::JARR;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                JsonVal el;
                if (!parse_value(el, depth + 1)) return false;
                v.arr.push_back(std::move(el));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; v.type = JsonVal::JBOOL; v.b = true; return true;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; v.type = JsonVal::JBOOL; v.b = false; return true;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; v.type = JsonVal::JNULL; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* next = nullptr;
            v.n = std::strtod(p, &next);
            if (next == p) return false;
            p = next;
            v.type = JsonVal::JNUM;
            return true;
        }
        return false;
    }
};

inline bool parse_json(const std::string& text, JsonVal& out) {
    JsonParser jp{ text.data(), text.data() + text.size() };
    return jp.parse_value(out);
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

// ============================================================================
// HTTP/1.1 socket helpers
// ============================================================================
struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

inline bool send_all(SOCKET sock, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(sock, data + sent, (int)std::min<size_t>(len - sent, 65536), 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

inline bool send_all(SOCKET sock, const std::string& s) {
    return send_all(sock, s.data(), s.size());
}

inline void send_json(SOCKET sock, int status, const char* status_text, const std::string& json) {
    std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: " + std::to_string(json.size()) + "\r\n"
        "Connection: close\r\n\r\n";
    send_all(sock, resp);
    if (!json.empty()) send_all(sock, json);
}

inline void send_cors_preflight(SOCKET sock) {
    const char* resp =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Max-Age: 86400\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    send_all(sock, resp, std::strlen(resp));
}

inline bool send_sse_headers(SOCKET sock) {
    const char* resp =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n";
    return send_all(sock, resp, std::strlen(resp));
}

inline bool recv_http_request(SOCKET sock, HttpRequest& req) {
    DWORD timeout_ms = 30000;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeout_ms, sizeof(timeout_ms));

    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        int n = recv(sock, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, (size_t)n);
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 256 * 1024) return false;
    }

    size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool is_chunked = false;
    size_t cur = line_end + 2;
    while (cur < hdr_end) {
        size_t nxt = raw.find("\r\n", cur);
        if (nxt == std::string::npos || nxt > hdr_end) break;
        std::string hline = raw.substr(cur, nxt - cur);
        size_t colon = hline.find(':');
        if (colon != std::string::npos) {
            std::string k = hline.substr(0, colon);
            std::string v = hline.substr(colon + 1);
            for (char& ch : k) ch = (char)std::tolower((unsigned char)ch);
            size_t vs = v.find_first_not_of(" \t");
            if (vs != std::string::npos) v = v.substr(vs);
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "transfer-encoding") {
                for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
                if (v.find("chunked") != std::string::npos) is_chunked = true;
            }
        }
        cur = nxt + 2;
    }

    size_t body_start = hdr_end + 4;
    if (content_length > 64ull * 1024 * 1024) return false;
    if (!is_chunked) {
        req.body = raw.substr(body_start);
        while (req.body.size() < content_length) {
            int n = recv(sock, buf, (int)std::min<size_t>(sizeof(buf), content_length - req.body.size()), 0);
            if (n <= 0) return false;
            req.body.append(buf, (size_t)n);
        }
        if (req.body.size() > content_length) req.body.resize(content_length);
    } else {
        std::string rem = raw.substr(body_start);
        auto ensure = [&](size_t need) -> bool {
            while (rem.size() < need) {
                int n = recv(sock, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                rem.append(buf, (size_t)n);
            }
            return true;
        };
        while (true) {
            size_t crlf = rem.find("\r\n");
            while (crlf == std::string::npos) {
                if (!ensure(rem.size() + 1)) return false;
                crlf = rem.find("\r\n");
            }
            size_t csz = (size_t)std::strtoull(rem.substr(0, crlf).c_str(), nullptr, 16);
            rem.erase(0, crlf + 2);
            if (csz == 0) break;
            if (!ensure(csz + 2)) return false;
            req.body.append(rem.data(), csz);
            rem.erase(0, csz + 2);
        }
    }
    return true;
}

// ============================================================================
// OpenAI-Compatible Inference Server
// ============================================================================
struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "qwen4-35b-a3b";
    std::string models_dir;
    bool default_thinking = false;
    float default_temp = 0.0f;
    float default_top_p = 0.95f;
    int default_top_k = 20;
    uint32_t default_seed = 42;
};

class OpenAIServer {
    std::unique_ptr<Qwen4HyperEngine>& eng_ptr;
    EngineConfig base_cfg;
    ServerConfig scfg;
    std::atomic<bool>& stop_flag;

    std::mutex eng_mtx;
    std::vector<int32_t> cached_tokens; // Strict invariant: cached_tokens.size() == (size_t)pos
    std::string cached_prompt_text;     // Exact UTF-8/byte text corresponding to cached_tokens
    int pos = 0;
    std::atomic<uint64_t> req_counter{0};
    std::atomic<bool> loading{false};
    std::string load_error;

    static bool is_eos_token(const Qwen4Tokenizer& tok, int32_t id) {
        if (id == tok.eos_id || id == 248044 || id == 248046) return true;
        if (id >= 0 && (size_t)id < tok.id_to_token.size()) {
            const std::string& s = tok.id_to_token[(size_t)id];
            if (s == "<|im_end|>" || s == "<|endoftext|>") return true;
        }
        return false;
    }

    static std::string extract_content_text(const JsonVal* c) {
        if (!c) return "";
        if (c->type == JsonVal::JSTR) return c->s;
        if (c->type == JsonVal::JARR) {
            std::string out;
            for (const auto& part : c->arr) {
                if (part.type == JsonVal::JOBJ) {
                    const JsonVal* t = part.get("text");
                    if (t && t->type == JsonVal::JSTR) out += t->s;
                }
            }
            return out;
        }
        return "";
    }

    static std::string format_messages_qwen4(const JsonVal& messages, bool enable_thinking) {
        std::string prompt;
        prompt.reserve(1024);
        for (const auto& m : messages.arr) {
            if (m.type != JsonVal::JOBJ) continue;
            std::string role = m.get("role") ? m.get("role")->str("user") : "user";
            std::string content = extract_content_text(m.get("content"));
            prompt += "<|im_start|>";
            prompt += role;
            prompt += "\n";
            // Keep historical assistant turns token-identical to Turn 1's cached KV prefix when non-thinking
            if (role == "assistant" && !enable_thinking && content.rfind("<think>", 0) != 0) {
                prompt += "<think>\n\n</think>\n\n";
            }
            prompt += content;
            prompt += "<|im_end|>\n";
        }
        prompt += "<|im_start|>assistant\n";
        if (!enable_thinking) prompt += "<think>\n\n</think>\n\n";
        return prompt;
    }

    static size_t utf8_valid_prefix(const std::string& s) {
        size_t valid = 0;
        while (valid < s.size()) {
            unsigned char c = (unsigned char)s[valid];
            size_t need = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (valid + need > s.size()) break;
            valid += need;
        }
        return valid;
    }

    void handle_chat_or_completion(SOCKET sock, const HttpRequest& req, bool is_chat) {
        JsonVal body;
        if (!parse_json(req.body, body) || body.type != JsonVal::JOBJ) {
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}");
            return;
        }

        std::string model = body.get("model") ? body.get("model")->str(scfg.model_id) : scfg.model_id;
        if (model.empty()) model = scfg.model_id;
        bool stream = body.get("stream") ? body.get("stream")->boolean(false) : false;
        float temp = body.get("temperature") ? (float)body.get("temperature")->num(scfg.default_temp) : scfg.default_temp;
        float top_p = body.get("top_p") ? (float)body.get("top_p")->num(scfg.default_top_p) : scfg.default_top_p;
        int top_k = body.get("top_k") ? (int)body.get("top_k")->num(scfg.default_top_k) : scfg.default_top_k;
        uint32_t seed = body.get("seed") ? (uint32_t)body.get("seed")->num(scfg.default_seed) : scfg.default_seed;
        bool enable_thinking = scfg.default_thinking;
        if (const JsonVal* et = body.get("enable_thinking")) enable_thinking = et->boolean(scfg.default_thinking);

        int max_tokens = -1; // unlimited by default
        if (const JsonVal* mt = body.get("max_completion_tokens")) {
            if (mt->type == JsonVal::JNUM) max_tokens = (int)mt->n;
        } else if (const JsonVal* mt2 = body.get("max_tokens")) {
            if (mt2->type == JsonVal::JNUM) max_tokens = (int)mt2->n;
        }

        std::vector<std::string> stop_seqs;
        if (const JsonVal* st = body.get("stop")) {
            if (st->type == JsonVal::JSTR && !st->s.empty()) stop_seqs.push_back(st->s);
            else if (st->type == JsonVal::JARR) {
                for (const auto& x : st->arr) if (x.type == JsonVal::JSTR && !x.s.empty()) stop_seqs.push_back(x.s);
            }
        }
        size_t max_stop_len = 0;
        for (const auto& ss : stop_seqs) max_stop_len = std::max(max_stop_len, ss.size());

        std::string prompt_text;
        if (is_chat) {
            const JsonVal* msgs = body.get("messages");
            if (!msgs || msgs->type != JsonVal::JARR || msgs->arr.empty()) {
                send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing or empty 'messages' array\",\"type\":\"invalid_request_error\"}}");
                return;
            }
            prompt_text = format_messages_qwen4(*msgs, enable_thinking);
        } else {
            const JsonVal* p = body.get("prompt");
            if (!p || p->type != JsonVal::JSTR) {
                send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing 'prompt' string\",\"type\":\"invalid_request_error\"}}");
                return;
            }
            prompt_text = p->s;
        }

        uint64_t rid = ++req_counter;
        int64_t created = (int64_t)std::time(nullptr);
        std::string comp_id = (is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(created) + "-" + std::to_string(rid);

        std::lock_guard<std::mutex> lock(eng_mtx);
        if (!eng_ptr) {
            send_json(sock, 503, "Service Unavailable",
                "{\"error\":{\"message\":\"No model loaded. Load a GGUF model from the Web UI or POST /api/model/load.\",\"type\":\"server_error\"}}");
            return;
        }
        Qwen4HyperEngine& eng = *eng_ptr;
        eng.cu.check(eng.cu.cuCtxSetCurrent(eng.ctx), "cuCtxSetCurrent");
        eng.pool.pin_core(0);

        // Prefix-match KV/GDN/BasinKV reuse:
        // Compare exact prompt text prefix first to avoid BPE re-tokenization mismatches
        // (e.g., generated "\n\n" tokens being split into "\n" + "\n" by encode()).
        std::vector<int32_t> prompt_ids;
        size_t start_idx = 0;
        if (!cached_tokens.empty() && !cached_prompt_text.empty() &&
            prompt_text.size() > cached_prompt_text.size() &&
            prompt_text.compare(0, cached_prompt_text.size(), cached_prompt_text) == 0) {
            std::vector<int32_t> suffix_ids = eng.tok.encode(prompt_text.substr(cached_prompt_text.size()));
            if (!suffix_ids.empty()) {
                prompt_ids = cached_tokens;
                prompt_ids.insert(prompt_ids.end(), suffix_ids.begin(), suffix_ids.end());
                start_idx = cached_tokens.size();
            }
        }
        if (prompt_ids.empty()) {
            prompt_ids = eng.tok.encode(prompt_text);
            if (!cached_tokens.empty() && prompt_ids.size() > cached_tokens.size() &&
                std::equal(cached_tokens.begin(), cached_tokens.end(), prompt_ids.begin())) {
                start_idx = cached_tokens.size();
            } else {
                eng.reset_state();
                cached_tokens.clear();
                cached_prompt_text.clear();
                pos = 0;
            }
        }
        if (prompt_ids.empty()) {
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Empty tokenized prompt\",\"type\":\"invalid_request_error\"}}");
            return;
        }
        if ((int)prompt_ids.size() >= eng.cfg.max_ctx) {
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds max_ctx (65536)\",\"type\":\"invalid_request_error\"}}");
            return;
        }

        if (stream) {
            if (!send_sse_headers(sock)) return;
            if (is_chat) {
                std::string role_chunk = "data: {\"id\":\"" + comp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    + std::to_string(created) + ",\"model\":\"" + json_escape(model)
                    + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                if (!send_all(sock, role_chunk)) return;
            }
        }

        std::mt19937 rng(seed + (uint32_t)rid);
        auto t_pf0 = std::chrono::steady_clock::now();
        size_t pf_new = prompt_ids.size() - start_idx;
        bool pf_client_dead = false;
        std::string model_esc = json_escape(model);
        auto pf_cb = [&](int done, int total) -> bool {
            if (!stream || pf_client_dead) return !pf_client_dead;
            double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
            double tps = (el_s > 0.05 && done > 0) ? ((double)done / el_s) : 0.0;
            char pbuf[384];
            int n = std::snprintf(pbuf, sizeof(pbuf),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\",\"choices\":[],\"prefill\":{\"done\":%d,\"total\":%d,\"cached\":%d,\"tok_s\":%.1f}}\n\n",
                comp_id.c_str(), (long long)created, model_esc.c_str(), done, total, (int)start_idx, tps);
            if (n <= 0 || !send_all(sock, pbuf, (size_t)std::min<int>(n, (int)sizeof(pbuf) - 1))) {
                pf_client_dead = true;
                return false;
            }
            return true;
        };
        eng.ensure_ram_resident();
        int32_t next_tok = eng.forward_prefill_batch(
            prompt_ids.data() + start_idx, (int)pf_new, pos, true,
            temp, top_p, top_k, &rng, &stop_flag, stream ? std::function<bool(int, int)>(pf_cb) : nullptr);
        bool pf_aborted = stop_flag.load(std::memory_order_relaxed) || pf_client_dead;
        if (!pf_aborted) {
            pos += (int)pf_new;
            cached_tokens.insert(cached_tokens.end(), prompt_ids.begin() + (ptrdiff_t)start_idx, prompt_ids.end());
            cached_prompt_text = prompt_text;
        } else {
            cached_tokens.clear();
            cached_prompt_text.clear();
            eng.reset_state();
            pos = 0;
        }
        auto t_pf1 = std::chrono::steady_clock::now();

        std::string full_content;
        std::string full_reasoning;
        std::string utf8_pending;
        std::string holdback;
        bool in_think = enable_thinking && is_chat;
        std::string finish_reason = "stop";
        bool client_alive = true;
        int completion_tokens = 0;

        auto emit_delta = [&](const std::string& text, bool is_reasoning) {
            if (text.empty() || !client_alive) return;
            if (is_reasoning) full_reasoning += text;
            else full_content += text;
            if (!stream) return;
            std::string chunk;
            if (is_chat) {
                const char* field = is_reasoning ? "reasoning_content" : "content";
                chunk = "data: {\"id\":\"" + comp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    + std::to_string(created) + ",\"model\":\"" + json_escape(model)
                    + "\",\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" + json_escape(text)
                    + "\"},\"finish_reason\":null}]}\n\n";
            } else {
                chunk = "data: {\"id\":\"" + comp_id + "\",\"object\":\"text_completion\",\"created\":"
                    + std::to_string(created) + ",\"model\":\"" + json_escape(model)
                    + "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(text)
                    + "\",\"finish_reason\":null}]}\n\n";
            }
            if (!send_all(sock, chunk)) client_alive = false;
        };

        auto push_text = [&](const std::string& valid_text) -> bool {
            if (valid_text.empty()) return false;
            if (in_think) {
                holdback += valid_text;
                size_t et = holdback.find("</think>");
                if (et != std::string::npos) {
                    emit_delta(holdback.substr(0, et), true);
                    std::string after = holdback.substr(et + 8);
                    holdback.clear();
                    in_think = false;
                    // Trim leading newlines right after </think>
                    size_t ns = after.find_first_not_of("\r\n");
                    if (ns != std::string::npos) after = after.substr(ns);
                    else after.clear();
                    if (!after.empty()) holdback = after;
                } else {
                    if (holdback.size() > 8) {
                        size_t safe = holdback.size() - 8;
                        // Back up to UTF-8 char boundary
                        while (safe > 0 && ((unsigned char)holdback[safe] & 0xC0) == 0x80) --safe;
                        if (safe > 0) {
                            emit_delta(holdback.substr(0, safe), true);
                            holdback.erase(0, safe);
                        }
                    }
                    return false;
                }
            } else {
                holdback += valid_text;
            }

            if (!stop_seqs.empty()) {
                for (const auto& ss : stop_seqs) {
                    size_t sp = holdback.find(ss);
                    if (sp != std::string::npos) {
                        emit_delta(holdback.substr(0, sp), false);
                        holdback.clear();
                        return true; // stop hit!
                    }
                }
                if (holdback.size() >= max_stop_len) {
                    size_t safe = holdback.size() - (max_stop_len - 1);
                    while (safe > 0 && ((unsigned char)holdback[safe] & 0xC0) == 0x80) --safe;
                    if (safe > 0) {
                        emit_delta(holdback.substr(0, safe), false);
                        holdback.erase(0, safe);
                    }
                }
            } else if (!holdback.empty()) {
                emit_delta(holdback, false);
                holdback.clear();
            }
            return false;
        };

        auto t_dec0 = std::chrono::steady_clock::now();
        std::string raw_output;
        const int limit = (max_tokens > 0) ? max_tokens : (eng.cfg.max_ctx - pos);
        for (int step = 0; step < limit; ++step) {
            if (stop_flag.load(std::memory_order_relaxed) || !client_alive) break;
            if (is_eos_token(eng.tok, next_tok)) {
                finish_reason = "stop";
                break;
            }
            completion_tokens++;
            std::string tok_str = eng.tok.decode_token(next_tok);
            raw_output += tok_str;
            utf8_pending += tok_str;
            size_t valid = utf8_valid_prefix(utf8_pending);
            if (valid > 0) {
                std::string piece = utf8_pending.substr(0, valid);
                utf8_pending.erase(0, valid);
                if (push_text(piece)) {
                    finish_reason = "stop";
                    break;
                }
            }
            if (!client_alive) break;
            if (step + 1 >= limit || pos >= eng.cfg.max_ctx) {
                finish_reason = "length";
                break;
            }
            int32_t cur_tok = next_tok;
            next_tok = eng.forward_token(cur_tok, pos++, true, temp, top_p, top_k, &rng);
            cached_tokens.push_back(cur_tok);
            cached_prompt_text += tok_str;
        }
        auto t_dec1 = std::chrono::steady_clock::now();

        if (!utf8_pending.empty()) {
            push_text(utf8_pending);
            utf8_pending.clear();
        }
        if (!holdback.empty()) {
            emit_delta(holdback, in_think);
            holdback.clear();
        }

        double pf_sec = std::chrono::duration<double>(t_pf1 - t_pf0).count();
        double dec_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        int dec_steps = (completion_tokens > 1) ? (completion_tokens - 1) : 0;
        std::fprintf(stderr, "[HTTP #%llu] %s %s | prompt=%zu (cached=%zu, new=%zu, %.1f tok/s) | gen=%d (%.2f tok/s) | ctx=%d/%d | %s\n",
                     (unsigned long long)rid, req.method.c_str(), req.path.c_str(),
                     prompt_ids.size(), start_idx, pf_new, pf_new / std::max(pf_sec, 1e-6),
                     completion_tokens, (dec_steps > 0 ? dec_steps / std::max(dec_sec, 1e-6) : 0.0),
                     pos, eng.cfg.max_ctx, finish_reason.c_str());
        std::fflush(stderr);

        if (stream) {
            if (client_alive) {
                std::string end_chunk;
                if (is_chat) {
                    end_chunk = "data: {\"id\":\"" + comp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                        + std::to_string(created) + ",\"model\":\"" + json_escape(model)
                        + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason
                        + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_ids.size())
                        + ",\"completion_tokens\":" + std::to_string(completion_tokens)
                        + ",\"total_tokens\":" + std::to_string(prompt_ids.size() + completion_tokens)
                        + "},\"raw_output\":\"" + json_escape(raw_output) + "\"}\n\n"
                        + "data: [DONE]\n\n";
                } else {
                    end_chunk = "data: {\"id\":\"" + comp_id + "\",\"object\":\"text_completion\",\"created\":"
                        + std::to_string(created) + ",\"model\":\"" + json_escape(model)
                        + "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + finish_reason
                        + "\"}]}\n\ndata: [DONE]\n\n";
                }
                send_all(sock, end_chunk);
            }
        } else {
            std::string resp_json;
            if (is_chat) {
                resp_json = "{\"id\":\"" + comp_id + "\",\"object\":\"chat.completion\",\"created\":"
                    + std::to_string(created) + ",\"model\":\"" + json_escape(model)
                    + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                    + json_escape(full_content) + "\"";
                if (!full_reasoning.empty()) {
                    resp_json += ",\"reasoning_content\":\"" + json_escape(full_reasoning) + "\"";
                }
                resp_json += "},\"finish_reason\":\"" + finish_reason + "\"}],\"usage\":{\"prompt_tokens\":"
                    + std::to_string(prompt_ids.size()) + ",\"completion_tokens\":"
                    + std::to_string(completion_tokens) + ",\"total_tokens\":"
                    + std::to_string(prompt_ids.size() + completion_tokens) + "}}";
            } else {
                resp_json = "{\"id\":\"" + comp_id + "\",\"object\":\"text_completion\",\"created\":"
                    + std::to_string(created) + ",\"model\":\"" + json_escape(model)
                    + "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(full_content)
                    + "\",\"finish_reason\":\"" + finish_reason + "\"}],\"usage\":{\"prompt_tokens\":"
                    + std::to_string(prompt_ids.size()) + ",\"completion_tokens\":"
                    + std::to_string(completion_tokens) + ",\"total_tokens\":"
                    + std::to_string(prompt_ids.size() + completion_tokens) + "}}";
            }
            send_json(sock, 200, "OK", resp_json);
        }
    }

    static void send_html_webui(SOCKET sock) {
        size_t total = 0;
        for (const char* chunk : WEBUI_CHUNKS) total += std::strlen(chunk);
        std::string hdr = "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Content-Length: " + std::to_string(total) + "\r\n"
            "Connection: close\r\n\r\n";
        send_all(sock, hdr);
        for (const char* chunk : WEBUI_CHUNKS) {
            send_all(sock, chunk, std::strlen(chunk));
        }
    }

    static std::string derive_model_id(const std::string& path) {
        size_t sl = path.find_last_of("\\/");
        std::string fn = (sl == std::string::npos) ? path : path.substr(sl + 1);
        size_t p = fn.rfind("-00001-of-");
        if (p != std::string::npos) fn.resize(p);
        else if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf") fn.resize(fn.size() - 5);
        return fn.empty() ? "qwen4-35b-a3b" : fn;
    }

    static bool ends_with_ci(const std::string& s, const std::string& suf) {
        if (s.size() < suf.size()) return false;
        size_t off = s.size() - suf.size();
        for (size_t i = 0; i < suf.size(); ++i) {
            if (std::tolower((unsigned char)s[off + i]) != std::tolower((unsigned char)suf[i])) return false;
        }
        return true;
    }

    static bool is_secondary_shard(const std::string& fn) {
        // Skip -00002-of-00002.gguf, -00003-of-..., etc.
        size_t p = fn.rfind("-of-");
        if (p == std::string::npos || p < 6) return false;
        std::string idx = fn.substr(p - 5, 5);
        for (char c : idx) if (!std::isdigit((unsigned char)c)) return false;
        return idx != "00001";
    }

    void handle_models_scan(SOCKET sock, const HttpRequest& req) {
        namespace fs = std::filesystem;
        std::string scan_dir;
        if (!req.body.empty()) {
            JsonVal body;
            if (parse_json(req.body, body) && body.type == JsonVal::JOBJ) {
                if (const JsonVal* d = body.get("dir")) scan_dir = d->str("");
            }
        }
        if (scan_dir.empty()) scan_dir = scfg.models_dir;
        if (scan_dir.empty() && !base_cfg.shard1_path.empty()) {
            std::error_code ec;
            fs::path p(base_cfg.shard1_path);
            if (p.has_parent_path()) scan_dir = p.parent_path().parent_path().string();
            if (scan_dir.empty() && p.has_parent_path()) scan_dir = p.parent_path().string();
        }
        if (scan_dir.empty()) scan_dir = Qwen4HyperEngine::get_exe_dir();

        struct FoundFile { std::string name; std::string path; double size_gb; };
        std::vector<FoundFile> models;
        std::vector<FoundFile> packs;
        std::vector<FoundFile> profiles;

        auto push_unique = [](std::vector<FoundFile>& dst, const FoundFile& f) {
            for (const auto& x : dst) if (x.path == f.path) return;
            dst.push_back(f);
        };

        auto scan_path = [&](const fs::path& root, int max_depth, bool want_gguf, bool want_pack, bool want_prof) {
            std::error_code ec;
            if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) return;
            for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
                 !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
                if (it.depth() > max_depth) { it.disable_recursion_pending(); continue; }
                if (!it->is_regular_file(ec)) continue;
                std::string fn = it->path().filename().string();
                std::string full = it->path().string();
                uint64_t fsz = it->file_size(ec);
                if (want_gguf && ends_with_ci(fn, ".gguf") && !is_secondary_shard(fn)) {
                    push_unique(models, { fn, full, (double)fsz / 1073741824.0 });
                    if (models.size() >= 100) break;
                } else if (want_pack && ends_with_ci(fn, ".pack")) {
                    push_unique(packs, { fn, full, (double)fsz / 1073741824.0 });
                } else if (want_prof && ends_with_ci(fn, ".txt") && fsz < 1048576) {
                    std::string low = fn;
                    for (char& c : low) c = (char)std::tolower((unsigned char)c);
                    if (low.find("profile") != std::string::npos || low.find("expert") != std::string::npos) {
                        push_unique(profiles, { fn, full, (double)fsz / 1073741824.0 });
                    }
                }
            }
        };

        scan_path(fs::path(scan_dir), 4, true, true, true);
        std::string exe_dir = Qwen4HyperEngine::get_exe_dir();
        if (exe_dir != scan_dir) scan_path(fs::path(exe_dir), 1, false, true, true);
        {
            std::error_code ec;
            fs::path sibling_pack = fs::path(scan_dir).parent_path() / "pack";
            if (fs::exists(sibling_pack, ec) && fs::is_directory(sibling_pack, ec)) {
                scan_path(sibling_pack, 3, false, true, true);
            }
            if (!base_cfg.profile_path.empty()) {
                fs::path pp(base_cfg.profile_path);
                if (fs::exists(pp, ec) && fs::is_regular_file(pp, ec)) {
                    push_unique(profiles, { pp.filename().string(), pp.string(), (double)fs::file_size(pp, ec) / 1073741824.0 });
                }
            }
        }

        struct PresetItem {
            std::string id, name, description, model, pack, profile;
            int vram_reserve_mb = 500, ram_experts_mb = 0, threads = 0, max_ctx = 65536;
        };
        std::vector<PresetItem> presets;

        // 1. Load user-curated presets.json next to executable if present
        {
            std::error_code ec;
            fs::path pfile = fs::path(exe_dir) / "presets.json";
            if (fs::exists(pfile, ec) && fs::is_regular_file(pfile, ec)) {
                std::ifstream ifs(pfile, std::ios::binary);
                std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                JsonVal pj;
                if (parse_json(raw, pj)) {
                    const JsonVal* arr = (pj.type == JsonVal::JARR) ? &pj : pj.get("presets");
                    if (arr && arr->type == JsonVal::JARR) {
                        for (const auto& item : arr->arr) {
                            if (item.type != JsonVal::JOBJ) continue;
                            PresetItem pr;
                            pr.id = item.get("id") ? item.get("id")->str("") : "";
                            pr.name = item.get("name") ? item.get("name")->str("") : "";
                            pr.description = item.get("description") ? item.get("description")->str("") : "";
                            pr.model = item.get("model") ? item.get("model")->str("") : "";
                            pr.pack = item.get("pack") ? item.get("pack")->str("") : "";
                            pr.profile = item.get("profile") ? item.get("profile")->str("") : "";
                            if (const JsonVal* v = item.get("vram_reserve_mb")) pr.vram_reserve_mb = (int)v->num(500);
                            if (const JsonVal* v = item.get("ram_experts_mb"))  pr.ram_experts_mb  = (int)v->num(0);
                            if (const JsonVal* v = item.get("threads"))         pr.threads         = (int)v->num(0);
                            if (const JsonVal* v = item.get("max_ctx"))         pr.max_ctx         = (int)v->num(65536);
                            if (!pr.model.empty()) {
                                if (pr.name.empty()) pr.name = derive_model_id(pr.model);
                                if (pr.id.empty()) pr.id = pr.name;
                                presets.push_back(std::move(pr));
                            }
                        }
                    }
                }
            }
        }

        // 2. Fallback: auto-generate presets for scanned Qwen4 models when presets.json has none
        if (presets.empty()) {
            auto low_str = [](std::string s) {
                for (char& c : s) c = (char)std::tolower((unsigned char)c);
                return s;
            };
            for (const auto& m : models) {
                std::string ml = low_str(m.name);
                if (ml.find("qwen4") == std::string::npos) continue;
                PresetItem pr;
                pr.id = derive_model_id(m.path);
                pr.name = pr.id;
                pr.model = m.path;
                for (const auto& pk : packs) {
                    std::string pkl = low_str(pk.name);
                    if ((ml.find("iq2_xs") != std::string::npos && ml.find("lpf") == std::string::npos && pkl.find("iq2_xs") != std::string::npos) ||
                        (ml.find("iq3_xxs") != std::string::npos && pkl == "experts.pack")) {
                        pr.pack = pk.path;
                        break;
                    }
                }
                for (const auto& pf : profiles) {
                    std::string pfl = low_str(pf.name);
                    if ((ml.find("iq3_xxs") != std::string::npos && pfl.find("iq3_xxs") != std::string::npos) ||
                        (ml.find("lpf") != std::string::npos && pfl.find("lpf") != std::string::npos) ||
                        (ml.find("-jp-") != std::string::npos && pfl.find("-jp") != std::string::npos) ||
                        (ml.find("iq2_xs") != std::string::npos && ml.find("lpf") == std::string::npos && pfl == "expert-profile.txt")) {
                        pr.profile = pf.path;
                        break;
                    }
                }
                presets.push_back(std::move(pr));
            }
        }

        std::string j = "{\"dir\":\"" + json_escape(scan_dir) + "\",\"presets\":[";
        for (size_t i = 0; i < presets.size(); ++i) {
            const auto& pr = presets[i];
            std::error_code ec;
            bool m_ok = !pr.model.empty() && fs::exists(fs::path(pr.model), ec);
            bool pk_ok = !pr.pack.empty() && fs::exists(fs::path(pr.pack), ec);
            bool pf_ok = !pr.profile.empty() && fs::exists(fs::path(pr.profile), ec);
            if (i) j += ",";
            j += "{\"id\":\"" + json_escape(pr.id)
               + "\",\"name\":\"" + json_escape(pr.name)
               + "\",\"description\":\"" + json_escape(pr.description)
               + "\",\"model\":\"" + json_escape(pr.model)
               + "\",\"pack\":\"" + json_escape(pr.pack)
               + "\",\"profile\":\"" + json_escape(pr.profile)
               + "\",\"vram_reserve_mb\":" + std::to_string(pr.vram_reserve_mb)
               + ",\"ram_experts_mb\":" + std::to_string(pr.ram_experts_mb)
               + ",\"threads\":" + std::to_string(pr.threads)
               + ",\"max_ctx\":" + std::to_string(pr.max_ctx)
               + ",\"model_ok\":" + std::string(m_ok ? "true" : "false")
               + ",\"pack_ok\":" + std::string(pk_ok ? "true" : "false")
               + ",\"profile_ok\":" + std::string(pf_ok ? "true" : "false") + "}";
        }
        j += "],\"models\":[";
        for (size_t i = 0; i < models.size(); ++i) {
            char szbuf[32]; std::snprintf(szbuf, sizeof(szbuf), "%.2f", models[i].size_gb);
            if (i) j += ",";
            j += "{\"name\":\"" + json_escape(models[i].name) + "\",\"path\":\"" + json_escape(models[i].path)
               + "\",\"size_gb\":" + szbuf + "}";
        }
        j += "],\"packs\":[";
        for (size_t i = 0; i < packs.size(); ++i) {
            char szbuf[32]; std::snprintf(szbuf, sizeof(szbuf), "%.2f", packs[i].size_gb);
            if (i) j += ",";
            j += "{\"name\":\"" + json_escape(packs[i].name) + "\",\"path\":\"" + json_escape(packs[i].path)
               + "\",\"size_gb\":" + szbuf + "}";
        }
        j += "],\"profiles\":[";
        for (size_t i = 0; i < profiles.size(); ++i) {
            if (i) j += ",";
            j += "{\"name\":\"" + json_escape(profiles[i].name) + "\",\"path\":\"" + json_escape(profiles[i].path) + "\"}";
        }
        j += "]}";
        send_json(sock, 200, "OK", j);
    }

    void handle_model_load(SOCKET sock, const HttpRequest& req) {
        JsonVal body;
        if (!parse_json(req.body, body) || body.type != JsonVal::JOBJ) {
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
            return;
        }
        std::string model_path = body.get("model_path") ? body.get("model_path")->str("") : "";
        if (model_path.empty()) {
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing 'model_path'\"}}");
            return;
        }

        EngineConfig ncfg = base_cfg;
        ncfg.shard1_path  = model_path;
        ncfg.shard2_path  = body.get("shard2_path")  ? body.get("shard2_path")->str("")  : "";
        ncfg.pack_path    = body.get("pack_path")    ? body.get("pack_path")->str("")    : "";
        ncfg.profile_path = body.get("profile_path") ? body.get("profile_path")->str("") : "";
        if (const JsonVal* v = body.get("vram_reserve"))    ncfg.vram_reserve_mib = (int)v->num(ncfg.vram_reserve_mib);
        if (const JsonVal* v = body.get("vram_reserve_mb")) ncfg.vram_reserve_mib = (int)v->num(ncfg.vram_reserve_mib);
        if (const JsonVal* v = body.get("ram_experts"))     ncfg.ram_experts_mib  = (int)v->num(0);
        if (const JsonVal* v = body.get("ram_experts_mb"))  ncfg.ram_experts_mib  = (int)v->num(0);
        if (const JsonVal* v = body.get("threads"))      ncfg.cpu_threads      = (int)v->num(0);
        if (const JsonVal* v = body.get("max_ctx"))      ncfg.max_ctx          = std::max(512, (int)v->num(ncfg.max_ctx));
        std::string new_model_id = body.get("model_id") ? body.get("model_id")->str("") : "";
        if (new_model_id.empty()) new_model_id = derive_model_id(model_path);

        std::lock_guard<std::mutex> lock(eng_mtx);
        loading.store(true, std::memory_order_relaxed);
        load_error.clear();
        try {
            // Free current engine VRAM/RAM first before loading the new model
            eng_ptr.reset();
            cached_tokens.clear();
            cached_prompt_text.clear();
            pos = 0;

            auto t0 = std::chrono::steady_clock::now();
            auto next_eng = std::make_unique<Qwen4HyperEngine>();
            next_eng->init(ncfg);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            base_cfg = next_eng->cfg;
            scfg.model_id = new_model_id;
            eng_ptr = std::move(next_eng);
            loading.store(false, std::memory_order_relaxed);

            std::fprintf(stderr, "[Server] Loaded model '%s' in %.2f s | VRAM=%d, RAM=%d, NVMe=%d | Threads=%d\n",
                         scfg.model_id.c_str(), sec, eng_ptr->n_vram_experts, eng_ptr->n_ram_experts,
                         Q4_N_LAYERS * Q4_N_EXP - eng_ptr->n_vram_experts - eng_ptr->n_ram_experts,
                         eng_ptr->cfg.cpu_threads);
            std::fflush(stderr);

            char sbuf[32]; std::snprintf(sbuf, sizeof(sbuf), "%.2f", sec);
            std::string j = "{\"status\":\"ok\",\"model\":\"" + json_escape(scfg.model_id)
                + "\",\"load_sec\":" + sbuf
                + ",\"vram_experts\":" + std::to_string(eng_ptr->n_vram_experts)
                + ",\"ram_experts\":" + std::to_string(eng_ptr->n_ram_experts)
                + ",\"threads\":" + std::to_string(eng_ptr->cfg.cpu_threads)
                + ",\"max_ctx\":" + std::to_string(eng_ptr->cfg.max_ctx) + "}";
            send_json(sock, 200, "OK", j);
        } catch (const std::exception& e) {
            load_error = e.what();
            loading.store(false, std::memory_order_relaxed);
            std::fprintf(stderr, "[Server] Model load failed: %s\n", e.what());
            std::fflush(stderr);
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(e.what()) + "\"}}");
        }
    }

    void handle_model_unload(SOCKET sock) {
        std::lock_guard<std::mutex> lock(eng_mtx);
        loading.store(true, std::memory_order_relaxed);
        eng_ptr.reset();
        cached_tokens.clear();
        cached_prompt_text.clear();
        pos = 0;
        load_error.clear();
        loading.store(false, std::memory_order_relaxed);
        std::fprintf(stderr, "[Server] Model unloaded (VRAM/RAM freed).\n");
        std::fflush(stderr);
        send_json(sock, 200, "OK", "{\"status\":\"unloaded\"}");
    }

    void handle_web_search(SOCKET sock, const HttpRequest& req) {
        JsonVal body;
        if (!parse_json(req.body, body) || body.type != JsonVal::JOBJ) {
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
            return;
        }
        std::string query = body.get("query") ? body.get("query")->str("") : "";
        int max_res = body.get("max_results") ? (int)body.get("max_results")->num(5) : 5;
        if (query.empty()) {
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing 'query'\"}}");
            return;
        }
        auto sr = q4web::web_search(query, max_res);
        std::fprintf(stderr, "[Tool] web_search(\"%s\") -> %s (%zu results, provider=%s)\n",
                     query.c_str(), sr.ok ? "ok" : sr.error.c_str(), sr.results.size(), sr.provider.c_str());
        std::fflush(stderr);
        if (!sr.ok) {
            send_json(sock, 502, "Bad Gateway", "{\"error\":{\"message\":\"" + json_escape(sr.error) + "\"}}");
            return;
        }
        std::string text;
        std::string j = "{\"provider\":\"" + json_escape(sr.provider) + "\",\"results\":[";
        for (size_t i = 0; i < sr.results.size(); ++i) {
            const auto& r = sr.results[i];
            if (i) j += ",";
            j += "{\"title\":\"" + json_escape(r.title) + "\",\"url\":\"" + json_escape(r.url)
               + "\",\"snippet\":\"" + json_escape(r.snippet) + "\"}";
            text += "[" + std::to_string(i + 1) + "] " + r.title + "\nURL: " + r.url + "\n" + r.snippet + "\n\n";
        }
        j += "],\"text\":\"" + json_escape(text) + "\"}";
        send_json(sock, 200, "OK", j);
    }

    void handle_web_fetch(SOCKET sock, const HttpRequest& req) {
        JsonVal body;
        if (!parse_json(req.body, body) || body.type != JsonVal::JOBJ) {
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
            return;
        }
        std::string url = body.get("url") ? body.get("url")->str("") : "";
        size_t max_chars = body.get("max_chars") ? (size_t)body.get("max_chars")->num(6000) : 6000;
        if (url.empty()) {
            send_json(sock, 400, "Bad Request", "{\"error\":{\"message\":\"Missing 'url'\"}}");
            return;
        }
        auto fr = q4web::web_fetch(url, max_chars);
        std::fprintf(stderr, "[Tool] web_fetch(\"%s\") -> %s (status=%d, %zu bytes)\n",
                     url.c_str(), fr.ok ? "ok" : fr.error.c_str(), fr.status, fr.content.size());
        std::fflush(stderr);
        if (!fr.ok) {
            send_json(sock, 502, "Bad Gateway", "{\"error\":{\"message\":\"" + json_escape(fr.error) + "\"}}");
            return;
        }
        std::string j = "{\"url\":\"" + json_escape(fr.url) + "\",\"title\":\"" + json_escape(fr.title)
            + "\",\"status\":" + std::to_string(fr.status)
            + ",\"content\":\"" + json_escape(fr.content) + "\"}";
        send_json(sock, 200, "OK", j);
    }

    void handle_client(SOCKET sock) {
        try {
            HttpRequest req;
            if (recv_http_request(sock, req)) {
                if (req.method == "OPTIONS") {
                    send_cors_preflight(sock);
                } else if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
                    send_html_webui(sock);
                } else if (req.method == "GET" && req.path == "/health") {
                    bool is_loading = loading.load(std::memory_order_relaxed);
                    bool loaded = (!is_loading && eng_ptr != nullptr);
                    const char* st_str = is_loading ? "loading" : (loaded ? "ok" : "no_model");
                    int vram_e = loaded ? eng_ptr->n_vram_experts : 0;
                    int ram_e  = loaded ? eng_ptr->n_ram_experts  : 0;
                    int mctx   = loaded ? eng_ptr->cfg.max_ctx    : base_cfg.max_ctx;
                    int nth    = loaded ? eng_ptr->cfg.cpu_threads : base_cfg.cpu_threads;
                    std::string j = "{\"status\":\"" + std::string(st_str)
                        + "\",\"model_loaded\":" + (loaded ? "true" : "false")
                        + ",\"loading\":" + (is_loading ? "true" : "false")
                        + ",\"load_error\":\"" + json_escape(load_error)
                        + "\",\"model\":\"" + json_escape(loaded ? scfg.model_id : "")
                        + "\",\"model_path\":\"" + json_escape(base_cfg.shard1_path)
                        + "\",\"pack_path\":\"" + json_escape(base_cfg.pack_path)
                        + "\",\"profile_path\":\"" + json_escape(base_cfg.profile_path)
                        + "\",\"models_dir\":\"" + json_escape(scfg.models_dir)
                        + "\",\"max_ctx\":" + std::to_string(mctx)
                        + ",\"basin_w\":" + std::to_string(std::min(mctx, BASIN_W))
                        + ",\"vram_experts\":" + std::to_string(vram_e)
                        + ",\"ram_experts\":" + std::to_string(ram_e)
                        + ",\"threads\":" + std::to_string(nth)
                        + ",\"ctx_pos\":" + std::to_string(pos) + "}";
                    send_json(sock, 200, "OK", j);
                } else if (req.method == "POST" && req.path == "/reset") {
                    std::lock_guard<std::mutex> lock(eng_mtx);
                    if (eng_ptr) {
                        eng_ptr->cu.check(eng_ptr->cu.cuCtxSetCurrent(eng_ptr->ctx), "cuCtxSetCurrent");
                        eng_ptr->reset_state();
                    }
                    cached_tokens.clear();
                    cached_prompt_text.clear();
                    pos = 0;
                    send_json(sock, 200, "OK", "{\"status\":\"reset\"}");
                } else if (req.method == "POST" && req.path == "/api/models/scan") {
                    handle_models_scan(sock, req);
                } else if (req.method == "POST" && req.path == "/api/model/load") {
                    handle_model_load(sock, req);
                } else if (req.method == "POST" && req.path == "/api/model/unload") {
                    handle_model_unload(sock);
                } else if (req.method == "POST" && req.path == "/api/tools/web_search") {
                    handle_web_search(sock, req);
                } else if (req.method == "POST" && req.path == "/api/tools/web_fetch") {
                    handle_web_fetch(sock, req);
                } else if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
                    int64_t now = (int64_t)std::time(nullptr);
                    std::string j = "{\"object\":\"list\",\"data\":[";
                    if (eng_ptr) {
                        j += "{\"id\":\"" + json_escape(scfg.model_id)
                           + "\",\"object\":\"model\",\"created\":" + std::to_string(now)
                           + ",\"owned_by\":\"qwen4-hyper\"}";
                    }
                    j += "]}";
                    send_json(sock, 200, "OK", j);
                } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
                    handle_chat_or_completion(sock, req, true);
                } else if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
                    handle_chat_or_completion(sock, req, false);
                } else {
                    send_json(sock, 404, "Not Found", "{\"error\":{\"message\":\"Endpoint not found\",\"type\":\"invalid_request_error\"}}");
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[HTTP ERROR] %s\n", e.what());
            std::fflush(stderr);
            send_json(sock, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(e.what()) + "\",\"type\":\"server_error\"}}");
        }
        shutdown(sock, SD_BOTH);
        closesocket(sock);
    }

public:
    OpenAIServer(std::unique_ptr<Qwen4HyperEngine>& e, const EngineConfig& bcfg, const ServerConfig& cfg, std::atomic<bool>& sf)
        : eng_ptr(e), base_cfg(bcfg), scfg(cfg), stop_flag(sf) {}

    int run() {
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            std::fprintf(stderr, "FATAL: WSAStartup failed\n");
            return 1;
        }
        SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (srv == INVALID_SOCKET) {
            std::fprintf(stderr, "FATAL: socket() failed\n");
            WSACleanup();
            return 1;
        }
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((u_short)scfg.port);
        if (scfg.host == "0.0.0.0" || scfg.host.empty()) {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else if (inet_pton(AF_INET, scfg.host.c_str(), &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        }

        if (bind(srv, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
            std::fprintf(stderr, "FATAL: bind(%s:%d) failed (err=%d)\n", scfg.host.c_str(), scfg.port, WSAGetLastError());
            closesocket(srv);
            WSACleanup();
            return 1;
        }
        if (listen(srv, SOMAXCONN) == SOCKET_ERROR) {
            std::fprintf(stderr, "FATAL: listen() failed\n");
            closesocket(srv);
            WSACleanup();
            return 1;
        }

        int mctx = eng_ptr ? eng_ptr->cfg.max_ctx : base_cfg.max_ctx;
        std::fprintf(stderr, "[Server] Web UI  : http://%s:%d/\n"
                             "[Server] API Base: http://%s:%d/v1 (model=%s, max_ctx=%d, BasinKV W=%d)\n"
                             "[Server] Endpoints: GET /, GET /health, POST /reset, POST /api/models/scan, POST /api/model/load, POST /api/model/unload, GET /v1/models, POST /v1/chat/completions\n"
                             "[Server] Press Ctrl+C to stop.\n",
                     scfg.host.c_str(), scfg.port,
                     scfg.host.c_str(), scfg.port, (eng_ptr ? scfg.model_id.c_str() : "(none - load via Web UI)"),
                     mctx, std::min(mctx, BASIN_W));
        std::fflush(stderr);

        while (!stop_flag.load(std::memory_order_relaxed)) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(srv, &rfds);
            timeval tv{ 0, 200000 }; // 200ms poll for Ctrl+C
            int r = select(0, &rfds, nullptr, nullptr, &tv);
            if (r > 0 && FD_ISSET(srv, &rfds)) {
                SOCKET cli = accept(srv, nullptr, nullptr);
                if (cli != INVALID_SOCKET) {
                    int nodelay = 1;
                    setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));
                    std::thread([this, cli]() { handle_client(cli); }).detach();
                }
            }
        }

        std::fprintf(stderr, "\n[Server] Shutting down cleanly.\n");
        closesocket(srv);
        WSACleanup();
        return 0;
    }
};

} // namespace q4http
