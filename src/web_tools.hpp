#pragma once
// Built-in zero-dependency Web Search (DuckDuckGo + Bing RSS fallback) and Web Fetch via WinHTTP.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winhttp.h>
#pragma comment(lib, "winhttp.lib")

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace q4web {

inline std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}

inline std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

inline std::string utf8_truncate(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t n = max_bytes;
    while (n > 0 && (((unsigned char)s[n] & 0xC0) == 0x80)) --n;
    return s.substr(0, n);
}

inline std::string url_encode(const std::string& s) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back((char)c);
        } else if (c == ' ') {
            out.push_back('+');
        } else {
            out.push_back('%');
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 0xF]);
        }
    }
    return out;
}

inline std::string url_decode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int a = hv(s[i + 1]), b = hv(s[i + 2]);
            if (a >= 0 && b >= 0) {
                out.push_back((char)((a << 4) | b));
                i += 2;
                continue;
            }
        } else if (s[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(s[i]);
    }
    return out;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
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

inline std::string decode_html_entities(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            size_t semi = s.find(';', i + 1);
            if (semi != std::string::npos && semi - i <= 10) {
                std::string ent = s.substr(i + 1, semi - i - 1);
                if (ent == "amp") { out.push_back('&'); i = semi; continue; }
                if (ent == "lt") { out.push_back('<'); i = semi; continue; }
                if (ent == "gt") { out.push_back('>'); i = semi; continue; }
                if (ent == "quot") { out.push_back('"'); i = semi; continue; }
                if (ent == "apos" || ent == "#39" || ent == "#x27") { out.push_back('\''); i = semi; continue; }
                if (ent == "nbsp") { out.push_back(' '); i = semi; continue; }
                if (ent.size() >= 2 && ent[0] == '#') {
                    uint32_t cp = 0;
                    bool ok = false;
                    if (ent[1] == 'x' || ent[1] == 'X') {
                        ok = std::sscanf(ent.c_str() + 2, "%x", &cp) == 1;
                    } else {
                        ok = std::sscanf(ent.c_str() + 1, "%u", &cp) == 1;
                    }
                    if (ok && cp > 0) { append_utf8_cp(out, cp); i = semi; continue; }
                }
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

inline std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

inline std::string ci_lower(const std::string& s) {
    std::string r = s;
    for (char& c : r) c = (char)std::tolower((unsigned char)c);
    return r;
}

inline std::string strip_tags_simple(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_tag = false;
    for (char c : s) {
        if (c == '<') { in_tag = true; continue; }
        if (c == '>') { in_tag = false; continue; }
        if (!in_tag) out.push_back(c);
    }
    return trim_ws(decode_html_entities(out));
}

inline std::string extract_html_title(const std::string& html) {
    std::string low = ci_lower(html);
    size_t a = low.find("<title");
    if (a == std::string::npos) return {};
    size_t gt = low.find('>', a);
    if (gt == std::string::npos) return {};
    size_t b = low.find("</title>", gt + 1);
    if (b == std::string::npos || b <= gt + 1) return {};
    return strip_tags_simple(html.substr(gt + 1, b - gt - 1));
}

// Truncate a UTF-8 string to at most `max_chars` Unicode codepoints (not raw bytes!)
inline std::string utf8_truncate_chars(const std::string& s, size_t max_chars) {
    size_t chars = 0;
    size_t i = 0;
    while (i < s.size()) {
        if (((unsigned char)s[i] & 0xC0) != 0x80) {
            if (chars >= max_chars) return s.substr(0, i);
            chars++;
        }
        i++;
    }
    return s;
}

inline std::string html_to_text(const std::string& html, size_t max_chars = 6000) {
    std::string low = ci_lower(html);

    // Prefer <article> or <main> body when present and substantial, so hero/nav chrome doesn't burn the budget
    size_t scan_start = 0, scan_end = html.size();
    auto try_focus = [&](const char* open_t, const char* close_t) -> bool {
        size_t o = low.find(open_t);
        if (o == std::string::npos) return false;
        size_t gt = low.find('>', o);
        if (gt == std::string::npos) return false;
        size_t c = low.rfind(close_t);
        if (c != std::string::npos && c > gt + 600) {
            scan_start = gt + 1;
            scan_end = c;
            return true;
        }
        return false;
    };
    if (!try_focus("<article", "</article>")) {
        try_focus("<main", "</main>");
    }

    std::string out;
    out.reserve(std::min(scan_end - scan_start, max_chars * 3 + 1024));

    auto skip_block = [&](size_t& i, const char* close_tag) {
        size_t p = low.find(close_tag, i);
        if (p == std::string::npos || p >= scan_end) i = scan_end;
        else i = p + std::strlen(close_tag);
    };

    for (size_t i = scan_start; i < scan_end; ) {
        if (html[i] == '<') {
            if (low.compare(i, 4, "<!--") == 0) { skip_block(i, "-->"); continue; }
            if (low.compare(i, 7, "<script") == 0) { skip_block(i, "</script>"); continue; }
            if (low.compare(i, 6, "<style") == 0) { skip_block(i, "</style>"); continue; }
            if (low.compare(i, 9, "<noscript") == 0) { skip_block(i, "</noscript>"); continue; }
            if (low.compare(i, 4, "<svg") == 0) { skip_block(i, "</svg>"); continue; }
            if (low.compare(i, 6, "<aside") == 0 && (i + 6 >= low.size() || low[i + 6] == '>' || std::isspace((unsigned char)low[i + 6]))) { skip_block(i, "</aside>"); continue; }
            if (low.compare(i, 4, "<nav") == 0 && (i + 4 >= low.size() || low[i + 4] == '>' || std::isspace((unsigned char)low[i + 4]))) { skip_block(i, "</nav>"); continue; }
            if (low.compare(i, 7, "<header") == 0 && (i + 7 >= low.size() || low[i + 7] == '>' || std::isspace((unsigned char)low[i + 7]))) { skip_block(i, "</header>"); continue; }
            if (low.compare(i, 7, "<footer") == 0 && (i + 7 >= low.size() || low[i + 7] == '>' || std::isspace((unsigned char)low[i + 7]))) { skip_block(i, "</footer>"); continue; }
            if (low.compare(i, 5, "<head") == 0 && (i + 5 >= low.size() || low[i + 5] == '>' || std::isspace((unsigned char)low[i + 5]))) {
                skip_block(i, "</head>");
                continue;
            }
            size_t gt = html.find('>', i + 1);
            if (gt == std::string::npos || gt >= scan_end) break;
            std::string tag = low.substr(i + 1, std::min<size_t>(12, gt - i - 1));
            if (tag.rfind("br", 0) == 0 || tag.rfind("/p", 0) == 0 || tag.rfind("/div", 0) == 0 ||
                tag.rfind("/li", 0) == 0 || tag.rfind("/tr", 0) == 0 || tag.rfind("/h", 0) == 0 ||
                tag.rfind("p>", 0) == 0 || tag.rfind("li", 0) == 0) {
                if (!out.empty() && out.back() != '\n') out.push_back('\n');
            } else if (!out.empty() && !std::isspace((unsigned char)out.back())) {
                out.push_back(' ');
            }
            i = gt + 1;
            continue;
        }
        out.push_back(html[i++]);
    }

    out = decode_html_entities(out);

    // Collapse whitespace & excessive blank lines
    std::string clean;
    clean.reserve(out.size());
    int nl_run = 0;
    bool prev_sp = false;
    for (char c : out) {
        if (c == '\r') continue;
        if (c == '\n') {
            if (nl_run < 2) clean.push_back('\n');
            nl_run++;
            prev_sp = true;
        } else if (c == ' ' || c == '\t') {
            if (!prev_sp && !clean.empty()) clean.push_back(' ');
            prev_sp = true;
        } else {
            clean.push_back(c);
            nl_run = 0;
            prev_sp = false;
        }
    }
    clean = trim_ws(clean);
    std::string trunc = utf8_truncate_chars(clean, max_chars);
    if (trunc.size() < clean.size()) {
        clean = trunc + "\n...[truncated]";
    }
    return clean;
}

struct HttpGetResult {
    bool ok = false;
    int status = 0;
    std::string content_type;
    std::string body;
    std::string error;
};

inline HttpGetResult http_get(const std::string& url, size_t max_bytes = 262144, int timeout_ms = 12000) {
    HttpGetResult res;
    std::wstring wurl = utf8_to_wide(url);
    if (wurl.empty()) { res.error = "Invalid URL"; return res; }

    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    wchar_t host[512]{}, path[2048]{};
    uc.lpszHostName = host; uc.dwHostNameLength = 512;
    uc.lpszUrlPath = path;  uc.dwUrlPathLength = 2048;
    if (!WinHttpCrackUrl(wurl.c_str(), (DWORD)wurl.size(), 0, &uc)) {
        res.error = "Failed to parse URL (must start with http:// or https://)";
        return res;
    }
    if (uc.nScheme != INTERNET_SCHEME_HTTP && uc.nScheme != INTERNET_SCHEME_HTTPS) {
        res.error = "Only http:// and https:// URLs are supported";
        return res;
    }

    HINTERNET hSess = WinHttpOpen(
        L"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSess) { res.error = "WinHttpOpen failed"; return res; }

    WinHttpSetTimeouts(hSess, 5000, 5000, timeout_ms, timeout_ms);
    DWORD decomp = WINHTTP_DECOMPRESSION_FLAG_ALL;
    WinHttpSetOption(hSess, WINHTTP_OPTION_DECOMPRESSION, &decomp, sizeof(decomp));

    HINTERNET hConn = WinHttpConnect(hSess, host, uc.nPort, 0);
    if (!hConn) {
        WinHttpCloseHandle(hSess);
        res.error = "WinHttpConnect failed";
        return res;
    }

    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hReq = WinHttpOpenRequest(hConn, L"GET", path[0] ? path : L"/", nullptr,
                                        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hReq) {
        WinHttpCloseHandle(hConn);
        WinHttpCloseHandle(hSess);
        res.error = "WinHttpOpenRequest failed";
        return res;
    }

    DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hReq, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));
    WinHttpAddRequestHeaders(hReq, L"Accept-Language: ja,en-US;q=0.9,en;q=0.8\r\n", (DWORD)-1L, WINHTTP_ADDREQ_FLAG_ADD);

    BOOL sent = WinHttpSendRequest(hReq, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0);
    if (sent && WinHttpReceiveResponse(hReq, nullptr)) {
        DWORD status = 0, slen = sizeof(status);
        WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status, &slen, WINHTTP_NO_HEADER_INDEX);
        res.status = (int)status;

        wchar_t ct[256]{}; DWORD ctlen = sizeof(ct);
        if (WinHttpQueryHeaders(hReq, WINHTTP_QUERY_CONTENT_TYPE, WINHTTP_HEADER_NAME_BY_INDEX, ct, &ctlen, WINHTTP_NO_HEADER_INDEX)) {
            res.content_type = wide_to_utf8(ct);
        }

        char buf[8192];
        while (res.body.size() < max_bytes) {
            DWORD avail = 0;
            if (!WinHttpQueryDataAvailable(hReq, &avail) || avail == 0) break;
            DWORD to_read = (DWORD)std::min<size_t>({ (size_t)avail, sizeof(buf), max_bytes - res.body.size() });
            DWORD got = 0;
            if (!WinHttpReadData(hReq, buf, to_read, &got) || got == 0) break;
            res.body.append(buf, got);
        }
        res.ok = (res.status >= 200 && res.status < 400);
        if (!res.ok) res.error = "HTTP " + std::to_string(res.status);
    } else {
        res.error = "HTTP request failed (err=" + std::to_string(GetLastError()) + ")";
    }

    WinHttpCloseHandle(hReq);
    WinHttpCloseHandle(hConn);
    WinHttpCloseHandle(hSess);
    return res;
}

struct SearchItem {
    std::string title;
    std::string url;
    std::string snippet;
};

inline std::vector<SearchItem> parse_ddg_html(const std::string& html, int max_results) {
    std::vector<SearchItem> items;
    size_t pos = 0;
    while ((int)items.size() < max_results) {
        size_t p = html.find("result__a", pos);
        if (p == std::string::npos) break;
        size_t a_start = html.rfind("<a", p);
        if (a_start == std::string::npos) { pos = p + 9; continue; }
        size_t a_gt = html.find('>', p);
        size_t a_end = html.find("</a>", a_gt);
        if (a_gt == std::string::npos || a_end == std::string::npos) break;

        std::string a_tag = html.substr(a_start, a_gt - a_start);
        std::string href;
        size_t hp = a_tag.find("href=\"");
        if (hp != std::string::npos) {
            size_t he = a_tag.find('"', hp + 6);
            if (he != std::string::npos) href = decode_html_entities(a_tag.substr(hp + 6, he - hp - 6));
        }
        // Unwrap DuckDuckGo redirect //duckduckgo.com/l/?uddg=...
        size_t u = href.find("uddg=");
        if (u != std::string::npos) {
            size_t ue = href.find('&', u + 5);
            href = url_decode(href.substr(u + 5, ue == std::string::npos ? std::string::npos : ue - u - 5));
        } else if (href.rfind("//", 0) == 0) {
            href = "https:" + href;
        }

        std::string title = strip_tags_simple(html.substr(a_gt + 1, a_end - a_gt - 1));
        std::string snippet;
        size_t next_a = html.find("result__a", a_end);
        size_t sp = html.find("result__snippet", a_end);
        if (sp != std::string::npos && (next_a == std::string::npos || sp < next_a)) {
            size_t sgt = html.find('>', sp);
            size_t send = html.find("</", sgt);
            if (sgt != std::string::npos && send != std::string::npos) {
                snippet = strip_tags_simple(html.substr(sgt + 1, send - sgt - 1));
            }
        }
        if (!href.empty() && !title.empty() && href.rfind("http", 0) == 0) {
            items.push_back({ title, href, snippet });
        }
        pos = a_end + 4;
    }
    return items;
}

inline std::vector<SearchItem> parse_bing_rss(const std::string& xml, int max_results) {
    std::vector<SearchItem> items;
    auto extract_tag = [](const std::string& block, const char* tag) -> std::string {
        std::string open = std::string("<") + tag + ">";
        std::string close = std::string("</") + tag + ">";
        size_t a = block.find(open);
        if (a == std::string::npos) return {};
        a += open.size();
        size_t b = block.find(close, a);
        if (b == std::string::npos) return {};
        std::string v = block.substr(a, b - a);
        if (v.rfind("<![CDATA[", 0) == 0 && v.size() >= 12) {
            v = v.substr(9, v.size() - 12);
        }
        return strip_tags_simple(v);
    };

    size_t pos = 0;
    while ((int)items.size() < max_results) {
        size_t a = xml.find("<item>", pos);
        if (a == std::string::npos) break;
        size_t b = xml.find("</item>", a + 6);
        if (b == std::string::npos) break;
        std::string blk = xml.substr(a + 6, b - a - 6);
        std::string title = extract_tag(blk, "title");
        std::string link  = extract_tag(blk, "link");
        // Unwrap Bing RSS redirect http://www.bing.com/apiclick.aspx?...&url=https%3a%2f%2f...
        size_t up = link.find("url=");
        if (up != std::string::npos && link.find("bing.com/apiclick") != std::string::npos) {
            size_t ue = link.find('&', up + 4);
            std::string dec = url_decode(link.substr(up + 4, ue == std::string::npos ? std::string::npos : ue - up - 4));
            if (dec.rfind("http", 0) == 0) link = dec;
        }
        std::string desc  = extract_tag(blk, "description");
        if (!link.empty() && !title.empty()) {
            items.push_back({ title, link, desc });
        }
        pos = b + 7;
    }
    return items;
}

struct SearchResponse {
    bool ok = false;
    std::string provider;
    std::vector<SearchItem> results;
    std::string error;
};

inline std::vector<SearchItem> parse_yahoo_jp_html(const std::string& html, int max_results) {
    std::vector<SearchItem> items;
    size_t pos = 0;
    while ((int)items.size() < max_results) {
        size_t card = html.find("sw-Card Algo", pos);
        if (card == std::string::npos) break;
        size_t next_card = html.find("sw-Card Algo", card + 12);
        size_t limit = (next_card == std::string::npos) ? html.size() : next_card;

        size_t tp = html.find("sw-Card__title", card);
        if (tp == std::string::npos || tp >= limit) { pos = card + 12; continue; }
        size_t a_start = html.find("<a ", tp);
        if (a_start == std::string::npos || a_start >= limit) { pos = card + 12; continue; }
        size_t a_gt = html.find('>', a_start);
        if (a_gt == std::string::npos || a_gt >= limit) { pos = card + 12; continue; }

        std::string a_tag = html.substr(a_start, a_gt - a_start);
        std::string href;
        size_t hp = a_tag.find("href=\"");
        if (hp != std::string::npos) {
            size_t he = a_tag.find('"', hp + 6);
            if (he != std::string::npos) href = decode_html_entities(a_tag.substr(hp + 6, he - hp - 6));
        }

        std::string title;
        size_t h3 = html.find("sw-Card__titleMain", a_gt);
        if (h3 != std::string::npos && h3 < limit) {
            size_t h3_gt = html.find('>', h3);
            size_t h3_end = html.find("</h3>", h3_gt);
            if (h3_gt != std::string::npos && h3_end != std::string::npos && h3_end < limit) {
                title = strip_tags_simple(html.substr(h3_gt + 1, h3_end - h3_gt - 1));
            }
        }

        std::string snippet;
        size_t sp = html.find("sw-Card__summary", a_gt);
        if (sp != std::string::npos && sp < limit) {
            size_t s_gt = html.find('>', sp);
            size_t s_end = html.find("</p>", s_gt);
            if (s_gt != std::string::npos && s_end != std::string::npos && s_end < limit) {
                snippet = strip_tags_simple(html.substr(s_gt + 1, s_end - s_gt - 1));
            }
        }

        if (!href.empty() && !title.empty() && href.rfind("http", 0) == 0) {
            items.push_back({ title, href, snippet });
        }
        pos = (next_card == std::string::npos) ? html.size() : next_card;
    }
    return items;
}

inline bool is_bing_poisoned_results(const std::string& query, const std::vector<SearchItem>& items) {
    if (items.empty()) return true;
    std::string qlow = ci_lower(query);
    if (qlow.find("windows") != std::string::npos || query.find("更新") != std::string::npos || query.find("保留") != std::string::npos) {
        return false;
    }
    int win_hits = 0;
    for (const auto& it : items) {
        std::string tl = ci_lower(it.title);
        if (tl.find("windows") != std::string::npos && (it.title.find("更新") != std::string::npos || it.title.find("アップデート") != std::string::npos || tl.find("update") != std::string::npos)) {
            win_hits++;
        }
    }
    return win_hits >= 2 || (items.size() == 1 && win_hits == 1);
}

inline SearchResponse web_search(const std::string& query, int max_results = 5) {
    SearchResponse out;
    if (query.empty()) { out.error = "Empty query"; return out; }
    max_results = std::clamp(max_results, 1, 10);
    std::string enc = url_encode(query);

    // 1. Primary: Yahoo! JAPAN Search (Google-backed index, zero CAPTCHA in JP, high Japanese accuracy)
    auto r1 = http_get("https://search.yahoo.co.jp/search?p=" + enc, 1048576, 10000);
    if (r1.ok) {
        out.results = parse_yahoo_jp_html(r1.body, max_results);
        if (!out.results.empty()) {
            out.ok = true;
            out.provider = "yahoo-jp";
            return out;
        }
    }

    // 2. Fallback: Bing RSS (with JP locale + poisoned Windows-Update fallback guard)
    auto r2 = http_get("https://www.bing.com/search?format=rss&setlang=ja-JP&cc=JP&q=" + enc, 262144, 10000);
    if (r2.ok) {
        auto bing_res = parse_bing_rss(r2.body, max_results);
        if (!bing_res.empty() && !is_bing_poisoned_results(query, bing_res)) {
            out.results = std::move(bing_res);
            out.ok = true;
            out.provider = "bing-rss";
            return out;
        }
    }

    // 3. Last resort: DuckDuckGo HTML lite
    auto r3 = http_get("https://html.duckduckgo.com/html/?q=" + enc, 262144, 10000);
    if (r3.ok) {
        out.results = parse_ddg_html(r3.body, max_results);
        if (!out.results.empty()) {
            out.ok = true;
            out.provider = "duckduckgo";
            return out;
        }
    }

    out.error = !r1.ok ? r1.error : (!r2.ok ? r2.error : (!r3.ok ? r3.error : "No search results found"));
    return out;
}

struct FetchResponse {
    bool ok = false;
    int status = 0;
    std::string url;
    std::string title;
    std::string content;
    std::string error;
};

inline FetchResponse web_fetch(const std::string& url, size_t max_chars = 6000) {
    FetchResponse out;
    out.url = url;
    max_chars = std::clamp<size_t>(max_chars, 500, 20000);
    auto r = http_get(url, 1048576, 12000);
    out.status = r.status;
    if (!r.ok) {
        out.error = r.error;
        return out;
    }
    std::string ct = ci_lower(r.content_type);
    bool is_html = (ct.find("html") != std::string::npos) ||
                   (ct.empty() && (r.body.find("<html") != std::string::npos || r.body.find("<HTML") != std::string::npos || r.body.find("<!DOCTYPE") != std::string::npos));
    if (is_html) {
        out.title = extract_html_title(r.body);
        out.content = html_to_text(r.body, max_chars);
    } else {
        std::string trunc = utf8_truncate_chars(r.body, max_chars);
        out.content = (trunc.size() < r.body.size()) ? (trunc + "\n...[truncated]") : r.body;
    }
    out.ok = true;
    return out;
}

} // namespace q4web
