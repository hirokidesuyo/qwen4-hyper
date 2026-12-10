#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "engine.hpp"
#include "http_server.hpp"

static std::atomic<bool> g_generating{false};
static std::atomic<bool> g_cancel{false};
static std::atomic<bool> g_serving{false};
static std::atomic<bool> g_server_stop{false};

static BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
        if (g_serving.load(std::memory_order_relaxed)) {
            g_server_stop.store(true, std::memory_order_relaxed);
            return TRUE;
        }
        if (g_generating.load(std::memory_order_relaxed)) {
            g_cancel.store(true, std::memory_order_relaxed);
            return TRUE;
        }
    }
    return FALSE;
}

static void print_usage() {
    std::fprintf(stderr,
        "Qwen4-Hyper: High-speed hybrid GPU/CPU/NVMe inference engine for Qwen4-35B-A3B\n"
        "Usage: qwen4-hyper.exe -m <model.gguf> [options]\n"
        "\nModel & Runtime:\n"
        "  -m, --model <path>        Path to GGUF model (single file or shard 1; auto-detects shard 2)\n"
        "  --shard1 <path>           Alias for --model (shard 1 of split GGUF)\n"
        "  --shard2 <path>           Optional shard 2 path (for split GGUF containing PLE table)\n"
        "  --pack <path>             Optional contiguous expert pack cache (auto-created on first run)\n"
        "  --profile <path>          Optional expert hotness profile (<layer> <expert> <hits>)\n"
        "  --kernel <path>           Optional CUDA kernel binary (.fatbin / .ptx / .cubin; alias: --cubin)\n"
        "  --threads <N>             CPU threads for cold experts (default: auto)\n"
        "  --vram-reserve <MiB>      VRAM headroom to leave free (default: 500)\n"
        "  --ram-experts <MiB>       RAM cache budget for warm experts (default: 0 = auto)\n"
        "  --max-ctx <N>             Max context length via BasinKV W=2048 (default: 65536)\n"
        "\nGeneration & Modes:\n"
        "  -p, --prompt <text>       Run single prompt with Qwen chat template\n"
        "  --raw-prompt <text>       Run raw prompt without chat template\n"
        "  --prompt-file <path>      Read UTF-8 prompt from file\n"
        "  --system <text>           Optional system prompt (used in chat / single prompt)\n"
        "  -n, --max-tokens <N>      Max tokens to generate (default: -1 = unlimited until EOS/ctx)\n"
        "  --temp <T>                Sampling temperature, 0 = greedy (default: 0.0)\n"
        "  --top-k <K>               Top-K sampling (default: 20)\n"
        "  --top-p <P>               Top-P sampling (default: 0.95)\n"
        "  --seed <S>                RNG seed (default: 42)\n"
        "  --think                   Enable thinking mode (<think>)\n"
        "  --bench [N]               Run decode speed benchmark for N tokens (default: 128)\n"
        "  --chat                    Interactive multi-turn chat mode (KV/GDN state preserved)\n"
        "  --serve                   Start Web UI & OpenAI-compatible HTTP/SSE server (-m optional)\n"
        "  --host <addr>             Server bind address (default: 127.0.0.1)\n"
        "  --port <N>                Server port (default: 8080)\n"
        "  --model-id <name>         Model ID reported by /v1/models (default: qwen4-35b-a3b)\n"
        "  --models-dir <path>       Default directory to scan for .gguf models in Web UI\n"
        "  -h, --help                Show this help message\n"
    );
}

static bool is_stop_token(const Qwen4Tokenizer& tok, int32_t id) {
    if (id == tok.eos_id || id == 248044 || id == 248046) return true;
    if (id >= 0 && (size_t)id < tok.id_to_token.size()) {
        const std::string& s = tok.id_to_token[(size_t)id];
        if (s == "<|im_end|>" || s == "<|endoftext|>") return true;
    }
    return false;
}

static void run_turn(
    Qwen4HyperEngine& eng,
    const std::vector<int32_t>& prompt_ids,
    int& pos,
    int max_tokens,
    float temp,
    float top_p,
    int top_k,
    std::mt19937& rng,
    bool stream_out,
    bool ignore_eos = false,
    bool reset_before = true)
{
    if (reset_before) {
        eng.reset_state();
        pos = 0;
    }
    eng.stat_vram_hits = 0;
    eng.stat_ram_hits  = 0;
    eng.stat_nvme_hits = 0;
    eng.reset_prof();

    if (prompt_ids.empty()) return;
    if (pos + (int)prompt_ids.size() >= eng.cfg.max_ctx) {
        std::fprintf(stderr, "\n[Warn] Context limit reached (%d / %d). Use /reset to clear.\n", pos, eng.cfg.max_ctx);
        return;
    }

    g_cancel.store(false, std::memory_order_relaxed);
    g_generating.store(true, std::memory_order_relaxed);

    auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    size_t pf_done = 0;
    if (!prompt_ids.empty()) {
        next_tok = eng.forward_prefill_batch(
            prompt_ids.data(), (int)prompt_ids.size(), pos, true, temp, top_p, top_k, &rng, &g_cancel);
        pos += (int)prompt_ids.size();
        pf_done = prompt_ids.size();
    }
    auto t1 = std::chrono::steady_clock::now();

    eng.stat_vram_hits = 0;
    eng.stat_ram_hits  = 0;
    eng.stat_nvme_hits = 0;
    eng.reset_prof();

    int generated = 0;
    std::string utf8_buf;
    auto flush_utf8 = [&](const std::string& piece) {
        utf8_buf += piece;
        size_t valid = 0;
        while (valid < utf8_buf.size()) {
            unsigned char c = (unsigned char)utf8_buf[valid];
            size_t need = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (valid + need > utf8_buf.size()) break;
            valid += need;
        }
        if (valid > 0) {
            std::fwrite(utf8_buf.data(), 1, valid, stdout);
            std::fflush(stdout);
            utf8_buf.erase(0, valid);
        }
    };

    auto t_dec0 = std::chrono::steady_clock::now();
    const int limit = (max_tokens > 0) ? max_tokens : (eng.cfg.max_ctx - pos);
    for (int step = 0; step < limit; ++step) {
        if (g_cancel.load(std::memory_order_relaxed)) break;
        if (!ignore_eos && is_stop_token(eng.tok, next_tok)) break;
        generated++;
        if (stream_out) {
            flush_utf8(eng.tok.decode_token(next_tok));
        }
        if (step + 1 >= limit || pos >= eng.cfg.max_ctx) break;
        next_tok = eng.forward_token(next_tok, pos++, true, temp, top_p, top_k, &rng);
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    bool was_cancelled = g_cancel.load(std::memory_order_relaxed);
    g_generating.store(false, std::memory_order_relaxed);
    g_cancel.store(false, std::memory_order_relaxed);

    if (stream_out) {
        if (!utf8_buf.empty()) {
            std::fwrite(utf8_buf.data(), 1, utf8_buf.size(), stdout);
        }
        if (was_cancelled) std::fprintf(stderr, "\n[Interrupted by Ctrl+C]");
        std::printf("\n");
        std::fflush(stdout);
    }

    double pf_sec  = std::chrono::duration<double>(t1 - t0).count();
    double dec_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    int dec_steps  = (generated > 1) ? (generated - 1) : 0;

    uint64_t dec_tot = eng.stat_vram_hits + eng.stat_ram_hits + eng.stat_nvme_hits;
    double v_pct = dec_tot ? 100.0 * eng.stat_vram_hits / dec_tot : 0.0;
    double r_pct = dec_tot ? 100.0 * eng.stat_ram_hits  / dec_tot : 0.0;
    double n_pct = dec_tot ? 100.0 * eng.stat_nvme_hits / dec_tot : 0.0;

    std::fprintf(stderr,
        "\n[Perf] Prefill: %zu tok in %.3f s (%.2f tok/s) | Decode: %d tok in %.3f s (%.2f tok/s) | Ctx: %d/%d\n"
        "[Hits] Decode Experts (%llu total): VRAM %.2f%% (%llu) | RAM %.2f%% (%llu) | NVMe %.2f%% (%llu)\n",
        pf_done, pf_sec, pf_done / std::max(pf_sec, 1e-6),
        generated, dec_sec, (dec_steps > 0 ? dec_steps / std::max(dec_sec, 1e-6) : 0.0),
        pos, eng.cfg.max_ctx,
        (unsigned long long)dec_tot,
        v_pct, (unsigned long long)eng.stat_vram_hits,
        r_pct, (unsigned long long)eng.stat_ram_hits,
        n_pct, (unsigned long long)eng.stat_nvme_hits);
    if (dec_steps > 0) {
        double dn = (double)dec_steps;
        std::fprintf(stderr,
            "[Prof] ms/tok: total=%.2f | embed+ple=%.2f | gpu_wait=%.2f | cpu_ram=%.2f (%llu calls) | cpu_nvme=%.2f (%llu calls) | promote=%.2f | lm_head=%.2f\n",
            (dec_sec * 1000.0) / dn,
            eng.prof_embed_ple_ms / dn,
            eng.prof_gpu_wait_ms / dn,
            eng.prof_cpu_ram_ms / dn, (unsigned long long)eng.prof_cpu_ram_calls,
            eng.prof_cpu_nvme_ms / dn, (unsigned long long)eng.prof_cpu_nvme_calls,
            eng.prof_promote_ms / dn,
            eng.prof_lm_head_ms / dn);
    }
}

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);

    EngineConfig cfg;
    q4http::ServerConfig scfg;
    std::string prompt;
    std::string system_prompt;
    std::string dump_profile_path;
    bool raw_prompt = false;
    bool enable_thinking = false;
    bool bench_mode = false;
    bool chat_mode = false;
    bool serve_mode = false;
    int max_tokens = -1; // -1 = unlimited (until EOS or max_ctx)
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 20;
    uint32_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](int n = 1) -> bool { return i + n < argc; };
        if ((a == "-p" || a == "--prompt") && need()) {
            prompt = argv[++i];
            raw_prompt = false;
        } else if (a == "--raw-prompt" && need()) {
            prompt = argv[++i];
            raw_prompt = true;
        } else if (a == "--prompt-file" && need()) {
            std::ifstream f(argv[++i], std::ios::binary);
            if (!f) { std::fprintf(stderr, "Failed to open prompt file\n"); return 1; }
            prompt.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        } else if (a == "--system" && need()) {
            system_prompt = argv[++i];
        } else if ((a == "-n" || a == "--max-tokens") && need()) {
            max_tokens = std::atoi(argv[++i]);
        } else if (a == "--temp" && need()) {
            temp = (float)std::atof(argv[++i]);
        } else if (a == "--top-k" && need()) {
            top_k = std::atoi(argv[++i]);
        } else if (a == "--top-p" && need()) {
            top_p = (float)std::atof(argv[++i]);
        } else if (a == "--seed" && need()) {
            seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        } else if (a == "--think") {
            enable_thinking = true;
        } else if (a == "--bench") {
            bench_mode = true;
            if (need() && argv[i + 1][0] != '-') max_tokens = std::atoi(argv[++i]);
            else max_tokens = 128;
        } else if (a == "--chat") {
            chat_mode = true;
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--host" && need()) {
            scfg.host = argv[++i];
        } else if (a == "--port" && need()) {
            scfg.port = std::atoi(argv[++i]);
        } else if (a == "--model-id" && need()) {
            scfg.model_id = argv[++i];
        } else if (a == "--models-dir" && need()) {
            scfg.models_dir = argv[++i];
        } else if (a == "--threads" && need()) {
            cfg.cpu_threads = std::atoi(argv[++i]);
        } else if (a == "--vram-reserve" && need()) {
            cfg.vram_reserve_mib = std::atoi(argv[++i]);
        } else if (a == "--ram-experts" && need()) {
            cfg.ram_experts_mib = std::atoi(argv[++i]);
        } else if (a == "--max-ctx" && need()) {
            cfg.max_ctx = std::atoi(argv[++i]);
        } else if ((a == "--kernel" || a == "--cubin") && need()) {
            cfg.cubin_path = argv[++i];
        } else if ((a == "-m" || a == "--model" || a == "--shard1") && need()) {
            cfg.shard1_path = argv[++i];
        } else if (a == "--shard2" && need()) {
            cfg.shard2_path = argv[++i];
        } else if (a == "--pack" && need()) {
            cfg.pack_path = argv[++i];
        } else if (a == "--profile" && need()) {
            cfg.profile_path = argv[++i];
        } else if (a == "--dump-profile" && need()) {
            dump_profile_path = argv[++i];
        } else if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage();
            return 1;
        }
    }

    if (cfg.shard1_path.empty() && !serve_mode) {
        std::fprintf(stderr, "Error: No model GGUF specified. Pass -m <model.gguf> or use --serve to load from Web UI.\n\n");
        print_usage();
        return 1;
    }

    try {
        std::unique_ptr<Qwen4HyperEngine> eng_ptr;
        if (!cfg.shard1_path.empty()) {
            auto t_load0 = std::chrono::steady_clock::now();
            eng_ptr = std::make_unique<Qwen4HyperEngine>();
            eng_ptr->init(cfg);
            auto t_load1 = std::chrono::steady_clock::now();
            double load_sec = std::chrono::duration<double>(t_load1 - t_load0).count();
            std::fprintf(stderr, "[Init] Loaded in %.2f s | Experts: VRAM=%d, RAM=%d, NVMe=%d | Threads=%d | MaxCtx=%d (BasinKV W=%d)\n",
                         load_sec, eng_ptr->n_vram_experts, eng_ptr->n_ram_experts,
                         Q4_N_LAYERS * Q4_N_EXP - eng_ptr->n_vram_experts - eng_ptr->n_ram_experts,
                         eng_ptr->cfg.cpu_threads, eng_ptr->cfg.max_ctx, std::min(eng_ptr->cfg.max_ctx, BASIN_W));
        }

        std::mt19937 rng(seed);
        int pos = 0;

        if (serve_mode) {
            scfg.default_thinking = enable_thinking;
            scfg.default_temp = temp;
            scfg.default_top_p = top_p;
            scfg.default_top_k = top_k;
            scfg.default_seed = seed;
            g_server_stop.store(false, std::memory_order_relaxed);
            g_serving.store(true, std::memory_order_relaxed);
            q4http::OpenAIServer srv(eng_ptr, cfg, scfg, g_server_stop);
            int rc = srv.run();
            g_serving.store(false, std::memory_order_relaxed);
            return rc;
        }

        Qwen4HyperEngine& eng = *eng_ptr;
        if (!dump_profile_path.empty()) eng.record_expert_hits = true;
        if (bench_mode) {
            std::string bp = eng.tok.apply_chat_template(
                "日本語で日本の四季それぞれの特徴と文化的背景を詳しく解説してください。", false);
            auto ids = eng.tok.encode(bp);
            std::fprintf(stderr, "[Bench] Running %d tokens (prompt=%zu tokens, greedy)...\n", max_tokens, ids.size());
            run_turn(eng, ids, pos, max_tokens, 0.0f, 0.95f, 20, rng, true, true, true);
        } else if (chat_mode) {
            std::fprintf(stderr, "[Chat] Multi-turn mode ready (MaxCtx=%d, max_tokens=%s). Commands: /reset, /ctx, /think, exit\n",
                         cfg.max_ctx, (max_tokens > 0 ? std::to_string(max_tokens).c_str() : "unlimited"));
            std::string line;
            bool first_turn = true;
            while (true) {
                std::fprintf(stderr, "\nUser> ");
                std::fflush(stderr);
                if (!std::getline(std::cin, line)) break;
                if (line == "exit" || line == "quit") break;
                if (line.empty()) continue;
                if (line == "/reset" || line == "/clear") {
                    eng.reset_state();
                    pos = 0;
                    first_turn = true;
                    std::fprintf(stderr, "[Chat] State reset (pos=0, BasinKV cold cache freed).\n");
                    continue;
                }
                if (line == "/ctx") {
                    std::fprintf(stderr, "[Ctx] pos=%d/%d | BasinKV cold_blocks=%d (%.1f MiB host RAM)\n",
                                 pos, cfg.max_ctx, eng.basin.n_cold, eng.basin.host_bytes_used() / 1048576.0);
                    continue;
                }
                if (line == "/think") {
                    enable_thinking = !enable_thinking;
                    std::fprintf(stderr, "[Chat] Thinking mode: %s\n", enable_thinking ? "ON" : "OFF");
                    continue;
                }
                std::string formatted;
                if (first_turn) {
                    if (!system_prompt.empty()) {
                        formatted = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
                    }
                    formatted += eng.tok.apply_chat_template(line, enable_thinking);
                } else {
                    formatted = "<|im_end|>\n" + eng.tok.apply_chat_template(line, enable_thinking);
                }
                auto ids = eng.tok.encode(formatted);
                run_turn(eng, ids, pos, max_tokens, temp, top_p, top_k, rng, true, false, first_turn);
                first_turn = false;
            }
        } else {
            if (prompt.empty()) {
                prompt = "日本の四季について簡潔に説明してください。";
            }
            std::string formatted;
            if (raw_prompt) {
                formatted = prompt;
            } else {
                if (!system_prompt.empty()) {
                    formatted = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
                }
                formatted += eng.tok.apply_chat_template(prompt, enable_thinking);
            }
            auto ids = eng.tok.encode(formatted);
            std::fprintf(stderr, "[Run] Prompt tokens: %zu | max_tokens: %s | temp: %.2f | max_ctx: %d\n",
                         ids.size(), (max_tokens > 0 ? std::to_string(max_tokens).c_str() : "unlimited"), temp, cfg.max_ctx);
            run_turn(eng, ids, pos, max_tokens, temp, top_p, top_k, rng, true, false, true);
        }
        if (!dump_profile_path.empty()) {
            if (eng.dump_expert_profile(dump_profile_path)) {
                std::fprintf(stderr, "[Profile] Wrote expert hit profile to %s\n", dump_profile_path.c_str());
            } else {
                std::fprintf(stderr, "[Profile] Failed to write %s\n", dump_profile_path.c_str());
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
