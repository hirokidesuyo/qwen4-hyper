#pragma once
// Qwen4-Hyper: High-speed hybrid GPU/CPU/NVMe inference engine for Qwen4-35B-A3B
// Platform: Windows x64 (AVX2/FMA) + NVIDIA GPU (Turing sm_75 through Blackwell via nvcuda.dll)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_drv.hpp"
#include "gguf.hpp"
#include "cpu_experts.hpp"
#include "tokenizer.hpp"
#include "basin_kv.hpp"
#include <psapi.h>

// Exact architecture geometry for Qwen4-35B-A3B
constexpr int Q4_N_LAYERS    = 40;
constexpr int Q4_N_EMBD      = 2048;
constexpr int Q4_HC          = 4;
constexpr int Q4_HC_DIM      = 8192;
constexpr int Q4_HC_LR       = 256;
constexpr int Q4_N_EXP       = 256;
constexpr int Q4_TOP_K       = 8;
constexpr int Q4_FFN_DIM     = 512;
constexpr int Q4_N_HEADS     = 16;
constexpr int Q4_N_KV_HEADS  = 2;
constexpr int Q4_HEAD_DIM    = 256;
constexpr int Q4_SSM_HEADS   = 32;
constexpr int Q4_SSM_KHEADS  = 16;
constexpr int Q4_SSM_STATE   = 128;
constexpr int Q4_CONV_DIM    = 8192;
constexpr int Q4_VOCAB       = 248320;
constexpr int Q4_PLE_LAYER   = 1;
constexpr int Q4_PLE_HEADS   = 16;
constexpr int Q4_PLE_HDIM    = 128;
constexpr int Q4_PLE_EOS     = 248044;
constexpr float Q4_RMS_EPS   = 1e-6f;

struct DevTensor {
    CUdeviceptr ptr = 0;
    uint32_t type = 0;
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
};

struct VramExpDesc {
    uint64_t gate_ptr[8];
    uint64_t up_ptr[8];
    uint64_t down_ptr[8];
    float    weight[8];
    int      gate_type;
    int      up_type;
    int      down_type;
    size_t   gate_rb;
    size_t   up_rb;
    size_t   down_rb;
    int      count;
};

struct ExpertLoc {
    uint8_t tier = 2; // 0 = VRAM (static or VRAM-LRU), 1 = RAM packed (static or RAM-LRU), 2 = NVMe (direct ReadFile)
    uint8_t is_static_ram = 0; // 1 = lives permanently in static RAM slab (eligible for zero-cost VRAM LRU promotion)
    int16_t vram_lru_slot = -1; // >=0 if currently residing in Dynamic VRAM LRU slot
    int16_t ram_lru_slot = -1;  // >=0 if currently residing in Dynamic RAM LRU slot
    uint16_t ram_hits = 0;
    CUdeviceptr vram_gate = 0, vram_up = 0, vram_down = 0;
    const uint8_t* host_gate = nullptr;
    const uint8_t* host_up   = nullptr;
    const uint8_t* host_down = nullptr;
    uint64_t off_gate = 0;
    uint64_t off_up   = 0;
    uint64_t off_down = 0;
};

struct LayerWeights {
    bool is_gdn = true;
    int sub_idx = 0; // 0..29 for GDN, 0..9 for Full Attn

    // Hyper-Connections
    DevTensor hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    DevTensor hc_ffn_norm,  hc_ffn_down_inject,  hc_ffn_up;

    // PLE (blk.1 only)
    DevTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // GDN
    DevTensor attn_qkv_gate, ssm_beta_alpha, ssm_conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;

    // Full Attn
    DevTensor attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;

    // MoE Router + Shared Expert
    DevTensor ffn_gate_inp, ffn_gate_inp_shexp;
    DevTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    // Routed Expert metadata
    uint32_t gate_type = 0, up_type = 0, down_type = 0;
    size_t gate_rb = 0, up_rb = 0, down_rb = 0;
    size_t gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
    ExpertLoc experts[Q4_N_EXP];
};

struct EngineConfig {
    std::string shard1_path;    // Required: single GGUF or shard 1 (-00001-of-00002.gguf)
    std::string shard2_path;    // Optional: shard 2 (auto-detected if split, or omitted for single GGUF)
    std::string profile_path;   // Optional: expert hotness profile (<layer> <expert> <hits>)
    std::string cubin_path;     // Optional: .fatbin / .ptx / .cubin path (auto-searched next to .exe)
    std::string pack_path;      // Optional: contiguous expert pack cache file for faster NVMe/RAM loading
    int max_ctx = 65536;
    int vram_reserve_mib = 500;
    int ram_experts_mib = 0;    // 0 = auto (use available physical RAM minus OS headroom)
    int cpu_threads = 0;        // 0 = auto (P-core / logical core topology detection)
};

class Qwen4HyperEngine {
public:
    CudaDrv cu;
    BasinKVManager basin;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUmodule mod = nullptr;
    CUstream st = nullptr;
    CUstream st_copy = nullptr;
    CUevent ev_route = nullptr;
    uint8_t* h_vram_stage = nullptr;
    bool vram_copy_pending = false;
    CUdeviceptr d_route_pkg = 0;
    uint8_t* h_route_pkg = nullptr;
    static constexpr size_t ROUTE_PKG_BYTES = Q4_N_EMBD * sizeof(float) + 8 * sizeof(int32_t) + 8 * sizeof(float);

    // CUDA kernel functions
    CUfunction fn_quant_q8_1 = nullptr;
    CUfunction fn_gemv_quant = nullptr;
    CUfunction fn_gemv_q8_0 = nullptr;
    CUfunction fn_gemv_q4_k = nullptr;
    CUfunction fn_gemv_q5_k = nullptr;
    CUfunction fn_gemv_q6_k = nullptr;
    CUfunction fn_gemv_iq4_xs = nullptr;
    CUfunction fn_gemv_bf16 = nullptr;
    CUfunction fn_gemv_f32 = nullptr;
    CUfunction fn_gemm_quant = nullptr;
    CUfunction fn_gemm_q8_0 = nullptr;
    CUfunction fn_gemm_q4_k = nullptr;
    CUfunction fn_gemm_q5_k = nullptr;
    CUfunction fn_gemm_q6_k = nullptr;
    CUfunction fn_gemm_iq4_xs = nullptr;
    CUfunction fn_gemm_bf16 = nullptr;
    CUfunction fn_gemm_f32 = nullptr;
    CUfunction fn_gr_norm_quant = nullptr;
    CUfunction fn_gr_write = nullptr;
    CUfunction fn_gr_split_silu_quant = nullptr;
    CUfunction fn_gr_gate_mean_quant = nullptr;
    CUfunction fn_ple_gate_norm = nullptr;
    CUfunction fn_ple_conv_res = nullptr;
    CUfunction fn_gdn_conv_l2_gates = nullptr;
    CUfunction fn_gdn_state_reg = nullptr;
    CUfunction fn_gdn_conv_l2_gates_batch = nullptr;
    CUfunction fn_gdn_state_reg_batch = nullptr;
    CUfunction fn_gdn_out_sigmoid_quant = nullptr;
    CUfunction fn_q_norm_rope_split = nullptr;
    CUfunction fn_k_norm_rope_store_kv = nullptr;
    CUfunction fn_gqa_decode_attn = nullptr;
    CUfunction fn_gqa_prefill_attn = nullptr;
    CUfunction fn_mul_sigmoid_q8_1 = nullptr;
    CUfunction fn_router_top8 = nullptr;
    CUfunction fn_moe_vram_gu = nullptr;
    CUfunction fn_moe_vram_down = nullptr;
    CUfunction fn_swiglu_q8_1 = nullptr;
    CUfunction fn_moe_combine = nullptr;
    CUfunction fn_argmax = nullptr;
    CUfunction fn_argmax_s1 = nullptr;
    CUfunction fn_argmax_s2 = nullptr;
    CUfunction fn_topk64_s1 = nullptr;
    CUfunction fn_topk64_s2 = nullptr;

    EngineConfig cfg;
    GgufFile gg1, gg2;
    Qwen4Tokenizer tok;
    SpinPool pool;

    // Host pointers for embedding & PLE table
    const uint8_t*  h_token_embd = nullptr;
    uint32_t        token_embd_type = GGML_BF16;
    size_t          token_embd_rb = 0;
    const uint8_t*  h_ple_table = nullptr;
    uint32_t        ple_table_type = GGML_Q8_0;
    size_t          ple_row_bytes = 0;

    // Model weights
    LayerWeights layers[Q4_N_LAYERS];
    DevTensor out_hc_norm, out_hc_down, out_hc_up, out_weight;

    // VRAM allocations to free
    std::vector<CUdeviceptr> vram_allocs;
    std::vector<uint8_t*>    ram_slabs;
    std::vector<std::pair<uint8_t*, size_t>> ram_slab_ranges;
    size_t                   total_ram_slab_bytes = 0;

    // Detect if Windows trimmed our WorkingSet (e.g. during idle/sleep/memory pressure) and bulk-prefetch RAM experts back
    void ensure_ram_resident() {
        if (total_ram_slab_bytes == 0 || ram_slab_ranges.empty()) return;
        PROCESS_MEMORY_COUNTERS pmc{};
        pmc.cb = sizeof(pmc);
        if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return;
        if (pmc.WorkingSetSize >= (total_ram_slab_bytes * 7) / 10) return;
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.reserve(ram_slab_ranges.size());
        for (const auto& kv : ram_slab_ranges) {
            if (kv.first && kv.second > 0) {
                ranges.push_back(WIN32_MEMORY_RANGE_ENTRY{ kv.first, kv.second });
            }
        }
        if (!ranges.empty()) {
            PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR)ranges.size(), ranges.data(), 0);
            std::fprintf(stderr, "[Mem] WorkingSet trimmed (%zu MiB < %zu MiB), bulk-prefetched RAM experts back into RAM\n",
                         (size_t)(pmc.WorkingSetSize / 1048576ull), (size_t)(total_ram_slab_bytes / 1048576ull));
            std::fflush(stderr);
        }
    }

    // Dynamic VRAM LRU ring (promotes hot session-specific static-RAM experts asynchronously via PCIe!)
    static constexpr int VRAM_LRU_SLOTS = 384;
    size_t vram_lru_slot_bytes = 1376256; // computed dynamically from max expert size (4096B aligned)
    CUdeviceptr d_vram_lru_arena = 0;
    int vram_lru_owner_layer[VRAM_LRU_SLOTS];
    int vram_lru_owner_exp[VRAM_LRU_SLOTS];
    uint8_t vram_lru_ref[VRAM_LRU_SLOTS]{};
    int vram_lru_head = 0;
    int vram_lru_filled = 0;

    // Dynamic RAM LRU ring for hot NVMe misses (direct async OVERLAPPED ReadFile + Clock protection!)
    static constexpr int LRU_SLOTS = 512;
    size_t lru_slot_bytes = 1376256; // computed dynamically from max expert size (4096B aligned)
    uint8_t* lru_slab = nullptr;
    int lru_owner_layer[LRU_SLOTS];
    int lru_owner_exp[LRU_SLOTS];
    uint8_t lru_ref[LRU_SLOTS]{};
    int lru_head = 0;
    HANDLE h_shard1_io = INVALID_HANDLE_VALUE;
    HANDLE h_pack_io = INVALID_HANDLE_VALUE;
    bool use_pack = false;
    uint64_t pack_off[Q4_N_LAYERS][Q4_N_EXP]{};
    HANDLE io_events[24]{};

    // Captured CUDA Graphs (all 40 layers + 40 Shared Experts + LM Head Greedy & Top-64 Sample!)
    CUgraphExec gdn_graph[Q4_N_LAYERS]{};
    CUgraphExec shexp_graph[Q4_N_LAYERS]{};
    CUgraphExec lm_graph_greedy = nullptr;
    CUgraphExec lm_graph_sample = nullptr;

    // Device-side token position for Full Attention CUDA Graphs
    CUdeviceptr d_pos = 0;
    int32_t*    h_pos = nullptr;

    // 65536-entry direct-mapped RAM cache + QD=16 async OVERLAPPED ReadFile for PLE n-gram rows (overlaps ALL of blk.0!)
    struct PleCacheEntry { uint64_t row = UINT64_MAX; float vals[Q4_PLE_HDIM]; };
    static constexpr int PLE_CACHE_SIZE = 65536;
    std::vector<PleCacheEntry> ple_cache;
    HANDLE h_shard2_io = INVALID_HANDLE_VALUE;
    uint64_t ple_table_file_off = 0;
    OVERLAPPED ple_ovs[16]{};
    HANDLE ple_events[16]{};
    HANDLE ple_wait_ev[16]{};
    uint8_t ple_io_buf[16][256]{};
    uint64_t ple_miss_rows[16]{};
    int ple_miss_h[16]{};
    int ple_n_miss = 0;
    int ple_n_io = 0;

    // Persistent state in VRAM
    CUdeviceptr d_gdn_past[30]{};
    CUdeviceptr d_gdn_state[30]{};
    CUdeviceptr d_k_cache[10]{};
    CUdeviceptr d_v_cache[10]{};
    CUdeviceptr d_ple_hist = 0;

    // Scratch buffers in VRAM
    CUdeviceptr d_r = 0, d_gr_xn = 0, d_gr_lo_inj = 0, d_gr_lo = 0, d_gr_gate = 0;
    CUdeviceptr d_inj_attn = 0, d_inj_ffn = 0;
    CUdeviceptr d_xn = 0, d_xq = 0, d_xq_hc = 0, d_xq_lo = 0, d_xq_4096 = 0;
    CUdeviceptr d_ple_emb = 0, d_ple_k = 0, d_ple_v = 0, d_ple_gated = 0, d_ple_conv_in = 0;
    CUdeviceptr d_qkv_gate = 0, d_beta_alpha = 0, d_qkv = 0, d_alpha = 0, d_beta = 0, d_gated = 0;
    CUdeviceptr d_qg = 0, d_k_raw = 0, d_v_raw = 0, d_q = 0, d_att = 0;
    CUdeviceptr d_ao = 0, d_fo = 0, d_fo_vram = 0, d_fo_cpu = 0;
    CUdeviceptr d_router_logits = 0, d_top8_ids = 0, d_top8_w = 0;
    CUdeviceptr d_sh_g = 0, d_sh_u = 0, d_sh_xq = 0, d_sg = 0;
    CUdeviceptr d_vram_h = 0, d_vram_hq = 0;
    CUdeviceptr d_logits = 0, d_argmax = 0;
    CUdeviceptr d_topk_tmp_v = 0, d_topk_tmp_i = 0;
    CUdeviceptr d_topk_pkg = 0, d_topk_out_v = 0, d_topk_out_i = 0;
    static constexpr size_t TOPK_PKG_BYTES = 64 * sizeof(float) + 64 * sizeof(int32_t);

    // Pinned host buffers for zero-stall GPU<->CPU sync
    float*   h_r = nullptr;
    float*   h_ple_emb = nullptr;
    float*   h_xn = nullptr;
    int32_t* h_top8_ids = nullptr;
    float*   h_top8_w = nullptr;
    float*   h_fo_cpu = nullptr;
    float*   h_logits = nullptr;
    int32_t* h_argmax = nullptr;
    uint8_t* h_topk_pkg = nullptr;
    float*   h_topk_vals = nullptr;
    int32_t* h_topk_ids = nullptr;

    // CPU scratchpad for cold experts
    CpuBlockQ8K cpu_xq[8];          // 2048 / 256
    CpuBlockQ8K cpu_hq[8][2];       // up to 8 cold experts, 512 / 256 = 2 blocks
    float       cpu_h[8][Q4_FFN_DIM];

    // Batched Prefill (Expert-Grouped GEMM) scratch buffers (lazily allocated)
    static constexpr int PREFILL_BATCH_MAX = 256;
    static constexpr size_t XQ_ROW_BYTES = (Q4_N_EMBD / 32) * 36;
    bool        prefill_bufs_ready = false;
    CUdeviceptr d_b_r = 0, d_b_ple = 0, d_b_fo = 0, d_b_sg = 0, d_b_inj = 0;
    CUdeviceptr d_b_xq = 0, d_b_fo_vram = 0, d_b_fo_cpu = 0;
    CUdeviceptr d_b_gr_xn = 0, d_b_work12 = 0, d_b_gated = 0, d_b_small = 0;
    CUdeviceptr d_b_xq_hc = 0, d_b_xn = 0, d_b_ao = 0;
    // Aliased slices inside d_b_small (all 256B aligned)
    CUdeviceptr d_b_k_raw = 0, d_b_v_raw = 0, d_b_gr_lo_inj = 0, d_b_gr_lo = 0;
    CUdeviceptr d_b_beta_alpha = 0, d_b_alpha = 0, d_b_beta = 0;
    CUdeviceptr d_b_inj_attn = 0, d_b_ids = 0, d_b_ws = 0, d_b_pos = 0;
    uint8_t*    h_b_route = nullptr;
    float*      h_b_xn = nullptr;
    int32_t*    h_b_ids = nullptr;
    float*      h_b_ws = nullptr;
    float*      h_b_r = nullptr;
    float*      h_b_fo_cpu = nullptr;
    int32_t*    h_b_pos = nullptr;
    std::vector<CpuBlockQ8K> b_xq_buf;   // PREFILL_BATCH_MAX * 8
    std::vector<float>       b_thr_h;    // nt * PREFILL_BATCH_MAX * Q4_FFN_DIM
    std::vector<CpuBlockQ8K> b_thr_hq;   // nt * PREFILL_BATCH_MAX * 2
    std::vector<float>       b_thr_fo;   // nt * PREFILL_BATCH_MAX * Q4_N_EMBD

    void ensure_prefill_buffers() {
        if (prefill_bufs_ready) return;
        d_b_r       = dalloc((size_t)PREFILL_BATCH_MAX * Q4_HC_DIM * sizeof(float));
        d_b_ple     = dalloc((size_t)PREFILL_BATCH_MAX * Q4_N_EMBD * sizeof(float));
        d_b_fo      = dalloc((size_t)PREFILL_BATCH_MAX * Q4_N_EMBD * sizeof(float));
        d_b_sg      = dalloc((size_t)PREFILL_BATCH_MAX * sizeof(float));
        d_b_inj     = dalloc((size_t)PREFILL_BATCH_MAX * Q4_HC * sizeof(float));
        d_b_xq      = dalloc((size_t)PREFILL_BATCH_MAX * XQ_ROW_BYTES);
        d_b_fo_vram = dalloc((size_t)PREFILL_BATCH_MAX * Q4_N_EMBD * sizeof(float));
        d_b_fo_cpu  = dalloc((size_t)PREFILL_BATCH_MAX * Q4_N_EMBD * sizeof(float));
        d_b_gr_xn   = dalloc((size_t)PREFILL_BATCH_MAX * Q4_HC_DIM * sizeof(float));
        d_b_work12  = dalloc((size_t)PREFILL_BATCH_MAX * 12288 * sizeof(float));
        d_b_gated   = dalloc((size_t)PREFILL_BATCH_MAX * 4096 * sizeof(float));
        d_b_xq_hc   = dalloc((size_t)PREFILL_BATCH_MAX * 256 * 36);
        d_b_xn      = dalloc((size_t)PREFILL_BATCH_MAX * Q4_N_EMBD * sizeof(float));
        d_b_ao      = dalloc((size_t)PREFILL_BATCH_MAX * Q4_N_EMBD * sizeof(float));
        d_b_small   = dalloc(2 * 1024 * 1024);
        d_b_k_raw      = d_b_small + 0;
        d_b_v_raw      = d_b_small + 524288;
        d_b_gr_lo_inj  = d_b_small + 1048576;
        d_b_gr_lo      = d_b_small + 1314816;
        d_b_beta_alpha = d_b_small + 1576960;
        d_b_alpha      = d_b_small + 1642496;
        d_b_beta       = d_b_small + 1675264;
        d_b_inj_attn   = d_b_small + 1708032;
        d_b_ids        = d_b_small + 1712128;
        d_b_ws         = d_b_small + 1720320;
        d_b_pos        = d_b_small + 1728512;
        cu.check(cu.cuMemHostAlloc((void**)&h_b_route,  (size_t)PREFILL_BATCH_MAX * ROUTE_PKG_BYTES, CU_MEMHOSTALLOC_PORTABLE), "h_b_route");
        cu.check(cu.cuMemHostAlloc((void**)&h_b_xn,     (size_t)PREFILL_BATCH_MAX * Q4_N_EMBD * sizeof(float), CU_MEMHOSTALLOC_PORTABLE), "h_b_xn");
        cu.check(cu.cuMemHostAlloc((void**)&h_b_ids,    (size_t)PREFILL_BATCH_MAX * 8 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE), "h_b_ids");
        cu.check(cu.cuMemHostAlloc((void**)&h_b_ws,     (size_t)PREFILL_BATCH_MAX * 8 * sizeof(float), CU_MEMHOSTALLOC_PORTABLE), "h_b_ws");
        cu.check(cu.cuMemHostAlloc((void**)&h_b_r,      (size_t)PREFILL_BATCH_MAX * Q4_HC_DIM * sizeof(float), CU_MEMHOSTALLOC_PORTABLE), "h_b_r");
        cu.check(cu.cuMemHostAlloc((void**)&h_b_fo_cpu, (size_t)PREFILL_BATCH_MAX * Q4_N_EMBD * sizeof(float), CU_MEMHOSTALLOC_PORTABLE), "h_b_fo_cpu");
        cu.check(cu.cuMemHostAlloc((void**)&h_b_pos,    (size_t)PREFILL_BATCH_MAX * 3 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE), "h_b_pos");
        int nt = std::max(1, pool.n_threads);
        b_xq_buf.resize((size_t)PREFILL_BATCH_MAX * (Q4_N_EMBD >> 8));
        b_thr_h.resize((size_t)nt * PREFILL_BATCH_MAX * Q4_FFN_DIM);
        b_thr_hq.resize((size_t)nt * PREFILL_BATCH_MAX * (Q4_FFN_DIM >> 8));
        b_thr_fo.resize((size_t)nt * PREFILL_BATCH_MAX * Q4_N_EMBD);
        prefill_bufs_ready = true;
    }

    // PLE token history ring
    int32_t ple_ring[32]{};

    // Runtime stats
    uint64_t stat_vram_hits = 0, stat_ram_hits = 0, stat_nvme_hits = 0;
    int n_vram_experts = 0, n_ram_experts = 0;
    bool record_expert_hits = false;
    uint64_t expert_hit_counts[Q4_N_LAYERS][Q4_N_EXP]{};

    bool dump_expert_profile(const std::string& path) const {
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return false;
        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            for (int e = 0; e < Q4_N_EXP; ++e) {
                std::fprintf(fp, "%d %d %llu\n", il, e, (unsigned long long)expert_hit_counts[il][e]);
            }
        }
        std::fclose(fp);
        return true;
    }
    // Microsecond stage profiling (decode tokens only)
    double prof_embed_ple_ms = 0.0;
    double prof_gpu_wait_ms  = 0.0;
    double prof_cpu_ram_ms   = 0.0;
    double prof_cpu_nvme_ms  = 0.0;
    double prof_promote_ms   = 0.0;
    double prof_lm_head_ms   = 0.0;
    uint64_t prof_cpu_ram_calls = 0, prof_cpu_nvme_calls = 0;
    void reset_prof() {
        prof_embed_ple_ms = prof_gpu_wait_ms = prof_cpu_ram_ms = prof_cpu_nvme_ms = prof_promote_ms = prof_lm_head_ms = 0.0;
        prof_cpu_ram_calls = prof_cpu_nvme_calls = 0;
    }

    CUdeviceptr dalloc(size_t bytes) {
        CUdeviceptr p = 0;
        cu.check(cu.cuMemAlloc_v2(&p, bytes), "cuMemAlloc");
        vram_allocs.push_back(p);
        return p;
    }

    DevTensor upload_tensor(const std::string& name) {
        const TensorInfo& ti = gg1.get(name);
        DevTensor dt;
        dt.type = ti.type;
        dt.n_in = (int)ti.dims[0];
        dt.n_out = ti.ndim >= 2 ? (int)ti.dims[1] : 1;
        dt.row_bytes = ggml_row_bytes(ti.type, ti.dims[0]);
        dt.ptr = dalloc(ti.nbytes);
        cu.check(cu.cuMemcpyHtoD_v2(dt.ptr, ti.ptr, ti.nbytes), ("upload " + name).c_str());
        return dt;
    }

    // On-the-fly F32/BF16 -> Q8_0 quantization at load time (4x/2x smaller VRAM + faster GEMV, >45 dB SNR!)
    DevTensor upload_tensor_as_q8_0(const std::string& name) {
        const TensorInfo& ti = gg1.get(name);
        if ((ti.type != GGML_F32 && ti.type != GGML_BF16) || (ti.dims[0] & 31) != 0) {
            return upload_tensor(name);
        }
        int n_in = (int)ti.dims[0];
        int n_out = ti.ndim >= 2 ? (int)ti.dims[1] : 1;
        size_t nb_row = (size_t)(n_in >> 5);
        size_t row_bytes = nb_row * 34;
        size_t total_bytes = row_bytes * (size_t)n_out;
        std::vector<uint8_t> qbuf(total_bytes);
        const float* f32p = (ti.type == GGML_F32) ? (const float*)ti.ptr : nullptr;
        const uint16_t* bf16p = (ti.type == GGML_BF16) ? (const uint16_t*)ti.ptr : nullptr;
        for (int r = 0; r < n_out; ++r) {
            uint8_t* dst = qbuf.data() + (size_t)r * row_bytes;
            size_t row_off = (size_t)r * (size_t)n_in;
            for (size_t b = 0; b < nb_row; ++b) {
                float vals[32];
                float amax = 0.0f;
                size_t boff = row_off + b * 32;
                if (f32p) {
                    for (int i = 0; i < 32; ++i) { float v = f32p[boff + i]; vals[i] = v; float av = std::fabs(v); if (av > amax) amax = av; }
                } else {
                    for (int i = 0; i < 32; ++i) { float v = bf16_to_fp32(bf16p[boff + i]); vals[i] = v; float av = std::fabs(v); if (av > amax) amax = av; }
                }
                float d = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                uint16_t dh = fp32_to_fp16(d);
                uint8_t* bp = dst + b * 34;
                std::memcpy(bp, &dh, 2);
                int8_t* qs = (int8_t*)(bp + 2);
                for (int i = 0; i < 32; ++i) {
                    int q = (int)std::lrintf(vals[i] * id);
                    if (q > 127) q = 127; else if (q < -127) q = -127;
                    qs[i] = (int8_t)q;
                }
            }
        }
        DevTensor dt;
        dt.type = GGML_Q8_0;
        dt.n_in = n_in;
        dt.n_out = n_out;
        dt.row_bytes = row_bytes;
        dt.ptr = dalloc(total_bytes);
        cu.check(cu.cuMemcpyHtoD_v2(dt.ptr, qbuf.data(), total_bytes), ("upload_q8_0 " + name).c_str());
        return dt;
    }

    void launch(CUfunction fn, unsigned gx, unsigned gy, unsigned bx, void** args) {
        cu.check(cu.cuLaunchKernel(fn, gx, gy, 1, bx, 1, 1, 0, st, args, nullptr), "cuLaunchKernel");
    }

    void gemv(const DevTensor& w, CUdeviceptr x_f32, CUdeviceptr x_q8, CUdeviceptr y) {
        if (w.type == GGML_BF16) {
            int nin = w.n_in, nout = w.n_out;
            void* args[] = { (void*)&w.ptr, &x_f32, &y, &nin, &nout };
            launch(fn_gemv_bf16, (unsigned)((nout + 3) / 4), 1, 128, args);
        } else if (w.type == GGML_F32) {
            int nin = w.n_in, nout = w.n_out;
            void* args[] = { (void*)&w.ptr, &x_f32, &y, &nin, &nout };
            launch(fn_gemv_f32, (unsigned)((nout + 3) / 4), 1, 128, args);
        } else if (w.type == GGML_Q8_0) {
            int nin = w.n_in, nout = w.n_out;
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout };
            launch(fn_gemv_q8_0, (unsigned)((nout + 3) / 4), 1, 128, args);
        } else if (w.type == GGML_Q4_K) {
            int nin = w.n_in, nout = w.n_out;
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout };
            launch(fn_gemv_q4_k, (unsigned)((nout + 3) / 4), 1, 128, args);
        } else if (w.type == GGML_Q5_K) {
            int nin = w.n_in, nout = w.n_out;
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout };
            launch(fn_gemv_q5_k, (unsigned)((nout + 3) / 4), 1, 128, args);
        } else if (w.type == GGML_Q6_K) {
            int nin = w.n_in, nout = w.n_out;
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout };
            launch(fn_gemv_q6_k, (unsigned)((nout + 3) / 4), 1, 128, args);
        } else if (w.type == GGML_IQ4_XS) {
            int nin = w.n_in, nout = w.n_out;
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout };
            launch(fn_gemv_iq4_xs, (unsigned)((nout + 3) / 4), 1, 128, args);
        } else {
            int tp = (int)w.type, nin = w.n_in, nout = w.n_out;
            size_t rb = w.row_bytes;
            void* args[] = { &tp, (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout };
            launch(fn_gemv_quant, (unsigned)((nout + 3) / 4), 1, 128, args);
        }
    }

    void gemm(const DevTensor& w, CUdeviceptr x_f32, CUdeviceptr x_q8, CUdeviceptr y, int B) {
        int nin = w.n_in, nout = w.n_out;
        unsigned gx = (unsigned)((nout + 3) / 4);
        unsigned gy = (unsigned)((B + 7) / 8);
        if (w.type == GGML_BF16) {
            void* args[] = { (void*)&w.ptr, &x_f32, &y, &nin, &nout, &B };
            launch(fn_gemm_bf16, gx, gy, 128, args);
        } else if (w.type == GGML_F32) {
            void* args[] = { (void*)&w.ptr, &x_f32, &y, &nin, &nout, &B };
            launch(fn_gemm_f32, gx, gy, 128, args);
        } else if (w.type == GGML_Q8_0) {
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout, &B };
            launch(fn_gemm_q8_0, gx, gy, 128, args);
        } else if (w.type == GGML_Q4_K) {
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout, &B };
            launch(fn_gemm_q4_k, gx, gy, 128, args);
        } else if (w.type == GGML_Q5_K) {
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout, &B };
            launch(fn_gemm_q5_k, gx, gy, 128, args);
        } else if (w.type == GGML_Q6_K) {
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout, &B };
            launch(fn_gemm_q6_k, gx, gy, 128, args);
        } else if (w.type == GGML_IQ4_XS) {
            size_t rb = w.row_bytes;
            void* args[] = { (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout, &B };
            launch(fn_gemm_iq4_xs, gx, gy, 128, args);
        } else {
            int tp = (int)w.type;
            size_t rb = w.row_bytes;
            void* args[] = { &tp, (void*)&w.ptr, &rb, &x_q8, &y, &nin, &nout, &B };
            launch(fn_gemm_quant, gx, (unsigned)B, 128, args);
        }
    }

    static bool file_exists(const std::string& path) {
        if (path.empty()) return false;
        DWORD attr = GetFileAttributesA(path.c_str());
        return (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY));
    }

    static std::string get_exe_dir() {
        char buf[MAX_PATH]{};
        DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) return ".";
        std::string s(buf, n);
        size_t pos = s.find_last_of("\\/");
        return (pos == std::string::npos) ? "." : s.substr(0, pos);
    }

    static std::string resolve_kernel_path(const std::string& explicit_path) {
        if (!explicit_path.empty()) {
            if (!file_exists(explicit_path)) {
                throw std::runtime_error("CUDA kernel file not found: " + explicit_path);
            }
            return explicit_path;
        }
        const std::string exe_dir = get_exe_dir();
        const char* names[] = { "qwen4_kernels.fatbin", "qwen4_kernels.ptx", "qwen4_sm86.cubin" };
        for (const char* name : names) {
            std::string p = exe_dir + "\\" + name;
            if (file_exists(p)) return p;
        }
        for (const char* name : names) {
            if (file_exists(name)) return name;
        }
        throw std::runtime_error(
            "CUDA kernel binary not found (searched qwen4_kernels.fatbin, qwen4_kernels.ptx, qwen4_sm86.cubin "
            "next to qwen4-hyper.exe and in current directory). Run build.ps1 or pass --kernel <path>.");
    }

    static bool is_supported_moe_type(uint32_t t) {
        return t == GGML_IQ1_M || t == GGML_IQ2_XXS || t == GGML_IQ2_XS ||
               t == GGML_IQ2_S || t == GGML_IQ3_XXS || t == GGML_IQ3_S;
    }

    void init(const EngineConfig& config) {
        cfg = config;
        if (cfg.shard1_path.empty()) {
            throw std::runtime_error("No model GGUF specified. Pass -m <model.gguf> or --shard1 <shard1.gguf>.");
        }
        if (!file_exists(cfg.shard1_path)) {
            throw std::runtime_error("Model GGUF file not found: " + cfg.shard1_path);
        }
        if (cfg.cpu_threads <= 0) {
            cfg.cpu_threads = SpinPool::default_thread_count();
        }
        auto t0 = std::chrono::steady_clock::now();

        cu.init();
        cu.check(cu.cuDeviceGet(&dev, 0), "cuDeviceGet");
        char devname[128]{};
        cu.cuDeviceGetName(devname, sizeof(devname), dev);
        cu.check(cu.cuCtxCreate_v2(&ctx, 1 /* CU_CTX_SCHED_SPIN */, dev), "cuCtxCreate");
        cu.check(cu.cuStreamCreate(&st, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        cu.check(cu.cuEventCreate(&ev_route, CU_EVENT_DISABLE_TIMING), "cuEventCreate");

        // Load CUDA kernel module (.fatbin / .ptx / .cubin)
        std::string kpath = resolve_kernel_path(cfg.cubin_path);
        cu.check(cu.cuModuleLoad(&mod, kpath.c_str()), ("cuModuleLoad (" + kpath + ")").c_str());
        auto gf = [&](CUfunction& fn, const char* name) {
            cu.check(cu.cuModuleGetFunction(&fn, mod, name), name);
        };
        gf(fn_quant_q8_1, "quantize_q8_1_k");
        gf(fn_gemv_quant, "gemv_quant_k");
        gf(fn_gemv_q8_0, "gemv_q8_0_k");
        gf(fn_gemv_q4_k, "gemv_q4_k_k");
        gf(fn_gemv_q5_k, "gemv_q5_k_k");
        gf(fn_gemv_q6_k, "gemv_q6_k_k");
        gf(fn_gemv_iq4_xs, "gemv_iq4_xs_k");
        gf(fn_gemv_bf16, "gemv_bf16_k");
        gf(fn_gemv_f32, "gemv_f32_k");
        gf(fn_gemm_quant, "gemm_quant_k");
        gf(fn_gemm_q8_0, "gemm_q8_0_k");
        gf(fn_gemm_q4_k, "gemm_q4_k_k");
        gf(fn_gemm_q5_k, "gemm_q5_k_k");
        gf(fn_gemm_q6_k, "gemm_q6_k_k");
        gf(fn_gemm_iq4_xs, "gemm_iq4_xs_k");
        gf(fn_gemm_bf16, "gemm_bf16_k");
        gf(fn_gemm_f32, "gemm_f32_k");
        gf(fn_gr_norm_quant, "gr_norm_quant_k");
        gf(fn_gr_write, "gr_write_k");
        gf(fn_gr_split_silu_quant, "gr_split_silu_quant_k");
        gf(fn_gr_gate_mean_quant, "gr_gate_mean_quant_k");
        gf(fn_ple_gate_norm, "ple_gate_norm_k");
        gf(fn_ple_conv_res, "ple_conv_res_k");
        gf(fn_gdn_conv_l2_gates, "gdn_conv_l2_gates_k");
        gf(fn_gdn_state_reg, "gdn_state_reg_k");
        gf(fn_gdn_conv_l2_gates_batch, "gdn_conv_l2_gates_batch_k");
        gf(fn_gdn_state_reg_batch, "gdn_state_reg_batch_k");
        gf(fn_gdn_out_sigmoid_quant, "gdn_out_sigmoid_quant_k");
        gf(fn_q_norm_rope_split, "q_norm_rope_split_k");
        gf(fn_k_norm_rope_store_kv, "k_norm_rope_store_kv_k");
        gf(fn_gqa_decode_attn, "gqa_decode_attn_k");
        gf(fn_gqa_prefill_attn, "gqa_prefill_attn_k");
        gf(fn_mul_sigmoid_q8_1, "mul_sigmoid_q8_1_k");
        gf(fn_router_top8, "router_top8_softmax_k");
        gf(fn_moe_vram_gu, "moe_vram_gate_up_swiglu_k");
        gf(fn_moe_vram_down, "moe_vram_down_acc_k");
        gf(fn_swiglu_q8_1, "swiglu_q8_1_k");
        gf(fn_moe_combine, "moe_combine_k");
        gf(fn_argmax, "argmax_k");
        gf(fn_argmax_s1, "argmax_s1_k");
        gf(fn_argmax_s2, "argmax_s2_k");
        gf(fn_topk64_s1, "topk64_s1_k");
        gf(fn_topk64_s2, "topk64_s2_k");

        printf("[qwen4-hyper] GPU: %s | Kernel: %s | Opening GGUF...\n", devname, kpath.c_str());
        gg1.load(cfg.shard1_path, true);
        if (gg1.ple_mult.size() < 3 || gg1.ple_offsets.size() < 16 || gg1.ple_vocab_sizes.size() < 16) {
            throw std::runtime_error(
                "Missing Qwen4 PLE metadata in GGUF (" + cfg.shard1_path +
                "). This engine is specifically for Qwen4-35B-A3B models.");
        }

        // Support both single-file GGUF and 2-shard split GGUF (with auto-detection of shard 2)
        const GgufFile* ple_gg = nullptr;
        std::string ple_file_path;
        if (!cfg.shard2_path.empty()) {
            if (!file_exists(cfg.shard2_path)) {
                throw std::runtime_error("Shard 2 GGUF file not found: " + cfg.shard2_path);
            }
            gg2.load(cfg.shard2_path, false);
            ple_gg = &gg2;
            ple_file_path = cfg.shard2_path;
        } else if (gg1.find("per_layer_token_embd.weight") != nullptr) {
            ple_gg = &gg1;
            ple_file_path = cfg.shard1_path;
        } else {
            // Auto-detect -00001-of-00002.gguf -> -00002-of-00002.gguf
            std::string cand = cfg.shard1_path;
            size_t p = cand.rfind("-00001-of-00002.gguf");
            if (p != std::string::npos) {
                cand.replace(p, 20, "-00002-of-00002.gguf");
                if (file_exists(cand)) {
                    cfg.shard2_path = cand;
                    gg2.load(cfg.shard2_path, false);
                    ple_gg = &gg2;
                    ple_file_path = cfg.shard2_path;
                }
            }
            if (!ple_gg) {
                throw std::runtime_error(
                    "Tensor 'per_layer_token_embd.weight' not found in " + cfg.shard1_path +
                    ". For split GGUF models, pass --shard2 <path-to-shard2.gguf>.");
            }
        }
        tok.load_from_gguf(gg1);

        const TensorInfo& emb_ti = gg1.get("token_embd.weight");
        if (emb_ti.type != GGML_BF16 && emb_ti.type != GGML_IQ4_NL && emb_ti.type != GGML_Q8_0) {
            throw std::runtime_error(
                std::string("Unsupported token_embd.weight quantization: ") + ggml_type_name(emb_ti.type) +
                " (supported: BF16, Q8_0, IQ4_NL)");
        }
        h_token_embd = emb_ti.ptr;
        token_embd_type = emb_ti.type;
        token_embd_rb = ggml_row_bytes(emb_ti.type, emb_ti.dims[0]);

        const TensorInfo& ple_ti = ple_gg->get("per_layer_token_embd.weight");
        if (ple_ti.type != GGML_Q8_0 && ple_ti.type != GGML_IQ4_NL) {
            throw std::runtime_error(
                std::string("Unsupported per_layer_token_embd.weight quantization: ") + ggml_type_name(ple_ti.type) +
                " (supported: Q8_0, IQ4_NL)");
        }
        h_ple_table = ple_ti.ptr;
        ple_table_type = ple_ti.type;
        ple_table_file_off = (uint64_t)(ple_ti.ptr - ple_gg->mf.base);
        ple_row_bytes = ggml_row_bytes(ple_ti.type, ple_ti.dims[0]); // 128 Q8_0=136B or IQ4_NL=72B

        // Upload all dense weights to VRAM (~1.8 GiB)
        out_hc_norm = upload_tensor("output_hc_norm.weight");
        out_hc_down = upload_tensor("output_hc_down.weight");
        out_hc_up   = upload_tensor("output_hc_up.weight");
        out_weight  = upload_tensor("output.weight");

        int gdn_cnt = 0, attn_cnt = 0;
        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            LayerWeights& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            L.is_gdn = (il % 4 != 3);

            L.hc_attn_norm        = upload_tensor(p + "hc_attn_norm.weight");
            L.hc_attn_down_inject = upload_tensor(p + "hc_attn_down_inject.weight");
            L.hc_attn_up          = upload_tensor(p + "hc_attn_up.weight");
            L.hc_ffn_norm         = upload_tensor(p + "hc_ffn_norm.weight");
            L.hc_ffn_down_inject  = upload_tensor(p + "hc_ffn_down_inject.weight");
            L.hc_ffn_up           = upload_tensor(p + "hc_ffn_up.weight");

            if (il == Q4_PLE_LAYER) {
                L.ple_key        = upload_tensor(p + "ple_key.weight");
                L.ple_value      = upload_tensor(p + "ple_value.weight");
                L.ple_norm_key   = upload_tensor(p + "ple_norm_key.weight");
                L.ple_norm_query = upload_tensor(p + "ple_norm_query.weight");
                L.ple_norm_conv  = upload_tensor(p + "ple_norm_conv.weight");
                const TensorInfo& pc_ti = gg1.get(p + "ple_conv1d.weight");
                if (pc_ti.type == GGML_F16) {
                    size_t n_el = (size_t)pc_ti.dims[0] * (size_t)pc_ti.dims[1];
                    std::vector<uint16_t> bf(n_el);
                    const uint16_t* src = (const uint16_t*)pc_ti.ptr;
                    for (size_t i = 0; i < n_el; ++i) {
                        float f = fp16_to_fp32(src[i]);
                        uint32_t u; std::memcpy(&u, &f, 4);
                        bf[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                    }
                    L.ple_conv1d.ptr = dalloc(bf.size() * sizeof(uint16_t));
                    cu.check(cu.cuMemcpyHtoD_v2(L.ple_conv1d.ptr, bf.data(), bf.size() * sizeof(uint16_t)), "upload ple_conv1d bf16");
                    L.ple_conv1d.type = GGML_BF16;
                    L.ple_conv1d.n_in = (int)pc_ti.dims[0];
                    L.ple_conv1d.n_out = (int)pc_ti.dims[1];
                    L.ple_conv1d.row_bytes = (size_t)pc_ti.dims[0] * 2;
                } else {
                    L.ple_conv1d = upload_tensor(p + "ple_conv1d.weight");
                }
            }

            if (L.is_gdn) {
                L.sub_idx = gdn_cnt++;
                L.attn_qkv_gate  = upload_tensor(p + "attn_qkv_gate.weight");
                L.ssm_beta_alpha = upload_tensor(p + "ssm_beta_alpha.weight");
                L.ssm_conv1d     = upload_tensor(p + "ssm_conv1d.weight");
                L.ssm_dt         = upload_tensor(p + "ssm_dt.bias");
                L.ssm_a          = upload_tensor(p + "ssm_a");
                L.ssm_norm       = upload_tensor(p + "ssm_norm.weight");
                L.ssm_out        = upload_tensor(p + "ssm_out.weight");
            } else {
                L.sub_idx = attn_cnt++;
                L.attn_q      = upload_tensor(p + "attn_q.weight");
                L.attn_k      = upload_tensor_as_q8_0(p + "attn_k.weight");
                L.attn_v      = upload_tensor_as_q8_0(p + "attn_v.weight");
                L.attn_q_norm = upload_tensor(p + "attn_q_norm.weight");
                L.attn_k_norm = upload_tensor(p + "attn_k_norm.weight");
                L.attn_output = upload_tensor(p + "attn_output.weight");
            }

            L.ffn_gate_inp       = upload_tensor_as_q8_0(p + "ffn_gate_inp.weight");
            L.ffn_gate_inp_shexp = upload_tensor(p + "ffn_gate_inp_shexp.weight");
            L.ffn_gate_shexp     = upload_tensor(p + "ffn_gate_shexp.weight");
            L.ffn_up_shexp       = upload_tensor(p + "ffn_up_shexp.weight");
            L.ffn_down_shexp     = upload_tensor(p + "ffn_down_shexp.weight");

            // Map routed experts initially to GGUF mmap (Tier 2)
            const TensorInfo& tg = gg1.get(p + "ffn_gate_exps.weight");
            const TensorInfo& tu = gg1.get(p + "ffn_up_exps.weight");
            const TensorInfo& td = gg1.get(p + "ffn_down_exps.weight");
            if (!is_supported_moe_type(tg.type) || !is_supported_moe_type(tu.type) || !is_supported_moe_type(td.type)) {
                throw std::runtime_error(
                    "Unsupported routed expert quantization in layer " + std::to_string(il) +
                    " (gate=" + ggml_type_name(tg.type) + ", up=" + ggml_type_name(tu.type) +
                    ", down=" + ggml_type_name(td.type) +
                    "). Supported MoE expert types: IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S.");
            }
            L.gate_type = tg.type; L.up_type = tu.type; L.down_type = td.type;
            L.gate_rb = ggml_row_bytes(tg.type, Q4_N_EMBD);
            L.up_rb   = ggml_row_bytes(tu.type, Q4_N_EMBD);
            L.down_rb = ggml_row_bytes(td.type, Q4_FFN_DIM);
            L.gate_exp_bytes = L.gate_rb * Q4_FFN_DIM;
            L.up_exp_bytes   = L.up_rb   * Q4_FFN_DIM;
            L.down_exp_bytes = L.down_rb * Q4_N_EMBD;

            for (int e = 0; e < Q4_N_EXP; ++e) {
                L.experts[e].tier = 2;
                L.experts[e].host_gate = tg.ptr + (size_t)e * L.gate_exp_bytes;
                L.experts[e].host_up   = tu.ptr + (size_t)e * L.up_exp_bytes;
                L.experts[e].host_down = td.ptr + (size_t)e * L.down_exp_bytes;
                L.experts[e].off_gate  = (uint64_t)(L.experts[e].host_gate - gg1.mf.base);
                L.experts[e].off_up    = (uint64_t)(L.experts[e].host_up   - gg1.mf.base);
                L.experts[e].off_down  = (uint64_t)(L.experts[e].host_down - gg1.mf.base);
            }
        }

        // Compute dynamic 4096B-aligned slot size from largest routed expert across all layers
        size_t max_exp_bytes = 0;
        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            size_t tot = layers[il].gate_exp_bytes + layers[il].up_exp_bytes + layers[il].down_exp_bytes;
            if (tot > max_exp_bytes) max_exp_bytes = tot;
        }
        size_t aligned_slot = (max_exp_bytes + 4095) & ~size_t(4095);
        vram_lru_slot_bytes = aligned_slot;
        lru_slot_bytes      = aligned_slot;

        h_shard1_io = CreateFileA(cfg.shard1_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                  nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        for (int i = 0; i < 24; ++i) io_events[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);

        // Allocate state & BasinKV bounded-VRAM hot slab (fixed W=2048 = 40 MiB even for 64K ctx!)
        for (int i = 0; i < 30; ++i) {
            d_gdn_past[i]  = dalloc(Q4_CONV_DIM * 3 * sizeof(float));
            d_gdn_state[i] = dalloc(Q4_SSM_HEADS * Q4_SSM_STATE * Q4_SSM_STATE * sizeof(float));
        }
        int vram_kv_slots = std::min(cfg.max_ctx, BASIN_W);
        size_t kv_layer_bytes = (size_t)vram_kv_slots * Q4_N_KV_HEADS * Q4_HEAD_DIM * sizeof(uint16_t);
        for (int i = 0; i < 10; ++i) {
            d_k_cache[i] = dalloc(kv_layer_bytes);
            d_v_cache[i] = dalloc(kv_layer_bytes);
        }
        d_ple_hist = dalloc(Q4_HC_DIM * 9 * sizeof(float));

        // Allocate scratch buffers
        d_r          = dalloc(Q4_HC_DIM * sizeof(float));
        d_gr_xn      = dalloc(Q4_HC_DIM * sizeof(float));
        d_gr_lo_inj  = dalloc((Q4_HC_LR + Q4_HC) * sizeof(float));
        d_gr_lo      = dalloc(Q4_HC_LR * sizeof(float));
        d_gr_gate    = dalloc(Q4_HC_DIM * sizeof(float));
        d_inj_attn   = dalloc(Q4_HC * sizeof(float));
        d_inj_ffn    = dalloc(Q4_HC * sizeof(float));
        d_route_pkg  = dalloc(ROUTE_PKG_BYTES);
        d_xn         = d_route_pkg;
        d_top8_ids   = d_route_pkg + Q4_N_EMBD * sizeof(float);
        d_top8_w     = d_top8_ids + 8 * sizeof(int32_t);
        d_xq         = dalloc((Q4_N_EMBD / 32) * 36);
        d_xq_hc      = dalloc((Q4_HC_DIM / 32) * 36);
        d_xq_lo      = dalloc((Q4_HC_LR / 32) * 36);
        d_xq_4096    = dalloc((4096 / 32) * 36);
        d_ple_emb    = dalloc(Q4_N_EMBD * sizeof(float));
        d_ple_k      = dalloc(Q4_HC_DIM * sizeof(float));
        d_ple_v      = dalloc(Q4_N_EMBD * sizeof(float));
        d_ple_gated  = dalloc(Q4_HC_DIM * sizeof(float));
        d_ple_conv_in= dalloc(Q4_HC_DIM * sizeof(float));
        d_qkv_gate   = dalloc(12288 * sizeof(float));
        d_beta_alpha = dalloc(64 * sizeof(float));
        d_qkv        = dalloc(Q4_CONV_DIM * sizeof(float));
        d_alpha      = dalloc(32 * sizeof(float));
        d_beta       = dalloc(32 * sizeof(float));
        d_gated      = dalloc(4096 * sizeof(float));
        d_qg         = dalloc(8192 * sizeof(float));
        d_k_raw      = dalloc(512 * sizeof(float));
        d_v_raw      = dalloc(512 * sizeof(float));
        d_q          = dalloc(4096 * sizeof(float));
        d_att        = dalloc(4096 * sizeof(float));
        d_ao         = dalloc(Q4_N_EMBD * sizeof(float));
        d_fo         = dalloc(Q4_N_EMBD * sizeof(float));
        d_fo_vram    = dalloc(Q4_N_EMBD * sizeof(float));
        d_fo_cpu     = dalloc(Q4_N_EMBD * sizeof(float));
        d_router_logits = dalloc(Q4_N_EXP * sizeof(float));
        d_sh_g       = dalloc(Q4_FFN_DIM * sizeof(float));
        d_sh_u       = dalloc(Q4_FFN_DIM * sizeof(float));
        d_sh_xq      = dalloc((Q4_FFN_DIM / 32) * 36);
        d_sg         = dalloc(sizeof(float));
        d_vram_h     = dalloc(8 * Q4_FFN_DIM * sizeof(float));
        d_vram_hq    = dalloc(8 * (Q4_FFN_DIM / 32) * 36);
        d_logits     = dalloc(Q4_VOCAB * sizeof(float));
        d_argmax     = dalloc(sizeof(int32_t));
        d_topk_tmp_v = dalloc(512 * sizeof(float));
        d_topk_tmp_i = dalloc(512 * sizeof(int32_t));
        d_topk_pkg   = dalloc(TOPK_PKG_BYTES);
        d_topk_out_v = d_topk_pkg;
        d_topk_out_i = d_topk_pkg + 64 * sizeof(float);
        d_pos        = dalloc(3 * sizeof(int32_t)); // [0]=pos, [1]=kv_slot, [2]=kv_len
        basin.init_pinned(cu);
        ple_cache.resize(PLE_CACHE_SIZE);
        cu.check(cu.cuStreamCreate(&st_copy, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate copy");

        // Pinned host buffers
        auto halloc = [&](void** p, size_t bytes) {
            cu.check(cu.cuMemHostAlloc(p, bytes, CU_MEMHOSTALLOC_PORTABLE), "cuMemHostAlloc");
        };
        halloc((void**)&h_r, Q4_HC_DIM * sizeof(float));
        halloc((void**)&h_ple_emb, Q4_N_EMBD * sizeof(float));
        halloc((void**)&h_route_pkg, ROUTE_PKG_BYTES);
        h_xn       = (float*)h_route_pkg;
        h_top8_ids = (int32_t*)(h_route_pkg + Q4_N_EMBD * sizeof(float));
        h_top8_w   = (float*)(h_route_pkg + Q4_N_EMBD * sizeof(float) + 8 * sizeof(int32_t));
        halloc((void**)&h_vram_stage, 8 * vram_lru_slot_bytes);
        halloc((void**)&h_fo_cpu, Q4_N_EMBD * sizeof(float));
        halloc((void**)&h_logits, Q4_VOCAB * sizeof(float));
        halloc((void**)&h_argmax, sizeof(int32_t));
        halloc((void**)&h_topk_pkg, TOPK_PKG_BYTES);
        h_topk_vals = (float*)h_topk_pkg;
        h_topk_ids  = (int32_t*)(h_topk_pkg + 64 * sizeof(float));
        halloc((void**)&h_pos, 3 * sizeof(int32_t));

        // Start spin-wait thread pool (before place_experts so RAM packing runs in parallel!)
        pool.init(cfg.cpu_threads);
        cfg.cpu_threads = pool.n_threads;

        // Open PLE shard with FILE_FLAG_OVERLAPPED for async NVMe PLE reads
        h_shard2_io = CreateFileA(ple_file_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                  nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        for (int i = 0; i < 16; ++i) ple_events[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);

        // ---- 3-Tier Hot Expert Placement (VRAM -> Contiguous RAM -> NVMe mmap) ----
        place_experts();

        reset_state();

        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        size_t free_b = 0, tot_b = 0;
        cu.cuMemGetInfo_v2(&free_b, &tot_b);
        printf("[qwen4-hyper] Ready in %.2f s | VRAM experts: %d/10240 | RAM packed: %d/10240 | Free VRAM: %.0f MiB | CPU threads: %d\n",
               sec, n_vram_experts, n_ram_experts, free_b / 1048576.0, cfg.cpu_threads);
    }

    void place_experts() {
        struct ProfEntry { uint64_t hits; int layer; int exp; };
        std::vector<uint64_t> hit_tbl(Q4_N_LAYERS * Q4_N_EXP, 0);
        if (!cfg.profile_path.empty()) {
            std::ifstream pf(cfg.profile_path);
            if (pf.is_open()) {
                int l, e; uint64_t h;
                while (pf >> l >> e >> h) {
                    if (l >= 0 && l < Q4_N_LAYERS && e >= 0 && e < Q4_N_EXP)
                        hit_tbl[(size_t)l * Q4_N_EXP + e] = h;
                }
            } else {
                std::fprintf(stderr, "[Warn] Profile file not found, using default expert order: %s\n", cfg.profile_path.c_str());
            }
        }
        std::vector<ProfEntry> order;
        order.reserve(Q4_N_LAYERS * Q4_N_EXP);
        for (int l = 0; l < Q4_N_LAYERS; ++l)
            for (int e = 0; e < Q4_N_EXP; ++e)
                order.push_back({hit_tbl[(size_t)l * Q4_N_EXP + e], l, e});
        std::sort(order.begin(), order.end(), [](const ProfEntry& a, const ProfEntry& b) { return a.hits > b.hits; });

        // Ensure optional local contiguous expert pack file exists (read-only on original GGUF!)
        static constexpr uint64_t PACK_MAGIC = 0x5134485041434B32ULL; // v2: all 10,240 experts guaranteed
        static constexpr uint64_t PACK_HDR_BYTES = 131072ull; // 128 KiB
        auto open_pack = [&]() -> bool {
            HANDLE h = CreateFileA(cfg.pack_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                   OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h == INVALID_HANDLE_VALUE) return false;
            uint8_t* hdr = (uint8_t*)_aligned_malloc(PACK_HDR_BYTES, 4096);
            OVERLAPPED ov{}; ov.hEvent = io_events[0]; ResetEvent(io_events[0]);
            DWORD got = 0;
            BOOL ok = ReadFile(h, hdr, (DWORD)PACK_HDR_BYTES, &got, &ov);
            if (!ok && GetLastError() == ERROR_IO_PENDING) GetOverlappedResult(h, &ov, &got, TRUE);
            uint64_t magic = 0;
            std::memcpy(&magic, hdr, 8);
            bool valid = (got >= PACK_HDR_BYTES && magic == PACK_MAGIC);
            if (valid) std::memcpy(pack_off, hdr + 8, sizeof(pack_off));
            _aligned_free(hdr);
            if (!valid) { CloseHandle(h); return false; }
            // Verify pack file matches the currently loaded GGUF (total size + expert (0,0) bytes)
            uint64_t expected_bytes = PACK_HDR_BYTES;
            for (int l = 0; l < Q4_N_LAYERS; ++l) {
                size_t tot = (layers[l].gate_exp_bytes + layers[l].up_exp_bytes + layers[l].down_exp_bytes + 4095) & ~size_t(4095);
                expected_bytes += (uint64_t)Q4_N_EXP * (uint64_t)tot;
            }
            LARGE_INTEGER fsz{};
            bool size_ok = GetFileSizeEx(h, &fsz) && (uint64_t)fsz.QuadPart == expected_bytes;
            bool data_ok = false;
            if (size_ok && pack_off[0][0] >= PACK_HDR_BYTES && pack_off[0][0] + 4096ull <= (uint64_t)fsz.QuadPart) {
                uint8_t* probe = (uint8_t*)_aligned_malloc(4096, 4096);
                OVERLAPPED ovp{}; ovp.hEvent = io_events[0]; ResetEvent(io_events[0]);
                ovp.Offset = (DWORD)(pack_off[0][0] & 0xFFFFFFFFull);
                ovp.OffsetHigh = (DWORD)(pack_off[0][0] >> 32);
                DWORD pgot = 0;
                BOOL pok = ReadFile(h, probe, 4096, &pgot, &ovp);
                if (!pok && GetLastError() == ERROR_IO_PENDING) GetOverlappedResult(h, &ovp, &pgot, TRUE);
                size_t cmp_len = std::min<size_t>(4096, layers[0].gate_exp_bytes);
                data_ok = (pgot >= cmp_len && std::memcmp(probe, layers[0].experts[0].host_gate, cmp_len) == 0);
                _aligned_free(probe);
            }
            if (!size_ok || !data_ok) {
                CloseHandle(h);
                throw std::runtime_error(
                    "Pack file mismatch: '" + cfg.pack_path +
                    "' does not match this GGUF model (different model or quantization). "
                    "Clear Pack Path or choose the matching .pack file.");
            }
            h_pack_io = h;
            use_pack = true;
            return true;
        };
        if (!cfg.pack_path.empty() && !open_pack()) {
            fprintf(stderr, "[qwen4-hyper] Building one-time contiguous expert pack: %s ...\n", cfg.pack_path.c_str());
            std::string tmp_path = cfg.pack_path + ".tmp";
            HANDLE hw = CreateFileA(tmp_path.c_str(), GENERIC_WRITE, 0, nullptr,
                                    CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (hw != INVALID_HANDLE_VALUE) {
                std::vector<uint8_t> hdr(PACK_HDR_BYTES, 0);
                DWORD wr = 0;
                WriteFile(hw, hdr.data(), (DWORD)PACK_HDR_BYTES, &wr, nullptr);
                uint64_t cur_off = PACK_HDR_BYTES;
                std::vector<uint8_t> buf;
                bool ok_all = true;
                for (size_t i = 0; i < order.size(); ++i) {
                    const LayerWeights& L = layers[order[i].layer];
                    const ExpertLoc& ex = L.experts[order[i].exp];
                    size_t gsz = L.gate_exp_bytes, usz = L.up_exp_bytes, dsz = L.down_exp_bytes;
                    size_t total = (gsz + usz + dsz + 4095) & ~size_t(4095);
                    buf.assign(total, 0);
                    std::memcpy(buf.data(), ex.host_gate, gsz);
                    std::memcpy(buf.data() + gsz, ex.host_up, usz);
                    std::memcpy(buf.data() + gsz + usz, ex.host_down, dsz);
                    pack_off[order[i].layer][order[i].exp] = cur_off;
                    if (!WriteFile(hw, buf.data(), (DWORD)total, &wr, nullptr) || wr != total) {
                        ok_all = false; break;
                    }
                    cur_off += total;
                }
                if (ok_all) {
                    std::memcpy(hdr.data(), &PACK_MAGIC, 8);
                    std::memcpy(hdr.data() + 8, pack_off, sizeof(pack_off));
                    LARGE_INTEGER li{}; SetFilePointerEx(hw, li, nullptr, FILE_BEGIN);
                    WriteFile(hw, hdr.data(), (DWORD)PACK_HDR_BYTES, &wr, nullptr);
                    CloseHandle(hw);
                    MoveFileExA(tmp_path.c_str(), cfg.pack_path.c_str(), MOVEFILE_REPLACE_EXISTING);
                    open_pack();
                    fprintf(stderr, "[qwen4-hyper] Built contiguous expert pack (%.2f GiB)!\n", cur_off / 1073741824.0);
                } else {
                    CloseHandle(hw);
                    DeleteFileA(tmp_path.c_str());
                }
            }
        }

        size_t free_b = 0, tot_b = 0;
        cu.cuMemGetInfo_v2(&free_b, &tot_b);
        size_t reserve = (size_t)std::max(cfg.vram_reserve_mib, 0) * 1048576ull;
        size_t vram_budget = (free_b > reserve) ? (free_b - reserve) : 0;

        // Compute total VRAM needed if all 10,240 experts fit statically (e.g. 16 GB+ VRAM GPUs)
        size_t all_vram_need = 0;
        for (size_t i = 0; i < order.size(); ++i) {
            const LayerWeights& L = layers[order[i].layer];
            all_vram_need += ((L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes) + 255) & ~size_t(255);
        }

        // Reserve Dynamic VRAM LRU ring only when not all experts fit in static VRAM
        for (int i = 0; i < VRAM_LRU_SLOTS; ++i) { vram_lru_owner_layer[i] = -1; vram_lru_owner_exp[i] = -1; }
        size_t vram_lru_bytes = (size_t)VRAM_LRU_SLOTS * vram_lru_slot_bytes;
        if (all_vram_need > vram_budget && vram_budget > vram_lru_bytes + 512ull * 1048576ull) {
            d_vram_lru_arena = dalloc(vram_lru_bytes);
            vram_budget -= vram_lru_bytes;
        }

        // Allocate static VRAM expert arena in one contiguous block!
        size_t vram_used = 0;
        size_t idx = 0;
        size_t vram_need = 0, vram_cnt = 0;
        for (size_t i = 0; i < order.size(); ++i) {
            const LayerWeights& L = layers[order[i].layer];
            size_t sz = ((L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes) + 255) & ~size_t(255);
            if (vram_need + sz > vram_budget) break;
            vram_need += sz;
            vram_cnt++;
        }
        if (vram_cnt > 0) {
            CUdeviceptr arena = dalloc(vram_need);
            uint8_t* stage = (uint8_t*)_aligned_malloc(lru_slot_bytes, 4096);
            HANDLE h_seq = use_pack ? CreateFileA(cfg.pack_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                                  OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr)
                                    : INVALID_HANDLE_VALUE;
            if (h_seq != INVALID_HANDLE_VALUE) {
                LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)PACK_HDR_BYTES;
                SetFilePointerEx(h_seq, li, nullptr, FILE_BEGIN);
            }
            uint64_t seq_pos = PACK_HDR_BYTES;
            for (; idx < vram_cnt; ++idx) {
                LayerWeights& L = layers[order[idx].layer];
                ExpertLoc& ex = L.experts[order[idx].exp];
                size_t gsz = L.gate_exp_bytes, usz = L.up_exp_bytes, dsz = L.down_exp_bytes;
                size_t total = (gsz + usz + dsz + 255) & ~size_t(255);
                uint64_t poff = pack_off[order[idx].layer][order[idx].exp];
                if (h_seq != INVALID_HANDLE_VALUE && poff != 0) {
                    if (poff != seq_pos) {
                        LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)poff;
                        SetFilePointerEx(h_seq, li, nullptr, FILE_BEGIN);
                        seq_pos = poff;
                    }
                    size_t rsz = (gsz + usz + dsz + 4095) & ~size_t(4095);
                    DWORD got = 0;
                    ReadFile(h_seq, stage, (DWORD)rsz, &got, nullptr);
                    seq_pos += got;
                } else {
                    std::memcpy(stage, ex.host_gate, gsz);
                    std::memcpy(stage + gsz, ex.host_up, usz);
                    std::memcpy(stage + gsz + usz, ex.host_down, dsz);
                }
                cu.check(cu.cuMemcpyHtoD_v2(arena + vram_used, stage, gsz + usz + dsz), "upload hot expert");
                ex.tier = 0;
                ex.vram_gate = arena + vram_used;
                ex.vram_up   = arena + vram_used + gsz;
                ex.vram_down = arena + vram_used + gsz + usz;
                vram_used += total;
                n_vram_experts++;
            }
            if (h_seq != INVALID_HANDLE_VALUE) CloseHandle(h_seq);
            _aligned_free(stage);
        }

        // Second pass: reserve Dynamic RAM LRU ring (only if NVMe tier is needed) + pack static warm experts into RAM
        for (int i = 0; i < LRU_SLOTS; ++i) { lru_owner_layer[i] = -1; lru_owner_exp[i] = -1; }
        if (idx >= order.size()) return; // All experts fit in VRAM!

        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        size_t safe_ram = (ms.ullAvailPhys > 1536ull * 1048576ull) ? (ms.ullAvailPhys - 1536ull * 1048576ull) : 0;
        size_t total_ram_budget = (cfg.ram_experts_mib > 0)
            ? std::min((size_t)cfg.ram_experts_mib * 1048576ull, safe_ram)
            : safe_ram;

        size_t rem_ram_need = 0;
        for (size_t i = idx; i < order.size(); ++i) {
            const LayerWeights& L = layers[order[i].layer];
            rem_ram_need += ((L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes) + 4095) & ~size_t(4095);
        }

        size_t lru_bytes = (size_t)LRU_SLOTS * lru_slot_bytes;
        if (rem_ram_need > total_ram_budget && total_ram_budget > lru_bytes + 512ull * 1048576ull) {
            lru_slab = (uint8_t*)_aligned_malloc(lru_bytes, 4096);
            if (lru_slab) {
                ram_slabs.push_back(lru_slab);
                ram_slab_ranges.push_back({ lru_slab, lru_bytes });
                total_ram_slab_bytes += lru_bytes;
                total_ram_budget -= lru_bytes;
            }
        }
        size_t ram_budget = total_ram_budget;

        size_t ram_need = 0, ram_end = idx;
        for (size_t i = idx; i < order.size(); ++i) {
            const LayerWeights& L = layers[order[i].layer];
            size_t sz = ((L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes) + 4095) & ~size_t(4095);
            if (ram_need + sz > ram_budget) break;
            ram_need += sz;
            ram_end = i + 1;
        }
        if (ram_need > 0) {
            uint8_t* slab = (uint8_t*)_aligned_malloc(ram_need, 4096);
            if (slab) {
                ram_slabs.push_back(slab);
                ram_slab_ranges.push_back({ slab, ram_need });
                total_ram_slab_bytes += ram_need;
                size_t ram_start = idx;
                size_t ram_count = ram_end - ram_start;
                std::vector<size_t> offs(ram_count);
                size_t off = 0;
                for (size_t i = 0; i < ram_count; ++i) {
                    offs[i] = off;
                    const LayerWeights& L = layers[order[ram_start + i].layer];
                    off += (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes + 4095) & ~size_t(4095);
                }
                bool pack_contiguous = use_pack && (ram_count > 0);
                uint64_t pack_base = pack_contiguous ? pack_off[order[ram_start].layer][order[ram_start].exp] : 0;
                if (pack_base == 0) pack_contiguous = false;
                if (pack_contiguous) {
                    for (size_t i = 0; i < ram_count; ++i) {
                        if (pack_off[order[ram_start + i].layer][order[ram_start + i].exp] != pack_base + offs[i]) {
                            pack_contiguous = false;
                            break;
                        }
                    }
                }
                if (pack_contiguous) {
                    // Single huge sequential NO_BUFFERING read straight from experts.pack into RAM slab!
                    HANDLE h_seq = CreateFileA(cfg.pack_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                               OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                    if (h_seq != INVALID_HANDLE_VALUE) {
                        LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)pack_base;
                        SetFilePointerEx(h_seq, li, nullptr, FILE_BEGIN);
                        size_t done = 0;
                        while (done < ram_need) {
                            DWORD chunk = (DWORD)std::min<size_t>(ram_need - done, 64ull * 1048576ull);
                            DWORD got = 0;
                            if (!ReadFile(h_seq, slab + done, chunk, &got, nullptr) || got == 0) break;
                            done += got;
                        }
                        CloseHandle(h_seq);
                        for (size_t i = 0; i < ram_count; ++i) {
                            LayerWeights& L = layers[order[ram_start + i].layer];
                            ExpertLoc& ex = L.experts[order[ram_start + i].exp];
                            size_t gsz = L.gate_exp_bytes, usz = L.up_exp_bytes;
                            uint8_t* dst = slab + offs[i];
                            ex.tier = 1;
                            ex.is_static_ram = 1;
                            ex.host_gate = dst;
                            ex.host_up   = dst + gsz;
                            ex.host_down = dst + gsz + usz;
                        }
                    }
                } else if (use_pack) {
                    // Pack exists with a different profile order: read each expert from its exact pack_off
                    HANDLE h_seq = CreateFileA(cfg.pack_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                               OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
                    if (h_seq != INVALID_HANDLE_VALUE) {
                        for (size_t i = 0; i < ram_count; ++i) {
                            LayerWeights& L = layers[order[ram_start + i].layer];
                            ExpertLoc& ex = L.experts[order[ram_start + i].exp];
                            size_t gsz = L.gate_exp_bytes, usz = L.up_exp_bytes, dsz = L.down_exp_bytes;
                            size_t rsz = (gsz + usz + dsz + 4095) & ~size_t(4095);
                            uint8_t* dst = slab + offs[i];
                            LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)pack_off[order[ram_start + i].layer][order[ram_start + i].exp];
                            SetFilePointerEx(h_seq, li, nullptr, FILE_BEGIN);
                            DWORD got = 0;
                            ReadFile(h_seq, dst, (DWORD)rsz, &got, nullptr);
                            ex.tier = 1;
                            ex.is_static_ram = 1;
                            ex.host_gate = dst;
                            ex.host_up   = dst + gsz;
                            ex.host_down = dst + gsz + usz;
                        }
                        CloseHandle(h_seq);
                    }
                } else {
                    pool.run([&](int tid, int nt) {
                        size_t i0 = (ram_count * (size_t)tid) / (size_t)nt;
                        size_t i1 = (ram_count * (size_t)(tid + 1)) / (size_t)nt;
                        for (size_t i = i0; i < i1; ++i) {
                            LayerWeights& L = layers[order[ram_start + i].layer];
                            ExpertLoc& ex = L.experts[order[ram_start + i].exp];
                            size_t gsz = L.gate_exp_bytes, usz = L.up_exp_bytes, dsz = L.down_exp_bytes;
                            uint8_t* dst = slab + offs[i];
                            std::memcpy(dst, ex.host_gate, gsz);
                            std::memcpy(dst + gsz, ex.host_up, usz);
                            std::memcpy(dst + gsz + usz, ex.host_down, dsz);
                            ex.tier = 1;
                            ex.is_static_ram = 1;
                            ex.host_gate = dst;
                            ex.host_up   = dst + gsz;
                            ex.host_down = dst + gsz + usz;
                        }
                    });
                }
                idx = ram_end;
                n_ram_experts += (int)ram_count;
            }
        }
    }

    void promote_to_vram_lru(int il, int eid, int stage_idx) {
        if (!d_vram_lru_arena || !h_vram_stage) return;
        LayerWeights& L = layers[il];
        ExpertLoc& ex = L.experts[eid];
        if (ex.tier != 1 || !ex.is_static_ram) return;
        size_t gsz = L.gate_exp_bytes, usz = L.up_exp_bytes, dsz = L.down_exp_bytes;
        if (gsz + usz + dsz > vram_lru_slot_bytes) return;

        // Second-Chance Clock victim selection (protects hot session experts from eviction!)
        int slot = vram_lru_head;
        for (int tries = 0; tries < VRAM_LRU_SLOTS * 2; ++tries) {
            int cand = vram_lru_head;
            vram_lru_head = (vram_lru_head + 1) % VRAM_LRU_SLOTS;
            if (vram_lru_owner_layer[cand] < 0 || vram_lru_ref[cand] == 0) {
                slot = cand;
                break;
            }
            vram_lru_ref[cand] = 0;
        }
        int old_l = vram_lru_owner_layer[slot], old_e = vram_lru_owner_exp[slot];
        if (old_l >= 0) {
            ExpertLoc& oex = layers[old_l].experts[old_e];
            if (oex.tier == 0 && oex.is_static_ram) {
                oex.tier = 1;
                oex.vram_lru_slot = -1;
                oex.ram_hits = 0;
            }
        } else {
            vram_lru_filled++;
        }
        CUdeviceptr dst = d_vram_lru_arena + (size_t)slot * vram_lru_slot_bytes;
        uint8_t* stg = h_vram_stage + (size_t)(stage_idx & 7) * vram_lru_slot_bytes;
        std::memcpy(stg, ex.host_gate, gsz + usz + dsz);
        cu.cuMemcpyHtoDAsync_v2(dst, stg, gsz + usz + dsz, st_copy);
        vram_copy_pending = true;
        ex.tier = 0;
        ex.vram_lru_slot = (int16_t)slot;
        ex.vram_gate = dst;
        ex.vram_up   = dst + gsz;
        ex.vram_down = dst + gsz + usz;
        vram_lru_owner_layer[slot] = il;
        vram_lru_owner_exp[slot]   = eid;
        vram_lru_ref[slot]         = 1;
    }

    void reset_state() {
        for (int i = 0; i < 30; ++i) {
            cu.cuMemsetD8Async(d_gdn_past[i], 0, Q4_CONV_DIM * 3 * sizeof(float), st);
            cu.cuMemsetD8Async(d_gdn_state[i], 0, Q4_SSM_HEADS * Q4_SSM_STATE * Q4_SSM_STATE * sizeof(float), st);
        }
        cu.cuMemsetD8Async(d_ple_hist, 0, Q4_HC_DIM * 9 * sizeof(float), st);
        std::memset(ple_ring, 0, sizeof(ple_ring));
        basin.reset();
        cu.cuStreamSynchronize(st);
    }

    void start_ple_reads(int32_t token, int pos) {
        int64_t ctx_tok[3];
        ctx_tok[0] = token;
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            int pp = pos - s;
            int32_t pt = (cut || pp < 0) ? -1 : ple_ring[pp & 31];
            cut = cut || pt < 0 || pt == Q4_PLE_EOS;
            ctx_tok[s] = cut ? (int64_t)Q4_PLE_EOS : (int64_t)pt;
        }
        ple_ring[pos & 31] = token;
        ple_n_miss = 0;
        ple_n_io = 0;

        bool use_ov = false; // OS-cached mmap + PrefetchVirtualMemory beats overlapped ReadFile on Windows page cache
        WIN32_MEMORY_RANGE_ENTRY ranges[16];
        for (int ng = 2; ng <= 3; ++ng) {
            uint64_t mixed = (uint64_t)ctx_tok[0] * gg1.ple_mult[0];
            for (int j = 1; j < ng; ++j) mixed ^= (uint64_t)ctx_tok[j] * gg1.ple_mult[j];
            int base = (ng - 2) * 8;
            for (int g = 0; g < 8; ++g) {
                int h = base + g;
                uint64_t row = (mixed % gg1.ple_vocab_sizes[h]) + gg1.ple_offsets[h];
                PleCacheEntry& ce = ple_cache[(row * 11400714819323198485ULL) >> 48]; // 65536-entry hash
                if (ce.row == row) {
                    std::memcpy(h_ple_emb + h * Q4_PLE_HDIM, ce.vals, Q4_PLE_HDIM * sizeof(float));
                } else {
                    int idx = ple_n_miss++;
                    ple_miss_rows[idx] = row;
                    ple_miss_h[idx] = h;
                    if (use_ov) {
                        uint64_t foff = ple_table_file_off + row * ple_row_bytes;
                        ple_ovs[idx] = OVERLAPPED{};
                        ple_ovs[idx].Offset     = (DWORD)(foff & 0xFFFFFFFFull);
                        ple_ovs[idx].OffsetHigh = (DWORD)(foff >> 32);
                        ple_ovs[idx].hEvent     = ple_events[idx];
                        ResetEvent(ple_events[idx]);
                        DWORD got = 0;
                        BOOL ok = ReadFile(h_shard2_io, ple_io_buf[idx], (DWORD)ple_row_bytes, &got, &ple_ovs[idx]);
                        if (!ok && GetLastError() == ERROR_IO_PENDING) {
                            ple_wait_ev[ple_n_io++] = ple_events[idx];
                        }
                    } else {
                        ranges[idx].VirtualAddress = (PVOID)(h_ple_table + row * ple_row_bytes);
                        ranges[idx].NumberOfBytes  = ple_row_bytes;
                    }
                }
            }
        }
        if (!use_ov && ple_n_miss > 0) {
            PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR)ple_n_miss, ranges, 0);
        }
    }

    void finish_ple_reads() {
        if (ple_n_miss > 0) {
            bool use_ov = false;
            if (use_ov && ple_n_io > 0) {
                WaitForMultipleObjects((DWORD)ple_n_io, ple_wait_ev, TRUE, INFINITE);
            }
            for (int i = 0; i < ple_n_miss; ++i) {
                int h = ple_miss_h[i];
                uint64_t row = ple_miss_rows[i];
                float* dst = h_ple_emb + h * Q4_PLE_HDIM;
                const uint8_t* src = use_ov ? ple_io_buf[i] : (h_ple_table + row * ple_row_bytes);
                if (ple_table_type == GGML_IQ4_NL) dequant_iq4_nl_row(src, dst, Q4_PLE_HDIM);
                else dequant_q8_0_row(src, dst, Q4_PLE_HDIM);
                PleCacheEntry& ce = ple_cache[(row * 11400714819323198485ULL) >> 48];
                ce.row = row;
                std::memcpy(ce.vals, dst, Q4_PLE_HDIM * sizeof(float));
            }
            ple_n_miss = 0;
            ple_n_io = 0;
        }
        cu.cuMemcpyHtoDAsync_v2(d_ple_emb, h_ple_emb, Q4_N_EMBD * sizeof(float), st);
    }

    struct AsyncNvmeBatch {
        OVERLAPPED ovs[24]{};
        HANDLE wait_ev[24]{};
        DWORD n_io = 0;
    };

    void start_nvme_reads(int il, const int* cpu_ids, int n_cpu, AsyncNvmeBatch& batch, int ev_offset = 0) {
        batch.n_io = 0;
        if (!lru_slab) return;
        if (h_shard1_io == INVALID_HANDLE_VALUE && (!use_pack || h_pack_io == INVALID_HANDLE_VALUE)) return;
        LayerWeights& L = layers[il];
        size_t gsz = L.gate_exp_bytes, usz = L.up_exp_bytes, dsz = L.down_exp_bytes;
        size_t total_sz = gsz + usz + dsz;
        if (total_sz > lru_slot_bytes) return;

        auto issue_read = [&](HANDLE h_io, uint8_t* dst, uint64_t off, size_t sz) {
            DWORD idx = batch.n_io++;
            HANDLE ev = io_events[ev_offset + (int)idx];
            ResetEvent(ev);
            batch.ovs[idx] = {};
            batch.ovs[idx].Offset     = (DWORD)(off & 0xFFFFFFFFull);
            batch.ovs[idx].OffsetHigh = (DWORD)(off >> 32);
            batch.ovs[idx].hEvent     = ev;
            DWORD got = 0;
            BOOL ok = ReadFile(h_io, dst, (DWORD)sz, &got, &batch.ovs[idx]);
            if (!ok) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    batch.wait_ev[idx] = ev;
                } else {
                    std::fprintf(stderr, "\n[NVME_ERR] ReadFile failed err=%lu off=%llu sz=%zu\n",
                                 (unsigned long)err, (unsigned long long)off, sz);
                    SetEvent(ev);
                    batch.wait_ev[idx] = ev;
                }
            } else {
                SetEvent(ev);
                batch.wait_ev[idx] = ev;
            }
        };

        for (int k = 0; k < n_cpu; ++k) {
            int eid = cpu_ids[k];
            ExpertLoc& ex = L.experts[eid];
            if (ex.tier != 2) continue;

            // Second-Chance Clock victim selection for RAM LRU!
            int slot = lru_head;
            for (int tries = 0; tries < LRU_SLOTS * 2; ++tries) {
                int cand = lru_head;
                lru_head = (lru_head + 1) & (LRU_SLOTS - 1);
                if (lru_owner_layer[cand] < 0 || lru_ref[cand] == 0) {
                    slot = cand;
                    break;
                }
                lru_ref[cand] = 0;
            }
            int old_l = lru_owner_layer[slot], old_e = lru_owner_exp[slot];
            if (old_l >= 0) {
                ExpertLoc& oex = layers[old_l].experts[old_e];
                if (oex.tier == 1 && !oex.is_static_ram) {
                    oex.tier = 2;
                    oex.ram_lru_slot = -1;
                    oex.host_gate = gg1.mf.base + oex.off_gate;
                    oex.host_up   = gg1.mf.base + oex.off_up;
                    oex.host_down = gg1.mf.base + oex.off_down;
                }
            }
            uint8_t* dst = lru_slab + (size_t)slot * lru_slot_bytes;
            if (use_pack && h_pack_io != INVALID_HANDLE_VALUE && pack_off[il][eid] != 0) {
                issue_read(h_pack_io, dst, pack_off[il][eid], total_sz);
            } else {
                issue_read(h_shard1_io, dst,             ex.off_gate, gsz);
                issue_read(h_shard1_io, dst + gsz,       ex.off_up,   usz);
                issue_read(h_shard1_io, dst + gsz + usz, ex.off_down, dsz);
            }

            ex.tier = 1;
            ex.ram_lru_slot = (int16_t)slot;
            ex.host_gate = dst;
            ex.host_up   = dst + gsz;
            ex.host_down = dst + gsz + usz;
            lru_owner_layer[slot] = il;
            lru_owner_exp[slot]   = eid;
            lru_ref[slot]         = 1;
        }
    }

    int32_t forward_token(int32_t token, int pos, bool need_logits, float temp = 0.0f, float top_p = 0.95f, int top_k = 20, std::mt19937* rng = nullptr) {
        using clk = std::chrono::steady_clock;
        auto to_ms = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        auto tp0 = clk::now();
        // Kick QD=16 async OVERLAPPED ReadFile for PLE rows immediately (overlaps with embed + ALL of blk.0!)
        start_ple_reads(token, pos);
        // BasinKV: no-op for pos < 2048; archives evicting 16-tok block to dynamic host cold KV for pos >= 2048
        basin.prepare_step(pos, cu, st, d_k_cache, d_v_cache);
        // 1. Embed token (BF16 / IQ4_NL / Q8_0 -> F32, replicated to 4 HC streams) + update device pos/kv_slot/kv_len
        const uint8_t* erow = h_token_embd + (size_t)token * token_embd_rb;
        if (token_embd_type == GGML_BF16) {
            const uint16_t* b = (const uint16_t*)erow;
            for (int i = 0; i < Q4_N_EMBD; ++i) h_r[i] = bf16_to_fp32(b[i]);
        } else if (token_embd_type == GGML_IQ4_NL) {
            dequant_iq4_nl_row(erow, h_r, Q4_N_EMBD);
        } else if (token_embd_type == GGML_Q8_0) {
            dequant_q8_0_row(erow, h_r, Q4_N_EMBD);
        }
        for (int c = 1; c < Q4_HC; ++c) std::memcpy(h_r + c * Q4_N_EMBD, h_r, Q4_N_EMBD * sizeof(float));
        h_pos[0] = pos;
        h_pos[1] = (pos < BASIN_W) ? pos : (BASIN_RECENT_START + ((pos - BASIN_RECENT_START) & 511));
        h_pos[2] = (pos < BASIN_W) ? (pos + 1) : BASIN_W;
        cu.cuMemcpyHtoDAsync_v2(d_r, h_r, Q4_HC_DIM * sizeof(float), st);
        cu.cuMemcpyHtoDAsync_v2(d_pos, h_pos, 3 * sizeof(int32_t), st);
        if (need_logits) prof_embed_ple_ms += to_ms(tp0, clk::now());

        float eps = Q4_RMS_EPS;
        int one = 1, zero = 0;
        int vram_promotes_this_tok = 0;
        if (vram_copy_pending) {
            auto tpr0 = clk::now();
            cu.cuStreamSynchronize(st_copy);
            if (need_logits) prof_promote_ms += to_ms(tpr0, clk::now());
            vram_copy_pending = false;
        }

        // 3. 40 Transformer Layers
        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            LayerWeights& L = layers[il];

            // Complete async PLE fetch right before blk.1 (already done during blk.0 -> ~0 ms!)
            if (il == Q4_PLE_LAYER) {
                auto tple0 = clk::now();
                finish_ple_reads();
                if (need_logits) prof_embed_ple_ms += to_ms(tple0, clk::now());
            }

            auto emit_gdn_prefix = [&]() {
                if (il == Q4_PLE_LAYER) {
                    gemv(L.ple_key,   d_ple_emb, 0, d_ple_k);
                    gemv(L.ple_value, d_ple_emb, 0, d_ple_v);
                    void* a1[] = { &d_ple_k, &d_ple_v, &d_r, (void*)&L.ple_norm_key.ptr, (void*)&L.ple_norm_query.ptr,
                                   (void*)&L.ple_norm_conv.ptr, &d_ple_gated, &d_ple_conv_in, &eps };
                    launch(fn_ple_gate_norm, 4, 1, 256, a1);
                    void* a2[] = { &d_ple_conv_in, &d_ple_gated, (void*)&L.ple_conv1d.ptr, &d_ple_hist, &d_r };
                    launch(fn_ple_conv_res, 8192 / 256, 1, 256, a2);
                }
                {
                    int write_prev = (il >= 2) ? 1 : 0;
                    void* a[] = { &d_r, &d_fo, &d_inj_ffn, (void*)&L.hc_attn_norm.ptr, &d_gr_xn, &d_xq_hc, &write_prev, &one, &eps };
                    launch(fn_gr_norm_quant, 4, 1, 256, a);
                    gemv(L.hc_attn_down_inject, d_gr_xn, d_xq_hc, d_gr_lo_inj);
                    void* a2[] = { &d_gr_lo_inj, &d_gr_lo, &d_xq_lo, &d_inj_attn, &one, &one };
                    launch(fn_gr_split_silu_quant, 1, 1, 256, a2);
                    gemv(L.hc_attn_up, d_gr_lo, d_xq_lo, d_gr_gate);
                    void* a3[] = { &d_gr_xn, &d_gr_gate, &d_xn, &d_xq, &one };
                    launch(fn_gr_gate_mean_quant, 1, 1, 256, a3);
                }
                {
                    gemv(L.attn_qkv_gate, d_xn, d_xq, d_qkv_gate);
                    gemv(L.ssm_beta_alpha, d_xn, d_xq, d_beta_alpha);
                    CUdeviceptr past = d_gdn_past[L.sub_idx];
                    CUdeviceptr state = d_gdn_state[L.sub_idx];
                    void* a1[] = { &d_qkv_gate, &d_beta_alpha, (void*)&L.ssm_conv1d.ptr, &past,
                                   &d_qkv, &d_alpha, &d_beta, (void*)&L.ssm_dt.ptr, (void*)&L.ssm_a.ptr, &eps };
                    launch(fn_gdn_conv_l2_gates, 65, 1, 128, a1);
                    void* a2[] = { &d_qkv, &d_alpha, &d_beta, &state, &d_gated };
                    launch(fn_gdn_state_reg, 1024, 1, 128, a2);
                    void* a3[] = { &d_gated, &d_qkv_gate, (void*)&L.ssm_norm.ptr, &d_xq_4096, &eps };
                    launch(fn_gdn_out_sigmoid_quant, 32, 1, 128, a3);
                    gemv(L.ssm_out, d_gated, d_xq_4096, d_ao);
                }
                {
                    void* a[] = { &d_r, &d_ao, &d_inj_attn, (void*)&L.hc_ffn_norm.ptr, &d_gr_xn, &d_xq_hc, &one, &one, &eps };
                    launch(fn_gr_norm_quant, 4, 1, 256, a);
                    gemv(L.hc_ffn_down_inject, d_gr_xn, d_xq_hc, d_gr_lo_inj);
                    void* a2[] = { &d_gr_lo_inj, &d_gr_lo, &d_xq_lo, &d_inj_ffn, &one, &one };
                    launch(fn_gr_split_silu_quant, 1, 1, 256, a2);
                    gemv(L.hc_ffn_up, d_gr_lo, d_xq_lo, d_gr_gate);
                    void* a3[] = { &d_gr_xn, &d_gr_gate, &d_xn, &d_xq, &one };
                    launch(fn_gr_gate_mean_quant, 1, 1, 256, a3);
                }
                gemv(L.ffn_gate_inp, d_xn, d_xq, d_router_logits);
                {
                    void* ar[] = { &d_router_logits, &d_top8_ids, &d_top8_w };
                    launch(fn_router_top8, 1, 1, 256, ar);
                }
                cu.cuMemcpyDtoHAsync_v2(h_route_pkg, d_route_pkg, ROUTE_PKG_BYTES, st);
            };

            if (L.is_gdn) {
                if (!gdn_graph[il]) {
                    cu.check(cu.cuStreamBeginCapture_v2(st, 2), "begin gdn capture");
                    emit_gdn_prefix();
                    CUgraph g = nullptr;
                    cu.check(cu.cuStreamEndCapture(st, &g), "end gdn capture");
                    cu.check(cu.cuGraphInstantiateWithFlags(&gdn_graph[il], g, 0), "inst gdn graph");
                    cu.cuGraphDestroy(g);
                }
                cu.check(cu.cuGraphLaunch(gdn_graph[il], st), "launch gdn graph");
            } else {
                // Full Attention layer (captured in CUDA Graph via device-side d_pos!)
                if (!gdn_graph[il]) {
                    cu.check(cu.cuStreamBeginCapture_v2(st, 2), "begin attn capture");
                    {
                        int write_prev = (il >= 2) ? 1 : 0;
                        void* a[] = { &d_r, &d_fo, &d_inj_ffn, (void*)&L.hc_attn_norm.ptr, &d_gr_xn, &d_xq_hc, &write_prev, &one, &eps };
                        launch(fn_gr_norm_quant, 4, 1, 256, a);
                        gemv(L.hc_attn_down_inject, d_gr_xn, d_xq_hc, d_gr_lo_inj);
                        void* a2[] = { &d_gr_lo_inj, &d_gr_lo, &d_xq_lo, &d_inj_attn, &one, &one };
                        launch(fn_gr_split_silu_quant, 1, 1, 256, a2);
                        gemv(L.hc_attn_up, d_gr_lo, d_xq_lo, d_gr_gate);
                        void* a3[] = { &d_gr_xn, &d_gr_gate, &d_xn, &d_xq, &one };
                        launch(fn_gr_gate_mean_quant, 1, 1, 256, a3);
                    }
                    gemv(L.attn_q, d_xn, d_xq, d_qg);
                    gemv(L.attn_k, d_xn, d_xq, d_k_raw);
                    gemv(L.attn_v, d_xn, d_xq, d_v_raw);
                    void* aq[] = { &d_qg, (void*)&L.attn_q_norm.ptr, &d_q, &d_pos, &eps };
                    launch(fn_q_norm_rope_split, Q4_N_HEADS, 1, 256, aq);
                    CUdeviceptr kc = d_k_cache[L.sub_idx], vc = d_v_cache[L.sub_idx];
                    void* ak[] = { &d_k_raw, &d_v_raw, (void*)&L.attn_k_norm.ptr, &kc, &vc, &d_pos, &eps };
                    launch(fn_k_norm_rope_store_kv, Q4_N_KV_HEADS, 1, 256, ak);
                    void* aa[] = { &d_q, &kc, &vc, &d_att, &d_pos };
                    launch(fn_gqa_decode_attn, Q4_N_HEADS, 1, 256, aa);
                    void* am[] = { &d_att, &d_qg, &d_xq_4096 };
                    launch(fn_mul_sigmoid_q8_1, Q4_N_HEADS, 1, 256, am);
                    gemv(L.attn_output, d_att, d_xq_4096, d_ao);
                    {
                        void* a[] = { &d_r, &d_ao, &d_inj_attn, (void*)&L.hc_ffn_norm.ptr, &d_gr_xn, &d_xq_hc, &one, &one, &eps };
                        launch(fn_gr_norm_quant, 4, 1, 256, a);
                        gemv(L.hc_ffn_down_inject, d_gr_xn, d_xq_hc, d_gr_lo_inj);
                        void* a2[] = { &d_gr_lo_inj, &d_gr_lo, &d_xq_lo, &d_inj_ffn, &one, &one };
                        launch(fn_gr_split_silu_quant, 1, 1, 256, a2);
                        gemv(L.hc_ffn_up, d_gr_lo, d_xq_lo, d_gr_gate);
                        void* a3[] = { &d_gr_xn, &d_gr_gate, &d_xn, &d_xq, &one };
                        launch(fn_gr_gate_mean_quant, 1, 1, 256, a3);
                    }
                    gemv(L.ffn_gate_inp, d_xn, d_xq, d_router_logits);
                    {
                        void* ar[] = { &d_router_logits, &d_top8_ids, &d_top8_w };
                        launch(fn_router_top8, 1, 1, 256, ar);
                    }
                    cu.cuMemcpyDtoHAsync_v2(h_route_pkg, d_route_pkg, ROUTE_PKG_BYTES, st);
                    CUgraph g = nullptr;
                    cu.check(cu.cuStreamEndCapture(st, &g), "end attn capture");
                    cu.check(cu.cuGraphInstantiateWithFlags(&gdn_graph[il], g, 0), "inst attn graph");
                    cu.cuGraphDestroy(g);
                }
                cu.check(cu.cuGraphLaunch(gdn_graph[il], st), "launch attn graph");
            }
            cu.cuEventRecord(ev_route, st);

            // Queue Shared Expert on GPU via CUDA Graph so GPU never idles while host waits for ev_route!
            if (!shexp_graph[il]) {
                cu.check(cu.cuStreamBeginCapture_v2(st, 2), "begin shexp capture");
                gemv(L.ffn_gate_shexp, d_xn, d_xq, d_sh_g);
                gemv(L.ffn_up_shexp,   d_xn, d_xq, d_sh_u);
                {
                    int n512 = Q4_FFN_DIM;
                    void* as[] = { &d_sh_g, &d_sh_u, &d_sh_xq, &n512 };
                    launch(fn_swiglu_q8_1, 2, 1, 256, as);
                }
                gemv(L.ffn_down_shexp, 0, d_sh_xq, d_fo);
                gemv(L.ffn_gate_inp_shexp, d_xn, d_xq, d_sg);
                CUgraph g = nullptr;
                cu.check(cu.cuStreamEndCapture(st, &g), "end shexp capture");
                cu.check(cu.cuGraphInstantiateWithFlags(&shexp_graph[il], g, 0), "inst shexp graph");
                cu.cuGraphDestroy(g);
            }
            cu.check(cu.cuGraphLaunch(shexp_graph[il], st), "launch shexp graph");

            // Wait for router IDs + xn to arrive on host (~20us, overlapped with Shared Expert!)
            auto tw0 = clk::now();
            cu.cuEventSynchronize(ev_route);
            if (need_logits) prof_gpu_wait_ms += to_ms(tw0, clk::now());

            // BasinKV: semantically refresh Top-92 cold KV blocks for Full Attention layers when pos >= 2048
            if (!L.is_gdn && basin.n_cold > BASIN_COLD_SLOTS &&
                ((need_logits && (pos & 15) == 0) || (!need_logits && (pos & 127) == 0))) {
                basin.refresh_layer(L.sub_idx, cu, st, d_q, d_k_cache[L.sub_idx], d_v_cache[L.sub_idx]);
            }

            // Partition 8 selected experts into VRAM vs CPU
            VramExpDesc vd{};
            vd.gate_type = (int)L.gate_type; vd.up_type = (int)L.up_type; vd.down_type = (int)L.down_type;
            vd.gate_rb = L.gate_rb; vd.up_rb = L.up_rb; vd.down_rb = L.down_rb;
            vd.count = 0;

            int cpu_ids[8]; float cpu_w[8]; uint8_t cpu_was_nvme[8]; int n_cpu = 0;
            bool has_nvme = false;
            for (int k = 0; k < Q4_TOP_K; ++k) {
                int eid = h_top8_ids[k];
                float w = h_top8_w[k];
                if (record_expert_hits) expert_hit_counts[il][eid]++;
                ExpertLoc& ex = L.experts[eid];
                if (ex.tier == 0) {
                    int vc = vd.count++;
                    vd.gate_ptr[vc] = ex.vram_gate;
                    vd.up_ptr[vc]   = ex.vram_up;
                    vd.down_ptr[vc] = ex.vram_down;
                    vd.weight[vc]   = w;
                    if (ex.vram_lru_slot >= 0) vram_lru_ref[ex.vram_lru_slot] = 1;
                    stat_vram_hits++;
                } else {
                    cpu_ids[n_cpu] = eid;
                    cpu_w[n_cpu]   = w;
                    if (ex.tier == 1) {
                        cpu_was_nvme[n_cpu] = 0;
                        stat_ram_hits++;
                        if (ex.ram_lru_slot >= 0) lru_ref[ex.ram_lru_slot] = 1;
                        if (ex.is_static_ram && ex.ram_hits < 65535) ex.ram_hits++;
                    } else {
                        cpu_was_nvme[n_cpu] = 1;
                        stat_nvme_hits++;
                        has_nvme = true;
                    }
                    n_cpu++;
                }
            }

            // Launch ALL VRAM-resident routed experts on GPU asynchronously (fused Gate+Up+SwiGLU+Q8_1)!
            if (vd.count > 0) {
                void* agu[] = { &vd, &d_xq, &d_vram_hq };
                launch(fn_moe_vram_gu, Q4_FFN_DIM / 32, (unsigned)vd.count, 256, agu);
                void* ad[] = { &vd, &d_vram_hq, &d_fo_vram };
                launch(fn_moe_vram_down, Q4_N_EMBD / 4, 1, 128, ad);
            }

            // SIMULTANEOUSLY compute all CPU cold experts on SpinPool (overlapped with async NVMe DMA!)
            if (n_cpu > 0) {
                auto tc0 = clk::now();
                AsyncNvmeBatch nvme_batch;
                if (has_nvme) {
                    start_nvme_reads(il, cpu_ids, n_cpu, nvme_batch);
                }
                quantize_row_q8_K_avx2(h_xn, cpu_xq, Q4_N_EMBD);

                auto run_phase_a_2rows = [&](const int* sub_k, int n_sub, auto dot_2r) {
                    int total_gu = n_sub * Q4_FFN_DIM;
                    constexpr int nb_in = Q4_N_EMBD >> 8;
                    pool.run([&](int tid, int nt) {
                        int r0 = (total_gu * tid) / nt;
                        int r1 = (total_gu * (tid + 1)) / nt;
                        for (int idx = r0; idx < r1; ++idx) {
                            int sk = idx / Q4_FFN_DIM;
                            int k = sub_k[sk];
                            int r = idx - sk * Q4_FFN_DIM;
                            const ExpertLoc& ex = L.experts[cpu_ids[k]];
                            if (r + 2 < Q4_FFN_DIM) {
                                _mm_prefetch((const char*)(ex.host_gate + (size_t)(r + 2) * L.gate_rb), _MM_HINT_T0);
                                _mm_prefetch((const char*)(ex.host_up   + (size_t)(r + 2) * L.up_rb),   _MM_HINT_T0);
                            }
                            float g, u;
                            dot_2r(ex.host_gate + (size_t)r * L.gate_rb, ex.host_up + (size_t)r * L.up_rb, cpu_xq, nb_in, g, u);
                            cpu_h[k][r] = fast_silu(g) * u;
                        }
                    });
                };

                auto run_phase_a_t = [&](const int* sub_k, int n_sub, auto dot_g, auto dot_u) {
                    int total_gu = n_sub * Q4_FFN_DIM;
                    constexpr int nb_in = Q4_N_EMBD >> 8;
                    pool.run([&](int tid, int nt) {
                        int r0 = (total_gu * tid) / nt;
                        int r1 = (total_gu * (tid + 1)) / nt;
                        for (int idx = r0; idx < r1; ++idx) {
                            int sk = idx / Q4_FFN_DIM;
                            int k = sub_k[sk];
                            int r = idx - sk * Q4_FFN_DIM;
                            const ExpertLoc& ex = L.experts[cpu_ids[k]];
                            if (r + 2 < Q4_FFN_DIM) {
                                _mm_prefetch((const char*)(ex.host_gate + (size_t)(r + 2) * L.gate_rb), _MM_HINT_T0);
                                _mm_prefetch((const char*)(ex.host_up   + (size_t)(r + 2) * L.up_rb),   _MM_HINT_T0);
                            }
                            float g = dot_g(ex.host_gate + (size_t)r * L.gate_rb, cpu_xq, nb_in);
                            float u = dot_u(ex.host_up   + (size_t)r * L.up_rb,   cpu_xq, nb_in);
                            cpu_h[k][r] = fast_silu(g) * u;
                        }
                    });
                };

                auto run_phase_a_subset = [&](const int* sub_k, int n_sub) {
                    if (n_sub <= 0) return;
                    if (L.gate_type == L.up_type) {
                        switch (L.gate_type) {
                            case GGML_IQ3_S:   run_phase_a_t(sub_k, n_sub, cpu_dot_iq3_s_q8_K,   cpu_dot_iq3_s_q8_K);   return;
                            case GGML_IQ3_XXS: run_phase_a_t(sub_k, n_sub, cpu_dot_iq3_xxs_q8_K, cpu_dot_iq3_xxs_q8_K); return;
                            case GGML_IQ2_S:   run_phase_a_t(sub_k, n_sub, cpu_dot_iq2_s_q8_K,   cpu_dot_iq2_s_q8_K);   return;
                            case GGML_IQ2_XS:  run_phase_a_t(sub_k, n_sub, cpu_dot_iq2_xs_q8_K,  cpu_dot_iq2_xs_q8_K);  return;
                            case GGML_IQ2_XXS: run_phase_a_t(sub_k, n_sub, cpu_dot_iq2_xxs_q8_K, cpu_dot_iq2_xxs_q8_K); return;
                            case GGML_IQ1_M:   run_phase_a_t(sub_k, n_sub, cpu_dot_iq1_m_q8_K,   cpu_dot_iq1_m_q8_K);   return;
                            default: break;
                        }
                    }
                    run_phase_a_t(sub_k, n_sub,
                        [&](const uint8_t* p, const CpuBlockQ8K* x, int) { return cpu_dot_quant(L.gate_type, p, x, Q4_N_EMBD); },
                        [&](const uint8_t* p, const CpuBlockQ8K* x, int) { return cpu_dot_quant(L.up_type,   p, x, Q4_N_EMBD); });
                };

                // Phase B: Expert-outer 1-row Down projection (avoids YMM register spilling on AVX2!)
                auto run_phase_b_t = [&](const int* sub_k, int n_sub, bool init_out, auto dot_fn) {
                    if (n_sub <= 0) return;
                    constexpr int nb_ffn = Q4_FFN_DIM >> 8;
                    pool.run([&](int tid, int nt) {
                        int r0 = (Q4_N_EMBD * tid) / nt;
                        int r1 = (Q4_N_EMBD * (tid + 1)) / nt;
                        int k_start = 0;
                        if (init_out) {
                            int k0 = sub_k[0];
                            const ExpertLoc& ex0 = L.experts[cpu_ids[k0]];
                            float w0 = cpu_w[k0];
                            for (int r = r0; r < r1; ++r) {
                                if (r + 3 < r1) _mm_prefetch((const char*)(ex0.host_down + (size_t)(r + 3) * L.down_rb), _MM_HINT_T0);
                                h_fo_cpu[r] = w0 * dot_fn(ex0.host_down + (size_t)r * L.down_rb, cpu_hq[k0], nb_ffn);
                            }
                            k_start = 1;
                        }
                        for (int sk = k_start; sk < n_sub; ++sk) {
                            int k = sub_k[sk];
                            const ExpertLoc& ex = L.experts[cpu_ids[k]];
                            float wk = cpu_w[k];
                            for (int r = r0; r < r1; ++r) {
                                if (r + 3 < r1) _mm_prefetch((const char*)(ex.host_down + (size_t)(r + 3) * L.down_rb), _MM_HINT_T0);
                                h_fo_cpu[r] += wk * dot_fn(ex.host_down + (size_t)r * L.down_rb, cpu_hq[k], nb_ffn);
                            }
                        }
                    });
                };

                auto run_phase_b_subset = [&](const int* sub_k, int n_sub, bool init_out) {
                    if (n_sub <= 0) return;
                    switch (L.down_type) {
                        case GGML_IQ3_S:   run_phase_b_t(sub_k, n_sub, init_out, cpu_dot_iq3_s_q8_K);   break;
                        case GGML_IQ3_XXS: run_phase_b_t(sub_k, n_sub, init_out, cpu_dot_iq3_xxs_q8_K); break;
                        case GGML_IQ2_S:   run_phase_b_t(sub_k, n_sub, init_out, cpu_dot_iq2_s_q8_K);   break;
                        case GGML_IQ2_XS:  run_phase_b_t(sub_k, n_sub, init_out, cpu_dot_iq2_xs_q8_K);  break;
                        case GGML_IQ2_XXS: run_phase_b_t(sub_k, n_sub, init_out, cpu_dot_iq2_xxs_q8_K); break;
                        case GGML_IQ1_M:   run_phase_b_t(sub_k, n_sub, init_out, cpu_dot_iq1_m_q8_K);   break;
                        default:
                            run_phase_b_t(sub_k, n_sub, init_out, [&](const uint8_t* a, const CpuBlockQ8K* x, int) {
                                return cpu_dot_quant(L.down_type, a, x, Q4_FFN_DIM);
                            });
                            break;
                    }
                };

                if (!has_nvme) {
                    int all_k[8] = {0,1,2,3,4,5,6,7};
                    run_phase_a_subset(all_k, n_cpu);
                    for (int k = 0; k < n_cpu; ++k) quantize_row_q8_K_avx2(cpu_h[k], cpu_hq[k], Q4_FFN_DIM);
                    run_phase_b_subset(all_k, n_cpu, true);
                } else {
                    int ram_k[8], nvme_k[8], n_ram_k = 0, n_nvme_k = 0;
                    for (int k = 0; k < n_cpu; ++k) {
                        if (cpu_was_nvme[k]) nvme_k[n_nvme_k++] = k;
                        else ram_k[n_ram_k++] = k;
                    }
                    // Compute BOTH Phase A & Phase B for RAM-resident experts WHILE NVMe DMA is in flight!
                    if (n_ram_k > 0) {
                        run_phase_a_subset(ram_k, n_ram_k);
                        for (int sk = 0; sk < n_ram_k; ++sk) quantize_row_q8_K_avx2(cpu_h[ram_k[sk]], cpu_hq[ram_k[sk]], Q4_FFN_DIM);
                        run_phase_b_subset(ram_k, n_ram_k, true);
                    }
                    if (nvme_batch.n_io > 0) {
                        WaitForMultipleObjects(nvme_batch.n_io, nvme_batch.wait_ev, TRUE, INFINITE);
                    }
                    run_phase_a_subset(nvme_k, n_nvme_k);
                    for (int sk = 0; sk < n_nvme_k; ++sk) quantize_row_q8_K_avx2(cpu_h[nvme_k[sk]], cpu_hq[nvme_k[sk]], Q4_FFN_DIM);
                    run_phase_b_subset(nvme_k, n_nvme_k, n_ram_k == 0);
                }
                cu.cuMemcpyHtoDAsync_v2(d_fo_cpu, h_fo_cpu, Q4_N_EMBD * sizeof(float), st);
                if (need_logits) {
                    double dt = to_ms(tc0, clk::now());
                    if (has_nvme) { prof_cpu_nvme_ms += dt; prof_cpu_nvme_calls++; }
                    else { prof_cpu_ram_ms += dt; prof_cpu_ram_calls++; }
                }
            }

            // Combine Shared Expert + VRAM Experts + CPU Experts
            {
                int hv = (vd.count > 0) ? 1 : 0;
                int hc = (n_cpu > 0) ? 1 : 0;
                void* ac[] = { &d_fo, &d_sg, &d_fo_vram, &d_fo_cpu, &hv, &hc };
                launch(fn_moe_combine, Q4_N_EMBD / 256, 1, 256, ac);
            }

            // Commit FFN write immediately for blk.0 (so blk.1 PLE sees it) and blk.39 (before output_hc)
            if (il == 0 || il == Q4_N_LAYERS - 1) {
                void* aw[] = { &d_r, &d_fo, &d_inj_ffn };
                launch(fn_gr_write, 4, 1, 256, aw);
            }

            // Rate-limited Dynamic VRAM LRU promotion (max 8/token, ram_hits>=2, Clock-protected!)
            if (d_vram_lru_arena && n_cpu > 0 && vram_promotes_this_tok < 8) {
                for (int k = 0; k < n_cpu && vram_promotes_this_tok < 8; ++k) {
                    int eid = cpu_ids[k];
                    ExpertLoc& ex = L.experts[eid];
                    if (ex.tier == 1 && ex.is_static_ram && ex.ram_hits >= 2) {
                        auto tpr0 = clk::now();
                        promote_to_vram_lru(il, eid, vram_promotes_this_tok);
                        if (need_logits) prof_promote_ms += to_ms(tpr0, clk::now());
                        vram_promotes_this_tok++;
                        break; // at most 1 per layer
                    }
                }
            }
        }

        if (!need_logits) return 0;

        // 4. Final Output HC + LM Head (Q6_K [2048, 248320]) via CUDA Graph for BOTH greedy AND Web UI sampling!
        auto tlm0 = clk::now();
        int32_t tok_out = run_lm_head(temp, top_p, top_k, rng);
        prof_lm_head_ms += to_ms(tlm0, clk::now());
        return tok_out;
    }

    int32_t sample_from_topk64(int top_k, float temp, float top_p, std::mt19937& rng) const {
        int k = std::min(std::max(top_k, 1), 64);
        float mx = h_topk_vals[0];
        double sum = 0.0;
        double probs[64];
        for (int i = 0; i < k; ++i) {
            probs[i] = std::exp((double)(h_topk_vals[i] - mx) / (double)temp);
            sum += probs[i];
        }
        double cum = 0.0;
        int keep = k;
        for (int i = 0; i < k; ++i) {
            probs[i] /= sum;
            cum += probs[i];
            if (cum >= top_p) { keep = i + 1; break; }
        }
        std::uniform_real_distribution<double> dist(0.0, cum);
        double r = dist(rng), acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return h_topk_ids[i];
        }
        return h_topk_ids[0];
    }

    int32_t run_lm_head(float temp, float top_p, int top_k, std::mt19937* rng) {
        float eps = Q4_RMS_EPS;
        int one = 1, zero = 0;
        int nv = Q4_VOCAB;
        auto emit_lm_body = [&]() {
            CUdeviceptr nullp = 0;
            void* a1[] = { &d_r, &nullp, &nullp, (void*)&out_hc_norm.ptr, &d_gr_xn, &d_xq_hc, &zero, &one, &eps };
            launch(fn_gr_norm_quant, 4, 1, 256, a1);
            gemv(out_hc_down, d_gr_xn, d_xq_hc, d_gr_lo);
            void* a2[] = { &d_gr_lo, &d_gr_lo, &d_xq_lo, &nullp, &zero, &one };
            launch(fn_gr_split_silu_quant, 1, 1, 256, a2);
            gemv(out_hc_up, d_gr_lo, d_xq_lo, d_gr_gate);
            void* a3[] = { &d_gr_xn, &d_gr_gate, &d_xn, &d_xq, &one };
            launch(fn_gr_gate_mean_quant, 1, 1, 256, a3);
            gemv(out_weight, d_xn, d_xq, d_logits);
        };

        if (temp <= 0.0f || !rng) {
            if (!lm_graph_greedy) {
                cu.check(cu.cuStreamBeginCapture_v2(st, 2), "begin lm greedy capture");
                emit_lm_body();
                void* am1[] = { &d_logits, &nv, &d_topk_tmp_v, &d_topk_tmp_i };
                launch(fn_argmax_s1, 32, 1, 256, am1);
                void* am2[] = { &d_topk_tmp_v, &d_topk_tmp_i, &d_argmax };
                launch(fn_argmax_s2, 1, 1, 32, am2);
                cu.cuMemcpyDtoHAsync_v2(h_argmax, d_argmax, sizeof(int32_t), st);
                CUgraph g = nullptr;
                cu.check(cu.cuStreamEndCapture(st, &g), "end lm greedy capture");
                cu.check(cu.cuGraphInstantiateWithFlags(&lm_graph_greedy, g, 0), "inst lm greedy graph");
                cu.cuGraphDestroy(g);
            }
            cu.check(cu.cuGraphLaunch(lm_graph_greedy, st), "launch lm greedy graph");
            cu.cuStreamSynchronize(st);
            return h_argmax[0];
        } else if (top_k > 0 && top_k <= 64) {
            if (!lm_graph_sample) {
                cu.check(cu.cuStreamBeginCapture_v2(st, 2), "begin lm sample capture");
                emit_lm_body();
                void* as1[] = { &d_logits, &nv, &d_topk_tmp_v, &d_topk_tmp_i };
                launch(fn_topk64_s1, 32, 1, 256, as1);
                void* as2[] = { &d_topk_tmp_v, &d_topk_tmp_i, &d_topk_out_v, &d_topk_out_i };
                launch(fn_topk64_s2, 1, 1, 256, as2);
                cu.cuMemcpyDtoHAsync_v2(h_topk_pkg, d_topk_pkg, TOPK_PKG_BYTES, st);
                CUgraph g = nullptr;
                cu.check(cu.cuStreamEndCapture(st, &g), "end lm sample capture");
                cu.check(cu.cuGraphInstantiateWithFlags(&lm_graph_sample, g, 0), "inst lm sample graph");
                cu.cuGraphDestroy(g);
            }
            cu.check(cu.cuGraphLaunch(lm_graph_sample, st), "launch lm sample graph");
            cu.cuStreamSynchronize(st);
            return sample_from_topk64(top_k, temp, top_p, *rng);
        } else {
            emit_lm_body();
            cu.cuMemcpyDtoHAsync_v2(h_logits, d_logits, Q4_VOCAB * sizeof(float), st);
            cu.cuStreamSynchronize(st);
            return sample_top_k_p(h_logits, Q4_VOCAB, temp, top_k, top_p, *rng);
        }
    }

    // Layer-First Expert-Grouped Batched Prefill:
    // Processes up to PREFILL_BATCH_MAX (64) tokens per chunk across each layer, grouping all CPU/NVMe
    // routed experts across the chunk so each active weight matrix is read from RAM/NVMe & unpacked ONCE.
    int32_t forward_prefill_batch(const int32_t* tokens, int n_tok, int pos_start, bool need_logits,
                                  float temp = 0.0f, float top_p = 0.95f, int top_k = 20,
                                  std::mt19937* rng = nullptr, const std::atomic<bool>* cancel_flag = nullptr,
                                  std::function<bool(int, int)> on_progress = nullptr) {
        if (n_tok <= 0) return 0;
        if (on_progress && !on_progress(0, n_tok)) return 0;
        if (n_tok == 1) {
            int32_t r = forward_token(tokens[0], pos_start, need_logits, temp, top_p, top_k, rng);
            if (on_progress) on_progress(1, 1);
            return r;
        }
        int c0 = 0;
        // Ensure all 40 CUDA Graphs (gdn_graph + shexp_graph) are captured on the very first token
        if (!gdn_graph[0] || !shexp_graph[0]) {
            forward_token(tokens[0], pos_start, false, temp, top_p, top_k, rng);
            c0 = 1;
            if (on_progress && !on_progress(c0, n_tok)) return 0;
            if (n_tok - c0 == 1) {
                int32_t r = forward_token(tokens[1], pos_start + 1, need_logits, temp, top_p, top_k, rng);
                if (on_progress) on_progress(n_tok, n_tok);
                return r;
            }
        }

        ensure_prefill_buffers();
        float eps = Q4_RMS_EPS;
        int one = 1, zero = 0;
        int32_t out_tok = 0;

        struct ExpTokRef { int t; float w; };
        std::vector<ExpTokRef> exp_buckets[Q4_N_EXP];
        for (int e = 0; e < Q4_N_EXP; ++e) exp_buckets[e].reserve(16);

        using clk = std::chrono::steady_clock;
        auto to_ms = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        double pf_s1_ms = 0, pf_ram_ms = 0, pf_nvme_wait_ms = 0, pf_nvme_cpu_ms = 0, pf_s3_ms = 0;
        int pf_ram_e_tot = 0, pf_nvme_e_tot = 0, pf_chunks = 0;

        while (c0 < n_tok) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) break;
            int p0 = pos_start + c0;
            int B = std::min(PREFILL_BATCH_MAX, n_tok - c0);
            // Never straddle BASIN_W (2048) inside a chunk so BasinKV's one-time 2K archive triggers cleanly
            if (p0 < BASIN_W && p0 + B > BASIN_W) B = BASIN_W - p0;
            if (B == 1) {
                bool last_c = (c0 + 1 == n_tok) && need_logits;
                out_tok = forward_token(tokens[c0], p0, last_c, temp, top_p, top_k, rng);
                c0 += 1;
                continue;
            }
            bool chunk_need_logits = need_logits && (c0 + B == n_tok);

            if (vram_copy_pending) {
                cu.cuStreamSynchronize(st_copy);
                vram_copy_pending = false;
            }
            // Archive any evicting BasinKV ring blocks for this chunk when p0 >= BASIN_W
            if (p0 >= BASIN_W) {
                for (int t = 0; t < B; ++t) {
                    basin.prepare_step(p0 + t, cu, st, d_k_cache, d_v_cache);
                }
            }

            // 1. Embed all B tokens into h_b_r and upload in one DMA
            for (int t = 0; t < B; ++t) {
                float* dst = h_b_r + (size_t)t * Q4_HC_DIM;
                const uint8_t* erow = h_token_embd + (size_t)tokens[c0 + t] * token_embd_rb;
                if (token_embd_type == GGML_BF16) {
                    const uint16_t* b = (const uint16_t*)erow;
                    for (int i = 0; i < Q4_N_EMBD; ++i) dst[i] = bf16_to_fp32(b[i]);
                } else if (token_embd_type == GGML_IQ4_NL) {
                    dequant_iq4_nl_row(erow, dst, Q4_N_EMBD);
                } else if (token_embd_type == GGML_Q8_0) {
                    dequant_q8_0_row(erow, dst, Q4_N_EMBD);
                }
                for (int c = 1; c < Q4_HC; ++c) std::memcpy(dst + c * Q4_N_EMBD, dst, Q4_N_EMBD * sizeof(float));
            }
            cu.cuMemcpyHtoDAsync_v2(d_b_r, h_b_r, (size_t)B * Q4_HC_DIM * sizeof(float), st);

            // Prepare device pos table for Full Attention layers (single HtoD upload per chunk)
            for (int t = 0; t < B; ++t) {
                int pt = p0 + t;
                h_b_pos[t * 3 + 0] = pt;
                h_b_pos[t * 3 + 1] = (pt < BASIN_W) ? pt : (BASIN_RECENT_START + ((pt - BASIN_RECENT_START) & 511));
                h_b_pos[t * 3 + 2] = (pt < BASIN_W) ? (pt + 1) : BASIN_W;
            }
            cu.cuMemcpyHtoDAsync_v2(d_b_pos, h_b_pos, (size_t)B * 3 * sizeof(int32_t), st);

            // 2. Layer-first forward pass across all 40 layers
            for (int il = 0; il < Q4_N_LAYERS; ++il) {
                if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) break;
                LayerWeights& L = layers[il];

                // ---- Stage 1: Fully Batched GPU GEMM + Register-Resident GDN + Overlapped Shared Expert ----
                auto ts1_0 = clk::now();
                if (il == Q4_PLE_LAYER) {
                    for (int t = 0; t < B; ++t) {
                        start_ple_reads(tokens[c0 + t], p0 + t);
                        finish_ple_reads();
                        cu.cuMemcpyDtoDAsync_v2(d_b_ple + (size_t)t * Q4_N_EMBD * sizeof(float),
                                                d_ple_emb, Q4_N_EMBD * sizeof(float), st);
                    }
                    gemm(L.ple_key,   d_b_ple, 0, d_b_gr_xn, B);
                    gemm(L.ple_value, d_b_ple, 0, d_b_ao,    B);
                    for (int t = 0; t < B; ++t) {
                        CUdeviceptr pk = d_b_gr_xn + (size_t)t * Q4_HC_DIM * sizeof(float);
                        CUdeviceptr pv = d_b_ao    + (size_t)t * Q4_N_EMBD * sizeof(float);
                        CUdeviceptr pr = d_b_r     + (size_t)t * Q4_HC_DIM * sizeof(float);
                        void* a1[] = { &pk, &pv, &pr, (void*)&L.ple_norm_key.ptr, (void*)&L.ple_norm_query.ptr,
                                       (void*)&L.ple_norm_conv.ptr, &d_ple_gated, &d_ple_conv_in, &eps };
                        launch(fn_ple_gate_norm, 4, 1, 256, a1);
                        void* a2[] = { &d_ple_conv_in, &d_ple_gated, (void*)&L.ple_conv1d.ptr, &d_ple_hist, &pr };
                        launch(fn_ple_conv_res, 8192 / 256, 1, 256, a2);
                    }
                }

                // Pre-Attention Hyper-Connections (100% batched across all B tokens)
                {
                    int write_prev = (il >= 2) ? 1 : 0;
                    void* a[] = { &d_b_r, &d_b_fo, &d_b_inj, (void*)&L.hc_attn_norm.ptr, &d_b_gr_xn, &d_b_xq_hc, &write_prev, &one, &eps };
                    launch(fn_gr_norm_quant, 4, (unsigned)B, 256, a);
                    gemm(L.hc_attn_down_inject, d_b_gr_xn, d_b_xq_hc, d_b_gr_lo_inj, B);
                    void* a2[] = { &d_b_gr_lo_inj, &d_b_gr_lo, &d_b_xq_hc, &d_b_inj_attn, &one, &one };
                    launch(fn_gr_split_silu_quant, 1, (unsigned)B, 256, a2);
                    gemm(L.hc_attn_up, d_b_gr_lo, d_b_xq_hc, d_b_work12, B);
                    void* a3[] = { &d_b_gr_xn, &d_b_work12, &d_b_xn, &d_b_xq, &one };
                    launch(fn_gr_gate_mean_quant, 1, (unsigned)B, 256, a3);
                }

                // GDN (30 layers) or Full Attention (10 layers)
                if (L.is_gdn) {
                    gemm(L.attn_qkv_gate,  d_b_xn, d_b_xq, d_b_work12,     B);
                    gemm(L.ssm_beta_alpha, d_b_xn, d_b_xq, d_b_beta_alpha, B);
                    CUdeviceptr past  = d_gdn_past[L.sub_idx];
                    CUdeviceptr state = d_gdn_state[L.sub_idx];
                    void* a1[] = { &d_b_work12, &d_b_beta_alpha, (void*)&L.ssm_conv1d.ptr, &past,
                                   &d_b_gr_xn, &d_b_alpha, &d_b_beta, (void*)&L.ssm_dt.ptr, (void*)&L.ssm_a.ptr, &eps, &B };
                    launch(fn_gdn_conv_l2_gates_batch, 65, 1, 128, a1);
                    void* a2[] = { &d_b_gr_xn, &d_b_alpha, &d_b_beta, &state, &d_b_gated, &B };
                    launch(fn_gdn_state_reg_batch, 1024, 1, 128, a2);
                    void* a3[] = { &d_b_gated, &d_b_work12, (void*)&L.ssm_norm.ptr, &d_b_xq_hc, &eps };
                    launch(fn_gdn_out_sigmoid_quant, 32, (unsigned)B, 128, a3);
                    gemm(L.ssm_out, d_b_gated, d_b_xq_hc, d_b_ao, B);
                } else {
                    gemm(L.attn_q, d_b_xn, d_b_xq, d_b_gr_xn, B);
                    gemm(L.attn_k, d_b_xn, d_b_xq, d_b_k_raw, B);
                    gemm(L.attn_v, d_b_xn, d_b_xq, d_b_v_raw, B);
                    CUdeviceptr kc = d_k_cache[L.sub_idx], vc = d_v_cache[L.sub_idx];
                    // Use d_b_work12 as q_all[B, 4096] (unused during Full Attention)
                    void* aq[] = { &d_b_gr_xn, (void*)&L.attn_q_norm.ptr, &d_b_work12, &d_b_pos, &eps };
                    launch(fn_q_norm_rope_split, Q4_N_HEADS, (unsigned)B, 256, aq);
                    void* ak[] = { &d_b_k_raw, &d_b_v_raw, (void*)&L.attn_k_norm.ptr, &kc, &vc, &d_b_pos, &eps };
                    launch(fn_k_norm_rope_store_kv, Q4_N_KV_HEADS, (unsigned)B, 256, ak);
                    if (basin.n_cold > BASIN_COLD_SLOTS) {
                        CUdeviceptr q_last = d_b_work12 + (size_t)(B - 1) * 4096 * sizeof(float);
                        basin.refresh_layer(L.sub_idx, cu, st, q_last, kc, vc);
                    }
                    void* aa[] = { &d_b_work12, &kc, &vc, &d_b_gated, &d_b_pos, &B };
                    launch(fn_gqa_prefill_attn, Q4_N_HEADS, (unsigned)B, 256, aa);
                    void* am[] = { &d_b_gated, &d_b_gr_xn, &d_b_xq_hc };
                    launch(fn_mul_sigmoid_q8_1, Q4_N_HEADS, (unsigned)B, 256, am);
                    gemm(L.attn_output, d_b_gated, d_b_xq_hc, d_b_ao, B);
                }

                // Post-Attention / Pre-FFN Hyper-Connections (100% batched across all B tokens)
                {
                    void* a[] = { &d_b_r, &d_b_ao, &d_b_inj_attn, (void*)&L.hc_ffn_norm.ptr, &d_b_gr_xn, &d_b_xq_hc, &one, &one, &eps };
                    launch(fn_gr_norm_quant, 4, (unsigned)B, 256, a);
                    gemm(L.hc_ffn_down_inject, d_b_gr_xn, d_b_xq_hc, d_b_gr_lo_inj, B);
                    void* a2[] = { &d_b_gr_lo_inj, &d_b_gr_lo, &d_b_xq_hc, &d_b_inj, &one, &one };
                    launch(fn_gr_split_silu_quant, 1, (unsigned)B, 256, a2);
                    gemm(L.hc_ffn_up, d_b_gr_lo, d_b_xq_hc, d_b_work12, B);
                    void* a3[] = { &d_b_gr_xn, &d_b_work12, &d_b_xn, &d_b_xq, &one };
                    launch(fn_gr_gate_mean_quant, 1, (unsigned)B, 256, a3);
                }

                // Router (100% batched) + Async DtoH
                gemm(L.ffn_gate_inp, d_b_xn, d_b_xq, d_b_work12, B);
                {
                    void* ar[] = { &d_b_work12, &d_b_ids, &d_b_ws };
                    launch(fn_router_top8, 1, (unsigned)B, 256, ar);
                }
                cu.cuMemcpyDtoHAsync_v2(h_b_xn,  d_b_xn,  (size_t)B * Q4_N_EMBD * sizeof(float), st);
                cu.cuMemcpyDtoHAsync_v2(h_b_ids, d_b_ids, (size_t)B * 8 * sizeof(int32_t), st);
                cu.cuMemcpyDtoHAsync_v2(h_b_ws,  d_b_ws,  (size_t)B * 8 * sizeof(float), st);
                cu.cuEventRecord(ev_route, st);

                // Queue Shared Expert Batched GEMMs BEFORE waiting on ev_route -> runs overlapped with CPU Stage 2!
                {
                    CUdeviceptr d_b_sh_g = d_b_work12;
                    CUdeviceptr d_b_sh_u = d_b_work12 + (size_t)PREFILL_BATCH_MAX * Q4_FFN_DIM * sizeof(float);
                    gemm(L.ffn_gate_shexp, d_b_xn, d_b_xq, d_b_sh_g, B);
                    gemm(L.ffn_up_shexp,   d_b_xn, d_b_xq, d_b_sh_u, B);
                    int n512 = Q4_FFN_DIM;
                    void* as[] = { &d_b_sh_g, &d_b_sh_u, &d_b_xq_hc, &n512 };
                    launch(fn_swiglu_q8_1, 2, (unsigned)B, 256, as);
                    gemm(L.ffn_down_shexp, 0, d_b_xq_hc, d_b_fo, B);
                    gemm(L.ffn_gate_inp_shexp, d_b_xn, d_b_xq, d_b_sg, B);
                }

                cu.cuEventSynchronize(ev_route);
                pf_s1_ms += to_ms(ts1_0, clk::now());

                // ---- Stage 2: Partition VRAM vs CPU/NVMe experts & Group by Expert ID ----
                for (int e = 0; e < Q4_N_EXP; ++e) exp_buckets[e].clear();
                uint8_t tok_has_vram[PREFILL_BATCH_MAX]{};
                uint8_t tok_has_cpu[PREFILL_BATCH_MAX]{};
                bool any_cpu = false;

                for (int t = 0; t < B; ++t) {
                    const int32_t* ids = h_b_ids + (size_t)t * 8;
                    const float*   ws  = h_b_ws  + (size_t)t * 8;

                    VramExpDesc vd{};
                    vd.gate_type = (int)L.gate_type; vd.up_type = (int)L.up_type; vd.down_type = (int)L.down_type;
                    vd.gate_rb = L.gate_rb; vd.up_rb = L.up_rb; vd.down_rb = L.down_rb;
                    vd.count = 0;

                    for (int k = 0; k < Q4_TOP_K; ++k) {
                        int eid = ids[k];
                        float w = ws[k];
                        if (record_expert_hits) expert_hit_counts[il][eid]++;
                        ExpertLoc& ex = L.experts[eid];
                        if (ex.tier == 0) {
                            int vc = vd.count++;
                            vd.gate_ptr[vc] = ex.vram_gate;
                            vd.up_ptr[vc]   = ex.vram_up;
                            vd.down_ptr[vc] = ex.vram_down;
                            vd.weight[vc]   = w;
                            if (ex.vram_lru_slot >= 0) vram_lru_ref[ex.vram_lru_slot] = 1;
                            stat_vram_hits++;
                        } else {
                            exp_buckets[eid].push_back({ t, w });
                            tok_has_cpu[t] = 1;
                            any_cpu = true;
                            if (ex.tier == 1) {
                                stat_ram_hits++;
                                if (ex.ram_lru_slot >= 0) lru_ref[ex.ram_lru_slot] = 1;
                                if (ex.is_static_ram && ex.ram_hits < 65535) ex.ram_hits++;
                            } else {
                                stat_nvme_hits++;
                            }
                        }
                    }

                    // Queue VRAM experts on GPU immediately (overlaps with CPU/NVMe work!)
                    if (vd.count > 0) {
                        tok_has_vram[t] = 1;
                        CUdeviceptr pxq = d_b_xq      + (size_t)t * XQ_ROW_BYTES;
                        CUdeviceptr pvr = d_b_fo_vram + (size_t)t * Q4_N_EMBD * sizeof(float);
                        void* agu[] = { &vd, &pxq, &d_vram_hq };
                        launch(fn_moe_vram_gu, Q4_FFN_DIM / 32, (unsigned)vd.count, 256, agu);
                        void* ad[] = { &vd, &d_vram_hq, &pvr };
                        launch(fn_moe_vram_down, Q4_N_EMBD / 4, 1, 128, ad);
                    }
                }

                if (any_cpu) {
                    // Zero per-thread output accumulators & quantize all B tokens' xn in parallel on SpinPool
                    constexpr int NB_IN  = Q4_N_EMBD >> 8;
                    constexpr int NB_FFN = Q4_FFN_DIM >> 8;
                    const int nt = std::max(1, pool.n_threads);
                    const size_t fo_stride = (size_t)B * Q4_N_EMBD;
                    pool.run([&](int tid, int n_t) {
                        std::memset(b_thr_fo.data() + (size_t)tid * PREFILL_BATCH_MAX * Q4_N_EMBD, 0, fo_stride * sizeof(float));
                        for (int t = tid; t < B; t += n_t) {
                            if (!tok_has_cpu[t]) continue;
                            const float* xn_t = h_b_xn + (size_t)t * Q4_N_EMBD;
                            quantize_row_q8_K_avx2(xn_t, b_xq_buf.data() + (size_t)t * NB_IN, Q4_N_EMBD);
                        }
                    });

                    // Separate unique active CPU experts into RAM vs NVMe
                    int ram_eids[Q4_N_EXP], nvme_eids[Q4_N_EXP];
                    int n_ram_e = 0, n_nvme_e = 0;
                    for (int e = 0; e < Q4_N_EXP; ++e) {
                        if (exp_buckets[e].empty()) continue;
                        if (L.experts[e].tier == 1) ram_eids[n_ram_e++] = e;
                        else nvme_eids[n_nvme_e++] = e;
                    }

                    // Single-thread expert kernel (ZERO barriers inside an expert; parallelized ACROSS experts!)
                    auto run_expert_on_thread = [&](int tid, int eid) {
                        const auto& grp = exp_buckets[eid];
                        int M = (int)grp.size();
                        const ExpertLoc& ex = L.experts[eid];
                        const CpuBlockQ8K* xs[PREFILL_BATCH_MAX];
                        for (int m = 0; m < M; ++m) xs[m] = b_xq_buf.data() + (size_t)grp[m].t * NB_IN;

                        float* my_h = b_thr_h.data() + (size_t)tid * PREFILL_BATCH_MAX * Q4_FFN_DIM;
                        CpuBlockQ8K* my_hq = b_thr_hq.data() + (size_t)tid * PREFILL_BATCH_MAX * NB_FFN;
                        float* my_fo = b_thr_fo.data() + (size_t)tid * PREFILL_BATCH_MAX * Q4_N_EMBD;

                        if (M == 1) {
                            const CpuBlockQ8K* x0 = xs[0];
                            if (L.gate_type == L.up_type) {
                                for (int r = 0; r < Q4_FFN_DIM; ++r) {
                                    if (r + 2 < Q4_FFN_DIM) {
                                        _mm_prefetch((const char*)(ex.host_gate + (size_t)(r + 2) * L.gate_rb), _MM_HINT_T0);
                                        _mm_prefetch((const char*)(ex.host_up   + (size_t)(r + 2) * L.up_rb),   _MM_HINT_T0);
                                    }
                                    float g, u;
                                    cpu_dot_quant_2rows(L.gate_type, ex.host_gate + (size_t)r * L.gate_rb,
                                                        ex.host_up + (size_t)r * L.up_rb, x0, Q4_N_EMBD, g, u);
                                    my_h[r] = fast_silu(g) * u;
                                }
                            } else {
                                for (int r = 0; r < Q4_FFN_DIM; ++r) {
                                    float g = cpu_dot_quant(L.gate_type, ex.host_gate + (size_t)r * L.gate_rb, x0, Q4_N_EMBD);
                                    float u = cpu_dot_quant(L.up_type,   ex.host_up   + (size_t)r * L.up_rb,   x0, Q4_N_EMBD);
                                    my_h[r] = fast_silu(g) * u;
                                }
                            }
                            quantize_row_q8_K_avx2(my_h, my_hq, Q4_FFN_DIM);
                            float* dst_fo = my_fo + (size_t)grp[0].t * Q4_N_EMBD;
                            float w0 = grp[0].w;
                            for (int r = 0; r < Q4_N_EMBD; r += 2) {
                                if (r + 4 < Q4_N_EMBD) {
                                    _mm_prefetch((const char*)(ex.host_down + (size_t)(r + 4) * L.down_rb), _MM_HINT_T0);
                                    _mm_prefetch((const char*)(ex.host_down + (size_t)(r + 5) * L.down_rb), _MM_HINT_T0);
                                }
                                float o0, o1;
                                cpu_dot_quant_2rows(L.down_type, ex.host_down + (size_t)r * L.down_rb,
                                                    ex.host_down + (size_t)(r + 1) * L.down_rb, my_hq, Q4_FFN_DIM, o0, o1);
                                dst_fo[r]     += w0 * o0;
                                dst_fo[r + 1] += w0 * o1;
                            }
                            return;
                        }

                        float g_out[PREFILL_BATCH_MAX], u_out[PREFILL_BATCH_MAX];
                        for (int r = 0; r < Q4_FFN_DIM; ++r) {
                            if (r + 2 < Q4_FFN_DIM) {
                                _mm_prefetch((const char*)(ex.host_gate + (size_t)(r + 2) * L.gate_rb), _MM_HINT_T0);
                                _mm_prefetch((const char*)(ex.host_up   + (size_t)(r + 2) * L.up_rb),   _MM_HINT_T0);
                            }
                            cpu_dot_quant_batch(L.gate_type, ex.host_gate + (size_t)r * L.gate_rb, xs, M, Q4_N_EMBD, g_out);
                            cpu_dot_quant_batch(L.up_type,   ex.host_up   + (size_t)r * L.up_rb,   xs, M, Q4_N_EMBD, u_out);
                            for (int m = 0; m < M; ++m) {
                                my_h[(size_t)m * Q4_FFN_DIM + r] = fast_silu(g_out[m]) * u_out[m];
                            }
                        }

                        const CpuBlockQ8K* hqs[PREFILL_BATCH_MAX];
                        for (int m = 0; m < M; ++m) {
                            quantize_row_q8_K_avx2(my_h + (size_t)m * Q4_FFN_DIM, my_hq + (size_t)m * NB_FFN, Q4_FFN_DIM);
                            hqs[m] = my_hq + (size_t)m * NB_FFN;
                        }

                        float d_out[PREFILL_BATCH_MAX];
                        for (int r = 0; r < Q4_N_EMBD; ++r) {
                            if (r + 4 < Q4_N_EMBD) {
                                _mm_prefetch((const char*)(ex.host_down + (size_t)(r + 4) * L.down_rb), _MM_HINT_T0);
                            }
                            cpu_dot_quant_batch(L.down_type, ex.host_down + (size_t)r * L.down_rb, hqs, M, Q4_FFN_DIM, d_out);
                            for (int m = 0; m < M; ++m) {
                                my_fo[(size_t)grp[m].t * Q4_N_EMBD + r] += grp[m].w * d_out[m];
                            }
                        }
                    };

                    auto run_expert_list_parallel = [&](const int* eids, int count) {
                        if (count <= 0) return;
                        std::atomic<int> cur{0};
                        pool.run([&](int tid, int) {
                            while (true) {
                                int idx = cur.fetch_add(1, std::memory_order_relaxed);
                                if (idx >= count) break;
                                run_expert_on_thread(tid, eids[idx]);
                            }
                        });
                    };

                    // Ping-pong double-buffered NVMe DMA (2 banks of 12 events) overlapped with parallel CPU compute!
                    const int nvme_max_chunk = (use_pack && h_pack_io != INVALID_HANDLE_VALUE) ? 12 : 4;
                    AsyncNvmeBatch nvme_batch[2];
                    int cur_bank = 0;
                    int nvme_pos = 0;
                    int nvme_inflight = 0;
                    if (n_nvme_e > 0) {
                        nvme_inflight = std::min(nvme_max_chunk, n_nvme_e);
                        start_nvme_reads(il, nvme_eids, nvme_inflight, nvme_batch[cur_bank], cur_bank * 12);
                    }

                    pf_ram_e_tot += n_ram_e;
                    pf_nvme_e_tot += n_nvme_e;
                    // Compute ALL RAM experts in parallel while NVMe Bank 0 is in flight!
                    auto tram0 = clk::now();
                    run_expert_list_parallel(ram_eids, n_ram_e);
                    pf_ram_ms += to_ms(tram0, clk::now());

                    while (nvme_inflight > 0) {
                        auto tnw0 = clk::now();
                        if (nvme_batch[cur_bank].n_io > 0) {
                            WaitForMultipleObjects(nvme_batch[cur_bank].n_io, nvme_batch[cur_bank].wait_ev, TRUE, INFINITE);
                        }
                        pf_nvme_wait_ms += to_ms(tnw0, clk::now());
                        int done_start = nvme_pos;
                        int done_cnt   = nvme_inflight;
                        nvme_pos += done_cnt;
                        nvme_inflight = 0;

                        // Immediately kick NEXT NVMe chunk on the OTHER bank before computing this chunk!
                        int next_bank = cur_bank ^ 1;
                        if (nvme_pos < n_nvme_e) {
                            nvme_inflight = std::min(nvme_max_chunk, n_nvme_e - nvme_pos);
                            start_nvme_reads(il, nvme_eids + nvme_pos, nvme_inflight, nvme_batch[next_bank], next_bank * 12);
                        }

                        auto tnc0 = clk::now();
                        run_expert_list_parallel(nvme_eids + done_start, done_cnt);
                        pf_nvme_cpu_ms += to_ms(tnc0, clk::now());
                        cur_bank = next_bank;
                    }

                    // Reduce per-thread accumulators into h_b_fo_cpu in parallel
                    pool.run([&](int tid, int n_t) {
                        size_t s0 = (fo_stride * (size_t)tid) / (size_t)n_t;
                        size_t s1 = (fo_stride * (size_t)(tid + 1)) / (size_t)n_t;
                        const float* base0 = b_thr_fo.data();
                        for (size_t i = s0; i < s1; ++i) {
                            float acc = base0[i];
                            for (int k = 1; k < nt; ++k) {
                                acc += base0[(size_t)k * PREFILL_BATCH_MAX * Q4_N_EMBD + i];
                            }
                            h_b_fo_cpu[i] = acc;
                        }
                    });

                    cu.cuMemcpyHtoDAsync_v2(d_b_fo_cpu, h_b_fo_cpu, fo_stride * sizeof(float), st);
                }

                // ---- Stage 3: GPU Combine + Residual Write for all B tokens ----
                for (int t = 0; t < B; ++t) {
                    CUdeviceptr pfo  = d_b_fo      + (size_t)t * Q4_N_EMBD * sizeof(float);
                    CUdeviceptr psg  = d_b_sg      + (size_t)t * sizeof(float);
                    CUdeviceptr pvr  = d_b_fo_vram + (size_t)t * Q4_N_EMBD * sizeof(float);
                    CUdeviceptr pcp  = d_b_fo_cpu  + (size_t)t * Q4_N_EMBD * sizeof(float);
                    int hv = tok_has_vram[t] ? 1 : 0;
                    int hc = tok_has_cpu[t] ? 1 : 0;
                    void* ac[] = { &pfo, &psg, &pvr, &pcp, &hv, &hc };
                    launch(fn_moe_combine, Q4_N_EMBD / 256, 1, 256, ac);
                    if (il == 0 || il == Q4_N_LAYERS - 1) {
                        CUdeviceptr pr   = d_b_r   + (size_t)t * Q4_HC_DIM * sizeof(float);
                        CUdeviceptr pinj = d_b_inj + (size_t)t * Q4_HC * sizeof(float);
                        void* aw[] = { &pr, &pfo, &pinj };
                        launch(fn_gr_write, 4, 1, 256, aw);
                    }
                }
                if (on_progress && ((il + 1) % 8 == 0) && (il + 1 < Q4_N_LAYERS)) {
                    int est = c0 + (B * (il + 1)) / Q4_N_LAYERS;
                    on_progress(est, n_tok);
                }
            }

            // 3. If final chunk and logits requested, run Output HC + LM Head on token B - 1
            if (chunk_need_logits && !(cancel_flag && cancel_flag->load(std::memory_order_relaxed))) {
                cu.cuMemcpyDtoDAsync_v2(d_r, d_b_r + (size_t)(B - 1) * Q4_HC_DIM * sizeof(float),
                                        Q4_HC_DIM * sizeof(float), st);
                out_tok = run_lm_head(temp, top_p, top_k, rng);
            }
            c0 += B;
            pf_chunks++;
            if (on_progress && !on_progress(c0, n_tok)) break;
        }
        if (pf_chunks > 0) {
            std::fprintf(stderr, "[Prefill] tok=%d chunks=%d | gpu_s1=%.0fms ram_cpu=%.0fms nvme_wait=%.0fms nvme_cpu=%.0fms | uniq_exp: ram=%d nvme=%d\n",
                         n_tok, pf_chunks, pf_s1_ms, pf_ram_ms, pf_nvme_wait_ms, pf_nvme_cpu_ms, pf_ram_e_tot, pf_nvme_e_tot);
            std::fflush(stderr);
        }
        return out_tok;
    }

    int32_t sample_top_k_p(const float* logits, int n, float temp, int top_k, float top_p, std::mt19937& rng) {
        int k = std::min(std::max(top_k, 1), n);
        std::vector<std::pair<float, int32_t>> top;
        if (k <= 1024) {
            top.reserve(k);
            auto min_cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                return a.first > b.first;
            };
            for (int i = 0; i < k; ++i) top.push_back({logits[i], i});
            std::make_heap(top.begin(), top.end(), min_cmp);
            float thresh = top[0].first;
            for (int i = k; i < n; ++i) {
                float v = logits[i];
                if (v > thresh) {
                    std::pop_heap(top.begin(), top.end(), min_cmp);
                    top.back() = {v, i};
                    std::push_heap(top.begin(), top.end(), min_cmp);
                    thresh = top[0].first;
                }
            }
        } else {
            top.resize(n);
            for (int i = 0; i < n; ++i) top[i] = {logits[i], i};
            std::nth_element(top.begin(), top.begin() + k, top.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            top.resize(k);
        }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        float mx = top[0].first;
        double sum = 0.0;
        std::vector<double> probs(k);
        for (int i = 0; i < k; ++i) { probs[i] = std::exp((top[i].first - mx) / temp); sum += probs[i]; }
        double cum = 0.0;
        int keep = k;
        for (int i = 0; i < k; ++i) {
            probs[i] /= sum;
            cum += probs[i];
            if (cum >= top_p) { keep = i + 1; break; }
        }
        std::uniform_real_distribution<double> dist(0.0, cum);
        double r = dist(rng), acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return top[i].second;
        }
        return top[0].second;
    }

    ~Qwen4HyperEngine() {
        if (ctx && cu.cuCtxSetCurrent) cu.cuCtxSetCurrent(ctx);
        basin.destroy(cu);
        for (int i = 0; i < 16; ++i) if (ple_events[i]) CloseHandle(ple_events[i]);
        if (h_shard2_io != INVALID_HANDLE_VALUE) CloseHandle(h_shard2_io);
        for (int i = 0; i < Q4_N_LAYERS; ++i) {
            if (gdn_graph[i]) cu.cuGraphExecDestroy(gdn_graph[i]);
            if (shexp_graph[i]) cu.cuGraphExecDestroy(shexp_graph[i]);
        }
        if (lm_graph_greedy) cu.cuGraphExecDestroy(lm_graph_greedy);
        if (lm_graph_sample) cu.cuGraphExecDestroy(lm_graph_sample);
        for (int i = 0; i < 24; ++i) if (io_events[i]) CloseHandle(io_events[i]);
        if (h_shard1_io != INVALID_HANDLE_VALUE) CloseHandle(h_shard1_io);
        if (h_pack_io != INVALID_HANDLE_VALUE) CloseHandle(h_pack_io);
        for (auto p : vram_allocs) if (p) cu.cuMemFree_v2(p);
        for (auto p : ram_slabs) if (p) _aligned_free(p);
        if (h_r) cu.cuMemFreeHost(h_r);
        if (h_ple_emb) cu.cuMemFreeHost(h_ple_emb);
        if (h_route_pkg) cu.cuMemFreeHost(h_route_pkg);
        if (h_vram_stage) cu.cuMemFreeHost(h_vram_stage);
        if (h_fo_cpu) cu.cuMemFreeHost(h_fo_cpu);
        if (h_logits) cu.cuMemFreeHost(h_logits);
        if (h_argmax) cu.cuMemFreeHost(h_argmax);
        if (h_topk_pkg) cu.cuMemFreeHost(h_topk_pkg);
        if (h_pos) cu.cuMemFreeHost(h_pos);
        if (h_b_route) cu.cuMemFreeHost(h_b_route);
        if (h_b_xn) cu.cuMemFreeHost(h_b_xn);
        if (h_b_ids) cu.cuMemFreeHost(h_b_ids);
        if (h_b_ws) cu.cuMemFreeHost(h_b_ws);
        if (h_b_r) cu.cuMemFreeHost(h_b_r);
        if (h_b_fo_cpu) cu.cuMemFreeHost(h_b_fo_cpu);
        if (h_b_pos) cu.cuMemFreeHost(h_b_pos);
        if (ev_route) cu.cuEventDestroy_v2(ev_route);
        if (st_copy) cu.cuStreamDestroy_v2(st_copy);
        if (st) cu.cuStreamDestroy_v2(st);
        if (ctx) cu.cuCtxDestroy_v2(ctx);
    }
};
