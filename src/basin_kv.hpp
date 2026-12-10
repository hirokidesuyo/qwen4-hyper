#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include "cuda_drv.hpp"
#include "quant_tables.hpp"

// BasinKV-style Bounded-VRAM Sparse KV Cache Manager for Qwen4-35B-A3B (10 Full Attention layers)
// - Fixed GPU VRAM working set: W = 2048 tokens (40 MiB total across 10 layers — zero expert eviction!)
//   * Slots   0..63   ( 4 blocks): Attention Sinks (permanently pinned in VRAM)
//   * Slots  64..1535 (92 blocks): Top-92 semantically retrieved cold blocks
//   * Slots 1536..2047(32 blocks): Lossless recent sliding ring (512 tokens)
// - Dynamic host cold storage: allocated on-demand ONLY when pos >= 2048 in 4K-token chunks (INT8+scale)
// - Zero overhead (0 B RAM, 0 ms) when pos < 2048! Supports up to 64K+ context with O(1) GPU Attention.

static constexpr int BASIN_W             = 2048;
static constexpr int BASIN_BLOCK         = 16;
static constexpr int BASIN_SINK_BLOCKS   = 4;   // 64 tokens
static constexpr int BASIN_COLD_SLOTS    = 92;  // 1472 tokens
static constexpr int BASIN_RECENT_BLOCKS = 32;  // 512 tokens
static constexpr int BASIN_RECENT_START  = (BASIN_SINK_BLOCKS + BASIN_COLD_SLOTS) * BASIN_BLOCK; // 1536
static constexpr int BASIN_KV_ELEMS      = 512; // 2 KV heads * 256 head_dim
static constexpr int BASIN_BLOCK_ELEMS   = BASIN_BLOCK * BASIN_KV_ELEMS; // 8192
static constexpr size_t BASIN_BLOCK_FP16_BYTES = BASIN_BLOCK_ELEMS * sizeof(uint16_t); // 16384 B

struct BasinColdBlock {
    int8_t kq[BASIN_BLOCK][BASIN_KV_ELEMS];
    float  kscale[BASIN_BLOCK][2];
    int8_t vq[BASIN_BLOCK][BASIN_KV_ELEMS];
    float  vscale[BASIN_BLOCK][2];
    float  k_mean[BASIN_KV_ELEMS]; // Mean post-RoPE K centroid for fast relevance scoring
};

struct BasinKVManager {
    static constexpr int N_FA = 10;
    static constexpr int CHUNK_BLOCKS = 256; // 4096 tokens per dynamic host chunk

    // Dynamic host storage: chunks[layer][chunk_idx] -> array of 256 BasinColdBlocks
    std::vector<BasinColdBlock*> chunks[N_FA];
    int n_cold = 0; // Number of archived cold blocks (each = 16 tokens)
    bool initialized_2k = false;

    // For each VRAM cold slot (0..91 -> VRAM block 4..95), which cold block ID is currently resident (-1 if empty)
    int slot_owner[N_FA][BASIN_COLD_SLOTS];

    // Pinned host staging buffers for fast block transfer (reused across layers)
    uint16_t* h_stage_k = nullptr; // 16 KiB (1 block FP16)
    uint16_t* h_stage_v = nullptr; // 16 KiB (1 block FP16)
    float*    h_q_tmp   = nullptr; // 16 KiB (16 Q heads * 256)

    BasinKVManager() {
        for (int l = 0; l < N_FA; ++l) {
            for (int s = 0; s < BASIN_COLD_SLOTS; ++s) slot_owner[l][s] = -1;
        }
    }

    void init_pinned(CudaDrv& cu) {
        if (!h_stage_k) cu.check(cu.cuMemHostAlloc((void**)&h_stage_k, BASIN_BLOCK_FP16_BYTES, CU_MEMHOSTALLOC_PORTABLE), "basin stage k");
        if (!h_stage_v) cu.check(cu.cuMemHostAlloc((void**)&h_stage_v, BASIN_BLOCK_FP16_BYTES, CU_MEMHOSTALLOC_PORTABLE), "basin stage v");
        if (!h_q_tmp)   cu.check(cu.cuMemHostAlloc((void**)&h_q_tmp,   4096 * sizeof(float),   CU_MEMHOSTALLOC_PORTABLE), "basin q tmp");
    }

    void destroy(CudaDrv& cu) {
        free_chunks();
        if (h_stage_k) { cu.cuMemFreeHost(h_stage_k); h_stage_k = nullptr; }
        if (h_stage_v) { cu.cuMemFreeHost(h_stage_v); h_stage_v = nullptr; }
        if (h_q_tmp)   { cu.cuMemFreeHost(h_q_tmp);   h_q_tmp   = nullptr; }
    }

    void free_chunks() {
        for (int l = 0; l < N_FA; ++l) {
            for (auto* p : chunks[l]) delete[] p;
            chunks[l].clear();
            for (int s = 0; s < BASIN_COLD_SLOTS; ++s) slot_owner[l][s] = -1;
        }
        n_cold = 0;
        initialized_2k = false;
    }

    void reset() {
        // Keep allocated chunks? No, free them so short chats stay at 0 MB extra RAM!
        free_chunks();
    }

    BasinColdBlock& get_block(int l, int cb) {
        int ci = cb / CHUNK_BLOCKS;
        int bi = cb % CHUNK_BLOCKS;
        while ((int)chunks[l].size() <= ci) {
            chunks[l].push_back(new BasinColdBlock[CHUNK_BLOCKS]);
        }
        return chunks[l][ci][bi];
    }

    static inline void quantize_block(const uint16_t* k_fp16, const uint16_t* v_fp16, BasinColdBlock& out) {
        std::memset(out.k_mean, 0, sizeof(out.k_mean));
        for (int t = 0; t < BASIN_BLOCK; ++t) {
            for (int h = 0; h < 2; ++h) {
                const uint16_t* kp = k_fp16 + t * BASIN_KV_ELEMS + h * 256;
                const uint16_t* vp = v_fp16 + t * BASIN_KV_ELEMS + h * 256;
                float kf[256], vf[256];
                float kamax = 0.0f, vamax = 0.0f;
                for (int d = 0; d < 256; ++d) {
                    float kv = fp16_to_fp32(kp[d]);
                    float vv = fp16_to_fp32(vp[d]);
                    kf[d] = kv; vf[d] = vv;
                    out.k_mean[h * 256 + d] += kv;
                    float ak = std::fabs(kv), av = std::fabs(vv);
                    if (ak > kamax) kamax = ak;
                    if (av > vamax) vamax = av;
                }
                float ks = kamax / 127.0f;
                float vs = vamax / 127.0f;
                float iks = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
                float ivs = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
                out.kscale[t][h] = ks;
                out.vscale[t][h] = vs;
                int8_t* kq = out.kq[t] + h * 256;
                int8_t* vq = out.vq[t] + h * 256;
                for (int d = 0; d < 256; ++d) {
                    int qk = (int)std::lrintf(kf[d] * iks);
                    int qv = (int)std::lrintf(vf[d] * ivs);
                    kq[d] = (int8_t)(qk > 127 ? 127 : (qk < -127 ? -127 : qk));
                    vq[d] = (int8_t)(qv > 127 ? 127 : (qv < -127 ? -127 : qv));
                }
            }
        }
        const float inv16 = 1.0f / (float)BASIN_BLOCK;
        for (int i = 0; i < BASIN_KV_ELEMS; ++i) out.k_mean[i] *= inv16;
    }

    static inline void dequantize_block(const BasinColdBlock& in, uint16_t* k_fp16, uint16_t* v_fp16) {
        for (int t = 0; t < BASIN_BLOCK; ++t) {
            for (int h = 0; h < 2; ++h) {
                float ks = in.kscale[t][h];
                float vs = in.vscale[t][h];
                const int8_t* kq = in.kq[t] + h * 256;
                const int8_t* vq = in.vq[t] + h * 256;
                uint16_t* kp = k_fp16 + t * BASIN_KV_ELEMS + h * 256;
                uint16_t* vp = v_fp16 + t * BASIN_KV_ELEMS + h * 256;
                for (int d = 0; d < 256; ++d) {
                    kp[d] = fp32_to_fp16((float)kq[d] * ks);
                    vp[d] = fp32_to_fp16((float)vq[d] * vs);
                }
            }
        }
    }

    // Called BEFORE forward_token(pos) when pos >= BASIN_W:
    // Ensures any VRAM block about to be overwritten in the recent ring is safely archived to host cold storage!
    void prepare_step(int pos, CudaDrv& cu, CUstream st, const CUdeviceptr* d_k_cache, const CUdeviceptr* d_v_cache) {
        if (pos < BASIN_W) return;

        if (!initialized_2k) {
            // One-time archive of VRAM blocks 4..95 (tokens 64..1535) when crossing 2048
            cu.cuStreamSynchronize(st);
            for (int l = 0; l < N_FA; ++l) {
                for (int s = 0; s < BASIN_COLD_SLOTS; ++s) {
                    size_t vram_off = (size_t)(BASIN_SINK_BLOCKS + s) * BASIN_BLOCK_FP16_BYTES;
                    cu.cuMemcpyDtoH_v2(h_stage_k, d_k_cache[l] + vram_off, BASIN_BLOCK_FP16_BYTES);
                    cu.cuMemcpyDtoH_v2(h_stage_v, d_v_cache[l] + vram_off, BASIN_BLOCK_FP16_BYTES);
                    quantize_block(h_stage_k, h_stage_v, get_block(l, s));
                    slot_owner[l][s] = s;
                }
            }
            n_cold = BASIN_COLD_SLOTS;
            initialized_2k = true;
        }

        // Every 16 tokens (start of a new recent-ring block), archive the 16-token block about to be overwritten!
        if ((pos & (BASIN_BLOCK - 1)) == 0) {
            int ring_tok = BASIN_RECENT_START + ((pos - BASIN_RECENT_START) & 511);
            size_t vram_off = (size_t)ring_tok * BASIN_KV_ELEMS * sizeof(uint16_t);
            cu.cuStreamSynchronize(st);
            int cb = n_cold;
            for (int l = 0; l < N_FA; ++l) {
                cu.cuMemcpyDtoH_v2(h_stage_k, d_k_cache[l] + vram_off, BASIN_BLOCK_FP16_BYTES);
                cu.cuMemcpyDtoH_v2(h_stage_v, d_v_cache[l] + vram_off, BASIN_BLOCK_FP16_BYTES);
                quantize_block(h_stage_k, h_stage_v, get_block(l, cb));
            }
            n_cold++;
        }
    }

    // Score all archived cold blocks for Full Attention layer `sub` using current post-RoPE `d_q`
    // and swap Top-92 into VRAM slots 4..95 (only transferring blocks not already resident!).
    void refresh_layer(int sub, CudaDrv& cu, CUstream st, CUdeviceptr d_q, CUdeviceptr d_k_cache, CUdeviceptr d_v_cache) {
        if (n_cold <= BASIN_COLD_SLOTS) return;

        // Read current Q (16 heads * 256 = 16 KiB) — already ready after ev_route!
        cu.cuMemcpyDtoH_v2(h_q_tmp, d_q, 4096 * sizeof(float));

        // Average 8 Q heads per KV head -> 2 representative query vectors (512 floats)
        float q_mean[BASIN_KV_ELEMS]{};
        for (int h = 0; h < 16; ++h) {
            int kvh = h >> 3;
            const float* qp = h_q_tmp + h * 256;
            float* dst = q_mean + kvh * 256;
            for (int d = 0; d < 256; ++d) dst[d] += qp[d];
        }
        for (int i = 0; i < BASIN_KV_ELEMS; ++i) q_mean[i] *= 0.125f;

        // Score all n_cold blocks via AVX2 dot product with block K centroids
        std::vector<std::pair<float, int>> scores(n_cold);
        for (int cb = 0; cb < n_cold; ++cb) {
            const float* km = get_block(sub, cb).k_mean;
            __m256 acc = _mm256_setzero_ps();
            for (int i = 0; i < BASIN_KV_ELEMS; i += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(q_mean + i), _mm256_loadu_ps(km + i), acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            scores[cb] = { _mm_cvtss_f32(s), cb };
        }

        std::nth_element(scores.begin(), scores.begin() + BASIN_COLD_SLOTS, scores.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });

        // Mark desired Top-92 blocks
        std::vector<uint8_t> want(n_cold, 0);
        for (int i = 0; i < BASIN_COLD_SLOTS; ++i) want[scores[i].second] = 1;

        // Keep already-resident wanted blocks in place; collect free slots & missing wanted blocks
        std::vector<uint8_t> resident(n_cold, 0);
        int free_slots[BASIN_COLD_SLOTS], n_free = 0;
        for (int s = 0; s < BASIN_COLD_SLOTS; ++s) {
            int owner = slot_owner[sub][s];
            if (owner >= 0 && owner < n_cold && want[owner]) {
                resident[owner] = 1;
            } else {
                free_slots[n_free++] = s;
            }
        }

        int fi = 0;
        for (int i = 0; i < BASIN_COLD_SLOTS && fi < n_free; ++i) {
            int cb = scores[i].second;
            if (resident[cb]) continue;
            int s = free_slots[fi++];
            dequantize_block(get_block(sub, cb), h_stage_k, h_stage_v);
            size_t vram_off = (size_t)(BASIN_SINK_BLOCKS + s) * BASIN_BLOCK_FP16_BYTES;
            cu.cuMemcpyHtoDAsync_v2(d_k_cache + vram_off, h_stage_k, BASIN_BLOCK_FP16_BYTES, st);
            cu.cuMemcpyHtoDAsync_v2(d_v_cache + vram_off, h_stage_v, BASIN_BLOCK_FP16_BYTES, st);
            cu.cuStreamSynchronize(st); // reuse staging buffer safely (only ~2-8 blocks/refresh!)
            slot_owner[sub][s] = cb;
        }
    }

    size_t host_bytes_used() const {
        size_t total_chunks = 0;
        for (int l = 0; l < N_FA; ++l) total_chunks += chunks[l].size();
        return total_chunks * CHUNK_BLOCKS * sizeof(BasinColdBlock);
    }
};
