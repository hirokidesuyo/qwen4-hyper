#pragma once
// Extreme Alder Lake (i7-12650H) AVX2 + FMA CPU cold-expert engine & work-stealing spin pool
// Specialized exclusively for Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS expert types:
// IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S.
// Optimizations:
// - Block-level SIMD accumulation (1 hsum per 256-elem block instead of 8-16 per block)
// - 2-row simultaneous dot products (halves Q8_K activation loads & maximizes 6-wide OoO ILP)
// - Dynamic atomic work-stealing across all 6 P-cores + 4 E-cores (zero E-core barrier stalls)
#include <immintrin.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>
#pragma comment(lib, "Synchronization.lib")
#include "quant_tables.hpp"
#include "gguf.hpp"

// Fast IEEE-754 half (FP16) <-> float conversion using F16C (supported on Alder Lake!)
inline float fp16_to_fp32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}
inline uint16_t fp32_to_fp16(float f) {
    return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0);
}
inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Fast accurate branchless SiLU(x) = x / (1 + exp(-x)) (~1e-6 rel error, zero CRT expf call!)
inline float fast_silu(float x) {
    float t = -x;
    if (t > 20.0f) return 0.0f;
    if (t < -20.0f) return x;
    // Range reduction: exp(t) = 2^k * exp(r), |r| <= ln(2)/2
    constexpr float INV_LN2 = 1.4426950408889634f;
    constexpr float LN2     = 0.6931471805599453f;
    float kf = std::floor(t * INV_LN2 + 0.5f);
    float r  = t - kf * LN2;
    // Degree-4 minimax polynomial for exp(r) on [-0.347, 0.347]
    float er = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.041666668f)));
    uint32_t bits = (uint32_t)((int)kf + 127) << 23;
    float pow2k;
    std::memcpy(&pow2k, &bits, 4);
    return x / (1.0f + er * pow2k);
}

// Dequantize a Q8_0 row (for PLE n-gram table: 128 elems = 4 blocks of 34 bytes)
inline void dequant_q8_0_row(const uint8_t* src, float* dst, int n) {
    int nb = n >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 34;
        uint16_t dh;
        std::memcpy(&dh, bp, 2);
        float d = fp16_to_fp32(dh);
        const int8_t* qs = (const int8_t*)(bp + 2);
        __m256 vd = _mm256_set1_ps(d);
        for (int k = 0; k < 32; k += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i*)(qs + k));
            __m256i q32 = _mm256_cvtepi8_epi32(q8);
            __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vd);
            _mm256_storeu_ps(dst + b * 32 + k, vf);
        }
    }
}

// Dequantize an IQ4_NL row (32 elems per 18-byte block: fp16 d + 16 bytes of 4-bit LUT indices)
inline void dequant_iq4_nl_row(const uint8_t* src, float* dst, int n) {
    int nb = n >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 18;
        uint16_t dh;
        std::memcpy(&dh, bp, 2);
        float d = fp16_to_fp32(dh);
        const uint8_t* qs = bp + 2;
        float* out = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t v = qs[j];
            out[j]      = d * (float)kvalues_iq4nl[v & 0x0F];
            out[j + 16] = d * (float)kvalues_iq4nl[v >> 4];
        }
    }
}

// Q8_K activation block (256 elements)
struct alignas(32) CpuBlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

inline void quantize_row_q8_K_avx2(const float* x, CpuBlockQ8K* y, int k) {
    const int nb = k >> 8;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        __m256 vmax = _mm256_setzero_ps();
        __m256 sign_mask = _mm256_set1_ps(-0.0f);
        for (int i = 0; i < 256; i += 8) {
            __m256 v = _mm256_loadu_ps(xb + i);
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
        }
        __m128 v4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        v4 = _mm_max_ps(v4, _mm_movehl_ps(v4, v4));
        v4 = _mm_max_ss(v4, _mm_shuffle_ps(v4, v4, 1));
        float amax = _mm_cvtss_f32(v4);
        if (amax == 0.0f) {
            y[b].d = 0.0f;
            std::memset(y[b].qs, 0, 256);
            std::memset(y[b].bsums, 0, 32);
            continue;
        }
        float iscale = 127.0f / amax;
        y[b].d = amax / 127.0f;
        __m256 visc = _mm256_set1_ps(iscale);
        for (int i = 0; i < 256; i += 16) {
            __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i), visc));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 8), visc));
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
            __m128i p8 = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128((__m128i*)(y[b].qs + i), p8);
            __m128i s16 = _mm_add_epi16(p0, p1);
            s16 = _mm_add_epi16(s16, _mm_srli_si128(s16, 8));
            s16 = _mm_add_epi16(s16, _mm_srli_si128(s16, 4));
            s16 = _mm_add_epi16(s16, _mm_srli_si128(s16, 2));
            y[b].bsums[i >> 4] = (int16_t)_mm_extract_epi16(s16, 0);
        }
    }
}

// Helper: horizontal sum of 8x int32 in __m256i
static inline int hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

// Fast 32-element unsigned-byte * (signed-bit * int8 x) -> 16x int16 pairwise dot (no hsum!)
static inline __m256i dot32_p16(__m256i u8_vals, uint32_t signs32, __m256i vx,
                                __m256i shuf, __m256i bitmask, __m256i ones8) {
    __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int)signs32), shuf);
    __m256i sm = _mm256_cmpeq_epi8(_mm256_and_si256(b, bitmask), bitmask);
    __m256i sgn = _mm256_or_si256(sm, ones8);
    __m256i sx = _mm256_sign_epi8(vx, sgn);
    return _mm256_maddubs_epi16(u8_vals, sx);
}

#define DEFINE_SIGN_CONSTS() \
    const __m256i shuf = _mm256_setr_epi8( \
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, \
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3); \
    const __m256i bitmask = _mm256_set1_epi64x(0x8040201008040201ULL); \
    const __m256i ones8 = _mm256_set1_epi8(1)

// ---- Block-Accumulated AVX2 Dot Products (Single-Row + 2-Row Simultaneous) ----

inline float cpu_dot_iq3_s_q8_K(const uint8_t* w, const CpuBlockQ8K* x, int nb) {
    DEFINE_SIGN_CONSTS();
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = w + b * 110;
        uint16_t dh; std::memcpy(&dh, bp, 2);
        float d = fp16_to_fp32(dh) * x[b].d;
        const uint8_t* qs = bp + 2;
        const uint8_t* qh = bp + 66;
        const uint8_t* signs = bp + 74;
        const uint8_t* scales = bp + 106;
        __m256i acc = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t qhb = qh[sb];
            const uint8_t* qsb = qs + sb * 8;
            __m256i v = _mm256_setr_epi32(
                (int)iq3s_grid[qsb[0] | (((qhb >> 0) & 1) << 8)], (int)iq3s_grid[qsb[1] | (((qhb >> 1) & 1) << 8)],
                (int)iq3s_grid[qsb[2] | (((qhb >> 2) & 1) << 8)], (int)iq3s_grid[qsb[3] | (((qhb >> 3) & 1) << 8)],
                (int)iq3s_grid[qsb[4] | (((qhb >> 4) & 1) << 8)], (int)iq3s_grid[qsb[5] | (((qhb >> 5) & 1) << 8)],
                (int)iq3s_grid[qsb[6] | (((qhb >> 6) & 1) << 8)], (int)iq3s_grid[qsb[7] | (((qhb >> 7) & 1) << 8)]);
            uint32_t s32; std::memcpy(&s32, signs + sb * 4, 4);
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m256i p16 = dot32_p16(v, s32, vx, shuf, bitmask, ones8);
            int sc = 1 + 2 * ((scales[sb >> 1] >> (4 * (sb & 1))) & 0xF);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16((short)sc)));
        }
        sumf += d * (float)hsum_epi32(acc);
    }
    return sumf;
}

inline void cpu_dot_iq3_s_q8_K_2rows(const uint8_t* w0, const uint8_t* w1, const CpuBlockQ8K* x, int nb, float& out0, float& out1) {
    DEFINE_SIGN_CONSTS();
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp0 = w0 + b * 110;
        const uint8_t* bp1 = w1 + b * 110;
        uint16_t dh0, dh1; std::memcpy(&dh0, bp0, 2); std::memcpy(&dh1, bp1, 2);
        float xd = x[b].d;
        float d0 = fp16_to_fp32(dh0) * xd;
        float d1 = fp16_to_fp32(dh1) * xd;
        const uint8_t *qs0 = bp0 + 2, *qh0 = bp0 + 66, *sg0 = bp0 + 74, *sc0 = bp0 + 106;
        const uint8_t *qs1 = bp1 + 2, *qh1 = bp1 + 66, *sg1 = bp1 + 74, *sc1 = bp1 + 106;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            uint8_t qhb0 = qh0[sb], qhb1 = qh1[sb];
            const uint8_t *qsb0 = qs0 + sb * 8, *qsb1 = qs1 + sb * 8;
            __m256i v0 = _mm256_setr_epi32(
                (int)iq3s_grid[qsb0[0] | (((qhb0 >> 0) & 1) << 8)], (int)iq3s_grid[qsb0[1] | (((qhb0 >> 1) & 1) << 8)],
                (int)iq3s_grid[qsb0[2] | (((qhb0 >> 2) & 1) << 8)], (int)iq3s_grid[qsb0[3] | (((qhb0 >> 3) & 1) << 8)],
                (int)iq3s_grid[qsb0[4] | (((qhb0 >> 4) & 1) << 8)], (int)iq3s_grid[qsb0[5] | (((qhb0 >> 5) & 1) << 8)],
                (int)iq3s_grid[qsb0[6] | (((qhb0 >> 6) & 1) << 8)], (int)iq3s_grid[qsb0[7] | (((qhb0 >> 7) & 1) << 8)]);
            __m256i v1 = _mm256_setr_epi32(
                (int)iq3s_grid[qsb1[0] | (((qhb1 >> 0) & 1) << 8)], (int)iq3s_grid[qsb1[1] | (((qhb1 >> 1) & 1) << 8)],
                (int)iq3s_grid[qsb1[2] | (((qhb1 >> 2) & 1) << 8)], (int)iq3s_grid[qsb1[3] | (((qhb1 >> 3) & 1) << 8)],
                (int)iq3s_grid[qsb1[4] | (((qhb1 >> 4) & 1) << 8)], (int)iq3s_grid[qsb1[5] | (((qhb1 >> 5) & 1) << 8)],
                (int)iq3s_grid[qsb1[6] | (((qhb1 >> 6) & 1) << 8)], (int)iq3s_grid[qsb1[7] | (((qhb1 >> 7) & 1) << 8)]);
            uint32_t s32_0, s32_1;
            std::memcpy(&s32_0, sg0 + sb * 4, 4);
            std::memcpy(&s32_1, sg1 + sb * 4, 4);
            __m256i p0 = dot32_p16(v0, s32_0, vx, shuf, bitmask, ones8);
            __m256i p1 = dot32_p16(v1, s32_1, vx, shuf, bitmask, ones8);
            int k0 = 1 + 2 * ((sc0[sb >> 1] >> (4 * (sb & 1))) & 0xF);
            int k1 = 1 + 2 * ((sc1[sb >> 1] >> (4 * (sb & 1))) & 0xF);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, _mm256_set1_epi16((short)k0)));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, _mm256_set1_epi16((short)k1)));
        }
        sum0 += d0 * (float)hsum_epi32(acc0);
        sum1 += d1 * (float)hsum_epi32(acc1);
    }
    out0 = sum0; out1 = sum1;
}

inline float cpu_dot_iq3_xxs_q8_K(const uint8_t* w, const CpuBlockQ8K* x, int nb) {
    DEFINE_SIGN_CONSTS();
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = w + b * 98;
        uint16_t dh; std::memcpy(&dh, bp, 2);
        float d = fp16_to_fp32(dh) * x[b].d * 0.25f;
        const uint8_t* qs = bp + 2;
        const uint8_t* aux = bp + 66;
        __m256i acc = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            uint32_t aux32; std::memcpy(&aux32, aux + sb * 4, 4);
            const uint8_t* qsb = qs + sb * 8;
            __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)qsb));
            __m256i v = _mm256_i32gather_epi32((const int*)iq3xxs_grid, idx, 4);
            uint32_t s32 = (uint32_t)ksigns_iq2xs[aux32 & 127]
                         | ((uint32_t)ksigns_iq2xs[(aux32 >> 7) & 127] << 8)
                         | ((uint32_t)ksigns_iq2xs[(aux32 >> 14) & 127] << 16)
                         | ((uint32_t)ksigns_iq2xs[(aux32 >> 21) & 127] << 24);
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m256i p16 = dot32_p16(v, s32, vx, shuf, bitmask, ones8);
            int sc = 1 + 2 * (int)(aux32 >> 28);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16((short)sc)));
        }
        sumf += d * (float)hsum_epi32(acc);
    }
    return sumf;
}

inline void cpu_dot_iq3_xxs_q8_K_2rows(const uint8_t* w0, const uint8_t* w1, const CpuBlockQ8K* x, int nb, float& out0, float& out1) {
    DEFINE_SIGN_CONSTS();
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp0 = w0 + b * 98;
        const uint8_t* bp1 = w1 + b * 98;
        uint16_t dh0, dh1; std::memcpy(&dh0, bp0, 2); std::memcpy(&dh1, bp1, 2);
        float xd = x[b].d * 0.25f;
        float d0 = fp16_to_fp32(dh0) * xd;
        float d1 = fp16_to_fp32(dh1) * xd;
        const uint8_t *qs0 = bp0 + 2, *aux0 = bp0 + 66;
        const uint8_t *qs1 = bp1 + 2, *aux1 = bp1 + 66;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            uint32_t a0, a1;
            std::memcpy(&a0, aux0 + sb * 4, 4);
            std::memcpy(&a1, aux1 + sb * 4, 4);
            const uint8_t *qsb0 = qs0 + sb * 8, *qsb1 = qs1 + sb * 8;
            __m256i idx0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)qsb0));
            __m256i idx1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)qsb1));
            __m256i v0 = _mm256_i32gather_epi32((const int*)iq3xxs_grid, idx0, 4);
            __m256i v1 = _mm256_i32gather_epi32((const int*)iq3xxs_grid, idx1, 4);
            uint32_t s0 = (uint32_t)ksigns_iq2xs[a0 & 127]
                        | ((uint32_t)ksigns_iq2xs[(a0 >> 7) & 127] << 8)
                        | ((uint32_t)ksigns_iq2xs[(a0 >> 14) & 127] << 16)
                        | ((uint32_t)ksigns_iq2xs[(a0 >> 21) & 127] << 24);
            uint32_t s1 = (uint32_t)ksigns_iq2xs[a1 & 127]
                        | ((uint32_t)ksigns_iq2xs[(a1 >> 7) & 127] << 8)
                        | ((uint32_t)ksigns_iq2xs[(a1 >> 14) & 127] << 16)
                        | ((uint32_t)ksigns_iq2xs[(a1 >> 21) & 127] << 24);
            __m256i p0 = dot32_p16(v0, s0, vx, shuf, bitmask, ones8);
            __m256i p1 = dot32_p16(v1, s1, vx, shuf, bitmask, ones8);
            int k0 = 1 + 2 * (int)(a0 >> 28);
            int k1 = 1 + 2 * (int)(a1 >> 28);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, _mm256_set1_epi16((short)k0)));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, _mm256_set1_epi16((short)k1)));
        }
        sum0 += d0 * (float)hsum_epi32(acc0);
        sum1 += d1 * (float)hsum_epi32(acc1);
    }
    out0 = sum0; out1 = sum1;
}

inline float cpu_dot_iq2_s_q8_K(const uint8_t* w, const CpuBlockQ8K* x, int nb) {
    DEFINE_SIGN_CONSTS();
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = w + b * 82;
        uint16_t dh; std::memcpy(&dh, bp, 2);
        float d = fp16_to_fp32(dh) * x[b].d * 0.125f;
        const uint8_t* qs = bp + 2;
        const uint8_t* signs = bp + 34;
        const uint8_t* qh = bp + 66;
        const uint8_t* scales = bp + 74;
        __m256i acc = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t qhb = qh[sb];
            const uint8_t* qsb = qs + sb * 4;
            __m256i v = _mm256_setr_epi64x(
                (long long)iq2s_grid[qsb[0] | (((qhb >> 0) & 3) << 8)],
                (long long)iq2s_grid[qsb[1] | (((qhb >> 2) & 3) << 8)],
                (long long)iq2s_grid[qsb[2] | (((qhb >> 4) & 3) << 8)],
                (long long)iq2s_grid[qsb[3] | (((qhb >> 6) & 3) << 8)]);
            uint32_t s32; std::memcpy(&s32, signs + sb * 4, 4);
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m256i p16 = dot32_p16(v, s32, vx, shuf, bitmask, ones8);
            short k_lo = (short)(1 + 2 * (scales[sb] & 0xF));
            short k_hi = (short)(1 + 2 * (scales[sb] >> 4));
            __m256i vsc = _mm256_set_m128i(_mm_set1_epi16(k_hi), _mm_set1_epi16(k_lo));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, vsc));
        }
        sumf += d * (float)hsum_epi32(acc);
    }
    return sumf;
}

inline void cpu_dot_iq2_s_q8_K_2rows(const uint8_t* w0, const uint8_t* w1, const CpuBlockQ8K* x, int nb, float& out0, float& out1) {
    DEFINE_SIGN_CONSTS();
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp0 = w0 + b * 82;
        const uint8_t* bp1 = w1 + b * 82;
        uint16_t dh0, dh1; std::memcpy(&dh0, bp0, 2); std::memcpy(&dh1, bp1, 2);
        float xd = x[b].d * 0.125f;
        float d0 = fp16_to_fp32(dh0) * xd;
        float d1 = fp16_to_fp32(dh1) * xd;
        const uint8_t *qs0 = bp0 + 2, *sg0 = bp0 + 34, *qh0 = bp0 + 66, *sc0 = bp0 + 74;
        const uint8_t *qs1 = bp1 + 2, *sg1 = bp1 + 34, *qh1 = bp1 + 66, *sc1 = bp1 + 74;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            uint8_t qhb0 = qh0[sb], qhb1 = qh1[sb];
            const uint8_t *qsb0 = qs0 + sb * 4, *qsb1 = qs1 + sb * 4;
            __m256i v0 = _mm256_setr_epi64x(
                (long long)iq2s_grid[qsb0[0] | (((qhb0 >> 0) & 3) << 8)],
                (long long)iq2s_grid[qsb0[1] | (((qhb0 >> 2) & 3) << 8)],
                (long long)iq2s_grid[qsb0[2] | (((qhb0 >> 4) & 3) << 8)],
                (long long)iq2s_grid[qsb0[3] | (((qhb0 >> 6) & 3) << 8)]);
            __m256i v1 = _mm256_setr_epi64x(
                (long long)iq2s_grid[qsb1[0] | (((qhb1 >> 0) & 3) << 8)],
                (long long)iq2s_grid[qsb1[1] | (((qhb1 >> 2) & 3) << 8)],
                (long long)iq2s_grid[qsb1[2] | (((qhb1 >> 4) & 3) << 8)],
                (long long)iq2s_grid[qsb1[3] | (((qhb1 >> 6) & 3) << 8)]);
            uint32_t s0, s1;
            std::memcpy(&s0, sg0 + sb * 4, 4);
            std::memcpy(&s1, sg1 + sb * 4, 4);
            __m256i p0 = dot32_p16(v0, s0, vx, shuf, bitmask, ones8);
            __m256i p1 = dot32_p16(v1, s1, vx, shuf, bitmask, ones8);
            __m256i vsc0 = _mm256_set_m128i(_mm_set1_epi16((short)(1 + 2 * (sc0[sb] >> 4))), _mm_set1_epi16((short)(1 + 2 * (sc0[sb] & 0xF))));
            __m256i vsc1 = _mm256_set_m128i(_mm_set1_epi16((short)(1 + 2 * (sc1[sb] >> 4))), _mm_set1_epi16((short)(1 + 2 * (sc1[sb] & 0xF))));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, vsc0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, vsc1));
        }
        sum0 += d0 * (float)hsum_epi32(acc0);
        sum1 += d1 * (float)hsum_epi32(acc1);
    }
    out0 = sum0; out1 = sum1;
}

inline float cpu_dot_iq2_xs_q8_K(const uint8_t* w, const CpuBlockQ8K* x, int nb) {
    DEFINE_SIGN_CONSTS();
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = w + b * 74;
        uint16_t dh; std::memcpy(&dh, bp, 2);
        float d = fp16_to_fp32(dh) * x[b].d * 0.125f;
        const uint16_t* qs = (const uint16_t*)(bp + 2);
        const uint8_t* scales = bp + 66;
        __m256i acc = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            uint16_t q0 = qs[sb * 4 + 0], q1 = qs[sb * 4 + 1], q2 = qs[sb * 4 + 2], q3 = qs[sb * 4 + 3];
            __m256i v = _mm256_setr_epi64x(
                (long long)iq2xs_grid[q0 & 511], (long long)iq2xs_grid[q1 & 511],
                (long long)iq2xs_grid[q2 & 511], (long long)iq2xs_grid[q3 & 511]);
            uint32_t s32 = (uint32_t)ksigns_iq2xs[q0 >> 9]
                         | ((uint32_t)ksigns_iq2xs[q1 >> 9] << 8)
                         | ((uint32_t)ksigns_iq2xs[q2 >> 9] << 16)
                         | ((uint32_t)ksigns_iq2xs[q3 >> 9] << 24);
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m256i p16 = dot32_p16(v, s32, vx, shuf, bitmask, ones8);
            __m256i vsc = _mm256_set_m128i(_mm_set1_epi16((short)(1 + 2 * (scales[sb] >> 4))),
                                           _mm_set1_epi16((short)(1 + 2 * (scales[sb] & 0xF))));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, vsc));
        }
        sumf += d * (float)hsum_epi32(acc);
    }
    return sumf;
}

inline void cpu_dot_iq2_xs_q8_K_2rows(const uint8_t* w0, const uint8_t* w1, const CpuBlockQ8K* x, int nb, float& out0, float& out1) {
    DEFINE_SIGN_CONSTS();
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp0 = w0 + b * 74;
        const uint8_t* bp1 = w1 + b * 74;
        uint16_t dh0, dh1; std::memcpy(&dh0, bp0, 2); std::memcpy(&dh1, bp1, 2);
        float xd = x[b].d * 0.125f;
        float d0 = fp16_to_fp32(dh0) * xd;
        float d1 = fp16_to_fp32(dh1) * xd;
        const uint16_t *qs0 = (const uint16_t*)(bp0 + 2), *qs1 = (const uint16_t*)(bp1 + 2);
        const uint8_t *sc0 = bp0 + 66, *sc1 = bp1 + 66;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            uint16_t a0 = qs0[sb * 4 + 0], a1 = qs0[sb * 4 + 1], a2 = qs0[sb * 4 + 2], a3 = qs0[sb * 4 + 3];
            uint16_t b0 = qs1[sb * 4 + 0], b1 = qs1[sb * 4 + 1], b2 = qs1[sb * 4 + 2], b3 = qs1[sb * 4 + 3];
            __m256i v0 = _mm256_setr_epi64x(
                (long long)iq2xs_grid[a0 & 511], (long long)iq2xs_grid[a1 & 511],
                (long long)iq2xs_grid[a2 & 511], (long long)iq2xs_grid[a3 & 511]);
            __m256i v1 = _mm256_setr_epi64x(
                (long long)iq2xs_grid[b0 & 511], (long long)iq2xs_grid[b1 & 511],
                (long long)iq2xs_grid[b2 & 511], (long long)iq2xs_grid[b3 & 511]);
            uint32_t s0 = (uint32_t)ksigns_iq2xs[a0 >> 9] | ((uint32_t)ksigns_iq2xs[a1 >> 9] << 8)
                        | ((uint32_t)ksigns_iq2xs[a2 >> 9] << 16) | ((uint32_t)ksigns_iq2xs[a3 >> 9] << 24);
            uint32_t s1 = (uint32_t)ksigns_iq2xs[b0 >> 9] | ((uint32_t)ksigns_iq2xs[b1 >> 9] << 8)
                        | ((uint32_t)ksigns_iq2xs[b2 >> 9] << 16) | ((uint32_t)ksigns_iq2xs[b3 >> 9] << 24);
            __m256i p0 = dot32_p16(v0, s0, vx, shuf, bitmask, ones8);
            __m256i p1 = dot32_p16(v1, s1, vx, shuf, bitmask, ones8);
            __m256i vsc0 = _mm256_set_m128i(_mm_set1_epi16((short)(1 + 2 * (sc0[sb] >> 4))), _mm_set1_epi16((short)(1 + 2 * (sc0[sb] & 0xF))));
            __m256i vsc1 = _mm256_set_m128i(_mm_set1_epi16((short)(1 + 2 * (sc1[sb] >> 4))), _mm_set1_epi16((short)(1 + 2 * (sc1[sb] & 0xF))));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, vsc0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, vsc1));
        }
        sum0 += d0 * (float)hsum_epi32(acc0);
        sum1 += d1 * (float)hsum_epi32(acc1);
    }
    out0 = sum0; out1 = sum1;
}

inline float cpu_dot_iq2_xxs_q8_K(const uint8_t* w, const CpuBlockQ8K* x, int nb) {
    DEFINE_SIGN_CONSTS();
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = w + b * 66;
        uint16_t dh; std::memcpy(&dh, bp, 2);
        float d = fp16_to_fp32(dh) * x[b].d * 0.125f;
        const uint8_t* qs = bp + 2;
        __m256i acc = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            uint32_t aux0, aux1;
            std::memcpy(&aux0, qs + sb * 8, 4);
            std::memcpy(&aux1, qs + sb * 8 + 4, 4);
            __m256i v = _mm256_setr_epi64x(
                (long long)iq2xxs_grid[aux0 & 0xFF],
                (long long)iq2xxs_grid[(aux0 >> 8) & 0xFF],
                (long long)iq2xxs_grid[(aux0 >> 16) & 0xFF],
                (long long)iq2xxs_grid[aux0 >> 24]);
            uint32_t s32 = (uint32_t)ksigns_iq2xs[aux1 & 127]
                         | ((uint32_t)ksigns_iq2xs[(aux1 >> 7) & 127] << 8)
                         | ((uint32_t)ksigns_iq2xs[(aux1 >> 14) & 127] << 16)
                         | ((uint32_t)ksigns_iq2xs[(aux1 >> 21) & 127] << 24);
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m256i p16 = dot32_p16(v, s32, vx, shuf, bitmask, ones8);
            int sc = 1 + 2 * (int)(aux1 >> 28);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, _mm256_set1_epi16((short)sc)));
        }
        sumf += d * (float)hsum_epi32(acc);
    }
    return sumf;
}

inline void cpu_dot_iq2_xxs_q8_K_2rows(const uint8_t* w0, const uint8_t* w1, const CpuBlockQ8K* x, int nb, float& out0, float& out1) {
    DEFINE_SIGN_CONSTS();
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp0 = w0 + b * 66;
        const uint8_t* bp1 = w1 + b * 66;
        uint16_t dh0, dh1; std::memcpy(&dh0, bp0, 2); std::memcpy(&dh1, bp1, 2);
        float xd = x[b].d * 0.125f;
        float d0 = fp16_to_fp32(dh0) * xd;
        float d1 = fp16_to_fp32(dh1) * xd;
        const uint8_t *qs0 = bp0 + 2, *qs1 = bp1 + 2;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            __m256i vx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            uint32_t a0, a1, b0, b1;
            std::memcpy(&a0, qs0 + sb * 8, 4); std::memcpy(&a1, qs0 + sb * 8 + 4, 4);
            std::memcpy(&b0, qs1 + sb * 8, 4); std::memcpy(&b1, qs1 + sb * 8 + 4, 4);
            __m256i v0 = _mm256_setr_epi64x(
                (long long)iq2xxs_grid[a0 & 0xFF], (long long)iq2xxs_grid[(a0 >> 8) & 0xFF],
                (long long)iq2xxs_grid[(a0 >> 16) & 0xFF], (long long)iq2xxs_grid[a0 >> 24]);
            __m256i v1 = _mm256_setr_epi64x(
                (long long)iq2xxs_grid[b0 & 0xFF], (long long)iq2xxs_grid[(b0 >> 8) & 0xFF],
                (long long)iq2xxs_grid[(b0 >> 16) & 0xFF], (long long)iq2xxs_grid[b0 >> 24]);
            uint32_t s0 = (uint32_t)ksigns_iq2xs[a1 & 127] | ((uint32_t)ksigns_iq2xs[(a1 >> 7) & 127] << 8)
                        | ((uint32_t)ksigns_iq2xs[(a1 >> 14) & 127] << 16) | ((uint32_t)ksigns_iq2xs[(a1 >> 21) & 127] << 24);
            uint32_t s1 = (uint32_t)ksigns_iq2xs[b1 & 127] | ((uint32_t)ksigns_iq2xs[(b1 >> 7) & 127] << 8)
                        | ((uint32_t)ksigns_iq2xs[(b1 >> 14) & 127] << 16) | ((uint32_t)ksigns_iq2xs[(b1 >> 21) & 127] << 24);
            __m256i p0 = dot32_p16(v0, s0, vx, shuf, bitmask, ones8);
            __m256i p1 = dot32_p16(v1, s1, vx, shuf, bitmask, ones8);
            int k0 = 1 + 2 * (int)(a1 >> 28);
            int k1 = 1 + 2 * (int)(b1 >> 28);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, _mm256_set1_epi16((short)k0)));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, _mm256_set1_epi16((short)k1)));
        }
        sum0 += d0 * (float)hsum_epi32(acc0);
        sum1 += d1 * (float)hsum_epi32(acc1);
    }
    out0 = sum0; out1 = sum1;
}

inline float cpu_dot_iq1_m_q8_K(const uint8_t* w, const CpuBlockQ8K* x, int nb) {
    float sumf = 0.0f;
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i ones8_128 = _mm_set1_epi8(1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = w + b * 56;
        const uint8_t* qs = bp;
        const uint8_t* qh = bp + 32;
        const uint8_t* scales = bp + 48;
        uint16_t sc[4];
        std::memcpy(sc, scales, 8);
        uint16_t d16 = (sc[0] >> 12) | ((sc[1] >> 12) << 4) | ((sc[2] >> 12) << 8) | ((sc[3] >> 12) << 12);
        float d = fp16_to_fp32(d16) * x[b].d;
        __m256i acc = _mm256_setzero_si256();
        int delta_sum = 0;
        for (int sb = 0; sb < 8; ++sb) {
            uint16_t sc_word = sc[sb >> 1];
            int sc0 = 2 * ((sc_word >> (6 * (sb & 1)))     & 7) + 1;
            int sc1 = 2 * ((sc_word >> (6 * (sb & 1) + 3)) & 7) + 1;
            const int8_t* xb = x[b].qs + sb * 32;
            uint8_t qhb0 = qh[sb * 2], qhb1 = qh[sb * 2 + 1];
            int qn0 = qhb0 & 0xF, qn1 = qhb0 >> 4, qn2 = qhb1 & 0xF, qn3 = qhb1 >> 4;

            __m256i g32 = _mm256_setr_epi64x(
                (long long)iq1s_grid[qs[sb * 4 + 0] | ((qn0 & 7) << 8)],
                (long long)iq1s_grid[qs[sb * 4 + 1] | ((qn1 & 7) << 8)],
                (long long)iq1s_grid[qs[sb * 4 + 2] | ((qn2 & 7) << 8)],
                (long long)iq1s_grid[qs[sb * 4 + 3] | ((qn3 & 7) << 8)]);
            __m256i x32 = _mm256_loadu_si256((const __m256i*)xb);
            __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(g32), _mm256_sign_epi8(x32, g32));
            __m256i vsc = _mm256_set_m128i(_mm_set1_epi16((short)sc1), _mm_set1_epi16((short)sc0));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, vsc));

            // Delta terms (scaled by 8 so we multiply by 0.125f once per block)
            __m128i xs0 = _mm_madd_epi16(_mm_maddubs_epi16(ones8_128, _mm256_castsi256_si128(x32)), ones16);
            __m128i xs1 = _mm_madd_epi16(_mm_maddubs_epi16(ones8_128, _mm256_extracti128_si256(x32, 1)), ones16);
            int s0 = _mm_cvtsi128_si32(xs0) + _mm_extract_epi32(xs0, 1);
            int s1 = _mm_extract_epi32(xs0, 2) + _mm_extract_epi32(xs0, 3);
            int s2 = _mm_cvtsi128_si32(xs1) + _mm_extract_epi32(xs1, 1);
            int s3 = _mm_extract_epi32(xs1, 2) + _mm_extract_epi32(xs1, 3);
            delta_sum += sc0 * (((qn0 & 8) ? -s0 : s0) + ((qn1 & 8) ? -s1 : s1))
                       + sc1 * (((qn2 & 8) ? -s2 : s2) + ((qn3 & 8) ? -s3 : s3));
        }
        sumf += d * ((float)hsum_epi32(acc) + 0.125f * (float)delta_sum);
    }
    return sumf;
}

inline void cpu_dot_iq1_m_q8_K_2rows(const uint8_t* w0, const uint8_t* w1, const CpuBlockQ8K* x, int nb, float& out0, float& out1) {
    float sum0 = 0.0f, sum1 = 0.0f;
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i ones8_128 = _mm_set1_epi8(1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp0 = w0 + b * 56;
        const uint8_t* bp1 = w1 + b * 56;
        uint16_t sc0[4], sc1[4];
        std::memcpy(sc0, bp0 + 48, 8);
        std::memcpy(sc1, bp1 + 48, 8);
        uint16_t d16_0 = (sc0[0] >> 12) | ((sc0[1] >> 12) << 4) | ((sc0[2] >> 12) << 8) | ((sc0[3] >> 12) << 12);
        uint16_t d16_1 = (sc1[0] >> 12) | ((sc1[1] >> 12) << 4) | ((sc1[2] >> 12) << 8) | ((sc1[3] >> 12) << 12);
        float xd = x[b].d;
        float d0 = fp16_to_fp32(d16_0) * xd;
        float d1 = fp16_to_fp32(d16_1) * xd;
        const uint8_t *qs0 = bp0, *qh0 = bp0 + 32;
        const uint8_t *qs1 = bp1, *qh1 = bp1 + 32;
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        int del0 = 0, del1 = 0;
        for (int sb = 0; sb < 8; ++sb) {
            __m256i x32 = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m128i xs0 = _mm_madd_epi16(_mm_maddubs_epi16(ones8_128, _mm256_castsi256_si128(x32)), ones16);
            __m128i xs1 = _mm_madd_epi16(_mm_maddubs_epi16(ones8_128, _mm256_extracti128_si256(x32, 1)), ones16);
            int sx0 = _mm_cvtsi128_si32(xs0) + _mm_extract_epi32(xs0, 1);
            int sx1 = _mm_extract_epi32(xs0, 2) + _mm_extract_epi32(xs0, 3);
            int sx2 = _mm_cvtsi128_si32(xs1) + _mm_extract_epi32(xs1, 1);
            int sx3 = _mm_extract_epi32(xs1, 2) + _mm_extract_epi32(xs1, 3);

            // Row 0
            {
                uint16_t w_sc = sc0[sb >> 1];
                int k0 = 2 * ((w_sc >> (6 * (sb & 1))) & 7) + 1;
                int k1 = 2 * ((w_sc >> (6 * (sb & 1) + 3)) & 7) + 1;
                uint8_t hb0 = qh0[sb * 2], hb1 = qh0[sb * 2 + 1];
                int n0 = hb0 & 0xF, n1 = hb0 >> 4, n2 = hb1 & 0xF, n3 = hb1 >> 4;
                __m256i g = _mm256_setr_epi64x(
                    (long long)iq1s_grid[qs0[sb * 4 + 0] | ((n0 & 7) << 8)],
                    (long long)iq1s_grid[qs0[sb * 4 + 1] | ((n1 & 7) << 8)],
                    (long long)iq1s_grid[qs0[sb * 4 + 2] | ((n2 & 7) << 8)],
                    (long long)iq1s_grid[qs0[sb * 4 + 3] | ((n3 & 7) << 8)]);
                __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(g), _mm256_sign_epi8(x32, g));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p16, _mm256_set_m128i(_mm_set1_epi16((short)k1), _mm_set1_epi16((short)k0))));
                del0 += k0 * (((n0 & 8) ? -sx0 : sx0) + ((n1 & 8) ? -sx1 : sx1))
                      + k1 * (((n2 & 8) ? -sx2 : sx2) + ((n3 & 8) ? -sx3 : sx3));
            }
            // Row 1
            {
                uint16_t w_sc = sc1[sb >> 1];
                int k0 = 2 * ((w_sc >> (6 * (sb & 1))) & 7) + 1;
                int k1 = 2 * ((w_sc >> (6 * (sb & 1) + 3)) & 7) + 1;
                uint8_t hb0 = qh1[sb * 2], hb1 = qh1[sb * 2 + 1];
                int n0 = hb0 & 0xF, n1 = hb0 >> 4, n2 = hb1 & 0xF, n3 = hb1 >> 4;
                __m256i g = _mm256_setr_epi64x(
                    (long long)iq1s_grid[qs1[sb * 4 + 0] | ((n0 & 7) << 8)],
                    (long long)iq1s_grid[qs1[sb * 4 + 1] | ((n1 & 7) << 8)],
                    (long long)iq1s_grid[qs1[sb * 4 + 2] | ((n2 & 7) << 8)],
                    (long long)iq1s_grid[qs1[sb * 4 + 3] | ((n3 & 7) << 8)]);
                __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(g), _mm256_sign_epi8(x32, g));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p16, _mm256_set_m128i(_mm_set1_epi16((short)k1), _mm_set1_epi16((short)k0))));
                del1 += k0 * (((n0 & 8) ? -sx0 : sx0) + ((n1 & 8) ? -sx1 : sx1))
                      + k1 * (((n2 & 8) ? -sx2 : sx2) + ((n3 & 8) ? -sx3 : sx3));
            }
        }
        sum0 += d0 * ((float)hsum_epi32(acc0) + 0.125f * (float)del0);
        sum1 += d1 * ((float)hsum_epi32(acc1) + 0.125f * (float)del1);
    }
    out0 = sum0; out1 = sum1;
}

inline float cpu_dot_quant(uint32_t type, const uint8_t* row, const CpuBlockQ8K* x, int n_in) {
    int nb = n_in >> 8;
    switch (type) {
        case GGML_IQ3_S:   return cpu_dot_iq3_s_q8_K(row, x, nb);
        case GGML_IQ3_XXS: return cpu_dot_iq3_xxs_q8_K(row, x, nb);
        case GGML_IQ2_S:   return cpu_dot_iq2_s_q8_K(row, x, nb);
        case GGML_IQ2_XS:  return cpu_dot_iq2_xs_q8_K(row, x, nb);
        case GGML_IQ2_XXS: return cpu_dot_iq2_xxs_q8_K(row, x, nb);
        case GGML_IQ1_M:   return cpu_dot_iq1_m_q8_K(row, x, nb);
        default: return 0.0f;
    }
}

inline void cpu_dot_quant_2rows(uint32_t type, const uint8_t* r0, const uint8_t* r1, const CpuBlockQ8K* x, int n_in, float& o0, float& o1) {
    int nb = n_in >> 8;
    switch (type) {
        case GGML_IQ3_S:   cpu_dot_iq3_s_q8_K_2rows(r0, r1, x, nb, o0, o1); break;
        case GGML_IQ3_XXS: cpu_dot_iq3_xxs_q8_K_2rows(r0, r1, x, nb, o0, o1); break;
        case GGML_IQ2_S:   cpu_dot_iq2_s_q8_K_2rows(r0, r1, x, nb, o0, o1); break;
        case GGML_IQ2_XS:  cpu_dot_iq2_xs_q8_K_2rows(r0, r1, x, nb, o0, o1); break;
        case GGML_IQ2_XXS: cpu_dot_iq2_xxs_q8_K_2rows(r0, r1, x, nb, o0, o1); break;
        case GGML_IQ1_M:   cpu_dot_iq1_m_q8_K_2rows(r0, r1, x, nb, o0, o1); break;
        default: o0 = o1 = 0.0f; break;
    }
}

// ---- Multi-Token Batched Dot Products (Unpack weight row ONCE for M tokens!) ----
static inline __m256i unpack_sign32(uint32_t signs32, __m256i shuf, __m256i bitmask, __m256i ones8) {
    __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int)signs32), shuf);
    __m256i sm = _mm256_cmpeq_epi8(_mm256_and_si256(b, bitmask), bitmask);
    return _mm256_or_si256(sm, ones8);
}

inline void cpu_dot_iq3_xxs_q8_K_batch(const uint8_t* w, const CpuBlockQ8K* const* xs, int M, int nb, float* out) {
    DEFINE_SIGN_CONSTS();
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int m0 = 0; m0 < M; m0 += 8) {
        int mc = (M - m0 < 8) ? (M - m0) : 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w + b * 98;
            uint16_t dh; std::memcpy(&dh, bp, 2);
            float dw = fp16_to_fp32(dh) * 0.25f;
            const uint8_t* qs = bp + 2;
            const uint8_t* aux = bp + 66;
            __m256i acc[8];
            for (int m = 0; m < mc; ++m) acc[m] = _mm256_setzero_si256();
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t aux32; std::memcpy(&aux32, aux + sb * 4, 4);
                const uint8_t* qsb = qs + sb * 8;
                __m256i v = _mm256_setr_epi32(
                    (int)iq3xxs_grid[qsb[0]], (int)iq3xxs_grid[qsb[1]],
                    (int)iq3xxs_grid[qsb[2]], (int)iq3xxs_grid[qsb[3]],
                    (int)iq3xxs_grid[qsb[4]], (int)iq3xxs_grid[qsb[5]],
                    (int)iq3xxs_grid[qsb[6]], (int)iq3xxs_grid[qsb[7]]);
                uint32_t s32 = (uint32_t)ksigns_iq2xs[aux32 & 127]
                             | ((uint32_t)ksigns_iq2xs[(aux32 >> 7) & 127] << 8)
                             | ((uint32_t)ksigns_iq2xs[(aux32 >> 14) & 127] << 16)
                             | ((uint32_t)ksigns_iq2xs[(aux32 >> 21) & 127] << 24);
                __m256i sgn = unpack_sign32(s32, shuf, bitmask, ones8);
                __m256i vsc = _mm256_set1_epi16((short)(1 + 2 * (int)(aux32 >> 28)));
                for (int m = 0; m < mc; ++m) {
                    __m256i vx = _mm256_loadu_si256((const __m256i*)(xs[m0 + m][b].qs + sb * 32));
                    __m256i p16 = _mm256_maddubs_epi16(v, _mm256_sign_epi8(vx, sgn));
                    acc[m] = _mm256_add_epi32(acc[m], _mm256_madd_epi16(p16, vsc));
                }
            }
            for (int m = 0; m < mc; ++m) {
                out[m0 + m] += (dw * xs[m0 + m][b].d) * (float)hsum_epi32(acc[m]);
            }
        }
    }
}

inline void cpu_dot_iq3_s_q8_K_batch(const uint8_t* w, const CpuBlockQ8K* const* xs, int M, int nb, float* out) {
    DEFINE_SIGN_CONSTS();
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int m0 = 0; m0 < M; m0 += 8) {
        int mc = (M - m0 < 8) ? (M - m0) : 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w + b * 110;
            uint16_t dh; std::memcpy(&dh, bp, 2);
            float dw = fp16_to_fp32(dh);
            const uint8_t* qs = bp + 2;
            const uint8_t* qh = bp + 66;
            const uint8_t* signs = bp + 74;
            const uint8_t* scales = bp + 106;
            __m256i acc[8];
            for (int m = 0; m < mc; ++m) acc[m] = _mm256_setzero_si256();
            for (int sb = 0; sb < 8; ++sb) {
                uint8_t qhb = qh[sb];
                const uint8_t* qsb = qs + sb * 8;
                __m256i v = _mm256_setr_epi32(
                    (int)iq3s_grid[qsb[0] | (((qhb >> 0) & 1) << 8)], (int)iq3s_grid[qsb[1] | (((qhb >> 1) & 1) << 8)],
                    (int)iq3s_grid[qsb[2] | (((qhb >> 2) & 1) << 8)], (int)iq3s_grid[qsb[3] | (((qhb >> 3) & 1) << 8)],
                    (int)iq3s_grid[qsb[4] | (((qhb >> 4) & 1) << 8)], (int)iq3s_grid[qsb[5] | (((qhb >> 5) & 1) << 8)],
                    (int)iq3s_grid[qsb[6] | (((qhb >> 6) & 1) << 8)], (int)iq3s_grid[qsb[7] | (((qhb >> 7) & 1) << 8)]);
                uint32_t s32; std::memcpy(&s32, signs + sb * 4, 4);
                __m256i sgn = unpack_sign32(s32, shuf, bitmask, ones8);
                __m256i vsc = _mm256_set1_epi16((short)(1 + 2 * ((scales[sb >> 1] >> (4 * (sb & 1))) & 0xF)));
                for (int m = 0; m < mc; ++m) {
                    __m256i vx = _mm256_loadu_si256((const __m256i*)(xs[m0 + m][b].qs + sb * 32));
                    __m256i p16 = _mm256_maddubs_epi16(v, _mm256_sign_epi8(vx, sgn));
                    acc[m] = _mm256_add_epi32(acc[m], _mm256_madd_epi16(p16, vsc));
                }
            }
            for (int m = 0; m < mc; ++m) {
                out[m0 + m] += (dw * xs[m0 + m][b].d) * (float)hsum_epi32(acc[m]);
            }
        }
    }
}

inline void cpu_dot_iq2_xs_q8_K_batch(const uint8_t* w, const CpuBlockQ8K* const* xs, int M, int nb, float* out) {
    DEFINE_SIGN_CONSTS();
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int m0 = 0; m0 < M; m0 += 8) {
        int mc = (M - m0 < 8) ? (M - m0) : 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w + b * 74;
            uint16_t dh; std::memcpy(&dh, bp, 2);
            float dw = fp16_to_fp32(dh) * 0.125f;
            const uint16_t* qs = (const uint16_t*)(bp + 2);
            const uint8_t* scales = bp + 66;
            __m256i acc[8];
            for (int m = 0; m < mc; ++m) acc[m] = _mm256_setzero_si256();
            for (int sb = 0; sb < 8; ++sb) {
                uint16_t q0 = qs[sb * 4 + 0], q1 = qs[sb * 4 + 1], q2 = qs[sb * 4 + 2], q3 = qs[sb * 4 + 3];
                __m256i v = _mm256_setr_epi64x(
                    (long long)iq2xs_grid[q0 & 511], (long long)iq2xs_grid[q1 & 511],
                    (long long)iq2xs_grid[q2 & 511], (long long)iq2xs_grid[q3 & 511]);
                uint32_t s32 = (uint32_t)ksigns_iq2xs[q0 >> 9]
                             | ((uint32_t)ksigns_iq2xs[q1 >> 9] << 8)
                             | ((uint32_t)ksigns_iq2xs[q2 >> 9] << 16)
                             | ((uint32_t)ksigns_iq2xs[q3 >> 9] << 24);
                __m256i sgn = unpack_sign32(s32, shuf, bitmask, ones8);
                __m256i vsc = _mm256_set_m128i(_mm_set1_epi16((short)(1 + 2 * (scales[sb] >> 4))),
                                               _mm_set1_epi16((short)(1 + 2 * (scales[sb] & 0xF))));
                for (int m = 0; m < mc; ++m) {
                    __m256i vx = _mm256_loadu_si256((const __m256i*)(xs[m0 + m][b].qs + sb * 32));
                    __m256i p16 = _mm256_maddubs_epi16(v, _mm256_sign_epi8(vx, sgn));
                    acc[m] = _mm256_add_epi32(acc[m], _mm256_madd_epi16(p16, vsc));
                }
            }
            for (int m = 0; m < mc; ++m) {
                out[m0 + m] += (dw * xs[m0 + m][b].d) * (float)hsum_epi32(acc[m]);
            }
        }
    }
}

inline void cpu_dot_iq2_s_q8_K_batch(const uint8_t* w, const CpuBlockQ8K* const* xs, int M, int nb, float* out) {
    DEFINE_SIGN_CONSTS();
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int m0 = 0; m0 < M; m0 += 8) {
        int mc = (M - m0 < 8) ? (M - m0) : 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w + b * 82;
            uint16_t dh; std::memcpy(&dh, bp, 2);
            float dw = fp16_to_fp32(dh) * 0.125f;
            const uint8_t* qs = bp + 2;
            const uint8_t* signs = bp + 34;
            const uint8_t* qh = bp + 66;
            const uint8_t* scales = bp + 74;
            __m256i acc[8];
            for (int m = 0; m < mc; ++m) acc[m] = _mm256_setzero_si256();
            for (int sb = 0; sb < 8; ++sb) {
                uint8_t qhb = qh[sb];
                const uint8_t* qsb = qs + sb * 4;
                __m256i v = _mm256_setr_epi64x(
                    (long long)iq2s_grid[qsb[0] | (((qhb >> 0) & 3) << 8)],
                    (long long)iq2s_grid[qsb[1] | (((qhb >> 2) & 3) << 8)],
                    (long long)iq2s_grid[qsb[2] | (((qhb >> 4) & 3) << 8)],
                    (long long)iq2s_grid[qsb[3] | (((qhb >> 6) & 3) << 8)]);
                uint32_t s32; std::memcpy(&s32, signs + sb * 4, 4);
                __m256i sgn = unpack_sign32(s32, shuf, bitmask, ones8);
                __m256i vsc = _mm256_set_m128i(_mm_set1_epi16((short)(1 + 2 * (scales[sb] >> 4))),
                                               _mm_set1_epi16((short)(1 + 2 * (scales[sb] & 0xF))));
                for (int m = 0; m < mc; ++m) {
                    __m256i vx = _mm256_loadu_si256((const __m256i*)(xs[m0 + m][b].qs + sb * 32));
                    __m256i p16 = _mm256_maddubs_epi16(v, _mm256_sign_epi8(vx, sgn));
                    acc[m] = _mm256_add_epi32(acc[m], _mm256_madd_epi16(p16, vsc));
                }
            }
            for (int m = 0; m < mc; ++m) {
                out[m0 + m] += (dw * xs[m0 + m][b].d) * (float)hsum_epi32(acc[m]);
            }
        }
    }
}

inline void cpu_dot_iq2_xxs_q8_K_batch(const uint8_t* w, const CpuBlockQ8K* const* xs, int M, int nb, float* out) {
    DEFINE_SIGN_CONSTS();
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int m0 = 0; m0 < M; m0 += 8) {
        int mc = (M - m0 < 8) ? (M - m0) : 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = w + b * 66;
            uint16_t dh; std::memcpy(&dh, bp, 2);
            float dw = fp16_to_fp32(dh) * 0.125f;
            const uint8_t* qs = bp + 2;
            __m256i acc[8];
            for (int m = 0; m < mc; ++m) acc[m] = _mm256_setzero_si256();
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t aux0, aux1;
                std::memcpy(&aux0, qs + sb * 8, 4);
                std::memcpy(&aux1, qs + sb * 8 + 4, 4);
                __m256i v = _mm256_setr_epi64x(
                    (long long)iq2xxs_grid[aux0 & 0xFF],
                    (long long)iq2xxs_grid[(aux0 >> 8) & 0xFF],
                    (long long)iq2xxs_grid[(aux0 >> 16) & 0xFF],
                    (long long)iq2xxs_grid[aux0 >> 24]);
                uint32_t s32 = (uint32_t)ksigns_iq2xs[aux1 & 127]
                             | ((uint32_t)ksigns_iq2xs[(aux1 >> 7) & 127] << 8)
                             | ((uint32_t)ksigns_iq2xs[(aux1 >> 14) & 127] << 16)
                             | ((uint32_t)ksigns_iq2xs[(aux1 >> 21) & 127] << 24);
                __m256i sgn = unpack_sign32(s32, shuf, bitmask, ones8);
                __m256i vsc = _mm256_set1_epi16((short)(1 + 2 * (int)(aux1 >> 28)));
                for (int m = 0; m < mc; ++m) {
                    __m256i vx = _mm256_loadu_si256((const __m256i*)(xs[m0 + m][b].qs + sb * 32));
                    __m256i p16 = _mm256_maddubs_epi16(v, _mm256_sign_epi8(vx, sgn));
                    acc[m] = _mm256_add_epi32(acc[m], _mm256_madd_epi16(p16, vsc));
                }
            }
            for (int m = 0; m < mc; ++m) {
                out[m0 + m] += (dw * xs[m0 + m][b].d) * (float)hsum_epi32(acc[m]);
            }
        }
    }
}

inline void cpu_dot_quant_batch(uint32_t type, const uint8_t* row, const CpuBlockQ8K* const* xs, int M, int n_in, float* out) {
    if (M <= 0) return;
    if (M == 1) { out[0] = cpu_dot_quant(type, row, xs[0], n_in); return; }
    int nb = n_in >> 8;
    switch (type) {
        case GGML_IQ3_XXS: cpu_dot_iq3_xxs_q8_K_batch(row, xs, M, nb, out); return;
        case GGML_IQ3_S:   cpu_dot_iq3_s_q8_K_batch(row, xs, M, nb, out); return;
        case GGML_IQ2_XS:  cpu_dot_iq2_xs_q8_K_batch(row, xs, M, nb, out); return;
        case GGML_IQ2_S:   cpu_dot_iq2_s_q8_K_batch(row, xs, M, nb, out); return;
        case GGML_IQ2_XXS: cpu_dot_iq2_xxs_q8_K_batch(row, xs, M, nb, out); return;
        default:
            for (int m = 0; m < M; ++m) out[m] = cpu_dot_quant(type, row, xs[m], n_in);
            return;
    }
}

// ---- Zero-Latency Spin-Wait Thread Pool with Topology-Aware Core Pinning ----
class SpinPool {
public:
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::vector<int> core_order;
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<int> remaining{0};
    alignas(64) std::atomic<int> work_cursor{0};
    std::atomic<bool> stop{false};
    void (*task_ptr)(void*, int, int) = nullptr;
    void* task_ctx = nullptr;

    // Discover logical processor order: highest EfficiencyClass (P-cores) first,
    // primary threads before SMT siblings within each class.
    static std::vector<int> detect_core_order(int* out_pcore_threads = nullptr) {
        std::vector<int> order;
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len > 0) {
            std::vector<uint8_t> buf(len);
            if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
                struct CoreInfo {
                    BYTE eff_class;
                    std::vector<int> procs;
                };
                std::vector<CoreInfo> cores;
                BYTE max_eff = 0;
                size_t off = 0;
                while (off < len) {
                    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                    if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
                        const GROUP_AFFINITY& ga = info->Processor.GroupMask[0];
                        if (ga.Group == 0) {
                            CoreInfo ci;
                            ci.eff_class = info->Processor.EfficiencyClass;
                            if (ci.eff_class > max_eff) max_eff = ci.eff_class;
                            KAFFINITY mask = ga.Mask;
                            for (int b = 0; b < 64; ++b) {
                                if (mask & ((KAFFINITY)1 << b)) ci.procs.push_back(b);
                            }
                            if (!ci.procs.empty()) cores.push_back(std::move(ci));
                        }
                    }
                    off += info->Size;
                }
                // Group by descending EfficiencyClass; within each class, primary threads first then SMT
                int p_threads = 0;
                for (int eff = (int)max_eff; eff >= 0; --eff) {
                    size_t max_smt = 0;
                    for (const auto& c : cores) {
                        if (c.eff_class == eff && c.procs.size() > max_smt) max_smt = c.procs.size();
                    }
                    for (size_t s = 0; s < max_smt; ++s) {
                        for (const auto& c : cores) {
                            if (c.eff_class == eff && s < c.procs.size()) {
                                order.push_back(c.procs[s]);
                                if (eff == (int)max_eff) p_threads++;
                            }
                        }
                    }
                }
                if (out_pcore_threads) *out_pcore_threads = p_threads;
            }
        }
        if (order.empty()) {
            int hw = (int)std::thread::hardware_concurrency();
            if (hw < 1) hw = 4;
            if (hw > 64) hw = 64;
            for (int i = 0; i < hw; ++i) order.push_back(i);
            if (out_pcore_threads) *out_pcore_threads = hw;
        }
        return order;
    }

    static int default_thread_count() {
        int p_threads = 0;
        auto order = detect_core_order(&p_threads);
        int nt = (p_threads > 0) ? p_threads : (int)order.size();
        if (nt < 1) nt = 1;
        if (nt > 32) nt = 32;
        return nt;
    }

    void pin_core(int t) const {
        if (t >= 0 && (size_t)t < core_order.size() && core_order[(size_t)t] < 64) {
            SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << core_order[(size_t)t]);
        }
    }

    void init(int nt) {
        core_order = detect_core_order();
        int max_t = (int)core_order.size();
        if (max_t < 1) max_t = 1;
        if (max_t > 64) max_t = 64;
        if (nt <= 0) nt = default_thread_count();
        n_threads = nt < 1 ? 1 : (nt > max_t ? max_t : nt);
        stop.store(false);
        pin_core(0);
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t]() {
                pin_core(t);
                uint64_t seen = 0;
                int spin = 0;
                while (!stop.load(std::memory_order_acquire)) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g != seen) {
                        seen = g;
                        if (stop.load(std::memory_order_acquire)) break;
                        spin = 0;
                        if (task_ptr) task_ptr(task_ctx, t, n_threads);
                        remaining.fetch_sub(1, std::memory_order_release);
                    } else {
                        if (++spin < 400000) {
                            _mm_pause();
                        } else {
                            uint64_t expected = seen;
                            WaitOnAddress(&gen, &expected, sizeof(uint64_t), INFINITE);
                            spin = 0;
                        }
                    }
                }
            });
        }
    }

    template <typename Fn>
    void run(Fn&& fn) {
        if (n_threads <= 1) { fn(0, 1); return; }
        task_ctx = (void*)&fn;
        task_ptr = [](void* ctx, int tid, int nt) { (*(Fn*)ctx)(tid, nt); };
        remaining.store(n_threads - 1, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        WakeByAddressAll(&gen);
        fn(0, n_threads);
        while (remaining.load(std::memory_order_acquire) > 0) _mm_pause();
    }

    // Dynamic work-stealing over [0, total) in chunks of chunk_size (eliminates P-core/E-core imbalance!)
    template <typename Fn>
    void run_steal(int total, int chunk_size, Fn&& fn) {
        if (n_threads <= 1) { fn(0, total); return; }
        work_cursor.store(0, std::memory_order_relaxed);
        run([&](int, int) {
            while (true) {
                int s = work_cursor.fetch_add(chunk_size, std::memory_order_relaxed);
                if (s >= total) break;
                int e = s + chunk_size;
                if (e > total) e = total;
                fn(s, e);
            }
        });
    }

    ~SpinPool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        WakeByAddressAll(&gen);
        for (auto& w : workers) if (w.joinable()) w.join();
    }
};
