// Qwen4-Hyper CUDA kernels for Qwen4-35B-A3B (Turing sm_75 through Blackwell PTX)
#include <cuda_fp16.h>
#include <stdint.h>
#include "quant_tables.hpp"

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

// ---- Block layouts (GGML exact) ----
struct block_q8_1 {
    half2 ds;
    int8_t qs[32];
};
struct block_q8_0 {
    half d;
    int8_t qs[32];
};
struct block_q4_K {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct block_q5_K {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct block_iq4_xs {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct block_iq3_s {
    half d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
struct block_iq3_xxs {
    half d;
    uint8_t qs[96];
};
struct block_iq2_s {
    half d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t scales[8];
};
struct block_iq2_xs {
    half d;
    uint16_t qs[32];
    uint8_t scales[8];
};
struct block_iq2_xxs {
    half d;
    uint16_t qs[32];
};
struct block_iq1_m {
    uint8_t qs[32];
    uint8_t qh[16];
    uint8_t scales[8];
};

// ---- Device helpers ----
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) { s = warp_sum(s); if (lane == 0) smem[0] = s; }
    __syncthreads();
    float r = smem[0];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float block_sum_128(float v, float* smem) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float r = smem[0] + smem[1] + smem[2] + smem[3];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void q8_1_put_warp(block_q8_1* dst, int elem_idx, float xi) {
    float amax = warp_max(fabsf(xi));
    float sum  = warp_sum(xi);
    float d = amax * (1.0f / 127.0f);
    int8_t q = (d > 1e-30f) ? (int8_t)__float2int_rn(fminf(fmaxf(xi / d, -127.0f), 127.0f)) : 0;
    dst[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) {
        float dc = fminf(d, 65500.0f);
        float sc = fminf(fmaxf(sum, -65500.0f), 65500.0f);
        dst[elem_idx >> 5].ds = __floats2half2_rn(dc, sc);
    }
}

__device__ __forceinline__ int load_i32_u2(const void* p) {
    const uint16_t* u = (const uint16_t*)p;
    return (int)((uint32_t)u[0] | ((uint32_t)u[1] << 16));
}

// ---- Activation Q8_1 Quantization ----
extern "C" __global__ void quantize_q8_1_k(const float* __restrict__ x, block_q8_1* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q8_1_put_warp(y, i, x[i]);
}

// ---- Dot product device functions (1 warp per row, lane = 0..31) ----

__device__ __forceinline__ float dot_q8_0_q8_1(const block_q8_0* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    // 4 lanes per block_q8_0 (8 elems/lane) -> 32 lanes cover 8 blocks (256 elems) with 100% warp utilization!
    float acc = 0.0f;
    const int blk_off = lane >> 2;
    const int k_off = (lane & 3) * 8;
    for (int b = blk_off; b < nb; b += 8) {
        const block_q8_0* wb = w + b;
        const block_q8_1* xb = x + b;
        int w0 = load_i32_u2(wb->qs + k_off);
        int w1 = load_i32_u2(wb->qs + k_off + 4);
        int x0 = *(const int*)(xb->qs + k_off);
        int x1 = *(const int*)(xb->qs + k_off + 4);
        int sumi = __dp4a(w0, x0, 0);
        sumi     = __dp4a(w1, x1, sumi);
        acc = fmaf(__half2float(wb->d) * __low2float(xb->ds), (float)sumi, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_q6_k_q8_1(const block_q6_K* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    // 1 block = 256 elems = 8 q8_1 blocks; 4 lanes per q8_1 block -> 32 lanes cover 1 super-block!
    float acc = 0.0f;
    const int ip = lane >> 4;          // 0 or 1 (which 128-elem half)
    const int il = (lane >> 2) & 3;    // 0..3 (which 32-elem sub-quarter)
    const int is = lane & 3;           // 0..3 (4 chunks of 8 within 32)
    const int shift_l = (il >= 2) ? 4 : 0;
    const int shift_h = il * 2;
    const int sc_idx = ip * 8 + il * 2 + (is >> 1);
    const int ql_off = ip * 64 + (il & 1) * 32 + is * 8;
    const int qh_off = ip * 32 + is * 8;
    for (int b = 0; b < nb; ++b) {
        const block_q6_K* wb = w + b;
        const float d = __half2float(wb->d);
        const float sc = (float)wb->scales[sc_idx];
        const block_q8_1* xb = x + b * 8 + ip * 4 + il;
        uint32_t ql0 = (uint32_t)load_i32_u2(wb->ql + ql_off);
        uint32_t ql1 = (uint32_t)load_i32_u2(wb->ql + ql_off + 4);
        uint32_t qh0 = (uint32_t)load_i32_u2(wb->qh + qh_off);
        uint32_t qh1 = (uint32_t)load_i32_u2(wb->qh + qh_off + 4);
        int w0 = (int)(((ql0 >> shift_l) & 0x0F0F0F0Fu) | (((qh0 >> shift_h) & 0x03030303u) << 4));
        int w1 = (int)(((ql1 >> shift_l) & 0x0F0F0F0Fu) | (((qh1 >> shift_h) & 0x03030303u) << 4));
        int x0 = *(const int*)(xb->qs + is * 8);
        int x1 = *(const int*)(xb->qs + is * 8 + 4);
        int sumi = __dp4a(w0, x0, 0);
        sumi     = __dp4a(w1, x1, sumi);
        int sumx = __dp4a(0x01010101, x0, 0);
        sumx     = __dp4a(0x01010101, x1, sumx);
        acc = fmaf(d * sc * __low2float(xb->ds), (float)(sumi - 32 * sumx), acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_q4_k_q8_1(const block_q4_K* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    // 32 lanes cover 1 super-block (256 elems = 8 sub-blocks of 32): 4 lanes per sub-block of 32 (8 elems/lane)
    float acc = 0.0f;
    const int sb = lane >> 2;  // 0..7
    const int k8 = lane & 3;   // 0..3 -> 8 elems
    const int shift = (sb & 1) ? 4 : 0;
    const int q_off = (sb >> 1) * 32 + k8 * 8;
    for (int b = 0; b < nb; ++b) {
        const block_q4_K* wb = w + b;
        float d = __low2float(wb->dm);
        float dmin = __high2float(wb->dm);
        uint8_t sc, m;
        if (sb < 4) {
            sc = wb->scales[sb] & 63;
            m  = wb->scales[sb + 4] & 63;
        } else {
            sc = (wb->scales[sb + 4] & 0xF) | ((wb->scales[sb - 4] >> 6) << 4);
            m  = (wb->scales[sb + 4] >> 4)  | ((wb->scales[sb]     >> 6) << 4);
        }
        const block_q8_1* xb = x + b * 8 + sb;
        uint32_t q0 = *(const uint32_t*)(wb->qs + q_off);
        uint32_t q1 = *(const uint32_t*)(wb->qs + q_off + 4);
        int w0 = (int)((q0 >> shift) & 0x0F0F0F0Fu);
        int w1 = (int)((q1 >> shift) & 0x0F0F0F0Fu);
        int x0 = *(const int*)(xb->qs + k8 * 8);
        int x1 = *(const int*)(xb->qs + k8 * 8 + 4);
        int sumi = __dp4a(w0, x0, 0);
        sumi     = __dp4a(w1, x1, sumi);
        float contrib = d * (float)sc * __low2float(xb->ds) * (float)sumi;
        if (k8 == 0) contrib -= dmin * (float)m * __high2float(xb->ds);
        acc += contrib;
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_q5_k_q8_1(const block_q5_K* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    float acc = 0.0f;
    const int sb = lane >> 2;  // 0..7
    const int k8 = lane & 3;   // 0..3
    const uint8_t hm = (uint8_t)(1u << sb);
    for (int b = 0; b < nb; ++b) {
        const block_q5_K* wb = w + b;
        float d = __low2float(wb->dm);
        float dmin = __high2float(wb->dm);
        uint8_t sc, m;
        if (sb < 4) {
            sc = wb->scales[sb] & 63;
            m  = wb->scales[sb + 4] & 63;
        } else {
            sc = (wb->scales[sb + 4] & 0xF) | ((wb->scales[sb - 4] >> 6) << 4);
            m  = (wb->scales[sb + 4] >> 4)  | ((wb->scales[sb]     >> 6) << 4);
        }
        const uint8_t* q = wb->qs + (sb >> 1) * 32 + k8 * 8;
        const uint8_t* qh = wb->qh + k8 * 8;
        const int shift = (sb & 1) ? 4 : 0;
        const block_q8_1* xb = x + b * 8 + sb;
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int j = k * 4;
            int8_t qv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int lo = (q[j + r] >> shift) & 0xF;
                int hi = (qh[j + r] & hm) ? 16 : 0;
                qv[r] = (int8_t)(lo | hi);
            }
            int wi = *(const int*)qv;
            int xi = *(const int*)(xb->qs + k8 * 8 + j);
            sumi = __dp4a(wi, xi, sumi);
        }
        float contrib = d * (float)sc * __low2float(xb->ds) * (float)sumi;
        if (k8 == 0) contrib -= dmin * (float)m * __high2float(xb->ds);
        acc += contrib;
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq4_xs_q8_1(const block_iq4_xs* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    float acc = 0.0f;
    const int sb = lane >> 2;  // 0..7 (32-elem sub-block)
    const int k8 = lane & 3;   // 0..3 (8 elems: 0..7, 8..15, 16..23, 24..31)
    // In IQ4_XS, each 32-elem sub-block packs 16 bytes: low nibbles = elems 0..15, high nibbles = elems 16..31
    const int is_hi = k8 >> 1;      // 0 for 0..15, 1 for 16..31
    const int byte_off = (k8 & 1) * 8;
    for (int b = 0; b < nb; ++b) {
        const block_iq4_xs* wb = w + b;
        float d = __half2float(wb->d);
        int ls = ((wb->scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) | (((wb->scales_h >> (2 * sb)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* qs = wb->qs + sb * 16 + byte_off;
        const block_q8_1* xb = x + b * 8 + sb;
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int j = k * 4;
            int8_t qv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int idx = is_hi ? (qs[j + r] >> 4) : (qs[j + r] & 0xF);
                qv[r] = kvalues_iq4nl[idx];
            }
            int wi = *(const int*)qv;
            int xi = *(const int*)(xb->qs + k8 * 8 + j);
            sumi = __dp4a(wi, xi, sumi);
        }
        acc = fmaf(dl * __low2float(xb->ds), (float)sumi, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ int apply_sign4(uint32_t u4, uint32_t s4) {
    // 4-bit sign -> 4-byte 0x00/0xFF mask (zero memory, zero branches, exact for all 0..15 & v==0!)
    uint32_t mask = (((s4 & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
    uint32_t neg  = __vsub4(0u, u4);
    return (int)((u4 & ~mask) | (neg & mask));
}

__device__ __forceinline__ float dot_iq3_s_q8_1(const block_iq3_s* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    // 1 super-block = 256 elems = 8 sub-blocks of 32 = 32 groups of 8 (each lane handles 1 group of 8!)
    float acc = 0.0f;
    const int sb = lane >> 2;   // 0..7
    const int g  = lane & 3;    // 0..3 (group of 8 within 32)
    for (int b = 0; b < nb; ++b) {
        const block_iq3_s* wb = w + b;
        float d = __half2float(wb->d);
        int sc = (wb->scales[sb >> 1] >> (4 * (sb & 1))) & 0xF;
        float dl = d * (float)(1 + 2 * sc);
        const uint8_t qh = wb->qh[sb];
        const uint8_t* qs = wb->qs + sb * 8 + g * 2;
        const uint8_t sign = wb->signs[sb * 4 + g];
        uint32_t g0 = __ldg(&iq3s_grid[qs[0] | (((qh >> (2 * g))     & 1) << 8)]);
        uint32_t g1 = __ldg(&iq3s_grid[qs[1] | (((qh >> (2 * g + 1)) & 1) << 8)]);
        const block_q8_1* xb = x + b * 8 + sb;
        int sumi = __dp4a(apply_sign4(g0, sign),      *(const int*)(xb->qs + g * 8), 0);
        sumi     = __dp4a(apply_sign4(g1, sign >> 4), *(const int*)(xb->qs + g * 8 + 4), sumi);
        acc = fmaf(dl * __low2float(xb->ds), (float)sumi, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq3_xxs_q8_1(const block_iq3_xxs* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    // 1 super-block = 256 elems = 8 sub-blocks of 32 = 32 groups of 8
    float acc = 0.0f;
    const int sb = lane >> 2;
    const int g  = lane & 3;
    for (int b = 0; b < nb; ++b) {
        const block_iq3_xxs* wb = w + b;
        float d = __half2float(wb->d);
        uint32_t aux32 = (uint32_t)load_i32_u2(wb->qs + 64 + sb * 4);
        float dl = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint8_t sign = __ldg(&ksigns_iq2xs[(aux32 >> (7 * g)) & 127]);
        const uint8_t* qs = wb->qs + sb * 8 + g * 2;
        uint32_t g0 = __ldg(&iq3xxs_grid[qs[0]]);
        uint32_t g1 = __ldg(&iq3xxs_grid[qs[1]]);
        const block_q8_1* xb = x + b * 8 + sb;
        int sumi = __dp4a(apply_sign4(g0, sign),      *(const int*)(xb->qs + g * 8), 0);
        sumi     = __dp4a(apply_sign4(g1, sign >> 4), *(const int*)(xb->qs + g * 8 + 4), sumi);
        acc = fmaf(dl * __low2float(xb->ds), (float)sumi, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq2_s_q8_1(const block_iq2_s* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    float acc = 0.0f;
    const int sb = lane >> 2;
    const int g  = lane & 3;
    for (int b = 0; b < nb; ++b) {
        const block_iq2_s* wb = w + b;
        float d = __half2float(wb->d);
        int sc_raw = (g < 2) ? (wb->scales[sb] & 0xF) : (wb->scales[sb] >> 4);
        float dl = d * (0.5f + (float)sc_raw) * 0.25f;
        int idx = (int)wb->qs[sb * 4 + g] | (((wb->qh[sb] >> (2 * g)) & 3) << 8);
        uint64_t grid = __ldg(&iq2s_grid[idx]);
        uint8_t sign = wb->qs[32 + sb * 4 + g];
        const block_q8_1* xb = x + b * 8 + sb;
        int sumi = __dp4a(apply_sign4((uint32_t)grid, sign),         *(const int*)(xb->qs + g * 8), 0);
        sumi     = __dp4a(apply_sign4((uint32_t)(grid >> 32), sign >> 4), *(const int*)(xb->qs + g * 8 + 4), sumi);
        acc = fmaf(dl * __low2float(xb->ds), (float)sumi, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq2_xs_q8_1(const block_iq2_xs* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    float acc = 0.0f;
    const int sb = lane >> 2;
    const int g  = lane & 3;
    for (int b = 0; b < nb; ++b) {
        const block_iq2_xs* wb = w + b;
        float d = __half2float(wb->d);
        int sc_raw = (g < 2) ? (wb->scales[sb] & 0xF) : (wb->scales[sb] >> 4);
        float dl = d * (0.5f + (float)sc_raw) * 0.25f;
        uint16_t q16 = wb->qs[sb * 4 + g];
        uint64_t grid = __ldg(&iq2xs_grid[q16 & 511]);
        uint8_t sign = __ldg(&ksigns_iq2xs[q16 >> 9]);
        const block_q8_1* xb = x + b * 8 + sb;
        int sumi = __dp4a(apply_sign4((uint32_t)grid, sign),         *(const int*)(xb->qs + g * 8), 0);
        sumi     = __dp4a(apply_sign4((uint32_t)(grid >> 32), sign >> 4), *(const int*)(xb->qs + g * 8 + 4), sumi);
        acc = fmaf(dl * __low2float(xb->ds), (float)sumi, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq2_xxs_q8_1(const block_iq2_xxs* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    float acc = 0.0f;
    const int sb = lane >> 2;
    const int g  = lane & 3;
    for (int b = 0; b < nb; ++b) {
        const block_iq2_xxs* wb = w + b;
        float d = __half2float(wb->d);
        uint32_t aux0 = (uint32_t)load_i32_u2(wb->qs + sb * 4);
        uint32_t aux1 = (uint32_t)load_i32_u2(wb->qs + sb * 4 + 2);
        float dl = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        uint8_t q8 = (uint8_t)((aux0 >> (8 * g)) & 0xFF);
        uint64_t grid = __ldg(&iq2xxs_grid[q8]);
        uint8_t sign = __ldg(&ksigns_iq2xs[(aux1 >> (7 * g)) & 127]);
        const block_q8_1* xb = x + b * 8 + sb;
        int sumi = __dp4a(apply_sign4((uint32_t)grid, sign),         *(const int*)(xb->qs + g * 8), 0);
        sumi     = __dp4a(apply_sign4((uint32_t)(grid >> 32), sign >> 4), *(const int*)(xb->qs + g * 8 + 4), sumi);
        acc = fmaf(dl * __low2float(xb->ds), (float)sumi, acc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq1_m_q8_1(const block_iq1_m* __restrict__ w, const block_q8_1* __restrict__ x, int nb, int lane) {
    // 1 super-block = 256 elems = 8 sub-blocks of 32 = 32 groups of 8
    float acc = 0.0f;
    const int sb = lane >> 2;
    const int g  = lane & 3;
    const int half_sb = g >> 1; // 0 for first 16, 1 for second 16
    for (int b = 0; b < nb; ++b) {
        const block_iq1_m* wb = w + b;
        uint16_t sc0 = (uint16_t)wb->scales[0] | ((uint16_t)wb->scales[1] << 8);
        uint16_t sc1 = (uint16_t)wb->scales[2] | ((uint16_t)wb->scales[3] << 8);
        uint16_t sc2 = (uint16_t)wb->scales[4] | ((uint16_t)wb->scales[5] << 8);
        uint16_t sc3 = (uint16_t)wb->scales[6] | ((uint16_t)wb->scales[7] << 8);
        uint16_t d16 = (sc0 >> 12) | ((sc1 >> 12) << 4) | ((sc2 >> 12) << 8) | ((sc3 >> 12) << 12);
        half dh; *(uint16_t*)&dh = d16;
        float d = __half2float(dh);
        uint16_t sc_word = (sb < 2) ? sc0 : ((sb < 4) ? sc1 : ((sb < 6) ? sc2 : sc3));
        int sc_idx = (sb & 1) * 2 + half_sb;
        int sc_val = (sc_word >> (3 * sc_idx)) & 7;
        float dl = d * (float)(2 * sc_val + 1);

        int idx_g = sb * 4 + g;
        uint8_t qh_byte = wb->qh[idx_g >> 1];
        int qh_nib = (idx_g & 1) ? (qh_byte >> 4) : (qh_byte & 0xF);
        int grid_idx = (int)wb->qs[idx_g] | ((qh_nib & 7) << 8);
        float delta = (qh_nib & 8) ? -0.125f : 0.125f;
        uint64_t grid = __ldg(&iq1s_grid[grid_idx]);
        const block_q8_1* xb = x + b * 8 + sb;
        int sumi = __dp4a((int)(grid & 0xFFFFFFFFull), *(const int*)(xb->qs + g * 8), 0);
        sumi     = __dp4a((int)(grid >> 32),           *(const int*)(xb->qs + g * 8 + 4), sumi);
        // sum of x for delta term (8 elements)
        int sumx = 0;
        sumx = __dp4a(0x01010101, *(const int*)(xb->qs + g * 8), sumx);
        sumx = __dp4a(0x01010101, *(const int*)(xb->qs + g * 8 + 4), sumx);
        acc = fmaf(dl * __low2float(xb->ds), (float)sumi + delta * (float)sumx, acc);
    }
    return warp_sum(acc);
}

// Generic dispatcher for quantized GEMV (4 warps per block = 4 output rows per block)
__device__ __forceinline__ float dot_quant_row(int type, const uint8_t* row_ptr, const block_q8_1* xq, int n_in, int lane) {
    switch (type) {
        case 8:  return dot_q8_0_q8_1((const block_q8_0*)row_ptr, xq, n_in >> 5, lane);
        case 12: return dot_q4_k_q8_1((const block_q4_K*)row_ptr, xq, n_in >> 8, lane);
        case 13: return dot_q5_k_q8_1((const block_q5_K*)row_ptr, xq, n_in >> 8, lane);
        case 14: return dot_q6_k_q8_1((const block_q6_K*)row_ptr, xq, n_in >> 8, lane);
        case 16: return dot_iq2_xxs_q8_1((const block_iq2_xxs*)row_ptr, xq, n_in >> 8, lane);
        case 17: return dot_iq2_xs_q8_1((const block_iq2_xs*)row_ptr, xq, n_in >> 8, lane);
        case 18: return dot_iq3_xxs_q8_1((const block_iq3_xxs*)row_ptr, xq, n_in >> 8, lane);
        case 21: return dot_iq3_s_q8_1((const block_iq3_s*)row_ptr, xq, n_in >> 8, lane);
        case 22: return dot_iq2_s_q8_1((const block_iq2_s*)row_ptr, xq, n_in >> 8, lane);
        case 23: return dot_iq4_xs_q8_1((const block_iq4_xs*)row_ptr, xq, n_in >> 8, lane);
        case 29: return dot_iq1_m_q8_1((const block_iq1_m*)row_ptr, xq, n_in >> 8, lane);
        default: return 0.0f;
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemv_quant_k(int type, const uint8_t* __restrict__ w, size_t row_bytes,
             const block_q8_1* __restrict__ xq, float* __restrict__ y,
             int n_in, int n_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    float v = dot_quant_row(type, w + (size_t)r * row_bytes, xq, n_in, lane);
    if (lane == 0) y[r] = v;
}

extern "C" __global__ void __launch_bounds__(128)
gemv_bf16_k(const uint16_t* __restrict__ w, const float* __restrict__ x,
            float* __restrict__ y, int n_in, int n_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    const uint16_t* wr = w + (size_t)r * n_in;
    float acc = 0.0f;
    if ((n_in & 7) == 0) {
        for (int i = lane * 8; i < n_in; i += 256) {
            uint4 w8 = *(const uint4*)(wr + i);
            float4 x0 = *(const float4*)(x + i);
            float4 x1 = *(const float4*)(x + i + 4);
            acc = fmaf(bf16_to_f32((uint16_t)(w8.x & 0xFFFFu)), x0.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w8.x >> 16)),     x0.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w8.y & 0xFFFFu)), x0.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w8.y >> 16)),     x0.w, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w8.z & 0xFFFFu)), x1.x, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w8.z >> 16)),     x1.y, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w8.w & 0xFFFFu)), x1.z, acc);
            acc = fmaf(bf16_to_f32((uint16_t)(w8.w >> 16)),     x1.w, acc);
        }
    } else {
        for (int i = lane * 2; i < n_in; i += 64) {
            acc = fmaf(bf16_to_f32(wr[i]),     x[i],     acc);
            acc = fmaf(bf16_to_f32(wr[i + 1]), x[i + 1], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

extern "C" __global__ void __launch_bounds__(128)
gemv_q8_0_k(const block_q8_0* __restrict__ w, size_t row_bytes,
            const block_q8_1* __restrict__ xq, float* __restrict__ y,
            int n_in, int n_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    float v = dot_q8_0_q8_1((const block_q8_0*)((const uint8_t*)w + (size_t)r * row_bytes), xq, n_in >> 5, lane);
    if (lane == 0) y[r] = v;
}

extern "C" __global__ void __launch_bounds__(128)
gemv_q4_k_k(const block_q4_K* __restrict__ w, size_t row_bytes,
            const block_q8_1* __restrict__ xq, float* __restrict__ y,
            int n_in, int n_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    float v = dot_q4_k_q8_1((const block_q4_K*)((const uint8_t*)w + (size_t)r * row_bytes), xq, n_in >> 8, lane);
    if (lane == 0) y[r] = v;
}

extern "C" __global__ void __launch_bounds__(128)
gemv_q6_k_k(const block_q6_K* __restrict__ w, size_t row_bytes,
            const block_q8_1* __restrict__ xq, float* __restrict__ y,
            int n_in, int n_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    float v = dot_q6_k_q8_1((const block_q6_K*)((const uint8_t*)w + (size_t)r * row_bytes), xq, n_in >> 8, lane);
    if (lane == 0) y[r] = v;
}

// Dedicated 6-way MoE dispatcher (IQ3/IQ2/IQ1 only -> lower register pressure & i-cache footprint!)
__device__ __forceinline__ float dot_moe_row(int type, const uint8_t* row_ptr, const block_q8_1* xq, int n_in, int lane) {
    switch (type) {
        case 16: return dot_iq2_xxs_q8_1((const block_iq2_xxs*)row_ptr, xq, n_in >> 8, lane);
        case 17: return dot_iq2_xs_q8_1((const block_iq2_xs*)row_ptr, xq, n_in >> 8, lane);
        case 18: return dot_iq3_xxs_q8_1((const block_iq3_xxs*)row_ptr, xq, n_in >> 8, lane);
        case 21: return dot_iq3_s_q8_1((const block_iq3_s*)row_ptr, xq, n_in >> 8, lane);
        case 22: return dot_iq2_s_q8_1((const block_iq2_s*)row_ptr, xq, n_in >> 8, lane);
        case 29: return dot_iq1_m_q8_1((const block_iq1_m*)row_ptr, xq, n_in >> 8, lane);
        default: return 0.0f;
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemv_q5_k_k(const block_q5_K* __restrict__ w, size_t row_bytes,
            const block_q8_1* __restrict__ xq, float* __restrict__ y,
            int n_in, int n_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    float v = dot_q5_k_q8_1((const block_q5_K*)((const uint8_t*)w + (size_t)r * row_bytes), xq, n_in >> 8, lane);
    if (lane == 0) y[r] = v;
}

extern "C" __global__ void __launch_bounds__(128)
gemv_iq4_xs_k(const block_iq4_xs* __restrict__ w, size_t row_bytes,
              const block_q8_1* __restrict__ xq, float* __restrict__ y,
              int n_in, int n_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    float v = dot_iq4_xs_q8_1((const block_iq4_xs*)((const uint8_t*)w + (size_t)r * row_bytes), xq, n_in >> 8, lane);
    if (lane == 0) y[r] = v;
}

extern "C" __global__ void __launch_bounds__(128)
gemv_q8_0_wide_k(const block_q8_0* __restrict__ w, size_t row_bytes,
                 const block_q8_1* __restrict__ xq, float* __restrict__ y,
                 int n_in, int n_out) {
    // Grid: n_out (1 block = 4 warps = 128 threads cooperating on 1 row -> 4x higher SM occupancy for small n_out!)
    __shared__ float smem[4];
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk_start = tid >> 2; // 0..31 (32 blocks = 1024 elems per iteration!)
    const int k_off = (tid & 3) * 8;
    const int nb = n_in >> 5;
    const block_q8_0* wr = (const block_q8_0*)((const uint8_t*)w + (size_t)r * row_bytes);
    float acc = 0.0f;
    for (int b = blk_start; b < nb; b += 32) {
        const block_q8_0* wb = wr + b;
        const block_q8_1* xb = xq + b;
        int w0 = load_i32_u2(wb->qs + k_off);
        int w1 = load_i32_u2(wb->qs + k_off + 4);
        int x0 = *(const int*)(xb->qs + k_off);
        int x1 = *(const int*)(xb->qs + k_off + 4);
        int sumi = __dp4a(w0, x0, 0);
        sumi     = __dp4a(w1, x1, sumi);
        acc = fmaf(__half2float(wb->d) * __low2float(xb->ds), (float)sumi, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (tid == 0) y[r] = smem[0] + smem[1] + smem[2] + smem[3];
}

extern "C" __global__ void __launch_bounds__(128)
gemv_bf16_wide_k(const uint16_t* __restrict__ w, const float* __restrict__ x,
                 float* __restrict__ y, int n_in, int n_out) {
    __shared__ float smem[4];
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* wr = w + (size_t)r * n_in;
    float acc = 0.0f;
    for (int i = tid * 8; i < n_in; i += 1024) {
        uint4 w8 = *(const uint4*)(wr + i);
        float4 x0 = *(const float4*)(x + i);
        float4 x1 = *(const float4*)(x + i + 4);
        acc = fmaf(bf16_to_f32((uint16_t)(w8.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(w8.x >> 16)),     x0.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(w8.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(w8.y >> 16)),     x0.w, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(w8.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(w8.z >> 16)),     x1.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(w8.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(w8.w >> 16)),     x1.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (tid == 0) y[r] = smem[0] + smem[1] + smem[2] + smem[3];
}

extern "C" __global__ void __launch_bounds__(128)
gemv_f32_k(const float* __restrict__ w, const float* __restrict__ x,
           float* __restrict__ y, int n_in, int n_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    const float* wr = w + (size_t)r * n_in;
    float acc = 0.0f;
    for (int i = lane * 4; i < n_in; i += 128) {
        float4 wv = *(const float4*)(wr + i);
        float4 xv = *(const float4*)(x + i);
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

// ============================================================================
// Part 1B: Batched Prefill GEMM Kernels (TM = 8 tokens per Y-block, weight reused 8x in registers!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
gemm_q8_0_k(const block_q8_0* __restrict__ w, size_t row_bytes,
            const block_q8_1* __restrict__ xq, float* __restrict__ y,
            int n_in, int n_out, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (r >= n_out || t0 >= B) return;

    const int nb = n_in >> 5;
    const int blk_off = lane >> 2;
    const int k_off = (lane & 3) * 8;
    const block_q8_0* wr = (const block_q8_0*)((const uint8_t*)w + (size_t)r * row_bytes);

    int ts[8];
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        ts[m] = (t0 + m < B) ? (t0 + m) : (B - 1);
        acc[m] = 0.0f;
    }

    for (int b = blk_off; b < nb; b += 8) {
        const block_q8_0* wb = wr + b;
        const float wd = __half2float(wb->d);
        const int w0 = load_i32_u2(wb->qs + k_off);
        const int w1 = load_i32_u2(wb->qs + k_off + 4);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const block_q8_1* xb = xq + (size_t)ts[m] * nb + b;
            int x0 = *(const int*)(xb->qs + k_off);
            int x1 = *(const int*)(xb->qs + k_off + 4);
            int sumi = __dp4a(w0, x0, 0);
            sumi     = __dp4a(w1, x1, sumi);
            acc[m] = fmaf(wd * __low2float(xb->ds), (float)sumi, acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0 && t0 + m < B) y[(size_t)(t0 + m) * n_out + r] = v;
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemm_q4_k_k(const block_q4_K* __restrict__ w, size_t row_bytes,
            const block_q8_1* __restrict__ xq, float* __restrict__ y,
            int n_in, int n_out, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (r >= n_out || t0 >= B) return;

    const int nb = n_in >> 8;
    const int nb_q8 = n_in >> 5;
    const int sb = lane >> 2;
    const int k8 = lane & 3;
    const int shift = (sb & 1) ? 4 : 0;
    const int q_off = (sb >> 1) * 32 + k8 * 8;
    const block_q4_K* wr = (const block_q4_K*)((const uint8_t*)w + (size_t)r * row_bytes);

    int ts[8];
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        ts[m] = (t0 + m < B) ? (t0 + m) : (B - 1);
        acc[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const block_q4_K* wb = wr + b;
        float d = __low2float(wb->dm);
        float dmin = __high2float(wb->dm);
        uint8_t sc, mv;
        if (sb < 4) {
            sc = wb->scales[sb] & 63;
            mv = wb->scales[sb + 4] & 63;
        } else {
            sc = (wb->scales[sb + 4] & 0xF) | ((wb->scales[sb - 4] >> 6) << 4);
            mv = (wb->scales[sb + 4] >> 4)  | ((wb->scales[sb]     >> 6) << 4);
        }
        const float d_sc = d * (float)sc;
        const float dmin_m = dmin * (float)mv;
        uint32_t q0 = *(const uint32_t*)(wb->qs + q_off);
        uint32_t q1 = *(const uint32_t*)(wb->qs + q_off + 4);
        const int w0 = (int)((q0 >> shift) & 0x0F0F0F0Fu);
        const int w1 = (int)((q1 >> shift) & 0x0F0F0F0Fu);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const block_q8_1* xb = xq + (size_t)ts[m] * nb_q8 + b * 8 + sb;
            int x0 = *(const int*)(xb->qs + k8 * 8);
            int x1 = *(const int*)(xb->qs + k8 * 8 + 4);
            int sumi = __dp4a(w0, x0, 0);
            sumi     = __dp4a(w1, x1, sumi);
            float contrib = d_sc * __low2float(xb->ds) * (float)sumi;
            if (k8 == 0) contrib -= dmin_m * __high2float(xb->ds);
            acc[m] += contrib;
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0 && t0 + m < B) y[(size_t)(t0 + m) * n_out + r] = v;
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemm_q5_k_k(const block_q5_K* __restrict__ w, size_t row_bytes,
            const block_q8_1* __restrict__ xq, float* __restrict__ y,
            int n_in, int n_out, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (r >= n_out || t0 >= B) return;

    const int nb = n_in >> 8;
    const int nb_q8 = n_in >> 5;
    const int sb = lane >> 2;
    const int k8 = lane & 3;
    const uint8_t hm = (uint8_t)(1u << sb);
    const int shift = (sb & 1) ? 4 : 0;
    const block_q5_K* wr = (const block_q5_K*)((const uint8_t*)w + (size_t)r * row_bytes);

    int ts[8];
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        ts[m] = (t0 + m < B) ? (t0 + m) : (B - 1);
        acc[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const block_q5_K* wb = wr + b;
        float d = __low2float(wb->dm);
        float dmin = __high2float(wb->dm);
        uint8_t sc, mv;
        if (sb < 4) {
            sc = wb->scales[sb] & 63;
            mv = wb->scales[sb + 4] & 63;
        } else {
            sc = (wb->scales[sb + 4] & 0xF) | ((wb->scales[sb - 4] >> 6) << 4);
            mv = (wb->scales[sb + 4] >> 4)  | ((wb->scales[sb]     >> 6) << 4);
        }
        const float d_sc = d * (float)sc;
        const float dmin_m = dmin * (float)mv;
        const uint8_t* q = wb->qs + (sb >> 1) * 32 + k8 * 8;
        const uint8_t* qh = wb->qh + k8 * 8;
        int8_t qv0[4], qv1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qv0[j] = (int8_t)(((q[j]     >> shift) & 0xF) | ((qh[j]     & hm) ? 16 : 0));
            qv1[j] = (int8_t)(((q[j + 4] >> shift) & 0xF) | ((qh[j + 4] & hm) ? 16 : 0));
        }
        const int w0 = *(const int*)qv0;
        const int w1 = *(const int*)qv1;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const block_q8_1* xb = xq + (size_t)ts[m] * nb_q8 + b * 8 + sb;
            int x0 = *(const int*)(xb->qs + k8 * 8);
            int x1 = *(const int*)(xb->qs + k8 * 8 + 4);
            int sumi = __dp4a(w0, x0, 0);
            sumi     = __dp4a(w1, x1, sumi);
            float contrib = d_sc * __low2float(xb->ds) * (float)sumi;
            if (k8 == 0) contrib -= dmin_m * __high2float(xb->ds);
            acc[m] += contrib;
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0 && t0 + m < B) y[(size_t)(t0 + m) * n_out + r] = v;
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemm_q6_k_k(const block_q6_K* __restrict__ w, size_t row_bytes,
            const block_q8_1* __restrict__ xq, float* __restrict__ y,
            int n_in, int n_out, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (r >= n_out || t0 >= B) return;

    const int nb = n_in >> 8;
    const int nb_q8 = n_in >> 5;
    const int ip = lane >> 4;
    const int il = (lane >> 2) & 3;
    const int is = lane & 3;
    const int shift_l = (il >= 2) ? 4 : 0;
    const int shift_h = il * 2;
    const int sc_idx = ip * 8 + il * 2 + (is >> 1);
    const int ql_off = ip * 64 + (il & 1) * 32 + is * 8;
    const int qh_off = ip * 32 + is * 8;
    const block_q6_K* wr = (const block_q6_K*)((const uint8_t*)w + (size_t)r * row_bytes);

    int ts[8];
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        ts[m] = (t0 + m < B) ? (t0 + m) : (B - 1);
        acc[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const block_q6_K* wb = wr + b;
        const float d_sc = __half2float(wb->d) * (float)wb->scales[sc_idx];
        uint32_t ql0 = (uint32_t)load_i32_u2(wb->ql + ql_off);
        uint32_t ql1 = (uint32_t)load_i32_u2(wb->ql + ql_off + 4);
        uint32_t qh0 = (uint32_t)load_i32_u2(wb->qh + qh_off);
        uint32_t qh1 = (uint32_t)load_i32_u2(wb->qh + qh_off + 4);
        const int w0 = (int)(((ql0 >> shift_l) & 0x0F0F0F0Fu) | (((qh0 >> shift_h) & 0x03030303u) << 4));
        const int w1 = (int)(((ql1 >> shift_l) & 0x0F0F0F0Fu) | (((qh1 >> shift_h) & 0x03030303u) << 4));
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const block_q8_1* xb = xq + (size_t)ts[m] * nb_q8 + b * 8 + ip * 4 + il;
            int x0 = *(const int*)(xb->qs + is * 8);
            int x1 = *(const int*)(xb->qs + is * 8 + 4);
            int sumi = __dp4a(w0, x0, 0);
            sumi     = __dp4a(w1, x1, sumi);
            int sumx = __dp4a(0x01010101, x0, 0);
            sumx     = __dp4a(0x01010101, x1, sumx);
            acc[m] = fmaf(d_sc * __low2float(xb->ds), (float)(sumi - 32 * sumx), acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0 && t0 + m < B) y[(size_t)(t0 + m) * n_out + r] = v;
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemm_iq4_xs_k(const block_iq4_xs* __restrict__ w, size_t row_bytes,
              const block_q8_1* __restrict__ xq, float* __restrict__ y,
              int n_in, int n_out, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (r >= n_out || t0 >= B) return;

    const int nb = n_in >> 8;
    const int nb_q8 = n_in >> 5;
    const int sb = lane >> 2;
    const int k8 = lane & 3;
    const int is_hi = k8 >> 1;
    const int byte_off = (k8 & 1) * 8;
    const block_iq4_xs* wr = (const block_iq4_xs*)((const uint8_t*)w + (size_t)r * row_bytes);

    int ts[8];
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        ts[m] = (t0 + m < B) ? (t0 + m) : (B - 1);
        acc[m] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        const block_iq4_xs* wb = wr + b;
        float d = __half2float(wb->d);
        int ls = ((wb->scales_l[sb >> 1] >> (4 * (sb & 1))) & 0xF) | (((wb->scales_h >> (2 * sb)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t* qs = wb->qs + sb * 16 + byte_off;
        int8_t qv0[4], qv1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qv0[j] = kvalues_iq4nl[is_hi ? (qs[j]     >> 4) : (qs[j]     & 0xF)];
            qv1[j] = kvalues_iq4nl[is_hi ? (qs[j + 4] >> 4) : (qs[j + 4] & 0xF)];
        }
        const int w0 = *(const int*)qv0;
        const int w1 = *(const int*)qv1;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const block_q8_1* xb = xq + (size_t)ts[m] * nb_q8 + b * 8 + sb;
            int x0 = *(const int*)(xb->qs + k8 * 8);
            int x1 = *(const int*)(xb->qs + k8 * 8 + 4);
            int sumi = __dp4a(w0, x0, 0);
            sumi     = __dp4a(w1, x1, sumi);
            acc[m] = fmaf(dl * __low2float(xb->ds), (float)sumi, acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0 && t0 + m < B) y[(size_t)(t0 + m) * n_out + r] = v;
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemm_bf16_k(const uint16_t* __restrict__ w, const float* __restrict__ x,
            float* __restrict__ y, int n_in, int n_out, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (r >= n_out || t0 >= B) return;

    const uint16_t* wr = w + (size_t)r * n_in;
    int ts[8];
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        ts[m] = (t0 + m < B) ? (t0 + m) : (B - 1);
        acc[m] = 0.0f;
    }

    for (int i = lane * 8; i < n_in; i += 256) {
        uint4 w8 = *(const uint4*)(wr + i);
        float wf0 = bf16_to_f32((uint16_t)(w8.x & 0xFFFFu));
        float wf1 = bf16_to_f32((uint16_t)(w8.x >> 16));
        float wf2 = bf16_to_f32((uint16_t)(w8.y & 0xFFFFu));
        float wf3 = bf16_to_f32((uint16_t)(w8.y >> 16));
        float wf4 = bf16_to_f32((uint16_t)(w8.z & 0xFFFFu));
        float wf5 = bf16_to_f32((uint16_t)(w8.z >> 16));
        float wf6 = bf16_to_f32((uint16_t)(w8.w & 0xFFFFu));
        float wf7 = bf16_to_f32((uint16_t)(w8.w >> 16));
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float* xm = x + (size_t)ts[m] * n_in + i;
            float4 x0 = *(const float4*)(xm);
            float4 x1 = *(const float4*)(xm + 4);
            float a = acc[m];
            a = fmaf(wf0, x0.x, a); a = fmaf(wf1, x0.y, a);
            a = fmaf(wf2, x0.z, a); a = fmaf(wf3, x0.w, a);
            a = fmaf(wf4, x1.x, a); a = fmaf(wf5, x1.y, a);
            a = fmaf(wf6, x1.z, a); a = fmaf(wf7, x1.w, a);
            acc[m] = a;
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0 && t0 + m < B) y[(size_t)(t0 + m) * n_out + r] = v;
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemm_f32_k(const float* __restrict__ w, const float* __restrict__ x,
           float* __restrict__ y, int n_in, int n_out, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * 8;
    if (r >= n_out || t0 >= B) return;

    const float* wr = w + (size_t)r * n_in;
    int ts[8];
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        ts[m] = (t0 + m < B) ? (t0 + m) : (B - 1);
        acc[m] = 0.0f;
    }

    for (int i = lane * 4; i < n_in; i += 128) {
        float4 wv = *(const float4*)(wr + i);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            float4 xv = *(const float4*)(x + (size_t)ts[m] * n_in + i);
            float a = acc[m];
            a = fmaf(wv.x, xv.x, a);
            a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a);
            a = fmaf(wv.w, xv.w, a);
            acc[m] = a;
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0 && t0 + m < B) y[(size_t)(t0 + m) * n_out + r] = v;
    }
}

extern "C" __global__ void __launch_bounds__(128)
gemm_quant_k(int type, const uint8_t* __restrict__ w, size_t row_bytes,
             const block_q8_1* __restrict__ xq, float* __restrict__ y,
             int n_in, int n_out, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t = blockIdx.y;
    if (r >= n_out || t >= B) return;
    float v = dot_quant_row(type, w + (size_t)r * row_bytes, xq + (size_t)t * (n_in >> 5), n_in, lane);
    if (lane == 0) y[(size_t)t * n_out + r] = v;
}

// ============================================================================
// Part 2: Fused Qwen4-35B-A3B-Specific Kernels (HC, PLE, GDN, GQA, MoE, Router)
// ============================================================================

// ---- 1. Fused Hyper-Connections (HC=4, N_EMBD=2048, HC_LR=256) ----
extern "C" __global__ void __launch_bounds__(256)
gr_norm_quant_k(float* __restrict__ r, const float* __restrict__ block_out,
                const float* __restrict__ prev_inj, const float* __restrict__ w_norm,
                float* __restrict__ xn, block_q8_1* __restrict__ xq,
                int write_prev, int do_quant, float eps) {
    __shared__ float smem[8];
    const int c = blockIdx.x; // 0..3
    const int t = blockIdx.y; // 0..B-1 (0 for single-token decode)
    const int tid = threadIdx.x;
    r += (size_t)t * 8192;
    if (write_prev) {
        block_out += (size_t)t * 2048;
        prev_inj  += (size_t)t * 4;
    }
    xn += (size_t)t * 8192;
    if (do_quant) xq += (size_t)t * 256;
    float* r_row = r + c * 2048;
    float* xn_row = xn + c * 2048;
    const float* wn = w_norm + c * 2048;

    float gw = write_prev ? (2.0f * sigmoidf(prev_inj[c] * 0.25f)) : 0.0f;
    float cached[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int i = tid + k * 256;
        float v = r_row[i];
        if (write_prev) {
            v = fmaf(block_out[i], gw, v);
            r_row[i] = v;
        }
        cached[k] = v;
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_sum_256(ss, smem) * (1.0f / 2048.0f) + eps);
    block_q8_1* qb = do_quant ? (xq + c * 64) : nullptr;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int i = tid + k * 256;
        float xi = cached[k] * inv * __ldg(wn + i);
        xn_row[i] = xi;
        if (do_quant) q8_1_put_warp(qb, i, xi);
    }
}

extern "C" __global__ void __launch_bounds__(256)
gr_write_k(float* __restrict__ r, const float* __restrict__ block_out, const float* __restrict__ inj) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    r += (size_t)t * 8192;
    block_out += (size_t)t * 2048;
    inj += (size_t)t * 4;
    const float gw = 2.0f * sigmoidf(inj[c] * 0.25f);
    float* r_row = r + c * 2048;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int i = threadIdx.x + k * 256;
        r_row[i] = fmaf(block_out[i], gw, r_row[i]);
    }
}

extern "C" __global__ void __launch_bounds__(256)
gr_split_silu_quant_k(const float* __restrict__ in, float* __restrict__ lo,
                      block_q8_1* __restrict__ lo_xq, float* __restrict__ inj,
                      int do_split, int do_quant) {
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 (HC_LR=256)
    in += (size_t)t * (do_split ? 260 : 256);
    lo += (size_t)t * 256;
    if (do_quant) lo_xq += (size_t)t * 8;
    if (do_split && inj != nullptr) inj += (size_t)t * 4;
    if (do_split && tid < 4 && inj != nullptr) {
        inj[tid] = in[256 + tid];
    }
    float v = in[tid] * 0.25f;
    float y = v * sigmoidf(v);
    lo[tid] = y;
    if (do_quant) q8_1_put_warp(lo_xq, tid, y);
}

extern "C" __global__ void __launch_bounds__(256)
gr_gate_mean_quant_k(const float* __restrict__ xn, const float* __restrict__ gate,
                     float* __restrict__ mixed, block_q8_1* __restrict__ mixed_xq,
                     int do_quant) {
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    xn += (size_t)t * 8192;
    gate += (size_t)t * 8192;
    mixed += (size_t)t * 2048;
    if (do_quant) mixed_xq += (size_t)t * 64;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = tid + k * 256;
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = c * 2048 + d;
            acc = fmaf(__ldg(xn + idx), sigmoidf(__ldg(gate + idx)), acc);
        }
        float y = acc * 0.25f;
        mixed[d] = y;
        if (do_quant) q8_1_put_warp(mixed_xq, d, y);
    }
}

// ---- 2. PLE N-gram Engram (blk.1) ----
extern "C" __global__ void __launch_bounds__(256)
ple_gate_norm_k(const float* __restrict__ ple_k, const float* __restrict__ ple_v,
                const float* __restrict__ hidden,
                const float* __restrict__ w_nk, const float* __restrict__ w_nq,
                const float* __restrict__ w_nc,
                float* __restrict__ gated, float* __restrict__ conv_in, float eps) {
    __shared__ float smem[8];
    const int c = blockIdx.x; // 0..3
    const int tid = threadIdx.x;
    const float* kr = ple_k + c * 2048;
    const float* hr = hidden + c * 2048;
    float ssk = 0.0f, ssq = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        float kv = kr[d], hv = hr[d];
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(hv, hv, ssq);
    }
    float inv_k = rsqrtf(block_sum_256(ssk, smem) * (1.0f / 2048.0f) + eps);
    float inv_q = rsqrtf(block_sum_256(ssq, smem) * (1.0f / 2048.0f) + eps);
    float dot = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        float kn = kr[d] * inv_k * w_nk[c * 2048 + d];
        float qn = hr[d] * inv_q * w_nq[c * 2048 + d];
        dot = fmaf(kn, qn, dot);
    }
    float s = block_sum_256(dot, smem) * rsqrtf(2048.0f);
    float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float g = sigmoidf(sgn * mag);

    float ssg = 0.0f;
    for (int d = tid; d < 2048; d += 256) {
        float gv = ple_v[d] * g;
        gated[c * 2048 + d] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    float inv_g = rsqrtf(block_sum_256(ssg, smem) * (1.0f / 2048.0f) + eps);
    for (int d = tid; d < 2048; d += 256) {
        conv_in[c * 2048 + d] = gated[c * 2048 + d] * inv_g * w_nc[c * 2048 + d];
    }
}

extern "C" __global__ void __launch_bounds__(256)
ple_conv_res_k(const float* __restrict__ conv_in, const float* __restrict__ gated,
               const uint16_t* __restrict__ w_conv, float* __restrict__ hist,
               float* __restrict__ hidden) {
    // channels = 8192, conv_k = 4, dil = 3, hlen = 9
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 8192) return;
    float* hp = hist + c * 9;
    const uint16_t* wc = w_conv + c * 4;
    float x_cur = conv_in[c];
    float sum = hp[0] * bf16_to_f32(wc[0])
              + hp[3] * bf16_to_f32(wc[1])
              + hp[6] * bf16_to_f32(wc[2])
              + x_cur * bf16_to_f32(wc[3]);
    float act = sum * sigmoidf(sum);
    hidden[c] += gated[c] + act;
#pragma unroll
    for (int r = 0; r < 8; ++r) hp[r] = hp[r + 1];
    hp[8] = x_cur;
}

// ---- 3. Fused Gated DeltaNet (GDN): s_dim=128, k_heads=16, v_heads=32, conv_dim=8192 ----
extern "C" __global__ void __launch_bounds__(128)
gdn_conv_l2_gates_k(const float* __restrict__ qkv_gate, const float* __restrict__ beta_alpha,
                    const float* __restrict__ conv_w, float* __restrict__ past,
                    float* __restrict__ qkv_out, float* __restrict__ alpha_out, float* __restrict__ beta_out,
                    const float* __restrict__ dt, const float* __restrict__ a, float eps) {
    const int b = blockIdx.x; // 0..64 (64 conv heads + 1 gate block)
    const int d = threadIdx.x;
    if (b == 64) {
        if (d < 32) {
            float raw_b = beta_alpha[d];
            float raw_a = beta_alpha[32 + d];
            float g = raw_a + dt[d];
            alpha_out[d] = __expf((g > 20.0f ? g : logf(1.0f + __expf(g))) * a[d]);
            beta_out[d] = sigmoidf(raw_b);
        }
        return;
    }
    __shared__ float smem[4];
    const int c = b * 128 + d;
    const float* wc = conv_w + c * 4;
    float* st = past + c * 3;
    float v = qkv_gate[c];
    float sum = st[0] * wc[0] + st[1] * wc[1] + st[2] * wc[2] + v * wc[3];
    st[0] = st[1]; st[1] = st[2]; st[2] = v;
    float y = sum * sigmoidf(sum);
    if (b < 32) { // Q (0..15) and K (16..31) L2 norm
        float ss = block_sum_128(y * y, smem);
        y *= rsqrtf(ss + eps);
        if (b < 16) y *= 0.0883883476f; // 1/sqrt(128)
    }
    qkv_out[c] = y;
}

extern "C" __global__ void __launch_bounds__(128)
gdn_state_reg_k(const float* __restrict__ qkv, const float* __restrict__ decay,
                const float* __restrict__ share, float* __restrict__ state, float* __restrict__ out) {
    // Grid: 32 heads * (128 / 4) = 1024 blocks, Block: 128 (4 warps, each warp handles 1 j-column of 128)
    const int h = blockIdx.x >> 5;           // 0..31 (v_head)
    const int hk = h & 15;                   // 0..15 (k_head = h % 16)
    const int j = ((blockIdx.x & 31) << 2) + (threadIdx.x >> 5); // 0..127
    const int lane = threadIdx.x & 31;
    float* col = state + ((size_t)h * 128 + j) * 128;
    float c[4], q[4], kk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = lane + k * 32;
        c[k]  = col[i];
        q[k]  = qkv[hk * 128 + i];
        kk[k] = qkv[2048 + hk * 128 + i];
    }
    float v  = qkv[4096 + h * 128 + j];
    float dc = decay[h];
    float sh = share[h];

    float sk = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) sk = fmaf(dc * c[k], kk[k], sk);
    sk = warp_sum(sk);
    float delta = (v - sk) * sh;
    float o = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = lane + k * 32;
        float nv = fmaf(dc, c[k], kk[k] * delta);
        col[i] = nv;
        o = fmaf(nv, q[k], o);
    }
    o = warp_sum(o);
    if (lane == 0) out[h * 128 + j] = o;
}

extern "C" __global__ void __launch_bounds__(128)
gdn_out_sigmoid_quant_k(float* __restrict__ out, const float* __restrict__ qkv_gate,
                        const float* __restrict__ o_norm, block_q8_1* __restrict__ out_xq, float eps) {
    __shared__ float smem[4];
    const int h = blockIdx.x; // 0..31
    const int t = blockIdx.y; // 0..B-1
    const int d = threadIdx.x; // 0..127
    out      += (size_t)t * 4096;
    qkv_gate += (size_t)t * 12288;
    out_xq   += (size_t)t * 128;
    const int at = h * 128 + d;
    float o = out[at];
    float inv = rsqrtf(block_sum_128(o * o, smem) * (1.0f / 128.0f) + eps);
    float z = qkv_gate[8192 + at];
    float y = o * inv * o_norm[d] * sigmoidf(z);
    out[at] = y;
    q8_1_put_warp(out_xq, at, y);
}

extern "C" __global__ void __launch_bounds__(128)
gdn_conv_l2_gates_batch_k(const float* __restrict__ qkv_gate_all, const float* __restrict__ beta_alpha_all,
                          const float* __restrict__ conv_w, float* __restrict__ past,
                          float* __restrict__ qkv_out_all, float* __restrict__ alpha_out_all, float* __restrict__ beta_out_all,
                          const float* __restrict__ dt, const float* __restrict__ a, float eps, int B) {
    const int b = blockIdx.x; // 0..64
    const int d = threadIdx.x;
    if (b == 64) {
        if (d < 32) {
            const float dtd = dt[d];
            const float ad  = a[d];
            for (int t = 0; t < B; ++t) {
                const float* ba = beta_alpha_all + (size_t)t * 64;
                float raw_b = ba[d];
                float raw_a = ba[32 + d];
                float g = raw_a + dtd;
                alpha_out_all[(size_t)t * 32 + d] = __expf((g > 20.0f ? g : logf(1.0f + __expf(g))) * ad);
                beta_out_all[(size_t)t * 32 + d]  = sigmoidf(raw_b);
            }
        }
        return;
    }
    __shared__ float smem[4];
    const int c = b * 128 + d;
    const float* wc = conv_w + c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    for (int t = 0; t < B; ++t) {
        float v = qkv_gate_all[(size_t)t * 12288 + c];
        float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1; s1 = s2; s2 = v;
        float y = sum * sigmoidf(sum);
        if (b < 32) {
            float ss = block_sum_128(y * y, smem);
            y *= rsqrtf(ss + eps);
            if (b < 16) y *= 0.0883883476f;
        }
        qkv_out_all[(size_t)t * 8192 + c] = y;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

extern "C" __global__ void __launch_bounds__(128)
gdn_state_reg_batch_k(const float* __restrict__ qkv_all, const float* __restrict__ decay_all,
                      const float* __restrict__ share_all, float* __restrict__ state,
                      float* __restrict__ out_all, int B) {
    // Keeps the entire 128x128 GDN state column in registers across all B tokens (256x less VRAM traffic!)
    const int h = blockIdx.x >> 5;           // 0..31 (v_head)
    const int hk = h & 15;                   // 0..15 (k_head = h % 16)
    const int j = ((blockIdx.x & 31) << 2) + (threadIdx.x >> 5); // 0..127
    const int lane = threadIdx.x & 31;
    float* col = state + ((size_t)h * 128 + j) * 128;
    float c[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) c[k] = col[lane + k * 32];

    for (int t = 0; t < B; ++t) {
        const float* qkv = qkv_all + (size_t)t * 8192;
        float q[4], kk[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = lane + k * 32;
            q[k]  = qkv[hk * 128 + i];
            kk[k] = qkv[2048 + hk * 128 + i];
        }
        float v  = qkv[4096 + h * 128 + j];
        float dc = decay_all[(size_t)t * 32 + h];
        float sh = share_all[(size_t)t * 32 + h];

        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) sk = fmaf(dc * c[k], kk[k], sk);
        sk = warp_sum(sk);
        float delta = (v - sk) * sh;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            c[k] = fmaf(dc, c[k], kk[k] * delta);
            o = fmaf(c[k], q[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out_all[(size_t)t * 4096 + h * 128 + j] = o;
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) col[lane + k * 32] = c[k];
}

// ---- 4. Full Attention (GQA 16:2, head_dim=256, rope_dim=64, theta=1e7) ----
extern "C" __global__ void __launch_bounds__(256)
q_norm_rope_split_k(const float* __restrict__ qg, const float* __restrict__ q_norm,
                    float* __restrict__ q_out, const int* __restrict__ d_pos, float eps) {
    __shared__ float smem[8];
    __shared__ float s_q[256];
    const int t = blockIdx.y;
    qg    += (size_t)t * 8192;
    q_out += (size_t)t * 4096;
    const int pos = d_pos[t * 3 + 0];
    const int h = blockIdx.x; // 0..15
    const int d = threadIdx.x; // 0..255
    float v = qg[h * 512 + d];
    float inv = rsqrtf(block_sum_256(v * v, smem) * (1.0f / 256.0f) + eps);
    s_q[d] = v * inv * q_norm[d];
    __syncthreads();
    if (d < 32) {
        float freq = powf(10000000.0f, -2.0f * (float)d / 64.0f);
        float theta = (float)pos * freq;
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_q[d], x1 = s_q[d + 32];
        q_out[h * 256 + d]      = x0 * c - x1 * s;
        q_out[h * 256 + d + 32] = x0 * s + x1 * c;
    } else if (d >= 64) {
        q_out[h * 256 + d] = s_q[d];
    }
}

extern "C" __global__ void __launch_bounds__(256)
k_norm_rope_store_kv_k(const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                       const float* __restrict__ k_norm,
                       half* __restrict__ k_cache, half* __restrict__ v_cache,
                       const int* __restrict__ d_pos, float eps) {
    __shared__ float smem[8];
    __shared__ float s_k[256];
    const int t = blockIdx.y;
    k_raw += (size_t)t * 512;
    v_raw += (size_t)t * 512;
    const int pos  = d_pos[t * 3 + 0];
    const int slot = d_pos[t * 3 + 1]; // BasinKV bounded VRAM slot (== pos when pos < 2048, else recent ring 1536..2047)
    const int h = blockIdx.x; // 0..1 (2 KV heads)
    const int d = threadIdx.x; // 0..255
    float v = k_raw[h * 256 + d];
    float inv = rsqrtf(block_sum_256(v * v, smem) * (1.0f / 256.0f) + eps);
    s_k[d] = v * inv * k_norm[d];
    __syncthreads();
    size_t dst_off = ((size_t)slot * 2 + h) * 256;
    if (d < 32) {
        float freq = powf(10000000.0f, -2.0f * (float)d / 64.0f);
        float theta = (float)pos * freq;
        float c = cosf(theta), s = sinf(theta);
        float x0 = s_k[d], x1 = s_k[d + 32];
        k_cache[dst_off + d]      = __float2half(x0 * c - x1 * s);
        k_cache[dst_off + d + 32] = __float2half(x0 * s + x1 * c);
    } else if (d >= 64) {
        k_cache[dst_off + d] = __float2half(s_k[d]);
    }
    v_cache[dst_off + d] = __float2half(v_raw[h * 256 + d]);
}

extern "C" __global__ void __launch_bounds__(256)
gqa_prefill_attn_k(const float* __restrict__ q_all, const half* __restrict__ k_cache,
                   const half* __restrict__ v_cache, float* __restrict__ out_all,
                   const int* __restrict__ d_pos, int B) {
    // Grid: dim3(16, B), Block: 256 -> saturates all SMs & shares K/V in L2 across all B tokens!
    __shared__ float smem[8];
    const int h  = blockIdx.x;  // 0..15
    const int t  = blockIdx.y;  // 0..B-1
    const int kv_h = h >> 3;    // 0 or 1
    const int d  = threadIdx.x; // 0..255
    const int p0 = d_pos[0];
    const int s0 = d_pos[1];
    const int seq_len = d_pos[t * 3 + 2];
    const float qd = q_all[(size_t)t * 4096 + h * 256 + d] * 0.0625f;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int s = 0; s < seq_len; ++s) {
        if (p0 >= 2048 && s >= 1536) {
            int rel = (s - s0) & 511;
            if (rel > t && rel < B) continue; // causal mask for future tokens in same BasinKV ring chunk
        }
        size_t off = ((size_t)s * 2 + kv_h) * 256 + d;
        float kd = __half2float(k_cache[off]);
        float score = block_sum_256(qd * kd, smem);
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p = __expf(score - m_new);
        float vd = __half2float(v_cache[off]);
        acc = acc * alpha + p * vd;
        l = l * alpha + p;
        m = m_new;
    }
    out_all[(size_t)t * 4096 + h * 256 + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

extern "C" __global__ void __launch_bounds__(256)
gqa_decode_attn_k(const float* __restrict__ q, const half* __restrict__ k_cache,
                  const half* __restrict__ v_cache, float* __restrict__ out,
                  const int* __restrict__ d_pos) {
    // Grid: 16 (one block per Q head), Block: 256 (one thread per head_dim element!)
    // Uses online softmax over seq_len tokens (capped at BasinKV W=2048). Permutation-invariant!
    __shared__ float smem[8];
    const int seq_len = d_pos[2]; // min(pos + 1, 2048)
    const int h = blockIdx.x;  // 0..15
    const int kv_h = h >> 3;   // 0 or 1 (GQA ratio 8:1)
    const int d = threadIdx.x; // 0..255
    const float qd = q[h * 256 + d] * 0.0625f; // 1/sqrt(256)

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        size_t off = ((size_t)t * 2 + kv_h) * 256 + d;
        float kd = __half2float(k_cache[off]);
        float score = block_sum_256(qd * kd, smem);
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p = __expf(score - m_new);
        float vd = __half2float(v_cache[off]);
        acc = acc * alpha + p * vd;
        l = l * alpha + p;
        m = m_new;
    }
    out[h * 256 + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

extern "C" __global__ void __launch_bounds__(256)
mul_sigmoid_q8_1_k(float* __restrict__ att, const float* __restrict__ qg, block_q8_1* __restrict__ q8) {
    const int h = blockIdx.x; // 0..15
    const int t = blockIdx.y; // 0..B-1
    const int d = threadIdx.x; // 0..255
    att += (size_t)t * 4096;
    qg  += (size_t)t * 8192;
    q8  += (size_t)t * 128;
    int idx = h * 256 + d;
    float y = att[idx] * sigmoidf(qg[h * 512 + 256 + d]);
    att[idx] = y;
    q8_1_put_warp(q8, idx, y);
}

// ---- 5. Router Top-8 Softmax (256 experts -> top 8 IDs & renormalized weights, fully parallel) ----
__device__ __forceinline__ void warp_argmax(float& v, int& idx) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, v, offset);
        int   oi = __shfl_down_sync(0xffffffff, idx, offset);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
}

extern "C" __global__ void __launch_bounds__(256)
router_top8_softmax_k(const float* __restrict__ logits, int32_t* __restrict__ out_ids, float* __restrict__ out_w) {
    __shared__ float smem[8];
    __shared__ int   sidx[8];
    __shared__ int   win_id;
    __shared__ float top_w[8];
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    logits  += (size_t)t * 256;
    out_ids += (size_t)t * 8;
    out_w   += (size_t)t * 8;
    float v = logits[tid];
    // Find max for numerical stability
    float mx = warp_max(v);
    if (lane == 0) smem[warp] = mx;
    __syncthreads();
    if (tid < 8) mx = smem[tid];
    else mx = -1e30f;
    if (tid < 32) { mx = warp_max(mx); if (tid == 0) smem[0] = mx; }
    __syncthreads();
    mx = smem[0];

    float e = __expf(v - mx);
    float sum = block_sum_256(e, smem);
    float p = e / sum;

    // 8 parallel warp/block argmax rounds (replaces 2048-iter serial tid==0 scan!)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = p;
        int   bi = tid;
        warp_argmax(bv, bi);
        if (lane == 0) { smem[warp] = bv; sidx[warp] = bi; }
        __syncthreads();
        if (tid < 32) {
            float mv = (tid < 8) ? smem[tid] : -2.0f;
            int   mi = (tid < 8) ? sidx[tid] : 256;
            warp_argmax(mv, mi);
            if (tid == 0) {
                win_id = mi;
                out_ids[k] = mi;
                top_w[k] = mv;
            }
        }
        __syncthreads();
        if (tid == win_id) p = -2.0f;
    }
    if (tid < 8) {
        float wsum = top_w[0] + top_w[1] + top_w[2] + top_w[3]
                   + top_w[4] + top_w[5] + top_w[6] + top_w[7];
        out_w[tid] = top_w[tid] * (1.0f / fmaxf(wsum, 1e-20f));
    }
}

// ---- 6. Fused VRAM MoE Expert Kernels ----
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

extern "C" __global__ void __launch_bounds__(256)
moe_vram_gate_up_swiglu_k(VramExpDesc desc, const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ h_q8_out) {
    // Fused Gate + Up + SwiGLU + Q8_1 Quantize with shared-memory xq caching!
    // Grid: dim3(512/32, desc.count) = (16, n_vram), Block: 256 (8 warps, each computes 4 rows -> 32 rows = 1 q8_1 block!)
    __shared__ block_q8_1 s_xq[64]; // 2048 elems = 64 block_q8_1 (2304 B)
    __shared__ float s_h[32];
    const int k = blockIdx.y;
    if (k >= desc.count) return;
    // Cooperatively load xq into shared memory (2304 bytes = 576 uint32s -> ~2.25 loads/thread)
    const uint32_t* xq_u32 = (const uint32_t*)xq;
    uint32_t* sxq_u32 = (uint32_t*)s_xq;
    for (int i = threadIdx.x; i < (int)(64 * sizeof(block_q8_1) / 4); i += 256) {
        sxq_u32[i] = xq_u32[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int base_r = blockIdx.x * 32;

#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int lr = iter * 8 + warp;
        int r = base_r + lr;
        const uint8_t* gp = (const uint8_t*)desc.gate_ptr[k] + (size_t)r * desc.gate_rb;
        const uint8_t* up = (const uint8_t*)desc.up_ptr[k]   + (size_t)r * desc.up_rb;
        float g = dot_moe_row(desc.gate_type, gp, s_xq, 2048, lane);
        float u = dot_moe_row(desc.up_type,   up, s_xq, 2048, lane);
        if (lane == 0) {
            s_h[lr] = (g * sigmoidf(g)) * u;
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        q8_1_put_warp(h_q8_out + k * 16, base_r + threadIdx.x, s_h[threadIdx.x]);
    }
}

extern "C" __global__ void __launch_bounds__(128)
moe_vram_down_acc_k(VramExpDesc desc, const block_q8_1* __restrict__ h_q8, float* __restrict__ fo_vram) {
    // Grid: 2048/4 = 512 blocks, Block: 128 (4 warps = 4 output rows)
    // Caches all desc.count * 16 Q8_1 activation blocks in shared memory!
    __shared__ block_q8_1 s_hq[128]; // max 8 experts * 16 blocks = 128 blocks (4608 B)
    const int total_u32 = desc.count * 16 * (int)(sizeof(block_q8_1) / 4);
    const uint32_t* hq_u32 = (const uint32_t*)h_q8;
    uint32_t* shq_u32 = (uint32_t*)s_hq;
    for (int i = threadIdx.x; i < total_u32; i += 128) {
        shq_u32[i] = hq_u32[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= 2048) return;

    float acc = 0.0f;
    for (int k = 0; k < desc.count; ++k) {
        const uint8_t* dp = (const uint8_t*)desc.down_ptr[k] + (size_t)r * desc.down_rb;
        float v = dot_moe_row(desc.down_type, dp, s_hq + k * 16, 512, lane);
        acc = fmaf(desc.weight[k], v, acc);
    }
    if (lane == 0) fo_vram[r] = acc;
}

// ---- 7. Shared Expert SwiGLU + MoE Combine ----
extern "C" __global__ void __launch_bounds__(256)
swiglu_q8_1_k(const float* __restrict__ g, const float* __restrict__ u, block_q8_1* __restrict__ q8, int n) {
    const int t = blockIdx.y;
    g  += (size_t)t * n;
    u  += (size_t)t * n;
    q8 += (size_t)t * (n >> 5);
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float gv = g[i];
        float h = (gv * sigmoidf(gv)) * u[i];
        q8_1_put_warp(q8, i, h);
    }
}

extern "C" __global__ void __launch_bounds__(256)
moe_combine_k(float* __restrict__ fo_shexp, const float* __restrict__ sg,
              const float* __restrict__ fo_vram, const float* __restrict__ fo_cpu,
              int has_vram, int has_cpu) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= 2048) return;
    float s = sigmoidf(sg[0]);
    float v = fo_shexp[i] * s;
    if (has_vram) v += fo_vram[i];
    if (has_cpu)  v += fo_cpu[i];
    fo_shexp[i] = v;
}

// ---- 8. Fast Parallel GPU Argmax & Exact Top-64 Sampling over 248320 vocab ----
extern "C" __global__ void __launch_bounds__(256)
argmax_k(const float* __restrict__ logits, int n, int32_t* __restrict__ out_id) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_id[0] = s_idx[0];
}

// 2-Stage Parallel Argmax (Grid=32, Block=256 -> Grid=1, Block=32)
extern "C" __global__ void __launch_bounds__(256)
argmax_s1_k(const float* __restrict__ logits, int n, float* __restrict__ tmp_v, int32_t* __restrict__ tmp_i) {
    __shared__ float smem[8];
    __shared__ int   sidx[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float bv = -1e30f;
    int   bi = 0;
    for (int i = blockIdx.x * 256 + tid; i < n; i += 32 * 256) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    warp_argmax(bv, bi);
    if (lane == 0) { smem[warp] = bv; sidx[warp] = bi; }
    __syncthreads();
    if (tid < 32) {
        float mv = (tid < 8) ? smem[tid] : -1e30f;
        int   mi = (tid < 8) ? sidx[tid] : 0;
        warp_argmax(mv, mi);
        if (tid == 0) {
            tmp_v[blockIdx.x] = mv;
            tmp_i[blockIdx.x] = mi;
        }
    }
}

extern "C" __global__ void __launch_bounds__(32)
argmax_s2_k(const float* __restrict__ tmp_v, const int32_t* __restrict__ tmp_i, int32_t* __restrict__ out_id) {
    int tid = threadIdx.x;
    float v = tmp_v[tid];
    int   i = tmp_i[tid];
    warp_argmax(v, i);
    if (tid == 0) out_id[0] = i;
}

// 2-Stage Exact GPU Top-64 for zero-overhead Web UI / sampling CUDA Graph!
// Stage 1: Grid=32, Block=256 -> extracts top-16 per block (512 total candidates)
extern "C" __global__ void __launch_bounds__(256)
topk64_s1_k(const float* __restrict__ logits, int n, float* __restrict__ tmp_v, int32_t* __restrict__ tmp_i) {
    __shared__ float smem[8];
    __shared__ int   stid[8];
    __shared__ int   win_tid;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v0 = -1e30f, v1 = -1e30f;
    int   i0 = -1,     i1 = -1;
    for (int i = blockIdx.x * 256 + tid; i < n; i += 32 * 256) {
        float v = logits[i];
        if (v > v0) {
            v1 = v0; i1 = i0;
            v0 = v;  i0 = i;
        } else if (v > v1) {
            v1 = v;  i1 = i;
        }
    }

    const int out_base = blockIdx.x * 16;
    for (int k = 0; k < 16; ++k) {
        float bv = v0;
        int   bt = tid;
        warp_argmax(bv, bt);
        if (lane == 0) { smem[warp] = bv; stid[warp] = bt; }
        __syncthreads();
        if (tid < 32) {
            float mv = (tid < 8) ? smem[tid] : -1e30f;
            int   mt = (tid < 8) ? stid[tid] : 0;
            warp_argmax(mv, mt);
            if (tid == 0) win_tid = mt;
        }
        __syncthreads();
        if (tid == win_tid) {
            tmp_v[out_base + k] = v0;
            tmp_i[out_base + k] = i0;
            v0 = v1; i0 = i1;
            v1 = -1e30f; i1 = -1;
        }
        __syncthreads();
    }
}

// Stage 2: Grid=1, Block=256 -> reduces 512 candidates to sorted Top-64 (val, idx)
extern "C" __global__ void __launch_bounds__(256)
topk64_s2_k(const float* __restrict__ tmp_v, const int32_t* __restrict__ tmp_i,
            float* __restrict__ out_v, int32_t* __restrict__ out_i) {
    __shared__ float smem[8];
    __shared__ int   stid[8];
    __shared__ int   win_tid;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v0 = tmp_v[tid],       v1 = tmp_v[tid + 256];
    int   i0 = tmp_i[tid],       i1 = tmp_i[tid + 256];
    if (v1 > v0) {
        float tv = v0; v0 = v1; v1 = tv;
        int   ti = i0; i0 = i1; i1 = ti;
    }

    for (int k = 0; k < 64; ++k) {
        float bv = v0;
        int   bt = tid;
        warp_argmax(bv, bt);
        if (lane == 0) { smem[warp] = bv; stid[warp] = bt; }
        __syncthreads();
        if (tid < 32) {
            float mv = (tid < 8) ? smem[tid] : -1e30f;
            int   mt = (tid < 8) ? stid[tid] : 0;
            warp_argmax(mv, mt);
            if (tid == 0) win_tid = mt;
        }
        __syncthreads();
        if (tid == win_tid) {
            out_v[k] = v0;
            out_i[k] = i0;
            v0 = v1; i0 = i1;
            v1 = -1e30f; i1 = -1;
        }
        __syncthreads();
    }
}
