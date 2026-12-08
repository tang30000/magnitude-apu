// attention_prefill_sandwich_middle: SM80+ BF16 Tensor-Core MMA FlashAttention
// over head-major Split-Half INT4 middle KV (`BM = 64` queries x `KEYS = 32` keys per CTA,
// exact -7 nibble offset, base-2 exp2f inner loop converted to natural-log stats).
#include "lib/core/activation.cuh"

namespace {

using element::u8;
using element::u32;
using element::u64;

constexpr int G = static_cast<int>(SEISMIC_DIM_G);
constexpr int W = static_cast<int>(SEISMIC_DIM_W);
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * 32;
constexpr int BM = WARPS * 16;   // 64 (row, g) queries per CTA
constexpr int KEYS = 32;         // 32 middle keys per tile
constexpr int CHUNKS = W / 8;    // 16 16-byte BF16 chunks per 128-dim vector
constexpr int OUT = W / 8;       // 16 8-col output fragments per warp
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
constexpr float EMPTY_M = -1e30f;

static_assert(W == 128, "ampome-apu-sandwich Split-Half INT4 requires W == 128");
static_assert(G >= 1 && G <= 16, "ampome-apu-sandwich supports 1 <= G <= 16");

// Bank-conflict-free swizzled offset (in bytes) into a `[rows][128]` BF16 tile.
__device__ __forceinline__ u32 swizzled16(int row, int chunk) {
    return static_cast<u32>(row * CHUNKS + (chunk ^ (row & 7))) * 16u;
}

// Unpack two 32-bit packed Split-Half INT4 words (`w0`, `w1`, covering 8 low-half
// nibbles and 8 high-half nibbles) with exact `-7` offset and `scale_val` into two
// `uint4` (`8 x bf16` each) stored at `swizzled16(kr, c)` and `swizzled16(kr, c + 8)`.
__device__ __forceinline__ void unpack_int4_pair_to_swizzled_bf16(
    u8 *tile, int kr, int c, u32 w0, u32 w1, float scale_val) {
    auto nib = [&](u32 word, u32 shift) -> float {
        return static_cast<float>(static_cast<int>((word >> shift) & 0x0Fu) - 7) * scale_val;
    };
    const uint4 lo_packed = make_uint4(
        seismic_pack_bf16x2(nib(w0, 0u), nib(w0, 8u)),
        seismic_pack_bf16x2(nib(w0, 16u), nib(w0, 24u)),
        seismic_pack_bf16x2(nib(w1, 0u), nib(w1, 8u)),
        seismic_pack_bf16x2(nib(w1, 16u), nib(w1, 24u)));
    const uint4 hi_packed = make_uint4(
        seismic_pack_bf16x2(nib(w0, 4u), nib(w0, 12u)),
        seismic_pack_bf16x2(nib(w0, 20u), nib(w0, 28u)),
        seismic_pack_bf16x2(nib(w1, 4u), nib(w1, 12u)),
        seismic_pack_bf16x2(nib(w1, 20u), nib(w1, 28u)));
    *reinterpret_cast<uint4 *>(tile + swizzled16(kr, c)) = lo_packed;
    *reinterpret_cast<uint4 *>(tile + swizzled16(kr, c + 8)) = hi_packed;
}

}  // namespace

extern "C" __global__ void __launch_bounds__(THREADS)
    attention_prefill_sandwich_middle(SEISMIC_KERNEL_PARAMS) {
    const int kv = static_cast<int>(blockIdx.x);
    const u64 q_block = static_cast<u64>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;

    const u64 m_rows = SEISMIC_DIM_M;
    const u64 total_queries = m_rows * static_cast<u64>(G);
    const u64 q_base_idx = q_block * static_cast<u64>(BM);

    const u32 middle_len =
        reinterpret_cast<const u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_MIDDLE_LEN))[0];
    const float scale = element::word_f32(SEISMIC_PARAM_SCALE);

    const auto mid_out = SEISMIC_OUT_MID_OUT;
    const auto mid_stats = SEISMIC_OUT_MID_STATS;

    if (middle_len == 0u) {
        const int col = lane * 4;
        for (int r = warp; r < BM; r += WARPS) {
            const u64 q_idx = q_base_idx + static_cast<u64>(r);
            if (q_idx >= total_queries) continue;
            const u64 row = q_idx / static_cast<u64>(G);
            const int qh = kv * G + static_cast<int>(q_idx % static_cast<u64>(G));
            const u64 out_base = row * SEISMIC_MID_OUT_STRIDE_0 +
                                 static_cast<u64>(qh) * SEISMIC_MID_OUT_STRIDE_1 +
                                 static_cast<u64>(col) * SEISMIC_MID_OUT_STRIDE_2;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                mid_out.put(out_base + static_cast<u64>(d) * SEISMIC_MID_OUT_STRIDE_2, 0.0f);
            }
            if (lane == 0) {
                const u64 st_base = row * SEISMIC_MID_STATS_STRIDE_0 +
                                    static_cast<u64>(qh) * SEISMIC_MID_STATS_STRIDE_1;
                mid_stats.put(st_base, EMPTY_M);
                mid_stats.put(st_base + SEISMIC_MID_STATS_STRIDE_2, 0.0f);
            }
        }
        return;
    }

    extern __shared__ uint4 sh_mem_vec[];
    u8 *q_tile = reinterpret_cast<u8 *>(sh_mem_vec);  // [64][128] bf16 = 16384 bytes during Q load

    // Stage 64 x 128 queries from `prepared_q` into swizzled BF16 `q_tile`.
    const float *prepared_q = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_PREPARED_Q));
    for (int idx = tid; idx < BM * CHUNKS; idx += THREADS) {
        const int m_row = idx >> 4;
        const int chunk = idx & 15;
        const u64 q_idx = q_base_idx + static_cast<u64>(m_row);
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (q_idx < total_queries) {
            const u64 row = q_idx / static_cast<u64>(G);
            const int qh = kv * G + static_cast<int>(q_idx % static_cast<u64>(G));
            const int col0 = chunk * 8;
            const u64 base = row * SEISMIC_PREPARED_Q_STRIDE_0 +
                             static_cast<u64>(qh) * SEISMIC_PREPARED_Q_STRIDE_1 +
                             static_cast<u64>(col0) * SEISMIC_PREPARED_Q_STRIDE_2;
            float qv[8];
            if (SEISMIC_PREPARED_Q_STRIDE_2 == 1ull &&
                ((reinterpret_cast<u64>(prepared_q + base) & 15ull) == 0ull)) {
                const float4 a = *reinterpret_cast<const float4 *>(prepared_q + base);
                const float4 b = *reinterpret_cast<const float4 *>(prepared_q + base + 4);
                qv[0] = a.x; qv[1] = a.y; qv[2] = a.z; qv[3] = a.w;
                qv[4] = b.x; qv[5] = b.y; qv[6] = b.z; qv[7] = b.w;
            } else {
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    qv[d] = prepared_q[base + static_cast<u64>(d) * SEISMIC_PREPARED_Q_STRIDE_2];
                }
            }
            packed = make_uint4(
                seismic_pack_bf16x2(qv[0], qv[1]),
                seismic_pack_bf16x2(qv[2], qv[3]),
                seismic_pack_bf16x2(qv[4], qv[5]),
                seismic_pack_bf16x2(qv[6], qv[7]));
        }
        *reinterpret_cast<uint4 *>(q_tile + swizzled16(m_row, chunk)) = packed;
    }
    __syncthreads();

    // Load each warp's 16 x 128 query fragments into registers (`qa[8][4]`).
    u32 qa[8][4];
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int r = warp * 16 + (lane % 8) + 8 * ((lane / 8) % 2);
        seismic_ldmatrix_x4(qa[step], q_tile + swizzled16(r, 2 * step + lane / 16));
    }
    __syncthreads();

    // Reuse the 16 KiB shared memory for `k_tile` (8 KiB) + `v_tile` (8 KiB).
    u8 *k_tile = q_tile;
    u8 *v_tile = q_tile + KEYS * CHUNKS * 16;

    const u64 kv_u64 = static_cast<u64>(kv);
    const u32 *mid_k_data = reinterpret_cast<const u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_MID_K_DATA)) +
                            kv_u64 * SEISMIC_MID_K_DATA_STRIDE_0;
    const u32 *mid_v_data = reinterpret_cast<const u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_MID_V_DATA)) +
                            kv_u64 * SEISMIC_MID_V_DATA_STRIDE_0;
    const float *mid_k_scale = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MID_K_SCALE)) +
                               kv_u64 * SEISMIC_MID_K_SCALE_STRIDE_0;
    const float *mid_v_scale = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MID_V_SCALE)) +
                               kv_u64 * SEISMIC_MID_V_SCALE_STRIDE_0;

    const u64 k_t_stride = SEISMIC_MID_K_DATA_STRIDE_1;
    const u64 k_w_stride = SEISMIC_MID_K_DATA_STRIDE_2;
    const u64 v_t_stride = SEISMIC_MID_V_DATA_STRIDE_1;
    const u64 v_w_stride = SEISMIC_MID_V_DATA_STRIDE_2;
    const u64 ks_t_stride = SEISMIC_MID_K_SCALE_STRIDE_1;
    const u64 vs_t_stride = SEISMIC_MID_V_SCALE_STRIDE_1;

    const int g_lane = lane / 4;
    const int t_lane = lane % 4;
    const float query_scale = scale * LOG2E;
    const float NEG_INF = -__int_as_float(0x7f800000);

    float o[OUT][4];
#pragma unroll
    for (int n = 0; n < OUT; ++n) {
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    }
    float maximum[2] = {NEG_INF, NEG_INF};
    float denominator[2] = {0.0f, 0.0f};

    for (u32 t_base = 0u; t_base < middle_len; t_base += static_cast<u32>(KEYS)) {
        // Cooperatively unpack 32 INT4 K & V vectors into swizzled BF16 `k_tile` and `v_tile`.
        // 32 keys x 8 word-pairs = 256 items across 128 threads (2 items/thread).
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int item = tid + iter * THREADS;
            const int kr = item >> 3;
            const int c = item & 7;
            const u32 t = t_base + static_cast<u32>(kr);
            if (t < middle_len) {
                const u64 t_u64 = static_cast<u64>(t);
                const u64 kw_off = t_u64 * k_t_stride + static_cast<u64>(2 * c) * k_w_stride;
                const u32 kw0 = mid_k_data[kw_off];
                const u32 kw1 = mid_k_data[kw_off + k_w_stride];
                const float ks = mid_k_scale[t_u64 * ks_t_stride];
                unpack_int4_pair_to_swizzled_bf16(k_tile, kr, c, kw0, kw1, ks);

                const u64 vw_off = t_u64 * v_t_stride + static_cast<u64>(2 * c) * v_w_stride;
                const u32 vw0 = mid_v_data[vw_off];
                const u32 vw1 = mid_v_data[vw_off + v_w_stride];
                const float vs = mid_v_scale[t_u64 * vs_t_stride];
                unpack_int4_pair_to_swizzled_bf16(v_tile, kr, c, vw0, vw1, vs);
            } else {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(k_tile + swizzled16(kr, c)) = zero;
                *reinterpret_cast<uint4 *>(k_tile + swizzled16(kr, c + 8)) = zero;
                *reinterpret_cast<uint4 *>(v_tile + swizzled16(kr, c)) = zero;
                *reinterpret_cast<uint4 *>(v_tile + swizzled16(kr, c + 8)) = zero;
            }
        }
        __syncthreads();

        // S = Q * K^T ([16, 128] x [32, 128]^T -> [16, 32]) on BF16 Tensor Cores.
        float s[KEYS / 8][4];
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        }
#pragma unroll
        for (int step = 0; step < 8; ++step) {
#pragma unroll
            for (int n = 0; n < KEYS / 8; n += 2) {
                u32 b4[4];
                const int kr = 8 * (n + lane / 16) + (lane % 8);
                const int kc = 2 * step + (lane / 8) % 2;
                seismic_ldmatrix_x4(b4, k_tile + swizzled16(kr, kc));
                const u32 b0[2] = {b4[0], b4[1]};
                const u32 b1[2] = {b4[2], b4[3]};
                seismic_mma_m16n8k16_bf16(s[n], qa[step], b0);
                seismic_mma_m16n8k16_bf16(s[n + 1], qa[step], b1);
            }
        }

        const bool full = (t_base + static_cast<u32>(KEYS) <= middle_len);
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[n][e] *= query_scale;
                if (!full) {
                    const u32 key_t = t_base + static_cast<u32>(8 * n + 2 * t_lane + (e & 1));
                    if (key_t >= middle_len) {
                        s[n][e] = NEG_INF;
                    }
                }
            }
        }

        // Base-2 online softmax update across the 4 threads (`t_lane = 0..3`) sharing a row.
        float carry[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float row_max = maximum[half];
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n) {
                row_max = fmaxf(row_max, fmaxf(s[n][2 * half], s[n][2 * half + 1]));
            }
            row_max = fmaxf(row_max, seismic_shfl_xor_f32(row_max, 1));
            row_max = fmaxf(row_max, seismic_shfl_xor_f32(row_max, 2));
            const float base = (row_max == NEG_INF) ? 0.0f : row_max;
            carry[half] = (maximum[half] == NEG_INF) ? 0.0f : seismic_ex2_approx(maximum[half] - base);
            maximum[half] = row_max;
            float sum = 0.0f;
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n) {
                s[n][2 * half] = (s[n][2 * half] == NEG_INF) ? 0.0f : seismic_ex2_approx(s[n][2 * half] - base);
                s[n][2 * half + 1] = (s[n][2 * half + 1] == NEG_INF) ? 0.0f : seismic_ex2_approx(s[n][2 * half + 1] - base);
                sum += s[n][2 * half] + s[n][2 * half + 1];
            }
            denominator[half] = __fmaf_rn(denominator[half], carry[half], sum);
        }

#pragma unroll
        for (int n = 0; n < OUT; ++n) {
            o[n][0] *= carry[0];
            o[n][1] *= carry[0];
            o[n][2] *= carry[1];
            o[n][3] *= carry[1];
        }

        // O += P * V ([16, 32] x [32, 128] -> [16, 128]) on BF16 Tensor Cores.
#pragma unroll
        for (int step = 0; step < KEYS / 16; ++step) {
            const u32 p[4] = {
                seismic_pack_bf16x2(s[2 * step][0], s[2 * step][1]),
                seismic_pack_bf16x2(s[2 * step][2], s[2 * step][3]),
                seismic_pack_bf16x2(s[2 * step + 1][0], s[2 * step + 1][1]),
                seismic_pack_bf16x2(s[2 * step + 1][2], s[2 * step + 1][3]),
            };
#pragma unroll
            for (int n = 0; n < OUT; n += 2) {
                u32 b4[4];
                const int vr = 16 * step + (lane % 8) + 8 * ((lane / 8) % 2);
                const int vc = n + lane / 16;
                seismic_ldmatrix_x4_trans(b4, v_tile + swizzled16(vr, vc));
                const u32 b0[2] = {b4[0], b4[1]};
                const u32 b1[2] = {b4[2], b4[3]};
                seismic_mma_m16n8k16_bf16(o[n], p, b0);
                seismic_mma_m16n8k16_bf16(o[n + 1], p, b1);
            }
        }
        __syncthreads();
    }

    // Reduce the 4-lane denominator shares and write unnormalized `mid_out` + base-e `mid_stats`.
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float l = denominator[half];
        l += seismic_shfl_xor_f32(l, 1);
        l += seismic_shfl_xor_f32(l, 2);
        denominator[half] = l;
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const u64 q_idx = q_base_idx + static_cast<u64>(warp * 16 + g_lane + 8 * half);
        if (q_idx >= total_queries) continue;
        const u64 row = q_idx / static_cast<u64>(G);
        const int qh = kv * G + static_cast<int>(q_idx % static_cast<u64>(G));
        const u64 out_row_base = row * SEISMIC_MID_OUT_STRIDE_0 +
                                 static_cast<u64>(qh) * SEISMIC_MID_OUT_STRIDE_1;
#pragma unroll
        for (int n = 0; n < OUT; ++n) {
            const int col0 = 8 * n + 2 * t_lane;
            mid_out.put(out_row_base + static_cast<u64>(col0 + 0) * SEISMIC_MID_OUT_STRIDE_2,
                        o[n][2 * half + 0]);
            mid_out.put(out_row_base + static_cast<u64>(col0 + 1) * SEISMIC_MID_OUT_STRIDE_2,
                        o[n][2 * half + 1]);
        }
        if (t_lane == 0) {
            const u64 st_base = row * SEISMIC_MID_STATS_STRIDE_0 +
                                static_cast<u64>(qh) * SEISMIC_MID_STATS_STRIDE_1;
            const float m_e = (denominator[half] > 0.0f) ? (maximum[half] * LN2) : EMPTY_M;
            mid_stats.put(st_base, m_e);
            mid_stats.put(st_base + SEISMIC_MID_STATS_STRIDE_2, denominator[half]);
        }
    }
}
