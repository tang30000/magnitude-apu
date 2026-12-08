// attention_decode_sandwich_gpu: BF16 GPU-side [Sink | Local | Fresh] attention
// + unscaled prepared_q export + optional CPU wakeup flag for ampome-apu-sandwich.
#define KERNEL_A SEISMIC_ELEMENT_A
#define ATTENTION_SINKS 0
#include "lib/attention/inputs.cuh"
#define ATTENTION_QUERY_GROUP SEISMIC_DIM_G
#define ATTENTION_INTERLEAVED SEISMIC_DIM_I
#define ATTENTION_SEPARATE SEISMIC_DIM_U
#include "lib/attention/attention.cuh"

namespace {

using attention::Act;
using attention::DPL;
using attention::G;
using attention::KV;
using attention::W;
using attention::u64;

constexpr int WARPS = 4;
constexpr int MAX_PARTS = 8;
constexpr int SLICES = 1;
constexpr int H = G;
constexpr int TOKENS = (DPL >= 16 || H >= 8) ? 2 : 4;
constexpr float LN2 = 0.6931471805599453f;
constexpr float EMPTY_M = -1e30f;

}  // namespace

extern "C" __global__ void __launch_bounds__(WARPS * 32)
    attention_decode_sandwich_partial(SEISMIC_KERNEL_PARAMS) {
    const attention::Inputs in = ATTENTION_INPUTS();
    const attention::DenseHistory history{
        SEISMIC_OUT_HISTORY_KEY,
        SEISMIC_OUT_HISTORY_VALUE,
        SEISMIC_HISTORY_KEY_STRIDE_0, SEISMIC_HISTORY_KEY_STRIDE_1,
        SEISMIC_HISTORY_VALUE_STRIDE_0, SEISMIC_HISTORY_VALUE_STRIDE_1,
        SEISMIC_PARAM_SLAB_ROWS};
    float *partials = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    float *statistics = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS));
    const auto prepared_q_out = SEISMIC_OUT_PREPARED_Q;

    const int kv = static_cast<int>(blockIdx.x);
    const int part = static_cast<int>(blockIdx.y);
    const u64 row = static_cast<u64>(blockIdx.z);
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;

    extern __shared__ float shared[];
    float *queries = shared;                  // [G][W]
    float *exchange = queries + G * W;        // [WARPS][W]
    float *warp_stats = exchange + WARPS * W; // [WARPS][H][2]
    float *own = exchange + warp * W;

    const rounding::Rounding trained =
        attention::key_rounding(SEISMIC_DIM_KR != 0, SEISMIC_PARAM_KEY_BLOCK, SEISMIC_PARAM_KEY_ELEMENT,
                                SEISMIC_PARAM_KEY_SCALE, SEISMIC_PARAM_KEY_AMAX_FLOOR);
    const float query_scale = in.scale * attention::LOG2E;
    for (int h = warp; h < G; h += WARPS) {
        float x[DPL];
        attention::prepared_query(in, row, kv * G + h, x, own, lane);
        if (part == 0) {
            const u64 q_off = row * SEISMIC_PREPARED_Q_STRIDE_0 +
                              static_cast<u64>(kv * G + h) * SEISMIC_PREPARED_Q_STRIDE_1 +
                              static_cast<u64>(lane) * DPL * SEISMIC_PREPARED_Q_STRIDE_2;
#pragma unroll
            for (int d = 0; d < DPL; ++d) {
                prepared_q_out.put(q_off + static_cast<u64>(d) * SEISMIC_PREPARED_Q_STRIDE_2, x[d]);
            }
        }
#pragma unroll
        for (int d = 0; d < DPL; ++d) queries[h * W + lane * DPL + d] = x[d] * query_scale;
    }
    if (attention::FRESH && part == 0 && warp == WARPS - 1) {
        float k[DPL];
        attention::prepared_key(in, row, kv, k, own, lane, trained);
        attention::append(in, history, row, kv, k, lane);
    }
    __syncthreads();

    float q[H][DPL];
#pragma unroll
    for (int h = 0; h < H; ++h) element::f32_span(queries + h * W + lane * DPL, q[h]);

    const u64 spans = SEISMIC_DIM_R;
    const long long total = attention::visible_total(in, row, spans, lane);
    const int active_parts = static_cast<int>(gridDim.y);
    const attention::Range partition =
        attention::partition(attention::Range{0, total}, attention::partition_run(total, 1, active_parts), part);
    const attention::Range slice = attention::partition(
        partition, (partition.hi - partition.lo + WARPS - 1) / WARPS, warp);

    attention::Heads<H> state;
    attention::clear(state);

    attention::KeyCursor cursor = attention::KeyCursor::at(in, row, spans, history.slab_rows, slice.lo, lane);
    const unsigned char *key_slab = nullptr;
    const unsigned char *value_slab = nullptr;
    const u64 key_step = history.key_row * Act::bytes;
    const u64 value_step = history.value_row * Act::bytes;
    auto read_history = [&](u64 within, float (&k)[DPL], float (&v)[DPL]) {
        element::span<Act, DPL, true>(key_slab + within * key_step, lane * DPL, k);
        if constexpr (attention::STORED_KEY) {
#pragma unroll
            for (int d = 0; d < DPL; ++d) v[d] = k[d];
        } else {
            element::span<Act, DPL, true>(value_slab + within * value_step, lane * DPL, v);
        }
    };
    auto read = [&](long long position, float (&k)[DPL], float (&v)[DPL]) {
        bool moved;
        const int token = cursor.seek(position, moved);
        if (cursor.historical()) {
            if (moved) {
                key_slab = history.key_slab(cursor.slab, kv);
                value_slab = history.value_slab(cursor.slab, kv);
            }
            read_history(static_cast<unsigned>(token) - cursor.slab_lo, k, v);
        } else {
            attention::prepared_key(in, token, kv, k, own, lane, trained);
            if constexpr (attention::STORED_KEY) {
#pragma unroll
                for (int d = 0; d < DPL; ++d) v[d] = k[d];
            } else {
                attention::fresh_value(in, token, kv, v, lane);
            }
        }
    };
    for (long long position = slice.lo; position < slice.hi; position += TOKENS) {
        const int count = static_cast<int>(min(static_cast<long long>(TOKENS), slice.hi - position));
        float k[TOKENS][DPL];
        float v[TOKENS][DPL];
        read(position, k[0], v[0]);
        if (cursor.historical() && count == TOKENS && position + TOKENS <= cursor.run_end) {
            const u64 first = static_cast<unsigned>(cursor.lo + static_cast<int>(position - cursor.offset)) - cursor.slab_lo;
#pragma unroll
            for (int t = 1; t < TOKENS; ++t) {
                read_history(first + t, k[t], v[t]);
            }
        } else {
#pragma unroll
            for (int t = 1; t < TOKENS; ++t) {
                if (t < count) {
                    read(position + t, k[t], v[t]);
                } else {
#pragma unroll
                    for (int d = 0; d < DPL; ++d) k[t][d] = v[t][d] = 0.0f;
                }
            }
        }
        float score[TOKENS][H];
        attention::scores(q, k, score, lane);
        attention::absorb(state, score, v, count);
    }

    attention::publish<WARPS, MAX_PARTS, SLICES>(state, exchange, warp_stats, partials, statistics, row, kv,
                                                 part, warp, lane, active_parts);
}

extern "C" __global__ void __launch_bounds__(1)
    attention_decode_sandwich_ready(SEISMIC_KERNEL_PARAMS) {
    const unsigned int gen =
        reinterpret_cast<const unsigned int *>(SEISMIC_PTR(SEISMIC_BUFFER_SIGNAL_GEN))[0];
    if (gen != 0u) {
        __threadfence_system();
        volatile unsigned int *flag =
            reinterpret_cast<volatile unsigned int *>(SEISMIC_PTR(SEISMIC_BUFFER_READY_FLAG));
        flag[0] = gen;
    }
}

extern "C" __global__ void __launch_bounds__(W)
    attention_decode_sandwich_reduce(SEISMIC_KERNEL_PARAMS) {
    const int query_head = static_cast<int>(blockIdx.x);
    const u64 row = static_cast<u64>(blockIdx.y);
    const int column = static_cast<int>(threadIdx.x);
    const int active_parts = (SEISMIC_DIM_M <= 8) ? MAX_PARTS : 1;

    const float *partials = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    const float *statistics = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS));
    const auto gpu_out = SEISMIC_OUT_GPU_OUT;
    const auto gpu_stats = SEISMIC_OUT_GPU_STATS;

    const u64 first = (row * KV * G + query_head) * active_parts;

    __shared__ float shared_weights[MAX_PARTS];
    __shared__ float shared_max_e;
    __shared__ float shared_denom;

    if (column < 32) {
        float denominator = 0.0f;
        const float maximum = attention::merge_weights<MAX_PARTS>(
            statistics + first * 2, shared_weights, denominator, column, active_parts);
        if (column == 0) {
            shared_max_e = (denominator > 0.0f) ? (maximum * LN2) : EMPTY_M;
            shared_denom = denominator;
        }
    }
    __syncthreads();

    float accumulator = 0.0f;
    if (shared_denom > 0.0f) {
        const float *values = partials + first * W + column;
        for (int p = 0; p < active_parts; ++p) {
            const float weight = shared_weights[p];
            if (weight > 0.0f) {
                accumulator = __fmaf_rn(weight, values[static_cast<u64>(p) * W], accumulator);
            }
        }
    }

    gpu_out.put(row * SEISMIC_GPU_OUT_STRIDE_0 +
                static_cast<u64>(query_head) * SEISMIC_GPU_OUT_STRIDE_1 +
                static_cast<u64>(column) * SEISMIC_GPU_OUT_STRIDE_2,
                accumulator);

    if (column == 0) {
        const u64 st_off = row * SEISMIC_GPU_STATS_STRIDE_0 +
                           static_cast<u64>(query_head) * SEISMIC_GPU_STATS_STRIDE_1;
        gpu_stats.put(st_off, shared_max_e);
        gpu_stats.put(st_off + SEISMIC_GPU_STATS_STRIDE_2, shared_denom);
    }
}

// ---------------------------------------------------------------------------
// Prefill path (M > 8): SM80+ BF16 Tensor-Core MMA FlashAttention over
// `[Sink | Local | Chained | Fresh]` BF16 slabs + `prepared_q` export.

namespace {

constexpr int PREFILL_WARPS = 4;
constexpr int PREFILL_THREADS = PREFILL_WARPS * 32;
constexpr int PREFILL_BM = PREFILL_WARPS * 16;  // 64 (row, g) queries per CTA
constexpr int PREFILL_KEYS = 32;                // 32 keys per tile
constexpr int PREFILL_CHUNKS = 128 / 8;         // 16 16-byte BF16 chunks (W == 128)
constexpr int PREFILL_OUT = 128 / 8;            // 16 8-col output fragments

__device__ __forceinline__ attention::u32 sandwich_swizzled16(int row, int chunk) {
    return static_cast<attention::u32>(row * PREFILL_CHUNKS + (chunk ^ (row & 7))) * 16u;
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256)
    attention_prefill_sandwich_prepare(SEISMIC_KERNEL_PARAMS) {
    const attention::Inputs in = ATTENTION_INPUTS();
    const attention::DenseHistory history{
        SEISMIC_OUT_HISTORY_KEY,
        SEISMIC_OUT_HISTORY_VALUE,
        SEISMIC_HISTORY_KEY_STRIDE_0, SEISMIC_HISTORY_KEY_STRIDE_1,
        SEISMIC_HISTORY_VALUE_STRIDE_0, SEISMIC_HISTORY_VALUE_STRIDE_1,
        SEISMIC_PARAM_SLAB_ROWS};
    const auto prepared_q_out = SEISMIC_OUT_PREPARED_Q;
    attention::u16 *fresh_keys =
        reinterpret_cast<attention::u16 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_FRESH_KEYS));
    attention::u16 *fresh_values =
        reinterpret_cast<attention::u16 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_FRESH_VALUES));

    __shared__ float exchange[attention::head_layout::NEEDS_EXCHANGE ? 8 * W : 1];
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    float *own = attention::head_layout::NEEDS_EXCHANGE ? (exchange + warp * W) : exchange;

    const u64 item = static_cast<u64>(blockIdx.x) * 8ull + static_cast<u64>(warp);
    constexpr u64 heads = static_cast<u64>(KV * (G + 1));
    if (item >= SEISMIC_DIM_M * heads) return;

    const u64 row = item / heads;
    const int head = static_cast<int>(item % heads);

    if (head < KV * G) {
        float x[DPL];
        attention::prepared_query(in, row, head, x, own, lane);
        const u64 q_off = row * SEISMIC_PREPARED_Q_STRIDE_0 +
                          static_cast<u64>(head) * SEISMIC_PREPARED_Q_STRIDE_1 +
                          static_cast<u64>(lane) * DPL * SEISMIC_PREPARED_Q_STRIDE_2;
#pragma unroll
        for (int d = 0; d < DPL; ++d) {
            prepared_q_out.put(q_off + static_cast<u64>(d) * SEISMIC_PREPARED_Q_STRIDE_2, x[d]);
        }
        return;
    }

    if (!attention::FRESH) return;
    const int kv = head - KV * G;
    const rounding::Rounding trained =
        attention::key_rounding(SEISMIC_DIM_KR != 0, SEISMIC_PARAM_KEY_BLOCK, SEISMIC_PARAM_KEY_ELEMENT,
                                SEISMIC_PARAM_KEY_SCALE, SEISMIC_PARAM_KEY_AMAX_FLOOR);
    float k[DPL];
    float v[DPL];
    attention::prepared_key(in, row, kv, k, own, lane, trained);
    if constexpr (attention::STORED_KEY) {
#pragma unroll
        for (int d = 0; d < DPL; ++d) v[d] = k[d];
    } else {
        attention::fresh_value(in, row, kv, v, lane);
    }
    const int dst = ATTENTION_DESTINATION(in, row);
    if (dst >= 0) {
        history.append(dst, kv, k, v, lane);
    }

    const u64 at = (row * static_cast<u64>(KV) + static_cast<u64>(kv)) * static_cast<u64>(W) +
                   static_cast<u64>(lane * DPL);
    if constexpr (DPL == 4) {
        *reinterpret_cast<uint2 *>(fresh_keys + at) =
            make_uint2(seismic_pack_bf16x2(k[0], k[1]), seismic_pack_bf16x2(k[2], k[3]));
        *reinterpret_cast<uint2 *>(fresh_values + at) =
            make_uint2(seismic_pack_bf16x2(v[0], v[1]), seismic_pack_bf16x2(v[2], v[3]));
    } else {
#pragma unroll
        for (int d = 0; d < DPL; ++d) {
            fresh_keys[at + d] = seismic_f32_to_bf16(k[d]);
            fresh_values[at + d] = seismic_f32_to_bf16(v[d]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(PREFILL_THREADS)
    attention_prefill_sandwich_attend(SEISMIC_KERNEL_PARAMS) {
    static_assert(W == 128, "Sandwich MMA prefill requires W == 128");
    const attention::Inputs in = ATTENTION_INPUTS();
    const attention::DenseHistory history{
        SEISMIC_OUT_HISTORY_KEY,
        SEISMIC_OUT_HISTORY_VALUE,
        SEISMIC_HISTORY_KEY_STRIDE_0, SEISMIC_HISTORY_KEY_STRIDE_1,
        SEISMIC_HISTORY_VALUE_STRIDE_0, SEISMIC_HISTORY_VALUE_STRIDE_1,
        SEISMIC_PARAM_SLAB_ROWS};
    const attention::DenseReads history_reads = history.reads();

    const int kv = static_cast<int>(blockIdx.x);
    const u64 q_block = static_cast<u64>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / 32;
    const int lane = tid % 32;

    const u64 m_rows = SEISMIC_DIM_M;
    const u64 total_queries = m_rows * static_cast<u64>(G);
    const u64 q_base_idx = q_block * static_cast<u64>(PREFILL_BM);
    if (q_base_idx >= total_queries) return;

    extern __shared__ uint4 sh_mem_vec[];
    attention::u8 *sh_mem = reinterpret_cast<attention::u8 *>(sh_mem_vec);
    attention::u8 *q_tile = sh_mem;  // [64][128] bf16 = 16384 bytes
    int *span_table = reinterpret_cast<int *>(sh_mem + 16384);  // [R + 1][4]

    // Build union & common interval table across tokens covered by this CTA.
    const u64 spans = SEISMIC_DIM_R;
    const int last_span = attention::FRESH ? static_cast<int>(spans) : (static_cast<int>(spans) - 1);
    const u64 first_tok = q_base_idx / static_cast<u64>(G);
    const u64 last_q_idx = min(q_base_idx + static_cast<u64>(PREFILL_BM), total_queries) - 1ull;
    const u64 last_tok_excl = (last_q_idx / static_cast<u64>(G)) + 1ull;

    for (int s_idx = tid; s_idx <= last_span; s_idx += PREFILL_THREADS) {
        int union_lo = 0x7fffffff, union_hi = -0x7fffffff;
        int common_lo = -0x7fffffff, common_hi = 0x7fffffff;
        for (u64 tok = first_tok; tok < last_tok_excl; ++tok) {
            const attention::Span sp = attention::span(in, tok, static_cast<u64>(s_idx), spans);
            common_lo = max(common_lo, sp.lo);
            common_hi = min(common_hi, sp.hi);
            if (sp.hi > sp.lo && sp.lo >= 0) {
                union_lo = min(union_lo, sp.lo);
                union_hi = max(union_hi, sp.hi);
            }
        }
        if (union_hi <= union_lo) {
            union_lo = union_hi = 0;
        }
        span_table[s_idx * 4 + 0] = union_lo;
        span_table[s_idx * 4 + 1] = union_hi;
        span_table[s_idx * 4 + 2] = common_lo;
        span_table[s_idx * 4 + 3] = common_hi;
    }

    // Stage 64 x 128 queries from `prepared_q` into swizzled BF16 `q_tile`.
    const float *prepared_q = reinterpret_cast<const float *>(SEISMIC_OUT_PREPARED_Q.stored());
    for (int idx = tid; idx < PREFILL_BM * PREFILL_CHUNKS; idx += PREFILL_THREADS) {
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
        *reinterpret_cast<uint4 *>(q_tile + sandwich_swizzled16(m_row, chunk)) = packed;
    }
    __syncthreads();

    attention::u32 qa[8][4];
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int r = warp * 16 + (lane % 8) + 8 * ((lane / 8) % 2);
        seismic_ldmatrix_x4(qa[step], q_tile + sandwich_swizzled16(r, 2 * step + lane / 16));
    }
    __syncthreads();

    attention::u8 *k_tile = sh_mem;
    attention::u8 *v_tile = sh_mem + PREFILL_KEYS * PREFILL_CHUNKS * 16;
    const attention::u8 *fresh_keys_bytes =
        reinterpret_cast<const attention::u8 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_FRESH_KEYS));
    const attention::u8 *fresh_values_bytes =
        reinterpret_cast<const attention::u8 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_FRESH_VALUES));

    const int g_lane = lane / 4;
    const int t_lane = lane % 4;
    const u64 q_idx_a = q_base_idx + static_cast<u64>(warp * 16 + g_lane);
    const u64 q_idx_b = q_base_idx + static_cast<u64>(warp * 16 + g_lane + 8);
    const bool valid_a = q_idx_a < total_queries;
    const bool valid_b = q_idx_b < total_queries;
    const u64 token_a = valid_a ? (q_idx_a / static_cast<u64>(G)) : 0ull;
    const u64 token_b = valid_b ? (q_idx_b / static_cast<u64>(G)) : 0ull;

    const float query_scale = in.scale * attention::LOG2E;
    const float NEG_INF = -__int_as_float(0x7f800000);

    float o[PREFILL_OUT][4];
#pragma unroll
    for (int n = 0; n < PREFILL_OUT; ++n) {
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    }
    float maximum[2] = {NEG_INF, NEG_INF};
    float denominator[2] = {0.0f, 0.0f};

    for (int s_idx = 0; s_idx <= last_span; ++s_idx) {
        const int u_lo = span_table[s_idx * 4 + 0];
        const int u_hi = span_table[s_idx * 4 + 1];
        if (u_hi <= u_lo) continue;
        const int c_lo = span_table[s_idx * 4 + 2];
        const int c_hi = span_table[s_idx * 4 + 3];
        const bool is_fresh = (static_cast<u64>(s_idx) == spans);

        const attention::Span interval_a =
            valid_a ? attention::span(in, token_a, static_cast<u64>(s_idx), spans) : attention::Span{0, 0};
        const attention::Span interval_b =
            valid_b ? attention::span(in, token_b, static_cast<u64>(s_idx), spans) : attention::Span{0, 0};

        for (int key0 = u_lo; key0 < u_hi; key0 += PREFILL_KEYS) {
            // Stage 32 x 128 K and V rows into swizzled BF16 `k_tile` and `v_tile`
            // (512 16-byte chunks across 128 threads = 4 chunks/thread).
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = tid + iter * PREFILL_THREADS;
                const int kr = idx >> 4;
                const int chunk = idx & 15;
                const int tok = key0 + kr;
                uint4 k_packed = make_uint4(0u, 0u, 0u, 0u);
                uint4 v_packed = make_uint4(0u, 0u, 0u, 0u);
                if (tok < u_hi) {
                    if (!is_fresh) {
                        const attention::u8 *kp = history_reads.key_vector(tok, kv);
                        const attention::u8 *vp = history_reads.value_vector(tok, kv);
                        if constexpr (ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16) {
                            k_packed = *reinterpret_cast<const uint4 *>(kp + chunk * 16);
                            v_packed = *reinterpret_cast<const uint4 *>(vp + chunk * 16);
                        } else {
                            float kv8[8], vv8[8];
                            element::span<Act, 8, true>(kp, chunk * 8, kv8);
                            element::span<Act, 8, true>(vp, chunk * 8, vv8);
                            k_packed = make_uint4(
                                seismic_pack_bf16x2(kv8[0], kv8[1]),
                                seismic_pack_bf16x2(kv8[2], kv8[3]),
                                seismic_pack_bf16x2(kv8[4], kv8[5]),
                                seismic_pack_bf16x2(kv8[6], kv8[7]));
                            v_packed = make_uint4(
                                seismic_pack_bf16x2(vv8[0], vv8[1]),
                                seismic_pack_bf16x2(vv8[2], vv8[3]),
                                seismic_pack_bf16x2(vv8[4], vv8[5]),
                                seismic_pack_bf16x2(vv8[6], vv8[7]));
                        }
                    } else {
                        const u64 base_bytes =
                            (static_cast<u64>(tok) * static_cast<u64>(KV) + static_cast<u64>(kv)) *
                                static_cast<u64>(W * 2) +
                            static_cast<u64>(chunk * 16);
                        k_packed = *reinterpret_cast<const uint4 *>(fresh_keys_bytes + base_bytes);
                        v_packed = *reinterpret_cast<const uint4 *>(fresh_values_bytes + base_bytes);
                    }
                }
                *reinterpret_cast<uint4 *>(k_tile + sandwich_swizzled16(kr, chunk)) = k_packed;
                *reinterpret_cast<uint4 *>(v_tile + sandwich_swizzled16(kr, chunk)) = v_packed;
            }
            __syncthreads();

            float s[PREFILL_KEYS / 8][4];
#pragma unroll
            for (int n = 0; n < PREFILL_KEYS / 8; ++n) {
                s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            }
#pragma unroll
            for (int step = 0; step < 8; ++step) {
#pragma unroll
                for (int n = 0; n < PREFILL_KEYS / 8; n += 2) {
                    attention::u32 b4[4];
                    const int kr = 8 * (n + lane / 16) + (lane % 8);
                    const int kc = 2 * step + (lane / 8) % 2;
                    seismic_ldmatrix_x4(b4, k_tile + sandwich_swizzled16(kr, kc));
                    const attention::u32 b0[2] = {b4[0], b4[1]};
                    const attention::u32 b1[2] = {b4[2], b4[3]};
                    seismic_mma_m16n8k16_bf16(s[n], qa[step], b0);
                    seismic_mma_m16n8k16_bf16(s[n + 1], qa[step], b1);
                }
            }

            const bool full = (key0 >= c_lo) && (key0 + PREFILL_KEYS <= c_hi);
#pragma unroll
            for (int n = 0; n < PREFILL_KEYS / 8; ++n) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    s[n][e] *= query_scale;
                    if (!full) {
                        const int key_tok = key0 + 8 * n + 2 * t_lane + (e & 1);
                        const attention::Span &iv = (e < 2) ? interval_a : interval_b;
                        if (key_tok < iv.lo || key_tok >= iv.hi) {
                            s[n][e] = NEG_INF;
                        }
                    }
                }
            }

            float carry[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float row_max = maximum[half];
#pragma unroll
                for (int n = 0; n < PREFILL_KEYS / 8; ++n) {
                    row_max = fmaxf(row_max, fmaxf(s[n][2 * half], s[n][2 * half + 1]));
                }
                row_max = fmaxf(row_max, seismic_shfl_xor_f32(row_max, 1));
                row_max = fmaxf(row_max, seismic_shfl_xor_f32(row_max, 2));
                const float base = (row_max == NEG_INF) ? 0.0f : row_max;
                carry[half] =
                    (maximum[half] == NEG_INF) ? 0.0f : seismic_ex2_approx(maximum[half] - base);
                maximum[half] = row_max;
                float sum = 0.0f;
#pragma unroll
                for (int n = 0; n < PREFILL_KEYS / 8; ++n) {
                    s[n][2 * half] =
                        (s[n][2 * half] == NEG_INF) ? 0.0f : seismic_ex2_approx(s[n][2 * half] - base);
                    s[n][2 * half + 1] =
                        (s[n][2 * half + 1] == NEG_INF) ? 0.0f : seismic_ex2_approx(s[n][2 * half + 1] - base);
                    sum += s[n][2 * half] + s[n][2 * half + 1];
                }
                denominator[half] = __fmaf_rn(denominator[half], carry[half], sum);
            }

#pragma unroll
            for (int n = 0; n < PREFILL_OUT; ++n) {
                o[n][0] *= carry[0];
                o[n][1] *= carry[0];
                o[n][2] *= carry[1];
                o[n][3] *= carry[1];
            }

#pragma unroll
            for (int step = 0; step < PREFILL_KEYS / 16; ++step) {
                const attention::u32 p[4] = {
                    seismic_pack_bf16x2(s[2 * step][0], s[2 * step][1]),
                    seismic_pack_bf16x2(s[2 * step][2], s[2 * step][3]),
                    seismic_pack_bf16x2(s[2 * step + 1][0], s[2 * step + 1][1]),
                    seismic_pack_bf16x2(s[2 * step + 1][2], s[2 * step + 1][3]),
                };
#pragma unroll
                for (int n = 0; n < PREFILL_OUT; n += 2) {
                    attention::u32 b4[4];
                    const int vr = 16 * step + (lane % 8) + 8 * ((lane / 8) % 2);
                    const int vc = n + lane / 16;
                    seismic_ldmatrix_x4_trans(b4, v_tile + sandwich_swizzled16(vr, vc));
                    const attention::u32 b0[2] = {b4[0], b4[1]};
                    const attention::u32 b1[2] = {b4[2], b4[3]};
                    seismic_mma_m16n8k16_bf16(o[n], p, b0);
                    seismic_mma_m16n8k16_bf16(o[n + 1], p, b1);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float l = denominator[half];
        l += seismic_shfl_xor_f32(l, 1);
        l += seismic_shfl_xor_f32(l, 2);
        denominator[half] = l;
    }

    const auto gpu_out = SEISMIC_OUT_GPU_OUT;
    const auto gpu_stats = SEISMIC_OUT_GPU_STATS;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (!(half == 0 ? valid_a : valid_b)) continue;
        const u64 q_idx = (half == 0) ? q_idx_a : q_idx_b;
        const u64 row = q_idx / static_cast<u64>(G);
        const int qh = kv * G + static_cast<int>(q_idx % static_cast<u64>(G));
        const u64 out_row_base = row * SEISMIC_GPU_OUT_STRIDE_0 +
                                 static_cast<u64>(qh) * SEISMIC_GPU_OUT_STRIDE_1;
#pragma unroll
        for (int n = 0; n < PREFILL_OUT; ++n) {
            const int col0 = 8 * n + 2 * t_lane;
            gpu_out.put(out_row_base + static_cast<u64>(col0 + 0) * SEISMIC_GPU_OUT_STRIDE_2,
                        o[n][2 * half + 0]);
            gpu_out.put(out_row_base + static_cast<u64>(col0 + 1) * SEISMIC_GPU_OUT_STRIDE_2,
                        o[n][2 * half + 1]);
        }
        if (t_lane == 0) {
            const u64 st_base = row * SEISMIC_GPU_STATS_STRIDE_0 +
                                static_cast<u64>(qh) * SEISMIC_GPU_STATS_STRIDE_1;
            const float m_e = (denominator[half] > 0.0f) ? (maximum[half] * LN2) : EMPTY_M;
            gpu_stats.put(st_base, m_e);
            gpu_stats.put(st_base + SEISMIC_GPU_STATS_STRIDE_2, denominator[half]);
        }
    }
}
