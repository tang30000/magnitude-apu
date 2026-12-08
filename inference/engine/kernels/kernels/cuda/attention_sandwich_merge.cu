// attention_sandwich_merge: exact natural-log online-softmax merge of GPU [Sink|Local|Fresh]
// state and host/GPU Split-Half INT4 middle state, followed by optional sink logits and output gate.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"

namespace {

using element::u64;
typedef activation::Act Act;

constexpr int W = static_cast<int>(SEISMIC_DIM_W);
constexpr int I = static_cast<int>(SEISMIC_DIM_I);
constexpr int U = static_cast<int>(SEISMIC_DIM_U);
constexpr int U_SAFE = (U > 0) ? U : 1;
constexpr bool SINKS = SEISMIC_DIM_SK != 0;

}  // namespace

extern "C" __global__ void __launch_bounds__(W)
    attention_sandwich_merge(SEISMIC_KERNEL_PARAMS) {
    const int query_head = static_cast<int>(blockIdx.x);
    const u64 row = static_cast<u64>(blockIdx.y);
    const int column = static_cast<int>(threadIdx.x);
    const bool softplus = SEISMIC_PARAM_GATE_FUNCTION != 0;

    const float *gpu_stats = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_GPU_STATS));
    const float *mid_stats = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MID_STATS));

    const u64 g_st_off = row * SEISMIC_GPU_STATS_STRIDE_0 +
                         static_cast<u64>(query_head) * SEISMIC_GPU_STATS_STRIDE_1;
    const float m_gpu = gpu_stats[g_st_off];
    const float l_gpu = gpu_stats[g_st_off + SEISMIC_GPU_STATS_STRIDE_2];

    const u64 m_st_off = row * SEISMIC_MID_STATS_STRIDE_0 +
                         static_cast<u64>(query_head) * SEISMIC_MID_STATS_STRIDE_1;
    const float m_mid = mid_stats[m_st_off];
    const float l_mid = mid_stats[m_st_off + SEISMIC_MID_STATS_STRIDE_2];

    const bool has_gpu = l_gpu > 0.0f;
    const bool has_mid = l_mid > 0.0f;

    float normalized = 0.0f;
    if (has_gpu || has_mid) {
        float m = -1e30f;
        if (has_gpu) m = fmaxf(m, m_gpu);
        if (has_mid) m = fmaxf(m, m_mid);

        const float w_gpu = has_gpu ? expf(m_gpu - m) : 0.0f;
        const float w_mid = has_mid ? expf(m_mid - m) : 0.0f;
        float l_tot = l_gpu * w_gpu + l_mid * w_mid;
        if constexpr (SINKS) {
            const float *sinks = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SINKS));
            const float sink = sinks[static_cast<u64>(query_head) * SEISMIC_SINKS_STRIDE_1];
            l_tot += expf(sink - m);
        }

        const float *gpu_out = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_GPU_OUT));
        const float *mid_out = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MID_OUT));
        const float o_gpu = has_gpu
            ? gpu_out[row * SEISMIC_GPU_OUT_STRIDE_0 +
                      static_cast<u64>(query_head) * SEISMIC_GPU_OUT_STRIDE_1 +
                      static_cast<u64>(column) * SEISMIC_GPU_OUT_STRIDE_2]
            : 0.0f;
        const float o_mid = has_mid
            ? mid_out[row * SEISMIC_MID_OUT_STRIDE_0 +
                      static_cast<u64>(query_head) * SEISMIC_MID_OUT_STRIDE_1 +
                      static_cast<u64>(column) * SEISMIC_MID_OUT_STRIDE_2]
            : 0.0f;

        normalized = (w_gpu * o_gpu + w_mid * o_mid) / fmaxf(l_tot, 1e-30f);
    }

    float attended = normalized;
    if constexpr (I > 0) {
        const float gate_val = element::at<Act>(
            SEISMIC_PTR(SEISMIC_BUFFER_QUERY),
            row * SEISMIC_QUERY_STRIDE_0 + static_cast<u64>(query_head) * SEISMIC_QUERY_STRIDE_1 +
                static_cast<u64>(W + column) * SEISMIC_QUERY_STRIDE_2);
        attended = softplus
            ? normalized * (fmaxf(gate_val, 0.0f) + logf(1.0f + expf(-fabsf(gate_val))))
            : normalized / (1.0f + expf(-gate_val));
    } else if constexpr (U > 0) {
        const float gate_val = element::at<Act>(
            SEISMIC_PTR(SEISMIC_BUFFER_GATE),
            row * SEISMIC_GATE_STRIDE_0 + static_cast<u64>(query_head) * SEISMIC_GATE_STRIDE_1 +
                static_cast<u64>(column % U_SAFE) * SEISMIC_GATE_STRIDE_2);
        attended = softplus
            ? normalized * (fmaxf(gate_val, 0.0f) + logf(1.0f + expf(-fabsf(gate_val))))
            : normalized / (1.0f + expf(-gate_val));
    } else {
        (void)softplus;
    }
    SEISMIC_RESULT_0_OUT.put(row * SEISMIC_RESULT_0_STRIDE_0 +
                                 static_cast<u64>(query_head) * SEISMIC_RESULT_0_STRIDE_1 +
                                 static_cast<u64>(column) * SEISMIC_RESULT_0_STRIDE_2,
                             attended);
}
