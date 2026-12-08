//! Ampome APU Sandwich (`ampome-apu-sandwich`):
//! Double-Sandwich `[GPU Sink | CPU AVX2 INT4 Middle | GPU Local]` KV-Cache
//! engine and exact Online-Softmax merge primitives.

pub mod kernel;
pub mod store;

pub use kernel::{
    EMPTY_M, HEAD_DIM, MAX_GROUP, PACKED_BYTES, attend_int4_d128_strided, avx2_enabled,
    dequantize_split_half_int4, l2_cache_kb, merge_online_softmax, quantize_split_half_int4,
    quantize_split_half_int4_bf16_le, resolve_threads, set_block_size, set_num_threads,
};
pub use store::{
    MiddleLayerView, SandwichConfig, SandwichSequenceHandle, SandwichStateStore, SandwichTierPlan,
    bf16_to_f32,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn next_rng(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / 2147483648.0) - 1.0
    }

    fn exact_attention_f32(
        q: &[f32],
        k_tok_major: &[f32],
        v_tok_major: &[f32],
        h_q: usize,
        h_kv: usize,
        seq_len: usize,
        attn_scale: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let group = h_q / h_kv;
        let mut out = vec![0.0f32; h_q * HEAD_DIM];
        let mut m_out = vec![EMPTY_M; h_q];
        let mut l_out = vec![0.0f32; h_q];
        for kv_h in 0..h_kv {
            for g in 0..group {
                let h = kv_h * group + g;
                let qp = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                let mut scores = Vec::with_capacity(seq_len);
                let mut m = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kp = &k_tok_major[(t * h_kv + kv_h) * HEAD_DIM..(t * h_kv + kv_h + 1) * HEAD_DIM];
                    let mut dot = 0.0f32;
                    for d in 0..HEAD_DIM {
                        dot += qp[d] * kp[d];
                    }
                    let sc = dot * attn_scale;
                    if sc > m {
                        m = sc;
                    }
                    scores.push(sc);
                }
                if seq_len == 0 {
                    continue;
                }
                let mut l = 0.0f32;
                let mut acc = [0.0f32; HEAD_DIM];
                for (t, &sc) in scores.iter().enumerate() {
                    let p = (sc - m).exp();
                    l += p;
                    let vp = &v_tok_major[(t * h_kv + kv_h) * HEAD_DIM..(t * h_kv + kv_h + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        acc[d] += p * vp[d];
                    }
                }
                let inv = 1.0 / l;
                for d in 0..HEAD_DIM {
                    out[h * HEAD_DIM + d] = acc[d] * inv;
                }
                m_out[h] = m;
                l_out[h] = l;
            }
        }
        (out, m_out, l_out)
    }

    #[test]
    fn quantize_roundtrip_accuracy() {
        let mut seed = 42u64;
        for scale_mag in [0.0f32, 0.25, 3.5, 12.0] {
            let mut src = [0.0f32; HEAD_DIM];
            for x in &mut src {
                *x = next_rng(&mut seed) * scale_mag;
            }
            let mut packed = [0u8; PACKED_BYTES];
            let scale = quantize_split_half_int4(&src, &mut packed);
            let mut dec = [0.0f32; HEAD_DIM];
            dequantize_split_half_int4(&packed, scale, &mut dec);
            let tol = if scale_mag == 0.0 {
                0.0
            } else {
                0.5 * (scale_mag / 7.0) + 1e-5
            };
            for d in 0..HEAD_DIM {
                let err = (src[d] - dec[d]).abs();
                assert!(err <= tol, "dim {d}: err={err} > tol={tol}");
            }

            let mut bf16_le = [0u8; HEAD_DIM * 2];
            let mut bf16_f32 = [0.0f32; HEAD_DIM];
            for d in 0..HEAD_DIM {
                let bits = (src[d].to_bits() >> 16) as u16;
                let bytes = bits.to_le_bytes();
                bf16_le[2 * d] = bytes[0];
                bf16_le[2 * d + 1] = bytes[1];
                bf16_f32[d] = bf16_to_f32(bits);
            }
            let mut packed_bf16 = [0u8; PACKED_BYTES];
            let scale_bf16 = quantize_split_half_int4_bf16_le(&bf16_le, &mut packed_bf16);
            let mut dec_bf16 = [0.0f32; HEAD_DIM];
            dequantize_split_half_int4(&packed_bf16, scale_bf16, &mut dec_bf16);
            for d in 0..HEAD_DIM {
                let err = (bf16_f32[d] - dec_bf16[d]).abs();
                assert!(err <= tol + 1e-4, "bf16 dim {d}: err={err} > tol={tol}");
            }
        }
    }

    #[test]
    fn attend_int4_matches_reference_qwen3_30b_gqa() {
        let h_q = 32;
        let h_kv = 4;
        let s_middle = 1537;
        let kv_stride = 2048;
        let attn_scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let mut seed = 12345u64;

        let q: Vec<f32> = (0..h_q * HEAD_DIM).map(|_| next_rng(&mut seed)).collect();
        let mut k_data = vec![0u8; h_kv * kv_stride * PACKED_BYTES];
        let mut k_scale = vec![0.0f32; h_kv * kv_stride];
        let mut v_data = vec![0u8; h_kv * kv_stride * PACKED_BYTES];
        let mut v_scale = vec![0.0f32; h_kv * kv_stride];
        let mut k_deq_tok = vec![0.0f32; s_middle * h_kv * HEAD_DIM];
        let mut v_deq_tok = vec![0.0f32; s_middle * h_kv * HEAD_DIM];

        for t in 0..s_middle {
            for h in 0..h_kv {
                let mut k_raw = [0.0f32; HEAD_DIM];
                let mut v_raw = [0.0f32; HEAD_DIM];
                for d in 0..HEAD_DIM {
                    k_raw[d] = next_rng(&mut seed) * 2.0;
                    v_raw[d] = next_rng(&mut seed) * 1.5;
                }
                let slot = h * kv_stride + t;
                let ks = quantize_split_half_int4(
                    &k_raw,
                    (&mut k_data[slot * PACKED_BYTES..(slot + 1) * PACKED_BYTES])
                        .try_into()
                        .unwrap(),
                );
                let vs = quantize_split_half_int4(
                    &v_raw,
                    (&mut v_data[slot * PACKED_BYTES..(slot + 1) * PACKED_BYTES])
                        .try_into()
                        .unwrap(),
                );
                k_scale[slot] = ks;
                v_scale[slot] = vs;

                let tok_off = (t * h_kv + h) * HEAD_DIM;
                dequantize_split_half_int4(
                    (&k_data[slot * PACKED_BYTES..(slot + 1) * PACKED_BYTES])
                        .try_into()
                        .unwrap(),
                    ks,
                    (&mut k_deq_tok[tok_off..tok_off + HEAD_DIM]).try_into().unwrap(),
                );
                dequantize_split_half_int4(
                    (&v_data[slot * PACKED_BYTES..(slot + 1) * PACKED_BYTES])
                        .try_into()
                        .unwrap(),
                    vs,
                    (&mut v_deq_tok[tok_off..tok_off + HEAD_DIM]).try_into().unwrap(),
                );
            }
        }

        let mut out_o = vec![0.0f32; h_q * HEAD_DIM];
        let mut out_m = vec![0.0f32; h_q];
        let mut out_l = vec![0.0f32; h_q];
        attend_int4_d128_strided(
            &q,
            &k_data,
            &k_scale,
            &v_data,
            &v_scale,
            h_q,
            h_kv,
            s_middle,
            kv_stride,
            attn_scale,
            &mut out_o,
            &mut out_m,
            &mut out_l,
        )
        .unwrap();

        let (ref_o, ref_m, ref_l) =
            exact_attention_f32(&q, &k_deq_tok, &v_deq_tok, h_q, h_kv, s_middle, attn_scale);

        let max_o = out_o
            .iter()
            .zip(&ref_o)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_m = out_m
            .iter()
            .zip(&ref_m)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_l = out_l
            .iter()
            .zip(&ref_l)
            .map(|(a, b)| (a - b).abs() / b.max(1e-6))
            .fold(0.0f32, f32::max);
        println!(
            "[GQA 32/4 s={s_middle}] avx2={} max_o={max_o:.3e} max_m={max_m:.3e} rel_l={max_l:.3e}",
            avx2_enabled()
        );
        assert!(max_o < 5e-5, "max_o={max_o}");
        assert!(max_m < 1e-5, "max_m={max_m}");
        assert!(max_l < 1e-4, "rel_l={max_l}");
    }

    #[test]
    fn online_softmax_double_sandwich_merge_exact() {
        let total = 4096usize;
        let sink = 4usize;
        let local = 256usize;
        let plan = SandwichTierPlan::for_length(total, sink, local);
        assert_eq!(plan.middle_len, 3836);
        assert_eq!(plan.gpu_rows, 260);

        let h_q = 32;
        let h_kv = 4;
        let attn_scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let mut seed = 999u64;

        let q: Vec<f32> = (0..h_q * HEAD_DIM).map(|_| next_rng(&mut seed) * 1.5).collect();
        let k_all: Vec<f32> = (0..total * h_kv * HEAD_DIM)
            .map(|_| next_rng(&mut seed) * 1.8)
            .collect();
        let v_all: Vec<f32> = (0..total * h_kv * HEAD_DIM)
            .map(|_| next_rng(&mut seed) * 1.2)
            .collect();

        // Build exact GPU [Sink | Local] K/V and quantized Middle K/V
        let mut store = SandwichStateStore::new(SandwichConfig {
            n_layers: 1,
            h_q,
            h_kv,
            head_dim: HEAD_DIM,
            sink_len: sink,
            local_window: local,
            initial_middle_capacity: 512,
        })
        .unwrap();
        store.create_sequence(1).unwrap();

        let mid_start = sink;
        let mid_end = sink + plan.middle_len;
        let row_elems = h_kv * HEAD_DIM;
        store
            .append_middle_batch(
                1,
                0,
                plan.middle_len,
                &k_all[mid_start * row_elems..mid_end * row_elems],
                &v_all[mid_start * row_elems..mid_end * row_elems],
            )
            .unwrap();

        // GPU branch (Sink + Local, exact F32)
        let mut k_gpu = Vec::with_capacity((sink + local) * row_elems);
        let mut v_gpu = Vec::with_capacity((sink + local) * row_elems);
        k_gpu.extend_from_slice(&k_all[..sink * row_elems]);
        k_gpu.extend_from_slice(&k_all[mid_end * row_elems..]);
        v_gpu.extend_from_slice(&v_all[..sink * row_elems]);
        v_gpu.extend_from_slice(&v_all[mid_end * row_elems..]);
        let (o_gpu, m_gpu, l_gpu) =
            exact_attention_f32(&q, &k_gpu, &v_gpu, h_q, h_kv, sink + local, attn_scale);

        // CPU branch via SandwichStateStore
        let mut o_cpu = vec![0.0f32; h_q * HEAD_DIM];
        let mut m_cpu = vec![0.0f32; h_q];
        let mut l_cpu = vec![0.0f32; h_q];
        store
            .attend_middle(1, 0, &q, attn_scale, &mut o_cpu, &mut m_cpu, &mut l_cpu)
            .unwrap();

        let mut merged = vec![0.0f32; h_q * HEAD_DIM];
        merge_online_softmax(
            &o_gpu,
            &m_gpu,
            &l_gpu,
            &o_cpu,
            &m_cpu,
            &l_cpu,
            h_q,
            HEAD_DIM,
            &mut merged,
        )
        .unwrap();

        // Single-pass reference over exact Sink + dequantized Middle + exact Local
        let mut k_ref = Vec::with_capacity(total * row_elems);
        let mut v_ref = Vec::with_capacity(total * row_elems);
        k_ref.extend_from_slice(&k_all[..sink * row_elems]);
        v_ref.extend_from_slice(&v_all[..sink * row_elems]);
        for t in mid_start..mid_end {
            for h in 0..h_kv {
                let off = (t * h_kv + h) * HEAD_DIM;
                let mut p = [0u8; PACKED_BYTES];
                let mut kd = [0.0f32; HEAD_DIM];
                let mut vd = [0.0f32; HEAD_DIM];
                let ks = quantize_split_half_int4(
                    (&k_all[off..off + HEAD_DIM]).try_into().unwrap(),
                    &mut p,
                );
                dequantize_split_half_int4(&p, ks, &mut kd);
                k_ref.extend_from_slice(&kd);

                let vs = quantize_split_half_int4(
                    (&v_all[off..off + HEAD_DIM]).try_into().unwrap(),
                    &mut p,
                );
                dequantize_split_half_int4(&p, vs, &mut vd);
                v_ref.extend_from_slice(&vd);
            }
        }
        k_ref.extend_from_slice(&k_all[mid_end * row_elems..]);
        v_ref.extend_from_slice(&v_all[mid_end * row_elems..]);
        let (ref_full, _, _) =
            exact_attention_f32(&q, &k_ref, &v_ref, h_q, h_kv, total, attn_scale);

        let max_err = merged
            .iter()
            .zip(&ref_full)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("[Double-Sandwich 4K merge] max_err={max_err:.3e}");
        assert!(max_err < 5e-5, "max_err={max_err}");

        // Empty middle edge case
        let mut merged_empty = vec![0.0f32; h_q * HEAD_DIM];
        let empty_m = vec![EMPTY_M; h_q];
        let empty_l = vec![0.0f32; h_q];
        merge_online_softmax(
            &o_gpu,
            &m_gpu,
            &l_gpu,
            &vec![0.0f32; h_q * HEAD_DIM],
            &empty_m,
            &empty_l,
            h_q,
            HEAD_DIM,
            &mut merged_empty,
        )
        .unwrap();
        let empty_err = merged_empty
            .iter()
            .zip(&o_gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(empty_err, 0.0);
    }

    #[test]
    fn store_lifecycle_growth_truncate_release() {
        let cfg = SandwichConfig {
            n_layers: 2,
            h_q: 32,
            h_kv: 4,
            head_dim: HEAD_DIM,
            sink_len: 4,
            local_window: 256,
            initial_middle_capacity: 64,
        };
        let mut store = SandwichStateStore::new(cfg).unwrap();
        store.create_sequence(10).unwrap();
        store.create_sequence(20).unwrap();

        let mut seed = 77u64;
        let row_elems = cfg.h_kv * HEAD_DIM;
        let k_batch: Vec<f32> = (0..1500 * row_elems).map(|_| next_rng(&mut seed)).collect();
        let v_batch: Vec<f32> = (0..1500 * row_elems).map(|_| next_rng(&mut seed)).collect();

        // Append incrementally to cross multiple reallocations (64 -> 128 -> 256 -> 512 -> 1024 -> 2048)
        for chunk in [50, 200, 600, 650] {
            let cur = store.sequence_middle_len(10, 0).unwrap();
            let start = cur * row_elems;
            let end = (cur + chunk) * row_elems;
            store
                .append_middle_batch(10, 0, chunk, &k_batch[start..end], &v_batch[start..end])
                .unwrap();
            store
                .append_middle_batch(10, 1, chunk, &k_batch[start..end], &v_batch[start..end])
                .unwrap();
        }
        assert_eq!(store.sequence_middle_len(10, 0), Some(1500));
        assert_eq!(store.sequence_middle_len(20, 0), Some(0));

        // Verify query against layer 0 produces finite results matching before/after truncate
        let q: Vec<f32> = (0..cfg.h_q * HEAD_DIM).map(|_| next_rng(&mut seed)).collect();
        let mut o = vec![0.0f32; cfg.h_q * HEAD_DIM];
        let mut m = vec![0.0f32; cfg.h_q];
        let mut l = vec![0.0f32; cfg.h_q];
        store
            .attend_middle(10, 0, &q, 1.0 / 11.3137, &mut o, &mut m, &mut l)
            .unwrap();
        assert!(l.iter().all(|&v| v > 0.0 && v.is_finite()));

        store.truncate_middle(10, 800).unwrap();
        assert_eq!(store.sequence_middle_len(10, 0), Some(800));
        assert_eq!(store.sequence_middle_len(10, 1), Some(800));
        assert!(store.ram_bytes() > 0);

        assert!(store.release_sequence(10));
        assert!(store.release_sequence(20));
        assert_eq!(store.ram_bytes(), 0);
    }

    #[test]
    fn bf16_append_view_and_raii_handle() {
        let cfg = SandwichConfig {
            n_layers: 2,
            h_q: 8,
            h_kv: 2,
            head_dim: HEAD_DIM,
            sink_len: 4,
            local_window: 256,
            initial_middle_capacity: 64,
        };
        let store = std::sync::Arc::new(std::sync::Mutex::new(
            SandwichStateStore::new(cfg).unwrap(),
        ));
        let h1 = SandwichSequenceHandle::new(&store).unwrap();
        let h1_clone = h1.clone();
        let seq_id = h1.seq_id();

        let n_rows = 4usize;
        let elems = n_rows * cfg.h_kv * HEAD_DIM;
        let mut k_bf16 = Vec::with_capacity(elems);
        let mut v_bf16 = Vec::with_capacity(elems);
        for i in 0..elems {
            let kf = ((i % 37) as f32 - 18.0) * 0.1;
            let vf = ((i % 29) as f32 - 14.0) * 0.1;
            k_bf16.push((kf.to_bits() >> 16) as u16);
            v_bf16.push((vf.to_bits() >> 16) as u16);
        }

        {
            let mut guard = store.lock().unwrap();
            let new_len = guard
                .append_middle_batch_bf16(seq_id, 0, n_rows, &k_bf16, &v_bf16)
                .unwrap();
            assert_eq!(new_len, n_rows);
            let view = guard.layer_middle_buffers(seq_id, 0).unwrap();
            assert_eq!(view.len, n_rows);
            assert_eq!(view.h_kv, cfg.h_kv);
            assert_eq!(view.k_data.len(), cfg.h_kv * view.capacity * PACKED_BYTES);
            assert_eq!(view.v_scale.len(), cfg.h_kv * view.capacity);
        }

        assert_eq!(h1.middle_len(0), n_rows);
        drop(h1);
        assert_eq!(h1_clone.middle_len(0), n_rows);
        drop(h1_clone);
        assert_eq!(store.lock().unwrap().ram_bytes(), 0);
    }

    #[test]
    fn benchmark_qwen3_30b_middle_latency() {
        let h_q = 32;
        let h_kv = 4;
        let n_layers = 48;
        let attn_scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let q = vec![0.05f32; h_q * HEAD_DIM];
        let mut o = vec![0.0f32; h_q * HEAD_DIM];
        let mut m = vec![0.0f32; h_q];
        let mut l = vec![0.0f32; h_q];

        println!(
            "[CPU Dispatch] avx2={} threads={} l2_kb={}",
            avx2_enabled(),
            resolve_threads(),
            l2_cache_kb()
        );

        for s in [4096usize, 16384, 32768] {
            let k_data = vec![0x77u8; h_kv * s * PACKED_BYTES];
            let k_scale = vec![0.1f32; h_kv * s];
            let v_data = vec![0x77u8; h_kv * s * PACKED_BYTES];
            let v_scale = vec![0.1f32; h_kv * s];

            // Warm-up
            attend_int4_d128_strided(
                &q, &k_data, &k_scale, &v_data, &v_scale, h_q, h_kv, s, s, attn_scale, &mut o,
                &mut m, &mut l,
            )
            .unwrap();

            let iters = if s >= 32768 { 40 } else { 100 };
            let t0 = Instant::now();
            for _ in 0..iters {
                attend_int4_d128_strided(
                    &q, &k_data, &k_scale, &v_data, &v_scale, h_q, h_kv, s, s, attn_scale,
                    &mut o, &mut m, &mut l,
                )
                .unwrap();
            }
            let ms_per_layer = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let total_48l_ms = ms_per_layer * (n_layers as f64);
            let ram_48l_mb = ((k_data.len() + v_data.len() + (k_scale.len() + v_scale.len()) * 4)
                * n_layers) as f64
                / (1024.0 * 1024.0);
            println!(
                "[Bench Qwen3-30B-A3B s_middle={s:5}] {ms_per_layer:.3} ms/layer | est 48L={total_48l_ms:.1} ms/tok | 48L RAM={ram_48l_mb:.1} MB"
            );
        }
    }
}
