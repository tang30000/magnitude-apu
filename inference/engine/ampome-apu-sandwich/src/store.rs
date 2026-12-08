//! Sandwich KV-Cache sequence state manager (`[Sink | CPU INT4 Middle | Local]`).

use crate::kernel::{
    HEAD_DIM, MAX_GROUP, PACKED_BYTES, attend_int4_d128_strided, quantize_split_half_int4,
    quantize_split_half_int4_bf16_le,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Converts an IEEE 754 `bf16` bit pattern (`u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Read-only borrowed view into one layer's head-major Split-Half INT4 Middle buffers.
#[derive(Clone, Copy)]
pub struct MiddleLayerView<'a> {
    pub len: usize,
    pub capacity: usize,
    pub h_kv: usize,
    pub k_data: &'a [u8],
    pub k_scale: &'a [f32],
    pub v_data: &'a [u8],
    pub v_scale: &'a [f32],
}

/// Static geometry and capacity policy for a Double-Sandwich KV store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SandwichConfig {
    pub n_layers: usize,
    pub h_q: usize,
    pub h_kv: usize,
    pub head_dim: usize,
    pub sink_len: usize,
    pub local_window: usize,
    pub initial_middle_capacity: usize,
}

impl SandwichConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.n_layers == 0 {
            return Err("n_layers must be positive".into());
        }
        if self.head_dim != HEAD_DIM {
            return Err(format!(
                "ampome-apu-sandwich currently requires head_dim={HEAD_DIM}, got {}",
                self.head_dim
            ));
        }
        if self.h_q == 0 || self.h_kv == 0 || !self.h_q.is_multiple_of(self.h_kv) {
            return Err(format!(
                "invalid GQA geometry: h_q={}, h_kv={}",
                self.h_q, self.h_kv
            ));
        }
        if self.h_q / self.h_kv > MAX_GROUP {
            return Err(format!(
                "GQA group {} exceeds MAX_GROUP={MAX_GROUP}",
                self.h_q / self.h_kv
            ));
        }
        if self.local_window == 0 {
            return Err("local_window must be positive".into());
        }
        Ok(())
    }

    pub fn gpu_window_rows(&self) -> usize {
        self.sink_len + self.local_window
    }
}

/// Deterministic split of a sequence of `total_len` tokens into
/// `[Sink | CPU INT4 Middle | Local]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SandwichTierPlan {
    pub total_len: usize,
    pub sink_len: usize,
    pub middle_len: usize,
    pub local_len: usize,
    pub gpu_rows: usize,
}

impl SandwichTierPlan {
    pub fn for_length(total_len: usize, sink_cap: usize, local_window: usize) -> Self {
        let gpu_cap = sink_cap + local_window;
        if total_len <= gpu_cap {
            let sink_len = total_len.min(sink_cap);
            let local_len = total_len - sink_len;
            Self {
                total_len,
                sink_len,
                middle_len: 0,
                local_len,
                gpu_rows: total_len,
            }
        } else {
            Self {
                total_len,
                sink_len: sink_cap,
                middle_len: total_len - gpu_cap,
                local_len: local_window,
                gpu_rows: gpu_cap,
            }
        }
    }
}

/// Head-major strided INT4 pool for one transformer layer.
struct LayerMiddlePool {
    h_kv: usize,
    len: usize,
    capacity: usize,
    k_data: Vec<u8>,
    k_scale: Vec<f32>,
    v_data: Vec<u8>,
    v_scale: Vec<f32>,
}

impl LayerMiddlePool {
    fn new(h_kv: usize, initial_capacity: usize) -> Self {
        let cap = initial_capacity.max(64);
        let slots = h_kv * cap;
        Self {
            h_kv,
            len: 0,
            capacity: cap,
            k_data: vec![0u8; slots * PACKED_BYTES],
            k_scale: vec![0.0f32; slots],
            v_data: vec![0u8; slots * PACKED_BYTES],
            v_scale: vec![0.0f32; slots],
        }
    }

    fn ensure_capacity(&mut self, required: usize) {
        if required <= self.capacity {
            return;
        }
        let mut new_cap = self.capacity.max(64);
        while new_cap < required {
            new_cap *= 2;
        }
        let old_cap = self.capacity;
        let new_slots = self.h_kv * new_cap;
        let mut new_kd = vec![0u8; new_slots * PACKED_BYTES];
        let mut new_ks = vec![0.0f32; new_slots];
        let mut new_vd = vec![0u8; new_slots * PACKED_BYTES];
        let mut new_vs = vec![0.0f32; new_slots];

        if self.len > 0 {
            for h in 0..self.h_kv {
                let src_row = h * old_cap;
                let dst_row = h * new_cap;
                new_kd[dst_row * PACKED_BYTES..(dst_row + self.len) * PACKED_BYTES]
                    .copy_from_slice(
                        &self.k_data[src_row * PACKED_BYTES..(src_row + self.len) * PACKED_BYTES],
                    );
                new_vd[dst_row * PACKED_BYTES..(dst_row + self.len) * PACKED_BYTES]
                    .copy_from_slice(
                        &self.v_data[src_row * PACKED_BYTES..(src_row + self.len) * PACKED_BYTES],
                    );
                new_ks[dst_row..dst_row + self.len]
                    .copy_from_slice(&self.k_scale[src_row..src_row + self.len]);
                new_vs[dst_row..dst_row + self.len]
                    .copy_from_slice(&self.v_scale[src_row..src_row + self.len]);
            }
        }

        self.k_data = new_kd;
        self.k_scale = new_ks;
        self.v_data = new_vd;
        self.v_scale = new_vs;
        self.capacity = new_cap;
    }

    /// Appends `n_tokens` from token-major `[n_tokens, h_kv, 128]` slices.
    fn append_batch(&mut self, n_tokens: usize, k_f32: &[f32], v_f32: &[f32]) -> Result<usize, String> {
        let row_elems = self.h_kv * HEAD_DIM;
        let expected = n_tokens
            .checked_mul(row_elems)
            .ok_or_else(|| "append_batch size overflow".to_owned())?;
        if k_f32.len() < expected || v_f32.len() < expected {
            return Err("k_f32 or v_f32 slice shorter than n_tokens * h_kv * 128".into());
        }
        if n_tokens == 0 {
            return Ok(self.len);
        }
        let target_len = self
            .len
            .checked_add(n_tokens)
            .ok_or_else(|| "middle pool length overflow".to_owned())?;
        self.ensure_capacity(target_len);

        let stride = self.capacity;
        for t in 0..n_tokens {
            let pos = self.len + t;
            let src_tok = t * row_elems;
            for h in 0..self.h_kv {
                let src_head = src_tok + h * HEAD_DIM;
                let k_vec: &[f32; HEAD_DIM] = k_f32[src_head..src_head + HEAD_DIM]
                    .try_into()
                    .map_err(|_| "invalid K vector slice")?;
                let v_vec: &[f32; HEAD_DIM] = v_f32[src_head..src_head + HEAD_DIM]
                    .try_into()
                    .map_err(|_| "invalid V vector slice")?;

                let slot = h * stride + pos;
                let byte_off = slot * PACKED_BYTES;
                let kd_dst: &mut [u8; PACKED_BYTES] = (&mut self.k_data
                    [byte_off..byte_off + PACKED_BYTES])
                    .try_into()
                    .map_err(|_| "invalid K packed dest")?;
                let vd_dst: &mut [u8; PACKED_BYTES] = (&mut self.v_data
                    [byte_off..byte_off + PACKED_BYTES])
                    .try_into()
                    .map_err(|_| "invalid V packed dest")?;

                self.k_scale[slot] = quantize_split_half_int4(k_vec, kd_dst);
                self.v_scale[slot] = quantize_split_half_int4(v_vec, vd_dst);
            }
        }
        self.len = target_len;
        Ok(self.len)
    }

    /// Appends `n_tokens` from token-major `[n_tokens, h_kv, 128]` BF16 slices (`u16` bits).
    fn append_batch_bf16(
        &mut self,
        n_tokens: usize,
        k_bf16: &[u16],
        v_bf16: &[u16],
    ) -> Result<usize, String> {
        let row_elems = self.h_kv * HEAD_DIM;
        let expected = n_tokens
            .checked_mul(row_elems)
            .ok_or_else(|| "append_batch_bf16 size overflow".to_owned())?;
        if k_bf16.len() < expected || v_bf16.len() < expected {
            return Err("k_bf16 or v_bf16 slice shorter than n_tokens * h_kv * 128".into());
        }
        if n_tokens == 0 {
            return Ok(self.len);
        }
        let target_len = self
            .len
            .checked_add(n_tokens)
            .ok_or_else(|| "middle pool length overflow".to_owned())?;
        self.ensure_capacity(target_len);

        let stride = self.capacity;
        let mut k_vec = [0.0f32; HEAD_DIM];
        let mut v_vec = [0.0f32; HEAD_DIM];
        for t in 0..n_tokens {
            let pos = self.len + t;
            let src_tok = t * row_elems;
            for h in 0..self.h_kv {
                let src_head = src_tok + h * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    k_vec[d] = bf16_to_f32(k_bf16[src_head + d]);
                    v_vec[d] = bf16_to_f32(v_bf16[src_head + d]);
                }

                let slot = h * stride + pos;
                let byte_off = slot * PACKED_BYTES;
                let kd_dst: &mut [u8; PACKED_BYTES] = (&mut self.k_data
                    [byte_off..byte_off + PACKED_BYTES])
                    .try_into()
                    .map_err(|_| "invalid K packed dest")?;
                let vd_dst: &mut [u8; PACKED_BYTES] = (&mut self.v_data
                    [byte_off..byte_off + PACKED_BYTES])
                    .try_into()
                    .map_err(|_| "invalid V packed dest")?;

                self.k_scale[slot] = quantize_split_half_int4(&k_vec, kd_dst);
                self.v_scale[slot] = quantize_split_half_int4(&v_vec, vd_dst);
            }
        }
        self.len = target_len;
        Ok(self.len)
    }

    /// Appends `n_tokens` directly from little-endian BF16 byte slices (`[n_tokens, h_kv, 128]` x 2 bytes).
    fn append_batch_bf16_le(
        &mut self,
        n_tokens: usize,
        k_le: &[u8],
        v_le: &[u8],
    ) -> Result<usize, String> {
        const HEAD_BYTES: usize = HEAD_DIM * 2;
        let row_bytes = self.h_kv * HEAD_BYTES;
        let expected = n_tokens
            .checked_mul(row_bytes)
            .ok_or_else(|| "append_batch_bf16_le size overflow".to_owned())?;
        if k_le.len() < expected || v_le.len() < expected {
            return Err("k_le or v_le slice shorter than n_tokens * h_kv * 256".into());
        }
        if n_tokens == 0 {
            return Ok(self.len);
        }
        let target_len = self
            .len
            .checked_add(n_tokens)
            .ok_or_else(|| "middle pool length overflow".to_owned())?;
        self.ensure_capacity(target_len);

        let stride = self.capacity;
        for t in 0..n_tokens {
            let pos = self.len + t;
            let src_tok = t * row_bytes;
            for h in 0..self.h_kv {
                let src_head = src_tok + h * HEAD_BYTES;
                let k_head: &[u8; HEAD_BYTES] = k_le[src_head..src_head + HEAD_BYTES]
                    .try_into()
                    .map_err(|_| "invalid K bf16 byte slice")?;
                let v_head: &[u8; HEAD_BYTES] = v_le[src_head..src_head + HEAD_BYTES]
                    .try_into()
                    .map_err(|_| "invalid V bf16 byte slice")?;

                let slot = h * stride + pos;
                let byte_off = slot * PACKED_BYTES;
                let kd_dst: &mut [u8; PACKED_BYTES] = (&mut self.k_data
                    [byte_off..byte_off + PACKED_BYTES])
                    .try_into()
                    .map_err(|_| "invalid K packed dest")?;
                let vd_dst: &mut [u8; PACKED_BYTES] = (&mut self.v_data
                    [byte_off..byte_off + PACKED_BYTES])
                    .try_into()
                    .map_err(|_| "invalid V packed dest")?;

                self.k_scale[slot] = quantize_split_half_int4_bf16_le(k_head, kd_dst);
                self.v_scale[slot] = quantize_split_half_int4_bf16_le(v_head, vd_dst);
            }
        }
        self.len = target_len;
        Ok(self.len)
    }

    fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    fn ram_bytes(&self) -> usize {
        self.k_data.len()
            + self.v_data.len()
            + (self.k_scale.len() + self.v_scale.len()) * std::mem::size_of::<f32>()
    }
}

struct SequenceMiddleState {
    layers: Vec<LayerMiddlePool>,
}

impl SequenceMiddleState {
    fn new(cfg: &SandwichConfig) -> Self {
        let layers = (0..cfg.n_layers)
            .map(|_| LayerMiddlePool::new(cfg.h_kv, cfg.initial_middle_capacity))
            .collect();
        Self { layers }
    }
}

/// Owns CPU-resident INT4 Middle KV pools across sequences and transformer layers.
pub struct SandwichStateStore {
    config: SandwichConfig,
    next_seq_id: u64,
    sequences: HashMap<u64, SequenceMiddleState>,
}

impl SandwichStateStore {
    pub fn new(config: SandwichConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            next_seq_id: 1,
            sequences: HashMap::new(),
        })
    }

    /// Allocates and registers a fresh sequence ID for RAII ownership.
    pub fn allocate_sequence(&mut self) -> Result<u64, String> {
        let mut id = self.next_seq_id;
        while self.sequences.contains_key(&id) || id == 0 {
            id = id.wrapping_add(1);
        }
        self.next_seq_id = id.wrapping_add(1);
        self.create_sequence(id)?;
        Ok(id)
    }

    pub fn config(&self) -> SandwichConfig {
        self.config
    }

    pub fn gpu_window_rows(&self) -> usize {
        self.config.gpu_window_rows()
    }

    pub fn create_sequence(&mut self, seq_id: u64) -> Result<(), String> {
        if self.sequences.contains_key(&seq_id) {
            return Err(format!("sequence {seq_id} already exists"));
        }
        self.sequences
            .insert(seq_id, SequenceMiddleState::new(&self.config));
        Ok(())
    }

    pub fn clone_sequence_from(&mut self, src_id: u64) -> Result<u64, String> {
        let new_id = {
            let mut id = self.next_seq_id;
            while self.sequences.contains_key(&id) || id == 0 {
                id = id.wrapping_add(1);
            }
            self.next_seq_id = id.wrapping_add(1);
            id
        };
        let src = self
            .sequences
            .get(&src_id)
            .ok_or_else(|| format!("unknown sequence {src_id}"))?;
        let mut cloned_layers = Vec::with_capacity(src.layers.len());
        for layer in &src.layers {
            cloned_layers.push(LayerMiddlePool {
                h_kv: layer.h_kv,
                len: layer.len,
                capacity: layer.capacity,
                k_data: layer.k_data.clone(),
                k_scale: layer.k_scale.clone(),
                v_data: layer.v_data.clone(),
                v_scale: layer.v_scale.clone(),
            });
        }
        self.sequences.insert(
            new_id,
            SequenceMiddleState {
                layers: cloned_layers,
            },
        );
        Ok(new_id)
    }

    pub fn release_sequence(&mut self, seq_id: u64) -> bool {
        self.sequences.remove(&seq_id).is_some()
    }

    pub fn sequence_middle_len(&self, seq_id: u64, layer: usize) -> Option<usize> {
        self.sequences
            .get(&seq_id)
            .and_then(|s| s.layers.get(layer))
            .map(|p| p.len)
    }

    pub fn truncate_middle(&mut self, seq_id: u64, new_middle_len: usize) -> Result<(), String> {
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or_else(|| format!("unknown sequence {seq_id}"))?;
        for pool in &mut seq.layers {
            pool.truncate(new_middle_len);
        }
        Ok(())
    }

    pub fn append_middle_token(
        &mut self,
        seq_id: u64,
        layer: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) -> Result<usize, String> {
        self.append_middle_batch(seq_id, layer, 1, k_f32, v_f32)
    }

    pub fn append_middle_batch(
        &mut self,
        seq_id: u64,
        layer: usize,
        n_tokens: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) -> Result<usize, String> {
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or_else(|| format!("unknown sequence {seq_id}"))?;
        let pool = seq
            .layers
            .get_mut(layer)
            .ok_or_else(|| format!("layer {layer} out of bounds"))?;
        pool.append_batch(n_tokens, k_f32, v_f32)
    }

    pub fn append_middle_batch_bf16(
        &mut self,
        seq_id: u64,
        layer: usize,
        n_tokens: usize,
        k_bf16: &[u16],
        v_bf16: &[u16],
    ) -> Result<usize, String> {
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or_else(|| format!("unknown sequence {seq_id}"))?;
        let pool = seq
            .layers
            .get_mut(layer)
            .ok_or_else(|| format!("layer {layer} out of bounds"))?;
        pool.append_batch_bf16(n_tokens, k_bf16, v_bf16)
    }

    /// Parallel multi-layer eviction append from little-endian BF16 byte buffers (`(k_bytes, v_bytes)` per layer).
    pub fn append_middle_all_layers_bf16_le(
        &mut self,
        seq_id: u64,
        n_tokens: usize,
        layer_kv_le: &[(Vec<u8>, Vec<u8>)],
    ) -> Result<(), String> {
        if n_tokens == 0 {
            return Ok(());
        }
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or_else(|| format!("unknown sequence {seq_id}"))?;
        if layer_kv_le.len() != seq.layers.len() {
            return Err(format!(
                "layer_kv_le count {} does not match n_layers {}",
                layer_kv_le.len(),
                seq.layers.len()
            ));
        }
        seq.layers
            .par_iter_mut()
            .zip(layer_kv_le.par_iter())
            .try_for_each(|(pool, (k_le, v_le))| {
                pool.append_batch_bf16_le(n_tokens, k_le, v_le).map(|_| ())
            })
    }

    pub fn layer_middle_buffers(&self, seq_id: u64, layer: usize) -> Option<MiddleLayerView<'_>> {
        let pool = self.sequences.get(&seq_id)?.layers.get(layer)?;
        Some(MiddleLayerView {
            len: pool.len,
            capacity: pool.capacity,
            h_kv: pool.h_kv,
            k_data: &pool.k_data,
            k_scale: &pool.k_scale,
            v_data: &pool.v_data,
            v_scale: &pool.v_scale,
        })
    }

    pub fn attend_middle(
        &self,
        seq_id: u64,
        layer: usize,
        q_f32: &[f32],
        attn_scale: f32,
        out_o: &mut [f32],
        out_m: &mut [f32],
        out_l: &mut [f32],
    ) -> Result<(), String> {
        self.attend_middle_grouped(
            seq_id,
            layer,
            self.config.h_q,
            q_f32,
            attn_scale,
            out_o,
            out_m,
            out_l,
        )
    }

    /// GQA attention over CPU INT4 Middle for an explicit `h_q` head count
    /// (allowing `StateStore` to stay agnostic of `h_q` at pool creation).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_middle_grouped(
        &self,
        seq_id: u64,
        layer: usize,
        h_q: usize,
        q_f32: &[f32],
        attn_scale: f32,
        out_o: &mut [f32],
        out_m: &mut [f32],
        out_l: &mut [f32],
    ) -> Result<(), String> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or_else(|| format!("unknown sequence {seq_id}"))?;
        let pool = seq
            .layers
            .get(layer)
            .ok_or_else(|| format!("layer {layer} out of bounds"))?;
        attend_int4_d128_strided(
            q_f32,
            &pool.k_data,
            &pool.k_scale,
            &pool.v_data,
            &pool.v_scale,
            h_q,
            self.config.h_kv,
            pool.len,
            pool.capacity,
            attn_scale,
            out_o,
            out_m,
            out_l,
        )
    }

    pub fn ram_bytes(&self) -> usize {
        self.sequences
            .values()
            .flat_map(|s| s.layers.iter())
            .map(LayerMiddlePool::ram_bytes)
            .sum()
    }
}

struct SequenceGuard {
    seq_id: u64,
    store: Arc<Mutex<SandwichStateStore>>,
}

impl Drop for SequenceGuard {
    fn drop(&mut self) {
        let mut guard = self.store.lock().unwrap_or_else(|e| e.into_inner());
        let _ = guard.release_sequence(self.seq_id);
    }
}

/// Reference-counted RAII handle to one sequence inside [`SandwichStateStore`].
/// Cloning shares ownership across checkpoints/forks and releases CPU memory when the last clone drops.
#[derive(Clone)]
pub struct SandwichSequenceHandle {
    inner: Arc<SequenceGuard>,
}

impl SandwichSequenceHandle {
    pub fn new(store: &Arc<Mutex<SandwichStateStore>>) -> Result<Self, String> {
        let seq_id = {
            let mut guard = store.lock().unwrap_or_else(|e| e.into_inner());
            guard.allocate_sequence()?
        };
        Ok(Self {
            inner: Arc::new(SequenceGuard {
                seq_id,
                store: Arc::clone(store),
            }),
        })
    }

    pub fn seq_id(&self) -> u64 {
        self.inner.seq_id
    }

    pub fn store(&self) -> &Arc<Mutex<SandwichStateStore>> {
        &self.inner.store
    }

    pub fn middle_len(&self, layer: usize) -> usize {
        let guard = self.inner.store.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .sequence_middle_len(self.inner.seq_id, layer)
            .unwrap_or(0)
    }

    /// Creates an independent writable fork of this sequence's CPU Middle buffers.
    pub fn fork_clone(&self) -> Result<Self, String> {
        let seq_id = {
            let mut guard = self.inner.store.lock().unwrap_or_else(|e| e.into_inner());
            guard.clone_sequence_from(self.inner.seq_id)?
        };
        Ok(Self {
            inner: Arc::new(SequenceGuard {
                seq_id,
                store: Arc::clone(&self.inner.store),
            }),
        })
    }
}
