//! Runtime host-device coordination for `ampome-apu-sandwich` (`--kv-codec sandwich-int4`).
//!
//! - Decode (`M <= 8`): per-layer pinned `Tensor::shared` buffers + background reactor thread
//!   spawned via `seismic::threads::spawn` + `WAIT_VALUE_32` (`Timeline<Gate>`).
//! - Prefill (`M > 8`): single reusable GPU INT4 staging buffer (`<= 18 MiB` at 32K) uploaded
//!   only when `middle_len > 0`.

use ampome_apu_sandwich::{HEAD_DIM, PACKED_BYTES, SandwichStateStore};
use seismic::{Charges, Device, Element, Tensor, Timeline};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};

const EMPTY_M: f32 = -1e30;

/// Validated Sandwich metadata for one target attention block's current launch rows.
pub(crate) struct SandwichLayerBatch {
    pub store: Arc<Mutex<SandwichStateStore>>,
    pub layer_idx: usize,
    pub row_seq_ids: Vec<Option<u64>>,
    pub attn_scale: f32,
    pub q_heads: usize,
    pub kv_heads: usize,
}

/// Pinned zero-copy buffers bound for one `(block_index, rows)` Decode class.
#[derive(Clone)]
pub(crate) struct SandwichDecodeBuffers {
    pub prepared_q: Tensor,
    pub ready_flag: Tensor,
    pub mid_out: Tensor,
    pub mid_stats: Tensor,
}

impl SandwichDecodeBuffers {
    fn new(charges: &Charges, rows: u64, q_heads: u64) -> Result<Self, String> {
        let map_err = |e: seismic::TensorError| format!("sandwich shared buffer allocation failed: {e}");
        let prepared_q = Tensor::shared(charges, Element::f32(), &[rows, q_heads, HEAD_DIM as u64])
            .map_err(map_err)?;
        let ready_flag = Tensor::shared(charges, Element::u32(), &[1]).map_err(map_err)?;
        let mid_out = Tensor::shared(charges, Element::f32(), &[rows, q_heads, HEAD_DIM as u64])
            .map_err(map_err)?;
        let mid_stats =
            Tensor::shared(charges, Element::f32(), &[rows, q_heads, 2]).map_err(map_err)?;
        Ok(Self {
            prepared_q,
            ready_flag,
            mid_out,
            mid_stats,
        })
    }
}

/// One slot of the 2-way Ping-Pong GPU staging pool for `attention_prefill_sandwich_middle`.
/// Layout is head-major `[kv_heads, cap, 16] u32` & `[kv_heads, cap] f32`, matching
/// `MiddleLayerView` directly so uploads require zero CPU transpose.
pub(crate) struct PrefillStagingSlot {
    pub cap: u64,
    pub kv_heads: u64,
    pub mid_k_data: Tensor,
    pub mid_v_data: Tensor,
    pub mid_k_scale: Tensor,
    pub mid_v_scale: Tensor,
    /// `(seq_id, layer_idx, middle_len)` currently resident in this GPU slot, enabling
    /// all 16 launches of a multi-chunk prefill chain at `layer_idx` to share 1 upload.
    pub cached: Option<(u64, usize, u32)>,
    /// `(submitter_id, last_queued_epoch)` of the most recent compute graph reading this slot.
    pub in_use: Option<(u64, std::num::NonZeroU64)>,
}

impl PrefillStagingSlot {
    fn new(charges: &Charges, cap: u64, kv_heads: u64) -> Result<Self, String> {
        let cap = cap.max(1);
        let words_per_vec = (PACKED_BYTES / 4) as u64;
        let map_err = |e: seismic::TensorError| format!("sandwich prefill staging allocation failed: {e}");
        let mid_k_data = Tensor::zeros(charges, Element::u32(), &[kv_heads, cap, words_per_vec])
            .map_err(map_err)?;
        let mid_v_data = Tensor::zeros(charges, Element::u32(), &[kv_heads, cap, words_per_vec])
            .map_err(map_err)?;
        let mid_k_scale = Tensor::zeros(charges, Element::f32(), &[kv_heads, cap]).map_err(map_err)?;
        let mid_v_scale = Tensor::zeros(charges, Element::f32(), &[kv_heads, cap]).map_err(map_err)?;
        Ok(Self {
            cap,
            kv_heads,
            mid_k_data,
            mid_v_data,
            mid_k_scale,
            mid_v_scale,
            cached: None,
            in_use: None,
        })
    }

    /// Uploads head-major `[h_kv, cap, 64]` host INT4 middle KV for `(seq_id, layer_idx)`
    /// directly into head-major GPU staging slices without CPU transpose.
    pub(crate) fn upload_layer(
        &mut self,
        store: &Arc<Mutex<SandwichStateStore>>,
        seq_id: u64,
        layer_idx: usize,
    ) -> Result<u32, String> {
        let guard = store.lock().unwrap_or_else(|e| e.into_inner());
        let Some(view) = guard.layer_middle_buffers(seq_id, layer_idx) else {
            self.cached = None;
            return Ok(0);
        };
        if view.len == 0 {
            self.cached = None;
            return Ok(0);
        }
        if view.len > self.cap as usize {
            return Err(format!(
                "sandwich middle length {} exceeds prefill staging cap {}",
                view.len, self.cap
            ));
        }
        if view.h_kv != self.kv_heads as usize {
            return Err(format!(
                "sandwich middle kv_heads {} disagrees with prefill staging kv_heads {}",
                view.h_kv, self.kv_heads
            ));
        }
        let len = view.len;
        let len_u64 = len as u64;
        let kv = view.h_kv;
        let stride = view.capacity;
        let words_per_vec = (PACKED_BYTES / 4) as u64;
        let data_row_bytes = len * PACKED_BYTES;
        let scale_row_bytes = len * std::mem::size_of::<f32>();
        let map_err = |e: seismic::TensorError| format!("sandwich prefill upload failed: {e}");

        for h in 0..kv {
            let h_u64 = h as u64;
            let data_off = h * stride * PACKED_BYTES;
            let scale_off = h * stride;
            // SAFETY: `view.k_scale` and `view.v_scale` hold at least `scale_off + len`
            // contiguous `f32` values on the host (`4` bytes each, little-endian).
            let ks_bytes = unsafe {
                std::slice::from_raw_parts(
                    view.k_scale[scale_off..scale_off + len].as_ptr() as *const u8,
                    scale_row_bytes,
                )
            };
            let vs_bytes = unsafe {
                std::slice::from_raw_parts(
                    view.v_scale[scale_off..scale_off + len].as_ptr() as *const u8,
                    scale_row_bytes,
                )
            };

            self.mid_k_data
                .slice_leading(h_u64, h_u64 + 1)
                .map_err(map_err)?
                .reshape(&[self.cap, words_per_vec])
                .map_err(map_err)?
                .slice_leading(0, len_u64)
                .map_err(map_err)?
                .write_from_host(&view.k_data[data_off..data_off + data_row_bytes])
                .map_err(map_err)?;
            self.mid_v_data
                .slice_leading(h_u64, h_u64 + 1)
                .map_err(map_err)?
                .reshape(&[self.cap, words_per_vec])
                .map_err(map_err)?
                .slice_leading(0, len_u64)
                .map_err(map_err)?
                .write_from_host(&view.v_data[data_off..data_off + data_row_bytes])
                .map_err(map_err)?;
            self.mid_k_scale
                .slice_leading(h_u64, h_u64 + 1)
                .map_err(map_err)?
                .reshape(&[self.cap])
                .map_err(map_err)?
                .slice_leading(0, len_u64)
                .map_err(map_err)?
                .write_from_host(ks_bytes)
                .map_err(map_err)?;
            self.mid_v_scale
                .slice_leading(h_u64, h_u64 + 1)
                .map_err(map_err)?
                .reshape(&[self.cap])
                .map_err(map_err)?
                .slice_leading(0, len_u64)
                .map_err(map_err)?
                .write_from_host(vs_bytes)
                .map_err(map_err)?;
        }

        let mlen = len as u32;
        self.cached = Some((seq_id, layer_idx, mlen));
        Ok(mlen)
    }
}

/// 2-slot Ping-Pong GPU staging buffer set for `attention_prefill_sandwich_middle`.
pub(crate) struct PrefillStaging {
    pub cap: u64,
    pub kv_heads: u64,
    pub slots: [PrefillStagingSlot; 2],
}

impl PrefillStaging {
    fn new(charges: &Charges, cap: u64, kv_heads: u64) -> Result<Self, String> {
        let cap = cap.max(1);
        let slot0 = PrefillStagingSlot::new(charges, cap, kv_heads)?;
        let slot1 = PrefillStagingSlot::new(charges, cap, kv_heads)?;
        Ok(Self {
            cap,
            kv_heads,
            slots: [slot0, slot1],
        })
    }
}

/// Async CPU AVX2 decode job executed while GPU finishes local reduce.
pub(crate) struct SandwichDecodeJob {
    pub store: Arc<Mutex<SandwichStateStore>>,
    pub layer_idx: usize,
    pub row_seq_ids: Vec<Option<u64>>,
    pub attn_scale: f32,
    pub q_heads: usize,
    pub signal_gen: u32,
    pub prepared_q: Tensor,
    pub ready_flag: Tensor,
    pub mid_out: Tensor,
    pub mid_stats: Tensor,
    pub timeline: Timeline<seismic::timeline::Gate>,
    pub cancelled: Arc<AtomicBool>,
}

fn reactor_loop(rx: mpsc::Receiver<SandwichDecodeJob>, shutdown: Arc<AtomicBool>) {
    let mut q_row = Vec::<f32>::new();
    let mut o_row = Vec::<f32>::new();
    let mut m_row = Vec::<f32>::new();
    let mut l_row = Vec::<f32>::new();

    while let Ok(job) = rx.recv() {
        let mut spins = 0u32;
        loop {
            if job.cancelled.load(Ordering::Acquire) || shutdown.load(Ordering::Acquire) {
                break;
            }
            match job.ready_flag.load_acquire(0) {
                Ok(val) if val == job.signal_gen => break,
                Ok(_) => {
                    spins = spins.wrapping_add(1);
                    if spins < 2048 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                Err(_) => break,
            }
        }

        if !job.cancelled.load(Ordering::Acquire) && !shutdown.load(Ordering::Acquire) {
            let rows = job.row_seq_ids.len();
            let q_len = job.q_heads * HEAD_DIM;
            q_row.resize(q_len, 0.0);
            o_row.resize(q_len, 0.0);
            m_row.resize(job.q_heads, EMPTY_M);
            l_row.resize(job.q_heads, 0.0);

            if let (Some(q_ptr), Some(o_ptr), Some(s_ptr)) = (
                job.prepared_q.shared_address(),
                job.mid_out.shared_address(),
                job.mid_stats.shared_address(),
            ) {
                let total_q = rows * q_len;
                let total_s = rows * job.q_heads * 2;
                // SAFETY: `prepared_q`, `mid_out`, and `mid_stats` are `Tensor::shared` f32
                // buffers of `[rows, q_heads, 128]` and `[rows, q_heads, 2]`. GPU finished
                // writing `prepared_q` before publishing `ready_flag == signal_gen` (observed
                // with Acquire above), and `attention_sandwich_merge` is parked on
                // `timeline.wait(signal_gen)` until signaled below.
                let q_slice = unsafe {
                    std::slice::from_raw_parts(q_ptr.as_ptr() as *const f32, total_q)
                };
                let o_slice = unsafe {
                    std::slice::from_raw_parts_mut(o_ptr.as_ptr() as *mut f32, total_q)
                };
                let s_slice = unsafe {
                    std::slice::from_raw_parts_mut(s_ptr.as_ptr() as *mut f32, total_s)
                };
                for (r, maybe_seq) in job.row_seq_ids.iter().copied().enumerate() {
                    let q_base = r * q_len;
                    q_row.copy_from_slice(&q_slice[q_base..q_base + q_len]);

                    let attended = if let Some(seq_id) = maybe_seq {
                        let guard = job.store.lock().unwrap_or_else(|e| e.into_inner());
                        let mlen = guard.sequence_middle_len(seq_id, job.layer_idx).unwrap_or(0);
                        if mlen > 0 {
                            guard
                                .attend_middle_grouped(
                                    seq_id,
                                    job.layer_idx,
                                    job.q_heads,
                                    &q_row,
                                    job.attn_scale,
                                    &mut o_row,
                                    &mut m_row,
                                    &mut l_row,
                                )
                                .is_ok()
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    if !attended {
                        o_row.fill(0.0);
                        m_row.fill(EMPTY_M);
                        l_row.fill(0.0);
                    }

                    o_slice[q_base..q_base + q_len].copy_from_slice(&o_row);
                    let st_base = r * job.q_heads * 2;
                    for h in 0..job.q_heads {
                        s_slice[st_base + h * 2] = m_row[h];
                        s_slice[st_base + h * 2 + 1] = l_row[h];
                    }
                }
            } else {
                let _ = rows;
            }
            std::sync::atomic::fence(Ordering::Release);
        }

        let _ = job.timeline.signal(u64::from(job.signal_gen));
    }
}

/// Per-program runtime coordinator owning Sandwich decode reactor + reusable prefill staging.
pub(crate) struct SandwichRuntime {
    charges: Charges,
    pub timeline: Timeline<seismic::timeline::Gate>,
    next_gen: u32,
    decode_buffers: HashMap<(usize, u64), SandwichDecodeBuffers>,
    prefill_staging: Option<PrefillStaging>,
    tx: Option<mpsc::Sender<SandwichDecodeJob>>,
    shutdown: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl SandwichRuntime {
    pub(crate) fn new(device: &Device) -> Result<Self, String> {
        let charges = device.charges(|store| {
            Arc::new(seismic::memory::Tally::unbounded(store.clone()))
                as Arc<dyn seismic::memory::Entry>
        });
        let timeline = Timeline::<seismic::timeline::Gate>::new(device)
            .map_err(|e| format!("failed to create sandwich timeline gate: {e}"))?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel::<SandwichDecodeJob>();
        let worker_shutdown = shutdown.clone();
        let worker = seismic::threads::spawn("ampome-sandwich-reactor", move || {
            reactor_loop(rx, worker_shutdown);
        })
        .map_err(|e| format!("failed to spawn ampome-sandwich-reactor thread: {e}"))?;
        Ok(Self {
            charges,
            timeline,
            next_gen: 1,
            decode_buffers: HashMap::new(),
            prefill_staging: None,
            tx: Some(tx),
            shutdown,
            worker: Some(worker),
        })
    }

    pub(crate) fn next_gen(&mut self) -> u32 {
        let gen = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        if self.next_gen == 0 {
            self.next_gen = 1;
        }
        gen
    }

    pub(crate) fn sender(&self) -> mpsc::Sender<SandwichDecodeJob> {
        self.tx
            .as_ref()
            .expect("sandwich reactor channel dropped before runtime")
            .clone()
    }

    pub(crate) fn decode_buffers(
        &mut self,
        block_index: usize,
        rows: u64,
        q_heads: u64,
    ) -> Result<&SandwichDecodeBuffers, String> {
        let key = (block_index, rows);
        if !self.decode_buffers.contains_key(&key) {
            let bufs = SandwichDecodeBuffers::new(&self.charges, rows, q_heads)?;
            self.decode_buffers.insert(key, bufs);
        }
        Ok(&self.decode_buffers[&key])
    }

    pub(crate) fn prefill_staging(
        &mut self,
        cap: u64,
        kv_heads: u64,
    ) -> Result<&mut PrefillStaging, String> {
        let need_alloc = match &self.prefill_staging {
            Some(s) => s.cap != cap.max(1) || s.kv_heads != kv_heads,
            None => true,
        };
        if need_alloc {
            let staging = PrefillStaging::new(&self.charges, cap, kv_heads)?;
            self.prefill_staging = Some(staging);
        }
        Ok(self.prefill_staging.as_mut().expect("prefill staging initialized"))
    }
}

impl Drop for SandwichRuntime {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        drop(self.tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
