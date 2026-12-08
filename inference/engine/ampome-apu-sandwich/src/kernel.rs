//! Ampome APU Sandwich — AVX2+FMA Split-Half INT4 D=128 CPU attention kernel
//! and exact Online-Softmax branch merge.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use rayon::ThreadPool;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const HEAD_DIM: usize = 128;
pub const PACKED_BYTES: usize = 64;
const BLOCK: usize = 1024;
const MIN_BLOCK: usize = 32;
const MAX_BLOCK: usize = 65536;
const MIN_AUTO_BLOCK: usize = 256;
const MAX_THREADS: usize = 256;
pub const EMPTY_M: f32 = -1e30;
pub const MAX_GROUP: usize = 32;
const MBLK: usize = 32;
const MPAIRS: usize = MBLK / 2;

#[repr(align(32))]
struct AlignedQ([[f32; HEAD_DIM]; MAX_GROUP]);

#[repr(align(32))]
struct AlignedVec([f32; MAX_GROUP]);

#[repr(align(32))]
struct AlignedScores([[f32; MAX_GROUP]; MBLK]);

#[repr(align(32))]
struct AlignedWPairs([[i32; MAX_GROUP]; MPAIRS]);

const LOG2E: f32 = 1.4426950408889634;
const LN2: f32 = 0.6931471805599453;

#[inline(always)]
fn fast_exp(x: f32) -> f32 {
    if x <= -80.0 {
        return 0.0;
    }
    let z = x * LOG2E;
    let zp = z + 0.5;
    let mut ni = zp as i32;
    if (ni as f32) > zp {
        ni -= 1;
    }
    let f = z - (ni as f32);
    let y = f * LN2;
    let mut p: f32 = 1.0 / 720.0;
    p = 1.0 / 120.0 + y * p;
    p = 1.0 / 24.0 + y * p;
    p = 1.0 / 6.0 + y * p;
    p = 0.5 + y * p;
    p = 1.0 + y * p;
    p = 1.0 + y * p;
    p * f32::from_bits(((ni + 127) as u32) << 23)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn exp256(x: __m256) -> __m256 {
    let x = _mm256_max_ps(x, _mm256_set1_ps(-80.0));
    let z = _mm256_mul_ps(x, _mm256_set1_ps(LOG2E));
    let n = _mm256_floor_ps(_mm256_add_ps(z, _mm256_set1_ps(0.5)));
    let y = _mm256_mul_ps(_mm256_sub_ps(z, n), _mm256_set1_ps(LN2));

    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.0));

    let ni = _mm256_cvtps_epi32(n);
    let bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(ni, _mm256_set1_epi32(127)));
    _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
}

#[derive(Clone, Copy)]
struct HeadState {
    m: f32,
    l: f32,
    acc: [f32; HEAD_DIM],
}

impl HeadState {
    #[inline]
    fn empty() -> Self {
        Self {
            m: EMPTY_M,
            l: 0.0,
            acc: [0.0; HEAD_DIM],
        }
    }
}

#[derive(Clone, Copy)]
struct Ctx {
    q: usize,
    kd: usize,
    ks: usize,
    vd: usize,
    vs: usize,
    oo: usize,
    om: usize,
    ol: usize,
    h_kv: usize,
    group: usize,
    s: usize,
    nchunks: usize,
    attn_scale: f32,
    avx2: bool,
    threads: usize,
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn scale_acc_d128(acc: *mut f32, alpha: f32) {
    let va = _mm256_set1_ps(alpha);
    for j in 0..16 {
        let a = _mm256_loadu_ps(acc.add(j * 8));
        _mm256_storeu_ps(acc.add(j * 8), _mm256_mul_ps(a, va));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum8_ps(
    s0: __m256,
    s1: __m256,
    s2: __m256,
    s3: __m256,
    s4: __m256,
    s5: __m256,
    s6: __m256,
    s7: __m256,
) -> __m256 {
    let t01 = _mm256_hadd_ps(s0, s1);
    let t23 = _mm256_hadd_ps(s2, s3);
    let t45 = _mm256_hadd_ps(s4, s5);
    let t67 = _mm256_hadd_ps(s6, s7);
    let u0123 = _mm256_hadd_ps(t01, t23);
    let u4567 = _mm256_hadd_ps(t45, t67);
    let lo = _mm256_permute2f128_ps::<0x20>(u0123, u4567);
    let hi = _mm256_permute2f128_ps::<0x31>(u0123, u4567);
    _mm256_add_ps(lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_u4x32_to_f32x32(u: __m256i) -> (__m256, __m256, __m256, __m256) {
    let lo128 = _mm256_castsi256_si128(u);
    let hi128 = _mm256_extracti128_si256::<1>(u);
    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo128));
    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo128)));
    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi128));
    let f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi128)));
    (f0, f1, f2, f3)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn scores_8heads_avx2(
    q_blk_ptr: *const f32,
    raw0: __m256i,
    raw1: __m256i,
    bias7_v: __m256,
    ksc_v: __m256,
    active_heads: usize,
) -> __m256 {
    macro_rules! mul_head8 {
        ($qp:expr, $k0:expr, $k1:expr, $k2:expr, $k3:expr, $k4:expr, $k5:expr, $k6:expr, $k7:expr) => {{
            let qp = $qp;
            let mut s = _mm256_mul_ps($k0, _mm256_load_ps(qp));
            s = _mm256_fmadd_ps($k1, _mm256_load_ps(qp.add(8)), s);
            s = _mm256_fmadd_ps($k2, _mm256_load_ps(qp.add(16)), s);
            s = _mm256_fmadd_ps($k3, _mm256_load_ps(qp.add(24)), s);
            s = _mm256_fmadd_ps($k4, _mm256_load_ps(qp.add(32)), s);
            s = _mm256_fmadd_ps($k5, _mm256_load_ps(qp.add(40)), s);
            s = _mm256_fmadd_ps($k6, _mm256_load_ps(qp.add(48)), s);
            _mm256_fmadd_ps($k7, _mm256_load_ps(qp.add(56)), s)
        }};
    }
    macro_rules! fma_head8 {
        ($s:expr, $qp:expr, $k0:expr, $k1:expr, $k2:expr, $k3:expr, $k4:expr, $k5:expr, $k6:expr, $k7:expr) => {{
            let qp = $qp;
            $s = _mm256_fmadd_ps($k0, _mm256_load_ps(qp), $s);
            $s = _mm256_fmadd_ps($k1, _mm256_load_ps(qp.add(8)), $s);
            $s = _mm256_fmadd_ps($k2, _mm256_load_ps(qp.add(16)), $s);
            $s = _mm256_fmadd_ps($k3, _mm256_load_ps(qp.add(24)), $s);
            $s = _mm256_fmadd_ps($k4, _mm256_load_ps(qp.add(32)), $s);
            $s = _mm256_fmadd_ps($k5, _mm256_load_ps(qp.add(40)), $s);
            $s = _mm256_fmadd_ps($k6, _mm256_load_ps(qp.add(48)), $s);
            $s = _mm256_fmadd_ps($k7, _mm256_load_ps(qp.add(56)), $s);
        }};
    }

    let mask0f = _mm256_set1_epi8(0x0f);
    let (k0, k1, k2, k3) = unpack_u4x32_to_f32x32(_mm256_and_si256(raw0, mask0f));
    let (k4, k5, k6, k7) = unpack_u4x32_to_f32x32(_mm256_and_si256(raw1, mask0f));

    let mut s0 = mul_head8!(q_blk_ptr, k0, k1, k2, k3, k4, k5, k6, k7);
    let mut s1 = if active_heads > 1 {
        mul_head8!(q_blk_ptr.add(HEAD_DIM), k0, k1, k2, k3, k4, k5, k6, k7)
    } else {
        _mm256_setzero_ps()
    };
    let mut s2 = if active_heads > 2 {
        mul_head8!(q_blk_ptr.add(2 * HEAD_DIM), k0, k1, k2, k3, k4, k5, k6, k7)
    } else {
        _mm256_setzero_ps()
    };
    let mut s3 = if active_heads > 3 {
        mul_head8!(q_blk_ptr.add(3 * HEAD_DIM), k0, k1, k2, k3, k4, k5, k6, k7)
    } else {
        _mm256_setzero_ps()
    };
    let mut s4 = if active_heads > 4 {
        mul_head8!(q_blk_ptr.add(4 * HEAD_DIM), k0, k1, k2, k3, k4, k5, k6, k7)
    } else {
        _mm256_setzero_ps()
    };
    let mut s5 = if active_heads > 5 {
        mul_head8!(q_blk_ptr.add(5 * HEAD_DIM), k0, k1, k2, k3, k4, k5, k6, k7)
    } else {
        _mm256_setzero_ps()
    };
    let mut s6 = if active_heads > 6 {
        mul_head8!(q_blk_ptr.add(6 * HEAD_DIM), k0, k1, k2, k3, k4, k5, k6, k7)
    } else {
        _mm256_setzero_ps()
    };
    let mut s7 = if active_heads == 8 {
        mul_head8!(q_blk_ptr.add(7 * HEAD_DIM), k0, k1, k2, k3, k4, k5, k6, k7)
    } else {
        _mm256_setzero_ps()
    };

    let (h0, h1, h2, h3) =
        unpack_u4x32_to_f32x32(_mm256_and_si256(_mm256_srli_epi16::<4>(raw0), mask0f));
    let (h4, h5, h6, h7) =
        unpack_u4x32_to_f32x32(_mm256_and_si256(_mm256_srli_epi16::<4>(raw1), mask0f));

    fma_head8!(s0, q_blk_ptr.add(PACKED_BYTES), h0, h1, h2, h3, h4, h5, h6, h7);
    if active_heads > 1 {
        fma_head8!(s1, q_blk_ptr.add(HEAD_DIM + PACKED_BYTES), h0, h1, h2, h3, h4, h5, h6, h7);
    }
    if active_heads > 2 {
        fma_head8!(s2, q_blk_ptr.add(2 * HEAD_DIM + PACKED_BYTES), h0, h1, h2, h3, h4, h5, h6, h7);
    }
    if active_heads > 3 {
        fma_head8!(s3, q_blk_ptr.add(3 * HEAD_DIM + PACKED_BYTES), h0, h1, h2, h3, h4, h5, h6, h7);
    }
    if active_heads > 4 {
        fma_head8!(s4, q_blk_ptr.add(4 * HEAD_DIM + PACKED_BYTES), h0, h1, h2, h3, h4, h5, h6, h7);
    }
    if active_heads > 5 {
        fma_head8!(s5, q_blk_ptr.add(5 * HEAD_DIM + PACKED_BYTES), h0, h1, h2, h3, h4, h5, h6, h7);
    }
    if active_heads > 6 {
        fma_head8!(s6, q_blk_ptr.add(6 * HEAD_DIM + PACKED_BYTES), h0, h1, h2, h3, h4, h5, h6, h7);
    }
    if active_heads == 8 {
        fma_head8!(s7, q_blk_ptr.add(7 * HEAD_DIM + PACKED_BYTES), h0, h1, h2, h3, h4, h5, h6, h7);
    }

    _mm256_mul_ps(_mm256_sub_ps(hsum8_ps(s0, s1, s2, s3, s4, s5, s6, s7), bias7_v), ksc_v)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_v_pair_half(
    r0: __m256i,
    r1: __m256i,
    out_lo: &mut [__m256i; 4],
    out_hi: &mut [__m256i; 4],
) {
    let mask0f = _mm256_set1_epi8(0x0f);
    let seven8 = _mm256_set1_epi8(7);

    let a_lo = _mm256_sub_epi8(_mm256_and_si256(r0, mask0f), seven8);
    let b_lo = _mm256_sub_epi8(_mm256_and_si256(r1, mask0f), seven8);
    let ulo = _mm256_unpacklo_epi8(a_lo, b_lo);
    let uhi = _mm256_unpackhi_epi8(a_lo, b_lo);
    out_lo[0] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(ulo));
    out_lo[1] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(uhi));
    out_lo[2] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(ulo));
    out_lo[3] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(uhi));

    let a_hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16::<4>(r0), mask0f), seven8);
    let b_hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16::<4>(r1), mask0f), seven8);
    let hlo = _mm256_unpacklo_epi8(a_hi, b_hi);
    let hhi = _mm256_unpackhi_epi8(a_hi, b_hi);
    out_hi[0] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(hlo));
    out_hi[1] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(hhi));
    out_hi[2] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(hlo));
    out_hi[3] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(hhi));
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn accum_qtr_2heads(
    vpairs: &[[__m256i; 4]; MPAIRS],
    npairs: usize,
    wp_base: *const i32,
    g0: usize,
    g1: usize,
    ws0: f32,
    ws1: f32,
    acc0: *mut f32,
    acc1: *mut f32,
) {
    if ws0 == 0.0 && ws1 == 0.0 {
        return;
    }
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut b0 = _mm256_setzero_si256();
    let mut b1 = _mm256_setzero_si256();
    let mut b2 = _mm256_setzero_si256();
    let mut b3 = _mm256_setzero_si256();

    for p in 0..npairs {
        let vp0 = vpairs[p][0];
        let vp1 = vpairs[p][1];
        let vp2 = vpairs[p][2];
        let vp3 = vpairs[p][3];
        let vw0 = _mm256_set1_epi32(*wp_base.add(p * MAX_GROUP + g0));
        let vw1 = _mm256_set1_epi32(*wp_base.add(p * MAX_GROUP + g1));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vp0, vw0));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vp1, vw0));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vp2, vw0));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vp3, vw0));
        b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(vp0, vw1));
        b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(vp1, vw1));
        b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(vp2, vw1));
        b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(vp3, vw1));
    }

    if ws0 > 0.0 {
        let vws0 = _mm256_set1_ps(ws0);
        _mm256_storeu_ps(
            acc0,
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), vws0, _mm256_loadu_ps(acc0)),
        );
        _mm256_storeu_ps(
            acc0.add(8),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), vws0, _mm256_loadu_ps(acc0.add(8))),
        );
        _mm256_storeu_ps(
            acc0.add(16),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2), vws0, _mm256_loadu_ps(acc0.add(16))),
        );
        _mm256_storeu_ps(
            acc0.add(24),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3), vws0, _mm256_loadu_ps(acc0.add(24))),
        );
    }
    if ws1 > 0.0 {
        let vws1 = _mm256_set1_ps(ws1);
        _mm256_storeu_ps(
            acc1,
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(b0), vws1, _mm256_loadu_ps(acc1)),
        );
        _mm256_storeu_ps(
            acc1.add(8),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1), vws1, _mm256_loadu_ps(acc1.add(8))),
        );
        _mm256_storeu_ps(
            acc1.add(16),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(b2), vws1, _mm256_loadu_ps(acc1.add(16))),
        );
        _mm256_storeu_ps(
            acc1.add(24),
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(b3), vws1, _mm256_loadu_ps(acc1.add(24))),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn accum_qtr_1head(
    vpairs: &[[__m256i; 4]; MPAIRS],
    npairs: usize,
    wp_base: *const i32,
    g0: usize,
    ws0: f32,
    acc0: *mut f32,
) {
    if ws0 == 0.0 {
        return;
    }
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();

    for p in 0..npairs {
        let vw0 = _mm256_set1_epi32(*wp_base.add(p * MAX_GROUP + g0));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vpairs[p][0], vw0));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vpairs[p][1], vw0));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vpairs[p][2], vw0));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vpairs[p][3], vw0));
    }

    let vws0 = _mm256_set1_ps(ws0);
    _mm256_storeu_ps(
        acc0,
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), vws0, _mm256_loadu_ps(acc0)),
    );
    _mm256_storeu_ps(
        acc0.add(8),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), vws0, _mm256_loadu_ps(acc0.add(8))),
    );
    _mm256_storeu_ps(
        acc0.add(16),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2), vws0, _mm256_loadu_ps(acc0.add(16))),
    );
    _mm256_storeu_ps(
        acc0.add(24),
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3), vws0, _mm256_loadu_ps(acc0.add(24))),
    );
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn accum_qtr_all_heads(
    vpairs: &[[__m256i; 4]; MPAIRS],
    npairs: usize,
    wp_base: *const i32,
    w_scale: &[f32; MAX_GROUP],
    states: &mut [HeadState],
    group: usize,
    dim_offset: usize,
) {
    let sp = states.as_mut_ptr();
    let mut g = 0usize;
    while g + 1 < group {
        let acc0 = (*sp.add(g)).acc.as_mut_ptr().add(dim_offset);
        let acc1 = (*sp.add(g + 1)).acc.as_mut_ptr().add(dim_offset);
        accum_qtr_2heads(
            vpairs,
            npairs,
            wp_base,
            g,
            g + 1,
            w_scale[g],
            w_scale[g + 1],
            acc0,
            acc1,
        );
        g += 2;
    }
    if g < group {
        let acc0 = (*sp.add(g)).acc.as_mut_ptr().add(dim_offset);
        accum_qtr_1head(vpairs, npairs, wp_base, g, w_scale[g], acc0);
    }
}

#[inline(always)]
unsafe fn unpack_int4_d128_scalar(p: *const u8) -> [f32; HEAD_DIM] {
    let mut x = [0.0f32; HEAD_DIM];
    for j in 0..PACKED_BYTES {
        let b = *p.add(j);
        x[j] = ((b & 0x0f) as i32 - 7) as f32;
        x[j + PACKED_BYTES] = ((b >> 4) as i32 - 7) as f32;
    }
    x
}

#[inline(always)]
unsafe fn dot_fp32_int4_d128_scalar(q: *const f32, k: &[f32; HEAD_DIM], kscale: f32) -> f32 {
    let mut s = 0.0f32;
    for j in 0..HEAD_DIM {
        s += *q.add(j) * k[j];
    }
    s * kscale
}

#[inline(always)]
fn axpy_int4_d128_scalar(acc: &mut [f32; HEAD_DIM], pv: f32, v: &[f32; HEAD_DIM]) {
    for j in 0..HEAD_DIM {
        acc[j] += pv * v[j];
    }
}

#[inline(always)]
fn scale_acc_d128_scalar(acc: &mut [f32; HEAD_DIM], alpha: f32) {
    for v in acc.iter_mut() {
        *v *= alpha;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_block_avx2_strided(
    c: &Ctx,
    wi: usize,
    kv_stride: usize,
    states: &mut [HeadState],
) {
    for st in states.iter_mut() {
        *st = HeadState::empty();
    }

    if c.nchunks == 0 || c.s == 0 {
        return;
    }
    let kv_h = wi / c.nchunks;
    let chunk = wi % c.nchunks;
    let blk = (c.s + c.nchunks - 1) / c.nchunks;
    let t0 = (chunk * blk).min(c.s);
    let t1 = ((chunk + 1) * blk).min(c.s);
    if t0 >= t1 {
        return;
    }

    let base = kv_h * kv_stride;
    let q_base = (c.q as *const f32).add(kv_h * c.group * HEAD_DIM);
    let kd = c.kd as *const u8;
    let ks = c.ks as *const f32;
    let vd = c.vd as *const u8;
    let vs = c.vs as *const f32;
    let group = c.group;
    let n_blk8 = (group + 7) / 8;

    let mut q_scaled = AlignedQ([[0.0f32; HEAD_DIM]; MAX_GROUP]);
    let mut q_bias7 = AlignedVec([0.0f32; MAX_GROUP]);
    for g in 0..group {
        let qg = q_base.add(g * HEAD_DIM);
        let mut sum_q = 0.0f32;
        for j in 0..HEAD_DIM {
            let v = *qg.add(j) * c.attn_scale;
            q_scaled.0[g][j] = v;
            sum_q += v;
        }
        q_bias7.0[g] = 7.0 * sum_q;
    }

    let mut st_m = AlignedVec([EMPTY_M; MAX_GROUP]);
    let mut st_l = AlignedVec([0.0f32; MAX_GROUP]);
    let mut w_scale = AlignedVec([0.0f32; MAX_GROUP]);
    let mut alpha_arr = AlignedVec([0.0f32; MAX_GROUP]);
    let mut scores_blk = AlignedScores([[0.0f32; MAX_GROUP]; MBLK]);
    let mut w_f32 = AlignedScores([[0.0f32; MAX_GROUP]; MBLK]);
    let mut w_pairs = AlignedWPairs([[0i32; MAX_GROUP]; MPAIRS]);
    let mut vsc_blk = [0.0f32; MBLK];
    let mut v_qtr_lo = [[_mm256_setzero_si256(); 4]; MPAIRS];
    let mut v_qtr_hi = [[_mm256_setzero_si256(); 4]; MPAIRS];

    let cap = _mm256_set1_epi32(32767);
    let zero_f = _mm256_setzero_ps();
    let inv32767_f = _mm256_set1_ps(1.0 / 32767.0);
    let f32767 = _mm256_set1_ps(32767.0);
    let tiny_f = _mm256_set1_ps(1e-38);

    let mut tb = t0;
    while tb < t1 {
        let len = (t1 - tb).min(MBLK);
        let npairs = (len + 1) / 2;

        let mut m_new_v = [_mm256_set1_ps(EMPTY_M); 4];
        for blk8 in 0..n_blk8 {
            m_new_v[blk8] = _mm256_load_ps(st_m.0.as_ptr().add(blk8 * 8));
        }

        for i in 0..len {
            let idx = base + tb + i;
            if tb + i + 8 < c.s {
                _mm_prefetch(kd.add((idx + 8) * PACKED_BYTES) as *const i8, _MM_HINT_T0);
            }
            let ksc_v = _mm256_set1_ps(*ks.add(idx));
            vsc_blk[i] = *vs.add(idx);
            let kp = kd.add(idx * PACKED_BYTES);
            let raw0 = _mm256_loadu_si256(kp as *const __m256i);
            let raw1 = _mm256_loadu_si256(kp.add(32) as *const __m256i);
            for blk8 in 0..n_blk8 {
                let active = (group - blk8 * 8).min(8);
                let bias7_v = _mm256_load_ps(q_bias7.0.as_ptr().add(blk8 * 8));
                let sv = scores_8heads_avx2(
                    q_scaled.0[blk8 * 8].as_ptr(),
                    raw0,
                    raw1,
                    bias7_v,
                    ksc_v,
                    active,
                );
                _mm256_store_ps(scores_blk.0[i].as_mut_ptr().add(blk8 * 8), sv);
                m_new_v[blk8] = _mm256_max_ps(m_new_v[blk8], sv);
            }
        }

        let mut any_active = false;
        for blk8 in 0..n_blk8 {
            let active = (group - blk8 * 8).min(8);
            let valid_mask = (1i32 << active) - 1;
            let m_old = _mm256_load_ps(st_m.0.as_ptr().add(blk8 * 8));
            let m_new = m_new_v[blk8];
            let mut l_v = _mm256_load_ps(st_l.0.as_ptr().add(blk8 * 8));

            let gt_mask =
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(m_new, m_old)) & valid_mask;
            if gt_mask != 0 {
                let alpha_v = exp256(_mm256_sub_ps(m_old, m_new));
                l_v = _mm256_mul_ps(l_v, alpha_v);
                _mm256_store_ps(st_m.0.as_mut_ptr().add(blk8 * 8), m_new);
                _mm256_store_ps(alpha_arr.0.as_mut_ptr().add(blk8 * 8), alpha_v);
                for b in 0..active {
                    let g = blk8 * 8 + b;
                    if (gt_mask & (1 << b)) != 0 && st_l.0[g] > 0.0 {
                        scale_acc_d128(states[g].acc.as_mut_ptr(), alpha_arr.0[g]);
                    }
                }
            }

            let mut w_max_v = zero_f;
            for i in 0..len {
                let sv = _mm256_load_ps(scores_blk.0[i].as_ptr().add(blk8 * 8));
                let pv = exp256(_mm256_sub_ps(sv, m_new));
                l_v = _mm256_add_ps(l_v, pv);
                let wv = _mm256_mul_ps(pv, _mm256_set1_ps(vsc_blk[i]));
                w_max_v = _mm256_max_ps(w_max_v, wv);
                _mm256_store_ps(w_f32.0[i].as_mut_ptr().add(blk8 * 8), wv);
            }
            _mm256_store_ps(st_l.0.as_mut_ptr().add(blk8 * 8), l_v);

            let wsc_v = _mm256_mul_ps(w_max_v, inv32767_f);
            _mm256_store_ps(w_scale.0.as_mut_ptr().add(blk8 * 8), wsc_v);

            let pos_cmp = _mm256_cmp_ps::<_CMP_GT_OQ>(w_max_v, zero_f);
            let active_bits = _mm256_movemask_ps(pos_cmp) & valid_mask;
            if active_bits != 0 {
                any_active = true;
                let inv_w = _mm256_and_ps(
                    pos_cmp,
                    _mm256_div_ps(f32767, _mm256_max_ps(w_max_v, tiny_f)),
                );
                for p in 0..npairs {
                    let w0 = _mm256_min_epi32(
                        _mm256_cvtps_epi32(_mm256_mul_ps(
                            _mm256_load_ps(w_f32.0[2 * p].as_ptr().add(blk8 * 8)),
                            inv_w,
                        )),
                        cap,
                    );
                    let w1 = if 2 * p + 1 < len {
                        _mm256_min_epi32(
                            _mm256_cvtps_epi32(_mm256_mul_ps(
                                _mm256_load_ps(w_f32.0[2 * p + 1].as_ptr().add(blk8 * 8)),
                                inv_w,
                            )),
                            cap,
                        )
                    } else {
                        _mm256_setzero_si256()
                    };
                    let wp = _mm256_or_si256(w0, _mm256_slli_epi32::<16>(w1));
                    _mm256_store_si256(
                        w_pairs.0[p].as_mut_ptr().add(blk8 * 8) as *mut __m256i,
                        wp,
                    );
                }
            }
        }

        if any_active {
            if tb + MBLK < c.s {
                _mm_prefetch(
                    vd.add((base + tb + MBLK) * PACKED_BYTES) as *const i8,
                    _MM_HINT_T0,
                );
            }
            for p in 0..npairs {
                let idx0 = base + tb + 2 * p;
                let idx1 = if 2 * p + 1 < len { idx0 + 1 } else { idx0 };
                let r0 = _mm256_loadu_si256(vd.add(idx0 * PACKED_BYTES) as *const __m256i);
                let r1 = _mm256_loadu_si256(vd.add(idx1 * PACKED_BYTES) as *const __m256i);
                unpack_v_pair_half(r0, r1, &mut v_qtr_lo[p], &mut v_qtr_hi[p]);
            }
            accum_qtr_all_heads(
                &v_qtr_lo,
                npairs,
                w_pairs.0.as_ptr() as *const i32,
                &w_scale.0,
                states,
                group,
                0,
            );
            accum_qtr_all_heads(
                &v_qtr_hi,
                npairs,
                w_pairs.0.as_ptr() as *const i32,
                &w_scale.0,
                states,
                group,
                64,
            );

            for p in 0..npairs {
                let idx0 = base + tb + 2 * p;
                let idx1 = if 2 * p + 1 < len { idx0 + 1 } else { idx0 };
                let r0 = _mm256_loadu_si256(vd.add(idx0 * PACKED_BYTES + 32) as *const __m256i);
                let r1 = _mm256_loadu_si256(vd.add(idx1 * PACKED_BYTES + 32) as *const __m256i);
                unpack_v_pair_half(r0, r1, &mut v_qtr_lo[p], &mut v_qtr_hi[p]);
            }
            accum_qtr_all_heads(
                &v_qtr_lo,
                npairs,
                w_pairs.0.as_ptr() as *const i32,
                &w_scale.0,
                states,
                group,
                32,
            );
            accum_qtr_all_heads(
                &v_qtr_hi,
                npairs,
                w_pairs.0.as_ptr() as *const i32,
                &w_scale.0,
                states,
                group,
                96,
            );
        }

        tb += len;
    }

    for g in 0..group {
        states[g].m = st_m.0[g];
        states[g].l = st_l.0[g];
    }
}

unsafe fn compute_block_scalar_strided(
    c: &Ctx,
    wi: usize,
    kv_stride: usize,
    states: &mut [HeadState],
) {
    for st in states.iter_mut() {
        *st = HeadState::empty();
    }

    if c.nchunks == 0 || c.s == 0 {
        return;
    }
    let kv_h = wi / c.nchunks;
    let chunk = wi % c.nchunks;
    let blk = (c.s + c.nchunks - 1) / c.nchunks;
    let t0 = (chunk * blk).min(c.s);
    let t1 = ((chunk + 1) * blk).min(c.s);
    if t0 >= t1 {
        return;
    }
    let base = kv_h * kv_stride;
    let q_base = (c.q as *const f32).add(kv_h * c.group * HEAD_DIM);
    let kd = c.kd as *const u8;
    let ks = c.ks as *const f32;
    let vd = c.vd as *const u8;
    let vs = c.vs as *const f32;
    let group = c.group;
    let mut scores = [0.0f32; MAX_GROUP];
    let mut exps = [0.0f32; MAX_GROUP];

    for t in t0..t1 {
        let idx = base + t;
        let ksc = *ks.add(idx);
        let vsc = *vs.add(idx);
        let k = unpack_int4_d128_scalar(kd.add(idx * PACKED_BYTES));
        for g in 0..group {
            scores[g] =
                dot_fp32_int4_d128_scalar(q_base.add(g * HEAD_DIM), &k, ksc) * c.attn_scale;
            let d = scores[g] - states[g].m;
            exps[g] = fast_exp(-d.abs());
        }
        let v = unpack_int4_d128_scalar(vd.add(idx * PACKED_BYTES));
        for g in 0..group {
            let score = scores[g];
            let r = exps[g];
            let st = &mut states[g];
            if score > st.m {
                scale_acc_d128_scalar(&mut st.acc, r);
                axpy_int4_d128_scalar(&mut st.acc, vsc, &v);
                st.l = st.l * r + 1.0;
                st.m = score;
            } else {
                st.l += r;
                if r != 0.0 {
                    axpy_int4_d128_scalar(&mut st.acc, r * vsc, &v);
                }
            }
        }
    }
}

pub fn avx2_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

static OVERRIDE_THREADS: AtomicI32 = AtomicI32::new(0);
static OVERRIDE_BLOCK: AtomicI32 = AtomicI32::new(0);

#[cfg(target_arch = "x86_64")]
unsafe fn l2_from_deterministic_leaf(leaf: u32) -> usize {
    for sub in 0..16u32 {
        let r = __cpuid_count(leaf, sub);
        let ctype = r.eax & 0x1f;
        if ctype == 0 {
            break;
        }
        let level = (r.eax >> 5) & 0x7;
        if level == 2 && (ctype == 1 || ctype == 3) {
            let ways = ((r.ebx >> 22) & 0x3ff) as usize + 1;
            let parts = ((r.ebx >> 12) & 0x3ff) as usize + 1;
            let line = (r.ebx & 0xfff) as usize + 1;
            let sets = r.ecx as usize + 1;
            let total_kb = (ways * parts * line * sets) / 1024;
            let max_threads_sharing = (((r.eax >> 14) & 0xfff) as usize + 1).max(1);
            return if max_threads_sharing <= 2 {
                total_kb
            } else {
                (total_kb / max_threads_sharing).max(256)
            };
        }
    }
    0
}

#[cfg(target_arch = "x86_64")]
fn detect_l2_cache_kb_x86() -> usize {
    unsafe {
        if __cpuid(0).eax >= 4 {
            let kb = l2_from_deterministic_leaf(4);
            if kb > 0 {
                return kb;
            }
        }
        let max_ext = __cpuid(0x8000_0000).eax;
        if max_ext >= 0x8000_001d {
            let kb = l2_from_deterministic_leaf(0x8000_001d);
            if kb > 0 {
                return kb;
            }
        }
        if max_ext >= 0x8000_0006 {
            return ((__cpuid(0x8000_0006).ecx >> 16) & 0xffff) as usize;
        }
        0
    }
}

pub fn l2_cache_kb() -> usize {
    static L2_KB: OnceLock<usize> = OnceLock::new();
    *L2_KB.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            detect_l2_cache_kb_x86()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    })
}

fn l2_target_block() -> usize {
    let kb = l2_cache_kb();
    if kb == 0 {
        BLOCK
    } else if kb <= 384 {
        1024
    } else if kb <= 1024 {
        2048
    } else {
        4096
    }
}

pub fn resolve_threads() -> usize {
    let ov = OVERRIDE_THREADS.load(Ordering::Relaxed);
    if ov > 0 {
        return (ov as usize).clamp(1, MAX_THREADS);
    }
    let n = (|| {
        for key in ["APU_NUM_THREADS", "RAYON_NUM_THREADS"] {
            if let Ok(v) = std::env::var(key) {
                if let Ok(n) = v.parse::<usize>() {
                    if n > 0 {
                        return n;
                    }
                }
            }
        }
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })();
    n.clamp(1, MAX_THREADS)
}

fn configured_fixed_block() -> Option<usize> {
    let ov = OVERRIDE_BLOCK.load(Ordering::Relaxed);
    if ov > 0 {
        return Some((ov as usize).clamp(MIN_BLOCK, MAX_BLOCK));
    }
    if ov < 0 {
        return None;
    }
    if let Ok(v) = std::env::var("APU_BLOCK_SIZE") {
        let t = v.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("auto") || t == "0" {
            return None;
        }
        if let Ok(n) = t.parse::<usize>() {
            if n > 0 {
                return Some(n.clamp(MIN_BLOCK, MAX_BLOCK));
            }
        }
    }
    None
}

fn resolve_block_size(s: usize, h_kv: usize, threads: usize) -> usize {
    if let Some(fixed) = configured_fixed_block() {
        return fixed;
    }
    let base = l2_target_block();
    if s == 0 || h_kv == 0 || threads <= 1 {
        return base;
    }
    let min_chunks_per_kv = (2 * threads + h_kv - 1) / h_kv;
    if min_chunks_per_kv <= 1 {
        return base;
    }
    let aligned = ((s / min_chunks_per_kv) / MBLK) * MBLK;
    aligned.clamp(MIN_AUTO_BLOCK, base)
}

pub fn set_num_threads(n: usize) {
    OVERRIDE_THREADS.store(if n > 0 { n.min(MAX_THREADS) as i32 } else { 0 }, Ordering::Relaxed);
}

pub fn set_block_size(block: Option<usize>) {
    let val = match block {
        Some(b) if b > 0 => b.clamp(MIN_BLOCK, MAX_BLOCK) as i32,
        Some(_) => -1,
        None => 0,
    };
    OVERRIDE_BLOCK.store(val, Ordering::Relaxed);
}

fn thread_pool(n: usize) -> Arc<ThreadPool> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
    let mut map = POOLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    map.entry(n)
        .or_insert_with(|| {
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .expect("rayon ThreadPoolBuilder::build failed"),
            )
        })
        .clone()
}

thread_local! {
    static PARTIALS: RefCell<Vec<HeadState>> = RefCell::new(Vec::new());
}

#[cfg(target_arch = "x86_64")]
unsafe fn run_blocks_strided(
    c: &Ctx,
    kv_stride: usize,
    pool: &ThreadPool,
    partials: &mut [HeadState],
) {
    let group = c.group;
    if c.avx2 {
        pool.install(|| {
            partials
                .par_chunks_mut(group)
                .enumerate()
                .for_each(|(wi, st)| compute_block_avx2_strided(c, wi, kv_stride, st));
        });
    } else {
        pool.install(|| {
            partials
                .par_chunks_mut(group)
                .enumerate()
                .for_each(|(wi, st)| compute_block_scalar_strided(c, wi, kv_stride, st));
        });
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn run_blocks_strided(
    c: &Ctx,
    kv_stride: usize,
    pool: &ThreadPool,
    partials: &mut [HeadState],
) {
    let group = c.group;
    pool.install(|| {
        partials
            .par_chunks_mut(group)
            .enumerate()
            .for_each(|(wi, st)| unsafe { compute_block_scalar_strided(c, wi, kv_stride, st) });
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn merge_partials_avx2(c: &Ctx, partials: &[HeadState]) {
    let out_o = c.oo as *mut f32;
    let out_m = c.om as *mut f32;
    let out_l = c.ol as *mut f32;
    for kv_h in 0..c.h_kv {
        for g in 0..c.group {
            let h = kv_h * c.group + g;
            let mut m = EMPTY_M;
            let mut l = 0.0f32;
            let mut acc = [0.0f32; HEAD_DIM];
            for ch in 0..c.nchunks {
                let p = &partials[(kv_h * c.nchunks + ch) * c.group + g];
                if p.l == 0.0 {
                    continue;
                }
                let m_new = if p.m > m { p.m } else { m };
                let e0 = (m - m_new).exp();
                let e1 = (p.m - m_new).exp();
                let ve0 = _mm256_set1_ps(e0);
                let ve1 = _mm256_set1_ps(e1);
                let ap = acc.as_mut_ptr();
                let pp = p.acc.as_ptr();
                for j in 0..16 {
                    let a = _mm256_loadu_ps(ap.add(j * 8));
                    let b = _mm256_loadu_ps(pp.add(j * 8));
                    _mm256_storeu_ps(
                        ap.add(j * 8),
                        _mm256_fmadd_ps(b, ve1, _mm256_mul_ps(a, ve0)),
                    );
                }
                l = l * e0 + p.l * e1;
                m = m_new;
            }
            let base = h * HEAD_DIM;
            if l > 0.0 {
                let vinv = _mm256_set1_ps(1.0 / l);
                let ap = acc.as_ptr();
                let op = out_o.add(base);
                for j in 0..16 {
                    let a = _mm256_loadu_ps(ap.add(j * 8));
                    _mm256_storeu_ps(op.add(j * 8), _mm256_mul_ps(a, vinv));
                }
                *out_m.add(h) = m;
                *out_l.add(h) = l;
            } else {
                let vz = _mm256_setzero_ps();
                let op = out_o.add(base);
                for j in 0..16 {
                    _mm256_storeu_ps(op.add(j * 8), vz);
                }
                *out_m.add(h) = EMPTY_M;
                *out_l.add(h) = 0.0;
            }
        }
    }
}

fn merge_partials(c: &Ctx, partials: &[HeadState]) {
    #[cfg(target_arch = "x86_64")]
    if c.avx2 {
        unsafe { merge_partials_avx2(c, partials) };
        return;
    }
    let out_o = c.oo as *mut f32;
    let out_m = c.om as *mut f32;
    let out_l = c.ol as *mut f32;
    for kv_h in 0..c.h_kv {
        for g in 0..c.group {
            let h = kv_h * c.group + g;
            let mut m = EMPTY_M;
            let mut l = 0.0f32;
            let mut acc = [0.0f32; HEAD_DIM];
            for ch in 0..c.nchunks {
                let p = &partials[(kv_h * c.nchunks + ch) * c.group + g];
                if p.l == 0.0 {
                    continue;
                }
                let m_new = if p.m > m { p.m } else { m };
                let e0 = (m - m_new).exp();
                let e1 = (p.m - m_new).exp();
                for j in 0..HEAD_DIM {
                    acc[j] = acc[j] * e0 + p.acc[j] * e1;
                }
                l = l * e0 + p.l * e1;
                m = m_new;
            }
            let base = h * HEAD_DIM;
            if l > 0.0 {
                let inv = 1.0 / l;
                for j in 0..HEAD_DIM {
                    unsafe { *out_o.add(base + j) = acc[j] * inv };
                }
                unsafe {
                    *out_m.add(h) = m;
                    *out_l.add(h) = l;
                }
            } else {
                for j in 0..HEAD_DIM {
                    unsafe { *out_o.add(base + j) = 0.0 };
                }
                unsafe {
                    *out_m.add(h) = EMPTY_M;
                    *out_l.add(h) = 0.0;
                }
            }
        }
    }
}

/// Symmetric Split-Half INT4 quantization for one `D=128` vector.
/// Low nibble holds `x[j] + 7` (`j < 64`), high nibble holds `x[j + 64] + 7`.
#[inline]
pub fn quantize_split_half_int4(src: &[f32; HEAD_DIM], dst: &mut [u8; PACKED_BYTES]) -> f32 {
    let max_abs = src
        .iter()
        .fold(0.0f32, |m, &v| if v.abs() > m { v.abs() } else { m });
    let scale = max_abs / 7.0;
    if scale == 0.0 || !scale.is_finite() {
        dst.fill(7u8 | (7u8 << 4));
        return 0.0;
    }
    let inv = 1.0 / scale;
    for j in 0..PACKED_BYTES {
        let q0 = (src[j] * inv).round().clamp(-7.0, 7.0) as i32;
        let q1 = (src[j + PACKED_BYTES] * inv).round().clamp(-7.0, 7.0) as i32;
        dst[j] = ((q0 + 7) as u8) | (((q1 + 7) as u8) << 4);
    }
    scale
}

/// Scalar reference for Split-Half INT4 quantization directly from 256 little-endian BF16 bytes.
#[inline]
fn quantize_split_half_int4_bf16_le_scalar(
    src_le: &[u8; HEAD_DIM * 2],
    dst: &mut [u8; PACKED_BYTES],
) -> f32 {
    let mut vals = [0.0f32; HEAD_DIM];
    let mut max_abs = 0.0f32;
    for d in 0..HEAD_DIM {
        let bits = u16::from_le_bytes([src_le[2 * d], src_le[2 * d + 1]]);
        let v = f32::from_bits((bits as u32) << 16);
        vals[d] = v;
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = max_abs / 7.0;
    if scale == 0.0 || !scale.is_finite() {
        dst.fill(7u8 | (7u8 << 4));
        return 0.0;
    }
    let inv = 1.0 / scale;
    for j in 0..PACKED_BYTES {
        let q0 = (vals[j] * inv).round().clamp(-7.0, 7.0) as i32;
        let q1 = (vals[j + PACKED_BYTES] * inv).round().clamp(-7.0, 7.0) as i32;
        dst[j] = ((q0 + 7) as u8) | (((q1 + 7) as u8) << 4);
    }
    scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_split_half_int4_bf16_le_avx2(
    src_le: &[u8; HEAD_DIM * 2],
    dst: &mut [u8; PACKED_BYTES],
) -> f32 {
    #[repr(align(32))]
    struct AlignedF32([f32; HEAD_DIM]);

    let mut vals = AlignedF32([0.0; HEAD_DIM]);
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut vmax = _mm256_setzero_ps();
    let src_ptr = src_le.as_ptr();
    let val_ptr = vals.0.as_mut_ptr();

    for c in 0..16 {
        let raw16 = _mm_loadu_si128(src_ptr.add(c * 16) as *const __m128i);
        let i32s = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(raw16));
        let vf = _mm256_castsi256_ps(i32s);
        _mm256_store_ps(val_ptr.add(c * 8), vf);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, vf));
    }

    let mut max_lanes = [0.0f32; 8];
    _mm256_storeu_ps(max_lanes.as_mut_ptr(), vmax);
    let mut max_abs = 0.0f32;
    for &v in &max_lanes {
        if !v.is_finite() {
            dst.fill(7u8 | (7u8 << 4));
            return 0.0;
        }
        if v > max_abs {
            max_abs = v;
        }
    }

    let scale = max_abs / 7.0;
    if scale == 0.0 || !scale.is_finite() {
        dst.fill(7u8 | (7u8 << 4));
        return 0.0;
    }

    let vinv = _mm256_set1_ps(1.0 / scale);
    let vmin = _mm256_set1_ps(-7.0);
    let vmax_q = _mm256_set1_ps(7.0);
    let voff = _mm256_set1_epi32(7);
    let shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let dst_ptr = dst.as_mut_ptr();

    for c in 0..8 {
        let x0 = _mm256_load_ps(val_ptr.add(c * 8));
        let x1 = _mm256_load_ps(val_ptr.add(64 + c * 8));
        let r0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x0, vinv), vmin), vmax_q);
        let r1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x1, vinv), vmin), vmax_q);
        let q0 = _mm256_add_epi32(_mm256_cvtps_epi32(r0), voff);
        let q1 = _mm256_add_epi32(_mm256_cvtps_epi32(r1), voff);
        let combined = _mm256_or_si256(q0, _mm256_slli_epi32::<4>(q1));
        let bytes256 = _mm256_shuffle_epi8(combined, shuf);
        let lo32 = _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes256)) as u32;
        let hi32 = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(bytes256)) as u32;
        let packed8 = (lo32 as u64) | ((hi32 as u64) << 32);
        std::ptr::copy_nonoverlapping(packed8.to_le_bytes().as_ptr(), dst_ptr.add(c * 8), 8);
    }

    scale
}

/// Fast Split-Half INT4 quantization directly from 256 little-endian BF16 bytes (`D=128`).
#[inline]
pub fn quantize_split_half_int4_bf16_le(
    src_le: &[u8; HEAD_DIM * 2],
    dst: &mut [u8; PACKED_BYTES],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_enabled() {
            // SAFETY: `avx2_enabled()` verifies runtime AVX2 support.
            return unsafe { quantize_split_half_int4_bf16_le_avx2(src_le, dst) };
        }
    }
    quantize_split_half_int4_bf16_le_scalar(src_le, dst)
}

/// Dequantizes one Split-Half INT4 `D=128` vector back to `f32`.
#[inline]
pub fn dequantize_split_half_int4(src: &[u8; PACKED_BYTES], scale: f32, dst: &mut [f32; HEAD_DIM]) {
    for j in 0..PACKED_BYTES {
        let b = src[j];
        dst[j] = ((b & 0x0f) as i32 - 7) as f32 * scale;
        dst[j + PACKED_BYTES] = ((b >> 4) as i32 - 7) as f32 * scale;
    }
}

/// GQA-aware Online-Softmax attention over strided head-major Split-Half INT4 KV pools.
#[allow(clippy::too_many_arguments)]
pub fn attend_int4_d128_strided(
    q: &[f32],
    k_data: &[u8],
    k_scale: &[f32],
    v_data: &[u8],
    v_scale: &[f32],
    h_q: usize,
    h_kv: usize,
    s_middle: usize,
    kv_stride: usize,
    attn_scale: f32,
    out_o: &mut [f32],
    out_m: &mut [f32],
    out_l: &mut [f32],
) -> Result<(), String> {
    if h_q == 0 || h_kv == 0 || !h_q.is_multiple_of(h_kv) {
        return Err(format!("invalid GQA head counts: h_q={h_q}, h_kv={h_kv}"));
    }
    let group = h_q / h_kv;
    if group > MAX_GROUP {
        return Err(format!("GQA group {group} exceeds MAX_GROUP={MAX_GROUP}"));
    }
    if kv_stride < s_middle {
        return Err(format!("kv_stride {kv_stride} < s_middle {s_middle}"));
    }
    if q.len() < h_q * HEAD_DIM
        || out_o.len() < h_q * HEAD_DIM
        || out_m.len() < h_q
        || out_l.len() < h_q
    {
        return Err("query or output slice too small".into());
    }
    if s_middle == 0 {
        out_o[..h_q * HEAD_DIM].fill(0.0);
        out_m[..h_q].fill(EMPTY_M);
        out_l[..h_q].fill(0.0);
        return Ok(());
    }
    let need_rows = h_kv
        .checked_mul(kv_stride)
        .ok_or_else(|| "kv stride overflow".to_owned())?;
    let need_bytes = need_rows
        .checked_mul(PACKED_BYTES)
        .ok_or_else(|| "kv bytes overflow".to_owned())?;
    if k_data.len() < need_bytes
        || v_data.len() < need_bytes
        || k_scale.len() < need_rows
        || v_scale.len() < need_rows
    {
        return Err("KV pool slices smaller than h_kv * kv_stride".into());
    }

    let threads = resolve_threads();
    let block = resolve_block_size(s_middle, h_kv, threads);
    let nchunks = (s_middle + block - 1) / block;
    let total = h_kv
        .checked_mul(nchunks)
        .and_then(|v| v.checked_mul(group))
        .ok_or_else(|| "partials count overflow".to_owned())?;

    let c = Ctx {
        q: q.as_ptr() as usize,
        kd: k_data.as_ptr() as usize,
        ks: k_scale.as_ptr() as usize,
        vd: v_data.as_ptr() as usize,
        vs: v_scale.as_ptr() as usize,
        oo: out_o.as_mut_ptr() as usize,
        om: out_m.as_mut_ptr() as usize,
        ol: out_l.as_mut_ptr() as usize,
        h_kv,
        group,
        s: s_middle,
        nchunks,
        attn_scale,
        avx2: avx2_enabled(),
        threads,
    };

    let pool = thread_pool(c.threads);
    PARTIALS.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < total {
            buf.resize(total, HeadState::empty());
        }
        let partials = &mut buf[..total];
        unsafe { run_blocks_strided(&c, kv_stride, &pool, partials) };
        merge_partials(&c, partials);
    });
    Ok(())
}

/// Exact Online-Softmax merge of GPU branch `(o_gpu, m_gpu, l_gpu)` and CPU
/// Middle branch `(o_cpu, m_cpu, l_cpu)` for `h_q` heads of width `head_dim`.
#[allow(clippy::too_many_arguments)]
pub fn merge_online_softmax(
    o_gpu: &[f32],
    m_gpu: &[f32],
    l_gpu: &[f32],
    o_cpu: &[f32],
    m_cpu: &[f32],
    l_cpu: &[f32],
    h_q: usize,
    head_dim: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let elems = h_q
        .checked_mul(head_dim)
        .ok_or_else(|| "merge_online_softmax element overflow".to_owned())?;
    if o_gpu.len() < elems
        || o_cpu.len() < elems
        || out.len() < elems
        || m_gpu.len() < h_q
        || l_gpu.len() < h_q
        || m_cpu.len() < h_q
        || l_cpu.len() < h_q
    {
        return Err("merge_online_softmax slice length mismatch".into());
    }
    for h in 0..h_q {
        let base = h * head_dim;
        let lg = l_gpu[h];
        let lc = l_cpu[h];
        if lc <= 0.0 && lg <= 0.0 {
            out[base..base + head_dim].fill(0.0);
            continue;
        }
        if lc <= 0.0 {
            out[base..base + head_dim].copy_from_slice(&o_gpu[base..base + head_dim]);
            continue;
        }
        if lg <= 0.0 {
            out[base..base + head_dim].copy_from_slice(&o_cpu[base..base + head_dim]);
            continue;
        }
        let mg = m_gpu[h];
        let mc = m_cpu[h];
        let m = mg.max(mc);
        let wg = lg * (mg - m).exp();
        let wc = lc * (mc - m).exp();
        let inv = 1.0 / (wg + wc);
        let ag = wg * inv;
        let ac = wc * inv;
        for d in 0..head_dim {
            out[base + d] = ag * o_gpu[base + d] + ac * o_cpu[base + d];
        }
    }
    Ok(())
}
