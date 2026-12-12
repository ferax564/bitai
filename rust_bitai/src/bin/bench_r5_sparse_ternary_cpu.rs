//! Round 5 Bet C: sparse + 2-bit ternary (`Compact2Bit128`) SwiGLU MLP decode GEMV on CPU.
//!
//! Zero crates. Kernels (all checked against scalar references):
//!   dense f32 (FMA), dense f16 (F16C), dense Q4_0 (4.5 bpw, llama.cpp layout),
//!   dense Compact2Bit128 (2.125 bpw, multiply-free add/sub inner loop),
//!   end-to-end sparse Compact2Bit128 = 1-bit XNOR row-sketch predictor (scalar threshold, no sort)
//!   + row-sparse gate/up (gate_i and up_i adjacent, one contiguous stream per neuron)
//!   + column-sparse down (column-major, one contiguous stream per active neuron).
//! AVX2 on x86_64, NEON on aarch64, scalar elsewhere.
//!
//! Run: `bench_r5_sparse_ternary_cpu [--threads N] [--shape q25|q3|all] [--quick]`

use std::cell::UnsafeCell;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex};
use std::time::Instant;

static USE512: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HUGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Zeroed, untouched allocation; with --hugepages, madvise(MADV_HUGEPAGE) before first touch.
/// Only for types where all-zero bits are a valid value (ints, floats).
fn big<T: Copy>(n: usize) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    let lay = std::alloc::Layout::array::<T>(n).unwrap();
    let p = unsafe { std::alloc::alloc_zeroed(lay) } as *mut T;
    assert!(!p.is_null());
    #[cfg(target_os = "linux")]
    if HUGE.load(Ordering::Relaxed) {
        extern "C" {
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        const HP: usize = 2 << 20;
        let (a0, end) = (p as usize, p as usize + lay.size());
        let a = (a0 + HP - 1) & !(HP - 1);
        if a < end {
            unsafe { madvise(a as *mut u8, end - a, 14) }; // 14 = MADV_HUGEPAGE
        }
    }
    unsafe { Vec::from_raw_parts(p, n, n) }
}

fn anon_huge_kb() -> String {
    std::fs::read_to_string("/proc/self/smaps_rollup")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("AnonHugePages"))
                .map(|l| l.split_whitespace().nth(1).unwrap_or("?").to_string())
        })
        .unwrap_or_else(|| "n/a".into())
}

const SK_WORDS: usize = 4; // 256-bit row sketch
const G_SCALE: f32 = 1.0 / 8_388_608.0; // global multiplier for i16 ternary block scales
const N_TOK: usize = 16; // distinct input tokens cycled
const N_XPOOL: usize = 64; // activation vectors (enough for B=16 x 4 tokens)
const T2_RING: usize = 36; // Qwen2.5-3B and Qwen3-4B both have 36 layers
const RING_MIN_BYTES: usize = 256 << 20; // dense rings: >= 8x the 32 MiB L3

// ---------------------------------------------------------------- utils
struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self {
        Rng(s.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in (0, 1)
    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (u, v) = (self.f32(), self.f32());
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
    fn fill(&mut self, b: &mut [u8]) {
        for c in b.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let (mut e2, mut m2) = (113u32, m);
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | (0xff << 23) | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
fn f32_to_f16(f: f32) -> u16 {
    let b = f.to_bits();
    let s = ((b >> 16) & 0x8000) as u32;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        return s as u16; // shortcut: flush subnormals, generator never produces them
    }
    if e >= 31 {
        return (s | 0x7c00) as u16;
    }
    let mut h = s | ((e as u32) << 10) | (m >> 13);
    if (m >> 12) & 1 == 1 {
        h += 1;
    }
    h as u16
}

fn silu(g: f32) -> f32 {
    g / (1.0 + (-g).exp())
}

/// SwiGLU neuron value from integer gate/up dots (shared by sparse kernel and dense reference).
fn neuron_h(g: i64, u: i64, k: f32) -> f32 {
    silu(g as f32 * k) * (u as f32 * k)
}

fn coef_q(h: f32, sc: i16, inv: f32) -> i8 {
    (h * sc as f32 * inv).round().clamp(-127.0, 127.0) as i8
}

#[derive(Clone, Default)]
struct I8Act {
    v: Vec<i8>,
    s: f32,
}

fn quant_i8(x: &[f32], a: &mut I8Act) {
    let mx = x.iter().fold(0f32, |m, &v| m.max(v.abs()));
    let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
    a.v.resize(x.len(), 0);
    for (o, &v) in a.v.iter_mut().zip(x) {
        *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    a.s = if mx > 0.0 { mx / 127.0 } else { 0.0 };
}

fn flush16(a16: &mut [i16], a32: &mut [i32], d: usize) {
    for r in 0..d {
        a32[r] += a16[r] as i32;
        a16[r] = 0;
    }
}

fn split(n: usize, tid: usize, nt: usize) -> (usize, usize) {
    (n * tid / nt, n * (tid + 1) / nt)
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (y as f64).powi(2);
    }
    (num / den.max(1e-300)).sqrt()
}

fn simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static S: OnceLock<bool> = OnceLock::new();
        *S.get_or_init(|| {
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

fn use512() -> bool {
    USE512.load(Ordering::Relaxed)
}

fn simd_name() -> &'static str {
    if use512() {
        "AVX-512BW/VNNI (T2, Q4_0) + AVX2/F16C (f32, f16)"
    } else if !simd() {
        "scalar"
    } else if cfg!(target_arch = "x86_64") {
        "AVX2+FMA+F16C"
    } else {
        "NEON"
    }
}

// ---------------------------------------------------------------- scalar references
mod sc {
    pub fn dot_f32(w: &[f32], x: &[f32]) -> f32 {
        w.iter().zip(x).map(|(a, b)| a * b).sum()
    }
    pub fn dot_f16(w: &[u16], x: &[f32]) -> f32 {
        w.iter()
            .zip(x)
            .map(|(&a, b)| super::f16_to_f32(a) * b)
            .sum()
    }
    /// Q4_0: block of 32 = f16 scale + 16 bytes; byte j = elem j (low nibble) | elem j+16 (high).
    pub fn dot_q4(qs: &[u8], d: &[u16], x: &[i8]) -> f32 {
        let mut acc = 0f32;
        for b in 0..d.len() {
            let mut s = 0i32;
            for j in 0..16 {
                let q = qs[16 * b + j];
                s += ((q & 15) as i32 - 8) * x[32 * b + j] as i32;
                s += ((q >> 4) as i32 - 8) * x[32 * b + 16 + j] as i32;
            }
            acc += super::f16_to_f32(d[b]) * s as f32;
        }
        acc
    }
    /// trit j of a Compact2Bit128 vector: block j/128 = [pos 16 B][neg 16 B], bit r%8 of byte r/8.
    pub fn trit(bits: &[u8], j: usize) -> i32 {
        let (b, r) = (j / 128, j % 128);
        let p = (bits[32 * b + r / 8] >> (r % 8)) & 1;
        let n = (bits[32 * b + 16 + r / 8] >> (r % 8)) & 1;
        p as i32 - n as i32
    }
    pub fn dot_t2(bits: &[u8], sc: &[i16], x: &[i8]) -> i64 {
        let mut acc = 0i64;
        for b in 0..sc.len() {
            let s: i32 = (0..128)
                .map(|r| trit(bits, 128 * b + r) * x[128 * b + r] as i32)
                .sum();
            acc += s as i64 * sc[b] as i64;
        }
        acc
    }
    /// acc[r] += sum_k w8[k, r/128] * trit(col active[k], r)
    pub fn col_sparse_t2(cbits: &[u8], d: usize, active: &[u32], w8: &[i8], acc: &mut [i32]) {
        let (nbd, cb) = (d / 128, d / 4);
        for (k, &i) in active.iter().enumerate() {
            let col = &cbits[i as usize * cb..(i as usize + 1) * cb];
            for r in 0..d {
                acc[r] += trit(col, r) * w8[k * nbd + r / 128] as i32;
            }
        }
    }
}

// ---------------------------------------------------------------- AVX2
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn consts() -> (__m256i, __m256i) {
        (
            _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            ),
            _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
                -128, 1, 2, 4, 8, 16, 32, 64, -128,
            ),
        )
    }

    #[inline(always)]
    unsafe fn rd32(p: *const u8) -> i32 {
        (p as *const i32).read_unaligned()
    }

    // 32 bits -> 32 byte masks (0xFF where bit set), natural order: set1 + vpshufb + vpand + vpcmpeqb.
    macro_rules! expand {
        ($p:expr, $shuf:expr, $bit:expr) => {{
            let v = _mm256_shuffle_epi8(_mm256_set1_epi32($p), $shuf);
            _mm256_cmpeq_epi8(_mm256_and_si256(v, $bit), $bit)
        }};
    }
    // 32 trits of chunk c of the block at bp as i8 {-1,0,+1}
    macro_rules! trits32 {
        ($bp:expr, $c:expr, $shuf:expr, $bit:expr) => {{
            let mp = expand!(rd32($bp.add(4 * $c)), $shuf, $bit);
            let mn = expand!(rd32($bp.add(16 + 4 * $c)), $shuf, $bit);
            _mm256_sub_epi8(mn, mp)
        }};
    }

    #[inline(always)]
    pub unsafe fn prefetch(p: *const u8, bytes: usize) {
        let mut o = 0;
        while o < bytes {
            _mm_prefetch::<_MM_HINT_T0>(p.add(o) as *const i8);
            o += 64;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(w: &[f32], x: &[f32]) -> f32 {
        let (n, wp, xp) = (w.len(), w.as_ptr(), x.as_ptr());
        let mut a = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for k in 0..4 {
                a[k] = _mm256_fmadd_ps(
                    _mm256_loadu_ps(wp.add(i + 8 * k)),
                    _mm256_loadu_ps(xp.add(i + 8 * k)),
                    a[k],
                );
            }
            i += 32;
        }
        let mut s = hsum_ps(_mm256_add_ps(
            _mm256_add_ps(a[0], a[1]),
            _mm256_add_ps(a[2], a[3]),
        ));
        while i < n {
            s += w[i] * x[i];
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16(w: &[u16], x: &[f32]) -> f32 {
        let (n, wp, xp) = (w.len(), w.as_ptr(), x.as_ptr());
        let mut a = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for k in 0..4 {
                let wv = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 8 * k) as *const __m128i));
                a[k] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xp.add(i + 8 * k)), a[k]);
            }
            i += 32;
        }
        let mut s = hsum_ps(_mm256_add_ps(
            _mm256_add_ps(a[0], a[1]),
            _mm256_add_ps(a[2], a[3]),
        ));
        while i < n {
            s += super::f16_to_f32(w[i]) * x[i];
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4(qs: &[u8], d: &[u16], x: &[i8]) -> f32 {
        let nb = d.len();
        let m4 = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let mut scl = [0f32; 8];
        for b in 0..nb {
            if b % 8 == 0 {
                if b + 8 <= nb {
                    let v = _mm256_cvtph_ps(_mm_loadu_si128(d.as_ptr().add(b) as *const __m128i));
                    _mm256_storeu_ps(scl.as_mut_ptr(), v);
                } else {
                    for j in 0..nb - b {
                        scl[j] = super::f16_to_f32(d[b + j]);
                    }
                }
            }
            let q = _mm_loadu_si128(qs.as_ptr().add(16 * b) as *const __m128i);
            let lo = _mm_and_si128(q, m4);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), m4);
            let qv = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
            let xv = _mm256_loadu_si256(x.as_ptr().add(32 * b) as *const __m256i);
            let p = _mm256_maddubs_epi16(_mm256_sign_epi8(qv, qv), _mm256_sign_epi8(xv, qv));
            let s = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(scl[b % 8]), s, acc);
        }
        hsum_ps(acc)
    }

    /// Multiply-free: trits select +x / -x / 0 via vpsignb, pairwise-summed by maddubs(1, .).
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_t2(bits: &[u8], sc: &[i16], x: &[i8]) -> i64 {
        let (shuf, bit) = consts();
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut lo = _mm256_setzero_si256();
        let mut hi = lo;
        for b in 0..sc.len() {
            let bp = bits.as_ptr().add(32 * b);
            let xp = x.as_ptr().add(128 * b);
            let mut s16 = _mm256_setzero_si256();
            for c in 0..4 {
                let t = trits32!(bp, c, shuf, bit);
                let xv = _mm256_loadu_si256(xp.add(32 * c) as *const __m256i);
                s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(xv, t)));
            }
            // |lane| <= 16*127 = 2032; *|scale| <= 32768 -> 6.7e7, fits i32 before widening
            let m = _mm256_mullo_epi32(
                _mm256_madd_epi16(s16, ones16),
                _mm256_set1_epi32(sc[b] as i32),
            );
            lo = _mm256_add_epi64(lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(m)));
            hi = _mm256_add_epi64(hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(m)));
        }
        let mut o = [0i64; 4];
        _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, _mm256_add_epi64(lo, hi));
        o.iter().sum()
    }

    #[target_feature(enable = "avx2")]
    unsafe fn group<const G: usize>(
        cp: [*const u8; 4],
        w: &[i8],
        nbd: usize,
        acc16: *mut i16,
        shuf: __m256i,
        bit: __m256i,
    ) {
        for blk in 0..nbd {
            let mut wv = [_mm256_setzero_si256(); G];
            for k in 0..G {
                wv[k] = _mm256_set1_epi8(*w.get_unchecked(k * nbd + blk));
            }
            for c in 0..4 {
                let mut lo = _mm256_setzero_si256();
                let mut hi = lo;
                for k in 0..G {
                    let bp = cp[k].add(32 * blk);
                    let s = _mm256_sign_epi8(wv[k], trits32!(bp, c, shuf, bit));
                    lo = _mm256_add_epi16(lo, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s)));
                    hi = _mm256_add_epi16(
                        hi,
                        _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(s)),
                    );
                }
                let ap = acc16.add(blk * 128 + 32 * c) as *mut __m256i;
                _mm256_storeu_si256(ap, _mm256_add_epi16(_mm256_loadu_si256(ap), lo));
                _mm256_storeu_si256(
                    ap.add(1),
                    _mm256_add_epi16(_mm256_loadu_si256(ap.add(1)), hi),
                );
            }
        }
    }

    /// Column-sparse down: groups of 4 active columns accumulate in i16 (<= 4*127 per group),
    /// flushed to i32 every 64 groups (64*508 = 32512 < 32767).
    #[target_feature(enable = "avx2")]
    pub unsafe fn col_sparse_t2(
        cbits: &[u8],
        d: usize,
        active: &[u32],
        w8: &[i8],
        acc32: &mut [i32],
        acc16: &mut [i16],
    ) {
        let (shuf, bit) = consts();
        let (nbd, cb) = (d / 128, d / 4);
        acc16[..d].fill(0);
        let base = cbits.as_ptr();
        let (mut since, mut k0) = (0, 0);
        while k0 < active.len() {
            let g = (active.len() - k0).min(4);
            // columns are only 512-640 B: too short for the HW streamer, so prefetch the next group
            for k in k0 + g..(k0 + g + 4).min(active.len()) {
                prefetch(base.add(active[k] as usize * cb), cb);
            }
            let mut cp = [base; 4];
            for k in 0..g {
                cp[k] = base.add(active[k0 + k] as usize * cb);
            }
            let w = &w8[k0 * nbd..];
            let a16 = acc16.as_mut_ptr();
            match g {
                4 => group::<4>(cp, w, nbd, a16, shuf, bit),
                3 => group::<3>(cp, w, nbd, a16, shuf, bit),
                2 => group::<2>(cp, w, nbd, a16, shuf, bit),
                _ => group::<1>(cp, w, nbd, a16, shuf, bit),
            }
            k0 += g;
            since += 1;
            if since == 64 {
                super::flush16(acc16, acc32, d);
                since = 0;
            }
        }
        super::flush16(acc16, acc32, d);
    }
}

// ---------------------------------------------------------------- AVX-512 (bonus, --isa avx512)
#[cfg(target_arch = "x86_64")]
mod x512 {
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni")
            && super::simd()
    }

    #[inline(always)]
    unsafe fn rd64(p: *const u8) -> u64 {
        (p as *const u64).read_unaligned()
    }

    /// Bit-planes are used directly as k-masks: x where pos, -x where neg, 0 elsewhere (2 ops / 64 trits).
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn dot_t2(bits: &[u8], sc: &[i16], x: &[i8]) -> i64 {
        let (ones8, ones16, z) = (
            _mm512_set1_epi8(1),
            _mm512_set1_epi16(1),
            _mm512_setzero_si512(),
        );
        let mut acc = z;
        for b in 0..sc.len() {
            let (bp, xp) = (bits.as_ptr().add(32 * b), x.as_ptr().add(128 * b));
            let mut s16 = z;
            for h in 0..2 {
                let xv = _mm512_loadu_si512(xp.add(64 * h) as *const _);
                let v = _mm512_mask_sub_epi8(
                    _mm512_maskz_mov_epi8(rd64(bp.add(8 * h)), xv),
                    rd64(bp.add(16 + 8 * h)),
                    z,
                    xv,
                );
                s16 = _mm512_add_epi16(s16, _mm512_maddubs_epi16(ones8, v));
            }
            let m = _mm512_mullo_epi32(
                _mm512_madd_epi16(s16, ones16),
                _mm512_set1_epi32(sc[b] as i32),
            );
            acc = _mm512_add_epi64(acc, _mm512_cvtepi32_epi64(_mm512_castsi512_si256(m)));
            acc = _mm512_add_epi64(
                acc,
                _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(m)),
            );
        }
        _mm512_reduce_add_epi64(acc)
    }

    /// Q4_0 with VNNI: dpbusd(q_u4, x) - dpbusd(8, x), two blocks per zmm. Requires even block count.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,f16c")]
    pub unsafe fn dot_q4(qs: &[u8], d: &[u16], x: &[i8]) -> f32 {
        let nb = d.len();
        let (m4, eight, z) = (
            _mm256_set1_epi8(15),
            _mm512_set1_epi8(8),
            _mm512_setzero_si512(),
        );
        let mut acc = _mm512_setzero_ps();
        let mut scl = [0f32; 8];
        let mut b = 0;
        while b < nb {
            if b % 8 == 0 {
                if b + 8 <= nb {
                    _mm256_storeu_ps(
                        scl.as_mut_ptr(),
                        _mm256_cvtph_ps(_mm_loadu_si128(d.as_ptr().add(b) as *const __m128i)),
                    );
                } else {
                    for j in 0..nb - b {
                        scl[j] = super::f16_to_f32(d[b + j]);
                    }
                }
            }
            let q = _mm256_loadu_si256(qs.as_ptr().add(16 * b) as *const __m256i);
            let (lo, hi) = (
                _mm256_and_si256(q, m4),
                _mm256_and_si256(_mm256_srli_epi16::<4>(q), m4),
            );
            let zq = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi); // [lo0 lo1 hi0 hi1]
            let zq = _mm512_shuffle_i64x2::<0b11_01_10_00>(zq, zq); // [lo0 hi0 lo1 hi1]
            let xv = _mm512_loadu_si512(x.as_ptr().add(32 * b) as *const _);
            let dp = _mm512_sub_epi32(
                _mm512_dpbusd_epi32(z, zq, xv),
                _mm512_dpbusd_epi32(z, eight, xv),
            );
            let sv = _mm512_mask_blend_ps(
                0xFF00,
                _mm512_set1_ps(scl[b % 8]),
                _mm512_set1_ps(scl[b % 8 + 1]),
            );
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), sv, acc);
            b += 2;
        }
        _mm512_reduce_add_ps(acc)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn group<const G: usize>(cp: [*const u8; 4], w: &[i8], nbd: usize, acc16: *mut i16) {
        let z = _mm512_setzero_si512();
        for blk in 0..nbd {
            let mut wv = [z; G];
            for k in 0..G {
                wv[k] = _mm512_set1_epi8(*w.get_unchecked(k * nbd + blk));
            }
            for h in 0..2 {
                let (mut lo, mut hi) = (z, z);
                for k in 0..G {
                    let bp = cp[k].add(32 * blk);
                    let v = _mm512_mask_sub_epi8(
                        _mm512_maskz_mov_epi8(rd64(bp.add(8 * h)), wv[k]),
                        rd64(bp.add(16 + 8 * h)),
                        z,
                        wv[k],
                    );
                    lo = _mm512_add_epi16(lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v)));
                    hi = _mm512_add_epi16(
                        hi,
                        _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64::<1>(v)),
                    );
                }
                let ap = acc16.add(blk * 128 + 64 * h) as *mut __m512i;
                _mm512_storeu_si512(
                    ap as *mut _,
                    _mm512_add_epi16(_mm512_loadu_si512(ap as *const _), lo),
                );
                _mm512_storeu_si512(
                    ap.add(1) as *mut _,
                    _mm512_add_epi16(_mm512_loadu_si512(ap.add(1) as *const _), hi),
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn col_sparse_t2(
        cbits: &[u8],
        d: usize,
        active: &[u32],
        w8: &[i8],
        acc32: &mut [i32],
        acc16: &mut [i16],
    ) {
        let (nbd, cb) = (d / 128, d / 4);
        acc16[..d].fill(0);
        let base = cbits.as_ptr();
        let (mut since, mut k0) = (0, 0);
        while k0 < active.len() {
            let g = (active.len() - k0).min(4);
            for k in k0 + g..(k0 + g + 4).min(active.len()) {
                super::x86::prefetch(base.add(active[k] as usize * cb), cb);
            }
            let mut cp = [base; 4];
            for k in 0..g {
                cp[k] = base.add(active[k0 + k] as usize * cb);
            }
            let (w, a16) = (&w8[k0 * nbd..], acc16.as_mut_ptr());
            match g {
                4 => group::<4>(cp, w, nbd, a16),
                3 => group::<3>(cp, w, nbd, a16),
                2 => group::<2>(cp, w, nbd, a16),
                _ => group::<1>(cp, w, nbd, a16),
            }
            k0 += g;
            since += 1;
            if since == 64 {
                super::flush16(acc16, acc32, d);
                since = 0;
            }
        }
        super::flush16(acc16, acc32, d);
    }
}

// ---------------------------------------------------------------- NEON
#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    #[inline(always)]
    unsafe fn trits16(bp: *const u8, c: usize, bit: uint8x16_t) -> int8x16_t {
        let mp = vtstq_u8(
            vcombine_u8(vdup_n_u8(*bp.add(2 * c)), vdup_n_u8(*bp.add(2 * c + 1))),
            bit,
        );
        let mn = vtstq_u8(
            vcombine_u8(
                vdup_n_u8(*bp.add(16 + 2 * c)),
                vdup_n_u8(*bp.add(17 + 2 * c)),
            ),
            bit,
        );
        vsubq_s8(vreinterpretq_s8_u8(mn), vreinterpretq_s8_u8(mp))
    }

    pub unsafe fn dot_f32(w: &[f32], x: &[f32]) -> f32 {
        let (n, wp, xp) = (w.len(), w.as_ptr(), x.as_ptr());
        let mut a = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 16 <= n {
            for k in 0..4 {
                a[k] = vfmaq_f32(
                    a[k],
                    vld1q_f32(wp.add(i + 4 * k)),
                    vld1q_f32(xp.add(i + 4 * k)),
                );
            }
            i += 16;
        }
        let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
        while i < n {
            s += w[i] * x[i];
            i += 1;
        }
        s
    }

    pub unsafe fn dot_q4(qs: &[u8], d: &[u16], x: &[i8]) -> f32 {
        let m4 = vdupq_n_u8(15);
        let e = vdupq_n_s8(8);
        let mut acc = 0f32;
        for b in 0..d.len() {
            let q = vld1q_u8(qs.as_ptr().add(16 * b));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4)), e);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), e);
            let x0 = vld1q_s8(x.as_ptr().add(32 * b));
            let x1 = vld1q_s8(x.as_ptr().add(32 * b + 16));
            let mut s = vpaddlq_s16(vmull_s8(vget_low_s8(lo), vget_low_s8(x0)));
            s = vpadalq_s16(s, vmull_high_s8(lo, x0));
            s = vpadalq_s16(s, vmull_s8(vget_low_s8(hi), vget_low_s8(x1)));
            s = vpadalq_s16(s, vmull_high_s8(hi, x1));
            acc += super::f16_to_f32(d[b]) * vaddvq_s32(s) as f32;
        }
        acc
    }

    pub unsafe fn dot_t2(bits: &[u8], sc: &[i16], x: &[i8]) -> i64 {
        let bit = vld1q_u8(BITS.as_ptr());
        let mut acc = vdupq_n_s64(0);
        for b in 0..sc.len() {
            let bp = bits.as_ptr().add(32 * b);
            let xp = x.as_ptr().add(128 * b);
            let mut s16 = vdupq_n_s16(0);
            for c in 0..8 {
                s16 = vpadalq_s8(s16, vmulq_s8(vld1q_s8(xp.add(16 * c)), trits16(bp, c, bit)));
            }
            acc = vpadalq_s32(acc, vmulq_n_s32(vpaddlq_s16(s16), sc[b] as i32));
        }
        vaddvq_s64(acc)
    }

    pub unsafe fn col_sparse_t2(
        cbits: &[u8],
        d: usize,
        active: &[u32],
        w8: &[i8],
        acc32: &mut [i32],
        acc16: &mut [i16],
    ) {
        let bit = vld1q_u8(BITS.as_ptr());
        let (nbd, cb) = (d / 128, d / 4);
        acc16[..d].fill(0);
        let (mut since, mut k0) = (0, 0);
        while k0 < active.len() {
            let g = (active.len() - k0).min(4);
            let a16 = acc16.as_mut_ptr();
            for blk in 0..nbd {
                for c in 0..8 {
                    let (mut lo, mut hi) = (vdupq_n_s16(0), vdupq_n_s16(0));
                    for k in 0..g {
                        let bp = cbits.as_ptr().add(active[k0 + k] as usize * cb + 32 * blk);
                        let s = vmulq_s8(vdupq_n_s8(w8[(k0 + k) * nbd + blk]), trits16(bp, c, bit));
                        lo = vaddq_s16(lo, vmovl_s8(vget_low_s8(s)));
                        hi = vaddq_s16(hi, vmovl_high_s8(s));
                    }
                    let ap = a16.add(blk * 128 + 16 * c);
                    vst1q_s16(ap, vaddq_s16(vld1q_s16(ap), lo));
                    vst1q_s16(ap.add(8), vaddq_s16(vld1q_s16(ap.add(8)), hi));
                }
            }
            k0 += g;
            since += 1;
            if since == 64 {
                super::flush16(acc16, acc32, d);
                since = 0;
            }
        }
        super::flush16(acc16, acc32, d);
    }
}

// ---------------------------------------------------------------- dispatch
#[allow(unreachable_code)]
fn dot_f32(w: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd() {
        return unsafe { x86::dot_f32(w, x) };
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { arm::dot_f32(w, x) };
    sc::dot_f32(w, x)
}
fn dot_f16(w: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd() {
        return unsafe { x86::dot_f16(w, x) };
    }
    sc::dot_f16(w, x) // shortcut: no NEON f16 (f16 types unstable in Rust), x86 F16C is the benchmark target
}
#[allow(unreachable_code)]
fn dot_q4(qs: &[u8], d: &[u16], x: &[i8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use512() && d.len() % 2 == 0 {
        return unsafe { x512::dot_q4(qs, d, x) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd() {
        return unsafe { x86::dot_q4(qs, d, x) };
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { arm::dot_q4(qs, d, x) };
    sc::dot_q4(qs, d, x)
}
#[allow(unreachable_code)]
fn dot_t2(bits: &[u8], s: &[i16], x: &[i8]) -> i64 {
    debug_assert!(bits.len() >= 32 * s.len() && x.len() >= 128 * s.len());
    #[cfg(target_arch = "x86_64")]
    if use512() {
        return unsafe { x512::dot_t2(bits, s, x) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd() {
        return unsafe { x86::dot_t2(bits, s, x) };
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { arm::dot_t2(bits, s, x) };
    sc::dot_t2(bits, s, x)
}
#[allow(unreachable_code)]
fn col_sparse_t2(cbits: &[u8], d: usize, act: &[u32], w8: &[i8], a32: &mut [i32], a16: &mut [i16]) {
    assert!(w8.len() >= act.len() * (d / 128) && a32.len() >= d && a16.len() >= d);
    assert!(act
        .iter()
        .all(|&i| (i as usize + 1) * (d / 4) <= cbits.len()));
    #[cfg(target_arch = "x86_64")]
    if use512() {
        return unsafe { x512::col_sparse_t2(cbits, d, act, w8, a32, a16) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd() {
        return unsafe { x86::col_sparse_t2(cbits, d, act, w8, a32, a16) };
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { arm::col_sparse_t2(cbits, d, act, w8, a32, a16) };
    sc::col_sparse_t2(cbits, d, act, w8, a32)
}
#[inline(always)]
fn prefetch(_p: *const u8, _bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        x86::prefetch(_p, _bytes)
    }
}

// ---------------------------------------------------------------- storage
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    d: usize,
    h: usize,
}
#[derive(Clone, Copy, PartialEq)]
enum Mat {
    Gu, // 2H rows of length D: row 2i = gate_i, row 2i+1 = up_i (one contiguous stream per neuron)
    Dn, // D rows of length H (row-major down_proj)
}
fn rlen(s: Shape, m: Mat) -> usize {
    match m {
        Mat::Gu => s.d,
        Mat::Dn => s.h,
    }
}
fn rows(s: Shape, m: Mat) -> usize {
    match m {
        Mat::Gu => 2 * s.h,
        Mat::Dn => s.d,
    }
}
fn ring_len(layer_bytes: usize) -> usize {
    RING_MIN_BYTES.div_ceil(layer_bytes).max(2)
}

trait Fmt: Sync {
    type A: Send + Sync;
    fn name(&self) -> &'static str;
    fn act(&self, n: usize) -> Self::A;
    fn quant(x: &[f32], a: &mut Self::A);
    fn dot(&self, l: usize, m: Mat, row: usize, a: &Self::A) -> f32;
    fn dot_ref(&self, l: usize, m: Mat, row: usize, a: &Self::A) -> f32;
    fn layers(&self) -> usize;
    fn layer_bytes(&self) -> usize;
}

struct F32Store {
    s: Shape,
    w: Vec<[Vec<f32>; 2]>,
}
impl F32Store {
    fn new(s: Shape, layers: usize, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let mut g = |n: usize| -> Vec<f32> {
            let mut v = big::<f32>(n);
            v.iter_mut()
                .for_each(|x| *x = f32::from_bits(0x3C00_0000 | (r.next() as u32 & 0x807F_FFFF)));
            v
        };
        let w = (0..layers)
            .map(|_| [g(2 * s.h * s.d), g(s.d * s.h)])
            .collect();
        F32Store { s, w }
    }
}
impl Fmt for F32Store {
    type A = Vec<f32>;
    fn name(&self) -> &'static str {
        "dense f32"
    }
    fn act(&self, n: usize) -> Vec<f32> {
        vec![0.0; n]
    }
    fn quant(x: &[f32], a: &mut Vec<f32>) {
        a.clear();
        a.extend_from_slice(x);
    }
    fn dot(&self, l: usize, m: Mat, row: usize, a: &Vec<f32>) -> f32 {
        let n = rlen(self.s, m);
        dot_f32(&self.w[l][m as usize][row * n..(row + 1) * n], a)
    }
    fn dot_ref(&self, l: usize, m: Mat, row: usize, a: &Vec<f32>) -> f32 {
        let n = rlen(self.s, m);
        sc::dot_f32(&self.w[l][m as usize][row * n..(row + 1) * n], a)
    }
    fn layers(&self) -> usize {
        self.w.len()
    }
    fn layer_bytes(&self) -> usize {
        4 * (self.w[0][0].len() + self.w[0][1].len())
    }
}

struct F16Store {
    s: Shape,
    w: Vec<[Vec<u16>; 2]>,
}
impl F16Store {
    fn new(s: Shape, layers: usize, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        // normal halves in +-[2^-4, 2^-3): random sign + mantissa, fixed exponent
        let mut g = |n: usize| -> Vec<u16> {
            let mut v = big::<u16>(n);
            v.iter_mut()
                .for_each(|x| *x = 0x2C00 | (r.next() as u16 & 0x83FF));
            v
        };
        let w = (0..layers)
            .map(|_| [g(2 * s.h * s.d), g(s.d * s.h)])
            .collect();
        F16Store { s, w }
    }
}
impl Fmt for F16Store {
    type A = Vec<f32>;
    fn name(&self) -> &'static str {
        "dense f16"
    }
    fn act(&self, n: usize) -> Vec<f32> {
        vec![0.0; n]
    }
    fn quant(x: &[f32], a: &mut Vec<f32>) {
        a.clear();
        a.extend_from_slice(x);
    }
    fn dot(&self, l: usize, m: Mat, row: usize, a: &Vec<f32>) -> f32 {
        let n = rlen(self.s, m);
        dot_f16(&self.w[l][m as usize][row * n..(row + 1) * n], a)
    }
    fn dot_ref(&self, l: usize, m: Mat, row: usize, a: &Vec<f32>) -> f32 {
        let n = rlen(self.s, m);
        sc::dot_f16(&self.w[l][m as usize][row * n..(row + 1) * n], a)
    }
    fn layers(&self) -> usize {
        self.w.len()
    }
    fn layer_bytes(&self) -> usize {
        2 * (self.w[0][0].len() + self.w[0][1].len())
    }
}

struct Q4Mat {
    q: Vec<u8>,
    d: Vec<u16>,
}
struct Q4Store {
    s: Shape,
    w: Vec<[Q4Mat; 2]>,
}
impl Q4Store {
    fn new(s: Shape, layers: usize, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let mut g = |n: usize| {
            let mut q = big::<u8>(n / 2);
            r.fill(&mut q);
            let mut d = big::<u16>(n / 32);
            d.iter_mut()
                .for_each(|x| *x = 0x2000 | (r.next() as u16 & 0x03FF));
            Q4Mat { q, d }
        };
        let w = (0..layers)
            .map(|_| [g(2 * s.h * s.d), g(s.d * s.h)])
            .collect();
        Q4Store { s, w }
    }
    fn row(&self, l: usize, m: Mat, row: usize) -> (&[u8], &[u16]) {
        let (n, w) = (rlen(self.s, m), &self.w[l][m as usize]);
        (
            &w.q[row * n / 2..(row + 1) * n / 2],
            &w.d[row * n / 32..(row + 1) * n / 32],
        )
    }
}
impl Fmt for Q4Store {
    type A = I8Act;
    fn name(&self) -> &'static str {
        "dense Q4_0"
    }
    fn act(&self, n: usize) -> I8Act {
        I8Act {
            v: vec![0; n],
            s: 0.0,
        }
    }
    fn quant(x: &[f32], a: &mut I8Act) {
        quant_i8(x, a)
    }
    fn dot(&self, l: usize, m: Mat, row: usize, a: &I8Act) -> f32 {
        let (q, d) = self.row(l, m, row);
        dot_q4(q, d, &a.v) * a.s
    }
    fn dot_ref(&self, l: usize, m: Mat, row: usize, a: &I8Act) -> f32 {
        let (q, d) = self.row(l, m, row);
        sc::dot_q4(q, d, &a.v) * a.s
    }
    fn layers(&self) -> usize {
        self.w.len()
    }
    fn layer_bytes(&self) -> usize {
        self.w[0].iter().map(|m| m.q.len() + 2 * m.d.len()).sum()
    }
}

/// Compact2Bit128 matrix: per 128-trit block 32 B of bit-planes + one i16 scale (2.125 bpw).
struct T2Mat {
    bits: Vec<u8>,
    sc: Vec<i16>,
}
impl T2Mat {
    fn gen(r: &mut Rng, nrows: usize, len: usize) -> Self {
        let nb = nrows * len / 128;
        let mut bits = big::<u8>(nb * 32);
        for blk in bits.chunks_exact_mut(32) {
            for h in 0..2 {
                let (a, nz) = (r.next(), r.next() | r.next()); // 25% zeros, 37.5% +1, 37.5% -1
                blk[8 * h..8 * h + 8].copy_from_slice(&(a & nz).to_le_bytes());
                blk[16 + 8 * h..24 + 8 * h].copy_from_slice(&(!a & nz).to_le_bytes());
            }
        }
        let mut sc = big::<i16>(nb);
        sc.iter_mut()
            .for_each(|v| *v = 2048 + (r.next() % 6144) as i16);
        T2Mat { bits, sc }
    }
    fn row(&self, row: usize, len: usize) -> (&[u8], &[i16]) {
        (
            &self.bits[row * len / 4..(row + 1) * len / 4],
            &self.sc[row * len / 128..(row + 1) * len / 128],
        )
    }
    fn bytes(&self) -> usize {
        self.bits.len() + 2 * self.sc.len()
    }
}

/// Count-sketch sign projection: coordinate j -> group grp[j] (D/256 coords each), sign sgn[j].
struct Sk {
    grp: Vec<u16>,
    sgn: Vec<i8>,
}
impl Sk {
    fn new(d: usize, seed: u64) -> Self {
        assert!(d % 256 == 0);
        let mut r = Rng::new(seed);
        let mut perm: Vec<usize> = (0..d).collect();
        for i in (1..d).rev() {
            perm.swap(i, (r.next() % (i as u64 + 1)) as usize);
        }
        let mut grp = vec![0u16; d];
        for (j, &p) in perm.iter().enumerate() {
            grp[p] = (j / (d / 256)) as u16;
        }
        let sgn = (0..d)
            .map(|_| if r.next() & 1 == 1 { 1 } else { -1 })
            .collect();
        Sk { grp, sgn }
    }
    fn pack(sums: &[i64; 256]) -> [u64; SK_WORDS] {
        let mut q = [0u64; SK_WORDS];
        for (k, &v) in sums.iter().enumerate() {
            q[k / 64] |= ((v > 0) as u64) << (k % 64);
        }
        q
    }
    fn of_x(&self, x: &[i8]) -> [u64; SK_WORDS] {
        let mut s = [0i64; 256];
        for (j, &v) in x.iter().enumerate() {
            s[self.grp[j] as usize] += (self.sgn[j] as i32 * v as i32) as i64;
        }
        Sk::pack(&s)
    }
    fn of_row(&self, bits: &[u8], scl: &[i16]) -> [u64; SK_WORDS] {
        let mut s = [0i64; 256];
        for j in 0..self.grp.len() {
            let t = sc::trit(bits, j);
            if t != 0 {
                s[self.grp[j] as usize] += (t * self.sgn[j] as i32) as i64 * scl[j / 128] as i64;
            }
        }
        Sk::pack(&s)
    }
}

fn agree(sk: &[u64], i: usize, q: &[u64; SK_WORDS]) -> u32 {
    let s = &sk[SK_WORDS * i..SK_WORDS * (i + 1)];
    256 - ((s[0] ^ q[0]).count_ones()
        + (s[1] ^ q[1]).count_ones()
        + (s[2] ^ q[2]).count_ones()
        + (s[3] ^ q[3]).count_ones())
}

/// XNOR-popcount predictor: emit neurons in [lo,hi) with agreement >= tau. Branchless, no sort.
fn predict(
    sk: &[u64],
    q: &[u64; SK_WORDS],
    lo: usize,
    hi: usize,
    tau: u32,
    out: &mut [u32],
) -> usize {
    let mut n = 0;
    for i in lo..hi {
        out[n] = i as u32;
        n += (agree(sk, i, q) >= tau) as usize;
    }
    n
}

/// Largest tau whose fraction of scores >= tau is still >= p (conservative: never below target p).
fn tau_for(hist: &[u64; 257], p: f64) -> u32 {
    let total: u64 = hist.iter().sum();
    let mut cum = 0;
    for t in (0..=256).rev() {
        cum += hist[t];
        if cum as f64 >= p * total as f64 {
            return t as u32;
        }
    }
    0
}

struct T2Layer {
    m: [T2Mat; 2], // Gu rows, Dn rows (dense path)
    dc: T2Mat,     // down column-major: column i = D trits (sparse path)
    sk: Vec<u64>,  // H x 256-bit sketches of gate rows
}
struct T2Store {
    s: Shape,
    layers: Vec<T2Layer>,
    sk: Sk,
}
impl T2Store {
    fn new(s: Shape, nl: usize, seed: u64) -> Self {
        let sk = Sk::new(s.d, seed ^ 0x5eed);
        let mut layers: Vec<T2Layer> = (0..nl)
            .map(|l| {
                let mut r = Rng::new(seed.wrapping_add(l as u64 * 7919));
                T2Layer {
                    m: [
                        T2Mat::gen(&mut r, 2 * s.h, s.d),
                        T2Mat::gen(&mut r, s.d, s.h),
                    ],
                    dc: T2Mat::gen(&mut r, s.h, s.d),
                    sk: big::<u64>(SK_WORDS * s.h),
                }
            })
            .collect();
        let nt = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let chunk = nl.div_ceil(nt).max(1);
        std::thread::scope(|scope| {
            for part in layers.chunks_mut(chunk) {
                let sk = &sk;
                scope.spawn(move || {
                    for lay in part {
                        for i in 0..s.h {
                            let (b, c) = lay.m[0].row(2 * i, s.d);
                            let v = sk.of_row(b, c);
                            lay.sk[SK_WORDS * i..SK_WORDS * (i + 1)].copy_from_slice(&v);
                        }
                    }
                });
            }
        });
        T2Store { s, layers, sk }
    }
    fn sparse_bytes(&self, n_active: f64) -> f64 {
        let (d, h) = (self.s.d as f64, self.s.h as f64);
        let per_vec = d / 4.0 + 2.0 * d / 128.0;
        h * 32.0 + n_active * 3.0 * per_vec
    }
}
impl Fmt for T2Store {
    type A = I8Act;
    fn name(&self) -> &'static str {
        "dense Compact2Bit128"
    }
    fn act(&self, n: usize) -> I8Act {
        I8Act {
            v: vec![0; n],
            s: 0.0,
        }
    }
    fn quant(x: &[f32], a: &mut I8Act) {
        quant_i8(x, a)
    }
    fn dot(&self, l: usize, m: Mat, row: usize, a: &I8Act) -> f32 {
        let (b, c) = self.layers[l].m[m as usize].row(row, rlen(self.s, m));
        dot_t2(b, c, &a.v) as f32 * G_SCALE * a.s
    }
    fn dot_ref(&self, l: usize, m: Mat, row: usize, a: &I8Act) -> f32 {
        let (b, c) = self.layers[l].m[m as usize].row(row, rlen(self.s, m));
        sc::dot_t2(b, c, &a.v) as f32 * G_SCALE * a.s
    }
    fn layers(&self) -> usize {
        self.layers.len()
    }
    fn layer_bytes(&self) -> usize {
        self.layers[0].m.iter().map(|m| m.bytes()).sum()
    }
}

// ---------------------------------------------------------------- sparse MLP
struct SpWork {
    h: Vec<f32>,
    w8: Vec<i8>,
    acc32: Vec<i32>,
    acc16: Vec<i16>,
    y: Vec<f32>,
}
impl SpWork {
    fn new(s: Shape) -> Self {
        SpWork {
            h: vec![0.0; s.h],
            w8: vec![0; s.h * (s.d / 128)],
            acc32: vec![0; s.d],
            acc16: vec![0; s.d],
            y: vec![0.0; s.d],
        }
    }
}

/// Row-sparse gate/up + column-sparse down over `act` (ascending neuron ids). Result in w.y.
fn sparse_layer(lay: &T2Layer, s: Shape, x: &I8Act, act: &[u32], w: &mut SpWork, use_simd: bool) {
    let (d, nbd) = (s.d, s.d / 128);
    let gu = &lay.m[0];
    let k = G_SCALE * x.s;
    for (j, &i) in act.iter().enumerate() {
        if let Some(&nx) = act.get(j + 2) {
            let (b, c) = gu.row(nx as usize, 2 * d); // gate_nx | up_nx, contiguous
            prefetch(b.as_ptr(), b.len());
            prefetch(c.as_ptr() as *const u8, 2 * c.len());
        }
        let i = i as usize;
        let ((gb, gs), (ub, us)) = (gu.row(2 * i, d), gu.row(2 * i + 1, d));
        let (g, u) = if use_simd {
            (dot_t2(gb, gs, &x.v), dot_t2(ub, us, &x.v))
        } else {
            (sc::dot_t2(gb, gs, &x.v), sc::dot_t2(ub, us, &x.v))
        };
        w.h[j] = neuron_h(g, u, k);
    }
    let dsc = &lay.dc.sc;
    let mut mx = 0f32;
    for (j, &i) in act.iter().enumerate() {
        for b in 0..nbd {
            mx = mx.max((w.h[j] * dsc[i as usize * nbd + b] as f32).abs());
        }
    }
    let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
    for (j, &i) in act.iter().enumerate() {
        for b in 0..nbd {
            w.w8[j * nbd + b] = coef_q(w.h[j], dsc[i as usize * nbd + b], inv);
        }
    }
    w.acc32[..d].fill(0);
    if use_simd {
        col_sparse_t2(&lay.dc.bits, d, act, &w.w8, &mut w.acc32, &mut w.acc16);
    } else {
        sc::col_sparse_t2(&lay.dc.bits, d, act, &w.w8, &mut w.acc32);
    }
    let ys = mx / 127.0 * G_SCALE;
    for r in 0..d {
        w.y[r] = w.acc32[r] as f32 * ys;
    }
}

/// Zipf hot-neuron sets: neuron of popularity rank r fires with prob min(1, c/(r+1)^s), c set so E|set| = k.
fn zipf_lists(r: &mut Rng, h: usize, k: usize, n: usize, s_exp: f64) -> Vec<Vec<u32>> {
    let mut perm: Vec<usize> = (0..h).collect();
    for i in (1..h).rev() {
        perm.swap(i, (r.next() % (i as u64 + 1)) as usize);
    }
    let w: Vec<f64> = (0..h)
        .map(|i| 1.0 / ((perm[i] + 1) as f64).powf(s_exp))
        .collect();
    let mass = |c: f64| w.iter().map(|&v| (c * v).min(1.0)).sum::<f64>();
    let (mut lo, mut hi) = (0.0, 1e12);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mass(mid) < k as f64 {
            lo = mid
        } else {
            hi = mid
        }
    }
    let pr: Vec<f32> = w.iter().map(|&v| (hi * v).min(1.0) as f32).collect();
    (0..n)
        .map(|_| {
            (0..h as u32)
                .filter(|&i| r.f32() < pr[i as usize])
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------- driver
struct Shared<T>(UnsafeCell<Vec<T>>);
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T: Copy + Default> Shared<T> {
    fn new(n: usize) -> Self {
        Shared(UnsafeCell::new(vec![T::default(); n]))
    }
    fn ptr(&self) -> *mut T {
        unsafe { (*self.0.get()).as_mut_ptr() }
    }
}

/// Persistent nt threads; tid 0 times each step (lps layers) between barriers. Returns seconds/step.
fn drive<S, MK, ST>(nt: usize, warm: usize, steps: usize, lps: usize, mk: &MK, st: &ST) -> Vec<f64>
where
    MK: Fn(usize) -> S + Sync,
    ST: Fn(usize, usize, &mut S, &Barrier) + Sync,
{
    let bar = Barrier::new(nt);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for tid in 0..nt {
            let (bar, out) = (&bar, &out);
            scope.spawn(move || {
                let mut s = mk(tid);
                let (mut ctr, mut v) = (0, Vec::with_capacity(steps));
                for it in 0..warm + steps {
                    bar.wait();
                    let t0 = Instant::now();
                    for _ in 0..lps {
                        st(ctr, tid, &mut s, bar);
                        ctr += 1;
                    }
                    bar.wait();
                    if it >= warm {
                        v.push(t0.elapsed().as_secs_f64());
                    }
                }
                if tid == 0 {
                    *out.lock().unwrap() = v;
                }
            });
        }
    });
    out.into_inner().unwrap()
}

fn steps_for(ring: usize, lps: usize, quick: bool) -> (usize, usize) {
    let passes = if quick { 1 } else { 2 };
    (
        (ring / lps).max(2),
        (passes * ring / lps).max(if quick { 8 } else { 30 }),
    )
}

/// Returns (median s/step, min s/step).
fn bench_dense<F: Fmt>(
    f: &F,
    s: Shape,
    nt: usize,
    batch: usize,
    lps: usize,
    xs: &[Vec<f32>],
    quick: bool,
) -> (f64, f64) {
    let acts: Vec<Vec<F::A>> = (0..N_TOK)
        .map(|t| {
            (0..batch)
                .map(|b| {
                    let mut a = f.act(s.d);
                    F::quant(&xs[(t * batch + b) % xs.len()], &mut a);
                    a
                })
                .collect()
        })
        .collect();
    let hsh = Shared::<f32>::new(batch * s.h);
    let ysh = Shared::<f32>::new(batch * s.d);
    let ring = f.layers();
    let (warm, steps) = steps_for(ring, lps, quick);
    let t = drive(
        nt,
        warm,
        steps,
        lps,
        &|_| (0..batch).map(|_| f.act(s.h)).collect::<Vec<F::A>>(),
        &|ctr, tid, hq: &mut Vec<F::A>, bar: &Barrier| {
            let (l, xs) = (ctr % ring, &acts[ctr % N_TOK]);
            let (hp, yp) = (hsh.ptr(), ysh.ptr());
            let (lo, hi) = split(s.h, tid, nt);
            for i in lo..hi {
                for (b, a) in xs.iter().enumerate() {
                    let g = f.dot(l, Mat::Gu, 2 * i, a);
                    let u = f.dot(l, Mat::Gu, 2 * i + 1, a);
                    unsafe { hp.add(b * s.h + i).write(silu(g) * u) };
                }
            }
            bar.wait();
            for (b, a) in hq.iter_mut().enumerate() {
                F::quant(
                    unsafe { std::slice::from_raw_parts(hp.add(b * s.h), s.h) },
                    a,
                );
            }
            let (lo, hi) = split(s.d, tid, nt);
            for r in lo..hi {
                for (b, a) in hq.iter().enumerate() {
                    unsafe { yp.add(b * s.d + r).write(f.dot(l, Mat::Dn, r, a)) };
                }
            }
        },
    );
    black_box(unsafe { *ysh.ptr() });
    (median(&t), t.iter().cloned().fold(f64::MAX, f64::min))
}

/// End-to-end sparse layer (predictor included). zl = Some(lists): Zipf sets replace the predictor
/// output (predictor still runs and is paid for). pred_only: stop after the predictor.
/// Returns (median s/step, min s/step, mean active fraction).
#[allow(clippy::too_many_arguments)]
fn bench_sparse(
    t2: &T2Store,
    nt: usize,
    lps: usize,
    acts: &[I8Act],
    tau: u32,
    zl: Option<&[Vec<u32>]>,
    pred_only: bool,
    quick: bool,
) -> (f64, f64, f64) {
    let s = t2.s;
    let ring = t2.layers.len();
    let parts = Shared::<f32>::new(nt * s.d);
    let yfin = Shared::<f32>::new(s.d);
    let (nsum, calls) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let (warm, steps) = steps_for(ring, lps, quick);
    let t = drive(
        nt,
        warm,
        steps,
        lps,
        &|_| (vec![0u32; s.h], SpWork::new(s)),
        &|ctr, tid, st: &mut (Vec<u32>, SpWork), bar: &Barrier| {
            let (idx, w) = (&mut st.0, &mut st.1);
            let (lay, x) = (&t2.layers[ctr % ring], &acts[ctr % N_TOK]);
            let (lo, hi) = split(s.h, tid, nt);
            let q = t2.sk.of_x(&x.v);
            let n = predict(&lay.sk, &q, lo, hi, tau, idx);
            let act: &[u32] = match zl {
                None => &idx[..n],
                Some(z) => {
                    black_box(n);
                    let z = &z[ctr % z.len()];
                    let a = z.partition_point(|&v| (v as usize) < lo);
                    let b = z.partition_point(|&v| (v as usize) < hi);
                    &z[a..b]
                }
            };
            nsum.fetch_add(act.len(), Ordering::Relaxed);
            calls.fetch_add(1, Ordering::Relaxed);
            if pred_only {
                black_box(act.len());
                return;
            }
            sparse_layer(lay, s, x, act, w, true);
            let yp = yfin.ptr();
            if nt == 1 {
                unsafe { std::ptr::copy_nonoverlapping(w.y.as_ptr(), yp, s.d) };
            } else {
                let pp = parts.ptr();
                unsafe { std::ptr::copy_nonoverlapping(w.y.as_ptr(), pp.add(tid * s.d), s.d) };
                bar.wait();
                let (lo, hi) = split(s.d, tid, nt);
                for r in lo..hi {
                    let v: f32 = (0..nt).map(|t| unsafe { *pp.add(t * s.d + r) }).sum();
                    unsafe { yp.add(r).write(v) };
                }
            }
        },
    );
    black_box(unsafe { *yfin.ptr() });
    let frac = nsum.load(Ordering::Relaxed) as f64
        / (calls.load(Ordering::Relaxed) as f64 / nt as f64 * s.h as f64);
    (median(&t), t.iter().cloned().fold(f64::MAX, f64::min), frac)
}

/// In-benchmark parity on layer 0: first 48 rows of each matrix, SIMD vs scalar. (max_abs, rel_L2)
fn parity<F: Fmt>(f: &F, s: Shape, xs: &[Vec<f32>]) -> (f32, f64) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for m in [Mat::Gu, Mat::Dn] {
        let mut act = f.act(rlen(s, m));
        let x: Vec<f32> = (0..rlen(s, m)).map(|j| xs[j % xs.len()][j % s.d]).collect();
        F::quant(&x, &mut act);
        for r in 0..48.min(rows(s, m)) {
            a.push(f.dot(0, m, r, &act));
            b.push(f.dot_ref(0, m, r, &act));
        }
    }
    let mx = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    (mx, rel_l2(&a, &b))
}

// ---------------------------------------------------------------- main
struct Row {
    kernel: String,
    b: usize,
    ring: String,
    us_layer: f64,
    us_tok: f64,
    gbps: f64,
}

fn fmt_row(r: &Row, f16: f64, q4: f64, t2: f64) -> String {
    format!(
        "| {} | {} | {} | {:.1} | {:.1} | {:.1} | {:.2}x | {:.2}x | {:.2}x |",
        r.kernel,
        r.b,
        r.ring,
        r.us_layer,
        r.us_tok,
        r.gbps,
        f16 / r.us_tok,
        q4 / r.us_tok,
        t2 / r.us_tok
    )
}

fn run_shape(s: Shape, nt: usize, quick: bool) {
    let mb = |b: usize| b as f64 / (1u64 << 20) as f64;
    println!(
        "\n## {} MLP  D={} H={}  threads={}  simd={}\n",
        s.name,
        s.d,
        s.h,
        nt,
        simd_name()
    );
    let mut r = Rng::new(42 + s.d as u64);
    let xs: Vec<Vec<f32>> = (0..N_XPOOL)
        .map(|_| (0..s.d).map(|_| r.normal()).collect())
        .collect();
    let batches: &[usize] = if quick { &[1, 4] } else { &[1, 4, 16] };
    let mut rows_out: Vec<Row> = Vec::new();
    let mut scal: Vec<(String, f64)> = Vec::new();

    macro_rules! dense {
        ($f:expr, $bs:expr) => {{
            let f = &$f;
            let t0 = Instant::now();
            let (mx, rel) = parity(f, s, &xs);
            let lb = f.layer_bytes();
            println!(
                "- {}: ring {} layers x {:.1} MB = {:.0} MB, {:.3} bpw, parity max_abs={:.3e} rel_L2={:.3e} [{}]",
                f.name(), f.layers(), mb(lb), mb(lb * f.layers()),
                8.0 * lb as f64 / (3 * s.d * s.h) as f64, mx, rel,
                if rel < 1e-5 { "PASS" } else { "FAIL" }
            );
            for &b in $bs {
                let (med, _) = bench_dense(f, s, nt, b, 1, &xs, quick);
                rows_out.push(Row {
                    kernel: f.name().into(),
                    b,
                    ring: format!("{}x{:.0}MB", f.layers(), mb(lb)),
                    us_layer: med * 1e6,
                    us_tok: med * 1e6 / b as f64,
                    gbps: lb as f64 / med / 1e9,
                });
                println!("  B={:2}: {:9.1} us/layer  {:5.1} GB/s", b, med * 1e6, lb as f64 / med / 1e9);
            }
            let (m1, _) = bench_dense(f, s, nt, 1, 1, &xs, quick);
            let (m2, _) = bench_dense(f, s, nt, 1, 2, &xs, quick);
            scal.push((f.name().into(), m2 / m1));
            println!("  2x-work check: {:.3}x time  (setup+bench {:.1}s)", m2 / m1, t0.elapsed().as_secs_f64());
        }};
    }
    let ring_of =
        |bytes_per_weight: f64| ring_len((3.0 * (s.d * s.h) as f64 * bytes_per_weight) as usize);
    dense!(F32Store::new(s, ring_of(4.0), 1), &[1usize][..]);
    dense!(F16Store::new(s, ring_of(2.0), 2), batches);
    dense!(Q4Store::new(s, ring_of(0.5625), 3), batches);

    let t0 = Instant::now();
    let t2 = T2Store::new(s, T2_RING, 4);
    let all: usize = t2
        .layers
        .iter()
        .map(|l| l.m[0].bytes() + l.m[1].bytes() + l.dc.bytes() + 8 * l.sk.len())
        .sum();
    println!(
        "- T2 ring built: {} layers, {:.0} MB total (gu+down rows+down cols+sketches) in {:.1}s",
        T2_RING,
        mb(all),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "- AnonHugePages (process) = {} kB, hugepages flag = {}",
        anon_huge_kb(),
        HUGE.load(Ordering::Relaxed)
    );
    dense!(t2, batches);

    // sparse parity on layer 0, 20% random active set: SIMD vs scalar (bit-exact integer accumulators)
    let acts: Vec<I8Act> = (0..N_TOK)
        .map(|t| {
            let mut a = I8Act::default();
            quant_i8(&xs[t], &mut a);
            a
        })
        .collect();
    {
        let act: Vec<u32> = (0..s.h as u32).filter(|_| r.next() % 5 == 0).collect();
        let (mut w1, mut w2) = (SpWork::new(s), SpWork::new(s));
        sparse_layer(&t2.layers[0], s, &acts[0], &act, &mut w1, true);
        sparse_layer(&t2.layers[0], s, &acts[0], &act, &mut w2, false);
        let ok = w1.acc32 == w2.acc32 && w1.y == w2.y;
        println!(
            "- sparse T2 parity (p=20%, layer 0): acc32 exact={} y max_abs={:.3e} [{}]",
            w1.acc32 == w2.acc32,
            w1.y.iter()
                .zip(&w2.y)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max),
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // predictor calibration: agreement histogram over 8 tokens x 4 layers
    let mut hist = [0u64; 257];
    for t in 0..8 {
        let q = t2.sk.of_x(&acts[t].v);
        for l in 0..4 {
            for i in 0..s.h {
                hist[agree(&t2.layers[l].sk, i, &q) as usize] += 1;
            }
        }
    }
    let f16_1 = rows_out
        .iter()
        .find(|r| r.kernel == "dense f16" && r.b == 1)
        .unwrap()
        .us_tok;
    let q4_1 = rows_out
        .iter()
        .find(|r| r.kernel == "dense Q4_0" && r.b == 1)
        .unwrap()
        .us_tok;
    let t2_1 = rows_out
        .iter()
        .find(|r| r.kernel == "dense Compact2Bit128" && r.b == 1)
        .unwrap()
        .us_tok;

    println!("\n### Dense kernels ({} thread(s))\n", nt);
    println!(
        "| kernel | B | ring | us/layer | us/token | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |"
    );
    println!("|---|---:|---|---:|---:|---:|---:|---:|---:|");
    for row in &rows_out {
        println!("{}", fmt_row(row, f16_1, q4_1, t2_1));
    }

    // untimed warm-up of the sparse path (first sparse config was otherwise bimodal on the VM)
    black_box(bench_sparse(
        &t2,
        nt,
        1,
        &acts,
        tau_for(&hist, 0.20),
        None,
        false,
        quick,
    ));
    let ps: &[f64] = &[0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 1.00];
    let mut zr = Rng::new(77);
    println!(
        "\n### Sparse Compact2Bit128, end-to-end incl. predictor ({} thread(s))\n",
        nt
    );
    println!("| active set | p target | p actual | us/layer (min) | predictor us (%) | eff GB/s | vs f16 | vs Q4_0 | vs T2 dense |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut gate: Vec<(String, f64, f64, f64, f64)> = Vec::new(); // (dist, p, vs f16, vs q4, vs t2)
    for &p in ps {
        let tau = if p >= 1.0 { 0 } else { tau_for(&hist, p) };
        let (pm, _, _) = bench_sparse(&t2, nt, 1, &acts, tau, None, true, quick);
        let (med, mn, frac) = bench_sparse(&t2, nt, 1, &acts, tau, None, false, quick);
        let us = med * 1e6;
        let gb = t2.sparse_bytes(frac * s.h as f64) / med / 1e9;
        println!("| predictor (≈uniform) | {:.2} | {:.3} | {:.1} ({:.0}) | {:.1} ({:.1}%) | {:.1} | {:.2}x | {:.2}x | {:.2}x |",
            p, frac, us, mn * 1e6, pm * 1e6, 100.0 * pm / med, gb, f16_1 / us, q4_1 / us, t2_1 / us);
        gate.push(("uniform".into(), p, f16_1 / us, q4_1 / us, t2_1 / us));
        if p < 1.0 {
            let zl = zipf_lists(&mut zr, s.h, (p * s.h as f64).round() as usize, 64, 1.0);
            let top: usize = {
                // share of activations landing on the 20% most frequent neurons + consecutive Jaccard
                let mut cnt = vec![0usize; s.h];
                zl.iter().flatten().for_each(|&i| cnt[i as usize] += 1);
                cnt.sort_unstable_by(|a, b| b.cmp(a));
                cnt[..s.h / 5].iter().sum()
            };
            let tot: usize = zl.iter().map(|l| l.len()).sum();
            let jac: f64 = zl
                .windows(2)
                .map(|w| {
                    let a: std::collections::HashSet<_> = w[0].iter().collect();
                    let inter = w[1].iter().filter(|i| a.contains(i)).count();
                    inter as f64 / (w[0].len() + w[1].len() - inter) as f64
                })
                .sum::<f64>()
                / (zl.len() - 1) as f64;
            let (med, mn, frac) = bench_sparse(&t2, nt, 1, &acts, tau, Some(&zl), false, quick);
            let us = med * 1e6;
            let gb = t2.sparse_bytes(frac * s.h as f64) / med / 1e9;
            println!("| Zipf s=1 (top20%={:.0}%, J={:.2}) | {:.2} | {:.3} | {:.1} ({:.0}) | {:.1} ({:.1}%) | {:.1} | {:.2}x | {:.2}x | {:.2}x |",
                100.0 * top as f64 / tot as f64, jac, p, frac, us, mn * 1e6, pm * 1e6, 100.0 * pm / med, gb, f16_1 / us, q4_1 / us, t2_1 / us);
            gate.push(("zipf".into(), p, f16_1 / us, q4_1 / us, t2_1 / us));
        }
    }
    let tau20 = tau_for(&hist, 0.20);
    let (m1, _, _) = bench_sparse(&t2, nt, 1, &acts, tau20, None, false, quick);
    let (m2, _, _) = bench_sparse(&t2, nt, 2, &acts, tau20, None, false, quick);
    scal.push(("sparse T2 p=0.20".into(), m2 / m1));

    println!("\n### 2x work -> time ratio (2 distinct cold layers per step vs 1)\n");
    println!("| kernel | ratio |\n|---|---:|");
    for (k, v) in &scal {
        println!("| {} | {:.3} |", k, v);
    }

    println!("\n### Gates ({} thread(s))\n", nt);
    for dist in ["uniform", "zipf"] {
        let g = |p: f64| {
            gate.iter()
                .find(|x| x.0 == dist && (x.1 - p).abs() < 1e-9)
                .unwrap()
        };
        let strong = [0.10, 0.15, 0.20]
            .iter()
            .filter(|&&p| g(p).2 >= 10.0 && g(p).3 >= 4.0)
            .count();
        let pass = g(0.25).2 >= 5.0 && g(0.25).3 >= 2.5;
        let kill = g(0.20).4 < 2.0 || g(0.20).3 < 3.0;
        println!(
            "- {dist}: p=0.20 -> {:.2}x f16, {:.2}x Q4_0, {:.2}x T2 dense | p=0.25 -> {:.2}x f16, {:.2}x Q4_0 | STRONG PASS (p<=20%, >=10x f16 & >=4x Q4) at {}/3 p values | PASS(p=25%)={} | KILL={}",
            g(0.20).2, g(0.20).3, g(0.20).4, g(0.25).2, g(0.25).3, strong, pass, kill
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let nt: usize = get("--threads")
        .map(|v| v.parse().expect("--threads N"))
        .unwrap_or(1);
    let quick = args.iter().any(|a| a == "--quick");
    HUGE.store(args.iter().any(|a| a == "--hugepages"), Ordering::Relaxed);
    if get("--isa").as_deref() == Some("avx512") {
        #[cfg(target_arch = "x86_64")]
        USE512.store(x512::available(), Ordering::Relaxed);
        assert!(
            use512(),
            "--isa avx512 requested but AVX-512F/BW/VNNI not available"
        );
    }
    let shape = get("--shape").unwrap_or_else(|| "all".into());
    let shapes = [
        Shape {
            name: "Qwen2.5-3B",
            d: 2048,
            h: 11008,
        },
        Shape {
            name: "Qwen3-4B",
            d: 2560,
            h: 9728,
        },
    ];
    println!(
        "# bench_r5_sparse_ternary_cpu  threads={nt} simd={} quick={quick} hugepages={}",
        simd_name(),
        HUGE.load(Ordering::Relaxed)
    );
    for s in shapes {
        if shape == "all" || (shape == "q25" && s.d == 2048) || (shape == "q3" && s.d == 2560) {
            run_shape(s, nt, quick);
        }
    }
}

// ---------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;

    fn x8(r: &mut Rng, n: usize) -> Vec<i8> {
        (0..n)
            .map(|j| match j % 97 {
                0 => 127,
                1 => -127,
                _ => (r.next() % 255) as i8 as i32 as i8 / if j % 3 == 0 { 1 } else { 2 },
            })
            .map(|v| v.max(-127))
            .collect()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_paths_match_scalar() {
        if !x512::available() {
            eprintln!("AVX-512 not available: skipped");
            return;
        }
        let mut r = Rng::new(21);
        for &len in &[128usize, 2048, 2560, 11008] {
            let mut m = T2Mat::gen(&mut r, 16, len);
            for (k, v) in m.sc.iter_mut().enumerate() {
                if k % 3 == 0 {
                    *v = if k % 2 == 0 { i16::MAX } else { i16::MIN };
                }
            }
            m.bits[..16].fill(0xFF);
            m.bits[16..32].fill(0);
            let x = x8(&mut r, len);
            for row in 0..16 {
                let (b, c) = m.row(row, len);
                assert_eq!(unsafe { x512::dot_t2(b, c, &x) }, sc::dot_t2(b, c, &x));
            }
            let mut q = vec![0u8; 16 * len / 2];
            r.fill(&mut q);
            let d: Vec<u16> = (0..16 * len / 32)
                .map(|_| 0x2000 | (r.next() as u16 & 0x03FF))
                .collect();
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for row in 0..16 {
                let (qq, dd) = (
                    &q[row * len / 2..(row + 1) * len / 2],
                    &d[row * len / 32..(row + 1) * len / 32],
                );
                a.push(unsafe { x512::dot_q4(qq, dd, &x) });
                b.push(sc::dot_q4(qq, dd, &x));
            }
            assert!(rel_l2(&a, &b) < 1e-5);
        }
        for &d in &[128usize, 2560] {
            let h = 1200;
            let m = T2Mat::gen(&mut r, h, d);
            let nbd = d / 128;
            for &n in &[1usize, 3, 4, 64 * 4 + 3, h] {
                let act: Vec<u32> = (0..n as u32).map(|i| (i * 7919) % h as u32).collect();
                let w8: Vec<i8> = (0..n * nbd)
                    .map(|k| {
                        if k % 5 == 0 {
                            127
                        } else {
                            ((r.next() % 255) as i8).max(-127)
                        }
                    })
                    .collect();
                let (mut a, mut b, mut a16) = (vec![0i32; d], vec![0i32; d], vec![0i16; d]);
                unsafe { x512::col_sparse_t2(&m.bits, d, &act, &w8, &mut a, &mut a16) };
                sc::col_sparse_t2(&m.bits, d, &act, &w8, &mut b);
                assert_eq!(a, b, "d {d} n {n}");
            }
        }
    }

    #[test]
    fn simd_path_active() {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            assert!(simd());
        }
        #[cfg(target_arch = "aarch64")]
        assert!(simd());
    }

    #[test]
    fn t2_dot_bit_exact() {
        let mut r = Rng::new(1);
        for &len in &[128usize, 256, 2048, 2560, 11008] {
            let mut m = T2Mat::gen(&mut r, 24, len);
            let nb = len / 128;
            for (k, v) in m.sc.iter_mut().enumerate() {
                *v = match k % 5 {
                    0 => i16::MAX,
                    1 => i16::MIN,
                    2 => -1,
                    3 => 0,
                    _ => *v,
                };
            }
            // row 0: all +1 trits; row 1: all -1 trits (worst-case magnitudes)
            for b in 0..nb {
                m.bits[32 * b..32 * b + 16].fill(0xFF);
                m.bits[32 * b + 16..32 * b + 32].fill(0);
                m.bits[32 * (nb + b)..32 * (nb + b) + 16].fill(0);
                m.bits[32 * (nb + b) + 16..32 * (nb + b) + 32].fill(0xFF);
            }
            let x = x8(&mut r, len);
            for row in 0..24 {
                let (b, c) = m.row(row, len);
                assert_eq!(
                    dot_t2(b, c, &x),
                    sc::dot_t2(b, c, &x),
                    "len {len} row {row}"
                );
            }
            let xmax = vec![127i8; len];
            let (b, c) = m.row(0, len);
            let want: i64 = c.iter().map(|&s| 128 * 127 * s as i64).sum();
            assert_eq!(dot_t2(b, c, &xmax), want);
        }
    }

    #[test]
    fn q4_f32_f16_match_scalar() {
        let s = Shape {
            name: "t",
            d: 256,
            h: 384,
        };
        let mut r = Rng::new(2);
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..s.h).map(|_| r.normal()).collect())
            .collect();
        let (_, rel) = parity(&Q4Store::new(s, 1, 3), s, &xs);
        assert!(rel < 1e-5, "q4 rel {rel}");
        let (_, rel) = parity(&F32Store::new(s, 1, 4), s, &xs);
        assert!(rel < 1e-5, "f32 rel {rel}");
        let (_, rel) = parity(&F16Store::new(s, 1, 5), s, &xs);
        assert!(rel < 1e-5, "f16 rel {rel}");
        assert_eq!(f16_to_f32(f32_to_f16(0.125)), 0.125);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24)); // subnormal
    }

    #[test]
    fn col_sparse_bit_exact() {
        let mut r = Rng::new(3);
        for &d in &[128usize, 256, 2560] {
            let h = 1500;
            let mut m = T2Mat::gen(&mut r, h, d);
            // column 7: all +1, column 8: all -1
            for b in 0..d / 128 {
                let o7 = 7 * d / 4 + 32 * b;
                m.bits[o7..o7 + 16].fill(0xFF);
                m.bits[o7 + 16..o7 + 32].fill(0);
                let o8 = 8 * d / 4 + 32 * b;
                m.bits[o8..o8 + 16].fill(0);
                m.bits[o8 + 16..o8 + 32].fill(0xFF);
            }
            let nbd = d / 128;
            let sizes = [0usize, 1, 3, 4, 5, 64 * 4 + 3, 1029, h];
            for &n in &sizes {
                let mut act: Vec<u32> = (0..h as u32).collect();
                for i in (1..h).rev() {
                    act.swap(i, (r.next() % (i as u64 + 1)) as usize);
                }
                act.truncate(n);
                act.sort_unstable();
                let w8: Vec<i8> = (0..n * nbd)
                    .map(|k| {
                        if k % 7 == 0 {
                            127
                        } else if k % 7 == 1 {
                            -127
                        } else {
                            (r.next() % 255) as i8
                        }
                    })
                    .map(|v| v.max(-127))
                    .collect();
                let (mut a, mut b) = (vec![0i32; d], vec![0i32; d]);
                let mut a16 = vec![0i16; d];
                col_sparse_t2(&m.bits, d, &act, &w8, &mut a, &mut a16);
                sc::col_sparse_t2(&m.bits, d, &act, &w8, &mut b);
                assert_eq!(a, b, "d {d} n {n}");
            }
            // i16 headroom: 1500 copies of the all-+1 column at w=127 -> many flushes
            let act = vec![7u32; h];
            let w8 = vec![127i8; h * nbd];
            let (mut a, mut a16) = (vec![0i32; d], vec![0i16; d]);
            col_sparse_t2(&m.bits, d, &act, &w8, &mut a, &mut a16);
            assert!(a.iter().all(|&v| v == 127 * h as i32));
        }
    }

    /// Dense reference from fully materialized integer matrices (no bit tricks, no sparsity).
    fn dense_ref(lay: &T2Layer, s: Shape, x: &I8Act, act: &[u32]) -> Vec<f32> {
        let (d, nbd) = (s.d, s.d / 128);
        let wmat = |m: &T2Mat, row: usize, len: usize, j: usize| -> i64 {
            let (b, c) = m.row(row, len);
            sc::trit(b, j) as i64 * c[j / 128] as i64
        };
        let k = G_SCALE * x.s;
        let h: Vec<f32> = act
            .iter()
            .map(|&i| {
                let i = i as usize;
                let g: i64 = (0..d)
                    .map(|j| wmat(&lay.m[0], 2 * i, d, j) * x.v[j] as i64)
                    .sum();
                let u: i64 = (0..d)
                    .map(|j| wmat(&lay.m[0], 2 * i + 1, d, j) * x.v[j] as i64)
                    .sum();
                neuron_h(g, u, k)
            })
            .collect();
        let mut mx = 0f32;
        for (j, &i) in act.iter().enumerate() {
            for b in 0..nbd {
                mx = mx.max((h[j] * lay.dc.sc[i as usize * nbd + b] as f32).abs());
            }
        }
        let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
        (0..d)
            .map(|rr| {
                let acc: i32 = act
                    .iter()
                    .enumerate()
                    .map(|(j, &i)| {
                        let w = coef_q(h[j], lay.dc.sc[i as usize * nbd + rr / 128], inv) as i32;
                        w * sc::trit(&lay.dc.bits[i as usize * d / 4..], rr)
                    })
                    .sum();
                acc as f32 * (mx / 127.0 * G_SCALE)
            })
            .collect()
    }

    #[test]
    fn sparse_equals_dense_at_p100_and_subset() {
        let s = Shape {
            name: "t",
            d: 256,
            h: 512,
        };
        let t2 = T2Store::new(s, 1, 9);
        let mut r = Rng::new(4);
        let xf: Vec<f32> = (0..s.d).map(|_| r.normal()).collect();
        let mut x = I8Act::default();
        quant_i8(&xf, &mut x);
        let all: Vec<u32> = (0..s.h as u32).collect();
        let sub: Vec<u32> = (0..s.h as u32).filter(|_| r.next() % 5 == 0).collect();
        for act in [&all, &sub] {
            let want = dense_ref(&t2.layers[0], s, &x, act);
            let (mut w1, mut w2) = (SpWork::new(s), SpWork::new(s));
            sparse_layer(&t2.layers[0], s, &x, act, &mut w1, true);
            sparse_layer(&t2.layers[0], s, &x, act, &mut w2, false);
            assert_eq!(w1.y, want);
            assert_eq!(w2.y, want);
        }
    }

    #[test]
    fn predictor_exact_and_threshold() {
        let mut r = Rng::new(5);
        let h = 3000;
        let sk: Vec<u64> = (0..SK_WORDS * h).map(|_| r.next()).collect();
        let q = [r.next(), r.next(), r.next(), r.next()];
        let naive = |i: usize| -> u32 {
            (0..256)
                .filter(|&k| {
                    ((sk[SK_WORDS * i + k / 64] >> (k % 64)) & 1) == ((q[k / 64] >> (k % 64)) & 1)
                })
                .count() as u32
        };
        let mut hist = [0u64; 257];
        for i in 0..h {
            assert_eq!(agree(&sk, i, &q), naive(i));
            hist[naive(i) as usize] += 1;
        }
        for &p in &[0.1, 0.2, 0.5] {
            let tau = tau_for(&hist, p);
            let mut out = vec![0u32; h];
            let n = predict(&sk, &q, 100, h, tau, &mut out);
            let want: Vec<u32> = (100..h as u32)
                .filter(|&i| naive(i as usize) >= tau)
                .collect();
            assert_eq!(&out[..n], &want[..]);
            let frac = (0..h).filter(|&i| naive(i) >= tau).count() as f64 / h as f64;
            assert!(frac >= p && frac < p + 0.12, "p {p} frac {frac}");
        }
    }

    #[test]
    fn predictor_planted_recall() {
        // gate rows planted with a known correlation to x: sketch threshold must find the true top-20%
        let (d, h) = (1024usize, 2000usize);
        let mut r = Rng::new(6);
        let xf: Vec<f32> = (0..d).map(|_| r.normal()).collect();
        let mut x = I8Act::default();
        quant_i8(&xf, &mut x);
        let sk = Sk::new(d, 11);
        let mut bits = vec![0u8; h * d / 4];
        for i in 0..h {
            let c = 2.0 * r.f32() - 1.0;
            for j in 0..d {
                let v = c * xf[j] + r.normal();
                let (b, rr) = (i * d / 128 + j / 128, j % 128);
                if v > 0.6 {
                    bits[32 * b + rr / 8] |= 1 << (rr % 8);
                } else if v < -0.6 {
                    bits[32 * b + 16 + rr / 8] |= 1 << (rr % 8);
                }
            }
        }
        let scl = vec![1i16; h * d / 128];
        let m = T2Mat { bits, sc: scl };
        let q = sk.of_x(&x.v);
        let mut sks = vec![0u64; SK_WORDS * h];
        let mut truth: Vec<(i64, usize)> = Vec::new();
        let mut hist = [0u64; 257];
        for i in 0..h {
            let (b, c) = m.row(i, d);
            sks[SK_WORDS * i..SK_WORDS * (i + 1)].copy_from_slice(&sk.of_row(b, c));
            truth.push((sc::dot_t2(b, c, &x.v), i));
            hist[agree(&sks, i, &q) as usize] += 1;
        }
        truth.sort_unstable_by(|a, b| b.cmp(a));
        let top: std::collections::HashSet<usize> = truth[..h / 5].iter().map(|t| t.1).collect();
        let tau = tau_for(&hist, 0.2);
        let mut out = vec![0u32; h];
        let n = predict(&sks, &q, 0, h, tau, &mut out);
        let hit = out[..n]
            .iter()
            .filter(|&&i| top.contains(&(i as usize)))
            .count();
        let recall = hit as f64 / top.len() as f64;
        println!(
            "planted recall@20% = {recall:.3}, predicted frac = {:.3}",
            n as f64 / h as f64
        );
        assert!(recall >= 0.6, "recall {recall}");
    }

    #[test]
    fn memory_accounting() {
        let s = Shape {
            name: "t",
            d: 256,
            h: 384,
        };
        let w = 3 * s.d * s.h;
        let bpw = |bytes: usize| 8.0 * bytes as f64 / w as f64;
        assert_eq!(bpw(F32Store::new(s, 1, 1).layer_bytes()), 32.0);
        assert_eq!(bpw(F16Store::new(s, 1, 1).layer_bytes()), 16.0);
        assert_eq!(bpw(Q4Store::new(s, 1, 1).layer_bytes()), 4.5);
        let t2 = T2Store::new(s, 1, 1);
        assert_eq!(bpw(t2.layer_bytes()), 2.125);
        assert_eq!(t2.layers[0].dc.bytes() * 3, t2.layer_bytes()); // down cols = 1/3 of a layer
        assert_eq!(
            t2.sparse_bytes(s.h as f64),
            (s.h * 32 + t2.layer_bytes()) as f64
        );
        assert_eq!(ring_len(18 << 20), 15);
        assert_eq!(ring_len(300 << 20), 2);
    }

    #[test]
    fn zipf_lists_valid() {
        let mut r = Rng::new(7);
        let (h, k) = (5000, 1000);
        let zl = zipf_lists(&mut r, h, k, 32, 1.0);
        let mean = zl.iter().map(|l| l.len()).sum::<usize>() as f64 / zl.len() as f64;
        assert!((mean - k as f64).abs() < 0.05 * k as f64, "mean {mean}");
        for l in &zl {
            assert!(l.windows(2).all(|w| w[0] < w[1]) && l.iter().all(|&i| (i as usize) < h));
        }
        let mut cnt = vec![0usize; h];
        zl.iter().flatten().for_each(|&i| cnt[i as usize] += 1);
        cnt.sort_unstable_by(|a, b| b.cmp(a));
        let top: usize = cnt[..h / 5].iter().sum();
        assert!(
            top as f64 > 0.5 * (mean * zl.len() as f64),
            "top20 share too low"
        );
    }
}
