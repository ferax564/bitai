//! Round 3 Study B: Zipfian cache-crossover curve + bit-exact x86_64 AVX2 backend.
//!
//! Kernels (all integer, bit-exact vs the `int_wht.rs` scalar reference):
//!   - ColMajor i16 (prefetch touch-pass + AVX2 `vpmovsxwd` widen + `vpaddd`)
//!   - Compact2Bit128 x NB (34 B/feat/block, LUT-free bit-test) + AVX2 inverse WHT-128
//!   - Compact128 base-3 x NB (28 B/feat/block, 8-byte LUT unpack) + AVX2 inverse WHT-128
//! NB = classes / 128 (1, 2 or 8). Portable scalar fallback on non-x86 / no-AVX2 hosts.
//!
//! Run: cargo run --release --bin bench_zipf_avx2 -- [--tokens N] [--reps R] [--warmup W]
//!      [--text8 /tmp/text8] [--dist uniform,text8,zipf]
//! Test: cargo test --release --bin bench_zipf_avx2
#[path = "../int_wht.rs"]
mod int_wht;

use int_wht::{
    wht_inplace_i64, BlockStorage, HadamardMode, TernaryBitsBlock, TernaryG128Block,
    TernaryG128ColumnMatrix, MAX_K_I32_SINGLE, RAND_SIGNS_256, TRIT_UNPACK_LUT,
};
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------- shared helpers

struct Sm(u64);
impl Sm {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Same contents as int_wht's private `TRIT_LUT_U64`: low 5 bytes = trits as i8.
fn trit_lut_u64() -> &'static [u64; 256] {
    static LUT: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0u64; 256];
        for (b, e) in lut.iter_mut().enumerate() {
            for k in 0..5 {
                *e |= ((TRIT_UNPACK_LUT[b][k] as u8) as u64) << (8 * k);
            }
        }
        lut
    })
}

#[inline(always)]
fn finish_slot(v: i64, slot: usize) -> i32 {
    let v = (v >> 7) as i32;
    if RAND_SIGNS_256[slot] < 0 {
        -v
    } else {
        v
    }
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ---------------------------------------------------------------- models

/// Column-major i16: `cols[f * nc + c]`.
struct ColI16 {
    nc: usize,
    cols: Vec<i16>,
}

/// NB compact WHT-128 blocks per feature, contiguous per column: `blocks[f * nb + b]`.
struct ColTern<B> {
    nb: usize,
    blocks: Vec<B>,
}

impl ColI16 {
    fn score_scalar(&self, set: &[usize], out: &mut [i32]) {
        let nc = self.nc;
        out[..nc].fill(0);
        for &f in set {
            let row = &self.cols[f * nc..(f + 1) * nc];
            for c in 0..nc {
                out[c] = out[c].wrapping_add(row[c] as i32);
            }
        }
    }
    #[inline]
    fn score(&self, set: &[usize], out: &mut [i32], avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if avx2 && self.nc % 64 == 0 {
            // SAFETY: caller verified AVX2 at runtime; nc % 64 == 0; out.len() >= nc.
            unsafe { x86::colmajor_i16(&self.cols, self.nc, set, out) };
            return;
        }
        let _ = avx2;
        self.score_scalar(set, out);
    }
}

/// i64 scalar fallback (same math as `TernaryG128ColumnMatrix::score_sparse_scalar`).
trait Block: Copy {
    fn acc_i64(&self, acc: &mut [i64]);
}
impl Block for TernaryBitsBlock {
    fn acc_i64(&self, acc: &mut [i64]) {
        self.accumulate_into(acc)
    }
}
impl Block for TernaryG128Block {
    fn acc_i64(&self, acc: &mut [i64]) {
        self.accumulate_into(acc)
    }
}

impl<B: Block> ColTern<B> {
    fn score_scalar(&self, set: &[usize], out: &mut [i32]) {
        for b in 0..self.nb {
            let mut acc = [0i64; 128];
            for &f in set {
                self.blocks[f * self.nb + b].acc_i64(&mut acc);
            }
            wht_inplace_i64(&mut acc);
            for slot in 0..128 {
                out[b * 128 + slot] = finish_slot(acc[slot], slot);
            }
        }
    }
}

impl ColTern<TernaryBitsBlock> {
    #[inline]
    fn score(&self, set: &[usize], out: &mut [i32], avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if avx2 && set.len() <= MAX_K_I32_SINGLE {
            // SAFETY: AVX2 verified; i32 exactness bound checked; out.len() >= 128*nb.
            unsafe { x86::tern_2bit(&self.blocks, self.nb, set, out) };
            return;
        }
        let _ = avx2;
        self.score_scalar(set, out);
    }
}

impl ColTern<TernaryG128Block> {
    #[inline]
    fn score(&self, set: &[usize], out: &mut [i32], avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if avx2 && set.len() <= MAX_K_I32_SINGLE {
            // SAFETY: as above.
            unsafe { x86::tern_base3(&self.blocks, self.nb, set, out) };
            return;
        }
        let _ = avx2;
        self.score_scalar(set, out);
    }
}

/// Quantize class-major i16 weights (`w[c * nf + f]`, padded with >=128 zero classes so each
/// block can be fed to `from_current_weights` without a copy) through the int_wht.rs codec.
/// Returns base-3 + 2-bitplane layouts (identical codebook) and the per-block int_wht
/// reference matrices used for parity.
fn quantize_blocks(
    w_padded: &[i16],
    nf: usize,
    nb: usize,
) -> (
    ColTern<TernaryG128Block>,
    ColTern<TernaryBitsBlock>,
    Vec<TernaryG128ColumnMatrix>,
) {
    let slots: Vec<usize> = (0..128).collect();
    let mut b3 = vec![TernaryG128Block::ZERO; nf * nb];
    let mut refs = Vec::with_capacity(nb);
    for b in 0..nb {
        let m = TernaryG128ColumnMatrix::from_current_weights(
            &w_padded[b * 128 * nf..],
            nf,
            HadamardMode::Compact128,
            &slots,
        );
        if let BlockStorage::Single(v) = &m.blocks {
            for f in 0..nf {
                b3[f * nb + b] = v[f];
            }
        }
        refs.push(m);
    }
    let bits: Vec<TernaryBitsBlock> = b3.iter().map(TernaryBitsBlock::from_base3).collect();
    (
        ColTern { nb, blocks: b3 },
        ColTern { nb, blocks: bits },
        refs,
    )
}

/// int_wht.rs reference: per-block `score_sparse_scalar` (i64), block b -> classes 128b..
fn reference_scores(refs: &[TernaryG128ColumnMatrix], set: &[usize], out: &mut [i32]) {
    let mut tmp = [0i32; 256];
    for (b, m) in refs.iter().enumerate() {
        m.score_sparse_scalar(set, &mut tmp);
        out[b * 128..(b + 1) * 128].copy_from_slice(&tmp[..128]);
    }
}

/// Same blocks, but stored as `Compact2Bit128` int_wht matrices (2-bitplane reference path).
fn bits_reference(t: &ColTern<TernaryBitsBlock>, nf: usize) -> Vec<TernaryG128ColumnMatrix> {
    (0..t.nb)
        .map(|b| TernaryG128ColumnMatrix {
            n_features: nf,
            mode: HadamardMode::Compact2Bit128,
            blocks: BlockStorage::Bits((0..nf).map(|f| t.blocks[f * t.nb + b]).collect()),
            compact_classes: (0..128).collect(),
            scale_clamped_blocks: 0,
        })
        .collect()
}

// ---------------------------------------------------------------- AVX2 kernels

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn prefetch_range(p: *const u8, n: usize) {
        let mut o = 0;
        while o < n {
            _mm_prefetch::<_MM_HINT_T0>(p.add(o) as *const i8);
            o += 64;
        }
        if n > 0 {
            _mm_prefetch::<_MM_HINT_T0>(p.add(n - 1) as *const i8);
        }
    }

    /// Prefetched ColMajor i16: 64-class chunks (8 x 8 i32 accumulators in registers),
    /// `vpmovsxwd ymm, m128` widening loads + `vpaddd` (wrapping, == scalar reference).
    #[target_feature(enable = "avx2")]
    pub unsafe fn colmajor_i16(cols: &[i16], nc: usize, set: &[usize], out: &mut [i32]) {
        debug_assert!(nc % 64 == 0 && out.len() >= nc);
        let base = cols.as_ptr();
        for &f in set {
            assert!((f + 1) * nc <= cols.len());
            prefetch_range(base.add(f * nc) as *const u8, nc * 2);
        }
        let mut c0 = 0;
        while c0 < nc {
            let mut a = [_mm256_setzero_si256(); 8];
            for &f in set {
                let p = base.add(f * nc + c0);
                for j in 0..8 {
                    let x = _mm_loadu_si128(p.add(8 * j) as *const __m128i);
                    a[j] = _mm256_add_epi32(a[j], _mm256_cvtepi16_epi32(x));
                }
            }
            for j in 0..8 {
                _mm256_storeu_si256(out.as_mut_ptr().add(c0 + 8 * j) as *mut __m256i, a[j]);
            }
            c0 += 64;
        }
    }

    /// In-place WHT-128 on 16 x (8 x i32), wrapping; identical to `wht_inplace_i32`
    /// (butterfly stages commute, all ops are exact mod 2^32).
    #[target_feature(enable = "avx2")]
    pub unsafe fn wht128(v: &mut [__m256i; 16]) {
        for x in v.iter_mut() {
            // h = 1: pairs (0,1)
            let s = _mm256_shuffle_epi32::<0xB1>(*x);
            let y = _mm256_blend_epi32::<0xAA>(_mm256_add_epi32(*x, s), _mm256_sub_epi32(s, *x));
            // h = 2: pairs (0,2),(1,3)
            let s = _mm256_shuffle_epi32::<0x4E>(y);
            let y = _mm256_blend_epi32::<0xCC>(_mm256_add_epi32(y, s), _mm256_sub_epi32(s, y));
            // h = 4: 128-bit halves
            let s = _mm256_permute2x128_si256::<0x01>(y, y);
            *x = _mm256_blend_epi32::<0xF0>(_mm256_add_epi32(y, s), _mm256_sub_epi32(s, y));
        }
        // h = 8..64: whole-vector butterflies, vector stride hv
        let mut hv = 1;
        while hv < 16 {
            let mut b = 0;
            while b < 16 {
                for i in b..b + hv {
                    let (x, y) = (v[i], v[i + hv]);
                    v[i] = _mm256_add_epi32(x, y);
                    v[i + hv] = _mm256_sub_epi32(x, y);
                }
                b += 2 * hv;
            }
            hv *= 2;
        }
    }

    /// `out[slot] = sign[slot] * (v[slot] >> 7)`, vectorized.
    #[target_feature(enable = "avx2")]
    unsafe fn finish(v: &[__m256i; 16], out: &mut [i32]) {
        debug_assert!(out.len() >= 128);
        let signs = signs_i32();
        for j in 0..16 {
            let sg = _mm256_loadu_si256(signs.as_ptr().add(8 * j) as *const __m256i);
            let r = _mm256_sign_epi32(_mm256_srai_epi32::<7>(v[j]), sg);
            _mm256_storeu_si256(out.as_mut_ptr().add(8 * j) as *mut __m256i, r);
        }
    }

    fn signs_i32() -> &'static [i32; 128] {
        static S: std::sync::OnceLock<[i32; 128]> = std::sync::OnceLock::new();
        S.get_or_init(|| std::array::from_fn(|i| RAND_SIGNS_256[i] as i32))
    }

    /// acc[q] += s * t[q] for 32 i8 trits t in natural order (t in {-1,0,1}; `vpsignd`
    /// gives exactly s*t, cheaper than `vpmulld`).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac32(acc: &mut [__m256i], t: __m256i, s: __m256i) {
        let lo = _mm256_castsi256_si128(t);
        let hi = _mm256_extracti128_si256::<1>(t);
        let parts = [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)];
        for q in 0..4 {
            acc[q] = _mm256_add_epi32(acc[q], _mm256_sign_epi32(s, _mm256_cvtepi8_epi32(parts[q])));
        }
    }

    /// Compact2Bit128 x NB: per block, two 64-lane passes (8 acc regs each), LUT-free
    /// bit-test (`vpand`+`vpcmpeqb`) -> trits, then one AVX2 inverse WHT-128 per block.
    #[target_feature(enable = "avx2")]
    pub unsafe fn tern_2bit(
        blocks: &[TernaryBitsBlock],
        nb: usize,
        set: &[usize],
        out: &mut [i32],
    ) {
        debug_assert!(out.len() >= 128 * nb);
        let bp = blocks.as_ptr();
        for &f in set {
            assert!((f + 1) * nb <= blocks.len());
            prefetch_range(
                bp.add(f * nb) as *const u8,
                nb * std::mem::size_of::<TernaryBitsBlock>(),
            );
        }
        // sel[q]: low lane bytes = 1 << 2q, high lane bytes = 1 << (2q+1) -> 32 natural-order trits
        let mut sel = [_mm256_setzero_si256(); 4];
        for (q, m) in sel.iter_mut().enumerate() {
            *m = _mm256_setr_m128i(_mm_set1_epi8(1 << (2 * q)), _mm_set1_epi8((1u8 << (2 * q + 1)) as i8));
        }
        for b in 0..nb {
            let mut v = [_mm256_setzero_si256(); 16];
            for h in 0..2 {
                let mut acc = [_mm256_setzero_si256(); 8];
                for &f in set {
                    let blk = &*bp.add(f * nb + b);
                    if blk.scale == 0 {
                        continue;
                    }
                    let s = _mm256_set1_epi32(blk.scale as i32);
                    let p = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        blk.pos.as_ptr() as *const __m128i
                    ));
                    let n = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        blk.neg.as_ptr() as *const __m128i
                    ));
                    for j in 0..2 {
                        let m = sel[2 * h + j];
                        let pm = _mm256_cmpeq_epi8(_mm256_and_si256(p, m), m);
                        let nm = _mm256_cmpeq_epi8(_mm256_and_si256(n, m), m);
                        // masks are 0/-1: nm - pm = +1 (pos), -1 (neg), 0
                        mac32(&mut acc[4 * j..4 * j + 4], _mm256_sub_epi8(nm, pm), s);
                    }
                }
                v[8 * h..8 * h + 8].copy_from_slice(&acc);
            }
            wht128(&mut v);
            finish(&v, &mut out[b * 128..]);
        }
    }

    /// Compact128 base-3 x NB: 8-byte LUT unpack of the half's 13 groups into a stack
    /// buffer, then the same widen + sign-MAC + AVX2 WHT-128.
    #[target_feature(enable = "avx2")]
    pub unsafe fn tern_base3(
        blocks: &[TernaryG128Block],
        nb: usize,
        set: &[usize],
        out: &mut [i32],
    ) {
        debug_assert!(out.len() >= 128 * nb);
        let lut = trit_lut_u64();
        let bp = blocks.as_ptr();
        for &f in set {
            assert!((f + 1) * nb <= blocks.len());
            prefetch_range(
                bp.add(f * nb) as *const u8,
                nb * std::mem::size_of::<TernaryG128Block>(),
            );
        }
        let mut buf = [0u8; 136];
        for b in 0..nb {
            let mut v = [_mm256_setzero_si256(); 16];
            for h in 0..2 {
                let (g0, g1) = if h == 0 { (0, 13) } else { (12, 26) };
                let mut acc = [_mm256_setzero_si256(); 8];
                for &f in set {
                    let blk = &*bp.add(f * nb + b);
                    if blk.scale == 0 {
                        continue;
                    }
                    for g in g0..g1 {
                        // 5*g + 8 <= 133 < 136
                        (buf.as_mut_ptr().add(5 * g) as *mut u64)
                            .write_unaligned(lut[*blk.packed.get_unchecked(g) as usize].to_le());
                    }
                    let s = _mm256_set1_epi32(blk.scale as i32);
                    let p = buf.as_ptr().add(64 * h);
                    mac32(&mut acc[0..4], _mm256_loadu_si256(p as *const __m256i), s);
                    mac32(
                        &mut acc[4..8],
                        _mm256_loadu_si256(p.add(32) as *const __m256i),
                        s,
                    );
                }
                v[8 * h..8 * h + 8].copy_from_slice(&acc);
            }
            wht128(&mut v);
            finish(&v, &mut out[b * 128..]);
        }
    }
}

// ---------------------------------------------------------------- traces

/// Flat token trace: `ids[off[t]..off[t+1]]` = sorted unique active features of token t.
struct Trace {
    ids: Vec<usize>,
    off: Vec<usize>,
}
impl Trace {
    fn tok(&self, t: usize) -> &[usize] {
        &self.ids[self.off[t]..self.off[t + 1]]
    }
    fn len(&self) -> usize {
        self.off.len() - 1
    }
    fn push(&mut self, set: &mut Vec<usize>) {
        set.sort_unstable();
        set.dedup();
        self.ids.extend_from_slice(set);
        self.off.push(self.ids.len());
        set.clear();
    }
    fn new() -> Self {
        Trace {
            ids: Vec::new(),
            off: vec![0],
        }
    }
}

fn trace_uniform(nf: usize, k: usize, n: usize, seed: u64) -> Trace {
    let mut rng = Sm(seed);
    let mut tr = Trace::new();
    let mut set = Vec::with_capacity(k);
    for _ in 0..n {
        while set.len() < k {
            let f = rng.below(nf);
            if !set.contains(&f) {
                set.push(f);
            }
        }
        tr.push(&mut set);
    }
    tr
}

/// Parametric Zipf(s=1.0) over ranks 1..=nf, ranks scattered over feature ids by a random
/// permutation (hashing scatters hot features). k distinct per token (rejection).
fn trace_zipf(nf: usize, k: usize, n: usize, seed: u64) -> Trace {
    let mut rng = Sm(seed);
    let mut cdf = Vec::with_capacity(nf); // setup-only f64, never in the scoring path
    let mut acc = 0f64;
    for r in 1..=nf {
        acc += 1.0 / r as f64;
        cdf.push(acc);
    }
    let mut perm: Vec<usize> = (0..nf).collect();
    for i in (1..nf).rev() {
        perm.swap(i, rng.below(i + 1));
    }
    let mut tr = Trace::new();
    let mut set = Vec::with_capacity(k);
    for _ in 0..n {
        while set.len() < k {
            let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64 * acc;
            let r = cdf.partition_point(|&c| c < u).min(nf - 1);
            let f = perm[r];
            if !set.contains(&f) {
                set.push(f);
            }
        }
        tr.push(&mut set);
    }
    tr
}

/// Real text8 trace using the ngram-pcp hash recipes (`binary_ngram_perceptron.rs`, h1 only):
/// position one-hot (8 x 256 dense) + bigram/skip/trigram/4-gram/5-gram/conjunction hashes
/// into proportional sub-ranges of the remaining `nf - 2048` ids. ~60 active/token.
fn trace_text8(text: &[u8], start: usize, n: usize, nf: usize) -> Trace {
    assert!(nf > 4096 - 1 && start >= 24 && start + n <= text.len());
    let r = nf - 2048;
    // bigram 20%, skip 10%, tri 20%, 4g 20%, 5g 15%, conj 15%
    let pct = [20usize, 10, 20, 20, 15, 15];
    let mut offs = [0usize; 6];
    let mut lens = [0usize; 6];
    let mut o = 2048;
    for g in 0..6 {
        lens[g] = if g == 5 { nf - o } else { r * pct[g] / 100 };
        offs[g] = o;
        o += lens[g];
    }
    let hb = |g: usize, h: u64| offs[g] + (h as usize) % lens[g];
    let mut tr = Trace::new();
    let mut set = Vec::with_capacity(80);
    for t in start..start + n {
        let c = &text[t - 24..t]; // context ending at t-1; predicting text[t]
        let l = c.len();
        let at = |p: usize| c[l - 1 - p] as u64; // p bytes back from the end
        for p in 0..8 {
            set.push(p * 256 + at(p) as usize);
        }
        for p in 0..8 {
            let (b1, b2) = (at(p + 1), at(p));
            set.push(hb(
                0,
                (b1.wrapping_mul(257) ^ b2.wrapping_mul(1031)).wrapping_add(p as u64 * 7919),
            ));
        }
        for &sk in &[2u64, 3, 5, 7, 11, 13, 17, 23] {
            let h = (at(0).wrapping_mul(6271) ^ at(sk as usize).wrapping_mul(8191))
                .wrapping_add(sk * 12289);
            set.push(hb(1, h));
        }
        for p in 0..8 {
            let (b0, b1, b2) = (at(p + 2), at(p + 1), at(p));
            let h = (b0.wrapping_mul(131) ^ b1.wrapping_mul(8191) ^ b2.wrapping_mul(524287))
                .wrapping_add(p as u64 * 6271);
            set.push(hb(2, h));
        }
        for p in 0..8 {
            let (b0, b1, b2, b3) = (at(p + 3), at(p + 2), at(p + 1), at(p));
            let h = (b0.wrapping_mul(131)
                ^ b1.wrapping_mul(8191)
                ^ b2.wrapping_mul(524287)
                ^ b3.wrapping_mul(6291469))
            .wrapping_add(p as u64 * 1048583);
            set.push(hb(3, h));
        }
        for p in 0..8 {
            let (b0, b1, b2, b3, b4) = (at(p + 4), at(p + 3), at(p + 2), at(p + 1), at(p));
            let h = (b0.wrapping_mul(131)
                ^ b1.wrapping_mul(8191)
                ^ b2.wrapping_mul(524287)
                ^ b3.wrapping_mul(6291469)
                ^ b4.wrapping_mul(104729))
            .wrapping_add(p as u64 * 15485867);
            set.push(hb(4, h));
        }
        for p in 0..8 {
            let (b0, b1) = (at(p), at(p + 1));
            set.push(hb(
                5,
                b0.wrapping_mul(257) ^ b1.wrapping_mul(65537) ^ (p as u64).wrapping_mul(131071),
            ));
        }
        for &sk in &[2u64, 3, 5, 8, 13] {
            let h = at(0).wrapping_mul(6271)
                ^ at(sk as usize).wrapping_mul(524287)
                ^ sk.wrapping_mul(131071);
            set.push(hb(5, h));
        }
        tr.push(&mut set);
    }
    tr
}

/// Access-locality stats: mean k, distinct columns, share of accesses hitting the top 1% of
/// features, and #columns covering 50% / 90% of accesses.
fn locality(tr: &Trace, nf: usize) -> (f64, usize, f64, usize, usize) {
    let mut cnt = vec![0u32; nf];
    for &f in &tr.ids {
        cnt[f] += 1;
    }
    let distinct = cnt.iter().filter(|&&c| c > 0).count();
    cnt.sort_unstable_by(|a, b| b.cmp(a));
    let total = tr.ids.len() as u64;
    let top1: u64 = cnt[..(nf / 100).max(1)].iter().map(|&c| c as u64).sum();
    let (mut run, mut c50, mut c90) = (0u64, 0, 0);
    for (i, &c) in cnt.iter().enumerate() {
        run += c as u64;
        if c50 == 0 && run * 2 >= total {
            c50 = i + 1;
        }
        if run * 10 >= total * 9 {
            c90 = i + 1;
            break;
        }
    }
    (
        total as f64 / tr.len() as f64,
        distinct,
        top1 as f64 / total as f64,
        c50,
        c90,
    )
}

// ---------------------------------------------------------------- benchmark

fn gen_weights(nf: usize, nc: usize, seed: u64) -> (Vec<i16>, ColI16) {
    let mut rng = Sm(seed);
    // class-major, padded with 128 zero classes; perceptron-like [-127,127], ~25% zeros
    let mut w = vec![0i16; (nc + 128) * nf];
    for x in w[..nc * nf].iter_mut() {
        *x = if rng.below(4) == 0 {
            0
        } else {
            rng.below(255) as i16 - 127
        };
    }
    let mut cols = vec![0i16; nf * nc];
    for c in 0..nc {
        for f in 0..nf {
            cols[f * nc + c] = w[c * nf + f];
        }
    }
    (w, ColI16 { nc, cols })
}

const MB: f64 = 1048576.0;

#[allow(clippy::too_many_arguments)]
fn run_regime(
    dist: &str,
    tr: &Trace,
    nf: usize,
    nc: usize,
    reps: usize,
    warm: usize,
    avx2: bool,
) -> Vec<String> {
    let nb = nc / 128;
    let t0 = Instant::now();
    let (w, i16m) = gen_weights(nf, nc, 0xB17A1 ^ (nf * 1000 + nc) as u64);
    let (b3, bits, refs) = quantize_blocks(&w, nf, nb);
    drop(w);
    let build_s = t0.elapsed().as_secs_f64();
    let n_tok = tr.len();

    // Parity on first 10K tokens: AVX2 vs int_wht.rs scalar reference (i16: vs scalar loop).
    let bits_refs = bits_reference(&bits, nf);
    let pn = 10_000.min(n_tok);
    let (mut a, mut r) = (vec![0i32; nc], vec![0i32; nc]);
    let mut mism = [0usize; 3];
    for t in 0..pn {
        let set = tr.tok(t);
        i16m.score(set, &mut a, avx2);
        i16m.score_scalar(set, &mut r);
        mism[0] += a.iter().zip(&r).filter(|(x, y)| x != y).count();
        reference_scores(&refs, set, &mut r);
        bits.score(set, &mut a, avx2);
        mism[1] += a.iter().zip(&r).filter(|(x, y)| x != y).count();
        b3.score(set, &mut a, avx2);
        mism[2] += a.iter().zip(&r).filter(|(x, y)| x != y).count();
        let mut r2 = vec![0i32; nc];
        reference_scores(&bits_refs, set, &mut r2);
        mism[1] += r2.iter().zip(&r).filter(|(x, y)| x != y).count();
    }
    drop(bits_refs);
    drop(refs);

    let names = [
        "ColMajor i16 AVX2+pf",
        "Compact2Bit128 AVX2",
        "Compact128 base-3 AVX2",
    ];
    let bytes = [
        i16m.cols.len() * 2,
        bits.blocks.len() * 34,
        b3.blocks.len() * 28,
    ];
    let mut times = vec![Vec::new(); 3];
    let mut out = vec![0i32; nc];
    let mut checksum = 0i64;
    for rep in 0..warm + reps {
        for s in 0..3 {
            let st = Instant::now();
            for t in 0..n_tok {
                let set = black_box(tr.tok(t));
                match s {
                    0 => i16m.score(set, &mut out, avx2),
                    1 => bits.score(set, &mut out, avx2),
                    _ => b3.score(set, &mut out, avx2),
                }
                black_box(&mut out);
                checksum = checksum.wrapping_add(out[t % nc] as i64);
            }
            if rep >= warm {
                times[s].push(st.elapsed().as_secs_f64() * 1e6 / n_tok as f64);
            }
        }
    }
    black_box(checksum);
    let med = |v: &Vec<f64>| {
        let mut s = v.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (s[s.len() / 2], s[0], s[s.len() - 1])
    };
    let bar = med(&times[0]).0;
    let mut rows = Vec::new();
    for s in 0..3 {
        let (m, lo, hi) = med(&times[s]);
        rows.push(format!(
            "| {} | {}K | {} | {} | {:.2} | {:.3} | {:.3} | {:.3} | {:.2}x | {} |",
            dist,
            nf / 1024,
            nc,
            names[s],
            bytes[s] as f64 / MB,
            m,
            lo,
            hi,
            bar / m,
            if mism[s] == 0 {
                "PASS".to_string()
            } else {
                format!("FAIL({})", mism[s])
            }
        ));
        println!("[PARSEABLE] dist={} nf={} nc={} scorer=\"{}\" mb={:.3} med_us={:.4} min_us={:.4} max_us={:.4} speedup={:.3} mismatches={}",
            dist, nf, nc, names[s], bytes[s] as f64 / MB, m, lo, hi, bar / m, mism[s]);
    }
    eprintln!("  built {}x{} in {:.1}s", nf, nc, build_s);
    rows
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let num = |flag: &str, d: usize| get(flag).and_then(|v| v.parse().ok()).unwrap_or(d);
    let n_tok = num("--tokens", 100_000);
    let reps = num("--reps", 7);
    let warm = num("--warmup", 2);
    let text8_path = get("--text8").unwrap_or_else(|| "/tmp/text8".into());
    let dists = get("--dist").unwrap_or_else(|| "uniform,text8,zipf".into());
    let avx2 = has_avx2() && !args.iter().any(|a| a == "--no-simd");
    println!(
        "bench_zipf_avx2: {} predictions, {} warmup + {} interleaved timed repeats, avx2={}",
        n_tok, warm, reps, avx2
    );
    let text = if dists.contains("text8") {
        let t = std::fs::read(&text8_path).unwrap_or_else(|e| panic!("read {}: {}", text8_path, e));
        assert!(t.len() >= 95_000_000 + n_tok, "text8 too short");
        Some(t)
    } else {
        None
    };
    let regimes: Vec<(usize, usize)> = [4usize, 16, 32, 64, 128, 256]
        .iter()
        .map(|&k| (k * 1024, 128))
        .chain([16usize, 64, 128].iter().map(|&k| (k * 1024, 256)))
        .chain([16usize, 32, 64].iter().map(|&k| (k * 1024, 1024)))
        .collect();

    let mut table = Vec::new();
    let mut loc_rows = Vec::new();
    for dist in dists.split(',') {
        let mut cur_nf = 0;
        let mut tr = Trace::new();
        for &(nf, nc) in &regimes {
            if nf != cur_nf {
                tr = match dist {
                    "uniform" => trace_uniform(nf, 64, n_tok, 0x0A11 ^ nf as u64),
                    "zipf" => trace_zipf(nf, 64, n_tok, 0x21FF ^ nf as u64),
                    "text8" => trace_text8(text.as_ref().unwrap(), 95_000_000, n_tok, nf),
                    d => panic!("unknown dist {}", d),
                };
                cur_nf = nf;
                let (k, distinct, top1, c50, c90) = locality(&tr, nf);
                loc_rows.push(format!(
                    "| {} | {}K | {:.1} | {} ({:.1}%) | {:.1}% | {} | {} | {:.2} / {:.2} MB |",
                    dist,
                    nf / 1024,
                    k,
                    distinct,
                    100.0 * distinct as f64 / nf as f64,
                    100.0 * top1,
                    c50,
                    c90,
                    c90 as f64 * 256.0 / MB,
                    c90 as f64 * 34.0 / MB
                ));
            }
            eprintln!("regime dist={} nf={} nc={}", dist, nf, nc);
            table.extend(run_regime(dist, &tr, nf, nc, reps, warm, avx2));
        }
    }
    println!("\n## Access locality (per trace)\n");
    println!("| Dist | Features | mean k | distinct cols touched | top-1% feature share | cols for 50% | cols for 90% | 90% hot set @128 cls (i16 / 2bit) |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for r in &loc_rows {
        println!("{}", r);
    }
    println!("\n## Timing\n");
    println!("| Dist | Features | Classes | Scorer | Weights MB | median µs/tok | min | max | vs i16 AVX2 | parity (10K tok) |");
    println!("|---|---:|---:|---|---:|---:|---:|---:|---:|---|");
    for r in &table {
        println!("{}", r);
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod parity_tests {
    use super::*;

    fn rand_block(rng: &mut Sm) -> TernaryG128Block {
        let scale = match rng.below(10) {
            0 => i16::MAX,
            1 => i16::MIN,
            2 => 0,
            3 => -1,
            _ => rng.next() as i16,
        };
        let zero_pct = rng.below(100);
        let trits: [i8; 128] = std::array::from_fn(|_| {
            if rng.below(100) < zero_pct {
                0
            } else if rng.below(2) == 0 {
                1
            } else {
                -1
            }
        });
        TernaryG128Block::pack(scale, &trits)
    }

    fn rand_model(
        nf: usize,
        nb: usize,
        rng: &mut Sm,
    ) -> (ColTern<TernaryG128Block>, ColTern<TernaryBitsBlock>) {
        let b3: Vec<_> = (0..nf * nb).map(|_| rand_block(rng)).collect();
        let bits = b3.iter().map(TernaryBitsBlock::from_base3).collect();
        (ColTern { nb, blocks: b3 }, ColTern { nb, blocks: bits })
    }

    fn base3_reference(t: &ColTern<TernaryG128Block>, nf: usize) -> Vec<TernaryG128ColumnMatrix> {
        (0..t.nb)
            .map(|b| TernaryG128ColumnMatrix {
                n_features: nf,
                mode: HadamardMode::Compact128,
                blocks: BlockStorage::Single((0..nf).map(|f| t.blocks[f * t.nb + b]).collect()),
                compact_classes: (0..128).collect(),
                scale_clamped_blocks: 0,
            })
            .collect()
    }

    /// Returns mismatching class count (both layouts) over the given sets.
    fn check(
        nf: usize,
        b3: &ColTern<TernaryG128Block>,
        bits: &ColTern<TernaryBitsBlock>,
        sets: &[Vec<usize>],
    ) -> usize {
        let nc = 128 * b3.nb;
        let (r3, rb) = (base3_reference(b3, nf), bits_reference(bits, nf));
        let (mut a, mut r) = (vec![0i32; nc], vec![0i32; nc]);
        let mut bad = 0;
        for set in sets {
            reference_scores(&r3, set, &mut r);
            b3.score(set, &mut a, has_avx2());
            bad += a.iter().zip(&r).filter(|(x, y)| x != y).count();
            bits.score(set, &mut a, has_avx2());
            bad += a.iter().zip(&r).filter(|(x, y)| x != y).count();
            reference_scores(&rb, set, &mut a);
            bad += a.iter().zip(&r).filter(|(x, y)| x != y).count();
        }
        bad
    }

    #[test]
    fn avx2_is_active_on_x86() {
        #[cfg(target_arch = "x86_64")]
        assert!(has_avx2(), "x86_64 host without AVX2: SIMD paths untested");
    }

    #[test]
    fn wht128_avx2_matches_scalar_i32() {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            use std::arch::x86_64::*;
            let mut rng = Sm(7);
            for it in 0..2000 {
                let x: [i32; 128] = std::array::from_fn(|i| match (it + i) % 7 {
                    0 => i32::MAX,
                    1 => i32::MIN,
                    _ => rng.next() as i32,
                });
                let mut want = x;
                int_wht::wht_inplace_i32(&mut want);
                let mut got = [0i32; 128];
                unsafe {
                    let mut v: [__m256i; 16] = std::array::from_fn(|j| {
                        _mm256_loadu_si256(x.as_ptr().add(8 * j) as *const __m256i)
                    });
                    x86::wht128(&mut v);
                    for j in 0..16 {
                        _mm256_storeu_si256(got.as_mut_ptr().add(8 * j) as *mut __m256i, v[j]);
                    }
                }
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn randomized_10k_sparse_sets_x1_x2_x8() {
        let mut rng = Sm(0x5EED);
        let mut total = 0;
        for &nb in &[1usize, 2, 8] {
            let nf = 1024;
            let (b3, bits) = rand_model(nf, nb, &mut rng);
            let n_sets = if nb == 8 { 2000 } else { 4000 };
            let sets: Vec<Vec<usize>> = (0..n_sets)
                .map(|_| {
                    let k = 1 + rng.below(200);
                    (0..k).map(|_| rng.below(nf)).collect() // duplicates allowed: still must match
                })
                .collect();
            total += sets.len();
            assert_eq!(check(nf, &b3, &bits, &sets), 0, "nb={}", nb);
        }
        assert!(total >= 10_000);
    }

    #[test]
    fn extreme_scales_at_i32_bound_and_fallback() {
        // Every feature: all trits +1 (or -1) at |i16::MIN| -> |acc| = 128*k*32768 at k=511.
        for &(t, s) in &[(1i8, i16::MIN), (-1, i16::MIN), (1, i16::MAX), (-1, -1)] {
            let nf = 600;
            let blk = TernaryG128Block::pack(s, &[t; 128]);
            let b3 = ColTern {
                nb: 2,
                blocks: vec![blk; nf * 2],
            };
            let bits = ColTern {
                nb: 2,
                blocks: vec![TernaryBitsBlock::from_base3(&blk); nf * 2],
            };
            let sets = vec![
                (0..MAX_K_I32_SINGLE).collect::<Vec<_>>(), // i32 SIMD path, exact edge
                (0..MAX_K_I32_SINGLE + 1).collect::<Vec<_>>(), // i64 fallback path
                (0..nf).collect::<Vec<_>>(),
                vec![],
                vec![3],
            ];
            assert_eq!(check(nf, &b3, &bits, &sets), 0, "t={} s={}", t, s);
        }
    }

    #[test]
    fn tail_trits_125_127() {
        // Only trits in the last base-3 group (125..127) and the h=0/h=1 straddle group 12.
        let mut rng = Sm(99);
        let nf = 256;
        let blocks: Vec<TernaryG128Block> = (0..nf)
            .map(|_| {
                let mut tr = [0i8; 128];
                for i in [60usize, 61, 62, 63, 64, 125, 126, 127] {
                    tr[i] = [-1i8, 0, 1][rng.below(3)];
                }
                TernaryG128Block::pack(rng.next() as i16, &tr)
            })
            .collect();
        let bits = blocks.iter().map(TernaryBitsBlock::from_base3).collect();
        let (b3, bits) = (
            ColTern { nb: 1, blocks },
            ColTern {
                nb: 1,
                blocks: bits,
            },
        );
        let sets: Vec<Vec<usize>> = (0..500)
            .map(|_| (0..64).map(|_| rng.below(nf)).collect())
            .collect();
        assert_eq!(check(nf, &b3, &bits, &sets), 0);
    }

    #[test]
    fn quantized_from_weights_and_colmajor_i16() {
        for &nc in &[128usize, 256, 1024] {
            let nf = 2048;
            let (mut w, _) = gen_weights(nf, nc, nc as u64);
            for (i, x) in w[..nc * nf].iter_mut().enumerate() {
                if i % 97 == 0 {
                    *x = if i % 2 == 0 { i16::MAX } else { i16::MIN };
                }
            }
            let mut cols = vec![0i16; nf * nc];
            for c in 0..nc {
                for f in 0..nf {
                    cols[f * nc + c] = w[c * nf + f];
                }
            }
            let i16m = ColI16 { nc, cols };
            let (b3, bits, refs) = quantize_blocks(&w, nf, nc / 128);
            let mut rng = Sm(nc as u64);
            let (mut a, mut r) = (vec![0i32; nc], vec![0i32; nc]);
            for _ in 0..1000 {
                let set: Vec<usize> = (0..1 + rng.below(128)).map(|_| rng.below(nf)).collect();
                i16m.score(&set, &mut a, has_avx2());
                i16m.score_scalar(&set, &mut r);
                assert_eq!(a, r, "i16 nc={}", nc);
                if nc <= 256 {
                    // also vs int_wht.rs ColMajorI16Matrix scalar reference
                    let m = int_wht::ColMajorI16Matrix {
                        n_features: nf,
                        active_classes: (0..nc).collect(),
                        cols: i16m.cols.clone(),
                    };
                    let mut s256 = [0i32; 256];
                    m.score_sparse_scalar(&set, &mut s256);
                    assert_eq!(&a[..], &s256[..nc]);
                }
                reference_scores(&refs, &set, &mut r);
                bits.score(&set, &mut a, has_avx2());
                assert_eq!(a, r, "2bit nc={}", nc);
                b3.score(&set, &mut a, has_avx2());
                assert_eq!(a, r, "base3 nc={}", nc);
            }
        }
    }

    #[test]
    fn real_text8_trace_parity() {
        let Ok(text) = std::fs::read("/tmp/text8") else {
            eprintln!("SKIP: /tmp/text8 missing");
            return;
        };
        let nf = 16384;
        let tr = trace_text8(&text, 95_000_000, 10_000, nf);
        let mut rng = Sm(1);
        for &nb in &[1usize, 8] {
            let (b3, bits) = rand_model(nf, nb, &mut rng);
            let sets: Vec<Vec<usize>> = (0..tr.len()).map(|t| tr.tok(t).to_vec()).collect();
            assert_eq!(check(nf, &b3, &bits, &sets), 0, "nb={}", nb);
        }
    }
}
