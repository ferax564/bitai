#![allow(dead_code)]
/// Pure-integer Walsh-Hadamard Transform (WHT) and Bonsai-style Ternary g128 Codec.
///
/// Supports honest matched-byte controls and QAT lazy column requantization:
///   - `None`: raw ternary g128 across 256 classes (56 B/feature, 2 blocks)
///   - `Block128`: plain Sylvester WHT_128 across 256 classes (56 B/feature, block 1 dead for ASCII)
///   - `RandFull256`: SpinQuant/Bonsai randomized WHT_256 across 256 classes (56 B/feature, 2 live blocks)
///   - `Compact128`: single WHT_128 block over compact 128-slot vocab (28 B/feature = 4.64x vs 65-class i16!)
///   - `CompactResidual128`: matched 56 B/feature two-pass residual ternary on 1 compact WHT_128 block
///     (28 B coarse + 28 B residual = 56 B/feature, equal bytes to RandFull256!)
///   - `Compact2Bit128` / `Compact2BitRes128`: same codebooks as 2-bitplanes (34 / 68 B/feature)
///     for LUT-free NEON select kernels.
///   - `ColMajorI16Matrix`: fair column-contiguous pre-averaged i16 baseline for honest eval timing.

#[inline]
pub fn wht_inplace_i32(buf: &mut [i32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two(), "WHT length must be a power of 2");
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut base = 0usize;
        while base < n {
            for i in 0..h {
                let a = buf[base + i];
                let b = buf[base + i + h];
                buf[base + i] = a.wrapping_add(b);
                buf[base + i + h] = a.wrapping_sub(b);
            }
            base += step;
        }
        h = step;
    }
}

#[inline]
pub fn wht_inplace_i64(buf: &mut [i64]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two(), "WHT length must be a power of 2");
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut base = 0usize;
        while base < n {
            for i in 0..h {
                let a = buf[base + i];
                let b = buf[base + i + h];
                buf[base + i] = a.wrapping_add(b);
                buf[base + i + h] = a.wrapping_sub(b);
            }
            base += step;
        }
        h = step;
    }
}

const fn build_rand_signs_256() -> [i8; 256] {
    let mut signs = [1i8; 256];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut i = 0usize;
    while i < 256 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z = z ^ (z >> 31);
        signs[i] = if (z & 1) == 0 { 1 } else { -1 };
        i += 1;
    }
    signs
}

pub static RAND_SIGNS_256: [i8; 256] = build_rand_signs_256();

const fn build_trit_lut() -> [[i8; 5]; 256] {
    let mut lut = [[0i8; 5]; 256];
    let mut b = 0usize;
    while b < 243 {
        let mut v = b;
        let mut k = 0usize;
        while k < 5 {
            lut[b][k] = (v % 3) as i8 - 1;
            v /= 3;
            k += 1;
        }
        b += 1;
    }
    lut
}

pub static TRIT_UNPACK_LUT: [[i8; 5]; 256] = build_trit_lut();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HadamardMode {
    None,
    Block128,
    RandFull256,
    Compact128,
    CompactResidual128,
    /// Same codebook as `Compact128`, stored as 2 bitplanes (34 B/feature) for LUT-free SIMD.
    Compact2Bit128,
    /// Same codebook as `CompactResidual128`, stored as 2x2 bitplanes (68 B/feature).
    Compact2BitRes128,
}

impl HadamardMode {
    pub fn is_compact(self) -> bool {
        matches!(
            self,
            HadamardMode::Compact128
                | HadamardMode::CompactResidual128
                | HadamardMode::Compact2Bit128
                | HadamardMode::Compact2BitRes128
        )
    }
}

/// Base-3 packed ternary block: 2 B scale + 26 B (5 trits/byte) = 28 B physically.
#[derive(Clone, Copy)]
pub struct TernaryG128Block {
    pub scale: i16,
    pub packed: [u8; 26],
}

impl TernaryG128Block {
    pub const ZERO: Self = TernaryG128Block {
        scale: 0,
        packed: [121u8; 26],
    };

    /// Pack 128 trits in {-1,0,1} (base-3, 5 trits/byte; trits 128/129 pad as 0).
    pub fn pack(scale: i16, trits: &[i8; 128]) -> Self {
        let t = |i: usize| -> u8 {
            if i < 128 {
                (trits[i] + 1) as u8
            } else {
                1
            }
        };
        let mut packed = [0u8; 26];
        for g in 0..26 {
            let b = 5 * g;
            packed[g] = t(b) + 3 * t(b + 1) + 9 * t(b + 2) + 27 * t(b + 3) + 81 * t(b + 4);
        }
        TernaryG128Block { scale, packed }
    }

    pub fn unpack_trits(&self) -> [i8; 128] {
        let mut out = [0i8; 128];
        for i in 0..128 {
            out[i] = TRIT_UNPACK_LUT[self.packed[i / 5] as usize][i % 5];
        }
        out
    }

    /// Pure-integer MSE-optimal quantization of 128 i32 values into {-scale, 0, +scale}.
    /// Returns `(block, scale_clamped)`.
    pub fn quantize_from_i32_checked(vals: &[i32; 128]) -> (Self, bool) {
        let mut max_abs = 0i64;
        let mut sum_abs = 0i64;
        for &v in vals.iter() {
            let a = (v as i64).abs();
            if a > max_abs {
                max_abs = a;
            }
            sum_abs += a;
        }
        if max_abs == 0 {
            return (Self::ZERO, false);
        }

        let mean_abs = sum_abs / 128;
        let candidates: [i64; 8] = [
            (mean_abs / 2).max(1),
            ((mean_abs * 3) / 4).max(1),
            mean_abs.max(1),
            ((mean_abs * 3) / 2).max(1),
            (max_abs / 5).max(1),
            (max_abs / 3).max(1),
            (max_abs / 2).max(1),
            ((max_abs * 2) / 3).max(1),
        ];

        let mut best_sse = i128::MAX;
        let mut best_scale = 0i16;
        let mut best_thresh = 1i64;
        let mut best_clamped = false;

        for &tau in &candidates {
            let mut active_sum = 0i64;
            let mut active_cnt = 0i64;
            for &v in vals.iter() {
                let a = (v as i64).abs();
                if a >= tau {
                    active_sum += a;
                    active_cnt += 1;
                }
            }
            if active_cnt == 0 {
                continue;
            }
            let s_raw = (active_sum + active_cnt / 2) / active_cnt;
            let clamped = s_raw > i16::MAX as i64;
            let s = s_raw.clamp(1, i16::MAX as i64);

            let mut sse = 0i128;
            for &v in vals.iter() {
                let vi = v as i64;
                let recon = if vi >= tau {
                    s
                } else if vi <= -tau {
                    -s
                } else {
                    0
                };
                let diff = (vi - recon) as i128;
                sse += diff * diff;
            }

            if sse < best_sse {
                best_sse = sse;
                best_scale = s as i16;
                best_thresh = tau;
                best_clamped = clamped;
            }
        }

        if best_scale == 0 {
            return (Self::ZERO, false);
        }

        let mut trits = [0i8; 128];
        for i in 0..128 {
            let vi = vals[i] as i64;
            trits[i] = if vi >= best_thresh {
                1
            } else if vi <= -best_thresh {
                -1
            } else {
                0
            };
        }
        (Self::pack(best_scale, &trits), best_clamped)
    }

    pub fn quantize_from_i32(vals: &[i32; 128]) -> Self {
        Self::quantize_from_i32_checked(vals).0
    }

    #[inline]
    pub fn accumulate_into(&self, acc: &mut [i64]) {
        let s = self.scale as i64;
        if s == 0 {
            return;
        }
        for g in 0..25 {
            let t = TRIT_UNPACK_LUT[self.packed[g] as usize];
            let base = g * 5;
            acc[base] += s * t[0] as i64;
            acc[base + 1] += s * t[1] as i64;
            acc[base + 2] += s * t[2] as i64;
            acc[base + 3] += s * t[3] as i64;
            acc[base + 4] += s * t[4] as i64;
        }
        let t = TRIT_UNPACK_LUT[self.packed[25] as usize];
        acc[125] += s * t[0] as i64;
        acc[126] += s * t[1] as i64;
        acc[127] += s * t[2] as i64;
    }

    /// Reconstruct into `out[0..128]` (used for residual second-pass quantization).
    #[inline]
    pub fn reconstruct_i32(&self, out: &mut [i32; 128]) {
        let s = self.scale as i32;
        let t = self.unpack_trits();
        for i in 0..128 {
            out[i] = s * t[i] as i32;
        }
    }

    pub fn count_zeros(&self) -> usize {
        if self.scale == 0 {
            return 128;
        }
        self.unpack_trits().iter().filter(|&&t| t == 0).count()
    }
}

/// 2-bitplane ternary block: 2 B scale + 16 B pos mask + 16 B neg mask = 34 B physically.
/// Trit `i` lives in byte `i % 16`, bit `i / 16` of `pos`/`neg` (+1/-1). This SIMD layout makes
/// `vtstq_u8(plane, dup(1 << r))` yield trits `16r..16r+16` in natural lane order (no shuffles).
#[derive(Clone, Copy)]
pub struct TernaryBitsBlock {
    pub scale: i16,
    pub pos: [u8; 16],
    pub neg: [u8; 16],
}

impl TernaryBitsBlock {
    pub const ZERO: Self = TernaryBitsBlock {
        scale: 0,
        pos: [0; 16],
        neg: [0; 16],
    };

    pub fn from_trits(scale: i16, trits: &[i8; 128]) -> Self {
        let mut b = Self {
            scale,
            ..Self::ZERO
        };
        for i in 0..128 {
            match trits[i] {
                1 => b.pos[i & 15] |= 1 << (i >> 4),
                -1 => b.neg[i & 15] |= 1 << (i >> 4),
                _ => {}
            }
        }
        b
    }

    pub fn from_base3(b: &TernaryG128Block) -> Self {
        Self::from_trits(b.scale, &b.unpack_trits())
    }

    #[inline]
    pub fn accumulate_into(&self, acc: &mut [i64]) {
        let s = self.scale as i64;
        if s == 0 {
            return;
        }
        for i in 0..128 {
            let m = 1u8 << (i >> 4);
            if self.pos[i & 15] & m != 0 {
                acc[i] += s;
            } else if self.neg[i & 15] & m != 0 {
                acc[i] -= s;
            }
        }
    }

    pub fn count_zeros(&self) -> usize {
        if self.scale == 0 {
            return 128;
        }
        let nz: u32 = (0..16)
            .map(|j| (self.pos[j] | self.neg[j]).count_ones())
            .sum();
        128 - nz as usize
    }
}

/// Fair column-major pre-averaged i16 baseline (`[n_features][n_active_classes]`)
/// for apples-to-apples memory and latency comparisons against packed ternary columns.
#[derive(Clone)]
pub struct ColMajorI16Matrix {
    pub n_features: usize,
    pub active_classes: Vec<usize>,
    pub cols: Vec<i16>, // [n_features * active_classes.len()]
}

impl ColMajorI16Matrix {
    pub fn from_averaged_perceptron(
        weights: &[i16],
        cached: &[i64],
        step_counter: u64,
        n_features: usize,
        active_classes: &[usize],
    ) -> Self {
        assert!(
            active_classes.len() <= 256 && active_classes.iter().all(|&c| c < 256),
            "ColMajorI16Matrix: active_classes must be <=256 ids in 0..256"
        );
        let nc = active_classes.len();
        let sc = step_counter.max(1) as i64;
        let mut cols = vec![0i16; n_features * nc];
        for feat in 0..n_features {
            let base = feat * nc;
            for (ci, &c) in active_classes.iter().enumerate() {
                let idx = c * n_features + feat;
                let avg = (sc * weights[idx] as i64 - cached[idx]) / sc;
                cols[base + ci] = avg.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
            }
        }
        ColMajorI16Matrix {
            n_features,
            active_classes: active_classes.to_vec(),
            cols,
        }
    }

    /// Dispatches to NEON on aarch64 (bit-exact with `score_sparse_scalar`).
    #[inline]
    pub fn score_sparse_into(&self, set_bits: &[usize], scores: &mut [i32; 256]) {
        #[cfg(target_arch = "aarch64")]
        {
            let nc = self.active_classes.len();
            let mut acc = [0i32; 256];
            neon::colmajor_accumulate(&self.cols, nc, set_bits, &mut acc);
            *scores = [0; 256];
            for (ci, &c) in self.active_classes.iter().enumerate() {
                scores[c] = acc[ci];
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        self.score_sparse_scalar(set_bits, scores);
    }

    #[inline]
    pub fn score_sparse_scalar(&self, set_bits: &[usize], scores: &mut [i32; 256]) {
        for s in scores.iter_mut() {
            *s = 0;
        }
        let nc = self.active_classes.len();
        let mut acc = [0i32; 256];
        for &bit in set_bits {
            let row = &self.cols[bit * nc..(bit + 1) * nc];
            for ci in 0..nc {
                acc[ci] = acc[ci].wrapping_add(row[ci] as i32);
            }
        }
        for (ci, &c) in self.active_classes.iter().enumerate() {
            scores[c] = acc[ci];
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.cols.len() * 2
    }

    pub fn allocated_bytes(&self) -> usize {
        self.cols.capacity() * 2 + self.active_classes.capacity() * std::mem::size_of::<usize>()
    }
}

/// Physically packed per-feature block storage (no padding blocks for single-block modes).
#[derive(Clone)]
pub enum BlockStorage {
    Single(Vec<TernaryG128Block>),        // 28 B/feature (Compact128)
    Dual(Vec<[TernaryG128Block; 2]>), // 56 B/feature (None, Block128, RandFull256, CompactResidual128)
    Bits(Vec<TernaryBitsBlock>),      // 34 B/feature (Compact2Bit128)
    BitsDual(Vec<[TernaryBitsBlock; 2]>), // 68 B/feature (Compact2BitRes128)
}

impl BlockStorage {
    pub fn zeros(mode: HadamardMode, n: usize) -> Self {
        match mode {
            HadamardMode::Compact128 => BlockStorage::Single(vec![TernaryG128Block::ZERO; n]),
            HadamardMode::Compact2Bit128 => BlockStorage::Bits(vec![TernaryBitsBlock::ZERO; n]),
            HadamardMode::Compact2BitRes128 => {
                BlockStorage::BitsDual(vec![[TernaryBitsBlock::ZERO; 2]; n])
            }
            _ => BlockStorage::Dual(vec![[TernaryG128Block::ZERO; 2]; n]),
        }
    }

    /// Store a quantized column (`pair[1]` is ignored by single-block layouts).
    #[inline]
    pub fn set(&mut self, feat: usize, pair: [TernaryG128Block; 2]) {
        match self {
            BlockStorage::Single(v) => v[feat] = pair[0],
            BlockStorage::Dual(v) => v[feat] = pair,
            BlockStorage::Bits(v) => v[feat] = TernaryBitsBlock::from_base3(&pair[0]),
            BlockStorage::BitsDual(v) => {
                v[feat] = [
                    TernaryBitsBlock::from_base3(&pair[0]),
                    TernaryBitsBlock::from_base3(&pair[1]),
                ]
            }
        }
    }

    fn elem_bytes(&self) -> usize {
        match self {
            BlockStorage::Single(_) => std::mem::size_of::<TernaryG128Block>(),
            BlockStorage::Dual(_) => std::mem::size_of::<[TernaryG128Block; 2]>(),
            BlockStorage::Bits(_) => std::mem::size_of::<TernaryBitsBlock>(),
            BlockStorage::BitsDual(_) => std::mem::size_of::<[TernaryBitsBlock; 2]>(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            BlockStorage::Single(v) => v.len(),
            BlockStorage::Dual(v) => v.len(),
            BlockStorage::Bits(v) => v.len(),
            BlockStorage::BitsDual(v) => v.len(),
        }
    }

    fn capacity(&self) -> usize {
        match self {
            BlockStorage::Single(v) => v.capacity(),
            BlockStorage::Dual(v) => v.capacity(),
            BlockStorage::Bits(v) => v.capacity(),
            BlockStorage::BitsDual(v) => v.capacity(),
        }
    }
}

/// Column-major Ternary g128 matrix with full support for:
///   - `None` / `Block128` / `RandFull256` (2 blocks = 56 B/feature over 256 classes)
///   - `Compact128` (1 block = 28 B/feature over compact <=128 active classes)
///   - `CompactResidual128` (2 residual blocks = 56 B/feature over compact <=128 active classes)
///   - `Compact2Bit128` / `Compact2BitRes128` (same codebooks, 2-bitplane 34 / 68 B/feature)
///   - Lazy single-column requantization (for pure-integer QAT in the loop)
#[derive(Clone)]
pub struct TernaryG128ColumnMatrix {
    pub n_features: usize,
    pub mode: HadamardMode,
    pub blocks: BlockStorage, // [n_features] physically packed per mode
    pub compact_classes: Vec<usize>, // <=128 active class ids for Compact* modes
    pub scale_clamped_blocks: usize, // diagnostic counter for i16 scale saturation
}

/// Max active features for which i32 transform-domain accumulation is exact:
/// |out| <= 128 (WHT gain) * k * n_blocks * 32768 < 2^31.
pub const MAX_K_I32_SINGLE: usize = 511;
pub const MAX_K_I32_RESIDUAL: usize = 255;

impl TernaryG128ColumnMatrix {
    #[inline]
    fn compact_rwht(full: &[i32; 256], compact_classes: &[usize]) -> [i32; 128] {
        let mut h0 = [0i32; 128];
        for (slot, &c) in compact_classes.iter().enumerate() {
            let v = full[c];
            h0[slot] = if RAND_SIGNS_256[slot] < 0 { -v } else { v };
        }
        wht_inplace_i32(&mut h0);
        for v in h0.iter_mut() {
            *v = if *v >= 0 {
                (*v + 8) >> 4
            } else {
                -((-*v + 8) >> 4)
            };
        }
        h0
    }

    #[inline]
    fn quantize_column_vals(
        full: &[i32; 256],
        mode: HadamardMode,
        compact_classes: &[usize],
    ) -> ([TernaryG128Block; 2], usize) {
        let mut clamped = 0usize;
        match mode {
            HadamardMode::None => {
                let mut h0 = [0i32; 128];
                let mut h1 = [0i32; 128];
                h0.copy_from_slice(&full[0..128]);
                h1.copy_from_slice(&full[128..256]);
                let (b0, c0) = TernaryG128Block::quantize_from_i32_checked(&h0);
                let (b1, c1) = TernaryG128Block::quantize_from_i32_checked(&h1);
                if c0 {
                    clamped += 1;
                }
                if c1 {
                    clamped += 1;
                }
                ([b0, b1], clamped)
            }
            HadamardMode::Block128 => {
                let mut h0 = [0i32; 128];
                let mut h1 = [0i32; 128];
                h0.copy_from_slice(&full[0..128]);
                h1.copy_from_slice(&full[128..256]);
                wht_inplace_i32(&mut h0);
                wht_inplace_i32(&mut h1);
                for v in h0.iter_mut() {
                    *v = if *v >= 0 {
                        (*v + 8) >> 4
                    } else {
                        -((-*v + 8) >> 4)
                    };
                }
                for v in h1.iter_mut() {
                    *v = if *v >= 0 {
                        (*v + 8) >> 4
                    } else {
                        -((-*v + 8) >> 4)
                    };
                }
                let (b0, c0) = TernaryG128Block::quantize_from_i32_checked(&h0);
                let (b1, c1) = TernaryG128Block::quantize_from_i32_checked(&h1);
                if c0 {
                    clamped += 1;
                }
                if c1 {
                    clamped += 1;
                }
                ([b0, b1], clamped)
            }
            HadamardMode::RandFull256 => {
                let mut work = *full;
                for c in 0..256 {
                    if RAND_SIGNS_256[c] < 0 {
                        work[c] = -work[c];
                    }
                }
                wht_inplace_i32(&mut work);
                for v in work.iter_mut() {
                    *v = if *v >= 0 {
                        (*v + 8) >> 4
                    } else {
                        -((-*v + 8) >> 4)
                    };
                }
                let mut h0 = [0i32; 128];
                let mut h1 = [0i32; 128];
                h0.copy_from_slice(&work[0..128]);
                h1.copy_from_slice(&work[128..256]);
                let (b0, c0) = TernaryG128Block::quantize_from_i32_checked(&h0);
                let (b1, c1) = TernaryG128Block::quantize_from_i32_checked(&h1);
                if c0 {
                    clamped += 1;
                }
                if c1 {
                    clamped += 1;
                }
                ([b0, b1], clamped)
            }
            HadamardMode::Compact128 | HadamardMode::Compact2Bit128 => {
                let h0 = Self::compact_rwht(full, compact_classes);
                let (b0, c0) = TernaryG128Block::quantize_from_i32_checked(&h0);
                if c0 {
                    clamped += 1;
                }
                ([b0, TernaryG128Block::ZERO], clamped)
            }
            HadamardMode::CompactResidual128 | HadamardMode::Compact2BitRes128 => {
                // Matched 56 B/feature control against RandFull256:
                // Two-pass residual ternary on ONE compact 128-wide Randomized WHT_128 block!
                let h0 = Self::compact_rwht(full, compact_classes);
                let (b0, c0) = TernaryG128Block::quantize_from_i32_checked(&h0);
                let mut recon0 = [0i32; 128];
                b0.reconstruct_i32(&mut recon0);
                let mut resid = [0i32; 128];
                for i in 0..128 {
                    resid[i] = h0[i] - recon0[i];
                }
                let (b1, c1) = TernaryG128Block::quantize_from_i32_checked(&resid);
                if c0 {
                    clamped += 1;
                }
                if c1 {
                    clamped += 1;
                }
                ([b0, b1], clamped)
            }
        }
    }

    /// Shared constructor: `col(feat, &mut full) -> any_nonzero` fills the 256-class column.
    fn build(
        n_features: usize,
        mode: HadamardMode,
        compact_classes: &[usize],
        mut col: impl FnMut(usize, &mut [i32; 256]) -> bool,
    ) -> Self {
        if mode.is_compact() {
            assert!(
                compact_classes.len() <= 128,
                "{:?}: compact_classes.len()={} exceeds 128 WHT slots",
                mode,
                compact_classes.len()
            );
        }
        assert!(
            compact_classes.iter().all(|&c| c < 256),
            "compact_classes contains a class id >= 256"
        );
        let mut blocks = BlockStorage::zeros(mode, n_features);
        let mut total_clamped = 0usize;
        let mut full = [0i32; 256];
        for feat in 0..n_features {
            if !col(feat, &mut full) {
                continue; // storage is pre-zeroed
            }
            let (pair, cl) = Self::quantize_column_vals(&full, mode, compact_classes);
            total_clamped += cl;
            blocks.set(feat, pair);
        }
        TernaryG128ColumnMatrix {
            n_features,
            mode,
            blocks,
            compact_classes: compact_classes.to_vec(),
            scale_clamped_blocks: total_clamped,
        }
    }

    pub fn from_averaged_perceptron_mode(
        weights: &[i16],
        cached: &[i64],
        step_counter: u64,
        n_features: usize,
        mode: HadamardMode,
    ) -> Self {
        // Default compact classes: 0..128 (standard 7-bit ASCII)
        let default_compact: Vec<usize> = (0..128).collect();
        Self::from_averaged_perceptron_compact(
            weights,
            cached,
            step_counter,
            n_features,
            mode,
            &default_compact,
        )
    }

    pub fn from_averaged_perceptron_compact(
        weights: &[i16],
        cached: &[i64],
        step_counter: u64,
        n_features: usize,
        mode: HadamardMode,
        compact_classes: &[usize],
    ) -> Self {
        let sc = step_counter.max(1) as i64;
        Self::build(n_features, mode, compact_classes, |feat, full| {
            let mut any_nonzero = false;
            for c in 0..256 {
                let idx = c * n_features + feat;
                let num = (sc * weights[idx] as i64 - cached[idx]) * 16;
                let v = (num / sc) as i32;
                full[c] = v;
                any_nonzero |= v != 0;
            }
            any_nonzero
        })
    }

    /// Initialize from current (non-averaged) i16 weights for QAT in the loop.
    pub fn from_current_weights(
        weights: &[i16],
        n_features: usize,
        mode: HadamardMode,
        compact_classes: &[usize],
    ) -> Self {
        Self::build(n_features, mode, compact_classes, |feat, full| {
            Self::current_column(weights, n_features, feat, full)
        })
    }

    #[inline]
    fn current_column(weights: &[i16], nf: usize, feat: usize, full: &mut [i32; 256]) -> bool {
        let mut any_nonzero = false;
        for c in 0..256 {
            let v = (weights[c * nf + feat] as i32) * 16;
            full[c] = v;
            any_nonzero |= v != 0;
        }
        any_nonzero
    }

    /// Requantize a single dirty feature column from current latent i16 weights (pure integer QAT).
    #[inline]
    pub fn requantize_column_from_current(&mut self, weights: &[i16], feat: usize) {
        let mut full = [0i32; 256];
        if !Self::current_column(weights, self.n_features, feat, &mut full) {
            self.blocks.set(feat, [TernaryG128Block::ZERO; 2]);
            return;
        }
        let (pair, cl) = Self::quantize_column_vals(&full, self.mode, &self.compact_classes);
        self.scale_clamped_blocks += cl;
        self.blocks.set(feat, pair);
    }

    pub fn from_averaged_perceptron(
        weights: &[i16],
        cached: &[i64],
        step_counter: u64,
        n_features: usize,
        hadamard: bool,
    ) -> Self {
        let mode = if hadamard {
            HadamardMode::RandFull256
        } else {
            HadamardMode::None
        };
        Self::from_averaged_perceptron_mode(weights, cached, step_counter, n_features, mode)
    }

    /// Compact modes dispatch to NEON i32 transform-domain kernels on aarch64 when
    /// `set_bits.len()` is within the exact-i32 bound; otherwise the i64 scalar reference.
    #[inline]
    pub fn score_sparse_into(&self, set_bits: &[usize], scores: &mut [i32; 256]) {
        #[cfg(target_arch = "aarch64")]
        {
            let acc = match &self.blocks {
                BlockStorage::Single(v) if set_bits.len() <= MAX_K_I32_SINGLE => {
                    Some(neon::accumulate_wht(set_bits, |b| {
                        std::array::from_ref(&v[b])
                    }))
                }
                BlockStorage::Bits(v) if set_bits.len() <= MAX_K_I32_SINGLE => {
                    Some(neon::accumulate_wht(set_bits, |b| {
                        std::array::from_ref(&v[b])
                    }))
                }
                BlockStorage::Dual(v)
                    if self.mode == HadamardMode::CompactResidual128
                        && set_bits.len() <= MAX_K_I32_RESIDUAL =>
                {
                    Some(neon::accumulate_wht(set_bits, |b| &v[b]))
                }
                BlockStorage::BitsDual(v) if set_bits.len() <= MAX_K_I32_RESIDUAL => {
                    Some(neon::accumulate_wht(set_bits, |b| &v[b]))
                }
                _ => None,
            };
            if let Some(acc) = acc {
                *scores = [0; 256];
                for (slot, &c) in self.compact_classes.iter().enumerate() {
                    let v = acc[slot] >> 7;
                    scores[c] = if RAND_SIGNS_256[slot] < 0 { -v } else { v };
                }
                return;
            }
        }
        self.score_sparse_scalar(set_bits, scores);
    }

    /// Bit-exact i64 scalar reference for every mode.
    pub fn score_sparse_scalar(&self, set_bits: &[usize], scores: &mut [i32; 256]) {
        let mut acc = [0i64; 256];
        match &self.blocks {
            BlockStorage::Single(v) => {
                for &bit in set_bits {
                    v[bit].accumulate_into(&mut acc[0..128]);
                }
            }
            BlockStorage::Bits(v) => {
                for &bit in set_bits {
                    v[bit].accumulate_into(&mut acc[0..128]);
                }
            }
            BlockStorage::BitsDual(v) => {
                for &bit in set_bits {
                    v[bit][0].accumulate_into(&mut acc[0..128]);
                    v[bit][1].accumulate_into(&mut acc[0..128]);
                }
            }
            BlockStorage::Dual(v) => {
                let (lo, hi) = acc.split_at_mut(128);
                for &bit in set_bits {
                    v[bit][0].accumulate_into(lo);
                    // Residual pair shares one compact block; other modes span 256 classes.
                    let second = if self.mode == HadamardMode::CompactResidual128 {
                        &mut *lo
                    } else {
                        &mut *hi
                    };
                    v[bit][1].accumulate_into(second);
                }
            }
        }
        match self.mode {
            HadamardMode::None => {
                for i in 0..256 {
                    scores[i] = (acc[i] >> 4) as i32;
                }
            }
            HadamardMode::Block128 => {
                wht_inplace_i64(&mut acc[0..128]);
                wht_inplace_i64(&mut acc[128..256]);
                for i in 0..256 {
                    scores[i] = (acc[i] >> 7) as i32;
                }
            }
            HadamardMode::RandFull256 => {
                wht_inplace_i64(&mut acc[0..256]);
                for i in 0..256 {
                    let v = (acc[i] >> 8) as i32;
                    scores[i] = if RAND_SIGNS_256[i] < 0 { -v } else { v };
                }
            }
            _ => {
                wht_inplace_i64(&mut acc[0..128]);
                *scores = [0; 256];
                for (slot, &c) in self.compact_classes.iter().enumerate() {
                    let v = (acc[slot] >> 7) as i32;
                    scores[c] = if RAND_SIGNS_256[slot] < 0 { -v } else { v };
                }
            }
        }
    }

    /// Packed weight bytes (physical per-feature block storage only).
    pub fn memory_bytes(&self) -> usize {
        self.blocks.len() * self.blocks.elem_bytes()
    }

    /// Exact heap bytes owned: block storage capacity + compact class list capacity.
    pub fn allocated_bytes(&self) -> usize {
        self.blocks.capacity() * self.blocks.elem_bytes()
            + self.compact_classes.capacity() * std::mem::size_of::<usize>()
    }

    pub fn sparsity(&self) -> f64 {
        let (zeros, total) = match &self.blocks {
            BlockStorage::Single(v) => (
                v.iter().map(|b| b.count_zeros()).sum::<usize>(),
                v.len() * 128,
            ),
            BlockStorage::Dual(v) => (
                v.iter()
                    .map(|p| p[0].count_zeros() + p[1].count_zeros())
                    .sum(),
                v.len() * 256,
            ),
            BlockStorage::Bits(v) => (v.iter().map(|b| b.count_zeros()).sum(), v.len() * 128),
            BlockStorage::BitsDual(v) => (
                v.iter()
                    .map(|p| p[0].count_zeros() + p[1].count_zeros())
                    .sum(),
                v.len() * 256,
            ),
        };
        zeros as f64 / total.max(1) as f64
    }
}

/// Base-3 LUT widened to 8 bytes/entry: low 5 bytes = trits as i8, so one u64 store
/// writes 5 trits (the 3 junk bytes are overwritten by the next group).
const fn build_trit_lut_u64() -> [u64; 256] {
    let mut lut = [0u64; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut v = 0u64;
        let mut k = 0usize;
        while k < 5 {
            v |= ((TRIT_UNPACK_LUT[b][k] as u8) as u64) << (8 * k);
            k += 1;
        }
        lut[b] = v;
        b += 1;
    }
    lut
}

static TRIT_LUT_U64: [u64; 256] = build_trit_lut_u64();

#[cfg(target_arch = "aarch64")]
pub mod neon {
    use super::*;
    use std::arch::aarch64::*;

    /// A ternary block that can emit 64 trits (half `h` in {0,1}) as 4 x int8x16 lanes in natural order.
    pub trait NeonTernary {
        fn scale(&self) -> i16;
        fn trits_half(&self, h: usize) -> [int8x16_t; 4];
    }

    impl NeonTernary for TernaryG128Block {
        #[inline(always)]
        fn scale(&self) -> i16 {
            self.scale
        }
        #[inline(always)]
        fn trits_half(&self, h: usize) -> [int8x16_t; 4] {
            // Elements 64h..64h+64 live in groups 12..=25 (h=1) or 0..=12 (h=0); g=12 straddles.
            let mut buf = [0u8; 136];
            let (g0, g1) = if h == 0 { (0, 13) } else { (12, 26) };
            for g in g0..g1 {
                let v = TRIT_LUT_U64[self.packed[g] as usize];
                // SAFETY: 5*g + 8 <= 133 < 136.
                unsafe { (buf.as_mut_ptr().add(5 * g) as *mut u64).write_unaligned(v.to_le()) };
            }
            let p = unsafe { buf.as_ptr().add(64 * h) as *const i8 };
            unsafe {
                [
                    vld1q_s8(p),
                    vld1q_s8(p.add(16)),
                    vld1q_s8(p.add(32)),
                    vld1q_s8(p.add(48)),
                ]
            }
        }
    }

    impl NeonTernary for TernaryBitsBlock {
        #[inline(always)]
        fn scale(&self) -> i16 {
            self.scale
        }
        #[inline(always)]
        fn trits_half(&self, h: usize) -> [int8x16_t; 4] {
            unsafe {
                let p = vld1q_u8(self.pos.as_ptr());
                let n = vld1q_u8(self.neg.as_ptr());
                let mut out = [vdupq_n_s8(0); 4];
                for r in 0..4 {
                    let sel = vdupq_n_u8(1 << (4 * h + r));
                    let pm = vtstq_u8(p, sel);
                    let nm = vtstq_u8(n, sel);
                    // masks are 0 / -1: (neg) - (pos) = +1 for pos, -1 for neg.
                    out[r] = vsubq_s8(vreinterpretq_s8_u8(nm), vreinterpretq_s8_u8(pm));
                }
                out
            }
        }
    }

    /// Issue one independent load per 64 B line of `x` up front so all column misses
    /// overlap (stable Rust has no aarch64 prefetch intrinsic).
    #[inline(always)]
    fn touch<T: ?Sized>(x: &T) {
        let n = std::mem::size_of_val(x);
        let p = x as *const T as *const u8;
        let mut o = 0;
        while o < n {
            // SAFETY: o < n = size of the referenced object.
            unsafe { std::ptr::read_volatile(p.add(o)) };
            o += 64;
        }
        if n > 0 {
            unsafe { std::ptr::read_volatile(p.add(n - 1)) };
        }
    }

    #[inline(always)]
    fn mla_half(acc: &mut [int32x4_t; 16], t: &[int8x16_t; 4], s: i16) {
        unsafe {
            for r in 0..4 {
                let lo = vmovl_s8(vget_low_s8(t[r]));
                let hi = vmovl_high_s8(t[r]);
                acc[4 * r] = vmlal_n_s16(acc[4 * r], vget_low_s16(lo), s);
                acc[4 * r + 1] = vmlal_high_n_s16(acc[4 * r + 1], lo, s);
                acc[4 * r + 2] = vmlal_n_s16(acc[4 * r + 2], vget_low_s16(hi), s);
                acc[4 * r + 3] = vmlal_high_n_s16(acc[4 * r + 3], hi, s);
            }
        }
    }

    /// Transform-domain i32 accumulation of all active columns (two 64-lane passes so the
    /// 16 accumulators stay in registers), then ONE NEON inverse WHT-128. Caller guarantees
    /// the exact-i32 bound on `set_bits.len()`.
    #[inline]
    pub fn accumulate_wht<'a, B: NeonTernary + 'a, const NB: usize>(
        set_bits: &[usize],
        col: impl Fn(usize) -> &'a [B; NB],
    ) -> [i32; 128] {
        for &bit in set_bits {
            touch(col(bit));
        }
        let mut v = [unsafe { vdupq_n_s32(0) }; 32];
        for h in 0..2 {
            let mut acc = [unsafe { vdupq_n_s32(0) }; 16];
            for &bit in set_bits {
                for b in col(bit) {
                    let s = b.scale();
                    if s != 0 {
                        mla_half(&mut acc, &b.trits_half(h), s);
                    }
                }
            }
            v[16 * h..16 * h + 16].copy_from_slice(&acc);
        }
        wht128(&mut v);
        let mut out = [0i32; 128];
        for j in 0..32 {
            unsafe { vst1q_s32(out.as_mut_ptr().add(4 * j), v[j]) };
        }
        out
    }

    /// In-place WHT-128 on 32 x int32x4 (wrapping, identical to `wht_inplace_i32`).
    #[inline]
    pub fn wht128(v: &mut [int32x4_t; 32]) {
        unsafe {
            for j in (0..32).step_by(2) {
                let (x, y) = (v[j], v[j + 1]);
                // h = 1: butterflies (0,1),(2,3)
                let e = vuzp1q_s32(x, y);
                let o = vuzp2q_s32(x, y);
                let (s, d) = (vaddq_s32(e, o), vsubq_s32(e, o));
                let (x, y) = (vzip1q_s32(s, d), vzip2q_s32(s, d));
                // h = 2: butterflies (0,2),(1,3)
                let (x, y) = (vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y));
                let e = vreinterpretq_s32_s64(vzip1q_s64(x, y));
                let o = vreinterpretq_s32_s64(vzip2q_s64(x, y));
                let (s, d) = (
                    vreinterpretq_s64_s32(vaddq_s32(e, o)),
                    vreinterpretq_s64_s32(vsubq_s32(e, o)),
                );
                v[j] = vreinterpretq_s32_s64(vzip1q_s64(s, d));
                v[j + 1] = vreinterpretq_s32_s64(vzip2q_s64(s, d));
            }
            // h = 4..64: whole-vector butterflies with vector stride hv
            let mut hv = 1;
            while hv < 32 {
                let mut base = 0;
                while base < 32 {
                    for i in base..base + hv {
                        let (a, b) = (v[i], v[i + hv]);
                        v[i] = vaddq_s32(a, b);
                        v[i + hv] = vsubq_s32(a, b);
                    }
                    base += 2 * hv;
                }
                hv *= 2;
            }
        }
    }

    /// NEON i16 -> i32 widening column accumulation (`vaddw_s16` / `vaddw_high_s16`),
    /// processed in 64-class chunks so 16 accumulators stay in registers.
    pub fn colmajor_accumulate(cols: &[i16], nc: usize, set_bits: &[usize], acc: &mut [i32; 256]) {
        for &bit in set_bits {
            touch(&cols[bit * nc..(bit + 1) * nc]);
        }
        let nv = nc / 8;
        let mut j0 = 0;
        while j0 < nv {
            match (nv - j0).min(8) {
                8 => chunk::<8>(cols, nc, j0, set_bits, acc),
                7 => chunk::<7>(cols, nc, j0, set_bits, acc),
                6 => chunk::<6>(cols, nc, j0, set_bits, acc),
                5 => chunk::<5>(cols, nc, j0, set_bits, acc),
                4 => chunk::<4>(cols, nc, j0, set_bits, acc),
                3 => chunk::<3>(cols, nc, j0, set_bits, acc),
                2 => chunk::<2>(cols, nc, j0, set_bits, acc),
                _ => chunk::<1>(cols, nc, j0, set_bits, acc),
            }
            j0 += 8;
        }
        for &bit in set_bits {
            let row = &cols[bit * nc..(bit + 1) * nc];
            for ci in nv * 8..nc {
                acc[ci] = acc[ci].wrapping_add(row[ci] as i32);
            }
        }
    }

    #[inline(always)]
    fn chunk<const NV: usize>(
        cols: &[i16],
        nc: usize,
        j0: usize,
        set_bits: &[usize],
        out: &mut [i32; 256],
    ) {
        unsafe {
            let mut a = [vdupq_n_s32(0); 16];
            for &bit in set_bits {
                let row = &cols[bit * nc + 8 * j0..bit * nc + 8 * (j0 + NV)];
                let p = row.as_ptr();
                for j in 0..NV {
                    let x = vld1q_s16(p.add(8 * j));
                    a[2 * j] = vaddw_s16(a[2 * j], vget_low_s16(x));
                    a[2 * j + 1] = vaddw_high_s16(a[2 * j + 1], x);
                }
            }
            for j in 0..2 * NV {
                vst1q_s32(out.as_mut_ptr().add(8 * j0 + 4 * j), a[j]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wht_self_inverse_128() {
        let mut x = [0i32; 128];
        for i in 0..128 {
            x[i] = ((i as i32 * 37) % 101) - 50;
        }
        let orig = x;
        wht_inplace_i32(&mut x);
        wht_inplace_i32(&mut x);
        for i in 0..128 {
            assert_eq!(x[i], orig[i] * 128);
        }
    }

    #[test]
    fn test_wht_orthogonality_dot_product() {
        let mut a = [0i32; 128];
        let mut b = [0i32; 128];
        for i in 0..128 {
            a[i] = (i as i32 % 17) - 8;
            b[i] = ((i as i32 * 7) % 19) - 9;
        }
        let dot_orig: i64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x as i64 * y as i64)
            .sum();
        wht_inplace_i32(&mut a);
        wht_inplace_i32(&mut b);
        let dot_wht: i64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x as i64 * y as i64)
            .sum();
        assert_eq!(dot_wht, dot_orig * 128);
    }

    #[test]
    fn test_trit_pack_unpack_all_243() {
        for b in 0..243usize {
            let t = TRIT_UNPACK_LUT[b];
            let repacked = (t[0] + 1) as usize
                + 3 * (t[1] + 1) as usize
                + 9 * (t[2] + 1) as usize
                + 27 * (t[3] + 1) as usize
                + 81 * (t[4] + 1) as usize;
            assert_eq!(repacked, b);
        }
    }

    #[test]
    fn test_compact_residual_128_beats_single_and_rand256_at_equal_56b() {
        let mut weights = vec![0i16; 256];
        weights[b'e' as usize] = 400;
        weights[b'a' as usize] = 95;
        weights[b'i' as usize] = 80;
        weights[b'o' as usize] = 75;
        weights[b'u' as usize] = 45;
        weights[b' ' as usize] = -60;
        let cached = vec![0i64; 256];
        let seen: Vec<usize> = (32..127).collect();

        let q_c1 = TernaryG128ColumnMatrix::from_averaged_perceptron_compact(
            &weights,
            &cached,
            1,
            1,
            HadamardMode::Compact128,
            &seen,
        );
        let q_r256 = TernaryG128ColumnMatrix::from_averaged_perceptron_compact(
            &weights,
            &cached,
            1,
            1,
            HadamardMode::RandFull256,
            &seen,
        );
        let q_res = TernaryG128ColumnMatrix::from_averaged_perceptron_compact(
            &weights,
            &cached,
            1,
            1,
            HadamardMode::CompactResidual128,
            &seen,
        );
        assert_eq!(q_c1.memory_bytes(), 28);
        assert_eq!(q_r256.memory_bytes(), 56);
        assert_eq!(q_res.memory_bytes(), 56);

        let mut s_c1 = [0i32; 256];
        let mut s_r256 = [0i32; 256];
        let mut s_res = [0i32; 256];
        q_c1.score_sparse_into(&[0], &mut s_c1);
        q_r256.score_sparse_into(&[0], &mut s_r256);
        q_res.score_sparse_into(&[0], &mut s_res);

        let sse_seen = |s: &[i32; 256]| -> i128 {
            seen.iter()
                .map(|&c| (weights[c] as i128 - s[c] as i128).pow(2))
                .sum()
        };
        assert!(sse_seen(&s_res) < sse_seen(&s_c1));
        assert!(sse_seen(&s_res) <= sse_seen(&s_r256));
    }

    // ---- packed storage + NEON parity tests ----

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

    const COMPACT_MODES: [HadamardMode; 4] = [
        HadamardMode::Compact128,
        HadamardMode::CompactResidual128,
        HadamardMode::Compact2Bit128,
        HadamardMode::Compact2BitRes128,
    ];

    fn random_weights(rng: &mut Sm, nf: usize) -> Vec<i16> {
        (0..256 * nf)
            .map(|_| match rng.below(8) {
                0 => 0,
                1 => i16::MAX,
                2 => i16::MIN + 1,
                _ => (rng.below(255) as i16) - 127,
            })
            .collect()
    }

    fn random_trits(rng: &mut Sm) -> [i8; 128] {
        let mut t = [0i8; 128];
        for v in t.iter_mut() {
            *v = rng.below(3) as i8 - 1;
        }
        t
    }

    fn assert_parity(q: &TernaryG128ColumnMatrix, set: &[usize], ctx: &str) {
        let mut a = [0i32; 256];
        let mut b = [0i32; 256];
        q.score_sparse_into(set, &mut a);
        q.score_sparse_scalar(set, &mut b);
        assert_eq!(a[..], b[..], "{} mode={:?} k={}", ctx, q.mode, set.len());
    }

    #[test]
    fn test_physical_sizes() {
        use std::mem::size_of;
        assert_eq!(size_of::<TernaryG128Block>(), 28);
        assert_eq!(size_of::<[TernaryG128Block; 2]>(), 56);
        assert_eq!(size_of::<TernaryBitsBlock>(), 34);
        assert_eq!(size_of::<[TernaryBitsBlock; 2]>(), 68);
        let nf = 1000;
        let w = vec![1i16; 256 * nf];
        let classes: Vec<usize> = (0..65).collect();
        for (mode, per) in [
            (HadamardMode::Compact128, 28),
            (HadamardMode::CompactResidual128, 56),
            (HadamardMode::Compact2Bit128, 34),
            (HadamardMode::Compact2BitRes128, 68),
            (HadamardMode::RandFull256, 56),
            (HadamardMode::None, 56),
        ] {
            let q = TernaryG128ColumnMatrix::from_current_weights(&w, nf, mode, &classes);
            assert_eq!(q.memory_bytes(), nf * per, "{:?}", mode);
            assert_eq!(
                q.allocated_bytes(),
                nf * per + 65 * size_of::<usize>(),
                "{:?}",
                mode
            );
        }
        let ci =
            ColMajorI16Matrix::from_averaged_perceptron(&w, &vec![0i64; 256 * nf], 1, nf, &classes);
        assert_eq!(ci.memory_bytes(), nf * 65 * 2);
        assert_eq!(ci.allocated_bytes(), nf * 65 * 2 + 65 * size_of::<usize>());
    }

    #[test]
    #[should_panic(expected = "exceeds 128")]
    fn test_compact_rejects_more_than_128_classes() {
        let classes: Vec<usize> = (0..129).collect();
        TernaryG128ColumnMatrix::from_current_weights(
            &vec![1i16; 256],
            1,
            HadamardMode::Compact2Bit128,
            &classes,
        );
    }

    #[test]
    fn test_2bit_matches_base3_exactly() {
        let mut rng = Sm(7);
        let nf = 256;
        let w = random_weights(&mut rng, nf);
        let classes: Vec<usize> = (0..128).map(|i| (i * 2 + 1) % 256).collect();
        for (m3, m2) in [
            (HadamardMode::Compact128, HadamardMode::Compact2Bit128),
            (
                HadamardMode::CompactResidual128,
                HadamardMode::Compact2BitRes128,
            ),
        ] {
            let a = TernaryG128ColumnMatrix::from_current_weights(&w, nf, m3, &classes);
            let b = TernaryG128ColumnMatrix::from_current_weights(&w, nf, m2, &classes);
            assert_eq!(a.sparsity(), b.sparsity());
            for _ in 0..500 {
                let k = 1 + rng.below(128);
                let set: Vec<usize> = (0..k).map(|_| rng.below(nf)).collect();
                let (mut sa, mut sb) = ([0i32; 256], [0i32; 256]);
                a.score_sparse_into(&set, &mut sa);
                b.score_sparse_into(&set, &mut sb);
                assert_eq!(sa[..], sb[..]);
            }
        }
    }

    #[test]
    fn test_neon_scalar_parity_randomized_10k() {
        let mut rng = Sm(42);
        let nf = 512;
        let w = random_weights(&mut rng, nf);
        let mut n_checked = 0usize;
        for &mode in &COMPACT_MODES {
            for n_classes in [1usize, 65, 127, 128] {
                let mut classes: Vec<usize> = (0..256).collect();
                for i in (1..256).rev() {
                    classes.swap(i, rng.below(i + 1));
                }
                classes.truncate(n_classes);
                let q = TernaryG128ColumnMatrix::from_current_weights(&w, nf, mode, &classes);
                for _ in 0..2600 {
                    let k = 1 + rng.below(128);
                    let set: Vec<usize> = (0..k).map(|_| rng.below(nf)).collect();
                    assert_parity(&q, &set, "random");
                    n_checked += 1;
                }
            }
        }
        assert!(n_checked >= 10_000 * 4);
    }

    /// Hand-built blocks: extreme scales (i16::MAX / i16::MIN / negative), all-zero blocks,
    /// last 3 trits of byte 25 only, at the exact-i32 k bound (511 / 255).
    #[test]
    fn test_neon_scalar_parity_extremes() {
        let mut rng = Sm(99);
        let nf = 64;
        let classes: Vec<usize> = (0..128).collect();
        let scales = [i16::MAX, i16::MIN, -1, 1, 0, -12345];
        let mut patterns: Vec<[i8; 128]> = vec![[1; 128], [-1; 128], [0; 128]];
        let mut tail = [0i8; 128];
        tail[125] = 1;
        tail[126] = -1;
        tail[127] = 1;
        patterns.push(tail);
        for _ in 0..4 {
            patterns.push(random_trits(&mut rng));
        }
        for &mode in &COMPACT_MODES {
            let mut q = TernaryG128ColumnMatrix::from_current_weights(
                &vec![0i16; 256 * nf],
                nf,
                mode,
                &classes,
            );
            // All-zero matrix scores zero on both paths.
            let mut s = [1i32; 256];
            q.score_sparse_into(&[0, 1, 2], &mut s);
            assert!(s.iter().all(|&v| v == 0));
            for f in 0..nf {
                let mk = |rng: &mut Sm| {
                    let sc = scales[rng.below(scales.len())];
                    let t = patterns[rng.below(patterns.len())];
                    TernaryG128Block::pack(sc, &t)
                };
                let pair = [mk(&mut rng), mk(&mut rng)];
                q.blocks.set(f, pair);
            }
            let kmax = match mode {
                HadamardMode::Compact128 | HadamardMode::Compact2Bit128 => MAX_K_I32_SINGLE,
                _ => MAX_K_I32_RESIDUAL,
            };
            // Worst case: same all-(+1) i16::MIN column repeated kmax times.
            let worst = TernaryG128Block::pack(i16::MIN, &[1; 128]);
            let mut qw = q.clone();
            qw.blocks.set(0, [worst, worst]);
            assert_parity(&qw, &vec![0usize; kmax], "worst-case bound");
            assert_parity(&qw, &vec![0usize; kmax + 1], "over bound -> scalar");
            for _ in 0..2000 {
                let k = 1 + rng.below(kmax);
                let set: Vec<usize> = (0..k).map(|_| rng.below(nf)).collect();
                assert_parity(&q, &set, "extremes");
            }
        }
    }

    #[test]
    fn test_tail_trits_byte25() {
        let mut t = [0i8; 128];
        t[125] = 1;
        t[126] = -1;
        t[127] = 1;
        let b3 = TernaryG128Block::pack(1000, &t);
        assert_eq!(b3.unpack_trits(), t);
        let bits = TernaryBitsBlock::from_base3(&b3);
        let (mut a, mut b) = ([0i64; 128], [0i64; 128]);
        b3.accumulate_into(&mut a);
        bits.accumulate_into(&mut b);
        assert_eq!(a, b);
        assert_eq!(&a[124..], &[0, 1000, -1000, 1000]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_neon_wht128_matches_scalar() {
        use std::arch::aarch64::*;
        let mut rng = Sm(5);
        for _ in 0..1000 {
            let mut x = [0i32; 128];
            for v in x.iter_mut() {
                *v = (rng.next() as i32) >> 8;
            }
            let mut v = [unsafe { vdupq_n_s32(0) }; 32];
            for j in 0..32 {
                v[j] = unsafe { vld1q_s32(x.as_ptr().add(4 * j)) };
            }
            neon::wht128(&mut v);
            let mut got = [0i32; 128];
            for j in 0..32 {
                unsafe { vst1q_s32(got.as_mut_ptr().add(4 * j), v[j]) };
            }
            wht_inplace_i32(&mut x);
            assert_eq!(got, x);
        }
    }

    #[test]
    fn test_colmajor_neon_scalar_parity() {
        let mut rng = Sm(11);
        let nf = 300;
        for nc in [1usize, 7, 8, 9, 63, 64, 65, 128, 200, 256] {
            let mut classes: Vec<usize> = (0..256).collect();
            for i in (1..256).rev() {
                classes.swap(i, rng.below(i + 1));
            }
            classes.truncate(nc);
            let cols: Vec<i16> = (0..nf * nc)
                .map(|_| match rng.below(6) {
                    0 => i16::MAX,
                    1 => i16::MIN,
                    _ => rng.next() as i16,
                })
                .collect();
            let m = ColMajorI16Matrix {
                n_features: nf,
                active_classes: classes,
                cols,
            };
            for _ in 0..1000 {
                let k = 1 + rng.below(256);
                let set: Vec<usize> = (0..k).map(|_| rng.below(nf)).collect();
                let (mut a, mut b) = ([0i32; 256], [0i32; 256]);
                m.score_sparse_into(&set, &mut a);
                m.score_sparse_scalar(&set, &mut b);
                assert_eq!(a[..], b[..], "nc={} k={}", nc, k);
            }
        }
    }
}
