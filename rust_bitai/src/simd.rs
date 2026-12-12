#![allow(dead_code)]
/// SIMD-accelerated kernels for binary LM training.
///
/// On aarch64 (Apple Silicon / ARM64): uses NEON intrinsics for 8-16x speedup.
/// On other platforms: scalar fallback (still correct, just slower).

// ═══════════════════════════════════════════════════════════════════
// dot_i8_i16: dot product of i8 activations with i16 weights → i32
// This is the hottest path in ELM scoring (256 classes × 1024 dim).
// ═══════════════════════════════════════════════════════════════════

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn dot_i8_i16(hidden: &[i8], weights: &[i16]) -> i32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(hidden.len(), weights.len());
    let n = hidden.len();
    let chunks = n / 32; // 32 elements per iteration (4-way unroll of 8)
    let remainder = n - chunks * 32;

    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);

        let h_ptr = hidden.as_ptr();
        let w_ptr = weights.as_ptr();

        for i in 0..chunks {
            let base = i * 32;

            // Load 8 x i8 → widen to 8 x i16, then multiply-accumulate with weights → i32
            // Lane 0..7
            let h8_0 = vld1_s8(h_ptr.add(base));
            let h16_0 = vmovl_s8(h8_0); // 8 x i16
            let w16_0 = vld1q_s16(w_ptr.add(base));
            // Multiply i16*i16 → widen to i32 and accumulate
            let prod_lo = vmull_s16(vget_low_s16(h16_0), vget_low_s16(w16_0));
            let prod_hi = vmull_s16(vget_high_s16(h16_0), vget_high_s16(w16_0));
            acc0 = vaddq_s32(acc0, prod_lo);
            acc0 = vaddq_s32(acc0, prod_hi);

            // Lane 8..15
            let h8_1 = vld1_s8(h_ptr.add(base + 8));
            let h16_1 = vmovl_s8(h8_1);
            let w16_1 = vld1q_s16(w_ptr.add(base + 8));
            let prod_lo = vmull_s16(vget_low_s16(h16_1), vget_low_s16(w16_1));
            let prod_hi = vmull_s16(vget_high_s16(h16_1), vget_high_s16(w16_1));
            acc1 = vaddq_s32(acc1, prod_lo);
            acc1 = vaddq_s32(acc1, prod_hi);

            // Lane 16..23
            let h8_2 = vld1_s8(h_ptr.add(base + 16));
            let h16_2 = vmovl_s8(h8_2);
            let w16_2 = vld1q_s16(w_ptr.add(base + 16));
            let prod_lo = vmull_s16(vget_low_s16(h16_2), vget_low_s16(w16_2));
            let prod_hi = vmull_s16(vget_high_s16(h16_2), vget_high_s16(w16_2));
            acc2 = vaddq_s32(acc2, prod_lo);
            acc2 = vaddq_s32(acc2, prod_hi);

            // Lane 24..31
            let h8_3 = vld1_s8(h_ptr.add(base + 24));
            let h16_3 = vmovl_s8(h8_3);
            let w16_3 = vld1q_s16(w_ptr.add(base + 24));
            let prod_lo = vmull_s16(vget_low_s16(h16_3), vget_low_s16(w16_3));
            let prod_hi = vmull_s16(vget_high_s16(h16_3), vget_high_s16(w16_3));
            acc3 = vaddq_s32(acc3, prod_lo);
            acc3 = vaddq_s32(acc3, prod_hi);
        }

        // Reduce 4 accumulators
        acc0 = vaddq_s32(acc0, acc1);
        acc2 = vaddq_s32(acc2, acc3);
        acc0 = vaddq_s32(acc0, acc2);
        let mut sum = vaddvq_s32(acc0);

        // Handle remainder with scalar
        let start = chunks * 32;
        for i in 0..remainder {
            sum += hidden[start + i] as i32 * weights[start + i] as i32;
        }
        sum
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn dot_i8_i16(hidden: &[i8], weights: &[i16]) -> i32 {
    debug_assert_eq!(hidden.len(), weights.len());
    let mut sum = 0i32;
    for i in 0..hidden.len() {
        sum += hidden[i] as i32 * weights[i] as i32;
    }
    sum
}

// ═══════════════════════════════════════════════════════════════════
// dot_i8_i8: dot product of i8 activations with i8 weights → i32
// For Phase 7a: int8 quantized inference weights × i8 hidden activations.
// ═══════════════════════════════════════════════════════════════════

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 32; // 32 elements per iteration (4-way unroll of 8)
    let remainder = n - chunks * 32;

    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);

        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        for i in 0..chunks {
            let base = i * 32;

            // Lane 0..7: load 8 x i8 from both, widen to i16, multiply → i32
            let a8_0 = vld1_s8(a_ptr.add(base));
            let a16_0 = vmovl_s8(a8_0);
            let b8_0 = vld1_s8(b_ptr.add(base));
            let b16_0 = vmovl_s8(b8_0);
            let prod_lo = vmull_s16(vget_low_s16(a16_0), vget_low_s16(b16_0));
            let prod_hi = vmull_s16(vget_high_s16(a16_0), vget_high_s16(b16_0));
            acc0 = vaddq_s32(acc0, prod_lo);
            acc0 = vaddq_s32(acc0, prod_hi);

            // Lane 8..15
            let a8_1 = vld1_s8(a_ptr.add(base + 8));
            let a16_1 = vmovl_s8(a8_1);
            let b8_1 = vld1_s8(b_ptr.add(base + 8));
            let b16_1 = vmovl_s8(b8_1);
            let prod_lo = vmull_s16(vget_low_s16(a16_1), vget_low_s16(b16_1));
            let prod_hi = vmull_s16(vget_high_s16(a16_1), vget_high_s16(b16_1));
            acc1 = vaddq_s32(acc1, prod_lo);
            acc1 = vaddq_s32(acc1, prod_hi);

            // Lane 16..23
            let a8_2 = vld1_s8(a_ptr.add(base + 16));
            let a16_2 = vmovl_s8(a8_2);
            let b8_2 = vld1_s8(b_ptr.add(base + 16));
            let b16_2 = vmovl_s8(b8_2);
            let prod_lo = vmull_s16(vget_low_s16(a16_2), vget_low_s16(b16_2));
            let prod_hi = vmull_s16(vget_high_s16(a16_2), vget_high_s16(b16_2));
            acc2 = vaddq_s32(acc2, prod_lo);
            acc2 = vaddq_s32(acc2, prod_hi);

            // Lane 24..31
            let a8_3 = vld1_s8(a_ptr.add(base + 24));
            let a16_3 = vmovl_s8(a8_3);
            let b8_3 = vld1_s8(b_ptr.add(base + 24));
            let b16_3 = vmovl_s8(b8_3);
            let prod_lo = vmull_s16(vget_low_s16(a16_3), vget_low_s16(b16_3));
            let prod_hi = vmull_s16(vget_high_s16(a16_3), vget_high_s16(b16_3));
            acc3 = vaddq_s32(acc3, prod_lo);
            acc3 = vaddq_s32(acc3, prod_hi);
        }

        // Reduce 4 accumulators
        acc0 = vaddq_s32(acc0, acc1);
        acc2 = vaddq_s32(acc2, acc3);
        acc0 = vaddq_s32(acc0, acc2);
        let mut sum = vaddvq_s32(acc0);

        // Handle remainder with scalar
        let start = chunks * 32;
        for i in 0..remainder {
            sum += a[start + i] as i32 * b[start + i] as i32;
        }
        sum
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0i32;
    for i in 0..a.len() {
        sum += a[i] as i32 * b[i] as i32;
    }
    sum
}

// ═══════════════════════════════════════════════════════════════════
// Weight update with configurable clipping range [-clip, clip]
// Default clip=127 (int16 training), clip=63 for int8 training
// ═══════════════════════════════════════════════════════════════════

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn update_weights_add_clip(weights: &mut [i16], hidden: &[i8], clip: i16) {
    use std::arch::aarch64::*;
    debug_assert_eq!(weights.len(), hidden.len());
    let n = weights.len();
    let chunks = n / 8;
    let remainder = n - chunks * 8;
    let clip32 = clip as i32;

    unsafe {
        let min_val = vdupq_n_s16(-clip);
        let max_val = vdupq_n_s16(clip);
        let w_ptr = weights.as_mut_ptr();
        let h_ptr = hidden.as_ptr();

        for i in 0..chunks {
            let base = i * 8;
            let w = vld1q_s16(w_ptr.add(base));
            let h8 = vld1_s8(h_ptr.add(base));
            let h16 = vmovl_s8(h8);
            let sum = vaddq_s16(w, h16);
            let clamped = vmaxq_s16(vminq_s16(sum, max_val), min_val);
            vst1q_s16(w_ptr.add(base), clamped);
        }

        let start = chunks * 8;
        for i in 0..remainder {
            let idx = start + i;
            let v = (weights[idx] as i32 + hidden[idx] as i32).max(-clip32).min(clip32);
            weights[idx] = v as i16;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn update_weights_add_clip(weights: &mut [i16], hidden: &[i8], clip: i16) {
    debug_assert_eq!(weights.len(), hidden.len());
    let clip32 = clip as i32;
    for i in 0..weights.len() {
        let v = (weights[i] as i32 + hidden[i] as i32).max(-clip32).min(clip32);
        weights[i] = v as i16;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn update_weights_sub_clip(weights: &mut [i16], hidden: &[i8], clip: i16) {
    use std::arch::aarch64::*;
    debug_assert_eq!(weights.len(), hidden.len());
    let n = weights.len();
    let chunks = n / 8;
    let remainder = n - chunks * 8;
    let clip32 = clip as i32;

    unsafe {
        let min_val = vdupq_n_s16(-clip);
        let max_val = vdupq_n_s16(clip);
        let w_ptr = weights.as_mut_ptr();
        let h_ptr = hidden.as_ptr();

        for i in 0..chunks {
            let base = i * 8;
            let w = vld1q_s16(w_ptr.add(base));
            let h8 = vld1_s8(h_ptr.add(base));
            let h16 = vmovl_s8(h8);
            let diff = vsubq_s16(w, h16);
            let clamped = vmaxq_s16(vminq_s16(diff, max_val), min_val);
            vst1q_s16(w_ptr.add(base), clamped);
        }

        let start = chunks * 8;
        for i in 0..remainder {
            let idx = start + i;
            let v = (weights[idx] as i32 - hidden[idx] as i32).max(-clip32).min(clip32);
            weights[idx] = v as i16;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn update_weights_sub_clip(weights: &mut [i16], hidden: &[i8], clip: i16) {
    debug_assert_eq!(weights.len(), hidden.len());
    let clip32 = clip as i32;
    for i in 0..weights.len() {
        let v = (weights[i] as i32 - hidden[i] as i32).max(-clip32).min(clip32);
        weights[i] = v as i16;
    }
}

// ═══════════════════════════════════════════════════════════════════
// Accumulate i16 weights into i32 running sums (for weight averaging)
// ═══════════════════════════════════════════════════════════════════

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn accumulate_i16_to_i32(src: &[i16], dst: &mut [i32]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let chunks = n / 8;
    let remainder = n - chunks * 8;

    unsafe {
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        for i in 0..chunks {
            let base = i * 8;
            let s16 = vld1q_s16(s_ptr.add(base));

            // Low 4: widen i16 → i32 and add
            let s32_lo = vmovl_s16(vget_low_s16(s16));
            let d32_lo = vld1q_s32(d_ptr.add(base));
            vst1q_s32(d_ptr.add(base), vaddq_s32(d32_lo, s32_lo));

            // High 4: widen i16 → i32 and add
            let s32_hi = vmovl_s16(vget_high_s16(s16));
            let d32_hi = vld1q_s32(d_ptr.add(base + 4));
            vst1q_s32(d_ptr.add(base + 4), vaddq_s32(d32_hi, s32_hi));
        }

        let start = chunks * 8;
        for i in 0..remainder {
            let idx = start + i;
            dst[idx] += src[idx] as i32;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn accumulate_i16_to_i32(src: &[i16], dst: &mut [i32]) {
    debug_assert_eq!(src.len(), dst.len());
    for i in 0..src.len() {
        dst[i] += src[i] as i32;
    }
}

// ═══════════════════════════════════════════════════════════════════
// Wide XNOR + POPCOUNT for extended context (128 u64 words)
// 4-way unrolled for throughput on the ELM hidden forward pass.
// ═══════════════════════════════════════════════════════════════════

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn xnor_popcount_wide(a: &[u64], b: &[u64]) -> u32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    // Process 4 u64s (256 bits) per iteration using NEON
    let chunks = n / 4;
    let remainder = n - chunks * 4;

    unsafe {
        // Use u16 accumulators to avoid overflow: max popcount per u64 is 64,
        // and we accumulate 4 per iteration, so 256 per iter. u16 holds 65535,
        // safe for up to 255 iterations (1020 u64 words).
        let mut acc = vdupq_n_u16(0);

        let a_ptr = a.as_ptr() as *const u8;
        let b_ptr = b.as_ptr() as *const u8;

        for i in 0..chunks {
            let base = i * 32; // 4 u64s = 32 bytes

            // Load 32 bytes (4 u64s) from each
            let va0 = vld1q_u8(a_ptr.add(base));
            let vb0 = vld1q_u8(b_ptr.add(base));
            let va1 = vld1q_u8(a_ptr.add(base + 16));
            let vb1 = vld1q_u8(b_ptr.add(base + 16));

            // XNOR = NOT(XOR)
            let xnor0 = vmvnq_u8(veorq_u8(va0, vb0));
            let xnor1 = vmvnq_u8(veorq_u8(va1, vb1));

            // Byte-level popcount
            let cnt0 = vcntq_u8(xnor0);
            let cnt1 = vcntq_u8(xnor1);

            // Pairwise add u8 -> u16 and accumulate
            acc = vaddq_u16(acc, vpaddlq_u8(cnt0));
            acc = vaddq_u16(acc, vpaddlq_u8(cnt1));
        }

        // Horizontal sum of u16x8 -> u32
        let acc32 = vpaddlq_u16(acc);  // u32x4
        let mut total = vaddvq_u32(acc32);

        // Scalar remainder
        let start = chunks * 4;
        for i in 0..remainder {
            total += (!(a[start + i] ^ b[start + i])).count_ones();
        }
        total
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn xnor_popcount_wide(a: &[u64], b: &[u64]) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    let mut count = 0u32;
    for i in 0..a.len() {
        count += (!(a[i] ^ b[i])).count_ones();
    }
    count
}

// ═══════════════════════════════════════════════════════════════════
// HDC operations: rotate_vector_left, majority3, threshold_i16_to_binary
// Used by Phase 11: Hyperdimensional Computing language models
// ═══════════════════════════════════════════════════════════════════

/// Rotate entire D-bit vector left by `shift` bits (across u64 word boundaries).
/// `vec` and `out` must have the same length. `shift` can be any non-negative value.
#[inline]
pub fn rotate_vector_left(vec: &[u64], shift: usize, out: &mut [u64]) {
    let n = vec.len();
    debug_assert_eq!(out.len(), n);
    if n == 0 || shift == 0 {
        out.copy_from_slice(vec);
        return;
    }
    let total_bits = n * 64;
    let shift = shift % total_bits;
    if shift == 0 {
        out.copy_from_slice(vec);
        return;
    }
    let word_offset = shift / 64;
    let bit_offset = shift % 64;

    if bit_offset == 0 {
        // Pure word rotation — no bit shifting needed
        for i in 0..n {
            out[i] = vec[(i + word_offset) % n];
        }
    } else {
        // Cross-word bit rotation
        for i in 0..n {
            let src_hi = (i + word_offset) % n;
            let src_lo = (i + word_offset + 1) % n;
            out[i] = (vec[src_hi] << bit_offset) | (vec[src_lo] >> (64 - bit_offset));
        }
    }
}

/// Element-wise majority vote of 3 binary vectors.
/// out[i] = (a[i] & b[i]) | (b[i] & c[i]) | (a[i] & c[i])
#[inline]
pub fn majority3(a: &[u64], b: &[u64], c: &[u64], out: &mut [u64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(b.len(), c.len());
    debug_assert_eq!(c.len(), out.len());
    for i in 0..a.len() {
        out[i] = (a[i] & b[i]) | (b[i] & c[i]) | (a[i] & c[i]);
    }
}

/// Threshold i16 counters to packed binary: >=0 → 1, <0 → 0.
/// `out` must have exactly `(counters.len() + 63) / 64` words.
#[inline]
pub fn threshold_i16_to_binary(counters: &[i16], out: &mut [u64]) {
    let n_words = (counters.len() + 63) / 64;
    debug_assert_eq!(out.len(), n_words);
    for w in out.iter_mut() {
        *w = 0;
    }
    for (i, &c) in counters.iter().enumerate() {
        if c >= 0 {
            out[i / 64] |= 1u64 << (i % 64);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// Pack {-1,+1} i8 activations to u64 sign-bit words
// Used for inter-layer packing in stacked ELM (Phase 3)
// ═══════════════════════════════════════════════════════════════════

#[inline]
pub fn pack_i8_sign_bits(activations: &[i8], packed: &mut [u64]) {
    debug_assert_eq!(packed.len(), (activations.len() + 63) / 64);
    for w in packed.iter_mut() {
        *w = 0;
    }
    for (i, &v) in activations.iter().enumerate() {
        if v >= 0 {
            packed[i / 64] |= 1u64 << (i % 64);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// XNOR + POPCOUNT on variable-width packed binary vectors
// Used by Perceptron for training-time scoring with sign(weight) bits
// ═══════════════════════════════════════════════════════════════════

#[inline]
pub fn dot_binary_xnor_popcount(a: &[u64], b: &[u64], n_bits: u32) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let mut count = 0u32;
    for i in 0..a.len() {
        count += (!(a[i] ^ b[i])).count_ones();
    }
    // Convert popcount to signed dot: 2*popcount - n_bits
    2 * count as i32 - n_bits as i32
}

// ═══════════════════════════════════════════════════════════════════
// Pack sign bits of i16 weights into u64 words
// sign >= 0 → 1, sign < 0 → 0  (matches {-1,+1} → {0,1} encoding)
// ═══════════════════════════════════════════════════════════════════

#[inline]
pub fn pack_sign_bits(weights: &[i16]) -> Vec<u64> {
    let n_words = (weights.len() + 63) / 64;
    let mut packed = vec![0u64; n_words];
    for (i, &w) in weights.iter().enumerate() {
        if w >= 0 {
            packed[i / 64] |= 1u64 << (i % 64);
        }
    }
    packed
}

/// Repack a single row of sign bits in-place.
/// `row_packed` must have exactly `(n_cols + 63) / 64` words.
#[inline]
pub fn repack_row_sign_bits(weights: &[i16], row_packed: &mut [u64]) {
    debug_assert_eq!(row_packed.len(), (weights.len() + 63) / 64);
    for w in row_packed.iter_mut() {
        *w = 0;
    }
    for (i, &w) in weights.iter().enumerate() {
        if w >= 0 {
            row_packed[i / 64] |= 1u64 << (i % 64);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// Counter update kernels for learned embeddings (Phase 12)
// ═══════════════════════════════════════════════════════════════════

/// Apply counter updates to i8 counters using a bit mask.
/// For each set bit in `bit_mask`, increment (direction=1) or decrement (direction=-1)
/// the corresponding counter, clamping to [-clip, clip].
/// `counters` slice must have at least 64 elements starting from the bit positions.
#[inline]
pub fn apply_counter_updates_i8(counters: &mut [i8], bit_mask: u64, direction: i8, clip: i8) {
    let clip_i = clip as i32;
    let dir_i = direction as i32;
    let mut mask = bit_mask;
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        let v = (counters[bit] as i32 + dir_i).max(-clip_i).min(clip_i);
        counters[bit] = v as i8;
        mask &= mask - 1; // clear lowest set bit
    }
}

/// Threshold i8 counters into a single packed u64 word.
/// Bit i = 1 if counters[i] >= 0, else 0.
#[inline]
pub fn threshold_i8_to_u64(counters: &[i8]) -> u64 {
    debug_assert!(counters.len() <= 64);
    let mut word = 0u64;
    for (i, &c) in counters.iter().enumerate() {
        if c >= 0 {
            word |= 1u64 << i;
        }
    }
    word
}

/// Apply stochastic counter updates to i16 counters using a bit mask.
/// Same as apply_counter_updates_i8 but for i16 counters (Phase 12b hidden learning).
#[inline]
pub fn apply_counter_updates_i16(counters: &mut [i16], bit_mask: u64, direction: i16, clip: i16) {
    let clip_i = clip as i32;
    let dir_i = direction as i32;
    let mut mask = bit_mask;
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        let v = (counters[bit] as i32 + dir_i).max(-clip_i).min(clip_i);
        counters[bit] = v as i16;
        mask &= mask - 1;
    }
}

// ═══════════════════════════════════════════════════════════════════
// Phase 13a: Partial XNOR+POPCOUNT for progressive context
// Only processes the first `n` u64 words, treating the rest as if zero.
// ═══════════════════════════════════════════════════════════════════

#[inline]
pub fn xnor_popcount_partial(a: &[u64], b: &[u64], n: usize) -> u32 {
    debug_assert!(n <= a.len());
    debug_assert!(n <= b.len());
    let mut count = 0u32;
    for i in 0..n {
        count += (!(a[i] ^ b[i])).count_ones();
    }
    count
}

// ═══════════════════════════════════════════════════════════════════
// Phase 13d: int4 dot product (i8 activations × packed int4 weights)
// Each byte in `weights_packed` holds two int4 values:
//   low nibble = weights_packed[i] & 0x0F  (biased: stored as 0..15 representing -7..+8)
//   high nibble = (weights_packed[i] >> 4)
// ═══════════════════════════════════════════════════════════════════

#[inline]
pub fn dot_i8_i4(hidden: &[i8], weights_packed: &[u8]) -> i32 {
    debug_assert_eq!(hidden.len(), weights_packed.len() * 2);
    let mut sum = 0i32;
    for (i, &packed) in weights_packed.iter().enumerate() {
        let w_lo = (packed & 0x0F) as i32 - 7; // int4 range [-7, +8]
        let w_hi = (packed >> 4) as i32 - 7;
        sum += hidden[i * 2] as i32 * w_lo;
        sum += hidden[i * 2 + 1] as i32 * w_hi;
    }
    sum
}
