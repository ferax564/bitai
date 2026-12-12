#![allow(dead_code)]
/// Bit-level operations for binary neural networks.
/// Uses Rust's native `.count_ones()` which compiles to:
///   - x86-64: POPCNT instruction (1 cycle per 64 bits)
///   - ARM64 (Apple Silicon): NEON CNT instruction (~1 cycle)

/// 256 binary features packed into 4 × u64 words.
pub type Packed256 = [u64; 4];

/// Pack 256 binary features (each 0 or 1) into 4 u64 words.
/// Bit layout: word[w] bit b represents feature index (w * 64 + b).
pub fn pack_bits_256(bits: &[u8; 256]) -> Packed256 {
    let mut packed = [0u64; 4];
    for w in 0..4 {
        let mut word = 0u64;
        for b in 0..64 {
            if bits[w * 64 + b] != 0 {
                word |= 1u64 << b;
            }
        }
        packed[w] = word;
    }
    packed
}

/// XNOR + POPCOUNT across 256 bits (4 words).
/// Returns the number of matching bits (0..=256).
/// This is the core binary dot-product operation.
///
/// Equivalence to real-valued dot product:
///   If a, b ∈ {-1, +1}^256, then dot(a, b) = 2 * xnor_popcount(a, b) - 256
#[inline]
pub fn xnor_popcount_256(a: &Packed256, b: &Packed256) -> u32 {
    let mut count = 0u32;
    // Each iteration: XNOR (= NOT XOR) then POPCOUNT
    // With target-cpu=native, count_ones() maps to hardware POPCNT/CNT
    count += (!(a[0] ^ b[0])).count_ones();
    count += (!(a[1] ^ b[1])).count_ones();
    count += (!(a[2] ^ b[2])).count_ones();
    count += (!(a[3] ^ b[3])).count_ones();
    count
}

/// Hamming distance between two 256-bit packed vectors.
/// = 256 - xnor_popcount (number of differing bits).
#[inline]
pub fn hamming_distance_256(a: &Packed256, b: &Packed256) -> u32 {
    256 - xnor_popcount_256(a, b)
}

/// Convert XNOR+POPCOUNT result to signed dot product in {-1, +1} space.
/// dot(a, b) = 2 * popcount - n_bits
#[inline]
pub fn popcount_to_dot(popcount: u32, n_bits: u32) -> i32 {
    2 * popcount as i32 - n_bits as i32
}
