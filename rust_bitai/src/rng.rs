#![allow(dead_code)]
/// xoshiro256** PRNG — public domain algorithm by Blackman & Vigna.
/// Deterministic, fast, high-quality randomness with no external crates.

pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Create a new PRNG seeded from a single u64.
    /// Uses splitmix64 to expand the seed into the full 256-bit state.
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut s = [0u64; 4];
        for slot in &mut s {
            *slot = splitmix64(&mut sm);
        }
        Rng { s }
    }

    /// Generate next u64 (xoshiro256** algorithm).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Random bool with 50% probability.
    #[inline]
    pub fn next_bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }

    /// Random i32 in [low, high] inclusive.
    pub fn next_i32_range(&mut self, low: i32, high: i32) -> i32 {
        if low >= high {
            return low;
        }
        let range = (high - low + 1) as u64;
        let val = self.next_u64() % range;
        low + val as i32
    }

    /// Random usize in [0, n) exclusive.
    #[inline]
    pub fn next_usize(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Fisher-Yates shuffle.
    pub fn shuffle(&mut self, slice: &mut [usize]) {
        let n = slice.len();
        for i in (1..n).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }

    /// Generate a random u64 (all bits random) — useful for packed binary weights.
    #[inline]
    pub fn next_packed_bits(&mut self) -> u64 {
        self.next_u64()
    }

    /// Random f64 in (0, 1) — excludes 0 exactly to be safe for log().
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Use top 53 bits for a double in (0, 1)
        loop {
            let v = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            if v > 0.0 {
                return v;
            }
        }
    }

    /// Generate a pair of standard normal values (Box-Muller transform).
    pub fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos(), r * theta.sin())
    }

    /// Shuffle a Vec<usize> in-place (Fisher-Yates).
    pub fn shuffle_vec(&mut self, slice: &mut Vec<usize>) {
        let n = slice.len();
        for i in (1..n).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// splitmix64 — used to initialize xoshiro state from a single seed.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
