//! Round 4 / Bet 2 — fuzzy retrieval beyond exact copy (Astra Idea 1: learned
//! equivalence masks vs XNOR-Hamming vs fixed spaced keys) + Astra Idea 2 mini-probe
//! (MDL state-splitting byte automaton). Self-contained, std only.
//!
//! Subcommands:
//!   text8  <text8 path>            retrieval arms on text8 (train 0..10M, val 90M, test 95M, confirm 96M..97M)
//!   python <python_200k path>      retrieval arms on the 200 KB Python stream (tune 0..50K, score 50K..200K)
//!   synth                          synthetic noisy key-value positive control
//!   mdl    <text8 path>            MDL state-splitting automaton vs equal-byte suffix tree
//!   timing <text8 path>            single-arm end-to-end µs/byte (each arm alone)
//!
//! f64 is used ONLY for (a) Base A (Witten–Bell diagnostic base) and (b) reporting
//! BPB / CIs. Base B, all retrieval heads, the mixer and mask scoring are integer,
//! shift/xor/add/compare only (asm-checked via `objdump`, functions prefixed `zm_`).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

// ───────────────────────────── RNG (init-time only) ─────────────────────────────
struct Rng([u64; 4]);
impl Rng {
    fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut s = [0u64; 4];
        for x in s.iter_mut() {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut v = z;
            v = (v ^ (v >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            v = (v ^ (v >> 27)).wrapping_mul(0x94D049BB133111EB);
            *x = v ^ (v >> 31);
        }
        Rng(s)
    }
    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

// ───────────────────────────── integer log2 LUT ─────────────────────────────
/// Q16 log2 via msb + 12-bit mantissa table (16 KB). Zero multiplies at lookup.
struct Lut {
    t: Vec<u32>,
}
impl Lut {
    fn new() -> Self {
        let t = (0..4096)
            .map(|i| ((1.0 + i as f64 / 4096.0).log2() * 65536.0).round() as u32)
            .collect();
        Lut { t }
    }
    #[inline(always)]
    fn l2(&self, x: u32) -> u32 {
        let m = 31 - x.max(1).leading_zeros();
        let frac = if m >= 12 {
            (x >> (m - 12)) & 4095
        } else {
            (x << (12 - m)) & 4095
        };
        (m << 16) + self.t[frac as usize]
    }
}

// ───────────────────────────── stats ─────────────────────────────
/// Paired block bootstrap over d[i] = cost_A - cost_B restricted to `sel` (if any).
/// Returns (mean, lo95, hi95, n_selected). Statistic = Σd/Σn over resampled blocks.
fn paired_ci(
    d: &[f32],
    sel: Option<&[bool]>,
    block: usize,
    iters: usize,
    seed: u64,
) -> (f64, f64, f64, usize) {
    let nb = d.len() / block;
    let mut bs = vec![0f64; nb];
    let mut bn = vec![0f64; nb];
    for b in 0..nb {
        for i in b * block..(b + 1) * block {
            if sel.map_or(true, |s| s[i]) {
                bs[b] += d[i] as f64;
                bn[b] += 1.0;
            }
        }
    }
    let (ts, tn): (f64, f64) = (bs.iter().sum(), bn.iter().sum());
    if tn == 0.0 || nb == 0 {
        return (f64::NAN, f64::NAN, f64::NAN, 0);
    }
    let mut rng = Rng::new(seed);
    let mut stats = Vec::with_capacity(iters);
    for _ in 0..iters {
        let (mut s, mut n) = (0.0, 0.0);
        for _ in 0..nb {
            let b = rng.below(nb as u64) as usize;
            s += bs[b];
            n += bn[b];
        }
        if n > 0.0 {
            stats.push(s / n);
        }
    }
    stats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lo = stats[(stats.len() as f64 * 0.025) as usize];
    let hi = stats[((stats.len() as f64 * 0.975) as usize).min(stats.len() - 1)];
    (ts / tn, lo, hi, tn as usize)
}

fn mean_sel(c: &[f32], sel: Option<&[bool]>) -> f64 {
    let (mut s, mut n) = (0.0f64, 0usize);
    for (i, &x) in c.iter().enumerate() {
        if sel.map_or(true, |m| m[i]) {
            s += x as f64;
            n += 1;
        }
    }
    if n == 0 {
        f64::NAN
    } else {
        s / n as f64
    }
}

// ───────────────────────────── Base A: Witten–Bell, 256-symbol ─────────────────────────────
#[derive(Default, Clone, Copy)]
struct FxH(u64);
impl Hasher for FxH {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (x ^ (x >> 29)).wrapping_mul(0x9E3779B97F4A7C15);
    }
}
type FxMap<V> = HashMap<u64, V, BuildHasherDefault<FxH>>;

#[derive(Clone, Default)]
struct WbCtx {
    n: u32,
    ent: Vec<(u8, u32)>,
}

/// Order-K Witten–Bell over full 256-byte support (order −1 = uniform 1/256: the common
/// escape policy). Byte accounting = 4·C + 4·(C+1) + 5·E (same as R3 `witten_bell.rs`).
/// When `cap_bytes` is reached, no new contexts/entries are added (existing counts still grow).
#[derive(Clone)]
struct Wb {
    order: usize,
    maps: Vec<FxMap<WbCtx>>,
    cap_bytes: usize,
    ctxs: usize,
    ents: usize,
    frozen: bool,
}
impl Wb {
    fn new(order: usize, cap_bytes: usize) -> Self {
        Wb {
            order,
            maps: (0..=order).map(|_| FxMap::default()).collect(),
            cap_bytes,
            ctxs: 0,
            ents: 0,
            frozen: false,
        }
    }
    fn bytes(&self) -> usize {
        4 * self.ctxs + 4 * (self.ctxs + 1) + 5 * self.ents
    }
    #[inline]
    fn key(w: &[u8; 12], k: usize) -> u64 {
        let mut key = 0u64;
        for i in 0..k {
            key = (key << 8) | w[i] as u64;
        }
        key
    }
    /// Distribution quantised to integer frequencies, each ≥ 1, total ≈ 65536.
    fn dist(&self, w: &[u8; 12], q: &mut [u32; 256]) -> u32 {
        let mut p = [1.0f64 / 256.0; 256];
        for k in 0..=self.order {
            if let Some(c) = self.maps[k].get(&Self::key(w, k)) {
                let t = c.ent.len() as f64;
                let den = c.n as f64 + t;
                let sc = t / den;
                for x in p.iter_mut() {
                    *x *= sc;
                }
                for &(s, cnt) in &c.ent {
                    p[s as usize] += cnt as f64 / den;
                }
            }
        }
        let mut tot = 0;
        for y in 0..256 {
            q[y] = 1 + (p[y] * 65280.0) as u32;
            tot += q[y];
        }
        tot
    }
    fn update(&mut self, w: &[u8; 12], y: u8) {
        if self.frozen {
            return;
        }
        for k in 0..=self.order {
            let key = Self::key(w, k);
            let room = self.bytes() + 13 <= self.cap_bytes;
            let c = match self.maps[k].get_mut(&key) {
                Some(c) => c,
                None => {
                    if !room {
                        continue;
                    }
                    self.ctxs += 1;
                    self.maps[k].entry(key).or_default()
                }
            };
            if let Some(e) = c.ent.iter_mut().find(|e| e.0 == y) {
                e.1 += 1;
                c.n += 1;
            } else if 4 * self.ctxs + 4 * (self.ctxs + 1) + 5 * self.ents + 5 <= self.cap_bytes {
                c.ent.push((y, 1));
                c.n += 1;
                self.ents += 1;
            }
        }
    }
}

// ───────────────────────────── Base B: zero-multiply binary-tree suffix predictor ─────────────────────────────
/// Bytes coded MSB-first as 8 binary decisions (node 1..255). Orders 0..5; order 0/1 direct,
/// orders 2..5 hashed (tabulation hash, XOR only) into 2^20-slot u16 tables. Each slot packs
/// a 12-bit probability + 4-bit confidence. Combination: logit (stretch LUT) sum with
/// confidence-dependent right shifts, squash LUT. Update: p += (target − p) >> rate[n].
/// Prediction / update / hashing use only loads, xor, shifts, adds, compares.
struct BaseB {
    o0: Vec<u16>,
    o1: Vec<u16>,
    hx: Vec<Vec<u16>>,
    tab: Vec<u32>,     // [k][i][b] tabulation entries, k stride 2048
    node: Vec<u32>,    // per-node scatter
    stretch: Vec<i32>, // 4096
    squash: Vec<u16>,  // 4096 (logit −2048..2047 → p)
    h: [u32; 4],       // per-byte context hashes for orders 2..5
    w0: usize,
}
const HB: u32 = 20;
const RATE: [u32; 16] = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6];
const SH: [u32; 16] = [31, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
impl BaseB {
    fn new() -> Self {
        let mut r = Rng::new(0xB0B);
        let stretch = (0..4096)
            .map(|p| {
                let x = (p as f64 + 0.5) / 4096.0;
                ((x / (1.0 - x)).ln() * 256.0)
                    .round()
                    .clamp(-2047.0, 2047.0) as i32
            })
            .collect();
        let squash = (0..4096)
            .map(|i| {
                let l = (i as f64 - 2048.0) / 256.0;
                ((4096.0 / (1.0 + (-l).exp())).round() as i64).clamp(1, 4095) as u16
            })
            .collect();
        let init = 2048u16 << 4;
        BaseB {
            o0: vec![init; 256],
            o1: vec![init; 65536],
            hx: (0..4).map(|_| vec![init; 1 << HB]).collect(),
            tab: (0..4 * 2048).map(|_| r.next() as u32).collect(),
            node: (0..256).map(|_| r.next() as u32).collect(),
            stretch,
            squash,
            h: [0; 4],
            w0: 0,
        }
    }
    fn bytes(&self) -> usize {
        2 * (256 + 65536 + 4 * (1 << HB)) + 4 * (self.tab.len() + 256) + 4 * 4096 + 2 * 4096
    }
    /// Per-byte context setup: hashes of last 2..5 bytes.
    #[inline(never)]
    fn zm_set_ctx(&mut self, w: &[u8; 12]) {
        self.w0 = w[0] as usize;
        for k in 0..4 {
            let mut h = 0u32;
            for i in 0..k + 2 {
                h ^= self.tab[(k << 11) + (i << 8) + w[i] as usize].rotate_left(i as u32);
            }
            self.h[k] = h;
        }
    }
    #[inline(always)]
    fn slots(&self, node: usize) -> [usize; 4] {
        let nh = self.node[node];
        let m = (1u32 << HB) - 1;
        [
            ((self.h[0] ^ nh) & m) as usize,
            ((self.h[1] ^ nh) & m) as usize,
            ((self.h[2] ^ nh) & m) as usize,
            ((self.h[3] ^ nh) & m) as usize,
        ]
    }
    /// P(bit=1) at `node` in Q12.
    #[inline(never)]
    fn zm_predict(&self, node: usize) -> u32 {
        let sl = self.slots(node);
        let mut acc: i32 = 0;
        let mut add = |e: u16| {
            let n = (e & 15) as usize;
            if n != 0 {
                acc += self.stretch[(e >> 4) as usize] >> SH[n];
            }
        };
        add(self.o0[node]);
        add(self.o1[(self.w0 << 8) | node]);
        for k in 0..4 {
            add(self.hx[k][sl[k]]);
        }
        let a = acc.clamp(-2048, 2047);
        self.squash[(a + 2048) as usize] as u32
    }
    #[inline(always)]
    fn upd(e: &mut u16, bit: u32) {
        let p = (*e >> 4) as i32;
        let n = (*e & 15) as usize;
        let tgt = (bit << 12) as i32 - (bit as i32); // 4095 or 0
        let np = (p + ((tgt - p) >> RATE[n])).clamp(16, 4080);
        *e = ((np as u16) << 4) | (n as u16 + (n < 15) as u16);
    }
    #[inline(never)]
    fn zm_update(&mut self, node: usize, bit: u32) {
        let sl = self.slots(node);
        Self::upd(&mut self.o0[node], bit);
        Self::upd(&mut self.o1[(self.w0 << 8) | node], bit);
        for k in 0..4 {
            Self::upd(&mut self.hx[k][sl[k]], bit);
        }
    }
    /// Walk the target's path: record P(bit=1) per depth (before update), then update.
    fn zm_code_byte(&mut self, t: u8, upd: bool, p1: &mut [u32; 8]) {
        let mut node = 1usize;
        for d in 0..8 {
            let bit = ((t >> (7 - d)) & 1) as u32;
            p1[d] = self.zm_predict(node);
            if upd {
                self.zm_update(node, bit);
            }
            node = (node << 1) | bit as usize;
        }
    }
}

// ───────────────────────────── shift-only proposal mixing ─────────────────────────────
/// Mixing weight options w = 2^-s; index 7 = proposal ignored.
/// 0..=6: proposal-minor q' = q − (q>>s) + [pred]·(T>>s), s∈SOPT; 7..=9: proposal-major
/// q' = (q>>s) + 1 + [pred]·(T − (T>>s)), s∈MOPT (the +1 keeps full support); 10 = off.
const SOPT: [u32; 7] = [1, 2, 3, 4, 5, 6, 8];
const MOPT: [u32; 3] = [2, 4, 6];
const NOPT: usize = 11;
const NOFF: usize = 10;
const NONE: u16 = 0xFFFF;

/// Base A per-byte quantised distribution. Mixed dist: q'[y] = q[y] − (q[y]>>s) + [y=pred]·(T>>s),
/// total T'_s = T − Σ(q>>s) + (T>>s) — independent of which byte is proposed.
struct ADist {
    q: [u32; 256],
    tot: u32,
    ts: [u32; 10],
}
impl ADist {
    fn new() -> Self {
        ADist {
            q: [1; 256],
            tot: 256,
            ts: [0; 10],
        }
    }
    fn prep(&mut self) {
        for (k, &s) in SOPT.iter().enumerate() {
            let mut sum = 0;
            for &x in self.q.iter() {
                sum += x >> s;
            }
            self.ts[k] = self.tot - sum + (self.tot >> s);
        }
        for (k, &s) in MOPT.iter().enumerate() {
            let mut sum = 0;
            for &x in self.q.iter() {
                sum += (x >> s) + 1;
            }
            self.ts[7 + k] = sum + self.tot - (self.tot >> s);
        }
    }
    #[inline]
    fn num_den(&self, t: u8, pred: u16, si: usize) -> (u32, u32) {
        let qt = self.q[t as usize];
        if si == NOFF || pred == NONE {
            return (qt, self.tot);
        }
        let hit = pred == t as u16;
        if si >= 7 {
            let s = MOPT[si - 7];
            return (
                (qt >> s) + 1 + if hit { self.tot - (self.tot >> s) } else { 0 },
                self.ts[si],
            );
        }
        let s = SOPT[si];
        (
            qt - (qt >> s) + if hit { self.tot >> s } else { 0 },
            self.ts[si],
        )
    }
    fn costs(&self, lut: &Lut, t: u8, pred: u16) -> [u32; NOPT] {
        let mut c = [0u32; NOPT];
        for si in 0..NOPT {
            let (n, d) = self.num_den(t, pred, si);
            c[si] = lut.l2(d) - lut.l2(n);
        }
        c
    }
    fn exact(&self, t: u8, pred: u16, si: usize) -> f64 {
        let (n, d) = self.num_den(t, pred, si);
        (d as f64 / n as f64).log2()
    }
    fn top1(&self, pred: u16, si: usize) -> u8 {
        let mut best = (0u32, 0u8);
        for y in 0..256 {
            let (n, _) = self.num_den(y as u8, pred, si);
            if n > best.0 {
                best = (n, y as u8);
            }
        }
        best.1
    }
}

/// Base B: target-bit probability (Q12) at depth d after shift-mixing the proposal.
#[inline(never)]
fn zm_bit_mix(p1: u32, d: usize, t: u8, pred: u16, si: usize) -> u32 {
    let tb = ((t >> (7 - d)) & 1) as u32;
    let mut q = p1;
    if si != NOFF && pred != NONE {
        let cp = ((pred as u8) ^ t).leading_zeros() as usize; // common MSB prefix length
        if d <= cp {
            let pb = ((pred as u8 >> (7 - d)) & 1) as u32;
            q = if si >= 7 {
                let s = MOPT[si - 7];
                ((p1 >> s) + if pb == 1 { 4096 - (4096 >> s) } else { 0 }).clamp(1, 4095)
            } else {
                let s = SOPT[si];
                (p1 - (p1 >> s) + if pb == 1 { 4096 >> s } else { 0 }).clamp(1, 4095)
            };
        }
    }
    if tb == 1 {
        q
    } else {
        4096 - q
    }
}
#[inline(never)]
fn zm_bcosts(lut: &Lut, p1: &[u32; 8], t: u8, pred: u16) -> [u32; NOPT] {
    let mut c = [0u32; NOPT];
    let l4096 = lut.l2(4096);
    for si in 0..NOPT {
        for d in 0..8 {
            c[si] += l4096 - lut.l2(zm_bit_mix(p1[d], d, t, pred, si));
        }
    }
    c
}
fn bexact(p1: &[u32; 8], t: u8, pred: u16, si: usize) -> f64 {
    (0..8)
        .map(|d| -(zm_bit_mix(p1[d], d, t, pred, si) as f64 / 4096.0).log2())
        .sum()
}

/// Per-bucket choice of s by cumulative integer code length (learned on tuning data only).
#[derive(Clone)]
struct Mixer {
    cost: Vec<[u64; 16]>, // padded to 16 so row indexing is a shift (asm: zero imul)
    cnt: Vec<u32>,
    choice: Vec<u8>,
    learning: bool,
}
impl Mixer {
    fn new(nb: usize) -> Self {
        Mixer {
            cost: vec![[0; 16]; nb],
            cnt: vec![0; nb],
            choice: vec![2; nb],
            learning: true,
        }
    }
    #[inline(never)]
    fn zm_learn(&mut self, b: usize, c: &[u32; NOPT]) {
        if !self.learning {
            return;
        }
        let row = &mut self.cost[b];
        for i in 0..NOPT {
            row[i] += c[i] as u64;
        }
        self.cnt[b] += 1;
        if self.cnt[b] >= 8 {
            let mut bi = 0;
            for i in 1..NOPT {
                if row[i] < row[bi] {
                    bi = i;
                }
            }
            self.choice[b] = bi as u8;
        }
    }
    fn bytes(&self) -> usize {
        self.choice.len() * (1 + NOPT * 8 + 4)
    }
}

// ───────────────────────────── context classes ─────────────────────────────
fn cat8(b: u8) -> usize {
    match b {
        b' ' => 0,
        b'\n' => 1,
        b'a'..=b'z' => 2,
        b'A'..=b'Z' => 3,
        b'0'..=b'9' => 4,
        b'(' | b'[' | b'{' => 5,
        b'.' | b',' | b':' | b';' | b')' | b']' | b'}' | b'=' => 6,
        _ => 7,
    }
}
fn is_alpha(b: u8) -> bool {
    b.is_ascii_alphabetic()
}
/// 24 fine classes: last-byte category (8) × previous-byte coarse (3).
fn class24(w: &[u8; 12]) -> usize {
    let c1 = match w[1] {
        b' ' | b'\n' => 0,
        x if x.is_ascii_alphanumeric() => 1,
        _ => 2,
    };
    cat8(w[0]) * 3 + c1
}
/// 6 coarse classes: space, newline, mid-word, word-start(1 letter), digit, other.
fn class6(w: &[u8; 12]) -> usize {
    match w[0] {
        b' ' => 0,
        b'\n' => 1,
        x if is_alpha(x) => {
            if is_alpha(w[1]) {
                2
            } else {
                3
            }
        }
        b'0'..=b'9' => 4,
        _ => 5,
    }
}

// ───────────────────────────── masked-key retrieval bank ─────────────────────────────
/// Bit i of a mask = keep the byte at distance i+1 (bit 0 = most recent byte).
const MASKS: [u16; 28] = [
    // 0..3: exact suffixes of length 4, 6, 8, 12
    0x00F, 0x03F, 0x0FF, 0xFFF,
    // 4..15: fixed spaced / gapped bank
    0x03E, // drop -1 (keep -2..-6)
    0x03D, // drop -2
    0x03B, // drop -3
    0x0FE, // drop -1 over 8
    0xFFE, // drop -1 over 12
    0xFFD, // drop -2 over 12
    0x555, // every other byte (odd distances)
    0xAAA, // every other byte (even distances)
    0xF0F, // prefix+suffix: -1..-4 and -9..-12
    0xE07, // -1..-3 and -10..-12 (word-boundary spanning)
    0x0F3, // -1,-2, -5..-8
    0x7E0, // distant only: -6..-11
    // 16..27: extra masks available to the adaptive bank only
    0x01F, // exact 5
    0x07F, // exact 7
    0x3FF, // exact 10
    0x07E, // drop -1 over 7
    0x0FD, // drop -2 over 8
    0x0F7, // drop -4 over 8
    0x1EF, // drop -5 over 9
    0x3CF, // -1..-4, -7..-10
    0x0E7, // -1..-3, -6..-8
    0xF3F, // drop -7,-8 over 12
    0xCFF, // drop -9,-10 over 12
    0x1F8, // drop -1..-3, keep -4..-9
];
const NM: usize = 28;
const E6: usize = 1;
/// Per-mask table: 2^11 buckets × 4 ways of packed u32 = (pos & 0xFFFF) << 16 | tag16 (tag16 ≠ 0,
/// 0 = empty). 32 KB per mask. Insert replaces the same-tag entry, else the oldest way.
/// One probe = one bucket read yielding at most one (tag-matched) candidate.
const BLOG: u32 = 11;
const TLOG: u32 = BLOG + 2;

fn mask_str(m: u16) -> String {
    // leftmost char = byte at distance 12 (oldest), rightmost = distance 1
    (0..12)
        .rev()
        .map(|i| if (m >> i) & 1 == 1 { 'x' } else { '.' })
        .collect()
}

struct Retrieval {
    active: Vec<usize>,
    tab: Vec<u64>,
    hist: Vec<u64>,
    lt: Vec<u32>,
    st: Vec<u32>,
    cl: [u16; NM],
    cs: [u16; NM],
}
#[inline(always)]
fn bucket_of(m: usize, h: u64) -> (usize, u32) {
    (
        (m << TLOG) | ((h as usize & ((1 << BLOG) - 1)) << 2),
        ((h >> 32) as u32 & 0xFFFF) | 1,
    )
}
#[inline(always)]
fn zm_lookup(t: &[u32], base: usize, tag: u32, now: u32, lo: u32, hi: u32) -> Option<u32> {
    for k in 0..4 {
        let e = t[base + k];
        if e & 0xFFFF == tag {
            let age = now.wrapping_sub(e >> 16) & 0xFFFF;
            return if age >= lo && age <= hi {
                Some(now - age)
            } else {
                None
            };
        }
    }
    None
}
#[inline(always)]
fn zm_insert(t: &mut [u32], base: usize, tag: u32, p: u32) {
    let mut victim = 0;
    let mut vage = 0u32;
    for k in 0..4 {
        let e = t[base + k];
        if e & 0xFFFF == tag {
            victim = k;
            break;
        }
        let age = if e == 0 {
            0x1_0000
        } else {
            p.wrapping_sub(e >> 16) & 0xFFFF
        };
        if age > vage {
            vage = age;
            victim = k;
        }
    }
    t[base + victim] = ((p & 0xFFFF) << 16) | tag;
}
impl Retrieval {
    fn new(active: Vec<usize>) -> Self {
        let mut r = Rng::new(0x5EED_0001);
        let n = NM << TLOG;
        Retrieval {
            active,
            tab: (0..12 * 256).map(|_| r.next()).collect(),
            hist: vec![0; NM * 32],
            lt: vec![0; n],
            st: vec![0; n],
            cl: [NONE; NM],
            cs: [NONE; NM],
        }
    }
    /// Deployed bytes for a given mask subset (one table set: long OR short).
    fn bytes_for(nmasks: usize) -> usize {
        nmasks * ((1 << TLOG) * 4 + 32 * 8) + 12 * 256 * 8
    }
    #[inline(never)]
    fn zm_hash(&self, m: usize, w: &[u8; 12]) -> u64 {
        let mk = MASKS[m];
        let mut h = 0u64;
        for i in 0..12 {
            if (mk >> i) & 1 == 1 {
                h ^= self.tab[(i << 8) | w[i] as usize];
            }
        }
        h
    }
    /// Probe every active mask: long table (age 17..=4096) and short table (age 1..=16).
    #[inline(never)]
    fn zm_probe(&mut self, now: u32, w: &[u8; 12], ring: &[u8; 4096]) {
        self.cl = [NONE; NM];
        self.cs = [NONE; NM];
        for ai in 0..self.active.len() {
            let m = self.active[ai];
            let h = self.zm_hash(m, w);
            self.hist[(m << 5) | (now & 31) as usize] = h;
            let (base, tag) = bucket_of(m, h);
            if let Some(p) = zm_lookup(&self.lt, base, tag, now, 17, 4096) {
                self.cl[m] = ring[(p & 4095) as usize] as u16;
            }
            if let Some(p) = zm_lookup(&self.st, base, tag, now, 1, 16) {
                self.cs[m] = ring[(p & 4095) as usize] as u16;
            }
        }
    }
    /// Called only AFTER byte `now` was scored. Long table gets position now−16 (so its age is
    /// ≥ 17 at the next probe and newer occurrences never shadow a legal old one); short gets now.
    #[inline(never)]
    fn zm_register(&mut self, now: u32) {
        for ai in 0..self.active.len() {
            let m = self.active[ai];
            if now >= 16 {
                let p = now - 16;
                let (base, tag) = bucket_of(m, self.hist[(m << 5) | (p & 31) as usize]);
                zm_insert(&mut self.lt, base, tag, p);
            }
            let (base, tag) = bucket_of(m, self.hist[(m << 5) | (now & 31) as usize]);
            zm_insert(&mut self.st, base, tag, now);
        }
    }
}

// ───────────────────────────── XNOR-Hamming retrieval ─────────────────────────────
/// 64-bit signature = weighted majority of position-specific seeded ±1 byte codes (weights
/// 4,4,2,2,1×8 via shifts). Four 16-bit LSH bands (folded to 4096 buckets), each keeping the
/// 4 most recent positions → ≤ 16 probes; rerank by popcount(xnor).
struct Xnor {
    on: bool,
    codes: Vec<u64>,
    sig: Vec<u64>,
    bl: Vec<u32>,
    bs: Vec<u32>,
    cur: u64,
    /// (byte, hamming, agree) for long / short candidates
    rl: (u16, u32, u32),
    rs: (u16, u32, u32),
}
const WSH: [u32; 12] = [2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
impl Xnor {
    fn new(on: bool) -> Self {
        let mut r = Rng::new(0x5EED_0002);
        Xnor {
            on,
            codes: (0..12 * 256).map(|_| r.next()).collect(),
            sig: vec![0; 4096],
            bl: vec![u32::MAX; 4 * 4096 * 4],
            bs: vec![u32::MAX; 4 * 4096 * 4],
            cur: 0,
            rl: (NONE, 64, 0),
            rs: (NONE, 64, 0),
        }
    }
    fn bytes() -> usize {
        12 * 256 * 8 + 4096 * 8 + 4 * 4096 * 4 * 4
    }
    #[inline(never)]
    fn zm_signature(&self, w: &[u8; 12]) -> u64 {
        let mut cnt = [0i32; 64];
        for i in 0..12 {
            let c = self.codes[(i << 8) | w[i] as usize];
            for (j, x) in cnt.iter_mut().enumerate() {
                *x += ((((c >> j) & 1) as i32) << 1) - 1 << WSH[i];
            }
        }
        let tie = self.codes[w[0] as usize];
        let mut s = 0u64;
        for (j, &x) in cnt.iter().enumerate() {
            let bit = if x > 0 {
                1
            } else if x < 0 {
                0
            } else {
                (tie >> j) & 1
            };
            s |= bit << j;
        }
        s
    }
    #[inline(always)]
    fn bucket(sig: u64, b: usize) -> usize {
        let v = (sig >> (16 * b)) & 0xFFFF;
        (b << 14) | ((((v ^ (v >> 12)) & 4095) as usize) << 2)
    }
    #[inline(never)]
    fn zm_search(
        &self,
        tbl: &[u32],
        now: u32,
        lo: u32,
        hi: u32,
        ring: &[u8; 4096],
    ) -> (u16, u32, u32) {
        let mut seen = [u32::MAX; 16];
        let mut cand = [(0u16, 0u32, 0u32); 16]; // byte, ham, age
        let mut nc = 0;
        for b in 0..4 {
            let base = Self::bucket(self.cur, b);
            for k in 0..4 {
                let p = tbl[base + k];
                if p == u32::MAX {
                    continue;
                }
                let age = now - p;
                if age < lo || age > hi || seen[..nc].contains(&p) {
                    continue;
                }
                seen[nc] = p;
                let ham = (self.cur ^ self.sig[(p & 4095) as usize]).count_ones();
                cand[nc] = (ring[(p & 4095) as usize] as u16, ham, age);
                nc += 1;
            }
        }
        if nc == 0 {
            return (NONE, 64, 0);
        }
        let mut bi = 0;
        for i in 1..nc {
            if cand[i].1 < cand[bi].1 || (cand[i].1 == cand[bi].1 && cand[i].2 < cand[bi].2) {
                bi = i;
            }
        }
        let (by, hm, _) = cand[bi];
        let mut agree = 0;
        for i in 0..nc {
            if i != bi && cand[i].0 == by && cand[i].1 <= hm + 2 {
                agree += 1;
            }
        }
        (by, hm, agree)
    }
    fn zm_probe(&mut self, now: u32, w: &[u8; 12], ring: &[u8; 4096]) {
        if !self.on {
            return;
        }
        self.cur = self.zm_signature(w);
        self.rl = self.zm_search(&self.bl, now, 17, 4096, ring);
        self.rs = self.zm_search(&self.bs, now, 1, 16, ring);
        self.sig[(now & 4095) as usize] = self.cur;
    }
    fn ins(tbl: &mut [u32], sig: u64, p: u32) {
        for b in 0..4 {
            let base = Self::bucket(sig, b);
            tbl[base + 3] = tbl[base + 2];
            tbl[base + 2] = tbl[base + 1];
            tbl[base + 1] = tbl[base];
            tbl[base] = p;
        }
    }
    #[inline(never)]
    fn zm_register(&mut self, now: u32) {
        if !self.on {
            return;
        }
        if now >= 16 {
            let p = now - 16;
            let s = self.sig[(p & 4095) as usize];
            Self::ins(&mut self.bl, s, p);
        }
        let s = self.sig[(now & 4095) as usize];
        Self::ins(&mut self.bs, s, now);
    }
}
fn ham_bucket(h: u32) -> usize {
    match h {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=8 => 4,
        9..=16 => 5,
        _ => 6,
    }
}

// ───────────────────────────── heads / arms ─────────────────────────────
#[derive(Clone, Copy, PartialEq, Debug)]
enum Head {
    None,
    Exact(usize),
    Cascade,
    Fixed,
    Adaptive,
    Xnor,
}
/// Which base an arm runs on.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Base {
    WbFrozen,
    WbOnline,
    /// online WB capped at 10 MB minus the largest head, shared by all heads on Base A
    WbHeads,
    B,
}
const CASCADE: [usize; 4] = [3, 2, 1, 0];
fn fixed_order() -> Vec<usize> {
    let mut v: Vec<usize> = (0..16).collect();
    v.sort_by_key(|&m| (std::cmp::Reverse(MASKS[m].count_ones()), m));
    v
}
fn head_masks(h: Head) -> Vec<usize> {
    match h {
        Head::None | Head::Xnor => vec![],
        Head::Exact(m) => vec![m],
        Head::Cascade => CASCADE.to_vec(),
        Head::Fixed => (0..16).collect(),
        Head::Adaptive => (0..NM).collect(),
    }
}
fn head_probes(h: Head) -> usize {
    match h {
        Head::None => 0,
        Head::Exact(_) => 1,
        Head::Cascade => 4,
        Head::Fixed | Head::Adaptive | Head::Xnor => 16,
    }
}

const NCLS: usize = 24;
/// score row stride (power of two so indexing is a shift)
const NMS: usize = 32;
/// Astra Idea 1: learned equivalence masks. score[class][e6 present][mask] accumulates the
/// integer excess code length (Q16 bits, LUT) of the mask's proposal vs exact-6's proposal
/// (vs. no proposal when exact-6 misses), at a fixed reference weight s=2. Decays by halving.
#[derive(Clone)]
struct Adapt {
    score: Vec<i64>,
    upd: Vec<u32>,
    top: Vec<[u8; 12]>,
    explore: usize,
    probed: [u8; 16],
    np: usize,
    key: usize,
    /// undecayed cumulative savings vs exact-6 (Q16 bits), [domain: e6-hit, e6-miss][mask]
    cum: Vec<i64>,
    sel_count: Vec<u64>,
}
impl Adapt {
    fn new() -> Self {
        let mut t = [0u8; 12];
        let others: Vec<u8> = (0..NM as u8).filter(|&m| m as usize != E6).collect();
        t.copy_from_slice(&others[..12]);
        Adapt {
            score: vec![0; NCLS * 2 * NMS],
            upd: vec![0; NCLS * 2],
            top: vec![t; NCLS * 2],
            explore: 0,
            probed: [0; 16],
            np: 0,
            key: 0,
            cum: vec![0; 2 * NMS],
            sel_count: vec![0; NM],
        }
    }
    fn bytes() -> usize {
        NCLS * 2 * (NMS * 8 + 4 + 12) + 16
    }
    /// Choose the probe set (exact-6 + 12 best + 3 rotating exploration = 16) and the proposal.
    #[inline(never)]
    fn zm_propose(&mut self, w: &[u8; 12], cl: &[u16; NM], lasthit: usize) -> Option<(u16, usize)> {
        let e = (cl[E6] != NONE) as usize;
        self.key = class24(w) * 2 + e;
        let top = self.top[self.key];
        self.probed[0] = E6 as u8;
        self.probed[1..13].copy_from_slice(&top);
        let mut np = 13;
        let mut tries = 0;
        while np < 16 && tries < NM {
            if self.explore >= NM {
                self.explore = 0;
            }
            let m = self.explore as u8;
            self.explore += 1;
            tries += 1;
            if m as usize != E6 && !top.contains(&m) {
                self.probed[np] = m;
                np += 1;
            }
        }
        self.np = np;
        let sc = &self.score[self.key * NMS..self.key * NMS + NM];
        let mut best: Option<(usize, i64)> = None;
        for &m in &self.probed[..np] {
            let m = m as usize;
            if cl[m] == NONE {
                continue;
            }
            let s = if m == E6 { 0 } else { sc[m] };
            if best.map_or(true, |(_, bs)| s < bs) {
                best = Some((m, s));
            }
        }
        let (m, s) = best?;
        self.sel_count[m] += 1;
        let pred = cl[m];
        let src = if e == 1 {
            (m != E6) as usize
        } else if s < 0 {
            2
        } else {
            3
        };
        let mut agree = 0;
        for &o in &self.probed[..np] {
            if o as usize != m && cl[o as usize] == pred {
                agree += 1;
            }
        }
        let agree = agree.min(2);
        Some((pred, ((class6(w) * 3 + agree) * 4 + lasthit) * 4 + src))
    }
    /// After scoring: hc/mc/bc = Q16 cost of target if a proposal hits / misses / is absent.
    #[inline(never)]
    fn zm_learn(&mut self, t: u8, cl: &[u16; NM], hc: u32, mc: u32, bc: u32) {
        let cost = |c: u16| -> i64 {
            (if c == NONE {
                bc
            } else if c == t as u16 {
                hc
            } else {
                mc
            }) as i64
        };
        let ce6 = cost(cl[E6]);
        let dom = (cl[E6] == NONE) as usize;
        let k = self.key;
        for &m in &self.probed[..self.np] {
            let m = m as usize;
            if m == E6 {
                continue;
            }
            let ex = cost(cl[m]) - ce6;
            self.score[k * NMS + m] += ex;
            self.cum[dom * NMS + m] += ex;
        }
        self.upd[k] += 1;
        if self.upd[k] & 63 == 0 {
            // insertion sort of the 27 non-exact-6 masks by (score, id); no std sort (asm: zero imul)
            let sc = &self.score[k * NMS..k * NMS + NM];
            let mut idx = [0u8; NM - 1];
            let mut n = 0;
            for m in 0..NM as u8 {
                if m as usize == E6 {
                    continue;
                }
                let mut j = n;
                while j > 0 && (sc[idx[j - 1] as usize], idx[j - 1]) > (sc[m as usize], m) {
                    idx[j] = idx[j - 1];
                    j -= 1;
                }
                idx[j] = m;
                n += 1;
            }
            self.top[k].copy_from_slice(&idx[..12]);
        }
        if self.upd[k] & 8191 == 0 {
            for x in self.score[k * NMS..k * NMS + NM].iter_mut() {
                *x >>= 1;
            }
        }
    }
}

#[derive(Clone)]
struct Arm {
    name: String,
    head: Head,
    short: bool,
    base: Base,
}
fn arm(name: &str, head: Head, short: bool, base: Base) -> Arm {
    Arm {
        name: name.to_string(),
        head,
        short,
        base,
    }
}
fn all_arms() -> Vec<Arm> {
    let mut v = vec![
        arm("A:frozen-WB", Head::None, false, Base::WbFrozen),
        arm("A:online-WB", Head::None, false, Base::WbOnline),
    ];
    for (tag, base) in [("A", Base::WbHeads), ("B", Base::B)] {
        let n = |s: &str| format!("{}:{}", tag, s);
        if base == Base::B {
            v.push(arm(&n("base-only"), Head::None, false, base));
        } else {
            v.push(arm(&n("online-WB-heads-cap"), Head::None, false, base));
        }
        v.push(arm(&n("exact-4"), Head::Exact(0), false, base));
        v.push(arm(&n("exact-6"), Head::Exact(1), false, base));
        v.push(arm(&n("exact-8"), Head::Exact(2), false, base));
        v.push(arm(&n("exact-12"), Head::Exact(3), false, base));
        v.push(arm(&n("exact-cascade"), Head::Cascade, false, base));
        v.push(arm(&n("fixed-spaced"), Head::Fixed, false, base));
        v.push(arm(&n("adaptive-masks"), Head::Adaptive, false, base));
        v.push(arm(&n("xnor-hamming"), Head::Xnor, false, base));
        v.push(arm(&n("age<=16:cascade"), Head::Cascade, true, base));
        v.push(arm(&n("age<=16:fixed"), Head::Fixed, true, base));
        v.push(arm(&n("age<=16:adaptive"), Head::Adaptive, true, base));
        v.push(arm(&n("age<=16:xnor"), Head::Xnor, true, base));
    }
    v
}

#[derive(Clone)]
struct Inst {
    arm: Arm,
    mixer: Mixer,
    lasthit: usize,
    ad: Option<Adapt>,
    fixed: Vec<usize>,
}
impl Inst {
    fn new(a: &Arm) -> Self {
        Inst {
            arm: a.clone(),
            mixer: Mixer::new(512),
            lasthit: 0,
            ad: if a.head == Head::Adaptive {
                Some(Adapt::new())
            } else {
                None
            },
            fixed: fixed_order(),
        }
    }
    /// Deployed bytes for this arm: base + head tables + ring + mixer (+ scores).
    fn deployed_bytes(&self, env: &Env) -> usize {
        let base = match self.arm.base {
            Base::WbFrozen => env.wbf.bytes(),
            Base::WbOnline => env.wbo.bytes(),
            Base::WbHeads => env.wbh.bytes(),
            Base::B => env.bb.bytes(),
        };
        let head = match self.arm.head {
            Head::None => 0,
            Head::Xnor => Xnor::bytes() + 4096,
            h => Retrieval::bytes_for(head_masks(h).len()) + 4096,
        };
        let extra = if self.arm.head == Head::None {
            0
        } else {
            self.mixer.bytes()
        } + if self.ad.is_some() { Adapt::bytes() } else { 0 };
        base + head + extra
    }
    #[inline(never)]
    fn zm_propose(&mut self, w: &[u8; 12], ret: &Retrieval, xn: &Xnor) -> Option<(u16, usize)> {
        let cl = if self.arm.short { &ret.cs } else { &ret.cl };
        let lh = self.lasthit;
        match self.arm.head {
            Head::None => None,
            Head::Exact(m) => {
                if cl[m] == NONE {
                    None
                } else {
                    Some((cl[m], class6(w) * 4 + lh))
                }
            }
            Head::Cascade => {
                for (li, &m) in CASCADE.iter().enumerate() {
                    if cl[m] != NONE {
                        return Some((cl[m], (class6(w) * 4 + li) * 4 + lh));
                    }
                }
                None
            }
            Head::Fixed => {
                let m = *self.fixed.iter().find(|&&m| cl[m] != NONE)?;
                let pc = MASKS[m].count_ones();
                let szb = if pc >= 12 {
                    0
                } else if pc >= 8 {
                    1
                } else if pc >= 6 {
                    2
                } else {
                    3
                };
                let agree = (0..16).filter(|&o| o != m && cl[o] == cl[m]).count().min(2);
                Some((cl[m], ((class6(w) * 4 + szb) * 3 + agree) * 4 + lh))
            }
            Head::Adaptive => self.ad.as_mut().unwrap().zm_propose(w, cl, lh),
            Head::Xnor => {
                let (by, hm, ag) = if self.arm.short { xn.rs } else { xn.rl };
                if by == NONE {
                    None
                } else {
                    Some((
                        by,
                        ((class6(w) * 7 + ham_bucket(hm)) * 2 + (ag > 0) as usize) * 4 + lh,
                    ))
                }
            }
        }
    }
}

// ───────────────────────────── environment + slice runner ─────────────────────────────
#[derive(Clone)]
struct Env {
    wbf: Wb,
    wbo: Wb,
    wbh: Wb,
    bb: BaseBBox,
}
/// BaseB is large; box + clone explicitly.
struct BaseBBox(Box<BaseB>);
impl Clone for BaseBBox {
    fn clone(&self) -> Self {
        let b = &self.0;
        BaseBBox(Box::new(BaseB {
            o0: b.o0.clone(),
            o1: b.o1.clone(),
            hx: b.hx.clone(),
            tab: b.tab.clone(),
            node: b.node.clone(),
            stretch: b.stretch.clone(),
            squash: b.squash.clone(),
            h: b.h,
            w0: b.w0,
        }))
    }
}
impl std::ops::Deref for BaseBBox {
    type Target = BaseB;
    fn deref(&self) -> &BaseB {
        &self.0
    }
}
impl std::ops::DerefMut for BaseBBox {
    fn deref_mut(&mut self) -> &mut BaseB {
        &mut self.0
    }
}

const WB_CAP: usize = 10_000_000;
/// Base-A heads share one WB capped so that WB + the largest head (adaptive, 28 masks) ≤ 10 MB.
fn wb_heads_cap() -> usize {
    WB_CAP - (Retrieval::bytes_for(NM) + 4096 + 512 * (1 + NOPT * 8 + 4) + Adapt::bytes()) - 16384
}
impl Env {
    fn new() -> Self {
        let wbo = Wb::new(5, WB_CAP);
        let mut wbf = wbo.clone();
        wbf.frozen = true;
        Env {
            wbf,
            wbo,
            wbh: Wb::new(5, wb_heads_cap()),
            bb: BaseBBox(Box::new(BaseB::new())),
        }
    }
    /// Train bases on a training stream (no scoring). Frozen WB = online WB snapshot afterwards.
    fn train(&mut self, data: &[u8]) {
        let mut w = [0u8; 12];
        let mut p1 = [0u32; 8];
        for &t in data {
            self.wbo.update(&w, t);
            self.bb.zm_set_ctx(&w);
            self.bb.zm_code_byte(t, true, &mut p1);
            w.copy_within(0..11, 1);
            w[0] = t;
        }
        self.wbh = self.wbo.clone();
        self.wbh.cap_bytes = wb_heads_cap();
        self.wbf = self.wbo.clone();
        self.wbf.frozen = true;
    }
}

struct SliceOut {
    /// per inst: exact code length (bits) for positions ≥ warm
    cost: Vec<Vec<f32>>,
    /// per inst: top-1 correct (only filled where `kinds` marks value bytes)
    top1: Vec<Vec<bool>>,
    exact6_miss: Vec<bool>,
    secs: f64,
}

/// One prequential pass. For every position: predict all bases + all heads from state that has
/// seen only bytes < now, score byte `now`, THEN update bases and register continuation `now`.
/// Mixers learn only while now < learn_until. `freeze_wbf_at`: frozen WB learns online before it.
fn run_slice(
    env: &mut Env,
    insts: &mut [Inst],
    data: &[u8],
    warm: usize,
    learn_until: usize,
    freeze_wbf_at: usize,
    kinds: Option<&[u8]>,
) -> SliceOut {
    let lut = Lut::new();
    let mut act: Vec<usize> = insts.iter().flat_map(|i| head_masks(i.arm.head)).collect();
    act.sort();
    act.dedup();
    let need_x = insts.iter().any(|i| i.arm.head == Head::Xnor);
    let need = |b: Base| insts.iter().any(|i| i.arm.base == b);
    let (nf, no, nh, nb) = (
        need(Base::WbFrozen),
        need(Base::WbOnline),
        need(Base::WbHeads),
        need(Base::B),
    );
    let mut ret = Retrieval::new(act);
    let mut xn = Xnor::new(need_x);
    let mut ring = [0u8; 4096];
    let mut w = [0u8; 12];
    let (mut af, mut ao, mut ah) = (ADist::new(), ADist::new(), ADist::new());
    let mut p1 = [0u32; 8];
    for i in insts.iter_mut() {
        i.mixer.learning = learn_until > 0;
    }
    let n = data.len();
    let mut out = SliceOut {
        cost: vec![Vec::with_capacity(n - warm); insts.len()],
        top1: vec![Vec::new(); insts.len()],
        exact6_miss: Vec::with_capacity(n - warm),
        secs: 0.0,
    };
    let t0 = Instant::now();
    for (pos, &t) in data.iter().enumerate() {
        let now = pos as u32;
        if pos == learn_until {
            for i in insts.iter_mut() {
                i.mixer.learning = false;
            }
        }
        if pos == freeze_wbf_at {
            env.wbf.frozen = true;
        }
        let scored = pos >= warm;
        let is_val = kinds.map_or(false, |k| k[pos] != 255);
        // ---- predict (state has seen bytes < now only) ----
        ret.zm_probe(now, &w, &ring);
        xn.zm_probe(now, &w, &ring);
        if nf {
            af.tot = env.wbf.dist(&w, &mut af.q);
        }
        if no {
            ao.tot = env.wbo.dist(&w, &mut ao.q);
        }
        if nh {
            ah.tot = env.wbh.dist(&w, &mut ah.q);
            ah.prep();
        }
        let props: Vec<Option<(u16, usize)>> = insts
            .iter_mut()
            .map(|i| i.zm_propose(&w, &ret, &xn))
            .collect();
        // top-1 needs Base-B predictions before the byte's updates
        if is_val && scored {
            for (k, i) in insts.iter().enumerate() {
                let (pred, b) = props[k].map_or((NONE, 0), |p| p);
                let si = if pred == NONE {
                    NOFF
                } else {
                    i.mixer.choice[b] as usize
                };
                let y = match i.arm.base {
                    Base::WbFrozen => af.top1(NONE, NOFF),
                    Base::WbOnline => ao.top1(NONE, NOFF),
                    Base::WbHeads => ah.top1(pred, si),
                    Base::B => {
                        env.bb.zm_set_ctx(&w);
                        let mut node = 1usize;
                        for d in 0..8 {
                            let p = env.bb.zm_predict(node);
                            // pick the more probable bit under the mixed distribution
                            let byte_so_far = ((node as u32) << (8 - d)) as u8; // prefix bits, rest 0
                            let q1 = zm_bit_mix(p, d, byte_so_far | (1 << (7 - d)), pred, si);
                            node = (node << 1) | (q1 >= 2048) as usize;
                        }
                        (node & 255) as u8
                    }
                };
                out.top1[k].push(y == t);
            }
        }
        // ---- Base B: walk target path (records P before each node update) ----
        if nb {
            env.bb.zm_set_ctx(&w);
            env.bb.zm_code_byte(t, true, &mut p1);
        }
        // ---- score + learn ----
        for (k, i) in insts.iter_mut().enumerate() {
            let (pred, b) = props[k].map_or((NONE, 0), |p| p);
            let si = if pred == NONE {
                NOFF
            } else {
                i.mixer.choice[b] as usize
            };
            let (c, costs) = match i.arm.base {
                Base::WbFrozen => (af.exact(t, NONE, NOFF), None),
                Base::WbOnline => (ao.exact(t, NONE, NOFF), None),
                Base::WbHeads => (
                    ah.exact(t, pred, si),
                    if i.arm.head != Head::None {
                        Some(ah.costs(&lut, t, pred))
                    } else {
                        None
                    },
                ),
                Base::B => (
                    bexact(&p1, t, pred, si),
                    if i.arm.head != Head::None {
                        Some(zm_bcosts(&lut, &p1, t, pred))
                    } else {
                        None
                    },
                ),
            };
            if scored {
                out.cost[k].push(c as f32);
            }
            if let Some(cs) = costs {
                if pred != NONE {
                    i.mixer.zm_learn(b, &cs);
                    // hit streak 0..3 (bucket feature)
                    i.lasthit = if pred == t as u16 {
                        (i.lasthit + 1).min(3)
                    } else {
                        0
                    };
                }
            }
            if let Some(ad) = i.ad.as_mut() {
                // reference hit / miss / absent costs at s=2 (index 1)
                let (hc, mc, bc) = match i.arm.base {
                    Base::B => {
                        let h = zm_bcosts(&lut, &p1, t, t as u16)[1];
                        let m = zm_bcosts(&lut, &p1, t, (t ^ 0x80) as u16)[1];
                        let b = zm_bcosts(&lut, &p1, t, NONE)[NOFF];
                        (h, m, b)
                    }
                    _ => {
                        let h = ah.costs(&lut, t, t as u16)[1];
                        let m = ah.costs(&lut, t, (t ^ 0x80) as u16)[1];
                        (h, m, ah.costs(&lut, t, NONE)[NOFF])
                    }
                };
                let cl = if i.arm.short { &ret.cs } else { &ret.cl };
                ad.zm_learn(t, cl, hc, mc, bc);
            }
        }
        if scored {
            out.exact6_miss.push(ret.cl[E6] == NONE);
        }
        // ---- update (only now that byte `now` has been scored) ----
        if no {
            env.wbo.update(&w, t);
        }
        if nh {
            env.wbh.update(&w, t);
        }
        if nf {
            env.wbf.update(&w, t);
        }
        ring[(now & 4095) as usize] = t;
        ret.zm_register(now);
        xn.zm_register(now);
        w.copy_within(0..11, 1);
        w[0] = t;
    }
    out.secs = t0.elapsed().as_secs_f64();
    out
}

// ───────────────────────────── reporting ─────────────────────────────
fn diff(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}
fn idx_of(insts: &[Inst], name: &str) -> usize {
    insts
        .iter()
        .position(|i| i.arm.name == name)
        .unwrap_or_else(|| panic!("no arm {name}"))
}
/// Best exact-copy arm (individual lengths + cascade) per base, chosen on a tuning cost table.
fn best_exact(insts: &[Inst], cost: &[Vec<f32>], range: (usize, usize), base: Base) -> usize {
    let mut best = (f64::MAX, 0);
    for (k, i) in insts.iter().enumerate() {
        if i.arm.base == base
            && !i.arm.short
            && matches!(i.arm.head, Head::Exact(_) | Head::Cascade)
        {
            let m = mean_sel(&cost[k][range.0..range.1], None);
            if m < best.0 {
                best = (m, k);
            }
        }
    }
    best.1
}

/// Print main table + (optionally) CIs + gate summary over out-index range [lo, hi).
fn report(
    title: &str,
    insts: &[Inst],
    env: &Env,
    out: &SliceOut,
    lo: usize,
    hi: usize,
    bex: [usize; 2],
    with_ci: bool,
    gate_name: &str,
) -> Vec<(String, f64, f64, f64)> {
    let sel = &out.exact6_miss[lo..hi];
    let nmiss = sel.iter().filter(|&&x| x).count();
    println!(
        "\n=== {title}: {} scored bytes, exact6_miss = {} ({:.1}%) ===",
        hi - lo,
        nmiss,
        100.0 * nmiss as f64 / (hi - lo) as f64
    );
    println!(
        "{:<24} {:>6} {:>11} {:>9} {:>11}",
        "arm", "probes", "bytes", "BPB", "BPB@e6miss"
    );
    let bpb: Vec<f64> = (0..insts.len())
        .map(|k| mean_sel(&out.cost[k][lo..hi], None))
        .collect();
    for (k, i) in insts.iter().enumerate() {
        let bm = mean_sel(&out.cost[k][lo..hi], Some(sel));
        println!(
            "{:<24} {:>6} {:>11} {:>9.4} {:>11.4}",
            i.arm.name,
            head_probes(i.arm.head),
            i.deployed_bytes(env),
            bpb[k],
            bm
        );
        println!(
            "[PARSEABLE] set={gate_name} arm={} bpb={:.5} bpb_e6miss={:.5} bytes={} probes={}",
            i.arm.name,
            bpb[k],
            bm,
            i.deployed_bytes(env),
            head_probes(i.arm.head)
        );
    }
    let kf = idx_of(insts, "A:frozen-WB");
    let ko = idx_of(insts, "A:online-WB");
    let wb_best = if bpb[kf] <= bpb[ko] { kf } else { ko };
    println!(
        "better WB comparator = {} ({:.4}); best exact (picked on tuning) A = {} B = {}",
        insts[wb_best].arm.name, bpb[wb_best], insts[bex[0]].arm.name, insts[bex[1]].arm.name
    );
    let mut gates = vec![];
    if with_ci {
        println!(
            "{:<24} {:<16} {:<7} {:>6} {:>9} {:>20}",
            "arm (A−ref; <0 = arm better)", "ref", "subset", "block", "mean", "95% CI"
        );
        for (k, i) in insts.iter().enumerate() {
            if i.arm.head == Head::None {
                continue;
            }
            let be = bex[(i.arm.base == Base::B) as usize];
            for (rname, r) in [
                ("online-WB", ko),
                ("better-WB", wb_best),
                ("best-exact", be),
            ] {
                if r == k {
                    continue;
                }
                let d = diff(&out.cost[k][lo..hi], &out.cost[r][lo..hi]);
                for (sname, s) in [("all", None), ("e6miss", Some(sel))] {
                    for block in [500usize, 4096] {
                        let (m, l, h, _) = paired_ci(&d, s, block, 1000, 7 + block as u64);
                        println!(
                            "{:<24} {:<16} {:<7} {:>6} {:>+9.4} [{:+.4}, {:+.4}]",
                            i.arm.name, rname, sname, block, m, l, h
                        );
                        println!("[PARSEABLE] set={gate_name} ci arm={} ref={rname} subset={sname} block={block} mean={m:.5} lo={l:.5} hi={h:.5}", i.arm.name);
                    }
                }
            }
            // gate record: gain vs better WB, gain vs best exact, e6miss CI upper bound (vs best exact, 4096B)
            let gwb = bpb[wb_best] - bpb[k];
            let gex = bpb[be] - bpb[k];
            let d = diff(&out.cost[k][lo..hi], &out.cost[be][lo..hi]);
            let (_, _, h500, _) = paired_ci(&d, Some(sel), 500, 1000, 507);
            let (_, _, h4k, _) = paired_ci(&d, Some(sel), 4096, 1000, 4103);
            gates.push((i.arm.name.clone(), gwb, gex, h500.max(h4k)));
        }
        println!("--- gate inputs ({gate_name}): gain_vs_betterWB ≥ 0.15, gain_vs_bestExact ≥ 0.03, e6miss CI(arm−exact) hi < 0 ---");
        for (n, gwb, gex, hi) in &gates {
            let pass = *gwb >= 0.15 && *gex >= 0.03 && *hi < 0.0;
            println!(
                "{:<24} gain_vs_WB={:+.4} gain_vs_exact={:+.4} e6miss_CI_hi={:+.4} -> {}",
                n,
                gwb,
                gex,
                hi,
                if pass { "PASS" } else { "fail" }
            );
        }
    }
    gates
}

fn print_top_masks(label: &str, insts: &[Inst]) {
    for i in insts.iter() {
        if let Some(ad) = &i.ad {
            let tot: Vec<(i64, usize)> = (0..NM)
                .filter(|&m| m != E6)
                .map(|m| (ad.cum[m] + ad.cum[NMS + m], m))
                .collect();
            let mut s = tot.clone();
            s.sort();
            println!("\n--- {label} {}: top-5 learned masks (cumulative savings vs exact-6; pattern oldest→newest, x=kept) ---", i.arm.name);
            for &(v, m) in s.iter().take(5) {
                println!(
                    "  {} (0x{:03X}) saved {:>10.1} bits [e6-hit {:>+10.1}, e6-miss {:>+10.1}] selected {} times",
                    mask_str(MASKS[m]), MASKS[m], -(v as f64) / 65536.0, -(ad.cum[m] as f64) / 65536.0, -(ad.cum[NMS + m] as f64) / 65536.0, ad.sel_count[m]
                );
                println!(
                    "[PARSEABLE] topmask set={label} arm={} mask={} saved_bits={:.1}",
                    i.arm.name,
                    mask_str(MASKS[m]),
                    -(v as f64) / 65536.0
                );
            }
            println!("  exact-6 selected {} times", ad.sel_count[E6]);
        }
    }
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn cmd_text8(path: &str) {
    let data = read(path);
    assert_eq!(data.len(), 100_000_000, "text8 must be 100,000,000 bytes");
    let mut env = Env::new();
    let t0 = Instant::now();
    env.train(&data[..10_000_000]);
    println!("trained bases on text8[0..10M] in {:.1}s: WB bytes {} (ctx {}, ent {}), BaseB bytes {}, WB-heads cap {}", t0.elapsed().as_secs_f64(), env.wbo.bytes(), env.wbo.ctxs, env.wbo.ents, env.bb.bytes(), wb_heads_cap());
    let arms = all_arms();
    let mut insts: Vec<Inst> = arms.iter().map(Inst::new).collect();
    let mut e = env.clone();
    let val = run_slice(
        &mut e,
        &mut insts,
        &data[90_000_000..90_100_000],
        128,
        usize::MAX,
        0,
        None,
    );
    let nv = val.cost[0].len();
    let bex = [
        best_exact(&insts, &val.cost, (0, nv), Base::WbHeads),
        best_exact(&insts, &val.cost, (0, nv), Base::B),
    ];
    report(
        "text8 VAL [90M,90.1M) (mixers learn here)",
        &insts,
        &e,
        &val,
        0,
        nv,
        bex,
        false,
        "text8_val",
    );
    print_top_masks("text8-val", &insts);
    for (name, a, b) in [
        (
            "text8 TEST-hist [95M,95.1M)",
            95_000_000usize,
            95_100_000usize,
        ),
        ("text8 CONFIRM [96M,97M)", 96_000_000, 97_000_000),
    ] {
        let mut e = env.clone();
        let mut ins = insts.clone();
        for i in ins.iter_mut() {
            i.lasthit = 0;
        }
        let out = run_slice(&mut e, &mut ins, &data[a..b], 128, 0, 0, None);
        let n = out.cost[0].len();
        let tag = if a == 95_000_000 {
            "text8_test"
        } else {
            "text8_confirm"
        };
        report(name, &ins, &e, &out, 0, n, bex, true, tag);
        println!("slice wall time (all arms in one pass): {:.1}s", out.secs);
        if a == 96_000_000 {
            print_top_masks("text8-confirm", &ins);
        }
    }
}

fn cmd_python(path: &str) {
    let data = read(path);
    assert_eq!(data.len(), 200_000, "python stream must be 200,000 bytes");
    let mut env = Env::new();
    env.wbf.frozen = false; // frozen WB = WB trained on the first 50 KB, then frozen
    let mut insts: Vec<Inst> = all_arms().iter().map(Inst::new).collect();
    let out = run_slice(&mut env, &mut insts, &data, 128, 50_000, 50_000, None);
    let split = 50_000 - 128;
    let n = out.cost[0].len();
    let bex = [
        best_exact(&insts, &out.cost, (0, split), Base::WbHeads),
        best_exact(&insts, &out.cost, (0, split), Base::B),
    ];
    report(
        "python TUNE [128,50K)",
        &insts,
        &env,
        &out,
        0,
        split,
        bex,
        false,
        "py_tune",
    );
    report(
        "python CONFIRM [50K,200K)",
        &insts,
        &env,
        &out,
        split,
        n,
        bex,
        true,
        "py_confirm",
    );
    print_top_masks("python", &insts);
}

/// Deterministic noisy key-value stream: 16-byte records = 12-byte key + 4 value bytes.
/// Records are either a store (fresh random key/value) or a query re-emitting the store record
/// exactly lag ∈ {64, 512, 2048} bytes earlier; 50% of queries flip 1 random key byte.
/// kinds[pos] = 255 for non-value bytes, else lag_idx*2 + corrupted for query value bytes.
fn gen_synth(nrec: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let mut r = Rng::new(seed);
    let lags = [64usize, 512, 2048];
    let mut recs: Vec<([u8; 12], [u8; 4], bool)> = Vec::with_capacity(nrec);
    let (mut data, mut kinds) = (Vec::with_capacity(nrec * 16), Vec::with_capacity(nrec * 16));
    for i in 0..nrec {
        let li = r.below(3) as usize;
        let back = lags[li] / 16;
        let want_q = r.below(2) == 0;
        if want_q && i >= back && recs[i - back].2 {
            let (mut key, val, _) = recs[i - back];
            let corrupt = r.below(2) == 0;
            if corrupt {
                key[r.below(12) as usize] ^= 1 + r.below(255) as u8;
            }
            data.extend_from_slice(&key);
            data.extend_from_slice(&val);
            kinds.extend_from_slice(&[255; 12]);
            kinds.extend_from_slice(&[(li * 2 + corrupt as usize) as u8; 4]);
            recs.push((key, val, false));
        } else {
            let mut key = [0u8; 12];
            let mut val = [0u8; 4];
            key.iter_mut().for_each(|b| *b = r.next() as u8);
            val.iter_mut().for_each(|b| *b = r.next() as u8);
            data.extend_from_slice(&key);
            data.extend_from_slice(&val);
            kinds.extend_from_slice(&[255; 16]);
            recs.push((key, val, true));
        }
    }
    (data, kinds)
}

fn cmd_synth() {
    for online in [false, true] {
        synth_once(online);
    }
}
/// `online=false`: protocol mode, mixers tune on the first 30% then freeze.
/// `online=true`: mixers keep learning prequentially (score-before-update) over the whole stream.
fn synth_once(online: bool) {
    let (data, kinds) = gen_synth(40_000, 42);
    let n = data.len();
    let learn = n * 3 / 10;
    let mode = if online {
        "ONLINE mixer"
    } else {
        "FROZEN mixer (tuned on first 30%)"
    };
    println!(
        "\n##### synthetic KV, {mode}: {} bytes, {} value bytes; scored [{learn},{n}) #####",
        n,
        kinds.iter().filter(|&&k| k != 255).count()
    );
    let mut env = Env::new();
    env.wbf.frozen = false;
    let mut insts: Vec<Inst> = all_arms().iter().map(Inst::new).collect();
    let out = run_slice(
        &mut env,
        &mut insts,
        &data,
        128,
        if online { usize::MAX } else { learn },
        learn,
        Some(&kinds),
    );
    let lagn = ["64", "512", "2048"];
    println!(
        "\n{:<24} {:>8}  {}",
        "arm", "BPB(all)", "value top-1 % / value BPB  [lag clean | lag 1-byte-corrupt]"
    );
    let mut gate_rows = vec![];
    for (k, i) in insts.iter().enumerate() {
        let mut acc = [[(0usize, 0usize, 0f64); 2]; 3];
        let mut vi = 0;
        for pos in 128..n {
            if kinds[pos] == 255 {
                continue;
            }
            let ok = out.top1[k][vi];
            vi += 1;
            if pos < learn {
                continue;
            }
            let (li, c) = ((kinds[pos] / 2) as usize, (kinds[pos] & 1) as usize);
            acc[li][c].0 += ok as usize;
            acc[li][c].1 += 1;
            acc[li][c].2 += out.cost[k][pos - 128] as f64;
        }
        let all = mean_sel(&out.cost[k][learn - 128..], None);
        let mut s = String::new();
        for li in 0..3 {
            for c in 0..2 {
                let (h, t, b) = acc[li][c];
                s += &format!(
                    "{}{}: {:5.1}%/{:.2}  ",
                    lagn[li],
                    if c == 1 { "c" } else { "" },
                    100.0 * h as f64 / t.max(1) as f64,
                    b / t.max(1) as f64
                );
                println!("[PARSEABLE] synth online={online} arm={} lag={} corrupt={} top1={:.4} vbpb={:.4} n={}", i.arm.name, lagn[li], c, h as f64 / t.max(1) as f64, b / t.max(1) as f64, t);
            }
        }
        println!("{:<24} {:>8.4}  {}", i.arm.name, all, s);
        gate_rows.push((i.arm.name.clone(), acc));
    }
    // gate: clean ≥ 90% at every lag AND corrupted accuracy > best exact-copy (same base)
    println!("\n--- synthetic gate: clean ≥ 90% at 64/512/2048 AND corrupt acc > best exact (same base) ---");
    for base in ["A:", "B:"] {
        let best_ex_c = gate_rows
            .iter()
            .filter(|(n, _)| n.starts_with(base) && (n.contains("exact")))
            .map(|(_, a)| {
                (0..3).map(|l| a[l][1].0).sum::<usize>() as f64
                    / (0..3).map(|l| a[l][1].1).sum::<usize>().max(1) as f64
            })
            .fold(0.0, f64::max);
        for (nme, a) in gate_rows.iter().filter(|(n, _)| {
            n.starts_with(base)
                && !n.contains("exact")
                && !n.contains("age<=16")
                && !n.contains("WB")
                && !n.contains("base-only")
        }) {
            let clean_ok = (0..3).all(|l| a[l][0].0 as f64 >= 0.9 * a[l][0].1 as f64);
            let cacc = (0..3).map(|l| a[l][1].0).sum::<usize>() as f64
                / (0..3).map(|l| a[l][1].1).sum::<usize>().max(1) as f64;
            println!(
                "{:<24} clean≥90% all lags: {}  corrupt acc {:.1}% vs best exact {:.1}% -> {}",
                nme,
                clean_ok,
                100.0 * cacc,
                100.0 * best_ex_c,
                if clean_ok && cacc > best_ex_c {
                    "PASS"
                } else {
                    "fail"
                }
            );
        }
    }
}

fn cmd_timing(path: &str) {
    let data = read(path);
    let mut env = Env::new();
    env.train(&data[..10_000_000]);
    let slice = &data[96_000_000..96_200_000];
    println!("single-arm end-to-end timing on text8[96M,96.2M) (200 KB, mixers learn first 50 KB), single core, batch 1");
    for a in all_arms() {
        let mut e = env.clone();
        let mut ins = vec![Inst::new(&a)];
        let out = run_slice(&mut e, &mut ins, slice, 128, 50_000, 0, None);
        let us = out.secs * 1e6 / slice.len() as f64;
        println!(
            "{:<24} {:>8.3} µs/byte  (BPB {:.4})",
            a.name,
            us,
            mean_sel(&out.cost[0], None)
        );
        println!("[PARSEABLE] timing arm={} us_per_byte={:.4}", a.name, us);
    }
}

// ───────────────────────────── Part 2: MDL state-splitting automaton ─────────────────────────────
/// text8 symbol map: ' ' → 0, 'a'..'z' → 1..26.
fn sym27(b: u8) -> usize {
    if b == b' ' {
        0
    } else {
        (b - b'a' + 1) as usize
    }
}
const LEAF: u16 = u16::MAX;
const NPRED: usize = 313;
const NCAND: usize = 16;
const NSLOT: usize = 64;
/// Bytes of one node in the shared sparse accounting (key/transition 4 + n 4 + predicate 2 + 5/entry).
fn node_bytes(distinct: usize) -> usize {
    10 + 5 * distinct
}

#[derive(Clone)]
#[allow(dead_code)]
struct MNode {
    cnt: [u32; 27],
    n: u32,
    distinct: u32,
    pred: u16,
    child: [u32; 2],
    parent: u32,
    sav: f64,
    visits: u32,
    win: u32,
    slot: u32,
    tried: u16,
    alive: bool,
    base: u16,
}
impl MNode {
    fn new(parent: u32, base: u16) -> Self {
        MNode {
            cnt: [0; 27],
            n: 0,
            distinct: 0,
            pred: LEAF,
            child: [0; 2],
            parent,
            sav: 0.0,
            visits: 0,
            win: 0,
            slot: u32::MAX,
            tried: 0,
            alive: true,
            base,
        }
    }
}
#[derive(Clone)]
struct Shadow {
    node: u32,
    cands: [u16; NCAND],
    cnt: Vec<[[u32; 27]; 2]>,
    nn: Vec<[(u32, u32); 2]>, // (n, distinct)
    sav: [f64; NCAND],
    visits: u32,
}

/// History features for predicates.
#[derive(Clone, Copy, Default)]
struct Feat {
    h: [u8; 16],
    cur_len: u8,
    prev_len: u8,
    prev_last: u8,
}
impl Feat {
    fn push(&mut self, s: u8) {
        if s == 0 {
            if self.cur_len > 0 {
                self.prev_len = self.cur_len;
                self.prev_last = self.h[0];
            }
            self.cur_len = 0;
        } else {
            self.cur_len = self.cur_len.saturating_add(1);
        }
        self.h.copy_within(0..15, 1);
        self.h[0] = s;
    }
    /// predicates: 0..270 h[d−1]==c (d=3..12); 270..297 prev word's last letter == c;
    /// 297..305 current word length ≥ L; 305..313 previous word length ≥ L.
    fn eval(&self, p: u16) -> usize {
        let p = p as usize;
        (match p {
            0..=269 => self.h[2 + p / 27] as usize == p % 27,
            270..=296 => self.prev_last as usize == p - 270,
            297..=304 => self.cur_len as usize >= 1 + p - 297,
            _ => self.prev_len as usize >= 1 + p - 305,
        }) as usize
    }
}
fn pred_kind(p: u16) -> &'static str {
    match p {
        0..=269 => "byte@d==c",
        270..=296 => "prevword-last==c",
        297..=304 => "curword-len>=L",
        _ => "prevword-len>=L",
    }
}
fn pred_str(p: u16) -> String {
    let c = |x: usize| {
        if x == 0 {
            '_'
        } else {
            (b'a' + x as u8 - 1) as char
        }
    };
    match p as usize {
        p @ 0..=269 => format!("byte[-{}]=='{}'", 3 + p / 27, c(p % 27)),
        p @ 270..=296 => format!("prevword ends '{}'", c(p - 270)),
        p @ 297..=304 => format!("curword len>={}", 1 + p - 297),
        p => format!("prevword len>={}", 1 + p - 305),
    }
}

#[inline]
fn wb_step(p: f64, cnt: u32, n: u32, distinct: u32) -> f64 {
    if n == 0 {
        p
    } else {
        (cnt as f64 + distinct as f64 * p) / (n + distinct) as f64
    }
}

struct Mdl {
    nodes: Vec<MNode>,
    free: Vec<u32>,
    slots: Vec<Option<Shadow>>,
    budget: usize,
    bytes: usize,
    promoted: usize,
    recycled: usize,
    learning: bool,
    promo_kind: HashMap<u16, usize>,
    expiry: u32,
    /// MDL charge in bits per added deployed byte (8 = literal byte cost)
    charge: f64,
}
impl Mdl {
    fn new(budget: usize) -> Self {
        let mut nodes = vec![MNode::new(u32::MAX, 0)];
        for _ in 0..27 {
            nodes.push(MNode::new(0, 0));
        }
        for b in 0..729u16 {
            nodes.push(MNode::new(1 + (b % 27) as u32, b));
        }
        let bytes =
            nodes.len() * node_bytes(0) + NSLOT * (NCAND * 2 * (27 * 4 + 8) + 4 + NCAND * 2);
        Mdl {
            nodes,
            free: vec![],
            slots: vec![None; NSLOT],
            budget,
            bytes,
            promoted: 0,
            recycled: 0,
            learning: true,
            promo_kind: HashMap::new(),
            expiry: env_or("MDL_EXPIRY", 30_000.0) as u32,
            charge: env_or("MDL_CHARGE", 8.0),
        }
    }
    /// Deployed (frozen) bytes: nodes only (shadow pool is training scaffolding).
    fn deployed_bytes(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.alive)
            .map(|n| node_bytes(n.distinct as usize))
            .sum()
    }
    fn path(&self, f: &Feat, out: &mut Vec<u32>) {
        out.clear();
        out.push(0);
        out.push(1 + f.h[0] as u32);
        let mut nd = 28 + (f.h[1] as u32) * 27 + f.h[0] as u32;
        out.push(nd);
        while self.nodes[nd as usize].pred != LEAF {
            let b = f.eval(self.nodes[nd as usize].pred);
            nd = self.nodes[nd as usize].child[b];
            out.push(nd);
        }
    }
    /// Returns P(y) and fills ps with the WB recursion value after each path node.
    fn prob(&self, path: &[u32], y: usize, ps: &mut Vec<f64>) -> f64 {
        ps.clear();
        let mut p = 1.0 / 27.0;
        for &nd in path {
            let n = &self.nodes[nd as usize];
            p = wb_step(p, n.cnt[y], n.n, n.distinct);
            ps.push(p);
        }
        p
    }
    fn count(&mut self, nd: usize, y: usize) {
        let n = &mut self.nodes[nd];
        if n.cnt[y] == 0 {
            if self.bytes + 5 > self.budget {
                return;
            }
            n.distinct += 1;
            self.bytes += 5;
        }
        n.cnt[y] += 1;
        n.n += 1;
    }
    fn alloc(&mut self, parent: u32, base: u16) -> u32 {
        let nn = MNode::new(parent, base);
        if let Some(i) = self.free.pop() {
            self.nodes[i as usize] = nn;
            i
        } else {
            self.nodes.push(nn);
            (self.nodes.len() - 1) as u32
        }
    }
    /// One training step (prequential): returns code length (bits) of y.
    fn step(&mut self, f: &Feat, y: usize, path: &mut Vec<u32>, ps: &mut Vec<f64>) -> f64 {
        self.path(f, path);
        let p = self.prob(path, y, ps);
        let cost = -p.log2();
        if !self.learning {
            return cost;
        }
        // realized savings of internal nodes (child level vs node level), with recycling
        for i in 2..path.len() - 1 {
            let nd = path[i] as usize;
            if self.nodes[nd].pred == LEAF {
                continue;
            }
            self.nodes[nd].sav += (ps[i + 1] / ps[i]).log2();
            self.nodes[nd].win += 1;
            if self.nodes[nd].win >= 4096 {
                self.nodes[nd].win = 0;
                let [c0, c1] = self.nodes[nd].child;
                let kids_leaf =
                    self.nodes[c0 as usize].pred == LEAF && self.nodes[c1 as usize].pred == LEAF;
                if self.nodes[nd].sav < 0.0 && kids_leaf {
                    self.collapse(nd);
                    break; // path changed
                }
                self.nodes[nd].sav *= 0.5;
            }
        }
        let leaf = *path.last().unwrap() as usize;
        // shadow-test candidate splits at the leaf
        if self.nodes[leaf].alive
            && self.nodes[leaf].pred == LEAF
            && self.nodes[leaf].slot != u32::MAX
        {
            let si = self.nodes[leaf].slot as usize;
            let mut promote: Option<usize> = None;
            {
                let sh = self.slots[si].as_mut().unwrap();
                sh.visits += 1;
                for j in 0..NCAND {
                    let b = f.eval(sh.cands[j]);
                    let (n, d) = sh.nn[j][b];
                    let pc = wb_step(p, sh.cnt[j][b][y], n, d);
                    sh.sav[j] += (pc / p).log2();
                    if sh.cnt[j][b][y] == 0 {
                        sh.nn[j][b].1 += 1;
                    }
                    sh.cnt[j][b][y] += 1;
                    sh.nn[j][b].0 += 1;
                }
                let (bj, bs) = (0..NCAND)
                    .map(|j| (j, sh.sav[j]))
                    .fold((0, f64::MIN), |a, x| if x.1 > a.1 { x } else { a });
                let add = 2 * node_bytes(0) + 5 * (sh.nn[bj][0].1 + sh.nn[bj][1].1) as usize;
                if bs >= self.charge * add as f64 && self.bytes + add <= self.budget {
                    promote = Some(bj);
                }
            }
            if let Some(j) = promote {
                self.promote(leaf, si, j);
            } else if self.slots[si].as_ref().unwrap().visits >= self.expiry {
                self.slots[si] = None;
                self.nodes[leaf].slot = u32::MAX;
                self.nodes[leaf].tried += 1;
            }
        }
        for &nd in path.iter() {
            if self.nodes[nd as usize].alive {
                self.count(nd as usize, y);
            }
        }
        let ln = &mut self.nodes[leaf];
        ln.visits += 1;
        if ln.alive
            && ln.pred == LEAF
            && ln.slot == u32::MAX
            && ln.visits >= 256
            && (ln.tried as usize) * NCAND < NPRED
        {
            if let Some(si) = self.slots.iter().position(|s| s.is_none()) {
                let off = (ln.tried as usize * NCAND + ln.base as usize * 7) % NPRED;
                let mut cands = [0u16; NCAND];
                for (k, c) in cands.iter_mut().enumerate() {
                    *c = ((off + k) % NPRED) as u16;
                }
                ln.slot = si as u32;
                self.slots[si] = Some(Shadow {
                    node: leaf as u32,
                    cands,
                    cnt: vec![[[0; 27]; 2]; NCAND],
                    nn: vec![[(0, 0); 2]; NCAND],
                    sav: [0.0; NCAND],
                    visits: 0,
                });
            }
        }
        cost
    }
    fn promote(&mut self, leaf: usize, si: usize, j: usize) {
        let sh = self.slots[si].take().unwrap();
        debug_assert_eq!(sh.node as usize, leaf);
        let base = self.nodes[leaf].base;
        let mut kids = [0u32; 2];
        for b in 0..2 {
            let c = self.alloc(leaf as u32, base);
            let nd = &mut self.nodes[c as usize];
            nd.cnt = sh.cnt[j][b];
            nd.n = sh.nn[j][b].0;
            nd.distinct = sh.nn[j][b].1;
            self.bytes += node_bytes(nd.distinct as usize);
            kids[b] = c;
        }
        let ln = &mut self.nodes[leaf];
        ln.pred = sh.cands[j];
        ln.child = kids;
        ln.slot = u32::MAX;
        ln.sav = 0.0;
        ln.win = 0;
        self.promoted += 1;
        *self.promo_kind.entry(sh.cands[j]).or_default() += 1;
    }
    fn collapse(&mut self, nd: usize) {
        for b in 0..2 {
            let c = self.nodes[nd].child[b] as usize;
            if self.nodes[c].slot != u32::MAX {
                self.slots[self.nodes[c].slot as usize] = None;
            }
            self.bytes -= node_bytes(self.nodes[c].distinct as usize);
            self.nodes[c].alive = false;
            self.free.push(c as u32);
        }
        let n = &mut self.nodes[nd];
        n.pred = LEAF;
        n.sav = 0.0;
        n.tried += 1;
        self.recycled += 1;
    }
}

/// Equal-byte comparator: WB suffix tree over 27 symbols, orders 0..K, pruned (suffix-closed,
/// by min_count) to ≤ budget bytes under the same node_bytes accounting.
struct SufTree {
    k: usize,
    maps: Vec<HashMap<u64, ([u32; 27], u32, u32)>>,
}
impl SufTree {
    fn train(k: usize, syms: &[u8]) -> Self {
        let mut maps: Vec<HashMap<u64, ([u32; 27], u32, u32)>> =
            (0..=k).map(|_| HashMap::new()).collect();
        let mut key = 0u64;
        for (i, &s) in syms.iter().enumerate() {
            for o in 0..=k.min(i) {
                let kk = key & ((1u64 << (5 * o)) - 1);
                let e = maps[o].entry(kk).or_insert(([0; 27], 0, 0));
                if e.0[s as usize] == 0 {
                    e.2 += 1;
                }
                e.0[s as usize] += 1;
                e.1 += 1;
            }
            key = (key << 5) | s as u64;
        }
        SufTree { k, maps }
    }
    fn bytes_at(&self, minc: u32) -> usize {
        self.maps
            .iter()
            .enumerate()
            .map(|(o, m)| {
                m.values()
                    .filter(|e| o <= 2 || e.1 >= minc)
                    .map(|e| node_bytes(e.2 as usize))
                    .sum::<usize>()
            })
            .sum()
    }
    fn prune_to(&mut self, budget: usize) -> u32 {
        let (mut lo, mut hi) = (1u32, 1 << 24);
        if self.bytes_at(1) <= budget {
            return 1;
        }
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.bytes_at(mid) <= budget {
                hi = mid
            } else {
                lo = mid + 1
            }
        }
        for (o, m) in self.maps.iter_mut().enumerate() {
            if o > 2 {
                m.retain(|_, e| e.1 >= lo);
            }
        }
        lo
    }
    fn costs(&self, syms: &[u8], warm: usize) -> Vec<f32> {
        let mut key = 0u64;
        let mut out = vec![];
        for (i, &s) in syms.iter().enumerate() {
            let mut p = 1.0 / 27.0;
            for o in 0..=self.k.min(i) {
                if let Some(e) = self.maps[o].get(&(key & ((1u64 << (5 * o)) - 1))) {
                    p = wb_step(p, e.0[s as usize], e.1, e.2);
                }
            }
            if i >= warm {
                out.push(-p.log2() as f32);
            }
            key = (key << 5) | s as u64;
        }
        out
    }
}

fn mdl_costs(m: &mut Mdl, syms: &[u8], warm: usize) -> Vec<f32> {
    let mut f = Feat::default();
    let (mut path, mut ps) = (vec![], vec![]);
    let mut out = vec![];
    for (i, &s) in syms.iter().enumerate() {
        let c = m.step(&f, s as usize, &mut path, &mut ps);
        if i >= warm {
            out.push(c as f32);
        }
        f.push(s);
    }
    out
}

fn env_or(k: &str, d: f64) -> f64 {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn cmd_mdl(path: &str) {
    let data = read(path);
    assert_eq!(data.len(), 100_000_000);
    let syms: Vec<u8> = data.iter().map(|&b| sym27(b) as u8).collect();
    let budget = 2_000_000;
    let t0 = Instant::now();
    let mut m = Mdl::new(budget);
    println!(
        "MDL params: charge {} bits/byte, shadow expiry {} visits, {} slots x {} candidates",
        m.charge, m.expiry, NSLOT, NCAND
    );
    let tr = mdl_costs(&mut m, &syms[..10_000_000], 0);
    println!(
        "MDL automaton trained on text8[0..10M] in {:.1}s: train prequential BPB {:.4}",
        t0.elapsed().as_secs_f64(),
        mean_sel(&tr, None)
    );
    let live_splits = m.nodes.iter().filter(|n| n.alive && n.pred != LEAF).count();
    let live = m.nodes.iter().filter(|n| n.alive).count();
    println!("states: live {} (base 757 = 1+27+729), live splits {}, promoted {}, recycled {}, deployed bytes {}", live, live_splits, m.promoted, m.recycled, m.deployed_bytes());
    // predicate reuse across base states
    let mut by_pred: HashMap<u16, Vec<u16>> = HashMap::new();
    let mut by_kind: HashMap<&str, usize> = HashMap::new();
    for n in m.nodes.iter().filter(|n| n.alive && n.pred != LEAF) {
        by_pred.entry(n.pred).or_default().push(n.base);
        *by_kind.entry(pred_kind(n.pred)).or_default() += 1;
    }
    let mut v: Vec<(usize, u16)> = by_pred
        .iter()
        .map(|(p, b)| {
            let mut b = b.clone();
            b.sort();
            b.dedup();
            (b.len(), *p)
        })
        .collect();
    v.sort_by(|a, b| b.cmp(a));
    println!("live splits by predicate kind: {:?}", by_kind);
    println!("distinct predicates in live splits: {}; top predicates by #distinct base states using them:", by_pred.len());
    for (nb, p) in v.iter().take(10) {
        println!("  {:<22} used in {:>4} base states", pred_str(*p), nb);
    }
    let dep = m.deployed_bytes();
    m.learning = false;
    // frozen evaluation (no updates, no splits) on val and confirm
    let val = mdl_costs(&mut m, &syms[90_000_000..90_100_000], 128);
    let conf = mdl_costs(&mut m, &syms[96_000_000..97_000_000], 128);
    // order-2-only control (no splits) with same counting
    let mut m0 = Mdl::new(budget);
    m0.slots.clear(); // no shadowing → never splits
    let _ = mdl_costs(&mut m0, &syms[..10_000_000], 0);
    m0.learning = false;
    let conf0 = mdl_costs(&mut m0, &syms[96_000_000..97_000_000], 128);
    println!("\nfrozen eval  MDL automaton: val {:.4}  confirm {:.4}   (order-2 base, no splits: confirm {:.4})", mean_sel(&val, None), mean_sel(&conf, None), mean_sel(&conf0, None));
    println!("[PARSEABLE] mdl val={:.5} confirm={:.5} order2={:.5} bytes={} promoted={} recycled={} live_splits={}", mean_sel(&val, None), mean_sel(&conf, None), mean_sel(&conf0, None), dep, m.promoted, m.recycled, live_splits);
    let mut best: Option<(f64, usize, Vec<f32>)> = None;
    for k in [3usize, 4, 5] {
        let mut st = SufTree::train(k, &syms[..10_000_000]);
        let minc = st.prune_to(dep);
        let b = st.bytes_at(minc);
        let v = st.costs(&syms[90_000_000..90_100_000], 128);
        let c = st.costs(&syms[96_000_000..97_000_000], 128);
        println!(
            "suffix tree order-{k} @ ≤{dep} B (min_count {minc}, {b} B): val {:.4} confirm {:.4}",
            mean_sel(&v, None),
            mean_sel(&c, None)
        );
        println!(
            "[PARSEABLE] suftree k={k} bytes={b} minc={minc} val={:.5} confirm={:.5}",
            mean_sel(&v, None),
            mean_sel(&c, None)
        );
        let vm = mean_sel(&v, None);
        if best.as_ref().map_or(true, |x| vm < x.0) {
            best = Some((vm, k, c));
        }
    }
    let (_, bk, bc) = best.unwrap();
    let d = diff(&conf, &bc);
    for block in [500, 4096] {
        let (mn, lo, hi, _) = paired_ci(&d, None, block, 1000, 99);
        println!("MDL − suffix-tree order-{bk} (val-picked), confirm, block {block}: {mn:+.4} [{lo:+.4}, {hi:+.4}]");
        println!("[PARSEABLE] mdl_vs_suftree block={block} mean={mn:.5} lo={lo:.5} hi={hi:.5}");
    }
}

// ───────────────────────────── main ─────────────────────────────
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cmd = a.get(1).map(|s| s.as_str()).unwrap_or("");
    let arg = a.get(2).cloned().unwrap_or_default();
    let t0 = Instant::now();
    match cmd {
        "text8" => cmd_text8(&arg),
        "python" => cmd_python(&arg),
        "synth" => cmd_synth(),
        "mdl" => cmd_mdl(&arg),
        "timing" => cmd_timing(&arg),
        _ => {
            eprintln!("usage: bench_bet2_fuzzy_retrieval text8|python|mdl|timing <path> | synth");
            std::process::exit(2);
        }
    }
    println!("total wall {:.1}s", t0.elapsed().as_secs_f64());
}

// ───────────────────────────── tests ─────────────────────────────
#[cfg(test)]
mod tests {
    use super::*;

    fn rand_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut r = Rng::new(seed);
        (0..n).map(|_| r.next() as u8).collect()
    }

    /// Changing byte k must not change any arm's code length at positions < k (score-before-update).
    #[test]
    fn no_future_leakage_all_arms() {
        let mut data =
            b"the cat sat on the mat and the cat sat on the hat while the dog sat on the log "
                .repeat(40);
        data.truncate(3000);
        let k = 2500;
        let run = |d: &[u8]| {
            let mut env = Env::new();
            env.wbf.frozen = false;
            let mut insts: Vec<Inst> = all_arms().iter().map(Inst::new).collect();
            run_slice(&mut env, &mut insts, d, 16, 1000, 1000, None).cost
        };
        let a = run(&data);
        let mut d2 = data.clone();
        d2[k] ^= 0x55;
        let b = run(&d2);
        for (ca, cb) in a.iter().zip(&b) {
            assert_eq!(&ca[..k - 16], &cb[..k - 16], "leak: cost before k changed");
            assert_ne!(ca[k - 16], cb[k - 16]);
        }
    }

    /// A position becomes retrievable in the long table exactly at age 17, never earlier;
    /// the short (age ≤ 16) table sees it only at ages 1..=16; ring bound = 4096.
    #[test]
    fn exact_copy_ring_bounds() {
        let ring_hit = |gap: usize| -> (bool, bool) {
            // pattern P (12 bytes) + x, random filler, P again: query continuation at the second P
            let mut r = Rng::new(9);
            let pat: Vec<u8> = (0..12).map(|i| 200 + i as u8).collect();
            let mut s = vec![0u8; 50];
            s.iter_mut().for_each(|b| *b = (r.next() % 100) as u8);
            s.extend_from_slice(&pat);
            s.push(77);
            let start = s.len() - 1; // position of continuation 77
            for _ in 0..gap.saturating_sub(13) {
                s.push((r.next() % 100) as u8);
            }
            s.extend_from_slice(&pat);
            let now = s.len();
            assert_eq!(now - start, gap.max(13));
            let mut ret = Retrieval::new((0..NM).collect());
            let mut ring = [0u8; 4096];
            let mut w = [0u8; 12];
            for (pos, &t) in s.iter().enumerate() {
                ret.zm_probe(pos as u32, &w, &ring);
                ring[pos & 4095] = t;
                ret.zm_register(pos as u32);
                w.copy_within(0..11, 1);
                w[0] = t;
            }
            ret.zm_probe(now as u32, &w, &ring);
            (ret.cl[3] == 77, ret.cs[3] == 77)
        };
        assert_eq!(ring_hit(13), (false, true));
        assert_eq!(ring_hit(16), (false, true));
        assert_eq!(ring_hit(17), (true, false));
        assert_eq!(ring_hit(4096), (true, false));
        assert_eq!(ring_hit(4097), (false, false));
    }

    /// Base A mixed distributions sum exactly to their denominator for every s; Base B's
    /// bit-tree distribution sums to 1 over all 256 bytes, with and without a proposal.
    #[test]
    fn normalization_256() {
        let mut env = Env::new();
        env.train(&rand_bytes(5000, 3));
        let mut a = ADist::new();
        let w = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        a.tot = env.wbo.dist(&w, &mut a.q);
        assert_eq!(a.q.iter().sum::<u32>(), a.tot);
        assert!(a.q.iter().all(|&x| x >= 1));
        a.prep();
        for pred in [NONE, 7u16, 200] {
            for si in 0..NOPT {
                let den = a.num_den(0, pred, si).1;
                let s: u32 = (0..256).map(|y| a.num_den(y as u8, pred, si).0).sum();
                assert_eq!(s, den, "pred {pred} si {si}");
            }
        }
        let mut bb = BaseB::new();
        for (i, &t) in rand_bytes(3000, 4).iter().enumerate() {
            let mut p1 = [0; 8];
            let mut ww = [0u8; 12];
            ww[0] = i as u8;
            bb.zm_set_ctx(&ww);
            bb.zm_code_byte(t, true, &mut p1);
        }
        bb.zm_set_ctx(&w);
        for pred in [NONE, 0x41u16] {
            for si in [0usize, 3, 7, 9, NOFF] {
                let mut tot = 0.0;
                for y in 0..256u32 {
                    let mut p1 = [0; 8];
                    bb.zm_code_byte(y as u8, false, &mut p1);
                    tot += (-bexact(&p1, y as u8, pred, si)).exp2();
                }
                assert!((tot - 1.0).abs() < 1e-9, "B sum {tot}");
            }
        }
    }

    #[test]
    fn xnor_popcount_symmetry() {
        let x = Xnor::new(true);
        let w1: [u8; 12] = *b"hello world!";
        let mut w2 = w1;
        w2[7] ^= 0x21;
        let w3: [u8; 12] = *b"QZXJ#@!~^&*%";
        let (s1, s2, s3) = (
            x.zm_signature(&w1),
            x.zm_signature(&w2),
            x.zm_signature(&w3),
        );
        assert_eq!(x.zm_signature(&w1), s1, "deterministic");
        let ham = |a: u64, b: u64| (a ^ b).count_ones();
        let sim = |a: u64, b: u64| (!(a ^ b)).count_ones();
        assert_eq!(ham(s1, s2), ham(s2, s1));
        assert_eq!(sim(s1, s3), sim(s3, s1));
        assert_eq!(sim(s1, s1), 64);
        assert_eq!(ham(s1, s2) + sim(s1, s2), 64);
        assert!(
            ham(s1, s2) < ham(s1, s3),
            "1-byte perturbation {} should be closer than random {}",
            ham(s1, s2),
            ham(s1, s3)
        );
    }

    /// Excess accounting: on an exact-6 miss, a hitting mask scores hc − bc (< 0), a missing one
    /// mc − bc (> 0); with exact-6 present and hitting, a hitting mask scores 0.
    #[test]
    fn mask_excess_loss_accounting() {
        let mut ad = Adapt::new();
        let w = *b"abcdefghijk ";
        let mut cl = [NONE; NM];
        cl[0] = b'x' as u16; // exact-4 hits
        cl[3] = b'y' as u16; // exact-12 misses
        ad.zm_propose(&w, &cl, 0);
        let (hc, mc, bc) = (1000u32, 90000u32, 30000u32);
        ad.zm_learn(b'x', &cl, hc, mc, bc);
        let k = ad.key;
        assert_eq!(ad.score[k * NMS], hc as i64 - bc as i64);
        assert_eq!(ad.score[k * NMS + 3], mc as i64 - bc as i64);
        assert_eq!(ad.score[k * NMS + 2], 0, "absent vs absent = 0");
        assert_eq!(
            ad.cum[NMS],
            hc as i64 - bc as i64,
            "counted in e6-miss domain"
        );
        // proposal now prefers exact-4 in this class
        let p = ad.zm_propose(&w, &cl, 0).unwrap();
        assert_eq!(p.0, b'x' as u16);
        // exact-6 present and hitting, mask also hitting → excess 0
        let mut cl2 = [NONE; NM];
        cl2[E6] = b'q' as u16;
        cl2[2] = b'q' as u16;
        ad.zm_propose(&w, &cl2, 0);
        let k2 = ad.key;
        ad.zm_learn(b'q', &cl2, hc, mc, bc);
        assert_eq!(ad.score[k2 * NMS + 2], 0);
        assert_eq!(
            ad.score[k2 * NMS],
            bc as i64 - hc as i64,
            "exact-4 absent (bc) vs exact-6 hit (hc)"
        );
    }

    /// A target that depends only on the symbol 5 back (inside a fixed order-2 context) must get
    /// promoted as a `byte[-5]` split, and the split must lower code length.
    #[test]
    fn mdl_split_promotion() {
        let mut r = Rng::new(5);
        let mut syms = vec![];
        for _ in 0..60_000 {
            let s = 5 + r.below(2) as u8;
            syms.extend_from_slice(&[s, 1, 2, 3, 4, s + 10, 0]);
        }
        let mut m = Mdl::new(2_000_000);
        m.expiry = 2000;
        let c = mdl_costs(&mut m, &syms, 0);
        assert!(m.promoted >= 1, "no promotion");
        let want: Vec<u16> = (5..7u16).map(|s| 2 * 27 + s).collect();
        let base = 28 + 3 * 27 + 4;
        let p = m.nodes[base].pred;
        assert!(
            want.contains(&p),
            "base state split on {} ({})",
            p,
            if p == LEAF {
                "leaf".into()
            } else {
                pred_str(p)
            }
        );
        let late = mean_sel(&c[c.len() - 7000..], None);
        let early = mean_sel(&c[..7000], None);
        assert!(late < early, "{late} !< {early}");
    }
}
