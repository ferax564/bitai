//! Round 4 Bet 1 — zero-multiply integer log-loss context mixer + Brown-bit learned-address
//! weightless LUTs (Fable Idea A) + leaky ternary state (Astra) on text8 10M.
//!
//! Zero crates. Hot path (hashing / indexing / prediction / update of the shift-only arms) is
//! integer-only and multiply-free: see `predict_path::<false>`, `update_path::<false>`,
//! `byte_update` (all `#[inline(never)]`, audited with objdump). f64 is used only for metrics,
//! LUT construction, Witten–Bell baselines and offline Brown clustering.
//!
//! Run:  bench_bet1_brown_mixer --text8 /tmp/text8 --out /tmp/r4 --arm 1a [--slices val,test,confirm]
//!       bench_bet1_brown_mixer --ci /tmp/r4            (paired block CIs over dumped per-byte losses)
use std::collections::HashMap;
use std::time::Instant;

const NSYM: usize = 27;
const NIN: usize = 16; // mixer inputs (power of 2: indexing is a shift)
const MAXD: usize = 32; // max Huffman depth
const WARM: usize = 128;
const CAP: usize = 10_000_000;
const TRAIN: (usize, usize) = (0, 10_000_000);
const VAL: (usize, usize) = (90_000_000, 90_100_000);
const TEST: (usize, usize) = (95_000_000, 95_100_000);
const CONFIRM: (usize, usize) = (96_000_000, 97_000_000);

// ---------------------------------------------------------------- utils
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Multiply-free 64-bit mixer (xorshift + rotate + add-constant). Never `x + (x << k)`: LLVM
/// canonicalises that into a multiply.
#[inline(always)]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 31;
    x = x.rotate_left(23).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x ^= x << 13;
    x ^= x >> 29;
    x = x.rotate_left(41).wrapping_add(0xD1B5_4A32_D192_ED03);
    x ^= x >> 32;
    x
}

fn to_sym(b: u8) -> u8 {
    match b {
        b' ' => 0,
        b'a'..=b'z' => b - b'a' + 1,
        _ => panic!("byte {} outside text8 alphabet", b),
    }
}

// ---------------------------------------------------------------- LUTs (built once, f64 offline)
#[derive(Clone)]
struct Luts {
    stretch: Vec<i16>, // p12 (0..4096) -> logit*256, clamp ±2047
    squash: Vec<i16>,  // x+2048 (0..4096) -> p12 in [1,4095]
}
impl Luts {
    fn new() -> Self {
        let squash = (0..4096)
            .map(|i| {
                let x = (i as f64 - 2048.0) / 256.0;
                (4096.0 / (1.0 + (-x).exp())).round().clamp(1.0, 4095.0) as i16
            })
            .collect();
        let stretch = (0..4096)
            .map(|p| {
                let q = (p as f64).clamp(0.5, 4095.5) / 4096.0;
                (256.0 * (q / (1.0 - q)).ln())
                    .round()
                    .clamp(-2047.0, 2047.0) as i16
            })
            .collect();
        Luts { stretch, squash }
    }
    fn bytes(&self) -> usize {
        (self.stretch.len() + self.squash.len()) * 2
    }
}

// ---------------------------------------------------------------- Huffman prefix tree over 27 syms
#[derive(Clone)]
struct Huff {
    #[allow(dead_code)]
    child: [[i16; 2]; NSYM - 1], // >=0 internal node, <0 leaf -(sym+1)
    #[allow(dead_code)]
    root: usize,
    path: Vec<Vec<(u8, u8)>>, // sym -> [(node, bit)]
}
impl Huff {
    fn build(freq: &[u64; NSYM]) -> Self {
        // items: (weight, tiebreak, id); id <0 leaf
        let mut items: Vec<(u64, usize, i16)> = (0..NSYM)
            .map(|s| (freq[s] + 1, s, -(s as i16) - 1))
            .collect();
        let mut child = [[0i16; 2]; NSYM - 1];
        for n in 0..NSYM - 1 {
            items.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1))); // smallest at the end
            let x = items.pop().unwrap();
            let y = items.pop().unwrap();
            child[n] = [x.2, y.2];
            items.push((x.0 + y.0, 1000 + n, n as i16));
        }
        let root = NSYM - 2;
        let mut path = vec![Vec::new(); NSYM];
        fn walk(
            c: &[[i16; 2]; NSYM - 1],
            n: usize,
            pre: &mut Vec<(u8, u8)>,
            out: &mut Vec<Vec<(u8, u8)>>,
        ) {
            for b in 0..2 {
                pre.push((n as u8, b as u8));
                let k = c[n][b];
                if k < 0 {
                    out[(-k - 1) as usize] = pre.clone();
                } else {
                    walk(c, k as usize, pre, out);
                }
                pre.pop();
            }
        }
        walk(&child, root, &mut Vec::new(), &mut path);
        assert!(path.iter().all(|p| !p.is_empty() && p.len() <= MAXD));
        Huff { child, root, path }
    }
    fn avg_depth(&self, freq: &[u64; NSYM]) -> f64 {
        let t: u64 = freq.iter().sum();
        (0..NSYM)
            .map(|s| freq[s] as f64 * self.path[s].len() as f64)
            .sum::<f64>()
            / t as f64
    }
    /// Decode a bit sequence back into a symbol (round-trip test).
    #[cfg(test)]
    fn decode(&self, bits: &[u8]) -> usize {
        let mut n = self.root;
        for &b in bits {
            let k = self.child[n][b as usize];
            if k < 0 {
                return (-k - 1) as usize;
            }
            n = k as usize;
        }
        panic!("incomplete code")
    }
}

// ---------------------------------------------------------------- binary counters
// u16 slot: high 12 bits = P(1)*4096, low 4 bits = observation count (adaptive shift rate).
const RATE: [u32; 16] = [1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 0]; // [15] = limit

#[inline(always)]
fn ctr_p12(s: u16) -> usize {
    (s >> 4) as usize
}

#[inline(always)]
fn ctr_update(s: &mut u16, bit: u32, limit: u32) {
    let v = *s as i32;
    let n = (v & 15) as usize;
    let p = v & 0xFFF0;
    let target = if bit != 0 { 0xFFF0 } else { 0 };
    let diff = target - p;
    let sh = if n == 15 { limit } else { RATE[n] };
    let mut d = diff >> sh;
    if d == 0 && diff != 0 {
        d = if diff > 0 { 16 } else { -16 }; // always move one 12-bit quantum toward target
    }
    let np = (p + d) & 0xFFF0;
    *s = (np | (n as i32 + (n < 15) as i32)) as u16;
}

// ---------------------------------------------------------------- shift-only arithmetic
/// sign(w) * (x << a1 + x << a2 + ...) over the top `terms` set bits of |w| (truncated CSD).
/// Equals `w * x` exactly whenever |w| has <= `terms` set bits. No multiply instruction.
#[inline(always)]
fn csd_mul(w: i32, x: i32, terms: u32) -> i64 {
    let mut m = w.unsigned_abs();
    let xx = x as i64;
    let mut acc = 0i64;
    let mut t = 0;
    while m != 0 && t < terms {
        let a = 31 - m.leading_zeros();
        acc += xx << a;
        m ^= 1u32 << a;
        t += 1;
    }
    if w < 0 {
        -acc
    } else {
        acc
    }
}

// ---------------------------------------------------------------- Brown clustering (offline)
/// Runtime word identity hash: same function used at clustering and at deployment.
#[inline(always)]
fn word_step(wh: u64, sym: u8) -> u64 {
    mix(wh ^ (sym as u64 + 1))
}

/// Deployed word -> Brown code table (open addressing, 32-bit check). Code is MSB-aligned.
#[derive(Clone)]
struct BrownCodes {
    key: Vec<u32>,
    code: Vec<u32>,
    len: Vec<u8>,
    oov: (u32, u8),
}
impl BrownCodes {
    const SLOTS: usize = 1 << 14;
    fn bytes(&self) -> usize {
        self.key.len() * 4 + self.code.len() * 4 + self.len.len() + 5
    }
    #[inline(always)]
    fn lookup(&self, wh: u64) -> (u32, u8) {
        let k = (wh as u32) | 1; // 0 = empty
        let mut i = (wh >> 40) as usize & (Self::SLOTS - 1);
        loop {
            let kk = self.key[i];
            if kk == k {
                return (self.code[i], self.len[i]);
            }
            if kk == 0 {
                return self.oov;
            }
            i = (i + 1) & (Self::SLOTS - 1);
        }
    }
}

struct BrownResult {
    codes: BrownCodes,
    coverage: f64,
    secs: f64,
    final_mi_bits: f64,
    word_codes: Vec<(u64, u32, u8)>, // (wh, code, len) for words 0..V (OOV last)
}

/// Windowed Brown clustering (Liang 2005): words added in frequency order; whenever K+1 clusters
/// are active, merge the pair losing the least bigram mutual information; finally merge K -> 1.
/// The merge tree yields MSB-first binary codes (prefix = coarse class).
fn brown_cluster(tokens: &[u32], n_words: usize, k: usize) -> (Vec<(u32, u8)>, f64) {
    // tokens in 0..n_words (ids already frequency-sorted: id 0 most frequent)
    let mut right: Vec<HashMap<u32, u32>> = vec![HashMap::new(); n_words];
    for w in tokens.windows(2) {
        *right[w[0] as usize].entry(w[1]).or_insert(0) += 1;
    }
    let mut left: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_words];
    let right: Vec<Vec<(u32, u32)>> = right
        .into_iter()
        .enumerate()
        .map(|(a, m)| {
            let mut v: Vec<(u32, u32)> = m.into_iter().collect();
            v.sort_unstable();
            for &(b, c) in &v {
                left[b as usize].push((a as u32, c));
            }
            v
        })
        .collect();
    let s = k + 1;
    let mut m = vec![0f64; s * s];
    let mut slot_of = vec![usize::MAX; n_words];
    let mut node_of_slot = vec![usize::MAX; s];
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); s];
    // tree: nodes 0..n_words are leaves; internal nodes appended
    let mut tree: Vec<(usize, usize)> = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    let qf = |c: f64, l: f64, r: f64| if c > 0.0 { c * (c / (l * r)).ln() } else { 0.0 };
    let merge_best = |m: &mut Vec<f64>,
                      active: &mut Vec<usize>,
                      node_of_slot: &mut Vec<usize>,
                      members: &mut Vec<Vec<u32>>,
                      slot_of: &mut Vec<usize>,
                      tree: &mut Vec<(usize, usize)>| {
        let lsum: Vec<f64> = (0..s).map(|i| (0..s).map(|j| m[i * s + j]).sum()).collect();
        let rsum: Vec<f64> = (0..s).map(|j| (0..s).map(|i| m[i * s + j]).sum()).collect();
        let q = |i: usize, j: usize| qf(m[i * s + j], lsum[i], rsum[j]);
        let rowq: Vec<f64> = (0..s)
            .map(|i| active.iter().map(|&j| q(i, j)).sum())
            .collect();
        let colq: Vec<f64> = (0..s)
            .map(|j| active.iter().map(|&i| q(i, j)).sum())
            .collect();
        let mut best = (f64::INFINITY, 0, 0);
        for x in 0..active.len() {
            for y in x + 1..active.len() {
                let (a, b) = (active[x], active[y]);
                let old =
                    rowq[a] + rowq[b] + colq[a] + colq[b] - q(a, a) - q(a, b) - q(b, a) - q(b, b);
                let (lm, rm) = (lsum[a] + lsum[b], rsum[a] + rsum[b]);
                let mut new = qf(
                    m[a * s + a] + m[a * s + b] + m[b * s + a] + m[b * s + b],
                    lm,
                    rm,
                );
                for &j in active.iter() {
                    if j != a && j != b {
                        new += qf(m[a * s + j] + m[b * s + j], lm, rsum[j]);
                        new += qf(m[j * s + a] + m[j * s + b], lsum[j], rm);
                    }
                }
                let loss = old - new;
                if loss < best.0 {
                    best = (loss, a, b);
                }
            }
        }
        let (_, a, b) = best;
        for j in 0..s {
            m[a * s + j] += m[b * s + j];
            m[b * s + j] = 0.0;
        }
        for i in 0..s {
            m[i * s + a] += m[i * s + b];
            m[i * s + b] = 0.0;
        }
        let nb = std::mem::take(&mut members[b]);
        for &w in &nb {
            slot_of[w as usize] = a;
        }
        members[a].extend(nb);
        tree.push((node_of_slot[a], node_of_slot[b]));
        node_of_slot[a] = n_words + tree.len() - 1;
        node_of_slot[b] = usize::MAX;
        active.retain(|&x| x != b);
    };
    for w in 0..n_words {
        let sl = (0..s).find(|&i| node_of_slot[i] == usize::MAX).unwrap();
        slot_of[w] = sl;
        node_of_slot[sl] = w;
        members[sl] = vec![w as u32];
        active.push(sl);
        for &(v, c) in &right[w] {
            let t = slot_of[v as usize];
            if t != usize::MAX {
                m[sl * s + t] += c as f64;
            }
        }
        for &(v, c) in &left[w] {
            let t = slot_of[v as usize];
            if t != usize::MAX && v as usize != w {
                m[t * s + sl] += c as f64;
            }
        }
        if active.len() == s {
            merge_best(
                &mut m,
                &mut active,
                &mut node_of_slot,
                &mut members,
                &mut slot_of,
                &mut tree,
            );
        }
    }
    // MI (nats -> bits) of the K-cluster bigram model before the final collapse
    let tot: f64 = m.iter().sum();
    let lsum: Vec<f64> = (0..s).map(|i| (0..s).map(|j| m[i * s + j]).sum()).collect();
    let rsum: Vec<f64> = (0..s).map(|j| (0..s).map(|i| m[i * s + j]).sum()).collect();
    let mut mi = 0.0;
    for i in 0..s {
        for j in 0..s {
            let c = m[i * s + j];
            if c > 0.0 {
                mi += c / tot * (c * tot / (lsum[i] * rsum[j])).log2();
            }
        }
    }
    while active.len() > 1 {
        merge_best(
            &mut m,
            &mut active,
            &mut node_of_slot,
            &mut members,
            &mut slot_of,
            &mut tree,
        );
    }
    // codes: DFS from root, left = 0, right = 1, capped at 32 bits
    let mut codes = vec![(0u32, 0u8); n_words];
    let root = node_of_slot[active[0]];
    let mut stack = vec![(root, 0u32, 0u8)];
    while let Some((n, c, l)) = stack.pop() {
        if n < n_words {
            codes[n] = (c, l);
            continue;
        }
        let (a, b) = tree[n - n_words];
        let nl = (l + 1).min(32);
        let bitpos = 32 - nl as u32;
        let c1 = if l < 32 { c | (1u32 << bitpos) } else { c };
        stack.push((a, c, nl));
        stack.push((b, c1, nl));
    }
    (codes, mi)
}

/// Extract top-`vw` words from train syms, cluster, and build the deployed lookup table.
fn build_brown(train: &[u8], vw: usize, k: usize) -> BrownResult {
    let t0 = Instant::now();
    let mut freq: HashMap<u64, u64> = HashMap::new();
    let mut toks_h: Vec<u64> = Vec::new();
    let mut wh = 0u64;
    let mut inw = false;
    for &s in train {
        if s == 0 {
            if inw {
                *freq.entry(wh).or_insert(0) += 1;
                toks_h.push(wh);
            }
            wh = 0;
            inw = false;
        } else {
            wh = word_step(wh, s);
            inw = true;
        }
    }
    let mut ws: Vec<(u64, u64)> = freq.iter().map(|(&h, &c)| (h, c)).collect();
    ws.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ws.truncate(vw);
    let covered: u64 = ws.iter().map(|x| x.1).sum();
    let coverage = covered as f64 / toks_h.len() as f64;
    let oov_count = toks_h.len() as u64 - covered;
    // id order by frequency, OOV inserted at its frequency rank
    let mut order: Vec<(u64, u64, bool)> = ws.iter().map(|&(h, c)| (h, c, false)).collect();
    order.push((0, oov_count, true));
    order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut id: HashMap<u64, u32> = HashMap::new();
    let mut oov_id = 0u32;
    for (i, &(h, _, is_oov)) in order.iter().enumerate() {
        if is_oov {
            oov_id = i as u32;
        } else {
            id.insert(h, i as u32);
        }
    }
    let tokens: Vec<u32> = toks_h
        .iter()
        .map(|h| *id.get(h).unwrap_or(&oov_id))
        .collect();
    let (codes, mi) = brown_cluster(&tokens, order.len(), k);
    let mut bc = BrownCodes {
        key: vec![0; BrownCodes::SLOTS],
        code: vec![0; BrownCodes::SLOTS],
        len: vec![0; BrownCodes::SLOTS],
        oov: codes[oov_id as usize],
    };
    let mut word_codes = Vec::new();
    for (i, &(h, _, is_oov)) in order.iter().enumerate() {
        word_codes.push((h, codes[i].0, codes[i].1));
        if is_oov {
            continue;
        }
        let kk = (h as u32) | 1;
        let mut j = (h >> 40) as usize & (BrownCodes::SLOTS - 1);
        while bc.key[j] != 0 {
            j = (j + 1) & (BrownCodes::SLOTS - 1);
        }
        bc.key[j] = kk;
        bc.code[j] = codes[i].0;
        bc.len[j] = codes[i].1;
    }
    BrownResult {
        codes: bc,
        coverage,
        secs: t0.elapsed().as_secs_f64(),
        final_mi_bits: mi,
        word_codes,
    }
}

/// Prefix of an MSB-aligned code: (top min(b,len) bits, min(b,len)) packed; no multiply.
#[inline(always)]
fn bprefix(code: (u32, u8), b: u32) -> u64 {
    let l = (code.1 as u32).min(b);
    let v = if l == 0 { 0 } else { code.0 >> (32 - l) };
    ((v as u64) << 6) | l as u64
}

// ---------------------------------------------------------------- context-mixing model
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    O(u32), // order-k byte (symbol) context, k = 1..6
    W,      // current-word hash
    Wp,     // current-word + previous-word hash
    B(u8),  // Brown-bit weightless LUT experts B1..B5
    T1,     // full 32-trit leaky-ternary signature
    T3,     // 16-trit signature + order-1
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Extra {
    None,
    Brown,
    Tern,
}

#[derive(Clone)]
struct Cfg {
    lr_shift: u32,
    limit: u32,
    terms: u32,
    tern_shift: u32,
    apm: bool, // nearest-bucket SSE stage (order-1 x node x 32 stretch buckets)
    sets: u32, // mixer weight-set selector: 0 = node x match, 1 = node x order-1 sym x match
    bvar: u32, // Brown expert variant: 0 = class prefixes x current word; 1 = half use order-2 syms
    experts: Vec<(Kind, u32)>, // (kind, log2 slots)
    extra: Extra,
}

fn base_experts() -> Vec<(Kind, u32)> {
    vec![
        (Kind::O(1), 12),
        (Kind::O(2), 16),
        (Kind::O(3), 18),
        (Kind::O(4), 20),
        (Kind::O(5), 19),
        (Kind::O(6), 19),
        (Kind::W, 19),
        (Kind::Wp, 19),
    ]
}

impl Cfg {
    fn new(extra: Extra) -> Self {
        let mut experts = base_experts();
        match extra {
            Extra::Brown => {
                (1..=5).for_each(|b| experts.push((Kind::B(b), if b == 5 { 17 } else { 18 })))
            }
            Extra::Tern => {
                experts.push((Kind::T1, 19));
                experts.push((Kind::T3, 19));
            }
            Extra::None => {}
        }
        Cfg {
            lr_shift: 14,
            limit: 4,
            terms: 3,
            tern_shift: 4,
            apm: false,
            sets: 1,
            bvar: 0,
            experts,
            extra,
        }
    }
}

const TD: usize = 32; // ternary state width
const TK: [u32; 4] = [1, 3, 5, 7];
const MSM: usize = 64; // match statemap slots per match expert
const NSETS: usize = 32 * 32 * 2; // (node<<5 | sym)<<1 | match

#[derive(Clone)]
struct Scratch {
    idx: [[u32; NIN]; MAXD],
    x: [[i32; NIN]; MAXD],
    p: [i32; MAXD],
    pm: [i32; MAXD],
    aidx: [u32; MAXD],
    set: [u32; MAXD],
    node: [u8; MAXD],
    mctx: [[u8; 2]; MAXD],
}

#[derive(Clone)]
struct Cm<const MUL: bool> {
    cfg: Cfg,
    luts: Luts,
    huff: Huff,
    nodebit: Vec<u8>, // [sym<<5 | node] -> 0/1 or 2 (node not on sym's path)
    salt: Vec<u64>,   // per node
    esalt: Vec<u64>,  // per expert
    kinds: Vec<Kind>,
    masks: Vec<u32>,
    tabs: Vec<Vec<u16>>,
    hb: Vec<u64>,
    w: Vec<i32>,
    res: Vec<i32>,
    ring: Vec<u8>,
    pos: u32,
    mt: [Vec<u32>; 2],
    mp: [u32; 2],
    ml: [u32; 2],
    msm: Vec<u16>,
    apm: Vec<u16>,
    on: [bool; 2],
    hist: u64,
    wh: u64,
    pwh: u64,
    pcodes: [(u32, u8); 3],
    brown: Option<BrownCodes>,
    th: [i32; TD],
    trem: [i32; TD],
    tf: [i8; TD],
    ttab: Vec<i8>,
    tread: Vec<i32>,
    sc: Scratch,
}

impl<const MUL: bool> Cm<MUL> {
    fn new(cfg: Cfg, huff: Huff, brown: Option<BrownCodes>, seed: u64) -> Self {
        assert!(
            cfg.experts.len() + 3 + (cfg.extra == Extra::Tern) as usize <= NIN,
            "too many inputs"
        );
        assert_eq!(cfg.extra == Extra::Brown, brown.is_some());
        let mut rng = Rng(seed);
        let mut nodebit = vec![2u8; NSYM << 5];
        for s in 0..NSYM {
            for &(u, b) in &huff.path[s] {
                nodebit[(s << 5) | u as usize] = b;
            }
        }
        let ne = cfg.experts.len();
        let ttab = (0..NSYM * TD).map(|_| (rng.next() % 3) as i8 - 1).collect();
        let nsets = if cfg.sets == 1 { NSETS } else { 64 };
        let mut w = vec![0i32; nsets * NIN];
        for s in 0..nsets {
            for i in 1..NIN {
                w[s * NIN + i] = 1 << 14; // 0.25 each
            }
        }
        Cm {
            luts: Luts::new(),
            nodebit,
            salt: (0..NSYM - 1).map(|_| rng.next()).collect(),
            esalt: (0..ne).map(|_| rng.next()).collect(),
            kinds: cfg.experts.iter().map(|e| e.0).collect(),
            masks: cfg.experts.iter().map(|e| (1u32 << e.1) - 1).collect(),
            tabs: cfg
                .experts
                .iter()
                .map(|e| vec![0x8000u16; 1 << e.1])
                .collect(),
            hb: vec![0; ne],
            w,
            res: vec![0; nsets * NIN],
            apm: if cfg.apm {
                let l = Luts::new();
                (0..NSYM * 32 * 32)
                    .map(|i| ((l.squash[((i & 31) << 7) + 64] as u16) << 4))
                    .collect()
            } else {
                Vec::new()
            },
            ring: vec![0; 4096],
            pos: 0,
            mt: [vec![0; 4096], vec![0; 4096]],
            mp: [0; 2],
            ml: [0; 2],
            msm: vec![0x8000; 2 * MSM],
            on: [false; 2],
            hist: 0,
            wh: 0,
            pwh: 0,
            pcodes: [(0, 0); 3],
            brown,
            th: [0; TD],
            trem: [0; TD],
            tf: [0; TD],
            ttab,
            tread: vec![0; (NSYM - 1) * TD],
            sc: Scratch {
                idx: [[0; NIN]; MAXD],
                x: [[0; NIN]; MAXD],
                p: [0; MAXD],
                pm: [0; MAXD],
                aidx: [0; MAXD],
                set: [0; MAXD],
                node: [0; MAXD],
                mctx: [[0; 2]; MAXD],
            },
            huff,
            cfg,
        }
    }

    /// Every allocated byte of deployed state (tables, keys, LUTs, mixer, buffers, scratch).
    fn deployed_bytes(&self) -> usize {
        let tabs: usize = self.tabs.iter().map(|t| t.len() * 2).sum();
        tabs + self.luts.bytes()
            + self.nodebit.len()
            + (self.salt.len() + self.esalt.len() + self.hb.len()) * 8
            + self.masks.len() * 4
            + (self.w.len() + self.res.len()) * 4
            + self.ring.len()
            + (self.mt[0].len() + self.mt[1].len()) * 4
            + self.msm.len() * 2
            + self.apm.len() * 2
            + self.brown.as_ref().map_or(0, |b| b.bytes())
            + TD * 9
            + self.ttab.len()
            + self.tread.len() * 4
            + std::mem::size_of::<Scratch>()
            + std::mem::size_of::<Huff>()
            + self.huff.path.iter().map(|p| p.len() * 2).sum::<usize>()
            + 128 // scalar state (pos, mp, ml, hist, wh, pwh, pcodes, on, cfg)
    }

    fn table_breakdown(&self) -> String {
        let mut s: Vec<String> = self
            .kinds
            .iter()
            .zip(&self.tabs)
            .map(|(k, t)| format!("{:?}={}", k, t.len() * 2))
            .collect();
        s.push(format!("mixer={}", (self.w.len() + self.res.len()) * 4));
        s.push(format!(
            "brown_codes={}",
            self.brown.as_ref().map_or(0, |b| b.bytes())
        ));
        s.push(format!(
            "tern={}",
            TD * 9 + self.ttab.len() + self.tread.len() * 4
        ));
        s.push(format!(
            "match={}",
            self.ring.len() + 8 * 4096 + self.msm.len() * 2
        ));
        s.join(",")
    }

    /// P(bit=1)*4096 at Huffman node `u` (path step `st`). Integer-only; multiply-free when !MUL.
    #[inline(never)]
    fn predict_bit(&mut self, st: usize, u: usize) -> i32 {
        let salt = self.salt[u];
        let ne = self.kinds.len();
        let mut x = [0i32; NIN];
        x[0] = 256;
        for e in 0..ne {
            let i = ((self.hb[e] ^ salt) as u32) & self.masks[e];
            self.sc.idx[st][e] = i;
            x[1 + e] = self.luts.stretch[ctr_p12(self.tabs[e][i as usize])] as i32;
        }
        for j in 0..2 {
            let mut ctx = 0u8;
            if self.ml[j] > 0 && self.on[j] {
                let ps = self.ring[(self.mp[j] & 4095) as usize] as usize;
                let eb = self.nodebit[(ps << 5) | u];
                let lb = if self.ml[j] > 15 {
                    15
                } else {
                    self.ml[j] as u8
                };
                ctx = 1 + (lb << 1) + eb;
                x[1 + ne + j] =
                    self.luts.stretch[ctr_p12(self.msm[(j << 6) | ctx as usize])] as i32;
            }
            self.sc.mctx[st][j] = ctx;
        }
        if self.cfg.extra == Extra::Tern {
            let mut s = 0i32;
            let base = u << 5;
            for d in 0..TD {
                let r = self.tread[base | d];
                s += if self.tf[d] > 0 {
                    r
                } else if self.tf[d] < 0 {
                    -r
                } else {
                    0
                };
            }
            x[3 + ne] = (s >> 8).clamp(-2047, 2047);
        }
        let mbit = (self.ml[0] > 0 && self.on[0]) as usize;
        let last = (self.hist & 31) as usize;
        let set = if self.cfg.sets == 1 {
            (((u << 5) | last) << 1) | mbit
        } else {
            (u << 1) | mbit
        } as u32;
        let wb = (set as usize) << 4;
        let mut dot = 0i64;
        for i in 0..NIN {
            let w = self.w[wb | i];
            dot += if MUL {
                w as i64 * x[i] as i64
            } else {
                csd_mul(w, x[i], self.cfg.terms)
            };
        }
        let d = ((dot >> 16) as i32).clamp(-2047, 2047);
        let pm = self.luts.squash[(d + 2048) as usize] as i32;
        let mut p = pm;
        if self.cfg.apm {
            let ai = (((last << 5) | u) << 5) | ((d + 2048) >> 7) as usize;
            self.sc.aidx[st] = ai as u32;
            p = ((pm + (self.apm[ai] >> 4) as i32) >> 1).clamp(1, 4095);
        }
        self.sc.x[st] = x;
        self.sc.pm[st] = pm;
        self.sc.p[st] = p;
        self.sc.set[st] = set;
        self.sc.node[st] = u as u8;
        p
    }

    /// Learn from the true bit at path step `st` (all predictions for the byte already made).
    #[inline(never)]
    fn update_bit(&mut self, st: usize, bit: u32) {
        let limit = self.cfg.limit;
        let ne = self.kinds.len();
        for e in 0..ne {
            let i = self.sc.idx[st][e] as usize;
            ctr_update(&mut self.tabs[e][i], bit, limit);
        }
        for j in 0..2 {
            let c = self.sc.mctx[st][j] as usize;
            if c > 0 {
                ctr_update(&mut self.msm[(j << 6) | c], bit, limit);
            }
        }
        if self.cfg.apm {
            let a = &mut self.apm[self.sc.aidx[st] as usize];
            let t = if bit != 0 { 65535 } else { 0 };
            *a = (*a as i32 + ((t - *a as i32) >> 6)) as u16;
        }
        let err = ((bit as i32) << 12) - self.sc.pm[st];
        let wb = (self.sc.set[st] as usize) << 4;
        let sh = self.cfg.lr_shift;
        for i in 0..NIN {
            let xi = self.sc.x[st][i];
            // shift arm: err quantised to its top-2 power-of-2 terms (shift-only "multiply")
            let raw = if MUL {
                xi as i64 * err as i64
            } else {
                csd_mul(err, xi, 2)
            };
            let acc = raw + self.res[wb | i] as i64;
            let dw = acc >> sh;
            self.res[wb | i] = (acc - (dw << sh)) as i32; // remainder tracking
            self.w[wb | i] = (self.w[wb | i] as i64 + dw).clamp(-(1 << 22), 1 << 22) as i32;
        }
        if self.cfg.extra == Extra::Tern {
            let q = (csd_mul(err, 1, 2) >> self.cfg.tern_shift) as i32;
            let base = (self.sc.node[st] as usize) << 5;
            for d in 0..TD {
                let f = self.tf[d];
                let r = &mut self.tread[base | d];
                *r += if f > 0 {
                    q
                } else if f < 0 {
                    -q
                } else {
                    0
                };
            }
        }
    }

    /// Advance all byte-level state with symbol `s` and recompute per-expert context hashes.
    #[inline(never)]
    fn byte_update(&mut self, s: u8) {
        // match models
        for j in 0..2 {
            if self.ml[j] > 0 {
                if self.ring[(self.mp[j] & 4095) as usize] == s {
                    self.ml[j] += 1;
                    self.mp[j] = self.mp[j].wrapping_add(1);
                } else {
                    self.ml[j] = 0;
                }
            }
        }
        self.ring[(self.pos & 4095) as usize] = s;
        self.pos = self.pos.wrapping_add(1);
        self.hist = (self.hist << 5) | s as u64;
        for j in 0..2 {
            let l = if j == 0 { 6u32 } else { 8u32 };
            let h = self.hist & ((1u64 << (5 * l)) - 1);
            let key = (mix(h ^ (j as u64)) & 4095) as usize;
            if self.ml[j] == 0 {
                let c = self.mt[j][key];
                let age = self.pos.wrapping_sub(c);
                if c != 0 && (17..=4096).contains(&age) {
                    let mut ok = true;
                    for i in 1..=l {
                        if self.ring[(c.wrapping_sub(i) & 4095) as usize]
                            != self.ring[(self.pos.wrapping_sub(i) & 4095) as usize]
                        {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        self.mp[j] = c;
                        self.ml[j] = l;
                    }
                }
            }
            self.mt[j][key] = self.pos;
        }
        self.on = [true; 2];
        // word state
        if s == 0 {
            if self.wh != 0 {
                self.pwh = self.wh;
                if let Some(b) = &self.brown {
                    self.pcodes[2] = self.pcodes[1];
                    self.pcodes[1] = self.pcodes[0];
                    self.pcodes[0] = b.lookup(self.wh);
                }
            }
            self.wh = 0;
        } else {
            self.wh = word_step(self.wh, s);
        }
        // leaky ternary state: h += (u - h) >> k with remainder tracking
        let mut sig = 0u64;
        if self.cfg.extra == Extra::Tern {
            let base = (s as usize) << 5;
            for d in 0..TD {
                let t = self.ttab[base | d];
                let u = if t > 0 {
                    4096
                } else if t < 0 {
                    -4096
                } else {
                    0
                };
                let k = TK[d & 3];
                let diff = u - self.th[d] + self.trem[d];
                let step = diff >> k;
                self.trem[d] = diff - (step << k);
                self.th[d] += step;
                let thr = 4096 >> (1 + (k >> 1));
                let f: i8 = if self.th[d] > thr {
                    1
                } else if self.th[d] < -thr {
                    -1
                } else {
                    0
                };
                self.tf[d] = f;
                sig = (sig << 2) | (f + 1) as u64;
            }
        }
        let (p0, p1, p2) = (self.pcodes[0], self.pcodes[1], self.pcodes[2]);
        let mw = mix(self.wh);
        let o2 = self.hist & 1023;
        let alt = if self.cfg.bvar == 1 {
            mix(o2 ^ 0x5555)
        } else {
            mw
        };
        for e in 0..self.kinds.len() {
            let v = match self.kinds[e] {
                Kind::O(k) => self.hist & ((1u64 << (5 * k)) - 1),
                Kind::W => mw,
                Kind::Wp => mw ^ self.pwh.rotate_left(17),
                Kind::B(1) => mw ^ bprefix(p0, 6),
                Kind::B(2) => alt ^ (bprefix(p0, 4) | (bprefix(p1, 4) << 12)),
                Kind::B(3) => mw ^ bprefix(p0, 10),
                Kind::B(4) => alt ^ (bprefix(p0, 8) | (bprefix(p1, 6) << 16)),
                Kind::B(_) => {
                    mw ^ (bprefix(p0, 4) | (bprefix(p1, 4) << 12) | (bprefix(p2, 4) << 24))
                }
                Kind::T1 => sig,
                Kind::T3 => (sig >> 32) ^ ((s as u64) << 40),
            };
            self.hb[e] = mix(v ^ self.esalt[e]);
        }
    }

    /// Code one symbol: predict every bit on its path from the pre-byte state (score), then
    /// update. Returns -log2 P(sym).
    fn step(&mut self, sym: u8, nlog: &[f64]) -> f64 {
        let mut path = [(0u8, 0u8); MAXD];
        let d = self.huff.path[sym as usize].len();
        path[..d].copy_from_slice(&self.huff.path[sym as usize]);
        let ps = [
            self.ring[(self.mp[0] & 4095) as usize] as usize,
            self.ring[(self.mp[1] & 4095) as usize] as usize,
        ];
        let mut loss = 0.0;
        for st in 0..d {
            let (u, b) = path[st];
            let p = self.predict_bit(st, u as usize);
            loss += nlog[if b == 1 {
                p as usize
            } else {
                4096 - p as usize
            }];
            for j in 0..2 {
                self.on[j] &= self.nodebit[(ps[j] << 5) | u as usize] == b;
            }
        }
        for st in 0..d {
            self.update_bit(st, path[st].1 as u32);
        }
        self.byte_update(sym);
        loss
    }

    /// Full 27-symbol distribution from the current state (no update). Test helper.
    #[cfg(test)]
    fn distribution(&mut self) -> Vec<f64> {
        let saved_on = self.on;
        let mut out = vec![0.0; NSYM];
        for s in 0..NSYM {
            self.on = saved_on;
            let ps = [
                self.ring[(self.mp[0] & 4095) as usize] as usize,
                self.ring[(self.mp[1] & 4095) as usize] as usize,
            ];
            let path = self.huff.path[s].clone();
            let mut pr = 1.0;
            for (st, &(u, b)) in path.iter().enumerate() {
                let p = self.predict_bit(st, u as usize) as f64 / 4096.0;
                pr *= if b == 1 { p } else { 1.0 - p };
                for j in 0..2 {
                    self.on[j] &= self.nodebit[(ps[j] << 5) | u as usize] == b;
                }
            }
            out[s] = pr;
        }
        self.on = saved_on;
        out
    }
}

fn nlog_lut() -> Vec<f64> {
    (0..=4096)
        .map(|p| {
            if p == 0 {
                99.0
            } else {
                -(p as f64 / 4096.0).log2()
            }
        })
        .collect()
}

// ---------------------------------------------------------------- Witten–Bell baselines (f64 ok)
const WB_MAX: usize = 6;

#[derive(Clone)]
struct CopyModel {
    ring: Vec<u8>,
    pos: u32,
    tab: Vec<u32>,
    mp: u32,
    ml: u32,
    stats: Vec<[u32; 2]>, // [hits, tries] per (len bucket 16 x p_wb bucket 8)
}
impl CopyModel {
    fn new() -> Self {
        CopyModel {
            ring: vec![0; 4096],
            pos: 0,
            tab: vec![0; 4096],
            mp: 0,
            ml: 0,
            stats: vec![[0, 0]; 128],
        }
    }
    fn bytes(&self) -> usize {
        self.ring.len() + self.tab.len() * 4 + self.stats.len() * 8 + 16
    }
    fn cell(&self, pwb: f64) -> usize {
        ((self.ml.min(15) as usize) << 3) | ((pwb * 8.0) as usize).min(7)
    }
    fn push(&mut self, s: u8) {
        if self.ml > 0 {
            if self.ring[(self.mp & 4095) as usize] == s {
                self.ml += 1;
                self.mp = self.mp.wrapping_add(1);
            } else {
                self.ml = 0;
            }
        }
        self.ring[(self.pos & 4095) as usize] = s;
        self.pos += 1;
        if self.pos < 6 {
            return;
        }
        let mut h = 0u64;
        for i in 1..=6u32 {
            h = (h << 5) | self.ring[((self.pos - i) & 4095) as usize] as u64;
        }
        let key = (mix(h) & 4095) as usize;
        if self.ml == 0 {
            let c = self.tab[key];
            let age = self.pos.wrapping_sub(c);
            if c != 0 && (17..=4096).contains(&age) {
                let ok = (1..=6u32).all(|i| {
                    self.ring[(c.wrapping_sub(i) & 4095) as usize]
                        == self.ring[((self.pos - i) & 4095) as usize]
                });
                if ok {
                    self.mp = c;
                    self.ml = 6;
                }
            }
        }
        self.tab[key] = self.pos;
    }
}

#[derive(Clone)]
struct Wb {
    order: usize,
    pow: [u32; WB_MAX + 1],
    base: [u32; WB_MAX + 2],
    keys: Vec<u32>,
    offs: Vec<u32>,
    ent_sym: Vec<u8>,
    ent_cnt: Vec<u32>,
    online: bool,
    dkey: Vec<u32>,
    dcnt: Vec<u16>,
    dused: usize,
    hist: Vec<u8>,
    copy: Option<CopyModel>,
}

impl Wb {
    fn train(train: &[u8], order: usize) -> Self {
        let mut pow = [1u32; WB_MAX + 1];
        let mut base = [0u32; WB_MAX + 2];
        for k in 1..=WB_MAX {
            pow[k] = pow[k - 1] * NSYM as u32;
        }
        for k in 0..=WB_MAX {
            base[k + 1] = base[k] + pow[k];
        }
        let mut counts: HashMap<u32, [u32; NSYM]> = HashMap::new();
        for i in 0..train.len() {
            let mut v = 0u32;
            for k in 0..=order.min(i) {
                if k > 0 {
                    v += train[i - k] as u32 * pow[k - 1];
                }
                counts.entry(base[k] + v).or_insert([0; NSYM])[train[i] as usize] += 1;
            }
        }
        let mut ks: Vec<u32> = counts.keys().copied().collect();
        ks.sort_unstable();
        let mut wb = Wb {
            order,
            pow,
            base,
            keys: Vec::with_capacity(ks.len()),
            offs: vec![0],
            ent_sym: Vec::new(),
            ent_cnt: Vec::new(),
            online: false,
            dkey: Vec::new(),
            dcnt: Vec::new(),
            dused: 0,
            hist: Vec::new(),
            copy: None,
        };
        for k in ks {
            for (s, &c) in counts[&k].iter().enumerate() {
                if c > 0 {
                    wb.ent_sym.push(s as u8);
                    wb.ent_cnt.push(c);
                }
            }
            wb.keys.push(k);
            wb.offs.push(wb.ent_sym.len() as u32);
        }
        wb
    }
    fn frozen_bytes(&self) -> usize {
        self.keys.len() * 4 + self.offs.len() * 4 + self.ent_sym.len() + self.ent_cnt.len() * 4
    }
    fn bytes(&self) -> usize {
        self.frozen_bytes()
            + self.dkey.len() * 4
            + self.dcnt.len() * 2
            + self.copy.as_ref().map_or(0, |c| c.bytes())
            + WB_MAX
            + 8
    }
    /// Enable online adaptation with a delta table filling the rest of `cap` bytes.
    fn make_online(&mut self, cap: usize, with_copy: bool) {
        if with_copy {
            self.copy = Some(CopyModel::new());
        }
        let rest = cap - self.bytes();
        let slots = rest / 6;
        self.dkey = vec![0; slots];
        self.dcnt = vec![0; slots];
        self.online = true;
        assert!(self.bytes() <= cap);
    }
    fn dslot(&self, key: u32) -> (usize, bool) {
        let n = self.dkey.len();
        let mut i = (mix(key as u64) % n as u64) as usize;
        loop {
            if self.dkey[i] == key {
                return (i, true);
            }
            if self.dkey[i] == 0 {
                return (i, false);
            }
            i += 1;
            if i == n {
                i = 0;
            }
        }
    }
    fn dget(&self, id: u32, s: usize) -> u32 {
        if !self.online {
            return 0;
        }
        let (i, f) = self.dslot(((id << 5) | s as u32) + 1);
        if f {
            self.dcnt[i] as u32
        } else {
            0
        }
    }
    fn dinc(&mut self, id: u32, s: usize) {
        let (i, f) = self.dslot(((id << 5) | s as u32) + 1);
        if !f {
            if self.dused * 10 >= self.dkey.len() * 9 {
                return; // table full: stop learning new keys
            }
            self.dkey[i] = ((id << 5) | s as u32) + 1;
            self.dused += 1;
        }
        self.dcnt[i] = self.dcnt[i].saturating_add(1);
    }
    fn ctx_ids(&self) -> Vec<u32> {
        let mut ids = Vec::with_capacity(self.order + 1);
        let mut v = 0u32;
        for k in 0..=self.order.min(self.hist.len()) {
            if k > 0 {
                v += self.hist[self.hist.len() - k] as u32 * self.pow[k - 1];
            }
            ids.push(self.base[k] + v);
        }
        ids
    }
    fn predict(&self, p: &mut [f64; NSYM]) {
        p.fill(1.0 / NSYM as f64);
        for id in self.ctx_ids() {
            let fr = self.keys.binary_search(&id).ok();
            let (a, b) = fr.map_or((0, 0), |ci| {
                (self.offs[ci] as usize, self.offs[ci + 1] as usize)
            });
            let mut n: u64 = self.ent_cnt[a..b].iter().map(|&c| c as u64).sum();
            let mut t = (b - a) as u64;
            let dn = self.dget(id, 27);
            let mut c = [0u64; NSYM];
            for e in a..b {
                c[self.ent_sym[e] as usize] = self.ent_cnt[e] as u64;
            }
            if dn > 0 {
                n += dn as u64;
                t += self.dget(id, 28) as u64;
                for (s, cs) in c.iter_mut().enumerate() {
                    *cs += self.dget(id, s) as u64;
                }
            }
            if n == 0 {
                break; // absent context: P_k = P_{k-1}; longer ones absent too
            }
            let denom = (n + t) as f64;
            for s in 0..NSYM {
                p[s] = p[s] * t as f64 / denom + c[s] as f64 / denom;
            }
        }
    }
    fn update(&mut self, y: usize) {
        for id in self.ctx_ids() {
            let fr = self.keys.binary_search(&id).ok();
            let frozen_has = fr.map_or(false, |ci| {
                (self.offs[ci]..self.offs[ci + 1]).any(|e| self.ent_sym[e as usize] as usize == y)
            });
            if !frozen_has && self.dget(id, y) == 0 {
                self.dinc(id, 28);
            }
            self.dinc(id, y);
            self.dinc(id, 27);
        }
    }
    fn step(&mut self, y: u8) -> f64 {
        let mut p = [0f64; NSYM];
        self.predict(&mut p);
        let y = y as usize;
        let mut py = p[y];
        if let Some(cm) = &self.copy {
            if cm.ml > 0 {
                let ps = cm.ring[(cm.mp & 4095) as usize] as usize;
                let cell = cm.cell(p[ps]);
                let [h, tr] = cm.stats[cell];
                let q = (h as f64 + 0.5) / (tr as f64 + 1.0);
                py = if y == ps {
                    q
                } else {
                    (1.0 - q) * p[y] / (1.0 - p[ps]).max(1e-12)
                };
            }
        }
        if self.online {
            if let Some(cm) = &mut self.copy {
                if cm.ml > 0 {
                    let ps = cm.ring[(cm.mp & 4095) as usize] as usize;
                    let cell = cm.cell(p[ps]);
                    let st = &mut cm.stats[cell];
                    st[1] += 1;
                    st[0] += (y == ps) as u32;
                }
                cm.push(y as u8);
            }
            self.update(y);
        }
        self.hist.push(y as u8);
        if self.hist.len() > 2 * WB_MAX {
            self.hist.drain(..WB_MAX);
        }
        -py.log2()
    }
}

// ---------------------------------------------------------------- stats
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Paired block statistics of d = a - b: (mean, t-style half-width, bootstrap 2.5%, 97.5%).
fn paired_block(a: &[f64], b: &[f64], bs: usize, seed: u64) -> (f64, f64, f64, f64) {
    assert_eq!(a.len(), b.len());
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let blocks: Vec<f64> = d.chunks_exact(bs).map(mean).collect();
    let nb = blocks.len();
    let m = mean(&blocks);
    let var = blocks.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (nb.max(2) - 1) as f64;
    let hw = 1.96 * (var / nb as f64).sqrt();
    let mut rng = Rng(seed);
    let mut boots: Vec<f64> = (0..2000)
        .map(|_| {
            (0..nb)
                .map(|_| blocks[(rng.next() % nb as u64) as usize])
                .sum::<f64>()
                / nb as f64
        })
        .collect();
    boots.sort_by(|x, y| x.partial_cmp(y).unwrap());
    (m, hw, boots[49], boots[1949])
}

fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(-1.0, |kb| kb / 1024.0)
}

fn write_f64s(path: &str, v: &[f64]) {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, b).expect("write dump");
}
fn read_f64s(path: &str) -> Vec<f64> {
    std::fs::read(path)
        .expect("read dump")
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

// ---------------------------------------------------------------- harness
trait Model: Clone {
    fn step(&mut self, s: u8) -> f64;
    fn bytes(&self) -> usize;
}
static NLOG: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
impl<const MUL: bool> Model for Cm<MUL> {
    fn step(&mut self, s: u8) -> f64 {
        Cm::step(self, s, NLOG.get_or_init(nlog_lut))
    }
    fn bytes(&self) -> usize {
        self.deployed_bytes()
    }
}
impl Model for Wb {
    fn step(&mut self, s: u8) -> f64 {
        Wb::step(self, s)
    }
    fn bytes(&self) -> usize {
        Wb::bytes(self)
    }
}

/// Prequential eval: fresh copy of the post-train snapshot, warm on WARM bytes unscored, then
/// score each byte before updating with it. Returns (per-byte log2 loss, µs/byte).
fn eval_slice<M: Model>(snap: &M, slice: &[u8]) -> (Vec<f64>, f64) {
    let mut m = snap.clone();
    for &s in &slice[..WARM] {
        m.step(s);
    }
    let mut out = Vec::with_capacity(slice.len() - WARM);
    let t0 = Instant::now();
    for &s in &slice[WARM..] {
        out.push(m.step(s));
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / out.len() as f64;
    (out, us)
}

fn report<M: Model>(
    snap: &M,
    name: &str,
    data: &[u8],
    slices: &[String],
    out: &str,
    train_s: f64,
    extra: &str,
) {
    let bytes = snap.bytes();
    assert!(bytes <= CAP, "{} deployed {} > cap", name, bytes);
    for sl in slices {
        let (a, b) = match sl.as_str() {
            "val" => VAL,
            "test" => TEST,
            "confirm" => CONFIRM,
            _ => panic!("slice {}", sl),
        };
        let (v, us) = eval_slice(snap, &data[a..b]);
        write_f64s(&format!("{}/{}__{}.f64", out, name, sl), &v);
        println!(
            "[RESULT] arm={} slice={} bpb={:.4} n={} us_per_byte={:.3} deployed={} train_s={:.1} rss_mb={:.0} {}",
            name,
            sl,
            mean(&v),
            v.len(),
            us,
            bytes,
            train_s,
            peak_rss_mb(),
            extra
        );
    }
}

fn cm_bytes_for(cfg: &Cfg, huff: &Huff) -> usize {
    let brown = (cfg.extra == Extra::Brown).then(|| BrownCodes {
        key: vec![0; BrownCodes::SLOTS],
        code: vec![0; BrownCodes::SLOTS],
        len: vec![0; BrownCodes::SLOTS],
        oov: (0, 0),
    });
    Cm::<false>::new(cfg.clone(), huff.clone(), brown, 1).deployed_bytes()
}

/// Arm 2C: Arm-1 experts, doubling suffix/word tables greedily until bytes match `target`.
fn fill_cfg(target: usize, huff: &Huff) -> Cfg {
    let mut cfg = Cfg::new(Extra::None);
    let pref = [
        Kind::O(5),
        Kind::O(6),
        Kind::Wp,
        Kind::W,
        Kind::O(4),
        Kind::O(3),
        Kind::O(2),
        Kind::O(1),
    ];
    let mut cur = cm_bytes_for(&cfg, huff);
    loop {
        let rem = target.saturating_sub(cur);
        let mut best: Option<(usize, usize)> = None; // (cost, expert idx)
        for (r, k) in pref.iter().enumerate() {
            let e = cfg.experts.iter().position(|x| x.0 == *k).unwrap();
            let cost = 2usize << cfg.experts[e].1;
            if cost <= rem && best.map_or(true, |(c, _)| cost > c) {
                best = Some((cost, e));
                let _ = r;
            }
        }
        match best {
            Some((c, e)) => {
                cfg.experts[e].1 += 1;
                cur += c;
            }
            None => break,
        }
    }
    assert_eq!(cur, cm_bytes_for(&cfg, huff));
    cfg
}

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter()
        .position(|a| a == k)
        .map(|i| args[i + 1].clone())
}

fn run_ci(dir: &str) {
    let mut files: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|f| f.ends_with(".f64"))
        .collect();
    files.sort();
    let mut by: HashMap<String, Vec<f64>> = HashMap::new();
    for f in &files {
        by.insert(
            f.trim_end_matches(".f64").to_string(),
            read_f64s(&format!("{}/{}", dir, f)),
        );
    }
    let pairs = std::env::var("CI_PAIRS").unwrap_or_default();
    for sl in ["val", "test", "confirm"] {
        for pr in pairs.split(';').filter(|p| !p.is_empty()) {
            let (a, b) = pr.split_once(',').unwrap();
            let (ka, kb) = (format!("{}__{}", a, sl), format!("{}__{}", b, sl));
            if let (Some(va), Some(vb)) = (by.get(&ka), by.get(&kb)) {
                for bs in [500usize, 4096] {
                    let (m, hw, lo, hi) = paired_block(va, vb, bs, 7);
                    println!(
                        "[CI] slice={} A={} B={} block={} mean(A-B)={:+.4} t95=[{:+.4},{:+.4}] boot95=[{:+.4},{:+.4}] bpbA={:.4} bpbB={:.4}",
                        sl, a, b, bs, m, m - hw, m + hw, lo, hi, mean(va), mean(vb)
                    );
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(d) = arg(&args, "--ci") {
        return run_ci(&d);
    }
    let path = arg(&args, "--text8").expect("--text8");
    let out = arg(&args, "--out").unwrap_or("/tmp/r4".into());
    std::fs::create_dir_all(&out).unwrap();
    let arm = arg(&args, "--arm").expect("--arm");
    let tag = arg(&args, "--tag").unwrap_or_default();
    let name = format!("{}{}", arm, tag);
    let slices: Vec<String> = arg(&args, "--slices")
        .unwrap_or("val,test,confirm".into())
        .split(',')
        .map(String::from)
        .collect();
    let raw = std::fs::read(&path).expect("read text8");
    assert_eq!(raw.len(), 100_000_000);
    let data: Vec<u8> = raw.iter().map(|&b| to_sym(b)).collect();
    drop(raw);
    let train = &data[TRAIN.0..TRAIN.1];
    let num = |k: &str, d: u32| arg(&args, k).map_or(d, |v| v.parse().unwrap());

    if arm.starts_with("wb") {
        let t0 = Instant::now();
        let mut wb = Wb::train(train, num("--order", 5) as usize);
        let fb = wb.frozen_bytes();
        match arm.as_str() {
            "wb-frozen" => {}
            "wb-online" => wb.make_online(CAP, false),
            "wb-copy" => wb.make_online(CAP, true),
            _ => panic!("arm"),
        }
        let ts = t0.elapsed().as_secs_f64();
        let extra = format!(
            "frozen_bytes={} delta_slots={} contexts={}",
            fb,
            wb.dkey.len(),
            wb.keys.len()
        );
        return report(&wb, &name, &data, &slices, &out, ts, &extra);
    }

    let mut freq = [0u64; NSYM];
    train.iter().for_each(|&s| freq[s as usize] += 1);
    let huff = Huff::build(&freq);
    let t0 = Instant::now();
    let (mut cfg, brown, binfo) = match arm.as_str() {
        "1a" | "1b" => (Cfg::new(Extra::None), None, String::new()),
        "2a" => {
            let br = build_brown(train, num("--vw", 4096) as usize, num("--k", 64) as usize);
            let info = format!(
                "brown_vw={} brown_k={} coverage={:.4} brown_s={:.1} mi_bits_K={:.4}",
                num("--vw", 4096),
                num("--k", 64),
                br.coverage,
                br.secs,
                br.final_mi_bits
            );
            if let Some(f) = arg(&args, "--dump-brown") {
                let s: String = br
                    .word_codes
                    .iter()
                    .map(|(h, c, l)| {
                        format!(
                            "{:016x} {:0w$b}\n",
                            h,
                            c >> (32 - (*l as u32).max(1)),
                            w = (*l as usize).max(1)
                        )
                    })
                    .collect();
                std::fs::write(f, s).unwrap();
            }
            (Cfg::new(Extra::Brown), Some(br.codes), info)
        }
        "2b" => (Cfg::new(Extra::Tern), None, String::new()),
        "2c-a" => (
            fill_cfg(cm_bytes_for(&Cfg::new(Extra::Brown), &huff), &huff),
            None,
            String::new(),
        ),
        "2c-b" => (
            fill_cfg(cm_bytes_for(&Cfg::new(Extra::Tern), &huff), &huff),
            None,
            String::new(),
        ),
        _ => panic!("unknown arm {}", arm),
    };
    cfg.lr_shift = num("--lr", cfg.lr_shift);
    cfg.limit = num("--limit", cfg.limit);
    cfg.terms = num("--terms", cfg.terms);
    cfg.tern_shift = num("--tshift", cfg.tern_shift);
    cfg.apm = num("--apm", cfg.apm as u32) == 1;
    cfg.sets = num("--sets", cfg.sets);
    cfg.bvar = num("--bvar", cfg.bvar);
    let info = format!(
        "huff_avg_depth={:.3} lr={} limit={} terms={} tshift={} apm={} sets={} bvar={} {} tables=[{}]",
        huff.avg_depth(&freq),
        cfg.lr_shift,
        cfg.limit,
        cfg.terms,
        cfg.tern_shift,
        cfg.apm,
        cfg.sets,
        cfg.bvar,
        binfo,
        cfg.experts.iter().map(|e| format!("{:?}:{}", e.0, e.1)).collect::<Vec<_>>().join(" ")
    );
    fn train_run<M: Model>(mut m: M, train: &[u8]) -> M {
        for &s in train {
            m.step(s);
        }
        m
    }
    if arm == "1b" {
        let m = train_run(Cm::<true>::new(cfg, huff, None, 1), train);
        let ts = t0.elapsed().as_secs_f64();
        let info = format!("{} breakdown=[{}]", info, m.table_breakdown());
        report(&m, &name, &data, &slices, &out, ts, &info);
    } else {
        let m = train_run(Cm::<false>::new(cfg, huff, brown, 1), train);
        let ts = t0.elapsed().as_secs_f64();
        let info = format!("{} breakdown=[{}]", info, m.table_breakdown());
        report(&m, &name, &data, &slices, &out, ts, &info);
    }
}

// ---------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;

    fn synth(n: usize, seed: u64) -> Vec<u8> {
        let words = [
            "the", "cat", "sat", "on", "mat", "a", "dog", "ran", "to", "house", "and", "of",
        ];
        let mut r = Rng(seed);
        let mut v = Vec::new();
        while v.len() < n {
            for &c in words[(r.next() % words.len() as u64) as usize].as_bytes() {
                v.push(to_sym(c));
            }
            v.push(0);
        }
        v.truncate(n);
        v
    }
    fn freq_of(d: &[u8]) -> [u64; NSYM] {
        let mut f = [0u64; NSYM];
        d.iter().for_each(|&s| f[s as usize] += 1);
        f
    }

    #[test]
    fn huffman_round_trip_and_kraft() {
        let d = synth(20_000, 3);
        let h = Huff::build(&freq_of(&d));
        let mut kraft = 0.0;
        for s in 0..NSYM {
            let bits: Vec<u8> = h.path[s].iter().map(|x| x.1).collect();
            assert_eq!(h.decode(&bits), s);
            kraft += 0.5f64.powi(bits.len() as i32);
        }
        assert!((kraft - 1.0).abs() < 1e-12);
        // more frequent symbols never get longer codes than rarer ones
        let f = freq_of(&d);
        for a in 0..NSYM {
            for b in 0..NSYM {
                if f[a] > f[b] {
                    assert!(h.path[a].len() <= h.path[b].len());
                }
            }
        }
    }

    #[test]
    fn csd_equals_multiply_when_exact_and_close_otherwise() {
        let mut r = Rng(9);
        for _ in 0..20_000 {
            let x = (r.next() % 4095) as i32 - 2047;
            let w = (r.next() as i32) >> 8;
            assert_eq!(csd_mul(w, x, 32), w as i64 * x as i64);
            // three random set bits -> exact with terms=3
            let w3 = ((1i32 << (r.next() % 20)) | (1 << (r.next() % 20)) | (1 << (r.next() % 20)))
                * if r.next() & 1 == 0 { 1 } else { -1 };
            assert_eq!(csd_mul(w3, x, 3), w3 as i64 * x as i64);
            let approx = csd_mul(w, x, 3) as f64;
            let exact = w as f64 * x as f64;
            assert!((approx - exact).abs() <= 0.125 * exact.abs() + 1e-9);
        }
    }

    #[test]
    fn lut_sanity() {
        let l = Luts::new();
        assert_eq!(l.squash[2048], 2048);
        for p in (64..4032).step_by(16) {
            let back = l.squash[(l.stretch[p] as i32 + 2048) as usize] as i32;
            assert!((back - p as i32).abs() <= 8, "{} -> {}", p, back);
        }
    }

    fn check_model<const MUL: bool>(cfg: Cfg, brown: Option<BrownCodes>) {
        let d = synth(30_000, 5);
        let h = Huff::build(&freq_of(&d));
        let nl = nlog_lut();
        let mut m = Cm::<MUL>::new(cfg, h, brown, 1);
        for (i, &s) in d.iter().enumerate() {
            if i % 997 == 0 {
                // no leakage: scored loss equals -log2 of the pre-update distribution at s
                let dist = m.distribution();
                let tot: f64 = dist.iter().sum();
                assert!((tot - 1.0).abs() < 1e-9, "sum {}", tot);
                let l = m.step(s, &nl);
                assert!((l + dist[s as usize].log2()).abs() < 1e-9);
            } else {
                m.step(s, &nl);
            }
        }
        assert!(m.deployed_bytes() <= CAP);
    }

    #[test]
    fn probabilities_normalise_and_scoring_is_prequential() {
        check_model::<false>(Cfg::new(Extra::None), None);
        check_model::<true>(Cfg::new(Extra::None), None);
        check_model::<false>(Cfg::new(Extra::Tern), None);
        let d = synth(30_000, 5);
        let br = build_brown(&d, 12, 4);
        check_model::<false>(Cfg::new(Extra::Brown), Some(br.codes));
    }

    #[test]
    fn prequential_no_future_leakage() {
        // losses up to t must not depend on bytes after t
        let a = synth(3000, 11);
        let mut b = a.clone();
        for s in b[2000..].iter_mut() {
            *s = (*s + 7) % NSYM as u8;
        }
        let h = Huff::build(&freq_of(&a));
        let snap = Cm::<false>::new(Cfg::new(Extra::Tern), h, None, 1);
        let (la, _) = eval_slice(&snap, &a);
        let (lb, _) = eval_slice(&snap, &b);
        assert_eq!(la[..2000 - WARM], lb[..2000 - WARM]);
        assert_ne!(la[2000 - WARM], lb[2000 - WARM]);
        let mut wb = Wb::train(&a, 3);
        wb.make_online(1 << 20, true);
        let (wa, _) = eval_slice(&wb, &a);
        let (wbb, _) = eval_slice(&wb, &b);
        assert_eq!(wa[..2000 - WARM], wbb[..2000 - WARM]);
    }

    #[test]
    fn witten_bell_normalises_online_and_frozen() {
        let d = synth(20_000, 2);
        let mut wb = Wb::train(&d[..10_000], 5);
        let mut p = [0f64; NSYM];
        let mut on = wb.clone();
        on.make_online(4 << 20, true);
        for &s in &d[10_000..12_000] {
            on.predict(&mut p);
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            on.step(s);
            wb.predict(&mut p);
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            wb.step(s);
        }
    }

    #[test]
    fn brown_recovers_synthetic_classes() {
        // grammar D N V D N V ...; words within a class are interchangeable
        let classes: [&[&str]; 3] = [
            &["the", "a", "an"],
            &["cat", "dog", "cow", "pig"],
            &["ran", "sat", "ate"],
        ];
        let mut r = Rng(4);
        let mut d = Vec::new();
        for i in 0..30_000 {
            let c = classes[i % 3];
            for &ch in c[(r.next() % c.len() as u64) as usize].as_bytes() {
                d.push(to_sym(ch));
            }
            d.push(0);
        }
        // K >= vocab: no windowed merges, so every merge sees full bigram info. (With tiny K,
        // D-only-incoming and V-only-outgoing singletons merge at exactly 0 MI loss -> ties.)
        let br = build_brown(&d, 10, 11);
        let code = |w: &str| {
            let mut h = 0u64;
            w.bytes().for_each(|b| h = word_step(h, to_sym(b)));
            br.codes.lookup(h)
        };
        let cpl =
            |a: (u32, u8), b: (u32, u8)| ((a.0 ^ b.0).leading_zeros()).min(a.1.min(b.1) as u32);
        for (ci, c) in classes.iter().enumerate() {
            for &w1 in c.iter() {
                for &w2 in c.iter() {
                    for (cj, c2) in classes.iter().enumerate() {
                        if ci == cj {
                            continue;
                        }
                        for &o in c2.iter() {
                            assert!(
                                cpl(code(w1), code(w2)) > cpl(code(w1), code(o)),
                                "{} {} vs {}",
                                w1,
                                w2,
                                o
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn byte_matched_control_within_one_percent() {
        let d = synth(20_000, 1);
        let h = Huff::build(&freq_of(&d));
        for ex in [Extra::Brown, Extra::Tern] {
            let t = cm_bytes_for(&Cfg::new(ex), &h);
            let c = cm_bytes_for(&fill_cfg(t, &h), &h);
            assert!(
                t <= CAP && c <= t && (t - c) as f64 / t as f64 <= 0.01,
                "{:?} {} {}",
                ex,
                t,
                c
            );
        }
    }
}
