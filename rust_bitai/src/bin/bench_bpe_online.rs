//! Round 3 Study A — byte-level BPE-1024 + pure-integer conjunction LM + prequential online
//! domain adaptation, head-to-head against token-level Witten–Bell (frozen / pruned / online).
//!
//! Zero crates. Integer-only training/online updates; f64 is used ONLY for metrics
//! (BPB, temperature fit, CIs) and Witten–Bell probabilities.
//!
//! Run: cargo run --release --bin bench_bpe_online -- --text8 /tmp/text8 \
//!        --shakes /tmp/shakespeare.txt --python /tmp/python_code.txt [--hidden 16384,32768]
#[path = "../int_wht.rs"]
#[allow(dead_code)]
mod int_wht;

use int_wht::{wht_inplace_i64, TernaryBitsBlock, TernaryG128Block, RAND_SIGNS_256};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

const V: usize = 1024;
const NPOS: usize = 8;
const IN_DIM: usize = NPOS * V;
const BLOCK: usize = 500;

// ---------------------------------------------------------------- utils
struct Rng(u64);
impl Rng {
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

#[derive(Default)]
struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}
type FxMap<K, V2> = HashMap<K, V2, BuildHasherDefault<Fx>>;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Random-stride permutation of 0..n (24 B state instead of an n-sized shuffle buffer).
struct CoprimeOrder {
    n: usize,
    cur: usize,
    stride: usize,
}
impl CoprimeOrder {
    fn new(n: usize, rng: &mut Rng) -> Self {
        let mut stride = if n > 4 {
            n / 4 + rng.below((n / 2).max(1))
        } else {
            1
        };
        while gcd(stride, n) != 1 {
            stride += 1;
        }
        CoprimeOrder {
            n,
            cur: rng.below(n),
            stride,
        }
    }
    fn next(&mut self) -> usize {
        let r = self.cur;
        self.cur = (self.cur + self.stride) % self.n;
        r
    }
}

// ---------------------------------------------------------------- BPE-1024
fn byte_class(b: u8) -> u8 {
    match b {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        b'0'..=b'9' => 1,
        b' ' => 2,
        _ => 3,
    }
}

/// Lossless pre-tokenization: a chunk is an optional single leading space + a maximal run of
/// one byte class (letters / digits); every other byte (punct, newline, extra spaces) is its own run.
fn chunk_ends(data: &[u8]) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let mut j = i;
        if data[j] == b' ' {
            j += 1;
        }
        if j < data.len() && byte_class(data[j]) <= 1 {
            let c = byte_class(data[j]);
            while j < data.len() && byte_class(data[j]) == c {
                j += 1;
            }
        } else if j == i {
            j += 1; // single "other" byte
        }
        ends.push(j);
        i = j;
    }
    ends
}

struct Bpe {
    rank: Vec<u16>, // [a*V + b] -> merged id (u16::MAX = no merge)
    vocab: Vec<Vec<u8>>,
}

impl Bpe {
    fn train(data: &[u8], n_merges: usize) -> Bpe {
        let mut wc: FxMap<&[u8], u64> = FxMap::default();
        let mut s = 0;
        for e in chunk_ends(data) {
            *wc.entry(&data[s..e]).or_insert(0) += 1;
            s = e;
        }
        let mut words: Vec<(Vec<u16>, u64)> = wc
            .into_iter()
            .map(|(w, c)| (w.iter().map(|&b| b as u16).collect(), c))
            .collect();
        words.sort(); // deterministic
        let mut vocab: Vec<Vec<u8>> = (0..256).map(|b| vec![b as u8]).collect();
        let mut rank = vec![u16::MAX; V * V];
        let mut pc = vec![0u64; V * V];
        for _ in 0..n_merges {
            pc.iter_mut().for_each(|x| *x = 0);
            for (w, c) in &words {
                for p in w.windows(2) {
                    pc[p[0] as usize * V + p[1] as usize] += c;
                }
            }
            let (mut best, mut bc) = (0usize, 0u64);
            for (i, &c) in pc.iter().enumerate() {
                if c > bc {
                    bc = c;
                    best = i;
                }
            }
            if bc < 2 {
                break;
            }
            let (a, b) = ((best / V) as u16, (best % V) as u16);
            let id = vocab.len() as u16;
            let mut nv = vocab[a as usize].clone();
            nv.extend_from_slice(&vocab[b as usize]);
            vocab.push(nv);
            rank[best] = id;
            for (w, _) in words.iter_mut() {
                Self::merge_pair(w, a, b, id);
            }
        }
        Bpe { rank, vocab }
    }

    fn merge_pair(w: &mut Vec<u16>, a: u16, b: u16, id: u16) {
        let mut out = 0;
        let mut i = 0;
        while i < w.len() {
            if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
                w[out] = id;
                i += 2;
            } else {
                w[out] = w[i];
                i += 1;
            }
            out += 1;
        }
        w.truncate(out);
    }

    fn encode_chunk(&self, chunk: &[u8]) -> Vec<u16> {
        let mut w: Vec<u16> = chunk.iter().map(|&b| b as u16).collect();
        loop {
            // merge ids grow with rank, so the lowest id = earliest merge
            let mut best = u16::MAX;
            let mut bp = (0, 0);
            for p in w.windows(2) {
                let r = self.rank[p[0] as usize * V + p[1] as usize];
                if r < best {
                    best = r;
                    bp = (p[0], p[1]);
                }
            }
            if best == u16::MAX {
                return w;
            }
            Self::merge_pair(&mut w, bp.0, bp.1, best);
        }
    }

    fn encode(&self, data: &[u8]) -> Vec<u16> {
        let mut cache: FxMap<&[u8], Vec<u16>> = FxMap::default();
        let mut out = Vec::with_capacity(data.len() / 3);
        let mut s = 0;
        for e in chunk_ends(data) {
            let c = &data[s..e];
            if let Some(t) = cache.get(c) {
                out.extend_from_slice(t);
            } else {
                let t = self.encode_chunk(c);
                out.extend_from_slice(&t);
                cache.insert(c, t);
            }
            s = e;
        }
        out
    }

    fn decode(&self, toks: &[u16]) -> Vec<u8> {
        toks.iter()
            .flat_map(|&t| self.vocab[t as usize].iter().copied())
            .collect()
    }

    fn tok_len(&self) -> Vec<u32> {
        let mut l: Vec<u32> = self.vocab.iter().map(|v| v.len() as u32).collect();
        l.resize(V, 1);
        l
    }
}

// ---------------------------------------------------------------- metrics
/// Per-token prequential record of one (model, stream) evaluation.
struct StreamEval {
    bits: Vec<f64>,
    top1: Vec<bool>,
    top5: usize,
    model_ns: u128, // time spent in features+scoring only (no f64 metric work)
}

impl StreamEval {
    fn new(n: usize) -> Self {
        StreamEval {
            bits: Vec::with_capacity(n),
            top1: Vec::with_capacity(n),
            top5: 0,
            model_ns: 0,
        }
    }
}

struct Row {
    model: String,
    stream: String,
    bpb: f64,
    top1: f64,
    top5: f64,
    draft4: f64,
    run4: f64,
    mean_acc4: f64,
    mb: f64,
    us_tok: f64,
}

fn draft_stats(top1: &[bool]) -> (f64, f64, f64) {
    let n = top1.len();
    if n < 4 {
        return (0.0, 0.0, 0.0);
    }
    // run_from[i] = consecutive correct tokens starting at i (teacher-forced = greedy draft)
    let mut run_from = vec![0usize; n + 1];
    for i in (0..n).rev() {
        run_from[i] = if top1[i] { run_from[i + 1] + 1 } else { 0 };
    }
    let m = n - 3;
    let acc4 = (0..m).filter(|&i| run_from[i] >= 4).count() as f64 / m as f64;
    let mean = (0..m).map(|i| run_from[i].min(4)).sum::<usize>() as f64 / m as f64;
    let (mut runs, mut long) = (0usize, 0usize);
    for i in 0..n {
        if top1[i] && (i == 0 || !top1[i - 1]) {
            runs += 1;
            if run_from[i] >= 4 {
                long += 1;
            }
        }
    }
    (acc4, long as f64 / runs.max(1) as f64, mean)
}

fn make_row(model: &str, stream: &str, ev: &StreamEval, n_bytes: usize, mb: f64) -> Row {
    let n = ev.bits.len() as f64;
    let (d4, r4, m4) = draft_stats(&ev.top1);
    Row {
        model: model.into(),
        stream: stream.into(),
        bpb: ev.bits.iter().sum::<f64>() / n_bytes as f64,
        top1: ev.top1.iter().filter(|&&b| b).count() as f64 / n * 100.0,
        top5: ev.top5 as f64 / n * 100.0,
        draft4: d4 * 100.0,
        run4: r4 * 100.0,
        mean_acc4: m4,
        mb,
        us_tok: ev.model_ns as f64 / 1000.0 / n,
    }
}

/// Paired contiguous-block CI on per-raw-byte bits: blocks of `BLOCK` tokens.
fn paired_block_ci(a: &[f64], b: &[f64], toks: &[u16], tl: &[u32]) -> (f64, f64, f64, usize) {
    assert_eq!(a.len(), b.len());
    let nb = a.len() / BLOCK;
    let d: Vec<f64> = (0..nb)
        .map(|k| {
            let r = k * BLOCK..(k + 1) * BLOCK;
            let bytes: u32 = toks[r.clone()].iter().map(|&t| tl[t as usize]).sum();
            (a[r.clone()].iter().sum::<f64>() - b[r].iter().sum::<f64>()) / bytes as f64
        })
        .collect();
    let m = d.iter().sum::<f64>() / nb as f64;
    let var = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (nb as f64 - 1.0).max(1.0);
    let h = 1.96 * (var / nb as f64).sqrt();
    (m, m - h, m + h, nb)
}

/// -log2 softmax(scores/T)[target]; also rank stats.
fn int_score_bits(scores: &[i32], target: usize, t: f64) -> f64 {
    let m = *scores.iter().max().unwrap() as f64;
    let z: f64 = scores.iter().map(|&s| ((s as f64 - m) / t).exp()).sum();
    (z.ln() - (scores[target] as f64 - m) / t) / std::f64::consts::LN_2
}

fn argmax_i32(s: &[i32]) -> usize {
    let mut b = 0;
    for c in 1..s.len() {
        if s[c] > s[b] {
            b = c;
        }
    }
    b
}

fn fit_temperature(scores: &[i32]) -> f64 {
    // scores: flattened [n][V+1], last entry = target
    let n = scores.len() / (V + 1);
    let nll = |t: f64| -> f64 {
        (0..n)
            .map(|i| {
                let r = &scores[i * (V + 1)..(i + 1) * (V + 1)];
                int_score_bits(&r[..V], r[V] as usize, t)
            })
            .sum::<f64>()
    };
    let (mut lo, mut hi) = (-4.0f64, 14.0f64); // ln T
    let g = 0.618_033_988_75;
    let (mut x1, mut x2) = (hi - g * (hi - lo), lo + g * (hi - lo));
    let (mut f1, mut f2) = (nll(x1.exp()), nll(x2.exp()));
    for _ in 0..50 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - g * (hi - lo);
            f1 = nll(x1.exp());
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + g * (hi - lo);
            f2 = nll(x2.exp());
        }
    }
    ((lo + hi) / 2.0).exp()
}

// ---------------------------------------------------------------- Witten–Bell over tokens
#[derive(Clone)]
struct WbNode {
    k: u8,
    total: u32,
    succ: Vec<(u16, u32)>, // sorted by token
}

#[derive(Clone)]
struct WittenBell {
    order: usize,
    map: FxMap<u64, u32>,
    nodes: Vec<WbNode>,
    uni: Vec<u32>,
    uni_total: u64,
    uni_types: u32,
}

fn ctx_key(hist: &[u16], k: usize) -> u64 {
    let mut key = k as u64;
    for &t in &hist[hist.len() - k..] {
        key = (key << 10) | t as u64;
    }
    key
}

impl WittenBell {
    fn new(order: usize) -> Self {
        WittenBell {
            order,
            map: FxMap::default(),
            nodes: Vec::new(),
            uni: vec![0; V],
            uni_total: 0,
            uni_types: 0,
        }
    }

    fn train(toks: &[u16], order: usize) -> Self {
        let mut wb = Self::new(order);
        for i in 0..toks.len() {
            wb.observe(&toks[i.saturating_sub(order)..i], toks[i]);
        }
        wb
    }

    /// Count `tok` after `hist` (most recent last) at every order; creates contexts as needed.
    fn observe(&mut self, hist: &[u16], tok: u16) {
        if self.uni[tok as usize] == 0 {
            self.uni_types += 1;
        }
        self.uni[tok as usize] += 1;
        self.uni_total += 1;
        for k in 1..self.order.min(hist.len() + 1) {
            let key = ctx_key(hist, k);
            let idx = match self.map.get(&key) {
                Some(&i) => i as usize,
                None => {
                    self.nodes.push(WbNode {
                        k: k as u8,
                        total: 0,
                        succ: Vec::new(),
                    });
                    self.map.insert(key, (self.nodes.len() - 1) as u32);
                    self.nodes.len() - 1
                }
            };
            let n = &mut self.nodes[idx];
            n.total += 1;
            match n.succ.binary_search_by_key(&tok, |e| e.0) {
                Ok(p) => n.succ[p].1 += 1,
                Err(p) => n.succ.insert(p, (tok, 1)),
            }
        }
    }

    fn predict(&self, hist: &[u16], p: &mut [f64]) {
        let t0 = self.uni_types as f64;
        let d0 = self.uni_total as f64 + t0;
        for w in 0..V {
            p[w] = (self.uni[w] as f64 + t0 / V as f64) / d0;
        }
        for k in 1..self.order.min(hist.len() + 1) {
            if let Some(&i) = self.map.get(&ctx_key(hist, k)) {
                let n = &self.nodes[i as usize];
                let t = n.succ.len() as f64;
                let d = n.total as f64 + t;
                let lam = t / d;
                p.iter_mut().for_each(|x| *x *= lam);
                for &(w, c) in &n.succ {
                    p[w as usize] += c as f64 / d;
                }
            }
        }
    }

    /// Compact resident layout: 16 B/context (key+total+offset), 6 B/successor (u16 tok + u32 count).
    fn resident_bytes(&self) -> usize {
        V * 4
            + self
                .nodes
                .iter()
                .map(|n| 16 + 6 * n.succ.len())
                .sum::<usize>()
    }

    /// Count-cutoff pruning of orders >= 2 until resident size <= `max_bytes`.
    fn pruned(&self, max_bytes: usize) -> (Self, u32) {
        for thr in [
            1u32, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 256, 512, 1024,
        ] {
            let keep = |n: &WbNode| n.k < 2 || n.total >= thr;
            let sz = V * 4
                + self
                    .nodes
                    .iter()
                    .filter(|n| keep(n))
                    .map(|n| 16 + 6 * n.succ.len())
                    .sum::<usize>();
            if sz <= max_bytes {
                let mut out = Self {
                    map: FxMap::default(),
                    nodes: Vec::new(),
                    ..self.clone()
                };
                for (&key, &i) in &self.map {
                    let n = &self.nodes[i as usize];
                    if keep(n) {
                        out.nodes.push(n.clone());
                        out.map.insert(key, (out.nodes.len() - 1) as u32);
                    }
                }
                return (out, thr);
            }
        }
        panic!("cannot prune Witten-Bell under {} bytes", max_bytes);
    }

    fn eval(&mut self, toks: &[u16], online: bool) -> StreamEval {
        let mut ev = StreamEval::new(toks.len());
        let mut p = vec![0f64; V];
        for i in 0..toks.len() {
            let hist = &toks[i.saturating_sub(self.order)..i];
            let t0 = Instant::now();
            self.predict(hist, &mut p);
            ev.model_ns += t0.elapsed().as_nanos();
            let tgt = toks[i] as usize;
            let pt = p[tgt];
            ev.bits.push(-pt.log2());
            let better = p.iter().filter(|&&x| x > pt).count();
            let am = (0..V).fold(0, |b, c| if p[c] > p[b] { c } else { b });
            ev.top1.push(am == tgt);
            ev.top5 += (better < 5) as usize;
            if online {
                self.observe(hist, toks[i]); // prequential: update AFTER scoring
            }
        }
        ev
    }
}

// ---------------------------------------------------------------- BitAi subword conjunction LM
struct ConjLayer {
    h: usize,
    cap: usize,
    keys: Vec<[u32; 3]>,
    arity: Vec<u8>,
    adj: Vec<Vec<u32>>, // input bit -> neurons containing it
    seen: HashSet<[u32; 3]>,
    dup_skips: usize,
    raw_fires: u64,
    capped: u64,
    calls: u64,
}

impl ConjLayer {
    fn new(h: usize, cap: usize) -> Self {
        ConjLayer {
            h,
            cap,
            keys: Vec::with_capacity(h),
            arity: Vec::with_capacity(h),
            adj: vec![Vec::new(); IN_DIM],
            seen: HashSet::new(),
            dup_skips: 0,
            raw_fires: 0,
            capped: 0,
            calls: 0,
        }
    }

    /// Recruit one deduplicated 2- or 3-literal conjunction of active inputs (30% triples;
    /// literals prefer the 4 most recent positions with prob 3/4).
    fn recruit(&mut self, active: &[usize], rng: &mut Rng) -> bool {
        if self.keys.len() >= self.h || active.len() < 2 {
            return false;
        }
        for _ in 0..6 {
            let arity = if active.len() >= 3 && rng.below(10) < 3 {
                3
            } else {
                2
            };
            let pool = if active.len() >= 4 && rng.below(4) != 0 {
                4
            } else {
                active.len()
            };
            let mut picked = [u32::MAX; 3];
            let mut np = 0;
            for _ in 0..12 {
                if np >= arity {
                    break;
                }
                let c = active[rng.below(pool)] as u32;
                if !picked[..np].contains(&c) {
                    picked[np] = c;
                    np += 1;
                }
            }
            if np < 2 {
                continue;
            }
            picked[..np].sort_unstable();
            if !self.seen.insert(picked) {
                self.dup_skips += 1;
                continue;
            }
            let id = self.keys.len() as u32;
            for &l in &picked[..np] {
                self.adj[l as usize].push(id);
            }
            self.keys.push(picked);
            self.arity.push(np as u8);
            return true;
        }
        false
    }

    /// Fire = all literals active; keep `cap` (triples first, then lowest id).
    fn forward(
        &self,
        active: &[usize],
        cnt: &mut [u8],
        touched: &mut Vec<u32>,
        out: &mut Vec<usize>,
    ) -> usize {
        touched.clear();
        for &i in active {
            for &n in &self.adj[i] {
                if cnt[n as usize] == 0 {
                    touched.push(n);
                }
                cnt[n as usize] += 1;
            }
        }
        touched.retain(|&n| {
            let ok = cnt[n as usize] == self.arity[n as usize];
            cnt[n as usize] = 0;
            ok
        });
        let m = touched.len();
        if m > self.cap {
            touched.select_nth_unstable_by_key(self.cap, |&n| (self.arity[n as usize] < 3, n));
        }
        out.extend(
            touched[..m.min(self.cap)]
                .iter()
                .map(|&n| IN_DIM + n as usize),
        );
        m
    }

    fn index_bytes(&self) -> usize {
        // inference CSR: 12 B/neuron key + 4 B per adjacency entry + 4 B offset per input bit
        self.keys.len() * 12
            + self.arity.iter().map(|&a| a as usize * 4).sum::<usize>()
            + IN_DIM * 4
    }
}

fn input_feats(hist: &[u16], out: &mut Vec<usize>) {
    out.clear();
    for (p, &t) in hist.iter().rev().take(NPOS).enumerate() {
        out.push(p * V + t as usize); // most recent first
    }
}

struct ConjTrainer {
    layer: ConjLayer,
    fd: usize,
    w: Vec<i16>,      // feature-major [fd][V]
    cached: Vec<i64>, // averaging accumulator, same layout
    ada: Vec<u32>,
    step: i64,
}

struct Scratch {
    inp: Vec<usize>,
    feats: Vec<usize>,
    cnt: Vec<u8>,
    touched: Vec<u32>,
    scores: Vec<i32>,
}

impl Scratch {
    fn new(h: usize) -> Self {
        Scratch {
            inp: Vec::new(),
            feats: Vec::new(),
            cnt: vec![0; h],
            touched: Vec::new(),
            scores: vec![0; V],
        }
    }
    fn features(&mut self, layer: &ConjLayer, hist: &[u16]) -> usize {
        input_feats(hist, &mut self.inp);
        self.feats.clear();
        self.feats.extend_from_slice(&self.inp);
        layer.forward(&self.inp, &mut self.cnt, &mut self.touched, &mut self.feats)
    }
}

#[inline]
fn score_rows(w: &[i16], feats: &[usize], scores: &mut [i32]) {
    scores.iter_mut().for_each(|s| *s = 0);
    for &f in feats {
        let row = &w[f * V..f * V + V];
        for (s, &x) in scores.iter_mut().zip(row) {
            *s += x as i32;
        }
    }
}

#[inline]
fn adaptive_step(ada: &mut u32) -> i16 {
    *ada = ada.saturating_add(1);
    let log2_g = 31 - (*ada).max(1).leading_zeros();
    ((2u32) >> ((log2_g / 2) as usize).min(5)).max(1) as i16
}

impl ConjTrainer {
    fn new(h: usize, cap: usize) -> Self {
        let fd = IN_DIM + h;
        ConjTrainer {
            layer: ConjLayer::new(h, cap),
            fd,
            w: vec![0; fd * V],
            cached: vec![0; fd * V],
            ada: vec![0; fd],
            step: 0,
        }
    }

    fn train(
        &mut self,
        toks: &[u16],
        total: usize,
        recruit: usize,
        settle: usize,
        seed: u64,
        tag: &str,
    ) {
        let n = toks.len() - 1; // sample j predicts toks[j+1]
        let mut rng = Rng(seed);
        let stride = (recruit / (2 * self.layer.h).max(1)).max(1);
        let mut order = CoprimeOrder::new(n, &mut rng);
        let mut s = Scratch::new(self.layer.h);
        let (mut err, mut corr, mut seen) = (0usize, 0usize, 0usize);
        let t0 = Instant::now();
        for e in 0..total {
            if e > 0 && e % n == 0 {
                order = CoprimeOrder::new(n, &mut rng);
            }
            if e == settle {
                self.cached.iter_mut().for_each(|x| *x = 0);
                self.step = 0;
                self.layer.raw_fires = 0;
                self.layer.capped = 0;
                self.layer.calls = 0;
            }
            let i = order.next() + 1;
            let m = s.features(&self.layer, &toks[i.saturating_sub(NPOS)..i]);
            self.layer.calls += 1;
            self.layer.raw_fires += m as u64;
            self.layer.capped += m.saturating_sub(self.layer.cap) as u64;
            score_rows(&self.w, &s.feats, &mut s.scores);
            let tgt = toks[i] as usize;
            let pred = argmax_i32(&s.scores);
            if pred == tgt {
                corr += 1;
            } else {
                err += 1;
                let sc = self.step;
                for &f in &s.feats {
                    let st = adaptive_step(&mut self.ada[f]);
                    let (ti, pi) = (f * V + tgt, f * V + pred);
                    self.w[ti] = self.w[ti].saturating_add(st);
                    self.cached[ti] += sc * st as i64;
                    self.w[pi] = self.w[pi].saturating_sub(st);
                    self.cached[pi] -= sc * st as i64;
                }
                if e < recruit && err % stride == 0 {
                    self.layer.recruit(&s.inp, &mut rng);
                }
            }
            self.step += 1;
            seen += 1;
            if (e + 1) % (total / 10).max(1) == 0 {
                eprintln!(
                    "[{}] exposures {}/{} train_top1={:.2}% recruited={}/{} dup={} fires/tok={:.1} {:.0}s",
                    tag, e + 1, total, corr as f64 * 100.0 / seen as f64, self.layer.keys.len(), self.layer.h,
                    self.layer.dup_skips, self.layer.raw_fires as f64 / self.layer.calls.max(1) as f64,
                    t0.elapsed().as_secs_f64()
                );
                corr = 0;
                seen = 0;
            }
        }
    }

    /// Averaged weights in feature-major i16, scaled by the largest power of 2 <= 16 that fits.
    fn averaged(&self) -> (Vec<i16>, i64) {
        let sc = self.step.max(1);
        let raw = |i: usize| (sc * self.w[i] as i64 - self.cached[i]) as i128;
        let mx = (0..self.w.len())
            .map(|i| (raw(i) / sc as i128).unsigned_abs())
            .max()
            .unwrap_or(0) as i64;
        let mut k = 16i64;
        while k > 1 && mx * k > i16::MAX as i64 {
            k /= 2;
        }
        let a = (0..self.w.len())
            .map(|i| {
                (raw(i) * k as i128 / sc as i128).clamp(i16::MIN as i128, i16::MAX as i128) as i16
            })
            .collect();
        (a, k)
    }
}

/// 8 x Compact2Bit128: per feature, 8 class-disjoint 128-wide randomized-WHT ternary blocks
/// (34 B each = 272 B/feature vs 2048 B in i16). Codec = int_wht's Compact2Bit128.
struct Packed8 {
    blocks: Vec<TernaryBitsBlock>, // [fd][8]
    clamped: usize,
}

impl Packed8 {
    fn from_i16(a: &[i16], fd: usize) -> Self {
        let mut blocks = vec![TernaryBitsBlock::ZERO; fd * 8];
        let mut clamped = 0;
        for f in 0..fd {
            for g in 0..8 {
                let col = &a[f * V + g * 128..f * V + g * 128 + 128];
                if col.iter().all(|&x| x == 0) {
                    continue;
                }
                // same as int_wht::compact_rwht with full = 16*avg: WHT(s*col*16) rounded >> 4
                let mut h = [0i32; 128];
                for s in 0..128 {
                    let v = col[s] as i32 * 16;
                    h[s] = if RAND_SIGNS_256[s] < 0 { -v } else { v };
                }
                int_wht::wht_inplace_i32(&mut h);
                for v in h.iter_mut() {
                    *v = if *v >= 0 {
                        (*v + 8) >> 4
                    } else {
                        -((-*v + 8) >> 4)
                    };
                }
                let (b, c) = TernaryG128Block::quantize_from_i32_checked(&h);
                clamped += c as usize;
                blocks[f * 8 + g] = TernaryBitsBlock::from_base3(&b);
            }
        }
        Packed8 { blocks, clamped }
    }

    fn score(&self, feats: &[usize], scores: &mut [i32]) {
        let mut acc = [[0i64; 128]; 8];
        for &f in feats {
            for g in 0..8 {
                self.blocks[f * 8 + g].accumulate_into(&mut acc[g]);
            }
        }
        for g in 0..8 {
            wht_inplace_i64(&mut acc[g]);
            for s in 0..128 {
                let v = (acc[g][s] >> 7) as i32;
                scores[g * 128 + s] = if RAND_SIGNS_256[s] < 0 { -v } else { v };
            }
        }
    }

    fn bytes(&self) -> usize {
        self.blocks.len() * 34
    }
}

enum Head<'a> {
    I16(&'a mut [i16]),
    Packed(&'a Packed8),
}

/// Prequential eval. `online_step = Some(s)`: after scoring token t, if argmax != t do a single
/// pure-integer perceptron update (+s true class, -s predicted class) on the active features.
fn conj_eval(
    layer: &ConjLayer,
    mut head: Head,
    toks: &[u16],
    t: f64,
    online_step: Option<i16>,
) -> StreamEval {
    let mut ev = StreamEval::new(toks.len());
    let mut s = Scratch::new(layer.h);
    for i in 0..toks.len() {
        let t0 = Instant::now();
        s.features(layer, &toks[i.saturating_sub(NPOS)..i]);
        match &head {
            Head::I16(w) => score_rows(w, &s.feats, &mut s.scores),
            Head::Packed(p) => p.score(&s.feats, &mut s.scores),
        }
        let pred = argmax_i32(&s.scores);
        ev.model_ns += t0.elapsed().as_nanos();
        let tgt = toks[i] as usize;
        ev.bits.push(int_score_bits(&s.scores, tgt, t));
        ev.top1.push(pred == tgt);
        let st = s.scores[tgt];
        ev.top5 += (s.scores.iter().filter(|&&x| x > st).count() < 5) as usize;
        if let (Some(step), Head::I16(w)) = (online_step, &mut head) {
            if pred != tgt {
                for &f in &s.feats {
                    w[f * V + tgt] = w[f * V + tgt].saturating_add(step);
                    w[f * V + pred] = w[f * V + pred].saturating_sub(step);
                }
            }
        }
    }
    ev
}

fn collect_val_scores(
    layer: &ConjLayer,
    w: Option<&[i16]>,
    p: Option<&Packed8>,
    toks: &[u16],
) -> Vec<i32> {
    let mut s = Scratch::new(layer.h);
    let mut out = Vec::with_capacity(toks.len() * (V + 1));
    for i in 0..toks.len() {
        s.features(layer, &toks[i.saturating_sub(NPOS)..i]);
        match (w, p) {
            (Some(w), _) => score_rows(w, &s.feats, &mut s.scores),
            (_, Some(p)) => p.score(&s.feats, &mut s.scores),
            _ => unreachable!(),
        }
        out.extend_from_slice(&s.scores);
        out.push(toks[i] as i32);
    }
    out
}

// ---------------------------------------------------------------- driver
struct Streams {
    names: Vec<&'static str>,
    test: Vec<Vec<u16>>,
    test_bytes: Vec<usize>,
    tune: Vec<Vec<u16>>, // online step-size tuning slices (disjoint from test), OOD only
}

struct ModelOut {
    rows: Vec<Row>,
    bits: Vec<(String, String, Vec<f64>)>, // (model, stream, per-token bits)
    log: Vec<String>,
}

fn arg<T: std::str::FromStr>(args: &[String], name: &str, def: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(def)
}

fn run_wb(train: &[u16], st: &Streams) -> ModelOut {
    let mut out = ModelOut {
        rows: vec![],
        bits: vec![],
        log: vec![],
    };
    for order in [3usize, 4] {
        let t0 = Instant::now();
        let full = WittenBell::train(train, order);
        let (pr, thr) = full.pruned(10_000_000);
        out.log.push(format!(
            "WB order {}: {} contexts, {:.2} MB unrestricted; pruned (min ctx count {}) {} contexts {:.2} MB; train {:.1}s",
            order, full.nodes.len(), full.resident_bytes() as f64 / 1e6, thr, pr.nodes.len(),
            pr.resident_bytes() as f64 / 1e6, t0.elapsed().as_secs_f64()
        ));
        for (lab, m) in [("unres", &full), ("le10MB", &pr)] {
            let mb = m.resident_bytes() as f64 / 1e6;
            for (si, name) in st.names.iter().enumerate() {
                let modes: &[bool] = if si == 0 { &[false] } else { &[false, true] };
                for &online in modes {
                    let mut mm = m.clone();
                    let ev = mm.eval(&st.test[si], online);
                    let mname = format!(
                        "WB{}-{}-{}",
                        order,
                        lab,
                        if online { "online" } else { "frozen" }
                    );
                    let mb_end = if online {
                        mm.resident_bytes() as f64 / 1e6
                    } else {
                        mb
                    };
                    out.rows
                        .push(make_row(&mname, name, &ev, st.test_bytes[si], mb_end));
                    out.bits.push((mname, name.to_string(), ev.bits));
                }
            }
        }
    }
    out
}

fn run_conj(
    train: &[u16],
    val: &[u16],
    st: &Streams,
    h: usize,
    cap: usize,
    passes: f64,
    steps: &[i16],
    seed: u64,
) -> ModelOut {
    let mut out = ModelOut {
        rows: vec![],
        bits: vec![],
        log: vec![],
    };
    let tag = format!("Conj{}K", h / 1024);
    let n = train.len() - 1;
    let total = (n as f64 * passes) as usize;
    let recruit = (n as f64 * 0.4) as usize;
    let settle = (total as f64 * 0.6) as usize;
    let t0 = Instant::now();
    let mut tr = ConjTrainer::new(h, cap);
    tr.train(train, total, recruit, settle, seed, &tag);
    let train_s = t0.elapsed().as_secs_f64();
    let (a, k) = tr.averaged();
    let l = &tr.layer;
    out.log.push(format!(
        "{}: n_train_tok={} exposures={} recruit<{} settle@{} train {:.0}s | recruited {}/{} (triples {}), dup_skips {}, \
         stationary fires/tok {:.1}, cap-suppressed/tok {:.1}, avg scale k={}",
        tag, n, total, recruit, settle, train_s, l.keys.len(), h, l.arity.iter().filter(|&&x| x == 3).count(),
        l.dup_skips, l.raw_fires as f64 / l.calls.max(1) as f64, l.capped as f64 / l.calls.max(1) as f64, k
    ));
    let packed = Packed8::from_i16(&a, tr.fd);
    let mb_i16 = (a.len() * 2 + l.index_bytes()) as f64 / 1e6;
    let mb_pk = (packed.bytes() + l.index_bytes()) as f64 / 1e6;
    let t_i16 = fit_temperature(&collect_val_scores(l, Some(&a), None, val));
    let t_pk = fit_temperature(&collect_val_scores(l, None, Some(&packed), val));
    out.log.push(format!(
        "{}: T(i16)={:.3} T(packed)={:.3} packed clamped blocks={} | MB i16={:.2} packed={:.2}",
        tag, t_i16, t_pk, packed.clamped, mb_i16, mb_pk
    ));
    for (si, name) in st.names.iter().enumerate() {
        let mut w = a.clone();
        let ev = conj_eval(l, Head::I16(&mut w), &st.test[si], t_i16, None);
        let m = format!("{}-i16-frozen", tag);
        out.rows
            .push(make_row(&m, name, &ev, st.test_bytes[si], mb_i16));
        out.bits.push((m, name.to_string(), ev.bits));
        let ev = conj_eval(l, Head::Packed(&packed), &st.test[si], t_pk, None);
        let m = format!("{}-pk8-frozen", tag);
        out.rows
            .push(make_row(&m, name, &ev, st.test_bytes[si], mb_pk));
        out.bits.push((m, name.to_string(), ev.bits));
        if si == 0 {
            continue;
        }
        // tune the online step on the disjoint tuning slice of this domain
        let mut best = (f64::MAX, steps[0]);
        for &sz in steps {
            let mut w = a.clone();
            let tune = &st.tune[si - 1];
            let ev = conj_eval(l, Head::I16(&mut w), tune, t_i16, Some(sz));
            let bpb = ev.bits.iter().sum::<f64>()
                / tune
                    .iter()
                    .map(|&t| tl_global()[t as usize] as usize)
                    .sum::<usize>() as f64;
            out.log.push(format!(
                "{} online tune {}: step={} (avg-weight units, scale k={}) tune BPB={:.4}",
                tag, name, sz, k, bpb
            ));
            if bpb < best.0 {
                best = (bpb, sz);
            }
        }
        let mut w = a.clone();
        let ev = conj_eval(
            l,
            Head::I16(&mut w),
            &st.test[si],
            t_i16,
            Some(best.1),
        );
        let m = format!("{}-i16-online", tag);
        out.log.push(format!(
            "{} {}: online step chosen = {} (avg-weight units, k={})",
            tag, name, best.1, k
        ));
        out.rows
            .push(make_row(&m, name, &ev, st.test_bytes[si], mb_i16));
        out.bits.push((m, name.to_string(), ev.bits));
    }
    out
}

static TOKLEN: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
fn tl_global() -> &'static [u32] {
    TOKLEN.get().expect("token lengths not set")
}

fn read_span(path: &str, a: usize, b: usize) -> Vec<u8> {
    let d = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {}", path, e));
    assert!(d.len() >= b, "{} has {} bytes < {}", path, d.len(), b);
    d[a..b].to_vec()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text8: String = arg(&args, "--text8", "/tmp/text8".to_string());
    let shakes: String = arg(&args, "--shakes", "/tmp/shakespeare.txt".to_string());
    let python: String = arg(&args, "--python", "/tmp/python_code.txt".to_string());
    let train_bytes: usize = arg(&args, "--train-bytes", 10_000_000);
    let passes: f64 = arg(&args, "--passes", 2.0);
    let cap: usize = arg(&args, "--cap", 256);
    let seed: u64 = arg(&args, "--seed", 1);
    let hidden: Vec<usize> = arg(&args, "--hidden", "16384,32768".to_string())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let steps: Vec<i16> = arg(&args, "--steps", "2,4,8,16".to_string())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();

    let full = std::fs::read(&text8).expect("text8");
    assert_eq!(
        full.len(),
        100_000_000,
        "text8 must be exactly 100,000,000 bytes"
    );
    let t0 = Instant::now();
    let bpe = Bpe::train(&full[..2_000_000], V - 256);
    println!(
        "BPE: {} tokens ({} merges) trained on text8[0..2M] in {:.1}s",
        bpe.vocab.len(),
        bpe.vocab.len() - 256,
        t0.elapsed().as_secs_f64()
    );
    TOKLEN.set(bpe.tok_len()).unwrap();

    let train_raw = &full[..train_bytes];
    let val_raw = &full[90_000_000..90_100_000];
    let test_raw = &full[95_000_000..95_100_000];
    let sh = std::fs::read(&shakes).expect("shakespeare");
    let py = std::fs::read(&python).expect("python");
    assert!(
        sh.len() >= 130_000 && py.len() >= 130_000,
        "OOD files too small"
    );
    let raws: [(&str, &[u8]); 7] = [
        ("text8-train", train_raw),
        ("text8-val", val_raw),
        ("text8-test", test_raw),
        ("shakespeare", &sh[..100_000]),
        ("python", &py[..100_000]),
        ("shakespeare-tune", &sh[100_000..130_000]),
        ("python-tune", &py[100_000..130_000]),
    ];
    let mut enc: Vec<Vec<u16>> = Vec::new();
    println!("\n| stream | bytes | tokens | bytes/token | lossless |");
    println!("|---|---|---|---|---|");
    for (name, r) in raws.iter() {
        let t = bpe.encode(r);
        let ok = bpe.decode(&t) == *r;
        assert!(ok, "BPE round-trip failed on {}", name);
        println!(
            "| {} | {} | {} | {:.3} | {} |",
            name,
            r.len(),
            t.len(),
            r.len() as f64 / t.len() as f64,
            ok
        );
        enc.push(t);
    }
    let st = Streams {
        names: vec!["text8", "shakespeare", "python"],
        test: vec![enc[2].clone(), enc[3].clone(), enc[4].clone()],
        test_bytes: vec![100_000, 100_000, 100_000],
        tune: vec![enc[5].clone(), enc[6].clone()],
    };
    let (train, val) = (&enc[0], &enc[1]);

    let outs: Vec<ModelOut> = std::thread::scope(|s| {
        let mut hs = vec![s.spawn(|| run_wb(train, &st))];
        for &h in &hidden {
            let (st, steps) = (&st, &steps);
            hs.push(s.spawn(move || run_conj(train, val, st, h, cap, passes, steps, seed)));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    println!();
    for o in &outs {
        for l in &o.log {
            println!("{}", l);
        }
    }
    for name in &st.names {
        println!(
            "\n### {} test (BPB per raw byte; byte-level text8 10M reference = 2.205)\n",
            name
        );
        println!("| model | BPB | Top-1 | Top-5 | P(4-draft acc) | P(run>=4) | mean acc/4 | Infer MB | µs/tok |");
        println!("|---|---|---|---|---|---|---|---|---|");
        for o in &outs {
            for r in o.rows.iter().filter(|r| r.stream == *name) {
                println!(
                    "| {} | {:.4} | {:.2}% | {:.2}% | {:.2}% | {:.2}% | {:.3} | {:.2} | {:.1} |",
                    r.model, r.bpb, r.top1, r.top5, r.draft4, r.run4, r.mean_acc4, r.mb, r.us_tok
                );
            }
        }
    }
    // paired CIs
    let bits: HashMap<(String, String), &Vec<f64>> = outs
        .iter()
        .flat_map(|o| o.bits.iter().map(|(m, s, b)| ((m.clone(), s.clone()), b)))
        .collect();
    let tl = tl_global();
    println!(
        "\n### Paired {}-token contiguous-block 95% CIs (mean BPB(A) - BPB(B))\n",
        BLOCK
    );
    println!("| stream | A | B | mean | 95% CI | blocks |");
    println!("|---|---|---|---|---|---|");
    let mut pairs: Vec<(String, String, String)> = vec![];
    let best_wb = |stream: &str, kind: &str| -> String {
        ["WB3-unres", "WB4-unres", "WB3-le10MB", "WB4-le10MB"]
            .iter()
            .map(|p| format!("{}-{}", p, kind))
            .filter(|m| bits.contains_key(&(m.clone(), stream.to_string())))
            .min_by(|a, b| {
                let s = |m: &String| bits[&(m.clone(), stream.to_string())].iter().sum::<f64>();
                s(a).partial_cmp(&s(b)).unwrap()
            })
            .unwrap()
    };
    let best_wb_cap = |stream: &str, kind: &str| -> String {
        ["WB3-le10MB", "WB4-le10MB"]
            .iter()
            .map(|p| format!("{}-{}", p, kind))
            .min_by(|a, b| {
                let s = |m: &String| bits[&(m.clone(), stream.to_string())].iter().sum::<f64>();
                s(a).partial_cmp(&s(b)).unwrap()
            })
            .unwrap()
    };
    for &h in &hidden {
        let tag = format!("Conj{}K", h / 1024);
        pairs.push((
            "text8".into(),
            format!("{}-i16-frozen", tag),
            best_wb_cap("text8", "frozen"),
        ));
        pairs.push((
            "text8".into(),
            format!("{}-i16-frozen", tag),
            best_wb("text8", "frozen"),
        ));
        pairs.push((
            "text8".into(),
            format!("{}-pk8-frozen", tag),
            format!("{}-i16-frozen", tag),
        ));
        for s in ["shakespeare", "python"] {
            pairs.push((
                s.into(),
                format!("{}-i16-online", tag),
                format!("{}-i16-frozen", tag),
            ));
            pairs.push((
                s.into(),
                format!("{}-i16-online", tag),
                best_wb(s, "online"),
            ));
            pairs.push((
                s.into(),
                format!("{}-i16-frozen", tag),
                best_wb_cap(s, "frozen"),
            ));
        }
    }
    for s in ["shakespeare", "python"] {
        pairs.push((s.into(), best_wb(s, "online"), best_wb(s, "frozen")));
    }
    for (s, a, b) in pairs {
        let si = st.names.iter().position(|&n| n == s).unwrap();
        let (m, lo, hi, nb) = paired_block_ci(
            bits[&(a.clone(), s.clone())],
            bits[&(b.clone(), s.clone())],
            &st.test[si],
            tl,
        );
        println!(
            "| {} | {} | {} | {:+.4} | [{:+.4}, {:+.4}] | {} |",
            s, a, b, m, lo, hi, nb
        );
    }
}

// ---------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_mixed() -> Vec<u8> {
        let mut s = b"First Citizen:\nBefore we proceed any further, hear me speak.\n\n\
            def f(x, y=3):\n    return {'a': x ** 2}  # comment\n\tif x != None: pass\r\n"
            .to_vec();
        s.extend(0u8..=255);
        s.extend(b"  double  spaces and   the quick brown fox 12345 abc123");
        s
    }

    #[test]
    fn bpe_roundtrip_synthetic_and_all_bytes() {
        let train: Vec<u8> = b"the cat sat on the mat the cat the dog ".repeat(200);
        let bpe = Bpe::train(&train, 50);
        assert!(bpe.vocab.len() > 256);
        for s in [synthetic_mixed(), train.clone(), Vec::new(), b" ".to_vec()] {
            assert_eq!(bpe.decode(&bpe.encode(&s)), s);
        }
        assert!(
            bpe.encode(&train).len() < train.len() / 2,
            "BPE should compress its training text"
        );
    }

    #[test]
    fn bpe1024_roundtrip_on_all_three_domains() {
        // Real-corpus check (paths as on the benchmark VM); skips if the files are absent.
        let (Ok(t8), Ok(sh), Ok(py)) = (
            std::fs::read("/tmp/text8"),
            std::fs::read("/tmp/shakespeare.txt"),
            std::fs::read("/tmp/python_code.txt"),
        ) else {
            eprintln!(
                "SKIP: /tmp/text8, /tmp/shakespeare.txt, /tmp/python_code.txt not all present"
            );
            return;
        };
        let bpe = Bpe::train(&t8[..2_000_000], V - 256);
        assert_eq!(bpe.vocab.len(), V);
        for d in [&t8[95_000_000..95_100_000], &sh[..], &py[..]] {
            let t = bpe.encode(d);
            assert!(t.iter().all(|&x| (x as usize) < V));
            assert_eq!(bpe.decode(&t), d);
        }
    }

    #[test]
    fn witten_bell_is_normalized_frozen_and_online() {
        let mut rng = Rng(11);
        let toks: Vec<u16> = (0..5000).map(|_| rng.below(40) as u16).collect();
        let mut wb = WittenBell::train(&toks, 4);
        let mut p = vec![0f64; V];
        for hist in [
            &toks[..0],
            &toks[10..11],
            &toks[100..103],
            &[999u16, 1000, 1001][..],
        ] {
            wb.predict(hist, &mut p);
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            assert!(p.iter().all(|&x| x > 0.0));
        }
        let ev = wb.eval(&toks[..300], true);
        assert_eq!(ev.bits.len(), 300);
        wb.predict(&toks[100..103], &mut p);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let (pr, _) = wb.pruned(wb.resident_bytes() / 2);
        assert!(pr.resident_bytes() <= wb.resident_bytes() / 2);
        pr.predict(&toks[100..103], &mut p);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn prequential_online_wb_scores_before_update() {
        // A brand-new token must get the same probability frozen or online on first sight.
        let toks: Vec<u16> = (0..2000u32).map(|i| (i % 10) as u16).collect();
        let wb = WittenBell::train(&toks, 3);
        let stream = [500u16, 500, 500, 500];
        let f = wb.clone().eval(&stream, false);
        let o = wb.clone().eval(&stream, true);
        assert_eq!(f.bits[0], o.bits[0]);
        assert!(
            o.bits[3] < f.bits[3],
            "online must learn the repeated token"
        );
    }

    #[test]
    fn coprime_order_is_a_permutation() {
        let mut rng = Rng(7);
        for n in [1usize, 2, 3, 97, 1000, 1024] {
            let mut o = CoprimeOrder::new(n, &mut rng);
            let mut v: Vec<usize> = (0..n).map(|_| o.next()).collect();
            v.sort_unstable();
            assert_eq!(v, (0..n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn conj_layer_dedups_and_caps_triples_first() {
        let mut l = ConjLayer::new(64, 2);
        let mut rng = Rng(3);
        let active = vec![5usize, 1024 + 9, 2048 + 7, 3072 + 1];
        for _ in 0..200 {
            l.recruit(&active, &mut rng);
        }
        // 4 literals: C(4,2)+C(4,3) = 10 distinct conjunctions max
        assert!(l.keys.len() <= 10 && l.keys.len() >= 6, "{}", l.keys.len());
        let mut cnt = vec![0u8; 64];
        let (mut t, mut out) = (Vec::new(), Vec::new());
        let m = l.forward(&active, &mut cnt, &mut t, &mut out);
        assert_eq!(
            m,
            l.keys.len(),
            "all recruited conjunctions must fire on their own context"
        );
        assert_eq!(out.len(), 2);
        if l.arity.iter().filter(|&&a| a == 3).count() >= 2 {
            assert!(out.iter().all(|&f| l.arity[f - IN_DIM] == 3));
        }
        assert!(cnt.iter().all(|&c| c == 0), "scratch must be reset");
        out.clear();
        assert_eq!(l.forward(&active[..1], &mut cnt, &mut t, &mut out), 0);
    }

    #[test]
    fn packed8_reconstructs_one_hot_columns() {
        let fd = 2;
        let mut a = vec![0i16; fd * V];
        a[517] = 1000; // feature 0 -> class 517
        a[V + 3] = -800; // feature 1 -> class 3
        a[V + 900] = 600;
        let p = Packed8::from_i16(&a, fd);
        let mut s = vec![0i32; V];
        p.score(&[0], &mut s);
        assert_eq!(argmax_i32(&s), 517);
        assert!((s[517] - 1000).abs() < 50, "{}", s[517]);
        p.score(&[1], &mut s);
        assert_eq!(argmax_i32(&s), 900);
        assert!(s[3] < -700);
        assert_eq!(p.bytes(), fd * 8 * 34);
    }

    #[test]
    fn conj_trainer_learns_a_deterministic_sequence_and_online_adapts() {
        let toks: Vec<u16> = (0..6000u32)
            .map(|i| [3u16, 17, 900, 42, 17, 5][(i % 6) as usize])
            .collect();
        let mut tr = ConjTrainer::new(256, 64);
        tr.train(&toks, 20000, 4000, 12000, 1, "test");
        let (a, k) = tr.averaged();
        assert!(k >= 1);
        let mut w = a.clone();
        let ev = conj_eval(&tr.layer, Head::I16(&mut w), &toks[..600], 50.0, None);
        let acc = ev.top1.iter().filter(|&&b| b).count() as f64 / 600.0;
        assert!(acc > 0.95, "acc {}", acc);
        // new domain: online must beat frozen
        let ood: Vec<u16> = (0..3000u32)
            .map(|i| [700u16, 701, 702][(i % 3) as usize])
            .collect();
        let mut w1 = a.clone();
        let f = conj_eval(&tr.layer, Head::I16(&mut w1), &ood, 50.0, None);
        let mut w2 = a.clone();
        let o = conj_eval(
            &tr.layer,
            Head::I16(&mut w2),
            &ood,
            50.0,
            Some(4 * k as i16),
        );
        let s = |e: &StreamEval| e.bits.iter().sum::<f64>();
        assert!(s(&o) < s(&f), "online {} vs frozen {}", s(&o), s(&f));
    }

    #[test]
    fn paired_ci_and_draft_stats() {
        let toks = vec![1u16; 2000];
        let tl = vec![2u32; V];
        let a = vec![1.0f64; 2000];
        let b = vec![0.5f64; 2000];
        let (m, lo, hi, nb) = paired_block_ci(&a, &b, &toks, &tl);
        assert_eq!(nb, 4);
        assert!((m - 0.25).abs() < 1e-12 && lo <= m && hi >= m);
        let t = [true, true, true, true, false, true, true, false];
        let (acc4, run4, mean) = draft_stats(&t);
        assert!((acc4 - 1.0 / 5.0).abs() < 1e-12);
        assert!((run4 - 0.5).abs() < 1e-12);
        assert!(mean > 0.0);
    }
}
