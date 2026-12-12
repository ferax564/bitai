//! Frozen order-K Witten–Bell (PPM-lite, no exclusions) classical baseline over the declared
//! train alphabet. One counting pass over train, then counts are frozen into sorted compact
//! arrays (the resident inference table) and only read during val/test.
//!
//! P_k(y|c) = (C(c,y) + T(c) * P_{k-1}(y|suffix c)) / (N(c) + T(c)), P_{-1} = 1/|V|;
//! a context absent from the table (unseen or pruned) backs off fully: P_k = P_{k-1}.
//! Counting is integer; f64 is used only for the probabilities / BPB metrics.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::lm_data::Samples;

#[derive(Default)]
struct U32Hasher(u64);
impl Hasher for U32Hasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u32 keys")
    }
    fn write_u32(&mut self, x: u32) {
        self.0 = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

pub const MAX_ORDER: usize = 6;

pub struct WittenBellLm {
    pub order: usize,
    pub n_sym: usize,
    sym_of: [u8; 256], // byte -> symbol index, 255 = outside declared alphabet
    pow: [u32; MAX_ORDER + 1],
    base: [u32; MAX_ORDER + 2], // id(k, v) = base[k] + v, v < n_sym^k: unique u32 per context
    // Frozen table, sorted by key: context `i` owns entries offs[i]..offs[i+1].
    keys: Vec<u32>,
    offs: Vec<u32>,
    ent_sym: Vec<u8>,
    ent_cnt: Vec<u32>,
    pub min_count: u32,
    pub contexts_total: usize,
}

pub struct WbEval {
    pub bpb: f64,
    pub top1: f64,
    pub top5: f64,
    pub eval_us: f64,
    pub per_sample_bpb: Vec<f64>,
}

impl WittenBellLm {
    /// Count every (context, next) pair with `k = 0..=order` over `train`, then freeze. If
    /// `max_bytes > 0`, keep only contexts with `N(c) >= min_count`, choosing the smallest
    /// `min_count` whose resident table is `<= max_bytes`. (N is monotone under context extension,
    /// so pruning is suffix-closed.)
    pub fn train(train: &[u8], seen: &[usize], order: usize, max_bytes: usize) -> Self {
        assert!(order <= MAX_ORDER && !seen.is_empty() && seen.len() <= 255);
        let mut sym_of = [255u8; 256];
        for (i, &c) in seen.iter().enumerate() {
            sym_of[c] = i as u8;
        }
        let n_sym = seen.len();
        let mut pow = [1u32; MAX_ORDER + 1];
        let mut base = [0u32; MAX_ORDER + 2];
        for k in 1..=MAX_ORDER {
            pow[k] = pow[k - 1] * n_sym as u32;
        }
        for k in 0..=MAX_ORDER {
            base[k + 1] = base[k]
                .checked_add(pow[k])
                .expect("context ids overflow u32");
        }

        let mut counts: HashMap<u32, Vec<u32>, BuildHasherDefault<U32Hasher>> = HashMap::default();
        let syms: Vec<u8> = train.iter().map(|&b| sym_of[b as usize]).collect();
        for i in 0..syms.len() {
            let y = syms[i];
            assert!(y != 255, "train byte outside declared alphabet");
            let mut v = 0u32;
            for k in 0..=order.min(i) {
                if k > 0 {
                    v += syms[i - k] as u32 * pow[k - 1];
                }
                counts.entry(base[k] + v).or_insert_with(|| vec![0; n_sym])[y as usize] += 1;
            }
        }

        let mut ctxs: Vec<(u32, u32, u32)> = counts // (key, N, T)
            .iter()
            .map(|(&k, c)| {
                (
                    k,
                    c.iter().sum(),
                    c.iter().filter(|&&x| x > 0).count() as u32,
                )
            })
            .collect();
        let contexts_total = ctxs.len();
        let bytes_at = |m: u32| -> usize {
            ctxs.iter()
                .filter(|c| c.1 >= m)
                .map(|c| Self::ctx_bytes(c.2 as usize))
                .sum::<usize>()
                + 4
        };
        let mut min_count = 1u32;
        if max_bytes > 0 {
            // Bytes are non-increasing in min_count: binary search the smallest that fits.
            let (mut lo, mut hi) = (1u32, ctxs.iter().map(|c| c.1).max().unwrap_or(1) + 1);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if bytes_at(mid) <= max_bytes {
                    hi = mid
                } else {
                    lo = mid + 1
                }
            }
            min_count = lo;
        }
        ctxs.retain(|c| c.1 >= min_count);
        ctxs.sort_unstable_by_key(|c| c.0);

        let n_ent: usize = ctxs.iter().map(|c| c.2 as usize).sum();
        let mut m = WittenBellLm {
            order,
            n_sym,
            sym_of,
            pow,
            base,
            keys: Vec::with_capacity(ctxs.len()),
            offs: Vec::with_capacity(ctxs.len() + 1),
            ent_sym: Vec::with_capacity(n_ent),
            ent_cnt: Vec::with_capacity(n_ent),
            min_count,
            contexts_total,
        };
        m.offs.push(0);
        for &(key, _, _) in &ctxs {
            for (s, &c) in counts[&key].iter().enumerate() {
                if c > 0 {
                    m.ent_sym.push(s as u8);
                    m.ent_cnt.push(c);
                }
            }
            m.keys.push(key);
            m.offs.push(m.ent_sym.len() as u32);
        }
        if max_bytes > 0 {
            assert!(m.resident_bytes() <= max_bytes);
        }
        m
    }

    /// key u32 + offset u32 per context, (sym u8, count u32) per entry.
    fn ctx_bytes(t: usize) -> usize {
        8 + 5 * t
    }

    /// Exact bytes of the frozen inference table (= its serialized size: the four arrays dumped
    /// verbatim). Excludes the 256-byte symbol map and small constant headers.
    pub fn resident_bytes(&self) -> usize {
        self.keys.len() * 4 + self.offs.len() * 4 + self.ent_sym.len() + self.ent_cnt.len() * 4
    }

    pub fn n_contexts(&self) -> usize {
        self.keys.len()
    }

    /// Fills `p[..n_sym]` with P(.|context) (last `order` bytes used). A context byte outside the
    /// declared alphabet stops the recursion at the longest in-alphabet suffix.
    pub fn predict(&self, context: &[u8], p: &mut [f64]) {
        let p = &mut p[..self.n_sym];
        p.fill(1.0 / self.n_sym as f64);
        let mut v = 0u32;
        for k in 0..=self.order.min(context.len()) {
            if k > 0 {
                let s = self.sym_of[context[context.len() - k] as usize];
                if s == 255 {
                    break; // longer contexts cannot exist in the table
                }
                v += s as u32 * self.pow[k - 1];
            }
            let Ok(ci) = self.keys.binary_search(&(self.base[k] + v)) else {
                // Absent context: P_k = P_{k-1}. Longer ones are absent too (suffix-closed).
                break;
            };
            let (a, b) = (self.offs[ci] as usize, self.offs[ci + 1] as usize);
            let n: u64 = self.ent_cnt[a..b].iter().map(|&c| c as u64).sum();
            let t = (b - a) as f64;
            let denom = n as f64 + t;
            for q in p.iter_mut() {
                *q *= t / denom;
            }
            for e in a..b {
                p[self.ent_sym[e] as usize] += self.ent_cnt[e] as f64 / denom;
            }
        }
    }

    /// Native (uncalibrated) BPB, Top-1/Top-5 over the declared alphabet.
    pub fn evaluate<S: Samples>(&self, data: &S) -> WbEval {
        let n = data.len();
        let mut p = vec![0.0f64; self.n_sym];
        let mut per = Vec::with_capacity(n);
        let (mut t1, mut t5) = (0usize, 0usize);
        let t0 = std::time::Instant::now();
        for i in 0..n {
            self.predict(data.context(i), &mut p);
            let y = self.sym_of[data.target(i) as usize];
            assert!(y != 255, "eval target outside declared alphabet");
            let py = p[y as usize];
            let above = p.iter().filter(|&&q| q > py).count();
            let ties_before = p[..y as usize].iter().filter(|&&q| q == py).count();
            t1 += (above + ties_before == 0) as usize;
            t5 += (above + ties_before < 5) as usize;
            per.push(-py.log2());
        }
        let eval_us = t0.elapsed().as_secs_f64() / n.max(1) as f64 * 1e6;
        WbEval {
            bpb: per.iter().sum::<f64>() / n.max(1) as f64,
            top1: t1 as f64 / n.max(1) as f64,
            top5: t5 as f64 / n.max(1) as f64,
            eval_us,
            per_sample_bpb: per,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm_data::RawSplit;

    fn seen_of(t: &[u8]) -> Vec<usize> {
        let mut s = [false; 256];
        t.iter().for_each(|&b| s[b as usize] = true);
        (0..256).filter(|&c| s[c]).collect()
    }

    #[test]
    fn probabilities_sum_to_one_for_all_orders_and_pruning() {
        let text = b"the cat sat on the mat and the dog sat on the log so the cat ran ".repeat(40);
        let seen = seen_of(&text);
        let mut p = vec![0.0; seen.len()];
        for order in [0, 1, 3, 5, 6] {
            for max_b in [0usize, 600] {
                let m = WittenBellLm::train(&text, &seen, order, max_b);
                if max_b > 0 {
                    assert!(m.resident_bytes() <= max_b && (order < 3 || m.min_count > 1));
                }
                for ctx in [&b"the c"[..], b"xq zz", b"", b"on the l", b"tttttttt"] {
                    m.predict(ctx, &mut p);
                    let s: f64 = p.iter().sum();
                    assert!(
                        (s - 1.0).abs() < 1e-9,
                        "order {} max_b {} ctx {:?}: sum={}",
                        order,
                        max_b,
                        ctx,
                        s
                    );
                    assert!(p.iter().all(|&q| q > 0.0));
                }
            }
        }
    }

    #[test]
    fn witten_bell_matches_hand_computation_and_freezes() {
        // "abab": order 1. Context "a": N=2 (a->b twice, positions 1,3) ... count manually.
        let text = b"ababa".to_vec(); // order-1 pairs: a->b, b->a, a->b, b->a
        let seen = seen_of(&text); // [a, b]
        let m = WittenBellLm::train(&text, &seen, 1, 0);
        let mut p = vec![0.0; 2];
        m.predict(b"a", &mut p);
        // order 0: counts a=3,b=2, N=5,T=2: P0(a)=(3+2*.5)/7=4/7, P0(b)=3/7.
        // order 1 ctx "a": b=2, N=2,T=1: P1(a)=(0+1*4/7)/3=4/21, P1(b)=(2+3/7)/3=17/21.
        assert!(
            (p[0] - 4.0 / 21.0).abs() < 1e-12 && (p[1] - 17.0 / 21.0).abs() < 1e-12,
            "{:?}",
            p
        );
        // Frozen eval: evaluating twice gives identical per-sample values.
        let data = RawSplit {
            raw: b"abababab".to_vec(),
            context_len: 3,
        };
        let (e1, e2) = (m.evaluate(&data), m.evaluate(&data));
        assert_eq!(e1.per_sample_bpb, e2.per_sample_bpb);
        assert_eq!(e1.per_sample_bpb.len(), data.len());
        assert!(e1.top1 == 1.0);
    }
}
