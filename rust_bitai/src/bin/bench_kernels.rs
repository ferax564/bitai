//! Cache-realistic sparse-scoring microbenchmark: ColMajor i16 (scalar / NEON) vs packed
//! ternary WHT kernels (base-3 28/56 B, 2-bitplane 34/68 B per feature).
//!
//! Run: CARGO_TARGET_DIR=/tmp/bitai_target_agent2 cargo run --release --bin bench_kernels [-- --tokens N]
#[path = "../int_wht.rs"]
mod int_wht;

use int_wht::{ColMajorI16Matrix, HadamardMode, TernaryG128ColumnMatrix};
use std::hint::black_box;
use std::time::Instant;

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

/// One scorer = 1 matrix, or 2 class-disjoint compact halves when classes > 128.
enum Scorer {
    I16(ColMajorI16Matrix, bool), // (matrix, use_neon)
    Tern(Vec<TernaryG128ColumnMatrix>, bool),
}

impl Scorer {
    #[inline]
    fn score(&self, set: &[usize], out: &mut [i32; 256], tmp: &mut [i32; 256]) {
        match self {
            Scorer::I16(m, true) => m.score_sparse_into(set, out),
            Scorer::I16(m, false) => m.score_sparse_scalar(set, out),
            Scorer::Tern(qs, neon) => {
                let run = |q: &TernaryG128ColumnMatrix, o: &mut [i32; 256]| {
                    if *neon {
                        q.score_sparse_into(set, o)
                    } else {
                        q.score_sparse_scalar(set, o)
                    }
                };
                run(&qs[0], out);
                for q in &qs[1..] {
                    run(q, tmp);
                    for &c in &q.compact_classes {
                        out[c] = tmp[c];
                    }
                }
            }
        }
    }
    fn weight_bytes(&self) -> usize {
        match self {
            Scorer::I16(m, _) => m.memory_bytes(),
            Scorer::Tern(qs, _) => qs.iter().map(|q| q.memory_bytes()).sum(),
        }
    }
    fn alloc_bytes(&self) -> usize {
        match self {
            Scorer::I16(m, _) => m.allocated_bytes(),
            Scorer::Tern(qs, _) => qs.iter().map(|q| q.allocated_bytes()).sum(),
        }
    }
}

fn run_regime(nf: usize, nc: usize, k: usize, n_tok: usize, reps: usize, warm: usize) {
    println!(
        "\n=== Regime: {} features x {} classes, k={} active/token, {} tokens ===",
        nf, nc, k, n_tok
    );
    let mut rng = Sm(0xB17A1 ^ (nf * 1000 + nc) as u64);
    // Perceptron-like weights in [-127,127], ~25% exact zeros.
    let weights: Vec<i16> = (0..256 * nf)
        .map(|_| {
            if rng.below(4) == 0 {
                0
            } else {
                rng.below(255) as i16 - 127
            }
        })
        .collect();
    let classes: Vec<usize> = if nc == 65 {
        (32..97).collect()
    } else {
        (0..nc).collect()
    };

    let mut cols = vec![0i16; nf * nc];
    for f in 0..nf {
        for (ci, &c) in classes.iter().enumerate() {
            cols[f * nc + ci] = weights[c * nf + f];
        }
    }
    let i16m = ColMajorI16Matrix {
        n_features: nf,
        active_classes: classes.clone(),
        cols,
    };
    let tern = |mode: HadamardMode, neon: bool| {
        let qs = classes
            .chunks(128)
            .map(|ch| TernaryG128ColumnMatrix::from_current_weights(&weights, nf, mode, ch))
            .collect();
        Scorer::Tern(qs, neon)
    };
    let t0 = Instant::now();
    let mut scorers: Vec<(&str, Scorer)> = vec![
        ("ColMajor i16 (scalar)", Scorer::I16(i16m.clone(), false)),
        ("ColMajor i16 (NEON)", Scorer::I16(i16m, true)),
        (
            "Compact128 base-3 (NEON)",
            tern(HadamardMode::Compact128, true),
        ),
        (
            "CompactRes128 base-3 (NEON)",
            tern(HadamardMode::CompactResidual128, true),
        ),
        (
            "Compact2Bit128 (NEON)",
            tern(HadamardMode::Compact2Bit128, true),
        ),
        (
            "Compact2BitRes128 (NEON)",
            tern(HadamardMode::Compact2BitRes128, true),
        ),
    ];
    // Scalar i64 reference for the fastest-looking ternary layout (context row, not in the 6).
    scorers.push((
        "Compact128 base-3 (scalar i64)",
        tern(HadamardMode::Compact128, false),
    ));
    drop(weights);
    println!("  (built in {:.1}s)", t0.elapsed().as_secs_f64());

    let tokens: Vec<usize> = (0..n_tok * k).map(|_| rng.below(nf)).collect();

    // Parity: NEON vs scalar on the first 2000 tokens for every scorer pair.
    let parity_n = 2000.min(n_tok);
    let mut parity = Vec::new();
    for (_, s) in &scorers {
        let ok = (0..parity_n).all(|t| {
            let set = &tokens[t * k..(t + 1) * k];
            let (mut a, mut b, mut tmp) = ([0i32; 256], [0i32; 256], [0i32; 256]);
            s.score(set, &mut a, &mut tmp);
            match s {
                Scorer::I16(m, _) => m.score_sparse_scalar(set, &mut b),
                Scorer::Tern(qs, _) => {
                    qs[0].score_sparse_scalar(set, &mut b);
                    for q in &qs[1..] {
                        q.score_sparse_scalar(set, &mut tmp);
                        for &c in &q.compact_classes {
                            b[c] = tmp[c];
                        }
                    }
                }
            }
            a == b
        });
        parity.push(ok);
    }

    let mut times = vec![Vec::new(); scorers.len()];
    let mut checksum = 0i64;
    for rep in 0..warm + reps {
        for (si, (_, s)) in scorers.iter().enumerate() {
            let (mut out, mut tmp) = ([0i32; 256], [0i32; 256]);
            let st = Instant::now();
            for t in 0..n_tok {
                let set = black_box(&tokens[t * k..(t + 1) * k]);
                s.score(set, &mut out, &mut tmp);
                black_box(&mut out);
                checksum = checksum.wrapping_add(out[classes[t % nc]] as i64);
            }
            let us = st.elapsed().as_secs_f64() * 1e6 / n_tok as f64;
            if rep >= warm {
                times[si].push(us);
            }
        }
    }
    black_box(checksum);

    let med = |v: &Vec<f64>| {
        let mut s = v.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (s[s.len() / 2], s[0], s[s.len() - 1])
    };
    let bar = med(&times[1]).0;
    println!(
        "| Scorer | B/feat | Weights MB | Alloc MB | median µs/tok | min | max | vs NEON i16 | parity |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---|");
    for (si, (name, s)) in scorers.iter().enumerate() {
        let (m, lo, hi) = med(&times[si]);
        println!(
            "| {} | {:.0} | {:.2} | {:.2} | {:.3} | {:.3} | {:.3} | {:.2}x | {} |",
            name,
            s.weight_bytes() as f64 / nf as f64,
            s.weight_bytes() as f64 / 1048576.0,
            s.alloc_bytes() as f64 / 1048576.0,
            m,
            lo,
            hi,
            bar / m,
            if parity[si] { "PASS" } else { "FAIL" }
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str, d: usize| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let n_tok = get("--tokens", 100_000);
    let reps = get("--reps", 7);
    let warm = get("--warmup", 2);
    println!(
        "bench_kernels: {} predictions, {} warmup + {} interleaved timed repeats",
        n_tok, warm, reps
    );
    run_regime(4096, 65, 40, n_tok, reps, warm);
    run_regime(65536, 128, 64, n_tok, reps, warm);
    run_regime(65536, 256, 64, n_tok, reps, warm);
}
