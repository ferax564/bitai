#![allow(dead_code)]
/// Statistical functions for benchmark reporting.
/// No external crates — just basic math.

pub struct Stats {
    pub mean: f64,
    pub std: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub min: f64,
    pub max: f64,
    pub n: usize,
}

impl Stats {
    /// Compute statistics from a slice of f64 values.
    pub fn from_samples(samples: &[f64]) -> Self {
        let n = samples.len();
        assert!(n > 0, "Need at least one sample");

        let sum: f64 = samples.iter().sum();
        let mean = sum / n as f64;

        let min = samples.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

        if n == 1 {
            return Stats {
                mean,
                std: 0.0,
                ci_low: mean,
                ci_high: mean,
                min,
                max,
                n,
            };
        }

        let variance: f64 =
            samples.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1) as f64;
        let std = variance.sqrt();

        // 95% CI using t-distribution approximation
        // For n >= 10, t_{0.025} ≈ 2.262 (n=10), ≈ 2.228 (n=11), ≈ 1.96 (n→∞)
        // Use a simple lookup for small n
        let t_crit = t_critical_95(n);
        let margin = t_crit * std / (n as f64).sqrt();

        Stats {
            mean,
            std,
            ci_low: mean - margin,
            ci_high: mean + margin,
            min,
            max,
            n,
        }
    }

    /// Format as "mean ± std  [95% CI: low – high]".
    pub fn format_accuracy(&self) -> String {
        format!(
            "{:.4} ± {:.4}  [95% CI: {:.4} – {:.4}]",
            self.mean, self.std, self.ci_low, self.ci_high
        )
    }

    /// Format as time with appropriate unit.
    pub fn format_time_s(&self) -> String {
        format!("{:.4}s ± {:.4}s", self.mean, self.std)
    }

    /// Format as microseconds.
    pub fn format_time_us(&self) -> String {
        format!("{:.2}us ± {:.2}us", self.mean * 1e6, self.std * 1e6)
    }
}

/// t-critical value for 95% CI (two-tailed, alpha=0.05).
/// Lookup table for small sample sizes.
// ═══════════════════════════════════════════════════════════════════
// BPB (Bits-Per-Byte) evaluation utilities
// f64 used for METRICS ONLY — never for training.
// ═══════════════════════════════════════════════════════════════════

/// Log-sum-exp over integer scores (numerically stable).
/// Returns ln(sum(exp(scores[i]))) as f64.
pub fn log_sum_exp_i32(scores: &[i32]) -> f64 {
    let max_score = *scores.iter().max().unwrap() as f64;
    let sum_exp: f64 = scores.iter().map(|&s| ((s as f64) - max_score).exp()).sum();
    max_score + sum_exp.ln()
}

/// Compute bits-per-byte for a single prediction from integer scores.
/// BPP = -log2(P(target)) where P = softmax(scores / temperature).
///
/// Temperature is auto-calibrated as the standard deviation of the 256 scores.
/// This is necessary because integer perceptron scores are dot-product sums
/// (magnitude ~thousands), not log-probabilities. Without normalization, softmax
/// concentrates all mass on argmax, giving infinite BPB for every wrong prediction.
///
/// Note: this makes BPB comparable across integer models with different score
/// scales, but not directly comparable to float32 BPB (which uses true softmax).
pub fn bpb_from_scores(scores: &[i32], target: usize) -> f64 {
    let n = scores.len() as f64;
    let mean = scores.iter().map(|&s| s as f64).sum::<f64>() / n;
    let var = scores.iter().map(|&s| {
        let d = s as f64 - mean;
        d * d
    }).sum::<f64>() / n;
    let temperature = var.sqrt().max(1.0);

    // Compute log-softmax with temperature scaling
    let target_scaled = scores[target] as f64 / temperature;
    let max_s = scores.iter().map(|&s| s as f64 / temperature).fold(f64::NEG_INFINITY, f64::max);
    let log_sum = max_s + scores.iter()
        .map(|&s| (s as f64 / temperature - max_s).exp())
        .sum::<f64>()
        .ln();
    let log_prob = target_scaled - log_sum;
    -log_prob / std::f64::consts::LN_2
}

/// Top-k sampling with integer-weighted probabilities.
/// Selects from the top-k scoring classes using integer weights (no softmax).
/// `rng_val` is a random u64 used for weighted selection.
pub fn sample_top_k(scores: &[i32], k: usize, rng_val: u64) -> usize {
    let n = scores.len();
    let k = k.min(n);

    // Find top-k indices via repeated argmax (O(n*k), fine for k<=32, n=256)
    let mut selected = Vec::with_capacity(k);
    let mut used = vec![false; n];
    for _ in 0..k {
        let mut best_idx = 0;
        let mut best_val = i32::MIN;
        for j in 0..n {
            if !used[j] && scores[j] > best_val {
                best_val = scores[j];
                best_idx = j;
            }
        }
        selected.push((best_idx, best_val));
        used[best_idx] = true;
    }

    // Convert to positive integer weights: w[i] = score[i] - min_top_k_score + 1
    let min_score = selected.last().unwrap().1;
    let weights: Vec<u64> = selected
        .iter()
        .map(|&(_, s)| (s - min_score) as u64 + 1)
        .collect();
    let total: u64 = weights.iter().sum();

    // Weighted random selection
    let r = rng_val % total;
    let mut cumulative = 0u64;
    for (i, &w) in weights.iter().enumerate() {
        cumulative += w;
        if r < cumulative {
            return selected[i].0;
        }
    }
    selected[k - 1].0 // fallback
}

/// Compute BPB from float32 softmax probabilities (for Float32Lm).
pub fn bpb_from_prob(prob: f64) -> f64 {
    -(prob.max(1e-30)).log2()
}

/// Tie-consistent argmax and Top-K check (strict deterministic tie-break: lower class id wins,
/// matching first-argmax, eliminating inflated Top-5 on mass-tied zero logits).
#[inline]
pub fn top1_and_top5_consistent(scores: &[i32; 256], target: usize) -> (bool, bool) {
    let mut best_c = 0usize;
    let mut best_s = scores[0];
    let target_s = scores[target];
    let mut strictly_better = 0usize;
    for c in 0..256 {
        let s = scores[c];
        if s > best_s {
            best_s = s;
            best_c = c;
        }
        // Class c beats target if s > target_s, or ties with lower index
        if s > target_s || (s == target_s && c < target) {
            strictly_better += 1;
        }
    }
    (best_c == target, strictly_better < 5)
}

/// Exact calibrated BPB masked ONLY to active/seen classes (`seen_mask[c] == true`),
/// using a fixed scalar temperature `temp` fitted on a validation split.
pub fn bpb_masked_with_temp(scores: &[i32; 256], target: usize, seen_classes: &[usize], temp: f64) -> f64 {
    let inv_t = 1.0 / temp.max(1e-6);
    let mut max_s = f64::NEG_INFINITY;
    for &c in seen_classes {
        let v = scores[c] as f64 * inv_t;
        if v > max_s {
            max_s = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &c in seen_classes {
        sum_exp += (scores[c] as f64 * inv_t - max_s).exp();
    }
    let log_prob = (scores[target] as f64 * inv_t) - (max_s + sum_exp.ln());
    -log_prob / std::f64::consts::LN_2
}

/// Fit one scalar temperature T on validation logit vectors (minimizing masked NLL / BPB)
/// via coarse log-grid + golden-section refinement. Uses f64 for evaluation metrics only.
pub fn fit_validation_temperature(
    val_scores: &[[i32; 256]],
    val_targets: &[u8],
    seen_classes: &[usize],
) -> f64 {
    if val_scores.is_empty() || seen_classes.is_empty() {
        return 1.0;
    }
    let eval_t = |t: f64| -> f64 {
        let mut total = 0.0f64;
        for (sc, &tgt) in val_scores.iter().zip(val_targets.iter()) {
            total += bpb_masked_with_temp(sc, tgt as usize, seen_classes, t);
        }
        total / val_scores.len() as f64
    };

    // Coarse log sweep from 0.25 to 16384
    let mut best_log_t = 0.0f64;
    let mut best_bpb = f64::INFINITY;
    for step in -4..=28 {
        let log_t = (step as f64) * 0.5; // base 2: 2^-2 .. 2^14
        let t = 2.0f64.powf(log_t);
        let b = eval_t(t);
        if b < best_bpb {
            best_bpb = b;
            best_log_t = log_t;
        }
    }

    // Golden-section search on [best_log_t - 0.5, best_log_t + 0.5]
    let mut lo = best_log_t - 0.5;
    let mut hi = best_log_t + 0.5;
    let gr = 0.618_033_988_749_894_9f64;
    for _ in 0..16 {
        let m1 = hi - gr * (hi - lo);
        let m2 = lo + gr * (hi - lo);
        if eval_t(2.0f64.powf(m1)) < eval_t(2.0f64.powf(m2)) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    2.0f64.powf(0.5 * (lo + hi))
}

/// Paired McNemar chi-square statistic (with continuity correction) and two-sided normal z-score
/// comparing model A vs model B on the exact same test set.
/// `n10` = A correct & B wrong; `n01` = A wrong & B correct.
pub fn mcnemar_stats(n10: usize, n01: usize) -> (f64, f64) {
    let discordant = (n10 + n01) as f64;
    if discordant == 0.0 {
        return (0.0, 0.0);
    }
    let diff = (n10 as f64 - n01 as f64).abs();
    let chi2 = ((diff - 1.0).max(0.0)).powi(2) / discordant;
    let z = (n10 as f64 - n01 as f64) / discordant.sqrt();
    (chi2, z)
}

// ═══════════════════════════════════════════════════════════════════
// Statistical utilities
// ═══════════════════════════════════════════════════════════════════

fn t_critical_95(n: usize) -> f64 {
    let df = n - 1;
    match df {
        1 => 12.706,
        2 => 4.303,
        3 => 3.182,
        4 => 2.776,
        5 => 2.571,
        6 => 2.447,
        7 => 2.365,
        8 => 2.306,
        9 => 2.262,
        10 => 2.228,
        11 => 2.201,
        12 => 2.179,
        13 => 2.160,
        14 => 2.145,
        15 => 2.131,
        16..=20 => 2.086,
        21..=30 => 2.042,
        31..=50 => 2.009,
        51..=100 => 1.984,
        101..=250 => 1.972,
        _ => 1.960,
    }
}

// ═══════════════════════════════════════════════════════════════════
// Declared-alphabet evaluation, contiguous-block CI, greedy run lengths
// ═══════════════════════════════════════════════════════════════════

/// Top-1 / Top-5 restricted to the declared (train-derived) alphabet `seen_classes` (sorted).
/// Same tie-break as `top1_and_top5_consistent` (lower class id wins). A target outside the
/// declared alphabet can never be ranked, so it counts as a miss for both.
#[inline]
pub fn top1_and_top5_masked(scores: &[i32; 256], target: usize, seen_classes: &[usize]) -> (bool, bool) {
    if seen_classes.binary_search(&target).is_err() {
        return (false, false);
    }
    let ts = scores[target];
    let mut better = 0usize;
    for &c in seen_classes {
        let s = scores[c];
        if s > ts || (s == ts && c < target) {
            better += 1;
        }
    }
    (better == 0, better < 5)
}

/// Greedy consecutive-correct prediction run statistics (Track 3 speculative-drafting gate).
/// A "run" is a maximal streak of consecutive teacher-forced positions where Top-1 is correct.
pub struct RunLenStats {
    pub n_runs: usize,
    pub mean_run_len: f64,
    pub max_run_len: usize,
    /// Fraction of started runs (len >= 1) that reach length >= 4.
    pub frac_runs_ge4: f64,
    /// Fraction of ALL test positions that lie inside a run of length >= 4.
    pub frac_positions_in_run_ge4: f64,
    /// Fraction of ALL test positions i where i..i+4 are all correct (4-byte draft fully accepted).
    pub frac_positions_draft4_accept: f64,
}

pub fn run_length_stats(correct_mask: &[bool]) -> RunLenStats {
    let n = correct_mask.len();
    let mut runs: Vec<usize> = Vec::new();
    let mut cur = 0usize;
    for &c in correct_mask {
        if c {
            cur += 1;
        } else if cur > 0 {
            runs.push(cur);
            cur = 0;
        }
    }
    if cur > 0 {
        runs.push(cur);
    }
    let n_runs = runs.len();
    let total_in_runs: usize = runs.iter().sum();
    let ge4: Vec<usize> = runs.iter().copied().filter(|&r| r >= 4).collect();
    // A run of length r >= 4 contributes r - 3 start positions with 4 consecutive correct.
    let draft4: usize = ge4.iter().map(|&r| r - 3).sum();
    RunLenStats {
        n_runs,
        mean_run_len: if n_runs > 0 { total_in_runs as f64 / n_runs as f64 } else { 0.0 },
        max_run_len: runs.iter().copied().max().unwrap_or(0),
        frac_runs_ge4: if n_runs > 0 { ge4.len() as f64 / n_runs as f64 } else { 0.0 },
        frac_positions_in_run_ge4: ge4.iter().sum::<usize>() as f64 / n.max(1) as f64,
        frac_positions_draft4_accept: draft4 as f64 / n.max(1) as f64,
    }
}

/// Mean and 95% CI half-width over contiguous blocks of `block_size` samples, so that
/// neighbouring-byte autocorrelation does not shrink the interval. Trailing partial block dropped.
/// Returns (mean_over_full_blocks, t * std_blocks / sqrt(n_blocks)).
pub fn block_bootstrap_or_block_ci(per_sample_vals: &[f64], block_size: usize) -> (f64, f64) {
    let bs = block_size.max(1);
    let block_means: Vec<f64> = per_sample_vals
        .chunks_exact(bs)
        .map(|b| b.iter().sum::<f64>() / bs as f64)
        .collect();
    if block_means.is_empty() {
        return (0.0, 0.0);
    }
    let s = Stats::from_samples(&block_means);
    (s.mean, s.ci_high - s.mean)
}

/// Full detailed evaluation shared by every model with a per-context `[i32; 256]` scorer:
/// validation-fitted temperature, declared-alphabet Top-1/Top-5, masked CalBPB, per-sample
/// BPB (for block CI), correctness mask (for McNemar + run lengths), and eval timing.
pub struct DetailedEval {
    pub top1: f64,
    pub top5: f64,
    pub cal_bpb: f64,
    pub val_temp: f64,
    pub val_cal_bpb: f64,
    pub eval_us: f64,
    pub correct_mask: Vec<bool>,
    pub per_sample_bpb: Vec<f64>,
    pub run_len: RunLenStats,
}

/// Validation samples whose `[i32; 256]` scores are buffered to fit the temperature.
pub const TEMP_FIT_N: usize = 20_000;

/// Heap bytes held by `detailed_eval_with_scorer`: the T-fit score buffer plus the per-test
/// BPB / correctness arrays (val beyond `TEMP_FIT_N` and test are streamed).
pub fn streaming_eval_buffer_bytes(n_test: usize) -> usize {
    TEMP_FIT_N * std::mem::size_of::<[i32; 256]>() + n_test * (std::mem::size_of::<f64>() + 1)
}

pub fn detailed_eval_with_scorer<F, V, T>(
    mut score: F,
    val: &V,
    test: &T,
    seen_classes: &[usize],
) -> DetailedEval
where
    F: FnMut(&[u8], &mut [i32; 256]),
    V: crate::lm_data::Samples,
    T: crate::lm_data::Samples,
{
    // T fitted on first 20k val (only these scores are buffered); val CalBPB is then streamed
    // over the full val split with that T.
    let val_n = val.len().min(TEMP_FIT_N);
    let mut val_scores = Vec::with_capacity(val_n);
    let mut fit_targets = Vec::with_capacity(val_n);
    for i in 0..val_n {
        let mut sc = [0i32; 256];
        score(val.context(i), &mut sc);
        val_scores.push(sc);
        fit_targets.push(val.target(i));
    }
    let val_temp = fit_validation_temperature(&val_scores, &fit_targets, seen_classes);
    let mut val_bpb_sum: f64 = val_scores
        .iter()
        .zip(&fit_targets)
        .map(|(sc, &t)| bpb_masked_with_temp(sc, t as usize, seen_classes, val_temp))
        .sum();
    drop(val_scores);
    let mut sc = [0i32; 256];
    for i in val_n..val.len() {
        score(val.context(i), &mut sc);
        val_bpb_sum += bpb_masked_with_temp(&sc, val.target(i) as usize, seen_classes, val_temp);
    }
    let val_cal_bpb = val_bpb_sum / val.len().max(1) as f64;

    let n = test.len();
    let mut correct = 0usize;
    let mut top5 = 0usize;
    let mut correct_mask = vec![false; n];
    let mut per_sample_bpb = Vec::with_capacity(n);
    let mut scores = [0i32; 256];
    let t0 = std::time::Instant::now();
    for i in 0..n {
        score(test.context(i), &mut scores);
        let target = test.target(i) as usize;
        let (is_t1, is_t5) = top1_and_top5_masked(&scores, target, seen_classes);
        if is_t1 {
            correct += 1;
            correct_mask[i] = true;
        }
        if is_t5 {
            top5 += 1;
        }
        per_sample_bpb.push(bpb_masked_with_temp(&scores, target, seen_classes, val_temp));
    }
    let eval_us = t0.elapsed().as_secs_f64() / n.max(1) as f64 * 1e6;
    let run_len = run_length_stats(&correct_mask);
    DetailedEval {
        top1: correct as f64 / n.max(1) as f64,
        top5: top5 as f64 / n.max(1) as f64,
        cal_bpb: per_sample_bpb.iter().sum::<f64>() / n.max(1) as f64,
        val_temp,
        val_cal_bpb,
        eval_us,
        correct_mask,
        per_sample_bpb,
        run_len,
    }
}

/// Paired contiguous-block 95% CI of `mean(a - b)` on the SAME test stream (per-sample values
/// aligned by position). Returns (mean_diff_over_full_blocks, half_width). Negative = A lower.
pub fn paired_block_ci(vals_a: &[f64], vals_b: &[f64], block_size: usize) -> (f64, f64) {
    assert_eq!(vals_a.len(), vals_b.len(), "paired CI needs aligned per-sample arrays");
    let diff: Vec<f64> = vals_a.iter().zip(vals_b).map(|(a, b)| a - b).collect();
    block_bootstrap_or_block_ci(&diff, block_size)
}

/// Dump per-sample values as raw little-endian f64 (for offline paired block CIs).
pub fn write_f64s(path: &str, vals: &[f64]) -> std::io::Result<()> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes)
}

pub fn read_f64s(path: &str) -> std::io::Result<Vec<f64>> {
    let b = std::fs::read(path)?;
    assert!(b.len() % 8 == 0, "{} is not a whole number of f64s", path);
    Ok(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_lengths_basic() {
        // runs: 2, 5, 1  (n = 11)
        let m = [true, true, false, true, true, true, true, true, false, false, true];
        let r = run_length_stats(&m);
        assert_eq!(r.n_runs, 3);
        assert!((r.mean_run_len - 8.0 / 3.0).abs() < 1e-12);
        assert_eq!(r.max_run_len, 5);
        assert!((r.frac_runs_ge4 - 1.0 / 3.0).abs() < 1e-12);
        assert!((r.frac_positions_in_run_ge4 - 5.0 / 11.0).abs() < 1e-12);
        assert!((r.frac_positions_draft4_accept - 2.0 / 11.0).abs() < 1e-12);
        let e = run_length_stats(&[false, false]);
        assert_eq!(e.n_runs, 0);
    }

    #[test]
    fn masked_topk_ignores_unseen() {
        let mut s = [0i32; 256];
        s[200] = 100; // unseen class with top score must not beat target
        s[5] = 10;
        let seen = [3usize, 5, 7];
        assert_eq!(top1_and_top5_masked(&s, 5, &seen), (true, true));
        assert_eq!(top1_and_top5_masked(&s, 200, &seen), (false, false));
        // tie between 3 and 7 at 0: target 7 has class 5 and 3 ahead -> not top1, top5
        assert_eq!(top1_and_top5_masked(&s, 7, &seen), (false, true));
    }

    #[test]
    fn block_ci_wider_for_autocorrelated() {
        // perfectly autocorrelated in blocks of 10: per-sample CI would be far too narrow
        let v: Vec<f64> = (0..1000).map(|i| ((i / 10) % 2) as f64).collect();
        let (m, hw) = block_bootstrap_or_block_ci(&v, 100);
        assert!((m - 0.5).abs() < 1e-12);
        assert!(hw.abs() < 1e-12); // each 100-block averages exactly 0.5
        let (m2, hw2) = block_bootstrap_or_block_ci(&v, 10);
        assert!((m2 - 0.5).abs() < 1e-12 && hw2 > 0.05);
    }

    #[test]
    fn paired_ci_and_dump_roundtrip() {
        // b = a + 0.1 everywhere -> diff exactly -0.1, zero width
        let a: Vec<f64> = (0..1000).map(|i| (i % 7) as f64).collect();
        let b: Vec<f64> = a.iter().map(|x| x + 0.1).collect();
        let (m, hw) = paired_block_ci(&a, &b, 100);
        assert!((m + 0.1).abs() < 1e-12 && hw.abs() < 1e-9);
        let p = "/tmp/r2_agentc_test_roundtrip.bin";
        write_f64s(p, &a).unwrap();
        assert_eq!(read_f64s(p).unwrap(), a);
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn streaming_eval_matches_buffered_reference() {
        use crate::lm_data::{RawSplit, Samples};
        // deterministic toy scorer; > TEMP_FIT_N val samples so the streamed tail is exercised
        let mut raw = Vec::with_capacity(TEMP_FIT_N + 5_004);
        let mut x = 12345u64;
        for _ in 0..TEMP_FIT_N + 5_004 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            raw.push(b"abcd "[(x >> 60) as usize % 5]);
        }
        let val = RawSplit { raw: raw.clone(), context_len: 4 };
        let test = RawSplit { raw: raw[..3_004].to_vec(), context_len: 4 };
        let seen = [32usize, 97, 98, 99, 100];
        let scorer = |ctx: &[u8], sc: &mut [i32; 256]| {
            *sc = [0; 256];
            sc[ctx[3] as usize] += 7;
            sc[b' ' as usize] += 3 + (ctx[0] == b'a') as i32 * 5;
        };
        let det = detailed_eval_with_scorer(scorer, &val, &test, &seen);
        // buffered reference
        let all: Vec<([i32; 256], u8)> = (0..val.len())
            .map(|i| { let mut s = [0; 256]; scorer(val.context(i), &mut s); (s, val.target(i)) })
            .collect();
        let fit_s: Vec<[i32; 256]> = all[..TEMP_FIT_N].iter().map(|p| p.0).collect();
        let fit_t: Vec<u8> = all[..TEMP_FIT_N].iter().map(|p| p.1).collect();
        let t = fit_validation_temperature(&fit_s, &fit_t, &seen);
        let ref_bpb = all.iter().map(|(s, g)| bpb_masked_with_temp(s, *g as usize, &seen, t)).sum::<f64>()
            / all.len() as f64;
        assert_eq!(det.val_temp, t);
        assert!((det.val_cal_bpb - ref_bpb).abs() < 1e-9, "{} vs {}", det.val_cal_bpb, ref_bpb);
        assert_eq!(det.per_sample_bpb.len(), test.len());
    }
}
