#![allow(dead_code)]
/// Phase 19 (v3, Fable-audited): Pure-Integer Sparse Ternary Conjunction Network
///
/// Implements Fable 5.2's audit fixes and diagnostic controls:
///   1. Real canonical `HashSet<[u32; 3]>` deduplication in conjunction recruitment.
///   2. Layer-2 recruitment strictly requires >=1 active Layer-1 neuron (prevents L2
///      from silently recruiting raw-position bigrams).
///   3. Inhibitory sculpting gated behind `sculpt_enable: bool` (default OFF per Fable).
///   4. Live `fire_count` tracking & `dead_neuron_counts()` diagnostic.
///   5. Split quantization diagnostic (`OutputScorer::Split`) to separate skip-column
///      vs hidden-column quantization loss on residual models, plus honest `ColMajorI16`
///      baseline, tie-consistent Top-5, calibrated masked BPB, and paired McNemar masks.

use std::collections::HashSet;

use crate::int_wht::{ColMajorI16Matrix, HadamardMode, TernaryG128ColumnMatrix};
use crate::lm_data::{Samples, VecSamples};
use crate::rng::Rng;
use crate::stats;

#[inline]
fn char_class(byte: u8) -> u8 {
    match byte {
        b'a' | b'e' | b'i' | b'o' | b'u' => 0x01 | 0x08 | 0x80,
        b'A' | b'E' | b'I' | b'O' | b'U' => 0x01 | 0x04 | 0x80,
        b'a'..=b'z' => 0x02 | 0x08 | 0x80,
        b'A'..=b'Z' => 0x02 | 0x04 | 0x80,
        b'0'..=b'9' => 0x10,
        b' ' | b'\t' | b'\n' | b'\r' => 0x40,
        _ => 0x20,
    }
}

pub use crate::stats::DetailedEval;

struct TernaryNeuron {
    recruited: bool,
    threshold: i16,
    synapses: Vec<(u32, i8, i8)>, // (input_idx, counter, ternary_weight in {-1, 0, +1})
    fire_count: u32,  // selected (survived the cap), stationary phase
    match_count: u32, // reached threshold (before the cap), stationary phase
}

/// Which matching neurons survive the `max_active_out` cap. Training and inference share it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectPolicy {
    /// Input-adjacency scan order (original behaviour).
    First,
    /// Per-token deterministic hash priority: `mix(neuron_idx ^ hash(active inputs))`.
    Shuffled,
    /// 3-literal before 2-literal, ties by neuron index.
    TriplesFirst,
}

impl SelectPolicy {
    pub fn parse(s: &str) -> Self {
        match s {
            "first" => SelectPolicy::First,
            "shuffled" => SelectPolicy::Shuffled,
            "triples-first" => SelectPolicy::TriplesFirst,
            o => panic!("--dfa-select must be first | shuffled | triples-first (got {})", o),
        }
    }
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Per-arity stationary-phase diagnostics (index 0 = 2-literal, 1 = 3-literal).
#[derive(Clone, Debug, Default)]
pub struct ArityDiag {
    pub recruited: [usize; 2],
    pub never_matched: [usize; 2],
    pub matched_never_selected: [usize; 2],
    pub raw_matches: [u64; 2],
    pub selected: [u64; 2],
    pub forward_calls: u64,
}

struct SparseTernaryLayer {
    in_dim: usize,
    out_dim: usize,
    max_active_out: usize,
    dead_zone: i8,
    counter_clip: i8,
    max_synapses: usize,
    conjunction_arity: usize,
    select: SelectPolicy,

    neurons: Vec<TernaryNeuron>,
    next_recruit: usize,
    recruited_keys: HashSet<[u32; 3]>,
    duplicate_skips: usize,
    // Astra recruitment diagnostics (training forward only, reset at settle):
    forward_calls: u64,
    raw_fires: u64,     // neurons reaching threshold, before the max_active_out cap
    cap_suppressed: u64, // of those, dropped by the cap

    // Inverted index: input_adj[inp] = list of (neuron_idx, weight in {-1, +1})
    input_adj: Vec<Vec<(u32, i8)>>,

    // Reusable scratch buffer
    touched: Vec<u32>,
}

impl SparseTernaryLayer {
    fn new(
        in_dim: usize,
        out_dim: usize,
        max_active_out: usize,
        dead_zone: i8,
        conjunction_arity: usize,
    ) -> Self {
        let mut neurons = Vec::with_capacity(out_dim);
        for _ in 0..out_dim {
            neurons.push(TernaryNeuron {
                recruited: false,
                threshold: conjunction_arity as i16,
                synapses: Vec::with_capacity(8),
                fire_count: 0,
                match_count: 0,
            });
        }
        SparseTernaryLayer {
            in_dim,
            out_dim,
            max_active_out,
            dead_zone,
            counter_clip: 31,
            max_synapses: 8,
            conjunction_arity: conjunction_arity.max(2),
            select: SelectPolicy::First,
            neurons,
            next_recruit: 0,
            recruited_keys: HashSet::with_capacity(out_dim * 2),
            duplicate_skips: 0,
            forward_calls: 0,
            raw_fires: 0,
            cap_suppressed: 0,
            input_adj: vec![Vec::new(); in_dim],
            touched: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn set_adj(&mut self, inp: usize, neuron_idx: u32, new_w: i8) {
        let list = &mut self.input_adj[inp];
        if let Some(pos) = list.iter().position(|&(n, _)| n == neuron_idx) {
            if new_w == 0 {
                list.swap_remove(pos);
            } else {
                list[pos].1 = new_w;
            }
        } else if new_w != 0 {
            list.push((neuron_idx, new_w));
        }
    }

    /// Recruit one unused neuron as a deduplicated conjunction of 2 or 3 active inputs.
    /// If `must_include_below` is `Some(limit)`, guarantees at least one synapse has `inp < limit`
    /// (used in Layer 2 to strictly require at least one active Layer-1 neuron).
    fn recruit_from_active(
        &mut self,
        active_in: &[usize],
        prefer_prefix: usize,
        must_include_below: Option<usize>,
        rng: &mut Rng,
    ) -> bool {
        if self.next_recruit >= self.out_dim || active_in.len() < 2 {
            return false;
        }

        // Count elements strictly below `must_include_below` if requested
        let mut below_count = 0usize;
        if let Some(limit) = must_include_below {
            for &inp in active_in {
                if inp < limit {
                    below_count += 1;
                }
            }
            if below_count == 0 {
                return false;
            }
        }

        for _retry in 0..6 {
            let arity = if active_in.len() >= 3 && (rng.next_u64() % 10) < 3 {
                3
            } else {
                self.conjunction_arity.min(active_in.len())
            };

            let pool_len = if prefer_prefix >= arity && (rng.next_u64() & 3) != 0 {
                prefer_prefix.min(active_in.len())
            } else {
                active_in.len()
            };

            let mut picked = [0usize; 3];
            let mut n_picked = 0usize;

            // If required, pick the first literal strictly from active inputs `< limit`
            if let Some(limit) = must_include_below {
                let target_k = (rng.next_u64() as usize) % below_count;
                let mut seen = 0usize;
                for &inp in active_in {
                    if inp < limit {
                        if seen == target_k {
                            picked[0] = inp;
                            n_picked = 1;
                            break;
                        }
                        seen += 1;
                    }
                }
            }

            for _attempt in 0..12 {
                if n_picked >= arity {
                    break;
                }
                let cand = active_in[(rng.next_u64() as usize) % pool_len];
                if !picked[..n_picked].contains(&cand) {
                    picked[n_picked] = cand;
                    n_picked += 1;
                }
            }
            if n_picked < 2 {
                continue;
            }

            // Canonical sorted key for exact deduplication
            let mut key = [u32::MAX; 3];
            for k in 0..n_picked {
                key[k] = picked[k] as u32;
            }
            key[..n_picked].sort_unstable();
            if self.recruited_keys.contains(&key) {
                self.duplicate_skips += 1;
                continue;
            }

            self.recruited_keys.insert(key);
            let n_idx = self.next_recruit;
            self.next_recruit += 1;

            let init_counter = (self.dead_zone + 3).min(self.counter_clip);
            {
                let neuron = &mut self.neurons[n_idx];
                neuron.recruited = true;
                neuron.threshold = n_picked as i16;
                neuron.synapses.clear();
                for k in 0..n_picked {
                    neuron.synapses.push((key[k], init_counter, 1));
                }
            }
            for k in 0..n_picked {
                self.set_adj(key[k] as usize, n_idx as u32, 1);
            }
            return true;
        }
        false
    }

    #[inline]
    fn forward(
        &mut self,
        active_in: &[usize],
        pre_buf: &mut [i16],
        active_out: &mut Vec<usize>,
    ) {
        let mut touched = std::mem::take(&mut self.touched);
        let n_match = Self::match_and_select(self, active_in, pre_buf, &mut touched, active_out);
        self.forward_calls += 1;
        self.raw_fires += n_match as u64;
        self.cap_suppressed += (n_match - active_out.len()) as u64;
        for &ni in &touched[..n_match] {
            let n = &mut self.neurons[ni as usize];
            n.match_count = n.match_count.saturating_add(1);
        }
        for &ni in active_out.iter() {
            let n = &mut self.neurons[ni];
            n.fire_count = n.fire_count.saturating_add(1);
        }
        self.touched = touched;
    }

    /// Shared train/eval forward: accumulate pre-activations, compact `touched` in place to the
    /// matched neurons (returns how many), order it so the first `min(cap, n)` are the policy's
    /// choice, and copy those to `active_out`. `First` keeps scan order (bit-exact with the old loop).
    #[inline]
    fn match_and_select(
        layer: &SparseTernaryLayer,
        active_in: &[usize],
        pre_buf: &mut [i16],
        touched: &mut Vec<u32>,
        active_out: &mut Vec<usize>,
    ) -> usize {
        touched.clear();
        active_out.clear();
        for &inp in active_in {
            if inp >= layer.in_dim {
                continue;
            }
            for &(n_idx, w) in &layer.input_adj[inp] {
                let ni = n_idx as usize;
                let prev = pre_buf[ni];
                if prev == 0 {
                    touched.push(n_idx);
                }
                pre_buf[ni] = prev + w as i16;
            }
        }
        touched.retain(|&n_idx| {
            let ni = n_idx as usize;
            let val = pre_buf[ni];
            pre_buf[ni] = 0;
            val >= layer.neurons[ni].threshold
        });
        let n = touched.len();
        let cap = layer.max_active_out;
        if n > cap {
            match layer.select {
                SelectPolicy::First => {}
                SelectPolicy::Shuffled => {
                    let h = active_in.iter().fold(0x9E37_79B9_7F4A_7C15u64, |a, &x| mix64(a ^ x as u64));
                    touched.select_nth_unstable_by_key(cap, |&ni| (mix64(ni as u64 ^ h), ni));
                }
                SelectPolicy::TriplesFirst => {
                    touched.select_nth_unstable_by_key(cap, |&ni| (layer.neurons[ni as usize].threshold < 3, ni));
                }
            }
        }
        active_out.extend(touched[..n.min(cap)].iter().map(|&x| x as usize));
        n
    }

    fn arity_diag(&self) -> ArityDiag {
        let mut d = ArityDiag { forward_calls: self.forward_calls, ..Default::default() };
        for nr in &self.neurons[..self.next_recruit] {
            let a = (nr.threshold >= 3) as usize;
            d.recruited[a] += 1;
            d.raw_matches[a] += nr.match_count as u64;
            d.selected[a] += nr.fire_count as u64;
            if nr.match_count == 0 {
                d.never_matched[a] += 1;
            } else if nr.fire_count == 0 {
                d.matched_never_selected[a] += 1;
            }
        }
        d
    }

    fn reset_fire_counts(&mut self) {
        for n in &mut self.neurons {
            n.fire_count = 0;
            n.match_count = 0;
        }
        self.forward_calls = 0;
        self.raw_fires = 0;
        self.cap_suppressed = 0;
    }

    fn dead_recruited_count(&self) -> usize {
        self.neurons[..self.next_recruit]
            .iter()
            .filter(|n| n.fire_count == 0)
            .count()
    }

    /// Optional inhibitory sculpting (disabled by default per Fable audit; kept for exact A/B control).
    fn sculpt_from_output_feedback(
        &mut self,
        active_in: &[usize],
        active_out: &[usize],
        out_weights: &[i16],
        out_feat_dim: usize,
        layer_feat_offset: usize,
        target: usize,
        pred: usize,
        rng: &mut Rng,
    ) {
        if active_in.is_empty() || active_out.is_empty() {
            return;
        }
        let t_base = target * out_feat_dim + layer_feat_offset;
        let p_base = pred * out_feat_dim + layer_feat_offset;

        let mut worst_n = [usize::MAX; 2];
        let mut worst_err = [-3i32; 2];
        for &ni in active_out {
            let err = out_weights[t_base + ni] as i32 - out_weights[p_base + ni] as i32;
            if err < worst_err[0] {
                worst_err[1] = worst_err[0];
                worst_n[1] = worst_n[0];
                worst_err[0] = err;
                worst_n[0] = ni;
            } else if err < worst_err[1] {
                worst_err[1] = err;
                worst_n[1] = ni;
            }
        }

        let dead = self.dead_zone;
        let clip = self.counter_clip;
        let max_syn = self.max_synapses;

        for &ni in &worst_n {
            if ni == usize::MAX {
                continue;
            }
            let cand_in = active_in[(rng.next_u64() as usize) % active_in.len()] as u32;
            let mut adj_update: Option<(usize, i8)> = None;
            {
                let neuron = &mut self.neurons[ni];
                if let Some(slot) = neuron.synapses.iter_mut().find(|s| s.0 == cand_in) {
                    if slot.2 <= 0 {
                        let c = (slot.1 as i16 - 1).clamp(-(clip as i16), clip as i16) as i8;
                        slot.1 = c;
                        let new_w = if c > dead { 1 } else if c < -dead { -1 } else { 0 };
                        if new_w != slot.2 {
                            slot.2 = new_w;
                            adj_update = Some((cand_in as usize, new_w));
                        }
                    }
                } else if neuron.synapses.len() < max_syn {
                    let init_c = -1i8;
                    let new_w = if init_c < -dead { -1 } else { 0 };
                    neuron.synapses.push((cand_in, init_c, new_w));
                    if new_w != 0 {
                        adj_update = Some((cand_in as usize, new_w));
                    }
                }
            }
            if let Some((inp, new_w)) = adj_update {
                self.set_adj(inp, ni as u32, new_w);
            }
        }
    }

    fn sparsity(&self) -> f64 {
        let nonzero: usize = self.input_adj.iter().map(|v| v.len()).sum();
        let total = self.in_dim * self.out_dim;
        1.0 - (nonzero as f64 / total.max(1) as f64)
    }

    fn active_synapse_count(&self) -> usize {
        self.input_adj.iter().map(|v| v.len()).sum()
    }

    fn recruited_count(&self) -> usize {
        self.next_recruit
    }

    fn packed_inference_bytes(&self) -> usize {
        self.active_synapse_count() * 3 + self.out_dim * 2
    }

    fn training_memory_bytes(&self) -> usize {
        self.neurons.iter().map(|n| n.synapses.len() * 6 + 16).sum::<usize>()
            + self.active_synapse_count() * 5
    }
}

enum OutputScorer {
    AveragedRowMajor,
    ColMajorI16(ColMajorI16Matrix),
    AllTernary(TernaryG128ColumnMatrix),
    Split {
        split_at: usize, // [0..split_at) = skip columns, [split_at..out_feat_dim) = hidden columns
        quant_skip: bool,
        quant_hidden: bool,
        ternary: TernaryG128ColumnMatrix,
        col_i16: ColMajorI16Matrix,
    },
}

struct TrainScratch {
    active_in: Vec<usize>,
    pre1: Vec<i16>,
    active_h1: Vec<usize>,
    l2_in: Vec<usize>,
    pre2: Vec<i16>,
    active_h2: Vec<usize>,
    out_feats: Vec<usize>,
    scores: [i32; 256],
}

/// Which hidden-layer updates are live for a training step.
struct HiddenPhase {
    l1_recruit_stride: Option<usize>,
    l2_recruit_stride: Option<usize>,
    sculpt: bool,
}

/// Exposure-matched schedule, in online samples (see `TernaryDfaLm::train_exposures`).
pub struct ExposureSchedule {
    pub total: usize,
    pub recruit: usize,
    pub settle_after: usize,
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// O(1)-memory pseudo-shuffle of `0..n`: `idx_k = (start + k * stride) mod n` with
/// `gcd(stride, n) == 1`, so one pass visits every index exactly once. Replaces the
/// `Vec<usize>` Fisher-Yates buffer (~80 MB at 10M samples). Re-drawn per pass from `rng`.
pub struct CoprimeOrder {
    n: usize,
    idx: usize,
    stride: usize,
}

impl CoprimeOrder {
    pub fn new(n: usize, rng: &mut Rng) -> Self {
        assert!(n > 0);
        let start = (rng.next_u64() % n as u64) as usize;
        // stride in [n/4, 3n/4) then bumped to the next coprime (n-1 always is, so stride < n)
        let mut stride = if n > 2 { n / 4 + (rng.next_u64() % (n / 2) as u64) as usize } else { 1 };
        while gcd(stride, n) != 1 {
            stride += 1;
        }
        CoprimeOrder { n, idx: start, stride }
    }

    #[inline]
    pub fn next(&mut self) -> usize {
        let r = self.idx;
        self.idx += self.stride;
        if self.idx >= self.n {
            self.idx -= self.n;
        }
        r
    }
}

pub struct TernaryDfaLm {
    context_len: usize,
    vocab_size: usize,
    n_positions: usize,
    pos_bits: usize,
    bigram_bits: usize,
    trigram_bits: usize,
    input_dim: usize,

    n_layers: usize,
    layers: Vec<SparseTernaryLayer>,
    use_residual_skip: bool,
    sculpt_enable: bool,

    out_feat_dim: usize,
    out_weights: Vec<i16>,
    out_cached: Vec<i64>,
    out_step: u64,
    out_adaptive: Vec<u32>,
    adaptive_enable: bool,

    best_out_weights: Vec<i16>,
    best_out_cached: Vec<i64>,
    best_out_step: u64,
    best_val_acc: f64,
    best_epoch: usize,

    scorer: OutputScorer,
}

impl TernaryDfaLm {
    pub fn new(
        context_len: usize,
        n_positions: usize,
        bigram_bits: usize,
        trigram_bits: usize,
        n_layers: usize,
        hidden1: usize,
        hidden2: usize,
        top_k: usize,
        dead_zone: i8,
        use_residual_skip: bool,
        sculpt_enable: bool,
        adaptive_enable: bool,
        _rng: &mut Rng,
    ) -> Self {
        let vocab_size = 256;
        let pos_bits = n_positions * 256;
        let cc_bits = 64;
        let input_dim = pos_bits + cc_bits + bigram_bits + trigram_bits;

        let mut layers = Vec::new();
        let cap = top_k.max(64);
        if n_layers >= 1 {
            layers.push(SparseTernaryLayer::new(input_dim, hidden1, cap, dead_zone, 2));
        }
        if n_layers >= 2 {
            layers.push(SparseTernaryLayer::new(hidden1 + pos_bits, hidden2, cap, dead_zone, 2));
        }

        let hidden_total: usize = layers.iter().map(|l| l.out_dim).sum();
        let out_feat_dim = if n_layers == 0 {
            input_dim
        } else if use_residual_skip {
            input_dim + hidden_total
        } else {
            hidden_total
        };

        let n_out = vocab_size * out_feat_dim;

        TernaryDfaLm {
            context_len,
            vocab_size,
            n_positions,
            pos_bits,
            bigram_bits,
            trigram_bits,
            input_dim,
            n_layers,
            layers,
            use_residual_skip,
            sculpt_enable,
            out_feat_dim,
            out_weights: vec![0i16; n_out],
            out_cached: vec![0i64; n_out],
            out_step: 0,
            out_adaptive: if adaptive_enable { vec![0u32; out_feat_dim] } else { Vec::new() },
            adaptive_enable,
            best_out_weights: vec![0i16; n_out],
            best_out_cached: vec![0i64; n_out],
            best_out_step: 0,
            best_val_acc: 0.0,
            best_epoch: 0,
            scorer: OutputScorer::AveragedRowMajor,
        }
    }

    #[inline]
    fn extract_active_inputs(&self, context: &[u8], out: &mut Vec<usize>) {
        out.clear();
        let ctx_len = context.len();

        for p in 0..self.n_positions.min(ctx_len) {
            let b = context[ctx_len - 1 - p] as usize;
            out.push(p * 256 + b);
        }

        let mut offset = self.pos_bits;
        for p in 0..8.min(ctx_len) {
            let cc = char_class(context[ctx_len - 1 - p]);
            let base = offset + p * 8;
            let mut m = cc;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                out.push(base + bit);
                m &= m - 1;
            }
        }
        offset += 64;

        if self.bigram_bits > 0 {
            let n_bg = 12.min(ctx_len.saturating_sub(1));
            for p in 0..n_bg {
                let pos = ctx_len - 1 - p;
                let b1 = context[pos - 1] as u64;
                let b2 = context[pos] as u64;
                let h1 = ((b1.wrapping_mul(257) ^ b2.wrapping_mul(1031))
                    .wrapping_add(p as u64 * 7919)) as usize
                    % self.bigram_bits;
                out.push(offset + h1);
            }
            offset += self.bigram_bits;
        }

        if self.trigram_bits > 0 {
            let n_tg = 10.min(ctx_len.saturating_sub(2));
            for p in 0..n_tg {
                let pos = ctx_len - 1 - p;
                let b0 = context[pos - 2] as u64;
                let b1 = context[pos - 1] as u64;
                let b2 = context[pos] as u64;
                let h1 = (b0.wrapping_mul(131) ^ b1.wrapping_mul(8191) ^ b2.wrapping_mul(524287))
                    .wrapping_add(p as u64 * 6271) as usize
                    % self.trigram_bits;
                out.push(offset + h1);
            }
        }
    }

    #[inline]
    fn forward_features_mut(
        &mut self,
        context: &[u8],
        active_in: &mut Vec<usize>,
        pre1: &mut [i16],
        active_h1: &mut Vec<usize>,
        l2_in: &mut Vec<usize>,
        pre2: &mut [i16],
        active_h2: &mut Vec<usize>,
        out_feats: &mut Vec<usize>,
    ) {
        self.extract_active_inputs(context, active_in);
        out_feats.clear();

        if self.n_layers == 0 {
            out_feats.extend_from_slice(active_in);
            return;
        }

        self.layers[0].forward(active_in, pre1, active_h1);

        if self.n_layers >= 2 {
            let h1_dim = self.layers[0].out_dim;
            l2_in.clear();
            for &j in active_h1.iter() {
                l2_in.push(j);
            }
            for &inp in active_in.iter() {
                if inp < self.pos_bits {
                    l2_in.push(h1_dim + inp);
                }
            }
            self.layers[1].forward(l2_in, pre2, active_h2);
        }

        let mut off = 0usize;
        if self.use_residual_skip {
            out_feats.extend_from_slice(active_in);
            off += self.input_dim;
        }
        for &j in active_h1.iter() {
            out_feats.push(off + j);
        }
        off += self.layers[0].out_dim;
        if self.n_layers >= 2 {
            for &j in active_h2.iter() {
                out_feats.push(off + j);
            }
        }
    }

    #[inline]
    fn forward_features_readonly(
        &self,
        context: &[u8],
        active_in: &mut Vec<usize>,
        pre1: &mut [i16],
        touched1: &mut Vec<u32>,
        active_h1: &mut Vec<usize>,
        l2_in: &mut Vec<usize>,
        pre2: &mut [i16],
        touched2: &mut Vec<u32>,
        active_h2: &mut Vec<usize>,
        out_feats: &mut Vec<usize>,
    ) {
        self.extract_active_inputs(context, active_in);
        out_feats.clear();
        if self.n_layers == 0 {
            out_feats.extend_from_slice(active_in);
            return;
        }

        Self::layer_forward_ro(&self.layers[0], active_in, pre1, touched1, active_h1);

        if self.n_layers >= 2 {
            let h1_dim = self.layers[0].out_dim;
            l2_in.clear();
            for &j in active_h1.iter() {
                l2_in.push(j);
            }
            for &inp in active_in.iter() {
                if inp < self.pos_bits {
                    l2_in.push(h1_dim + inp);
                }
            }
            Self::layer_forward_ro(&self.layers[1], l2_in, pre2, touched2, active_h2);
        }

        let mut off = 0usize;
        if self.use_residual_skip {
            out_feats.extend_from_slice(active_in);
            off += self.input_dim;
        }
        for &j in active_h1.iter() {
            out_feats.push(off + j);
        }
        off += self.layers[0].out_dim;
        if self.n_layers >= 2 {
            for &j in active_h2.iter() {
                out_feats.push(off + j);
            }
        }
    }

    #[inline]
    fn layer_forward_ro(
        layer: &SparseTernaryLayer,
        active_in: &[usize],
        pre_buf: &mut [i16],
        touched: &mut Vec<u32>,
        active_out: &mut Vec<usize>,
    ) {
        SparseTernaryLayer::match_and_select(layer, active_in, pre_buf, touched, active_out);
    }

    #[inline]
    fn score_current_into(&self, active_feats: &[usize], scores: &mut [i32; 256]) {
        let fd = self.out_feat_dim;
        for c in 0..256 {
            let base = c * fd;
            let mut acc = 0i32;
            for &f in active_feats {
                acc += self.out_weights[base + f] as i32;
            }
            scores[c] = acc;
        }
    }

    #[inline]
    fn score_averaged_into(&self, active_feats: &[usize], scores: &mut [i32; 256]) {
        match &self.scorer {
            OutputScorer::ColMajorI16(ci) => {
                ci.score_sparse_into(active_feats, scores);
            }
            OutputScorer::AllTernary(q) => {
                q.score_sparse_into(active_feats, scores);
            }
            OutputScorer::Split {
                split_at,
                quant_skip,
                quant_hidden,
                ternary,
                col_i16,
            } => {
                let mut q_bits = [0usize; 256];
                let mut nq = 0usize;
                let mut i_bits = [0usize; 256];
                let mut ni = 0usize;
                for &f in active_feats {
                    let use_q = if f < *split_at { *quant_skip } else { *quant_hidden };
                    if use_q {
                        if nq < 256 { q_bits[nq] = f; nq += 1; }
                    } else if ni < 256 {
                        i_bits[ni] = f; ni += 1;
                    }
                }
                let mut s_q = [0i32; 256];
                let mut s_i = [0i32; 256];
                if nq > 0 {
                    ternary.score_sparse_into(&q_bits[..nq], &mut s_q);
                }
                if ni > 0 {
                    col_i16.score_sparse_into(&i_bits[..ni], &mut s_i);
                }
                for c in 0..256 {
                    scores[c] = s_q[c] + s_i[c];
                }
            }
            OutputScorer::AveragedRowMajor => {
                if self.out_step == 0 {
                    for s in scores.iter_mut() {
                        *s = 0;
                    }
                    return;
                }
                let fd = self.out_feat_dim;
                let sc = self.out_step as i64;
                for c in 0..256 {
                    let base = c * fd;
                    let mut acc = 0i64;
                    for &f in active_feats {
                        acc += sc * self.out_weights[base + f] as i64 - self.out_cached[base + f];
                    }
                    scores[c] = (acc / sc) as i32;
                }
            }
        }
    }

    #[inline]
    fn adaptive_step(&mut self, feat: usize) -> i16 {
        if !self.adaptive_enable {
            return 1;
        }
        let st = &mut self.out_adaptive[feat];
        *st = st.saturating_add(1);
        let g = (*st).max(1);
        let log2_g = 31 - g.leading_zeros();
        let decay = ((log2_g / 2) as usize).min(5);
        ((2u32) >> decay).max(1) as i16
    }

    pub fn enable_col_major_i16(&mut self, seen_classes: &[usize]) {
        let ci = ColMajorI16Matrix::from_averaged_perceptron(
            &self.out_weights,
            &self.out_cached,
            self.out_step,
            self.out_feat_dim,
            seen_classes,
        );
        self.scorer = OutputScorer::ColMajorI16(ci);
    }

    pub fn quantize_output_ternary_mode(&mut self, mode: HadamardMode, seen_classes: &[usize]) {
        let q = TernaryG128ColumnMatrix::from_averaged_perceptron_compact(
            &self.out_weights,
            &self.out_cached,
            self.out_step,
            self.out_feat_dim,
            mode,
            seen_classes,
        );
        self.scorer = OutputScorer::AllTernary(q);
    }

    /// Split quantization diagnostic (Fable hypothesis #7):
    /// independently quantize skip columns (`0..input_dim`) vs hidden columns (`input_dim..out_feat_dim`).
    pub fn quantize_output_split(
        &mut self,
        mode: HadamardMode,
        seen_classes: &[usize],
        quant_skip: bool,
        quant_hidden: bool,
    ) {
        let q = TernaryG128ColumnMatrix::from_averaged_perceptron_compact(
            &self.out_weights,
            &self.out_cached,
            self.out_step,
            self.out_feat_dim,
            mode,
            seen_classes,
        );
        let ci = ColMajorI16Matrix::from_averaged_perceptron(
            &self.out_weights,
            &self.out_cached,
            self.out_step,
            self.out_feat_dim,
            seen_classes,
        );
        let split_at = if self.use_residual_skip && self.n_layers > 0 {
            self.input_dim
        } else {
            0
        };
        self.scorer = OutputScorer::Split {
            split_at,
            quant_skip,
            quant_hidden,
            ternary: q,
            col_i16: ci,
        };
    }

    pub fn clear_quantized_output(&mut self) {
        self.scorer = OutputScorer::AveragedRowMajor;
    }

    pub fn output_scale_clamped_blocks(&self) -> usize {
        match &self.scorer {
            OutputScorer::AllTernary(q) => q.scale_clamped_blocks,
            OutputScorer::Split { ternary, .. } => ternary.scale_clamped_blocks,
            _ => 0,
        }
    }

    fn new_scratch(&self) -> TrainScratch {
        let h1_dim = if self.n_layers >= 1 { self.layers[0].out_dim } else { 0 };
        let h2_dim = if self.n_layers >= 2 { self.layers[1].out_dim } else { 0 };
        TrainScratch {
            active_in: Vec::with_capacity(64),
            pre1: vec![0i16; h1_dim],
            active_h1: Vec::with_capacity(128),
            l2_in: Vec::with_capacity(128),
            pre2: vec![0i16; h2_dim],
            active_h2: Vec::with_capacity(128),
            out_feats: Vec::with_capacity(256),
            scores: [0i32; 256],
        }
    }

    /// One online sample: forward, perceptron update on error, and (per `phase`) hidden-layer
    /// recruitment / sculpting. Returns whether the current-weight prediction was correct.
    fn train_step(
        &mut self,
        ctx: &[u8],
        target: usize,
        s: &mut TrainScratch,
        phase: &HiddenPhase,
        err_count: &mut usize,
        sculpted: &mut usize,
        rng: &mut Rng,
    ) -> bool {
        let fd = self.out_feat_dim;
        let h1_dim = if self.n_layers >= 1 { self.layers[0].out_dim } else { 0 };
        let l1_out_off = if self.use_residual_skip { self.input_dim } else { 0 };
        let l2_out_off = l1_out_off + h1_dim;

        self.forward_features_mut(
            ctx,
            &mut s.active_in,
            &mut s.pre1,
            &mut s.active_h1,
            &mut s.l2_in,
            &mut s.pre2,
            &mut s.active_h2,
            &mut s.out_feats,
        );
        self.score_current_into(&s.out_feats, &mut s.scores);
        let mut pred = 0usize;
        let mut best_s = s.scores[0];
        for c in 1..256 {
            if s.scores[c] > best_s {
                best_s = s.scores[c];
                pred = c;
            }
        }

        let correct = pred == target;
        if !correct {
            *err_count += 1;
            let sc = self.out_step as i64;
            for &f in &s.out_feats {
                let step = self.adaptive_step(f);
                let t_idx = target * fd + f;
                self.out_weights[t_idx] = self.out_weights[t_idx].saturating_add(step);
                self.out_cached[t_idx] += sc * step as i64;
                let p_idx = pred * fd + f;
                self.out_weights[p_idx] = self.out_weights[p_idx].saturating_sub(step);
                self.out_cached[p_idx] -= sc * step as i64;
            }

            if let Some(stride) = phase.l1_recruit_stride {
                if *err_count % stride == 0 {
                    let _ = self.layers[0].recruit_from_active(&s.active_in, 4, None, rng);
                }
            }
            if let Some(stride) = phase.l2_recruit_stride {
                if !s.active_h1.is_empty() && (*err_count % stride == 0) {
                    let n_l1 = s.active_h1.len();
                    if s.l2_in.len() >= 2 {
                        // Strictly require at least one L1 neuron (< h1_dim)
                        let _ = self.layers[1].recruit_from_active(&s.l2_in, n_l1 + 3, Some(h1_dim), rng);
                    }
                }
            }
            if phase.sculpt && (*err_count & 7) == 0 {
                self.layers[0].sculpt_from_output_feedback(
                    &s.active_in, &s.active_h1, &self.out_weights, fd, l1_out_off, target, pred, rng,
                );
                if self.n_layers >= 2 {
                    self.layers[1].sculpt_from_output_feedback(
                        &s.l2_in, &s.active_h2, &self.out_weights, fd, l2_out_off, target, pred, rng,
                    );
                }
                *sculpted += 1;
            }
        }

        self.out_step += 1;
        correct
    }

    fn settle_reset(&mut self) {
        self.out_cached.fill(0);
        self.out_step = 0;
        for l in &mut self.layers {
            l.reset_fire_counts();
        }
    }

    fn layer_info(&self, sculpted: usize) -> String {
        self.layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                format!(" L{}={}/{} (dup={},dead={})", i + 1, l.recruited_count(), l.out_dim, l.duplicate_skips, l.dead_recruited_count())
            })
            .collect::<String>()
            + &if self.n_layers > 0 { format!(" sculpt={}", sculpted) } else { String::new() }
    }

    pub fn train(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        val_contexts: &[Vec<u8>],
        val_targets: &[u8],
        epochs: usize,
        seed: u64,
        verbose: bool,
    ) {
        let n_train = train_contexts.len();
        let has_val = !val_contexts.is_empty();
        let mut rng = Rng::new(seed);

        let h1_dim = if self.n_layers >= 1 { self.layers[0].out_dim } else { 0 };
        let h2_dim = if self.n_layers >= 2 { self.layers[1].out_dim } else { 0 };
        let mut scratch = self.new_scratch();
        let mut indices: Vec<usize> = (0..n_train).collect();

        // Identical settle schedule for sculpt=off and sculpt=on, and across d1 vs d2:
        // epochs 0..settle_start recruit (and optionally sculpt); epochs settle_start..epochs freeze & average.
        let settle_start = if self.n_layers == 0 {
            epochs
        } else if epochs >= 5 {
            epochs - 2
        } else if epochs >= 3 {
            epochs - 1
        } else {
            epochs
        };

        let l1_recruit_stride = if h1_dim > 0 { (n_train / (h1_dim * 2).max(1)).max(1) } else { 1 };
        let l2_recruit_stride = if h2_dim > 0 { (n_train / (h2_dim * 2).max(1)).max(1) } else { 1 };
        let l2_recruit_epoch = if settle_start >= 2 { 1 } else { 0 };

        for epoch in 0..epochs {
            if self.n_layers > 0 && epoch == settle_start {
                self.settle_reset();
            }

            for i in (1..n_train).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                indices.swap(i, j);
            }

            let mut correct = 0usize;
            let mut sculpted = 0usize;
            let mut err_count = 0usize;
            let train_hidden = self.n_layers > 0 && epoch < settle_start;
            let phase = HiddenPhase {
                l1_recruit_stride: (train_hidden && epoch == 0).then_some(l1_recruit_stride),
                l2_recruit_stride: (train_hidden && self.n_layers >= 2 && epoch == l2_recruit_epoch)
                    .then_some(l2_recruit_stride),
                sculpt: train_hidden && self.sculpt_enable && epoch >= 1,
            };

            for &idx in &indices {
                let target = train_targets[idx] as usize;
                if self.train_step(&train_contexts[idx], target, &mut scratch, &phase, &mut err_count, &mut sculpted, &mut rng) {
                    correct += 1;
                }
            }

            let val_acc = if has_val {
                let eval_n = val_contexts.len().min(20_000);
                let (v1, _) = self.evaluate(&val_contexts[..eval_n], &val_targets[..eval_n]);
                v1
            } else {
                correct as f64 / n_train as f64
            };

            if val_acc > self.best_val_acc && (self.n_layers == 0 || epoch >= settle_start) {
                self.best_val_acc = val_acc;
                self.best_epoch = epoch + 1;
                self.best_out_weights.copy_from_slice(&self.out_weights);
                self.best_out_cached.copy_from_slice(&self.out_cached);
                self.best_out_step = self.out_step;
            }

            if verbose {
                println!(
                    "    Epoch {:2}/{}: train_top1={:.2}%  val_top1={:.2}%{}",
                    epoch + 1,
                    epochs,
                    correct as f64 / n_train as f64 * 100.0,
                    val_acc * 100.0,
                    self.layer_info(sculpted)
                );
            }
        }

        if self.best_epoch > 0 {
            self.out_weights.copy_from_slice(&self.best_out_weights);
            self.out_cached.copy_from_slice(&self.best_out_cached);
            self.out_step = self.best_out_step;
        }
    }

    /// Exposure-matched schedule (equal compute across corpus sizes): exactly `sch.total` online
    /// samples drawn pass-by-pass in O(1)-memory coprime-stride order. Exposures `[0, recruit)`
    /// recruit L1 (one recruit per `recruit / (2*h1)` errors, so arms of any corpus size recruit
    /// identically); L2 recruits in `[recruit, min(2*recruit, settle_after))`; optional sculpting in
    /// `[recruit, settle_after)`. At `settle_after` the hidden layers freeze and the output averager
    /// resets, so the final averaged model covers exposures `[settle_after, total)`. No
    /// val-selected snapshot: the final model is reported.
    pub fn train_exposures<S: Samples>(&mut self, train: &S, sch: &ExposureSchedule, seed: u64, verbose: bool) {
        let n = train.len();
        assert!(n > 0, "empty train split");
        assert!(sch.recruit <= sch.settle_after && sch.settle_after <= sch.total, "need recruit <= settle_after <= total");
        let mut rng = Rng::new(seed);
        let h1_dim = if self.n_layers >= 1 { self.layers[0].out_dim } else { 0 };
        let h2_dim = if self.n_layers >= 2 { self.layers[1].out_dim } else { 0 };
        let l1_stride = (sch.recruit / (h1_dim * 2).max(1)).max(1);
        let l2_stride = (sch.recruit / (h2_dim * 2).max(1)).max(1);
        let l2_end = (2 * sch.recruit).min(sch.settle_after);
        let report = (sch.total / 10).max(1);

        let mut scratch = self.new_scratch();
        let mut order = CoprimeOrder::new(n, &mut rng);
        let (mut err_count, mut sculpted, mut correct, mut seen) = (0usize, 0usize, 0usize, 0usize);
        for e in 0..sch.total {
            if e > 0 && e % n == 0 {
                order = CoprimeOrder::new(n, &mut rng);
            }
            if self.n_layers > 0 && e == sch.settle_after {
                self.settle_reset();
            }
            let hidden = self.n_layers > 0;
            let phase = HiddenPhase {
                l1_recruit_stride: (hidden && e < sch.recruit).then_some(l1_stride),
                l2_recruit_stride: (hidden && self.n_layers >= 2 && e >= sch.recruit && e < l2_end).then_some(l2_stride),
                sculpt: hidden && self.sculpt_enable && e >= sch.recruit && e < sch.settle_after,
            };
            let idx = order.next();
            let target = train.target(idx) as usize;
            if self.train_step(train.context(idx), target, &mut scratch, &phase, &mut err_count, &mut sculpted, &mut rng) {
                correct += 1;
            }
            seen += 1;
            if verbose && (e + 1) % report == 0 {
                println!(
                    "    Exposures {:>10}/{} (pass {:.2}): window_train_top1={:.2}%{}",
                    e + 1,
                    sch.total,
                    (e + 1) as f64 / n as f64,
                    correct as f64 / seen as f64 * 100.0,
                    self.layer_info(sculpted)
                );
                correct = 0;
                seen = 0;
            }
        }
        self.best_epoch = 0;
    }

    /// Astra recruitment / cap-suppression breakdown per layer, over the stationary phase
    /// (counters reset at settle): (empty_slots, duplicate_skips, dead_recruited, forward_calls,
    /// raw_fires, cap_suppressed).
    pub fn recruitment_diagnostics(&self) -> Vec<(usize, usize, usize, u64, u64, u64)> {
        self.layers
            .iter()
            .map(|l| {
                (l.out_dim - l.recruited_count(), l.duplicate_skips, l.dead_recruited_count(), l.forward_calls, l.raw_fires, l.cap_suppressed)
            })
            .collect()
    }

    /// Cap-selection policy for every hidden layer (set before training; used by train and eval).
    pub fn set_select_policy(&mut self, p: SelectPolicy) {
        for l in &mut self.layers {
            l.select = p;
        }
    }

    /// Per-layer arity / dead-neuron split over the stationary phase.
    pub fn arity_diagnostics(&self) -> Vec<ArityDiag> {
        self.layers.iter().map(|l| l.arity_diag()).collect()
    }

    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        self.evaluate_samples(&VecSamples { contexts, targets })
    }

    /// 256-way Top-1/Top-5 with the averaged scorer over any sample source.
    pub fn evaluate_samples<S: Samples>(&self, data: &S) -> (f64, f64) {
        let n = data.len();
        if n == 0 {
            return (0.0, 0.0);
        }
        let h1_dim = if self.n_layers >= 1 { self.layers[0].out_dim } else { 0 };
        let h2_dim = if self.n_layers >= 2 { self.layers[1].out_dim } else { 0 };
        let mut active_in = Vec::with_capacity(64);
        let mut pre1 = vec![0i16; h1_dim];
        let mut touched1 = Vec::with_capacity(512);
        let mut active_h1 = Vec::with_capacity(128);
        let mut l2_in = Vec::with_capacity(128);
        let mut pre2 = vec![0i16; h2_dim];
        let mut touched2 = Vec::with_capacity(512);
        let mut active_h2 = Vec::with_capacity(128);
        let mut out_feats = Vec::with_capacity(256);
        let mut scores = [0i32; 256];

        let mut correct = 0usize;
        let mut top5 = 0usize;
        for i in 0..n {
            self.forward_features_readonly(
                data.context(i),
                &mut active_in,
                &mut pre1,
                &mut touched1,
                &mut active_h1,
                &mut l2_in,
                &mut pre2,
                &mut touched2,
                &mut active_h2,
                &mut out_feats,
            );
            self.score_averaged_into(&out_feats, &mut scores);
            let (is_t1, is_t5) = stats::top1_and_top5_consistent(&scores, data.target(i) as usize);
            if is_t1 { correct += 1; }
            if is_t5 { top5 += 1; }
        }
        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }

    /// Detailed evaluation on the declared (train-derived) alphabet: masked Top-1/Top-5,
    /// validation-fitted masked CalBPB, per-sample BPB (block CI), inference timing,
    /// per-sample correctness mask (paired McNemar) and greedy run-length stats (Track 3).
    pub fn evaluate_detailed<V: Samples, T: Samples>(&self, val: &V, test: &T, seen_classes: &[usize]) -> DetailedEval {
        let h1_dim = if self.n_layers >= 1 { self.layers[0].out_dim } else { 0 };
        let h2_dim = if self.n_layers >= 2 { self.layers[1].out_dim } else { 0 };
        let mut active_in = Vec::with_capacity(64);
        let mut pre1 = vec![0i16; h1_dim];
        let mut touched1 = Vec::with_capacity(512);
        let mut active_h1 = Vec::with_capacity(128);
        let mut l2_in = Vec::with_capacity(128);
        let mut pre2 = vec![0i16; h2_dim];
        let mut touched2 = Vec::with_capacity(512);
        let mut active_h2 = Vec::with_capacity(128);
        let mut out_feats = Vec::with_capacity(256);
        stats::detailed_eval_with_scorer(
            |ctx, sc| {
                self.forward_features_readonly(
                    ctx,
                    &mut active_in,
                    &mut pre1,
                    &mut touched1,
                    &mut active_h1,
                    &mut l2_in,
                    &mut pre2,
                    &mut touched2,
                    &mut active_h2,
                    &mut out_feats,
                );
                self.score_averaged_into(&out_feats, sc);
            },
            val,
            test,
            seen_classes,
        )
    }

    pub fn predict(&self, context: &[u8]) -> u8 {
        let h1_dim = if self.n_layers >= 1 { self.layers[0].out_dim } else { 0 };
        let h2_dim = if self.n_layers >= 2 { self.layers[1].out_dim } else { 0 };
        let mut active_in = Vec::with_capacity(64);
        let mut pre1 = vec![0i16; h1_dim];
        let mut touched1 = Vec::with_capacity(512);
        let mut active_h1 = Vec::with_capacity(128);
        let mut l2_in = Vec::with_capacity(128);
        let mut pre2 = vec![0i16; h2_dim];
        let mut touched2 = Vec::with_capacity(512);
        let mut active_h2 = Vec::with_capacity(128);
        let mut out_feats = Vec::with_capacity(256);
        let mut scores = [0i32; 256];
        self.forward_features_readonly(
            context,
            &mut active_in,
            &mut pre1,
            &mut touched1,
            &mut active_h1,
            &mut l2_in,
            &mut pre2,
            &mut touched2,
            &mut active_h2,
            &mut out_feats,
        );
        self.score_averaged_into(&out_feats, &mut scores);
        let mut pred = 0usize;
        let mut best_s = scores[0];
        for c in 1..256 {
            if scores[c] > best_s {
                best_s = scores[c];
                pred = c;
            }
        }
        pred as u8
    }

    pub fn generate_sampled(&self, seed_context: &[u8], n_bytes: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
        let mut context = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);
        let h1_dim = if self.n_layers >= 1 { self.layers[0].out_dim } else { 0 };
        let h2_dim = if self.n_layers >= 2 { self.layers[1].out_dim } else { 0 };
        let mut active_in = Vec::with_capacity(64);
        let mut pre1 = vec![0i16; h1_dim];
        let mut touched1 = Vec::with_capacity(512);
        let mut active_h1 = Vec::with_capacity(128);
        let mut l2_in = Vec::with_capacity(128);
        let mut pre2 = vec![0i16; h2_dim];
        let mut touched2 = Vec::with_capacity(512);
        let mut active_h2 = Vec::with_capacity(128);
        let mut out_feats = Vec::with_capacity(256);
        let mut scores = [0i32; 256];
        let mut padded = vec![b' '; self.context_len];

        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                for b in padded.iter_mut() { *b = b' '; }
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                &padded
            };
            self.forward_features_readonly(
                ctx_slice,
                &mut active_in,
                &mut pre1,
                &mut touched1,
                &mut active_h1,
                &mut l2_in,
                &mut pre2,
                &mut touched2,
                &mut active_h2,
                &mut out_feats,
            );
            self.score_averaged_into(&out_feats, &mut scores);
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    pub fn param_count(&self) -> usize {
        let hidden_p: usize = self.layers.iter().map(|l| l.active_synapse_count() + l.out_dim).sum();
        hidden_p + self.vocab_size * self.out_feat_dim
    }

    pub fn inference_memory_bytes(&self) -> usize {
        let hidden_b: usize = self.layers.iter().map(|l| l.packed_inference_bytes()).sum();
        let out_b = match &self.scorer {
            OutputScorer::ColMajorI16(ci) => ci.memory_bytes(),
            OutputScorer::AllTernary(q) => q.memory_bytes(),
            OutputScorer::Split {
                split_at,
                quant_skip,
                quant_hidden,
                ternary,
                col_i16,
            } => {
                let b_q = ternary.memory_bytes() / self.out_feat_dim.max(1);
                let b_i = col_i16.memory_bytes() / self.out_feat_dim.max(1);
                let skip_n = *split_at;
                let hid_n = self.out_feat_dim.saturating_sub(skip_n);
                let skip_b = skip_n * if *quant_skip { b_q } else { b_i };
                let hid_b = hid_n * if *quant_hidden { b_q } else { b_i };
                skip_b + hid_b
            }
            OutputScorer::AveragedRowMajor => self.vocab_size * self.out_feat_dim * 2,
        };
        hidden_b + out_b
    }

    pub fn training_memory_bytes(&self) -> usize {
        let hidden_b: usize = self.layers.iter().map(|l| l.training_memory_bytes()).sum();
        let out_b = self.out_weights.len() * 2 + self.out_cached.len() * 8;
        hidden_b + out_b
    }

    pub fn layer_sparsities(&self) -> Vec<f64> {
        self.layers.iter().map(|l| l.sparsity()).collect()
    }

    pub fn layer_diagnostics(&self) -> Vec<(usize, usize, usize, usize)> {
        // (recruited, out_dim, duplicate_skips, dead_recruited)
        self.layers
            .iter()
            .map(|l| (l.recruited_count(), l.out_dim, l.duplicate_skips, l.dead_recruited_count()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coprime_order_is_a_permutation() {
        let mut rng = Rng::new(7);
        for &n in &[1usize, 2, 3, 4, 97, 1000, 1024, 999_872] {
            for _ in 0..3 {
                let mut o = CoprimeOrder::new(n, &mut rng);
                assert!(o.stride < n.max(2) && gcd(o.stride, n) == 1);
                let mut seen = vec![false; n];
                for _ in 0..n {
                    let i = o.next();
                    assert!(!seen[i], "n={} repeated {}", n, i);
                    seen[i] = true;
                }
            }
        }
        assert_eq!(std::mem::size_of::<CoprimeOrder>(), 3 * std::mem::size_of::<usize>());
    }

    #[test]
    fn exposure_schedule_runs_and_recruits() {
        use crate::lm_data::RawSplit;
        let text = b"the quick brown fox jumps over the lazy dog ".repeat(60);
        let data = RawSplit { raw: text, context_len: 16 };
        let mut rng = Rng::new(1);
        let mut m = TernaryDfaLm::new(16, 8, 0, 0, 1, 64, 0, 128, 3, true, false, true, &mut rng);
        let n = data.len();
        let sch = ExposureSchedule { total: 3 * n, recruit: n, settle_after: 2 * n };
        m.train_exposures(&data, &sch, 11, false);
        let d = m.recruitment_diagnostics();
        assert_eq!(d.len(), 1);
        assert!(d[0].0 < 64, "nothing recruited");
        assert_eq!(d[0].3 as usize, n, "fire counters must cover exactly the stationary phase");
        assert_eq!(m.out_step as usize, n);
        let (t1, _) = m.evaluate_samples(&data);
        assert!(t1 > 0.5, "should fit a repeated sentence, got {}", t1);
    }

    fn layer_with(neurons: &[&[u32]], cap: usize, sel: SelectPolicy) -> SparseTernaryLayer {
        let mut l = SparseTernaryLayer::new(32, neurons.len(), cap, 3, 2);
        l.select = sel;
        for (ni, inputs) in neurons.iter().enumerate() {
            let n = &mut l.neurons[ni];
            n.recruited = true;
            n.threshold = inputs.len() as i16;
            n.synapses = inputs.iter().map(|&x| (x, 6, 1)).collect();
            for &x in inputs.iter() {
                l.set_adj(x as usize, ni as u32, 1);
            }
        }
        l.next_recruit = neurons.len();
        l
    }

    fn select(l: &SparseTernaryLayer, active: &[usize]) -> Vec<usize> {
        let (mut pre, mut touched, mut out) = (vec![0i16; l.out_dim], Vec::new(), Vec::new());
        SparseTernaryLayer::match_and_select(l, active, &mut pre, &mut touched, &mut out);
        assert!(pre.iter().all(|&v| v == 0), "pre_buf must be left zeroed");
        out.sort_unstable();
        out
    }

    #[test]
    fn triples_first_selects_three_literal_matches_before_pairs() {
        // Pairs are earlier in index and scan order; 3 triples + 1 non-matching triple (needs input 9).
        let nrs: &[&[u32]] = &[&[0, 1], &[1, 2], &[2, 3], &[0, 2], &[0, 1, 2], &[1, 2, 3], &[0, 1, 3], &[0, 1, 9]];
        let active = [0usize, 1, 2, 3];
        assert_eq!(select(&layer_with(nrs, 3, SelectPolicy::TriplesFirst), &active), vec![4, 5, 6]);
        // With room for 4, exactly one pair joins, by lowest neuron index.
        assert_eq!(select(&layer_with(nrs, 4, SelectPolicy::TriplesFirst), &active), vec![0, 4, 5, 6]);
        // `first` keeps scan order, which here admits pairs ahead of triples.
        let f = select(&layer_with(nrs, 3, SelectPolicy::First), &active);
        assert!(f.iter().any(|&n| n < 4), "first should not be arity-ranked: {:?}", f);
        // Under the cap, every policy returns all 7 matches.
        for sel in [SelectPolicy::First, SelectPolicy::Shuffled, SelectPolicy::TriplesFirst] {
            assert_eq!(select(&layer_with(nrs, 64, sel), &active), vec![0, 1, 2, 3, 4, 5, 6]);
        }
    }

    #[test]
    fn shuffled_is_deterministic_per_context_and_rotates_across_contexts() {
        let pairs: Vec<[u32; 2]> = (0..16u32).flat_map(|a| (a + 1..16).map(move |b| [a, b])).collect();
        let nrs: Vec<&[u32]> = pairs.iter().map(|p| &p[..]).collect();
        let l = layer_with(&nrs, 8, SelectPolicy::Shuffled);
        let a: Vec<usize> = (0..12).collect();
        let first = select(&l, &a);
        assert_eq!(first.len(), 8);
        for _ in 0..5 {
            assert_eq!(select(&l, &a), first, "same context must give the same selection");
        }
        // Order of active inputs is part of the context hash but not of the matched set; another
        // context over the same matched set should (generically) pick a different subset.
        let b: Vec<usize> = (0..12).rev().collect();
        let mut differ = select(&l, &b) != first;
        for k in 12..16 {
            let mut c = a.clone();
            c.push(k);
            differ |= select(&l, &c).iter().filter(|n| first.contains(n)).count() < 8;
        }
        assert!(differ, "shuffled priority should depend on the context");
    }
}
