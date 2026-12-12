# Plan: Gradient-Free Integer-Only Binary LLM

## Goal
Transform the current single-layer BinaryLmElm into a multi-layer architecture with recurrence and attention. ~1M trainable params, ZERO floating-point training ops. Real corpus, longer context, coherent text generation.

## Architecture Target (end state)
```
128 bytes context
  -> binary positional embedding (random, frozen)
  -> binary Hamming attention (top-8, XNOR+POPCOUNT similarity)
  -> stacked 2-layer Binary ELM (greedy layer-wise training)
  -> 256-class output (int16 averaged perceptron, trained)
```

---

## Phase 0: Document the Roadmap ✅ COMPLETE

**Update `README.md`**: Replace the current "Scaling to LLMs" section with the updated roadmap
referencing the multi-layer architecture, binary attention, ESN recurrence, memory advantages
vs FP32, and the 1M→1B scaling path.

**Update `CLAUDE.md`**: Add a "Roadmap / Next Steps" section documenting the planned architecture
(phases 1-6), new files to be created, and the key design decisions (greedy layer-wise training,
Hamming attention, integer ESN, seed-based random weight regeneration).

**Files**: edit `README.md`, `CLAUDE.md`

---

## Phase 1: Training Data Pipeline ✅ COMPLETE

**Problem**: Current 4.7KB corpus repeated ~11x. Model memorizes, doesn't generalize.

**Solution**: Download ~5MB of real English text, proper train/val/test splits.

**What was implemented:**
- `export_corpus.py` — Downloads 3 Project Gutenberg texts (Alice in Wonderland, Pride and Prejudice, Sherlock Holmes), cleans to printable ASCII, paragraph-boundary splits (80/10/10)
- New binary format v2 with magic header `0x42495441` ("BITA")
- `lm_data.rs` — `CorpusDataset` struct, `load_corpus_data()`, `load_auto()` with magic number auto-detection, backward compatible with v1
- `main.rs` — `--corpus PATH` CLI, auto-detection (prefers corpus_sequences.bin), train/val/test reporting, dataset stats

**Results**: 1,420,888 bytes clean text → 1,124,404 train / 127,880 val / 159,541 test sequences, 82 unique byte values

**Files**: new `export_corpus.py`, modified `lm_data.rs`, `main.rs`

---

## Phase 2: Extended Context (16 -> 128 bytes) ✅ COMPLETE

**Problem**: 16 bytes = ~3 words. Can't capture sentence-level patterns.

**What was implemented:**
- `simd.rs` — `xnor_popcount_wide()` with 4-way NEON unrolling (processes 4 u64s / 256 bits per iteration) + scalar fallback; `pack_i8_sign_bits()` for future stacked ELM
- `binary_lm.rs` — scalar `xnor_popcount` replaced with SIMD-accelerated `simd::xnor_popcount_wide`
- `main.rs` — `--sweep-context` flag benchmarks 16/32/64/128 via context truncation; default context changed to 128
- Digit classification regression test passed (92.8% unchanged)

**Memory at context=128, hidden=1024:**
- Embeddings: 128 * 256 * 8 = 256 KB (frozen)
- Hidden weights: 1024 * 128 * 8 = 1 MB (frozen)
- Output: 256 * 1024 * 2 = 512 KB (trainable, 262K params)

**Files**: modified `binary_lm.rs`, `simd.rs`, `main.rs`

---

## Phase 3: Stacked 2-Layer Binary ELM ✅ COMPLETE

**Problem**: Single random layer = linear classifier on random features. No compositional feature learning.

**Solution**: Stack two ELM layers trained greedily (each layer trains independently).

**What was implemented:**
- `BinaryLmStackedElm` struct in `binary_lm.rs` with greedy layer-wise training
- Architecture: L1(1536 hidden) + L2(1024 hidden), ensemble scoring (L1 + L2 avg scores)
- 5 training phases: pre-compute L1 hidden → train L1 output → pack L1 hidden → compute L2 hidden → train L2 output
- CLI: `--lm-arch stacked`, `--lm-hidden N` (L1), `--lm-hidden2 N` (L2)

**Results** (1 seed, 5 epochs, context=128, corpus):
- L1 alone: 9.08% top-1 after 5 epochs
- L2 alone: 5.34% top-1
- Ensemble: 7.14% top-1, 28.20% top-5
- 655K trainable params, ~14.8M total (including frozen random)

**Files**: modified `binary_lm.rs`, `main.rs`

---

## Phase 4: Binary Echo State Network (Recurrence) ✅ COMPLETE

**Problem**: ELM sees context as bag-of-positions. No sequential dependency modeling.

**Solution**: Binary ESN — fixed random recurrent reservoir, processes context left-to-right, only output layer trained.

**What was implemented:**
- `BinaryLmEsn` struct in new `binary_esn.rs`
- Architecture: position-independent 64-bit embeddings → sparse recurrent reservoir → averaged perceptron output
- Sparse connectivity masks (~10%), pre-masked weights for optimized forward pass
- Leaky integer integration: i32 accumulators clipped to [-127,127]
- CLI: `--lm-arch esn`, `--esn-state N`

**Results** (1 seed, 3 epochs, context=16, small dataset, state=512):
- 16.92% top-1, 45.56% top-5 (vs 17.08% unigram baseline)
- Note: ESN is compute-heavy on large corpus due to sequential per-timestep processing

**Key design choices:**
- **Position-independent embeddings**: one u64 per byte value (ESN gets position info from recurrence)
- **Pre-masked weights**: `weights & mask` computed once at init, not per timestep
- **Sparse reservoir** (~10% connectivity via random masks, 26/256 threshold per bit)

**Files**: new `binary_esn.rs`, modified `main.rs`

---

## Phase 5: Binary Hamming Attention ✅ COMPLETE

**Problem**: Context treated uniformly. No mechanism to focus on relevant positions.

**Solution**: XNOR+POPCOUNT similarity for content-based addressing. Hard top-K selection (no softmax).

**What was implemented:**
- `BinaryLmAttentionElm` struct in new `binary_attention.rs`
- Architecture: position-dependent 64-bit embeddings → multi-head Hamming attention → random hidden layer → averaged perceptron output
- Multi-head attention (H=4 default): XOR-aggregate query with per-head diversity (position inclusion masks + bias), Hamming similarity via POPCOUNT, hard top-K selection (K=32 default)
- Key constraint: H*K = context_len (128), so attended input has same dimensionality as flat embedding — fair A/B comparison, identical hidden layer size
- CLI: `--lm-arch attention`, `--lm-heads N`, `--lm-topk N`

**Key design choices:**
- **XOR-aggregate queries**: Each head XORs position embeddings together, using per-head boolean masks to include or invert each position, creating diverse queries without learned parameters
- **Hard top-K replaces softmax**: No floating-point weighted sum; simply select K most similar positions and duplicate their embeddings
- **Pre-computed activations**: Since embed→attend→hidden pipeline is all frozen random, pre-compute once and reuse across epochs
- **Negligible attention overhead**: ~8% extra compute vs flat ELM (512 XOR ops + 512 XNOR+POP + 16K comparisons), ~544 bytes extra memory

**Files**: new `binary_attention.rs`, modified `main.rs`

### Phase 5b: Attention Stabilization ✅ COMPLETE

**Problem**: High seed variance and epoch instability — accuracy oscillated wildly and averaged
perceptron diluted good early weights with bad late ones.

**What was implemented:**
- **Early stopping with best-snapshot**: Track validation accuracy after each epoch, snapshot
  `avg_weights` whenever validation improves, restore best snapshot at end of training.
  Pre-computes validation hidden activations for efficient per-epoch evaluation.
- **Recency-biased query positions**: Last 25% of context positions get ~25% inclusion probability
  (vs ~6% for earlier positions). Keeps ~16 positions per head but biased toward more predictive
  recent bytes.

**Results** (3 seeds, 30 epochs):
- Mean top-1: **13.60%** ± 5.63% (was 1.92% before stabilization — **7x improvement**)
- Mean top-5: **30.15%** ± 2.47% (was 5.80% — **5x improvement**)
- Best seed: **17.46%** top-1 (matches unigram baseline of 17.15%)
- Worst seed: 7.14% top-1 (was 0.05% — **143x improvement in worst case**)
- Early stopping caught best weights at epoch 1-4 in all seeds

**Key insight**: The averaged perceptron's cumulative averaging is destructive with frozen random
features. Early stopping recovers genuine signal before noise accumulates.

**Files**: modified `binary_attention.rs`, `main.rs`

---

## Phase 6: Generation & Evaluation ✅ COMPLETE

**What was implemented:**
- **BPB evaluation** via `stats::bpb_from_scores()` — temperature-calibrated log-sum-exp on integer scores (temperature = std dev of 256 scores, auto-normalizes across different score scales)
- **Top-k sampling** via `stats::sample_top_k()` — selects from k highest-scoring classes using integer weights (no softmax), configurable k
- **Configurable generation** — seed text and output length as CLI args
- **`stats::bpb_from_prob()`** — direct BPB from float32 softmax probabilities (for Float32Lm)
- All model files updated: `binary_lm.rs`, `binary_esn.rs`, `binary_attention.rs`, `float32_lm.rs`

**Results** (1 seed, 3 epochs):
- ELM: BPB=10.50, top-1=9.81%, top-5=19.09%
- Attention: BPB=7.98 (< 8.0 random baseline!), top-1=7.14%, top-5=28.58%
- Key insight: attention has better BPB despite lower top-1 because it spreads probability more evenly across plausible candidates (better calibration)

**CLI**: `--generate N`, `--generate-seed "text"`, `--sample-k K`, `--eval-bpb`

**Files**: modified `stats.rs`, `binary_lm.rs`, `binary_esn.rs`, `binary_attention.rs`, `float32_lm.rs`, `main.rs`

---

## Phase 7: Precision Reduction

### Phase 7a: int8 inference weights ✅ COMPLETE

**Motivation**: NVIDIA has gone FP32 → FP16 → FP8 → FP4 (Blackwell). Our integer path
should follow the same trajectory: int16 → int8 → int4 → binary. The key advantage:
we need no FP gradients at any stage.

**Why this matters now**: The current int16 counters (range [-127,127]) may be overkill.
The averaged perceptron update adds ±1 per step — most weight values cluster near zero.
Reducing precision saves memory and enables larger models at the same memory budget.

**What was implemented:**
- `quantize_weights_i8()` — direct i16→i8 cast (lossless: averaged perceptron weights already in [-127,127])
- `evaluate_i8()` — full evaluation with int8 weights using `simd::dot_i8_i8()` NEON kernel
- `dot_i8_i8()` SIMD kernel in `simd.rs` — ARM64 NEON accelerated i8×i8→i32 dot product with 4-way unrolling + scalar fallback
- All model architectures supported: ELM, Perceptron, Stacked, ESN, Attention

**Results**: int8 quantization is **lossless** (delta = +0.00pp vs i16 across all tested architectures). This confirms that averaged perceptron weights never exceed i8 range.

**CLI**: `--weight-bits 8`

**Files**: modified `simd.rs`, `binary_lm.rs`, `binary_esn.rs`, `binary_attention.rs`, `main.rs`

### Phase 7b: int8 training counters ✅ COMPLETE

**What was implemented:**
- Parameterized weight clipping: `simd::update_weights_add_clip` and `update_weights_sub_clip` now take a `clip: i16` parameter (was hardcoded 127)
- All 5 model structs accept `weight_clip` parameter in constructors
- CLI: `--train-bits 8` sets clip to [-63,63], default `--train-bits 16` keeps [-127,127]

**Results** (1 seed, 5 epochs):

| Model | int16 (clip=127) | int8 (clip=63) | Delta |
|-------|------------------|----------------|-------|
| ELM top-1 | 4.23% | **16.55%** | **+12.32pp** |
| ELM top-5 | 11.97% | **24.47%** | **+12.50pp** |
| Attention top-1 | 7.14% | **8.54%** | **+1.40pp** |
| Attention top-5 | **28.58%** | 11.69% | -16.89pp |

**Key finding: int8 training dramatically improves the ELM** because narrower clip range [-63,63] prevents "metaplastic weight destruction" — with [-127,127], weights saturate and the running average becomes dominated by extreme early values. Narrower clipping acts as implicit regularization. The attention model (which has early stopping) benefits less, as early stopping already mitigates this problem.

**Files**: modified `simd.rs`, `binary_lm.rs`, `binary_esn.rs`, `binary_attention.rs`, `main.rs`

### Phase 7c: int4 inference weights (aggressive)
- Quantize averaged weights to int4 (range [-7,7])
- 4x smaller than int16 on disk
- May require larger hidden dimensions to compensate for precision loss
- Requires custom SIMD kernel for 4-bit dot products

### Phase 7d: Binary weights (endgame)
- Quantize to {-1,+1} — pure XNOR+POPCOUNT for entire inference
- Model becomes a pure binary circuit: embedding → XNOR → POPCOUNT → threshold
- Training still uses int8/int16 counters, but inference is fully binary
- This is the "1-bit everything" endpoint that BitNet aims for but can't train

**Precision comparison:**

| Config | Train Counter | Inference Weight | Model on Disk (1M/1B) | Training Memory (1M/1B) |
|---|---|---|---|---|
| Current | int16 | int16 | 1.3 MB / 800 MB | ~6 MB / ~3.2 GB |
| **Phase 7a** | int16 | **int8** | **650 KB / 400 MB** | ~6 MB / ~3.2 GB |
| Phase 7b | **int8** | int8 | 650 KB / 400 MB | **~4 MB / ~2 GB** |
| Phase 7c | int8 | **int4** | **163 KB / 100 MB** | ~4 MB / ~2 GB |
| Phase 7d | int8 | **binary** | **81 KB / 50 MB** | ~4 MB / ~2 GB |
| NVIDIA FP4 | FP8 | FP4 | ~same as 7c | Much more (FP grads) |

---

## Phase 8: Training Improvements ✅ COMPLETE

### Phase 8a: Clip Value Sweep ✅ COMPLETE

**What was implemented:**
- `--sweep-clip` CLI flag sweeps clip values [127, 63, 31, 15, 7] for any architecture
- Prints formatted table with PARSEABLE tags for automated comparison
- Runs specified arch with each clip value, reports top-1/top-5/BPB

**Results** (ELM, 1 seed, 3 epochs):

| Clip | Top-1 | Top-5 |
|------|-------|-------|
| 127  | 9.78% | 19.05% |
| 63   | 11.96% | 28.32% |
| **31** | **16.57%** | **27.33%** |
| 15   | 1.44% | 4.97% |
| 7    | 1.44% | 1.98% |

**Critical assessment**: Clip=31 is marginally better than clip=63 (16.57% vs 16.55% from Phase 7b) — within noise for a single seed. The real finding is that the clip sweet spot is **narrow and fragile**: clip=15 collapses to near-random (1.44%), suggesting the regularization effect is a knife-edge rather than a robust improvement. The optimal clip value is likely architecture- and dataset-dependent, which limits the generality of this finding.

### Phase 8b: Early Stopping (All Models) ✅ COMPLETE

**What was implemented:**
- Validation-based early stopping with best-snapshot for ELM, Perceptron, Stacked ELM, and ESN
- Attention already had this from Phase 5b; pattern replicated to all other models
- Val subset (5000 samples) evaluated after each epoch; best weights restored at end
- Verbose output shows `(best@epoch=acc%)` per epoch

**Critical assessment**: This is **infrastructure, not a breakthrough**. With short runs (2-5 epochs), the impact is minimal — training typically hasn't overfit yet. The main value is safety for longer runs, and it aligns all models with the attention model's existing behavior. It does not address the fundamental limitation that random features on real text produce weak representations.

### Phase 8c: On-the-fly Hidden Computation ✅ COMPLETE

**What was implemented:**
- `--lm-no-precompute` flag skips the O(n_samples × hidden_dim) activation cache
- Recomputes embed→hidden per sample during training
- Enables `--lm-hidden 2048` and higher without OOM

**Results** (hidden=2048, 1 seed, 1 epoch): 3.94% top-1

**Critical assessment**: This trades speed for memory. At hidden=2048 with on-the-fly computation, a single epoch is much slower than hidden=1024 with precompute. The 3.94% result at 1 epoch isn't meaningful (the model needs multiple epochs), but it proves the memory path works. In practice, the precompute path remains faster for hidden≤1024, and the on-the-fly path makes experimentation with larger dims painfully slow.

**Files**: modified `main.rs`, `binary_lm.rs`, `binary_esn.rs`

---

## Phase 9: N-gram Embeddings ✅ COMPLETE

### Phase 9a: Bigram Embedding Layer ✅ COMPLETE

**What was implemented:**
- `--lm-bigram` flag adds a position-independent 256×256 bigram embedding table (65536 u64 entries = 512KB)
- Input width doubles: each position produces [unigram, bigram] (2 × u64 instead of 1 × u64)
- Hidden layer widths double accordingly (hidden_dim × 2*context_len u64 words)
- Supported in ELM and Attention architectures
- Bigram at position i uses bytes `context[i-1]` and `context[i]`; position 0 uses sentinel prev=0

**Results** (ELM, 1 seed, 2 epochs, train-bits=8):
- Without bigram: top-5=25.38% at epoch 1
- With bigram: top-5=**34.32%** at epoch 1 (+9pp)
- Top-1 improvement unclear (needs more epochs/seeds for statistical significance)

**Critical assessment**: The top-5 improvement is promising — bigrams capture "th", "he", "in" etc. which are the strongest signal in byte-level language modeling. However, the input width doubling also **doubles the already-slow training time**, and top-1 didn't clearly improve. The bigram table is position-independent (shared across all positions) to keep memory reasonable, but this means position-specific bigram patterns (e.g., "th" at word start vs. mid-word) are conflated. A position-dependent bigram table would be 128× larger (64MB), which is impractical.

**Memory impact**: +512KB bigram table, +hidden_dim × context_len × 8 bytes for wider hidden weights. Total model ~3MB vs ~1.5MB baseline.

**Files**: modified `binary_lm.rs`, `binary_attention.rs`, `main.rs`

---

## Phase 10: Extended Context Support ✅ COMPLETE

### Phase 10a: Corpus Regeneration

**What was implemented:**
- `export_corpus.py` updated to support `--context N` for context lengths up to 512
- Output filename includes context length for non-default values: `corpus_sequences_256.bin`

### Phase 10b: Rust Data Loading

**Already handled**: `lm_data.rs` reads context_len from the v2 header, so any corpus file works automatically.

### Phase 10c: Attention Parameter Auto-scaling

**What was implemented:**
- When `lm_arch == "attention"` and user didn't explicitly set `--lm-topk`, auto-computes `topk = context_len / heads`
- Ensures H*K = context_len for any context length

**Critical assessment**: These are mechanical code changes, not algorithmic improvements. The real question is whether longer context helps binary models, and the answer from Phase 2's sweep was mixed: context 128 > 64 > 32 > 16, but with severe diminishing returns. Doubling context from 128→256 doubles embedding table size, hidden layer width, and training time. Whether the marginal signal from bytes 129-256 justifies the cost is uncertain — language has strong locality, and most predictive signal is in the last ~20 bytes.

**Files**: modified `export_corpus.py`, `main.rs`

---

## Honest Assessment: State of the Binary LM After Phase 10

### The numbers don't lie

| Metric | Best Binary (ELM i8) | Unigram Baseline | Gap |
|--------|---------------------|-----------------|-----|
| Top-1 on real corpus | **16.57%** | **17.15%** | **-0.58pp (below baseline)** |
| Top-5 on real corpus | **27.33%** | — | — |
| BPB | ~8.0 | 8.0 (random) | **At random baseline** |

The best binary model on the real Gutenberg corpus (~1.4MB, 82 unique byte values) achieves 16.57% top-1 accuracy — **below the unigram baseline** of 17.15% (always predict space). The BPB is ~8.0, which is the random baseline.

### Context: the toy corpus results were misleading

The 98.3% top-1 and 99.9% top-5 results in Experiment 4 (RESULTS.md) were on a 4.7KB corpus repeated ~11x to create 45K sequences. The model was memorizing a ~300 unique sequence vocabulary, not learning language. On a real corpus with 1.1M unique sequences, the same architecture can't learn.

### Why the binary ELM struggles on real text

1. **Random features don't capture language structure**: XNOR+POPCOUNT with random weights computes random hash-like projections. On toy data, enough random features make any problem linearly separable (Cover's theorem). On real data, the features are too noisy — the signal-to-noise ratio is too low for the output perceptron to learn.

2. **The averaged perceptron is too weak an optimizer**: It makes ±1 updates to integer counters. With 256 classes and ~1M training samples, each class gets ~4000 updates per epoch. The perceptron convergence guarantee assumes linear separability — which random features don't reliably provide for complex distributions.

3. **No feature learning**: The entire model is a kernel machine with a random kernel. Real LLMs learn features (attention patterns, embeddings, etc.) through backpropagation. Our model can't learn features at all — everything below the output layer is frozen random.

4. **Comparison with real LMs**: Even a simple byte n-gram model would likely achieve 30-40%+ top-1 on English text. GPT-2 small (117M params) achieves ~3.5 BPB. Our best is ~8.0 BPB. The gap to useful language modeling is at least an order of magnitude.

### What would need to change

The fundamental bottleneck is that **frozen random features are insufficient for language modeling at scale**. Possible paths forward:
- **Learned binary embeddings**: Train the embedding table (not just the output layer)
- **Multi-round iterative refinement**: Use the perceptron's predictions as features for a second round
- **Binary feature selection**: Instead of random projections, select features that correlate with the target
- **Hybrid approach**: Use integer training for some layers, but allow feature adaptation (not fully frozen random)

None of these are within the current "zero gradient" paradigm. The project has demonstrated that integer-only training works for simple classification (93% on digits, beating float32), but the approach has hit a wall on the more complex task of language modeling on real text.

---

## Memory Architecture: Why Binary is Smaller than Float32

**Key insight: frozen random weights cost ZERO storage.** They are regenerated deterministically
from (seed, layer_index, neuron_index) during forward pass. Only trainable weights and the
seed integer need to be stored/checkpointed.

**What is stored on disk (model checkpoint):**
- Trainable int16 weights + averaging sums
- A single u64 seed (to regenerate all frozen random weights)

**What is in memory during training:**
- Trainable weights + averaging sums (working set)
- Mini-batch of hidden activations (recomputed per batch, NOT cached for all samples)
- Regenerated random weights for current layer (one layer at a time)

## Scaling Path to 1B

| Scale | Trainable | Model on Disk | Training Memory | FP32 Equivalent Training | Binary Advantage |
|---|---|---|---|---|---|
| 1M (this plan) | 655K i16 | **1.3 MB** | **~6 MB** | ~17 MB (w+g+Adam+act) | **2.8x smaller** |
| 10M | 3.8M i16 | **7.6 MB** | **~30 MB** | ~120 MB | **4x smaller** |
| 100M | 33M i16 | **66 MB** | **~260 MB** | ~1.2 GB | **4.6x smaller** |
| 1B | 400M i16 | **800 MB** | **~3.2 GB** | ~20 GB (w+g+Adam+act) | **6x smaller** |

**With Phase 7 int8 inference:**

| Scale | Model on Disk (int8) | vs FP32 | vs NVIDIA FP4 |
|---|---|---|---|
| 1M | **650 KB** | 26x smaller | ~2x smaller |
| 1B | **400 MB** | 50x smaller | ~2x smaller |

**Why binary scales better than float32:**
- Float32: 16 bytes/param during training (weights + gradients + Adam state)
- Binary int16: 6 bytes/param during training (weights + averaging sum)
- Binary int8: 3 bytes/param during training
- Frozen random layers: 0 bytes stored, ~1 layer in memory at a time

## Phase 11: HDC + N-gram Baseline ✅ COMPLETE

**Problem**: Best binary model achieves ~17% top-1 — at or below unigram baseline. Root cause: all features are frozen random. Need structured features that capture language patterns.

**Research**: Hyperdimensional Computing (HDC) uses the exact same operations we already have (XOR, POPCOUNT) plus two new 1-3 cycle ops: cyclic bit rotation and majority vote. HDC has been demonstrated for sequence prediction tasks.

**What was implemented:**

### 11a: N-gram Count Baseline (`--lm-arch ngram`)
- `NgramCountBaseline` in `binary_hdc.rs` — simple bigram frequency table
- Single-pass counting: `bigram_count[prev_byte][target] += 1`
- Prediction: `argmax(bigram_count[context[-1]][*])`
- Result: **27.4% top-1, 66.6% top-5** — establishes the TRUE baseline we were missing

### 11b: Pure HDC (`--lm-arch hdc`)
- `BinaryLmHdc` in `binary_hdc.rs`
- HDC N-gram encoding: XOR binding + cyclic rotation + counter bundling → D×(max_ngram-1) features
- Averaged perceptron on structured features (not frozen random)
- Configurable: `--hdc-dim N` (default 4096), `--hdc-ngram N` (default 3)

### 11c: HDC+ELM Hybrid (`--lm-arch hdc-elm`)
- `BinaryLmHdcElm` in `binary_hdc.rs`
- HDC encoding → random binary hidden layer → perceptron output
- Adds ELM's nonlinearity on top of HDC structured features

### SIMD additions (`simd.rs`)
- `rotate_vector_left(vec, shift, out)` — cyclic D-bit rotation across u64 word boundaries
- `majority3(a, b, c, out)` — element-wise bitwise majority vote
- `threshold_i16_to_binary(counters, out)` — threshold i16 counters to packed binary

**New HDC operations** (all 1-3 CPU cycles):
| Operation | Implementation | Purpose |
|-----------|---------------|---------|
| Cyclic rotation | `u64.rotate_left(n)` across vector | Position encoding in N-grams |
| Majority vote / counter bundle | Bit-column counting + threshold | Bundle N-grams into summary vector |
| XOR binding | Existing `^` op | Create compositional N-gram vectors |

**Key design choices:**
- **Counter-based bundling over bitwise majority**: When bundling 100+ N-grams, i16 counters with u16 bit-counting are more numerically stable than cascaded 3-input majority gates
- **Recency weighting**: Last N-gram gets double weight (extra vote) to bias toward most predictive recent context
- **On-the-fly encoding**: HDC features are too expensive to precompute for 1.1M samples; computed per-sample during training
- **Feature dimension = (max_ngram-1) × D**: Concatenating bigram and trigram bundles preserves order-specific information

**Files**: new `binary_hdc.rs`, modified `simd.rs`, `main.rs`, `CLAUDE.md`, `ROADMAP.md`

---

## Phase 12: Learned Binary Features ✅ COMPLETE

**Goal**: Break the unigram ceiling by learning byte embeddings and hidden features via integer-only operations.

### Phase 12a: Learned Embeddings + N-gram Features
- `BinaryLmLearned` in `binary_learned_lm.rs`
- Learned byte embeddings: 256 bits per byte, i8 automaton counters behind each bit
- Multi-channel feature construction: position (XOR pos_embed), bigram (XOR+rotate), trigram (XOR+rotate×2), recency (wider 512-bit last-4)
- Total input: ~99,584 bits (1556 u64 words)
- Stochastic Hebbian embedding updates (~12.5% per bit, avoids catastrophic interference)
- Output stabilizes first (epoch 0), then embedding learning starts (epoch 1+)
- CLI: `--lm-arch learned`, `--embed-dim N`, `--learned-ngram N`

### Phase 12b: Trainable Hidden Layer (Tsetlin-Style)
- First 256 hidden neurons backed by i8 automaton counters (remaining frozen)
- Type I feedback: reinforce target class patterns (~25% stochastic agreement reinforcement, ~12.5% disagreement penalty)
- Type II feedback: weaken features supporting wrong prediction (~25% stochastic)
- Neuron inclusion feedback: ~6% stochastic nudge toward input for inactive neurons
- Hidden counters re-thresholded to binary every 1000 errors + end of epoch
- CLI: `--learned-hidden`

### Phase 12c: Error-Correcting Cascade + Generation Polish
- Stage 2 cascade: small model (512 hidden) trains on combined scores from stage 1
- Bigram interpolation for generation: `final_score = neural_score + lambda * bigram_count`
- CLI: `--learned-cascade`, `--interpolate-lambda N`

### Key Design Decisions (Phase 12)
- **i8 counters (not i16)**: Embedding counters clip to [-16,16] (effectively 5-bit), hidden counters clip to [-16,16]. Narrower range prevents weight destruction (same insight as Phase 7b int8 training).
- **Stochastic update rates**: Embedding ~12.5%, hidden reinforcement ~25%, hidden inclusion ~6%. Different rates create implicit regularization (Tsetlin Machine principle).
- **Flat hidden weight storage**: `Vec<u64>` indexed as `[j * feature_words + w]` instead of `Vec<Vec<u64>>` for better cache locality with 1556-word features.
- **On-the-fly features**: Cannot precompute because embeddings change during training. Feature construction is O(context_len × embed_words) per sample.

**Files**: new `binary_learned_lm.rs`, modified `simd.rs`, `main.rs`, `CLAUDE.md`, `ROADMAP.md`

---

## New Files
1. `export_corpus.py` — corpus download + preprocessing (Phase 1) ✅
2. `rust_bitai/src/binary_esn.rs` — Echo State Network (Phase 4) ✅
3. `rust_bitai/src/binary_attention.rs` — Hamming attention (Phase 5) ✅
4. `rust_bitai/src/binary_hdc.rs` — HDC LM: N-gram count, Pure HDC, HDC+ELM (Phase 11) ✅
5. `rust_bitai/src/binary_learned_lm.rs` — Learned embeddings + N-gram features + trainable hidden (Phase 12) ✅

## Modified Files
1. `rust_bitai/src/lm_data.rs` — new corpus format loader (Phase 1) ✅
2. `rust_bitai/src/binary_lm.rs` — extended context + SIMD + stacked ELM (Phases 2, 3) ✅
3. `rust_bitai/src/simd.rs` — new kernels: xnor_popcount_wide, pack_i8_sign_bits, rotate_vector_left, majority3, threshold_i16_to_binary, apply_counter_updates_i8, threshold_i8_to_u64, apply_counter_updates_i16 (Phases 2, 11, 12) ✅
4. `rust_bitai/src/main.rs` — CLI args, corpus support, sweep-context, val reporting, stacked/ESN/attention/HDC/learned benchmarks ✅

## Verification (per phase)
1. **Data**: `python export_corpus.py && ./rust_bitai --lm -v` — accuracy drops to real baseline ✅
2. **Context**: `--sweep-context` — monotonic improvement 16→128 (needs sufficient epochs) ✅
3. **Stacked**: `--lm-arch stacked` — ensemble scoring, greedy layer-wise training verified ✅
4. **ESN**: `--lm-arch esn` — sequential dependency learning verified on small dataset ✅
5. **Attention**: `--lm-arch attention` — multi-head Hamming attention verified ✅
6. **Generation**: `--generate 200 --sample-k 5` produces varied character sequences ✅
7. **BPB**: `--eval-bpb` reports temperature-calibrated BPB (attention: 7.98 < 8.0 random) ✅
8. **int8 quantization**: `--weight-bits 8` lossless (delta +0.00pp vs i16) ✅
9. **int8 training**: `--train-bits 8` ELM 16.55% (was 4.23% with i16) ✅
10. **Clip sweep**: `--sweep-clip` produces table, best=31 at 16.57% ✅
11. **Early stopping**: `-v` shows `(best@epoch=acc%)` for all architectures ✅
12. **No-precompute**: `--lm-no-precompute --lm-hidden 2048` trains without OOM ✅
13. **Bigram**: `--lm-bigram` top-5 improved to 34.32% (was 25.38%) ✅
14. **Extended context**: `export_corpus.py --context 256` produces valid corpus file ✅
15. **Precision (future)**: int4 within 3%
16. **N-gram baseline**: `--lm-arch ngram --seeds 1` reports ~27% top-1 (bigram counting) ✅
17. **Pure HDC**: `--lm-arch hdc --hdc-dim 2048 --seeds 1 --epochs 2 -v` trains, shows early stopping ✅
18. **HDC+ELM**: `--lm-arch hdc-elm --hdc-dim 2048 --seeds 1 --epochs 2 -v` trains with hidden layer ✅
19. **Learned**: `--lm-arch learned --seeds 1 --epochs 2 -v` trains with learned embeddings ✅
20. **Learned+hidden**: `--lm-arch learned --learned-hidden --seeds 1 --epochs 3 -v` trains with Tsetlin hidden
21. **Learned+cascade**: `--lm-arch learned --learned-cascade --seeds 1 --epochs 5 -v` trains cascade stage 2
