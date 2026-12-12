# Round 2 Agent A: all-linear SmolLM2-135M QAT distillation (CompactRes128, T128, MLX 4-bit)

Date: 2026-11-29. Machine: Apple M3 Pro, 18 GB, MLX 0.32.5, mlx-lm 0.32.2, Python 3.14.3.
Agents B (Metal microbenchmarks) and C (Rust builds) ran on the same machine the whole time.
Load average was 8–16. **All throughput numbers carry contention noise. The quality numbers
(NLL/PPL) are deterministic.**

Code: `tools/bench_bonsai_smollm.py` (modes `speed`, `qat`) and `tools/test_bonsai_smollm_qat.py`.
Pinned inputs: model `HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, dataset
`Salesforce/wikitext` (wikitext-2-raw-v1) `@b08601e04326c79dfdd32d625aee71d232d685c3`.

## Verdicts

| Gate | Criterion | Result | Verdict |
|---|---|---|---|
| Parity test | `test_bonsai_smollm_qat.py -v` 100% pass | 6/6 OK | **PASS** |
| Pilot continuation (Res128) | ≥ 25% val excess NLL recovered at 131K tokens | 74.4% | **PASS** |
| **CompactRes128** (Astra/Fable) | 8-block 95% CI upper bound of NLL(Res QAT) − NLL(MLX4 PTQ) < 0 | +0.119 [+0.065, +0.173] nats; test PPL 29.76 vs 26.42 | **KILL** (at 1M tokens) |
| CompactRes128 strong pass | also beats MLX4 QAT | +0.163 [+0.143, +0.183] vs MLX4 QAT (25.29) | **KILL** |
| **T128** | test PPL ≤ 45 | 71.03 | **KILL** (at 1M tokens) |
| T128 stretch | ≤ 30.3 PPL, CI upper bound vs FP16 ≤ ln 1.5 = 0.405 | +1.257 [+1.132, +1.382] | **KILL** |

Summary: all-linear QAT works. It takes CompactRes128 from PPL 209.9 to 29.8 and T128 from 1.47M
to 71.0. At a matched 1M-token budget, though, CompactRes128 at 50.3 MB still loses to MLX 4-bit
at 59.7 MB, with or without QAT. MLX 4-bit QAT on the same budget gains a further 0.044 nats
(26.42 → 25.29), so the comparison gets harder, not easier, when it is made fair.

## Step 1: pure-MLX GPU STE

Round 1 recomputed `Q(W)` after every optimizer step: NumPy `pack → unpack` on the CPU for each
layer, then copied back to the GPU. The new path does everything in MLX on the GPU (`FQ_MX`,
`mx.compile`):

- `W_rot = pad(W, 576→640).reshape(out, G, 128) @ H128`, a single batched GEMM. H128 is the
  normalized Sylvester matrix: symmetric with H·H = I, so the inverse is the same GEMM.
- The same **6** dead-zone candidates as `bonsai.pack_ternary_g128` (0.5/0.75/1.0/1.25·mean|g|,
  0.33/0.5·max|g|). The brief said 8, but the reference codec has 6, and parity needs exactly 6.
- Closed-form SSE per candidate: with s = mean|g| over the active set, SSE = Σg² − S·s. Each
  candidate therefore costs two reductions (S, C). Trits are built once for the argmin, and the
  first minimum wins, which matches NumPy's strict `<`. The scale is rounded to FP16 before
  reconstruction.
- CompactRes128 runs pass 2 on `g − t0·s0`, using the FP16-rounded s0, as the reference does.
- STE: `w = sg(wq) + (w − sg(w))`. The forward value is **exactly** `wq` (w − w = 0 bitwise) and
  the gradient is the identity. The Round-1 form `w + sg(wq − w)` is not bitwise `wq`, and the
  difference was visible in the export test.
- MLX 4-bit QAT: `mx.dequantize(mx.quantize(fp16(w), 64, 4))` with the same STE. This is
  **bitwise identical** to `mx.quantize` on FP16 weights, which is what `nn.quantize` deploys
  (tested).

Refresh cost for all 210 projections (106.2M weights): 0.65 s → 0.37 s (Res128) and
0.35 s → 0.19 s (T128) after the closed-form rewrite. The loop variant was another 18% faster than
the broadcast variant on 106M elements.

### Training throughput (batch 8 × 256 = 2,048 tokens/step, Adam, clip 1.0)

| Scope | Codec | NumPy round trip (Round-1 method) | Pure-MLX GPU | Speedup |
|---|---|---|---|---|
| all 210 | CompactRes128 | 51 tok/s (median step 30.7 s) | 885 tok/s in the 32-step bench (median step 1.15 s ≈ 1,780); 1,156 over the full 1M run | **17–27×** |
| all 210 | T128 | 184 tok/s (11.2 s/step) | 1,475 (32-step bench); 1,660 (1M run) | **8–9×** |
| all 210 | MLX 4-bit g64 | n/a | 2,272 (bench); 2,260 (1M run) | n/a |
| MLP 90 (Round-1 config) | T128 | 266 tok/s | 1,841 tok/s | **6.9×** |

The NumPy rows are 3 timed steps (all-linear) or 8 (MLP), because each step takes 11–31 s. The
32-step MLX means include contention outliers, and the median step is the cleaner number. Round 1
reported 467 tok/s for MLP-only under different load. A batch-16 run stalled under contention
and was dropped, so all training uses batch 8.

## Step 1 tests: `tools/test_bonsai_smollm_qat.py -v` → **6/6 OK**

- **Parity, T128 and Res128.** Inputs: 5 real layer-15 projections (q, k, o, gate, down, covering
  576- and 1536-input shapes, so 576→640 padding is exercised), plus synthetic matrices with an
  all-zero row, a zero group, and a constant row. Over 43,392 Res128 group-passes (7 matrices, both passes), 2 groups
  differ from the NumPy reference (q_proj 1, gate_proj 1; rate ≤ 1.7e-4). These are threshold or
  SSE ties caused by fp32 GEMM vs butterfly rounding. All other groups have byte-exact codes and
  bit-exact FP16 scales. Dense reconstruction rel L2 ≤ 5.0e-6 including the tie groups (≤ 1.8e-7
  without them). Max abs error on fully matching rows ≤ 1.43e-6. T128 has 0 mismatches on every
  matrix.
- Zero padding / zero groups: shape `[2, 64, 5, 26]` for in = 576, zero rows give code 121 and
  scale 0, and the reconstruction is exactly 0.
- The NumPy decode (`bonsai.unpack_*`) of the MLX-exported codes matches the MLX fake-quant (rel
  L2 < 1e-5). The GPU decode (`decode_mx`) matches it bitwise.
- **Gradients:** for Res128, T128 and MLX4, all **210** shadow weights (q, k, v, o, gate, up, down
  × 30 blocks) receive finite, non-zero gradients. The gradient tree holds only those 210 keys:
  embeddings, norms and the tied lm_head are frozen.
- **Export round trip:** export → fresh model → reload gives a val NLL diff of **0.0** for Res128
  and T128 (needs < 1e-4). A first version decoded with the NumPy butterfly. It flipped 0.015% of
  FP16 weights by 1 ulp, which moved the collapsed T128-PTQ val NLL (14.5) by 7.5e-4. The loader
  now decodes on GPU with the same `@H` GEMM.

## Step 3: QAT protocol

- Student: FP32 shadows for all 210 block linears. Embeddings, norms and the tied lm_head stay
  frozen FP16. Teacher: FP16 SmolLM2-135M.
- Loss: full-vocab KL(teacher ‖ student) on random 256-token windows from the WikiText-2
  **train** split only (2,568,237 tokens). Val and test are never trained on.
- Adam, cosine LR from 1e-4 to 1e-5 over the run, global gradient-norm clip 1.0, seed 0.
- LR: 1e-4 vs 2e-4 on the 131K Res128 pilot, val NLL 3.2865 vs 3.3640, so **1e-4** was used.
  The choice was made on val.
- Val (16,384 tokens) is evaluated every 262,144 tokens. The **best-val** snapshot is restored for
  the final eval and the export.
- Test: the same frozen 32,768 tokens as Round 1 (64 × 512, non-overlapping chunks). FP16 20.21
  and MLX4 PTQ 26.42 reproduce exactly. Paired 8-block (4,096 tokens per block) t(7) 95% CIs.
- Off-domain: TinyShakespeare `/tmp/bitai_corpus.txt` (sha256 `86c4e6aa…c565ed`), 16,384
  tokens starting at token 100,000.
- Token SHA256: train `f2404134…cc57a`, val `b81cf8a0…747bc`, test `def6cd81…8bf5f`, off-domain
  slice `2787ed44…9ed0`. Full hashes are in each run's JSON (`data`).

## Results (WikiText-2 test 32,768 tokens; off-domain 16,384 tokens)

| Model | Packed linear MB | Train tokens | Val PPL | Test NLL | **Test PPL** | ÷ FP16 | Off-domain NLL | Off-domain PPL |
|---|---|---|---|---|---|---|---|---|
| FP16 teacher | 212.34 | 0 | 14.51 | 3.0063 | **20.21** | 1.00 | 3.4749 | 32.29 |
| MLX 4-bit g64 PTQ | 59.72 | 0 | 18.77 | 3.2742 | **26.42** | 1.31 | 3.7415 | 42.16 |
| MLX 4-bit g64 QAT | 59.72 | 1,048,576 | 18.33 | 3.2304 | **25.29** | 1.25 | 3.7553 | 42.75 |
| CompactRes128 PTQ | 50.32 | 0 | 158.88 | 5.3464 | 209.86 | 10.4 | 5.3458 | 209.73 |
| CompactRes128 QAT (pilot) | 50.32 | 131,072 | 26.75 | 3.5853 | 36.07 | 1.78 | 4.4341 | 84.27 |
| **CompactRes128 QAT** | 50.32 | 1,048,576 (best @ 786K) | 21.94 | 3.3933 | **29.76** | 1.47 | 4.1288 | 62.10 |
| T128 PTQ | 25.16 | 0 | 1.32M | 14.2037 | 1.47M | collapse | 13.7585 | 944,545 |
| **T128 QAT** | 25.16 | 1,048,576 (best @ 1M) | 54.48 | 4.2630 | **71.03** | 3.51 | 6.0277 | 414.78 |

Paired 8-block 95% CIs on test (Δ mean NLL, nats):

| Comparison | Δ | 95% CI |
|---|---|---|
| Res128 QAT − MLX4 PTQ | +0.119 | [+0.065, +0.173] |
| Res128 QAT − MLX4 QAT | +0.163 | [+0.143, +0.183] |
| Res128 QAT − FP16 | +0.387 | [+0.327, +0.447] |
| Res128 QAT − Res128 PTQ | −1.953 | [−2.057, −1.849] |
| T128 QAT − FP16 | +1.257 | [+1.132, +1.382] |
| T128 QAT − MLX4 PTQ | +0.989 | [+0.871, +1.106] |
| T128 QAT − T128 PTQ | −9.941 | [−10.208, −9.673] |
| MLX4 QAT − MLX4 PTQ | −0.044 | [−0.087, −0.001] |

Val excess NLL recovered (relative to FP16): Res128 82.7%, T128 88.4%, MLX4 9.2%.

### KL and val curves (every 262,144 tokens)

| Tokens | Res128 KL | Res128 val NLL | T128 KL | T128 val NLL | MLX4 KL | MLX4 val NLL |
|---|---|---|---|---|---|---|
| 0 (PTQ) | n/a | 5.0682 | n/a | 14.09 | n/a | 2.9324 |
| 262K | 0.766 | 3.2195 | 3.521 | 4.6551 | 0.417 | 2.9863 |
| 524K | 0.545 | 3.1395 | 1.734 | 4.1577 | 0.338 | 2.9322 |
| 786K | 0.489 | **3.0883** | 1.504 | 4.0321 | 0.306 | 2.9126 |
| 1.05M | 0.466 | 3.0891 | 1.422 | **3.9979** | 0.291 | **2.9086** |

Wall time for training only, excluding evals: Res128 907 s, T128 632 s, MLX4 464 s. With the
two pilots (232 s + 74 s), the training total is about 38.5 min, above the 20–30 min target
because of contention.

## Exported checkpoints

| Arm | NPZ | SHA256 (npz) | Manifest | Packed bytes | Reload val Δ |
|---|---|---|---|---|---|
| CompactRes128 | `/tmp/r2_smollm_res128_ckpt.npz` | `716957bfbd6c959730d10758797710cfc63ae0585e6f6cca432141ab5d6b634b` | `/tmp/r2_smollm_res128_manifest.json` (sha256 `da0ce520…1e55`) | 50,319,360 | 0.0 |
| T128 | `/tmp/r2_smollm_t128_ckpt.npz` | `4a0b4196b215624ffcbd0487d202ad349f2420cd17d400cc5838407ea32913db` | `/tmp/r2_smollm_t128_manifest.json` (sha256 `af377a69…80c2`) | 25,159,680 | 0.0 |

The manifest has an entry for each of the 210 module names: shape, padded_in, packed key and
shape (uint8 `[out, G, 26]` for T128 and `[2, out, G, 26]` for Res128), and scales key and shape
(FP16). Top-level fields: `codec` (`compact_res128` | `t128_ternary_g128`), `group_size=128`,
base-3 packing (5 trits per byte), the WHT128 rotation, model id and revision, npz SHA256, and the
best step. The layout is exactly what `bonsai.fused_wht128_ternary_g128_matvec` consumes. The
MLX4 QAT arm was not exported; it is the comparator only.

## Findings

1. **The CompactRes128 KILL is robust at this budget.** The gap to MLX4 PTQ is 0.119 nats, and
   val was flat from 786K to 1.05M tokens while the LR decayed. Closing the gap would take about
   0.16 more nats of val NLL. The last two 262K intervals gave 0.08 and then 0.05. A 2M-token run
   is unlikely to cross zero and was not run. Even if it did, MLX4 QAT moves the target 0.044
   nats further down.
2. **T128 had not converged** (val still falling 0.034 nats per 262K at 1M). The gap to the
   ≤ 45 PPL gate is 0.46 nats, far beyond what the curve suggests a few more M tokens could give.
   Ternary at 1.9 bpw on a 135M model needs much more data than 1M tokens, if it can get there
   at all.
3. **Off-domain transfer is weaker than in-domain.** Res128 QAT is 1.47× FP16 on WikiText test
   but 1.92× on Shakespeare. QAT still cuts off-domain PPL from 209.7 to 62.1, so it is not pure
   overfitting, but the KL on WikiText train partly specializes the student. MLX4 QAT gets better
   in-domain (−0.044) and slightly worse off-domain (42.16 → 42.75): the same effect, smaller.
   Future QAT runs should mix in a generic corpus.
4. MLX 4-bit QAT is cheap and trivially correct in MLX 0.32.5 (`mx.quantize`/`mx.dequantize`
   STE on an FP16 cast). Any future ternary claim should be compared against it, not only against
   PTQ.

## Caveats

- One seed (0) per arm. CIs cover eval-token variance, not training-seed variance.
- PPL uses non-overlapping 512-token chunks, the same as Round 1, so absolute values sit above
  sliding-window numbers.
- Ternary PPL is fake-quant: dense FP16 of the exact reconstruction. Fused-kernel parity with
  that reconstruction was verified in Round 1. Decode timing is deferred to the solo run after all
  agents finish.
- Packed MB counts linear weights only. Embeddings and the tied head (28.3M params, FP16) are the
  same in every arm.
- Throughput was measured under heavy contention, so speedup ratios are approximate. The NumPy
  baseline is slow enough that the order of magnitude holds.

## Reproduce

```bash
P=.venv-mlx/bin/python; T=tools/bench_bonsai_smollm.py
$P tools/test_bonsai_smollm_qat.py -v
$P $T speed --backends mlx numpy --codecs res128 t128 mlx4 --steps 32
$P $T qat --codec res128 --tokens 131072 --eval-every 65536 --lr 1e-4          # pilot
$P $T qat --codec res128 --tokens 1048576 --lr 1e-4 \
   --ckpt /tmp/r2_smollm_res128_ckpt.npz --manifest /tmp/r2_smollm_res128_manifest.json --out /tmp/r2_qat_res128_1m.json
$P $T qat --codec t128 --tokens 1048576 --lr 1e-4 \
   --ckpt /tmp/r2_smollm_t128_ckpt.npz --manifest /tmp/r2_smollm_t128_manifest.json --out /tmp/r2_qat_t128_1m.json
$P $T qat --codec mlx4 --tokens 1048576 --lr 1e-4 --out /tmp/r2_qat_mlx4_1m.json
```

Raw JSON: `/tmp/r2_qat_{res128,t128,mlx4}_1m.json`, `/tmp/r2_pilot_res128_lr{1e-4,2e-4}.json`,
`/tmp/r2_speed_{mlx_b8,numpy_all,mlp}.json`. The per-chunk test NLL arrays are in each QAT JSON.
