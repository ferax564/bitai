# R4 Bet 2 — Fuzzy retrieval beyond exact copy (Astra Idea 1) + MDL state-splitting automaton (Astra Idea 2)

**Date:** 2026-11-29 · **Hardware:** boat.dev `bx_94w6q2at`, type **small** (2 vCPU, 4 GB, x86_64, Rust 1.97.1). It is now **stopped**, and `bx_xae4e3df` was not touched. The Mac ran only unit tests and two short single-thread smoke runs.
**Binary:** `rust_bitai/src/bin/bench_bet2_fuzzy_retrieval.rs` (std only, no crates). The VM build sha256 is `5f2c47b7c3b854e3df1e99563fa768207c34c1811a147efbe946a4c37c009e16`.
**Data:**
- `text8`: 100,000,000 B, sha256 `6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7`, fetched on the VM.
- Python stream: sorted `BitAi/tools/*.py` (92 files), concatenated, first 200,000 B, sha256 `1229242b5fe5ba452c9ad1784dcc6ab2da6051d1135a81f781715d373571dadd`.

**Tests:** `cargo test --release --bin bench_bet2_fuzzy_retrieval` gives **6/6 green on the VM (x86_64)** and **6/6 on the Mac (ARM64)**.

## TL;DR — verdicts

| Gate | Verdict | Evidence (text8 confirm `[96M,97M)`, 999,872 B) |
|---|---|---|
| **Natural-text breakthrough** (≥ 0.15 over better WB on text8 AND Python, ≥ 0.03 over best exact, e6-miss CI < 0) | **KILL** | The best fuzzy arm, `A:adaptive-masks`, gains **+0.090** over online WB on text8 and **+0.055** on Python. Both are far below 0.15. It is **0.0053 BPB *worse*** than exact-cascade [+0.0045, +0.0062]. On exact6_miss positions it is +0.0006 [+0.0001, +0.0010], i.e. no gain. No arm passes any of the three conditions on text8. |
| **Synthetic positive control** (≥ 90% clean value acc at lags 64/512/2048 AND beats exact on 1-byte-corrupted keys) | **PASS on Base B** (fixed-spaced, adaptive, XNOR). **Base A: pass only with an online mixer.** | B:adaptive gets 99.7–99.9% on corrupted keys vs 78.7–81.5% for exact-cascade, and ≥ 99.9% clean at every lag. XNOR gets only 80.6–82.9% on corrupted keys (barely above exact). |
| **Kill XNOR** (fixed-spaced/adaptive within 0.01 BPB and faster) | **KILL XNOR (by dominance, not by the literal rule)** | Fixed-spaced and adaptive *beat* XNOR by 0.016 / 0.031 BPB but are slower, so the literal rule does not fire. However, plain exact-cascade beats XNOR by 0.036 BPB *and* is faster (0.65 vs 0.76 µs/B). On corrupted synthetic keys XNOR recovers almost nothing (82% vs 80%). |
| **MDL automaton** (≥ 0.02 BPB better than equal-byte suffix tree, 95% CI > 0, reusable states) | **KILL** | Pre-registered config (8 bits/byte, 30K window): **+0.0232 *worse*** [+0.0212, +0.0252]. The best of a 6-config post-hoc sweep (8 bits/byte, 5K window) is −0.0167 [−0.0199, −0.0133]: below the 0.02 bar, post-hoc, and at only 71 KB, nowhere near the 2 MB budget. Predicates are reused (e.g. `curword len>=3` in 9 base states), but there are no shared states. |

**One-line conclusion.** On natural text and Python, "fuzzy" retrieval never beats exact suffix copy with a 4/6/8/12 longest-match cascade. The learner rediscovers that copy should *shorten* the key (exact-4/5) rather than skip bytes inside it. The mechanism works when corruption is real (synthetic), but text has almost none.

## 1. What was built

All arms run in **one prequential pass per slice** over shared state:
- For every position the code predicts from state that has seen bytes `< t` only, scores byte `t`, and only then updates the bases and registers the continuation `t`.
- The unit test `no_future_leakage_all_arms` flips byte k and asserts that every arm's cost at positions `< k` is bit-identical.

**Bases**
- **Base A** (fast diagnostic): Witten–Bell order 5 over **full 256-byte support**. The common escape policy is order −1 = uniform 1/256, and the distribution is quantised to integer frequencies ≥ 1 (total ≈ 65,536).
  - **Frozen WB** is trained on text8 `0..10M` (the Python version is trained on the first 50 KB) and then frozen.
  - **Online WB** continues to update.
  - A third copy, `WbHeads`, is capped at 8.97 MB so that WB plus the largest head stays ≤ 10 MB. Its cap was never reached on text8 (8.80 MB at the end of confirm), so heads and online WB see identical base predictions.
  - Byte accounting is `4C + 4(C+1) + 5E`, the same as R3.
- **Base B** (100% zero-multiply integer base): a binary-tree suffix predictor coding 8 MSB-first bits per byte.
  - Orders 0/1 are direct tables. Orders 2–5 use XOR tabulation hashing into 2^20-slot u16 tables, each slot holding 12-bit probability + 4-bit confidence.
  - Orders are combined by a stretch-LUT logit sum with confidence right-shifts, then a squash LUT. The update is `p += (t−p) >> rate[n]`.
  - Size is 8,578,560 B.

**Proposal mixing (shared by every head, both bases, zero-multiply).** A head proposes one byte plus a confidence bucket. Each bucket picks one of 11 shift options by cumulative integer code length (a 16 KB msb+mantissa log2 LUT):
- 7 "minor" options: `q' = q − (q>>s) + [y=pred]·(T>>s)`, s ∈ {1,2,3,4,5,6,8}.
- 3 "major" options: `q' = (q>>s) + 1 + [y=pred]·(T − (T>>s))`, s ∈ {2,4,6}.
- off.

In Base B the same formulas apply per bit along the proposal's path, until the target diverges. Both normalisations are exact: unit test `normalization_256` checks Σ = denominator for A and Σ_y P(y) = 1 to 1e-9 for B.

Mixer choices are learned **only on val** (text8 `[90M,90.1M)`) or the tuning prefix (Python `[128, 50K)`), then **frozen** for test/confirm. The adaptive-mask scores are the method itself, so they keep learning online, prequentially.

**Retrieval rules (all arms).**
- Shared 4,096-B ring. Every candidate's age is checked to be in **17..=4096**.
- Each long table gets position `t` inserted **16 steps late**, so a newer occurrence can never evict a legal ≥ 17-byte-old one.
- Per mask, a 32 KB table: 2,048 buckets × 4 ways of packed (pos16, tag16). Insert replaces the same-tag entry, else the oldest way.
- One probe = one bucket read, yielding ≤ 1 candidate. The cap is **≤ 16 probes/byte**.
- Unit test `exact_copy_ring_bounds` checks the age boundaries: age 13/16 is a miss in the long table and a hit in the short one; age 17 and 4096 hit the long table; age 4097 misses both.

**Arms**

| Arm | Probes | Rule |
|---|---|---|
| exact-4/6/8/12 | 1 | single exact suffix |
| exact-cascade | 4 | longest of 12 → 8 → 6 → 4 |
| fixed-spaced | 16 | exact 12/8/6/4, plus 12 spaced masks: drop −1, drop −2, drop −3, drop −1 over 8, drop −1/−2 over 12, odd/even bytes, prefix+suffix `xxxx....xxxx`, `xxx......xxx`, `-1,-2,-5..-8`, distant `-6..-11`. Fixed priority is popcount-descending. |
| adaptive-masks (Idea 1) | 16 | bank of 28 = the 16 above + 12 extra. Each byte probes exact-6, the 12 best-scoring masks for its context, and 3 masks on a rotating exploration schedule. Context = 24 classes: last-byte category × previous-byte class. Score per (context, exact-6 present?, mask) is the **exact integer excess code length** of the mask's proposal vs exact-6's proposal (vs no proposal when exact-6 misses), at fixed reference weight s=2, with halving decay. The argmin is selected; unit test `mask_excess_loss_accounting`. |
| xnor-hamming | 16 | 64-bit signature = weighted majority (shift weights 4,4,2,2,1×8) of seeded position-specific ±1 byte codes. Four 16-bit LSH bands, 4 most recent positions each. Candidates are reranked by `popcount(xnor)` with age tie-break, and the bucket is Hamming distance. Unit test `xnor_popcount_symmetry`. |
| age≤16 controls | same | identical heads but only candidates of age 1..16 (separate tables, immediate insertion) |

Bucket features: coarse class (6), plus a 2-bit **hit streak** of the arm's previous proposals, plus head-specific confidence (cascade length / popcount class / agreement / Hamming bucket).

**Zero-multiply check (objdump, x86_64 VM binary).** The build has 16 `zm_*` functions:
- Base B: `zm_set_ctx`, `zm_predict`, `zm_update`, `zm_code_byte`
- mask bank: `zm_hash`, `zm_probe`, `zm_register`
- XNOR: `zm_signature`, `zm_search`, `zm_register`
- mixing and learning: `zm_bit_mix`, `zm_bcosts`, `Mixer::zm_learn`, `Adapt::zm_propose`, `Adapt::zm_learn`
- arm dispatch: `Inst::zm_propose`

All 16 contain **0** `mul/imul/mulx/pmul` instructions. The first audit found 4 sites:
- an 88-byte mixer row stride;
- `explore % 28`, compiled to a reciprocal multiply;
- the `×28` score stride;
- `std` driftsort inside `Adapt::zm_learn`.

All 4 were removed (power-of-two strides, a wrapping counter, a hand insertion sort), and the results are unchanged.

What is not zero-multiply:
- f64 is used only for Base A (diagnostic by spec) and for *reporting* BPB/CIs.
- Init-time RNG/LUT construction uses multiplies.
- The harness loop is not part of the predictor.

## 2. text8 — CONFIRM `[96M, 97M)` (999,872 scored bytes; exact6_miss = 632,062 = 63.2%)

- "best-exact" = exact-cascade for both bases, picked on val.
- Δ = arm − reference (bits/byte); negative = arm better. Paired block bootstrap, 1,000 resamples.
- µs/B = single-arm end-to-end timing (§6).

| arm | probes/B | deployed B | µs/B | BPB | BPB@e6miss | Δ vs online-WB (all, 4096B) | Δ vs best-exact all: 500B / 4096B CI | Δ vs best-exact e6miss: 500B / 4096B CI |
|---|---|---|---|---|---|---|---|---|
| A:frozen-WB | 0 | 8,397,538 | 0.446 | 1.8723 | 1.9631 | — | — | — |
| A:online-WB | 0 | 8,801,553 | 0.480 | 1.8025 | 1.9256 | — | — | — |
| A:online-WB-heads-cap | 0 | 8,801,553 | 0.526 | 1.8025 | 1.9256 | — | — | — |
| A:exact-4 | 1 | 8,910,865 | 0.579 | 1.7277 | 1.8947 | -0.0747 [-0.0806, -0.0695] | +0.0209 [+0.0193, +0.0225] / [+0.0187, +0.0235] | +0.0003 [-0.0001, +0.0006] / [-0.0003, +0.0009] |
| A:exact-6 | 1 | 8,910,865 | 0.581 | 1.7319 | 1.9256 | -0.0706 [-0.0768, -0.0654] | +0.0250 [+0.0237, +0.0262] / [+0.0232, +0.0272] | +0.0311 [+0.0297, +0.0325] / [+0.0289, +0.0335] |
| A:exact-8 | 1 | 8,910,865 | 0.604 | 1.7447 | 1.9254 | -0.0577 [-0.0638, -0.0530] | +0.0378 [+0.0364, +0.0393] / [+0.0354, +0.0406] | +0.0309 [+0.0296, +0.0323] / [+0.0288, +0.0333] |
| A:exact-12 | 1 | 8,910,865 | 0.609 | 1.7684 | 1.9256 | -0.0341 [-0.0385, -0.0305] | +0.0615 [+0.0595, +0.0637] / [+0.0576, +0.0659] | +0.0311 [+0.0297, +0.0324] / [+0.0289, +0.0335] |
| A:exact-cascade | 4 | 9,009,937 | 0.651 | 1.7069 | 1.8945 | -0.0956 [-0.1041, -0.0887] | — | — |
| A:fixed-spaced | 16 | 9,406,225 | 0.919 | 1.7276 | 1.9186 | -0.0748 [-0.0824, -0.0690] | +0.0208 [+0.0201, +0.0215] / [+0.0195, +0.0221] | +0.0242 [+0.0232, +0.0251] / [+0.0227, +0.0257] |
| A:adaptive-masks | 16 | 9,815,585 | 1.359 | 1.7122 | 1.8950 | -0.0903 [-0.0975, -0.0840] | +0.0053 [+0.0046, +0.0060] / [+0.0045, +0.0062] | +0.0006 [+0.0001, +0.0010] / [+0.0001, +0.0010] |
| A:xnor-hamming | 16 | 9,172,753 | 0.758 | 1.7433 | 1.9151 | -0.0592 [-0.0654, -0.0542] | +0.0364 [+0.0350, +0.0378] / [+0.0341, +0.0389] | +0.0207 [+0.0195, +0.0218] / [+0.0191, +0.0221] |
| A:age<=16:cascade | 4 | 9,009,937 | 0.604 | 1.8015 | 1.9241 | -0.0009 [-0.0013, -0.0006] | +0.0946 [+0.0908, +0.0987] / [+0.0879, +0.1032] | +0.0296 [+0.0283, +0.0310] / [+0.0275, +0.0319] |
| A:age<=16:fixed | 16 | 9,406,225 | 0.929 | 1.8018 | 1.9245 | -0.0006 [-0.0009, -0.0004] | +0.0950 [+0.0911, +0.0990] / [+0.0882, +0.1035] | +0.0300 [+0.0287, +0.0314] / [+0.0279, +0.0323] |
| A:age<=16:adaptive | 16 | 9,815,585 | 1.486 | 1.8019 | 1.9244 | -0.0005 [-0.0008, -0.0003] | +0.0950 [+0.0912, +0.0991] / [+0.0882, +0.1036] | +0.0300 [+0.0286, +0.0313] / [+0.0278, +0.0322] |
| A:age<=16:xnor | 16 | 9,172,753 | 0.868 | 1.8025 | 1.9254 | +0.0000 [-0.0001, +0.0001] | +0.0956 [+0.0916, +0.0997] / [+0.0887, +0.1041] | +0.0309 [+0.0295, +0.0323] / [+0.0287, +0.0333] |
| B:base-only | 0 | 8,578,560 | 0.198 | 2.4029 | 2.5856 | — | — | — |
| B:exact-4 | 1 | 8,687,872 | 0.401 | 2.2398 | 2.5223 | +0.4374 [+0.4219, +0.4529] | +0.0268 [+0.0251, +0.0284] / [+0.0246, +0.0293] | +0.0018 [+0.0016, +0.0020] / [+0.0015, +0.0021] |
| B:exact-6 | 1 | 8,687,872 | 0.378 | 2.2622 | 2.5856 | +0.4598 [+0.4445, +0.4752] | +0.0492 [+0.0474, +0.0510] / [+0.0465, +0.0522] | +0.0650 [+0.0627, +0.0673] / [+0.0616, +0.0687] |
| B:exact-8 | 1 | 8,687,872 | 0.356 | 2.2955 | 2.5852 | +0.4931 [+0.4778, +0.5086] | +0.0825 [+0.0801, +0.0849] / [+0.0785, +0.0868] | +0.0646 [+0.0623, +0.0669] / [+0.0612, +0.0682] |
| B:exact-12 | 1 | 8,687,872 | 0.369 | 2.3479 | 2.5855 | +0.5455 [+0.5314, +0.5600] | +0.1349 [+0.1314, +0.1388] / [+0.1283, +0.1422] | +0.0650 [+0.0627, +0.0673] / [+0.0616, +0.0686] |
| B:exact-cascade | 4 | 8,786,944 | 0.499 | 2.2130 | 2.5205 | +0.4106 [+0.3935, +0.4273] | — | — |
| B:fixed-spaced | 16 | 9,183,232 | 0.942 | 2.2375 | 2.5488 | +0.4350 [+0.4192, +0.4507] | +0.0244 [+0.0232, +0.0257] / [+0.0226, +0.0262] | +0.0283 [+0.0265, +0.0301] / [+0.0260, +0.0307] |
| B:adaptive-masks | 16 | 9,592,592 | 1.851 | 2.2187 | 2.5208 | +0.4163 [+0.3997, +0.4327] | +0.0057 [+0.0049, +0.0066] / [+0.0048, +0.0067] | +0.0003 [-0.0003, +0.0010] / [-0.0004, +0.0010] |
| B:xnor-hamming | 16 | 8,949,760 | 0.654 | 2.2821 | 2.5503 | +0.4797 [+0.4640, +0.4949] | +0.0691 [+0.0667, +0.0716] / [+0.0653, +0.0732] | +0.0297 [+0.0278, +0.0318] / [+0.0270, +0.0328] |
| B:age<=16:cascade | 4 | 8,786,944 | 0.487 | 2.3997 | 2.5818 | +0.5973 [+0.5851, +0.6099] | +0.1867 [+0.1813, +0.1925] / [+0.1769, +0.1984] | +0.0613 [+0.0589, +0.0636] / [+0.0579, +0.0648] |
| B:age<=16:fixed | 16 | 9,183,232 | 0.928 | 2.3999 | 2.5823 | +0.5975 [+0.5853, +0.6101] | +0.1869 [+0.1815, +0.1928] / [+0.1771, +0.1986] | +0.0617 [+0.0595, +0.0640] / [+0.0584, +0.0653] |
| B:age<=16:adaptive | 16 | 9,592,592 | 1.612 | 2.3998 | 2.5821 | +0.5974 [+0.5852, +0.6100] | +0.1868 [+0.1814, +0.1927] / [+0.1770, +0.1985] | +0.0616 [+0.0593, +0.0640] / [+0.0582, +0.0652] |
| B:age<=16:xnor | 16 | 8,949,760 | 0.547 | 2.4013 | 2.5837 | +0.5989 [+0.5869, +0.6114] | +0.1883 [+0.1829, +0.1941] / [+0.1785, +0.2000] | +0.0632 [+0.0609, +0.0655] / [+0.0597, +0.0668] |

**Better WB comparator** = online WB, 1.8025 (frozen WB: 1.8723).

**Reading the table.**
1. Only exact copy matters. Exact-cascade alone gives −0.096 BPB vs online WB, and every fuzzy arm is *worse* than exact-cascade overall.
2. On exact6_miss positions nothing fuzzy helps beyond exact-4. The arms that do best there are the ones containing exact-4 (exact-4 / cascade / adaptive: 1.8947 / 1.8945 / 1.8950 vs online WB 1.9256). Spaced masks and XNOR are +0.02–0.03 worse than cascade there.
3. **Age ≤ 16 controls:** all the gain disappears (≤ 0.001 BPB vs WB). Whatever retrieval gives here is genuinely long-range (17..4096); within 16 bytes the order-5 WB already has it.
4. **Base B** is a weak base: 2.403 vs WB 1.80, i.e. a 0.6 BPB gap that would have to be closed before it is a viable LM. The retrieval ordering is identical on it (cascade 2.2130 best; adaptive +0.0057; fixed +0.0244; XNOR +0.0691).

### text8 historical TEST `[95M, 95.1M)` (99,872 B; exact6_miss 65.3%)

| arm | probes/B | deployed B | µs/B | BPB | BPB@e6miss | Δ vs online-WB (all, 4096B) | Δ vs best-exact all: 500B / 4096B CI | Δ vs best-exact e6miss: 500B / 4096B CI |
|---|---|---|---|---|---|---|---|---|
| A:frozen-WB | 0 | 8,397,538 | 0.446 | 1.9510 | 1.9440 | — | — | — |
| A:online-WB | 0 | 8,434,720 | 0.480 | 1.8711 | 1.9150 | — | — | — |
| A:online-WB-heads-cap | 0 | 8,434,720 | 0.526 | 1.8711 | 1.9150 | — | — | — |
| A:exact-4 | 1 | 8,544,032 | 0.579 | 1.7692 | 1.8744 | -0.1024 [-0.1166, -0.0888] | +0.0259 [+0.0207, +0.0317] / [+0.0192, +0.0343] | -0.0011 [-0.0025, +0.0002] / [-0.0028, +0.0007] |
| A:exact-6 | 1 | 8,544,032 | 0.581 | 1.7765 | 1.9150 | -0.0954 [-0.1104, -0.0817] | +0.0332 [+0.0292, +0.0376] / [+0.0284, +0.0387] | +0.0395 [+0.0345, +0.0449] / [+0.0328, +0.0474] |
| A:exact-8 | 1 | 8,544,032 | 0.604 | 1.7942 | 1.9150 | -0.0776 [-0.0916, -0.0649] | +0.0508 [+0.0461, +0.0558] / [+0.0439, +0.0590] | +0.0394 [+0.0346, +0.0450] / [+0.0328, +0.0473] |
| A:exact-12 | 1 | 8,544,032 | 0.609 | 1.8239 | 1.9151 | -0.0477 [-0.0599, -0.0373] | +0.0804 [+0.0736, +0.0872] / [+0.0717, +0.0905] | +0.0396 [+0.0347, +0.0451] / [+0.0329, +0.0473] |
| A:exact-cascade | 4 | 8,643,104 | 0.651 | 1.7433 | 1.8755 | -0.1288 [-0.1478, -0.1116] | — | — |
| A:fixed-spaced | 16 | 9,039,392 | 0.919 | 1.7695 | 1.9048 | -0.1025 [-0.1190, -0.0880] | +0.0262 [+0.0235, +0.0291] / [+0.0222, +0.0302] | +0.0293 [+0.0257, +0.0333] / [+0.0246, +0.0346] |
| A:adaptive-masks | 16 | 9,448,752 | 1.359 | 1.7511 | 1.8749 | -0.1210 [-0.1377, -0.1056] | +0.0077 [+0.0047, +0.0108] / [+0.0036, +0.0122] | -0.0006 [-0.0023, +0.0011] / [-0.0029, +0.0012] |
| A:xnor-hamming | 16 | 8,805,920 | 0.758 | 1.7925 | 1.9042 | -0.0794 [-0.0926, -0.0670] | +0.0491 [+0.0440, +0.0539] / [+0.0429, +0.0564] | +0.0286 [+0.0248, +0.0327] / [+0.0245, +0.0335] |
| A:age<=16:cascade | 4 | 8,643,104 | 0.604 | 1.8690 | 1.9129 | -0.0021 [-0.0034, -0.0009] | +0.1254 [+0.1132, +0.1385] / [+0.1102, +0.1453] | +0.0373 [+0.0327, +0.0425] / [+0.0314, +0.0442] |
| A:age<=16:fixed | 16 | 9,039,392 | 0.929 | 1.8695 | 1.9135 | -0.0016 [-0.0027, -0.0006] | +0.1260 [+0.1138, +0.1390] / [+0.1106, +0.1461] | +0.0379 [+0.0332, +0.0433] / [+0.0318, +0.0452] |
| A:age<=16:adaptive | 16 | 9,448,752 | 1.486 | 1.8695 | 1.9133 | -0.0016 [-0.0026, -0.0006] | +0.1260 [+0.1137, +0.1390] / [+0.1105, +0.1461] | +0.0378 [+0.0331, +0.0430] / [+0.0316, +0.0451] |
| A:age<=16:xnor | 16 | 8,805,920 | 0.868 | 1.8705 | 1.9143 | -0.0006 [-0.0014, +0.0000] | +0.1269 [+0.1146, +0.1399] / [+0.1114, +0.1470] | +0.0388 [+0.0339, +0.0444] / [+0.0324, +0.0464] |
| B:base-only | 0 | 8,578,560 | 0.198 | 2.5069 | 2.5746 | — | — | — |
| B:exact-4 | 1 | 8,687,872 | 0.401 | 2.2966 | 2.5012 | +0.4242 [+0.3902, +0.4613] | +0.0317 [+0.0261, +0.0375] / [+0.0261, +0.0385] | +0.0018 [+0.0011, +0.0024] / [+0.0009, +0.0025] |
| B:exact-6 | 1 | 8,687,872 | 0.378 | 2.3245 | 2.5746 | +0.4524 [+0.4184, +0.4886] | +0.0595 [+0.0544, +0.0655] / [+0.0526, +0.0684] | +0.0752 [+0.0679, +0.0838] / [+0.0647, +0.0880] |
| B:exact-8 | 1 | 8,687,872 | 0.356 | 2.3659 | 2.5743 | +0.4938 [+0.4595, +0.5283] | +0.1010 [+0.0938, +0.1087] / [+0.0896, +0.1143] | +0.0750 [+0.0678, +0.0836] / [+0.0644, +0.0879] |
| B:exact-12 | 1 | 8,687,872 | 0.369 | 2.4306 | 2.5747 | +0.5584 [+0.5244, +0.5925] | +0.1655 [+0.1547, +0.1768] / [+0.1487, +0.1852] | +0.0753 [+0.0680, +0.0838] / [+0.0647, +0.0881] |
| B:exact-cascade | 4 | 8,786,944 | 0.499 | 2.2650 | 2.4994 | +0.3922 [+0.3565, +0.4304] | — | — |
| B:fixed-spaced | 16 | 9,183,232 | 0.942 | 2.2950 | 2.5334 | +0.4226 [+0.3891, +0.4571] | +0.0300 [+0.0261, +0.0341] / [+0.0252, +0.0358] | +0.0339 [+0.0279, +0.0401] / [+0.0275, +0.0419] |
| B:adaptive-masks | 16 | 9,592,592 | 1.851 | 2.2746 | 2.5011 | +0.4022 [+0.3671, +0.4404] | +0.0096 [+0.0062, +0.0130] / [+0.0054, +0.0142] | +0.0017 [-0.0007, +0.0043] / [-0.0009, +0.0045] |
| B:xnor-hamming | 16 | 8,949,760 | 0.654 | 2.3522 | 2.5379 | +0.4798 [+0.4464, +0.5150] | +0.0871 [+0.0797, +0.0944] / [+0.0775, +0.0981] | +0.0384 [+0.0324, +0.0447] / [+0.0317, +0.0459] |
| B:age<=16:cascade | 4 | 8,786,944 | 0.487 | 2.5019 | 2.5693 | +0.6303 [+0.6028, +0.6613] | +0.2366 [+0.2201, +0.2548] / [+0.2170, +0.2599] | +0.0699 [+0.0630, +0.0778] / [+0.0606, +0.0808] |
| B:age<=16:fixed | 16 | 9,183,232 | 0.928 | 2.5026 | 2.5703 | +0.6310 [+0.6035, +0.6622] | +0.2372 [+0.2207, +0.2556] / [+0.2175, +0.2609] | +0.0709 [+0.0638, +0.0789] / [+0.0612, +0.0821] |
| B:age<=16:adaptive | 16 | 9,592,592 | 1.612 | 2.5024 | 2.5700 | +0.6308 [+0.6033, +0.6619] | +0.2371 [+0.2204, +0.2553] / [+0.2174, +0.2606] | +0.0706 [+0.0636, +0.0786] / [+0.0610, +0.0819] |
| B:age<=16:xnor | 16 | 8,949,760 | 0.547 | 2.5042 | 2.5716 | +0.6327 [+0.6047, +0.6635] | +0.2389 [+0.2224, +0.2573] / [+0.2187, +0.2639] | +0.0722 [+0.0646, +0.0806] / [+0.0617, +0.0847] |

### text8 VAL `[90M, 90.1M)` (mixers learn here)

| arm | probes/B | deployed B | BPB | BPB@e6miss |
|---|---|---|---|---|
| A:frozen-WB | 0 | 8,397,538 | 1.8603 | 1.9003 |
| A:online-WB | 0 | 8,429,797 | 1.7823 | 1.8692 |
| A:online-WB-heads-cap | 0 | 8,429,797 | 1.7823 | 1.8692 |
| A:exact-4 | 1 | 8,539,109 | 1.7163 | 1.8448 |
| A:exact-6 | 1 | 8,539,109 | 1.7150 | 1.8692 |
| A:exact-8 | 1 | 8,539,109 | 1.7254 | 1.8687 |
| A:exact-12 | 1 | 8,539,109 | 1.7502 | 1.8691 |
| A:exact-cascade | 4 | 8,638,181 | 1.6924 | 1.8441 |
| A:fixed-spaced | 16 | 9,034,469 | 1.7102 | 1.8651 |
| A:adaptive-masks | 16 | 9,443,829 | 1.6979 | 1.8449 |
| A:xnor-hamming | 16 | 8,800,997 | 1.7315 | 1.8659 |
| A:age<=16:cascade | 4 | 8,638,181 | 1.7822 | 1.8690 |
| A:age<=16:fixed | 16 | 9,034,469 | 1.7825 | 1.8693 |
| A:age<=16:adaptive | 16 | 9,443,829 | 1.7826 | 1.8693 |
| A:age<=16:xnor | 16 | 8,800,997 | 1.7824 | 1.8692 |
| B:base-only | 0 | 8,578,560 | 2.3675 | 2.4948 |
| B:exact-4 | 1 | 8,687,872 | 2.2180 | 2.4417 |
| B:exact-6 | 1 | 8,687,872 | 2.2313 | 2.4948 |
| B:exact-8 | 1 | 8,687,872 | 2.2579 | 2.4937 |
| B:exact-12 | 1 | 8,687,872 | 2.3116 | 2.4946 |
| B:exact-cascade | 4 | 8,786,944 | 2.1842 | 2.4405 |
| B:fixed-spaced | 16 | 9,183,232 | 2.2034 | 2.4616 |
| B:adaptive-masks | 16 | 9,592,592 | 2.1945 | 2.4434 |
| B:xnor-hamming | 16 | 8,949,760 | 2.2532 | 2.4692 |
| B:age<=16:cascade | 4 | 8,786,944 | 2.3666 | 2.4940 |
| B:age<=16:fixed | 16 | 9,183,232 | 2.3668 | 2.4941 |
| B:age<=16:adaptive | 16 | 9,592,592 | 2.3671 | 2.4945 |
| B:age<=16:xnor | 16 | 8,949,760 | 2.3664 | 2.4936 |

## 3. Python stream — CONFIRM `[50K, 200K)` (150,000 B; exact6_miss 53.3%; mixers tuned on `[128, 50K)`)

| arm | probes/B | deployed B | µs/B | BPB | BPB@e6miss | Δ vs online-WB (all, 4096B) | Δ vs best-exact all: 500B / 4096B CI | Δ vs best-exact e6miss: 500B / 4096B CI |
|---|---|---|---|---|---|---|---|---|
| A:frozen-WB | 0 | 708,606 | 0.446 | 3.5217 | 3.8106 | — | — | — |
| A:online-WB | 0 | 1,748,853 | 0.480 | 1.9940 | 2.5259 | — | — | — |
| A:online-WB-heads-cap | 0 | 1,748,853 | 0.526 | 1.9940 | 2.5259 | — | — | — |
| A:exact-4 | 1 | 1,858,165 | 0.579 | 1.9683 | 2.5177 | -0.0257 [-0.0307, -0.0215] | +0.0372 [+0.0323, +0.0417] / [+0.0304, +0.0447] | -0.0003 [-0.0005, -0.0001] / [-0.0005, -0.0001] |
| A:exact-6 | 1 | 1,858,165 | 0.581 | 1.9590 | 2.5259 | -0.0351 [-0.0419, -0.0294] | +0.0278 [+0.0244, +0.0312] / [+0.0229, +0.0333] | +0.0080 [+0.0069, +0.0092] / [+0.0063, +0.0096] |
| A:exact-8 | 1 | 1,858,165 | 0.604 | 1.9513 | 2.5259 | -0.0429 [-0.0517, -0.0353] | +0.0201 [+0.0181, +0.0223] / [+0.0171, +0.0231] | +0.0078 [+0.0068, +0.0091] / [+0.0061, +0.0095] |
| A:exact-12 | 1 | 1,858,165 | 0.609 | 1.9522 | 2.5259 | -0.0419 [-0.0513, -0.0336] | +0.0210 [+0.0189, +0.0233] / [+0.0175, +0.0250] | +0.0079 [+0.0069, +0.0092] / [+0.0062, +0.0095] |
| A:exact-cascade | 4 | 1,957,237 | 0.651 | 1.9311 | 2.5180 | -0.0629 [-0.0745, -0.0527] | — | — |
| A:fixed-spaced | 16 | 2,353,525 | 0.919 | 1.9254 | 2.5033 | -0.0689 [-0.0811, -0.0572] | -0.0057 [-0.0089, -0.0029] / [-0.0097, -0.0023] | -0.0147 [-0.0204, -0.0096] / [-0.0223, -0.0086] |
| A:adaptive-masks | 16 | 2,762,885 | 1.359 | 1.9388 | 2.5000 | -0.0552 [-0.0652, -0.0454] | +0.0077 [+0.0031, +0.0120] / [+0.0013, +0.0142] | -0.0180 [-0.0241, -0.0121] / [-0.0271, -0.0104] |
| A:xnor-hamming | 16 | 2,120,053 | 0.758 | 1.9407 | 2.5134 | -0.0534 [-0.0650, -0.0434] | +0.0095 [+0.0070, +0.0122] / [+0.0062, +0.0126] | -0.0046 [-0.0069, -0.0024] / [-0.0073, -0.0021] |
| A:age<=16:cascade | 4 | 1,957,237 | 0.604 | 1.9920 | 2.5263 | -0.0020 [-0.0026, -0.0014] | +0.0608 [+0.0544, +0.0669] / [+0.0509, +0.0727] | +0.0083 [+0.0072, +0.0097] / [+0.0065, +0.0102] |
| A:age<=16:fixed | 16 | 2,353,525 | 0.929 | 1.9931 | 2.5252 | -0.0010 [-0.0019, -0.0001] | +0.0619 [+0.0553, +0.0679] / [+0.0521, +0.0734] | +0.0072 [+0.0057, +0.0087] / [+0.0053, +0.0092] |
| A:age<=16:adaptive | 16 | 2,762,885 | 1.486 | 1.9921 | 2.5259 | -0.0019 [-0.0030, -0.0008] | +0.0610 [+0.0545, +0.0670] / [+0.0510, +0.0723] | +0.0079 [+0.0062, +0.0096] / [+0.0057, +0.0101] |
| A:age<=16:xnor | 16 | 2,120,053 | 0.868 | 1.9940 | 2.5253 | -0.0000 [-0.0007, +0.0007] | +0.0628 [+0.0564, +0.0691] / [+0.0528, +0.0749] | +0.0073 [+0.0060, +0.0087] / [+0.0055, +0.0092] |
| B:base-only | 0 | 8,578,560 | 0.198 | 2.3978 | 2.7592 | — | — | — |
| B:exact-4 | 1 | 8,687,872 | 0.401 | 2.1449 | 2.6883 | +0.1495 [+0.1061, +0.1965] | +0.0819 [+0.0721, +0.0920] / [+0.0691, +0.0967] | +0.0062 [+0.0048, +0.0076] / [+0.0046, +0.0077] |
| B:exact-6 | 1 | 8,687,872 | 0.378 | 2.1625 | 2.7592 | +0.1671 [+0.1261, +0.2129] | +0.0995 [+0.0922, +0.1071] / [+0.0886, +0.1105] | +0.0770 [+0.0707, +0.0841] / [+0.0663, +0.0885] |
| B:exact-8 | 1 | 8,687,872 | 0.356 | 2.1649 | 2.7587 | +0.1696 [+0.1303, +0.2144] | +0.1019 [+0.0954, +0.1085] / [+0.0917, +0.1116] | +0.0766 [+0.0702, +0.0835] / [+0.0658, +0.0880] |
| B:exact-12 | 1 | 8,687,872 | 0.369 | 2.2151 | 2.7590 | +0.2204 [+0.1813, +0.2629] | +0.1520 [+0.1424, +0.1614] / [+0.1381, +0.1680] | +0.0768 [+0.0705, +0.0839] / [+0.0662, +0.0883] |
| B:exact-cascade | 4 | 8,786,944 | 0.499 | 2.0631 | 2.6822 | +0.0674 [+0.0202, +0.1203] | — | — |
| B:fixed-spaced | 16 | 9,183,232 | 0.942 | 2.0889 | 2.7088 | +0.0931 [+0.0459, +0.1443] | +0.0258 [+0.0213, +0.0301] / [+0.0186, +0.0324] | +0.0266 [+0.0193, +0.0338] / [+0.0160, +0.0361] |
| B:adaptive-masks | 16 | 9,592,592 | 1.851 | 2.0881 | 2.6685 | +0.0925 [+0.0474, +0.1449] | +0.0250 [+0.0188, +0.0318] / [+0.0166, +0.0346] | -0.0137 [-0.0197, -0.0080] / [-0.0238, -0.0059] |
| B:xnor-hamming | 16 | 8,949,760 | 0.654 | 2.1572 | 2.7362 | +0.1620 [+0.1186, +0.2087] | +0.0941 [+0.0878, +0.1006] / [+0.0853, +0.1039] | +0.0540 [+0.0486, +0.0594] / [+0.0474, +0.0614] |
| B:age<=16:cascade | 4 | 8,786,944 | 0.487 | 2.3940 | 2.7533 | +0.4001 [+0.3629, +0.4392] | +0.3310 [+0.3054, +0.3548] / [+0.2910, +0.3780] | +0.0711 [+0.0645, +0.0783] / [+0.0607, +0.0823] |
| B:age<=16:fixed | 16 | 9,183,232 | 0.928 | 2.3933 | 2.7530 | +0.3993 [+0.3628, +0.4378] | +0.3303 [+0.3047, +0.3540] / [+0.2910, +0.3775] | +0.0708 [+0.0641, +0.0780] / [+0.0605, +0.0824] |
| B:age<=16:adaptive | 16 | 9,592,592 | 1.612 | 2.3934 | 2.7529 | +0.3994 [+0.3630, +0.4376] | +0.3303 [+0.3052, +0.3539] / [+0.2903, +0.3771] | +0.0707 [+0.0640, +0.0780] / [+0.0603, +0.0819] |
| B:age<=16:xnor | 16 | 8,949,760 | 0.547 | 2.3965 | 2.7571 | +0.4026 [+0.3655, +0.4412] | +0.3335 [+0.3079, +0.3570] / [+0.2938, +0.3806] | +0.0749 [+0.0687, +0.0820] / [+0.0644, +0.0862] |

- Better WB comparator: online WB at 1.9940. Frozen WB (trained on the 50 KB prefix) is 3.5217.
- **Code is the one place a fuzzy arm beats exact.** `A:fixed-spaced` vs exact-cascade is **−0.0057 [−0.0089, −0.0029]** overall and **−0.0147 [−0.0204, −0.0096]** on exact6_miss. `A:adaptive` is −0.0180 on exact6_miss.
- Even so, the total gain over online WB is **0.069**, below half of the 0.15 bar, and the 0.03-over-exact bar is missed by 5×. On Base B, adaptive beats cascade on e6-miss (−0.0137) but loses overall (+0.0250).

**Python tuning prefix `[128, 50K)`:**

| arm | probes/B | deployed B | BPB | BPB@e6miss |
|---|---|---|---|---|
| A:frozen-WB | 0 | 708,606 | 2.5648 | 3.1992 |
| A:online-WB | 0 | 1,748,853 | 2.5648 | 3.1992 |
| A:online-WB-heads-cap | 0 | 1,748,853 | 2.5648 | 3.1992 |
| A:exact-4 | 1 | 1,858,165 | 2.5584 | 3.1981 |
| A:exact-6 | 1 | 1,858,165 | 2.5529 | 3.1992 |
| A:exact-8 | 1 | 1,858,165 | 2.5497 | 3.1992 |
| A:exact-12 | 1 | 1,858,165 | 2.5522 | 3.1992 |
| A:exact-cascade | 4 | 1,957,237 | 2.5459 | 3.1984 |
| A:fixed-spaced | 16 | 2,353,525 | 2.5311 | 3.1748 |
| A:adaptive-masks | 16 | 2,762,885 | 2.5306 | 3.1731 |
| A:xnor-hamming | 16 | 2,120,053 | 2.5495 | 3.1949 |
| A:age<=16:cascade | 4 | 1,957,237 | 2.5633 | 3.2005 |
| A:age<=16:fixed | 16 | 2,353,525 | 2.5614 | 3.1960 |
| A:age<=16:adaptive | 16 | 2,762,885 | 2.5615 | 3.1974 |
| A:age<=16:xnor | 16 | 2,120,053 | 2.5651 | 3.1994 |
| B:base-only | 0 | 8,578,560 | 2.8407 | 3.3046 |
| B:exact-4 | 1 | 8,687,872 | 2.6235 | 3.2378 |
| B:exact-6 | 1 | 8,687,872 | 2.6403 | 3.3046 |
| B:exact-8 | 1 | 8,687,872 | 2.6580 | 3.3044 |
| B:exact-12 | 1 | 8,687,872 | 2.7206 | 3.3042 |
| B:exact-cascade | 4 | 8,786,944 | 2.5704 | 3.2353 |
| B:fixed-spaced | 16 | 9,183,232 | 2.5792 | 3.2414 |
| B:adaptive-masks | 16 | 9,592,592 | 2.5748 | 3.2156 |
| B:xnor-hamming | 16 | 8,949,760 | 2.6683 | 3.2903 |
| B:age<=16:cascade | 4 | 8,786,944 | 2.8347 | 3.2966 |
| B:age<=16:fixed | 16 | 9,183,232 | 2.8338 | 3.2946 |
| B:age<=16:adaptive | 16 | 9,592,592 | 2.8358 | 3.2970 |
| B:age<=16:xnor | 16 | 8,949,760 | 2.8395 | 3.3031 |

## 4. Inspectability — top-5 learned masks

The pattern runs from the oldest byte (−12) to the newest (−1); `x` = byte kept. "saved" = cumulative bits saved vs exact-6's proposal over the confirm slice (negative = cost), split by exact-6 hit / miss.

**text8 confirm, A:adaptive-masks** (exact-6 itself selected 326,657 times)

| mask | saved bits | on e6-hit | on e6-miss | selected |
|---|---|---|---|---|
| `........xxxx` exact-4 | +11,559 | −6,185 | +17,744 | 204,515 |
| `.......xxxxx` exact-5 | +5,358 | −1,602 | +6,961 | 16,566 |
| `......xxx.xx` drop −3 | −1,945 | −925 | −1,020 | 6,840 |
| `...xxxx.xxxx` drop −5 | −3,220 | −3,280 | +60 | 44,102 |
| `..xxxx..xxxx` drop −5,−6 | −3,521 | −3,632 | +111 | 5,978 |

**Python, A:adaptive-masks** (exact-6 selected 16,009 times)

| mask | saved bits | on e6-hit | on e6-miss | selected |
|---|---|---|---|---|
| `xxxxxxxxxx.x` drop −2 over 12 | +2,707 | +2,413 | +294 | 385 |
| `xxxxxxxxxxxx` exact-12 | +2,575 | +2,576 | −1 | 13,408 |
| `.x.x.x.x.x.x` every other byte | +2,529 | +1,907 | +622 | 5,758 |
| `xxxx....xxxx` prefix+suffix | +2,478 | +2,399 | +79 | 2,637 |
| `....xxx..xxx` gapped | +2,098 | +1,630 | +468 | 3,064 |

**What each domain learned to forget.**
- **text8 learned to forget *length*, not *positions*.** The only masks with positive savings are shorter contiguous suffixes (exact-4, exact-5), and they help exactly where exact-6 misses. Every gapped mask costs bits on text8. Skipping a byte inside an English word context mostly yields a *different word*, so a gapped key proposes the wrong continuation. The "equivalence relation" English supports at this scale is just "same last 4–5 letters".
- **Python learned the opposite: keep long context but forget individual bytes.** It keeps 12-byte keys that drop byte −2, take every other byte, or take prefix+suffix around a hole. These are exactly the cases where code repeats with a one-character edit (`self.x` / `self.y`, indexes, renamed variables, `==`/`!=`, indentation shifts). It also prefers exact-12 over exact-6 when both hit, since longer matches are more reliable in code.
- On Base B (Python) the learner again prefers exact-4/5. The mask choice is base-dependent: B's weaker short-context model makes short copies more valuable.
- **Age≤16 controls** learned almost nothing (≤ ~1,000 bits saved over 1M bytes). That confirms the WB already owns the ≤ 16-byte window.

## 5. Synthetic noisy key-value positive control

The stream is 40,000 deterministic records (seed 42) of 16 B: a 12-byte random key plus 4 random value bytes, 640 KB in total.
- A record is a fresh store, or a query that re-emits the store record exactly **64 / 512 / 2,048 B** earlier.
- 50% of queries have **1 random key byte flipped**.
- Value bytes are scored separately. The scored region is `[192K, 640K)`, and mixers are tuned on the first 30%.


**Mixer frozen after tuning on first 30% (protocol mode)** — value top-1 % / value BPB

| arm | 64 clean | 64 corrupt | 512 clean | 512 corrupt | 2048 clean | 2048 corrupt |
|---|---|---|---|---|---|---|
| A:frozen-WB | 0.4% / 9.30 | 0.5% / 9.27 | 0.5% / 9.29 | 0.6% / 9.28 | 0.7% / 9.26 | 0.7% / 9.28 |
| A:online-WB | 19.9% / 7.40 | 16.7% / 7.64 | 18.6% / 7.50 | 18.2% / 7.51 | 18.2% / 7.52 | 16.6% / 7.67 |
| A:exact-4 | 20.0% / 4.12 | 24.7% / 4.57 | 18.5% / 4.20 | 25.8% / 4.42 | 18.3% / 4.23 | 24.9% / 4.46 |
| A:exact-6 | 19.9% / 4.26 | 16.5% / 5.44 | 18.3% / 4.34 | 18.7% / 5.22 | 18.0% / 4.37 | 17.0% / 5.31 |
| A:exact-8 | 19.9% / 4.26 | 14.5% / 6.17 | 18.2% / 4.35 | 16.8% / 5.89 | 18.0% / 4.38 | 15.1% / 6.04 |
| A:exact-12 | 35.5% / 3.12 | 14.7% / 7.48 | 33.7% / 3.23 | 16.5% / 7.33 | 33.4% / 3.25 | 14.9% / 7.47 |
| A:exact-cascade | 19.9% / 4.26 | 27.1% / 3.95 | 18.7% / 4.33 | 28.6% / 3.77 | 18.9% / 4.30 | 27.7% / 3.80 |
| A:fixed-spaced | 20.0% / 4.26 | 34.2% / 2.96 | 18.8% / 4.33 | 34.4% / 2.95 | 19.0% / 4.30 | 33.9% / 2.98 |
| A:adaptive-masks | 20.0% / 3.51 | 48.2% / 2.43 | 18.5% / 3.59 | 47.0% / 2.46 | 19.0% / 3.55 | 46.9% / 2.48 |
| A:xnor-hamming | 36.0% / 3.55 | 35.5% / 4.03 | 35.0% / 3.48 | 39.6% / 3.70 | 36.4% / 3.30 | 40.8% / 3.63 |
| B:base-only | 13.9% / 5.97 | 10.4% / 6.45 | 19.6% / 5.73 | 14.7% / 6.19 | 24.3% / 5.50 | 19.9% / 5.93 |
| B:exact-4 | 100.0% / 0.28 | 78.7% / 1.86 | 100.0% / 0.27 | 80.8% / 1.68 | 99.4% / 0.30 | 80.9% / 1.65 |
| B:exact-6 | 100.0% / 0.28 | 64.3% / 2.87 | 100.0% / 0.27 | 67.2% / 2.63 | 99.3% / 0.31 | 68.1% / 2.57 |
| B:exact-8 | 100.0% / 0.28 | 50.1% / 3.83 | 100.0% / 0.27 | 53.5% / 3.57 | 99.2% / 0.32 | 55.9% / 3.46 |
| B:exact-12 | 99.8% / 0.15 | 21.2% / 5.70 | 99.9% / 0.15 | 24.8% / 5.48 | 98.9% / 0.21 | 29.5% / 5.24 |
| B:exact-cascade | 100.0% / 0.28 | 78.7% / 1.86 | 99.9% / 0.28 | 80.8% / 1.68 | 99.9% / 0.27 | 81.5% / 1.61 |
| B:fixed-spaced | 100.0% / 0.28 | 99.8% / 0.33 | 99.9% / 0.28 | 100.0% / 0.31 | 99.9% / 0.26 | 99.9% / 0.29 |
| B:adaptive-masks | 100.0% / 0.28 | 99.7% / 0.30 | 100.0% / 0.27 | 99.9% / 0.28 | 99.9% / 0.26 | 99.8% / 0.27 |
| B:xnor-hamming | 100.0% / 0.24 | 80.5% / 1.71 | 99.9% / 0.23 | 81.9% / 1.58 | 99.8% / 0.22 | 82.9% / 1.52 |

**Mixer online, prequential (score-before-update) over whole stream** — value top-1 % / value BPB

| arm | 64 clean | 64 corrupt | 512 clean | 512 corrupt | 2048 clean | 2048 corrupt |
|---|---|---|---|---|---|---|
| A:frozen-WB | 0.4% / 9.30 | 0.5% / 9.27 | 0.5% / 9.29 | 0.6% / 9.28 | 0.7% / 9.26 | 0.7% / 9.28 |
| A:online-WB | 19.9% / 7.40 | 16.7% / 7.64 | 18.6% / 7.50 | 18.2% / 7.51 | 18.2% / 7.52 | 16.6% / 7.67 |
| A:exact-4 | 98.1% / 0.49 | 78.9% / 2.16 | 97.8% / 0.51 | 81.2% / 1.96 | 97.7% / 0.54 | 80.9% / 1.98 |
| A:exact-6 | 97.9% / 0.51 | 64.7% / 3.41 | 97.6% / 0.53 | 67.9% / 3.12 | 97.2% / 0.57 | 67.0% / 3.22 |
| A:exact-8 | 97.6% / 0.53 | 50.2% / 4.70 | 96.8% / 0.57 | 54.0% / 4.36 | 96.9% / 0.60 | 52.3% / 4.52 |
| A:exact-12 | 97.5% / 0.46 | 21.7% / 7.22 | 97.4% / 0.48 | 23.5% / 7.06 | 96.6% / 0.54 | 21.9% / 7.20 |
| A:exact-cascade | 97.3% / 0.56 | 79.0% / 2.10 | 96.4% / 0.60 | 81.2% / 1.89 | 97.4% / 0.55 | 81.8% / 1.87 |
| A:fixed-spaced | 97.3% / 0.56 | 97.1% / 0.47 | 96.4% / 0.59 | 97.2% / 0.46 | 97.4% / 0.55 | 97.5% / 0.45 |
| A:adaptive-masks | 97.9% / 0.22 | 98.3% / 0.23 | 97.7% / 0.24 | 98.2% / 0.23 | 98.3% / 0.21 | 98.3% / 0.22 |
| A:xnor-hamming | 96.9% / 0.53 | 79.3% / 2.04 | 96.3% / 0.52 | 81.3% / 1.85 | 97.9% / 0.43 | 81.3% / 1.83 |
| B:base-only | 13.9% / 5.97 | 10.4% / 6.45 | 19.6% / 5.73 | 14.7% / 6.19 | 24.3% / 5.50 | 19.9% / 5.93 |
| B:exact-4 | 100.0% / 0.28 | 78.7% / 1.86 | 100.0% / 0.27 | 80.8% / 1.68 | 99.4% / 0.30 | 80.9% / 1.65 |
| B:exact-6 | 100.0% / 0.28 | 64.3% / 2.85 | 100.0% / 0.27 | 67.2% / 2.61 | 99.3% / 0.31 | 68.1% / 2.55 |
| B:exact-8 | 100.0% / 0.28 | 50.2% / 3.81 | 100.0% / 0.27 | 53.5% / 3.55 | 99.2% / 0.31 | 55.9% / 3.43 |
| B:exact-12 | 100.0% / 0.14 | 21.2% / 5.70 | 100.0% / 0.14 | 24.8% / 5.48 | 98.9% / 0.20 | 29.6% / 5.24 |
| B:exact-cascade | 100.0% / 0.28 | 78.7% / 1.85 | 100.0% / 0.27 | 80.8% / 1.67 | 100.0% / 0.26 | 81.5% / 1.60 |
| B:fixed-spaced | 100.0% / 0.28 | 99.8% / 0.33 | 100.0% / 0.27 | 99.9% / 0.31 | 100.0% / 0.26 | 99.9% / 0.29 |
| B:adaptive-masks | 100.0% / 0.28 | 99.8% / 0.29 | 100.0% / 0.27 | 100.0% / 0.28 | 100.0% / 0.26 | 99.9% / 0.26 |
| B:xnor-hamming | 100.0% / 0.23 | 80.7% / 1.69 | 100.0% / 0.22 | 82.3% / 1.54 | 100.0% / 0.20 | 83.2% / 1.48 |

Counts per cell (scored region): 64=6228, 64c=6196, 512=6408, 512c=6092, 2048=6104, 2048c=6224

**Gate (clean ≥ 90% at every lag AND corrupted accuracy > best exact, same base).**
- **Base B, protocol (frozen) mixer:** fixed-spaced **PASS** (99.9% corrupted vs exact-cascade 80.3%), adaptive **PASS** (99.8%), XNOR **PASS, barely** (81.8%).
- **Base A, frozen mixer:** **FAIL** for every arm (clean ≈ 20%). This was diagnosed, and it is not a retrieval bug:
  - On random bytes, order-5 WB with 256 symbols hits its 10 MB cap after an *estimated* ~150 KB (≈ 5–6 new contexts × 13 B per random byte; not separately measured).
  - During the tuning prefix, the uncapped WB already "copied" seen-once contexts at p ≈ 0.5, so the mixer learned light proposal weights (s=5).
  - After the cap the WB stops learning, but the frozen weights are stale. Debug traces showed the proposals were correct (pred = target) at s=5.
- **Base A with an online prequential mixer:** fixed-spaced **PASS** (97.3% corrupted), adaptive **PASS** (98.3%), XNOR **FAIL** (80.6% vs 80.7%).

**Mechanism.** The fuzzy keys do exactly what they should when corruption exists: a 1-byte key flip is nearly free for mask banks. XNOR's recency-weighted signature (weights 4/4/2/2 on the newest bytes) moves too many bits when a recent byte flips, so all four LSH bands miss.

## 6. Timing (single core, batch 1, end-to-end including base; text8 `[96M, 96.2M)`, 200 KB)

| arm | µs/B (Base A) | µs/B (Base B) |
|---|---|---|
| base-only (online WB / B) | 0.480 | 0.198 |
| exact-6 | 0.581 | 0.378 |
| exact-cascade | 0.651 | 0.499 |
| fixed-spaced | 0.919 | 0.942 |
| adaptive-masks | 1.359 | 1.851 |
| xnor-hamming | 0.758 | 0.654 |

The full per-arm list is in the CONFIRM table column µs/B. Adaptive costs 2.1× (A) / 3.7× (B) the cascade's time for −0.005 BPB.

## 7. Part 2 — MDL state-splitting automaton (Astra Idea 2)

**Design.**
- 27-symbol text8. The base is 1 (order-0) + 27 (order-1) + 729 (order-2) states.
- A split node routes on one of **313 one-bit predicates**:
  - `byte[-d]==c` for d = 3..12 (270 predicates);
  - previous word's last letter == c (27);
  - current word length ≥ L (8);
  - previous word length ≥ L (8).
- **Prediction** = Witten–Bell recursion along the path order-0 → order-1 → order-2 → split nodes → leaf.
- **Shadow testing.** Frequently visited leaves (≥ 256 visits) borrow one of 64 shadow slots. Each slot tests 16 candidate predicates, keeping per-candidate child counts and cumulative prequential bit savings.
- **Promotion** happens **only when savings ≥ charge × (bytes of the 2 new children + their entries)**, under the same sparse byte accounting used for the comparator. A slot that does not promote within its window is released, and the leaf tries the next 16 predicates.
- **Recycling.** Every 4,096 visits each split checks its realised savings (child level vs parent level). Splits whose decayed savings are < 0 collapse.
- Train is prequential on `0..10M`; then frozen evaluation on val `[90M,90.1M)` and confirm `[96M,97M)`.
- **Comparator:** WB suffix tree order 3/4/5 on the same 10M, pruned (suffix-closed, by min_count) to **≤ the automaton's deployed bytes**. Order K is picked on val.
- Unit test `mdl_split_promotion`: a target fixed by the symbol 5 back gets promoted as a `byte[-5]` split and lowers code length.

**Results** (confirm, 999,872 B; Δ = MDL − suffix tree; 500B / 4096B block CIs gave the same mean):

| config (charge bits/byte, shadow window) | promoted / recycled / live splits | deployed B | MDL val / confirm | equal-byte tree (val-picked order) val / confirm | Δ confirm [95% CI, 4096B] |
|---|---|---|---|---|---|
| **8, 30K (pre-registered)** | 29 / 0 / 29 | 71,600 | 2.8686 / 2.8153 | o3: 2.8621 / 2.7921 | **+0.0231 [+0.0195, +0.0272]** |
| 8, 5K | 30 / 1 / 29 | 71,095 | 2.8315 / 2.7775 | o3: 2.8634 / 2.7942 | **−0.0167 [−0.0199, −0.0133]** |
| 2, 30K | 92 / 19 / 73 | 81,365 | 2.8596 / 2.8054 | o3: 2.8244 / 2.7452 | +0.0602 [+0.0552, +0.0657] |
| 2, 5K | 138 / 53 / 85 | 83,455 | 2.8297 / 2.7629 | o3: 2.8056 / 2.7289 | +0.0340 [+0.0290, +0.0397] |
| 0.5, 30K | 374 / 110 / 264 | 119,470 | 2.8391 / 2.7833 | o3: 2.6840 / 2.6153 | +0.1680 [+0.1640, +0.1720] |
| 0.5, 5K | 630 / 248 / 382 | 138,800 | 2.8089 / 2.7536 | o3: 2.6368 / 2.5648 | +0.1888 [+0.1850, +0.1923] |

The order-2 skeleton with no splits scores 2.8695 on confirm.

**Reusable states?**
- Predicates are clearly reused across suffixes. In the (8, 5K) run, `curword len>=3` splits **9** different order-2 states, `>=4` splits 5 and `>=5` splits 4: 18 of 29 live splits are word-length predicates.
- In the pre-registered run, `byte[-6]=='_'` (a word boundary 6 back) appears in 3 base states.
- So the MDL criterion does discover the cross-suffix distinction "how far into the word am I", which a suffix tree can only express by enumerating contexts.
- But **no state is shared**: each split owns its own children. The prototype therefore has *reused predicates*, not *reusable recurrent states*. Real state merging was not implemented.

**Verdict: KILL** at the ≥ 0.02 bar.
1. The pre-registered config loses (+0.023).
2. The only winning config (−0.0167) is one of 6 post-hoc variants, below 0.02, and its win does not survive cheaper charges.
3. The decisive issue is growth. MDL-charged promotion is far too conservative to use the 2 MB budget: it reached 71–139 KB. At every larger size the plain pruned suffix tree pulls away fast (0.5 bits/byte: +0.17–0.19). For reference, an 8.4 MB WB order 5 is at 1.87 BPB vs the automaton's 2.78.

## 8. Honest caveats

- **Post-hoc design changes made during smoke testing, before any text8 number was seen:**
  - (a) Direct-mapped candidate tables → 4-way buckets, because the ring-bound test showed age-4096 candidates were being evicted.
  - (b) A 2-bit hit streak instead of a 1-bit last-hit in bucket keys.
  - (c) The "major" proposal-weight options. The ½-weight ceiling capped Base B value bytes at ≈ 2.5 BPB even at 100% top-1.

  All three apply to every arm equally.
- **The MDL sweep is post-hoc.** Only the 8/30K row was pre-registered.
- The synthetic Base-A frozen-mixer failure is a property of WB-under-cap plus frozen weights, not of retrieval. The online-mixer result is reported alongside and labelled.
- Base B's weakness (0.6 BPB behind WB) means "zero-multiply end-to-end" is achievable, but at a large quality cost in this implementation. No tuning of Base B was done.
- The fixed-spaced priority rule (popcount-descending) puts 11-byte gapped masks ahead of exact-8/6/4, which explains part of its text8 deficit vs cascade. Adaptive has no such handicap, and it still loses to cascade by 0.005.
- Probe semantics: a 4-way bucket read counts as one probe, because it yields at most one tag-matched candidate. XNOR's 4-position band buckets count as 4 probes each.

## 9. Recommendation

- **Freeze Bet 2 / Astra Idea 1 for natural text.** The ceiling of key-relaxation on text8 is "use exact-4/5 when exact-6 misses", and the existing cascade already does that. On code, gapped masks are a real but small effect (−0.006 to −0.015 BPB vs exact). If anything is kept, it is a 2–4-mask code-only add-on (`drop −2`, `every-other`, `prefix+suffix`) to an exact cascade, *not* a learned 28-mask bank.
- **Drop XNOR-Hamming retrieval.** It is dominated by exact-cascade in both BPB and speed, and fails to recover corrupted keys.
- **Drop MDL state splitting as an LM path.** If revisited, the only interesting signal is that word-position predicates (`curword len>=L`) get promoted across many suffixes. That argues for a cheap word-position feature added to the existing WB/mixer stack, not a new automaton.

## Repro

```bash
cd rust_bitai && cargo build --release --bin bench_bet2_fuzzy_retrieval
B=./target/release/bench_bet2_fuzzy_retrieval
$B text8  /tmp/text8                 # val / test / confirm tables, CIs, gates, top masks
$B python /tmp/python_200k.txt       # tune [128,50K), confirm [50K,200K)
$B synth                             # frozen + online mixer modes
$B timing /tmp/text8                 # single-arm µs/byte
$B mdl    /tmp/text8                 # MDL automaton vs equal-byte suffix tree
MDL_CHARGE=8 MDL_EXPIRY=5000 $B mdl /tmp/text8   # sensitivity rows
objdump -d --no-show-raw-insn -C $B | awk '/<.*zm_.*>:$/,/^$/' | grep -cE '\s(i?mul|mulx)'   # → 0
```

Raw outputs (`o_*.txt`, `dis.txt`) are in `/tmp/r4b2/final/` on the Mac. They are not checked in.
