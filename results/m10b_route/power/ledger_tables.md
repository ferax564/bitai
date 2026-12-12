## Head-step energy (25 MHz, post-route SPEF + SAIF: full-window DN, sampled 32x8-step GDN x full RTL cycles; characterized latch-array state memory)

| design | P | head-steps | cycles/head-step | tile (extracted) nJ | state memory R/W (characterized) nJ | active head 32 KiB leakage nJ | **total nJ/head-step** |
|---|---|---|---|---|---|---|---|
| dn_head_tile_v2 | P64 | 8192 | 620.8 | 1073.997 | 114.275 | 0.12802 | **1188.400** |
| dn_head_tile_v2 | P128 | 12288 | 638.1 | 1105.080 | 116.177 | 0.13158 | **1221.388** |
| gdn_head_tile_v2 | P64 | 8192 | 6259.0 | 25961.805 | 1271.103 | 1.29067 | **27234.199** |
| gdn_head_tile_v2 | P128 | 12288 | 6253.7 | 25976.163 | 1269.454 | 1.28957 | **27246.907** |
| gdn_head_tile_v2_m8 | P64 | 8192 | 14466.0 | 55104.789 | 1271.103 | 2.98303 | **56378.875** |
| gdn_head_tile_v2_m8 | P128 | 12288 | 14455.3 | 55062.513 | 1269.454 | 2.98083 | **56334.948** |

R3 head-step ratio GDN-40 / DN: P64 22.92x, P128 22.31x (GDN-8 / DN: P64 47.44x, P128 46.12x) -> **PASS** (gate >= 2.5x)

## Whole-model batch-1 MQAR energy per token (25 MHz, 1x memory, CG_RET primary policy)

| arch | P | t_active ms | E_active uJ | E/token @5 ms | @10 ms | @20 ms | E/sequence @10 ms (uJ) | E/correct query @10 ms (uJ) |
|---|---|---|---|---|---|---|---|---|
| C128 | P64 | 1.734 | 53.973 | 54.448 | 55.176 | 56.632 | 14125.1 | 220.771 |
| C128 | P128 | 1.740 | 54.237 | 54.712 | 55.440 | 56.896 | 21289.0 | 174.321 |
| H128 | P64 | 3.539 | 303.617 | 304.268 | 306.494 | 310.946 | 78462.4 | 1226.343 |
| H128 | P128 | 3.537 | 303.718 | 304.369 | 306.595 | 311.048 | 117732.6 | 967.280 |
| H128_m8 | P64 | 6.165 | 537.928 | 537.928 (MISSED) | 539.635 | 544.086 | 138146.5 | 2159.187 |
| H128_m8 | P128 | 6.162 | 537.575 | 537.575 (MISSED) | 539.284 | 543.735 | 207084.9 | 1701.389 |

## R4 whole-model ratio H128 / C128 (E/token), deadline x policy x sensitivity (None = a deadline was missed)

| P | variant | 5 ms CG/AON/PG | 10 ms CG/AON/PG | 20 ms CG/AON/PG |
|---|---|---|---|---|
| P64 | mem0.5 | 5.61x/2.09x/5.61x | 5.59x/1.97x/5.59x | 5.56x/1.91x/5.56x |
| P64 | mem1.0 | 5.59x/2.11x/5.59x | 5.55x/1.98x/5.56x | 5.49x/1.91x/5.49x |
| P64 | mem2.0 | 5.55x/2.15x/5.55x | 5.49x/2.01x/5.49x | 5.38x/1.93x/5.38x |
| P64 | macro | 4.49x/2.20x/4.49x | 4.05x/2.10x/4.06x | 3.68x/2.05x/3.68x |
| P64 | matchedC | 4.83x/1.85x/4.83x | 4.78x/1.76x/4.78x | 4.68x/1.71x/4.69x |
| P64 | matchedH | 3.18x/1.68x/3.18x | 3.13x/1.62x/3.13x | 3.04x/1.59x/3.04x |
| P64 | logicCG | 10.24x/2.18x/10.24x | 10.04x/2.01x/10.04x | 9.67x/1.93x/9.68x |
| P64 | bpp1.6 | 5.63x/2.11x/5.63x | 5.61x/1.98x/5.61x | 5.56x/1.91x/5.56x |
| P128 | mem0.5 | 5.58x/2.09x/5.59x | 5.57x/1.97x/5.57x | 5.53x/1.91x/5.53x |
| P128 | mem1.0 | 5.56x/2.11x/5.56x | 5.53x/1.98x/5.53x | 5.47x/1.91x/5.47x |
| P128 | mem2.0 | 5.52x/2.15x/5.52x | 5.47x/2.01x/5.47x | 5.36x/1.93x/5.36x |
| P128 | macro | 4.47x/2.20x/4.47x | 4.05x/2.10x/4.05x | 3.67x/2.05x/3.67x |
| P128 | matchedC | 4.81x/1.85x/4.81x | 4.76x/1.76x/4.76x | 4.66x/1.71x/4.67x |
| P128 | matchedH | 3.17x/1.68x/3.17x | 3.12x/1.62x/3.13x | 3.03x/1.59x/3.04x |
| P128 | logicCG | 10.14x/2.18x/10.14x | 9.94x/2.01x/9.94x | 9.58x/1.93x/9.59x |
| P128 | bpp1.6 | 5.61x/2.11x/5.61x | 5.58x/1.98x/5.58x | 5.54x/1.92x/5.54x |

R4 robust minimum (10 ms, CG_RET, memory 0.5x/1x/2x + macro, both P): 4.05x -> **HEADLINE PASS**

## Term-by-term ledger, P=64, 10 ms, CG_RET, 1x memory (uJ/token)

| term | tag | C128 | H128 | H128 8-mul |
|---|---|---|---|---|
| state_engine_dynamic | extracted | 8.5919 | 207.6928 | 440.8350 |
| state_memory_RW | characterized | 0.9142 | 10.1688 | 10.1688 |
| context_switch_8_heads | modeled | 0.0068 | 0.2488 | 0.2488 |
| body_qkv_ab_g_o_ffn_head_matmul | modeled | 41.1932 | 74.5290 | 74.5290 |
| body_conv4 | modeled | 0.2084 | 0.3770 | 0.3770 |
| body_norms_n1_n2_nf | modeled | 0.0781 | 0.1414 | 0.1414 |
| body_output_gating | modeled | 0.0347 | 0.0628 | 0.0628 |
| body_ffn_relu | modeled | 0.0347 | 0.0628 | 0.0628 |
| body_argmax_257 | modeled | 0.0044 | 0.0079 | 0.0079 |
| body_l2norm_q_k | modeled | 0.0000 | 0.1414 | 0.1414 |
| body_mixer_rmsnorm | modeled | 0.0000 | 0.0628 | 0.0628 |
| body_gate_nonlin_exp_softplus | modeled | 0.0000 | 0.0157 | 0.0157 |
| weight_fetch | modeled | 1.7583 | 6.7891 | 6.7891 |
| activation_buffers | modeled | 0.7913 | 1.7410 | 1.7410 |
| active_window_leakage | extracted+characterized+modeled | 0.2525 | 1.5756 | 2.7443 |
| body_topk_q_k_K8 | modeled | 0.1042 | 0 | 0 |
| idle to 10 ms (CG_RET) | mixed | 1.2035 | 2.8767 | 1.7070 |
| idle to 10 ms (ALWAYS_ON) | mixed | 510.3141 | 814.5507 | 614.3615 |
| idle to 10 ms (PG_RET) | mixed | 1.1902 | 2.8380 | 1.6845 |
