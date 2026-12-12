## Head-step energy (25 MHz, post-route SPEF + SAIF; tile power basis per design below; characterized latch-array state memory + upstream ICG)

Power basis: dn P64: full-window SPEF+SAIF; dn P128: full-window SPEF+SAIF; gdn40 P64: phase-weighted anchors [0, 19] x full RTL phase cycles; gdn40 P128: phase-weighted anchors [9, 28] x full RTL phase cycles; gdn8 P64: 32x8-step prefix SPEF+SAIF x full RTL cycles; gdn8 P128: 32x8-step prefix SPEF+SAIF x full RTL cycles

| design | P | head-steps | cycles/head-step | tile (extracted) nJ | state memory R/W (characterized) nJ | active head 32 KiB leakage nJ | upstream ICG nJ | **total nJ/head-step** |
|---|---|---|---|---|---|---|---|---|
| dn_head_tile_v2 | P64 | 8192 | 620.8 | 1070.842 | 112.713 | 0.12536 | 4.4572 | **1188.138** |
| dn_head_tile_v2 | P128 | 12288 | 638.1 | 1101.696 | 114.609 | 0.12885 | 4.5811 | **1221.015** |
| gdn_head_tile_v2 | P64 | 8192 | 6259.0 | 26731.831 | 1251.860 | 1.26388 | 44.9368 | **28029.891** |
| gdn_head_tile_v2 | P128 | 12288 | 6253.7 | 26793.919 | 1250.236 | 1.26281 | 44.8984 | **28090.317** |
| gdn_head_tile_v2_m8 | P64 | 8192 | 14466.0 | 55028.760 | 1251.860 | 2.92112 | 103.8590 | **56387.400** |
| gdn_head_tile_v2_m8 | P128 | 12288 | 14455.3 | 54991.349 | 1250.236 | 2.91897 | 103.7824 | **56348.286** |

R3 head-step ratio GDN-40 / DN: P64 23.59x, P128 23.01x (GDN-8 / DN: P64 47.46x, P128 46.15x) -> **PASS** (gate >= 2.5x)

- R3 variant v1 method (GDN 32x8 prefix SAIF): P64 23.18x, P128 22.56x
- R3 variant ideal bank clock gating on BOTH engines: P64 24.69x, P128 24.17x
- R3 variant asymmetric: GDN-40 gated, DN ungated: P64 10.26x, P128 10.04x

## Whole-model batch-1 MQAR energy per token (25 MHz, 1x memory, CG_RET primary policy)

| arch | P | t_active ms | E_active uJ | E/token @5 ms | @10 ms | @20 ms | E/sequence @10 ms (uJ) | E/correct query @10 ms (uJ) |
|---|---|---|---|---|---|---|---|---|
| C128 | P64 | 1.734 | 54.029 | 54.495 | 55.208 | 56.634 | 14133.2 | 220.897 |
| C128 | P128 | 1.740 | 54.293 | 54.758 | 55.471 | 56.897 | 21300.8 | 174.418 |
| H128 | P64 | 3.539 | 310.213 | 310.850 | 313.030 | 317.392 | 80135.8 | 1252.498 |
| H128 | P128 | 3.537 | 310.695 | 311.333 | 313.514 | 317.875 | 120389.3 | 989.107 |
| H128_m8 | P64 | 6.165 | 538.203 | 538.203 (MISSED) | 539.875 | 544.235 | 138207.9 | 2160.147 |
| H128_m8 | P128 | 6.162 | 537.888 | 537.888 (MISSED) | 539.562 | 543.922 | 207191.7 | 1702.267 |

## R4 whole-model ratio H128 / C128 (E/token), deadline x policy x sensitivity (None = a deadline was missed)

| P | variant | 5 ms CG/AON/PG | 10 ms CG/AON/PG | 20 ms CG/AON/PG |
|---|---|---|---|---|
| P64 | mem0.5 | 5.73x/2.11x/5.73x | 5.71x/1.98x/5.71x | 5.68x/1.91x/5.68x |
| P64 | mem1.0 | 5.70x/2.13x/5.70x | 5.67x/1.99x/5.67x | 5.60x/1.91x/5.61x |
| P64 | mem2.0 | 5.65x/2.17x/5.66x | 5.59x/2.01x/5.59x | 5.48x/1.93x/5.48x |
| P64 | macro | 4.56x/2.22x/4.56x | 4.10x/2.11x/4.10x | 3.71x/2.05x/3.71x |
| P64 | matchedC | 4.95x/1.87x/4.95x | 4.89x/1.77x/4.90x | 4.80x/1.71x/4.80x |
| P64 | matchedH | 3.24x/1.69x/3.24x | 3.19x/1.63x/3.19x | 3.10x/1.59x/3.10x |
| P64 | logicCG | 10.48x/2.20x/10.48x | 10.27x/2.02x/10.28x | 9.90x/1.93x/9.91x |
| P64 | bpp1.6 | 5.75x/2.13x/5.75x | 5.73x/1.99x/5.73x | 5.68x/1.92x/5.68x |
| P64 | prefix | 5.63x/2.12x/5.63x | 5.60x/1.98x/5.60x | 5.53x/1.91x/5.54x |
| P64 | cg_both | 3.76x/1.73x/3.76x | 3.75x/1.78x/3.75x | 3.73x/1.81x/3.73x |
| P64 | cg_gdn | 3.38x/1.70x/3.38x | 3.37x/1.76x/3.37x | 3.37x/1.80x/3.37x |
| P128 | mem0.5 | 5.71x/2.11x/5.71x | 5.70x/1.98x/5.70x | 5.66x/1.91x/5.66x |
| P128 | mem1.0 | 5.69x/2.13x/5.69x | 5.65x/1.99x/5.65x | 5.59x/1.92x/5.59x |
| P128 | mem2.0 | 5.64x/2.17x/5.64x | 5.58x/2.01x/5.58x | 5.46x/1.93x/5.46x |
| P128 | macro | 4.55x/2.22x/4.55x | 4.10x/2.11x/4.10x | 3.71x/2.05x/3.71x |
| P128 | matchedC | 4.93x/1.87x/4.93x | 4.88x/1.77x/4.88x | 4.78x/1.71x/4.78x |
| P128 | matchedH | 3.24x/1.69x/3.24x | 3.19x/1.63x/3.19x | 3.10x/1.59x/3.10x |
| P128 | logicCG | 10.39x/2.20x/10.39x | 10.19x/2.02x/10.19x | 9.83x/1.93x/9.83x |
| P128 | bpp1.6 | 5.73x/2.13x/5.73x | 5.71x/1.99x/5.71x | 5.66x/1.92x/5.66x |
| P128 | prefix | 5.61x/2.12x/5.61x | 5.57x/1.98x/5.57x | 5.51x/1.91x/5.51x |
| P128 | cg_both | 3.77x/1.73x/3.77x | 3.76x/1.78x/3.76x | 3.74x/1.81x/3.74x |
| P128 | cg_gdn | 3.37x/1.70x/3.37x | 3.37x/1.77x/3.37x | 3.36x/1.80x/3.36x |

R4 robust minimum (10 ms, CG_RET, memory 0.5x/1x/2x + macro, both P): 4.10x -> **HEADLINE PASS**

## Term-by-term ledger, P=64, 10 ms, CG_RET, 1x memory (uJ/token)

| term | tag | C128 | H128 | H128 8-mul |
|---|---|---|---|---|
| state_engine_dynamic | extracted | 8.5667 | 213.8530 | 440.2268 |
| state_memory_RW | characterized | 0.9017 | 10.0149 | 10.0149 |
| state_memory_upstream_icg | characterized+modeled | 0.0357 | 0.3595 | 0.8309 |
| context_switch_8_heads | modeled | 0.0067 | 0.2451 | 0.2451 |
| body_qkv_ab_g_o_ffn_head_matmul | modeled | 41.1932 | 74.5290 | 74.5290 |
| body_conv4 | modeled | 0.2084 | 0.3770 | 0.3770 |
| body_norms_n1_n2_nf | modeled | 0.0781 | 0.1414 | 0.1414 |
| body_output_gating | modeled | 0.0347 | 0.0628 | 0.0628 |
| body_ffn_relu | modeled | 0.0347 | 0.0628 | 0.0628 |
| body_argmax_257 | modeled | 0.0044 | 0.0079 | 0.0079 |
| body_l2norm_q_k | modeled | 0.0000 | 0.1414 | 0.1414 |
| body_mixer_rmsnorm | modeled | 0.0000 | 0.0628 | 0.0628 |
| body_gate_nonlin_exp_softplus | modeled | 0.0000 | 0.0157 | 0.0157 |
| weight_fetch | modeled | 1.8340 | 7.0814 | 7.0814 |
| activation_buffers | modeled | 0.7794 | 1.7146 | 1.7146 |
| active_window_leakage | extracted+characterized+modeled | 0.2473 | 1.5434 | 2.6882 |
| body_topk_q_k_K8 | modeled | 0.1042 | 0 | 0 |
| idle to 10 ms (CG_RET) | mixed | 1.1788 | 2.8179 | 1.6721 |
| idle to 10 ms (ALWAYS_ON) | mixed | 510.8697 | 813.1994 | 617.3945 |
| idle to 10 ms (PG_RET) | mixed | 1.1655 | 2.7791 | 1.6495 |
