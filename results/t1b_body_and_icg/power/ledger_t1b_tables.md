## Head-step energy, gated (T1-B) vs ungated (v2), 25 MHz

| src | design | P | head-steps | cycles/head-step | tile nJ | state mem R/W nJ | active-head leak nJ | upstream ICG nJ | **total nJ/head-step** | tile power basis |
|---|---|---|---|---|---|---|---|---|---|---|
| t1b | dn_head_tile_cg | P64 | 8192 | 620.8 | 668.9635 | 112.7134 | 0.12536 | 4.4572 | **786.2595** | dn_head_tile_cg full-window SPEF+SAIF |
| t1b | dn_head_tile_cg | P128 | 12288 | 638.1 | 688.3759 | 114.6092 | 0.12885 | 4.5811 | **807.6951** | dn_head_tile_cg full-window SPEF+SAIF |
| t1b | gdn_head_tile_cg | P64 | 8192 | 6259.0 | 22115.7996 | 1251.8598 | 1.26388 | 44.9368 | **23413.8601** | gdn_head_tile_cg phase-weighted partial-trace (clear+t0+s1 simulated; steady = s1, the first third of the trace's steady state; drain not simulated, charged at steady W) anchor(s) j=[0] x full RTL phase cycles |
| t1b | gdn_head_tile_cg | P128 | 12288 | 6253.7 | 22187.7999 | 1250.2362 | 1.26281 | 44.8984 | **23484.1973** | gdn_head_tile_cg phase-weighted partial-trace (clear+t0+s1 simulated; steady = s1, the first third of the trace's steady state; drain not simulated, charged at steady W) anchor(s) j=[9] x full RTL phase cycles |
| v2 | dn_head_tile_v2 | P64 | 8192 | 620.8 | 1070.8417 | 112.7134 | 0.12536 | 4.4572 | **1188.1377** | dn_head_tile_v2 full-window SPEF+SAIF |
| v2 | dn_head_tile_v2 | P128 | 12288 | 638.1 | 1101.6958 | 114.6092 | 0.12885 | 4.5811 | **1221.0149** | dn_head_tile_v2 full-window SPEF+SAIF |
| v2 | gdn_head_tile_v2 | P64 | 8192 | 6259.0 | 26731.8308 | 1251.8598 | 1.26388 | 44.9368 | **28029.8913** | gdn_head_tile_v2 phase-weighted full-trace anchor(s) j=[0, 19] x full RTL phase cycles |
| v2 | gdn_head_tile_v2 | P128 | 12288 | 6253.7 | 26793.9192 | 1250.2362 | 1.26281 | 44.8984 | **28090.3166** | gdn_head_tile_v2 phase-weighted full-trace anchor(s) j=[9, 28] x full RTL phase cycles |

B3 gated head-step ratio gdn40_cg / dn_cg: P64 29.78x, P128 29.08x -> **PASS** (target >= 5.0x). v2 ungated (recomputed): P64 23.59x, P128 23.01x; v2 ideal-CG bound: P64 24.69x, P128 24.17x

Head-step energy saved by real RTL ICG vs v2 ungated: C128 P64 33.8%; C128 P128 33.9%; H128 P64 16.5%; H128 P128 16.4%

## Whole-model batch-1 MQAR energy per token (25 MHz, 1x memory, gated heads + post-route bodies)

| arch | P | t_active ms (state + body) | E_active uJ | extracted uJ | characterized uJ | modeled uJ | E/token @5 ms CG_RET | @10 ms | @20 ms | E/correct query @10 ms uJ |
|---|---|---|---|---|---|---|---|---|---|---|
| C128 | P64 | 1.760 (0.199 + 1.561) | 98.551 | 94.529 | 0.937 | 3.085 | 99.013 | 99.725 | 101.149 | 399.019 |
| C128 | P128 | 1.765 (0.204 + 1.561) | 98.703 | 94.665 | 0.954 | 3.085 | 99.164 | 99.876 | 101.300 | 314.042 |
| H128 | P64 | 3.565 (2.003 + 1.562) | 350.057 | 329.770 | 10.374 | 9.913 | 350.680 | 352.849 | 357.188 | 1411.821 |
| H128 | P128 | 3.563 (2.001 + 1.562) | 350.516 | 330.242 | 10.361 | 9.913 | 351.139 | 353.309 | 357.647 | 1114.655 |

## Ratio H128 / C128 (E/token): deadline x policy x variant (miss = a deadline was missed)

| P | variant | 5 ms CG/AON/PG | 10 ms CG/AON/PG | 20 ms CG/AON/PG |
|---|---|---|---|---|
| P64 | mem1.0 | 3.54x/2.08x/3.54x | 3.54x/1.94x/3.54x | 3.53x/1.87x/3.53x |
| P64 | mem0.5 | 3.51x/2.06x/3.51x | 3.51x/1.93x/3.51x | 3.50x/1.86x/3.50x |
| P64 | mem2.0 | 3.60x/2.11x/3.60x | 3.59x/1.96x/3.59x | 3.58x/1.88x/3.58x |
| P64 | macro | 3.37x/2.15x/3.37x | 3.29x/2.04x/3.29x | 3.22x/1.98x/3.22x |
| P64 | matched_int8 | 2.07x/1.41x/2.07x | 2.06x/1.34x/2.06x | 2.03x/1.30x/2.03x |
| P64 | matched_xrac | 2.83x/1.61x/2.83x | 2.82x/1.49x/2.82x | 2.79x/1.43x/2.79x |
| P64 | ungated_v2_heads | 3.79x/1.93x/3.79x | 3.79x/1.83x/3.79x | 3.78x/1.78x/3.78x |
| P64 | ungated_v2_heads_matched_int8 | 2.25x/1.40x/2.25x | 2.23x/1.35x/2.23x | 2.20x/1.32x/2.20x |
| P128 | mem1.0 | 3.54x/2.08x/3.54x | 3.54x/1.94x/3.54x | 3.53x/1.87x/3.53x |
| P128 | mem0.5 | 3.51x/2.06x/3.51x | 3.51x/1.93x/3.51x | 3.50x/1.86x/3.50x |
| P128 | mem2.0 | 3.60x/2.11x/3.60x | 3.59x/1.96x/3.59x | 3.58x/1.88x/3.58x |
| P128 | macro | 3.37x/2.15x/3.37x | 3.29x/2.04x/3.29x | 3.22x/1.98x/3.22x |
| P128 | matched_int8 | 2.07x/1.41x/2.07x | 2.06x/1.34x/2.06x | 2.03x/1.30x/2.03x |
| P128 | matched_xrac | 2.83x/1.61x/2.83x | 2.82x/1.49x/2.82x | 2.79x/1.43x/2.79x |
| P128 | ungated_v2_heads | 3.79x/1.93x/3.79x | 3.78x/1.83x/3.78x | 3.77x/1.78x/3.77x |
| P128 | ungated_v2_heads_matched_int8 | 2.25x/1.40x/2.25x | 2.23x/1.35x/2.23x | 2.20x/1.32x/2.20x |

- **B2** (native, 10 ms CG_RET, min over P): 3.54x -> **PASS** (target 3.0x, floor 2.0x); robust min over memory 0.5x/1x/2x + macro: 3.29x
- **B2-matched** (min over P; int8_tile body 2.06x, xrac_tile_i8 body 2.82x): 2.06x -> **BELOW TARGET, ABOVE FLOOR (2.0x)** (target 2.5x, floor 2.0x)
- **B3** (gated head-step, min over P): 29.08x -> **PASS** (target 5.0x)
- ALWAYS_ON 10 ms (min over P): gated heads 1.94x vs v2 ungated heads 1.83x -> gated does NOT rescue ALWAYS_ON above 2.0x

## Term-by-term ledger, P64, 10 ms, 1x memory (uJ/token)

| term | tag | C128 | H128 |
|---|---|---|---|
| state_engine_dynamic | extracted | 5.3516 | 176.9241 |
| state_memory_RW | characterized | 0.9017 | 10.0149 |
| state_memory_upstream_icg | characterized+modeled | 0.0357 | 0.3595 |
| body_matmul | extracted | 88.9271 | 151.2995 |
| glue_conv4 | modeled | 0.2084 | 0.3770 |
| glue_norms_n1_n2_nf | modeled | 0.0781 | 0.1414 |
| glue_output_gating | modeled | 0.0347 | 0.0628 |
| glue_ffn_relu | modeled | 0.0347 | 0.0628 |
| glue_argmax_257 | modeled | 0.0044 | 0.0079 |
| glue_l2norm_q_k | modeled | 0.0000 | 0.1414 |
| glue_mixer_rmsnorm | modeled | 0.0000 | 0.0628 |
| glue_gate_nonlin_exp_softplus | modeled | 0.0000 | 0.0157 |
| context_switch_8_heads | modeled | 0.0067 | 0.2451 |
| weight_fetch | modeled | 1.8340 | 7.0814 |
| activation_buffers | modeled | 0.7794 | 1.7146 |
| active_window_leakage | extracted+characterized | 0.2506 | 1.5466 |
| glue_topk_q_k_K8 | modeled | 0.1042 | 0.0000 |
| idle to 10 ms (CG_RET) | mixed | 1.1736 | 2.7920 |
| idle to 10 ms (ALWAYS_ON) | mixed | 640.4820 | 1082.1619 |
| idle to 10 ms (PG_RET) | mixed | 1.1619 | 2.7680 |
