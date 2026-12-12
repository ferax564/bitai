#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Milestone 5A Part 2 (run on the boat.dev 4-vCPU VM with NOTHING else running; never on the laptop):
#   1. CPU info + our M4 roofline (roof512: STREAM bw, XRAC-v2 1.5B dense/sparse, Q4_0 1.5B) at 1T / 4T
#   2. sparse ffn_down microkernel vs bitnet.cpp's dense I2_S GEMV (real weights, real activations) at 1T / 4T
#   3. real bitnet.cpp llama-bench: BitNet-b1.58-2B-4T I2_S, pp128 + tg64 at depth 128/1024/2048/4096, 1T / 4T,
#      wrapped in /usr/bin/time -v for peak RSS
# Prereqs (see docs/plans/m5a-xrac-i8-rtl-and-bitnet-report.md §Reproduce): ~/BitNet built (I2_S, clang 18),
# models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf, tools/m5a_bitnet_sparsity_probe.cpp results in $W
set -euo pipefail
W=${W:-$HOME/m5a/bitnet}
BN=${BN:-$HOME/BitNet}
T=${TOOLS:-$HOME/BitAi/tools}
M=$BN/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf
cd "$W"
lscpu > cpu.txt; nproc >> cpu.txt; free -g >> cpu.txt

# ---- 1. roofline (M4 tool, unchanged)
gcc -O3 -march=native -fopenmp -std=gnu11 $T/bench_m4_cpu_scale_roofline.c -o roof512 -lm
: > roof.jsonl
./roof512 selftest >> roof.jsonl
for th in 1 4; do
  OMP_NUM_THREADS=$th ./roof512 bw >> roof.jsonl
  OMP_NUM_THREADS=$th ./roof512 xrac 0 0.20 dense 32 >> roof.jsonl
  OMP_NUM_THREADS=$th ./roof512 xrac 0 0.20 sparse 32 >> roof.jsonl
  OMP_NUM_THREADS=$th ./roof512 xrac 7 0.20 sparse 32 >> roof.jsonl
  OMP_NUM_THREADS=$th ./roof512 q4 1024 16 >> roof.jsonl
done

# ---- 2. ffn_down microkernel (dense = bitnet.cpp's ggml_gemv_i2_i8_s from its own libggml-cpu.so)
clang -O3 -march=native -std=gnu11 -pthread $T/bench_m5a_bitnet_sparsity.c -o bench_sparse -ldl
clang -O3 -march=native -std=gnu11 -pthread -DGPR_MASK $T/bench_m5a_bitnet_sparsity.c -o bench_sparse_gpr -ldl
: > kernel.jsonl
for th in 1 4; do
  ./bench_sparse --w ffn_down_i2s.bin --a acts_text8.bin --tokens 64 --threads $th --reps 3 --lib $BN/build/bin/libggml-cpu.so >> kernel.jsonl
done
./bench_sparse_gpr --w ffn_down_i2s.bin --a acts_text8.bin --tokens 64 --threads 1 --reps 3 --lib $BN/build/bin/libggml-cpu.so > kernel_gprmask.jsonl
# final reported variant: no k-registers (MULW), prefetch distance 24, 2 x 10 reps per thread count
clang -O3 -march=native -std=gnu11 -pthread -DMULW -DPFD=24 $T/bench_m5a_bitnet_sparsity.c -o bm_24 -ldl
: > kernel_final.jsonl
for r in 1 2; do for th in 1 4; do
  ./bm_24 --w ffn_down_i2s.bin --a acts_text8.bin --tokens 64 --threads $th --reps 10 --lib $BN/build/bin/libggml-cpu.so >> kernel_final.jsonl
done; done

# ---- 3. real bitnet.cpp end-to-end
for th in 4 1; do
  /usr/bin/time -v $BN/build/bin/llama-bench -m $M -t $th -p 128 -n 64 -d 128,1024,2048,4096 -r 2 -o jsonl \
    > llama_bench_t$th.jsonl 2> llama_bench_t$th.time
done
cat llama_bench_t1.jsonl llama_bench_t4.jsonl > llama_bench.jsonl
python3 $T/bench_m5a_bitnet_sparsity.py --amdahl kernel_final.jsonl llama_bench.jsonl > amdahl_final.json
echo M5A_PART2_DONE
