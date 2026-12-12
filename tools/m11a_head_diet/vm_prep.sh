#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M11a VM prep, after vm_setup.sh (boat.dev large VM only, never the laptop). Work dir ~/m11a with tools/ =
# {gguf_repack_head.py, bench_m11a_head_diet.py, bitnet_head_diet.patch} and tools/bench_m4_cpu_scale_roofline.c.
# Then: ~/venv/bin/python tools/bench_m11a_head_diet.py run calib select dump ppl kld downstream extra gate bench sweep perf env
#       ~/venv/bin/python tools/bench_m11a_head_diet.py report <results dir>
#       cp -a ~/m11a/logs ~/m11a/bench <results dir>/logs/  # archive raw logs & interleaved gate log before --manifest
set -euxo pipefail
cd ~/BitNet
~/venv/bin/python setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s || true   # codegen + cmake configure (stock)
cmake --build build --config Release -j8
mkdir -p ~/m11a/bin_stock && cp -a build/bin/. ~/m11a/bin_stock/            # stock binaries (run with LD_LIBRARY_PATH)
git -C 3rdparty/llama.cpp apply ~/m11a/tools/bitnet_head_diet.patch          # env-gated shortlist lm_head
cmake --build build --config Release -j8 --target llama-bench llama-perplexity llama-cli llama-completion
cd ~/m11a && mkdir -p models logs
M=~/BitNet/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf; P=~/venv/bin/python
$P tools/gguf_repack_head.py repack $M models/head_q8_0.gguf --type q8_0 --report repack_q8_0.json
$P tools/gguf_repack_head.py repack $M models/head_q4_0.gguf --type q4_0 --report repack_q4_0.json
$P tools/gguf_repack_head.py sketch $M models --ranks 128,256,512                 # plain (uncentered) SVD sidecars
gcc -O3 -march=native -fopenmp -std=gnu11 tools/bench_m4_cpu_scale_roofline.c -o roof512 -lm
: > stream.jsonl
for t in 1 4 8; do for rep in 1 2 3; do
  OMP_NUM_THREADS=$t OMP_PROC_BIND=close taskset -c 0-$((t-1)) ./roof512 bw >> stream.jsonl
done; done
