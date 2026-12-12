#!/bin/bash
set -x
cd ~/t2a; . venv/bin/activate
rsync -a --exclude build llama.cpp/ llama.cpp-skip/
python skip_patch.py llama.cpp-skip/ggml/src/ggml-cpu/ggml-cpu.c
(cd llama.cpp-skip && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DCMAKE_C_FLAGS="-O3 -march=native" -DCMAKE_CXX_FLAGS="-O3 -march=native" >/dev/null && cmake --build build -j8 --target llama-bench 2>&1 | tail -1)
(cd llama.cpp && cmake --build build -j8 --target llama-completion llama-tokenize 2>&1 | tail -1)
mkdir -p gguf; Q=ckpt/Qwen__Qwen3.5-2B-Base
pip install -q -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt --extra-index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -1
python llama.cpp/convert_hf_to_gguf.py $Q --outtype f32 --outfile gguf/qwen35-2b-f32.gguf 2>&1 | tail -2
python llama.cpp/convert_hf_to_gguf.py $Q --outtype bf16 --outfile gguf/qwen35-2b-bf16.gguf 2>&1 | tail -2
llama.cpp/build/bin/llama-quantize gguf/qwen35-2b-bf16.gguf gguf/qwen35-2b-q8_0.gguf Q8_0 2>&1 | tail -2
llama.cpp/build/bin/llama-quantize gguf/qwen35-2b-bf16.gguf gguf/qwen35-2b-q4_k_m.gguf Q4_K_M 2>&1 | tail -2
ls -la gguf
echo STAGE_LLAMA_DONE
