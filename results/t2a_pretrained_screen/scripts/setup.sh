#!/bin/bash
set -x
sudo swapoff -a; sudo sysctl -w kernel.perf_event_paranoid=-1
mkdir -p ~/t2a && cd ~/t2a
python3 -m venv venv && . venv/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q "transformers>=5" safetensors huggingface_hub datasets numpy sentencepiece einops psutil gguf hf_transfer 2>&1 | tail -3
pip install -q flash-linear-attention 2>&1 | tail -3
git clone -q https://github.com/ggml-org/llama.cpp
cd llama.cpp && git log -1 --format='%H %cd' && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DCMAKE_C_FLAGS="-O3 -march=native" -DCMAKE_CXX_FLAGS="-O3 -march=native" >/dev/null && cmake --build build -j8 --target llama-bench llama-perplexity llama-cli llama-quantize llama-batched-bench test-backend-ops 2>&1 | tail -3
cd ~/t2a; export HF_HUB_ENABLE_HF_TRANSFER=1
for r in Qwen/Qwen3.5-2B-Base m-a-p/1.3B-100B-GatedDeltaNet-pure fla-hub/delta_net-1.3B-100B; do
  python - "$r" <<'PY'
import sys, json
from huggingface_hub import snapshot_download, HfApi
r=sys.argv[1]
try:
    info=HfApi().model_info(r, files_metadata=True)
    p=snapshot_download(r, revision=info.sha, local_dir="ckpt/"+r.replace("/","__"), allow_patterns=["*.json","*.safetensors","*.model","*.txt","*.py","*.jinja","*.tiktoken","merges.txt","vocab*"])
    print("OK", r, info.sha, sum((s.size or 0) for s in info.siblings)/1e9, "GB")
except Exception as e:
    print("FAIL", r, repr(e)[:400])
PY
done
echo SETUP_DONE
