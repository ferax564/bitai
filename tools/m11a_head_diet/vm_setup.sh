#!/usr/bin/env bash
# M11a VM setup (boat.dev large, Ubuntu 24.04 x86_64). Never run on the laptop.
# Clones microsoft/BitNet at the M5A commit, fetches the official 2B4T I2_S GGUF + eval data, python venv.
set -euxo pipefail
cd ~
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip unzip wget gcc libomp-dev
[ -d BitNet ] || git clone --recursive https://github.com/microsoft/BitNet.git
cd BitNet && git checkout 0b341e582afbf9e1011f24744b554c96a3477eb5 && git submodule update --init --recursive
git -C 3rdparty/llama.cpp rev-parse HEAD
python3 -m venv ~/venv
~/venv/bin/pip install -q --no-cache-dir numpy sentencepiece huggingface_hub
~/venv/bin/pip install -q --no-cache-dir -e 3rdparty/llama.cpp/gguf-py
mkdir -p models/BitNet-b1.58-2B-4T
~/venv/bin/hf download microsoft/bitnet-b1.58-2B-4T-gguf ggml-model-i2_s.gguf --local-dir models/BitNet-b1.58-2B-4T \
  || ~/venv/bin/huggingface-cli download microsoft/bitnet-b1.58-2B-4T-gguf ggml-model-i2_s.gguf --local-dir models/BitNet-b1.58-2B-4T
sha256sum models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf
mkdir -p ~/data && cd ~/data
wget -q https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && unzip -q -o wikitext-2-raw-v1.zip
wget -q https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt
wget -q https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/raw/main/winogrande-debiased-eval.csv
sha256sum wikitext-2-raw/wiki.test.raw hellaswag_val_full.txt winogrande-debiased-eval.csv
echo SETUP_DONE > ~/setup_done
