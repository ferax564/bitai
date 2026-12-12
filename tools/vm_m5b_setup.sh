#!/bin/bash
# M5B boat.dev VM setup (Ubuntu x86_64). Never run on the Mac. torch CPU + numpy + HF tokenizers + text8.
set -ex
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip unzip wget
python3 -m venv ~/venv
~/venv/bin/pip install -q --no-cache-dir numpy tokenizers
~/venv/bin/pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
mkdir -p /tmp/t8 && cd /tmp/t8 && wget -q http://mattmahoney.net/dc/text8.zip && unzip -q -o text8.zip && rm text8.zip
ls -la /tmp/t8
echo SETUP_DONE > ~/setup_done
