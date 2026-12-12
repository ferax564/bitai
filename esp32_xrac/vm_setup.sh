#!/bin/bash
# One-shot toolchain setup for the boat.dev VM (Ubuntu 24.04 x86_64). Never run on the Mac.
# M3: riscv gcc + qemu + torch + text8. M3.5 adds clang/lld/wabt/node (WASM) and arduino-cli + esp32 core.
set -ex
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q gcc gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf \
  qemu-system-misc python3-venv python3-pip unzip wget curl clang lld wabt nodejs
python3 -m venv ~/venv
~/venv/bin/pip install -q --no-cache-dir numpy
~/venv/bin/pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
mkdir -p /tmp/t8 && cd /tmp/t8 && wget -q http://mattmahoney.net/dc/text8.zip && unzip -q -o text8.zip && rm text8.zip
ls -la /tmp/t8
mkdir -p ~/bin && curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh | BINDIR=~/bin sh
~/bin/arduino-cli config init --overwrite
~/bin/arduino-cli config add board_manager.additional_urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
~/bin/arduino-cli core update-index
~/bin/arduino-cli core install esp32:esp32
echo SETUP_DONE
