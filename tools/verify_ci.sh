#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Verify 0-mul WebAssembly demo (60 prompts, 4,888 tokens) ==="
node esp32_xrac/wasm/verify_wasm.mjs \
  esp32_xrac/wasm/smarthome.wasm \
  esp32_xrac/results_m35/smarthome_golden.json

echo "=== 2. Audit WASM binary for 0 mul/div/rem/float opcodes ==="
if command -v wasm-objdump >/dev/null 2>&1; then
  BAD=$(wasm-objdump -d esp32_xrac/wasm/smarthome.wasm | grep -E '\b(i32\.mul|i64\.mul|i32\.div|i64\.div|i32\.rem|i64\.rem|f32\.|f64\.)' || true)
  if [ -n "$BAD" ]; then
    echo "ERROR: Forbidden arithmetic opcodes found in smarthome.wasm:"
    echo "$BAD"
    exit 1
  fi
  echo "PASS: 0 mul/div/rem/float opcodes in esp32_xrac/wasm/smarthome.wasm"
else
  echo "ERROR: wasm-objdump not installed (install wabt)"
  exit 1
fi

echo "=== 3. Build and test zero-dependency Rust harness ==="
(cd rust_bitai && cargo test --release && cargo build --release)

echo "=== 4. Regression test --digits --approach all ==="
python3 export_data.py
OUT=$(./rust_bitai/target/release/rust_bitai --digits --approach all --seeds 2 --epochs 5)
echo "$OUT"
echo "$OUT" | grep -q "BINARY ELM"
echo "$OUT" | grep -q "AVERAGED BINARY PERCEPTRON"
echo "PASS: all 4 BitAi verification checks passed"
