#!/bin/bash
cd ~/t2a; . venv/bin/activate
T="python bench_t2a_pretrained_screen.py --work $HOME/t2a --out out"
for step in "selftest" "inventory" "parity" "speed --rounds 8" "rss" "torch-decode --rounds 2 --decode 64" "taps" \
            "ablate --models deltanet_1p3b,qwen35_2b,gdn_pure_1p3b --windows 32 --batch 4 --threads 8"; do
  echo "=== $step $(date +%T)"; $T $step 2>&1 | grep -v -i "warn\|Loading weights\|Generating\|deprecated"
done
echo "ALL_DONE $(date +%T)"
