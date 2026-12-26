#!/usr/bin/env bash
# Quick server-side end-to-end test. No network calls or pretrained weights.
set -euo pipefail
cd "$(dirname "$0")"
device=${1:-cpu}
out=${2:-runs/smoke}
python train_az.py --device "$device" --out "$out" --iterations 1 --games 2 \
  --parallel 2 --max-plies 8 --simulations 4 --batch 8 --updates 2 --blocks 1 --channels 16
python train_az.py --device "$device" --out "$out" --iterations 2 --resume
python evaluate_az.py --device "$device" --model "$out/weights.pt" --opponent "$out/iter_00001.pt" \
  --pairs 1 --simulations 4 --max-plies 8 --out "$out/site"
echo "Smoke test done. Open $out/site/index.html"
