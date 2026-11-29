#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== [1/2] Running OPeRA 2x2 VLM Ablation (N=500, Table 3) ==="
python3 run_vlm_500.py \
  --model qwen2.5vl:3b \
  --samples 500 \
  --batch-size 50 \
  --workers 2 \
  --max-html-chars 4800 \
  --max-side 768 \
  --out-dir results_vlm_500_repro

echo "=== [2/2] Running ShopCART Complete Test-Split Bayesian Action-RAG (N=1,147, Table 4) ==="
python3 run_bayesian_action_rag.py \
  --llm-model qwen2.5:7b \
  --embed-model nomic-embed-text \
  --train-rows 4000 \
  --max-test 0 \
  --batch-size 50 \
  --workers 2 \
  --top-k 15 \
  --seed 42 \
  --out-dir results_shopcart_1147_repro \
  --cache-dir results_shopcart_1147_repro/cache
