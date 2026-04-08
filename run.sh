#!/bin/bash
# run.sh — Full pipeline. Edit config.py first if needed.
set -e

echo "============================================================"
echo "  Sci-ImageMiner v2 — Optimised 2.5h H100 Pipeline"
echo "============================================================"
START_TIME=$SECONDS

echo "[0/3] Installing dependencies..."
pip install -q -r requirements.txt
pip install flash-attn --no-build-isolation -q || \
  echo "  flash-attn skipped — using eager attention"

echo ""
echo "[1/3] Fine-tuning (15 epochs, weighted sampling, label smoothing)..."
python train.py

echo ""
echo "[2/3] Generating TEST predictions → submissions/submission.zip"
python predict.py --checkpoint ./output/qwen2vl_lora/best --split test

echo ""
echo "[3/3] Dev accuracy check (does NOT touch submission.zip)..."
python predict.py --checkpoint ./output/qwen2vl_lora/best --split dev

ELAPSED=$(( SECONDS - START_TIME ))
echo ""
echo "============================================================"
echo "  Done in $(( ELAPSED / 60 )) min $(( ELAPSED % 60 )) sec"
echo "  Upload submissions/submission.zip to CodaBench"
echo "============================================================"