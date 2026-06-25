#!/bin/bash
# ============================================================
# Quick evaluation — Full conditions only (3→1)
# ============================================================
# Runs only the standard 3→1 scenarios (4 target modalities).
# Much faster than the full evaluation suite.
# ============================================================

set -e

VENV="./venv/bin/python"
DATA_ROOT="dataset/brats2021"
SPLIT_JSON="splits/brats_split_8_1_1.json"

CHECKPOINT="${1:-results_latent/model/model-50.pt}"
AE_WEIGHTS="results_ae/checkpoints/ae_latest.pt"
OUTPUT_DIR="evaluate/results_latent_quick"

echo "============================================"
echo "Quick Eval: Full Conditions Only (3→1)"
echo "============================================"
echo "Checkpoint: $CHECKPOINT"
echo "============================================"

cd "$(dirname "$0")/.."

$VENV evaluate/evaluate_latent_model.py \
    --data_root "$DATA_ROOT" \
    --split_json "$SPLIT_JSON" \
    --checkpoint "$CHECKPOINT" \
    --ae_weights "$AE_WEIGHTS" \
    --input_size 192 \
    --depth_size 144 \
    --timesteps 1000 \
    --ae_num_channels 32,64,64 \
    --ae_latent_dim 4 \
    --output_dir "$OUTPUT_DIR" \
    --scenario full_only

echo "============================================"
echo "Quick evaluation complete."
echo "Results: $OUTPUT_DIR/evaluation_results.json"
echo "============================================"
