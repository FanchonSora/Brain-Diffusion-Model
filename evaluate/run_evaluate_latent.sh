#!/bin/bash
# ============================================================
# Evaluate Prompt-Guided Adaptive Cross-Attention Latent Diffusion
# ============================================================
#
# This script evaluates the trained latent diffusion model on the
# test split, computing MAE/MSE/PSNR/SSIM across all 4 target
# modalities and 3 missing modality scenarios.
#
# Usage:
#   bash evaluate/run_evaluate_latent.sh
#
# Or customize:
#   bash evaluate/run_evaluate_latent.sh --checkpoint results_latent/model/model-49.pt
# ============================================================

set -e

VENV="./venv/bin/python"
DATA_ROOT="dataset/brats2021"
SPLIT_JSON="splits/brats_split_8_1_1.json"

# Use the latest checkpoint by default (highest milestone number)
CHECKPOINT="${1:-results_latent/model/model-49.pt}"
AE_WEIGHTS="results_ae/checkpoints/ae_latest.pt"
OUTPUT_DIR="evaluate/results_latent"

echo "============================================"
echo "Evaluation: Prompt-Guided Cross-Attention"
echo "============================================"
echo "Checkpoint: $CHECKPOINT"
echo "AE Weights: $AE_WEIGHTS"
echo "Output Dir: $OUTPUT_DIR"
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
    --scenario all \
    --save_nifti

echo "============================================"
echo "Evaluation complete."
echo "Results: $OUTPUT_DIR/evaluation_results.json"
echo "============================================"
