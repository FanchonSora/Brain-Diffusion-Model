#!/bin/bash
# ============================================================
# Full training pipeline for Latent Diffusion Cross-Synthesis
# Stage 1: Train AutoencoderKL on BraTS 3D MRI (all modalities)
# Stage 2a: Pre-compute latent representations (one-time)
# Stage 2b: Freeze AE, Train Latent Diffusion with pre-computed latents
# ============================================================

GPU_ID="1" # Default GPU
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -g|--gpu) GPU_ID="$2"; shift ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

echo "Setting CUDA_VISIBLE_DEVICES=$GPU_ID"
export CUDA_VISIBLE_DEVICES=$GPU_ID

set -e
VENV="./venv/bin/python"
DATA_ROOT="dataset/brats2021"
LATENT_DIR="dataset/brats2021/latents_precomputed"

# ==================== STAGE 1: Train AutoencoderKL ====================
echo "============================================"
echo "STAGE 1: Training AutoencoderKL"
$VENV train_ae.py \
    --data_root "$DATA_ROOT" \
    --input_size 192 \
    --depth_size 144 \
    --batchsize 1 \
    --epochs 80 \
    --lr 1e-4 \
    --kl_weight 1e-6 \
    --adv_weight 0.0 \
    --perceptual_weight 0.0 \
    --save_every 1 \
    --results_folder ./results_ae \
    --ae_num_channels 32,64,64 \
    --ae_latent_dim 4 \
    --num_workers 4 \
    --resume ./results_ae/checkpoints/ae_latest.pt \
    --split_json splits/brats_split_8_1_1.json
echo "STAGE 1 COMPLETE: AE weights saved to ./results_ae/checkpoints/ae_latest.pt"
echo "============================================"
# ==================== STAGE 2a: Pre-compute Latents ====================
echo "============================================"
echo "STAGE 2a: Pre-computing Latent Representations"
if [ ! -f "$LATENT_DIR/metadata.json" ]; then
    $VENV scripts/precompute_latents.py \
        --data_root "$DATA_ROOT" \
        --ae_weights ./results_ae/checkpoints/ae_latest.pt \
        --output_dir "$LATENT_DIR" \
        --scale_factor_json ./results_latent/scale_factor.json \
        --input_size 192 \
        --depth_size 144 \
        --ae_num_channels 32,64,64 \
        --ae_latent_dim 4 \
        --skip_existing
    echo "STAGE 2a COMPLETE: Pre-computed latents saved to $LATENT_DIR"
    echo "============================================"
else
    echo "Pre-computed latents already exist at $LATENT_DIR, skipping."
fi
echo "============================================"
echo "STAGE 2b: Training Latent Diffusion (Pre-computed Latents)"
$VENV train_latent_brats.py \
    --data_root "$DATA_ROOT" \
    --use_precomputed \
    --precomputed_dir "$LATENT_DIR" \
    --modality_dropout_prob 0.5 \
    --max_missing 2 \
    --min_conditions 1 \
    --input_size 192 \
    --depth_size 144 \
    --batchsize 2 \
    --epochs 100000 \
    --train_lr 5e-5 \
    --gradient_accumulate_every 8 \
    --results_folder ./results_latent \
    --ae_weights ./results_ae/checkpoints/ae_latest.pt \
    --ae_num_channels 32,64,64 \
    --ae_latent_dim 4 \
    --validate_every 1000 \
    --val_num_cases 10
echo "STAGE 2b COMPLETE: Latent Diffusion training finished."
echo "============================================"
