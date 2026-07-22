# -*- coding: utf-8 -*-
"""
Evaluation script for the Prompt-Guided Adaptive Cross-Attention Latent Diffusion model.

Evaluates on the test split from brats_split_8_1_1.json across all 4 target modalities,
testing multiple missing modality scenarios.

Evaluation scenarios:
  1. Full conditions (3 available → 1 target): standard 3→1 synthesis.
  2. Missing 1 condition (2 available → 1 target).
  3. Missing 2 conditions (1 available → 1 target).

Metrics computed per case:
  - MAE (Mean Absolute Error)
  - MSE (Mean Squared Error)
  - PSNR (Peak Signal-to-Noise Ratio)
  - SSIM (Structural Similarity Index)

Supports:
  - Resumable progress (saves per-case metrics to progress file).
  - Saves synthesized NIfTI volumes for visual inspection.
  - Final JSON summary report.

Usage:
  python evaluate/evaluate_latent_model.py \\
    --data_root dataset/brats2021 \\
    --split_json splits/brats_split_8_1_1.json \\
    --checkpoint results_latent/model/model-49.pt \\
    --ae_weights results_ae/checkpoints/ae_latest.pt \\
    --output_dir evaluate/results_latent \\
    --save_nifti
"""
import argparse
import json
import os
import sys
import time
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from generative.networks.nets import AutoencoderKL
from dataset_unified_latent import (
    UnifiedCrossAttentionDataset,
    ALL_MODALITIES,
    MODALITY_TO_ID,
    NUM_MODALITIES,
    build_unified_dataloader,
    to_model_layout,
    to_storage_layout,
)
from dataset_brats import make_split_case_lists
from diffusion_model.latent_trainer import LatentGaussianDiffusion
from diffusion_model.unet_brats import create_unified_model


# ============================================================
# Metrics
# ============================================================

def _sanitize_metric_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)


def compute_case_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> Tuple[float, float, float, float]:
    """
    Compute MAE, MSE, PSNR, SSIM between predicted and ground-truth volumes.

    Both pred and target are expected to be in [-1, 1] range and will be
    rescaled to [0, 1] for metric computation.

    Args:
        pred:   [1, D, H, W] or [D, H, W] tensor.
        target: [1, D, H, W] or [D, H, W] tensor.

    Returns:
        Tuple of (mae, mse, psnr, ssim).
    """
    # Rescale from [-1, 1] to [0, 1]
    pred_safe = _sanitize_metric_tensor(pred)
    target_safe = _sanitize_metric_tensor(target)

    pred_01 = torch.clamp((pred_safe + 1.0) / 2.0, 0.0, 1.0)
    target_01 = torch.clamp((target_safe + 1.0) / 2.0, 0.0, 1.0)

    mae = torch.mean(torch.abs(pred_01 - target_01)).item()
    mse = F.mse_loss(pred_01, target_01).item()
    psnr = 20 * np.log10(1.0 / np.sqrt(mse + 1e-8)) if mse > 0 else 0.0

    pred_np = pred_01.squeeze().detach().cpu().numpy()
    target_np = target_01.squeeze().detach().cpu().numpy()

    try:
        ssim = float(structural_similarity(
            pred_np, target_np,
            data_range=1.0,
            win_size=3,
        ))
    except Exception:
        ssim = 0.0

    return mae, mse, psnr, ssim


# ============================================================
# JSON persistence helpers
# ============================================================

def safe_mean(values: List[float]) -> float:
    valid = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(valid)) if valid else 0.0


def load_json_if_exists(path: str, default: Any) -> Any:
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f'[WARN] Failed to load JSON {path}: {e}')
    return default


def save_json_atomic(path: str, data: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


# ============================================================
# Model loading
# ============================================================

def build_model(args, device: torch.device):
    """Build and load the full latent diffusion model from checkpoint."""

    # 1. AutoencoderKL
    ae_channels = [int(c) for c in args.ae_num_channels.split(',')]
    ld = args.ae_latent_dim

    autoencoder = AutoencoderKL(
        spatial_dims=args.ae_spatial_dims,
        in_channels=1,
        out_channels=1,
        num_channels=ae_channels,
        latent_channels=ld,
        num_res_blocks=2,
        norm_num_groups=32,
        attention_levels=(False, False, False),
        with_encoder_nonlocal_attn=False,
        with_decoder_nonlocal_attn=False,
    ).to(device)

    if args.ae_weights and os.path.exists(args.ae_weights):
        ckpt = torch.load(args.ae_weights, map_location=device)
        if isinstance(ckpt, dict) and 'autoencoder' in ckpt:
            autoencoder.load_state_dict(ckpt['autoencoder'])
        else:
            autoencoder.load_state_dict(ckpt)
        print(f"[INFO] Loaded AutoencoderKL from {args.ae_weights}")
    else:
        print(f"[WARN] No AE weights found at {args.ae_weights}")

    # 2. Compute latent spatial dimensions
    downsample_factor = 2 ** (len(ae_channels) - 1)
    latent_size = args.input_size // downsample_factor
    latent_depth = args.depth_size // downsample_factor

    # 3. UNet (must match the training-time architecture)
    unet = create_unified_model(
        image_size=latent_size,
        num_channels=128,
        num_res_blocks=2,
        in_channels=ld,
        out_channels=ld,
        context_dim=128,
        use_fp16=False,
        attention_resolutions='12',
        num_head_channels=64,
        use_mamba=False,
        use_gating=True,
    ).to(device)

    # 4. Latent Diffusion
    diffusion = LatentGaussianDiffusion(
        denoise_fn=unet,
        autoencoder=autoencoder,
        latent_size=latent_size,
        latent_depth=latent_depth,
        scale_factor=args.scale_factor,
        shift_factor=args.shift_factor,
        context_proj_dim=128,
        snr_gamma=5.0,
        timestep_sampler='logit_normal',
        timestep_mean=0.0,
        timestep_std=1.0,
        image_size=args.input_size,
        depth_size=args.depth_size,
        channels=ld,
        timesteps=args.timesteps,
        loss_type='l2',
        with_condition=True,
    ).to(device)

    # 5. Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)

    if isinstance(ckpt, dict) and 'ema' in ckpt:
        diffusion.load_state_dict(ckpt['ema'], strict=False)
        step = ckpt.get('step', 'unknown')
        print(f"[INFO] Loaded EMA weights from {args.checkpoint} (step={step})")
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        diffusion.load_state_dict(ckpt['model'], strict=False)
        step = ckpt.get('step', 'unknown')
        print(f"[INFO] Loaded model weights from {args.checkpoint} (step={step})")
    else:
        diffusion.load_state_dict(ckpt, strict=False)
        print(f"[INFO] Loaded raw state_dict from {args.checkpoint}")

    diffusion.eval()

    # Parameter count
    total_params = sum(p.numel() for p in diffusion.parameters())
    trainable = sum(p.numel() for p in diffusion.parameters() if p.requires_grad)
    print(f"[INFO] Total params: {total_params / 1e6:.2f}M, Trainable: {trainable / 1e6:.2f}M")

    return diffusion


# ============================================================
# Missing modality scenario definitions
# ============================================================

def define_scenarios() -> List[Dict]:
    """
    Define evaluation scenarios with different numbers of available conditions.

    For each target modality, we test:
      - 3 conditions available (full)
      - 2 conditions available (1 missing)
      - 1 condition available (2 missing)
    """
    scenarios = []

    for target_mod in ALL_MODALITIES:
        other_mods = [m for m in ALL_MODALITIES if m != target_mod]

        # Scenario 1: All 3 conditions available
        scenarios.append({
            'name': f'full→{target_mod}',
            'target_mod': target_mod,
            'cond_mods': list(other_mods),
            'num_available': 3,
        })

        # Scenario 2: 2 conditions available (drop 1)
        for combo in combinations(other_mods, 2):
            dropped = [m for m in other_mods if m not in combo]
            scenarios.append({
                'name': f'{",".join(combo)}→{target_mod}',
                'target_mod': target_mod,
                'cond_mods': list(combo),
                'num_available': 2,
            })

        # Scenario 3: 1 condition available (drop 2)
        for single_mod in other_mods:
            scenarios.append({
                'name': f'{single_mod}→{target_mod}',
                'target_mod': target_mod,
                'cond_mods': [single_mod],
                'num_available': 1,
            })

    return scenarios


# ============================================================
# Core evaluation loop
# ============================================================

@torch.no_grad()
def evaluate_scenario(
    diffusion: LatentGaussianDiffusion,
    scenario: Dict,
    dataset: UnifiedCrossAttentionDataset,
    test_cases: List[str],
    device: torch.device,
    output_dir: str,
    save_nifti: bool = False,
    progress_data: Dict = None,
    progress_path: str = None,
) -> Dict:
    """
    Evaluate a single missing modality scenario on all test cases.

    Args:
        diffusion:     The loaded LatentGaussianDiffusion model.
        scenario:      Scenario definition dict.
        dataset:       The test dataset (for loading volumes).
        test_cases:    List of test case filenames.
        device:        CUDA / CPU device.
        output_dir:    Output directory for NIfTI and results.
        save_nifti:    Whether to save synthesized NIfTI volumes.
        progress_data: Resumable progress dict.
        progress_path: Path to save progress.

    Returns:
        Dict with aggregated metrics for this scenario.
    """
    scenario_name = scenario['name']
    target_mod = scenario['target_mod']
    cond_mods = scenario['cond_mods']
    target_id = MODALITY_TO_ID[target_mod]

    # Resume support
    task_key = scenario_name
    if progress_data and task_key in progress_data:
        task_info = progress_data[task_key]
        if task_info.get('completed', False):
            print(f"  [SKIP] Scenario already completed: {scenario_name}")
            metrics = task_info.get('metrics', {})
            return {
                'num_cases': task_info.get('total_cases', 0),
                'mae': safe_mean(metrics.get('mae_list', [])),
                'mse': safe_mean(metrics.get('mse_list', [])),
                'psnr': safe_mean(metrics.get('psnr_list', [])),
                'ssim': safe_mean(metrics.get('ssim_list', [])),
            }
        processed = task_info.get('processed_cases', 0)
        metrics = task_info.get('metrics', {})
        mae_list = list(metrics.get('mae_list', []))[:processed]
        mse_list = list(metrics.get('mse_list', []))[:processed]
        psnr_list = list(metrics.get('psnr_list', []))[:processed]
        ssim_list = list(metrics.get('ssim_list', []))[:processed]
        if processed > 0:
            print(f"  [RESUME] From case {processed}/{len(test_cases)}")
    else:
        processed = 0
        mae_list, mse_list, psnr_list, ssim_list = [], [], [], []

    # NIfTI output dir
    nifti_dir = os.path.join(output_dir, 'nifti', scenario_name.replace(',', '_').replace('→', '_to_'))
    if save_nifti:
        os.makedirs(nifti_dir, exist_ok=True)

    # Reference NIfTI for affine
    ref_path = os.path.join(os.path.dirname(__file__), '..', 'reference_brats.nii.gz')
    affine = nib.load(ref_path).affine if os.path.exists(ref_path) else np.eye(4)

    for case_idx, case_name in enumerate(tqdm(test_cases, desc=f'  {scenario_name}')):
        if case_idx < processed:
            continue

        # Load all volumes for this case
        all_volumes = {}
        skip_case = False
        for mod in ALL_MODALITIES:
            fpath = os.path.join(dataset.mod_folders[mod], case_name)
            img = dataset.read_image(fpath)
            if img is None:
                print(f"  [WARN] Skipping case {case_name}: failed to load {mod}")
                skip_case = True
                break
            all_volumes[mod] = dataset._process_volume(img)

        if skip_case:
            # Record zeros and continue
            mae_list.append(0.0)
            mse_list.append(0.0)
            psnr_list.append(0.0)
            ssim_list.append(0.0)
            continue

        # Build target tensor: [1, 1, D, H, W]
        target_vol = all_volumes[target_mod]
        target_tensor = torch.tensor(target_vol, dtype=torch.float32)
        target_tensor = target_tensor.unsqueeze(0).unsqueeze(0).to(device)

        # Build condition tensors
        cond_tensors = []
        cond_ids = []
        for mod in cond_mods:
            vol = all_volumes[mod]
            t = torch.tensor(vol, dtype=torch.float32)
            t = t.unsqueeze(0)  # [1, D, H, W]
            cond_tensors.append(t)
            cond_ids.append(MODALITY_TO_ID[mod])

        if len(cond_tensors) > 0:
            cond_volumes = torch.stack(cond_tensors, dim=1).to(device)  # [1, K, D, H, W]
        else:
            D, H, W = dataset.depth_size, dataset.input_size, dataset.input_size
            cond_volumes = torch.zeros(1, 0, D, H, W, dtype=torch.float32, device=device)

        cond_ids_tensor = torch.tensor([cond_ids], dtype=torch.long, device=device)  # [1, K]
        cond_padding_mask = torch.ones(1, len(cond_mods), dtype=torch.bool, device=device)  # [1, K]
        target_id_tensor = torch.tensor([target_id], dtype=torch.long, device=device)  # [1]

        # Generate
        pred = diffusion.sample(
            batch_size=1,
            target_id=target_id_tensor,
            cond_volumes=cond_volumes,
            cond_ids=cond_ids_tensor,
            cond_padding_mask=cond_padding_mask,
        )
        # pred: [1, 1, H, W, D]

        # Compute metrics
        mae, mse, psnr, ssim = compute_case_metrics(pred, target_tensor)
        mae_list.append(mae)
        mse_list.append(mse)
        psnr_list.append(psnr)
        ssim_list.append(ssim)

        # Save NIfTI
        if save_nifti:
            pred_np = pred.squeeze().detach().cpu()
            pred_np = to_storage_layout(pred_np).numpy()
            nifti_img = nib.Nifti1Image(pred_np, affine=affine)
            nib.save(nifti_img, os.path.join(nifti_dir, f'{case_name}'))

        # Update progress
        if progress_data is not None and progress_path:
            progress_data[task_key] = {
                'task_name': scenario_name,
                'total_cases': len(test_cases),
                'processed_cases': len(mae_list),
                'completed': len(mae_list) == len(test_cases),
                'metrics': {
                    'mae_list': mae_list,
                    'mse_list': mse_list,
                    'psnr_list': psnr_list,
                    'ssim_list': ssim_list,
                },
                'running': {
                    'mae': safe_mean(mae_list),
                    'mse': safe_mean(mse_list),
                    'psnr': safe_mean(psnr_list),
                    'ssim': safe_mean(ssim_list),
                },
            }
            # Save every 5 cases or at the end
            if len(mae_list) % 5 == 0 or len(mae_list) == len(test_cases):
                save_json_atomic(progress_path, progress_data)

        # Free VRAM
        torch.cuda.empty_cache()

    # Mark completed
    if progress_data is not None and progress_path:
        progress_data[task_key]['completed'] = True
        save_json_atomic(progress_path, progress_data)

    return {
        'num_cases': len(test_cases),
        'mae': safe_mean(mae_list),
        'mse': safe_mean(mse_list),
        'psnr': safe_mean(psnr_list),
        'ssim': safe_mean(ssim_list),
    }


# ============================================================
# Aggregation helpers
# ============================================================

def aggregate_by_category(all_results: Dict[str, Dict]) -> Dict:
    """
    Aggregate results by:
      - Overall average
      - Per target modality
      - Per number of available conditions (1, 2, 3)
    """
    summary = {}

    # 1. Overall
    valid_results = [v for v in all_results.values() if isinstance(v, dict) and 'mae' in v]
    if valid_results:
        summary['overall'] = {
            k: float(np.mean([v[k] for v in valid_results]))
            for k in ['mae', 'mse', 'psnr', 'ssim']
        }

    # 2. Per target modality
    for target_mod in ALL_MODALITIES:
        matching = [
            v for name, v in all_results.items()
            if isinstance(v, dict) and 'mae' in v and name.endswith(f'→{target_mod}')
        ]
        if matching:
            summary[f'target_{target_mod}'] = {
                k: float(np.mean([v[k] for v in matching]))
                for k in ['mae', 'mse', 'psnr', 'ssim']
            }

    # 3. Per number of conditions
    scenarios = define_scenarios()
    for num_cond in [3, 2, 1]:
        matching_names = {s['name'] for s in scenarios if s['num_available'] == num_cond}
        matching = [
            v for name, v in all_results.items()
            if name in matching_names and isinstance(v, dict) and 'mae' in v
        ]
        if matching:
            summary[f'{num_cond}_conditions'] = {
                k: float(np.mean([v[k] for v in matching]))
                for k in ['mae', 'mse', 'psnr', 'ssim']
            }

    return summary


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Prompt-Guided Adaptive Cross-Attention Latent Diffusion Model"
    )

    # Data
    parser.add_argument('--data_root', type=str, default='dataset/brats2021')
    parser.add_argument('--split_json', type=str, default='splits/brats_split_8_1_1.json')
    parser.add_argument('--input_size', type=int, default=192)
    parser.add_argument('--depth_size', type=int, default=144)

    # Model
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to diffusion model checkpoint (.pt)')
    parser.add_argument('--ae_weights', type=str, default='results_ae/checkpoints/ae_latest.pt',
                        help='Path to AutoencoderKL weights')
    parser.add_argument('--ae_spatial_dims', type=int, default=3)
    parser.add_argument('--ae_num_channels', type=str, default='32,64,64')
    parser.add_argument('--ae_latent_dim', type=int, default=4)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--scale_factor', type=float, default=0.0,
                        help='Latent scale factor (0 = auto-load from results_latent/scale_factor.json)')
    parser.add_argument('--shift_factor', type=float, default=0.0,
                        help='Latent shift factor (0 = auto-load from results_latent/scale_factor.json)')

    # Output
    parser.add_argument('--output_dir', type=str, default='evaluate/results_latent')
    parser.add_argument('--save_nifti', action='store_true',
                        help='Save synthesized NIfTI volumes')

    # Scenario selection
    parser.add_argument('--scenario', type=str, default='all',
                        choices=['all', 'full_only', 'missing1_only', 'missing2_only'],
                        help='Which scenarios to evaluate')
    parser.add_argument('--target_modality', type=str, default=None,
                        choices=['t1', 't1ce', 't2', 'flair'],
                        help='Only evaluate this target modality (default: all)')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print("=" * 70)
    print("Prompt-Guided Adaptive Cross-Attention — Evaluation")
    print("=" * 70)

    # Auto-load scale_factor if not specified
    if args.scale_factor <= 0.0:
        # Try to load from the checkpoint directory (saved during training)
        ckpt_dir = os.path.dirname(os.path.dirname(args.checkpoint))  # results_latent/
        sf_path = os.path.join(ckpt_dir, 'scale_factor.json')
        if os.path.exists(sf_path):
            with open(sf_path, 'r') as f:
                sf_data = json.load(f)
            args.scale_factor = sf_data['scale_factor']
            args.shift_factor = sf_data.get('shift_factor', 0.0)
            print(f"[INFO] Auto-loaded scale_factor={args.scale_factor:.6f}, shift_factor={args.shift_factor:.6f} from {sf_path}")
        else:
            print(f"[WARN] No scale_factor.json found at {sf_path}, using scale_factor=1.0, shift_factor=0.0")
            args.scale_factor = 1.0
            args.shift_factor = 0.0
    else:
        print(f"[INFO] Using specified scale_factor={args.scale_factor:.6f}, shift_factor={args.shift_factor:.6f}")

    # 1. Load test split
    _, _, test_cases = make_split_case_lists(
        args.data_root, split_json_path=args.split_json
    )
    print(f"Test cases: {len(test_cases)}")

    # 2. Build dataset (for volume loading only, no dropout)
    dataset = UnifiedCrossAttentionDataset(
        data_root=args.data_root,
        input_size=args.input_size,
        depth_size=args.depth_size,
        case_list=test_cases,
        modality_dropout_prob=0.0,
        training=False,
    )

    # 3. Build model
    diffusion = build_model(args, device)

    # 4. Define scenarios
    all_scenarios = define_scenarios()

    # Filter scenarios based on args
    if args.scenario == 'full_only':
        all_scenarios = [s for s in all_scenarios if s['num_available'] == 3]
    elif args.scenario == 'missing1_only':
        all_scenarios = [s for s in all_scenarios if s['num_available'] == 2]
    elif args.scenario == 'missing2_only':
        all_scenarios = [s for s in all_scenarios if s['num_available'] == 1]

    if args.target_modality:
        all_scenarios = [s for s in all_scenarios if s['target_mod'] == args.target_modality]

    print(f"Evaluation scenarios: {len(all_scenarios)}")
    for s in all_scenarios:
        print(f"  - {s['name']} ({s['num_available']} conditions)")
    print("=" * 70)

    # 5. Output setup
    os.makedirs(args.output_dir, exist_ok=True)
    output_json = os.path.join(args.output_dir, 'evaluation_results.json')
    progress_path = os.path.join(args.output_dir, 'evaluation_progress.json')
    progress_data = load_json_if_exists(progress_path, {})

    # 6. Run evaluation
    all_results = {}
    start_time = time.time()

    for scenario in all_scenarios:
        print(f"\n{'─' * 50}")
        print(f"Scenario: {scenario['name']}")
        print(f"  Target: {scenario['target_mod']}")
        print(f"  Conditions: {scenario['cond_mods']} ({scenario['num_available']} available)")
        print(f"{'─' * 50}")

        result = evaluate_scenario(
            diffusion=diffusion,
            scenario=scenario,
            dataset=dataset,
            test_cases=test_cases,
            device=device,
            output_dir=args.output_dir,
            save_nifti=args.save_nifti,
            progress_data=progress_data,
            progress_path=progress_path,
        )

        all_results[scenario['name']] = result
        print(f"  Results: MAE={result['mae']:.6f}, MSE={result['mse']:.6f}, "
              f"PSNR={result['psnr']:.4f}, SSIM={result['ssim']:.4f}")

        # Save partial results
        partial = dict(all_results)
        partial['summary'] = aggregate_by_category(all_results)
        save_json_atomic(output_json, partial)

    # 7. Final summary
    elapsed = (time.time() - start_time) / 3600
    all_results['summary'] = aggregate_by_category(all_results)
    all_results['metadata'] = {
        'checkpoint': args.checkpoint,
        'ae_weights': args.ae_weights,
        'num_test_cases': len(test_cases),
        'num_scenarios': len(all_scenarios),
        'timesteps': args.timesteps,
        'input_size': args.input_size,
        'depth_size': args.depth_size,
        'elapsed_hours': round(elapsed, 2),
    }

    save_json_atomic(output_json, all_results)

    # Print final summary
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)

    summary = all_results['summary']
    if 'overall' in summary:
        o = summary['overall']
        print(f"\nOverall Average:")
        print(f"  MAE:  {o['mae']:.6f}")
        print(f"  MSE:  {o['mse']:.6f}")
        print(f"  PSNR: {o['psnr']:.4f}")
        print(f"  SSIM: {o['ssim']:.4f}")

    for num_cond in [3, 2, 1]:
        key = f'{num_cond}_conditions'
        if key in summary:
            c = summary[key]
            print(f"\n{num_cond} Conditions Available:")
            print(f"  MAE:  {c['mae']:.6f}")
            print(f"  MSE:  {c['mse']:.6f}")
            print(f"  PSNR: {c['psnr']:.4f}")
            print(f"  SSIM: {c['ssim']:.4f}")

    for target_mod in ALL_MODALITIES:
        key = f'target_{target_mod}'
        if key in summary:
            t = summary[key]
            print(f"\nTarget → {target_mod}:")
            print(f"  MAE:  {t['mae']:.6f}")
            print(f"  MSE:  {t['mse']:.6f}")
            print(f"  PSNR: {t['psnr']:.4f}")
            print(f"  SSIM: {t['ssim']:.4f}")

    print(f"\nElapsed: {elapsed:.2f} hours")
    print(f"Results saved to: {output_json}")
    print(f"Progress saved to: {progress_path}")


if __name__ == '__main__':
    main()
