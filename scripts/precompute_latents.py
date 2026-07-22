#!/usr/bin/env python3
"""
Pre-compute latent representations for all cases in the BraTS dataset.

This script encodes every modality volume through the frozen AutoencoderKL
and saves the resulting latent tensors to disk. During diffusion training,
these pre-computed latents are loaded directly — skipping the expensive
AE encoding step entirely (3-5x speedup).

Output structure:
    <output_dir>/
        case_000000.pt   # dict{'t1': [C,D,H,W], 't1ce': ..., 't2': ..., 'flair': ...}
        case_000001.pt
        ...

Usage:
    python scripts/precompute_latents.py \
        --data_root dataset/brats2021 \
        --ae_weights results_ae/checkpoints/ae_latest.pt \
        --output_dir dataset/brats2021/latents_precomputed \
        --scale_factor_json results_latent/scale_factor.json
"""

import os
import sys
import argparse
import json
import time
from glob import glob

import nibabel as nib
import numpy as np
import torch
import torchio as tio
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from generative.networks.nets import AutoencoderKL
from dataset_unified_latent import ALL_MODALITIES

def read_image(file_path: str) -> np.ndarray:
    """Load a NIfTI volume, returning float32 array."""
    return nib.load(file_path).get_fdata(dtype=np.float32)


def resize_img(img: np.ndarray, input_size: int, depth_size: int) -> np.ndarray:
    """Resize to (input_size, input_size, depth_size) if needed."""
    target_shape = (input_size, input_size, depth_size)
    if img.shape != target_shape:
        img_tio = tio.ScalarImage(tensor=img[np.newaxis, ...])
        img = np.asarray(
            tio.Resize(target_shape, image_interpolation='linear')(img_tio)
        )[0]
    return img.astype(np.float32)


def normalize_img(img: np.ndarray, percentile_range=(0.5, 99.5)) -> np.ndarray:
    """Normalize intensity to [-1, 1] range using percentile normalization."""
    img = img.astype(np.float32)
    mask = img > 0
    if not np.any(mask):
        return np.zeros_like(img, dtype=np.float32)

    vals = img[mask]
    lo = float(np.percentile(vals, percentile_range[0]))
    hi = float(np.percentile(vals, percentile_range[1]))
    img_norm = np.clip(img, lo, hi)
    if hi > lo:
        img_norm = (img_norm - lo) / (hi - lo)
    else:
        img_norm = np.zeros_like(img_norm, dtype=np.float32)

    # Scale to [-1, 1]
    img_norm = img_norm * 2.0 - 1.0
    return img_norm.astype(np.float32)


def to_model_layout(volume: np.ndarray) -> np.ndarray:
    """Convert from storage [H, W, D] to model [D, H, W]."""
    return np.transpose(volume, (2, 0, 1)).astype(np.float32, copy=False)


def process_volume(img: np.ndarray, input_size: int, depth_size: int) -> np.ndarray:
    """Resize + normalize + layout conversion — matches dataset pipeline exactly."""
    img = resize_img(img, input_size, depth_size)
    img = normalize_img(img)
    return to_model_layout(img)


# ---------------------------------------------------------------------------
# AE Encoding
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_volume(autoencoder, volume_tensor, scale_factor, shift_factor):
    """
    Encode a single volume through the AE and apply scale/shift.

    Args:
        autoencoder: Frozen AutoencoderKL
        volume_tensor: [1, 1, D, H, W] tensor on GPU
        scale_factor: float
        shift_factor: float

    Returns:
        latent: [C, D', H', W'] tensor on CPU
    """
    if hasattr(autoencoder, 'encode_stage_2_inputs'):
        latent = autoencoder.encode_stage_2_inputs(volume_tensor)
    else:
        z_mu, _ = autoencoder.encode(volume_tensor)
        latent = z_mu

    # Apply scale/shift normalization (same as LatentGaussianDiffusion.encode)
    latent = (latent - shift_factor) * scale_factor

    return latent.squeeze(0).cpu()  # [C, D', H', W']

def main():
    parser = argparse.ArgumentParser(
        description='Pre-compute latent representations for BraTS dataset'
    )
    parser.add_argument('--data_root', type=str, default='dataset/brats2021',
                        help='Root directory containing modality folders (t1/, t1ce/, t2/, flair/)')
    parser.add_argument('--output_dir', type=str, default='dataset/brats2021/latents_precomputed',
                        help='Output directory for pre-computed latent .pt files')
    parser.add_argument('--ae_weights', type=str, default='results_ae/checkpoints/ae_latest.pt',
                        help='Path to pretrained AutoencoderKL weights')
    parser.add_argument('--scale_factor_json', type=str, default='results_latent/scale_factor.json',
                        help='JSON file with scale_factor and shift_factor')
    parser.add_argument('--input_size', type=int, default=192)
    parser.add_argument('--depth_size', type=int, default=144)
    parser.add_argument('--ae_spatial_dims', type=int, default=3)
    parser.add_argument('--ae_num_channels', type=str, default='32,64,64')
    parser.add_argument('--ae_latent_dim', type=int, default=4)
    parser.add_argument('--batch_encode', type=int, default=4,
                        help='Number of modalities to encode in parallel (1-4)')
    parser.add_argument('--skip_existing', action='store_true',
                        help='Skip cases that already have pre-computed latents')
    args = parser.parse_args()

    # 1. Load scale/shift factors
    print(f'Loading scale/shift factors from {args.scale_factor_json}')
    with open(args.scale_factor_json, 'r') as f:
        sf_data = json.load(f)
    scale_factor = sf_data['scale_factor']
    shift_factor = sf_data['shift_factor']
    print(f'  scale_factor = {scale_factor:.6f}')
    print(f'  shift_factor = {shift_factor:.6f}')

    # 2. Build AutoencoderKL
    ae_channels = [int(c) for c in args.ae_num_channels.split(',')]
    autoencoder = AutoencoderKL(
        spatial_dims=args.ae_spatial_dims,
        in_channels=1,
        out_channels=1,
        num_channels=ae_channels,
        latent_channels=args.ae_latent_dim,
        num_res_blocks=2,
        norm_num_groups=32,
        attention_levels=(False, False, False),
        with_encoder_nonlocal_attn=False,
        with_decoder_nonlocal_attn=False,
    ).cuda()

    # Load weights
    print(f'Loading AE weights from {args.ae_weights}')
    ckpt = torch.load(args.ae_weights, map_location='cuda')
    if isinstance(ckpt, dict) and 'autoencoder' in ckpt:
        autoencoder.load_state_dict(ckpt['autoencoder'])
    else:
        autoencoder.load_state_dict(ckpt)
    autoencoder.eval()
    for param in autoencoder.parameters():
        param.requires_grad = False
    print('  AE loaded and frozen')

    # 3. Discover cases
    mod_folders = {mod: os.path.join(args.data_root, mod) for mod in ALL_MODALITIES}
    for mod, folder in mod_folders.items():
        if not os.path.isdir(folder):
            raise FileNotFoundError(f'Modality folder not found: {folder}')

    first_folder = mod_folders[ALL_MODALITIES[0]]
    all_cases = sorted([
        os.path.basename(p)
        for p in glob(os.path.join(first_folder, '*.nii.gz'))
    ])

    # Filter to cases that have all modalities
    valid_cases = []
    for case_name in all_cases:
        if all(
            os.path.exists(os.path.join(folder, case_name))
            for folder in mod_folders.values()
        ):
            valid_cases.append(case_name)
    print(f'Found {len(valid_cases)} valid cases with all 4 modalities')

    # 4. Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    print(f'Output directory: {args.output_dir}')

    # 5. Pre-compute latents
    skipped = 0
    errors = 0
    start_time = time.time()

    for case_idx, case_name in enumerate(tqdm(valid_cases, desc='Pre-computing latents')):
        # Output filename: case_000000.nii.gz → case_000000.pt
        case_stem = case_name.replace('.nii.gz', '')
        output_path = os.path.join(args.output_dir, f'{case_stem}.pt')

        # Skip if already exists
        if args.skip_existing and os.path.exists(output_path):
            skipped += 1
            continue

        try:
            latents = {}
            for mod in ALL_MODALITIES:
                # Load and process volume (identical to dataset pipeline)
                fpath = os.path.join(mod_folders[mod], case_name)
                img = read_image(fpath)
                processed = process_volume(img, args.input_size, args.depth_size)

                # Convert to tensor: [1, 1, D, H, W]
                vol_tensor = torch.tensor(processed, dtype=torch.float32)
                vol_tensor = vol_tensor.unsqueeze(0).unsqueeze(0).cuda()

                # Encode through AE
                latent = encode_volume(autoencoder, vol_tensor, scale_factor, shift_factor)
                latents[mod] = latent  # [C, D', H', W'] on CPU

            # Save all 4 modality latents as a single .pt file
            torch.save(latents, output_path)

            # Periodic progress report
            if (case_idx + 1) % 100 == 0:
                elapsed = time.time() - start_time
                rate = (case_idx + 1 - skipped) / elapsed
                eta_minutes = (len(valid_cases) - case_idx - 1) / max(rate, 0.01) / 60
                tqdm.write(
                    f'  [{case_idx+1}/{len(valid_cases)}] '
                    f'{rate:.1f} cases/sec, ETA: {eta_minutes:.0f} min'
                )

        except Exception as e:
            errors += 1
            tqdm.write(f'  [ERROR] {case_name}: {e}')
            continue

    elapsed = time.time() - start_time

    # 6. Summary
    print(f'\n{"="*60}')
    print(f'Pre-computation complete!')
    print(f'  Total cases: {len(valid_cases)}')
    print(f'  Processed:   {len(valid_cases) - skipped - errors}')
    print(f'  Skipped:     {skipped}')
    print(f'  Errors:      {errors}')
    print(f'  Time:        {elapsed/60:.1f} minutes')
    print(f'  Output dir:  {args.output_dir}')

    # Verify a random sample
    sample_file = os.path.join(args.output_dir, f'{valid_cases[0].replace(".nii.gz", "")}.pt')
    if os.path.exists(sample_file):
        sample = torch.load(sample_file, weights_only=True)
        print(f'\n  Sample verification ({valid_cases[0]}):')
        for mod, latent in sample.items():
            print(f'    {mod}: shape={tuple(latent.shape)}, '
                  f'mean={latent.mean():.4f}, std={latent.std():.4f}, '
                  f'min={latent.min():.4f}, max={latent.max():.4f}')

    # Save metadata
    meta_path = os.path.join(args.output_dir, 'metadata.json')
    metadata = {
        'scale_factor': scale_factor,
        'shift_factor': shift_factor,
        'input_size': args.input_size,
        'depth_size': args.depth_size,
        'ae_weights': args.ae_weights,
        'ae_num_channels': args.ae_num_channels,
        'ae_latent_dim': args.ae_latent_dim,
        'num_cases': len(valid_cases) - errors,
        'modalities': list(ALL_MODALITIES),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f'  Metadata saved to {meta_path}')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
