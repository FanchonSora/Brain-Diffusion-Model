import os
import argparse
import torch
import torch.nn.functional as F
from pathlib import Path
import numpy as np
from tqdm import tqdm
import time
from functools import partial
import nibabel as nib
import json
import datetime
from skimage.metrics import structural_similarity
from generative.networks.nets import AutoencoderKL
from dataset_unified_latent import build_unified_dataloader, ALL_MODALITIES, MODALITY_TO_ID, to_storage_layout
from dataset_precomputed import build_precomputed_dataloader
from diffusion_model.latent_trainer import LatentGaussianDiffusion
from diffusion_model.unet_brats import create_unified_model
from diffusion_model.trainer_brats import Trainer, loss_backwards

# Validation metrics 

def _sanitize_metric_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)


def safe_mean(values):
    valid = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(valid)) if valid else 0.0


def compute_val_metrics(pred: torch.Tensor, target: torch.Tensor):
    """
    Compute MAE, MSE, PSNR, SSIM between pred and target volumes.
    Both are expected in [-1, 1] range; internally rescaled to [0, 1].
    """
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


class UnifiedTrainer(Trainer):
    """
    Trainer for Prompt-Guided Adaptive Cross-Attention model.
    Supports periodic validation on the validation split.
    Supports both pixel-space and pre-computed latent training modes.
    """
    def __init__(self, modalities, val_dataloader=None, validate_every=10000,
                 val_num_cases=10, use_precomputed=False, *args, **kwargs):
        self.modalities = modalities
        self.val_dl = val_dataloader
        self.validate_every = validate_every
        self.val_num_cases = val_num_cases
        self.use_precomputed = use_precomputed
        super().__init__(*args, **kwargs)

        # Create output folders for all modalities
        for mod in self.modalities:
            os.makedirs(f"{self.results_folder}/{mod}", exist_ok=True)

        # Validation history file
        self.val_history_path = os.path.join(str(self.results_folder), 'validation_history.json')
        self.val_history = self._load_val_history()

    def _load_val_history(self):
        """Load existing validation history if resuming training."""
        if os.path.exists(self.val_history_path):
            try:
                with open(self.val_history_path, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {'history': [], 'best': None}

    def _save_val_history(self):
        """Save validation history atomically."""
        tmp_path = self.val_history_path + '.tmp'
        with open(tmp_path, 'w') as f:
            json.dump(self.val_history, f, indent=2)
        os.replace(tmp_path, self.val_history_path)

    @torch.no_grad()
    def validate(self):
        """
        Run validation on a subset of validation cases using the EMA model.
        Evaluates full-condition (3→1) synthesis for all 4 target modalities.
        Returns a dict of aggregated metrics.
        """
        if self.val_dl is None:
            print('[VAL] No validation dataloader configured, skipping.')
            return None

        self.ema_model.eval()
        print(f'\n{"="*60}')
        print(f'VALIDATION at step {self.step}')
        print(f'{"="*60}')

        all_mae, all_mse, all_psnr, all_ssim = [], [], [], []
        cases_evaluated = 0

        for batch in self.val_dl:
            if cases_evaluated >= self.val_num_cases:
                break

            target_volume = batch['target_volume'].cuda()        # [B, 1, H, W, D]
            target_id = batch['target_id'].cuda()                # [B]
            cond_volumes = batch['cond_volumes'].cuda()          # [B, K, H, W, D]
            cond_ids = batch['cond_ids'].cuda()                  # [B, K]
            cond_padding_mask = batch['cond_padding_mask'].cuda() # [B, K]

            B = target_volume.shape[0]

            for b_idx in range(B):
                if cases_evaluated >= self.val_num_cases:
                    break

                # Single-sample inference
                tgt_vol = target_volume[b_idx:b_idx+1]       # [1, 1, H, W, D]
                tgt_id = target_id[b_idx:b_idx+1]            # [1]
                c_vol = cond_volumes[b_idx:b_idx+1]          # [1, K, H, W, D]
                c_ids = cond_ids[b_idx:b_idx+1]              # [1, K]
                c_mask = cond_padding_mask[b_idx:b_idx+1]     # [1, K]

                pred = self.ema_model.ddim_sample(
                    batch_size=1,
                    target_id=tgt_id,
                    cond_volumes=c_vol,
                    cond_ids=c_ids,
                    cond_padding_mask=c_mask,
                    ddim_steps=50,
                )
                pred = _sanitize_metric_tensor(pred)

                mae, mse, psnr, ssim = compute_val_metrics(pred, tgt_vol)
                all_mae.append(mae)
                all_mse.append(mse)
                all_psnr.append(psnr)
                all_ssim.append(ssim)
                
                D = tgt_vol.shape[-1]
                mid_d = D // 2
                pred_slice = pred[0, 0, :, :, mid_d]
                tgt_slice = tgt_vol[0, 0, :, :, mid_d]
                
                pred_slice_01 = torch.clamp((pred_slice + 1.0) / 2.0, 0.0, 1.0)
                tgt_slice_01 = torch.clamp((tgt_slice + 1.0) / 2.0, 0.0, 1.0)
                
                combined_slice = torch.cat([tgt_slice_01, pred_slice_01], dim=1)
                mod_name = self.modalities[tgt_id.item()]
                
                self.writer.add_image(f'val/case_{cases_evaluated}_target_vs_pred_{mod_name}', combined_slice.unsqueeze(0), self.step)

                cases_evaluated += 1

                print(f'  Case {cases_evaluated}/{self.val_num_cases}: '
                      f'MAE={mae:.4f}  PSNR={psnr:.2f}dB  SSIM={ssim:.4f}')

            torch.cuda.empty_cache()

        metrics = {
            'step': self.step,
            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'num_cases': cases_evaluated,
            'mae': safe_mean(all_mae),
            'mse': safe_mean(all_mse),
            'psnr': safe_mean(all_psnr),
            'ssim': safe_mean(all_ssim),
        }

        self.writer.add_scalar('val/mae', metrics['mae'], self.step)
        self.writer.add_scalar('val/mse', metrics['mse'], self.step)
        self.writer.add_scalar('val/psnr', metrics['psnr'], self.step)
        self.writer.add_scalar('val/ssim', metrics['ssim'], self.step)

        is_best = False
        if self.val_history['best'] is None or metrics['psnr'] > self.val_history['best']['psnr']:
            self.val_history['best'] = metrics.copy()
            is_best = True
            # Save best model
            self.save('best_val')

        metrics_with_best = metrics.copy()
        metrics_with_best['is_best'] = is_best
        self.val_history['history'].append(metrics_with_best)
        self._save_val_history()

        print(f'\n--- Validation Summary (step {self.step}) ---')
        print(f'  MAE:  {metrics["mae"]:.4f}')
        print(f'  MSE:  {metrics["mse"]:.4f}')
        print(f'  PSNR: {metrics["psnr"]:.2f} dB')
        print(f'  SSIM: {metrics["ssim"]:.4f}')
        if is_best:
            print(f'  ★ NEW BEST PSNR! Saved as model-best_val.pt')
        else:
            best = self.val_history['best']
            print(f'  Best so far: PSNR={best["psnr"]:.2f}dB at step {best["step"]}')
        print(f'{"="*60}\n')

        self.model.train()  # Switch back to training mode
        return metrics

    def train(self):
        backwards = partial(loss_backwards, self.fp16)
        start_time = time.time()
        
        # Logging structure for missing conditions
        missing_case_stats = {
            "0_dropped": 0,
            "1_dropped": 0,
            "2_dropped": 0,
        }
        grad_norm_ema = 1.0  # Initial estimate
        grad_norm_alpha = 0.99  # EMA decay for grad norm tracking
        spike_threshold = 5.0  # Skip update if grad_norm > threshold * EMA

        try:
            while self.step < self.train_num_steps:
                accumulated_loss = []
                for i in range(self.gradient_accumulate_every):
                    data = next(self.dl)

                    if self.use_precomputed:
                        # Pre-computed latent mode: data already in latent space
                        target_latent = data['target_latent'].cuda()      # [B, C, D', H', W']
                        target_id = data['target_id'].cuda()              # [B]
                        cond_latents = data['cond_latents'].cuda()        # [B, K, C, D', H', W']
                        cond_ids = data['cond_ids'].cuda()                # [B, K]
                        cond_padding_mask = data['cond_padding_mask'].cuda() # [B, K] bool
                        cond_mask = data['cond_mask']                     # [B, 3]

                        # Update missing cases stats
                        for mask in cond_mask:
                            dropped = 3 - int(mask.sum().item())
                            if f"{dropped}_dropped" in missing_case_stats:
                                missing_case_stats[f"{dropped}_dropped"] += 1

                        loss = self.model.forward_precomputed(
                            target_latent=target_latent,
                            target_id=target_id,
                            cond_latents=cond_latents,
                            cond_ids=cond_ids,
                            cond_padding_mask=cond_padding_mask,
                        )
                    else:
                        # Original pixel-space mode
                        target_volume = data['target_volume'].cuda()       # [B, 1, D, H, W]
                        target_id = data['target_id'].cuda()               # [B]
                        cond_volumes = data['cond_volumes'].cuda()         # [B, K, D, H, W]
                        cond_ids = data['cond_ids'].cuda()                 # [B, K]
                        cond_padding_mask = data['cond_padding_mask'].cuda() # [B, K] bool
                        cond_mask = data['cond_mask']                      # [B, 3]

                        # Update missing cases stats
                        for mask in cond_mask:
                            dropped = 3 - int(mask.sum().item())
                            if f"{dropped}_dropped" in missing_case_stats:
                                missing_case_stats[f"{dropped}_dropped"] += 1

                        loss = self.model(
                            target_volume=target_volume,
                            target_id=target_id,
                            cond_volumes=cond_volumes,
                            cond_ids=cond_ids,
                            cond_padding_mask=cond_padding_mask,
                        )
                    # p_losses already returns a mean over the batch, so we only need to
                    # scale by the gradient accumulation factor, not by batch size 
                    true_loss_val = loss.item()
                    loss = loss / self.gradient_accumulate_every
                    print(f'{self.step}: {true_loss_val}')
                    backwards(loss, self.opt)
                    accumulated_loss.append(true_loss_val)
                    
                average_loss = np.mean(accumulated_loss)
                self.writer.add_scalar("training_loss", average_loss, self.step)
                # Log individual composite loss components
                if hasattr(self.model, '_last_loss_v'):
                    self.writer.add_scalar("loss/v_mse", self.model._last_loss_v, self.step)
                    self.writer.add_scalar("loss/eps_mse", self.model._last_loss_eps, self.step)
                    self.writer.add_scalar("loss/x0_mse", self.model._last_loss_x0, self.step)
                if hasattr(self.model, '_last_snr_weight_mean'):
                    self.writer.add_scalar("loss/snr_weight_mean", self.model._last_snr_weight_mean, self.step)

                # Gradient clipping (standard in DDPM, Imagen, SDXL)
                if self.max_grad_norm > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    ).item()
                    self.writer.add_scalar("grad_norm", grad_norm, self.step)
                    
                    # Gradient spike detection: skip update if grad_norm spikes
                    if grad_norm > spike_threshold * grad_norm_ema and grad_norm > 10.0 and self.step > 100:
                        print(f'[SPIKE] step {self.step}: grad_norm={grad_norm:.2f} >> EMA={grad_norm_ema:.2f}, skipping update')
                        self.opt.zero_grad()
                        self.writer.add_scalar("grad_spike_skipped", 1.0, self.step)
                        # Smoothly allow EMA to rise so it doesn't get deadlocked
                        grad_norm_ema = grad_norm_alpha * grad_norm_ema + (1 - grad_norm_alpha) * (spike_threshold * grad_norm_ema)
                        self.step += 1
                        continue
                    
                    # Update grad_norm EMA
                    grad_norm_ema = grad_norm_alpha * grad_norm_ema + (1 - grad_norm_alpha) * grad_norm
                
                self.opt.step()
                self.opt.zero_grad()
                
                # Step LR scheduler
                if self.scheduler is not None:
                    self.scheduler.step()
                    self.writer.add_scalar("learning_rate", self.opt.param_groups[0]['lr'], self.step)
                
                if self.step % self.update_ema_every == 0:
                    self.step_ema()
                    
                # ---- Periodic validation ----
                if self.step != 0 and self.validate_every > 0 and self.step % self.validate_every == 0:
                    self.validate()

                if self.step != 0 and self.step % self.save_and_sample_every == 0:
                    milestone = self.step // self.save_and_sample_every
                    
                    # Sample conditions from dataloader
                    val_data = next(self.dl)
                    
                    # For sampling, we need to pick a target. We can iterate through modalities and generate each.
                    ref = nib.load("reference_brats.nii.gz") if os.path.exists("reference_brats.nii.gz") else None
                    affine = ref.affine if ref else np.eye(4)
                    
                    # Use the first sample in the batch
                    cond_ids = val_data['cond_ids'][0:1].cuda()
                    cond_padding_mask = val_data['cond_padding_mask'][0:1].cuda()
                    
                    if self.use_precomputed:
                        cond_volumes = None
                        cond_latents = val_data['cond_latents'][0:1].cuda()
                    else:
                        cond_volumes = val_data['cond_volumes'][0:1].cuda()
                        cond_latents = None
                        
                    for mod_idx, mod in enumerate(self.modalities):
                        # For visualization, generate each modality given the conditions
                        tgt_id = torch.tensor([mod_idx], dtype=torch.long, device="cuda")
                        
                        img = self.ema_model.ddim_sample(
                            batch_size=1,
                            target_id=tgt_id,
                            cond_volumes=cond_volumes,
                            cond_latents=cond_latents,
                            cond_ids=cond_ids,
                            cond_padding_mask=cond_padding_mask,
                            ddim_steps=50,
                        )
                        
                        img = img[0, 0].detach().cpu()
                        img = to_storage_layout(img).numpy()
                        nifti_img = nib.Nifti1Image(img, affine=affine)
                        nib.save(nifti_img, str(self.results_folder / f'{mod}/sample-{milestone}.nii.gz'))
                        
                    self.save(milestone)
                    
                    # Log missing cases stats
                    with open(os.path.join(self.log_dir, "missing_cases_stats.json"), "w") as f:
                        json.dump(missing_case_stats, f, indent=4)
                        
                self.step += 1
                
            print('training completed')
            self.writer.close()
            
        except KeyboardInterrupt:
            print(f"\n[WARNING] Training interrupted by user at step {self.step}.")
            print("Saving latest checkpoint...")
            self.save("latest_interrupt")
            with open(os.path.join(self.log_dir, "missing_cases_stats.json"), "w") as f:
                json.dump(missing_case_stats, f, indent=4)
            self.writer.close()
            print("Checkpoint saved. Exiting gracefully.")
            import sys
            sys.exit(0)

def compute_scale_factor(autoencoder, dataloader, num_batches=50, device='cuda'):
    """
    Compute the appropriate scale_factor and shift_factor for latent diffusion.
    
    The diffusion noise schedule (cosine) is designed for data with zero mean and unit variance.
    If the AE latent space has mean != 0.0 and std != 1.0, we need to rescale so that:
        scaled_latent = (latent - shift_factor) * scale_factor  has  mean ≈ 0.0 and std ≈ 1.0
    
    Returns:
        shift_factor = average_latent_mean
        scale_factor = 1.0 / average_latent_std
    """
    autoencoder.eval()
    all_stds = []
    all_means = []
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_batches:
                break
            target = batch['target_volume'].to(device)
            if hasattr(autoencoder, 'encode_stage_2_inputs'):
                z = autoencoder.encode_stage_2_inputs(target)
            else:
                z_mu, _ = autoencoder.encode(target)
                z = z_mu
            all_stds.append(z.std().item())
            all_means.append(z.mean().item())
    
    avg_std = np.mean(all_stds)
    avg_mean = np.mean(all_means)
    scale_factor = 1.0 / avg_std
    shift_factor = float(avg_mean)
    
    print(f"[INFO] Latent statistics (over {len(all_stds)} batches):")
    print(f"  Average mean: {avg_mean:.4f}")
    print(f"  Average std: {avg_std:.4f}")
    print(f"  Computed shift_factor: {shift_factor:.6f}")
    print(f"  Computed scale_factor: {scale_factor:.6f}")
    return shift_factor, scale_factor


def get_sanity_check_expected_shape(input_size, depth_size, downsample_factor):
    if input_size % downsample_factor != 0 or depth_size % downsample_factor != 0:
        raise ValueError(
            f"Input size/depth must be divisible by downsample factor {downsample_factor}, "
            f"got input_size={input_size}, depth_size={depth_size}"
        )
    return (depth_size, input_size, input_size)


def sanity_check_training_inputs(dataset, dataloader, expected_input_size, expected_depth_size):
    sample = next(iter(dataloader))
    target_volume = sample['target_volume']
    cond_volumes = sample['cond_volumes']
    cond_ids = sample['cond_ids']
    cond_padding_mask = sample['cond_padding_mask']

    assert target_volume.ndim == 5, f"target_volume must be [B,1,D,H,W], got {tuple(target_volume.shape)}"
    assert target_volume.shape[1] == 1, f"target_volume channel dim must be 1, got {target_volume.shape}"
    assert cond_volumes.ndim == 5, f"cond_volumes must be [B,K,D,H,W], got {tuple(cond_volumes.shape)}"
    assert cond_ids.ndim == 2, f"cond_ids must be [B,K], got {tuple(cond_ids.shape)}"
    assert cond_padding_mask.ndim == 2, f"cond_padding_mask must be [B,K], got {tuple(cond_padding_mask.shape)}"
    assert target_volume.shape[2:] == (expected_depth_size, expected_input_size, expected_input_size), (
        f"target_volume spatial dims should be ({expected_depth_size}, {expected_input_size}, {expected_input_size}), "
        f"got {tuple(target_volume.shape[2:])}"
    )
    assert cond_volumes.shape[2:] == (expected_depth_size, expected_input_size, expected_input_size), (
        f"cond_volumes spatial dims should be ({expected_depth_size}, {expected_input_size}, {expected_input_size}), "
        f"got {tuple(cond_volumes.shape[2:])}"
    )
    assert cond_ids.shape[0] == target_volume.shape[0], f"cond_ids batch size mismatch: {cond_ids.shape[0]} vs {target_volume.shape[0]}"
    assert cond_padding_mask.shape[0] == target_volume.shape[0], f"cond_padding_mask batch size mismatch: {cond_padding_mask.shape[0]} vs {target_volume.shape[0]}"

    print("[SANITY] Training batch shapes OK:")
    print(f"  target_volume: {tuple(target_volume.shape)}")
    print(f"  cond_volumes: {tuple(cond_volumes.shape)}")
    print(f"  cond_ids: {tuple(cond_ids.shape)}")
    print(f"  cond_padding_mask: {tuple(cond_padding_mask.shape)}")


def main():
    parser = argparse.ArgumentParser(description="Train Latent Diffusion for Unified Missing Modality Imputation")
    parser.add_argument('--data_root', type=str, default='dataset/brats2021')
    parser.add_argument('--input_size', type=int, default=192)
    parser.add_argument('--depth_size', type=int, default=144)
    parser.add_argument('--batchsize', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=100000)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--train_lr', type=float, default=1e-4)
    parser.add_argument('--save_and_sample_every', type=int, default=1000)
    parser.add_argument('--validate_every', type=int, default=5000,
                        help='Run validation every N steps (0 to disable)')
    parser.add_argument('--val_num_cases', type=int, default=10,
                        help='Number of validation cases to evaluate each time')
    parser.add_argument('--results_folder', type=str, default='./results_latent')
    parser.add_argument('--ae_weights', type=str, default='',
                        help='Path to pretrained AutoencoderKL weights')
    parser.add_argument('--resume_milestone', type=str, default=None,
                        help='Milestone (e.g., "10", "latest_interrupt") to resume training from.')
    parser.add_argument('--scale_factor', type=float, default=0.0,
                        help='Latent scale factor. If 0, auto-compute from AE statistics.')
    parser.add_argument('--shift_factor', type=float, default=0.0,
                        help='Latent shift factor (mean). If scale_factor=0, this is also auto-computed.')

    # Pre-computed latents
    parser.add_argument('--use_precomputed', action='store_true',
                        help='Use pre-computed latent representations instead of encoding on-the-fly')
    parser.add_argument('--precomputed_dir', type=str, default='dataset/brats2021/latents_precomputed',
                        help='Directory containing pre-computed .pt latent files')
    parser.add_argument('--gradient_accumulate_every', type=int, default=8,
                        help='Number of gradient accumulation steps (reduce to 4 with precomputed latents)')

    # Dropout configs
    parser.add_argument('--modality_dropout_prob', type=float, default=0.5)
    parser.add_argument('--max_missing', type=int, default=2)
    parser.add_argument('--min_conditions', type=int, default=1)

    # AE configs
    parser.add_argument('--ae_spatial_dims', type=int, default=3)
    parser.add_argument('--ae_num_channels', type=str, default='32,64,64')
    parser.add_argument('--ae_latent_dim', type=int, default=4)

    args = parser.parse_args()
    ld = args.ae_latent_dim
    print(f"=== Unified Prompt-Guided Cross-Attention Training ===")
    print(f"Modalities: {ALL_MODALITIES}")
    print(f"Dropout prob={args.modality_dropout_prob}, max_missing={args.max_missing}, min_conditions={args.min_conditions}")
    print(f"Pre-computed latents: {'ENABLED' if args.use_precomputed else 'DISABLED'}")
    print(f"Gradient accumulation: {args.gradient_accumulate_every}")

    # 1. Dataset & Dataloader (train)
    if args.use_precomputed:
        print(f'Using pre-computed latents from: {args.precomputed_dir}')
        dataset, dataloader = build_precomputed_dataloader(
            latent_dir=args.precomputed_dir,
            data_root=args.data_root,
            batch_size=args.batchsize,
            num_workers=4,
            modality_dropout_prob=args.modality_dropout_prob,
            max_missing=args.max_missing,
            min_conditions=args.min_conditions,
            training=True,
            split='train',
        )
    else:
        dataset, dataloader = build_unified_dataloader(
            data_root=args.data_root,
            input_size=args.input_size,
            depth_size=args.depth_size,
            batch_size=args.batchsize,
            num_workers=4,
            modality_dropout_prob=args.modality_dropout_prob,
            max_missing=args.max_missing,
            min_conditions=args.min_conditions,
            training=True
        )

    # 1b. Validation dataset & dataloader (always pixel-space for proper metrics)
    val_dataloader = None
    if args.validate_every > 0:
        _, val_dataloader = build_unified_dataloader(
            data_root=args.data_root,
            input_size=args.input_size,
            depth_size=args.depth_size,
            batch_size=1,  # One case at a time to save VRAM
            num_workers=2,
            modality_dropout_prob=0.0,  # No dropout during validation
            max_missing=0,
            min_conditions=3,
            training=False,
            split='val',
        )
        print(f'Validation enabled: every {args.validate_every} steps, {args.val_num_cases} cases')

    # 2. AutoencoderKL
    ae_channels = [int(c) for c in args.ae_num_channels.split(',')]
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
    ).cuda()
    
    if args.ae_weights and os.path.exists(args.ae_weights):
        ckpt = torch.load(args.ae_weights, map_location='cuda')
        if isinstance(ckpt, dict) and 'autoencoder' in ckpt:
            autoencoder.load_state_dict(ckpt['autoencoder'])
        else:
            autoencoder.load_state_dict(ckpt)
        print(f"Loaded pretrained AutoencoderKL from {args.ae_weights}")

    # 3. Latent Dimensions
    downsample_factor = 2 ** (len(ae_channels) - 1)
    latent_size = args.input_size // downsample_factor
    latent_depth = args.depth_size // downsample_factor
    if args.input_size % downsample_factor != 0 or args.depth_size % downsample_factor != 0:
        raise ValueError(f"Input size/depth must be divisible by downsample factor {downsample_factor}")

    # Compute scale_factor and shift_factor from AE latent statistics
    if args.use_precomputed:
        # When using precomputed latents, scale/shift are already applied.
        # Load from the precomputed metadata or scale_factor.json
        sf_json = os.path.join(args.precomputed_dir, 'metadata.json')
        if os.path.exists(sf_json):
            with open(sf_json, 'r') as f:
                meta = json.load(f)
            scale_factor = meta['scale_factor']
            shift_factor = meta['shift_factor']
        elif args.scale_factor > 0:
            scale_factor = args.scale_factor
            shift_factor = args.shift_factor
        else:
            # Fallback: load from results_folder
            sf_path = os.path.join(args.results_folder, 'scale_factor.json')
            with open(sf_path, 'r') as f:
                sf_data = json.load(f)
            scale_factor = sf_data['scale_factor']
            shift_factor = sf_data['shift_factor']
        print(f"Using pre-computed latents with scale_factor: {scale_factor:.6f}, shift_factor: {shift_factor:.6f}")
    elif args.scale_factor > 0:
        scale_factor = args.scale_factor
        shift_factor = args.shift_factor
        print(f"Using user-specified scale_factor: {scale_factor:.6f}, shift_factor: {shift_factor:.6f}")
    else:
        print("Auto-computing scale_factor and shift_factor from AE latent statistics...")
        shift_factor, scale_factor = compute_scale_factor(autoencoder, dataloader, num_batches=50)
    
    # Save scale_factor and shift_factor for evaluation
    sf_path = os.path.join(args.results_folder, 'scale_factor.json')
    os.makedirs(args.results_folder, exist_ok=True)
    with open(sf_path, 'w') as f:
        json.dump({'shift_factor': shift_factor, 'scale_factor': scale_factor}, f, indent=4)
    print(f"shift_factor={shift_factor:.6f}, scale_factor={scale_factor:.6f} saved to {sf_path}")
    # 4. UNet Model
    unet = create_unified_model(
        image_size=latent_size,
        num_channels=160,             # 128 → 160 for more capacity (~1.95x)
        num_res_blocks=2,
        in_channels=ld,
        out_channels=ld,
        context_dim=256,              # 128 → 256 (richer context representation)
        use_fp16=False,
        attention_resolutions="12",   # Self-attention + cross-attention at bottleneck
        num_head_channels=64,
        use_mamba=False,
        use_gating=True,
        use_scale_shift_norm=True,    # FiLM conditioning in ResBlocks
    ).cuda()
    # 5. Diffusion
    diffusion = LatentGaussianDiffusion(
        denoise_fn=unet,
        autoencoder=autoencoder,
        latent_size=latent_size,
        latent_depth=latent_depth,
        scale_factor=scale_factor,
        shift_factor=shift_factor,
        context_proj_dim=256,   # 128 → 256 to match richer context
        snr_gamma=5.0,          # Enable Min-SNR-γ for balanced timestep weighting
        timestep_sampler='logit_normal',
        timestep_mean=0.0,
        timestep_std=1.0,
        image_size=args.input_size,
        depth_size=args.depth_size,
        channels=ld,
        timesteps=args.timesteps,
        loss_type='l2',
        with_condition=True,
    ).cuda()
    # 5b. Sanity check before training (only for pixel-space mode)
    if not args.use_precomputed:
        sanity_check_training_inputs(dataset, dataloader, args.input_size, args.depth_size)
    else:
        sample = next(iter(dataloader))
        tl = sample['target_latent']
        cl = sample['cond_latents']
        print(f"[SANITY] Pre-computed latent batch shapes OK:")
        print(f"  target_latent: {tuple(tl.shape)}")
        print(f"  cond_latents: {tuple(cl.shape)}")
        print(f"  cond_ids: {tuple(sample['cond_ids'].shape)}")
        print(f"  cond_padding_mask: {tuple(sample['cond_padding_mask'].shape)}")
        assert tl.shape[1] == ld, f"target latent channels must be {ld}, got {tl.shape[1]}"
        assert tl.shape[2] == latent_depth, f"target latent depth must be {latent_depth}, got {tl.shape[2]}"
        assert tl.shape[3] == latent_size, f"target latent H must be {latent_size}, got {tl.shape[3]}"

    # 6. Trainer
    trainer = UnifiedTrainer(
        modalities=list(ALL_MODALITIES),
        val_dataloader=val_dataloader,
        validate_every=args.validate_every,
        val_num_cases=args.val_num_cases,
        use_precomputed=args.use_precomputed,
        diffusion_model=diffusion,
        dataset=dataset,
        image_size=args.input_size,
        depth_size=args.depth_size,
        train_batch_size=args.batchsize,
        train_lr=args.train_lr,
        train_num_steps=args.epochs,
        gradient_accumulate_every=args.gradient_accumulate_every,
        fp16=False,
        save_and_sample_every=args.save_and_sample_every,
        results_folder=args.results_folder,
        with_condition=True,
        warmup_steps=2000,
        min_lr_ratio=0.01,
        ema_decay=0.9999,
        update_ema_every=1,
        step_start_ema=100,           
        weight_decay=1e-4,
        max_grad_norm=1.0,
    )
    def cycle(dl):
        while True:
            for data in dl:
                yield data
    trainer.dl = cycle(dataloader)
    # 7. Train
    if args.resume_milestone is None:
        import glob
        import re
        model_dir = os.path.join(args.results_folder, 'model')
        if os.path.exists(model_dir):
            ckpt_files = glob.glob(os.path.join(model_dir, 'model-*.pt'))
            milestones = []
            for f in ckpt_files:
                match = re.search(r'model-(\d+|latest_interrupt)\.pt', os.path.basename(f))
                if match:
                    val = match.group(1)
                    if val != 'latest_interrupt':
                        milestones.append(int(val))
            if milestones:
                args.resume_milestone = str(max(milestones))
            elif os.path.exists(os.path.join(model_dir, 'model-latest_interrupt.pt')):
                args.resume_milestone = 'latest_interrupt'
            elif os.path.exists(os.path.join(model_dir, 'model-best_val.pt')):
                args.resume_milestone = 'best_val'
    if args.resume_milestone is not None:
        try:
            trainer.load(args.resume_milestone)
            print(f"Resumed from milestone {args.resume_milestone}, starting at step {trainer.step}")
            for pg in trainer.opt.param_groups:
                pg['lr'] = args.train_lr
            if trainer.scheduler is not None:
                for _ in range(trainer.step):
                    trainer.scheduler.step()
            print(f"  Optimizer LR overridden to {args.train_lr}")
        except Exception as e:
            print(f"Failed to load milestone {args.resume_milestone}: {e}")
    trainer.train()

if __name__ == '__main__':
    main()
