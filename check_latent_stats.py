"""
Quick script to check latent space statistics from the trained AutoencoderKL.
This determines the correct scale_factor for the latent diffusion model.
"""
import torch
import numpy as np
from generative.networks.nets import AutoencoderKL
from dataset_unified_latent import build_unified_dataloader

def main():
    # Build AE with same config as training
    ae = AutoencoderKL(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        num_channels=[32, 64, 64],
        latent_channels=4,
        num_res_blocks=2,
        norm_num_groups=32,
        attention_levels=(False, False, False),
        with_encoder_nonlocal_attn=False,
        with_decoder_nonlocal_attn=False,
    ).cuda()

    ckpt = torch.load('results_ae/checkpoints/ae_latest.pt', map_location='cuda')
    if isinstance(ckpt, dict) and 'autoencoder' in ckpt:
        ae.load_state_dict(ckpt['autoencoder'])
    else:
        ae.load_state_dict(ckpt)
    ae.eval()
    print("AutoencoderKL loaded successfully.\n")

    # Build dataloader
    _, dl = build_unified_dataloader(
        data_root='dataset/brats2021',
        batch_size=1,
        num_workers=2,
        training=True,
    )

    # Collect statistics over N batches
    N = 50
    all_means = []
    all_stds = []
    all_mins = []
    all_maxs = []
    all_abs_means = []

    print(f"Collecting latent statistics over {N} batches...\n")
    with torch.no_grad():
        for i, batch in enumerate(dl):
            if i >= N:
                break
            target = batch['target_volume'].cuda()  # [B, 1, H, W, D]

            # Encode
            if hasattr(ae, 'encode_stage_2_inputs'):
                z = ae.encode_stage_2_inputs(target)
            else:
                z_mu, z_sigma = ae.encode(target)
                z = z_mu

            mean_val = z.mean().item()
            std_val = z.std().item()
            min_val = z.min().item()
            max_val = z.max().item()
            abs_mean = z.abs().mean().item()

            all_means.append(mean_val)
            all_stds.append(std_val)
            all_mins.append(min_val)
            all_maxs.append(max_val)
            all_abs_means.append(abs_mean)

            if i % 10 == 0:
                print(f"  Batch {i:3d}: mean={mean_val:+.4f}, std={std_val:.4f}, "
                      f"min={min_val:+.4f}, max={max_val:+.4f}, shape={list(z.shape)}")

    # Summary
    avg_mean = np.mean(all_means)
    avg_std = np.mean(all_stds)
    avg_min = np.mean(all_mins)
    avg_max = np.mean(all_maxs)
    avg_abs_mean = np.mean(all_abs_means)

    print(f"\n{'='*60}")
    print(f"LATENT SPACE STATISTICS (over {N} batches)")
    print(f"{'='*60}")
    print(f"  Average mean:     {avg_mean:+.6f}")
    print(f"  Average std:      {avg_std:.6f}")
    print(f"  Average |mean|:   {avg_abs_mean:.6f}")
    print(f"  Average min:      {avg_min:+.6f}")
    print(f"  Average max:      {avg_max:+.6f}")
    print(f"{'='*60}")

    recommended_scale = 1.0 / avg_std
    print(f"\n  Current scale_factor:      1.0")
    print(f"  Recommended scale_factor:  {recommended_scale:.6f}")
    print(f"  (= 1.0 / avg_std = 1.0 / {avg_std:.6f})")

    if avg_std > 1.5:
        print(f"\n  ⚠️  WARNING: Latent std ({avg_std:.4f}) is MUCH larger than 1.0!")
        print(f"  This is very likely the cause of poor PSNR/SSIM metrics.")
        print(f"  The cosine noise schedule is designed for data with std ≈ 1.0.")
        print(f"  With scale_factor=1.0, the diffusion process is severely mismatched.")
    elif avg_std > 1.1:
        print(f"\n  ⚠️  Latent std ({avg_std:.4f}) is moderately larger than 1.0.")
        print(f"  Rescaling could improve results.")
    else:
        print(f"\n  ✅ Latent std ({avg_std:.4f}) is close to 1.0.")
        print(f"  scale_factor=1.0 may be acceptable, but check other issues.")

    # Also check: does AE reconstruct well?
    print(f"\n{'='*60}")
    print(f"AE RECONSTRUCTION QUALITY CHECK")
    print(f"{'='*60}")
    with torch.no_grad():
        batch = next(iter(dl))
        target = batch['target_volume'].cuda()
        recon, _, _ = ae(target)
        recon_mae = (recon - target).abs().mean().item()
        recon_mse = ((recon - target) ** 2).mean().item()
        print(f"  AE Recon MAE:  {recon_mae:.6f}")
        print(f"  AE Recon MSE:  {recon_mse:.6f}")
        if recon_mae > 0.1:
            print(f"  ⚠️  AE reconstruction is poor! MAE > 0.1")
            print(f"  The autoencoder itself may need more training.")
        else:
            print(f"  ✅ AE reconstruction looks reasonable.")

if __name__ == '__main__':
    main()
