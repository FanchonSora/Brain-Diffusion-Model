import os
import argparse
import torch
from pathlib import Path
import numpy as np
from tqdm import tqdm
import time
from functools import partial
import nibabel as nib
import json

from generative.networks.nets import AutoencoderKL
from dataset_unified_latent import build_unified_dataloader, ALL_MODALITIES, MODALITY_TO_ID
from diffusion_model.latent_trainer import LatentGaussianDiffusion
from diffusion_model.unet_brats import create_unified_model
from diffusion_model.trainer_brats import Trainer, loss_backwards

class UnifiedTrainer(Trainer):
    """
    Trainer for Prompt-Guided Adaptive Cross-Attention model.
    """
    def __init__(self, modalities, *args, **kwargs):
        self.modalities = modalities
        super().__init__(*args, **kwargs)

        # Create output folders for all modalities
        for mod in self.modalities:
            os.makedirs(f"{self.results_folder}/{mod}", exist_ok=True)

    def train(self):
        backwards = partial(loss_backwards, self.fp16)
        start_time = time.time()
        
        # Logging structure for missing conditions
        missing_case_stats = {
            "0_dropped": 0,
            "1_dropped": 0,
            "2_dropped": 0,
        }

        try:
            while self.step < self.train_num_steps:
                accumulated_loss = []
                for i in range(self.gradient_accumulate_every):
                    data = next(self.dl)
                    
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
                    loss = loss.sum() / self.batch_size
                    print(f'{self.step}: {loss.item()}')
                    backwards(loss / self.gradient_accumulate_every, self.opt)
                    accumulated_loss.append(loss.item())
                    
                average_loss = np.mean(accumulated_loss)
                self.writer.add_scalar("training_loss", average_loss, self.step)
                self.opt.step()
                self.opt.zero_grad()
                
                if self.step % self.update_ema_every == 0:
                    self.step_ema()
                    
                if self.step != 0 and self.step % self.save_and_sample_every == 0:
                    milestone = self.step // self.save_and_sample_every
                    
                    # Sample conditions from dataloader
                    val_data = next(self.dl)
                    
                    # For sampling, we need to pick a target. We can iterate through modalities and generate each.
                    ref = nib.load("reference_brats.nii.gz") if os.path.exists("reference_brats.nii.gz") else None
                    affine = ref.affine if ref else np.eye(4)
                    
                    # Use the first sample in the batch
                    cond_volumes = val_data['cond_volumes'][0:1].cuda()
                    cond_ids = val_data['cond_ids'][0:1].cuda()
                    cond_padding_mask = val_data['cond_padding_mask'][0:1].cuda()
                    
                    for mod_idx, mod in enumerate(self.modalities):
                        # For visualization, generate each modality given the conditions
                        tgt_id = torch.tensor([mod_idx], dtype=torch.long, device="cuda")
                        
                        img = self.ema_model.sample(
                            batch_size=1,
                            target_id=tgt_id,
                            cond_volumes=cond_volumes,
                            cond_ids=cond_ids,
                            cond_padding_mask=cond_padding_mask,
                        )
                        
                        img = torch.squeeze(img)
                        img = img.cpu().numpy()
                        img = img.reshape([self.image_size, self.image_size, self.depth_size])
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

def main():
    parser = argparse.ArgumentParser(description="Train Latent Diffusion for Unified Missing Modality Imputation")
    parser.add_argument('--data_root', type=str, default='dataset/brats2021')
    parser.add_argument('--input_size', type=int, default=192)
    parser.add_argument('--depth_size', type=int, default=144)
    parser.add_argument('--batchsize', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=100000)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--train_lr', type=float, default=2e-5)
    parser.add_argument('--save_and_sample_every', type=int, default=1000)
    parser.add_argument('--results_folder', type=str, default='./results_latent')
    parser.add_argument('--ae_weights', type=str, default='',
                        help='Path to pretrained AutoencoderKL weights')
    parser.add_argument('--resume_milestone', type=str, default=None,
                        help='Milestone (e.g., "10", "latest_interrupt") to resume training from.')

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

    # 1. Dataset & Dataloader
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

    # 4. UNet Model
    unet = create_unified_model(
        image_size=latent_size,
        num_channels=64,
        num_res_blocks=2,
        in_channels=ld,       # Single target modality
        out_channels=ld,
        context_dim=ld,       # Cross-attention context
        use_fp16=False,
    ).cuda()

    # 5. Diffusion
    diffusion = LatentGaussianDiffusion(
        denoise_fn=unet,
        autoencoder=autoencoder,
        latent_size=latent_size,
        latent_depth=latent_depth,
        scale_factor=1.0,
        image_size=args.input_size,
        depth_size=args.depth_size,
        channels=ld,  # Operating on single modality
        timesteps=args.timesteps,
        loss_type='l1',
        with_condition=True,
    ).cuda()

    # 6. Trainer
    trainer = UnifiedTrainer(
        modalities=list(ALL_MODALITIES),
        diffusion_model=diffusion,
        dataset=dataset,
        image_size=args.input_size,
        depth_size=args.depth_size,
        train_batch_size=args.batchsize,
        train_lr=args.train_lr,
        train_num_steps=args.epochs,
        gradient_accumulate_every=2, # For VRAM limitations
        fp16=False,
        save_and_sample_every=args.save_and_sample_every,
        results_folder=args.results_folder,
        with_condition=True,
    )
    def cycle(dl):
        while True:
            for data in dl:
                yield data
    trainer.dl = cycle(dataloader)

    # 7. Train
    if args.resume_milestone is not None:
        try:
            trainer.load(args.resume_milestone)
            print(f"Resumed from milestone {args.resume_milestone}, starting at step {trainer.step}")
        except Exception as e:
            print(f"Failed to load milestone {args.resume_milestone}: {e}")
            
    trainer.train()

if __name__ == '__main__':
    main()
