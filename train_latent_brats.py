import os
import argparse
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Lambda
import monai
from generative.networks.nets import AutoencoderKL
from dataset_latent import NiftiUnifiedCrossSynthesisDataset, ALL_MODALITIES, make_split_case_lists
from diffusion_model.latent_trainer import LatentGaussianDiffusion
from diffusion_model.unet_brats import create_model
from diffusion_model.trainer_brats import Trainer
import nibabel as nib
import numpy as np
from tqdm import tqdm
import time
from functools import partial
from diffusion_model.trainer_brats import loss_backwards

class UnifiedTrainer(Trainer):
    """
    Trainer for unified missing-modality imputation.
    All 4 modalities are both input and output.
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
        while self.step < self.train_num_steps:
            accumulated_loss = []
            for i in range(self.gradient_accumulate_every):
                data = next(self.dl)
                all_volumes = data['all_volumes'].cuda()        # [B, 4, D, H, W]
                masked_volumes = data['masked_volumes'].cuda()   # [B, 4, D, H, W]
                avail_mask = data['avail_mask'].cuda()           # [B, 4]
                loss = self.model(
                    all_volumes,
                    condition_tensors=masked_volumes,
                    avail_mask=avail_mask,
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
                # Sample with a random masked condition from the dataset
                cond_data = self.ds.sample_conditions(batch_size=1)
                all_images = self.ema_model.sample(
                    batch_size=1,
                    condition_tensors=cond_data['masked_volumes'],
                    avail_mask=cond_data['avail_mask'],
                )
                # Save generated modalities
                ref = nib.load("reference_brats.nii.gz") if os.path.exists("reference_brats.nii.gz") else None
                affine = ref.affine if ref else np.eye(4)
                for mod_idx, mod in enumerate(self.modalities):
                    img = all_images[:, mod_idx, ...]
                    img = torch.squeeze(img)
                    img = img.transpose(2, 0).cpu().numpy()
                    img = img.reshape([self.image_size, self.image_size, self.depth_size])
                    nifti_img = nib.Nifti1Image(img, affine=affine)
                    nib.save(nifti_img, str(self.results_folder / f'{mod}/sample-{milestone}.nii.gz'))
                self.save(milestone)
            self.step += 1
        print('training completed')
        self.writer.close()

def build_volume_transform():
    return Compose([
        Lambda(lambda t: torch.tensor(t, dtype=torch.float32)),
        Lambda(lambda t: t.permute(3, 2, 0, 1).contiguous()),
    ])

def main():
    parser = argparse.ArgumentParser(description="Train Latent Diffusion for Unified Missing Modality Imputation")
    parser.add_argument('--data_root', type=str, default='dataset/brats2021')
    parser.add_argument('--input_size', type=int, default=192)
    parser.add_argument('--depth_size', type=int, default=144)
    parser.add_argument('--batchsize', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=100000)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--train_lr', type=float, default=2e-5)
    parser.add_argument('--save_and_sample_every', type=int, default=1000)
    parser.add_argument('--results_folder', type=str, default='./results_latent')
    parser.add_argument('--ae_weights', type=str, default='',
                        help='Path to pretrained AutoencoderKL weights (checkpoint or raw state_dict)')

    # Dropout configs
    parser.add_argument('--modality_dropout_prob', type=float, default=0.5,
                        help='Probability of dropping modalities in each sample')
    parser.add_argument('--max_missing', type=int, default=2,
                        help='Maximum number of modalities to drop per sample')
    parser.add_argument('--min_available', type=int, default=1,
                        help='Minimum number of modalities that must remain available')

    # AE configs
    parser.add_argument('--latent_channels', type=int, default=4)
    parser.add_argument('--ae_spatial_dims', type=int, default=3)
    parser.add_argument('--ae_num_channels', type=str, default='32,64,64')
    parser.add_argument('--ae_latent_dim', type=int, default=4)

    args = parser.parse_args()
    num_modalities = len(ALL_MODALITIES)  # 4
    ld = args.ae_latent_dim               # latent_dim per modality
    print(f"=== Unified Missing Modality Imputation ===")
    print(f"Modalities: {ALL_MODALITIES}")
    print(f"Dropout prob={args.modality_dropout_prob}, max_missing={args.max_missing}, min_available={args.min_available}")

    # ----------------------------------------------------------------
    # 1. Dataset
    # ----------------------------------------------------------------
    train_cases, _, _ = make_split_case_lists(
        args.data_root, split_json_path='splits/brats_split_8_1_1.json'
    )
    dataset = NiftiUnifiedCrossSynthesisDataset(
        data_root=args.data_root,
        modalities=ALL_MODALITIES,
        input_size=args.input_size,
        depth_size=args.depth_size,
        transform=build_volume_transform(),
        case_list=train_cases,
        modality_dropout_prob=args.modality_dropout_prob,
        max_missing=args.max_missing,
        min_available=args.min_available,
        training=True,
    )

    # ----------------------------------------------------------------
    # 2. AutoencoderKL (frozen)
    # ----------------------------------------------------------------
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
    else:
        print("WARNING: No pretrained AE weights provided!")

    # ----------------------------------------------------------------
    # 3. Determine latent spatial dimensions
    # ----------------------------------------------------------------
    downsample_factor = 2 ** (len(ae_channels) - 1)
    latent_size = args.input_size // downsample_factor
    latent_depth = args.depth_size // downsample_factor
    print(f"Latent spatial: {latent_size}x{latent_size}, depth: {latent_depth}")

    # ----------------------------------------------------------------
    # 4. UNet
    # ----------------------------------------------------------------
    # UNet input channels breakdown:
    #   - noisy target latent : num_modalities * latent_dim  (4*4 = 16)
    #   - condition latent    : num_modalities * latent_dim  (4*4 = 16)
    #   - availability mask   : num_modalities               (4)
    #   Total = 36
    target_latent_ch = ld * num_modalities       # 16
    cond_latent_ch   = ld * num_modalities       # 16
    mask_ch          = num_modalities            # 4
    in_channels  = target_latent_ch + cond_latent_ch + mask_ch   # 36
    out_channels = target_latent_ch                               # 16
    print(f"UNet: in_channels={in_channels}, out_channels={out_channels}")
    unet = create_model(
        image_size=latent_size,
        num_channels=64,
        num_res_blocks=2,
        in_channels=in_channels,
        out_channels=out_channels,
        use_fp16=False,
    ).cuda()

    # ----------------------------------------------------------------
    # 5. Latent Diffusion
    # ----------------------------------------------------------------
    diffusion = LatentGaussianDiffusion(
        denoise_fn=unet,
        autoencoder=autoencoder,
        latent_size=latent_size,
        latent_depth=latent_depth,
        scale_factor=1.0,
        image_size=args.input_size,
        depth_size=args.depth_size,
        channels=target_latent_ch,   # diffusion operates on all 4 modalities' latents
        timesteps=args.timesteps,
        loss_type='l1',
        with_condition=True,
    ).cuda()

    # ----------------------------------------------------------------
    # 6. Trainer
    # ----------------------------------------------------------------
    trainer = UnifiedTrainer(
        modalities=list(ALL_MODALITIES),
        diffusion_model=diffusion,
        dataset=dataset,
        train_batch_size=args.batchsize,
        train_lr=args.train_lr,
        train_num_steps=args.epochs,
        gradient_accumulate_every=2,
        ema_decay=0.995,
        fp16=False,
        save_and_sample_every=args.save_and_sample_every,
        results_folder=args.results_folder,
        with_condition=True,
    )

    # ----------------------------------------------------------------
    # 7. Train
    # ----------------------------------------------------------------
    trainer.train()


if __name__ == '__main__':
    main()
