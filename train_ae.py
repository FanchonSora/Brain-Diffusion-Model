# -*- coding:utf-8 -*-
"""
Train AutoencoderKL on BraTS 3D MRI volumes.
Each modality volume is treated as a single-channel 3D image.
The AE learns to reconstruct individual modality volumes.
After training, the AE will be frozen and used as the encoder/decoder
for the Latent Diffusion Model.
"""
import os
import argparse
import time
import datetime
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
from glob import glob

import nibabel as nib
import torchio as tio
from generative.networks.nets import AutoencoderKL
from generative.losses import PatchAdversarialLoss, PerceptualLoss
from generative.networks.nets import PatchDiscriminator

import warnings
warnings.filterwarnings("ignore", category=UserWarning)


class NiftiSingleModalityDataset(Dataset):
    """
    Load all modality volumes as independent single-channel 3D samples.
    This gives the AE maximum data diversity for learning general MRI features.
    """
    def __init__(
        self,
        data_root: str,
        modalities=('t1', 't1ce', 't2', 'flair'),
        input_size: int = 192,
        depth_size: int = 144,
        normalize: bool = True,
        percentile_range=(0.5, 99.5),
        case_list=None,
    ):
        self.data_root = data_root
        self.input_size = input_size
        self.depth_size = depth_size
        self.normalize = normalize
        self.percentile_range = percentile_range

        self.samples = []  # list of (modality_folder, case_name)
        for mod in modalities:
            mod_dir = os.path.join(data_root, mod)
            if not os.path.isdir(mod_dir):
                print(f"[WARN] Modality folder not found, skipping: {mod_dir}")
                continue
            if case_list is not None:
                files = sorted(case_list)
            else:
                files = sorted([os.path.basename(p) for p in glob(os.path.join(mod_dir, '*.nii.gz'))])
            for f in files:
                fpath = os.path.join(mod_dir, f)
                if os.path.exists(fpath):
                    self.samples.append(fpath)

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in {data_root}")
        print(f"[AE Dataset] Total samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def read_image(self, file_path):
        try:
            return nib.load(file_path).get_fdata(dtype=np.float32)
        except (EOFError, OSError) as e:
            print(f'[WARN] Corrupted file {file_path}: {e}')
            return None

    def resize_img(self, img):
        if img.shape != (self.input_size, self.input_size, self.depth_size):
            img_tio = tio.ScalarImage(tensor=img[np.newaxis, ...])
            img = np.asarray(
                tio.Resize((self.input_size, self.input_size, self.depth_size))(img_tio)
            )[0]
        return img.astype(np.float32)

    def normalize_img(self, img):
        img = img.astype(np.float32)
        mask = img > 0
        if not np.any(mask):
            return np.zeros_like(img, dtype=np.float32)
        vals = img[mask]
        lo = float(np.percentile(vals, self.percentile_range[0]))
        hi = float(np.percentile(vals, self.percentile_range[1]))
        img = np.clip(img, lo, hi)
        if hi > lo:
            img = (img - lo) / (hi - lo)
        else:
            img = np.zeros_like(img, dtype=np.float32)
        # Scale to [-1, 1]
        img = img * 2.0 - 1.0
        return img.astype(np.float32)

    def __getitem__(self, idx):
        fpath = self.samples[idx]
        img = self.read_image(fpath)
        if img is None:
            return self.__getitem__((idx + 1) % len(self))
        img = self.resize_img(img)
        if self.normalize:
            img = self.normalize_img(img)
        # [D, H, W] -> [1, D, H, W]
        tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
        # Permute to [1, D, H, W] — already correct for 3D conv (C, D, H, W)
        return tensor


def main():
    parser = argparse.ArgumentParser(description="Train 3D AutoencoderKL for BraTS MRI")
    parser.add_argument('--data_root', type=str, default='dataset/brats2021')
    parser.add_argument('--input_size', type=int, default=192)
    parser.add_argument('--depth_size', type=int, default=144)
    parser.add_argument('--batchsize', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr_d', type=float, default=5e-4)
    parser.add_argument('--kl_weight', type=float, default=1e-6,
                        help='Weight for KL divergence loss')
    parser.add_argument('--adv_weight', type=float, default=0.01,
                        help='Weight for adversarial loss (0 to disable)')
    parser.add_argument('--perceptual_weight', type=float, default=0.001,
                        help='Weight for perceptual loss (0 to disable)')
    parser.add_argument('--save_every', type=int, default=5,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--results_folder', type=str, default='./results_ae')
    parser.add_argument('--resume', type=str, default='',
                        help='Path to AE checkpoint to resume from')
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--split_json', type=str, default='splits/brats_split_8_1_1.json')

    # AE architecture
    parser.add_argument('--ae_num_channels', type=str, default='32,64,64')
    parser.add_argument('--ae_latent_dim', type=int, default=4)

    args = parser.parse_args()

    os.makedirs(args.results_folder, exist_ok=True)
    os.makedirs(f"{args.results_folder}/checkpoints", exist_ok=True)
    os.makedirs(f"{args.results_folder}/samples", exist_ok=True)

    # Log
    now = datetime.datetime.now().strftime("%y-%m-%dT%H%M%S")
    log_dir = os.path.join(".logs", f"ae_{now}")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    # Dataset
    from dataset_brats import make_split_case_lists
    train_cases, val_cases, _ = make_split_case_lists(
        args.data_root, split_json_path=args.split_json
    )

    train_ds = NiftiSingleModalityDataset(
        data_root=args.data_root,
        input_size=args.input_size,
        depth_size=args.depth_size,
        case_list=train_cases,
    )
    train_dl = DataLoader(
        train_ds, batch_size=args.batchsize, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Model
    ae_channels = [int(c) for c in args.ae_num_channels.split(',')]
    autoencoder = AutoencoderKL(
        spatial_dims=3,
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

    # Discriminator (optional, for adversarial training)
    discriminator = None
    disc_optimizer = None
    adv_loss_fn = None
    if args.adv_weight > 0:
        discriminator = PatchDiscriminator(
            spatial_dims=3,
            num_layers_d=3,
            num_channels=32,
            in_channels=1,
            out_channels=1,
        ).cuda()
        disc_optimizer = Adam(discriminator.parameters(), lr=args.lr_d)
        adv_loss_fn = PatchAdversarialLoss(criterion="least_squares")

    # Perceptual loss (optional)
    perceptual_loss_fn = None
    if args.perceptual_weight > 0:
        try:
            perceptual_loss_fn = PerceptualLoss(
                spatial_dims=3,
                network_type="squeeze",
            ).cuda()
        except Exception as e:
            print(f"[WARN] Could not initialize PerceptualLoss: {e}. Disabling perceptual loss.")
            args.perceptual_weight = 0.0

    # Optimizer
    optimizer = Adam(autoencoder.parameters(), lr=args.lr)

    # Resume
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location='cuda')
        if isinstance(ckpt, dict) and 'autoencoder' in ckpt:
            autoencoder.load_state_dict(ckpt['autoencoder'])
            if 'optimizer' in ckpt:
                optimizer.load_state_dict(ckpt['optimizer'])
            if 'epoch' in ckpt:
                start_epoch = ckpt['epoch'] + 1
            if discriminator is not None and 'discriminator' in ckpt:
                discriminator.load_state_dict(ckpt['discriminator'])
            if disc_optimizer is not None and 'disc_optimizer' in ckpt:
                disc_optimizer.load_state_dict(ckpt['disc_optimizer'])
            print(f"Resumed from epoch {start_epoch}")
        else:
            autoencoder.load_state_dict(ckpt)
            print(f"Loaded raw weights from {args.resume}")

    # Training
    global_step = start_epoch * len(train_dl)
    print(f"Starting AE training from epoch {start_epoch}")
    print(f"Dataset size: {len(train_ds)}, Batches/epoch: {len(train_dl)}")
    print(f"AE channels: {ae_channels}, latent_dim: {args.ae_latent_dim}")

    for epoch in range(start_epoch, args.epochs):
        autoencoder.train()
        if discriminator is not None:
            discriminator.train()

        epoch_recon_loss = 0.0
        epoch_kl_loss = 0.0
        epoch_total_loss = 0.0
        t0 = time.time()

        for batch_idx, x in enumerate(train_dl):
            x = x.cuda()  # [B, 1, D, H, W]

            # ---- AE Forward ----
            reconstruction, z_mu, z_sigma = autoencoder(x)
            recon_loss = F.l1_loss(reconstruction, x)

            # KL divergence
            kl_loss = 0.5 * torch.mean(z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2) + 1e-8) - 1)

            total_loss = recon_loss + args.kl_weight * kl_loss

            # Perceptual loss
            if perceptual_loss_fn is not None and args.perceptual_weight > 0:
                p_loss = perceptual_loss_fn(reconstruction, x)
                total_loss += args.perceptual_weight * p_loss

            # Adversarial loss (generator side)
            if discriminator is not None and args.adv_weight > 0:
                logits_fake = discriminator(reconstruction)
                g_loss = adv_loss_fn(logits_fake, target_is_real=True, for_discriminator=False)
                total_loss += args.adv_weight * g_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            # ---- Discriminator step ----
            if discriminator is not None and args.adv_weight > 0:
                disc_optimizer.zero_grad()
                logits_fake = discriminator(reconstruction.detach())
                d_loss_fake = adv_loss_fn(logits_fake, target_is_real=False, for_discriminator=True)
                logits_real = discriminator(x)
                d_loss_real = adv_loss_fn(logits_real, target_is_real=True, for_discriminator=True)
                d_loss = 0.5 * (d_loss_fake + d_loss_real)
                d_loss.backward()
                disc_optimizer.step()

            epoch_recon_loss += recon_loss.item()
            epoch_kl_loss += kl_loss.item()
            epoch_total_loss += total_loss.item()

            writer.add_scalar("ae/recon_loss", recon_loss.item(), global_step)
            writer.add_scalar("ae/kl_loss", kl_loss.item(), global_step)
            writer.add_scalar("ae/total_loss", total_loss.item(), global_step)

            if batch_idx % 50 == 0:
                print(f"Epoch {epoch} [{batch_idx}/{len(train_dl)}] "
                      f"recon={recon_loss.item():.4f} kl={kl_loss.item():.4f} total={total_loss.item():.4f}")

            global_step += 1

        avg_recon = epoch_recon_loss / len(train_dl)
        avg_kl = epoch_kl_loss / len(train_dl)
        avg_total = epoch_total_loss / len(train_dl)
        elapsed = time.time() - t0

        print(f"Epoch {epoch} done in {elapsed:.1f}s — avg recon={avg_recon:.4f}, kl={avg_kl:.4f}, total={avg_total:.4f}")

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            ckpt = {
                'epoch': epoch,
                'autoencoder': autoencoder.state_dict(),
                'optimizer': optimizer.state_dict(),
            }
            if discriminator is not None:
                ckpt['discriminator'] = discriminator.state_dict()
            if disc_optimizer is not None:
                ckpt['disc_optimizer'] = disc_optimizer.state_dict()

            save_path = f"{args.results_folder}/checkpoints/ae_epoch_{epoch:04d}.pt"
            torch.save(ckpt, save_path)
            print(f"Saved checkpoint: {save_path}")

            # Also save as latest
            torch.save(ckpt, f"{args.results_folder}/checkpoints/ae_latest.pt")

    writer.close()
    print("AutoencoderKL training completed!")
    print(f"Final weights saved to: {args.results_folder}/checkpoints/ae_latest.pt")


if __name__ == '__main__':
    main()
