# -*- coding:utf-8 -*-
from diffusion_model.trainer_brats import GaussianDiffusion
from diffusion_model.unet_brats import create_model
from dataset_brats import NiftiPairImageGenerator3to1
from torchvision.transforms import Compose, Lambda
import nibabel as nib
import torch
import argparse
import os
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--data_root', type=str, default='dataset')
parser.add_argument('--cond_modalities', type=str, default='t1,t1ce,t2')
parser.add_argument('--target_modality', type=str, default='flair')
parser.add_argument('--input_size', type=int, default=64)
parser.add_argument('--depth_size', type=int, default=144)
parser.add_argument('--num_channels', type=int, default=64)
parser.add_argument('--num_res_blocks', type=int, default=2)
parser.add_argument('--num_samples', type=int, default=1)
parser.add_argument('--timesteps', type=int, default=1000)
parser.add_argument('--weightfile', type=str, required=True)
parser.add_argument('--output_folder', type=str, default='exports_3to1')
args = parser.parse_args()

cond_modalities = [m.strip() for m in args.cond_modalities.split(',') if m.strip()]
assert len(cond_modalities) == 3
assert args.target_modality not in cond_modalities

transform = Compose([
    Lambda(lambda t: torch.tensor(t, dtype=torch.float32)),
    Lambda(lambda t: t.permute(3, 2, 0, 1).contiguous()),
])

dataset = NiftiPairImageGenerator3to1(
    data_root=args.data_root,
    cond_modalities=cond_modalities,
    target_modality=args.target_modality,
    input_size=args.input_size,
    depth_size=args.depth_size,
    transform=transform,
    target_transform=None,
    normalize=True,
)

model = create_model(
    args.input_size,
    args.num_channels,
    args.num_res_blocks,
    in_channels=len(cond_modalities) + 1,
    out_channels=1,
).cuda()

diffusion = GaussianDiffusion(
    model,
    image_size=args.input_size,
    depth_size=args.depth_size,
    timesteps=args.timesteps,
    loss_type='l1',
    with_condition=True,
    channels=1,
).cuda()

ckpt = torch.load(args.weightfile, map_location='cuda')
if 'ema' in ckpt:
    diffusion.load_state_dict(ckpt['ema'], strict=False)
elif 'model' in ckpt:
    diffusion.load_state_dict(ckpt['ema'], strict=False)
else:
    diffusion.load_state_dict(ckpt, strict=False)

os.makedirs(args.output_folder, exist_ok=True)
for i in range(min(len(dataset), args.num_samples)):
    sample = dataset[i]
    cond = sample['input'].unsqueeze(0).cuda()

    with torch.no_grad():
        gen = diffusion.sample(batch_size=1, condition_tensors=cond)

    out = gen[0, 0].cpu().numpy()
    out = np.clip((out + 1.0) / 2.0, 0.0, 1.0)
    out = out.transpose(1, 2, 0)
    nifti_img = nib.Nifti1Image(out.astype(np.float32), affine=np.eye(4))
    nib.save(nifti_img, os.path.join(args.output_folder, f'output_{i:04d}_{args.target_modality}.nii.gz'))
    print('Saved', i, '->', args.output_folder)

print('Done.')
