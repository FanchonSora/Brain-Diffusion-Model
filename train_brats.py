# -*- coding:utf-8 -*-
import argparse
import os
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Lambda

from dataset_brats import (
    NiftiPairImageGenerator,
    NiftiPairImageGenerator3to1,
    make_split_case_lists,
)
from diffusion_model.trainer_brats import GaussianDiffusion, Trainer
from diffusion_model.unet_brats import create_model

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'


def build_volume_transform():
    return Compose([
        Lambda(lambda t: torch.tensor(t, dtype=torch.float32)),
        Lambda(lambda t: t.permute(3, 2, 0, 1).contiguous()),
    ])


def find_latest_checkpoint(results_folder):
    """
    Tìm checkpoint milestone mới nhất trong:
        <results_folder>/model/model-*.pt
    Bỏ qua model-best.pt và model_brats.pt
    """
    model_dir = Path(results_folder) / 'model'
    if not model_dir.exists():
        return ''

    ckpts = []
    for p in model_dir.glob('model-*.pt'):
        m = re.search(r'model-(\d+)\.pt$', p.name)
        if m:
            ckpts.append((int(m.group(1)), str(p)))

    if not ckpts:
        return ''

    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def maybe_resume_trainer(trainer, resume_weight):
    """
    2 kiểu:
    1) Nếu là model-<milestone>.pt trong đúng results_folder hiện tại:
       -> trainer.load(milestone) để restore step/model/ema/opt/...
    2) Nếu là file weight khác:
       -> load weight-only
    """
    if not resume_weight:
        print('No resume weight specified. Training from scratch.')
        return

    device = trainer.device

    try:
        resume_weight = str(resume_weight)
        basename = os.path.basename(resume_weight)

        m = re.search(r'model-(\d+)\.pt$', basename)
        if m and os.path.exists(resume_weight):
            milestone = int(m.group(1))
            ckpt_folder = os.path.dirname(os.path.dirname(os.path.abspath(resume_weight)))
            trainer_folder = os.path.abspath(str(trainer.results_folder))

            if ckpt_folder == trainer_folder:
                trainer.load(milestone)
                print(f'Resumed full trainer state from milestone {milestone}: {resume_weight}')
                return

        weight = torch.load(resume_weight, map_location=device)

        if isinstance(weight, dict) and 'ema' in weight:
            trainer.model.load_state_dict(weight['ema'], strict=False)
            trainer.ema_model.load_state_dict(weight['ema'], strict=False)
            print(f'Loaded EMA weights only from: {resume_weight}')
        elif isinstance(weight, dict) and 'model' in weight:
            trainer.model.load_state_dict(weight['model'], strict=False)
            trainer.ema_model.load_state_dict(weight.get('ema', weight['model']), strict=False)
            print(f'Loaded model weights only from: {resume_weight}')
        else:
            trainer.model.load_state_dict(weight, strict=False)
            trainer.ema_model.load_state_dict(weight, strict=False)
            print(f'Loaded raw weights only from: {resume_weight}')

    except FileNotFoundError:
        print(f'Resume weight not found: {resume_weight}. Training from scratch.')
    except RuntimeError as e:
        if 'size mismatch' in str(e):
            print('Checkpoint incompatible with current model architecture. Training from scratch.')
        else:
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='3to1', choices=['3to1', 'mask2all'])
    parser.add_argument('--data_root', type=str, default='dataset')
    parser.add_argument('--cond_modalities', type=str, default='t1,t1ce,t2')
    parser.add_argument('--target_modality', type=str, default='flair')
    parser.add_argument('--input_size', type=int, default=128)
    parser.add_argument('--depth_size', type=int, default=144)
    parser.add_argument('--num_channels', type=int, default=64)
    parser.add_argument('--num_res_blocks', type=int, default=2)
    parser.add_argument('--batchsize', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=200000)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--save_and_sample_every', type=int, default=500)
    parser.add_argument('--train_lr', type=float, default=2e-5)
    parser.add_argument('--with_condition', action='store_true', default=True)
    parser.add_argument('-r', '--resume_weight', type=str, default='')
    parser.add_argument('--auto_resume', action='store_true', default=True,
                        help='Tu dong tim checkpoint moi nhat trong results_folder/model')
    parser.add_argument('--results_folder', type=str, default='./results_brats',
                        help='Thu muc luu checkpoint, sample, visual')
    parser.add_argument('--split_json', type=str, default='splits/brats_split_8_1_1.json')
    parser.add_argument('--split_seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--normalize', action='store_true', default=True)
    parser.add_argument('--normalization', type=str, default='percentile', choices=['percentile', 'zscore'])
    parser.add_argument('--modality_dropout_prob', type=float, default=0.35)
    parser.add_argument('--modality_dropout_max', type=int, default=1)
    parser.add_argument('--min_available_modalities', type=int, default=2)
    parser.add_argument('--lambda_recon', type=float, default=0.5)
    parser.add_argument('--lambda_ssim', type=float, default=0.2)
    parser.add_argument('--lambda_edge', type=float, default=0.1)
    parser.add_argument('--lambda_tumor', type=float, default=0.5)
    parser.add_argument('--lambda_brain', type=float, default=0.2)
    parser.add_argument('--validate_every', type=int, default=100000)
    parser.add_argument('--validation_steps', type=int, default=1000)
    parser.add_argument('--finetune_epochs', type=int, default=0,
                        help='Number of fine-tuning steps to run on the validation set after main training')
    args = parser.parse_args()

    # Define all target modalities
    all_targets = ['t1', 't1ce', 't2', 'flair']
    all_modalities = ['t1', 't1ce', 't2', 'flair']

    for target_modality in all_targets:
        print(f"\n=== Training model for target: {target_modality} ===")

        # Determine cond_modalities for this target
        cond_modalities = [m for m in all_modalities if m != target_modality]

        # Check if final weight already exists
        models_dir = Path('/home/nvsinh1/brats_segmentation/synthesis-model-pretrained/diffusion-for-mri-tumor-brain-creation/models')
        models_dir.mkdir(exist_ok=True)
        final_weight_path = models_dir / f"model_{target_modality}_from_{'_'.join(cond_modalities)}.pt"

        if final_weight_path.exists():
            print(f"Model for {target_modality} already trained. Skipping.")
            continue

        # Set results folder for this model
        results_folder = f'./results_brats_{target_modality}'

        # Update args for this target
        args.target_modality = target_modality
        args.cond_modalities = ','.join(cond_modalities)
        args.results_folder = results_folder

        cond_modalities = [m.strip() for m in args.cond_modalities.split(',') if m.strip()]

        if args.task == '3to1':
            assert len(cond_modalities) == 3, f'Need exactly 3 condition modalities, got {cond_modalities}'
            assert args.target_modality not in cond_modalities, 'Target modality must be missing from cond modalities'

        transform = build_volume_transform()

        if args.task == '3to1':
            train_cases, val_cases, test_cases = make_split_case_lists(
                args.data_root,
                split_ratio=(0.8, 0.1, 0.1),
                seed=args.split_seed,
                split_json_path=args.split_json
            )

            dataset = NiftiPairImageGenerator3to1(
                data_root=args.data_root,
                cond_modalities=cond_modalities,
                target_modality=args.target_modality,
                input_size=args.input_size,
                depth_size=args.depth_size,
                transform=transform,
                target_transform=transform,
                case_list=train_cases,
                normalize=args.normalize,
                normalization=args.normalization,
                use_seg_mask=True,
                modality_dropout_prob=args.modality_dropout_prob,
                modality_dropout_max=args.modality_dropout_max,
                min_available_modalities=args.min_available_modalities,
                training=True,
            )

            val_dataset = NiftiPairImageGenerator3to1(
                data_root=args.data_root,
                cond_modalities=cond_modalities,
                target_modality=args.target_modality,
                input_size=args.input_size,
                depth_size=args.depth_size,
                transform=transform,
                target_transform=transform,
                case_list=val_cases,
                normalize=args.normalize,
                normalization=args.normalization,
                use_seg_mask=True,
                modality_dropout_prob=0.0,
                modality_dropout_max=0,
                min_available_modalities=3,
                training=False,
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=args.batchsize,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available()
            )

            print(f'Split loaded from: {args.split_json}')
            print(f'Train/Val/Test = {len(train_cases)}/{len(val_cases)}/{len(test_cases)}')
            in_channels = len(cond_modalities) + 1
            out_channels = 1

        else:
            seg_folder = os.path.join(args.data_root, 'seg')
            dataset = NiftiPairImageGenerator(
                seg_folder,
                os.path.join(args.data_root, 't1'),
                os.path.join(args.data_root, 't1ce'),
                os.path.join(args.data_root, 't2'),
                os.path.join(args.data_root, 'flair'),
                input_size=args.input_size,
                depth_size=args.depth_size,
                transform=transform,
                target_transform=transform,
                full_channel_mask=True,
            )
            val_loader = None
            in_channels = 8
            out_channels = 4

        print(f'Dataset size: {len(dataset)}')
        print(f'Task: {args.task}')
        print(f'Condition: {cond_modalities} -> Target: {args.target_modality}')
        print(f'Model channels: in={in_channels}, out={out_channels}')
        print(f'Results folder: {args.results_folder}')

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Using device: {device}')

        model = create_model(
            args.input_size,
            args.num_channels,
            args.num_res_blocks,
            in_channels=in_channels,
            out_channels=out_channels
        ).to(device)

        diffusion = GaussianDiffusion(
            model,
            image_size=args.input_size,
            depth_size=args.depth_size,
            timesteps=args.timesteps,
            loss_type='l2',
            with_condition=args.with_condition,
            channels=out_channels,
            lambda_recon=args.lambda_recon,
            lambda_ssim=args.lambda_ssim,
            lambda_edge=args.lambda_edge,
            lambda_tumor=args.lambda_tumor,
            lambda_brain=args.lambda_brain,
        ).to(device)

        trainer = Trainer(
            diffusion,
            dataset,
            image_size=args.input_size,
            depth_size=args.depth_size,
            train_batch_size=args.batchsize,
            train_lr=args.train_lr,
            train_num_steps=args.epochs,
            gradient_accumulate_every=2,
            ema_decay=0.995,
            fp16=False,
            save_and_sample_every=args.save_and_sample_every,
            results_folder=args.results_folder,
            with_condition=args.with_condition,
            cond_modalities=cond_modalities if args.task == '3to1' else ['seg'],
            target_modality=args.target_modality if args.task == '3to1' else 'all_modalities',
            save_visual_every=args.save_and_sample_every,
            val_loader=val_loader,
            validate_every=args.validate_every,
            validation_steps=args.validation_steps,
            num_workers=args.num_workers,
            device=device,
        )
        resume_weight = args.resume_weight
        if not resume_weight and args.auto_resume:
            auto_ckpt = find_latest_checkpoint(args.results_folder)
            if auto_ckpt:
                resume_weight = auto_ckpt
                print(f'Auto resume found checkpoint: {resume_weight}')
            else:
                print('Auto resume enabled but no checkpoint found. Training from scratch.')
        maybe_resume_trainer(trainer, resume_weight)

        remaining_steps = max(0, args.epochs - trainer.step)
        if remaining_steps == 0:
            print(f'Existing checkpoint step {trainer.step} >= target epochs {args.epochs}. Skipping training.')
        else:
            print(f'Resuming training for {remaining_steps} more steps (from step {trainer.step} to {args.epochs}).')

        trainer.train(num_steps=remaining_steps, close_writer=(args.finetune_epochs == 0))

        if args.finetune_epochs > 0:
            print(f'Fine-tuning on validation dataset for {args.finetune_epochs} steps...')
            trainer.finetune_on_validation(args.finetune_epochs)

        # After training (and optional fine-tuning), save the final model
        final_ckpt = {
            'ema': trainer.ema_model.state_dict(),
            'step': trainer.step,
            'target_modality': target_modality,
            'cond_modalities': cond_modalities,
        }
        torch.save(final_ckpt, final_weight_path)
        print(f'Saved final model to: {final_weight_path}')

if __name__ == '__main__':
    main()