# -*- coding:utf-8 -*-
import argparse
import json
import os
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Lambda

from diffusion_model.trainer_brats import GaussianDiffusion
from diffusion_model.unet_brats import create_model
from dataset_brats import NiftiPairImageGenerator3to1, make_split_case_lists


MODEL_SPECS: List[Tuple[str, str, str]] = [
    ('t1ce,t2,flair', 't1', 'model_t1_from_t1ce_t2_flair.pt'),
    ('t1,t2,flair', 't1ce', 'model_t1ce_from_t1_t2_flair.pt'),
    ('t1,t1ce,flair', 't2', 'model_t2_from_t1_t1ce_flair.pt'),
    ('t1,t1ce,t2', 'flair', 'model_flair_from_t1_t1ce_t2.pt'),
]


def build_volume_transform():
    return Compose([
        Lambda(lambda t: torch.tensor(t, dtype=torch.float32)),
        Lambda(lambda t: t.permute(3, 2, 0, 1).contiguous()),
    ])


def compute_case_metrics(pred, target):
    pred_01 = torch.clamp((pred + 1.0) / 2.0, 0.0, 1.0)
    target_01 = torch.clamp((target + 1.0) / 2.0, 0.0, 1.0)

    mae = torch.mean(torch.abs(pred_01 - target_01)).item()
    mse = F.mse_loss(pred_01, target_01).item()
    psnr = 20 * np.log10(1.0 / np.sqrt(mse + 1e-8))

    pred_np = pred_01.squeeze().detach().cpu().numpy()
    target_np = target_01.squeeze().detach().cpu().numpy()

    try:
        ssim = float(structural_similarity(pred_np, target_np, data_range=1.0, win_size=3))
    except Exception:
        ssim = 0.0

    return mae, mse, psnr, ssim


def load_diffusion_checkpoint(diffusion, model_path, device):
    ckpt = torch.load(model_path, map_location=device)

    if isinstance(ckpt, dict) and 'ema' in ckpt:
        diffusion.load_state_dict(ckpt['ema'], strict=False)
        print(f'[INFO] Loaded EMA weights from: {model_path}')
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        diffusion.load_state_dict(ckpt['model'], strict=False)
        print(f'[INFO] Loaded model weights from: {model_path}')
    else:
        diffusion.load_state_dict(ckpt, strict=False)
        print(f'[INFO] Loaded raw state_dict from: {model_path}')

    return diffusion


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def safe_mean(values):
    return float(np.mean(values)) if values else 0.0


def load_json_if_exists(path: str, default: Any):
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f'[WARN] Failed to load JSON {path}: {e}')
    return default


def save_json_atomic(path: str, data: Any):
    tmp_path = path + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


def make_progress_path(output_json: str) -> str:
    base, ext = os.path.splitext(output_json)
    if not ext:
        ext = '.json'
    return f'{base}.progress{ext}'


def init_task_progress(task_name: str, total_cases: int):
    return {
        'task_name': task_name,
        'total_cases': total_cases,
        'processed_cases': 0,
        'completed': False,
        'metrics': {
            'mae_list': [],
            'mse_list': [],
            'psnr_list': [],
            'ssim_list': [],
        }
    }


def restore_task_progress(progress_data: Dict[str, Any], task_name: str, total_cases: int):
    task_prog = progress_data.get(task_name)
    if not isinstance(task_prog, dict):
        task_prog = init_task_progress(task_name, total_cases)

    metrics = task_prog.get('metrics', {})
    mae_list = list(metrics.get('mae_list', []))
    mse_list = list(metrics.get('mse_list', []))
    psnr_list = list(metrics.get('psnr_list', []))
    ssim_list = list(metrics.get('ssim_list', []))

    processed_cases = int(task_prog.get('processed_cases', 0))
    processed_cases = min(
        processed_cases,
        total_cases,
        len(mae_list),
        len(mse_list),
        len(psnr_list),
        len(ssim_list),
    )

    mae_list = mae_list[:processed_cases]
    mse_list = mse_list[:processed_cases]
    psnr_list = psnr_list[:processed_cases]
    ssim_list = ssim_list[:processed_cases]

    completed = bool(task_prog.get('completed', False)) and processed_cases == total_cases

    return task_prog, mae_list, mse_list, psnr_list, ssim_list, processed_cases, completed


def update_task_progress(
    progress_path: str,
    progress_data: Dict[str, Any],
    task_name: str,
    total_cases: int,
    mae_list: List[float],
    mse_list: List[float],
    psnr_list: List[float],
    ssim_list: List[float],
    completed: bool = False,
):
    progress_data[task_name] = {
        'task_name': task_name,
        'total_cases': total_cases,
        'processed_cases': len(mae_list),
        'completed': completed,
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
        }
    }
    save_json_atomic(progress_path, progress_data)


def evaluate_one_model(args, cond_modalities, target_modality, model_path, test_cases, device, progress_path, progress_data):
    dataset = NiftiPairImageGenerator3to1(
        data_root=args.data_root,
        cond_modalities=cond_modalities,
        target_modality=target_modality,
        input_size=args.input_size,
        depth_size=args.depth_size,
        transform=build_volume_transform(),
        target_transform=build_volume_transform(),
        case_list=test_cases,
        normalize=True,
        normalization=args.normalization,
        use_seg_mask=True,
        modality_dropout_prob=0.0,
        modality_dropout_max=0,
        min_available_modalities=3,
        training=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batchsize,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda')
    )

    task_name = f'{",".join(cond_modalities)}->{target_modality}'
    _, mae_list, mse_list, psnr_list, ssim_list, processed_cases, completed = restore_task_progress(
        progress_data, task_name, len(dataset)
    )

    if completed:
        print(f'[INFO] Task already completed, skip: {task_name}')
        return {
            'num_cases': len(dataset),
            'mae': safe_mean(mae_list),
            'mse': safe_mean(mse_list),
            'psnr': safe_mean(psnr_list),
            'ssim': safe_mean(ssim_list),
        }

    if processed_cases > 0:
        print(
            f'[INFO] Resume task {task_name} from case '
            f'{processed_cases}/{len(dataset)}'
        )

    model = create_model(
        args.input_size,
        args.num_channels,
        args.num_res_blocks,
        in_channels=len(cond_modalities) + 1,
        out_channels=1
    ).to(device)

    diffusion = GaussianDiffusion(
        model,
        image_size=args.input_size,
        depth_size=args.depth_size,
        timesteps=args.timesteps,
        loss_type='l2',
        with_condition=True,
        channels=1,
        lambda_recon=args.lambda_recon,
        lambda_ssim=args.lambda_ssim,
        lambda_edge=args.lambda_edge,
        lambda_tumor=args.lambda_tumor,
        lambda_brain=args.lambda_brain,
    ).to(device)

    diffusion = load_diffusion_checkpoint(diffusion, model_path, device)
    diffusion.eval()

    total, trainable = count_parameters(diffusion)
    print(f"[Model] Total params: {total/1e6:.2f}M")
    print(f"[Model] Trainable params: {trainable/1e6:.2f}M")

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch_start_case = batch_idx * args.batchsize
            batch_end_case = min(batch_start_case + cond_modalities.__len__() * 0 + args.batchsize, len(dataset))

            if batch_end_case <= processed_cases:
                continue

            cond = batch['input'].to(device, non_blocking=True)
            target = batch['target'].to(device, non_blocking=True)

            pred = diffusion.sample(
                batch_size=cond.shape[0],
                condition_tensors=cond
            )

            for i in range(pred.shape[0]):
                global_case_idx = batch_start_case + i
                if global_case_idx < processed_cases:
                    continue

                mae, mse, psnr, ssim = compute_case_metrics(pred[i], target[i])
                mae_list.append(mae)
                mse_list.append(mse)
                psnr_list.append(psnr)
                ssim_list.append(ssim)

                update_task_progress(
                    progress_path=progress_path,
                    progress_data=progress_data,
                    task_name=task_name,
                    total_cases=len(dataset),
                    mae_list=mae_list,
                    mse_list=mse_list,
                    psnr_list=psnr_list,
                    ssim_list=ssim_list,
                    completed=False,
                )

                processed = len(mae_list)
                if processed % 10 == 0 or processed == len(dataset):
                    print(
                        f'  [{",".join(cond_modalities)}->{target_modality}] '
                        f'Processed {processed}/{len(dataset)} cases | '
                        f'MAE: {safe_mean(mae_list):.6f} | '
                        f'MSE: {safe_mean(mse_list):.6f} | '
                        f'PSNR: {safe_mean(psnr_list):.4f} | '
                        f'SSIM: {safe_mean(ssim_list):.4f}'
                    )

    update_task_progress(
        progress_path=progress_path,
        progress_data=progress_data,
        task_name=task_name,
        total_cases=len(dataset),
        mae_list=mae_list,
        mse_list=mse_list,
        psnr_list=psnr_list,
        ssim_list=ssim_list,
        completed=True,
    )

    return {
        'num_cases': len(dataset),
        'mae': safe_mean(mae_list),
        'mse': safe_mean(mse_list),
        'psnr': safe_mean(psnr_list),
        'ssim': safe_mean(ssim_list),
    }


def summarize_results(all_results: Dict[str, Dict]):
    valid_results = [v for v in all_results.values() if isinstance(v, dict) and 'mae' in v]
    if not valid_results:
        return {'mae': 0.0, 'mse': 0.0, 'psnr': 0.0, 'ssim': 0.0}

    return {
        k: float(np.mean([v[k] for v in valid_results]))
        for k in ['mae', 'mse', 'psnr', 'ssim']
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='dataset')
    parser.add_argument('--models_dir', type=str, default='models')
    parser.add_argument('--split_json', type=str, default='splits/brats_split_8_1_1.json')
    parser.add_argument('--input_size', type=int, default=128)
    parser.add_argument('--depth_size', type=int, default=144)
    parser.add_argument('--num_channels', type=int, default=64)
    parser.add_argument('--num_res_blocks', type=int, default=2)
    parser.add_argument('--batchsize', type=int, default=1)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--output_json', type=str, default='evaluation_results.json')
    parser.add_argument('--normalization', type=str, default='percentile', choices=['percentile', 'zscore'])
    parser.add_argument('--lambda_recon', type=float, default=0.5)
    parser.add_argument('--lambda_ssim', type=float, default=0.2)
    parser.add_argument('--lambda_edge', type=float, default=0.1)
    parser.add_argument('--lambda_tumor', type=float, default=0.5)
    parser.add_argument('--lambda_brain', type=float, default=0.2)
    parser.add_argument('--num_workers', type=int, default=1)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    _, _, test_cases = make_split_case_lists(
        args.data_root,
        split_ratio=(0.8, 0.1, 0.1),
        seed=42,
        split_json_path=args.split_json
    )
    print(f'Loaded test split: {len(test_cases)} cases')

    progress_path = make_progress_path(args.output_json)
    progress_data: Dict[str, Any] = load_json_if_exists(progress_path, {})

    all_results: Dict[str, Dict] = {}

    for conds, target, model_file in MODEL_SPECS:
        model_path = os.path.join(args.models_dir, model_file)
        if not os.path.exists(model_path):
            print(f'[WARN] Missing model, skip: {model_path}')
            continue

        cond_modalities = [m.strip() for m in conds.split(',') if m.strip()]
        task_name = f'{conds}->{target}'

        print(f'Evaluating {task_name}')
        print(f'Model path: {model_path}')

        result = evaluate_one_model(
            args=args,
            cond_modalities=cond_modalities,
            target_modality=target,
            model_path=model_path,
            test_cases=test_cases,
            device=device,
            progress_path=progress_path,
            progress_data=progress_data,
        )

        all_results[task_name] = result
        print(json.dumps({task_name: result}, indent=2))

        partial_results = dict(all_results)
        partial_results['overall'] = summarize_results({
            k: v for k, v in all_results.items() if k != 'overall'
        })
        save_json_atomic(args.output_json, partial_results)

    all_results['overall'] = summarize_results({
        k: v for k, v in all_results.items() if k != 'overall'
    })

    save_json_atomic(args.output_json, all_results)

    print('Final evaluation results:')
    print(json.dumps(all_results, indent=2))
    print(f'Saved results to: {args.output_json}')
    print(f'Progress saved at: {progress_path}')


if __name__ == '__main__':
    main()