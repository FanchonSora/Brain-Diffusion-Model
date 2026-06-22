import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Lambda
try:
    from diffusion_model.trainer_brats import GaussianDiffusion
    from diffusion_model.unet_brats import create_model
except Exception:
    from trainer_brats import GaussianDiffusion
    from unet_brats import create_model
from dataset_brats import NiftiPairImageGenerator3to1, make_split_case_lists

MODEL_SPECS: List[Tuple[str, str, str]] = [
    ("t1,t1ce,flair", "t2", "model_t2_from_t1_t1ce_flair.pt"),
    ("t1,t2,flair", "t1ce", "model_t1ce_from_t1_t2_flair.pt"),
    ("t1,t1ce,t2", "flair", "model_flair_from_t1_t1ce_t2.pt"),
    ("t1ce,t2,flair", "t1", "model_t1_from_t1ce_t2_flair.pt"),
]

TASK_TO_MODEL = {f"{conds}->{target}": model for conds, target, model in MODEL_SPECS}
TARGET_TO_MODEL = {target: model for conds, target, model in MODEL_SPECS}

def build_volume_transform():
    return Compose([
        Lambda(lambda t: torch.tensor(t, dtype=torch.float32)),
        Lambda(lambda t: t.permute(3, 2, 0, 1).contiguous()),
    ])

def tensor_to_01(x: torch.Tensor) -> np.ndarray:
    arr = x.detach().float().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float32)
    if arr.min() >= -1.1 and arr.max() <= 1.1:
        arr = (arr + 1.0) / 2.0
    else:
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    return np.clip(arr, 0.0, 1.0)

def compute_case_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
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

    return {
        "mae": mae,
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim,
    }

def load_diffusion_checkpoint(diffusion: torch.nn.Module, model_path: str, device: torch.device):
    ckpt = torch.load(model_path, map_location=device)
    if isinstance(ckpt, dict) and "ema" in ckpt:
        diffusion.load_state_dict(ckpt["ema"], strict=False)
        print(f"[INFO] Loaded EMA weights from: {model_path}")
    elif isinstance(ckpt, dict) and "model" in ckpt:
        diffusion.load_state_dict(ckpt["model"], strict=False)
        print(f"[INFO] Loaded model weights from: {model_path}")
    else:
        diffusion.load_state_dict(ckpt, strict=False)
        print(f"[INFO] Loaded raw state_dict from: {model_path}")
    return diffusion

def build_diffusion(args, cond_modalities: Sequence[str], device: torch.device):
    model = create_model(
        args.input_size,
        args.num_channels,
        args.num_res_blocks,
        in_channels=len(cond_modalities) + 1,
        out_channels=1,
    ).to(device)

    diffusion = GaussianDiffusion(
        model,
        image_size=args.input_size,
        depth_size=args.depth_size,
        timesteps=args.timesteps,
        loss_type="l2",
        with_condition=True,
        channels=1,
        lambda_recon=args.lambda_recon,
        lambda_ssim=args.lambda_ssim,
        lambda_edge=args.lambda_edge,
        lambda_tumor=args.lambda_tumor,
        lambda_brain=args.lambda_brain,
    ).to(device)
    return diffusion

def resolve_task_specs(args):
    if args.all_tasks:
        return MODEL_SPECS

    if args.task:
        if args.task not in TASK_TO_MODEL:
            valid = ", ".join(TASK_TO_MODEL.keys())
            raise ValueError(f"Unknown task '{args.task}'. Valid tasks: {valid}")
        conds, target = args.task.split("->")
        return [(conds, target, TASK_TO_MODEL[args.task])]

    if args.target_modality:
        target = args.target_modality.strip().lower()
        matches = [spec for spec in MODEL_SPECS if spec[1] == target]
        if not matches:
            raise ValueError(f"No built-in model mapping found for target modality '{target}'.")
        return matches

    raise ValueError("Please provide one of: --all_tasks, --task, or --target_modality.")

def choose_slice_index(
    pred_01: np.ndarray,
    target_01: np.ndarray,
    tumor_mask: np.ndarray = None,
    axis: int = 0,
    strategy: str = "tumor",
) -> int:
    """
    Volumes are expected in (D, H, W) order.
    """
    n_slices = pred_01.shape[axis]

    if strategy == "middle":
        return n_slices // 2

    if strategy == "diff":
        diff = np.abs(pred_01 - target_01)
        scores = diff.sum(axis=tuple(i for i in range(3) if i != axis))
        return int(np.argmax(scores))

    if strategy == "tumor" and tumor_mask is not None and tumor_mask.max() > 0:
        scores = tumor_mask.sum(axis=tuple(i for i in range(3) if i != axis))
        if np.max(scores) > 0:
            return int(np.argmax(scores))

    # fallback
    diff = np.abs(pred_01 - target_01)
    scores = diff.sum(axis=tuple(i for i in range(3) if i != axis))
    if np.max(scores) > 0:
        return int(np.argmax(scores))
    return n_slices // 2

def extract_slice(vol: np.ndarray, axis: int, index: int) -> np.ndarray:
    if axis == 0:
        sl = vol[index, :, :]
    elif axis == 1:
        sl = vol[:, index, :]
    elif axis == 2:
        sl = vol[:, :, index]
    else:
        raise ValueError("axis must be 0, 1, or 2")
    return sl

def prettify_modality(name: str) -> str:
    mapping = {
        "t1": "T1",
        "t1ce": "T1CE",
        "t2": "T2",
        "flair": "FLAIR",
    }
    return mapping.get(name.lower(), name.upper())

def save_thesis_figure(
    cond: torch.Tensor,
    pred: torch.Tensor,
    target: torch.Tensor,
    tumor_mask: torch.Tensor,
    cond_names: Sequence[str],
    target_name: str,
    out_path: Path,
    axis: int,
    slice_strategy: str,
    case_name: str,
    metrics: Dict[str, float],
):
    # Tensors are (C, D, H, W) for cond and (1, D, H, W) for pred/target.
    cond_np = [tensor_to_01(cond[c]) for c in range(cond.shape[0])]
    pred_np = tensor_to_01(pred[0])
    target_np = tensor_to_01(target[0])

    tumor_np = None
    if tumor_mask is not None:
        tumor_np = tumor_mask[0].detach().cpu().numpy().astype(np.float32)

    slice_idx = choose_slice_index(pred_np, target_np, tumor_np, axis=axis, strategy=slice_strategy)

    cond_slices = [extract_slice(v, axis, slice_idx) for v in cond_np]
    pred_slice = extract_slice(pred_np, axis, slice_idx)
    target_slice = extract_slice(target_np, axis, slice_idx)
    diff_slice = np.abs(pred_slice - target_slice)

    total_cols = len(cond_slices) + 3
    fig, axes = plt.subplots(1, total_cols, figsize=(3.8 * total_cols, 4.6))
    if total_cols == 1:
        axes = [axes]

    for i, sl in enumerate(cond_slices):
        axes[i].imshow(sl, cmap="gray")
        axes[i].set_title(prettify_modality(cond_names[i]), fontsize=12)
        axes[i].axis("off")

    axes[len(cond_slices)].imshow(pred_slice, cmap="gray")
    axes[len(cond_slices)].set_title(f"Synthesized {prettify_modality(target_name)}", fontsize=12)
    axes[len(cond_slices)].axis("off")

    axes[len(cond_slices) + 1].imshow(target_slice, cmap="gray")
    axes[len(cond_slices) + 1].set_title(f"Ground Truth {prettify_modality(target_name)}", fontsize=12)
    axes[len(cond_slices) + 1].axis("off")

    axes[len(cond_slices) + 2].imshow(diff_slice, cmap="hot")
    axes[len(cond_slices) + 2].set_title("Absolute Difference", fontsize=12)
    axes[len(cond_slices) + 2].axis("off")

    axis_name = {0: "axial", 1: "coronal", 2: "sagittal"}[axis]
    fig.suptitle(
        f"{case_name} | {', '.join(prettify_modality(m) for m in cond_names)} -> {prettify_modality(target_name)}"
        f"\nSlice {slice_idx} ({axis_name}) | "
        f"MAE={metrics['mae']:.4f}, MSE={metrics['mse']:.4f}, PSNR={metrics['psnr']:.2f}, SSIM={metrics['ssim']:.4f}",
        fontsize=14,
        y=1.03,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

def build_dataset(args, cond_modalities: Sequence[str], target_modality: str, case_list: Sequence[str]):
    return NiftiPairImageGenerator3to1(
        data_root=args.data_root,
        cond_modalities=cond_modalities,
        target_modality=target_modality,
        input_size=args.input_size,
        depth_size=args.depth_size,
        transform=build_volume_transform(),
        target_transform=build_volume_transform(),
        case_list=case_list,
        normalize=True,
        normalization=args.normalization,
        use_seg_mask=True,
        modality_dropout_prob=0.0,
        modality_dropout_max=0,
        min_available_modalities=3,
        training=False,
    )

def select_case_list(args) -> List[str]:
    _, _, test_cases = make_split_case_lists(
        args.data_root,
        split_ratio=(0.8, 0.1, 0.1),
        seed=args.split_seed,
        split_json_path=args.split_json,
    )
    if args.case_name:
        return [args.case_name]
    return test_cases

def maybe_write_csv(csv_path: Path, rows: List[Dict[str, object]]):
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    task_specs = resolve_task_specs(args)
    selected_cases = select_case_list(args)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, object]] = []

    for conds, target, model_file in task_specs:
        cond_modalities = [m.strip() for m in conds.split(",") if m.strip()]
        model_path = os.path.join(args.models_dir, model_file)
        if not os.path.exists(model_path):
            print(f"[WARN] Missing model checkpoint: {model_path}. Skipping {conds}->{target}")
            continue

        print(f"[INFO] Generating figures for {conds}->{target}")
        diffusion = build_diffusion(args, cond_modalities, device)
        diffusion = load_diffusion_checkpoint(diffusion, model_path, device)
        diffusion.eval()

        dataset = build_dataset(args, cond_modalities, target, selected_cases)
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        task_dir = output_root / f"{conds.replace(',', '_')}_to_{target}"
        task_dir.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            saved = 0
            for batch_idx, batch in enumerate(loader):
                if saved >= args.num_cases:
                    break

                cond = batch["input"].to(device, non_blocking=True)
                target_tensor = batch["target"].to(device, non_blocking=True)
                tumor_mask = batch.get("tumor_mask")
                if tumor_mask is not None:
                    tumor_mask = tumor_mask.to(device, non_blocking=True)
                case_name = batch.get("case_name", [f"case_{batch_idx:04d}"])[0]

                pred = diffusion.sample(batch_size=1, condition_tensors=cond)
                metrics = compute_case_metrics(pred[0], target_tensor[0])

                out_path = task_dir / f"{case_name.replace('.nii.gz', '')}_{target}.png"
                save_thesis_figure(
                    cond=cond[0],
                    pred=pred[0],
                    target=target_tensor[0],
                    tumor_mask=tumor_mask[0] if tumor_mask is not None else None,
                    cond_names=cond_modalities,
                    target_name=target,
                    out_path=out_path,
                    axis=args.slice_axis,
                    slice_strategy=args.slice_strategy,
                    case_name=case_name.replace(".nii.gz", ""),
                    metrics=metrics,
                )

                summary_rows.append({
                    "task": f"{conds}->{target}",
                    "case_name": case_name,
                    "output_png": str(out_path),
                    **metrics,
                })
                print(f"[OK] Saved: {out_path}")
                saved += 1

    if args.save_csv and summary_rows:
        csv_path = output_root / "qualitative_case_metrics.csv"
        maybe_write_csv(csv_path, summary_rows)
        print(f"[OK] Saved summary CSV: {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate thesis-ready qualitative synthesis figures.")
    parser.add_argument("--data_root", type=str, default="dataset")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--split_json", type=str, default="splits/brats_split_8_1_1.json")
    parser.add_argument("--split_seed", type=int, default=42)

    parser.add_argument("--all_tasks", action="store_true", help="Generate figures for all 4 synthesis tasks.")
    parser.add_argument("--task", type=str, default="", help="Specific task, e.g. 't1,t2,flair->t1ce'")
    parser.add_argument("--target_modality", type=str, default="", help="Alternative to --task; one of t1/t1ce/t2/flair")

    parser.add_argument("--case_name", type=str, default="", help="Specific case filename, e.g. BraTS-GLI-00000-000.nii.gz")
    parser.add_argument("--num_cases", type=int, default=5, help="How many cases to save per task.")
    parser.add_argument("--output_dir", type=str, default="qualitative_figures")

    parser.add_argument("--input_size", type=int, default=128)
    parser.add_argument("--depth_size", type=int, default=144)
    parser.add_argument("--num_channels", type=int, default=64)
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--normalization", type=str, default="percentile", choices=["percentile", "zscore"])

    parser.add_argument("--lambda_recon", type=float, default=0.5)
    parser.add_argument("--lambda_ssim", type=float, default=0.2)
    parser.add_argument("--lambda_edge", type=float, default=0.1)
    parser.add_argument("--lambda_tumor", type=float, default=0.5)
    parser.add_argument("--lambda_brain", type=float, default=0.2)

    parser.add_argument("--slice_axis", type=int, default=0, choices=[0, 1, 2],
                        help="0=axial (D axis), 1=coronal, 2=sagittal")
    parser.add_argument("--slice_strategy", type=str, default="tumor", choices=["tumor", "diff", "middle"],
                        help="How to choose the displayed slice")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--save_csv", action="store_true")

    args = parser.parse_args()
    main(args)
