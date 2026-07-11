import os
import random
from glob import glob
from typing import Dict, List, Optional, Sequence, Tuple
import nibabel as nib
import numpy as np
import torch
import torchio as tio
from torch.utils.data import Dataset
from dataset_brats import make_split_case_lists
# All BraTS modalities in a fixed canonical order
ALL_MODALITIES: Tuple[str, ...] = ('t1', 't1ce', 't2', 'flair')
# Modality name → integer ID mapping (used for embedding lookups)
MODALITY_TO_ID: Dict[str, int] = {mod: i for i, mod in enumerate(ALL_MODALITIES)}
NUM_MODALITIES: int = len(ALL_MODALITIES)


def to_model_layout(volume):
    """Convert volumes from storage order [H, W, D] to model order [D, H, W]."""
    if torch.is_tensor(volume):
        tensor = volume.contiguous()
        if tensor.ndim == 3:
            return tensor.permute(2, 0, 1).contiguous()
        if tensor.ndim == 4:
            return tensor.permute(0, 3, 1, 2).contiguous()
        if tensor.ndim == 5:
            return tensor.permute(0, 1, 4, 2, 3).contiguous()
        raise ValueError(f"Unsupported tensor rank for to_model_layout: {tensor.ndim}")

    array = np.asarray(volume)
    if array.ndim == 3:
        return np.transpose(array, (2, 0, 1)).astype(np.float32, copy=False)
    if array.ndim == 4:
        return np.transpose(array, (0, 3, 1, 2)).astype(np.float32, copy=False)
    if array.ndim == 5:
        return np.transpose(array, (0, 1, 4, 2, 3)).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported array rank for to_model_layout: {array.ndim}")


def to_storage_layout(volume):
    """Convert volumes from model order [D, H, W] back to storage order [H, W, D]."""
    if torch.is_tensor(volume):
        tensor = volume.contiguous()
        if tensor.ndim == 3:
            return tensor.permute(1, 2, 0).contiguous()
        if tensor.ndim == 4:
            return tensor.permute(0, 2, 3, 1).contiguous()
        if tensor.ndim == 5:
            return tensor.permute(0, 1, 3, 4, 2).contiguous()
        raise ValueError(f"Unsupported tensor rank for to_storage_layout: {tensor.ndim}")

    array = np.asarray(volume)
    if array.ndim == 3:
        return np.transpose(array, (1, 2, 0)).astype(np.float32, copy=False)
    if array.ndim == 4:
        return np.transpose(array, (0, 2, 3, 1)).astype(np.float32, copy=False)
    if array.ndim == 5:
        return np.transpose(array, (0, 1, 3, 4, 2)).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported array rank for to_storage_layout: {array.ndim}")


class UnifiedCrossAttentionDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        modalities: Sequence[str] = ALL_MODALITIES,
        input_size: int = 192,
        depth_size: int = 144,
        case_list: Optional[Sequence[str]] = None,
        normalize: bool = True,
        normalization: str = 'percentile',
        percentile_range: Tuple[float, float] = (0.5, 99.5),
        target_modality: Optional[str] = None,
        modality_dropout_prob: float = 0.5,
        max_missing: int = 2,
        min_conditions: int = 1,
        training: bool = True,
    ):
        self.data_root = data_root
        self.modalities = list(modalities)
        self.num_modalities = len(self.modalities)
        self.input_size = input_size
        self.depth_size = depth_size
        self.normalize = normalize
        self.normalization = normalization
        self.percentile_range = percentile_range
        self.training = training
        # Target config
        self.fixed_target = target_modality  # None = random sampling
        if self.fixed_target is not None:
            assert self.fixed_target in self.modalities, \
                f"target_modality '{self.fixed_target}' not in {self.modalities}"
        # Dropout config
        self.modality_dropout_prob = modality_dropout_prob
        self.max_missing = max(0, min(max_missing, self.num_modalities - 2))  # can't drop more than N-2 (1 target + 1 min condition)
        self.min_conditions = max(1, min_conditions)
        # Build folder paths
        self.mod_folders = {mod: os.path.join(data_root, mod) for mod in self.modalities}
        for mod, folder in self.mod_folders.items():
            if not os.path.isdir(folder):
                raise FileNotFoundError(f'Modality folder not found: {folder} (mod={mod})')
        # Discover valid cases (must have ALL modalities)
        if case_list is None:
            first_folder = self.mod_folders[self.modalities[0]]
            case_names = [
                os.path.basename(p)
                for p in sorted(glob(os.path.join(first_folder, '*.nii.gz')))
            ]
        else:
            case_names = sorted(list(case_list))
        self.case_names: List[str] = []
        for case_name in case_names:
            if all(
                os.path.exists(os.path.join(folder, case_name))
                for folder in self.mod_folders.values()
            ):
                self.case_names.append(case_name)
        if len(self.case_names) == 0:
            raise RuntimeError(
                f'No valid cases found with all modalities in {data_root}'
            )
        mode_str = "TRAIN" if self.training else "EVAL"
        target_str = self.fixed_target or "random"
        print(f"[UnifiedCrossAttnDataset] {mode_str}: {len(self.case_names)} cases, "
              f"target={target_str}, dropout_prob={self.modality_dropout_prob}")
    def __len__(self) -> int:
        return len(self.case_names)

    def read_image(self, file_path: str) -> Optional[np.ndarray]:
        """Load a NIfTI volume, returning None on read errors."""
        try:
            return nib.load(file_path).get_fdata(dtype=np.float32)
        except (EOFError, OSError) as e:
            print(f'[WARN] Corrupted file {file_path}: {e}')
            return None

    def resize_img(self, img: np.ndarray) -> np.ndarray:
        """Resize to (input_size, input_size, depth_size) if needed."""
        target_shape = (self.input_size, self.input_size, self.depth_size)
        if img.shape != target_shape:
            img_tio = tio.ScalarImage(tensor=img[np.newaxis, ...])
            img = np.asarray(
                tio.Resize(target_shape, image_interpolation='linear')(img_tio)
            )[0]
        return img.astype(np.float32)

    def normalize_img(self, img: np.ndarray) -> np.ndarray:
        """Normalize intensity to [-1, 1] range."""
        img = img.astype(np.float32)
        mask = img > 0
        if not np.any(mask):
            return np.zeros_like(img, dtype=np.float32)

        vals = img[mask]
        if self.normalization == 'zscore':
            mean, std = float(vals.mean()), float(vals.std())
            std = std if std > 1e-6 else 1.0
            img_norm = np.zeros_like(img, dtype=np.float32)
            img_norm[mask] = (img[mask] - mean) / std
            img_norm = np.clip(img_norm, -5.0, 5.0)
            img_norm = (img_norm - (-5.0)) / (5.0 - (-5.0))
        else:
            lo = float(np.percentile(vals, self.percentile_range[0]))
            hi = float(np.percentile(vals, self.percentile_range[1]))
            img_norm = np.clip(img, lo, hi)
            if hi > lo:
                img_norm = (img_norm - lo) / (hi - lo)
            else:
                img_norm = np.zeros_like(img_norm, dtype=np.float32)
        # Scale to [-1, 1]
        img_norm = img_norm * 2.0 - 1.0
        return img_norm.astype(np.float32)

    def _process_volume(self, img: np.ndarray):
        """Resize + normalize a single 3D volume and convert to model layout [D, H, W]."""
        img = self.resize_img(img)
        if self.normalize:
            img = self.normalize_img(img)
        return to_model_layout(img)

    # Target sampling & modality dropout logic
    def _sample_target(self) -> str:
        """
        Choose which modality will be the synthesis target.
        In training mode with no fixed target: uniform random over all modalities.
        """
        if self.fixed_target is not None:
            return self.fixed_target
        if self.training:
            return random.choice(self.modalities)
        # Default fallback for eval without fixed target
        return self.modalities[-1]  # 'flair' by default

    def _apply_condition_dropout(
        self, cond_modalities: List[str]
    ) -> List[str]:
        if not self.training or self.modality_dropout_prob <= 0.0:
            return cond_modalities

        if random.random() >= self.modality_dropout_prob:
            return cond_modalities  # no dropout this time

        n = len(cond_modalities)
        max_drop = min(self.max_missing, n - self.min_conditions)
        if max_drop <= 0:
            return cond_modalities

        num_drop = random.randint(1, max_drop)
        drop_indices = set(random.sample(range(n), num_drop))
        surviving = [mod for i, mod in enumerate(cond_modalities) if i not in drop_indices]
        return surviving

    def __getitem__(self, idx: int) -> dict:
        case_name = self.case_names[idx]
        # 1. Load ALL modality volumes for this case
        all_volumes: Dict[str, np.ndarray] = {}
        for mod in self.modalities:
            fpath = os.path.join(self.mod_folders[mod], case_name)
            img = self.read_image(fpath)
            if img is None:
                # Fallback to next case on read error
                return self.__getitem__((idx + 1) % len(self))
            all_volumes[mod] = self._process_volume(img)
        # 2. Sample target modality
        target_mod = self._sample_target()
        target_id = MODALITY_TO_ID[target_mod]
        # 3. Build condition set = all modalities except target
        cond_modalities_full = [m for m in self.modalities if m != target_mod]
        # 4. Apply modality dropout to conditions
        cond_modalities_surviving = self._apply_condition_dropout(cond_modalities_full)
        # 5. Prepare target tensor: [1, D, H, W]
        target_vol = all_volumes[target_mod]
        target_tensor = torch.tensor(target_vol, dtype=torch.float32)
        target_tensor = target_tensor.unsqueeze(0).contiguous()
        # 6. Prepare condition tensors and IDs
        cond_tensors = []
        cond_ids = []
        for mod in cond_modalities_surviving:
            vol = all_volumes[mod]
            t = torch.tensor(vol, dtype=torch.float32)
            t = t.unsqueeze(0).contiguous()  # [1, D, H, W]
            cond_tensors.append(t)
            cond_ids.append(MODALITY_TO_ID[mod])
        if len(cond_tensors) > 0:
            cond_volumes = torch.cat(cond_tensors, dim=0)  # [K, D, H, W]
        else:
            cond_volumes = torch.zeros(0, self.depth_size, self.input_size, self.input_size, dtype=torch.float32)
        cond_ids_tensor = torch.tensor(cond_ids, dtype=torch.long)
        # 7. Build a fixed-size mask over the original 3 condition slots
        cond_mask = torch.zeros(len(cond_modalities_full), dtype=torch.float32)
        surviving_set = set(cond_modalities_surviving)
        for i, mod in enumerate(cond_modalities_full):
            if mod in surviving_set:
                cond_mask[i] = 1.0
        return {
            'target_volume': target_tensor,          # [1, H, W, D]
            'target_id': target_id,                  # int
            'cond_volumes': cond_volumes,             # [K, H, W, D], K ∈ {0, 1, 2, 3}
            'cond_ids': cond_ids_tensor,              # [K] long tensor
            'cond_mask': cond_mask,                   # [3] binary mask
            'num_conditions': len(cond_modalities_surviving),  # int, for padding in collate
            'case_name': case_name,
        }
    # Custom collate function (handles variable-length conditions)
    @staticmethod
    def collate_fn(batch: List[dict]) -> dict:
        batch_size = len(batch)
        max_k = max(item['num_conditions'] for item in batch)
        max_k = max(max_k, 1)
        # Get spatial dims from first item
        sample = batch[0]
        target_shape = sample['target_volume'].shape
        if len(target_shape) == 4:
            _, D, H, W = target_shape
        elif len(target_shape) == 5:
            _, _, D, H, W = target_shape
        else:
            raise ValueError(f"Unsupported target_volume shape for collate_fn: {target_shape}")
        # Pre-allocate padded tensors
        target_volumes = torch.stack([item['target_volume'] for item in batch], dim=0)   # [B, 1, D, H, W]
        target_ids = torch.tensor([item['target_id'] for item in batch], dtype=torch.long)  # [B]
        cond_volumes_padded = torch.zeros(batch_size, max_k, D, H, W, dtype=torch.float32)
        cond_ids_padded = torch.full((batch_size, max_k), fill_value=-1, dtype=torch.long)
        cond_padding_mask = torch.zeros(batch_size, max_k, dtype=torch.bool)  # True = valid
        for i, item in enumerate(batch):
            k = item['num_conditions']
            if k > 0:
                cond_volumes_padded[i, :k] = item['cond_volumes']
                cond_ids_padded[i, :k] = item['cond_ids']
                cond_padding_mask[i, :k] = True
        cond_masks = torch.stack([item['cond_mask'] for item in batch], dim=0)  # [B, 3]
        case_names = [item['case_name'] for item in batch]
        return {
            'target_volume': target_volumes,          # [B, 1, H, W, D]
            'target_id': target_ids,                  # [B]
            'cond_volumes': cond_volumes_padded,       # [B, K_max, H, W, D]
            'cond_ids': cond_ids_padded,               # [B, K_max]
            'cond_padding_mask': cond_padding_mask,    # [B, K_max] — True = valid condition
            'cond_mask': cond_masks,                   # [B, 3]
            'case_names': case_names,
        }
    # Convenience: sample a batch for visualization during training
    def sample_for_visualization(self, batch_size: int = 1) -> dict:
        indices = np.random.randint(0, len(self), batch_size)
        items = [self[i] for i in indices]
        return self.collate_fn(items)

def build_unified_dataloader(
    data_root: str,
    split_json: str = 'splits/brats_split_8_1_1.json',
    input_size: int = 192,
    depth_size: int = 144,
    batch_size: int = 1,
    num_workers: int = 2,
    modality_dropout_prob: float = 0.5,
    max_missing: int = 2,
    min_conditions: int = 1,
    target_modality: Optional[str] = None,
    training: bool = True,
    split: str = 'train',
) -> Tuple[UnifiedCrossAttentionDataset, torch.utils.data.DataLoader]:
    train_cases, val_cases, test_cases = make_split_case_lists(
        data_root, split_json_path=split_json
    )
    split_map = {'train': train_cases, 'val': val_cases, 'test': test_cases}
    case_list = split_map.get(split, train_cases)
    dataset = UnifiedCrossAttentionDataset(
        data_root=data_root,
        input_size=input_size,
        depth_size=depth_size,
        case_list=case_list,
        target_modality=target_modality,
        modality_dropout_prob=modality_dropout_prob if training else 0.0,
        max_missing=max_missing,
        min_conditions=min_conditions,
        training=training,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=UnifiedCrossAttentionDataset.collate_fn,
        drop_last=training,
    )
    return dataset, dataloader
