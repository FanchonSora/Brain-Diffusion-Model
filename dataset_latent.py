import os
import random
from glob import glob
from typing import List, Optional, Sequence
import nibabel as nib
import numpy as np
import torch
import torchio as tio
from torch.utils.data import Dataset
from dataset_brats import make_split_case_lists

# All BraTS modalities in a fixed canonical order
ALL_MODALITIES = ('t1', 't1ce', 't2', 'flair')

class NiftiUnifiedCrossSynthesisDataset(Dataset):
    """
    Unified dataset for Missing Modality Imputation.
    All 4 modalities (T1, T1ce, T2, FLAIR) are loaded for every sample.
    During training, a random subset is "dropped" (zeroed out) to simulate
    missing modalities.  The model receives:
      - masked_volumes : 4 modalities with missing ones zeroed
      - availability_mask : binary [4] indicating which modalities are present
      - all_volumes : ground‑truth 4 modalities (target for the diffusion)
    This allows a **single model** to impute ANY missing modality from ANY
    combination of available modalities.
    """
    def __init__(
        self,
        data_root: str,
        modalities: Sequence[str] = ALL_MODALITIES,
        input_size: int = 192,
        depth_size: int = 144,
        transform=None,
        case_list: Optional[Sequence[str]] = None,
        normalize: bool = True,
        normalization: str = 'percentile',
        percentile_range=(0.5, 99.5),
        modality_dropout_prob: float = 0.5,
        max_missing: int = 2,
        min_available: int = 1,
        training: bool = True,
    ):
        self.data_root = data_root
        self.modalities = list(modalities)
        self.num_modalities = len(self.modalities)
        self.input_size = input_size
        self.depth_size = depth_size
        self.transform = transform
        self.normalize = normalize
        self.normalization = normalization
        self.percentile_range = percentile_range
        self.modality_dropout_prob = modality_dropout_prob
        self.max_missing = max(1, min(max_missing, self.num_modalities - 1))
        self.min_available = max(1, min_available)
        self.training = training
        # Build folder paths
        self.mod_folders = [os.path.join(data_root, m) for m in self.modalities]
        for folder in self.mod_folders:
            if not os.path.isdir(folder):
                raise FileNotFoundError(f'Modality folder not found: {folder}')
        # Discover valid cases (must have ALL modalities)
        if case_list is None:
            case_names = [
                os.path.basename(p)
                for p in sorted(glob(os.path.join(self.mod_folders[0], '*.nii.gz')))
            ]
        else:
            case_names = sorted(list(case_list))
        self.case_names = []
        for case_name in case_names:
            if all(
                os.path.exists(os.path.join(folder, case_name))
                for folder in self.mod_folders
            ):
                self.case_names.append(case_name)
        if len(self.case_names) == 0:
            raise RuntimeError(
                f'No valid cases found with all modalities in {data_root}'
            )
        print(f"[UnifiedDataset] {len(self.case_names)} cases, "
              f"modalities={self.modalities}, dropout_prob={self.modality_dropout_prob}")

    def __len__(self):
        return len(self.case_names)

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
                tio.Resize(
                    (self.input_size, self.input_size, self.depth_size),
                    image_interpolation='linear',
                )(img_tio)
            )[0]
        return img.astype(np.float32)

    def normalize_img(self, img):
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

    def _process_one(self, img):
        img = self.resize_img(img)
        if self.normalize:
            img = self.normalize_img(img)
        return img

    def _random_modality_mask(self):
        """
        Return a binary mask of shape (num_modalities,).
        1 = available, 0 = missing.
        At least `min_available` modalities are kept,
        and at most `max_missing` are dropped.
        """
        mask = np.ones(self.num_modalities, dtype=np.float32)
        if not self.training or self.modality_dropout_prob <= 0.0:
            return mask
        if random.random() >= self.modality_dropout_prob:
            return mask  
        max_drop = min(self.max_missing,
                       self.num_modalities - self.min_available)
        if max_drop <= 0:
            return mask
        num_drop = random.randint(1, max_drop)
        drop_indices = random.sample(range(self.num_modalities), num_drop)
        for idx in drop_indices:
            mask[idx] = 0.0
        return mask

    def __getitem__(self, idx):
        case_name = self.case_names[idx]
        # Load all modalities
        volumes = []
        for folder in self.mod_folders:
            img = self.read_image(os.path.join(folder, case_name))
            if img is None:
                return self.__getitem__((idx + 1) % len(self))
            img = self._process_one(img)
            volumes.append(img)
        # Stack → (H, W, D, num_modalities)
        all_volumes = np.stack(volumes, axis=3)
        # Generate availability mask
        avail_mask = self._random_modality_mask()
        # Create masked condition: zero out missing modalities
        masked_volumes = all_volumes.copy()
        for i in range(self.num_modalities):
            if avail_mask[i] == 0.0:
                masked_volumes[..., i] = 0.0
        # Apply transforms → (num_modalities, D, H, W)
        if self.transform is not None:
            all_volumes = self.transform(all_volumes)
            masked_volumes = self.transform(masked_volumes)
        else:
            all_volumes = torch.tensor(all_volumes, dtype=torch.float32)
            all_volumes = all_volumes.permute(3, 2, 0, 1).contiguous()
            masked_volumes = torch.tensor(masked_volumes, dtype=torch.float32)
            masked_volumes = masked_volumes.permute(3, 2, 0, 1).contiguous()
        return {
            'all_volumes': all_volumes,           # ground truth [4, D, H, W]
            'masked_volumes': masked_volumes,      # condition    [4, D, H, W]
            'avail_mask': torch.tensor(avail_mask, dtype=torch.float32),  # [4]
            'case_name': case_name,
        }

    def sample_conditions(self, batch_size: int):
        """Sample random masked conditions for visualization during training."""
        indexes = np.random.randint(0, len(self), batch_size)
        masked_list = []
        mask_list = []
        for i in indexes:
            item = self[i]
            masked_list.append(item['masked_volumes'].unsqueeze(0))
            mask_list.append(item['avail_mask'].unsqueeze(0))
        return {
            'masked_volumes': torch.cat(masked_list, 0).cuda(),
            'avail_mask': torch.cat(mask_list, 0).cuda(),
        }

