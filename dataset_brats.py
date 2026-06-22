import json
import os
import random
from glob import glob
from typing import List, Optional, Sequence
import nibabel as nib
import numpy as np
import torch
import torchio as tio
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset

class NiftiImageGenerator(Dataset):
    def __init__(self, imagefolder, input_size, depth_size, transform=None):
        self.imagefolder = imagefolder
        self.input_size = input_size
        self.depth_size = depth_size
        self.inputfiles = sorted(glob(os.path.join(imagefolder, '*.nii.gz')))
        self.scaler = MinMaxScaler()
        self.transform = transform

    def read_image(self, file_path):
        img = nib.load(file_path).get_fdata(dtype=np.float32)
        img = self.scaler.fit_transform(img.reshape(-1, img.shape[-1])).reshape(img.shape)
        return img

    def __len__(self):
        return len(self.inputfiles)

    def __getitem__(self, index):
        inputfile = self.inputfiles[index]
        img = self.read_image(inputfile)
        h, w, d = img.shape
        if h != self.input_size or w != self.input_size or d != self.depth_size:
            img = tio.ScalarImage(tensor=img[np.newaxis, ...])
            img = np.asarray(tio.Resize((self.input_size, self.input_size, self.depth_size))(img))[0]
        if self.transform is not None:
            img = self.transform(img)
        return img


class NiftiPairImageGenerator(Dataset):
    def __init__(
        self,
        input_folder: str,
        target_folder1: str,
        target_folder2: str,
        target_folder3: str,
        target_folder4: str,
        input_size: int,
        depth_size: int,
        input_channel: int = 3,
        transform=None,
        target_transform=None,
        full_channel_mask: bool = False,
        combine_output: bool = False,
    ):
        self.input_folder = input_folder
        self.target_folder1 = target_folder1
        self.target_folder2 = target_folder2
        self.target_folder3 = target_folder3
        self.target_folder4 = target_folder4
        self.pair_files = self.pair_file()
        self.input_size = input_size
        self.depth_size = depth_size
        self.input_channel = input_channel
        self.full_channel_mask = full_channel_mask
        self.combine_output = combine_output
        self.scaler = MinMaxScaler()
        self.transform = transform
        self.target_transform = target_transform

    def pair_file(self):
        input_files = sorted(glob(os.path.join(self.input_folder, '*.nii.gz')))
        pairs = []
        for input_file in input_files:
            base = os.path.basename(input_file)
            target_file1 = os.path.join(self.target_folder1, base)
            target_file2 = os.path.join(self.target_folder2, base)
            target_file3 = os.path.join(self.target_folder3, base)
            target_file4 = os.path.join(self.target_folder4, base)
            if all(os.path.exists(p) for p in [target_file1, target_file2, target_file3, target_file4]):
                pairs.append((input_file, target_file1, target_file2, target_file3, target_file4))
        return pairs

    def label2masks(self, masked_img):
        result_img = np.zeros(masked_img.shape + (4,), dtype=np.float32)
        result_img[masked_img == 1, 0] = 1
        result_img[masked_img == 2, 1] = 1
        result_img[masked_img == 4, 2] = 1
        result_img[..., 3] = (masked_img > 0).astype(np.float32)
        return result_img

    def read_image(self, file_path):
        img = nib.load(file_path).get_fdata(dtype=np.float32)
        if img.ndim == 3:
            img = self.scaler.fit_transform(img.reshape(-1, img.shape[-1])).reshape(img.shape)
        return img

    def resize_img(self, img):
        if img.shape != (self.input_size, self.input_size, self.depth_size):
            img = tio.ScalarImage(tensor=img[np.newaxis, ...])
            img = np.asarray(tio.Resize((self.input_size, self.input_size, self.depth_size))(img))[0]
        return img

    def resize_img_4d(self, input_img):
        h, w, d, c = input_img.shape
        if (h, w, d) == (self.input_size, self.input_size, self.depth_size):
            return input_img
        result_img = np.zeros((self.input_size, self.input_size, self.depth_size, c), dtype=np.float32)
        for ch in range(c):
            buff = input_img[..., ch]
            img = tio.ScalarImage(tensor=buff[np.newaxis, ...])
            img = np.asarray(tio.Resize((self.input_size, self.input_size, self.depth_size))(img))[0]
            result_img[..., ch] = img
        return result_img

    def __len__(self):
        return len(self.pair_files)

    def __getitem__(self, index):
        input_file, target_file1, target_file2, target_file3, target_file4 = self.pair_files[index]
        input_img = self.read_image(input_file)
        input_img = self.label2masks(input_img) if self.full_channel_mask else input_img
        input_img = self.resize_img(input_img) if not self.full_channel_mask else self.resize_img_4d(input_img)

        target_img1 = self.resize_img(self.read_image(target_file1))
        target_img2 = self.resize_img(self.read_image(target_file2))
        target_img3 = self.resize_img(self.read_image(target_file3))
        target_img4 = self.resize_img(self.read_image(target_file4))
        target_img = np.stack([target_img1, target_img2, target_img3, target_img4], axis=3)

        if self.transform is not None:
            input_img = self.transform(input_img)
        if self.target_transform is not None:
            target_img = self.target_transform(target_img)

        if self.combine_output:
            return torch.cat([target_img, input_img], 0)
        return {'input': input_img, 'target': target_img}


class NiftiPairImageGenerator3to1(Dataset):
    """3 modalities -> 1 target modality with optional modality dropout and ROI masks."""

    def __init__(
        self,
        data_root: str,
        cond_modalities: Optional[Sequence[str]] = None,
        target_modality: str = 'flair',
        input_size: int = 128,
        depth_size: int = 144,
        transform=None,
        target_transform=None,
        case_list: Optional[Sequence[str]] = None,
        normalize: bool = True,
        normalization: str = 'percentile',
        percentile_range=(0.5, 99.5),
        use_seg_mask: bool = True,
        modality_dropout_prob: float = 0.0,
        modality_dropout_max: int = 1,
        min_available_modalities: int = 2,
        training: bool = True,
    ):
        cond_modalities = list(cond_modalities or ['t1', 't1ce', 't2'])
        self.data_root = data_root
        self.cond_modalities = cond_modalities
        self.target_modality = target_modality
        self.input_size = input_size
        self.depth_size = depth_size
        self.transform = transform
        self.target_transform = target_transform
        self.normalize = normalize
        self.normalization = normalization
        self.percentile_range = percentile_range
        self.use_seg_mask = use_seg_mask
        self.modality_dropout_prob = modality_dropout_prob
        self.modality_dropout_max = max(0, modality_dropout_max)
        self.min_available_modalities = max(1, min_available_modalities)
        self.training = training

        self.cond_folders = [os.path.join(data_root, m) for m in self.cond_modalities]
        self.target_folder = os.path.join(data_root, self.target_modality)
        self.seg_folder = os.path.join(data_root, 'seg')

        for folder in self.cond_folders + [self.target_folder]:
            if not os.path.isdir(folder):
                raise FileNotFoundError(f'Modality folder not found: {folder}')

        if case_list is None:
            case_names = [os.path.basename(p) for p in sorted(glob(os.path.join(self.cond_folders[0], '*.nii.gz')))]
        else:
            case_names = sorted(list(case_list))

        self.case_names = []
        for case_name in case_names:
            target_path = os.path.join(self.target_folder, case_name)
            cond_ok = all(os.path.exists(os.path.join(cond_folder, case_name)) for cond_folder in self.cond_folders)
            seg_ok = (not self.use_seg_mask) or os.path.exists(os.path.join(self.seg_folder, case_name))
            if os.path.exists(target_path) and cond_ok and seg_ok:
                self.case_names.append(case_name)

        if len(self.case_names) == 0:
            raise RuntimeError('No valid cases found for the requested 3->1 dataset setup.')

    def __len__(self):
        return len(self.case_names)

    def read_image(self, file_path):
        try:
            return nib.load(file_path).get_fdata(dtype=np.float32)
        except (EOFError, OSError) as e:
            print(f'[WARN] Corrupted file {file_path}: {e}')
            return None

    def resize_img(self, img, is_label=False):
        if img.shape != (self.input_size, self.input_size, self.depth_size):
            scalar = tio.LabelMap if is_label else tio.ScalarImage
            img_tio = scalar(tensor=img[np.newaxis, ...])
            interp = 'nearest' if is_label else 'linear'
            img = np.asarray(tio.Resize((self.input_size, self.input_size, self.depth_size), image_interpolation=interp)(img_tio))[0]
        return img.astype(np.float32)

    def normalize_img(self, img):
        img = img.astype(np.float32)
        mask = img > 0
        lo, hi = 0.0, 1.0
        if not np.any(mask):
            return np.zeros_like(img, dtype=np.float32), lo, hi

        vals = img[mask]
        if self.normalization == 'zscore':
            mean = float(vals.mean())
            std = float(vals.std())
            std = std if std > 1e-6 else 1.0
            img_norm = np.zeros_like(img, dtype=np.float32)
            img_norm[mask] = (img[mask] - mean) / std
            img_norm = np.clip(img_norm, -5.0, 5.0)
            lo, hi = -5.0, 5.0
            img_norm = (img_norm - lo) / (hi - lo)
        else:
            lo = float(np.percentile(vals, self.percentile_range[0]))
            hi = float(np.percentile(vals, self.percentile_range[1]))
            img_norm = np.clip(img, lo, hi)
            if hi > lo:
                img_norm = (img_norm - lo) / (hi - lo)
            else:
                img_norm = np.zeros_like(img_norm, dtype=np.float32)
        img_norm = img_norm * 2.0 - 1.0
        return img_norm.astype(np.float32), lo, hi

    def _process_one(self, img, is_label=False):
        img = self.resize_img(img, is_label=is_label)
        if self.normalize and not is_label:
            img, lo, hi = self.normalize_img(img)
            return img, lo, hi
        return img.astype(np.float32), 0.0, 1.0

    def _make_roi_masks(self, target_img, seg_img=None):
        brain_mask = (target_img > -0.999).astype(np.float32)
        if seg_img is None:
            tumor_mask = np.zeros_like(brain_mask, dtype=np.float32)
        else:
            tumor_mask = (seg_img > 0).astype(np.float32)
        return brain_mask, tumor_mask

    def _apply_modality_dropout(self, cond_volumes):
        num_mods = cond_volumes.shape[-1]
        mask = np.ones((num_mods,), dtype=np.float32)
        if (not self.training) or self.modality_dropout_prob <= 0.0 or num_mods <= self.min_available_modalities:
            return cond_volumes, mask

        if random.random() >= self.modality_dropout_prob:
            return cond_volumes, mask

        max_drop = min(self.modality_dropout_max, num_mods - self.min_available_modalities)
        if max_drop <= 0:
            return cond_volumes, mask

        num_drop = random.randint(1, max_drop)
        drop_indices = random.sample(range(num_mods), num_drop)
        cond_volumes = cond_volumes.copy()
        for idx in drop_indices:
            cond_volumes[..., idx] = 0.0
            mask[idx] = 0.0
        return cond_volumes, mask

    def __getitem__(self, idx):
        case_name = self.case_names[idx]

        cond_volumes = []
        for cond_folder in self.cond_folders:
            img = self.read_image(os.path.join(cond_folder, case_name))
            if img is None:
                return self.__getitem__((idx + 1) % len(self))
            img, _, _ = self._process_one(img)
            cond_volumes.append(img)
        cond_volumes = np.stack(cond_volumes, axis=3)
        cond_volumes, cond_mask = self._apply_modality_dropout(cond_volumes)

        target_img = self.read_image(os.path.join(self.target_folder, case_name))
        if target_img is None:
            return self.__getitem__((idx + 1) % len(self))
        target_img, target_lo, target_hi = self._process_one(target_img)
        target_img = target_img[..., np.newaxis]

        seg_img = None
        if self.use_seg_mask:
            seg_img = self.read_image(os.path.join(self.seg_folder, case_name))
            if seg_img is not None:
                seg_img, _, _ = self._process_one(seg_img, is_label=True)
        brain_mask, tumor_mask = self._make_roi_masks(target_img[..., 0], seg_img)
        brain_mask = brain_mask[..., np.newaxis]
        tumor_mask = tumor_mask[..., np.newaxis]

        if self.transform is not None:
            cond_volumes = self.transform(cond_volumes)
        if self.target_transform is not None:
            target_img = self.target_transform(target_img)
            brain_mask = self.target_transform(brain_mask)
            tumor_mask = self.target_transform(tumor_mask)
        else:
            brain_mask = torch.tensor(brain_mask, dtype=torch.float32).permute(3, 2, 0, 1).contiguous()
            tumor_mask = torch.tensor(tumor_mask, dtype=torch.float32).permute(3, 2, 0, 1).contiguous()

        cond_mask_tensor = torch.tensor(cond_mask, dtype=torch.float32)
        return {
            'input': cond_volumes,
            'target': target_img,
            'target_lo': target_lo,
            'target_hi': target_hi,
            'brain_mask': brain_mask,
            'tumor_mask': tumor_mask,
            'cond_mask': cond_mask_tensor,
            'case_name': case_name,
        }

    def sample_conditions(self, batch_size: int):
        indexes = np.random.randint(0, len(self), batch_size)
        items = [self[i]['input'].unsqueeze(0) for i in indexes]
        return torch.cat(items, 0).cuda()


def discover_complete_cases(data_root: str, modalities: Sequence[str] = ('t1', 't1ce', 't2', 'flair')) -> List[str]:
    modality_dirs = [os.path.join(data_root, m) for m in modalities]
    for d in modality_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f'Modality folder not found: {d}')

    base_files = sorted(glob(os.path.join(modality_dirs[0], '*.nii.gz')))
    case_names = [os.path.basename(p) for p in base_files]
    complete = []
    for case_name in case_names:
        if all(os.path.exists(os.path.join(d, case_name)) for d in modality_dirs):
            complete.append(case_name)
    return complete


def make_split_case_lists(
    data_root: str,
    split_ratio=(0.8, 0.1, 0.1),
    seed: int = 42,
    split_json_path: Optional[str] = None,
):
    if split_json_path and os.path.exists(split_json_path):
        with open(split_json_path, 'r', encoding='utf-8') as f:
            split = json.load(f)
        return split['train'], split['val'], split['test']

    all_cases = discover_complete_cases(data_root)
    if len(all_cases) < 10:
        raise RuntimeError(f'Need more cases to create split. Found only {len(all_cases)} cases.')

    train_r, val_r, test_r = split_ratio
    if abs(train_r + val_r + test_r - 1.0) > 1e-6:
        raise ValueError('split_ratio must sum to 1.0')

    rng = random.Random(seed)
    all_cases = all_cases.copy()
    rng.shuffle(all_cases)

    n = len(all_cases)
    n_train = int(round(n * train_r))
    n_val = int(round(n * val_r))
    train_cases = sorted(all_cases[:n_train])
    val_cases = sorted(all_cases[n_train:n_train + n_val])
    test_cases = sorted(all_cases[n_train + n_val:])

    if split_json_path:
        os.makedirs(os.path.dirname(split_json_path), exist_ok=True)
        with open(split_json_path, 'w', encoding='utf-8') as f:
            json.dump({'train': train_cases, 'val': val_cases, 'test': test_cases}, f, indent=2)

    return train_cases, val_cases, test_cases
