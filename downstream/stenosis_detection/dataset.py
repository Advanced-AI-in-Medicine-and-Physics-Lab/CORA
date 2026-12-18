"""
Data for stenosis / plaque detection.

One NPZ per case (0.5 mm isotropic, arrays in (z, y, x)):
    image        int16 HU
    vessel       uint8 coronary artery mask
    label_pixel  uint8 0 background, 1 non-calcified, 2 calcified, 3 unknown type
    boxes        int32 (N, 8): class (1 / 2 / 3), z0, y0, x0, z1, y1, x1 (inclusive), instance id
    calc_only    bool, True when only calcified plaque was annotated in this case

The model has two output channels: 0 = calcified, 1 = non-calcified.
"""

import csv
import os
import random

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

WINDOWS = [(-100, 140), (50, 400), (350, 700), (500, 2000)]  # fat, soft tissue, angiographic, calcification
CHANNELS = ("calcified", "noncalcified")
CLASS_OF_CHANNEL = (2, 1)  # label_pixel / boxes class value of each output channel
STRUCTURE = ndimage.generate_binary_structure(3, 3)  # 26-connectivity
VOXEL_MM = 0.5


def multi_window(hu):
    """HU (D, H, W), array or tensor -> 4-channel input (4, D, H, W) in [0, 1]."""
    out = [((hu - (center - width / 2)) / width).clip(0, 1) for center, width in WINDOWS]
    return torch.stack(out) if torch.is_tensor(hu) else np.stack(out)


def list_cases(data_dir, split_csv, split):
    """NPZ paths of one split; the CSV has the columns `case` and `split` (train / val / test)."""
    with open(split_csv) as f:
        return [os.path.join(data_dir, r["case"] + ".npz") for r in csv.DictReader(f) if r["split"] == split]


def load_case(path, keys=("image", "vessel", "label_pixel", "boxes", "calc_only")):
    with np.load(path) as z:
        return {k: z[k] for k in keys}


def targets_and_ignore(label_pixel, calc_only):
    """
    Target and ignore masks, both (2, ...). Plaque of unknown type is ignored
    in both channels; the non-calcified channel is ignored in cases where only
    calcified plaque was annotated.
    """
    target = np.stack([label_pixel == CLASS_OF_CHANNEL[c] for c in range(2)])
    unknown = label_pixel == 3
    ignore = np.stack([unknown, unknown.copy()])
    if bool(calc_only):
        ignore[1] = True
    return target.astype(np.float32), ignore.astype(np.float32)


class StenosisTrainSet(Dataset):
    """
    Coronary-guided patch sampling. The patch centre is drawn from
        plaque            a plaque voxel
        vessel, no plaque a coronary voxel farther than NEG_CLEAR_MM from every annotation box
        background        a voxel farther than BG_CLEAR_MM from the coronary mask
    with the probabilities `probs`; an empty pool falls back to the next one.
    """
    NEG_CLEAR_MM = 5.0
    BG_CLEAR_MM = 10.0

    def __init__(self, files, patch, samples_per_case, probs=(0.5, 0.4, 0.1), jitter_frac=0.125):
        self.files, self.patch, self.samples = files, np.array(patch), samples_per_case
        self.probs, self.jitter_frac = np.array(probs) / np.sum(probs), jitter_frac

    def __len__(self):
        return len(self.files)

    @staticmethod
    def _plaque_pool(d):
        if bool(d["calc_only"]):
            return d["label_pixel"] == 2
        return (d["label_pixel"] == 1) | (d["label_pixel"] == 2)

    def _vessel_pool(self, d):
        near = np.zeros(d["vessel"].shape, bool)
        g = int(round(self.NEG_CLEAR_MM / VOXEL_MM))
        for b in d["boxes"]:
            near[max(0, b[1] - g):b[4] + g + 1, max(0, b[2] - g):b[5] + g + 1, max(0, b[3] - g):b[6] + g + 1] = True
        return (d["vessel"] > 0) & ~near

    def _background_center(self, d):
        coarse = d["vessel"][::4, ::4, ::4] > 0
        far = ~ndimage.binary_dilation(coarse, structure=STRUCTURE,
                                       iterations=max(1, int(round(self.BG_CLEAR_MM / (4 * VOXEL_MM)))))
        idx = np.argwhere(far)
        if not len(idx):
            return None
        c = idx[random.randrange(len(idx))] * 4 + np.random.randint(0, 4, 3)
        return np.minimum(c, np.array(d["vessel"].shape) - 1)

    def _center(self, d):
        kind = np.random.choice(3, p=self.probs)
        c = None
        for k in list(range(kind, 3)) + list(range(kind)):
            if k == 2:
                c = self._background_center(d)
            else:
                idx = np.argwhere(self._plaque_pool(d) if k == 0 else self._vessel_pool(d))
                c = idx[random.randrange(len(idx))] if len(idx) else None
            if c is not None:
                break
        if c is None:
            c = np.array(d["image"].shape) // 2
        j = (self.patch * self.jitter_frac).astype(int)
        return c + np.array([random.randint(-a, a) for a in j])

    def _crop(self, arr, center, fill):
        start = center - self.patch // 2
        out = np.full(tuple(self.patch), fill, dtype=arr.dtype)
        src_lo = np.maximum(start, 0)
        src_hi = np.minimum(start + self.patch, arr.shape)
        dst_lo = src_lo - start
        dst_hi = dst_lo + (src_hi - src_lo)
        if (src_hi > src_lo).all():
            out[tuple(slice(a, b) for a, b in zip(dst_lo, dst_hi))] = arr[tuple(slice(a, b) for a, b in zip(src_lo, src_hi))]
        return out

    def __getitem__(self, i):
        d = load_case(self.files[i])
        images, targets, ignores = [], [], []
        for _ in range(self.samples):
            c = self._center(d)
            tgt, ign = targets_and_ignore(self._crop(d["label_pixel"], c, 0), d["calc_only"])
            hu = self._crop(d["image"], c, -1024).astype(np.float32)
            if random.random() < 0.3:  # mild intensity augmentation in HU
                hu = hu * random.uniform(0.9, 1.1) + random.uniform(-20, 20)
            img = multi_window(hu)
            if random.random() < 0.2:
                img = (img + np.random.normal(0, 0.02, img.shape)).clip(0, 1)
            for ax in (1, 2, 3):
                if random.random() < 0.5:
                    img, tgt, ign = np.flip(img, ax), np.flip(tgt, ax), np.flip(ign, ax)
            images.append(np.ascontiguousarray(img, dtype=np.float32))
            targets.append(np.ascontiguousarray(tgt))
            ignores.append(np.ascontiguousarray(ign))
        return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(targets)), torch.from_numpy(np.stack(ignores))


def collate(batch):
    return tuple(torch.cat([b[k] for b in batch]) for k in range(3))
