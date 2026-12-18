"""
Pretraining dataset.

For each sample the dataset:
    1. Loads a CCTA volume (HU) and its coronary artery mask.
    2. Extracts an artery-centric 96^3 patch.
    3. Inserts synthetic plaques with the synthesis engine (synthesis.py).
    4. Applies Poisson (Beer-Lambert) acquisition noise.
    5. Converts HU to a 4-channel multi-window input.
    6. Applies geometric augmentation.

Returns the image (4, D, H, W), the lesion type and the lesion mask
(2, D, H, W): channel 0 = calcified, channel 1 = non-calcified.
"""

import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from scipy.ndimage import gaussian_filter

from synthesis import PlaqueSynthesizer, sample_noise_params


# =============================================================================
# Multi-Window Input Strategy
# =============================================================================

def apply_window(img_hu: np.ndarray, center: float, width: float) -> np.ndarray:
    """Apply CT windowing: clip HU values and normalize to [0, 1]."""
    low = center - width / 2
    high = center + width / 2
    clipped = np.clip(img_hu, low, high)
    return (clipped - low) / (high - low)


def get_multichannel_input(cta_hu: np.ndarray) -> np.ndarray:
    """
    Convert a single-channel HU volume (D, H, W) to a 4-channel input
    (4, D, H, W) using clinically motivated CT windows.

    Channels:
        0 - Fat            (WC=-100, WW=140)
        1 - Soft tissue    (WC=50,   WW=400)
        2 - Angiographic   (WC=350,  WW=700)
        3 - Calcification  (WC=500,  WW=2000)
    """
    windows = [
        (-100, 140),   # Fat
        (50, 400),     # Soft tissue
        (350, 700),    # Angiographic (contrast-enhanced lumen)
        (500, 2000),   # Calcification
    ]
    cta_hu = cta_hu.astype(np.float32)
    channels = [apply_window(cta_hu, wc, ww) for wc, ww in windows]
    return np.stack(channels, axis=0)


# =============================================================================
# Geometric Augmentation
# =============================================================================

class JointTransform3D:
    """Joint random flipping for image (C, D, H, W) and mask (2, D, H, W)."""

    def __call__(self, img_tensor: torch.Tensor, mask_tensor: torch.Tensor):
        img_np = img_tensor.numpy()
        mask_np = mask_tensor.numpy()

        for axis in [1, 2, 3]:  # spatial axes of (C, D, H, W)
            if random.random() > 0.5:
                img_np = np.flip(img_np, axis=axis).copy()
                mask_np = np.flip(mask_np, axis=axis).copy()

        return torch.from_numpy(img_np), torch.from_numpy(mask_np)


# =============================================================================
# Poisson Noise Simulation
# =============================================================================

def add_poisson_noise(
    ct_image: np.ndarray,
    I0: float = 1e5,
    L: float = 200.0,
    sigma_e: float = 2.0,
) -> np.ndarray:
    """
    Simulate realistic CCTA acquisition noise via a Beer-Lambert approximation.

    Args:
        ct_image: Input image in HU.
        I0: Incident photon count.
        L: Equivalent path length in mm.
        sigma_e: Electronic noise standard deviation in HU.

    Returns:
        Noisy image in HU.
    """
    mu_water = 0.02

    # HU -> linear attenuation coefficient
    mu = (ct_image + 1000.0) / 1000.0 * mu_water
    mu = np.clip(mu, 0, None)

    # Beer-Lambert: transmitted intensity
    I_clean = I0 * np.exp(-mu * L)

    # Poisson photon noise
    I_noisy = np.random.poisson(I_clean).astype(np.float32)
    I_noisy = np.clip(I_noisy, 1, None)

    # Back to HU
    mu_noisy = -np.log(I_noisy / I0) / L
    ct_noisy = (mu_noisy / mu_water * 1000.0) - 1000.0

    # Electronic noise
    ct_noisy += np.random.normal(0, sigma_e, ct_noisy.shape)

    # Mild smoothing
    ct_noisy = gaussian_filter(ct_noisy, sigma=0.3)

    return ct_noisy.astype(ct_image.dtype)


# =============================================================================
# Pretraining Dataset
# =============================================================================

class CORAPretrainingDataset(Dataset):
    """
    Self-supervised pretraining dataset for CORA.

    Args:
        excel_file: Path to an Excel file listing patient identifiers.
                    MUST contain only pretraining patients (all internal and
                    external test patients excluded).
        npz_root: Root directory containing preprocessed NPZ files.
        patch_shape: Spatial dimensions of extracted patches (D, H, W).
        min_mask_voxels: Min vessel mask voxels for artery-centric sampling.
    """

    def __init__(
        self,
        excel_file: str,
        npz_root: str,
        patch_shape=(96, 96, 96),
        min_mask_voxels: int = 50,
        id_column: str = "Deidentification Patient Name",
    ):
        self.df = pd.read_excel(excel_file)
        self.npz_root = npz_root
        self.patch_shape = np.array(patch_shape)
        self.min_mask_voxels = min_mask_voxels
        self.id_column = id_column

        self.synthesizer = PlaqueSynthesizer()
        self.augmentor = JointTransform3D()

    def __len__(self):
        return len(self.df)

    def _load_npz(self, name: str):
        """Load CCTA volume (HU) and coronary artery mask from NPZ file."""
        npz_path = os.path.join(self.npz_root, name, f"CTA_{name}.npz")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"NPZ file not found: {npz_path}")
        data = np.load(npz_path)
        return data["CTA_HU"], data["CA"]

    def _extract_patch(self, volume: np.ndarray, center: np.ndarray, shape: np.ndarray):
        """Extract a patch centered at the given coordinate with zero-padding."""
        start = center - shape // 2
        end = start + shape

        pad_before = np.maximum(-start, 0)
        pad_after = np.maximum(end - np.array(volume.shape), 0)
        padding = tuple((b, a) for b, a in zip(pad_before, pad_after))

        padded = np.pad(volume, padding, mode="constant", constant_values=volume.min())

        start += pad_before
        end += pad_before
        return padded[start[0]:end[0], start[1]:end[1], start[2]:end[2]]

    def __getitem__(self, idx):
        try:
            name = str(self.df.iloc[idx][self.id_column])
            image_hu, mask = self._load_npz(name)

            # Artery-centric sampling: anchor patch center to a vessel voxel
            mask_coords = np.argwhere(mask > 0)
            if len(mask_coords) < self.min_mask_voxels:
                center = np.array(image_hu.shape) // 2
            else:
                center = mask_coords[random.randint(0, len(mask_coords) - 1)]

            patch_hu = self._extract_patch(image_hu, center, self.patch_shape)
            patch_mask = self._extract_patch(mask, center, self.patch_shape)
            del image_hu, mask

            # Synthesize lesions, then acquisition noise drawn per patch
            img_aug_hu, label, lesion_mask = self.synthesizer(patch_hu, patch_mask)
            img_aug_hu = add_poisson_noise(img_aug_hu, **sample_noise_params())

            # Convert to multi-channel input
            img_multi = get_multichannel_input(img_aug_hu)

            img_tensor = torch.from_numpy(img_multi).float()
            mask_tensor = torch.from_numpy(lesion_mask).float()

            img_tensor, mask_tensor = self.augmentor(img_tensor, mask_tensor)

            return img_tensor, torch.tensor([label], dtype=torch.float32), mask_tensor

        except Exception as e:
            print(f"[Warning] Error loading index {idx}: {e}. Sampling a replacement.")
            return self.__getitem__(random.randint(0, len(self.df) - 1))
