"""Tensors from A's split plus batched, on-device data augmentation.

Images stay uint8 NCHW on the training device; augmentation runs per batch on
that device (much faster on Colab than per-image PIL transforms). Random
augmentation is applied to training batches only; validation/test batches are
only scaled to [0,1] and normalised with A's training-only RGB mean/std.

Augmentation conditions compared in Part D:
  none              no augmentation
  flip              random horizontal flip (p = 0.5)
  crop              random 32x32 crop from the image zero-padded by 4 px
  crop_flip         crop + flip (the standard CIFAR recipe)
  crop_flip_cutout  crop + flip + Cutout (one 16x16 square set to the mean)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from .a_bridge import a_data, training_rgb_stats

AUGMENTATIONS = {
    'none': (),
    'flip': ('flip',),
    'crop': ('crop',),
    'crop_flip': ('crop', 'flip'),
    'crop_flip_cutout': ('crop', 'flip', 'cutout'),
}


def nhwc_uint8_to_tensor(images: np.ndarray) -> torch.Tensor:
    """uint8 (N,32,32,3) RGB -> uint8 (N,3,32,32) tensor."""
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError('Expected uint8 NHWC RGB images.')
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous()


@lru_cache(maxsize=4)
def load_split_tensors(split: str, limit: int | None = None):
    """(images uint8 NCHW, labels int64, sample_ids int64) via A's ``load_split``.

    ``limit`` keeps the first N rows and exists only for smoke tests; runs that
    use it are flagged as debug and are never eligible for model selection.
    """
    images, labels, ids = a_data.load_split(split)
    if limit is not None:
        images, labels, ids = images[:limit], labels[:limit], ids[:limit]
    return (nhwc_uint8_to_tensor(images), torch.from_numpy(labels.astype(np.int64)),
            torch.from_numpy(ids.astype(np.int64)))


def random_crop(x: torch.Tensor, pad: int, generator: torch.Generator) -> torch.Tensor:
    n, _, h, w = x.shape
    padded = F.pad(x, (pad, pad, pad, pad))  # zero padding, like torchvision RandomCrop(padding=4)
    oy = torch.randint(0, 2 * pad + 1, (n,), device=x.device, generator=generator)
    ox = torch.randint(0, 2 * pad + 1, (n,), device=x.device, generator=generator)
    return crop_at(padded, oy, ox, h, w)


def crop_at(padded: torch.Tensor, oy: torch.Tensor, ox: torch.Tensor, h: int, w: int) -> torch.Tensor:
    n = padded.shape[0]
    rows = oy[:, None] + torch.arange(h, device=padded.device)
    cols = ox[:, None] + torch.arange(w, device=padded.device)
    batch = torch.arange(n, device=padded.device)[:, None, None]
    out = padded.permute(0, 2, 3, 1)[batch, rows[:, :, None], cols[:, None, :]]
    return out.permute(0, 3, 1, 2).contiguous()


def random_flip(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    flip = torch.rand(x.shape[0], device=x.device, generator=generator) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)


def cutout(x: torch.Tensor, size: int, generator: torch.Generator) -> torch.Tensor:
    """Zero one size x size square per image (centre may be near the border, so it can be clipped)."""
    n, _, h, w = x.shape
    cy = torch.randint(0, h, (n,), device=x.device, generator=generator)
    cx = torch.randint(0, w, (n,), device=x.device, generator=generator)
    ys = torch.arange(h, device=x.device)[None, :]
    xs = torch.arange(w, device=x.device)[None, :]
    in_y = (ys >= (cy - size // 2)[:, None]) & (ys < (cy + size - size // 2)[:, None])
    in_x = (xs >= (cx - size // 2)[:, None]) & (xs < (cx + size - size // 2)[:, None])
    mask = in_y[:, :, None] & in_x[:, None, :]
    return x.masked_fill(mask[:, None], 0.0)


class BatchTransform:
    """uint8 batch -> normalised float batch, with optional training augmentation."""

    def __init__(self, augment: str = 'none', *, pad: int = 4, cutout_size: int = 16,
                 mean=None, std=None):
        if augment not in AUGMENTATIONS:
            raise ValueError(f'Unknown augmentation {augment!r}; choose from {sorted(AUGMENTATIONS)}')
        if mean is None or std is None:
            mean, std = training_rgb_stats()
        self.ops = AUGMENTATIONS[augment]
        self.augment, self.pad, self.cutout_size = augment, pad, cutout_size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)

    def __call__(self, x_uint8: torch.Tensor, *, train: bool,
                 generator: torch.Generator | None = None) -> torch.Tensor:
        x = x_uint8.float().div_(255.0)
        if train and self.ops:
            if generator is None:
                raise ValueError('Training augmentation needs an explicit generator for reproducibility.')
            if 'crop' in self.ops:
                x = random_crop(x, self.pad, generator)
            if 'flip' in self.ops:
                x = random_flip(x, generator)
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        if train and 'cutout' in self.ops:
            x = cutout(x, self.cutout_size, generator)  # 0 after normalisation = training mean colour
        return x
