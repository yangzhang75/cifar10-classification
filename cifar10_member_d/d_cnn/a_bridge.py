"""Single entry point to Member A's data protocol.

Part D never re-splits data: it imports A's loader (``cifar10_member_a/src``),
A's stored split and A's training-only RGB statistics. The expected split
hashes are pinned here so that an accidentally regenerated split is caught.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

D_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = D_ROOT.parent
A_ROOT = Path(os.environ.get('CIFAR10_MEMBER_A_ROOT', REPO_ROOT / 'cifar10_member_a')).resolve()

if not (A_ROOT / 'src' / 'data.py').exists():
    raise ImportError(f"Member A's package not found at {A_ROOT}. "
                      'Set CIFAR10_MEMBER_A_ROOT to the cifar10_member_a folder.')
if str(A_ROOT) not in sys.path:
    sys.path.insert(0, str(A_ROOT))

from src import data as a_data  # noqa: E402  (Member A's canonical loader)

# Hashes from cifar10_member_a/splits/manifest.json (seed 1234, 40k/10k stratified).
TEAM_TRAIN_SHA256 = '6331e6d22ccf37a3f3923b4f3ca7465cbd74040ed8d24158b691a0b4339d1529'
TEAM_VAL_SHA256 = 'f7e660968b9f8a523d6ece3a890cfa75d61ad1737c4ca34cc15a5a816eeebae6'
CLASS_NAMES = tuple(a_data.CLASS_NAMES)
N_CLASSES = len(CLASS_NAMES)
N_TEST = 10000


def split_manifest() -> dict:
    """A's split manifest, checked against the pinned team hashes (no image data read)."""
    manifest = json.loads((A_ROOT / 'splits' / 'manifest.json').read_text())
    if (manifest['train_indices_sha256'] != TEAM_TRAIN_SHA256
            or manifest['validation_indices_sha256'] != TEAM_VAL_SHA256):
        raise ValueError("Member A's split manifest differs from the team split; do not regenerate it.")
    return manifest


def stored_split_indices():
    """(train_idx, val_idx) read from A's indices.npz and verified against the pinned hashes."""
    import numpy as np
    with np.load(A_ROOT / 'splits' / 'indices.npz', allow_pickle=False) as source:
        train_idx, val_idx = source['train_idx'], source['val_idx']
    if a_data.index_sha256(train_idx) != TEAM_TRAIN_SHA256 or a_data.index_sha256(val_idx) != TEAM_VAL_SHA256:
        raise ValueError('splits/indices.npz does not match the team split hashes.')
    return train_idx, val_idx


def training_rgb_stats():
    """Per-channel mean/std on the 0-1 scale, fitted by A on the 40k training images only."""
    stats = json.loads((A_ROOT / 'outputs' / 'eda_stats.json').read_text())
    return stats['training_rgb_mean_0_to_1'], stats['training_rgb_std_0_to_1']
