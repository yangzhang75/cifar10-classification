import hashlib
import json
import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAIN_SHA = "6331e6d22ccf37a3f3923b4f3ca7465cbd74040ed8d24158b691a0b4339d1529"
VAL_SHA   = "f7e660968b9f8a523d6ece3a890cfa75d61ad1737c4ca34cc15a5a816eeebae6"


def _index_sha256(arr):
    return hashlib.sha256(np.asarray(arr, dtype='<i8').tobytes()).hexdigest()


def test_split_hashes_match_member_a():
    data = np.load(ROOT / 'splits' / 'indices.npz', allow_pickle=False)
    assert _index_sha256(data['train_idx']) == TRAIN_SHA
    assert _index_sha256(data['val_idx'])   == VAL_SHA


def test_split_no_overlap():
    data = np.load(ROOT / 'splits' / 'indices.npz', allow_pickle=False)
    assert len(np.intersect1d(data['train_idx'], data['val_idx'])) == 0


def test_split_sizes():
    data = np.load(ROOT / 'splits' / 'indices.npz', allow_pickle=False)
    assert len(data['train_idx']) == 40000
    assert len(data['val_idx'])   == 10000


def test_manifest_seed():
    manifest = json.loads((ROOT / 'splits' / 'manifest.json').read_text())
    assert manifest['seed'] == 1234
