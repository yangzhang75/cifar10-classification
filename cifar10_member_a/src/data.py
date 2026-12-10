"""Canonical CIFAR-10 loader. Default operations never deserialize test_batch."""
from __future__ import annotations
import hashlib
import json
import pickle
import tarfile
import urllib.request
from functools import lru_cache
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / 'data'
SPLIT_ROOT = ROOT / 'splits'
SEED = 1234
N_VAL = 10000
ARCHIVE = 'cifar-10-python.tar.gz'
URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
ARCHIVE_MD5 = 'c58f30108f718f92721af3b95e74349a'
CLASS_NAMES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')
MEMBER_MD5 = {
 'data_batch_1':'c99cafc152244af753f735de768cd75f',
 'data_batch_2':'d4bba439e000b95fd0a9bffe97cbabec',
 'data_batch_3':'54ebc095f3ab1f0389bbae665268c751',
 'data_batch_4':'634d18415352ddfa80567beed471001a',
 'data_batch_5':'482c414d41f54cd18b22e5b47cb7c3cb',
 'test_batch':'40351d587109b95175f43aff81a1287e',
 'batches.meta':'5ff9c542aee3614f3951f8cda6e48888',
}

def digest_file(path, algorithm='sha256'):
    digest = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def index_sha256(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()

def download_cifar10(data_root=DATA_ROOT):
    """Download the official archive and verify its published MD5 before use."""
    path = Path(data_root) / 'raw' / ARCHIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if digest_file(path, 'md5') != ARCHIVE_MD5:
            raise ValueError(f'Checksum mismatch: {path}. Remove it and download again.')
        return path
    temporary = path.with_suffix(path.suffix + '.part')
    request = urllib.request.Request(URL, headers={'User-Agent':'CS178-CIFAR10/1.0'})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open('wb') as out:
        for chunk in iter(lambda: response.read(1024 * 1024), b''):
            out.write(chunk)
    if digest_file(temporary, 'md5') != ARCHIVE_MD5:
        temporary.unlink(missing_ok=True)
        raise ValueError('Official CIFAR-10 archive checksum verification failed.')
    temporary.replace(path)
    return path

def _read_members(archive, names):
    records = []
    # Read only specifically named, verified members; do not extract paths.
    with tarfile.open(archive, 'r:gz') as bundle:
        for name in names:
            stream = bundle.extractfile(f'cifar-10-batches-py/{name}')
            if stream is None:
                raise ValueError(f'Missing CIFAR-10 member: {name}')
            raw = stream.read()
            if hashlib.md5(raw).hexdigest() != MEMBER_MD5[name]:
                raise ValueError(f'CIFAR-10 member checksum mismatch: {name}')
            # Pickle is read only after checking the official archive and member hashes.
            records.append(pickle.loads(raw, encoding='latin1'))
    pixels = np.concatenate([r['data'] for r in records])
    labels = np.concatenate([np.asarray(r['labels'], dtype=np.int64) for r in records])
    images = pixels.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, labels

@lru_cache(maxsize=2)
def load_official_train(data_root=DATA_ROOT):
    """Official 50,000 examples, in batch_1 ... batch_5 order; uint8 NHWC."""
    archive = download_cifar10(data_root)
    images, labels = _read_members(archive, [f'data_batch_{i}' for i in range(1, 6)])
    if images.shape != (50000, 32, 32, 3) or labels.shape != (50000,):
        raise ValueError('Unexpected official training data shape.')
    return images, labels

def load_official_test(data_root=DATA_ROOT, *, allow_test=False):
    """Explicit opt-in for the team's final evaluation, not for tuning or EDA."""
    if not allow_test:
        raise PermissionError('Test set is sealed. Use the explicit final-evaluation command.')
    return _read_members(download_cifar10(data_root), ['test_batch'])

def validate_partition(train_idx, val_idx, n=50000):
    train_idx, val_idx = np.asarray(train_idx), np.asarray(val_idx)
    if train_idx.ndim != 1 or val_idx.ndim != 1:
        raise ValueError('Partition indices must be 1D.')
    if not np.issubdtype(train_idx.dtype, np.integer) or not np.issubdtype(val_idx.dtype, np.integer):
        raise ValueError('Partition indices must be integers.')
    all_idx = np.concatenate([train_idx, val_idx])
    if len(all_idx) != n or not np.array_equal(np.sort(all_idx), np.arange(n)):
        raise ValueError('Training and validation indices must cover every training image exactly once.')

def ensure_splits(data_root=DATA_ROOT, split_root=SPLIT_ROOT, *, seed=SEED, n_val=N_VAL):
    _, y = load_official_train(data_root)
    folder = Path(split_root)
    folder.mkdir(parents=True, exist_ok=True)
    path, manifest_path = folder/'indices.npz', folder/'manifest.json'
    if path.exists() != manifest_path.exists():
        raise ValueError('Incomplete split artifacts. Restore both indices.npz and manifest.json.')
    if path.exists():
        with np.load(path, allow_pickle=False) as source:
            train_idx, val_idx = source['train_idx'], source['val_idx']
        manifest = json.loads(manifest_path.read_text())
        if manifest['seed'] != seed or manifest['n_validation'] != n_val:
            raise ValueError('Existing team split differs from requested settings; do not silently overwrite it.')
    else:
        train_idx, val_idx = train_test_split(
            np.arange(len(y)), test_size=n_val, random_state=seed, shuffle=True, stratify=y)
        train_idx, val_idx = train_idx.astype(np.int64), val_idx.astype(np.int64)
        manifest = {
            'dataset':'CIFAR-10 Python version', 'seed':seed,
            'n_training':len(train_idx), 'n_validation':len(val_idx),
            'n_official_test':10000, 'official_archive_md5':ARCHIVE_MD5,
            'official_order':'data_batch_1, ..., data_batch_5; preserve row order in each batch',
            'train_indices_sha256':index_sha256(train_idx),
            'validation_indices_sha256':index_sha256(val_idx),
            'training_counts':np.bincount(y[train_idx], minlength=10).tolist(),
            'validation_counts':np.bincount(y[val_idx], minlength=10).tolist(),
            'test_policy':'Official test_batch is excluded from EDA and tuning; final evaluation only.',
        }
        np.savez_compressed(path, train_idx=train_idx, val_idx=val_idx)
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    validate_partition(train_idx, val_idx, len(y))
    if index_sha256(train_idx) != manifest['train_indices_sha256'] or index_sha256(val_idx) != manifest['validation_indices_sha256']:
        raise ValueError('Stored split indices do not match their manifest hashes.')
    return train_idx, val_idx, manifest

def load_split(split, data_root=DATA_ROOT, split_root=SPLIT_ROOT, *, flatten=False, unit_scale=False):
    """Return (features, labels, sample_ids); split must be 'train' or 'val'.

    Raw features: uint8 (N,32,32,3), RGB. Flattened features: HWC order.
    unit_scale=True returns float32 / 255. IDs always reference official train rows.
    """
    if split not in {'train','val'}:
        raise ValueError("split must be 'train' or 'val'; test data require explicit opt-in.")
    images, labels = load_official_train(data_root)
    train_idx, val_idx, _ = ensure_splits(data_root, split_root)
    ids = train_idx if split == 'train' else val_idx
    X = images[ids]
    if flatten:
        X = X.reshape(len(X), -1)
    if unit_scale:
        X = X.astype(np.float32) / np.float32(255)
    return X, labels[ids].copy(), ids.copy()
