"""Train one MLP configuration on A's 40k training split and score it on A's 10k validation split.

Each run lives in ``<runs_dir>/<run_id>/``; ``metrics.json`` is written last and marks
a finished run, so a restarted search skips it. The official test set is never opened here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .bridge import (AUGMENTATIONS, CLASS_NAMES, N_CLASSES, TEAM_TRAIN_SHA256, TEAM_VAL_SHA256, BatchTransform,
                     a_data, atomic_write_text, classification_metrics, confusion, load_split_tensors,
                     split_manifest, write_json, write_predictions)
from .model import count_parameters, mlp

DEFAULT_CONFIG = {
    'model': 'mlp',
    'hidden': [1024, 512],
    'dropout': 0.0,
    'augment': 'none',
    'epochs': 40,
    'batch_size': 128,
    'optimizer': 'sgd',
    'lr': 0.05,
    'momentum': 0.9,
    'nesterov': True,
    'weight_decay': 5e-4,
    'warmup_epochs': 1,
    'seed': 0,
}
HYPERPARAMETERS = tuple(DEFAULT_CONFIG)
MLP_AUGMENTATIONS = ('none', 'flip', 'crop_flip')  # cutout is a CNN-specific trick; not searched for the MLP
FINAL_WEIGHTS = 'model_final.pt'


def full_config(overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in (overrides or {}).items():
        if key not in DEFAULT_CONFIG:
            raise KeyError(f'Unknown hyperparameter {key!r}')
        cfg[key] = value
    cfg['hidden'] = [int(h) for h in cfg['hidden']]
    if cfg['augment'] not in AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation {cfg['augment']!r}")
    if cfg['model'] != 'mlp' or cfg['optimizer'] != 'sgd':
        raise ValueError('Only an MLP trained with SGD is implemented.')
    return cfg


def arch_name(hidden) -> str:
    return '-'.join(str(h) for h in hidden)


def run_id(cfg: dict, limit_train=None, limit_val=None) -> str:
    """Readable, deterministic name; the hash covers every hyperparameter."""
    key = json.dumps({**{k: cfg[k] for k in HYPERPARAMETERS},
                      'limit_train': limit_train, 'limit_val': limit_val}, sort_keys=True)
    short = hashlib.sha256(key.encode()).hexdigest()[:8]
    debug = '_DEBUG' if (limit_train or limit_val) else ''
    return (f"h{arch_name(cfg['hidden'])}_do{cfg['dropout']:g}_{cfg['augment']}_lr{cfg['lr']:g}"
            f"_wd{cfg['weight_decay']:g}_e{cfg['epochs']}_s{cfg['seed']}{debug}_{short}")


def lr_lambda(warmup_steps: int, total_steps: int):
    """Linear warm-up, then cosine decay to zero (per optimisation step); same schedule as D."""
    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return factor


def pick_device(device=None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def device_name(device: torch.device) -> str:
    if device.type == 'cuda':
        return torch.cuda.get_device_name(device)
    if device.type == 'mps':
        return f'mps ({platform.processor() or platform.machine()})'
    return f'cpu ({platform.processor() or platform.machine()})'


@torch.no_grad()
def predict(model, images_uint8, transform, batch_size=2000):
    """Logits for uint8 NCHW images (already on the model's device); eval mode, no augmentation."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(images_uint8), batch_size):
        xb = transform(images_uint8[start:start + batch_size].to(device), train=False)
        out.append(model(xb).float())
    return torch.cat(out)


def _write_diverged(out, rid, cfg, manifest, epoch, history, n_train, n_val, n_params, device) -> dict:
    atomic_write_text(out / 'history.csv', pd.DataFrame(history).to_csv(index=False))
    metrics = {
        'run_id': rid, 'config': cfg, 'debug_subset': n_train != 40000 or n_val != 10000,
        'diverged': True, 'diverged_at_epoch': epoch,
        'n_train': int(n_train), 'n_val': int(n_val),
        'validation_accuracy': None, 'validation_macro_f1': None, 'train_accuracy_clean': None,
        'generalization_gap': None, 'final_train_loss': None, 'final_val_loss': None,
        'train_seconds': float(sum(h['seconds'] for h in history)), 'parameters': n_params,
        'device': device_name(device), 'torch_version': torch.__version__,
        'training_indices_sha256': manifest['train_indices_sha256'],
        'validation_indices_sha256': manifest['validation_indices_sha256'],
        'test_evaluated': False,
    }
    write_json(out / 'metrics.json', metrics)
    return metrics


def train_run(overrides: dict | None, runs_dir, *, device=None, limit_train=None, limit_val=None,
              log=print) -> dict:
    cfg = full_config(overrides)
    rid = run_id(cfg, limit_train, limit_val)
    out = Path(runs_dir) / rid
    if (out / 'metrics.json').exists():
        log(f'[skip] {rid} already finished')
        return json.loads((out / 'metrics.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', {'run_id': rid, 'config': cfg,
                                     'limit_train': limit_train, 'limit_val': limit_val})

    manifest = split_manifest()
    device = pick_device(device)
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    x_train, y_train, train_ids = load_split_tensors('train', limit_train)
    x_val, y_val, val_ids = load_split_tensors('val', limit_val)
    if limit_train is None and a_data.index_sha256(train_ids.numpy()) != TEAM_TRAIN_SHA256:
        raise ValueError('Training IDs do not match the team split.')
    if limit_val is None and a_data.index_sha256(val_ids.numpy()) != TEAM_VAL_SHA256:
        raise ValueError('Validation IDs do not match the team split.')
    x_train, y_train, x_val_dev = x_train.to(device), y_train.to(device), x_val.to(device)

    transform = BatchTransform(cfg['augment'])
    model = mlp(cfg['hidden'], N_CLASSES, cfg['dropout']).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'],
                                nesterov=cfg['nesterov'], weight_decay=cfg['weight_decay'])
    n_train, bs = len(x_train), cfg['batch_size']
    steps_per_epoch = math.ceil(n_train / bs)
    total_steps = cfg['epochs'] * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(cfg['warmup_epochs'] * steps_per_epoch, total_steps))
    criterion = nn.CrossEntropyLoss()

    log(f'[train] {rid} on {device} ({n_train} train / {len(x_val)} val, {count_parameters(model):,} params)')
    history, elapsed = [], 0.0
    for epoch in range(cfg['epochs']):
        t0 = time.time()
        model.train()
        # Per-epoch generators derived from (seed, epoch), as in D: order and augmentation are reproducible.
        order_gen = torch.Generator().manual_seed(cfg['seed'] * 1_000_003 + epoch)
        aug_gen = torch.Generator(device=device).manual_seed(cfg['seed'] * 1_000_003 + 500_009 + epoch)
        perm = torch.randperm(n_train, generator=order_gen).to(device)
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        for start in range(0, n_train, bs):
            idx = perm[start:start + bs]
            xb = transform(x_train[idx], train=True, generator=aug_gen)
            yb = y_train[idx]
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach() * len(idx)
            correct += (logits.argmax(1) == yb).sum()
        train_loss = loss_sum.item() / n_train
        if not math.isfinite(train_loss):
            # Learning rate too large: record the run as diverged (never selectable) and stop.
            log(f'[diverged] {rid}: training loss became {train_loss} at epoch {epoch + 1}')
            return _write_diverged(out, rid, cfg, manifest, epoch + 1, history, n_train, len(y_val),
                                   count_parameters(model), device)
        val_logits = predict(model, x_val_dev, transform)
        val_loss = nn.functional.cross_entropy(val_logits, y_val.to(device)).item()
        val_acc = (val_logits.argmax(1).cpu() == y_val).float().mean().item()
        seconds = time.time() - t0
        elapsed += seconds
        history.append({'epoch': epoch + 1, 'lr_end': scheduler.get_last_lr()[0],
                        'train_loss': train_loss, 'train_acc_batches': correct.item() / n_train,
                        'val_loss': val_loss, 'val_acc': val_acc, 'seconds': seconds})
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == cfg['epochs']:
            log(f"  epoch {epoch + 1:3d}/{cfg['epochs']}  train_loss {train_loss:.4f}  "
                f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  ({seconds:.1f}s)")

    # Final model = weights after the last epoch (fixed budget, no epoch picked on validation), as in D.
    val_logits = predict(model, x_val_dev, transform).cpu()
    val_pred = val_logits.argmax(1).numpy()
    train_pred = predict(model, x_train, transform).argmax(1).cpu().numpy()
    val_m = classification_metrics(y_val.numpy(), val_pred, N_CLASSES)
    train_m = classification_metrics(y_train.cpu().numpy(), train_pred, N_CLASSES)

    weights = out / FINAL_WEIGHTS
    tmp = weights.with_name(weights.name + '.tmp')
    torch.save({'model': copy.deepcopy(model).cpu().state_dict(), 'config': cfg, 'run_id': rid,
                'normalisation': {'mean': transform.mean.flatten().tolist(),
                                  'std': transform.std.flatten().tolist()},
                'training_indices_sha256': manifest['train_indices_sha256']}, tmp)
    tmp.replace(weights)
    write_predictions(out / 'validation_predictions.csv', val_ids.numpy(), y_val.numpy(), val_pred)
    np.save(out / 'validation_confusion.npy', confusion(y_val.numpy(), val_pred, N_CLASSES))
    atomic_write_text(out / 'history.csv', pd.DataFrame(history).to_csv(index=False))

    metrics = {
        'run_id': rid, 'config': cfg,
        'debug_subset': bool(limit_train or limit_val),
        'diverged': False,
        'n_train': int(n_train), 'n_val': int(len(y_val)),
        'validation_accuracy': val_m['accuracy'],
        'validation_macro_f1': val_m['macro_f1'],
        'validation_per_class_recall': dict(zip(CLASS_NAMES, val_m['per_class_recall'])),
        'train_accuracy_clean': train_m['accuracy'],
        'generalization_gap': train_m['accuracy'] - val_m['accuracy'],
        'final_train_loss': history[-1]['train_loss'],
        'final_val_loss': history[-1]['val_loss'],
        'train_seconds': elapsed,
        'parameters': count_parameters(model),
        'device': device_name(device),
        'torch_version': torch.__version__,
        'training_indices_sha256': manifest['train_indices_sha256'],
        'validation_indices_sha256': manifest['validation_indices_sha256'],
        'selected_epoch': 'last (fixed budget, no early stopping)',
        'test_evaluated': False,
    }
    write_json(out / 'metrics.json', metrics)  # completion marker, written last
    log(f"[done] {rid}: val_acc {metrics['validation_accuracy']:.4f}  "
        f"macro_f1 {metrics['validation_macro_f1']:.4f}  train_acc {metrics['train_accuracy_clean']:.4f}  "
        f"({elapsed:.0f}s)")
    return metrics
