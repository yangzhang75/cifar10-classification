"""Train one ResNet-18 configuration on A's 40k training split and evaluate on A's 10k validation split.

Each run lives in ``<runs_dir>/<run_id>/``. ``metrics.json`` is written last and
marks a finished run; finished runs are skipped when a search is restarted.
A per-epoch ``checkpoint_last.pt`` lets an interrupted Colab session resume.
The official test set is never touched here.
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

from .a_bridge import CLASS_NAMES, N_CLASSES, TEAM_TRAIN_SHA256, TEAM_VAL_SHA256, a_data, split_manifest
from .data import AUGMENTATIONS, BatchTransform, load_split_tensors
from .metrics import (atomic_write_text, classification_metrics, confusion, write_json,
                      write_predictions)
from .model import count_parameters, resnet18_cifar

DEFAULT_CONFIG = {
    'model': 'resnet18_cifar',
    'augment': 'crop_flip',
    'epochs': 30,
    'batch_size': 128,
    'optimizer': 'sgd',
    'lr': 0.1,
    'momentum': 0.9,
    'nesterov': True,
    'weight_decay': 5e-4,
    'label_smoothing': 0.0,
    'warmup_epochs': 1,
    'seed': 0,
}
HYPERPARAMETERS = tuple(DEFAULT_CONFIG)
FINAL_WEIGHTS = 'model_final.pt'


def full_config(overrides: dict | None = None) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    for key, value in (overrides or {}).items():
        if key not in DEFAULT_CONFIG:
            raise KeyError(f'Unknown hyperparameter {key!r}')
        cfg[key] = value
    if cfg['augment'] not in AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation {cfg['augment']!r}")
    if cfg['model'] != 'resnet18_cifar' or cfg['optimizer'] != 'sgd':
        raise ValueError('Only resnet18_cifar with SGD is implemented.')
    return cfg


def run_id(cfg: dict, limit_train=None, limit_val=None) -> str:
    """Readable, deterministic name; the hash covers every hyperparameter."""
    key = json.dumps({**{k: cfg[k] for k in HYPERPARAMETERS},
                      'limit_train': limit_train, 'limit_val': limit_val}, sort_keys=True)
    short = hashlib.sha256(key.encode()).hexdigest()[:8]
    debug = '_DEBUG' if (limit_train or limit_val) else ''
    return (f"{cfg['augment']}_lr{cfg['lr']:g}_wd{cfg['weight_decay']:g}_e{cfg['epochs']}"
            f"_s{cfg['seed']}{debug}_{short}")


def lr_lambda(warmup_steps: int, total_steps: int):
    """Linear warm-up, then cosine decay to zero (per optimisation step)."""
    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return factor


def pick_device(device=None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@torch.no_grad()
def predict(model, images_uint8, transform, batch_size=1000, use_amp=False):
    """Logits for uint8 NCHW images (already on the model's device); eval mode, no augmentation."""
    model.eval()
    device = next(model.parameters()).device
    outputs = []
    for start in range(0, len(images_uint8), batch_size):
        xb = transform(images_uint8[start:start + batch_size].to(device, non_blocking=True), train=False)
        xb = xb.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs.append(model(xb).float())
    return torch.cat(outputs)


def _device_name(device: torch.device) -> str:
    if device.type == 'cuda':
        return torch.cuda.get_device_name(device)
    return f'cpu ({platform.processor() or platform.machine()})'


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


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
    use_amp = device.type == 'cuda'
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    _seed_everything(cfg['seed'])

    x_train, y_train, train_ids = load_split_tensors('train', limit_train)
    x_val, y_val, val_ids = load_split_tensors('val', limit_val)
    if limit_train is None and a_data.index_sha256(train_ids.numpy()) != TEAM_TRAIN_SHA256:
        raise ValueError('Training IDs do not match the team split.')
    if limit_val is None and a_data.index_sha256(val_ids.numpy()) != TEAM_VAL_SHA256:
        raise ValueError('Validation IDs do not match the team split.')
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_val_dev = x_val.to(device)

    transform = BatchTransform(cfg['augment'])
    model = resnet18_cifar(N_CLASSES).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'],
                                nesterov=cfg['nesterov'], weight_decay=cfg['weight_decay'])
    n_train, bs = len(x_train), cfg['batch_size']
    steps_per_epoch = math.ceil(n_train / bs)
    total_steps = cfg['epochs'] * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(cfg['warmup_epochs'] * steps_per_epoch, total_steps))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg['label_smoothing'])

    history, start_epoch, elapsed = [], 0, 0.0
    checkpoint_path = out / 'checkpoint_last.pt'
    if checkpoint_path.exists():
        try:
            state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except Exception as error:  # e.g. a half-synced file on Google Drive
            bad = checkpoint_path.with_name(f'checkpoint_unreadable_{int(time.time())}.pt')
            checkpoint_path.replace(bad)
            log(f'[warn] {rid}: checkpoint could not be read ({error!r}); moved to {bad.name}, restarting run')
            state = None
        if state is not None:
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            # A CPU (no-AMP) checkpoint stores an empty scaler state; only restore a real one.
            if use_amp and state['scaler']:
                scaler.load_state_dict(state['scaler'])
            history, start_epoch, elapsed = state['history'], state['epoch'] + 1, state['elapsed_seconds']
            log(f'[resume] {rid} from epoch {start_epoch}')

    log(f'[train] {rid} on {device} ({n_train} train / {len(x_val)} val, {total_steps} steps)')
    for epoch in range(start_epoch, cfg['epochs']):
        t0 = time.time()
        model.train()
        # Per-epoch generators derived from (seed, epoch): resuming reproduces the same order/augmentations.
        order_gen = torch.Generator().manual_seed(cfg['seed'] * 1_000_003 + epoch)
        aug_gen = torch.Generator(device=device).manual_seed(cfg['seed'] * 1_000_003 + 500_009 + epoch)
        perm = torch.randperm(n_train, generator=order_gen).to(device)
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        for start in range(0, n_train, bs):
            idx = perm[start:start + bs]
            xb = transform(x_train[idx], train=True, generator=aug_gen).contiguous(memory_format=torch.channels_last)
            yb = y_train[idx]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.detach().float() * len(idx)
            correct += (logits.argmax(1) == yb).sum()
        val_logits = predict(model, x_val_dev, transform, use_amp=use_amp)
        val_loss = nn.functional.cross_entropy(val_logits, y_val.to(device)).item()
        val_acc = (val_logits.argmax(1).cpu() == y_val).float().mean().item()
        seconds = time.time() - t0
        elapsed += seconds
        history.append({'epoch': epoch + 1, 'lr_end': scheduler.get_last_lr()[0],
                        'train_loss': loss_sum.item() / n_train,
                        'train_acc_augmented': correct.item() / n_train,
                        'val_loss': val_loss, 'val_acc': val_acc, 'seconds': seconds,
                        'device': _device_name(device), 'mixed_precision': use_amp})
        log(f"  epoch {epoch + 1:3d}/{cfg['epochs']}  train_loss {history[-1]['train_loss']:.4f}  "
            f"train_acc {history[-1]['train_acc_augmented']:.4f}  val_loss {val_loss:.4f}  "
            f"val_acc {val_acc:.4f}  ({seconds:.1f}s)")
        tmp = checkpoint_path.with_name(checkpoint_path.name + '.tmp')
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                    'history': history, 'epoch': epoch, 'elapsed_seconds': elapsed}, tmp)
        tmp.replace(checkpoint_path)

    # Final model = weights after the last epoch (no epoch picked on validation).
    val_logits = predict(model, x_val_dev, transform, use_amp=use_amp).cpu()
    val_pred = val_logits.argmax(1).numpy()
    train_pred = predict(model, x_train, transform, use_amp=use_amp).argmax(1).cpu().numpy()
    val_metrics = classification_metrics(y_val.numpy(), val_pred, N_CLASSES)
    train_metrics = classification_metrics(y_train.cpu().numpy(), train_pred, N_CLASSES)

    weights_path = out / FINAL_WEIGHTS
    tmp = weights_path.with_name(weights_path.name + '.tmp')
    torch.save({'model': copy.deepcopy(model).cpu().state_dict(), 'config': cfg, 'run_id': rid,
                'normalisation': {'mean': transform.mean.flatten().tolist(),
                                  'std': transform.std.flatten().tolist()},
                'training_indices_sha256': manifest['train_indices_sha256']}, tmp)
    tmp.replace(weights_path)
    write_predictions(out / 'validation_predictions.csv', val_ids.numpy(), y_val.numpy(), val_pred)
    np.save(out / 'validation_probabilities.npy',
            torch.softmax(val_logits, 1).numpy().astype(np.float16))
    np.save(out / 'validation_confusion.npy', confusion(y_val.numpy(), val_pred, N_CLASSES))
    atomic_write_text(out / 'history.csv', pd.DataFrame(history).to_csv(index=False))

    metrics = {
        'run_id': rid,
        'config': cfg,
        'debug_subset': bool(limit_train or limit_val),
        'n_train': int(n_train),
        'n_val': int(len(y_val)),
        'validation_accuracy': val_metrics['accuracy'],
        'validation_macro_f1': val_metrics['macro_f1'],
        'validation_per_class_recall': dict(zip(CLASS_NAMES, val_metrics['per_class_recall'])),
        'train_accuracy_clean': train_metrics['accuracy'],
        'generalization_gap': train_metrics['accuracy'] - val_metrics['accuracy'],
        'final_train_loss': history[-1]['train_loss'] if history else None,
        'final_val_loss': history[-1]['val_loss'] if history else None,
        'train_seconds': elapsed,
        'parameters': count_parameters(model),
        'device': _device_name(device),
        'devices_used': sorted({h.get('device', 'unknown') for h in history}),
        'torch_version': torch.__version__,
        'mixed_precision': use_amp,
        'mixed_precision_all_epochs': all(h.get('mixed_precision', False) for h in history),
        'training_indices_sha256': manifest['train_indices_sha256'],
        'validation_indices_sha256': manifest['validation_indices_sha256'],
        'selected_epoch': 'last (fixed budget, no early stopping)',
        'test_evaluated': False,
    }
    write_json(out / 'metrics.json', metrics)  # completion marker, written last
    checkpoint_path.unlink(missing_ok=True)
    log(f"[done] {rid}: val_acc {metrics['validation_accuracy']:.4f}  "
        f"macro_f1 {metrics['validation_macro_f1']:.4f}  train_acc {metrics['train_accuracy_clean']:.4f}")
    return metrics
