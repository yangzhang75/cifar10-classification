"""Metrics and file helpers shared by the CNN scripts and the team aggregation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

PREDICTION_COLUMNS = ['sample_id', 'y_true', 'y_pred']


def classification_metrics(y_true, y_pred, n_classes: int = 10) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.arange(n_classes)
    _, recall, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        'n': int(len(y_true)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)),
        'per_class_recall': [float(r) for r in recall],
    }


def classification_report_frame(y_true, y_pred, class_names) -> pd.DataFrame:
    labels = np.arange(len(class_names))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({'precision': p, 'recall': r, 'f1-score': f, 'support': s.astype(float)},
                        index=list(class_names))


def confusion(y_true, y_pred, n_classes: int = 10) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))


def write_predictions(path, sample_ids, y_true, y_pred) -> None:
    """Team prediction format (same as A): one row per image, ``sample_id,y_true,y_pred``."""
    frame = pd.DataFrame({'sample_id': np.asarray(sample_ids, dtype=np.int64),
                          'y_true': np.asarray(y_true, dtype=np.int64),
                          'y_pred': np.asarray(y_pred, dtype=np.int64)})
    atomic_write_text(path, frame.to_csv(index=False))


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path, text: str) -> None:
    """Write via a temporary file so an interrupted Colab session never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json(path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2) + '\n')
