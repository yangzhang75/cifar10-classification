"""Stratified learning curve computation on the fixed validation set."""
from __future__ import annotations
from typing import Callable
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def compute_curves(
    model_factory: Callable[[], BaseEstimator],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    fractions: list[float],
    seed: int,
) -> pd.DataFrame:
    rows = []
    for frac in fractions:
        if frac >= 1.0:
            X_sub, y_sub = X_train, y_train
        else:
            X_sub, _, y_sub, _ = train_test_split(
                X_train, y_train,
                train_size=frac,
                random_state=seed,
                stratify=y_train,
            )

        model = model_factory()
        model.fit(X_sub, y_sub)

        train_acc = float(accuracy_score(y_sub, model.predict(X_sub)))
        val_acc   = float(accuracy_score(y_val, model.predict(X_val)))

        rows.append({
            'train_fraction': frac,
            'n_train': len(X_sub),
            'train_accuracy': train_acc,
            'val_accuracy': val_acc,
        })

    return pd.DataFrame(rows, columns=['train_fraction', 'n_train', 'train_accuracy', 'val_accuracy'])
