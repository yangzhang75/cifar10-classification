"""Logistic Regression grid search over regularization strength C."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def run_lr_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    C_values: list[float],
    seed: int,
) -> tuple[dict, pd.DataFrame, LogisticRegression]:
    rows = []
    best_config: dict | None = None
    best_model: LogisticRegression | None = None

    for C in C_values:
        clf = LogisticRegression(
            C=C,
            solver='lbfgs',
            max_iter=300,
            random_state=seed,
        )
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0

        y_pred = clf.predict(X_val)
        val_acc = float(accuracy_score(y_val, y_pred))
        val_f1  = float(f1_score(y_val, y_pred, average='macro'))
        converged = bool(clf.n_iter_.max() < 2000)

        rows.append({
            'C': C,
            'val_accuracy': val_acc,
            'val_macro_f1': val_f1,
            'fit_seconds': fit_seconds,
            'converged': converged,
        })

        if best_config is None or _is_better(val_acc, val_f1, C, best_config):
            best_config = {
                'C': C,
                'solver': 'lbfgs',
                'val_accuracy': val_acc,
                'val_macro_f1': val_f1,
                'fit_seconds': fit_seconds,
                'converged': converged,
            }
            best_model = clf

    return best_config, pd.DataFrame(rows), best_model


def _is_better(acc: float, f1: float, C: float, best: dict) -> bool:
    if acc > best['val_accuracy']:
        return True
    if acc == best['val_accuracy'] and f1 > best['val_macro_f1']:
        return True
    if acc == best['val_accuracy'] and f1 == best['val_macro_f1'] and C < best['C']:
        return True
    return False
