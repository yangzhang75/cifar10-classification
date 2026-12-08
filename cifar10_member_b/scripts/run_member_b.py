"""Member B pipeline: StandardScaler + PCA(128) → LR + LinearSVC grid search, learning curves, figures."""
from __future__ import annotations
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.data import load_split
from src.preprocess import fit_scaler, apply_scaler, fit_pca, apply_pca
from src.logistic_regression import run_lr_grid
from src.linear_svm import run_svm_grid
from src.learning_curves import compute_curves
from src.evaluate import (
    CLASS_NAMES,
    save_predictions,
    save_classification_report,
    save_confusion_matrix_npy,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_model_comparison_bar,
)

OUTPUTS = ROOT / 'outputs'
FIGURES = OUTPUTS / 'figures'
OUTPUTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SEED = 1234
C_GRID = [0.001, 0.01, 0.1, 1.0]
LC_FRACTIONS = [0.20, 0.40, 0.80, 1.00]
PCA_COMPONENTS = 128

log_lines: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    log_lines.append(msg)


def main() -> None:
    start = time.strftime('%Y-%m-%dT%H:%M:%S')
    log(f"=== Member B pipeline started {start} ===")

    # 1. Load data
    log("Loading train split...")
    X_tr_raw, y_tr, tr_ids = load_split('train', data_root=ROOT/'data',
                                         split_root=ROOT/'splits',
                                         flatten=True, unit_scale=True)
    log("Loading val split...")
    X_v_raw, y_v, v_ids = load_split('val', data_root=ROOT/'data',
                                      split_root=ROOT/'splits',
                                      flatten=True, unit_scale=True)
    log(f"  train: {X_tr_raw.shape}, val: {X_v_raw.shape}")

    # 2. StandardScaler (fit on train only)
    log("Fitting StandardScaler on training data...")
    scaler = fit_scaler(X_tr_raw)
    X_tr_sc = apply_scaler(scaler, X_tr_raw)
    X_v_sc  = apply_scaler(scaler, X_v_raw)

    # 3. PCA (fit on train only)
    log(f"Fitting PCA({PCA_COMPONENTS}) on training data...")
    pca = fit_pca(X_tr_sc, n_components=PCA_COMPONENTS)
    X_tr = apply_pca(pca, X_tr_sc)
    X_v  = apply_pca(pca, X_v_sc)
    log(f"  PCA retained variance: {pca.explained_variance_ratio_.sum():.4f}")
    log(f"  Feature dims: {X_tr_raw.shape[1]} → {X_tr.shape[1]}")

    # 4. LR grid search
    log("Running LR grid search...")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        lr_best, lr_df, lr_model = run_lr_grid(X_tr, y_tr, X_v, y_v, C_GRID, SEED)
    for w in caught:
        log(f"  [WARNING] {w.category.__name__}: {str(w.message).splitlines()[0]}")
    if not lr_best.get('converged', True):
        log(f"  [WARNING] LR C={lr_best['C']} hit max_iter")
    log(f"  Best LR: C={lr_best['C']}, val_acc={lr_best['val_accuracy']:.4f}, macro_f1={lr_best['val_macro_f1']:.4f}")

    lr_df.to_csv(OUTPUTS / 'lr_validation_search.csv', index=False)
    (OUTPUTS / 'lr_selected.json').write_text(
        json.dumps({**lr_best, 'pca_components': PCA_COMPONENTS,
                    'training_examples': len(X_tr), 'validation_examples': len(X_v),
                    'seed': SEED}, indent=2) + '\n')

    # 5. LR evaluation
    log("Evaluating LR on validation set...")
    lr_preds = lr_model.predict(X_v)
    save_predictions(y_v, lr_preds, v_ids, OUTPUTS / 'lr_validation_predictions.csv')
    save_classification_report(y_v, lr_preds, CLASS_NAMES,
                               OUTPUTS / 'lr_validation_classification_report.csv')
    save_confusion_matrix_npy(y_v, lr_preds, n_classes=10,
                              path=OUTPUTS / 'lr_validation_confusion.npy')
    cm_lr = np.load(OUTPUTS / 'lr_validation_confusion.npy')
    plot_confusion_matrix(cm_lr, CLASS_NAMES, 'LR Validation Confusion Matrix',
                          FIGURES / 'lr_confusion_matrix.png')

    # 6. SVM grid search
    log("Running SVM grid search...")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        svm_best, svm_df, svm_model = run_svm_grid(X_tr, y_tr, X_v, y_v, C_GRID, SEED)
    for w in caught:
        log(f"  [WARNING] {w.category.__name__}: {str(w.message).splitlines()[0]}")
    if not svm_best.get('converged', True):
        log(f"  [WARNING] SVM C={svm_best['C']} hit max_iter")
    log(f"  Best SVM: C={svm_best['C']}, val_acc={svm_best['val_accuracy']:.4f}, macro_f1={svm_best['val_macro_f1']:.4f}")

    svm_df.to_csv(OUTPUTS / 'svm_validation_search.csv', index=False)
    (OUTPUTS / 'svm_selected.json').write_text(
        json.dumps({**svm_best, 'pca_components': PCA_COMPONENTS,
                    'training_examples': len(X_tr), 'validation_examples': len(X_v),
                    'seed': SEED}, indent=2) + '\n')

    # 7. SVM evaluation
    log("Evaluating SVM on validation set...")
    svm_preds = svm_model.predict(X_v)
    save_predictions(y_v, svm_preds, v_ids, OUTPUTS / 'svm_validation_predictions.csv')
    save_classification_report(y_v, svm_preds, CLASS_NAMES,
                               OUTPUTS / 'svm_validation_classification_report.csv')
    save_confusion_matrix_npy(y_v, svm_preds, n_classes=10,
                              path=OUTPUTS / 'svm_validation_confusion.npy')
    cm_svm = np.load(OUTPUTS / 'svm_validation_confusion.npy')
    plot_confusion_matrix(cm_svm, CLASS_NAMES, 'Linear SVM Validation Confusion Matrix',
                          FIGURES / 'svm_confusion_matrix.png')

    # 8. Learning curves (on PCA-reduced features)
    log("Computing learning curves...")
    best_lr_C  = lr_best['C']
    best_svm_C = svm_best['C']

    df_lr_lc = compute_curves(
        lambda: LogisticRegression(C=best_lr_C, solver='lbfgs', max_iter=300, random_state=SEED),
        X_tr, y_tr, X_v, y_v, LC_FRACTIONS, SEED,
    )
    df_lr_lc['model'] = 'LR'

    df_svm_lc = compute_curves(
        lambda: LinearSVC(C=best_svm_C, dual='auto', max_iter=300, random_state=SEED),
        X_tr, y_tr, X_v, y_v, LC_FRACTIONS, SEED,
    )
    df_svm_lc['model'] = 'SVM'

    import pandas as pd
    lc_all = pd.concat([df_lr_lc, df_svm_lc], ignore_index=True)
    lc_all.to_csv(OUTPUTS / 'learning_curves.csv', index=False)
    plot_learning_curves(df_lr_lc, df_svm_lc, FIGURES / 'learning_curves.png')
    log("  Learning curves saved.")

    # 9. Model comparison bar chart
    knn_val_acc = 0.4168
    comparison = [
        {'model': 'kNN+PCA (A)', 'val_accuracy': knn_val_acc},
        {'model': 'LR+PCA',      'val_accuracy': lr_best['val_accuracy']},
        {'model': 'SVM+PCA',     'val_accuracy': svm_best['val_accuracy']},
    ]
    plot_model_comparison_bar(comparison, FIGURES / 'model_comparison_bar.png')
    log("  Model comparison bar chart saved.")

    # 10. Run log
    log(f"=== Pipeline complete {time.strftime('%Y-%m-%dT%H:%M:%S')} ===")
    (OUTPUTS / 'run_log.txt').write_text('\n'.join(log_lines) + '\n')
    print(f"\nAll outputs in: {OUTPUTS}")


if __name__ == '__main__':
    main()
