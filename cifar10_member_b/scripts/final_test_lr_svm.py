"""Final test-set evaluation for LR and SVM — run ONCE after team hyperparameter freeze.

Usage:
    python scripts/final_test_lr_svm.py --confirm-team-final-evaluation
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FINAL_DIR = ROOT / 'outputs' / 'final_test'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirm-team-final-evaluation', action='store_true')
    args = parser.parse_args()

    if not args.confirm_team_final_evaluation:
        print("ERROR: pass --confirm-team-final-evaluation to run test evaluation.")
        print("This command opens the sealed test set. Run only once, as a team.")
        sys.exit(1)

    if FINAL_DIR.exists():
        print(f"ERROR: {FINAL_DIR} already exists. Final evaluation has already been run.")
        print("Delete the directory only if you are certain you want to re-evaluate.")
        sys.exit(1)

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from src.data import load_official_test, load_split
    from src.preprocess import fit_scaler, apply_scaler, fit_pca, apply_pca
    from src.evaluate import CLASS_NAMES, save_predictions, save_classification_report, save_confusion_matrix_npy
    from sklearn.metrics import accuracy_score, f1_score

    lr_sel  = json.loads((ROOT / 'outputs' / 'lr_selected.json').read_text())
    svm_sel = json.loads((ROOT / 'outputs' / 'svm_selected.json').read_text())
    SEED = lr_sel['seed']
    PCA_COMPONENTS = lr_sel['pca_components']

    # Refit preprocessing on 40,000 training examples (fit on train only)
    print("Loading training data for final refit...")
    X_tr_raw, y_tr, _ = load_split('train', data_root=ROOT/'data',
                                     split_root=ROOT/'splits',
                                     flatten=True, unit_scale=True)
    scaler = fit_scaler(X_tr_raw)
    X_tr_sc = apply_scaler(scaler, X_tr_raw)
    pca = fit_pca(X_tr_sc, n_components=PCA_COMPONENTS)
    X_tr = apply_pca(pca, X_tr_sc)
    print(f"  Preprocessing: scaler + PCA({PCA_COMPONENTS}), train shape: {X_tr.shape}")

    X_val_raw, y_val, _ = load_split('val', data_root=ROOT/'data',
                                     split_root=ROOT/'splits',
                                     flatten=True, unit_scale=True)
    X_val = apply_pca(pca, apply_scaler(scaler, X_val_raw))

    models = {}
    for model_name, sel, ModelCls, kwargs in [
        ('lr',  lr_sel,  LogisticRegression,
         dict(C=lr_sel['C'],  solver=lr_sel['solver'], max_iter=300, random_state=SEED)),
        ('svm', svm_sel, LinearSVC,
         dict(C=svm_sel['C'], dual='auto',   max_iter=300, random_state=SEED)),
    ]:
        print(f"Fitting {model_name.upper()} (C={sel['C']}) on 40,000 training examples...")
        clf = ModelCls(**kwargs)
        clf.fit(X_tr, y_tr)
        val_acc = accuracy_score(y_val, clf.predict(X_val))
        print(f"  {model_name.upper()} validation accuracy: {val_acc:.4f} "
              f"(selected: {sel['val_accuracy']:.4f})")
        # Refit must reproduce the tuned model before the sealed test set is opened.
        if abs(val_acc - sel['val_accuracy']) > 5e-5:
            print(f"ERROR: {model_name.upper()} refit does not match {model_name}_selected.json. "
                  "Test set NOT opened.")
            sys.exit(1)
        models[model_name] = clf

    FINAL_DIR.mkdir(parents=True)

    # Load test set (sealed until this call)
    print("Validation check passed. Loading official test set...")
    X_test_raw, y_test = load_official_test(data_root=ROOT/'data', allow_test=True)
    X_test_raw = X_test_raw.reshape(len(X_test_raw), -1).astype(np.float32) / np.float32(255)
    X_test_sc = apply_scaler(scaler, X_test_raw)
    X_test = apply_pca(pca, X_test_sc)
    test_ids = np.arange(len(y_test), dtype=np.int64)

    for model_name, clf in models.items():
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average='macro')
        print(f"  {model_name.upper()} test accuracy: {acc:.4f}, macro-F1: {f1:.4f}")

        save_predictions(y_test, y_pred, test_ids, FINAL_DIR / f'{model_name}_test_predictions.csv')
        save_classification_report(y_test, y_pred, CLASS_NAMES,
                                   FINAL_DIR / f'{model_name}_test_classification_report.csv')
        save_confusion_matrix_npy(y_test, y_pred, n_classes=10,
                                  path=FINAL_DIR / f'{model_name}_test_confusion.npy')

    summary = {
        'lr_test_accuracy':  float(accuracy_score(y_test, np.loadtxt(
            FINAL_DIR / 'lr_test_predictions.csv', delimiter=',', skiprows=1, usecols=2, dtype=int))),
        'svm_test_accuracy': float(accuracy_score(y_test, np.loadtxt(
            FINAL_DIR / 'svm_test_predictions.csv', delimiter=',', skiprows=1, usecols=2, dtype=int))),
    }
    (FINAL_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f"\nFinal test results saved to {FINAL_DIR}")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
