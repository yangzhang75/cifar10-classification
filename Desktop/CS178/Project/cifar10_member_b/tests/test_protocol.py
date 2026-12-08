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


# --- Task 2: preprocessing ---

def test_scaler_fitted_on_train_not_val():
    from src.preprocess import fit_scaler
    rng = np.random.default_rng(0)
    X_train = rng.random((100, 10)).astype(np.float32)
    X_val   = rng.random((20,  10)).astype(np.float32) + 1.0
    scaler = fit_scaler(X_train)
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0), rtol=1e-5)


def test_apply_scaler_preserves_shape():
    from src.preprocess import fit_scaler, apply_scaler
    rng = np.random.default_rng(1)
    X_train = rng.random((100, 10)).astype(np.float32)
    X_val   = rng.random((20,  10)).astype(np.float32)
    scaler = fit_scaler(X_train)
    X_val_scaled = apply_scaler(scaler, X_val)
    assert X_val_scaled.shape == X_val.shape
    assert X_val_scaled.dtype == np.float32


# --- Task 3: logistic regression ---

def test_lr_grid_returns_best_config_keys():
    from src.logistic_regression import run_lr_grid
    rng = np.random.default_rng(42)
    X_tr = rng.random((200, 20)).astype(np.float32)
    y_tr = rng.integers(0, 3, 200).astype(int)
    X_v  = rng.random((50,  20)).astype(np.float32)
    y_v  = rng.integers(0, 3, 50).astype(int)
    best, df, model = run_lr_grid(X_tr, y_tr, X_v, y_v, C_values=[0.1, 1.0], seed=1234)
    assert set(best.keys()) >= {'C', 'val_accuracy', 'val_macro_f1', 'fit_seconds'}
    assert len(df) == 2


def test_lr_best_c_is_in_grid():
    from src.logistic_regression import run_lr_grid
    rng = np.random.default_rng(7)
    X_tr = rng.random((200, 20)).astype(np.float32)
    y_tr = rng.integers(0, 3, 200).astype(int)
    X_v  = rng.random((50,  20)).astype(np.float32)
    y_v  = rng.integers(0, 3, 50).astype(int)
    best, _, _ = run_lr_grid(X_tr, y_tr, X_v, y_v, C_values=[0.01, 0.1], seed=1234)
    assert best['C'] in [0.01, 0.1]


# --- Task 4: linear SVM ---

def test_svm_grid_returns_best_config_keys():
    from src.linear_svm import run_svm_grid
    rng = np.random.default_rng(42)
    X_tr = rng.random((200, 20)).astype(np.float32)
    y_tr = rng.integers(0, 3, 200).astype(int)
    X_v  = rng.random((50,  20)).astype(np.float32)
    y_v  = rng.integers(0, 3, 50).astype(int)
    best, df, model = run_svm_grid(X_tr, y_tr, X_v, y_v, C_values=[0.1, 1.0], seed=1234)
    assert set(best.keys()) >= {'C', 'val_accuracy', 'val_macro_f1', 'fit_seconds'}
    assert len(df) == 2


def test_svm_model_has_no_predict_proba():
    from src.linear_svm import run_svm_grid
    rng = np.random.default_rng(9)
    X_tr = rng.random((200, 20)).astype(np.float32)
    y_tr = rng.integers(0, 3, 200).astype(int)
    X_v  = rng.random((50,  20)).astype(np.float32)
    y_v  = rng.integers(0, 3, 50).astype(int)
    _, _, model = run_svm_grid(X_tr, y_tr, X_v, y_v, C_values=[0.1], seed=1234)
    assert not hasattr(model, 'predict_proba')


# --- Task 5: learning curves ---

def test_learning_curve_output_shape():
    from src.learning_curves import compute_curves
    from sklearn.dummy import DummyClassifier
    rng = np.random.default_rng(0)
    X_tr = rng.random((300, 10)).astype(np.float32)
    y_tr = rng.integers(0, 3, 300).astype(int)
    X_v  = rng.random((60,  10)).astype(np.float32)
    y_v  = rng.integers(0, 3, 60).astype(int)
    df = compute_curves(lambda: DummyClassifier(strategy='most_frequent'),
                        X_tr, y_tr, X_v, y_v, fractions=[0.5, 1.0], seed=1234)
    assert list(df.columns) == ['train_fraction', 'n_train', 'train_accuracy', 'val_accuracy']
    assert len(df) == 2
    assert df['n_train'].iloc[0] == 150  # 50% of 300


def test_learning_curve_stratified():
    from src.learning_curves import compute_curves
    from sklearn.dummy import DummyClassifier
    rng = np.random.default_rng(1)
    n = 600
    X_tr = rng.random((n, 5)).astype(np.float32)
    y_tr = np.repeat([0, 1, 2], n // 3)
    X_v  = rng.random((60, 5)).astype(np.float32)
    y_v  = rng.integers(0, 3, 60).astype(int)
    df = compute_curves(lambda: DummyClassifier(), X_tr, y_tr, X_v, y_v,
                        fractions=[0.5], seed=1234)
    assert df['n_train'].iloc[0] == 300


# --- Task 6: evaluate ---

def test_save_predictions_format():
    from src.evaluate import save_predictions
    import pandas as pd, tempfile, os
    ids = np.array([10, 20, 30])
    y_t = np.array([0, 1, 2])
    y_p = np.array([0, 2, 2])
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
        path = f.name
    save_predictions(y_t, y_p, ids, path)
    df = pd.read_csv(path)
    assert list(df.columns) == ['sample_id', 'y_true', 'y_pred']
    assert list(df['sample_id']) == [10, 20, 30]
    os.unlink(path)


def test_confusion_matrix_shape():
    from src.evaluate import save_confusion_matrix_npy
    import tempfile, os
    y_t = np.array([0, 1, 2, 0, 1, 2])
    y_p = np.array([0, 2, 2, 1, 1, 0])
    with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f:
        path = f.name
    save_confusion_matrix_npy(y_t, y_p, n_classes=3, path=path)
    m = np.load(path)
    assert m.shape == (3, 3)
    assert m.sum() == len(y_t)
    os.unlink(path)
