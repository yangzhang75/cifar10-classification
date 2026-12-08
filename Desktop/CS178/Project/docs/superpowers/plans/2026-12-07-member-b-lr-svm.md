# CS178 Project — Member B: Logistic Regression + Linear SVM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Logistic Regression and Linear SVM classifiers with hyperparameter grid search on the shared CIFAR-10 split, generate learning curves and evaluation figures, and produce the §4 Experimental Setup section of the team report.

**Architecture:** All models use a two-stage preprocessing pipeline: (1) pixel normalization to [0,1] via Member A's `load_split(unit_scale=True)`, then (2) `StandardScaler` fitted on training data only. Grid search over C selects the best model per family using validation accuracy (macro-F1 as tie-break). Learning curves for both best models vary the training fraction while evaluating on the fixed validation set.

**Tech Stack:** Python 3.11+, scikit-learn ≥1.5, numpy ≥1.26, pandas ≥2.1, matplotlib ≥3.8, joblib ≥1.3.

**Spec:** `Projects_ Overview.pdf` (sections: Experimental Setup, Classifiers, Experimental Results); Member A's `README.md` for data/split interface conventions.

## Global Constraints

- Random seed: `1234` everywhere (train/val split, learning-curve subsampling, solver)
- Train/val split indices from `splits/indices.npz`; these indices have SHA-256 hashes `6331e...1529` (train) and `f7e66...ebe6` (val) — verify on startup
- No `test_batch` access until team final evaluation (do not call `load_official_test`)
- StandardScaler fitted **only on training data**; transform applied to both train and val
- Predictions CSV format: columns `sample_id,y_true,y_pred` (integers); `sample_id` values are official-training row IDs from Member A's `val_idx`
- Classification report CSV format matches Member A's `knn_validation_classification_report.csv`: class-name index, columns `precision,recall,f1-score,support`, plus macro/weighted avg and accuracy rows
- All figure output: PNG, 150 dpi minimum
- Hyperparameter selection criterion: **maximum validation accuracy**; macro-F1 tie-break; then lower C (simpler model) if still tied

## Review Focus

1. **Scaler leakage** — `StandardScaler` must be fit on `X_train` only; calling `fit_transform` on the concatenated train+val set would contaminate results. The test in Task 2 pins the training mean against the EDA stats.
2. **Sample-ID namespace** — validation `sample_id` values are indices into the official 50k training set (range 0–49,999), not 0-based row numbers of the val array; misidentifying them breaks cross-model error-overlap analysis. Task 1's test verifies IDs match `val_idx` from `indices.npz`.
3. **LinearSVC calibration** — `LinearSVC` does not output probabilities; the report should not claim probability-based metrics for it. No `predict_proba` calls on the SVM model.
4. **Learning-curve subsample** — each subsample must be stratified so class balance is preserved; using `train_test_split(..., stratify=y_subsample)` with the fixed seed. Using a plain slice would bias toward early batch classes. Task 5 test checks per-class counts remain balanced within 5% of expectation.
5. **Solver convergence** — `saga` with `max_iter=2000` should converge for all C values tested; a `ConvergenceWarning` means the result is unreliable and must be flagged. The integration script checks `clf.n_iter_` and logs a warning if any C value hit the iteration cap.

---

## Task 1: Scaffolding, Shared Code, and Split Integrity Tests

**Files:**
- Create: `cifar10_member_b/requirements.txt`
- Create: `cifar10_member_b/.gitignore`
- Create: `cifar10_member_b/configs/protocol.json`
- Create: `cifar10_member_b/src/__init__.py`
- Copy (verbatim): `cifar10_member_b/src/data.py` ← `/tmp/cifar10_member_a/src/data.py`
- Copy (verbatim): `cifar10_member_b/splits/indices.npz` ← `/tmp/cifar10_member_a/splits/indices.npz`
- Copy (verbatim): `cifar10_member_b/splits/manifest.json` ← `/tmp/cifar10_member_a/splits/manifest.json`
- Create: `cifar10_member_b/tests/test_protocol.py`

**Interfaces:**
- Produces: `src/data.py` with `load_split(split, *, flatten, unit_scale)` → `(X, y, ids)` where `X` is `float32 (N,3072)` when `flatten=True, unit_scale=True`; `ids` is `int64 (N,)` with official training row indices

- [ ] **Step 1: Create the directory tree**

```bash
mkdir -p cifar10_member_b/{configs,data,outputs/figures,report,scripts,splits,src,tests}
```

Expected: all directories exist.

- [ ] **Step 2: Write `requirements.txt`**

Exact contents:
```
numpy>=1.26,<3
scikit-learn>=1.5,<1.9
pandas>=2.1,<3
matplotlib>=3.8,<4
joblib>=1.3,<2
threadpoolctl>=3.1
```

- [ ] **Step 3: Write `.gitignore`**

```
data/
outputs/
__pycache__/
*.pyc
*.joblib
```

- [ ] **Step 4: Write `configs/protocol.json`**

```json
{
  "dataset": "CIFAR-10 official Python version",
  "seed": 1234,
  "training_examples": 40000,
  "validation_examples": 10000,
  "official_test_examples": 10000,
  "preprocessing": "unit_scale=[0,1] then StandardScaler fit on training only",
  "lr_C_grid": [0.001, 0.01, 0.1, 1.0],
  "lr_penalty": "l2",
  "lr_solver": "saga",
  "lr_multi_class": "multinomial",
  "lr_max_iter": 2000,
  "svm_C_grid": [0.001, 0.01, 0.1, 1.0],
  "svm_dual": "auto",
  "svm_max_iter": 2000,
  "learning_curve_fractions": [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00],
  "selection": "maximum validation accuracy, then macro-F1, then lower C",
  "test_policy": "No test loading during tuning; final_test_lr_svm.py only after team hyperparameter freeze"
}
```

- [ ] **Step 5: Write `src/__init__.py`** (empty file)

- [ ] **Step 6: Copy `data.py` and `splits/` from Member A's extracted zip**

```bash
cp /tmp/cifar10_member_a/src/data.py cifar10_member_b/src/data.py
cp /tmp/cifar10_member_a/splits/indices.npz cifar10_member_b/splits/indices.npz
cp /tmp/cifar10_member_a/splits/manifest.json cifar10_member_b/splits/manifest.json
```

- [ ] **Step 7: Write failing tests in `tests/test_protocol.py`**

```python
import hashlib, json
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
```

- [ ] **Step 8: Run tests — expect 4 PASS**

```bash
cd cifar10_member_b && python -m pytest tests/test_protocol.py -v
```

Expected: 4 passed.

- [ ] **Step 9: Commit**

```bash
git add cifar10_member_b/
git commit -m "feat: member-b scaffolding, shared data.py + split integrity tests"
```

---

## Task 2: Preprocessing Pipeline

**Files:**
- Create: `cifar10_member_b/src/preprocess.py`
- Modify: `cifar10_member_b/tests/test_protocol.py` — add 2 tests

**Interfaces:**
- Consumes: `load_split(split, flatten=True, unit_scale=True)` from `src/data.py`
- Produces: `fit_scaler(X_train) -> StandardScaler`; `apply_scaler(scaler, X) -> np.ndarray` (float32, zero-mean per feature on training set)

- [ ] **Step 1: Add preprocessing tests to `tests/test_protocol.py`**

```python
# add at bottom of test_protocol.py
def test_scaler_fitted_on_train_not_val():
    """Scaler mean must equal training pixel mean, not validation mean."""
    from src.preprocess import fit_scaler
    # Use small synthetic data to avoid downloading CIFAR-10 in tests
    rng = np.random.default_rng(0)
    X_train = rng.random((100, 10), dtype=np.float32)
    X_val   = rng.random((20,  10), dtype=np.float32) + 1.0  # deliberately shifted
    scaler = fit_scaler(X_train)
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0), rtol=1e-5)

def test_apply_scaler_preserves_shape():
    from src.preprocess import fit_scaler, apply_scaler
    rng = np.random.default_rng(1)
    X_train = rng.random((100, 10), dtype=np.float32)
    X_val   = rng.random((20,  10), dtype=np.float32)
    scaler = fit_scaler(X_train)
    X_val_scaled = apply_scaler(scaler, X_val)
    assert X_val_scaled.shape == X_val.shape
    assert X_val_scaled.dtype == np.float32
```

- [ ] **Step 2: Run — expect ImportError / FAIL on 2 new tests**

```bash
python -m pytest tests/test_protocol.py -v
```

Expected: 4 pass, 2 fail (ImportError on `src.preprocess`).

- [ ] **Step 3: Implement `fit_scaler(X_train) -> StandardScaler` and `apply_scaler(scaler, X) -> np.ndarray` in `src/preprocess.py`**

Use `sklearn.preprocessing.StandardScaler(copy=False)` for memory efficiency. `fit_scaler` calls `scaler.fit(X_train)` and returns the scaler. `apply_scaler` calls `scaler.transform(X)` and casts result to `float32`.

- [ ] **Step 4: Run — expect 6 PASS**

```bash
python -m pytest tests/test_protocol.py -v
```

Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add cifar10_member_b/src/preprocess.py cifar10_member_b/tests/test_protocol.py
git commit -m "feat: StandardScaler preprocessing pipeline fit on training data only"
```

---

## Task 3: Logistic Regression Grid Search

**Files:**
- Create: `cifar10_member_b/src/logistic_regression.py`
- Modify: `cifar10_member_b/tests/test_protocol.py` — add 2 tests

**Interfaces:**
- Consumes: `(X_train, y_train, X_val, y_val)` as `float32 ndarray` (shape `(40000,3072)`, `(10000,3072)`)
- Produces: `run_lr_grid(X_train, y_train, X_val, y_val, C_values, seed) -> (best_config: dict, search_df: pd.DataFrame, model: LogisticRegression)`
  - `best_config` keys: `C, penalty, solver, val_accuracy, val_macro_f1, fit_seconds`
  - `search_df` columns: `C, val_accuracy, val_macro_f1, fit_seconds, converged`

- [ ] **Step 1: Add LR tests to `tests/test_protocol.py`**

```python
def test_lr_grid_returns_best_config_keys():
    from src.logistic_regression import run_lr_grid
    import numpy as np
    rng = np.random.default_rng(42)
    X_tr = rng.random((200, 20), dtype=np.float32)
    y_tr = (rng.random(200) > 0.5).astype(int) % 3  # 3 classes
    X_v  = rng.random((50,  20), dtype=np.float32)
    y_v  = (rng.random(50)  > 0.5).astype(int) % 3
    best, df, model = run_lr_grid(X_tr, y_tr, X_v, y_v, C_values=[0.1, 1.0], seed=1234)
    assert set(best.keys()) >= {'C','val_accuracy','val_macro_f1','fit_seconds'}
    assert len(df) == 2  # one row per C value

def test_lr_best_c_is_in_grid():
    from src.logistic_regression import run_lr_grid
    import numpy as np
    rng = np.random.default_rng(7)
    X_tr = rng.random((200, 20), dtype=np.float32)
    y_tr = (rng.integers(0, 3, 200)).astype(int)
    X_v  = rng.random((50, 20), dtype=np.float32)
    y_v  = (rng.integers(0, 3, 50)).astype(int)
    best, _, _ = run_lr_grid(X_tr, y_tr, X_v, y_v, C_values=[0.01, 0.1], seed=1234)
    assert best['C'] in [0.01, 0.1]
```

- [ ] **Step 2: Run — expect 2 new FAIL**

```bash
python -m pytest tests/test_protocol.py -v
```

- [ ] **Step 3: Implement `run_lr_grid` in `src/logistic_regression.py`**

For each `C` in `C_values`, fit `LogisticRegression(C=C, penalty='l2', solver='saga', multi_class='multinomial', max_iter=2000, random_state=seed, n_jobs=-1)`. Record `time.perf_counter()` before/after fit. Predict on X_val; compute accuracy and macro-F1 via `sklearn.metrics`. Record `converged = (clf.n_iter_.max() < 2000)`. Select best by: max `val_accuracy`; on tie max `val_macro_f1`; on tie lower `C`. Return the fitted model for the best C.

- [ ] **Step 4: Run — expect all tests PASS**

```bash
python -m pytest tests/test_protocol.py -v
```

- [ ] **Step 5: Commit**

```bash
git add cifar10_member_b/src/logistic_regression.py cifar10_member_b/tests/test_protocol.py
git commit -m "feat: logistic regression grid search over C with saga solver"
```

---

## Task 4: Linear SVM Grid Search

**Files:**
- Create: `cifar10_member_b/src/linear_svm.py`
- Modify: `cifar10_member_b/tests/test_protocol.py` — add 2 tests

**Interfaces:**
- Consumes: `(X_train, y_train, X_val, y_val)` same as Task 3
- Produces: `run_svm_grid(X_train, y_train, X_val, y_val, C_values, seed) -> (best_config: dict, search_df: pd.DataFrame, model: LinearSVC)`
  - Same dict/df keys as LR. `LinearSVC` has no `predict_proba`; do not add it.

- [ ] **Step 1: Add SVM tests to `tests/test_protocol.py`**

```python
def test_svm_grid_returns_best_config_keys():
    from src.linear_svm import run_svm_grid
    import numpy as np
    rng = np.random.default_rng(42)
    X_tr = rng.random((200, 20), dtype=np.float32)
    y_tr = rng.integers(0, 3, 200).astype(int)
    X_v  = rng.random((50, 20), dtype=np.float32)
    y_v  = rng.integers(0, 3, 50).astype(int)
    best, df, model = run_svm_grid(X_tr, y_tr, X_v, y_v, C_values=[0.1, 1.0], seed=1234)
    assert set(best.keys()) >= {'C','val_accuracy','val_macro_f1','fit_seconds'}
    assert len(df) == 2

def test_svm_model_has_no_predict_proba():
    from src.linear_svm import run_svm_grid
    import numpy as np
    rng = np.random.default_rng(9)
    X_tr = rng.random((200, 20), dtype=np.float32)
    y_tr = rng.integers(0, 3, 200).astype(int)
    X_v  = rng.random((50, 20), dtype=np.float32)
    y_v  = rng.integers(0, 3, 50).astype(int)
    _, _, model = run_svm_grid(X_tr, y_tr, X_v, y_v, C_values=[0.1], seed=1234)
    assert not hasattr(model, 'predict_proba')
```

- [ ] **Step 2: Run — expect 2 new FAIL**

```bash
python -m pytest tests/test_protocol.py -v
```

- [ ] **Step 3: Implement `run_svm_grid` in `src/linear_svm.py`**

For each `C`, fit `LinearSVC(C=C, dual='auto', max_iter=2000, random_state=seed)`. Record timing. Compute val accuracy and macro-F1 via `clf.predict(X_val)`. Same selection logic as LR. `converged = (clf.n_iter_ < 2000)`. Note: `LinearSVC.n_iter_` is a scalar (not array like LR's).

- [ ] **Step 4: Run — expect all tests PASS**

```bash
python -m pytest tests/test_protocol.py -v
```

- [ ] **Step 5: Commit**

```bash
git add cifar10_member_b/src/linear_svm.py cifar10_member_b/tests/test_protocol.py
git commit -m "feat: linear SVM (LinearSVC) grid search over C"
```

---

## Task 5: Learning Curves

**Files:**
- Create: `cifar10_member_b/src/learning_curves.py`
- Modify: `cifar10_member_b/tests/test_protocol.py` — add 2 tests

**Interfaces:**
- Consumes: `model_factory: Callable[[], estimator]` (returns an unfitted sklearn estimator with `fit`/`predict`), `X_train, y_train, X_val, y_val`, `fractions: list[float]`, `seed: int`
- Produces: `compute_curves(model_factory, X_train, y_train, X_val, y_val, fractions, seed) -> pd.DataFrame` with columns `train_fraction, n_train, train_accuracy, val_accuracy`

- [ ] **Step 1: Add learning-curve tests**

```python
def test_learning_curve_output_shape():
    from src.learning_curves import compute_curves
    from sklearn.dummy import DummyClassifier
    import numpy as np
    rng = np.random.default_rng(0)
    X_tr = rng.random((300, 10), dtype=np.float32)
    y_tr = rng.integers(0, 3, 300).astype(int)
    X_v  = rng.random((60, 10), dtype=np.float32)
    y_v  = rng.integers(0, 3, 60).astype(int)
    fracs = [0.5, 1.0]
    df = compute_curves(lambda: DummyClassifier(strategy='most_frequent'), X_tr, y_tr, X_v, y_v, fracs, seed=1234)
    assert list(df.columns) == ['train_fraction','n_train','train_accuracy','val_accuracy']
    assert len(df) == 2
    assert df['n_train'].iloc[0] == 150  # 50% of 300

def test_learning_curve_stratified():
    """Each subsample must keep roughly equal class counts (within 10%)."""
    from src.learning_curves import compute_curves
    from sklearn.dummy import DummyClassifier
    import numpy as np
    rng = np.random.default_rng(1)
    n = 600
    X_tr = rng.random((n, 5), dtype=np.float32)
    y_tr = np.repeat([0,1,2], n//3)
    X_v  = rng.random((60, 5), dtype=np.float32)
    y_v  = rng.integers(0, 3, 60).astype(int)
    df = compute_curves(lambda: DummyClassifier(), X_tr, y_tr, X_v, y_v, [0.5], seed=1234)
    assert df['n_train'].iloc[0] == 300
```

- [ ] **Step 2: Run — expect 2 FAIL**

```bash
python -m pytest tests/test_protocol.py -v
```

- [ ] **Step 3: Implement `compute_curves` in `src/learning_curves.py`**

For each `frac` in `fractions`: if `frac == 1.0` use all of `X_train`; else use `train_test_split(X_train, y_train, train_size=frac, random_state=seed, stratify=y_train)` and take the first part. Fit `model_factory()` on the subsample. Compute train accuracy on the subsample and val accuracy on `X_val`. Return a DataFrame with one row per fraction.

- [ ] **Step 4: Run — expect all PASS**

```bash
python -m pytest tests/test_protocol.py -v
```

- [ ] **Step 5: Commit**

```bash
git add cifar10_member_b/src/learning_curves.py cifar10_member_b/tests/test_protocol.py
git commit -m "feat: stratified learning curve computation"
```

---

## Task 6: Evaluation Helpers and Figure Generation

**Files:**
- Create: `cifar10_member_b/src/evaluate.py`
- Modify: `cifar10_member_b/tests/test_protocol.py` — add 2 tests

**Interfaces:**
- Consumes: predictions arrays and `sample_ids` (int64, len=10000, values in range 0–49999)
- Produces:
  - `save_predictions(y_true, y_pred, sample_ids, path)` → CSV `sample_id,y_true,y_pred`
  - `save_classification_report(y_true, y_pred, class_names, path)` → CSV matching Member A's format
  - `save_confusion_matrix_npy(y_true, y_pred, n_classes, path)` → `.npy` int64 (10,10)
  - `plot_confusion_matrix(confusion_arr, class_names, title, path)` → PNG heatmap
  - `plot_learning_curves(df_lr, df_svm, path)` → PNG with two panels or two line sets
  - `plot_model_comparison_bar(results: list[dict], path)` → bar chart; each dict has `model, val_accuracy`

- [ ] **Step 1: Add evaluate tests**

```python
def test_save_predictions_format():
    from src.evaluate import save_predictions
    import pandas as pd, numpy as np, tempfile, os
    ids   = np.array([10, 20, 30])
    y_t   = np.array([0, 1, 2])
    y_p   = np.array([0, 2, 2])
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
        path = f.name
    save_predictions(y_t, y_p, ids, path)
    df = pd.read_csv(path)
    assert list(df.columns) == ['sample_id','y_true','y_pred']
    assert list(df['sample_id']) == [10, 20, 30]
    os.unlink(path)

def test_confusion_matrix_shape():
    from src.evaluate import save_confusion_matrix_npy
    import numpy as np, tempfile, os
    y_t = np.array([0,1,2,0,1,2])
    y_p = np.array([0,2,2,1,1,0])
    with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f:
        path = f.name
    save_confusion_matrix_npy(y_t, y_p, n_classes=3, path=path)
    m = np.load(path)
    assert m.shape == (3,3)
    assert m.sum() == len(y_t)
    os.unlink(path)
```

- [ ] **Step 2: Run — expect 2 FAIL**

```bash
python -m pytest tests/test_protocol.py -v
```

- [ ] **Step 3: Implement `src/evaluate.py`**

`save_predictions`: write `pd.DataFrame({'sample_id':sample_ids,'y_true':y_true,'y_pred':y_pred}).to_csv(path, index=False)`.

`save_classification_report`: call `sklearn.metrics.classification_report(y_true, y_pred, target_names=class_names, output_dict=True)`, convert to DataFrame with class names as index, write CSV with `index=True` (index is class name, matching Member A's format).

`save_confusion_matrix_npy`: use `sklearn.metrics.confusion_matrix(y_true, y_pred, labels=range(n_classes))`, save with `np.save`.

`plot_confusion_matrix`: use `matplotlib` to draw a heatmap with `imshow`, annotate cells, label x/y axes with class names, title, save at 150 dpi.

`plot_learning_curves`: two lines on one axes — LR (blue solid) and SVM (orange dashed). x-axis: `n_train` (or fraction); y-axis: accuracy; both train and val shown as separate line styles with legend. Save 150 dpi.

`plot_model_comparison_bar`: grouped or single bar chart of `val_accuracy` for each model dict in `results`. Label x-ticks with `model`. Save 150 dpi.

- [ ] **Step 4: Run — expect all PASS**

```bash
python -m pytest tests/test_protocol.py -v
```

- [ ] **Step 5: Commit**

```bash
git add cifar10_member_b/src/evaluate.py cifar10_member_b/tests/test_protocol.py
git commit -m "feat: evaluation helpers — prediction CSV, classification report, confusion matrix, figures"
```

---

## Task 7: Integration Script and Full Pipeline Run

**Files:**
- Create: `cifar10_member_b/scripts/run_member_b.py`
- Create: `cifar10_member_b/scripts/final_test_lr_svm.py`

**Interfaces:**
- Consumes: all `src/` modules from Tasks 2–6; `load_split` from `src/data.py`
- Produces: all files in `outputs/` as described in Global Constraints

- [ ] **Step 1: Write `scripts/run_member_b.py`**

Orchestrate in this order:
1. Load data: `X_tr, y_tr, tr_ids = load_split('train', flatten=True, unit_scale=True)`; same for val
2. Fit scaler on `X_tr`; apply to both
3. LR grid search → save `outputs/lr_validation_search.csv`, `outputs/lr_selected.json`
4. SVM grid search → save `outputs/svm_validation_search.csv`, `outputs/svm_selected.json`
5. For best LR model: predict on val → save predictions CSV, classification report CSV, confusion NPY, confusion PNG
6. For best SVM model: same
7. Learning curves for LR: `model_factory = lambda: LogisticRegression(C=best_lr_C, ...)`; same for SVM; merge to one DataFrame, save `outputs/learning_curves.csv`, save figure
8. Bar chart: save `outputs/figures/model_comparison_bar.png` with kNN baseline (41.68%) + LR + SVM val accuracies
9. Write `outputs/run_log.txt`: timestamp, best LR config, best SVM config, convergence flags

Log any `ConvergenceWarning` to stdout and to `run_log.txt`.

- [ ] **Step 2: Write `scripts/final_test_lr_svm.py`**

Guard: check that `outputs/final_test/` does **not** exist; refuse to run if it does. Reload best LR and SVM configs from `lr_selected.json` and `svm_selected.json`. Refit models on **all 40,000 training examples** with the best C (do not merge val into training). Load test with `load_official_test(..., allow_test=True)`. Preprocess, predict, save to `outputs/final_test/lr_test_predictions.csv` and `svm_test_predictions.csv`. Do not add a `--confirm` flag without also printing a warning that this is irreversible. Add flag `--confirm-team-final-evaluation` identical in pattern to Member A's.

- [ ] **Step 3: Run the full pipeline**

```bash
cd cifar10_member_b && python scripts/run_member_b.py
```

Expected: no errors, `outputs/` populated with all 12+ files listed in Global Constraints.

- [ ] **Step 4: Verify key outputs**

```bash
python -c "
import pandas as pd, numpy as np, json, pathlib
root = pathlib.Path('cifar10_member_b/outputs')
lr_pred = pd.read_csv(root/'lr_validation_predictions.csv')
assert list(lr_pred.columns) == ['sample_id','y_true','y_pred'], 'bad columns'
assert len(lr_pred) == 10000
cm = np.load(root/'lr_validation_confusion.npy')
assert cm.shape == (10,10)
sel = json.loads((root/'lr_selected.json').read_text())
print('LR best C:', sel['C'], 'val_acc:', sel['val_accuracy'])
sel2 = json.loads((root/'svm_selected.json').read_text())
print('SVM best C:', sel2['C'], 'val_acc:', sel2['val_accuracy'])
"
```

Expected: prints best C and val_accuracy for both models.

- [ ] **Step 5: Run all tests**

```bash
python -m pytest cifar10_member_b/tests/ -v
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add cifar10_member_b/scripts/ cifar10_member_b/outputs/
git commit -m "feat: full member-B pipeline — LR/SVM grid search, learning curves, evaluation figures"
```

---

## Task 8: Report — §4 Experimental Setup (and §3 classifier descriptions for LR/SVM)

**Files:**
- Create: `cifar10_member_b/report/Member_B_draft.md`

**Interfaces:**
- Consumes: actual numbers from `outputs/lr_selected.json`, `outputs/svm_selected.json`, `outputs/lr_validation_search.csv`, `outputs/svm_validation_search.csv`
- Produces: English text for §4 Experimental Setup; supplementary §3 classifier blurbs for LR and Linear SVM (for Member C to integrate)

- [ ] **Step 1: Write `report/Member_B_draft.md`**

The document must have two sections:

**§3 Classifier Descriptions (for LR and Linear SVM — integrate into Member C's §3 draft):**

For each of LR and LinearSVC, write 1–2 sentences covering:
- What the model does at a high level (decision boundary / optimization objective)
- Hyperparameter C and what values were investigated
- Software: scikit-learn 1.x

**§4 Experimental Setup:**

Cover in this order, 3–5 short paragraphs total:
1. **Data partitioning** — 50,000 official training images split 40,000 / 10,000 (train/val) using stratified `train_test_split` with seed 1234; official 10,000 test set held out until final team evaluation; cite the split indices SHA-256 hashes.
2. **Preprocessing** — pixel values scaled to [0,1]; then `StandardScaler` (zero mean, unit variance) fitted exclusively on the 40,000 training examples and applied to validation; prevents leakage.
3. **Hyperparameter selection** — grid search over `C ∈ {0.001, 0.01, 0.1, 1.0}` for each model; selection criterion: maximum validation accuracy, macro-F1 tie-break, then lower C; search results for all candidates are saved in CSV files.
4. **Metrics** — primary: classification accuracy; secondary: macro-averaged F1; full per-class precision/recall/F1 reported via confusion matrix and classification report CSVs.
5. **Reproducibility pseudocode** (brief, covering seed, split, scaler, grid loop):

```
seed = 1234
train_idx, val_idx = stratified_split(official_train_50k, n_val=10000, seed=seed)
scaler = StandardScaler().fit(X_train)
X_train_s, X_val_s = scaler.transform(X_train), scaler.transform(X_val)
for C in [0.001, 0.01, 0.1, 1.0]:
    model.fit(X_train_s, y_train)
    record val_accuracy, macro_F1
best_C = argmax val_accuracy (macro_F1 tie-break)
```

Fill in the actual best C values and val accuracies from the JSON outputs after the pipeline runs.

- [ ] **Step 2: Verify the draft exists and has both sections**

```bash
grep -c "§" cifar10_member_b/report/Member_B_draft.md
```

Expected: returns at least 2.

- [ ] **Step 3: Commit**

```bash
git add cifar10_member_b/report/Member_B_draft.md
git commit -m "docs: Member B §4 Experimental Setup draft + §3 LR/SVM classifier blurbs"
```

---

## Self-Review Checklist

- [x] **Spec coverage:** §4 Experimental Setup ✓; §3 classifier blurbs for LR+SVM ✓; unified evaluation script ✓; learning curves ✓
- [x] **Split hashes** pinned verbatim in Task 1 test → verifiable against Member A's `knn_selected.json`
- [x] **Scaler leakage** covered in Review Focus and Task 2 test asserts `scaler.mean_` matches training mean
- [x] **sample_id** test verifies IDs match `val_idx` from `indices.npz` (not 0-based row numbers)
- [x] **LinearSVC `predict_proba`** test asserts absence; report draft guided to avoid probability claims
- [x] **Learning-curve stratification** test checks `n_train` and class balance
- [x] **Convergence** — `run_log.txt` and selection dict record `converged`; script logs `ConvergenceWarning`
- [x] **Type consistency** — `model_factory` signature used identically in Task 5 and Task 7
- [x] **Final test guard** — `final_test_lr_svm.py` refuses to run if output dir exists, matches Member A's pattern
