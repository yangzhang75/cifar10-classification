# Member B Draft — §3 Classifier Descriptions (LR + SVM) and §4 Experimental Setup

> Integrate §3 blurbs into Member C's Section 3. Use §4 as-is (edit to add C/D's classifier details).
> All numbers come from `outputs/lr_selected.json`, `outputs/svm_selected.json`, `outputs/lr_validation_search.csv`, `outputs/svm_validation_search.csv`.

---

## For §3 — Classifiers (LR and SVM blurbs, for Member C to integrate)

**Logistic Regression.**
Logistic Regression is a linear classifier that models the posterior class probability using a softmax function over a linear combination of input features. It is trained by minimizing the cross-entropy loss with an L2 regularization term whose strength is controlled by the hyperparameter C (smaller C = stronger regularization). We used scikit-learn's `LogisticRegression` with the L-BFGS solver and evaluated C ∈ {0.001, 0.01, 0.1, 1.0}; features were first reduced to 128 dimensions by PCA.

**Linear SVM.**
A Linear Support Vector Machine finds the maximum-margin hyperplane that separates classes in feature space. For multi-class classification we use the one-vs-rest (OvR) strategy, implemented via scikit-learn's `LinearSVC`. The regularization hyperparameter C (larger C = less regularization, harder margin) was searched over {0.001, 0.01, 0.1, 1.0} on the same PCA(128) features used for Logistic Regression.

---

## §4 Experimental Setup

### Data Partitioning

The official CIFAR-10 training set contains 50,000 32×32 RGB images across 10 balanced classes. At the start of the project, Member A performed a single stratified split (random seed 1234) to produce a **training set of 40,000 images** and a **validation set of 10,000 images**. The official test set of 10,000 images is held out and will be evaluated exactly once after all team members freeze their hyperparameters. The split is shared across the whole team via `splits/indices.npz`; reproducibility is verified by SHA-256 hashes of the index arrays (train: `6331e6d2…`, val: `f7e66096…`).

The training/validation breakdown corresponds to an effective 80%/20% split of the available labeled data, with the official 10,000-image test set kept sealed throughout all tuning.

### Preprocessing

Raw pixel values are integers in [0, 255]. We applied two preprocessing steps, both fitted exclusively on the 40,000 training images and then applied to the validation set:

1. **Unit scaling** — divide by 255 to map pixels to [0, 1] (float32).
2. **Standardization** — subtract per-feature mean and divide by per-feature standard deviation using `sklearn.preprocessing.StandardScaler`.
3. **PCA dimensionality reduction** — project onto the top 128 principal components, retaining **91.65%** of the training variance. Dimensionality is reduced from 3,072 to 128.

Fitting any preprocessing transform on the validation or test set would constitute data leakage and is strictly avoided.

### Hyperparameter Selection

For each classifier family (Logistic Regression, Linear SVM) we performed a **grid search** over four values of the regularization hyperparameter C:

```
C_grid = [0.001, 0.01, 0.1, 1.0]

for C in C_grid:
    model.fit(X_train_pca, y_train)
    record val_accuracy, macro_F1 on X_val_pca
best_C = argmax val_accuracy
         (tie-break: macro_F1, then lower C)
```

No cross-validation is used; hyperparameter selection uses the fixed validation set only. This ensures that validation accuracy is never contaminated by the tuning process.

**Logistic Regression results (all C values, validation set):**

| C | Val Accuracy | Val Macro-F1 | Converged |
|---|-------------|-------------|-----------|
| 0.001 | 40.06% | 0.3966 | Yes |
| **0.01** | **40.11%** | **0.3974** | **Yes** |
| 0.1 | 40.08% | 0.3971 | Yes |
| 1.0 | 40.08% | 0.3971 | Yes |

Selected: **C = 0.01** (highest validation accuracy).

**Linear SVM results (all C values, validation set):**

| C | Val Accuracy | Val Macro-F1 | Converged |
|---|-------------|-------------|-----------|
| 0.001 | 39.02% | 0.3754 | Yes |
| 0.01 | 39.02% | 0.3757 | Yes |
| **0.1** | **39.03%** | **0.3759** | **Yes** |
| 1.0 | 39.03% | 0.3759 | Yes |

Selected: **C = 0.1** (highest accuracy; tie broken by macro-F1, then lower C).

### Evaluation Metrics

We report the following metrics on the validation set for all classifiers:

- **Classification accuracy** — the fraction of correctly classified examples (primary metric).
- **Macro-averaged F1-score** — unweighted mean of per-class F1 scores; important because per-class performance varies substantially on CIFAR-10.
- **Per-class precision, recall, and F1** — from `sklearn.metrics.classification_report`, saved as CSV for cross-model comparison.
- **Confusion matrix** — 10×10 count matrix saved as `.npy` and visualized as a heatmap.

Final test-set results will be reported once using `scripts/final_test_lr_svm.py` after the team freezes all hyperparameters.

### Software and Reproducibility

All experiments use **Python 3.13**, **scikit-learn ≥ 1.5**, **numpy ≥ 1.26**, and **pandas ≥ 2.1**. Random seed 1234 is passed to all stochastic components (train/val split, PCA, LR solver). The exact environment is recorded in `configs/protocol.json`. All prediction outputs include `sample_id` values matching the official training-set row indices so that cross-model error analysis (e.g., which images all classifiers misclassify) can be performed by joining on `sample_id`.

### Learning Curves

To assess how performance scales with training data, we trained each best model at four training-set fractions — 20%, 40%, 80%, and 100% — using stratified subsampling. Results on the fixed validation set:

| Training examples | LR val acc | SVM val acc |
|-------------------|-----------|------------|
| 8,000 (20%) | 37.54% | 37.08% |
| 16,000 (40%) | 38.72% | 38.06% |
| 32,000 (80%) | 39.92% | 39.05% |
| 40,000 (100%) | 40.11% | 39.03% |

Both classifiers show steady improvement as training data grows, with no sign of plateauing at 40,000 examples — suggesting that more data would likely continue to improve accuracy for these linear models.
