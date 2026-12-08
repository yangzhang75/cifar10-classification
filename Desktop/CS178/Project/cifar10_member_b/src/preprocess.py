"""Preprocessing pipeline: StandardScaler + PCA, fit on training data only."""
from __future__ import annotations
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler(copy=False)
    scaler.fit(X_train)
    return scaler


def apply_scaler(scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    return scaler.transform(X).astype(np.float32)


def fit_pca(X_train_scaled: np.ndarray, n_components: int) -> PCA:
    pca = PCA(n_components=n_components, random_state=1234)
    pca.fit(X_train_scaled)
    return pca


def apply_pca(pca: PCA, X_scaled: np.ndarray) -> np.ndarray:
    return pca.transform(X_scaled).astype(np.float32)
