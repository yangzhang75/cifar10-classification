"""Evaluation helpers: predictions CSV, classification report, confusion matrix, figures."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
)

CLASS_NAMES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_ids: np.ndarray,
    path: str | Path,
) -> None:
    pd.DataFrame({
        'sample_id': sample_ids,
        'y_true': y_true,
        'y_pred': y_pred,
    }).to_csv(path, index=False)


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...],
    path: str | Path,
) -> None:
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=True,
    )
    pd.DataFrame(report).T.to_csv(path, index=True)


def save_confusion_matrix_npy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    path: str | Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    np.save(path, cm)


def plot_confusion_matrix(
    confusion_arr: np.ndarray,
    class_names: tuple[str, ...],
    title: str,
    path: str | Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(confusion_arr, interpolation='nearest', cmap='Blues')
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    thresh = confusion_arr.max() / 2.0
    for i in range(confusion_arr.shape[0]):
        for j in range(confusion_arr.shape[1]):
            ax.text(j, i, str(confusion_arr[i, j]),
                    ha='center', va='center',
                    color='white' if confusion_arr[i, j] > thresh else 'black',
                    fontsize=7)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curves(
    df_lr: pd.DataFrame,
    df_svm: pd.DataFrame,
    path: str | Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df_lr['n_train'], df_lr['train_accuracy'], 'b-o',  label='LR train')
    ax.plot(df_lr['n_train'], df_lr['val_accuracy'],   'b--o', label='LR val')
    ax.plot(df_svm['n_train'], df_svm['train_accuracy'], 'r-s',  label='SVM train')
    ax.plot(df_svm['n_train'], df_svm['val_accuracy'],   'r--s', label='SVM val')
    ax.set_xlabel('Training examples')
    ax.set_ylabel('Accuracy')
    ax.set_title('Learning Curves — Logistic Regression vs Linear SVM')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_model_comparison_bar(
    results: list[dict],
    path: str | Path,
) -> None:
    models = [r['model'] for r in results]
    accs   = [r['val_accuracy'] for r in results]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(models, accs, color=['#4C72B0', '#DD8452', '#55A868', '#C44E52'])
    ax.set_ylim(0, max(accs) * 1.15)
    ax.set_ylabel('Validation Accuracy')
    ax.set_title('Model Comparison — Validation Accuracy')
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
