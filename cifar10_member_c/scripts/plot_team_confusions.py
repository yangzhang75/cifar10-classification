"""Draw the confusion matrices of all five selected models side by side, on one color scale.

  python cifar10_member_c/scripts/plot_team_confusions.py                 # validation
  python cifar10_member_c/scripts/plot_team_confusions.py --split test    # after the final test

Reads each member's committed confusion matrix (rows = true class, counts) and writes
cifar10_member_c/outputs/figures/team_<split>_confusions.png. Each cell shows the percentage of that
true class predicted as each class. Reads only the saved matrices, never the images.
"""
import argparse
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_mlp.bridge import C_ROOT, CLASS_NAMES, REPO_ROOT  # noqa: E402

MODELS = {
    'validation': [
        ('kNN', 'cifar10_member_a/outputs/knn_validation_confusion.npy'),
        ('Logistic regression', 'cifar10_member_b/outputs/lr_validation_confusion.npy'),
        ('Linear SVM', 'cifar10_member_b/outputs/svm_validation_confusion.npy'),
        ('MLP', 'cifar10_member_c/outputs/mlp_validation_confusion.npy'),
        ('ResNet-18 CNN', 'cifar10_member_d/outputs/cnn_validation_confusion.npy'),
    ],
    'test': [
        ('kNN', 'cifar10_member_a/outputs/final_test/knn_test_confusion.npy'),
        ('Logistic regression', 'cifar10_member_b/outputs/final_test/lr_test_confusion.npy'),
        ('Linear SVM', 'cifar10_member_b/outputs/final_test/svm_test_confusion.npy'),
        ('MLP', 'cifar10_member_c/outputs/final_test/mlp_test_confusion.npy'),
        ('ResNet-18 CNN', 'cifar10_member_d/outputs/final_test/cnn_test_confusion.npy'),
    ],
}
INK = '#191919'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', choices=sorted(MODELS), default='validation')
    split = p.parse_args().split
    models = MODELS[split]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(models), figsize=(15, 3.6), dpi=200)
    for i, (ax, (name, rel)) in enumerate(zip(axes, models)):
        cm = np.load(REPO_ROOT / rel, allow_pickle=False)
        if cm.shape != (10, 10):
            raise SystemExit(f'{rel}: expected a 10x10 matrix, got {cm.shape}')
        rates = cm / cm.sum(1, keepdims=True) * 100
        im = ax.imshow(rates, cmap='Blues', vmin=0, vmax=100)
        for r in range(10):
            for c in range(10):
                ax.text(c, r, f'{rates[r, c]:.0f}', ha='center', va='center', fontsize=4.5,
                        color='white' if rates[r, c] > 50 else INK)
        # Round half up from the exact count ratio so 94.05% prints as 94.1%, as in the report.
        acc = Decimal(int(np.trace(cm)) * 100) / Decimal(int(cm.sum()))
        acc = acc.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)
        ax.set_title(f'{name} ({acc}%)', fontsize=8, color=INK)
        ax.set_xticks(range(10), CLASS_NAMES, rotation=60, ha='right', fontsize=5.5)
        ax.set_yticks(range(10), CLASS_NAMES if i == 0 else [], fontsize=5.5)
        ax.set_xlabel('Predicted class', fontsize=6.5, color=INK)
        if i == 0:
            ax.set_ylabel('True class', fontsize=6.5, color=INK)
        ax.tick_params(length=0, labelcolor=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    cbar = fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label('% of true class', fontsize=6.5)
    out = C_ROOT / 'outputs' / 'figures' / f'team_{split}_confusions.png'
    fig.savefig(out, bbox_inches='tight')
    print(out)


if __name__ == '__main__':
    main()
