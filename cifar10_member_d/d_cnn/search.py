"""Expand the search plan, summarise finished runs, freeze the selected CNN and draw Part D figures."""
from __future__ import annotations

import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .a_bridge import CLASS_NAMES, TEAM_TRAIN_SHA256, TEAM_VAL_SHA256
from .metrics import classification_report_frame, sha256_file, write_json
from .train import FINAL_WEIGHTS, HYPERPARAMETERS, full_config, run_id

AUG_ORDER = ['none', 'flip', 'crop', 'crop_flip', 'crop_flip_cutout']
AUG_LABELS = {'none': 'None', 'flip': 'Flip', 'crop': 'Crop', 'crop_flip': 'Crop+Flip',
              'crop_flip_cutout': 'Crop+Flip\n+Cutout'}
# Reference palette (dataviz skill): slot 1 blue, slot 2 orange; recessive greys for text/grid.
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e5e5e5'


def load_plan(path) -> dict:
    return json.loads(Path(path).read_text())


def expand_plan(plan: dict, stages=None, epochs_override=None) -> list[dict]:
    """Ordered, de-duplicated list of {'run_id','config','stages'}."""
    names = list(plan['stages']) if not stages else list(stages)
    seen: dict[str, dict] = {}
    for stage in names:
        grid = plan['stages'][stage]['grid']
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            overrides = {**plan['base'], **dict(zip(keys, values))}
            if epochs_override is not None:
                overrides['epochs'] = epochs_override
            cfg = full_config(overrides)
            rid = run_id(cfg)
            if rid in seen:
                seen[rid]['stages'].append(stage)
            else:
                seen[rid] = {'run_id': rid, 'config': cfg, 'stages': [stage]}
    return list(seen.values())


def collect_runs(runs_dir, plan_entries) -> pd.DataFrame:
    """Finished, full-split runs of the plan, in plan order."""
    rows = []
    for order, entry in enumerate(plan_entries):
        metrics_path = Path(runs_dir) / entry['run_id'] / 'metrics.json'
        if not metrics_path.exists():
            continue
        m = json.loads(metrics_path.read_text())
        if m['debug_subset'] or m['n_val'] != 10000 or m['n_train'] != 40000:
            continue
        if m['training_indices_sha256'] != TEAM_TRAIN_SHA256 or m['validation_indices_sha256'] != TEAM_VAL_SHA256:
            raise ValueError(f"{m['run_id']} was trained on a different split.")
        rows.append({'plan_order': order, 'run_id': m['run_id'], 'stages': '+'.join(entry['stages']),
                     **{k: m['config'][k] for k in HYPERPARAMETERS},
                     'validation_accuracy': m['validation_accuracy'],
                     'validation_macro_f1': m['validation_macro_f1'],
                     'train_accuracy_clean': m['train_accuracy_clean'],
                     'generalization_gap': m['generalization_gap'],
                     'final_val_loss': m['final_val_loss'],
                     'train_minutes': m['train_seconds'] / 60, 'device': m['device']})
    return pd.DataFrame(rows)


def select_best(search: pd.DataFrame) -> pd.Series:
    ranked = search.sort_values(['validation_accuracy', 'validation_macro_f1', 'plan_order'],
                                ascending=[False, False, True], kind='mergesort')
    return ranked.iloc[0]


COMPARISON_COLUMNS = ['augment', 'n_configs_searched',
                      'controlled_val_acc', 'controlled_val_macro_f1', 'controlled_train_acc_clean',
                      'controlled_gap', 'controlled_run_id',
                      'tuned_val_acc', 'tuned_val_macro_f1', 'tuned_lr', 'tuned_weight_decay',
                      'tuned_gap', 'tuned_run_id']
FINAL_TEST_DIR = 'final_test'


def final_test_already_run(out_dir, runs_dir) -> list[str]:
    """Places that show the one-time test evaluation has happened (repo outputs or the runs folder on Drive)."""
    found = [str(Path(d) / FINAL_TEST_DIR) for d in (out_dir, runs_dir) if (Path(d) / FINAL_TEST_DIR).exists()]
    selected = Path(out_dir) / 'cnn_selected.json'
    if selected.exists() and json.loads(selected.read_text()).get('test_evaluated'):
        found.append(f'{selected} (test_evaluated = true)')
    return found


def augmentation_comparison(search: pd.DataFrame, base: dict) -> pd.DataFrame:
    """Per augmentation: the controlled run (base hyperparameters) and the best tuned run."""
    rows = []
    other = [k for k in HYPERPARAMETERS if k not in ('augment',)]
    for aug in AUG_ORDER:
        subset = search[search.augment == aug]
        if subset.empty:
            continue
        base_cfg = full_config({**base, 'augment': aug})
        controlled = subset[np.logical_and.reduce([subset[k] == base_cfg[k] for k in other])]
        tuned = select_best(subset)
        row = {'augment': aug, 'n_configs_searched': len(subset)}
        if not controlled.empty:
            c = controlled.iloc[0]
            row.update({'controlled_val_acc': c.validation_accuracy, 'controlled_val_macro_f1': c.validation_macro_f1,
                        'controlled_train_acc_clean': c.train_accuracy_clean,
                        'controlled_gap': c.generalization_gap, 'controlled_run_id': c.run_id})
        row.update({'tuned_val_acc': tuned.validation_accuracy, 'tuned_val_macro_f1': tuned.validation_macro_f1,
                    'tuned_lr': tuned.lr, 'tuned_weight_decay': tuned.weight_decay,
                    'tuned_gap': tuned.generalization_gap, 'tuned_run_id': tuned.run_id})
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=COMPARISON_COLUMNS)


def summarize(plan_path, runs_dir, out_dir, *, epochs_override=None, log=print) -> dict:
    done = final_test_already_run(out_dir, runs_dir)
    if done:
        raise SystemExit('The final test has already been run, so the CNN selection is frozen: ' + ', '.join(done))
    plan = load_plan(plan_path)
    entries = expand_plan(plan, epochs_override=epochs_override)
    search = collect_runs(runs_dir, entries)
    if search.empty:
        raise SystemExit(f'No finished full-split runs found in {runs_dir}.')
    if len(search) < len(entries):
        log(f'[warn] only {len(search)} of {len(entries)} planned runs have finished; '
            'the selection below is provisional until the search is complete.')
    best = select_best(search)
    run_dir = Path(runs_dir) / best.run_id
    weights = run_dir / FINAL_WEIGHTS
    metrics = json.loads((run_dir / 'metrics.json').read_text())
    preds = pd.read_csv(run_dir / 'validation_predictions.csv')
    report = classification_report_frame(preds.y_true, preds.y_pred, CLASS_NAMES)
    comparison = augmentation_comparison(
        search, plan['base'] | ({'epochs': epochs_override} if epochs_override else {}))
    checkpoint_sha = sha256_file(weights)

    # Everything is computed; only now write the outputs.
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    search.to_csv(out / 'cnn_validation_search.csv', index=False)
    shutil.copyfile(run_dir / 'validation_predictions.csv', out / 'cnn_validation_predictions.csv')
    shutil.copyfile(run_dir / 'validation_confusion.npy', out / 'cnn_validation_confusion.npy')
    shutil.copyfile(run_dir / 'history.csv', out / 'cnn_selected_history.csv')
    report.to_csv(out / 'cnn_validation_classification_report.csv')
    selected = {
        'run_id': best.run_id,
        'configuration': metrics['config'],
        'validation_accuracy': metrics['validation_accuracy'],
        'validation_macro_f1': metrics['validation_macro_f1'],
        'train_accuracy_clean': metrics['train_accuracy_clean'],
        'checkpoint_file': f'{best.run_id}/{FINAL_WEIGHTS}',
        'checkpoint_sha256': checkpoint_sha,
        'runs_completed': int(len(search)),
        'runs_planned': len(entries),
        'selected_using': plan.get('selection', 'validation accuracy, macro-F1 tie-break'),
        'training_examples': metrics['n_train'],
        'validation_examples': metrics['n_val'],
        'refit_on_validation': False,
        'test_evaluated': False,
        'training_indices_sha256': metrics['training_indices_sha256'],
        'validation_indices_sha256': metrics['validation_indices_sha256'],
    }
    write_json(out / 'cnn_selected.json', selected)
    comparison.to_csv(out / 'cnn_augmentation_comparison.csv', index=False)
    plot_augmentation(comparison, out / 'figures' / 'cnn_augmentation_comparison.png')
    plot_curves(runs_dir, comparison, out / 'figures' / 'cnn_augmentation_curves.png')
    return selected


def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_augmentation(comparison: pd.DataFrame, path) -> None:
    """Grouped bars: clean training accuracy vs validation accuracy per augmentation (controlled runs)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = comparison.dropna(subset=['controlled_val_acc'])
    if data.empty:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(data))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    bars_tr = ax.bar(x - width / 2 - 0.01, data.controlled_train_acc_clean * 100, width, color=ORANGE,
                     label='Training accuracy (40k, clean images)')
    bars_va = ax.bar(x + width / 2 + 0.01, data.controlled_val_acc * 100, width, color=BLUE, label='Validation accuracy (10k)')
    for bar in bars_va:
        ax.annotate(f'{bar.get_height():.1f}', (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=7, color=INK)
    ax.set_xticks(x, [AUG_LABELS[a] for a in data.augment], fontsize=8)
    low = min(data.controlled_val_acc.min() * 100 - 10, 50)
    ax.set_ylim(max(0, np.floor(low / 10) * 10), 101)
    ax.set_ylabel('Accuracy (%)', color=INK)
    ax.set_title('ResNet-18: effect of data augmentation (same hyperparameters)', fontsize=9, color=INK, pad=22)
    ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_curves(runs_dir, comparison: pd.DataFrame, path) -> None:
    """Validation accuracy and loss per epoch for the controlled runs (no aug vs augmented)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = comparison.dropna(subset=['controlled_run_id'])
    data = data[data.augment.isin(['none', 'crop_flip'])]
    if data.empty:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=200)
    for _, row in data.iterrows():
        hist = pd.read_csv(Path(runs_dir) / row.controlled_run_id / 'history.csv')
        color = BLUE if row.augment == 'crop_flip' else ORANGE
        label = AUG_LABELS[row.augment].replace('\n', ' ')
        axes[0].plot(hist.epoch, hist.train_loss, color=color, linewidth=2, linestyle='--', label=f'{label}: train (augmented batches)')
        axes[0].plot(hist.epoch, hist.val_loss, color=color, linewidth=2, label=f'{label}: validation')
        axes[1].plot(hist.epoch, hist.val_acc * 100, color=color, linewidth=2, label=label)
    axes[0].set_ylabel('Cross-entropy loss', color=INK)
    axes[1].set_ylabel('Validation accuracy (%)', color=INK)
    for ax in axes:
        ax.set_xlabel('Epoch', color=INK)
        _style(ax)
        ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
