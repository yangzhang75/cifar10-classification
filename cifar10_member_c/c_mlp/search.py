"""Expand the MLP search plan, summarise finished runs, freeze the selected MLP and draw Part C figures."""
from __future__ import annotations

import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .bridge import CLASS_NAMES, TEAM_TRAIN_SHA256, TEAM_VAL_SHA256, classification_report_frame, sha256_file, write_json
from .train import FINAL_WEIGHTS, HYPERPARAMETERS, arch_name, full_config, run_id

FINAL_TEST_DIR = 'final_test'
SELECTED_FILE = 'mlp_selected.json'
# Same palette as D's figures so the report looks consistent.
BLUE, ORANGE, AQUA, INK, MUTED, GRID = '#257de0', '#f47230', '#1baf7a', '#191919', '#666666', '#e5e5e5'


def load_plan(path) -> dict:
    return json.loads(Path(path).read_text())


def expand_plan(plan: dict, stages=None, epochs_override=None) -> list[dict]:
    """Ordered, de-duplicated list of {'run_id','config','stages'}. Stages whose base is still
    empty but that declare one are skipped (they wait for the previous stage's choice)."""
    names = list(plan['stages']) if not stages else list(stages)
    seen: dict[str, dict] = {}
    for stage in names:
        spec = plan['stages'][stage]
        if 'base' in spec and not spec['base']:
            continue
        keys = list(spec['grid'])
        for values in itertools.product(*(spec['grid'][k] for k in keys)):
            overrides = {**plan['base'], **spec.get('base', {}), **dict(zip(keys, values))}
            if epochs_override is not None:
                overrides['epochs'] = epochs_override
            cfg = full_config(overrides)
            rid = run_id(cfg)
            if rid in seen:
                seen[rid]['stages'].append(stage)
            else:
                seen[rid] = {'run_id': rid, 'config': cfg, 'stages': [stage]}
    return list(seen.values())


def pending_stages(plan: dict) -> list[str]:
    return [s for s, spec in plan['stages'].items() if 'base' in spec and not spec['base']]


def collect_runs(runs_dir, plan_entries) -> pd.DataFrame:
    rows = []
    for order, entry in enumerate(plan_entries):
        path = Path(runs_dir) / entry['run_id'] / 'metrics.json'
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        if m['debug_subset'] or m['n_val'] != 10000 or m['n_train'] != 40000:
            continue
        if m['training_indices_sha256'] != TEAM_TRAIN_SHA256 or m['validation_indices_sha256'] != TEAM_VAL_SHA256:
            raise ValueError(f"{m['run_id']} was trained on a different split.")
        cfg = dict(m['config'])
        cfg['hidden'] = arch_name(cfg['hidden'])
        rows.append({'plan_order': order, 'run_id': m['run_id'], 'stages': '+'.join(entry['stages']),
                     **{k: cfg[k] for k in HYPERPARAMETERS},
                     'parameters': m['parameters'],
                     'diverged': bool(m.get('diverged', False)),
                     'validation_accuracy': m['validation_accuracy'],
                     'validation_macro_f1': m['validation_macro_f1'],
                     'train_accuracy_clean': m['train_accuracy_clean'],
                     'generalization_gap': m['generalization_gap'],
                     'final_val_loss': m['final_val_loss'],
                     'train_minutes': m['train_seconds'] / 60, 'device': m['device']})
    return pd.DataFrame(rows).astype({c: float for c in METRIC_COLUMNS}) if rows else pd.DataFrame(rows)


METRIC_COLUMNS = ['validation_accuracy', 'validation_macro_f1', 'train_accuracy_clean',
                  'generalization_gap', 'final_val_loss']


def select_best(search: pd.DataFrame) -> pd.Series:
    """Diverged runs (no valid model) are never selected."""
    if 'diverged' in search:
        search = search[~search.diverged.astype(bool)]
    ranked = search.sort_values(['validation_accuracy', 'validation_macro_f1', 'plan_order'],
                                ascending=[False, False, True], kind='mergesort')
    return ranked.iloc[0]


def final_test_already_run(out_dir, runs_dir) -> list[str]:
    found = [str(Path(d) / FINAL_TEST_DIR) for d in (out_dir, runs_dir) if (Path(d) / FINAL_TEST_DIR).exists()]
    selected = Path(out_dir) / SELECTED_FILE
    if selected.exists() and json.loads(selected.read_text()).get('test_evaluated'):
        found.append(f'{selected} (test_evaluated = true)')
    return found


def summarize(plan_path, runs_dir, out_dir, *, log=print) -> dict:
    done = final_test_already_run(out_dir, runs_dir)
    if done:
        raise SystemExit('The final test has already been run, so the MLP selection is frozen: ' + ', '.join(done))
    plan = load_plan(plan_path)
    entries = expand_plan(plan)
    search = collect_runs(runs_dir, entries)
    if search.empty:
        raise SystemExit(f'No finished full-split runs found in {runs_dir}.')
    waiting = pending_stages(plan)
    if waiting:
        log(f'[warn] stages {waiting} have no base yet; the selection below is provisional.')
    if len(search) < len(entries):
        log(f'[warn] only {len(search)} of {len(entries)} planned runs have finished; selection is provisional.')
    best = select_best(search)
    run_dir = Path(runs_dir) / best.run_id
    metrics = json.loads((run_dir / 'metrics.json').read_text())
    preds = pd.read_csv(run_dir / 'validation_predictions.csv')
    report = classification_report_frame(preds.y_true, preds.y_pred, CLASS_NAMES)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    search.to_csv(out / 'mlp_validation_search.csv', index=False)
    shutil.copyfile(run_dir / 'validation_predictions.csv', out / 'mlp_validation_predictions.csv')
    shutil.copyfile(run_dir / 'validation_confusion.npy', out / 'mlp_validation_confusion.npy')
    shutil.copyfile(run_dir / 'history.csv', out / 'mlp_selected_history.csv')
    report.to_csv(out / 'mlp_validation_classification_report.csv')
    selected = {
        'run_id': best.run_id,
        'configuration': metrics['config'],
        'parameters': metrics['parameters'],
        'validation_accuracy': metrics['validation_accuracy'],
        'validation_macro_f1': metrics['validation_macro_f1'],
        'train_accuracy_clean': metrics['train_accuracy_clean'],
        'checkpoint_file': f'{best.run_id}/{FINAL_WEIGHTS}',
        'checkpoint_sha256': sha256_file(run_dir / FINAL_WEIGHTS),
        'runs_completed': int(len(search)),
        'runs_planned': len(entries),
        'stages_without_base': waiting,
        'selected_using': plan.get('selection'),
        'training_examples': metrics['n_train'],
        'validation_examples': metrics['n_val'],
        'device': metrics['device'],
        'refit_on_validation': False,
        'test_evaluated': False,
        'training_indices_sha256': metrics['training_indices_sha256'],
        'validation_indices_sha256': metrics['validation_indices_sha256'],
    }
    write_json(out / SELECTED_FILE, selected)
    figures = out / 'figures'
    plot_architecture(search, figures / 'mlp_architecture_lr.png')
    plot_regularization(search, plan, figures / 'mlp_regularization.png')
    plot_curves(runs_dir, search, best, figures / 'mlp_training_curves.png')
    plot_confusion(np.load(run_dir / 'validation_confusion.npy'), figures / 'mlp_validation_confusion.png')
    return selected


# --------------------------------------------------------------------------- figures

def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _style(ax, grid_axis='y'):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7)
    if grid_axis:
        getattr(ax, f'{grid_axis}axis').grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _stage(search, name):
    return search[search.stages.str.split('+').apply(lambda s: name in s)]


def plot_architecture(search, path) -> None:
    data = _stage(search, 'architecture')
    if data.empty:
        return
    plt = _plt()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    archs = list(dict.fromkeys(data.sort_values('plan_order').hidden))
    lrs = sorted(data.lr.unique())
    x = np.arange(len(archs))
    width = 0.8 / len(lrs)
    colors = [ORANGE, BLUE, AQUA, '#8b5cf6'][:len(lrs)]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    lo = np.nanmin(data.validation_accuracy) * 100
    ax.set_ylim(max(0, np.floor((lo - 5) / 5) * 5), np.ceil(np.nanmax(data.validation_accuracy) * 100 / 5) * 5 + 3)
    for i, lr in enumerate(lrs):
        vals = [data[(data.hidden == a) & (data.lr == lr)].validation_accuracy.mean() * 100 for a in archs]
        bars = ax.bar(x + (i - (len(lrs) - 1) / 2) * width, vals, width * 0.95,
                      color=colors[i % len(colors)], label=f'lr = {lr:g}')
        for b in bars:
            h = b.get_height()
            ax.annotate(f'{h:.1f}' if np.isfinite(h) else 'diverged',
                        (b.get_x() + b.get_width() / 2, h if np.isfinite(h) else ax.get_ylim()[0] + 1),
                        xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=6,
                        color=INK if np.isfinite(h) else MUTED, rotation=0 if np.isfinite(h) else 90)
    ax.set_xticks(x, [a.replace('-', '–') for a in archs], fontsize=7)
    ax.set_xlabel('Hidden layer widths', color=INK, fontsize=8)
    ax.set_ylabel('Validation accuracy (%)', color=INK, fontsize=8)
    ax.set_title('MLP: architecture × learning rate (wd 5e-4, no dropout)', fontsize=9, color=INK, pad=20)
    ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=len(lrs))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_regularization(search, plan, path) -> None:
    data = _stage(search, 'regularization')
    if data.empty:
        return
    plt = _plt()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wds = sorted(data.weight_decay.unique())
    dos = sorted(data.dropout.unique())
    grid = np.full((len(dos), len(wds)), np.nan)
    for _, r in data.iterrows():
        grid[dos.index(r.dropout), wds.index(r.weight_decay)] = r.validation_accuracy * 100
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=200, gridspec_kw={'width_ratios': [1, 1.25]})
    ax = axes[0]
    im = ax.imshow(grid, cmap='Blues', aspect='auto')
    vmid = np.nanmin(grid) + (np.nanmax(grid) - np.nanmin(grid)) / 2
    for i in range(len(dos)):
        for j in range(len(wds)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f'{grid[i, j]:.1f}', ha='center', va='center', fontsize=7,
                        color='white' if grid[i, j] > vmid else INK)
    ax.set_xticks(range(len(wds)), [f'{w:g}' for w in wds], fontsize=7)
    ax.set_yticks(range(len(dos)), [f'{d:g}' for d in dos], fontsize=7)
    ax.set_xlabel('Weight decay (L2)', color=INK, fontsize=8)
    ax.set_ylabel('Dropout rate', color=INK, fontsize=8)
    ax.set_title('Validation accuracy (%)', fontsize=8, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelcolor=INK)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)

    ax = axes[1]
    xs = np.arange(len(wds))
    for do, color in zip([dos[0], dos[-1]], [ORANGE, BLUE]):
        sub = data[data.dropout == do].set_index('weight_decay').reindex(wds)
        ax.plot(xs, sub.train_accuracy_clean * 100, color=color, linestyle='--', marker='o', markersize=3,
                linewidth=1.6, label=f'dropout {do:g}: training')
        ax.plot(xs, sub.validation_accuracy * 100, color=color, marker='o', markersize=3, linewidth=1.6,
                label=f'dropout {do:g}: validation')
    ax.set_xticks(xs, [f'{w:g}' for w in wds], fontsize=7)
    ax.set_xlabel('Weight decay (L2)', color=INK, fontsize=8)
    ax.set_ylabel('Accuracy (%)', color=INK, fontsize=8)
    ax.set_title('Training vs validation accuracy', fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=6)
    _style(ax)
    stage_base = plan['stages']['regularization'].get('base', {})
    arch = arch_name(stage_base['hidden']) if 'hidden' in stage_base else ''
    fig.suptitle(f'MLP regularisation ({arch}, lr {stage_base.get("lr", plan["base"]["lr"]):g})',
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_curves(runs_dir, search, best, path) -> None:
    """Loss/accuracy per epoch: selected run vs the same network with no regularisation (if trained)."""
    plt = _plt()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    same = search[(search.hidden == best.hidden) & (search.lr == best.lr)]
    plain = same[(same.weight_decay == 0) & (same.dropout == 0) & (same.augment == 'none')]
    runs = [(best.run_id, BLUE, f'selected (wd {best.weight_decay:g}, dropout {best.dropout:g}, {best.augment})')]
    if not plain.empty and plain.iloc[0].run_id != best.run_id:
        runs.append((plain.iloc[0].run_id, ORANGE, 'no regularisation (wd 0, dropout 0, none)'))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=200)
    for rid, color, label in runs:
        h = pd.read_csv(Path(runs_dir) / rid / 'history.csv')
        axes[0].plot(h.epoch, h.train_loss, color=color, linestyle='--', linewidth=1.6, label=f'{label}: train')
        axes[0].plot(h.epoch, h.val_loss, color=color, linewidth=1.6, label=f'{label}: validation')
        axes[1].plot(h.epoch, h.val_acc * 100, color=color, linewidth=1.6, label=label)
    axes[0].set_ylabel('Cross-entropy loss', color=INK, fontsize=8)
    axes[1].set_ylabel('Validation accuracy (%)', color=INK, fontsize=8)
    for ax in axes:
        ax.set_xlabel('Epoch', color=INK, fontsize=8)
        _style(ax)
        ax.legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cm, path) -> None:
    plt = _plt()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rates = cm / cm.sum(1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=200)
    ax.imshow(rates, cmap='Blues', vmin=0, vmax=100)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f'{rates[i, j]:.0f}', ha='center', va='center', fontsize=6,
                    color='white' if rates[i, j] > 50 else INK)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=7)
    ax.set_xlabel('Predicted class', color=INK, fontsize=8)
    ax.set_ylabel('True class', color=INK, fontsize=8)
    ax.set_title('MLP validation confusion matrix (% of each true class)', fontsize=8, color=INK)
    ax.tick_params(length=0, labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
