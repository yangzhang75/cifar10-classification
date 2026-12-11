"""Team-wide results: summary table, accuracy bar chart, and error-overlap analysis.

Reads prediction files (``sample_id,y_true,y_pred``) listed in a registry. The official
test images are read only with include_test (after the one-time final evaluation), to draw
the example figure of test images that every model misclassifies. Files are merged on
``sample_id`` -- never by row order -- and checked for consistency:
  * every model covers exactly the same IDs, without duplicates;
  * all models agree on ``y_true`` for every ID;
  * validation IDs equal A's stored validation indices (official-train namespace);
  * test IDs are exactly 0..9,999 (official-test namespace).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .a_bridge import CLASS_NAMES, N_CLASSES, N_TEST, REPO_ROOT, stored_split_indices
from .metrics import PREDICTION_COLUMNS, classification_metrics, write_json

SPLITS = ('validation', 'test')
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e5e5e5'


class PredictionFileError(ValueError):
    pass


# --------------------------------------------------------------------------- loading

def read_predictions(path, split: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [c for c in PREDICTION_COLUMNS if c not in frame.columns]
    if missing:
        raise PredictionFileError(f'{path}: missing columns {missing}; expected {PREDICTION_COLUMNS}')
    frame = frame[PREDICTION_COLUMNS]
    if frame.isna().any().any():
        raise PredictionFileError(f'{path}: contains empty values')
    values = frame.to_numpy(dtype=float)
    if not np.array_equal(values, np.round(values)):
        raise PredictionFileError(f'{path}: non-integer values in {PREDICTION_COLUMNS}')
    frame = frame.astype(np.int64)
    if frame.sample_id.duplicated().any():
        raise PredictionFileError(f'{path}: duplicated sample_id values')
    for col in ('y_true', 'y_pred'):
        if not frame[col].between(0, N_CLASSES - 1).all():
            raise PredictionFileError(f'{path}: {col} outside 0..{N_CLASSES - 1}')
    expected = expected_ids(split)
    if len(frame) != len(expected) or not np.array_equal(np.sort(frame.sample_id.to_numpy()), expected):
        raise PredictionFileError(
            f'{path}: sample_id set is not the team {split} split '
            f'({"official-train IDs from A splits/indices.npz" if split == "validation" else "official-test IDs 0-9999"}).')
    frame = frame.sort_values('sample_id').reset_index(drop=True)
    check_labels(frame, split, path)
    return frame


def check_labels(frame: pd.DataFrame, split: str, path) -> None:
    """y_true must be the real label. Validation: compared with A's archive when it is present
    (no download is triggered). Test: the official test set has exactly 1,000 images per class."""
    if split == 'validation':
        from .a_bridge import A_ROOT, a_data
        if (A_ROOT / 'data' / 'raw' / a_data.ARCHIVE).exists():
            _, labels = a_data.load_official_train()
            bad = int((labels[frame.sample_id.to_numpy()] != frame.y_true.to_numpy()).sum())
            if bad:
                raise PredictionFileError(f'{path}: y_true differs from the CIFAR-10 label for {bad} images')
    elif split == 'test':
        counts = np.bincount(frame.y_true.to_numpy(), minlength=N_CLASSES)
        if not np.all(counts == N_TEST // N_CLASSES):
            raise PredictionFileError(f'{path}: test y_true has class counts {counts.tolist()}, '
                                      f'expected {N_TEST // N_CLASSES} per class')


def expected_ids(split: str) -> np.ndarray:
    if split == 'validation':
        return np.sort(stored_split_indices()[1].astype(np.int64))
    if split == 'test':
        return np.arange(N_TEST, dtype=np.int64)
    raise ValueError(split)


def load_registry(path) -> list[dict]:
    registry = json.loads(Path(path).read_text())
    models = registry['models']
    names = [m['name'] for m in models]
    if len(set(names)) != len(names):
        raise ValueError('Model names in the registry must be unique.')
    return models


def resolve(path_str: str | None, base: Path) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    return p if p.is_absolute() else (base / p)


def load_split_predictions(models, split: str, base: Path, *, strict: bool, log=print):
    """{name: frame} for models that have a file for this split, plus a merged wide table."""
    frames = {}
    for m in models:
        path = resolve(m.get(split), base)
        if path is None or not path.exists():
            msg = f'[{split}] {m["name"]}: no prediction file ({path})'
            if strict:
                raise FileNotFoundError(msg)
            log(msg + ' -- skipped')
            continue
        frames[m['name']] = read_predictions(path, split)
    if not frames:
        return frames, None
    names = list(frames)
    reference = frames[names[0]]
    merged = reference[['sample_id', 'y_true']].copy()
    for name in names:
        f = frames[name]
        joined = merged[['sample_id', 'y_true']].merge(f, on='sample_id', how='outer', suffixes=('', '_m'),
                                                      validate='one_to_one', indicator=True)
        if (joined['_merge'] != 'both').any():
            raise PredictionFileError(f'[{split}] {name} covers different sample_ids from {names[0]}')
        if (joined.y_true != joined.y_true_m).any():
            bad = int((joined.y_true != joined.y_true_m).sum())
            raise PredictionFileError(f'[{split}] {name}: y_true disagrees with {names[0]} on {bad} samples '
                                      '(files are probably misaligned or from another split)')
        merged = merged.merge(f[['sample_id', 'y_pred']].rename(columns={'y_pred': name}),
                              on='sample_id', validate='one_to_one')
    return frames, merged


# --------------------------------------------------------------------------- analysis

def summary_table(models, merged_by_split: dict) -> pd.DataFrame:
    rows = []
    for m in models:
        row = {'model': m['name'], 'member': m.get('member', ''), 'notes': m.get('notes', '')}
        for split, merged in merged_by_split.items():
            if merged is None or m['name'] not in merged:
                continue
            stats = classification_metrics(merged.y_true, merged[m['name']], N_CLASSES)
            row[f'{split}_accuracy'] = stats['accuracy']
            row[f'{split}_macro_f1'] = stats['macro_f1']
            row[f'{split}_n'] = stats['n']
            worst = int(np.argmin(stats['per_class_recall']))
            row[f'{split}_worst_class'] = f"{CLASS_NAMES[worst]} ({stats['per_class_recall'][worst]:.1%})"
        rows.append(row)
    return pd.DataFrame(rows)


def per_class_recall(merged: pd.DataFrame, names) -> pd.DataFrame:
    table = {}
    for name in names:
        table[name] = classification_metrics(merged.y_true, merged[name], N_CLASSES)['per_class_recall']
    return pd.DataFrame(table, index=list(CLASS_NAMES)).rename_axis('class')


def error_overlap(merged: pd.DataFrame, names) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Pairwise and group-level statistics on *which* samples each model gets wrong."""
    y = merged.y_true.to_numpy()
    preds = {n: merged[n].to_numpy() for n in names}
    wrong = {n: preds[n] != y for n in names}
    n_total = len(y)
    pairs = []
    for a, b in itertools.permutations(names, 2):
        wa, wb = wrong[a], wrong[b]
        both = int((wa & wb).sum())
        union = int((wa | wb).sum())
        expected = wa.sum() * wb.sum() / n_total  # if errors were independent
        same_label = int((wa & wb & (preds[a] == preds[b])).sum())
        pairs.append({
            'model_a': a, 'model_b': b,
            'errors_a': int(wa.sum()), 'errors_b': int(wb.sum()),
            'both_wrong': both,
            'jaccard_errors': both / union if union else float('nan'),
            'p_b_wrong_given_a_wrong': both / wa.sum() if wa.sum() else float('nan'),
            'expected_both_if_independent': float(expected),
            'overlap_lift_vs_independent': both / expected if expected else float('nan'),
            'error_correlation_phi': _phi(wa, wb),
            'both_wrong_same_prediction_frac': same_label / both if both else float('nan'),
            'a_wrong_b_right': int((wa & ~wb).sum()),
            'a_right_b_wrong': int((~wa & wb).sum()),
            'prediction_agreement': float((preds[a] == preds[b]).mean()),
        })
    pair_frame = pd.DataFrame(pairs)

    # The project description's question: are (most of) the more accurate classifier's errors
    # also errors of the less accurate one?
    containment = []
    for a, b in itertools.combinations(names, 2):
        better, worse = (a, b) if wrong[a].sum() <= wrong[b].sum() else (b, a)
        n_better = int(wrong[better].sum())
        shared = int((wrong[better] & wrong[worse]).sum())
        containment.append({'more_accurate': better, 'less_accurate': worse,
                            'errors_more_accurate': n_better, 'errors_less_accurate': int(wrong[worse].sum()),
                            'also_wrong_in_less_accurate': shared,
                            'share_of_errors_contained': shared / n_better if n_better else float('nan')})

    wrong_matrix = np.stack([wrong[n] for n in names], axis=1)
    n_wrong = wrong_matrix.sum(1)
    hist = np.bincount(n_wrong, minlength=len(names) + 1)
    group = {
        'models': list(names),
        'n_samples': n_total,
        'samples_by_number_of_models_wrong': {str(k): int(v) for k, v in enumerate(hist)},
        'all_models_wrong': int(hist[len(names)]),
        'all_models_right': int(hist[0]),
        'oracle_accuracy_any_model_right': float((n_wrong < len(names)).mean()),
        # With two models a "vote" is only a tie-break to the first model, so it is reported from three on.
        'plurality_vote_accuracy': (float((plurality_vote(merged, names) == y).mean())
                                    if len(names) >= 3 else None),
        'error_containment': containment,
    }
    all_wrong = merged.loc[n_wrong == len(names), ['sample_id', 'y_true'] + list(names)].copy()
    all_wrong.insert(2, 'true_class', [CLASS_NAMES[i] for i in all_wrong.y_true])
    group['all_wrong_by_true_class'] = {CLASS_NAMES[c]: int((all_wrong.y_true == c).sum()) for c in range(N_CLASSES)}
    if len(names) >= 2:
        unique_errors = {n: int((wrong[n] & (n_wrong == 1)).sum()) for n in names}
        group['errors_made_only_by_this_model'] = unique_errors
    return pair_frame, group, all_wrong


def _phi(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(float), b.astype(float)
    if a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def plurality_vote(merged: pd.DataFrame, names) -> np.ndarray:
    """Most common prediction; ties go to the model listed first in the registry among the tied labels."""
    preds = merged[list(names)].to_numpy()
    out = np.empty(len(preds), dtype=np.int64)
    for i, row in enumerate(preds):
        counts = np.bincount(row, minlength=N_CLASSES)
        tied = np.flatnonzero(counts == counts.max())
        out[i] = next(p for p in row if p in tied)
    return out


def matrix(pair_frame: pd.DataFrame, names, column: str, diagonal=1.0) -> pd.DataFrame:
    mat = pd.DataFrame(diagonal, index=list(names), columns=list(names), dtype=float)
    for _, r in pair_frame.iterrows():
        mat.loc[r.model_a, r.model_b] = r[column]
    return mat


# --------------------------------------------------------------------------- figures

def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def plot_accuracy_bars(table: pd.DataFrame, path) -> None:
    plt = _plt()
    series = [(s, c) for s, c in (('validation', BLUE), ('test', ORANGE)) if f'{s}_accuracy' in table]
    data = table.dropna(subset=[f'{s}_accuracy' for s, _ in series], how='all')
    x = np.arange(len(data))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(4.0, 1.25 * len(data) + 1.5), 3.2), dpi=200)
    for i, (split, color) in enumerate(series):
        values = data[f'{split}_accuracy'].to_numpy(dtype=float) * 100
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, np.nan_to_num(values), width - 0.03, color=color,
                      label=f'{split.capitalize()} accuracy')
        for bar, v in zip(bars, values):
            if not np.isnan(v):
                ax.annotate(f'{v:.1f}', (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 2),
                            textcoords='offset points', ha='center', va='bottom', fontsize=7, color=INK)
    ax.axhline(10, color=MUTED, linewidth=0.8, linestyle=':')
    ax.text(1.005, 10, 'chance', transform=ax.get_yaxis_transform(), ha='left', va='center',
            fontsize=6.5, color=MUTED)
    ax.set_xticks(x, [n.replace(' (', '\n(') for n in data.model], fontsize=7.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Accuracy (%)', color=INK)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=7, loc='upper left')
    else:
        ax.set_title(f'{series[0][0].capitalize()} accuracy by model', fontsize=9, color=INK)
    _style(ax)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_overlap_heatmap(mat: pd.DataFrame, path, title: str) -> None:
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('blues', ['#f3f8fe', '#9cc5f4', '#257de0', '#0b3d78'])
    n = len(mat)
    fig, ax = plt.subplots(figsize=(1.0 * n + 2.2, 0.85 * n + 1.4), dpi=200)
    values = mat.to_numpy(dtype=float)
    shown = np.where(np.eye(n, dtype=bool), np.nan, values)
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            v = values[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.5,
                    color='white' if v > 0.55 else INK)
    labels = [s.replace(' (', '\n(') for s in mat.index]
    ax.set_xticks(range(n), labels, fontsize=7, rotation=30, ha='right')
    ax.set_yticks(range(n), labels, fontsize=7)
    ax.set_title(title, fontsize=8.5, color=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7, colors=MUTED)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_n_wrong(group: dict, path, split: str) -> None:
    plt = _plt()
    counts = group['samples_by_number_of_models_wrong']
    k = np.array([int(i) for i in counts])
    v = np.array(list(counts.values())) / group['n_samples'] * 100
    fig, ax = plt.subplots(figsize=(4.2, 2.8), dpi=200)
    bars = ax.bar(k, v, 0.7, color=BLUE)
    for bar, val in zip(bars, v):
        ax.annotate(f'{val:.1f}%', (bar.get_x() + bar.get_width() / 2, val), xytext=(0, 2),
                    textcoords='offset points', ha='center', va='bottom', fontsize=7, color=INK)
    ax.set_xticks(k)
    ax.set_xlabel(f'Number of models (of {len(group["models"])}) that misclassify the image', color=INK, fontsize=8)
    ax.set_ylabel(f'% of {split} images', color=INK, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_all_wrong_examples(all_wrong: pd.DataFrame, names, path, n_show=16, seed=0, split='validation') -> None:
    """Grid of images every model misclassified. Images come from A's loader. The test images are read
    only for split='test', i.e. after the one-time final evaluation (--include-test)."""
    if all_wrong.empty:
        return
    from .a_bridge import a_data
    plt = _plt()
    if split == 'test':
        images, _ = a_data.load_official_test(allow_test=True)
    else:
        images, _ = a_data.load_official_train()
    rng = np.random.default_rng(seed)
    pick = all_wrong.iloc[np.sort(rng.choice(len(all_wrong), size=min(n_show, len(all_wrong)), replace=False))]
    cols = 8
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.15, rows * 1.7), dpi=200, squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, (_, r) in zip(axes.flat, pick.iterrows()):
        ax.imshow(images[int(r.sample_id)], interpolation='nearest')
        guesses = [CLASS_NAMES[int(r[n])] for n in names]
        common = max(guesses, key=guesses.count)  # ties: the model listed first in the registry
        ax.set_title(f'{CLASS_NAMES[int(r.y_true)]}\n→ {common} ({guesses.count(common)}/{len(names)})',
                     fontsize=6, color=INK)
    fig.suptitle(f'{split.capitalize()} images misclassified by every model (true → most common prediction)',
                 fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- driver

def to_markdown(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join('---' for _ in cols) + '|']
    for _, r in frame.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c.endswith('_n') and not pd.isna(v):
                cells.append(str(int(v)))
            elif isinstance(v, float):
                cells.append('' if np.isnan(v) else (f'{v * 100:.2f}%' if ('accuracy' in c) else f'{v:.4f}'))
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def to_latex(table: pd.DataFrame) -> str:
    splits = [s for s in SPLITS if f'{s}_accuracy' in table]
    header = ['Model'] + [f'{s.capitalize()} {m}' for s in splits for m in ('acc. (\\%)', 'macro-F1')]
    lines = ['\\begin{tabular}{l' + 'r' * (len(header) - 1) + '}', '\\toprule',
             ' & '.join(header) + ' \\\\', '\\midrule']
    for _, r in table.iterrows():
        cells = [str(r.model).replace('&', '\\&').replace('%', '\\%')]
        for s in splits:
            acc, f1 = r.get(f'{s}_accuracy'), r.get(f'{s}_macro_f1')
            cells += ['--' if pd.isna(acc) else f'{acc * 100:.2f}', '--' if pd.isna(f1) else f'{f1:.3f}']
        lines.append(' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines) + '\n'


def run(registry_path, out_dir, *, include_test=False, strict=False, with_images=True, log=print) -> dict:
    registry_path = Path(registry_path)
    models = load_registry(registry_path)
    out = Path(out_dir)
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    splits = ['validation'] + (['test'] if include_test else [])
    merged_by_split, frames_by_split = {}, {}
    for split in splits:
        frames, merged = load_split_predictions(models, split, REPO_ROOT, strict=strict, log=log)
        frames_by_split[split], merged_by_split[split] = frames, merged

    if all(m is None for m in merged_by_split.values()):
        raise SystemExit('No prediction files found; nothing to aggregate.')
    table = summary_table(models, merged_by_split)
    table = table.dropna(axis=0, how='all', subset=[c for c in table if c.endswith('_accuracy')])
    table.to_csv(out / 'summary_table.csv', index=False)
    (out / 'summary_table.md').write_text(to_markdown(table))
    (out / 'summary_table.tex').write_text(to_latex(table))
    plot_accuracy_bars(table, out / 'figures' / 'accuracy_by_model.png')

    report = {'splits': {}, 'test_included': include_test}
    for split, merged in merged_by_split.items():
        if merged is None:
            continue
        names = list(frames_by_split[split])
        per_class_recall(merged, names).to_csv(out / f'{split}_per_class_recall.csv')
        if len(names) < 2:
            log(f'[{split}] only {len(names)} model(s) available; error overlap needs at least two.')
            report['splits'][split] = {'models': names}
            continue
        pairs, group, all_wrong = error_overlap(merged, names)
        pairs.to_csv(out / f'{split}_error_overlap_pairs.csv', index=False)
        pd.DataFrame(group['error_containment']).to_csv(out / f'{split}_error_containment.csv', index=False)
        all_wrong.to_csv(out / f'{split}_all_models_wrong.csv', index=False)
        write_json(out / f'{split}_error_overlap_summary.json', group)
        jac = matrix(pairs, names, 'jaccard_errors')
        jac.to_csv(out / f'{split}_error_jaccard_matrix.csv')
        matrix(pairs, names, 'p_b_wrong_given_a_wrong').to_csv(out / f'{split}_p_col_wrong_given_row_wrong.csv')
        plot_overlap_heatmap(jac, out / 'figures' / f'{split}_error_jaccard.png',
                             f'Error overlap ({split}): |both wrong| / |either wrong|')
        plot_overlap_heatmap(matrix(pairs, names, 'p_b_wrong_given_a_wrong'),
                             out / 'figures' / f'{split}_p_col_wrong_given_row_wrong.png',
                             f'P(column model wrong | row model wrong), {split}')
        plot_n_wrong(group, out / 'figures' / f'{split}_number_of_models_wrong.png', split)
        if with_images:
            plot_all_wrong_examples(all_wrong, names, out / 'figures' / f'{split}_all_models_wrong_examples.png',
                                    split=split)
        report['splits'][split] = group
    write_json(out / 'aggregation_report.json', report)
    return report
