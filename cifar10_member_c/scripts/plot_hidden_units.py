"""Show what the selected MLP's first hidden layer learned: each unit's 3,072 input weights as a 32x32 RGB image.

  python cifar10_member_c/scripts/plot_hidden_units.py

Reads the frozen checkpoint named in outputs/mlp_selected.json (from runs/) and writes
outputs/figures/mlp_hidden_units.png. Uses no image data, so the test set is not touched.
Units are shown in order of the norm of their weight vector (largest first); each one is scaled
on its own from its minimum (black) to its maximum (white) weight.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_mlp.bridge import C_ROOT, sha256_file  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs-dir', default=C_ROOT / 'runs')
    p.add_argument('--outputs', default=C_ROOT / 'outputs')
    p.add_argument('--rows', type=int, default=4)
    p.add_argument('--cols', type=int, default=12)
    args = p.parse_args()

    selected = json.loads((Path(args.outputs) / 'mlp_selected.json').read_text())
    checkpoint = Path(args.runs_dir) / selected['checkpoint_file']
    if sha256_file(checkpoint) != selected['checkpoint_sha256']:
        raise SystemExit(f'{checkpoint} is not the frozen checkpoint named in mlp_selected.json.')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
    w = state['1.weight'].numpy()  # first Linear layer (index 0 is Flatten): (hidden, 3072), input order C,H,W
    units = w.reshape(len(w), 3, 32, 32).transpose(0, 2, 3, 1)
    order = np.argsort(-np.linalg.norm(w, axis=1))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = args.rows * args.cols
    fig, axes = plt.subplots(args.rows, args.cols, figsize=(args.cols * 0.75, args.rows * 0.75 + 0.35), dpi=200)
    for ax, idx in zip(axes.flat, order[:n]):
        img = units[idx]
        img = (img - img.min()) / (img.max() - img.min() + 1e-12)
        ax.imshow(img, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    hidden = '-'.join(str(h) for h in selected['configuration']['hidden'])
    fig.suptitle(f'Input weights of the {n} first-layer units with the largest weight norm '
                 f'(MLP {hidden}, {len(w)} units in layer 1)', fontsize=8, color='#191919')
    fig.tight_layout(pad=0.3)
    out = Path(args.outputs) / 'figures' / 'mlp_hidden_units.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(out)


if __name__ == '__main__':
    main()
