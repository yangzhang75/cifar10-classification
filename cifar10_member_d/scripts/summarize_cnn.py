"""Collect finished runs, pick the CNN by validation accuracy (macro-F1 tie-break) and write Part D outputs.

Writes into cifar10_member_d/outputs/: cnn_validation_search.csv, cnn_selected.json,
cnn_validation_predictions.csv (team format), confusion/report, augmentation comparison
table and figures. Uses validation data only.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from d_cnn.a_bridge import D_ROOT  # noqa: E402
from d_cnn.search import summarize  # noqa: E402

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=D_ROOT / 'configs' / 'cnn_search.json')
    p.add_argument('--runs-dir', default=D_ROOT / 'runs')
    p.add_argument('--out-dir', default=D_ROOT / 'outputs')
    p.add_argument('--epochs', type=int, help='Same override that was passed to run_cnn_search.py, if any.')
    args = p.parse_args()
    if (Path(args.out_dir) / 'final_test').exists():
        raise SystemExit('Final test has already been run; the CNN selection is frozen and must not change.')
    selected = summarize(args.config, args.runs_dir, args.out_dir, epochs_override=args.epochs)
    print(json.dumps(selected, indent=2))
