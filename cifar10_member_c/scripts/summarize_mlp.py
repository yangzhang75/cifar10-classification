"""Collect finished MLP runs, freeze the selection and write Part C outputs and figures.

  python cifar10_member_c/scripts/summarize_mlp.py

Writes cifar10_member_c/outputs/: mlp_validation_search.csv, mlp_selected.json,
mlp_validation_predictions.csv (sample_id,y_true,y_pred), confusion matrix, per-class report,
selected run history and figures/. Commit outputs/ afterwards. Refuses after the final test.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_mlp.bridge import C_ROOT  # noqa: E402
from c_mlp.search import summarize  # noqa: E402

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=C_ROOT / 'configs' / 'mlp_search.json')
    p.add_argument('--runs-dir', default=C_ROOT / 'runs')
    p.add_argument('--out-dir', default=C_ROOT / 'outputs')
    args = p.parse_args()
    print(json.dumps(summarize(args.config, args.runs_dir, args.out_dir), indent=2))
