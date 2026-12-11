"""Team results for the report: summary table, accuracy bar chart, error-overlap analysis.

  python cifar10_member_d/scripts/aggregate_results.py                 # validation only
  python cifar10_member_d/scripts/aggregate_results.py --include-test  # after the one-time final test

Inputs: configs/team_models.json (edit paths as B/C deliver). Output: cifar10_member_d/outputs/team/.
Reads prediction CSVs. The official test images are read only with --include-test (after the one-time
final evaluation), and only to draw the example figure of test images that every model misclassifies.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from d_cnn.a_bridge import D_ROOT  # noqa: E402
from d_cnn.team_eval import run  # noqa: E402

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--registry', default=D_ROOT / 'configs' / 'team_models.json')
    p.add_argument('--out-dir', default=D_ROOT / 'outputs' / 'team')
    p.add_argument('--include-test', action='store_true',
                   help='Also use the final test prediction files (only after the team-wide final evaluation).')
    p.add_argument('--strict', action='store_true', help='Fail if any registered prediction file is missing.')
    p.add_argument('--no-images', action='store_true', help='Skip the example-image figure (needs the CIFAR archive).')
    args = p.parse_args()
    report = run(args.registry, args.out_dir, include_test=args.include_test, strict=args.strict,
                 with_images=not args.no_images)
    print(json.dumps(report, indent=2))
