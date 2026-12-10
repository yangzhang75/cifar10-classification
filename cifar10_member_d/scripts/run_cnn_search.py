"""Run (or resume) Member D's CNN search on A's train/validation split. Never opens the test set.

Examples (from the repository root):
  python cifar10_member_d/scripts/run_cnn_search.py --list
  python cifar10_member_d/scripts/run_cnn_search.py --runs-dir /content/drive/MyDrive/cs178/runs
  python cifar10_member_d/scripts/run_cnn_search.py --stage aug_ablation --runs-dir ...
  python cifar10_member_d/scripts/run_cnn_search.py --smoke   # tiny CPU/GPU check, results not selectable
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from d_cnn.a_bridge import D_ROOT  # noqa: E402
from d_cnn.search import expand_plan, load_plan  # noqa: E402
from d_cnn.train import train_run  # noqa: E402

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=D_ROOT / 'configs' / 'cnn_search.json')
    p.add_argument('--runs-dir', default=D_ROOT / 'runs')
    p.add_argument('--stage', action='append', help='Only these stages (repeatable). Default: all.')
    p.add_argument('--max-runs', type=int, help='Stop after training this many new runs (useful for Colab time limits).')
    p.add_argument('--epochs', type=int, help='Override epochs for every run (changes run IDs).')
    p.add_argument('--device', help='cuda / cpu (default: cuda if available)')
    p.add_argument('--list', action='store_true', help='Print the plan and its status, then exit.')
    p.add_argument('--smoke', action='store_true',
                   help='One 1-epoch run on 512 train / 512 val images to test the pipeline (marked DEBUG).')
    args = p.parse_args()

    if args.smoke:
        train_run({'epochs': 1, 'augment': 'crop_flip_cutout'}, args.runs_dir, device=args.device,
                  limit_train=512, limit_val=512)
        sys.exit(0)

    entries = expand_plan(load_plan(args.config), args.stage, args.epochs)
    runs_dir = Path(args.runs_dir)
    if not args.list and args.device is None:
        import torch
        if not torch.cuda.is_available():
            sys.exit('No GPU found. In Colab: Runtime > Change runtime type > T4 GPU, then rerun this cell.\n'
                     'To train on CPU anyway (very slow, about 7 min per epoch), pass --device cpu.')
    if args.list:
        for i, e in enumerate(entries):
            done = (runs_dir / e['run_id'] / 'metrics.json').exists()
            print(f"{i:2d} [{'done' if done else 'todo'}] {e['run_id']:55s} {'+'.join(e['stages'])}")
        sys.exit(0)
    trained = 0
    for i, e in enumerate(entries):
        if (runs_dir / e['run_id'] / 'metrics.json').exists():
            print(f"[{i + 1}/{len(entries)}] {e['run_id']} already finished")
            continue
        if args.max_runs is not None and trained >= args.max_runs:
            print(f'Reached --max-runs {args.max_runs}; rerun the same command to continue.')
            break
        print(f"[{i + 1}/{len(entries)}] stages: {'+'.join(e['stages'])}", flush=True)
        train_run(e['config'], runs_dir, device=args.device, log=lambda s: print(s, flush=True))
        trained += 1
    print('Done. Official test_batch has NOT been opened.')
