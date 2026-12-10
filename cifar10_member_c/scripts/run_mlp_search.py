"""Run (or resume) Member C's MLP search on A's train/validation split. Never opens the test set.

Examples (from the repository root):
  python cifar10_member_c/scripts/run_mlp_search.py --list
  python cifar10_member_c/scripts/run_mlp_search.py                         # every stage that has a base
  python cifar10_member_c/scripts/run_mlp_search.py --stage architecture
  python cifar10_member_c/scripts/run_mlp_search.py --smoke                 # tiny pipeline check, not selectable
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_mlp.bridge import C_ROOT  # noqa: E402
from c_mlp.search import expand_plan, load_plan, pending_stages  # noqa: E402
from c_mlp.train import train_run  # noqa: E402

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=C_ROOT / 'configs' / 'mlp_search.json')
    p.add_argument('--runs-dir', default=C_ROOT / 'runs')
    p.add_argument('--stage', action='append', help='Only these stages (repeatable). Default: all.')
    p.add_argument('--device', help='cuda / mps / cpu (default: cuda, then mps, then cpu)')
    p.add_argument('--list', action='store_true', help='Print the plan and its status, then exit.')
    p.add_argument('--smoke', action='store_true',
                   help='One 2-epoch run on 512 train / 512 val images to test the pipeline (marked DEBUG).')
    args = p.parse_args()

    if args.smoke:
        train_run({'epochs': 2, 'augment': 'crop_flip', 'dropout': 0.2}, args.runs_dir, device=args.device,
                  limit_train=512, limit_val=512)
        sys.exit(0)

    plan = load_plan(args.config)
    entries = expand_plan(plan, args.stage)
    waiting = [s for s in pending_stages(plan) if not args.stage or s in args.stage]
    runs_dir = Path(args.runs_dir)
    if args.list:
        for i, e in enumerate(entries):
            done = (runs_dir / e['run_id'] / 'metrics.json').exists()
            print(f"{i:2d} [{'done' if done else 'todo'}] {e['run_id']:60s} {'+'.join(e['stages'])}")
        for s in waiting:
            print(f'   [wait] stage {s!r}: its base is empty; fill it in configs/mlp_search.json first')
        sys.exit(0)
    for i, e in enumerate(entries):
        if (runs_dir / e['run_id'] / 'metrics.json').exists():
            print(f"[{i + 1}/{len(entries)}] {e['run_id']} already finished")
            continue
        print(f"[{i + 1}/{len(entries)}] stages: {'+'.join(e['stages'])}", flush=True)
        train_run(e['config'], runs_dir, device=args.device, log=lambda s: print(s, flush=True))
    for s in waiting:
        print(f'Stage {s!r} was skipped: its base is empty in configs/mlp_search.json.')
    print('Done. Official test_batch has NOT been opened.')
