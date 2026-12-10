"""One-time final test evaluation of the frozen MLP. Run only after the whole team freezes its settings.

  python cifar10_member_c/scripts/final_test_mlp.py --confirm-team-final-evaluation

Same protections as D's final_test_cnn.py:
  * refuses without the flag, or if outputs/final_test exists, or mlp_selected.json says test_evaluated;
  * refuses if the search was incomplete or a stage had no base when the MLP was selected;
  * checks the checkpoint SHA-256 frozen in mlp_selected.json and the training-split hash;
  * records that evaluation started before opening test_batch;
  * writes mlp_test_predictions.csv (sample_id = official test row 0-9999), confusion matrix and
    metrics.json to outputs/final_test and marks mlp_selected.json as test_evaluated = true.
Commit cifar10_member_c/outputs/ afterwards.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_mlp.bridge import C_ROOT, N_TEST  # noqa: E402
from c_mlp.search import FINAL_TEST_DIR, SELECTED_FILE, final_test_already_run  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--confirm-team-final-evaluation', action='store_true')
    p.add_argument('--runs-dir', default=C_ROOT / 'runs')
    p.add_argument('--outputs', default=C_ROOT / 'outputs')
    p.add_argument('--device')
    args = p.parse_args(argv)
    if not args.confirm_team_final_evaluation:
        p.error('The test set stays sealed until the whole team freezes its settings.')

    outputs, runs_dir = Path(args.outputs), Path(args.runs_dir)
    done = final_test_already_run(outputs, runs_dir)
    if done:
        raise SystemExit('The final test was already run (' + ', '.join(done) + '). It is never repeated.')
    selected_path = outputs / SELECTED_FILE
    selected = json.loads(selected_path.read_text())
    if selected['runs_completed'] < selected['runs_planned'] or selected.get('stages_without_base'):
        raise SystemExit('The MLP search was not complete when the model was selected; finish it and rerun '
                         'summarize_mlp.py first.')

    import numpy as np
    import torch
    from c_mlp.bridge import (N_CLASSES, BatchTransform, a_data, classification_metrics, confusion,
                              nhwc_uint8_to_tensor, sha256_file, split_manifest, write_json, write_predictions)
    from c_mlp.model import mlp
    from c_mlp.train import pick_device, predict

    checkpoint = runs_dir / selected['checkpoint_file']
    digest = sha256_file(checkpoint)
    if digest != selected['checkpoint_sha256']:
        raise ValueError(f'{checkpoint} does not match the frozen checkpoint hash in {SELECTED_FILE}.')
    manifest = split_manifest()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['training_indices_sha256'] != manifest['train_indices_sha256']:
        raise ValueError('Checkpoint was trained on a different split.')
    cfg = state['config']
    device = pick_device(args.device)
    model = mlp(cfg['hidden'], N_CLASSES, cfg['dropout'])
    model.load_state_dict(state['model'])
    model = model.to(device)
    transform = BatchTransform('none', mean=state['normalisation']['mean'], std=state['normalisation']['std'])

    target = outputs / FINAL_TEST_DIR
    started = {'run_id': selected['run_id'], 'checkpoint_sha256': digest, 'configuration': cfg,
               'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    target.mkdir(parents=True)
    write_json(target / 'evaluation_started.json', started)

    images, labels = a_data.load_official_test(allow_test=True)
    if images.shape != (N_TEST, 32, 32, 3):
        raise ValueError('Unexpected test data shape.')
    pred = predict(model, nhwc_uint8_to_tensor(images).to(device), transform).argmax(1).cpu().numpy()
    stats = classification_metrics(labels, pred, N_CLASSES)
    write_predictions(target / 'mlp_test_predictions.csv', np.arange(N_TEST), labels, pred)
    np.save(target / 'mlp_test_confusion.npy', confusion(labels, pred, N_CLASSES))
    metrics = {'accuracy': stats['accuracy'], 'macro_f1': stats['macro_f1'],
               'per_class_recall': stats['per_class_recall'], 'run_id': selected['run_id'],
               'checkpoint_sha256': digest, 'training_indices_sha256': manifest['train_indices_sha256'],
               'refit_on_validation': False, 'device': str(device)}
    write_json(target / 'metrics.json', metrics)
    selected['test_evaluated'] = True
    selected['test_evaluated_utc'] = started['started_utc']
    write_json(selected_path, selected)
    print(json.dumps(metrics, indent=2))
    print(f'Saved to {target}. Commit cifar10_member_c/outputs/ now.')
    return metrics


if __name__ == '__main__':
    main()
