"""One-time final test evaluation of the frozen CNN. Run only after the whole team freezes its settings.

  python cifar10_member_d/scripts/final_test_cnn.py --runs-dir <runs> --confirm-team-final-evaluation

Mirrors A's final_test_knn.py and adds protections for Colab, whose /content clone is thrown away:
  * refuses without the flag;
  * refuses if a previous evaluation is recorded in outputs/final_test, in <runs-dir>/final_test
    (Google Drive), or as test_evaluated = true in outputs/cnn_selected.json;
  * refuses if the search is incomplete (override: --allow-incomplete-search);
  * checks the checkpoint SHA-256 frozen in cnn_selected.json and the training-split hash;
  * records that evaluation started in both places before opening test_batch;
  * writes cnn_test_predictions.csv (sample_id = official test row 0-9999), confusion matrix and
    metrics to outputs/final_test, copies them to <runs-dir>/final_test, and marks
    cnn_selected.json as test_evaluated = true.
Commit cifar10_member_d/outputs/ afterwards.
"""
import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from d_cnn.a_bridge import D_ROOT, N_TEST  # noqa: E402
from d_cnn.search import FINAL_TEST_DIR, final_test_already_run  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--confirm-team-final-evaluation', action='store_true')
    p.add_argument('--runs-dir', default=D_ROOT / 'runs')
    p.add_argument('--outputs', default=D_ROOT / 'outputs')
    p.add_argument('--device')
    p.add_argument('--allow-incomplete-search', action='store_true',
                   help='Evaluate even if not every planned run finished (the report must then say so).')
    args = p.parse_args(argv)
    if not args.confirm_team_final_evaluation:
        p.error('The test set stays sealed until the whole team freezes its settings.')

    outputs, runs_dir = Path(args.outputs), Path(args.runs_dir)
    done = final_test_already_run(outputs, runs_dir)
    if done:
        raise SystemExit('The final test was already run (' + ', '.join(done) + '). It is never repeated.')
    selected_path = outputs / 'cnn_selected.json'
    selected = json.loads(selected_path.read_text())
    completed, planned = selected.get('runs_completed'), selected.get('runs_planned')
    if completed is not None and planned is not None and completed < planned and not args.allow_incomplete_search:
        raise SystemExit(f'Only {completed} of {planned} planned runs were finished when the CNN was selected. '
                         'Finish the search and rerun summarize_cnn.py, or pass --allow-incomplete-search.')

    import numpy as np
    import torch
    from d_cnn.a_bridge import N_CLASSES, a_data, split_manifest
    from d_cnn.data import BatchTransform, nhwc_uint8_to_tensor
    from d_cnn.metrics import classification_metrics, confusion, sha256_file, write_json, write_predictions
    from d_cnn.model import resnet18_cifar
    from d_cnn.train import pick_device, predict

    checkpoint = runs_dir / selected['checkpoint_file']
    digest = sha256_file(checkpoint)
    if digest != selected['checkpoint_sha256']:
        raise ValueError(f'{checkpoint} does not match the frozen checkpoint hash in cnn_selected.json.')
    manifest = split_manifest()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['training_indices_sha256'] != manifest['train_indices_sha256']:
        raise ValueError('Checkpoint was trained on a different split.')
    device = pick_device(args.device)
    model = resnet18_cifar(N_CLASSES)
    model.load_state_dict(state['model'])
    model = model.to(device).to(memory_format=torch.channels_last)
    transform = BatchTransform('none', mean=state['normalisation']['mean'], std=state['normalisation']['std'])

    # Reserve both output folders (repo and Drive) before the sealed data are opened.
    target, backup = outputs / FINAL_TEST_DIR, runs_dir / FINAL_TEST_DIR
    started = {'run_id': selected['run_id'], 'checkpoint_sha256': digest,
               'configuration': selected['configuration'],
               'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    for folder in (target, backup):
        folder.mkdir(parents=True)
        write_json(folder / 'evaluation_started.json', started)

    images, labels = a_data.load_official_test(allow_test=True)
    if images.shape != (N_TEST, 32, 32, 3):
        raise ValueError('Unexpected test data shape.')
    logits = predict(model, nhwc_uint8_to_tensor(images).to(device), transform, use_amp=device.type == 'cuda')
    pred = logits.argmax(1).cpu().numpy()
    stats = classification_metrics(labels, pred, N_CLASSES)
    write_predictions(target / 'cnn_test_predictions.csv', np.arange(N_TEST), labels, pred)
    np.save(target / 'cnn_test_confusion.npy', confusion(labels, pred, N_CLASSES))
    metrics = {'accuracy': stats['accuracy'], 'macro_f1': stats['macro_f1'],
               'per_class_recall': stats['per_class_recall'], 'run_id': selected['run_id'],
               'checkpoint_sha256': digest, 'training_indices_sha256': manifest['train_indices_sha256'],
               'refit_on_validation': False, 'device': str(device)}
    write_json(target / 'metrics.json', metrics)

    selected['test_evaluated'] = True
    selected['test_evaluated_utc'] = started['started_utc']
    write_json(selected_path, selected)
    for name in ('cnn_test_predictions.csv', 'cnn_test_confusion.npy', 'metrics.json'):
        shutil.copyfile(target / name, backup / name)
    shutil.copyfile(selected_path, backup / 'cnn_selected.json')
    print(json.dumps(metrics, indent=2))
    print(f'Saved to {target} and backed up to {backup}. Commit cifar10_member_d/outputs/ now.')
    return metrics


if __name__ == '__main__':
    main()
