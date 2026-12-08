"""One-time final test evaluation of the frozen CNN. Run only after the whole team freezes its settings.

  python cifar10_member_d/scripts/final_test_cnn.py --runs-dir <runs> --confirm-team-final-evaluation

Mirrors A's final_test_knn.py: refuses without the flag, refuses if outputs/final_test exists,
checks the checkpoint hash recorded in cnn_selected.json, records that evaluation started
before opening test_batch, and writes cnn_test_predictions.csv (sample_id = official test row 0-9999).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from d_cnn.a_bridge import D_ROOT, N_TEST  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--confirm-team-final-evaluation', action='store_true')
    p.add_argument('--runs-dir', default=D_ROOT / 'runs')
    p.add_argument('--outputs', default=D_ROOT / 'outputs')
    p.add_argument('--device')
    args = p.parse_args(argv)
    if not args.confirm_team_final_evaluation:
        p.error('The test set stays sealed until the whole team freezes its settings.')

    outputs = Path(args.outputs)
    target = outputs / 'final_test'
    if target.exists():
        raise SystemExit('Final-test folder already exists. The script refuses to repeat an evaluation.')
    selected = json.loads((outputs / 'cnn_selected.json').read_text())
    if selected.get('test_evaluated'):
        raise SystemExit('cnn_selected.json says the test set was already evaluated.')

    import numpy as np
    import torch
    from d_cnn.a_bridge import N_CLASSES, a_data, split_manifest
    from d_cnn.data import BatchTransform, nhwc_uint8_to_tensor
    from d_cnn.metrics import classification_metrics, confusion, sha256_file, write_json, write_predictions
    from d_cnn.model import resnet18_cifar
    from d_cnn.train import pick_device, predict

    checkpoint = Path(args.runs_dir) / selected['checkpoint_file']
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

    # Reserve the output folder before the sealed data are opened.
    target.mkdir(parents=True)
    write_json(target / 'evaluation_started.json',
               {'run_id': selected['run_id'], 'checkpoint_sha256': digest, 'configuration': selected['configuration']})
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
               'refit_on_validation': False}
    write_json(target / 'metrics.json', metrics)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == '__main__':
    main()
