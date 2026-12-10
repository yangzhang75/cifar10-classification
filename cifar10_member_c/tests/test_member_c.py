"""Member C tests. Run from cifar10_member_c/:  python -m unittest discover -s tests -v

Everything runs without the CIFAR-10 archive (synthetic images, real team split IDs).
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c_mlp import search, train  # noqa: E402
from c_mlp.bridge import C_ROOT, a_data, load_split_tensors, stored_split_indices  # noqa: E402
from c_mlp.model import count_parameters, mlp  # noqa: E402

SCRIPTS = C_ROOT / 'scripts'


def fake_load_split(n_train=256, n_val=128):
    """Stand-in for A's load_split: noisy copies of one random binary template per class."""
    tr, va = stored_split_indices()
    rng = np.random.default_rng(0)

    def load_split(split, *args, **kwargs):
        ids = (tr[:n_train] if split == 'train' else va[:n_val]).copy()
        y = (ids % 10).astype(np.int64)
        templates = np.random.default_rng(1).integers(0, 2, size=(10, 32, 32, 3)) * 120
        X = (rng.integers(0, 100, size=(len(ids), 32, 32, 3)) + templates[y]).astype(np.uint8)
        return X, y, ids
    return load_split


class ModelTests(unittest.TestCase):
    def test_shapes_and_parameter_count(self):
        net = mlp([1024, 512], 10, dropout=0.2)
        self.assertEqual(net(torch.zeros(4, 3, 32, 32)).shape, (4, 10))
        expected = 3072 * 1024 + 1024 + 1024 * 512 + 512 + 512 * 10 + 10
        self.assertEqual(count_parameters(net), expected)

    def test_dropout_layers_only_when_requested(self):
        self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in mlp([64], dropout=0.0)))
        self.assertEqual(sum(isinstance(m, torch.nn.Dropout) for m in mlp([64, 32], dropout=0.5)), 2)

    def test_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            mlp([])
        with self.assertRaises(ValueError):
            mlp([64], dropout=1.0)


class ConfigTests(unittest.TestCase):
    def test_run_id_is_deterministic_and_covers_every_hyperparameter(self):
        a = train.full_config({'hidden': [512]})
        self.assertEqual(train.run_id(a), train.run_id(train.full_config({'hidden': [512]})))
        for key, value in [('dropout', 0.5), ('weight_decay', 0.0), ('lr', 0.1), ('seed', 1), ('batch_size', 64)]:
            self.assertNotEqual(train.run_id(a), train.run_id(train.full_config({'hidden': [512], key: value})))
        self.assertIn('_DEBUG', train.run_id(a, limit_train=10))

    def test_unknown_key_or_augmentation_rejected(self):
        with self.assertRaises(KeyError):
            train.full_config({'width': 3})
        with self.assertRaises(ValueError):
            train.full_config({'augment': 'mixup'})

    def test_plan_skips_stages_without_base_and_deduplicates(self):
        plan = {'base': {'hidden': [64], 'epochs': 1},
                'stages': {'s1': {'grid': {'lr': [0.01, 0.05]}},
                           's2': {'base': {}, 'grid': {'dropout': [0.0, 0.5]}},
                           's3': {'base': {'lr': 0.05}, 'grid': {'dropout': [0.0, 0.5]}}}}
        entries = search.expand_plan(plan)
        self.assertEqual(len(entries), 3)  # 2 from s1, s3's dropout 0 duplicates s1's lr 0.05
        shared = [e for e in entries if len(e['stages']) == 2]
        self.assertEqual(shared[0]['stages'], ['s1', 's3'])
        self.assertEqual(search.pending_stages(plan), ['s2'])

    def test_committed_plan_expands(self):
        plan = search.load_plan(C_ROOT / 'configs' / 'mlp_search.json')
        entries = search.expand_plan(plan)
        self.assertGreaterEqual(len(entries), 12)
        self.assertEqual(len({e['run_id'] for e in entries}), len(entries))

    def test_selection_rule_and_tie_breaks(self):
        frame = pd.DataFrame({'plan_order': [0, 1, 2, 3],
                              'validation_accuracy': [0.5, 0.6, 0.6, 0.6],
                              'validation_macro_f1': [0.5, 0.58, 0.59, 0.59],
                              'run_id': list('abcd')})
        self.assertEqual(search.select_best(frame).run_id, 'c')


class TrainingTests(unittest.TestCase):
    def setUp(self):
        load_split_tensors.cache_clear()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        load_split_tensors.cache_clear()
        self.tmp.cleanup()

    def _train(self, device, **overrides):
        cfg = {'hidden': [64], 'epochs': 15, 'batch_size': 32, 'lr': 0.05, 'augment': 'flip', **overrides}
        with patch.object(a_data, 'load_split', fake_load_split()):
            return train.train_run(cfg, self.tmp.name, device=device, limit_train=256, limit_val=128,
                                   log=lambda *_: None)

    def test_end_to_end_cpu_learns_and_writes_team_format(self):
        m = self._train('cpu')
        self.assertTrue(m['debug_subset'])
        self.assertGreater(m['validation_accuracy'], 0.5)  # chance is 0.1
        run = Path(self.tmp.name) / m['run_id']
        preds = pd.read_csv(run / 'validation_predictions.csv')
        self.assertEqual(list(preds.columns), ['sample_id', 'y_true', 'y_pred'])
        self.assertTrue(np.array_equal(preds.sample_id, stored_split_indices()[1][:128]))
        self.assertEqual(len(pd.read_csv(run / 'history.csv')), 15)
        # A finished run is skipped, not retrained.
        self.assertEqual(self._train('cpu')['run_id'], m['run_id'])

    def test_cpu_runs_are_reproducible(self):
        a = self._train('cpu', seed=3)
        tmp2 = tempfile.TemporaryDirectory()
        self.addCleanup(tmp2.cleanup)
        self.tmp, first = tmp2, self.tmp
        b = self._train('cpu', seed=3)
        self.tmp = first
        self.assertEqual(a['validation_accuracy'], b['validation_accuracy'])
        self.assertAlmostEqual(a['final_train_loss'], b['final_train_loss'], places=6)

    @unittest.skipUnless(torch.backends.mps.is_available(), 'no Apple GPU')
    def test_mps_with_augmentation(self):
        m = self._train('mps', augment='crop_flip')
        self.assertGreater(m['validation_accuracy'], 0.3)

    def test_divergence_is_recorded_not_raised_and_never_selected(self):
        m = self._train('cpu', lr=1e4, weight_decay=0.0)
        self.assertTrue(m['diverged'])
        self.assertIsNone(m['validation_accuracy'])
        frame = pd.DataFrame({'plan_order': [0, 1], 'run_id': ['bad', 'ok'], 'diverged': [True, False],
                              'validation_accuracy': [np.nan, 0.2], 'validation_macro_f1': [np.nan, 0.1]})
        self.assertEqual(search.select_best(frame).run_id, 'ok')

    def test_debug_runs_are_never_selectable(self):
        m = self._train('cpu')
        entry = {'run_id': m['run_id'], 'stages': ['x']}
        self.assertTrue(search.collect_runs(self.tmp.name, [entry]).empty)


class FinalTestGuardTests(unittest.TestCase):
    def test_refuses_without_flag(self):
        r = subprocess.run([sys.executable, str(SCRIPTS / 'final_test_mlp.py')], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('sealed', r.stderr)

    def test_refuses_when_already_evaluated(self):
        with tempfile.TemporaryDirectory() as out:
            Path(out, search.SELECTED_FILE).write_text(json.dumps({'test_evaluated': True}))
            r = subprocess.run([sys.executable, str(SCRIPTS / 'final_test_mlp.py'),
                                '--confirm-team-final-evaluation', '--outputs', out],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('never repeated', r.stderr)

    def test_refuses_incomplete_search(self):
        with tempfile.TemporaryDirectory() as out:
            Path(out, search.SELECTED_FILE).write_text(json.dumps(
                {'test_evaluated': False, 'runs_completed': 3, 'runs_planned': 5, 'stages_without_base': []}))
            r = subprocess.run([sys.executable, str(SCRIPTS / 'final_test_mlp.py'),
                                '--confirm-team-final-evaluation', '--outputs', out, '--runs-dir', out],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('not complete', r.stderr)
            self.assertFalse(Path(out, search.FINAL_TEST_DIR).exists())


if __name__ == '__main__':
    unittest.main()
