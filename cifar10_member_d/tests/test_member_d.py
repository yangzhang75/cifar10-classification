"""Member D tests. Run from cifar10_member_d/:  python -m unittest discover -s tests -v

Everything except the RealData class runs without the CIFAR-10 archive (synthetic images,
real split indices). RealData tests are skipped if A's data/raw archive is absent.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from d_cnn import data as ddata  # noqa: E402
from d_cnn import search, team_eval, train  # noqa: E402
from d_cnn.a_bridge import A_ROOT, D_ROOT, a_data, stored_split_indices, training_rgb_stats  # noqa: E402
from d_cnn.model import count_parameters, resnet18_cifar  # noqa: E402

ARCHIVE = A_ROOT / 'data' / 'raw' / 'cifar-10-python.tar.gz'
SCRIPTS = D_ROOT / 'scripts'


def fake_load_split(n_train=96, n_val=64):
    """Stand-in for A's load_split with tiny synthetic images; IDs are real team IDs."""
    tr, va = stored_split_indices()
    rng = np.random.default_rng(0)

    def load_split(split, *args, **kwargs):
        ids = (tr[:n_train] if split == 'train' else va[:n_val]).copy()
        y = (ids % 10).astype(np.int64)
        X = rng.integers(0, 256, size=(len(ids), 32, 32, 3), dtype=np.uint8)
        return X, y, ids
    return load_split


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32) / 6144

    def test_crop_at_pad_offset_is_identity(self):
        padded = torch.nn.functional.pad(self.x, (4, 4, 4, 4))
        off = torch.full((2,), 4)
        torch.testing.assert_close(ddata.crop_at(padded, off, off, 32, 32), self.x)

    def test_crop_at_zero_offset_shifts_and_pads_with_zero(self):
        padded = torch.nn.functional.pad(self.x, (4, 4, 4, 4))
        zero = torch.zeros(2, dtype=torch.long)
        out = ddata.crop_at(padded, zero, zero, 32, 32)
        self.assertTrue(torch.all(out[:, :, :4, :] == 0) and torch.all(out[:, :, :, :4] == 0))
        torch.testing.assert_close(out[:, :, 4:, 4:], self.x[:, :, :28, :28])

    def test_flip_is_exact_mirror_or_identity(self):
        x = torch.rand(64, 3, 32, 32)
        out = ddata.random_flip(x, torch.Generator().manual_seed(0))
        flipped = torch.tensor([torch.equal(o, xi.flip(2)) for o, xi in zip(out, x)])
        same = torch.tensor([torch.equal(o, xi) for o, xi in zip(out, x)])
        self.assertTrue(torch.all(flipped | same))
        self.assertTrue(5 < int(flipped.sum()) < 59)

    def test_cutout_area(self):
        x = torch.ones(200, 3, 32, 32)
        out = ddata.cutout(x, 16, torch.Generator().manual_seed(0))
        zeros = (out[:, 0] == 0).sum(dim=(1, 2))
        self.assertTrue(torch.all(zeros <= 256) and torch.all(zeros >= 64))
        self.assertTrue(torch.all((out == 0).all(1) == (out[:, 0] == 0)))  # same mask on all channels
        self.assertEqual(int(zeros.max()), 256)

    def test_eval_never_augments(self):
        x = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
        ref = ddata.BatchTransform('none')(x, train=False)
        for aug in ddata.AUGMENTATIONS:
            torch.testing.assert_close(ddata.BatchTransform(aug)(x, train=False), ref)

    def test_normalisation_uses_A_training_stats(self):
        mean, std = training_rgb_stats()
        x = torch.full((1, 3, 32, 32), 128, dtype=torch.uint8)
        out = ddata.BatchTransform('none')(x, train=False)
        expected = (128 / 255 - torch.tensor(mean)) / torch.tensor(std)
        torch.testing.assert_close(out[0, :, 0, 0], expected.float())

    def test_training_augmentation_reproducible_and_requires_generator(self):
        x = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
        t = ddata.BatchTransform('crop_flip_cutout')
        a = t(x, train=True, generator=torch.Generator().manual_seed(5))
        b = t(x, train=True, generator=torch.Generator().manual_seed(5))
        torch.testing.assert_close(a, b)
        with self.assertRaises(ValueError):
            t(x, train=True)
        with self.assertRaises(ValueError):
            ddata.BatchTransform('rotate')


class ModelAndPlanTests(unittest.TestCase):
    def test_resnet18_cifar_shape_and_size(self):
        model = resnet18_cifar(10).eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.zeros(2, 3, 32, 32)).shape), (2, 10))
        self.assertEqual(model.conv1.kernel_size, (3, 3))
        self.assertIsInstance(model.maxpool, torch.nn.Identity)
        self.assertTrue(11_000_000 < count_parameters(model) < 11_300_000)

    def test_run_id_is_deterministic_and_sensitive(self):
        cfg = train.full_config({})
        self.assertEqual(train.run_id(cfg), train.run_id(dict(cfg)))
        self.assertNotEqual(train.run_id(cfg), train.run_id(train.full_config({'seed': 1})))
        self.assertIn('_DEBUG_', train.run_id(cfg, limit_train=10))
        with self.assertRaises(KeyError):
            train.full_config({'learning_rate': 0.1})

    def test_plan_expansion_deduplicates(self):
        plan = search.load_plan(D_ROOT / 'configs' / 'cnn_search.json')
        entries = search.expand_plan(plan)
        self.assertEqual(len(entries), 5 + 12 - 2)
        self.assertEqual(len({e['run_id'] for e in entries}), len(entries))
        shared = [e for e in entries if len(e['stages']) == 2]
        self.assertEqual(sorted(e['config']['augment'] for e in shared), ['crop_flip', 'none'])

    def test_lr_schedule(self):
        f = train.lr_lambda(10, 110)
        self.assertAlmostEqual(f(0), 0.1)
        self.assertAlmostEqual(f(9), 1.0)
        self.assertAlmostEqual(f(10), 1.0)
        self.assertAlmostEqual(f(60), 0.5)
        self.assertAlmostEqual(f(110), 0.0)


class TrainingPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        ddata.load_split_tensors.cache_clear()

    def tearDown(self):
        shutil.rmtree(self.tmp)
        ddata.load_split_tensors.cache_clear()

    def test_smoke_train_outputs_resume_and_debug_exclusion(self):
        with patch.object(a_data, 'load_split', fake_load_split()), \
                patch.object(a_data, 'load_official_test', side_effect=AssertionError('test opened')):
            m = train.train_run({'epochs': 2, 'batch_size': 32, 'augment': 'crop_flip_cutout'}, self.tmp,
                                device='cpu', limit_train=96, limit_val=64, log=lambda s: None)
            run_dir = self.tmp / m['run_id']
            for name in ['metrics.json', 'config.json', 'history.csv', 'validation_predictions.csv',
                         'validation_probabilities.npy', 'validation_confusion.npy', train.FINAL_WEIGHTS]:
                self.assertTrue((run_dir / name).exists(), name)
            self.assertFalse((run_dir / 'checkpoint_last.pt').exists())
            self.assertTrue(m['debug_subset'] and not m['test_evaluated'])
            preds = pd.read_csv(run_dir / 'validation_predictions.csv')
            self.assertEqual(list(preds.columns), ['sample_id', 'y_true', 'y_pred'])
            np.testing.assert_array_equal(preds.sample_id, stored_split_indices()[1][:64])
            self.assertEqual(len(pd.read_csv(run_dir / 'history.csv')), 2)
            # second call is skipped, not retrained
            with patch.object(train, 'resnet18_cifar', side_effect=AssertionError('retrained')):
                again = train.train_run({'epochs': 2, 'batch_size': 32, 'augment': 'crop_flip_cutout'}, self.tmp,
                                        device='cpu', limit_train=96, limit_val=64, log=lambda s: None)
            self.assertEqual(again['run_id'], m['run_id'])
        self.assertTrue(search.collect_runs(self.tmp, [{'run_id': m['run_id'], 'stages': ['x']}]).empty)

    def test_resume_from_epoch_checkpoint_matches_uninterrupted(self):
        cfg = {'epochs': 2, 'batch_size': 32, 'augment': 'crop_flip'}
        kw = dict(device='cpu', limit_train=96, limit_val=64, log=lambda s: None)
        with patch.object(a_data, 'load_split', fake_load_split()):
            full = train.train_run(cfg, self.tmp / 'a', **kw)
            # simulate a Colab disconnect while saving epoch 2 (epoch-1 checkpoint already on disk), then resume
            interrupted = self.tmp / 'b'
            original_save = torch.save
            calls = {'n': 0}

            def crash_after_first_checkpoint(obj, path, *a, **k):
                if str(path).endswith('checkpoint_last.pt.tmp'):
                    calls['n'] += 1
                    if calls['n'] == 2:
                        raise KeyboardInterrupt
                original_save(obj, path, *a, **k)
            with patch.object(train.torch, 'save', crash_after_first_checkpoint):
                with self.assertRaises(KeyboardInterrupt):
                    train.train_run(cfg, interrupted, **kw)
            self.assertTrue((interrupted / full['run_id'] / 'checkpoint_last.pt').exists())
            resumed = train.train_run(cfg, interrupted, **kw)
        self.assertAlmostEqual(resumed['validation_accuracy'], full['validation_accuracy'])
        a = pd.read_csv(self.tmp / 'a' / full['run_id'] / 'history.csv')
        b = pd.read_csv(interrupted / full['run_id'] / 'history.csv')
        np.testing.assert_allclose(a.train_loss, b.train_loss, rtol=1e-5)


def fake_run(runs_dir, cfg, acc, f1, gap=0.05):
    """Write a finished full-split run with given metrics (for selection tests)."""
    cfg = train.full_config(cfg)
    rid = train.run_id(cfg)
    d = Path(runs_dir) / rid
    d.mkdir(parents=True)
    _, va = stored_split_indices()
    y = (va % 10).astype(int)
    pd.DataFrame({'sample_id': va, 'y_true': y, 'y_pred': y}).to_csv(d / 'validation_predictions.csv', index=False)
    np.save(d / 'validation_confusion.npy', np.eye(10, dtype=int))
    pd.DataFrame({'epoch': [1, 2], 'train_loss': [2, 1], 'val_loss': [2, 1.5], 'val_acc': [.3, acc]}).to_csv(
        d / 'history.csv', index=False)
    (d / train.FINAL_WEIGHTS).write_bytes(rid.encode())
    m = {'run_id': rid, 'config': cfg, 'debug_subset': False, 'n_train': 40000, 'n_val': 10000,
         'validation_accuracy': acc, 'validation_macro_f1': f1, 'train_accuracy_clean': acc + gap,
         'generalization_gap': gap, 'final_val_loss': 1.0, 'train_seconds': 60.0, 'device': 'fake',
         'training_indices_sha256': a_data.index_sha256(stored_split_indices()[0]),
         'validation_indices_sha256': a_data.index_sha256(va)}
    (d / 'metrics.json').write_text(json.dumps(m))
    return rid


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.plan = {'base': {'augment': 'crop_flip', 'epochs': 2}, 'selection': 'test',
                     'stages': {'aug': {'grid': {'augment': ['none', 'crop_flip']}},
                                'hp': {'grid': {'augment': ['none', 'crop_flip'], 'lr': [0.05, 0.1]}}}}
        self.plan_path = self.tmp / 'plan.json'
        self.plan_path.write_text(json.dumps(self.plan))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_selection_tiebreak_and_outputs(self):
        runs = self.tmp / 'runs'
        fake_run(runs, {'augment': 'none', 'epochs': 2}, 0.80, 0.79, gap=0.2)
        fake_run(runs, {'augment': 'none', 'epochs': 2, 'lr': 0.05}, 0.82, 0.81, gap=0.18)
        a = fake_run(runs, {'augment': 'crop_flip', 'epochs': 2}, 0.90, 0.895)
        b = fake_run(runs, {'augment': 'crop_flip', 'epochs': 2, 'lr': 0.05}, 0.90, 0.899)
        out = self.tmp / 'out'
        selected = search.summarize(self.plan_path, runs, out)
        self.assertEqual(selected['run_id'], b)  # same accuracy, higher macro-F1 wins
        self.assertNotEqual(a, b)
        self.assertFalse(selected['test_evaluated'])
        comp = pd.read_csv(out / 'cnn_augmentation_comparison.csv').set_index('augment')
        self.assertAlmostEqual(comp.loc['none', 'controlled_val_acc'], 0.80)
        self.assertAlmostEqual(comp.loc['none', 'tuned_val_acc'], 0.82)
        self.assertAlmostEqual(comp.loc['crop_flip', 'controlled_val_acc'], 0.90)
        for f in ['cnn_validation_search.csv', 'cnn_validation_predictions.csv', 'cnn_selected.json',
                  'cnn_validation_classification_report.csv', 'figures/cnn_augmentation_comparison.png',
                  'figures/cnn_augmentation_curves.png']:
            self.assertTrue((out / f).exists(), f)

    def test_run_on_other_split_rejected(self):
        runs = self.tmp / 'runs'
        rid = fake_run(runs, {'augment': 'none', 'epochs': 2}, 0.8, 0.8)
        m = json.loads((runs / rid / 'metrics.json').read_text())
        m['validation_indices_sha256'] = '0' * 64
        (runs / rid / 'metrics.json').write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            search.summarize(self.plan_path, runs, self.tmp / 'out')


class FinalTestGuardTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(SCRIPTS))
        import final_test_cnn
        self.mod = final_test_cnn
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_requires_flag(self):
        with patch.object(a_data, 'load_official_test') as loader, patch('sys.stderr'):
            with self.assertRaises(SystemExit):
                self.mod.main(['--outputs', str(self.tmp)])
            loader.assert_not_called()

    def test_refuses_repeat(self):
        (self.tmp / 'final_test').mkdir()
        with patch.object(a_data, 'load_official_test') as loader:
            with self.assertRaises(SystemExit):
                self.mod.main(['--confirm-team-final-evaluation', '--outputs', str(self.tmp)])
            loader.assert_not_called()

    def test_checkpoint_hash_checked_before_test_opened(self):
        runs = self.tmp / 'runs'
        (runs / 'r').mkdir(parents=True)
        (runs / 'r' / 'model_final.pt').write_bytes(b'tampered')
        (self.tmp / 'cnn_selected.json').write_text(json.dumps(
            {'run_id': 'r', 'checkpoint_file': 'r/model_final.pt', 'checkpoint_sha256': '0' * 64,
             'test_evaluated': False, 'configuration': {}}))
        with patch.object(a_data, 'load_official_test') as loader:
            with self.assertRaises(ValueError):
                self.mod.main(['--confirm-team-final-evaluation', '--outputs', str(self.tmp),
                               '--runs-dir', str(runs)])
            loader.assert_not_called()
        self.assertFalse((self.tmp / 'final_test').exists())

    def test_end_to_end_with_synthetic_test_set(self):
        model = resnet18_cifar(10)
        runs = self.tmp / 'runs'
        (runs / 'r').mkdir(parents=True)
        mean, std = training_rgb_stats()
        ckpt = runs / 'r' / 'model_final.pt'
        torch.save({'model': model.state_dict(), 'normalisation': {'mean': mean, 'std': std},
                    'training_indices_sha256': a_data.index_sha256(stored_split_indices()[0])}, ckpt)
        from d_cnn.metrics import sha256_file
        (self.tmp / 'cnn_selected.json').write_text(json.dumps(
            {'run_id': 'r', 'checkpoint_file': 'r/model_final.pt', 'checkpoint_sha256': sha256_file(ckpt),
             'test_evaluated': False, 'configuration': {}}))
        rng = np.random.default_rng(0)
        fake_test = (rng.integers(0, 256, (10000, 32, 32, 3), dtype=np.uint8),
                     rng.permutation(np.repeat(np.arange(10), 1000)))  # official test: 1,000 per class
        args = ['--confirm-team-final-evaluation', '--outputs', str(self.tmp), '--runs-dir', str(runs),
                '--device', 'cpu']
        with patch.object(a_data, 'load_official_test', return_value=fake_test) as loader, \
                patch('builtins.print'):
            m = self.mod.main(args)
            loader.assert_called_once_with(allow_test=True)
        preds = pd.read_csv(self.tmp / 'final_test' / 'cnn_test_predictions.csv')
        np.testing.assert_array_equal(preds.sample_id, np.arange(10000))
        self.assertAlmostEqual(m['accuracy'], float((preds.y_true == preds.y_pred).mean()))
        team_eval.read_predictions(self.tmp / 'final_test' / 'cnn_test_predictions.csv', 'test')
        # selection is marked as evaluated and everything is backed up next to the runs (Google Drive)
        self.assertTrue(json.loads((self.tmp / 'cnn_selected.json').read_text())['test_evaluated'])
        for name in ['cnn_test_predictions.csv', 'metrics.json', 'cnn_selected.json', 'evaluation_started.json']:
            self.assertTrue((runs / 'final_test' / name).exists(), name)
        # Colab reset: the repo copy is gone, but the Drive marker still blocks a second evaluation
        shutil.rmtree(self.tmp / 'final_test')
        (self.tmp / 'cnn_selected.json').write_text(json.dumps(
            {'run_id': 'r', 'checkpoint_file': 'r/model_final.pt', 'checkpoint_sha256': sha256_file(ckpt),
             'test_evaluated': False, 'configuration': {}}))
        with patch.object(a_data, 'load_official_test') as loader:
            with self.assertRaises(SystemExit):
                self.mod.main(args)
            loader.assert_not_called()
        with self.assertRaises(SystemExit):  # and the selection can no longer be changed
            search.summarize(D_ROOT / 'configs' / 'cnn_search.json', runs, self.tmp)

    def test_refuses_incomplete_search(self):
        (self.tmp / 'cnn_selected.json').write_text(json.dumps(
            {'run_id': 'r', 'checkpoint_file': 'r/model_final.pt', 'checkpoint_sha256': '0' * 64,
             'test_evaluated': False, 'configuration': {}, 'runs_completed': 3, 'runs_planned': 15}))
        with patch.object(a_data, 'load_official_test') as loader:
            with self.assertRaises(SystemExit):
                self.mod.main(['--confirm-team-final-evaluation', '--outputs', str(self.tmp),
                               '--runs-dir', str(self.tmp / 'runs')])
            loader.assert_not_called()

    def test_refuses_when_selection_marked_evaluated(self):
        (self.tmp / 'cnn_selected.json').write_text(json.dumps({'test_evaluated': True}))
        with patch.object(a_data, 'load_official_test') as loader:
            with self.assertRaises(SystemExit):
                self.mod.main(['--confirm-team-final-evaluation', '--outputs', str(self.tmp),
                               '--runs-dir', str(self.tmp / 'runs')])
            loader.assert_not_called()


class TeamEvalTests(unittest.TestCase):
    def setUp(self):
        label_check = patch.object(team_eval, 'check_labels')  # synthetic labels below are random
        label_check.start()
        self.addCleanup(label_check.stop)
        self.tmp = Path(tempfile.mkdtemp())
        self.va = stored_split_indices()[1]
        rng = np.random.default_rng(1)
        self.y = rng.integers(0, 10, len(self.va))
        self.wrong_a = rng.random(len(self.va)) < 0.3
        self.wrong_b = self.wrong_a.copy()
        flip = rng.random(len(self.va)) < 0.2
        self.wrong_b[flip] = ~self.wrong_b[flip]
        self.files = {}
        for name, wrong in (('A', self.wrong_a), ('B', self.wrong_b)):
            pred = np.where(wrong, (self.y + 1) % 10, self.y)
            frame = pd.DataFrame({'sample_id': self.va, 'y_true': self.y, 'y_pred': pred})
            frame = frame.sample(frac=1, random_state=len(name))  # rows in a different order per file
            path = self.tmp / f'{name}.csv'
            frame.to_csv(path, index=False)
            self.files[name] = path

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def registry(self, extra=()):
        models = [{'name': n, 'member': n, 'validation': str(p)} for n, p in self.files.items()]
        models += list(extra)
        path = self.tmp / 'registry.json'
        path.write_text(json.dumps({'models': models}))
        return path

    def test_overlap_statistics_match_direct_computation(self):
        report = team_eval.run(self.registry([{'name': 'C (missing)', 'validation': ''}]), self.tmp / 'out',
                               with_images=False, log=lambda s: None)
        pairs = pd.read_csv(self.tmp / 'out' / 'validation_error_overlap_pairs.csv')
        ab = pairs[(pairs.model_a == 'A') & (pairs.model_b == 'B')].iloc[0]
        both = int((self.wrong_a & self.wrong_b).sum())
        self.assertEqual(ab.both_wrong, both)
        self.assertAlmostEqual(ab.jaccard_errors, both / (self.wrong_a | self.wrong_b).sum())
        self.assertAlmostEqual(ab.p_b_wrong_given_a_wrong, both / self.wrong_a.sum())
        self.assertAlmostEqual(ab.both_wrong_same_prediction_frac, 1.0)
        group = report['splits']['validation']
        self.assertEqual(group['all_models_wrong'], both)
        (contain,) = group['error_containment']
        better = 'A' if self.wrong_a.sum() <= self.wrong_b.sum() else 'B'
        self.assertEqual(contain['more_accurate'], better)
        self.assertAlmostEqual(contain['share_of_errors_contained'],
                               both / min(self.wrong_a.sum(), self.wrong_b.sum()))
        self.assertTrue((self.tmp / 'out' / 'validation_error_containment.csv').exists())
        self.assertAlmostEqual(group['oracle_accuracy_any_model_right'], 1 - both / len(self.va))
        self.assertIsNone(group['plurality_vote_accuracy'])  # two models: no meaningful vote
        table = pd.read_csv(self.tmp / 'out' / 'summary_table.csv').set_index('model')
        self.assertAlmostEqual(table.loc['A', 'validation_accuracy'], 1 - self.wrong_a.mean())
        self.assertNotIn('C (missing)', table.index)
        for f in ['summary_table.md', 'summary_table.tex', 'figures/accuracy_by_model.png',
                  'figures/validation_error_jaccard.png', 'figures/validation_number_of_models_wrong.png']:
            self.assertTrue((self.tmp / 'out' / f).exists(), f)
        with self.assertRaises(FileNotFoundError):
            team_eval.run(self.registry([{'name': 'C', 'validation': ''}]), self.tmp / 'o2', strict=True,
                          with_images=False, log=lambda s: None)

    def test_misaligned_or_wrong_namespace_files_rejected(self):
        frame = pd.read_csv(self.files['B'])
        bad_truth = frame.copy()
        bad_truth.loc[bad_truth.index[:5], 'y_true'] = (bad_truth.y_true.iloc[:5] + 1) % 10
        bad_truth.to_csv(self.files['B'], index=False)
        with self.assertRaises(team_eval.PredictionFileError):
            team_eval.run(self.registry(), self.tmp / 'out', with_images=False, log=lambda s: None)
        test_ids = frame.assign(sample_id=np.arange(len(frame)))
        test_ids.to_csv(self.files['B'], index=False)
        with self.assertRaises(team_eval.PredictionFileError):  # test namespace in a validation slot
            team_eval.read_predictions(self.files['B'], 'validation')
        team_eval.read_predictions(self.files['B'], 'test')
        dup = pd.concat([frame.iloc[:-1], frame.iloc[:1]])
        dup.to_csv(self.files['B'], index=False)
        with self.assertRaises(team_eval.PredictionFileError):
            team_eval.read_predictions(self.files['B'], 'validation')

    def test_plurality_vote_tie_goes_to_first_listed_model(self):
        merged = pd.DataFrame({'sample_id': [0, 1], 'y_true': [0, 0], 'm1': [3, 1], 'm2': [4, 2], 'm3': [4, 1]})
        np.testing.assert_array_equal(team_eval.plurality_vote(merged, ['m1', 'm2', 'm3']), [4, 1])
        merged = pd.DataFrame({'sample_id': [0], 'y_true': [0], 'm1': [3], 'm2': [4]})
        np.testing.assert_array_equal(team_eval.plurality_vote(merged, ['m1', 'm2']), [3])

    def test_member_a_predictions_pass_validation(self):
        frame = team_eval.read_predictions(A_ROOT / 'outputs' / 'knn_validation_predictions.csv', 'validation')
        self.assertAlmostEqual(float((frame.y_true == frame.y_pred).mean()), 0.4168)


class InputCheckTests(unittest.TestCase):
    """Checks that do not depend on the archive."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_test_file_must_have_1000_per_class(self):
        y = np.repeat(np.arange(10), 1000)
        good = pd.DataFrame({'sample_id': np.arange(10000), 'y_true': y, 'y_pred': y})
        good.to_csv(self.tmp / 'ok.csv', index=False)
        team_eval.read_predictions(self.tmp / 'ok.csv', 'test')
        bad = good.copy()
        bad.loc[0, 'y_true'] = 1  # 999 airplanes, 1,001 automobiles
        bad.to_csv(self.tmp / 'bad.csv', index=False)
        with self.assertRaises(team_eval.PredictionFileError):
            team_eval.read_predictions(self.tmp / 'bad.csv', 'test')

    def test_non_integer_values_rejected(self):
        y = np.repeat(np.arange(10), 1000).astype(float)
        frame = pd.DataFrame({'sample_id': np.arange(10000), 'y_true': y, 'y_pred': y})
        frame.loc[5, 'y_pred'] = 2.5
        frame.to_csv(self.tmp / 'f.csv', index=False)
        with self.assertRaises(team_eval.PredictionFileError):
            team_eval.read_predictions(self.tmp / 'f.csv', 'test')

    def test_summarize_without_controlled_runs(self):
        """Only hparam-stage runs finished (e.g. --stage hparam --max-runs 2): no crash, no half-written outputs."""
        runs = self.tmp / 'runs'
        fake_run(runs, {'augment': 'none', 'lr': 0.05}, 0.80, 0.79)
        fake_run(runs, {'augment': 'crop_flip', 'lr': 0.05}, 0.90, 0.89)
        logs = []
        selected = search.summarize(D_ROOT / 'configs' / 'cnn_search.json', runs, self.tmp / 'out',
                                    log=logs.append)
        self.assertIn('crop_flip_lr0.05', selected['run_id'])
        self.assertTrue(any('provisional' in m for m in logs))
        comp = pd.read_csv(self.tmp / 'out' / 'cnn_augmentation_comparison.csv')
        self.assertTrue(comp.controlled_val_acc.isna().all())
        self.assertEqual(selected['runs_completed'], 2)

    def test_unreadable_checkpoint_restarts_run(self):
        ddata.load_split_tensors.cache_clear()
        self.addCleanup(ddata.load_split_tensors.cache_clear)
        cfg = {'epochs': 1, 'batch_size': 32, 'augment': 'flip'}
        rid = train.run_id(train.full_config(cfg), 96, 64)
        (self.tmp / rid).mkdir()
        (self.tmp / rid / 'checkpoint_last.pt').write_bytes(b'half-synced garbage')
        logs = []
        with patch.object(a_data, 'load_split', fake_load_split()):
            m = train.train_run(cfg, self.tmp, device='cpu', limit_train=96, limit_val=64, log=logs.append)
        self.assertEqual(len(pd.read_csv(self.tmp / rid / 'history.csv')), 1)
        self.assertTrue(any('could not be read' in line for line in logs))
        self.assertEqual(len(list((self.tmp / rid).glob('checkpoint_unreadable_*.pt'))), 1)
        self.assertEqual(m['devices_used'], [m['device']])

    @unittest.skipIf(torch.cuda.is_available(), 'would start real training on a GPU machine')
    def test_search_refuses_cpu_unless_asked(self):
        import subprocess
        result = subprocess.run([sys.executable, str(SCRIPTS / 'run_cnn_search.py'), '--runs-dir', str(self.tmp)],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('No GPU found', result.stderr)
        self.assertEqual(list(self.tmp.iterdir()), [])


@unittest.skipUnless(ARCHIVE.exists(), 'CIFAR-10 archive not downloaded (run cifar10_member_a/scripts/prepare_data.py)')
class RealDataTests(unittest.TestCase):
    def test_tensors_match_A_split_and_torch_adapter(self):
        from src.torch_data import CIFAR10Subset
        ddata.load_split_tensors.cache_clear()
        x, y, ids = ddata.load_split_tensors('val')
        self.assertEqual(tuple(x.shape), (10000, 3, 32, 32))
        np.testing.assert_array_equal(ids.numpy(), stored_split_indices()[1])
        adapter = CIFAR10Subset('val', return_id=True)
        for i in (0, 1, 4321, 9999):
            img, label, sid = adapter[i]
            self.assertEqual((label, sid), (int(y[i]), int(ids[i])))
            torch.testing.assert_close(img, x[i].float() / 255)
        frame = pd.read_csv(A_ROOT / 'outputs' / 'knn_validation_predictions.csv')
        frame.loc[frame.index[:3], 'y_true'] = (frame.y_true.iloc[:3] + 1) % 10
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad_labels.csv'
            frame.to_csv(bad, index=False)
            with self.assertRaises(team_eval.PredictionFileError):  # wrong labels, though consistent IDs
                team_eval.read_predictions(bad, 'validation')
        xt, yt, _ = ddata.load_split_tensors('train')
        self.assertEqual(len(xt), 40000)
        self.assertTrue(np.all(np.bincount(yt.numpy(), minlength=10) == 4000))
        ddata.load_split_tensors.cache_clear()


if __name__ == '__main__':
    unittest.main()
