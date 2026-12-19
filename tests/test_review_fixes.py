import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from scripts import run_experiments as runner
from scripts.evaluate import macro_f1_metrics, posthoc_sweep
from scripts.train import build_optimizer
from src.models import (
    BiGRUPatchClassifier, PatchTSTClassifier, _PeakSetBranch, _XRDPeakTransformer, _peak_gaps,
)
from src.training import LogitAdjustedLoss, evaluate, train_one_epoch
from src.utils import load_config


CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


class EvaluationTests(unittest.TestCase):
    def test_macro_uses_true_support_not_union(self):
        result = macro_f1_metrics(np.array([1, 1, 4]), np.array([1, 8, 4]), 230)
        self.assertEqual(result['present_classes'], 2)
        self.assertAlmostEqual(result['macro_f1'], (2/3 + 1) / 2)
        self.assertAlmostEqual(result['macro_f1_all'], (2/3 + 1) / 230)
        single = macro_f1_metrics(np.array([4, 4]), np.array([4, 4]), 230)
        self.assertEqual(single['macro_f1'], 1)
        with self.assertRaises(ValueError):
            macro_f1_metrics(np.array([]), np.array([]), 230)

    def test_sweep_subtracts_train_prior(self):
        logits = torch.tensor([[2., 1.], [1., .5]])
        rows = list(posthoc_sweep(logits, np.array([0, 1]), np.array([90, 10]), {1}))
        self.assertEqual(len(rows), 11)
        self.assertEqual(rows[0]['rare_acc1'], 0.)
        self.assertEqual(rows[-1]['rare_acc1'], 1.)
        self.assertEqual(rows[-1]['nonrare_acc1'], 0.)
        self.assertEqual(rows[0]['acc1'], .5)

    def test_results_separate_historical_metrics(self):
        old = runner.normalize_result_row({'test_macro_f1': '0.400'})
        self.assertEqual(old['test_macro_f1_present'], '')
        self.assertEqual(old['test_macro_f1_all'], '0.400')
        new = runner.metrics_row({'macro_f1': .8, 'macro_f1_all': .4}, {})
        self.assertAlmostEqual(float(new['test_macro_f1_present']), .8)
        self.assertAlmostEqual(float(new['test_macro_f1_all']), .4)

    def test_batch_runner_does_not_touch_test_by_default(self):
        config = str(CONFIGS/'baselines/b07_resnet_matched.yaml')
        with patch('sys.argv', ['run_experiments.py', '--configs', config]), \
                patch.object(runner, 'run_and_log') as run, \
                patch.object(runner, 'load_existing_results') as results, \
                contextlib.redirect_stdout(io.StringIO()):
            runner.main()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][1], 'scripts/train.py')
            results.assert_not_called()


class TrainingTests(unittest.TestCase):
    def test_la_smoothing_training_guard_and_historical_eval(self):
        x = torch.zeros(2, 2)
        y = torch.tensor([0, 1])
        counts = np.array([100., 1.])
        loss = LogitAdjustedLoss(counts, tau=1, label_smoothing=.05)
        with self.assertRaisesRegex(ValueError, 'label_smoothing'):
            loss(x, y)
        ref = nn.functional.cross_entropy(x + torch.tensor(counts / counts.sum()).float().log(), y,
                                          label_smoothing=.05)
        torch.testing.assert_close(loss.eval()(x, y), ref)
        self.assertTrue(torch.isfinite(LogitAdjustedLoss(counts, tau=1)(x, y)))
        for name in ('mx12_la_physaug', 'mx13_xrd_ctm'):
            self.assertEqual(load_config(CONFIGS/'mobile'/f'{name}.yaml')['loss']['label_smoothing'], 0)

    def test_legacy_loss_can_evaluate_but_cannot_resume_unsafe_training(self):
        model = nn.Linear(3, 2)
        loss = LogitAdjustedLoss(np.array([10, 1]), label_smoothing=.05)
        loader = [(torch.ones(2, 3), torch.tensor([0, 1]))]
        stats = evaluate(model, loader, loss, torch.device('cpu'))
        self.assertTrue(np.isfinite(stats.loss))
        self.assertFalse(loss.training)
        with self.assertRaisesRegex(ValueError, 'label_smoothing'):
            train_one_epoch(model, loader, torch.optim.AdamW(model.parameters()), loss, torch.device('cpu'))

    def test_decay_partition(self):
        model = nn.Sequential(nn.Linear(5, 5), nn.LayerNorm(5), nn.BatchNorm1d(5))
        model.A_log = nn.Parameter(torch.zeros(3, 5))
        model.scale = nn.Parameter(torch.ones(()))
        model.special = nn.Parameter(torch.ones(3, 3))
        model.special._no_weight_decay = True
        model.frozen = nn.Parameter(torch.ones(3, 3), requires_grad=False)
        opt = build_optimizer({'optim': {'lr': .001, 'weight_decay': .01}}, model)
        by_decay = {g['weight_decay']: set(map(id, g['params'])) for g in opt.param_groups}
        self.assertEqual(by_decay[.01], {id(model[0].weight)})
        self.assertEqual(by_decay[0], {id(p) for p in model.parameters() if p.requires_grad} - by_decay[.01])

    def test_comparable_configs(self):
        base = load_config(CONFIGS/'mobile/mx38_mixed_depth4.yaml')
        paths = list((CONFIGS/'baselines').glob('b*_matched.yaml'))
        paths.extend((CONFIGS/'ablations').glob('a1[67]_mobile_*.yaml'))
        self.assertEqual(len(paths), 6)
        for path in paths:
            cfg = load_config(path)
            self.assertEqual(cfg['experiment']['name'], path.stem)
            for key in ('data','loss','train'):
                self.assertEqual(cfg[key], base[key])
            self.assertEqual(cfg['optim'], {**base['optim'], 'lr': 3e-4})
            self.assertNotIn('bn_calibration', cfg)
            self.assertEqual(cfg['scheduler']['warmup_epochs'], 20)
            self.assertEqual(cfg['early_stopping']['start_epoch'], 60)
            self.assertEqual(cfg['checkpoint']['monitor'], base['checkpoint']['monitor'])
            if cfg['model']['name'] in ('bigru_patch', 'patchtst'):
                self.assertFalse(cfg['model'][cfg['model']['name']]['patch_norm'])

    def test_preserve_patch_amplitudes(self):
        for cls in [BiGRUPatchClassifier, PatchTSTClassifier]:
            net = cls(in_dim=16, patch_len=8, stride=8, d_model=16, num_layers=1, patch_norm=False)
            self.assertIsInstance(net.patch_norm, nn.Identity)
            patches = torch.arange(8).float().view(1, 1, -1)
            torch.testing.assert_close(net.patch_norm(2 * patches), 2 * patches)


class PeakTests(unittest.TestCase):
    def test_gap_mask_and_single_peak(self):
        q = torch.tensor([[.2, .6, 1., 1.], [.3, 1., 1., 1.]])
        valid = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
        expected = torch.tensor([[.4, 0., 0.], [0., 0., 0.]])
        torch.testing.assert_close(_peak_gaps(q, valid), expected)
        self.assertEqual(_peak_gaps(q[:, :1], valid[:, :1]).shape, (2, 0))

    def test_real_peak_features_exclude_padded_gaps(self):
        x = torch.zeros(1, 33)
        x[0, [8, 16]] = 1
        branch = _PeakSetBranch(signal_length=33, num_peaks=8, d_model=16, num_layers=1).eval()
        captured = []
        handle = branch.embed.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
        branch(x)
        handle.remove()
        features = captured[0]
        self.assertEqual(features[0, 0, 4].item(), 0)
        self.assertGreater(features[0, 0, 5].item(), 0)
        self.assertEqual(features[0, 1, 5].item(), 0)
        torch.testing.assert_close(features[0, 0, 5], features[0, 1, 4])
        transformer = _XRDPeakTransformer(signal_length=33, feature_channels=8, num_peaks=8,
                                           d_model=16, num_layers=1, prominence_window=7).eval()
        captured.clear()
        handle = transformer.peak_embed.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
        dense = torch.rand(1, 8, 9)
        transformer(x, dense, dense)
        handle.remove()
        features = captured[0]
        self.assertEqual(features[0, 0, 4].item(), 0)
        self.assertEqual(features[0, 1, 5].item(), 0)
        self.assertGreater(features[0, 0, 5].item(), 0)
        torch.testing.assert_close(features[0, 0, 5], features[0, 1, 4])

    def test_valid_endpoint_and_empty_patterns(self):
        x = torch.zeros(4, 33)
        x[1, :] = .4
        x[2, 8] = 1
        x[3, [8, -1]] = 1
        expected = [0, 0, 1, 2]
        peak = _PeakSetBranch(signal_length=33, num_peaks=8, d_model=16, num_layers=1).eval()
        idx, valid = peak._extract_peaks(x)
        self.assertEqual(valid.sum(1).tolist(), expected)
        self.assertEqual(idx[3, :2].tolist(), [8, 32])
        result = peak(x)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result[:2].abs().max().item(), 0)
        transformer = _XRDPeakTransformer(signal_length=33, feature_channels=8, num_peaks=8,
                                           d_model=16, num_layers=1, prominence_window=7).eval()
        idx, valid, _ = transformer._extract(x)
        self.assertEqual(valid.sum(1).tolist(), expected)
        self.assertEqual(idx[3, :2].tolist(), [8, 32])
        dense = torch.rand(4, 8, 9)
        out, feedback, _ = transformer(x, dense, dense)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(feedback[:2].abs().max().item(), 0)


if __name__ == '__main__':
    unittest.main()
