import contextlib
import csv
import io
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml

from scripts import train
from src.training import StepStats
from src.utils import atomic_torch_save, capture_rng_state, restore_rng_state


class CheckpointTests(unittest.TestCase):
    def test_atomic_failure_preserves_last_good_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pt'
            atomic_torch_save({'value': torch.tensor([1.])}, path)
            before = path.read_bytes()
            with patch('torch.save', side_effect=OSError('simulated disk error')):
                with self.assertRaises(OSError):
                    atomic_torch_save({'value': 2}, path)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(path.with_suffix('.pt.tmp').exists())

    def test_random_stream_roundtrip_weights_only(self):
        gen = torch.Generator().manual_seed(123)
        state = capture_rng_state({'augmentation': gen})
        a = (random.random(), np.random.random(), torch.rand(5), torch.rand(5, generator=gen))
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'rng.pt'
            atomic_torch_save(state, file)
            restored = torch.load(file, weights_only=True)
        restore_rng_state(restored, {'augmentation': gen})
        self.assertEqual(random.random(), a[0])
        self.assertEqual(np.random.random(), a[1])
        torch.testing.assert_close(torch.rand(5), a[2], rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(5, generator=gen), a[3], rtol=0, atol=0)

    def test_calibration_is_train_only_and_does_not_change_model_or_random_streams(self):
        ds = torch.utils.data.TensorDataset(torch.rand(16, 32), torch.arange(16))
        ds.signal_length, ds.transform = 32, None
        calibration = {'num_samples': 8, 'seed': 1234}
        net = nn.Sequential(nn.Dropout(1.), nn.BatchNorm1d(32), nn.Linear(32, 2))
        orig = {k: v.clone() for k,v in net.state_dict().items()}
        rng = torch.get_rng_state()
        args = (ds, calibration, 4, torch.device('cpu'))
        clean = train.fixed_bn_inputs(*args, None)
        self.assertEqual(len(torch.cat(clean).unique(dim=0)), 8)
        self.assertTrue(all(any(torch.equal(x, row) for row in ds.tensors[0]) for x in torch.cat(clean)))
        fixed = train.fixed_bn_inputs(*args, 'mixed')
        self.assertTrue(torch.equal(torch.cat(fixed), torch.cat(train.fixed_bn_inputs(*args, 'mixed'))))
        calibrated = train.calibrated_model(net, fixed)
        self.assertTrue(net.training and not any(m.training for m in calibrated.modules()))
        self.assertTrue(all(torch.equal(v,orig[k]) for k,v in net.state_dict().items()))
        self.assertTrue(all(torch.equal(v,orig[k]) for k,v in calibrated.named_parameters()))
        self.assertEqual(int(calibrated[1].num_batches_tracked), 2)
        torch.testing.assert_close(calibrated[1].running_mean, torch.cat(fixed).mean(0))
        torch.testing.assert_close(calibrated[1].running_var, torch.stack([x.var(0) for x in fixed]).mean(0))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            train.fixed_bn_inputs(ds, dict(calibration, num_samples=20), 4, torch.device('cpu'), None)

    def test_tiny_improvements_save_best_without_resetting_patience(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / 'pxrd.npy', np.ones((4, 32), dtype=np.float16))
            pd.DataFrame({'row': range(4), 'id': range(4), 'space_group': [1] * 4,
                          'crystal_system_id': [0] * 4}).to_csv(root / 'labels.csv', index=False)
            pd.DataFrame({'row': range(4), 'split': ['train', 'train', 'val', 'val']}).to_csv(root / 'splits.csv', index=False)
            cfg = {
                'experiment': {'name': 'patience', 'seed': 42},
                'data': {'root': str(root), 'splits_csv': str(root / 'splits.csv'), 'task': 'space_group',
                         'num_workers': 0, 'batch_size': 2, 'pin_memory': False, 'perturbed_val_seed': 12},
                'model': {'name': 'tiny'}, 'optim': {'lr': .001}, 'loss': {'name': 'label_smoothing'},
                'bn_calibration': {'num_samples': 2, 'seed': 24},
                'train': {'epochs': 10}, 'scheduler': {'name': 'cosine', 'warmup_epochs': 1},
                'early_stopping': {'enabled': True, 'start_epoch': 2, 'patience': 3, 'min_delta': .1},
                'checkpoint': {'out_dir': str(root / 'ckpts'), 'monitor': 'val_acc1', 'save_best': True,
                               'save_last': True, 'save_best_robust': True},
            }
            path = root / 'config.yaml'
            path.write_text(yaml.safe_dump(cfg))
            def stats(acc):
                return StepStats(1., 1000, int(acc * 1000), 1000,
                                 class_correct_top1=np.array([int(acc * 1000)]), class_total=np.array([1000]))
            values = [stats(s) for epoch in [(.1, .9, .60, .70), (.3, .1, .62, .80),
                                              (.5, .2, .64, .75), (.7, .3, .65, .60)] for s in epoch]
            net = nn.Sequential(nn.BatchNorm1d(32), nn.Linear(32, 230))
            with patch('sys.argv', ['train.py', '--config', str(path)]), \
                 patch.object(train, 'build_model', return_value=net), \
                 patch.object(train, 'train_one_epoch', return_value=stats(.5)), \
                 patch.object(train, 'evaluate', side_effect=values), \
                 patch('torch.cuda.is_available', return_value=False), contextlib.redirect_stdout(io.StringIO()):
                train.main()
            last, = (root / 'ckpts').glob('*/last.pt')
            checkpoint = torch.load(last, weights_only=True)
            best = torch.load(last.parent / 'best.pt', weights_only=True)
            robust = torch.load(last.parent / 'best_robust.pt', weights_only=True)
            self.assertEqual(checkpoint['epochs_without_improvement'], 3)
            self.assertTrue(checkpoint['training_complete'] and checkpoint['stopped_early'])
            self.assertEqual(checkpoint['epoch'], 3)
            self.assertEqual(best['epoch'], 3)
            self.assertEqual(best['monitor_score'], .65)
            self.assertEqual(robust['epoch'], 1)
            self.assertEqual(robust['monitor_score'], .8)

    def test_cpu_epoch_resume_matches_uninterrupted(self):
        self.check_resume(False)

    def test_calibrated_resume_matches_uninterrupted(self):
        self.check_resume(True)

    def check_resume(self, calibrated):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data'
            data.mkdir()
            x = np.random.default_rng(9).uniform(.1, 1, (12, 32)).astype(np.float16)
            np.save(data / 'pxrd.npy', x)
            labels = pd.DataFrame({'row': range(12), 'id': range(12),
                                   'space_group': [1, 2] * 6, 'crystal_system_id': [0] * 12})
            labels.to_csv(data / 'labels.csv', index=False)
            split = labels[['row', 'space_group']].assign(split=['train'] * 8 + ['val'] * 4)
            split.to_csv(root / 'splits.csv', index=False)
            def config(name):
                return {
                    'experiment': {'name': name, 'seed': 42},
                    'data': {'root': str(data), 'splits_csv': str(root / 'splits.csv'),
                             'task': 'space_group', 'batch_size': 4, 'num_workers': 0,
                             'pin_memory': False, 'experimental_augmentation': 'mixed', 'perturbed_val_seed': 12},
                    'model': {'name': 'mock'}, 'optim': {'lr': .001, 'weight_decay': .001},
                    'scheduler': {'name': 'cosine', 'warmup_epochs': 1},
                    'train': {'epochs': 3}, 'loss': {'name': 'label_smoothing', 'label_smoothing': .05},
                    'checkpoint': {'out_dir': str(root / 'checkpoints'), 'save_best': True,
                                   'save_last': True, 'save_best_robust': True, 'monitor': 'val_acc1'},
                    'early_stopping': {'enabled': True, 'start_epoch': 2, 'patience': 10, 'min_delta': .0001},
                }
            def build(*args, **kwargs):
                return nn.Sequential(nn.Linear(32, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(.25), nn.Linear(32, 230))
            def execute(args):
                with patch('sys.argv', ['train.py', *args]), patch.object(train, 'build_model', side_effect=build), \
                     patch('torch.cuda.is_available', return_value=False), contextlib.redirect_stdout(io.StringIO()):
                    train.main()
            for name in ('reference', 'recovered'):
                file = root / f'{name}.yaml'
                settings = config(name)
                if calibrated:
                    settings['bn_calibration'] = {'num_samples': 4, 'seed': 1234}
                file.write_text(yaml.safe_dump(settings))
                execute(['--config', str(file), *(['--stop-after-epoch', '1'] if name == 'recovered' else [])])
            full, = (root / 'checkpoints').glob('reference_*/last.pt')
            resumed, = (root / 'checkpoints').glob('recovered_*/last.pt')
            middle = torch.load(resumed, weights_only=True)
            self.assertEqual(middle['epoch'], 0)
            self.assertFalse(middle['training_complete'])
            if calibrated:
                self.assertFalse(middle['bn_calibrated'])
                self.assertEqual(int(middle['model_state']['1.num_batches_tracked']), 2)
                for key, monitor in [('best.pt','val_acc1'), ('best_robust.pt','perturbed_balanced_acc1_macro')]:
                    saved = torch.load(resumed.with_name(key), weights_only=True)
                    self.assertTrue(saved['bn_calibrated'])
                    self.assertEqual(int(saved['model_state']['1.num_batches_tracked']), 1)
                    self.assertEqual(saved['monitor_score'], middle[monitor])
                    self.assertIn('raw_' + monitor, saved)
                    self.assertFalse(torch.equal(saved['model_state']['1.running_mean'],
                                                 middle['model_state']['1.running_mean']))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                execute(['--resume', str(resumed.parent / 'best.pt')])
            changed = root / 'changed.yaml'
            changed_config = yaml.safe_load((root / 'recovered.yaml').read_text())
            changed_config['optim']['lr'] = .01
            changed.write_text(yaml.safe_dump(changed_config))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                execute(['--resume', str(resumed), '--config', str(changed)])
            with patch.object(train, 'training_fingerprints', return_value={}), \
                    self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                execute(['--resume', str(resumed)])
            history_path = resumed.parent / 'validation.csv'
            history = pd.read_csv(history_path)
            ahead = history.iloc[[0]].assign(epoch=2)
            pd.concat([history, ahead]).to_csv(history_path, index=False)
            execute(['--resume', str(resumed)])
            self.assertEqual(pd.read_csv(history_path).epoch.tolist(), [1, 2, 3])
            a, b = (torch.load(file, weights_only=True) for file in (full, resumed))
            self.assertTrue(b['training_complete'])
            for key in a['model_state']:
                torch.testing.assert_close(a['model_state'][key], b['model_state'][key], rtol=0, atol=0)
            for key in a['optimizer_state']['state']:
                for tensor in a['optimizer_state']['state'][key]:
                    torch.testing.assert_close(a['optimizer_state']['state'][key][tensor],
                                               b['optimizer_state']['state'][key][tensor], rtol=0, atol=0)
            self.assertEqual(a['scheduler_state'], b['scheduler_state'])
            self.assertEqual(a['epochs_without_improvement'], b['epochs_without_improvement'])
            self.assertEqual(a['best_score'], b['best_score'])
            torch.testing.assert_close(a['rng_state']['torch'], b['rng_state']['torch'], rtol=0, atol=0)
            torch.testing.assert_close(a['rng_state']['generators']['augmentation'],
                                       b['rng_state']['generators']['augmentation'], rtol=0, atol=0)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                execute(['--resume', str(resumed)])


if __name__ == '__main__':
    unittest.main()
