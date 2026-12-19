import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from scripts.make_splits import deduplicate
from src.data import ExperimentalAugment, fixed_perturbed_validation, load_splits
from src.utils import load_config


class SplitTests(unittest.TestCase):
    def test_exact_dedup_keeps_original_membership_and_quarantines_conflicts(self):
        signals = np.array([[1, a] for a in (1, 1, 1, 2, 2, 3, 3, 4)], dtype=np.float16)
        labels = pd.DataFrame({'row': range(8), 'id': range(101, 109),
                               'space_group': [2, 2, 2, 5, 5, 11, 15, 230]})
        old = labels.assign(split=['test', 'train', 'train', 'val', 'test', 'val', 'train', 'test'])
        clean, removed, audit = deduplicate(labels.iloc[::-1], old, signals)
        self.assertEqual(clean.row.tolist(), [1, 3, 7])
        self.assertEqual(clean.split.tolist(), ['train', 'val', 'test'])
        self.assertEqual(removed[removed.reason == 'duplicate'].set_index('row').kept_row.to_dict(),
                         {0: 1, 2: 1, 4: 3})
        self.assertEqual(set(removed.loc[removed.kept_row.isna(), 'row']), {5, 6})
        self.assertEqual(audit['conflict_groups'], 1)
        self.assertEqual(sum(audit['shared_hashes_after'].values()), 0)
        with self.assertRaises(ValueError):
            deduplicate(labels, old.iloc[1:], signals)
        with self.assertRaises(ValueError):
            deduplicate(labels, old.assign(space_group=1), signals)

    def test_repeated_rows_rejected_by_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'split.csv'
            path.write_text('row,split\n3,train\n3,val\n')
            with self.assertRaisesRegex(ValueError, 'repeated'):
                load_splits(path)


class ExperimentTests(unittest.TestCase):
    def test_paired_augmentations_and_random_streams(self):
        x = torch.linspace(.1, 1, 128).expand(64, -1).clone()
        original = x.clone()
        state = torch.get_rng_state()
        augment = {k: ExperimentalAugment(k, 128, torch.device('cpu'), 42)
                   for k in ('noise', 'background', 'noise_background', 'mixed')}
        for _ in range(2):
            outputs = {k: fn(x) for k, fn in augment.items()}
            unchanged = (outputs['noise'] == x).all(1)
            self.assertTrue(unchanged.any() and not unchanged.all())
            for z in outputs.values():
                self.assertTrue(torch.isfinite(z).all() and z.min() >= 0 and z.max() <= 1)
                self.assertTrue(torch.equal(z.amax(1), torch.ones(len(x))))
            for k in ('background', 'noise_background'):
                self.assertTrue(torch.equal(unchanged, (outputs[k] == x).all(1)))
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            ExperimentalAugment('typo', 128, torch.device('cpu'), 1)

    def test_validation_repeatable_and_unmodified(self):
        x = torch.linspace(.05, 1, 256).repeat(33, 1)
        y = torch.arange(len(x))
        ds = TensorDataset(x, y)
        ds.signal_length, ds.transform = x.shape[1], None
        state = torch.get_rng_state()
        a, target = fixed_perturbed_validation(ds, 12789, 5, 10).tensors
        b, _ = fixed_perturbed_validation(ds, 12789, 5, 10).tensors
        c, _ = fixed_perturbed_validation(ds, 100, 5, 10).tensors
        self.assertTrue(torch.equal(a, b) and not torch.equal(a, c))
        self.assertTrue(torch.equal(y, target) and not torch.equal(a, x))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.all(a.amax(1) == 1) and a.min() >= 0)

    def test_formal_configs(self):
        root = Path(__file__).resolve().parents[1] / 'configs/mobile'
        for number, mode in enumerate(('noise', 'background', 'noise_background', 'mixed', 'mixed'), 35):
            path, = root.glob(f'mx{number}_*.yaml')
            cfg = load_config(path)
            original = load_config(root / ('mx33_mobile_depth8_e100.yaml' if number == 39 else 'mx27_depth4_b64.yaml'))
            self.assertEqual(cfg['experiment']['name'], path.stem)
            self.assertEqual(cfg['data']['experimental_augmentation'], mode)
            self.assertEqual(cfg['data']['splits_csv'], 'splits/simpod_dedup.csv')
            self.assertEqual(cfg['data']['perturbed_val_seed'], 12789)
            for k in ('model', 'loss', 'train'):
                self.assertEqual(cfg[k], original[k])
            if number >= 38:
                self.assertEqual(cfg['optim'], {**original['optim'], 'lr': 1.5e-4})
                self.assertEqual(cfg['bn_calibration'], {'num_samples': 8192, 'seed': 702839})
                self.assertEqual(cfg['scheduler']['warmup_epochs'], 5)
                self.assertEqual(cfg['early_stopping'], {'enabled': True, 'start_epoch': 30, 'patience': 10, 'min_delta': .0001})
                self.assertTrue(cfg['checkpoint']['save_best_robust'] and cfg['checkpoint']['save_last'])
            else:
                self.assertNotIn('bn_calibration', cfg)
                for k in ('optim', 'scheduler', 'early_stopping', 'checkpoint'):
                    self.assertEqual(cfg[k], original[k])

    def test_peak_fusion_matches_calibrated_depth4(self):
        root = Path(__file__).resolve().parents[1] / 'configs/mobile'
        base = load_config(root / 'mx38_mixed_depth4.yaml')
        fusion = load_config(root / 'mx42_peak_fusion_depth4.yaml')
        self.assertTrue(fusion['model']['dual_plane_mamba'].pop('peak_branch')['enabled'])
        for key in ('data', 'model', 'bn_calibration', 'optim', 'scheduler', 'train',
                    'early_stopping', 'loss', 'checkpoint'):
            self.assertEqual(fusion[key], base[key])
        clean = load_config(root / 'mx27_clean_dedup.yaml')
        self.assertEqual(clean['optim']['lr'], 3e-4)
        self.assertNotIn('bn_calibration', clean)


if __name__ == '__main__':
    unittest.main()
