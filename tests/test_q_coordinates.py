import unittest

import numpy as np
import torch

from scripts.preprocess_rruff import GRID, read_pattern
from src.coordinates import q_grid, two_theta_grid
from src.data import PXRDAugment
from src.models import _AnglePositionEncoding, _PeakSetBranch, _XRDPeakTransformer, _range_to_slice


class QCoordinatesTest(unittest.TestCase):
    def test_uniform_q_and_angle_slices(self):
        self.assertEqual(len(GRID), 10824)
        np.testing.assert_array_equal(GRID[[0, -1]], [5, 90])
        q = 4 * np.pi * np.sin(np.deg2rad(GRID / 2)) / 1.5406
        np.testing.assert_allclose(q, np.linspace(q[0], q[-1], len(q)), atol=1e-12, rtol=0)
        for start, end in [(5, 15), (10, 90), (GRID[3608], GRID[5412])]:
            span = _range_to_slice(start_deg=start, end_deg=end, signal_length=len(GRID),
                                   theta_min=5, theta_max=90)
            self.assertLessEqual(GRID[span.start], start)
            self.assertGreater(GRID[span.start + 1], start)
            self.assertGreaterEqual(GRID[span.stop - 1], end)
            self.assertLess(GRID[span.stop - 2], end)

    def test_spline_and_edge_hold(self):
        t = np.arange(501, 9000) / 100
        v = 1 + np.cos(19 * t)
        body = '\n'.join(f'{a}, {b}' for a, b in zip(t, v)).encode()
        record = {}
        actual = read_pattern(record, body)
        expected = 1 + np.cos(19 * GRID.clip(t[0], t[-1]))
        self.assertEqual(record['edge_filled_points'], 4)
        np.testing.assert_allclose(actual, expected / expected.max(), atol=0.0004, rtol=0)
        with self.assertRaisesRegex(ValueError, 'incomplete_angle_range'):
            read_pattern({}, body.split(b'\n', 1)[1])

    def test_model_coordinates(self):
        n = 257
        args = dict(theta_min=8., theta_max=75.)
        q = q_grid(n, **args)
        for cls in (_PeakSetBranch, _XRDPeakTransformer):
            branch = cls(signal_length=n, **args)
            np.testing.assert_allclose(branch.q_norm_grid.numpy(), q / q[-1], atol=1e-7)
            self.assertNotIn('q_norm_grid', branch.state_dict())
        encoding = _AnglePositionEncoding(n, 8, theta_start=10, theta_end=30, **args)
        angles = (encoding.angles[:, 0].double().numpy() + 1) * (75 - 8) / 2 + 8
        np.testing.assert_allclose(angles, two_theta_grid(n, 10, 30), atol=2e-6)
        self.assertNotIn('angles', encoding.state_dict())

    def test_lattice_scale_preserves_q_ratios(self):
        q = q_grid(2049, 8, 75)
        x = torch.from_numpy(sum(np.exp(-((q - peak) / .02)**2) for peak in (1.5, 3.6))).float()
        aug = PXRDAugment(signal_length=len(q), theta_min=8, theta_max=75,
                          lattice_scale_delta=.1, intensity_prob=0, broaden_prob=0)
        with torch.random.fork_rng():
            for seed in (1, 3):
                torch.manual_seed(seed)
                scale = torch.empty(1).uniform_(.9, 1.1).item()
                torch.manual_seed(seed)
                shifted = aug._lattice_scale(x).numpy()
                for peak in (1.5, 3.6):
                    region = np.abs(q - peak) < .5
                    found = q[region][shifted[region].argmax()]
                    self.assertAlmostEqual(found, peak / scale, delta=q[1] - q[0])
                self.assertTrue((shifted[(q * scale < q[0]) | (q * scale > q[-1])] == 0).all())


if __name__ == '__main__':
    unittest.main()
