import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from inference import LocalMAE, encode, load, load_heads, pair_features


class WeightTest(unittest.TestCase):
    def test_image(self):
        model = load(LocalMAE(), "local_mae.pt", "cpu")
        with TemporaryDirectory() as folder:
            raw = np.zeros((3, 5, 64, 64), dtype=np.uint8)
            valid = np.ones((3, 5), bool)
            valid[0, 0] = False
            np.savez(Path(folder) / "1.npz", body_id=1, center_idx=np.arange(64),
                     knn_idx=np.zeros((64, 32), int), group_id=[0, 0, 5],
                     em=raw, valid_z=valid)
            image, groups, counts = encode(model, Path(folder), 1)
            self.assertEqual(counts.sum().item(), 3)
            self.assertEqual(image.shape, (192,))
            torch.testing.assert_close(image, (groups[0] + groups[5]) / 2)

    def test_pair(self):
        heads = load_heads("cpu")
        counts = torch.zeros(2, 64)
        counts[0, :2], counts[1, 0] = 1, 1
        result = pair_features(heads, torch.ones(2, 64, 384), torch.ones(2, 64, 192), counts)
        self.assertEqual(result.shape, (2, 64))
        self.assertTrue(result[0].eq(0).all())
        self.assertTrue(result[1].isnan().all())
