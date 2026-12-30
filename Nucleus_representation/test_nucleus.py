"""Small synthetic tests. No server, accelerator or original data required."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from evaluate import SIX, evaluate, folds, load, replay_folds
from geometry import geometry
from surface import surface
from windows import Nucleus, TEAR


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / "roster.csv"
        self.archive = self.root / "repr.npz"
        rng = np.random.default_rng(4)
        self.ids = np.arange(30)
        self.frame = pd.DataFrame(dict(
            body_id=self.ids, keep_clean=True, cell_type=SIX * 5,
            nuc_volume_um3=self.ids + 1.,
            centroid_global_xyz=[f"{(i//6)*6000};0;0" for i in self.ids]))
        self.frame.iloc[::-1].to_csv(self.manifest, index=False)
        np.savez(self.archive, ids=self.ids, Image=rng.normal(size=(30, 192)),
                 Point=rng.normal(size=(30, 384)), Pair=rng.normal(size=(30, 64)))

    def test_alignment_and_folds(self):
        df, x = load(self.manifest, self.archive)
        np.testing.assert_array_equal(x["Volume"].ravel(), self.ids + 1)
        self.assertEqual(x["PointImage"].shape, (30, 576))
        self.assertEqual(x["Overall"].shape, (30, 640))
        self.assertTrue(np.isfinite(geometry(x).r2).all())
        split = folds(df, 40)
        self.assertEqual(len(np.unique(split)), 5)
        for block in split.reshape(5, 6):
            self.assertEqual(len(set(block)), 1)

    def test_reject_mismatch_and_duplicate(self):
        self.frame.iloc[:-1].to_csv(self.manifest, index=False)
        with self.assertRaisesRegex(ValueError, "cohort"):
            load(self.manifest, self.archive)
        np.savez(self.archive, ids=np.array([1, 1]))
        with self.assertRaisesRegex(ValueError, "unique"):
            load(self.manifest, self.archive)

    def test_probe(self):
        out = self.root / "results"
        evaluate(SimpleNamespace(manifest=self.manifest, archive=self.archive,
                                 handcrafted=None, out=out, tasks=["six"],
                                 methods=["lr"], block_um=None, replay=None))
        pred = pd.read_csv(out / "six_lr_oof.csv")
        self.assertEqual(set(pred.fold), set(range(5)))
        self.assertTrue(pred.body_id.is_unique)
        self.assertFalse(pred.isna().any().any())
        self.assertEqual(len(pred), len(self.ids))
        original = self.frame.set_index("body_id").iloc[::-1]
        np.testing.assert_array_equal(replay_folds(out / "six_lr_oof.csv", original),
                                      pred.fold.to_numpy()[::-1])
        original.iloc[0, original.columns.get_loc("cell_type")] = "unknown"
        with self.assertRaisesRegex(ValueError, "labels"):
            replay_folds(out / "six_lr_oof.csv", original)


class WindowTests(unittest.TestCase):
    def test_coordinates_and_exclusions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "01").mkdir()
            mask = np.ones((10, 160, 160), dtype=bool)
            offset, origin = np.array([1, 35, 36]), np.array([100, 300, 500])
            shape = (12, 240, 240)
            interp = np.zeros(10, bool)
            interp[0] = True
            np.savez(root / "01/1.npz", mask=mask, crop_offset_zyx=offset,
                     roi_origin_zyx=origin, roi_shape_zyx=shape, interpolated_z=interp)
            xyz = surface(1, root)
            np.testing.assert_array_equal(surface(1, root), xyz)
            vol = np.random.default_rng(4).integers(5, 240, shape, dtype=np.uint8)
            vol[4] = 0
            n = Nucleus(1, xyz, root, root, [105])
            n.extract(vol)
            with np.load(root / "1.npz") as w:
                self.assertTrue(w["valid_z"][:, 2].all())
                self.assertLessEqual(np.bincount(w["group_id"]).max(), 4)
                zyx = w["global_zyx"] - origin
                expected = xyz[w["point_idx"]][:, ::-1] / [30, 8, 8] + [0, 2, 2] + offset
                np.testing.assert_array_equal(zyx, expected)
                self.assertFalse(np.isin(zyx[:, 0], [1, 4, 5]).any())
                self.assertTrue((w["reason"] == TEAR).any())
                for i, (z, y, x) in enumerate(zyx):
                    np.testing.assert_array_equal(w["em"][i, 2], vol[z, y-32:y+32, x-32:x+32])


if __name__ == "__main__":
    unittest.main()
