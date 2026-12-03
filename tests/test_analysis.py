import csv
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from histoddpm.analyze import comparisons, loss_curves
from histoddpm.common import write_json


class AnalysisTests(unittest.TestCase):
    def test_loss_curves_export_without_validation_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (root/"losses.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["update", "train_mse"])
                writer.writerows([(1, 1.0), (2, 0.8), (3, 0.5)])
            loss_curves(root, root/"assets")
            self.assertTrue((root/"assets/loss_curves.png").exists())
            self.assertTrue((root/"assets/loss_curves.pdf").exists())

    def test_incompatible_real_references_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root/"a.json", {"protocol": "same", "real_cache_key": "first"})
            write_json(root/"b.json", {"protocol": "same", "real_cache_key": "different"})
            with self.assertRaisesRegex(ValueError, "real_cache_key"):
                comparisons([root/"a.json", root/"b.json"], root/"assets")

    def test_timestep_exception_does_not_relax_other_protocol_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (64, 64), "pink").save(root/"grid.png")
            score = dict(protocol="same", real_cache_key="same", split="validation", fid_real_count=518,
                         fid_fake_count=518, is_count=1000, sample_seed=2027, sample_batch_size=16,
                         sampling_steps=1000, is_splits=10, update=10000, image_size=64, learning_rate=0.0002,
                         fid=140, inception_score=3.2, is_split_mean=3.1, is_split_std=0.1,
                         sampling_seconds=1000, generated_directory=str(root))
            a, b = root/"a.json", root/"b.json"
            write_json(a, score); write_json(b, {**score, "sampling_steps": 250})
            with self.assertRaisesRegex(ValueError, "sampling_steps"):
                comparisons([a, b], root/"assets")
            comparisons([a, b], root/"assets", varying_factor="timesteps")
            self.assertTrue((root/"assets/timesteps_metrics.png").exists())
            write_json(b, {**score, "sampling_steps": 250, "sample_seed": 999})
            with self.assertRaisesRegex(ValueError, "sample_seed"):
                comparisons([a, b], root/"assets", varying_factor="timesteps")


if __name__ == "__main__":
    unittest.main()
