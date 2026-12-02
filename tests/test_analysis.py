import csv
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
