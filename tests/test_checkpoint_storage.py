import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from histoddpm.checkpoint import EMA, load_checkpoint, prune_checkpoints, publish_latest, save_checkpoint
from histoddpm.common import file_hash, read_json, write_json
from histoddpm.train import rewrite_loss_log


class CheckpointStorageTests(unittest.TestCase):
    def test_log_rewrite_preserves_rows_and_previous_file_on_quota_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"losses.csv"
            fields, rows = ["update", "train_mse"], [{"update": 1, "train_mse": 0.5}]
            rewrite_loss_log(path, fields, rows)
            before = path.read_bytes()
            with patch("histoddpm.train.os.fsync", side_effect=OSError(122, "Disk quota exceeded")):
                with self.assertRaises(OSError):
                    rewrite_loss_log(path, fields, [{"update": 2, "train_mse": 0.4}])
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(path.with_name("losses.csv.rewrite.tmp").exists())
            rewrite_loss_log(path, fields, rows)
            self.assertEqual(path.read_bytes(), before)

    def test_quota_failure_preserves_previous_json_and_removes_partial_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"status.json"
            write_json(path, {"status": "valid"})
            before = path.read_bytes()
            with patch("histoddpm.common.os.fsync", side_effect=OSError(122, "Disk quota exceeded")):
                with self.assertRaises(OSError):
                    write_json(path, {"status": "new"})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(read_json(path)["status"], "valid")
            self.assertFalse(path.with_name("status.json.tmp").exists())

    def test_quota_failure_does_not_publish_incomplete_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"step_002000.pt"
            model = torch.nn.Linear(2, 2)
            ema, optimizer = EMA(model, 0.9), torch.optim.Adam(model.parameters())
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            args = (model, ema, optimizer, scaler, {}, 2000, 4000, "split", 100)
            save_checkpoint(path, *args)
            before = file_hash(path)
            with patch("histoddpm.checkpoint.os.fsync", side_effect=OSError(122, "Disk quota exceeded")):
                with self.assertRaises(OSError):
                    save_checkpoint(path, *args)
            self.assertEqual(file_hash(path), before)
            self.assertEqual(load_checkpoint(path)["step"], 2000)
            self.assertFalse(path.with_suffix(".pt.tmp").exists())

    def test_latest_alias_and_retention_preserve_milestones_and_resume_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step in (1000, 2000, 3000, 4000, 5000, 6000, 7000, 10000):
                (root/f"step_{step:06d}.pt").write_bytes(str(step).encode())
            latest = root/"latest.pt"
            publish_latest(root/"step_007000.pt", latest)
            self.assertTrue(os.path.samefile(latest, root/"step_007000.pt"))
            prune_checkpoints(root, (2000, 5000, 10000), 7000)
            self.assertEqual(sorted(p.name for p in root.glob("step_*.pt")),
                             ["step_002000.pt", "step_005000.pt", "step_007000.pt", "step_010000.pt"])
            self.assertEqual(latest.read_bytes(), b"7000")
            publish_latest(root/"step_010000.pt", latest)
            prune_checkpoints(root, (2000, 5000, 10000), 10000)
            self.assertEqual(latest.read_bytes(), b"10000")
            self.assertFalse((root/"step_007000.pt").exists())


if __name__ == "__main__":
    unittest.main()
