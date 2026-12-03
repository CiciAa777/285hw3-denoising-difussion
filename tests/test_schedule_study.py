import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from histoddpm.common import file_hash, read_json, write_json
from histoddpm.schedule_study import cosine_configuration, run_schedule_study


class ScheduleStudyTests(unittest.TestCase):
    def test_candidate_changes_only_noise_schedule(self):
        base = read_json("configs/baseline_64.json")
        candidate = cosine_configuration(base)
        self.assertEqual({k: v for k, v in candidate.items() if k != "noise_schedule"}, base)
        self.assertEqual(candidate["noise_schedule"], "cosine")
        candidate["timesteps"] = 250
        with self.assertRaises(ValueError):
            cosine_configuration(candidate)

    def test_worker_confirms_only_cosine_and_exports_comparable_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control, output = root/"control", root/"study"
            (control/"checkpoints").mkdir(parents=True)
            checkpoint = control/"checkpoints/step_010000.pt"
            checkpoint.write_bytes(b"original reference")
            base = read_json("configs/baseline_64.json")
            splits = root/"splits.json"; write_json(splits, {"test": "split identity"})
            selection = root/"best.json"
            write_json(selection, {"stage": "3C", "status": "completed", "test_split_used": False,
                       "selected_config": base, "selected_run": str(control),
                       "selected_checkpoint_sha256": file_hash(checkpoint)})
            images = control/"images"; images.mkdir()
            Image.new("RGB", (256, 256), "pink").save(images/"grid.png")
            score = {"update": 10000, "image_size": 64, "learning_rate": 0.0002,
                     "checkpoint_sha256": file_hash(checkpoint), "split_sha256": file_hash(splits),
                     "fid": 147.0, "inception_score": 3.2, "is_split_mean": 3.1, "is_split_std": 0.1,
                     "is_count": 1000, "is_splits": 10, "sample_seed": 2027, "sample_batch_size": 16,
                     "sampling_steps": 1000, "fid_real_count": 518, "fid_fake_count": 518,
                     "split": "validation", "protocol": "fixed", "real_cache_key": "same",
                     "sampling_seconds": 1200, "generated_directory": str(images)}
            write_json(control/"scores_010000.json", score)

            def logs(run, step):
                write_json(run/"training_summary.json", {"elapsed_seconds": 100})
                (run/"losses.csv").write_text(f"update,train_mse,ema_validation_mse\n{step},0.04,0.03\n")

            logs(control, 10000)
            trained = []

            def training(config, run, target, *args):
                self.assertEqual(config, cosine_configuration(base))
                trained.append((config["noise_schedule"], target))
                (run/"checkpoints").mkdir(parents=True, exist_ok=True)
                (run/"checkpoints/step_002000.pt").write_bytes(b"pilot")
                logs(run, target)

            def preview(saved, path, count, batch, seed, device):
                write_json(path/"samples.json", {"checkpoint_sha256": file_hash(saved), "count": count, "seed": seed})

            def evaluation(run, step, root, splits, device, count, seed, batch, cache, event):
                self.assertEqual((step, count, seed, batch), (10000, 1000, 2027, 16))
                fake = {**score, "fid": 140.0, "noise_schedule": "cosine"}
                path = run/"scores_010000.json"; write_json(path, fake)
                return path, fake

            with patch("histoddpm.schedule_study.load_checkpoint", return_value={"config": base, "split_sha256": file_hash(splits)}), \
                 patch("histoddpm.schedule_study.environment", return_value={}), \
                 patch("histoddpm.schedule_study.benchmark", side_effect=lambda config, *a, **k: {"config": config}), \
                 patch("histoddpm.schedule_study.ensure_training", side_effect=training), \
                 patch("histoddpm.schedule_study.generate", side_effect=preview), \
                 patch("histoddpm.schedule_study.ensure_evaluation", side_effect=evaluation), \
                 patch("histoddpm.schedule_study.release_memory"):
                state = run_schedule_study(selection, root/"data", splits, output, torch.device("cpu"))
            self.assertEqual(trained, [("cosine", 2000), ("cosine", 10000)])
            self.assertFalse(state["test_split_used"])
            self.assertEqual(state["status"], "completed_pending_visual_review")
            self.assertTrue((output/"figures/noise_schedule_metrics.png").exists())
            self.assertTrue((output/"native_grids/cosine_grid.png").exists())
            self.assertEqual(checkpoint.read_bytes(), b"original reference")


if __name__ == "__main__":
    unittest.main()
