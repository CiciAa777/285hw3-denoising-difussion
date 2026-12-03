import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from histoddpm.common import file_hash, read_json, write_json
from histoddpm.dropout_study import dropout_configuration, run_dropout_study


class DropoutStudyTests(unittest.TestCase):
    def test_dropout_preserves_selected_large_capacity_and_all_other_settings(self):
        selected = read_json("configs/baseline_64.json")
        selected.update(channels=[128, 256, 256, 512], time_embedding_width=64)
        for rate in (0.0, 0.1, 0.2):
            candidate = dropout_configuration(selected, rate)
            self.assertEqual(candidate["dropout"], rate)
            self.assertEqual({k: v for k, v in candidate.items() if k != "dropout"},
                             {k: v for k, v in selected.items() if k != "dropout"})
        self.assertEqual(selected["dropout"], 0.1)

    def test_optional_point_three_requires_cosine(self):
        selected = read_json("configs/baseline_64.json")
        with self.assertRaises(ValueError):
            dropout_configuration(selected, 0.3)
        selected["noise_schedule"] = "cosine"
        self.assertEqual(dropout_configuration(selected, 0.3)["dropout"], 0.3)

    def test_worker_reuses_selected_control_and_confirms_only_dropout_alternatives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control, output = root/"selected_large", root/"study"
            (control/"checkpoints").mkdir(parents=True)
            checkpoint = control/"checkpoints/step_010000.pt"
            checkpoint.write_bytes(b"selected capacity reference")
            selected = read_json("configs/baseline_64.json")
            selected.update(channels=[128, 256, 256, 512], time_embedding_width=64)
            splits = root/"splits.json"; write_json(splits, {"test": "split identity"})
            selection = root/"best.json"
            write_json(selection, {"stage": "3E", "status": "completed", "test_split_used": False,
                       "selected_config": selected, "selected_run": str(control),
                       "selected_checkpoint_sha256": file_hash(checkpoint)})
            images = control/"images"; images.mkdir()
            Image.new("RGB", (256, 256), "pink").save(images/"grid.png")
            score = {"update": 10000, "image_size": 64, "learning_rate": 0.0002,
                     "base_channels": 128, "checkpoint_sha256": file_hash(checkpoint),
                     "split_sha256": file_hash(splits), "fid": 130.0, "inception_score": 3.2,
                     "is_split_mean": 3.1, "is_split_std": 0.1, "is_count": 1000, "is_splits": 10,
                     "sample_seed": 2027, "sample_batch_size": 16, "sampling_steps": 1000,
                     "fid_real_count": 518, "fid_fake_count": 518, "split": "validation",
                     "protocol": "fixed", "real_cache_key": "same", "sampling_seconds": 1200,
                     "generated_directory": str(images)}
            write_json(control/"scores_010000.json", score)

            def logs(run, step):
                write_json(run/"training_summary.json", {"elapsed_seconds": 100})
                (run/"losses.csv").write_text(f"update,train_mse,ema_validation_mse\n{step},0.04,0.03\n")

            logs(control, 10000)
            trained, measured = [], []

            def preflight(config, folder, device, event):
                measured.append(config["dropout"])
                return config, {"parameters": 50436995, "seconds_per_optimizer_update": 0.2,
                                "peak_cuda_allocated_bytes": 1234}

            def training(config, run, target, *args, **kwargs):
                self.assertEqual(config, dropout_configuration(selected, config["dropout"]))
                self.assertEqual(kwargs["keep_steps"], (2000, 5000, 10000))
                trained.append((config["dropout"], target))
                (run/"checkpoints").mkdir(parents=True, exist_ok=True)
                (run/"checkpoints/step_002000.pt").write_bytes(b"pilot")
                logs(run, target)

            def preview(saved, path, count, batch, seed, device):
                write_json(path/"samples.json", {"checkpoint_sha256": file_hash(saved), "count": count, "seed": seed})

            def evaluation(run, step, root, splits, device, count, seed, batch, cache, event):
                self.assertEqual((step, count, seed, batch), (10000, 1000, 2027, 16))
                rate = 0.0 if run.name == "dropout_0p0" else 0.2
                result = {**score, "dropout": rate, "fid": 120.0}
                path = run/"scores_010000.json"; write_json(path, result)
                return path, result

            with patch("histoddpm.dropout_study.load_checkpoint", return_value={"config": selected, "split_sha256": file_hash(splits)}), \
                 patch("histoddpm.dropout_study.environment", return_value={}), \
                 patch("histoddpm.dropout_study.capacity_preflight", side_effect=preflight), \
                 patch("histoddpm.dropout_study.ensure_training", side_effect=training), \
                 patch("histoddpm.dropout_study.generate", side_effect=preview), \
                 patch("histoddpm.dropout_study.ensure_evaluation", side_effect=evaluation), \
                 patch("histoddpm.dropout_study.release_memory"):
                state = run_dropout_study(selection, root/"data", splits, output, torch.device("cpu"))
            self.assertEqual(measured, [0.1, 0.0, 0.2])
            self.assertEqual(trained, [(0.0, 2000), (0.0, 10000), (0.2, 2000), (0.2, 10000)])
            self.assertFalse(state["test_split_used"])
            self.assertEqual(state["status"], "completed_pending_visual_review")
            self.assertTrue((output/"figures/dropout_metrics.png").exists())
            self.assertEqual(checkpoint.read_bytes(), b"selected capacity reference")


if __name__ == "__main__":
    unittest.main()
