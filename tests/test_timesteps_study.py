import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from histoddpm.common import file_hash, read_json, write_json
from histoddpm.timesteps_study import timestep_configuration, run_timestep_study


class TimestepStudyTests(unittest.TestCase):
    def test_timestep_factory_changes_only_T_and_shared_reference(self):
        selected = read_json("configs/baseline_64.json")
        selected.update(dropout=0.0, channels=[128, 256, 256, 512], time_embedding_width=64)
        for steps in (250, 500, 1000):
            candidate = timestep_configuration(selected, steps)
            self.assertEqual(candidate["timesteps"], steps)
            self.assertEqual(candidate.get("reference_timesteps", 1000), 1000)
            self.assertEqual({k: v for k, v in candidate.items() if k not in ("timesteps", "reference_timesteps")},
                             {k: v for k, v in selected.items() if k not in ("timesteps", "reference_timesteps")})
        self.assertEqual(timestep_configuration(selected, 1000), selected)
        with self.assertRaises(ValueError):
            timestep_configuration(selected, 100)

    def test_worker_reuses_control_and_trains_only_shorter_T_at_matched_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control, output = root/"selected_large", root/"study"
            (control/"checkpoints").mkdir(parents=True)
            checkpoint = control/"checkpoints/step_010000.pt"
            checkpoint.write_bytes(b"selected capacity reference")
            selected = read_json("configs/baseline_64.json")
            selected.update(dropout=0.0, channels=[128, 256, 256, 512], time_embedding_width=64)
            splits = root/"splits.json"; write_json(splits, {"test": "split identity"})
            selection = root/"best.json"
            write_json(selection, {"stage": "3F", "status": "completed", "test_split_used": False,
                       "selected_config": selected, "selected_run": str(control),
                       "selected_checkpoint_sha256": file_hash(checkpoint)})
            images = control/"images"; images.mkdir()
            Image.new("RGB", (256, 256), "pink").save(images/"grid.png")
            score = {"update": 10000, "image_size": 64, "learning_rate": 0.0002,
                     "base_channels": 128, "dropout": 0.0, "checkpoint_sha256": file_hash(checkpoint),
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
                measured.append(config["timesteps"])
                return config, {"parameters": 50436995, "seconds_per_optimizer_update": 0.2,
                                "peak_cuda_allocated_bytes": 1234}

            def training(config, run, target, *args, **kwargs):
                self.assertEqual(config, timestep_configuration(selected, config["timesteps"]))
                self.assertEqual(kwargs["keep_steps"], (2000, 5000, 10000))
                trained.append((config["timesteps"], target))
                (run/"checkpoints").mkdir(parents=True, exist_ok=True)
                (run/"checkpoints/step_002000.pt").write_bytes(b"pilot")
                logs(run, target)

            def preview(saved, path, count, batch, seed, device):
                steps = int(path.parent.name.split("_")[-1])
                write_json(path/"samples.json", {"checkpoint_sha256": file_hash(saved), "count": count,
                           "seed": seed, "batch_size": batch, "timesteps": steps})

            def evaluation(run, step, root, splits, device, count, seed, batch, cache, event, sampling_steps):
                self.assertEqual((step, count, seed, batch), (10000, 1000, 2027, 16))
                steps = int(run.name.split("_")[-1])
                self.assertEqual(sampling_steps, steps)
                result = {**score, "sampling_steps": steps, "fid": 120.0}
                path = run/"scores_010000.json"; write_json(path, result)
                return path, result

            with patch("histoddpm.timesteps_study.load_checkpoint", return_value={"config": selected, "split_sha256": file_hash(splits)}), \
                 patch("histoddpm.timesteps_study.environment", return_value={}), \
                 patch("histoddpm.timesteps_study.capacity_preflight", side_effect=preflight), \
                 patch("histoddpm.timesteps_study.ensure_training", side_effect=training), \
                 patch("histoddpm.timesteps_study.generate", side_effect=preview), \
                 patch("histoddpm.timesteps_study.ensure_evaluation", side_effect=evaluation), \
                 patch("histoddpm.timesteps_study.release_memory"):
                state = run_timestep_study(selection, root/"data", splits, output, torch.device("cpu"))
            self.assertEqual(measured, [1000, 250, 500])
            self.assertEqual(trained, [(250, 2000), (250, 10000), (500, 2000), (500, 10000)])
            self.assertFalse(state["test_split_used"])
            self.assertEqual(state["status"], "completed_pending_visual_review")
            self.assertTrue((output/"figures/timesteps_metrics.png").exists())
            self.assertEqual(checkpoint.read_bytes(), b"selected capacity reference")


if __name__ == "__main__":
    unittest.main()
