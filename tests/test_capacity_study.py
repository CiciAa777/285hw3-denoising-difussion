import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from histoddpm.capacity_study import capacity_configuration, run_capacity_study
from histoddpm.common import build_model, file_hash, read_json, write_json


class CapacityStudyTests(unittest.TestCase):
    def test_width_varies_but_time_embedding_schedule_and_other_controls_stay_fixed(self):
        selected = read_json("configs/baseline_64.json")
        selected["noise_schedule"] = "cosine"
        for width in (32, 64, 128):
            candidate = capacity_configuration(selected, width)
            self.assertEqual(candidate["channels"], [width, 2*width, 2*width, 4*width])
            self.assertEqual(candidate["time_embedding_width"], 64)
            allowed = {"channels", "time_embedding_width"}
            self.assertEqual({k: v for k, v in candidate.items() if k not in allowed},
                             {k: v for k, v in selected.items() if k not in allowed})
            model = build_model(candidate)
            self.assertEqual(model.time.mlp[0].in_features, 64)
            self.assertEqual(model.time.mlp[0].out_features, 256)
            result = model(torch.randn(2, 3, 8, 8), torch.tensor([0, 999]))
            self.assertEqual(result.shape, (2, 3, 8, 8))
            result.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_explicit_time_width_preserves_legacy_baseline_initialization(self):
        config = read_json("configs/baseline_64.json")
        torch.manual_seed(5); original = build_model(config)
        fixed = copy.deepcopy(config); fixed["time_embedding_width"] = 64
        torch.manual_seed(5); pinned = build_model(fixed)
        for name, value in original.state_dict().items():
            torch.testing.assert_close(value, pinned.state_dict()[name], atol=0, rtol=0)

    def test_worker_reuses_current_and_confirms_both_widths_at_matched_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control, output = root/"control", root/"study"
            (control/"checkpoints").mkdir(parents=True)
            checkpoint = control/"checkpoints/step_010000.pt"
            checkpoint.write_bytes(b"original reference")
            base = read_json("configs/baseline_64.json")
            splits = root/"splits.json"; write_json(splits, {"test": "split identity"})
            selection = root/"best.json"
            write_json(selection, {"stage": "3D", "status": "completed", "test_split_used": False,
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
            trained, measured = [], []

            def preflight(config, folder, device, event):
                measured.append(config["channels"][0])
                return config, {"parameters": config["channels"][0]*1000,
                                "seconds_per_optimizer_update": 0.1, "peak_cuda_allocated_bytes": 1234}

            def training(config, run, target, *args, **kwargs):
                width = config["channels"][0]
                self.assertEqual(config, capacity_configuration(base, width))
                self.assertEqual(kwargs["keep_steps"], (2000, 5000, 10000))
                trained.append((width, target))
                (run/"checkpoints").mkdir(parents=True, exist_ok=True)
                (run/"checkpoints/step_002000.pt").write_bytes(b"pilot")
                logs(run, target)

            def preview(saved, path, count, batch, seed, device):
                write_json(path/"samples.json", {"checkpoint_sha256": file_hash(saved), "count": count, "seed": seed})

            def evaluation(run, step, root, splits, device, count, seed, batch, cache, event):
                self.assertEqual((step, count, seed, batch), (10000, 1000, 2027, 16))
                width = 32 if run.name == "small_32" else 128
                result = {**score, "fid": 140.0, "base_channels": width, "time_embedding_width": 64}
                path = run/"scores_010000.json"; write_json(path, result)
                return path, result

            with patch("histoddpm.capacity_study.load_checkpoint", return_value={"config": base, "split_sha256": file_hash(splits)}), \
                 patch("histoddpm.capacity_study.environment", return_value={}), \
                 patch("histoddpm.capacity_study.capacity_preflight", side_effect=preflight), \
                 patch("histoddpm.capacity_study.ensure_training", side_effect=training), \
                 patch("histoddpm.capacity_study.generate", side_effect=preview), \
                 patch("histoddpm.capacity_study.ensure_evaluation", side_effect=evaluation), \
                 patch("histoddpm.capacity_study.release_memory"):
                state = run_capacity_study(selection, root/"data", splits, output, torch.device("cpu"))
            self.assertEqual(measured, [64, 32, 128])
            self.assertEqual(trained, [(32, 2000), (32, 10000), (128, 2000), (128, 10000)])
            self.assertFalse(state["test_split_used"])
            self.assertEqual(state["status"], "completed_pending_visual_review")
            self.assertTrue((output/"figures/capacity_metrics.png").exists())
            self.assertEqual(checkpoint.read_bytes(), b"original reference")


if __name__ == "__main__":
    unittest.main()
