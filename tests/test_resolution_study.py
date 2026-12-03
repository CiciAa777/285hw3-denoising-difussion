import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from histoddpm.common import file_hash, read_json, write_json
from histoddpm.resolution_study import check_configuration, prepare_configuration, run_resolution_study


class ResolutionStudyTests(unittest.TestCase):
    def test_comparison_rejects_changed_learning_rate_or_effective_batch(self):
        baseline = read_json("configs/baseline_64.json")
        candidate = copy.deepcopy(baseline)
        candidate["image_size"] = 128
        check_configuration(baseline, candidate)
        candidate["learning_rate"] = 4e-4
        with self.assertRaises(ValueError):
            check_configuration(baseline, candidate)
        candidate["learning_rate"] = baseline["learning_rate"]
        candidate["microbatch"] = 8
        with self.assertRaises(ValueError):
            check_configuration(baseline, candidate)

    def test_oom_fallback_preserves_batch_and_reuses_completed_preflight(self):
        baseline = read_json("configs/baseline_64.json")
        seen = []

        def fake_benchmark(config, *args, **kwargs):
            seen.append(config["microbatch"])
            if config["microbatch"] == 16:
                raise torch.cuda.OutOfMemoryError("test allocation")
            return {"config": config, "peak_cuda_allocated_bytes": 1234}

        with tempfile.TemporaryDirectory() as directory, \
             patch("histoddpm.resolution_study.benchmark", side_effect=fake_benchmark), \
             patch("histoddpm.resolution_study.release_memory"):
            output = Path(directory)
            candidate = prepare_configuration(baseline, output, "cpu", lambda *a, **k: None)
            self.assertEqual(seen, [16, 8])
            self.assertEqual(candidate["microbatch"]*candidate["accumulation"], 32)
            check_configuration(baseline, candidate)
            self.assertEqual(prepare_configuration(baseline, output, "cpu", lambda *a, **k: None), candidate)
            self.assertEqual(seen, [16, 8])

    def test_worker_reuses_control_and_trains_only_128px_at_matched_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline, output = root/"baseline", root/"study"
            (baseline/"checkpoints").mkdir(parents=True)
            checkpoint = baseline/"checkpoints/step_010000.pt"
            checkpoint.write_bytes(b"reference checkpoint")
            base = read_json("configs/baseline_64.json")
            config_file, splits = root/"base.json", root/"splits.json"
            write_json(config_file, base); write_json(splits, {"test": "identity"})
            candidate = copy.deepcopy(base); candidate["image_size"] = 128
            (baseline/"images").mkdir(); (baseline/"images/grid.png").write_bytes(b"grid")
            score = {"checkpoint_sha256": file_hash(checkpoint), "is_count": 1000,
                     "sample_seed": 2027, "sample_batch_size": 16, "split": "validation",
                     "sampling_steps": 1000, "fid_real_count": 518, "fid_fake_count": 518,
                     "split_sha256": file_hash(splits), "fid": 147.0, "inception_score": 3.2,
                     "is_split_mean": 3.1, "is_split_std": 0.1, "sampling_seconds": 1200,
                     "generated_directory": str(baseline/"images")}
            write_json(baseline/"scores_010000.json", score)

            def logs(run):
                write_json(run/"training_summary.json", {"elapsed_seconds": 100})
                (run/"losses.csv").write_text("update,ema_validation_mse\n10000,0.03\n")

            logs(baseline)
            trained = []

            def training(config, run, target, *args):
                self.assertEqual(config, candidate)
                trained.append((config["image_size"], target))
                (run/"checkpoints").mkdir(parents=True, exist_ok=True)
                (run/"checkpoints/step_002000.pt").write_bytes(b"pilot")
                logs(run)

            def preview(saved, path, count, batch, seed, device):
                write_json(path/"samples.json", {"checkpoint_sha256": file_hash(saved),
                           "count": count, "seed": seed})

            def evaluation(run, step, root, splits, device, count, seed, batch, cache, event):
                self.assertEqual((step, count, seed, batch), (10000, 1000, 2027, 16))
                (run/"images").mkdir(); (run/"images/grid.png").write_bytes(b"native grid")
                result = {**score, "generated_directory": str(run/"images"), "fid": 140.0}
                path = run/"scores_010000.json"; write_json(path, result)
                return path, result

            with patch("histoddpm.resolution_study.load_checkpoint",
                       return_value={"config": base, "split_sha256": file_hash(splits)}), \
                 patch("histoddpm.resolution_study.prepare_configuration", return_value=candidate), \
                 patch("histoddpm.resolution_study.environment", return_value={}), \
                 patch("histoddpm.resolution_study.ensure_training", side_effect=training), \
                 patch("histoddpm.resolution_study.generate", side_effect=preview), \
                 patch("histoddpm.resolution_study.ensure_evaluation", side_effect=evaluation), \
                 patch("histoddpm.resolution_study.release_memory"), \
                 patch("histoddpm.resolution_study.comparisons"), \
                 patch("histoddpm.resolution_study.loss_curves"):
                state = run_resolution_study(baseline, config_file, root/"data", splits, output, "cpu")
            self.assertEqual(trained, [(128, 2000), (128, 10000)])
            self.assertEqual(state["status"], "completed_pending_visual_review")
            self.assertFalse(state["test_split_used"])
            self.assertEqual(checkpoint.read_bytes(), b"reference checkpoint")


if __name__ == "__main__":
    unittest.main()
