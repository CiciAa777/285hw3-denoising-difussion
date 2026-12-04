import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from histoddpm.common import read_json, write_json
from histoddpm.followup_study import candidate_configuration, confirm_candidate, lowest_fid, matching_run, run_followup


class FollowupTests(unittest.TestCase):
    def test_small_fid_improvements_are_not_blocked_by_percentage_or_is_gate(self):
        control = {"score": {"fid": 147.13, "inception_score": 3.3}}
        candidate = {"score": {"fid": 146.9, "inception_score": 3.2}}
        self.assertIs(lowest_fid([control, candidate]), candidate)
        self.assertIs(lowest_fid([control, control.copy()]), control)

    def test_factories_preserve_budget_and_embedding_while_changing_named_factors(self):
        base = read_json("configs/baseline_64.json")
        lr = candidate_configuration(base, "learning_rate", 4e-4)
        self.assertEqual({**base, "learning_rate": 4e-4}, lr)
        large = candidate_configuration(lr, "base_channels", 128)
        self.assertEqual(large["channels"], [128, 256, 256, 512])
        self.assertEqual(large["time_embedding_width"], 64)
        zero = candidate_configuration(large, "dropout", 0.0)
        short = candidate_configuration(zero, "timesteps", 500)
        self.assertEqual(short, {**large, "dropout": 0.0, "timesteps": 500, "reference_timesteps": 1000})
        self.assertEqual(short["max_updates"], 10000)
        self.assertEqual(short["microbatch"]*short["accumulation"], 32)
        self.assertEqual(base["dropout"], 0.1)

    def test_matching_run_reuses_only_an_exact_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            run, fallback = Path(directory)/"old_lr", Path(directory)/"fresh"
            config = read_json("configs/baseline_64.json")
            config["learning_rate"] = 4e-4
            write_json(run/"config.json", config)
            self.assertEqual(matching_run(config, [run], fallback), run)
            self.assertEqual(matching_run({**config, "dropout": 0}, [run], fallback), fallback)

    def test_worker_carries_every_small_improvement_forward_at_full_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); output = root/"followup"
            image_dir = root/"images"; image_dir.mkdir()
            Image.new("RGB", (64, 64), "pink").save(image_dir/"grid.png")
            base = read_json("configs/baseline_64.json")
            confirmed = []

            def entry(run, config, fid):
                run = Path(run)
                # Historical reference paths are replaced by isolated test folders.
                actual = root/run.name if not str(run).startswith(str(root)) else run
                actual.mkdir(parents=True, exist_ok=True)
                write_json(actual/"training_summary.json", {"elapsed_seconds": 100})
                score = {"fid": fid, "inception_score": 3.2, "is_split_mean": 3.1,
                         "is_split_std": 0.1, "sampling_seconds": 600, "checkpoint_sha256": str(actual),
                         "generated_directory": str(image_dir), "protocol": "fixed", "real_cache_key": "fixed",
                         "split_sha256": "same", "split": "validation", "fid_real_count": 518,
                         "fid_fake_count": 518, "is_count": 1000, "sample_seed": 2027,
                         "sample_batch_size": 16, "is_splits": 10}
                return {"run": str(actual), "config": config, "score_file": str(actual/"score.json"), "score": score}

            def verify(run, splits):
                return entry(run, base, 147.13 if Path(run).name == "baseline_64" else 148.)

            def confirm(config, run, evidence, *args):
                confirmed.append(config.copy())
                return entry(run, config, 147.-len(confirmed)*0.2)

            with patch("histoddpm.followup_study.verify_entry", side_effect=verify), \
                 patch("histoddpm.followup_study.confirm_candidate", side_effect=confirm), \
                 patch("histoddpm.followup_study.matching_run", side_effect=lambda c, p, f: f), \
                 patch("histoddpm.followup_study.comparisons"), \
                 patch("histoddpm.followup_study.environment", return_value={}):
                state = run_followup(root/"data", root/"splits", output, "cpu")
            self.assertEqual(len(confirmed), 4)
            self.assertEqual(confirmed[0]["learning_rate"], 4e-4)
            self.assertEqual(confirmed[1]["learning_rate"], 4e-4)
            self.assertEqual(confirmed[1]["channels"][0], 128)
            self.assertEqual(confirmed[2]["dropout"], 0)
            self.assertEqual(confirmed[3]["timesteps"], 500)
            self.assertEqual(confirmed[3]["channels"][0], 128)
            self.assertEqual(confirmed[3]["learning_rate"], 4e-4)
            self.assertEqual(state["status"], "completed_pending_visual_review")
            decisions = read_json(output/"decisions.json")
            self.assertTrue(all(r["percent_threshold"] is None for r in decisions))
            self.assertFalse(state["test_split_used"])

    def test_lr_extension_preserves_original_evidence_and_resumes_to_10k(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                run, evidence = Path("runs/lr_4e-4"), Path("followup/R1")
                (run/"checkpoints").mkdir(parents=True)
                for name in ("latest.pt", "step_002000.pt"):
                    (run/"checkpoints"/name).write_bytes(b"old checkpoint")
                write_json(run/"training_summary.json", {"completed_updates": 2000})
                (run/"losses.csv").write_text("update,train_mse\n2000,0.03\n")
                config = read_json(previous/"configs/baseline_64.json")
                config["learning_rate"] = 4e-4
                write_json(run/"config.json", config)
                with patch("histoddpm.followup_study.capacity_preflight", return_value=(config, {})), \
                     patch("histoddpm.followup_study.load_checkpoint", return_value={"step": 2000}), \
                     patch("histoddpm.followup_study.ensure_training") as train, \
                     patch("histoddpm.followup_study.ensure_evaluation"), \
                     patch("histoddpm.followup_study.verify_entry", return_value={}), \
                     patch("histoddpm.followup_study.loss_curves"), \
                     patch("histoddpm.followup_study.release_memory"):
                    confirm_candidate(config, run, evidence, "data", "splits", "cpu", lambda *a, **k: None)
                self.assertEqual(train.call_args.args[2], 10000)
                self.assertEqual(train.call_args.kwargs["keep_steps"], (2000, 10000))
                saved = read_json(evidence/"resume_source/training_summary.json")
                self.assertEqual(saved["completed_updates"], 2000)
                self.assertEqual((run/"checkpoints/step_002000.pt").read_bytes(), b"old checkpoint")
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
