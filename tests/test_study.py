import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from histoddpm.common import file_hash, read_json, write_json
from histoddpm.study import check_score, run_study, screening_choice


class StudyTests(unittest.TestCase):
    def test_screening_requires_meaningful_fid_gain_and_no_large_is_drop(self):
        baseline = {"fid": 200.0, "inception_score": 2.0}
        almost = {"fid": 198.0, "inception_score": 2.2, "learning_rate": 1e-4}
        collapsed = {"fid": 150.0, "inception_score": 1.5, "learning_rate": 4e-4}
        self.assertIsNone(screening_choice(baseline, [almost, collapsed]))
        valid = {"fid": 180.0, "inception_score": 2.1, "learning_rate": 4e-4}
        self.assertEqual(screening_choice(baseline, [almost, valid]), valid)

    def test_reused_scores_must_match_checkpoint_and_evaluation_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/"own.pt"
            checkpoint.write_bytes(b"checkpoint identity")
            score = {"checkpoint_sha256": file_hash(checkpoint), "is_count": 1000,
                     "sample_seed": 2027, "sample_batch_size": 16, "split": "validation",
                     "sampling_steps": 1000, "fid_real_count": 518, "fid_fake_count": 518}
            check_score(score, checkpoint, 1000, 2027, 16)
            score["sampling_steps"] = 250
            check_score(score, checkpoint, 1000, 2027, 16, sampling_steps=250)
            with self.assertRaisesRegex(ValueError, "sampling_steps"):
                check_score(score, checkpoint, 1000, 2027, 16)
            score["sampling_steps"] = 1000
            score["split"] = "test"
            with self.assertRaises(ValueError):
                check_score(score, checkpoint, 1000, 2027, 16)

    def test_study_promotes_at_most_one_candidate_and_preserves_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = read_json("configs/baseline_64.json")
            config_path, splits = root/"config.json", root/"splits.json"
            write_json(config_path, config)
            write_json(splits, {"identity": "test-only split identity"})
            trained = []

            def fake_training(actual, run, target, *args):
                self.assertEqual({k: v for k, v in actual.items() if k != "learning_rate"},
                                 {k: v for k, v in config.items() if k != "learning_rate"})
                trained.append((actual["learning_rate"], target))

            def fake_evaluation(run, step, *args):
                label = Path(run).name
                rate = 1e-4 if label == "lr_1e-4" else 4e-4 if label == "lr_4e-4" else 2e-4
                fid = (450 if rate == 1e-4 else 250 if rate == 4e-4 else 400) if step == 2000 else 130 if rate == 4e-4 else 147
                score = {"update": step, "learning_rate": rate, "fid": fid,
                         "inception_score": 2.0, "is_split_mean": 1.9, "is_split_std": 0.1}
                path = root/f"{label}_{step}.json"
                write_json(path, score)
                return path, score

            checkpoint = {"config": config, "split_sha256": file_hash(splits)}
            with patch("histoddpm.study.load_checkpoint", return_value=checkpoint), \
                 patch("histoddpm.study.environment", return_value={}), \
                 patch("histoddpm.study.ensure_training", side_effect=fake_training), \
                 patch("histoddpm.study.ensure_evaluation", side_effect=fake_evaluation), \
                 patch("histoddpm.study.comparisons"), patch("histoddpm.study.loss_curves"):
                state = run_study(root/"baseline", config_path, root/"images", splits,
                                  root/"study", "cpu", [1e-4, 4e-4])
            self.assertEqual(trained, [(1e-4, 2000), (4e-4, 2000), (4e-4, 10000)])
            decision = read_json(root/"study/selection.json")
            self.assertEqual(decision["provisional_promotion"], 4e-4)
            self.assertFalse(decision["test_split_used"])
            self.assertTrue(decision["final_visual_review_required"])
            self.assertEqual(state["status"], "completed_pending_visual_review")


if __name__ == "__main__":
    unittest.main()
