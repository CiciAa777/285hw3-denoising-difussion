import tempfile
import unittest
from pathlib import Path

from histoddpm.common import file_hash
from histoddpm.study import check_score, screening_choice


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
            score["split"] = "test"
            with self.assertRaises(ValueError):
                check_score(score, checkpoint, 1000, 2027, 16)


if __name__ == "__main__":
    unittest.main()
