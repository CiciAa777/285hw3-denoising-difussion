import importlib.util
import unittest
from unittest.mock import patch

import torch

from histoddpm.evaluate import compute_scores


@unittest.skipUnless(importlib.util.find_spec("ignite"), "Install evaluation extras to test Ignite")
class EvaluationTests(unittest.TestCase):
    def test_identical_features_and_identical_distributions(self):
        features = torch.tensor([[0., 1.], [1., 2.], [2., 0.], [3., 2.]])
        probabilities = torch.full((4, 4), 0.25)
        result = compute_scores(features, features, probabilities, splits=2)
        self.assertAlmostEqual(result["fid"], 0, places=5)
        self.assertAlmostEqual(result["inception_score"], 1, places=6)

    def test_balanced_one_hot_is(self):
        probabilities = torch.eye(4).repeat(2, 1)
        features = probabilities[:, :2]
        result = compute_scores(features, features, probabilities, splits=2)
        self.assertAlmostEqual(result["inception_score"], 4, places=5)
        self.assertAlmostEqual(result["is_split_mean"], 4, places=5)

    def test_refuses_logits_and_mismatched_counts(self):
        with self.assertRaises(ValueError):
            compute_scores(torch.ones(4, 2), torch.ones(3, 2), torch.ones(4, 4), splits=2)
        with self.assertRaises(ValueError):
            compute_scores(torch.ones(4, 2), torch.ones(4, 2), torch.ones(4, 4), splits=2)


@unittest.skipUnless(importlib.util.find_spec("torchvision"), "Install matching torchvision for extraction test")
class ExtractorTests(unittest.TestCase):
    def test_pool_features_and_probabilities_use_one_backbone(self):
        from torchvision.models import inception_v3
        from PIL import Image
        from histoddpm.evaluate import InceptionExtractor
        torch.set_num_threads(1)
        # Exercise real torchvision wiring and normalization without downloading pretrained weights.
        untrained = inception_v3(weights=None, init_weights=False, transform_input=True)
        with patch("torchvision.models.inception_v3", return_value=untrained), \
                patch("histoddpm.evaluate.file_hash", return_value="test-only-no-pretrained-weights"):
            extractor = InceptionExtractor()
        batch = extractor.transform(Image.new("RGB", (256, 256), color=(180, 100, 150))).unsqueeze(0)
        features, probabilities = extractor(batch)
        self.assertEqual(features.shape, (1, 2048))
        self.assertEqual(probabilities.shape, (1, 1000))
        torch.testing.assert_close(probabilities.sum(1), torch.ones(1))
        self.assertTrue(extractor.network.transform_input)
        self.assertFalse(extractor.training)


if __name__ == "__main__":
    unittest.main()
