import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from histoddpm.common import file_hash, write_json
from histoddpm.data import HistopathologyDataset, TrainingBatches, load_splits, prepare_splits


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)/"images"
        self.root.mkdir()
        records = []
        for index in range(20):
            name = f"image_{index}.png" if index else "image_0 (2).png"
            array = np.zeros((12, 12, 3), dtype=np.uint8)
            array[:, :4] = [10+index, 150, 220]
            Image.fromarray(array).save(self.root/name)
            records.append({"path": "data/histopathology/"+name, "sha256": file_hash(self.root/name)})
        self.manifest = Path(self.temp.name)/"manifest.json"
        self.splits = Path(self.temp.name)/"splits.json"
        write_json(self.manifest, records)
        prepare_splits(self.root, self.splits, self.manifest, expected_count=20, verify=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_split_membership_and_hash_verification(self):
        split = load_splits(self.splits)
        self.assertEqual([len(split[x]) for x in ("train", "validation", "test")], [16, 2, 2])
        before = self.splits.read_bytes()
        self.assertNotIn(b"\r\n", before)
        prepare_splits(self.root, self.splits, self.manifest, expected_count=20)
        self.assertEqual(before, self.splits.read_bytes())
        with self.assertRaises(FileExistsError):
            prepare_splits(self.root, self.splits, self.manifest, expected_count=20, seed=99)
        (self.root/"image_1.png").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            prepare_splits(self.root, self.splits, self.manifest, expected_count=20, verify=True)

    def test_shape_range_and_deterministic_augmentation(self):
        dataset = HistopathologyDataset(self.root, self.splits, "train", 8, augment=True)
        first = dataset[(0, 17)]
        self.assertEqual(first.shape, (3, 8, 8))
        self.assertEqual(first.dtype, torch.float32)
        self.assertTrue(first.min() >= -1 and first.max() <= 1)
        torch.testing.assert_close(first, dataset[(0, 17)], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            HistopathologyDataset(self.root, self.splits, "validation", 8, augment=True)
        validation = HistopathologyDataset(self.root, self.splits, "validation", 8)
        torch.testing.assert_close(validation[(0, 1)], validation[(0, 99)], rtol=0, atol=0)

    def test_disjointness_and_path_validation(self):
        split = load_splits(self.splits)
        split["test"][0] = split["train"][0]
        bad = Path(self.temp.name)/"bad.json"
        write_json(bad, split)
        with self.assertRaises(ValueError):
            load_splits(bad)
        split["test"][0] = "../outside.png"
        write_json(bad, split)
        with self.assertRaises(ValueError):
            load_splits(bad)

    def test_prefetch_independent_resume_order(self):
        uninterrupted = list(itertools.islice(iter(TrainingBatches(17, 4, 5)), 12))
        resumed = list(itertools.islice(iter(TrainingBatches(17, 4, 5, start_batch=5)), 7))
        self.assertEqual(uninterrupted[5:], resumed)
        first_epoch = [item[0] for batch in uninterrupted[:4] for item in batch]
        self.assertEqual(len(set(first_epoch)), 16)
        self.assertNotEqual(uninterrupted[0], uninterrupted[4])


if __name__ == "__main__":
    unittest.main()
