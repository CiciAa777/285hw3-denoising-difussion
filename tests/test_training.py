import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from histoddpm.checkpoint import EMA, load_checkpoint
from histoddpm.common import build_diffusion, build_model, read_json, write_json
from histoddpm.data import HistopathologyDataset
from histoddpm.train import train, validation_loss
from histoddpm.sample import generate


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root/"images"
        self.images.mkdir()
        rng = np.random.default_rng(5)
        for index in range(16):
            Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(self.images/f"{index}.png")
        self.splits = self.root/"splits.json"
        write_json(self.splits, {"train": [f"{i}.png" for i in range(12)],
                                 "validation": ["12.png", "13.png"], "test": ["14.png", "15.png"]})
        self.config = read_json("configs/baseline_64.json")
        self.config.update(image_size=16, channels=[8, 16], res_blocks=1, time_dim=32,
                           microbatch=2, accumulation=2, num_workers=0, cpu_threads=1,
                           max_updates=6, validation_every=3, checkpoint_every=3,
                           eval_batch_size=2, validation_draws=2, timesteps=20, amp=False)

    def tearDown(self):
        self.temp.cleanup()

    def test_training_resume_matches_uninterrupted_update(self):
        full, resumed = self.root/"full", self.root/"resumed"
        train(self.config, self.images, self.splits, full, "cpu", quiet=True)
        train(self.config, self.images, self.splits, resumed, "cpu", stop_after=3, quiet=True)
        train(self.config, self.images, self.splits, resumed, "cpu", resume=resumed/"checkpoints/latest.pt", quiet=True)
        a = load_checkpoint(full/"checkpoints/latest.pt")
        b = load_checkpoint(resumed/"checkpoints/latest.pt")
        self.assertEqual(a["step"], 6)
        self.assertEqual(a["consumed_batches"], 12)
        for key in ("model", "ema"):
            for name in a[key]:
                torch.testing.assert_close(a[key][name], b[key][name], rtol=0, atol=0)
        self.assertEqual(a["optimizer"]["param_groups"], b["optimizer"]["param_groups"])
        for index in a["optimizer"]["state"]:
            for name in a["optimizer"]["state"][index]:
                torch.testing.assert_close(a["optimizer"]["state"][index][name],
                                           b["optimizer"]["state"][index][name], rtol=0, atol=0)
        with (resumed/"losses.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["update"]) for r in rows], list(range(1, 7)))
        self.assertTrue(rows[-1]["ema_validation_mse"])

    def test_validation_reuses_fixed_bank_without_changing_training_rng(self):
        torch.set_num_threads(1)
        model = build_model(self.config)
        diffusion = build_diffusion(self.config)
        dataset = HistopathologyDataset(self.images, self.splits, "validation", 16)
        before = torch.get_rng_state().clone()
        a = validation_loss(model, diffusion, dataset, self.config, "cpu")
        b = validation_loss(model, diffusion, dataset, self.config, "cpu")
        self.assertEqual(a, b)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_rediscretized_schedule_survives_training_checkpoint_and_sampling(self):
        config = {**self.config, "timesteps": 10, "reference_timesteps": 20}
        run = self.root/"short_diffusion"
        train(config, self.images, self.splits, run, "cpu", stop_after=3, quiet=True)
        checkpoint = run/"checkpoints/latest.pt"
        restored = load_checkpoint(checkpoint)
        self.assertEqual(restored["config"], config)
        result = generate(checkpoint, self.root/"short_samples", count=2, batch_size=2, seed=2027, device="cpu")
        self.assertEqual(result["timesteps"], 10)
        self.assertEqual(result["configuration"]["reference_timesteps"], 20)

    def test_ema_weighted_update(self):
        model = torch.nn.Linear(2, 1)
        ema = EMA(model, 0.5)
        original = ema.model.weight.detach().clone()
        with torch.no_grad():
            model.weight.add_(2)
        ema.update(model)
        torch.testing.assert_close(ema.model.weight, original+1)
        self.assertFalse(ema.model.weight.requires_grad)

    def test_saved_ema_sampling_and_manifest(self):
        run = self.root/"sampling_run"
        train(self.config, self.images, self.splits, run, "cpu", stop_after=3, quiet=True)
        target = self.root/"generated"
        result = generate(run/"checkpoints/latest.pt", target, count=4, batch_size=2,
                          seed=2027, device=torch.device("cpu"))
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["weights"], "EMA")
        self.assertEqual(result["checkpoint_step"], 3)
        self.assertEqual(len(result["samples"]), 4)
        for record in result["samples"]:
            self.assertTrue((target/record["file"]).exists())
            with Image.open(target/record["file"]) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (16, 16))
        with self.assertRaises(FileExistsError):
            generate(run/"checkpoints/latest.pt", target, 4, 2, 2027, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
