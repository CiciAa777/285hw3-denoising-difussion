"""Explicit torchvision pool-feature FID and probability-based IS using PyTorch-Ignite."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import warnings
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from .common import choose_device, file_hash, read_json, write_json
from .data import load_splits


def compute_scores(real_features, fake_features, probabilities, splits=10):
    """Use Ignite's metrics on explicit features/probabilities, not its default classifier FID."""
    from ignite.metrics import FID, InceptionScore
    import scipy.linalg  # Load its native backend before limiting that backend's thread pool.
    from threadpoolctl import threadpool_limits
    if real_features.shape != fake_features.shape or real_features.ndim != 2:
        raise ValueError("FID requires equal real/fake feature counts and dimensions")
    if len(real_features) < 2 or len(probabilities) % splits or len(probabilities) < splits:
        raise ValueError("IS count must divide evenly into splits; FID needs at least two images")
    for values in (real_features, fake_features, probabilities):
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite metric inputs")
    if (probabilities < 0).any() or not torch.allclose(probabilities.sum(1),
            torch.ones(len(probabilities), device=probabilities.device), atol=1e-5):
        raise ValueError("IS expects normalized probabilities, not logits")

    def score_is(values):
        metric = InceptionScore(num_features=values.shape[1], feature_extractor=nn.Identity())
        metric.update(values.cpu())
        return float(metric.compute())

    metric = FID(num_features=real_features.shape[1], feature_extractor=nn.Identity())
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=torch.get_num_threads()):
        warnings.simplefilter("always")
        metric.update((fake_features.cpu(), real_features.cpu()))
        fid = float(metric.compute())
    values = torch.tensor([score_is(chunk) for chunk in probabilities.chunk(splits)])
    result = {"fid": fid, "inception_score": score_is(probabilities),
              "is_split_mean": float(values.mean()), "is_split_std": float(values.std(unbiased=False)),
              "is_splits": splits, "is_images_per_split": len(probabilities)//splits,
              "fid_real_count": len(real_features), "fid_fake_count": len(fake_features),
              "is_count": len(probabilities), "warnings": [str(item.message) for item in caught]}
    if not all(math.isfinite(result[key]) for key in ("fid", "inception_score", "is_split_mean", "is_split_std")):
        raise ValueError("Metric computation produced non-finite scores")
    return result


class InceptionExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3
        weights = Inception_V3_Weights.IMAGENET1K_V1
        self.transform = weights.transforms()
        self.network = inception_v3(weights=weights)
        self.classifier = self.network.fc
        self.network.fc = nn.Identity()
        self.network.aux_logits = False
        self.network.AuxLogits = None
        self.eval().requires_grad_(False)
        checkpoint_file = Path(torch.hub.get_dir())/"checkpoints"/weights.url.rsplit("/", 1)[-1]
        self.protocol = {"metric": "Ignite FID / torchvision Inception-v3 / 2048-D",
                         "weights": "IMAGENET1K_V1", "weight_sha256": file_hash(checkpoint_file),
                         "torch": torch.__version__,
                         "torchvision": importlib.metadata.version("torchvision"),
                         "ignite": importlib.metadata.version("pytorch-ignite"),
                         "transform": str(self.transform),
                         "real_source": "unchanged original PNGs, independent of training resolution"}

    @torch.inference_mode()
    def forward(self, batch):
        # The weight transform normalizes once; the network retains torchvision's transform_input.
        features = self.network(batch)
        probabilities = self.classifier(features).softmax(1)
        return features.float().cpu(), probabilities.float().cpu()


def image_cache_key(paths, protocol):
    identity = {"protocol": protocol,
                "images": [{"name": path.name, "sha256": file_hash(path)} for path in paths]}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def extract_images(extractor, paths, device, batch_size):
    features, probabilities = [], []
    for start in range(0, len(paths), batch_size):
        transformed = []
        for path in paths[start:start+batch_size]:
            with Image.open(path) as source:
                transformed.append(extractor.transform(source.convert("RGB")))
        feat, prob = extractor(torch.stack(transformed).to(device))
        features.append(feat); probabilities.append(prob)
    return torch.cat(features), torch.cat(probabilities)


def evaluate(generated, root, splits_file, split, output, cache, device, batch_size=16, final=False):
    if split == "test" and not final:
        raise ValueError("Freeze model choices first, then use --final-evaluation for test scores")
    output, generated = Path(output), Path(generated)
    if output.exists():
        raise FileExistsError("Use a new score filename; existing evaluation results are preserved")
    samples = read_json(generated/"samples.json")
    splits = load_splits(splits_file)
    if samples["split_sha256"] != file_hash(splits_file):
        raise ValueError("Samples were produced with a different split manifest")
    records = samples["samples"]
    if len(records) != samples["count"] or [item["index"] for item in records] != list(range(len(records))):
        raise ValueError("Invalid generated-image manifest")
    paths = []
    for record in records:
        if Path(record["file"]).name != record["file"]:
            raise ValueError("Generated image paths must be plain filenames")
        path = generated/record["file"]
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"Generated image changed: {path}")
        paths.append(path)
    real_paths = [Path(root)/name for name in splits[split]]
    if len(paths) < len(real_paths):
        raise ValueError("Generate at least as many images as the real reference split")
    extractor = InceptionExtractor().to(device).eval()
    key = image_cache_key(real_paths, extractor.protocol)
    cache_path = Path(cache)/f"real_{split}_{key}.pt"
    if cache_path.exists():
        real_features = torch.load(cache_path, map_location="cpu", weights_only=True)["features"]
    else:
        real_features, _ = extract_images(extractor, real_paths, device, batch_size)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"features": real_features, "key": key}, cache_path)
    fake_features, probabilities = extract_images(extractor, paths, device, batch_size)
    result = compute_scores(real_features, fake_features[:len(real_features)], probabilities)
    config = samples["configuration"]
    result.update(protocol=extractor.protocol, split=split,
                  split_sha256=file_hash(splits_file), real_cache_key=key,
                  checkpoint_sha256=samples["checkpoint_sha256"], update=samples["checkpoint_step"],
                  image_size=samples["image_size"], learning_rate=config["learning_rate"],
                  noise_schedule=config.get("noise_schedule", "linear"),
                  base_channels=config["channels"][0], model_channels=config["channels"],
                  time_embedding_width=config.get("time_embedding_width", config["channels"][0]),
                  time_dim=config["time_dim"],
                  dropout=config["dropout"],
                  schedule_reference_steps=config.get("reference_timesteps", config["timesteps"]),
                  generated_directory=str(generated.resolve()), sample_seed=samples["seed"],
                  sample_batch_size=samples["batch_size"], sampling_steps=samples["timesteps"],
                  sampling_seconds=samples["elapsed_seconds"],
                  limitations=["Small, rank-deficient real-reference covariance",
                               "ImageNet features do not establish clinical validity",
                               "Not numerically interchangeable with TTUR/clean-fid"])
    write_json(output, result)
    import csv
    scalars = {key: value for key, value in result.items() if isinstance(value, (int, float, str))}
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scalars))
        writer.writeheader(); writer.writerow(scalars)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", required=True)
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache", default="runs/feature_cache")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu-threads", type=int, default=4,
                        help="Bound CPU work to the DSMLP allocation rather than host core count")
    parser.add_argument("--final-evaluation", action="store_true")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    print(evaluate(args.generated, args.data_root, args.splits, args.split, args.output,
                   args.cache, choose_device(args.device), args.batch_size, args.final_evaluation))


if __name__ == "__main__":
    main()
