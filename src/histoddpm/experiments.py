"""Write bounded experiment configurations; never launch training automatically."""
import argparse
import copy
from pathlib import Path

from .common import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="configs/baseline_64.json")
    parser.add_argument("--output", default="configs/experiments")
    parser.add_argument("--resolution-learning-rate", type=float, default=2e-4,
                        help="Chosen learning rate to hold fixed in the 64/128 comparison")
    args = parser.parse_args()
    baseline = read_json(args.baseline)
    variants = {}
    for label, rate in [("lr_1e-4", 1e-4), ("lr_4e-4", 4e-4)]:
        config = copy.deepcopy(baseline)
        config["learning_rate"] = rate
        variants[label] = config
    config = copy.deepcopy(baseline)
    config.update(image_size=128, learning_rate=args.resolution_learning_rate,
                  microbatch=4, accumulation=8)
    variants["resolution_128"] = config
    for label, config in variants.items():
        path = Path(args.output)/f"{label}.json"
        if path.exists() and read_json(path) != config:
            raise FileExistsError(f"Refusing to overwrite different config: {path}")
        write_json(path, config)
        print(path)


if __name__ == "__main__":
    main()
