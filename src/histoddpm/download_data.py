"""Download the public Kaggle archive on DSMLP and extract only verified Histopathology PNGs."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from .common import file_hash, read_json, write_json

SOURCE = "https://www.kaggle.com/api/v1/datasets/download/rushilprajapati/data-final"


def expected_files(manifest):
    records = read_json(manifest)
    expected = {Path(item["path"]).name: item["sha256"] for item in records}
    if len(expected) != len(records):
        raise ValueError("Inspected manifest must contain unique flat image names")
    return expected


def extract_collection(archive_path, root, manifest):
    expected, root = expected_files(manifest), Path(root)
    with zipfile.ZipFile(archive_path) as archive:
        selected = [item for item in archive.infolist()
                    if item.filename.startswith("data/Histopathology/") and not item.is_dir()]
        names = [PurePosixPath(item.filename).name for item in selected]
        if len(names) != len(expected) or set(names) != set(expected):
            raise ValueError("Archive Histopathology collection differs from the inspected manifest")
        if any(len(PurePosixPath(item.filename).parts) != 3 for item in selected):
            raise ValueError("Unexpected nested or unsafe archive path")
        root.mkdir(parents=True, exist_ok=True)
        for item, name in zip(selected, names):
            blob = archive.read(item)  # Also checks the ZIP CRC.
            if hashlib.sha256(blob).hexdigest() != expected[name]:
                raise ValueError(f"Image content differs from the inspected dataset: {name}")
            target = root/name
            if target.exists():
                if file_hash(target) != expected[name]:
                    raise FileExistsError(f"Refusing to overwrite different existing image: {target}")
            else:
                target.write_bytes(blob)
    return len(names)


def prepare(root, archive, manifest):
    root, archive = Path(root), Path(archive)
    expected = expected_files(manifest)
    if root.is_dir() and {p.name for p in root.iterdir() if p.is_file()} == set(expected):
        if all(file_hash(root/name) == digest for name, digest in expected.items()):
            print(f"Reusing {len(expected)} existing, hash-verified images", flush=True)
            return
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        partial = archive.with_suffix(archive.suffix+".part")
        if partial.exists():
            raise FileExistsError(f"An incomplete download exists: {partial}")
        if shutil.disk_usage(archive.parent).free < 4*2**30:
            raise RuntimeError("Need at least 4 GiB free for the archive and extracted images")
        request = urllib.request.Request(SOURCE, headers={"User-Agent": "histoddpm-homework/0.1"})
        downloaded, started, last = 0, time.monotonic(), time.monotonic()
        digest = hashlib.sha256()
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("xb") as target:
            expected_length = int(response.headers.get("Content-Length", 0))
            print(f"Downloading Kaggle archive ({expected_length:,} bytes)", flush=True)
            while True:
                chunk = response.read(8*1024*1024)
                if not chunk:
                    break
                if downloaded == 0 and not chunk.startswith(b"PK"):
                    raise ValueError("Kaggle response is not a ZIP archive")
                target.write(chunk); digest.update(chunk); downloaded += len(chunk)
                if time.monotonic()-last >= 15:
                    print(f"Downloaded {downloaded/2**20:.0f} MiB", flush=True)
                    last = time.monotonic()
        if expected_length and downloaded != expected_length:
            raise ValueError("Download did not reach the declared archive length")
        partial.rename(archive)
        write_json(archive.parent/"download_record.json",
                   {"source": SOURCE, "bytes": downloaded, "sha256": digest.hexdigest(),
                    "elapsed_seconds": time.monotonic()-started})
    count = extract_collection(archive, root, manifest)
    print(f"Extracted and hash-verified {count} Histopathology images; other categories were not extracted", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/histopathology")
    parser.add_argument("--archive", default="data/raw/data-final.zip")
    parser.add_argument("--manifest", default="data/inspection/dataset_manifest.json")
    args = parser.parse_args()
    prepare(args.data_root, args.archive, args.manifest)


if __name__ == "__main__":
    main()
