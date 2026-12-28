"""Find exact SHA-256 duplicates and near-duplicates using 64-bit perceptual hashes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

if __package__:
    from .dataset_utils import image_files
else:
    from dataset_utils import image_files


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def phash(path: Path) -> int:
    pixels = np.asarray(Image.open(path).convert("L").resize((32, 32)), dtype=np.float64)
    index = np.arange(32)
    basis = np.cos((2 * index[:, None] + 1) * index[None, :] * np.pi / 64)
    basis[:, 0] *= 1 / np.sqrt(2)
    basis *= np.sqrt(2 / 32)
    transformed = basis.T @ pixels @ basis
    low = transformed[:8, :8].flatten()
    threshold = np.median(low[1:])
    value = 0
    for bit in low:
        value = (value << 1) | int(bit > threshold)
    return value


def analyze(root: Path, threshold: int) -> dict:
    records = []
    failures = []
    exact_groups: dict[str, list[str]] = defaultdict(list)
    for path in image_files(root / "images" / "train") + image_files(root / "images" / "val") + image_files(root / "images" / "test"):
        split = path.parts[-2]
        try:
            digest = sha256(path)
            perceptual = phash(path)
            exact_groups[digest].append(str(path))
            records.append({"path": str(path), "split": split, "sha256": digest, "phash": perceptual})
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            failures.append({"path": str(path), "detail": str(exc)})
    near_pairs = []
    for left, right in combinations(records, 2):
        distance = (left["phash"] ^ right["phash"]).bit_count()
        if distance <= threshold:
            near_pairs.append(
                {
                    "left": left["path"],
                    "right": right["path"],
                    "hamming_distance": distance,
                    "cross_split": left["split"] != right["split"],
                    "exact_sha256_match": left["sha256"] == right["sha256"],
                }
            )
    groups = [paths for paths in exact_groups.values() if len(paths) > 1]
    return {
        "image_count": len(records) + len(failures),
        "hashed_image_count": len(records),
        "exact_duplicate_groups": groups,
        "exact_duplicate_images": sum(len(group) for group in groups),
        "near_duplicate_threshold": threshold,
        "near_duplicate_pairs": near_pairs,
        "cross_split_near_duplicate_pairs": [pair for pair in near_pairs if pair["cross_split"]],
        "unreadable_images": failures,
        "method": "SHA-256 exact match; 64-bit DCT perceptual hash, pair flagged at Hamming distance <= threshold. Review pairs manually.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=8)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 64:
        parser.error("--threshold must be in [0, 64]")
    report = analyze(args.root, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pairs_path = args.output.with_name(args.output.stem + "_pairs.csv")
    pairs = report["near_duplicate_pairs"]
    with pairs_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["left", "right", "hamming_distance", "cross_split", "exact_sha256_match"])
        writer.writeheader()
        writer.writerows(pairs)
    print(json.dumps({key: value for key, value in report.items() if key != "near_duplicate_pairs"}, indent=2))
    print(f"Near-duplicate pair details: {pairs_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
