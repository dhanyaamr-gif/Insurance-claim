"""Download and safely extract the publisher-hosted Carparts-Seg archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

OFFICIAL_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/carparts-seg.zip"
OFFICIAL_DOCS = "https://docs.ultralytics.com/datasets/segment/carparts-seg/"
LICENSE = "CC BY 4.0 (archive LICENSE.txt); original dataset by Gianmarco Russo; Ultralytics revised masks/splits"
EXPECTED_SPLITS = {"train": 3156, "val": 401, "test": 276}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    staging = destination.with_name(destination.name + ".extracting")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing extraction: {destination}")
    if staging.exists():
        raise FileExistsError(f"Refusing to overwrite existing staging directory: {staging}")
    staging.mkdir(parents=True)
    total_uncompressed = 0
    try:
        with zipfile.ZipFile(archive) as source:
            bad_member = source.testzip()
            if bad_member:
                raise zipfile.BadZipFile(f"Corrupted archive member: {bad_member}")
            for member in source.infolist():
                member_path = PurePosixPath(member.filename.replace("\\", "/"))
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe archive path: {member.filename}")
                mode = member.external_attr >> 16
                if mode & 0o170000 == 0o120000:
                    raise ValueError(f"Symbolic links are not allowed in dataset archive: {member.filename}")
                total_uncompressed += member.file_size
                if total_uncompressed > 5 * 1024**3:
                    raise ValueError("Archive expands beyond the 5 GiB safety limit.")
            source.extractall(staging)
        staging.replace(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/accident_images/carparts_seg"))
    parser.add_argument("--no-extract", action="store_true", help="Download and verify the ZIP without extracting.")
    parser.add_argument("--force-download", action="store_true", help="Replace the existing archive after a fresh download.")
    args = parser.parse_args()

    raw_dir = args.root / "raw"
    metadata_dir = args.root / "metadata"
    archive_path = raw_dir / "carparts-seg.zip"
    extraction_path = raw_dir / "extracted"
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.exists() and not args.force_download:
        raise FileExistsError(f"{archive_path} already exists; use --force-download to replace it.")
    if args.force_download and extraction_path.exists() and not args.no_extract:
        raise FileExistsError(
            f"Refusing to replace the archive while its extraction exists at {extraction_path}; "
            "use --no-extract or preserve the current files and choose a new --root."
        )

    fd, temporary_name = tempfile.mkstemp(prefix="carparts-seg-", suffix=".zip.part", dir=raw_dir)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        request = urllib.request.Request(OFFICIAL_URL, headers={"User-Agent": "InsuranceClaimsInvestigator/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary_path.open("wb") as target:
            if response.geturl().split("/")[2].lower() not in {"github.com", "release-assets.githubusercontent.com"}:
                raise RuntimeError(f"Unexpected download host after redirect: {response.geturl()}")
            shutil.copyfileobj(response, target)
        with zipfile.ZipFile(temporary_path) as downloaded:
            bad_member = downloaded.testzip()
            if bad_member:
                raise zipfile.BadZipFile(f"Corrupted archive member: {bad_member}")
        if archive_path.exists():
            archive_path.unlink()
        temporary_path.replace(archive_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    archive_hash = sha256_file(archive_path)
    if not args.no_extract:
        safe_extract(archive_path, extraction_path)
    record = {
        "dataset": "Ultralytics Carparts-Seg",
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": OFFICIAL_URL,
        "documentation_url": OFFICIAL_DOCS,
        "license": LICENSE,
        "archive": archive_path.as_posix(),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_hash,
        "integrity": "ZIP CRC check passed",
        "published_split_counts": EXPECTED_SPLITS,
        "extracted": not args.no_extract,
        "note": "Published counts are source documentation, not local image/annotation counts.",
    }
    (metadata_dir / "acquisition.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
