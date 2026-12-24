"""Recompute Figure 2 directly from frozen inputs, never from archived scores."""

import argparse
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from . import SCENES
from .report import report
from .sweep import sweep

ARCHIVE_NAME = "porter-fig2-v1.zip"
ARCHIVE_URL = f"https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.0/{ARCHIVE_NAME}"
ARCHIVE_SHA256 = "04fd9f57b69c7a5c176b5a464bf3f6c464a8942eeedf70cf1087f898518fa85d"
BASE = "https://raw.githubusercontent.com/CYandYue/JITOMA_Bench/main/annotations/tier3_complex"
DIGESTS = {
    "apartment": "9679cbfdc905823a7240ce7a058a5e443c81d236f11bc4cc6ab422c1c0ecfbb7",
    "cubicle": "d1180be0137cedc17d10e6f461d0c8733945d8aa6381ec35c90bbb836fc5f266",
    "office": "a459b062f7ff96cf5b510822846028d6b52b98c0783d8069eb595c42dfe2ed8b",
}


def verified_input(path, url, digest, *, download, annotation=False):
    """Check cached files too. Never replace a user's file on a mismatch."""
    missing = not path.exists()
    if missing:
        if not download:
            raise SystemExit(f"Missing {path}. Supply it locally or use --download.")
        print(f"Downloading {path.name} from {url}", flush=True)
        try:
            with urlopen(url, timeout=60) as response:
                # Bound the response even if a server returns an unexpected file.
                content = response.read(64 * 1024 if annotation else 6_366_584 + 1)
        except (OSError, HTTPException) as exc:
            raise SystemExit(
                f"Could not download {url}: {exc}\n"
                f"See the README for manual setup. Expected file: {path}"
            ) from exc
    else:
        content = path.read_bytes()

    checked = content.replace(b"\r\n", b"\n") if annotation else content
    if sha256(checked).hexdigest() != digest:
        raise SystemExit(
            f"SHA-256 mismatch for {path}. No file was written. "
            f"Check the expected version at {url}."
        )
    if missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(content)


def annotations(root, download):
    for scene in SCENES:
        path = root / "annotations/tier3_complex" / (scene + ".yaml")
        verified_input(
            path, f"{BASE}/{path.name}", DIGESTS[scene],
            download=download, annotation=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data") / ARCHIVE_NAME)
    parser.add_argument("--benchmark", type=Path, default=Path("data/JITOMA_Bench"))
    downloads = parser.add_mutually_exclusive_group()
    downloads.add_argument(
        "--download",
        action="store_true",
        help="Download missing v1.0 maps and Tier 3 YAMLs, verifying all four files.",
    )
    downloads.add_argument(
        "--download-annotations",
        action="store_true",
        help="Fetch only missing Tier 3 YAMLs.",
    )
    parser.add_argument("--output", type=Path, default=Path("results/exp2"))
    args = parser.parse_args()
    if args.download:
        verified_input(args.archive, ARCHIVE_URL, ARCHIVE_SHA256, download=True)
    elif not args.archive.is_file():
        parser.error(f"Missing {args.archive}. Supply --archive or use --download.")
    annotations(args.benchmark, args.download or args.download_annotations)
    args.output.mkdir(parents=True, exist_ok=True)
    report(sweep(args.archive, args.benchmark, args.output), args.output)


if __name__ == "__main__":
    main()
