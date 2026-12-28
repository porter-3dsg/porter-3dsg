"""Verified, opt-in downloads for the Experiment 1 CPU replays."""

from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


def open_release(path: Path, download: bool, url: str, digest: str, max_bytes: int, *, fetch=urlopen):
    missing = not path.exists()
    if missing:
        if not download:
            raise SystemExit(f"Missing {path}. Use --download or supply --archive PATH.")
        print(f"Downloading {path.name} ...", flush=True)
        try:
            with fetch(url, timeout=60) as response:
                content = response.read(max_bytes + 1)
        except (OSError, HTTPException) as exc:
            raise SystemExit(f"Download failed: {exc}. Save {url} to {path} manually.") from exc
    else:
        content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise SystemExit(f"SHA-256 mismatch for {path}. No files changed. See {url}")
    if missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(content)
    return ZipFile(BytesIO(content))
