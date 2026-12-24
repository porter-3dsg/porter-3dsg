"""Exercise the release download path without network access or the real ZIP."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import runpy
import sys
from urllib.error import HTTPError

import pytest

pytest.importorskip("yaml")

from experiments.exp2.cg import __main__ as cli


@pytest.mark.parametrize("entry", ["__main__", "prepare", "verify"])
def test_legacy_entry_points_use_cg(entry, monkeypatch):
    calls = []
    monkeypatch.setattr(f"experiments.exp2.cg.{entry}.main", lambda: calls.append(entry))
    runpy.run_module(f"experiments.exp2.{entry}", run_name="__main__")
    assert calls == [entry]


def test_download_fetches_four_inputs_then_uses_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    archive = Path("data/porter-fig2-v1.zip")
    url = "https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.0/porter-fig2-v1.zip"
    archive_bytes = b"fake archive\r\n"
    monkeypatch.setattr(cli, "ARCHIVE_SHA256", sha256(archive_bytes).hexdigest())
    monkeypatch.setattr(cli, "DIGESTS", {
        scene: sha256(f"{scene}\n".encode()).hexdigest() for scene in cli.SCENES
    })
    responses = {url: archive_bytes}
    for scene in cli.SCENES:
        responses[f"{cli.BASE}/{scene}.yaml"] = f"{scene}\r\n".encode()

    def fetch(address, timeout):
        return BytesIO(responses.pop(address))

    monkeypatch.setattr(cli, "urlopen", fetch)
    monkeypatch.setattr(cli, "sweep", lambda *args: args)
    monkeypatch.setattr(cli, "report", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["exp2", "--download"])
    cli.main()
    assert not responses
    assert archive.read_bytes() == archive_bytes
    cli.main()  # No new requests, but cached ZIPs must still be verified.
    archive.write_bytes(b"unexpected version")
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        cli.main()
    assert archive.read_bytes() == b"unexpected version"


@pytest.mark.parametrize("args", [[], ["--download-annotations"]])
def test_archive_download_requires_opt_in(tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["exp2", *args])
    monkeypatch.setattr(cli, "urlopen", lambda *a, **kw: pytest.fail("Unexpected download"))
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_bad_download_does_not_poison_cache(tmp_path, monkeypatch):
    path = tmp_path / cli.ARCHIVE_NAME
    monkeypatch.setattr(cli, "urlopen", lambda *a, **kw: BytesIO(b"truncated"))
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        cli.verified_input(path, cli.ARCHIVE_URL, cli.ARCHIVE_SHA256, download=True)
    assert not path.exists()

    def unavailable(url, timeout):
        raise HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(cli, "urlopen", unavailable)
    with pytest.raises(SystemExit, match="404"):
        cli.verified_input(path, cli.ARCHIVE_URL, cli.ARCHIVE_SHA256, download=True)
    assert not path.exists()
