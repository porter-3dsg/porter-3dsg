"""Independent output check; never imported by the sweep or the renderer."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import POLICIES

# Derived from the archived five-policy results (not a run of this release).
# Check percentages at 1e-8 pp so insignificant formatting differences are OK.
REFERENCE = "28b902b0cdb4278bd850ca65a0f08a2943b4e88237ca764e84a7ccc15c227dae"
STEPS = "6aadc7437d3ab11d8793f8813f0f56e446e94a4f381c993fc0c8db2d1910a855"
NAUC = [57.46101241, 72.97806593, 76.54526805, 80.74236999, 98.29989358]


def verify(folder: Path):
    with (folder / "curves.csv").open(newline="") as stream:
        rows = csv.reader(stream)
        if next(rows) != ["payload_bytes_offloaded_percent", *POLICIES, "random_std"]:
            raise ValueError("Unexpected curve columns.")
        curves = np.array(list(rows), dtype=np.float64)
    if curves.shape != (5001, 7) or not np.isfinite(curves).all():
        raise ValueError("Incomplete curves.")
    signature = sha256(np.rint(curves * 1e8).astype("<i8").tobytes()).hexdigest()
    if signature != REFERENCE:
        raise ValueError(
            "Curves differ from the paper. Check the maps, text features and versions."
        )
    with (folder / "summary.csv").open(newline="") as stream:
        summary = list(csv.DictReader(stream))
    if tuple(r["policy"] for r in summary) != POLICIES:
        raise ValueError("Unexpected policies.")
    np.testing.assert_allclose(
        [float(r["nAUC (%)"]) for r in summary], NAUC, rtol=0, atol=1e-8
    )
    with (folder / "steps.csv").open(newline="") as stream:
        states = [
            ",".join(
                (
                    r["scene"],
                    r["task_id"],
                    r["policy"],
                    r["step"],
                    format(float(r["actual_byte_push_ratio"]), ".12f"),
                    format(float(r["m_recall_at_3"]), ".12f"),
                )
            )
            for r in csv.DictReader(stream)
        ]
    if sha256("\n".join(sorted(states)).encode()).hexdigest() != STEPS:
        raise ValueError("Per-task offloading ratios or recall differ from the paper.")
    for name in ("fig2.png", "fig2.pdf"):
        if not (folder / name).stat().st_size:
            raise ValueError(f"Empty {name}")
    print(
        "PASS: 103,572 states; all five curves and Random std at 5,001 ratios; all five nAUCs."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/exp2"))
    verify(parser.parse_args().output)


if __name__ == "__main__":
    main()
