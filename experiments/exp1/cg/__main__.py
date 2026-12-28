"""Replay the released ConceptGraphs experiment on CPU or score a new capture."""

import argparse
from contextlib import nullcontext
import json
from math import isclose
from pathlib import Path
from statistics import mean

from ..archive import open_release
from . import SCENES
from .inputs import ARCHIVE_DIGEST, ARCHIVE_NAME, ARCHIVE_URL, load_scene
from .replay import replay


def verify(scene, rows, plans):
    """Regression check against the released run, not the printed paper table."""
    expected = json.loads(Path(__file__).with_name("expected_results.json").read_text())[scene]
    if [r["method"] for r in rows] != ["vanilla", "porter"]:
        raise ValueError("The release requires both captures")
    for row in rows:
        for key, value in expected[row["method"]].items():
            if not isclose(row[key], value, abs_tol=1e-10, rel_tol=0):
                raise ValueError(f"{scene} {row['method']} {key}: {row[key]} != {value}")
    for key in ("push_ids", "pull_ids"):
        if sum(len(p[key]) for p in plans) != expected[key]:
            raise ValueError(f"{scene}: unexpected total {key}")


def markdown(rows):
    lines = [
        "| Scene | Method | IoU (%) | mR@1 (%) | mR@3 (%) | Final | Peak |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        method = "Vanilla" if row["method"] == "vanilla" else "+ PORTER"
        scores = [f"{100 * row[key]:.1f}" for key in ("iou_top1", "mR@1", "mR@3")]
        cells = [row["scene"].title(), method, *scores, str(row["objs"]), str(row["peak"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true", help="Fetch missing release inputs.")
    source.add_argument("--archive", type=Path, help="Use an existing release ZIP.")
    source.add_argument("--input-dir", type=Path, help="Parent of new native scene captures.")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(set(args.scenes)) != len(args.scenes):
        parser.error("Specify each scene once")
    out = args.output or Path("results/exp1/cg") / ("native" if args.input_dir else "g10")
    if args.input_dir:
        inputs = nullcontext(args.input_dir)
    else:
        path = args.archive or Path("data") / ARCHIVE_NAME
        if not args.download and not path.exists():
            parser.error(f"Missing {path}. Use --download or supply --archive PATH.")
        if not ARCHIVE_DIGEST.is_file():
            parser.error("Release inputs not finalized. Use --input-dir with native captures.")
        inputs = open_release(path, args.download, ARCHIVE_URL, ARCHIVE_DIGEST.read_text().strip(),
                              128 * 1024**2)
    rows, details, fractions = [], {}, []
    with inputs as src:
        for scene in args.scenes:
            data = load_scene(src, scene)
            pair, details[scene] = replay(data, scene)
            plans = details[scene]["switches"]
            if not args.input_dir:
                verify(scene, pair, plans)
            rows.extend(pair)
            fractions.extend(p["offload_fraction"] for p in plans)
            if "vanilla_end_bytes" in data:
                ref = int(data["vanilla_end_bytes"].sum())
                details[scene]["vanilla_unfiltered_end_bytes"] = ref
                details[scene]["max_target_fraction_of_end_map"] = max(p["local_bytes"] for p in plans) / ref
            check = "capture scored" if args.input_dir else "release check PASS"
            print(f"[{scene}] {len(plans)} switches, {len(details[scene]['queries'])} queries: {check}")

    out.mkdir(parents=True, exist_ok=True)
    summary = {"rows": rows, "mean_switch_offload_fraction": mean(fractions),
               "counts_source": "mapping captures", "release_check": not args.input_dir}
    for name, report in (("table", summary), ("events", details)):
        (out / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    table = markdown(rows)
    (out / "table.md").write_text(table)
    print(f"\n{table}\nMean offload immediately after switching: {mean(fractions):.2%}")
    print(f"Saved to {out}. Final and Peak are recorded mapping counts.")


if __name__ == "__main__":
    main()
