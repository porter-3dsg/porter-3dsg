"""Recompute and verify the ReasoningGraph rows of PORTER Table 1 on CPU."""

import argparse
from contextlib import nullcontext
from decimal import Decimal, ROUND_HALF_UP
import json
from math import isclose
from pathlib import Path

from . import SCENES
from .inputs import ARCHIVE_NAME, release
from .replay import replay


def verify(rows, queries, guard, *, new_capture=False):
    """The reference is consulted only after planning and scoring."""
    expected = json.loads(Path(__file__).with_name("expected_results.json").read_bytes())
    scene = rows[0]["scene"]
    count = expected[str(guard)][scene]["Vanilla"]["n_queries"]
    if len(queries) != count:
        raise ValueError(f"{scene}: expected {count} queries, got {len(queries)}")
    if new_capture:
        return
    for row in rows:
        for name, target in expected[str(guard)][scene][row["method"]].items():
            if not isclose(row[name], target, abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"{scene} {row['method']} {name}: expected {target}, got {row[name]}")
    for q in queries:
        for key in ("iou1", "iou3"):
            if not isclose(q["vanilla"][key], q["porter"][key], abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"{q['query_id']}: {key} changed after selection")


def markdown(rows):
    def rounded(value, precision="0.1"):
        return str(Decimal(str(value)).quantize(Decimal(precision), rounding=ROUND_HALF_UP))

    lines = [
        "| Scene | Method | IoU (%) | mR@1 (%) | mR@3 (%) | Objs | Peak | TPF (s/frame) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cells = [row["scene"], row["method"]]
        cells += [rounded(row[k] * 100) for k in ("iou_top1", "mR@1", "mR@3")]
        cells += [rounded(row["objs"], "1"), str(row["peak"]), rounded(row["tpf"], "0.01")]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--download", action="store_true", help="Fetch the release ZIP if missing.")
    group.add_argument("--archive", type=Path, help="Path to the published ZIP (no extraction).")
    group.add_argument("--input-dir", type=Path, help="Unpacked or locally rebuilt input directory.")
    parser.add_argument("--new-capture", action="store_true", help="Skip archived score comparisons for new data.")
    parser.add_argument("--guard-fraction", type=float, choices=(0.10, 0.05), default=0.10)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--output", type=Path, help="Override results/exp1/rg/g10 or g05.")
    args = parser.parse_args()
    if args.new_capture and not args.input_dir:
        parser.error("--new-capture requires --input-dir")
    if len(set(args.scenes)) != len(args.scenes):
        parser.error("Specify each scene only once.")
    guard = args.guard_fraction
    run = ("new-" if args.new_capture else "") + f"g{round(guard * 100):02d}"
    out = args.output or Path("results/exp1/rg") / run
    source = (nullcontext(args.input_dir) if args.input_dir else
              release(args.archive or Path("data") / ARCHIVE_NAME, args.download))
    rows = []
    details = {}
    with source as inputs:
        for scene in args.scenes:
            pair, queries = replay(inputs, scene, guard)
            verify(pair, queries, guard, new_capture=args.new_capture)
            checks = "query count + loss guard" if args.new_capture else "reference + loss guard"
            print(f"[{scene}] {len(queries)} queries: {checks} PASS", flush=True)
            rows.extend(pair)
            details[scene] = queries

    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "guard_fraction": guard, "reference_check": not args.new_capture, "rows": rows,
        "tpf_source": "inherited H-14 vanilla capture measurement",
        "peak_source": "full-scene kept observation timestamps; fifth-view arrival proxy",
    }
    for name, data in (("table", summary), ("queries", details)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    text = markdown(rows)
    (out / "table.md").write_text(text)
    print(f"\n{text}\nSaved to {out}. Peak is estimated; TPF is from the supplied Vanilla capture.")


if __name__ == "__main__":
    main()
