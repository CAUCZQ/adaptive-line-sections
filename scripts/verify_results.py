"""Recompute the reported comparisons in Tables XII and XVI from saved statistics.

Run with no arguments for the public CSV extracts, or pass --source DIR for
the full experiment archive. This checks arithmetic and matching conditions.
It does not retrain, time methods, or validate geometric assumptions.
"""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_maps(records):
    pairs = {}
    for r in records:
        if r["set"] != "natural" or r["axes"] not in {"none", "all"}:
            continue
        key = r["dataset"], r["name"]
        pair = pairs.setdefault(key, {})
        require(r["axes"] not in pair, f"Duplicate map for {key}")
        require(r["nodes"] == "2047" and r["k"] == "4", f"Unexpected settings for {key}")
        low, high, width, shell, local, delta, iou = (
            float(r[c]) for c in ("lower", "upper", "W", "whole_shell",
                                   "local_shell", "delta", "iou_lower")
        )
        require(0 < low <= high <= 1 and math.isclose(high-low, width, abs_tol=1e-14),
                f"Invalid interval for {key}")
        require(0 <= delta == min(width, shell, local), f"Invalid spatial bound for {key}")
        # This is a deterministic lower bound, not a measured test IoU.
        bound = low / (low + delta)
        require(math.isclose(iou, bound, rel_tol=1e-12), f"Invalid IoU bound for {key}")
        pair[r["axes"]] = (r["tree_digest"], delta, bound)

    require(Counter(key[0] for key in pairs) == {"causal": 8, "lard": 8, "shift": 8, "tless": 8},
            "Expected eight unmodified samples per benchmark")
    for key, pair in pairs.items():
        require(pair.keys() == {"none", "all"}, f"Incomplete pair for {key}")
        digest = pair["none"][0]
        require(len(digest) == 64 and digest == pair["all"][0], f"Partition mismatch for {key}")

    averages, counts = [], []
    for axes in ("none", "all"):
        averages.append(mean(p[axes][1] for p in pairs.values()))
        counts.append(sum(p[axes][2] >= 0.99 for p in pairs.values()))
    reduction = 100 * (1 - averages[1] / averages[0])
    print(f"Table XVI | mean upper bound (ppm), no clipping vs all axes: "
          f"{averages[0]*1e6:.2f} vs {averages[1]*1e6:.2f} ({reduction:.2f}% lower)")
    print(f"Table XVI | IoU lower bound >= 0.99: {counts[0]}/32 vs {counts[1]}/32")
    require(counts == [16, 31] and round(reduction, 2) == 63.19, "Table XVI differs")


def replay(stages, references):
    """Rebuild the 100 ms estimates from stage-level CPU clocks."""
    ref = {row['name']: float(row['ref_g']) for row in references}
    require(len(ref) == 64, "Expected 64 input references")
    elapsed, selected, last = defaultdict(int), {}, defaultdict(lambda: 512)
    for r in stages:
        stage = int(r['stage'])
        if stage == 0:  # Planar algorithms have no line budget.
            continue
        panel = "original" if r["layout"] == "natural" else "modified"
        key = panel, r['method'], r['name'], int(r['rep'])
        require(r['name'] in ref and key[-1] in {0, 1, 2}, f"Invalid trial {key}")
        require(stage == 2 * last[key] and int(r["cpu_ns"]) > 0, f"Invalid stage for {key}")
        last[key] = stage
        elapsed[key] += int(r['cpu_ns'])
        require(elapsed[key] == int(r["cumulative_ns"]), f"Clock mismatch for {key}")
        if elapsed[key] <= 100_000_000:
            selected[key] = 100 * abs(float(r['estimate']) - ref[r['name']])
    require(len(selected) == len(elapsed) == 64 * 3 * 6, "Missing or extra trial")
    errors = defaultdict(list)
    for (panel, method, name, rep), error in selected.items():
        errors[panel, method].append(error)
    require(len(errors) == 12 and all(len(v) == 96 for v in errors.values()),
            "Expected 96 runs of each method per panel")
    return {key: mean(values) for key, values in errors.items()}


def check_volume(records, recomputed):
    methods = {"ALS", "Global Sobol", "Grid sections", "Darts", "Lattice", "MISER"}
    for panel, expected in (("original", 73.9), ("modified", 69.8)):
        errors = {}
        for r in records:
            if (r["mode"], r["budget"], r["dataset"], r["panel"]) != ("cpu_ms", "100", "ALL", panel):
                continue
            method = r["method"]
            require(method not in errors, f"Duplicate estimate for {panel} {method}")
            require(r["n"] == r["returns"] == "96", f"Incomplete runs for {panel} {method}")
            mae = float(r["mae_pp"])
            require(0 < mae <= 100, f"Invalid MAE for {panel} {method}")
            require(math.isclose(mae, recomputed[panel, method], rel_tol=1e-11),
                    f"Stage replay failed for {panel} {method}")
            errors[method] = mae
        require(errors.keys() == methods, f"Unexpected estimator list for {panel}")
        require(errors["Global Sobol"] == min(errors[m] for m in methods - {"ALS"}),
                f"Unexpected best comparator for {panel}")
        ratio = 100 * (1 - errors["ALS"] / errors["Global Sobol"])
        print(f"Table XII | {panel}, 100 ms CPU, MAE (percentage points), "
              f"Global Sobol vs ALS: {errors['Global Sobol']:.6f} vs {errors['ALS']:.6f} "
              f"({ratio:.1f}% lower)")
        require(round(ratio, 1) == expected, f"Table XII differs for {panel}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="root of the full experiment archive")
    source = parser.parse_args().source
    if source is None:
        source = Path(__file__).resolve().parents[1]
        folder = source / "results"
        bounds, volume = folder / "bounds.csv", folder / "volume.csv"
    else:
        bounds = source / "study/bounds/results/per_map.csv"
        folder = source / "extras/volume/results"
        volume = folder / "summary.csv"
    check_maps(rows(bounds))
    replayed = replay(rows(folder / "stages.csv"), rows(source / "study/references.csv"))
    check_volume(rows(volume), replayed)


if __name__ == "__main__":
    main()
