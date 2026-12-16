"""Check the bundled independent rerun, without requiring machine-specific timings."""
import argparse
import math
from pathlib import Path
from verify_results import rows, require, replay

ROOT = Path(__file__).resolve().parents[1]


def maps(path):
    records = rows(path)
    indexed = {(r["name"], r["axes"]): r for r in records}
    require(len(records) == len(indexed) == 192, "Expected 64 inputs by three settings")
    return indexed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    default = ROOT / 'results/local-rerun'
    cli.add_argument('--maps', type=Path, default=default)
    cli.add_argument('--volume', type=Path, default=default)
    args = cli.parse_args()
    a = maps(ROOT/'results/bounds.csv')
    b = maps(args.maps/'per_map.csv')
    require(a.keys() == b.keys(), "Map names differ")
    for key, x in a.items():
        y = b[key]
        for field in ('tree_digest', 'nodes', 'k', 'qseed', 'tp', 'fp', 'fn', 'tn'):
            require(x[field] == y[field], f"{key} differs in {field}")
        for field in ('lower', 'upper', 'W', 'delta', 'iou_lower'):
            require(math.isclose(float(x[field]), float(y[field]), rel_tol=1e-11,
                                 abs_tol=1e-15), f"{key} differs in {field}")
    print("192 maps match the stored partitions, bounds and confusion counts.")
    errors = replay(rows(args.volume/'stages.csv'), rows(ROOT/'study/references.csv'))
    summary = rows(args.volume/'summary.csv')
    for p in ('original', 'modified'):
        scores = {r['method']: float(r['mae_pp']) for r in summary
                  if (r['mode'], r['budget'], r['panel'], r['dataset']) == ('cpu_ms', '100', p, 'ALL')}
        require(len(scores) == 6, "Expected six methods")
        for method, value in scores.items():
            require(math.isclose(value, errors[p, method], rel_tol=1e-11), "Replay mismatch")
        reduction = 100 * (1 - scores['ALS'] / scores['Global Sobol'])
        print(f"Rerun | {p} | 100 ms | MAE reduction against Global Sobol: {reduction:.2f}%")


if __name__ == '__main__':
    main()
