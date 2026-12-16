"""Run from the checkout with python example.py. No benchmark data are needed."""

import json
import math

from als import ALS


def main():
    # One observation covers a disk entirely inside the unit square.
    radius = 0.25
    model = ALS([[0.5, 0.5]], k=1, rho=radius, nodes=127)
    queries = [[0.5, 0.5], [0.0, 0.0]]
    labels = model.predict(queries, verify=True).tolist()
    lower, upper = model.bounds()
    truth = 1 - math.pi * radius**2
    estimate = model.estimate(lines=4096, seed=42)
    errors = model.spatial_error()

    assert labels == [False, True]
    assert lower <= truth <= upper
    assert lower <= estimate <= upper
    assert 0 <= errors["delta"] <= upper - lower
    assert 0 <= errors["iou_lower"] <= 1
    print(json.dumps({
        "queries": queries,
        "is_gap": labels,
        "uncovered_fraction": {
            "analytic": truth,
            "estimate": estimate,
            "lower": lower,
            "upper": upper,
        },
        "map_bounds": errors,
        "largest_confirmed_gap_box": model.witnesses()[0],
    }, indent=2))


if __name__ == "__main__":
    main()
