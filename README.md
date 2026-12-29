# Adaptive Line Sections

[中文说明](docs/README.zh-CN.md) · [Dataset sources and terms](data/README.md) · [GPL-3.0-only](LICENSE)

Adaptive Line Sections (ALS) locates gaps in the coverage of a continuous parameter space. A point is uncovered if fewer than `k` observations lie within distance `rho`. ALS bounds counts over parallel line sections, clips regions that can already be classified, and integrates over the remaining regions. The same criterion can detect coverage lost between two versions of a dataset.

## Run an example

Use a writable checkout on 64-bit Linux or WSL2, Python 3.12 and a C++17 compiler with 128-bit integer support. The reference environment uses GCC 14. Python compiles the native modules on first use. Keep Python assertions enabled.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
python run_case.py tless_15_00_natural
python run_case.py causal_0_00_axis_5_replace --revision
python -m unittest discover -s tests -v
python check_data.py
```

The first example compares a single disk with its analytic area. The other examples read observed coordinates and print JSON. No trained model, GPU or image download is needed for these examples.

## Assess a dataset

```python
from als import ALS, load_case

x, settings = load_case("tless_15_00_natural")
model = ALS(x, **settings, nodes=2047, bits=16)
print(model.bounds())                # lower and upper uncovered fractions
print(model.estimate(lines=16384, seed=42))
print(model.witnesses()[:1])         # a confirmed gap box and an interior point
print(model.predict(x[:3]))          # True means insufficient support
print(model.predict(x[:3], verify=True))
print(model.spatial_error())         # conditional error bound for this representation
print(model.audit()["delta_hi"])     # independent outward-rounded calculation
```

For your own data, pass a finite array of shape `(n,2)` or `(n,4)` in the unit cube. Each row counts once. The distance is Euclidean in normalized coordinates. `periodic=(0,)` gives the first coordinate period one. Optional `boxes` have shape `(R,2,d)`, with a lower corner followed by an upper corner and pairwise disjoint interiors. Fractions use uniform volume on their union. Set the scale, domain, radius and minimum count for the application before fitting.

- `nodes` counts all tree nodes, including roots. `bits` selects 16- or 32-bit local coefficients. The number of integration lines must cover the unresolved leaves.
- The default prediction uses the stored representation. Verification can consult the original observations for ambiguous points. Witness boxes are subsets of the gaps. Several boxes may belong to one connected gap.
- `spatial_error()` bounds the misclassified fraction of a fixed representation under the geometric and numerical assumptions described in [the method notes](docs/method.md). This quantity differs from the error of the randomized volume estimate.

## Compare two versions

```python
from als import CoverageLoss, load_revision

x, membership, settings = load_revision("causal_0_00_axis_5_replace")
loss = CoverageLoss(x, membership, **settings)
print(loss.bounds())                      # two exact rational endpoints
print(loss.predict(x[:3], verify=False))  # -1 unresolved, 0 no loss, 1 loss
print(loss.predict(x[:3]))                # verify unresolved queries
```

Use one row per observation identity in the union of both versions. Membership codes are 0 for retained, 1 for removed and 2 for added. The shared count is used in both coverage decisions. Keep the domain and threshold fixed across versions.

## Inputs and licensing

The public data directory includes three normalized coordinate pools, the row selections for all four benchmarks and the local SHIFT preparation script. See [data/README.md](data/README.md) for provenance, transformations and licensing. This repository contains the ALS implementation and input data with examples and checks. Experimental comparison code and manuscript results are kept separately.

Code is licensed under GPL-3.0-only. Dataset licenses and attribution requirements are independent of the code license.
