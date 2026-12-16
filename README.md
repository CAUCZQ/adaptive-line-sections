# Adaptive Line Sections (ALS)

[中文说明](docs/README.zh-CN.md) · [Reproduce the experiments](docs/reproduction.md) · [Method and dataset references](docs/sources.csv)

ALS identifies operating conditions that have too few nearby observations and estimates the fraction of an operational design domain (ODD) that they occupy. The input is a set of normalized scene parameters. No trained classifier or image files are needed.

![The same eight observations and spatial partition before and after line-section clipping. The unresolved area drops from 55.5 percent to 19.9 percent.](docs/clipping.png)

In this synthetic example, each disk represents the neighborhood of one observation. A single observation suffices for coverage. ALS uses bounds on observation counts across parallel lines to classify parts of each box without subdividing it again. Only the gray regions require further integration.

## Quick start

Use Linux or WSL2, Python 3.12 and a C++17 compiler. Run from a writable checkout. The first call builds the native libraries with g++.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

```python
from als import ALS

model = ALS([[0.5, 0.5]], k=1, rho=0.25, nodes=127)
print(model.predict([[0.5, 0.5], [0.0, 0.0]], verify=True))  # [False  True]
print(model.bounds())                     # geometric interval for the gap fraction
print(model.estimate(lines=4096, seed=42)) # about 0.80367
print(model.spatial_error())               # upper bound on map error and lower bound on IoU
print(model.witnesses()[0])                # largest confirmed gap box in this example
```

The example has a known answer. A disk of radius 1/4 lies inside the unit square, leaving an uncovered fraction of 1 − π/16 ≈ 0.80365046.

## What the outputs mean

A query is a gap if fewer than `k` rows lie within distance `rho`, including points exactly on the radius. Duplicate observations count separately. Set `periodic=(0,)` for a first coordinate with unit period. The public interface supports two or four dimensions, up to three periodic axes and a union of normalized axis-aligned boxes with disjoint interiors. Each box is a pair of lower and upper coordinate vectors.

| Call | Interpretation |
| --- | --- |
| `predict(q)` | A Boolean gap label for each row of q using the 16-bit map. True means a gap. |
| `predict(q, verify=True)` | Recheck numerically ambiguous decisions using the original observations. |
| `witnesses()` | Confirmed gap boxes, their centers and local counts. The list may be empty. |
| `bounds()` | Lower and upper bounds on the uncovered fraction, using normalized volume. |
| `estimate(lines, seed)` | Confirmed gap volume plus a randomized Sobol’ line integral over the remaining regions. Use at least one line per unresolved leaf. |
| `spatial_error()` | `delta` bounds the fraction mislabeled by the fixed map. `iou_lower` bounds its intersection over union with the true gap set from below. |

The map bounds assume correct regional classifications, complete accounting of candidate observations and periodic copies, and valid numerical error bounds. The randomized integral has its own error. A small volume bound can still allow a small gap to be missed entirely. The method assesses data coverage under the chosen coordinates and thresholds. Detector accuracy and operational safety require separate evaluation.

## Check the reported results

The following commands use the Python standard library and the included measurements. They work offline, without downloading benchmark data.

```bash
python scripts/verify_results.py
python scripts/check_rerun.py
```

The first command replays the original CPU budgets from individual stages. It also checks matching partition hashes and recomputes the spatial error bounds from their components. The second checks a separate local rerun. The two sets of timing records are kept apart.

| Question | Comparison in the manuscript | Recorded result |
| --- | --- | --- |
| How accurately is gap volume estimated? | Table XII, ALS vs. full-domain randomized Sobol’ line integration at 100 ms of CPU time | MAE decreased by 73.9% on original inputs and 69.8% on controlled modifications. |
| How much does clipping tighten the map bound? | Table XVI, with and without clipping on identical 2,047-node partitions of 32 original inputs | The mean upper bound fell from 352.44 to 129.73 parts per million, a 63.19% reduction. |
| How often does the bound establish IoU ≥ 0.99? | Same ablation and 16-bit coefficient precision | The count rose from 16 to 31 maps out of 32. |

Time-limited results depend on the machine. At the same number of lines the experiment did not establish a significant MAE difference between ALS and full-domain randomized Sobol’ integration. The IoU counts describe a theoretical lower bound.

## Repository guide

- [als.py](als.py) exposes the public API. [example.py](example.py) is a self-contained numerical check.
- [The research implementation](study/Matrix/Paper/als_odd.py) combines adaptive subdivision, [clipping](study/Matrix/Paper/methods/peel.cpp), [integration](study/Matrix/Paper/methods/residual.cpp) and [map error bounds](study/Matrix/Paper/cert_bound.py).
- [Volume experiment](extras/volume/protocol.md) and [spatial error ablation](study/bounds/protocol.md) describe the two experiments included here. The directories preserve the research code's import structure.
- [Reproduction guide](docs/reproduction.md) gives dataset preparation, full measurement and scoring commands. [Archived measurements](results/) include both panels and paired comparisons.

## Citation and license

This repository accompanies *Data Completeness Assessment for Model Training: The Adaptive Line Sections Method for Operational Design Domains*. When reporting results, identify the commit, the coverage criterion and the computational budget. The dataset and comparator references are in [sources.csv](docs/sources.csv).

The original ALS code is distributed under the [GNU General Public License, version 3 only](LICENSE) (SPDX identifier `GPL-3.0-only`). Third-party datasets and libraries retain their own terms. The repository contains no benchmark imagery or raw annotation archives.
