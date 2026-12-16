# Reproducing the two main experiments

Run all commands from the repository root on Linux x86-64 with Python 3.12, g++ and a writable checkout. Keep Python assertions enabled. On Windows, use WSL2. The scripts record process CPU time, so background load, compiler flags and hardware can affect the last stage completed before the deadline.

## 1. Check the stored records offline

```bash
python scripts/verify_results.py
python scripts/check_rerun.py
```

[Tables XII and XVI](../README.md#check-the-reported-results) use the original measurement records in [results](../results/). Stage times are in nanoseconds. Each run takes the last completed stage whose cumulative CPU time is at most 100,000,000 ns. [references.csv](../study/references.csv) holds the reference uncovered fractions and numerical interval half-widths in percentage points. Two-dimensional references use analytic integration, and four-dimensional references use independent randomized line integrals. MAE is reported in percentage points. A relative reduction of 73.9% means 100 times one minus the ratio of the two MAEs.

The [separate rerun](../results/local-rerun/) used the same inputs, two workers for the volume experiment and one numerical thread per worker. Its 192 maps agreed on the initial tree digest, geometric limits, map bounds and query confusion counts. Its time-limited MAE reductions were 84.40% and 78.41%. Keep this evidence separate from the paper values of 73.9% and 69.8%. Both runs include every input.

## 2. Prepare the inputs for fresh measurements

Activate the environment from the [quick start](../README.md#quick-start).

```bash
python -m pip install -r requirements-experiments.txt
```

Each task in [tasks.json](../study/tasks.json) specifies 96 observations by zero-based row indices, the admissible boxes, periodic axes, k and radius. The four datasets each contribute eight original inputs. Two modifications of each of the first four inputs per dataset give 32 additional inputs paired by 16 source blocks. Repetitions on the same input do not increase the number of independent observations. The inputs use k = 4. Radius calibration is specific to this study.

| Dataset | Records | Coordinates | Metadata source |
| --- | ---: | --- | --- |
| LARD V2 | 13,071 | Distance, lateral and vertical angles, roll | [DEEL-AI](https://huggingface.co/datasets/DEEL-AI/LARD_V2) |
| Causal3DIdent | 252,000 | Position in three dimensions and light angle | [Zenodo](https://zenodo.org/records/4784282) |
| SHIFT | 48,569 | Depth and horizontal bearing | [Project](https://github.com/SysCV/shift-dev) and [annotation mirror](https://huggingface.co/datasets/KevinConnorLee/SHIFT) |
| T-LESS | 37,566 | Azimuth and vertical viewing direction | [BOP](https://huggingface.co/datasets/bop-benchmark/tless) |

Review the providers' terms and obtain authorized access before downloading. The training annotations are fetched separately. Only hashes, transformation code, index selections and computed results are included here. The [data cards](../study/Matrix/Paper/data/real/) identify the source revisions. The [LARD license notice](../study/Matrix/Paper/data_import/LARD_LICENSE.txt) is retained with the loader.

The download is optional. The SHIFT annotation alone is about 6.5 GB. The pinned archive layouts require HTTP range requests. The loader verifies source hashes and stops if the upstream bytes change. Use a new working directory and keep the original hash checks intact.

```bash
P=study/Matrix/Paper
python "$P/data_import/fetch.py" all work/download --jobs 3
cp work/download/rebuilt/*.npz "$P/data/real/"
python "$P/data_import/verify.py"
```

To use a single dataset, substitute `lard`, `causal`, `shift` or `tless` for `all` and pass the same name to the verification command. Full measurements require all four. The Python API and local tests need none of them.

## 3. Rerun the fixed-partition comparison

```bash
python study/bounds/run.py --out fresh
python study/bounds/summary.py --out fresh
```

The output is under `study/bounds/fresh/`. The [protocol](../study/bounds/protocol.md) fixes the 2,047-node tree and 16-bit encoding. Compare zero, one and all clipping directions. The command computes new masks, timings, paired comparisons and map bounds. The paired summary checks all three repeated builds and the 131,072 probe labels per map. The public summary script omits historical timing comparisons to other development versions.

## 4. Rerun the volume comparison

```bash
python extras/volume/run.py --study study --out extras/volume/fresh --workers 2
python extras/volume/score.py --study study --out extras/volume/fresh
python extras/volume/verify.py --study study --out extras/volume/fresh
```

The [volume protocol](../extras/volume/protocol.md) covers six line estimators, three repetitions and separate planar checks. Scoring verifies the manifest before using references. Keep the full output directory. Choose fresh output paths for subsequent runs. The short option `--smoke` tests execution on four inputs and produces no reportable timing comparison.

To compare fresh results with the archived maps and independently replay the 100 ms stage choices, run the command below. It expects all six estimators to return on all inputs. A machine that misses this deadline should report the missing returns separately.

```bash
python scripts/check_rerun.py --maps study/bounds/fresh --volume extras/volume/fresh
```

## 5. Rebuild the illustration

Install Matplotlib 3.10.8 in the active environment and run `python scripts/illustrate.py`. The synthetic figure uses the same spatial tree before and after clipping. The unresolved percentages come from the continuous region volumes. Shading uses a 512 by 512 display grid.
