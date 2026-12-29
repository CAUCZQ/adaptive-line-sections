# Data and provenance

The files `lard.npz`, `causal.npz` and `tless.npz` contain `x` (normalized binary64 coordinates) and `cls` (class identity). No image data are included. Row indices are zero-based. The full pool is distinct from each 96-observation input selected for a given class.

| Dataset | Eligible rows | Coordinates in array order | Distribution |
|---|---:|---|---|
| LARD V2 | 13,071 | approach distance, lateral angle, vertical angle, roll | coordinates and classes |
| Causal3DIdent v2 | 252,000 | object x, y, z, spotlight angle | coordinates and classes |
| T-LESS | 37,566 | periodic azimuth, normalized vertical direction | coordinates and classes |
| SHIFT | 48,569 | object depth, horizontal bearing | index and local conversion |

- `tasks.json` contains 64 fixed inputs, eight original and eight revised per benchmark. Each entry records the domain, periodic axes, threshold, sample indices and base name. A revised input may share a base with another revision.
- `revisions.json` describes 384 separate comparisons from 16 bases. Each input gives the old and new row indices. Join the two sets by row identity, even where two observations have identical coordinates.
- `manifest.json` gives provider versions, source hashes, processing counts and SHA-256 of `x` in C order, little-endian binary64. `python check_data.py` verifies the available pools. `python check_data.py --require-shift` requires all four.
- See [citations.csv](citations.csv) for the source authors and publications. The distributed arrays are modified extracts. The original providers do not endorse these selections. The code license does not replace their terms.

## Sources and transformations

**[LARD V2](https://huggingface.co/datasets/DEEL-AI/LARD_V2)**, DEEL-AI and the LARD authors. [MIT license supplied with the source](LARD_LICENSE.txt). The extractor filters the five training CSVs by admissible pose and retains one runway observation per scene frame. It converts nautical miles to meters, reverses the sign of the vertical angle, and rescales distance and the three angles. The roll domain depends on distance.

**[Causal3DIdent v2](https://doi.org/10.5281/zenodo.4784282)**, J. von Kügelgen and coauthors. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected zero-based raw latent columns 0, 1, 2 and 6 of the seven training classes and mapped each value from [-1,1] to [0,1]. The light moves on a semicircle, so the endpoints of its range remain distinct.

**[T-LESS](https://huggingface.co/datasets/bop-benchmark/tless)**, T. Hodaň and coauthors, BOP PrimeSense training release. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Camera centers are computed as minus the transpose of the pose rotation times its translation. The first coordinate is azimuth in turns, modulo one. The second is half of one plus the vertical component of the unit direction. The prescribed upper hemisphere filter excludes 18 views of object 19.

The conversion for these datasets can be repeated in a separate directory with `python tools/prepare.py DATASET SOURCE --out local`. Use dataset keys `lard`, `causal` or `tless` and the corresponding source folder containing the training CSVs, `trainset/` or `train_primesense/`. The converter can also retain extra provenance columns in local files.

## Prepare SHIFT locally

SHIFT is credited to T. Sun and coauthors, ETH VIS Group, 2022. Review the [provider's terms](https://github.com/SysCV/shift-dev) before accessing the data. The preprocessing uses the [pinned front-camera training annotations](https://huggingface.co/datasets/KevinConnorLee/SHIFT/tree/443326746aa5da4daea2d933033adc50c75b7e7e/discrete/videos/train/front). The following command reads a local, authorized copy. Pass byte parts in order if the JSON is split.

```bash
python tools/shift.py /path/to/seq.csv /path/to/det_3d.json --out data
python check_data.py --require-shift
```

The converter checks source hashes and the 3,000 sequence IDs. It filters car and pedestrian tracks to 5–50 m depth and ±36° bearing, retains one eligible frame per track using a deterministic ranking, and normalizes both coordinates. It reads annotations only. Local SHIFT arrays and reports are excluded from version control.
