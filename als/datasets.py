"""Read normalized coordinates in provider row order, with integrity checks."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

_DEFAULT = Path(__file__).resolve().parents[1] / "data"


@lru_cache(maxsize=4)
def _pool(directory, dataset):
    spec = json.loads((_DEFAULT / 'manifest.json').read_text())[dataset]
    path = Path(directory) / (dataset + '.npz')
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. See data/README.md for the input preparation steps.")
    with np.load(path, allow_pickle=False) as data:
        x = np.ascontiguousarray(data["x"], dtype="<f8")
    if list(x.shape) != spec["shape"] or hashlib.sha256(x.tobytes()).hexdigest() != spec["x_sha256"]:
        raise ValueError(f"Unexpected coordinates or row order in {path}")
    x.flags.writeable = False
    return x


def _select(filename, name):
    for entry in json.loads((_DEFAULT / filename).read_text()):
        if entry["name"] == name:
            return entry
    raise KeyError(f"Unknown case {name!r}. See data/{filename}")


def _config(t):
    return {key: t[key] for key in ("boxes", "periodic", "rho", "k")}


def load_case(name, directory=_DEFAULT):
    """Return (records, ALS keyword arguments) for one frozen input."""
    t = _select("tasks.json", name)
    return _pool(directory, t["dataset"])[t["rows"]], _config(t)


def load_revision(name, directory=_DEFAULT):
    """Return (coordinates, membership, settings) for one paired input.

    Codes 0, 1 and 2 denote retained, removed and added records.
    """
    t = _select("revisions.json", name)
    before, after = set(t["base_rows"]), set(t["rows"])
    ids = sorted(before | after)
    both = before & after
    membership = np.array([0 if i in both else 1 if i in before else 2 for i in ids], dtype=np.int32)
    return _pool(directory, t["dataset"])[ids], membership, _config(t)
