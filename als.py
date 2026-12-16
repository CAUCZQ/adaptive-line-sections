"""Convenience interface to the paper's ALS and 16-bit coverage map."""

from pathlib import Path
import sys

import numpy as np

# The archived research modules use absolute imports relative to their own root.
_PAPER = Path(__file__).resolve().parent / "study" / "Matrix" / "Paper"
if not __debug__:
    raise RuntimeError("The research implementation requires assertions. Run without -O.")
for _name in ("methods", "als_odd", "cert_bound"):
    if _name in sys.modules:
        _source = getattr(sys.modules[_name], "__file__", None)
        if not _source or _PAPER not in Path(_source).resolve().parents:
            raise ImportError(f"Conflicting module {_name!r}. Use a fresh Python process.")
sys.path.insert(0, str(_PAPER))
try:
    from als_odd import Diagnostic, Domain
    from cert_bound import bound
finally:
    sys.path.pop(0)

__all__ = ["ALS"]


def _integer(value, name, minimum, maximum):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or not minimum <= value <= maximum):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return int(value)


class ALS:
    """Assess coverage for one class in a normalized 2D or 4D domain.

    A gap at q means that fewer than k records lie within distance rho of q.
    Each row contributes one observation. Optional boxes have shape (R, 2, d)
    with disjoint interiors. The default domain is the unit cube. Specify
    period-one coordinates by zero-based axis indices in periodic.
    """

    def __init__(self, records, *, k, rho, boxes=None, periodic=(), nodes=2047):
        x = np.asarray(records, dtype=float)
        if x.ndim != 2 or x.shape[1] not in (2, 4):
            raise ValueError("Expected an (n, 2) or (n, 4) array of observations")
        d = x.shape[1]
        axes = tuple(_integer(j, "periodic axis", 0, d - 1) for j in periodic)
        if len(set(axes)) > 3:
            raise ValueError("The 16-bit map supports at most three periodic axes")
        if boxes is None:
            domain = Domain.unit(d, axes)
        else:
            roots = np.array(boxes, dtype=float, copy=True)
            if (roots.ndim != 3 or roots.shape[1:] != (2, d)
                    or not np.all((roots >= 0) & (roots <= 1))):
                raise ValueError("Expected normalized boxes of shape (R, 2, d)")
            domain = Domain(roots, axes)
        if not np.all(domain.mass > 0):
            raise ValueError("Every box must have positive representable volume")
        if not np.isfinite(x).all() or not domain.contains(x).all():
            raise ValueError("Records must be finite and inside the domain")
        k = _integer(k, "k", 1, 2**31 - 1)
        nodes = _integer(nodes, "nodes", len(domain.boxes), 2**31 - 1)
        rho = float(rho)
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError("rho must be positive and finite")
        self._audit = Diagnostic(x, domain, k, rho, nodes)

    def bounds(self):
        """Return geometric lower and upper bounds on the uncovered fraction."""
        return float(self._audit.lower), float(self._audit.upper)

    def estimate(self, lines=16384, seed=42):
        """Estimate the uncovered fraction by randomized Sobol' line integration."""
        a = self._audit
        lines = _integer(lines, "lines", max(1, len(a.strips.tight)), 2**30)
        seed = _integer(seed, "seed", 0, 2**31 - 1)
        if a.width == 0:
            return float(a.lower)
        return float(a.integrate(lines, seed))

    def predict(self, points, verify=False):
        """Return a Boolean gap label per query. True means insufficient support.

        With verify=True, ambiguous decisions fall back to the original records.
        """
        return self._audit.predict(points, verify=verify)

    def spatial_error(self):
        """Return bounds for the fixed 16-bit map under the paper's assumptions.

        delta bounds the misclassified fraction of the domain. iou_lower bounds
        the overlap with the true gap set from below. Neither bounds the error
        of the randomized line integral returned by estimate().
        """
        a = self._audit
        encoded = a.compiled if a.compiled is not None else a.compile()
        result = bound(a.strips.model, a.domain, a.lower, a.upper, encoded)
        return {key: float(result[key]) for key in ("delta", "iou_lower")}

    def witnesses(self):
        """Return confirmed gap boxes with centers and counts, largest first."""
        return self._audit.witnesses()
