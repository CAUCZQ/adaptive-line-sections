"""Bounds and queries on coverage lost after a revision."""
from fractions import Fraction

import numpy as np

from .change import Change
from .domain import Domain


class CoverageLoss:
    """At each point, test whether coverage falls from at least k to below k.

    Supply the union of the records, with one code per record. 0 = retained,
    1 = removed, 2 = added. Duplicate observations must keep separate identities.
    The domain and coverage criterion are fixed across the two versions.
    """
    def __init__(self, records, membership, *, k, rho, boxes=None, periodic=(), nodes=2047):
        x = np.ascontiguousarray(records, dtype=float)
        g = np.asarray(membership)
        if x.ndim != 2 or x.shape[1] not in (2, 4) or not 0 < len(x) < 2**28:
            raise ValueError("Expected nonempty (n, 2) or (n, 4) coordinates")
        if g.shape != (len(x),) or not np.isin(g, (0, 1, 2)).all():
            raise ValueError("One membership code (0, 1 or 2) per observation is required")
        d = x.shape[1]
        axes = tuple(periodic)
        if any(isinstance(i, bool) or not isinstance(i,(int,np.integer)) or not 0 <= i < d for i in axes):
            raise ValueError("Invalid periodic axis")
        domain = Domain.unit(d, axes) if boxes is None else Domain(np.array(boxes, float, copy=True), axes)
        if domain.d != d or np.any(domain.boxes < 0) or np.any(domain.boxes > 1) or not domain.contains(x).all():
            raise ValueError("Coordinates must lie inside normalized boxes")
        if not np.array_equal(np.ldexp(np.ldexp(domain.boxes,58).astype('i8').astype(float),-58),domain.boxes):
            raise ValueError("Revision root endpoints must be multiples of 2**-58")
        if not (np.isfinite(rho) and 0 < rho <= 2):
            raise ValueError("Expected 0 < rho <= 2")
        for n, low, high in [(k, 1, 2**28-1), (nodes,len(domain.boxes),4194303)]:
            if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or not low <= n <= high:
                raise ValueError(f"An integer in [{low}, {high}] is required")
        self._model = Change(x.copy(), g.copy(), domain, int(k), float(rho), int(nodes), 3)

    def bounds(self):
        """Exact rational pair for the volume fraction of the newly uncovered region."""
        low, high = self._model.ints[3]
        return Fraction(low, self._model.den), Fraction(high, self._model.den)

    def predict(self, points, verify=True):
        """Return 1 for loss, 0 for no loss, and -1 for unresolved if verify=False."""
        q = np.asarray(points, dtype=float)
        if q.ndim != 2 or q.shape[1] != self._model.D.d or not self._model.D.contains(q).all():
            raise ValueError("Expected query points in the specified domain")
        return self._model.predict(q, back=verify)
