"""Independent baseline implementations for the ALS evaluation.

The inter-method contract is documented in BASELINES.md. All models use True
for a gap. Points supplied to predict/certify must belong to the legal domain.
"""
from __future__ import annotations

import heapq
import math
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.stats import qmc
from sklearn.tree import DecisionTreeClassifier


class _Map:
    ghat = lower = upper = None

    def certify(self, q):
        return np.full(len(q), -1, dtype=np.int8)


class _Constant(_Map):
    def __init__(self, method):
        if method in ("M3", "M4"):
            self.lower = self.upper = self.ghat = 1.
        self.stats = dict(shortcut="N<k")

    def certify(self, q):
        if self.lower is not None:
            return np.ones(len(q), np.int8)
        return super().certify(q)

    def predict(self, q):
        return np.ones(len(q), bool)


class _Exact(_Map):
    def __init__(self, x, dom, k, rho):
        self.tree, self.k, self.rho = dom.tree(x), k, rho
        self.stats = dict(indexed=len(x))

    def predict(self, q):
        return self.tree.query(q, k=[self.k], workers=1)[0][:, 0] > self.rho


class _SobolNN(_Map):
    def __init__(self, x, dom, k, rho, budget, seed):
        z = dom.sample(budget, seed)
        self.y = dom.dk(x, z, k) > rho
        self.index = dom.tree(z)
        self.stats = dict(anchors=budget)

    def predict(self, q):
        return self.y[self.index.query(q, workers=1)[1]]


def _iid(dom, n, rng):
    boxes = dom.boxes[rng.choice(len(dom.boxes), n, p=dom.mass / dom.volume)]
    return rng.uniform(boxes[:, 0], boxes[:, 1])


def _embed(x, periodic):
    """Embed circles with unit infinitesimal length scale."""
    x = np.asarray(x, dtype=float)
    if not periodic:
        return x
    z = x.copy()
    a = 2 * np.pi * (x[:, periodic] % 1.)
    z[:, periodic] = np.sin(a) / (2*np.pi)
    return np.column_stack((z, np.cos(a) / (2*np.pi)))


class _Uncovered(_Map):
    def __init__(self, index, dom, k, rho, n, rng):
        z = _iid(dom, n, rng)
        y = index.query(z, k=[k], workers=1)[0][:, 0] > rho
        self.periodic = dom.periodic
        self.model = DecisionTreeClassifier(criterion="entropy",
                                            random_state=int(rng.integers(2**31)))
        self.model.fit(_embed(z, self.periodic), y)
        self.stats = dict(anchors=n, leaves=int(self.model.get_n_leaves()))

    def predict(self, q):
        if len(q) == 0:
            return np.empty(0, bool)
        return self.model.predict(_embed(q, self.periodic)).astype(bool, copy=False)


def fit_m2_exp(x, dom, k, rho, seed, start=1024, cap=2**20,
               eps=.01, audit=32768):
    """Algorithm 2 doubling (Asudeh et al. 2021) with a validation budget.

    The independent stopping sample is internal. It never supplies reportable
    blind test statistics. Anchor sets are redrawn at every size.
    """
    if not (0 < start <= cap and 0 <= eps <= 1 and audit > 0):
        raise ValueError("invalid stopping budget")
    rng = np.random.default_rng(seed)
    index = dom.tree(x)
    valid = _iid(dom, audit, rng)
    y = index.query(valid, k=[k], workers=1)[0][:, 0] > rho
    history = []
    n = start
    while True:
        model = _Uncovered(index, dom, k, rho, n, rng)
        err = float(np.mean(model.predict(valid) != y))
        history.append(dict(n=n, err=err))
        if err <= eps or n >= cap:
            model.stats.update(iterations=history, met_eps=err <= eps,
                               validation=audit, eps=eps, cap=cap,
                               total_anchors=sum(row["n"] for row in history))
            return model
        n = min(2*n, cap)


def fit(method, x, dom, k, rho, budget, seed):
    """Construct a serializable model. Numeric integration is external."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != dom.d or not np.isfinite(x).all():
        raise ValueError("x should have shape (n, d) and finite values")
    if method not in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "exact"):
        raise ValueError(f"unknown method {method!r}")
    if k < 1 or rho < 0 or not np.isfinite(rho):
        raise ValueError("invalid support rule")
    if method != "exact" and (int(budget) != budget or budget < 1):
        raise ValueError("budget must be a positive integer")
    if len(x) < k:
        return _Constant(method)
    if method == "exact":
        return _Exact(x, dom, k, rho)
    budget = int(budget)
    if method == "M1":
        return _SobolNN(x, dom, k, rho, budget, seed)
    if method == "M2":
        return _Uncovered(dom.tree(x), dom, k, rho, budget, np.random.default_rng(seed))
    if method in ("M3", "M4"):
        return _Boxes(method, x, dom, k, rho, budget)
    if method in ("M5", "M6"):
        return _fit_gp(method, x, dom, k, rho, budget, seed)
    return _Lines(x, dom, k, rho, budget, seed)


def _classify_boxes(method, dom, index, x, k, rho, lo, hi):
    center = .5 * (lo + hi)
    half = .5 * (hi - lo)
    f = index.query(center, k=[k], workers=1)[0][:, 0] - rho
    radius = np.linalg.norm(half, axis=1)
    # Roundoff guard on normalized coordinates. In ambiguous cases abstain.
    eps = 64 * np.finfo(float).eps * (1 + dom.d + abs(rho))
    cert = np.where(f > radius + eps, 1,
                    np.where(f < -radius - eps, 0, -1)).astype(np.int8)
    if method == "M4":
        # Lipschitz proofs are a cheap prefilter for the ball-box tests.
        undecided = np.flatnonzero(cert < 0)
        chunk = max(1, 131072 // len(x))
        for start in range(0, len(undecided), chunk):
            ids = undecided[start:start+chunk]
            near2 = np.zeros((len(ids), len(x)))
            far2 = np.zeros_like(near2)
            for j in range(dom.d):
                a = np.abs(center[ids, j, None] - x[:, j])
                b = half[ids, j, None]
                if j in dom.periodic:
                    a = np.minimum(a, 1-a)
                    far2 += np.minimum(a+b, .5)**2
                else:
                    far2 += (a+b)**2
                near2 += np.maximum(a-b, 0.)**2
            possible = np.count_nonzero(near2 <= (rho+eps)**2, axis=1)
            guaranteed = np.count_nonzero(far2 < max(0., rho-eps)**2, axis=1)
            cert[ids[possible < k]] = 1
            cert[ids[guaranteed >= k]] = 0
    return cert, f > 0


def _root_id(boxes, q):
    if len(boxes) == 1:
        return np.zeros(len(q), dtype=np.int32)
    rid = np.full(len(q), -1, np.int32)
    for i, (lo, hi) in enumerate(boxes):
        rid[(rid == -1) & np.all((q >= lo) & (q <= hi), axis=1)] = i
    if (rid < 0).any():
        raise ValueError("query outside domain")
    return rid


class _Boxes(_Map):
    """Best-first longest-side bisection, with batched equal-mass ties."""

    def __init__(self, method, x, dom, k, rho, budget):
        roots = len(dom.boxes)
        if budget < roots:
            raise ValueError("need at least one node per root")
        self.boxes = dom.boxes.copy()
        lo = np.empty((budget, dom.d))
        hi = np.empty_like(lo)
        lo[:roots], hi[:roots] = self.boxes[:, 0], self.boxes[:, 1]
        left = np.full(budget, -1, dtype=np.int32)
        axis = np.zeros(budget, np.int32)
        cut = np.zeros(budget, float)
        cert, pred = np.empty(budget, np.int8), np.empty(budget, bool)
        mass = np.empty(budget)
        mass[:roots] = dom.mass / dom.volume
        heap = []
        s, n = 0, roots
        index = dom.tree(x)
        bounds = [0., 1.]
        self.trace = []
        while True:
            cert[s:n], pred[s:n] = _classify_boxes(method, dom, index, x, k, rho,
                                                    lo[s:n], hi[s:n])
            bounds[0] += float(mass[s:n][cert[s:n] == 1].sum())
            bounds[1] -= float(mass[s:n][cert[s:n] == 0].sum())
            self.trace.append((n, bounds[0], bounds[1]))
            for u in (np.flatnonzero(cert[s:n] < 0) + s).tolist():
                heapq.heappush(heap, (-mass[u], u))
            if not heap or n + 2 > budget:
                break
            selected = []
            top = heap[0][0]
            # No child can outrank an unprocessed parent of equal mass.
            while heap and heap[0][0] == top and len(selected) < (budget-n)//2:
                selected.append(heapq.heappop(heap)[1])
            par = np.asarray(selected)
            a = np.argmax(hi[par] - lo[par], axis=1)
            m = (lo[par, a] + hi[par, a]) * .5
            if ((m <= lo[par, a]) | (m >= hi[par, a])).any():
                raise FloatingPointError("box resolution exhausted")
            L = np.arange(n, n + 2*len(par), 2)
            left[par], axis[par], cut[par] = L, a, m
            s, n = n, n + 2*len(par)
            both = np.repeat(par, 2)
            lo[s:n], hi[s:n] = lo[both], hi[both]
            hi[L, a], lo[L+1, a] = m, m
            mass[s:n] = .5 * mass[both]
        self.left, self.axis, self.cut, self.cert, self.pred = (
            v[:n].copy() for v in (left, axis, cut, cert, pred))
        leaf = self.left < 0
        self.lower = min(1., math.fsum(mass[:n][leaf & (self.cert == 1)]))
        self.upper = min(1., math.fsum(mass[:n][leaf & (self.cert != 0)]))
        self.ghat = min(1., math.fsum(mass[:n][leaf & self.pred]))
        self.stats = dict(nodes=n, leaves=int(leaf.sum()), center_queries=n)

    def _leaf(self, q):
        q = np.asarray(q, float)
        idx = _root_id(self.boxes, q)
        active = np.arange(len(q))
        while len(active):
            active = active[self.left[idx[active]] >= 0]
            node = idx[active]
            idx[active] = self.left[node] + (q[active, self.axis[node]] > self.cut[node])
        return idx

    def predict(self, q):
        return self.pred[self._leaf(q)]

    def certify(self, q):
        return self.cert[self._leaf(q)]


def _line(x, dom, j, z, rho, lo, hi):
    """Return starts and ends of individual closed intervals on one fiber.

    Each sample contributes at most once at a given position, including
    wrap-around and intervals spanning the full period.
    """
    h = dom.delta(x, z)
    h[:, j] = 0.
    r2 = rho*rho - np.einsum("ij,ij->i", h, h)
    use = r2 >= 0.
    a, r = x[use, j], np.sqrt(r2[use])
    if j in dom.periodic:
        full = r >= .5
        count = int(full.sum())
        a, r = a[~full] % 1., r[~full]
        a, r = np.concatenate((a-1, a, a+1)), np.tile(r, 3)
        starts = np.concatenate((a-r, np.full(count, lo)))
        ends = np.concatenate((a+r, np.full(count, hi)))
    else:
        starts, ends = a-r, a+r
    starts = np.maximum(starts, lo)
    ends = np.minimum(ends, hi)
    valid = starts <= ends
    return np.sort(starts[valid]), np.sort(ends[valid])


def _at(intervals, q, k):
    starts, ends = intervals
    return (np.searchsorted(starts, q, side="right")
            - np.searchsorted(ends, q, side="left")) < k


class _Lines(_Map):
    """Nonadaptive Sobol lines. In a union of boxes, vote within each root."""

    def __init__(self, x, dom, k, rho, budget, seed):
        if budget < len(dom.boxes):
            raise ValueError("need at least one line per root")
        self.boxes, self.k = dom.boxes.copy(), k
        nr, d = len(self.boxes), dom.d
        counts = np.full(nr, min(d, budget//nr))
        desired = (budget - int(counts.sum())) * dom.mass/dom.volume
        counts += np.floor(desired).astype(int)
        order = np.argsort(-(desired % 1), kind="stable")
        counts[order[:budget-int(counts.sum())]] += 1
        self.lines = []
        nint = 0
        rng = np.random.default_rng(seed)
        for (lo, hi), num in zip(self.boxes, counts):
            group = []
            for j in range(min(d, num)):
                n = (int(num) - 1 - j)//d + 1
                idx = [t for t in range(d) if t != j]
                u = qmc.Sobol(d, scramble=True, seed=int(rng.integers(2**31)))
                z = lo + u.random_base2((n-1).bit_length())[:n] * (hi-lo)
                periods = np.array([float(i in dom.periodic) for i in idx])
                tree = None
                if idx:
                    tree = cKDTree(z[:, idx], boxsize=periods if periods.any() else None)
                iv = [_line(x, dom, j, u, rho, lo[j], hi[j]) for u in z]
                nint += sum(len(v[0]) for v in iv)
                group.append((j, idx, tree, iv))
            self.lines.append(group)
        self.stats = dict(lines=int(counts.sum()), intervals=nint,
                          lines_per_root=counts.tolist())

    def predict(self, q):
        q = np.asarray(q, float)
        rid = _root_id(self.boxes, q)
        result = np.empty(len(q), bool)
        for i, group in enumerate(self.lines):
            sel = np.flatnonzero(rid == i)
            if not len(sel):
                continue
            p = q[sel]
            votes = np.zeros(len(sel), np.int32)
            nearest, best = np.full(len(sel), np.inf), np.zeros(len(sel), bool)
            for j, idx, tree, iv in group:
                if not idx:
                    vote = _at(iv[0], p[:, j], self.k)
                    dist = np.zeros(len(p))
                else:
                    dist, line = tree.query(p[:, idx], k=1, workers=1)
                    # Sort by line index so that endpoint tests are vectorized.
                    ix = np.argsort(line, kind="stable")
                    edges = np.r_[0, np.bincount(line, minlength=len(iv)).cumsum()]
                    vote = np.empty(len(sel), bool)
                    for a, intervals in enumerate(iv):
                        pos = ix[edges[a]:edges[a+1]]
                        vote[pos] = _at(intervals, p[pos, j], self.k)
                votes += vote
                update = dist < nearest
                best[update], nearest[update] = vote[update], dist[update]
            result[sel] = np.where(2*votes == len(group), best, 2*votes > len(group))
        return result


def _kernel(a, b, scale, matern):
    """RBF or Matérn 5/2 with unit marginal variance."""
    r = cdist(a, b, metric="sqeuclidean")
    if matern:
        r *= 5. / (scale*scale)
        p = 1 + r/3.
        np.sqrt(r, out=r)
        p += r
        r *= -1
        np.exp(r, out=r)
        return p*r
    r *= -.5/(scale*scale)
    return np.exp(r, out=r)


class _GP:
    def __init__(self, z, y, scale, matern):
        self.z, self.scale, self.matern = z, scale, matern
        K = _kernel(z, z, scale, matern)
        K.flat[::len(K)+1] += 1e-7
        self.L = cholesky(K, lower=True, check_finite=False)
        self.alpha = cho_solve((self.L, True), y, check_finite=False)

    def mean(self, q):
        return _kernel(q, self.z, self.scale, self.matern) @ self.alpha

    def posterior(self, q):
        K = _kernel(q, self.z, self.scale, self.matern)
        m = K @ self.alpha
        v = solve_triangular(self.L, K.T, lower=True, check_finite=False)
        return m, np.sqrt(np.maximum(0., 1 - np.einsum("ij,ij->j", v, v)))


class _GPMap(_Map):
    def __init__(self, dom, gp, regions, stats):
        self.dom, self.gp, self.regions, self.stats = dom, gp, regions, stats

    def predict(self, q):
        # TRLSE, Algorithm 1 and preceding paragraph. In overlaps choose
        # the smallest local posterior variance, with ties in region order.
        result = np.empty(len(q), bool)
        for a in range(0, len(q), 4096):
            z = np.asarray(q[a:a+4096], float)
            ze = _embed(z, self.dom.periodic)
            sub = result[a:a+len(z)]
            if not self.regions:
                sub[:] = self.gp.mean(ze) > 0
            else:
                memberships = np.array([
                    self.dom.delta(z, c).max(axis=1) <= .5 * length
                    for c, length, _ in self.regions])
                count = memberships.sum(axis=0)
                outside = count == 0
                if outside.any():
                    sub[outside] = self.gp.mean(ze[outside]) > 0
                best = np.full(len(z), np.inf)
                for inside, (_, _, gp) in zip(memberships, self.regions):
                    single = inside & (count == 1)
                    if single.any():
                        sub[single] = gp.mean(ze[single]) > 0
                    idx = np.flatnonzero(inside & (count > 1))
                    if idx.size:
                        mean, std = gp.posterior(ze[idx])
                        better = std < best[idx]
                        winner = idx[better]
                        best[winner] = std[better]
                        sub[winner] = mean[better] > 0
        return result


def _fit_gp(method, x, dom, k, rho, budget, seed):
    rng = np.random.default_rng(seed)
    candidates = max(1024, 4*budget)
    pool = dom.sample(candidates, int(rng.integers(2**31)))
    z = _embed(pool, dom.periodic)
    tree = dom.tree(x)
    scale = max(.75*rho, .04 * np.sqrt(dom.d))
    amplitude = max(.25*rho, .01)
    used = np.zeros(candidates, bool)
    chosen = np.empty(budget, int)
    y = np.empty(budget)
    observed = 0

    def observe(j):
        nonlocal observed
        if used[j]:
            raise RuntimeError("repeated acquisition")
        used[j] = True
        chosen[observed] = j
        y[observed] = (tree.query(pool[j], k=[k], workers=1)[0][0] - rho) / amplitude
        observed += 1

    stats = dict(candidates=candidates, queries=budget, length_scale=float(scale),
                 output_scale=amplitude, nugget=1e-7)
    if method == "M5":
        # Rank-one Gaussian conditioning on the candidate pool, without
        # materializing its full covariance matrix.
        mu, var = np.zeros(candidates), np.ones(candidates)
        F = np.empty((budget, candidates))
        for t in range(budget):
            score = np.sqrt(rng.chisquare(2) * var) - np.abs(mu)
            score[used] = -np.inf
            j = int(np.argmax(score))
            observe(j)
            v = _kernel(z[j:j+1], z, scale, False)[0]
            if t:
                v -= F[:t, j] @ F[:t]
            s = math.sqrt(var[j] + 1e-7)
            F[t] = v / s
            mu += F[t] * ((y[t] - mu[j]) / s)
            var = np.maximum(0., var - F[t]**2)
        stats.update(kernel="rbf", acquisition="randomized_straddle")
        return _GPMap(dom, _GP(z[chosen], y, scale, False), [], stats)

    # TRLSE with isotropic fixed kernel, discrete feasible optimizers.
    R = min(3, budget)
    beta = 1.96
    v_init = .04*dom.volume
    v_max = .2*dom.volume
    centers = rng.choice(candidates, R, replace=False)
    volumes = np.full(R, v_init)
    for j in centers:
        observe(j)
    restarts, fallback = 0, 0

    def local(i):
        c = pool[centers[i]]
        length = volumes[i]**(1/dom.d)
        d = dom.delta(pool, c).max(axis=1)
        region = np.flatnonzero(d <= .5*length)
        sel = chosen[:observed]
        include = d[sel] <= length
        if not include.any():
            # A moving region can leave its observations behind.
            include[np.argmin(d[sel])] = True
        gp = _GP(z[sel[include]], y[:observed][include], scale, True)
        return region, gp, length

    def global_gp():
        return _GP(z[chosen[:observed]], y[:observed], scale, True)

    def restart(i):
        nonlocal restarts, fallback
        free = ~used
        for h in range(R):
            if h != i and volumes[h] >= .5*v_init:
                v = dom.delta(pool, pool[centers[h]]).max(axis=1)
                free[v <= .5 * volumes[h]**(1/dom.d)] = False
        if not free.any():
            free = ~used
            fallback += 1
        pos = np.flatnonzero(free)
        m, s = global_gp().posterior(z[pos])
        j = pos[np.argmax(beta*s - np.abs(m))]
        observe(j)
        centers[i], volumes[i] = j, v_init
        restarts += 1

    while observed < budget:
        for i in range(R):
            region, gp, _ = local(i)
            m, s = gp.posterior(z[region])
            centers[i] = region[np.argmin(np.abs(m))]
            low, high = (m - beta*s).min(), (m + beta*s).max()
            penalty = ndtr(beta * abs(low+high) / max(high-low, 1e-15))
            factor = 2 / (1 + np.exp(8*penalty - 6))
            volumes[i] = min(v_max, volumes[i] * factor)
        for i in range(R):
            if volumes[i] < .5*v_init and observed < budget:
                restart(i)
        if observed >= budget:
            break
        val, win = -np.inf, None
        for i in range(R):
            region, gp, _ = local(i)
            pos = region[~used[region]]
            if len(pos):
                m, s = gp.posterior(z[pos])
                score = beta*s - np.abs(m)
                best = int(score.argmax())
                if score[best] > val:
                    val, win = score[best], pos[best]
        if win is None:
            restart(int(volumes.argmin()))
        else:
            observe(win)
    regions = []
    for i in range(R):
        _, gp, length = local(i)
        regions.append((pool[centers[i]].copy(), length, gp))
    stats.update(kernel="matern52", acquisition="trust_region_straddle",
                 restarts=restarts, empty_complement=fallback,
                 regions=R, beta=beta, initial_volume=v_init, max_volume=v_max)
    return _GPMap(dom, global_gp(), regions, stats)
