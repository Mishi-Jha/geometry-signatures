"""Intrinsic-dimension estimators: TwoNN, MLE (Levina-Bickel) and GRIDE.

All estimators take ``nd``: an (n, k_max) array of each point's sorted Euclidean distances to
its 1st..k_max-th nearest neighbours (self excluded). Computing the full distance matrix once
per layer and slicing it for every subsample keeps repeated subsampling cheap.

ID is a property of a *set* of points (a distribution of representations), never of a single
sample. Every estimator returns an ``IDResult``; failures produce ``id = nan`` with a status
and message instead of raising or silently dropping the estimate.

Points whose relevant neighbour distances are zero / tied (duplicate representations) make the
likelihoods degenerate; they are excluded and counted in ``n_dropped``.

References
* Facco et al. (2017) Sci. Rep. 7:12140 - TwoNN.
* Levina & Bickel (2005) NeurIPS; MacKay & Ghahramani (2005) note - MLE with averaged inverses.
* Denti et al. (2022) Sci. Rep. 12:20005 - GRIDE (generalized ratios ID estimator).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln


@dataclass
class IDResult:
    estimator: str
    id: float
    n_used: int
    n_dropped: int
    status: str = "ok"
    message: str = ""
    params: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def pairwise_distances(X: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix in float64 (numerically clipped at 0)."""
    X = np.asarray(X, dtype=np.float64)
    sq = np.einsum("ij,ij->i", X, X)
    norms = sq[:, None] + sq[None, :]
    d2 = norms - 2.0 * (X @ X.T)
    # The Gram-matrix formula suffers cancellation: exact duplicates give tiny non-zero values.
    # Distances that are zero to within relative float64 precision are set to exactly 0.
    d2[d2 <= 1e-12 * norms] = 0.0
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def neighbor_distances(D: np.ndarray, k_max: int) -> np.ndarray:
    """Sorted distances to the k_max nearest neighbours (self excluded) from a square matrix."""
    n = D.shape[0]
    if k_max >= n:
        raise ValueError(f"k_max={k_max} needs more than {n} points")
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    part = np.partition(D, k_max - 1, axis=1)[:, :k_max]
    return np.sort(part, axis=1)


class NeighborIndex:
    """Fast within-subset k-NN distances from one precomputed distance matrix.

    Each point's neighbours over the whole pool are sorted once. The k nearest neighbours of a
    point *within a subset* are then the first k entries of its global neighbour list that belong
    to the subset, found by scanning a prefix of the list. Rows whose prefix contains fewer than k
    members fall back to an exact computation, so results are identical to
    ``neighbor_distances(D[np.ix_(S, S)], k)``.
    """

    def __init__(self, D: np.ndarray, max_scan: int = 1024):
        n = D.shape[0]
        Dm = D.copy()
        np.fill_diagonal(Dm, -1.0)  # self always sorts first, even with duplicate points
        self.scan = min(n - 1, max_scan)
        order = np.argsort(Dm, axis=1, kind="stable")[:, 1:self.scan + 1]
        self.order = order.astype(np.int32)
        self.sorted_d = np.take_along_axis(D, order, axis=1)
        self.D, self.n = D, n

    def subset(self, members: np.ndarray, k: int) -> np.ndarray:
        members = np.asarray(members)
        if k >= len(members):
            raise ValueError(f"k={k} needs more than {len(members)} points")
        in_g = np.zeros(self.n, dtype=bool)
        in_g[members] = True
        width = int(min(self.scan, np.ceil(3 * k * self.n / len(members)) + 32))
        mask = in_g[self.order[members, :width]]
        cs = np.cumsum(mask, axis=1)
        enough = cs[:, -1] >= k
        out = np.empty((len(members), k))
        if enough.any():
            sel = mask[enough] & (cs[enough] <= k)
            out[enough] = self.sorted_d[members[enough], :width][sel].reshape(-1, k)
        for i in np.flatnonzero(~enough):  # exact fallback
            row = self.D[members[i], members]
            row = np.delete(row, i)
            out[i] = np.sort(np.partition(row, k - 1)[:k])
        return out


def twonn(nd: np.ndarray, discard_fraction: float = 0.1) -> IDResult:
    """TwoNN with the linear-fit variant of Facco et al.: regress -log(1 - F_emp(mu)) on log(mu)
    through the origin after discarding the largest ``discard_fraction`` of mu = r2/r1."""
    params = f"discard_fraction={discard_fraction}"
    r1, r2 = nd[:, 0], nd[:, 1]
    ok = (r1 > 0) & (r2 > r1)
    mu = np.sort(r2[ok] / r1[ok])
    n = mu.size
    n_keep = int(n * (1 - discard_fraction))
    if n_keep < 10:
        return IDResult("twonn", np.nan, n, int((~ok).sum()), "failed", "too few valid points", params)
    mu = mu[:n_keep]
    F = np.arange(1, n_keep + 1) / n  # empirical CDF at the i-th smallest ratio
    x, y = np.log(mu), -np.log(1.0 - F)
    d = float((x * y).sum() / (x * x).sum())
    return IDResult("twonn", d, n, int((~ok).sum()), params=params)


def mle(nd: np.ndarray, k: int = 20) -> IDResult:
    """Levina-Bickel MLE with k neighbours. Local inverse estimates
    1/m_k(x) = mean_{j<k} log(T_k(x) / T_j(x)) are averaged over points before inverting
    (MacKay & Ghahramani), which is less biased than averaging the local estimates."""
    params = f"k={k}"
    if nd.shape[1] < k:
        return IDResult("mle", np.nan, 0, nd.shape[0], "failed", f"need {k} neighbours", params)
    T = nd[:, :k]
    ok = T[:, 0] > 0
    if ok.sum() < 10:
        return IDResult("mle", np.nan, int(ok.sum()), int((~ok).sum()), "failed", "too few valid points", params)
    T = T[ok]
    inv_local = np.log(T[:, -1:] / T[:, :-1]).mean(axis=1)
    if not np.all(np.isfinite(inv_local)) or inv_local.mean() <= 0:
        return IDResult("mle", np.nan, int(ok.sum()), int((~ok).sum()), "failed", "degenerate distances", params)
    return IDResult("mle", float(1.0 / inv_local.mean()), int(ok.sum()), int((~ok).sum()), params=params)


def _gride_negloglik(d: float, log_mu: np.ndarray, n1: int, n2: int) -> float:
    # log f(mu) = log d + (n2-n1-1) log(mu^d - 1) - ((n2-1) d + 1) log mu - log B(n2-n1, n1)
    # with log(mu^d - 1) = d log mu + log(1 - mu^-d) for numerical stability.
    dl = d * log_mu
    ll = (np.log(d) + (n2 - n1 - 1) * (dl + np.log(-np.expm1(-dl)))
          - ((n2 - 1) * d + 1) * log_mu - betaln(n2 - n1, n1))
    return float(-ll.sum())


def gride(nd: np.ndarray, n1: int = 1, n2: int | None = None, d_max: float = 200.0) -> IDResult:
    """GRIDE: maximum-likelihood ID from mu = r_{n2} / r_{n1} (default n2 = 2 n1). Larger n1
    probes the data at a larger scale and is more robust to noise; n1 = 1 reduces to the
    TwoNN maximum-likelihood estimator."""
    n2 = 2 * n1 if n2 is None else n2
    params = f"n1={n1},n2={n2},d_max={d_max}"
    if nd.shape[1] < n2:
        return IDResult("gride", np.nan, 0, nd.shape[0], "failed", f"need {n2} neighbours", params)
    r1, r2 = nd[:, n1 - 1], nd[:, n2 - 1]
    ok = (r1 > 0) & (r2 > r1)
    if ok.sum() < 10:
        return IDResult("gride", np.nan, int(ok.sum()), int((~ok).sum()), "failed", "too few valid points", params)
    log_mu = np.log(r2[ok] / r1[ok])
    res = minimize_scalar(_gride_negloglik, bounds=(1e-3, d_max), method="bounded",
                          args=(log_mu, n1, n2), options={"xatol": 1e-6})
    d = float(res.x)
    status, msg = "ok", ""
    if not res.success:
        status, msg, d = "failed", f"optimizer: {res.message}", np.nan
    elif d > 0.99 * d_max:
        status, msg = "at_bound", f"estimate hit d_max={d_max}"
    return IDResult("gride", d, int(ok.sum()), int((~ok).sum()), status, msg, params)


def required_neighbors(id_cfg: dict) -> int:
    """Largest neighbour rank any configured estimator needs."""
    k = 2
    if "mle" in id_cfg.get("estimators", []):
        k = max(k, id_cfg["mle"]["k"])
    if "gride" in id_cfg.get("estimators", []):
        g = id_cfg["gride"]
        k = max(k, 2 * max([g["n1"], *g.get("scales", [])]))
    return k


def estimate_all(nd: np.ndarray, id_cfg: dict, include_scales: bool = False) -> list[IDResult]:
    """Run every configured estimator on one neighbour-distance array."""
    out = []
    for name in id_cfg["estimators"]:
        if name == "twonn":
            out.append(twonn(nd, **id_cfg["twonn"]))
        elif name == "mle":
            out.append(mle(nd, k=id_cfg["mle"]["k"]))
        elif name == "gride":
            g = id_cfg["gride"]
            out.append(gride(nd, n1=g["n1"], d_max=g["d_max"]))
        else:
            raise ValueError(f"unknown estimator {name!r}")
    if include_scales and "gride" in id_cfg["estimators"]:
        g = id_cfg["gride"]
        for s in g["scales"]:
            if 2 * s < nd.shape[1] + 1:
                r = gride(nd, n1=s, d_max=g["d_max"])
                r.estimator = f"gride_n1={s}"
                out.append(r)
    return out
