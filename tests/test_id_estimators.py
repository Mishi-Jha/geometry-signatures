"""Estimators are validated on data with known ID and against reference implementations."""

import numpy as np
import pytest

from geomsig.id_estimators import (
    estimate_all, gride, mle, neighbor_distances, pairwise_distances, required_neighbors, twonn,
)


def _embedded_gaussian(n=1500, d=6, D=80, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, d))
    Q, _ = np.linalg.qr(rng.normal(size=(D, d)))  # isometric linear embedding in R^D
    return Z @ Q.T


def _nd(X, k=64):
    return neighbor_distances(pairwise_distances(X), k)


def test_pairwise_distances_match_scipy():
    from scipy.spatial.distance import cdist

    X = np.random.default_rng(1).normal(size=(50, 7))
    np.testing.assert_allclose(pairwise_distances(X), cdist(X, X), atol=1e-10)


def test_neighbor_distances_sorted_and_exclude_self():
    X = np.random.default_rng(2).normal(size=(40, 3))
    nd = _nd(X, 5)
    assert nd.shape == (40, 5)
    assert np.all(nd[:, 0] > 0) and np.all(np.diff(nd, axis=1) >= 0)


@pytest.mark.parametrize("true_d", [2, 6, 12])
def test_estimators_recover_known_id(true_d):
    nd = _nd(_embedded_gaussian(d=true_d))
    tol = 0.2 * true_d + 0.5
    assert abs(twonn(nd).id - true_d) < tol
    assert abs(mle(nd, k=20).id - true_d) < tol
    for n1 in (1, 2, 4, 8):
        assert abs(gride(nd, n1=n1).id - true_d) < tol


def test_twonn_matches_skdim():
    skdim = pytest.importorskip("skdim")
    X = _embedded_gaussian(d=5, n=800)
    ref = skdim.id.TwoNN(discard_fraction=0.1).fit(X).dimension_
    np.testing.assert_allclose(twonn(_nd(X, 3), discard_fraction=0.1).id, ref, rtol=1e-6)


def test_gride_matches_dadapy():
    dadapy = pytest.importorskip("dadapy")
    X = _embedded_gaussian(d=7, n=800)
    ids_ref = dadapy.Data(X).return_id_scaling_gride(range_max=64)[0]
    nd = _nd(X, 64)
    ours = [gride(nd, n1=2 ** i).id for i in range(len(ids_ref))]
    # dadapy rounds its reported estimates to 2 decimals
    np.testing.assert_allclose(ours, ids_ref, atol=0.02)


def test_gride_n1_1_equals_twonn_mle():
    nd = _nd(_embedded_gaussian(d=4, n=500), 4)
    log_mu = np.log(nd[:, 1] / nd[:, 0])
    np.testing.assert_allclose(gride(nd, n1=1).id, len(log_mu) / log_mu.sum(), rtol=1e-4)


def test_duplicates_are_counted_not_silently_dropped():
    X = _embedded_gaussian(d=3, n=300)
    X = np.vstack([X, X[:10]])  # 10 exact duplicates -> zero NN distances for 20 points
    nd = _nd(X, 8)
    # MLE drops exactly the 20 zero-distance points. Ratio estimators additionally drop points
    # whose two nearest neighbours are the two copies of a duplicate (r2 == r1, mu == 1).
    m = mle(nd, k=8)
    assert m.n_dropped == 20 and m.status == "ok"
    for r in (twonn(nd), gride(nd, n1=1)):
        assert r.n_dropped >= 20 and r.status == "ok" and r.n_used + r.n_dropped == 310


def test_failure_returns_nan_with_status():
    nd = np.zeros((5, 4))
    r = gride(nd, n1=1)
    assert np.isnan(r.id) and r.status == "failed"
    r = mle(nd, k=10)
    assert np.isnan(r.id) and r.status == "failed"


def test_estimate_all_and_required_neighbors():
    cfg = {"estimators": ["gride", "twonn", "mle"], "twonn": {"discard_fraction": 0.1},
           "mle": {"k": 20}, "gride": {"n1": 4, "scales": [1, 2, 4, 8, 16], "d_max": 200}}
    assert required_neighbors(cfg) == 32
    nd = _nd(_embedded_gaussian(d=5, n=400), 32)
    res = estimate_all(nd, cfg, include_scales=True)
    names = [r.estimator for r in res]
    assert names[:3] == ["gride", "twonn", "mle"] and "gride_n1=16" in names
    assert all(r.status == "ok" for r in res)


def test_neighbor_index_matches_direct_subset_computation():
    from geomsig.id_estimators import NeighborIndex

    rng = np.random.default_rng(3)
    X = _embedded_gaussian(d=8, n=900)
    X = np.vstack([X, X[:5]])  # include duplicates
    D = pairwise_distances(X)
    index = NeighborIndex(D, max_scan=200)  # small scan forces the exact fallback for some rows
    for size in (40, 150, 600, 905):
        S = rng.choice(len(X), size=size, replace=False)
        np.testing.assert_allclose(index.subset(S, 16), neighbor_distances(D[np.ix_(S, S)], 16), atol=1e-12)
