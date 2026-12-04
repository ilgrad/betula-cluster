"""End-to-end tests of the Python bindings (run with `pytest`).

Covers every public surface: the one-shot `fit_predict` (all heads, auto-k, f32, χ² absorption)
and the streaming `Betula` estimator, plus the error contract.
"""

import collections
import inspect
import itertools
import math
import os
import subprocess
import sys
import warnings
from math import comb

import betula_cluster
import numpy as np
import pytest
from betula_cluster import estimate_threshold, gap_statistic


def ari(a, b):
    a = list(map(int, a))
    b = list(map(int, b))
    cont = collections.Counter(zip(a, b, strict=True))
    ra = collections.Counter(a)
    rb = collections.Counter(b)
    s = sum(comb(v, 2) for v in cont.values())
    sa = sum(comb(v, 2) for v in ra.values())
    sb = sum(comb(v, 2) for v in rb.values())
    tot = comb(len(a), 2)
    exp = sa * sb / tot
    mx = 0.5 * (sa + sb)
    return 1.0 if mx == exp else (s - exp) / (mx - exp)


def n_labels(labels):
    return len({int(v) for v in labels if v >= 0})


def test_version_is_exposed():
    v = betula_cluster.__version__
    assert isinstance(v, str) and v  # non-empty string
    assert v[0].isdigit() and "." in v  # looks like a real version (installed metadata)


@pytest.fixture(scope="module")
def blobs():
    """Four well-separated 2-D Gaussian blobs; returns (X float64, y)."""
    rng = np.random.default_rng(0)
    centers = [[0, 0], [9, 0], [0, 9], [9, 9]]
    xs, ys = [], []
    for c, ctr in enumerate(centers):
        xs.append(rng.normal(ctr, 0.6, (600, 2)))
        ys += [c] * 600
    return np.vstack(xs).astype(np.float64), np.array(ys)


@pytest.fixture(scope="module")
def moons():
    """Two interleaving half-moons (non-convex); returns (X, y)."""
    rng = np.random.default_rng(1)
    t = np.linspace(0, np.pi, 700)
    x = np.vstack([np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)]])
    x = x + rng.normal(0, 0.06, x.shape)
    y = np.array([0] * 700 + [1] * 700)
    return x.astype(np.float64), y


# ── one-shot fit_predict ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "feature,method",
    [
        ("spherical", "kmeans"),
        ("spherical", "kmedoids"),
        ("spherical", "fuzzy-cmeans"),
        ("diagonal", "gmm"),
        ("full", "gmm-full"),
        ("fd", "gmm-full"),
        ("fd", "mppca"),
        ("diagonal", "ward"),
        ("spherical", "spectral"),
    ],
)
def test_fit_predict_recovers_blobs(blobs, feature, method):
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x, 4, feature=feature, method=method, threshold=0.05, max_leaves=300, seed=1
    )
    assert ari(labels, y) > 0.95


@pytest.mark.parametrize(
    "feature,method",
    [
        ("spherical", "kmeans"),
        ("diagonal", "gmm"),
        ("full", "gmm-full"),
        ("fd", "mppca"),
        ("diagonal", "ward"),
    ],
)
def test_auto_k_selects_true_count_when_n_clusters_zero(blobs, feature, method):
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x, n_clusters=0, feature=feature, method=method, threshold=0.05, max_leaves=300, seed=1
    )
    assert n_labels(labels) == 4
    assert ari(labels, y) > 0.95


def test_xmeans_reads_n_clusters_as_a_cap(blobs):
    """`method="xmeans"` bounds `k` rather than fixing it, so it is not in the parametrise above.

    Its split test needs a cut capturing `1 - 2**(-2/d)` of a region's scatter — half of it at
    `d = 2`, which is the `blobs` fixture. Asking for 4 there is allowed to answer fewer; what must
    hold is that the bound binds and that the head runs. See *Where `xmeans` refuses to split* in
    `docs/USAGE.md`.
    """
    x, _y = blobs
    for cap in (1, 2, 4):
        labels = betula_cluster.fit_predict(
            x, n_clusters=cap, method="xmeans", threshold=0.05, max_leaves=300, seed=1
        )
        assert 1 <= n_labels(labels) <= cap
    auto = betula_cluster.fit_predict(
        x, n_clusters=0, method="xmeans", threshold=0.05, max_leaves=300, seed=1
    )
    assert n_labels(auto) >= 1


# ── directional heads (spherical-kmeans / vMF) ───────────────────────────────────────────────────


@pytest.fixture(scope="module")
def sphere_blobs():
    """Three vMF-like clusters on the unit hypersphere; returns (X unit-norm float64, y)."""
    rng = np.random.default_rng(2)
    d, k, per = 16, 3, 500
    centers = rng.normal(size=(k, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    xs, ys = [], []
    for c, ctr in enumerate(centers):
        pts = ctr + 0.25 * rng.normal(size=(per, d))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        xs.append(pts)
        ys += [c] * per
    return np.vstack(xs).astype(np.float64), np.array(ys)


@pytest.mark.parametrize("method", ["spherical-kmeans", "vmf"])
def test_directional_recovers_sphere_blobs(sphere_blobs, method):
    x, y = sphere_blobs
    labels = betula_cluster.fit_predict(x, 3, method=method, threshold=0.05, max_leaves=300, seed=1)
    assert ari(labels, y) > 0.9


def test_vmf_auto_k_selects_true_count(sphere_blobs):
    x, y = sphere_blobs
    labels = betula_cluster.fit_predict(
        x, n_clusters=0, method="vmf", threshold=0.05, max_leaves=300, seed=1
    )
    assert n_labels(labels) == 3
    assert ari(labels, y) > 0.9


def test_vmf_predict_proba_is_true_posterior(sphere_blobs):
    x, y = sphere_blobs
    est = betula_cluster.Betula(
        method="vmf", n_clusters=3, threshold=0.05, max_leaves=300, seed=1
    ).fit(x)
    proba = est.predict_proba(x)
    assert proba.shape == (len(x), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert ari(proba.argmax(axis=1), y) > 0.9


# ── the axial head (Watson) ──────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def axial_blobs():
    """Three *axes* on the unit hypersphere, each populated at both of its poles.

    To a vMF mixture this is six clusters whose resultants cancel in pairs; to a Watson mixture it
    is three. Returns ``(X unit-norm float64, y)`` with `y` naming the axis, not the pole.
    """
    rng = np.random.default_rng(2)
    d, k, per = 16, 3, 600
    axes = rng.normal(size=(k, d))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    xs, ys = [], []
    for c, axis in enumerate(axes):
        sign = np.where(np.arange(per) % 2 == 0, 1.0, -1.0)[:, None]
        pts = sign * axis + 0.25 * rng.normal(size=(per, d))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        xs.append(pts)
        ys += [c] * per
    return np.vstack(xs).astype(np.float64), np.array(ys)


def test_watson_reads_an_axis_where_the_vmf_head_reads_two_directions(axial_blobs):
    x, y = axial_blobs
    kw = dict(threshold=0.05, max_leaves=300, seed=1)
    axial = betula_cluster.fit_predict(x, 3, method="watson", **kw)
    directional = betula_cluster.fit_predict(x, 3, method="vmf", **kw)
    assert ari(axial, y) > 0.9
    # Not a weaker score on the same partition — the vMF head is answering a different question,
    # and three components cannot cover six poles.
    assert ari(directional, y) < 0.6


def test_watson_labels_a_point_and_its_antipode_alike(axial_blobs):
    x, y = axial_blobs
    est = betula_cluster.Betula(
        method="watson", n_clusters=3, threshold=0.05, max_leaves=300, seed=1
    )
    labels = est.fit(x).predict(x)
    np.testing.assert_array_equal(labels, est.predict(-x))
    assert ari(labels, y) > 0.9


def test_watson_auto_k_selects_the_axis_count(axial_blobs):
    x, y = axial_blobs
    labels = betula_cluster.fit_predict(
        x, n_clusters=0, method="watson", threshold=0.05, max_leaves=300, seed=1
    )
    assert n_labels(labels) == 3
    assert ari(labels, y) > 0.9


def test_watson_predict_proba_is_true_posterior(axial_blobs):
    x, y = axial_blobs
    est = betula_cluster.Betula(
        method="watson", n_clusters=3, threshold=0.05, max_leaves=300, seed=1
    ).fit(x)
    proba = est.predict_proba(x)
    assert proba.shape == (len(x), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert ari(proba.argmax(axis=1), y) > 0.9


def test_watson_wants_the_off_diagonal_scatter_a_spherical_leaf_discards(axial_blobs):
    # The axial signal is in `Σ_i + μ_i μ_iᵀ`; a spherical leaf keeps one scalar of it. The head
    # still runs there, on the leaf means alone, and this is what that costs.
    x, y = axial_blobs
    kw = dict(n_clusters=3, method="watson", threshold=0.05, max_leaves=300, seed=1)
    full = betula_cluster.fit_predict(x, feature="full", **kw)
    spherical = betula_cluster.fit_predict(x, feature="spherical", **kw)
    assert ari(full, y) > ari(spherical, y)


# ── the hyperbolic head (Lorentz model) ──────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def lorentz_arms():
    """Three arms of ``H^2`` in Lorentz coordinates, each spanning hyperbolic radii 4 to 8.

    The shape a hyperbolic embedding of a tree has, and the one where the two geometries rank pairs
    differently: hyperbolically two points on one arm are at most 4 apart, while in the ambient
    coordinates one arm's radial extent is ``sinh 8 − sinh 4 = 538``, against 17 for the angular gap
    at the inner end. Returns ``(X float64 (n, 3), y)``.
    """
    rng = np.random.default_rng(5)
    k, per = 3, 500
    pts, ys = [], []
    for c in range(k):
        r = rng.uniform(4.0, 8.0, per)
        a = 2 * np.pi * c / k + 0.10 * rng.normal(size=per)
        s = np.sinh(r)
        pts.append(np.column_stack([np.cosh(r), s * np.cos(a), s * np.sin(a)]))
        ys += [c] * per
    return np.vstack(pts).astype(np.float64), np.array(ys)


def test_hyperbolic_reads_the_arms_a_euclidean_head_cuts_into_radial_bands(lorentz_arms):
    x, y = lorentz_arms
    kw = dict(threshold=0.0, max_leaves=300, seed=1)
    hyp = betula_cluster.fit_predict(x, 3, method="hyperbolic", **kw)
    euc = betula_cluster.fit_predict(x, 3, method="kmeans", **kw)
    assert ari(hyp, y) > 0.9
    # Not a weaker score on the same partition: the Euclidean head is ranking radius above angle,
    # so it splits every arm at the same radius instead of separating the three.
    assert ari(euc, y) < 0.3


def test_hyperbolic_labels_rows_the_fit_never_saw(lorentz_arms):
    # `predict` runs the head's own rule over unseen rows, not a tree descent — and it puts each row
    # on the sheet first, so a row whose time-like coordinate is inconsistent still lands correctly.
    x, y = lorentz_arms
    est = betula_cluster.Betula(
        method="hyperbolic", n_clusters=3, threshold=0.0, max_leaves=300, seed=1
    ).fit(x[::2])
    held_out = x[1::2]
    labels = est.predict(held_out)
    assert ari(labels, y[1::2]) > 0.9
    corrupted = held_out.copy()
    corrupted[:, 0] = corrupted[:, 0] * 3.0 + 7.0
    np.testing.assert_array_equal(labels, est.predict(corrupted))


def test_hyperbolic_puts_an_off_sheet_row_back_on_the_sheet(lorentz_arms):
    # The head's convention is that a row is a point of `H^d`; the boundary recomputes the time-like
    # coordinate rather than trusting it, so corrupting column 0 must not move a single label.
    x, y = lorentz_arms
    kw = dict(n_clusters=3, method="hyperbolic", threshold=0.0, max_leaves=300, seed=1)
    clean = betula_cluster.fit_predict(x, **kw)
    corrupted = x.copy()
    corrupted[:, 0] = corrupted[:, 0] * 3.0 + 7.0
    np.testing.assert_array_equal(clean, betula_cluster.fit_predict(corrupted, **kw))
    assert ari(clean, y) > 0.9


def test_hyperbolic_has_no_posterior_to_report(lorentz_arms):
    x, _ = lorentz_arms
    est = betula_cluster.Betula(
        method="hyperbolic", n_clusters=3, threshold=0.0, max_leaves=300, seed=1
    ).fit(x)
    with pytest.raises(ValueError, match="not defined for method='hyperbolic'"):
        est.predict_proba(x)


def test_hyperbolic_refuses_a_projection_and_a_sparse_matrix(lorentz_arms):
    x, _ = lorentz_arms
    est = betula_cluster.Betula(method="hyperbolic", n_clusters=3, projection="svd")
    with pytest.raises(ValueError, match="does not accept a projection"):
        est.fit(x)
    with pytest.raises(ValueError, match="does not accept a projection"):
        est.fit_predict(x)
    with pytest.raises(ValueError, match="does not accept a projection"):
        est.partial_fit(x)
    with pytest.raises(ValueError, match="does not accept a projection"):
        betula_cluster.fit_predict(x, 3, method="hyperbolic", projection="svd")
    sparse = pytest.importorskip("scipy.sparse")
    csr = sparse.csr_matrix(x)
    with pytest.raises(ValueError, match="needs dense rows"):
        betula_cluster.Betula(method="hyperbolic", n_clusters=3, threshold=0.0, max_leaves=300).fit(
            csr
        )
    # The sparse module function has its own, narrower allow-list: the head never reaches the
    # projection guard because the method name is not one it accepts at all.
    with pytest.raises(ValueError, match="for sparse input"):
        betula_cluster.fit_predict_sparse(csr, 3, method="hyperbolic")


def _boosted(x, phi):
    """A Lorentz boost of rapidity ``phi`` along the first spatial axis: an isometry of ``H^2``."""
    out = x.copy()
    out[:, 0] = np.cosh(phi) * x[:, 0] + np.sinh(phi) * x[:, 1]
    out[:, 1] = np.sinh(phi) * x[:, 0] + np.cosh(phi) * x[:, 1]
    return out


@pytest.mark.parametrize("phi", [1.0, 3.0])
def test_a_lorentz_tree_builds_the_same_leaves_after_a_boost(lorentz_arms, phi):
    # A boost moves every row and keeps every hyperbolic distance. The Euclidean tree routes by the
    # chart and re-partitions the rows; the Lorentz tree reads only Minkowski products and does not.
    x, _ = lorentz_arms

    def leaves(rows, **kw):
        est = betula_cluster.Betula(
            n_clusters=3, method="hyperbolic", threshold=0.0, max_leaves=1000, seed=1, **kw
        ).fit(rows)
        return est.assign_microclusters(rows)

    lorentz = dict(distance="lorentz", absorb="lorentz")
    assert ari(leaves(x, **lorentz), leaves(_boosted(x, phi), **lorentz)) > 0.999
    assert ari(leaves(x), leaves(_boosted(x, phi))) < 0.5


def test_lorentz_routing_refuses_half_a_pair_and_every_other_head(lorentz_arms):
    x, _ = lorentz_arms
    for kw, match in [
        (dict(method="hyperbolic", distance="lorentz"), "go together"),
        (dict(method="hyperbolic", absorb="lorentz"), "go together"),
        (dict(method="kmeans", distance="lorentz", absorb="lorentz"), "needs method='hyperbolic'"),
    ]:
        with pytest.raises(ValueError, match=match):
            betula_cluster.fit_predict(x, 3, **kw)
        with pytest.raises(ValueError, match=match):
            betula_cluster.Betula(n_clusters=3, **kw).fit(x)


@pytest.fixture(scope="module")
def ar_windows():
    """Three AR components distinguishable ONLY by autocovariance (unit marginal variance)."""
    rng = np.random.default_rng(3)
    d, per = 64, 18
    specs = ([0.8], [1.1, -0.4], [])  # AR(1) · AR(2) · white-noise control
    xs, ys = [], []
    for c, a in enumerate(specs):
        a = np.asarray(a, float)
        w = len(a)
        for _ in range(per):
            buf = np.zeros(d + 200)
            e = rng.normal(size=d + 200)
            for t in range(w, d + 200):
                buf[t] = (a * buf[t - w : t][::-1]).sum() + e[t] if w else e[t]
            win = buf[200:]
            win = (win - win.mean()) / win.std()
            xs.append(win)
            ys.append(c)
    return np.vstack(xs).astype(np.float64), np.array(ys)


def test_gmm_toeplitz_separates_ar_mixture(ar_windows):
    x, y = ar_windows
    # `diagonal` for both arms: the Toeplitz head reads the same answer off either feature, and the
    # diagonal GMM it is measured against cannot be given a scalar scatter.
    kw = dict(feature="diagonal", threshold=0.0, seed=1)
    toe = betula_cluster.fit_predict(x, 3, method="gmm-toeplitz", **kw)
    diag = betula_cluster.fit_predict(x, 3, method="gmm", **kw)
    a_toe, a_diag = ari(toe, y), ari(diag, y)
    assert a_toe > 0.6, f"toeplitz ARI = {a_toe}"
    assert a_toe > a_diag + 0.3, f"toeplitz {a_toe} should beat diagonal {a_diag}"


def test_gmm_toeplitz_auto_k(ar_windows):
    x, y = ar_windows
    labels = betula_cluster.fit_predict(
        x, n_clusters=0, method="gmm-toeplitz", feature="spherical", threshold=0.0, seed=1
    )
    assert n_labels(labels) == 3
    assert ari(labels, y) > 0.6


def test_gmm_toeplitz_predict_proba(ar_windows):
    x, y = ar_windows
    est = betula_cluster.Betula(
        method="gmm-toeplitz", n_clusters=3, feature="spherical", threshold=0.0, seed=1
    ).fit(x)
    proba = est.predict_proba(x)
    assert proba.shape == (len(x), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert ari(proba.argmax(axis=1), y) > 0.6


def test_gmm_toeplitz_full_clusters_ar_mixture(ar_windows):
    x, y = ar_windows
    kw = dict(feature="diagonal", threshold=0.0, seed=1)
    full = betula_cluster.fit_predict(x, 3, method="gmm-toeplitz-full", **kw)
    diag = betula_cluster.fit_predict(x, 3, method="gmm", **kw)
    a_full, a_diag = ari(full, y), ari(diag, y)
    assert a_full > 0.5, f"toeplitz-full ARI = {a_full}"
    assert a_full > a_diag + 0.2, f"toeplitz-full {a_full} should beat diagonal {a_diag}"


def test_gmm_toeplitz_full_auto_k_and_proba(ar_windows):
    x, _ = ar_windows
    est = betula_cluster.Betula(
        method="gmm-toeplitz-full", n_clusters=0, feature="spherical", threshold=0.0, seed=1
    ).fit(x)
    proba = est.predict_proba(x)
    assert proba.shape[0] == len(x)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_gmm_toeplitz_gs_clusters_ar_mixture(ar_windows):
    x, y = ar_windows
    kw = dict(feature="spherical", threshold=0.0, seed=1)
    gs = betula_cluster.fit_predict(x, 3, method="gmm-toeplitz-gs", **kw)
    diag = betula_cluster.fit_predict(x, 3, method="gmm", feature="diagonal", threshold=0.0, seed=1)
    assert ari(gs, y) > 0.5, f"gs ARI {ari(gs, y)} (diag {ari(diag, y)})"
    assert ari(gs, y) > ari(diag, y) + 0.2


def test_gmm_toeplitz_gs_predict_proba(ar_windows):
    x, _ = ar_windows
    est = betula_cluster.Betula(
        method="gmm-toeplitz-gs", n_clusters=3, feature="spherical", threshold=0.0, seed=1
    ).fit(x)
    proba = est.predict_proba(x)
    assert proba.shape == (len(x), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


@pytest.fixture
def nmf_topics():
    """Nonnegative documents: each a nonnegative mix of one of 3 latent parts (NMF's setting)."""
    rng = np.random.default_rng(4)
    h = np.abs(rng.normal(size=(3, 30))) * (rng.random((3, 30)) < 0.4)
    xs, ys = [], []
    for c in range(3):
        for _ in range(200):
            w = np.zeros(3)
            w[c] = 1.0 + rng.random()
            xs.append(w @ h + 0.03 * rng.random(30))
            ys.append(c)
    return np.ascontiguousarray(xs), np.array(ys)


def test_projection_weighted_nmf_module(nmf_topics):
    x, y = nmf_topics
    labels = betula_cluster.fit_predict(
        x,
        3,
        method="kmeans",
        feature="spherical",
        threshold=0.0,
        seed=0,
        projection="weighted-nmf",
        projection_dim=6,
    )
    assert n_labels(labels) == 3
    assert ari(labels, y) > 0.9


def test_projection_weighted_nmf_kl(nmf_topics):
    x, y = nmf_topics
    labels = betula_cluster.fit_predict(
        x,
        3,
        method="kmeans",
        feature="spherical",
        threshold=0.0,
        seed=0,
        projection="weighted-nmf-kl",
        projection_dim=6,
    )
    assert n_labels(labels) == 3
    assert ari(labels, y) > 0.8
    # the KL variant is honoured through the streaming estimator too, and rejects signed input
    est = betula_cluster.Betula(
        method="kmeans",
        n_clusters=3,
        feature="spherical",
        threshold=0.0,
        seed=0,
        projection="weighted-nmf-kl",
        projection_dim=6,
    )
    assert ari(est.fit_predict(x), y) > 0.8
    xneg = x.copy()
    xneg[0, 0] = -1.0
    with pytest.raises(ValueError, match="nonnegative"):
        est.fit_predict(xneg)


def test_projection_weighted_nmf_estimator(nmf_topics):
    x, y = nmf_topics
    kw = dict(
        n_clusters=3,
        method="kmeans",
        feature="spherical",
        threshold=0.0,
        seed=0,
        projection="weighted-nmf",
        projection_dim=6,
    )
    assert ari(betula_cluster.Betula(**kw).fit_predict(x), y) > 0.9
    est = betula_cluster.Betula(**kw).fit(x)  # fit / predict round-trip also honours the projection
    assert ari(est.predict(x), y) > 0.9


_NMF_DIGEST_SCRIPT = '''\
"""Fit the CF-weighted NMF projection and print a digest of the parts it learned."""

import hashlib

import numpy as np

import betula_cluster

rng = np.random.default_rng(0)
n, d, k = 19_998, 60, 6
centres = rng.random((k, d)) * 4.0
x = np.abs(np.repeat(centres, n // k, axis=0) + rng.standard_normal((n, d)) * 0.5)
est = betula_cluster.Betula(
    n_clusters=k, projection="weighted-nmf", projection_dim=8, max_leaves=400, seed=1
)
est.fit(x)
parts = np.ascontiguousarray(np.asarray(est.components_, dtype=np.float64))
print(hashlib.sha256(parts.tobytes()).hexdigest())
'''


def test_the_nmf_projection_is_independent_of_the_rayon_pool_size(tmp_path):
    """The thread count must not enter the answer, and this is the one head where it could.

    `WᵀX` is the projection's hot loop and is summed in parallel. Floating-point addition does not
    associate, so a work-stealing fold makes the result a function of how the threads interleaved:
    before the fixed chunking, two runs at ``RAYON_NUM_THREADS=8`` on this fixture produced
    different ``components_``, and neither matched the single-threaded run. Subprocesses because
    rayon reads the variable once, when its global pool is first built.
    """
    script = tmp_path / "nmf_digest.py"
    script.write_text(_NMF_DIGEST_SCRIPT)
    digests = {}
    for run, threads in enumerate(("1", "8", "8")):
        done = subprocess.run(
            [sys.executable, str(script)],
            env=dict(os.environ, RAYON_NUM_THREADS=threads),
            capture_output=True,
            text=True,
            timeout=600,
            check=True,
        )
        digests[f"run{run}-threads{threads}"] = done.stdout.strip()
    assert len(set(digests.values())) == 1, digests


def test_projection_get_params_roundtrip():
    est = betula_cluster.Betula(projection="weighted-nmf", projection_dim=6)
    assert est.get_params()["projection"] == "weighted-nmf"
    assert est.get_params()["projection_dim"] == 6
    assert est.get_params()["projection_max_iter"] == 100
    est.set_params(projection="none")
    assert est.get_params()["projection"] == "none"


def test_projection_rejects_negative(nmf_topics):
    x, _ = nmf_topics
    xneg = x.copy()
    xneg[0, 0] = -1.0
    with pytest.raises(ValueError, match="nonnegative"):
        betula_cluster.fit_predict(xneg, 3, method="kmeans", projection="weighted-nmf")
    with pytest.raises(ValueError, match="nonnegative"):
        betula_cluster.Betula(projection="weighted-nmf", method="kmeans").fit(xneg)
    with pytest.raises(ValueError, match="nonnegative"):
        betula_cluster.Betula(projection="weighted-nmf", method="kmeans").fit_predict(xneg)


def test_projection_accepts_sparse(nmf_topics):
    sp = pytest.importorskip("scipy.sparse")
    x, y = nmf_topics
    csr = sp.csr_matrix(x)
    est = betula_cluster.Betula(
        n_clusters=3,
        method="kmeans",
        feature="spherical",
        threshold=0.0,
        seed=0,
        projection="weighted-nmf",
        projection_dim=6,
    )
    assert ari(est.fit_predict(csr), y) > 0.9
    assert est.components_.shape == (6, x.shape[1])


def test_projection_rejects_sparse_with_negative_values():
    sp = pytest.importorskip("scipy.sparse")
    csr = sp.random(60, 20, density=0.3, format="csr", random_state=0)
    csr.data = -np.abs(csr.data)
    with pytest.raises(ValueError, match="nonnegative"):
        betula_cluster.Betula(projection="weighted-nmf", method="kmeans").fit_predict(csr)


@pytest.mark.parametrize("method", ["kmeans", "spherical-kmeans"])
def test_kmeans_labels_are_the_nearest_centre(method):
    """k-means assigns a point to its nearest centre; `predict` must return that partition.

    Reading the label off the leaf the point routes to instead is an approximate
    nearest-microcluster search, and the tree descent is greedy: in high dimension it lands on the
    wrong leaf often enough to disagree with the model on a fifth of the points.
    """
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4000, 64)) + rng.integers(0, 6, 4000)[:, None] * 3.0
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    est = betula_cluster.Betula(n_clusters=6, method=method, max_leaves=400, normalize=True, seed=1)
    labels = est.fit_predict(x)
    centers = np.asarray(est.cluster_centers_, dtype=np.float64)
    live = np.flatnonzero((centers != 0).any(axis=1))
    if method == "spherical-kmeans":
        centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    d = (x**2).sum(1)[:, None] - 2 * x @ centers[live].T + (centers[live] ** 2).sum(1)[None, :]
    assert np.array_equal(labels, live[d.argmin(1)])


@pytest.mark.parametrize("max_leaves", [100, 500])
@pytest.mark.parametrize("k,target", [(3, 2 - 27 / (8 * math.pi)), (2, 2 - 2 / math.pi)])
def test_kmeans_reaches_the_gaussian_population_optimum(max_leaves, k, target):
    """The population k-means cost per point of N(0, I_2) has a closed form, so the tree plus the
    head can be checked end to end with no labels and no reference implementation.

    Three 120° sectors cost 2 − 27/(8π) = 0.92570 and two half-planes 2 − 2/π = 1.36338. Both are
    Lloyd fixed points by symmetry; that the three sectors are the *global* optimum is supported
    numerically, not proven. At 2·10⁵ rows one standard error of SSE/N is 0.0024 (k = 3) and 0.0034
    (k = 2), from the per-point cost's variance (Maxima). The 0.01 window rejects a collinear
    3-means fixed point (1.19017) and an answer collapsed to two clusters (1.36338).
    """
    x = np.random.default_rng(20261012).standard_normal((200_000, 2))
    for seed in range(3):
        est = betula_cluster.Betula(n_clusters=k, method="kmeans", max_leaves=max_leaves, seed=seed)
        labels = np.asarray(est.fit_predict(x))
        sse = sum(((x[labels == c] - x[labels == c].mean(0)) ** 2).sum() for c in np.unique(labels))
        assert abs(sse / len(x) - target) <= 0.01, f"seed {seed}: SSE/N {sse / len(x):.5f}"


def test_kmedoids_labels_by_its_medoids_and_not_by_the_cluster_means():
    """A medoid is one of the data's own micro-clusters, not the mean of the cluster around it.

    Deriving the point rule from the labels the way every other centroid head does would average
    each cluster, and the head would then answer a Voronoi partition its own fit never produced —
    the defect `fit_predict_sparse` shipped with in 0.6.0. On separated blobs the two partitions
    coincide and prove nothing, so this uses `digits`, where they differ on 100 of 1797 points at
    `max_leaves=300` (5.6%, identical across seeds 1/2/3).

    `cluster_centers_` stays the mass-weighted mean of each cluster's leaves — its documented
    contract, and the same quantity `cluster_radii_` / `cluster_sizes_` are computed under.
    """
    datasets = pytest.importorskip("sklearn.datasets")
    x, _y = datasets.load_digits(return_X_y=True)
    est = betula_cluster.Betula(n_clusters=10, method="kmedoids", max_leaves=300, seed=1)
    labels = np.asarray(est.fit_predict(x))
    assert np.array_equal(labels, np.asarray(est.predict(x)))
    means = np.asarray(est.cluster_centers_, dtype=np.float64)
    by_mean = ((x[:, None, :] - means[None]) ** 2).sum(2).argmin(1)
    assert (labels != by_mean).sum() > 0.02 * len(labels)


def test_kmedoids_declines_the_refinement_sweep():
    """A Lloyd sweep is the k-means update, so `refine` would move a medoid off the data.

    The head would keep its name and stop optimising its own objective, which is worse than
    declining: `refine` is a no-op here and the labels must be byte-identical to `refine=0`.
    """
    rng = np.random.default_rng(6)
    x = rng.normal(size=(1500, 6)) + rng.integers(0, 4, 1500)[:, None] * 7.0
    plain = betula_cluster.Betula(n_clusters=4, method="kmedoids", max_leaves=150, seed=2)
    swept = betula_cluster.Betula(
        n_clusters=4, method="kmedoids", max_leaves=150, seed=2, refine=10
    )
    assert np.array_equal(plain.fit_predict(x), swept.fit_predict(x))
    assert np.array_equal(np.asarray(plain.cluster_centers_), np.asarray(swept.cluster_centers_))


def test_fuzzy_cmeans_publishes_its_own_memberships_and_not_the_centroid_softmax():
    """The fuzzy head is soft without being generative, so `predict_proba` is its own rule.

    Every other centre-based head falls back to the wrapper's `softmax(-d^2/2 tau^2)` confidence
    proxy over `cluster_centers_`. Fuzzy c-means has a real membership, `u_j` proportional to
    `d_j^(-1/(m-1))`, defined by the objective it minimised, so the engine must answer instead of
    the proxy. Both are rows summing to one that argmax to `predict`, and only their *values*
    separate them — which is why this compares against the proxy rather than checking the shape.
    """
    rng = np.random.default_rng(11)
    x = rng.normal(size=(1200, 5)) + rng.integers(0, 3, 1200)[:, None] * 5.0
    est = betula_cluster.Betula(n_clusters=3, method="fuzzy-cmeans", max_leaves=200, seed=0)
    labels = np.asarray(est.fit_predict(x))
    u = np.asarray(est.predict_proba(x))
    assert u.shape == (len(x), 3)
    assert np.allclose(u.sum(1), 1.0)
    assert np.array_equal(u.argmax(1), labels)

    centers = np.asarray(est.cluster_centers_, dtype=np.float64)
    d2 = ((x[:, None, :] - centers[None]) ** 2).sum(2)
    tau = max(float(np.asarray(est.cluster_radii_).mean()), 1e-12)
    logits = -d2 / (2.0 * tau * tau)
    logits -= logits.max(1, keepdims=True)
    proxy = np.exp(logits)
    proxy /= proxy.sum(1, keepdims=True)
    assert not np.allclose(u, proxy, atol=1e-3)


@pytest.mark.parametrize("m,expected", [(1.05, 1.0), (200.0, 1.0 / 3.0)])
def test_the_fuzzifier_runs_the_memberships_from_hard_to_uniform(m, expected):
    """`m` is the only knob the head has, and both of its limits are known in closed form.

    As `m -> 1+` the exponent `1/(m-1)` diverges and the membership collapses onto the nearest
    centre (k-means); as `m -> inf` it flattens to `1/k` regardless of the data. A head that
    ignored `m` would pass neither end. The flat limit is approached slowly — the ratio of two
    distances is raised to `1/(m-1)`, so on this fixture the median peak reads 0.443 at `m=10`
    and 0.366 at `m=30` before settling to 0.338 at `m=200`.
    """
    rng = np.random.default_rng(12)
    x = rng.normal(size=(900, 4)) + rng.integers(0, 3, 900)[:, None] * 6.0
    est = betula_cluster.Betula(
        n_clusters=3, method="fuzzy-cmeans", fuzzifier=m, max_leaves=150, seed=0
    )
    est.fit(x)
    u = np.asarray(est.predict_proba(x))
    assert float(np.median(u.max(1))) == pytest.approx(expected, abs=0.02)


@pytest.mark.parametrize("m", [1.0, 0.5, float("inf"), float("nan")])
def test_a_fuzzifier_outside_its_domain_is_rejected_rather_than_clamped(m):
    """At `m <= 1` the exponent `1/(m-1)` is undefined or negative, which inverts the rule into
    "farthest centre wins" — a silently wrong partition rather than a slow one. The bound is a
    modelling fact with no likelihood behind it to clamp against, so it raises."""
    rng = np.random.default_rng(13)
    x = rng.normal(size=(200, 3))
    est = betula_cluster.Betula(n_clusters=2, method="fuzzy-cmeans", fuzzifier=m)
    with pytest.raises(ValueError, match="fuzzifier"):
        est.fit(x)


def test_fuzzy_cmeans_declines_the_refinement_sweep():
    """A Lloyd sweep is the hard k-means update, so it would replace each membership-weighted
    centre with the mean of its argmax cluster — a different objective under the same name."""
    rng = np.random.default_rng(14)
    x = rng.normal(size=(1500, 6)) + rng.integers(0, 4, 1500)[:, None] * 7.0
    plain = betula_cluster.Betula(n_clusters=4, method="fuzzy-cmeans", max_leaves=150, seed=2)
    swept = betula_cluster.Betula(
        n_clusters=4, method="fuzzy-cmeans", max_leaves=150, seed=2, refine=10
    )
    assert np.array_equal(plain.fit_predict(x), swept.fit_predict(x))
    assert np.array_equal(np.asarray(plain.cluster_centers_), np.asarray(swept.cluster_centers_))


def test_predict_reaches_a_cluster_whose_radius_is_zero():
    """A cluster holding one coincident group has radius 0; `predict` must still return it.

    The Voronoi rule filters clusters on their *weight*, and the stats helper yields radii before
    weights for clusters (the opposite of its leaf order). Reading them in leaf order drops every
    zero-radius cluster from the rule, which makes it unreachable through `predict` even though it
    owns the point sitting exactly on its centre.
    """
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(size=(300, 4)), np.full((3, 4), 40.0)])
    est = betula_cluster.Betula(n_clusters=2, method="kmeans", max_leaves=64, seed=0).fit(x)
    centers = np.asarray(est.cluster_centers_, dtype=np.float64)
    outlier = int(np.argmin(((centers - 40.0) ** 2).sum(1)))
    assert np.asarray(est.cluster_radii_)[outlier] == 0.0, "the outlier cluster is not degenerate"
    assert est.predict(np.full((1, 4), 40.0))[0] == outlier


def test_projection_components_are_canonical(nmf_topics):
    x, _ = nmf_topics
    est = betula_cluster.Betula(
        n_clusters=3,
        method="kmeans",
        feature="spherical",
        threshold=0.0,
        seed=0,
        projection="weighted-nmf",
        projection_dim=6,
    ).fit(x)
    h = est.components_
    assert h.shape == (6, x.shape[1])
    assert (h >= 0).all()
    # NMF is invariant to (W D, D^-1 H); the codes are consumed as Euclidean features, so the split
    # is pinned down: unit-L2 component rows, ordered by descending energy.
    assert np.allclose(np.linalg.norm(h, axis=1), 1.0)
    assert 0.0 <= est.reconstruction_err_ <= 1.0


def test_projection_max_iter_is_independent_of_head_budget(nmf_topics):
    x, y = nmf_topics
    kw = dict(
        n_clusters=3,
        method="kmeans",
        feature="spherical",
        threshold=0.0,
        seed=0,
        projection="weighted-nmf",
        projection_dim=6,
    )
    # A bigger factorization budget fits the leaf centroids at least as well, whatever the head does
    coarse = betula_cluster.Betula(**kw, max_iter=100, projection_max_iter=3).fit(x)
    fine = betula_cluster.Betula(**kw, max_iter=100, projection_max_iter=100).fit(x)
    assert fine.reconstruction_err_ <= coarse.reconstruction_err_
    assert ari(fine.fit_predict(x), y) > 0.9


def test_projection_accessors_require_a_projection(nmf_topics):
    x, _ = nmf_topics
    est = betula_cluster.Betula(
        n_clusters=3, method="kmeans", feature="spherical", threshold=0.0, seed=0
    ).fit(x)
    with pytest.raises(ValueError, match="components_ is only available"):
        _ = est.components_
    with pytest.raises(ValueError, match="reconstruction_err_ is only available"):
        _ = est.reconstruction_err_


def test_projection_invalid_args():
    x = np.abs(np.random.default_rng(0).normal(size=(60, 8)))
    with pytest.raises(ValueError, match="projection must be"):
        betula_cluster.fit_predict(x, 3, method="kmeans", projection="bogus")
    with pytest.raises(ValueError, match="projection_max_iter must be"):
        betula_cluster.fit_predict(
            x, 3, method="kmeans", projection="weighted-nmf", projection_max_iter=0
        )
    with pytest.raises(ValueError, match="projection_dim must be"):
        betula_cluster.fit_predict(
            x, 3, method="kmeans", projection="weighted-nmf", projection_dim=0
        )


def test_directional_methods_force_normalization(sphere_blobs):
    x, y = sphere_blobs
    est = betula_cluster.Betula(method="vmf", n_clusters=3, threshold=0.05, max_leaves=300, seed=1)
    # get_params stays verbatim (normalize left False) so sklearn clone / set_params round-trip…
    assert est.get_params()["normalize"] is False
    # …yet non-unit input still clusters correctly: the engine normalizes for directional heads.
    labels = est.fit(x * 9.0).predict(x * 9.0)
    assert ari(labels, y) > 0.9


def test_directional_auto_threshold_pilots_on_normalized_data():
    rng = np.random.default_rng(5)
    d, k, per = 8, 3, 1800  # 5400 rows > the auto-threshold pilot cap (4000) → the pilot fires
    centers = rng.normal(size=(k, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    xs, ys = [], []
    for c, ctr in enumerate(centers):
        pts = ctr + 0.25 * rng.normal(size=(per, d))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        xs.append(pts)
        ys += [c] * per
    x, y = np.vstack(xs), np.array(ys)
    est = betula_cluster.Betula(
        method="vmf", n_clusters=3, threshold="auto", max_leaves=100, seed=1
    )
    labels = est.fit_predict(x)
    assert ari(labels, y) > 0.85


def test_scale_space_recovers_blobs_without_k(blobs):
    # scale-space picks the number of density modes by persistence — no n_clusters needed.
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x, method="scale-space", threshold=0.05, max_leaves=300, seed=1
    )
    assert n_labels(labels) == 4
    assert ari(labels, y) > 0.9


def test_spectral_separates_moons_where_kmeans_fails(moons):
    # The non-convex arms need a fine microcluster resolution for the affinity graph to follow the
    # manifold, so pair spectral with a small threshold (many leaves).
    x, y = moons
    kw = dict(n_clusters=2, threshold=0.004, max_leaves=600, seed=0)
    spectral = betula_cluster.fit_predict(x, method="spectral", **kw)
    kmeans = betula_cluster.fit_predict(x, method="kmeans", **kw)
    assert ari(spectral, y) > 0.9  # spectral recovers the two moons
    assert ari(kmeans, y) < 0.6  # a centroid head cuts straight across them


@pytest.mark.parametrize("method,resolution", [("leiden", 1.0), ("leiden-cpm", 0.03)])
def test_leiden_detects_communities_without_k(blobs, method, resolution):
    x, y = blobs
    # Leiden discovers the count from the microcluster graph — n_clusters is ignored. Pair it with a
    # moderate threshold; a fine graph over-splits (modularity's resolution limit). CPM's γ is on a
    # smaller, density scale.
    labels = betula_cluster.fit_predict(
        x, 99, method=method, threshold=0.3, max_leaves=400, resolution=resolution, seed=1
    )
    assert n_labels(labels) == 4  # four communities found despite n_clusters=99
    assert ari(labels, y) > 0.95


def test_leiden_resolution_controls_granularity(blobs):
    x, _ = blobs
    kw = dict(n_clusters=99, method="leiden", threshold=0.3, max_leaves=400, seed=1)
    coarse = n_labels(betula_cluster.fit_predict(x, resolution=1.0, **kw))
    fine = n_labels(betula_cluster.fit_predict(x, resolution=4.0, **kw))
    assert fine > coarse  # higher γ ⇒ more, smaller communities


def test_leiden_covariance_aware_recovers_blobs(blobs):
    # covariance_weight adds a log-Euclidean shape term to the Leiden affinity (feature="full");
    # on well-separated blobs it must recover the communities and not degrade them.
    x, y = blobs
    est = betula_cluster.Betula(
        n_clusters=99,
        feature="full",
        method="leiden",
        covariance_weight=0.3,
        threshold=0.3,
        max_leaves=400,
        seed=1,
    )
    labels = est.fit_predict(x)
    assert est.get_params()["covariance_weight"] == 0.3  # verbatim (sklearn clone/set_params)
    assert n_labels(labels) >= 4  # recovers the structure (the shape term may split a little finer)
    assert ari(labels, y) > 0.85


def test_leiden_tangent_aware_recovers_blobs(blobs):
    # tangent_weight adds a Grassmann subspace term (GeoBETULA); on well-separated blobs it must
    # still recover the communities. get_params stays verbatim for sklearn clone / set_params.
    x, y = blobs
    est = betula_cluster.Betula(
        n_clusters=99,
        feature="full",
        method="leiden",
        tangent_weight=0.5,
        tangent_rank=1,
        threshold=0.3,
        max_leaves=400,
        seed=1,
    )
    labels = est.fit_predict(x)
    assert est.get_params()["tangent_weight"] == 0.5
    assert est.get_params()["tangent_rank"] == 1
    assert n_labels(labels) >= 4
    assert ari(labels, y) > 0.85


@pytest.mark.parametrize("method", ["leiden", "leiden-cpm"])
def test_leiden_passes_default_to_the_single_pass_and_survive_a_round_trip(blobs, method):
    # One pass is the default and the labels of every earlier release: naming it changes nothing,
    # in the estimator or the free function. More passes start each from the previous partition.
    import pickle

    x, y = blobs
    kw = dict(method=method, threshold=0.3, max_leaves=400, seed=1)
    if method == "leiden-cpm":
        kw["resolution"] = 0.03
    one = betula_cluster.fit_predict(x, 99, **kw)
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, 99, n_iterations=1, **kw), one)
    np.testing.assert_array_equal(betula_cluster.Betula(n_clusters=99, **kw).fit_predict(x), one)
    for n_iterations in (2, -1):
        est = betula_cluster.Betula(n_clusters=99, n_iterations=n_iterations, **kw)
        labels = est.fit_predict(x)
        assert est.get_params()["n_iterations"] == n_iterations
        assert ari(labels, y) > 0.95  # well-separated blobs: further passes keep them
        np.testing.assert_array_equal(
            betula_cluster.fit_predict(x, 99, n_iterations=n_iterations, **kw), labels
        )
        restored = pickle.loads(pickle.dumps(est))
        assert restored.get_params()["n_iterations"] == n_iterations
        np.testing.assert_array_equal(restored.predict(x), est.predict(x))


@pytest.mark.parametrize("method", ["leiden", "leiden-cpm", "spectral"])
def test_the_mass_leaf_graph_is_opt_in_and_survives_a_round_trip(blobs, method, tmp_path):
    """``"unit"`` is the graph of every earlier release, so naming it changes nothing; ``"mass"``
    is a different graph, read the same way by both entry points and kept through a save."""
    import pickle

    x, y = blobs
    k = 4 if method == "spectral" else 99  # Leiden ignores it
    kw = dict(method=method, threshold=0.3, max_leaves=400, seed=1)
    if method == "leiden-cpm":
        kw["resolution"] = 0.03
    unit = betula_cluster.fit_predict(x, k, **kw)
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, k, leaf_graph="unit", **kw), unit)
    est = betula_cluster.Betula(n_clusters=k, leaf_graph="mass", **kw)
    labels = est.fit_predict(x)
    assert est.get_params()["leaf_graph"] == "mass"
    assert ari(labels, y) > 0.95
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, k, leaf_graph="mass", **kw), labels)
    path = tmp_path / "model.betula"
    est.save(str(path))
    for restored in (pickle.loads(pickle.dumps(est)), betula_cluster.Betula.load(str(path))):
        assert restored.get_params()["leaf_graph"] == "mass"
        np.testing.assert_array_equal(restored.predict(x), est.predict(x))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_rows_leaf_graph_is_read_alike_by_both_entry_points_and_kept_through_a_save(
    blobs, dtype, tmp_path
):
    """``"rows"`` counts the graph from the training rows: the one-shot function and the estimator
    count the same graph, a training row is labelled by its leaf's community, and a saved model
    predicts as the fitted one does."""
    import pickle

    x, y = blobs
    x = x.astype(dtype)
    kw = dict(method="leiden", threshold=0.3, max_leaves=400, seed=1, leaf_graph="rows")
    est = betula_cluster.Betula(**kw)
    labels = est.fit_predict(x)
    assert est.get_params()["leaf_graph"] == "rows"
    assert ari(labels, y) > 0.95
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, **kw), labels)
    np.testing.assert_array_equal(betula_cluster.Betula(**kw).fit(x).predict(x), labels)
    path = tmp_path / "model.betula"
    est.save(str(path))
    for restored in (pickle.loads(pickle.dumps(est)), betula_cluster.Betula.load(str(path))):
        assert restored.get_params()["leaf_graph"] == "rows"
        np.testing.assert_array_equal(restored.predict(x), labels)


def test_a_rows_head_model_holds_no_copy_of_the_leaf_means():
    """The rows head labels a row by its nearest leaf, and the tree already holds every leaf's
    mean: a saved model carries one label per leaf and no second copy of the means, so it is the
    size of the same tree saved with another head, not ``n_leaves × d × 8`` bytes larger."""
    import pickle

    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 32))
    kw = dict(method="leiden", threshold=0.0, max_leaves=800, seed=0)
    rows = betula_cluster.Betula(leaf_graph="rows", **kw).fit(x)
    unit = betula_cluster.Betula(leaf_graph="unit", **kw).fit(x)
    copy = rows.n_leaves_ * x.shape[1] * 8
    assert len(pickle.dumps(rows)) - len(pickle.dumps(unit)) < copy / 8


_LATTICE_ROWS_KW = dict(method="leiden", threshold=0.0, max_leaves=150, seed=0, leaf_graph="rows")


def _lattice():
    """Rows on a small integer lattice, most of them repeated: many sit equally near two leaves."""
    return np.random.default_rng(3).integers(0, 5, size=(3000, 4))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_rows_head_labels_a_tied_row_alike_through_every_route(dtype, tmp_path):
    """``fit_predict``, the one-shot ``fit_predict``, ``fit().predict`` and a reloaded model answer
    each row of the lattice with the same leaf, so with the same label."""
    import pickle

    x = _lattice().astype(dtype)
    est = betula_cluster.Betula(**_LATTICE_ROWS_KW)
    labels = est.fit_predict(x)
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, **_LATTICE_ROWS_KW), labels)
    np.testing.assert_array_equal(
        betula_cluster.Betula(**_LATTICE_ROWS_KW).fit(x).predict(x), labels
    )
    path = tmp_path / "model.betula"
    est.save(str(path))
    for restored in (pickle.loads(pickle.dumps(est)), betula_cluster.Betula.load(str(path))):
        np.testing.assert_array_equal(restored.predict(x), labels)


def test_the_rows_head_labels_a_sparse_row_as_its_dense_twin():
    """A CSR ``predict`` on a rows-head model expands each row and asks the tree the same question
    the dense route asks."""
    sparse = pytest.importorskip("scipy.sparse")
    x = _lattice().astype(np.float64)
    est = betula_cluster.Betula(**_LATTICE_ROWS_KW).fit(x)
    np.testing.assert_array_equal(est.predict(sparse.csr_matrix(x)), est.predict(x))


def test_the_rows_leaf_graph_refuses_a_fit_with_no_dense_rows_to_count(blobs):
    """The graph needs every row the tree holds: a stream after a ``fit()`` holds rows no count
    saw, and a decayed stream forgets rows the counts would keep; a projection moves the head off
    the rows' space; the spectral head does not read this graph, and CPM's resolution has no
    size-free meaning on it."""
    x, _ = blobs
    est = betula_cluster.Betula(method="leiden", leaf_graph="rows").fit(x[:1000])
    est.partial_fit(x[1000:])
    with pytest.raises(ValueError, match="only if it counted every row the tree holds"):
        est.partial_fit()
    decayed = betula_cluster.Betula(method="leiden", leaf_graph="rows", decay=0.9)
    decayed.partial_fit(x)
    with pytest.raises(ValueError, match="at decay=1"):
        decayed.partial_fit()
    with pytest.raises(ValueError, match="cannot be combined with a projection"):
        betula_cluster.Betula(method="leiden", leaf_graph="rows", projection="svd").fit(x)
    with pytest.raises(ValueError, match="cannot be combined with a projection"):
        betula_cluster.fit_predict(x, method="leiden", leaf_graph="rows", projection="svd")
    for method in ("spectral", "leiden-cpm"):
        with pytest.raises(ValueError, match=f"read only by 'leiden', not by method='{method}'"):
            betula_cluster.fit_predict(x, 3, method=method, leaf_graph="rows")


@pytest.mark.parametrize("leaf_graph", ["unit", "mass", "rows"])
def test_an_auto_resolution_finds_n_clusters_communities_and_survives_a_round_trip(
    blobs, leaf_graph, tmp_path
):
    """``resolution="auto"`` searches the modularity resolution for ``n_clusters`` communities:
    on the four separated blobs it splits them into six when asked, and returns the four when
    asked for four; both entry points agree, and a saved model keeps the spelling. (Fewer than four
    cannot be had: the blobs' leaf graph has four components, and Leiden never joins two.)"""
    import pickle

    x, y = blobs
    kw = dict(method="leiden", threshold=0.0, max_leaves=400, seed=1, leaf_graph=leaf_graph)
    for k in (6, 4):
        est = betula_cluster.Betula(n_clusters=k, resolution="auto", **kw)
        labels = est.fit_predict(x)
        assert est.get_params()["resolution"] == "auto"
        counts = np.bincount(labels)
        assert (counts >= 0.005 * len(x)).sum() == k
        np.testing.assert_array_equal(
            betula_cluster.fit_predict(x, k, resolution="auto", **kw), labels
        )
    assert ari(labels, y) > 0.95
    path = tmp_path / "model.betula"
    est.save(str(path))
    for restored in (pickle.loads(pickle.dumps(est)), betula_cluster.Betula.load(str(path))):
        assert restored.get_params()["resolution"] == "auto"
        np.testing.assert_array_equal(restored.predict(x), est.predict(x))


def test_an_auto_resolution_is_refused_where_it_has_no_meaning(blobs):
    x, _ = blobs
    for method in ("leiden-cpm", "kmeans"):
        with pytest.raises(ValueError, match=f"read only by 'leiden', not by method='{method}'"):
            betula_cluster.fit_predict(x, 3, method=method, resolution="auto")
        with pytest.raises(ValueError, match=f"read only by 'leiden', not by method='{method}'"):
            betula_cluster.Betula(n_clusters=3, method=method, resolution="auto").fit(x)
    with pytest.raises(ValueError, match="n_clusters must be at least 1"):
        betula_cluster.Betula(n_clusters=0, method="leiden", resolution="auto").fit(x)
    with pytest.raises(
        ValueError, match="resolution must be a number, 'auto' or 'stable', got 'high'"
    ):
        betula_cluster.fit_predict(x, 3, method="leiden", resolution="high")


def test_a_stable_resolution_finds_touching_blobs_and_survives_a_round_trip(tmp_path):
    """``resolution="stable"`` needs no count: on three touching planar blobs γ = 1 cuts every blob
    into patches, and the rule returns the blobs. Both entry points agree, and a saved model keeps
    the spelling."""
    import pickle

    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(c, 1.0, (1000, 2)) for c in ([0, 0], [8, 0], [4, 7])])
    y = np.repeat(np.arange(3), 1000)
    kw = dict(method="leiden", leaf_graph="rows", threshold=0.0, max_leaves=400, seed=1)
    assert ari(betula_cluster.Betula(**kw).fit_predict(x), y) < 0.5
    est = betula_cluster.Betula(resolution="stable", **kw)
    labels = est.fit_predict(x)
    assert est.get_params()["resolution"] == "stable"
    assert ari(labels, y) > 0.99
    np.testing.assert_array_equal(
        betula_cluster.fit_predict(x, 3, resolution="stable", **kw), labels
    )
    path = tmp_path / "model.betula"
    est.save(str(path))
    for restored in (pickle.loads(pickle.dumps(est)), betula_cluster.Betula.load(str(path))):
        assert restored.get_params()["resolution"] == "stable"
        np.testing.assert_array_equal(restored.predict(x), est.predict(x))


def test_a_stable_resolution_is_refused_off_the_rows_graph(blobs):
    x, _ = blobs
    for method, leaf_graph in (("leiden", "unit"), ("leiden", "mass"), ("kmeans", "unit")):
        expected = f"not by method='{method}' with leaf_graph='{leaf_graph}'"
        with pytest.raises(ValueError, match=expected):
            betula_cluster.fit_predict(
                x, 3, method=method, leaf_graph=leaf_graph, resolution="stable"
            )
        with pytest.raises(ValueError, match=expected):
            betula_cluster.Betula(
                n_clusters=3, method=method, leaf_graph=leaf_graph, resolution="stable"
            ).fit(x)


_TIED_ROWS_SCRIPT = """
import betula_cluster
import numpy as np

x = np.round(np.random.default_rng(35).normal(size=(120, 8)), 2)
print(len(betula_cluster.Betula(method="leiden", leaf_graph="rows", seed=3).fit_predict(x)))
"""


def test_the_rows_graph_fit_returns_where_the_local_move_cycles_on_a_tie():
    """On these 120 rows the rows-graph Leiden fit at the default resolution never returned: the
    graph's weights count rows, so two gains can tie exactly, and on such a tie the rounded running
    totals kept the local move cycling. A subprocess, so a loop that never ends fails the test
    instead of hanging the suite."""
    done = subprocess.run(
        [sys.executable, "-c", _TIED_ROWS_SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert done.stdout.strip() == "120"


def test_the_rows_leaf_graph_refuses_sparse_rows(blobs):
    sparse = pytest.importorskip("scipy.sparse")
    x, _ = blobs
    with pytest.raises(ValueError, match="a sparse fit is not supported"):
        betula_cluster.Betula(method="leiden", leaf_graph="rows").fit(sparse.csr_matrix(x))
    est = betula_cluster.Betula(method="leiden", leaf_graph="rows").partial_fit(x[:1000])
    assert est._est._row_graph() is not None
    est.partial_fit(sparse.csr_matrix(x[1000:]))
    assert est._est._row_graph() is None
    with pytest.raises(ValueError, match="only if it counted every row the tree holds"):
        est.partial_fit()


_STREAM_ROWS_KW = dict(method="leiden", leaf_graph="rows", n_clusters=4, resolution="auto", seed=1)


def _named_after_each_insert(est, x):
    """Stream ``x`` one row per call, and count the rows graph as F-25 defines it from the outside:
    each row names its five nearest leaves of the tree right after its own insert, nearest first,
    ties to the lower index, and a pair of leaves one row names gains one count."""
    named = np.zeros(0, dtype=np.int64)
    pairs = collections.Counter()
    for row in x:
        est.partial_fit(row[None, :])
        centres = np.asarray(est.microcluster_centers_)
        d = ((centres - row) ** 2).sum(1)
        top = np.lexsort((np.arange(len(d)), d))[:5]
        named = np.r_[named, np.zeros(len(centres) - len(named), dtype=np.int64)]
        named[top] += 1
        pairs.update((min(a, b), max(a, b)) for a, b in itertools.combinations(top.tolist(), 2))
    return named.tolist(), sorted((a, b, c) for (a, b), c in pairs.items())


def test_a_stream_counts_the_rows_graph_each_row_names_after_its_own_insert(blobs):
    """With no rebuild every leaf keeps its index, so the counts are exactly what the names given
    right after each insert add up to, whatever the stream's cut into calls; ``partial_fit(None)``
    runs the head on them, and the head finds the blobs."""
    x, y = blobs
    rng = np.random.default_rng(0)
    order = rng.permutation(len(x))[:400]
    x, y = x[order], y[order]
    kw = dict(_STREAM_ROWS_KW, threshold=0.3, max_leaves=1000)
    one_by_one = betula_cluster.Betula(**kw)
    want = _named_after_each_insert(one_by_one, x)
    assert one_by_one.n_rebuilds_ == 0
    named, pairs = one_by_one._est._row_graph()
    assert (named, [tuple(p) for p in pairs]) == want
    chunked = betula_cluster.Betula(**kw)
    for part in np.array_split(x, 7):
        chunked.partial_fit(part)
    assert chunked._est._row_graph() == one_by_one._est._row_graph()
    one_by_one.partial_fit()
    chunked.partial_fit()
    np.testing.assert_array_equal(chunked.predict(x), one_by_one.predict(x))
    assert ari(one_by_one.predict(x), y) > 0.95


def test_a_stream_rows_graph_follows_the_rebuilds(blobs):
    """At 40 leaves the tree rebuilds about ten times, and every rebuild merges and renumbers
    leaves. The counts follow: one per leaf, every name kept (a merge only turns a pair into a
    loop), a graph independent of how the stream was cut into calls, and a head that still
    finds the blobs."""
    x, y = blobs
    order = np.random.default_rng(1).permutation(len(x))
    x, y = x[order], y[order]
    kw = dict(_STREAM_ROWS_KW, threshold=0.0, max_leaves=40)
    whole = betula_cluster.Betula(**kw).partial_fit(x)
    assert whole.n_rebuilds_ >= 5
    named, pairs = whole._est._row_graph()
    assert len(named) == whole.n_leaves_
    # The first four rows name the one to four leaves there are; every later row names five.
    assert sum(named) == 1 + 2 + 3 + 4 + 5 * (len(x) - 4)
    assert all(a < b < len(named) and c > 0 for a, b, c in pairs)
    assert sum(c for _, _, c in pairs) < 10 * len(x)
    cut = betula_cluster.Betula(**kw)
    for part in np.array_split(x, 13):
        cut.partial_fit(part)
    assert cut._est._row_graph() == whole._est._row_graph()
    whole.partial_fit()
    assert ari(whole.predict(x), y) > 0.95


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_stream_rows_graph_survives_a_save_mid_stream(blobs, dtype, tmp_path):
    """A stream saved, loaded and continued counts the graph the uninterrupted stream counts, and
    the file is schema 5 -- before and after the head ran -- so a build that cannot carry the
    counts refuses it instead of resuming on an empty graph."""
    import pickle

    x, _ = blobs
    x = x[np.random.default_rng(2).permutation(len(x))].astype(dtype)
    kw = dict(_STREAM_ROWS_KW, threshold=0.0, max_leaves=80)
    straight = betula_cluster.Betula(**kw).partial_fit(x[:1000]).partial_fit(x[1000:])
    paused = betula_cluster.Betula(**kw).partial_fit(x[:1000])
    assert _schema_version(paused, tmp_path) == 5
    path = tmp_path / "paused.betula"
    paused.save(str(path))
    for resumed in (betula_cluster.Betula.load(str(path)), pickle.loads(pickle.dumps(paused))):
        resumed.partial_fit(x[1000:])
        assert resumed._est._row_graph() == straight._est._row_graph()
    straight.partial_fit()
    resumed.partial_fit()
    np.testing.assert_array_equal(resumed.predict(x), straight.predict(x))
    assert _schema_version(straight, tmp_path) == 5
    restored = pickle.loads(pickle.dumps(straight))
    np.testing.assert_array_equal(restored.predict(x), straight.predict(x))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (+1, "corrupt model: a stream's rows graph needs"),
        (-1, "the rows graph lists pair"),
    ],
)
def test_a_file_whose_rows_graph_does_not_fit_its_tree_is_refused(blobs, tmp_path, change, message):
    """The counts are input like the tree: one count per leaf, and no pair past the last leaf,
    or the head would index past them."""
    import gzip

    x, _ = blobs
    est = betula_cluster.Betula(**_STREAM_ROWS_KW, max_leaves=80).partial_fit(x)
    path = tmp_path / "model.betula"
    est.save(str(path))
    plain = bytearray(gzip.decompress(path.read_bytes()))
    i = plain.index(b"\x65named")  # CBOR text key "named", then its array header
    assert plain[i + 6] == 0x98, "a one-byte array length; this patch assumes it"
    plain[i + 7] += change
    if change > 0:
        plain.insert(i + 8, 0)  # a leaf the tree does not have, named by no row
    else:
        width = {0x18: 2, 0x19: 3, 0x1A: 5, 0x1B: 9}.get(plain[i + 8], 1)  # CBOR unsigned int
        del plain[i + 8 : i + 8 + width]  # the first leaf's count
    path.write_bytes(gzip.compress(bytes(plain), 1))
    with pytest.raises(ValueError, match=message):
        betula_cluster.Betula.load(str(path))


def test_a_schema_4_file_that_carries_a_rows_graph_is_refused(blobs, tmp_path):
    import gzip

    x, _ = blobs
    est = betula_cluster.Betula(**_STREAM_ROWS_KW, max_leaves=80).partial_fit(x).partial_fit()
    path = tmp_path / "model.betula"
    est.save(str(path))
    plain = bytearray(gzip.decompress(path.read_bytes()))
    assert plain[:2] == b"\x82\x05", "a (version 5, estimator) pair"
    plain[1] = 0x04
    path.write_bytes(gzip.compress(bytes(plain), 1))
    with pytest.raises(ValueError, match="corrupt model: a version 4 file with a stream's rows"):
        betula_cluster.Betula.load(str(path))


def test_a_stream_file_from_a_build_before_the_counts_loads_and_refuses_the_head():
    """A stream saved by a build that kept no counts (schema 2) still loads and streams on; the
    head refuses, since the tree holds rows no count saw, and a refit recovers.

    Regenerate with `tests/data/gen_rows_stream_snapshot.py`, whose docstring carries the
    invocation."""
    import gzip
    from pathlib import Path

    path = Path(__file__).parent / "data" / "v2_rows_stream_a2c42d8.betula"
    plain = gzip.decompress(path.read_bytes())
    assert plain[:2] == b"\x82\x02", "a (version 2, estimator) pair"
    assert b"row_counts" not in plain, "written by a build that keeps the counts"
    est = betula_cluster.Betula.load(str(path))
    assert est.get_params()["leaf_graph"] == "rows"
    assert est._est._row_graph() is None
    more = np.random.default_rng(1).normal(size=(50, 2))
    est.partial_fit(more)
    with pytest.raises(ValueError, match="only if it counted every row the tree holds"):
        est.partial_fit()
    assert est.fit_predict(more).shape == (50,)


def test_a_shared_vmf_kappa_is_opt_in_and_survives_a_round_trip(blobs, tmp_path):
    """``"free"`` is the vMF head of every earlier release, so naming it changes nothing;
    ``"shared"`` is read the same way by both entry points and kept through a save."""
    import pickle

    x, _ = blobs
    kw = dict(method="vmf", max_leaves=200, seed=1)
    free = betula_cluster.fit_predict(x, 3, **kw)
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, 3, kappa="free", **kw), free)
    est = betula_cluster.Betula(n_clusters=3, kappa="shared", **kw)
    labels = est.fit_predict(x)
    assert est.get_params()["kappa"] == "shared"
    assert "kappa='shared'" in repr(est)
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, 3, kappa="shared", **kw), labels)
    path = tmp_path / "model.betula"
    est.save(str(path))
    for restored in (pickle.loads(pickle.dumps(est)), betula_cluster.Betula.load(str(path))):
        assert restored.get_params()["kappa"] == "shared"
        np.testing.assert_array_equal(restored.predict(x), est.predict(x))


def test_hartigan_moves_are_opt_in_and_survive_a_round_trip(tmp_path):
    """Off is the k-means head of every earlier release; on, the head ends on single-leaf moves
    that lower the inertia, read the same way by both entry points and kept through a save."""
    import pickle

    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, (3000, 2))
    kw = dict(method="kmeans", max_leaves=400, seed=1)
    plain = betula_cluster.fit_predict(x, 40, **kw)
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, 40, hartigan=False, **kw), plain)
    est = betula_cluster.Betula(n_clusters=40, hartigan=True, **kw)
    labels = est.fit_predict(x)
    assert est.get_params()["hartigan"] is True
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, 40, hartigan=True, **kw), labels)

    def sse(lab):
        return sum(((x[lab == c] - x[lab == c].mean(0)) ** 2).sum() for c in np.unique(lab))

    assert sse(labels) < sse(plain)
    path = tmp_path / "model.betula"
    est.save(str(path))
    for restored in (pickle.loads(pickle.dumps(est)), betula_cluster.Betula.load(str(path))):
        assert restored.get_params()["hartigan"] is True
        np.testing.assert_array_equal(restored.predict(x), est.predict(x))


def test_equal_size_evens_out_unequal_groups_and_survives_a_round_trip(tmp_path):
    """Four groups of 4000/1000/600/400 rows: plain k-means returns the groups, equal-size k-means
    returns four clusters of ~1500 rows. Every row carries its leaf's label, so `fit_predict`,
    `predict` and the functional entry point agree, and the setting outlives a save."""
    import pickle

    rng = np.random.default_rng(0)
    sizes = [((0, 0), 4000), ((6, 0), 1000), ((0, 6), 600), ((6, 6), 400)]
    x = np.vstack([rng.normal(c, 0.5, (n, 2)) for c, n in sizes])
    kw = dict(method="kmeans", max_leaves=400, seed=0)
    plain = np.bincount(betula_cluster.fit_predict(x, 4, **kw))
    assert plain.max() / plain.min() > 5
    est = betula_cluster.Betula(n_clusters=4, equal_size=True, **kw)
    labels = est.fit_predict(x)
    counts = np.bincount(labels)
    assert counts.max() / counts.min() < 1.1
    assert est.get_params()["equal_size"] is True
    np.testing.assert_array_equal(est.predict(x), labels)
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, 4, equal_size=True, **kw), labels)
    path = tmp_path / "model.betula"
    est.save(str(path))
    for restored in (pickle.loads(pickle.dumps(est)), betula_cluster.Betula.load(str(path))):
        assert restored.get_params()["equal_size"] is True
        np.testing.assert_array_equal(restored.predict(x), labels)


@pytest.mark.parametrize(
    "extra,match",
    [
        (dict(hartigan=True), "hartigan and equal_size"),
        (dict(refine=2), "refine cannot be combined"),
        (dict(projection="svd", projection_dim=1), "projection cannot be combined"),
    ],
)
def test_equal_size_refuses_the_keywords_that_relabel_rows(blobs, extra, match):
    x, _ = blobs
    with pytest.raises(ValueError, match=match):
        betula_cluster.Betula(n_clusters=4, method="kmeans", equal_size=True, **extra).fit(x)
    with pytest.raises(ValueError, match=match):
        betula_cluster.fit_predict(x, 4, method="kmeans", equal_size=True, **extra)


def test_an_unknown_kappa_is_refused_at_both_entry_points(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="kappa must be 'free' or 'shared', got 'tied'"):
        betula_cluster.fit_predict(x, method="vmf", kappa="tied")
    with pytest.raises(ValueError, match="kappa must be 'free' or 'shared', got 'tied'"):
        betula_cluster.Betula(method="vmf", kappa="tied").fit(x)


def test_an_unknown_leaf_graph_is_refused_at_both_entry_points(blobs):
    x, _ = blobs
    with pytest.raises(
        ValueError, match="leaf_graph must be 'unit', 'mass' or 'rows', got 'points'"
    ):
        betula_cluster.fit_predict(x, method="leiden", leaf_graph="points")
    with pytest.raises(
        ValueError, match="leaf_graph must be 'unit', 'mass' or 'rows', got 'points'"
    ):
        betula_cluster.Betula(method="leiden", leaf_graph="points").fit(x)


def test_zero_leiden_passes_are_refused_at_both_entry_points(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="n_iterations must be a positive pass count"):
        betula_cluster.fit_predict(x, method="leiden", n_iterations=0)
    with pytest.raises(ValueError, match="n_iterations must be a positive pass count"):
        betula_cluster.Betula(method="leiden", n_iterations=0).fit(x)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_column_major_array_is_read_as_rows_and_not_as_its_transpose(blobs, dtype):
    """A column-major array is *contiguous*, so the zero-copy ingest could borrow its buffer and
    then index it row-major — which reads the transpose and clusters a scrambled dataset with no
    error anywhere. It is not an exotic input: `fetch_openml`, `np.asfortranarray`, and interop with
    R or Julia all produce one. The assertion is equality, not similarity: the same values in a
    different memory layout are the same data, so anything short of identical labels is the bug."""
    x, _ = blobs
    x = x.astype(dtype)
    kw = dict(method="kmeans", max_leaves=200, seed=0)
    c = betula_cluster.fit_predict(np.ascontiguousarray(x), 4, **kw)
    f = betula_cluster.fit_predict(np.asfortranarray(x), 4, **kw)
    assert np.array_equal(c, f)

    # `predict` re-enters through the same boundary, and on a fitted model rather than a fresh one.
    est = betula_cluster.Betula(n_clusters=4, **kw).fit(np.ascontiguousarray(x))
    assert np.array_equal(est.predict(np.ascontiguousarray(x)), est.predict(np.asfortranarray(x)))

    # The summary itself, not only the labels: a transposed read shows up as leaves that no row is
    # anywhere near, which is what made the wrong answer look like a clustering rather than a crash.
    a = betula_cluster.Betula(n_clusters=4, **kw).fit(np.ascontiguousarray(x)).export_coreset()
    b = betula_cluster.Betula(n_clusters=4, **kw).fit(np.asfortranarray(x)).export_coreset()
    assert np.allclose(a.centers, b.centers)
    assert np.array_equal(a.weights, b.weights)


def test_the_answer_depends_on_the_values_and_not_on_how_numpy_stores_them(blobs):
    """The column-major defect above was one member of a class: an input numpy accepts, that the
    boundary reads through the wrong stride assumption, and that fails by returning a plausible
    wrong answer instead of an error. The benchmark harness could never catch it — every dataset in
    `bench/` arrives C-contiguous, so one layout was all that was ever exercised. This pins the rest
    of the class in one place, and the last case is here because the honest response to a
    representation the engine cannot read is a refusal, not a reinterpretation."""
    x, _ = blobs
    kw = dict(method="kmeans", max_leaves=200, seed=0)
    base = betula_cluster.fit_predict(np.ascontiguousarray(x), 4, **kw)
    for tag, arr in (
        ("column-major", np.asfortranarray(x)),
        ("strided view", np.repeat(x, 2, axis=0)[::2]),
        ("non-owning slice", np.vstack([x, x])[: len(x)]),
        ("double transpose", x.T.T),
        ("explicit little-endian", x.astype("<f8")),
    ):
        assert np.array_equal(base, betula_cluster.fit_predict(arr, 4, **kw)), tag

    with pytest.raises(ValueError, match="float32 or float64"):
        betula_cluster.fit_predict(x.astype(">f8"), 4, **kw)


def test_float32_reproduces_float64_on_normal_range(blobs):
    x, y = blobs
    kw = dict(feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1)
    l64 = betula_cluster.fit_predict(x, 4, **kw)
    l32 = betula_cluster.fit_predict(x.astype(np.float32), 4, **kw)
    assert np.asarray(l32).dtype == np.int64
    assert ari(l64, y) > 0.95 and ari(l32, y) > 0.95
    assert ari(l32, l64) > 0.99  # f32 path agrees with f64 on moderate-range data


@pytest.mark.parametrize(
    "absorb",
    ["euclidean", "manhattan", "average", "diameter", "ward", "radius", "chi2", "subspace"],
)
def test_absorption_modes_recover_blobs(blobs, absorb):
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x,
        4,
        feature="diagonal",
        method="gmm",
        absorb=absorb,
        chi2_scale=0.5,
        max_leaves=300,
        seed=1,  # within-cluster var ≈ 0.36
    )
    assert ari(labels, y) > 0.95


def test_chi2_absorption_composes_with_float32(blobs):
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x.astype(np.float32),
        4,
        feature="diagonal",
        method="gmm",
        absorb="chi2",
        chi2_p=0.9,
        chi2_scale=0.5,
        max_leaves=300,
        seed=1,
    )
    assert ari(labels, y) > 0.95


def test_chi2_without_scale_raises(blobs):
    x, _ = blobs
    with pytest.raises(ValueError):
        betula_cluster.fit_predict(x, 4, method="gmm", absorb="chi2")  # chi2_scale defaults to 0


def test_subspace_without_scale_raises(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match=r"subspace"):
        betula_cluster.fit_predict(x, 4, method="gmm", absorb="subspace")


def _concentric_subspaces(n, d, k, rank, seed):
    """k clusters sharing one centre, each isotropic inside its own random rank-`rank` subspace.

    Every centroid coincides, so a gate that reads only the distance to a leaf's mean has no signal
    to work with and only the orientation of the leaf's own basis can separate them.
    """
    rng = np.random.default_rng(seed)
    blocks, truth = [], []
    for i in range(k):
        basis = np.linalg.qr(rng.standard_normal((d, rank)))[0].T
        blocks.append(
            rng.standard_normal((n // k, rank)) @ basis + 0.05 * rng.standard_normal((n // k, d))
        )
        truth.append(np.full(n // k, i))
    x = np.vstack(blocks)
    return (x - x.mean(0)) / (x.std(0) + 1e-12), np.concatenate(truth)


def _leaf_purity(truth, leaves):
    """Weighted fraction of points sharing their leaf's majority true class."""
    by_leaf = collections.defaultdict(collections.Counter)
    for t, leaf in zip(map(int, truth), map(int, leaves), strict=True):
        by_leaf[leaf][t] += 1
    return sum(c.most_common(1)[0][1] for c in by_leaf.values()) / len(truth)


def test_subspace_gate_beats_the_gate_it_refines_where_only_orientation_separates():
    """`absorb="subspace"` is the χ² gate read on the leaf's own basis, so it has to beat that gate
    read on a diagonal variance — and beat a plain distance too, or the basis is not what did it.

    The fixture is eight rank-3 subspaces through one shared centre in 60 dimensions at a 40×
    compression ratio. Its predecessor (three subspaces in 40 dimensions at 300 leaves for 3000
    rows) stopped discriminating once the rebuild started ranking merges by cost: ten points per
    leaf resolves the subspaces whatever the criterion, and all four gates landed in one 0.961-0.978
    band. Compression is the axis that matters, not the ambient dimension. Measured over seeds 0-6
    on this fixture, subspace wins **7 of 7 against both**: against chi2 by +0.207 mean and +0.123
    worst, against euclidean by +0.093 and +0.064, with the seed ranges disjoint in both cases
    (subspace 0.666-0.765, euclidean 0.582-0.662, chi2 0.423-0.578)."""
    x, truth = _concentric_subspaces(2000, 60, 8, 3, seed=0)
    got = {}
    for absorb in ("euclidean", "chi2", "subspace"):
        est = betula_cluster.Betula(
            n_clusters=8,
            feature="fd",
            method="kmeans",
            absorb=absorb,
            chi2_scale=0.01,
            max_leaves=50,
            seed=0,
        )
        est.fit(x)
        got[absorb] = (_leaf_purity(truth, est.assign_microclusters(x)), est.n_leaves_)
    (pure_euc, n_euc), (pure_chi2, n_chi2), (pure_sub, n_sub) = (
        got["euclidean"],
        got["chi2"],
        got["subspace"],
    )
    # A gate that merely splits more finely buys purity for free, so the counts have to stay close.
    assert n_sub <= 1.3 * min(n_chi2, n_euc), f"subspace bought purity with leaves: {n_sub}"
    # Margins well inside the 7-seed worst cases above, so this pins the ordering, not the values.
    assert pure_sub - pure_chi2 > 0.08, f"subspace {pure_sub:.4f} vs chi2 {pure_chi2:.4f}"
    assert pure_sub - pure_euc > 0.03, f"subspace {pure_sub:.4f} vs euclidean {pure_euc:.4f}"


def test_mppca_separates_subspaces_a_diagonal_covariance_cannot():
    """The head's reason to exist, on the fixture that isolates it.

    Every cluster shares one centre and every per-dimension variance, so neither the centroid nor a
    diagonal covariance carries any signal — only the orientation of the subspace does. `gmm` has to
    fail here and `mppca` has to succeed, at the same leaves and the same seed.
    """
    x, truth = _concentric_subspaces(6000, 40, 3, 3, seed=0)
    got = {}
    for method, kw in (("gmm", {}), ("mppca", {"rank": 3})):
        est = betula_cluster.Betula(
            n_clusters=3, feature="fd", method=method, max_leaves=300, seed=0, **kw
        )
        got[method] = ari(est.fit_predict(x), truth)
    assert got["gmm"] < 0.3, f"diagonal ARI {got['gmm']:.4f}: fixture is not discriminating"
    assert got["mppca"] > 0.9, f"mppca ARI {got['mppca']:.4f}"


def test_mppca_rank_is_clamped_below_the_dimension(blobs):
    """`rank >= dim` would leave no isotropic residual for σ² to explain. The head clamps rather
    than erroring, so a caller who asks for more subspace than the data has still gets a fit."""
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x, 4, feature="fd", method="mppca", rank=64, threshold=0.05, max_leaves=300, seed=1
    )
    assert ari(labels, y) > 0.95


def test_mppca_rank_zero_is_a_spherical_mixture(blobs):
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x, 4, feature="fd", method="mppca", rank=0, threshold=0.05, max_leaves=300, seed=1
    )
    assert ari(labels, y) > 0.95


# ── the factor-analyser head (mfa) ──


@pytest.fixture(scope="module")
def heteroscedastic():
    """Three clusters separated on a quiet axis, with two loud axes carrying no signal.

    The scales span 13x, which is the case a single ``σ²`` cannot express: fitted to the whole
    residual it is dominated by the loud axes, and the separation on the tight one drowns.
    """
    rng = np.random.default_rng(0)
    sd = np.array([0.12, 0.12, 0.35, 0.35, 1.6, 1.6])
    xs, ys = [], []
    for c, offset in enumerate((0.0, 2.0, -2.0)):
        z = rng.normal(size=(2000, 1))
        block = rng.normal(size=(2000, 6)) * sd
        block[:, 2:4] += 0.8 * z
        block[:, 0] += offset
        xs.append(block)
        ys += [c] * 2000
    return np.vstack(xs), np.array(ys)


def test_mfa_reads_a_quiet_axis_an_isotropic_residual_drowns(heteroscedastic):
    """The head's reason to exist, end to end and against the three heads around it.

    ``mppca`` averages one ``σ²`` over axes whose variances differ by 13x, so the separation on the
    tight axis is swamped. ``gmm`` scales per axis but cannot represent the shared factor tilting
    axes 2-3. ``diag(ψ)`` plus one factor does both — and ties ``gmm-full`` at 18 parameters per
    component against its 27.
    """
    x, truth = heteroscedastic
    got = {}
    for method in ("mfa", "mppca", "gmm", "gmm-full"):
        est = betula_cluster.Betula(
            n_clusters=3,
            feature="full",
            method=method,
            # `rank` is the subspace dimension of the two factor heads and nothing to the other
            # two, which now refuse it rather than ignoring it.
            **({"rank": 1} if method in ("mfa", "mppca") else {}),
            threshold=0.05,
            max_leaves=1000,
            seed=0,
        )
        got[method] = ari(est.fit_predict(x), truth)
    assert got["mppca"] < 0.6, f"mppca {got['mppca']:.4f}: fixture no longer discriminates"
    assert got["gmm"] < 0.7, f"gmm {got['gmm']:.4f}: fixture no longer discriminates"
    assert got["mfa"] > 0.9, f"mfa {got['mfa']:.4f}"


def test_mfa_predict_proba_is_a_true_posterior(heteroscedastic):
    x, _truth = heteroscedastic
    est = betula_cluster.Betula(
        n_clusters=3, feature="full", method="mfa", rank=1, max_leaves=1000, seed=0
    ).fit(x)
    p = est.predict_proba(x[:500])
    assert p.shape == (500, 3)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_array_equal(np.argmax(p, axis=1), est.predict(x[:500]))


def test_mfa_rank_zero_is_a_diagonal_mixture(blobs):
    """``rank=0`` leaves no subspace, so the head is a diagonal Gaussian mixture — the bottom rung
    of the ladder, reachable rather than an error."""
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x, 4, feature="full", method="mfa", rank=0, threshold=0.05, max_leaves=300, seed=1
    )
    assert ari(labels, y) > 0.95


def test_mfa_rank_is_clamped_below_the_dimension(blobs):
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x, 4, feature="full", method="mfa", rank=64, threshold=0.05, max_leaves=300, seed=1
    )
    assert ari(labels, y) > 0.95


@pytest.mark.parametrize("distance", ["euclidean", "manhattan", "ward", "average"])
def test_routing_distance_modes(blobs, distance):
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x,
        4,
        feature="diagonal",
        method="gmm",
        distance=distance,
        threshold=0.05,
        max_leaves=300,
        seed=1,
    )
    assert ari(labels, y) > 0.9


def test_invalid_distance_raises(blobs):
    x, _ = blobs
    with pytest.raises(ValueError):
        betula_cluster.fit_predict(x, distance="bogus")


@pytest.mark.parametrize("n_shards", [1, 4])
def test_parallel_build_recovers_blobs(blobs, n_shards):
    x, y = blobs
    labels = betula_cluster.fit_predict(
        x,
        4,
        feature="diagonal",
        method="gmm",
        threshold=0.05,
        max_leaves=300,
        seed=1,
        n_shards=n_shards,
    )
    assert ari(labels, y) > 0.95  # parallel shard+merge gives a valid summary, clusters recover


def test_streaming_decay_runs(blobs):
    x, y = blobs
    est = betula_cluster.Betula(
        n_clusters=4,
        feature="diagonal",
        method="gmm",
        decay=0.9,
        threshold=0.05,
        max_leaves=300,
        seed=1,
    )
    for chunk in np.array_split(x, 4):
        est.partial_fit(chunk)
    est.partial_fit()
    assert ari(est.predict(x), y) > 0.9  # decay weights recent chunks; static blobs still recover


def test_hdbscan_separates_moons(moons):
    x, y = moons
    labels = betula_cluster.fit_predict(
        x,
        method="hdbscan",
        threshold=0.01,
        max_leaves=3000,
        min_samples=5,
        min_cluster_size=5,
    )
    assert n_labels(labels) >= 2
    assert ari(labels, y) > 0.9


def test_hdbscan_graph_degree_recovers_the_exact_partition(moons):
    """`graph_degree > 0` swaps the complete graph for a bounded-degree proximity graph. The
    approximation is in which edges the MST may choose from, not in the clustering criterion, so on
    a fixture with a clean density gap it has to land on the same partition."""
    x, y = moons
    kwargs = dict(method="hdbscan", threshold=0.01, max_leaves=3000, min_samples=5)
    exact = betula_cluster.fit_predict(x, min_cluster_size=5, **kwargs)
    graph = betula_cluster.fit_predict(x, min_cluster_size=5, graph_degree=16, seed=1, **kwargs)
    assert n_labels(graph) == n_labels(exact)
    assert ari(graph, y) > 0.9


def test_hdbscan_graph_degree_is_a_floor_not_a_ceiling(blobs):
    """The core distance is read off the graph, so a degree below what `min_samples` needs would
    truncate the walk and underestimate it. The head raises the request to `min_samples`/leaf-mass,
    which is observable: two different requests below the floor land on the same graph and the same
    labels, where an honoured request would not. A degree above the floor is honoured and
    differs."""
    x, y = blobs
    kwargs = dict(
        method="hdbscan",
        threshold=0.05,
        max_leaves=300,
        min_samples=25,
        min_cluster_size=25,
        seed=1,
    )
    one = betula_cluster.fit_predict(x, graph_degree=1, **kwargs)
    two = betula_cluster.fit_predict(x, graph_degree=2, **kwargs)
    wide = betula_cluster.fit_predict(x, graph_degree=64, **kwargs)
    assert np.array_equal(one, two)
    assert not np.array_equal(one, wide)
    # The cheapest legal graph is still a clustering, not a degenerate one -- but it is not a good
    # one: at the floor the head returns 7-13 clusters for four blobs and reads 0.748-0.976 over
    # seeds 0-4, against 1.0000 at `graph_degree=64` on every one of them. That spread is the cost
    # of the cheapest graph, which is what the parameter is for; the bound below only has to catch a
    # collapse to one cluster or to all-noise.
    assert ari(one, y) > 0.7
    assert ari(wide, y) > 0.99  # and a wide one recovers what the exact complete graph finds


def test_leiden_graph_degree_tracks_the_exact_partition(blobs):
    """`graph_degree > 0` finds the Leiden leaf graph's neighbours by the beam-search index. Where
    the neighbours are unambiguous the index finds the same ones, so the partition stays put."""
    x, _ = blobs
    kwargs = dict(method="leiden", threshold=0.0, max_leaves=300, seed=1)
    exact = betula_cluster.Betula(**kwargs).fit_predict(x)
    graph = betula_cluster.Betula(graph_degree=1, **kwargs).fit_predict(x)
    assert n_labels(graph) == n_labels(exact)
    assert ari(graph, exact) > 0.99


def test_leiden_graph_degree_is_a_floor_not_a_ceiling(blobs):
    """The index never keeps fewer neighbours than the exact graph does (10 here), so two requests
    under that land on one graph, and a wider one is honoured."""
    x, _ = blobs
    kwargs = dict(method="leiden", threshold=0.0, max_leaves=300, seed=1)
    one = betula_cluster.fit_predict(x, graph_degree=1, **kwargs)
    two = betula_cluster.fit_predict(x, graph_degree=2, **kwargs)
    wide = betula_cluster.fit_predict(x, graph_degree=64, **kwargs)
    assert np.array_equal(one, two)
    assert not np.array_equal(one, wide)


def test_hdbscan_graph_degree_roundtrips_through_get_params():
    est = betula_cluster.Betula(method="hdbscan", graph_degree=24)
    assert est.get_params()["graph_degree"] == 24
    assert betula_cluster.Betula(**est.get_params()).get_params()["graph_degree"] == 24
    assert betula_cluster.Betula().get_params()["graph_degree"] == 0  # default = exact


# ── streaming Betula estimator ───────────────────────────────────────────────────────────────


def test_streaming_partial_fit_matches_oneshot(blobs):
    x, y = blobs
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
    )
    idx = np.random.default_rng(2).permutation(len(x))
    for chunk in np.array_split(idx, 5):
        est.partial_fit(x[chunk])
    est.partial_fit()  # finalize global clustering (sklearn-Birch style)
    labels = est.predict(x)
    assert ari(labels, y) > 0.95
    assert est.n_clusters_ == 4
    assert est.n_leaves_ > 0


def test_estimator_fit_predict_and_auto_k(blobs):
    x, y = blobs
    est = betula_cluster.Betula(
        n_clusters=0, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
    )
    labels = est.fit_predict(x)
    assert ari(labels, y) > 0.95
    assert est.n_clusters_ == 4


def test_estimator_predict_on_new_points(blobs):
    x, y = blobs
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
    )
    est.fit(x)
    held = x[::3]
    assert ari(est.predict(held), y[::3]) > 0.95


def test_streaming_with_chi2_absorption(blobs):
    x, y = blobs
    est = betula_cluster.Betula(
        n_clusters=4,
        feature="diagonal",
        method="gmm",
        absorb="chi2",
        chi2_scale=0.5,
        max_leaves=300,
        seed=1,
    )
    for chunk in np.array_split(x, 5):
        est.partial_fit(chunk)
    est.partial_fit()
    assert ari(est.predict(x), y) > 0.95


def test_estimator_chi2_without_scale_raises(blobs):
    x, _ = blobs
    # sklearn convention: __init__ records params verbatim; validation fires when the engine builds.
    with pytest.raises(ValueError):
        betula_cluster.Betula(absorb="chi2").fit(x)  # chi2_scale defaults to 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_streaming_dtype(blobs, dtype):
    x, y = blobs
    xd = x.astype(dtype)
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
    )
    for chunk in np.array_split(xd, 4):
        est.partial_fit(chunk)
    est.partial_fit()
    assert ari(est.predict(xd), y) > 0.95
    assert est.n_clusters_ == 4


def test_streaming_float32_matches_float64(blobs):
    x, _ = blobs
    out = {}
    for dtype in (np.float64, np.float32):
        est = betula_cluster.Betula(
            n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
        )
        out[dtype] = np.asarray(est.fit_predict(x.astype(dtype)))
    assert ari(out[np.float32], out[np.float64]) > 0.95  # f32 tree agrees with f64 on this data


def _stream_identical_float32_rows(est, rows, chunk=524_288):
    """Feed ``rows`` identical ``float32`` rows through ``partial_fit`` into a single leaf."""
    block = np.zeros((chunk, 1), dtype=np.float32)
    for start in range(0, rows, chunk):
        est.partial_fit(block[: min(chunk, rows - start)])
    return est


def test_a_float32_leaf_keeps_counting_past_two_to_the_twenty_fourth():
    """An ``f32`` leaf used to stop counting at ``2^24``: binary32 spaces its values 2 apart from
    there up, so a unit-weight row left the weight unchanged while the mean and the scatter kept
    moving, and the leaf silently under-reported its mass and inflated its radius. The cluster
    features accumulate in ``f64`` whatever the tree's element type, so the rows past the old
    ceiling land — and the estimator has nothing left to warn about.
    """
    rows = 2**24 + 2**21
    est = betula_cluster.Betula(n_clusters=2, max_leaves=4, threshold=10.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _stream_identical_float32_rows(est, rows)
    assert est.microcluster_weights_.max() == rows, "every row is in the leaf's weight"
    assert [w for w in caught if issubclass(w.category, UserWarning)] == []


def test_a_float32_leaf_mean_keeps_moving_on_data_far_from_zero():
    """An ``f32`` leaf mean stops moving once its weight passes ``~2^24·σ/|μ|``: past it, the
    Welford step ``(x − m)/W`` is below half an ulp of ``m``. At ``|μ|/σ = 10^4`` that is about
    1 700 rows, and 200 000 rows left the mean 2.8e-2 σ off. Built around the data's median, the
    tree keeps ``|μ|`` near ``σ`` and the error is the ``f32`` rounding of the shifted rows.
    """
    rng = np.random.default_rng(0)
    x = (rng.normal(size=(200_000, 2)) + 1e4).astype(np.float32)
    est = betula_cluster.Betula(
        n_clusters=1, method="kmeans", feature="spherical", threshold=1e9, max_leaves=1
    ).fit(x)
    (centre,) = est.microcluster_centers_
    assert np.abs(centre - x.astype(np.float64).mean(0)).max() < 1e-4


@pytest.mark.parametrize(
    "method",
    [
        "kmeans",
        "fuzzy-cmeans",
        "gmm",
        "gmm-full",
        "gmm-toeplitz",
        "mppca",
        "ward",
        "average",
        "spectral",
        "leiden",
        "hdbscan",
        "dc-center",
        "scale-space",
    ],
)
def test_a_float32_partition_ignores_a_translation_of_dyadic_data(blobs, method):
    """Rows on a 1/64 grid stay exact in ``f32`` at an offset of 1024, and so does their median,
    so the shifted rows the tree sees are the same bits either way and the partition must be too.
    """
    x, _ = blobs
    x = (np.round(x * 64) / 64).astype(np.float32)
    kw = dict(n_clusters=4, method=method, max_leaves=200, seed=1)
    if method == "hdbscan":
        kw = dict(method=method, max_leaves=200, min_cluster_size=20)
    near = betula_cluster.Betula(**kw).fit_predict(x)
    far = betula_cluster.Betula(**kw).fit_predict(x + np.float32(1024))
    assert np.array_equal(near, far)


def _offset_blobs(blobs):
    x, _ = blobs
    return x + 1e4


def test_float32_locations_are_reported_in_the_data_frame(blobs):
    """The tree holds ``x − origin``; every location the estimator hands back must have it added."""
    x = _offset_blobs(blobs)
    kw = dict(n_clusters=4, method="kmeans", feature="diagonal", max_leaves=200, seed=1)
    e64 = betula_cluster.Betula(**kw).fit(x)
    e32 = betula_cluster.Betula(**kw).fit(x.astype(np.float32))

    def by_row(a):
        a = np.asarray(a)
        return a[np.lexsort(a.T[::-1])]

    assert np.allclose(by_row(e32.cluster_centers_), by_row(e64.cluster_centers_), atol=0.05)
    lo, hi = x.min(0), x.max(0)
    for name, pts in (
        ("microcluster_centers_", e32.microcluster_centers_),
        ("export_coreset", e32.export_coreset(size=50).centers),
        ("mapper", e32.mapper(lens="coordinate", coordinate=1).node_centroids),
    ):
        assert ((pts >= lo - 1) & (pts <= hi + 1)).all(), name
    lens = e32.mapper(lens="coordinate", coordinate=1).node_lens
    assert lens.min() > lo[1] - 1, "the coordinate lens reads the data's own coordinate"
    assert e32.summary_mmd(x[::7]) == pytest.approx(e64.summary_mmd(x[::7]), abs=0.02)


def test_a_float32_stream_keeps_the_origin_of_its_first_chunk(blobs):
    x = _offset_blobs(blobs).astype(np.float32)
    rng = np.random.default_rng(3)
    x = x[rng.permutation(len(x))]
    est = betula_cluster.Betula(n_clusters=4, method="kmeans", max_leaves=200, seed=1)
    for chunk in np.array_split(x, 5):
        est.partial_fit(chunk)
    est.partial_fit()
    fitted = betula_cluster.Betula(n_clusters=4, method="kmeans", max_leaves=200, seed=1).fit(x)
    assert ari(est.predict(x), fitted.predict(x)) > 0.99
    assert np.abs(np.asarray(est.cluster_sizes_).sum() - len(x)) < 1e-6


def test_a_float32_model_round_trips_its_origin(blobs, tmp_path):
    import pickle

    x = _offset_blobs(blobs).astype(np.float32)
    est = betula_cluster.Betula(n_clusters=4, method="gmm", max_leaves=200, seed=1).fit(x)
    path = tmp_path / "model.betula"
    est.save(str(path))
    for loaded in (betula_cluster.Betula.load(str(path)), pickle.loads(pickle.dumps(est))):
        assert np.array_equal(loaded.predict(x), est.predict(x))
        assert np.array_equal(loaded.cluster_centers_, est.cluster_centers_)


def _schema_version(est, tmp_path):
    import gzip

    path = tmp_path / "model.betula"
    est.save(str(path))
    cbor = gzip.decompress(path.read_bytes())
    assert cbor[0] == 0x82, "a (version, estimator) pair"
    return cbor[1]


def test_only_a_model_built_around_an_origin_is_written_as_schema_3(blobs, tmp_path):
    """1.4 would load an origin it does not know about and report everything shifted by it, so
    those files carry a version 1.4 refuses -- and every other model keeps the one it reads."""
    x = _offset_blobs(blobs)
    shifted = betula_cluster.Betula(n_clusters=4, method="kmeans").fit(x.astype(np.float32))
    assert _schema_version(shifted, tmp_path) == 3
    for est in (
        betula_cluster.Betula(n_clusters=4, method="kmeans").fit(x),
        betula_cluster.Betula(n_clusters=4, method="kmeans", normalize=True).fit(
            x.astype(np.float32)
        ),
        betula_cluster.Betula(n_clusters=4, method="vmf").fit(x.astype(np.float32)),
    ):
        assert _schema_version(est, tmp_path) == 2


def test_a_schema_2_file_that_carries_an_origin_is_refused(blobs, tmp_path):
    import gzip

    est = betula_cluster.Betula(n_clusters=4, method="kmeans").fit(
        _offset_blobs(blobs).astype(np.float32)
    )
    path = tmp_path / "model.betula"
    est.save(str(path))
    cbor = bytearray(gzip.decompress(path.read_bytes()))
    cbor[1] = 0x02
    path.write_bytes(gzip.compress(bytes(cbor)))
    with pytest.raises(ValueError, match="corrupt model: a version 2 file with an origin"):
        betula_cluster.Betula.load(str(path))


def test_a_float64_tree_of_the_same_mass_counts_the_same():
    """The control that was already exact before the accumulators widened, and still is."""
    rows = 2**24 + 2**21
    est = betula_cluster.Betula(n_clusters=2, max_leaves=4, threshold=10.0)
    block = np.zeros((524_288, 1), dtype=np.float64)
    for start in range(0, rows, 524_288):
        est.partial_fit(block[: min(524_288, rows - start)])
    assert est.microcluster_weights_.max() == rows


def test_save_load_roundtrip(blobs, tmp_path):
    x, _ = blobs
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
    )
    est.fit(x)
    before = np.asarray(est.predict(x))
    path = str(tmp_path / "model.bin")
    est.save(path)
    loaded = betula_cluster.Betula.load(path)
    assert np.array_equal(before, np.asarray(loaded.predict(x)))
    assert loaded.n_clusters_ == est.n_clusters_


def test_save_writes_a_gzip_member_and_a_smaller_file(tmp_path):
    """The container is a plain gzip member, and on data with structure it more than halves.

    Both halves matter. That the container is *plain gzip* rather than a private framing is what a
    user depends on: ``gzip -dc model.betula`` yields the CBOR, so the file stays inspectable
    without this library.

    The fixture is 8 informative dimensions padded with 56 dead ones, because what compresses in a
    model is repetition down the leaves -- dead dimensions, shared zeros, near-duplicate centroids
    -- and not float entropy. The ratio is therefore a property of the data, not of the codec:
    real models measure 2.0-4.8x (digits, covtype, mnist), this fixture 3.2x, and a standardized
    Gaussian blob with no dead dimension only 1.1-1.4x. Asserting a strong ratio on the plain
    ``blobs`` fixture would be asserting something that is not true.
    """
    import gzip

    rng = np.random.default_rng(0)
    centres = rng.normal(scale=8.0, size=(5, 8))
    x = np.repeat(centres, 600, axis=0) + rng.normal(size=(3000, 8))
    padded = np.ascontiguousarray(np.hstack([x, np.zeros((len(x), 56))]))
    est = betula_cluster.Betula(n_clusters=4, max_leaves=300, threshold=0.0, seed=1).fit(padded)
    path = tmp_path / "model.betula"
    est.save(str(path))
    blob = path.read_bytes()

    assert blob[:2] == b"\x1f\x8b", "not a gzip member"
    plain = gzip.decompress(blob)
    assert len(blob) * 2 < len(plain), f"{len(plain)} -> {len(blob)} is not worth the codec"
    # The version tag is the first item of the CBOR pair, encoded as a small unsigned integer.
    assert plain[0] == 0x82 and plain[1] == 0x02, "the schema tag is not where load expects it"


def test_a_model_whose_root_is_past_its_own_arena_is_refused(tmp_path):
    """Deserializing a file successfully is not the same as the file being loadable.

    The document this builds is well-formed CBOR and serde reconstructs a `CFTree` from it happily;
    what it *describes* is a tree whose root is node 255 of four. Before `load` validated, this file
    loaded, and the failure arrived later -- `partial_fit` panicked with `index out of bounds`, and
    a panic crossing the FFI boundary is a `pyo3_runtime.PanicException`, which is not a
    `ValueError` and is not something a caller can reasonably be asked to catch. Three other
    corruptions of the same kind (a child index, a parent index, a feature of the wrong width)
    behaved the same way; `local/scratch/e24_structural.py` is the probe that found them and
    `tree::tests::validate_rejects_an_arena_no_insert_could_have_produced` is the unit test.
    """
    import gzip

    rng = np.random.default_rng(0)
    centres = rng.normal(scale=6.0, size=(3, 3))
    x = np.repeat(centres, 134, axis=0) + rng.normal(size=(402, 3))
    est = betula_cluster.Betula(n_clusters=3, max_leaves=40, seed=0).fit(x)
    path = tmp_path / "model.betula"
    est.save(str(path))

    plain = bytearray(gzip.decompress(path.read_bytes()))
    i = plain.index(b"\x64root")  # CBOR text key "root", then its value
    assert plain[i + 5] < 0x18, "root is encoded as a CBOR immediate; this patch assumes it"
    plain[i + 5 : i + 6] = b"\x18\xff"  # uint8 255, past any arena this fixture can build
    path.write_bytes(gzip.compress(bytes(plain), 1))

    with pytest.raises(ValueError, match="corrupt model: root is node 255"):
        betula_cluster.Betula.load(str(path))


def _patch_saved_model(path, key, value):
    """Rewrite the first CBOR value stored under the text key `key` in a saved model.

    `value` is an `int` below 24 (a CBOR immediate) or a `float` (written as a CBOR double, whatever
    width the encoder chose for the original).
    """
    import gzip
    import struct

    plain = bytearray(gzip.decompress(path.read_bytes()))
    i = plain.index(bytes([0x60 + len(key)]) + key.encode()) + 1 + len(key)
    if isinstance(value, float):
        width = {0xF9: 2, 0xFA: 4, 0xFB: 8}[plain[i]]
        plain[i : i + 1 + width] = b"\xfb" + struct.pack(">d", value)
    else:
        assert plain[i] < 0x18 and 0 <= value < 0x18, "both must be CBOR immediates"
        plain[i] = value
    path.write_bytes(gzip.compress(bytes(plain), 1))


def test_a_model_with_a_decay_outside_the_unit_interval_is_refused(tmp_path):
    """`decay = -0.5` written into a saved model used to load, then panic in the k-means head at the
    next `partial_fit()` (an index of `usize::MAX`), as a `PanicException` that `except Exception`
    does not catch."""
    x = np.random.default_rng(0).normal(size=(200, 3))
    est = betula_cluster.Betula(n_clusters=2, method="kmeans", max_leaves=40, decay=0.5).fit(x)
    path = tmp_path / "model.betula"
    est.save(str(path))
    _patch_saved_model(path, "decay", -0.5)
    with pytest.raises(ValueError, match=r"corrupt model: decay must be in \(0, 1\]"):
        betula_cluster.Betula.load(str(path))


def test_a_model_whose_tree_and_estimator_disagree_on_the_dimension_is_refused(tmp_path):
    """The estimator checks a query's width against its own `dim`, the tree reads its own number of
    coordinates from the row; a file where the two disagree loaded and `predict` panicked."""
    x = np.random.default_rng(0).normal(size=(200, 3))
    est = betula_cluster.Betula(n_clusters=2, method="kmeans", max_leaves=40).fit(x)
    path = tmp_path / "model.betula"
    est.save(str(path))
    _patch_saved_model(path, "dim", 2)
    with pytest.raises(ValueError, match="the tree is 3-dimensional and the estimator 2-dim"):
        betula_cluster.Betula.load(str(path))


_UNLOADABLE_SCALARS = [
    ({"decay": -0.5}, "decay must be in"),
    ({"decay": 0.0}, "decay must be in"),
    ({"decay": 1.5}, "decay must be in"),
    ({"decay": float("nan")}, "decay must be in"),
    ({"decay": float("inf")}, "decay must be in"),
    ({"decay": float("-inf")}, "decay must be in"),
    ({"threshold": -1.0}, "threshold must be a finite number >= 0"),
    ({"threshold": float("nan")}, "threshold must be a finite number >= 0"),
    ({"threshold": float("inf")}, "threshold must be a finite number >= 0"),
    ({"huber_k": float("inf")}, "huber_k must be a finite number > 0"),
    ({"balance": float("inf")}, "balance must be a finite number > 0"),
    ({"absorb": "chi2", "chi2_scale": float("nan")}, "requires a finite chi2_scale > 0"),
    ({"absorb": "chi2", "chi2_scale": float("inf")}, "requires a finite chi2_scale > 0"),
    ({"absorb": "chi2", "chi2_scale": 1.0, "chi2_p": 0.0}, "requires 0 < chi2_p < 1"),
    ({"absorb": "chi2", "chi2_scale": 1.0, "chi2_p": 1.0}, "requires 0 < chi2_p < 1"),
    ({"absorb": "chi2", "chi2_scale": 1.0, "chi2_p": 1.5}, "requires 0 < chi2_p < 1"),
    ({"absorb": "chi2", "chi2_scale": 1.0, "chi2_p": float("nan")}, "requires 0 < chi2_p < 1"),
]


@pytest.mark.parametrize(("params", "message"), _UNLOADABLE_SCALARS)
def test_the_estimator_refuses_a_scalar_its_own_loader_refuses(params, message):
    """Each value here used to fit: a NaN threshold or an infinite `huber_k` then saved a model that
    `load` refused, a `chi2_p` outside (0, 1) panicked in `chi2_quantile`, a negative `decay`
    panicked in a head. One validator now serves the constructor, the one-shot path and `load`."""
    x = np.random.default_rng(0).normal(size=(200, 3))
    with pytest.raises(ValueError, match=message):
        betula_cluster.Betula(n_clusters=2, method="kmeans", max_leaves=40, **params).fit(x)


@pytest.mark.parametrize(
    ("params", "message"),
    [p for p in _UNLOADABLE_SCALARS if "decay" not in p[0] and "huber_k" not in p[0]],
)
def test_the_one_shot_path_refuses_the_same_scalars(params, message):
    x = np.random.default_rng(0).normal(size=(200, 3))
    with pytest.raises(ValueError, match=message):
        betula_cluster.fit_predict(x, n_clusters=2, method="kmeans", max_leaves=40, **params)


@pytest.mark.parametrize(
    "params",
    [
        {"threshold": 0.0},
        {"threshold": -0.0},
        {"threshold": 1e300},
        {"huber_k": 1e308},
        {"balance": 1e300},
        {"decay": 1.0},
        {"decay": 5e-324},
        {"absorb": "chi2", "chi2_scale": 1e300, "chi2_p": 1e-300},
    ],
)
def test_a_fit_the_estimator_accepts_survives_a_pickle_round_trip(params):
    import pickle

    x = np.random.default_rng(0).normal(size=(200, 3))
    est = betula_cluster.Betula(n_clusters=1, method="kmeans", max_leaves=40, **params).fit(x)
    est.partial_fit(x).partial_fit()
    back = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(back.predict(x), est.predict(x))


def test_a_snapshot_written_by_0_6_0_still_loads():
    """A committed snapshot from the released 0.6.0 wheel, loaded by the current build.

    `test_save_load_roundtrip` writes and reads with the same build, so it cannot see a schema
    break -- it would pass just as happily if `SCHEMA_VERSION` had been bumped and every older file
    rejected. `CFTree` gained a field after 0.6.0 (`merged_since_rebalance`, `#[serde(default)]`),
    and the claim that older snapshots survive it is only worth what a foreign-version file proves.

    Since 2026-09-10 it proves two more things. The cluster features' running totals are `f64`
    where this file wrote `f32`, and it still loads, because CBOR tags a float with its width and
    serde's `f64` visitor takes an `f32` value -- which is why widening them needed no schema bump.
    And it is bare CBOR, written before `save` gzip-framed the file, so it is also the fixture that
    holds `load` to reading an unframed model.

    Regenerate with `tests/data/gen_snapshot.py`, whose docstring carries the invocation.
    """
    import json
    from pathlib import Path

    data = Path(__file__).parent / "data"
    want = json.loads((data / "v2_0.6.0.json").read_text())
    blob = (data / "v2_0.6.0.betula").read_bytes()
    assert b"merged_since_rebalance" not in blob, (
        "the fixture already carries the field whose absence it exists to exercise, so it was "
        "written by a build at or after this one -- regenerate it from a released wheel, and run "
        "the generator outside the repository: `uv run --no-project` inside it still resolves the "
        "project's own .venv and silently snapshots the local build"
    )

    centres = [(0.0, 0.0), (6.0, 0.0), (0.0, 6.0)]
    x = np.array(
        [[cx + i * 0.1, cy + j * 0.1] for cx, cy in centres for i in range(10) for j in range(10)],
        dtype=np.float64,
    )

    est = betula_cluster.Betula.load(str(data / "v2_0.6.0.betula"))

    assert est.n_clusters_ == want["n_clusters_"]
    assert est.n_leaves_ == want["n_leaves_"]
    assert np.asarray(est.cluster_sizes_).tolist() == want["cluster_sizes_"]
    assert np.allclose(np.asarray(est.cluster_centers_), np.asarray(want["cluster_centers_"]))
    assert np.array_equal(np.asarray(est.predict(x)), np.asarray(want["labels"]))


def test_pickle_roundtrip(blobs):
    import pickle

    x, _ = blobs
    est = betula_cluster.Betula(
        n_clusters=4, feature="full", method="gmm-full", threshold=0.05, max_leaves=300, seed=1
    )
    est.fit(x)
    restored = pickle.loads(pickle.dumps(est))
    assert np.array_equal(np.asarray(est.predict(x)), np.asarray(restored.predict(x)))


# ── normalize (cosine geometry via L2-normalized rows) ───────────────────────────────────────────


@pytest.fixture(scope="module")
def direction_blobs():
    """Varying-norm vectors whose cluster signal is the *direction* (magnitude is noise)."""
    rng = np.random.default_rng(0)
    d, k, per = 32, 4, 300
    centers = rng.standard_normal((k, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    xs, ys = [], []
    for c in range(k):
        dirs = centers[c] + 0.05 * rng.standard_normal((per, d))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        xs.append(rng.lognormal(0.0, 1.0, (per, 1)) * dirs)  # wide magnitude spread
        ys += [c] * per
    return np.vstack(xs).astype(np.float64), np.array(ys)


def test_normalize_recovers_direction_clusters(direction_blobs):
    x, y = direction_blobs
    kw = dict(feature="diagonal", method="kmeans", max_leaves=2000, seed=1)
    raw = betula_cluster.fit_predict(x, 4, normalize=False, **kw)
    nrm = betula_cluster.fit_predict(x, 4, normalize=True, **kw)
    assert ari(raw, y) < 0.5  # raw Euclidean is dominated by magnitude → fails
    assert ari(nrm, y) > 0.85  # normalizing onto the unit sphere recovers the direction clusters


def test_normalize_param_roundtrips():
    est = betula_cluster.Betula(n_clusters=4, normalize=True)
    assert est.get_params()["normalize"] is True
    assert betula_cluster.Betula(**est.get_params()).get_params()["normalize"] is True


def test_normalize_survives_save_load(direction_blobs, tmp_path):
    x, _ = direction_blobs
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="kmeans", normalize=True, max_leaves=2000, seed=1
    )
    est.fit(x)
    before = np.asarray(est.predict(x))
    path = str(tmp_path / "model.bin")
    est.save(path)
    loaded = betula_cluster.Betula.load(path)
    assert loaded.get_params()["normalize"] is True  # persisted via the engine, recovered on load
    assert np.array_equal(before, np.asarray(loaded.predict(x)))  # same space ⇒ same labels


# ── inspectability (dataset structure) ──────────────────────────────────────────────────────────


def _fitted(blobs):
    x, y = blobs
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
    )
    est.fit(x)
    return est, x, y


def test_microcluster_stats_shapes_and_mass(blobs):
    est, x, _ = _fitted(blobs)
    nlv = est.n_leaves_
    assert est.microcluster_centers_.shape == (nlv, x.shape[1])
    assert est.microcluster_weights_.shape == (nlv,)
    assert est.microcluster_radii_.shape == (nlv,)
    assert np.all(est.microcluster_radii_ >= 0)
    assert abs(est.microcluster_weights_.sum() - len(x)) < 1e-6  # mass conserved


def test_cluster_centers_recover_blob_centers(blobs):
    est, _, _ = _fitted(blobs)
    centers = est.cluster_centers_
    assert centers.shape == (4, 2)
    truth = np.array([[0, 0], [9, 0], [0, 9], [9, 9]], dtype=float)
    for t in truth:  # each true center has a recovered centroid nearby (order-independent)
        assert np.min(np.linalg.norm(centers - t, axis=1)) < 1.0


def test_outlier_scores_flag_injected_point(blobs):
    est, x, _ = _fitted(blobs)
    xo = np.vstack([x, [[100.0, 100.0]]])
    scores = est.outlier_scores(xo)
    assert scores.shape == (len(xo),)
    assert scores[-1] > np.percentile(scores[:-1], 99)


def _sheared_ribbon(seed=0, n=4000):
    """One cluster elongated along a direction that is *not* a coordinate axis."""
    rng = np.random.default_rng(seed)
    pts = rng.normal(0.0, 1.0, (n, 2)) * np.array([6.0, 0.25])
    angle = np.deg2rad(37.0)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return pts @ rot.T, rot


def test_outlier_scores_mahalanobis_equals_radius_on_an_isotropic_cluster():
    # The 2^d hypercube corners have per-dimension variance exactly 1 and no cross-covariance, so
    # the pooled covariance is exactly (R^2/d)*I and the two metrics are the same number. This pins
    # the calibration: the whitened score is a refinement of the scalar one, not a second scale.
    cube = np.array(list(itertools.product([-1.0, 1.0], repeat=5)))
    est = betula_cluster.Betula(n_clusters=1, feature="full", threshold=0.9, seed=0).fit(cube)
    scalar = np.asarray(est.outlier_scores(cube, "radius"))
    whitened = np.asarray(est.outlier_scores(cube, "mahalanobis"))
    assert np.allclose(scalar, whitened, rtol=1e-5)  # the variance ridge is relative, at 1e-6


def test_outlier_scores_mahalanobis_separates_the_axes_the_radius_conflates():
    # Two probes the same Euclidean distance from the centroid: one along the cluster's long axis
    # (an ordinary member), one along its short axis (far outside it). A scalar RMS radius is the
    # trace of the covariance, so it cannot tell them apart; whitening by the covariance must.
    rows, rot = _sheared_ribbon()
    probes = np.array([[7.0, 0.0], [0.0, 7.0]]) @ rot.T
    est = betula_cluster.Betula(n_clusters=1, feature="full", threshold=0.5, seed=0).fit(rows)
    scalar = np.asarray(est.outlier_scores(probes, "radius"))
    whitened = np.asarray(est.outlier_scores(probes, "mahalanobis"))
    # The fitted centroid is not exactly the origin, so the two probes are equidistant only to
    # within the sampling error of the centre — 0.15% here, against a 24x separation when whitened.
    assert scalar[1] == pytest.approx(scalar[0], rel=1e-2)
    assert whitened[1] > 10.0 * whitened[0]


def test_outlier_scores_rejects_an_unknown_metric(blobs):
    est, x, _ = _fitted(blobs)
    with pytest.raises(ValueError, match="metric must be 'radius' or 'mahalanobis'"):
        est.outlier_scores(x, "euclidean")


def test_find_outliers_passes_the_metric_through():
    rows, rot = _sheared_ribbon()
    off_axis = np.array([[0.0, 7.0]]) @ rot.T
    xo = np.vstack([rows, off_axis])
    est = betula_cluster.Betula(n_clusters=1, feature="full", threshold=0.5, seed=0).fit(rows)
    assert est.find_outliers(xo, top_k=5, metric="mahalanobis")[0] == len(rows)


def _heavy_leaf(kind, seed=0):
    """A tree whose heaviest leaf holds the mass, `wide` or `tight` against a typical leaf."""
    rng = np.random.default_rng(seed)
    if kind == "tight":  # a near-degenerate dense core, plus a diffuse minority
        core = np.full((3000, 4), 5.0) + 1e-6 * rng.standard_normal((3000, 4))
        rest = rng.uniform(-12.0, 12.0, (600, 4))
    else:  # a broad dense core, plus a minority of tight little clumps
        core = rng.normal(0.0, 1.0, (3000, 4))
        rest = np.repeat(
            rng.uniform(-30.0, 30.0, (30, 4)), 20, axis=0
        ) + 1e-3 * rng.standard_normal((600, 4))
    return np.vstack([core, rest])


def _spaced_blobs(seed=0, spread=1.0, gap=40.0, k=4, n=200):
    rng = np.random.default_rng(seed)
    centres = np.zeros((k, 3))
    centres[:, 0] = gap * np.arange(k)
    return np.vstack([c + spread * rng.standard_normal((n, 3)) for c in centres])


def test_tree_report_calls_a_wide_heavy_leaf_a_loss():
    # 30 leaves, not 60: since the rebuild started ranking merges by what they cost rather than by
    # how close the pair is, this fixture needs half the budget before the dense core collapses into
    # one leaf. At 60 the heaviest leaf is still 604x the typical width but holds 7 % of the mass,
    # and the diagnosis is right not to fire.
    rows = _heavy_leaf("wide")
    report = betula_cluster.Betula(n_clusters=4, max_leaves=30, seed=0).fit(rows).tree_report()
    assert report["fill"] >= 0.9
    assert report["heaviest_leaf_width"] > 0.4
    assert "structure inside it is unrecoverable" in " ".join(report["diagnosis"])


def test_tree_report_absolves_a_tight_heavy_leaf():
    rows = _heavy_leaf("tight")
    report = betula_cluster.Betula(n_clusters=4, max_leaves=60, seed=0).fit(rows).tree_report()
    assert report["heaviest_leaf_mass_fraction"] > 0.5
    assert report["heaviest_leaf_width"] < 0.4
    assert "genuinely point-like" in " ".join(report["diagnosis"])


def test_tree_report_flags_a_budget_that_compresses_nothing():
    rows = np.random.default_rng(0).normal(0.0, 1.0, (300, 3))
    report = betula_cluster.Betula(n_clusters=3, max_leaves=5000, seed=0).fit(rows).tree_report()
    assert report["fill"] < 0.5
    assert report["leaf_mass_quantiles"][50] == 1.0
    assert "the summary is the data" in " ".join(report["diagnosis"])


def test_tree_report_adds_the_abirch_estimate_when_given_the_data():
    # A leaf budget far below what the data needs drives the absorption radius past the spread of a
    # single cluster, so leaves straddle two of them. The estimate is what makes that visible.
    rows = _spaced_blobs(n=400)
    est = betula_cluster.Betula(n_clusters=4, max_leaves=20, seed=0).fit(rows)
    report = est.tree_report(rows, k_max=6, n_refs=3, sample_size=400)
    assert report["suggested_n_clusters"] == 4
    assert report["threshold"] > 2.0 * report["suggested_threshold"]
    assert "leaves are absorbing points from more than one cluster" in " ".join(report["diagnosis"])


@pytest.mark.parametrize(("dtype", "floor"), [(np.float32, 1e-3), (np.float64, 1e-9)])
def test_tree_report_reads_a_healthy_tree_at_rounding_level(dtype, floor):
    # The float32 floor is 1.1e-4 here, not the 4e-6 of real data: the identity weighs a leaf
    # mean's rounding by its distance from the grand mean, and these leaves sit 120 widths apart.
    rows = _spaced_blobs(n=400).astype(dtype)
    report = betula_cluster.Betula(n_clusters=4, max_leaves=40, seed=0).fit(rows).tree_report()
    assert abs(report["scatter_residual"]) < floor
    assert "stop moving" not in " ".join(report["diagnosis"])


def _stalling_rows():
    # One cluster at zero, where the float32 origin lands (the lower median), and one 1e4 away fed
    # in ascending order, so its leaf means stall at their first rows instead of near their truth.
    rng = np.random.default_rng(0)
    near = rng.normal(0.0, 1.0, (5000, 1))
    far = np.sort(rng.normal(0.0, 1.0, (5000, 1)), axis=0) + 1.0e4
    return np.vstack([near, far])


def test_tree_report_flags_float32_leaf_means_that_stopped_moving():
    rows = _stalling_rows()
    stalled = betula_cluster.Betula(n_clusters=2, max_leaves=8, seed=0).fit(rows.astype(np.float32))
    exact = betula_cluster.Betula(n_clusters=2, max_leaves=8, seed=0).fit(rows)
    assert abs(stalled.tree_report()["scatter_residual"]) > 1.0
    assert "stop moving" in " ".join(stalled.tree_report()["diagnosis"])
    assert abs(exact.tree_report()["scatter_residual"]) < 1e-4


def test_scatter_residual_survives_save_and_load(tmp_path):
    rows = _stalling_rows().astype(np.float32)
    est = betula_cluster.Betula(n_clusters=2, max_leaves=8, seed=0).fit(rows)
    path = str(tmp_path / "m.betula")
    est.save(path)
    back = betula_cluster.Betula.load(path)
    assert back.tree_report()["scatter_residual"] == est.tree_report()["scatter_residual"]


def _gap_fixture(kind, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "blobs":
        return np.vstack(
            [np.array([40.0 * i, 0.0, 0.0]) + rng.standard_normal((150, 3)) for i in range(3)]
        )
    return rng.normal(0.0, 1.0, (450, 3))


def test_gap_statistic_recovers_a_known_k():
    curve = gap_statistic(_gap_fixture("blobs"), k_max=5, n_refs=4, max_leaves=100, seed=0)
    assert curve.k == 3
    assert curve.ks == [1, 2, 3, 4, 5]
    assert len(curve.gaps) == len(curve.standard_errors) == 5
    assert curve.gaps[2] == max(curve.gaps)


def test_gap_statistic_answers_one_on_a_single_blob():
    # The capability Calinski-Harabasz and Davies-Bouldin do not have: `k = 1` is a possible answer,
    # and on an unstructured sample it is the one that comes back.
    curve = gap_statistic(_gap_fixture("gaussian"), k_max=5, n_refs=4, max_leaves=100, seed=0)
    assert curve.k == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "2-D sample of at least 2 rows"),
        ({"k_max": 0}, "k_max >= 1"),
    ],
)
def test_gap_statistic_rejects_arguments_it_cannot_use(kwargs, message):
    rows = np.zeros(4) if not kwargs else np.zeros((10, 2))
    with pytest.raises(ValueError, match=message):
        gap_statistic(rows, **kwargs)


def test_estimate_threshold_recovers_well_separated_blobs():
    estimate = estimate_threshold(_spaced_blobs(), k_max=8, n_refs=5, seed=0)
    assert estimate.n_clusters == 4
    assert estimate.threshold == pytest.approx(
        np.sqrt(3.0), rel=0.2
    )  # RMS radius of a 3-D unit blob
    assert estimate.assumptions == []


def test_estimate_threshold_names_unequal_radii():
    rng = np.random.default_rng(0)
    rows = np.vstack(
        [
            0.1 * rng.standard_normal((300, 3)),
            np.array([60.0, 0.0, 0.0]) + 4.0 * rng.standard_normal((300, 3)),
        ]
    )
    estimate = estimate_threshold(rows, k_max=4, n_refs=5, seed=0)
    assert estimate.radius_ratio > 2.0
    assert any("assumes comparable sizes" in note for note in estimate.assumptions)


def test_estimate_threshold_names_overlapping_clusters():
    estimate = estimate_threshold(_spaced_blobs(gap=2.0), k_max=6, n_refs=5, seed=0)
    assert estimate.separation < 2.0
    assert any("assumes well-separated" in note for note in estimate.assumptions)


def test_estimate_threshold_reports_no_structure_in_a_single_blob():
    rows = np.random.default_rng(0).normal(0.0, 1.0, (400, 4))
    estimate = estimate_threshold(rows, k_max=6, n_refs=5, seed=0)
    assert estimate.n_clusters == 1
    assert estimate.separation == float("inf")
    assert any("found no structure" in note for note in estimate.assumptions)


def test_estimate_threshold_refuses_to_certify_uniform_noise():
    # Uniform noise has no separated structure, and the gap curve over k >= 2 is flat at the noise
    # level -- so no k is distinguishable and the estimate does not get to claim one quietly. It
    # answers with the assumption failures instead, which is the honest reading.
    rows = np.random.default_rng(0).uniform(-1.0, 1.0, (400, 4))
    estimate = estimate_threshold(rows, k_max=6, n_refs=5, seed=0)
    assert estimate.separation < 2.0
    assert any("assumes well-separated" in note for note in estimate.assumptions)


def test_estimate_threshold_says_when_k_hit_the_ceiling():
    estimate = estimate_threshold(_spaced_blobs(k=6), k_max=3, n_refs=5, seed=0)
    assert any("search ceiling" in note for note in estimate.assumptions)


def test_estimate_threshold_subsamples_a_large_input():
    estimate = estimate_threshold(_spaced_blobs(n=800), k_max=6, n_refs=3, sample_size=200, seed=0)
    assert estimate.n_clusters >= 1


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (np.zeros(5), "2-D sample of at least 2 rows"),
        (np.zeros((7, 3)), "some spread"),
    ],
)
def test_estimate_threshold_rejects_a_sample_it_cannot_read(rows, message):
    with pytest.raises(ValueError, match=message):
        estimate_threshold(rows)


def test_summary_reports_structure(blobs):
    est, _, _ = _fitted(blobs)
    s = est.summary()
    assert s["n_samples"] == 2400
    assert s["n_clusters"] == 4
    assert s["n_microclusters"] == est.n_leaves_
    assert s["mean_microcluster_radius"] >= 0


def test_validity_scores_the_true_grouping_above_a_shuffled_one(blobs):
    x, _ = blobs
    kwargs = dict(feature="diagonal", method="kmeans", threshold=0.05, max_leaves=300, seed=1)
    good = betula_cluster.Betula(n_clusters=4, **kwargs).fit(x).validity()
    # Four clusters where there are four blobs, against sixteen splinters of the same data.
    split = betula_cluster.Betula(n_clusters=16, **kwargs).fit(x).validity()
    assert good["calinski_harabasz"] > split["calinski_harabasz"]
    assert good["davies_bouldin"] < split["davies_bouldin"]
    assert good["medoid_silhouette"] > split["medoid_silhouette"]
    assert good["medoid_silhouette"] <= 1.0


def test_validity_agrees_with_sklearn_on_the_indices_that_are_exact():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(4)
    x = np.vstack([rng.normal(c, 0.5, (300, 2)) for c in ([0, 0], [7, 0], [0, 7])])
    # threshold=0 with a leaf budget above N gives one leaf per point, so the leaf summary is the
    # data and the exact index must agree with sklearn's point-level one to floating-point noise.
    est = betula_cluster.Betula(
        n_clusters=3, feature="diagonal", threshold=0.0, max_leaves=4000, seed=0
    )
    labels = est.fit_predict(x)
    got = est.validity()["calinski_harabasz"]
    want = sk.calinski_harabasz_score(x, labels)
    assert abs(got - want) < 1e-6 * want


def test_the_simplified_silhouette_is_the_point_level_one_when_every_leaf_is_a_point():
    rng = np.random.default_rng(6)
    x = np.vstack([rng.normal(c, 0.5, (300, 2)) for c in ([0, 0], [7, 0], [0, 7])])
    est = betula_cluster.Betula(
        n_clusters=3, feature="diagonal", threshold=0.0, max_leaves=4000, seed=0
    )
    labels = np.asarray(est.fit_predict(x))
    cent = np.stack([x[labels == c].mean(0) for c in range(3)])
    d = ((x[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
    own = d[np.arange(len(x)), labels]
    d[np.arange(len(x)), labels] = np.inf
    want = float(np.mean(1.0 - own / d.min(1)))
    assert abs(est.validity()["simplified_silhouette"] - want) < 1e-9


def test_both_summary_silhouettes_prefer_the_true_grouping(blobs):
    x, _ = blobs
    kwargs = dict(feature="diagonal", method="kmeans", threshold=0.05, max_leaves=300, seed=1)
    good = betula_cluster.Betula(n_clusters=4, **kwargs).fit(x).validity()
    split = betula_cluster.Betula(n_clusters=16, **kwargs).fit(x).validity()
    for index in ("medoid_silhouette", "simplified_silhouette"):
        assert good[index] > split[index], index
        assert good[index] <= 1.0, index
    # They are two indices, not one index and its approximation: the centroid minimises the own
    # distance, while the medoid can sit farther from a foreign leaf than that cluster's centroid
    # does and so widen the separation term. Neither dominates -- on MNIST at k=2 the medoid form
    # reads 0.2837 against 0.2473. Only the direction is shared.
    assert good["simplified_silhouette"] != good["medoid_silhouette"]


def test_validity_requires_a_finalized_clustering(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=3, max_leaves=300)
    est.partial_fit(x)  # a tree, but no head has run over it yet
    with pytest.raises(ValueError, match="finalize first"):
        est.validity()


def test_summary_mmd_falls_as_the_leaf_budget_stops_throwing_data_away(blobs):
    x, _ = blobs
    kwargs = dict(feature="spherical", method="kmeans", n_clusters=4, threshold=0.0, seed=1)

    def mmd(max_leaves):
        est = betula_cluster.Betula(max_leaves=max_leaves, **kwargs)
        est.partial_fit(x)  # a tree is enough; the number is a property of the summary
        return est.summary_mmd(x, bandwidth=1.5)

    coarse, fine = mmd(16), mmd(1000)
    assert 0.0 <= fine < coarse, f"{fine} against {coarse}"


def test_summary_mmd_vanishes_when_the_summary_kept_every_point(blobs):
    x, _ = blobs
    # threshold=0 with a budget above N is one leaf per point: the surrogate *is* the sample.
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", threshold=0.0, max_leaves=4000, seed=0
    )
    est.partial_fit(x)
    assert est.summary_mmd(x, bandwidth=2.0) < 1e-9


def test_summary_mmd_defaults_to_the_median_heuristic_and_needs_no_labels(blobs):
    est, x, _ = _fitted(blobs)
    auto = est.summary_mmd(x)
    assert np.isfinite(auto)
    assert auto != est.summary_mmd(x, bandwidth=0.05)


def test_summary_mmd_rejects_a_sample_of_the_wrong_width(blobs):
    est, x, _ = _fitted(blobs)
    with pytest.raises(ValueError, match="columns but the summary"):
        est.summary_mmd(np.hstack([x, x]))


def test_summary_mmd_requires_a_tree(blobs):
    est = betula_cluster.Betula(n_clusters=3, max_leaves=300)
    with pytest.raises(AttributeError, match="not fitted yet"):
        est.summary_mmd(blobs[0])


def test_find_outliers_returns_injected(blobs):
    est, x, _ = _fitted(blobs)
    xo = np.vstack([x, [[100.0, 100.0]]])
    out = est.find_outliers(xo, top_k=5)
    assert len(out) == 5
    assert len(xo) - 1 in set(out.tolist())
    # scores must come back in descending order (the injected outlier is the most extreme → first)
    scores = np.asarray(est.outlier_scores(xo))
    assert list(scores[out]) == sorted(scores[out], reverse=True)
    assert out[0] == len(xo) - 1
    assert est.find_outliers(xo, top_k=0).size == 0  # empty top-k → empty result


def test_sample_representatives(blobs):
    est, x, _ = _fitted(blobs)
    reps = est.sample_representatives(x, k=3)
    assert set(reps) == {0, 1, 2, 3}
    assert all(len(idx) == 3 for idx in reps.values())


def test_find_near_duplicates(blobs):
    x, _ = blobs
    dup = np.repeat([[50.0, 50.0]], 6, axis=0)  # 6 identical points, isolated from the blobs
    xd = np.vstack([x, dup]).astype(np.float64)
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=400, seed=1
    )
    est.fit(xd)
    groups = est.find_near_duplicates(xd, radius=0.1)
    dup_idx = set(range(len(x), len(xd)))
    assert any(dup_idx.issubset(set(g.tolist())) for g in groups)


def test_near_duplicate_pairs(blobs):
    from itertools import combinations

    x, _ = blobs
    dup = np.repeat([[50.0, 50.0]], 4, axis=0)  # 4 identical points, isolated → one microcluster
    xd = np.vstack([x, dup]).astype(np.float64)
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=400, seed=1
    ).fit(xd)

    pairs = est.near_duplicate_pairs(xd, threshold=0.999)
    assert pairs.shape[1] == 3
    found = {(int(i), int(j)) for _, i, j in pairs}
    planted = set(combinations(range(len(x), len(xd)), 2))  # all 6 pairs among the 4 duplicates
    assert planted.issubset(found)
    assert pairs[:, 0].max() <= 1.0 + 1e-9  # cosine is bounded
    assert pairs[:, 0].min() >= 0.999  # everything returned clears the threshold
    assert (pairs[:, 1] < pairs[:, 2]).all()  # canonical i < j
    # ordered by similarity descending
    assert list(pairs[:, 0]) == sorted(pairs[:, 0], reverse=True)
    # an unreachable threshold yields an empty (0, 3) result
    assert est.near_duplicate_pairs(xd, threshold=1.01).shape == (0, 3)


def test_inspection_before_fit_raises():
    est = betula_cluster.Betula()
    with pytest.raises(AttributeError):
        _ = est.microcluster_centers_


def test_cluster_centers_before_finalize_raises(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, threshold=0.05, max_leaves=300)
    est.partial_fit(x)  # streamed but not finalized
    with pytest.raises(ValueError):
        _ = est.cluster_centers_


def test_all_inspection_accessors(blobs):
    est, x, _ = _fitted(blobs)
    assert est.microcluster_weights_.shape == est.microcluster_radii_.shape
    assert est.cluster_radii_.shape[0] == est.cluster_centers_.shape[0]
    assert est.cluster_sizes_.shape[0] == est.cluster_centers_.shape[0]
    assert est.n_rebuilds_ >= 0
    assert est.threshold_ >= 0.0
    assert est.assign_microclusters(x).shape == (len(x),)
    assert "Betula(" in repr(est)  # exercises __repr__


def test_unfitted_accessors_raise():
    est = betula_cluster.Betula()
    for attr in ("n_clusters_", "n_leaves_", "n_rebuilds_", "threshold_"):
        with pytest.raises(AttributeError):
            getattr(est, attr)
    with pytest.raises(ValueError):
        est.save("/tmp/betula_never_written.bin")  # raises before writing


# ── mass-balanced leaf budget (`balance`) ────────────────────────────────────────────────────────


def _dense_core_with_a_diffuse_halo(n=6000, seed=0):
    """80% of the mass in a core an order of magnitude tighter than the rest.

    This is the shape a single global absorption radius cannot serve: the radius that bounds the
    leaf count is already wider than the core, so the core lands in one leaf while the halo keeps
    splitting.
    """
    rng = np.random.default_rng(seed)
    core = rng.normal(0.0, 0.05, (int(0.8 * n), 4))
    halo = rng.normal(0.0, 5.0, (n - int(0.8 * n), 4))
    return np.vstack([core, halo]).astype(np.float64)


def _heaviest_leaf_share(balance):
    est = betula_cluster.Betula(
        n_clusters=4,
        feature="spherical",
        method="kmeans",
        threshold=0.0,
        max_leaves=200,
        seed=0,
        balance=balance,
    )
    est.fit(_dense_core_with_a_diffuse_halo())
    w = np.asarray(est.microcluster_weights_, dtype=np.float64)
    return float(w.max() / w.sum())


def test_balance_bounds_the_share_of_mass_one_leaf_may_hold():
    plain = _heaviest_leaf_share(None)
    capped = _heaviest_leaf_share(4.0)
    # 200 leaves ⇒ an ideal share of 1/200; `balance=4` allows four times that, and the uncapped
    # tree has to be well past it or the cap has nothing to bind on. It used to put over half the
    # mass in one leaf here; a merge ranked by what it costs will not concentrate that far, and
    # tightening the core does not bring it back (0.20-0.30 for core sigma from 0.05 down to 0.001),
    # because the cost of merging into a heavy leaf grows with the weight already in it.
    assert plain > 10.0 / 200.0, "the fixture must skew without the cap, or it tests nothing"
    assert capped <= 4.0 / 200.0
    assert capped < plain


def test_balance_leaves_the_budget_a_hard_bound():
    """`max_leaves` outranks the cap: an unreachable balance must not push the tree over budget."""
    est = betula_cluster.Betula(
        n_clusters=4, method="kmeans", threshold=0.0, max_leaves=200, seed=0, balance=0.001
    )
    est.fit(_dense_core_with_a_diffuse_halo())
    assert est.n_leaves_ <= 200


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), "yes", [1.0]])
def test_balance_nonpositive_raises(blobs, bad):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, balance=bad)
    with pytest.raises(ValueError):
        est.fit(x)


def _coarse_blobs(k=6, per=3000, seed=5):
    """Blobs summarised coarsely enough that one leaf holds far more than ten points."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-10, 10, (k, 2))
    x = np.vstack([rng.normal(c, 1.0, (per, 2)) for c in centers])
    x = (x - x.mean(0)) / x.std(0)
    return x.astype(np.float64), np.repeat(np.arange(k), per)


def _hdbscan_ari(x, y, min_samples, max_leaves=2000):
    est = betula_cluster.Betula(
        method="hdbscan",
        min_samples=min_samples,
        min_cluster_size=len(x) // 400,
        threshold=0.0,
        max_leaves=max_leaves,
    )
    ari = pytest.importorskip("sklearn.metrics").adjusted_rand_score
    labels = np.asarray(est.fit_predict(x))
    return ari(y, labels), est


def test_the_default_min_samples_reads_the_leaf_mass():
    x, y = _coarse_blobs()
    fixed, _ = _hdbscan_ari(x, y, 10)
    auto, est = _hdbscan_ari(x, y, None)
    assert auto > fixed + 0.1, f"auto {auto} against a fixed ten {fixed}"
    assert est.get_params()["min_samples"] is None


def test_min_samples_auto_is_the_same_request_as_none():
    x, y = _coarse_blobs()
    assert _hdbscan_ari(x, y, "auto")[0] == _hdbscan_ari(x, y, None)[0]


def test_an_explicit_min_samples_still_reaches_the_head():
    x, _ = _coarse_blobs()
    est = betula_cluster.Betula(n_clusters=6, method="dc-median", min_samples=200, max_leaves=500)
    assert est.get_params()["min_samples"] == 200
    assert len(np.asarray(est.fit_predict(x))) == len(x)


@pytest.mark.parametrize("bad", [0, -1, 2.5, "yes", [10]])
def test_min_samples_rejects_what_is_neither_a_count_nor_auto(blobs, bad):
    x, _ = blobs
    with pytest.raises(ValueError, match="min_samples"):
        betula_cluster.Betula(method="hdbscan", min_samples=bad).fit(x)


def _many_blobs(k=30, per=40, seed=3):
    """`k` overlapping 2-D blobs — enough of them that one k-means++ draw misses some."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 12.0, (k, 2))
    x = np.vstack([rng.normal(c, 1.6, (per, 2)) for c in centers])
    return x.astype(np.float64), np.repeat(np.arange(k), per)


def _kmeans_labels(x, k, **kw):
    est = betula_cluster.Betula(
        n_clusters=k,
        feature="spherical",
        method="kmeans",
        threshold=0.0,
        max_leaves=500,
        seed=0,
        **kw,
    )
    return np.asarray(est.fit_predict(x))


def test_more_restarts_change_the_kmeans_labels():
    x, _ = _many_blobs()
    one = _kmeans_labels(x, 30, n_init=1)
    many = _kmeans_labels(x, 30, n_init=32)
    assert not np.array_equal(one, many)


def test_the_default_restart_count_is_what_the_head_would_have_taken():
    x, _ = _many_blobs()
    assert np.array_equal(_kmeans_labels(x, 30), _kmeans_labels(x, 30, n_init=4))


@pytest.mark.parametrize("method", ["gmm", "ward", "hdbscan"])
def test_n_init_on_a_head_that_ignores_it_raises(blobs, method):
    x, _ = blobs
    with pytest.raises(ValueError, match="no effect on method"):
        betula_cluster.Betula(n_clusters=4, method=method, n_init=4).fit(x)


def test_n_init_must_be_at_least_one(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="n_init must be >= 1"):
        betula_cluster.Betula(n_clusters=4, method="kmeans", n_init=0).fit(x)


def test_n_init_round_trips_through_the_parameter_dict(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, method="kmeans", n_init=7)
    assert est.get_params()["n_init"] == 7
    assert betula_cluster.Betula(**est.get_params()).fit(x).get_params()["n_init"] == 7
    assert betula_cluster.Betula(n_clusters=4).get_params()["n_init"] is None


def test_n_init_reaches_the_functional_and_sparse_entry_points():
    x, _ = _many_blobs()
    one = betula_cluster.fit_predict(
        x, 30, feature="spherical", method="kmeans", threshold=0.0, max_leaves=500, n_init=1
    )
    many = betula_cluster.fit_predict(
        x, 30, feature="spherical", method="kmeans", threshold=0.0, max_leaves=500, n_init=32
    )
    assert not np.array_equal(np.asarray(one), np.asarray(many))
    sparse = pytest.importorskip("scipy.sparse")
    csr = sparse.csr_matrix(np.abs(x))
    labels = betula_cluster.fit_predict_sparse(csr, n_clusters=30, method="kmeans", n_init=8)
    assert len(labels) == len(x)


def _labels_at(balance, x, max_leaves=200, **kw):
    est = betula_cluster.Betula(
        n_clusters=4,
        feature="spherical",
        method="kmeans",
        threshold=0.0,
        max_leaves=max_leaves,
        seed=0,
        balance=balance,
        **kw,
    )
    return np.asarray(est.fit_predict(x)), est


def test_balance_auto_takes_the_cap_where_the_diagnostic_says_to():
    """`"auto"` is the measured rule, not a compromise: where one leaf holds over half the mass it
    must land on the `balance=4.0` answer, not somewhere between it and the uncapped one.

    100 leaves rather than the helper's 200. Since the rebuild started ranking merges by what they
    cost, this fixture no longer collapses at 200 (heaviest share 0.22, and the predictor is right
    not to arm); at 100 and below it still does, 0.81. The rule is unchanged — what changed is how
    tight the budget has to be before it has anything to fire on.
    """
    x = _dense_core_with_a_diffuse_halo()
    off, est_off = _labels_at(None, x, max_leaves=100)
    fixed, est_fixed = _labels_at(4.0, x, max_leaves=100)
    auto, est_auto = _labels_at("auto", x, max_leaves=100)
    w = np.asarray(est_off.microcluster_weights_, dtype=np.float64)
    assert w.max() / w.sum() > 0.5, "the fixture must trip the predictor, or it tests nothing"
    assert np.array_equal(auto, fixed)
    assert not np.array_equal(auto, off)
    assert est_auto.n_leaves_ == est_fixed.n_leaves_


def test_balance_auto_is_bit_identical_to_off_on_a_well_spread_tree(blobs):
    """The twelve cells below a 0.1 share were the reason the cap did not become a default. `"auto"`
    must not touch them at all — same labels, same leaf count, not merely a similar score.
    """
    x, _ = blobs
    off, est_off = _labels_at(None, x)
    auto, est_auto = _labels_at("auto", x)
    w = np.asarray(est_off.microcluster_weights_, dtype=np.float64)
    assert w.max() / w.sum() < 0.5
    assert np.array_equal(auto, off)
    assert est_auto.n_leaves_ == est_off.n_leaves_


def test_balance_auto_on_a_stream_arms_from_inside_the_build():
    """A stream cannot be summarised twice, so the tree watches its own mass instead. The case that
    proves it runs at all is the one a rebuild-triggered rule would miss: an absorption radius wide
    enough that everything lands in one leaf, so the tree never reaches its budget and never
    rebuilds.
    """
    x = _dense_core_with_a_diffuse_halo()
    kw = dict(n_clusters=2, feature="spherical", method="kmeans", threshold=1e4, max_leaves=200)
    plain = betula_cluster.Betula(**kw, balance=None)
    armed = betula_cluster.Betula(**kw, balance="auto")
    for chunk in np.array_split(x, 8):
        plain.partial_fit(chunk)
        armed.partial_fit(chunk)
    armed.partial_fit()
    with pytest.warns(UserWarning, match="1 leaves"):
        plain.partial_fit()  # the control collapses, and says so
    assert plain.n_leaves_ == 1, "the control must collapse, or the test proves nothing"
    assert armed.n_leaves_ > 1


def test_balance_auto_round_trips_through_the_parameter_dict(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, balance="auto")
    assert est.get_params()["balance"] == "auto"
    est.fit(x)
    assert est._est.get_params()["balance"] == "auto"  # what `load` reads back
    est.set_params(balance=2.5)
    assert est.get_params()["balance"] == 2.5


def test_balance_param_roundtrips():
    est = betula_cluster.Betula(n_clusters=4, balance=4.0)
    assert est.get_params()["balance"] == 4.0
    assert betula_cluster.Betula(**est.get_params()).get_params()["balance"] == 4.0
    assert (
        betula_cluster.Betula().get_params()["balance"] is None
    )  # default is the geometric budget


def test_balance_reaches_the_one_shot_path():
    x = _dense_core_with_a_diffuse_halo()
    kwargs = dict(n_clusters=4, feature="spherical", method="kmeans", max_leaves=200, seed=0)
    plain = betula_cluster.fit_predict(x, **kwargs)
    capped = betula_cluster.fit_predict(x, balance=4.0, **kwargs)
    assert not np.array_equal(plain, capped)


# ── robust CF (Huber / winsorized insertion) ─────────────────────────────────────────────────────


def test_huber_k_caps_absorbed_outlier_pull(blobs):
    # Winsorization's guarantee: an extreme point folded into a mature microcluster has its pull on
    # the centroid capped at the cluster scale. A huge threshold forces one microcluster, so the
    # metric is exactly that centroid: unclipped the outlier drags it, with `huber_k` it is clamped
    # to ~k·σ and the centroid barely moves.
    del blobs
    rng = np.random.default_rng(3)
    tight = rng.normal([0.0, 0.0], 0.3, (200, 2))
    data = np.vstack([tight, [[20.0, 0.0]]]).astype(np.float64)  # one far point on the +x axis

    def centroid_x(huber_k):
        est = betula_cluster.Betula(
            n_clusters=1,
            feature="diagonal",
            method="kmeans",
            threshold=1e6,
            seed=1,
            huber_k=huber_k,
        )
        est.fit(data)
        w = est.microcluster_weights_
        return abs(float(est.microcluster_centers_[int(np.argmax(w))][0]))

    plain = centroid_x(None)
    robust = centroid_x(2.0)
    assert robust < plain  # clipped outlier pulls the centroid far less
    assert robust < 0.05 < plain  # robust ≈ k·σ/n; plain ≈ 20/n


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_huber_k_nonpositive_raises(blobs, bad):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, huber_k=bad)
    with pytest.raises(ValueError):
        est.fit(x)


def test_huber_k_param_roundtrips():
    est = betula_cluster.Betula(n_clusters=4, huber_k=2.5)
    assert est.get_params()["huber_k"] == 2.5
    assert betula_cluster.Betula(**est.get_params()).get_params()["huber_k"] == 2.5
    assert betula_cluster.Betula().get_params()["huber_k"] is None  # default disables it


def test_huber_k_survives_save_load(blobs, tmp_path):
    x, _ = blobs
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="kmeans", threshold=0.05, seed=1, huber_k=2.0
    )
    est.fit(x)
    path = str(tmp_path / "robust.bin")
    est.save(path)
    loaded = betula_cluster.Betula.load(path)
    assert loaded.get_params()["huber_k"] == 2.0  # persisted via the engine, recovered on load


# ── constrained clustering (must-link / cannot-link, COP-KMeans) ──────────────────────────────────


def _cop(**kw):
    params = dict(n_clusters=4, feature="diagonal", method="kmeans", threshold=0.0, seed=1)
    params.update(kw)
    return betula_cluster.Betula(**params)


def test_must_link_puts_points_in_same_cluster(blobs):
    # Rows 0 and 600 sit in different blobs; a must-link forces them into one cluster regardless.
    x, _ = blobs
    est = _cop().fit(x, must_link=[(0, 600)])
    labels = np.asarray(est.predict(x))
    assert labels[0] == labels[600]


def test_cannot_link_splits_points(blobs):
    # Rows 0 and 1 are both in blob 0 (same cluster unconstrained); a cannot-link forces them apart.
    x, _ = blobs
    plain = np.asarray(_cop().fit(x).predict(x))
    assert plain[0] == plain[1]
    est = _cop().fit(x, cannot_link=[(0, 1)])
    labels = np.asarray(est.predict(x))
    assert labels[0] != labels[1]


def test_unconstrained_path_unaffected_by_none(blobs):
    # Passing must_link=None / cannot_link=None must reproduce the plain fit exactly.
    x, y = blobs
    a = np.asarray(_cop().fit(x).predict(x))
    b = np.asarray(_cop().fit(x, must_link=None, cannot_link=None).predict(x))
    assert np.array_equal(a, b)
    assert ari(a, y) > 0.95


def test_fit_predict_honours_constraints(blobs):
    x, _ = blobs
    labels = np.asarray(_cop().fit_predict(x, must_link=[(0, 600)]))
    assert labels.shape == (len(x),)
    assert labels[0] == labels[600]


def test_constraints_accept_ndarray_pairs(blobs):
    x, _ = blobs
    ml = np.array([[0, 600]], dtype=np.int64)
    est = _cop().fit(x, must_link=ml)
    labels = np.asarray(est.predict(x))
    assert labels[0] == labels[600]


def test_constraints_require_kmeans(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="kmeans"):
        _cop(method="gmm").fit(x, must_link=[(0, 1)])


def test_same_microcluster_cannot_link_raises():
    # Two identical rows collapse into one microcluster (threshold 0 absorbs only exact duplicates),
    # so a cannot-link between them is infeasible at the microcluster granularity.
    x = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0], [5.0, 5.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="same microcluster"):
        _cop(n_clusters=2).fit(x, cannot_link=[(0, 1)])


def test_infeasible_constraints_raise():
    # Three mutually cannot-linked points need three clusters; n_clusters=2 cannot satisfy them.
    x = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="infeasible"):
        _cop(n_clusters=2).fit(x, cannot_link=[(0, 1), (0, 2), (1, 2)])


def test_constraint_shape_validation(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match=r"\(m, 2\)"):
        _cop().fit(x, must_link=[(0, 1, 2)])


def test_constraint_row_index_out_of_range(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="out of range"):
        _cop().fit(x, must_link=[(0, 10**9)])


def test_sparse_with_constraints_raises(blobs):
    sp = pytest.importorskip("scipy.sparse")
    x, _ = blobs
    with pytest.raises(ValueError, match="dense"):
        _cop().fit(sp.csr_matrix(x), must_link=[(0, 1)])


# ── mixed numeric + categorical clustering (k-prototypes) ─────────────────────────────────────────


@pytest.fixture(scope="module")
def mixed():
    """Two clusters: numeric blobs (cols 0,1) each with a distinct dominant category (col 2)."""
    rng = np.random.default_rng(0)
    a = np.c_[rng.normal([0, 0], 0.4, (150, 2)), np.zeros(150)]
    b = np.c_[rng.normal([8, 8], 0.4, (150, 2)), np.ones(150)]
    x = np.vstack([a, b]).astype(np.float64)
    y = np.array([0] * 150 + [1] * 150)
    return x, y


@pytest.fixture(scope="module")
def mixed3():
    """Four groups that need all three blocks: numeric splits {0,1} from {2,3}, the direction is the
    only thing separating 0 from 1, and the category the only thing separating 2 from 3."""
    rng = np.random.default_rng(7)
    per = 60
    rows, truth = [], []
    for g, (site, angle, code) in enumerate(
        [(0.0, 0.0, 0.0), (0.0, np.pi, 0.0), (6.0, 0.0, 0.0), (6.0, 0.0, 1.0)]
    ):
        a = angle + rng.normal(0.0, 0.15, per)
        rows.append(
            np.c_[
                rng.normal(site, 0.35, per),
                rng.normal(0.0, 0.35, per),
                np.full(per, code),
                np.cos(a),
                np.sin(a),
            ]
        )
        truth += [g] * per
    return np.vstack(rows).astype(np.float64), np.array(truth)


def test_kprototypes_recovers_mixed_blobs(mixed):
    x, y = mixed
    kp = betula_cluster.KPrototypes(n_clusters=2, categorical=[2], seed=1)
    labels = np.asarray(kp.fit_predict(x))
    assert ari(labels, y) > 0.95
    assert kp.n_clusters_ == 2
    assert kp.cluster_centroids_.shape == (2, 2)  # two numeric dims
    assert kp.cluster_modes_.shape == (2, 1)  # one categorical dim
    assert kp.cluster_directions_.shape == (2, 0)  # no directional block asked for


def test_kprototypes_categorical_breaks_numeric_tie():
    # Numerically coincident points; only the categorical attribute separates the two groups.
    n = 100
    x = np.c_[np.zeros((2 * n, 1)), np.array([0] * n + [1] * n, dtype=float)]
    y = np.array([0] * n + [1] * n)
    kp = betula_cluster.KPrototypes(n_clusters=2, categorical=[1], gamma=1.0, seed=2)
    # The numeric part is a single point, so the summary is exactly two micro-clusters -- one per
    # requested cluster. That trips the leaf-budget floor, correctly: the partition here is entirely
    # the summary's and the head has no freedom left. It happens to be the right answer anyway.
    with pytest.warns(UserWarning, match=r"leaves per cluster"):
        labels = np.asarray(kp.fit_predict(x))
    assert ari(labels, y) > 0.99


def test_kprototypes_predict_on_new_points(mixed):
    x, y = mixed
    kp = betula_cluster.KPrototypes(n_clusters=2, categorical=[2], seed=1).fit(x)
    held = x[::3]
    assert ari(np.asarray(kp.predict(held)), y[::3]) > 0.95


def test_kprototypes_get_params_roundtrip():
    kp = betula_cluster.KPrototypes(
        n_clusters=3, categorical=[0, 2], directional=[3, 4], gamma=0.7, gamma_dir=0.2
    )
    params = kp.get_params()
    assert params["categorical"] == [0, 2]
    assert params["directional"] == [3, 4]
    assert params["gamma"] == 0.7
    assert params["gamma_dir"] == 0.2
    clone = betula_cluster.KPrototypes(**params)
    assert clone.get_params()["categorical"] == [0, 2]
    assert clone.get_params()["directional"] == [3, 4]
    assert clone.set_params(n_clusters=5).get_params()["n_clusters"] == 5


def test_kprototypes_requires_a_non_numeric_block(mixed):
    x, _ = mixed
    with pytest.raises(ValueError, match="categorical or directional column"):
        betula_cluster.KPrototypes(n_clusters=2, categorical=[]).fit(x)


@pytest.fixture(scope="module")
def all_categorical():
    """Three groups over four 5-code attributes: each row keeps its group's code with p = 0.8."""
    rng = np.random.default_rng(11)
    profiles = np.array([[0, 1, 2, 3], [4, 3, 0, 1], [2, 4, 3, 0]])
    truth = np.repeat(np.arange(3), 80)
    x = profiles[truth].copy()
    flip = rng.random(x.shape) < 0.2
    x[flip] = (x[flip] + rng.integers(1, 5, flip.sum())) % 5
    return x.astype(np.float64), profiles


def test_kprototypes_clusters_an_all_categorical_table_as_k_modes(all_categorical):
    x, profiles = all_categorical
    kp = betula_cluster.KPrototypes(n_clusters=3, categorical=[0, 1, 2, 3], seed=3)
    labels = np.asarray(kp.fit_predict(x))
    modes = np.asarray(kp.cluster_modes_)
    assert sorted(map(tuple, modes)) == sorted(map(tuple, profiles))
    # The planted profiles differ in every attribute, so a row with two flips can sit as close to
    # another profile as to its own; compare against the nearest profile wherever it is unique.
    to_profile = [next(i for i, p in enumerate(profiles) if (p == m).all()) for m in modes]
    d = (x[:, None, :] != profiles[None, :, :]).sum(axis=2)
    unique = (d == d.min(axis=1, keepdims=True)).sum(axis=1) == 1
    assert unique.sum() > 0.9 * len(x)
    assert np.array_equal(np.asarray(to_profile)[labels][unique], d.argmin(axis=1)[unique])
    assert kp.cluster_centroids_.shape == (3, 0)
    assert np.array_equal(np.asarray(kp.predict(x)), labels)
    # Huang's k-modes fixed point on the raw rows: every row is nearest (Hamming) to its own
    # cluster's mode, and every mode is the column-wise mode of its cluster's rows.
    hamming = (x[:, None, :] != modes[None, :, :]).sum(axis=2)
    assert np.all(hamming[np.arange(len(x)), labels] == hamming.min(axis=1))
    for c in range(3):
        rows = x[labels == c].astype(int)
        assert [np.bincount(col, minlength=5).argmax() for col in rows.T] == list(modes[c])


def test_kprototypes_all_categorical_partition_ignores_gamma(all_categorical):
    # With no numeric block, gamma multiplies every distance alike; at threshold 0 it cannot move
    # anything.
    x, _ = all_categorical

    def fit(gamma):
        kp = betula_cluster.KPrototypes(n_clusters=3, categorical=[0, 1, 2, 3], gamma=gamma)
        return np.asarray(kp.fit_predict(x))

    assert np.array_equal(fit(1.0), fit(7.0))


@pytest.mark.parametrize(
    ("cols", "blocks"),
    [(3, {"categorical": [0], "directional": [1, 2]}), (2, {"directional": [0, 1]})],
)
def test_kprototypes_a_directional_block_needs_a_numeric_one(cols, blocks):
    x = np.ones((4, cols), dtype=np.float64)
    with pytest.raises(ValueError, match="numeric column to be priced against"):
        betula_cluster.KPrototypes(n_clusters=2, **blocks).fit(x)


@pytest.mark.parametrize("block", ["categorical", "directional"])
def test_kprototypes_index_out_of_range(mixed, block):
    x, _ = mixed
    with pytest.raises(ValueError, match=f"{block} column index 5 is out of range"):
        betula_cluster.KPrototypes(n_clusters=2, **{block: [5]}).fit(x)


def test_kprototypes_rejects_a_column_claimed_by_two_blocks(mixed):
    x, _ = mixed
    with pytest.raises(ValueError, match="listed in more than one block"):
        betula_cluster.KPrototypes(n_clusters=2, categorical=[2], directional=[1, 2]).fit(x)


def test_kprototypes_rejects_a_one_column_directional_block(mixed):
    # A "direction" in one dimension is a sign, and a sign is a category -- accepting it would
    # silently give the block a two-point sphere on which every distance is 0 or 4.
    x, _ = mixed
    with pytest.raises(ValueError, match="at least two columns"):
        betula_cluster.KPrototypes(n_clusters=2, categorical=[2], directional=[1]).fit(x)


@pytest.mark.parametrize("bad", [-1.0, 0.5])
def test_kprototypes_bad_codes_raise(bad):
    x = np.array([[0.0, 0.0], [1.0, bad], [2.0, 1.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="non-negative integer"):
        betula_cluster.KPrototypes(n_clusters=2, categorical=[1]).fit(x)


def test_kprototypes_predict_dim_mismatch(mixed):
    x, _ = mixed
    kp = betula_cluster.KPrototypes(n_clusters=2, categorical=[2], seed=1).fit(x)
    with pytest.raises(ValueError, match="dimension mismatch"):
        kp.predict(x[:, :2])


def test_kprototypes_unfitted_raises():
    kp = betula_cluster.KPrototypes(n_clusters=2, categorical=[2])
    with pytest.raises(AttributeError):
        _ = kp.n_clusters_
    with pytest.raises(AttributeError):
        kp.predict(np.zeros((2, 3)))


def test_kprototypes_gamma_override_and_repr(mixed):
    x, y = mixed
    kp = betula_cluster.KPrototypes(n_clusters=2, categorical=[2], gamma=5.0, seed=1)
    labels = np.asarray(kp.fit_predict(x))
    assert ari(labels, y) > 0.95
    assert "KPrototypes" in repr(kp)


def test_kprototypes_set_params_invalid():
    kp = betula_cluster.KPrototypes()
    with pytest.raises(ValueError, match="Invalid parameter"):
        kp.set_params(bogus=1)


# ── the third block: direction ────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def directional():
    """One numeric column that says nothing and a 2-D direction that says everything.

    The two groups sit on top of each other numerically and differ only by pointing in opposite
    directions, so any labelling above chance is the directional block's doing.
    """
    rng = np.random.default_rng(3)
    n = 120
    ang = np.concatenate([rng.normal(0.0, 0.15, n), rng.normal(np.pi, 0.15, n)])
    x = np.c_[rng.normal(0.0, 0.5, 2 * n), np.cos(ang), np.sin(ang)]
    return x.astype(np.float64), np.array([0] * n + [1] * n)


def test_kprototypes_directional_block_splits_a_numeric_tie(directional):
    x, y = directional
    kp = betula_cluster.KPrototypes(n_clusters=2, directional=[1, 2], seed=1)
    assert ari(np.asarray(kp.fit_predict(x)), y) > 0.95
    # The default gamma_dir is derived from the numeric spread, so switching it off must cost.
    off = betula_cluster.KPrototypes(n_clusters=2, directional=[1, 2], gamma_dir=0.0, seed=1)
    assert ari(np.asarray(off.fit_predict(x)), y) < 0.5


def test_kprototypes_directional_columns_are_normalised_per_row(directional):
    # The block reads angle only: scaling each row's directional part by an arbitrary positive
    # factor must not move a single label. A block left unnormalised would let the magnitude
    # dominate the dot product and relabel the long rows.
    x, _ = directional
    kp = betula_cluster.KPrototypes(n_clusters=2, directional=[1, 2], seed=1)
    base = np.asarray(kp.fit_predict(x))
    scaled = x.copy()
    scaled[:, 1:] *= np.linspace(0.1, 20.0, len(x))[:, None]
    same = betula_cluster.KPrototypes(n_clusters=2, directional=[1, 2], seed=1)
    assert ari(np.asarray(same.fit_predict(scaled)), base) == pytest.approx(1.0)


def test_kprototypes_cluster_directions_are_unit_resultants(directional):
    x, _ = directional
    kp = betula_cluster.KPrototypes(n_clusters=2, directional=[1, 2], seed=1).fit(x)
    dirs = kp.cluster_directions_
    assert dirs.shape == (2, 2)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)
    # The two clusters point opposite ways, which is the fixture's whole content.
    assert float(dirs[0] @ dirs[1]) < -0.9


def test_kprototypes_a_zero_direction_row_does_not_vote():
    # Every micro-cluster here points at exactly +x or -x, so a query direction of (0, 1) is
    # orthogonal to all of them, and a query with no direction at all scores zero against all of
    # them: both add the same constant to every prototype, so both must land on the same label.
    # Dividing a zero row by its zero norm gives NaN; fabricating a unit vector for it gives a vote.
    rng = np.random.default_rng(11)
    n = 60
    x = np.c_[
        rng.normal(0.0, 1.0, 2 * n),
        np.r_[np.ones(n), -np.ones(n)],
        np.zeros(2 * n),
    ].astype(np.float64)
    kp = betula_cluster.KPrototypes(n_clusters=2, directional=[1, 2], gamma_dir=10.0, seed=1).fit(x)
    label = lambda d: int(kp.predict(np.array([[0.0, *d]], dtype=np.float64))[0])  # noqa: E731
    assert label((0.0, 0.0)) == label((0.0, 1.0))
    assert label((1.0, 0.0)) != label((-1.0, 0.0))  # a real direction does vote


def test_kprototypes_three_blocks_at_once(mixed3):
    x, y = mixed3
    kp = betula_cluster.KPrototypes(
        n_clusters=4, categorical=[2], directional=[3, 4], gamma=4.0, gamma_dir=4.0, seed=5
    )
    labels = np.asarray(kp.fit_predict(x))
    assert ari(labels, y) > 0.9
    assert kp.cluster_centroids_.shape == (4, 2)
    assert kp.cluster_modes_.shape == (4, 1)
    assert kp.cluster_directions_.shape == (4, 2)
    assert ari(np.asarray(kp.predict(x[::4])), y[::4]) > 0.9


# ── error contract ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [{"method": "bogus"}, {"feature": "bogus"}, {"absorb": "bogus"}],
)
def test_invalid_option_raises(blobs, kwargs):
    x, _ = blobs
    with pytest.raises(ValueError):
        betula_cluster.fit_predict(x, **kwargs)


def test_empty_array_raises():
    with pytest.raises(ValueError):
        betula_cluster.fit_predict(np.empty((0, 3)))


def test_integer_array_raises(blobs):
    x, _ = blobs
    with pytest.raises((ValueError, TypeError)):
        betula_cluster.fit_predict(x.astype(np.int64))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_input_raises(blobs, bad):
    x, _ = blobs
    xb = x.copy()
    xb[0, 0] = bad
    with pytest.raises(ValueError):
        betula_cluster.fit_predict(xb, 4)


def test_nonfinite_streaming_raises(blobs):
    x, _ = blobs
    xb = x.copy()
    xb[5, 1] = np.nan
    with pytest.raises(ValueError):
        betula_cluster.Betula(n_clusters=4).partial_fit(xb)


# ── scikit-learn parameter protocol ──────────────────────────────────────────────────────────


def test_get_params_returns_constructor_args():
    est = betula_cluster.Betula(n_clusters=4, feature="diagonal", method="gmm", threshold=0.05)
    p = est.get_params()
    assert p["n_clusters"] == 4
    assert p["feature"] == "diagonal"
    assert p["method"] == "gmm"
    assert p["threshold"] == 0.05
    # round-trips through the constructor (what sklearn.clone relies on)
    assert betula_cluster.Betula(**p).get_params() == p


def test_the_engine_reports_every_parameter_the_wrapper_carries():
    """`Betula.load` rebuilds the wrapper with `cls(**core.get_params())`, so a parameter the engine
    stores but does not report comes back as its default — the loaded model behaves one way and
    describes itself another, and `clone()` of it silently drops the setting. The engine's
    `get_params` is a hand-maintained mirror of the struct with nothing tying the two together,
    which is how `route_beam` and the three `projection` keys each went missing; this is the tie.

    The wrapper-only parameters are the exceptions: the wrapper resolves `memory_budget_mb` into
    `max_leaves` before the engine is built, and `load` recovers the already-resolved cap;
    `compute_labels` decides only what `fit` keeps on the wrapper, and no labels are saved."""
    core = set(betula_cluster._core.Betula(n_clusters=4).get_params())
    missing = set(betula_cluster._PARAM_NAMES) - core - set(betula_cluster._WRAPPER_ONLY)
    assert not missing, f"engine get_params omits {sorted(missing)}"


@pytest.mark.parametrize(
    "name", ["Betula", "WindowStream", "DenStream", "DbStream", "BregmanBetula", "KPrototypes"]
)
def test_the_wrapper_and_the_engine_default_every_parameter_alike(name):
    """Every estimator's defaults are written twice — the engine's constructor and the wrapper's
    `__init__` — and the test above ties only the names. A default that drifts is silent: `load`
    rebuilds from the engine's `get_params`, so a saved and reloaded default model would describe
    itself differently from a fresh one. Constructed with nothing but what the engine requires."""
    wrapper = getattr(betula_cluster, name)().get_params()
    engine_cls = getattr(betula_cluster._core, name)
    required = [
        k for k, p in inspect.signature(engine_cls).parameters.items() if p.default is p.empty
    ]
    engine = engine_cls(**{k: wrapper[k] for k in required}).get_params()
    assert set(engine) <= set(wrapper)

    def plain(v):
        return list(v) if isinstance(v, tuple) else v

    drifted = {k: (wrapper[k], engine[k]) for k in engine if plain(wrapper[k]) != plain(engine[k])}
    assert not drifted, f"(wrapper, engine) defaults differ: {drifted}"


def test_the_engine_fit_predict_defaults_like_the_estimator():
    """The free `fit_predict` carries a third copy of `Betula`'s defaults. pyo3 renders a default it
    cannot print as `...`; those come from the same Rust constants as the constructor's.
    `fit_predict_sparse` is not a copy: it runs a flat leader pass, and its defaults are its own."""
    assert betula_cluster.Betula().get_params() == betula_cluster._DEFAULTS
    params = inspect.signature(betula_cluster.fit_predict).parameters
    drifted = {
        k: (p.default, betula_cluster._DEFAULTS[k])
        for k, p in params.items()
        if k in betula_cluster._DEFAULTS
        and p.default is not Ellipsis
        and p.default != betula_cluster._DEFAULTS[k]
    }
    assert not drifted, f"(fit_predict, Betula) defaults differ: {drifted}"


def test_projection_survives_save_load(nmf_topics, tmp_path):
    """The engine stores the projection decomposed (rank, solver flags, sweeps) because the wire
    format predates the sum type, so reporting it means inverting that — which is why it was not
    reported at all."""
    x, _ = nmf_topics
    est = betula_cluster.Betula(
        n_clusters=3, method="kmeans", projection="svd", projection_dim=4, max_leaves=200, seed=0
    )
    est.fit(x)
    path = str(tmp_path / "model.bin")
    est.save(path)
    loaded = betula_cluster.Betula.load(path)

    assert loaded.get_params()["projection"] == "svd"
    assert loaded.get_params()["projection_dim"] == 4
    assert np.array_equal(np.asarray(est.predict(x)), np.asarray(loaded.predict(x)))


def test_set_params_updates_and_refits(blobs):
    x, y = blobs
    est = betula_cluster.Betula(n_clusters=2, threshold=0.05, max_leaves=300, seed=1)
    assert est.set_params(n_clusters=4, feature="diagonal", method="gmm") is est
    assert est.get_params()["n_clusters"] == 4
    assert ari(est.fit_predict(x), y) > 0.95


def test_set_params_invalid_key_raises():
    with pytest.raises(ValueError):
        betula_cluster.Betula().set_params(bogus=1)


def test_set_params_invalid_value_raises(blobs):
    x, _ = blobs
    est = betula_cluster.Betula().set_params(method="nope")  # recorded verbatim, not yet validated
    with pytest.raises(ValueError):
        est.fit(x)  # invalid value rejected when the engine builds


def test_sklearn_pipeline_smoke(blobs):
    pipeline = pytest.importorskip("sklearn.pipeline")
    pre = pytest.importorskip("sklearn.preprocessing")
    x, y = blobs
    pipe = pipeline.Pipeline(
        [
            ("scale", pre.StandardScaler()),
            (
                "cluster",
                betula_cluster.Betula(
                    n_clusters=4, feature="diagonal", method="gmm", max_leaves=300, seed=1
                ),
            ),
        ]
    )
    labels = pipe.fit_predict(x)
    assert ari(labels, y) > 0.9
    pipe.set_params(cluster__n_clusters=4)  # nested param access via the estimator's get/set_params


def test_sklearn_pipeline_predict_and_grid_search(blobs):
    # scikit-learn >= 1.6 reads `__sklearn_tags__` before `Pipeline.predict` and inside
    # `GridSearchCV`; without it both raise although `get_params` / `set_params` work.
    pipeline = pytest.importorskip("sklearn.pipeline")
    pre = pytest.importorskip("sklearn.preprocessing")
    selection = pytest.importorskip("sklearn.model_selection")
    x, y = blobs
    pipe = pipeline.make_pipeline(
        pre.StandardScaler(), betula_cluster.Betula(n_clusters=4, max_leaves=300, seed=1)
    )
    assert ari(pipe.fit(x).predict(x), y) > 0.9

    def distinct_labels(est, data, _y=None):
        return float(np.unique(est.predict(data)).size)

    grid = selection.GridSearchCV(
        betula_cluster.Betula(max_leaves=300, seed=1),
        {"n_clusters": [2, 4]},
        cv=selection.KFold(
            2, shuffle=True, random_state=0
        ),  # the fixture's rows are sorted by blob
        scoring=distinct_labels,
    ).fit(x)
    assert grid.best_params_ == {"n_clusters": 4}


@pytest.mark.parametrize(
    ("cls", "kwargs", "sparse"),
    [
        (betula_cluster.Betula, {}, True),
        (betula_cluster.DenStream, {}, False),
        (betula_cluster.DbStream, {}, False),
        (betula_cluster.KPrototypes, {"categorical": (0,)}, False),
        (betula_cluster.BregmanBetula, {}, False),
    ],
)
def test_sklearn_tags_name_every_estimator_a_clusterer(cls, kwargs, sparse):
    base = pytest.importorskip("sklearn.base")
    utils = pytest.importorskip("sklearn.utils")
    validation = pytest.importorskip("sklearn.utils.validation")
    exceptions = pytest.importorskip("sklearn.exceptions")
    est = cls(**kwargs)
    assert base.is_clusterer(est)
    assert utils.get_tags(est).input_tags.sparse is sparse
    with pytest.raises(exceptions.NotFittedError):
        validation.check_is_fitted(est)


@pytest.mark.parametrize("method", ["kmeans", "hdbscan"])
def test_betula_passes_sklearn_check_estimator(method):
    # `hdbscan` also covers a head that can find no cluster on the checks' tiny inputs.
    checks = pytest.importorskip("sklearn.utils.estimator_checks")
    with (
        pytest.warns(UserWarning, match="does not inherit from `sklearn.base.BaseEstimator`"),
        pytest.warns(UserWarning, match="SCIPY_ARRAY_API is not set"),
    ):
        results = checks.check_estimator(
            betula_cluster.Betula(n_clusters=3, method=method), on_fail=None
        )
    failed = [
        (r["check_name"], str(r["exception"])[:120]) for r in results if r["status"] == "failed"
    ]
    assert failed == []


def test_labels_kept_only_when_compute_labels_is_set(blobs):
    x, _ = blobs
    plain = betula_cluster.Betula(n_clusters=4, method="kmeans", max_leaves=300).fit(x)
    assert not hasattr(plain, "labels_")
    kept = betula_cluster.Betula(
        n_clusters=4, method="kmeans", max_leaves=300, compute_labels=True
    ).fit(x)
    np.testing.assert_array_equal(kept.labels_, kept.fit_predict(x))
    assert kept.n_features_in_ == 2


def test_constrained_fit_keeps_labels_when_asked(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(
        n_clusters=4, method="kmeans", max_leaves=300, compute_labels=True
    ).fit(x, must_link=[[0, 1]])
    assert est.labels_.shape == (len(x),)
    np.testing.assert_array_equal(est.fit_predict(x, must_link=[[0, 1]]), est.labels_)


def test_input_boundary_converts_integers_and_names_the_width(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, method="kmeans", max_leaves=300)
    est.fit(np.rint(x * 10).astype(np.int64))  # integers become float64
    with pytest.raises(ValueError, match="X has 3 features, but Betula is expecting 2"):
        est.predict(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="X has 3 features, but Betula is expecting 2"):
        est.partial_fit(np.zeros((2, 3)))
    est.partial_fit(x[:10])
    assert est.n_features_in_ == 2


def test_sparse_input_is_checked_against_the_fitted_width():
    sp = pytest.importorskip("scipy.sparse")
    x = sp.random(60, 5, density=0.4, format="csr", random_state=0)
    est = betula_cluster.Betula(n_clusters=2, method="kmeans").fit(x)
    with pytest.raises(ValueError, match="X has 4 features"):
        est.predict(sp.random(3, 4, density=0.5, format="csr", random_state=1))
    with pytest.raises(TypeError, match="sparse input is not supported"):
        est.predict_proba(x)


def test_unfitted_error_is_a_value_error_without_sklearn(monkeypatch):
    import importlib

    real = importlib.import_module

    def no_sklearn(name, *args):
        if name.startswith("sklearn"):
            raise ImportError(name)
        return real(name, *args)

    monkeypatch.setattr(importlib, "import_module", no_sklearn)
    with pytest.raises(ValueError, match="not fitted yet"):
        betula_cluster.Betula().predict(np.zeros((2, 2)))


def test_betula_fills_bertopics_cluster_slot(blobs):
    # BERTopic's `hdbscan_model=` slot calls `fit(X, y=None)`, reads `labels_`, and `transform`
    # calls `predict` on new rows (bertopic/_bertopic.py, `_cluster_embeddings`). No BERTopic here:
    # this is the contract its source relies on.
    x, y = blobs
    slot = betula_cluster.Betula(n_clusters=4, method="kmeans", max_leaves=300, compute_labels=True)
    assert slot.fit(x, y=None) is slot
    labels = np.asarray(slot.labels_)
    assert labels.shape == (len(x),) and ari(labels, y) > 0.9
    np.testing.assert_array_equal(slot.predict(x[:50]), labels[:50])


def test_sklearn_is_fitted_after_fit(blobs):
    validation = pytest.importorskip("sklearn.utils.validation")
    x, _ = blobs
    validation.check_is_fitted(betula_cluster.Betula(n_clusters=4, max_leaves=300).fit(x))


def test_sklearn_clone_roundtrip(blobs):
    base = pytest.importorskip("sklearn.base")
    x, y = blobs
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
    )
    cloned = base.clone(est)
    assert cloned.get_params() == est.get_params()
    assert ari(cloned.fit_predict(x), y) > 0.95


def test_predict_before_fit_raises(blobs):
    x, _ = blobs
    with pytest.raises(ValueError):
        betula_cluster.Betula().predict(x)


def test_predict_dim_mismatch_raises(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, threshold=0.05, max_leaves=300)
    est.fit(x)
    with pytest.raises(ValueError):
        est.predict(x[:, :1])


# ── Mapper topology ──────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def dumbbell():
    """Two dense 2-D blobs joined by a thin bridge — a clear topological bottleneck."""
    rng = np.random.default_rng(3)
    a = rng.normal([0.0, 0.0], 0.3, (600, 2))
    b = rng.normal([10.0, 0.0], 0.3, (600, 2))
    neck = np.c_[np.linspace(1.5, 8.5, 40), np.zeros(40)] + rng.normal(0, 0.05, (40, 2))
    return np.vstack([a, neck, b]).astype(np.float64)


def _mapped(data):
    est = betula_cluster.Betula(
        feature="spherical", method="hdbscan", threshold=0.0, max_leaves=300
    ).fit(data)
    return est, est.mapper(lens="coordinate", coordinate=0, resolution=8, gain=0.4, link_scale=3.0)


def test_mapper_coordinate_lens_finds_bridge(dumbbell):
    _est, g = _mapped(dumbbell)
    assert g.n_nodes >= 3
    assert g.n_edges >= 2
    assert g.node_centroids.shape == (g.n_nodes, 2)
    assert len(g.bridges) >= 1  # the neck between the blobs is a bridge
    assert np.all(g.bridges < g.n_edges)  # bridges index valid edges
    # CF-aware edge overlap: Bhattacharyya coefficient per edge, in [0, 1]; the bridge across the
    # sparse neck has lower distributional overlap than the densest within-blob edge.
    assert g.edge_overlap.shape == (g.n_edges,)
    assert np.all((g.edge_overlap >= 0.0) & (g.edge_overlap <= 1.0))
    assert g.edge_overlap[g.bridges].min() < g.edge_overlap.max()


def test_mapper_persistence_diagram(dumbbell):
    _est, g = _mapped(dumbbell)
    # both filtrations: one (birth, death) per node, finite classes on/above the diagonal
    for filt in ("overlap", "lens"):
        d = g.persistence(filt)
        assert d.shape == (g.n_nodes, 2)
        fin = d[np.isfinite(d[:, 1])]
        assert np.all(fin[:, 1] >= fin[:, 0] - 1e-9)
    # essentials (= connected components) carry inf; finite_only drops them.
    overlap = g.persistence("overlap")
    assert np.isinf(overlap[:, 1]).sum() >= 1
    finite = g.persistence("overlap", finite_only=True)
    assert finite.shape[0] >= 1
    assert np.all(np.isfinite(finite[:, 1]))
    # the dominant finite bar ranks the neck: its death is the sparsest bridge's Bhattacharyya gap.
    assert abs(finite[:, 1].max() - (1.0 - g.edge_overlap[g.bridges].min())) < 1e-9
    with pytest.raises(ValueError):
        g.persistence("nonsense")


@pytest.mark.parametrize("lens", ["density", "radius", "l2norm", "coordinate", "eccentricity"])
def test_mapper_lenses_run_and_conserve_mass(blobs, lens):
    est, x, _ = _fitted(blobs)
    g = est.mapper(lens=lens, resolution=6, gain=0.3)
    assert g.n_nodes == len(g.node_members) == g.node_mass.shape[0] == g.node_bin.shape[0]
    assert g.node_centroids.shape == (g.n_nodes, x.shape[1])
    assert g.edges.shape[1] == 3
    w = est.microcluster_weights_
    for members, mass in zip(g.node_members, g.node_mass, strict=True):
        assert np.all(members < est.n_leaves_)  # members are valid microcluster indices
        assert abs(w[members].sum() - mass) < 1e-6  # node mass == sum of its microclusters


def test_mapper_branch_points_have_high_degree(dumbbell):
    _est, g = _mapped(dumbbell)
    deg = np.zeros(g.n_nodes, dtype=int)
    for a, b, _w in g.edges:
        deg[a] += 1
        deg[b] += 1
    assert all(deg[i] >= 3 for i in g.branch_points)


def test_mapper_to_networkx_round_trips(dumbbell):
    nx = pytest.importorskip("networkx")
    _est, g = _mapped(dumbbell)
    graph = g.to_networkx()
    assert graph.number_of_nodes() == g.n_nodes
    assert graph.number_of_edges() == g.n_edges
    n_bridge_edges = sum(1 for _a, _b, d in graph.edges(data=True) if d["bridge"])
    assert n_bridge_edges == len(g.bridges)
    assert all(0.0 <= d["overlap"] <= 1.0 for _a, _b, d in graph.edges(data=True))
    assert isinstance(nx.Graph(), type(graph))


def test_mapper_before_fit_raises():
    with pytest.raises(AttributeError):
        betula_cluster.Betula().mapper()


def test_mapper_invalid_lens_raises(blobs):
    est, _, _ = _fitted(blobs)
    with pytest.raises(ValueError):
        est.mapper(lens="nonsense")


def test_mapper_coordinate_out_of_range_raises(blobs):
    est, _, _ = _fitted(blobs)
    with pytest.raises(ValueError):
        est.mapper(lens="coordinate", coordinate=99)


def test_mapper_stability_persistence_curve():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 2 * np.pi, 5000)
    x = (np.c_[3.0 * np.cos(t), 3.0 * np.sin(t)] + 0.18 * rng.standard_normal((5000, 2))).astype(
        np.float64
    )
    est = betula_cluster.Betula(
        feature="spherical", method="hdbscan", threshold=0.0, max_leaves=220
    ).fit(x)
    keys = {
        "resolution",
        "n_nodes",
        "n_edges",
        "n_branch_points",
        "n_bridges",
        "n_components",
        "n_loops",
    }

    kw = dict(lens="coordinate", coordinate=0, gain=0.4, link_scale=2.5, min_node_mass=20)
    rows = est.mapper_stability(resolutions=[8, 12, 16], **kw)
    assert len(rows) == 3
    assert all(set(r) == keys for r in rows)
    assert all(r["n_components"] >= 1 and r["n_loops"] >= 0 for r in rows)
    # a ring carries a persistent loop (β₁ == 1) — its closing edge exercises the cycle branch
    assert max(r["n_loops"] for r in rows) >= 1

    # default resolution sweep runs and returns one row per resolution
    assert len(est.mapper_stability(**kw)) == len(range(4, 30, 2))


def test_mapper_stability_before_fit_raises():
    with pytest.raises(AttributeError):
        betula_cluster.Betula().mapper_stability()


def test_mapper_stability_rejects_resolution_kwarg(blobs):
    est, _, _ = _fitted(blobs)
    with pytest.raises(ValueError):
        est.mapper_stability(resolution=5)  # `resolution` is swept; must use `resolutions=`


# ── coreset / soft assignment / diagnostics / representatives ─────────────────────────────────


def test_predict_proba_gmm_is_posterior(blobs):
    est, x, _ = _fitted(blobs)  # method="gmm"
    p = est.predict_proba(x)
    assert p.shape[0] == len(x)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert np.array_equal(p.argmax(axis=1), np.asarray(est.predict(x)))
    pr = est.microcluster_proba_
    assert pr.shape[0] == est.n_leaves_
    assert np.allclose(pr.sum(axis=1), 1.0, atol=1e-6)


def test_predict_proba_kmeans_heuristic_and_confidence(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="kmeans", threshold=0.05, max_leaves=300, seed=1
    ).fit(x)
    p = est.predict_proba(x)
    assert p.shape == (len(x), est.cluster_centers_.shape[0])
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    c = est.assignment_confidence(x)
    assert c.shape == (len(x),)
    assert np.all((c >= 0.0) & (c <= 1.0))


def test_export_coreset_conserves_mass(blobs):
    est, x, _ = _fitted(blobs)
    cs = est.export_coreset()
    assert cs.centers.shape == (est.n_leaves_, x.shape[1])
    assert cs.weights.shape == (est.n_leaves_,)
    assert cs.radii.shape == (est.n_leaves_,)
    assert abs(cs.n_points - len(x)) < 1e-6


def test_diagnostics_reports_compression_and_clusters(blobs):
    est, x, _ = _fitted(blobs)
    d = est.diagnostics()
    assert d["n_samples"] == len(x)
    assert d["compression_ratio"] > 1.0
    assert d["n_clusters"] == est.n_clusters_
    assert d["cluster_mass_max"] >= d["cluster_mass_min"]
    assert d["microcluster_radius_p99"] >= d["microcluster_radius_p50"] >= 0.0


def test_diagnostics_before_finalize_omits_cluster_block(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, threshold=0.05, max_leaves=300).partial_fit(x)
    d = est.diagnostics()
    assert "n_microclusters" in d
    assert "n_clusters" not in d


@pytest.mark.parametrize("method", ["medoid", "boundary", "outlier", "diverse"])
def test_representatives_are_cluster_members(blobs, method):
    est, x, _ = _fitted(blobs)
    reps = est.representatives(x, 0, method=method, k=5)
    assert 0 < len(reps) <= 5
    assert np.all(np.asarray(est.predict(x))[reps] == 0)


def test_representatives_empty_and_bad_method(blobs):
    est, x, _ = _fitted(blobs)
    assert est.representatives(x, 9999).size == 0  # out-of-range cluster → no members
    with pytest.raises(ValueError):
        est.representatives(x, 0, method="nope")


def test_cluster_profile_geometry(blobs):
    est, _, _ = _fitted(blobs)
    prof = est.cluster_profile(0)
    assert prof["cluster_id"] == 0
    assert prof["size"] > 0
    assert len(prof["center"]) == 2
    assert len(prof["nearest_clusters"]) >= 1
    assert all(np.isfinite(nc["distance"]) for nc in prof["nearest_clusters"])


# ── memory budget / drift / active learning ───────────────────────────────────────────────────


def test_memory_budget_controls_resolution(blobs):
    x, _ = blobs
    kw = dict(feature="spherical", method="kmeans", n_clusters=4, threshold=0.0)
    small = betula_cluster.Betula(memory_budget_mb=0.05, **kw).fit(x)
    big = betula_cluster.Betula(memory_budget_mb=50.0, **kw).fit(x)
    assert small.effective_max_leaves_ < big.effective_max_leaves_
    assert small.n_leaves_ <= small.effective_max_leaves_


def test_memory_budget_none_uses_configured_max_leaves(blobs):
    est, _, _ = _fitted(blobs)  # no budget → effective == configured max_leaves
    assert est.effective_max_leaves_ == est.max_leaves


def test_memory_budget_helper_clamps_and_scales():
    grow = betula_cluster._budget_max_leaves
    assert grow(1e-6, 10, "spherical", 32) == 33  # floor at branching + 1
    assert grow(10.0, 10, "spherical", 32) > grow(1.0, 10, "spherical", 32)


def test_memory_budget_clone_roundtrip():
    base = pytest.importorskip("sklearn.base")
    est = betula_cluster.Betula(memory_budget_mb=128.0)
    assert base.clone(est).get_params()["memory_budget_mb"] == 128.0


def test_snapshot_and_compare(blobs):
    est, x, _ = _fitted(blobs)
    s1 = est.snapshot()
    assert s1["n_clusters"] == est.n_clusters_
    same = betula_cluster.Betula.compare_snapshots(s1, s1)  # identical → ~zero drift
    assert same["n_clusters_before"] == same["n_clusters_after"]
    assert same["max_centroid_shift_radii"] == pytest.approx(0.0, abs=1e-9)
    assert len(same["matches"]) == s1["n_clusters"]
    assert all(np.isfinite(m["mass_ratio"]) for m in same["matches"])
    shifted = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
    ).fit(x + 5.0)
    drift = betula_cluster.Betula.compare_snapshots(s1, shifted.snapshot())
    assert drift["max_centroid_shift_radii"] > 0.0


@pytest.mark.parametrize("strategy", ["uncertain", "outlier"])
def test_active_learning_batch(blobs, strategy):
    est, x, _ = _fitted(blobs)
    idx = est.active_learning_batch(x, n=50, strategy=strategy)
    assert 0 < len(idx) <= 50
    assert np.all((idx >= 0) & (idx < len(x)))


def test_active_learning_bad_strategy(blobs):
    est, x, _ = _fitted(blobs)
    with pytest.raises(ValueError):
        est.active_learning_batch(x, strategy="nope")


# ── DenStream streaming density clusterer ─────────────────────────────────────────────────────


def test_denstream_recovers_blobs_streaming(blobs):
    x, y = blobs
    ds = betula_cluster.DenStream(eps=1.5, decay=0.001, beta=0.5, mu=4.0)
    for chunk in np.array_split(x, 5):
        ds.partial_fit(chunk)  # first chunk builds the engine, the rest stream into it
    labels = ds.predict(x)  # auto-finalizes the offline clustering on first predict
    assert ds.n_clusters_ >= 2
    assert ds.n_microclusters_ > 0
    mask = labels >= 0
    assert ari(labels[mask], y[mask]) > 0.9
    labels2 = ds.predict(x)  # already clustered → no re-cluster
    assert np.array_equal(labels, labels2)


def test_denstream_fit_predict_and_microcluster_shapes(blobs):
    x, _ = blobs
    ds = betula_cluster.DenStream(eps=1.5, decay=0.001, beta=0.5, mu=4.0)
    labels = ds.fit_predict(x)
    assert labels.shape == (len(x),)
    assert ds.microcluster_centers_.shape == (ds.n_microclusters_, x.shape[1])
    assert ds.microcluster_weights_.shape == (ds.n_microclusters_,)
    assert ds.microcluster_radii_.shape == (ds.n_microclusters_,)


def test_denstream_fit_and_explicit_cluster(blobs):
    x, _ = blobs
    ds = betula_cluster.DenStream(eps=1.5, decay=0.001, beta=0.5, mu=4.0).fit(x)
    assert ds.n_clusters_ >= 2
    ds.partial_fit(x[:100]).cluster()  # explicit streaming → cluster() path
    assert ds.n_microclusters_ > 0


def test_denstream_predict_before_fit_raises():
    with pytest.raises(AttributeError):
        betula_cluster.DenStream().predict(np.zeros((3, 2)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eps": float("inf")},
        {"eps": 1.0, "decay": float("inf")},
        {"eps": 1.0, "beta": 2.0},
        {"eps": 1.0, "beta": -0.5, "mu": -4.0},
    ],
)
def test_denstream_refuses_a_param_no_micro_cluster_can_carry(kwargs):
    # The model is built on the first partial_fit (the dimensionality is only known then), so the
    # rejection lands there rather than in the constructor.
    ds = betula_cluster.DenStream(**kwargs)
    with pytest.raises(ValueError):
        ds.partial_fit(np.zeros((3, 2)))


def test_denstream_param_protocol():
    ds = betula_cluster.DenStream(eps=2.0)
    assert ds.get_params()["eps"] == 2.0
    ds.set_params(decay=0.5)
    assert ds.decay == 0.5
    with pytest.raises(ValueError):
        ds.set_params(nope=1)
    assert "DenStream(eps=" in repr(ds)


def test_denstream_clone_roundtrip():
    base = pytest.importorskip("sklearn.base")
    ds = betula_cluster.DenStream(eps=1.5, decay=0.1, beta=0.3, mu=8.0)
    assert base.clone(ds).get_params() == ds.get_params()


def test_drift_is_reported_when_the_stream_moves_to_unoccupied_space():
    # The detector watches how far incoming points land from the micro-clusters the stream has
    # built, in units of the radius. A 50sigma move is far, so it is reported within one check
    # clock. The prefix is not asserted alarm-free: while the model is still filling in, the mean
    # routing distance really is falling, and a report of that is warm-up rather than a false
    # positive. The false-positive rate proper is measured in the Rust suite, against delta.
    rng = np.random.default_rng(0)
    ds = betula_cluster.DenStream(eps=1.0, decay=0.001, beta=0.5, mu=4.0)
    ds.partial_fit(rng.normal(size=(2000, 2)))
    settled = ds.drift_
    assert settled["window"] > 1000
    assert 0.0 < settled["distance"] < 2.0  # stationary data sits near one radius
    ds.partial_fit(rng.normal(loc=50.0, size=(500, 2)))
    moved = ds.drift_
    assert moved["alarms"] > settled["alarms"]
    assert 2000 <= moved["last_alarm"] < 2064  # within one check clock of the change


def test_drift_before_fit_raises_and_dbstream_reports_the_same_fields():
    with pytest.raises(AttributeError):
        _ = betula_cluster.DenStream().drift_
    rng = np.random.default_rng(0)
    ds = betula_cluster.DbStream(r=1.0, decay=0.001, alpha=0.5, min_weight=2.0)
    ds.partial_fit(rng.normal(size=(500, 2)))
    assert set(ds.drift_) == {"alarms", "last_alarm", "distance", "window"}
    assert ds.drift_["window"] > 0


# ── DbStream streaming density clusterer (shared density) ─────────────────────────────────────────


def test_dbstream_recovers_blobs_streaming(blobs):
    x, y = blobs
    ds = betula_cluster.DbStream(r=1.5, decay=0.0005, alpha=0.1, min_weight=2.0)
    for chunk in np.array_split(x, 5):
        ds.partial_fit(chunk)
    labels = np.asarray(ds.predict(x))  # lazily finalizes the offline step
    assert ds.n_clusters_ == 4
    assigned = np.where(labels < 0, 0, labels)
    assert ari(assigned, y) > 0.9


def test_dbstream_fit_predict_and_microcluster_shapes(blobs):
    x, _ = blobs
    ds = betula_cluster.DbStream(r=1.5, decay=0.0005)
    labels = np.asarray(ds.fit_predict(x))
    assert labels.shape == (len(x),)
    nmc = ds.n_microclusters_
    assert ds.microcluster_centers_.shape == (nmc, 2)
    assert ds.microcluster_weights_.shape == (nmc,)
    assert ds.microcluster_radii_.shape == (nmc,)


def test_dbstream_shared_density_keeps_close_blobs_separate():
    # Two tight blobs whose centres are within 2r (a distance rule would merge them) but with an
    # empty gap between → zero shared density → DbStream keeps them as two clusters.
    rng = np.random.default_rng(4)
    a = rng.normal([0.0, 0.0], 0.25, (200, 2))
    b = rng.normal([2.6, 0.0], 0.25, (200, 2))
    x = np.vstack([a, b]).astype(np.float64)
    ds = betula_cluster.DbStream(r=1.5, decay=0.0005).fit(x)
    assert ds.n_clusters_ == 2


def test_dbstream_explicit_cluster(blobs):
    x, _ = blobs
    ds = betula_cluster.DbStream(r=1.5, decay=0.0005)
    ds.partial_fit(x).cluster()
    assert ds.n_clusters_ == 4


def test_dbstream_predict_before_fit_raises():
    with pytest.raises(AttributeError):
        betula_cluster.DbStream().predict(np.zeros((3, 2)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"r": float("inf")},
        {"r": 1.0, "decay": float("inf")},
        {"r": 1.0, "min_weight": float("inf")},
    ],
)
def test_dbstream_refuses_a_param_no_micro_cluster_can_carry(kwargs):
    ds = betula_cluster.DbStream(**kwargs)
    with pytest.raises(ValueError):
        ds.partial_fit(np.zeros((3, 2)))


def test_dbstream_param_protocol():
    ds = betula_cluster.DbStream(r=2.0)
    assert ds.get_params()["r"] == 2.0
    ds.set_params(alpha=0.2)
    assert ds.alpha == 0.2
    with pytest.raises(ValueError):
        ds.set_params(nope=1)
    assert "DbStream(r=" in repr(ds)


def test_dbstream_clone_roundtrip():
    base = pytest.importorskip("sklearn.base")
    ds = betula_cluster.DbStream(r=1.5, decay=0.1, alpha=0.2, min_weight=3.0)
    assert base.clone(ds).get_params() == ds.get_params()


# ── quantile sketches (betula-sketch) ─────────────────────────────────────────────────────────


def test_kll_sketch_rank_error_and_merge():
    rng = np.random.default_rng(5)
    x = rng.lognormal(0.0, 1.0, 80_000)  # skewed
    s = betula_cluster.KllSketch(k=400, seed=1)
    s.update_many(x)
    assert s.count == len(x)
    for q in (0.5, 0.9, 0.99):  # rank-error guarantee: true rank of the estimate ≈ q
        true_q = float((x <= s.quantile(q)).mean())
        assert abs(true_q - q) < 0.03
    a = betula_cluster.KllSketch(256, 1)
    b = betula_cluster.KllSketch(256, 2)
    a.update_many(np.arange(50_000, dtype=np.float64))
    b.update_many(np.arange(50_000, 100_000, dtype=np.float64))
    a.merge(b)
    assert a.count == 100_000
    assert abs(a.quantile(0.5) - 50_000) / 100_000 < 0.03


def test_kll_sketch_edges():
    s = betula_cluster.KllSketch()
    assert s.count == 0
    s.update(2.0)
    assert s.quantile(0.5) == 2.0
    assert s.rank(5.0) == 1


def test_ddsketch_relative_error_and_merge():
    rng = np.random.default_rng(7)
    x = rng.lognormal(0.0, 1.0, 80_000)  # positive, skewed → relative error shines
    s = betula_cluster.DdSketch(alpha=0.01)
    s.update_many(x)
    assert s.alpha == 0.01
    for q in (0.5, 0.9, 0.99):
        truth = float(np.quantile(x, q))
        assert abs(s.quantile(q) - truth) / truth <= 0.02
    a = betula_cluster.DdSketch(0.01)
    b = betula_cluster.DdSketch(0.01)
    a.update_many(x[: len(x) // 2])
    b.update_many(x[len(x) // 2 :])
    a.merge(b)
    assert a.count == len(x)


def test_ddsketch_errors():
    with pytest.raises(ValueError):
        betula_cluster.DdSketch(alpha=0.0)
    with pytest.raises(ValueError):
        betula_cluster.DdSketch(alpha=0.01).merge(betula_cluster.DdSketch(alpha=0.02))


# ── sparse CSR input ──────────────────────────────────────────────────────────────────────────


def _sparse_kw():
    return dict(
        n_clusters=4, feature="diagonal", method="gmm", threshold=0.05, max_leaves=300, seed=1
    )


def test_sparse_fit_predict_matches_dense(blobs):
    sp = pytest.importorskip("scipy.sparse")
    x, y = blobs
    xs = sp.csr_matrix(x)
    dense = betula_cluster.Betula(**_sparse_kw()).fit_predict(x)
    sparse = betula_cluster.Betula(**_sparse_kw()).fit_predict(xs)
    assert np.array_equal(dense, sparse)  # the densify path is exact
    assert ari(sparse, y) > 0.9


def test_sparse_fit_then_predict(blobs):
    sp = pytest.importorskip("scipy.sparse")
    x, y = blobs
    xs = sp.csr_matrix(x)
    est = betula_cluster.Betula(**_sparse_kw()).fit(xs)
    assert est.n_clusters_ == 4
    assert est.microcluster_centers_.shape[1] == x.shape[1]
    assert ari(est.predict(xs), y) > 0.9


def test_sparse_streaming(blobs):
    sp = pytest.importorskip("scipy.sparse")
    x, y = blobs
    xs = sp.csr_matrix(x)
    est = betula_cluster.Betula(**_sparse_kw())
    for lo in range(0, x.shape[0], 600):
        est.partial_fit(xs[lo : lo + 600])
    est.partial_fit()  # finalize
    assert ari(est.predict(xs), y) > 0.9


def test_sparse_dim_mismatch_raises(blobs):
    sp = pytest.importorskip("scipy.sparse")
    x, _ = blobs
    est = betula_cluster.Betula(**_sparse_kw()).fit(sp.csr_matrix(x))
    wider = sp.csr_matrix(np.zeros((2, x.shape[1] + 5)))
    with pytest.raises(ValueError):
        est.predict(wider)


# ── O(nnz) sparse-native one-shot (fit_predict_sparse) ────────────────────────────────────────────


def _sparse_topics():
    """Two topics on disjoint high-dimensional feature blocks; returns (csr_matrix, labels)."""
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(0)
    d = 80
    rows = []
    for cols in ([0, 1, 2], [60, 61, 62]):
        for _ in range(150):
            r = np.zeros(d)
            for c in cols:
                r[c] = rng.random() + 0.5
            rows.append(r)
    y = np.array([0] * 150 + [1] * 150)
    return sp.csr_matrix(np.vstack(rows)), y


def test_fit_predict_sparse_recovers_topics():
    x, y = _sparse_topics()
    labels = np.asarray(
        betula_cluster.fit_predict_sparse(x, n_clusters=2, method="kmeans", threshold=0.5, seed=1)
    )
    assert labels.shape == (x.shape[0],)
    assert ari(labels, y) > 0.95


def _sparse_topic_blocks(n_docs=1200, n_terms=800, n_topics=4, seed=0):
    """`examples/10_sparse_highdim.py` in miniature: ~24 non-zeros a row, 85 % of them from the
    row's own topic block, topics interleaved so any leader budget sees all of them early."""
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(seed)
    block = n_terms // n_topics
    rows, cols, vals, y = [], [], [], []
    for d in range(n_docs):
        t = d % n_topics
        n_on = int(rng.integers(20, 30))
        n_topic = int(n_on * 0.85)
        c = np.r_[
            rng.integers(t * block, (t + 1) * block, n_topic),
            rng.integers(0, n_terms, n_on - n_topic),
        ]
        rows += [d] * len(c)
        cols += c.tolist()
        vals += (rng.random(len(c)) + 0.3).tolist()
        y.append(t)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_docs, n_terms)), np.array(y)


def test_fit_predict_sparse_recovers_topics_past_the_leader_budget():
    # Below the budget every row seeds its own leader and neither the summary nor the labelling has
    # to choose. Past it the flat pass handed the corpus to whichever leader grew first — its
    # centroid collapses toward the origin, so it is nearest to everything — and then labelled every
    # row from the shortest micro-cluster rather than the nearest *cluster*. Both scored ARI 0 here
    # against the dense tree's 1.0.
    x, y = _sparse_topic_blocks()
    labels = np.asarray(
        betula_cluster.fit_predict_sparse(
            x, n_clusters=4, method="kmeans", threshold=0.5, seed=1, max_leaves=300
        )
    )
    assert ari(labels, y) > 0.8


def test_fit_predict_sparse_normalizes_rows_for_the_directional_heads():
    # A vMF density lives on the unit sphere, so the estimator builds the engine with
    # `normalize=True` for `vmf` / `spherical-kmeans` — but that rule lived in `Betula._build`, and
    # this entry point is a module function that never goes through it. Fed raw rows, a leader's
    # norm multiplies the fitted concentration, the head's labels stop agreeing with the mixture it
    # hands back, and every row lands in the one broad component: ARI 0.000 against 0.95 here.
    x, y = _sparse_topic_blocks()
    for method in ("vmf", "spherical-kmeans"):
        labels = np.asarray(
            betula_cluster.fit_predict_sparse(
                x, n_clusters=4, method=method, threshold=0.5, seed=0, max_leaves=300
            )
        )
        assert ari(labels, y) > 0.9, method


def test_fit_predict_sparse_refuses_kmedoids_but_the_estimator_runs_it():
    """`kmedoids` is not on the `O(nnz)` path, and the CSR estimator is the documented alternative.

    A medoid centre is one micro-cluster, and on the flat leader summary a row's distance to one
    micro-cluster is dominated by that micro-cluster's norm rather than by the overlap that knows
    the topic — the effect `SparseCentroids::pooled` exists to avoid. Measured here: 0.017 by the
    head's own medoid rule and 0.002 by the micro-cluster route, against 1.000 through
    `Betula.fit`, which builds a real CF-tree from the same CSR.
    """
    x, y = _sparse_topic_blocks()
    with pytest.raises(ValueError, match="method"):
        betula_cluster.fit_predict_sparse(x, n_clusters=4, method="kmedoids")
    est = betula_cluster.Betula(n_clusters=4, method="kmedoids", threshold=0.5, max_leaves=300)
    assert ari(np.asarray(est.fit_predict(x)), y) > 0.9


@pytest.mark.parametrize("method", ["gmm-full", "ward"])
def test_fit_predict_sparse_other_heads(method):
    x, y = _sparse_topics()
    labels = np.asarray(
        betula_cluster.fit_predict_sparse(x, n_clusters=2, method=method, threshold=0.5, seed=1)
    )
    assert ari(labels, y) > 0.9


def test_fit_predict_sparse_rejects_dense():
    with pytest.raises(ValueError, match="sparse"):
        betula_cluster.fit_predict_sparse(np.zeros((4, 4)))


def test_fit_predict_sparse_invalid_method():
    x, _ = _sparse_topics()
    for bad in ("hdbscan", "spectral", "leiden"):  # none is wired for the sparse O(nnz) path
        with pytest.raises(ValueError, match="method"):
            betula_cluster.fit_predict_sparse(x, method=bad)


# ── hyperparameter tuning (betula_cluster.tuning) ────────────────────────────────────────────────


def test_tune_metrics_match_reference_values():
    # Exact hand-computed values pin the metric *formulas* — 100% line coverage does not (a mutant
    # like between/(k-1) -> between*(k-1) preserves argmax and survives the argmax-only tune tests).
    # Two well-separated clusters of two points each; values verified equal to scikit-learn's.
    from betula_cluster.tuning import adjusted_rand, calinski_harabasz, davies_bouldin

    x = np.array([[0.0, 0.0], [0.0, 2.0], [10.0, 0.0], [10.0, 2.0]])
    labels = np.array([0, 0, 1, 1])
    # CH = (between/(k-1)) / (within/(N-k)) = (100/1) / (4/2) = 50
    assert abs(calinski_harabasz(x, labels) - 50.0) < 1e-9
    # DB = mean_i max_{j!=i} (s_i + s_j) / d_ij = 0.5 * (0.2 + 0.2) = 0.2
    assert abs(davies_bouldin(x, labels) - 0.2) < 1e-9
    # ARI = 1 under any label permutation of a perfect partition; ~0 for a crossed partition.
    assert abs(adjusted_rand(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])) - 1.0) < 1e-9
    assert abs(adjusted_rand(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))) < 0.5


def test_dbcv_validates_density_partitions():
    pytest.importorskip("sklearn.datasets")  # make_moons has no clean NumPy one-liner
    from betula_cluster.tuning import dbcv
    from sklearn.datasets import make_blobs, make_moons

    x, y = make_blobs(n_samples=600, centers=3, cluster_std=0.4, random_state=0)
    # a correct dense partition scores well above a random one; both stay in [-1, 1].
    good = dbcv(x, y)
    bad = dbcv(x, np.random.default_rng(1).integers(0, 3, size=len(y)))
    assert -1.0 <= bad < good <= 1.0
    assert good > 0.3
    # non-convex moons: DBCV validates the correct shape (positive), unlike the convex metrics.
    xm, ym = make_moons(n_samples=400, noise=0.05, random_state=0)
    assert dbcv(xm, ym) > 0.0


def test_dbcv_edge_cases():
    from betula_cluster.tuning import dbcv

    x = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [0.1, 0.1],
            [0.05, 0.05],
            [0.2, 0.1],  # cluster 0
            [10.0, 10.0],
            [10.1, 10.0],  # cluster 1 (2 → MST-leaf fallback for DSC)
            [20.0, 20.0],  # cluster 2 (singleton → skipped)
            [30.0, 30.0],  # noise
        ]
    )
    labels = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, -1])
    assert -1.0 <= dbcv(x, labels) <= 1.0
    # fewer than two clusters → the worst score
    assert dbcv(x, np.zeros(len(x), dtype=int)) == -1.0
    assert dbcv(x, -np.ones(len(x), dtype=int)) == -1.0
    # subsampling path (n > sample_cap) is deterministic under a fixed seed
    big, by = _blobs_xl()
    assert dbcv(big, by, sample_cap=1500, seed=0) == dbcv(big, by, sample_cap=1500, seed=0)


def _blobs_xl():
    # NumPy-only blobs (no sklearn) so the subsampling-path test runs on the numpy-only CI matrix.
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [9, 0], [0, 9], [9, 9]], dtype=float)
    x = np.vstack([rng.normal(c, 0.5, (500, 2)) for c in centers])
    y = np.repeat(np.arange(4), 500)
    return x, y


def test_tune_dbcv_objective(blobs):
    x, _ = blobs
    result = betula_cluster.tune(x, n_clusters=4, objective="dbcv", n_trials=6, seed=0)
    assert result.best_score == max(t.score for t in result.trials)  # dbcv maximizes


def test_tune_random_returns_best(blobs):
    x, _ = blobs
    result = betula_cluster.tune(x, n_clusters=4, n_trials=6, seed=0)
    assert isinstance(result, betula_cluster.TuneResult)
    assert len(result.trials) == 6
    assert set(result.best_params) == {"max_leaves", "feature", "normalize"}
    assert np.isfinite(result.best_score)
    assert result.best_score == max(t.score for t in result.trials)  # calinski_harabasz maximizes


def test_tune_davies_bouldin_minimizes(blobs):
    x, _ = blobs
    result = betula_cluster.tune(x, n_clusters=4, objective="davies_bouldin", n_trials=6, seed=1)
    assert result.best_score == min(t.score for t in result.trials)


def test_tune_multi_objective_returns_pareto(blobs):
    x, _ = blobs
    result = betula_cluster.tune(x, n_clusters=4, n_trials=8, multi_objective=True, seed=2)
    assert result.pareto  # at least one non-dominated config
    assert all(p in result.trials for p in result.pareto)


def test_tune_ari_objective_with_labels(blobs):
    x, y = blobs
    result = betula_cluster.tune(x, n_clusters=4, y=y, objective="ari", n_trials=6, seed=0)
    assert -0.5 <= result.best_score <= 1.0


def test_tune_ari_without_labels_raises(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="requires ground-truth"):
        betula_cluster.tune(x, n_clusters=4, objective="ari")


@pytest.mark.parametrize("objective", ["simplified_silhouette", "medoid_silhouette"])
def test_tune_can_select_on_a_leaf_silhouette(blobs, objective):
    x, _ = blobs
    result = betula_cluster.tune(x, n_clusters=4, objective=objective, n_trials=6, seed=3)
    assert result.best_score == max(t.score for t in result.trials)  # both maximize
    # The score is the leaf index of the winning configuration, not a point-level stand-in.
    est = betula_cluster.Betula(n_clusters=4, seed=3, **result.best_params).fit(x)
    assert est.validity()[objective] == pytest.approx(result.best_score)


#: One row per head-specific keyword: the keyword, a value that is not its default, a head that
#: reads it and a head that does not.
_HEAD_KEYWORDS = [
    ("min_samples", 25, "hdbscan", "kmeans"),
    ("min_cluster_size", 25, "hdbscan", "kmeans"),
    ("graph_degree", 16, "hdbscan", "kmeans"),
    ("resolution", 1.5, "leiden", "kmeans"),
    ("covariance_weight", 0.5, "leiden", "kmeans"),
    ("tangent_weight", 0.5, "leiden", "kmeans"),
    ("tangent_rank", 3, "leiden", "kmeans"),
    ("n_iterations", 2, "leiden", "kmeans"),
    ("leaf_graph", "mass", "leiden", "kmeans"),
    ("kappa", "shared", "vmf", "kmeans"),
    ("hartigan", True, "kmeans", "ward"),
    ("equal_size", True, "kmeans", "ward"),
    ("rank", 1, "mppca", "ward"),
    ("fuzzifier", 1.5, "fuzzy-cmeans", "kmeans"),
    ("gini_threshold", 0.3, "genie", "kmeans"),
]


@pytest.mark.parametrize("keyword,value,reader,ignorer", _HEAD_KEYWORDS)
def test_a_head_specific_keyword_raises_on_a_head_that_ignores_it(
    blobs, keyword, value, reader, ignorer
):
    x, _ = blobs
    with pytest.raises(ValueError, match=f"{keyword} has no effect on method='{ignorer}'"):
        betula_cluster.Betula(n_clusters=4, method=ignorer, **{keyword: value}).fit(x)
    # ...and the same keyword on the head that reads it is a fit, not an error.
    betula_cluster.Betula(
        n_clusters=4, method=reader, max_leaves=200, **{keyword: value}
    ).fit_predict(x)


@pytest.mark.parametrize("keyword,value,reader,ignorer", _HEAD_KEYWORDS)
def test_the_functional_entry_point_refuses_the_same_pairs(blobs, keyword, value, reader, ignorer):
    x, _ = blobs
    with pytest.raises(ValueError, match="has no effect on method"):
        betula_cluster.fit_predict(x, n_clusters=4, method=ignorer, **{keyword: value})


def test_a_zero_iteration_fit_is_refused_at_every_entry_point(blobs):
    """`max_iter=0` used to run the GMM E-step zero times and label every point 0 -- a successful
    fit of one cluster, reported as if it were an answer."""
    x, _ = blobs
    # The wrappers build their engine at `fit`, so that is where the boundary check lands.
    for call in (
        lambda: betula_cluster.Betula(n_clusters=4, max_iter=0).fit(x),
        lambda: betula_cluster.fit_predict(x, n_clusters=4, max_iter=0),
        lambda: betula_cluster.BregmanBetula(n_clusters=4, max_iter=0).fit(np.abs(x)),
        lambda: betula_cluster.KPrototypes(n_clusters=4, categorical=[0], max_iter=0).fit(x),
    ):
        with pytest.raises(ValueError, match="max_iter must be >= 1"):
            call()


def test_one_iteration_is_accepted_and_is_a_fit(blobs):
    x, _ = blobs
    labels = betula_cluster.Betula(n_clusters=4, method="gmm", max_iter=1, seed=0).fit_predict(x)
    assert len(np.unique(labels)) > 1


@pytest.mark.parametrize("shape", [{"branching": 1}, {"branching": 0}, {"leaf_cap": 0}])
def test_a_tree_shape_load_refuses_is_refused_at_every_entry_point(blobs, shape):
    """These fitted without complaint, and the model they left behind saved and then failed to
    load -- the mistake surfaced as far from where it was made as it could."""
    x, _ = blobs
    for call in (
        lambda: betula_cluster.Betula(n_clusters=4, **shape).fit(x),
        lambda: betula_cluster.fit_predict(x, n_clusters=4, **shape),
        lambda: betula_cluster.BregmanBetula(n_clusters=4, **shape).fit(np.abs(x)),
        lambda: betula_cluster.WindowStream(**shape).partial_fit(x, 0.0),
    ):
        with pytest.raises(ValueError, match="branching must be >= 2 and leaf_cap >= 1"):
            call()


def test_one_entry_leaves_are_accepted_and_hold_the_leaf_budget(blobs):
    """With no sibling inside a leaf to merge, every rebuild at `leaf_cap=1` merged nothing, and
    the fit kept each of the 2400 rows as a leaf of its own against a budget of 50."""
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, method="kmeans", leaf_cap=1, max_leaves=50).fit(x)
    assert est.n_leaves_ <= 50


def _with_row_7(x, dtype, value):
    out = x.astype(dtype)
    out[7, 1] = value
    return out


@pytest.mark.parametrize(("dtype", "big"), [(np.float64, 1e200), (np.float32, 1e20)])
def test_a_row_a_fit_cannot_square_is_refused_at_every_entry_point(blobs, dtype, big):
    """Finite, so past the finiteness check: `kmeans` then indexed `usize::MAX` on the float64 row,
    `normalize=True` scaled it to zero without a word, and the rest took it in."""
    x, _ = blobs
    bad = _with_row_7(x, dtype, big)
    fitted = betula_cluster.Betula(n_clusters=4).fit(x.astype(dtype))
    for call in (
        lambda: betula_cluster.Betula(n_clusters=4, method="kmeans").fit(bad),
        lambda: betula_cluster.fit_predict(bad, n_clusters=4),
        lambda: betula_cluster.Betula(n_clusters=4, normalize=True).fit(bad),
        lambda: betula_cluster.Betula(n_clusters=4, method="hyperbolic").fit(bad),
        lambda: fitted.partial_fit(bad),
        lambda: fitted.predict(bad),
    ):
        with pytest.raises(ValueError, match="row 7 has squared norm"):
            call()


def test_the_float64_estimators_refuse_a_row_they_cannot_square(blobs):
    """They widen a float32 row to float64 first, so only a float64 row can be past their bound."""
    x, _ = blobs
    bad = _with_row_7(x, np.float64, 1e200)
    for call in (
        lambda: betula_cluster.BregmanBetula(n_clusters=4).fit(np.abs(bad)),
        lambda: betula_cluster.WindowStream().partial_fit(bad, 0.0),
        lambda: betula_cluster.KPrototypes(n_clusters=4, categorical=[0]).fit(bad),
    ):
        with pytest.raises(ValueError, match="row 7 has squared norm"):
            call()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_row_norm_bound_is_the_dtype_max_over_2_to_the_56(blobs, dtype):
    x, _ = blobs
    edge = math.sqrt(float(np.finfo(dtype).max) / 2.0**56)
    betula_cluster.Betula(n_clusters=4, method="kmeans").fit(_with_row_7(x, dtype, 0.99 * edge))
    with pytest.raises(ValueError, match="row 7 has squared norm"):
        betula_cluster.Betula(n_clusters=4, method="kmeans").fit(_with_row_7(x, dtype, 1.01 * edge))


def test_a_float64_chunk_past_float32_is_refused_by_a_float32_model(blobs):
    """A float32 model casts a float64 chunk down, and 1e39 is finite until the cast makes it
    `inf` -- after the finiteness check, which read the float64 values."""
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, method="kmeans").fit(x.astype(np.float32))
    with pytest.raises(ValueError, match="row 7 has squared norm inf"):
        est.partial_fit(_with_row_7(x, np.float64, 1e39))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_row_past_the_bound_only_in_the_float32_frame_is_refused_before_any_insert(blobs, dtype):
    """Every row is inside the bound as given, with column 1 at ``0.6 * edge``, and so is the
    float32 origin (the median). Row 2000 flips to ``-0.6 * edge``, past the bound once the origin
    is taken off, which only the float32 frame does. The check reads the shifted rows in a pass of
    its own, so the refusal names that row and the tree has taken none of the 2000 rows before it.
    `gmm`, because the wrapper answers a `kmeans` `predict_proba` without the engine."""
    x, _ = blobs
    edge = math.sqrt(float(np.finfo(np.float32).max) / 2.0**56)
    good = x.astype(np.float32)
    good[:, 1] = 0.6 * edge
    bad = good.copy()
    bad[2000, 1] = -0.6 * edge
    with pytest.raises(ValueError, match=r"^row 2000 has squared norm .* a float32 fit can square"):
        betula_cluster.Betula(n_clusters=4, method="gmm", threshold=0.0).fit(bad)
    est = betula_cluster.Betula(n_clusters=4, method="gmm", threshold=0.0).fit(good)
    leaves, weights = est.n_leaves_, np.array(est.microcluster_weights_)
    for call in (est.partial_fit, est.predict, est.predict_proba):
        with pytest.raises(ValueError, match=r"^row 2000 has squared norm"):
            call(bad.astype(dtype))
    assert est.n_leaves_ == leaves
    np.testing.assert_array_equal(est.microcluster_weights_, weights)


_FIT_EXTRA_SCRIPT = r"""
import sys

import betula_cluster
import numpy as np


def status(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024
    raise KeyError(key)


rng = np.random.default_rng(0)
n, d = 64_000, 800
centres = rng.normal(100.0, 4.0, (10, d)).astype(np.float32)
x = np.empty((n, d), dtype=np.float32)
for lo in range(0, n, 4_000):
    x[lo : lo + 4_000] = centres[rng.integers(0, 10, 4_000)]
    x[lo : lo + 4_000] += rng.standard_normal((4_000, d), dtype=np.float32)
est = betula_cluster.Betula(
    n_clusters=10, method="kmeans", max_leaves=200, threshold=0.0, seed=0, refine=int(sys.argv[1])
)
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
base = status("VmRSS")
est.fit(x)
print(status("VmHWM") - base, x.nbytes)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/status")
@pytest.mark.parametrize("refine", [0, 1])
def test_a_float32_fit_holds_no_copy_of_its_rows(tmp_path, refine):
    """A float32 fit works in a frame shifted by the per-coordinate median. Each phase that read the
    rows used to write the shifted rows out first, a copy of the whole array grown by doubling, so
    a fit's own peak was ~2x the array. Mapped a block at a time, the peak is the tree and a block.
    `refine` widened the rows to a float64 copy, twice the array; it now widens a row at a time.

    A subprocess, because the high-water mark is per process and is reset here once the rows exist.
    """
    script = tmp_path / "fit_extra.py"
    script.write_text(_FIT_EXTRA_SCRIPT)
    done = subprocess.run(
        [sys.executable, str(script), str(refine)],
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    extra, nbytes = map(int, done.stdout.split())
    assert nbytes >= 200 * 10**6
    assert extra < nbytes // 2, (
        f"fit-extra {extra / 2**20:.1f} MiB for a {nbytes / 2**20:.1f} MiB array"
    )


def test_a_sparse_row_a_fit_cannot_square_is_refused(blobs):
    sparse = pytest.importorskip("scipy.sparse")
    x, _ = blobs
    bad = sparse.csr_matrix(_with_row_7(x, np.float64, 1e200))
    fitted = betula_cluster.Betula(n_clusters=4).fit(sparse.csr_matrix(x))
    for call in (
        lambda: betula_cluster.Betula(n_clusters=4).fit(bad),
        lambda: betula_cluster.fit_predict_sparse(bad, n_clusters=4),
        lambda: fitted.predict(bad),
    ):
        with pytest.raises(ValueError, match="row 7 has squared norm"):
            call()


def test_a_head_specific_keyword_left_at_its_default_is_not_a_request(blobs):
    """The default cannot be evidence of intent: `rank=2` is what every caller passes who never
    thought about `rank` at all, so only a changed value is an error."""
    x, _ = blobs
    defaults = betula_cluster._DEFAULTS
    for keyword, _value, _reader, ignorer in _HEAD_KEYWORDS:
        betula_cluster.Betula(
            n_clusters=4, method=ignorer, max_leaves=200, **{keyword: defaults[keyword]}
        ).fit(x)


def test_tune_unknown_objective_raises(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="unknown objective"):
        betula_cluster.tune(x, n_clusters=4, objective="silhouette")


def test_tune_unknown_sampler_raises(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="unknown sampler"):
        betula_cluster.tune(x, n_clusters=4, sampler="grid")


def test_tune_custom_space_and_fixed(blobs):
    x, _ = blobs
    space = {"max_leaves": ("cat", [64, 128]), "normalize": ("cat", [False])}
    result = betula_cluster.tune(x, n_clusters=4, space=space, n_trials=4, seed=0, method="gmm")
    for tr in result.trials:
        assert tr.params["max_leaves"] in (64, 128)
        assert tr.params["normalize"] is False


def test_tune_metrics_and_degenerate():
    tuning = betula_cluster.tuning
    x = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    two = np.array([0, 0, 1, 1])
    assert tuning.calinski_harabasz(x, two) > 0
    assert tuning.davies_bouldin(x, two) >= 0
    one = np.zeros(4, dtype=int)  # a single cluster is unscoreable → sentinel
    assert tuning.calinski_harabasz(x, one) == float("-inf")
    assert tuning.davies_bouldin(x, one) == float("inf")


def test_tune_adjusted_rand():
    tuning = betula_cluster.tuning
    a = np.array([0, 0, 1, 1])
    assert tuning.adjusted_rand(a, a) == pytest.approx(1.0)
    assert tuning.adjusted_rand(a, np.array([0, 0, 0, 0])) == pytest.approx(0.0)
    # trivial identical partitions hit the maximum == expected fast path
    assert tuning.adjusted_rand(np.zeros(3, dtype=int), np.zeros(3, dtype=int)) == 1.0


def test_tune_internal_guards():
    tuning = betula_cluster.tuning
    with pytest.raises(ValueError, match="parameter spec"):
        tuning._sample(np.random.default_rng(0), ("linear", 1, 2))
    x = np.zeros((4, 2))
    one_label = np.zeros(4, dtype=int)
    assert tuning._score(x, one_label, None, "davies_bouldin", None) == float("inf")
    assert tuning._score(x, one_label, None, "calinski_harabasz", None) == float("-inf")


def test_tune_metric_extreme_scores():
    tuning = betula_cluster.tuning
    # perfectly tight clusters (zero within-cluster scatter) → Calinski-Harabasz is +inf (best)
    x = np.array([[0.0, 0.0], [0.0, 0.0], [9.0, 9.0], [9.0, 9.0]])
    assert tuning.calinski_harabasz(x, np.array([0, 0, 1, 1])) == float("inf")
    # two distinct clusters with coincident centroids → Davies-Bouldin is +inf (worst), never a
    # false 0.0 that would rank a bad clustering as perfect
    xdb = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    assert tuning.davies_bouldin(xdb, np.array([0, 0, 1, 1])) == float("inf")


def test_tune_finalize_keeps_best_infinity():
    tuning = betula_cluster.tuning
    trial = tuning.Trial
    perfect = trial(params={"i": 1}, score=float("inf"), n_leaves=5, time_s=0.1)  # best CH
    okay = trial(params={"i": 2}, score=100.0, n_leaves=8, time_s=0.2)
    worst = trial(params={"i": 3}, score=float("-inf"), n_leaves=3, time_s=0.05)  # worst sentinel
    res = tuning._finalize([perfect, okay, worst], "calinski_harabasz", multi_objective=True)
    assert res.best_score == float("inf") and res.best_params == {"i": 1}  # was dropped pre-fix
    assert perfect in res.pareto and worst not in res.pareto
    # all-worst pool → fall back to the raw trials instead of an empty selection
    only_worst = tuning._finalize([worst], "calinski_harabasz", multi_objective=False)
    assert only_worst.best_params == {"i": 3}


def test_auto_threshold_small_data_is_noop(blobs):
    # n below the pilot cap: "auto" starts from zero exactly like the default, no double-fit.
    x, _ = blobs
    kw = dict(n_clusters=4, method="kmeans", seed=0)
    auto = betula_cluster.Betula(threshold="auto", **kw).fit(x)
    base = betula_cluster.Betula(threshold=0.0, **kw).fit(x)
    assert auto.get_params()["threshold"] == "auto"  # configured value kept verbatim (sklearn)
    assert auto._auto_threshold == 0.0  # pilot skipped
    assert auto.threshold_ == base.threshold_  # ⇒ identical resolved tree
    np.testing.assert_array_equal(auto.predict(x), base.predict(x))
    auto.fit(x)  # refit reuses the cached estimate (cache-hit path), still a no-op
    assert auto._auto_threshold == 0.0


def test_auto_threshold_warm_starts_large_n():
    # n above the pilot cap: the subsample pilot picks a real warm-start threshold, and the full
    # fit rebuilds no more than the cold (threshold=0) build while matching its clustering.
    ari = pytest.importorskip("sklearn.metrics").adjusted_rand_score
    rng = np.random.default_rng(0)
    centers = [[0, 0], [9, 0], [0, 9], [9, 9]]
    x = np.vstack([rng.normal(c, 0.5, (1500, 2)) for c in centers])
    y = np.repeat(np.arange(4), 1500)
    kw = dict(n_clusters=4, method="kmeans", max_leaves=200, seed=0)
    auto = betula_cluster.Betula(threshold="auto", **kw).fit(x)
    base = betula_cluster.Betula(threshold=0.0, **kw).fit(x)
    assert auto._auto_threshold > 0.0  # pilot on the subsample chose a positive warm start
    assert auto.threshold_ > 0.0
    assert auto.n_rebuilds_ <= base.n_rebuilds_  # warm start never rebuilds more than cold
    assert ari(y, auto.predict(x)) >= 0.9


def test_auto_threshold_fit_predict(blobs):
    x, _ = blobs
    labels = betula_cluster.Betula(
        threshold="auto", n_clusters=4, method="kmeans", seed=0
    ).fit_predict(x)
    assert len(labels) == len(x)


def test_auto_threshold_rejects_sparse():
    sp = pytest.importorskip("scipy.sparse")
    x = sp.random(60, 8, density=0.2, format="csr", random_state=0)
    with pytest.raises(ValueError, match="requires a dense array"):
        betula_cluster.Betula(threshold="auto").fit(x)


def test_auto_threshold_streaming(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(threshold="auto", n_clusters=4, method="kmeans", seed=0)
    est.partial_fit(x[:1200])  # first batch resolves + caches the estimate
    cached = est._auto_threshold
    est.partial_fit(x[1200:])  # subsequent batch keeps the same tree, no re-pilot
    assert est._auto_threshold == cached
    est.partial_fit()  # finalize the streaming clustering (sklearn-Birch style)
    assert len(est.predict(x)) == len(x)


def test_auto_threshold_constrained(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(threshold="auto", method="kmeans", n_clusters=4, seed=0)
    est.fit(x, must_link=np.array([[0, 1]]))
    assert est.get_params()["threshold"] == "auto"
    assert len(est.predict(x)) == len(x)


def test_auto_threshold_set_params_resets_cache(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(threshold="auto", n_clusters=4, method="kmeans", seed=0).fit(x)
    assert est._auto_threshold is not None
    est.set_params(n_clusters=3)
    assert est._auto_threshold is None  # a param change invalidates the pilot estimate


def test_consensus_is_stable_on_separated_blobs(blobs):
    x, y = blobs
    res = betula_cluster.consensus(x, 4, n_runs=5, method="kmeans", threshold=0.05, max_leaves=300)
    assert res.labels.shape == (len(x),) and res.confidence.shape == (len(x),)
    assert res.confidence.min() >= 0.0 and res.confidence.max() <= 1.0
    assert res.n_runs == 5
    assert ari(res.labels, y) > 0.95  # consensus recovers the true partition
    assert res.mean_confidence > 0.95  # well-separated ⇒ every insertion order agrees


def test_consensus_confidence_drops_on_overlap():
    # heavily overlapping blobs: boundary points land in different clusters across insertion orders,
    # so their per-point confidence falls below 1.
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(c, 2.0, (400, 2)) for c in ([0, 0], [3, 0], [0, 3])])
    res = betula_cluster.consensus(x, 3, n_runs=6, method="kmeans", threshold=0.1, max_leaves=300)
    assert res.confidence.min() < 1.0
    assert (res.confidence < 1.0).any()


def test_consensus_single_run_is_trivially_confident(blobs):
    x, _ = blobs
    res = betula_cluster.consensus(x, 4, n_runs=1, method="kmeans", threshold=0.05, max_leaves=300)
    assert np.all(res.confidence == 1.0)  # one run always agrees with itself


def test_consensus_rejects_bad_n_runs(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="n_runs"):
        betula_cluster.consensus(x, 4, n_runs=0)


def test_consensus_rejects_density_method(blobs):
    x, _ = blobs
    outliers = np.array([[50.0, 50.0], [60.0, -60.0], [-70.0, 70.0]])  # guarantee HDBSCAN noise
    with pytest.raises(ValueError, match="partitional"):
        betula_cluster.consensus(np.vstack([x, outliers]), 4, method="hdbscan", threshold=0.05)


def test_the_alignment_is_a_bijection_and_costs_the_split_it_used_to_hide():
    """The §2.1 fixture of the 2026-09-08 review: a run that splits one cluster and merges two
    others, at fixed k. Mapping each cluster to its best-overlap reference counts the split as
    agreement; a bijection cannot, and the difference is 0.750 against 0.625."""
    reference = np.repeat(np.arange(4), 1000)
    other = reference.copy()
    other[:500] = 0  # A splits in two...
    other[500:1000] = 4
    other[2000:3000] = 1  # ...and C is merged into B
    aligned = betula_cluster._align_labels(other, reference)
    assert float((aligned == reference).mean()) == pytest.approx(0.625)


def test_a_run_with_more_clusters_than_the_reference_keeps_its_surplus():
    """A bijection cannot place every cluster when a run finds more of them, and folding the
    surplus onto a matched cluster would count a disagreement as agreement."""
    reference = np.repeat(np.arange(2), 100)
    other = np.repeat(np.arange(3), [100, 50, 50])
    aligned = betula_cluster._align_labels(other, reference)
    assert len(np.unique(aligned)) == 3
    assert set(np.unique(aligned)) - set(np.unique(reference))  # the surplus got a fresh id


def test_the_bijection_matches_brute_force_and_scipy():
    from itertools import permutations

    optimize = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(3)
    for _ in range(60):
        rows, cols = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        w = rng.integers(0, 20, size=(rows, cols)).astype(np.float64)
        got = betula_cluster._max_weight_bijection(w)
        mine = sum(w[i, j] for i, j in enumerate(got) if j < cols)
        # brute force over every injection of rows into columns
        size = max(rows, cols)
        brute = max(
            sum(w[i, j] for i, j in enumerate(p[:rows]) if j < cols)
            for p in permutations(range(size))
        )
        r, c = optimize.linear_sum_assignment(-w)
        assert mine == brute == pytest.approx(w[r, c].sum())


def test_vary_names_which_nuisance_the_score_is_about():
    # Overlapping blobs, so the insertion order has something to disagree about.
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(c, 2.0, (400, 2)) for c in ([0, 0], [3, 0], [0, 3])])
    kw = dict(n_runs=4, method="ward", threshold=0.1, max_leaves=300, seed=0)
    # `ward` has no seed of its own, so holding the order fixed leaves nothing to disagree about.
    assert betula_cluster.consensus(x, 3, vary="seed", **kw).mean_confidence == 1.0
    # The insertion order is a real nuisance for the same head on the same data.
    assert betula_cluster.consensus(x, 3, vary="order", **kw).mean_confidence < 1.0


def test_consensus_rejects_an_unknown_nuisance(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="vary must be"):
        betula_cluster.consensus(x, 4, vary="everything")


def test_consensus_parallel_matches_serial(blobs):
    x, _ = blobs
    kw = dict(n_runs=4, method="kmeans", threshold=0.1, max_leaves=300, seed=0)
    serial = betula_cluster.consensus(x, 4, n_jobs=1, **kw)
    for n_jobs in (2, -1):  # positive worker count, then all-cores (max_workers=None)
        par = betula_cluster.consensus(x, 4, n_jobs=n_jobs, **kw)
        # each run is seeded independently, so threading changes nothing but wall-clock
        np.testing.assert_array_equal(serial.labels, par.labels)
        np.testing.assert_array_equal(serial.confidence, par.confidence)


@pytest.mark.parametrize(
    "method",
    [
        "gmm",
        "gmm-full",
        "mppca",
        "mfa",
        "vmf",
        "watson",
        "gmm-toeplitz",
        "gmm-toeplitz-full",
        "gmm-toeplitz-gs",
    ],
)
def test_mixture_labels_are_the_maximum_posterior(method):
    """A mixture head assigns by maximum posterior; `predict` must return that partition.

    The columns of `predict_proba` are the same components `predict` chooses between, so the two
    agree by construction. Reading the label off the leaf a point routes to instead answers a
    different question — nearest microcluster — and does not weigh a component by its own
    covariance / concentration and mixing weight.
    """
    rng = np.random.default_rng(11)
    n, d = 900, 24
    t = np.arange(d)
    x = np.vstack(
        [
            rng.normal(scale=s, size=(n // 3, d)) + np.sin(t * f)[None, :] * 2.0
            for s, f in [(0.4, 0.3), (0.9, 0.8), (0.6, 1.4)]
        ]
    )
    est = betula_cluster.Betula(n_clusters=3, method=method, max_leaves=120, seed=4)
    labels = est.fit_predict(x)
    proba = est.predict_proba(x)
    assert proba.shape[0] == x.shape[0]
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.array_equal(labels, proba.argmax(axis=1))
    # A silenced component is unreachable: every label predicted is one a microcluster claims, so
    # `cluster_centers_[label]` is always a real centre.
    assert np.unique(labels).max() < est.cluster_centers_.shape[0]


def test_mixture_predict_beats_the_tree_descent_on_overlapping_scales():
    """Two concentric Gaussians of very different width: a nearest-microcluster route cannot tell
    them apart (both share the same centre), while the posterior can."""
    rng = np.random.default_rng(5)
    d = 8
    tight = rng.normal(scale=0.35, size=(700, d))
    wide = rng.normal(scale=3.0, size=(700, d))
    x = np.vstack([tight, wide])
    truth = np.r_[np.zeros(700, int), np.ones(700, int)]
    from betula_cluster.tuning import adjusted_rand

    est = betula_cluster.Betula(n_clusters=2, method="gmm", max_leaves=200, seed=2).fit(x)
    assert adjusted_rand(truth, est.predict(x)) > 0.4


def test_projected_fit_still_reports_a_leaf_level_posterior():
    """With a projection the head clusters NMF codes, so it cannot score a raw row; `predict_proba`
    falls back to the row's microcluster responsibilities rather than raising."""
    rng = np.random.default_rng(7)
    x = np.abs(rng.normal(size=(600, 30))) + rng.integers(0, 3, 600)[:, None] * 2.0
    est = betula_cluster.Betula(
        n_clusters=3, method="gmm", projection="weighted-nmf", projection_dim=5, seed=0
    ).fit(x)
    proba = est.predict_proba(x)
    assert proba.shape == (600, est.microcluster_proba_.shape[1])
    assert np.allclose(proba.sum(axis=1), 1.0)


# ── WindowStream ──────────────────────────────────────────────────────────────────────────────────


def _drifting_stream(n=1200, era=30.0, span=60.0, seed=0):
    """Two eras with different structure, timestamps rising through `span`.

    Half-open on purpose: a point at exactly `t = span` opens one more frame, and every frame count
    below would then be off by one for a reason that has nothing to do with what is being tested."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, span, n, endpoint=False)
    side = np.where(np.arange(n) % 2 == 0, 0.0, 12.0)
    far = np.where(t >= era, 80.0, 0.0)
    x = np.c_[side + rng.normal(0, 0.3, n), far + rng.normal(0, 0.3, n)]
    return x, t


def test_window_stream_answers_each_era_without_seeing_the_other():
    """The point of the head: a window over the first era must not see the second. A decayed
    single-model streamer cannot do this at all — it has only a present."""
    x, t = _drifting_stream()
    ws = betula_cluster.WindowStream(frame_width=10.0, capacity=64, max_leaves=200)
    ws.partial_fit(x, t).close_frame()
    assert ws.n_frames_ == 6

    early = ws.cluster_window(0.0, 29.9, 2)
    assert early is not None
    assert np.all(np.abs(early[0][:, 1]) < 10.0), early[0]
    late = ws.cluster_window(30.0, 60.0, 2)
    assert np.all(np.abs(late[0][:, 1] - 80.0) < 10.0), late[0]


def test_window_stream_conserves_the_mass_of_the_frames_it_returns():
    x, t = _drifting_stream(n=600, span=30.0)
    ws = betula_cluster.WindowStream(frame_width=10.0, capacity=64, max_leaves=200)
    ws.partial_fit(x, t).close_frame()
    assert ws.window_moments(0.0, 30.0)["weight"] == pytest.approx(600.0)
    spans = ws.frame_spans()
    assert len(spans) == 3
    assert sum(w for _, _, w in spans) == pytest.approx(600.0)
    # Ascending, non-overlapping frames.
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))


def test_a_window_ending_inside_a_frame_gets_that_whole_frame():
    """The documented price of never subtracting, asserted rather than described: resolution is
    the frame width, and the error it costs is bounded by that width — where a snapshot
    subtraction's error is bounded by nothing."""
    x, t = _drifting_stream(n=600, span=30.0)
    ws = betula_cluster.WindowStream(frame_width=10.0, capacity=64, max_leaves=200)
    ws.partial_fit(x, t).close_frame()
    whole = ws.window_moments(0.0, 9.9)["weight"]
    reaching = ws.window_moments(0.0, 10.1)["weight"]
    assert whole == pytest.approx(200.0)
    assert reaching == pytest.approx(400.0), "a query 0.1 past the boundary took a whole frame"


def test_window_stream_refuses_a_window_it_cannot_answer():
    x, t = _drifting_stream(n=200, span=10.0)
    ws = betula_cluster.WindowStream(frame_width=10.0, max_leaves=200)
    ws.partial_fit(x, t).close_frame()
    assert ws.cluster_window(100.0, 200.0, 2) is None  # empty window
    assert ws.cluster_window(0.0, 10.0, 100_000) is None  # more clusters than micro-clusters


def test_window_stream_rejects_a_timestamp_per_row_mismatch():
    x, t = _drifting_stream(n=50, span=10.0)
    ws = betula_cluster.WindowStream(frame_width=5.0)
    with pytest.raises(ValueError, match="one timestamp per row"):
        ws._est = betula_cluster._core.WindowStream(**ws.get_params())
        ws._est.partial_fit(x, list(t[:10]))


def test_window_stream_is_not_fitted_before_it_is_fed():
    ws = betula_cluster.WindowStream(frame_width=1.0)
    with pytest.raises(AttributeError):
        _ = ws.n_frames_
    assert betula_cluster.WindowStream(frame_width=2.0).get_params()["frame_width"] == 2.0
    with pytest.raises(ValueError, match="Invalid parameter"):
        ws.set_params(nonsense=1)


def test_window_stream_set_params_discards_the_fitted_state_it_invalidates():
    """A reconfigured frame width cannot be applied to frames already closed under the old one, so
    `set_params` drops the estimator rather than mixing two geometries."""
    x, t = _drifting_stream(n=100, span=10.0)
    ws = betula_cluster.WindowStream(frame_width=5.0, max_leaves=200)
    ws.partial_fit(x, t).close_frame()
    assert ws.set_params(frame_width=2.5) is ws
    assert ws.get_params()["frame_width"] == 2.5
    with pytest.raises(AttributeError):
        _ = ws.n_frames_


def test_window_stream_repr_names_the_two_parameters_that_size_the_window():
    ws = betula_cluster.WindowStream(frame_width=3.0, capacity=32)
    assert repr(ws) == "WindowStream(frame_width=3.0, capacity=32)"


# ── export_coreset ────────────────────────────────────────────────────────────────────────────────


def _summary_cost(est, centers):
    """`sum_i (S_i + n_i d^2(mu_i, C))` over every leaf — what a coreset has to reproduce.

    `S_i = w_i r_i^2` exactly, since `microcluster_radii_` is the leaf RMS radius.
    """
    mu = np.asarray(est.microcluster_centers_, dtype=np.float64)
    w = np.asarray(est.microcluster_weights_, dtype=np.float64)
    r = np.asarray(est.microcluster_radii_, dtype=np.float64)
    d2 = (mu * mu).sum(1)[:, None] - 2.0 * mu @ centers.T + (centers * centers).sum(1)[None, :]
    return float((w * r * r).sum() + (w * np.maximum(d2, 0.0).min(1)).sum())


def test_export_coreset_scores_every_candidate_solution_within_epsilon(blobs):
    """The acceptance criterion itself: a coreset that only reproduces the solution its
    sensitivities were derived from is not a coreset, so the check sweeps candidates it has never
    seen — and it has to *converge*, so the same sweep is run at two sample sizes.

    The bound is the measured one: 0.096-0.154 over seeds 0-4 at `size=400`, and it shrinks like
    1/sqrt(m) with the sample (0.163 at 200, 0.116 at 400, 0.083 at 600, exactly 0 at 800 where
    every leaf is kept). It was under 0.10 while compaction merged by distance: that summary put
    most of its mass in a few heavy leaves, which sensitivity sampling keeps outright, so there was
    little left to be wrong about. A summary whose mass is spread over 769 leaves at Gini 0.39 is a
    harder thing to subsample, and the guarantee is a function of the sample size, not the skew."""
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, method="kmeans", max_leaves=800, seed=0).fit(x)

    def worst_error(size):
        cs = est.export_coreset(size=size, k=4)
        rng = np.random.default_rng(3)
        lo, hi = x.min(0), x.max(0)
        worst = 0.0
        for _ in range(40):
            centers = rng.uniform(lo, hi, size=(4, x.shape[1]))
            want = _summary_cost(est, centers)
            worst = max(worst, abs(cs.cost(centers) - want) / want)
        return worst

    worst = worst_error(400)
    assert worst < 0.20, f"worst relative error {worst}"
    assert worst_error(600) < worst, "a larger sample did not tighten the guarantee"


def test_export_coreset_at_the_leaf_count_is_the_summary_exactly(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, max_leaves=200, seed=0).fit(x)
    cs = est.export_coreset(size=10_000, k=4)
    assert cs.centers.shape[0] == cs.n_leaves == est.n_leaves_
    centers = np.asarray(est.cluster_centers_, dtype=np.float64)
    assert cs.cost(centers) == pytest.approx(_summary_cost(est, centers), rel=1e-9)


def test_export_coreset_total_sensitivity_is_the_ten_plus_four_k_of_the_derivation(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, max_leaves=400, seed=0).fit(x)
    for k in (2, 5, 9):
        assert est.export_coreset(size=100, k=k).total_sensitivity == pytest.approx(10.0 + 4.0 * k)


def test_export_coreset_needs_only_a_tree_not_a_finalized_head(blobs):
    """The guarantee is over candidate solutions, so it cannot depend on which head was fitted —
    and the API must not pretend otherwise by demanding one."""
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, max_leaves=200)
    est.partial_fit(x)
    cs = est.export_coreset(size=50, k=4)
    assert cs.centers.shape[0] > 0 and cs.offset > 0.0


def test_export_coreset_without_a_size_is_the_unsampled_summary_it_always_was(blobs):
    """The zero-argument call is the pre-existing streaming summary and must stay free of the
    weighted k-means the sampled path needs — so the guarantee numbers it cannot compute are
    absent rather than faked."""
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, max_leaves=200, seed=0).fit(x)
    cs = est.export_coreset()
    assert np.array_equal(cs.weights, est.microcluster_weights_)
    assert cs.n_points == pytest.approx(len(x))
    assert cs.offset > 0.0
    assert cs.reference_cost is None and cs.total_sensitivity is None
    with pytest.raises(ValueError, match="needs a sampled coreset"):
        cs.summary_epsilon(1.0)


def test_summary_epsilon_grows_with_the_factor_it_is_asked_to_defend(blobs):
    """`rho` scales with `alpha`, and the bound is `2*sqrt(rho) + 2*rho` — monotone, and strictly
    positive whenever the leaves carry any within-leaf scatter at all."""
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, max_leaves=200, seed=0).fit(x)
    cs = est.export_coreset(size=100, k=4)
    eps = [cs.summary_epsilon(a) for a in (0.5, 1.0, 2.0)]
    assert 0.0 < eps[0] < eps[1] < eps[2]
    rho = cs.offset / cs.reference_cost
    assert eps[1] == pytest.approx(2.0 * rho**0.5 + 2.0 * rho)


def test_summary_epsilon_of_a_lossless_summary_is_zero():
    """One leaf per distinct point leaves nothing to bound: the reference cost is zero, and a
    relative error against zero is zero rather than a division."""
    x = np.zeros((100, 3))
    est = betula_cluster.Betula(n_clusters=1, threshold=0.0, max_leaves=100, seed=0).fit(x)
    cs = est.export_coreset(size=10, k=1)
    assert cs.reference_cost == pytest.approx(0.0)
    assert cs.summary_epsilon(1.0) == 0.0


def test_export_coreset_defaults_k_to_the_configured_cluster_count(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, max_leaves=200, seed=0).fit(x)
    assert est.export_coreset(size=100).total_sensitivity == pytest.approx(
        est.export_coreset(size=100, k=4).total_sensitivity
    )


@pytest.mark.parametrize(("size", "k"), [(0, 4), (-1, 4), (10, 0)])
def test_export_coreset_rejects_a_degenerate_request(blobs, size, k):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, max_leaves=200, seed=0).fit(x)
    with pytest.raises(ValueError):
        est.export_coreset(size=size, k=k)


# ── the four non-Ward linkages ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["average", "weighted", "centroid", "median"])
def test_every_linkage_recovers_well_separated_blobs(blobs, method):
    x, y = blobs
    est = betula_cluster.Betula(n_clusters=4, method=method, max_leaves=300, seed=0)
    assert ari(y, est.fit_predict(x)) > 0.95


@pytest.mark.parametrize("method", ["average", "weighted", "centroid", "median"])
def test_every_linkage_picks_its_own_k_when_asked(blobs, method):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=0, method=method, max_leaves=300, seed=0)
    labels = est.fit_predict(x)
    assert len(np.unique(labels)) == 4


@pytest.mark.parametrize("method", ["centroid", "median"])
def test_the_centroid_linkages_agree_with_scipy_point_for_point(method):
    """SciPy's `centroid` and `median` work in the squared Euclidean metric, exactly as this driver
    does, so on a one-leaf-per-point tree the two partitions must be identical -- not merely
    similar. `average` and `weighted` are excluded: SciPy applies them to *unsquared* distances,
    and the mean of squares is not the square of the mean, so a disagreement there would be a
    convention difference rather than a defect."""
    sch = pytest.importorskip("scipy.cluster.hierarchy")
    rng = np.random.default_rng(7)
    x = np.vstack([rng.normal(c, 0.7, (40, 2)) for c in ([0, 0], [6, 1], [2, 6])])
    est = betula_cluster.Betula(
        n_clusters=3, method=method, feature="spherical", threshold=0.0, max_leaves=1000, seed=0
    )
    got = est.fit_predict(x)
    want = sch.fcluster(sch.linkage(x, method=method), 3, criterion="maxclust")
    assert ari(want, got) == pytest.approx(1.0)


def test_an_unknown_linkage_name_lists_the_ones_that_exist():
    with pytest.raises(ValueError, match="'average', 'weighted', 'centroid', 'median'"):
        betula_cluster.Betula(n_clusters=3, method="upgma").fit(np.zeros((10, 2)))


def test_predict_proba_raises_without_a_posterior():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 5))
    est = betula_cluster.Betula(n_clusters=3, method="ward", seed=0).fit(x)
    with pytest.raises(ValueError, match="predict_proba is only available"):
        est._est.predict_proba(x)


# ── the leaf-budget warning ───────────────────────────────────────────────────────────────────────


def _starved(n=400, d=4, k=60, seed=0):
    """Data plus a leaf cap that forces fewer than two leaves per requested cluster."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), k


def test_leaf_budget_warning_fires_when_the_summary_cannot_carry_k():
    """Under `max_leaves < 2k` the head is asked to split a summary too coarse to hold `k`
    clusters. The message must carry both realised numbers, since the realised leaf count is what
    the head sees and it can sit below the cap."""
    x, k = _starved()
    with pytest.warns(UserWarning, match=r"leaves per cluster") as rec:
        betula_cluster.fit_predict(x, k, method="kmeans", max_leaves=40)
    text = str(rec[0].message)
    assert f"n_clusters={k}" in text
    assert "max_leaves" in text


def test_leaf_budget_warning_switches_on_exactly_at_two_leaves_per_cluster():
    """Two per cluster is the floor, not a strict inequality: the sweep in
    `local/scratch/leaves_per_k_sweep.py` puts well-separated data at its plateau there.

    The boundary is read off the *realised* leaf count rather than assumed from `max_leaves` -- the
    tree settles below its cap (91 leaves under a 100 cap here), so hard-coding the cap would test
    the interior and never the edge. Both sides are asserted, which is what makes it a boundary
    test and not two independent ones."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 4)) * 30.0  # spread out, so the tree fills most of its cap
    probe = betula_cluster.Betula(n_clusters=2, method="kmeans", max_leaves=100, threshold=0.0)
    leaves = probe.fit(x).n_leaves_
    assert leaves >= 4  # the fixture is only a boundary if there is room either side

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        betula_cluster.Betula(
            n_clusters=leaves // 2, method="kmeans", max_leaves=100, threshold=0.0
        ).fit(x)
    with pytest.warns(UserWarning, match=r"leaves per cluster"):
        betula_cluster.Betula(
            n_clusters=leaves // 2 + 1, method="kmeans", max_leaves=100, threshold=0.0
        ).fit(x)


@pytest.mark.parametrize("method", ["hdbscan", "scale-space", "leiden"])
def test_leaf_budget_warning_is_silent_for_heads_that_pick_their_own_k(method):
    """`n_clusters` is ignored by these heads, so a budget stated relative to it says nothing."""
    x, k = _starved()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        betula_cluster.fit_predict(x, k, method=method, max_leaves=40)


def test_leaf_budget_warning_is_silent_for_auto_k():
    """`n_clusters=0` selects the count by BIC from the leaves it actually has. The check has no
    arm for it -- `leaves >= 2 * 0` is vacuously true -- so this pins the behaviour rather than a
    branch, and would catch a future `k.max(1)` that quietly made auto-k warn."""
    x, _ = _starved()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        betula_cluster.fit_predict(x, 0, method="gmm", max_leaves=40)


def test_leaf_budget_warning_also_fires_on_the_estimator():
    """`fit_predict` is re-exported from the extension while the estimator is wrapped, so the two
    paths reach the check differently; both must warn."""
    x, k = _starved()
    with pytest.warns(UserWarning, match=r"leaves per cluster"):
        betula_cluster.Betula(n_clusters=k, method="kmeans", max_leaves=40).fit_predict(x)


def test_leaf_budget_warning_is_silent_for_a_single_cluster():
    """`n_clusters=1` separates nothing, so a one-leaf summary answers it exactly and the floor does
    not apply. Without this arm the check would tell a caller that one leaf cannot hold one
    cluster."""
    rng = np.random.default_rng(0)
    x = rng.normal(scale=1e-9, size=(200, 3))  # collapses to a single leaf
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        betula_cluster.fit_predict(x, 1, method="kmeans")


# ── the BIRCH absorption grid ─────────────────────────────────────────────────────────────────────


def _leaf_count(absorb, x, threshold):
    est = betula_cluster.Betula(
        n_clusters=2,
        feature="diagonal",
        method="kmeans",
        absorb=absorb,
        chi2_scale=1.0,
        threshold=threshold,
        max_leaves=4000,
        seed=0,
    )
    est.fit(x)
    return est.n_leaves_


@pytest.mark.parametrize(
    "absorb", ["euclidean", "manhattan", "average", "diameter", "ward", "radius"]
)
def test_every_geometric_absorber_actually_absorbs(absorb):
    """A criterion that is wired up but never fires would still pass a quality test -- the tree
    would just fall back to one leaf per point. Each has to compress at a reachable threshold."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 4))
    assert _leaf_count(absorb, x, 0.0) > _leaf_count(absorb, x, 4.0)


def test_diameter_absorbs_at_least_as_eagerly_as_ward():
    """D3 is D4 plus both scatters over one fewer than the merged mass, so at the same threshold it
    can only ever be the larger of the two -- and a larger criterion value means a stricter gate,
    hence no fewer leaves. This pins the ordering the closed form implies rather than a number."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2000, 4))
    ward, diameter = _leaf_count("ward", x, 2.0), _leaf_count("diameter", x, 2.0)
    assert diameter >= ward
    assert ward < len(x)  # the fixture is in the compressing regime, not one-leaf-per-point


def test_unknown_absorber_names_the_whole_set():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3))
    with pytest.raises(ValueError, match=r"diameter"):
        betula_cluster.fit_predict(x, 2, absorb="d3")
    with pytest.raises(ValueError, match=r"diameter"):
        betula_cluster.Betula(n_clusters=2, absorb="d3").fit(x)


# ── BIRCH Phase 4 (refine=) ───────────────────────────────────────────────────────────────────────


def _kmeans_cost(x, labels):
    """Sum of squared distances to each point's own cluster mean -- the k-means objective of an
    arbitrary partition, computed here independently of anything the engine reports."""
    total = 0.0
    for c in np.unique(labels):
        block = x[labels == c]
        total += float(((block - block.mean(0)) ** 2).sum())
    return total


def _blobs(n=5000, d=10, k=6, scale=1.5, seed=0):
    """Deliberately *overlapping* blobs. Well-separated ones make the leaf summary lossless -- the
    tree recovers the exact partition and Phase 4 starts at its fixed point, so a refinement
    fixture built on them measures nothing. This is the regime where the summary costs something."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=scale, size=(k, d))
    return rng.normal(size=(n, d)) + centers[rng.integers(k, size=n)]


def test_refine_lowers_the_kmeans_objective_of_the_partition():
    """Phase 3 optimizes over the leaf summary; Phase 4 optimizes over the raw points. A coarse
    summary (30 leaves for 5000 overlapping points) leaves room, and Lloyd is monotone."""
    x = _blobs()
    kw = dict(feature="spherical", method="kmeans", max_leaves=30, seed=0)
    coarse = betula_cluster.fit_predict(x, 6, refine=0, **kw)
    refined = betula_cluster.fit_predict(x, 6, refine=20, **kw)
    assert _kmeans_cost(x, refined) < _kmeans_cost(x, coarse)


def test_refine_is_ignored_by_a_head_with_no_centre_model():
    """A mixture assigns by maximum posterior, not by nearest centre; sweeping centres would
    substitute a partition the head never fits. The labels must be byte-identical."""
    x = _blobs(seed=1)
    kw = dict(feature="diagonal", method="gmm", max_leaves=30, seed=0)
    plain = betula_cluster.fit_predict(x, 6, refine=0, **kw)
    swept = betula_cluster.fit_predict(x, 6, refine=20, **kw)
    assert np.array_equal(plain, swept)


def test_the_estimator_refines_the_rule_predict_scores_against():
    """`fit` is the in-memory entry point, so it has the rows Phase 4 needs. The refined estimator
    must both relabel its training rows and carry the change into `predict` on fresh rows."""
    x = _blobs(seed=2)
    kw = dict(n_clusters=6, feature="spherical", method="kmeans", max_leaves=30, seed=0)
    plain = betula_cluster.Betula(refine=0, **kw).fit(x)
    refined = betula_cluster.Betula(refine=20, **kw).fit(x)
    assert not np.array_equal(plain.predict(x), refined.predict(x))
    assert _kmeans_cost(x, refined.predict(x)) < _kmeans_cost(x, plain.predict(x))


def test_partial_fit_cannot_refine_and_says_so_by_leaving_the_centres_alone():
    """Streaming keeps a tree, not the data, so there is no X left to sweep. `refine` must be inert
    on that path rather than silently refining the last chunk only."""
    x = _blobs(seed=3)
    est = betula_cluster.Betula(
        n_clusters=6, feature="spherical", method="kmeans", max_leaves=30, seed=0, refine=20
    )
    for chunk in np.array_split(x, 3):
        est.partial_fit(chunk)
    est.partial_fit()
    streamed = est.predict(x)
    plain = betula_cluster.Betula(
        n_clusters=6, feature="spherical", method="kmeans", max_leaves=30, seed=0, refine=0
    ).fit(x)
    assert np.array_equal(streamed, plain.predict(x))


def test_refine_survives_the_sklearn_parameter_protocol():
    est = betula_cluster.Betula(refine=7)
    assert est.get_params()["refine"] == 7
    assert est.set_params(refine=3).get_params()["refine"] == 3


# ── leaf_refit: Lloyd at the micro-cluster level ─────────────────────────────────────────────────


def test_leaf_refit_moves_every_leaf_towards_the_centroid_of_the_rows_it_wins():
    """The property the pass exists for. A leaf CF is otherwise an absorption *history* — the rows
    it swallowed on the way past, in arrival order — and at real compression that history is not the
    cell the finished tree routes. The pass replaces it with the routed partition, which is one
    Lloyd step over the micro-clusters, so the worst leaf's distance from the centroid of the rows
    nearest to it has to fall, and the leaf set's mean squared error as a codebook must not rise.

    Both are checked from outside the engine, against the exact nearest-centre assignment rather
    than the tree's own descent. Over seeds 0-5 of this fixture at 20 leaves the gap ratio sits in
    0.325-0.790 and the quantisation ratio in 0.988-0.994; the bounds below are those with headroom.

    *Most of what this pass used to buy is now bought by the rebuild.* The quantisation ratio was
    0.851-0.868 while compaction merged the closest sibling pair; ranking those merges by what they
    cost leaves the leaf CF already close to the cell the tree routes, and one more Lloyd step over
    it moves almost nothing. What the pass recomputes is the *descent* partition, so the exact
    nearest-centre error measured here is not guaranteed to fall at all — at 40 leaves and above it
    still rises in 2 of the 18 cells of seeds 0-5 x 40/80/160 leaves, reading 0.968-1.017, which is
    why this fixture is coarse. Re-routing the pass after a rebalance barely moved that band: what
    it fixed is the *descent* partition and this assertion is about the exact one."""
    x = _blobs(n=4000, d=8, k=6, seed=3)
    kw = dict(feature="spherical", method="kmeans", n_clusters=6, max_leaves=20, seed=0)
    plain = betula_cluster.Betula(leaf_refit=0, **kw).fit(x)
    refit = betula_cluster.Betula(leaf_refit=2, **kw).fit(x)

    def codebook(est):
        centres = np.asarray(est.microcluster_centers_)
        d2 = ((x[:, None, :] - centres[None]) ** 2).sum(-1)
        owner = d2.argmin(1)
        gaps = [
            float(np.linalg.norm(x[owner == c].mean(0) - centres[c]))
            for c in range(len(centres))
            if (owner == c).any()
        ]
        return float(d2.min(1).mean()), max(gaps)

    quant_plain, gap_plain = codebook(plain)
    quant_refit, gap_refit = codebook(refit)
    assert quant_refit <= quant_plain
    assert gap_refit < 0.85 * gap_plain


def test_leaf_refit_reroutes_even_at_a_leaf_budget_above_n():
    """A leaf budget above `n` gives one row per leaf, and it is tempting to call the pass a no-op
    there — the absorption history *is* the singleton partition. It is not, and the reason is worth
    pinning: the partition the pass computes is the one the tree's own greedy descent produces, and
    descent is not the inverse of absorption. The node CFs a row descended past while the tree was
    still growing are not the ones it descends past at the end, so a row can route to a neighbour's
    leaf instead of its own. The entry it abandoned wins nothing and is dropped.

    So the observable is a *smaller* leaf set carrying merged weight — measured here at 600 -> 354,
    and 365 / 340 on two neighbouring fixtures. Total weight is conserved exactly, which is the
    invariant that would actually be broken by a bug in the drop-and-reinsert path."""
    x = _blobs(n=600, d=6, k=4, seed=5)
    kw = dict(feature="spherical", method="kmeans", n_clusters=4, max_leaves=4000, seed=0)
    plain = betula_cluster.Betula(leaf_refit=0, **kw).fit(x)
    refit = betula_cluster.Betula(leaf_refit=2, **kw).fit(x)

    assert plain.n_leaves_ == len(x)
    assert refit.n_leaves_ < plain.n_leaves_
    weights = np.asarray(refit.microcluster_weights_)
    assert weights.sum() == pytest.approx(float(len(x)))
    assert weights.max() > 1.0


def test_leaf_refit_needs_the_rows_so_a_partial_fit_stream_ignores_it():
    """`partial_fit` keeps a tree, not the data, so there is nothing to re-route. The documented
    behaviour is that the stream finalizes normally rather than raising."""
    x = _blobs(n=1200, d=6, k=4, seed=6)
    est = betula_cluster.Betula(n_clusters=4, max_leaves=40, seed=0, leaf_refit=3)
    est.partial_fit(x[:600])
    est.partial_fit(x[600:])
    est.partial_fit()
    assert est.n_clusters_ == 4


def test_leaf_refit_survives_the_sklearn_parameter_protocol():
    est = betula_cluster.Betula(leaf_refit=4)
    assert est.get_params()["leaf_refit"] == 4
    assert est.set_params(leaf_refit=1).get_params()["leaf_refit"] == 1


# ── route_beam: the descent width ────────────────────────────────────────────────────────────────


def test_route_beam_one_is_the_shipped_descent_and_wider_moves_rows():
    """The tree descent takes one child per level and never backtracks, so the entry it returns is
    the nearest in the leaf it reached rather than the nearest in the tree. Measured against an
    exact scan at `max_leaves=4000`, that is 24.6 % of rows on 2-D blobs and 44.4 % on covtype.

    `route_beam` keeps the `b` nearest nodes at each level instead of one. The default of 1 must be
    byte-identical to the behaviour before the parameter existed, and a wider beam must actually
    move rows — otherwise the knob is decorative."""
    x = _blobs(n=1500, d=6, k=4, seed=3)
    kw = dict(feature="diagonal", method="ward", n_clusters=4, max_leaves=4000, seed=0)
    plain = betula_cluster.Betula(**kw).fit(x)
    one = betula_cluster.Betula(route_beam=1, **kw).fit(x)
    wide = betula_cluster.Betula(route_beam=8, **kw).fit(x)

    assert np.array_equal(plain.assign_microclusters(x), one.assign_microclusters(x))
    assert not np.array_equal(plain.assign_microclusters(x), wide.assign_microclusters(x))


def test_route_beam_wide_enough_reaches_the_exact_nearest_microcluster():
    """The width is a dial between the greedy descent and an exact scan, so at a width past the
    tree's own fan-out it must *be* the exact scan. This is the property that says the beam prunes
    by distance and not by luck."""
    x = _blobs(n=1200, d=5, k=3, seed=11)
    est = betula_cluster.Betula(
        feature="diagonal", method="ward", n_clusters=3, max_leaves=4000, seed=0, route_beam=4096
    ).fit(x)
    centers = np.asarray(est.microcluster_centers_)
    exact = np.argmin(((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1), axis=1)
    got = np.asarray(est.assign_microclusters(x))

    d_got = ((x - centers[got]) ** 2).sum(-1)
    d_exact = ((x - centers[exact]) ** 2).sum(-1)
    assert np.allclose(d_got, d_exact)


def test_route_beam_reaches_leaf_refit_and_nothing_else_in_the_build():
    """`route_beam` is a routing width, not a build parameter — with one exception, and since 1.1
    the exception is deliberate. `leaf_refit` *is* a route: it reassigns every row and rebuilds the
    leaf statistics from what each entry won. Running it greedily under a wide `route_beam` fits the
    leaves to a partition none of the estimator's own queries reproduce.

    Both halves are asserted, because either alone is satisfied by a bug. With `leaf_refit=0` the
    leaves must be identical across widths, or the width has leaked into the build. With
    `leaf_refit=1` they must not be, or the pass is ignoring it. `kmeans` labels from its own `k`
    centres and never consults the tree, so a head that is otherwise width-blind is the sharpest
    place to read the difference."""
    x = _blobs(n=1500, d=6, k=4, seed=3)
    kw = dict(feature="diagonal", method="kmeans", n_clusters=4, max_leaves=200, seed=0)

    def leaves(beam, refit):
        est = betula_cluster.Betula(route_beam=beam, leaf_refit=refit, **kw).fit(x)
        return np.asarray(est.microcluster_centers_)

    narrow, wide = leaves(1, 0), leaves(8, 0)
    assert narrow.shape == wide.shape
    assert np.array_equal(narrow, wide)

    narrow, wide = leaves(1, 1), leaves(8, 1)
    assert narrow.shape != wide.shape or not np.array_equal(narrow, wide)


def test_route_beam_survives_the_sklearn_parameter_protocol():
    est = betula_cluster.Betula(route_beam=4)
    assert est.get_params()["route_beam"] == 4
    assert est.set_params(route_beam=1).get_params()["route_beam"] == 1


def test_route_beam_survives_save_load(tmp_path):
    """`load` rebuilds the wrapper with `cls(**core.get_params())`, so a width the engine persisted
    but the engine's `get_params` omits comes back as a model that routes at 8 while reporting 1 —
    `clone()` would then return an estimator that labels differently from the one it copied."""
    x = _blobs(n=1500, d=6, k=4, seed=3)
    est = betula_cluster.Betula(
        n_clusters=4, feature="diagonal", method="ward", max_leaves=4000, seed=0, route_beam=8
    )
    est.fit(x)
    before = np.asarray(est.predict(x))
    path = str(tmp_path / "model.bin")
    est.save(path)
    loaded = betula_cluster.Betula.load(path)

    assert loaded.get_params()["route_beam"] == 8
    assert np.array_equal(before, np.asarray(loaded.predict(x)))


# ── canonical_order: the summary as a function of the multiset ───────────────────────────────────


def _shuffled(x, seed):
    perm = np.random.default_rng(seed).permutation(len(x))
    return x[perm], perm


def test_canonical_order_makes_the_labels_identical_under_any_row_permutation():
    """The defect this closes is structural to every BIRCH-family tree: the prototype set is a
    greedy threshold-net built in arrival order, so which regions get a prototype depends on who
    arrived first. Sorting the rows by a key derived from the data makes the build a function of the
    multiset, and the guarantee is exact — the label arrays are equal element for element, not
    merely similar. The arrival-order arm is in the same test because a permutation that the engine
    ignores would satisfy the assertion for the wrong reason."""
    x = _blobs(n=3000, d=10, k=6, seed=4)
    kw = dict(feature="spherical", method="kmeans", max_leaves=80, seed=0)

    def labels(canonical):
        out = []
        for seed in (1, 2, 3):
            xs, perm = _shuffled(x, seed)
            lab = betula_cluster.fit_predict(xs, 6, canonical_order=canonical, **kw)
            back = np.empty(len(x), dtype=lab.dtype)
            back[perm] = lab
            out.append(back)
        return out

    canonical = labels(True)
    assert all(np.array_equal(canonical[0], lb) for lb in canonical[1:])
    arrival = labels(False)
    assert not all(np.array_equal(arrival[0], lb) for lb in arrival[1:])


def test_auto_threshold_does_not_break_the_canonical_order_guarantee():
    """`canonical_order=True` promises a summary that is a function of the row multiset, and
    `threshold="auto"` used to break that promise before the tree was built: the pilot subsample was
    drawn by row *position*, so a permutation handed the estimator a different sample and it
    converged to a different threshold. Measured on this fixture before the fix, one permutation
    moved the threshold from 17.184 to 17.256 and the tree from 284 leaves to 279. The engine now
    picks the pilot rows off the canonical order, which is a function of the content."""
    x = _blobs(n=8000, d=12, k=4, seed=11)
    xs, perm = _shuffled(x, 5)
    fits = [
        betula_cluster.Betula(
            n_clusters=4,
            max_leaves=300,
            threshold="auto",
            canonical_order=True,
            method="ward",
            seed=0,
        ).fit(d)
        for d in (x, xs)
    ]
    assert fits[0].threshold_ == fits[1].threshold_
    assert fits[0].n_leaves_ == fits[1].n_leaves_
    back = fits[1].predict(xs)[np.argsort(perm)]
    assert np.array_equal(fits[0].predict(x), back)


def test_auto_threshold_without_canonical_order_still_takes_the_uniform_sample():
    """The uniform draw is kept for the arrival-order path, where the tree is order-dependent by
    construction and a canonical pass would be work with nothing to buy. This pins that the branch
    is reachable and that the estimate is still a usable threshold."""
    x = _blobs(n=8000, d=12, k=4, seed=12)
    est = betula_cluster.Betula(
        n_clusters=4, max_leaves=300, threshold="auto", canonical_order=False, seed=0
    ).fit(x)
    assert est.threshold_ > 0.0


def test_the_pilot_rows_name_the_same_rows_under_any_permutation():
    """The engine helper on its own: the returned indices differ under a permutation — they are
    positions — but the rows they select are the same rows in the same order."""
    x = _blobs(n=2000, d=6, k=3, seed=13)
    xs, _ = _shuffled(x, 7)
    a = betula_cluster._canonical_pilot_rows(x, 200)
    b = betula_cluster._canonical_pilot_rows(xs, 200)
    assert len(a) == len(b) == 200
    assert np.array_equal(x[a], xs[b])
    # a cap at or above the row count returns every row, once
    every = betula_cluster._canonical_pilot_rows(x, len(x) + 50)
    assert sorted(every.tolist()) == list(range(len(x)))
    with pytest.raises(ValueError, match="cap must be at least 1"):
        betula_cluster._canonical_pilot_rows(x, 0)


def test_canonical_order_holds_across_the_sharded_parallel_build():
    """A shard-and-merge build splits the insertion sequence, and the naive wiring splits *rows* —
    which keeps the order dependence while looking like it removed it. Sharding ranks of the
    canonical order is what makes this pass.

    `n` is above one shard's worth on purpose. Below it the derived count is 1 and this test would
    quietly stop exercising the merge at all, so the arrival-order arm is the witness that it does:
    two shard counts disagree at this shape, which is what makes the canonical arm's exactness mean
    something other than the exactness of a build that never sharded."""
    x = _blobs(n=50_000, d=6, k=6, seed=5)
    kw = dict(feature="spherical", method="kmeans", max_leaves=80, seed=0)
    assert not np.array_equal(
        betula_cluster.fit_predict(x, 6, n_shards=1, **kw),
        betula_cluster.fit_predict(x, 6, n_shards=2, **kw),
    )

    first = None
    for seed in (1, 2, 3):
        xs, perm = _shuffled(x, seed)
        lab = betula_cluster.fit_predict(xs, 6, canonical_order=True, **kw)
        back = np.empty(len(x), dtype=lab.dtype)
        back[perm] = lab
        first = back if first is None else first
        assert np.array_equal(first, back)


def test_a_caller_set_shard_count_is_refused_under_canonical_order():
    """Shards are the partition: two counts hold different point sets, so no merge order repairs
    the difference — measured at real compression, 1 shard and 8 agreed at pairwise ARI 0.46 on
    average, as far apart as two row orders. `canonical_order` therefore derives the count from `n`,
    and the pair has to raise rather than silently drop the argument, which is the shape that let
    the old `n_jobs` be read as a worker count for two releases."""
    x = _blobs(n=200, d=4, k=3, seed=9)
    with pytest.raises(ValueError, match="n_shards"):
        betula_cluster.fit_predict(x, 3, n_shards=4, canonical_order=True)
    with pytest.raises(ValueError, match="at least 1"):
        betula_cluster.fit_predict(x, 3, n_shards=0)


def test_canonical_order_is_honoured_by_fit_and_ignored_by_a_partial_fit_stream():
    """`partial_fit` never holds the whole dataset, so the guarantee cannot be given: ordering a
    chunk would be canonical for the wrong set and leave the answer dependent on where the chunks
    were cut. The documented behaviour is that the stream finalizes normally rather than raising,
    and the asymmetry mirrors `leaf_refit`."""
    x = _blobs(n=2000, d=8, k=5, seed=6)
    kw = dict(n_clusters=5, max_leaves=60, seed=0, canonical_order=True)

    whole = betula_cluster.Betula(**kw).fit_predict(x)
    reversed_ = betula_cluster.Betula(**kw).fit_predict(x[::-1])
    assert np.array_equal(whole, reversed_[::-1])

    est = betula_cluster.Betula(**kw)
    est.partial_fit(x[:1000])
    est.partial_fit(x[1000:])
    est.partial_fit()
    assert est.n_clusters_ == 5


def test_canonical_order_holds_on_csr_input_and_agrees_with_the_dense_matrix():
    """The CSR path takes its own ingest route, so honouring the flag there is a separate wiring and
    not a consequence of the dense one. The key is computed over the sparse rows without densifying,
    which is only correct if a missing column reads as an explicit zero — the dense comparison is
    what tests that, since any other convention would put the two matrices in different orders."""
    sp = pytest.importorskip("scipy.sparse")
    x = _blobs(n=2000, d=12, k=5, seed=7)
    x[np.abs(x) < 0.5] = 0.0
    csr = sp.csr_matrix(x)
    kw = dict(n_clusters=5, max_leaves=60, seed=0, canonical_order=True)

    first = None
    for seed in (1, 2, 3):
        perm = np.random.default_rng(seed).permutation(len(x))
        lab = betula_cluster.Betula(**kw).fit_predict(csr[perm])
        back = np.empty(len(x), dtype=lab.dtype)
        back[perm] = lab
        first = back if first is None else first
        assert np.array_equal(first, back)

    assert np.array_equal(first, betula_cluster.Betula(**kw).fit_predict(x))


def test_canonical_order_reads_csr_indices_out_of_canonical_form_as_scipy_does():
    """Sorted, unique column indices are scipy's canonical form but not an invariant of the format,
    and the merge walk that compares two sparse rows needs them. The binding brings a matrix into
    canonical form on a copy before any path reads it, so an unsorted matrix orders the rows by the
    key of its own data, and the caller's matrix is left as it was."""
    sp = pytest.importorskip("scipy.sparse")
    x = _blobs(n=200, d=8, k=3, seed=8)
    x[np.abs(x) < 0.5] = 0.0
    canonical = sp.csr_matrix(x)
    csr = sp.csr_matrix(x)
    row = slice(csr.indptr[0], csr.indptr[1])
    csr.indices[row], csr.data[row] = csr.indices[row][::-1].copy(), csr.data[row][::-1].copy()
    csr.has_sorted_indices = False
    assert (csr != canonical).nnz == 0
    given = csr.indices.copy()

    def fit(m):
        est = betula_cluster.Betula(n_clusters=3, max_leaves=40, canonical_order=True).fit(m)
        return est.microcluster_centers_, est.predict(x)

    got, want = fit(csr), fit(canonical)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_array_equal(csr.indices, given)


def test_canonical_order_survives_the_sklearn_parameter_protocol():
    est = betula_cluster.Betula(canonical_order=True)
    assert est.get_params()["canonical_order"] is True
    assert est.set_params(canonical_order=False).get_params()["canonical_order"] is False


# ── projection="svd": CF-weighted PCA of the leaf summary ─────────────────────────────────────────


def _topic_rows(n=1200, d=400, k=6, seed=0):
    """Nonnegative sparse rows with a planted topic structure — the shape the text path sees, small
    enough for a test. Each row draws its non-zeros from one topic's own vocabulary slice."""
    rng = np.random.default_rng(seed)
    y = rng.integers(k, size=n)
    x = np.zeros((n, d))
    width = d // k
    for i, t in enumerate(y):
        lo = t * width
        cols = rng.integers(lo, lo + width, size=12)
        x[i, cols] += rng.random(12)
        x[i, rng.integers(d, size=3)] += 0.2 * rng.random(3)  # cross-topic noise
    return x, y


def test_svd_projection_beats_no_projection_on_planted_topics():
    """The reason the projection exists: in high-d sparse space the raw geometry is uninformative,
    and clustering CF-weighted principal codes recovers the planted structure instead."""
    ari = pytest.importorskip("sklearn.metrics").adjusted_rand_score
    x, y = _topic_rows(seed=2)
    # A coarse budget on purpose: at 100+ leaves for 1200 rows this fixture is separable either way,
    # and a test that both arms pass measures nothing.
    kw = dict(feature="spherical", method="spherical-kmeans", max_leaves=20, seed=0)
    plain = betula_cluster.fit_predict(x, 6, **kw)
    coded = betula_cluster.fit_predict(x, 6, projection="svd", projection_dim=20, **kw)
    assert ari(y, coded) > ari(y, plain)


def test_the_svd_path_labels_a_row_by_its_own_code_not_by_its_leaf():
    """The mechanism that separates `svd` from `weighted-nmf`: a PCA is a linear map, so a raw row
    is encoded and scored by the head directly. An NMF code is a per-row nonnegative least squares,
    so that path can only answer with the row's leaf's label, making the labelling constant on every
    leaf. Finding one leaf that holds two different cluster labels proves the row route ran."""
    x, _ = _topic_rows(seed=1)
    est = betula_cluster.Betula(
        n_clusters=6,
        feature="spherical",
        method="spherical-kmeans",
        max_leaves=20,
        seed=0,
        projection="svd",
        projection_dim=20,
    )
    labels = est.fit_predict(x)
    leaves = np.asarray(est.assign_microclusters(x))
    split = sum(len(np.unique(labels[leaves == leaf])) > 1 for leaf in np.unique(leaves))
    assert split > 0, "every leaf was label-constant, so rows were routed rather than encoded"


def test_the_nmf_path_stays_on_the_microcluster_route():
    """The other half of the same claim, and the reason it is not free: an NMF projection has no
    linear encoder, so its labelling is constant on every leaf by construction."""
    x, _ = _topic_rows(seed=1)
    est = betula_cluster.Betula(
        n_clusters=6,
        feature="spherical",
        method="kmeans",
        max_leaves=200,
        seed=0,
        projection="weighted-nmf",
        projection_dim=20,
    )
    labels = est.fit_predict(x)
    leaves = np.asarray(est.assign_microclusters(x))
    assert all(len(np.unique(labels[leaves == leaf])) == 1 for leaf in np.unique(leaves))


def test_svd_accepts_signed_data_that_nmf_must_reject():
    x = np.random.default_rng(0).normal(size=(300, 12))
    kw = dict(feature="spherical", method="kmeans", max_leaves=100, seed=0, projection_dim=4)
    betula_cluster.fit_predict(x, 3, projection="svd", **kw)  # must not raise
    with pytest.raises(ValueError, match=r"nonnegative"):
        betula_cluster.fit_predict(x, 3, projection="weighted-nmf", **kw)


def test_svd_components_are_an_orthonormal_basis_of_the_requested_rank():
    """PCA components are right singular vectors: orthonormal by construction. A basis that failed
    this would still produce codes, and every downstream distance would be silently skewed."""
    x, _ = _topic_rows(seed=2)
    est = betula_cluster.Betula(
        n_clusters=6,
        feature="spherical",
        method="kmeans",
        max_leaves=200,
        seed=0,
        projection="svd",
        projection_dim=8,
    )
    est.fit(x)
    v = est.components_
    assert v.shape == (8, x.shape[1])
    np.testing.assert_allclose(v @ v.T, np.eye(8), atol=1e-9)
    assert 0.0 <= est.reconstruction_err_ <= 1.0


def test_svd_predict_proba_still_agrees_with_predict():
    """`predict_proba(X).argmax(1) == predict(X)` is a documented promise. On the projected path the
    posterior has to be scored in code space, through the same encoder, or the two disagree."""
    x, _ = _topic_rows(seed=3)
    est = betula_cluster.Betula(
        n_clusters=6,
        feature="diagonal",
        method="gmm",
        max_leaves=200,
        seed=0,
        projection="svd",
        projection_dim=8,
    )
    est.fit(x)
    np.testing.assert_array_equal(est.predict_proba(x).argmax(1), est.predict(x))


def test_unknown_projection_names_the_whole_set():
    x = np.random.default_rng(0).random((50, 6))
    with pytest.raises(ValueError, match=r"'svd'"):
        betula_cluster.fit_predict(x, 2, projection="pca")
    with pytest.raises(ValueError, match=r"'svd'"):
        betula_cluster.Betula(n_clusters=2, projection="pca").fit(x)


def _overlapping_nonneg_rows(seed=0, d=8):
    """Five overlapping clusters of unequal mass and spread, folded into the nonnegative orthant so
    every projection accepts them. The overlap is what makes a head's labels depend on the space it
    clusters: on separated blobs they survive a rank-2 projection unchanged."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(scale=2.2, size=(5, d))
    masses, spreads = (200, 160, 120, 80, 60), (0.6, 1.0, 1.4, 0.8, 1.8)
    x = np.vstack(
        [
            c + rng.normal(scale=s, size=(m, d))
            for c, m, s in zip(centres, masses, spreads, strict=True)
        ]
    )
    return np.abs(x[rng.permutation(len(x))])


@pytest.mark.parametrize("projection", ["svd", "weighted-nmf", "weighted-nmf-kl"])
@pytest.mark.parametrize("method", ["hdbscan", "dc-center", "dc-median", "genie", "scale-space"])
def test_the_one_shot_projects_the_leaves_for_the_non_parametric_heads(method, projection):
    """A head with no parametric model clusters the codes too, and the one-shot function answers
    row for row as the estimator does — not with the labels of the unprojected leaves."""
    x = _overlapping_nonneg_rows()
    kw = dict(
        n_clusters=5, method=method, max_leaves=80, seed=0, projection=projection, projection_dim=2
    )
    np.testing.assert_array_equal(
        betula_cluster.fit_predict(x, **kw), betula_cluster.Betula(**kw).fit_predict(x)
    )


def test_a_budget_that_never_binds_warns_that_nothing_was_compressed():
    """`max_leaves >= n` with `threshold=0` builds one leaf per point: measured 3.8x the fit time at
    n=8000 and 14x at n=40000 against a binding budget, for a summary that is the input. The warning
    is what makes that price visible; it reads the realised leaf count, not the configuration."""
    rng = np.random.default_rng(0)
    x = np.ascontiguousarray(rng.normal(size=(6000, 4)))
    with pytest.warns(UserWarning, match="one per point"):
        betula_cluster.fit_predict(x, 3, max_leaves=20_000, threshold=0.0, seed=0)


def test_a_binding_budget_does_not_warn_about_compression():
    """The control: the same call at a budget that binds compresses, so it must stay silent."""
    rng = np.random.default_rng(0)
    x = np.ascontiguousarray(rng.normal(size=(6000, 4)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        betula_cluster.fit_predict(x, 3, max_leaves=500, threshold=0.0, seed=0)


@pytest.mark.parametrize("method", ["gmm", "gmm-full", "mfa"])
def test_a_head_that_reads_the_leaf_covariance_refuses_a_spherical_feature(method):
    """`Spherical::variance(_d)` ignores its argument: it returns one isotropic number for every
    dimension, because a spherical cluster feature carries a scalar scatter. A head that reads a
    per-component covariance then has that same number added to it, and a dimension with genuinely
    near-zero variance is lifted to the isotropic average, which moves `ln|Sigma_c|` and with it the
    posterior argmax. Measured on digits, ARI against `full`: `gmm` 0.0097 against 0.4343 at x2.0,
    `mfa` 0.0086 against 0.4949, and `gmm-full` 0.0096 against 0.6220 at 1200 leaves and 0.0115
    against 0.5131 at 500 while being healthy at three other budgets. The fitted centres stay
    healthy in every case, so the pair is refused rather than warned about."""
    rng = np.random.default_rng(0)
    x = np.ascontiguousarray(rng.normal(size=(2000, 8)))
    with pytest.raises(ValueError, match="per-component covariance"):
        betula_cluster.fit_predict(
            x, 3, method=method, feature="spherical", max_leaves=200, threshold=0.0, seed=0
        )
    with pytest.raises(ValueError, match="per-component covariance"):
        betula_cluster.Betula(n_clusters=3, method=method, feature="spherical").fit(x)


@pytest.mark.parametrize("method", ["mppca", "gmm-toeplitz", "kmeans"])
def test_a_head_that_can_absorb_an_isotropic_term_keeps_the_spherical_feature(method):
    """The control. `mppca`'s model is low-rank plus isotropic noise, so an isotropic addition is
    what its own sigma^2 term is there to explain — measured against `full` over five leaf budgets
    it is within 0.01 everywhere. The `gmm-toeplitz` family reads its covariance off the
    between-leaf structure and is identical on both features to four decimals. Refusing them would
    remove working configurations."""
    rng = np.random.default_rng(0)
    x = np.ascontiguousarray(rng.normal(size=(2000, 8)))
    labels = betula_cluster.fit_predict(
        x, 3, method=method, feature="spherical", max_leaves=200, threshold=0.0, seed=0
    )
    assert len(np.asarray(labels)) == len(x)


def test_the_search_space_does_not_propose_a_feature_the_head_refuses():
    from betula_cluster.tuning import _default_space

    assert "spherical" not in _default_space(3, "gmm")["feature"][1]
    assert "spherical" not in _default_space(3, "mfa")["feature"][1]
    assert "spherical" in _default_space(3, "kmeans")["feature"][1]
    rng = np.random.default_rng(0)
    x = np.ascontiguousarray(rng.normal(size=(600, 4)))
    assert betula_cluster.tune(x, 3, n_trials=3, seed=0).best_params["feature"] != "spherical"


# ───────────────────────────── BregmanBetula (ADR 004) ─────────────────────────────


@pytest.fixture(scope="module")
def simplex_blobs():
    """Three groups of positive vectors: the domain KL and Itakura-Saito are defined on."""
    rng = np.random.default_rng(11)
    bases = np.array([[6.0, 1.0, 1.0], [1.0, 6.0, 1.0], [1.0, 1.0, 6.0]])
    xs, ys = [], []
    for c, b in enumerate(bases):
        xs.append(b * rng.lognormal(0.0, 0.12, (300, 3)))
        ys += [c] * 300
    return np.vstack(xs).astype(np.float64), np.array(ys)


@pytest.mark.parametrize("divergence", ["euclidean", "kl", "itakura-saito"])
@pytest.mark.parametrize("method", ["kmeans", "ward"])
def test_bregman_betula_recovers_positive_groups(simplex_blobs, divergence, method):
    x, y = simplex_blobs
    est = betula_cluster.BregmanBetula(
        n_clusters=3, divergence=divergence, method=method, max_leaves=200, seed=0
    )
    labels = est.fit_predict(x)
    assert labels.shape == (len(x),)
    assert ari(y, labels) > 0.9


def test_the_euclidean_divergence_reduces_to_the_shipped_estimator(blobs):
    """ADR 004 keeps `divergence="euclidean"` precisely so this identity is testable: squared
    Euclidean *is* a Bregman divergence, so the two estimators must agree where they overlap."""
    x, _ = blobs
    a = betula_cluster.BregmanBetula(
        n_clusters=4, divergence="euclidean", method="kmeans", max_leaves=300, seed=0
    ).fit_predict(x)
    b = betula_cluster.Betula(
        n_clusters=4, feature="spherical", method="kmeans", threshold=0.0, max_leaves=300, seed=0
    ).fit_predict(x)
    assert ari(a, b) > 0.99


def test_the_mixture_head_is_soft_and_beta_sharpens_it(simplex_blobs):
    x, y = simplex_blobs
    est = betula_cluster.BregmanBetula(
        n_clusters=3, divergence="kl", method="mixture", beta=40.0, max_leaves=200, seed=0
    )
    labels = est.fit_predict(x)
    assert ari(y, labels) > 0.9
    assert est.n_leaves_ > 0
    assert np.array_equal(est.labels_, labels)


def test_beta_is_rejected_rather_than_ignored_outside_the_mixture(simplex_blobs):
    """Silently ignoring a parameter that does nothing is how users conclude it did something."""
    x, _ = simplex_blobs
    est = betula_cluster.BregmanBetula(n_clusters=3, method="kmeans", beta=5.0)
    with pytest.raises(ValueError, match="inverse dispersion"):
        est.fit_predict(x)


@pytest.mark.parametrize(
    ("divergence", "bad", "match"),
    [
        ("kl", 0.0, "> 0"),
        ("itakura-saito", -1.0, "> 0"),
        ("logistic", 1.5, r"in \(0, 1\)"),
        ("logistic", 0.0, r"in \(0, 1\)"),
    ],
)
def test_the_domain_is_checked_before_the_engine_sees_it(divergence, bad, match):
    """`BregmanCf::push` only debug-asserts its domain, so a release build would return NaN
    instead of failing. The check has to live at the boundary, and it has to name the value."""
    x = np.full((40, 3), 0.5)
    x[7, 2] = bad
    est = betula_cluster.BregmanBetula(n_clusters=2, divergence=divergence, max_leaves=20)
    with pytest.raises(ValueError, match=match) as err:
        est.fit_predict(x)
    assert "row 7 column 2" in str(err.value)


def test_the_logistic_divergence_clusters_probabilities(blobs):
    del blobs
    rng = np.random.default_rng(3)
    lo = rng.beta(2.0, 8.0, (250, 4))
    hi = rng.beta(8.0, 2.0, (250, 4))
    x = np.vstack([lo, hi])
    y = np.array([0] * 250 + [1] * 250)
    est = betula_cluster.BregmanBetula(
        n_clusters=2, divergence="logistic", method="kmeans", max_leaves=120, seed=0
    )
    assert ari(y, est.fit_predict(x)) > 0.9


def test_bregman_betula_rejects_unknown_keywords_and_reports_before_fitting(simplex_blobs):
    x, _ = simplex_blobs
    est = betula_cluster.BregmanBetula(n_clusters=3)
    with pytest.raises(ValueError, match="unknown divergence"):
        est.set_params(divergence="hellinger").fit_predict(x)
    with pytest.raises(ValueError, match="unknown method"):
        est.set_params(divergence="kl", method="hdbscan").fit_predict(x)
    with pytest.raises(ValueError, match="Invalid parameter"):
        est.set_params(feature="full")


def test_bregman_betula_validates_its_own_arguments(simplex_blobs):
    x, _ = simplex_blobs
    with pytest.raises(ValueError, match="n_clusters"):
        betula_cluster.BregmanBetula(n_clusters=0).fit_predict(x)
    with pytest.raises(ValueError, match="beta must be positive"):
        betula_cluster.BregmanBetula(n_clusters=3, method="mixture", beta=float("inf")).fit_predict(
            x
        )
    with pytest.raises(ValueError, match="at least n_clusters rows"):
        betula_cluster.BregmanBetula(n_clusters=8).fit_predict(x[:3])


def test_bregman_betula_is_a_scikit_learn_style_estimator(simplex_blobs):
    x, _ = simplex_blobs
    est = betula_cluster.BregmanBetula(n_clusters=3, divergence="kl", max_leaves=150)
    assert est.get_params()["divergence"] == "kl"
    assert "divergence='kl'" in repr(est)
    with pytest.raises(AttributeError, match="not fitted"):
        _ = est.labels_
    with pytest.raises(AttributeError, match="not fitted"):
        _ = est.n_leaves_
    assert est.fit(x) is est
    assert est.labels_.shape == (len(x),)
    est.set_params(n_clusters=2)
    with pytest.raises(AttributeError, match="not fitted"):
        _ = est.labels_


def _gm(weights, means, covs):
    return (
        np.array(weights, dtype=np.float64),
        np.array(means, dtype=np.float64),
        np.array(covs, dtype=np.float64),
    )


def test_mixture_w2_is_zero_between_a_mixture_and_itself():
    a = _gm([0.4, 0.6], [[0.0, 0.0], [5.0, 1.0]], [[1.0, 2.0], [0.5, 0.5]])
    assert betula_cluster.mixture_w2(*a, *a) < 1e-9


def test_mixture_w2_ignores_the_order_the_components_are_listed_in():
    a = _gm([0.4, 0.6], [[0.0, 0.0], [5.0, 1.0]], [[1.0, 2.0], [0.5, 0.5]])
    b = _gm([0.6, 0.4], [[5.0, 1.0], [0.0, 0.0]], [[0.5, 0.5], [1.0, 2.0]])
    assert betula_cluster.mixture_w2(*a, *b) < 1e-9


def test_mixture_w2_of_a_common_translation_is_the_translation_length():
    means = np.array([[0.0, 0.0], [5.0, 1.0]])
    shift = np.array([3.0, 4.0])
    a = _gm([0.4, 0.6], means, [[1.0, 2.0], [0.5, 0.5]])
    b = _gm([0.4, 0.6], means + shift, [[1.0, 2.0], [0.5, 0.5]])
    assert betula_cluster.mixture_w2(*a, *b) == pytest.approx(5.0, abs=1e-9)


def test_mixture_w2_accepts_full_covariance_matrices():
    # A 90-degree rotation of an elongated Gaussian: invisible to a diagonal reading of the same
    # pair, so this also proves the (k, dim, dim) shape is not silently taking the diagonal.
    flat = np.array([[[9.0, 0.0], [0.0, 1.0]]])
    tall = np.array([[[1.0, 0.0], [0.0, 9.0]]])
    means = np.zeros((1, 2))
    rotated = betula_cluster.mixture_w2([1.0], means, flat, [1.0], means, tall)
    assert rotated > 1.0
    assert betula_cluster.mixture_w2([1.0], means, flat, [1.0], means, flat) < 1e-9


def test_mixture_w2_rejects_shapes_that_do_not_describe_a_mixture():
    a = _gm([0.5, 0.5], [[0.0], [1.0]], [[1.0], [1.0]])
    with pytest.raises(ValueError, match="different dimensions"):
        betula_cluster.mixture_w2(*a, [1.0], [[0.0, 0.0]], [[1.0, 1.0]])
    with pytest.raises(ValueError, match="means must be"):
        betula_cluster.mixture_w2([1.0, 1.0, 1.0], a[1], a[2], *a)
    with pytest.raises(ValueError, match="covariances must be"):
        betula_cluster.mixture_w2(a[0], a[1], np.ones((2, 1, 1, 1)), *a)
    with pytest.raises(ValueError, match="at least one component"):
        betula_cluster.mixture_w2(np.empty(0), np.empty((0, 1)), np.empty((0, 1)), *a)
    with pytest.raises(ValueError, match="non-positive weights"):
        betula_cluster.mixture_w2([0.0, 0.0], a[1], a[2], *a)


def test_summary_w2_is_zero_between_a_model_and_itself(blobs):
    est, _, _ = _fitted(blobs)
    assert est.summary_w2(est) < 1e-9


def test_summary_w2_reads_a_shift_of_the_data_as_the_distance_it_is(blobs):
    # The drift use: same generator, translated. The leaf summaries need not line up leaf-for-leaf,
    # so the transport is doing real work — but the density moved by exactly ‖shift‖.
    x, _ = blobs
    shift = np.array([4.0, -3.0])
    first = betula_cluster.Betula(n_clusters=4, threshold=0.5, max_leaves=200, seed=3).fit(x)
    moved = betula_cluster.Betula(n_clusters=4, threshold=0.5, max_leaves=200, seed=3).fit(
        x + shift
    )
    assert first.summary_w2(moved) == pytest.approx(5.0, rel=0.05)


def test_summary_w2_grows_with_the_drift_it_measures(blobs):
    x, _ = blobs
    base = betula_cluster.Betula(n_clusters=4, threshold=0.5, max_leaves=200, seed=3).fit(x)
    previous = 0.0
    for step in (1.0, 3.0, 9.0):
        drifted = betula_cluster.Betula(n_clusters=4, threshold=0.5, max_leaves=200, seed=3).fit(
            x + np.array([step, 0.0])
        )
        d = base.summary_w2(drifted)
        assert d > previous
        previous = d


def test_summary_w2_requires_both_models_to_be_fitted(blobs):
    est, _, _ = _fitted(blobs)
    with pytest.raises(AttributeError, match="not fitted yet"):
        est.summary_w2(betula_cluster.Betula())


def test_mapper_bhattacharyya_linkage_keeps_the_blobs_apart_where_the_centroid_rule_merges_them(
    dumbbell,
):
    # The chaining scenario: a link_scale large enough that the centroid rule links straight across
    # the sparse neck and returns a single node. Dividing the gap by the pair's own spread refuses
    # that link. A nonzero threshold is required — at threshold=0 every leaf is one point with no
    # spread, and a spread-normalised distance has nothing to normalise by.
    est = betula_cluster.Betula(
        feature="spherical", method="hdbscan", threshold=0.6, max_leaves=300
    ).fit(dumbbell)
    wide = dict(lens="coordinate", coordinate=1, resolution=1, gain=0.0, link_scale=6.0)
    assert est.mapper(link="centroid", **wide).n_nodes == 1
    assert est.mapper(link="bhattacharyya", **wide).n_nodes > 1


def test_mapper_rejects_an_unknown_linkage(dumbbell):
    est, _ = _mapped(dumbbell)
    with pytest.raises(ValueError, match="link must be"):
        est.mapper(link="hellinger")


def test_max_leaves_accepts_a_fraction_of_the_row_count(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, threshold=0.5, max_leaves=0.05, seed=0).fit(x)
    assert est.effective_max_leaves_ == math.ceil(0.05 * len(x))
    assert est.n_leaves_ <= est.effective_max_leaves_


def test_max_leaves_fraction_and_the_equivalent_integer_agree(blobs):
    x, _ = blobs
    frac = betula_cluster.Betula(n_clusters=4, threshold=0.5, max_leaves=0.1, seed=0)
    absolute = betula_cluster.Betula(
        n_clusters=4, threshold=0.5, max_leaves=math.ceil(0.1 * len(x)), seed=0
    )
    assert np.array_equal(frac.fit_predict(x), absolute.fit_predict(x))


def test_max_leaves_fraction_resolves_against_the_sparse_row_count():
    sparse = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(0)
    x = sparse.csr_matrix((rng.random((400, 12)) > 0.7).astype(np.float64))
    est = betula_cluster.Betula(n_clusters=3, threshold=0.5, max_leaves=0.25, seed=0).fit(x)
    assert est.effective_max_leaves_ == 100


def test_max_leaves_fraction_is_undefined_for_streaming(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, max_leaves=0.05)
    with pytest.raises(ValueError, match="streaming does not have"):
        est.partial_fit(x)


@pytest.mark.parametrize("bad", [0, -3, 1.5, 0.0, "many", True])
def test_max_leaves_rejects_values_that_are_neither_a_count_nor_a_fraction(blobs, bad):
    x, _ = blobs
    with pytest.raises(ValueError, match="max_leaves must be"):
        betula_cluster.Betula(n_clusters=4, max_leaves=bad).fit(x)


def test_memory_budget_overrides_a_fractional_max_leaves(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(
        n_clusters=4, threshold=0.5, max_leaves=0.5, memory_budget_mb=0.05, seed=0
    ).fit(x)
    assert est.effective_max_leaves_ != math.ceil(0.5 * len(x))


def _split_duplicates():
    """Rows where exactly one pair is a cosine near-duplicate, and the tree splits it.

    Filler points sit on a coarse angular grid, 30 degrees apart, so no two of them are close in
    *direction* -- random filler would produce coincidental cosine pairs and the test would be
    measuring those instead. The twins are 0.5 degrees apart and far enough apart in Euclidean
    distance that a threshold-0 tree keeps them in separate leaves.
    """
    angles = np.deg2rad(np.arange(0, 360, 30))
    radii = 3.0 + 0.5 * np.arange(len(angles))
    filler = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    twin_angles = np.deg2rad([137.0, 137.5])
    twins = np.column_stack([9.0 * np.cos(twin_angles), 9.0 * np.sin(twin_angles)])
    rows = np.vstack([filler, twins])
    return rows, (len(filler), len(filler) + 1)


def test_near_duplicate_pairs_default_is_the_within_leaf_scan(blobs):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, threshold=0.5, max_leaves=200, seed=0).fit(x)
    assert np.array_equal(
        est.near_duplicate_pairs(x, threshold=0.99),
        est.near_duplicate_pairs(x, threshold=0.99, neighbors=0),
    )


def test_near_duplicate_pairs_neighbors_recovers_a_pair_split_across_two_leaves():
    rows, (a, b) = _split_duplicates()
    # threshold=0 with a budget above N is one leaf per point, so *every* pair is a split pair and
    # the within-leaf scan can find nothing at all.
    est = betula_cluster.Betula(n_clusters=3, threshold=0.0, max_leaves=4000, seed=0).fit(rows)
    leaf = np.asarray(est.assign_microclusters(rows))
    assert leaf[a] != leaf[b], "the fixture stopped splitting the pair"
    assert len(est.near_duplicate_pairs(rows, threshold=0.999, neighbors=0)) == 0
    found = est.near_duplicate_pairs(rows, threshold=0.999, neighbors=1)
    assert (a, b) in {(int(i), int(j)) for _, i, j in found}


def test_near_duplicate_pairs_reports_each_pair_once_in_index_order():
    rows, _ = _split_duplicates()
    est = betula_cluster.Betula(n_clusters=3, threshold=0.0, max_leaves=4000, seed=0).fit(rows)
    found = est.near_duplicate_pairs(rows, threshold=0.9, neighbors=8)
    pairs = [(int(i), int(j)) for _, i, j in found]
    assert all(i < j for i, j in pairs)
    assert len(set(pairs)) == len(pairs)
    assert np.all(np.diff(found[:, 0]) <= 0)  # still sorted by similarity, descending


def test_near_duplicate_pairs_asking_for_more_neighbors_than_leaves_is_not_an_error():
    rows, (a, b) = _split_duplicates()
    est = betula_cluster.Betula(n_clusters=3, threshold=0.0, max_leaves=4000, seed=0).fit(rows)
    found = est.near_duplicate_pairs(rows, threshold=0.999, neighbors=10_000)
    assert (a, b) in {(int(i), int(j)) for _, i, j in found}


def test_near_duplicate_pairs_neighbors_needs_more_than_one_populated_leaf():
    # One leaf means no neighbour to expand into; the pass must be a no-op, not an index error.
    rows = np.tile([1.0, 1.0], (8, 1))
    est = betula_cluster.Betula(n_clusters=1, threshold=10.0, max_leaves=200, seed=0).fit(rows)
    assert est.n_leaves_ == 1
    assert len(est.near_duplicate_pairs(rows, threshold=0.9, neighbors=4)) == 28


@pytest.fixture(scope="module")
def forty_blobs():
    """Forty well-separated 10-D Gaussian blobs — more groups than the default auto-`k` ceiling."""
    rng = np.random.default_rng(7)
    centers = rng.normal(0, 20, (40, 10))
    xs = [rng.normal(ctr, 1.0, (40, 10)) for ctr in centers]
    return np.vstack(xs).astype(np.float64), np.repeat(np.arange(40), 40)


@pytest.mark.parametrize("method", ["ward", "average", "xmeans"])
def test_auto_k_is_not_capped_for_a_head_that_does_not_pay_for_the_search(forty_blobs, method):
    """A ceiling exists to bound cost. These heads do not have the cost, so they do not have it.

    ``ward`` and ``average`` build one dendrogram and score its cuts; ``xmeans`` stops on its own
    split test. Only the sweeps — which refit at every candidate ``k`` — are ``O(k_max**2)``.
    """
    x, y = forty_blobs
    est = betula_cluster.Betula(n_clusters=0, method=method, threshold=0.05, max_leaves=300, seed=1)
    labels = est.fit_predict(x)
    assert est.n_clusters_ == 40
    assert ari(labels, y) > 0.95


def test_auto_k_max_raises_the_ceiling_the_sweeps_search_under(forty_blobs):
    """The sweeps stop at 20 by default and reach the true 40 when the ceiling is lifted."""
    x, y = forty_blobs
    default = betula_cluster.Betula(
        n_clusters=0, method="gmm", threshold=0.05, max_leaves=300, seed=1
    )
    with pytest.warns(UserWarning, match="ceiling"):
        default.fit(x)
    assert default.n_clusters_ == 20

    raised = betula_cluster.Betula(
        n_clusters=0, method="gmm", threshold=0.05, max_leaves=300, seed=1, auto_k_max=60
    )
    labels = raised.fit_predict(x)
    assert raised.n_clusters_ == 40
    assert ari(labels, y) > 0.95


def test_an_auto_k_that_lands_on_its_ceiling_says_so(forty_blobs):
    """A truncated search is not evidence about the data, so it must not be silent."""
    x, _y = forty_blobs
    with pytest.warns(UserWarning, match="ceiling"):
        betula_cluster.Betula(
            n_clusters=0, method="gmm", threshold=0.05, max_leaves=300, seed=1
        ).fit(x)
    # Lifted past the true count, the search turns over on its own and there is nothing to warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        betula_cluster.Betula(
            n_clusters=0, method="gmm", threshold=0.05, max_leaves=300, seed=1, auto_k_max=60
        ).fit(x)


def test_auto_k_max_survives_a_params_round_trip():
    est = betula_cluster.Betula(auto_k_max=45)
    assert est.get_params()["auto_k_max"] == 45
    assert betula_cluster.Betula().set_params(auto_k_max=45).get_params()["auto_k_max"] == 45


# ── OPTICS reachability diagnostic ───────────────────────────────────────────────────────────


def _reachable(data, **kw):
    est = betula_cluster.Betula(
        n_clusters=0, method="hdbscan", threshold=0.0, max_leaves=300, seed=0, **kw
    ).fit(data)
    return est, est.reachability(min_samples=5)


def _mutual_reachability_mst(est, plot):
    """The plot's tree, rebuilt from scratch by scipy — an independent second opinion."""
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    sparse = pytest.importorskip("scipy.sparse")
    distance = pytest.importorskip("scipy.spatial.distance")
    mu = est.microcluster_centers_
    d = distance.cdist(mu, mu)
    core = plot.core_distances
    mr = np.maximum(d, np.maximum(core[:, None], core[None, :]))
    return csgraph.minimum_spanning_tree(sparse.csr_matrix(mr))


def test_the_plot_is_the_density_heads_own_spanning_tree(blobs):
    """Not a lookalike: OPTICS with no cutoff *is* Prim, so a peak is a merge height of the head."""
    x, _y = blobs
    est, plot = _reachable(x)
    m = est.n_leaves_
    assert sorted(plot.order.tolist()) == list(range(m))  # a permutation of the leaves
    assert np.isinf(plot.reachability[0])
    assert np.all(np.isfinite(plot.reachability[1:]))
    assert plot.core_distances.shape == plot.weights.shape == (m,)
    assert abs(plot.weights.sum() - len(x)) < 1e-6  # leaf indexing, and it conserves mass
    mst = _mutual_reachability_mst(est, plot)
    assert np.allclose(np.sort(plot.reachability[1:]), np.sort(mst.data))


def test_labels_at_is_the_tree_cut_and_not_a_resegmentation(blobs):
    """`labels_at(eps)` must equal that same tree's components under eps, noise mask included."""
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    sparse = pytest.importorskip("scipy.sparse")
    ari = pytest.importorskip("sklearn.metrics").adjusted_rand_score
    x, _y = blobs
    est, plot = _reachable(x)
    mst = _mutual_reachability_mst(est, plot).toarray()
    heights = np.sort(plot.reachability[1:])[[-1, -3, -6, -20]]
    # Both just under a merge height and exactly on one: at `eps` a leaf that far away is still a
    # neighbour and a leaf whose core distance is `eps` is still a core point, so both comparisons
    # are strict. Cutting only between heights would never see the difference.
    for eps in [*(heights * (1.0 - 1e-9)), *heights, *np.unique(plot.core_distances)[[-1, -3]]]:
        kept = np.where(mst > eps, 0.0, mst)
        _n, comp = csgraph.connected_components(sparse.csr_matrix(kept), directed=False)
        comp = comp.astype(np.int64)
        comp[plot.core_distances > eps] = -1
        got = plot.labels_at(eps)
        assert ari(comp, got) == pytest.approx(1.0)
        assert np.array_equal(got < 0, comp < 0)


def test_the_neck_of_a_dumbbell_is_a_peak_between_two_valleys(dumbbell):
    """The diagnostic's whole claim: you can read the bottleneck off the plot without a label."""
    _est, plot = _reachable(dumbbell)
    interior = plot.reachability[1:]
    peak = int(np.argmax(interior))
    assert 0 < peak < len(interior) - 1  # the crossing is inside the sweep, not at either end
    assert interior[peak] > np.median(interior) * 3  # a peak, not the average walk between leaves
    # Cut just under it and the sweep parts into the two bells, by mass and without a label.
    labels = plot.labels_at(interior[peak] * (1.0 - 1e-9))
    mass = np.array([plot.weights[labels == c].sum() for c in np.unique(labels[labels >= 0])])
    assert len(mass) == 2
    assert mass.min() > 500  # both bells survive; neither side is a shard of one


def test_a_cut_above_every_peak_is_one_cluster_and_below_every_core_is_all_noise(blobs):
    x, _y = blobs
    _est, plot = _reachable(x)
    whole = plot.labels_at(np.inf)
    assert np.all(whole == 0)
    nothing = plot.labels_at(-1.0)
    assert np.all(nothing == -1)


@pytest.mark.parametrize("feature", ["spherical", "diagonal", "full", "fd"])
def test_the_plot_answers_for_every_covariance_shape(blobs, feature):
    x, _y = blobs
    est = betula_cluster.Betula(
        feature=feature, n_clusters=0, method="hdbscan", threshold=0.0, max_leaves=200, seed=0
    ).fit(x)
    plot = est.reachability(min_samples=5, graph_degree=16)
    assert sorted(plot.order.tolist()) == list(range(est.n_leaves_))


def test_reachability_before_fit_raises():
    with pytest.raises(AttributeError, match="not fitted"):
        betula_cluster.Betula().reachability()


# ── dc-dist: exact k-center / k-median in the density-connectivity ultrametric ────────────────


@pytest.fixture(scope="module")
def blobs_with_stragglers():
    """Five dense blobs plus uniform noise — a fixture where an outlier is a low-mass leaf."""
    datasets = pytest.importorskip("sklearn.datasets")
    x, y = datasets.make_blobs(n_samples=4000, centers=5, cluster_std=0.7, random_state=0)
    rng = np.random.default_rng(0)
    extra = rng.uniform(x.min(0), x.max(0), (200, x.shape[1]))
    return np.vstack([x, extra]), np.r_[y, np.full(len(extra), -1)]


def _dc(data, method, k=5, **kw):
    # `min_samples` belongs to the density heads; the `ward` control below shares the summary, not
    # the keyword, and the engine now says so.
    density = {"min_samples": 5} if method in ("hdbscan", "dc-center", "dc-median") else {}
    return betula_cluster.Betula(
        n_clusters=k, method=method, threshold=0.0, max_leaves=400, seed=0, **density, **kw
    ).fit_predict(data)


@pytest.mark.parametrize("method", ["dc-center", "dc-median"])
def test_the_ultrametric_heads_find_a_shape_no_centroid_head_can(method):
    """The reason to have them: they cut a spanning tree, so a cluster need not be convex."""
    datasets = pytest.importorskip("sklearn.datasets")
    ari = pytest.importorskip("sklearn.metrics").adjusted_rand_score
    x, y = datasets.make_moons(n_samples=4000, noise=0.06, random_state=0)
    assert ari(y, _dc(x, method, k=2)) > 0.99
    assert ari(y, _dc(x, "ward", k=2)) < 0.6  # the control, on the same summary


def test_dc_center_is_mass_blind_and_dc_median_is_not(blobs_with_stragglers):
    """The measured trade between the two objectives, and the mechanism behind it.

    ``max`` cannot see a weight, so `dc-center` spends clusters isolating single stray leaves;
    the mass-weighted sum can, and keeps the blobs.
    """
    ari = pytest.importorskip("sklearn.metrics").adjusted_rand_score
    x, y = blobs_with_stragglers
    center, median = _dc(x, "dc-center"), _dc(x, "dc-median")
    assert ari(y, median) > 0.6
    assert ari(y, center) < 0.1
    # ...and the cause, not just the score: `dc-center` answers one giant cluster and four shards.
    sizes = np.sort(np.bincount(center))[::-1]
    assert sizes[0] > 0.9 * len(x)
    assert sizes[1] < 20
    assert np.sort(np.bincount(median))[::-1][1] > 0.1 * len(x)
    # Two of `dc-center`'s six clusters hold nothing but leaves no row routes back to, so the head
    # answers fewer clusters than it was asked for. `dc-median` fills all of them.
    assert len(set(_dc(x, "dc-center", k=6).tolist())) < 6
    assert len(set(_dc(x, "dc-median", k=6).tolist())) == 6


@pytest.mark.parametrize("method", ["dc-center", "dc-median"])
def test_the_ultrametric_heads_partition_and_never_answer_noise(method, blobs_with_stragglers):
    """`-1` is the density head's answer to a different question; these two never give it."""
    x, _y = blobs_with_stragglers
    labels = _dc(x, method, k=6)
    assert labels.min() >= 0
    assert set(labels.tolist()) <= set(range(6))


@pytest.mark.parametrize("method", ["dc-center", "dc-median"])
def test_predict_answers_the_partition_the_fit_produced(method, blobs_with_stragglers):
    """Both heads label leaves, so `predict` must route to a leaf rather than to a centre."""
    x, _y = blobs_with_stragglers
    est = betula_cluster.Betula(
        n_clusters=4, method=method, threshold=0.0, max_leaves=400, min_samples=5, seed=0
    )
    labels = est.fit_predict(x)
    assert np.array_equal(labels, est.predict(x))


@pytest.mark.parametrize("method", ["dc-center", "dc-median"])
def test_the_ultrametric_heads_survive_a_save_load_round_trip(
    method, tmp_path, blobs_with_stragglers
):
    x, _y = blobs_with_stragglers
    est = betula_cluster.Betula(
        n_clusters=4, method=method, threshold=0.0, max_leaves=200, min_samples=5, seed=0
    ).fit(x)
    path = str(tmp_path / "dc.betula")
    est.save(path)
    assert np.array_equal(est.predict(x), betula_cluster.Betula.load(path).predict(x))


@pytest.mark.parametrize("method", ["dc-median", "genie"])
def test_a_leaf_budget_too_small_for_k_still_warns_on_the_spanning_tree_heads(
    method, blobs_with_stragglers
):
    """These heads consume `n_clusters`, so the summary-too-coarse guard has to see them."""
    x, _y = blobs_with_stragglers
    with pytest.warns(UserWarning, match="max_leaves"):
        betula_cluster.Betula(
            n_clusters=40, method=method, threshold=0.0, max_leaves=50, seed=0
        ).fit(x)


# ── genie: the Gini-corrected single linkage of the leaf spanning tree ────────────────────────


def _genie(data, k=5, **kw):
    return betula_cluster.Betula(
        n_clusters=k, method="genie", threshold=0.0, max_leaves=400, seed=0, **kw
    ).fit_predict(data)


def test_genie_keeps_the_blobs_that_single_linkage_sheds_stragglers_into(blobs_with_stragglers):
    """The reason for the head. Single linkage (`gini_threshold=1`) spends four of five clusters on
    stray leaves and answers one giant cluster; the Gini bound makes the smallest cluster merge
    first, so the five blobs survive as five clusters of ~800 rows."""
    ari = pytest.importorskip("sklearn.metrics").adjusted_rand_score
    x, y = blobs_with_stragglers
    genie = _genie(x)
    assert ari(y, genie) > 0.85
    assert np.bincount(genie).min() > 0.15 * len(x)
    single = _genie(x, gini_threshold=1.0)
    assert ari(y, single) < 0.1
    assert np.bincount(single).max() > 0.9 * len(x)


def test_genie_follows_a_shape_no_centroid_head_can():
    datasets = pytest.importorskip("sklearn.datasets")
    ari = pytest.importorskip("sklearn.metrics").adjusted_rand_score
    x, y = datasets.make_moons(n_samples=4000, noise=0.06, random_state=0)
    assert ari(y, _genie(x, k=2)) > 0.99


def test_genie_answers_the_same_rows_at_every_entry_point_and_after_a_round_trip(
    tmp_path, blobs_with_stragglers
):
    """Rows take their nearest leaf's label, so `predict` on the training rows, the functional
    entry point and a reloaded model all repeat the fit; the threshold outlives the save."""
    import pickle

    x, _y = blobs_with_stragglers
    kw = dict(method="genie", gini_threshold=0.3, threshold=0.0, max_leaves=200, seed=0)
    est = betula_cluster.Betula(n_clusters=5, **kw)
    labels = est.fit_predict(x)
    np.testing.assert_array_equal(est.predict(x), labels)
    np.testing.assert_array_equal(betula_cluster.fit_predict(x, 5, **kw), labels)
    path = tmp_path / "genie.betula"
    est.save(str(path))
    for restored in (pickle.loads(pickle.dumps(est)), betula_cluster.Betula.load(str(path))):
        assert restored.get_params()["gini_threshold"] == 0.3
        np.testing.assert_array_equal(restored.predict(x), labels)


@pytest.mark.parametrize("gini", [-0.1, 1.5, float("nan")])
def test_genie_refuses_a_threshold_that_is_not_a_gini_index(blobs, gini):
    x, _ = blobs
    with pytest.raises(ValueError, match="gini_threshold must be in"):
        betula_cluster.Betula(n_clusters=4, method="genie", gini_threshold=gini).fit(x)
    with pytest.raises(ValueError, match="gini_threshold must be in"):
        betula_cluster.fit_predict(x, 4, method="genie", gini_threshold=gini)


def test_genie_has_no_automatic_count(blobs):
    x, _ = blobs
    with pytest.raises(ValueError, match="no automatic count"):
        betula_cluster.Betula(n_clusters=0, method="genie").fit(x)
    with pytest.raises(ValueError, match="no automatic count"):
        betula_cluster.fit_predict(x, 0, method="genie")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_explain_tree_reproduces_separable_clusters_in_the_callers_coordinates(blobs, dtype):
    """Four blobs on a grid need two cuts; the tree then labels every row as the head does. The
    float32 arm sits far from zero, so a threshold left in the tree's shifted frame would miss."""
    x, _ = blobs
    x = (x + 1e4).astype(dtype)
    est = betula_cluster.Betula(n_clusters=4, method="kmeans", seed=0, max_leaves=200).fit(x)
    tree = est.explain_tree()
    np.testing.assert_array_equal(tree.predict(x), est.predict(x))
    assert sorted(tree.cluster[tree.cluster >= 0]) == [0, 1, 2, 3]
    assert np.isnan(tree.threshold[tree.cluster >= 0]).all()
    rules = tree.rules(["east", "north"])
    assert sorted(rules) == [0, 1, 2, 3]
    assert all(len(paths) == 1 and 1 <= len(paths[0]) <= 3 for paths in rules.values())
    conds = [c for paths in rules.values() for path in paths for c in path]
    assert all(cond.split()[0] in ("east", "north") for cond in conds)
    assert tree.rules()[0][0][0].startswith("x")


def test_explain_tree_grows_past_one_leaf_per_cluster_and_lowers_the_cost(blobs):
    """With every row its own leaf the summary is exact, so the expanded tree's cost against the
    fixed centres can only fall, and each extra leaf adds one path to some cluster."""
    x, _ = blobs
    x = x[:400]
    est = betula_cluster.Betula(n_clusters=6, method="kmeans", seed=0, max_leaves=1000).fit(x)
    centres = est.cluster_centers_
    base = est.explain_tree()
    np.testing.assert_array_equal(est.explain_tree(n_leaves=6).cluster, base.cluster)

    def cost(tree):
        return ((x - centres[tree.predict(x)]) ** 2).sum()

    last = cost(base)
    for m in (9, 12, 24):
        tree = est.explain_tree(n_leaves=m)
        n_paths = sum(len(p) for p in tree.rules().values())
        assert n_paths == (tree.cluster >= 0).sum()
        assert 6 < n_paths <= m
        assert cost(tree) <= last * (1 + 1e-12)
        last = cost(tree)
    assert last < cost(base)
    with pytest.raises(ValueError, match="at least the number of clusters"):
        est.explain_tree(n_leaves=5)


def test_explain_tree_leaves_noise_out(blobs_with_stragglers):
    x, _ = blobs_with_stragglers
    est = betula_cluster.Betula(method="hdbscan", seed=0)
    labels = est.fit_predict(x)
    assert (labels < 0).any(), "the fixture must leave some leaves as noise"
    assert set(est.explain_tree().rules()) == set(np.unique(labels[labels >= 0]))


@pytest.mark.parametrize("kw", [dict(method="kmeans", normalize=True), dict(method="vmf")])
def test_explain_tree_refuses_a_tree_built_on_rescaled_rows(blobs, kw):
    x, _ = blobs
    est = betula_cluster.Betula(n_clusters=4, **kw).fit(x)
    with pytest.raises(ValueError, match="rescaled rows"):
        est.explain_tree()


def test_a_window_stream_crosses_a_gap_of_1e13_widths_in_one_step():
    """The frame grid used to be walked one width at a time across a gap: 1e13 widths did not
    return. Two rows then, two frames now, the second on the grid of the first."""
    ws = betula_cluster.WindowStream(frame_width=1.0, capacity=8)
    ws.partial_fit(np.zeros((2, 2)), np.array([0.25, 1e13 + 0.5]))
    ws.close_frame()
    assert ws.n_frames_ == 2
    assert [s[2] for s in ws.frame_spans()] == [1.0, 1.0]


def test_a_window_stream_gap_keeps_the_frame_grid():
    """Across a gap of several widths the next frame still closes on the grid of the first: rows at
    7.0 and 7.5 share the cell [6, 8), and a row at 8.1 opens the next one."""
    ws = betula_cluster.WindowStream(frame_width=2.0, capacity=8)
    ws.partial_fit(np.zeros((4, 1)), np.array([0.0, 7.0, 7.5, 8.1]))
    ws.close_frame()
    assert [s[2] for s in ws.frame_spans()] == [1.0, 2.0, 1.0]


@pytest.mark.parametrize("width", [0.0, -1.0, float("nan"), float("inf")])
def test_a_window_stream_refuses_a_frame_width_that_is_not_a_positive_number(width):
    with pytest.raises(ValueError, match="frame_width must be a finite number > 0"):
        betula_cluster.WindowStream(frame_width=width).partial_fit(np.zeros((1, 2)), 0.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_window_stream_refuses_a_chunk_with_a_timestamp_that_is_not_finite(bad):
    """Checked before any row goes in, so the refused chunk leaves the stream as it was."""
    ws = betula_cluster.WindowStream(frame_width=1.0)
    ws.partial_fit(np.zeros((1, 2)), 0.0)
    with pytest.raises(ValueError, match="times must be finite; row 1"):
        ws.partial_fit(np.ones((2, 2)), np.array([0.5, bad]))
    ws.close_frame()
    assert [s[2] for s in ws.frame_spans()] == [1.0]


def test_summary_mmd_of_a_float32_model_matches_its_float64_twin():
    """The statistic is the small difference of three sums near 1, the last of M² terms. Summed in
    float32 the rounding outgrew the difference: a float32 model read 0.0 or 8.4e-2 where the same
    data in float64 read about 4e-3."""
    rng = np.random.default_rng(0)
    centres = rng.normal(scale=6.0, size=(4, 8))
    x = centres[rng.integers(0, 4, 2000)] + rng.normal(size=(2000, 8))
    got = {}
    for dtype in (np.float64, np.float32):
        est = betula_cluster.Betula(n_clusters=4, max_leaves=200, seed=0).fit(x.astype(dtype))
        got[dtype] = est.summary_mmd(x.astype(dtype), bandwidth=4.0)
    assert got[np.float64] > 1e-3
    assert abs(got[np.float32] - got[np.float64]) <= 1e-2 * got[np.float64], got


def test_a_csr_matrix_with_duplicate_entries_is_read_as_scipy_reads_it():
    """scipy sums a repeated (row, column) entry; the engine read each stored entry in turn, so the
    last won and the fit saw another matrix than ``X.toarray()``: ARI 0.096 against it."""
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(0)
    data, indices, indptr = [], [], [0]
    for i in range(300):
        # Column 0 holds 3.1 on two rows of three: once as 3.0 + 0.1 stored twice, once as 3.1.
        head = [[(0, 3.0), (0, 0.1)], [(0, 3.1)], [(0, 0.1)]][i % 3]
        tail = [
            (int(c), float(rng.normal(0, 0.01))) for c in rng.choice(range(2, 12), 3, replace=False)
        ]
        for c, v in head + tail:
            indices.append(c)
            data.append(v)
        indptr.append(len(indices))
    x = sp.csr_matrix((np.array(data), np.array(indices), np.array(indptr)), shape=(300, 12))
    assert not x.has_canonical_format
    canonical = x.copy()
    canonical.sum_duplicates()
    est = betula_cluster.Betula(n_clusters=2, method="kmeans", max_leaves=100, seed=0)
    np.testing.assert_array_equal(est.fit_predict(x), est.fit_predict(canonical))
    one_shot = betula_cluster.fit_predict_sparse(x, n_clusters=2, seed=0)
    np.testing.assert_array_equal(
        one_shot, betula_cluster.fit_predict_sparse(canonical, n_clusters=2, seed=0)
    )
    assert not x.has_canonical_format, "the caller's matrix is left as it was"
