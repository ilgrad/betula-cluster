"""Fit one Betula k-means model and dump rows, leaves and centres as raw float64.

The input of leg (d) of `cf_boundary.py` and of `cf_certificate.jl`, its second engine.

usage: uv run --no-sync python research/cf_certificate_export.py \
           <dataset> <max_leaves> <k> <seed> <n_rows> <outdir> [key=value ...]
datasets: news (MiniLM 384), mpnet (768), cifar (CLIP 1280), arxiv (768), mnist (784 raw pixels),
blobs<d>
"""

import json
import os
import sys

import betula_cluster
import numpy as np

BENCH = os.path.expanduser("~/scikit_learn_data/betula_bench")


def load(name: str, n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if name == "news":
        z = np.load(f"{BENCH}/news_minilm.npz")
        x, y = z["X"], z["y"]
    elif name == "mpnet":
        z = np.load(f"{BENCH}/evoc_news-mpnet.npz")
        x, y = z["X"], z["y"]
    elif name == "cifar":
        z = np.load(f"{BENCH}/evoc_cifar100-clip.npz")
        x, y = z["X"], z["y"]
    elif name == "arxiv":
        z = np.load(f"{BENCH}/arxiv_1m.npz")
        x, y = z["X"], z["y"]
    elif name == "mnist":
        x = np.load(f"{BENCH}/mnist_784-X.npy")
        y = np.load(f"{BENCH}/mnist_784-y.npy", allow_pickle=True)
        y = np.asarray(y).astype(np.int64)
    elif name.startswith("blobs"):
        d = int(name[5:])
        k = 10
        centres = rng.normal(size=(k, d)) * 4.0
        y = rng.integers(0, k, size=n_rows)
        x = centres[y] + rng.normal(size=(n_rows, d))
    else:
        raise SystemExit(f"unknown dataset {name}")
    idx = rng.permutation(len(x))[:n_rows]
    return np.ascontiguousarray(x[idx], dtype=np.float64), y[idx]


def main() -> None:
    name, max_leaves, k, seed, n_rows, outdir = sys.argv[1:7]
    max_leaves, k, seed, n_rows = int(max_leaves), int(k), int(seed), int(n_rows)
    extra = {}
    for kv in sys.argv[7:]:
        key, value = kv.split("=", 1)
        extra[key] = json.loads(value)
    x, y = load(name, n_rows, seed)
    est = betula_cluster.Betula(
        n_clusters=k, max_leaves=max_leaves, method="kmeans", seed=seed, **extra
    ).fit(x)
    m = np.ascontiguousarray(est.microcluster_centers_, dtype=np.float64)
    w = np.ascontiguousarray(est.microcluster_weights_, dtype=np.float64)
    r = np.ascontiguousarray(est.microcluster_radii_, dtype=np.float64)
    c = np.ascontiguousarray(est.cluster_centers_, dtype=np.float64)
    os.makedirs(outdir, exist_ok=True)
    for arr, fn in ((x, "X"), (m, "M"), (w, "w"), (r, "r"), (c, "C")):
        arr.tofile(f"{outdir}/{fn}.f64")
    y.astype(np.int64).tofile(f"{outdir}/y.i64")
    # König–Huygens: the leaves must add up to the total scatter of the rows
    mu = x.mean(axis=0)
    total = float(((x - mu) ** 2).sum())
    within = float((w * r * r).sum())
    between = float((w * ((m - mu) ** 2).sum(axis=1)).sum())
    meta = {
        "dataset": name,
        "n": int(x.shape[0]),
        "d": int(x.shape[1]),
        "m": int(m.shape[0]),
        "k": int(c.shape[0]),
        "seed": seed,
        "max_leaves": max_leaves,
        "extra": extra,
        "version": betula_cluster.__version__,
        "total_scatter": total,
        "within_leaf_scatter": within,
        "between_leaf_scatter": between,
        "konig_huygens_residual": (within + between - total) / total,
        "weight_sum": float(w.sum()),
    }
    with open(f"{outdir}/meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
