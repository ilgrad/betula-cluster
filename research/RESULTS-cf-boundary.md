# What a cluster feature can and cannot answer (measured)

> The formal boundary of the summary every head in this library reads. Reproduce with
> `uv run --no-sync --with scikit-learn python research/cf_boundary.py` — the script recomputes
> each claim below from a second, independently written arithmetic rather than calling the crate.

Deep Sets (Zaheer et al., NeurIPS 2017) says a permutation-invariant set function has the form
`f(X) = φ(Σ_u ψ(x_u))`, and Wagstaff et al. (ICML 2019) study what such a representation can reach.
A cluster feature **is** that sum: `ψ(x) = (1, x, ‖x‖²)` for the spherical model, `(1, x, x∘x)` for
diagonal, `(1, x, xxᵀ)` for full, `(1, x, sketch)` for FD. `ClusterFeature::merge`
(`src/feature.rs`) is the `Σ`, `push` is `ψ` followed by it, and every Phase-3 head is a `φ`.

That framing replaces "the summary loses something" with four answerable questions. All four are
settled here, and none of the answers is asymptotic.

## (a) Exact — the degree-≤ 2 objectives

The moment map `X ↦ (W, Σ w x, Σ w xxᵀ)` is far from injective, but it is **sufficient** for every
objective that is a permutation-invariant polynomial of degree ≤ 2 in the points. One expansion
covers the whole shipped list, because each is built from `Σ w‖x − c‖²` for a `c` that is itself an
affine function of the moments:

    Σ_{x ∈ cl} w‖x − c‖²  =  Σ_{leaves l ⊆ cl} ( S_l + w_l‖μ_l − c‖² )

with `S_l = Σ w‖x − μ_l‖²` the leaf SSD (`ClusterFeature::ssd`). Given the leaf features and an
assignment of *whole leaves* to clusters, the right-hand side is exact.

| objective | exact from the summary? | why |
|---|---|---|
| WCSS / `k`-means potential | yes | the identity above with `c` the cluster centroid |
| Ward merge cost | yes | `(w_a w_b / (w_a + w_b))‖μ_a − μ_b‖²`, moments only |
| Calinski–Harabasz | yes | between and within are both WCSS-shaped |
| Davies–Bouldin, RMS radius | yes | radius `√(S_cl / w_cl)`, centroid distance from means |
| Bregman `D4_φ` | yes, **if `Σ w φ(x)` is carried** | `Σ w D_φ(x, μ) = Σ w φ(x) − W φ(μ)`; the gradient term vanishes at the mean |
| GMM log-likelihood | yes | the E-step's sufficient statistics *are* the moments |
| exact silhouette | **no** | needs pairwise distances; unbounded degree |
| single-linkage dendrogram | **no** | `min` over pairs is not a polynomial |
| DBSCAN labelling | **no** | same |

Checked rather than asserted — 400 points in 3-D, 20 leaves, 4 clusters, each index computed from
the raw points and from `(w, μ, S)` per leaf:

| index | from points | from summary | relative |
|---|---:|---:|---:|
| WCSS | 1198.2888719871 | 1198.2888719871 | 0 |
| Ward (first merge) | 0.2051955950 | 0.2051955950 | 1.8e-15 |
| Calinski–Harabasz | 1.1911439030 | 1.1911439030 | 1.9e-16 |
| Davies–Bouldin | 37.4571743863 | 37.4571743863 | 7.6e-16 |

`validity::medoid_silhouette` (`src/validity.rs`) is therefore an approximation **by construction**,
not by implementation choice — which is the honest way to state the caveat it carries, and the
reason it exists at all: the exact silhouette is not reachable from any feature in the family.

## (b) Impossible — an exact counterexample, not a coarseness argument

The strong form of the negative statement is not "the cheap feature is too coarse" but "**no**
feature in the family can tell these apart". Two four-point sets on the `x`-axis:

    A = { −3, −1, 2, 2 }        B = { −3, 0, 0, 3 }

Weight 4, mean 0, scatter `[[18, 0], [0, 0]]` — equal **exactly in binary floating point**, so the
spherical, diagonal and full features and the FD sketch of `A` and `B` are the same object. Integer
coordinates are deliberate: nothing here rests on a tolerance.

What differs:

| | A | B |
|---|---|---|
| single-linkage merge heights | 0, 2, 3 | 0, 3, 3 |
| distinct pairwise distances | 0, 2, 3, 5 | 0, 3, 6 |
| DBSCAN, `eps = 2`, `minPts = 2` | 2 clusters, 0 noise | 1 cluster, 2 noise |

The pair was found by exhaustive search over integer multisets, not by hand: at `n = 4` with
coordinates in `[−3, 3]` there are **24** such twin pairs, at `n = 5` in `[−2, 2]` **22**, at
`n = 6` **60**. Two more, for a test that wants a second shape: `(−2, −1, 1, 1, 1)` against
`(−2, 0, 0, 0, 2)`, and `(−2, 0, 0, 0, 1, 1)` against `(−1, −1, −1, 1, 1, 1)`.

So a density head or a single-linkage head reading the summary is answering a question the summary
does not contain the information for, and the failure is not a limit — it is four points. Pinned in
the suite as `feature::tests::two_point_sets_can_share_a_feature_and_not_a_geometry`, which asserts
both halves: that the features agree across all models, and that the geometry does not.

### The count, by two engines, and what higher moments buy

The counts above were recounted on 2026-12-04 by two engines that share no code, GAP
(`cf_twins.g`) and PARI/GP (`cf_twins.gp`). A *twin pair of degree q* is two multisets of `n`
integers with equal power sums `p_1 … p_q` and different multisets of pairwise gaps. The shipped
feature keeps `p_0 … p_2` per coordinate, so it is degree 2. Both engines agree on every count:

| degree kept | n = 4 | n = 5 | n = 6 | coordinates |
|---|---|---|---|---|
| 2 (shipped) | 24 | — | — | `[−3, 3]` |
| 2 (shipped) | — | 22 | 60 | `[−2, 2]` |
| 2 (shipped) | 677 | 8 801 | 68 694 | `[−6, 6]` |
| 3 | 11 | 145 | 1 116 | `[−6, 6]` |
| 4 | 0 | 0 | 0 | `[−6, 6]` |
| 4 | — | — | 21 | `[−9, 9]` |
| 5 | — | — | 3 | `[−9, 9]` |

One degree-5 pair is `{−7, −7, 0, 0, 7, 7}` against `{−8, −5, −3, 3, 5, 8}`: power sums 1–5 equal,
degree 6 not. No degree closes the blind spot. Split `0 … 2^(q+1) − 1` by the parity of the binary
digit sum (Prouhet): the halves have equal power sums to degree `q` and differ at `q + 1`, checked
for `q = 1 … 12`. For odd `q` their gaps differ (checked for `q = 1 … 9`); for even `q` the halves
are mirror images, so the twin of an even degree is the next odd split. A twin exists for every
finite set of moments; higher moments only push it to larger sets and wider ranges.

They are not cheap either. A full degree-`q` moment tensor holds `binomial(d + q − 1, q)` numbers
per leaf: at `d = 384` that is 73 920 for degree 2 and 9 511 040 for degree 3.

Run: `timeout 900 gap -q -A --quitonbreak cf_twins.g` and `timeout 900 gp -q -f cf_twins.gp
</dev/null`, from this directory. The `gp` run prints stack-size warnings; they are not errors.

## (c) The cost — an identity for the exact objectives, a measured rate for the rest

For everything in the first table the usual deformation-stability *inequality* is not needed,
because the error has a closed form. When every leaf lies inside one cluster,

    WCSS_points = WCSS_summary + Σ_l S_l

exactly — residual `2.8e-14` on 60 random points in 3-D over six leaves and two clusters, and pinned
in the suite as `feature::tests::the_summary_costs_exactly_the_total_leaf_scatter`. `Σ_l S_l` is
precisely what BIRCH's absorption `threshold` and `max_leaves` control, so "quality vs `max_leaves`"
is not a heuristic curve but a **budget**: the summary costs exactly the total leaf scatter and
nothing else. (The shape of that curve is #60's Zador fit; this is why it has a shape at all.)

For an index that is *not* degree-≤ 2, mapping every point to its own leaf centroid is a feasible
transport plan, so

    W₂(data, summary)²  ≤  (1/W) Σ_l S_l  =  the weighted mean leaf variance

and any index that is `L`-Lipschitz in `W₂` inherits `|index(summary) − index(data)| ≤ L·rms`, with
`rms = √(Σ_l S_l / W)`. The medoid silhouette is not uniformly Lipschitz — it is a ratio — so `L`
is measured rather than derived. Same index, same partition, read once off the leaves and once off
the points underneath them:

| dataset | radius | leaves | rms leaf | sil(points) | sil(summary) | gap | gap/rms |
|---|---:|---:|---:|---:|---:|---:|---:|
| blobs2d | 2.00 | 21 | 1.0473 | 0.7870 | 0.9016 | 0.1146 | 0.109 |
| blobs2d | 1.50 | 32 | 0.8239 | 0.8481 | 0.9114 | 0.0633 | 0.077 |
| blobs2d | 1.00 | 65 | 0.5858 | 0.9207 | 0.9295 | 0.0088 | 0.015 |
| blobs2d | 0.70 | 104 | 0.4026 | 0.9273 | 0.9252 | 0.0021 | 0.005 |
| blobs2d | 0.40 | 247 | 0.2102 | 0.9026 | 0.9013 | 0.0013 | 0.006 |
| digits64 | 2.20 | 72 | 1.3975 | 0.2485 | 0.3795 | 0.1310 | 0.094 |
| digits64 | 1.90 | 158 | 1.2020 | 0.4135 | 0.4587 | 0.0452 | 0.038 |
| digits64 | 1.60 | 344 | 0.9753 | 0.3049 | 0.3634 | 0.0585 | 0.060 |
| digits64 | 1.30 | 723 | 0.6902 | 0.4340 | 0.4625 | 0.0285 | 0.041 |
| digits64 | 1.00 | 1324 | 0.3465 | 0.4242 | 0.4329 | 0.0086 | 0.025 |

`gap/rms ≤ 0.11` on every row of both datasets, and it falls as the budget grows: the gap closes
**faster** than `rms`, not merely proportionally. That is the empirical content of the bound — the
envelope holds with a small constant, and the constant is not being paid in full.

Two things this table does *not* say, and it matters:

- **`sil(points)` is not a quality curve.** The partition changes with the leaf budget (Lloyd runs
  on a different leaf set at every row), so it moves non-monotonically — `blobs2d` peaks at 104
  leaves and dips at 247. Only the *gap* is a statement about summarisation; the level is a
  statement about which partition that row happened to find.
- **`rms` is not free of the data.** It is in the units of the space, so `gap/rms` compares rows
  within a dataset, not across the two. `digits64` reaches a smaller `gap/rms` at a larger `rms`
  precisely because 64 dimensions put more of the leaf scatter in directions the index does not
  read — the same concentration effect recorded in the high-D notes.

## (d) The k-means cost — what the features can certify, and what they cannot

Leg (c) reads the k-means cost of a *whole-leaf* assignment exactly. A centroid head's centres are
then applied to the rows, and a leaf that straddles a Voronoi boundary pays less than its whole-leaf
price. So the question here is different: given centres `C`, what interval do the leaf features
certify for the true cost `Φ_X(C)` of the rows? Write `Φ_Q = Σ_i n_i·min_j ‖μ_i − c_j‖²` and
`S = Σ_i S_i`.

- **Upper bound.** `Φ_X ≤ U = Φ_Q + S`, with equality when no leaf straddles a boundary. It costs
  nothing.
- **Uniform bound.** The square root of the cost is a minimum of Euclidean norms of the stacked
  row-to-centre differences, so it is 1-Lipschitz in the rows. Moving every row onto its leaf mean
  moves them by `√S` in all. So `|√Φ_X − √Φ_Q| ≤ √S`, which gives `U − Φ_X ≤ 2√(S·Φ_X) + 2S`:
  half the constant `Coreset.summary_epsilon` used to return (`4√ρ + 4ρ`).
- **Tight lower bound.** The cost of one leaf is the squared Wasserstein distance from its rows to
  the best mixture of the centres. Gelbrich's bound then applies leaf by leaf:
  `cost_i / n_i ≥ min_p ‖w̄_p‖² + BW²(Σ_i, B(p))`, where `w_j = c_j − μ_i`, `w̄_p = Σ_j p_j w_j`,
  `B(p)` is the covariance of the centre mixture and `BW` is the Bures–Wasserstein distance. It is
  a convex program over the simplex in `k` variables. With less knowledge of `Σ_i` it weakens in
  closed form: the spherical feature gives `‖w̄_p‖² + (r − √tr B(p))²`, the diagonal one
  `‖w̄_p‖² + Σ_l (σ_l − √B_ll(p))²`. For two centres it is `A − D(√(t² + σ²) − t)`, Scarf's bound
  (`cf_certificate.mac`: every identity reduces to 0).

The solver is exponentiated gradient on the simplex, and the value it reports is certified: for a
convex `h`, `min h ≥ h(p) − (⟨∇h, p⟩ − min_j ∂_j h)` at any iterate. Each bound is asserted
against the true cost cell by cell. The cells are the Voronoi cells of the leaf means, so a cell's
moments and its true cost come from the same rows.

Eight `kmeans` fits at seed 0 (`cf_certificate_export.py`; 20 000 rows or all of them, the leaf
budget after the `/`). Two engines that share no code compute every number: numpy (leg (d) of
`cf_boundary.py`) and Julia (`cf_certificate.jl`). They agree to the digits shown. About 10 000
cells, **0 violations**:

| fit | d | cells | rows / cell | U / Φ_X | L / U spherical | L / U diagonal | L / U full |
|---|---:|---:|---:|---:|---:|---:|---:|
| blobs / 2000 | 2 | 1 840 | 10.9 | 1.0023 | 0.978 | 0.981 | 0.985 |
| blobs / 2000 | 20 | 1 827 | 10.9 | 1.0000 | 0.403 | 0.485 | 0.836 |
| news MiniLM / 2000 | 384 | 1 983 | 9.0 | 1.0102 | 0.509 | 0.552 | 0.941 |
| news MiniLM / 200 | 384 | 183 | 97.8 | 1.0062 | 0.380 | 0.421 | 0.918 |
| news MPNet / 2000 | 768 | 1 843 | 9.8 | 1.0105 | 0.492 | 0.537 | 0.949 |
| CIFAR-100 CLIP / 300, k = 100 | 1 280 | 281 | 213.5 | 1.0024 | 0.232 | 0.278 | 0.824 |
| MNIST / 2000 | 784 | 1 913 | 10.5 | 1.0132 | 0.569 | 0.706 | 0.936 |
| MNIST / 200 | 784 | 180 | 111.1 | 1.0239 | 0.429 | 0.552 | 0.891 |

Readings:

- The upper bound is within 2.4 % of the truth on every fit.
- The lower bound is limited by information, not by the proof. With the default diagonal feature
  the certified interval is 29–72 % wide in high dimension. Even a full covariance per leaf leaves
  5–18 %.
- The reason is the worst case a mean and a variance allow (`cf_gauss_loss.mac`, checked by
  definite integration). Against a Gaussian leaf, Scarf's worst case saves 1.25× as much at the
  bisector, 13.9× at 2σ and 212× at 3σ.
- The uniform bound used at most 1.4 % of its allowance on these fits, so `summary_epsilon` is a valid
  statement and a loose one. At 2 000 leaves in high dimension its value is above 1, which says
  nothing.

Run:

```bash
uv run --no-sync python research/cf_certificate_export.py news 2000 20 0 20000 <dir>/news-m2000
uv run --no-sync python research/cf_boundary.py <dir>/news-m2000 ...       # numpy engine
julia -t 8 --startup-file=no research/cf_certificate.jl <dir>/news-m2000 ...  # Julia engine
```

The exporter reads the bench caches in `~/scikit_learn_data/betula_bench`; `blobs<d>` needs none.
Without arguments `cf_boundary.py` runs leg (d) on two blob sets of its own leader leaves.

## What this settles

1. Reading `k`-means, Ward, CH, DB or a Gaussian likelihood off the summary is **not** an
   approximation, and the leaf budget is the exact error term when it is one.
2. Reading a single-linkage dendrogram, a DBSCAN labelling or an exact silhouette off the summary
   **cannot** be made exact by enriching the feature — the full model already fails on four points.
   The heads that do it (`hdbscan`, `dbstream`, `medoid_silhouette`) are approximations by
   construction, and their docs should say so rather than quantify a tolerance.
3. Between the two, the summarisation error is bounded by the mean leaf radius, with a constant
   measured at ≤ 0.11 for the medoid silhouette on the two datasets here.
4. For given centres the features certify the k-means cost of the rows from above within 2.4 %, and
   from below only as far as their second moments reach: 28–71 % of the upper bound with the
   diagonal feature in high dimension, 82–95 % with a full covariance.

Related, not duplicated: #55 (`mmd_fidelity`) measures the left-hand side of the `W₂` bound
directly; #56 (`mixture_w2`) measures it between two fitted models; #60 fits the Zador form to the
quality-vs-`max_leaves` curve whose *existence* is item 1 above.
