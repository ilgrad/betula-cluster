//! Community detection on the CF-tree leaf microclusters (graph clustering) via the **Leiden**
//! algorithm (Traag, Waltman & van Eck 2019).
//!
//! Builds the shared self-tuning k-NN affinity graph over the leaf means (see [`crate::clustering::
//! graph`]) and optimizes a quality function over it with Leiden's three phases per level:
//!
//! 1. **local moving** — greedily move nodes between communities to raise the quality (as in Louvain);
//! 2. **refinement** — inside each community, rebuild sub-communities by merging singletons *along
//!    edges*, so every sub-community is connected by construction (this is the fix Leiden adds over
//!    Louvain, which can leave communities internally disconnected or badly connected);
//! 3. **aggregation** — collapse each refined sub-community to a super-node and seed the next level
//!    from the pre-refinement partition, which lets Leiden re-split and reach higher quality.
//!
//! It **discovers the community count** — no `k`. Two quality functions: **modularity** (γ = 1 is the
//! Newman-Girvan default; the resolution `γ` trades community count against size but has a resolution
//! limit) and **CPM** (Constant Potts Model — resolution-limit-free, but `γ` is an absolute density
//! threshold on the edge-weight scale). Pure Rust, no eigensolver.

use crate::assign::AssignPlan;
use crate::clustering::graph::{
    knn_affinity, knn_affinity_geo, knn_affinity_geo_approx, knn_degree, log_covariances,
    tangent_bases,
};
use crate::clustering::rng::SplitMix64;
use crate::feature::ClusterFeature;
use crate::kernels::sq_euclidean;
use crate::types::Real;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

/// Quality function optimized by [`leiden`].
#[derive(Clone, Copy)]
pub enum Objective {
    /// Newman-Girvan modularity with resolution `γ` (has a resolution limit).
    Modularity,
    /// Constant Potts Model with resolution `γ` (resolution-limit-free; `γ` is a density threshold).
    Cpm,
}

/// What a leaf is in the graph Leiden partitions and the spectral head cuts.
///
/// A leaf summarises `n_i` points, and the leaves of one tree are very unequal in mass. With
/// [`LeafGraph::Unit`] every leaf is one node of size 1 joined by its affinity `w_ij`, so the
/// objective is not that of any point graph: a singleton leaf counts as much as a leaf of a
/// thousand points. [`LeafGraph::Mass`] partitions the quotient of the point graph instead
/// (Traag, Waltman & van Eck 2019, App. A): each pair of points across two leaves carries their
/// leaves' affinity, so the edge is `n_i·n_j·w_ij`, and the node size is `n_i`, which is the point
/// count the CPM null model charges for. The within-leaf edges are left out: the kernel inside a
/// leaf needs a spread the leaf means do not set, and the two forms that model it measured worse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LeafGraph {
    /// One node of size 1 per leaf, joined by the leaf-mean affinity — the graph of 1.x.
    #[default]
    Unit,
    /// The point graph's quotient over the leaves: edges `n_i·n_j·w_ij`, node size `n_i`.
    Mass,
}

/// Result of a community-detection run: one community label per input microcluster.
pub struct Community {
    /// Community index per input feature.
    pub labels: Vec<usize>,
}

/// A weighted undirected working graph. `adj` holds only inter-node (external) edges; internal edges
/// created by aggregation are folded into `degree` / `size` (a super-node inherits the sums of its
/// members), so `2m` and the node-count total are invariant across levels.
struct Graph {
    adj: Vec<Vec<(usize, f64)>>,
    degree: Vec<f64>, // weighted degree — modularity null model
    size: Vec<f64>,   // node count — CPM null model
    two_m: f64,
}

impl Graph {
    fn from_adj(adj: Vec<Vec<(usize, f64)>>) -> Self {
        let size = vec![1.0; adj.len()];
        Self::from_adj_sized(adj, size)
    }

    fn from_adj_sized(adj: Vec<Vec<(usize, f64)>>, size: Vec<f64>) -> Self {
        let degree: Vec<f64> = adj
            .iter()
            .map(|r| r.iter().map(|&(_, w)| w).sum())
            .collect();
        let two_m = degree.iter().sum();
        Self {
            adj,
            degree,
            size,
            two_m,
        }
    }
    fn len(&self) -> usize {
        self.adj.len()
    }
}

/// Cast an `m × d × d` (or `m × d × r`) tensor to `f64` for the affinity graph.
fn to_f64_tensors<R: Real>(t: Vec<Vec<Vec<R>>>) -> Vec<Vec<Vec<f64>>> {
    t.into_iter()
        .map(|m| {
            m.into_iter()
                .map(|row| row.into_iter().map(|x| x.to_f64().unwrap()).collect())
                .collect()
        })
        .collect()
}

/// Leiden community detection on the leaf microclusters. `resolution` is `γ`; `k` is not used.
/// `cov_weight > 0` adds a log-Euclidean **covariance/shape** term and `tangent_weight > 0` a
/// Grassmann **tangent-subspace** term (rank `tangent_rank`) to the microcluster affinity, so
/// communities agree in centroid, shape, and manifold orientation (GeoBETULA; best with
/// `feature="full"`). Both `0` reproduce the plain centroid affinity.
///
/// One Leiden pass. [`leiden_iterated`] repeats it, and its `max_passes = 1` is this function.
#[allow(clippy::too_many_arguments)]
pub fn leiden<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    resolution: f64,
    objective: Objective,
    seed: u64,
    cov_weight: f64,
    tangent_weight: f64,
    tangent_rank: usize,
) -> Community {
    leiden_iterated(
        features,
        resolution,
        objective,
        seed,
        cov_weight,
        tangent_weight,
        tangent_rank,
        1,
    )
}

/// [`leiden`] repeated: every pass after the first starts its first local move from the previous
/// pass's partition instead of from singletons, as igraph's `n_iterations` does. It stops after
/// `max_passes` passes, or earlier at the first pass that returns the partition it was given;
/// `0` is read as `1`. Pass `p` runs on its own seed, derived from `seed` and `p`, and the first
/// pass uses `seed` itself, so `max_passes = 1` returns exactly what [`leiden`] returns.
///
/// One pass stops at a local optimum of its last aggregate graph; Leiden's guarantees (Traag,
/// Waltman & van Eck 2019) are about the iterated algorithm. On the three-community stochastic
/// block model at four times the detection threshold, a second pass lifts the ARI from about 0.6
/// to about 0.9 (see `docs/MATH.md`). The work is linear in the passes run.
#[allow(clippy::too_many_arguments)]
pub fn leiden_iterated<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    resolution: f64,
    objective: Objective,
    seed: u64,
    cov_weight: f64,
    tangent_weight: f64,
    tangent_rank: usize,
    max_passes: usize,
) -> Community {
    leiden_on(
        features,
        resolution,
        objective,
        seed,
        cov_weight,
        tangent_weight,
        tangent_rank,
        max_passes,
        LeafGraph::Unit,
    )
}

/// [`leiden_iterated`] on the leaf graph `graph` names. [`LeafGraph::Unit`] is
/// [`leiden_iterated`] itself, bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn leiden_on<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    resolution: f64,
    objective: Objective,
    seed: u64,
    cov_weight: f64,
    tangent_weight: f64,
    tangent_rank: usize,
    max_passes: usize,
    graph: LeafGraph,
) -> Community {
    leiden_on_degree(
        features,
        Gamma::Fixed(resolution),
        objective,
        seed,
        cov_weight,
        tangent_weight,
        tangent_rank,
        max_passes,
        graph,
        0,
    )
}

/// The resolution the Leiden head runs at: as given, the one found for a requested number of
/// communities ([`for_k`]), or, on the rows graph, the one chosen without a count
/// ([`stable_rows`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Gamma {
    Fixed(f64),
    /// `k` communities, each holding at least [`COUNTED_SHARE`] of the mass.
    ForK(usize),
    /// No count: `γ = 1`, unless the graph is a mesh that `γ = 1` cuts differently on every seed.
    Stable,
}

/// Share of the total mass a community must hold to count toward a requested number of
/// communities. Modularity at a resolution high enough for `k` large communities also leaves
/// small ones, a handful of leaves each; counting those would stop the search short of `k`.
const COUNTED_SHARE: f64 = 0.005;

/// Communities of `labels` holding at least [`COUNTED_SHARE`] of `mass`.
fn counted_communities(labels: &[usize], mass: &[f64]) -> usize {
    let mut held = vec![0.0; labels.iter().max().map_or(0, |&l| l + 1)];
    for (&l, &w) in labels.iter().zip(mass) {
        held[l] += w;
    }
    let floor = COUNTED_SHARE * mass.iter().sum::<f64>();
    held.iter().filter(|&&h| h >= floor).count()
}

/// Communities of `labels` of any size.
fn distinct_communities(labels: &[usize]) -> usize {
    let mut seen = vec![false; labels.iter().max().map_or(0, |&l| l + 1)];
    labels.iter().for_each(|&l| seen[l] = true);
    seen.iter().filter(|&&s| s).count()
}

/// The partition `run(γ)` returns at the resolution whose [`counted_communities`] is `k`, and that
/// resolution, found by bisection on `log γ` over `[1e-4, 1]`, the upper end raised fourfold up to
/// 64 while it gives fewer than `k`. The count is not monotone in `γ`, so the search is bounded at
/// 14 halvings. Short of `k` exactly it returns the partition with the fewest counted communities
/// above `k`, which [`to_k`] merges down. When no resolution reached `k` counted communities, a
/// partition with `k` or more of any size comes next — [`to_k`] counts the heaviest of the small
/// ones up to `k` — and only when none has that many does it return the one that came nearest
/// from below. The first found wins a tie.
///
/// Without the middle rank the search kept the most counted communities below `k`, and asked for
/// 150 on a rows graph it returned 124 while 13 of its 18 partitions held 150 or more.
fn for_k(k: usize, mass: &[f64], run: impl Fn(f64) -> Vec<usize>) -> (Vec<usize>, f64) {
    // Over `k` ranks before under it, a partition `to_k` can still bring to `k` before one it
    // cannot, nearer before farther.
    let rank = |labels: &[usize]| {
        let got = counted_communities(labels, mass);
        (got < k, distinct_communities(labels) < k, got.abs_diff(k))
    };
    let (mut lo, mut hi) = (1e-4_f64, 1.0_f64);
    let mut labels = run(hi);
    while counted_communities(&labels, mass) < k && hi < 64.0 {
        hi *= 4.0;
        labels = run(hi);
    }
    let mut best = (rank(&labels), labels, hi);
    for _ in 0..14 {
        if best.0 == (false, false, 0) {
            break;
        }
        let mid = (lo * hi).sqrt();
        let labels = run(mid);
        let got = counted_communities(&labels, mass);
        let r = rank(&labels);
        if r < best.0 {
            best = (r, labels, mid);
        }
        if got < k {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (best.1, best.2)
}

/// Seeds [`stable_rows`] partitions the graph with at each resolution it reads: the caller's seed
/// and the next four.
const STABLE_PROBES: usize = 5;

/// [`two_hop_growth`] below which the rows graph is read as a mesh. Measured over five row orders:
/// 2.2–3.3 on two-dimensional fixtures, 4.0 on covtype, 5.2–5.8 on digits, 9–10 on 20-dimensional
/// blobs, 18–23 on MNIST, 45–53 on CLIP image embeddings and 68–82 on sentence embeddings. The
/// constant sits midway (in ratio) between the planar fixtures and MNIST, the first set a lowered
/// resolution would cost.
const MESH_GROWTH: f64 = 8.0;

/// Mean pairwise ARI of the `γ = 1` partitions at or above which `γ = 1` is kept on a mesh too.
/// Measured: at most 0.87 where the `γ = 1` cut is arbitrary (noisy rings), at least 0.97 on
/// planar fixtures of 20 and 50 compact blobs, where it is not; midway.
const STABLE_AT_ONE: f64 = 0.92;

/// How far below the best-agreeing cut a finer one may agree and still be chosen.
const STABLE_SLACK: f64 = 0.05;

/// Resolutions searched below 1: `2^(−j/2)` for `j = 1 ..= STABLE_STEPS`, 0.71 down to 0.0078.
const STABLE_STEPS: u32 = 14;

/// The partition at the resolution [`Gamma::Stable`] chooses, from `run(γ, seed)`.
///
/// Modularity at `γ = 1` cuts a low-dimensional continuum into pieces whose borders no data
/// supports, and another seed draws other borders. Two readings decide whether that happened. The
/// graph is a mesh when few leaves lie two hops away against one ([`two_hop_growth`] below
/// [`MESH_GROWTH`]); and the `γ = 1` cut is arbitrary when [`STABLE_PROBES`] seeds disagree on it
/// (mean pairwise [`weighted_ari`] below [`STABLE_AT_ONE`]). Only then is `γ` lowered: to the
/// largest resolution below 1 whose partitions agree within [`STABLE_SLACK`] of the best-agreeing
/// cut into two or more communities (by the median [`counted_communities`] of its seeds).
/// Everything else returns the `γ = 1` partition at `seed`, the labels of a fixed `γ = 1`.
///
/// Each partition is a pure function of `(γ, seed)`, so running them in parallel leaves the answer
/// independent of the pool size.
fn stable_rows(
    adj: &[Vec<(usize, f64)>],
    mass: &[f64],
    seed: u64,
    run: impl Fn(f64, u64) -> Vec<usize> + Sync,
) -> Vec<usize> {
    if two_hop_growth(adj) >= MESH_GROWTH {
        return run(1.0, seed);
    }
    let probes = |gammas: &[f64]| -> Vec<Vec<usize>> {
        let jobs: Vec<(f64, u64)> = gammas
            .iter()
            .flat_map(|&g| (0..STABLE_PROBES as u64).map(move |j| (g, seed.wrapping_add(j))))
            .collect();
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            jobs.par_iter().map(|&(g, s)| run(g, s)).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            jobs.iter().map(|&(g, s)| run(g, s)).collect()
        }
    };
    let mut at_one = probes(&[1.0]);
    if agreement(&at_one, mass) >= STABLE_AT_ONE {
        return at_one.swap_remove(0);
    }
    let gammas: Vec<f64> = (1..=STABLE_STEPS)
        .map(|j| 0.5_f64.powf(f64::from(j) / 2.0))
        .collect();
    // Largest γ first, each with its seeds' agreement and the partition at `seed`.
    let mut cuts: Vec<(f64, &[usize])> = Vec::new();
    let below = probes(&gammas);
    for parts in below.chunks_exact(STABLE_PROBES) {
        let mut counts: Vec<usize> = parts.iter().map(|p| counted_communities(p, mass)).collect();
        counts.sort_unstable();
        if counts[STABLE_PROBES / 2] >= 2 {
            cuts.push((agreement(parts, mass), &parts[0]));
        }
    }
    let Some(top) = cuts.iter().map(|c| c.0).max_by(f64::total_cmp) else {
        return at_one.swap_remove(0);
    };
    cuts.iter()
        .find(|c| c.0 >= top - STABLE_SLACK)
        .map(|c| c.1.to_vec())
        .expect("the best-agreeing cut is within the slack of itself")
}

/// Mean over the leaves with an edge of `|B₂(i)| / |B₁(i)|`: `B₁` is the leaf and its neighbours,
/// `B₂` adds their neighbours. An edge counts whatever its weight. Neighbours of a neighbour are
/// mostly shared on a mesh of a low-dimensional continuum, and mostly new on a graph of
/// high-dimensional data.
fn two_hop_growth(adj: &[Vec<(usize, f64)>]) -> f64 {
    let mut stamp = vec![usize::MAX; adj.len()];
    let (mut sum, mut named) = (0.0, 0usize);
    for (i, row) in adj.iter().enumerate() {
        if row.is_empty() {
            continue;
        }
        let mut reached = 0usize;
        for j in std::iter::once(i).chain(row.iter().map(|&(j, _)| j)) {
            for k in std::iter::once(j).chain(adj[j].iter().map(|&(k, _)| k)) {
                if stamp[k] != i {
                    stamp[k] = i;
                    reached += 1;
                }
            }
        }
        sum += reached as f64 / (row.len() + 1) as f64;
        named += 1;
    }
    if named == 0 { 0.0 } else { sum / named as f64 }
}

/// Mean [`weighted_ari`] over every pair of `parts`.
fn agreement(parts: &[Vec<usize>], mass: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut pairs = 0usize;
    for (x, a) in parts.iter().enumerate() {
        for b in &parts[x + 1..] {
            sum += weighted_ari(a, b, mass);
            pairs += 1;
        }
    }
    sum / pairs.max(1) as f64
}

/// Adjusted Rand index of two partitions of the leaves, each leaf counting as `mass` rows, so it
/// is the index of the row partitions the two leaf partitions induce. Leaves of no mass are left
/// out. The contingency table is summed in key order, so the value does not depend on a hash.
fn weighted_ari(a: &[usize], b: &[usize], mass: &[f64]) -> f64 {
    let pair = |x: f64| 0.5 * x * (x - 1.0);
    let mut joint: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut rows_a: BTreeMap<usize, f64> = BTreeMap::new();
    let mut rows_b: BTreeMap<usize, f64> = BTreeMap::new();
    let mut n = 0.0;
    for ((&x, &y), &w) in a.iter().zip(b).zip(mass) {
        if w > 0.0 {
            *joint.entry((x, y)).or_insert(0.0) += w;
            *rows_a.entry(x).or_insert(0.0) += w;
            *rows_b.entry(y).or_insert(0.0) += w;
            n += w;
        }
    }
    if n <= 1.0 {
        return 1.0;
    }
    let index: f64 = joint.values().map(|&v| pair(v)).sum();
    let sa: f64 = rows_a.values().map(|&v| pair(v)).sum();
    let sb: f64 = rows_b.values().map(|&v| pair(v)).sum();
    let expected = sa * sb / pair(n);
    let most = 0.5 * (sa + sb);
    if most == expected {
        1.0
    } else {
        (index - expected) / (most - expected)
    }
}

/// Squared Euclidean distance between two centroids.
fn centroid_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// The candidate whose centroid is nearest `from`'s, the lower index on a tie.
fn nearest_centroid(from: usize, among: impl Iterator<Item = usize>, cent: &[Vec<f64>]) -> usize {
    among
        .map(|c| (centroid_gap(&cent[from], &cent[c]), c))
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, c)| c)
        .expect("a candidate community exists")
}

/// Mass-weighted centroid of a community from its weighted coordinate sum.
fn centroid_of(sum: &[f64], held: f64) -> Vec<f64> {
    sum.iter()
        .map(|&s| s / held.max(f64::MIN_POSITIVE))
        .collect()
}

/// `labels` brought to `k` communities on the graph `adj` whose modularity at `gamma` Leiden
/// optimised. When fewer than `k` hold [`COUNTED_SHARE`] of `mass`, the heaviest of the others are
/// counted with them up to `k`. Every community not counted joins the counted one it shares the
/// most edge weight with. While more than `k` remain, the two sharing an edge whose merge loses
/// the least modularity are merged; when no two remaining communities share an edge, the two whose
/// merge adds the least within-community sum of squares (Ward's criterion on the mass-weighted
/// centroids). Fewer than `k` come back only when the partition holds fewer than `k` communities
/// of any size. Labels are numbered in first-seen order.
///
/// A small community with no edge to a counted one, or tied between two, joins the nearest by
/// centroid. Every tie goes to the lower community index, so the result depends on the partition
/// alone, not on an iteration order.
fn to_k<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    adj: &[Vec<(usize, f64)>],
    gamma: f64,
    mass: &[f64],
    labels: Vec<usize>,
    k: usize,
) -> Vec<usize> {
    let nc = labels.iter().max().map_or(0, |&l| l + 1);
    let dim = features.first().map_or(0, |f| f.mean().len());
    let mut held = vec![0.0; nc];
    let mut sum = vec![vec![0.0_f64; dim]; nc];
    for ((&l, &w), f) in labels.iter().zip(mass).zip(features) {
        held[l] += w;
        for (s, &x) in sum[l].iter_mut().zip(f.mean()) {
            *s += w * x.to_f64().unwrap_or(0.0);
        }
    }
    let floor = COUNTED_SHARE * mass.iter().sum::<f64>();
    let mut counted: Vec<bool> = held.iter().map(|&h| h >= floor).collect();
    let short = k
        .max(1)
        .saturating_sub(counted.iter().filter(|&&c| c).count());
    if short > 0 {
        // Fewer than `k` pass the floor: the heaviest of the rest are kept up to `k`.
        let mut rest: Vec<usize> = (0..nc).filter(|&c| !counted[c]).collect();
        rest.sort_by(|&a, &b| held[b].total_cmp(&held[a]).then(a.cmp(&b)));
        for &c in rest.iter().take(short) {
            counted[c] = true;
        }
    }
    let cent: Vec<Vec<f64>> = (0..nc).map(|c| centroid_of(&sum[c], held[c])).collect();

    // Every small community joins a counted one, all against the same partition.
    let mut shared: Vec<HashMap<usize, f64>> = vec![HashMap::new(); nc];
    for (i, row) in adj.iter().enumerate() {
        if counted[labels[i]] {
            continue;
        }
        for &(j, w) in row {
            if counted[labels[j]] {
                *shared[labels[i]].entry(labels[j]).or_insert(0.0) += w;
            }
        }
    }
    let mut root: Vec<usize> = (0..nc).collect();
    for c in (0..nc).filter(|&c| !counted[c]) {
        let top = shared[c].values().copied().fold(0.0_f64, f64::max);
        let tied =
            (0..nc).filter(|&t| counted[t] && (top <= 0.0 || shared[c].get(&t) == Some(&top)));
        root[c] = nearest_centroid(c, tied, &cent);
    }

    // The counted communities, merged down to `k`.
    let alive: Vec<usize> = (0..nc).filter(|&c| counted[c]).collect();
    let mut slot = vec![usize::MAX; nc];
    for (s, &c) in alive.iter().enumerate() {
        slot[c] = s;
    }
    let of = |l: usize| slot[root[l]];
    let na = alive.len();
    let degree: Vec<f64> = adj
        .iter()
        .map(|r| r.iter().map(|&(_, w)| w).sum())
        .collect();
    let two_m: f64 = degree.iter().sum();
    let mut w = vec![vec![0.0_f64; na]; na];
    let mut deg = vec![0.0_f64; na];
    let mut wt = vec![0.0_f64; na];
    let mut sums = vec![vec![0.0_f64; dim]; na];
    for (i, row) in adj.iter().enumerate() {
        let a = of(labels[i]);
        deg[a] += degree[i];
        for &(j, x) in row {
            let b = of(labels[j]);
            if a != b {
                w[a][b] += x;
            }
        }
    }
    for c in 0..nc {
        let s = of(c);
        wt[s] += held[c];
        for (t, &x) in sums[s].iter_mut().zip(&sum[c]) {
            *t += x;
        }
    }
    let mut live = vec![true; na];
    let mut into: Vec<usize> = (0..na).collect();
    let mut cent: Vec<Vec<f64>> = (0..na).map(|s| centroid_of(&sums[s], wt[s])).collect();
    let mut gap: Vec<Vec<f64>> = (0..na)
        .map(|a| (0..na).map(|b| centroid_gap(&cent[a], &cent[b])).collect())
        .collect();
    for _ in k..na {
        let mut best: Option<(f64, usize, usize)> = None;
        for a in (0..na).filter(|&a| live[a]) {
            for b in (a + 1..na).filter(|&b| live[b]) {
                let between = 0.5 * (w[a][b] + w[b][a]);
                if between <= 0.0 {
                    continue;
                }
                // Modularity change of the merge, times `2m / 2`.
                let gain = between - gamma * deg[a] * deg[b] / two_m;
                if best.is_none_or(|(g, _, _)| gain > g) {
                    best = Some((gain, a, b));
                }
            }
        }
        let (a, b) = match best {
            Some((_, a, b)) => (a, b),
            // No two share an edge: Ward's criterion, the merge that adds the least
            // within-community sum of squares.
            None => {
                let mut ward: Option<(f64, usize, usize)> = None;
                for a in (0..na).filter(|&a| live[a]) {
                    for b in (a + 1..na).filter(|&b| live[b]) {
                        let cost = wt[a] * wt[b] / (wt[a] + wt[b]) * gap[a][b];
                        if ward.is_none_or(|(c, _, _)| cost < c) {
                            ward = Some((cost, a, b));
                        }
                    }
                }
                let (_, a, b) = ward.expect("more than k communities are live");
                (a, b)
            }
        };
        live[b] = false;
        into[b] = a;
        for c in 0..na {
            w[a][c] += w[b][c];
            w[c][a] += w[c][b];
        }
        w[a][a] = 0.0;
        deg[a] += deg[b];
        wt[a] += wt[b];
        let moved = std::mem::take(&mut sums[b]);
        for (t, x) in sums[a].iter_mut().zip(moved) {
            *t += x;
        }
        cent[a] = centroid_of(&sums[a], wt[a]);
        for c in (0..na).filter(|&c| live[c] && c != a) {
            let g = centroid_gap(&cent[a], &cent[c]);
            gap[a][c] = g;
            gap[c][a] = g;
        }
    }
    let find = |mut s: usize| {
        while into[s] != s {
            s = into[s];
        }
        s
    };
    let mut fresh: HashMap<usize, usize> = HashMap::new();
    labels
        .iter()
        .map(|&l| {
            let next = fresh.len();
            *fresh.entry(find(of(l))).or_insert(next)
        })
        .collect()
}

/// [`leiden_on`] with the leaf graph's neighbour lists found by the bounded-degree beam-search
/// index when `degree > 0`, at `degree` neighbours or the exact graph's own count, whichever is
/// larger. `0` is the exact graph and [`leiden_on`] itself.
///
/// The exact graph evaluates every pair of leaves: `O(m²·d)` work, though it holds only each
/// leaf's nearest few. The index takes `O(m·log m)` distance evaluations and builds the
/// graph the spectral head switches to past 2 048 leaves. A beam search can miss a true neighbour,
/// so the partition moves; that is why it is asked for, not switched on by size.
#[allow(clippy::too_many_arguments)]
pub(crate) fn leiden_on_degree<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    resolution: Gamma,
    objective: Objective,
    seed: u64,
    cov_weight: f64,
    tangent_weight: f64,
    tangent_rank: usize,
    max_passes: usize,
    graph: LeafGraph,
    degree: usize,
) -> Community {
    let n = features.len();
    if n <= 1 {
        return Community { labels: vec![0; n] };
    }
    let index = (degree > 0).then(|| (degree.max(knn_degree(n)), seed));
    let mut base = affinity(features, cov_weight, tangent_weight, tangent_rank, index);
    let sizes = match graph {
        LeafGraph::Unit => None,
        LeafGraph::Mass => {
            let mass = leaf_mass(features);
            mass_quotient(&mut base, &mass);
            Some(mass)
        }
    };
    let run = |gamma: f64| {
        detect_passes_sized(&base, sizes.as_deref(), gamma, objective, seed, max_passes).0
    };
    let labels = match resolution {
        Gamma::Fixed(gamma) => run(gamma),
        Gamma::ForK(k) => {
            let mass = leaf_mass(features);
            let (labels, gamma) = for_k(k, &mass, run);
            to_k(features, &base, gamma, &mass, labels, k)
        }
        // Its constants were measured on the rows graph only.
        Gamma::Stable => unreachable!("resolution='stable' is refused off the rows graph"),
    };
    Community { labels }
}

fn leaf_mass<R: Real, C: ClusterFeature<R>>(features: &[C]) -> Vec<f64> {
    features
        .iter()
        .map(|f| f.weight().to_f64().unwrap_or(0.0))
        .collect()
}

/// Leaves each row names in the rows graph. Of 3, 5 and 8, five was the one that gained on every
/// real fixture (digits, MNIST raw and standardised, news, covtype within 0.01) under the QL-1
/// protocol; it loses to the mass graph on well-separated blobs and on noisy rings.
#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
pub(crate) const ROW_GRAPH_LEAVES: usize = 5;

/// Candidate leaves per row: the row's nearest leaf and this many of that leaf's nearest leaves. At
/// four times [`ROW_GRAPH_LEAVES`] the candidates hold 0.99 of the exact top five on digits and 0.91
/// on MNIST, and the partition matches the exact scan's within the seed spread, at `n·20` distances
/// instead of `n·m`.
#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
const ROW_GRAPH_CANDIDATES: usize = 4 * ROW_GRAPH_LEAVES;

/// The leaf graph counted from the rows (Leiden's `leaf_graph="rows"`).
///
/// Each row names its `per_row` nearest leaves, and every pair of leaves one row names gains one
/// count. With `B` the `n × m` matrix that puts `1/per_row` on a row's leaves, the edge weights are
/// the off-diagonal of `BᵀB`: a bipartite row–leaf graph folded onto the leaves, as U-SPEC does. A
/// leaf's mass is the row share it carries, `Σ_r B_ri`. Counts are integers, so the graph does not
/// depend on the order the rows are counted in.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct RowGraph {
    adj: Vec<Vec<(usize, f64)>>,
    mass: Vec<f64>,
    per_row: usize,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
impl RowGraph {
    /// `top` lists, row after row, the `per_row` distinct leaves each row names, each below `m`.
    pub(crate) fn from_top(top: &[usize], per_row: usize, m: usize) -> Self {
        let mut named = vec![0u64; m];
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for row in top.chunks_exact(per_row.max(1)) {
            for (x, &a) in row.iter().enumerate() {
                named[a] += 1;
                for &b in &row[x + 1..] {
                    pairs.push((a.min(b), a.max(b)));
                }
            }
        }
        pairs.sort_unstable();
        let counted = pairs
            .chunk_by(|x, y| x == y)
            .map(|run| (run[0], run.len() as u64));
        Self::from_counts(&named, counted, per_row)
    }

    /// The graph of `named[i]` rows naming leaf `i` and `count` rows naming both leaves of each
    /// pair `(a, b)`, `a < b`, the pairs in ascending order (the order the adjacency lists keep).
    fn from_counts(
        named: &[u64],
        pairs: impl Iterator<Item = ((usize, usize), u64)>,
        per_row: usize,
    ) -> Self {
        let unit = 1.0 / (per_row * per_row) as f64;
        let mut adj = vec![Vec::new(); named.len()];
        for ((a, b), count) in pairs {
            let w = count as f64 * unit;
            adj[a].push((b, w));
            adj[b].push((a, w));
        }
        let mass = named.iter().map(|&c| c as f64 / per_row as f64).collect();
        Self { adj, mass, per_row }
    }
}

/// The rows graph of a `partial_fit` stream: [`RowGraph`] counted as the rows arrive, keyed by
/// leaf, while the rows themselves are forgotten.
///
/// A row names its [`ROW_GRAPH_LEAVES`] nearest leaves ([`nearest_leaves`]) right after its own
/// insert, against the tree as it stands then; what is kept is how many rows named each leaf and
/// each pair of leaves. Between rebuilds a leaf keeps its index. A rebuild merges leaves and
/// renumbers the survivors, and a count is additive under a merge, so [`Self::follow`] moves every
/// count to the leaf that absorbed its own and equals a recount of the moved names.
///
/// The names go stale as the tree grows: a row never sees the leaves inserted after it, so on the
/// 20 newsgroups stream about half the names differ from the ones the final tree would give. The
/// community structure survives the substitution of a near leaf for a nearer one, which is what
/// `bench/stream_vs_refit.py` measures against the graph counted from every row at the end.
///
/// Integers, so the graph does not depend on how the stream was cut into calls, and memory is
/// `O(leaves + edges)` whatever its length.
#[derive(Clone, Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
#[cfg_attr(
    feature = "persistence",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "RowCountsFile", try_from = "RowCountsFile")
)]
#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
pub(crate) struct RowCounts {
    /// Rows that named each leaf, one slot per leaf of the tree at the last row counted.
    named: Vec<u64>,
    /// Rows that named both leaves of each pair `(a, b)`, `a < b`; a pair no row named is absent.
    pairs: BTreeMap<(u32, u32), u64>,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
impl RowCounts {
    /// Count one row that named the distinct leaves `top` of a tree of `leaves` leaves.
    pub(crate) fn add(&mut self, top: &[usize], leaves: usize) {
        debug_assert!(u32::try_from(leaves).is_ok(), "a leaf index fits a u32");
        debug_assert!(
            self.named.len() <= leaves,
            "leaves are lost only by a rebuild"
        );
        self.named.resize(leaves, 0);
        for (x, &a) in top.iter().enumerate() {
            self.named[a] += 1;
            for &b in &top[x + 1..] {
                *self.pairs.entry(pair(a, b)).or_insert(0) += 1;
            }
        }
    }

    /// Move every count to the leaf that holds its own after the rebuilds `moves` reports
    /// ([`crate::tree::CFTree::take_entry_moves`]), in a tree of `leaves` leaves. Two leaves that
    /// merged lose the edge between them, as a row naming both now names one leaf twice; a leaf
    /// that went nowhere takes its counts with it.
    pub(crate) fn follow(&mut self, moves: &[usize], leaves: usize) {
        debug_assert!(
            self.named.len() <= moves.len(),
            "the moves cover every counted leaf"
        );
        let to = |a: usize| moves.get(a).copied().filter(|&m| m < leaves);
        let mut named = vec![0; leaves];
        for (a, &c) in self.named.iter().enumerate() {
            if let Some(m) = to(a) {
                named[m] += c;
            }
        }
        let mut pairs = BTreeMap::new();
        for (&(a, b), &c) in &self.pairs {
            if let (Some(ma), Some(mb)) = (to(a as usize), to(b as usize)) {
                if ma != mb {
                    *pairs.entry(pair(ma, mb)).or_insert(0) += c;
                }
            }
        }
        self.named = named;
        self.pairs = pairs;
    }

    /// The leaves the counts are kept for: the tree's leaf count at the last row counted.
    pub(crate) fn leaves(&self) -> usize {
        self.named.len()
    }

    /// The graph [`leiden_rows`] partitions, over a tree of `self.leaves()` leaves.
    pub(crate) fn graph(&self) -> RowGraph {
        let per_row = ROW_GRAPH_LEAVES.min(self.named.len());
        let pairs = self
            .pairs
            .iter()
            .map(|(&(a, b), &c)| ((a as usize, b as usize), c));
        RowGraph::from_counts(&self.named, pairs, per_row)
    }

    /// The counts as arrays: rows per leaf, and `(a, b, rows)` per pair in ascending order.
    pub(crate) fn arrays(&self) -> (Vec<u64>, Vec<(u32, u32, u64)>) {
        let pairs = self.pairs.iter().map(|(&(a, b), &c)| (a, b, c)).collect();
        (self.named.clone(), pairs)
    }
}

/// The key of the pair of distinct leaves `a` and `b`.
#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
fn pair(a: usize, b: usize) -> (u32, u32) {
    debug_assert_ne!(a, b, "a row names distinct leaves");
    (a.min(b) as u32, a.max(b) as u32)
}

/// [`RowCounts`] as a file holds it: the pairs as a sorted list, so equal counts write equal
/// bytes, and checked on the way in, since a file is input.
#[cfg(feature = "persistence")]
#[derive(serde::Serialize, serde::Deserialize)]
#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
struct RowCountsFile {
    named: Vec<u64>,
    pairs: Vec<(u32, u32, u64)>,
}

#[cfg(feature = "persistence")]
impl From<RowCounts> for RowCountsFile {
    fn from(c: RowCounts) -> Self {
        let (named, pairs) = c.arrays();
        Self { named, pairs }
    }
}

#[cfg(feature = "persistence")]
impl TryFrom<RowCountsFile> for RowCounts {
    type Error = String;

    fn try_from(f: RowCountsFile) -> Result<Self, String> {
        let m = f.named.len();
        let mut pairs = BTreeMap::new();
        let mut last = None;
        for &(a, b, c) in &f.pairs {
            if a >= b || b as usize >= m || c == 0 || last >= Some((a, b)) {
                return Err(format!(
                    "the rows graph lists pair ({a}, {b}) with {c} rows over {m} leaves; pairs are \
                     distinct, ascending, a < b < leaves, and counted at least once"
                ));
            }
            last = Some((a, b));
            pairs.insert((a, b), c);
        }
        Ok(Self {
            named: f.named,
            pairs,
        })
    }
}

/// The `k` leaves whose means are nearest `x`, nearest first, ties to the lower index, by an exact
/// scan over every leaf: the names a streamed row gives ([`RowCounts`]). `O(m·d)` per row, split
/// across threads past `NEAREST_LEAVES_PAR_MIN` coordinates; each piece's best `k` merge into the
/// same answer under the same order, so the thread count does not change it.
#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
pub(crate) fn nearest_leaves<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    x: &[R],
    k: usize,
) -> Vec<usize> {
    let best = |from: usize, chunk: &[C]| -> Vec<(R, usize)> {
        let mut top: Vec<(R, usize)> = Vec::with_capacity(k + 1);
        for (i, f) in chunk.iter().enumerate() {
            let d = sq_euclidean(x, f.mean());
            // Indices arrive ascending, so a later leaf displaces an earlier one only when nearer.
            if top.len() < k || top.last().is_some_and(|&(w, _)| d < w) {
                let at = top.partition_point(|&(w, _)| w <= d);
                top.insert(at, (d, from + i));
                top.truncate(k);
            }
        }
        top
    };
    #[cfg(feature = "parallel")]
    if features.len() * x.len() >= NEAREST_LEAVES_PAR_MIN {
        use rayon::prelude::*;
        let mut all: Vec<(R, usize)> = features
            .par_chunks(NEAREST_LEAVES_CHUNK)
            .enumerate()
            .flat_map_iter(|(c, chunk)| best(c * NEAREST_LEAVES_CHUNK, chunk))
            .collect();
        all.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        return all.into_iter().take(k).map(|(_, j)| j).collect();
    }
    best(0, features).into_iter().map(|(_, j)| j).collect()
}

/// Leaf coordinates (leaves × dimension) from which [`nearest_leaves`] splits its scan across
/// threads, and the leaves per piece: a piece of 256 leaves at `d = 384` is ~10⁵ multiply-adds,
/// well above a task's cost.
#[cfg(feature = "parallel")]
const NEAREST_LEAVES_PAR_MIN: usize = 1 << 17;
#[cfg(feature = "parallel")]
const NEAREST_LEAVES_CHUNK: usize = 256;

/// The `per_row` leaves nearest each row of `flat`, row after row, nearest first, among the row's
/// nearest leaf and that leaf's [`ROW_GRAPH_CANDIDATES`] nearest leaves. `hints` holds one leaf
/// per row to start the exact nearest-leaf search from (the tree descent's answer). The descent
/// alone is not enough: at `d = 784` it reaches the nearest leaf for 69 % of MNIST rows, and
/// starting from it cost 0.04 ARI. The leaf neighbour lists are exact at `degree == 0` and come
/// from the beam-search index otherwise, as the Leiden graph's do. Ties go to the lower leaf index.
#[cfg(test)]
pub(crate) fn row_top_leaves<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    flat: &[R],
    hints: &[usize],
    per_row: usize,
    degree: usize,
    seed: u64,
) -> Vec<usize> {
    RowPicker::new(features, per_row, degree, seed)
        .top(flat, hints)
        .top
}

/// What [`RowPicker::top`] found for a block of rows.
#[derive(Default)]
#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
pub(crate) struct RowLeaves {
    /// `per_row` leaves per row, row after row, nearest first: what [`RowGraph::from_top`] reads.
    pub(crate) top: Vec<usize>,
    /// Each row's exact nearest leaf, the one its candidates were drawn around. The rows head
    /// labels a row by this leaf, so a training row's label needs no second search.
    pub(crate) nearest: Vec<usize>,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
impl RowLeaves {
    /// `more`'s rows after this one's.
    pub(crate) fn append(&mut self, mut more: Self) {
        if self.nearest.is_empty() {
            *self = more;
        } else {
            self.top.append(&mut more.top);
            self.nearest.append(&mut more.nearest);
        }
    }
}

/// What [`RowPicker::top`] reads for every row — the leaf means' assignment plan and each leaf's
/// nearest leaves — built once, so the rows can arrive a block at a time.
#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
pub(crate) struct RowPicker<'a, R: Real, C> {
    features: &'a [C],
    plan: Option<AssignPlan<R>>,
    near: Vec<Vec<usize>>,
    per_row: usize,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
impl<'a, R: Real, C: ClusterFeature<R>> RowPicker<'a, R, C> {
    pub(crate) fn new(features: &'a [C], per_row: usize, degree: usize, seed: u64) -> Self {
        let m = features.len();
        let means: Vec<&[R]> = features.iter().map(|f| f.mean()).collect();
        let plan = AssignPlan::from_rows(&means, None).ok();
        let near = leaf_neighbours(features, ROW_GRAPH_CANDIDATES.min(m - 1), degree, seed);
        Self {
            features,
            plan,
            near,
            per_row,
        }
    }

    /// The `per_row` leaves nearest each row of `flat`, whose descent leaves are `hints` (see
    /// [`row_top_leaves`]), and each row's nearest leaf. Each row's answer is its own, so blocks
    /// of rows concatenate ([`RowLeaves::append`]).
    pub(crate) fn top(&self, flat: &[R], hints: &[usize]) -> RowLeaves {
        let dim = if hints.is_empty() {
            0
        } else {
            flat.len() / hints.len()
        };
        let mut nearest = vec![0; hints.len()];
        let pick = |(r, slot): (usize, &mut usize)| -> Vec<usize> {
            let x = &flat[r * dim..(r + 1) * dim];
            let own = self
                .plan
                .as_ref()
                .map_or(hints[r], |p| p.nearest(x, Some(hints[r])).0);
            *slot = own;
            let mut cand: Vec<(R, usize)> = std::iter::once(own)
                .chain(self.near[own].iter().copied())
                .map(|j| (sq_euclidean(x, self.features[j].mean()), j))
                .collect();
            cand.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            });
            cand.into_iter()
                .take(self.per_row)
                .map(|(_, j)| j)
                .collect()
        };
        #[cfg(feature = "parallel")]
        let top = {
            use rayon::prelude::*;
            (0..hints.len())
                .into_par_iter()
                .zip(nearest.par_iter_mut())
                .flat_map_iter(pick)
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let top = (0..hints.len())
            .zip(nearest.iter_mut())
            .flat_map(pick)
            .collect();
        RowLeaves { top, nearest }
    }
}
/// Each leaf's `k` nearest other leaves by mean, nearest first: the exact scan at `degree == 0`,
/// the beam-search index at `max(k, degree)` neighbours otherwise.
#[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary holds the rows
fn leaf_neighbours<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    k: usize,
    degree: usize,
    seed: u64,
) -> Vec<Vec<usize>> {
    let m = features.len();
    if degree > 0 {
        let dist = |i: usize, j: usize| {
            sq_euclidean(features[i].mean(), features[j].mean())
                .to_f64()
                .unwrap_or(f64::MAX)
                .sqrt()
        };
        return super::knn::build(m, k.max(degree), seed, dist)
            .into_iter()
            .map(|list| list.iter().take(k).map(|&(j, _)| j).collect())
            .collect();
    }
    let one = |i: usize| -> Vec<usize> {
        let mut d: Vec<(R, usize)> = (0..m)
            .filter(|&j| j != i)
            .map(|j| (sq_euclidean(features[i].mean(), features[j].mean()), j))
            .collect();
        let by = |a: &(R, usize), b: &(R, usize)| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(Ordering::Equal)
                .then(a.1.cmp(&b.1))
        };
        if k < d.len() {
            d.select_nth_unstable_by(k, by);
            d.truncate(k);
        }
        d.sort_by(by);
        // Collected by reference: `into_iter().collect()` reuses the scan's `m − 1` buffer.
        d.iter().map(|&(_, j)| j).collect()
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..m).into_par_iter().map(one).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..m).map(one).collect()
    }
}

/// Leiden's modularity on the rows graph, scored as on `BᵀB` with its diagonal: a row adds
/// `1/per_row²` to each of its leaves' loops and `(per_row − 1)/per_row²` to their other edges,
/// so the loops scale every degree, and `2m`, by `per_row/(per_row − 1)`. The loops are left out
/// and the resolution raised by that factor, which scores every partition the same.
///
/// Modularity only. CPM's resolution is an absolute density on the edge scale, and the density
/// of this graph falls with the row count, so no CPM resolution would mean the same at two sizes.
///
/// A leaf no row names has no edge; it takes the community of its nearest named leaf rather than
/// standing as a community of its own that no training row is in.
pub(crate) fn leiden_rows<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    graph: &RowGraph,
    resolution: Gamma,
    seed: u64,
    max_passes: usize,
) -> Community {
    let m = graph.adj.len();
    if m <= 1 {
        return Community { labels: vec![0; m] };
    }
    let s = graph.per_row.max(2) as f64;
    let run_at = |gamma: f64, seed: u64| {
        let (labels, _) = detect_passes_sized(
            &graph.adj,
            None,
            gamma * s / (s - 1.0),
            Objective::Modularity,
            seed,
            max_passes,
        );
        adopt_unnamed(features, graph, labels)
    };
    let run = |gamma: f64| run_at(gamma, seed);
    let labels = match resolution {
        Gamma::Fixed(gamma) => run(gamma),
        Gamma::ForK(k) => {
            let mass = leaf_mass(features);
            let (labels, gamma) = for_k(k, &mass, run);
            to_k(
                features,
                &graph.adj,
                gamma * s / (s - 1.0),
                &mass,
                labels,
                k,
            )
        }
        Gamma::Stable => stable_rows(&graph.adj, &leaf_mass(features), seed, run_at),
    };
    Community { labels }
}

/// Give each leaf no row names the community of its nearest named leaf.
fn adopt_unnamed<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    graph: &RowGraph,
    mut labels: Vec<usize>,
) -> Vec<usize> {
    let m = labels.len();
    let unnamed: Vec<usize> = (0..m).filter(|&i| graph.mass[i] == 0.0).collect();
    if !unnamed.is_empty() && unnamed.len() < m {
        for &i in &unnamed {
            let nearest = (0..m)
                .filter(|&j| graph.mass[j] > 0.0)
                .map(|j| (sq_euclidean(features[i].mean(), features[j].mean()), j))
                .min_by(|a, b| {
                    a.0.partial_cmp(&b.0)
                        .unwrap_or(Ordering::Equal)
                        .then(a.1.cmp(&b.1))
                })
                .map(|(_, j)| j)
                .unwrap_or(i);
            labels[i] = labels[nearest];
        }
        labels = relabel(&labels);
    }
    labels
}

/// The self-tuning kNN affinity graph over the leaf means, with the geometry terms whose weights
/// are positive. `index` is `(degree, seed)` for the approximate graph, `None` for the exact one.
fn affinity<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    cov_weight: f64,
    tangent_weight: f64,
    tangent_rank: usize,
    index: Option<(usize, u64)>,
) -> Vec<Vec<(usize, f64)>> {
    let centers: Vec<Vec<f64>> = features
        .iter()
        .map(|f| f.mean().iter().map(|&x| x.to_f64().unwrap()).collect())
        .collect();
    let log_covs = (cov_weight > 0.0).then(|| to_f64_tensors(log_covariances(features)));
    let tangents =
        (tangent_weight > 0.0).then(|| to_f64_tensors(tangent_bases(features, tangent_rank)));
    if let Some((degree, seed)) = index {
        return knn_affinity_geo_approx::<f64>(
            &centers,
            log_covs.as_deref().map(|lc| (lc, cov_weight)),
            tangents.as_deref().map(|t| (t, tangent_weight)),
            degree,
            seed,
        );
    }
    if log_covs.is_some() || tangents.is_some() {
        knn_affinity_geo::<f64>(
            &centers,
            log_covs.as_deref().map(|lc| (lc, cov_weight)),
            tangents.as_deref().map(|t| (t, tangent_weight)),
        )
    } else {
        knn_affinity::<f64>(&centers)
    }
}

/// Gain of adding a node (degree `ki`, size `si`, edge weight `w_to` into community `c`) to `c`,
/// whose current totals are `tot_deg` / `tot_size`. Constant terms shared across candidates cancel,
/// so the argmax of this is the argmax of ΔQ.
#[allow(clippy::too_many_arguments)]
fn gain(
    obj: Objective,
    gamma: f64,
    two_m: f64,
    w_to: f64,
    ki: f64,
    si: f64,
    tot_deg: f64,
    tot_size: f64,
) -> f64 {
    match obj {
        Objective::Modularity => w_to - gamma * tot_deg * ki / two_m,
        Objective::Cpm => w_to - gamma * tot_size * si,
    }
}

fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64::new(seed);
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}

/// Seed of pass `pass` (counted from 0). The first pass keeps the caller's seed, which is what
/// makes one pass bit-identical to [`detect`]; the odd Weyl increment keeps the later passes off the
/// `seed + level` seeds a pass already spends on its levels.
/// Turn a leaf graph into the quotient of its point graph: every edge `w_ij` becomes
/// `n_i·n_j·w_ij`, the sum of `w_ij` over the point pairs it stands for. With node sizes `n_i`, a
/// partition of the leaves then scores exactly what the same partition of their points scores.
fn mass_quotient(base: &mut [Vec<(usize, f64)>], mass: &[f64]) {
    for (i, row) in base.iter_mut().enumerate() {
        for (j, w) in row.iter_mut() {
            *w *= mass[i] * mass[*j];
        }
    }
}

fn pass_seed(seed: u64, pass: usize) -> u64 {
    seed.wrapping_add((pass as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

/// Up to `max_passes` Leiden passes (at least one), each but the first started from the previous
/// partition; stops early at the first pass that returns its input. Returns the partition and the
/// number of passes run.
#[cfg(test)]
fn detect_passes(
    base: &[Vec<(usize, f64)>],
    gamma: f64,
    obj: Objective,
    seed: u64,
    max_passes: usize,
) -> (Vec<usize>, usize) {
    detect_passes_sized(base, None, gamma, obj, seed, max_passes)
}

/// [`detect_passes`] over nodes of the given sizes; `None` is size 1 for every node.
fn detect_passes_sized(
    base: &[Vec<(usize, f64)>],
    sizes: Option<&[f64]>,
    gamma: f64,
    obj: Objective,
    seed: u64,
    max_passes: usize,
) -> (Vec<usize>, usize) {
    let singletons: Vec<usize> = (0..base.len()).collect();
    let mut labels = detect_from_sized(base, sizes, gamma, obj, seed, &singletons);
    let mut passes = 1;
    while passes < max_passes {
        let next = detect_from_sized(base, sizes, gamma, obj, pass_seed(seed, passes), &labels);
        passes += 1;
        // Both sides are in first-seen order, so equal vectors are equal partitions.
        if next == labels {
            break;
        }
        labels = next;
    }
    (labels, passes)
}

/// Multi-level Leiden: local-move → refine → aggregate (seeded from the local-move partition),
/// until aggregation no longer coarsens the graph.
#[cfg(test)]
fn detect(base: &[Vec<(usize, f64)>], gamma: f64, obj: Objective, seed: u64) -> Vec<usize> {
    let singletons: Vec<usize> = (0..base.len()).collect();
    detect_from(base, gamma, obj, seed, &singletons)
}

/// [`detect`] with the first local move started from `start` instead of from singletons.
#[cfg(test)]
fn detect_from(
    base: &[Vec<(usize, f64)>],
    gamma: f64,
    obj: Objective,
    seed: u64,
    start: &[usize],
) -> Vec<usize> {
    detect_from_sized(base, None, gamma, obj, seed, start)
}

/// [`detect_from`] over nodes of the given sizes; `None` is size 1 for every node.
fn detect_from_sized(
    base: &[Vec<(usize, f64)>],
    sizes: Option<&[f64]>,
    gamma: f64,
    obj: Objective,
    seed: u64,
    start: &[usize],
) -> Vec<usize> {
    let n = base.len();
    let mut membership: Vec<usize> = (0..n).collect(); // original node → current super-node
    let mut g = match sizes {
        Some(s) => Graph::from_adj_sized(base.to_vec(), s.to_vec()),
        None => Graph::from_adj(base.to_vec()),
    };
    let mut init: Vec<usize> = start.to_vec(); // seed partition for the current local-move
    let mut level = 0u64;
    loop {
        let part = one_level(&g, obj, gamma, seed.wrapping_add(level), &init);
        let refined = refine(&g, &part, obj, gamma, seed.wrapping_add(level));
        for m in membership.iter_mut() {
            *m = refined[*m];
        }
        let n_ref = refined.iter().max().map_or(0, |&x| x + 1);
        if n_ref == g.len() {
            break; // refinement did not coarsen the graph ⇒ converged
        }
        let (next, coarse_seed) = aggregate(&g, &part, &refined, n_ref);
        g = next;
        init = coarse_seed;
        level += 1;
    }
    relabel(&membership)
}

/// One local-moving pass, started from partition `init`: each node greedily joins the neighbouring
/// community with the largest quality gain, iterating until no node moves or the sweeps cycle.
fn one_level(g: &Graph, obj: Objective, gamma: f64, seed: u64, init: &[usize]) -> Vec<usize> {
    let n = g.len();
    let mut comm = init.to_vec();
    let nc = comm.iter().max().map_or(0, |&x| x + 1);
    let mut tot_deg = vec![0.0; nc];
    let mut tot_size = vec![0.0; nc];
    for i in 0..n {
        tot_deg[comm[i]] += g.degree[i];
        tot_size[comm[i]] += g.size[i];
    }
    let order = shuffled(n, seed);
    // In exact arithmetic every move raises the objective, no partition comes back, and the sweeps
    // end. The running totals are rounded: taking a degree out of a total and adding it back need
    // not restore the total's bits. A node whose gains to two communities tie exactly can then
    // find the one it is in scored lower by rounding alone, whichever that is, and move on every
    // sweep forever. A sweep is a pure function of `(comm, tot_deg, tot_size)`, so a sweep that
    // ends on a state seen before has entered a cycle. Brent's detection compares each sweep's end
    // against one saved state, re-saved after 1, 2, 4, … sweeps, and stops at the first match; the
    // moves around a cycle tie up to rounding, so any partition on it is as good as the next. A
    // run that ends on its own never repeats a state, so the check leaves its labels as they were.
    let mut saved = (comm.clone(), tot_deg.clone(), tot_size.clone());
    let mut sweeps = 0usize;
    loop {
        let mut moved = false;
        for &i in &order {
            let ci = comm[i];
            let (ki, si) = (g.degree[i], g.size[i]);
            let mut w_to: HashMap<usize, f64> = HashMap::new();
            for &(j, w) in &g.adj[i] {
                *w_to.entry(comm[j]).or_insert(0.0) += w;
            }
            tot_deg[ci] -= ki;
            tot_size[ci] -= si;
            let score = |c: usize, td: &[f64], ts: &[f64]| {
                gain(
                    obj,
                    gamma,
                    g.two_m,
                    w_to.get(&c).copied().unwrap_or(0.0),
                    ki,
                    si,
                    td[c],
                    ts[c],
                )
            };
            let mut best_c = ci;
            let mut best = score(ci, &tot_deg, &tot_size);
            // Community order, not `HashMap` order -- see the note in `refine`.
            let mut cands: Vec<usize> = w_to.keys().copied().collect();
            cands.sort_unstable();
            for c in cands {
                let s = score(c, &tot_deg, &tot_size);
                if s > best {
                    best = s;
                    best_c = c;
                }
            }
            tot_deg[best_c] += ki;
            tot_size[best_c] += si;
            comm[i] = best_c;
            if best_c != ci {
                moved = true;
            }
        }
        if !moved
            || (comm == saved.0 && same_bits(&tot_deg, &saved.1) && same_bits(&tot_size, &saved.2))
        {
            break;
        }
        sweeps += 1;
        if sweeps.is_power_of_two() {
            saved.0.clone_from(&comm);
            saved.1.clone_from(&tot_deg);
            saved.2.clone_from(&tot_size);
        }
    }
    relabel(&comm)
}

/// Whether `a` and `b` hold the same floats bit for bit.
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.iter()
        .map(|x| x.to_bits())
        .eq(b.iter().map(|x| x.to_bits()))
}

/// Refinement: within each community of `part`, grow sub-communities by merging *singleton* nodes
/// along edges into a same-community sub-community of positive gain. Because a node is only ever
/// merged into a sub-community it has an edge to, every refined sub-community is connected.
fn refine(g: &Graph, part: &[usize], obj: Objective, gamma: f64, seed: u64) -> Vec<usize> {
    let n = g.len();
    let mut refined: Vec<usize> = (0..n).collect();
    let mut singleton = vec![true; n];
    let mut tot_deg = g.degree.clone();
    let mut tot_size = g.size.clone();
    for &v in &shuffled(n, seed ^ 0x9e37_79b9) {
        if !singleton[v] {
            continue; // only merge nodes still alone in their refined sub-community
        }
        let cv = part[v];
        let (kv, sv) = (g.degree[v], g.size[v]);
        let mut w_to: HashMap<usize, f64> = HashMap::new();
        for &(j, w) in &g.adj[v] {
            if part[j] == cv {
                *w_to.entry(refined[j]).or_insert(0.0) += w; // only sub-communities inside cv
            }
        }
        tot_deg[refined[v]] -= kv;
        tot_size[refined[v]] -= sv;
        let mut best_c = refined[v];
        let mut best = 0.0; // require a strictly positive gain to leave the singleton
        // Scan the candidates in sub-community order: `w_to` is a `HashMap`, whose iteration order
        // depends on a per-instance random seed, and the strict `>` below keeps whichever tied
        // candidate came first. Left unordered, two identical calls disagree.
        let mut cands: Vec<(usize, f64)> = w_to.into_iter().collect();
        cands.sort_by_key(|&(c, _)| c);
        for (c, w) in cands {
            let s = gain(obj, gamma, g.two_m, w, kv, sv, tot_deg[c], tot_size[c]);
            if s > best {
                best = s;
                best_c = c;
            }
        }
        tot_deg[best_c] += kv;
        tot_size[best_c] += sv;
        if best_c != refined[v] {
            refined[v] = best_c;
            singleton[best_c] = false; // the target sub-community is no longer a lone singleton
        }
    }
    relabel(&refined)
}

/// Aggregate each refined sub-community to a super-node; return the aggregated graph and the seed
/// partition for the next level (each super-node keeps the *pre-refinement* community of its members,
/// so the next local-move can re-split them).
fn aggregate(g: &Graph, part: &[usize], refined: &[usize], nr: usize) -> (Graph, Vec<usize>) {
    let mut degree = vec![0.0; nr];
    let mut size = vec![0.0; nr];
    let mut coarse = vec![usize::MAX; nr];
    let mut acc: Vec<HashMap<usize, f64>> = vec![HashMap::new(); nr];
    for (i, row) in g.adj.iter().enumerate() {
        let ri = refined[i];
        degree[ri] += g.degree[i];
        size[ri] += g.size[i];
        coarse[ri] = part[i]; // all members of a refined sub-community share one coarse community
        for &(j, w) in row {
            let rj = refined[j];
            if ri != rj {
                *acc[ri].entry(rj).or_insert(0.0) += w;
            }
        }
    }
    // Sorted by neighbour index: the row order decides the order the weighted degree is summed
    // in, and floating-point addition is not associative, so an unordered row makes `degree` --
    // and every gain computed from it -- depend on the `HashMap` seed.
    let adj: Vec<Vec<(usize, f64)>> = acc
        .into_iter()
        .map(|m| {
            let mut row: Vec<(usize, f64)> = m.into_iter().collect();
            row.sort_by_key(|&(j, _)| j);
            row
        })
        .collect();
    let two_m = g.two_m;
    (
        Graph {
            adj,
            degree,
            size,
            two_m,
        },
        relabel(&coarse),
    )
}

/// Map arbitrary ids to a contiguous `0..k` in first-seen order.
fn relabel(labels: &[usize]) -> Vec<usize> {
    let mut map: HashMap<usize, usize> = HashMap::new();
    labels
        .iter()
        .map(|&l| {
            let next = map.len();
            *map.entry(l).or_insert(next)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clustering::rng::SplitMix64;
    use crate::clustering::testutil::{ari, blobs, grid_micros};
    use crate::feature::Spherical;
    use std::collections::HashSet;

    fn n_distinct(labels: &[usize]) -> usize {
        labels.iter().copied().collect::<HashSet<_>>().len()
    }

    fn modularity(base: &[Vec<(usize, f64)>], labels: &[usize], gamma: f64) -> f64 {
        let deg: Vec<f64> = base
            .iter()
            .map(|r| r.iter().map(|&(_, w)| w).sum())
            .collect();
        let two_m: f64 = deg.iter().sum();
        let internal: f64 = (0..base.len())
            .map(|i| {
                base[i]
                    .iter()
                    .filter(|&&(j, _)| labels[i] == labels[j])
                    .map(|&(_, w)| w)
                    .sum::<f64>()
            })
            .sum();
        let mut cd: HashMap<usize, f64> = HashMap::new();
        for (i, &l) in labels.iter().enumerate() {
            *cd.entry(l).or_insert(0.0) += deg[i];
        }
        (internal - gamma * cd.values().map(|&s| s * s).sum::<f64>() / two_m) / two_m
    }

    /// True if every community is connected in the base graph (Leiden's guarantee).
    fn all_communities_connected(base: &[Vec<(usize, f64)>], labels: &[usize]) -> bool {
        let n = labels.len();
        let mut seen = vec![false; n];
        for s in 0..n {
            if seen[s] {
                continue;
            }
            let mut stack = vec![s];
            seen[s] = true;
            let mut members = 1;
            while let Some(u) = stack.pop() {
                for &(v, _) in &base[u] {
                    if !seen[v] && labels[v] == labels[u] {
                        seen[v] = true;
                        members += 1;
                        stack.push(v);
                    }
                }
            }
            // the BFS from s covered one connected same-label component; it must equal the whole
            // community for `s`, i.e. no other node shares s's label outside this component.
            if members != labels.iter().filter(|&&l| l == labels[s]).count() {
                return false;
            }
        }
        true
    }

    #[test]
    fn leiden_discovers_separated_blobs_without_k() {
        let mut rng = SplitMix64::new(4);
        let centers = [[0.0, 0.0], [12.0, 0.0], [0.0, 12.0]];
        let (pts, truth) = blobs(&mut rng, 300, &centers, 0.5);
        let (micros, p2m) = grid_micros(&pts, 1.0);
        let labels = leiden(&micros, 1.0, Objective::Modularity, 1, 0.0, 0.0, 2).labels;
        assert_eq!(n_distinct(&labels), 3);
        let pred: Vec<usize> = p2m.iter().map(|&m| labels[m]).collect();
        assert!(ari(&pred, &truth) > 0.95);
    }

    /// A positive degree is the index graph, not the exact one: the index keeps random shortcut
    /// edges, which between blobs 12 apart no exact k-NN list would hold. Leiden still finds the
    /// blobs on it, and the shape term riding the same index lands where the exact graph does.
    #[test]
    fn leiden_on_the_index_graph_discovers_separated_blobs() {
        let mut rng = SplitMix64::new(4);
        let centers = [[0.0, 0.0], [12.0, 0.0], [0.0, 12.0]];
        let (pts, truth) = blobs(&mut rng, 300, &centers, 0.5);
        let (micros, p2m) = grid_micros(&pts, 1.0);
        let far = |g: &[Vec<(usize, f64)>]| {
            g.iter()
                .enumerate()
                .flat_map(|(i, list)| list.iter().map(move |&(j, _)| (i, j)))
                .filter(|&(i, j)| {
                    let (a, b) = (micros[i].mean(), micros[j].mean());
                    (a[0] - b[0]).hypot(a[1] - b[1]) > 6.0
                })
                .count()
        };
        let index = Some((knn_degree(micros.len()), 1));
        assert_eq!(far(&affinity(&micros, 0.0, 0.0, 2, None)), 0);
        assert!(far(&affinity(&micros, 0.0, 0.0, 2, index)) > 0);
        let rows = |cov_weight: f64, degree: usize| -> Vec<usize> {
            let labels = leiden_on_degree(
                &micros,
                Gamma::Fixed(1.0),
                Objective::Modularity,
                1,
                cov_weight,
                0.0,
                2,
                1,
                LeafGraph::Unit,
                degree,
            )
            .labels;
            p2m.iter().map(|&m| labels[m]).collect()
        };
        assert!(ari(&rows(0.0, 1), &truth) > 0.95);
        // The shape term splits one blob on this fixture whichever graph carries it (four
        // communities, ARI 0.992 exact), so the index is held to the exact partition instead.
        assert!(ari(&rows(0.5, 1), &rows(0.5, 0)) > 0.999);
    }

    #[test]
    fn leiden_communities_are_connected_and_beat_trivial() {
        let mut rng = SplitMix64::new(1);
        let centers = [[0.0, 0.0], [5.0, 0.0]];
        let (pts, _t) = blobs(&mut rng, 300, &centers, 1.0);
        let (micros, _) = grid_micros(&pts, 0.5);
        let centers_f: Vec<Vec<f64>> = micros.iter().map(|f| f.mean().to_vec()).collect();
        let base = knn_affinity::<f64>(&centers_f);
        let labels = leiden(&micros, 1.0, Objective::Modularity, 1, 0.0, 0.0, 2).labels;
        // Leiden's key guarantee: every community is internally connected.
        assert!(all_communities_connected(&base, &labels));
        // …and the checker is not vacuous — two far, non-adjacent nodes sharing a label is caught.
        let mut broken = vec![1usize; micros.len()];
        broken[0] = 0;
        broken[micros.len() - 1] = 0;
        assert!(!all_communities_connected(&base, &broken));
        let q = modularity(&base, &labels, 1.0);
        assert!(q > modularity(&base, &vec![0; micros.len()], 1.0));
        assert!(q > modularity(&base, &(0..micros.len()).collect::<Vec<_>>(), 1.0));
    }

    #[test]
    fn leiden_resolution_controls_granularity() {
        let mut rng = SplitMix64::new(2);
        let (pts, _t) = blobs(&mut rng, 400, &[[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]], 0.9);
        let (micros, _) = grid_micros(&pts, 0.4);
        let coarse =
            n_distinct(&leiden(&micros, 0.5, Objective::Modularity, 1, 0.0, 0.0, 2).labels);
        let fine = n_distinct(&leiden(&micros, 2.0, Objective::Modularity, 1, 0.0, 0.0, 2).labels);
        assert!(
            fine >= coarse,
            "higher γ should not yield fewer communities ({fine} vs {coarse})"
        );
    }

    #[test]
    fn leiden_cpm_objective_partitions_blobs() {
        let mut rng = SplitMix64::new(3);
        let centers = [[0.0, 0.0], [12.0, 0.0], [0.0, 12.0]];
        let (pts, truth) = blobs(&mut rng, 300, &centers, 0.5);
        let (micros, p2m) = grid_micros(&pts, 1.0);
        let labels = leiden(&micros, 0.05, Objective::Cpm, 1, 0.0, 0.0, 2).labels;
        let pred: Vec<usize> = p2m.iter().map(|&m| labels[m]).collect();
        assert!(ari(&pred, &truth) > 0.9);
    }

    #[test]
    fn leiden_single_feature_is_one_community() {
        let (micros, _) = grid_micros(&[vec![1.0, 2.0]], 1.0);
        assert_eq!(
            leiden(&micros, 1.0, Objective::Modularity, 1, 0.0, 0.0, 2).labels,
            vec![0]
        );
    }

    /// Two triangles joined by a single edge: the modularity-optimal partition is the two triangles,
    /// and the join is the one edge a refinement step must not swallow.
    fn two_triangles() -> Vec<Vec<(usize, f64)>> {
        vec![
            vec![(1, 1.0), (2, 1.0)],
            vec![(0, 1.0), (2, 1.0)],
            vec![(0, 1.0), (1, 1.0), (3, 1.0)],
            vec![(2, 1.0), (4, 1.0), (5, 1.0)],
            vec![(3, 1.0), (5, 1.0)],
            vec![(3, 1.0), (4, 1.0)],
        ]
    }

    #[test]
    fn gain_is_the_objective_specific_null_model_correction() {
        // Modularity: w_to − γ·tot_deg·k_i / 2m = 3 − 1·5·4/10 = 1.
        let m = gain(Objective::Modularity, 1.0, 10.0, 3.0, 4.0, 9.0, 5.0, 7.0);
        assert!((m - 1.0).abs() < 1e-12, "modularity gain = {m}");
        // The CPM branch must ignore degree and 2m entirely: w_to − γ·tot_size·s_i = 3 − 0.5·2·2 = 1.
        // `ki`, `tot_deg` and `two_m` are deliberately set to values that would move a modularity
        // score, so a branch that reaches for them is caught rather than silently agreeing.
        let c = gain(Objective::Cpm, 0.5, 10.0, 3.0, 9.0, 2.0, 7.0, 2.0);
        assert!((c - 1.0).abs() < 1e-12, "CPM gain = {c}");
        // Resolution scales only the penalty.
        let m2 = gain(Objective::Modularity, 2.0, 10.0, 3.0, 4.0, 9.0, 5.0, 7.0);
        assert!((m2 - (-1.0)).abs() < 1e-12, "doubled resolution = {m2}");
    }

    #[test]
    fn shuffled_is_a_permutation_that_depends_on_the_seed() {
        for n in [0usize, 1, 2, 9, 64] {
            let o = shuffled(n, 42);
            assert_eq!(o.len(), n);
            let mut sorted = o.clone();
            sorted.sort_unstable();
            assert_eq!(
                sorted,
                (0..n).collect::<Vec<_>>(),
                "n = {n} is not a permutation"
            );
        }
        assert_eq!(shuffled(32, 7), shuffled(32, 7), "not deterministic");
        assert_ne!(shuffled(32, 7), shuffled(32, 8), "seed is ignored");
        assert_ne!(
            shuffled(32, 7),
            (0..32).collect::<Vec<_>>(),
            "nothing was shuffled"
        );
    }

    #[test]
    fn pass_seed_keeps_the_callers_seed_first_and_then_avoids_the_level_seeds() {
        for seed in [0u64, 7, u64::MAX - 3] {
            assert_eq!(pass_seed(seed, 0), seed, "pass 0 must reuse seed {seed}");
            let later: Vec<u64> = (1..8).map(|p| pass_seed(seed, p)).collect();
            for (i, &s) in later.iter().enumerate() {
                assert!(
                    (0..64).all(|level| s != seed.wrapping_add(level)),
                    "pass {} of seed {seed} reuses a level seed",
                    i + 1
                );
                assert!(!later[..i].contains(&s), "pass {} repeats a seed", i + 1);
            }
        }
    }

    #[test]
    fn relabel_compacts_ids_in_first_seen_order() {
        assert_eq!(relabel(&[7, 7, 3, 7, 3, 9]), vec![0, 0, 1, 0, 1, 2]);
        assert_eq!(relabel(&[]), Vec::<usize>::new());
        assert_eq!(relabel(&[5]), vec![0]);
    }

    #[test]
    fn one_level_finds_the_two_triangles_and_beats_the_trivial_partitions() {
        let base = two_triangles();
        let g = Graph::from_adj(base.clone());
        let init: Vec<usize> = (0..6).collect();
        let part = one_level(&g, Objective::Modularity, 1.0, 3, &init);
        assert_eq!(
            relabel(&part),
            vec![0, 0, 0, 1, 1, 1],
            "partition = {part:?}"
        );

        // Independently scored: the recovered partition must beat both degenerate ones.
        let q = modularity(&base, &part, 1.0);
        assert!(q > modularity(&base, &[0; 6], 1.0), "lost to one community");
        assert!(q > modularity(&base, &init, 1.0), "lost to all-singletons");
    }

    #[test]
    fn refine_never_crosses_a_community_boundary() {
        // The defining property of Leiden's refinement: every refined sub-community lies inside
        // exactly one community of the input partition. Violating it silently lets the aggregation
        // step merge nodes the local move had separated.
        let g = Graph::from_adj(two_triangles());
        let part = vec![0, 0, 0, 1, 1, 1];
        for seed in 0..16u64 {
            let refined = refine(&g, &part, Objective::Modularity, 1.0, seed);
            assert_eq!(refined.len(), 6);
            let mut owner: HashMap<usize, usize> = HashMap::new();
            for (i, &r) in refined.iter().enumerate() {
                match owner.get(&r) {
                    Some(&c) => assert_eq!(
                        c, part[i],
                        "seed {seed}: sub-community {r} spans two communities"
                    ),
                    None => {
                        owner.insert(r, part[i]);
                    }
                }
            }
            assert!(
                n_distinct(&refined) >= 2,
                "seed {seed}: refinement collapsed both communities into one"
            );
        }
    }

    #[test]
    fn aggregate_preserves_total_mass_and_drops_self_loops() {
        let g = Graph::from_adj(two_triangles());
        let part = vec![0, 0, 0, 1, 1, 1];
        let refined = vec![0, 0, 0, 1, 1, 1];
        let (next, coarse) = aggregate(&g, &part, &refined, 2);

        assert_eq!(next.len(), 2, "one super-node per refined sub-community");
        assert_eq!(coarse.len(), 2, "one seed community per super-node");
        assert_eq!(
            coarse,
            vec![0, 1],
            "super-nodes lost their coarse community"
        );

        let before: f64 = g.degree.iter().sum();
        let after: f64 = next.degree.iter().sum();
        assert!((before - after).abs() < 1e-12, "degree {before} -> {after}");
        assert!((next.two_m - g.two_m).abs() < 1e-12, "2m changed");
        let size_before: f64 = g.size.iter().sum();
        assert!(
            (next.size.iter().sum::<f64>() - size_before).abs() < 1e-12,
            "node count changed"
        );

        // Only the single joining edge survives as an inter-super-node edge, once per direction.
        for (i, row) in next.adj.iter().enumerate() {
            assert!(row.iter().all(|&(j, _)| j != i), "self-loop at {i}");
        }
        assert_eq!(next.adj[0], vec![(1, 1.0)]);
        assert_eq!(next.adj[1], vec![(0, 1.0)]);
    }
    /// Fisher--Yates from the top down, drawing `j` from `0..=i`, written out rather than reused.
    fn reference_shuffle(n: usize, seed: u64) -> (Vec<usize>, SplitMix64) {
        let mut order: Vec<usize> = (0..n).collect();
        let mut rng = SplitMix64::new(seed);
        let mut i = n;
        while i > 1 {
            i -= 1;
            let draw = rng.next_u64();
            let j = (draw % (i as u64 + 1)) as usize;
            let (a, b) = (order[i], order[j]);
            order[i] = b;
            order[j] = a;
        }
        (order, rng)
    }

    #[test]
    fn shuffled_matches_an_independent_fisher_yates_draw_for_draw() {
        // Checking that the output is *a* permutation cannot see a wrong draw range: `% i` instead
        // of `% (i + 1)` still permutes, it just never leaves an element in place at the top.
        for n in [0usize, 1, 2, 3, 9, 64] {
            for seed in [0u64, 1, 42, 0xdead_beef] {
                let (want, want_rng) = reference_shuffle(n, seed);
                assert_eq!(shuffled(n, seed), want, "n = {n}, seed = {seed}");
                // The two consumed the same number of draws, so the stream ends in the same place.
                let mut got_rng = SplitMix64::new(seed);
                for _ in 1..n {
                    got_rng.next_u64();
                }
                let mut want_rng = want_rng;
                assert_eq!(
                    got_rng.next_u64(),
                    want_rng.next_u64(),
                    "n = {n}, seed = {seed}: draw count"
                );
            }
        }
    }

    /// Objective value of a whole partition, summed over communities from the graph itself --
    /// the quantity the local move is hill-climbing, independent of any incremental bookkeeping.
    fn quality(g: &Graph, obj: Objective, gamma: f64, comm: &[usize]) -> f64 {
        let nc = comm.iter().max().map_or(0, |&x| x + 1);
        let (mut inner, mut deg, mut size) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
        for i in 0..g.len() {
            deg[comm[i]] += g.degree[i];
            size[comm[i]] += g.size[i];
            for &(j, w) in &g.adj[i] {
                if comm[j] == comm[i] {
                    inner[comm[i]] += w;
                }
            }
        }
        match obj {
            Objective::Modularity => (0..nc)
                .map(|c| inner[c] / g.two_m - gamma * (deg[c] / g.two_m).powi(2))
                .sum(),
            Objective::Cpm => (0..nc)
                .map(|c| 0.5 * inner[c] - 0.5 * gamma * size[c] * (size[c] - 1.0))
                .sum(),
        }
    }

    /// The defining property of [`LeafGraph::Mass`]: a partition of the leaves scores on the
    /// quotient graph exactly what it scores on the point graph it summarises — each leaf `i`
    /// expanded into `n_i` points, every cross-leaf point pair joined at `w_ij`, none inside a leaf.
    /// Both objectives, several partitions, unequal masses.
    #[test]
    fn the_mass_graph_scores_a_leaf_partition_as_the_point_graph_scores_its_points() {
        let leaves = irregular_graph();
        let mass: Vec<f64> = (0..leaves.len())
            .map(|i| (1 + (i * 7) % 5) as f64)
            .collect();
        let mut quotient = leaves.clone();
        mass_quotient(&mut quotient, &mass);
        let q = Graph::from_adj_sized(quotient, mass.clone());

        let first: Vec<usize> = mass
            .iter()
            .scan(0, |next, &m| {
                let at = *next;
                *next += m as usize;
                Some(at)
            })
            .collect();
        let leaf_of: Vec<usize> = (0..leaves.len())
            .flat_map(|i| std::iter::repeat_n(i, mass[i] as usize))
            .collect();
        let expanded: Vec<Vec<(usize, f64)>> = leaf_of
            .iter()
            .map(|&i| {
                let mut row = Vec::new();
                for &(j, w) in &leaves[i] {
                    row.extend((0..mass[j] as usize).map(|t| (first[j] + t, w)));
                }
                row
            })
            .collect();
        let p = Graph::from_adj(expanded);

        let mut rng = SplitMix64::new(5);
        for _ in 0..6 {
            let part: Vec<usize> = (0..leaves.len())
                .map(|_| (rng.next_u64() % 3) as usize)
                .collect();
            let points: Vec<usize> = leaf_of.iter().map(|&i| part[i]).collect();
            for (obj, gamma) in [(Objective::Modularity, 1.0), (Objective::Cpm, 0.05)] {
                let (a, b) = (
                    quality(&q, obj, gamma, &part),
                    quality(&p, obj, gamma, &points),
                );
                assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} vs {b}");
            }
        }
    }

    /// At unit mass the quotient is the unit graph, so the two must agree label for label.
    #[test]
    fn the_mass_graph_of_unit_leaves_is_the_unit_graph() {
        let mut rng = SplitMix64::new(4);
        let centers = [[0.0, 0.0], [12.0, 0.0], [0.0, 12.0]];
        let (pts, _) = blobs(&mut rng, 120, &centers, 1.5);
        let singles: Vec<crate::feature::Spherical<f64>> = pts
            .iter()
            .map(|p| {
                let mut f = crate::feature::Spherical::new(2);
                f.push(p, 1.0);
                f
            })
            .collect();
        for obj in [Objective::Modularity, Objective::Cpm] {
            let run = |graph| leiden_on(&singles, 1.0, obj, 3, 0.0, 0.0, 2, 4, graph).labels;
            assert_eq!(run(LeafGraph::Unit), run(LeafGraph::Mass));
        }
    }

    /// Four planted communities of five nodes joined in a ring by weak edges. The within-community
    /// weights carry a deterministic jitter so no two candidate moves score exactly alike: the
    /// local move breaks ties by `HashMap` iteration order, which a test must not depend on.
    fn planted_ring() -> (Vec<Vec<(usize, f64)>>, Vec<usize>) {
        let n = 20;
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let link = |adj: &mut Vec<Vec<(usize, f64)>>, i: usize, j: usize, w: f64| {
            adj[i].push((j, w));
            adj[j].push((i, w));
        };
        for c in 0..4 {
            for a in 0..5 {
                for b in (a + 1)..5 {
                    let (i, j) = (c * 5 + a, c * 5 + b);
                    link(&mut adj, i, j, 1.0 + 0.013 * ((i * 7 + j * 11) % 7) as f64);
                }
            }
        }
        for c in 0..4 {
            link(
                &mut adj,
                c * 5 + 4,
                ((c + 1) % 4) * 5,
                0.11 + 0.007 * c as f64,
            );
        }
        let planted: Vec<usize> = (0..n).map(|i| i / 5).collect();
        (adj, planted)
    }

    /// The local move's contract: it returns a partition no single node can improve on, and it
    /// scores at least as well as the planted answer. A corrupted running total of `tot_deg` /
    /// `tot_size` still produces *a* partition -- it just stops being an optimum of the objective
    /// the totals are supposed to describe.
    #[test]
    fn one_level_returns_a_partition_no_single_move_can_improve() {
        let (base, planted) = planted_ring();
        let g = Graph::from_adj(base.clone());
        let init: Vec<usize> = (0..g.len()).collect();
        for (name, obj) in [
            ("modularity", Objective::Modularity),
            ("cpm", Objective::Cpm),
        ] {
            for &gamma in &[0.25_f64, 0.5, 1.0] {
                for seed in [1u64, 17, 99] {
                    let part = one_level(&g, obj, gamma, seed, &init);
                    let ctx = format!("{name} gamma={gamma} seed={seed}");
                    let q = quality(&g, obj, gamma, &part);
                    assert!(
                        q >= quality(&g, obj, gamma, &planted) - 1e-9,
                        "{ctx}: lost to the planted partition ({q} vs {})",
                        quality(&g, obj, gamma, &planted)
                    );
                    for i in 0..g.len() {
                        let mut targets: Vec<usize> =
                            g.adj[i].iter().map(|&(j, _)| part[j]).collect();
                        targets.sort_unstable();
                        targets.dedup();
                        for c in targets {
                            if c == part[i] {
                                continue;
                            }
                            let mut alt = part.clone();
                            alt[i] = c;
                            let alt_q = quality(&g, obj, gamma, &relabel(&alt));
                            assert!(
                                alt_q <= q + 1e-9,
                                "{ctx}: moving {i} to {c} improves {q} -> {alt_q}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The rows graph of ten leaves named by twenty rows, five each. At `γ = 1` and seed 0, leaf
    /// 5's gains to the community of leaves 0 and 1 and to that of leaves 3, 4, 7 and 8 are equal
    /// in the graph's count arithmetic (672/10 000 each), and the rounded running totals scored
    /// whichever one leaf 5 was in a few ulps lower: before the local move compared states, it
    /// moved leaf 5 on every sweep and never returned. Seeds 0, 3, 4, 5 and 7 cycle, every one
    /// with period two; seed 7 enters its cycle after three sweeps, so only the state saved after
    /// four can match.
    fn tied_rows_graph() -> Graph {
        const TOP: [[usize; 5]; 20] = [
            [2, 7, 6, 8, 9],
            [9, 2, 4, 6, 5],
            [9, 0, 6, 2, 1],
            [4, 0, 3, 6, 2],
            [3, 2, 0, 9, 1],
            [4, 9, 7, 6, 3],
            [9, 2, 1, 6, 5],
            [8, 6, 7, 4, 2],
            [7, 0, 1, 4, 5],
            [4, 1, 0, 3, 5],
            [6, 1, 4, 9, 7],
            [8, 4, 5, 7, 6],
            [4, 2, 1, 3, 7],
            [8, 7, 5, 3, 4],
            [4, 6, 1, 3, 7],
            [8, 4, 0, 3, 1],
            [3, 2, 7, 8, 4],
            [6, 9, 3, 1, 7],
            [7, 4, 1, 5, 0],
            [9, 1, 8, 6, 4],
        ];
        let top: Vec<usize> = TOP.iter().flatten().copied().collect();
        Graph::from_adj(RowGraph::from_top(&top, 5, 10).adj)
    }

    #[test]
    fn the_local_move_stops_where_its_rounded_totals_cycle_on_a_tie() {
        // On a thread, so a local move that never stops fails the test rather than hanging it.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let g = tied_rows_graph();
            let init: Vec<usize> = (0..g.len()).collect();
            let parts: Vec<Vec<usize>> = (0..8)
                .map(|seed| one_level(&g, Objective::Modularity, 1.0, seed, &init))
                .collect();
            tx.send(parts)
                .expect("the test thread waits for the partitions");
        });
        let parts = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the local move did not stop");
        // Stopped inside the cycle, the partition is still one no single move improves: the moves
        // that cycled were ties.
        let g = tied_rows_graph();
        for (seed, part) in parts.iter().enumerate() {
            let q = quality(&g, Objective::Modularity, 1.0, part);
            for i in 0..g.len() {
                for &(j, _) in &g.adj[i] {
                    let mut alt = part.clone();
                    alt[i] = part[j];
                    let alt_q = quality(&g, Objective::Modularity, 1.0, &relabel(&alt));
                    assert!(
                        alt_q <= q + 1e-9,
                        "seed {seed}: moving {i} next to {j} improves {q} -> {alt_q}"
                    );
                }
            }
        }
    }

    /// Why the check compares totals and not the partition alone. On this rows graph at `γ = 1`
    /// and seed 4, the fourth sweep ends on the partition the second ended on, with other totals,
    /// and the local move goes on to stop by itself after the sixth, with leaf 3 moved. A check on
    /// the partition alone stopped at the fourth sweep and returned leaf 3 on the other side.
    #[test]
    fn a_partition_that_returns_with_other_totals_does_not_stop_the_local_move() {
        const TOP: [[usize; 5]; 20] = [
            [6, 4, 2, 7, 0],
            [9, 1, 8, 0, 2],
            [4, 1, 5, 8, 2],
            [1, 4, 0, 9, 8],
            [0, 9, 7, 6, 5],
            [4, 1, 7, 3, 5],
            [0, 3, 4, 6, 1],
            [1, 0, 9, 2, 3],
            [9, 3, 0, 6, 2],
            [3, 1, 5, 2, 4],
            [1, 3, 5, 9, 4],
            [6, 0, 1, 9, 7],
            [5, 4, 3, 6, 2],
            [1, 2, 8, 9, 6],
            [5, 9, 4, 8, 2],
            [1, 7, 5, 3, 9],
            [6, 7, 2, 3, 0],
            [1, 9, 5, 4, 3],
            [1, 8, 9, 4, 0],
            [1, 4, 9, 8, 7],
        ];
        let top: Vec<usize> = TOP.iter().flatten().copied().collect();
        let g = Graph::from_adj(RowGraph::from_top(&top, 5, 10).adj);
        let init: Vec<usize> = (0..g.len()).collect();
        assert_eq!(
            one_level(&g, Objective::Modularity, 1.0, 4, &init),
            [0, 1, 0, 0, 1, 1, 0, 0, 1, 1]
        );
    }

    #[test]
    fn same_bits_tells_floats_one_ulp_apart() {
        assert!(same_bits(&[7.84, 3.04], &[7.84, 3.04]));
        assert!(!same_bits(&[7.84, 3.04], &[7.840000000000001, 3.04]));
    }

    /// Resolution has to reach the local move through the null-model totals. Totals stuck at zero
    /// (or negated) leave the gain resolution-free, and the granularity stops responding.
    #[test]
    fn the_resolution_moves_the_local_move_granularity() {
        let (base, _) = planted_ring();
        let g = Graph::from_adj(base);
        let init: Vec<usize> = (0..g.len()).collect();
        for (name, obj) in [
            ("modularity", Objective::Modularity),
            ("cpm", Objective::Cpm),
        ] {
            let counts: Vec<usize> = [0.05_f64, 0.5, 2.0, 8.0, 40.0]
                .iter()
                .map(|&gamma| n_distinct(&one_level(&g, obj, gamma, 5, &init)))
                .collect();
            assert!(
                counts.windows(2).all(|w| w[0] <= w[1]),
                "{name}: granularity is not monotone in the resolution: {counts:?}"
            );
            assert!(
                counts.first() < counts.last(),
                "{name}: the resolution changed nothing: {counts:?}"
            );
        }
    }

    /// A node leaves its singleton only for a *strictly* positive gain. Unit weights and unit node
    /// sizes under CPM at `gamma = 1` make the first merge score exactly `1 - 1·1·1 = 0`, which is
    /// the one input that tells `>` and `>=` apart.
    #[test]
    fn refine_requires_a_strictly_positive_gain_to_leave_a_singleton() {
        let g = Graph::from_adj(two_triangles());
        let part = vec![0, 0, 0, 1, 1, 1];
        for seed in 0..8u64 {
            assert_eq!(
                refine(&g, &part, Objective::Cpm, 1.0, seed),
                (0..6).collect::<Vec<_>>(),
                "seed {seed}: a zero-gain merge was taken"
            );
        }
        // Just below the break-even resolution the same merges are strictly profitable.
        let merged = refine(&g, &part, Objective::Cpm, 0.9, 3);
        assert!(
            n_distinct(&merged) < 6,
            "nothing merged at gamma = 0.9: {merged:?}"
        );
    }

    /// Every refined sub-community must be connected inside the graph -- the property that makes
    /// Leiden's aggregation safe, and the one a corrupted running total breaks first.
    #[test]
    fn every_refined_sub_community_is_connected() {
        let (base, planted) = planted_ring();
        let g = Graph::from_adj(base.clone());
        for (name, obj) in [
            ("modularity", Objective::Modularity),
            ("cpm", Objective::Cpm),
        ] {
            for &gamma in &[0.25_f64, 1.0] {
                for seed in 0..6u64 {
                    let refined = refine(&g, &planted, obj, gamma, seed);
                    assert!(
                        all_communities_connected(&base, &refined),
                        "{name} gamma={gamma} seed={seed}: {refined:?} is disconnected"
                    );
                }
            }
        }
    }
    /// Microclusters whose centres lie on a ring -- so a centre-only affinity links each to its
    /// ring neighbours -- but whose spread alternates between two orthogonal orientations. Only a
    /// geometry-aware affinity can see the second structure.
    fn oriented_ring() -> Vec<crate::feature::Full<f64>> {
        (0..24)
            .map(|i| {
                let t = i as f64 * std::f64::consts::TAU / 24.0;
                let (cx, cy) = (5.0 * t.cos(), 5.0 * t.sin());
                let th = if i % 2 == 0 {
                    0.0
                } else {
                    std::f64::consts::FRAC_PI_2
                };
                let mut cf = crate::feature::Full::new(2);
                for k in 0..12 {
                    let s = (k as f64 - 5.5) * 0.25;
                    let u = ((k % 3) as f64 - 1.0) * 0.03;
                    cf.push(
                        &[
                            cx + s * th.cos() - u * th.sin(),
                            cy + s * th.sin() + u * th.cos(),
                        ],
                        1.0,
                    );
                }
                cf
            })
            .collect()
    }

    /// `leiden` reaches for the log-covariance and tangent terms exactly when their weights are
    /// positive, and for neither otherwise. Nothing in the Rust suite exercised the switch, so a
    /// guard that fired on the wrong side -- or demanded both weights instead of either -- silently
    /// dropped the geometry the caller asked for.
    #[test]
    fn leiden_reaches_for_the_geometry_terms_exactly_when_their_weights_are_positive() {
        let feats = oriented_ring();
        let centers: Vec<Vec<f64>> = feats.iter().map(|f| f.mean().to_vec()).collect();
        let lc = to_f64_tensors(log_covariances(&feats));
        // Rank 1: in a 2-D space a rank-2 tangent basis spans everything, so every pair of
        // subspaces is at Grassmann distance 0 and the term contributes nothing.
        let tg = to_f64_tensors(tangent_bases(&feats, 1));
        let (w, seed, gamma, rank) = (0.8_f64, 7u64, 1.0_f64, 1usize);

        let routes = [
            (
                (0.0, 0.0),
                detect(
                    &knn_affinity::<f64>(&centers),
                    gamma,
                    Objective::Modularity,
                    seed,
                ),
            ),
            (
                (w, 0.0),
                detect(
                    &knn_affinity_geo::<f64>(&centers, Some((&lc, w)), None),
                    gamma,
                    Objective::Modularity,
                    seed,
                ),
            ),
            (
                (0.0, w),
                detect(
                    &knn_affinity_geo::<f64>(&centers, None, Some((&tg, w))),
                    gamma,
                    Objective::Modularity,
                    seed,
                ),
            ),
            (
                (w, w),
                detect(
                    &knn_affinity_geo::<f64>(&centers, Some((&lc, w)), Some((&tg, w))),
                    gamma,
                    Objective::Modularity,
                    seed,
                ),
            ),
        ];
        for ((cw, tw), want) in &routes {
            assert_eq!(
                &leiden(&feats, gamma, Objective::Modularity, seed, *cw, *tw, rank).labels,
                want,
                "cov_weight = {cw}, tangent_weight = {tw}"
            );
        }
        // Each geometry route has to actually move the answer, or the assertions above are
        // vacuous -- a guard that never fires reads exactly like one that always does.
        assert_ne!(routes[0].1, routes[1].1, "cov_weight changed nothing");
        assert_ne!(routes[0].1, routes[2].1, "tangent_weight changed nothing");
        assert_ne!(routes[0].1, routes[3].1, "neither weight changed anything");
    }
    /// Two identical calls must agree. They did not: `refine` picked its target sub-community by
    /// scanning a `HashMap`, whose iteration order comes from a per-instance random seed, and the
    /// strict `>` kept whichever tied candidate happened to come first. `leiden`'s `seed` only
    /// ever controlled the node visit order, so nothing pinned the tie-break.
    #[test]
    fn detect_is_reproducible_within_a_process() {
        let (base, _) = planted_ring();
        assert_eq!(
            detect(&base, 1.0, Objective::Modularity, 7),
            detect(&base, 1.0, Objective::Modularity, 7),
            "planted ring: same seed, same graph, different answer"
        );
        // A symmetric ring of microclusters is where the ties are: every node sees the same gain
        // toward either side of it.
        let feats = oriented_ring();
        let centers: Vec<Vec<f64>> = feats.iter().map(|f| f.mean().to_vec()).collect();
        let g = knn_affinity::<f64>(&centers);
        assert_eq!(
            detect(&g, 1.0, Objective::Modularity, 7),
            detect(&g, 1.0, Objective::Modularity, 7),
            "oriented ring: same seed, same graph, different answer"
        );
        assert_eq!(
            leiden(&feats, 1.0, Objective::Modularity, 7, 0.0, 0.0, 2).labels,
            detect(&g, 1.0, Objective::Modularity, 7),
            "leiden disagrees with its own pipeline"
        );
    }
    /// A weighted random graph with a wide degree spread and no planted structure, so the
    /// null-model correction -- not the raw edge weight -- decides almost every move. `planted_ring`
    /// cannot serve here: its blocks are so much denser than the links between them that the greedy
    /// recovers them whatever the totals say, which is exactly why a corrupted total hid in it.
    fn irregular_graph() -> Vec<Vec<(usize, f64)>> {
        let n = 22;
        let mut rng = SplitMix64::new(0xc0ff_ee11);
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for a in 0..n {
            for b in (a + 1)..n {
                let p = (92 - 3 * (a + b) as i64).clamp(6, 92) as u64;
                if rng.next_u64() % 100 < p {
                    let w = 0.2 + (rng.next_u64() % 20) as f64 * 0.1;
                    adj[a].push((b, w));
                    adj[b].push((a, w));
                }
            }
        }
        adj
    }

    /// `one_level` with the null-model totals recomputed from the whole graph at every node instead
    /// of carried incrementally. Same visit order, same candidate order, same strict `>`; the only
    /// difference is that nothing is remembered between steps, so a corrupted running total shows
    /// up as a different greedy trajectory rather than as a partition that still looks plausible.
    fn reference_one_level(
        g: &Graph,
        obj: Objective,
        gamma: f64,
        seed: u64,
        init: &[usize],
    ) -> Vec<usize> {
        let n = g.len();
        let mut comm = init.to_vec();
        let order = shuffled(n, seed);
        loop {
            let mut moved = false;
            for &i in &order {
                let ci = comm[i];
                let nc = comm.iter().max().map_or(0, |&x| x + 1);
                let (mut td, mut ts) = (vec![0.0; nc], vec![0.0; nc]);
                for v in 0..n {
                    if v != i {
                        td[comm[v]] += g.degree[v];
                        ts[comm[v]] += g.size[v];
                    }
                }
                let mut w_to: std::collections::BTreeMap<usize, f64> =
                    std::collections::BTreeMap::new();
                for &(j, w) in &g.adj[i] {
                    *w_to.entry(comm[j]).or_insert(0.0) += w;
                }
                let sc = |c: usize| {
                    gain(
                        obj,
                        gamma,
                        g.two_m,
                        w_to.get(&c).copied().unwrap_or(0.0),
                        g.degree[i],
                        g.size[i],
                        td[c],
                        ts[c],
                    )
                };
                let mut best_c = ci;
                let mut best = sc(ci);
                for &c in w_to.keys() {
                    let s = sc(c);
                    if s > best {
                        best = s;
                        best_c = c;
                    }
                }
                if best_c != ci {
                    comm[i] = best_c;
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        relabel(&comm)
    }

    /// `refine` with the same treatment: sub-community totals recomputed rather than carried.
    fn reference_refine(
        g: &Graph,
        part: &[usize],
        obj: Objective,
        gamma: f64,
        seed: u64,
    ) -> Vec<usize> {
        let n = g.len();
        let mut refined: Vec<usize> = (0..n).collect();
        let mut singleton = vec![true; n];
        for &v in &shuffled(n, seed ^ 0x9e37_79b9) {
            if !singleton[v] {
                continue;
            }
            let cv = part[v];
            let (mut td, mut ts) = (vec![0.0; n], vec![0.0; n]);
            for u in 0..n {
                if u != v {
                    td[refined[u]] += g.degree[u];
                    ts[refined[u]] += g.size[u];
                }
            }
            let mut w_to: std::collections::BTreeMap<usize, f64> =
                std::collections::BTreeMap::new();
            for &(j, w) in &g.adj[v] {
                if part[j] == cv {
                    *w_to.entry(refined[j]).or_insert(0.0) += w;
                }
            }
            let mut best_c = refined[v];
            let mut best = 0.0;
            for (&c, &w) in &w_to {
                let s = gain(obj, gamma, g.two_m, w, g.degree[v], g.size[v], td[c], ts[c]);
                if s > best {
                    best = s;
                    best_c = c;
                }
            }
            if best_c != refined[v] {
                refined[v] = best_c;
                singleton[best_c] = false;
            }
        }
        relabel(&refined)
    }

    /// The running totals are the whole null model. Nothing compared them against a recomputation,
    /// so an initial total left at zero -- or negated, or divided instead of subtracted -- still
    /// produced a partition that reads as plausible: connected, resolution-responsive, and a local
    /// optimum of *something*. It is just no longer a local optimum of the stated objective.
    #[test]
    fn the_running_null_model_totals_match_a_from_scratch_recomputation() {
        let (ring, _) = planted_ring();
        let mut moved_any = 0usize;
        for (gname, base) in [("planted ring", ring), ("irregular", irregular_graph())] {
            let g = Graph::from_adj(base);
            let n = g.len();
            // Three seed partitions, because an initial total is only a genuine sum when a
            // community holds more than one node -- from all-singletons the first pass rebuilds
            // them anyway, and `detect` seeds every level above the first from the previous one.
            let inits: [(&str, Vec<usize>); 3] = [
                ("singletons", (0..n).collect()),
                ("blocks", (0..n).map(|i| i / 5).collect()),
                ("halves", (0..n).map(|i| i / (n / 2)).collect()),
            ];
            for (name, obj) in [
                ("modularity", Objective::Modularity),
                ("cpm", Objective::Cpm),
            ] {
                for &gamma in &[0.1_f64, 0.5, 1.0, 3.0] {
                    for seed in [1u64, 17, 99, 2024] {
                        for (iname, init) in &inits {
                            let ctx =
                                format!("{gname} {name} gamma={gamma} seed={seed} init={iname}");
                            let part = one_level(&g, obj, gamma, seed, init);
                            assert_eq!(
                                part,
                                reference_one_level(&g, obj, gamma, seed, init),
                                "{ctx}: local move"
                            );
                            assert_eq!(
                                refine(&g, &part, obj, gamma, seed),
                                reference_refine(&g, &part, obj, gamma, seed),
                                "{ctx}: refinement"
                            );
                            if n_distinct(&part) < n {
                                moved_any += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            moved_any > 16,
            "the sweep hardly ever left the all-singleton partition: {moved_any}"
        );
    }

    /// A symmetric 3-community sparse SBM: rate `a/n` inside a community, `b/n` between, labels in
    /// contiguous node-id blocks. Each block pair gets exactly `round(pairs · rate)` distinct edges
    /// drawn uniformly -- a G(n, m)-style SBM, whose edge count differs from the Bernoulli one by
    /// O(√m) and in nothing detection depends on.
    fn sbm3(n: usize, a: f64, b: f64, seed: u64) -> (Vec<Vec<(usize, f64)>>, Vec<usize>) {
        let block = n / 3;
        let n = 3 * block;
        let mut rng = SplitMix64::new(seed);
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        for p in 0..3 {
            for q in p..3 {
                let (pairs, rate) = if p == q {
                    ((block * (block - 1) / 2) as f64, a)
                } else {
                    ((block * block) as f64, b)
                };
                let m = (pairs * rate / n as f64).round() as usize;
                let mut drawn = 0;
                while drawn < m {
                    let u = p * block + (rng.next_u64() % block as u64) as usize;
                    let v = q * block + (rng.next_u64() % block as u64) as usize;
                    if u != v && seen.insert((u.min(v), u.max(v))) {
                        adj[u].push((v, 1.0));
                        adj[v].push((u, 1.0));
                        drawn += 1;
                    }
                }
            }
        }
        (adj, (0..n).map(|i| i / block).collect())
    }

    /// `(a, b)` at signal `s = (a − b)²/(3(a + 2b))` and mean degree `c = (a + 2b)/3`. Weak recovery
    /// is possible iff `s > 1` (the Kesten–Stigum line, exact for three communities).
    fn sbm_rates(c: f64, s: f64) -> (f64, f64) {
        let t = (c * s).sqrt();
        (c + 2.0 * t, c - t)
    }

    /// `detect` on the same graph with its node ids shuffled, labels mapped back: the leak-free
    /// reference for a graph whose communities sit in contiguous id blocks.
    fn detect_shuffled(base: &[Vec<(usize, f64)>], seed: u64) -> Vec<usize> {
        let perm = shuffled(base.len(), seed ^ 0x5eed);
        let mut moved: Vec<Vec<(usize, f64)>> = vec![Vec::new(); base.len()];
        for (i, row) in base.iter().enumerate() {
            moved[perm[i]] = row.iter().map(|&(j, w)| (perm[j], w)).collect();
        }
        let lab = detect(&moved, 1.0, Objective::Modularity, seed);
        perm.iter().map(|&p| lab[p]).collect()
    }

    /// Planted-partition controls on the symmetric sparse 3-community SBM at mean degree 6, its
    /// communities in contiguous node-id blocks. Below the Kesten–Stigum line `s = 1` every
    /// estimator's expected overlap tends to chance (three-state reconstruction preprint, OpenAI,
    /// 2026-09-25, Corollary 1.2), so at `s = 0.6` an ARI above the finite-n floor can only have come
    /// from the node ids. Far above it the core has to find the blocks.
    ///
    /// Thresholds from `measure_sbm_detection` and these seeds at n = 3000: the floor at `s = 0.6`
    /// reads 0.0015 / 0.0015 / 0.0021 (graph seeds 0..40: mean 0.0021, sd 0.0007, max 0.0037) and
    /// scales like 5/n (median 0.0048 at n = 1500, which is why n is not smaller), with shuffled ids
    /// reading the same; `s = 5` reads 0.8466 / 0.8715 / 0.8863. A local move started from id blocks
    /// of 100 nodes reads 0.0070–0.0138 over those 40 graphs and fails here; blocks of 50
    /// (0.0022–0.0061) overlap the floor, so a leak that weak is below what n = 3000 can resolve.
    #[test]
    fn leiden_on_a_planted_partition_neither_leaks_node_ids_nor_misses_a_strong_signal() {
        const N: usize = 3000;
        for seed in 0u64..3 {
            let (a, b) = sbm_rates(6.0, 0.6);
            let (base, truth) = sbm3(N, a, b, seed);
            let below = ari(&detect(&base, 1.0, Objective::Modularity, seed), &truth);
            assert!(
                below < 0.005,
                "s = 0.6, seed {seed}: ARI {below:.4} is above the no-information floor"
            );
            let (a, b) = sbm_rates(6.0, 5.0);
            let (base, truth) = sbm3(N, a, b, seed);
            let above = ari(&detect(&base, 1.0, Objective::Modularity, seed), &truth);
            assert!(
                above > 0.75,
                "s = 5, seed {seed}: ARI {above:.4}, the planted blocks were not recovered"
            );
        }
    }

    /// FNV-1a over the labels, so a test can pin a partition in one number.
    fn fnv1a(labels: &[usize]) -> u64 {
        labels.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &l| {
            (l as u64).to_le_bytes().iter().fold(h, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
            })
        })
    }

    /// One pass is the 1.0 algorithm, bit for bit. The digests were taken from `detect` before the
    /// pass loop existed, on unit-weight SBM graphs, so they hold on every platform: the graph
    /// carries no floating-point input that a SIMD kernel could round differently.
    #[test]
    fn one_pass_keeps_the_released_labels() {
        let pinned: [(f64, u64, Objective, f64, u64); 6] = [
            (0.6, 0, Objective::Modularity, 1.0, 0xacd4_88c3_27b4_c126),
            (4.0, 0, Objective::Modularity, 1.0, 0xf830_2a6c_8052_92ee),
            (4.0, 1, Objective::Modularity, 1.0, 0x9b7f_ec32_5986_ec27),
            (4.0, 2, Objective::Modularity, 1.0, 0xdba1_5c79_663d_c2a1),
            (5.0, 1, Objective::Modularity, 1.0, 0x2f52_25be_bce7_128c),
            (4.0, 0, Objective::Cpm, 0.002, 0xd77d_3088_b623_8840),
        ];
        for (s, seed, obj, gamma, want) in pinned {
            let (a, b) = sbm_rates(6.0, s);
            let (base, _) = sbm3(3000, a, b, seed);
            let (one, passes) = detect_passes(&base, gamma, obj, seed, 1);
            assert_eq!(fnv1a(&one), want, "s = {s}, seed = {seed}: one pass moved");
            assert_eq!(passes, 1);
            assert_eq!(
                detect_passes(&base, gamma, obj, seed, 0),
                (one, 1),
                "0 is read as 1"
            );
        }
    }

    /// Passes after the first, on the 3-community SBM at mean degree 6 and n = 3000. One pass reads
    /// ARI 0.587 / 0.697 / 0.657 at `s = 4` (graph seeds 0/1/2); two read 0.897 / 0.893 / 0.931, and
    /// until stable 0.908 / 0.933 / 0.933 after 12 / 11 / 7 passes. Modularity never falls from one
    /// pass to the next, and the last pass returns its own input. Below the threshold (`s = 0.6`)
    /// iterating raises modularity by fitting noise, 0.385 to 0.423, and recovers nothing: ARI stays
    /// at the 0.002 floor through the 19--21 passes it takes to settle. The negative control runs
    /// to the end on one graph only, to keep the debug-build suite fast.
    #[test]
    fn later_passes_recover_what_one_pass_misses_and_never_lower_the_modularity() {
        const N: usize = 3000;
        let cases = [
            (4.0, 0u64, true),
            (4.0, 1, true),
            (4.0, 2, true),
            (0.6, 0, true),
            (0.6, 1, false),
            (0.6, 2, false),
        ];
        for (s, seed, to_the_end) in cases {
            let (a, b) = sbm_rates(6.0, s);
            let (base, truth) = sbm3(N, a, b, seed);
            let ctx = format!("s = {s}, seed = {seed}");
            let signal = s > 1.0;
            let mut labels = detect(&base, 1.0, Objective::Modularity, seed);
            let mut q = modularity(&base, &labels, 1.0);
            let mut passes = 1;
            loop {
                let next = detect_from(
                    &base,
                    1.0,
                    Objective::Modularity,
                    pass_seed(seed, passes),
                    &labels,
                );
                passes += 1;
                let q_next = modularity(&base, &next, 1.0);
                assert!(
                    q_next >= q - 1e-12,
                    "{ctx}: pass {passes} lowered Q {q} -> {q_next}"
                );
                q = q_next;
                let stable = next == labels;
                labels = next;
                if passes == 2 {
                    let two = ari(&labels, &truth);
                    assert!(
                        if signal { two >= 0.85 } else { two < 0.005 },
                        "{ctx}: two passes read ARI {two:.4}"
                    );
                    if !to_the_end {
                        break;
                    }
                }
                if stable {
                    break;
                }
                assert!(passes < 60, "{ctx}: not stable after {passes} passes");
            }
            if !to_the_end {
                continue;
            }
            let last = ari(&labels, &truth);
            assert!(
                if signal { last >= 0.88 } else { last < 0.005 },
                "{ctx}: until stable reads ARI {last:.4}"
            );
            if seed == 0 {
                assert_eq!(
                    detect_passes(&base, 1.0, Objective::Modularity, seed, 1000),
                    (labels, passes),
                    "{ctx}: the pass loop disagrees with the reference loop"
                );
            }
        }
    }

    /// ARI, modularity and community count after one pass, two passes and until stable, per graph
    /// seed, on the 3-community SBM at mean degree 6. Also reports whether modularity ever fell
    /// from one pass to the next.
    ///
    /// `cargo test --release --lib clustering::community::tests::measure_sbm_passes -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement harness, not a check"]
    fn measure_sbm_passes() {
        let ns: Vec<usize> = std::env::var("SBM_NS")
            .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
            .unwrap_or_else(|_| vec![3000, 30000]);
        for n in ns {
            for s in [0.6, 3.0, 4.0, 5.0] {
                let (a, b) = sbm_rates(6.0, s);
                for seed in 0u64..3 {
                    let (base, truth) = sbm3(n, a, b, seed);
                    let mut labels = detect(&base, 1.0, Objective::Modularity, seed);
                    let mut row = format!("n={n} s={s:.1} seed={seed}");
                    let mut q_prev = modularity(&base, &labels, 1.0);
                    let mut fell = 0usize;
                    row += &format!(
                        " | p1 ARI {:+.4} Q {:.4} k {}",
                        ari(&labels, &truth),
                        q_prev,
                        n_distinct(&labels)
                    );
                    let mut passes = 1;
                    while passes < 200 {
                        let next = detect_from(
                            &base,
                            1.0,
                            Objective::Modularity,
                            pass_seed(seed, passes),
                            &labels,
                        );
                        passes += 1;
                        let q = modularity(&base, &next, 1.0);
                        if q < q_prev - 1e-12 {
                            fell += 1;
                        }
                        q_prev = q;
                        let stable = next == labels;
                        labels = next;
                        if passes == 2 {
                            row += &format!(
                                " | p2 ARI {:+.4} Q {:.4} k {}",
                                ari(&labels, &truth),
                                q,
                                n_distinct(&labels)
                            );
                        }
                        if stable {
                            break;
                        }
                    }
                    row += &format!(
                        " | stable@{passes} ARI {:+.4} Q {:.4} k {} | Q fell {fell}x",
                        ari(&labels, &truth),
                        q_prev,
                        n_distinct(&labels)
                    );
                    println!("{row}");
                }
            }
        }
    }

    /// Modularity-Leiden on the 3-community SBM along the signal `s` at mean degree 6: median over
    /// graph seeds 0/1/2 (the `detect` seed is the graph seed) of the ARI with the node ids as drawn
    /// (communities in contiguous blocks), the ARI with the ids shuffled, and the community count.
    ///
    /// `cargo test --release --lib clustering::community::tests::measure_sbm_detection -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement harness, not a check"]
    fn measure_sbm_detection() {
        let median = |mut v: Vec<f64>| {
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            v[v.len() / 2]
        };
        for n in [1500usize, 3000, 6000, 12000, 30000] {
            println!("\nn = {n}, mean degree 6");
            println!("    s       a       b   ARI(blocks)  ARI(shuffled)  communities");
            for s in [0.6, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
                let (a, b) = sbm_rates(6.0, s);
                let (mut blocks, mut shuf, mut comms) = (Vec::new(), Vec::new(), Vec::new());
                for seed in 0u64..3 {
                    let (base, truth) = sbm3(n, a, b, seed);
                    let lab = detect(&base, 1.0, Objective::Modularity, seed);
                    blocks.push(ari(&lab, &truth));
                    comms.push(n_distinct(&lab) as f64);
                    shuf.push(ari(&detect_shuffled(&base, seed), &truth));
                }
                println!(
                    "{s:>5.1} {a:>7.3} {b:>7.3} {:>+12.4} {:>+14.4} {:>12}",
                    median(blocks),
                    median(shuf),
                    median(comms)
                );
            }
        }
    }

    /// Every pair of leaves a row names gains `1/s²`, and a leaf's mass is its share `count/s`.
    #[test]
    fn the_rows_graph_counts_each_pair_of_leaves_a_row_names() {
        // Three rows naming two leaves each, over four leaves; leaf 3 is named by no row.
        let g = RowGraph::from_top(&[0, 1, 1, 0, 1, 2], 2, 4);
        assert_eq!(g.adj[0], vec![(1, 0.5)]);
        assert_eq!(g.adj[1], vec![(0, 0.5), (2, 0.25)]);
        assert_eq!(g.adj[2], vec![(1, 0.25)]);
        assert!(g.adj[3].is_empty());
        assert_eq!(g.mass, vec![1.0, 1.5, 0.5, 0.0]);
    }

    /// `n` rows, each naming `s` distinct leaves of `m`, row after row.
    fn random_names(rng: &mut SplitMix64, n: usize, s: usize, m: usize) -> Vec<usize> {
        let mut top = Vec::with_capacity(n * s);
        for _ in 0..n {
            let mut row: Vec<usize> = Vec::new();
            while row.len() < s {
                let j = (rng.next_u64() % m as u64) as usize;
                if !row.contains(&j) {
                    row.push(j);
                }
            }
            top.extend(row);
        }
        top
    }

    /// Counted one row at a time, the streamed graph is the batch graph of the same names,
    /// adjacency order included, so the head reads the same graph either way.
    #[test]
    fn rows_counted_as_they_arrive_give_the_graph_counted_at_once() {
        let mut rng = SplitMix64::new(11);
        let (s, m) = (ROW_GRAPH_LEAVES, 40);
        let top = random_names(&mut rng, 300, s, m);
        let mut counts = RowCounts::default();
        for row in top.chunks_exact(s) {
            counts.add(row, m);
        }
        assert_eq!(counts.graph(), RowGraph::from_top(&top, s, m));
        let (named, pairs) = counts.arrays();
        assert_eq!(named.iter().sum::<u64>(), 300 * s as u64);
        assert_eq!(
            pairs.iter().map(|p| p.2).sum::<u64>(),
            300 * (s * (s - 1) / 2) as u64
        );
    }

    /// Following a merge map moves every count where a recount of the moved names puts it: each
    /// name maps on its own, a pair whose two leaves merged becomes a loop and is dropped, and a
    /// leaf that went nowhere takes its counts with it. Counts after two maps equal counts after
    /// their composition.
    #[test]
    fn following_the_moves_equals_recounting_the_moved_names() {
        let mut rng = SplitMix64::new(12);
        for case in 0..50 {
            let s = ROW_GRAPH_LEAVES;
            let m = 8 + (rng.next_u64() % 40) as usize;
            let top = random_names(&mut rng, 200, s, m);
            let mut counts = RowCounts::default();
            for row in top.chunks_exact(s) {
                counts.add(row, m);
            }
            // A merge map onto `after` leaves, every few cases with a leaf that went nowhere.
            let after = 2 + (rng.next_u64() % (m as u64 - 1)) as usize;
            let mut moves: Vec<usize> = (0..m)
                .map(|_| (rng.next_u64() % after as u64) as usize)
                .collect();
            if case % 4 == 0 {
                moves[case % m] = crate::tree::ENTRY_GONE;
            }
            counts.follow(&moves, after);

            let mut recount = RowCounts {
                named: vec![0; after],
                ..RowCounts::default()
            };
            for row in top.chunks_exact(s) {
                let moved: Vec<usize> = row
                    .iter()
                    .map(|&a| moves[a])
                    .filter(|&a| a != crate::tree::ENTRY_GONE)
                    .collect();
                for &a in &moved {
                    recount.named[a] += 1;
                }
                for (x, &a) in moved.iter().enumerate() {
                    for &b in moved[x + 1..].iter().filter(|&&b| b != a) {
                        *recount.pairs.entry(pair(a, b)).or_insert(0) += 1;
                    }
                }
            }
            assert_eq!(counts, recount, "case {case}");

            let further: Vec<usize> = (0..after).map(|a| a / 2).collect();
            let mut twice = counts.clone();
            twice.follow(&further, after.div_ceil(2));
            let composed: Vec<usize> = moves
                .iter()
                .map(|&a| further.get(a).copied().unwrap_or(crate::tree::ENTRY_GONE))
                .collect();
            let mut original = RowCounts::default();
            for row in top.chunks_exact(s) {
                original.add(row, m);
            }
            original.follow(&composed, after.div_ceil(2));
            assert_eq!(twice, original, "case {case}");
        }
    }

    /// The exact scan answers with the `k` nearest leaves, nearest first and ties to the lower
    /// index, whether it runs whole or split across threads.
    #[test]
    fn nearest_leaves_are_the_exact_top_k_with_ties_to_the_lower_index() {
        let mut rng = SplitMix64::new(13);
        for (m, dim) in [(7usize, 3usize), (40, 2), (900, 200)] {
            // Coordinates on a coarse grid, so distances tie often.
            let micros: Vec<Spherical<f64>> = (0..m)
                .map(|_| {
                    let x: Vec<f64> = (0..dim).map(|_| (rng.next_u64() % 4) as f64).collect();
                    let mut f = Spherical::new(dim);
                    f.push(&x, 1.0);
                    f
                })
                .collect();
            for _ in 0..20 {
                let x: Vec<f64> = (0..dim).map(|_| (rng.next_u64() % 4) as f64).collect();
                let mut want: Vec<(f64, usize)> = micros
                    .iter()
                    .enumerate()
                    .map(|(j, f)| (sq_euclidean(&x, f.mean()), j))
                    .collect();
                want.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let want: Vec<usize> = want.iter().take(5).map(|&(_, j)| j).collect();
                assert_eq!(nearest_leaves(&micros, &x, 5), want, "m {m} dim {dim}");
            }
        }
    }

    #[cfg(feature = "persistence")]
    #[test]
    fn row_counts_survive_a_file_and_a_corrupt_list_is_refused() {
        let mut rng = SplitMix64::new(14);
        let top = random_names(&mut rng, 100, ROW_GRAPH_LEAVES, 30);
        let mut counts = RowCounts::default();
        for row in top.chunks_exact(ROW_GRAPH_LEAVES) {
            counts.add(row, 30);
        }
        let mut bytes = Vec::new();
        ciborium::into_writer(&counts, &mut bytes).unwrap();
        let back: RowCounts = ciborium::from_reader(bytes.as_slice()).unwrap();
        assert_eq!(back, counts);

        let bad = [
            vec![(3, 3, 1)],
            vec![(4, 3, 1)],
            vec![(1, 30, 1)],
            vec![(1, 2, 0)],
            vec![(1, 2, 1), (1, 2, 1)],
            vec![(1, 3, 1), (1, 2, 1)],
        ];
        for pairs in bad {
            let file = RowCountsFile {
                named: vec![1; 30],
                pairs: pairs.clone(),
            };
            let mut bytes = Vec::new();
            ciborium::into_writer(&file, &mut bytes).unwrap();
            let got: Result<RowCounts, _> = ciborium::from_reader(bytes.as_slice());
            assert!(got.is_err(), "{pairs:?} was accepted");
        }
    }

    /// The graph Leiden runs on leaves out `BᵀB`'s diagonal and raises γ by `s/(s − 1)`; that must
    /// rank every partition as modularity on the whole of `BᵀB` does. The two scores differ by the
    /// loops' weight, which no partition moves, so the difference between any two partitions is
    /// the same under both.
    #[test]
    fn dropping_the_loops_and_raising_gamma_ranks_partitions_as_the_full_product_does() {
        let (s, m, gamma) = (3usize, 6usize, 1.3);
        let mut rng = SplitMix64::new(9);
        let mut top = Vec::new();
        for _ in 0..40 {
            let mut row: Vec<usize> = Vec::new();
            while row.len() < s {
                let j = (rng.next_u64() % m as u64) as usize;
                if !row.contains(&j) {
                    row.push(j);
                }
            }
            top.extend(row);
        }
        // The full product, loops included.
        let mut full = vec![vec![0.0; m]; m];
        for row in top.chunks_exact(s) {
            for &a in row {
                for &b in row {
                    full[a][b] += 1.0 / (s * s) as f64;
                }
            }
        }
        let score = |w: &dyn Fn(usize, usize) -> f64, g: f64, labels: &[usize]| {
            let deg: Vec<f64> = (0..m).map(|i| (0..m).map(|j| w(i, j)).sum()).collect();
            let two_m: f64 = deg.iter().sum();
            let mut inside = 0.0;
            for i in 0..m {
                for j in 0..m {
                    if labels[i] == labels[j] {
                        inside += w(i, j);
                    }
                }
            }
            let mut tot = vec![0.0; m];
            for i in 0..m {
                tot[labels[i]] += deg[i];
            }
            inside - g * tot.iter().map(|t| t * t).sum::<f64>() / two_m
        };
        let graph = RowGraph::from_top(&top, s, m);
        let loopless = |i: usize, j: usize| {
            graph.adj[i]
                .iter()
                .find(|&&(k, _)| k == j)
                .map_or(0.0, |&(_, w)| w)
        };
        let with_loops = |i: usize, j: usize| full[i][j];
        let raised = gamma * s as f64 / (s as f64 - 1.0);
        let parts: [&[usize]; 3] = [
            &[0, 0, 0, 1, 1, 1],
            &[0, 1, 2, 0, 1, 2],
            &[0, 0, 1, 1, 2, 3],
        ];
        for p in &parts[1..] {
            let a = score(&with_loops, gamma, p) - score(&with_loops, gamma, parts[0]);
            let b = score(&loopless, raised, p) - score(&loopless, raised, parts[0]);
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    /// Three blobs, rows naming their nearest leaves: the rows graph finds the blobs without `k`,
    /// on the exact leaf neighbours and on the index's.
    #[test]
    fn leiden_on_the_rows_graph_discovers_separated_blobs() {
        let mut rng = SplitMix64::new(4);
        let centers = [[0.0, 0.0], [12.0, 0.0], [0.0, 12.0]];
        let (pts, truth) = blobs(&mut rng, 300, &centers, 0.5);
        let (micros, p2m) = grid_micros(&pts, 1.0);
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        for degree in [0, 8] {
            let s = ROW_GRAPH_LEAVES.min(micros.len());
            let top = row_top_leaves(&micros, &flat, &p2m, s, degree, 1);
            assert_eq!(top.len(), pts.len() * s);
            let graph = RowGraph::from_top(&top, s, micros.len());
            let labels = leiden_rows(&micros, &graph, Gamma::Fixed(1.0), 1, 1).labels;
            let pred: Vec<usize> = p2m.iter().map(|&m| labels[m]).collect();
            assert!(ari(&pred, &truth) > 0.95, "degree {degree}");
        }
    }

    /// A row's first leaf is the nearest of its candidates, and its leaves are distinct.
    #[test]
    fn a_row_names_its_nearest_candidate_leaves_once_each() {
        let mut rng = SplitMix64::new(2);
        let (pts, _) = blobs(&mut rng, 200, &[[0.0, 0.0], [6.0, 0.0]], 1.0);
        let (micros, p2m) = grid_micros(&pts, 0.7);
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let top = row_top_leaves(&micros, &flat, &p2m, 5, 0, 1);
        for (r, row) in top.chunks_exact(5).enumerate() {
            let mut sorted = row.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), 5);
            let d = |j: usize| sq_euclidean(&pts[r], micros[j].mean());
            assert!(row.windows(2).all(|w| d(w[0]) <= d(w[1])));
            // Its own grid cell holds it, so nothing is nearer than the first leaf named.
            assert!(d(row[0]) <= d(p2m[r]));
        }
    }

    /// A row's nearest leaf is the nearest of all leaves, the lower index of equals, whatever
    /// leaf the descent named: the rows head labels a training row by it, without a second search.
    #[test]
    fn a_rows_nearest_leaf_is_the_nearest_of_all_leaves_from_any_hint() {
        let mut rng = SplitMix64::new(5);
        let (pts, _) = blobs(&mut rng, 200, &[[0.0, 0.0], [6.0, 0.0]], 1.0);
        let (micros, _) = grid_micros(&pts, 0.7);
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let picker = RowPicker::new(&micros, 5, 0, 1);
        let mut found = RowLeaves::default();
        // In two blocks, the second hinted at the last leaf rather than the first.
        let half = pts.len() / 2;
        found.append(picker.top(&flat[..2 * half], &vec![0; half]));
        found.append(picker.top(&flat[2 * half..], &vec![micros.len() - 1; pts.len() - half]));
        assert_eq!(found.top.len(), 5 * pts.len());
        assert_eq!(found.nearest.len(), pts.len());
        for (x, &own) in pts.iter().zip(&found.nearest) {
            let d = |j: usize| sq_euclidean(x, micros[j].mean());
            let want = (0..micros.len())
                .min_by(|&a, &b| d(a).partial_cmp(&d(b)).unwrap())
                .unwrap();
            assert_eq!(own, want);
        }
    }

    /// Each neighbour list holds `k` entries, not the `m − 1` the scan ranked: the lists live for
    /// the whole row pass, and at 4 000 leaves an unreleased scan buffer each is 256 MB.
    #[test]
    fn a_leaf_neighbour_list_keeps_no_more_than_k_entries() {
        let mut rng = SplitMix64::new(3);
        let (pts, _) = blobs(&mut rng, 200, &[[0.0, 0.0], [6.0, 0.0]], 1.0);
        let (micros, _) = grid_micros(&pts, 0.4);
        assert!(micros.len() > 40);
        for degree in [0, 8] {
            for list in leaf_neighbours(&micros, 5, degree, 1) {
                assert_eq!(list.len(), 5);
                assert!(list.capacity() <= 8, "capacity {}", list.capacity());
            }
        }
    }

    /// A leaf no row names has no edge, and would stand alone as a community no training row is
    /// in; it takes its nearest named leaf's community instead.
    #[test]
    fn a_leaf_no_row_names_joins_its_nearest_named_leaf() {
        let mut rng = SplitMix64::new(4);
        let (pts, _) = blobs(&mut rng, 100, &[[0.0, 0.0], [12.0, 0.0]], 0.5);
        let (mut micros, p2m) = grid_micros(&pts, 1.0);
        let mut stray = crate::feature::Spherical::new(2);
        stray.push(&[12.5, 0.5], 1.0);
        micros.push(stray);
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let s = ROW_GRAPH_LEAVES;
        let top = row_top_leaves(&micros[..micros.len() - 1], &flat, &p2m, s, 0, 1);
        let graph = RowGraph::from_top(&top, s, micros.len());
        let labels = leiden_rows(&micros, &graph, Gamma::Fixed(1.0), 1, 1).labels;
        let last = micros.len() - 1;
        let nearest = (0..last)
            .min_by(|&a, &b| {
                let d = |j: usize| sq_euclidean(micros[last].mean(), micros[j].mean());
                d(a).partial_cmp(&d(b)).unwrap()
            })
            .unwrap();
        assert_eq!(labels[last], labels[nearest]);
        assert_eq!(n_distinct(&labels), n_distinct(&labels[..last]));
    }

    /// No resolution gives `k` counted communities: one with `k` of any size beats one nearer `k`
    /// in counted communities alone, because `to_k` can bring only the first to `k`.
    #[test]
    fn the_resolution_search_prefers_a_partition_to_k_can_complete() {
        // 1 000 leaves of unit mass, so a community counts at 5 leaves. Below γ = 4 the graph cuts
        // into four large communities (4 counted, 4 in all); from γ = 4 into three large ones and
        // three single leaves (3 counted, 6 in all).
        let mass = vec![1.0; 1000];
        let run = |gamma: f64| -> Vec<usize> {
            if gamma < 4.0 {
                (0..1000).map(|i| i / 250).collect()
            } else {
                (0..1000)
                    .map(|i| if i < 3 { 3 + i } else { (i - 3) / 333 })
                    .collect()
            }
        };
        let (labels, gamma) = for_k(5, &mass, run);
        assert!(gamma >= 4.0, "kept γ = {gamma}");
        assert_eq!(distinct_communities(&labels), 6);
        assert_eq!(counted_communities(&labels, &mass), 3);
    }

    /// A community counts toward a requested number only at 0.5 % of the mass or more.
    #[test]
    fn a_community_under_half_a_percent_of_the_mass_is_not_counted() {
        let mass = [100.0, 100.0, 0.9, 99.1];
        assert_eq!(counted_communities(&[0, 1, 2, 2], &mass), 3);
        // 0.9 of 300 is 0.3 %: a community of that leaf alone does not count.
        assert_eq!(counted_communities(&[0, 1, 2, 1], &mass), 2);
        assert_eq!(counted_communities(&[0, 0, 0, 0], &mass), 1);
    }

    /// Six touching blobs, so both graphs are connected: asked for fewer communities than γ = 1
    /// finds, or more, the search returns that many on both graph kinds. (On a disconnected graph
    /// no resolution merges two components, and the nearest count is the answer.)
    #[test]
    fn the_resolution_search_returns_the_requested_number_of_communities() {
        let mut rng = SplitMix64::new(4);
        let centers = [
            [0.0, 0.0],
            [4.0, 0.0],
            [0.0, 4.0],
            [4.0, 4.0],
            [8.0, 0.0],
            [8.0, 4.0],
        ];
        let (pts, _) = blobs(&mut rng, 200, &centers, 1.0);
        let (micros, p2m) = grid_micros(&pts, 0.8);
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let mass = leaf_mass(&micros);
        let s = ROW_GRAPH_LEAVES;
        let graph = RowGraph::from_top(
            &row_top_leaves(&micros, &flat, &p2m, s, 0, 1),
            s,
            micros.len(),
        );
        for k in [2, 4, 6, 9] {
            let unit = leiden_on_degree(
                &micros,
                Gamma::ForK(k),
                Objective::Modularity,
                1,
                0.0,
                0.0,
                2,
                1,
                LeafGraph::Unit,
                0,
            )
            .labels;
            assert_eq!(counted_communities(&unit, &mass), k, "unit graph, k = {k}");
            assert_eq!(n_distinct(&unit), k, "unit graph, k = {k}");
            let rows = leiden_rows(&micros, &graph, Gamma::ForK(k), 1, 1).labels;
            assert_eq!(counted_communities(&rows, &mass), k, "rows graph, k = {k}");
            assert_eq!(n_distinct(&rows), k, "rows graph, k = {k}");
        }
    }

    /// Three blobs far apart, each its own component of both graphs, with a few stray points
    /// between them. Asked for fewer communities than there are components, or for more, the
    /// search returns exactly that many labels, strays and components included.
    #[test]
    fn the_resolution_search_returns_k_labels_across_components_and_strays() {
        let mut rng = SplitMix64::new(9);
        let centers = [[0.0, 0.0], [40.0, 0.0], [0.0, 40.0]];
        let (mut pts, _) = blobs(&mut rng, 300, &centers, 1.0);
        pts.extend([[20.0, 0.0], [0.0, 20.0], [20.0, 20.0], [12.0, 30.0]].map(|p| p.to_vec()));
        let (micros, p2m) = grid_micros(&pts, 0.8);
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let s = ROW_GRAPH_LEAVES;
        let graph = RowGraph::from_top(
            &row_top_leaves(&micros, &flat, &p2m, s, 0, 1),
            s,
            micros.len(),
        );
        for k in [1, 2, 3, 5] {
            let unit = leiden_on_degree(
                &micros,
                Gamma::ForK(k),
                Objective::Modularity,
                1,
                0.0,
                0.0,
                2,
                1,
                LeafGraph::Unit,
                0,
            )
            .labels;
            assert_eq!(n_distinct(&unit), k, "unit graph, k = {k}");
            let rows = leiden_rows(&micros, &graph, Gamma::ForK(k), 1, 1).labels;
            assert_eq!(n_distinct(&rows), k, "rows graph, k = {k}");
        }
    }

    /// Three Gaussian blobs in the plane, with no count given: `γ = 1` cuts each blob into
    /// patches whose borders move with the seed, and the stability rule reads the graph as a
    /// mesh, the patches as arbitrary, and returns the blobs.
    #[test]
    fn the_stable_resolution_finds_planar_blobs_that_gamma_one_cuts_into_patches() {
        let mut rng = SplitMix64::new(5);
        let (pts, truth) = blobs(&mut rng, 2000, &[[0.0, 0.0], [8.0, 0.0], [4.0, 7.0]], 1.0);
        let (micros, p2m) = grid_micros(&pts, 0.1);
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let s = ROW_GRAPH_LEAVES;
        let graph = RowGraph::from_top(
            &row_top_leaves(&micros, &flat, &p2m, s, 0, 1),
            s,
            micros.len(),
        );
        assert!(two_hop_growth(&graph.adj) < MESH_GROWTH);
        let rows = |labels: &[usize]| p2m.iter().map(|&m| labels[m]).collect::<Vec<_>>();
        for seed in 1..=9 {
            let fixed = rows(&leiden_rows(&micros, &graph, Gamma::Fixed(1.0), seed, 1).labels);
            assert!(
                ari(&fixed, &truth) < 0.2,
                "seed {seed}: γ = 1 cuts the blobs"
            );
            let stable = rows(&leiden_rows(&micros, &graph, Gamma::Stable, seed, 1).labels);
            assert!(ari(&stable, &truth) > 0.9, "seed {seed}");
        }
    }

    /// A graph whose neighbourhoods grow fast is not a mesh: the rule returns the `γ = 1`
    /// partition at the caller's seed and runs nothing else.
    #[test]
    fn a_graph_that_grows_fast_keeps_gamma_one_and_runs_once() {
        let (m, mut rng) = (3000, SplitMix64::new(8));
        let mut edges = Vec::new();
        for i in 0..m {
            for _ in 0..6 {
                let j = (rng.next_u64() % m as u64) as usize;
                if j != i
                    && !edges
                        .iter()
                        .any(|&(a, b, _)| (a, b) == (i.min(j), i.max(j)))
                {
                    edges.push((i.min(j), i.max(j), 1.0));
                }
            }
        }
        let adj = undirected(m, &edges);
        assert!(two_hop_growth(&adj) >= MESH_GROWTH);
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let run = |gamma: f64, seed: u64| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (0..m)
                .map(|i| (i + seed as usize) % 7 + 10 * usize::from(gamma < 1.0))
                .collect()
        };
        let labels = stable_rows(&adj, &vec![1.0; m], 4, run);
        assert_eq!(labels, run(1.0, 4));
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    /// The decision on a mesh, with a scripted Leiden on a ring of 200 leaves. `γ = 1` partitions
    /// that agree are kept. Partitions that disagree give way to the largest resolution below 1
    /// whose seeds agree within the slack of the best-agreeing cut, at the caller's seed; a cut
    /// into one community is never a candidate.
    #[test]
    fn on_a_mesh_the_rule_keeps_an_agreed_cut_and_otherwise_takes_the_largest_agreeing_one() {
        let m = 200;
        let ring = undirected(
            m,
            &(0..m).map(|i| (i, (i + 1) % m, 1.0)).collect::<Vec<_>>(),
        );
        assert!(two_hop_growth(&ring) < MESH_GROWTH);
        let mass = vec![1.0; m];
        let step = |gamma: f64| (-2.0 * gamma.log2()).round() as u32;
        let arcs = |pieces: usize, shift: usize| -> Vec<usize> {
            (0..m).map(|i| ((i + shift) % m) * pieces / m).collect()
        };
        // Agreed at γ = 1: kept, whatever lies below.
        let agreed = stable_rows(&ring, &mass, 3, |_, _| arcs(10, 0));
        assert_eq!(agreed, arcs(10, 0));
        // γ = 1 and the first four steps below it shift by 9 leaves per seed; steps 5 and 6 halve
        // the ring, off by one leaf per seed; steps 7–11 halve it exactly; the rest is one
        // community. The best agreement is 1, and step 5 is the largest resolution within 0.05.
        let script = |gamma: f64, seed: u64| -> Vec<usize> {
            let s = seed as usize;
            match step(gamma) {
                0..=4 => arcs(8, 9 * s),
                5 | 6 => arcs(2, s % 2),
                7..=11 => arcs(2, 0),
                _ => vec![0; m],
            }
        };
        let picked = stable_rows(&ring, &mass, 6, script);
        assert_eq!(picked, script(0.5_f64.powf(2.5), 6));
        let agree = agreement(
            &(6..11)
                .map(|s| script(0.5_f64.powf(2.5), s))
                .collect::<Vec<_>>(),
            &mass,
        );
        assert!((1.0 - STABLE_SLACK..1.0).contains(&agree), "{agree}");
        assert!(
            agreement(&(6..11).map(|s| script(1.0, s)).collect::<Vec<_>>(), &mass) < STABLE_AT_ONE
        );
    }

    /// Two hops from a leaf of a ring reach five leaves against three; on a complete graph they
    /// reach nothing new; a leaf with no edge is not read.
    #[test]
    fn two_hop_growth_counts_the_leaves_two_hops_away_against_one() {
        let ring = undirected(
            12,
            &(0..12).map(|i| (i, (i + 1) % 12, 1.0)).collect::<Vec<_>>(),
        );
        assert!((two_hop_growth(&ring) - 5.0 / 3.0).abs() < 1e-12);
        let mut pairs = Vec::new();
        for i in 0..6 {
            for j in i + 1..6 {
                pairs.push((i, j, 0.5));
            }
        }
        let complete_and_alone = undirected(7, &pairs);
        assert!((two_hop_growth(&complete_and_alone) - 1.0).abs() < 1e-12);
    }

    /// The weighted index is the plain index of the rows the leaves stand for, names do not
    /// matter, and a leaf of no mass is not read.
    #[test]
    fn the_weighted_ari_is_the_ari_of_the_rows_the_leaves_stand_for() {
        let a = [0, 0, 1, 1, 2, 2, 2];
        let b = [5, 1, 1, 1, 0, 0, 9];
        let mass = [3.0, 1.0, 2.0, 4.0, 1.0, 5.0, 0.0];
        let expand = |labels: &[usize]| -> Vec<usize> {
            labels
                .iter()
                .zip(mass)
                .flat_map(|(&l, w)| std::iter::repeat_n(l, w as usize))
                .collect()
        };
        let want = ari(&expand(&a), &expand(&b));
        assert!((weighted_ari(&a, &b, &mass) - want).abs() < 1e-12);
        let renamed: Vec<usize> = a.iter().map(|&l| 7 - l).collect();
        assert!((weighted_ari(&renamed, &b, &mass) - want).abs() < 1e-12);
        assert!((weighted_ari(&a, &a, &mass) - 1.0).abs() < 1e-12);
    }

    /// One-coordinate leaves of the given positions and masses.
    fn line_leaves(at: &[(f64, f64)]) -> Vec<Spherical<f64>> {
        at.iter()
            .map(|&(x, w)| {
                let mut f = Spherical::new(1);
                f.push(&[x], w);
                f
            })
            .collect()
    }

    /// An undirected graph from its edge list.
    fn undirected(n: usize, edges: &[(usize, usize, f64)]) -> Vec<Vec<(usize, f64)>> {
        let mut adj = vec![Vec::new(); n];
        for &(i, j, w) in edges {
            adj[i].push((j, w));
            adj[j].push((i, w));
        }
        adj
    }

    #[test]
    fn a_community_under_the_floor_joins_the_one_it_shares_most_weight_with() {
        // Leaves 0–1 and 2–3 hold 100 each; leaf 4 holds 0.1 and is a community of its own,
        // tied to leaf 3 by more weight than to leaf 0 although it sits nearer leaf 0.
        let f = line_leaves(&[
            (0.0, 50.0),
            (1.0, 50.0),
            (10.0, 50.0),
            (11.0, 50.0),
            (2.0, 0.1),
        ]);
        let adj = undirected(5, &[(0, 1, 1.0), (2, 3, 1.0), (4, 0, 0.2), (4, 3, 0.3)]);
        let mass = leaf_mass(&f);
        assert_eq!(
            to_k(&f, &adj, 1.0, &mass, vec![0, 0, 1, 1, 2], 2),
            [0, 0, 1, 1, 1]
        );
        // With equal weight to both, or with no edge at all, the nearer centroid decides.
        let tied = undirected(5, &[(0, 1, 1.0), (2, 3, 1.0), (4, 0, 0.3), (4, 3, 0.3)]);
        assert_eq!(
            to_k(&f, &tied, 1.0, &mass, vec![0, 0, 1, 1, 2], 2),
            [0, 0, 1, 1, 0]
        );
        let none = undirected(5, &[(0, 1, 1.0), (2, 3, 1.0)]);
        assert_eq!(
            to_k(&f, &none, 1.0, &mass, vec![0, 0, 1, 1, 2], 2),
            [0, 0, 1, 1, 0]
        );
    }

    #[test]
    fn short_of_k_the_heaviest_small_communities_are_kept() {
        // Two pairs of 200 pass the floor; the singletons of 0.2 and 0.1 do not. Asked for three,
        // the heavier singleton is kept and the lighter joins the nearest centroid kept, which is
        // that singleton's; asked for four, both are kept.
        let f = line_leaves(&[
            (0.0, 100.0),
            (1.0, 100.0),
            (10.0, 100.0),
            (11.0, 100.0),
            (20.0, 0.2),
            (30.0, 0.1),
        ]);
        let adj = undirected(6, &[(0, 1, 1.0), (2, 3, 1.0)]);
        let mass = leaf_mass(&f);
        let labels = vec![0, 0, 1, 1, 2, 3];
        assert_eq!(
            to_k(&f, &adj, 1.0, &mass, labels.clone(), 3),
            [0, 0, 1, 1, 2, 2]
        );
        assert_eq!(to_k(&f, &adj, 1.0, &mass, labels.clone(), 4), labels);
        // Asked for more than the partition holds, it comes back as it is.
        assert_eq!(to_k(&f, &adj, 1.0, &mass, labels.clone(), 9), labels);
    }

    #[test]
    fn counted_communities_over_k_merge_where_modularity_loses_least() {
        // Three pairs in a chain: the middle pair shares 0.5 with the right one and 0.05 with
        // the left one, so the merge to two communities joins the middle and the right.
        let f = line_leaves(&[
            (0.0, 1.0),
            (1.0, 1.0),
            (5.0, 1.0),
            (6.0, 1.0),
            (9.0, 1.0),
            (9.5, 1.0),
        ]);
        let adj = undirected(
            6,
            &[
                (0, 1, 1.0),
                (2, 3, 1.0),
                (4, 5, 1.0),
                (1, 2, 0.05),
                (3, 4, 0.5),
            ],
        );
        let mass = leaf_mass(&f);
        let labels = vec![0, 0, 1, 1, 2, 2];
        assert_eq!(
            to_k(&f, &adj, 1.0, &mass, labels.clone(), 2),
            [0, 0, 1, 1, 1, 1]
        );
        assert_eq!(to_k(&f, &adj, 1.0, &mass, labels.clone(), 1), [0; 6]);
        // Asked for as many or more, the partition comes back as it is.
        assert_eq!(to_k(&f, &adj, 1.0, &mass, labels.clone(), 3), labels);
        assert_eq!(to_k(&f, &adj, 1.0, &mass, labels.clone(), 7), labels);
    }

    #[test]
    fn components_over_k_merge_by_wards_criterion() {
        // No edges between the three pairs. The light pair at 10 is nearest the middle one, so
        // "the lightest joins its nearest" would put it there; Ward's criterion merges the two
        // heavy pairs a distance 1 apart instead (cost 10·10/20 · 1 against 10·1/11 · 81).
        let f = line_leaves(&[
            (0.0, 5.0),
            (0.0, 5.0),
            (1.0, 5.0),
            (1.0, 5.0),
            (10.0, 0.5),
            (10.0, 0.5),
        ]);
        let adj = undirected(6, &[(0, 1, 1.0), (2, 3, 1.0), (4, 5, 1.0)]);
        let mass = leaf_mass(&f);
        assert_eq!(
            to_k(&f, &adj, 1.0, &mass, vec![0, 0, 1, 1, 2, 2], 2),
            [0, 0, 0, 0, 1, 1]
        );
    }
}
