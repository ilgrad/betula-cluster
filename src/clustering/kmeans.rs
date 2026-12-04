//! Weighted k-means on leaf clustering features.
//!
//! Each feature is a weighted point at its mean `μ_i` with weight `n_i`. Initialisation is
//! weighted k-means++; iterations are **Hamerly-accelerated exact Lloyd** (triangle-inequality
//! bounds skip redundant distance computations without changing the output). The reported inertia
//! is the true SSE of the underlying points, including within-feature spread:
//! `Σ_i [S_i + n_i‖μ_i − c‖²]`. [`kmeans_auto`] picks `k` automatically by BIC; the recursive
//! splitter that shares its score lives in [`super::xmeans`].

use crate::clustering::rng::SplitMix64;
use crate::feature::ClusterFeature;
use crate::kernels::sq_euclidean;
use crate::types::Real;

/// Result of a k-means run over features.
pub struct KMeans<R: Real> {
    /// Cluster index per input feature.
    pub labels: Vec<usize>,
    /// Cluster centres.
    pub centers: Vec<Vec<R>>,
    /// Total within-cluster sum of squares (includes within-feature spread).
    pub inertia: R,
}

/// Number of k-means++ restarts the k-means family takes when the caller names none. EM is not the
/// only non-convex head: Lloyd converges to a local optimum of the inertia, and the restart keeps
/// the lowest of `n_init` draws. Four is the measured knee for the *cost*, not for the quality —
/// `bench/RESULTS.md` records what 25 buys on MNIST.
pub const KMEANS_N_INIT: usize = 4;

/// Cluster `features` into `k` groups. Runs `n_init` k-means++ restarts and keeps the lowest
/// inertia; each restart runs up to `max_iter` Lloyd iterations.
pub fn kmeans<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    k: usize,
    max_iter: usize,
    n_init: usize,
    seed: u64,
) -> KMeans<R> {
    assert!(k >= 1, "k must be >= 1");
    assert!(features.len() >= k, "need at least k features");
    let dim = features[0].dim();
    let means: Vec<Vec<R>> = features.iter().map(|f| f.mean().to_vec()).collect();
    let weights: Vec<R> = features.iter().map(|f| f.weight()).collect();
    let ssd: Vec<R> = features.iter().map(|f| f.ssd()).collect();

    // Only k-means++ reads the generator, so drawing every start before any Lloyd run gives each
    // restart the start it had when they ran in turn; the runs are then independent.
    let mut rng = SplitMix64::new(seed);
    let inits: Vec<Vec<Vec<R>>> = (0..n_init.max(1))
        .map(|_| kmeans_plus_plus(&means, &weights, &ssd, k, &mut rng))
        .collect();
    let run = |init| lloyd_hamerly(&means, &weights, &ssd, init, max_iter, dim);
    #[cfg(feature = "parallel")]
    let runs: Vec<KMeans<R>> = {
        use rayon::prelude::*;
        inits.into_par_iter().map(run).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let runs: Vec<KMeans<R>> = inits.into_iter().map(run).collect();
    // In restart order, so the first of equally low inertias wins as it did serially.
    let mut best: Option<KMeans<R>> = None;
    for res in runs {
        match &best {
            Some(b) if res.inertia >= b.inertia => {}
            _ => best = Some(res),
        }
    }
    best.expect("at least one init")
}

/// Why a constrained run could not produce a valid labelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintError {
    /// A must-link group is itself cannot-linked: the constraints contradict and no labelling of any
    /// `k` can satisfy them.
    Contradiction,
    /// The greedy assignment reached a dead end at this `k` (e.g. more mutually cannot-linked groups
    /// than clusters). COP-KMeans is greedy, so this can also fire on instances that *are* satisfiable
    /// under a different order — raise `k` or relax constraints.
    Infeasible,
}

fn uf_find(parent: &mut [usize], x: usize) -> usize {
    let mut r = x;
    while parent[r] != r {
        r = parent[r];
    }
    let mut c = x;
    while parent[c] != r {
        let next = parent[c];
        parent[c] = r;
        c = next;
    }
    r
}

/// COP-KMeans (Wagstaff et al., ICML 2001) over weighted clustering features. `must` / `cannot` are
/// index pairs into `features`. Must-link is transitively closed into groups ("chunklets") assigned
/// as a unit; each greedy assignment step places a chunklet in its nearest centre that violates no
/// cannot-link with chunklets already there. Returns one cluster label per feature, or a typed error
/// when the constraints cannot be met. `n_init` restarts (different k-means++ seeds) are tried and the
/// feasible run with the lowest true SSE (`Σ_i [S_i + n_i‖μ_i − c‖²]`) is kept.
#[allow(clippy::too_many_arguments)]
pub fn cop_kmeans<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    k: usize,
    must: &[(usize, usize)],
    cannot: &[(usize, usize)],
    max_iter: usize,
    n_init: usize,
    seed: u64,
) -> Result<Vec<usize>, ConstraintError> {
    assert!(!features.is_empty(), "need at least one feature");
    let n = features.len();
    let dim = features[0].dim();

    // 1) Must-link transitive closure → chunklets, compacted to dense ids 0..g.
    let mut parent: Vec<usize> = (0..n).collect();
    for &(a, b) in must {
        if a < n && b < n {
            let (ra, rb) = (uf_find(&mut parent, a), uf_find(&mut parent, b));
            if ra != rb {
                parent[ra] = rb;
            }
        }
    }
    let mut root = vec![0usize; n];
    for (i, r) in root.iter_mut().enumerate() {
        *r = uf_find(&mut parent, i);
    }
    let mut remap = vec![usize::MAX; n];
    let mut g = 0;
    for &r in &root {
        if remap[r] == usize::MAX {
            remap[r] = g;
            g += 1;
        }
    }
    let chunk_of: Vec<usize> = root.iter().map(|&r| remap[r]).collect();

    // 2) Chunklet weighted centroid + total weight (the weighted mean of its member features).
    let mut cw = vec![R::zero(); g];
    let mut csum = vec![vec![R::zero(); dim]; g];
    for (i, f) in features.iter().enumerate() {
        let c = chunk_of[i];
        let w = f.weight();
        cw[c] = cw[c] + w;
        for (s, &v) in csum[c].iter_mut().zip(f.mean()) {
            *s = *s + w * v;
        }
    }
    let cmean: Vec<Vec<R>> = (0..g)
        .map(|c| {
            if cw[c] > R::zero() {
                csum[c].iter().map(|&s| s / cw[c]).collect()
            } else {
                vec![R::zero(); dim]
            }
        })
        .collect();

    let css = chunklet_scatter(features, &chunk_of, &cmean, g);

    // 3) Cannot-link lifted to chunklets; a within-chunklet cannot-link contradicts a must-link.
    let mut cl_adj: Vec<Vec<usize>> = vec![Vec::new(); g];
    for &(a, b) in cannot {
        if a >= n || b >= n {
            continue;
        }
        let (ca, cb) = (chunk_of[a], chunk_of[b]);
        if ca == cb {
            return Err(ConstraintError::Contradiction);
        }
        cl_adj[ca].push(cb);
        cl_adj[cb].push(ca);
    }
    for adj in &mut cl_adj {
        adj.sort_unstable();
        adj.dedup();
    }

    let k = k.min(g).max(1);
    // Assign heaviest chunklets first (most data to place well); id tiebreak keeps it deterministic.
    let mut order: Vec<usize> = (0..g).collect();
    order.sort_by(|&i, &j| {
        cw[j]
            .partial_cmp(&cw[i])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(i.cmp(&j))
    });

    let mut rng = SplitMix64::new(seed);
    let mut best: Option<(R, Vec<usize>)> = None; // (inertia, chunk → centre)
    for _ in 0..n_init.max(1) {
        let mut centers = kmeans_plus_plus(&cmean, &cw, &css, k, &mut rng);
        let mut assign = vec![usize::MAX; g];
        let mut feasible = true;
        // COP-KMeans is reached through `fit_constrained`, not `fit_head`, and a zero-iteration
        // run would return the `usize::MAX` sentinel assignment rather than a labelling.
        for _ in 0..max_iter.max(1) {
            let mut members: Vec<Vec<usize>> = vec![Vec::new(); k];
            let mut next = vec![usize::MAX; g];
            let mut placed_all = true;
            for &ch in &order {
                let mut cand: Vec<(R, usize)> = (0..k)
                    .map(|c| (sq_euclidean(&cmean[ch], &centers[c]), c))
                    .collect();
                cand.sort_by(|a, b| {
                    a.0.partial_cmp(&b.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.1.cmp(&b.1))
                });
                let pick = cand.into_iter().find_map(|(_, c)| {
                    let conflict = members[c]
                        .iter()
                        .any(|&m| cl_adj[ch].binary_search(&m).is_ok());
                    (!conflict).then_some(c)
                });
                match pick {
                    Some(c) => {
                        next[ch] = c;
                        members[c].push(ch);
                    }
                    None => {
                        placed_all = false;
                        break;
                    }
                }
            }
            if !placed_all {
                feasible = false;
                break;
            }
            let changed = next != assign;
            assign = next;
            if !changed {
                break;
            }
            update_centers(&mut centers, &cmean, &cw, &assign, dim);
        }
        if !feasible {
            continue;
        }
        let mut inertia = R::zero();
        for (i, f) in features.iter().enumerate() {
            let c = assign[chunk_of[i]];
            inertia = inertia + f.ssd() + f.weight() * sq_euclidean(f.mean(), &centers[c]);
        }
        match &best {
            Some((bi, _)) if inertia >= *bi => {}
            _ => best = Some((inertia, assign)),
        }
    }

    let (_, assign) = best.ok_or(ConstraintError::Infeasible)?;
    Ok(chunk_of.iter().map(|&c| assign[c]).collect())
}

/// Scatter of each chunklet about its own centroid, by König–Huygens: every member contributes its
/// own `S_i` plus the displacement of its mean from the chunklet centroid. With no must-links a
/// chunklet is a single feature and this returns its `ssd` unchanged, which is what makes
/// [`cop_kmeans`] seed identically to [`kmeans`] on an unconstrained instance.
fn chunklet_scatter<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    chunk_of: &[usize],
    cmean: &[Vec<R>],
    g: usize,
) -> Vec<R> {
    let mut css = vec![R::zero(); g];
    for (i, f) in features.iter().enumerate() {
        let c = chunk_of[i];
        css[c] = css[c] + f.ssd() + f.weight() * sq_euclidean(f.mean(), &cmean[c]);
    }
    css
}

/// **Greedy** weighted k-means++ (Arthur–Vassilvitskii; scikit-learn's default since 1.0). Each new
/// centre samples `n_trials = 2 + ⌊ln k⌋` candidates ∝ the leaf's own contribution to the potential
/// and keeps the one that most reduces the total `Σ_i [S_i + n_i‖μ_i − c‖²]`, at ~`ln k`× the (already
/// negligible) init cost over the `M ≪ N` leaves. Usually, not always, better than single-candidate
/// sampling: on six leaf sets × seeds 0–4 it gave the lower post-Lloyd SSE in 26 of 30 runs (covtype
/// the exception, 2 of 5). Its worst case is *worse* — `O(ℓ³ log³ k)` with `ℓ` trials against plain
/// k-means++'s `O(log k)` (Grunau, Özüdoğru, Rozhoň & Tětek, arXiv:2207.07949) — and its advantage is
/// proved for well-separated Gaussian-like data at `ℓ = Θ(log k)` (Chen, Im, Moseley et al., NeurIPS
/// 2025).
///
/// The sampling weight is the **exact** CF-adapted potential of Lang's Eq. 5.4, `S_i + n_i·D²_i`, not
/// the `n_i·D²_i` of point-level k-means++: a leaf that sits on a chosen centre still carries `S_i` of
/// scatter, and dropping it makes such a leaf unsamplable however wide it is. The greedy candidate
/// score inside the trial loop needs no such term — it differs from the exact potential by `Σ_i S_i`,
/// which is constant in the candidate.
pub(crate) fn kmeans_plus_plus<R: Real>(
    means: &[Vec<R>],
    weights: &[R],
    ssd: &[R],
    k: usize,
    rng: &mut SplitMix64,
) -> Vec<Vec<R>> {
    let to_f = |r: R| r.to_f64().unwrap_or(0.0);
    let mut centers = Vec::with_capacity(k);
    let w0: Vec<f64> = weights.iter().map(|&w| to_f(w)).collect();
    let s0: Vec<f64> = ssd.iter().map(|&s| to_f(s)).collect();
    centers.push(means[weighted_pick(&w0, rng)].clone());

    // d2[i] = squared distance of point i to the nearest chosen centre.
    let mut d2: Vec<f64> = means
        .iter()
        .map(|m| to_f(sq_euclidean(m, &centers[0])))
        .collect();
    let n_trials = 2 + (k as f64).ln().floor().max(0.0) as usize;
    while centers.len() < k {
        let probs: Vec<f64> = w0
            .iter()
            .zip(&d2)
            .zip(&s0)
            .map(|((&w, &d), &s)| s + w * d)
            .collect();
        // Sample `n_trials` candidates ∝ S + weight·D²; keep the one giving the lowest resulting potential.
        let mut best = usize::MAX;
        let mut best_pot = f64::INFINITY;
        for _ in 0..n_trials {
            let cand = weighted_pick(&probs, rng);
            let mut pot = 0.0;
            for (i, m) in means.iter().enumerate() {
                pot += w0[i] * to_f(sq_euclidean(m, &means[cand])).min(d2[i]);
            }
            if pot < best_pot {
                best_pot = pot;
                best = cand;
            }
        }
        for (di, m) in d2.iter_mut().zip(means) {
            let nd = to_f(sq_euclidean(m, &means[best]));
            if nd < *di {
                *di = nd;
            }
        }
        centers.push(means[best].clone());
    }
    centers
}

pub(crate) fn weighted_pick(probs: &[f64], rng: &mut SplitMix64) -> usize {
    let total: f64 = probs.iter().sum();
    if total <= 0.0 {
        return (rng.next_u64() as usize) % probs.len();
    }
    let mut r = rng.next_f64() * total;
    for (i, &p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return i;
        }
    }
    probs.len() - 1
}

/// Brute-force exact Lloyd — kept as the reference implementation that [`lloyd_hamerly`] is tested
/// against (the accelerated version must produce identical output).
///
/// It ends with an assignment step, so the labels it returns are nearest to the centres it returns
/// at **any** `max_iter`, not only at convergence. Without that the two implementations pair the
/// steps differently at a hard cutoff — `[E, M] × iters` returns the labels of the *previous*
/// centres, where Hamerly's `E + [M, E] × iters` returns the current ones — and the equivalence
/// only held because the test ran at `max_iter = 100`.
#[cfg(test)]
fn lloyd<R: Real>(
    means: &[Vec<R>],
    weights: &[R],
    ssd: &[R],
    mut centers: Vec<Vec<R>>,
    max_iter: usize,
    dim: usize,
) -> KMeans<R> {
    let n = means.len();
    let k = centers.len();
    let mut labels = vec![usize::MAX; n];

    for _ in 0..max_iter {
        let mut changed = false;
        for (i, m) in means.iter().enumerate() {
            let mut best = 0;
            let mut bd = sq_euclidean(m, &centers[0]);
            for (c, center) in centers.iter().enumerate().skip(1) {
                let d = sq_euclidean(m, center);
                if d < bd {
                    bd = d;
                    best = c;
                }
            }
            if labels[i] != best {
                labels[i] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }

        let mut sums = vec![vec![R::zero(); dim]; k];
        let mut wsum = vec![R::zero(); k];
        for (i, m) in means.iter().enumerate() {
            let l = labels[i];
            wsum[l] = wsum[l] + weights[i];
            for (s, &v) in sums[l].iter_mut().zip(m) {
                *s = *s + weights[i] * v;
            }
        }
        for (c, ws) in wsum.iter().enumerate() {
            if *ws > R::zero() {
                for d in 0..dim {
                    centers[c][d] = sums[c][d] / *ws;
                }
            }
        }
    }

    // The closing E-step: after the last M-step the labels are one iteration stale, and a caller
    // that predicts from `centers` would disagree with them.
    for (i, m) in means.iter().enumerate() {
        let mut best = 0;
        let mut bd = sq_euclidean(m, &centers[0]);
        for (c, center) in centers.iter().enumerate().skip(1) {
            let d = sq_euclidean(m, center);
            if d < bd {
                bd = d;
                best = c;
            }
        }
        labels[i] = best;
    }

    let mut inertia = R::zero();
    for (i, m) in means.iter().enumerate() {
        inertia = inertia + ssd[i] + weights[i] * sq_euclidean(m, &centers[labels[i]]);
    }
    KMeans {
        labels,
        centers,
        inertia,
    }
}

/// Nearest and second-nearest centre to `m`; returns `(index, sq-dist nearest, sq-dist 2nd)`.
fn nearest_two<R: Real>(m: &[R], centers: &[Vec<R>]) -> (usize, R, R) {
    let mut best = 0;
    let mut d1 = sq_euclidean(m, &centers[0]);
    let mut d2 = R::infinity();
    for (c, center) in centers.iter().enumerate().skip(1) {
        let d = sq_euclidean(m, center);
        if d < d1 {
            d2 = d1;
            d1 = d;
            best = c;
        } else if d < d2 {
            d2 = d;
        }
    }
    (best, d1, d2)
}

/// Weighted centroid update: `centre_c = (Σ_{i∈c} w_i μ_i) / Σ_{i∈c} w_i`.
fn update_centers<R: Real>(
    centers: &mut [Vec<R>],
    means: &[Vec<R>],
    weights: &[R],
    labels: &[usize],
    dim: usize,
) {
    let k = centers.len();
    let mut sums = vec![vec![R::zero(); dim]; k];
    let mut wsum = vec![R::zero(); k];
    for (i, m) in means.iter().enumerate() {
        let l = labels[i];
        wsum[l] = wsum[l] + weights[i];
        for (s, &v) in sums[l].iter_mut().zip(m) {
            *s = *s + weights[i] * v;
        }
    }
    for (c, ws) in wsum.iter().enumerate() {
        if *ws > R::zero() {
            for d in 0..dim {
                centers[c][d] = sums[c][d] / *ws;
            }
        }
    }

    // Reseed an empty cluster from the worst-served leaf, as the spherical head does. A cluster that
    // loses its last member is otherwise stranded: nothing moves its centre again, it keeps losing the
    // assignment race, and the run silently returns fewer than `k` clusters while reporting success.
    // Measured on 20-newsgroups TF-IDF at `n_clusters=20`: **14 non-empty clusters** and ARI 0.017,
    // against 20 and 0.085 once the stranded centres are restarted. Reseeding on the leaf currently
    // furthest from its own centre is the choice that buys the most inertia per relocation.
    if wsum.iter().any(|w| *w <= R::zero()) {
        let mut served: Vec<R> = means
            .iter()
            .enumerate()
            .map(|(i, m)| weights[i] * sq_euclidean(m, &centers[labels[i]]))
            .collect();
        for c in 0..k {
            if wsum[c] > R::zero() {
                continue;
            }
            let worst = argmax(&served);
            centers[c].copy_from_slice(&means[worst]);
            served[worst] = R::neg_infinity(); // don't reseed two clusters onto the same leaf
        }
    }
}

fn argmax<R: Real>(v: &[R]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate().skip(1) {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// Hamerly-accelerated **exact** Lloyd: per-point upper/lower distance bounds skip the full centre
/// scan whenever an assignment provably cannot change (triangle inequality). The output is
/// identical to brute [`lloyd`] from the same initialisation — only faster — and that holds at any
/// `max_iter`, not only after convergence, because both end on an assignment step: the labels
/// returned are the ones nearest to the centres returned, which is what `predict` assumes.
fn lloyd_hamerly<R: Real>(
    means: &[Vec<R>],
    weights: &[R],
    ssd: &[R],
    mut centers: Vec<Vec<R>>,
    max_iter: usize,
    dim: usize,
) -> KMeans<R> {
    let n = means.len();
    let k = centers.len();
    let mut labels = vec![0usize; n];
    let mut upper = vec![R::zero(); n]; // upper bound on distance to the assigned centre
    let mut lower = vec![R::zero(); n]; // lower bound on distance to the closest *other* centre
    for (i, m) in means.iter().enumerate() {
        let (a, d1, d2) = nearest_two(m, &centers);
        labels[i] = a;
        upper[i] = d1.sqrt();
        lower[i] = d2.sqrt();
    }

    for _ in 0..max_iter {
        let mut next = centers.clone();
        update_centers(&mut next, means, weights, &labels, dim);
        let drift: Vec<R> = (0..k)
            .map(|c| sq_euclidean(&centers[c], &next[c]).sqrt())
            .collect();
        let max_drift = drift.iter().copied().fold(R::zero(), R::max);
        centers = next;

        let mut changed = false;
        for i in 0..n {
            upper[i] = upper[i] + drift[labels[i]];
            lower[i] = lower[i] - max_drift;
            if upper[i] <= lower[i] {
                continue; // assignment provably unchanged
            }
            upper[i] = sq_euclidean(&means[i], &centers[labels[i]]).sqrt(); // tighten then recheck
            if upper[i] <= lower[i] {
                continue;
            }
            let (a, d1, d2) = nearest_two(&means[i], &centers);
            if a != labels[i] {
                labels[i] = a;
                changed = true;
            }
            upper[i] = d1.sqrt();
            lower[i] = d2.sqrt();
        }
        if !changed {
            break;
        }
    }

    let mut inertia = R::zero();
    for (i, m) in means.iter().enumerate() {
        inertia = inertia + ssd[i] + weights[i] * sq_euclidean(m, &centers[labels[i]]);
    }
    KMeans {
        labels,
        centers,
        inertia,
    }
}

/// Hartigan single-leaf moves from a finished k-means: move leaf `i` from cluster `A` to `B`
/// whenever that lowers the inertia, until a sweep moves nothing or `max_sweeps` sweeps have run,
/// then end on Lloyd so the labels are again the nearest centres `predict` reads.
///
/// Moving a leaf of mass `n` at mean `μ` changes the inertia by
/// `n·W_B/(W_B+n)·‖μ − c_B‖² − n·W_A/(W_A−n)·‖μ − c_A‖²` (`W` the cluster masses); the leaf's own
/// spread cancels, so the move is exact on a summary. Every Hartigan-stable partition is
/// Lloyd-stable and not the converse (Telgarsky & Vattani 2010), so this can only lower the
/// inertia of the result it starts from. A leaf that is its cluster's only member never moves.
pub fn hartigan<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    start: KMeans<R>,
    max_sweeps: usize,
) -> KMeans<R> {
    let dim = features[0].dim();
    let means: Vec<Vec<R>> = features.iter().map(|f| f.mean().to_vec()).collect();
    let weights: Vec<R> = features.iter().map(|f| f.weight()).collect();
    let ssd: Vec<R> = features.iter().map(|f| f.ssd()).collect();
    let KMeans {
        mut labels,
        mut centers,
        ..
    } = start;
    let k = centers.len();
    let mut mass = vec![R::zero(); k];
    for (i, &l) in labels.iter().enumerate() {
        mass[l] = mass[l] + weights[i];
    }
    for _ in 0..max_sweeps {
        let mut moved = false;
        for i in 0..means.len() {
            let (a, n) = (labels[i], weights[i]);
            if mass[a] <= n || n <= R::zero() {
                continue;
            }
            let out = n * mass[a] / (mass[a] - n) * sq_euclidean(&means[i], &centers[a]);
            let mut best = (out, a);
            for (b, c) in centers.iter().enumerate() {
                if b == a {
                    continue;
                }
                let cost = n * mass[b] / (mass[b] + n) * sq_euclidean(&means[i], c);
                if cost < best.0 {
                    best = (cost, b);
                }
            }
            let (gain_floor, b) = (out - best.0, best.1);
            // A strict floor relative to the larger cost stops two leaves trading places on
            // round-off forever.
            if b == a || gain_floor <= R::epsilon() * R::from_f64(64.0).unwrap() * out {
                continue;
            }
            let (wa, wb) = (mass[a], mass[b]);
            for d in 0..dim {
                let x = means[i][d];
                centers[a][d] = (wa * centers[a][d] - n * x) / (wa - n);
                centers[b][d] = (wb * centers[b][d] + n * x) / (wb + n);
            }
            mass[a] = wa - n;
            mass[b] = wb + n;
            labels[i] = b;
            moved = true;
        }
        // The running centres drift from the exact means by round-off; one exact recompute per sweep
        // keeps the next sweep's gains honest.
        update_centers(&mut centers, &means, &weights, &labels, dim);
        if !moved {
            break;
        }
    }
    lloyd_hamerly(&means, &weights, &ssd, centers, max_sweeps.max(1), dim)
}

/// Refine `centers` in place of re-seeding: Lloyd from a caller-supplied initialisation, with no
/// k-means++ draw and no restarts. [`super::xmeans`]'s Improve-Params step needs exactly this —
/// restarting from a fresh draw would discard the centres the split test just produced.
pub(crate) fn lloyd_from<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    centers: Vec<Vec<R>>,
    max_iter: usize,
) -> KMeans<R> {
    let dim = features[0].dim();
    let means: Vec<Vec<R>> = features.iter().map(|f| f.mean().to_vec()).collect();
    let weights: Vec<R> = features.iter().map(|f| f.weight()).collect();
    let ssd: Vec<R> = features.iter().map(|f| f.ssd()).collect();
    lloyd_hamerly(&means, &weights, &ssd, centers, max_iter, dim)
}

/// Choose `k` automatically in `[k_min, k_max]` by running a full k-means at every `k` and keeping
/// the best [`super::xmeans::pelleg_moore_bic`], which is **maximised** -- the opposite sign to
/// [`super::gmm::bic`] and its callers. Leaves are weighted points of a spherical mixture.
///
/// This is a BIC-selected sweep, not x-means: it costs `O(k_max²)` Lloyd passes over every leaf and
/// cannot look past `k_max`. [`super::xmeans::xmeans`] is the split-test algorithm that shares the
/// score.
pub fn kmeans_auto<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    k_min: usize,
    k_max: usize,
    max_iter: usize,
    n_init: usize,
    seed: u64,
) -> KMeans<R> {
    let m = features.len();
    let d = features[0].dim();
    let hi = k_max.min(m).max(1);
    let lo = k_min.max(1).min(hi);

    let mut best: Option<KMeans<R>> = None;
    let mut best_bic = R::neg_infinity();
    for k in lo..=hi {
        let km = kmeans(features, k, max_iter, n_init, seed);
        let mut nk = vec![R::zero(); k];
        for (i, f) in features.iter().enumerate() {
            nk[km.labels[i]] = nk[km.labels[i]] + f.weight();
        }
        // `inertia` is already `Σ_i (S_i + n_i‖μ_i − c‖²)`, the within-cluster sum of squares of the
        // underlying points, which is the quantity the score's variance estimate is defined on.
        let bic = super::xmeans::pelleg_moore_bic(&nk, km.inertia, d);
        if bic > best_bic {
            best_bic = bic;
            best = Some(km);
        }
    }
    best.expect("at least one k")
}

/// Equal-size k-means from a finished k-means: Lloyd iterations whose assignment step sends the
/// leaf masses to the `k` centres under the constraint that every cluster receives exactly `N/k`
/// of the total mass `N`, at the least total `Σ f_ic‖μ_i − c‖²` (Bradley, Bennett & Demiriz 2000,
/// with equal capacities). The update step is the flow-weighted mean, so neither step can raise the
/// objective and the loop stops when an iteration lowers it by less than `1e-10` relative, or after
/// `max_iter` iterations.
///
/// The transport is exact on a summary — a leaf is a mass at its mean, and its own spread adds the
/// same `S_i` wherever it goes. What a summary cannot do is split a leaf by row: an optimal basic
/// solution splits at most `k − 1` leaves, and each one takes the label of the cluster that
/// received most of it, so the label masses are equal to within the mass of those leaves. The
/// returned `centers` are the flow-weighted means; `inertia` is `Σ S_i` plus the transport cost.
///
/// The result is not a Voronoi partition of its centres — a size constraint moves rows away from
/// their nearest centre by design — so a row is labelled by its leaf, never by a nearest-centre rule.
pub fn equal_size<R: Real, C: ClusterFeature<R>>(
    features: &[C],
    start: KMeans<R>,
    max_iter: usize,
) -> KMeans<R> {
    let m = features.len();
    let k = start.centers.len();
    let dim = features[0].dim();
    let means: Vec<Vec<f64>> = features
        .iter()
        .map(|f| f.mean().iter().map(|v| v.to_f64().unwrap()).collect())
        .collect();
    let mass: Vec<f64> = features
        .iter()
        .map(|f| f.weight().to_f64().unwrap())
        .collect();
    let spread: f64 = features.iter().map(|f| f.ssd().to_f64().unwrap()).sum();
    let mut centers: Vec<Vec<f64>> = start
        .centers
        .iter()
        .map(|c| c.iter().map(|v| v.to_f64().unwrap()).collect())
        .collect();
    let sq = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>();
    let mut flow = Vec::new();
    let mut best = f64::INFINITY;
    for _ in 0..max_iter.max(1) {
        let cost: Vec<Vec<f64>> = means
            .iter()
            .map(|mu| centers.iter().map(|c| sq(mu, c)).collect())
            .collect();
        flow = transport_equal(&mass, &cost, k);
        let mut sums = vec![vec![0.0; dim]; k];
        let mut got = vec![0.0; k];
        for (i, row) in flow.iter().enumerate() {
            for &(c, f) in row {
                got[c] += f;
                for (s, &x) in sums[c].iter_mut().zip(&means[i]) {
                    *s += f * x;
                }
            }
        }
        for c in 0..k {
            if got[c] > 0.0 {
                centers[c] = sums[c].iter().map(|s| s / got[c]).collect();
            }
        }
        let objective: f64 = flow
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .map(|&(c, f)| f * sq(&means[i], &centers[c]))
                    .sum::<f64>()
            })
            .sum();
        // `best` starts at infinity, where `∞ − x ≤ 1e-10·∞` holds: written without the finiteness
        // test, the loop stopped after its first transport whatever `max_iter` said, 12–30 % above
        // the converged objective at k = 6–10 on blobs.
        let done = best.is_finite() && best - objective <= 1e-10 * best.abs();
        best = best.min(objective);
        if done {
            break;
        }
    }
    let labels = (0..m)
        .map(
            |i| match flow[i].iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                Some(&(c, _)) => c,
                None => (0..k)
                    .min_by(|&a, &b| {
                        sq(&means[i], &centers[a]).total_cmp(&sq(&means[i], &centers[b]))
                    })
                    .unwrap_or(0),
            },
        )
        .collect();
    KMeans {
        labels,
        centers: centers
            .iter()
            .map(|c| c.iter().map(|&v| R::from_f64(v).unwrap()).collect())
            .collect(),
        inertia: R::from_f64(spread + best).unwrap(),
    }
}

/// `f64` ordered by `total_cmp`, for the transport's heaps.
#[derive(Clone, Copy, PartialEq)]
struct Key(f64);
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Key {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Minimum-cost transport of `mass[i]` from every leaf to `k` clusters that each receive exactly
/// `Σ mass / k`, at per-unit cost `cost[i][c]`; returns each leaf's `(cluster, flow)` pairs.
///
/// Successive shortest paths (Ahuja, Magnanti & Orlin 1993, §9.7), with the leaf nodes contracted
/// away: a residual path leaves its source leaf for some cluster and then hops cluster to cluster,
/// each hop `a → b` moving flow some leaf `i` already sends to `a` over to `b` at cost
/// `cost[i][b] − cost[i][a]`. The cheapest such `i` for every ordered pair sits on top of a lazy
/// heap, so a shortest path is a Dijkstra over `k` nodes and the whole solve is
/// `O(m·k·log m + paths·k²)`, not `O(paths·m·k)`. The cluster potentials keep every reduced hop
/// cost non-negative, which is what lets Dijkstra run on costs that are themselves differences.
fn transport_equal(mass: &[f64], cost: &[Vec<f64>], k: usize) -> Vec<Vec<(usize, f64)>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let m = mass.len();
    let total: f64 = mass.iter().filter(|w| **w > 0.0).sum();
    let mut flow: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    if k == 0 || total <= 0.0 {
        return flow;
    }
    let cap = total / k as f64;
    let tol = total * 1e-12;
    let mut load = vec![0.0; k];
    let mut pot = vec![0.0; k];
    let mut hops: Vec<BinaryHeap<Reverse<(Key, usize)>>> = vec![BinaryHeap::new(); k * k];
    let on = |flow: &[Vec<(usize, f64)>], i: usize, c: usize| {
        flow[i].iter().find(|e| e.0 == c).map_or(0.0, |e| e.1)
    };
    let add = |flow: &mut Vec<Vec<(usize, f64)>>,
               hops: &mut Vec<BinaryHeap<Reverse<(Key, usize)>>>,
               i: usize,
               c: usize,
               delta: f64| {
        if let Some(e) = flow[i].iter_mut().find(|e| e.0 == c) {
            e.1 += delta;
            if e.1 <= tol {
                flow[i].retain(|e| e.0 != c);
            }
        } else if delta > tol {
            flow[i].push((c, delta));
            for b in (0..k).filter(|&b| b != c) {
                hops[c * k + b].push(Reverse((Key(cost[i][b] - cost[i][c]), i)));
            }
        }
    };
    let mut dist = vec![0.0; k];
    let mut prev: Vec<Option<(usize, usize)>> = vec![None; k];
    let mut done = vec![false; k];
    for j in 0..m {
        let mut left = mass[j];
        while left > tol {
            for c in 0..k {
                dist[c] = cost[j][c] - pot[c];
                prev[c] = None;
                done[c] = false;
            }
            let mut target = None;
            for _ in 0..k {
                let Some(a) = (0..k)
                    .filter(|&c| !done[c])
                    .min_by(|&x, &y| dist[x].total_cmp(&dist[y]))
                else {
                    break;
                };
                done[a] = true;
                if load[a] < cap - tol {
                    target = Some(a);
                    break;
                }
                for b in (0..k).filter(|&b| !done[b]) {
                    let heap = &mut hops[a * k + b];
                    while let Some(&Reverse((key, i))) = heap.peek() {
                        if on(&flow, i, a) > tol {
                            let d = dist[a] + key.0 + pot[a] - pot[b];
                            if d < dist[b] {
                                dist[b] = d;
                                prev[b] = Some((a, i));
                            }
                            break;
                        }
                        heap.pop();
                    }
                }
            }
            let t = target.expect("total capacity equals total mass, so a cluster has room");
            let reach = dist[t];
            for c in 0..k {
                pot[c] += if done[c] { dist[c] - reach } else { 0.0 };
            }
            let mut delta = left.min(cap - load[t]);
            let mut c = t;
            while let Some((a, i)) = prev[c] {
                delta = delta.min(on(&flow, i, a));
                c = a;
            }
            load[t] += delta;
            left -= delta;
            let mut c = t;
            while let Some((a, i)) = prev[c] {
                add(&mut flow, &mut hops, i, c, delta);
                add(&mut flow, &mut hops, i, a, -delta);
                c = a;
            }
            add(&mut flow, &mut hops, j, c, delta);
        }
    }
    flow
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clustering::rng::SplitMix64;
    use crate::clustering::testutil::{ari, blobs, grid_micros};
    use crate::feature::{ClusterFeature, Spherical};

    #[test]
    fn kmeans_recovers_separated_blobs() {
        let mut rng = SplitMix64::new(42);
        let centers = [[0.0, 0.0], [9.0, 0.0], [0.0, 9.0], [9.0, 9.0]];
        let (pts, truth) = blobs(&mut rng, 400, &centers, 0.6);
        let (micros, point_to_micro) = grid_micros(&pts, 0.5);
        let km = kmeans(&micros, 4, 100, 4, 7);
        let labels: Vec<usize> = point_to_micro.iter().map(|&m| km.labels[m]).collect();
        let score = ari(&labels, &truth);
        assert!(score > 0.95, "ARI = {score}");
    }

    #[test]
    fn hamerly_equals_brute_lloyd() {
        let mut rng = SplitMix64::new(123);
        let centers = [[0.0, 0.0], [6.0, 1.0], [2.0, 8.0], [9.0, 9.0], [4.0, 4.0]];
        let (pts, _) = blobs(&mut rng, 200, &centers, 1.5);
        let (micros, _) = grid_micros(&pts, 0.4);
        let means: Vec<Vec<f64>> = micros.iter().map(|f| f.mean().to_vec()).collect();
        let weights: Vec<f64> = micros.iter().map(|f| f.weight()).collect();
        let ssd: Vec<f64> = micros.iter().map(|f| f.ssd()).collect();
        let mut r = SplitMix64::new(7);
        let init = kmeans_plus_plus(&means, &weights, &ssd, 5, &mut r);
        // Every cutoff, not only convergence: the two implementations pair the E and M steps
        // differently, so a hard `max_iter` is exactly where an "identical output" claim breaks.
        for max_iter in [1, 2, 3, 100] {
            let brute = lloyd(&means, &weights, &ssd, init.clone(), max_iter, 2);
            let fast = lloyd_hamerly(&means, &weights, &ssd, init.clone(), max_iter, 2);
            assert_eq!(
                brute.labels, fast.labels,
                "Hamerly diverged from brute Lloyd at max_iter = {max_iter}"
            );
            assert!((brute.inertia - fast.inertia).abs() < 1e-9);
            for (b, f) in brute.centers.iter().zip(&fast.centers) {
                for (x, y) in b.iter().zip(f) {
                    assert!(
                        (x - y).abs() < 1e-12,
                        "centres differ at max_iter = {max_iter}"
                    );
                }
            }
            // ...and both return labels that are nearest to the centres they return.
            for (i, m) in means.iter().enumerate() {
                let nearest = (0..fast.centers.len())
                    .min_by(|&a, &b| {
                        sq_euclidean(m, &fast.centers[a])
                            .partial_cmp(&sq_euclidean(m, &fast.centers[b]))
                            .unwrap()
                    })
                    .unwrap();
                assert_eq!(
                    fast.labels[i], nearest,
                    "stale label at max_iter = {max_iter}"
                );
            }
        }
    }

    #[test]
    fn kmeans_auto_recovers_cluster_count() {
        let mut rng = SplitMix64::new(31);
        let centers = [[0.0, 0.0], [9.0, 0.0], [0.0, 9.0], [9.0, 9.0]];
        let (pts, truth) = blobs(&mut rng, 400, &centers, 0.6);
        let (micros, point_to_micro) = grid_micros(&pts, 0.5);
        let km = kmeans_auto(&micros, 1, 8, 100, 4, 7);
        assert_eq!(km.centers.len(), 4, "selected k = {}", km.centers.len());
        let labels: Vec<usize> = point_to_micro.iter().map(|&m| km.labels[m]).collect();
        assert!(ari(&labels, &truth) > 0.95);
    }

    fn feats(means: &[[f64; 2]]) -> Vec<crate::feature::Spherical<f64>> {
        means
            .iter()
            .map(|m| {
                let mut f = crate::feature::Spherical::new(2);
                f.push(m, 1.0);
                f
            })
            .collect()
    }

    #[test]
    fn cop_kmeans_unconstrained_recovers_blobs() {
        let mut rng = SplitMix64::new(42);
        let centers = [[0.0, 0.0], [9.0, 0.0], [0.0, 9.0], [9.0, 9.0]];
        let (pts, truth) = blobs(&mut rng, 400, &centers, 0.6);
        let (micros, point_to_micro) = grid_micros(&pts, 0.5);
        let lab = cop_kmeans(&micros, 4, &[], &[], 100, 4, 7).expect("feasible");
        let labels: Vec<usize> = point_to_micro.iter().map(|&m| lab[m]).collect();
        assert!(
            ari(&labels, &truth) > 0.95,
            "ARI = {}",
            ari(&labels, &truth)
        );
    }

    #[test]
    fn cop_kmeans_must_link_groups_features() {
        // Two tight pairs far apart; must-link one feature from each pair forces them to share a
        // cluster even though geometry puts them in different ones.
        let f = feats(&[[0.0, 0.0], [0.2, 0.0], [10.0, 0.0], [10.2, 0.0]]);
        let lab = cop_kmeans(&f, 2, &[(0, 2)], &[], 100, 4, 1).expect("feasible");
        assert_eq!(lab[0], lab[2], "must-link not honoured");
    }

    #[test]
    fn cop_kmeans_cannot_link_separates_features() {
        // Two near-coincident features that k-means would merge; cannot-link forces them apart.
        let f = feats(&[[0.0, 0.0], [0.2, 0.0], [10.0, 0.0]]);
        let plain = cop_kmeans(&f, 2, &[], &[], 100, 4, 1).expect("feasible");
        assert_eq!(
            plain[0], plain[1],
            "without constraints the close pair merges"
        );
        let lab = cop_kmeans(&f, 2, &[], &[(0, 1)], 100, 4, 1).expect("feasible");
        assert_ne!(lab[0], lab[1], "cannot-link not honoured");
    }

    #[test]
    fn cop_kmeans_contradiction_is_reported() {
        let f = feats(&[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]);
        let err = cop_kmeans(&f, 2, &[(0, 1)], &[(0, 1)], 100, 4, 1).unwrap_err();
        assert_eq!(err, ConstraintError::Contradiction);
    }

    #[test]
    fn cop_kmeans_infeasible_when_too_few_clusters() {
        // Three mutually cannot-linked features need three clusters; k = 2 cannot satisfy them.
        let f = feats(&[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]);
        let err = cop_kmeans(&f, 2, &[], &[(0, 1), (0, 2), (1, 2)], 100, 4, 1).unwrap_err();
        assert_eq!(err, ConstraintError::Infeasible);
    }

    #[test]
    fn cop_kmeans_ignores_out_of_range_pairs() {
        // The core tolerates out-of-range indices (the Python layer validates row indices); they are
        // skipped, so a single feasible labelling is still produced.
        let f = feats(&[[0.0, 0.0], [0.2, 0.0], [10.0, 0.0]]);
        let lab = cop_kmeans(&f, 2, &[(0, 99)], &[(1, 99)], 100, 4, 1).expect("feasible");
        assert_eq!(lab.len(), 3);
    }

    /// Independent re-derivation of the Pelleg–Moore BIC that [`kmeans_auto`] maximises. The score
    /// itself is never returned, so the only end-to-end test asserts the selected `k` on four
    /// separated blobs — a target so easy that most of the score can be corrupted without moving it.
    fn reference_pelleg_moore_bic(features: &[Spherical<f64>], km: &KMeans<f64>, k: usize) -> f64 {
        let d = features[0].dim();
        let nr: f64 = features.iter().map(|f| f.weight()).sum();
        let mut nk = vec![0.0; k];
        let mut sse = 0.0;
        for (i, f) in features.iter().enumerate() {
            let c = km.labels[i];
            nk[c] += f.weight();
            // Expanded here rather than read off `km.inertia`, so the reference recomputes the CF
            // identity instead of trusting the head's own accumulator.
            sse += f.ssd() + f.weight() * sq_euclidean(f.mean(), &km.centers[c]);
        }
        let var = (sse / (nr - k as f64).max(1.0) / d as f64).max(1e-12);
        let log_2pi_var = (std::f64::consts::TAU * var).ln();
        let loglik: f64 = nk
            .iter()
            .filter(|&&n_k| n_k > 0.0)
            .map(|&n_k| {
                n_k * n_k.ln()
                    - n_k * nr.ln()
                    - 0.5 * n_k * d as f64 * log_2pi_var
                    - 0.5 * (n_k - 1.0) * d as f64
            })
            .sum();
        loglik - 0.5 * (k * (d + 1)) as f64 * nr.ln()
    }

    #[test]
    fn kmeans_auto_selects_the_argmax_of_an_independently_scored_bic() {
        // Three fixtures with different true k, plus a single homogeneous cloud where the entropy
        // and parameter penalties are the only thing stopping the score from splitting for ever.
        let fixtures: [(&[[f64; 2]], f64); 4] = [
            (&[[0.0, 0.0], [9.0, 0.0], [0.0, 9.0], [9.0, 9.0]], 0.6),
            (&[[0.0, 0.0], [7.0, 1.0]], 0.8),
            (&[[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]], 1.0),
            (&[[0.0, 0.0]], 1.5),
        ];
        for (f, (centers, spread)) in fixtures.iter().enumerate() {
            for seed in [7u64, 23, 91] {
                let mut rng = SplitMix64::new(seed);
                let (pts, _) = blobs(&mut rng, 120, centers, *spread);
                let (micros, _) = grid_micros(&pts, 0.5);
                let (lo, hi) = (1usize, 6usize);

                let mut want = lo;
                let mut best = f64::NEG_INFINITY;
                for k in lo..=hi {
                    let km = kmeans(&micros, k, 100, 4, seed);
                    let bic = reference_pelleg_moore_bic(&micros, &km, k);
                    if bic > best {
                        best = bic;
                        want = k;
                    }
                }
                let got = kmeans_auto(&micros, lo, hi, 100, 4, seed).centers.len();
                assert_eq!(got, want, "fixture {f}, seed {seed}");
            }
        }
    }

    #[test]
    fn update_centers_takes_the_weighted_centroid() {
        let mut centers: Vec<Vec<f64>> = vec![vec![0.0; 2], vec![0.0; 2]];
        let means = vec![vec![0.0, 0.0], vec![4.0, 2.0], vec![10.0, 10.0]];
        let weights = vec![1.0, 3.0, 2.0];
        update_centers(&mut centers, &means, &weights, &[0, 0, 1], 2);
        // (1·[0,0] + 3·[4,2]) / 4 = [3, 1.5]; the singleton keeps its own mean.
        assert_eq!(centers[0], vec![3.0, 1.5]);
        assert_eq!(centers[1], vec![10.0, 10.0]);
    }

    #[test]
    fn update_centers_reseeds_every_stranded_cluster_on_a_distinct_leaf() {
        let mut centers: Vec<Vec<f64>> = vec![vec![0.0, 0.0], vec![99.0, 0.0], vec![-99.0, 0.0]];
        let means = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![7.0, 0.0]];
        let weights = vec![1.0, 1.0, 1.0];
        update_centers(&mut centers, &means, &weights, &[0, 0, 0], 2);
        // centre 0 becomes the centroid 8/3; served = [(8/3)², (1-8/3)², (7-8/3)²] = [7.11, 2.78,
        // 18.78], so the worst-served leaf is index 2 and the next is index 0. Reseeding both empty
        // clusters onto index 2 would leave the run with a duplicate centre and one cluster short.
        assert!((centers[0][0] - 8.0 / 3.0).abs() < 1e-12);
        assert_eq!(centers[1], vec![7.0, 0.0]);
        assert_eq!(centers[2], vec![0.0, 0.0]);
    }

    #[test]
    fn the_stranded_cluster_restarts_on_the_leaf_that_costs_the_most_inertia() {
        // "Worst served" is a *weighted* squared distance, not a distance: reseeding there is worth
        // doing because it buys back the most inertia, and inertia is `Σ w‖μ − c‖²`. The two leaves
        // here rank in opposite orders under mass and under distance — the light one is ten times
        // further from the centroid, the heavy one carries ten times the weight — so a score that
        // combines them any other way than by multiplying restarts on the wrong leaf.
        let mut centers: Vec<Vec<f64>> = vec![vec![0.0, 0.0], vec![-99.0, 0.0]];
        let means = vec![vec![0.0, 0.0], vec![3.0, 0.0]];
        update_centers(&mut centers, &means, &[10.0, 1.0], &[0, 0], 2);
        // centroid 3/11; served = [10·(3/11)², 1·(30/11)²] = [0.744, 7.438].
        assert!((centers[0][0] - 3.0 / 11.0).abs() < 1e-12, "{centers:?}");
        assert_eq!(centers[1], vec![3.0, 0.0], "restarted on the wrong leaf");
    }

    #[test]
    fn every_cluster_being_stranded_at_once_is_still_a_reseed() {
        // The block asks "does any cluster hold no weight", and the degenerate answer is "all of
        // them" — a summary whose leaves all carry zero weight. Asking the complementary question
        // instead reads the same on every mixed input, and skips exactly this case, leaving both
        // centres parked where the seeding left them with nothing to move them again.
        let mut centers: Vec<Vec<f64>> = vec![vec![-99.0, 0.0], vec![99.0, 0.0]];
        let means = vec![vec![0.0, 0.0], vec![5.0, 0.0]];
        update_centers(&mut centers, &means, &[0.0, 0.0], &[0, 0], 2);
        assert_eq!(centers, means, "{centers:?}");
    }

    #[test]
    fn weighted_pick_is_proportional_and_never_leaves_the_slice() {
        let mut rng = SplitMix64::new(5);
        let mut hits = [0usize; 3];
        for _ in 0..6000 {
            hits[weighted_pick(&[1.0, 0.0, 3.0], &mut rng)] += 1;
        }
        assert_eq!(hits[1], 0, "a zero-probability entry was drawn");
        let ratio = hits[2] as f64 / hits[0] as f64;
        assert!((2.6..3.4).contains(&ratio), "0:2 ratio {ratio}, want 3");

        // Degenerate total falls back to a uniform draw, which must still be an index.
        let mut seen = [false; 3];
        for _ in 0..300 {
            let i = weighted_pick(&[0.0, 0.0, 0.0], &mut rng);
            assert!(i < 3, "index {i} out of range");
            seen[i] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "uniform fallback never reached some index"
        );
    }

    #[test]
    fn kmeans_plus_plus_spreads_one_seed_per_far_group() {
        // D²-proportional sampling is the whole point of k-means++: with groups 100 units apart the
        // probability of seeding two centres in one group is negligible, so a corrupted D² update or
        // a corrupted candidate score shows up as a duplicated group.
        let groups = [[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]];
        let means: Vec<Vec<f64>> = groups
            .iter()
            .flat_map(|g| (0..8).map(move |j| vec![g[0] + j as f64 * 0.1, g[1]]))
            .collect();
        let weights = vec![1.0; means.len()];
        let ssd = vec![0.0; means.len()];
        for seed in 0..24u64 {
            let mut rng = SplitMix64::new(seed);
            let centers = kmeans_plus_plus(&means, &weights, &ssd, 3, &mut rng);
            let mut hit = [false; 3];
            for c in &centers {
                let g = groups
                    .iter()
                    .position(|g| sq_euclidean(c, &[g[0], g[1]]) < 100.0)
                    .expect("centre landed outside every group");
                assert!(!hit[g], "seed {seed} put two centres in group {g}");
                hit[g] = true;
            }
        }
    }

    #[test]
    fn a_chunklet_carries_the_scatter_of_the_points_underneath_its_members() {
        // A must-link group is seeded as one weighted point, so its scatter is not the sum of its
        // members' — it also has to absorb how far apart their means sit. Both halves are checked
        // against the total scatter of the raw points, computed directly: three leaves built from
        // known point sets, merged into one chunklet, must report exactly `Σ‖x − x̄‖²` over all nine
        // points, while the same leaves left unmerged must report their own `ssd` untouched.
        let groups = [
            vec![[0.0, 0.0], [2.0, 0.0], [1.0, 3.0]],
            vec![[7.0, 1.0], [9.0, 1.0], [8.0, 4.0]],
            vec![[4.0, 9.0], [6.0, 9.0], [5.0, 12.0]],
        ];
        let leaves: Vec<Spherical<f64>> = groups
            .iter()
            .map(|pts| {
                let n = pts.len() as f64;
                let mean: Vec<f64> = (0..2)
                    .map(|j| pts.iter().map(|p| p[j]).sum::<f64>() / n)
                    .collect();
                let ssd = pts
                    .iter()
                    .map(|p| (0..2).map(|j| (p[j] - mean[j]).powi(2)).sum::<f64>())
                    .sum();
                Spherical::from_moments(n, mean, ssd)
            })
            .collect();

        let alone: Vec<usize> = (0..3).collect();
        let means: Vec<Vec<f64>> = leaves.iter().map(|f| f.mean().to_vec()).collect();
        let solo = chunklet_scatter(&leaves, &alone, &means, 3);
        for (got, f) in solo.iter().zip(&leaves) {
            assert!((got - f.ssd()).abs() < 1e-12, "{got} vs {}", f.ssd());
        }

        let all = [0usize; 3];
        let pts: Vec<[f64; 2]> = groups.iter().flatten().copied().collect();
        let n = pts.len() as f64;
        let grand: Vec<f64> = (0..2)
            .map(|j| pts.iter().map(|p| p[j]).sum::<f64>() / n)
            .collect();
        let want: f64 = pts
            .iter()
            .map(|p| (0..2).map(|j| (p[j] - grand[j]).powi(2)).sum::<f64>())
            .sum();
        let merged = chunklet_scatter(&leaves, &all, &[grand], 1);
        assert!((merged[0] - want).abs() < 1e-10, "{} vs {want}", merged[0]);
        assert!(
            want > solo.iter().sum::<f64>(),
            "the fixture cannot see the displacement term"
        );
    }

    #[test]
    fn a_leaf_is_sampled_for_its_own_scatter_and_not_only_for_its_distance() {
        // Lang Eq. 5.4's potential is `S_i + n_i·D²_i`. Two leaves sit the same distance from the
        // only chosen centre, so the `n_i·D²_i` half cannot tell them apart and a sampler that used
        // it alone would take each half the time; one of them carries a million units of scatter and
        // is the one the exact potential wants. Twenty-four seeds make the coin-flip alternative
        // untenable at 2⁻²⁴.
        let means = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![-1.0, 0.0]];
        let weights = vec![1e9, 1.0, 1.0];
        let ssd = vec![0.0, 1e6, 0.0];
        for seed in 0..24u64 {
            let mut rng = SplitMix64::new(seed);
            let centers = kmeans_plus_plus(&means, &weights, &ssd, 2, &mut rng);
            assert_eq!(centers[0], means[0], "seed {seed}: first centre not forced");
            assert_eq!(centers[1], means[1], "seed {seed}: scatter ignored");
        }
    }

    #[test]
    fn nearest_two_keeps_the_first_of_tied_nearest_centres() {
        // Ties matter: `<` vs `<=` on the nearest test silently changes which cluster a leaf joins.
        let (best, d1, d2) = nearest_two(&[0.0], &[vec![-1.0], vec![5.0], vec![1.0]]);
        assert_eq!(best, 0);
        assert_eq!((d1, d2), (1.0, 1.0));
        let (best, d1, d2) = nearest_two(&[0.0], &[vec![4.0], vec![1.0], vec![-2.0]]);
        assert_eq!(best, 1);
        assert_eq!((d1, d2), (1.0, 4.0));
    }

    #[test]
    fn argmax_keeps_the_first_of_equal_scores() {
        assert_eq!(argmax(&[1.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[3.0, 3.0, 1.0]), 0);
        assert_eq!(argmax(&[1.0, 2.0, 2.0]), 1);
        assert_eq!(argmax(&[5.0]), 0);
    }

    #[test]
    fn more_restarts_never_return_a_worse_partition() {
        // One rng stream feeds the restarts in order, so `n_init = m + 1` sees exactly the inits
        // `n_init = m` saw plus one more: keeping the best of them can only lower the inertia.
        let mut rng = SplitMix64::new(31);
        let centers = [[0.0, 0.0], [3.0, 0.4], [1.2, 3.1], [4.5, 3.6]];
        let (pts, _truth) = blobs(&mut rng, 60, &centers, 1.1);
        let (micros, _assign) = grid_micros(&pts, 0.55);
        let mut prev = f64::INFINITY;
        let mut improvements = 0;
        for n_init in 1..=10 {
            let got = kmeans(&micros, 4, 100, n_init, 5).inertia;
            assert!(got <= prev + 1e-9, "n_init = {n_init}: {got} > {prev}");
            if got < prev - 1e-9 {
                improvements += 1;
            }
            prev = got;
        }
        assert!(
            improvements > 1,
            "every restart found the same optimum; the fixture cannot see the choice"
        );
    }

    #[test]
    fn a_constraint_index_equal_to_the_feature_count_is_out_of_range() {
        // `n` itself is the first invalid id, and it is the only one a bound that admits it can
        // reach: the union-find has exactly `n` slots.
        let f = feats(&[[0.0, 0.0], [0.2, 0.0], [10.0, 0.0]]);
        let lab = cop_kmeans(&f, 2, &[(0, 3), (3, 1)], &[(2, 3)], 100, 4, 1).expect("feasible");
        assert_eq!(lab[0], lab[1], "the near pair was split");
        assert_ne!(lab[0], lab[2], "the far feature joined the near pair");
    }

    /// Independent re-derivation of the SSE [`cop_kmeans`] minimises across restarts,
    /// `Σ_i [S_i + w_i ‖μ_i − c_{a(i)}‖²]`, evaluated at the mass-weighted centroid of each label.
    fn reference_sse(features: &[Spherical<f64>], labels: &[usize]) -> f64 {
        let k = labels.iter().max().map_or(0, |&m| m + 1);
        let dim = features[0].dim();
        let mut wsum = vec![0.0; k];
        let mut csum = vec![vec![0.0; dim]; k];
        for (f, &l) in features.iter().zip(labels) {
            wsum[l] += f.weight();
            for (s, &m) in csum[l].iter_mut().zip(f.mean()) {
                *s += f.weight() * m;
            }
        }
        for (c, &w) in csum.iter_mut().zip(&wsum) {
            if w > 0.0 {
                for s in c.iter_mut() {
                    *s /= w;
                }
            }
        }
        features
            .iter()
            .zip(labels)
            .map(|(f, &l)| f.ssd() + f.weight() * sq_euclidean(f.mean(), &csum[l]))
            .sum()
    }

    /// One constrained assignment step of COP-KMeans, re-derived from Wagstaff et al.: heaviest
    /// chunklet first, then the nearest centre that no already-placed cannot-link partner occupies.
    /// With no must-links each feature is its own chunklet, so it indexes `features` directly.
    fn constrained_step(
        features: &[Spherical<f64>],
        cannot: &[(usize, usize)],
        centers: &[Vec<f64>],
    ) -> Vec<usize> {
        let n = features.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            features[j]
                .weight()
                .partial_cmp(&features[i].weight())
                .unwrap()
                .then(i.cmp(&j))
        });
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); centers.len()];
        let mut assign = vec![usize::MAX; n];
        for &i in &order {
            let mut cand: Vec<(f64, usize)> = centers
                .iter()
                .enumerate()
                .map(|(c, ctr)| (sq_euclidean(features[i].mean(), ctr), c))
                .collect();
            cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
            let c = cand
                .into_iter()
                .map(|(_, c)| c)
                .find(|&c| {
                    !members[c]
                        .iter()
                        .any(|&m| cannot.contains(&(i, m)) || cannot.contains(&(m, i)))
                })
                .expect("a feasible centre");
            assign[i] = c;
            members[c].push(i);
        }
        assign
    }

    /// Mass-weighted centroid per label, in label order.
    fn centroids(features: &[Spherical<f64>], labels: &[usize], k: usize) -> Vec<Vec<f64>> {
        let dim = features[0].dim();
        let mut wsum = vec![0.0; k];
        let mut csum = vec![vec![0.0; dim]; k];
        for (f, &l) in features.iter().zip(labels) {
            wsum[l] += f.weight();
            for (s, &m) in csum[l].iter_mut().zip(f.mean()) {
                *s += f.weight() * m;
            }
        }
        for (c, &w) in csum.iter_mut().zip(&wsum) {
            if w > 0.0 {
                for s in c.iter_mut() {
                    *s /= w;
                }
            }
        }
        csum
    }

    #[test]
    fn cop_kmeans_returns_a_constrained_fixed_point() {
        // Stopping one step early still satisfies every constraint, so only a fixed-point test
        // sees it: re-running the assignment step from the returned centres must change nothing.
        let mut rng = SplitMix64::new(19);
        let centers = [[0.0, 0.0], [2.6, 0.5], [1.0, 2.8], [3.8, 3.2]];
        let (pts, _truth) = blobs(&mut rng, 50, &centers, 1.0);
        let (micros, _assign) = grid_micros(&pts, 0.6);
        let cannot = [(0usize, 1usize), (2, 3)];
        let lab = cop_kmeans(&micros, 4, &[], &cannot, 100, 6, 3).expect("feasible");
        for &(a, b) in &cannot {
            assert_ne!(lab[a], lab[b], "cannot-link ({a}, {b}) was violated");
        }
        let ctrs = centroids(&micros, &lab, 4);
        assert_eq!(
            constrained_step(&micros, &cannot, &ctrs),
            lab,
            "the returned labelling is not a fixed point of the assignment step"
        );
    }

    #[test]
    fn cop_kmeans_keeps_the_restart_with_the_lowest_independently_scored_sse() {
        let mut rng = SplitMix64::new(23);
        let centers = [[0.0, 0.0], [2.4, 0.6], [1.1, 2.7]];
        let (pts, _truth) = blobs(&mut rng, 50, &centers, 1.0);
        let (micros, _assign) = grid_micros(&pts, 0.6);
        let cannot = [(0usize, 1usize)];
        let mut prev = f64::INFINITY;
        let mut improvements = 0;
        for n_init in 1..=12 {
            let lab = cop_kmeans(&micros, 3, &[], &cannot, 100, n_init, 11).expect("feasible");
            let sse = reference_sse(&micros, &lab);
            assert!(sse <= prev + 1e-9, "n_init = {n_init}: {sse} > {prev}");
            if sse < prev - 1e-9 {
                improvements += 1;
            }
            prev = sse;
        }
        assert!(
            improvements > 1,
            "every restart scored the same; the fixture cannot see the choice"
        );
    }

    /// Greedy k-means++ re-derived from Arthur–Vassilvitskii plus scikit-learn's greedy variant,
    /// with Lang Eq. 5.4's CF potential: the first centre is drawn ∝ weight, then each further centre
    /// is the best of `2 + ⌊ln k⌋` candidates drawn ∝ `S_i + w_i·D²_i`, scored by the potential
    /// `Σ_i w_i · min(‖x_i − cand‖², D²_i)` it would leave behind (the `Σ_i S_i` the exact potential
    /// adds is constant in the candidate). It shares [`weighted_pick`], so it consumes the same rng
    /// stream.
    fn reference_kpp(
        means: &[Vec<f64>],
        weights: &[f64],
        ssd: &[f64],
        k: usize,
        rng: &mut SplitMix64,
    ) -> Vec<Vec<f64>> {
        let mut centers = vec![means[weighted_pick(weights, rng)].clone()];
        let mut d2: Vec<f64> = means.iter().map(|m| sq_euclidean(m, &centers[0])).collect();
        let n_trials = 2 + (k as f64).ln().floor().max(0.0) as usize;
        while centers.len() < k {
            let probs: Vec<f64> = weights
                .iter()
                .zip(&d2)
                .zip(ssd)
                .map(|((&w, &d), &s)| s + w * d)
                .collect();
            let mut best = usize::MAX;
            let mut best_pot = f64::INFINITY;
            for _ in 0..n_trials {
                let cand = weighted_pick(&probs, rng);
                let pot: f64 = means
                    .iter()
                    .zip(weights)
                    .zip(&d2)
                    .map(|((m, &w), &d)| w * sq_euclidean(m, &means[cand]).min(d))
                    .sum();
                if pot < best_pot {
                    best_pot = pot;
                    best = cand;
                }
            }
            for (di, m) in d2.iter_mut().zip(means) {
                *di = di.min(sq_euclidean(m, &means[best]));
            }
            centers.push(means[best].clone());
        }
        centers
    }

    #[test]
    fn kmeans_plus_plus_matches_the_greedy_reference_draw_for_draw() {
        // The seeds it returns are the only thing downstream sees, and on separated data every
        // sane sampler lands on the same ones — so the fixture is deliberately unseparated, and
        // the assertion is on the exact sequence rather than on the partition it leads to.
        let mut rng = SplitMix64::new(77);
        let centers = [[0.0, 0.0], [1.8, 0.7], [0.9, 2.0], [3.0, 2.4]];
        let (pts, _truth) = blobs(&mut rng, 40, &centers, 1.2);
        let (micros, _assign) = grid_micros(&pts, 0.5);
        let means: Vec<Vec<f64>> = micros.iter().map(|f| f.mean().to_vec()).collect();
        let weights: Vec<f64> = micros.iter().map(|f| f.weight()).collect();
        let ssd: Vec<f64> = micros.iter().map(|f| f.ssd()).collect();
        for k in [2usize, 4, 7] {
            let mut a = SplitMix64::new(2024);
            let mut b = SplitMix64::new(2024);
            assert_eq!(
                kmeans_plus_plus(&means, &weights, &ssd, k, &mut a),
                reference_kpp(&means, &weights, &ssd, k, &mut b),
                "k = {k}"
            );
            assert_eq!(a.next_u64(), b.next_u64(), "k = {k}: rng streams diverged");
        }
    }

    #[test]
    fn the_kmeans_auto_score_puts_its_split_boundary_where_the_reference_does() {
        // A single argmax is a coarse probe: nearly every corruption of the Pelleg-Moore score
        // keeps it on a fixture whose answer is obvious. Walking the separation of two blobs across
        // the 1 -> 2 transition pins *where* the score changes its mind, and that boundary is one
        // step wide, so a shift in the entropy term, the variance estimate or the parameter count
        // moves it.
        let (lo, hi) = (1usize, 4usize);
        let mut got = Vec::new();
        let mut want = Vec::new();
        for step in 0..14 {
            let sep = 0.4 + 0.3 * step as f64;
            let mut rng = SplitMix64::new(5);
            let (pts, _truth) = blobs(&mut rng, 120, &[[0.0, 0.0], [sep, 0.0]], 1.0);
            let (micros, _assign) = grid_micros(&pts, 0.4);
            let mut best = (f64::NEG_INFINITY, lo);
            for k in lo..=hi {
                let km = kmeans(&micros, k, 100, 4, 5);
                let bic = reference_pelleg_moore_bic(&micros, &km, k);
                if bic > best.0 {
                    best = (bic, k);
                }
            }
            want.push(best.1);
            got.push(kmeans_auto(&micros, lo, hi, 100, 4, 5).centers.len());
        }
        assert!(
            want.windows(2).any(|w| w[0] != w[1]),
            "the sweep never crosses a boundary: {want:?}"
        );
        assert_eq!(got, want, "the split boundary moved");
    }

    #[test]
    fn weighted_pick_stays_in_range_when_the_scan_runs_off_the_end() {
        // Its sibling above covers the two exits that return from inside the function; this is the
        // third, where the loop simply ends. `total` is one rounded sum and the running subtraction
        // is a different one, so the scan is not guaranteed to cross zero — and a non-finite weight
        // makes every `r <= 0` test false outright, which reaches that exit every time. What follows
        // the loop is the only thing between it and an index the caller reads back as `means[i]`.
        let mut rng = SplitMix64::new(3);
        for probs in [vec![1.0, f64::NAN], vec![f64::NAN, 1.0, 2.0]] {
            for _ in 0..8 {
                let i = weighted_pick(&probs, &mut rng);
                assert!(i < probs.len(), "{probs:?} -> {i}");
            }
        }
    }

    #[test]
    fn a_weightless_feature_contributes_nothing_and_poisons_nothing() {
        // `Spherical::new` before any `push` is a legal feature carrying zero weight, and it arrives
        // as a chunklet of its own whose centroid is `0/0`. Guarding that division is what keeps the
        // NaN out of the seeding, where a distance comparing false against everything selects no
        // centre at all. The pairing, not the label values, is what has to survive the extra input.
        let f = feats(&[[0.0, 0.0], [0.2, 0.0], [9.0, 0.0], [9.2, 0.0]]);
        let want = cop_kmeans(&f, 2, &[], &[], 100, 4, 1).expect("feasible");
        let mut with_empty = f.clone();
        with_empty.push(Spherical::new(2));
        let got = cop_kmeans(&with_empty, 2, &[], &[], 100, 4, 1).expect("feasible");
        assert!(got.iter().all(|&c| c < 2), "{got:?}");
        assert_eq!(
            (want[0] == want[1], want[2] == want[3], want[0] == want[2]),
            (got[0] == got[1], got[2] == got[3], got[0] == got[2]),
            "the weightless feature moved the others: {want:?} vs {got:?}"
        );
    }

    #[test]
    fn after_hartigan_no_single_leaf_move_lowers_the_point_sse() {
        // Uniform points over a square at large k: Lloyd stops at a partition that single moves
        // can still improve, which is the case the moves exist for. Brute force re-scores every
        // move of every leaf on the point-level SSE, with the leaf's own spread included.
        let mut moved_somewhere = false;
        for seed in 0..6u64 {
            let mut rng = SplitMix64::new(seed);
            let pts: Vec<Vec<f64>> = (0..900)
                .map(|_| vec![10.0 * rng.next_f64(), 10.0 * rng.next_f64()])
                .collect();
            let (feats, _) = grid_micros(&pts, 0.4);
            let lloyd: KMeans<f64> = kmeans(&feats, 25, 100, 1, seed);
            let before = reference_sse(&feats, &lloyd.labels);
            let got = hartigan(&feats, lloyd, 100);
            let after = reference_sse(&feats, &got.labels);
            assert!(
                after <= before * (1.0 + 1e-12),
                "seed {seed}: {before} -> {after}"
            );
            assert!(
                (got.inertia - after).abs() <= 1e-9 * after,
                "seed {seed}: inertia"
            );
            moved_somewhere |= after < before * (1.0 - 1e-9);
            let mut members = [0usize; 25];
            got.labels.iter().for_each(|&l| members[l] += 1);
            for i in 0..feats.len() {
                if members[got.labels[i]] == 1 {
                    continue;
                }
                for b in 0..25 {
                    let mut moved = got.labels.clone();
                    moved[i] = b;
                    let s = reference_sse(&feats, &moved);
                    assert!(
                        s >= after * (1.0 - 1e-9),
                        "seed {seed}: moving leaf {i} to {b} gives {s} < {after}"
                    );
                }
            }
            // ...and the labels are the nearest centres, which is what `predict` reads.
            for (i, f) in feats.iter().enumerate() {
                let (a, _, _) = nearest_two(f.mean(), &got.centers);
                assert_eq!(
                    a, got.labels[i],
                    "seed {seed}: leaf {i} is not with its nearest centre"
                );
            }
        }
        assert!(moved_somewhere, "no seed gave Hartigan a move to make");
    }

    /// The least cost of every integral plan, by enumeration. Integral supplies and capacities make
    /// the transport polytope's vertices integral, so this is the optimum the solver must reach.
    fn brute_transport(mass: &[usize], cost: &[Vec<f64>], k: usize) -> f64 {
        fn go(i: usize, mass: &[usize], cost: &[Vec<f64>], room: &mut [usize]) -> f64 {
            if i == mass.len() {
                return 0.0;
            }
            fn split(
                i: usize,
                c: usize,
                left: usize,
                mass: &[usize],
                cost: &[Vec<f64>],
                room: &mut [usize],
            ) -> f64 {
                let k = room.len();
                if c == k - 1 {
                    if left > room[c] {
                        return f64::INFINITY;
                    }
                    room[c] -= left;
                    let v = left as f64 * cost[i][c] + go(i + 1, mass, cost, room);
                    room[c] += left;
                    return v;
                }
                let mut best = f64::INFINITY;
                for take in 0..=left.min(room[c]) {
                    room[c] -= take;
                    let v =
                        take as f64 * cost[i][c] + split(i, c + 1, left - take, mass, cost, room);
                    room[c] += take;
                    best = best.min(v);
                }
                best
            }
            split(i, 0, mass[i], mass, cost, room)
        }
        let total: usize = mass.iter().sum();
        go(0, mass, cost, &mut vec![total / k; k])
    }

    #[test]
    fn equal_size_transport_reaches_the_enumerated_optimum() {
        let mut checked = 0;
        for seed in 0..300u64 {
            let mut rng = SplitMix64::new(seed);
            let k = 2 + (seed % 2) as usize;
            let m = 3 + (seed % 3) as usize;
            let mut mass: Vec<usize> = (0..m).map(|_| 1 + (rng.next_u64() % 3) as usize).collect();
            let rem = mass.iter().sum::<usize>() % k;
            mass[0] += (k - rem) % k;
            let cost: Vec<Vec<f64>> = (0..m)
                .map(|_| (0..k).map(|_| (rng.next_u64() % 17) as f64).collect())
                .collect();
            let w: Vec<f64> = mass.iter().map(|&v| v as f64).collect();
            let flow = transport_equal(&w, &cost, k);
            let got: f64 = flow
                .iter()
                .enumerate()
                .map(|(i, row)| row.iter().map(|&(c, f)| f * cost[i][c]).sum::<f64>())
                .sum();
            let want = brute_transport(&mass, &cost, k);
            assert!(
                (got - want).abs() < 1e-9,
                "seed {seed}: {got} vs optimum {want}"
            );
            checked += 1;
        }
        assert_eq!(checked, 300);
    }

    #[test]
    fn equal_size_fills_every_cluster_exactly_and_splits_at_most_k_minus_one_leaves() {
        for seed in 0..20u64 {
            let mut rng = SplitMix64::new(seed);
            let m = 40 + (seed as usize % 30);
            let k = 2 + (seed as usize % 5);
            let mass: Vec<f64> = (0..m).map(|_| 1.0 + 9.0 * rng.next_f64()).collect();
            let cost: Vec<Vec<f64>> = (0..m)
                .map(|_| (0..k).map(|_| rng.next_f64()).collect())
                .collect();
            let flow = transport_equal(&mass, &cost, k);
            let total: f64 = mass.iter().sum();
            let mut got = vec![0.0; k];
            for (i, row) in flow.iter().enumerate() {
                let sent: f64 = row.iter().map(|e| e.1).sum();
                assert!(
                    (sent - mass[i]).abs() <= 1e-9 * total,
                    "seed {seed}: leaf {i}"
                );
                row.iter().for_each(|&(c, f)| got[c] += f);
            }
            for g in got {
                assert!(
                    (g - total / k as f64).abs() <= 1e-9 * total,
                    "seed {seed}: {g}"
                );
            }
            let split = flow.iter().filter(|row| row.len() > 1).count();
            assert!(split < k, "seed {seed}: {split} split leaves at k = {k}");
        }
    }

    #[test]
    fn equal_size_iterates_to_a_fixed_point() {
        // Six groups of unequal size: the first transport moves centres, so a second one improves.
        let mut rng = SplitMix64::new(5);
        let mut pts = Vec::new();
        for (c, n) in [
            (0.0, 500),
            (3.0, 300),
            (6.0, 200),
            (9.0, 100),
            (12.0, 60),
            (15.0, 40),
        ] {
            for _ in 0..n {
                pts.push(vec![c + 2.0 * rng.next_f64(), 2.0 * rng.next_f64()]);
            }
        }
        let (feats, _) = grid_micros(&pts, 0.25);
        let start: KMeans<f64> = kmeans(&feats, 6, 100, 4, 0);
        let copy = |k: &KMeans<f64>| KMeans {
            labels: k.labels.clone(),
            centers: k.centers.clone(),
            inertia: k.inertia,
        };
        let one = equal_size(&feats, copy(&start), 1);
        let done = equal_size(&feats, start, 100);
        assert!(
            done.inertia < one.inertia * (1.0 - 1e-3),
            "{} vs {}",
            done.inertia,
            one.inertia
        );
        let again = equal_size(&feats, copy(&done), 1);
        assert!(
            again.inertia >= done.inertia * (1.0 - 1e-9),
            "one more step lowered {} to {}",
            done.inertia,
            again.inertia
        );
    }

    #[test]
    fn equal_size_evens_out_unequal_groups_and_leaves_equal_ones_alone() {
        let mut rng = SplitMix64::new(3);
        let mut pts = Vec::new();
        for (c, n) in [(0.0, 600), (8.0, 200), (16.0, 100), (24.0, 100)] {
            for _ in 0..n {
                pts.push(vec![c + rng.next_f64(), rng.next_f64()]);
            }
        }
        let (feats, _) = grid_micros(&pts, 0.25);
        let plain: KMeans<f64> = kmeans(&feats, 4, 100, 4, 0);
        let got = equal_size(&feats, plain, 100);
        let mut mass = [0.0; 4];
        for (f, &l) in feats.iter().zip(&got.labels) {
            mass[l] += f.weight();
        }
        let biggest = feats.iter().map(|f| f.weight()).fold(0.0, f64::max);
        for w in mass {
            assert!((w - 250.0).abs() <= 3.0 * biggest, "{mass:?}");
        }
        // Four equal, separated groups already satisfy the constraint: nothing moves.
        let mut rng = SplitMix64::new(4);
        let pts: Vec<Vec<f64>> = (0..800)
            .map(|i| vec![10.0 * (i % 4) as f64 + rng.next_f64(), rng.next_f64()])
            .collect();
        let (feats, _) = grid_micros(&pts, 0.25);
        let plain: KMeans<f64> = kmeans(&feats, 4, 100, 4, 0);
        let before = plain.labels.clone();
        let got = equal_size(&feats, plain, 100);
        assert_eq!(ari(&got.labels, &before), 1.0);
    }
}
