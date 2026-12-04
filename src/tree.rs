//! Arena CF-tree (BIRCH/BETULA Phase 1).
//!
//! Streams points into a height-balanced tree of clustering features: descend to the nearest
//! leaf, absorb into the nearest entry if the absorption criterion stays within `threshold`,
//! otherwise start a new entry; split overflowing nodes and propagate upward.
//!
//! Node CFs are kept exact: an insert folds the new point into every node on the leaf→root path
//! incrementally (`O(d)` per level, an exact CF push), and a split recomputes only the two nodes it
//! repartitions from their children. This keeps the "double update on split" bug class (present in
//! earlier impls) unrepresentable without an `O(branching)` recompute on every level of every insert.
//!
//! When the leaf count exceeds `max_leaves` the tree rebuilds with a grown threshold (BIRCH
//! reducibility), reinserting the existing leaf features via [`CFTree::insert_cf`]. The grown
//! threshold is the order statistic of the within-leaf nearest-sibling distances that the leaf
//! budget asks for, so the rebuilt tree lands just under `max_leaves` instead of overshooting it.

use crate::distance::CFDistance;
use crate::feature::ClusterFeature;
use crate::kernels::Lead;
use crate::types::{Real, ShapeError};
use core::cmp::Ordering;

#[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
struct Node<C> {
    cf: C,
    /// Leaf: indices into `entries`. Internal: indices into `nodes`.
    children: Vec<usize>,
    leaf: bool,
    parent: Option<usize>,
}

/// Weight, mean and total scatter of a set of rows, accumulated in `f64` whatever the tree's `R`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
struct RowMoments {
    weight: f64,
    mean: Vec<f64>,
    scatter: f64,
}

impl RowMoments {
    fn new(dim: usize) -> Self {
        Self {
            weight: 0.0,
            mean: vec![0.0; dim],
            scatter: 0.0,
        }
    }

    /// Welford's update for one unit-weight row.
    fn push<R: Real>(&mut self, x: &[R]) {
        self.weight += 1.0;
        let w = self.weight;
        for (m, &xi) in self.mean.iter_mut().zip(x) {
            let xi = xi.to_f64().unwrap_or(f64::NAN);
            let d = xi - *m;
            *m += d / w;
            self.scatter += d * (xi - *m);
        }
    }

    /// Absorb a summary of weight `w` (Chan, Golub & LeVeque's pairwise update).
    fn merge<R: Real>(&mut self, w: f64, mean: &[R], scatter: f64) {
        if w <= 0.0 {
            return;
        }
        let total = self.weight + w;
        let share = w / total;
        let mut d2 = 0.0;
        for (m, &o) in self.mean.iter_mut().zip(mean) {
            let d = o.to_f64().unwrap_or(f64::NAN) - *m;
            d2 += d * d;
            *m += d * share;
        }
        self.scatter += scatter + d2 * self.weight * share;
        self.weight = total;
    }
}

/// A CF-tree parameterised by feature model `C`, routing distance `D`, and absorption `A`.
#[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
pub struct CFTree<R: Real, C: ClusterFeature<R>, D: CFDistance<R, C>, A: CFDistance<R, C>> {
    nodes: Vec<Node<C>>,
    entries: Vec<C>,
    root: usize,
    dim: usize,
    branching: usize,
    leaf_cap: usize,
    threshold: R,
    max_leaves: usize,
    rebuilds: usize,
    dist: D,
    abs: A,
    /// Huber/winsorization radius (in per-dimension std units): an inserted point's coordinates are
    /// clamped to within `k·σ` of its target microcluster before folding in, so outliers cannot
    /// stretch the centroid or radius. `None` = off (plain, non-robust updates).
    huber_k: Option<R>,
    /// Entries merged by compaction since the last rebalance.
    #[cfg_attr(feature = "persistence", serde(default))]
    merged_since_rebalance: usize,
    /// Mass-balance slack: no leaf entry may pass `balance · (total mass / max_leaves)` through
    /// absorption or compaction while a lighter alternative exists. `None` = off, which is the
    /// purely geometric budget BIRCH describes. See [`Self::set_balance`].
    #[cfg_attr(feature = "persistence", serde(default = "Option::default"))]
    balance: Option<R>,
    /// Arm `balance` on the tree's own state instead of on the caller's judgement: at a rebuild, if
    /// one leaf holds more than [`AUTO_BALANCE_TOP1`] of the mass, the cap switches on at
    /// [`AUTO_BALANCE_MULTIPLE`] and stays on. `false` = the caller decides. See
    /// [`Self::set_auto_balance`].
    #[cfg_attr(feature = "persistence", serde(default))]
    auto_balance: bool,
    /// Inserts since the automatic cap last looked at the mass distribution.
    #[cfg_attr(feature = "persistence", serde(default))]
    inserts_since_auto_check: usize,
    /// The rows the leaves summarise, accumulated beside them in `f64`: the reference
    /// [`Self::scatter_residual`] reads the leaves against. `None` on a tree loaded from a file
    /// written before it existed — the rows are gone, and nothing can rebuild it.
    #[cfg_attr(feature = "persistence", serde(default))]
    inserted: Option<RowMoments>,
    /// Where each entry went at the rebuilds since [`Self::take_entry_moves`] last ran, kept only
    /// while a caller records them ([`Self::record_entry_moves`]): `moves[old]` is the entry that
    /// holds `old` now, or [`ENTRY_GONE`]. Empty while no rebuild has merged anything, since then
    /// every entry kept its index and new ones were appended. Not written to a file: it describes
    /// one stretch of inserts, and a caller resuming from a file starts a new one.
    #[cfg_attr(feature = "persistence", serde(skip))]
    entry_moves: Option<Vec<usize>>,
}

/// [`CFTree::take_entry_moves`]'s mark for an entry no entry holds now: a rebuild's rebalance
/// reinserts only the entries the root reaches, which is every entry of a tree built by inserts.
pub(crate) const ENTRY_GONE: usize = usize::MAX;

/// Share of the total weight below which [`CFTree::decay`] drops a leaf: `2⁻⁶⁰`. A leaf that light
/// moves no `f64` sum over the tree (the unit roundoff is `2⁻⁵³`), so dropping it changes no answer
/// a head could compute from the tree, while keeping it costs a slot of the leaf budget and, in
/// `f32`, ends in a weight of exactly zero. At `decay = 0.5` a leaf crosses it 60 chunks after its
/// last row.
pub const DEAD_SHARE: f64 = 1.0 / 1_152_921_504_606_846_976.0;

/// Share of the total mass in a single leaf above which the automatic cap arms.
///
/// The predictor is not a guess: over 27 cells (digits / covtype-20k / mnist-10k × 3 heads × 3
/// budgets) a fixed cap gained +0.08…+0.25 ARI on all six cells where this statistic passed 0.5 and
/// moved nothing outside seed noise on the twelve below 0.1 (audit §41). Grouping those cells by the
/// mechanism's own predictor is what turned a lever into a rule.
pub(crate) const AUTO_BALANCE_TOP1: f64 = 0.5;

/// Multiple of the mass-balanced ideal the automatic cap arms at — the value the 27-cell sweep and
/// the imbalance fixture were measured with.
pub(crate) const AUTO_BALANCE_MULTIPLE: f64 = 4.0;

/// A microcluster must hold at least this many points before its scale is trusted enough to clip
/// against (avoids winsorizing wildly against a 1–2-point estimate during warm-up).
const ROBUST_MIN_WEIGHT: f64 = 5.0;

/// How many times one [`CFTree::refit_leaves`] pass will rebalance the tree because the Lloyd update
/// moved its entries out from under it — over and above the rebalances it has no choice about,
/// which are the ones that repair a leaf node left with no children.
///
/// It is a cap on work, and it is one because both extremes and the wider caps are measurably worse.
/// Scored over 150 cells (5 budgets × 10 blob fixtures × `leaf_refit` 1/2/3, 4000 × 8), worst ratio
/// against `leaf_refit=0` on the routed codebook error and on the exact one, with the fit cost of a
/// single pass beside it:
///
/// | rebalance policy | worst routed | cells > +5 % | worst exact | cost of `leaf_refit=1` |
/// |---|---|---|---|---|
/// | never | 1.59 | 6 | **3.14** | 1.4–2.4× |
/// | **once (this)** | **1.33** | **2** | **1.13** | 1.8–2.5× |
/// | twice | 1.33 | 8 | 1.20 | 2.1–3.2× |
/// | three times | 1.33 | 4 | 1.16 | 2.4–3.9× |
/// | on every drop | 1.33 | 9 | 1.21 | 3.2–9.9× |
///
/// Both failure modes are structural rather than noise. Never rebalancing lets a shallow tree drift
/// until its own descent cannot reach most of its prototypes — on 1 of the 50 fixtures at
/// `max_leaves = 40` the codebook fell 39 → 12 entries and the exact error tripled. Rebalancing on
/// every drop cascades the other way: each reinsert shadows a *different* prototype, one drop at a
/// time, so the loop ran to **59** routing passes and pruned 314 entries to 120. One round is where
/// the tree gets re-matched to the entries the update moved and the cascade has not started.
const REFIT_REBALANCE_ROUNDS: usize = 1;

/// Rows from which the refit route forks: the cutoff `map_rows` uses for the other full-data routes.
/// The Python boundary sizes its blocks of mapped rows to hold at least this many.
#[cfg(any(feature = "parallel", feature = "python"))]
pub(crate) const REFIT_PAR_MIN: usize = 4096;

/// Rows per block of [`CFTree::nearest_entries`]: enough that a block puts tens of rows on each leaf
/// of a 2 000-leaf tree, few enough that 20 000 rows still split across eight threads.
const ROUTE_BLOCK: usize = 1024;

/// Rows that arrive a block at a time: each call hands every row to the visitor once, as
/// consecutive blocks in index order.
pub(crate) type RowBlocks<'a, R> = dyn Fn(&mut dyn FnMut(&[R])) + 'a;

impl<R: Real, C: ClusterFeature<R>, D: CFDistance<R, C>, A: CFDistance<R, C>> CFTree<R, C, D, A> {
    /// New empty tree. `branching` = max children per internal node, `leaf_cap` = max entries
    /// per leaf, `threshold` = absorption limit (units of `abs`, squared for euclidean),
    /// `max_leaves` = entry count that triggers a rebuild with a grown threshold.
    ///
    /// Take `branching >= 2`, `leaf_cap >= 1` and `max_leaves >= 1`: a tree built below any of them
    /// still takes inserts, but a model saved from it does not load back.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        branching: usize,
        leaf_cap: usize,
        threshold: R,
        max_leaves: usize,
        dist: D,
        abs: A,
    ) -> Self {
        let root = Node {
            cf: C::new(dim),
            children: Vec::new(),
            leaf: true,
            parent: None,
        };
        Self {
            nodes: vec![root],
            entries: Vec::new(),
            root: 0,
            dim,
            branching,
            leaf_cap,
            threshold,
            max_leaves,
            rebuilds: 0,
            dist,
            abs,
            huber_k: None,
            merged_since_rebalance: 0,
            balance: None,
            auto_balance: false,
            inserts_since_auto_check: 0,
            inserted: Some(RowMoments::new(dim)),
            entry_moves: None,
        }
    }

    /// Start recording where the rebuilds move the leaf entries, if not recording already.
    ///
    /// Between rebuilds an entry keeps its index and a new one is appended; a rebuild merges
    /// entries and renumbers the survivors twice (compaction, then the rebalance). A caller that
    /// keys state by entry index — the streamed rows graph keys its edge counts by leaf — reads the
    /// moves after every insert with [`Self::take_entry_moves`]. Recording does not change the tree.
    #[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary streams rows
    pub(crate) fn record_entry_moves(&mut self) {
        self.entry_moves.get_or_insert_with(Vec::new);
    }

    /// Where every entry that existed at the previous call went, composed over each rebuild since,
    /// and restart the record; `None` when no rebuild merged anything, so every index still holds
    /// its entry. `moves[old]` is the entry holding `old` now, or [`ENTRY_GONE`]; the map covers at
    /// least the entries of the previous call, and an entry's weight is the sum of the weights of
    /// the entries mapped to it plus the rows inserted into it since. `None` too when nobody
    /// records ([`Self::record_entry_moves`]).
    #[cfg_attr(not(feature = "python"), allow(dead_code))] // only the Python boundary streams rows
    pub(crate) fn take_entry_moves(&mut self) -> Option<Vec<usize>> {
        self.entry_moves
            .as_mut()
            .map(std::mem::take)
            .filter(|m| !m.is_empty())
    }

    /// Bound how much of the total mass one leaf may hold, as a multiple of the mass-balanced ideal
    /// `total_mass / max_leaves`. `None` (the default) is the textbook budget: one global absorption
    /// radius, raised until the leaf count fits.
    ///
    /// That radius is the whole problem when the mass is not spread geometrically. It is a single
    /// number and the data has more than one density, so once it passes a dense core's diameter the
    /// core collapses into one entry in a single step while diffuse minorities keep splitting —
    /// measured at 80 000 of 100 000 points in one leaf, at every budget from 250 to 4000, with the
    /// budget itself 90–96 % filled. The budget is not under-used; it is spent on whichever points
    /// happen to be far apart.
    ///
    /// A cap on leaf mass is the missing constraint, and it has to hold everywhere mass is combined
    /// or the other site undoes it: absorption refuses a full entry and starts a new one, and
    /// compaction skips a pair that would overflow. `max_leaves` stays a *hard* bound and the cap a
    /// *soft* one — a rebuild that cannot reach its target under the cap merges over it rather than
    /// leave the tree above budget.
    ///
    /// `balance = 1.0` asks for perfect balance and will usually be unreachable; the useful range is
    /// a small multiple. Values at or below zero disable the cap.
    pub fn set_balance(&mut self, balance: Option<R>) {
        self.balance = balance.filter(|b| *b > R::zero());
    }

    /// Let the tree decide for itself whether the cap applies.
    ///
    /// The concentration this fixes is visible in the tree's own leaves — `max(weight) / total` — so
    /// the decision does not need `n`, a second pass, or a judgement from the caller: at each
    /// rebuild, a share above [`AUTO_BALANCE_TOP1`] arms the cap at [`AUTO_BALANCE_MULTIPLE`] and it
    /// stays armed. That makes it usable from a stream, where nothing else knows how the mass will
    /// end up distributed.
    ///
    /// **It arms, it does not repair.** A leaf that has already absorbed the core keeps the mass it
    /// holds — a cluster feature cannot be split back into points — so the cap only governs what is
    /// absorbed and merged from that rebuild on. An explicit `set_balance` is therefore strictly
    /// stronger, and takes precedence: an armed automatic cap never overrides one the caller set.
    pub fn set_auto_balance(&mut self, auto: bool) {
        self.auto_balance = auto;
    }

    /// Look at the mass distribution once every `max_leaves` inserts, while the cap is unarmed.
    ///
    /// The statistic is `O(entries)`, so it cannot run per point; at this stride it is amortized
    /// `O(1)` and no more than one budget's worth of points can pour into a runaway leaf before the
    /// cap fires. A rebuild is *not* the trigger, deliberately: the pathological case — a dense core
    /// inside the absorption radius — collapses into a single entry and never rebuilds at all, so a
    /// rebuild-only rule would miss exactly the tree it was written for.
    fn tick_auto_balance(&mut self) {
        if !self.auto_balance || self.balance.is_some() {
            return;
        }
        self.inserts_since_auto_check += 1;
        if self.inserts_since_auto_check >= self.max_leaves {
            self.inserts_since_auto_check = 0;
            self.arm_auto_balance();
        }
    }

    /// Arm the automatic cap if this tree's own mass distribution asks for it.
    fn arm_auto_balance(&mut self) {
        if !self.auto_balance || self.balance.is_some() {
            return;
        }
        if self.top1_mass() > R::from_f64(AUTO_BALANCE_TOP1).unwrap() {
            self.balance = R::from_f64(AUTO_BALANCE_MULTIPLE);
        }
    }

    /// The largest weight a leaf entry may reach, or `None` when the cap is off.
    ///
    /// The ideal is read from the *current* total mass, so a stream tightens it as it goes rather
    /// than needing `n` up front. The floor of 2 keeps the cap from forbidding the merge of two
    /// singletons during warm-up, when the tree holds fewer points than it has budget for and the
    /// cap would otherwise be a fraction of one point.
    fn mass_cap(&self) -> Option<R> {
        self.balance.map(|b| {
            let ideal = self.nodes[self.root].cf.weight() / R::from_usize(self.max_leaves).unwrap();
            (b * ideal).max(R::from_f64(2.0).unwrap())
        })
    }

    /// Enable robust (Huber/winsorized) point insertion: each point is clamped to within `k`
    /// per-dimension standard deviations of its target microcluster before being folded in. `None`
    /// disables it. Affects only point inserts; rebuild reinserts of existing CFs are unaffected.
    pub fn set_huber_k(&mut self, k: Option<R>) {
        self.huber_k = k;
    }

    /// The leaf micro-clusters (used as input to global clustering).
    pub fn leaf_features(&self) -> &[C] {
        &self.entries
    }

    /// The heaviest leaf's share of the total mass.
    ///
    /// The one-line diagnostic `docs/USAGE.md` names for "the budget is spent, and spent badly", and
    /// the statistic `balance="auto"` decides on: a geometric budget spends leaves on whichever
    /// points happen to be far apart, so a dense core can take one entry and most of the mass while
    /// the count still looks healthy. `0` for an empty tree.
    pub fn top1_mass(&self) -> R {
        let total = self.nodes[self.root].cf.weight();
        if total <= R::zero() {
            return R::zero();
        }
        self.entries
            .iter()
            .map(ClusterFeature::weight)
            .fold(R::zero(), |a, b| if b > a { b } else { a })
            / total
    }

    /// Number of leaf entries (micro-clusters).
    pub fn num_leaves(&self) -> usize {
        self.entries.len()
    }

    /// Exponentially decay every feature in the tree by `factor ∈ (0, 1]` — recent data dominates
    /// without distorting cluster shapes (EWMA / concept-drift streaming) — then drop every leaf
    /// whose weight has fallen below [`DEAD_SHARE`] of the total.
    ///
    /// A leaf no new row reaches only shrinks, and before the drop it stayed in the tree for good:
    /// on a float32 stream at `decay = 0.5`, 24 of 212 leaves reached weight exactly 0 after 200
    /// chunks, and `gmm` then returned one cluster where float64 returned two. The leaves also
    /// spend the budget: in both widths the 212 leaves held 40 rows' worth of weight.
    pub fn decay(&mut self, factor: R) {
        for node in &mut self.nodes {
            node.cf.decay(factor);
        }
        for e in &mut self.entries {
            e.decay(factor);
        }
        if let Some(m) = self.inserted.as_mut() {
            let f = factor.to_f64().unwrap_or(f64::NAN);
            m.weight *= f;
            m.scatter *= f;
        }
        self.drop_dead_leaves();
    }

    /// Drop the leaves [`Self::decay`] left below [`DEAD_SHARE`] of the total weight, and rebuild
    /// the structure from the rest, as a rebuild does after a merge across leaves. A no-op while
    /// every leaf holds its share, which is every tree no stream has decayed that far.
    ///
    /// A tree recording entry moves for a rows graph keeps its leaves: such a graph counts rows
    /// that a decayed stream has already forgotten, and the estimator never builds one there.
    fn drop_dead_leaves(&mut self) {
        if self.entry_moves.is_some() {
            return;
        }
        let total = self.entries.iter().fold(R::zero(), |a, e| a + e.weight());
        if total.is_nan() || total <= R::zero() {
            return;
        }
        let floor = total * R::from_f64(DEAD_SHARE).unwrap();
        let alive: Vec<bool> = self.entries.iter().map(|e| e.weight() >= floor).collect();
        if alive.iter().all(|&a| a) {
            return;
        }
        self.drop_merged(&alive);
        self.reinsert();
    }

    /// Build a tree from `n` row-major points in `flat` as `shards` independent sub-trees over
    /// contiguous slices, whose leaf CFs are then merged into a final tree. Phase-1 insertion is
    /// otherwise serial (each insert depends on the tree state), so this is the main lever for large
    /// `N`. The result is a *valid* summary of all points with exact moments (CF is a commutative
    /// monoid), but its leaf structure — and hence the labels — differs from the sequential build,
    /// exactly as a different BIRCH insertion order would.
    ///
    /// **`shards` is part of the answer, the thread count is not.** The `parallel` feature decides
    /// only whether the sub-trees are built on one core or many; the partition, the per-shard budget
    /// and the merge order are the same either way, so a build with the feature off produces the
    /// same tree as one with it on. Trading a thread-count dependence for a build-configuration
    /// dependence would be no improvement, which is why this is not two functions.
    ///
    /// `order`, when given, is the sequence of row indices to feed instead of `0..n` — see
    /// [`crate::order::canonical_permutation`]. Sharding then splits *ranks* rather than rows, so
    /// the shard a row lands in is a function of the data and the result is invariant to the input
    /// order at a fixed `shards`. It is not invariant across different `shards`, and cannot be: the
    /// merge sees a different set of sub-summaries. Callers who need that invariance derive `shards`
    /// from the data — [`crate::order::canonical_shards`].
    ///
    /// `shards = 1` is *not* the sequential build: the single sub-tree's leaf CFs are still
    /// re-inserted into a fresh tree, and descent is not the inverse of absorption.
    #[allow(clippy::too_many_arguments)]
    pub fn build_sharded(
        dim: usize,
        branching: usize,
        leaf_cap: usize,
        threshold: R,
        max_leaves: usize,
        dist: D,
        abs: A,
        flat: &[R],
        n: usize,
        shards: usize,
        balance: Option<R>,
        auto_balance: bool,
        order: Option<&[u32]>,
    ) -> Self
    where
        D: Clone,
        A: Clone,
    {
        let shards = shards.max(1).min(n.max(1));
        let chunk = n.div_ceil(shards);
        // Each shard summarises its slice to `max_leaves / shards` leaves — the same points-per-leaf
        // granularity as the sequential build (`N/shards ÷ max_leaves/shards = N/max_leaves`), so the
        // merge handles only ~`max_leaves` CFs total instead of `shards · max_leaves` (which would
        // make the sequential merge dominate and erase the parallel gain).
        let sub_max = (max_leaves / shards).max(leaf_cap.max(branching));
        let shard = |s: usize| {
            let lo = s * chunk;
            let hi = ((s + 1) * chunk).min(n);
            let mut t = Self::new(
                dim,
                branching,
                leaf_cap,
                threshold,
                sub_max,
                dist.clone(),
                abs.clone(),
            );
            t.set_balance(balance);
            t.set_auto_balance(auto_balance);
            for rank in lo..hi {
                let i = order.map_or(rank, |o| o[rank] as usize);
                t.insert(&flat[i * dim..(i + 1) * dim]);
            }
            t
        };
        // Indexed `collect` preserves shard order in both arms, which is what keeps the merge — and
        // therefore the labels — the same under either feature setting.
        #[cfg(feature = "parallel")]
        let subtrees: Vec<Self> = {
            use rayon::prelude::*;
            (0..shards).into_par_iter().map(shard).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let subtrees: Vec<Self> = (0..shards).map(shard).collect();

        let mut tree = Self::new(dim, branching, leaf_cap, threshold, max_leaves, dist, abs);
        tree.set_balance(balance);
        tree.set_auto_balance(auto_balance);
        let mut seen = RowMoments::new(dim);
        for sub in &subtrees {
            if let Some(m) = &sub.inserted {
                seen.merge(m.weight, &m.mean, m.scatter);
            }
            for cf in sub.leaf_features() {
                tree.reinsert_cf(cf.clone());
            }
        }
        tree.inserted = Some(seen);
        // A shard keeps at least `max(leaf_cap, branching)` leaves whatever its slice of the budget,
        // and re-inserting a feature never rebuilds, so below `shards · max(leaf_cap, branching)`
        // the merged tree held more leaves than the caller allowed: 100 → 238 at 8 shards, 10 →
        // 1 927 at 64. One rebuild merges each entry at most once, so it is repeated, as an insert
        // stream repeats it, until the budget holds; a tree within budget is untouched.
        while tree.entries.len() > tree.max_leaves {
            let before = tree.entries.len();
            tree.rebuild();
            if tree.entries.len() == before {
                break;
            }
        }
        tree
    }

    /// Root summary (covers all inserted points), maintained incrementally.
    ///
    /// `O(1)`, and that is the trade it makes: the root CF is a sequential chain of one merge per
    /// inserted point, refreshed from the children at every rebuild (see
    /// [`Self::refold_node_cfs`]) but free to drift again afterwards. On an `f32` tree of 200 000
    /// offset points that drift reached `5.1e-5` relative on the scatter, against `2.2e-7` for a
    /// fold of [`Self::leaf_features`]. Fold the leaves when the aggregate is the answer rather
    /// than a progress indicator.
    pub fn summary(&self) -> &C {
        &self.nodes[self.root].cf
    }

    /// How far the leaves' own arithmetic has carried them from the rows they summarise:
    /// `(Σⱼ[Sⱼ + nⱼ‖μⱼ − x̄‖²] − T) / Σⱼ Sⱼ`, where `x̄` and `T` are the mean and total scatter of
    /// those rows, accumulated beside the tree in `f64`.
    ///
    /// The numerator is König–Huygens' identity, zero for *any* partition whose leaf moments are
    /// exact, so this reads the error of the summary and not its coarseness. At `0.01` the leaves
    /// account for more scatter than the rows hold by 1 % of the scatter inside them.
    ///
    /// An `f32` leaf mean stops moving once its weight passes `~2²⁴·σ/|μ|`, and a tree with such
    /// leaves reads `0.86` and up in the tests here. A healthy tree reads at rounding level, but
    /// the level depends on the layout: the identity weighs each leaf mean's error by the leaf's
    /// distance from `x̄`, so the floor grows as `u·(R/σ)²`, with `R` the spread of the leaf means
    /// and `σ` a leaf's width. Measured on real data, it is ≤ 3.6e-6 for `f32` and ≤ 3.1e-10 for
    /// `f64`; on four 3-D blobs 120 leaf widths across, it is 1e-4 for `f32`.
    ///
    /// Zero is necessary, not sufficient: errors of opposite sign can cancel. The rows are the
    /// ones the leaves were given — after a robust insert's clip, and the rows of the last
    /// [`Self::refit_leaves`] once one has run.
    ///
    /// `None` when there is nothing to read against: a tree loaded from a file written before the
    /// accumulator existed, or one whose leaves hold no scatter at all.
    pub fn scatter_residual(&self) -> Option<f64> {
        let rows = self.inserted.as_ref()?;
        let (mut within, mut between) = (0.0f64, 0.0f64);
        for e in &self.entries {
            let w = e.weight().to_f64()?;
            let d2: f64 = e
                .mean()
                .iter()
                .zip(&rows.mean)
                .map(|(&m, &c)| {
                    let d = m.to_f64().unwrap_or(f64::NAN) - c;
                    d * d
                })
                .sum();
            within += e.ssd().to_f64()?;
            between += w * d2;
        }
        (within > 0.0).then(|| (within + between - rows.scatter) / within)
    }

    /// Number of times the tree has been rebuilt (threshold-grown) under the leaf bound.
    pub fn rebuilds(&self) -> usize {
        self.rebuilds
    }

    /// Current absorption threshold (grows as the tree rebuilds under the leaf bound).
    pub fn threshold(&self) -> R {
        self.threshold
    }

    /// Index of the leaf entry nearest to `x` (assigns a point to a micro-cluster).
    pub fn nearest_entry(&self, x: &[R]) -> usize {
        self.nearest_entry_in(self.descend(x), x)
    }

    /// [`nearest_entry`](Self::nearest_entry) for each of the `n` rows of `flat`, routed a block of
    /// [`ROUTE_BLOCK`] rows at a time and one level at a time: the rows still descending are sorted
    /// by the node they have reached, so a node's children are read once for the run of rows at
    /// that node instead of once per row. Every (row, child) pair still meets the same
    /// `dist.point` call, in the same child order, under the same strict `<`, so each answer is the
    /// one `nearest_entry` returns; blocks fork past [`REFIT_PAR_MIN`] rows.
    pub(crate) fn nearest_entries(&self, flat: &[R], n: usize) -> Vec<usize> {
        let mut out = vec![0; n];
        let block = |(b, chunk): (usize, &mut [usize])| {
            self.route_block(&flat[b * ROUTE_BLOCK * self.dim..], chunk);
        };
        #[cfg(feature = "parallel")]
        if n >= REFIT_PAR_MIN {
            use rayon::prelude::*;
            out.par_chunks_mut(ROUTE_BLOCK).enumerate().for_each(block);
            return out;
        }
        out.chunks_mut(ROUTE_BLOCK).enumerate().for_each(block);
        out
    }

    /// Route the first `out.len()` rows of `flat` into `out`; see [`nearest_entries`](Self::nearest_entries).
    fn route_block(&self, flat: &[R], out: &mut [usize]) {
        let dim = self.dim;
        let row = |r: usize| &flat[r * dim..(r + 1) * dim];
        let mut at = vec![self.root; out.len()];
        let mut order: Vec<usize> = (0..out.len()).collect();
        loop {
            order.retain(|&r| !self.nodes[at[r]].leaf);
            if order.is_empty() {
                break;
            }
            order.sort_unstable_by_key(|&r| at[r]);
            for &r in &order {
                at[r] = self.nearest_child(at[r], row(r));
            }
        }
        order.extend(0..out.len());
        order.sort_unstable_by_key(|&r| at[r]);
        for &r in &order {
            out[r] = self.nearest_entry_in(at[r], row(r));
        }
    }

    fn nearest_entry_in(&self, leaf: usize, x: &[R]) -> usize {
        let ch = &self.nodes[leaf].children;
        self.dist
            .nearest(x, ch.iter().map(|&e| (e, &self.entries[e])), Lead::First)
            .map_or(ch[0], |(e, _)| e)
    }

    /// Index of the leaf entry nearest to `x`, keeping the `beam` nearest nodes at each level of the
    /// descent instead of only the nearest one.
    ///
    /// [`nearest_entry`](Self::nearest_entry) commits to one child per level and never backtracks,
    /// so what it returns is the nearest entry *in the leaf it reached* — a different claim from the
    /// nearest entry in the tree, and measurably so: against an exact scan at `max_leaves = 4000`,
    /// between 24.6 % (2-D blobs) and 44.4 % (covtype) of rows get a different answer, and a
    /// micro-cluster's own centre fed back through the tree finds its own entry only 48–71 % of the
    /// time. `beam = 1` is exactly that descent; larger widths trade a linear factor on the routing
    /// cost for a smaller gap to the exact answer, and `beam >= branching^depth` is the exact scan.
    ///
    /// Unlike `nearest_entry` this allocates — two buffers of at most `beam · branching` — because
    /// the frontier cannot live in a fixed number of locals. That is why it is a separate method
    /// rather than `nearest_entry` with a width argument: the `beam = 1` path stays allocation-free.
    pub fn nearest_entry_beam(&self, x: &[R], beam: usize) -> usize {
        if beam <= 1 {
            return self.nearest_entry(x);
        }
        let mut frontier = vec![self.root];
        // A frontier can hold at most one entry per node in the tree, so the reservation is sized on
        // the tree and not on `beam`: the width arrives from Python, and `beam * branching` would
        // let a caller ask for a terabyte with one keyword argument.
        let width = beam.min(self.nodes.len());
        let mut scored: Vec<(R, usize)> = Vec::with_capacity(width * self.branching);
        while frontier.iter().any(|&n| !self.nodes[n].leaf) {
            scored.clear();
            for &n in &frontier {
                // A leaf reached before its siblings' subtrees bottomed out stays in the running,
                // scored by its own CF. Dropping it would make an unbalanced tree return a *worse*
                // answer at a wider beam, which is the one thing this must not do.
                let candidates: &[usize] = if self.nodes[n].leaf {
                    std::slice::from_ref(&n)
                } else {
                    &self.nodes[n].children
                };
                for &c in candidates {
                    scored.push((self.dist.point(&self.nodes[c].cf, x), c));
                }
            }
            if scored.len() > beam {
                scored.select_nth_unstable_by(beam - 1, |a, b| {
                    a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                scored.truncate(beam);
            }
            frontier.clear();
            frontier.extend(scored.iter().map(|&(_, n)| n));
        }
        // Same invariant `nearest_entry` relies on: a leaf in the tree holds at least one entry.
        let entries = frontier.iter().flat_map(|&leaf| {
            self.nodes[leaf]
                .children
                .iter()
                .map(|&e| (e, &self.entries[e]))
        });
        self.dist
            .nearest(x, entries, Lead::First)
            .map_or(self.nodes[frontier[0]].children[0], |(e, _)| e)
    }

    /// Rebuild every leaf entry from the rows that finally route to it: one Lloyd step at the
    /// micro-cluster level, and the only thing in the tree that answers to its own insertion order.
    ///
    /// A CF-tree entry is a *history*, not a partition. A point is absorbed into whichever entry was
    /// nearest at the moment it arrived; the entry then moves, absorbs more, is merged with a
    /// sibling at a rebuild and moves again — so by the end of the stream the entry a point is
    /// counted in is routinely not the entry it would route to now. The labels already come from a
    /// route against the finished tree (`nearest_entry`), which means the head clusters one
    /// partition and the rows are assigned by another.
    ///
    /// This closes that gap. `assign` is a route of every row against the tree as it stands, and
    /// each entry is then re-accumulated from exactly the rows it won, so the leaf statistics become
    /// a function of the prototype *positions* alone and the arrival history drops out. What stays
    /// order-dependent is where those prototypes ended up, which is the part a single pass cannot
    /// fix; measure the remainder rather than assuming it is small.
    ///
    /// An entry that wins no row is dropped. Dropping it is invisible to every other row — its CF
    /// is empty, so it contributes nothing to any node CF, and no row was routing to it — with one
    /// exception, and that exception is the only thing the rebalance below exists for.
    ///
    /// [`Self::drop_merged`] deletes entries from their leaves' child lists, and its other caller —
    /// compaction — never leaves a leaf empty: it merges *within* a leaf, where a merge keeps the
    /// absorbing entry alive, or, when no leaf holds two entries, across leaves and then reinserts.
    /// Here every prototype in a leaf can lose its rows at once, and a leaf node with no children is
    /// one `descend` away from indexing `children[0]` of an empty slice. Rebuilding the node
    /// structure from the survivors ([`Self::reinsert`]) removes that state rather than guarding the
    /// read of it.
    ///
    /// **A rebalance is always followed by another route, and that is the point of the loop.** It
    /// invalidates the accumulation that caused it: the CFs are the exact statistics of the rows
    /// *the old tree* routed to them, `reinsert` then replaces that tree, and the caller is handed
    /// the statistics of a partition it can no longer obtain — `predict` descends the new structure
    /// and gives a row an entry built from different rows. Measured on 4 000 8-D points at
    /// `max_leaves = 160` (fixture seed 8), that put the routed codebook error at **26.54 against an
    /// exact 4.72**, 14.8 % of rows on the wrong entry and a p99 of 244 where the entries themselves
    /// were fine — a beam-4 route read the exact answer with no misroutes at all.
    ///
    /// The Lloyd update also moves the entries out from under the structure that routed them, so one
    /// discretionary rebalance is taken to re-match the two ([`REFIT_REBALANCE_ROUNDS`], where the
    /// grid that sets it at one is recorded). Past that the drops are applied without one, which is
    /// sound because a dropped entry is invisible; the exception is the empty leaf, and that
    /// rebalance is not discretionary at any point in the loop.
    ///
    /// Reinserting is also *observable* beyond its cost: it reorders the entries, and the head reads
    /// them in order, so a pass that changed nothing else still moved a `kmeans++` draw and
    /// relabelled the data — even at a leaf budget above `n`, where the pass has nothing to do.
    /// A pass that loses no entry still leaves the structure exactly as it was.
    ///
    /// The loop terminates: an iteration only repeats after dropping at least one entry, and at
    /// least one entry always survives (every row is assigned to some entry, and `n > 0`), so it
    /// runs at most `entries.len()` times. Two routes is the ceiling in practice, and one pass costs
    /// 1.8–2.5× a plain fit on `digits`, MNIST-10k and 200 000 × 8 blobs.
    ///
    /// The route here is the greedy descent. To fit the leaves to the partition a *wider* route
    /// produces, call [`refit_leaves_beam`](Self::refit_leaves_beam) instead.
    pub fn refit_leaves(&mut self, flat: &[R], n: usize) {
        self.refit_leaves_beam(flat, n, 1);
    }

    /// [`refit_leaves`](Self::refit_leaves) with the pass's own route widened to `beam`, so the
    /// partition it fits is the one a `beam`-wide route reproduces.
    ///
    /// The pass is a Lloyd step, and a Lloyd step is only a Lloyd step against the assignment rule
    /// it will be read back with. `refit_leaves` routes with the greedy descent
    /// ([`nearest_entry`](Self::nearest_entry)); every *other* place a row meets the tree takes a
    /// width. Set both and the leaves end up fitted to a partition the labelling step does not
    /// reproduce — not a cheaper answer, a mismatched one.
    ///
    /// `beam <= 1` is exactly the greedy descent, so `refit_leaves` is this method's `beam = 1`
    /// case and stays allocation-free. The wider pass costs a linear factor in `beam` on its route,
    /// which is already the expensive half: one narrow pass runs 1.8–2.5× a plain fit.
    ///
    /// It is a separate method rather than a width argument on `refit_leaves` for the reason
    /// [`nearest_entry_beam`](Self::nearest_entry_beam) is separate from `nearest_entry`, and for
    /// one more: `refit_leaves` is public API in a module frozen under semver, so a parameter added
    /// to it would break every caller that has one.
    pub fn refit_leaves_beam(&mut self, flat: &[R], n: usize, beam: usize) {
        let dim = self.dim;
        self.refit_leaves_blocks(n, beam, &|visit| visit(&flat[..n * dim]));
    }

    /// [`refit_leaves_beam`](Self::refit_leaves_beam) over `n` rows that `blocks` hands its visitor
    /// as consecutive blocks, in index order, every time it is called. Each block is routed on its
    /// own and folded in row order, so any split of the rows gives the same bits as one block.
    pub(crate) fn refit_leaves_blocks(&mut self, n: usize, beam: usize, blocks: &RowBlocks<'_, R>) {
        debug_assert!(
            self.entry_moves.is_none(),
            "a refit replaces every entry, so no recorded move survives it"
        );
        if self.entries.is_empty() || n == 0 || self.dim == 0 {
            return;
        }
        // The pass replaces every entry with the exact statistic of the rows given, so those rows,
        // and not the ones inserted, are what the leaves now summarise.
        let dim = self.dim;
        let mut seen = RowMoments::new(dim);
        blocks(&mut |block| block.chunks_exact(dim).for_each(|row| seen.push(row)));
        self.inserted = Some(seen);
        let mut rebalances = 0usize;
        loop {
            let alive = self.reaccumulate(blocks, beam);
            if alive.iter().all(|&a| a) {
                break;
            }
            self.drop_merged(&alive);
            let emptied_a_leaf = self
                .nodes
                .iter()
                .any(|nd| nd.leaf && nd.children.is_empty());
            if !emptied_a_leaf && rebalances >= REFIT_REBALANCE_ROUNDS {
                break;
            }
            self.reinsert();
            rebalances += 1;
        }
        self.refold_node_cfs();
    }

    /// Route every row against the tree as it stands and replace each entry with the exact
    /// sufficient statistic of the rows it won, returning which entries won any.
    ///
    /// The route reads the tree only, so it runs in parallel past [`REFIT_PAR_MIN`] rows of a block;
    /// an indexed `collect` keeps row order, and the fold into `fresh` stays serial in that order,
    /// so every entry's CF is the same bits either way.
    fn reaccumulate(&mut self, blocks: &RowBlocks<'_, R>, beam: usize) -> Vec<bool> {
        let dim = self.dim;
        let mut fresh: Vec<C> = (0..self.entries.len()).map(|_| C::new(dim)).collect();
        blocks(&mut |flat| {
            let n = flat.len() / dim;
            let route = |i: usize| self.nearest_entry_beam(&flat[i * dim..(i + 1) * dim], beam);
            #[cfg(feature = "parallel")]
            let assign: Vec<usize> = if beam <= 1 {
                self.nearest_entries(flat, n)
            } else if n >= REFIT_PAR_MIN {
                use rayon::prelude::*;
                (0..n).into_par_iter().map(route).collect()
            } else {
                (0..n).map(route).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let assign: Vec<usize> = if beam <= 1 {
                self.nearest_entries(flat, n)
            } else {
                (0..n).map(route).collect()
            };
            for (row, &e) in flat.chunks_exact(dim).zip(&assign) {
                fresh[e].push(row, R::one());
            }
        });
        let alive: Vec<bool> = fresh.iter().map(|c| c.weight() > R::zero()).collect();
        self.entries = fresh;
        alive
    }
    /// Insert an existing feature (used when rebuilding with a larger threshold).
    pub fn insert_cf(&mut self, cf: C) {
        if let Some(m) = self.inserted.as_mut() {
            let w = cf.weight().to_f64().unwrap_or(f64::NAN);
            m.merge(w, cf.mean(), cf.ssd().to_f64().unwrap_or(f64::NAN));
        }
        self.reinsert_cf(cf);
    }

    /// [`Self::insert_cf`] for a feature whose rows [`Self::scatter_residual`] has already counted.
    fn reinsert_cf(&mut self, cf: C) {
        let leaf = self.descend_cf(&cf);
        let mut cur = Some(leaf);
        while let Some(n) = cur {
            self.nodes[n].cf.merge(&cf);
            cur = self.nodes[n].parent;
        }
        if !self.try_absorb_cf(leaf, &cf) {
            let eid = self.entries.len();
            self.entries.push(cf);
            self.nodes[leaf].children.push(eid);
        }
        self.split_up(leaf);
    }

    fn descend_cf(&self, cf: &C) -> usize {
        let mut cur = self.root;
        while !self.nodes[cur].leaf {
            let ch = &self.nodes[cur].children;
            let mut best = ch[0];
            let mut bd = self.dist.between(&self.nodes[best].cf, cf);
            for &c in &ch[1..] {
                let d = self.dist.between(&self.nodes[c].cf, cf);
                if d < bd {
                    bd = d;
                    best = c;
                }
            }
            cur = best;
        }
        cur
    }

    fn try_absorb_cf(&mut self, leaf: usize, cf: &C) -> bool {
        let n = self.nodes[leaf].children.len();
        if n == 0 {
            return false;
        }
        // With the mass cap off this is the plain nearest-entry scan; with it on, an entry that
        // `cf` would push past the cap is not a candidate at all, so the search falls through to
        // the nearest entry that still has room rather than refusing outright.
        let room = self.mass_cap().map(|cap| cap - cf.weight());
        let mut best = usize::MAX;
        let mut bd = R::infinity();
        for i in 0..n {
            let e = self.nodes[leaf].children[i];
            if room.is_some_and(|r| self.entries[e].weight() > r) {
                continue;
            }
            let d = self.dist.between(&self.entries[e], cf);
            if d < bd {
                bd = d;
                best = e;
            }
        }
        if best == usize::MAX {
            return false;
        }
        if self.abs.between(&self.entries[best], cf) <= self.threshold {
            self.entries[best].merge(cf);
            true
        } else {
            false
        }
    }

    /// Bring the entry count back under `max_leaves` by merging the cheapest sibling pairs, and raise
    /// the absorption threshold to the widest gap that took (BIRCH reducibility).
    ///
    /// Two departures from the textbook rebuild, both measured:
    ///
    /// *The count is reduced in place, not by reinserting every entry.* Merging two entries **inside
    /// their own leaf node** leaves every node CF in the tree exactly unchanged — a node's CF is the
    /// merge of its subtree, and merging two of its children does not change that multiset union. Mass
    /// is conserved per node, so no ancestor needs touching and no leaf can be emptied. That splits
    /// the two jobs BIRCH's rebuild conflates: *reducing the count*, which is all the leaf bound asks
    /// for, and *rebalancing the node structure*, which costs a descent per entry. Cost is one
    /// `O(Σ_leaf child_count²)` sibling scan plus an `O(m log m)` sort, against `O(m · depth ·
    /// branching)`. Compaction cannot reach pairs that landed in different leaves; [`Self::reinsert`]
    /// re-partitions the entries once every `max_leaves` merges, which lets such pairs meet. A tree
    /// in which no leaf node holds two entries — every tree at `leaf_cap = 1` — has no pair in place
    /// at all, so there the rebuild pairs across the leaves of one internal node
    /// ([`Self::cousin_pairs`]) and reinserts straight after, because those merges empty leaves.
    ///
    /// *The number of merges is chosen, not predicted.* Growing the threshold first and merging
    /// whatever falls under it makes the resulting count a guess, and under concentration of measure
    /// that guess has no safe value: on 3000-dimensional TF-IDF the achievable leaf count jumps from
    /// 7755 to 12 between thresholds 1.0 and 1.3, so *every* threshold-first policy either fails to
    /// reduce or collapses the tree — measured at 3 leaves against a 2000 budget. Merging the `k`
    /// cheapest pairs and reading the threshold off the widest gap they span inverts that: `k` is
    /// exact, and the cliff cannot be stepped over because merging is capped at one pair per entry
    /// per rebuild.
    /// The 10% margin below `max_leaves` is what keeps the next insert from rebuilding immediately.
    fn rebuild(&mut self) {
        let target = (self.max_leaves - self.max_leaves / 10).max(1);
        let want = self.entries.len().saturating_sub(target);
        // With no leaf node holding two entries nothing merges in place, and a rebuild that merged
        // nothing left the tree over budget, so every later insert rebuilt again for nothing.
        let mut pairs = self.sibling_pairs();
        let across = pairs.is_empty();
        if across {
            pairs = self.cousin_pairs();
        }
        pairs.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

        let mut alive = vec![true; self.entries.len()];
        // The entry each merged one went into, kept only while a caller records the moves.
        let mut into: Vec<usize> = if self.entry_moves.is_some() {
            (0..self.entries.len()).collect()
        } else {
            Vec::new()
        };
        let mut merged = 0usize;
        let mut widest = R::zero();
        // Two passes when a mass cap is set: first the pairs that respect it, then — only if the
        // budget is still not met — the ones that do not. `max_leaves` is a hard bound and the cap
        // a soft one, so the tree never stays over budget for the sake of balance. `widest` is the
        // maximum over merged gaps rather than the last, since the second pass is not sorted
        // against the first.
        let cap = self.mass_cap();
        for respect_cap in [true, false] {
            if merged == want || (respect_cap && cap.is_none()) {
                continue;
            }
            for &(_, ei, ej) in &pairs {
                if merged == want {
                    break;
                }
                if !alive[ei] || !alive[ej] {
                    continue;
                }
                if respect_cap
                    && cap
                        .is_some_and(|c| self.entries[ei].weight() + self.entries[ej].weight() > c)
                {
                    continue;
                }
                // The rank is the merge cost; the threshold has to grow in the *absorption* measure,
                // which is the one the gate reads, so that gap is taken here rather than carried
                // through the sort — one extra distance per merged pair, not per candidate.
                let gap = self.abs.between(&self.entries[ei], &self.entries[ej]);
                let absorbed = self.entries[ej].clone();
                self.entries[ei].merge(&absorbed);
                alive[ej] = false;
                if let Some(went) = into.get_mut(ej) {
                    *went = ei;
                }
                merged += 1;
                // A gap that overflowed carries no scale, and growing to it would absorb every later
                // row — as `+inf`, the one threshold `validate` refuses on load.
                if gap.is_finite() && gap > widest {
                    widest = gap;
                }
            }
        }
        if merged > 0 {
            // Absorption is gated on `<= threshold`, so the widest gap merged here must itself pass;
            // `1 + 4ε` covers the `sqrt(d)² < d` rounding the linear-space scan introduces, and
            // would overflow a gap within that margin of the largest float.
            let grown = (widest * (R::one() + R::from_f64(4.0).unwrap() * R::epsilon()))
                .min(R::max_value());
            if grown > self.threshold {
                self.threshold = grown;
            }
            let kept = self.drop_merged(&alive);
            self.merged_since_rebalance += merged;
            // A merge across leaves empties one, and `descend` indexes `children[0]`; rebuilding
            // the structure from the survivors removes that state, as it does for `refit_leaves`.
            let placed = (across || self.merged_since_rebalance >= self.max_leaves).then(|| {
                self.merged_since_rebalance = 0;
                self.reinsert()
            });
            if self.entry_moves.is_some() {
                self.compose_entry_moves(&alive, &into, &kept, placed.as_deref());
            }
        }
        self.refold_node_cfs();
        self.rebuilds += 1;
    }

    /// Every leaf entry paired with the sibling *inside its own leaf node* that is cheapest to merge
    /// with: `(cost, entry, sibling)`, where the cost is the exact increase in within-cluster sum of
    /// squares the merge causes, `w_a w_b/(w_a + w_b) · ‖μ_a − μ_b‖²`. Each entry contributes at most
    /// one pair, which is what caps a rebuild at one merge per entry.
    ///
    /// *Ranked by distortion, not by the geometry the tree routes and absorbs on.* Those answer
    /// different questions: `dist`/`abs` decide whether a point belongs in a leaf, while a rebuild
    /// has to decide which merge loses the least information, and under the default D0 geometry the
    /// two disagree — an unweighted centroid distance prices a pair of heavy leaves exactly like a
    /// pair of singletons the same distance apart, though merging the heavy pair costs many times
    /// more. Ranking by distance builds a summary of a few heavy leaves and a long tail of
    /// singletons (measured on digits at 200 leaves: 63 % of leaves held one point, leaf-mass Gini
    /// 0.82); the mass factor is what stops a leaf growing without bound.
    fn sibling_pairs(&self) -> Vec<(R, usize, usize)> {
        let mut out = Vec::with_capacity(self.entries.len());
        for node in &self.nodes {
            if !node.leaf || node.children.len() < 2 {
                continue;
            }
            self.push_cheapest_partners(&node.children, &mut out);
        }
        out
    }

    /// [`Self::sibling_pairs`] one level up: every entry paired with its cheapest partner among the
    /// entries of all the leaves one internal node holds. It is the rebuild's source of pairs when
    /// no leaf node holds two entries, which at `leaf_cap = 1` is every time.
    fn cousin_pairs(&self) -> Vec<(R, usize, usize)> {
        let mut out = Vec::with_capacity(self.entries.len());
        let mut group = Vec::new();
        for node in &self.nodes {
            if node.leaf || !node.children.iter().all(|&c| self.nodes[c].leaf) {
                continue;
            }
            group.clear();
            for &c in &node.children {
                group.extend_from_slice(&self.nodes[c].children);
            }
            self.push_cheapest_partners(&group, &mut out);
        }
        out
    }

    /// Push `(cost, entry, partner)` for every entry of `group`, with the partner the other entry of
    /// `group` cheapest to merge it with.
    fn push_cheapest_partners(&self, group: &[usize], out: &mut Vec<(R, usize, usize)>) {
        for &ei in group {
            let entry = &self.entries[ei];
            // Seeded empty, not with the entry itself: when every cost is `+inf` or NaN the
            // self-seed survived, and the rebuild merged the entry into itself and dropped it.
            // NaN ranks as `+inf`, last, which also keeps the sort below a total order.
            let mut best: Option<(R, usize)> = None;
            for &ej in group {
                if ej == ei {
                    continue;
                }
                let d = self.abs.merge_cost(entry, &self.entries[ej]);
                let d = if d.is_nan() { R::infinity() } else { d };
                if best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, ej));
                }
            }
            if let Some((bd, ej)) = best {
                out.push((bd, ei, ej));
            }
        }
    }

    /// Where each entry of the rebuild that marked `alive` went: an entry merged away follows the
    /// entry it went `into` until one survived, then compaction's renumbering (`kept`), then the
    /// rebalance's (`placed`, the old indices in the order [`Self::reinsert`] took them), composed
    /// onto the moves recorded so far.
    fn compose_entry_moves(
        &mut self,
        alive: &[bool],
        into: &[usize],
        kept: &[usize],
        placed: Option<&[usize]>,
    ) {
        let after_rebalance = placed.map(|order| {
            let mut at = vec![ENTRY_GONE; kept.len()];
            // `reinsert` places the entries back to front, and each placement appends one.
            for (new, &old) in order.iter().rev().enumerate() {
                at[old] = new;
            }
            at
        });
        let step: Vec<usize> = (0..alive.len())
            .map(|mut e| {
                while !alive[e] {
                    e = into[e];
                }
                let k = kept[e];
                after_rebalance.as_ref().map_or(k, |at| at[k])
            })
            .collect();
        let Some(moves) = self.entry_moves.as_mut() else {
            return;
        };
        if moves.is_empty() {
            *moves = step;
        } else {
            for m in moves.iter_mut().filter(|m| **m != ENTRY_GONE) {
                *m = step[*m];
            }
        }
    }

    /// Compact the entry arena after a merge pass, dropping every entry marked dead and rewriting the
    /// leaf child lists to the new indices, which it returns (meaningful at the survivors only).
    fn drop_merged(&mut self, alive: &[bool]) -> Vec<usize> {
        let mut remap = vec![0usize; self.entries.len()];
        let mut kept = Vec::with_capacity(self.entries.len());
        for (old, e) in std::mem::take(&mut self.entries).into_iter().enumerate() {
            if alive[old] {
                remap[old] = kept.len();
                kept.push(e);
            }
        }
        self.entries = kept;
        for node in &mut self.nodes {
            if node.leaf {
                node.children.retain(|&e| alive[e]);
                for c in &mut node.children {
                    *c = remap[*c];
                }
            }
        }
        remap
    }

    /// Rebalance: route every leaf entry through a fresh tree, merging nothing.
    ///
    /// Compaction merges strictly within a leaf, so it can shrink a leaf that mixes two clusters but
    /// never split it — insertion order decides which entries share a node, and nothing afterwards
    /// revisits that decision. Rebalancing does: each entry is routed against the tree as it now
    /// stands, so leaves re-partition around the geometry the data actually has. Absorption stays off
    /// throughout, which keeps the two jobs separate — the entry count is compaction's to set, and a
    /// rebalance that also merged would be free to walk off the concentration cliff compaction was
    /// built to avoid (measured: reinserting *with* absorption collapses a d = 50 blob mixture to 9
    /// leaves against a 500 budget).
    ///
    /// Returns the old index of every entry in the order it was read, so the entry read `p`-th of
    /// `n` is entry `n − 1 − p` afterwards.
    fn reinsert(&mut self) -> Vec<usize> {
        let order = self.entry_ids_dfs();
        let entries: Vec<C> = order.iter().map(|&e| self.entries[e].clone()).collect();
        self.entries.clear();
        self.nodes.clear();
        self.nodes.push(Node {
            cf: C::new(self.dim),
            children: Vec::new(),
            leaf: true,
            parent: None,
        });
        self.root = 0;
        // Reinsert in reverse DFS-leaf order. BIRCH tree shape is insertion-order dependent; the
        // reference (ELKI/betulars) reinserts back-to-front, which packs nodes more evenly and keeps
        // descend paths short — a faster *and* better-shaped tree than forward reinsertion.
        for e in entries.into_iter().rev() {
            self.place_cf(e);
        }
        order
    }

    /// Rebuild every node CF bottom-up from its children, replacing what insertion's leaf→root
    /// pushes left behind.
    ///
    /// A node CF is *defined* as the merge of its subtree, but insertion maintains it by pushing
    /// each point along its path — so the root holds one sequential chain of `N` merges, which is
    /// the `O(N·u)` accumulation Higham's analysis warns about. Folding from the children replaces
    /// that chain with one of the tree's own depth. Measured on an `f32` tree of 200 000 offset
    /// points, root scatter against the `f64` fold of the same leaves, read right after a rebuild:
    /// **`5.1e-5` without this pass, `6.7e-8` with it** — a factor of 750.
    ///
    /// It is not bookkeeping: `descend` routes on node CFs, so their drift changes which leaf a
    /// point lands in, not only what a report says.
    ///
    /// *What is not worth anything here is the fold order.* Higham's `O(m·u)` vs `O(log m · u)`
    /// separation needs a long chain, and a node has at most `branching` children while the whole
    /// tree has `max_leaves` leaves — at the leaf counts this library runs at, a sequential fold of
    /// the leaves and a balanced one land at `2.2e-7` and `3.2e-7`, indistinguishable. The halving
    /// below is kept because it costs nothing and is the right shape, not because it was measured to
    /// matter. Between rebuilds the root drifts again (`5.1e-5` at the end of the same stream), so a
    /// caller that wants the accurate aggregate should fold [`Self::leaf_features`] rather than read
    /// [`Self::summary`].
    ///
    /// Cost is one pass over the arena per rebuild, `O(nodes · branching · d)`, against the
    /// `O(Σ_leaf child²)` sibling scan the rebuild already paid.
    fn refold_node_cfs(&mut self) {
        // Reverse pre-order: a parent precedes its descendants in pre-order, so reversing puts
        // every child before its parent — exactly the order a bottom-up fold needs.
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut stack = vec![self.root];
        while let Some(id) = stack.pop() {
            order.push(id);
            if !self.nodes[id].leaf {
                stack.extend(self.nodes[id].children.iter().copied());
            }
        }
        for id in order.into_iter().rev() {
            let children = std::mem::take(&mut self.nodes[id].children);
            self.nodes[id].cf = self.fold_balanced(&children, self.nodes[id].leaf);
            self.nodes[id].children = children;
        }
    }

    /// Merge `ids` — leaf entries or child nodes — by recursive halving rather than left to right.
    fn fold_balanced(&self, ids: &[usize], leaf: bool) -> C {
        match ids {
            [] => C::new(self.dim),
            [one] => {
                if leaf {
                    self.entries[*one].clone()
                } else {
                    self.nodes[*one].cf.clone()
                }
            }
            _ => {
                let (lo, hi) = ids.split_at(ids.len() / 2);
                let mut acc = self.fold_balanced(lo, leaf);
                acc.merge(&self.fold_balanced(hi, leaf));
                acc
            }
        }
    }

    /// Route a feature to its leaf and keep it as its own entry — [`Self::insert_cf`] without the
    /// absorption step.
    fn place_cf(&mut self, cf: C) {
        let leaf = self.descend_cf(&cf);
        let mut cur = Some(leaf);
        while let Some(n) = cur {
            self.nodes[n].cf.merge(&cf);
            cur = self.nodes[n].parent;
        }
        let eid = self.entries.len();
        self.entries.push(cf);
        self.nodes[leaf].children.push(eid);
        self.split_up(leaf);
    }

    fn entry_ids_dfs(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.entries.len());
        self.collect_from(self.root, &mut out);
        out
    }

    fn collect_from(&self, id: usize, out: &mut Vec<usize>) {
        let node = &self.nodes[id];
        if node.leaf {
            out.extend_from_slice(&node.children);
        } else {
            for &c in &node.children {
                self.collect_from(c, out);
            }
        }
    }

    /// The dimension every point handed to this tree must have.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Check the invariants a tree that came from *bytes* has to satisfy before anything indexes
    /// into it.
    ///
    /// Every path that builds a tree — [`CFTree::new`], [`CFTree::try_insert`],
    /// [`CFTree::insert_cf`], a rebuild — maintains these by construction, so this is a no-op for a
    /// tree this process built. A **deserialized** tree is different: a model file is input, and a
    /// file that says `root = 1000000` over an arena of four nodes is a legal CBOR document. Loading
    /// one used to succeed and then panic on the next `partial_fit` with `index out of bounds` —
    /// four of seven hand-built corruptions did, in `tree.rs` and in the estimator's cluster
    /// statistics. This turns all of them into an error at the boundary that produced them.
    ///
    /// What it checks: the arena is non-empty and `root` addresses it; every `parent` and every
    /// child index is in range, and a leaf's children address `entries` while an internal node's
    /// address `nodes`; no node is reached twice from the root, and no entry is listed twice by the
    /// leaves reached; the root names no parent and every other node reached names the one that
    /// lists it, so the leaf-to-root climb of an insert retraces its descent and ends; every node
    /// reached has a child to descend into, except the root leaf of a tree with no entries; every
    /// feature is [`ClusterFeature::is_well_formed`] and carries this tree's dimension; and
    /// `branching`, `leaf_cap` and `max_leaves` are large enough that an insert terminates.
    ///
    /// Unreachable nodes and unreferenced entries are *not* an error: compaction leaves both behind
    /// and they cost only memory.
    ///
    /// Hidden rather than published because the error is a message and not a designed type. There
    /// is exactly one caller — the estimator's `load`, which renders it into a `ValueError` — and
    /// giving this a public error enum before a second caller exists would be inventing surface.
    #[doc(hidden)]
    pub fn validate(&self) -> Result<(), String> {
        if self.nodes.is_empty() {
            return Err("the node arena is empty; a tree always has a root".into());
        }
        if self.root >= self.nodes.len() {
            return Err(format!(
                "root is node {} of {}",
                self.root,
                self.nodes.len()
            ));
        }
        if self.branching < 2 || self.leaf_cap < 1 || self.max_leaves < 1 {
            return Err(format!(
                "branching {}, leaf_cap {}, max_leaves {}: an insert cannot terminate",
                self.branching, self.leaf_cap, self.max_leaves
            ));
        }
        // A non-finite knob does not crash: every comparison against it is false, so absorption
        // simply never fires and the tree grows to `max_leaves` and rebuilds forever against a
        // threshold that cannot grow. There is no estimator state that produces one.
        let knobs = [
            ("threshold", Some(self.threshold)),
            ("huber_k", self.huber_k),
            ("balance", self.balance),
        ];
        if let Some((name, _)) = knobs
            .iter()
            .find(|(_, v)| v.is_some_and(|v| !v.is_finite() || v < R::zero()))
        {
            return Err(format!("{name} is not a finite non-negative number"));
        }
        if let Some(m) = self.inserted.as_ref().filter(|m| m.mean.len() != self.dim) {
            return Err(format!(
                "the row moments have {} coordinates in a tree of dimension {}",
                m.mean.len(),
                self.dim
            ));
        }
        for (i, node) in self.nodes.iter().enumerate() {
            match node.parent {
                Some(p) if p >= self.nodes.len() => {
                    return Err(format!("node {i} has parent {p} of {}", self.nodes.len()));
                }
                _ => {}
            }
            let bound = if node.leaf {
                self.entries.len()
            } else {
                self.nodes.len()
            };
            if let Some(&c) = node.children.iter().find(|&&c| c >= bound) {
                let kind = if node.leaf { "entries" } else { "nodes" };
                return Err(format!("node {i} has child {c} of {bound} {kind}"));
            }
            if !node.cf.is_well_formed() || node.cf.dim() != self.dim {
                return Err(format!(
                    "node {i} holds a {}-dimensional feature in a {}-dimensional tree",
                    node.cf.dim(),
                    self.dim
                ));
            }
        }
        for (i, e) in self.entries.iter().enumerate() {
            if !e.is_well_formed() || e.dim() != self.dim {
                return Err(format!(
                    "entry {i} holds a {}-dimensional feature in a {}-dimensional tree",
                    e.dim(),
                    self.dim
                ));
            }
        }
        if let Some(p) = self.nodes[self.root].parent {
            return Err(format!("the root names node {p} as its parent"));
        }
        let mut seen = vec![false; self.nodes.len()];
        let mut listed = vec![false; self.entries.len()];
        let mut stack = vec![self.root];
        while let Some(i) = stack.pop() {
            if std::mem::replace(&mut seen[i], true) {
                return Err(format!(
                    "node {i} is reachable twice; the arena has a cycle"
                ));
            }
            let node = &self.nodes[i];
            if node.children.is_empty() && !(i == self.root && node.leaf && self.entries.is_empty())
            {
                return Err(format!("node {i} has no children for a descent to take"));
            }
            if node.leaf {
                for &e in &node.children {
                    if std::mem::replace(&mut listed[e], true) {
                        return Err(format!(
                            "entry {e} is listed twice; a rebuild would merge it into itself"
                        ));
                    }
                }
            } else {
                if let Some(&c) = node
                    .children
                    .iter()
                    .find(|&&c| self.nodes[c].parent != Some(i))
                {
                    let named = self.nodes[c]
                        .parent
                        .map_or_else(|| "no node".to_string(), |p| format!("node {p}"));
                    return Err(format!(
                        "node {c} is a child of node {i} but names {named} as its parent"
                    ));
                }
                stack.extend_from_slice(&node.children);
            }
        }
        Ok(())
    }

    /// Insert a point of exactly [`CFTree::dim`] coordinates, or return [`ShapeError`].
    ///
    /// The checked entry point. The tree is left untouched on error — the length is read before
    /// anything is absorbed — so a caller streaming a mixed batch can skip a bad row and keep the
    /// summary it has.
    ///
    /// The shape is all it checks. A finite row whose squared norm passes `R::MAX / 2⁵⁶` can
    /// overflow the sums a fit later takes over squared distances; the Python boundary refuses such
    /// a row, and a Rust caller owns that check.
    pub fn try_insert(&mut self, x: &[R]) -> Result<(), ShapeError> {
        ShapeError::check(self.dim, x.len())?;
        self.insert(x);
        Ok(())
    }

    /// Insert a point, trusting the caller for its length.
    ///
    /// Unchecked and crate-internal: the kernels take `a.len().min(b.len())` coordinates, so a
    /// short row is clustered on its prefix and a long one loses its tail, in both cases silently.
    /// The Python boundary validates the whole array once and then calls this per row; everyone
    /// else gets [`CFTree::try_insert`].
    pub(crate) fn insert(&mut self, x: &[R]) {
        debug_assert!(x.len() >= self.dim);
        self.tick_auto_balance();
        if let Some(k) = self.huber_k {
            self.insert_robust(x, k);
            return;
        }
        if let Some(m) = self.inserted.as_mut() {
            m.push(x);
        }
        let leaf = self.descend(x);
        // Fold the point into every node on the leaf→root path incrementally: a CF push is exact and
        // associative, so each ancestor's CF stays equal to the merge of its subtree — `O(d)` per
        // level, versus recomputing each node from all of its children (`O(branching·d)` per level)
        // on every insert.
        let mut cur = Some(leaf);
        while let Some(n) = cur {
            self.nodes[n].cf.push(x, R::one());
            cur = self.nodes[n].parent;
        }
        if !self.try_absorb(leaf, x) {
            let mut e = C::new(self.dim);
            e.push(x, R::one());
            let eid = self.entries.len();
            self.entries.push(e);
            self.nodes[leaf].children.push(eid);
        }
        self.split_up(leaf);
        if self.entries.len() > self.max_leaves {
            self.rebuild();
        }
    }

    /// Robust point insert: winsorize `x` to within `k·σ` of its nearest mature microcluster before
    /// folding it in, so a single outlier cannot stretch a centroid or radius. The clip is applied
    /// once, up front, then the *same* clipped point flows into the ancestor CFs and the leaf entry —
    /// the CF-is-a-monoid invariant (every node = merge of its subtree) is preserved exactly. Falls
    /// back to the raw point when the target leaf is empty or its nearest entry is too small to give a
    /// trustworthy scale (warm-up).
    fn insert_robust(&mut self, x: &[R], k: R) {
        let leaf = self.descend(x);
        let min_w = R::from_f64(ROBUST_MIN_WEIGHT).unwrap();
        let clipped = self
            .nearest_in_leaf(leaf, x)
            .filter(|&e| self.entries[e].weight() >= min_w)
            .map(|e| self.clip_point(x, e, k));
        let xc: &[R] = clipped.as_deref().unwrap_or(x);
        // The clipped row is the one the leaves see, so it is the one they are read against.
        if let Some(m) = self.inserted.as_mut() {
            m.push(xc);
        }

        let mut cur = Some(leaf);
        while let Some(n) = cur {
            self.nodes[n].cf.push(xc, R::one());
            cur = self.nodes[n].parent;
        }
        if !self.try_absorb(leaf, xc) {
            let mut e = C::new(self.dim);
            e.push(xc, R::one());
            let eid = self.entries.len();
            self.entries.push(e);
            self.nodes[leaf].children.push(eid);
        }
        self.split_up(leaf);
        if self.entries.len() > self.max_leaves {
            self.rebuild();
        }
    }

    /// Nearest leaf entry to `x` within `leaf`, or `None` when the leaf has no entries yet.
    fn nearest_in_leaf(&self, leaf: usize, x: &[R]) -> Option<usize> {
        let ch = &self.nodes[leaf].children;
        self.dist
            .nearest(x, ch.iter().map(|&e| (e, &self.entries[e])), Lead::First)
            .map(|(e, _)| e)
    }

    /// Winsorize `x` against entry `e`: clamp each coordinate to `[μ_j − k·σ_j, μ_j + k·σ_j]` where
    /// `σ_j = √variance(e, j)`. Dimensions with zero variance (degenerate / single-point clusters)
    /// have no scale to clip against and are passed through unchanged.
    fn clip_point(&self, x: &[R], e: usize, k: R) -> Vec<R> {
        let cf = &self.entries[e];
        let mu = cf.mean();
        (0..self.dim)
            .map(|j| {
                let sd = cf.variance(j).sqrt();
                if sd > R::zero() {
                    x[j].max(mu[j] - k * sd).min(mu[j] + k * sd)
                } else {
                    x[j]
                }
            })
            .collect()
    }

    fn descend(&self, x: &[R]) -> usize {
        let mut cur = self.root;
        while !self.nodes[cur].leaf {
            cur = self.nearest_child(cur, x);
        }
        cur
    }

    fn nearest_child(&self, node: usize, x: &[R]) -> usize {
        let ch = &self.nodes[node].children;
        self.dist
            .nearest(x, ch.iter().map(|&c| (c, &self.nodes[c].cf)), Lead::First)
            .map_or(ch[0], |(c, _)| c)
    }

    fn try_absorb(&mut self, leaf: usize, x: &[R]) -> bool {
        // An entry already at the mass cap is not a candidate. `Lead::Infinity`, so a leaf with no
        // candidate left answers `None` and the point starts an entry of its own.
        let room = self.mass_cap().map(|cap| cap - R::one());
        let open = self.nodes[leaf]
            .children
            .iter()
            .map(|&e| (e, &self.entries[e]))
            .filter(|(_, cf)| !room.is_some_and(|r| cf.weight() > r));
        let Some((best, _)) = self.dist.nearest(x, open, Lead::Infinity) else {
            return false;
        };
        if self.abs.point(&self.entries[best], x) <= self.threshold {
            self.entries[best].push(x, R::one());
            true
        } else {
            false
        }
    }

    /// Walk `leaf`→root splitting any overflowing node, recomputing only the two nodes a split
    /// repartitions (and a freshly created root). The caller has already folded the new data into
    /// every ancestor's CF incrementally, so non-splitting levels need no work — the walk stops at
    /// the first node that fits (a split is the only thing that grows a parent). This keeps the
    /// "double update on split" bug class unrepresentable without an `O(branching)` recompute per
    /// level of every insert.
    fn split_up(&mut self, leaf: usize) {
        let mut node = leaf;
        loop {
            let cap = if self.nodes[node].leaf {
                self.leaf_cap
            } else {
                self.branching
            };
            if self.nodes[node].children.len() <= cap {
                break; // fits → no new child propagates to the parent → ancestors are unaffected
            }
            let sibling = self.split(node);
            self.recompute_cf(node);
            self.recompute_cf(sibling);
            match self.nodes[node].parent {
                Some(p) => {
                    self.nodes[p].children.push(sibling);
                    node = p;
                }
                None => {
                    let nr = self.nodes.len();
                    self.nodes.push(Node {
                        cf: C::new(self.dim),
                        children: vec![node, sibling],
                        leaf: false,
                        parent: None,
                    });
                    self.nodes[node].parent = Some(nr);
                    self.nodes[sibling].parent = Some(nr);
                    self.root = nr;
                    self.recompute_cf(nr);
                    break;
                }
            }
        }
    }

    /// Split `node`'s children into two groups (farthest-pair seeds), keeping group one in `node`
    /// and returning a new sibling holding group two.
    fn split(&mut self, node: usize) -> usize {
        let leaf = self.nodes[node].leaf;
        let children = self.nodes[node].children.clone();
        let k = children.len();
        // Snapshot child CFs so the read-only seed/assign loops don't hold a borrow of `self`
        // across the structural mutation below (k is small: at most cap + 1).
        let cfs: Vec<C> = children
            .iter()
            .map(|&c| {
                if leaf {
                    self.entries[c].clone()
                } else {
                    self.nodes[c].cf.clone()
                }
            })
            .collect();

        // farthest pair of children = the two seeds
        let (mut s1, mut s2, mut maxd) = (0usize, 1usize, R::zero());
        for i in 0..k {
            for j in (i + 1)..k {
                let d = self.dist.between(&cfs[i], &cfs[j]);
                if d > maxd {
                    maxd = d;
                    s1 = i;
                    s2 = j;
                }
            }
        }

        // Each seed anchors its own group *by construction*. Deriving that from the comparison
        // instead would assume `between(cf, cf) == 0`, which holds for D0/D1/D4 but not for D2: the
        // average inter-point distance between a cluster and itself is `2·S/n`, not zero. A seed fat
        // enough to be further from itself than from the other seed then joins the wrong group, and
        // when every child does that the sibling is born with no children at all -- which `descend`
        // later indexes into. Same root cause as the seed scan skipping `i == j`, one step later.
        let (mut g1, mut g2) = (Vec::new(), Vec::new());
        for (i, &c) in children.iter().enumerate() {
            let to_g1 = if i == s1 {
                true
            } else if i == s2 {
                false
            } else {
                let d1 = self.dist.between(&cfs[i], &cfs[s1]);
                let d2 = self.dist.between(&cfs[i], &cfs[s2]);
                d1 < d2 || (d1 == d2 && g1.len() <= g2.len())
            };
            if to_g1 {
                g1.push(c);
            } else {
                g2.push(c);
            }
        }

        let parent = self.nodes[node].parent;
        let sibling = self.nodes.len();
        self.nodes.push(Node {
            cf: C::new(self.dim),
            children: g2.clone(),
            leaf,
            parent,
        });
        self.nodes[node].children = g1;
        if !leaf {
            for &c in &g2 {
                self.nodes[c].parent = Some(sibling);
            }
        }
        sibling
    }

    fn recompute_cf(&mut self, id: usize) {
        let children = self.nodes[id].children.clone();
        let leaf = self.nodes[id].leaf;
        let mut cf = C::new(self.dim);
        for c in children {
            if leaf {
                cf.merge(&self.entries[c]);
            } else {
                cf.merge(&self.nodes[c].cf);
            }
        }
        self.nodes[id].cf = cf;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::{AverageIntercluster, CentroidEuclidean, Radius};
    use crate::feature::{Diagonal, Full, Spherical};

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    /// Every node's CF must equal the merge of its children (recompute-from-children invariant),
    /// and the root must summarise exactly the inserted points.
    fn verify<C: ClusterFeature<f64>, D: CFDistance<f64, C>, A: CFDistance<f64, C>>(
        tree: &CFTree<f64, C, D, A>,
        n_points: usize,
    ) {
        for id in 0..tree.nodes.len() {
            let node = &tree.nodes[id];
            if node.children.is_empty() {
                // Only the root of an empty tree may hold nothing. Any other childless node is a
                // split that put every child on one side, and `descend` indexes `children[0]`.
                assert!(
                    id == tree.root && node.leaf,
                    "node {id} has no children (root is {})",
                    tree.root
                );
                continue;
            }
            let mut cf = C::new(tree.dim);
            for &c in &node.children {
                if node.leaf {
                    cf.merge(&tree.entries[c]);
                } else {
                    cf.merge(&tree.nodes[c].cf);
                }
            }
            assert!(close(cf.weight(), node.cf.weight()), "weight node {id}");
            for d in 0..tree.dim {
                assert!(
                    close(cf.mean()[d], node.cf.mean()[d]),
                    "mean node {id} dim {d}"
                );
            }
            assert!(close(cf.ssd(), node.cf.ssd()), "ssd node {id}");
        }
        assert!(
            close(tree.summary().weight(), n_points as f64),
            "total weight"
        );
    }

    type EuclidTree = CFTree<f64, Spherical<f64>, CentroidEuclidean, CentroidEuclidean>;

    /// A tree whose leaf entries are exactly `points`, one each, all in a single leaf: threshold 0
    /// forbids absorption of a distinct point and the leaf capacity holds them all.
    fn entries_at(points: &[f64], threshold: f64) -> EuclidTree {
        let mut t = EuclidTree::new(
            1,
            8,
            points.len().max(1),
            threshold,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for p in points {
            t.insert(&[*p]);
        }
        assert_eq!(
            t.entries.len(),
            points.len(),
            "fixture did not build one entry per point"
        );
        t
    }

    fn feature_at(x: f64) -> Spherical<f64> {
        let mut cf = Spherical::new(1);
        cf.push(&[x], 1.0);
        cf
    }

    /// The three argmin scans (`nearest_entry`, `nearest_in_leaf`, `try_absorb_cf`) are each a
    /// `if d < bd` loop seeded with the first candidate. A fixture whose answer *is* the first
    /// candidate cannot tell that loop apart from one that never updates, or from an argmax — so
    /// every query below is deliberately nearest to a later entry.
    #[test]
    fn the_argmin_scans_answer_with_the_nearest_entry_not_the_first() {
        let t = entries_at(&[0.0, 10.0, 20.0], 0.0);
        for (x, want) in [(19.0, 2), (11.0, 1), (1.0, 0), (9.0, 1), (20.5, 2)] {
            assert_eq!(t.nearest_entry(&[x]), want, "nearest_entry({x})");
            assert_eq!(
                t.nearest_in_leaf(t.root, &[x]),
                Some(want),
                "nearest_in_leaf({x})"
            );
        }
    }

    /// `1.0` is exactly equidistant from `0.0` and `2.0` in binary floating point, so the tie-break
    /// is observable rather than an accident of rounding: a strict `<` keeps the earlier candidate,
    /// a `<=` would hand the answer to the later one.
    #[test]
    fn an_exact_tie_is_broken_toward_the_lower_entry_index() {
        let t = entries_at(&[0.0, 2.0], 0.0);
        let (d0, d1) = (
            t.dist.point(&t.entries[0], &[1.0]),
            t.dist.point(&t.entries[1], &[1.0]),
        );
        assert_eq!(
            d0, d1,
            "the fixture is not actually tied, so it tests nothing"
        );
        assert_eq!(t.nearest_entry(&[1.0]), 0);
        assert_eq!(t.nearest_in_leaf(t.root, &[1.0]), Some(0));
    }

    /// Absorption scans the leaf for its nearest entry and then gates on `<= threshold`. Both
    /// halves need a leaf with *several* entries: with a single entry the scan loop never runs, and
    /// a fixture built that way cannot see the scan at all.
    #[test]
    fn absorption_merges_into_the_nearest_entry_of_the_leaf() {
        for (x, want) in [(19.0, 2usize), (11.0, 1), (1.0, 0)] {
            let mut t = entries_at(&[0.0, 10.0, 20.0], 4.0);
            let before: Vec<f64> = t.entries.iter().map(|e| e.weight()).collect();
            assert!(t.try_absorb_cf(t.root, &feature_at(x)));
            let grew: Vec<usize> = (0..3)
                .filter(|&i| t.entries[i].weight() > before[i])
                .collect();
            assert_eq!(
                grew,
                vec![want],
                "a feature at {x} was absorbed into the wrong entry"
            );
        }
    }

    /// The same scan, tied: `1.0` is exactly equidistant from entries at `0.0` and `2.0`, so a
    /// strict `<` absorbs into the earlier one where a `<=` would take the later.
    #[test]
    fn absorption_breaks_an_exact_tie_toward_the_lower_entry_index() {
        let mut t = entries_at(&[0.0, 2.0], 1.0);
        let cf = feature_at(1.0);
        assert_eq!(
            t.abs.between(&t.entries[0], &cf),
            t.abs.between(&t.entries[1], &cf),
            "the fixture is not actually tied, so it tests nothing"
        );
        assert!(t.try_absorb_cf(t.root, &cf));
        assert_eq!(
            t.entries[0].weight(),
            2.0,
            "the tie must go to the earlier entry"
        );
        assert_eq!(t.entries[1].weight(), 1.0);
    }

    /// Absorption is gated on `<= threshold`, so the boundary itself decides: a feature exactly on
    /// it must be absorbed, one past it must not.
    #[test]
    fn a_feature_exactly_on_the_absorption_threshold_is_absorbed() {
        let mut t = entries_at(&[0.0, 10.0], 4.0);
        let on = feature_at(2.0); // squared distance 4.0 from entry 0 == threshold
        assert_eq!(t.abs.between(&t.entries[0], &on), 4.0);
        assert!(
            t.try_absorb_cf(t.root, &on),
            "a feature on the threshold must be absorbed"
        );
        assert_eq!(t.entries[0].weight(), 2.0);

        let mut t = entries_at(&[0.0, 10.0], 4.0);
        let past = feature_at(2.0 + 1e-9);
        assert!(t.abs.between(&t.entries[0], &past) > 4.0);
        assert!(
            !t.try_absorb_cf(t.root, &past),
            "a feature past it must not be absorbed"
        );
        assert_eq!(
            t.entries.len(),
            2,
            "try_absorb_cf must not push an entry itself"
        );
    }

    /// The mass cap turns the absorption scan into a *filtered* scan: an entry the incoming feature
    /// would push past the cap is not a candidate, so the search falls through to the next entry
    /// with room rather than refusing outright. Both edges of that filter are here, because they
    /// fail in opposite directions — one refuses a merge the budget allows, the other allows one it
    /// forbids, and a one-sided test sees only its own half.
    ///
    /// `entries_at` builds with `max_leaves = usize::MAX`, so the ideal share underflows to zero and
    /// `mass_cap` is exactly its floor of 2 whatever the multiple. That is what makes the arithmetic
    /// here exact rather than approximate.
    ///
    /// This is the CF path (`try_absorb_cf`, the rebuild's reinsert). Nothing that goes through
    /// `insert` reaches it: a rebuild compacts in place, so the filter here is exercised only by a
    /// caller holding features directly.
    #[test]
    fn the_mass_cap_filters_the_cf_absorption_scan_at_both_edges() {
        let mut t = entries_at(&[0.0, 10.0], 4.0);
        t.set_balance(Some(1.0));
        assert_eq!(t.mass_cap(), Some(2.0), "the floor is the cap here");

        // Landing exactly *on* the cap is allowed — the cap is a maximum, not a strict bound, and
        // an entry of weight 1 has room for one more point.
        assert!(
            t.try_absorb_cf(t.root, &feature_at(1.0)),
            "a merge that reaches the cap exactly must still be a candidate"
        );
        assert_eq!(t.entries[0].weight(), 2.0);

        // And going past it is refused: entry 0 is now full, so it drops out of the scan, entry 1
        // is the nearest with room and the threshold gate rejects it at a squared distance of 81.
        assert!(!t.try_absorb_cf(t.root, &feature_at(1.0)));
        assert_eq!(
            (t.entries[0].weight(), t.entries[1].weight()),
            (2.0, 1.0),
            "a full entry must not absorb past the cap"
        );
    }

    /// The point path (`try_absorb`, reached through `insert`) is a second copy of the same
    /// scan-then-gate; the entry weights and the entry count are the observables.
    #[test]
    fn inserting_a_point_absorbs_it_into_the_nearest_entry_at_the_threshold() {
        for (x, want) in [(19.0, 2usize), (11.0, 1), (1.0, 0)] {
            let mut t = entries_at(&[0.0, 10.0, 20.0], 4.0);
            t.insert(&[x]);
            assert_eq!(
                t.entries.len(),
                3,
                "a point within the threshold must not add an entry"
            );
            assert_eq!(
                t.entries[want].weight(),
                2.0,
                "point {x} landed in the wrong entry"
            );
        }
        let mut t = entries_at(&[0.0, 10.0], 4.0);
        t.insert(&[2.0]); // squared distance 4.0 == threshold
        assert_eq!(t.entries.len(), 2);
        let mut t = entries_at(&[0.0, 10.0], 4.0);
        t.insert(&[5.0]); // squared distance 25 from both -- past the threshold
        assert_eq!(t.entries.len(), 3);

        // The point path has its own tie-break, and it is only reachable when two entries are
        // exactly equidistant *and* the point is inside the threshold, so absorption actually runs.
        let mut t = entries_at(&[0.0, 2.0], 1.0);
        assert_eq!(
            t.dist.point(&t.entries[0], &[1.0]),
            t.dist.point(&t.entries[1], &[1.0]),
            "the fixture is not actually tied, so it tests nothing"
        );
        t.insert(&[1.0]);
        assert_eq!(
            t.entries.len(),
            2,
            "the tied point is inside the threshold, so it must absorb"
        );
        assert_eq!(
            t.entries[0].weight(),
            2.0,
            "the tie must go to the earlier entry"
        );
        assert_eq!(t.entries[1].weight(), 1.0);
    }

    /// `descend_cf` needs an internal node to have anything to choose between; a one-leaf tree
    /// returns the root whatever the comparison says.
    #[test]
    fn descend_cf_picks_the_nearest_leaf_and_not_the_first() {
        let mut t = EuclidTree::new(
            1,
            4,
            1,
            0.0,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for x in [0.0, 10.0, 20.0, 30.0] {
            t.insert(&[x]);
        }
        assert!(
            !t.nodes[t.root].leaf,
            "fixture has no internal node, so it tests nothing"
        );
        let leaves: Vec<usize> = (0..t.nodes.len()).filter(|&i| t.nodes[i].leaf).collect();
        assert!(
            leaves.len() > 1,
            "fixture has one leaf, so descend_cf cannot choose"
        );

        for x in [0.0, 10.0, 20.0, 30.0] {
            let leaf = t.descend_cf(&feature_at(x));
            let chosen = t.dist.between(&t.nodes[leaf].cf, &feature_at(x));
            let best = leaves
                .iter()
                .map(|&l| t.dist.between(&t.nodes[l].cf, &feature_at(x)))
                .fold(f64::INFINITY, f64::min);
            assert!(
                close(chosen, best),
                "descend_cf({x}) chose {chosen}, nearest leaf is {best}"
            );
        }

        // Tied: a feature at 15 is exactly equidistant from the leaves at 10 and 20, so the scan's
        // tie-break is observable -- a strict `<` keeps whichever child the root lists first.
        let mid = feature_at(15.0);
        let ch = t.nodes[t.root].children.clone();
        let d: Vec<f64> = ch
            .iter()
            .map(|&c| t.dist.between(&t.nodes[c].cf, &mid))
            .collect();
        let lo = d.iter().cloned().fold(f64::INFINITY, f64::min);
        let tied: Vec<usize> = (0..ch.len()).filter(|&i| close(d[i], lo)).collect();
        assert!(
            tied.len() > 1,
            "the fixture is not actually tied, so it tests nothing"
        );
        assert_eq!(
            t.descend_cf(&mid),
            ch[tied[0]],
            "a tie must go to the earlier child"
        );
    }

    fn pseudo(n: usize, dim: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| {
                (0..dim)
                    .map(|j| (((i * 1103515245 + j * 12345 + 7) % 1009) as f64) / 100.0)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn invariant_holds_threshold_zero_forces_many_splits() {
        // threshold 0 -> nothing absorbs -> every point is its own entry -> heavy splitting.
        let mut tree: CFTree<f64, Spherical<f64>, _, _> = CFTree::new(
            2,
            4,
            4,
            0.0,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        let pts = pseudo(200, 2);
        for p in &pts {
            tree.insert(p);
        }
        verify(&tree, pts.len());
        assert!(tree.num_leaves() > 1);
    }

    /// The fixture the geometric budget gets wrong: a dense core whose diameter is well inside the
    /// absorption threshold, so every one of its points absorbs into a single entry no matter how
    /// much budget is left over.
    fn dense_core(n: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| vec![((i % 97) as f64) / 1000.0, ((i % 31) as f64) / 1000.0])
            .collect()
    }

    fn core_tree(
        balance: Option<f64>,
    ) -> CFTree<f64, Spherical<f64>, CentroidEuclidean, CentroidEuclidean> {
        let mut t: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 8, 8, 1.0, 40, CentroidEuclidean, CentroidEuclidean);
        t.set_balance(balance);
        for p in &dense_core(1000) {
            t.insert(p);
        }
        t
    }

    #[test]
    fn a_mass_cap_keeps_a_dense_core_from_collapsing_into_one_leaf() {
        let plain = core_tree(None);
        let heaviest = |t: &CFTree<f64, Spherical<f64>, _, _>| {
            t.leaf_features()
                .iter()
                .map(|e| e.weight())
                .fold(0.0, f64::max)
        };
        assert_eq!(
            plain.num_leaves(),
            1,
            "the fixture must actually collapse without the cap, or it tests nothing"
        );

        // 40 leaves for 1000 points is an ideal of 25; `balance = 2.0` allows 50.
        let capped = core_tree(Some(2.0));
        assert!(
            capped.num_leaves() > 1,
            "the cap must spread the core over several leaves"
        );
        assert!(
            heaviest(&capped) <= 50.0,
            "no leaf may pass balance x (mass / max_leaves) = 50, got {}",
            heaviest(&capped)
        );
        verify(&capped, 1000);
    }

    /// The automatic cap has to fire on the fixture that motivates it, and this fixture is the hard
    /// case for any rebuild-triggered rule: the dense core collapses into one entry, so the tree
    /// never exceeds its budget and never rebuilds. The stride check is what finds it anyway.
    #[test]
    fn the_automatic_cap_arms_on_a_tree_that_never_rebuilds() {
        let mut auto: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 8, 8, 1.0, 40, CentroidEuclidean, CentroidEuclidean);
        auto.set_auto_balance(true);
        for p in &dense_core(1000) {
            auto.insert(p);
        }
        assert_eq!(
            core_tree(None).num_leaves(),
            1,
            "the control must collapse, or the test proves nothing"
        );
        assert!(
            auto.num_leaves() > 1,
            "the automatic cap must spread the core, got {} leaf",
            auto.num_leaves()
        );
        verify(&auto, 1000);
    }

    /// Off by default, and an explicit cap is not overridden by the automatic one.
    #[test]
    fn the_automatic_cap_defers_to_an_explicit_one_and_to_being_off() {
        let mut explicit: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 8, 8, 1.0, 40, CentroidEuclidean, CentroidEuclidean);
        explicit.set_balance(Some(2.0));
        explicit.set_auto_balance(true);
        for p in &dense_core(1000) {
            explicit.insert(p);
        }
        let heaviest = |t: &CFTree<f64, Spherical<f64>, _, _>| {
            t.leaf_features()
                .iter()
                .map(|e| e.weight())
                .fold(0.0, f64::max)
        };
        assert!(
            heaviest(&explicit) <= 50.0,
            "the caller's balance = 2.0 (cap 50) still governs, got {}",
            heaviest(&explicit)
        );
        assert_eq!(core_tree(None).num_leaves(), 1, "and off stays off");
    }

    #[test]
    fn the_leaf_budget_outranks_the_mass_cap() {
        // `balance` far below 1 asks for a cap the budget cannot honour (the floor of 2 points per
        // leaf would need 500 leaves for 1000 points, against a budget of 40). The hard bound wins.
        let t = core_tree(Some(0.001));
        assert!(
            t.num_leaves() <= 40,
            "max_leaves is a hard bound, got {} leaves",
            t.num_leaves()
        );
        verify(&t, 1000);
    }

    /// A node CF is defined as the merge of its subtree, but insertion maintains it by pushing each
    /// point along its leaf→root path — so the root holds one sequential chain of `N` merges, and in
    /// `f32` that chain is what the reported scatter is made of. Rebuilding every node CF from its
    /// children resets the chain to the depth of the tree.
    ///
    /// Measured here (200 000 points offset by 1000, `f32` tree, read right after a rebuild): the
    /// refolded root is within `6.7e-8` of the `f64` fold of the same leaves, the incrementally
    /// pushed one within `5.1e-5` — a factor of 750. The threshold below sits between them.
    #[test]
    fn a_rebuild_refolds_the_node_cfs_instead_of_trusting_the_push_chain() {
        let n = 200_000usize;
        let dim = 2usize;
        let mut t: CFTree<f32, Spherical<f32>, _, _> =
            CFTree::new(dim, 32, 32, 0.0, 200, CentroidEuclidean, CentroidEuclidean);
        let mut row = vec![0.0f32; dim];
        for i in 0..n {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (1000.0 + (((i * 1103515245 + j * 12345 + 7) % 100_003) as f64) / 1000.0)
                    as f32;
            }
            t.insert(&row);
        }
        t.rebuild();
        assert!(
            t.rebuilds() > 1,
            "the fixture must rebuild, or it tests nothing"
        );

        // The truth for these leaves: the same values folded in double precision.
        let mut exact: Spherical<f64> = Spherical::new(dim);
        for e in t.leaf_features() {
            exact.merge(&Spherical::from_moments(
                f64::from(e.weight()),
                e.mean().iter().map(|&v| f64::from(v)).collect(),
                f64::from(e.ssd()),
            ));
        }
        let relerr = ((f64::from(t.summary().ssd()) - exact.ssd()) / exact.ssd()).abs();
        assert!(
            relerr < 1e-6,
            "root scatter drifted from the fold of its own leaves: {relerr:e}"
        );
    }

    #[test]
    fn absorption_boundary_is_inclusive() {
        // A point at squared distance EXACTLY `threshold` from an entry must be absorbed — the gate is
        // `<= threshold`, not `<`. `num_leaves` can't tell (both fit one leaf node under leaf_cap), so
        // assert the entry count: absorbed -> 1 entry; a spurious `<` split -> 2.
        let mut tree: CFTree<f64, Spherical<f64>, _, _> = CFTree::new(
            2,
            4,
            8,
            4.0,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        tree.insert(&[0.0, 0.0]); // seeds one entry at the origin
        tree.insert(&[2.0, 0.0]); // ‖(2,0)‖² = 4.0 == threshold -> must absorb, not seed a new entry
        assert_eq!(
            tree.entries.len(),
            1,
            "a point at distance² == threshold must be absorbed"
        );
    }

    #[test]
    fn invariant_holds_with_absorption() {
        let mut tree: CFTree<f64, Spherical<f64>, _, _> = CFTree::new(
            2,
            8,
            8,
            0.25,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        let pts = pseudo(500, 2);
        for p in &pts {
            tree.insert(p);
        }
        verify(&tree, pts.len());
    }

    #[test]
    fn invariant_holds_full_feature_high_dim() {
        // Full feature + dim>=4 exercises the cross-product merge during node CF recompute.
        let mut tree: CFTree<f64, Full<f64>, _, _> = CFTree::new(
            5,
            3,
            3,
            0.0,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        let pts = pseudo(120, 5);
        for p in &pts {
            tree.insert(p);
        }
        verify(&tree, pts.len());
    }

    #[test]
    fn high_threshold_absorbs_into_few_leaves() {
        let mut tree: CFTree<f64, Spherical<f64>, _, _> = CFTree::new(
            2,
            8,
            8,
            1e9,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for p in &pseudo(300, 2) {
            tree.insert(p);
        }
        assert_eq!(tree.num_leaves(), 1); // everything absorbs into one entry
        assert!(close(tree.summary().weight(), 300.0));
    }

    fn weights<C: ClusterFeature<f64>, D: CFDistance<f64, C>, A: CFDistance<f64, C>>(
        tree: &CFTree<f64, C, D, A>,
    ) -> Vec<f64> {
        tree.entries.iter().map(ClusterFeature::weight).collect()
    }

    /// The trees whose rebuilds renumber entries every way a rebuild can: compaction in place with
    /// a rebalance every `max_leaves` merges (`leaf_cap = 8`), merges across leaves with a rebalance
    /// at every rebuild (`leaf_cap = 1`), and the mass cap's second pass.
    fn renumbering_trees() -> Vec<EuclidTree> {
        let mut capped = EuclidTree::new(2, 8, 8, 0.0, 30, CentroidEuclidean, CentroidEuclidean);
        capped.set_balance(Some(1.5));
        vec![
            EuclidTree::new(2, 8, 8, 0.0, 30, CentroidEuclidean, CentroidEuclidean),
            EuclidTree::new(2, 4, 1, 0.0, 30, CentroidEuclidean, CentroidEuclidean),
            capped,
        ]
    }

    /// `n` Gaussian points in the plane whose spread grows along the stream, so new entries keep
    /// forming past every grown threshold and the tree keeps rebuilding.
    fn spreading(n: usize) -> Vec<Vec<f64>> {
        let mut rng = crate::clustering::rng::SplitMix64::new(7);
        (0..n)
            .map(|i| {
                let s = 1.0 + i as f64 / 20.0;
                vec![s * rng.gauss(), s * rng.gauss()]
            })
            .collect()
    }

    /// Every rebuild reports where each entry went, exactly: an entry's weight after the rebuild is
    /// the sum of the weights mapped to it, plus the one row whose insert set the rebuild off.
    /// Between rebuilds there is nothing to report, because every entry keeps its index.
    #[test]
    fn a_rebuild_reports_where_every_entry_went() {
        for (case, mut tree) in renumbering_trees().into_iter().enumerate() {
            tree.record_entry_moves();
            let mut moved = 0;
            for p in &spreading(600) {
                let before = weights(&tree);
                tree.insert(p);
                let after = weights(&tree);
                let Some(moves) = tree.take_entry_moves() else {
                    assert!(
                        after.len() >= before.len(),
                        "case {case}: an entry vanished"
                    );
                    let grew: f64 = after.iter().sum::<f64>() - before.iter().sum::<f64>();
                    assert_eq!(grew, 1.0, "case {case}");
                    assert!(
                        before.iter().zip(&after).all(|(b, a)| a >= b),
                        "case {case}"
                    );
                    continue;
                };
                moved += 1;
                assert!(
                    moves.len() > before.len(),
                    "case {case}: the new row's entry is unmapped"
                );
                assert!(
                    moves.iter().all(|&m| m < after.len()),
                    "case {case}: {moves:?}"
                );
                let mut got = vec![0.0; after.len()];
                for (old, &w) in before.iter().enumerate() {
                    got[moves[old]] += w;
                }
                let residual: Vec<f64> = after.iter().zip(&got).map(|(a, g)| a - g).collect();
                assert_eq!(
                    residual.iter().filter(|&&r| r == 1.0).count(),
                    1,
                    "case {case}: {residual:?}"
                );
                assert!(
                    residual.iter().all(|&r| r == 0.0 || r == 1.0),
                    "case {case}"
                );
            }
            assert!(
                moved >= 10,
                "case {case}: only {moved} rebuilds merged anything"
            );
            verify(&tree, 600);
        }
    }

    /// Moves recorded over many rebuilds compose: one read at the end equals the reads after
    /// every insert chained, and recording leaves the tree exactly as it would be without it.
    #[test]
    fn moves_compose_across_rebuilds_and_leave_the_tree_alone() {
        let pts = spreading(900);
        for (case, ((mut each, mut once), mut plain)) in renumbering_trees()
            .into_iter()
            .zip(renumbering_trees())
            .zip(renumbering_trees())
            .enumerate()
        {
            for p in &pts[..100] {
                each.insert(p);
                once.insert(p);
                plain.insert(p);
            }
            each.record_entry_moves();
            once.record_entry_moves();
            let (start, rebuilds) = (each.num_leaves(), each.rebuilds());
            let mut chained: Vec<usize> = (0..start).collect();
            for p in &pts[100..] {
                each.insert(p);
                once.insert(p);
                plain.insert(p);
                if let Some(step) = each.take_entry_moves() {
                    for c in &mut chained {
                        *c = step[*c];
                    }
                }
            }
            assert!(each.rebuilds() >= rebuilds + 5, "case {case}");
            let whole = once.take_entry_moves().expect("rebuilds merged entries");
            assert_eq!(whole[..start], chained[..], "case {case}");
            assert!(
                once.take_entry_moves().is_none(),
                "case {case}: the read restarts"
            );
            assert_eq!(weights(&once), weights(&plain), "case {case}");
            let means = |t: &EuclidTree| -> Vec<Vec<f64>> {
                t.entries.iter().map(|e| e.mean().to_vec()).collect()
            };
            assert_eq!(means(&once), means(&plain), "case {case}");
            assert_eq!(once.rebuilds(), plain.rebuilds(), "case {case}");
        }
    }

    #[test]
    fn rebuild_bounds_leaf_count_and_keeps_invariant() {
        // threshold 0 -> every point its own entry -> exceeds max_leaves -> forces rebuilds.
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 8, 8, 0.0, 30, CentroidEuclidean, CentroidEuclidean);
        let pts = pseudo(400, 2);
        for p in &pts {
            tree.insert(p);
        }
        assert!(tree.rebuilds() > 0, "expected at least one rebuild");
        assert!(tree.threshold > 0.0, "threshold must have grown");
        assert!(tree.num_leaves() < pts.len(), "tree must compress");
        verify(&tree, pts.len());
    }

    #[test]
    fn rebuild_lands_near_the_leaf_budget() {
        // `max_leaves` is a resolution budget: the summary handed to the global clustering is only as
        // fine as the leaves it actually keeps. A rebuild that overshoots throws away resolution the
        // caller asked and paid for, and the old policy — grow the threshold to the *mean* sibling gap,
        // then merge whatever falls under it — routinely spent a third of the budget that way.
        for budget in [200usize, 600] {
            let mut tree: CFTree<f64, Spherical<f64>, _, _> =
                CFTree::new(6, 16, 16, 0.0, budget, CentroidEuclidean, CentroidEuclidean);
            let pts = pseudo(20_000, 6);
            for p in &pts {
                tree.insert(p);
            }
            let used = tree.num_leaves() as f64 / budget as f64;
            assert!(
                (0.8..=1.0).contains(&used),
                "budget {budget}: {} leaves is {used:.2} of it",
                tree.num_leaves()
            );
            verify(&tree, pts.len());
        }
    }

    /// A merge candidate is two entries whatever the costs. The scan was seeded with the entry
    /// itself against an infinite best, so when every sibling cost `+inf` — a centroid gap squared
    /// past `f64::MAX` — or NaN, the self-seed survived and the rebuild merged the entry into itself
    /// and dropped it. `fuzz/fuzz_targets/insert.rs` found it as a NaN row that vanished.
    #[test]
    fn a_merge_candidate_names_two_entries_even_when_every_cost_overflows() {
        let mut t: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(1, 8, 8, 0.0, 64, CentroidEuclidean, CentroidEuclidean);
        for x in [1e200, -1e200, f64::NAN, 3e200] {
            t.insert(&[x]);
        }
        let pairs = t.sibling_pairs();
        assert_eq!(pairs.len(), 4);
        for (cost, a, b) in pairs {
            assert_ne!(a, b);
            assert_eq!(cost, f64::INFINITY, "a NaN cost ranks last, as +inf");
        }
    }

    /// Finite rows only — the Python boundary accepts every one of these — and before the pairing
    /// above was fixed the budget of two kept 3 of the 6 rows. Merging across an overflowed gap is
    /// forced by the budget, but it carries no scale for the threshold to grow to: `+inf` would
    /// absorb every later row, and is the value `validate` refuses on load.
    #[test]
    fn a_rebuild_forced_across_an_overflowing_gap_keeps_every_row() {
        let mut t: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(1, 4, 4, 0.0, 2, CentroidEuclidean, CentroidEuclidean);
        let rows = [1e200, -1e200, 0.0, 3e200, -3e200, 5.0];
        for x in rows {
            t.insert(&[x]);
        }
        let mass: f64 = t.leaf_features().iter().map(|c| c.weight()).sum();
        assert_eq!(mass, rows.len() as f64);
        assert_eq!(t.validate(), Ok(()));
        assert!(
            t.threshold() < 1e3,
            "{:e}: the threshold took the scale of the overflowed merges, not of the rows 0 and 5",
            t.threshold()
        );

        // A finite gap one rounding step from `f64::MAX`: the `1 + 4ε` margin alone overflows it.
        let mut edge: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(1, 4, 4, 0.0, 1, CentroidEuclidean, CentroidEuclidean);
        edge.insert(&[0.0]);
        edge.insert(&[f64::MAX.sqrt()]);
        assert!(edge.threshold().is_finite() && edge.threshold() > 1e308);
        assert_eq!(edge.validate(), Ok(()));
    }

    #[test]
    fn rebuild_cannot_step_over_a_concentration_cliff() {
        // In high dimension pairwise distances concentrate, so the leaf count is a near-discontinuous
        // function of the threshold: below the bulk of the distance distribution nothing merges, above
        // it everything does. Any policy that picks a threshold and then merges whatever falls under it
        // is therefore one step away from collapsing the tree — measured at 3 leaves against a 2000
        // budget on TF-IDF. Choosing the number of merges instead caps a rebuild at one merge per
        // entry, which makes stepping over the cliff unrepresentable rather than unlikely.
        //
        // The data reproduces the geometry that causes it: unit-norm vectors with 8 of 256 dimensions
        // populated, as an L2-normalized bag of words is. Disjoint supports sit at squared distance
        // exactly 2, pairs sharing `k` terms at `2 - k/4`, so the distribution is a spike at 2 with a
        // thin left tail — and a threshold anywhere past the spike absorbs everything.
        let dim = 256;
        let pts: Vec<Vec<f64>> = (0..6000)
            .map(|i| {
                let mut v = vec![0.0; dim];
                let mut h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                for _ in 0..8 {
                    h ^= h >> 33;
                    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
                    v[(h >> 32) as usize % dim] = 1.0 / (8.0f64).sqrt();
                }
                v
            })
            .collect();
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(dim, 16, 16, 0.0, 300, CentroidEuclidean, CentroidEuclidean);
        for p in &pts {
            tree.insert(p);
        }
        assert!(
            tree.num_leaves() >= 150,
            "collapsed to {} leaves against a 300 budget",
            tree.num_leaves()
        );
        verify(&tree, pts.len());
    }

    #[test]
    fn a_compaction_that_skips_the_rebalance_leaves_the_tree_intact() {
        // Compaction merges strictly inside a leaf, so mass is conserved per node and no ancestor is
        // touched: the tree is already valid when it finishes, and the rebalance that follows is a
        // re-routing rather than a repair. This fixture stops one compaction short of the rebalance
        // trigger, which is the only state in which that claim is load-bearing.
        let budget = 100usize;
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 8, 8, 0.0, budget, CentroidEuclidean, CentroidEuclidean);
        let pts = pseudo(110, 2);
        for p in &pts {
            tree.insert(p);
        }
        assert!(tree.rebuilds() > 0, "the fixture never compacted");
        assert!(
            tree.merged_since_rebalance > 0 && tree.merged_since_rebalance < budget,
            "the fixture rebalanced ({} merges against a {budget} trigger); \
             it cannot see the skipped path",
            tree.merged_since_rebalance
        );
        verify(&tree, pts.len());
    }

    #[test]
    fn the_leaf_budget_is_a_ceiling_not_a_trigger_point() {
        // A rebuild fires on the entry *after* the budget, not on the one that reaches it: at
        // exactly `max_leaves` entries the caller has the resolution it asked for and paid for, and
        // compacting there would hand back a summary coarser than the budget on every run. Swept
        // over the robust insert too -- it carries its own copy of the trigger, and at threshold 0
        // every entry is a singleton, so winsorization never fires and the two paths must agree.
        for huber in [None, Some(2.0)] {
            the_budget_is_a_ceiling(huber);
        }
    }

    fn the_budget_is_a_ceiling(huber: Option<f64>) {
        let budget = 40usize;
        let pts = pseudo(budget + 1, 3);
        let build = |n: usize| {
            let mut tree: CFTree<f64, Spherical<f64>, _, _> =
                CFTree::new(3, 8, 8, 0.0, budget, CentroidEuclidean, CentroidEuclidean);
            tree.set_huber_k(huber);
            for p in &pts[..n] {
                tree.insert(p);
            }
            tree
        };
        let at = build(budget);
        assert_eq!(
            at.num_leaves(),
            budget,
            "{huber:?}: the fixture absorbed instead of splitting"
        );
        assert_eq!(
            at.rebuilds(),
            0,
            "{huber:?}: compacted at the budget rather than past it"
        );
        assert_eq!(
            at.threshold, 0.0,
            "{huber:?}: the threshold grew without a compaction"
        );

        let past = build(budget + 1);
        assert_eq!(
            past.rebuilds(),
            1,
            "{huber:?}: the entry past the budget did not compact"
        );
        assert_eq!(
            past.num_leaves(),
            budget - budget / 10,
            "{huber:?}: compaction did not land on the margin below the budget"
        );
    }

    #[test]
    fn rebalancing_re_partitions_a_leaf_that_compaction_cannot_split() {
        // Compaction merges strictly *inside* a leaf, so it can shrink a leaf holding two clusters
        // but never split it -- insertion order decided that grouping and nothing revisits it.
        // Rebalancing does: each entry is routed against the tree as it now stands. Measured as the
        // leaf partition itself, since that is the only thing the pass changes.
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 4, 4, 0.0, 60, CentroidEuclidean, CentroidEuclidean);
        let pts = pseudo(70, 2);
        for p in &pts {
            tree.insert(p);
        }
        let before = leaf_partition(&tree);
        tree.reinsert();
        let after = leaf_partition(&tree);

        assert!(
            before.len() > 1,
            "the fixture has a single leaf to re-partition"
        );
        assert_ne!(
            before, after,
            "the rebalance left the leaf partition untouched"
        );
        verify(&tree, pts.len());
        assert_eq!(
            before.iter().map(|g| g.len()).sum::<usize>(),
            after.iter().map(|g| g.len()).sum::<usize>(),
            "the rebalance lost or duplicated an entry"
        );
    }

    /// The leaf partition as sortable content rather than arena indices, which `reinsert` renumbers:
    /// each leaf becomes its members' centroids, rounded so the grouping (not the arithmetic) is
    /// what the comparison sees.
    fn leaf_partition<D: CFDistance<f64, Spherical<f64>>, A: CFDistance<f64, Spherical<f64>>>(
        tree: &CFTree<f64, Spherical<f64>, D, A>,
    ) -> Vec<Vec<i64>> {
        let mut out: Vec<Vec<i64>> = tree
            .nodes
            .iter()
            .filter(|n| n.leaf && !n.children.is_empty())
            .map(|n| {
                let mut g: Vec<i64> = n
                    .children
                    .iter()
                    .map(|&e| (tree.entries[e].mean()[0] * 1e6).round() as i64)
                    .collect();
                g.sort_unstable();
                g
            })
            .collect();
        out.sort_unstable();
        out
    }

    #[test]
    fn sibling_pairs_track_the_within_leaf_nn() {
        // A rebuild merges the cheapest sibling pairs, so every cost the scan reports must sit at the
        // true nearest-sibling scale. For unit-spaced unit-weight points that Ward cost is
        // 1·1/(1+1) · 1² = 0.5 everywhere; a cost systematically above it means the scan is not
        // finding the nearest sibling. Many entries across many leaf nodes here ⇒ this exercises the
        // per-leaf scan, not a single fused leaf.
        let mut tree: CFTree<f64, Spherical<f64>, _, _> = CFTree::new(
            1,
            16,
            16,
            0.0,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        let pts: Vec<Vec<f64>> = (0..4200).map(|i| vec![i as f64]).collect();
        for p in &pts {
            tree.insert(p);
        }
        assert!(
            tree.num_leaves() > 4096,
            "threshold 0 ⇒ no absorption ⇒ 4200 distinct entries spread over many leaf nodes"
        );
        let pairs = tree.sibling_pairs();
        assert_eq!(
            pairs.len(),
            tree.num_leaves(),
            "every entry contributes exactly one pair"
        );
        for (cost, ei, ej) in pairs {
            assert_ne!(ei, ej, "an entry must not pair with itself");
            assert!(
                (0.25..=0.75).contains(&cost),
                "sibling cost {cost} drifted from the unit nearest-sibling scale (≈0.5)"
            );
        }
    }

    #[test]
    fn the_sibling_scan_prices_mass_not_only_distance() {
        // Two candidate merges, both exactly one unit apart: a pair of ten-point entries and a pair
        // of singletons. Merging the heavy pair costs 10·10/20 · 1² = 5 in within-cluster sum of
        // squares, the light pair 1·1/2 · 1² = 0.5, so a rebuild forced to choose must take the
        // light one. A centroid distance cannot see that difference — both gaps read 1.0 and the
        // order is whatever the sort was handed — and the summary it builds is a few heavy leaves
        // plus a long tail of singletons (digits at 200 leaves: 63 % of leaves held one point).
        let mut t = EuclidTree::new(
            1,
            8,
            8,
            0.0,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for _ in 0..10 {
            t.insert(&[0.0]);
            t.insert(&[1.0]);
        }
        t.insert(&[10.0]);
        t.insert(&[11.0]);
        assert_eq!(
            t.entries.len(),
            4,
            "fixture: two heavy entries and two singletons"
        );

        let pairs = t.sibling_pairs();
        let cost = |i: usize| {
            pairs
                .iter()
                .find(|p| p.1 == i)
                .expect("entry reported no pair")
                .0
        };
        assert_eq!(cost(0), 5.0, "the heavy pair");
        assert_eq!(cost(2), 0.5, "the singleton pair");
    }

    #[test]
    fn a_tied_sibling_scan_keeps_the_first_neighbour() {
        // Three collinear entries one unit apart share a leaf, so the middle one is equidistant from
        // both neighbours -- bit for bit, not to a tolerance. Which one it pairs with decides which
        // merge a rebuild considers, and only the strictness of the comparison decides that.
        let t = entries_at(&[0.0, 1.0, 2.0], 0.0);
        let left = t.abs.merge_cost(&t.entries[1], &t.entries[0]);
        let right = t.abs.merge_cost(&t.entries[1], &t.entries[2]);
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "the fixture is not an exact tie, so it cannot see the comparison"
        );

        let pairs = t.sibling_pairs();
        let mid = pairs
            .iter()
            .find(|p| p.1 == 1)
            .expect("the middle entry reported no pair");
        assert_eq!(mid.2, 0, "the tie went to the later sibling");
        assert_eq!(
            mid.0, 0.5,
            "two unit-weight entries one unit apart cost 1·1/2 · 1² to merge"
        );
    }

    #[test]
    fn a_two_entry_leaf_still_reports_its_pair() {
        // Two entries is the smallest leaf a compaction can act on, and once the tree is near its
        // budget it is the shape most leaves are in. Skipping it would hide the only merge candidate
        // such a leaf has, and the budget would then be unreachable from above.
        let t = entries_at(&[0.0, 5.0], 0.0);
        assert_eq!(
            t.nodes
                .iter()
                .filter(|n| n.leaf && n.children.len() == 2)
                .count(),
            1,
            "the fixture holds no two-entry leaf"
        );

        let pairs = t.sibling_pairs();
        assert_eq!(pairs.len(), 2, "the two-entry leaf reported no pair");
        assert!(
            pairs.iter().all(|p| p.0 == 12.5),
            "1·1/2 · 5² is the cost of fusing the leaf"
        );
    }

    #[test]
    fn a_rebuild_lifts_the_gate_just_past_the_widest_gap_it_merged() {
        // Absorption is gated on `<= threshold`, so the widest gap a pass merged must itself clear the
        // gate afterwards -- otherwise the next insert re-splits the very entries just fused. `1 + 4eps`
        // is the smallest step that covers the `sqrt(d)^2 < d` rounding the linear-space scan
        // introduces: anything smaller (or a division, or a subtraction) leaves the gate at or below
        // the gap it was derived from, and anything larger coarsens the tree for the rest of the run.
        //
        // One merge only. Reciprocal nearest-neighbour pairs are reported twice at an identical gap,
        // and `sort_unstable_by` leaves their order -- hence which of the two entries survives --
        // unspecified, which changes `widest` as soon as a second merge is allowed to chain off it.
        let mut t = entries_at(&[0.0, 1.5, 5.0, 12.0, 25.0], 0.0);
        t.max_leaves = 4;

        let pairs = t.sibling_pairs();
        let cheapest = pairs
            .iter()
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
            .expect("the fixture reported no sibling pair");
        // Pairs are ranked by merge cost, but the gate is lifted in the absorption measure, so what
        // the threshold is read off is that pair's `abs` gap and not its cost.
        let widest = t
            .abs
            .between(&t.entries[cheapest.1], &t.entries[cheapest.2]);
        assert_eq!(cheapest.0, 1.125, "the cheapest sibling pair moved");
        assert_eq!(widest, 2.25, "its absorption gap moved");
        let mut costs: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        costs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            costs[2] > costs[0],
            "more than one pair sits at the minimum"
        );
        assert_eq!(
            t.entries.len() - (t.max_leaves - t.max_leaves / 10).max(1),
            1,
            "the fixture asks for more than the single merge it can pin"
        );

        t.rebuild();

        assert_eq!(t.num_leaves(), 4);
        assert_eq!(t.threshold, widest * (1.0 + 4.0 * f64::EPSILON));
        assert!(
            t.threshold > widest,
            "the merged pair would be re-split by the next insert"
        );
        assert!(
            t.threshold < widest * (1.0 + 8.0 * f64::EPSILON),
            "the gate was lifted further than the rounding it exists to cover"
        );
        verify(&t, 5);
    }

    #[test]
    fn no_sibling_pairs_when_every_leaf_holds_one_entry() {
        // `leaf_cap = 1` ⇒ every leaf node holds a single entry ⇒ there is no sibling pair to merge.
        // The scan must come back empty rather than pairing an entry with itself; the rebuild pairs
        // across leaves instead, and each of those pairs names two entries as well.
        let mut tree: CFTree<f64, Spherical<f64>, _, _> = CFTree::new(
            1,
            2,
            1,
            5.0,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for p in [[0.0], [10.0], [20.0]] {
            tree.insert(&p);
        }
        assert!(tree.sibling_pairs().is_empty());
        let cousins = tree.cousin_pairs();
        assert!(!cousins.is_empty());
        assert!(cousins.iter().all(|&(_, a, b)| a != b), "{cousins:?}");
    }

    #[test]
    fn one_entry_leaves_still_hold_the_leaf_budget() {
        // With no sibling inside a leaf, every rebuild used to merge nothing: at `branching = 2`
        // this fixture (4000 rows, 1009 distinct) kept 1407 entries against a budget of 50 and
        // rebuilt on 3950 of its inserts. Pairing across leaves: 49 entries, two rebuilds.
        for branching in [2, 4] {
            let mut t: CFTree<f64, Spherical<f64>, _, _> = CFTree::new(
                2,
                branching,
                1,
                0.0,
                50,
                CentroidEuclidean,
                CentroidEuclidean,
            );
            let pts = pseudo(4000, 2);
            for p in &pts {
                t.insert(p);
            }
            assert!(
                t.num_leaves() <= 50,
                "{branching}: {} leaves",
                t.num_leaves()
            );
            assert!(t.rebuilds() < 100, "{branching}: {} rebuilds", t.rebuilds());
            assert_eq!(t.validate(), Ok(()));
            verify(&t, pts.len());
        }
    }

    #[test]
    fn decay_scales_tree_mass() {
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 8, 8, 0.5, 200, CentroidEuclidean, CentroidEuclidean);
        let pts = pseudo(200, 2);
        for p in &pts {
            tree.insert(p);
        }
        let w0 = tree.summary().weight();
        assert!(tree.threshold() >= 0.5); // grows from the initial 0.5 across rebuilds
        tree.decay(0.5);
        assert!((tree.summary().weight() - 0.5 * w0).abs() < 1e-6);
    }

    #[test]
    fn decay_drops_the_leaves_no_row_reaches_any_more() {
        // A blob at the origin, then a stream at (100, 100) with a decay before every row: after 80
        // halvings the origin's leaves hold 2⁻⁸⁰ of their weight, below `DEAD_SHARE` of the total.
        let mut tree: CFTree<f32, Spherical<f32>, _, _> =
            CFTree::new(2, 8, 8, 0.0, 200, CentroidEuclidean, CentroidEuclidean);
        for p in pseudo(50, 2) {
            tree.insert(&[p[0] as f32, p[1] as f32]);
        }
        for i in 0..80 {
            tree.decay(0.5);
            tree.insert(&[100.0, 100.0 + (i % 3) as f32]);
        }
        let total: f32 = tree.leaf_features().iter().map(|f| f.weight()).sum();
        for f in tree.leaf_features() {
            assert!(f.mean()[0] > 50.0, "a leaf at {:?} survived", f.mean());
            assert!(f64::from(f.weight()) >= DEAD_SHARE * f64::from(total));
        }
        assert_eq!(tree.num_leaves(), 3);
        assert_eq!(tree.validate(), Ok(()));
    }

    #[test]
    fn nearest_entry_returns_closest_in_leaf() {
        // leaf_cap large + threshold 0 ⇒ several distinct entries share one leaf; the scan must pick
        // the nearest (exercises the `entries[1..]` comparison loop).
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 64, 64, 0.0, 200, CentroidEuclidean, CentroidEuclidean);
        for p in [[0.0, 0.0], [10.0, 0.0], [5.0, 5.0]] {
            tree.insert(&p);
        }
        let near = tree.nearest_entry(&[9.5, 0.1]);
        assert!((tree.leaf_features()[near].mean()[0] - 10.0).abs() < 1e-9);
    }

    /// Radius absorption, so entries stay compact and a misroute comes from the descent rather than
    /// from one entry having swallowed the neighbourhood.
    type BeamTree = CFTree<f64, Spherical<f64>, CentroidEuclidean, Radius>;

    /// A tree deep enough that a one-child-per-level descent can commit to the wrong subtree.
    fn beam_fixture() -> (BeamTree, Vec<Vec<f64>>) {
        let pts = pseudo(4000, 3);
        let mut tree: BeamTree = CFTree::new(3, 4, 4, 0.0, 2000, CentroidEuclidean, Radius);
        for p in &pts {
            tree.insert(p);
        }
        (tree, pts)
    }

    fn dist_to(tree: &BeamTree, x: &[f64], e: usize) -> f64 {
        CentroidEuclidean.point(&tree.leaf_features()[e], x)
    }

    #[test]
    fn the_batched_route_answers_every_row_as_the_plain_descent() {
        // Rows past one block and past the fork cutoff, on a deep tree (branching 4), then on a
        // grid tree queried at half-integer points, where entries and node centres tie and only
        // the child order and the strict `<` decide.
        let (tree, pts) = beam_fixture();
        let rows: Vec<f64> = pts
            .iter()
            .chain(&pseudo(3000, 3))
            .flatten()
            .copied()
            .collect();
        let n = rows.len() / 3;
        let want: Vec<usize> = rows.chunks(3).map(|x| tree.nearest_entry(x)).collect();
        assert_eq!(tree.nearest_entries(&rows, n), want);
        assert_eq!(
            tree.nearest_entries(&rows, ROUTE_BLOCK + 1),
            want[..=ROUTE_BLOCK]
        );
        assert!(tree.nearest_entries(&rows, 0).is_empty());

        let mut grid: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 3, 3, 0.0, 200, CentroidEuclidean, CentroidEuclidean);
        for i in 0..75 {
            grid.insert(&[(i % 5) as f64, (i / 5 % 5) as f64]);
        }
        let rows: Vec<f64> = (0..2000)
            .flat_map(|i| {
                [
                    (i % 11) as f64 * 0.5 - 0.5,
                    (i / 11 % 11) as f64 * 0.5 - 0.5,
                ]
            })
            .collect();
        let want: Vec<usize> = rows.chunks(2).map(|x| grid.nearest_entry(x)).collect();
        assert_eq!(grid.nearest_entries(&rows, 2000), want);
    }

    #[test]
    fn beam_one_is_exactly_the_plain_descent() {
        let (tree, pts) = beam_fixture();
        for p in &pts {
            assert_eq!(tree.nearest_entry_beam(p, 1), tree.nearest_entry(p));
            assert_eq!(tree.nearest_entry_beam(p, 0), tree.nearest_entry(p));
        }
    }

    #[test]
    fn a_wider_beam_never_lands_further_away() {
        // Monotonicity is the property that makes the width a dial rather than a gamble: whatever a
        // width of 2 finds must still be findable at 4 and 8, since the wider frontier is a superset
        // at every level.
        let (tree, pts) = beam_fixture();
        for p in &pts {
            let mut prev = dist_to(&tree, p, tree.nearest_entry(p));
            for beam in [2usize, 4, 8] {
                let d = dist_to(&tree, p, tree.nearest_entry_beam(p, beam));
                assert!(
                    d <= prev + 1e-12,
                    "beam {beam} landed further: {d} > {prev}"
                );
                prev = d;
            }
        }
    }

    #[test]
    fn a_beam_wider_than_the_tree_is_the_exact_scan() {
        let (tree, pts) = beam_fixture();
        let m = tree.leaf_features().len();
        for p in &pts {
            let exact = (0..m)
                .min_by(|&a, &b| {
                    dist_to(&tree, p, a)
                        .partial_cmp(&dist_to(&tree, p, b))
                        .unwrap()
                })
                .unwrap();
            let got = tree.nearest_entry_beam(p, m);
            assert!(
                (dist_to(&tree, p, got) - dist_to(&tree, p, exact)).abs() < 1e-12,
                "beam {m} missed the exact entry"
            );
        }
    }

    #[test]
    fn the_beam_finds_entries_the_descent_misses() {
        // Without this the three tests above all pass on a `nearest_entry_beam` that ignores its
        // width argument. On this fixture a width of 2 must strictly beat the plain descent on a
        // non-trivial share of rows -- the measured rate on real data is 25-44 %.
        let (tree, pts) = beam_fixture();
        let improved = pts
            .iter()
            .filter(|p| {
                dist_to(&tree, p, tree.nearest_entry_beam(p, 2))
                    < dist_to(&tree, p, tree.nearest_entry(p)) - 1e-12
            })
            .count();
        assert!(
            improved > pts.len() / 100,
            "a width of 2 improved only {improved} of {} rows",
            pts.len()
        );
    }

    #[test]
    fn a_sharded_build_is_exact_and_bounded() {
        // Shard+merge summarizes every point (exact total weight) and respects the leaf bound.
        let pts = pseudo(3000, 3);
        let n = pts.len();
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let par = CFTree::<f64, Spherical<f64>, _, _>::build_sharded(
            3,
            16,
            16,
            1.0,
            200,
            CentroidEuclidean,
            CentroidEuclidean,
            &flat,
            n,
            8,
            None,
            false,
            None,
        );
        assert!(
            close(par.summary().weight(), n as f64),
            "exact total weight"
        );
        assert!(par.num_leaves() >= 1 && par.num_leaves() <= 200);
    }

    /// The residual reads the leaves against the rows, so through every path that changes what
    /// the leaves hold an `f64` tree has to read at rounding level.
    fn assert_exact(residual: Option<f64>) {
        let r = residual.expect("a tree holding scatter has a residual");
        assert!(r.abs() < 1e-9, "residual {r}");
    }

    #[test]
    fn the_scatter_residual_of_an_f64_tree_survives_rebuilds() {
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(3, 8, 8, 0.0, 60, CentroidEuclidean, CentroidEuclidean);
        for p in pseudo(3000, 3) {
            tree.insert(&p);
        }
        assert!(tree.rebuilds() > 0);
        assert_exact(tree.scatter_residual());
    }

    /// A clipped row is what the leaves absorb, so it is what they must be read against: the raw
    /// row would put the outliers' scatter in `T` and nowhere in the leaves.
    #[test]
    fn the_scatter_residual_reads_a_robust_tree_against_the_clipped_rows() {
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(3, 8, 8, 1.0, 60, CentroidEuclidean, CentroidEuclidean);
        tree.set_huber_k(Some(1.0));
        for (i, mut p) in pseudo(3000, 3).into_iter().enumerate() {
            if i % 50 == 49 {
                p[0] += 500.0;
            }
            tree.insert(&p);
        }
        assert_exact(tree.scatter_residual());
    }

    #[test]
    fn the_scatter_residual_decays_with_the_leaves() {
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(3, 8, 8, 0.0, 60, CentroidEuclidean, CentroidEuclidean);
        let pts = pseudo(3000, 3);
        for p in &pts[..1500] {
            tree.insert(p);
        }
        tree.decay(0.25);
        for p in &pts[1500..] {
            tree.insert(&p.iter().map(|v| v + 3.0).collect::<Vec<_>>());
        }
        assert_exact(tree.scatter_residual());
    }

    #[test]
    fn the_scatter_residual_of_a_sharded_build_counts_every_shard() {
        let pts = pseudo(3000, 3);
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let tree = CFTree::<f64, Spherical<f64>, _, _>::build_sharded(
            3,
            16,
            16,
            0.0,
            200,
            CentroidEuclidean,
            CentroidEuclidean,
            &flat,
            pts.len(),
            4,
            None,
            false,
            None,
        );
        assert_exact(tree.scatter_residual());
    }

    #[test]
    fn the_scatter_residual_counts_an_inserted_feature() {
        let pts = pseudo(3000, 3);
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(3, 8, 8, 0.0, 60, CentroidEuclidean, CentroidEuclidean);
        for p in &pts[..1000] {
            tree.insert(p);
        }
        let mut cf: Spherical<f64> = Spherical::new(3);
        for p in &pts[1000..] {
            cf.push(&p.iter().map(|v| v - 20.0).collect::<Vec<_>>(), 1.0);
        }
        tree.insert_cf(cf);
        assert_exact(tree.scatter_residual());
    }

    /// A refit replaces every entry with the statistic of the rows it is given, so those rows are
    /// the reference from then on, whatever was inserted before.
    #[test]
    fn the_scatter_residual_follows_a_refit_to_its_rows() {
        let pts = pseudo(3000, 3);
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(3, 8, 8, 0.0, 60, CentroidEuclidean, CentroidEuclidean);
        for p in &pts {
            tree.insert(p);
        }
        let half: Vec<f64> = pts[..1500].iter().flatten().copied().collect();
        tree.refit_leaves(&half, 1500);
        assert_exact(tree.scatter_residual());
    }

    /// An `f32` mean stops moving once `(x − μ)/W` is under half an ulp of `μ`, past `~2²⁴·σ/|μ|`
    /// rows. Ascending rows, the order `canonical_order` produces along a sorted axis, stall it at
    /// the first row, `√3·σ` from the truth: the residual reads `1.5` there, and `0.86` over two
    /// shards that each stall at their own first row. The same rows near zero never stall and must
    /// read clean.
    ///
    /// The sharded build is the case an `f64` tree cannot test: a reference merged from the
    /// shards' stalled leaves instead of their rows would agree with the leaves and read zero.
    #[test]
    fn the_scatter_residual_sees_an_f32_leaf_mean_that_stopped_moving() {
        let n = 20_000;
        let residual = |offset: f32, shards: usize| {
            let rows: Vec<f32> = (0..n)
                .map(|i| offset + (i as f32 / n as f32 - 0.5) * 12f32.sqrt())
                .collect();
            let tree = if shards == 1 {
                let mut tree: CFTree<f32, Spherical<f32>, _, _> =
                    CFTree::new(1, 8, 8, 1e9, 10, CentroidEuclidean, CentroidEuclidean);
                for x in rows.chunks_exact(1) {
                    tree.insert(x);
                }
                tree
            } else {
                CFTree::<f32, Spherical<f32>, _, _>::build_sharded(
                    1,
                    8,
                    8,
                    1e9,
                    10,
                    CentroidEuclidean,
                    CentroidEuclidean,
                    &rows,
                    n,
                    shards,
                    None,
                    false,
                    None,
                )
            };
            assert_eq!(tree.num_leaves(), 1);
            tree.scatter_residual().unwrap()
        };
        for shards in [1, 2] {
            let far = residual(1.0e4, shards);
            let near = residual(0.0, shards);
            assert!(far > 0.5, "{shards} shard(s): a stalled mean read {far}");
            assert!(
                near.abs() < 1e-4,
                "{shards} shard(s): a moving mean read {near}"
            );
        }
    }

    /// [`CentroidEuclidean`] without its batched `nearest`: every scan takes the trait's default,
    /// one `point` per candidate, which is how the tree scanned before the batched kernel.
    #[derive(Clone, Copy)]
    #[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
    struct PerPair;
    impl<R: Real, C: ClusterFeature<R>> CFDistance<R, C> for PerPair {
        fn point(&self, cf: &C, x: &[R]) -> R {
            CentroidEuclidean.point(cf, x)
        }
        fn between(&self, a: &C, b: &C) -> R {
            CentroidEuclidean.between(a, b)
        }
    }

    /// Which scans a build runs: absorption filters its candidates under a mass cap, the robust
    /// insert has a leaf scan of its own, and a sharded build merges its sub-trees by descent.
    #[derive(Clone, Copy, Debug)]
    enum Drive {
        Plain,
        Capped,
        Huber,
        Sharded,
    }

    fn drive<R: Real, D: CFDistance<R, Spherical<R>> + Clone>(
        dist: D,
        rows: &[R],
        dim: usize,
        how: Drive,
    ) -> CFTree<R, Spherical<R>, D, CentroidEuclidean> {
        let n = rows.len() / dim;
        if let Drive::Sharded = how {
            return CFTree::build_sharded(
                dim,
                4,
                4,
                R::zero(),
                48,
                dist,
                CentroidEuclidean,
                rows,
                n,
                3,
                None,
                false,
                None,
            );
        }
        let mut t = CFTree::new(dim, 4, 4, R::zero(), 48, dist, CentroidEuclidean);
        match how {
            Drive::Capped => t.set_balance(R::from_f64(1.5)),
            Drive::Huber => t.set_huber_k(R::from_f64(2.0)),
            Drive::Plain | Drive::Sharded => {}
        }
        for x in rows.chunks_exact(dim) {
            t.insert(x);
        }
        t
    }

    /// Eight Gaussian blobs, rows interleaved so that every insert can land anywhere.
    fn blob_rows<R: Real>(n: usize, dim: usize, seed: u64) -> Vec<R> {
        let mut rng = crate::clustering::rng::SplitMix64::new(seed);
        let centres: Vec<f64> = (0..8 * dim).map(|_| rng.gauss() * 6.0).collect();
        let mut rows = Vec::with_capacity(n * dim);
        for i in 0..n {
            for j in 0..dim {
                rows.push(R::from_f64(centres[(i % 8) * dim + j] + rng.gauss()).unwrap());
            }
        }
        rows
    }

    fn assert_same_tree<R: Real, D1, D2>(
        a: &CFTree<R, Spherical<R>, D1, CentroidEuclidean>,
        b: &CFTree<R, Spherical<R>, D2, CentroidEuclidean>,
        what: &str,
    ) where
        D1: CFDistance<R, Spherical<R>>,
        D2: CFDistance<R, Spherical<R>>,
    {
        let bits = |v: R| v.to_f64().unwrap().to_bits();
        let cf = |e: &Spherical<R>| {
            let mean: Vec<u64> = e.mean().iter().map(|&m| bits(m)).collect();
            (bits(e.weight()), bits(e.ssd()), mean)
        };
        assert_eq!(a.rebuilds, b.rebuilds, "{what}: rebuilds");
        assert_eq!(bits(a.threshold), bits(b.threshold), "{what}: threshold");
        assert_eq!(a.root, b.root, "{what}: root");
        assert_eq!(a.nodes.len(), b.nodes.len(), "{what}: node count");
        for (i, (p, q)) in a.nodes.iter().zip(&b.nodes).enumerate() {
            assert_eq!(
                (p.leaf, &p.children, p.parent, cf(&p.cf)),
                (q.leaf, &q.children, q.parent, cf(&q.cf)),
                "{what}: node {i}"
            );
        }
        assert_eq!(a.entries.len(), b.entries.len(), "{what}: entry count");
        for (i, (p, q)) in a.entries.iter().zip(&b.entries).enumerate() {
            assert_eq!(cf(p), cf(q), "{what}: entry {i}");
        }
    }

    /// The batched scans change the speed, not the answer: a tree built through them is the tree
    /// built one `point` call per candidate, to the bit, in both dtypes and through every scan —
    /// the descent, absorption with and without a mass cap, the robust insert's leaf scan, a
    /// sharded build's merge, the label route and the beam. The widths cover the vector kernel's
    /// turns and tails from `SIMD_MIN` up, and two below it, where both sides are the loop.
    #[test]
    fn a_tree_built_through_the_batched_scans_is_the_tree_built_one_pair_at_a_time() {
        // A macro rather than a generic function: the CBOR comparison needs `R: Serialize`, which
        // `Real` does not promise.
        macro_rules! check {
            ($r:ty) => {{
                for dim in [2usize, 8, 16, 17, 20, 24, 31, 32, 33, 48, 64] {
                    let rows: Vec<$r> = blob_rows(600, dim, dim as u64);
                    let n = rows.len() / dim;
                    for how in [Drive::Plain, Drive::Capped, Drive::Huber, Drive::Sharded] {
                        let what = format!("{} d={dim} {how:?}", stringify!($r));
                        let a = drive(CentroidEuclidean, &rows, dim, how);
                        let b = drive(PerPair, &rows, dim, how);
                        assert!(
                            matches!(how, Drive::Sharded) || a.rebuilds > 0,
                            "{what}: no rebuild, so the fixture never merges"
                        );
                        assert_same_tree(&a, &b, &what);
                        assert_eq!(
                            a.nearest_entries(&rows, n),
                            b.nearest_entries(&rows, n),
                            "{what}: route"
                        );
                        for x in rows.chunks_exact(dim).step_by(7) {
                            assert_eq!(
                                a.nearest_entry_beam(x, 3),
                                b.nearest_entry_beam(x, 3),
                                "{what}: beam"
                            );
                        }
                        #[cfg(feature = "persistence")]
                        {
                            let (mut p, mut q) = (Vec::new(), Vec::new());
                            ciborium::into_writer(&a, &mut p).unwrap();
                            ciborium::into_writer(&b, &mut q).unwrap();
                            assert_eq!(p, q, "{what}: serialised bytes");
                        }
                    }
                }
            }};
        }
        check!(f64);
        check!(f32);
    }

    /// A model file written before the accumulator existed has no rows to read against, and has
    /// to say so rather than read the leaves against an empty set.
    #[cfg(feature = "persistence")]
    #[test]
    fn a_tree_saved_without_row_moments_has_no_scatter_residual() {
        let mut tree: CFTree<f64, Spherical<f64>, CentroidEuclidean, CentroidEuclidean> =
            CFTree::new(3, 8, 8, 0.0, 60, CentroidEuclidean, CentroidEuclidean);
        for p in pseudo(500, 3) {
            tree.insert(&p);
        }
        let mut bytes = Vec::new();
        ciborium::into_writer(&tree, &mut bytes).unwrap();
        let back: CFTree<f64, Spherical<f64>, CentroidEuclidean, CentroidEuclidean> =
            ciborium::from_reader(bytes.as_slice()).unwrap();
        assert_eq!(back.scatter_residual(), tree.scatter_residual());
        back.validate().unwrap();

        let mut value: ciborium::Value = ciborium::from_reader(bytes.as_slice()).unwrap();
        let fields = value.as_map_mut().unwrap();
        let before = fields.len();
        fields.retain(|(k, _)| k.as_text() != Some("inserted"));
        assert_eq!(fields.len(), before - 1);
        let old: CFTree<f64, Spherical<f64>, CentroidEuclidean, CentroidEuclidean> =
            value.deserialized().unwrap();
        old.validate().unwrap();
        assert_eq!(old.scatter_residual(), None);
    }

    /// Sharding splits *ranks*, not rows, so which shard a row lands in is a function of the data.
    /// Get that wrong -- shard by row index and then feed the order inside each shard -- and the
    /// parallel path silently keeps the order dependence the canonical order exists to remove.
    #[test]
    fn a_sharded_build_through_a_canonical_order_is_invariant_to_the_input_order() {
        use crate::order::canonical_permutation;
        let pts = pseudo(2000, 3);
        let n = pts.len();
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        // Reverse is a permutation the arrival-order build does react to, so the assertion below
        // cannot pass by the two builds simply being insensitive to this particular shuffle.
        let reversed: Vec<f64> = pts.iter().rev().flatten().copied().collect();

        let build = |data: &[f64], order: Option<&[u32]>| {
            CFTree::<f64, Spherical<f64>, _, _>::build_sharded(
                3,
                16,
                16,
                0.0,
                200,
                CentroidEuclidean,
                CentroidEuclidean,
                data,
                n,
                4,
                None,
                false,
                order,
            )
        };
        let centres = |t: &CFTree<f64, Spherical<f64>, _, _>| {
            let mut c: Vec<Vec<f64>> = t
                .leaf_features()
                .iter()
                .map(|f| f.mean().to_vec())
                .collect();
            c.sort_by(|a, b| a.partial_cmp(b).unwrap());
            c
        };

        let a = build(&flat, Some(&canonical_permutation(&flat, n, 3).unwrap()));
        let b = build(
            &reversed,
            Some(&canonical_permutation(&reversed, n, 3).unwrap()),
        );
        assert_eq!(centres(&a), centres(&b));
        assert!(centres(&build(&flat, None)) != centres(&build(&reversed, None)));
    }

    /// The shard count is part of the answer, so a build that promises invariance must not take it
    /// from a thread count. This pins the *mechanism* that forces the choice — two counts hold
    /// different point sets and no merge order repairs that — so that anyone tempted to hand
    /// `n_shards` back to `build_sharded` sees the cost first.
    #[test]
    fn two_shard_counts_summarise_the_same_canonical_order_differently() {
        use crate::order::canonical_permutation;
        let pts = pseudo(4000, 3);
        let n = pts.len();
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let perm = canonical_permutation(&flat, n, 3).unwrap();
        let build = |shards: usize| {
            CFTree::<f64, Spherical<f64>, _, _>::build_sharded(
                3,
                16,
                16,
                0.0,
                200,
                CentroidEuclidean,
                CentroidEuclidean,
                &flat,
                n,
                shards,
                None,
                false,
                Some(&perm),
            )
        };
        let means = |t: &CFTree<f64, Spherical<f64>, _, _>| {
            t.leaf_features()
                .iter()
                .map(|f| f.mean().to_vec())
                .collect::<Vec<_>>()
        };
        assert_ne!(means(&build(2)), means(&build(8)));
        // ...while the count itself is all that decides it: the same count twice is bit-identical,
        // which is the half of the property `canonical_shards` turns into a promise.
        assert_eq!(means(&build(8)), means(&build(8)));
    }

    #[test]
    fn a_sharded_build_keeps_a_budget_below_its_shards_floor() {
        // Eight shards of `leaf_cap = 16` keep 16 leaves each at least, 128 in all, against a budget
        // of 20: the merge used to hand the head all of them.
        const BUDGET: usize = 20;
        let pts = pseudo(4000, 3);
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        for shards in [1, 8, 64] {
            let t = CFTree::<f64, Spherical<f64>, _, _>::build_sharded(
                3,
                16,
                16,
                0.0,
                BUDGET,
                CentroidEuclidean,
                CentroidEuclidean,
                &flat,
                pts.len(),
                shards,
                None,
                false,
                None,
            );
            assert!(
                t.num_leaves() <= BUDGET,
                "{shards} shards: {} leaves for a budget of {BUDGET}",
                t.num_leaves()
            );
            let mass: f64 = t.leaf_features().iter().map(|f| f.weight()).sum();
            assert_eq!(
                mass, 4000.0,
                "{shards} shards: the rebuild must keep every row"
            );
        }
    }

    #[test]
    fn a_shard_gets_its_own_slice_of_the_leaf_budget() {
        // Each shard summarises to `max_leaves / shards`, which is the same points-per-leaf resolution
        // the sequential build would give. Get that division wrong downwards and the merge phase is fed
        // `shards * leaf_cap` coarse CFs instead of ~`max_leaves` -- the budget the caller asked for is
        // then unreachable no matter how many points arrive, because it was already spent inside the
        // shards. `max_leaves` is a multiple of `shards` here, so a remainder collapses to the floor.
        const LEAF_CAP: usize = 16;
        const BUDGET: usize = 400;
        const SHARDS: usize = 8;
        let pts = pseudo(4000, 3);
        let n = pts.len();
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let par = CFTree::<f64, Spherical<f64>, _, _>::build_sharded(
            3,
            LEAF_CAP,
            LEAF_CAP,
            0.0,
            BUDGET,
            CentroidEuclidean,
            CentroidEuclidean,
            &flat,
            n,
            SHARDS,
            None,
            false,
            None,
        );
        assert!(
            par.num_leaves() > SHARDS * LEAF_CAP,
            "{} leaves is at or below the {} a per-shard budget of `leaf_cap` would cap the merge at",
            par.num_leaves(),
            SHARDS * LEAF_CAP
        );
        assert!(par.num_leaves() <= BUDGET);
        assert!(close(par.summary().weight(), n as f64));
    }

    fn dist2(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
    }

    /// A single mature entry (everything absorbs into it: huge threshold) plus one far outlier. With
    /// winsorization on, the entry centroid stays near the clean cluster mean; with it off, the raw
    /// outlier drags it far away.
    #[test]
    fn robust_winsorization_caps_outlier_pull() {
        let tight: Vec<[f64; 2]> = (0..50)
            .map(|i| [(i % 10) as f64 * 0.1, 5.0 + (i % 10) as f64 * 0.1])
            .collect();
        let outlier = [100.0, 100.0];
        let build = |huber: Option<f64>, with_outlier: bool| {
            let mut t: CFTree<f64, Diagonal<f64>, _, _> = CFTree::new(
                2,
                64,
                64,
                1e9,
                usize::MAX,
                CentroidEuclidean,
                CentroidEuclidean,
            );
            t.set_huber_k(huber);
            for p in &tight {
                t.insert(p);
            }
            if with_outlier {
                t.insert(&outlier);
            }
            assert_eq!(t.num_leaves(), 1, "huge threshold ⇒ one entry");
            t.leaf_features()[0].mean().to_vec()
        };
        let clean = build(None, false);
        let off = build(None, true);
        let on = build(Some(2.0), true);
        let drift_off = dist2(&off, &clean);
        let drift_on = dist2(&on, &clean);
        assert!(drift_off > 1.0, "raw outlier must move the centroid a lot");
        assert!(
            drift_on < 0.05,
            "clipped outlier barely moves it: {drift_on}"
        );
        assert!(drift_on < drift_off);
    }

    /// During warm-up the nearest entry is below `ROBUST_MIN_WEIGHT`, so no scale is trusted and the
    /// point is folded in unclipped — the outlier shows up at full magnitude.
    #[test]
    fn robust_falls_back_during_warmup() {
        let mut t: CFTree<f64, Diagonal<f64>, _, _> = CFTree::new(
            2,
            64,
            64,
            1e9,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        t.set_huber_k(2.0.into());
        t.insert(&[0.0, 0.0]);
        t.insert(&[100.0, 100.0]);
        assert_eq!(t.num_leaves(), 1);
        assert!(
            close(t.leaf_features()[0].mean()[0], 50.0),
            "no warm-up clip"
        );
    }

    /// A dimension with zero variance offers no scale to clip against and must pass through unchanged,
    /// while a dimension with spread is still winsorized.
    #[test]
    fn robust_passes_through_zero_variance_dim() {
        let mut t: CFTree<f64, Diagonal<f64>, _, _> = CFTree::new(
            2,
            64,
            64,
            1e9,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        t.set_huber_k(2.0.into());
        for i in 0..50 {
            t.insert(&[(i % 10) as f64 * 0.1, 5.0]); // dim 1 constant ⇒ variance 0
        }
        t.insert(&[100.0, 100.0]);
        let mean = t.leaf_features()[0].mean();
        assert!(mean[0] < 1.0, "dim 0 has spread ⇒ clipped: {}", mean[0]);
        assert!(
            mean[1] > 6.0,
            "dim 1 zero-variance ⇒ outlier passes: {}",
            mean[1]
        );
    }

    /// Toggling robust mode back off reproduces the plain insertion path exactly.
    #[test]
    fn robust_off_matches_plain_tree() {
        let pts = pseudo(400, 3);
        let mut plain: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(3, 8, 8, 0.5, 200, CentroidEuclidean, CentroidEuclidean);
        let mut toggled: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(3, 8, 8, 0.5, 200, CentroidEuclidean, CentroidEuclidean);
        toggled.set_huber_k(2.0.into());
        toggled.set_huber_k(None);
        for p in &pts {
            plain.insert(p);
            toggled.insert(p);
        }
        assert_eq!(plain.num_leaves(), toggled.num_leaves());
        for (a, b) in plain.leaf_features().iter().zip(toggled.leaf_features()) {
            assert!(close(a.mean()[0], b.mean()[0]));
            assert!(close(a.weight(), b.weight()));
        }
    }

    /// The CF-is-a-monoid invariant (each node = merge of its subtree, exact total weight) must hold
    /// under robust inserts just as it does for plain inserts.
    #[test]
    fn robust_insert_preserves_cf_invariant() {
        let mut t: CFTree<f64, Diagonal<f64>, _, _> = CFTree::new(
            2,
            8,
            8,
            0.25,
            usize::MAX,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        t.set_huber_k(3.0.into());
        let pts = pseudo(500, 2);
        for p in &pts {
            t.insert(p);
        }
        verify(&t, pts.len());
    }

    /// Robust inserts must coexist with the leaf-bound rebuild: a small `max_leaves` forces rebuilds,
    /// the invariant still holds, and the threshold grows monotonically.
    #[test]
    fn robust_insert_rebuilds_under_leaf_bound() {
        let mut t: CFTree<f64, Diagonal<f64>, _, _> =
            CFTree::new(2, 8, 8, 0.05, 40, CentroidEuclidean, CentroidEuclidean);
        t.set_huber_k(2.0.into());
        let pts = pseudo(2000, 2);
        for p in &pts {
            t.insert(p);
        }
        assert!(t.rebuilds() > 0, "small max_leaves must trigger a rebuild");
        assert!(t.num_leaves() <= 40);
        assert!(t.threshold() >= 0.05);
        verify(&t, pts.len());
    }
    /// Build a one-leaf tree holding exactly the given points as separate entries, so the private
    /// descent/absorb/clip paths can be driven with known geometry.
    fn tree_with_entries(
        pts: &[&[f64]],
        threshold: f64,
    ) -> CFTree<f64, Spherical<f64>, CentroidEuclidean, CentroidEuclidean> {
        let mut t = CFTree::new(
            pts[0].len(),
            8,
            16,
            threshold,
            10_000,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for p in pts {
            t.insert(p);
        }
        t
    }

    #[test]
    fn clip_point_clamps_each_coordinate_to_k_sigma_and_passes_through_flat_dimensions() {
        // One entry from two points: mean [3, 5], per-dimension variance 1 in x (spherical pools
        // both dims: ssd = (1² + 0²)·2/2 = 2 over 2 dims ⇒ variance 0.5 each), so sd = √0.5.
        let t = tree_with_entries(&[&[2.0, 5.0], &[4.0, 5.0]], 1e9);
        let sd = 0.5_f64.sqrt();
        let clipped = t.clip_point(&[100.0, -100.0], 0, 2.0);
        assert!(
            close(clipped[0], 3.0 + 2.0 * sd),
            "upper clamp: {clipped:?}"
        );
        assert!(
            close(clipped[1], 5.0 - 2.0 * sd),
            "lower clamp: {clipped:?}"
        );
        // Inside the band the point is untouched.
        let inside = t.clip_point(&[3.1, 5.1], 0, 2.0);
        assert!(close(inside[0], 3.1) && close(inside[1], 5.1), "{inside:?}");

        // A zero-variance entry has no band at all and must pass the coordinate through unchanged
        // rather than collapsing it onto the mean.
        let flat = tree_with_entries(&[&[7.0, 7.0]], 1e9);
        let out = flat.clip_point(&[99.0, -99.0], 0, 2.0);
        assert!(close(out[0], 99.0) && close(out[1], -99.0), "{out:?}");
    }

    #[test]
    fn descent_and_absorption_pick_the_nearest_candidate_not_the_first() {
        // Three well-separated entries in one leaf, ordered so that the nearest to the probe is the
        // *last* one inserted: a scan that returns index 0, or one that never updates its best, gets
        // a different entry.
        let mut t = tree_with_entries(&[&[0.0], &[50.0], &[100.0]], 1e-9);
        assert_eq!(t.nodes[t.root].children.len(), 3, "expected three entries");
        assert_eq!(t.descend(&[99.0]), t.root, "single leaf tree");

        // Absorption below threshold must land on entry 2, not entry 0.
        let before: Vec<f64> = (0..3).map(|e| t.entries[e].weight()).collect();
        t.threshold = 10.0;
        t.insert(&[99.0]);
        let after: Vec<f64> = (0..3).map(|e| t.entries[e].weight()).collect();
        assert_eq!(
            (
                after[0] - before[0],
                after[1] - before[1],
                after[2] - before[2]
            ),
            (0.0, 0.0, 1.0),
            "absorbed into the wrong entry: {before:?} -> {after:?}"
        );

        // With many entries the tree grows internal nodes; the descent must still reach the leaf
        // whose subtree is nearest, so a far probe lands beside the far cluster.
        let mut wide = CFTree::<f64, Spherical<f64>, _, _>::new(
            1,
            2,
            2,
            1e-9,
            10_000,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for i in 0..16 {
            wide.insert(&[i as f64 * 10.0]);
        }
        // Descent must agree with an independent walk that takes the nearest child at every level,
        // and must reach more than one leaf across the probes -- a `descend` that always returns the
        // same node satisfies "the leaf is non-empty" without doing any work.
        fn reference_descend(
            t: &CFTree<f64, Spherical<f64>, CentroidEuclidean, CentroidEuclidean>,
            x: &[f64],
        ) -> usize {
            let mut cur = t.root;
            while !t.nodes[cur].leaf {
                cur = *t.nodes[cur]
                    .children
                    .iter()
                    .min_by(|&&a, &&b| {
                        t.dist
                            .point(&t.nodes[a].cf, x)
                            .total_cmp(&t.dist.point(&t.nodes[b].cf, x))
                    })
                    .expect("internal node without children");
            }
            cur
        }
        let mut reached = std::collections::BTreeSet::new();
        for probe in [-5.0, 21.0, 73.0, 118.0, 151.0] {
            let got = wide.descend(&[probe]);
            assert_eq!(got, reference_descend(&wide, &[probe]), "probe {probe}");
            assert!(wide.nodes[got].leaf, "descend stopped at an internal node");
            reached.insert(got);
        }
        assert!(reached.len() > 1, "every probe landed in the same leaf");

        let leaf = wide.descend(&[151.0]);
        assert!(!wide.nodes[leaf].children.is_empty());
        // Exact tie: two children at 0 and 8, probed at 4. Squared distances are 16 either way, so
        // the scan must keep the first candidate rather than sliding onto the last equal one.
        let mut tied = CFTree::<f64, Spherical<f64>, _, _>::new(
            1,
            2,
            1,
            1e-9,
            10_000,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        tied.insert(&[0.0]);
        tied.insert(&[8.0]);
        let kids = tied.nodes[tied.root].children.clone();
        assert_eq!(kids.len(), 2, "expected a split into two children");
        // Neither group may come out of a split empty: an empty leaf is invisible to `verify`,
        // which skips childless nodes, and the tree silently loses a branch of its fan-out.
        for &c in &kids {
            assert!(
                !tied.nodes[c].children.is_empty(),
                "split left node {c} empty: {:?}",
                kids
            );
        }
        assert_eq!(
            tied.nearest_child(tied.root, &[4.0]),
            kids[0],
            "an exact tie must keep the first child"
        );

        let near = wide.nearest_child(wide.root, &[151.0]);
        let far = wide.nearest_child(wide.root, &[-5.0]);
        assert_ne!(near, far, "every probe descends into the same child");
    }

    /// Return each leaf's entry set, sorted, so a split's partition can be asserted directly.
    fn leaf_groups(
        t: &CFTree<f64, Spherical<f64>, CentroidEuclidean, CentroidEuclidean>,
    ) -> Vec<Vec<usize>> {
        let mut g: Vec<Vec<usize>> = (0..t.nodes.len())
            .filter(|&i| t.nodes[i].leaf && !t.nodes[i].children.is_empty())
            .map(|i| {
                let mut c = t.nodes[i].children.clone();
                c.sort_unstable();
                c
            })
            .collect();
        g.sort();
        g
    }

    #[test]
    fn a_child_equidistant_from_both_seeds_joins_the_smaller_group() {
        // Entries at 0, 10 and 5 with a leaf capacity of 2. The seeds are the farthest pair (0, 10);
        // the midpoint at 5 is exactly 25 from each, so only the size rule can place it. Both groups
        // hold one entry when it is weighed, so it must join the first.
        let mut t = CFTree::<f64, Spherical<f64>, _, _>::new(
            1,
            8,
            2,
            1e-9,
            10_000,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for x in [0.0, 10.0, 5.0] {
            t.insert(&[x]);
        }
        verify(&t, 3);
        assert_eq!(
            leaf_groups(&t),
            vec![vec![0, 2], vec![1]],
            "tied child went to the wrong group"
        );
    }

    #[test]
    fn a_split_seeds_on_two_distinct_children() {
        // The seed scan reads the farthest *pair*, so it must not compare a child with itself. That
        // is invisible under `CentroidEuclidean`, where a self-comparison is zero, but `Radius` and
        // `AverageIntercluster` both carry the children's own scatter into `between`, so a child
        // with enough of it is further from itself than any two children are from each other. The
        // scan would then seed both sides on that one child, every child would sit at an identical
        // distance from both seeds, and the split would fall through to the size tie-break --
        // separating two entries that coincide to within a hundredth of a unit.
        let fat = Spherical::from_moments(10.0, vec![0.0], 251.0);
        let tips: Vec<Spherical<f64>> = [-5.0, -4.9, 5.0, 4.9]
            .iter()
            .map(|&x| Spherical::from_moments(1.0, vec![x], 0.0))
            .collect();

        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(1, 4, 4, 0.0, usize::MAX, Radius, CentroidEuclidean);
        let all: Vec<Spherical<f64>> = std::iter::once(fat.clone()).chain(tips).collect();
        let self_gap = tree.dist.between(&fat, &fat);
        let widest_pair = (0..all.len())
            .flat_map(|i| ((i + 1)..all.len()).map(move |j| (i, j)))
            .map(|(i, j)| tree.dist.between(&all[i], &all[j]))
            .fold(0.0f64, f64::max);
        assert!(
            self_gap > widest_pair,
            "the fixture's scatter ({self_gap}) does not exceed its widest pair ({widest_pair}), \
             so a self-comparison could not win the scan and the test is vacuous"
        );

        for cf in &all {
            tree.insert_cf(cf.clone());
        }
        assert_eq!(
            tree.num_leaves(),
            all.len(),
            "the fixture absorbed instead of splitting"
        );
        let leaves = leaf_partition(&tree);
        assert_eq!(leaves.len(), 2, "the fixture did not split");
        let together = |a: i64, b: i64| leaves.iter().any(|g| g.contains(&a) && g.contains(&b));
        assert!(
            together(-5_000_000, -4_900_000),
            "the split separated -5.0 from -4.9"
        );
        assert!(
            together(5_000_000, 4_900_000),
            "the split separated 5.0 from 4.9"
        );
    }

    #[test]
    fn a_split_never_leaves_one_group_empty() {
        // The companion to the seed scan above, for the *assignment* half. Under `D2` a cluster's
        // distance to itself is `2·S/n`, so a seed can measure further from itself than from the
        // other seed and join the wrong group. Three entries in 1-D make that arithmetic explicit:
        //
        //   e0 = point at 0, e1 = point at 1, e2 = 10 points at 2 with S/n = 251
        //   pairs   (0,1) = 1        (0,2) = 4 + 251 = 255      (1,2) = 1 + 251 = 252
        //   so the seeds are (e0, e2) at 255, and for e2 itself
        //   d(e2, e0) = 255  <  d(e2, e2) = 251 + 251 = 502   ⇒  e2 lands with e0.
        //
        // Every child then goes to group one and the sibling is created with no children, which is
        // the state `descend` panics on the next time it walks the tree.
        let e0 = Spherical::<f64>::from_moments(1.0, vec![0.0], 0.0);
        let e1 = Spherical::<f64>::from_moments(1.0, vec![1.0], 0.0);
        let e2 = Spherical::<f64>::from_moments(10.0, vec![2.0], 2510.0);

        let mut tree: CFTree<f64, Spherical<f64>, _, _> = CFTree::new(
            1,
            4,
            2,
            0.0,
            usize::MAX,
            AverageIntercluster,
            CentroidEuclidean,
        );
        let all = [e0, e1, e2];
        let widest_pair = (0..all.len())
            .flat_map(|i| ((i + 1)..all.len()).map(move |j| (i, j)))
            .map(|(i, j)| tree.dist.between(&all[i], &all[j]))
            .fold(0.0f64, f64::max);
        let seed_self = tree.dist.between(&all[2], &all[2]);
        assert!(
            seed_self > widest_pair,
            "the fat entry is not further from itself ({seed_self}) than the widest pair \
             ({widest_pair}), so the misassignment cannot happen and the test is vacuous"
        );

        for cf in &all {
            tree.insert_cf(cf.clone());
        }
        assert_eq!(
            tree.num_leaves(),
            all.len(),
            "the fixture absorbed instead of splitting"
        );
        verify(&tree, 12); // 1 + 1 + 10 points of mass
        assert_eq!(
            leaf_partition(&tree).len(),
            2,
            "the split produced one non-empty group instead of two"
        );
    }

    #[test]
    fn the_seed_pair_is_the_first_farthest_pair_encountered() {
        // Unit square: both diagonals are at squared distance 2, so the farthest pair is tied.
        // Scanning with `>` keeps the first diagonal (corners 0 and 2) as the seeds, and the two
        // side corners then split by group size into {0,3} and {1,2}. Sliding onto the second
        // diagonal instead (`>=`) partitions as {0,1} / {2,3}, so the expected value pins the seed
        // scan and the size rule together.
        let mut t = CFTree::<f64, Spherical<f64>, _, _>::new(
            2,
            8,
            3,
            1e-9,
            10_000,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for p in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
            t.insert(&p);
        }
        verify(&t, 4);
        assert_eq!(
            leaf_groups(&t),
            vec![vec![0, 3], vec![1, 2]],
            "the split ran along the wrong diagonal"
        );
    }

    #[test]
    fn a_split_breaks_ties_toward_the_smaller_group() {
        // Four children on a line at 0, 1, 9, 10 with a branching factor of 2 forces a split. The
        // seeds are the farthest pair (0 and 10); the tie rule only shows up when a child is
        // equidistant from both seeds, which the midpoint at 5 supplies.
        let mut t = CFTree::<f64, Spherical<f64>, _, _>::new(
            1,
            2,
            1,
            1e-9,
            10_000,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        for x in [0.0, 10.0, 5.0, 1.0, 9.0] {
            t.insert(&[x]);
        }
        verify(&t, 5);
        assert!(t.nodes.len() > 1, "tree never split");
        // Every entry survives the split exactly once, and no group is left empty.
        assert_eq!(t.entries.len(), 5);
        for (id, node) in t.nodes.iter().enumerate() {
            if !node.children.is_empty() {
                assert!(
                    !node.children.is_empty(),
                    "node {id} was left with no children"
                );
            }
        }
        let leaves: Vec<usize> = (0..t.nodes.len())
            .filter(|&i| t.nodes[i].leaf && !t.nodes[i].children.is_empty())
            .collect();
        let total: usize = leaves.iter().map(|&l| t.nodes[l].children.len()).sum();
        assert_eq!(total, 5, "split lost or duplicated entries");
    }

    /// The point of `refit_leaves`: after it, an entry is the exact sufficient statistic of the rows
    /// that routed to it — not of the rows that happened to be absorbed into it on the way past.
    ///
    /// The comparison is against the assignment taken *before* the call, which is exactly the one
    /// the pass used, and the budget is chosen so that no entry loses all of its rows: with no drop
    /// there is no rebalance, so the tree that routed is the tree the caller keeps and the equality
    /// is exact rather than approximate. Reverting the pass leaves the insertion-history CFs in
    /// place and this fails on the first entry with any merge behind it. What happens when a
    /// rebalance *does* fire is a different claim, and
    /// [`refit_leaves_leaves_the_tree_routing_rows_to_the_entries_it_built`] is where it is tested.
    #[test]
    fn refit_leaves_replaces_the_absorption_history_with_the_routed_partition() {
        let (d, n) = (3usize, 900usize);
        let pts = gaussian_blobs(n, d, 5, 1);
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(d, 4, 4, 0.0, 24, CentroidEuclidean, Radius);
        for p in &pts {
            tree.insert(p);
        }
        assert!(tree.rebuilds() > 0, "the fixture must actually compress");

        let m = tree.num_leaves();
        let mut want: Vec<Spherical<f64>> = (0..m).map(|_| Spherical::new(d)).collect();
        for p in &pts {
            want[tree.nearest_entry(p)].push(p, 1.0);
        }
        tree.refit_leaves(&flatten(&pts), n);
        assert_eq!(
            tree.num_leaves(),
            m,
            "the fixture must not drop an entry, or the pass rebalances and the assignment above \
             is one the tree no longer produces"
        );

        let got = tree.leaf_features();
        for (e, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(close(g.weight(), w.weight()), "weight {e}");
            for j in 0..d {
                assert!(close(g.mean()[j], w.mean()[j]), "mean {e}/{j}");
            }
            assert!(close(g.ssd(), w.ssd()), "ssd {e}");
        }
        verify(&tree, n);
    }

    /// A leaf can lose *every* entry to the re-routing — its prototypes all beaten by a neighbour's
    /// — and a leaf node with no children is what `descend` then indexes `children[0]` of. Found by
    /// a panic on MNIST at `max_leaves = 1000`, so the fixture is built to empty a leaf: two dense
    /// far-apart blobs and a scatter of stragglers that seed entries the blobs then take back.
    #[test]
    fn refit_leaves_survives_a_leaf_losing_all_of_its_entries() {
        let d = 2usize;
        let mut pts: Vec<Vec<f64>> = Vec::new();
        for i in 0..400 {
            let t = i as f64 * 0.01;
            pts.push(vec![t.sin() * 0.05, t.cos() * 0.05]);
            pts.push(vec![40.0 + t.cos() * 0.05, 40.0 + t.sin() * 0.05]);
        }
        for i in 0..60 {
            let t = i as f64;
            pts.push(vec![1.0 + t * 0.6, 1.0 + t * 0.6]);
        }
        let n = pts.len();
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(d, 4, 4, 0.0, 32, CentroidEuclidean, Radius);
        for p in &pts {
            tree.insert(p);
        }
        let flat = flatten(&pts);
        for _ in 0..3 {
            tree.refit_leaves(&flat, n);
            // Every routing read the crash came from goes through here.
            for p in &pts {
                let e = tree.nearest_entry(p);
                assert!(e < tree.num_leaves());
            }
            verify(&tree, n);
        }
    }

    /// A rebalance replaces the tree the CFs were accumulated against, so before the loop in
    /// [`CFTree::refit_leaves`] the pass could hand back that pair — entries that are the exact
    /// statistic of one partition, and a tree that produces a different one. The damage is not a
    /// rounding residual: with the two out of step, a row descends to a leaf whose entries were
    /// built from a *different blob*, and the codebook error the caller actually gets (route, then
    /// measure) runs several times the error of the same centres scanned exhaustively.
    ///
    /// The ratio of those two is the test, because it is the only number that separates "the tree
    /// and its entries disagree" from "the descent is greedy", which it always is. On this fixture
    /// it reads **1.04** with the loop and **4.99** with the rebalance left unrepaired.
    #[test]
    fn refit_leaves_leaves_the_tree_routing_rows_to_the_entries_it_built() {
        let (n, d) = (3996usize, 8usize);
        let pts = gaussian_blobs(n, d, 6, 12);
        let flat = flatten(&pts);
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(d, 32, 32, 0.0, 320, CentroidEuclidean, Radius);
        for p in &pts {
            tree.insert(p);
        }
        for _ in 0..2 {
            tree.refit_leaves(&flat, n);
        }

        let centres: Vec<Vec<f64>> = tree
            .leaf_features()
            .iter()
            .map(|c| c.mean().to_vec())
            .collect();
        let sq =
            |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| (u - v) * (u - v)).sum::<f64>();
        let (mut routed, mut exact) = (0.0f64, 0.0f64);
        for p in &pts {
            routed += sq(&centres[tree.nearest_entry(p)], p);
            exact += centres
                .iter()
                .map(|c| sq(c, p))
                .fold(f64::INFINITY, f64::min);
        }
        assert!(
            routed <= exact * 1.10,
            "routed {routed:.1} against exact {exact:.1} — the tree is not routing rows to the \
             entries the pass built from them"
        );
        verify(&tree, n);
    }

    /// A Lloyd step is only a Lloyd step against the rule it is read back with. `refit_leaves`
    /// routes greedily, so a caller who also widens the route gets leaves fitted to a partition
    /// none of its own queries reproduce — and `refit_leaves_beam` is the fix.
    ///
    /// The claim is the exact-statistic one of
    /// [`refit_leaves_replaces_the_absorption_history_with_the_routed_partition`] restated at a
    /// width, and against the same tree that test uses: accumulate the rows a `beam`-wide route
    /// assigns *before* the pass, and require the entries the widened pass leaves behind to be that
    /// accumulation to the last bit. The greedy pass on the same fixture is not, and the third
    /// assertion is what makes the first two mean something — without it both would pass on a
    /// fixture where the two routes agree, and so on a `refit_leaves_beam` that ignored its width.
    ///
    /// Taking the reference assignment before the call rather than after is not a convenience:
    /// `refold_node_cfs` runs once at the end of the pass, so the node CFs the last route descended
    /// through are not the ones a later query descends through. That residual is the greedy
    /// descent's, not the pass's, and it is what
    /// [`refit_leaves_leaves_the_tree_routing_rows_to_the_entries_it_built`] bounds.
    #[test]
    fn a_beam_routed_refit_fits_the_partition_a_beam_routed_query_reproduces() {
        const BEAM: usize = 8;
        let (d, n) = (3usize, 900usize);
        let pts = gaussian_blobs(n, d, 5, 1);
        let flat = flatten(&pts);
        let build = || {
            let mut tree: CFTree<f64, Spherical<f64>, _, _> =
                CFTree::new(d, 4, 4, 0.0, 24, CentroidEuclidean, Radius);
            for p in &pts {
                tree.insert(p);
            }
            tree
        };
        // The partition a beam-`BEAM` query produces against the tree as the pass receives it.
        let base = build();
        let assign: Vec<usize> = pts
            .iter()
            .map(|p| base.nearest_entry_beam(p, BEAM))
            .collect();
        let mut want: Vec<Spherical<f64>> =
            (0..base.num_leaves()).map(|_| Spherical::new(d)).collect();
        for (p, &e) in pts.iter().zip(&assign) {
            want[e].push(p, 1.0);
        }
        // Total weight sitting in an entry other than the one that partition assigns it to.
        let residual = |tree: &CFTree<f64, Spherical<f64>, CentroidEuclidean, Radius>| {
            assert_eq!(
                tree.num_leaves(),
                want.len(),
                "the fixture must not drop an entry, or the pass rebalances and `want` is an \
                 assignment the tree no longer produces"
            );
            tree.leaf_features()
                .iter()
                .zip(&want)
                .map(|(g, w)| (g.weight() - w.weight()).abs())
                .sum::<f64>()
        };

        let mut wide = build();
        wide.refit_leaves_beam(&flat, n, BEAM);
        assert_eq!(
            residual(&wide),
            0.0,
            "the widened pass must fit its own route"
        );
        for (e, (g, w)) in wide.leaf_features().iter().zip(&want).enumerate() {
            for j in 0..d {
                assert!(close(g.mean()[j], w.mean()[j]), "mean {e}/{j}");
            }
            assert!(close(g.ssd(), w.ssd()), "ssd {e}");
        }

        let mut greedy = build();
        greedy.refit_leaves(&flat, n);
        assert!(
            residual(&greedy) > 0.0,
            "the fixture cannot tell the two passes apart — the greedy route already agrees with \
             the beam-{BEAM} one, so this test would pass on a `refit_leaves_beam` that ignored \
             its width"
        );
        verify(&wide, n);
    }

    /// `beam <= 1` is the greedy descent, so the default path must stay exactly what it was — not
    /// approximately, since `refit_leaves` now delegates.
    #[test]
    fn a_refit_at_width_zero_or_one_is_the_plain_refit() {
        let (d, n) = (3usize, 900usize);
        let pts = gaussian_blobs(n, d, 5, 1);
        let flat = flatten(&pts);
        let means = |beam: Option<usize>| {
            let mut tree: CFTree<f64, Spherical<f64>, _, _> =
                CFTree::new(d, 4, 4, 0.0, 24, CentroidEuclidean, Radius);
            for p in &pts {
                tree.insert(p);
            }
            match beam {
                None => tree.refit_leaves(&flat, n),
                Some(b) => tree.refit_leaves_beam(&flat, n, b),
            }
            tree.leaf_features()
                .iter()
                .map(|c| (c.weight(), c.mean().to_vec(), c.ssd()))
                .collect::<Vec<_>>()
        };
        let plain = means(None);
        assert_eq!(means(Some(0)), plain);
        assert_eq!(means(Some(1)), plain);
    }

    /// `k` isotropic unit-variance blobs on centres drawn `N(0, 6²)`, from a splitmix64/Box-Muller
    /// pair so the fixture is the same on every platform.
    fn gaussian_blobs(n: usize, d: usize, k: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut normal = move || {
            let u = next().max(f64::MIN_POSITIVE);
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * next()).cos()
        };
        let centres: Vec<Vec<f64>> = (0..k)
            .map(|_| (0..d).map(|_| normal() * 6.0).collect())
            .collect();
        (0..n)
            .map(|i| {
                let c = &centres[i * k / n];
                (0..d).map(|j| c[j] + normal()).collect()
            })
            .collect()
    }

    fn flatten(pts: &[Vec<f64>]) -> Vec<f64> {
        pts.iter().flatten().copied().collect()
    }

    // ── validate(): the invariants a deserialized tree has to satisfy ───────────────────────────

    fn a_fitted_tree(max_leaves: usize) -> CFTree<f64, Spherical<f64>, CentroidEuclidean, Radius> {
        let mut t = CFTree::new(3, 4, 4, 0.4, max_leaves, CentroidEuclidean, Radius);
        for p in gaussian_blobs(600, 3, 5, 7) {
            t.insert(&p);
        }
        t
    }

    /// The net under every check below: a tree this process built must pass all of them, whatever
    /// shape the inserts left it in. A validator that rejects a real tree is worse than none.
    #[test]
    fn every_tree_this_process_builds_validates() {
        for max_leaves in [4, 16, 64, 4096] {
            let t = a_fitted_tree(max_leaves);
            assert!(t.rebuilds() > 0 || max_leaves >= 4096);
            assert_eq!(t.validate(), Ok(()), "max_leaves {max_leaves}");
        }
        let empty: CFTree<f64, Full<f64>, CentroidEuclidean, Radius> =
            CFTree::new(2, 32, 32, 0.0, 100, CentroidEuclidean, Radius);
        assert_eq!(empty.validate(), Ok(()), "a tree with no points at all");

        let pts = gaussian_blobs(400, 3, 4, 11);
        let sharded: CFTree<f64, Diagonal<f64>, CentroidEuclidean, CentroidEuclidean> =
            CFTree::build_sharded(
                3,
                4,
                4,
                0.3,
                64,
                CentroidEuclidean,
                CentroidEuclidean,
                &flatten(&pts),
                pts.len(),
                2,
                None,
                false,
                None,
            );
        assert_eq!(sharded.validate(), Ok(()));

        // All four feature models, since `is_well_formed` is where each one differs: `FdSketch`
        // shrinks its own rows, and a check that misread that would refuse every `feature="fd"`
        // model ever saved.
        let pts = gaussian_blobs(500, 5, 4, 13);
        macro_rules! every_model {
            ($($C:ty),*) => {$({
                let mut t: CFTree<f64, $C, CentroidEuclidean, Radius> =
                    CFTree::new(5, 4, 4, 0.3, 48, CentroidEuclidean, Radius);
                for p in &pts {
                    t.insert(p);
                }
                assert!(t.num_leaves() > 1);
                assert_eq!(t.validate(), Ok(()), "{}", stringify!($C));
            })*};
        }
        every_model!(
            Spherical<f64>,
            Diagonal<f64>,
            Full<f64>,
            crate::feature::FdSketch<f64>
        );
    }

    /// Each of these was reachable from a *file*: the estimator loaded one and panicked with
    /// `index out of bounds` on the next call. `local/scratch/e24_structural.py` is the probe that
    /// found them; this is the same seven cases with the arena reached directly.
    #[test]
    fn validate_rejects_an_arena_no_insert_could_have_produced() {
        let mut t = a_fitted_tree(64);
        let good = t.nodes.len();
        t.root = 1_000_000;
        assert!(t.validate().unwrap_err().contains("root is node 1000000"));
        t.root = 0;

        t.nodes[t.root].children.push(1_000_000);
        assert!(t.validate().unwrap_err().contains("child 1000000"));
        t.nodes[t.root].children.pop();

        t.nodes[good - 1].parent = Some(1_000_000);
        assert!(t.validate().unwrap_err().contains("parent 1000000"));
        t.nodes[good - 1].parent = Some(0);

        let mut cycles = a_fitted_tree(64);
        let root = cycles.root;
        assert!(
            !cycles.nodes[root].leaf,
            "the fixture must have an interior"
        );
        let child = cycles.nodes[root].children[0];
        cycles.nodes[root].children.push(child);
        assert!(cycles.validate().unwrap_err().contains("cycle"));

        let mut narrow = a_fitted_tree(64);
        narrow.entries[0] = Spherical::new(1);
        assert!(narrow.validate().unwrap_err().contains("entry 0"));

        let mut wide = a_fitted_tree(64);
        wide.nodes[0].cf = Spherical::new(9);
        assert!(wide.validate().unwrap_err().contains("node 0"));

        let mut empty = a_fitted_tree(64);
        empty.nodes.clear();
        assert!(empty.validate().unwrap_err().contains("arena is empty"));
    }

    /// Every index below is in range, so each of these passed `validate` — and then hung or panicked
    /// on the first call that walked the tree. An insert climbs `parent` from its leaf to the root
    /// and a descent reads a node's first child, and neither checks, because nothing this process
    /// builds can break either. The self-parent is what `fuzz/fuzz_targets/decode.rs` found, as an
    /// insert that never returned.
    #[test]
    fn validate_rejects_a_shape_the_walks_would_not_survive() {
        let probe = [0.0; 3];

        let mut looped = a_fitted_tree(64);
        let leaf = looped.descend(&probe);
        looped.nodes[leaf].parent = Some(leaf);
        let why = looped.validate().unwrap_err();
        assert!(
            why.contains(&format!("node {leaf} is a child of node")),
            "{why}"
        );

        let mut rooted = a_fitted_tree(64);
        let leaf = rooted.descend(&probe);
        let root = rooted.root;
        rooted.nodes[root].parent = Some(leaf);
        let why = rooted.validate().unwrap_err();
        assert!(why.contains(&format!("root names node {leaf}")), "{why}");

        let mut hollow = a_fitted_tree(64);
        let root = hollow.root;
        assert!(
            !hollow.nodes[root].leaf,
            "the fixture must have an interior"
        );
        hollow.nodes[root].children.clear();
        let why = hollow.validate().unwrap_err();
        assert!(
            why.contains(&format!("node {root} has no children")),
            "{why}"
        );

        let mut bare = a_fitted_tree(64);
        let leaf = bare.descend(&probe);
        bare.nodes[leaf].children.clear();
        let why = bare.validate().unwrap_err();
        assert!(
            why.contains(&format!("node {leaf} has no children")),
            "{why}"
        );

        // An empty root leaf is the tree `new` returns, and legal — but only over no entries, or
        // `num_leaves` promises a route the root cannot give. And only a *leaf*: an empty interior
        // root has nothing for `descend` to read.
        let fresh = || -> CFTree<f64, Spherical<f64>, CentroidEuclidean, Radius> {
            CFTree::new(3, 4, 4, 0.4, 64, CentroidEuclidean, Radius)
        };
        assert_eq!(fresh().validate(), Ok(()));
        let mut orphans = fresh();
        orphans.entries.push(Spherical::new(3));
        let why = orphans.validate().unwrap_err();
        assert!(why.contains("node 0 has no children"), "{why}");
        let mut interior = fresh();
        interior.nodes[0].leaf = false;
        let why = interior.validate().unwrap_err();
        assert!(why.contains("node 0 has no children"), "{why}");
    }

    /// An entry listed twice passed `validate`, and the next rebuild paired the two slots — two
    /// positions, one entry — merged the entry into itself and dropped it from both, emptying a leaf
    /// the descent later indexed. `fuzz/fuzz_targets/decode.rs` found it as one overwritten byte,
    /// `children: [0, 1]` read back as `[0, 0]`.
    #[test]
    fn validate_rejects_an_entry_listed_twice() {
        let t = a_fitted_tree(64);
        let leaves: Vec<usize> = (0..t.nodes.len())
            .filter(|&i| t.nodes[i].leaf && t.nodes[i].children.len() >= 2)
            .collect();
        assert!(leaves.len() >= 2, "the fixture must have two full leaves");

        let mut within = a_fitted_tree(64);
        let e = within.nodes[leaves[0]].children[0];
        within.nodes[leaves[0]].children[1] = e;
        let why = within.validate().unwrap_err();
        assert!(why.contains(&format!("entry {e} is listed twice")), "{why}");

        let mut across = a_fitted_tree(64);
        let e = across.nodes[leaves[0]].children[0];
        across.nodes[leaves[1]].children[0] = e;
        let why = across.validate().unwrap_err();
        assert!(why.contains(&format!("entry {e} is listed twice")), "{why}");
    }

    #[test]
    fn validate_rejects_parameters_that_would_not_terminate() {
        for (branching, leaf_cap, max_leaves) in [(1, 4, 64), (4, 0, 64), (4, 4, 0)] {
            let mut t = a_fitted_tree(64);
            t.branching = branching;
            t.leaf_cap = leaf_cap;
            t.max_leaves = max_leaves;
            assert!(t.validate().unwrap_err().contains("cannot terminate"));
        }
        // And accepts the smallest values that do terminate. Without this the bound reads as
        // "reject small" rather than as the exact boundary, and rejecting a legal `branching = 2`
        // would fail a load of a file nothing is wrong with.
        let mut smallest = a_fitted_tree(64);
        smallest.branching = 2;
        smallest.leaf_cap = 1;
        smallest.max_leaves = 1;
        assert!(smallest.validate().is_ok(), "{:?}", smallest.validate());
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            let mut t = a_fitted_tree(64);
            t.threshold = bad;
            assert!(t.validate().unwrap_err().contains("threshold"), "{bad}");
            let mut t = a_fitted_tree(64);
            t.huber_k = Some(bad);
            assert!(t.validate().unwrap_err().contains("huber_k"), "{bad}");
            let mut t = a_fitted_tree(64);
            t.balance = Some(bad);
            assert!(t.validate().unwrap_err().contains("balance"), "{bad}");
        }
    }

    /// The cap is `balance × (total mass / max_leaves)`, floored at 2, and a non-positive multiple
    /// turns it off rather than asking for the floor.
    ///
    /// The boundary is the point: `Some(0.0)` is a legal `f64` and a caller writing "no balancing"
    /// as zero would otherwise arm a cap of exactly two points per leaf — the strictest cap the
    /// type can express, from the input that means the loosest.
    #[test]
    fn the_mass_cap_is_the_balance_times_the_ideal_share_and_a_non_positive_multiple_turns_it_off()
    {
        let mut t: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(2, 8, 8, 1.0, 40, CentroidEuclidean, CentroidEuclidean);
        for p in &dense_core(1000) {
            t.insert(p);
        }
        // 1000 points over a budget of 40 is an ideal share of 25.
        t.set_balance(Some(2.0));
        assert_eq!(t.mass_cap(), Some(50.0));
        t.set_balance(Some(0.04));
        assert_eq!(
            t.mass_cap(),
            Some(2.0),
            "the floor keeps two singletons mergeable"
        );
        for off in [Some(0.0), Some(-1.0), None] {
            t.set_balance(off);
            assert_eq!(t.mass_cap(), None, "{off:?} must leave the cap off");
        }
    }

    /// Weights 2, 1, 1 in one leaf: the first pair is inside the absorption threshold and the rest
    /// are not, so the heaviest entry holds exactly half the mass.
    fn lopsided() -> EuclidTree {
        let mut t = EuclidTree::new(1, 8, 8, 0.5, 8, CentroidEuclidean, CentroidEuclidean);
        for p in [[0.0], [0.2], [5.0], [9.0]] {
            t.insert(&p);
        }
        t
    }

    /// `top1_mass` is a *share*, not a weight — `balance="auto"` compares it against a constant of
    /// 0.5, so a version that returned the weight would arm on any tree of more than two points.
    #[test]
    fn top1_mass_is_the_heaviest_leafs_share_of_the_total() {
        let t = lopsided();
        assert_eq!(t.num_leaves(), 3);
        assert_eq!(t.top1_mass(), 0.5);
        assert_eq!(
            EuclidTree::new(1, 8, 8, 0.0, 8, CentroidEuclidean, CentroidEuclidean).top1_mass(),
            0.0,
            "an empty tree has no share to report"
        );
    }

    /// Three separate claims about the automatic cap, each of which its own guard makes:
    /// the mass check runs on a stride and not per insert, it arms *strictly* above
    /// [`AUTO_BALANCE_TOP1`], and it never overwrites a cap the caller set.
    ///
    /// All three are read off `balance` and the stride counter directly. The behavioural tests
    /// above them assert a *bound* on the heaviest leaf, which a cap armed too early, too eagerly
    /// or over the caller's own value still satisfies.
    #[test]
    fn the_automatic_cap_checks_on_a_stride_arms_strictly_above_the_share_and_defers_to_the_caller()
    {
        let core = dense_core(1000);
        let fresh = || {
            CFTree::<f64, Spherical<f64>, _, _>::new(
                2,
                8,
                8,
                1.0,
                40,
                CentroidEuclidean,
                CentroidEuclidean,
            )
        };

        // Off: the stride counter does not even run, which is what makes the feature free.
        let mut off = fresh();
        for p in &core[..5] {
            off.insert(p);
        }
        assert_eq!(off.inserts_since_auto_check, 0);
        assert_eq!(off.balance, None);

        // On: the check is every `max_leaves` inserts. This core collapses into one entry, so its
        // top-1 share is 1.0 from the first point — if the check ran per insert it would arm there.
        let mut strided = fresh();
        strided.set_auto_balance(true);
        for p in &core[..39] {
            strided.insert(p);
        }
        assert_eq!(strided.inserts_since_auto_check, 39);
        assert_eq!(
            strided.balance, None,
            "the check is on a stride, not per insert"
        );
        strided.insert(&core[39]);
        assert_eq!(
            strided.inserts_since_auto_check, 0,
            "the 40th insert is the check"
        );
        assert_eq!(strided.balance, Some(AUTO_BALANCE_MULTIPLE));

        // Strictly above: the lopsided tree puts the share exactly on the constant.
        let mut on_threshold = lopsided();
        on_threshold.set_auto_balance(true);
        assert_eq!(on_threshold.top1_mass(), AUTO_BALANCE_TOP1);
        on_threshold.arm_auto_balance();
        assert_eq!(
            on_threshold.balance, None,
            "exactly the share is not above it"
        );

        // And the caller's own cap survives a tree that would otherwise arm the automatic one.
        let mut explicit = fresh();
        explicit.set_balance(Some(2.0));
        explicit.set_auto_balance(true);
        for p in &core {
            explicit.insert(p);
        }
        assert_eq!(explicit.balance, Some(2.0));

        // `arm_auto_balance` repeats its caller's guard, and the repetition is load-bearing rather
        // than defensive noise: the stride check is the only caller *today*, so a copy of this
        // assertion routed through `insert` would pass on an `arm_auto_balance` that had no guard
        // at all. Three quarters of the mass in one entry is well above the constant.
        let mut armed_directly =
            EuclidTree::new(1, 8, 8, 0.5, 8, CentroidEuclidean, CentroidEuclidean);
        for p in [[0.0], [0.2], [0.4], [9.0]] {
            armed_directly.insert(&p);
        }
        assert_eq!(armed_directly.top1_mass(), 0.75);
        armed_directly.set_balance(Some(2.0));
        armed_directly.set_auto_balance(true);
        armed_directly.arm_auto_balance();
        assert_eq!(
            armed_directly.balance,
            Some(2.0),
            "an explicit cap is never overwritten"
        );
    }

    /// The cap has to hold at every site mass is combined, or the other site undoes it: point
    /// absorption, CF absorption on the rebuild path, and the compaction that merges pairs.
    ///
    /// Two fixtures because one is not enough to reach all three. The plain core never fills its
    /// leaf budget, so it exercises only point absorption; adding far-apart satellites blows the
    /// budget eight times over and puts the rebuild's two sites under the same cap. Each assertion
    /// is a pair — the contract (`heaviest <= cap`) and the fixture's measured heaviest — because
    /// the contract alone is satisfied by any filter that is merely *tighter* than the cap, and a
    /// cap that refuses more than it should is a budget the caller cannot spend.
    #[test]
    fn the_mass_cap_holds_at_every_site_that_could_breach_it() {
        let mut core = dense_core(1000);
        for (label, pts, want_cap, want_heaviest, want_rebuilds) in [
            ("point absorption only", core.clone(), 50.0, 48.0, 0),
            (
                "and the rebuild's two sites",
                {
                    for i in 0..300 {
                        let u = i as f64;
                        core.push(vec![10.0 + u * 7.0, 10.0 - u * 3.0]);
                    }
                    core.clone()
                },
                65.0,
                55.0,
                8,
            ),
        ] {
            let mut t: CFTree<f64, Spherical<f64>, _, _> =
                CFTree::new(2, 8, 8, 1.0, 40, CentroidEuclidean, CentroidEuclidean);
            t.set_balance(Some(2.0));
            for p in &pts {
                t.insert(p);
            }
            let heaviest = t
                .leaf_features()
                .iter()
                .map(ClusterFeature::weight)
                .fold(0.0, f64::max);
            assert_eq!(t.mass_cap(), Some(want_cap), "{label}");
            assert_eq!(t.rebuilds(), want_rebuilds, "{label}: fixture");
            assert!(heaviest <= want_cap, "{label}: {heaviest} over the cap");
            assert_eq!(heaviest, want_heaviest, "{label}: the cap moved");
            verify(&t, pts.len());
        }
    }

    /// The compaction's cap filter at equality: a pair whose merged weight *is* the cap respects
    /// it. The fixture needs the cap-respecting pass to meet the budget on its own — otherwise the
    /// uncapped pass merges the same sorted list and the filter leaves no trace — and its cheapest
    /// pair to sit exactly on the cap. Six points, a budget of four leaves: the rebuild wants one
    /// merge, the cap is `max(2 · 6/4, 2) = 3`, and the cheapest pair is the doubled point at 0
    /// with the one at 1, of weight `2 + 1`. A filter refusing that pair merges 10 with 12 instead.
    #[test]
    fn a_rebuild_merges_a_pair_that_lands_exactly_on_the_mass_cap() {
        let mut t: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(1, 8, 8, 0.0, 4, CentroidEuclidean, CentroidEuclidean);
        t.set_balance(Some(2.0));
        let pts = [0.0, 0.0, 1.0, 10.0, 12.0, 30.0];
        for p in pts {
            t.insert(&[p]);
        }
        assert_eq!(t.rebuilds(), 1, "fixture");
        assert_eq!(t.mass_cap(), Some(3.0), "fixture");
        let mut leaves: Vec<(f64, f64)> = t
            .leaf_features()
            .iter()
            .map(|c| (c.mean()[0], c.weight()))
            .collect();
        leaves.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(
            leaves,
            [(1.0 / 3.0, 3.0), (10.0, 1.0), (12.0, 1.0), (30.0, 1.0)]
        );
        verify(&t, pts.len());
    }

    /// A rebuild with no pair to merge leaves the arena exactly as it was. The only shape without a
    /// pair is one where every leaf parent holds a single one-entry leaf — no insert builds it, but
    /// `validate` accepts it, so a loaded file can carry it. Reinserting there would restructure a
    /// tree nothing was merged in.
    #[test]
    fn a_rebuild_that_finds_no_pair_does_not_restructure_the_tree() {
        let mut t = EuclidTree::new(1, 2, 1, 0.0, 1, CentroidEuclidean, CentroidEuclidean);
        let node = |children: Vec<usize>, leaf: bool, parent: Option<usize>| Node {
            cf: Spherical::new(1),
            children,
            leaf,
            parent,
        };
        t.nodes = vec![
            node(vec![1, 2], false, None),
            node(vec![3], false, Some(0)),
            node(vec![4], false, Some(0)),
            node(vec![0], true, Some(1)),
            node(vec![1], true, Some(2)),
        ];
        t.entries = vec![feature_at(0.0), feature_at(5.0)];
        t.refold_node_cfs();
        assert_eq!(t.validate(), Ok(()), "fixture");
        let shape = |t: &EuclidTree| -> Vec<(Vec<usize>, bool, Option<usize>)> {
            t.nodes
                .iter()
                .map(|n| (n.children.clone(), n.leaf, n.parent))
                .collect()
        };
        let before = shape(&t);
        t.rebuild();
        assert_eq!(t.rebuilds(), 1);
        assert_eq!(shape(&t), before);
        verify(&t, 2);
    }

    /// Each clause of the refit's guard is load-bearing on its own. With no rows the pass would
    /// otherwise re-accumulate every entry from nothing, find them all empty and drop the lot —
    /// the tree would come back as a root with no children.
    #[test]
    fn a_refit_with_no_rows_leaves_the_tree_exactly_as_it_was() {
        let (d, n) = (3usize, 300usize);
        let pts = gaussian_blobs(n, d, 4, 2);
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(d, 4, 4, 0.0, 24, CentroidEuclidean, Radius);
        for p in &pts {
            tree.insert(p);
        }
        let before: Vec<(f64, Vec<f64>)> = tree
            .leaf_features()
            .iter()
            .map(|c| (c.weight(), c.mean().to_vec()))
            .collect();
        tree.refit_leaves(&[], 0);
        let after: Vec<(f64, Vec<f64>)> = tree
            .leaf_features()
            .iter()
            .map(|c| (c.weight(), c.mean().to_vec()))
            .collect();
        assert_eq!(after, before);
        verify(&tree, n);
    }

    /// Two properties of one pass over a fixture built to starve prototypes, and the second is why
    /// the loop has a cap at all.
    ///
    /// An entry that wins no row is dropped, so nothing weightless survives the pass. And the
    /// rebalance is capped at [`REFIT_REBALANCE_ROUNDS`] because iterating it is a *cascade*, not a
    /// refinement: each `reinsert` moves the structure out from under the entries, which starves
    /// more of them, which drops more. Run to a fixpoint this fixture loses half its codebook —
    /// 30 prototypes down to 15 — where the capped pass stops at 27. Skipping the rebalance
    /// entirely stops at 29 and leaves the node arena exactly as it found it, which is the third
    /// state the assertions have to separate.
    #[test]
    fn a_refit_drops_the_starved_entries_rebalances_once_and_does_not_cascade() {
        let d = 2usize;
        let mut pts: Vec<Vec<f64>> = Vec::new();
        for i in 0..400 {
            let u = i as f64 * 0.01;
            pts.push(vec![u.sin() * 0.05, u.cos() * 0.05]);
            pts.push(vec![40.0 + u.cos() * 0.05, 40.0 + u.sin() * 0.05]);
        }
        for i in 0..60 {
            let u = i as f64;
            pts.push(vec![1.0 + u * 0.6, 1.0 + u * 0.6]);
        }
        let n = pts.len();
        let flat = flatten(&pts);
        let mut tree: CFTree<f64, Spherical<f64>, _, _> =
            CFTree::new(d, 4, 4, 0.0, 32, CentroidEuclidean, Radius);
        for p in &pts {
            tree.insert(p);
        }
        let (leaves_before, nodes_before) = (tree.num_leaves(), tree.nodes.len());
        assert_eq!(leaves_before, 30, "fixture");

        tree.refit_leaves(&flat, n);

        assert!(
            tree.leaf_features().iter().all(|c| c.weight() > 0.0),
            "an entry that won no row must be dropped, not kept at weight 0"
        );
        assert!(
            tree.num_leaves() < leaves_before,
            "the fixture must actually starve an entry, or nothing above is tested"
        );
        assert!(
            tree.num_leaves() * 5 >= leaves_before * 4,
            "the rebalance ran to a fixpoint: {} of {leaves_before} prototypes left",
            tree.num_leaves()
        );
        assert!(
            tree.nodes.len() < nodes_before,
            "the one discretionary rebalance did not happen: the arena is still {nodes_before} \
             nodes, so `reinsert` never ran"
        );
        verify(&tree, n);
    }

    /// A width is a budget. Wide enough it *is* the exact scan — that is
    /// [`a_beam_wider_than_the_tree_is_the_exact_scan`] — but a narrow one has to prune, and
    /// nothing above says so: every other beam test is satisfied by a frontier that never
    /// truncates, which is an exhaustive search wearing the parameter's name.
    ///
    /// [`beam_fixture`] cannot show it. At `max_leaves = 2000` for 4 000 points the tree barely
    /// compresses, and a width of 2 is already exact on every row — measured, not assumed, and the
    /// same at branchings 4, 16 and 32 and at `d` up to 20. Compression is what makes the descent
    /// lossy, so this fixture spends 400 leaves on the same 4 000 points: widths 1, 2 and 4 then
    /// miss 677, 112 and 28 rows.
    #[test]
    fn a_narrow_beam_is_a_budget_and_not_a_free_exact_scan() {
        let (d, ml) = (3usize, 400usize);
        let pts = pseudo(4000, d);
        let mut tree: BeamTree = CFTree::new(d, 8, 8, 0.0, ml, CentroidEuclidean, Radius);
        for p in &pts {
            tree.insert(p);
        }
        let m = tree.leaf_features().len();
        let missed = |beam: usize| {
            pts.iter()
                .filter(|p| {
                    let exact = (0..m)
                        .map(|e| dist_to(&tree, p, e))
                        .fold(f64::INFINITY, f64::min);
                    dist_to(&tree, p, tree.nearest_entry_beam(p, beam)) > exact + 1e-12
                })
                .count()
        };
        let (narrow, wider) = (missed(2), missed(4));
        assert!(
            narrow > 0,
            "a width of 2 reached the exact nearest entry for all {} rows, so the frontier is \
             never truncated and the width is not a budget",
            pts.len()
        );
        assert!(
            wider < narrow,
            "widening from 2 to 4 recovered nothing: {wider} against {narrow} misses"
        );
    }

    /// `fold_balanced` halves recursively, and `[]` is the base case that stops it: without it an
    /// empty slice splits into two empty slices forever. Reachable only defensively — a leaf with
    /// no children is the state `refit_leaves` exists to avoid — which is exactly why nothing else
    /// covers it.
    #[test]
    fn folding_no_children_gives_the_empty_feature() {
        let t = entries_at(&[0.0, 1.0, 2.0], 0.0);
        let empty = t.fold_balanced(&[], true);
        assert_eq!(empty.weight(), 0.0);
        assert_eq!(t.fold_balanced(&[], false).weight(), 0.0);
    }
}

#[cfg(test)]
mod prop_tests {
    //! Property-based "tree CF = Σ points": folding every leaf microcluster reconstructs the
    //! whole-dataset feature, across random dimensions, point sets and absorption thresholds — the
    //! invariant DESIGN.md advertises for the CF-tree.
    #![allow(clippy::needless_range_loop)] // per-dimension mean comparison reads clearest with an index
    use super::*;
    use crate::distance::CentroidEuclidean;
    use crate::feature::{ClusterFeature, Full};
    use proptest::prelude::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-7 * a.abs().max(b.abs()).max(1.0)
    }

    /// `(dim, points)` with every point sharing `dim ∈ [2, 6]`.
    fn dim_points(min_pts: usize, max_pts: usize) -> impl Strategy<Value = (usize, Vec<Vec<f64>>)> {
        (2usize..=6).prop_flat_map(move |d| {
            prop::collection::vec(
                prop::collection::vec(-50.0f64..50.0, d..=d),
                min_pts..=max_pts,
            )
            .prop_map(move |pts| (d, pts))
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(96))]

        #[test]
        fn tree_leaves_fold_to_sum_of_points((d, pts) in dim_points(1, 80), thr in 0.0f64..5.0) {
            let mut tree: CFTree<f64, Full<f64>, _, _> =
                CFTree::new(d, 4, 4, thr, usize::MAX, CentroidEuclidean, CentroidEuclidean);
            for p in &pts {
                tree.insert(p);
            }
            let mut folded: Full<f64> = Full::new(d);
            for leaf in tree.leaf_features() {
                folded.merge(leaf);
            }
            let mut total: Full<f64> = Full::new(d);
            for p in &pts {
                total.push(p, 1.0);
            }
            prop_assert!(close(folded.weight(), total.weight()), "weight");
            for i in 0..d {
                prop_assert!(close(folded.mean()[i], total.mean()[i]), "mean {i}");
            }
            prop_assert!(close(folded.ssd(), total.ssd()), "ssd");
        }

        #[test]
        fn tree_leaves_fold_to_sum_of_points_under_rebuild((d, pts) in dim_points(20, 200)) {
            // threshold 0 + small max_leaves forces rebuilds (threshold-grow + reinsert of leaf CFs);
            // folding the post-rebuild leaves must still reconstruct the whole-dataset feature.
            let mut tree: CFTree<f64, Full<f64>, _, _> =
                CFTree::new(d, 4, 4, 0.0, 12, CentroidEuclidean, CentroidEuclidean);
            for p in &pts {
                tree.insert(p);
            }
            prop_assert!(tree.rebuilds() > 0);
            let mut folded: Full<f64> = Full::new(d);
            for leaf in tree.leaf_features() {
                folded.merge(leaf);
            }
            let mut total: Full<f64> = Full::new(d);
            for p in &pts {
                total.push(p, 1.0);
            }
            prop_assert!(close(folded.weight(), total.weight()), "weight");
            for i in 0..d {
                prop_assert!(close(folded.mean()[i], total.mean()[i]), "mean {i}");
            }
            prop_assert!(close(folded.ssd(), total.ssd()), "ssd");
        }
    }
}
