//! Windowed queries over a stream: what subtracting two cluster features actually costs, and the
//! frame index that avoids paying it.
//!
//! CluStream (Aggarwal et al., VLDB 2003) answers "cluster the window `[t₀, t₁]`" by keeping
//! snapshots of the whole micro-cluster set at pyramidally spaced times and **subtracting** the
//! snapshot at `t₀` from the one at `t₁`. Cluster-feature additivity makes that exact in real
//! arithmetic. It is not exact in floating point, and subtraction is the one CF operation BETULA's
//! stable form does not protect — the whole point of carrying `(n, μ, S)` instead of
//! `(n, Σx, Σx²)` is to never form a difference of two nearly equal large quantities, and an
//! inverse merge forms exactly that, one level up.
//!
//! ## What the subtraction costs, precisely
//!
//! Inverting the Chan merge `S_AB = S_A + S_B + (n_A n_B/n_AB)‖μ_A − μ_B‖²` gives
//!
//! ```text
//! n_B = n_AB − n_A
//! μ_B = (n_AB·μ_AB − n_A·μ_A) / n_B
//! S_B = S_AB − S_A − (n_A n_B / n_AB)·‖μ_A − μ_B‖²
//! ```
//!
//! and both lines are cancellations. The numerator of `μ_B` has absolute error about
//! `u·n_AB·‖μ‖`, so `μ_B` carries relative error about `u·(n_AB/n_B)`. The `S_B` line has absolute
//! error about `u·S_AB`, so its relative error is about `u·(S_AB/S_B)`. Writing `u` for the unit
//! roundoff, a query loses roughly
//!
//! ```text
//! log₁₀( max( n_AB/n_B ,  S_AB/S_B ) )
//! ```
//!
//! decimal digits. **These two ratios are not interchangeable, and the second is the one that
//! bites.** On a stationary stream `S` grows with `n` and they agree. Under drift `S_AB` picks up
//! the between-window displacement term, which has nothing to do with either window's internal
//! spread, and `S_AB/S_B` runs away while `n_AB/n_B` stays small — so a guard written on the point
//! counts passes cleanly on exactly the streams a window query was asked about in the first place.
//! [`Moments::checked_subtract`] therefore conditions on both, a posteriori, and returns a
//! [`SubtractError`] rather than a number with no digits in it.
//!
//! A Cholesky downdate — the usual answer for a sliding-window covariance — is worth naming so it
//! can be ruled out here: it restores the *definiteness* the cancellation destroys, which for the
//! full-covariance feature is a real and separate problem, but it cannot restore digits that were
//! never stored. It fixes a symptom of this, not this.
//!
//! ## The index that does not subtract
//!
//! [`WindowIndex`] stores micro-clusters **per frame** rather than cumulatively, so a window is a
//! *sum* of frames and every combination is the stable Chan merge. The trade is explicit and goes
//! the other way from CluStream's: exact in real arithmetic is given up (a window can only be
//! resolved to the frame boundary) in exchange for an answer that is sound in floating point at
//! every ratio. As capacity is reached, the adjacent pair narrowest relative to its age is merged, so
//! a boundary at age `A` is resolved to within `ε·A` with `ε = H^(1/⌊capacity/2⌋) − 1` over a history
//! of `H` frame widths: resolution coarsens with age, obtained by merging rather than by differencing.

use crate::clustering::{KMeans, kmeans};
use crate::distance::CentroidEuclidean;
use crate::feature::ClusterFeature;
use crate::kernels::sq_euclidean;
use crate::tree::CFTree;
use crate::types::{Real, ShapeError};

/// Time support of a summary: the same `(weight, mean, ssd)` contract the spatial feature uses,
/// applied to timestamps, so a windowed summary can say *when* it is from.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
pub struct TimeSpan {
    /// Total mass of the timestamps folded in.
    pub weight: f64,
    /// Mass-weighted mean timestamp.
    pub mean: f64,
    /// `Σ w (t − mean)²`.
    pub ssd: f64,
    /// Earliest timestamp seen; `+∞` while empty.
    pub min: f64,
    /// Latest timestamp seen; `−∞` while empty.
    pub max: f64,
}

impl Default for TimeSpan {
    fn default() -> Self {
        Self::new()
    }
}

impl TimeSpan {
    /// Empty span.
    pub fn new() -> Self {
        TimeSpan {
            weight: 0.0,
            mean: 0.0,
            ssd: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Fold in one timestamp at weight `w` (weighted Welford).
    pub fn push(&mut self, t: f64, w: f64) {
        if w <= 0.0 {
            return;
        }
        let total = self.weight + w;
        let delta = t - self.mean;
        self.mean += delta * w / total;
        self.ssd += delta * (t - self.mean) * w;
        self.weight = total;
        self.min = self.min.min(t);
        self.max = self.max.max(t);
    }

    /// Absorb another span (Chan parallel update).
    pub fn merge(&mut self, other: &Self) {
        if other.weight <= 0.0 {
            return;
        }
        if self.weight <= 0.0 {
            *self = *other;
            return;
        }
        let total = self.weight + other.weight;
        let delta = other.mean - self.mean;
        self.ssd += other.ssd + delta * delta * self.weight * other.weight / total;
        self.mean += delta * other.weight / total;
        self.weight = total;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    /// Does this span reach into `[t0, t1]` at all?
    pub fn overlaps(&self, t0: f64, t1: f64) -> bool {
        self.weight > 0.0 && self.max >= t0 && self.min <= t1
    }
}

/// Why an inverse merge declined to produce a number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SubtractError {
    /// The part is at least as heavy as the whole, so the remainder has no mass.
    EmptyRemainder,
    /// The recovered scatter came out negative — cancellation caught in the act, no estimate
    /// needed: the answer is not merely inaccurate, it is outside the range of the quantity.
    NegativeScatter,
    /// The remainder is representable but has fewer than the requested significant decimal digits.
    IllConditioned {
        /// `max(n_AB/n_B, S_AB/S_B)`, evaluated on the computed remainder.
        condition: f64,
        /// `−log₁₀(u · condition)` — decimal digits expected to survive.
        digits: f64,
    },
}

/// The stable triple a windowed query manipulates: mass, centroid, total scatter.
///
/// Deliberately not a [`ClusterFeature`]. An inverse merge is only well defined for the scalar
/// scatter — recovering a *matrix* second moment needs the matching matrix downdate, and pretending
/// the two are the same operation is how a diagonal or full feature would silently lose its
/// off-diagonal structure through a window query.
#[derive(Clone, Debug, PartialEq)]
pub struct Moments<R> {
    /// Total mass `n`.
    pub weight: R,
    /// Mass-weighted centroid `μ`.
    pub mean: Vec<R>,
    /// Total scatter `S = Σ w‖x − μ‖²`.
    pub ssd: R,
}

impl<R: Real> Moments<R> {
    /// Read the triple off any cluster feature.
    pub fn from_feature<C: ClusterFeature<R>>(cf: &C) -> Self {
        Moments {
            weight: cf.weight(),
            mean: cf.mean().to_vec(),
            ssd: cf.ssd(),
        }
    }

    /// Absorb another summary (Chan parallel update; the stable direction).
    pub fn merge(&mut self, other: &Self) {
        if other.weight <= R::zero() {
            return;
        }
        if self.weight <= R::zero() {
            *self = other.clone();
            return;
        }
        let total = self.weight + other.weight;
        let d2 = sq_euclidean(&self.mean, &other.mean);
        self.ssd = self.ssd + other.ssd + d2 * self.weight * other.weight / total;
        let share = other.weight / total;
        for (m, &o) in self.mean.iter_mut().zip(&other.mean) {
            *m = *m + (o - *m) * share;
        }
        self.weight = total;
    }

    /// Recover `B` from `AB` and `A`, or say why the result would carry no information.
    ///
    /// `min_digits` is the number of significant decimal digits the caller needs in the answer;
    /// the conditioning estimate is a posteriori, computed on the remainder that came out, because
    /// `S_AB/S_B` cannot be known before `S_B` is. See the module docs for why the point-count
    /// ratio alone is not a sufficient guard.
    pub fn checked_subtract(&self, part: &Self, min_digits: f64) -> Result<Self, SubtractError> {
        let w = self.weight - part.weight;
        if w <= R::zero() {
            return Err(SubtractError::EmptyRemainder);
        }
        let mut mean = vec![R::zero(); self.mean.len()];
        for ((m, &ab), &a) in mean.iter_mut().zip(&self.mean).zip(&part.mean) {
            *m = (ab * self.weight - a * part.weight) / w;
        }
        let d2 = sq_euclidean(&part.mean, &mean);
        let ssd = self.ssd - part.ssd - d2 * part.weight * w / self.weight;
        if ssd < R::zero() {
            return Err(SubtractError::NegativeScatter);
        }
        let mass_ratio = (self.weight / w).to_f64().unwrap_or(f64::INFINITY);
        let scatter_ratio = if ssd > R::zero() {
            (self.ssd / ssd).to_f64().unwrap_or(f64::INFINITY)
        } else {
            f64::INFINITY
        };
        let condition = mass_ratio.max(scatter_ratio).max(1.0);
        let unit = R::epsilon().to_f64().unwrap_or(f64::EPSILON) * 0.5;
        let digits = -(unit * condition).log10();
        if digits < min_digits {
            return Err(SubtractError::IllConditioned { condition, digits });
        }
        Ok(Moments {
            weight: w,
            mean,
            ssd,
        })
    }
}

/// One closed frame: the micro-clusters summarising it, and when it was.
#[derive(Clone, Debug)]
pub struct Frame<C> {
    /// Time support of the points folded into `micros`.
    pub span: TimeSpan,
    /// Micro-clusters over this frame alone — never cumulative, so combining frames is a merge.
    pub micros: Vec<C>,
}

/// A frame index answering window queries by summation.
///
/// Newest frames sit at the end. When the frame count exceeds `capacity`, one adjacent pair is
/// merged: the pair whose merged extent `W` is smallest relative to its age `A`, the time from the
/// pair's newer edge to the newest frame's. The newest frame is never merged, and a tie goes to the
/// older pair. After every push each merged frame therefore satisfies
///
/// ```text
/// W ≤ ε·A,   ε = H^(1/⌊capacity/2⌋) − 1,
/// ```
///
/// where `H` is the indexed history in units of the second-newest frame's age at the merge (one
/// frame width on [`WindowStream`]'s grid). Before a merge there are `capacity + 1` frames; if every
/// allowed pair had `W/A > ε`, the ages of every second frame would grow by more than `1 + ε` per
/// step, and the history would exceed `(1 + ε)^⌊capacity/2⌋`. The bound is tight. So a window
/// boundary at age `A` is resolved to within `max(frame width, ε·A)`: resolution coarsens with age
/// and never with recency, reached by merging instead of by differencing.
pub struct WindowIndex<R: Real, C: ClusterFeature<R>> {
    frames: Vec<Frame<C>>,
    /// The time interval each frame stands for, parallel to `frames`: the data span for
    /// [`push_frame`](Self::push_frame), the grid cells for [`WindowStream`]. `W` and `A` are read
    /// off these, so the stream's bound is in frame widths, not in where its points happened to fall.
    extents: Vec<(f64, f64)>,
    capacity: usize,
    max_micros: usize,
    seed: u64,
    _marker: std::marker::PhantomData<R>,
}

impl<R: Real, C: ClusterFeature<R>> WindowIndex<R, C> {
    /// `capacity` frames retained; a frame carrying more than `max_micros` micro-clusters after a
    /// merge is compacted back down to that many. Both are clamped to at least 1.
    pub fn new(capacity: usize, max_micros: usize, seed: u64) -> Self {
        WindowIndex {
            frames: Vec::new(),
            extents: Vec::new(),
            capacity: capacity.max(1),
            max_micros: max_micros.max(1),
            seed,
            _marker: std::marker::PhantomData,
        }
    }

    /// Frames currently retained, oldest first.
    pub fn frames(&self) -> &[Frame<C>] {
        &self.frames
    }

    /// Close a frame. `micros` is that frame's own summary — typically a CF-tree's leaves,
    /// harvested and the tree reset.
    pub fn push_frame(&mut self, span: TimeSpan, micros: Vec<C>) {
        self.push_frame_over(span, micros, (span.min, span.max));
    }

    /// [`push_frame`](Self::push_frame) with the interval the frame stands for given explicitly.
    pub(crate) fn push_frame_over(&mut self, span: TimeSpan, micros: Vec<C>, extent: (f64, f64)) {
        self.frames.push(Frame { span, micros });
        self.extents.push(extent);
        while self.frames.len() > self.capacity && self.frames.len() >= 2 {
            let i = self.pair_to_merge();
            let newer = self.frames.remove(i + 1);
            let (lo, hi) = self.extents.remove(i + 1);
            let older = &mut self.frames[i];
            older.span.merge(&newer.span);
            let mut micros = std::mem::take(&mut older.micros);
            micros.extend(newer.micros);
            older.micros = compact(micros, self.max_micros, self.seed);
            let e = &mut self.extents[i];
            *e = (e.0.min(lo), e.1.max(hi));
        }
    }

    /// The `i` of the adjacent pair `(i, i + 1)` with the smallest `W/A`, never touching the newest
    /// frame; ties go to the older pair. A pair with no positive age (overlapping or out-of-order
    /// extents) is not a candidate, and with no candidate at all the oldest pair is merged.
    fn pair_to_merge(&self) -> usize {
        let n = self.extents.len();
        let now = self.extents[n - 1].1;
        let mut best = 0;
        let mut best_ratio: Option<(f64, f64)> = None;
        for i in 0..n.saturating_sub(2) {
            let width = self.extents[i + 1].1 - self.extents[i].0;
            let age = now - self.extents[i + 1].1;
            if age.is_nan() || age <= 0.0 {
                continue;
            }
            // `width/age < bw/ba`, cross-multiplied: both ages are positive.
            if best_ratio.is_none_or(|(bw, ba)| width * ba < bw * age) {
                best = i;
                best_ratio = Some((width, age));
            }
        }
        best
    }

    /// Every micro-cluster from a frame reaching into `[t0, t1]`.
    ///
    /// Frame-granular, and says so: a frame straddling `t0` contributes whole. That is the price of
    /// never subtracting, and it is bounded by the straddling frame's width — at most
    /// `max(frame width, ε·A)` at age `A` (see [`WindowIndex`]) — rather than by a condition number.
    pub fn window(&self, t0: f64, t1: f64) -> Vec<C> {
        let mut out = Vec::new();
        for f in &self.frames {
            if f.span.overlaps(t0, t1) {
                out.extend(f.micros.iter().cloned());
            }
        }
        out
    }

    /// Combined `(weight, mean, ssd)` of the window — the quantity CluStream would have reached by
    /// subtracting two snapshots, reached here by merging frames instead.
    pub fn window_moments(&self, t0: f64, t1: f64, dim: usize) -> Moments<R> {
        let mut acc = Moments {
            weight: R::zero(),
            mean: vec![R::zero(); dim],
            ssd: R::zero(),
        };
        for f in &self.frames {
            if !f.span.overlaps(t0, t1) {
                continue;
            }
            for cf in &f.micros {
                acc.merge(&Moments::from_feature(cf));
            }
        }
        acc
    }

    /// Cluster the window into `k` groups. `None` when the window holds fewer than `k`
    /// micro-clusters, which is a question the summary cannot answer rather than one to guess at.
    pub fn cluster_window(&self, t0: f64, t1: f64, k: usize, max_iter: usize) -> Option<KMeans<R>> {
        let micros = self.window(t0, t1);
        if k == 0 || micros.len() < k {
            return None;
        }
        Some(kmeans(&micros, k, max_iter, 3, self.seed))
    }
}

/// Reduce a micro-cluster list to at most `target` entries by clustering it and merging within
/// group. Every merge is the exact CF update, so total mass and total scatter are preserved to
/// floating-point noise — this coarsens resolution, it does not discard mass.
fn compact<R: Real, C: ClusterFeature<R>>(micros: Vec<C>, target: usize, seed: u64) -> Vec<C> {
    if micros.len() <= target {
        return micros;
    }
    let km = kmeans(&micros, target, 50, 1, seed);
    let mut groups: Vec<Option<C>> = vec![None; target];
    for (cf, &l) in micros.iter().zip(&km.labels) {
        match &mut groups[l] {
            Some(acc) => acc.merge(cf),
            slot => *slot = Some(cf.clone()),
        }
    }
    groups.into_iter().flatten().collect()
}

/// A CF-tree over the open frame, plus the index of the frames already closed.
///
/// This is the CluStream-class head: `insert` streams points with timestamps, frames close on the
/// clock rather than on the point count, and `cluster_window` answers the query. It never
/// subtracts — see the module docs for the measurement that rules that out — so it trades exactness
/// in real arithmetic for an answer whose accuracy does not depend on how the stream drifted.
///
/// Routing and absorption are fixed to `D0` (centroid Euclidean), like the other streaming
/// clusterers in [`crate::stream`]: a window query is a summary question, and letting the routing
/// distance vary across frames would make frames from different eras incomparable.
pub struct WindowStream<R: Real, C: ClusterFeature<R>> {
    tree: CFTree<R, C, CentroidEuclidean, CentroidEuclidean>,
    dim: usize,
    branching: usize,
    leaf_cap: usize,
    threshold: R,
    max_leaves: usize,
    frame_width: f64,
    frame_end: Option<f64>,
    open: TimeSpan,
    index: WindowIndex<R, C>,
}

impl<R: Real, C: ClusterFeature<R>> WindowStream<R, C> {
    /// `frame_width` is in stream-time units and sets the resolution a window can be asked at;
    /// `capacity` frames are retained before an adjacent pair is merged (see [`WindowIndex`] for which
    /// pair, and the resolution that leaves at each age). The tree parameters are the
    /// usual ones and apply to each frame independently.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        branching: usize,
        leaf_cap: usize,
        threshold: R,
        max_leaves: usize,
        frame_width: f64,
        capacity: usize,
        max_micros: usize,
        seed: u64,
    ) -> Self {
        WindowStream {
            tree: CFTree::new(
                dim,
                branching,
                leaf_cap,
                threshold,
                max_leaves,
                CentroidEuclidean,
                CentroidEuclidean,
            ),
            dim,
            branching,
            leaf_cap,
            threshold,
            max_leaves,
            frame_width: if frame_width > 0.0 { frame_width } else { 1.0 },
            frame_end: None,
            open: TimeSpan::new(),
            index: WindowIndex::new(capacity, max_micros, seed),
        }
    }

    /// Stream one point stamped at `t`. Timestamps are expected non-decreasing; an out-of-order
    /// point lands in the open frame rather than being rejected, which keeps a late arrival in the
    /// summary at the cost of widening that frame's span — the span records it, so a query can see
    /// what happened.
    pub fn try_insert(&mut self, x: &[R], t: f64) -> Result<(), ShapeError> {
        ShapeError::check(self.dim, x.len())?;
        self.insert(x, t);
        Ok(())
    }

    /// The same, trusting the caller for the point's length (see [`crate::tree::CFTree::insert`]).
    pub(crate) fn insert(&mut self, x: &[R], t: f64) {
        match self.frame_end {
            None => self.frame_end = Some(t + self.frame_width),
            Some(end) if t >= end => {
                self.close_frame();
                // Snap forward by whole widths so frame boundaries stay on the same grid across a
                // gap in the stream, without pushing an empty frame for every width in the gap. The
                // width count is computed, not walked: a walk cost one step per width, so a gap of
                // 1e13 widths did not return.
                let w = self.frame_width;
                let mut next = end + ((t - end) / w).floor().max(0.0) * w + w;
                // The product rounds once; a boundary within an ulp of `t` can land a width off.
                if next <= t {
                    next += w;
                } else if next - w > t {
                    next -= w;
                }
                self.frame_end = Some(next);
            }
            Some(_) => {}
        }
        self.tree.insert(x);
        self.open.push(t, 1.0);
    }

    /// Close the open frame into the index. A no-op when nothing has been inserted since the last
    /// close, so a gap in the stream costs no empty frames.
    pub fn close_frame(&mut self) {
        if self.tree.num_leaves() == 0 {
            return;
        }
        let micros = self.tree.leaf_features().to_vec();
        // The frame stands for its grid cell, `[end − width, end)`, not for where its points fell.
        let end = self.frame_end.unwrap_or(self.open.max);
        self.index
            .push_frame_over(self.open, micros, (end - self.frame_width, end));
        self.tree = CFTree::new(
            self.dim,
            self.branching,
            self.leaf_cap,
            self.threshold,
            self.max_leaves,
            CentroidEuclidean,
            CentroidEuclidean,
        );
        self.open = TimeSpan::new();
    }

    /// Point dimensionality.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Micro-clusters from every closed frame reaching into `[t0, t1]`.
    pub fn window(&self, t0: f64, t1: f64) -> Vec<C> {
        self.index.window(t0, t1)
    }

    /// Frames closed so far, oldest first. The open frame is not among them.
    pub fn frames(&self) -> &[Frame<C>] {
        self.index.frames()
    }

    /// Time support of the frame currently being filled.
    pub fn open_span(&self) -> TimeSpan {
        self.open
    }

    /// Combined moments of the closed frames reaching into `[t0, t1]`.
    pub fn window_moments(&self, t0: f64, t1: f64) -> Moments<R> {
        self.index.window_moments(t0, t1, self.dim)
    }

    /// Cluster the window into `k` groups; `None` when it holds fewer than `k` micro-clusters.
    pub fn cluster_window(&self, t0: f64, t1: f64, k: usize, max_iter: usize) -> Option<KMeans<R>> {
        self.index.cluster_window(t0, t1, k, max_iter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clustering::rng::SplitMix64;
    use crate::feature::Spherical;

    fn cf<R: Real>(points: &[[f64; 2]]) -> Spherical<R> {
        let mut c = Spherical::new(2);
        for p in points {
            let row: Vec<R> = p.iter().map(|&v| R::from_f64(v).unwrap()).collect();
            c.push(&row, R::one());
        }
        c
    }

    fn cloud<R: Real>(rng: &mut SplitMix64, n: usize, cx: f64, cy: f64, s: f64) -> Spherical<R> {
        let pts: Vec<[f64; 2]> = (0..n)
            .map(|_| [cx + s * rng.gauss(), cy + s * rng.gauss()])
            .collect();
        cf(&pts)
    }

    // ───────────────────────────── the subtraction and its conditioning ─────────────────────────

    #[test]
    fn merge_then_subtract_round_trips_where_the_parts_are_comparable() {
        let mut rng = SplitMix64::new(1);
        let a = Moments::from_feature(&cloud::<f64>(&mut rng, 400, 0.0, 0.0, 1.0));
        let b = Moments::from_feature(&cloud::<f64>(&mut rng, 400, 1.0, 0.5, 1.0));
        let mut ab = a.clone();
        ab.merge(&b);
        let got = ab.checked_subtract(&a, 8.0).expect("well conditioned");
        assert!((got.weight - b.weight).abs() < 1e-9);
        assert!((got.ssd - b.ssd).abs() < 1e-9 * b.ssd);
        for (g, w) in got.mean.iter().zip(&b.mean) {
            assert!((g - w).abs() < 1e-9);
        }
    }

    #[test]
    fn the_scatter_ratio_not_the_mass_ratio_is_the_condition_number() {
        // A drifting stream in miniature: two halves of equal mass, one tight, sitting far apart.
        // The mass ratio is 2 -- a guard written on point counts sees nothing at all -- while the
        // displacement term makes S_AB enormous next to the tight half's own S_B.
        let mut rng = SplitMix64::new(2);
        let a = Moments::from_feature(&cloud::<f64>(&mut rng, 500, 0.0, 0.0, 1.0));
        let b = Moments::from_feature(&cloud::<f64>(&mut rng, 500, 1.0e6, 0.0, 1.0e-4));
        let mut ab = a.clone();
        ab.merge(&b);

        let mass_ratio = ab.weight / (ab.weight - a.weight);
        assert!((mass_ratio - 2.0).abs() < 1e-9, "mass ratio {mass_ratio}");

        let err = ab.checked_subtract(&a, 15.0).unwrap_err();
        let SubtractError::IllConditioned { condition, digits } = err else {
            panic!("expected an ill-conditioned verdict, got {err:?}");
        };
        assert!(
            condition > 1e8 * mass_ratio,
            "condition {condition} tracked the mass ratio, not the scatter"
        );
        // And the verdict is not merely pessimistic: the answer really has lost those digits.
        let got = ab.checked_subtract(&a, 0.0).expect("representable");
        let rel = (got.ssd - b.ssd).abs() / b.ssd;
        assert!(
            rel > 1e-6,
            "relative error {rel} — the fixture is not ill-conditioned after all"
        );
        assert!(digits < 8.0, "{digits} digits claimed to survive");
    }

    #[test]
    fn the_same_window_survives_in_f64_and_does_not_in_f32() {
        // The point-count ratio is identical in both; only the unit roundoff differs, so this
        // isolates precision from conditioning.
        let mut rng = SplitMix64::new(3);
        let big: Spherical<f64> = cloud(&mut rng, 20_000, 0.0, 0.0, 1.0);
        let small: Spherical<f64> = cloud(&mut rng, 20, 0.3, -0.2, 1.0);
        let to32 = |c: &Spherical<f64>| -> Moments<f32> {
            let mut out: Spherical<f32> = Spherical::new(2);
            let mean: Vec<f32> = c.mean().iter().map(|&v| v as f32).collect();
            out.push(&mean, c.weight() as f32);
            Moments {
                weight: c.weight() as f32,
                mean,
                ssd: c.ssd() as f32,
            }
        };
        let (a64, b64) = (Moments::from_feature(&big), Moments::from_feature(&small));
        let mut ab64 = a64.clone();
        ab64.merge(&b64);
        let (a32, b32) = (to32(&big), to32(&small));
        let mut ab32 = a32.clone();
        ab32.merge(&b32);

        assert!(ab64.checked_subtract(&a64, 6.0).is_ok());
        assert!(
            ab32.checked_subtract(&a32, 6.0).is_err(),
            "f32 claimed six digits at a condition number f64 barely covers"
        );
    }

    #[test]
    fn an_impossible_remainder_is_named_rather_than_returned() {
        let mut rng = SplitMix64::new(4);
        let a = Moments::from_feature(&cloud::<f64>(&mut rng, 100, 0.0, 0.0, 1.0));
        assert_eq!(
            a.checked_subtract(&a, 0.0).unwrap_err(),
            SubtractError::EmptyRemainder
        );
        // A "part" that was never inside the whole: the scatter identity has no solution, and the
        // arithmetic says so by going negative rather than by returning a plausible small number.
        let tight = Moments::from_feature(&cloud::<f64>(&mut rng, 50, 0.0, 0.0, 1e-9));
        let mut whole = tight.clone();
        whole.merge(&Moments::from_feature(&cloud::<f64>(
            &mut rng, 60, 0.0, 0.0, 1e-9,
        )));
        let wide = Moments::from_feature(&cloud::<f64>(&mut rng, 50, 0.0, 0.0, 5.0));
        assert_eq!(
            whole.checked_subtract(&wide, 0.0).unwrap_err(),
            SubtractError::NegativeScatter
        );
    }

    #[test]
    fn summing_frames_answers_the_window_the_subtraction_could_not() {
        // Same drifting fixture as the conditioning test, asked of the index instead. Summation has
        // no condition number to report because it never forms the difference.
        let mut rng = SplitMix64::new(2);
        let old: Spherical<f64> = cloud(&mut rng, 500, 0.0, 0.0, 1.0);
        let recent: Spherical<f64> = cloud(&mut rng, 500, 1.0e6, 0.0, 1.0e-4);
        let want = Moments::from_feature(&recent);

        let mut idx: WindowIndex<f64, Spherical<f64>> = WindowIndex::new(8, 64, 0);
        let mut s0 = TimeSpan::new();
        s0.push(0.0, 500.0);
        let mut s1 = TimeSpan::new();
        s1.push(10.0, 500.0);
        idx.push_frame(s0, vec![old]);
        idx.push_frame(s1, vec![recent]);

        let got = idx.window_moments(5.0, 20.0, 2);
        assert!((got.weight - want.weight).abs() < 1e-9);
        let rel = (got.ssd - want.ssd).abs() / want.ssd;
        assert!(rel < 1e-12, "summation lost digits too: {rel}");
    }

    // ───────────────────────────────────── the index ────────────────────────────────────────────

    #[test]
    fn a_window_takes_the_frames_that_reach_into_it_and_no_others() {
        let mut idx: WindowIndex<f64, Spherical<f64>> = WindowIndex::new(16, 32, 0);
        for t in 0..5 {
            let mut span = TimeSpan::new();
            span.push(t as f64, 10.0);
            idx.push_frame(span, vec![cf::<f64>(&[[t as f64, 0.0]])]);
        }
        assert_eq!(idx.window(1.0, 3.0).len(), 3);
        assert_eq!(idx.window(-5.0, -1.0).len(), 0);
        assert_eq!(idx.window(0.0, 100.0).len(), 5);
    }

    #[test]
    fn compaction_coarsens_the_oldest_frames_and_conserves_their_mass() {
        let mut rng = SplitMix64::new(5);
        let mut idx: WindowIndex<f64, Spherical<f64>> = WindowIndex::new(3, 4, 7);
        let mut total = 0.0;
        for t in 0..8 {
            let micros: Vec<Spherical<f64>> = (0..6)
                .map(|_| cloud(&mut rng, 5, t as f64, 0.0, 0.5))
                .collect();
            total += micros.iter().map(|c| c.weight()).sum::<f64>();
            let mut span = TimeSpan::new();
            span.push(t as f64, 30.0);
            idx.push_frame(span, micros);
        }
        assert!(idx.frames().len() <= 3);
        let kept: f64 = idx
            .frames()
            .iter()
            .flat_map(|f| f.micros.iter())
            .map(|c| c.weight())
            .sum();
        assert!((kept - total).abs() < 1e-9, "{kept} vs {total}");
        assert!(
            idx.frames()[0].micros.len() <= 4,
            "oldest frame not compacted"
        );
        // The newest frame is untouched: resolution degrades with age, never with recency.
        assert_eq!(idx.frames().last().unwrap().micros.len(), 6);
    }

    #[test]
    fn clustering_a_window_sees_only_what_is_inside_it() {
        let mut rng = SplitMix64::new(6);
        let mut idx: WindowIndex<f64, Spherical<f64>> = WindowIndex::new(16, 64, 3);
        // Frames 0-1 hold two groups; frames 2-3 hold two different ones, far away.
        for (t, centers) in [
            (0.0, [(0.0, 0.0), (10.0, 0.0)]),
            (1.0, [(0.0, 0.0), (10.0, 0.0)]),
            (2.0, [(0.0, 60.0), (10.0, 60.0)]),
            (3.0, [(0.0, 60.0), (10.0, 60.0)]),
        ] {
            let micros: Vec<Spherical<f64>> = centers
                .iter()
                .flat_map(|&(cx, cy)| (0..4).map(move |_| (cx, cy)))
                .map(|(cx, cy)| cloud(&mut rng, 20, cx, cy, 0.3))
                .collect();
            let mut span = TimeSpan::new();
            span.push(t, 160.0);
            idx.push_frame(span, micros);
        }
        let early = idx.cluster_window(0.0, 1.5, 2, 50).expect("two groups");
        for c in &early.centers {
            assert!(c[1].abs() < 5.0, "early window reached forward: {c:?}");
        }
        let late = idx.cluster_window(2.0, 3.5, 2, 50).expect("two groups");
        for c in &late.centers {
            assert!((c[1] - 60.0).abs() < 5.0, "late window reached back: {c:?}");
        }
        assert!(idx.cluster_window(0.0, 3.5, 999, 50).is_none());
        assert!(idx.cluster_window(-10.0, -5.0, 2, 50).is_none());
    }

    // ────────────────────────────── the streaming wrapper ──────────────────────────────────────

    fn stream(width: f64, capacity: usize) -> WindowStream<f64, Spherical<f64>> {
        WindowStream::new(2, 32, 32, 0.0, 200, width, capacity, 64, 5)
    }

    #[test]
    fn frames_close_on_the_clock_not_on_the_point_count() {
        let mut s = stream(10.0, 32);
        // 5 points per unit of time over 35 units: frames must fall on the time grid, so four of
        // them (0-10, 10-20, 20-30, 30-35) regardless of how many points each holds.
        for i in 0..175 {
            let t = i as f64 / 5.0;
            s.insert(&[t, 0.0], t);
        }
        s.close_frame();
        assert_eq!(s.frames().len(), 4);
        for (f, want) in
            s.frames()
                .iter()
                .zip([(0.0, 9.8), (10.0, 19.8), (20.0, 29.8), (30.0, 34.8)])
        {
            assert!((f.span.min - want.0).abs() < 1e-9, "{:?}", f.span);
            assert!((f.span.max - want.1).abs() < 1e-9, "{:?}", f.span);
        }
    }

    #[test]
    fn a_gap_in_the_stream_costs_no_empty_frames_and_keeps_the_grid() {
        let mut s = stream(10.0, 32);
        s.insert(&[0.0, 0.0], 1.0);
        s.insert(&[0.0, 0.0], 2.0);
        s.insert(&[1.0, 0.0], 1000.0); // a 100-width gap
        s.close_frame();
        assert_eq!(s.frames().len(), 2, "the gap materialised as empty frames");
        // The grid survived the jump: the second frame's boundary is still a multiple of the width
        // away from the first, so windows asked before and after the gap line up.
        assert!((s.frames()[1].span.min - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn the_stream_answers_a_window_over_a_drifting_source() {
        // Two eras with different structure. A window over the first must not see the second, which
        // is the whole point of the head -- and is what a decayed single model cannot do.
        let mut rng = SplitMix64::new(9);
        let mut s = stream(10.0, 32);
        for i in 0..600 {
            let t = i as f64 / 20.0; // 0..30
            // The era switches on a frame boundary. Off one, the frame straddling the switch would
            // carry both eras whole -- see the granularity test below, which pins exactly that.
            let far = if t >= 20.0 { 80.0 } else { 0.0 };
            let side = if i % 2 == 0 { 0.0 } else { 12.0 };
            s.insert(&[side + rng.gauss() * 0.3, far + rng.gauss() * 0.3], t);
        }
        s.close_frame();

        let early = s.cluster_window(0.0, 19.9, 2, 50).expect("two groups");
        for c in &early.centers {
            assert!(c[1].abs() < 10.0, "early window saw the later era: {c:?}");
        }
        let late = s.cluster_window(20.0, 30.0, 2, 50).expect("two groups");
        for c in &late.centers {
            assert!(
                (c[1] - 80.0).abs() < 10.0,
                "late window saw the earlier era: {c:?}"
            );
        }
    }

    #[test]
    fn a_window_ending_inside_a_frame_gets_that_whole_frame() {
        // The price of never subtracting, pinned rather than described: resolution is the frame
        // width, and a query finer than that silently receives more than it asked for. Bounded by
        // the frame width -- unlike a subtraction's error, which is bounded by nothing.
        let mut s = stream(10.0, 32);
        for i in 0..30 {
            let t = i as f64;
            s.insert(&[t, 0.0], t);
        }
        s.close_frame();
        assert_eq!(s.frames().len(), 3);
        // Asking for [0, 12] reaches into the second frame, so all 20 of its points come back --
        // not the 13 the query named.
        let w = s.window_moments(0.0, 12.0);
        assert_eq!(
            w.weight, 20.0,
            "expected two whole frames, got {}",
            w.weight
        );
        let exact = s.window_moments(0.0, 9.5);
        assert_eq!(exact.weight, 10.0);
    }

    #[test]
    fn the_streams_window_moments_match_the_points_that_fell_in_it() {
        let mut rng = SplitMix64::new(10);
        let mut s = stream(5.0, 32);
        let mut direct = Moments {
            weight: 0.0,
            mean: vec![0.0; 2],
            ssd: 0.0,
        };
        for i in 0..400 {
            let t = i as f64 / 10.0; // 0..40
            let p = [rng.gauss(), rng.gauss()];
            s.insert(&p, t);
            if (10.0..20.0).contains(&t) {
                let mut one: Spherical<f64> = Spherical::new(2);
                one.push(&p, 1.0);
                direct.merge(&Moments::from_feature(&one));
            }
        }
        s.close_frame();
        let got = s.window_moments(10.0, 19.999);
        // Frame-granular by construction and exact within that: the frames are 5 wide and the
        // window is a whole number of them, so the mass has to land exactly.
        assert!(
            (got.weight - direct.weight).abs() < 1e-9,
            "{} vs {}",
            got.weight,
            direct.weight
        );
        assert!((got.ssd - direct.ssd).abs() < 1e-6 * direct.ssd);
    }

    #[test]
    fn an_untouched_stream_answers_nothing_rather_than_guessing() {
        let s = stream(10.0, 8);
        assert!(s.frames().is_empty());
        assert_eq!(s.open_span().weight, 0.0);
        assert!(s.cluster_window(0.0, 100.0, 2, 10).is_none());
        assert_eq!(s.window_moments(0.0, 100.0).weight, 0.0);
        let mut s = stream(10.0, 8);
        s.close_frame(); // nothing open: must stay a no-op
        assert!(s.frames().is_empty());
    }

    #[test]
    fn the_time_span_is_the_same_contract_as_the_spatial_one() {
        let mut a = TimeSpan::new();
        let mut b = TimeSpan::new();
        let mut whole = TimeSpan::new();
        for t in [1.0, 2.0, 3.0, 4.0] {
            a.push(t, 1.0);
            whole.push(t, 1.0);
        }
        for t in [10.0, 12.0] {
            b.push(t, 1.0);
            whole.push(t, 1.0);
        }
        a.merge(&b);
        assert!((a.mean - whole.mean).abs() < 1e-12);
        assert!((a.ssd - whole.ssd).abs() < 1e-12);
        assert_eq!((a.min, a.max), (1.0, 12.0));
        assert!(a.overlaps(5.0, 11.0) && !a.overlaps(20.0, 30.0));
        assert!(!TimeSpan::new().overlaps(0.0, 1.0));
    }

    #[test]
    fn a_weighted_time_span_matches_the_two_pass_moments() {
        let pts = [(1.0, 2.0), (4.0, 0.5), (10.0, 3.0), (2.5, 1.5)];
        let mut s = TimeSpan::new();
        for &(t, w) in &pts {
            s.push(t, w);
        }
        let weight: f64 = pts.iter().map(|p| p.1).sum();
        let mean = pts.iter().map(|p| p.0 * p.1).sum::<f64>() / weight;
        let ssd: f64 = pts.iter().map(|p| p.1 * (p.0 - mean).powi(2)).sum();
        assert!((s.weight - weight).abs() < 1e-12);
        assert!((s.mean - mean).abs() < 1e-12, "{} vs {mean}", s.mean);
        assert!((s.ssd - ssd).abs() < 1e-9, "{} vs {ssd}", s.ssd);
    }

    #[test]
    fn a_massless_span_reaches_nowhere_whatever_its_bounds_say() {
        let s = TimeSpan {
            weight: 0.0,
            mean: 0.5,
            ssd: 0.0,
            min: 0.0,
            max: 1.0,
        };
        assert!(!s.overlaps(0.0, 1.0));
    }

    fn moments(weight: f64, mean: f64, ssd: f64) -> Moments<f64> {
        Moments {
            weight,
            mean: vec![mean],
            ssd,
        }
    }

    /// The condition a forced failure reports, for a remainder computed in exact arithmetic.
    fn condition_of(whole: &Moments<f64>, part: &Moments<f64>) -> (f64, f64) {
        match whole.checked_subtract(part, f64::INFINITY) {
            Err(SubtractError::IllConditioned { condition, digits }) => (condition, digits),
            other => panic!("expected IllConditioned, got {other:?}"),
        }
    }

    #[test]
    fn the_condition_is_the_larger_of_the_mass_and_scatter_ratios_exactly() {
        // Mass-dominated: B (w 3, S 3) shares A's mean, so S_AB/S_B = 1 and n_AB/n_B = 4/3.
        let (a, b) = (moments(1.0, 0.0, 0.0), moments(3.0, 0.0, 3.0));
        let mut ab = a.clone();
        ab.merge(&b);
        assert_eq!(condition_of(&ab, &a).0, 4.0 / 3.0);
        // Scatter-dominated: A sits 4 away, so S_AB = 2 + 16/2 = 10 against S_B = 2, mass ratio 2.
        let (a, b) = (moments(1.0, 4.0, 0.0), moments(1.0, 0.0, 2.0));
        let mut ab = a.clone();
        ab.merge(&b);
        assert_eq!(condition_of(&ab, &a).0, 5.0);
    }

    #[test]
    fn a_remainder_holding_exactly_the_requested_digits_is_returned() {
        let (a, b) = (moments(1.0, 4.0, 0.0), moments(1.0, 0.0, 2.0));
        let mut ab = a.clone();
        ab.merge(&b);
        let (_, digits) = condition_of(&ab, &a);
        let got = ab
            .checked_subtract(&a, digits)
            .expect("digits == min_digits passes");
        assert_eq!((got.weight, got.ssd), (1.0, 2.0));
    }

    #[test]
    fn a_remainder_with_zero_scatter_is_ill_conditioned_not_negative() {
        // B is a single point 2 away from A: the remainder's scatter is exactly 0, which no relative
        // precision can be claimed for -- but it is not the negative scatter of an impossible part.
        let (a, b) = (moments(1.0, 0.0, 0.0), moments(1.0, 2.0, 0.0));
        let mut ab = a.clone();
        ab.merge(&b);
        assert!(matches!(
            ab.checked_subtract(&a, 0.0),
            Err(SubtractError::IllConditioned { condition, .. }) if condition.is_infinite()
        ));
        // And when the whole has no scatter either, 0/0 must not slip through as a finite ratio.
        let p = moments(1.0, 0.0, 0.0);
        let mut pp = p.clone();
        pp.merge(&p);
        assert!(matches!(
            pp.checked_subtract(&p, 0.0),
            Err(SubtractError::IllConditioned { condition, .. }) if condition.is_infinite()
        ));
    }

    /// `ε = H^(1/⌊capacity/2⌋) − 1` from the [`WindowIndex`] docs, `H` in frame widths.
    fn epsilon(history: f64, capacity: usize) -> f64 {
        history.powf(1.0 / (capacity / 2) as f64) - 1.0
    }

    #[test]
    fn every_merged_frame_is_narrow_against_its_age() {
        // Unit grid cells with random gaps, as `WindowStream` pushes them. After every push, each
        // frame wider than one cell must satisfy W ≤ ε·A. The rule that always merged the two oldest
        // frames grew one frame over the whole past, so its W/A ran into the thousands.
        let mut checked = 0;
        for capacity in 2..=24 {
            for (seed, gap) in [(1, 0.0), (2, 0.3), (3, 0.9)] {
                let mut rng = SplitMix64::new(100 * capacity as u64 + seed);
                let mut idx: WindowIndex<f64, Spherical<f64>> = WindowIndex::new(capacity, 4, 0);
                for cell in 0..1500 {
                    if rng.next_f64() < gap {
                        continue;
                    }
                    let t = cell as f64;
                    let mut span = TimeSpan::new();
                    span.push(t + 0.5, 1.0);
                    idx.push_frame_over(span, vec![cf::<f64>(&[[t, 0.0]])], (t, t + 1.0));
                    let now = idx.extents.last().unwrap().1;
                    let eps = epsilon(now - idx.extents[0].0, capacity);
                    for &(lo, hi) in &idx.extents[..idx.extents.len() - 1] {
                        if hi - lo > 1.0 {
                            checked += 1;
                            let (w, a) = (hi - lo, now - hi);
                            assert!(
                                w <= eps * a * (1.0 + 1e-12),
                                "capacity {capacity}, gap {gap}: W {w} > ε {eps} · A {a}"
                            );
                        }
                    }
                }
            }
        }
        assert!(checked > 100_000, "only {checked} merged frames checked");
    }

    #[test]
    fn a_recent_window_is_not_swamped_by_the_merged_past() {
        // Forty frames of ten points at capacity 6. The window [30, 40] holds 100 points; the old
        // rule merged everything older into one frame reaching to 34 and returned 400.
        let mut s = stream(1.0, 6);
        let mut rng = SplitMix64::new(9);
        for t in 0..40 {
            for _ in 0..10 {
                s.insert(&[rng.gauss(), rng.gauss()], t as f64 + 0.5);
            }
        }
        s.close_frame();
        assert_eq!(s.frames().len(), 6);
        let got = s.window_moments(30.0, 40.0).weight;
        let bound = (1.0 + epsilon(40.0, 6)) * 100.0;
        assert!(
            got >= 100.0 && got <= bound,
            "window [30, 40] weighs {got}, bound {bound}"
        );
        // The newest frame is never merged.
        assert_eq!(s.frames().last().unwrap().span.weight, 10.0);
    }

    #[test]
    fn the_index_keeps_exactly_capacity_frames() {
        let mut idx: WindowIndex<f64, Spherical<f64>> = WindowIndex::new(3, 32, 0);
        for t in 0..6 {
            let mut span = TimeSpan::new();
            span.push(t as f64, 1.0);
            idx.push_frame(span, vec![cf::<f64>(&[[t as f64, 0.0]])]);
            assert_eq!(idx.frames().len(), (t + 1).min(3), "after frame {t}");
        }
    }

    #[test]
    fn a_window_holding_exactly_k_micro_clusters_is_clustered() {
        let mut idx: WindowIndex<f64, Spherical<f64>> = WindowIndex::new(16, 32, 0);
        let mut span = TimeSpan::new();
        span.push(0.0, 2.0);
        idx.push_frame(
            span,
            vec![cf::<f64>(&[[0.0, 0.0]]), cf::<f64>(&[[5.0, 0.0]])],
        );
        assert!(idx.cluster_window(0.0, 1.0, 2, 10).is_some());
    }

    #[test]
    fn the_stream_reports_its_shape_its_open_span_and_its_closed_frames() {
        let mut s: WindowStream<f64, Spherical<f64>> =
            WindowStream::new(3, 32, 32, 0.0, 200, 10.0, 8, 64, 5);
        assert_eq!(s.dim(), 3);
        assert!(
            s.try_insert(&[0.0, 0.0], 0.0).is_err(),
            "a short row was accepted"
        );
        s.try_insert(&[0.0, 0.0, 0.0], 1.0).unwrap();
        s.try_insert(&[1.0, 0.0, 0.0], 3.0).unwrap();
        let open = s.open_span();
        assert_eq!((open.weight, open.min, open.max), (2.0, 1.0, 3.0));
        s.close_frame();
        assert_eq!(
            s.window(0.0, 5.0).len(),
            2,
            "threshold 0 keeps the two points apart"
        );
    }
}
