//! DDSketch — a fully-mergeable quantile sketch with **relative-error** guarantees.
//!
//! Masson, Rim & Lee, *VLDB 2019*. A value `x > 0` maps to bucket `⌈log_γ(x)⌉` with
//! `γ = (1+α)/(1−α)`, so the bucket's representative is within relative error `α` of `x`. Counts per
//! bucket are kept in a map; a quantile walks buckets in value order until the cumulative count
//! passes the target rank. Negatives use a mirror store, exact zeros a separate counter. Unlike
//! KLL's uniform rank error, the error here is *relative* — ideal for skewed, positive,
//! long-tailed data (latencies, sizes). `max_bins` bounds memory by collapsing the lowest buckets.
//! Once a store has collapsed, the `α` guarantee holds only for quantiles that fall in buckets above
//! the lowest one left: everything below it is counted there and reported at its value.

use std::collections::HashMap;

/// A DDSketch quantile sketch over `f64`.
#[derive(Clone)]
#[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
pub struct DdSketch {
    gamma: f64,
    log_gamma: f64,
    alpha: f64,
    max_bins: usize,
    positive: HashMap<i32, u64>,
    negative: HashMap<i32, u64>, // keyed by |x|
    zero: u64,
    n: u64,
    min: f64,
    max: f64,
}

impl DdSketch {
    /// New sketch with relative accuracy `alpha ∈ (0, 1)`; `max_bins` caps the buckets per sign
    /// (lowest collapse beyond it). Smaller `alpha` ⇒ tighter quantiles and more buckets.
    pub fn new(alpha: f64, max_bins: usize) -> Result<Self, &'static str> {
        if alpha.is_nan() || alpha <= 0.0 || alpha >= 1.0 {
            return Err("alpha must be in (0, 1)");
        }
        let gamma = (1.0 + alpha) / (1.0 - alpha);
        Ok(Self {
            gamma,
            log_gamma: gamma.ln(),
            alpha,
            max_bins: max_bins.max(1),
            positive: HashMap::new(),
            negative: HashMap::new(),
            zero: 0,
            n: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        })
    }

    /// Relative accuracy `α`.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Bucket index for a positive magnitude.
    fn key(&self, mag: f64) -> i32 {
        (mag.ln() / self.log_gamma).ceil() as i32
    }

    /// Representative value of a positive bucket (within `α` relative error of any value in it).
    fn value(&self, key: i32) -> f64 {
        2.0 * self.gamma.powi(key) / (self.gamma + 1.0)
    }

    /// Collapse the lowest buckets of `store` until at most `max_bins` remain: the lowest bucket's
    /// count moves into the next-lowest *occupied* bucket.
    ///
    /// That is where moving it to `min + 1`, one key at a time, ends — an empty key never shrinks
    /// the store, so the walk goes on until it lands on an occupied one. The walk cost one step per
    /// empty key in between: a value `x` far below the stored range at `α = 0.001` is about
    /// `ln(range / x) / 0.002` keys away, and 20 000 updates of `1e-9` into a full store of values
    /// near 1 did not return in 30 s. The jump gives the same store in one step.
    fn collapse(store: &mut HashMap<i32, u64>, max_bins: usize) {
        while store.len() > max_bins {
            let lo = *store.keys().min().unwrap();
            let c = store.remove(&lo).unwrap();
            let next = *store.keys().min().unwrap();
            *store.get_mut(&next).unwrap() += c;
        }
    }

    /// Add one value.
    pub fn update(&mut self, x: f64) {
        if x.is_nan() {
            return;
        }
        self.n += 1;
        self.min = self.min.min(x);
        self.max = self.max.max(x);
        if x > 0.0 {
            *self.positive.entry(self.key(x)).or_insert(0) += 1;
            Self::collapse(&mut self.positive, self.max_bins);
        } else if x < 0.0 {
            *self.negative.entry(self.key(-x)).or_insert(0) += 1;
            Self::collapse(&mut self.negative, self.max_bins);
        } else {
            self.zero += 1;
        }
    }

    /// Total number of values added.
    pub fn count(&self) -> u64 {
        self.n
    }

    /// Smallest / largest value seen (`NaN` if empty).
    pub fn min(&self) -> f64 {
        if self.n == 0 { f64::NAN } else { self.min }
    }
    pub fn max(&self) -> f64 {
        if self.n == 0 { f64::NAN } else { self.max }
    }

    /// Estimated `q`-quantile (`q ∈ [0, 1]`); exact at the endpoints, `NaN` if empty.
    pub fn quantile(&self, q: f64) -> f64 {
        if self.n == 0 {
            return f64::NAN;
        }
        let q = q.clamp(0.0, 1.0);
        if q <= 0.0 {
            return self.min;
        }
        if q >= 1.0 {
            return self.max;
        }
        let rank = (q * (self.n - 1) as f64).floor() as u64;
        let mut cum = 0u64;
        // ascending value order: negatives (largest |x| first), then zeros, then positives.
        let mut neg: Vec<i32> = self.negative.keys().copied().collect();
        neg.sort_unstable_by(|a, b| b.cmp(a));
        for k in neg {
            cum += self.negative[&k];
            if cum > rank {
                return -self.value(k);
            }
        }
        cum += self.zero;
        if cum > rank {
            return 0.0;
        }
        let mut pos: Vec<i32> = self.positive.keys().copied().collect();
        pos.sort_unstable();
        for k in pos {
            cum += self.positive[&k];
            if cum > rank {
                return self.value(k);
            }
        }
        self.max
    }

    /// Estimated quantiles for many `q`.
    pub fn quantiles(&self, qs: &[f64]) -> Vec<f64> {
        qs.iter().map(|&q| self.quantile(q)).collect()
    }

    /// Merge `other` into `self` (relative accuracies must match).
    pub fn merge(&mut self, other: &DdSketch) -> Result<(), &'static str> {
        if (self.gamma - other.gamma).abs() > 1e-12 {
            return Err("cannot merge DDSketches with different alpha");
        }
        if other.n == 0 {
            return Ok(());
        }
        for (&k, &c) in &other.positive {
            *self.positive.entry(k).or_insert(0) += c;
        }
        for (&k, &c) in &other.negative {
            *self.negative.entry(k).or_insert(0) += c;
        }
        Self::collapse(&mut self.positive, self.max_bins);
        Self::collapse(&mut self.negative, self.max_bins);
        self.zero += other.zero;
        self.n += other.n;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddsketch_relative_error_on_positive_data() {
        let alpha = 0.01;
        let mut s = DdSketch::new(alpha, 2048).unwrap();
        let n = 100_000usize;
        for i in 1..=n {
            s.update(i as f64);
        }
        assert_eq!(s.count(), n as u64);
        for &q in &[0.1, 0.5, 0.9, 0.99] {
            let est = s.quantile(q);
            let truth = (q * (n as f64 - 1.0)).floor() + 1.0; // value at that rank in 1..=n
            assert!(
                (est - truth).abs() / truth <= alpha * 1.5,
                "q={q}: est={est} truth={truth} rel_err too large"
            );
        }
        assert_eq!(s.min(), 1.0);
        assert_eq!(s.max(), n as f64);
    }

    #[test]
    fn ddsketch_handles_negatives_and_zeros() {
        let mut s = DdSketch::new(0.01, 2048).unwrap();
        for i in -1000..=1000 {
            s.update(i as f64);
        }
        assert_eq!(s.count(), 2001);
        assert!(s.quantile(0.5).abs() <= 1.0); // median ≈ 0
        assert!(s.quantile(0.1) < 0.0);
        assert!(s.quantile(0.9) > 0.0);
    }

    #[test]
    fn ddsketch_merge_matches_combined() {
        let mut a = DdSketch::new(0.01, 2048).unwrap();
        let mut b = DdSketch::new(0.01, 2048).unwrap();
        for i in 1..=50_000 {
            a.update(i as f64);
        }
        for i in 50_001..=100_000 {
            b.update(i as f64);
        }
        a.merge(&b).unwrap();
        assert_eq!(a.count(), 100_000);
        let est = a.quantile(0.5);
        assert!((est - 50_000.0).abs() / 50_000.0 <= 0.02);
    }

    #[test]
    fn ddsketch_max_bins_bounds_memory() {
        let mut s = DdSketch::new(0.001, 16).unwrap(); // tiny cap, wide range
        for i in 1..=100_000 {
            s.update(i as f64);
        }
        assert!(s.positive.len() <= 16, "bucket count exceeded max_bins");
        // high quantiles (the kept, high end) stay reasonable despite low-end collapse
        assert!(s.quantile(0.99) > s.quantile(0.5));
    }

    #[test]
    fn ddsketch_merge_alpha_mismatch_errors() {
        let mut a = DdSketch::new(0.01, 2048).unwrap();
        let b = DdSketch::new(0.02, 2048).unwrap();
        assert!(a.merge(&b).is_err());
    }

    #[test]
    fn ddsketch_empty_edge_and_bad_alpha() {
        let s = DdSketch::new(0.01, 2048).unwrap();
        assert!(s.quantile(0.5).is_nan());
        assert!(s.min().is_nan());
        assert!(DdSketch::new(0.0, 16).is_err());
        assert!(DdSketch::new(1.0, 16).is_err());
        let mut one = DdSketch::new(0.01, 16).unwrap();
        one.update(0.0);
        one.update(f64::NAN); // ignored
        assert_eq!(one.count(), 1);
        assert_eq!(one.quantile(0.5), 0.0);
    }

    /// Values a decade apart: `alpha`-accurate bins around them cannot overlap, so a rank that is
    /// off by one returns a *different input value* rather than a slightly different estimate.
    fn decades() -> Vec<f64> {
        vec![
            -1000.0, -100.0, -10.0, 0.0, 0.0, 10.0, 100.0, 1000.0, 10000.0,
        ]
    }

    #[test]
    fn every_rank_selects_its_own_order_statistic() {
        let vals = decades();
        let mut s = DdSketch::new(0.01, 4096).unwrap();
        for &v in &vals {
            s.update(v);
        }
        let mut sorted = vals.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = vals.len();
        for (i, &want) in sorted.iter().enumerate().take(n - 1) {
            // any q with floor(q·(n−1)) == i; the midpoint keeps it off every boundary.
            let q = (i as f64 + 0.5) / (n - 1) as f64;
            let got = s.quantile(q);
            assert!(
                (got - want).abs() <= 0.01 * want.abs(),
                "rank {i} (q = {q}): {got} vs {want}"
            );
        }
        assert_eq!(s.quantile(0.0), -1000.0);
        assert_eq!(s.quantile(1.0), 10000.0);
        // The batch form is the loop, not a shortcut past it.
        let qs = [0.0, 0.1, 0.35, 0.5, 0.7, 0.95, 1.0];
        let batch = s.quantiles(&qs);
        assert_eq!(batch.len(), qs.len());
        for (&q, &b) in qs.iter().zip(&batch) {
            assert_eq!(b, s.quantile(q), "q = {q}");
        }
    }

    #[test]
    fn zeros_and_negatives_keep_their_own_counters() {
        // Three zeros between two negatives and two positives: the zero counter has to be added
        // to the running rank, not folded into it, or ranks 2..4 fall through to the positives.
        let mut s = DdSketch::new(0.01, 4096).unwrap();
        for v in [-5.0, -50.0, 0.0, 0.0, 0.0, 5.0, 50.0] {
            s.update(v);
        }
        let want = [-50.0, -5.0, 0.0, 0.0, 0.0, 5.0, 50.0];
        for (i, &w) in want.iter().enumerate().take(6) {
            let q = (i as f64 + 0.5) / 6.0;
            let got = s.quantile(q);
            assert!(
                (got - w).abs() <= 0.01 * w.abs().max(1e-12),
                "rank {i}: {got} vs {w}"
            );
        }
        // A negative is bucketed by its magnitude; bucketing it by its signed value would take
        // the logarithm of a negative number and land every negative in the same bin.
        assert!(
            s.quantile(0.05) < s.quantile(0.2),
            "negatives are not ordered"
        );
    }

    #[test]
    fn merging_reproduces_the_combined_stream_rank_for_rank() {
        let left = [-1000.0, -10.0, 0.0, 10.0];
        let right = [-100.0, 0.0, 100.0, 1000.0, 10000.0];
        let mut a = DdSketch::new(0.01, 4096).unwrap();
        for &v in &left {
            a.update(v);
        }
        let mut b = DdSketch::new(0.01, 4096).unwrap();
        for &v in &right {
            b.update(v);
        }
        a.merge(&b).expect("same alpha");
        assert_eq!(a.count(), (left.len() + right.len()) as u64);

        let mut both: Vec<f64> = left.iter().chain(&right).copied().collect();
        both.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let n = both.len();
        for (i, &want) in both.iter().enumerate().take(n - 1) {
            let q = (i as f64 + 0.5) / (n - 1) as f64;
            let got = a.quantile(q);
            assert!(
                (got - want).abs() <= 0.01 * want.abs().max(1e-12),
                "rank {i}: {got} vs {want}"
            );
        }
        assert_eq!(a.min(), -1000.0);
        assert_eq!(a.max(), 10000.0);
    }

    #[test]
    fn a_zero_goes_to_its_own_counter_and_never_into_a_bucket() {
        // `ln 0 = −∞`, so a zero routed into either store lands in bucket `i32::MIN`, whose value
        // underflows to 0 and hides it from every quantile.
        let mut s = DdSketch::new(0.01, 64).unwrap();
        s.update(0.0);
        s.update(-0.0);
        assert_eq!(s.zero, 2);
        assert!(s.positive.is_empty() && s.negative.is_empty());
        assert_eq!(s.alpha(), 0.01);
    }

    /// A value far below a full store lands in its lowest bucket, the store the key-by-key walk
    /// produced. The walk took one step per empty key, about 10 000 per update here: 20 000 such
    /// updates did not return in 30 s, where the jump returns at once.
    #[test]
    fn a_value_far_below_a_full_store_collapses_into_its_lowest_bucket() {
        let mut s = DdSketch::new(0.001, 64).unwrap();
        for i in 0..64 {
            s.update(1.01_f64.powi(i));
        }
        assert_eq!(s.positive.len(), 64, "the fixture must fill the store");
        let mut walked = s.positive.clone();
        let lowest = *walked.keys().min().unwrap();
        for _ in 0..20_000 {
            s.update(1e-9);
        }
        *walked.get_mut(&lowest).unwrap() += 20_000;
        assert_eq!(s.positive, walked);
        assert_eq!(s.count(), 20_064);
    }

    #[test]
    fn a_full_store_keeps_exactly_max_bins_buckets() {
        for max_bins in [16usize, 1] {
            let mut s = DdSketch::new(0.001, max_bins).unwrap();
            for i in 1..=5_000 {
                s.update(i as f64);
                s.update(-(i as f64));
            }
            assert_eq!(s.positive.len(), max_bins);
            assert_eq!(s.negative.len(), max_bins);
            let mut t = DdSketch::new(0.001, max_bins).unwrap();
            t.update(1e6);
            t.merge(&s).unwrap();
            assert_eq!(t.positive.len(), max_bins, "after a merge");
            assert_eq!(t.positive.values().sum::<u64>(), 5_001);
        }
    }
}
