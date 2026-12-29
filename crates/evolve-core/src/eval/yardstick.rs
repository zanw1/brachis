//! SkyOpt proxy evaluator registry and Spearman/Kendall rank-correlation fidelity monitor.
use crate::model::{EvalTier, FidelityReport};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Metadata describing a registered low-fidelity proxy evaluator ("yardstick").
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct YardstickEntry {
    pub name: String,
    pub tier: EvalTier,
    pub min_rank_correlation: f64,
    pub min_samples: usize,
    pub invalidated: bool,
    pub invalidation_reason: Option<String>,
    pub observations: Vec<(f64, f64)>,
}

/// Registry monitoring proxy-vs-real rank agreement and automatically invalidating drifted proxies.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct YardstickRegistry {
    entries: BTreeMap<String, YardstickEntry>,
}

impl YardstickRegistry {
    /// Creates an empty yardstick registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    /// Returns `true` if a yardstick named `name` is currently registered.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
    /// Registers a new proxy evaluator at `tier` with reliability threshold `min_rank_correlation`.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        tier: EvalTier,
        min_rank_correlation: f64,
        min_samples: usize,
    ) {
        let name = name.into();
        self.entries.insert(
            name.clone(),
            YardstickEntry {
                name,
                tier,
                min_rank_correlation: min_rank_correlation.clamp(-1.0, 1.0),
                min_samples: min_samples.max(3),
                invalidated: false,
                invalidation_reason: None,
                observations: Vec::new(),
            },
        );
    }
    /// Records a paired `(proxy_score, real_score)` observation and updates fidelity status.
    pub fn record_pair(
        &mut self,
        name: &str,
        proxy_score: f64,
        real_score: f64,
    ) -> Option<FidelityReport> {
        let entry = self.entries.get_mut(name)?;
        if proxy_score.is_finite() && real_score.is_finite() {
            entry.observations.push((proxy_score, real_score));
        }
        let report = evaluate_entry_fidelity(entry);
        if entry.observations.len() >= entry.min_samples && !report.is_reliable {
            entry.invalidated = true;
            entry.invalidation_reason = Some(format!(
                "rank correlation {:.3} fell below threshold {:.3}",
                report.rank_correlation, entry.min_rank_correlation
            ));
        }
        Some(report)
    }
    /// Returns `true` only once `name` has at least `min_samples` observations and calibrated rank agreement.
    pub fn is_active(&self, name: &str) -> bool {
        self.entries.get(name).is_some_and(|e| {
            !e.invalidated
                && e.observations.len() >= e.min_samples
                && evaluate_entry_fidelity(e).is_reliable
        })
    }
    /// Computes the current [`FidelityReport`] for `name`.
    pub fn fidelity(&self, name: &str) -> Option<FidelityReport> {
        self.entries.get(name).map(evaluate_entry_fidelity)
    }
    /// Returns all registered yardstick entries.
    pub fn entries(&self) -> Vec<&YardstickEntry> {
        self.entries.values().collect()
    }
}

fn evaluate_entry_fidelity(entry: &YardstickEntry) -> FidelityReport {
    let n = entry.observations.len();
    if n < 2 {
        return FidelityReport {
            tier_low: entry.tier,
            tier_high: EvalTier::Full,
            rank_correlation: 0.0,
            sample_count: n,
            bias: 0.0,
            rmse: 0.0,
            recommended_promotion_threshold: None,
            is_reliable: true,
        };
    }
    let (xs, ys): (Vec<f64>, Vec<f64>) = entry.observations.iter().copied().unzip();
    let tau = kendall_tau_b(&xs, &ys);
    let nf = n as f64;
    let bias = xs.iter().zip(&ys).map(|(x, y)| x - y).sum::<f64>() / nf;
    let rmse = (xs
        .iter()
        .zip(&ys)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / nf)
        .sqrt();
    let is_reliable = n < entry.min_samples || tau >= entry.min_rank_correlation;
    let mut paired = entry.observations.clone();
    paired.sort_by(|a, b| b.1.total_cmp(&a.1));
    let recommended = (n >= entry.min_samples && is_reliable)
        .then(|| paired[(paired.len() / 2).min(paired.len() - 1)].0);
    FidelityReport {
        tier_low: entry.tier,
        tier_high: EvalTier::Full,
        rank_correlation: tau,
        sample_count: n,
        bias,
        rmse,
        recommended_promotion_threshold: recommended,
        is_reliable,
    }
}

/// Computes Kendall's tau-b rank correlation coefficient accounting for ties.
pub fn kendall_tau_b(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let (mut conc, mut disc, mut tx, mut ty) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        for j in (i + 1)..n {
            match ((x[i] - x[j]) == 0.0, (y[i] - y[j]) == 0.0) {
                (true, true) => {
                    tx += 1.0;
                    ty += 1.0;
                }
                (true, false) => tx += 1.0,
                (false, true) => ty += 1.0,
                (false, false) if (x[i] - x[j]) * (y[i] - y[j]) > 0.0 => conc += 1.0,
                (false, false) => disc += 1.0,
            }
        }
    }
    let total = (n * (n - 1)) as f64 * 0.5;
    let denom = ((total - tx) * (total - ty)).sqrt();
    if denom <= 0.0 {
        0.0
    } else {
        ((conc - disc) / denom).clamp(-1.0, 1.0)
    }
}

/// Computes Spearman's rho rank correlation using average ranks for ties.
pub fn spearman_rho(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let (rx, ry) = (average_ranks(&x[..n]), average_ranks(&y[..n]));
    let (mx, my) = (
        rx.iter().sum::<f64>() / n as f64,
        ry.iter().sum::<f64>() / n as f64,
    );
    let (num, dx2, dy2) = (0..n).fold((0.0, 0.0, 0.0), |(a, b, c), i| {
        let (dx, dy) = (rx[i] - mx, ry[i] - my);
        (a + dx * dy, b + dx * dx, c + dy * dy)
    });
    let denom = (dx2 * dy2).sqrt();
    if denom <= 0.0 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let (mut ranks, mut i) = (vec![0.0; values.len()], 0);
    while i < idx.len() {
        let mut j = i + 1;
        while j < idx.len() && values[idx[j]] == values[idx[i]] {
            j += 1;
        }
        for &pos in &idx[i..j] {
            ranks[pos] = (i + 1 + j) as f64 * 0.5;
        }
        i = j;
    }
    ranks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_active_requires_min_samples_and_calibrated_rank() {
        let mut reg = YardstickRegistry::new();
        reg.register("fast-proxy", EvalTier::Fast, 0.5, 3);
        assert!(
            !reg.is_active("fast-proxy"),
            "0 observations must be inactive"
        );
        reg.record_pair("fast-proxy", 1.0, 1.0);
        reg.record_pair("fast-proxy", 2.0, 2.0);
        assert!(
            !reg.is_active("fast-proxy"),
            "2 < 3 observations must be inactive"
        );
        reg.record_pair("fast-proxy", 3.0, 3.0);
        assert!(
            reg.is_active("fast-proxy"),
            "3 correlated observations must activate"
        );
        let mut drift = YardstickRegistry::new();
        drift.register("fast-proxy", EvalTier::Fast, 0.5, 3);
        for (p, r) in [(1.0, 3.0), (2.0, 2.0), (3.0, 1.0)] {
            drift.record_pair("fast-proxy", p, r);
        }
        assert!(!drift.is_active("fast-proxy"));
    }
}
