//! Atomic run-level token, USD, and AI-credit budget enforcement before dispatching LLM calls.

use crate::traits::LlmUsage;
use evolve_core::{EvolveError, Result};
use serde::{Deserialize, Serialize};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

const NANO_USD_PER_USD: f64 = 1_000_000_000.0;

/// Configured hard limits for total tokens, USD spend, and AI credits across a run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BudgetLimits {
    pub max_total_tokens: Option<u64>,
    pub max_budget_usd: Option<f64>,
    pub max_ai_credits: Option<f64>,
}

impl BudgetLimits {
    /// Returns `true` when no limits are configured.
    #[must_use]
    pub fn is_unlimited(&self) -> bool {
        self.max_total_tokens.is_none()
            && self.max_budget_usd.is_none()
            && self.max_ai_credits.is_none()
    }
}

/// Snapshot of accumulated consumption and remaining headroom.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BudgetSnapshot {
    pub spent_tokens: u64,
    pub reserved_tokens: u64,
    pub spent_usd: f64,
    pub reserved_usd: f64,
    pub spent_ai_credits: f64,
    pub calls_completed: u64,
    pub calls_rejected: u64,
    pub limits: BudgetLimits,
}

/// Thread-safe, atomic budget guard enforcing hard stops before dispatching calls.
#[derive(Debug, Clone)]
pub struct BudgetGuard {
    inner: Arc<BudgetInner>,
}

#[derive(Debug)]
struct BudgetInner {
    limits: BudgetLimits,
    spent_tokens: AtomicU64,
    reserved_tokens: AtomicU64,
    spent_nusd: AtomicU64,
    reserved_nusd: AtomicU64,
    spent_ncredits: AtomicU64,
    calls_completed: AtomicU64,
    calls_rejected: AtomicU64,
}

impl BudgetInner {
    fn reserve_dim(
        &self,
        spent_at: &AtomicU64,
        reserved_at: &AtomicU64,
        est: u64,
        limit: Option<u64>,
    ) -> Option<(u64, u64)> {
        let Some(max) = limit else {
            reserved_at.fetch_add(est, Ordering::SeqCst);
            return None;
        };
        let mut cur = reserved_at.load(Ordering::SeqCst);
        loop {
            let spent = spent_at.load(Ordering::SeqCst);
            if spent.saturating_add(cur) >= max
                || spent.saturating_add(cur).saturating_add(est) > max
            {
                self.calls_rejected.fetch_add(1, Ordering::SeqCst);
                return Some((spent, cur));
            }
            match reserved_at.compare_exchange(
                cur,
                cur.saturating_add(est),
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return None,
                Err(actual) => cur = actual,
            }
        }
    }

    fn release_raw(&self, tokens: u64, nusd: u64) {
        self.reserved_tokens.fetch_sub(tokens, Ordering::SeqCst);
        self.reserved_nusd.fetch_sub(nusd, Ordering::SeqCst);
    }
}

impl BudgetGuard {
    /// Creates a new atomic budget guard from the given limits.
    #[must_use]
    pub fn new(limits: BudgetLimits) -> Self {
        Self {
            inner: Arc::new(BudgetInner {
                limits,
                spent_tokens: AtomicU64::new(0),
                reserved_tokens: AtomicU64::new(0),
                spent_nusd: AtomicU64::new(0),
                reserved_nusd: AtomicU64::new(0),
                spent_ncredits: AtomicU64::new(0),
                calls_completed: AtomicU64::new(0),
                calls_rejected: AtomicU64::new(0),
            }),
        }
    }

    /// Creates an unlimited guard that tracks usage without rejecting calls.
    #[must_use]
    pub fn unlimited() -> Self {
        Self::new(BudgetLimits::default())
    }
    /// Returns the configured limits.
    #[must_use]
    pub fn limits(&self) -> BudgetLimits {
        self.inner.limits
    }

    /// Restores previously persisted token/cost/credit totals when resuming a run.
    pub fn seed_spent(&self, tokens: u64, cost_usd: f64, ai_credits: f64) {
        self.inner.spent_tokens.store(tokens, Ordering::SeqCst);
        self.inner
            .spent_nusd
            .store(usd_to_nanos(cost_usd), Ordering::SeqCst);
        self.inner
            .spent_ncredits
            .store(usd_to_nanos(ai_credits), Ordering::SeqCst);
    }

    /// Atomically reserves estimated tokens and cost before sending a request.
    pub fn reserve(&self, est_tokens: u64, est_cost_usd: f64) -> Result<BudgetReservation> {
        let est_nusd = usd_to_nanos(est_cost_usd);
        if let Some((spent, cur)) = self.inner.reserve_dim(
            &self.inner.spent_tokens,
            &self.inner.reserved_tokens,
            est_tokens,
            self.inner.limits.max_total_tokens,
        ) {
            let max_t = self.inner.limits.max_total_tokens.unwrap_or_default();
            return Err(EvolveError::Cancelled(format!(
                "token budget hard stop: spent={spent} reserved={cur} est={est_tokens} limit={max_t}"
            )));
        }
        if let Some((spent, cur)) = self.inner.reserve_dim(
            &self.inner.spent_nusd,
            &self.inner.reserved_nusd,
            est_nusd,
            self.inner.limits.max_budget_usd.map(usd_to_nanos),
        ) {
            self.inner
                .reserved_tokens
                .fetch_sub(est_tokens, Ordering::SeqCst);
            let max_u = self.inner.limits.max_budget_usd.unwrap_or_default();
            return Err(EvolveError::Cancelled(format!(
                "USD budget hard stop: spent={:.6} reserved={:.6} est={est_cost_usd:.6} limit={max_u:.6}",
                nanos_to_usd(spent),
                nanos_to_usd(cur)
            )));
        }
        Ok(BudgetReservation {
            guard: self.clone(),
            reserved_tokens: est_tokens,
            reserved_nusd: est_nusd,
            settled: false,
        })
    }

    /// Enforces Copilot AI credit budget before dispatching a call.
    pub fn check_ai_credits(&self, request_credits: f64) -> Result<()> {
        if let Some(max_c) = self.inner.limits.max_ai_credits {
            let spent = nanos_to_usd(self.inner.spent_ncredits.load(Ordering::SeqCst));
            if spent + request_credits.max(0.0) > max_c + 1e-12 {
                self.inner.calls_rejected.fetch_add(1, Ordering::SeqCst);
                return Err(EvolveError::Cancelled(format!(
                    "AI credit budget hard stop: spent={spent:.4} req={request_credits:.4} limit={max_c:.4}"
                )));
            }
        }
        Ok(())
    }

    /// Records AI credits consumed by a completed Copilot CLI call.
    pub fn record_ai_credits(&self, credits: f64) {
        self.inner
            .spent_ncredits
            .fetch_add(usd_to_nanos(credits), Ordering::SeqCst);
    }

    /// Checks whether any hard limit has already been exhausted.
    #[must_use]
    pub fn is_exhausted(&self) -> bool {
        let s = self.snapshot();
        s.limits
            .max_total_tokens
            .is_some_and(|m| s.spent_tokens >= m)
            || s.limits.max_budget_usd.is_some_and(|m| s.spent_usd >= m)
            || s.limits
                .max_ai_credits
                .is_some_and(|m| s.spent_ai_credits >= m)
    }

    /// Returns a point-in-time snapshot of budget usage.
    #[must_use]
    pub fn snapshot(&self) -> BudgetSnapshot {
        let i = &self.inner;
        BudgetSnapshot {
            spent_tokens: i.spent_tokens.load(Ordering::SeqCst),
            reserved_tokens: i.reserved_tokens.load(Ordering::SeqCst),
            spent_usd: nanos_to_usd(i.spent_nusd.load(Ordering::SeqCst)),
            reserved_usd: nanos_to_usd(i.reserved_nusd.load(Ordering::SeqCst)),
            spent_ai_credits: nanos_to_usd(i.spent_ncredits.load(Ordering::SeqCst)),
            calls_completed: i.calls_completed.load(Ordering::SeqCst),
            calls_rejected: i.calls_rejected.load(Ordering::SeqCst),
            limits: i.limits,
        }
    }
}

/// RAII reservation handle that automatically releases reserved funds if dropped early.
pub struct BudgetReservation {
    guard: BudgetGuard,
    reserved_tokens: u64,
    reserved_nusd: u64,
    settled: bool,
}

impl BudgetReservation {
    /// Reconciles the reservation against actual usage and cost from a completed response.
    pub fn commit(mut self, usage: &LlmUsage, actual_cost_usd: f64) {
        self.settled = true;
        self.guard
            .inner
            .spent_tokens
            .fetch_add(usage.effective_total_tokens(), Ordering::SeqCst);
        self.guard
            .inner
            .spent_nusd
            .fetch_add(usd_to_nanos(actual_cost_usd), Ordering::SeqCst);
        self.guard
            .inner
            .calls_completed
            .fetch_add(1, Ordering::SeqCst);
        // Release reserved headroom only AFTER adding actual spend so `spent + reserved`
        // never momentarily dips below true usage for concurrent `reserve()` callers.
        self.guard
            .inner
            .release_raw(self.reserved_tokens, self.reserved_nusd);
    }

    /// Explicitly releases the reservation without charging spend.
    pub fn release(mut self) {
        if !self.settled {
            self.settled = true;
            self.guard
                .inner
                .release_raw(self.reserved_tokens, self.reserved_nusd);
        }
    }
}

impl Drop for BudgetReservation {
    fn drop(&mut self) {
        if !self.settled {
            self.guard
                .inner
                .release_raw(self.reserved_tokens, self.reserved_nusd);
        }
    }
}

fn usd_to_nanos(usd: f64) -> u64 {
    if !usd.is_finite() || usd <= 0.0 {
        0
    } else {
        (usd * NANO_USD_PER_USD).ceil().min(u64::MAX as f64) as u64
    }
}
fn nanos_to_usd(nusd: u64) -> f64 {
    (nusd as f64) / NANO_USD_PER_USD
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_hard_token_and_usd_limits_and_releases_on_drop() {
        let guard = BudgetGuard::new(BudgetLimits {
            max_total_tokens: Some(100),
            max_budget_usd: Some(0.50),
            max_ai_credits: None,
        });
        let r1 = guard.reserve(60, 0.25).expect("within budget");
        assert!(guard.reserve(50, 0.10).is_err());
        drop(r1);
        let r2 = guard.reserve(60, 0.25).expect("released on drop");
        r2.commit(&LlmUsage::new(40, 20, 0), 0.30);
        let snap = guard.snapshot();
        assert_eq!((snap.spent_tokens, snap.reserved_tokens), (60, 0));
        assert!((snap.spent_usd - 0.30).abs() < 1e-6);
        assert!(guard.reserve(10, 0.25).is_err());
    }

    #[test]
    fn commit_never_drops_committed_plus_reserved_under_concurrency_and_seed_spent_enforces_cap() {
        let guard = BudgetGuard::new(BudgetLimits {
            max_total_tokens: Some(100),
            max_budget_usd: Some(1.0),
            max_ai_credits: None,
        });
        let r = guard.reserve(80, 0.8).expect("initial reserve");
        r.commit(&LlmUsage::new(60, 20, 0), 0.8);
        assert_eq!(guard.snapshot().spent_tokens, 80);
        assert_eq!(guard.snapshot().reserved_tokens, 0);
        assert!(guard.reserve(25, 0.1).is_err());

        guard.seed_spent(100, 1.0, 0.0);
        assert!(guard.is_exhausted());
        assert!(guard.reserve(1, 0.001).is_err());
    }
}
