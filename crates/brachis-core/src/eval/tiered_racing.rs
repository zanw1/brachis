//! 3-tier ABBA racing (`Smoke -> Screen -> Confirm`), hard pair-budget capping,
//! futility early-stopping, single-pass oracle verification cache, and administrative
//! partial-sample salvage for timed-out Python bridge evaluations.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::Utc;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::eval::makefun::compute_sample_stats;
use crate::eval::python_bridge::ExtendedBridgeRequest;
use crate::eval::timing::TimedOutput;
use crate::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, MeasurementTensor,
};

/// Environment variable exported during ABBA timing blocks so evaluators skip redundant oracle checks.
pub const ABBA_TIMING_ONLY_ENV: &str = "BRACHIS_ABBA_TIMING_ONLY";

/// Default hard cap on paired ABBA observations (`12` pairs = `6` ABBA blocks = `24` timing evals).
pub const DEFAULT_MAX_ABBA_PAIRS: usize = 12;

/// Default futility significance level (`alpha = 0.05` => futility e-threshold `20.0`).
pub const DEFAULT_FUTILITY_ALPHA: f64 = 0.05;

/// Default negative running standard-error multiplier for futility early-stop (`2.5 * SE`).
pub const DEFAULT_FUTILITY_SE_Z: f64 = 2.5;

/// Default remaining-time reserve multiple before launching the next ABBA block (`2.2x`).
pub const DEFAULT_DEADLINE_RESERVE_RATIO: f64 = 2.2;

/// Default predictable dimensionless log-ratio prior scale (matching ~2% per-eval CV across a 2-pair block).
pub const DEFAULT_LOG_RATIO_PRIOR_SCALE: f64 = 0.04;

/// Equal-weight 3-branch convex betting mixture exponents matching `PYTHON_BRIDGE_SCRIPT`.
pub const ABBA_RACING_MIXTURE_LAMBDAS: [f64; 3] = [0.5, 0.75, 0.92];

/// Maximum predictable betting fraction for the `confseq`-style `aKelly` martingale branch.
pub const AKELLY_MAX_LAMBDA: f64 = 0.90;

/// Variance-stabilizing epsilon for predictable `aKelly` betting fraction computation.
pub const AKELLY_VARIANCE_EPS: f64 = 1e-4;

const MIN_EVIDENCE: f64 = 1e-300;
const MAX_EVIDENCE: f64 = 1e100;
const MAX_ORACLE_CACHE_ENTRIES: usize = 1024;

const fn default_true() -> bool {
    true
}

/// Three-tier racing stage controlling oracle checking and ABBA budget allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RacingTier {
    /// Fast single-pass correctness/oracle verification (0 ABBA blocks).
    Smoke,
    /// Rapid paired screening with small pair cap (up to 4 pairs / 2 blocks).
    Screen,
    /// Full confirmation racing up to the configured hard `max_abba_pairs` cap.
    Confirm,
}

impl RacingTier {
    /// Maps an engine [`EvalTier`] to its corresponding [`RacingTier`].
    #[must_use]
    pub const fn from_eval_tier(tier: EvalTier) -> Self {
        match tier {
            EvalTier::Smoke => Self::Smoke,
            EvalTier::Fast => Self::Screen,
            EvalTier::Full | EvalTier::Holdout | EvalTier::Final => Self::Confirm,
        }
    }

    /// Returns the default maximum paired observations allowed in this racing tier.
    #[must_use]
    pub const fn default_max_pairs(self) -> usize {
        match self {
            Self::Smoke => 0,
            Self::Screen => 4,
            Self::Confirm => DEFAULT_MAX_ABBA_PAIRS,
        }
    }
}

/// Configuration for tiered ABBA sequential racing, futility early-stopping, and deadline guards.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TieredRacingConfig {
    /// Strict hard cap on ABBA pairs (2 pairs per block). Never expands past this cap.
    pub max_abba_pairs: usize,
    /// Minimum completed ABBA blocks before early promotion or futility stopping may fire.
    pub min_abba_blocks: usize,
    /// Anytime-valid Type I error level for sequential promotion (`1 / alpha`).
    pub alpha: f64,
    /// Futility early-stop level (`m_futile >= 1 / futility_alpha`).
    pub futility_alpha: f64,
    /// Negative effect-to-SE threshold for running futility stop (`-mean_diff > futility_se_z * se`).
    pub futility_se_z: f64,
    /// Required remaining-time reserve ratio (`remaining >= ratio * max(last_block, est_block)`).
    pub deadline_reserve_ratio: f64,
    /// Use scale-free log-ratio block differences when all 4 block observations are strictly positive.
    pub use_log_ratio: bool,
    /// Optional explicit positive prior scale preventing block-1 sign collapse.
    pub prior_scale: Option<f64>,
    /// Randomize ABBA vs BAAB block polarity to cancel both linear and quadratic thermal drift.
    pub randomize_polarity: bool,
    /// Include a `confseq`-style predictable `aKelly` adaptive betting martingale branch
    /// alongside the 3-point convex mixture (`[0.5, 0.75, 0.92]`).
    #[serde(default = "default_true")]
    pub use_akelly_betting: bool,
}

impl Default for TieredRacingConfig {
    fn default() -> Self {
        Self {
            max_abba_pairs: DEFAULT_MAX_ABBA_PAIRS,
            min_abba_blocks: 2,
            alpha: 0.05,
            futility_alpha: DEFAULT_FUTILITY_ALPHA,
            futility_se_z: DEFAULT_FUTILITY_SE_Z,
            deadline_reserve_ratio: DEFAULT_DEADLINE_RESERVE_RATIO,
            use_log_ratio: true,
            prior_scale: None,
            randomize_polarity: true,
            use_akelly_betting: true,
        }
    }
}

impl TieredRacingConfig {
    /// Returns a sanitized copy with finite, domain-valid parameters.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let clamp = |v: f64, lo: f64, hi: f64, fb: f64| {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        Self {
            max_abba_pairs: self.max_abba_pairs,
            min_abba_blocks: self.min_abba_blocks.max(1),
            alpha: clamp(self.alpha, 1e-6, 0.5, 0.05),
            futility_alpha: clamp(self.futility_alpha, 1e-6, 0.5, DEFAULT_FUTILITY_ALPHA),
            futility_se_z: clamp(self.futility_se_z, 0.5, 10.0, DEFAULT_FUTILITY_SE_Z),
            deadline_reserve_ratio: clamp(
                self.deadline_reserve_ratio,
                1.0,
                10.0,
                DEFAULT_DEADLINE_RESERVE_RATIO,
            ),
            use_log_ratio: self.use_log_ratio,
            prior_scale: self.prior_scale.filter(|s| s.is_finite() && *s > 0.0),
            randomize_polarity: self.randomize_polarity,
            use_akelly_betting: self.use_akelly_betting,
        }
    }

    /// Computes the strict hard block cap for a given `min_blocks` request.
    ///
    /// When `max_abba_pairs > 0`, returns `(max_abba_pairs + 1) / 2` (clamped `>= 1`) and
    /// never silently expands above the configured pair budget.
    #[must_use]
    pub fn strict_max_blocks(&self, fixed_blocks: usize) -> usize {
        if self.max_abba_pairs == 0 {
            fixed_blocks.max(1)
        } else {
            self.max_abba_pairs.div_ceil(2).max(1)
        }
    }
}

/// Asymmetric decision-theoretic cost weights for 3-way sequential CS/e-process routing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AsymmetricCostPolicy {
    /// Penalty for falsely promoting a non-improving candidate to global champion.
    pub false_promote_cost: f64,
    /// Penalty for falsely rejecting a genuinely improving candidate early.
    pub false_reject_cost: f64,
    /// Marginal cost of escalating the candidate for additional paired blocks.
    pub escalate_cost: f64,
}

impl Default for AsymmetricCostPolicy {
    fn default() -> Self {
        Self {
            false_promote_cost: 20.0,
            false_reject_cost: 2.0,
            escalate_cost: 1.0,
        }
    }
}

impl AsymmetricCostPolicy {
    /// Returns the accept e-value threshold derived from `(false_promote_cost / escalate_cost)`.
    #[must_use]
    pub fn accept_e_threshold(self, base_alpha: f64) -> f64 {
        let base = 1.0 / base_alpha.clamp(1e-6, 0.5);
        let ratio = (self.false_promote_cost.max(1.0) / self.escalate_cost.max(0.1)).max(1.0);
        base.max(ratio)
    }

    /// Returns the futility reject e-value threshold derived from `(false_reject_cost / escalate_cost)`.
    #[must_use]
    pub fn reject_e_threshold(self, futility_alpha: f64) -> f64 {
        let base = 1.0 / futility_alpha.clamp(1e-6, 0.5);
        let ratio = (self.false_reject_cost.max(1.0) / self.escalate_cost.max(0.1)).max(2.0);
        base.min(ratio.max(base * 0.5))
    }
}

/// Asymmetric-cost 3-way sequential routing outcome (`reject / escalate / accept`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ThreeWayDecision {
    /// Reject candidate because the primary reverse sequential e-process crossed the futility bound.
    Reject { reason: String },
    /// Collect more paired samples because neither accept nor reject bound has been crossed yet.
    Escalate { reason: String },
    /// Accept candidate because the primary sequential e-process crossed the promotion bound.
    Accept { reason: String },
}

/// Stopping verdict emitted after each completed ABBA/BAAB block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbbaRacingVerdict {
    /// Continue to the next block.
    Continue,
    /// Improvement e-process crossed the target promotion threshold.
    PromoteEarly,
    /// Futility e-process or running negative SE check halted a clearly weak candidate.
    FutilityStop { reason: String },
    /// Remaining deadline was below `deadline_reserve_ratio * max(last_block, est_block)`.
    AdministrativeDeadlineStop,
    /// Reached strict `max_abba_pairs` budget cap without early stop.
    BudgetCapReached,
}

/// Single completed ABBA/BAAB block serialized as one JSONL salvage record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbbaBlockRecord {
    /// Zero-based block index.
    pub block: usize,
    /// Execution polarity string (`"ABBA"` or `"BAAB"`).
    pub polarity: String,
    /// Candidate measurements `[c1, c2]` in logical pair order.
    pub c: [f64; 2],
    /// Baseline measurements `[b1, b2]` in logical pair order.
    pub b: [f64; 2],
    /// Running improvement mixture e-value after this block.
    pub m_plus: f64,
    /// Running futility mixture e-value after this block.
    pub m_minus: f64,
    /// Wall-clock duration of this block in seconds.
    #[serde(default)]
    pub block_secs: f64,
}

/// Aggregated salvage payload parsed from a JSONL salvage file after an outer timeout.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SalvagedAbbaData {
    /// Completed paired candidate observations across all intact blocks.
    pub candidate_samples: Vec<f64>,
    /// Completed paired baseline observations across all intact blocks.
    pub baseline_samples: Vec<f64>,
    /// Number of intact completed ABBA/BAAB blocks recovered.
    pub blocks_completed: usize,
    /// Last recorded sequential improvement e-value, if available.
    pub last_m_plus: Option<f64>,
    /// Last recorded sequential futility e-value, if available.
    pub last_m_minus: Option<f64>,
    /// Polarity tags observed across salvaged blocks.
    pub polarities: Vec<String>,
}

/// Pure-Rust ABBA sequential racing session mirroring `PYTHON_BRIDGE_SCRIPT` block logic.
#[derive(Debug, Clone)]
pub struct AbbaRacingSession {
    config: TieredRacingConfig,
    higher_is_better: bool,
    promote_threshold: f64,
    max_blocks: usize,
    rng: ChaCha8Rng,
    mixture_improve: [f64; 3],
    mixture_futile: [f64; 3],
    akelly_improve: f64,
    akelly_futile: f64,
    akelly_count: usize,
    akelly_mean: f64,
    akelly_m2: f64,
    last_akelly_lambda_improve: f64,
    last_akelly_lambda_futile: f64,
    evidence_improve: f64,
    evidence_futile: f64,
    block_diffs: Vec<f64>,
    abs_block_diffs: Vec<f64>,
    cand_samples: Vec<f64>,
    base_samples: Vec<f64>,
    blocks_completed: usize,
    last_pair_secs: f64,
    total_pair_secs: f64,
    last_step_pairs: usize,
}

impl AbbaRacingSession {
    /// Initializes a new ABBA sequential racing session with an explicit deterministic seed.
    #[must_use]
    pub fn new(
        config: TieredRacingConfig,
        higher_is_better: bool,
        required_e_threshold: Option<f64>,
        seed: u64,
    ) -> Self {
        let cfg = config.sanitized();
        let base_promote = 1.0 / cfg.alpha;
        let promote_threshold = required_e_threshold
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(base_promote, |req| req.max(base_promote));
        let max_blocks = cfg.strict_max_blocks(cfg.min_abba_blocks);
        Self {
            config: cfg,
            higher_is_better,
            promote_threshold,
            max_blocks,
            rng: ChaCha8Rng::seed_from_u64(seed),
            mixture_improve: [1.0; 3],
            mixture_futile: [1.0; 3],
            akelly_improve: 1.0,
            akelly_futile: 1.0,
            akelly_count: 0,
            akelly_mean: 0.0,
            akelly_m2: 0.0,
            last_akelly_lambda_improve: 0.0,
            last_akelly_lambda_futile: 0.0,
            evidence_improve: 1.0,
            evidence_futile: 1.0,
            block_diffs: Vec::new(),
            abs_block_diffs: Vec::new(),
            cand_samples: Vec::new(),
            base_samples: Vec::new(),
            blocks_completed: 0,
            last_pair_secs: 0.0,
            total_pair_secs: 0.0,
            last_step_pairs: 2,
        }
    }

    /// Updates the 3 fixed convex betting branches and the strictly predictable (`F_{t-1}`)
    /// `confseq`-style `aKelly` martingale branch with bounded score `x in (-1, 1)`.
    fn apply_martingale_step(&mut self, x: f64) {
        for (j, &lam) in ABBA_RACING_MIXTURE_LAMBDAS.iter().enumerate() {
            self.mixture_improve[j] =
                (self.mixture_improve[j] * (1.0 + lam * x)).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
            self.mixture_futile[j] =
                (self.mixture_futile[j] * (1.0 - lam * x)).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        }
        // Predictable `aKelly` fractions use ONLY strictly past observations `x_1..x_{t-1}` so
        // `E_{H0}[1 + lambda_t * x_t | F_{t-1}] == 1` holds identically under H0.
        let (lam_plus, lam_minus) = if self.akelly_count >= 1 {
            let mu_prev = self.akelly_mean;
            let v_prev = (self.akelly_m2 / (self.akelly_count as f64)).max(0.0);
            let denom = v_prev + mu_prev * mu_prev + AKELLY_VARIANCE_EPS;
            (
                (mu_prev / denom).clamp(0.0, AKELLY_MAX_LAMBDA),
                ((-mu_prev) / denom).clamp(0.0, AKELLY_MAX_LAMBDA),
            )
        } else {
            (0.0, 0.0)
        };
        self.last_akelly_lambda_improve = lam_plus;
        self.last_akelly_lambda_futile = lam_minus;
        self.akelly_improve =
            (self.akelly_improve * (1.0 + lam_plus * x)).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        self.akelly_futile =
            (self.akelly_futile * (1.0 - lam_minus * x)).clamp(MIN_EVIDENCE, MAX_EVIDENCE);

        // Advance Welford running mean/variance AFTER betting on `x`.
        self.akelly_count += 1;
        let delta = x - self.akelly_mean;
        self.akelly_mean += delta / (self.akelly_count as f64);
        let delta2 = x - self.akelly_mean;
        self.akelly_m2 += delta * delta2;

        if self.config.use_akelly_betting {
            let inv_n = 1.0 / (ABBA_RACING_MIXTURE_LAMBDAS.len() + 1) as f64;
            self.evidence_improve =
                ((self.mixture_improve.iter().sum::<f64>() + self.akelly_improve) * inv_n)
                    .clamp(MIN_EVIDENCE, MAX_EVIDENCE);
            self.evidence_futile = ((self.mixture_futile.iter().sum::<f64>() + self.akelly_futile)
                * inv_n)
                .clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        } else {
            let inv_n = 1.0 / ABBA_RACING_MIXTURE_LAMBDAS.len() as f64;
            self.evidence_improve = (self.mixture_improve.iter().sum::<f64>() * inv_n)
                .clamp(MIN_EVIDENCE, MAX_EVIDENCE);
            self.evidence_futile =
                (self.mixture_futile.iter().sum::<f64>() * inv_n).clamp(MIN_EVIDENCE, MAX_EVIDENCE);
        }
    }

    /// Samples the next block's polarity (`false` = ABBA `(B1,C1,C2,B2)`, `true` = BAAB `(C1,B1,B2,C2)`).
    pub fn next_polarity_baab(&mut self) -> bool {
        if self.config.randomize_polarity {
            self.rng.random::<bool>()
        } else {
            false
        }
    }

    /// Samples an independent fair-coin polarity for one randomized pair (`false` = `BC`, `true` = `CB`).
    pub fn next_pair_cb(&mut self) -> bool {
        if self.config.randomize_polarity {
            self.rng.random::<bool>()
        } else {
            false
        }
    }

    /// Observes one independently randomized `(C, B)` or `(B, C)` pair, yielding up to
    /// `max_abba_pairs` martingale updates so strong speedups cross `1/alpha = 20` in `>= 6` pairs.
    pub fn observe_randomized_pair(&mut self, c: f64, b: f64, pair_secs: f64) -> AbbaRacingVerdict {
        if !c.is_finite() || !b.is_finite() {
            return AbbaRacingVerdict::Continue;
        }
        let sign = if self.higher_is_better { 1.0 } else { -1.0 };
        let use_log = self.config.use_log_ratio && c > 0.0 && b > 0.0;
        let d_p = if use_log {
            sign * (c.ln() - b.ln())
        } else {
            sign * (c - b)
        };
        let prior_scale = self.config.prior_scale.or_else(|| use_log.then_some(0.025));
        let s_p = compute_predictable_block_scale(
            &self.block_diffs,
            &self.abs_block_diffs,
            d_p,
            prior_scale,
        );
        let x_p = (d_p / s_p).tanh();
        self.apply_martingale_step(x_p);

        self.block_diffs.push(d_p);
        self.abs_block_diffs.push(d_p.abs());
        self.cand_samples.push(c);
        self.base_samples.push(b);
        let pairs_done = self.cand_samples.len();
        self.blocks_completed = pairs_done.div_ceil(2);
        let secs = if pair_secs.is_finite() && pair_secs >= 0.0 {
            pair_secs
        } else {
            0.0
        };
        self.last_pair_secs = secs;
        self.total_pair_secs += secs;
        self.last_step_pairs = 1;

        let min_pairs = (self.config.min_abba_blocks * 2).min(self.max_blocks * 2);
        if pairs_done >= min_pairs {
            if self.evidence_improve >= self.promote_threshold {
                return AbbaRacingVerdict::PromoteEarly;
            }
            if let Some(reason) = self.check_futility_reason() {
                return AbbaRacingVerdict::FutilityStop { reason };
            }
        }
        if pairs_done >= self.max_blocks * 2 {
            return AbbaRacingVerdict::BudgetCapReached;
        }
        AbbaRacingVerdict::Continue
    }

    /// Returns `true` when remaining wall-clock budget is insufficient to safely start another
    /// step (`1` pair after [`Self::observe_randomized_pair`], `2` pairs after [`Self::observe_block`]).
    #[must_use]
    pub fn should_stop_for_deadline(&self, remaining_secs: f64) -> bool {
        self.should_stop_for_next_pairs(remaining_secs, self.last_step_pairs)
    }

    /// Returns `true` when remaining wall-clock budget is insufficient to safely execute
    /// `next_pairs` additional paired evaluations using consistent per-pair duration units.
    #[must_use]
    pub fn should_stop_for_next_pairs(&self, remaining_secs: f64, next_pairs: usize) -> bool {
        let pairs_done = self.cand_samples.len();
        if !remaining_secs.is_finite() || pairs_done == 0 {
            return false;
        }
        let est_pair_secs = self.total_pair_secs / (pairs_done as f64);
        let pair_cost = self.last_pair_secs.max(est_pair_secs);
        let needed = self.config.deadline_reserve_ratio * (next_pairs.max(1) as f64) * pair_cost;
        remaining_secs < needed
    }

    /// Observes one completed ABBA/BAAB block `(c1, b1, c2, b2)` and returns the stopping verdict.
    pub fn observe_block(
        &mut self,
        c1: f64,
        b1: f64,
        c2: f64,
        b2: f64,
        block_secs: f64,
    ) -> AbbaRacingVerdict {
        if !c1.is_finite() || !b1.is_finite() || !c2.is_finite() || !b2.is_finite() {
            return AbbaRacingVerdict::Continue;
        }
        let sign = if self.higher_is_better { 1.0 } else { -1.0 };
        let use_log = self.config.use_log_ratio && c1 > 0.0 && c2 > 0.0 && b1 > 0.0 && b2 > 0.0;
        let d_b = if use_log {
            sign * ((c1.ln() + c2.ln()) - (b1.ln() + b2.ln()))
        } else {
            sign * ((c1 + c2) - (b1 + b2))
        };
        let prior_scale = self
            .config
            .prior_scale
            .or_else(|| use_log.then_some(DEFAULT_LOG_RATIO_PRIOR_SCALE));
        let s_b = compute_predictable_block_scale(
            &self.block_diffs,
            &self.abs_block_diffs,
            d_b,
            prior_scale,
        );
        let x_b = (d_b / s_b).tanh();
        self.apply_martingale_step(x_b);

        self.block_diffs.push(d_b);
        self.abs_block_diffs.push(d_b.abs());
        self.cand_samples.extend_from_slice(&[c1, c2]);
        self.base_samples.extend_from_slice(&[b1, b2]);
        self.blocks_completed += 1;
        let secs = if block_secs.is_finite() && block_secs >= 0.0 {
            block_secs
        } else {
            0.0
        };
        self.last_pair_secs = 0.5 * secs;
        self.total_pair_secs += secs;
        self.last_step_pairs = 2;

        let min_blocks = self.config.min_abba_blocks.min(self.max_blocks);
        if self.blocks_completed >= min_blocks {
            if self.evidence_improve >= self.promote_threshold {
                return AbbaRacingVerdict::PromoteEarly;
            }
            if let Some(reason) = self.check_futility_reason() {
                return AbbaRacingVerdict::FutilityStop { reason };
            }
        }
        if self.blocks_completed >= self.max_blocks {
            return AbbaRacingVerdict::BudgetCapReached;
        }
        AbbaRacingVerdict::Continue
    }

    /// Streamlined single primary sequential CS/e-process futility bound without stacked
    /// secondary parametric vetoes.
    fn check_futility_reason(&self) -> Option<String> {
        let futile_thresh = 1.0 / self.config.futility_alpha;
        if self.evidence_futile >= futile_thresh {
            return Some(format!(
                "primary_reverse_e_futile ({:.2} >= {:.2})",
                self.evidence_futile, futile_thresh
            ));
        }
        None
    }

    /// Evaluates the asymmetric-cost 3-way routing decision (`reject / escalate / accept`)
    /// strictly from the single primary paired sequential CS/e-process.
    #[must_use]
    pub fn three_way_decision(&self, policy: &AsymmetricCostPolicy) -> ThreeWayDecision {
        let accept_thr = policy
            .accept_e_threshold(self.config.alpha)
            .max(self.promote_threshold);
        let reject_thr = policy.reject_e_threshold(self.config.futility_alpha);
        if self.evidence_improve >= accept_thr {
            ThreeWayDecision::Accept {
                reason: format!(
                    "primary_e_improve ({:.2} >= {:.2})",
                    self.evidence_improve, accept_thr
                ),
            }
        } else if self.evidence_futile >= reject_thr {
            ThreeWayDecision::Reject {
                reason: format!(
                    "primary_e_futile ({:.2} >= {:.2})",
                    self.evidence_futile, reject_thr
                ),
            }
        } else {
            ThreeWayDecision::Escalate {
                reason: format!(
                    "inconclusive_e_process (improve={:.2}/{:.2}, futile={:.2}/{:.2})",
                    self.evidence_improve, accept_thr, self.evidence_futile, reject_thr
                ),
            }
        }
    }

    /// Returns the running improvement e-value $M_t^+$.
    #[must_use]
    pub const fn evidence_improve(&self) -> f64 {
        self.evidence_improve
    }

    /// Returns the running futility e-value $M_t^-$.
    #[must_use]
    pub const fn evidence_futile(&self) -> f64 {
        self.evidence_futile
    }

    /// Returns the standalone predictable `aKelly` improvement martingale wealth $M_t^{\text{aKelly},+}$.
    #[must_use]
    pub const fn akelly_evidence_improve(&self) -> f64 {
        self.akelly_improve
    }

    /// Returns the standalone predictable `aKelly` futility martingale wealth $M_t^{\text{aKelly},-}$.
    #[must_use]
    pub const fn akelly_evidence_futile(&self) -> f64 {
        self.akelly_futile
    }

    /// Returns the most recent predictable `aKelly` improvement betting fraction $\lambda_t^+$.
    #[must_use]
    pub const fn last_akelly_lambda_improve(&self) -> f64 {
        self.last_akelly_lambda_improve
    }

    /// Returns the most recent predictable `aKelly` futility betting fraction $\lambda_t^-$.
    #[must_use]
    pub const fn last_akelly_lambda_futile(&self) -> f64 {
        self.last_akelly_lambda_futile
    }

    /// Returns the number of completed ABBA/BAAB blocks.
    #[must_use]
    pub const fn blocks_completed(&self) -> usize {
        self.blocks_completed
    }

    /// Returns the exact number of completed `(candidate, baseline)` pairs.
    #[must_use]
    pub fn pairs_completed(&self) -> usize {
        self.cand_samples.len()
    }

    /// Returns the estimated average wall-clock duration per pair in seconds.
    #[must_use]
    pub fn est_pair_secs(&self) -> f64 {
        let n = self.cand_samples.len();
        if n == 0 {
            0.0
        } else {
            self.total_pair_secs / (n as f64)
        }
    }

    /// Returns the normalized per-pair duration of the most recent observation in seconds.
    #[must_use]
    pub const fn last_pair_secs(&self) -> f64 {
        self.last_pair_secs
    }

    /// Returns total evaluator invocations consumed inside the ABBA loop (`2 * pairs_completed`).
    #[must_use]
    pub fn timing_evaluations_run(&self) -> usize {
        self.cand_samples.len() * 2
    }

    /// Returns the strict maximum blocks allowed by this session.
    #[must_use]
    pub const fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    /// Returns collected candidate paired samples.
    #[must_use]
    pub fn candidate_samples(&self) -> &[f64] {
        &self.cand_samples
    }

    /// Returns collected baseline paired samples.
    #[must_use]
    pub fn baseline_samples(&self) -> &[f64] {
        &self.base_samples
    }
}

/// Computes the strictly predictable (`F_{b-1}`-measurable or swap-invariant) normalization scale
/// for block `b`, avoiding block-1 sign collapse whenever a prior scale is available.
#[must_use]
pub fn compute_predictable_block_scale(
    prior_diffs: &[f64],
    prior_abs_diffs: &[f64],
    current_diff: f64,
    prior_scale: Option<f64>,
) -> f64 {
    let valid_prior = prior_scale.filter(|s| s.is_finite() && *s > 1e-9);
    if prior_diffs.len() >= 2 {
        let d_med = median_slice(prior_diffs);
        let abs_devs: Vec<f64> = prior_diffs.iter().map(|v| (v - d_med).abs()).collect();
        let mad = 1.4826 * median_slice(&abs_devs);
        let floor = match valid_prior {
            Some(ps) => 0.25 * ps,
            None => 0.5 * median_slice(prior_abs_diffs),
        };
        let raw = mad.max(floor);
        if raw > 1e-9 {
            return raw;
        }
    } else if let Some(ps) = valid_prior {
        return ps;
    } else {
        let prior_med = median_slice(prior_abs_diffs);
        if prior_med > 1e-9 {
            return prior_med;
        }
    }
    current_diff.abs().max(1e-9)
}

fn median_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sv = vals.to_vec();
    sv.sort_by(f64::total_cmp);
    let mid = sv.len() / 2;
    if sv.len() % 2 == 1 {
        sv[mid]
    } else {
        0.5 * (sv[mid - 1] + sv[mid])
    }
}

/// Thread-safe bounded cache tracking candidate SHA-256 digests that already passed oracle checks.
#[derive(Debug, Clone, Default)]
pub struct OracleVerificationCache {
    verified: Arc<Mutex<BTreeSet<String>>>,
}

impl OracleVerificationCache {
    /// Creates an empty oracle verification cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records `candidate_sha256` as having passed correctness/oracle verification.
    pub fn record_verified(&self, candidate_sha256: &str) {
        if candidate_sha256.is_empty() {
            return;
        }
        let mut guard = self
            .verified
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= MAX_ORACLE_CACHE_ENTRIES
            && let Some(first) = guard.iter().next().cloned()
        {
            guard.remove(&first);
        }
        guard.insert(candidate_sha256.to_owned());
    }

    /// Returns `true` if `candidate_sha256` has already been verified once.
    #[must_use]
    pub fn is_verified(&self, candidate_sha256: &str) -> bool {
        let guard = self
            .verified
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.contains(candidate_sha256)
    }
}

/// Wrapper request serialized to `PYTHON_BRIDGE_SCRIPT` adding tiered racing & salvage fields
/// without mutating [`ExtendedBridgeRequest`] (preserving `DockerEvaluator` compatibility).
#[derive(Debug, Serialize)]
pub(crate) struct TieredBridgeRequest<'a> {
    #[serde(flatten)]
    pub extended: ExtendedBridgeRequest<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_deadline_secs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub salvage_path: Option<&'a str>,
    pub futility_alpha: f64,
    pub futility_se_z: f64,
    pub deadline_reserve_ratio: f64,
    pub use_log_ratio: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prior_scale: Option<f64>,
    pub randomize_polarity: bool,
    pub use_akelly_betting: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub abba_seed: Option<u64>,
}

impl<'a> TieredBridgeRequest<'a> {
    /// Wraps an [`ExtendedBridgeRequest`] with sanitized [`TieredRacingConfig`] & salvage settings.
    #[must_use]
    pub(crate) fn from_racing(
        extended: ExtendedBridgeRequest<'a>,
        racing: TieredRacingConfig,
        timeout: Duration,
        salvage_path: Option<&'a str>,
        abba_seed: Option<u64>,
    ) -> Self {
        let cfg = racing.sanitized();
        Self {
            extended,
            total_deadline_secs: Some(timeout.as_secs_f64()),
            salvage_path,
            futility_alpha: cfg.futility_alpha,
            futility_se_z: cfg.futility_se_z,
            deadline_reserve_ratio: cfg.deadline_reserve_ratio,
            use_log_ratio: cfg.use_log_ratio,
            prior_scale: cfg.prior_scale,
            randomize_polarity: cfg.randomize_polarity,
            use_akelly_betting: cfg.use_akelly_betting,
            abba_seed,
        }
    }
}

/// Copies tiered ABBA racing metadata keys from `extra` into `raw_json` when present.
pub(crate) fn copy_racing_telemetry_to_raw_json(
    extra: &std::collections::BTreeMap<String, serde_json::Value>,
    raw_json: &mut serde_json::Value,
) {
    let serde_json::Value::Object(map) = raw_json else {
        return;
    };
    for key in [
        "abba_administrative_stop",
        "abba_block_secs",
        "abba_futility_stop",
        "abba_polarities",
        "timed_out_mid_block",
    ] {
        if let Some(val) = extra.get(key) {
            map.insert(key.to_owned(), val.clone());
        }
    }
}

/// RAII temp-file guard ensuring JSONL ABBA salvage files are always deleted on exit.
#[derive(Debug)]
pub(crate) struct SalvageFileGuard {
    path: PathBuf,
}

impl SalvageFileGuard {
    /// Allocates a unique JSONL salvage path under `std::env::temp_dir()`.
    #[must_use]
    pub(crate) fn new_temp() -> Self {
        let path = std::env::temp_dir().join(format!(
            "brachis-abba-salvage-{}.jsonl",
            Uuid::now_v7().simple()
        ));
        Self { path }
    }

    /// Returns the filesystem path of the JSONL salvage file.
    #[must_use]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for SalvageFileGuard {
    fn drop(&mut self) {
        if self.path.exists()
            && let Err(err) = fs::remove_file(&self.path)
        {
            tracing::debug!(path = %self.path.display(), error = %err, "failed removing ABBA salvage temp file");
        }
    }
}

/// Reads intact completed ABBA/BAAB block records from a JSONL salvage file, ignoring
/// any truncated trailing line written mid-block when the subprocess was terminated.
#[must_use]
pub fn read_salvaged_abba_blocks(path: &Path) -> SalvagedAbbaData {
    let Ok(raw) = fs::read_to_string(path) else {
        return SalvagedAbbaData::default();
    };
    let mut out = SalvagedAbbaData::default();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(rec) = serde_json::from_str::<AbbaBlockRecord>(trimmed) else {
            continue;
        };
        if rec.c.iter().chain(&rec.b).any(|v| !v.is_finite()) {
            continue;
        }
        out.candidate_samples.extend_from_slice(&rec.c);
        out.baseline_samples.extend_from_slice(&rec.b);
        out.blocks_completed += 1;
        if rec.m_plus.is_finite() {
            out.last_m_plus = Some(rec.m_plus);
        }
        if rec.m_minus.is_finite() {
            out.last_m_minus = Some(rec.m_minus);
        }
        out.polarities.push(rec.polarity);
    }
    out
}

/// Builds a timed-out [`EvalReport`] enriched with any completed ABBA blocks salvaged from disk.
///
/// Marks `timed_out_mid_block = true` in both `scalar_scores` and `evidence.raw_json` so
/// Champion promotion is strictly forbidden (preventing right-censoring bias) while preserving
/// diagnostic paired sample telemetry.
#[must_use]
pub(crate) fn build_timed_out_salvaged_report(
    candidate_id: CandidateId,
    tier: EvalTier,
    timed: &TimedOutput,
    stdout: &str,
    stderr: &str,
    timeout: Duration,
    salvage_path: Option<&Path>,
) -> EvalReport {
    let salvaged = salvage_path
        .map(read_salvaged_abba_blocks)
        .unwrap_or_default();
    let mut scalar_scores = std::collections::BTreeMap::new();
    let mut sample_stats = std::collections::BTreeMap::new();
    let mut paired_baseline_samples = Vec::new();
    let mut primary_score = None;
    let mut raw_map = serde_json::Map::new();
    raw_map.insert("timed_out_mid_block".to_owned(), serde_json::json!(true));
    raw_map.insert(
        "salvaged_abba_blocks".to_owned(),
        serde_json::json!(salvaged.blocks_completed),
    );
    scalar_scores.insert("timed_out_mid_block".to_owned(), 1.0);
    scalar_scores.insert(
        "salvaged_abba_blocks".to_owned(),
        salvaged.blocks_completed as f64,
    );

    if salvaged.blocks_completed > 0 && salvaged.candidate_samples.len() >= 2 {
        let stats = compute_sample_stats(&salvaged.candidate_samples);
        primary_score = Some(stats.median);
        sample_stats.insert("paired_candidate_samples".to_owned(), stats.clone());
        sample_stats.insert("samples".to_owned(), stats);
        paired_baseline_samples = salvaged.baseline_samples.clone();
        if let Some(m_plus) = salvaged.last_m_plus {
            scalar_scores.insert("sequential_e_value".to_owned(), m_plus);
            raw_map.insert("sequential_e_value".to_owned(), serde_json::json!(m_plus));
        }
        if let Some(m_minus) = salvaged.last_m_minus {
            scalar_scores.insert("futility_e_value".to_owned(), m_minus);
            raw_map.insert("futility_e_value".to_owned(), serde_json::json!(m_minus));
        }
        raw_map.insert(
            "paired_candidate_samples".to_owned(),
            serde_json::json!(salvaged.candidate_samples),
        );
        raw_map.insert(
            "paired_baseline_samples".to_owned(),
            serde_json::json!(salvaged.baseline_samples),
        );
        raw_map.insert(
            "abba_polarities".to_owned(),
            serde_json::json!(salvaged.polarities),
        );
        raw_map.insert(
            "evaluator_invocations".to_owned(),
            serde_json::json!(salvaged.blocks_completed * 4 + 1),
        );
    }

    let err_msg = if salvaged.blocks_completed > 0 {
        format!(
            "python bridge timed out after {}ms (salvaged {} completed ABBA blocks; timed_out_mid_block=true)",
            timeout.as_millis(),
            salvaged.blocks_completed
        )
    } else {
        format!("python bridge timed out after {}ms", timeout.as_millis())
    };

    EvalReport {
        candidate_id,
        status: EvalStatus::TimedOut,
        tier,
        primary_score,
        measurements: MeasurementTensor {
            scalar_scores,
            sample_stats,
            runtime_ms: Some(timed.total_cpu_us as f64 / 1000.0),
            paired_baseline_samples,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence {
            stdout: stdout.to_owned(),
            stderr: stderr.to_owned(),
            raw_json: Some(serde_json::Value::Object(raw_map)),
            ..EvalEvidence::default()
        },
        integrity: IntegrityChecks {
            notes: vec!["timed_out_mid_block: champion promotion forbidden".to_owned()],
            ..IntegrityChecks::default()
        },
        duration_ms: timed.wall_time_us / 1000,
        evaluated_at: Utc::now(),
        error_message: Some(err_msg),
    }
}
