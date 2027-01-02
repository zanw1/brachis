//! Offline Dreaming evaluator: 5-point `beta` sweep computing normalized budget-attainment AUC
//! minus worker-capped sequential-round penalty across historical [`TraceWorld`] pools.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::dream::trace::{GridPlan, SearchEnv, TraceEnv, TraceWorld, resolve_replay_grid_plan};
use crate::error::Result;
use crate::model::{AdaptiveSignal, StrategyPolicy, VariationOpKind, WindowMetrics};
use crate::selection::evox::RhaiPolicySandbox;

/// Canonical 5-point exploration/pruning trade-off grid matching Dream-RSI `DRSI_REPLAY_BETA_GRID`.
pub const DREAM_BETA_GRID: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
/// Minimum evaluated nodes required on a trace for non-degenerate budget<->attainment AUC.
const MIN_EVAL_FOR_AUC: usize = 2;

/// Summary of running one policy on one trace at a single `beta`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayRunResult {
    pub best: Option<f64>,
    pub total_budget: usize,
    pub reached_target: bool,
    pub decision_rounds: usize,
    pub effective_sequential_rounds: usize,
    pub batch_sizes: Vec<usize>,
}

/// Non-dominated `(budget, attainment)` frontier point at one `beta`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontierPoint {
    pub beta: f64,
    pub total_budget: usize,
    pub attainment: f64,
}

/// Per-trace AUC and parallelism summary across all `beta` points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceReplaySummary {
    pub name: String,
    pub run_best: f64,
    pub n_evaluated: usize,
    pub auc: f64,
    pub parallel_penalty: f64,
    pub frontier: Vec<FrontierPoint>,
}

/// One row of the 5-point `beta` sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BetaSweepPoint {
    pub beta: f64,
    pub mean_budget: f64,
    pub mean_attainment: f64,
    pub mean_sequential_rounds: f64,
    pub n_reached: usize,
    pub n_traces: usize,
}

/// Aggregate offline replay score for one candidate policy over a [`TraceWorld`] pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DreamReplayReport {
    pub policy_id: String,
    pub mean_auc: f64,
    pub parallel_penalty: f64,
    pub parallelism_weight: f64,
    pub reward: f64,
    pub n_traces_scored: usize,
    pub beta_points: Vec<BetaSweepPoint>,
    pub per_trace: Vec<TraceReplaySummary>,
}

/// Side-by-side comparison of candidate vs. incumbent policy over the same trace pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DreamReplayComparison {
    pub candidate: DreamReplayReport,
    pub incumbent: DreamReplayReport,
    pub reward_delta: f64,
    /// Off-policy IPS-adjusted reward delta discounted by effective sample efficiency.
    #[serde(default)]
    pub ips_reward_delta: f64,
    /// Kish effective sample size `ESS = (sum w_i)^2 / sum(w_i^2)` across clipped propensity weights.
    #[serde(default)]
    pub effective_sample_size: f64,
    pub should_promote: bool,
    pub reason: String,
}

/// Configuration for running offline Dream-RSI replay evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DreamReplayConfig {
    pub max_workers: usize,
    pub parallelism_penalty_weight: f64,
    pub min_promotion_margin: f64,
}

impl Default for DreamReplayConfig {
    fn default() -> Self {
        Self {
            max_workers: 4,
            parallelism_penalty_weight: 0.05,
            min_promotion_margin: 1e-6,
        }
    }
}

/// Pluggable search policy executed identically over [`TraceEnv`] in replay or live mode.
pub trait DreamPolicy: Send + Sync {
    /// Human-readable identifier of the policy.
    fn id(&self) -> &str;

    /// Optional grid shape request (`None` uses the trace's full supported grid).
    fn plan_grid(&self, _trace: &TraceWorld) -> Option<GridPlan> {
        None
    }

    /// Executes the search policy over `env` for trade-off knob `beta` in `[0.0, 1.0]`.
    fn solve(&self, env: &mut TraceEnv, beta: f64) -> Result<ReplayRunResult>;
}

/// Adaptive beam/pruning branch scheduler parameterized by a [`StrategyPolicy`] (plus optional Rhai script).
///
/// At `beta = 0.0` (budget-tight), prunes weak branches early and focuses workers on top-performing
/// branches; at `beta = 1.0` (exhaustive), explores all legal branches in parallel waves.
#[derive(Debug, Clone)]
pub struct StrategyDreamPolicy {
    policy: StrategyPolicy,
}

impl StrategyDreamPolicy {
    /// Wraps a [`StrategyPolicy`] for deterministic offline replay on [`TraceEnv`].
    #[must_use]
    pub fn new(policy: StrategyPolicy) -> Self {
        Self { policy }
    }

    fn param(&self, key: &str, default: f64) -> f64 {
        self.policy
            .parameters
            .get(key)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(default)
    }

    /// Derives an adaptive prune ratio from `exploration_coeff` and structural vs. local-tune
    /// `operator_weights` share when `prune_ratio` is omitted from policy parameters.
    fn derived_prune_ratio(&self) -> f64 {
        let mut struct_w = 0.0;
        let mut total_w = 0.0;
        for (op, &w) in &self.policy.operator_weights {
            if !w.is_finite() || w <= 0.0 {
                continue;
            }
            total_w += w;
            if matches!(
                op,
                VariationOpKind::FullRewrite
                    | VariationOpKind::E1Explore
                    | VariationOpKind::Crossover
                    | VariationOpKind::Merge3Way
                    | VariationOpKind::GepaMerge
                    | VariationOpKind::MctsExpand
                    | VariationOpKind::Reflection
                    | VariationOpKind::ReEvoLong
            ) {
                struct_w += w;
            }
        }
        let structural_share = if total_w > 0.0 {
            struct_w / total_w
        } else {
            0.5
        };
        let base = 0.65 / self.policy.exploration_coeff.clamp(0.25, 2.5);
        (base + (0.5 - structural_share) * 0.30).clamp(0.15, 0.80)
    }

    /// Computes tag-to-operator weight affinity so unprobed nodes matching higher-weighted
    /// variation operators are prioritized first.
    fn node_operator_affinity(&self, tags: &[String]) -> f64 {
        if tags.is_empty() || self.policy.operator_weights.is_empty() {
            return 0.0;
        }
        let mut best = 0.0f64;
        for (op, &w) in &self.policy.operator_weights {
            if !w.is_finite() || w <= 0.0 {
                continue;
            }
            let op_name = format!("{op:?}").to_ascii_lowercase();
            if tags.iter().any(|t| {
                let tl = t.to_ascii_lowercase();
                tl == op_name || tl.contains(&op_name) || op_name.contains(&tl)
            }) {
                best = best.max(w);
            }
        }
        best
    }

    fn rhai_wave_controls(
        &self,
        env: &TraceEnv,
        beta: f64,
        wave: usize,
        stall_waves: usize,
        active_branches: usize,
    ) -> Result<(f64, Option<f64>)> {
        let Some(ref script) = self.policy.rhai_script else {
            return Ok((self.policy.exploration_coeff.clamp(0.1, 5.0), None));
        };
        let mut metadata = BTreeMap::new();
        metadata.insert("beta".to_owned(), beta);
        metadata.insert("wave".to_owned(), wave as f64);
        metadata.insert("stall_waves".to_owned(), stall_waves as f64);
        metadata.insert("active_branches".to_owned(), active_branches as f64);
        let signal = AdaptiveSignal {
            iteration: env.decision_rounds() as u64,
            global_progress: beta,
            stagnation_steps: stall_waves as u64,
            exploration_temperature: self.policy.exploration_coeff.clamp(0.05, 5.0),
            metadata,
            ..AdaptiveSignal::default()
        };
        let cur_best = env.best_so_far();
        let window = WindowMetrics {
            evaluations: env.budget_spent() as u64,
            best_score: cur_best,
            score_delta: cur_best.map_or(0.0, |b| (b - env.baseline_score()).max(0.0)),
            ..WindowMetrics::default()
        };
        let res = RhaiPolicySandbox::default().evaluate_policy(script, &signal, &window)?;
        Ok((res.exploration_coeff.clamp(0.1, 5.0), res.prune_ratio))
    }
}

impl DreamPolicy for StrategyDreamPolicy {
    fn id(&self) -> &str {
        &self.policy.id
    }

    fn plan_grid(&self, trace: &TraceWorld) -> Option<GridPlan> {
        let (max_w, max_r) = trace.grid_capacity();
        let req_w = self
            .policy
            .parameters
            .get("branch_count")
            .and_then(|v| (*v >= 1.0 && v.is_finite()).then_some(v.round() as usize));
        let req_r = self
            .policy
            .parameters
            .get("refine_count")
            .and_then(|v| (*v >= 0.0 && v.is_finite()).then_some(v.round() as usize));
        if req_w.is_none() && req_r.is_none() {
            return None;
        }
        Some(GridPlan::new(
            req_w.unwrap_or(max_w),
            req_r.unwrap_or(max_r),
            "strategy policy grid",
        ))
    }

    fn solve(&self, env: &mut TraceEnv, beta: f64) -> Result<ReplayRunResult> {
        env.reset();
        let beta = beta.clamp(0.0, 1.0);
        let has_explicit_prune = self.policy.parameters.contains_key("prune_ratio");
        let base_prune = if has_explicit_prune {
            self.param("prune_ratio", 0.0).clamp(0.0, 0.95)
        } else {
            self.derived_prune_ratio()
        };
        let min_keep_frac = self.param("min_keep_fraction", 0.25).clamp(0.05, 1.0);
        let root_batch_frac = self.param("root_batch_fraction", 1.0).clamp(0.25, 1.0);
        let stop_gain_margin = self.param("early_stop_margin", 0.0).max(0.0);
        let max_stall_waves = self.param("max_stall_waves", 10.0).max(1.0).round() as usize;

        // Wave 0: open root branches in parallel, prioritizing roots matching higher operator weights.
        let mut roots = env.legal_roots();
        if roots.is_empty() {
            return Ok(summarize_env(env, env.target_score()));
        }
        roots.sort_by(|a, b| {
            let af_a = env
                .meta(a)
                .map_or(0.0, |m| self.node_operator_affinity(&m.tags));
            let af_b = env
                .meta(b)
                .map_or(0.0, |m| self.node_operator_affinity(&m.tags));
            af_b.total_cmp(&af_a).then_with(|| {
                env.meta(a)
                    .map_or(usize::MAX, |m| m.branch)
                    .cmp(&env.meta(b).map_or(usize::MAX, |m| m.branch))
            })
        });
        let (expl_scale, _) = self.rhai_wave_controls(env, beta, 0, 0, roots.len())?;
        let width_frac =
            (root_batch_frac * (0.5 + 0.5 * beta) * expl_scale.sqrt()).clamp(0.25, 1.0);
        let open_count = ((roots.len() as f64) * width_frac).ceil() as usize;
        let selected_roots: Vec<String> = roots
            .into_iter()
            .take(open_count.clamp(1, env.max_parallelism().max(1) * 4))
            .collect();
        let _root_obs = env.probe_batch(&selected_roots, None)?;

        let mut stall_waves = 0usize;
        let mut prev_best = env.best_so_far();
        let mut pruned_branches: BTreeSet<usize> = BTreeSet::new();

        // Refinement waves: prune underperforming branches based on `(1 - beta) * wave_prune`.
        for wave in 1..=64 {
            let legal = env.legal_actions();
            if legal.is_empty() {
                break;
            }
            // Group legal next actions by unpruned branch, picking the shallowest attempt per branch.
            let mut next_per_branch: BTreeMap<usize, (usize, String)> = BTreeMap::new();
            for cid in &legal {
                if let Some(meta) = env.meta(cid)
                    && !pruned_branches.contains(&meta.branch)
                {
                    next_per_branch
                        .entry(meta.branch)
                        .and_modify(|cur| {
                            if meta.attempt < cur.0 {
                                *cur = (meta.attempt, cid.clone());
                            }
                        })
                        .or_insert((meta.attempt, cid.clone()));
                }
            }
            if next_per_branch.is_empty() {
                break;
            }

            let (wave_expl, rhai_prune) =
                self.rhai_wave_controls(env, beta, wave, stall_waves, next_per_branch.len())?;
            let wave_base_prune = rhai_prune
                .unwrap_or_else(|| {
                    if self.policy.rhai_script.is_some()
                        && !self.policy.parameters.contains_key("prune_ratio")
                    {
                        // Allow Rhai scripts returning only `exploration_coeff` to induce pruning
                        // when lowering exploration below 1.0.
                        (1.0 - wave_expl.min(1.0)).clamp(0.0, 0.90)
                    } else {
                        base_prune
                    }
                })
                .clamp(0.0, 0.95);

            // Rank branches by latest valid score on that branch, breaking ties via operator_weights affinity.
            let mut ranked: Vec<(usize, f64, f64, bool, String)> = next_per_branch
                .into_iter()
                .map(|(branch, (_att, cid))| {
                    let branch_obs: Vec<_> = env
                        .observed()
                        .values()
                        .filter(|o| o.branch == branch)
                        .collect();
                    let best_branch = branch_obs
                        .iter()
                        .filter(|o| o.valid)
                        .map(|o| o.score)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let any_recoverable = branch_obs
                        .iter()
                        .any(|o| !o.valid && o.outcome_class.is_recoverable());
                    let rank_score = if best_branch.is_finite() {
                        best_branch
                    } else if any_recoverable {
                        env.baseline_score() - 1e-3
                    } else {
                        f64::NEG_INFINITY
                    };
                    let affinity = env
                        .meta(&cid)
                        .map_or(0.0, |m| self.node_operator_affinity(&m.tags));
                    (branch, rank_score, affinity, !branch_obs.is_empty(), cid)
                })
                .collect();
            ranked.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });

            let effective_prune = wave_base_prune * (1.0 - beta);
            let keep_frac = (1.0 - effective_prune).clamp(min_keep_frac, 1.0);
            let keep_n = ((ranked.len() as f64) * keep_frac).ceil() as usize;
            let keep_n = keep_n.max(1).min(ranked.len());
            if effective_prune > 0.0 && beta < 0.99 {
                for (branch, _, _, _opened, _) in ranked.iter().skip(keep_n) {
                    pruned_branches.insert(*branch);
                }
            }
            let wave_cells: Vec<String> = ranked
                .into_iter()
                .take(keep_n)
                .filter(|(branch, score, _, opened, _)| {
                    if !*opened || beta >= 0.99 || effective_prune <= 0.0 {
                        return true;
                    }
                    // Keep branch if valid or top-ranked; prune permanently otherwise.
                    let keep = score.is_finite() || effective_prune < 0.5;
                    if !keep {
                        pruned_branches.insert(*branch);
                    }
                    keep
                })
                .map(|(_, _, _, _, cid)| cid)
                .collect();

            if wave_cells.is_empty() {
                break;
            }
            let _wave_obs = env.probe_batch(&wave_cells, None)?;

            let cur_best = env.best_so_far();
            let improved = match (prev_best, cur_best) {
                (None, Some(_)) => true,
                (Some(pb), Some(cb)) => cb > pb + 1e-12,
                _ => false,
            };
            if improved {
                stall_waves = 0;
                prev_best = cur_best;
            } else {
                stall_waves += 1;
            }

            if beta < 1.0
                && stop_gain_margin > 0.0
                && cur_best
                    .is_some_and(|cb| cb >= env.baseline_score() + stop_gain_margin / (0.25 + beta))
                && stall_waves >= 1
            {
                break;
            }
            if beta < 1.0 && stall_waves >= max_stall_waves {
                break;
            }
        }

        Ok(summarize_env(env, env.target_score()))
    }
}

fn summarize_env(env: &TraceEnv, target: f64) -> ReplayRunResult {
    let best = env.best_so_far();
    ReplayRunResult {
        best,
        total_budget: env.budget_spent(),
        reached_target: best.is_some_and(|b| b >= target - 1e-9),
        decision_rounds: env.decision_rounds(),
        effective_sequential_rounds: env.effective_sequential_rounds(),
        batch_sizes: env.batch_sizes().to_vec(),
    }
}

/// Computes normalized budget<->attainment hypervolume over `(budget, attainment, beta)` points.
#[must_use]
pub fn compute_trace_auc(pts: &[(usize, f64, f64)], ref_budget: f64) -> (f64, Vec<FrontierPoint>) {
    if ref_budget <= 0.0 || pts.is_empty() {
        return (0.0, Vec::new());
    }
    let mut best_by_budget: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for &(budget, attain, beta) in pts {
        let a = attain.clamp(0.0, 1.0);
        best_by_budget
            .entry(budget)
            .and_modify(|cur| {
                if a > cur.0 {
                    *cur = (a, beta);
                }
            })
            .or_insert((a, beta));
    }

    let mut frontier = Vec::new();
    let mut best_a = -1.0f64;
    for (budget, (attain, beta)) in best_by_budget {
        if attain > best_a {
            frontier.push(FrontierPoint {
                beta,
                total_budget: budget,
                attainment: attain,
            });
            best_a = attain;
        }
    }

    let mut hv = 0.0;
    let mut prev_a = 0.0;
    for pt in &frontier {
        hv += (pt.attainment - prev_a) * (ref_budget - pt.total_budget as f64).max(0.0);
        prev_a = pt.attainment;
    }
    ((hv / ref_budget).clamp(0.0, 1.0), frontier)
}

struct TraceSweepAccum {
    run_best: f64,
    scorable: bool,
    n_eval: usize,
    pts: Vec<(usize, f64, f64)>,
    pen_ratios: Vec<f64>,
}

fn trace_score_floor(trace: &TraceWorld) -> f64 {
    let min_valid = trace
        .nodes
        .iter()
        .filter(|n| n.evaluated && n.valid && n.score.is_finite())
        .map(|n| n.score)
        .fold(f64::INFINITY, f64::min);
    if min_valid.is_finite() {
        min_valid.min(trace.baseline_score)
    } else {
        trace.baseline_score
    }
}

fn normalized_attainment(best: Option<f64>, run_best: f64, floor: f64) -> (f64, bool) {
    if !run_best.is_finite() {
        return (0.0, false);
    }
    let span = run_best - floor;
    let scorable = run_best > 0.0 || span > 1e-12;
    if !scorable {
        return (0.0, false);
    }
    let Some(b) = best.filter(|v| v.is_finite()) else {
        // Zero valid probes always score 0.0 attainment (never fabricate 0.0 > negative floor).
        return (0.0, true);
    };
    if run_best > 0.0 {
        ((b / run_best).clamp(0.0, 1.0), true)
    } else {
        (((b - floor) / span).clamp(0.0, 1.0), true)
    }
}

/// Minimum historical evaluated nodes required for IPS off-policy promotion.
const MIN_IPS_NODES: usize = 4;
/// Floor applied to behavior propensity `pi_beh` before computing importance ratios.
const IPS_BEHAVIOR_FLOOR: f64 = 0.05;
/// Lower clip bound on non-zero propensity weights `w_i`.
const IPS_WEIGHT_MIN: f64 = 0.1;
/// Upper clip bound on propensity weights `w_i`.
const IPS_WEIGHT_MAX: f64 = 10.0;

struct SweepWithVisits {
    report: DreamReplayReport,
    node_visits: BTreeMap<String, usize>,
    scorable_nodes: Vec<(String, f64)>,
}

/// Self-normalized Hájek IPS evaluation result (`sum(w_i * r_i) / sum(w_i)`) plus Kish ESS.
struct HajekIpsEstimate {
    value: f64,
    ess: f64,
}

/// Computes clipped propensity weights `w_i = clamp(pi_cand / max(pi_beh, 0.05), 0.1, 10.0)`
/// across visited historical trace nodes, returning the self-normalized Hájek IPS expected reward
/// `sum(w_i * r_i) / sum(w_i)` and Kish effective sample size `ESS = (sum w_i)^2 / sum(w_i^2)`.
#[must_use]
fn compute_hajek_ips_and_ess(
    scorable_nodes: &[(String, f64)],
    policy_visits: &BTreeMap<String, usize>,
) -> HajekIpsEstimate {
    let n_nodes = scorable_nodes.len();
    if n_nodes == 0 {
        return HajekIpsEstimate {
            value: 0.0,
            ess: 0.0,
        };
    }
    let total_visits: usize = scorable_nodes
        .iter()
        .map(|(k, _)| policy_visits.get(k).copied().unwrap_or(0))
        .sum();
    if total_visits == 0 {
        return HajekIpsEstimate {
            value: 0.0,
            ess: 0.0,
        };
    }
    let pi_beh = (1.0 / n_nodes as f64).max(IPS_BEHAVIOR_FLOOR);
    let mut sum_w = 0.0;
    let mut sum_w2 = 0.0;
    let mut sum_wr = 0.0;
    for (key, reward_i) in scorable_nodes {
        let visits = policy_visits.get(key).copied().unwrap_or(0);
        if visits == 0 {
            continue;
        }
        let pi_eval = visits as f64 / total_visits as f64;
        let w = (pi_eval / pi_beh).clamp(IPS_WEIGHT_MIN, IPS_WEIGHT_MAX);
        sum_w += w;
        sum_w2 += w * w;
        if reward_i.is_finite() {
            sum_wr += w * reward_i;
        }
    }
    let value = if sum_w > 0.0 && sum_wr.is_finite() {
        sum_wr / sum_w
    } else {
        0.0
    };
    let ess = if sum_w2 > 0.0 && sum_w.is_finite() && sum_w2.is_finite() {
        (sum_w * sum_w) / sum_w2
    } else {
        0.0
    };
    HajekIpsEstimate { value, ess }
}

/// Evaluates `policy` over the 5-point `DREAM_BETA_GRID` across all traces in `traces`.
pub fn evaluate_policy_beta_sweep(
    policy: &dyn DreamPolicy,
    traces: &[TraceWorld],
    cfg: DreamReplayConfig,
) -> Result<DreamReplayReport> {
    Ok(evaluate_policy_beta_sweep_with_visits(policy, traces, cfg)?.report)
}

fn evaluate_policy_beta_sweep_with_visits(
    policy: &dyn DreamPolicy,
    traces: &[TraceWorld],
    cfg: DreamReplayConfig,
) -> Result<SweepWithVisits> {
    let mut per_trace_pts: BTreeMap<String, TraceSweepAccum> = BTreeMap::new();
    let mut trace_node_rewards: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
    let mut node_visits: BTreeMap<String, usize> = BTreeMap::new();
    let mut beta_points = Vec::with_capacity(DREAM_BETA_GRID.len());

    for (idx, trace) in traces.iter().enumerate() {
        let trace_name = format!("{}:c{}#{}", trace.run_id, trace.cycle, idx);
        let floor = trace_score_floor(trace);
        let entries: Vec<(String, f64)> = trace
            .nodes
            .iter()
            .filter(|n| n.evaluated)
            .map(|n| {
                let (attain, _) =
                    normalized_attainment(n.valid.then_some(n.score), trace.best_score, floor);
                (format!("{idx}:{}", n.id), attain)
            })
            .collect();
        trace_node_rewards.insert(trace_name, entries);
    }

    for &beta in &DREAM_BETA_GRID {
        let mut budget_sum = 0.0;
        let mut attain_sum = 0.0;
        let mut seq_sum = 0.0;
        let mut n_reached = 0usize;
        let mut n_ok = 0usize;

        for (idx, trace) in traces.iter().enumerate() {
            let trace_name = format!("{}:c{}#{}", trace.run_id, trace.cycle, idx);
            let run_best = trace.best_score;
            let n_eval = trace.evaluated_count();
            let floor = trace_score_floor(trace);
            let resolved = resolve_replay_grid_plan(policy.plan_grid(trace), trace);
            if resolved.out_of_support {
                // Penalize out-of-support grid requests with 0.0 attainment & full penalty so
                // a policy cannot cherry-pick easy large traces by skipping smaller hard traces.
                let (_, scorable) = normalized_attainment(None, run_best, floor);
                let slot = per_trace_pts
                    .entry(trace_name)
                    .or_insert_with(|| TraceSweepAccum {
                        run_best,
                        scorable,
                        n_eval,
                        pts: Vec::new(),
                        pen_ratios: Vec::new(),
                    });
                slot.scorable |= scorable;
                slot.pts.push((n_eval, 0.0, beta));
                slot.pen_ratios.push(1.0);
                budget_sum += n_eval as f64;
                seq_sum += n_eval as f64;
                n_ok += 1;
                continue;
            }
            let mut env = TraceEnv::replay(
                trace.clone(),
                cfg.max_workers.max(1),
                Some(resolved.effective),
            );
            let res = policy.solve(&mut env, beta)?;
            for node_id in env.observed().keys() {
                let key = format!("{idx}:{node_id}");
                *node_visits.entry(key).or_insert(0) += 1;
            }
            let (attain, scorable) = normalized_attainment(res.best, run_best, floor);
            if scorable && res.reached_target {
                n_reached += 1;
            }
            budget_sum += res.total_budget as f64;
            attain_sum += attain;
            seq_sum += res.effective_sequential_rounds as f64;
            n_ok += 1;

            let slot = per_trace_pts
                .entry(trace_name)
                .or_insert_with(|| TraceSweepAccum {
                    run_best,
                    scorable,
                    n_eval,
                    pts: Vec::new(),
                    pen_ratios: Vec::new(),
                });
            slot.scorable |= scorable;
            slot.pts.push((res.total_budget, attain, beta));
            if res.total_budget > 0 {
                slot.pen_ratios
                    .push(res.effective_sequential_rounds as f64 / res.total_budget as f64);
            }
        }

        let denom = n_ok.max(1) as f64;
        beta_points.push(BetaSweepPoint {
            beta,
            mean_budget: budget_sum / denom,
            mean_attainment: attain_sum / denom,
            mean_sequential_rounds: seq_sum / denom,
            n_reached,
            n_traces: n_ok,
        });
    }

    let mut per_trace = Vec::new();
    let mut scorable_nodes = Vec::new();
    for (
        name,
        TraceSweepAccum {
            run_best,
            scorable,
            n_eval,
            pts,
            pen_ratios,
        },
    ) in per_trace_pts
    {
        if !run_best.is_finite() || !scorable || n_eval < MIN_EVAL_FOR_AUC {
            continue;
        }
        if let Some(entries) = trace_node_rewards.get(&name) {
            scorable_nodes.extend(entries.iter().cloned());
        }
        let (auc, frontier) = compute_trace_auc(&pts, n_eval as f64);
        let parallel_penalty = if pen_ratios.is_empty() {
            1.0
        } else {
            pen_ratios.iter().sum::<f64>() / pen_ratios.len() as f64
        };
        per_trace.push(TraceReplaySummary {
            name,
            run_best,
            n_evaluated: n_eval,
            auc,
            parallel_penalty,
            frontier,
        });
    }

    if per_trace.is_empty() {
        return Ok(SweepWithVisits {
            report: DreamReplayReport {
                policy_id: policy.id().to_owned(),
                mean_auc: 0.0,
                parallel_penalty: 1.0,
                parallelism_weight: cfg.parallelism_penalty_weight,
                reward: -cfg.parallelism_penalty_weight,
                n_traces_scored: 0,
                beta_points,
                per_trace,
            },
            node_visits,
            scorable_nodes,
        });
    }

    let n = per_trace.len() as f64;
    let mean_auc = per_trace.iter().map(|t| t.auc).sum::<f64>() / n;
    let parallel_penalty = per_trace.iter().map(|t| t.parallel_penalty).sum::<f64>() / n;
    let reward = mean_auc - cfg.parallelism_penalty_weight * parallel_penalty;

    Ok(SweepWithVisits {
        report: DreamReplayReport {
            policy_id: policy.id().to_owned(),
            mean_auc,
            parallel_penalty,
            parallelism_weight: cfg.parallelism_penalty_weight,
            reward,
            n_traces_scored: per_trace.len(),
            beta_points,
            per_trace,
        },
        node_visits,
        scorable_nodes,
    })
}

/// Evaluates `candidate` against `incumbent` on the identical `traces` pool using a
/// self-normalized Hájek IPS estimator (`sum(w_i * r_i) / sum(w_i)`) and Kish effective
/// sample size (`ESS`) guarding against off-policy survivor bias.
///
/// Promotes ONLY when `n_traces_scored > 0`, `n_nodes >= 4`, `reward_delta > margin`,
/// `ips_reward_delta > margin`, and `effective_sample_size >= (0.25 * n_nodes).max(4.0)`.
pub fn compare_policies_on_traces(
    candidate: &StrategyPolicy,
    incumbent: &StrategyPolicy,
    traces: &[TraceWorld],
    cfg: DreamReplayConfig,
) -> Result<DreamReplayComparison> {
    let cand_policy = StrategyDreamPolicy::new(candidate.clone());
    let inc_policy = StrategyDreamPolicy::new(incumbent.clone());
    let cand_sweep = evaluate_policy_beta_sweep_with_visits(&cand_policy, traces, cfg)?;
    let inc_sweep = evaluate_policy_beta_sweep_with_visits(&inc_policy, traces, cfg)?;
    let cand_rep = cand_sweep.report;
    let inc_rep = inc_sweep.report;
    let delta = cand_rep.reward - inc_rep.reward;

    let n_nodes = cand_sweep.scorable_nodes.len();
    let cand_ips = compute_hajek_ips_and_ess(&cand_sweep.scorable_nodes, &cand_sweep.node_visits);
    let inc_ips = compute_hajek_ips_and_ess(&inc_sweep.scorable_nodes, &inc_sweep.node_visits);
    let effective_sample_size = cand_ips.ess;
    let cand_hajek_reward =
        cand_ips.value - cfg.parallelism_penalty_weight * cand_rep.parallel_penalty;
    let inc_hajek_reward =
        inc_ips.value - cfg.parallelism_penalty_weight * inc_rep.parallel_penalty;
    let ips_reward_delta = if cand_hajek_reward.is_finite() && inc_hajek_reward.is_finite() {
        cand_hajek_reward - inc_hajek_reward
    } else {
        0.0
    };
    let min_ess = if n_nodes >= MIN_IPS_NODES {
        (n_nodes as f64 * 0.25).max(4.0)
    } else {
        f64::INFINITY
    };
    let margin = cfg.min_promotion_margin.max(0.0);
    let should_promote = cand_rep.n_traces_scored > 0
        && inc_rep.n_traces_scored > 0
        && n_nodes >= MIN_IPS_NODES
        && delta > margin
        && ips_reward_delta > 0.0
        && ips_reward_delta > margin
        && effective_sample_size >= min_ess;

    let reason = if cand_rep.n_traces_scored == 0 {
        "no scorable traces (need run_best > 0 and >= 2 evaluated nodes)".to_owned()
    } else if n_nodes < MIN_IPS_NODES {
        format!(
            "off-policy IPS blocked promotion: only {n_nodes} evaluated node(s) (< {MIN_IPS_NODES} minimum)"
        )
    } else if effective_sample_size < min_ess {
        format!(
            "off-policy IPS blocked promotion: Kish ESS {effective_sample_size:.2} < min_ess {min_ess:.2} (survivor bias guard, raw_delta={delta:+.4}, hajek_ips_delta={ips_reward_delta:+.4})"
        )
    } else if should_promote {
        format!(
            "candidate replay reward {:.4} strictly beat incumbent {:.4} (raw={delta:+.4}, hajek_ips={ips_reward_delta:+.4}, ESS={effective_sample_size:.2}/{n_nodes} across {} trace(s))",
            cand_rep.reward, inc_rep.reward, cand_rep.n_traces_scored
        )
    } else {
        format!(
            "candidate replay reward {:.4} did not beat incumbent {:.4} (raw={delta:+.4}, hajek_ips={ips_reward_delta:+.4}, ESS={effective_sample_size:.2})",
            cand_rep.reward, inc_rep.reward
        )
    };
    Ok(DreamReplayComparison {
        candidate: cand_rep,
        incumbent: inc_rep,
        reward_delta: delta,
        ips_reward_delta,
        effective_sample_size,
        should_promote,
        reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dream::directions::OutcomeClass;
    use crate::dream::trace::TraceNode;
    use chrono::Utc;

    fn sample_trace_with_winning_branch() -> TraceWorld {
        // 4 branches x 4 attempts (16 nodes). Branch 0 quickly reaches 10.0 at attempt 1;
        // Branches 1..3 remain weak (~1.0..2.0). A pruning policy beats exhaustive parallel_refine.
        let mut nodes = Vec::new();
        let mut seq = 0usize;
        for b in 0..4 {
            for a in 0..4 {
                let id = format!("b{b}_a{a}");
                let parent_id = (a > 0).then(|| format!("b{b}_a{}", a - 1));
                let score = match (b, a) {
                    (0, 0) => 5.0,
                    (0, 1) => 10.0,
                    (0, 2) => 10.0,
                    (0, 3) => 10.0,
                    _ => 1.0 + 0.1 * a as f64,
                };
                nodes.push(TraceNode {
                    id,
                    branch: b,
                    seq,
                    attempt: a,
                    parent_id,
                    score,
                    valid: true,
                    evaluated: true,
                    outcome_class: OutcomeClass::Success,
                    direction_id: Some(format!("dir_{b}")),
                    mechanism: format!("mech_{b}"),
                    tags: Vec::new(),
                    cost_usd: 0.01,
                });
                seq += 1;
            }
        }
        TraceWorld {
            schema_version: 1,
            run_id: "replay-bench".into(),
            cycle: 1,
            task_name: "two_peak".into(),
            baseline_score: 1.0,
            best_score: 10.0,
            nodes,
            created_at: Utc::now(),
        }
    }

    #[test]
    fn pruning_policy_strictly_beats_exhaustive_incumbent_on_five_point_beta_sweep() {
        let trace = sample_trace_with_winning_branch();
        let incumbent = StrategyPolicy {
            id: "incumbent".into(),
            name: "exhaustive".into(),
            version: 1,
            prompt_template: None,
            operator_weights: BTreeMap::new(),
            exploration_coeff: 1.0,
            rhai_script: None,
            parameters: BTreeMap::from([("prune_ratio".into(), 0.0)]),
            score: None,
        };
        let candidate = StrategyPolicy {
            id: "pruned".into(),
            name: "adaptive_prune".into(),
            version: 2,
            prompt_template: None,
            operator_weights: BTreeMap::new(),
            exploration_coeff: 1.0,
            rhai_script: None,
            parameters: BTreeMap::from([
                ("prune_ratio".into(), 0.75),
                ("min_keep_fraction".into(), 0.25),
                ("max_stall_waves".into(), 2.0),
            ]),
            score: None,
        };
        let cmp = compare_policies_on_traces(
            &candidate,
            &incumbent,
            &[trace],
            DreamReplayConfig::default(),
        )
        .expect("replay comparison");
        assert_eq!(cmp.candidate.beta_points.len(), 5);
        assert!(
            cmp.candidate.mean_auc > cmp.incumbent.mean_auc,
            "expected pruning AUC ({}) > exhaustive AUC ({})",
            cmp.candidate.mean_auc,
            cmp.incumbent.mean_auc
        );
        assert!(cmp.should_promote, "expected promotion: {}", cmp.reason);
        assert!(cmp.reward_delta > 0.0);
        assert!(cmp.ips_reward_delta > 0.0);
        assert!(cmp.effective_sample_size >= 4.0);
    }

    #[test]
    fn ips_blocks_low_ess_survivor_bias_and_small_traces() {
        let trace = sample_trace_with_winning_branch();
        let incumbent = StrategyPolicy {
            id: "incumbent".into(),
            name: "exhaustive".into(),
            version: 1,
            prompt_template: None,
            operator_weights: BTreeMap::new(),
            exploration_coeff: 1.0,
            rhai_script: None,
            parameters: BTreeMap::from([("prune_ratio".into(), 0.0)]),
            score: None,
        };
        // Narrow cherry-picker that only probes 2 nodes (branch 0, depth 0..1) out of 16.
        let cherry_picker = StrategyPolicy {
            id: "cherry".into(),
            name: "cherry_picker".into(),
            version: 2,
            prompt_template: None,
            operator_weights: BTreeMap::new(),
            exploration_coeff: 1.0,
            rhai_script: None,
            parameters: BTreeMap::from([
                ("branch_count".into(), 1.0),
                ("refine_count".into(), 1.0),
            ]),
            score: None,
        };
        let cmp = compare_policies_on_traces(
            &cherry_picker,
            &incumbent,
            &[trace],
            DreamReplayConfig::default(),
        )
        .expect("ips comparison");
        assert!(
            cmp.effective_sample_size < 4.0,
            "expected low ESS for 2/16 cherry-picker, got {}",
            cmp.effective_sample_size
        );
        assert!(
            !cmp.should_promote,
            "low-ESS cherry-picker must be blocked: {}",
            cmp.reason
        );

        // Fewer than 4 evaluated nodes must also block promotion.
        let tiny_trace = TraceWorld {
            schema_version: 1,
            run_id: "tiny".into(),
            cycle: 1,
            task_name: "tiny".into(),
            baseline_score: 1.0,
            best_score: 10.0,
            nodes: vec![
                TraceNode {
                    id: "b0_a0".into(),
                    branch: 0,
                    seq: 0,
                    attempt: 0,
                    parent_id: None,
                    score: 10.0,
                    valid: true,
                    evaluated: true,
                    outcome_class: OutcomeClass::Success,
                    direction_id: None,
                    mechanism: "m0".into(),
                    tags: Vec::new(),
                    cost_usd: 0.01,
                },
                TraceNode {
                    id: "b1_a0".into(),
                    branch: 1,
                    seq: 1,
                    attempt: 0,
                    parent_id: None,
                    score: 1.0,
                    valid: true,
                    evaluated: true,
                    outcome_class: OutcomeClass::Success,
                    direction_id: None,
                    mechanism: "m1".into(),
                    tags: Vec::new(),
                    cost_usd: 0.01,
                },
            ],
            created_at: Utc::now(),
        };
        let tiny_cmp = compare_policies_on_traces(
            &cherry_picker,
            &incumbent,
            &[tiny_trace],
            DreamReplayConfig::default(),
        )
        .expect("tiny comparison");
        assert!(!tiny_cmp.should_promote);

        // Large-trace survivor bias: 4 cherry-picked nodes out of 1,000 must fail
        // `min_ess = (1000 * 0.25).max(4.0) = 250.0` (ESS <= 4.0 < 250.0).
        let mut large_nodes = Vec::with_capacity(1000);
        let mut seq = 0usize;
        for b in 0..250 {
            for a in 0..4 {
                large_nodes.push(TraceNode {
                    id: format!("b{b}_a{a}"),
                    branch: b,
                    seq,
                    attempt: a,
                    parent_id: (a > 0).then(|| format!("b{b}_a{}", a - 1)),
                    score: if b == 0 { 10.0 } else { 1.0 },
                    valid: true,
                    evaluated: true,
                    outcome_class: OutcomeClass::Success,
                    direction_id: None,
                    mechanism: format!("m{b}"),
                    tags: Vec::new(),
                    cost_usd: 0.01,
                });
                seq += 1;
            }
        }
        let large_trace = TraceWorld {
            schema_version: 1,
            run_id: "large-1000".into(),
            cycle: 1,
            task_name: "survivor_1000".into(),
            baseline_score: 1.0,
            best_score: 10.0,
            nodes: large_nodes,
            created_at: Utc::now(),
        };
        let four_of_thousand = StrategyPolicy {
            id: "four-of-thousand".into(),
            name: "four_of_thousand".into(),
            version: 3,
            prompt_template: None,
            operator_weights: BTreeMap::new(),
            exploration_coeff: 1.0,
            rhai_script: None,
            parameters: BTreeMap::from([
                ("branch_count".into(), 1.0),
                ("refine_count".into(), 3.0),
            ]),
            score: None,
        };
        let large_cmp = compare_policies_on_traces(
            &four_of_thousand,
            &incumbent,
            &[large_trace],
            DreamReplayConfig::default(),
        )
        .expect("large survivor comparison");
        assert!(
            large_cmp.effective_sample_size <= 4.01,
            "expected ESS <= 4.0 for 4/1000 nodes, got {}",
            large_cmp.effective_sample_size
        );
        assert!(
            !large_cmp.should_promote,
            "4-of-1000 cherry-picking must be rejected by proportional min_ess=250: {}",
            large_cmp.reason
        );
    }
}
