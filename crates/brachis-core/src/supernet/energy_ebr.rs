//! Energy-Based Reasoner (EBR) latent state, Riemannian optimization, convergence supervision,
//! and SXM niche/slot routing (arXiv:2611.08977).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Dimensionality of the normalized supernet latent energy state.
pub const ENERGY_DIM: usize = 8;
/// Maximum number of recent RMS-normalized states retained per trajectory slot.
pub const HISTORY_CAP: usize = 4;
const CALIBRATION_CAP: usize = 32;
const MAX_PARAM_ABS: f64 = 5.0;
const MAX_GRAD_ABS: f64 = 4.0;
const DEFAULT_DELTA_CONV: f64 = 0.08;
const DEFAULT_KAPPA: f64 = 0.05;
const DEFAULT_TAU_GRAD: f64 = 0.15;
const DEFAULT_LAMBDA_CONV: f64 = 0.5;
const DEFAULT_LR: f64 = 0.05;

/// Activation applied to per-coordinate affine energy terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergyActivation {
    /// Linear unary energy `w_i * z_i + b_i`.
    Linear,
    /// Smooth softplus unary energy `ln(1 + exp(w_i * z_i + b_i))`.
    #[default]
    Softplus,
}

/// Ordered 8-dimensional latent state summarizing live search dynamics:
/// `[gap_eta_norm, ast_size_ratio_norm, compile_tax_share, stepping_stone_deficit,
///   stagnation_norm, diversity_deficit, accept_deficit, pregate_flag]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LatentState {
    /// Raw latent coordinate vector prior to RMS sphere projection.
    pub raw: [f64; ENERGY_DIM],
}

/// Typed input bundle for building the live 8-dimensional decision/commit latent state vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionLatentInput {
    /// Optional gap ratio `eta = incumbent_steady_ms / target_steady_ms`.
    pub gap_ratio_eta: Option<f64>,
    /// Live AST/code size ratio of current candidate/champion relative to seed (`1.0` = parity).
    pub ast_size_ratio: f64,
    /// Measured compile/import tax share in `[0.0, 100.0]`.
    pub compile_tax_pct: f64,
    /// Rolling-window stepping-stone hit rate in `[0.0, 1.0]`.
    pub stepping_stone_hit_rate: f64,
    /// Consecutive stagnation steps.
    pub stagnation_steps: u64,
    /// Normalized archive diversity in `[0.0, 1.0]`.
    pub diversity: f64,
    /// Cumulative acceptance rate in `[0.0, 1.0]`.
    pub accepted_rate: f64,
    /// Whether the evaluated attempt was rejected by PreGate (`false` at decision time).
    pub pregate_rejected: bool,
}

/// Builds a bounded 8-dimensional latent state vector using live `ast_size_ratio` and
/// `stepping_stone_hit_rate` features (zero hardcoded placeholder constants).
#[must_use]
pub fn build_decision_latent_vector(input: &DecisionLatentInput) -> [f64; ENERGY_DIM] {
    let gap = input
        .gap_ratio_eta
        .filter(|e| e.is_finite())
        .map_or(0.5, |e| ((e - 1.0) / 2.0).clamp(0.0, 1.0));
    let ast_ratio_norm = if input.ast_size_ratio.is_finite() {
        (input.ast_size_ratio.max(0.0) / 2.5).clamp(0.0, 1.0)
    } else {
        0.4
    };
    let norm_tax = if input.compile_tax_pct.is_finite() {
        (input.compile_tax_pct / 100.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let hit_deficit = if input.stepping_stone_hit_rate.is_finite() {
        1.0 - input.stepping_stone_hit_rate.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let stag = (input.stagnation_steps as f64 / 20.0).clamp(0.0, 1.0);
    let div_deficit = if input.diversity.is_finite() {
        1.0 - input.diversity.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let acc_deficit = if input.accepted_rate.is_finite() {
        1.0 - input.accepted_rate.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let pregate_f = if input.pregate_rejected { 1.0 } else { 0.0 };
    [
        gap,
        ast_ratio_norm,
        norm_tax,
        hit_deficit,
        stag,
        div_deficit,
        acc_deficit,
        pregate_f,
    ]
}

impl Default for LatentState {
    fn default() -> Self {
        Self {
            raw: [0.0; ENERGY_DIM],
        }
    }
}

impl LatentState {
    /// Creates a new latent state from raw feature coordinates.
    #[must_use]
    pub const fn new(raw: [f64; ENERGY_DIM]) -> Self {
        Self { raw }
    }

    /// Projects this latent state onto the unit-RMS sphere.
    #[must_use]
    pub fn normalized(&self) -> [f64; ENERGY_DIM] {
        project_rms_sphere(self.raw)
    }
}

/// Projects `z` onto the sphere whose root-mean-square magnitude equals `1.0`.
/// Falls back to `[1.0, 0.0, ...]` when the vector has zero or non-finite norm.
#[must_use]
pub fn project_rms_sphere(z: [f64; ENERGY_DIM]) -> [f64; ENERGY_DIM] {
    let mut fallback = [0.0; ENERGY_DIM];
    fallback[0] = 1.0;
    if z.iter().any(|v| !v.is_finite()) {
        return fallback;
    }
    let sum_sq: f64 = z.iter().map(|v| v * v).sum();
    let rms = (sum_sq / ENERGY_DIM as f64).sqrt();
    if !rms.is_finite() || rms <= 1e-12 {
        return fallback;
    }
    let inv_rms = 1.0 / rms;
    let mut out = [0.0; ENERGY_DIM];
    for (dst, src) in out.iter_mut().zip(z.iter()) {
        *dst = src * inv_rms;
    }
    out
}

/// Calibration sample pairing a predicted convergence probability with an observed gain outcome.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSample {
    /// Predicted convergence probability `p_n` in `(0, 1)`.
    pub predicted_prob: f64,
    /// Whether the step produced a verified objective improvement.
    pub verified_gain: bool,
}

/// Per-slot EBR optimization trajectory state.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrajectorySlot {
    /// Rolling window of up to [`HISTORY_CAP`] RMS-normalized latent states.
    pub history: Vec<[f64; ENERGY_DIM]>,
    /// Initial energy anchored when this trajectory slot first recorded a finite step.
    #[serde(default)]
    pub initial_energy: Option<f64>,
    /// Most recent energy value `E(z)`.
    pub energy: f64,
    /// Most recent Riemannian tangent gradient L2 norm.
    pub grad_norm: f64,
    /// Currently assigned niche identifier via reverse SXM, if any.
    pub assigned_niche: Option<String>,
    /// Whether this slot currently passes calibrated early-stop criteria.
    pub converged: bool,
    /// Most recent trajectory segment residual.
    pub last_residual: f64,
    /// Most recent predicted convergence probability `p_n`.
    pub last_convergence_prob: f64,
    /// Recent slot-local verified gain calibration outcomes.
    #[serde(default)]
    pub verified_gain_history: Vec<CalibrationSample>,
}

/// Online-adaptive Energy-Based Reasoner state shared across supernet scheduling steps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EbrEnergyState {
    /// Per-coordinate linear/softplus unary weights.
    pub weights: [f64; ENERGY_DIM],
    /// Per-coordinate unary bias offsets.
    pub bias: [f64; ENERGY_DIM],
    /// Symmetric pairwise coupling matrix `J`.
    pub coupling: [[f64; ENERGY_DIM]; ENERGY_DIM],
    /// Unary energy activation function.
    pub activation: EnergyActivation,
    /// Convergence residual threshold `delta_conv`.
    pub delta_conv: f64,
    /// Convergence probability temperature `kappa`.
    pub kappa: f64,
    /// Riemannian tangent gradient norm threshold `tau_grad`.
    pub tau_grad: f64,
    /// Loss multiplier for convergence supervision BCE.
    pub lambda_conv: f64,
    /// Online gradient step size.
    pub lr: f64,
    /// Active trajectory states keyed by slot index.
    pub trajectories: BTreeMap<usize, TrajectorySlot>,
    /// Pool of niches already assigned under the active SXM quota cycle.
    pub sxm_assigned_niches: BTreeSet<String>,
    /// Total known niche count for SXM 75% quota resets.
    pub sxm_total_niches: usize,
    /// Global verified gain calibration history preventing uncalibrated false-minimum halting.
    #[serde(default)]
    pub verified_gain_history: Vec<CalibrationSample>,
    /// Number of online updates applied.
    #[serde(default)]
    pub updates_applied: u64,
}

impl Default for EbrEnergyState {
    fn default() -> Self {
        Self {
            weights: [0.45, 0.35, 0.25, 0.2, 0.3, 0.25, 0.4, 0.2],
            bias: [0.0; ENERGY_DIM],
            coupling: [[0.0; ENERGY_DIM]; ENERGY_DIM],
            activation: EnergyActivation::Softplus,
            delta_conv: DEFAULT_DELTA_CONV,
            kappa: DEFAULT_KAPPA,
            tau_grad: DEFAULT_TAU_GRAD,
            lambda_conv: DEFAULT_LAMBDA_CONV,
            lr: DEFAULT_LR,
            trajectories: BTreeMap::new(),
            sxm_assigned_niches: BTreeSet::new(),
            sxm_total_niches: 0,
            verified_gain_history: Vec::new(),
            updates_applied: 0,
        }
    }
}

impl EbrEnergyState {
    /// Creates a new default EBR energy state with calibrated priors.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates scalar energy `E(z)` using the symmetrized coupling matrix.
    #[must_use]
    pub fn energy(&self, z: &[f64; ENERGY_DIM]) -> f64 {
        let mut unary = 0.0;
        let mut quad = 0.0;
        for i in 0..ENERGY_DIM {
            let u = self.weights[i] * z[i] + self.bias[i];
            unary += match self.activation {
                EnergyActivation::Linear => u,
                EnergyActivation::Softplus => softplus(u),
            };
            for j in 0..ENERGY_DIM {
                quad += 0.5 * (self.coupling[i][j] + self.coupling[j][i]) * z[i] * z[j];
            }
        }
        let total = unary + 0.5 * quad;
        if total.is_finite() { total } else { 0.0 }
    }

    /// Computes the exact Euclidean gradient `dE / dz`.
    #[must_use]
    pub fn euclidean_grad(&self, z: &[f64; ENERGY_DIM]) -> [f64; ENERGY_DIM] {
        let mut grad = [0.0; ENERGY_DIM];
        for (i, g) in grad.iter_mut().enumerate() {
            let u = self.weights[i] * z[i] + self.bias[i];
            let unary_deriv = match self.activation {
                EnergyActivation::Linear => self.weights[i],
                EnergyActivation::Softplus => sigmoid(u) * self.weights[i],
            };
            let coup: f64 = z
                .iter()
                .enumerate()
                .map(|(j, &zj)| 0.5 * (self.coupling[i][j] + self.coupling[j][i]) * zj)
                .sum();
            let val = unary_deriv + coup;
            *g = if val.is_finite() { val } else { 0.0 };
        }
        grad
    }

    /// Projects the Euclidean gradient onto the tangent plane orthogonal to `z`:
    /// `(I - z z^T / ||z||^2) g`.
    #[must_use]
    pub fn tangent_grad(&self, z: &[f64; ENERGY_DIM]) -> [f64; ENERGY_DIM] {
        let g = self.euclidean_grad(z);
        let norm_sq = dot(z, z);
        if !norm_sq.is_finite() || norm_sq <= 1e-18 {
            return [0.0; ENERGY_DIM];
        }
        let coeff = dot(z, &g) / norm_sq;
        let mut out = [0.0; ENERGY_DIM];
        for i in 0..ENERGY_DIM {
            out[i] = g[i] - coeff * z[i];
        }
        out
    }

    /// Computes mean RMS step residual across consecutive states (`1.0` if `< 2` states).
    #[must_use]
    pub fn segment_residual(history: &[[f64; ENERGY_DIM]]) -> f64 {
        if history.len() < 2 {
            return 1.0;
        }
        let total: f64 = history
            .windows(2)
            .map(|pair| {
                let sq: f64 = (0..ENERGY_DIM)
                    .map(|i| (pair[1][i] - pair[0][i]).powi(2))
                    .sum();
                (sq / ENERGY_DIM as f64).sqrt()
            })
            .sum();
        let mean = total / (history.len() - 1) as f64;
        if mean.is_finite() { mean } else { 1.0 }
    }

    /// Evaluates convergence probability `sigmoid((delta_conv - residual) / kappa)`.
    #[must_use]
    pub fn convergence_prob(&self, residual: f64) -> f64 {
        let r = if residual.is_finite() { residual } else { 1e6 };
        sigmoid((self.delta_conv - r) / self.kappa.max(1e-6))
    }

    /// Records a normalized trajectory step for `slot` and recomputes convergence status.
    pub fn record_step(
        &mut self,
        slot: usize,
        raw_state: [f64; ENERGY_DIM],
        assigned_niche: Option<String>,
        verified_gain: Option<bool>,
    ) -> TrajectorySlot {
        let z = project_rms_sphere(raw_state);
        let energy = self.energy(&z);
        let grad_norm = dot(&self.tangent_grad(&z), &self.tangent_grad(&z)).sqrt();
        let (delta_conv, kappa) = (self.delta_conv, self.kappa.max(1e-6));
        let entry = self.trajectories.entry(slot).or_default();
        if entry.initial_energy.is_none() && energy.is_finite() {
            entry.initial_energy = Some(energy);
        }
        push_capped(&mut entry.history, z, HISTORY_CAP);
        let residual = Self::segment_residual(&entry.history);
        let prob = sigmoid((delta_conv - residual) / kappa);
        entry.energy = energy;
        entry.grad_norm = grad_norm;
        entry.last_residual = residual;
        entry.last_convergence_prob = prob;
        if let Some(niche) = assigned_niche {
            entry.assigned_niche = Some(niche);
        }
        if let Some(gain) = verified_gain {
            let sample = CalibrationSample {
                predicted_prob: prob,
                verified_gain: gain,
            };
            push_capped(&mut entry.verified_gain_history, sample, CALIBRATION_CAP);
            push_capped(&mut self.verified_gain_history, sample, CALIBRATION_CAP);
        }
        let can_stop = self.can_early_stop(slot);
        let slot_mut = self.trajectories.entry(slot).or_default();
        slot_mut.converged = can_stop;
        slot_mut.clone()
    }

    /// Returns `true` only when gradient norm is flat, residual is below `delta_conv`,
    /// and convergence supervision history confirms the basin actually yielded verified gains.
    #[must_use]
    pub fn can_early_stop(&self, slot: usize) -> bool {
        let Some(state) = self.trajectories.get(&slot) else {
            return false;
        };
        if state.history.len() < 2
            || !state.grad_norm.is_finite()
            || state.grad_norm >= self.tau_grad
            || !state.last_residual.is_finite()
            || state.last_residual > self.delta_conv
            || !state.last_convergence_prob.is_finite()
            || state.last_convergence_prob < 0.5
        {
            return false;
        }
        let cal = if state.verified_gain_history.len() >= 2 {
            &state.verified_gain_history
        } else {
            &self.verified_gain_history
        };
        if cal.len() < 2 || !cal.iter().any(|s| s.verified_gain) {
            return false;
        }
        let high_conf: Vec<_> = cal.iter().filter(|s| s.predicted_prob >= 0.5).collect();
        high_conf.is_empty()
            || high_conf.iter().filter(|s| s.verified_gain).count() * 2 >= high_conf.len()
    }

    /// Applies an online update combining pairwise margin ranking loss on energy parameters
    /// with convergence supervision BCE on `(delta_conv, kappa)`.
    pub fn online_update(
        &mut self,
        z_better: Option<[f64; ENERGY_DIM]>,
        z_worse: Option<[f64; ENERGY_DIM]>,
        residual: f64,
        verified_gain: bool,
    ) {
        self.online_update_with_calibration(z_better, z_worse, residual, verified_gain, true);
    }

    /// Applies an online update with explicit control over appending to `verified_gain_history`,
    /// avoiding duplicate calibration entries when callers already passed `Some(gain)` to `record_step`.
    pub fn online_update_with_calibration(
        &mut self,
        z_better: Option<[f64; ENERGY_DIM]>,
        z_worse: Option<[f64; ENERGY_DIM]>,
        residual: f64,
        verified_gain: bool,
        record_calibration: bool,
    ) {
        let lr = if self.lr.is_finite() {
            self.lr.clamp(1e-5, 0.5)
        } else {
            DEFAULT_LR
        };
        if let (Some(raw_b), Some(raw_w)) = (z_better, z_worse) {
            self.apply_pairwise_margin_step(raw_b, raw_w, lr);
        }
        self.apply_convergence_bce_step(residual, verified_gain, lr, record_calibration);
        self.updates_applied = self.updates_applied.saturating_add(1);
    }

    fn apply_pairwise_margin_step(
        &mut self,
        raw_better: [f64; ENERGY_DIM],
        raw_worse: [f64; ENERGY_DIM],
        lr: f64,
    ) {
        let zb = project_rms_sphere(raw_better);
        let zw = project_rms_sphere(raw_worse);
        let coeff = sigmoid(self.energy(&zb) - self.energy(&zw) + 1.0);
        for i in 0..ENERGY_DIM {
            let (dw_b, db_b) =
                unary_param_grads(self.activation, self.weights[i], self.bias[i], zb[i]);
            let (dw_w, db_w) =
                unary_param_grads(self.activation, self.weights[i], self.bias[i], zw[i]);
            let gw = clamp_finite(coeff * (dw_b - dw_w), MAX_GRAD_ABS);
            let gb = clamp_finite(coeff * (db_b - db_w), MAX_GRAD_ABS);
            self.weights[i] = (self.weights[i] - lr * gw).clamp(-MAX_PARAM_ABS, MAX_PARAM_ABS);
            self.bias[i] = (self.bias[i] - lr * gb).clamp(-MAX_PARAM_ABS, MAX_PARAM_ABS);
            for j in i..ENERGY_DIM {
                let gc = clamp_finite(coeff * (zb[i] * zb[j] - zw[i] * zw[j]), MAX_GRAD_ABS);
                let val = (self.coupling[i][j] - lr * gc).clamp(-MAX_PARAM_ABS, MAX_PARAM_ABS);
                self.coupling[i][j] = val;
                self.coupling[j][i] = val;
            }
        }
    }

    fn apply_convergence_bce_step(
        &mut self,
        residual: f64,
        verified_gain: bool,
        lr: f64,
        record_calibration: bool,
    ) {
        let kappa = self.kappa.max(1e-3);
        let r = if residual.is_finite() { residual } else { 1.0 };
        let logit = ((self.delta_conv - r) / kappa).clamp(-20.0, 20.0);
        let p_n = sigmoid(logit);
        let err = p_n - if verified_gain { 1.0 } else { 0.0 };
        let lam = self.lambda_conv.max(0.0);
        self.delta_conv =
            (self.delta_conv - lr * lam * clamp_finite(err / kappa, MAX_GRAD_ABS)).clamp(1e-4, 2.0);
        self.kappa = (self.kappa
            - lr * lam * 0.1 * clamp_finite(-err * logit / kappa, MAX_GRAD_ABS))
        .clamp(1e-3, 1.0);
        if record_calibration {
            push_capped(
                &mut self.verified_gain_history,
                CalibrationSample {
                    predicted_prob: p_n,
                    verified_gain,
                },
                CALIBRATION_CAP,
            );
        }
    }

    /// Forward SXM selection: returns the lowest-energy active slot assigned to `niche_id`,
    /// falling back to the lowest-energy active slot when no slot currently owns `niche_id`.
    #[must_use]
    pub fn select_forward_sxm(&self, niche_id: &str, active_slots: &[usize]) -> Option<usize> {
        active_slots
            .iter()
            .copied()
            .filter(|s| {
                self.trajectories
                    .get(s)
                    .and_then(|t| t.assigned_niche.as_deref())
                    == Some(niche_id)
            })
            .min_by(|a, b| compare_slot_energy(&self.trajectories, *a, *b))
            .or_else(|| {
                active_slots
                    .iter()
                    .copied()
                    .min_by(|a, b| compare_slot_energy(&self.trajectories, *a, *b))
            })
    }

    /// Reverse SXM assignment: assigns an unassigned niche to `slot` and resets the assigned pool
    /// once `assigned.len() * 4 >= total * 3` (75% quota).
    pub fn assign_reverse_sxm(
        &mut self,
        slot: usize,
        candidate_niches: &[String],
        all_niches: &[String],
    ) -> Option<String> {
        self.sxm_total_niches = all_niches.len();
        self.reset_sxm_if_quota_met();
        let chosen = candidate_niches
            .iter()
            .chain(all_niches.iter())
            .find(|n| !self.sxm_assigned_niches.contains(n.as_str()))
            .or_else(|| candidate_niches.first())
            .or_else(|| all_niches.first())?
            .clone();
        self.sxm_assigned_niches.insert(chosen.clone());
        self.trajectories.entry(slot).or_default().assigned_niche = Some(chosen.clone());
        self.reset_sxm_if_quota_met();
        Some(chosen)
    }

    fn reset_sxm_if_quota_met(&mut self) {
        if self.sxm_total_niches > 0
            && self.sxm_assigned_niches.len() * 4 >= self.sxm_total_niches * 3
        {
            self.sxm_assigned_niches.clear();
        }
    }
}

fn unary_param_grads(activation: EnergyActivation, w: f64, b: f64, z_i: f64) -> (f64, f64) {
    match activation {
        EnergyActivation::Linear => (z_i, 1.0),
        EnergyActivation::Softplus => {
            let s = sigmoid(w * z_i + b);
            (s * z_i, s)
        }
    }
}

fn compare_slot_energy(
    trajectories: &BTreeMap<usize, TrajectorySlot>,
    a: usize,
    b: usize,
) -> std::cmp::Ordering {
    let ea = trajectories.get(&a).map_or(f64::INFINITY, |t| t.energy);
    let eb = trajectories.get(&b).map_or(f64::INFINITY, |t| t.energy);
    ea.total_cmp(&eb).then_with(|| a.cmp(&b))
}

fn dot(a: &[f64; ENERGY_DIM], b: &[f64; ENERGY_DIM]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn sigmoid(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.5;
    }
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn softplus(x: f64) -> f64 {
    if x.is_finite() {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
    } else {
        0.0
    }
}

fn clamp_finite(val: f64, limit: f64) -> f64 {
    if val.is_finite() {
        val.clamp(-limit, limit)
    } else {
        0.0
    }
}

fn push_capped<T>(buf: &mut Vec<T>, item: T, cap: usize) {
    buf.push(item);
    while buf.len() > cap {
        buf.remove(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_projection_unit_norm_and_zero_fallback() {
        let z = project_rms_sphere([3.0, -1.0, 2.0, 0.5, -4.0, 1.5, 0.2, -0.7]);
        let rms = (z.iter().map(|v| v * v).sum::<f64>() / ENERGY_DIM as f64).sqrt();
        assert!((rms - 1.0).abs() < 1e-12, "expected rms=1.0, got {rms}");
        let fallback = project_rms_sphere([0.0; ENERGY_DIM]);
        assert_eq!(fallback[0], 1.0);
        assert!(fallback[1..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn tangent_gradient_is_orthogonal_to_state() {
        let mut ebr = EbrEnergyState::default();
        ebr.coupling[0][3] = 0.4;
        ebr.coupling[3][0] = 0.4;
        let z = project_rms_sphere([0.4, -0.9, 1.2, 0.3, -0.5, 0.8, -0.2, 0.6]);
        assert!(dot(&z, &ebr.tangent_grad(&z)).abs() < 1e-9);
    }

    #[test]
    fn convergence_bce_prevents_false_minimum_halting() {
        let mut ebr = EbrEnergyState {
            tau_grad: 10.0,
            delta_conv: 0.2,
            kappa: 0.05,
            lr: 0.2,
            lambda_conv: 1.0,
            ..EbrEnergyState::default()
        };
        let z = project_rms_sphere([1.0; ENERGY_DIM]);
        ebr.record_step(0, z, None, Some(false));
        ebr.record_step(0, z, None, Some(false));
        assert!(!ebr.can_early_stop(0));
        let before = ebr.convergence_prob(0.05);
        for _ in 0..8 {
            ebr.online_update(None, None, 0.05, false);
        }
        assert!(ebr.convergence_prob(0.05) < before);
        assert!(!ebr.can_early_stop(0));
    }

    #[test]
    fn pairwise_margin_lowers_better_energy() {
        let mut ebr = EbrEnergyState::default();
        let better = [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
        let worse = [2.0, 1.8, 1.5, 1.4, 1.6, 1.3, 1.9, 1.5];
        let (zb, zw) = (project_rms_sphere(better), project_rms_sphere(worse));
        let gap_before = ebr.energy(&zw) - ebr.energy(&zb);
        for _ in 0..10 {
            ebr.online_update(Some(better), Some(worse), 0.1, true);
        }
        assert!(ebr.energy(&zw) - ebr.energy(&zb) > gap_before);
    }

    #[test]
    fn sxm_resets_assigned_pool_at_three_quarters_quota() {
        let mut ebr = EbrEnergyState::default();
        let all: Vec<String> = ["n0", "n1", "n2", "n3"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert_eq!(ebr.assign_reverse_sxm(0, &all, &all).as_deref(), Some("n0"));
        assert_eq!(ebr.assign_reverse_sxm(1, &all, &all).as_deref(), Some("n1"));
        assert_eq!(ebr.sxm_assigned_niches.len(), 2);
        assert_eq!(ebr.assign_reverse_sxm(2, &all, &all).as_deref(), Some("n2"));
        assert!(ebr.sxm_assigned_niches.is_empty());
        assert_eq!(ebr.select_forward_sxm("n1", &[0, 1, 2]), Some(1));
    }

    #[test]
    fn online_update_without_calibration_avoids_duplicate_history() {
        let mut ebr = EbrEnergyState::default();
        let z = project_rms_sphere([0.5; ENERGY_DIM]);
        ebr.record_step(0, z, None, Some(true));
        let len_after_record = ebr.verified_gain_history.len();
        assert_eq!(len_after_record, 1);
        ebr.online_update_with_calibration(None, None, 0.2, true, false);
        assert_eq!(ebr.verified_gain_history.len(), len_after_record);
        assert_eq!(ebr.updates_applied, 1);
    }

    #[test]
    fn initial_energy_remains_anchored_beyond_history_cap() {
        let mut ebr = EbrEnergyState::default();
        let z0 = [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
        let expected_e0 = ebr.energy(&project_rms_sphere(z0));
        ebr.record_step(0, z0, None, Some(false));
        for k in 1..=(HISTORY_CAP + 4) {
            let zk = [k as f64, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
            ebr.record_step(0, zk, None, Some(false));
        }
        let slot = &ebr.trajectories[&0];
        assert_eq!(slot.history.len(), HISTORY_CAP);
        assert_eq!(slot.initial_energy, Some(expected_e0));
        let window_first_energy = ebr.energy(&slot.history[0]);
        assert!(
            (window_first_energy - expected_e0).abs() > 1e-6,
            "sliding window should have evicted z0 while initial_energy stayed anchored"
        );
    }
}
