//! AutoFolio-style cost-sensitive pairwise regret selector (JAIR 2015) with Leave-One-Out
//! cross-validation accounting for feature extraction costs and specialist compile tax.

use crate::portfolio::dispatcher::{
    DispatchTargetLang, MIN_VBS_GAP_FOR_DISPATCH, RELAXED_SMALL_SAMPLE_CV_FACTOR,
    SINGLE_SOLVER_DOMINANT_NOTICE, STRICT_LARGE_SAMPLE_CV_FACTOR, derive_basic_instance_features,
};
use crate::portfolio::hydra::{PortfolioMember, canonical_instance_key};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const MIN_LOOCV_INSTANCES: usize = 4;
const EPS: f64 = 1e-12;
const ACTIVE_WEIGHT_EPS: f64 = 1e-9;

/// Hyperparameters and economic penalties for [`fit_autofolio`] and [`evaluate_autofolio_loocv`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoFolioConfig {
    /// Per-instance extraction cost (ms) charged for each active feature used by the selector.
    pub feature_costs_ms: BTreeMap<String, f64>,
    /// One-time compile/load tax (ms) charged per distinct specialist invoked by the selector.
    pub compile_tax_ms_per_specialist: f64,
    /// L2 regularization coefficient penalizing large linear weights.
    pub l2_reg: f64,
    /// Full-batch gradient descent iterations per pairwise voter.
    pub max_iters: usize,
    /// Learning rate for regret-weighted logistic regression.
    pub learning_rate: f64,
}

impl Default for AutoFolioConfig {
    fn default() -> Self {
        Self {
            feature_costs_ms: BTreeMap::new(),
            compile_tax_ms_per_specialist: 0.0,
            l2_reg: 0.1,
            max_iters: 400,
            learning_rate: 0.25,
        }
    }
}

/// Pairwise cost-sensitive linear voter comparing portfolio member `a_idx` against `b_idx`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairwiseVoter {
    pub a_idx: usize,
    pub b_idx: usize,
    pub feature_names: Vec<String>,
    pub weights: Vec<f64>,
    pub bias: f64,
}

impl PairwiseVoter {
    /// Evaluates the raw linear margin (`>= 0.0` favors `a_idx`, `< 0.0` favors `b_idx`).
    #[must_use]
    pub fn margin(&self, features: &BTreeMap<String, f64>) -> f64 {
        self.feature_names
            .iter()
            .zip(self.weights.iter())
            .fold(self.bias, |acc, (name, &w)| {
                acc + w * sanitize_feature(features.get(name).copied().unwrap_or(0.0))
            })
    }
}

/// Trained AutoFolio selector composed of `m * (m - 1) / 2` pairwise regret voters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoFolioModel {
    pub member_ids: Vec<String>,
    pub member_slugs: Vec<String>,
    pub feature_names: Vec<String>,
    pub voters: Vec<PairwiseVoter>,
    pub used_features: BTreeSet<String>,
    pub per_instance_feature_cost_ms: f64,
    pub compile_tax_ms_per_specialist: f64,
}

impl AutoFolioModel {
    /// Predicts the winning member `candidate_id` via pairwise margin voting.
    #[must_use]
    pub fn predict_member_id(&self, features: &BTreeMap<String, f64>) -> &str {
        self.member_ids
            .get(self.predict_member_index(features))
            .map_or("", String::as_str)
    }

    /// Predicts the winning member sanitized `slug` via pairwise margin voting.
    #[must_use]
    pub fn predict_slug(&self, features: &BTreeMap<String, f64>) -> &str {
        self.member_slugs
            .get(self.predict_member_index(features))
            .map_or("", String::as_str)
    }

    /// Emits zero-dependency dispatcher source code in Python or Rust.
    #[must_use]
    pub fn emit_code(&self, lang: DispatchTargetLang) -> String {
        match lang {
            DispatchTargetLang::Python => emit_python(self),
            DispatchTargetLang::Rust => emit_rust(self),
        }
    }

    fn predict_member_index(&self, features: &BTreeMap<String, f64>) -> usize {
        let m = self.member_ids.len();
        if m <= 1 {
            return 0;
        }
        let (mut wins, mut margins) = (vec![0usize; m], vec![0.0_f64; m]);
        for voter in &self.voters {
            let z = voter.margin(features);
            if z >= 0.0 {
                wins[voter.a_idx] += 1;
                margins[voter.a_idx] += z;
                margins[voter.b_idx] -= z;
            } else {
                wins[voter.b_idx] += 1;
                margins[voter.b_idx] -= z;
                margins[voter.a_idx] += z;
            }
        }
        (1..m).fold(0usize, |best, idx| {
            if wins[idx] > wins[best]
                || (wins[idx] == wins[best] && margins[idx] > margins[best] + EPS)
            {
                idx
            } else {
                best
            }
        })
    }
}

/// Leave-One-Out cross-validation report for an AutoFolio pairwise regret selector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoFolioCvReport {
    pub fold_count: usize,
    pub member_count: usize,
    pub vbs_cost_ms: f64,
    pub single_best_member_id: String,
    pub single_best_cost_ms: f64,
    #[serde(default)]
    pub vbs_gap_ratio: f64,
    pub raw_loocv_runtime_ms: f64,
    pub total_feature_cost_ms: f64,
    pub compile_tax_ms: f64,
    pub loocv_cost_ms: f64,
    pub beats_single_best: bool,
    pub used_features: BTreeSet<String>,
    pub used_specialists: BTreeSet<String>,
    pub per_instance_predictions: BTreeMap<String, String>,
    pub emitted_python: String,
    pub emitted_rust: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch_notice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub small_sample_cv_warning: Option<String>,
}

/// Trains a pairwise regret-weighted AutoFolio model across all member pairs.
/// Returns `None` when fewer than 2 members or fewer than 2 aligned instances are available.
#[must_use]
pub fn fit_autofolio(
    members: &[PortfolioMember],
    instance_features: &BTreeMap<String, BTreeMap<String, f64>>,
    cfg: &AutoFolioConfig,
) -> Option<AutoFolioModel> {
    if members.len() < 2 {
        return None;
    }
    let instances = align_instances(members, instance_features);
    if instances.len() < 2 {
        return None;
    }
    let feature_names = collect_feature_names(&instances, instance_features);
    let (means, stds) = compute_feature_stats(&instances, instance_features, &feature_names);

    let active_cols: Vec<usize> = stds
        .iter()
        .enumerate()
        .filter_map(|(j, &s)| (s > EPS).then_some(j))
        .collect();
    let active_names: Vec<String> = active_cols
        .iter()
        .map(|&j| feature_names[j].clone())
        .collect();

    let mut voters = Vec::with_capacity(members.len() * (members.len() - 1) / 2);
    let mut used_features = BTreeSet::new();
    for a_idx in 0..members.len() {
        for b_idx in (a_idx + 1)..members.len() {
            let spec = TrainSpec {
                a_idx,
                b_idx,
                member_a: &members[a_idx],
                member_b: &members[b_idx],
                instances: &instances,
                instance_features,
                active_cols: &active_cols,
                active_names: &active_names,
                means: &means,
                stds: &stds,
                cfg,
            };
            let voter = train_voter_from_spec(&spec);
            for (name, &w) in voter.feature_names.iter().zip(voter.weights.iter()) {
                if w.abs() > ACTIVE_WEIGHT_EPS {
                    used_features.insert(name.clone());
                }
            }
            voters.push(voter);
        }
    }

    let per_instance_feature_cost_ms = used_features
        .iter()
        .map(|f| sanitize_non_neg(cfg.feature_costs_ms.get(f).copied().unwrap_or(0.0)))
        .sum();

    let mut member_slugs: Vec<String> = members.iter().map(|m| m.slug.clone()).collect();
    crate::portfolio::hydra::deduplicate_slug_strings(&mut member_slugs);
    Some(AutoFolioModel {
        member_ids: members.iter().map(|m| m.candidate_id.clone()).collect(),
        member_slugs,
        feature_names: active_names,
        voters,
        used_features,
        per_instance_feature_cost_ms,
        compile_tax_ms_per_specialist: sanitize_non_neg(cfg.compile_tax_ms_per_specialist),
    })
}

/// Evaluates an AutoFolio selector using Leave-One-Out CV down to `n >= 4` instances,
/// charging `total_feature_cost_ms` (summed per instance) and
/// `compile_tax_ms_per_specialist * used_specialists.len().saturating_sub(1)`.
#[must_use]
pub fn evaluate_autofolio_loocv(
    members: &[PortfolioMember],
    instance_features: &BTreeMap<String, BTreeMap<String, f64>>,
    cfg: &AutoFolioConfig,
) -> AutoFolioCvReport {
    let effective_features = derive_basic_instance_features(members, instance_features);
    let instances = align_instances(members, &effective_features);
    let n = instances.len();
    if members.is_empty() || n == 0 {
        return empty_cv_report(members.len());
    }

    let (vbs_cost_ms, single_best_member_id, single_best_cost_ms) =
        compute_oracle_baselines(members, &instances);
    let vbs_gap_ratio = if single_best_cost_ms > EPS {
        ((single_best_cost_ms - vbs_cost_ms).max(0.0)) / single_best_cost_ms
    } else {
        0.0
    };
    if n < MIN_LOOCV_INSTANCES || members.len() < 2 || vbs_gap_ratio < MIN_VBS_GAP_FOR_DISPATCH {
        let fb = single_member_model(members, &single_best_member_id, cfg);
        let dispatch_notice = (vbs_gap_ratio < MIN_VBS_GAP_FOR_DISPATCH)
            .then(|| SINGLE_SOLVER_DOMINANT_NOTICE.to_owned());
        return AutoFolioCvReport {
            fold_count: 0,
            member_count: members.len(),
            vbs_cost_ms,
            single_best_member_id,
            single_best_cost_ms,
            vbs_gap_ratio,
            raw_loocv_runtime_ms: single_best_cost_ms,
            total_feature_cost_ms: 0.0,
            compile_tax_ms: 0.0,
            loocv_cost_ms: single_best_cost_ms,
            beats_single_best: false,
            used_features: BTreeSet::new(),
            used_specialists: BTreeSet::new(),
            per_instance_predictions: BTreeMap::new(),
            emitted_python: fb.emit_code(DispatchTargetLang::Python),
            emitted_rust: fb.emit_code(DispatchTargetLang::Rust),
            dispatch_notice,
            small_sample_cv_warning: None,
        };
    }

    let member_map: BTreeMap<&str, &PortfolioMember> = members
        .iter()
        .map(|m| (m.candidate_id.as_str(), m))
        .collect();
    let (mut raw_loocv_runtime_ms, mut preds, mut used_specialists, mut fold_feats) =
        (0.0_f64, BTreeMap::new(), BTreeSet::new(), BTreeSet::new());

    for held_out in &instances {
        let train_features: BTreeMap<String, BTreeMap<String, f64>> = instances
            .iter()
            .filter(|id| *id != held_out)
            .filter_map(|id| effective_features.get(id).map(|f| (id.clone(), f.clone())))
            .collect();
        let chosen_id = match fit_autofolio(members, &train_features, cfg) {
            Some(model) => {
                fold_feats.extend(model.used_features.iter().cloned());
                model
                    .predict_member_id(&effective_features[held_out])
                    .to_owned()
            }
            None => single_best_member_id.clone(),
        };
        raw_loocv_runtime_ms += member_map
            .get(chosen_id.as_str())
            .and_then(|m| m.cost_on(held_out))
            .unwrap_or(single_best_cost_ms / (n as f64));
        used_specialists.insert(chosen_id.clone());
        preds.insert(held_out.clone(), chosen_id);
    }

    let full_model = fit_autofolio(members, &effective_features, cfg)
        .unwrap_or_else(|| single_member_model(members, &single_best_member_id, cfg));
    let used_features = if full_model.used_features.is_empty() {
        fold_feats
    } else {
        full_model.used_features.clone()
    };
    let per_inst_feat_cost: f64 = used_features
        .iter()
        .map(|f| sanitize_non_neg(cfg.feature_costs_ms.get(f).copied().unwrap_or(0.0)))
        .sum();
    let total_feature_cost_ms = per_inst_feat_cost * (n as f64);
    let compile_tax_ms = sanitize_non_neg(cfg.compile_tax_ms_per_specialist)
        * (used_specialists.len().saturating_sub(1) as f64);
    let loocv_cost_ms = raw_loocv_runtime_ms + total_feature_cost_ms + compile_tax_ms;
    let (cv_factor, small_sample_cv_warning) = if n >= 10 {
        (STRICT_LARGE_SAMPLE_CV_FACTOR, None)
    } else {
        (
            RELAXED_SMALL_SAMPLE_CV_FACTOR,
            Some(format!(
                "small_sample_cv_warning: n={n} (< 10) evaluated with LOO CV; gather >= 10 instances for strict 0.95x gate"
            )),
        )
    };

    AutoFolioCvReport {
        fold_count: n,
        member_count: members.len(),
        vbs_cost_ms,
        single_best_member_id,
        single_best_cost_ms,
        vbs_gap_ratio,
        raw_loocv_runtime_ms,
        total_feature_cost_ms,
        compile_tax_ms,
        loocv_cost_ms,
        beats_single_best: loocv_cost_ms <= single_best_cost_ms * cv_factor - EPS,
        used_features,
        used_specialists,
        per_instance_predictions: preds,
        emitted_python: full_model.emit_code(DispatchTargetLang::Python),
        emitted_rust: full_model.emit_code(DispatchTargetLang::Rust),
        dispatch_notice: None,
        small_sample_cv_warning,
    }
}

struct TrainSpec<'a> {
    a_idx: usize,
    b_idx: usize,
    member_a: &'a PortfolioMember,
    member_b: &'a PortfolioMember,
    instances: &'a [String],
    instance_features: &'a BTreeMap<String, BTreeMap<String, f64>>,
    active_cols: &'a [usize],
    active_names: &'a [String],
    means: &'a [f64],
    stds: &'a [f64],
    cfg: &'a AutoFolioConfig,
}

fn train_voter_from_spec(spec: &TrainSpec<'_>) -> PairwiseVoter {
    let dim = spec.active_cols.len();
    let mut samples = Vec::new();
    let (mut total_weight, mut weight_a_wins) = (0.0_f64, 0.0_f64);
    for inst in spec.instances {
        let (Some(ca), Some(cb)) = (spec.member_a.cost_on(inst), spec.member_b.cost_on(inst))
        else {
            continue;
        };
        let regret = (cb - ca).abs();
        if regret <= EPS {
            continue;
        }
        let label = if ca < cb {
            weight_a_wins += regret;
            1.0
        } else {
            0.0
        };
        total_weight += regret;
        let feats = &spec.instance_features[inst];
        let x_std: Vec<f64> = spec
            .active_cols
            .iter()
            .zip(spec.active_names.iter())
            .map(|(&col, name)| {
                (sanitize_feature(feats.get(name).copied().unwrap_or(0.0)) - spec.means[col])
                    / spec.stds[col]
            })
            .collect();
        samples.push((x_std, label, regret));
    }
    if samples.is_empty() || total_weight <= EPS {
        return PairwiseVoter {
            a_idx: spec.a_idx,
            b_idx: spec.b_idx,
            feature_names: spec.active_names.to_vec(),
            weights: vec![0.0; dim],
            bias: 0.0,
        };
    }
    if dim == 0 {
        let p_a = (weight_a_wins / total_weight).clamp(1e-4, 1.0 - 1e-4);
        return PairwiseVoter {
            a_idx: spec.a_idx,
            b_idx: spec.b_idx,
            feature_names: Vec::new(),
            weights: Vec::new(),
            bias: (p_a / (1.0 - p_a)).ln(),
        };
    }

    let l2 = sanitize_non_neg(spec.cfg.l2_reg);
    let lr = if spec.cfg.learning_rate.is_finite() && spec.cfg.learning_rate > 0.0 {
        spec.cfg.learning_rate
    } else {
        0.25
    };
    let (mut w_std, mut b_std, mut grad_w) = (vec![0.0_f64; dim], 0.0_f64, vec![0.0_f64; dim]);

    for _ in 0..spec.cfg.max_iters.max(1) {
        grad_w.fill(0.0);
        let mut grad_b = 0.0_f64;
        for (x_std, label, regret) in &samples {
            let z = x_std
                .iter()
                .zip(w_std.iter())
                .fold(b_std, |acc, (&x, &w)| acc + w * x);
            let scaled = (regret / total_weight) * (sigmoid(z) - label);
            for (g, &x) in grad_w.iter_mut().zip(x_std.iter()) {
                *g += scaled * x;
            }
            grad_b += scaled;
        }
        for j in 0..dim {
            w_std[j] -= lr * (grad_w[j] + l2 * w_std[j]);
        }
        b_std -= lr * grad_b;
    }

    let mut raw_weights = vec![0.0_f64; dim];
    let mut raw_bias = b_std;
    for (j, &col) in spec.active_cols.iter().enumerate() {
        let w = w_std[j] / spec.stds[col];
        raw_weights[j] = if w.is_finite() { w } else { 0.0 };
        raw_bias -= raw_weights[j] * spec.means[col];
    }
    PairwiseVoter {
        a_idx: spec.a_idx,
        b_idx: spec.b_idx,
        feature_names: spec.active_names.to_vec(),
        weights: raw_weights,
        bias: if raw_bias.is_finite() { raw_bias } else { 0.0 },
    }
}

fn align_instances(
    members: &[PortfolioMember],
    instance_features: &BTreeMap<String, BTreeMap<String, f64>>,
) -> Vec<String> {
    instance_features
        .keys()
        .filter(|inst| {
            members.iter().all(|m| m.cost_on(inst).is_some())
                || members
                    .iter()
                    .all(|m| m.cost_on(canonical_instance_key(inst)).is_some())
        })
        .cloned()
        .collect()
}

fn collect_feature_names(
    instances: &[String],
    instance_features: &BTreeMap<String, BTreeMap<String, f64>>,
) -> Vec<String> {
    let mut names = BTreeSet::new();
    for inst in instances {
        if let Some(map) = instance_features.get(inst) {
            names.extend(map.keys().cloned());
        }
    }
    names.into_iter().collect()
}

fn compute_feature_stats(
    instances: &[String],
    instance_features: &BTreeMap<String, BTreeMap<String, f64>>,
    feature_names: &[String],
) -> (Vec<f64>, Vec<f64>) {
    let (n, dim) = (instances.len() as f64, feature_names.len());
    let (mut means, mut stds) = (vec![0.0_f64; dim], vec![0.0_f64; dim]);
    if n <= 0.0 {
        return (means, stds);
    }
    for inst in instances {
        let map = &instance_features[inst];
        for (j, name) in feature_names.iter().enumerate() {
            means[j] += sanitize_feature(map.get(name).copied().unwrap_or(0.0));
        }
    }
    for m in &mut means {
        *m /= n;
    }
    for inst in instances {
        let map = &instance_features[inst];
        for (j, name) in feature_names.iter().enumerate() {
            let d = sanitize_feature(map.get(name).copied().unwrap_or(0.0)) - means[j];
            stds[j] += d * d;
        }
    }
    for s in &mut stds {
        *s = (*s / n).sqrt();
    }
    (means, stds)
}

fn compute_oracle_baselines(
    members: &[PortfolioMember],
    instances: &[String],
) -> (f64, String, f64) {
    let vbs_cost: f64 = instances
        .iter()
        .map(|inst| {
            let best = members
                .iter()
                .filter_map(|m| m.cost_on(inst))
                .fold(f64::INFINITY, f64::min);
            if best.is_finite() { best } else { 0.0 }
        })
        .sum();
    let (mut best_id, mut best_cost) = (members[0].candidate_id.clone(), f64::INFINITY);
    for m in members {
        let total: f64 = instances.iter().filter_map(|i| m.cost_on(i)).sum();
        if total + EPS < best_cost {
            best_cost = total;
            best_id = m.candidate_id.clone();
        }
    }
    (vbs_cost, best_id, best_cost)
}

fn single_member_model(
    members: &[PortfolioMember],
    preferred_id: &str,
    cfg: &AutoFolioConfig,
) -> AutoFolioModel {
    let chosen = members
        .iter()
        .find(|m| m.candidate_id == preferred_id)
        .unwrap_or(&members[0]);
    AutoFolioModel {
        member_ids: vec![chosen.candidate_id.clone()],
        member_slugs: vec![chosen.slug.clone()],
        feature_names: Vec::new(),
        voters: Vec::new(),
        used_features: BTreeSet::new(),
        per_instance_feature_cost_ms: 0.0,
        compile_tax_ms_per_specialist: sanitize_non_neg(cfg.compile_tax_ms_per_specialist),
    }
}

fn empty_cv_report(member_count: usize) -> AutoFolioCvReport {
    AutoFolioCvReport {
        fold_count: 0,
        member_count,
        vbs_cost_ms: 0.0,
        single_best_member_id: String::new(),
        single_best_cost_ms: 0.0,
        vbs_gap_ratio: 0.0,
        raw_loocv_runtime_ms: 0.0,
        total_feature_cost_ms: 0.0,
        compile_tax_ms: 0.0,
        loocv_cost_ms: 0.0,
        beats_single_best: false,
        used_features: BTreeSet::new(),
        used_specialists: BTreeSet::new(),
        per_instance_predictions: BTreeMap::new(),
        emitted_python: String::new(),
        emitted_rust: String::new(),
        dispatch_notice: None,
        small_sample_cv_warning: None,
    }
}

fn reachable_model_slugs(model: &AutoFolioModel) -> Vec<String> {
    if model.member_slugs.is_empty() {
        return vec!["default".to_owned()];
    }
    let mut slugs = model.member_slugs.clone();
    crate::portfolio::hydra::deduplicate_slug_strings(&mut slugs);
    if slugs.len() == 1 || model.voters.is_empty() {
        return vec![slugs[0].clone()];
    }
    let mut seen = BTreeSet::new();
    slugs
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| {
            model
                .voters
                .iter()
                .any(|v| v.a_idx == *idx || v.b_idx == *idx)
        })
        .filter(|(_, s)| seen.insert(s.clone()))
        .map(|(_, s)| s)
        .collect()
}

fn emit_python(model: &AutoFolioModel) -> String {
    let mut slugs = if model.member_slugs.is_empty() {
        vec!["default".to_owned()]
    } else {
        model.member_slugs.clone()
    };
    crate::portfolio::hydra::deduplicate_slug_strings(&mut slugs);
    let reachable = reachable_model_slugs(model);
    let mut out = String::from(
        "def dispatch_specialist(features):\n    \"\"\"Selects a specialist slug via AutoFolio pairwise regret voting.\"\"\"\n",
    );
    if slugs.len() == 1 || model.voters.is_empty() {
        out.push_str(&format!("    return \"{}\"\n", escape_quoted(&slugs[0])));
    } else {
        out.push_str(&format!(
            "    wins = [0] * {}\n    margins = [0.0] * {}\n",
            slugs.len(),
            slugs.len()
        ));
        for v in &model.voters {
            out.push_str(&format!("    _z = {}\n    if _z >= 0.0:\n        wins[{}] += 1; margins[{}] += _z; margins[{}] -= _z\n    else:\n        wins[{}] += 1; margins[{}] -= _z; margins[{}] += _z\n",
                format_linear_expr(v, DispatchTargetLang::Python), v.a_idx, v.a_idx, v.b_idx, v.b_idx, v.b_idx, v.a_idx));
        }
        let quoted = slugs
            .iter()
            .map(|s| format!("\"{}\"", escape_quoted(s)))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!("    slugs = [{quoted}]\n    best = max(range(len(slugs)), key=lambda i: (wins[i], margins[i], -i))\n    return slugs[best]\n"));
    }
    out.push_str("\ndef run_dispatched(problem, features):\n    \"\"\"Routes `problem` to the chosen `specialist_<slug>` callable.\"\"\"\n    selected = dispatch_specialist(features)\n");
    for (i, slug) in reachable.iter().enumerate() {
        out.push_str(&format!(
            "    {} selected == \"{}\":\n        return specialist_{slug}(problem)\n",
            if i == 0 { "if" } else { "elif" },
            escape_quoted(slug)
        ));
    }
    out.push_str("    raise ValueError(f\"unknown specialist: {selected}\")\n");
    out
}

fn emit_rust(model: &AutoFolioModel) -> String {
    let mut slugs = if model.member_slugs.is_empty() {
        vec!["default".to_owned()]
    } else {
        model.member_slugs.clone()
    };
    crate::portfolio::hydra::deduplicate_slug_strings(&mut slugs);
    let reachable = reachable_model_slugs(model);
    let mut clean = String::from(
        "/// Selects a specialist slug via AutoFolio pairwise regret voting.\n#[must_use]\npub fn dispatch_specialist(features: &std::collections::BTreeMap<String, f64>) -> &'static str {\n",
    );
    if slugs.len() == 1 || model.voters.is_empty() {
        clean.push_str(&format!("    \"{}\"\n", escape_quoted(&slugs[0])));
    } else {
        clean.push_str(&format!(
            "    let mut wins = [0usize; {}];\n    let mut margins = [0.0_f64; {}];\n",
            slugs.len(),
            slugs.len()
        ));
        for v in &model.voters {
            let expr = format_linear_expr(v, DispatchTargetLang::Rust);
            clean.push_str(&format!("    let z = {expr};\n    if z >= 0.0 {{\n        wins[{0}] += 1; margins[{0}] += z; margins[{1}] -= z;\n    }} else {{\n        wins[{1}] += 1; margins[{1}] -= z; margins[{0}] += z;\n    }}\n", v.a_idx, v.b_idx));
        }
        let quoted = slugs
            .iter()
            .map(|s| format!("\"{}\"", escape_quoted(s)))
            .collect::<Vec<_>>()
            .join(", ");
        clean.push_str(&format!("    let slugs: [&'static str; {}] = [{quoted}];\n    let mut best = 0usize;\n    for i in 1..slugs.len() {{\n        if wins[i] > wins[best] || (wins[i] == wins[best] && margins[i] > margins[best]) {{ best = i; }}\n    }}\n    slugs[best]\n", slugs.len()));
    }
    clean.push_str("}\n\n/// Dispatches `problem` to the chosen `specialist_<slug>` function.\npub fn run_dispatched<T, R>(problem: T, features: &std::collections::BTreeMap<String, f64>) -> R {\n    match dispatch_specialist(features) {\n");
    for slug in &reachable {
        clean.push_str(&format!(
            "        \"{}\" => specialist_{slug}(problem),\n",
            escape_quoted(slug)
        ));
    }
    clean.push_str("        other => panic!(\"unknown specialist: {other}\"),\n    }\n}\n");
    clean
}

fn format_linear_expr(voter: &PairwiseVoter, lang: DispatchTargetLang) -> String {
    let mut terms = vec![format_float(voter.bias)];
    for (name, &w) in voter.feature_names.iter().zip(voter.weights.iter()) {
        if w.abs() > ACTIVE_WEIGHT_EPS {
            let key = escape_quoted(name);
            let term = match lang {
                DispatchTargetLang::Python => {
                    format!("({}) * features.get(\"{key}\", 0.0)", format_float(w))
                }
                DispatchTargetLang::Rust => format!(
                    "({}) * features.get(\"{key}\").copied().unwrap_or(0.0)",
                    format_float(w)
                ),
            };
            terms.push(term);
        }
    }
    terms.join(" + ")
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
}
fn sanitize_feature(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}
fn sanitize_non_neg(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}
fn escape_quoted(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
fn format_float(value: f64) -> String {
    let mut s = format!("{:.10}", if value.is_finite() { value } else { 0.0 });
    while s.contains('.') && s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" { "0.0".to_owned() } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loocv_beats_single_best_on_four_instances() {
        let (mut a, mut b, mut feats) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for (id, x, ca, cb) in [
            ("i0", 1.0, 1.0, 100.0),
            ("i1", 2.0, 2.0, 95.0),
            ("i2", 10.0, 100.0, 1.5),
            ("i3", 12.0, 110.0, 2.0),
        ] {
            a.insert(id.to_owned(), ca);
            b.insert(id.to_owned(), cb);
            feats.insert(id.to_owned(), BTreeMap::from([("density".to_owned(), x)]));
        }
        let members = vec![
            PortfolioMember::new("sparse_solver", "Sparse", a),
            PortfolioMember::new("dense_solver", "Dense", b),
        ];
        let cfg = AutoFolioConfig {
            feature_costs_ms: BTreeMap::from([("density".to_owned(), 0.25)]),
            compile_tax_ms_per_specialist: 1.0,
            ..AutoFolioConfig::default()
        };
        let report = evaluate_autofolio_loocv(&members, &feats, &cfg);
        assert_eq!(report.fold_count, 4);
        assert!(report.beats_single_best, "expected win: {report:?}");
        assert!((report.total_feature_cost_ms - 1.0).abs() < 1e-9);
        assert!((report.compile_tax_ms - 1.0).abs() < 1e-9);
        assert!(report.used_features.contains("density"));
        assert_eq!(report.used_specialists.len(), 2);
        assert!(
            report
                .emitted_python
                .contains("def dispatch_specialist(features):")
        );
        assert!(report.emitted_rust.contains("pub fn dispatch_specialist("));
    }

    #[test]
    fn three_member_six_instance_pairwise_voting_and_codegen() {
        let (mut m0, mut m1, mut m2, mut feats) = (
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
        );
        for (id, x, y, c0, c1, c2) in [
            ("s0", 0.0, 0.0, 1.0, 50.0, 60.0),
            ("s1", 1.0, 0.0, 1.5, 48.0, 55.0),
            ("s2", 10.0, 0.0, 60.0, 1.0, 50.0),
            ("s3", 11.0, 1.0, 58.0, 1.2, 48.0),
            ("s4", 0.0, 10.0, 55.0, 52.0, 1.0),
            ("s5", 1.0, 11.0, 62.0, 50.0, 1.4),
        ] {
            m0.insert(id.to_owned(), c0);
            m1.insert(id.to_owned(), c1);
            m2.insert(id.to_owned(), c2);
            feats.insert(
                id.to_owned(),
                BTreeMap::from([
                    ("width".to_owned(), x),
                    ("height".to_owned(), y),
                    ("const_feat".to_owned(), 7.0),
                ]),
            );
        }
        let members = vec![
            PortfolioMember::new("alpha", "Alpha", m0),
            PortfolioMember::new("beta", "Beta", m1),
            PortfolioMember::new("gamma", "Gamma", m2),
        ];
        let cfg = AutoFolioConfig {
            feature_costs_ms: BTreeMap::from([("const_feat".to_owned(), 50.0)]),
            ..AutoFolioConfig::default()
        };
        let report = evaluate_autofolio_loocv(&members, &feats, &cfg);
        assert_eq!(report.fold_count, 6);
        assert!(
            report.beats_single_best,
            "expected 3-way LOOCV win: {report:?}"
        );
        assert!(!report.used_features.contains("const_feat"));
        assert!((report.loocv_cost_ms - report.vbs_cost_ms).abs() < 1e-6);
        assert!(report.emitted_python.contains("specialist_alpha"));
        assert!(report.emitted_rust.contains("specialist_gamma"));
    }
}
