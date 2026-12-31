//! Task-aware supernet profiling, gap-ratio `eta` routing, forced two-stage `PlanSearch`
//! observation-to-sketch trees, and `DeltaEvolve` three-tier semantic momentum disclosure.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::{CandidateId, Program};

/// Gap-ratio threshold above which local syntax diffs are blocked in favor of ideation.
pub const ALGORITHMIC_GAP_THRESHOLD: f64 = 1.35;

/// Gap-ratio threshold separating micro-kernel optimization from final lock/stop defense.
pub const LOCK_DEFENSE_THRESHOLD: f64 = 1.05;

/// Minimum number of distinct first-order observations required to exit ideation phase.
pub const MIN_FIRST_ORDER_OBSERVATIONS: usize = 3;

/// Active supernet workflow tier determined by steady-state gap ratio `eta = T_inc / T_target`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupernetTier {
    /// `eta > 1.35x`: algorithmic paradigm gap; local syntax diffs blocked, 2-stage `PlanSearch` active.
    ConceptDiscovery,
    /// `1.05x < eta <= 1.35x`: micro-architecture push; 16-slot bytecode & `egglog` quotas active.
    #[default]
    MicroArchPush,
    /// `eta <= 1.05x`: lock defense / end-game; VoI stopping checks expected value vs risk.
    LockDefense,
}

impl SupernetTier {
    /// Returns the canonical snake_case tier name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConceptDiscovery => "concept_discovery",
            Self::MicroArchPush => "micro_arch_push",
            Self::LockDefense => "lock_defense",
        }
    }
}

/// Two-stage ticket phase enforced during [`SupernetTier::ConceptDiscovery`] or global stagnation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TicketPhase {
    /// Agent must submit `>= 3` distinct first-order mathematical/VM observations before coding.
    Ideation,
    /// Agent implements a bound second-order composite sketch with a `SemanticDelta`.
    #[default]
    Implementation,
}

/// Detected structural domain invariants extracted from benchmark inputs and evaluator profile.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TaskProfile {
    pub problem_keywords: Vec<String>,
    pub compile_tax_pct: f64,
    pub instance_count: usize,
    pub instance_cost_cv: f64,
    pub is_grid_or_gf2: bool,
    pub is_sparse_graph: bool,
    pub max_integer_bits: usize,
    pub incumbent_steady_ms: Option<f64>,
    pub target_steady_ms: Option<f64>,
    pub gap_ratio_eta: Option<f64>,
    pub supernet_tier: SupernetTier,
    pub recommended_mode: String,
    pub matched_card_ids: Vec<String>,
    pub notes: Vec<String>,
}

/// Computes `eta = incumbent_ms / target_ms` when both are strictly positive finite values.
#[must_use]
pub fn compute_gap_ratio_eta(incumbent_ms: Option<f64>, target_ms: Option<f64>) -> Option<f64> {
    let inc = incumbent_ms.filter(|v| v.is_finite() && *v > 0.0)?;
    let tgt = target_ms.filter(|v| v.is_finite() && *v > 0.0)?;
    Some(inc / tgt)
}

/// Classifies the active [`SupernetTier`] from gap ratio `eta` (and optional compile-tax/stagnation).
#[must_use]
pub fn route_supernet_tier(
    gap_ratio_eta: Option<f64>,
    global_stagnation_steps: u64,
) -> SupernetTier {
    if let Some(eta) = gap_ratio_eta {
        if eta > ALGORITHMIC_GAP_THRESHOLD {
            return SupernetTier::ConceptDiscovery;
        }
        if eta <= LOCK_DEFENSE_THRESHOLD {
            return SupernetTier::LockDefense;
        }
        return SupernetTier::MicroArchPush;
    }
    if global_stagnation_steps >= 6 {
        SupernetTier::ConceptDiscovery
    } else {
        SupernetTier::MicroArchPush
    }
}

/// Classifies a lightweight [`TaskProfile`] from metadata, timing decomposition, and keywords.
#[must_use]
pub fn build_task_profile(input: TaskProfileInput<'_>) -> TaskProfile {
    let eta = compute_gap_ratio_eta(input.incumbent_steady_ms, input.target_steady_ms);
    let tier = route_supernet_tier(eta, input.stagnation_steps);
    let kw_lower: Vec<String> = input
        .problem_keywords
        .iter()
        .map(|k| k.trim().to_ascii_lowercase())
        .filter(|k| !k.is_empty())
        .collect();
    let is_grid_or_gf2 = kw_lower.iter().any(|k| {
        k.contains("grid")
            || k.contains("maze")
            || k.contains("lights")
            || k.contains("gf2")
            || k.contains("toggle")
            || k.contains("board")
    });
    let is_sparse_graph = kw_lower.iter().any(|k| {
        k.contains("graph")
            || k.contains("mst")
            || k.contains("independent")
            || k.contains("vertex")
            || k.contains("cover")
            || k.contains("interval")
    });
    let recommended_mode = if input.instance_cost_cv >= 0.45 && input.instance_count >= 4 {
        "portfolio"
    } else if tier == SupernetTier::ConceptDiscovery {
        "breakthrough"
    } else if input.compile_tax_pct >= 18.0 || tier == SupernetTier::MicroArchPush {
        "micro_kernel"
    } else {
        "adaptive"
    }
    .to_owned();

    let mut notes = Vec::new();
    if let Some(e) = eta {
        notes.push(format!("gap_ratio_eta={e:.2}x routed to {}", tier.as_str()));
    }
    if input.compile_tax_pct >= 25.0 {
        notes.push(format!(
            "compile_tax_pct={:.1}% exceeds 25%: enforce lean <=12KB source and 64KiB chunked I/O",
            input.compile_tax_pct
        ));
    }
    if is_grid_or_gf2 {
        notes.push(
            "grid/GF(2) invariant detected: prefer bitboard shifts or row-chasing reduction"
                .to_owned(),
        );
    }
    if is_sparse_graph {
        notes.push("graph/combinatorial invariant detected: prefer kernelization + 64-bit packed sort keys".to_owned());
    }
    if input.max_integer_bits >= 48 {
        notes.push(format!(
            "wide integer ({} bits) detected: prefer constant-horizon 2xKSS or balanced shift DP over dense value tables",
            input.max_integer_bits
        ));
    }

    TaskProfile {
        problem_keywords: kw_lower,
        compile_tax_pct: input.compile_tax_pct,
        instance_count: input.instance_count,
        instance_cost_cv: input.instance_cost_cv,
        is_grid_or_gf2,
        is_sparse_graph,
        max_integer_bits: input.max_integer_bits,
        incumbent_steady_ms: input.incumbent_steady_ms,
        target_steady_ms: input.target_steady_ms,
        gap_ratio_eta: eta,
        supernet_tier: tier,
        recommended_mode,
        matched_card_ids: input.matched_card_ids.to_vec(),
        notes,
    }
}

/// Borrowed input bundle for [`build_task_profile`].
#[derive(Debug, Clone, Copy)]
pub struct TaskProfileInput<'a> {
    pub problem_keywords: &'a [String],
    pub compile_tax_pct: f64,
    pub instance_count: usize,
    pub instance_cost_cv: f64,
    pub max_integer_bits: usize,
    pub incumbent_steady_ms: Option<f64>,
    pub target_steady_ms: Option<f64>,
    pub stagnation_steps: u64,
    pub matched_card_ids: &'a [String],
}

/// A first-order mathematical, algebraic, or VM observation submitted in `Ideation` phase.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirstOrderObservation {
    pub id: String,
    pub statement: String,
    #[serde(default)]
    pub algebraic_basis: String,
}

/// A second-order composite solution sketch generated by combining `<= 2` observations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompositeSketch {
    pub sketch_id: String,
    pub observation_ids: Vec<String>,
    pub combined_plan: String,
    pub dispatched_count: u32,
    pub best_score_bits: Option<u64>,
}

/// Persistent `PlanSearch` two-level observation tree (`ICLR 2025`, arXiv:2409.03733).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanSearchTree {
    pub observations: Vec<FirstOrderObservation>,
    pub sketches: Vec<CompositeSketch>,
    pub cursor: usize,
}

impl PlanSearchTree {
    /// Validates and ingests distinct first-order observations, generating deterministic
    /// singleton + pairwise second-order composite sketches (capped at `max_sketches`).
    pub fn submit_observations(
        &mut self,
        incoming: Vec<FirstOrderObservation>,
        max_sketches: usize,
    ) -> Result<usize, String> {
        let mut deduped: Vec<FirstOrderObservation> = Vec::new();
        for obs in incoming {
            let stmt = obs.statement.trim();
            if stmt.len() < 12 {
                continue;
            }
            let norm = stmt.to_ascii_lowercase();
            let dup = deduped
                .iter()
                .any(|o| o.statement.trim().to_ascii_lowercase() == norm);
            if !dup {
                let id = if obs.id.trim().is_empty() {
                    format!("obs_{}", deduped.len() + 1)
                } else {
                    obs.id.trim().to_owned()
                };
                deduped.push(FirstOrderObservation {
                    id,
                    statement: stmt.to_owned(),
                    algebraic_basis: obs.algebraic_basis.trim().to_owned(),
                });
            }
        }
        if deduped.len() < MIN_FIRST_ORDER_OBSERVATIONS {
            return Err(format!(
                "PlanSearch requires at least {MIN_FIRST_ORDER_OBSERVATIONS} distinct non-trivial observations (>=12 chars), got {}",
                deduped.len()
            ));
        }

        let cap = max_sketches.clamp(1, 24);
        let mut sketches = Vec::new();
        // Second-order pairwise combinations first (higher structural novelty than singletons).
        for i in 0..deduped.len() {
            for j in (i + 1)..deduped.len() {
                if sketches.len() >= cap {
                    break;
                }
                let a = &deduped[i];
                let b = &deduped[j];
                sketches.push(CompositeSketch {
                    sketch_id: format!("sketch_{}_{}", a.id, b.id),
                    observation_ids: vec![a.id.clone(), b.id.clone()],
                    combined_plan: format!(
                        "Combine [{}]: {} WITH [{}]: {} — replace bottleneck kernel structurally before tuning constants.",
                        a.id, a.statement, b.id, b.statement
                    ),
                    dispatched_count: 0,
                    best_score_bits: None,
                });
            }
        }
        for obs in &deduped {
            if sketches.len() >= cap {
                break;
            }
            sketches.push(CompositeSketch {
                sketch_id: format!("sketch_{}", obs.id),
                observation_ids: vec![obs.id.clone()],
                combined_plan: format!(
                    "Implement [{}]: {} ({})",
                    obs.id,
                    obs.statement,
                    if obs.algebraic_basis.is_empty() {
                        "structural reformulation"
                    } else {
                        obs.algebraic_basis.as_str()
                    }
                ),
                dispatched_count: 0,
                best_score_bits: None,
            });
        }
        let created = sketches.len();
        self.observations = deduped;
        self.sketches = sketches;
        self.cursor = 0;
        Ok(created)
    }

    /// Returns `true` when there are ready second-order sketches waiting to be implemented.
    #[must_use]
    pub fn has_sketches(&self) -> bool {
        !self.sketches.is_empty()
    }

    /// Returns the next sketch round-robin and increments its dispatch counter.
    pub fn next_sketch(&mut self) -> Option<CompositeSketch> {
        if self.sketches.is_empty() {
            return None;
        }
        let idx = self.cursor % self.sketches.len();
        self.cursor = self.cursor.wrapping_add(1);
        let sketch = &mut self.sketches[idx];
        sketch.dispatched_count = sketch.dispatched_count.saturating_add(1);
        Some(sketch.clone())
    }
}

/// Structured `DeltaEvolve` semantic momentum record attached to every mutation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticDelta {
    pub from_mechanism: String,
    pub to_mechanism: String,
    pub algebraic_invariant: String,
    #[serde(default)]
    pub sketch_id: Option<String>,
}

impl SemanticDelta {
    /// Returns a compact `<= 160`-char Tier-1 `FROM -> TO` summary for distant ancestors.
    #[must_use]
    pub fn compact_summary(&self) -> String {
        let s = format!(
            "FROM [{}] -> TO [{}] | inv: {}",
            self.from_mechanism.trim(),
            self.to_mechanism.trim(),
            self.algebraic_invariant.trim()
        );
        s.chars().take(160).collect()
    }

    /// Validates that non-trivial mechanisms were supplied during concept discovery.
    #[must_use]
    pub fn is_valid_structural(&self) -> bool {
        let from = self.from_mechanism.trim();
        let to = self.to_mechanism.trim();
        !from.is_empty() && !to.is_empty() && !from.eq_ignore_ascii_case(to)
    }
}

/// Three-tier progressive disclosure summary built from lineage history (`DeltaEvolve`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressiveDisclosureContext {
    pub parent_id: Option<CandidateId>,
    pub recent_detailed_deltas: Vec<String>,
    pub distant_from_to_summaries: Vec<String>,
}

/// Builds a token-lean `DeltaEvolve` 3-tier disclosure context from recent archive history.
#[must_use]
pub fn build_progressive_disclosure(
    parent_id: Option<CandidateId>,
    recent_programs: &[Program],
    all_by_id: &BTreeMap<CandidateId, &Program>,
) -> ProgressiveDisclosureContext {
    let mut recent_detailed_deltas = Vec::new();
    let mut distant_from_to_summaries = Vec::new();

    for (idx, prog) in recent_programs.iter().take(10).enumerate() {
        let delta_text = prog
            .metadata
            .get("semantic_delta")
            .and_then(|v| serde_json::from_value::<SemanticDelta>(v.clone()).ok())
            .map(|sd| sd.compact_summary())
            .or_else(|| prog.effective_changes_description().map(str::to_owned));
        let Some(text) = delta_text else {
            continue;
        };
        let score_part = prog
            .eval_report
            .as_ref()
            .and_then(|r| r.primary_score)
            .map_or_else(String::new, |s| format!(" ({s:.3})"));
        let entry = format!("{}{score_part}: {text}", prog.id);
        if idx < 3 {
            recent_detailed_deltas.push(entry.chars().take(240).collect());
        } else {
            distant_from_to_summaries.push(entry.chars().take(120).collect());
        }
    }

    // Walk ancestor pointer chain for distant lineage context when fewer than 3 distant items.
    let mut cursor = parent_id.and_then(|id| all_by_id.get(&id).copied());
    let mut depth = 0usize;
    while let Some(node) = cursor {
        if depth >= 2
            && distant_from_to_summaries.len() < 5
            && let Some(sd) = node
                .metadata
                .get("semantic_delta")
                .and_then(|v| serde_json::from_value::<SemanticDelta>(v.clone()).ok())
        {
            let item = format!("anc@{depth}: {}", sd.compact_summary());
            if !distant_from_to_summaries.contains(&item) {
                distant_from_to_summaries.push(item);
            }
        }
        depth += 1;
        if depth >= 12 {
            break;
        }
        cursor = node.parent_id.and_then(|pid| all_by_id.get(&pid).copied());
    }

    ProgressiveDisclosureContext {
        parent_id,
        recent_detailed_deltas,
        distant_from_to_summaries,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gap_ratio_routes_three_tiers() {
        assert_eq!(
            route_supernet_tier(Some(1.80), 0),
            SupernetTier::ConceptDiscovery
        );
        assert_eq!(
            route_supernet_tier(Some(1.20), 0),
            SupernetTier::MicroArchPush
        );
        assert_eq!(
            route_supernet_tier(Some(1.02), 0),
            SupernetTier::LockDefense
        );
        assert_eq!(route_supernet_tier(None, 6), SupernetTier::ConceptDiscovery);
    }

    #[test]
    fn plan_search_generates_pairwise_sketches() {
        let mut tree = PlanSearchTree::default();
        assert!(tree.submit_observations(vec![], 6).is_err());
        let obs = vec![
            FirstOrderObservation {
                id: "o1".to_owned(),
                statement: "Pigeonhole wheel-47 GCD gate skips modular probes".to_owned(),
                algebraic_basis: "number_theory".to_owned(),
            },
            FirstOrderObservation {
                id: "o2".to_owned(),
                statement: "Constant-horizon bidirectional meet-in-the-middle".to_owned(),
                algebraic_basis: "balanced_dp".to_owned(),
            },
            FirstOrderObservation {
                id: "o3".to_owned(),
                statement: "64KiB sliding-window integer stream cuts page faults".to_owned(),
                algebraic_basis: "gvisor_io".to_owned(),
            },
        ];
        let count = tree
            .submit_observations(obs, 6)
            .expect("valid observations");
        assert_eq!(count, 6);
        let first = tree.next_sketch().expect("first sketch");
        assert_eq!(first.observation_ids.len(), 2);
        assert_eq!(first.dispatched_count, 1);
    }

    #[test]
    fn semantic_delta_rejects_noop_mechanism() {
        let bad = SemanticDelta {
            from_mechanism: "dfs".to_owned(),
            to_mechanism: "DFS ".to_owned(),
            algebraic_invariant: "same".to_owned(),
            sketch_id: None,
        };
        assert!(!bad.is_valid_structural());
        let good = SemanticDelta {
            from_mechanism: "full_matrix_gf2".to_owned(),
            to_mechanism: "row_chasing_boundary_gf2".to_owned(),
            algebraic_invariant: "linear recurrence fixes rows 2..R".to_owned(),
            sketch_id: Some("sketch_o1_o2".to_owned()),
        };
        assert!(good.is_valid_structural());
        assert!(good.compact_summary().contains("FROM [full_matrix_gf2]"));
    }
}
