//! Read-only view builder for `GET /api/runs/{id}/architecture` exposing adaptive
//! problem-regime routing, PES diagnostics, role-differentiated islands,
//! `BranchGrid W x R` + 9-state `DirectionCatalog`, and breakthrough synthesis telemetry.

use std::collections::BTreeMap;
use std::path::Path;

use brachis_core::dream::DreamEngineState;
use brachis_core::governor::adaptive_arch::AdaptiveArchController;
use brachis_core::portfolio::{HydraConfig, HydraPortfolio, PortfolioMember};
use brachis_core::reformulate::ExtractedPrimitive;
use brachis_core::storage::{RunRecord, SqliteStore};
use brachis_core::{IslandId, Program};
use serde::{Deserialize, Serialize};

use super::dtos::{
    AttributionViewDto, SaturationViewDto, SupernetSummaryViewDto, TaskProfileViewDto,
};
use super::evolve_next::{resolve_evolve_next_telemetry, saturation_to_dto};
use super::snapshot::sanitize_islands;
use super::views::collect_migrations;
use super::{UiError, enum_label, finite_opt, finite_zero, truncate_utf8};

const PORTFOLIO_META_KEY: &str = "__portfolio_meta__";
const PRIMITIVE_BANK_META_KEY: &str = "__primitive_bank_meta__";

/// Single recorded problem-regime transition returned in the architecture view.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchTransitionViewDto {
    pub iteration: u64,
    pub from_regime: String,
    pub to_regime: String,
    pub reason: String,
    pub trigger_signals: BTreeMap<String, f64>,
}

/// Latest PES (`Plan-Execute-Evaluate-Summarize`) digest rendered in the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PesSummaryViewDto {
    pub iteration: u64,
    pub outcome_nature: String,
    pub causal_factor: String,
    pub sibling_rank: Option<usize>,
    pub lineage_weight: f64,
    pub recommended_next_action: String,
}

/// Island telemetry combined with its functional specialization role and migration counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IslandRoleViewDto {
    pub island_id: usize,
    pub role: String,
    pub size: usize,
    pub generation: u64,
    pub best_score: Option<f64>,
    pub mean_score: Option<f64>,
    pub diversity: f64,
    pub stagnation_steps: u64,
    pub inbound_migrations: usize,
    pub outbound_migrations: usize,
}

/// Snapshot of one physical `BranchGrid` slot (`b0..b{W-1}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchSlotViewDto {
    pub branch_index: usize,
    pub island_id: usize,
    pub origin: String,
    pub direction_id: Option<String>,
    pub baseline_mode: String,
    pub refine_step: usize,
    pub max_refine_steps: usize,
    pub head_score: Option<f64>,
    pub status: String,
}

/// Summary row for one tracked direction inside the 9-state `DirectionCatalog`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectionSummaryViewDto {
    pub id: String,
    pub title: String,
    pub status: String,
    pub total_attempts: usize,
    pub valid_attempts: usize,
    pub improvements: usize,
    pub stall_streak: usize,
    pub best_score: Option<f64>,
    pub target_bottleneck: String,
}

/// Single specialist member inside the persisted Hydra portfolio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortfolioMemberViewDto {
    pub candidate_id: String,
    pub label: String,
    pub instance_count: usize,
    pub total_cost_ms: f64,
    pub shapley_share: f64,
}

/// Aggregated Hydra specialist portfolio metrics (VBS vs single best + Shapley shares).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PortfolioSummaryViewDto {
    pub member_count: usize,
    pub vbs_total_cost_ms: f64,
    pub single_best_cost_ms: f64,
    pub vbs_gap_pct: f64,
    pub members: Vec<PortfolioMemberViewDto>,
}

/// Summary row for one extracted (and optionally AST-verified) MDL primitive.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrimitiveSummaryViewDto {
    pub id: String,
    pub name: String,
    pub language: String,
    pub arity: usize,
    pub occurrence_count: usize,
    pub mdl_utility: i64,
    pub verified: bool,
    pub verification_note: Option<String>,
    pub snippet: String,
}

/// Unified architecture, adaptive routing, branching, and synthesis payload for `brachis-ui`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchitectureViewDto {
    pub run_id: String,
    #[serde(default)]
    pub preset: String,
    #[serde(default)]
    pub available_presets: Vec<String>,
    pub active_regime: String,
    pub recommended_strategy: String,
    pub adaptive_enabled: bool,
    pub regime_transitions: Vec<ArchTransitionViewDto>,
    pub saturation: Option<SaturationViewDto>,
    #[serde(default)]
    pub saturation_status: Option<SaturationViewDto>,
    #[serde(default)]
    pub task_profile: Option<TaskProfileViewDto>,
    #[serde(default)]
    pub supernet_tier: Option<String>,
    #[serde(default)]
    pub gap_ratio_eta: Option<f64>,
    #[serde(default)]
    pub final_win_prob: Option<f64>,
    #[serde(default)]
    pub roi_ms_per_usd: Option<f64>,
    #[serde(default)]
    pub attribution: Option<AttributionViewDto>,
    #[serde(default)]
    pub supernet_summary: Option<SupernetSummaryViewDto>,
    #[serde(default)]
    pub online_fdr_discoveries: Option<u64>,
    #[serde(default)]
    pub online_fdr_alpha_t: Option<f64>,
    #[serde(default)]
    pub online_fdr_tests_run: Option<u64>,
    #[serde(default)]
    pub drift_triggers: Option<u64>,
    #[serde(default)]
    pub anchor_ref_ms: Option<f64>,
    pub last_pes_summary: Option<PesSummaryViewDto>,
    pub island_roles: Vec<IslandRoleViewDto>,
    pub branch_slots: Vec<BranchSlotViewDto>,
    pub directions: Vec<DirectionSummaryViewDto>,
    pub portfolio: PortfolioSummaryViewDto,
    pub counterexample_count: usize,
    pub verified_primitives_total: usize,
    pub verified_primitives_passed: usize,
    pub primitives: Vec<PrimitiveSummaryViewDto>,
}

/// Builds the complete [`ArchitectureViewDto`] from read-only SQLite tables and ledger events.
pub(super) fn build_architecture_dto(
    rid: String,
    run: &RunRecord,
    store: &SqliteStore,
    candidates: &[Program],
    ledger_path: Option<&Path>,
) -> Result<ArchitectureViewDto, UiError> {
    let bandits = store.list_bandit_states(&run.id)?;

    let adaptive = bandits
        .iter()
        .find(|b| b.name == "adaptive_arch")
        .and_then(|b| serde_json::from_value::<AdaptiveArchController>(b.state.clone()).ok())
        .unwrap_or_else(|| AdaptiveArchController::new(run.config.adaptive_arch.enabled));

    let active_regime = adaptive.active_regime.as_str().to_owned();
    let recommended_strategy =
        format!("{:?}", adaptive.active_regime.recommended_parent_strategy());
    let regime_transitions = adaptive
        .transitions
        .iter()
        .map(|tr| ArchTransitionViewDto {
            iteration: tr.iteration,
            from_regime: tr.from_regime.as_str().to_owned(),
            to_regime: tr.to_regime.as_str().to_owned(),
            reason: tr.reason.clone(),
            trigger_signals: tr
                .trigger_signals
                .iter()
                .filter(|(_, v)| v.is_finite())
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
        })
        .collect();

    let saturation = Some(saturation_to_dto(&adaptive.saturation));
    let active_compile_tax_ms = bandits
        .iter()
        .find(|b| b.name == "phase_breakdown_state")
        .and_then(|b| b.state.get("compile_tax_ms"))
        .and_then(serde_json::Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0);
    let next_tel = resolve_evolve_next_telemetry(run, candidates, &bandits, active_compile_tax_ms);

    let last_pes_summary = adaptive
        .last_pes_summary
        .as_ref()
        .map(|p| PesSummaryViewDto {
            iteration: p.iteration,
            outcome_nature: p.outcome_nature.clone(),
            causal_factor: p.causal_factor.clone(),
            sibling_rank: p.sibling_rank,
            lineage_weight: finite_zero(p.lineage_weight),
            recommended_next_action: p.recommended_next_action.clone(),
        });

    // Islands + role specialization + migration counts
    let islands = sanitize_islands(store.list_islands(&run.id)?);
    let migrations = collect_migrations(candidates, ledger_path);
    let mut inbound: BTreeMap<usize, usize> = BTreeMap::new();
    let mut outbound: BTreeMap<usize, usize> = BTreeMap::new();
    for m in &migrations {
        if let Some(src) = m.from_island {
            *outbound.entry(src).or_insert(0) += 1;
        }
        if let Some(dst) = m.to_island {
            *inbound.entry(dst).or_insert(0) += 1;
        }
    }
    let num_islands = islands.len().max(run.config.database.num_islands).max(1);
    let role_specialized = run.config.adaptive_arch.role_specialized_islands;
    let island_roles = islands
        .iter()
        .map(|isl| {
            let idx = isl.island_id.index();
            let role = AdaptiveArchController::island_role(
                IslandId::new(idx),
                num_islands,
                role_specialized,
            );
            IslandRoleViewDto {
                island_id: idx,
                role: role.as_str().to_owned(),
                size: isl.size,
                generation: isl.generation,
                best_score: finite_opt(isl.best_score),
                mean_score: finite_opt(isl.mean_score),
                diversity: finite_zero(isl.diversity.unwrap_or(0.0)),
                stagnation_steps: isl.stagnation_steps,
                inbound_migrations: inbound.get(&idx).copied().unwrap_or(0),
                outbound_migrations: outbound.get(&idx).copied().unwrap_or(0),
            }
        })
        .collect();

    // Dream-RSI BranchGrid & DirectionCatalog
    let mut branch_slots = Vec::new();
    let mut directions = Vec::new();
    if let Some(dream) = bandits
        .iter()
        .find(|b| b.name == "dream_engine_state")
        .and_then(|b| serde_json::from_value::<DreamEngineState>(b.state.clone()).ok())
    {
        for slot in dream.branch_grid.branches().values() {
            branch_slots.push(BranchSlotViewDto {
                branch_index: slot.branch_index,
                island_id: slot.island_id.index(),
                origin: enum_label(slot.origin),
                direction_id: slot.direction_id.clone(),
                baseline_mode: enum_label(slot.baseline_mode),
                refine_step: slot.refine_step,
                max_refine_steps: slot.max_refine_steps,
                head_score: finite_opt(slot.head_score),
                status: enum_label(slot.status),
            });
        }
        for dir in dream.catalog.directions().values() {
            directions.push(DirectionSummaryViewDto {
                id: dir.id.clone(),
                title: dir.title.clone(),
                status: enum_label(dir.status),
                total_attempts: dir.total_attempts,
                valid_attempts: dir.valid_attempts,
                improvements: dir.improvements,
                stall_streak: dir.stall_streak,
                best_score: finite_opt(dir.best_score),
                target_bottleneck: dir.target_bottleneck.clone(),
            });
        }
    }

    // Hydra specialist portfolio
    let portfolio = build_portfolio_summary(store, &run.id);

    // CEGIS counterexamples
    let counterexample_count = store
        .load_counterexamples(&run.id)
        .unwrap_or_default()
        .into_iter()
        .filter(|row| !row.item_id.starts_with("__"))
        .count();

    // Verified MDL primitives
    let mut parsed_prims: Vec<ExtractedPrimitive> = store
        .load_verified_primitives(&run.id)
        .unwrap_or_default()
        .into_iter()
        .filter(|row| row.item_id != PRIMITIVE_BANK_META_KEY && !row.item_id.starts_with("__"))
        .filter_map(|row| serde_json::from_value::<ExtractedPrimitive>(row.payload).ok())
        .collect();
    let verified_primitives_total = parsed_prims.len();
    let verified_primitives_passed = parsed_prims.iter().filter(|p| p.verified).count();
    parsed_prims.sort_by(|a, b| {
        b.verified
            .cmp(&a.verified)
            .then_with(|| b.mdl_utility.cmp(&a.mdl_utility))
            .then_with(|| a.name.cmp(&b.name))
    });
    let primitives = parsed_prims
        .into_iter()
        .take(16)
        .map(|p| {
            let raw = p.raw_source_snippet.as_deref().unwrap_or(&p.body_sexpr);
            let (snippet, _) = truncate_utf8(raw.trim(), 180);
            PrimitiveSummaryViewDto {
                id: p.id,
                name: p.name,
                language: p.language.as_str().to_owned(),
                arity: p.arity,
                occurrence_count: p.occurrence_count,
                mdl_utility: p.mdl_utility,
                verified: p.verified,
                verification_note: p.verification_note,
                snippet,
            }
        })
        .collect();

    Ok(ArchitectureViewDto {
        run_id: rid,
        preset: next_tel.preset,
        available_presets: next_tel.available_presets,
        active_regime,
        recommended_strategy,
        adaptive_enabled: adaptive.enabled,
        regime_transitions,
        saturation,
        saturation_status: next_tel.saturation_status,
        task_profile: next_tel.task_profile,
        supernet_tier: next_tel.supernet_tier,
        gap_ratio_eta: next_tel.gap_ratio_eta,
        final_win_prob: next_tel.final_win_prob,
        roi_ms_per_usd: next_tel.roi_ms_per_usd,
        attribution: next_tel.attribution,
        supernet_summary: next_tel.supernet_summary,
        online_fdr_discoveries: next_tel.online_fdr_discoveries,
        online_fdr_alpha_t: next_tel.online_fdr_alpha_t,
        online_fdr_tests_run: next_tel.online_fdr_tests_run,
        drift_triggers: next_tel.drift_triggers,
        anchor_ref_ms: next_tel.anchor_ref_ms,
        last_pes_summary,
        island_roles,
        branch_slots,
        directions,
        portfolio,
        counterexample_count,
        verified_primitives_total,
        verified_primitives_passed,
        primitives,
    })
}

fn build_portfolio_summary(
    store: &SqliteStore,
    run_id: &brachis_core::RunId,
) -> PortfolioSummaryViewDto {
    let rows = store.load_portfolio_specialists(run_id).unwrap_or_default();
    let mut cfg = HydraConfig::default();
    let mut members = Vec::new();
    for row in rows {
        if row.item_id == PORTFOLIO_META_KEY {
            if let Ok(parsed) = serde_json::from_value::<HydraConfig>(row.payload) {
                cfg = parsed;
            }
            continue;
        }
        if let Ok(member) = serde_json::from_value::<PortfolioMember>(row.payload.clone()) {
            members.push(member);
        } else if let Some(obj) = row.payload.as_object()
            && let Some(cid) = obj.get("candidate_id").and_then(|v| v.as_str())
            && let Some(costs_val) = obj.get("per_instance_cost_ms")
            && let Ok(costs) = serde_json::from_value::<BTreeMap<String, f64>>(costs_val.clone())
        {
            let label = obj.get("label").and_then(|v| v.as_str()).unwrap_or(cid);
            members.push(PortfolioMember::new(cid, label, costs));
        }
    }
    if members.is_empty() {
        return PortfolioSummaryViewDto::default();
    }
    let mut portfolio = HydraPortfolio::with_config(HydraConfig {
        max_size: cfg
            .max_size
            .clamp(1, brachis_core::portfolio::MAX_PORTFOLIO_SIZE),
        min_vbs_gain_ratio: 0.0,
        min_instances: 1,
        baseline_costs_ms: cfg.baseline_costs_ms,
    });
    for member in members {
        let _outcome = portfolio.admit_explicit(member);
    }
    let eval = portfolio.evaluate();
    let shapley_sum: f64 = eval
        .shapley_values
        .values()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    let member_dtos = portfolio
        .members()
        .iter()
        .map(|m| {
            let total_cost: f64 = m
                .per_instance_cost_ms
                .values()
                .copied()
                .filter(|v| v.is_finite())
                .sum();
            let raw_sh = eval
                .shapley_values
                .get(&m.candidate_id)
                .copied()
                .unwrap_or(0.0);
            let shapley_share = if shapley_sum > 0.0 && raw_sh.is_finite() {
                (raw_sh.max(0.0) / shapley_sum).clamp(0.0, 1.0)
            } else {
                0.0
            };
            PortfolioMemberViewDto {
                candidate_id: m.candidate_id.clone(),
                label: m.label.clone(),
                instance_count: m.per_instance_cost_ms.len(),
                total_cost_ms: finite_zero(total_cost),
                shapley_share,
            }
        })
        .collect();
    PortfolioSummaryViewDto {
        member_count: portfolio.len(),
        vbs_total_cost_ms: finite_zero(eval.vbs_total_cost_ms),
        single_best_cost_ms: finite_zero(eval.single_best_total_cost_ms),
        vbs_gap_pct: finite_zero(eval.vbs_gap_ratio * 100.0),
        members: member_dtos,
    }
}
