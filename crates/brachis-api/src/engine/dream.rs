//! Dream-RSI branch worktree checkout, offline 5-point beta policy replay,
//! and replay-gated strategy policy promotion.

use std::collections::BTreeMap;

use brachis_core::eval::contract::canonical_payload_hash;
use brachis_core::governor::BranchCheckoutRequest;
use brachis_core::model::{IslandId, StrategyPolicy, VariationOpKind};
use brachis_core::storage::WriteAccessCategory;
use serde_json::Value;

use super::{EngineBackend, round_dp};
use crate::error::ApiError;
use crate::types::*;

/// Translates an MCP [`DreamPolicyInput`] into a core [`StrategyPolicy`].
fn dream_policy_from_input(input: DreamPolicyInput) -> StrategyPolicy {
    let mut operator_weights = BTreeMap::new();
    for (k, v) in input.operator_weights {
        if !v.is_finite() || v <= 0.0 {
            continue;
        }
        let op = match k.trim().to_ascii_lowercase().as_str() {
            "diff" => Some(VariationOpKind::Diff),
            "full_rewrite" | "rewrite" => Some(VariationOpKind::FullRewrite),
            "crossover" => Some(VariationOpKind::Crossover),
            "merge3_way" | "merge_3way" => Some(VariationOpKind::Merge3Way),
            "gepa_merge" => Some(VariationOpKind::GepaMerge),
            "reflection" => Some(VariationOpKind::Reflection),
            "e1_explore" | "e1" => Some(VariationOpKind::E1Explore),
            "e2_common" | "e2" => Some(VariationOpKind::E2Common),
            "m1_modify" | "m1" => Some(VariationOpKind::M1Modify),
            "m2_parameter" | "m2" => Some(VariationOpKind::M2Parameter),
            "m3_simplify" | "m3" => Some(VariationOpKind::M3Simplify),
            "reevo_short" | "re_evo_short" => Some(VariationOpKind::ReEvoShort),
            "reevo_long" | "re_evo_long" => Some(VariationOpKind::ReEvoLong),
            "mcts_expand" => Some(VariationOpKind::MctsExpand),
            "tpe_sample" => Some(VariationOpKind::TpeSample),
            "manual" => Some(VariationOpKind::Manual),
            _ => serde_json::from_value::<VariationOpKind>(Value::String(k)).ok(),
        };
        if let Some(kind) = op {
            operator_weights.insert(kind, v);
        }
    }
    let trimmed_id = input.id.trim();
    let trimmed_name = input
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let resolved_id = if !trimmed_id.is_empty() {
        trimmed_id.to_owned()
    } else if let Some(name) = trimmed_name {
        name.to_owned()
    } else {
        format!("policy-{}", uuid::Uuid::now_v7().simple())
    };
    let resolved_name = trimmed_name.map_or_else(|| resolved_id.clone(), str::to_owned);
    StrategyPolicy {
        id: resolved_id,
        name: resolved_name,
        version: 0,
        prompt_template: None,
        operator_weights,
        exploration_coeff: input.exploration_coeff.unwrap_or(1.0).clamp(0.05, 5.0),
        rhai_script: input.rhai_script,
        parameters: input.parameters,
        score: None,
    }
}

impl EngineBackend {
    pub(super) async fn checkout_branch_impl(
        &self,
        params: CheckoutBranchParams,
    ) -> Result<CheckoutBranchOutput, ApiError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let parent_cid = params
            .parent_candidate_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let res = run
            .handle
            .checkout_branch(BranchCheckoutRequest {
                branch_index: params.branch_index,
                island_id: params.island_id.map(IslandId::new),
                origin: params.origin.into_core(),
                direction_id: params.direction_id,
                baseline_mode: params.baseline_mode.map(BaselineModeArg::into_core),
                parent_candidate_id: parent_cid,
                reset_to_base: params.reset_to_base,
            })
            .await?;
        Ok(CheckoutBranchOutput {
            run_id: params.run_id,
            branch_index: res.branch_index,
            island_id: res.island_id.index(),
            origin: BranchOriginArg::from_core(res.origin),
            direction_id: res.direction_id,
            baseline_mode: BaselineModeArg::from_core(res.baseline_mode),
            base_candidate_id: res.base_candidate_id.map(|id| id.to_string()),
            worktree_path: res.worktree_path.display().to_string(),
            refine_step: res.refine_step,
            max_refine_steps: res.max_refine_steps,
            status: format!("{:?}", res.status).to_ascii_lowercase(),
        })
    }

    pub(super) async fn dream_replay_impl(
        &self,
        params: DreamReplayParams,
    ) -> Result<DreamReplayOutput, ApiError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let req_hash = canonical_payload_hash(&serde_json::json!({
            "policy_id": params.policy.id,
            "policy_name": params.policy.name,
            "exploration_coeff": params.policy.exploration_coeff,
            "rhai_script": params.policy.rhai_script,
            "operator_weights": params.policy.operator_weights,
            "parameters": params.policy.parameters,
            "include_shared_pool": params.include_shared_pool,
            "archive_current_trace": params.archive_current_trace,
        }));
        if let Some(ref req_id) = params.request_id
            && let Some(replayed) =
                Self::try_replay_receipt::<DreamReplayOutput>(&run, req_id, &req_hash).await?
        {
            return Ok(replayed);
        }
        if params.archive_current_trace {
            let _guard = Self::verify_mcp_write_guard(
                &run,
                WriteAccessCategory::FactReconciliation,
                params.client_id.as_deref(),
                params.lease_epoch,
                None,
            )
            .await?;
            let _archived = run
                .handle
                .archive_dream_trace(params.include_shared_pool)
                .await?;
        }
        let candidate = dream_policy_from_input(params.policy);
        let cmp = run
            .handle
            .dream_replay(candidate, params.include_shared_pool)
            .await?;
        let out = DreamReplayOutput {
            run_id: params.run_id,
            candidate_policy_id: cmp.candidate.policy_id,
            incumbent_policy_id: cmp.incumbent.policy_id,
            candidate_reward: round_dp(cmp.candidate.reward, 6),
            incumbent_reward: round_dp(cmp.incumbent.reward, 6),
            reward_delta: round_dp(cmp.reward_delta, 6),
            candidate_mean_auc: round_dp(cmp.candidate.mean_auc, 6),
            candidate_parallel_penalty: round_dp(cmp.candidate.parallel_penalty, 6),
            n_traces_scored: cmp.candidate.n_traces_scored,
            should_promote: cmp.should_promote,
            reason: cmp.reason,
            beta_curve: cmp
                .candidate
                .beta_points
                .into_iter()
                .map(|bp| DreamBetaPointDto {
                    beta: round_dp(bp.beta, 4),
                    mean_budget: round_dp(bp.mean_budget, 4),
                    mean_attainment: round_dp(bp.mean_attainment, 6),
                    mean_sequential_rounds: round_dp(bp.mean_sequential_rounds, 4),
                    n_reached: bp.n_reached,
                    n_traces: bp.n_traces,
                })
                .collect(),
        };
        if let Some(req_id) = params.request_id {
            Self::persist_receipt(&run, req_id, params.client_id, req_hash, &out).await?;
        }
        Ok(out)
    }

    pub(super) async fn promote_policy_impl(
        &self,
        params: PromotePolicyParams,
    ) -> Result<PromotePolicyOutput, ApiError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::ResearchMutation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let candidate = dream_policy_from_input(params.policy);
        let policy_id = candidate.id.clone();
        let (promoted, cmp) = run
            .handle
            .promote_policy_via_dream(candidate, params.include_shared_pool, params.force)
            .await?;
        Ok(PromotePolicyOutput {
            run_id: params.run_id,
            policy_id,
            promoted,
            candidate_reward: round_dp(cmp.candidate.reward, 6),
            incumbent_reward: round_dp(cmp.incumbent.reward, 6),
            reward_delta: round_dp(cmp.reward_delta, 6),
            n_traces_scored: cmp.candidate.n_traces_scored,
            reason: cmp.reason,
        })
    }
}
