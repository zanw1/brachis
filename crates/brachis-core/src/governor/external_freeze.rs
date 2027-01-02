//! External candidate proposal freezing (`brachis_evolve(action="freeze_proposal")`) validating tickets,
//! branch bindings, parent lineage, clean-room source/runtime manifests, and TPE trial
//! parameters without running any internal evaluator (`Plan 03 Sections 2.2 & 4.3`, `R02`, `R03`, `R10`).

use std::collections::BTreeMap;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::archive::compute_code_size_metrics;
use crate::code::code_sha256;
use crate::code::novelty::canonical_candidate_text;
use crate::code::params::{
    compute_param_skeleton_hash, is_valid_param_identifier, parse_evolve_params,
};
use crate::error::{BrachisError, Result};
use crate::eval::contract::{ExternalManifestEntryWire, merge_source_and_generated_manifests};
use crate::eval::manifest::{ArtifactManifest, normalize_strict_relative_path};
use crate::model::{
    AcceptanceState, CandidateId, EvalStatus, IslandId, PreGateVerdict, Program, Proposal,
    SearchMode, TpeTrial, VariationOpKind,
};
use crate::storage::blobs::BlobStore;
use crate::storage::sqlite_external::{
    TpeTrialMetadataRow, WriteAccessCategory, WriteAccessRequest, list_tpe_trial_metadata,
    semantic_request_hash, upsert_tpe_trial_metadata, verify_run_write_access,
};
use crate::storage::sqlite_ledger::{
    NewRunEvent, RequestReceiptRow, append_run_event, check_and_advance_revision,
    insert_request_receipt, lookup_or_verify_receipt,
};
use crate::traits::ArchiveIndex;
use crate::tuner::SearchSpace;

use super::EngineHandle;
use super::types::ACTIVE_TICKETS_KEY;

fn json_values_match(a: &Value, b: &Value) -> bool {
    if a == b {
        return true;
    }
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => (x - y).abs() <= 1e-9,
        _ => false,
    }
}

/// Request payload for [`EngineHandle::freeze_proposal`] (`Section 2.2`, `R03`, `R10`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreezeProposalRequest {
    pub request_id: Option<String>,
    pub client_id: Option<String>,
    pub lease_epoch: Option<u64>,
    pub expected_revision: Option<u64>,
    pub ticket_id: Option<String>,
    pub tpe_trial_id: Option<u64>,
    pub parent_id: Option<CandidateId>,
    pub secondary_parent_ids: Vec<CandidateId>,
    pub island_id: Option<usize>,
    pub branch_index: Option<usize>,
    pub entrypoint_path: String,
    pub candidate_files: BTreeMap<String, String>,
    #[serde(default)]
    pub generated_runtime_entries: Vec<ExternalManifestEntryWire>,
    pub build_hash: Option<String>,
    pub protocol_hash: Option<String>,
    pub paradigm: Option<String>,
    pub search_mode: Option<SearchMode>,
    pub hypothesis: String,
    #[serde(default)]
    pub is_seed: bool,
    pub thought: Option<String>,
}

/// Receipt returned by [`EngineHandle::freeze_proposal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FreezeProposalReceipt {
    pub run_id: String,
    pub candidate_id: CandidateId,
    pub parent_id: Option<CandidateId>,
    pub ticket_id: Option<String>,
    pub resolved_tpe_trial_id: Option<u64>,
    pub tpe_param_rebound: bool,
    pub closed_original_trial_id: Option<u64>,
    pub source_hash: String,
    pub build_hash: Option<String>,
    pub expected_execution_hash: String,
    pub protocol_hash: String,
    pub committed_revision: u64,
    pub event_seq: u64,
    pub idempotent_replay: bool,
}

impl EngineHandle {
    /// Registers and freezes an immutable candidate proposal (`brachis_evolve(action="freeze_proposal")`) without
    /// invoking any internal evaluator or mutating bandit rewards (`Section 2.2`, `R03`, `R10`).
    pub async fn freeze_proposal(
        &self,
        req: FreezeProposalRequest,
    ) -> Result<FreezeProposalReceipt> {
        if req.candidate_files.is_empty() {
            return Err(BrachisError::Validation(
                "freeze_proposal requires non-empty candidate_files".to_owned(),
            ));
        }
        let entrypoint = normalize_strict_relative_path(&req.entrypoint_path)?;
        let source_manifest =
            ArtifactManifest::from_in_memory_files(&req.candidate_files, "", Some(&entrypoint))?;
        let generated_entries = if req.generated_runtime_entries.is_empty() {
            Vec::new()
        } else {
            let mut parsed = Vec::with_capacity(req.generated_runtime_entries.len());
            for item in &req.generated_runtime_entries {
                parsed.push(item.clone().into_manifest_entry()?);
            }
            parsed
        };
        let expected_execution_manifest = merge_source_and_generated_manifests(
            &source_manifest,
            &generated_entries,
            Some(&entrypoint),
        )?;

        let req_hash = semantic_request_hash(&serde_json::json!({
            "branch_index": req.branch_index,
            "build_hash": req.build_hash,
            "entrypoint_path": entrypoint,
            "expected_execution_hash": expected_execution_manifest.manifest_hash,
            "hypothesis": req.hypothesis,
            "is_seed": req.is_seed,
            "island_id": req.island_id,
            "operation": "freeze_proposal",
            "paradigm": req.paradigm,
            "parent_id": req.parent_id,
            "protocol_hash": req.protocol_hash,
            "run_id": self.run_id.as_str(),
            "search_mode": req.search_mode,
            "secondary_parent_ids": req.secondary_parent_ids,
            "source_hash": source_manifest.manifest_hash,
            "ticket_id": req.ticket_id,
            "tpe_trial_id": req.tpe_trial_id,
        }));

        if let Some(ref req_id) = req.request_id {
            let rid = self.run_id.clone();
            let req_id_cl = req_id.clone();
            let req_hash_cl = req_hash.clone();
            if let Some(rec) = self
                .persistence
                .query_store(move |s, _| {
                    lookup_or_verify_receipt(s.connection(), &rid, &req_id_cl, &req_hash_cl)
                })
                .await?
            {
                let mut out: FreezeProposalReceipt = serde_json::from_value(rec.response)?;
                out.idempotent_replay = true;
                return Ok(out);
            }
        }

        let (all_trials, trial_metas) = {
            let rid = self.run_id.clone();
            self.persistence
                .query_store(move |s, _| {
                    Ok((
                        s.list_tpe_trials(&rid)?,
                        list_tpe_trial_metadata(s.connection(), &rid)?,
                    ))
                })
                .await?
        };

        let mut gov = self.inner.lock().await;
        let has_suspect = !gov.trust_state.suspect_candidates.is_empty();

        // Pre-validate ticket, branch, and parent lineage BEFORE touching SQLite (`R03`).
        let issued_ticket = match req.ticket_id.as_deref() {
            Some(tid) => {
                let tk = gov.resolve_ticket(tid).ok_or_else(|| {
                    BrachisError::Validation(format!(
                        "ticket_conflict: ticket_id {tid:?} is unknown, expired, or already consumed"
                    ))
                })?;
                if let (Some(req_b), Some(tk_b)) = (req.branch_index, tk.branch_index)
                    && req_b != tk_b
                {
                    return Err(BrachisError::Validation(format!(
                        "branch_conflict: ticket {tid:?} is bound to branch b{tk_b}, got branch b{req_b}"
                    )));
                }
                if let (Some(req_p), Some(tk_p)) = (req.parent_id, tk.parent_id)
                    && req_p != tk_p
                {
                    return Err(BrachisError::Validation(format!(
                        "parent_conflict: ticket {tid:?} is bound to parent {tk_p}, got {req_p}"
                    )));
                }
                Some(tk)
            }
            None => None,
        };

        let resolved_parent_id = if req.is_seed && req.parent_id.is_none() {
            None
        } else {
            req.parent_id
                .or_else(|| issued_ticket.as_ref().and_then(|t| t.parent_id))
                .or_else(|| gov.trusted_comparison_baseline().map(|(id, _)| id))
        };

        if let Some(pid) = resolved_parent_id {
            if gov.is_candidate_untrusted(pid) {
                return Err(BrachisError::InvalidState(format!(
                    "tainted_parent_candidate: parent {pid} is marked suspect or invalidated"
                )));
            }
            if gov.archive.get(pid).is_none() {
                let in_db = self
                    .persistence
                    .get_candidate(self.run_id.clone(), pid)
                    .await?
                    .is_some();
                if !in_db {
                    return Err(BrachisError::Validation(format!(
                        "parent_conflict: parent_id {pid} does not exist in run {}",
                        self.run_id
                    )));
                }
            }
        }

        // Validate TPE trial & detect manual parameter overrides (`Section 4.3`, `R10`).
        let mut resolved_tpe_trial_id = req.tpe_trial_id;
        let mut tpe_param_rebound = false;
        let mut closed_original_trial: Option<(TpeTrial, String)> = None;
        let mut fresh_rebound_trial: Option<(TpeTrial, TpeTrialMetadataRow)> = None;
        let mut frozen_tpe_params: Option<BTreeMap<String, Value>> = None;

        if let Some(tid) = req.tpe_trial_id {
            let trial = all_trials
                .iter()
                .find(|t| t.trial_id == tid)
                .cloned()
                .ok_or_else(|| {
                    BrachisError::Validation(format!(
                        "invalid_tpe_trial: trial_id {tid} does not exist in run {}",
                        self.run_id
                    ))
                })?;
            if trial.state != EvalStatus::Pending {
                return Err(BrachisError::InvalidState(format!(
                    "tpe_trial_already_closed: trial_id {tid} is already settled ({:?})",
                    trial.state
                )));
            }
            if trial.params.is_empty() || !trial.params.keys().all(|k| is_valid_param_identifier(k))
            {
                return Err(BrachisError::Validation(format!(
                    "invalid_tpe_trial: trial_id {tid} contains invalid parameter identifiers; close via brachis_evaluate(action=\"review_measurement\")"
                )));
            }

            let mut combined_param_src = String::new();
            let mut combined_all_src = String::new();
            for content in req.candidate_files.values() {
                combined_all_src.push_str(content);
                combined_all_src.push('\n');
                if content.contains("EVOLVE-PARAM(") {
                    combined_param_src.push_str(content);
                    combined_param_src.push('\n');
                }
            }
            if !combined_param_src.is_empty() {
                let schema = parse_evolve_params(&combined_param_src)?;
                if !schema.bindings.is_empty() {
                    let space = SearchSpace::from_tpe_space(
                        schema.space.clone(),
                        schema.conditions.clone(),
                    )?;
                    let actual_space_hash = space.space_hash();
                    let actual_skel_hash = compute_param_skeleton_hash(&combined_param_src);
                    let actual_all_skel_hash = compute_param_skeleton_hash(&combined_all_src);
                    if let Some(meta_row) = trial_metas.iter().find(|m| m.trial_id == tid) {
                        if meta_row.space_hash != actual_space_hash {
                            return Err(BrachisError::Validation(format!(
                                "tpe_space_mismatch: trial {tid} bound to space {}, candidate has space {actual_space_hash}",
                                meta_row.space_hash
                            )));
                        }
                        if let Some(ref exp_skel) = meta_row.skeleton_hash
                            && exp_skel != &actual_skel_hash
                            && exp_skel != &actual_all_skel_hash
                        {
                            return Err(BrachisError::Validation(format!(
                                "tpe_skeleton_mismatch: trial {tid} bound to skeleton {exp_skel}, candidate changed code skeleton to {actual_all_skel_hash}"
                            )));
                        }
                    }

                    let mut actual_params = BTreeMap::new();
                    for b in &schema.bindings {
                        actual_params.insert(b.name.clone(), b.initial_value.clone());
                    }
                    space.validate_trial_params(&actual_params)?;

                    let mismatched = trial.params.iter().any(|(name, expected_val)| {
                        schema.is_active(name, &actual_params)
                            && actual_params.get(name).is_some_and(|actual_val| {
                                !json_values_match(actual_val, expected_val)
                            })
                    });
                    if mismatched {
                        let mut closed_orig = trial.clone();
                        closed_orig.state = EvalStatus::Rejected;
                        closed_orig.score = None;
                        closed_original_trial =
                            Some((closed_orig, "manual_param_override_closed".to_owned()));

                        let next_tid = all_trials
                            .iter()
                            .map(|t| t.trial_id)
                            .max()
                            .unwrap_or(0)
                            .saturating_add(1);
                        let fresh = TpeTrial {
                            trial_id: next_tid,
                            params: actual_params.clone(),
                            score: None,
                            state: EvalStatus::Pending,
                        };
                        let now = Utc::now();
                        let meta_row = TpeTrialMetadataRow {
                            run_id: self.run_id.clone(),
                            trial_id: next_tid,
                            requested_algorithm: "manual_override".to_owned(),
                            resolved_algorithm: "manual_override".to_owned(),
                            sampling_phase: "manual_override".to_owned(),
                            valid_observations: 0,
                            space_hash: actual_space_hash,
                            skeleton_hash: Some(actual_skel_hash),
                            protocol_hash: req.protocol_hash.clone(),
                            baseline_id: resolved_parent_id,
                            dataset_version: None,
                            rng_seed: gov.config.random_seed,
                            rng_state_digest: format!("manual_from_trial_{tid}"),
                            close_reason: None,
                            manual_override_of_trial_id: Some(tid),
                            created_at: now,
                            updated_at: now,
                        };
                        resolved_tpe_trial_id = Some(next_tid);
                        tpe_param_rebound = true;
                        frozen_tpe_params = Some(actual_params);
                        fresh_rebound_trial = Some((fresh, meta_row));
                    } else {
                        frozen_tpe_params = Some(actual_params);
                    }
                }
            } else {
                frozen_tpe_params = Some(trial.params.clone());
            }
        }

        let entry_code = req
            .candidate_files
            .get(&entrypoint)
            .cloned()
            .unwrap_or_default();
        let num_islands = gov.archive.num_islands().max(1);
        let island_idx = req
            .island_id
            .or_else(|| issued_ticket.as_ref().map(|t| t.island_id.index()))
            .unwrap_or(0)
            .min(num_islands.saturating_sub(1));
        let branch_index = req
            .branch_index
            .or_else(|| issued_ticket.as_ref().and_then(|t| t.branch_index));
        let variation_op = if req.is_seed
            || (resolved_parent_id.is_none() && gov.progress.total_evaluations == 0)
        {
            VariationOpKind::Seed
        } else {
            issued_ticket
                .as_ref()
                .map_or(VariationOpKind::Manual, |t| t.variation_op)
        };
        let search_mode = req
            .search_mode
            .or_else(|| issued_ticket.as_ref().map(|t| t.search_mode));

        let check_prop = Proposal {
            id: CandidateId::new(),
            parent_id: resolved_parent_id,
            secondary_parent_ids: req.secondary_parent_ids.clone(),
            island_id: IslandId::new(island_idx),
            variation_op,
            proposed_code: entry_code.clone(),
            diff_patch: None,
            rationale: Some(req.hypothesis.clone()),
            thought: req.thought.clone(),
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: req.candidate_files.clone(),
            entrypoint_path: Some(entrypoint.clone()),
            paradigm: req.paradigm.clone(),
            search_mode,
            ticket_id: req.ticket_id.clone(),
            branch_index,
            mcts_node_id: issued_ticket.as_ref().and_then(|t| t.mcts_node_id),
            tpe_trial_id: resolved_tpe_trial_id,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };
        let parent_ref = resolved_parent_id.and_then(|pid| gov.archive.get(pid));
        if let PreGateVerdict::Reject { reasons } = gov.run_pre_gate(&check_prop, parent_ref) {
            return Err(BrachisError::Validation(format!(
                "pre_gate_rejected: {}",
                reasons.join("; ")
            )));
        }

        let candidate_id = check_prop.id;
        let parent_gen = parent_ref.map_or(0, |p| p.generation + 1);
        let (code_bytes, code_kb, main_kb, file_count) =
            compute_code_size_metrics(&entry_code, &req.candidate_files, Some(entrypoint.as_str()));
        let mut metrics = BTreeMap::new();
        metrics.insert("code_bytes".to_owned(), code_bytes);
        metrics.insert("code_kb".to_owned(), code_kb);
        metrics.insert("main_kb".to_owned(), main_kb);
        metrics.insert("file_count".to_owned(), file_count);

        let canonical_for_hash =
            canonical_candidate_text(&entry_code, &req.candidate_files, Some(&entrypoint));
        let code_hash = code_sha256(&canonical_for_hash);
        let protocol_hash = req
            .protocol_hash
            .clone()
            .unwrap_or_else(|| "default_protocol".to_owned());

        let mut metadata = BTreeMap::new();
        metadata.insert("frozen_proposal".to_owned(), Value::Bool(true));
        metadata.insert(
            "source_hash".to_owned(),
            Value::String(source_manifest.manifest_hash.clone()),
        );
        metadata.insert(
            "expected_execution_hash".to_owned(),
            Value::String(expected_execution_manifest.manifest_hash.clone()),
        );
        metadata.insert(
            "source_manifest".to_owned(),
            serde_json::to_value(&source_manifest)?,
        );
        metadata.insert(
            "expected_execution_manifest".to_owned(),
            serde_json::to_value(&expected_execution_manifest)?,
        );
        metadata.insert(
            "require_verified_execution_manifest".to_owned(),
            Value::Bool(true),
        );
        metadata.insert(
            "protocol_hash".to_owned(),
            Value::String(protocol_hash.clone()),
        );
        if let Some(ref bh) = req.build_hash {
            metadata.insert("build_hash".to_owned(), Value::String(bh.clone()));
        }
        if let Some(ref tk) = req.ticket_id {
            metadata.insert("ticket_id".to_owned(), Value::String(tk.clone()));
        }
        if let Some(tid) = resolved_tpe_trial_id {
            metadata.insert("tpe_trial_id".to_owned(), serde_json::json!(tid));
        }
        if let Some(ref th) = req.thought {
            metadata.insert("thought".to_owned(), Value::String(th.clone()));
        }
        if let Some(nid) = issued_ticket.as_ref().and_then(|t| t.mcts_node_id) {
            metadata.insert("mcts_node_id".to_owned(), serde_json::json!(nid));
        }

        let frozen_program = Program {
            id: candidate_id,
            run_id: self.run_id.clone(),
            parent_id: resolved_parent_id,
            secondary_parent_ids: req.secondary_parent_ids,
            island_id: IslandId::new(island_idx),
            generation: parent_gen,
            iteration_found: gov.progress.iteration + 1,
            code: entry_code,
            language: gov
                .config
                .language
                .clone()
                .unwrap_or_else(|| "python".to_owned()),
            code_hash,
            git_oid: None,
            metrics,
            features: BTreeMap::new(),
            eval_report: None,
            variation_op: Some(variation_op),
            migrant: false,
            offspring_count: 0,
            candidate_files: req.candidate_files,
            entrypoint_path: Some(entrypoint),
            paradigm: req.paradigm,
            search_mode,
            branch_index,
            acceptance: AcceptanceState::Pending,
            tokens_used: None,
            changes_description: Some(req.hypothesis),
            tpe_params: frozen_tpe_params,
            migrated_from_island: None,
            migration_reason: None,
            metadata,
            created_at: Utc::now(),
        };

        // Stage ticket consumption; publish to `gov.active_tickets` only after DB commit succeeds!
        let mut staged_tickets = gov.active_tickets.clone();
        if let Some(ref tid) = req.ticket_id {
            staged_tickets.remove(tid);
        }
        let tickets_json = serde_json::to_value(&staged_tickets)?;

        let rid = self.run_id.clone();
        let caller_id = req.client_id.clone();
        let lease_ep = req.lease_epoch;
        let exp_rev = req.expected_revision;
        let req_id_opt = req.request_id.clone();
        let ticket_id_cl = req.ticket_id.clone();
        let build_hash_cl = req.build_hash.clone();
        let src_hash = source_manifest.manifest_hash;
        let exec_hash = expected_execution_manifest.manifest_hash;
        let closed_orig_id = closed_original_trial.as_ref().map(|(t, _)| t.trial_id);

        let receipt = self
            .persistence
            .execute_tx(move |store, state_dir| {
                let conn = store.connection();
                if let Some(ref req_id) = req_id_opt
                    && let Some(existing) = lookup_or_verify_receipt(conn, &rid, req_id, &req_hash)?
                {
                    let mut out: FreezeProposalReceipt = serde_json::from_value(existing.response)?;
                    out.idempotent_replay = true;
                    return Ok(out);
                }
                let _access = verify_run_write_access(
                    conn,
                    &rid,
                    &WriteAccessRequest {
                        category: Some(WriteAccessCategory::ResearchMutation),
                        caller_id: caller_id.as_deref(),
                        lease_epoch: lease_ep,
                        expected_revision: exp_rev,
                        has_suspect_measurements: has_suspect,
                    },
                )?;
                let (new_rev, _) = check_and_advance_revision(conn, &rid, exp_rev)?;
                let blobs = BlobStore::for_run_lazy(state_dir, &rid);
                store.upsert_candidate(&frozen_program, Some(&blobs))?;
                store.upsert_bandit_state(&rid, ACTIVE_TICKETS_KEY, &tickets_json)?;

                if let Some((ref closed_tr, ref reason)) = closed_original_trial {
                    store.upsert_tpe_trial(&rid, closed_tr, None)?;
                    conn.prepare_cached(
                        "UPDATE tpe_trial_metadata SET close_reason = ?3, updated_at = ?4
                         WHERE run_id = ?1 AND trial_id = ?2",
                    )?
                    .execute(rusqlite::params![
                        rid.as_str(),
                        closed_tr.trial_id as i64,
                        reason,
                        Utc::now().to_rfc3339()
                    ])?;
                }
                if let Some((ref fresh_tr, ref meta_row)) = fresh_rebound_trial {
                    store.upsert_tpe_trial(&rid, fresh_tr, Some(candidate_id))?;
                    upsert_tpe_trial_metadata(conn, meta_row)?;
                }

                let mut out = FreezeProposalReceipt {
                    run_id: rid.as_str().to_owned(),
                    candidate_id,
                    parent_id: resolved_parent_id,
                    ticket_id: ticket_id_cl,
                    resolved_tpe_trial_id,
                    tpe_param_rebound,
                    closed_original_trial_id: closed_orig_id,
                    source_hash: src_hash,
                    build_hash: build_hash_cl,
                    expected_execution_hash: exec_hash,
                    protocol_hash,
                    committed_revision: new_rev,
                    event_seq: 0,
                    idempotent_replay: false,
                };
                let ev_payload = serde_json::to_value(&out)?;
                let cid_str = candidate_id.to_string();
                let ev = append_run_event(
                    conn,
                    new_rev,
                    NewRunEvent {
                        run_id: &rid,
                        event_type: "proposal_frozen",
                        object_id: Some(&cid_str),
                        request_id: req_id_opt.as_deref(),
                        payload: &ev_payload,
                        reason: frozen_program.changes_description.as_deref(),
                        operator: caller_id.as_deref(),
                    },
                )?;
                out.event_seq = ev.event_seq;
                if let Some(req_id) = req_id_opt {
                    insert_request_receipt(
                        conn,
                        &RequestReceiptRow {
                            run_id: rid,
                            request_id: req_id,
                            caller_id,
                            request_hash: req_hash,
                            response: serde_json::to_value(&out)?,
                            committed_revision: new_rev,
                            created_at: Utc::now(),
                        },
                    )?;
                }
                Ok(out)
            })
            .await?;

        if !receipt.idempotent_replay {
            gov.active_tickets = staged_tickets;
        }
        Ok(receipt)
    }
}
