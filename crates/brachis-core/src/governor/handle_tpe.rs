//! Constant-tuner hyperparameter suggestion (`tpe_suggest*`) and trial outcome reporting
//! (`tell_tpe_trial`) for [`EngineHandle`].

use std::collections::BTreeMap;

use chrono::Utc;

use crate::error::{BrachisError, Result};
use crate::model::{CandidateId, EvalStatus, Program, TpeSpace, TpeTrial};
use crate::tuner::{ConstantTuner, TunerAlgorithm, TunerConfig};

use super::handle::EngineHandle;

/// Options for idempotent, lease-guarded [`EngineHandle::tpe_suggest_with_options`] (`Plan 03 Section 4.3`, `R10`, `R13`).
#[derive(Debug, Clone, Default)]
pub struct TpeSuggestOptions {
    pub request_id: Option<String>,
    pub client_id: Option<String>,
    pub lease_epoch: Option<u64>,
    pub expected_revision: Option<u64>,
    pub requested_algorithm: Option<String>,
    pub protocol_hash: Option<String>,
    pub baseline_id: Option<CandidateId>,
    pub dataset_version: Option<String>,
    pub n_startup_trials: Option<usize>,
}

/// Detailed hyperparameter suggestion receipt bundling phase, observations, and hashes (`Section 6.2`, `E14`, `E15`, `R10`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TpeSuggestionDetail {
    pub trial: TpeTrial,
    pub substituted_code: Option<String>,
    pub resolved_algorithm: String,
    pub sampling_phase: String,
    pub valid_observations: usize,
    pub space_hash: String,
    pub skeleton_hash: Option<String>,
    #[serde(default)]
    pub rng_state_digest: String,
    #[serde(default)]
    pub committed_revision: u64,
    #[serde(default)]
    pub idempotent_replay: bool,
}

impl EngineHandle {
    /// Reports an observed score for a persisted TPE trial ID (`true` if found and updated).
    pub async fn tell_tpe_trial(&self, trial_id: &str, score: f64) -> Result<bool> {
        self.inner
            .lock()
            .await
            .tell_tpe_trial_inner(trial_id, score, None, Some(EvalStatus::Passed))
            .await
    }

    /// Warm-starts a constant tuner from archived programs and persisted TPE trials, then suggests the next trial.
    pub async fn tpe_suggest(
        &self,
        source_code: Option<&str>,
        space: Option<TpeSpace>,
        algorithm: TunerAlgorithm,
    ) -> Result<(TpeTrial, Option<String>)> {
        let detail = self
            .tpe_suggest_detailed(source_code, space, algorithm)
            .await?;
        Ok((detail.trial, detail.substituted_code))
    }

    /// Warm-starts a constant tuner and returns full phase, valid-observation, space, and skeleton metadata (`Section 6.2`).
    pub async fn tpe_suggest_detailed(
        &self,
        source_code: Option<&str>,
        space: Option<TpeSpace>,
        algorithm: TunerAlgorithm,
    ) -> Result<TpeSuggestionDetail> {
        self.tpe_suggest_with_options(source_code, space, algorithm, TpeSuggestOptions::default())
            .await
    }

    /// Warm-starts a constant tuner strictly from verified same-space observations, enforces
    /// idempotent `request_id` receipts, write-lease/lifecycle guards, and authorized trial caps (`Section 4.3`, `R10`, `R13`).
    pub async fn tpe_suggest_with_options(
        &self,
        source_code: Option<&str>,
        space: Option<TpeSpace>,
        algorithm: TunerAlgorithm,
        opts: TpeSuggestOptions,
    ) -> Result<TpeSuggestionDetail> {
        let skeleton_hash = source_code.map(crate::code::params::compute_param_skeleton_hash);
        let req_algo_label = opts
            .requested_algorithm
            .clone()
            .unwrap_or_else(|| algorithm.canonical_name().to_owned());
        let req_hash = crate::storage::sqlite_external::semantic_request_hash(&serde_json::json!({
            "algorithm": algorithm.canonical_name(),
            "baseline_id": opts.baseline_id,
            "dataset_version": opts.dataset_version,
            "n_startup_trials": opts.n_startup_trials,
            "operation": "tpe_suggest",
            "protocol_hash": opts.protocol_hash,
            "requested_algorithm": req_algo_label,
            "run_id": self.run_id.as_str(),
            "skeleton_hash": skeleton_hash,
            "space": space,
        }));
        if let Some(ref req_id) = opts.request_id {
            let rid = self.run_id.clone();
            let req_id_cl = req_id.clone();
            let req_hash_cl = req_hash.clone();
            if let Some(rec) = self
                .persistence
                .query_store(move |s, _| {
                    crate::storage::sqlite_ledger::lookup_or_verify_receipt(
                        s.connection(),
                        &rid,
                        &req_id_cl,
                        &req_hash_cl,
                    )
                })
                .await?
            {
                let mut detail: TpeSuggestionDetail = serde_json::from_value(rec.response)?;
                detail.idempotent_replay = true;
                return Ok(detail);
            }
        }

        let (seed, has_suspect, untrusted_ids, archived_progs) = {
            let gov = self.inner.lock().await;
            let mut untrusted = gov.trust_state.suspect_candidates.clone();
            untrusted.extend(gov.trust_state.invalidated_candidates.iter().copied());
            let clean_progs: Vec<Program> = gov
                .archive
                .all_programs()
                .filter(|p| {
                    !p.migrant
                        && !untrusted.contains(&p.id)
                        && p.metadata
                            .get("is_artifact_retest")
                            .and_then(|v| v.as_bool())
                            != Some(true)
                        && p.metadata.get("pregate_rejected").and_then(|v| v.as_bool())
                            != Some(true)
                        && p.metadata
                            .get("manifest_quarantined")
                            .and_then(|v| v.as_bool())
                            != Some(true)
                })
                .cloned()
                .collect();
            (
                gov.config.random_seed,
                !gov.trust_state.suspect_candidates.is_empty(),
                untrusted,
                clean_progs,
            )
        };

        let (access, raw_trials, trial_metas) = {
            let rid = self.run_id.clone();
            let caller = opts.client_id.clone();
            let ep = opts.lease_epoch;
            let exp_rev = opts.expected_revision;
            self.persistence
                .query_store(move |s, _| {
                    let conn = s.connection();
                    let acc = crate::storage::sqlite_external::verify_run_write_access(
                        conn,
                        &rid,
                        &crate::storage::sqlite_external::WriteAccessRequest {
                            category: Some(
                                crate::storage::sqlite_external::WriteAccessCategory::NewTicketOrTrial,
                            ),
                            caller_id: caller.as_deref(),
                            lease_epoch: ep,
                            expected_revision: exp_rev,
                            has_suspect_measurements: has_suspect,
                        },
                    )?;
                    let trs = s.list_tpe_trials(&rid)?;
                    let metas =
                        crate::storage::sqlite_external::list_tpe_trial_metadata(conn, &rid)?;
                    let mut tr_cands = std::collections::BTreeMap::new();
                    let mut stmt = conn.prepare_cached(
                        "SELECT trial_id, candidate_id FROM tpe_trials WHERE run_id = ?1 AND candidate_id IS NOT NULL",
                    )?;
                    let rows = stmt.query_map(rusqlite::params![rid.as_str()], |r| {
                        Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
                    })?;
                    for pair in rows {
                        let (tid, cid_s) = pair?;
                        if let Ok(cid) = cid_s.parse::<CandidateId>() {
                            tr_cands.insert(tid.max(0) as u64, cid);
                        }
                    }
                    Ok((acc, (trs, tr_cands), metas))
                })
                .await?
        };
        let (trials, trial_cand_map) = raw_trials;

        if access.binding.execution_mode.is_external()
            && let Some(pending) = trials.iter().find(|t| t.state == EvalStatus::Pending)
        {
            return Err(BrachisError::InvalidState(format!(
                "active_pending_trial_exists: trial {} is still pending; apply or close it before requesting a new trial",
                pending.trial_id
            )));
        }

        let mut cfg = TunerConfig {
            algorithm,
            seed,
            ..TunerConfig::default()
        };
        if let Some(nst) = opts.n_startup_trials {
            cfg.n_startup_trials = nst.max(1);
        }
        let mut tuner = match (source_code, space) {
            (Some(src), _) => ConstantTuner::from_source(src, cfg)?,
            (None, Some(sp)) => ConstantTuner::new(sp, cfg)?,
            (None, None) => {
                return Err(BrachisError::Validation(
                    "tpe_suggest requires either source_path, source_code, or params".to_owned(),
                ));
            }
        };
        let space_hash = tuner.space().space_hash();

        let meta_by_id: BTreeMap<u64, _> =
            trial_metas.into_iter().map(|m| (m.trial_id, m)).collect();
        let filtered_trials: Vec<TpeTrial> = trials
            .into_iter()
            .map(|mut t| {
                let untrusted_cand = trial_cand_map
                    .get(&t.trial_id)
                    .is_some_and(|cid| untrusted_ids.contains(cid));
                let meta_incompatible = meta_by_id.get(&t.trial_id).is_some_and(|m| {
                    m.space_hash != space_hash
                        || m.close_reason.is_some()
                        || (opts.protocol_hash.is_some()
                            && m.protocol_hash.is_some()
                            && m.protocol_hash != opts.protocol_hash)
                });
                if untrusted_cand || meta_incompatible || !t.score.is_some_and(f64::is_finite) {
                    if t.state == EvalStatus::Passed {
                        t.state = EvalStatus::Rejected;
                    }
                    t.score = None;
                }
                t
            })
            .collect();

        tuner.warm_start(&filtered_trials);
        if !archived_progs.is_empty() && !access.binding.execution_mode.is_external() {
            tuner.warm_start_from_programs(&archived_progs);
        }
        let valid_observations = tuner.valid_observations();
        let sampling_phase = tuner.sampling_phase().to_owned();
        let (trial, substituted_code) = if source_code.is_some() {
            let (t, c) = tuner.suggest_code()?;
            (t, Some(c))
        } else {
            (tuner.ask()?, None)
        };
        let resolved_algorithm = algorithm.canonical_name().to_owned();
        let rng_state_digest = crate::eval::manifest::sha256_hex(
            format!(
                "{}:{}:{}:{}:{}",
                seed, resolved_algorithm, space_hash, trial.trial_id, valid_observations
            )
            .as_bytes(),
        );
        let now = Utc::now();
        let meta_row = crate::storage::sqlite_external::TpeTrialMetadataRow {
            run_id: self.run_id.clone(),
            trial_id: trial.trial_id,
            requested_algorithm: req_algo_label,
            resolved_algorithm: resolved_algorithm.clone(),
            sampling_phase: sampling_phase.clone(),
            valid_observations,
            space_hash: space_hash.clone(),
            skeleton_hash: skeleton_hash.clone(),
            protocol_hash: opts.protocol_hash,
            baseline_id: opts.baseline_id,
            dataset_version: opts.dataset_version,
            rng_seed: seed,
            rng_state_digest: rng_state_digest.clone(),
            close_reason: None,
            manual_override_of_trial_id: None,
            created_at: now,
            updated_at: now,
        };

        let detail = TpeSuggestionDetail {
            trial: trial.clone(),
            substituted_code,
            resolved_algorithm,
            sampling_phase,
            valid_observations,
            space_hash,
            skeleton_hash,
            rng_state_digest,
            committed_revision: 0,
            idempotent_replay: false,
        };

        let rid = self.run_id.clone();
        let req_id_opt = opts.request_id;
        let caller_opt = opts.client_id;
        let exp_rev = opts.expected_revision;
        let detail_cl = detail.clone();
        let committed = self
            .persistence
            .execute_tx(move |store, _| {
                let conn = store.connection();
                if let Some(ref req_id) = req_id_opt
                    && let Some(rec) = crate::storage::sqlite_ledger::lookup_or_verify_receipt(
                        conn, &rid, req_id, &req_hash,
                    )?
                {
                    let mut out: TpeSuggestionDetail = serde_json::from_value(rec.response)?;
                    out.idempotent_replay = true;
                    return Ok(out);
                }
                let (new_rev, _) =
                    crate::storage::sqlite_ledger::check_and_advance_revision(conn, &rid, exp_rev)?;
                store.upsert_tpe_trial(&rid, &trial, None)?;
                crate::storage::sqlite_external::upsert_tpe_trial_metadata(conn, &meta_row)?;
                let mut stored = detail_cl;
                stored.committed_revision = new_rev;
                let ev_payload = serde_json::json!({
                    "trial_id": stored.trial.trial_id,
                    "resolved_algorithm": stored.resolved_algorithm,
                    "sampling_phase": stored.sampling_phase,
                    "valid_observations": stored.valid_observations,
                    "space_hash": stored.space_hash,
                    "skeleton_hash": stored.skeleton_hash,
                });
                let tid_str = stored.trial.trial_id.to_string();
                let _ev = crate::storage::sqlite_ledger::append_run_event(
                    conn,
                    new_rev,
                    crate::storage::sqlite_ledger::NewRunEvent {
                        run_id: &rid,
                        event_type: "tpe_trial_suggested",
                        object_id: Some(&tid_str),
                        request_id: req_id_opt.as_deref(),
                        payload: &ev_payload,
                        reason: None,
                        operator: caller_opt.as_deref(),
                    },
                )?;
                if let Some(req_id) = req_id_opt {
                    crate::storage::sqlite_ledger::insert_request_receipt(
                        conn,
                        &crate::storage::sqlite_ledger::RequestReceiptRow {
                            run_id: rid,
                            request_id: req_id,
                            caller_id: caller_opt,
                            request_hash: req_hash,
                            response: serde_json::to_value(&stored)?,
                            committed_revision: new_rev,
                            created_at: Utc::now(),
                        },
                    )?;
                }
                Ok(stored)
            })
            .await?;
        Ok(committed)
    }
}
