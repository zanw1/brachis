//! Run initialization, status queries, archive search, insight recording,
//! Fork-and-Flush handoff briefs, and `brachis://` resource reads.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use brachis_core::config::{EvolutionConfig, SandboxMode};
use brachis_core::eval::contract::{ExecutionMode, canonical_payload_hash};
use brachis_core::eval::manifest::engine_build_id;
use brachis_core::governor::{EngineHandle, ResumeConfigOverrides};
use brachis_core::model::*;
use brachis_core::storage::blobs::sanitize_segment;
use brachis_core::storage::sqlite::{CandidateAcceptanceFilter, CandidateQuery, SqliteStore};
use brachis_core::storage::{
    NewRunEvent, RequestReceiptRow, RunExternalBinding, WriteAccessCategory, append_run_event,
    ensure_run_control, get_run_control, get_run_external_binding, insert_request_receipt,
    lookup_or_verify_receipt, set_run_external_binding,
};
use chrono::Utc;
use serde_json::Value;
use uuid::Uuid;

use super::{
    AttachedRunMeta, EngineMcpBackend, PreEvalCommit, ProposalDraft, read_workspace_files, round_dp,
};
use crate::backend::{BackendError, compute_multifile_diff, fitness_score, is_builtin_feature_dim};
use crate::resources::{
    EVALUATOR_CONTRACT_MARKDOWN, ResourceTarget, parse_resource_uri, slice_lines,
};
use crate::types::*;

fn collect_init_warnings(cfg: &EvolutionConfig, run_id: &str) -> Vec<String> {
    let mut warnings = Vec::new();
    if cfg.evaluator.use_llm_feedback {
        let msg = "use_llm_feedback=true is ignored in MCP runs; LLM-as-Judge feedback only runs under `brachis run` with API keys.".to_owned();
        tracing::warn!(run_id, "{msg}");
        warnings.push(msg);
    }
    if let Some(msg) =
        brachis_core::governor::recommended_islands(cfg.max_iterations, cfg.database.num_islands)
            .warning
    {
        tracing::warn!(run_id, "{msg}");
        warnings.push(msg);
    }
    warnings
}

/// Returns `true` when raw TOML explicitly sets `[prompt].max_code_length` (table, dotted, or inline).
fn toml_sets_prompt_max_code_length(raw: &str) -> bool {
    let mut section: Option<String> = None;
    let mut multiline_delim: Option<&'static str> = None;
    for line in raw.lines() {
        let mut s = line;
        if let Some(delim) = multiline_delim {
            if let Some(pos) = s.find(delim) {
                multiline_delim = None;
                s = &s[pos + delim.len()..];
            } else {
                continue;
            }
        }
        let mut code = String::with_capacity(s.len());
        let mut in_single = false;
        let mut in_double = false;
        let mut escaped = false;
        let chars: Vec<char> = s.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let ch = chars[i];
            if in_double {
                code.push(ch);
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_double = false;
                }
                i += 1;
                continue;
            }
            if in_single {
                code.push(ch);
                if ch == '\'' {
                    in_single = false;
                }
                i += 1;
                continue;
            }
            if i + 2 < chars.len() && ch == '"' && chars[i + 1] == '"' && chars[i + 2] == '"' {
                multiline_delim = Some("\"\"\"");
                break;
            }
            if i + 2 < chars.len() && ch == '\'' && chars[i + 1] == '\'' && chars[i + 2] == '\'' {
                multiline_delim = Some("'''");
                break;
            }
            if ch == '#' {
                break;
            }
            if ch == '"' {
                in_double = true;
            } else if ch == '\'' {
                in_single = true;
            }
            code.push(ch);
            i += 1;
        }
        let trimmed = code.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let inner = trimmed
                .trim_start_matches('[')
                .trim_end_matches(']')
                .trim()
                .trim_matches('"')
                .trim_matches('\'');
            section = Some(inner.to_owned());
            continue;
        }
        let Some((lhs, rhs)) = trimmed.split_once('=') else {
            continue;
        };
        let key = lhs.trim();
        fn norm_key(k: &str) -> &str {
            k.trim().trim_matches('"').trim_matches('\'')
        }
        if section.as_deref() == Some("prompt") && norm_key(key) == "max_code_length" {
            return true;
        }
        if section.is_none() {
            let parts: Vec<&str> = key.split('.').map(norm_key).collect();
            if parts == ["prompt", "max_code_length"] {
                return true;
            }
            if parts == ["prompt"]
                && rhs.trim_start().starts_with('{')
                && rhs
                    .trim()
                    .trim_start_matches('{')
                    .trim_end_matches('}')
                    .split(',')
                    .any(|entry| {
                        entry
                            .split_once('=')
                            .is_some_and(|(k, _)| norm_key(k) == "max_code_length")
                    })
            {
                return true;
            }
        }
    }
    false
}

/// Validates Docker CLI scalar options against empty values, flag injection, and control bytes.
fn validate_docker_option_value(label: &str, value: &str) -> Result<(), BackendError> {
    if value.trim().is_empty() || value.starts_with('-') || value.contains(['\0', '\r', '\n']) {
        return Err(BackendError::InvalidInput(format!(
            "invalid {label} {value:?} in brachis_run_init"
        )));
    }
    Ok(())
}

/// Validates a non-`TrustedHost` Docker bind mount as `<contained_host_path>:<abs_container_path>:ro`.
fn validate_docker_extra_mount(ws: &Path, spec: &str) -> Result<(), BackendError> {
    if spec.is_empty() || spec.contains(['\0', '\r', '\n', ',']) {
        return Err(BackendError::InvalidInput(format!(
            "invalid docker_extra_mounts entry {spec:?}: control characters and commas are forbidden"
        )));
    }
    let Some((host_and_container, mode)) = spec.rsplit_once(':') else {
        return Err(BackendError::InvalidInput(format!(
            "invalid docker_extra_mounts entry {spec:?}: expected <host_path>:<container_path>:ro"
        )));
    };
    if mode != "ro" {
        return Err(BackendError::InvalidInput(format!(
            "invalid docker_extra_mounts entry {spec:?}: mount mode must be ':ro' unless sandbox_mode=trusted_host"
        )));
    }
    let Some((host_raw, container_raw)) = host_and_container.split_once(':') else {
        return Err(BackendError::InvalidInput(format!(
            "invalid docker_extra_mounts entry {spec:?}: expected <host_path>:<container_path>:ro"
        )));
    };
    if host_raw.is_empty()
        || host_raw.starts_with('-')
        || container_raw.contains(':')
        || !container_raw.starts_with('/')
        || Path::new(container_raw)
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(BackendError::InvalidInput(format!(
            "invalid docker_extra_mounts entry {spec:?}: host path must be non-empty and container path must be absolute without '..' or ':'"
        )));
    }
    let _resolved = super::synthesis::resolve_contained_dir_in_roots(
        &[ws.to_path_buf()],
        Path::new(host_raw),
        "docker_extra_mounts",
    )?;
    Ok(())
}

fn build_effective_config_summary(cfg: &EvolutionConfig) -> EffectiveRunConfigSummary {
    EffectiveRunConfigSummary {
        preset: cfg.preset.to_string(),
        num_islands: cfg.database.num_islands,
        max_iterations: cfg.max_iterations,
        migration_interval: cfg.database.migration_interval,
        migration_rate: cfg.database.migration_rate,
        paired_interleaved_eval: cfg.evaluator.paired_interleaved_eval,
        paired_abba_repeats: cfg.evaluator.paired_abba_repeats,
        cascade_evaluation: cfg.evaluator.cascade_evaluation,
        cascade_thresholds: cfg.evaluator.cascade_thresholds.clone(),
        timing_repeats: cfg.evaluator.timing_repeats,
        early_stopping_patience: cfg.early_stopping_patience,
        novelty_threshold: cfg.database.similarity_threshold,
        disable_novelty_gate: cfg.database.disable_novelty_gate,
        compliance_mode: cfg.evaluator.compliance_mode.as_str().to_owned(),
        adaptive_arch_enabled: cfg.adaptive_arch.enabled,
        enforce_change_manifest: cfg.metrology.enforce_change_manifest,
        guard_metrics: cfg.evaluator.guard_metrics.clone(),
        branch_width: cfg.dream.branch_width,
        refine_steps: cfg.dream.refine_steps,
    }
}

fn resolve_config_file(ws: &Path, explicit: Option<&str>) -> Result<Option<PathBuf>, BackendError> {
    if let Some(raw) = explicit {
        let p = PathBuf::from(raw);
        let candidate = if p.is_absolute() { p } else { ws.join(p) };
        if !candidate.is_file() {
            return Err(BackendError::InvalidInput(format!(
                "config_path not found: {}",
                candidate.display()
            )));
        }
        return Ok(Some(candidate));
    }
    let default_toml = ws.join("brachis.toml");
    if default_toml.is_file() {
        return Ok(Some(default_toml));
    }
    let legacy_toml = ws.join("evolve.toml");
    if legacy_toml.is_file() {
        return Ok(Some(legacy_toml));
    }
    Ok(None)
}

impl EngineMcpBackend {
    pub(super) async fn run_init_impl(
        &self,
        params: RunInitParams,
    ) -> Result<RunInitOutput, BackendError> {
        Self::reject_ser(&params)?;
        let explicit_exec_mode = params.execution_mode.is_some();
        let exec_mode = params
            .execution_mode
            .map_or(ExecutionMode::Internal, ExecutionModeArg::into_core);
        let resolved_protocol_hash = match (&params.protocol_spec, &params.protocol_hash) {
            (Some(spec_dto), Some(explicit_h)) => {
                let computed = spec_dto
                    .clone()
                    .into_core()
                    .compute_protocol_hash()
                    .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
                if &computed != explicit_h {
                    return Err(BackendError::InvalidInput(format!(
                        "protocol_hash_mismatch: protocol_spec hashed to '{computed}', but protocol_hash was '{explicit_h}'"
                    )));
                }
                Some(computed)
            }
            (Some(spec_dto), None) => Some(
                spec_dto
                    .clone()
                    .into_core()
                    .compute_protocol_hash()
                    .map_err(|e| BackendError::InvalidInput(e.to_string()))?,
            ),
            (None, Some(explicit_h)) => {
                if explicit_h.trim().is_empty()
                    || explicit_h.contains('/')
                    || explicit_h.contains('\\')
                {
                    return Err(BackendError::InvalidInput(
                        "invalid protocol_hash: must be a portable non-empty hash digest without filesystem paths"
                            .to_owned(),
                    ));
                }
                Some(explicit_h.clone())
            }
            (None, None) => None,
        };
        if exec_mode.is_external() {
            if params.evaluate_seed == Some(true) {
                return Err(BackendError::InvalidInput(
                    "strict_external_mode: evaluate_seed=true is forbidden when execution_mode=external; freeze seed via brachis_freeze_proposal and commit verified external evidence via brachis_commit_external_result"
                        .to_owned(),
                ));
            }
            if params.seed_metrics.is_some() {
                return Err(BackendError::InvalidInput(
                    "strict_external_mode: unverified seed_metrics are forbidden when execution_mode=external; commit verified external baseline via brachis_commit_external_result"
                        .to_owned(),
                ));
            }
        }
        let init_req_hash = canonical_payload_hash(&serde_json::json!({
            "competition_id": params.competition_id,
            "execution_mode": exec_mode.as_str(),
            "external_run_id": params.external_run_id,
            "feature_dimensions": params.feature_dimensions,
            "guard_metrics": params.guard_metrics,
            "preset": params.preset,
            "protocol_hash": resolved_protocol_hash,
            "run_name": params.run_name,
            "workspace_dir": params.workspace_dir,
        }));
        let ws = PathBuf::from(&params.workspace_dir);
        let config_file = resolve_config_file(&ws, params.config_path.as_deref())?;
        let loaded_config_file = config_file.as_ref().map(|p| p.display().to_string());
        let toml_has_max_code_len = match config_file {
            Some(ref path) => fs::read_to_string(path)
                .ok()
                .is_some_and(|raw| toml_sets_prompt_max_code_length(&raw)),
            None => false,
        };
        let preset_override = params.preset.map(PresetArg::into_preset);
        let mut cfg = match config_file {
            Some(ref path) => {
                EvolutionConfig::from_file_with_preset_override(path, preset_override)?
            }
            None => {
                let mut base = EvolutionConfig::default();
                base.apply_preset(preset_override.unwrap_or(base.preset));
                base
            }
        };
        cfg.workspace_dir = ws.clone();
        cfg.state_dir = self.state_dir.clone();
        if let Some(ref rn) = params.run_name {
            cfg.run_name = Some(rn.clone());
        }
        if let Some(ref lang) = params.language {
            cfg.language = Some(lang.clone());
        }

        let seed_paths: Vec<String> = if !params.candidate_paths.is_empty() {
            params
                .candidate_paths
                .iter()
                .map(|p| sanitize_relative_path(p).map_err(BackendError::InvalidInput))
                .collect::<Result<_, _>>()?
        } else if let Some(ref rel) = params.initial_program_path {
            vec![sanitize_relative_path(rel).map_err(BackendError::InvalidInput)?]
        } else if !cfg.candidate_paths.is_empty() {
            cfg.candidate_paths
                .iter()
                .map(|p| {
                    sanitize_relative_path(&p.to_string_lossy()).map_err(BackendError::InvalidInput)
                })
                .collect::<Result<_, _>>()?
        } else if let Some(ref ip) = cfg.initial_program {
            vec![
                sanitize_relative_path(&ip.to_string_lossy())
                    .map_err(BackendError::InvalidInput)?,
            ]
        } else {
            Vec::new()
        };
        if let Some(first) = seed_paths.first() {
            cfg.initial_program = Some(PathBuf::from(first));
        }
        if !seed_paths.is_empty() {
            cfg.candidate_paths = seed_paths.iter().map(PathBuf::from).collect();
        }
        if let Some(ref eval_p) = params.evaluator_path {
            let p = PathBuf::from(eval_p);
            cfg.evaluator_file = Some(if !p.is_absolute() && ws.join(&p).exists() {
                ws.join(p)
            } else {
                p
            });
        } else if let Some(ref eval_p) = cfg.evaluator_file
            && !eval_p.is_absolute()
            && ws.join(eval_p).exists()
        {
            cfg.evaluator_file = Some(ws.join(eval_p));
        }
        if !params.feature_dimensions.is_empty() {
            cfg.database.feature_dimensions = params.feature_dimensions.clone();
        }
        if let Some(n) = params.num_islands {
            cfg.database.num_islands = n.max(1);
        }
        if let Some(m) = params.max_iterations {
            cfg.max_iterations = m.max(1);
        }
        if let Some(ps) = params.parent_strategy {
            cfg.database.parent_strategy = Some(ps);
        }
        if !params.lexicase_cases.is_empty() {
            cfg.database.lexicase_cases = params.lexicase_cases;
        }
        if let Some(max_len) = params.max_code_length {
            cfg.prompt.max_code_length = max_len;
        } else if !toml_has_max_code_len {
            cfg.prompt.max_code_length = DEFAULT_MCP_MAX_CODE_LENGTH;
        }
        if let Some(sb) = params.sandbox_mode {
            cfg.evaluator.sandbox_mode = sb.into_core();
        } else if loaded_config_file.is_none() {
            cfg.evaluator.sandbox_mode = SandboxMode::Local;
        }
        if let Some(img) = params.docker_image {
            cfg.evaluator.docker_image = Some(img);
        }
        if let Some(plat) = params.docker_platform {
            cfg.evaluator.docker_platform = Some(plat);
        }
        if !params.docker_extra_mounts.is_empty() {
            cfg.evaluator.docker_extra_mounts = params.docker_extra_mounts;
        }
        if !params.docker_env.is_empty() {
            cfg.evaluator.docker_env.extend(params.docker_env);
        }
        if !params.allow_unix_sockets.is_empty() {
            cfg.evaluator.allow_unix_sockets = params
                .allow_unix_sockets
                .into_iter()
                .map(PathBuf::from)
                .collect();
        }
        if let Some(t) = params.timeout_secs {
            cfg.evaluator.timeout_secs = t.max(1);
        }
        if let Some(r) = params.max_retries {
            cfg.evaluator.max_retries = r;
        }
        if let Some(ex) = params.exclusive_benchmark {
            cfg.evaluator.exclusive_benchmark = ex;
        } else if loaded_config_file.is_none() {
            cfg.evaluator.exclusive_benchmark = true;
        }
        if let Some(py) = params.python_bin {
            cfg.evaluator.python_bin = Some(py);
        }
        if let Some(w) = params.branch_width {
            cfg.dream.branch_width = w.max(1);
        }
        if let Some(r) = params.refine_steps {
            cfg.dream.refine_steps = r;
        }
        if let Some(bm) = params.baseline_mode {
            cfg.dream.baseline_mode = bm.into_core();
        }
        if let Some(use_shared) = params.use_shared_trace_pool {
            cfg.dream.use_shared_trace_pool = use_shared;
        }
        if let Some(pool_dir) = params.shared_trace_pool_dir {
            if params.use_shared_trace_pool.is_none() {
                cfg.dream.use_shared_trace_pool = true;
            }
            cfg.dream.shared_trace_pool_dir = Some(PathBuf::from(pool_dir));
        }
        if let Some(paired) = params.paired_interleaved_eval {
            cfg.evaluator.paired_interleaved_eval = paired;
        }
        if let Some(abba) = params.paired_abba_repeats {
            cfg.evaluator.paired_abba_repeats = abba;
        }
        if !params.guard_metrics.is_empty() {
            cfg.evaluator
                .guard_metrics
                .extend(params.guard_metrics.clone());
        }
        if let Some(mi) = params.migration_interval {
            cfg.database.migration_interval = mi;
        }
        if let Some(mr) = params.migration_rate {
            cfg.database.migration_rate = mr;
        }
        if let Some(ps) = params.population_size {
            cfg.database.population_size = ps.max(1);
        }
        if let Some(asz) = params.archive_size {
            cfg.database.archive_size = asz.max(1);
        }
        if let Some(fb) = params.feature_bins {
            cfg.database.feature_bins = fb.max(1);
        }
        if let Some(ce) = params.cascade_evaluation {
            cfg.evaluator.cascade_evaluation = ce;
        }
        if !params.cascade_thresholds.is_empty() {
            cfg.evaluator.cascade_thresholds = params.cascade_thresholds;
        }
        if let Some(tr) = params.timing_repeats {
            cfg.evaluator.timing_repeats = tr.max(1);
        }
        if let Some(wu) = params.warmup_runs {
            cfg.evaluator.warmup_runs = wu;
        }
        if let Some(pat) = params.early_stopping_patience {
            cfg.early_stopping_patience = Some(pat);
        }
        if let Some(ct) = params.convergence_threshold {
            cfg.convergence_threshold = ct;
        }
        if let Some(seed) = params.random_seed {
            cfg.random_seed = seed;
        }
        if let Some(frp) = params.full_rewrite_probability {
            cfg.prompt.full_rewrite_probability = frp;
        }
        if let Some(ssr) = params.stepping_stone_min_score_ratio {
            cfg.dream.stepping_stone_min_score_ratio = ssr;
        }
        if let Some(prm) = params.pareto_rel_margin {
            cfg.dream.pareto_rel_margin = prm;
        }
        if let Some(nt) = params.novelty_threshold {
            cfg.database.similarity_threshold = Some(nt);
        }
        if let Some(dng) = params.disable_novelty_gate {
            cfg.database.disable_novelty_gate = dng;
        }
        if let Some(cm) = params.compliance_mode {
            cfg.evaluator.compliance_mode = cm.into_core();
        }
        if let Some(abr) = params.max_ast_bloat_ratio {
            cfg.evaluator.max_ast_bloat_ratio = abr;
        }
        if let Some(aa) = params.adaptive_arch_enabled {
            cfg.adaptive_arch.enabled = aa;
        }
        if let Some(sp) = params.saturation_patience {
            cfg.adaptive_arch.saturation_patience = sp.max(1);
        }
        if let Some(ecm) = params.enforce_change_manifest {
            cfg.metrology.enforce_change_manifest = ecm;
        }
        super::validate_user_env_vars(&cfg.evaluator.docker_env, "brachis_run_init")?;
        if let Some(ref img) = cfg.evaluator.docker_image {
            validate_docker_option_value("docker_image", img)?;
        }
        if let Some(ref plat) = cfg.evaluator.docker_platform {
            validate_docker_option_value("docker_platform", plat)?;
        }
        if cfg.evaluator.sandbox_mode != SandboxMode::TrustedHost {
            for mount in &cfg.evaluator.docker_extra_mounts {
                validate_docker_extra_mount(&ws, mount)?;
            }
            for sock in &cfg.evaluator.allow_unix_sockets {
                brachis_core::eval::sandbox::validate_unix_socket_path(sock)
                    .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
            }
        }
        cfg.validate()?;

        // Check idempotent replay BEFORE collision policies (`FreshSlug` / `Resume` / `Reset` / `Error`).
        let mut collision_action = None;
        let db_path = if self.state_dir.join("brachis.db").is_file()
            || !self.state_dir.join("evolve.db").is_file()
        {
            self.state_dir.join("brachis.db")
        } else {
            self.state_dir.join("evolve.db")
        };
        if let Some(ref req_id) = params.request_id
            && db_path.is_file()
        {
            let ro_store = SqliteStore::open_read_only(&db_path)?;
            let preferred_id = cfg
                .run_name
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(RunId::from_slug);
            let mut matched = None;
            if let Some(ref tid) = preferred_id {
                matched =
                    lookup_or_verify_receipt(ro_store.connection(), tid, req_id, &init_req_hash)
                        .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
            }
            if matched.is_none()
                && let Ok(runs) = ro_store.list_runs(5000)
            {
                for rec in runs {
                    if preferred_id.as_ref() == Some(&rec.id) {
                        continue;
                    }
                    if let Some(hit) = lookup_or_verify_receipt(
                        ro_store.connection(),
                        &rec.id,
                        req_id,
                        &init_req_hash,
                    )
                    .map_err(|e| BackendError::InvalidInput(e.to_string()))?
                    {
                        matched = Some(hit);
                        break;
                    }
                }
            }
            if let Some(rec) = matched {
                let mut replayed: RunInitOutput = serde_json::from_value(rec.response)
                    .map_err(|e| BackendError::Internal(e.to_string()))?;
                if let Err(err) = self.get_run(&replayed.run_id).await {
                    tracing::debug!(
                        run_id = %replayed.run_id,
                        error = %err,
                        "idempotent replay run could not be attached"
                    );
                }
                replayed.idempotent_replay = true;
                return Ok(replayed);
            }
        }

        // Handle run_id collisions in SQLite so re-running with the same run_name never mixes history.
        if let Some(raw_name) = cfg
            .run_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            && db_path.is_file()
        {
            let target_id = RunId::from_slug(&raw_name);
            let exists_in_db = SqliteStore::open_read_only(&db_path)
                .ok()
                .and_then(|s| s.get_run(&target_id).ok().flatten())
                .is_some();
            if exists_in_db {
                match params.if_exists.unwrap_or_default() {
                    IfExistsPolicyArg::FreshSlug => {
                        let store = SqliteStore::open_read_only(&db_path)?;
                        let mut suffix = 2u64;
                        let fresh_name = loop {
                            let cand = format!("{raw_name}-run{suffix}");
                            let cid = RunId::from_slug(&cand);
                            if store.get_run(&cid)?.is_none() {
                                break cand;
                            }
                            suffix += 1;
                        };
                        collision_action = Some(format!("minted_fresh_slug:{fresh_name}"));
                        cfg.run_name = Some(fresh_name);
                    }
                    IfExistsPolicyArg::Resume => {
                        let handle =
                            EngineHandle::open_run(&self.state_dir, target_id.clone()).await?;
                        if let Some(ref req_id) = params.request_id {
                            let rid_q = target_id.clone();
                            let req_id_cl = req_id.clone();
                            let req_h_cl = init_req_hash.clone();
                            let rec_opt = handle
                                .persistence()
                                .query_store(move |s, _| {
                                    lookup_or_verify_receipt(
                                        s.connection(),
                                        &rid_q,
                                        &req_id_cl,
                                        &req_h_cl,
                                    )
                                })
                                .await
                                .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
                            if let Some(rec) = rec_opt {
                                let mut replayed: RunInitOutput =
                                    serde_json::from_value(rec.response)
                                        .map_err(|e| BackendError::Internal(e.to_string()))?;
                                replayed.idempotent_replay = true;
                                return Ok(replayed);
                            }
                        }
                        let rid_bind = target_id.clone();
                        let ext_run_id_cl = params.external_run_id.clone();
                        let comp_id_cl = params.competition_id.clone();
                        let proto_cl = resolved_protocol_hash.clone();
                        let max_tr = params.max_authorized_trials;
                        let max_tk = params.max_authorized_tickets;
                        let updated_bind = handle
                            .persistence()
                            .execute_tx(move |store, _| {
                                let conn = store.connection();
                                let cur = get_run_external_binding(conn, &rid_bind)?;
                                if explicit_exec_mode && cur.execution_mode != exec_mode {
                                    return Err(brachis_core::BrachisError::Validation(format!(
                                        "REQUEST_CONFLICT: run '{}' has execution_mode='{}', cannot resume as '{}'",
                                        rid_bind.as_str(),
                                        cur.execution_mode.as_str(),
                                        exec_mode.as_str()
                                    )));
                                }
                                if let (Some(ex_p), Some(new_p)) =
                                    (cur.protocol_hash.as_deref(), proto_cl.as_deref())
                                    && ex_p != new_p
                                {
                                    return Err(brachis_core::BrachisError::Validation(format!(
                                        "REQUEST_CONFLICT: run '{}' is bound to protocol_hash='{ex_p}', got '{new_p}'",
                                        rid_bind.as_str()
                                    )));
                                }
                                let merged = RunExternalBinding {
                                    execution_mode: cur.execution_mode,
                                    external_run_id: ext_run_id_cl.or(cur.external_run_id),
                                    competition_id: comp_id_cl.or(cur.competition_id),
                                    protocol_hash: proto_cl.or(cur.protocol_hash),
                                    max_authorized_trials: max_tr.or(cur.max_authorized_trials),
                                    max_authorized_tickets: max_tk.or(cur.max_authorized_tickets),
                                };
                                set_run_external_binding(conn, &rid_bind, &merged)?;
                                get_run_external_binding(conn, &rid_bind)
                            })
                            .await
                            .map_err(|e| BackendError::InvalidInput(e.to_string()))?;

                        if let Some(ref eval) = self.default_evaluator
                            && !updated_bind.execution_mode.is_external()
                        {
                            handle.set_evaluator(Arc::clone(eval)).await;
                        }
                        let eff_cfg = handle
                            .apply_resume_overrides(ResumeConfigOverrides {
                                max_iterations: params.max_iterations.map(|m| m.max(1)),
                                target_score: None,
                                early_stopping_patience: params.early_stopping_patience,
                                max_code_length: params.max_code_length,
                                guard_metrics: (!params.guard_metrics.is_empty())
                                    .then(|| params.guard_metrics.clone()),
                                enforce_change_manifest: params.enforce_change_manifest,
                            })
                            .await?;
                        if let Some(cadence) = params.pivot_cadence {
                            handle.set_pivot_cadence(cadence).await;
                        }
                        let num_islands = handle.island_count().await;
                        let run_id = handle.run_id().as_str().to_owned();
                        let dims = eff_cfg.database.feature_dimensions.clone();
                        let preset_str = eff_cfg.preset.to_string();
                        let sb_str = eff_cfg.evaluator.sandbox_mode.as_str().to_owned();
                        let eff_summary = build_effective_config_summary(&eff_cfg);
                        let warnings = collect_init_warnings(&eff_cfg, &run_id);
                        let show_ext =
                            explicit_exec_mode || updated_bind.execution_mode.is_external();
                        let out = RunInitOutput {
                            summary_uri: format!("brachis://runs/{run_id}/summary"),
                            run_id: run_id.clone(),
                            preset: preset_str,
                            sandbox_mode: sb_str,
                            num_islands,
                            feature_dimensions: dims.clone(),
                            seed_id: None,
                            seed_evaluated: false,
                            workspace_modified: false,
                            loaded_config_file,
                            collision_action: Some("resumed_existing".to_owned()),
                            effective_config: Some(eff_summary),
                            binary_stale_warning: crate::server::check_binary_staleness(),
                            execution_mode: show_ext
                                .then(|| updated_bind.execution_mode.as_str().to_owned()),
                            external_run_id: updated_bind.external_run_id,
                            competition_id: updated_bind.competition_id,
                            protocol_hash: updated_bind.protocol_hash,
                            engine_build_id: show_ext.then(|| engine_build_id().to_owned()),
                            warnings,
                            idempotent_replay: false,
                        };
                        if let Some(req_id) = params.request_id {
                            let rid_rec = target_id.clone();
                            let out_json = serde_json::to_value(&out)
                                .map_err(|e| BackendError::Internal(e.to_string()))?;
                            let req_h_cl = init_req_hash;
                            handle
                                .persistence()
                                .execute_tx(move |store, _| {
                                    let conn = store.connection();
                                    let ctrl = ensure_run_control(conn, &rid_rec)?;
                                    insert_request_receipt(
                                        conn,
                                        &RequestReceiptRow {
                                            run_id: rid_rec,
                                            request_id: req_id,
                                            caller_id: None,
                                            request_hash: req_h_cl,
                                            response: out_json,
                                            committed_revision: ctrl.revision,
                                            created_at: Utc::now(),
                                        },
                                    )
                                })
                                .await?;
                        }
                        self.attach_with_config(
                            handle,
                            AttachedRunMeta {
                                workspace_dir: ws,
                                output_dir: self.state_dir.join("runs").join(&run_id),
                                feature_dimensions: dims,
                                num_islands,
                                name: raw_name,
                            },
                            eff_cfg,
                            false,
                        )
                        .await;
                        return Ok(out);
                    }
                    IfExistsPolicyArg::Reset => {
                        self.runs.write().await.remove(target_id.as_str());
                        let store = SqliteStore::open(&db_path)?;
                        store.purge_run(&target_id)?;
                        let run_dir = self
                            .state_dir
                            .join("runs")
                            .join(sanitize_segment(target_id.as_str()));
                        if run_dir.exists()
                            && let Err(err) = fs::remove_dir_all(&run_dir)
                        {
                            tracing::warn!(path = %run_dir.display(), error = %err, "failed removing reset run_dir");
                        }
                        if ws.join(".git").exists()
                            && let Err(err) = Command::new("git")
                                .arg("-C")
                                .arg(&ws)
                                .args(["worktree", "prune"])
                                .output()
                        {
                            tracing::debug!(error = %err, "git worktree prune on reset failed");
                        }
                        collision_action = Some("reset_existing".to_owned());
                    }
                    IfExistsPolicyArg::Error => {
                        return Err(BackendError::InvalidInput(format!(
                            "run_id {:?} already exists in SQLite; pass if_exists=fresh_slug|resume|reset",
                            target_id.as_str()
                        )));
                    }
                }
            }
        }

        let effective_config = build_effective_config_summary(&cfg);
        let (dims, preset, sandbox_mode_str) = (
            cfg.database.feature_dimensions.clone(),
            cfg.preset.to_string(),
            cfg.evaluator.sandbox_mode.as_str().to_owned(),
        );
        let has_evaluator_path = cfg.evaluator_file.is_some();
        let should_eval_seed = !exec_mode.is_external()
            && params
                .evaluate_seed
                .unwrap_or(has_evaluator_path && params.seed_metrics.is_none());
        // Pre-validate evaluator presence and seed files BEFORE creating SQLite run records so
        // invalid `brachis_run_init` requests never leak orphan runs into the state database.
        if should_eval_seed && !has_evaluator_path && self.default_evaluator.is_none() {
            return Err(BackendError::InvalidInput(
                "configuration error: no evaluator configured for evaluate_seed=true; set evaluator_path or configure evaluator_file in brachis.toml".to_owned(),
            ));
        }
        let preloaded_seed_files = if !exec_mode.is_external() && !seed_paths.is_empty() {
            Some(read_workspace_files(&ws, &seed_paths)?)
        } else {
            None
        };
        let handle = EngineHandle::init_run(cfg.clone()).await?;
        if let Some(cadence) = params.pivot_cadence {
            handle.set_pivot_cadence(cadence).await;
        }
        // Attach evaluator FIRST before any seed auto-evaluation runs (internal mode only).
        if !exec_mode.is_external()
            && let Some(ref eval) = self.default_evaluator
        {
            handle.set_evaluator(Arc::clone(eval)).await;
        }
        let run_id = handle.run_id().as_str().to_owned();
        let mut seed_evaluated = false;

        // In strict `external` mode, never admit unverified workspace seed candidates silently (`Section 2.2`, `R02`).
        let seed_id = if let Some(files) = preloaded_seed_files {
            let ep = seed_paths[0].clone();
            let entry_code = files.get(&ep).cloned().unwrap_or_default();
            let candidate_files = if seed_paths.len() > 1 || !params.candidate_paths.is_empty() {
                files
            } else {
                BTreeMap::new()
            };
            let desc = if seed_paths.len() > 1 {
                format!("seed from {} files ({ep})", seed_paths.len())
            } else {
                format!("seed from {ep}")
            };
            let prop = Self::make_proposal(ProposalDraft {
                parent_id: None,
                secondary_parent_ids: Vec::new(),
                island: 0,
                op: VariationOpKind::Seed,
                code: entry_code,
                desc: desc.clone(),
                candidate_files,
                entrypoint_path: Some(ep),
                paradigm: None,
                search_mode: None,
                ticket_id: None,
                branch_index: None,
                mcts_node_id: None,
                tpe_trial_id: None,
                require_structural_change: false,
                thought: None,
                metadata: BTreeMap::new(),
            });
            if should_eval_seed {
                let res = handle
                    .evaluate_and_commit_with_tier(prop, None, Some(EvalTier::Full))
                    .await?;
                seed_evaluated = true;
                Some(res.candidate_id.to_string())
            } else {
                let metrics = params.seed_metrics.unwrap_or_default();
                let missing_custom_dim = dims
                    .iter()
                    .any(|d| !is_builtin_feature_dim(d) && !metrics.contains_key(d));
                let score = (!metrics.is_empty()).then(|| fitness_score(&metrics, &dims));
                let status = if missing_custom_dim {
                    EvalStatus::Pending
                } else {
                    EvalStatus::Passed
                };
                Some(
                    Self::commit_pre_eval(
                        &handle,
                        PreEvalCommit {
                            proposal: prop,
                            status,
                            score,
                            metrics,
                            artifacts: BTreeMap::new(),
                            trace: desc,
                        },
                    )
                    .await?
                    .candidate_id
                    .to_string(),
                )
            }
        } else {
            None
        };

        let num_islands = handle.island_count().await;
        let name = cfg.run_name.clone().unwrap_or_else(|| run_id.clone());
        let show_ext = explicit_exec_mode || exec_mode.is_external();
        let warnings = collect_init_warnings(&cfg, &run_id);
        let output = RunInitOutput {
            summary_uri: format!("brachis://runs/{run_id}/summary"),
            run_id: run_id.clone(),
            preset,
            sandbox_mode: sandbox_mode_str,
            num_islands,
            feature_dimensions: dims.clone(),
            seed_id,
            seed_evaluated,
            workspace_modified: false,
            loaded_config_file,
            collision_action,
            effective_config: Some(effective_config),
            binary_stale_warning: crate::server::check_binary_staleness(),
            execution_mode: show_ext.then(|| exec_mode.as_str().to_owned()),
            external_run_id: params.external_run_id.clone(),
            competition_id: params.competition_id.clone(),
            protocol_hash: resolved_protocol_hash.clone(),
            engine_build_id: show_ext.then(|| engine_build_id().to_owned()),
            warnings,
            idempotent_replay: false,
        };
        {
            let rid_obj = handle.run_id().clone();
            let bind_row = RunExternalBinding {
                execution_mode: exec_mode,
                external_run_id: params.external_run_id,
                competition_id: params.competition_id,
                protocol_hash: resolved_protocol_hash,
                max_authorized_trials: params.max_authorized_trials,
                max_authorized_tickets: params.max_authorized_tickets,
            };
            let req_id_opt = params.request_id;
            let req_h_cl = init_req_hash;
            let out_json =
                serde_json::to_value(&output).map_err(|e| BackendError::Internal(e.to_string()))?;
            handle
                .persistence()
                .execute_tx(move |store, _| {
                    let conn = store.connection();
                    set_run_external_binding(conn, &rid_obj, &bind_row)?;
                    let ctrl = ensure_run_control(conn, &rid_obj)?;
                    let ev_payload = serde_json::json!({
                        "execution_mode": bind_row.execution_mode.as_str(),
                        "external_run_id": bind_row.external_run_id,
                        "competition_id": bind_row.competition_id,
                        "protocol_hash": bind_row.protocol_hash,
                        "max_authorized_trials": bind_row.max_authorized_trials,
                    });
                    let _ev = append_run_event(
                        conn,
                        ctrl.revision,
                        NewRunEvent {
                            run_id: &rid_obj,
                            event_type: "run_initialized",
                            object_id: Some(rid_obj.as_str()),
                            request_id: req_id_opt.as_deref(),
                            payload: &ev_payload,
                            reason: None,
                            operator: None,
                        },
                    )?;
                    if let Some(req_id) = req_id_opt {
                        insert_request_receipt(
                            conn,
                            &RequestReceiptRow {
                                run_id: rid_obj,
                                request_id: req_id,
                                caller_id: None,
                                request_hash: req_h_cl,
                                response: out_json,
                                committed_revision: ctrl.revision,
                                created_at: Utc::now(),
                            },
                        )?;
                    }
                    Ok(())
                })
                .await
                .map_err(|e| BackendError::InvalidInput(e.to_string()))?;
        }
        self.attach_with_config(
            handle,
            AttachedRunMeta {
                workspace_dir: ws,
                output_dir: self.state_dir.join("runs").join(&run_id),
                feature_dimensions: dims,
                num_islands,
                name,
            },
            cfg,
            false,
        )
        .await;
        Ok(output)
    }

    pub(super) async fn record_insight_impl(
        &self,
        params: RecordInsightParams,
    ) -> Result<RecordInsightOutput, BackendError> {
        Self::reject_ser(&params)?;
        let run = self.get_run(&params.run_id).await?;
        let _guard = Self::verify_mcp_write_guard(
            &run,
            WriteAccessCategory::FactReconciliation,
            params.client_id.as_deref(),
            params.lease_epoch,
            None,
        )
        .await?;
        let has_insight = params
            .summary
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || !params.recommendations.is_empty()
            || !params.avoid_patterns.is_empty()
            || !params.promising_patterns.is_empty()
            || !params.short_term_notes.is_empty()
            || !params.long_term_notes.is_empty();
        let paradigm_name = params
            .paradigm
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if !has_insight && paradigm_name.is_none() {
            return Err(BackendError::InvalidInput(
                "brachis_record_insight requires insight fields (summary/patterns/notes) or paradigm"
                    .to_owned(),
            ));
        }

        if has_insight {
            let iter = run.handle.status().await?.iteration;
            let summary = params
                .summary
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "updated meta-scratchpad".to_owned());
            run.handle
                .record_insight(InsightSnapshot {
                    iteration: iter,
                    summary,
                    recommendations: params.recommendations,
                    avoid_patterns: params.avoid_patterns,
                    promising_patterns: params.promising_patterns,
                    short_term_notes: params.short_term_notes,
                    long_term_notes: params.long_term_notes,
                    updated_at: Utc::now(),
                })
                .await?;
        }

        let (paradigm_attempt_id, paradigm_status) = if let Some(pname) = paradigm_name {
            let status_arg = params.status.unwrap_or(ParadigmStatusArg::Proposed);
            let id = format!("par_{}", Uuid::now_v7().simple());
            let hypothesis = params
                .hypothesis
                .or(params.summary)
                .unwrap_or_else(|| pname.to_owned());
            run.handle
                .record_paradigm_attempt(ParadigmAttempt {
                    id: id.clone(),
                    run_id: params.run_id.clone(),
                    paradigm: pname.to_owned(),
                    search_mode: params.search_mode.map(SearchModeArg::into_core),
                    hypothesis,
                    candidate_id: params.candidate_id,
                    status: status_arg.into_core(),
                    baseline_score: params.baseline_score,
                    achieved_score: params.achieved_score,
                    bottleneck_delta: params.bottleneck_delta,
                    failure_reason: params.failure_reason,
                    evidence_summary: params.evidence_summary,
                    created_at: Utc::now(),
                })
                .await?;
            (Some(id), Some(status_arg))
        } else {
            (None, None)
        };

        let dead_end_count = run.handle.list_dead_ends(20).await.map_or(0, |v| v.len());
        Ok(RecordInsightOutput {
            summary_uri: format!("brachis://runs/{}/summary", params.run_id),
            run_id: params.run_id,
            insight_recorded: has_insight,
            paradigm_attempt_id,
            paradigm_status,
            dead_end_count,
        })
    }

    pub(super) async fn status_impl(
        &self,
        params: StatusParams,
    ) -> Result<StatusOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let p = run.handle.status().await?;
        let run_id = p.run_id.as_str().to_owned();
        let best = match p.best_candidate_id {
            Some(bid) => run
                .handle
                .inspect_program(bid)
                .await?
                .map(|prog| Self::program_meta(&run_id, &prog, &run.feature_dimensions)),
            None => None,
        };
        let num_programs = Self::stored_count(&run.handle, p.total_evaluations).await;
        let arch = run.handle.adaptive_arch_state().await;
        let gap_ratio_eta = run
            .handle
            .task_profile_snapshot()
            .await
            .and_then(|tp| tp.gap_ratio_eta)
            .filter(|v| v.is_finite())
            .map(|v| round_dp(v, 3));
        let (_, total_cost_usd) = run.handle.persisted_budget_usage().await;
        let total_tokens = run.handle.observed_total_tokens().await?;
        let halted = run.handle.is_halted().await;
        let halt_reason = run
            .handle
            .precheck_hard_stops()
            .await
            .err()
            .map(|e| e.to_string());
        let run_rec = run
            .handle
            .persistence()
            .get_run(run.handle.run_id().clone())
            .await
            .ok()
            .flatten();
        let rid_ctrl = run.handle.run_id().clone();
        let lifecycle_state = run
            .handle
            .persistence()
            .query_store(move |s, _| get_run_control(s.connection(), &rid_ctrl))
            .await
            .ok()
            .flatten()
            .map(|ctrl| ctrl.lifecycle_state.as_str().to_owned());
        let status = run_rec.as_ref().map_or_else(
            || if halted { "halted" } else { "running" }.to_owned(),
            |r| r.status.clone(),
        );
        let elapsed_wall_secs = run_rec
            .as_ref()
            .map(|r| (Utc::now() - r.created_at).num_seconds().max(0) as u64);
        let valid_evaluations = if arch.saturation.total_evaluations > 0 || p.total_evaluations == 0
        {
            arch.saturation.valid_evaluations
        } else {
            (p.total_evaluations as f64 * arch.saturation.effective_eval_ratio).round() as u64
        };
        let gate_attribution_summary: BTreeMap<String, GateCountSummaryDto> = run
            .handle
            .gate_attribution_summary()
            .await
            .iter()
            .map(|(k, v)| (k.clone(), GateCountSummaryDto::from(v)))
            .collect();
        let speedup_vs_seed = run
            .handle
            .speedup_vs_seed()
            .await
            .map(|s| SpeedupVsSeedDto {
                speedup: round_dp(s.speedup, 3),
                seed_ms: round_dp(s.seed_ms, 3),
                best_ms: round_dp(s.best_ms, 3),
            });
        let operator_bandit_weights = run.handle.operator_bandit_weights().await;
        let pending_confirm_ids: Vec<String> = run
            .handle
            .pending_confirm_candidates()
            .await
            .into_iter()
            .map(|c| c.candidate_id.to_string())
            .collect();
        let pending_confirm_count = pending_confirm_ids.len();
        let mirage = run.handle.proxy_mirage_state().await;
        let latched_cegis_count = run.handle.latched_cegis_count().await;
        let mut out = StatusOutput {
            session_id: run_id.clone(),
            summary_uri: format!("brachis://runs/{run_id}/summary"),
            run_id,
            name: run.name,
            iteration: p.iteration,
            num_programs,
            current_island: 0,
            island_generations: p.islands.iter().map(|i| i.generation).collect(),
            island_sizes: p.islands.iter().map(|i| i.size).collect(),
            feature_dimensions: run.feature_dimensions,
            accepted_count: p.accepted_count,
            rejected_count: p.rejected_count,
            stagnation_steps: p.stagnation_steps,
            best_score: p.best_score,
            best_candidate_id: p.best_candidate_id.map(|id| id.to_string()),
            best,
            max_iterations: Some(p.max_iterations),
            total_evaluations: Some(p.total_evaluations),
            valid_evaluations: Some(valid_evaluations),
            effective_eval_ratio: Some(round_dp(arch.saturation.effective_eval_ratio, 3)),
            active_regime: Some(arch.active_regime.as_str().to_owned()),
            regime_reason: (!arch.regime_reason.is_empty())
                .then(|| compact_excerpt(&arch.regime_reason, 160)),
            saturation_status: Some(SaturationStatusMcpDto::from(&arch.saturation)),
            gap_ratio_eta,
            total_tokens: Some(total_tokens),
            total_cost_usd: Some(round_dp(total_cost_usd, 4)),
            elapsed_wall_secs,
            halted,
            halt_reason,
            status,
            lifecycle_state,
            gate_attribution_summary,
            speedup_vs_seed,
            operator_bandit_weights,
            pending_confirm_count,
            pending_confirm_ids,
            proxy_mirage_detected: mirage.mirage_detected,
            proxy_mirage_events: mirage.mirage_events,
            latched_cegis_count,
            binary_stale_warning: crate::server::check_binary_staleness(),
        };
        enforce_status_token_budget(&mut out);
        Ok(out)
    }

    pub(super) async fn search_archive_impl(
        &self,
        params: SearchArchiveParams,
    ) -> Result<SearchArchiveOutput, BackendError> {
        let run = self.get_run(&params.run_id).await?;
        let limit = params.limit.clamp(1, 20);
        let status = params
            .status
            .as_deref()
            .map(|raw| match raw.to_ascii_lowercase().as_str() {
                "pending" => Ok(EvalStatus::Pending),
                "passed" => Ok(EvalStatus::Passed),
                "failed" => Ok(EvalStatus::Failed),
                "timed_out" | "timedout" => Ok(EvalStatus::TimedOut),
                "rejected" => Ok(EvalStatus::Rejected),
                "skipped" => Ok(EvalStatus::Skipped),
                "error" => Ok(EvalStatus::Error),
                other => Err(BackendError::InvalidInput(format!(
                    "unknown status filter {other:?}"
                ))),
            })
            .transpose()?;
        let acceptance = match params.accepted_only {
            Some(true) => CandidateAcceptanceFilter::AcceptedOnly,
            Some(false) => CandidateAcceptanceFilter::All,
            None => match status {
                Some(EvalStatus::Passed) => CandidateAcceptanceFilter::AcceptedOnly,
                _ => CandidateAcceptanceFilter::All,
            },
        };
        let rows = run
            .handle
            .search_archive(CandidateQuery {
                island_id: params.island_id.map(IslandId::new),
                status,
                acceptance,
                min_score: params.min_score,
                variation_op: None,
                text_contains: params.text_contains,
                limit: limit + 1,
                offset: params.offset,
                ..Default::default()
            })
            .await?;
        let has_more = rows.len() > limit;
        let items: Vec<ProgramMeta> = rows
            .into_iter()
            .take(limit)
            .map(|p| Self::program_meta(&params.run_id, &p, &run.feature_dimensions))
            .collect();
        Ok(SearchArchiveOutput {
            total: params.offset + items.len() + usize::from(has_more),
            next_offset: has_more.then_some(params.offset + items.len()),
            run_id: params.run_id,
            offset: params.offset,
            limit,
            items,
        })
    }

    pub(super) async fn handoff_brief_impl(
        &self,
        params: HandoffBriefParams,
    ) -> Result<HandoffBriefOutput, BackendError> {
        let raw = self
            .get_run(&params.run_id)
            .await?
            .handle
            .handoff_brief()
            .await?;
        let (brief, _) = truncate_utf8_bytes(&raw, MAX_HANDOFF_BRIEF_BYTES);
        Ok(HandoffBriefOutput {
            byte_len: brief.len(),
            summary_uri: format!("brachis://runs/{}/summary", params.run_id),
            run_id: params.run_id,
            brief,
        })
    }

    pub(super) async fn read_resource_impl(
        &self,
        uri: &str,
    ) -> Result<(String, String), BackendError> {
        let target = parse_resource_uri(uri).map_err(BackendError::InvalidInput)?;
        if matches!(target, ResourceTarget::DocsEvaluatorContract) {
            return Ok((
                "text/markdown".to_owned(),
                EVALUATOR_CONTRACT_MARKDOWN.to_owned(),
            ));
        }
        let run_id = target
            .run_id()
            .ok_or_else(|| BackendError::InvalidInput(format!("missing run_id in {uri:?}")))?;
        let handle = self.get_run(run_id).await?.handle;
        let load = |pid: &str| {
            let (h, pid) = (handle.clone(), pid.to_owned());
            async move {
                h.inspect_program(Self::parse_cid(&pid)?)
                    .await?
                    .ok_or_else(|| BackendError::NotFound(format!("program {pid:?} not found")))
            }
        };
        let to_json = |v: &Value| {
            serde_json::to_string_pretty(v).map_err(|e| BackendError::Internal(e.to_string()))
        };
        match target {
            ResourceTarget::DocsEvaluatorContract => unreachable!("handled above"),
            ResourceTarget::Summary { lines, .. } => {
                let rendered = serde_json::to_string_pretty(&handle.status().await?)
                    .map_err(|e| BackendError::Internal(e.to_string()))?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::Insights { lines, .. } => {
                let insights = handle.list_insights(50).await?;
                let dead_ends = handle.list_dead_ends(50).await?;
                let payload = serde_json::json!({
                    "insights": insights,
                    "dead_ends": dead_ends,
                });
                let rendered = to_json(&payload)?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::ProgramSource {
                program_id,
                path,
                lines,
                ..
            } => {
                let prog = load(&program_id).await?;
                let text = if let Some(raw_rel) = path {
                    let rel =
                        sanitize_relative_path(&raw_rel).map_err(BackendError::InvalidInput)?;
                    if let Some(content) = prog.candidate_files.get(&rel) {
                        content.clone()
                    } else if prog.entrypoint_path.as_deref() == Some(rel.as_str()) {
                        prog.code
                    } else {
                        return Err(BackendError::NotFound(format!(
                            "file {rel:?} not found in candidate {program_id}"
                        )));
                    }
                } else if prog.candidate_files.len() > 1 {
                    let mut combined = String::new();
                    for (idx, (rel, content)) in prog.candidate_files.iter().enumerate() {
                        if idx > 0 {
                            combined.push('\n');
                        }
                        combined.push_str(&format!("=== FILE: {rel} ===\n"));
                        combined.push_str(content);
                        if !content.ends_with('\n') {
                            combined.push('\n');
                        }
                    }
                    combined
                } else {
                    prog.code
                };
                Ok(("text/plain".to_owned(), slice_lines(&text, lines)))
            }
            ResourceTarget::ProgramDiff {
                program_id, lines, ..
            } => {
                let cand = load(&program_id).await?;
                let rendered = if !cand.candidate_files.is_empty() {
                    let parent = match cand.parent_id {
                        Some(pid) => handle.inspect_program(pid).await?,
                        None => None,
                    };
                    let (udiff, _, _) =
                        compute_multifile_diff(parent.as_ref(), &cand.candidate_files, &cand.code);
                    udiff
                } else {
                    handle.get_diff(cand.id, None).await?.unified_diff
                };
                Ok(("text/x-diff".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::ProgramProfile {
                program_id, lines, ..
            } => {
                let rendered = to_json(&serde_json::json!({
                    "hotspots": Self::extract_hotspots(&load(&program_id).await?)
                }))?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
            ResourceTarget::ProgramLog {
                program_id, lines, ..
            } => {
                let prog = load(&program_id).await?;
                let text = prog.eval_report.map_or_else(String::new, |r| {
                    let scalars = serde_json::to_string_pretty(&r.measurements.scalar_scores)
                        .unwrap_or_else(|_| "{}".to_owned());
                    let phases = serde_json::to_string_pretty(&r.measurements.phase_breakdown_ms)
                        .unwrap_or_else(|_| "{}".to_owned());
                    let artifacts = serde_json::to_string_pretty(&r.evidence.artifacts)
                        .unwrap_or_else(|_| "{}".to_owned());
                    let raw = r
                        .evidence
                        .raw_json
                        .as_ref()
                        .map(|v| {
                            serde_json::to_string_pretty(v).unwrap_or_else(|_| "null".to_owned())
                        })
                        .unwrap_or_else(|| "null".to_owned());
                    format!(
                        "=== STDOUT ===\n{}\n=== STDERR ===\n{}\n=== ERROR ===\n{}\n=== SCALAR_SCORES ===\n{scalars}\n=== PHASE_BREAKDOWN_MS ===\n{phases}\n=== ARTIFACTS ===\n{artifacts}\n=== RAW_JSON ===\n{raw}\n",
                        r.evidence.stdout,
                        r.evidence.stderr,
                        r.error_message.unwrap_or_default(),
                    )
                });
                Ok(("text/plain".to_owned(), slice_lines(&text, lines)))
            }
            ResourceTarget::ProgramArtifacts {
                program_id, lines, ..
            } => {
                let prog = load(&program_id).await?;
                let payload = match prog.eval_report {
                    Some(r) => serde_json::json!({
                        "artifacts": r.evidence.artifacts,
                        "phase_breakdown_ms": r.measurements.phase_breakdown_ms,
                        "per_task_scores": r.measurements.per_task_scores,
                        "raw_json": r.evidence.raw_json,
                    }),
                    None => serde_json::json!({
                        "artifacts": {},
                        "phase_breakdown_ms": {},
                        "per_task_scores": {},
                        "raw_json": null,
                    }),
                };
                let rendered = to_json(&payload)?;
                Ok(("application/json".to_owned(), slice_lines(&rendered, lines)))
            }
        }
    }
}

/// Keeps top-`k` highest-weight operators per role inside a bandit weight map, rounding to 2 dp.
fn trim_bandit_ops(
    weights: &mut BTreeMap<String, BTreeMap<String, f64>>,
    top_k: usize,
    primary_role_only: bool,
) {
    if primary_role_only && weights.len() > 1 {
        let keep_key = if weights.contains_key("champion_refinement") {
            "champion_refinement".to_owned()
        } else if let Some(first) = weights.keys().next() {
            first.clone()
        } else {
            return;
        };
        weights.retain(|k, _| k == &keep_key);
    }
    for ops in weights.values_mut() {
        let mut ranked: Vec<(String, f64)> = ops
            .iter()
            .filter(|(_, v)| v.is_finite())
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        *ops = ranked
            .into_iter()
            .take(top_k)
            .map(|(k, v)| (k, (v * 100.0).round() / 100.0))
            .collect();
    }
}

/// Collapses multi-role bandit weights into a single `"global"` entry keeping the top-`k`
/// aggregated operators rounded to 2 decimal places so weights are never wiped under tight budgets.
fn collapse_bandit_weights_global(
    weights: &mut BTreeMap<String, BTreeMap<String, f64>>,
    top_k: usize,
) {
    if weights.is_empty() {
        return;
    }
    let role_count = weights.len() as f64;
    let mut agg: BTreeMap<String, f64> = BTreeMap::new();
    for ops in weights.values() {
        for (op, &w) in ops {
            if w.is_finite() {
                *agg.entry(op.clone()).or_insert(0.0) += w / role_count;
            }
        }
    }
    let mut ranked: Vec<(String, f64)> = agg.into_iter().collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let compact: BTreeMap<String, f64> = ranked
        .into_iter()
        .take(top_k)
        .map(|(k, v)| (k, (v * 100.0).round() / 100.0))
        .collect();
    weights.clear();
    if !compact.is_empty() {
        weights.insert("global".to_owned(), compact);
    }
}

/// Trims `gate_attribution_summary` to at most `cap` gates ordered by highest total count.
fn trim_gate_attribution_summary(summary: &mut BTreeMap<String, GateCountSummaryDto>, cap: usize) {
    if summary.len() <= cap {
        return;
    }
    let mut ranked: Vec<(String, GateCountSummaryDto)> = summary
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    ranked.sort_by(|a, b| {
        let ta = a.1.hard_rejects + a.1.defers + a.1.warnings;
        let tb = b.1.hard_rejects + b.1.defers + b.1.warnings;
        tb.cmp(&ta).then_with(|| a.0.cmp(&b.0))
    });
    *summary = ranked.into_iter().take(cap).collect();
}

/// Enforces the `<400`-token MCP budget on `StatusOutput` by compacting `regime_reason`,
/// `best.metrics`, `gate_attribution_summary`, and `pending_confirm_ids` while NEVER wiping
/// non-empty `operator_bandit_weights` (retaining at least `"global"` top-3 ops rounded to 2 dp).
fn enforce_status_token_budget(output: &mut StatusOutput) {
    const TARGET_MAX_TOKENS: usize = 395;
    let within_budget = |out: &StatusOutput| {
        serde_json::to_string(out).is_ok_and(|json| estimate_tokens(&json) <= TARGET_MAX_TOKENS)
    };
    if within_budget(output) {
        return;
    }
    if let Some(ref mut reason) = output.regime_reason
        && reason.chars().count() > 96
    {
        *reason = compact_excerpt(reason, 96);
    }
    if within_budget(output) {
        return;
    }
    if let Some(ref mut best) = output.best
        && !best.metrics.is_empty()
    {
        let dims = &output.feature_dimensions;
        best.metrics.retain(|k, _| dims.iter().any(|d| d == k));
    }
    if within_budget(output) {
        return;
    }
    if output.pending_confirm_ids.len() > 3 {
        output.pending_confirm_ids.truncate(3);
    }
    trim_gate_attribution_summary(&mut output.gate_attribution_summary, 3);
    if within_budget(output) {
        return;
    }
    trim_bandit_ops(&mut output.operator_bandit_weights, 3, false);
    if within_budget(output) {
        return;
    }
    collapse_bandit_weights_global(&mut output.operator_bandit_weights, 3);
    if within_budget(output) {
        return;
    }
    if let Some(ref mut best) = output.best {
        best.metrics.clear();
    }
    trim_gate_attribution_summary(&mut output.gate_attribution_summary, 2);
    if output.pending_confirm_ids.len() > 1 {
        output.pending_confirm_ids.truncate(1);
    }
    if let Some(ref mut reason) = output.regime_reason
        && reason.chars().count() > 80
    {
        *reason = compact_excerpt(reason, 80);
    }
    if within_budget(output) {
        return;
    }
    output.pending_confirm_ids.clear();
    if within_budget(output) {
        return;
    }
    if output
        .saturation_status
        .as_ref()
        .is_some_and(|s| s.advice == "continue")
    {
        output.saturation_status = None;
    }
    if within_budget(output) {
        return;
    }
    trim_gate_attribution_summary(&mut output.gate_attribution_summary, 1);
    if within_budget(output) {
        return;
    }
    output.saturation_status = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_token_budget_preserves_non_empty_operator_bandit_weights_under_400_tokens() {
        let mut weights = BTreeMap::new();
        for role in [
            "champion_refinement",
            "orthogonal_exploration",
            "synergistic_fusion",
        ] {
            let mut ops = BTreeMap::new();
            ops.insert("diff".to_owned(), 0.3456);
            ops.insert("rewrite".to_owned(), 0.2512);
            ops.insert("crossover".to_owned(), 0.1844);
            ops.insert("hyperparam_tune".to_owned(), 0.1188);
            ops.insert("architectural_pivot".to_owned(), 0.06);
            ops.insert("merge_specialists".to_owned(), 0.04);
            weights.insert(role.to_owned(), ops);
        }
        let mut gates = BTreeMap::new();
        for (idx, g) in [
            "novelty",
            "bytecode",
            "racing_deadline",
            "guard_metrics",
            "ast_bloat",
            "online_fdr",
        ]
        .iter()
        .enumerate()
        {
            gates.insert(
                (*g).to_owned(),
                GateCountSummaryDto {
                    hard_rejects: (idx as u64) + 1,
                    defers: 2,
                    warnings: 1,
                },
            );
        }
        let mut best_metrics = BTreeMap::new();
        best_metrics.insert("combined_score".to_owned(), 42.5);
        best_metrics.insert("code_bytes".to_owned(), 2048.0);
        best_metrics.insert("code_kb".to_owned(), 2.0);
        best_metrics.insert("main_kb".to_owned(), 2.0);
        best_metrics.insert("ast_tokens".to_owned(), 320.0);
        best_metrics.insert("complexity".to_owned(), 10.0);
        let mut out = StatusOutput {
            session_id: "budget-status-run".to_owned(),
            run_id: "budget-status-run".to_owned(),
            name: "budget-status-run".to_owned(),
            iteration: 25,
            num_programs: 26,
            current_island: 0,
            island_generations: vec![12, 8, 6],
            island_sizes: vec![10, 8, 8],
            feature_dimensions: vec!["code_kb".to_owned(), "complexity".to_owned()],
            accepted_count: 14,
            rejected_count: 12,
            stagnation_steps: 2,
            best_score: Some(42.5),
            best_candidate_id: Some("01900000-0000-7000-8000-000000000001".to_owned()),
            best: Some(ProgramMeta {
                id: "01900000-0000-7000-8000-000000000001".to_owned(),
                parent_id: Some("01900000-0000-7000-8000-000000000000".to_owned()),
                island_id: 0,
                generation: 12,
                score: Some(42.5),
                status: "passed".to_owned(),
                acceptance_state: Some("champion".to_owned()),
                is_migrant: false,
                variation_op: Some("diff".to_owned()),
                metrics: best_metrics,
                source_uri:
                    "brachis://runs/budget-status-run/programs/01900000-0000-7000-8000-000000000001/source"
                        .to_owned(),
            }),
            max_iterations: Some(100),
            total_evaluations: Some(26),
            valid_evaluations: Some(20),
            effective_eval_ratio: Some(0.769),
            active_regime: Some("cold_start_micro_constant".to_owned()),
            regime_reason: Some(
                "switched parametric_continuous -> cold_start_micro_constant after compile_tax exceeded 22.0% across sustained evaluations"
                    .to_owned(),
            ),
            saturation_status: Some(SaturationStatusMcpDto {
                valid_evals_since_champion: 2,
                pregate_rejected_streak: 0,
                valid_evaluations: 20,
                effective_eval_ratio: 0.769,
                recent_best_rel_gain: 0.12,
                advice: "continue".to_owned(),
                reason: "steady progress".to_owned(),
            }),
            gap_ratio_eta: Some(1.42),
            total_tokens: Some(42000),
            total_cost_usd: Some(0.1845),
            elapsed_wall_secs: Some(320),
            halted: false,
            halt_reason: None,
            status: "running".to_owned(),
            lifecycle_state: Some("running".to_owned()),
            gate_attribution_summary: gates,
            speedup_vs_seed: Some(SpeedupVsSeedDto {
                speedup: 2.45,
                seed_ms: 120.0,
                best_ms: 49.0,
            }),
            operator_bandit_weights: weights,
            pending_confirm_count: 4,
            pending_confirm_ids: vec![
                "01900000-0000-7000-8000-000000000011".to_owned(),
                "01900000-0000-7000-8000-000000000012".to_owned(),
                "01900000-0000-7000-8000-000000000013".to_owned(),
                "01900000-0000-7000-8000-000000000014".to_owned(),
            ],
            proxy_mirage_detected: true,
            proxy_mirage_events: 3,
            latched_cegis_count: 2,
            summary_uri: "brachis://runs/budget-status-run/summary".to_owned(),
            binary_stale_warning: None,
        };
        enforce_status_token_budget(&mut out);
        let serialized = serde_json::to_string(&out).expect("serialize status");
        let tokens = estimate_tokens(&serialized);
        assert!(
            tokens < 400,
            "expected compacted StatusOutput < 400 tokens, got {tokens} ({serialized})"
        );
        assert!(
            !out.operator_bandit_weights.is_empty(),
            "operator_bandit_weights must never be wiped when non-empty"
        );
        let global = out
            .operator_bandit_weights
            .get("global")
            .expect("tight budget should collapse weights to global top-3");
        assert_eq!(global.len(), 3);
        assert_eq!(global.get("diff"), Some(&0.35));
        assert_eq!(global.get("rewrite"), Some(&0.25));
        assert_eq!(global.get("crossover"), Some(&0.18));
        assert!(
            out.regime_reason
                .as_deref()
                .unwrap_or("")
                .contains("cold_start_micro_constant")
        );
    }
}
