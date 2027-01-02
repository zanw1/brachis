//! Backend implementations for the 5 breakthrough synthesis and verified export MCP tools:
//! `brachis_synthesize(action="portfolio_dispatch")`, `brachis_synthesize(action="cegis_verify")`, `brachis_synthesize(action="extract_primitives")`,
//! `brachis_synthesize(action="eqsat_fuse")`, and `brachis_workspace(action="export_champion")`.

mod cegis;
mod eqsat;
mod portfolio;

use std::fs;
use std::path::{Path, PathBuf};

use brachis_core::governor::ExportChampionRequest;
use brachis_core::reformulate::{CandidateSource, SourceLang};
use brachis_core::storage::WriteAccessCategory;
use brachis_core::storage::sqlite::CandidateQuery;

use super::{EngineBackend, round_dp};
use crate::error::ApiError;
use crate::types::*;

struct TempStageGuard(PathBuf);

impl Drop for TempStageGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::debug!(
                path = %self.0.display(),
                error = %err,
                "failed removing CEGIS temp dir"
            );
        }
    }
}

/// Resolves an executable name or path to its canonical path on disk for equality checks.
fn resolve_exec_canonical(bin: &str) -> Option<PathBuf> {
    let p = Path::new(bin);
    if p.components().count() > 1 || p.is_absolute() {
        return fs::canonicalize(p).ok();
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return fs::canonicalize(&candidate).ok();
        }
    }
    None
}

/// Verifies `target` stays inside at least one canonicalized root in `roots` by checking its
/// deepest existing ancestor (blocks `..`, out-of-root absolute paths, and symlink escapes).
pub(super) fn resolve_contained_dir_in_roots(
    roots: &[PathBuf],
    raw: &Path,
    label: &str,
) -> Result<PathBuf, ApiError> {
    let raw_str = raw.to_string_lossy();
    if raw_str.contains('\0') {
        return Err(ApiError::InvalidInput(format!(
            "NUL byte rejected in {label}"
        )));
    }
    if raw
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(ApiError::InvalidInput(format!(
            "path traversal '..' rejected in {label}"
        )));
    }
    let canon_roots: Vec<PathBuf> = roots
        .iter()
        .filter_map(|r| fs::canonicalize(r).ok())
        .collect();
    if canon_roots.is_empty() {
        return Err(ApiError::InvalidInput(format!(
            "no valid containment roots available for {label}"
        )));
    }
    let abs = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        roots[0].join(raw)
    };
    let mut existing = abs.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Err(ApiError::InvalidInput(format!(
                "{label} {} has no existing ancestor",
                abs.display()
            )));
        };
        tail.push(name.to_os_string());
        existing = existing.parent().ok_or_else(|| {
            ApiError::InvalidInput(format!(
                "{label} {} has no existing parent directory",
                abs.display()
            ))
        })?;
    }
    // Also detect dangling symlinks directly at `abs` (`.exists()` is false for broken symlinks).
    if existing != abs
        && let Ok(meta) = fs::symlink_metadata(&abs)
        && meta.file_type().is_symlink()
    {
        return Err(ApiError::InvalidInput(format!(
            "{label} {} is a dangling symlink",
            abs.display()
        )));
    }
    let anc_canon = fs::canonicalize(existing).map_err(|e| {
        ApiError::InvalidInput(format!(
            "failed canonicalizing {label} {}: {e}",
            existing.display()
        ))
    })?;
    if !canon_roots.iter().any(|r| anc_canon.starts_with(r)) {
        return Err(ApiError::InvalidInput(format!(
            "{label} {} escapes allowed workspace/state roots",
            raw.display()
        )));
    }
    let mut resolved = anc_canon;
    for comp in tail.into_iter().rev() {
        resolved.push(comp);
    }
    Ok(resolved)
}

impl EngineBackend {
    pub(super) async fn extract_primitives_impl(
        &self,
        params: ExtractPrimitivesParams,
    ) -> Result<ExtractPrimitivesOutput, ApiError> {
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
        let extra: Vec<CandidateSource> = params
            .extra_candidates
            .into_iter()
            .map(|c| CandidateSource {
                candidate_id: c.candidate_id,
                score: c.score,
                code: c.code,
                language: c.language.into_core(),
            })
            .collect();
        let bundle = run
            .handle
            .extract_primitives_and_morphisms(extra, params.problem_keywords, params.max_body_size)
            .await?;
        let max_prims = params.max_primitives.clamp(1, 64);
        let max_bps = params.max_blueprints.clamp(1, 8);
        let evaluator_digest = bundle.evaluator_digest.map(|d| EvaluatorDigestSummary {
            detected_kind: d.detected_kind.as_str().to_owned(),
            cascade_stages: d.cascade_stages,
            banned_patterns: d.banned_patterns,
            summary: d.summary,
        });
        let ranked_blueprints = bundle
            .ranked_blueprints
            .into_iter()
            .take(max_bps)
            .map(|rb| MorphismRecommendationSummary {
                kind: rb.blueprint.kind.as_str().to_owned(),
                direction_id: rb.blueprint.direction_id,
                title: rb.blueprint.title,
                score: round_dp(rb.score, 2),
                matched_triggers: rb.matched_triggers,
            })
            .collect();
        let extracted_primitives: Vec<ExtractedPrimitiveDto> = bundle
            .extracted_primitives
            .into_iter()
            .take(max_prims)
            .map(|p| ExtractedPrimitiveDto {
                id: p.id,
                name: p.name,
                language: match p.language {
                    SourceLang::Python => "python".to_owned(),
                    SourceLang::Rust => "rust".to_owned(),
                },
                arity: p.arity,
                body_sexpr: p.body_sexpr,
                occurrence_count: p.occurrence_count,
                mdl_utility: p.mdl_utility,
                verified: p.verified,
            })
            .collect();
        let persisted = bundle.total_primitives > 0;
        let diagnostics = Some(PrimitiveExtractionStatsDto {
            helpers_seen: bundle.diagnostics.helpers_seen,
            helpers_kept: bundle.diagnostics.helpers_kept,
            rejected_impure: bundle.diagnostics.rejected_impure,
            rejected_too_long: bundle.diagnostics.rejected_too_long,
            rejected_parse: bundle.diagnostics.rejected_parse,
            rejected_size_bounds: bundle.diagnostics.rejected_size_bounds,
            verified_count: bundle.diagnostics.verified_count,
            verification_rejected: bundle.diagnostics.verification_rejected,
        });
        let global_kb_cards = bundle
            .global_kb_cards
            .into_iter()
            .map(|c| MicroKernelCardDto {
                card_id: c.card_id,
                title: c.title,
                language: c.language,
                max_local_slots: c.max_local_slots,
                speedup_hint: c.speedup_hint,
                avoids_overhead: c.avoids_overhead,
                inline_invariant_spec: c.inline_invariant_spec,
            })
            .collect();
        let mut bank_snapshot = run.handle.primitive_bank().await;
        let (mut adopted_candidates, checked_cnt) = bank_snapshot.adoption_counts();
        let mut adoption_rate = bank_snapshot.adoption_rate();
        if checked_cnt == 0 && !bank_snapshot.primitives().is_empty() {
            let archive_progs = run
                .handle
                .search_archive(CandidateQuery {
                    limit: 32,
                    ..Default::default()
                })
                .await
                .unwrap_or_default();
            for prog in &archive_progs {
                let _matched = bank_snapshot.record_candidate_adoption(&prog.code);
            }
            adopted_candidates = bank_snapshot.adoption_counts().0;
            adoption_rate = bank_snapshot.adoption_rate();
        }
        Ok(ExtractPrimitivesOutput {
            run_id: params.run_id,
            evaluator_digest,
            ranked_blueprints,
            extracted_primitives,
            total_primitives: bundle.total_primitives,
            candidates_scanned: bundle.candidates_scanned,
            sibling_tabu: bundle.sibling_tabu,
            diagnostics,
            global_kb_cards,
            adoption_rate: round_dp(adoption_rate, 4),
            adopted_candidates,
            persisted,
        })
    }

    pub(super) async fn export_champion_impl(
        &self,
        params: ExportChampionParams,
    ) -> Result<ExportChampionOutput, ApiError> {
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
        let export_kind = params.export_kind.unwrap_or_default().into_core();
        let candidate_id = params
            .candidate_id
            .as_deref()
            .map(Self::parse_cid)
            .transpose()?;
        let allowed_roots = vec![
            run.workspace_dir.clone(),
            self.state_dir.clone(),
            run.base_config.state_dir.clone(),
        ];
        let target_dir = params
            .target_dir
            .as_deref()
            .map(|raw| resolve_contained_dir_in_roots(&allowed_roots, Path::new(raw), "target_dir"))
            .transpose()?;
        let external_artifact_dir = params
            .external_artifact_dir
            .as_deref()
            .map(|raw| {
                resolve_contained_dir_in_roots(
                    &allowed_roots,
                    Path::new(raw),
                    "external_artifact_dir",
                )
            })
            .transpose()?;
        let out = run
            .handle
            .export_champion(ExportChampionRequest {
                target_dir,
                clean_unlisted_modules: params.clean_unlisted_modules,
                clean_extensions: params.clean_extensions,
                preserve_files: params.preserve_files,
                export_kind,
                export_mode: params
                    .export_mode
                    .unwrap_or_else(|| "verified_files".to_owned()),
                candidate_id,
                external_artifact_dir,
                required_runtime_files: params.required_runtime_files,
                require_isolated_target_dir: params.require_isolated_target_dir,
            })
            .await?;
        Ok(ExportChampionOutput {
            run_id: params.run_id,
            candidate_id: out.candidate_id.to_string(),
            target_dir: out.target_dir.to_string_lossy().into_owned(),
            files: out
                .files
                .into_iter()
                .map(|f| ExportChampionFileDto {
                    relative_path: f.relative_path,
                    bytes: f.bytes,
                    sha256: f.sha256,
                })
                .collect(),
            removed_files: out.removed_files,
            manifest_sha256: out.manifest_sha256,
            export_kind: Some(
                match out.export_kind {
                    brachis_core::governor::ExportKind::VerifiedDeployment => "verified_deployment",
                    brachis_core::governor::ExportKind::ResearchSnapshot => "research_snapshot",
                }
                .to_owned(),
            ),
            deployment_verified: Some(out.deployment_verified),
            export_receipt_id: out.export_receipt_id,
            receipt_status: out.receipt_status,
            cleanroom_spec_markdown: out.cleanroom_spec_markdown,
            cleanroom_spec_sha256: out.cleanroom_spec_sha256,
            cleanroom_zero_source_leak: out.cleanroom_zero_source_leak,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::process::Command;

    use brachis_core::model::{
        CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IntegrityChecks, IslandId,
        MeasurementTensor, Proposal, VariationOpKind,
    };
    use chrono::Utc;
    use uuid::Uuid;

    use super::*;
    use crate::backend::ServiceBackend;

    fn mk_temp(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("brachis-mcp-{tag}-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&dir).expect("mkdir temp");
        dir
    }

    #[tokio::test]
    async fn tpe_suggest_patches_per_file_and_applies_to_branch_worktree() {
        let dir = mk_temp("tpe-patch");
        let ws = dir.join("ws");
        let state = dir.join("state");
        fs::create_dir_all(&ws).unwrap();
        let file_a = ws.join("alpha.py");
        let file_b = ws.join("beta.py");
        let eval_py = ws.join("eval.py");
        fs::write(
            &file_a,
            "STEP = 2  # EVOLVE-PARAM(step, low=1, high=16, type=int)\ndef f(x): return x * STEP\n",
        )
        .unwrap();
        fs::write(
            &file_b,
            "BIAS = 4  # EVOLVE-PARAM(bias, low=1, high=16, type=int)\ndef g(x): return x + BIAS\n",
        )
        .unwrap();
        fs::write(
            &eval_py,
            "import json, sys\nprint(json.dumps({'combined_score': 1.0}))\n",
        )
        .unwrap();

        let backend = EngineBackend::new(state);
        let init = backend
            .run_init(RunInitParams {
                run_name: Some("tpe-patch-run".to_owned()),
                workspace_dir: ws.to_string_lossy().into_owned(),
                initial_program_path: Some("alpha.py".to_owned()),
                candidate_paths: vec!["alpha.py".to_owned(), "beta.py".to_owned()],
                evaluator_path: Some("eval.py".to_owned()),
                sandbox_mode: Some(SandboxModeArg::TrustedHost),
                ..RunInitParams::default()
            })
            .await
            .expect("run_init");
        let run_id = init.run_id;

        // 1. Single-file source_path defaults `return_patched_source` to true and returns `patched_source`.
        let single = backend
            .tpe_suggest(TpeSuggestParams {
                run_id: run_id.clone(),
                source_path: Some("alpha.py".to_owned()),
                ..TpeSuggestParams::default()
            })
            .await
            .expect("single-file tpe_suggest");
        assert!(single.patched_source.is_some());
        assert_eq!(single.patched_files.len(), 1);
        let suggested_step = single.params["step"].as_i64().expect("step int");
        assert!(
            single
                .patched_source
                .as_deref()
                .unwrap()
                .contains(&format!("STEP = {suggested_step}")),
            "patched_source should rebind STEP: {:?}",
            single.patched_source
        );

        // 2. Multi-file branch_index with `apply_to_branch = true` patches each file independently
        //    (never concatenates!) and writes directly into the branch worktree.
        let co = backend
            .checkout_branch(CheckoutBranchParams {
                run_id: run_id.clone(),
                branch_index: 0,
                reset_to_base: true,
                ..CheckoutBranchParams::default()
            })
            .await
            .expect("checkout b0");
        let wt = PathBuf::from(&co.worktree_path);
        fs::write(wt.join("alpha.py"), fs::read_to_string(&file_a).unwrap()).unwrap();
        fs::write(wt.join("beta.py"), fs::read_to_string(&file_b).unwrap()).unwrap();

        let multi = backend
            .tpe_suggest(TpeSuggestParams {
                run_id: run_id.clone(),
                branch_index: Some(0),
                return_patched_source: Some(true),
                apply_to_branch: true,
                ..TpeSuggestParams::default()
            })
            .await
            .expect("multi-file apply_to_branch");
        assert!(!multi.applied_branch_paths.is_empty());
        let alpha_disk = fs::read_to_string(wt.join("alpha.py")).unwrap();
        let beta_disk = fs::read_to_string(wt.join("beta.py")).unwrap();
        assert!(
            !alpha_disk.contains("BIAS ="),
            "alpha.py must never be concatenated with beta.py"
        );
        assert!(
            !beta_disk.contains("STEP ="),
            "beta.py must never be concatenated with alpha.py"
        );
        let s_step = multi.params["step"].as_i64().unwrap();
        let s_bias = multi.params["bias"].as_i64().unwrap();
        assert!(alpha_disk.contains(&format!("STEP = {s_step}")));
        assert!(beta_disk.contains(&format!("BIAS = {s_bias}")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cegis_source_path_alias_multifile_makefun_and_next_task_full_surfacing() {
        // 1. `source_path` deserializes seamlessly into `AdversarialCegisParams::target_path`.
        let parsed: AdversarialCegisParams = serde_json::from_value(serde_json::json!({
            "run_id": "demo",
            "source_path": "entry/main.py",
            "inputs": ["1 2"]
        }))
        .expect("deserialize source_path alias");
        assert_eq!(parsed.target_path.as_deref(), Some("entry/main.py"));

        // 2. Multi-file MAKEFUN_INPUT_DIR detection + in-process runpy + unified state_dir latch
        //    + `next_task(detail="full")` surfacing `top_cegis_counterexample` & `proxy_mirage_detected`.
        let dir = mk_temp("cegis-next-task");
        let ws = dir.join("ws");
        let state = dir.join("custom_state");
        fs::create_dir_all(&ws).unwrap();
        fs::write(
            ws.join("io_helper.py"),
            "import os\ndef read_case():\n    d = os.environ['MAKEFUN_INPUT_DIR']\n    f = sorted(os.listdir(d))[0]\n    return open(os.path.join(d, f)).read().strip()\ndef write_out(txt):\n    d = os.environ['MAKEFUN_OUTPUT_DIR']\n    with open(os.path.join(d, 'case_0.out'), 'w') as fh:\n        fh.write(txt + '\\n')\n",
        )
        .unwrap();
        fs::write(
            ws.join("seed_main.py"),
            "from io_helper import read_case, write_out\nvals = [int(x) for x in read_case().split()]\nwrite_out(str(sum(vals)))\n",
        )
        .unwrap();
        fs::write(
            ws.join("buggy_main.py"),
            "from io_helper import read_case, write_out\nvals = [int(x) for x in read_case().split()]\ns = sum(vals)\nif any(v > 50 for v in vals):\n    s += 1\nwrite_out(str(s))\n",
        )
        .unwrap();
        fs::write(
            ws.join("eval.py"),
            "import json\nprint(json.dumps({'combined_score': 1.0}))\n",
        )
        .unwrap();

        let backend = EngineBackend::new(state.clone());
        let init = backend
            .run_init(RunInitParams {
                run_name: Some("cegis-mf".to_owned()),
                workspace_dir: ws.to_string_lossy().into_owned(),
                initial_program_path: Some("seed_main.py".to_owned()),
                candidate_paths: vec!["seed_main.py".to_owned(), "io_helper.py".to_owned()],
                evaluator_path: Some("eval.py".to_owned()),
                sandbox_mode: Some(SandboxModeArg::TrustedHost),
                ..RunInitParams::default()
            })
            .await
            .expect("run_init");
        let run_id = init.run_id;

        let cegis_out = backend
            .adversarial_cegis(AdversarialCegisParams {
                run_id: run_id.clone(),
                target_path: Some("buggy_main.py".to_owned()),
                seed_path: Some("seed_main.py".to_owned()),
                inputs: vec!["10 20\n".to_owned(), "10 99\n".to_owned()],
                ..AdversarialCegisParams::default()
            })
            .await
            .expect("adversarial_cegis");
        assert_eq!(cegis_out.counterexample_count, 1);
        assert_eq!(cegis_out.verdict_kind, "wrong_output");
        let latched = cegis_out
            .latched_cases_path
            .as_deref()
            .expect("latched_cases_path");
        assert!(
            latched.starts_with(state.to_string_lossy().as_ref()),
            "must latch under run.base_config.state_dir ({}), got {latched}",
            state.display()
        );

        // Seed proxy_mirage_state in bandit_states matching `@gates-arch` schema (#8).
        let run = backend.get_run(&run_id).await.expect("get_run");
        let db_path = run.base_config.state_dir.join("brachis.db");
        let store = brachis_core::storage::sqlite::SqliteStore::open(&db_path).expect("open db");
        store
            .upsert_bandit_state(
                run.handle.run_id(),
                "proxy_mirage_state",
                &serde_json::json!({
                    "mirage_events": 3,
                    "mirage_detected": true
                }),
            )
            .expect("upsert proxy_mirage_state");
        drop(store);

        // Compact mode skips decorative telemetry upfront AND omits full-only fields.
        let compact = backend
            .next_task(NextTaskParams {
                run_id: run_id.clone(),
                detail: Some("compact".to_owned()),
                ..NextTaskParams::default()
            })
            .await
            .expect("next_task compact");
        assert!(compact.asg_minimal.is_none());
        assert!(compact.ebr_energy.is_none());
        assert!(compact.sampled_dag_nodes.is_empty());

        // Full mode surfaces top CEGIS counterexample + proxy_mirage_detected!
        let full = backend
            .next_task(NextTaskParams {
                run_id: run_id.clone(),
                detail: Some("full".to_owned()),
                ..NextTaskParams::default()
            })
            .await
            .expect("next_task full");
        assert!(full.top_cegis_counterexample.is_some());
        assert!(full.proxy_mirage_detected);
        assert_eq!(full.proxy_mirage_events, Some(3));

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn portfolio_dispatch_autofolio_win_emits_and_writes_inlined_python_source() {
        let dir = mk_temp("af-inline");
        let ws = dir.join("ws");
        fs::create_dir_all(&ws).unwrap();
        let entry = ws.join("solve.py");
        fs::write(&entry, "def solve(x):\n    return x\n").unwrap();
        fs::write(
            ws.join("eval.py"),
            "import json\nprint(json.dumps({'combined_score': 1.0}))\n",
        )
        .unwrap();

        let backend = EngineBackend::new(dir.join("state"));
        let init = backend
            .run_init(RunInitParams {
                run_name: Some("af-inline-run".to_owned()),
                workspace_dir: ws.to_string_lossy().into_owned(),
                initial_program_path: Some("solve.py".to_owned()),
                evaluator_path: Some("eval.py".to_owned()),
                disable_novelty_gate: Some(true),
                sandbox_mode: Some(SandboxModeArg::TrustedHost),
                ..RunInitParams::default()
            })
            .await
            .expect("run_init");
        let run_id = init.run_id;
        let run = backend.get_run(&run_id).await.expect("get_run");

        // Commit two accepted archive specialists with per-instance costs where linear AutoFolio
        // LOOCV beats a depth-0 / single-best tree (`max_depth: Some(0)` forces AutoFolio win!).
        let mut features = BTreeMap::new();
        let mut costs_a = BTreeMap::new();
        let mut costs_b = BTreeMap::new();
        for i in 0..6 {
            let inst = format!("case_{i}");
            features.insert(inst.clone(), BTreeMap::from([("f".to_owned(), i as f64)]));
            costs_a.insert(inst.clone(), if i < 3 { 1.0 } else { 90.0 });
            costs_b.insert(inst.clone(), if i < 3 { 95.0 } else { 1.5 });
        }
        let mk_cand = |code: &str, costs: &BTreeMap<String, f64>, para: &str, score: f64| {
            let id = CandidateId::new();
            let prop = Proposal {
                id,
                parent_id: None,
                secondary_parent_ids: Vec::new(),
                island_id: IslandId::new(0),
                variation_op: VariationOpKind::Diff,
                proposed_code: code.to_owned(),
                diff_patch: None,
                rationale: Some(para.to_owned()),
                thought: None,
                model: None,
                cost_usd: None,
                latency_ms: None,
                tpe_trial: None,
                candidate_files: BTreeMap::new(),
                entrypoint_path: Some("solve.py".to_owned()),
                paradigm: Some(para.to_owned()),
                search_mode: None,
                ticket_id: None,
                branch_index: None,
                mcts_node_id: None,
                tpe_trial_id: None,
                tokens_used: None,
                require_structural_change: false,
                metadata: BTreeMap::new(),
            };
            let mut per_file = serde_json::Map::new();
            for (k, v) in costs {
                per_file.insert(k.clone(), serde_json::json!(v));
            }
            let rep = EvalReport {
                candidate_id: id,
                status: EvalStatus::Passed,
                tier: EvalTier::Full,
                primary_score: Some(score),
                measurements: MeasurementTensor {
                    scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
                    ..MeasurementTensor::default()
                },
                evidence: EvalEvidence {
                    raw_json: Some(serde_json::json!({ "per_file": per_file })),
                    ..EvalEvidence::default()
                },
                integrity: IntegrityChecks::default(),
                duration_ms: 5,
                evaluated_at: Utc::now(),
                error_message: None,
            };
            (prop, rep)
        };
        let (p1, r1) = mk_cand(
            "from __future__ import annotations\nimport math\ndef solve(x: int) -> tuple[str, int]:\n    return ('alpha', int(math.fabs(x)) + 1)\n",
            &costs_a,
            "alpha",
            10.0,
        );
        let (p2, r2) = mk_cand(
            "def _scale(v):\n    acc = 0\n    for _ in range(2):\n        acc += v\n    return acc\ndef solve(x):\n    return ('beta', _scale(x))\n",
            &costs_b,
            "beta",
            11.0,
        );
        let c1 = run.handle.evaluate_and_commit(p1, Some(r1)).await.unwrap();
        let c2 = run.handle.evaluate_and_commit(p2, Some(r2)).await.unwrap();
        assert!(
            c1.admit.is_some() && c2.admit.is_some(),
            "both specialists must be admitted: c1={c1:?} c2={c2:?}"
        );

        let _co = backend
            .checkout_branch(CheckoutBranchParams {
                run_id: run_id.clone(),
                branch_index: 0,
                reset_to_base: true,
                ..CheckoutBranchParams::default()
            })
            .await
            .expect("checkout b0");

        // `max_depth = Some(0)` forces tree to 1-leaf so AutoFolio LOOCV wins!
        let disp = backend
            .portfolio_dispatch(PortfolioDispatchParams {
                run_id: run_id.clone(),
                members: Vec::new(),
                instance_features: features,
                feature_cost_ms: BTreeMap::new(),
                compile_tax_per_extra_member_ms: None,
                max_depth: Some(0),
                lambda_leaf: None,
                min_leaf_support: None,
                target_lang: DispatchTargetLangArg::Python,
                emit_to_branch: Some(0),
                emit_filename: Some("dispatched.py".to_owned()),
                include_archive_members: true,
                client_id: None,
                lease_epoch: None,
            })
            .await
            .expect("portfolio_dispatch");
        assert!(
            disp.autofolio_loocv
                .as_ref()
                .is_some_and(|af| af.selected_as_emitter),
            "expected AutoFolio LOOCV to win emitter selection: {disp:?}"
        );
        let inlined = disp
            .inlined_single_file_source
            .as_deref()
            .expect("AutoFolio win must still synthesize inlined_single_file_source");
        let emitted_path = disp.emitted_path.as_deref().expect("emitted_path");
        let disk_src = fs::read_to_string(emitted_path).expect("read emitted dispatcher");
        assert_eq!(
            disk_src, inlined,
            "emit_to_branch must write inlined_single_file_source when available"
        );
        let py_ok = Command::new("python3")
            .args(["-c", &format!("import ast; ast.parse({inlined:?})")])
            .output()
            .expect("ast.parse");
        assert!(
            py_ok.status.success(),
            "AutoFolio inlined source failed ast.parse: {}",
            String::from_utf8_lossy(&py_ok.stderr)
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
