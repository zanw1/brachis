//! `brachis migrate`: convert OpenEvolve YAML configs into native `brachis.toml`,
//! or import OpenEvolve checkpoint directories (`metadata.json` + `programs/`) into `brachis.db` + `ledger.jsonl`.

use anyhow::{Context, Result};
use brachis_core::code::code_sha256;
use brachis_core::eval::is_failed_evaluation_map;
use brachis_core::storage::actor::{CandidateCommitBundle, PersistenceConfig, PersistenceHandle};
use brachis_core::storage::sqlite::RunRecord;
use brachis_core::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, EvolutionConfig, IntegrityChecks,
    IslandId, MeasurementTensor, Preset, Program, RunId,
};
use chrono::{DateTime, Utc};
use clap::Args;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::{
    fs,
    path::{Path, PathBuf},
};
use uuid::Uuid;

/// Arguments for `brachis migrate`.
#[derive(Debug, Args)]
pub struct MigrateArgs {
    /// OpenEvolve config (`.yaml`/`.yml`/`.toml`) or checkpoint directory containing `metadata.json` and `programs/`.
    pub input: PathBuf,
    /// Output TOML path for configs (defaults to stdout) or state directory for checkpoints (defaults to `.brachis`).
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

/// Executes `brachis migrate`.
pub async fn exec(args: MigrateArgs) -> Result<()> {
    if is_openevolve_checkpoint(&args.input) {
        let out_dir = args.output.unwrap_or_else(|| PathBuf::from(".brachis"));
        return import_openevolve_checkpoint(&args.input, &out_dir).await;
    }
    let toml_out = EvolutionConfig::from_file(&args.input)
        .with_context(|| format!("parsing {}", args.input.display()))?
        .to_toml_string()?;
    if let Some(out) = args.output {
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(&out, &toml_out).with_context(|| format!("writing {}", out.display()))?;
        println!("Migrated {} -> {}", args.input.display(), out.display());
    } else {
        print!("{toml_out}");
    }
    Ok(())
}

fn is_openevolve_checkpoint(path: &Path) -> bool {
    path.is_dir() && path.join("metadata.json").is_file() && path.join("programs").is_dir()
}

/// Deterministically maps an OpenEvolve string ID to a [`CandidateId`].
fn map_candidate_id(raw: &str) -> CandidateId {
    if let Ok(uuid) = Uuid::parse_str(raw) {
        return CandidateId::from_uuid(uuid);
    }
    let hex = code_sha256(raw);
    let mut bytes = [0u8; 16];
    for (i, slot) in bytes.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap_or(0);
    }
    // Tag RFC 4122 variant and custom version 8 for deterministic non-UUID imports.
    bytes[6] = (bytes[6] & 0x0f) | 0x80;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    CandidateId::from_uuid(Uuid::from_bytes(bytes))
}

fn parse_timestamp(v: Option<&Value>) -> DateTime<Utc> {
    if let Some(ts) = v.and_then(Value::as_f64).filter(|t| t.is_finite()) {
        let secs = ts.trunc() as i64;
        let nanos = ((ts.fract().abs()) * 1e9).round().min(999_999_999.0) as u32;
        if let Some(dt) = DateTime::from_timestamp(secs, nanos) {
            return dt;
        }
    }
    if let Some(s) = v.and_then(Value::as_str)
        && let Ok(dt) = DateTime::parse_from_rfc3339(s)
    {
        return dt.with_timezone(&Utc);
    }
    Utc::now()
}

fn extract_artifacts(obj: &serde_json::Map<String, Value>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let insert_obj = |map: &serde_json::Map<String, Value>, dst: &mut BTreeMap<String, String>| {
        for (k, v) in map {
            let s = match v {
                Value::String(st) => st.clone(),
                other => other.to_string(),
            };
            dst.insert(k.clone(), s);
        }
    };
    if let Some(raw_str) = obj.get("artifacts_json").and_then(Value::as_str)
        && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw_str)
    {
        insert_obj(&map, &mut out);
    }
    if let Some(Value::Object(map)) = obj.get("artifacts") {
        insert_obj(map, &mut out);
    }
    out
}

fn extract_numeric_map(val: Option<&Value>) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    if let Some(Value::Object(map)) = val {
        for (k, v) in map {
            if let Some(f) = v.as_f64().filter(|x| x.is_finite()) {
                out.insert(k.clone(), f);
            }
        }
    }
    out
}

async fn import_openevolve_checkpoint(checkpoint_dir: &Path, out_dir: &Path) -> Result<()> {
    let meta_path = checkpoint_dir.join("metadata.json");
    let meta_raw = fs::read_to_string(&meta_path)
        .with_context(|| format!("reading {}", meta_path.display()))?;
    let meta: Value = serde_json::from_str(&meta_raw)
        .with_context(|| format!("parsing {}", meta_path.display()))?;

    let mut island_of: HashMap<String, IslandId> = HashMap::new();
    if let Some(islands) = meta.get("islands").and_then(Value::as_array) {
        for (idx, entries) in islands.iter().enumerate() {
            if let Some(arr) = entries.as_array() {
                for pid in arr.iter().filter_map(Value::as_str) {
                    island_of.insert(pid.to_owned(), IslandId::new(idx));
                }
            }
        }
    }
    let meta_best_id = meta
        .get("best_program_id")
        .and_then(Value::as_str)
        .map(map_candidate_id);
    let meta_last_iter = meta
        .get("last_iteration")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let mut program_files: Vec<PathBuf> = fs::read_dir(checkpoint_dir.join("programs"))
        .with_context(|| format!("reading {}/programs", checkpoint_dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
        .collect();
    program_files.sort();

    let run_slug = checkpoint_dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .map_or_else(
            || "migrated-openevolve".to_owned(),
            |s| format!("migrated-{s}"),
        );
    let run_id = RunId::from_slug(&run_slug);

    let mut imported: Vec<(Program, EvalReport)> = Vec::new();
    for path in program_files {
        let raw =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let val: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(file = %path.display(), error = %err, "skipping unreadable OpenEvolve program JSON");
                continue;
            }
        };
        let Some(obj) = val.as_object() else {
            continue;
        };
        let Some(code) = obj.get("code").and_then(Value::as_str) else {
            continue;
        };
        let raw_id = obj
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| path.file_stem().and_then(|s| s.to_str()).map(str::to_owned))
            .unwrap_or_default();
        if raw_id.is_empty() {
            continue;
        }
        let id = map_candidate_id(&raw_id);
        let parent_id = obj
            .get("parent_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(map_candidate_id);
        let island_id = island_of
            .get(&raw_id)
            .copied()
            .or_else(|| {
                obj.get("island")
                    .and_then(Value::as_u64)
                    .map(|n| IslandId::new(n as usize))
            })
            .or_else(|| {
                obj.get("metadata")
                    .and_then(|m| m.get("island"))
                    .and_then(Value::as_u64)
                    .map(|n| IslandId::new(n as usize))
            })
            .unwrap_or_else(|| IslandId::new(0));
        let generation = obj.get("generation").and_then(Value::as_u64).unwrap_or(0);
        let iteration_found = obj
            .get("iteration_found")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let language = obj
            .get("language")
            .and_then(Value::as_str)
            .unwrap_or("python")
            .to_owned();
        let metrics = extract_numeric_map(obj.get("metrics"));
        let mut features = extract_numeric_map(obj.get("features"));
        for dim in ["complexity", "diversity"] {
            if let Some(v) = obj
                .get(dim)
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite())
            {
                features.entry(dim.to_owned()).or_insert(v);
            }
        }
        let artifacts = extract_artifacts(obj);
        let created_at = parse_timestamp(obj.get("timestamp"));
        let mut metadata = match obj.get("metadata").and_then(Value::as_object) {
            Some(map) => map
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<BTreeMap<_, _>>(),
            None => BTreeMap::new(),
        };
        metadata
            .entry("openevolve_id".to_owned())
            .or_insert_with(|| Value::String(raw_id));
        let changes_description = obj
            .get("changes_description")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if let Some(ad) = obj
            .get("artifact_dir")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            metadata
                .entry("artifact_dir".to_owned())
                .or_insert_with(|| Value::String(ad.to_owned()));
        }
        let primary_score = metrics
            .get("combined_score")
            .or_else(|| metrics.get("score"))
            .or_else(|| metrics.get("primary_score"))
            .copied();
        let status = if !metrics.is_empty() && is_failed_evaluation_map(&metrics) {
            EvalStatus::Failed
        } else {
            EvalStatus::Passed
        };
        let acceptance = if status == EvalStatus::Passed {
            if meta_best_id == Some(id) {
                brachis_core::AcceptanceState::Champion
            } else {
                brachis_core::AcceptanceState::SteppingStone
            }
        } else {
            brachis_core::AcceptanceState::Rejected
        };
        let report = EvalReport {
            candidate_id: id,
            status,
            tier: EvalTier::Full,
            primary_score,
            measurements: MeasurementTensor {
                scalar_scores: metrics.clone(),
                artifacts: artifacts.clone(),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence {
                artifacts,
                ..EvalEvidence::default()
            },
            integrity: IntegrityChecks::default(),
            duration_ms: 0,
            evaluated_at: created_at,
            error_message: None,
        };
        let program = Program {
            id,
            run_id: run_id.clone(),
            parent_id,
            secondary_parent_ids: Vec::new(),
            island_id,
            generation,
            iteration_found,
            code: code.to_owned(),
            language,
            code_hash: code_sha256(code),
            git_oid: None,
            metrics,
            features,
            eval_report: Some(report.clone()),
            variation_op: None,
            migrant: false,
            offspring_count: 0,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            branch_index: None,
            acceptance,
            tokens_used: None,
            changes_description,
            tpe_params: None,
            migrated_from_island: None,
            migration_reason: None,
            metadata,
            created_at,
        };
        imported.push((program, report));
    }

    imported.sort_by_key(|(p, _)| (p.iteration_found, p.generation, p.id));
    let mut cfg = EvolutionConfig {
        run_name: Some(run_slug.clone()),
        state_dir: out_dir.to_path_buf(),
        ..EvolutionConfig::default()
    };
    cfg.apply_preset(Preset::Adaptive);
    let max_island = imported
        .iter()
        .map(|(p, _)| p.island_id.index())
        .max()
        .unwrap_or(0);
    if let Some(islands) = meta.get("islands").and_then(Value::as_array) {
        cfg.database.num_islands = islands.len().max(max_island + 1).max(1);
    } else {
        cfg.database.num_islands = (max_island + 1).max(1);
    }
    let max_iter = meta_last_iter.max(
        imported
            .iter()
            .map(|(p, _)| p.iteration_found)
            .max()
            .unwrap_or(0),
    );
    cfg.max_iterations = cfg.max_iterations.max(max_iter.max(1));

    let persistence = PersistenceHandle::spawn(PersistenceConfig::from_state_dir(out_dir))?;
    let now = Utc::now();
    let initial_record = RunRecord {
        id: run_id.clone(),
        name: Some(run_slug),
        preset: cfg.preset.to_string(),
        status: "migrated".to_owned(),
        config: cfg.clone(),
        workspace_dir: cfg.workspace_dir.to_string_lossy().into_owned(),
        baseline_score: None,
        best_score: None,
        best_candidate_id: None,
        iteration: max_iter,
        max_iterations: cfg.max_iterations,
        total_evaluations: 0,
        accepted_count: 0,
        rejected_count: 0,
        stagnation_steps: 0,
        total_cost_usd: 0.0,
        git_accepted_oid: None,
        created_at: imported.first().map_or(now, |(p, _)| p.created_at),
        updated_at: now,
    };
    persistence.upsert_run(initial_record.clone()).await?;

    let mut accepted_count = 0u64;
    let mut rejected_count = 0u64;
    let mut baseline_score = None;
    let mut best_score: Option<f64> = None;
    let mut best_candidate_id: Option<CandidateId> = None;
    let mut explicit_best: Option<(CandidateId, Option<f64>)> = None;
    for (program, report) in imported {
        if baseline_score.is_none() {
            baseline_score = report.primary_score;
        }
        if report.status == EvalStatus::Passed {
            accepted_count += 1;
            if let Some(sc) = report.primary_score
                && best_score.is_none_or(|b| sc > b)
            {
                best_score = Some(sc);
                best_candidate_id = Some(program.id);
            }
        } else {
            rejected_count += 1;
        }
        if meta_best_id == Some(program.id) {
            explicit_best = Some((program.id, report.primary_score));
        }
        persistence
            .commit_bundle(CandidateCommitBundle::minimal(
                run_id.clone(),
                program,
                Some(report),
                None,
                None,
            ))
            .await?;
    }
    if let Some((eid, esc)) = explicit_best {
        best_candidate_id = Some(eid);
        if esc.is_some() {
            best_score = esc;
        }
    }

    let total_evaluations = accepted_count + rejected_count;
    let final_record = RunRecord {
        baseline_score,
        best_score,
        best_candidate_id,
        total_evaluations,
        accepted_count,
        rejected_count,
        updated_at: Utc::now(),
        ..initial_record
    };
    persistence.upsert_run(final_record).await?;
    persistence.checkpoint(run_id.clone()).await?;
    persistence.shutdown().await?;

    println!(
        "Migrated {} programs from {} -> {} (run_id={}, best_score={:?})",
        total_evaluations,
        checkpoint_dir.display(),
        out_dir.display(),
        run_id,
        best_score
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brachis_core::storage::sqlite::SqliteStore;

    #[tokio::test]
    async fn imports_openevolve_checkpoint_directory_into_sqlite_and_ledger() {
        let dir = std::env::temp_dir().join(format!("evolve-migrate-test-{}", Uuid::now_v7()));
        let cp = dir.join("checkpoint_10");
        let progs = cp.join("programs");
        let out = dir.join("state");
        fs::create_dir_all(&progs).unwrap();

        fs::write(
            cp.join("metadata.json"),
            serde_json::json!({
                "islands": [["p1"], ["p2"]],
                "best_program_id": "p2",
                "last_iteration": 10
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            progs.join("p1.json"),
            serde_json::json!({
                "id": "p1",
                "code": "def f(): return 1\n",
                "language": "python",
                "generation": 0,
                "iteration_found": 1,
                "metrics": {"combined_score": 0.4},
                "complexity": 1.0,
                "diversity": 0.2,
                "artifacts_json": "{\"note\":\"seed\"}"
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            progs.join("p2.json"),
            serde_json::json!({
                "id": "p2",
                "parent_id": "p1",
                "code": "def f(): return 2\n",
                "language": "python",
                "generation": 1,
                "iteration_found": 5,
                "metrics": {"combined_score": 0.9},
                "features": {"complexity": 2.0},
                "artifacts": {"reasoning": "faster"}
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            progs.join("p3.json"),
            serde_json::json!({
                "id": "p3",
                "parent_id": "p1",
                "code": "def f(): raise RuntimeError()\n",
                "language": "python",
                "generation": 1,
                "iteration_found": 6,
                "metrics": {"error": 0.0}
            })
            .to_string(),
        )
        .unwrap();

        exec(MigrateArgs {
            input: cp,
            output: Some(out.clone()),
        })
        .await
        .unwrap();
        assert!(out.join("brachis.db").is_file());
        let store = SqliteStore::open_read_only(out.join("brachis.db")).unwrap();
        let runs = store.list_runs(5).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].total_evaluations, 3);
        assert_eq!(runs[0].accepted_count, 2);
        assert_eq!(runs[0].rejected_count, 1);
        assert_eq!(runs[0].best_score, Some(0.9));
        let ledger_path = out
            .join("runs")
            .join("migrated-checkpoint_10")
            .join("ledger.jsonl");
        assert!(
            ledger_path.is_file(),
            "expected ledger at {}",
            ledger_path.display()
        );

        let cands = store.list_candidates_for_run(&runs[0].id, None).unwrap();
        assert_eq!(cands.len(), 3);
        let p1 = cands.iter().find(|c| c.iteration_found == 1).unwrap();
        let p2 = cands.iter().find(|c| c.iteration_found == 5).unwrap();
        let p3 = cands.iter().find(|c| c.iteration_found == 6).unwrap();
        assert_eq!(p3.acceptance, brachis_core::AcceptanceState::Rejected);
        assert_eq!(p2.acceptance, brachis_core::AcceptanceState::Champion);
        assert_eq!(p2.parent_id, Some(p1.id));
        assert_eq!(p1.island_id, IslandId::new(0));
        assert_eq!(p2.island_id, IslandId::new(1));
        assert_eq!(p1.features.get("complexity"), Some(&1.0));
        assert_eq!(p2.features.get("complexity"), Some(&2.0));
        assert_eq!(
            p2.eval_report
                .as_ref()
                .unwrap()
                .evidence
                .artifacts
                .get("reasoning")
                .map(String::as_str),
            Some("faster")
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
