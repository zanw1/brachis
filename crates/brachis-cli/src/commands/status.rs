//! `brachis status`: reads persisted run progress from SQLite (`brachis.db`) or `checkpoint.json`.

use super::{discover_sqlite_dbs, open_sqlite_run, print_json};
use anyhow::{Context, Result};
use brachis_core::HardStopState;
use brachis_core::storage::blobs::sanitize_segment;
use brachis_llm::RunnerCheckpoint;
use clap::Args;
use serde_json::Value;
use std::path::PathBuf;

/// Summarized telemetry extracted from `bandit_states`, `usage_events`, and on-disk `HardStopState`.
struct StatusTelemetry {
    total_tokens: u64,
    halted: bool,
    halt_reason: Option<String>,
    active_regime: Option<String>,
    gap_ratio_eta: Option<f64>,
}

/// Reads cumulative tokens, hard-stop state, `active_regime`, and `gap_ratio_eta`
/// across SQLite `bandit_states`, on-disk `HardStopState`, candidate rows, and `usage_events`.
fn read_status_telemetry(
    store: &brachis_core::storage::sqlite::SqliteStore,
    state_dir: &std::path::Path,
    run_id: &brachis_core::RunId,
) -> StatusTelemetry {
    let conn = store.connection();
    let bandits = store.list_bandit_states(run_id).unwrap_or_default();
    let hs_sql = bandits.iter().find(|r| r.name == "hard_stop_state");
    let sql_hard_stop_tokens = hs_sql
        .and_then(|r| r.state.get("total_tokens").and_then(Value::as_u64))
        .unwrap_or(0);
    let sql_halted = hs_sql
        .and_then(|r| r.state.get("halted").and_then(Value::as_bool))
        .unwrap_or(false);
    let sql_halt_reason = hs_sql
        .and_then(|r| r.state.get("halt_reason").and_then(Value::as_str))
        .map(str::to_owned);
    let active_regime = bandits
        .iter()
        .find(|r| r.name == "adaptive_arch")
        .and_then(|r| r.state.get("active_regime").and_then(Value::as_str))
        .map(str::to_owned);
    let gap_ratio_eta = bandits
        .iter()
        .find(|r| r.name == "task_profile_state")
        .or_else(|| bandits.iter().find(|r| r.name == "task_profile"))
        .and_then(|r| r.state.get("gap_ratio_eta").and_then(Value::as_f64))
        .filter(|v| v.is_finite());

    let candidate_tokens: u64 = store
        .list_candidates_for_run(run_id, None)
        .ok()
        .map(|progs| {
            progs
                .iter()
                .filter_map(brachis_core::Program::effective_tokens_used)
                .fold(0u64, u64::saturating_add)
        })
        .unwrap_or(0);
    let has_table: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'usage_events')",
            [],
            |r| r.get(0),
        )
        .unwrap_or(false);
    let ledger_tokens: u64 = if has_table {
        conn.query_row(
            "SELECT COALESCE(SUM(total_tokens), 0) FROM usage_events WHERE run_id = ?1",
            [run_id.as_str()],
            |r| r.get::<_, i64>(0),
        )
        .map(|v| v.max(0) as u64)
        .unwrap_or(0)
    } else {
        0
    };
    let hs = HardStopState::load(
        &state_dir
            .join("runs")
            .join(sanitize_segment(run_id.as_str())),
    );
    StatusTelemetry {
        total_tokens: sql_hard_stop_tokens
            .max(hs.total_tokens)
            .max(candidate_tokens)
            .max(ledger_tokens),
        halted: sql_halted || hs.halted,
        halt_reason: sql_halt_reason.or(hs.halt_reason),
        active_regime,
        gap_ratio_eta,
    }
}

/// Arguments for `brachis status`.
#[derive(Debug, Args)]
pub struct StatusArgs {
    /// Run state directory containing `brachis.db` (or `checkpoint.json`).
    #[arg(long, default_value = ".brachis")]
    pub state_dir: PathBuf,
    /// Optional run ID (defaults to most recently updated run).
    #[arg(long)]
    pub run_id: Option<String>,
    /// Output machine-readable JSON instead of human-readable text.
    #[arg(long)]
    pub json: bool,
}

/// Executes `brachis status`.
pub async fn exec(args: StatusArgs) -> Result<()> {
    let db_path = args.state_dir.join("brachis.db");
    if !discover_sqlite_dbs(&args.state_dir).is_empty() {
        let (store, run) = open_sqlite_run(&args.state_dir, args.run_id.as_deref())?;
        let islands = store.list_islands(&run.id)?;
        let telemetry = read_status_telemetry(&store, &args.state_dir, &run.id);
        if args.json {
            return print_json(&serde_json::json!({
                "run": run,
                "islands": islands,
                "total_tokens": telemetry.total_tokens,
                "total_cost_usd": run.total_cost_usd,
                "halted": telemetry.halted,
                "halt_reason": telemetry.halt_reason,
                "active_regime": telemetry.active_regime,
                "gap_ratio_eta": telemetry.gap_ratio_eta,
            }));
        }
        let best = run
            .best_score
            .map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
        let halt_note = if telemetry.halted {
            format!(
                " halted=true reason={}",
                telemetry.halt_reason.as_deref().unwrap_or("unspecified")
            )
        } else {
            String::new()
        };
        println!(
            "Run ID:      {} (preset={}, status={}{halt_note})\nIteration:   {}/{}\nEvaluations: {} (accepted={}, rejected={}, stagnation={})\nBest Score:  {best} (baseline={:?}, candidate={:?})\nUsage:       {} tokens | ${:.6}\nIslands:     {}",
            run.id,
            run.preset,
            run.status,
            run.iteration,
            run.max_iterations,
            run.total_evaluations,
            run.accepted_count,
            run.rejected_count,
            run.stagnation_steps,
            run.baseline_score,
            run.best_candidate_id,
            telemetry.total_tokens,
            run.total_cost_usd,
            islands.len()
        );
        return Ok(());
    }
    let cp_path = args.state_dir.join("checkpoint.json");
    let cp = RunnerCheckpoint::load(&cp_path)
        .with_context(|| format!("loading checkpoint {}", cp_path.display()))?
        .with_context(|| {
            format!(
                "neither {} nor {} found",
                db_path.display(),
                cp_path.display()
            )
        })?;
    if args.json {
        return print_json(&cp);
    }
    let best = cp
        .best_score
        .map_or_else(|| "N/A".to_owned(), |s| format!("{s:.6}"));
    println!(
        "Run ID:      {}\nIteration:   {}\nEvaluations: {} (accepted={}, rejected={})\nBest Score:  {best} (candidate={:?})\nBudget Used: {} tokens | ${:.6} | {:.4} AI credits",
        cp.run_id,
        cp.iteration,
        cp.total_evaluations,
        cp.accepted_count,
        cp.rejected_count,
        cp.best_candidate_id,
        cp.spent_tokens,
        cp.spent_usd,
        cp.spent_ai_credits
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brachis_core::storage::sqlite::SqliteStore;
    use brachis_core::{EvolutionConfig, RunId};

    #[test]
    fn read_status_telemetry_extracts_halted_regime_and_gap_ratio_eta() {
        let dir = std::env::temp_dir().join(format!(
            "brachis-cli-status-{}",
            uuid::Uuid::now_v7().simple()
        ));
        let run_dir = dir.join("runs").join("status-parity");
        std::fs::create_dir_all(&run_dir).unwrap();
        let db = run_dir.join("brachis.db");
        let store = SqliteStore::open(&db).expect("open db");
        let rid = RunId::from_slug("status-parity");
        let now = chrono::Utc::now();
        store
            .upsert_run(&brachis_core::storage::sqlite::RunRecord {
                id: rid.clone(),
                name: Some(rid.as_str().to_owned()),
                preset: "adaptive".to_owned(),
                status: "running".to_owned(),
                config: EvolutionConfig::default(),
                workspace_dir: ".".to_owned(),
                baseline_score: None,
                best_score: None,
                best_candidate_id: None,
                iteration: 0,
                max_iterations: 10,
                total_evaluations: 0,
                accepted_count: 0,
                rejected_count: 0,
                stagnation_steps: 0,
                total_cost_usd: 0.0,
                git_accepted_oid: None,
                created_at: now,
                updated_at: now,
            })
            .expect("create run");
        store
            .upsert_bandit_state(
                &rid,
                "hard_stop_state",
                &serde_json::json!({
                    "total_tokens": 4200,
                    "halted": true,
                    "halt_reason": "plateau_stop"
                }),
            )
            .expect("hard_stop_state");
        store
            .upsert_bandit_state(
                &rid,
                "adaptive_arch",
                &serde_json::json!({ "active_regime": "bitwise_numeric_kernel" }),
            )
            .expect("adaptive_arch");
        store
            .upsert_bandit_state(
                &rid,
                "task_profile_state",
                &serde_json::json!({ "gap_ratio_eta": 2.45 }),
            )
            .expect("task_profile_state");

        let tel = read_status_telemetry(&store, &dir, &rid);
        assert_eq!(tel.total_tokens, 4200);
        assert!(tel.halted);
        assert_eq!(tel.halt_reason.as_deref(), Some("plateau_stop"));
        assert_eq!(tel.active_regime.as_deref(), Some("bitwise_numeric_kernel"));
        assert_eq!(tel.gap_ratio_eta, Some(2.45));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_status_telemetry_falls_back_to_legacy_task_profile_key() {
        let dir = std::env::temp_dir().join(format!(
            "brachis-cli-status-legacy-{}",
            uuid::Uuid::now_v7().simple()
        ));
        let run_dir = dir.join("runs").join("status-legacy");
        std::fs::create_dir_all(&run_dir).unwrap();
        let store = SqliteStore::open(run_dir.join("brachis.db")).expect("open db");
        let rid = RunId::from_slug("status-legacy");
        let now = chrono::Utc::now();
        store
            .upsert_run(&brachis_core::storage::sqlite::RunRecord {
                id: rid.clone(),
                name: Some(rid.as_str().to_owned()),
                preset: "adaptive".to_owned(),
                status: "running".to_owned(),
                config: EvolutionConfig::default(),
                workspace_dir: ".".to_owned(),
                baseline_score: None,
                best_score: None,
                best_candidate_id: None,
                iteration: 0,
                max_iterations: 10,
                total_evaluations: 0,
                accepted_count: 0,
                rejected_count: 0,
                stagnation_steps: 0,
                total_cost_usd: 0.0,
                git_accepted_oid: None,
                created_at: now,
                updated_at: now,
            })
            .expect("create run");
        store
            .upsert_bandit_state(
                &rid,
                "task_profile",
                &serde_json::json!({ "gap_ratio_eta": 1.85 }),
            )
            .expect("legacy task_profile");

        let tel = read_status_telemetry(&store, &dir, &rid);
        assert_eq!(tel.gap_ratio_eta, Some(1.85));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
