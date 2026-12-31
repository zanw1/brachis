//! OpenEvolve parity tests for LLM-as-Judge, YAML/config loading, Python bridge,
//! MAP-Elites feature resolution, governor stopping/pre-gate/export, elite ratio,
//! and lock-free concurrent evaluation under `EngineHandle`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use brachis_core::archive::MapElitesArchive;
use brachis_core::config::{DatabaseConfig, EvolutionConfig, FeatureBinsSpec, Preset, SandboxMode};
use brachis_core::eval::{
    LlmFeedbackEvaluator, LlmFeedbackJudge, LlmJudgeOutput, PythonBridgeEvaluator,
    aggregate_judge_responses, blend_llm_feedback, is_failed_evaluation_map,
    parse_judge_json_response, strip_python_comments,
};
use brachis_core::governor::{EngineHandle, Governor, preset_profile};
use brachis_core::model::{
    CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier, IslandId, MeasurementTensor,
    PreGateVerdict, Proposal, SandboxHandle, VariationOpKind,
};
use brachis_core::selection::{ParentStrategyKind, UnifiedParentSelector};
use brachis_core::traits::{ArchiveIndex, EvalPipeline, ParentSelector};
use brachis_core::{AdaptiveSignal, BrachisError, IntegrityChecks, Program, Result, RunId};
use chrono::Utc;
use tokio::sync::Barrier;
use uuid::Uuid;

struct TempDir(PathBuf);
impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("evolve-oe-{prefix}-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&dir).expect("mkdir temp");
        Self(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn mk_proposal(island: usize, parent_id: Option<CandidateId>, code: &str) -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(island),
        variation_op: VariationOpKind::Diff,
        proposed_code: code.to_owned(),
        diff_patch: None,
        rationale: Some("test".to_owned()),
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    }
}

fn mk_report(
    id: CandidateId,
    status: EvalStatus,
    primary: Option<f64>,
    scalars: BTreeMap<String, f64>,
) -> EvalReport {
    EvalReport {
        candidate_id: id,
        status,
        tier: EvalTier::Full,
        primary_score: primary,
        measurements: MeasurementTensor {
            scalar_scores: scalars,
            ..MeasurementTensor::default()
        },
        evidence: EvalEvidence::default(),
        integrity: IntegrityChecks::default(),
        duration_ms: 5,
        evaluated_at: Utc::now(),
        error_message: None,
    }
}

struct FixedEval(EvalReport);
#[async_trait]
impl EvalPipeline for FixedEval {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        _sandbox: &SandboxHandle,
        _tier: EvalTier,
    ) -> Result<EvalReport> {
        let mut r = self.0.clone();
        r.candidate_id = proposal.id;
        Ok(r)
    }
}

struct FailingJudge;
#[async_trait]
impl LlmFeedbackJudge for FailingJudge {
    async fn evaluate_code(
        &self,
        _code: &str,
        _suffix: &str,
        _dims: &[String],
    ) -> Result<LlmJudgeOutput> {
        Err(BrachisError::Evaluation("judge offline".to_owned()))
    }
}

struct StaticJudge(LlmJudgeOutput);
#[async_trait]
impl LlmFeedbackJudge for StaticJudge {
    async fn evaluate_code(
        &self,
        _code: &str,
        _suffix: &str,
        _dims: &[String],
    ) -> Result<LlmJudgeOutput> {
        Ok(self.0.clone())
    }
}

#[test]
fn llm_judge_blend_exact_formula_absent_branch_and_error_skip() {
    let judge_out = LlmJudgeOutput {
        metrics: BTreeMap::from([
            ("readability".to_owned(), 0.8),
            ("maintainability".to_owned(), 0.6),
        ]),
        artifacts: BTreeMap::from([("notes".to_owned(), "clean".to_owned())]),
    };
    let mut rep = mk_report(
        CandidateId::new(),
        EvalStatus::Passed,
        Some(0.9),
        BTreeMap::from([
            ("combined_score".to_owned(), 0.9),
            ("complexity".to_owned(), 12.0),
        ]),
    );
    blend_llm_feedback(&mut rep, &judge_out, 0.25, &["complexity".to_owned()]);
    let llm_avg = (0.8 + 0.6) / 2.0;
    let expected_blended = 0.9 * 0.7 + llm_avg * 0.3;
    assert!((rep.measurements.scalar_scores["llm_readability"] - 0.8 * 0.25).abs() < 1e-12);
    assert!((rep.measurements.scalar_scores["llm_maintainability"] - 0.6 * 0.25).abs() < 1e-12);
    assert!((rep.measurements.scalar_scores["llm_average"] - llm_avg * 0.25).abs() < 1e-12);
    assert!((rep.measurements.scalar_scores["combined_score"] - expected_blended).abs() < 1e-12);
    assert!((rep.primary_score.unwrap() - expected_blended).abs() < 1e-12);
    assert_eq!(
        rep.evidence.artifacts.get("notes").map(String::as_str),
        Some("clean")
    );
    assert_eq!(
        rep.measurements.artifacts.get("notes").map(String::as_str),
        Some("clean")
    );

    // combined_score absent branch: must NOT synthesize combined_score.
    let mut no_cs = mk_report(
        CandidateId::new(),
        EvalStatus::Passed,
        Some(0.8),
        BTreeMap::from([("acc".to_owned(), 0.8), ("complexity".to_owned(), 99.0)]),
    );
    blend_llm_feedback(&mut no_cs, &judge_out, 0.5, &["complexity".to_owned()]);
    assert!(
        !no_cs
            .measurements
            .scalar_scores
            .contains_key("combined_score")
    );
    let expected_mean = (0.8 + 0.8 * 0.5 + 0.6 * 0.5 + llm_avg * 0.5) / 4.0;
    assert!((no_cs.primary_score.unwrap() - expected_mean).abs() < 1e-12);

    // Failed evaluation maps including canonical {"error": 0.0} alone must be skipped.
    assert!(is_failed_evaluation_map(&BTreeMap::new()));
    assert!(is_failed_evaluation_map(&BTreeMap::from([(
        "error".to_owned(),
        0.0
    )])));
    assert!(is_failed_evaluation_map(&BTreeMap::from([
        ("timeout".to_owned(), 1.0),
        ("combined_score".to_owned(), 1.0)
    ])));
    assert!(is_failed_evaluation_map(&BTreeMap::from([
        ("stage2_passed".to_owned(), 0.0),
        ("combined_score".to_owned(), 0.8)
    ])));
    assert!(!is_failed_evaluation_map(&BTreeMap::from([
        ("score".to_owned(), 1.0),
        ("error".to_owned(), 0.0)
    ])));

    let mut err_only = mk_report(
        CandidateId::new(),
        EvalStatus::Passed,
        Some(0.0),
        BTreeMap::from([("error".to_owned(), 0.0)]),
    );
    blend_llm_feedback(&mut err_only, &judge_out, 0.1, &[]);
    assert!(
        !err_only
            .measurements
            .scalar_scores
            .contains_key("llm_average")
    );
    assert!(err_only.evidence.artifacts.is_empty());
}

#[tokio::test]
async fn llm_feedback_evaluator_fallback_and_artifact_toggle() {
    let base_rep = mk_report(
        CandidateId::new(),
        EvalStatus::Passed,
        Some(0.5),
        BTreeMap::from([("combined_score".to_owned(), 0.5)]),
    );
    let sb = SandboxHandle {
        id: "sb".into(),
        worktree_path: PathBuf::from("."),
        branch: None,
        base_oid: brachis_core::model::GitOid::new("HEAD"),
        created_at: Utc::now(),
    };
    let prop = mk_proposal(0, None, "def f(): return 1\n");

    let ev_err = LlmFeedbackEvaluator::new(
        Arc::new(FixedEval(base_rep.clone())),
        Arc::new(FailingJudge),
        0.1,
        vec![],
        ".py",
        true,
    );
    let out = ev_err
        .evaluate(&prop, &sb, EvalTier::Full)
        .await
        .expect("fallback");
    assert_eq!(out.primary_score, Some(0.5));
    assert!(!out.measurements.scalar_scores.contains_key("llm_average"));

    let ev_no_art = LlmFeedbackEvaluator::new(
        Arc::new(FixedEval(base_rep)),
        Arc::new(StaticJudge(LlmJudgeOutput {
            metrics: BTreeMap::from([("quality".to_owned(), 1.0)]),
            artifacts: BTreeMap::from([("secret".to_owned(), "hidden".to_owned())]),
        })),
        0.1,
        vec![],
        ".py",
        false,
    );
    let out2 = ev_no_art
        .evaluate(&prop, &sb, EvalTier::Full)
        .await
        .expect("blend no art");
    assert!((out2.primary_score.unwrap() - (0.5 * 0.7 + 1.0 * 0.3)).abs() < 1e-12);
    assert!(out2.evidence.artifacts.is_empty());
    assert!(out2.measurements.artifacts.is_empty());
}

#[test]
fn strip_python_comments_handles_docstrings_comments_and_expr_strings() {
    let src = concat!(
        "\"\"\"Module docstring.\"\"\"\n",
        "def f(x):  # header comment\n",
        "    \"\"\"Function docstring.\"\"\"\n",
        "    msg = \"keep # hash\"  # inline comment\n",
        "    multi = \"\"\"\n",
        "    # not a comment\n",
        "    \"\"\"\n",
        "    if x:\n",
        "        'only docstring'\n",
        "    # standalone indented\n",
        "    s = f\"val={msg} # ok\"\n",
        "    return msg + s\n",
    );
    let stripped = strip_python_comments(src);
    assert!(!stripped.contains("Module docstring"));
    assert!(!stripped.contains("Function docstring"));
    assert!(!stripped.contains("header comment"));
    assert!(!stripped.contains("inline comment"));
    assert!(!stripped.contains("only docstring"));
    assert!(!stripped.contains("standalone indented"));
    assert!(stripped.contains("    \"\"\n"));
    assert!(stripped.contains("        \"\"\n"));
    assert!(stripped.contains("\"keep # hash\""));
    assert!(stripped.contains("# not a comment"));
    assert!(stripped.contains("f\"val={msg} # ok\""));
    assert!(!stripped.contains("  \n"));

    // Unterminated string returns original source unchanged.
    let broken = "x = \"unterminated\n";
    assert_eq!(strip_python_comments(broken), broken);
}

#[test]
fn parse_and_aggregate_judge_responses_respect_bounds_and_weights() {
    assert!(parse_judge_json_response("not json at all", Some((0.0, 1.0))).is_none());
    assert!(parse_judge_json_response("[1, 2, 3]", None).is_none());

    let fenced = "Here is my review:\n```json\n{\"a\": 0.8, \"b\": 1.5, \"flag\": true, \"note\": \"ok\"}\n```\nDone.";
    let (m, a) = parse_judge_json_response(fenced, Some((0.0, 1.0))).expect("parsed fenced");
    assert_eq!(m.get("a"), Some(&0.8));
    assert!(!m.contains_key("b"));
    assert_eq!(a.get("flag").map(String::as_str), Some("true"));
    assert_eq!(a.get("note").map(String::as_str), Some("ok"));

    let fallback = "prefix {\"a\": 0.4, \"c\": 0.9, \"note\": \"second\"} suffix";
    let agg = aggregate_judge_responses(
        &[
            (0.0, Some("{\"a\": 0.0, \"note\": \"ignored\"}")),
            (1.0, Some("bad")),
            (1.0, Some(fenced)),
            (3.0, Some(fallback)),
            (1.0, None),
        ],
        Some((0.0, 1.0)),
    );
    // "a" reported by judge 1 (w=1, v=0.8) and judge 2 (w=3, v=0.4).
    assert!((agg.metrics["a"] - ((0.8 * 1.0 + 0.4 * 3.0) / 4.0)).abs() < 1e-12);
    // "c" reported ONLY by judge 2 -> normalized by w=3 only!
    assert!((agg.metrics["c"] - 0.9).abs() < 1e-12);
    assert!(!agg.metrics.contains_key("b"));
    assert_eq!(
        agg.artifacts.get("note").map(String::as_str),
        Some("second")
    );
    assert_eq!(agg.artifacts.get("flag").map(String::as_str), Some("true"));
}

#[test]
fn openevolve_yaml_full_inheritance_models_bins_lexicase_and_template_dir() {
    let tmp = TempDir::new("yaml");
    let tpl_dir = tmp.0.join("templates");
    fs::create_dir_all(&tpl_dir).unwrap();
    let yaml_path = tmp.0.join("config.yaml");
    fs::write(
        &yaml_path,
        r#"
max_iterations: 40
file_suffix: ".rs"
target_score: 0.95
convergence_threshold: 0.005
early_stopping_metric: "accuracy"
early_stopping_patience: 7
max_total_tokens: 50000
diff_based_evolution: false
full_rewrite_probability: 0.25
enforce_evolve_blocks: true
max_code_length: 12345
llm:
  provider: "openai"
  api_base: "https://example.invalid/v1"
  api_key: "${MY_TEST_API_KEY}"
  api_type: "responses"
  temperature: 0.35
  top_p: 0.85
  max_tokens: 2048
  timeout: 45
  retries: 5
  reasoning_effort: "high"
  max_budget_usd: 1.5
  primary_model: "model-a"
  primary_model_weight: 0.8
  secondary_model: "model-b"
  secondary_model_weight: 0.2
prompt:
  template_dir: "templates"
  evaluator_system_message: "Judge carefully"
  include_artifacts: false
  max_artifact_bytes: 4096
  artifact_security_filter: false
  num_inspirations: 4
  num_previous_attempts: 6
database:
  feature_dimensions: ["complexity", "latency"]
  feature_bins:
    complexity: 8
    latency: 5
  embedding_model: "text-embedding-3-small"
  similarity_threshold: 0.92
  lexicase_selection:
    enabled: true
    cases:
      - metric: "case_1"
        direction: "max"
      - "case_2"
evaluator:
  timeout: 90
  memory_limit_mb: 512
  llm_feedback_weight: 0.3
  llm_score_bounds: [0.0, 10.0]
  llm_feedback_strip_comments: true
  enable_artifacts: false
  python_bin: "/opt/venv/bin/python"
  evaluator_args:
    mode: "strict"
    iters: 3
"#,
    )
    .unwrap();

    let cfg = EvolutionConfig::from_openevolve_yaml_file(&yaml_path).expect("parse yaml");
    assert_eq!(cfg.file_suffix.as_deref(), Some(".rs"));
    assert_eq!(cfg.target_score, Some(0.95));
    assert!((cfg.convergence_threshold - 0.005).abs() < 1e-12);
    assert_eq!(cfg.early_stopping_metric, "accuracy");
    assert_eq!(cfg.early_stopping_patience, Some(7));
    assert_eq!(cfg.max_total_tokens, Some(50_000));
    assert!(!cfg.prompt.diff_based_evolution);
    assert!((cfg.prompt.full_rewrite_probability - 0.25).abs() < 1e-12);
    assert!(cfg.scope.enforce_evolve_blocks);
    assert_eq!(cfg.prompt.max_code_length, 12345);
    assert_eq!(
        cfg.prompt.evaluator_system_message.as_deref(),
        Some("Judge carefully")
    );
    assert!(!cfg.prompt.include_artifacts);
    assert_eq!(cfg.prompt.max_artifact_bytes, 4096);
    assert!(!cfg.prompt.artifact_security_filter);
    assert_eq!(cfg.prompt.num_inspirations, Some(4));
    assert_eq!(cfg.prompt.num_previous_attempts, 6);
    assert_eq!(
        cfg.prompt.template_dir.as_ref().unwrap(),
        &fs::canonicalize(&tpl_dir).unwrap()
    );

    assert_eq!(cfg.llm.models.len(), 2);
    assert_eq!(cfg.llm.evaluator_models, cfg.llm.models);
    let m0 = &cfg.llm.models[0];
    assert_eq!(m0.name, "model-a");
    assert!((m0.weight - 0.8).abs() < 1e-12);
    assert_eq!(m0.provider.as_deref(), Some("openai"));
    assert_eq!(m0.api_base.as_deref(), Some("https://example.invalid/v1"));
    assert_eq!(m0.api_key_env.as_deref(), Some("MY_TEST_API_KEY"));
    assert_eq!(m0.api_type.as_deref(), Some("responses"));
    assert_eq!(m0.temperature, Some(0.35));
    assert_eq!(m0.top_p, Some(0.85));
    assert_eq!(m0.max_tokens, Some(2048));
    assert_eq!(m0.timeout_secs, Some(45));
    assert_eq!(m0.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(m0.max_budget_usd, Some(1.5));

    assert_eq!(cfg.database.feature_bins, 8);
    assert_eq!(cfg.database.feature_bins_per_dim.get("latency"), Some(&5));
    assert_eq!(
        cfg.database.embedding_model.as_deref(),
        Some("text-embedding-3-small")
    );
    assert_eq!(cfg.database.similarity_threshold, Some(0.92));
    assert_eq!(cfg.database.parent_strategy.as_deref(), Some("lexicase"));
    assert_eq!(cfg.database.lexicase_cases, vec!["case_1", "case_2"]);

    assert_eq!(cfg.evaluator.timeout_secs, 90);
    assert_eq!(cfg.evaluator.memory_limit_mb, Some(512));
    assert!((cfg.evaluator.llm_feedback_weight - 0.3).abs() < 1e-12);
    assert_eq!(cfg.evaluator.llm_score_bounds, Some([0.0, 10.0]));
    assert!(cfg.evaluator.llm_feedback_strip_comments);
    assert!(!cfg.evaluator.enable_artifacts);
    assert_eq!(
        cfg.evaluator.python_bin.as_deref(),
        Some("/opt/venv/bin/python")
    );
    assert_eq!(
        cfg.evaluator.evaluator_args.get("mode"),
        Some(&serde_json::json!("strict"))
    );

    // Uniform int FeatureBinsSpec + explicit disabled lexicase + diff_based_evolution=false profile flip.
    let spec: FeatureBinsSpec = serde_yaml_ng::from_str("6").unwrap();
    assert_eq!(spec.default_bins(), 6);
    assert!(spec.per_dim().is_none());
    let yaml_disabled = EvolutionConfig::from_openevolve_yaml_str(
        "database:\n  feature_bins: 6\n  lexicase_selection:\n    enabled: false\n    cases: [a]\n",
    )
    .unwrap();
    assert_eq!(yaml_disabled.database.feature_bins, 6);
    assert!(yaml_disabled.database.parent_strategy.is_none());
    let prof = preset_profile(Preset::Adaptive, &cfg);
    assert_eq!(prof.default_op, VariationOpKind::FullRewrite);

    // Invalid llm_score_bounds rejected.
    assert!(
        EvolutionConfig::from_openevolve_yaml_str("evaluator:\n  llm_score_bounds: [5.0, 1.0]\n")
            .is_err()
    );
}

#[tokio::test]
async fn python_bridge_cascade_error_zero_args_retry_fast_tier_and_shim() {
    let tmp = TempDir::new("bridge");
    let eval_py = tmp.0.join("eval.py");
    let counter_file = tmp.0.join("attempts.txt");
    fs::write(
        &eval_py,
        r#"import os
from openevolve.evaluation_result import EvaluationResult
def evaluate_stage1(path, scale=1.0, ignored_kw=None):
    code = open(path).read()
    r = EvaluationResult(metrics={"combined_score": 0.8 * scale}, artifacts={"s1": "ok"})
    assert "artifacts" not in r.to_dict()
    assert r.has_artifacts() and r.get_artifact_keys() == ["s1"]
    assert r.get_artifact_size("s1") == 2 and r.get_total_artifact_size() == 2
    if "S1_ERR_ZERO" in code:
        return EvaluationResult(metrics={"error": 0.0})
    if "CHECK_ENV_OFF" in code:
        assert os.environ.get("ENABLE_ARTIFACTS") == "false"
    return r
def evaluate_stage2(path, **kwargs):
    code = open(path).read()
    if "S2_ERR_ZERO" in code:
        return EvaluationResult(metrics={"error": 0.0})
    if "FLAKY:" in code:
        cf = code.split("FLAKY:")[1].splitlines()[0].strip()
        n = int(open(cf).read()) if os.path.exists(cf) else 0
        open(cf, "w").write(str(n + 1))
        if n == 0:
            raise RuntimeError("transient glitch")
        return EvaluationResult(metrics={"combined_score": 1.25}, artifacts={"attempt": str(n + 1)})
    return EvaluationResult(metrics={"combined_score": 1.0 + kwargs.get("bonus", 0.0)}, artifacts={"s2": "ran"})
"#,
    )
    .unwrap();

    let args = BTreeMap::from([
        ("scale".to_owned(), serde_json::json!(1.0)),
        ("bonus".to_owned(), serde_json::json!(0.5)),
        ("unknown_arg".to_owned(), serde_json::json!(42)),
    ]);
    let bridge = PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10))
        .with_cascade(true, vec![0.5])
        .with_evaluator_args(args)
        .with_max_retries(1);

    // {"error": 0.0} alone must be treated as failure.
    let err0 = bridge
        .evaluate_code(
            CandidateId::new(),
            "# S1_ERR_ZERO\n",
            Some(&tmp.0),
            EvalTier::Full,
        )
        .await
        .unwrap();
    assert_eq!(err0.status, EvalStatus::Failed);

    // Non-raising Stage 2 {"error": 0.0} must overwrite stale Stage-1 combined_score=0.8.
    let s2_err0 = bridge
        .evaluate_code(
            CandidateId::new(),
            "# S2_ERR_ZERO\n",
            Some(&tmp.0),
            EvalTier::Full,
        )
        .await
        .unwrap();
    assert_eq!(s2_err0.status, EvalStatus::Failed);
    assert_eq!(s2_err0.primary_score, Some(0.0));
    assert_eq!(
        s2_err0
            .evidence
            .artifacts
            .get("cascade_stopped_at")
            .map(String::as_str),
        Some("evaluate_stage2")
    );

    // EvalTier::Fast stops after Stage 1.
    let fast = bridge
        .evaluate_code(CandidateId::new(), "# ok\n", Some(&tmp.0), EvalTier::Fast)
        .await
        .unwrap();
    assert_eq!(fast.status, EvalStatus::Passed);
    assert_eq!(fast.primary_score, Some(0.8));
    assert!(!fast.evidence.artifacts.contains_key("s2"));

    // EvalTier::Full runs Stage 2 with **kwargs bonus=0.5.
    let full = bridge
        .evaluate_code(CandidateId::new(), "# ok\n", Some(&tmp.0), EvalTier::Full)
        .await
        .unwrap();
    assert_eq!(full.status, EvalStatus::Passed);
    assert_eq!(full.primary_score, Some(1.5));

    // Empty cascade_thresholds stops after Stage 1 even on Full.
    let no_thr = bridge.clone().with_cascade(true, vec![]);
    let stop_s1 = no_thr
        .evaluate_code(CandidateId::new(), "# ok\n", Some(&tmp.0), EvalTier::Full)
        .await
        .unwrap();
    assert_eq!(stop_s1.status, EvalStatus::Passed);
    assert!(!stop_s1.evidence.artifacts.contains_key("s2"));

    // Retry succeeds on second attempt after transient non-timeout exception.
    let flaky_code = format!("# FLAKY: {}\n", counter_file.display());
    let retried = bridge
        .evaluate_code(
            CandidateId::new(),
            &flaky_code,
            Some(&tmp.0),
            EvalTier::Full,
        )
        .await
        .unwrap();
    assert_eq!(retried.status, EvalStatus::Passed);
    assert_eq!(retried.primary_score, Some(1.25));
    assert_eq!(
        retried
            .evidence
            .artifacts
            .get("attempt")
            .map(String::as_str),
        Some("2")
    );
    assert!(
        !retried
            .evidence
            .artifacts
            .contains_key("cascade_failed_stage")
    );

    // enable_artifacts=false sets ENABLE_ARTIFACTS=false and drops artifacts.
    let no_art = bridge.with_enable_artifacts(false);
    let na_rep = no_art
        .evaluate_code(
            CandidateId::new(),
            "# CHECK_ENV_OFF\n",
            Some(&tmp.0),
            EvalTier::Fast,
        )
        .await
        .unwrap();
    assert_eq!(na_rep.status, EvalStatus::Passed);
    assert!(na_rep.evidence.artifacts.is_empty());
    assert!(na_rep.measurements.artifacts.is_empty());
}

#[tokio::test]
async fn governor_features_max_len_stopping_export_and_local_cmd() {
    let tmp = TempDir::new("gov-oe");
    let mut cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        max_iterations: 20,
        workspace_dir: tmp.0.clone(),
        state_dir: tmp.0.join(".brachis"),
        target_score: Some(2.0),
        early_stopping_patience: Some(2),
        convergence_threshold: 0.05,
        early_stopping_metric: "combined_score".to_owned(),
        ..EvolutionConfig::default()
    };
    cfg.prompt.max_code_length = 40;
    cfg.database.feature_dimensions = vec!["complexity".to_owned(), "custom_dim".to_owned()];
    cfg.database.feature_bins_per_dim = BTreeMap::from([("custom_dim".to_owned(), 4)]);
    cfg.database.archive_size = 16;

    let mut gov = Governor::init_run(cfg.clone()).await.unwrap();
    assert_eq!(
        gov.archive()
            .map_elites()
            .as_ref()
            .unwrap()
            .bins_per_dim()
            .get("custom_dim"),
        Some(&4)
    );

    // Pre-gate rejects oversized proposal.
    let too_long = mk_proposal(0, None, &"x".repeat(41));
    let rej_res = gov.evaluate_and_commit(too_long, None).await.unwrap();
    assert!(matches!(rej_res.pre_gate, PreGateVerdict::Reject { .. }));

    // Program.features populated on commit and exported best files written.
    let p1 = mk_proposal(0, None, "def a(): return 1\n");
    let r1 = mk_report(
        p1.id,
        EvalStatus::Passed,
        Some(1.0),
        BTreeMap::from([
            ("combined_score".to_owned(), 1.0),
            ("custom_dim".to_owned(), 3.5),
        ]),
    );
    let c1 = gov.evaluate_and_commit(p1.clone(), Some(r1)).await.unwrap();
    let stored = gov.archive().get(c1.candidate_id).unwrap();
    // D3 decouples structural `complexity` (2 * 1 def = 2.0) from raw byte length (`main_kb`/`code_bytes`).
    assert_eq!(stored.features.get("complexity"), Some(&2.0));
    assert_eq!(stored.features.get("custom_dim"), Some(&3.5));

    // target_score halts immediately once accepted score >= target_score.
    let p2 = mk_proposal(0, Some(p1.id), "def b(): return 2\n");
    let r2 = mk_report(
        p2.id,
        EvalStatus::Passed,
        Some(2.1),
        BTreeMap::from([
            ("combined_score".to_owned(), 2.1),
            ("custom_dim".to_owned(), 4.0),
        ]),
    );
    let _ = gov.evaluate_and_commit(p2, Some(r2)).await.unwrap();
    assert!(gov.hard_stops().halted);
    assert!(
        gov.hard_stops()
            .halt_reason
            .as_deref()
            .unwrap()
            .starts_with("target_score reached")
    );

    // Export best program & info JSON.
    let out_dir = tmp.0.join("export");
    gov.export_best_files(&out_dir).unwrap();
    let best_code = fs::read_to_string(out_dir.join("best/best_program.py")).unwrap();
    assert_eq!(best_code, "def b(): return 2\n");
    let info: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out_dir.join("best/best_program_info.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(info["metrics"]["combined_score"], 2.1);
    assert_eq!(info["features"]["custom_dim"], 4.0);

    // Plateau early stopping skips failed evals!
    let mut pcfg = EvolutionConfig {
        preset: Preset::Adaptive,
        max_iterations: 20,
        workspace_dir: tmp.0.clone(),
        state_dir: tmp.0.join(".brachis-plateau"),
        early_stopping_patience: Some(2),
        convergence_threshold: 0.1,
        ..EvolutionConfig::default()
    };
    pcfg.database.feature_dimensions = vec!["complexity".to_owned()];
    let mut pgov = Governor::init_run(pcfg).await.unwrap();
    let a = mk_proposal(0, None, "def p1(): return 1\n");
    pgov.evaluate_and_commit(
        a.clone(),
        Some(mk_report(
            a.id,
            EvalStatus::Passed,
            Some(1.0),
            BTreeMap::from([("combined_score".to_owned(), 1.0)]),
        )),
    )
    .await
    .unwrap();
    // Failed eval must NOT advance plateau stagnation.
    let bad = mk_proposal(0, Some(a.id), "def bad(): pass\n");
    pgov.evaluate_and_commit(
        bad.clone(),
        Some(mk_report(
            bad.id,
            EvalStatus::Failed,
            None,
            BTreeMap::from([("error".to_owned(), 0.0)]),
        )),
    )
    .await
    .unwrap();
    assert_eq!(pgov.hard_stops().stagnation_steps, 0);
    assert!(!pgov.hard_stops().halted);
    // Two sub-threshold improvements trigger plateau halt.
    let b = mk_proposal(0, Some(a.id), "def p2(): return 2\n");
    pgov.evaluate_and_commit(
        b.clone(),
        Some(mk_report(
            b.id,
            EvalStatus::Passed,
            Some(1.05),
            BTreeMap::from([("combined_score".to_owned(), 1.05)]),
        )),
    )
    .await
    .unwrap();
    assert_eq!(pgov.hard_stops().stagnation_steps, 1);
    assert!(!pgov.hard_stops().halted);
    let c = mk_proposal(0, Some(b.id), "def p3(): return 3\n");
    pgov.evaluate_and_commit(
        c.clone(),
        Some(mk_report(
            c.id,
            EvalStatus::Passed,
            Some(1.09),
            BTreeMap::from([("combined_score".to_owned(), 1.09)]),
        )),
    )
    .await
    .unwrap();
    assert!(pgov.hard_stops().halted);
    assert!(
        pgov.hard_stops()
            .halt_reason
            .as_deref()
            .unwrap()
            .contains("early_stopping_patience")
    );

    // SandboxMode::Local with command wires JsonProtocolEvaluator automatically.
    let mut cmd_cfg = EvolutionConfig {
        workspace_dir: tmp.0.clone(),
        state_dir: tmp.0.join(".brachis-cmd"),
        ..EvolutionConfig::default()
    };
    cmd_cfg.evaluator.sandbox_mode = SandboxMode::Local;
    cmd_cfg.evaluator.command = Some("python3 -c 'import sys,json; json.load(sys.stdin); print(json.dumps({\"primary_score\":0.77,\"metrics\":{\"combined_score\":0.77}}))'".to_owned());
    let cmd_gov = Governor::init_run(cmd_cfg).await.unwrap();
    assert!(cmd_gov.evaluator().is_some());
}

#[test]
fn elite_selection_ratio_limits_three_way_exploitation_pool() {
    let db = DatabaseConfig {
        num_islands: 1,
        feature_dimensions: vec!["complexity".to_owned()],
        archive_size: 20,
        population_size: 50,
        ..DatabaseConfig::default()
    };
    let mut arch = MapElitesArchive::from_config(&db);
    let mut top_ids = Vec::new();
    for i in 0..10 {
        let code = format!("def fn_{i}(): return {i}\n");
        let prog = Program {
            id: CandidateId::new(),
            run_id: RunId::from_slug("r"),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            generation: 0,
            iteration_found: 0,
            code_hash: brachis_core::code::code_sha256(&code),
            code,
            language: "python".to_owned(),
            git_oid: None,
            metrics: BTreeMap::from([("combined_score".to_owned(), (10 - i) as f64)]),
            features: BTreeMap::new(),
            eval_report: None,
            variation_op: None,
            migrant: false,
            offspring_count: 0,
            candidate_files: BTreeMap::new(),
            entrypoint_path: None,
            paradigm: None,
            search_mode: None,
            branch_index: None,
            acceptance: brachis_core::AcceptanceState::Pending,
            tokens_used: None,
            changes_description: None,
            tpe_params: None,
            migrated_from_island: None,
            migration_reason: None,
            metadata: BTreeMap::new(),
            created_at: Utc::now(),
        };
        if i < 2 {
            top_ids.push(prog.id);
        }
        arch.admit(prog).unwrap();
    }
    // 10 items * 0.2 = 2 -> exploitation picks strictly from the top 2.
    let mut sel = UnifiedParentSelector::new(
        ParentStrategyKind::ThreeWayRatio {
            exploration_ratio: 0.0,
            exploitation_ratio: 1.0,
        },
        vec!["complexity".to_owned()],
        VariationOpKind::Diff,
        0,
        7,
    )
    .with_elite_selection_ratio(0.2);
    let sig = AdaptiveSignal::default();
    for _ in 0..30 {
        let plan = sel.select(&arch, IslandId::new(0), &sig).unwrap();
        assert!(top_ids.contains(&plan.parent_id.unwrap()));
    }
}

struct BarrierEval {
    barrier: Arc<Barrier>,
    active: Arc<AtomicUsize>,
    max_active: Arc<AtomicUsize>,
}
#[async_trait]
impl EvalPipeline for BarrierEval {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        _sandbox: &SandboxHandle,
        _tier: EvalTier,
    ) -> Result<EvalReport> {
        let cur = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_active.fetch_max(cur, Ordering::SeqCst);
        let _ = tokio::time::timeout(Duration::from_secs(2), self.barrier.wait()).await;
        self.active.fetch_sub(1, Ordering::SeqCst);
        Ok(mk_report(
            proposal.id,
            EvalStatus::Passed,
            Some(1.0),
            BTreeMap::from([("combined_score".to_owned(), 1.0)]),
        ))
    }
}

#[tokio::test]
async fn engine_handle_evaluates_concurrently_without_holding_lock() {
    let tmp = TempDir::new("parallel");
    let cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        max_iterations: 10,
        workspace_dir: tmp.0.clone(),
        state_dir: tmp.0.join(".brachis"),
        ..EvolutionConfig::default()
    };
    let handle = EngineHandle::init_run(cfg).await.unwrap();
    let max_active = Arc::new(AtomicUsize::new(0));
    let ev = Arc::new(BarrierEval {
        barrier: Arc::new(Barrier::new(2)),
        active: Arc::new(AtomicUsize::new(0)),
        max_active: Arc::clone(&max_active),
    });
    handle.set_evaluator(ev).await;

    let h1 = handle.clone();
    let h2 = handle.clone();
    let t1 = tokio::spawn(async move {
        h1.evaluate_and_commit(mk_proposal(0, None, "def x(): return 1\n"), None)
            .await
    });
    let t2 = tokio::spawn(async move {
        h2.evaluate_and_commit(mk_proposal(0, None, "def y(): return 2\n"), None)
            .await
    });
    let (r1, r2) = tokio::join!(t1, t2);
    assert!(r1.unwrap().is_ok());
    assert!(r2.unwrap().is_ok());
    assert_eq!(
        max_active.load(Ordering::SeqCst),
        2,
        "both evals must overlap concurrently"
    );

    let out_dir = tmp.0.join("best-export");
    handle.export_best_files(&out_dir).await.unwrap();
    assert!(out_dir.join("best/best_program.py").is_file());
    assert!(out_dir.join("best/best_program_info.json").is_file());
}

#[test]
fn map_elites_builtin_size_dimensions_and_pick_inspirations_fallback() {
    let db = DatabaseConfig {
        num_islands: 2,
        feature_dimensions: vec![
            "code_bytes".to_owned(),
            "code_kb".to_owned(),
            "main_kb".to_owned(),
            "file_count".to_owned(),
        ],
        archive_size: 16,
        population_size: 50,
        ..DatabaseConfig::default()
    };
    let mut arch = MapElitesArchive::from_config(&db);
    let helper = "y = 2\n".repeat(100);
    let main = "x = 1\n".repeat(50);
    let expected_bytes = (helper.len() + main.len()) as f64;
    let expected_main_kb = main.len() as f64 / 1024.0;
    let p0 = Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("sz"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 1,
        code: main.clone(),
        language: "python".to_owned(),
        code_hash: brachis_core::code::code_sha256(&main),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".to_owned(), 1.0)]),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: None,
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::from([
            ("main.py".to_owned(), main.clone()),
            ("helper.py".to_owned(), helper),
        ]),
        entrypoint_path: Some("main.py".to_owned()),
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: brachis_core::AcceptanceState::Pending,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    };
    let feats = arch.resolve_features(&p0);
    assert_eq!(feats.get("code_bytes"), Some(&expected_bytes));
    assert!((feats["code_kb"] - expected_bytes / 1024.0).abs() < 1e-12);
    assert!((feats["main_kb"] - expected_main_kb).abs() < 1e-12);
    assert_eq!(feats.get("file_count"), Some(&2.0));
    let p0_id = p0.id;
    arch.admit(p0).unwrap();

    // Island 1 has only 1 candidate; pick_inspirations must fall back to Global and exclude parent.
    let p1 = Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("sz"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(1),
        generation: 0,
        iteration_found: 2,
        code: "def solo(): return 42\n".to_owned(),
        language: "python".to_owned(),
        code_hash: brachis_core::code::code_sha256("def solo(): return 42\n"),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".to_owned(), 2.0)]),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: None,
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: brachis_core::AcceptanceState::Pending,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    };
    let p1_id = p1.id;
    arch.admit(p1).unwrap();

    let mut sel = UnifiedParentSelector::new(
        ParentStrategyKind::ThreeWayRatio {
            exploration_ratio: 0.0,
            exploitation_ratio: 1.0,
        },
        db.feature_dimensions.clone(),
        VariationOpKind::Diff,
        2,
        13,
    );
    let plan = sel
        .select(&arch, IslandId::new(1), &AdaptiveSignal::default())
        .unwrap();
    assert_eq!(plan.parent_id, Some(p1_id));
    assert_eq!(
        plan.inspirations,
        vec![p0_id],
        "expected Global fallback inspiration deduplicated against parent"
    );
}

#[tokio::test]
async fn sqlite_legacy_migration_non_accepted_query_payload_and_export_multifile() {
    use brachis_core::model::{ParadigmAttempt, ParadigmStatus, SearchMode};
    use brachis_core::storage::blobs::EXTERNALIZE_THRESHOLD_BYTES;
    use brachis_core::storage::sqlite::{CandidateQuery, SqliteStore};

    // 1. Legacy SQLite DB (missing accepted, candidate_payload_*, and paradigm_ledger) migrates idempotently.
    let tmp = TempDir::new("legacy-db");
    let db_path = tmp.0.join("brachis.db");
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE runs (id TEXT PRIMARY KEY, name TEXT, preset TEXT NOT NULL, status TEXT NOT NULL, config_json TEXT NOT NULL, workspace_dir TEXT NOT NULL, baseline_score REAL, best_score REAL, best_candidate_id TEXT, iteration INTEGER NOT NULL DEFAULT 0, max_iterations INTEGER NOT NULL, total_evaluations INTEGER NOT NULL DEFAULT 0, accepted_count INTEGER NOT NULL DEFAULT 0, rejected_count INTEGER NOT NULL DEFAULT 0, stagnation_steps INTEGER NOT NULL DEFAULT 0, total_cost_usd REAL NOT NULL DEFAULT 0.0, git_accepted_oid TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
             CREATE TABLE candidates (id TEXT PRIMARY KEY, run_id TEXT NOT NULL, parent_id TEXT, secondary_parents_json TEXT NOT NULL DEFAULT '[]', island_id INTEGER NOT NULL, generation INTEGER NOT NULL DEFAULT 0, iteration_found INTEGER NOT NULL DEFAULT 0, code TEXT, code_blob_hash TEXT, language TEXT NOT NULL, code_hash TEXT NOT NULL, git_oid TEXT, primary_score REAL, metrics_json TEXT NOT NULL DEFAULT '{}', features_json TEXT NOT NULL DEFAULT '{}', eval_report_json TEXT, variation_op TEXT, status TEXT NOT NULL DEFAULT 'pending', migrant INTEGER NOT NULL DEFAULT 0, offspring_count INTEGER NOT NULL DEFAULT 0, metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL);"
        ).unwrap();
    }
    let _migrated = SqliteStore::open(&db_path).expect("migrate legacy db");
    let tables = _migrated.table_names().unwrap();
    assert!(tables.iter().any(|t| t == "paradigm_ledger"));

    // 2. Full EngineHandle round-trip: max_code_length == 0 unlimited, >64KB candidate_files payload blob,
    //    include_non_accepted + order_by_recent, export_best_files multi-file & traversal rejection.
    let mut cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: tmp.0.clone(),
        state_dir: tmp.0.join("state"),
        ..EvolutionConfig::default()
    };
    cfg.prompt.max_code_length = 0; // unlimited
    let handle = EngineHandle::init_run(cfg.clone()).await.unwrap();

    let big_helper = "# helper\n".repeat((EXTERNALIZE_THRESHOLD_BYTES / 9) + 64);
    let mut p_win = mk_proposal(0, None, "def main(): return 1\n");
    p_win.candidate_files = BTreeMap::from([
        ("main.py".to_owned(), "def main(): return 1\n".to_owned()),
        ("pkg/helper.py".to_owned(), big_helper.clone()),
    ]);
    p_win.entrypoint_path = Some("main.py".to_owned());
    p_win.paradigm = Some("divide_and_conquer".to_owned());
    p_win.search_mode = Some(SearchMode::StructuralRefactor);
    let mut r_win = mk_report(
        p_win.id,
        EvalStatus::Passed,
        Some(5.0),
        BTreeMap::from([("combined_score".to_owned(), 5.0)]),
    );
    r_win.measurements.phase_breakdown_ms = BTreeMap::from([
        ("solve_ms".to_owned(), 80.0),
        ("compile_load_ms".to_owned(), 20.0),
    ]);
    r_win.measurements.compile_tax_ms = Some(20.0);
    let win_res = handle
        .evaluate_and_commit(p_win.clone(), Some(r_win))
        .await
        .unwrap();
    assert!(
        matches!(win_res.pre_gate, PreGateVerdict::Pass),
        "max_code_length=0 must allow >20KB payload"
    );

    // Gate-rejected passing candidate (score < best) must appear under include_non_accepted.
    let p_worse = mk_proposal(0, Some(p_win.id), "def worse(): return 0\n");
    let r_worse = mk_report(
        p_worse.id,
        EvalStatus::Passed,
        Some(1.0),
        BTreeMap::from([("combined_score".to_owned(), 1.0)]),
    );
    let _ = handle
        .evaluate_and_commit(p_worse.clone(), Some(r_worse))
        .await
        .unwrap();

    // Failed candidate recorded most recently.
    let p_fail = mk_proposal(0, Some(p_win.id), "def fail(): raise ValueError()\n");
    let r_fail = mk_report(
        p_fail.id,
        EvalStatus::Failed,
        None,
        BTreeMap::from([("error".to_owned(), 0.0)]),
    );
    let _ = handle
        .evaluate_and_commit(p_fail.clone(), Some(r_fail))
        .await
        .unwrap();

    let non_acc = handle
        .search_archive(CandidateQuery {
            acceptance: brachis_core::storage::CandidateAcceptanceFilter::NonAcceptedOnly,
            order_by_recent: true,
            limit: 10,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        non_acc.len(),
        2,
        "expected gate-rejected and failed candidates"
    );
    assert_eq!(
        non_acc[0].id, p_fail.id,
        "order_by_recent must place newest candidate first"
    );
    assert_eq!(non_acc[1].id, p_worse.id);

    // Reload from disk and verify full multi-file payload (externalized blob + metadata + breakdown) survives.
    let reopened = EngineHandle::open_run(&cfg.state_dir, handle.run_id().clone())
        .await
        .unwrap();
    let loaded = reopened
        .inspect_program(p_win.id)
        .await
        .unwrap()
        .expect("loaded program");
    assert_eq!(
        loaded.candidate_files.get("pkg/helper.py"),
        Some(&big_helper)
    );
    assert_eq!(loaded.entrypoint_path.as_deref(), Some("main.py"));
    assert_eq!(loaded.paradigm.as_deref(), Some("divide_and_conquer"));
    assert_eq!(loaded.search_mode, Some(SearchMode::StructuralRefactor));
    assert_eq!(
        loaded.eval_report.unwrap().measurements.compile_tax_ms,
        Some(20.0)
    );
    assert!(loaded.metrics["code_bytes"] > EXTERNALIZE_THRESHOLD_BYTES as f64);
    assert_eq!(loaded.metrics["file_count"], 2.0);

    // Multi-file export preserves nested relative paths.
    let out_dir = tmp.0.join("exported");
    reopened.export_best_files(&out_dir).await.unwrap();
    assert!(out_dir.join("best/main.py").is_file());
    assert!(out_dir.join("best/pkg/helper.py").is_file());

    // Record dead end + paradigm attempt.
    reopened
        .record_paradigm_attempt(ParadigmAttempt {
            id: "pa-1".to_owned(),
            run_id: reopened.run_id().to_string(),
            paradigm: "naive_dp".to_owned(),
            search_mode: Some(SearchMode::ArchitecturalPivot),
            hypothesis: "memoize everything".to_owned(),
            candidate_id: Some(p_fail.id.to_string()),
            status: ParadigmStatus::Refuted,
            baseline_score: Some(5.0),
            achieved_score: Some(1.0),
            bottleneck_delta: None,
            failure_reason: Some("O(n^2) memory blowup".to_owned()),
            evidence_summary: None,
            created_at: Utc::now(),
        })
        .await
        .unwrap();
    assert_eq!(reopened.list_dead_ends(5).await.unwrap().len(), 1);
}

#[tokio::test]
async fn governor_engine_handle_methods_tpe_mcts_and_handoff_brief() {
    use brachis_core::governor::MAX_HANDOFF_BRIEF_BYTES;
    use brachis_core::model::{ParadigmAttempt, ParadigmStatus, SearchMode};
    use brachis_core::tuner::TunerAlgorithm;

    let tmp = TempDir::new("engine-handle");
    let cfg = EvolutionConfig {
        preset: Preset::Breakthrough,
        workspace_dir: tmp.0.clone(),
        state_dir: tmp.0.join("state"),
        ..EvolutionConfig::default()
    };
    let handle = EngineHandle::init_run(cfg).await.unwrap();
    assert!(handle.is_mcts_active().await);
    assert!(handle.island_count().await >= 1);
    handle.set_pivot_cadence(4).await;
    handle.set_max_code_length(0).await;

    let ticket = handle
        .next_task_for_island(Some(IslandId::new(0)))
        .await
        .unwrap();
    assert_eq!(ticket.island_id, IslandId::new(0));
    assert_eq!(ticket.search_mode_directive.mode, SearchMode::Diagnose);

    // Record phase breakdown externally and verify Diagnose clears to StructuralRefactor.
    handle
        .record_phase_breakdown(
            BTreeMap::from([
                ("compile_load_ms".to_owned(), 30.0),
                ("solve_ms".to_owned(), 70.0),
            ]),
            Some(30.0),
        )
        .await
        .unwrap();
    let ticket2 = handle
        .next_task_for_island(Some(IslandId::new(0)))
        .await
        .unwrap();
    assert_eq!(
        ticket2.search_mode_directive.mode,
        SearchMode::StructuralRefactor
    );
    assert_eq!(
        ticket2.search_mode_directive.target_bottleneck.as_deref(),
        Some("solve_ms")
    );
    assert!((ticket2.compile_tax_pct.unwrap() - 30.0).abs() < 1e-9);

    // Auto TPE tell via metadata["tpe_trial_id"] + manual tell_tpe_trial.
    let src = "K = 1.0 # EVOLVE-PARAM(k, low=0.0, high=10.0, type=float)\n";
    let (trial, _) = handle
        .tpe_suggest(Some(src), None, TunerAlgorithm::MultivariateTpe)
        .await
        .unwrap();
    let mut p = mk_proposal(0, None, "K = 2.0\n");
    p.metadata.insert(
        "tpe_trial_id".to_owned(),
        serde_json::json!(trial.trial_id.to_string()),
    );
    p.metadata
        .insert("mcts_node_id".to_owned(), serde_json::json!("0"));
    let r = mk_report(
        p.id,
        EvalStatus::Passed,
        Some(4.25),
        BTreeMap::from([("combined_score".to_owned(), 4.25)]),
    );
    let _ = handle.evaluate_and_commit(p, Some(r)).await.unwrap();
    let trials = handle.list_tpe_trials().await.unwrap();
    assert_eq!(
        trials
            .iter()
            .find(|t| t.trial_id == trial.trial_id)
            .unwrap()
            .score,
        Some(4.25)
    );
    assert!(
        handle
            .tell_tpe_trial(&trial.trial_id.to_string(), 9.0)
            .await
            .unwrap()
    );
    assert!(!handle.tell_tpe_trial("999999", 1.0).await.unwrap());

    // Dead-end ledger + brief <= 2560 bytes with Amdahl + Dead-End + SearchMode sections.
    handle
        .record_paradigm_attempt(ParadigmAttempt {
            id: "dead-1".to_owned(),
            run_id: handle.run_id().to_string(),
            paradigm: "regex_parser".to_owned(),
            search_mode: Some(SearchMode::ArchitecturalPivot),
            hypothesis: "replace lexer with regex".to_owned(),
            candidate_id: None,
            status: ParadigmStatus::Refuted,
            baseline_score: Some(4.25),
            achieved_score: Some(2.0),
            bottleneck_delta: None,
            failure_reason: Some("catastrophic backtracking".to_owned()),
            evidence_summary: None,
            created_at: Utc::now(),
        })
        .await
        .unwrap();
    let brief = handle.handoff_brief().await.unwrap();
    assert!(brief.len() <= MAX_HANDOFF_BRIEF_BYTES);
    assert!(brief.contains("## Next SearchMode"));
    assert!(brief.contains("## Amdahl Bottlenecks"));
    assert!(brief.contains("## Refuted Paradigms"));
    assert!(brief.contains("compile_tax_pct"));
}
