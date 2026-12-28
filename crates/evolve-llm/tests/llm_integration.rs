//! Integration tests for `evolve-llm` using in-process Axum mock servers and mock CLI scripts.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use chrono::Utc;
use evolve_core::{
    AcceptanceGate, AdaptiveSignal, AdmitOutcome, ArchiveIndex, CandidateId, DiffReport,
    EvalEvidence, EvalPipeline, EvalReport, EvalStatus, EvalTier, GateDecision, GlobalProgress,
    IntegrityChecks, IslandId, IslandScope, MeasurementTensor, MigrationMove,
    ParentSelector, PopulationDescriptor, PreEvalGate, PreGateVerdict, Program, PromptConfig,
    Proposal, Result, RunId, SandboxHandle, ScopePolicy, SelectionPlan, StrategyEvolver,
    VariationOpKind,
};
use evolve_llm::{
    AnthropicConfig, AnthropicProvider, AutonomousRunner, BudgetGuard, BudgetLimits,
    ClaudeCodeConfig, ClaudeCodeProvider, CodexConfig, CodexMode, CodexProvider, CodexSandboxMode,
    CopilotCliConfig, CopilotCliProvider, EmbeddingProvider, LlmMetaReflector, LlmProvider,
    LlmRequest, LlmStrategyEvolver, LlmVariationOperator, ManualQueueConfig, ManualQueueProvider,
    MetaReflectionMode, NoveltyFilter, OpenAiApiType, OpenAiConfig, OpenAiProvider, PricingTable,
    PromptSampler, RunnerConfig,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::watch;

struct MockServerState {
    chat_calls: AtomicUsize,
    responses_calls: AtomicUsize,
    anthropic_calls: AtomicUsize,
}

async fn spawn_mock_server() -> (String, Arc<MockServerState>) {
    let state = Arc::new(MockServerState {
        chat_calls: AtomicUsize::new(0),
        responses_calls: AtomicUsize::new(0),
        anthropic_calls: AtomicUsize::new(0),
    });
    let app = Router::new()
        .route("/v1/chat/completions", post(handle_openai_chat))
        .route("/v1/responses", post(handle_openai_responses))
        .route("/v1/embeddings", post(handle_openai_embeddings))
        .route("/v1/messages", post(handle_anthropic_messages))
        .with_state(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), state)
}

async fn handle_openai_chat(
    State(state): State<Arc<MockServerState>>,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let n = state.chat_calls.fetch_add(1, Ordering::SeqCst);
    // Simulate a single transient 429 on the very first call when header/prompt asks for it.
    let prompt_str = body.to_string();
    if prompt_str.contains("TRIGGER_429_ONCE") && n == 0 {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": {"message": "rate limited"}})),
        );
    }
    if prompt_str.contains("You are EvoX") {
        return (
            StatusCode::OK,
            Json(json!({
                "model": "gpt-4.1-mini",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "```json\n{\"id\":\"strat-2\",\"name\":\"boosted\",\"version\":1,\"prompt_template\":null,\"operator_weights\":{\"diff\":2.0},\"exploration_coeff\":1.5,\"rhai_script\":null,\"parameters\":{},\"score\":0.9}\n```"
                    }
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40}
            })),
        );
    }
    if prompt_str.to_ascii_lowercase().contains("breakthrough paradigm") {
        return (
            StatusCode::OK,
            Json(json!({
                "model": "gpt-4.1-mini",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "```json\n{\"idea\":\"bitset dp\",\"description\":\"use bitmasks\",\"what_to_optimize\":\"score\",\"cautions\":\"overflow\",\"approach_type\":\"dp\"}\n```"
                    }
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40}
            })),
        );
    }
    if prompt_str.contains("NOVEL or NOT_NOVEL") {
        return (
            StatusCode::OK,
            Json(json!({
                "model": "gpt-4.1-mini",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": "NOVEL: distinct loop order"}
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            })),
        );
    }

    let score_val = n + 1;
    let code = format!(
        "Changes Description\n1. Bump return value to {score_val}.\n\n```python\ndef solve():\n    return {score_val}\n```"
    );
    (
        StatusCode::OK,
        Json(json!({
            "model": body.get("model").and_then(Value::as_str).unwrap_or("gpt-4.1-mini"),
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": code}
            }],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80}
        })),
    )
}

async fn handle_openai_responses(
    State(state): State<Arc<MockServerState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let n = state.responses_calls.fetch_add(1, Ordering::SeqCst);
    Json(json!({
        "model": body.get("model").and_then(Value::as_str).unwrap_or("gpt-5.3-codex"),
        "status": "completed",
        "output_text": format!("responses-ok-{n}"),
        "output": [{
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "checked invariants"}]
        }],
        "usage": {
            "input_tokens": 40,
            "output_tokens": 20,
            "total_tokens": 60,
            "output_tokens_details": {"reasoning_tokens": 8}
        }
    }))
}

async fn handle_openai_embeddings(Json(body): Json<Value>) -> Json<Value> {
    let inputs = body
        .get("input")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let data: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let len = v.as_str().map_or(1.0, |s| s.len() as f64);
            json!({
                "index": i,
                "embedding": [len / 100.0, (i as f64 + 1.0) / 10.0, 0.5]
            })
        })
        .collect();
    Json(json!({
        "data": data,
        "usage": {"prompt_tokens": 12, "total_tokens": 12}
    }))
}

async fn handle_anthropic_messages(
    State(state): State<Arc<MockServerState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    state.anthropic_calls.fetch_add(1, Ordering::SeqCst);
    let has_cache = body
        .get("system")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|b| b.get("cache_control"))
        .is_some();
    let has_thinking = body.get("thinking").is_some();
    Json(json!({
        "model": body.get("model").and_then(Value::as_str).unwrap_or("claude-sonnet-4-6"),
        "stop_reason": "end_turn",
        "content": [
            {"type": "thinking", "thinking": format!("cache={has_cache},think={has_thinking}")},
            {"type": "text", "text": "anthropic-ok"}
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_input_tokens": 40,
            "cache_creation_input_tokens": 10
        }
    }))
}

fn temp_test_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("evolve-llm-test-{label}-{}", uuid::Uuid::now_v7()));
    fs::create_dir_all(&dir).expect("mkdir temp");
    dir
}

fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).expect("write script");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&path).expect("meta").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod");
    }
    path
}

#[tokio::test]
async fn openai_chat_responses_embeddings_and_anthropic_work_against_mock_server() {
    let (base, state) = spawn_mock_server().await;

    // 1. OpenAI Chat + 429 retry
    let mut cfg = OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAi, "gpt-4.1-mini");
    cfg.api_base = format!("{base}/v1");
    cfg.retry_delay_ms = 10;
    cfg.retries = 2;
    let openai = OpenAiProvider::new(cfg).expect("openai");
    let resp = openai
        .generate(&LlmRequest::single_turn(
            "gpt-4.1-mini",
            Some("sys".to_owned()),
            "TRIGGER_429_ONCE please optimize",
        ))
        .await
        .expect("chat ok");
    assert!(resp.text.contains("def solve()"));
    assert!(resp.cost_usd > 0.0);
    assert_eq!(state.chat_calls.load(Ordering::SeqCst), 2);

    // 2. Embeddings
    let vecs = openai
        .embed(&["alpha".to_owned(), "beta longer text".to_owned()])
        .await
        .expect("embed ok");
    assert_eq!(vecs.len(), 2);
    assert_eq!(vecs[0].len(), 3);

    // 3. OpenAI Responses API
    let mut rcfg = OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAiResponses, "gpt-5.3-codex");
    rcfg.api_base = format!("{base}/v1");
    let responses = OpenAiProvider::new(rcfg).expect("responses");
    let rresp = responses
        .generate(&LlmRequest::single_turn("gpt-5.3-codex", Some("sys".to_owned()), "hi"))
        .await
        .expect("responses ok");
    assert_eq!(rresp.text, "responses-ok-0");
    assert_eq!(rresp.thought.as_deref(), Some("checked invariants"));
    assert_eq!(rresp.usage.thinking_tokens, 8);

    // 4. Anthropic native API with prompt caching + extended thinking
    let acfg = AnthropicConfig {
        api_base: base.clone(),
        api_key: Some("test-key".to_owned()),
        default_model: "claude-sonnet-4-6".to_owned(),
        max_tokens: 4096,
        thinking_budget_tokens: Some(1024),
        effort: Some("medium".to_owned()),
        enable_prompt_cache: true,
        pricing: PricingTable::built_in(),
        budget: BudgetGuard::unlimited(),
        ..AnthropicConfig::default()
    };
    let anthropic = AnthropicProvider::new(acfg).expect("anthropic");
    let aresp = anthropic
        .generate(&LlmRequest::single_turn("claude-sonnet-4-6", Some("sys".to_owned()), "hi"))
        .await
        .expect("anthropic ok");
    assert_eq!(aresp.text, "anthropic-ok");
    assert_eq!(aresp.thought.as_deref(), Some("cache=true,think=true"));
    assert_eq!(aresp.usage.cache_read_tokens, 40);
    assert!(aresp.cost_usd > 0.0);

    // 5. MetaReflector (L3) & StrategyEvolver (EvoX)
    let reflector = LlmMetaReflector::new(
        Arc::new(OpenAiProvider::new(OpenAiConfig {
            api_base: format!("{base}/v1"),
            api_type: OpenAiApiType::ChatCompletions,
            ..OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAi, "gpt-4.1-mini")
        }).expect("refl client")),
        "gpt-4.1-mini",
        MetaReflectionMode::AdaEvolveL3,
        3,
    );
    let progress = GlobalProgress {
        run_id: RunId::from_slug("r1"),
        iteration: 10,
        max_iterations: 20,
        total_evaluations: 10,
        accepted_count: 5,
        rejected_count: 5,
        best_score: Some(1.0),
        best_candidate_id: None,
        baseline_score: Some(0.5),
        stagnation_steps: 8,
        total_cost_usd: 0.01,
        islands: Vec::new(),
    };
    let paradigm = reflector.propose_paradigm(&progress, &[]).await.expect("paradigm");
    assert_eq!(paradigm["idea"], "bitset dp");

    let evolver = LlmStrategyEvolver::new(
        Arc::new(OpenAiProvider::new(OpenAiConfig {
            api_base: format!("{base}/v1"),
            ..OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAi, "gpt-4.1-mini")
        }).expect("evo client")),
        "gpt-4.1-mini",
    );
    let evolved = evolver
        .evolve_strategy(
            &evolve_core::StrategyPolicy {
                id: "strat-1".to_owned(),
                name: "base".to_owned(),
                version: 1,
                prompt_template: None,
                operator_weights: BTreeMap::new(),
                exploration_coeff: 1.0,
                rhai_script: None,
                parameters: BTreeMap::new(),
                score: None,
            },
            &evolve_core::WindowMetrics::default(),
            None,
        )
        .await
        .expect("EVO_STRATEGY");
    assert_eq!(evolved.version, 2);
}

#[tokio::test]
async fn mock_headless_clis_and_manual_queue_work() {
    let dir = temp_test_dir("clis");

    // Mock claude stream-json CLI
    let claude_script = write_executable_script(
        &dir,
        "mock-claude.sh",
        r#"#!/bin/sh
cat >/dev/null
printf '%s\n' '{"type":"system","subtype":"init","session_id":"s-1"}'
printf '%s\n' '{"type":"assistant","message":{"content":[{"type":"thinking","thinking":"hmm"},{"type":"text","text":"claude-cli-ok"}]}}'
printf '%s\n' '{"type":"result","is_error":false,"result":"claude-cli-ok","total_cost_usd":0.025,"num_turns":1,"usage":{"input_tokens":15,"output_tokens":7}}'
"#,
    );
    let claude = ClaudeCodeProvider::new(ClaudeCodeConfig {
        binary: claude_script.display().to_string(),
        worktree_dir: Some(dir.clone()),
        allowed_tools: vec!["Read".to_owned()],
        max_turns: Some(2),
        retries: 0,
        ..ClaudeCodeConfig::default()
    });
    let cres = claude
        .generate(&LlmRequest::single_turn("sonnet", Some("sys".to_owned()), "hello"))
        .await
        .expect("claude ok");
    assert_eq!(cres.text, "claude-cli-ok");
    assert!((cres.cost_usd - 0.025).abs() < 1e-9);
    assert_eq!(cres.usage.total_tokens, 22);

    // Mock codex exec --json CLI
    let codex_exec_script = write_executable_script(
        &dir,
        "mock-codex-exec.sh",
        r#"#!/bin/sh
cat >/dev/null
printf '%s\n' '{"type":"item.completed","item":{"type":"agent_message","text":"codex-exec-ok"}}'
printf '%s\n' '{"type":"turn.completed","usage":{"input_tokens":30,"cached_input_tokens":5,"output_tokens":10}}'
"#,
    );
    let codex_exec = CodexProvider::new(CodexConfig {
        binary: codex_exec_script.display().to_string(),
        mode: CodexMode::ExecJson,
        sandbox: CodexSandboxMode::WorkspaceWrite,
        worktree_dir: Some(dir.clone()),
        ..CodexConfig::default()
    });
    let ex_res = codex_exec
        .generate(&LlmRequest::single_turn("gpt-5.3-codex", None, "go"))
        .await
        .expect("codex exec ok");
    assert_eq!(ex_res.text, "codex-exec-ok");
    assert_eq!(ex_res.usage.output_tokens, 10);

    // Mock codex app-server JSON-RPC 2.0 (including approval request)
    let codex_rpc_script = write_executable_script(
        &dir,
        "mock-codex-rpc.py",
        r#"#!/usr/bin/env python3
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    m = msg.get("method")
    mid = msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"serverInfo":{"name":"mock"}}}), flush=True)
    elif m == "thread/start":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"thread":{"id":"thr-9"}}}), flush=True)
    elif m == "turn/start":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","id":900,"method":"item/commandExecution/requestApproval","params":{}}), flush=True)
        ans = json.loads(sys.stdin.readline())
        assert ans["result"]["decision"] == "decline"
        print(json.dumps({"jsonrpc":"2.0","method":"item/completed","params":{"item":{"type":"agentMessage","text":"rpc-ok"}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","method":"turn/completed","params":{"turn":{"status":"completed","usage":{"inputTokens":11,"outputTokens":9}}}}), flush=True)
"#,
    );
    let codex_rpc = CodexProvider::new(CodexConfig {
        binary: codex_rpc_script.display().to_string(),
        mode: CodexMode::AppServer,
        sandbox: CodexSandboxMode::ReadOnly,
        timeout_secs: 10,
        ..CodexConfig::default()
    });
    let rpc_res = codex_rpc
        .generate(&LlmRequest::single_turn("gpt-5.3-codex", None, "rpc test"))
        .await
        .expect("codex rpc ok");
    assert_eq!(rpc_res.text, "rpc-ok");
    assert_eq!(rpc_res.usage.input_tokens, 11);
    codex_rpc.shutdown().await;

    // Mock copilot CLI + credit hard stop
    let copilot_script = write_executable_script(
        &dir,
        "mock-copilot.sh",
        r#"#!/bin/sh
echo "AI credits used: 0.6" >&2
echo "copilot-ok"
"#,
    );
    let copilot_budget = BudgetGuard::new(BudgetLimits {
        max_total_tokens: None,
        max_budget_usd: None,
        max_ai_credits: Some(1.0),
    });
    let copilot = CopilotCliProvider::new(CopilotCliConfig {
        binary: copilot_script.display().to_string(),
        per_call_max_ai_credits: Some(0.6),
        retries: 0,
        budget: copilot_budget,
        ..CopilotCliConfig::default()
    });
    let cop_ok = copilot
        .generate(&LlmRequest::single_turn("auto", None, "hi"))
        .await
        .expect("copilot first call ok");
    assert_eq!(cop_ok.text, "copilot-ok");
    let cop_err = copilot
        .generate(&LlmRequest::single_turn("auto", None, "hi2"))
        .await;
    assert!(cop_err.is_err(), "second call must hit max_ai_credits hard stop");

    // Manual file-queue backend
    let qdir = dir.join("manual_queue");
    let manual = ManualQueueProvider::new(ManualQueueConfig {
        queue_dir: qdir.clone(),
        default_model: "human".to_owned(),
        poll_interval_ms: 20,
        timeout_secs: Some(5),
    })
    .expect("manual");
    let qdir_writer = qdir.clone();
    let responder = tokio::spawn(async move {
        for _ in 0..100 {
            if let Ok(entries) = fs::read_dir(&qdir_writer) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("json")
                        && !p.to_string_lossy().ends_with(".answer.json")
                    {
                        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
                        let ans = qdir_writer.join(format!("{stem}.answer.json"));
                        fs::write(ans, r#"{"answer":"manual-ok"}"#).unwrap();
                        return;
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    });
    let mres = manual
        .generate(&LlmRequest::single_turn("human", None, "please improve"))
        .await
        .expect("manual ok");
    responder.await.expect("responder");
    assert_eq!(mres.text, "manual-ok");

    let _ = fs::remove_dir_all(&dir);
}

#[derive(Default)]
struct MemArchive {
    items: BTreeMap<CandidateId, Program>,
}

impl ArchiveIndex for MemArchive {
    fn admit(&mut self, program: Program) -> Result<AdmitOutcome> {
        let id = program.id;
        let island_id = program.island_id;
        self.items.insert(id, program);
        Ok(AdmitOutcome {
            accepted: true,
            replaced_id: None,
            cell_key: None,
            island_id,
            is_island_best: true,
            is_global_best: true,
            reason: "ok".to_owned(),
        })
    }

    fn get(&self, id: CandidateId) -> Option<&Program> {
        self.items.get(&id)
    }

    fn top_k(&self, _scope: &IslandScope, k: usize) -> Vec<&Program> {
        let mut vals: Vec<&Program> = self.items.values().collect();
        vals.sort_by(|a, b| {
            b.eval_report
                .as_ref()
                .and_then(|r| r.primary_score)
                .unwrap_or(0.0)
                .total_cmp(
                    &a.eval_report
                        .as_ref()
                        .and_then(|r| r.primary_score)
                        .unwrap_or(0.0),
                )
        });
        vals.into_iter().take(k).collect()
    }

    fn populations(&self) -> Vec<PopulationDescriptor> {
        vec![PopulationDescriptor {
            island_id: IslandId::new(0),
            size: self.items.len(),
            generation: 0,
            best_score: self
                .top_k(&IslandScope::Global, 1)
                .first()
                .and_then(|p| p.eval_report.as_ref()?.primary_score),
            mean_score: None,
            diversity: None,
            stagnation_steps: 0,
            archive_fill_ratio: 0.1,
        }]
    }

    fn plan_migrations(&self, _iteration: u64) -> Vec<MigrationMove> {
        Vec::new()
    }

    fn apply_migrations(&mut self, _moves: &[MigrationMove]) -> Result<()> {
        Ok(())
    }
}

struct SimpleSelector;
impl ParentSelector for SimpleSelector {
    fn select(
        &mut self,
        archive: &dyn ArchiveIndex,
        island_id: IslandId,
        _signal: &AdaptiveSignal,
    ) -> Result<SelectionPlan> {
        let parent_id = archive.top_k(&IslandScope::Global, 1).first().map(|p| p.id);
        Ok(SelectionPlan {
            island_id,
            parent_id,
            inspirations: Vec::new(),
            secondary_parents: Vec::new(),
            variation_op: VariationOpKind::FullRewrite,
            prompt_context: BTreeMap::new(),
            tpe_trial: None,
            strategy_id: None,
        })
    }

    fn observe(&mut self, _plan: &SelectionPlan, _report: &EvalReport) {}
}

struct AllowPreGate;
impl PreEvalGate for AllowPreGate {
    fn check(
        &self,
        _proposal: &Proposal,
        _parent: Option<&Program>,
        _diff: &DiffReport,
        _policy: &ScopePolicy,
    ) -> PreGateVerdict {
        PreGateVerdict::Pass
    }
}

struct ScoringEvaluator;
#[async_trait]
impl EvalPipeline for ScoringEvaluator {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        _sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        let score = proposal
            .proposed_code
            .split("return ")
            .nth(1)
            .and_then(|s| s.lines().next())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        let mut scalar_scores = BTreeMap::new();
        scalar_scores.insert("combined_score".to_owned(), score);
        Ok(EvalReport {
            candidate_id: proposal.id,
            status: EvalStatus::Passed,
            tier,
            primary_score: Some(score),
            measurements: MeasurementTensor {
                scalar_scores,
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        })
    }
}

struct AcceptAllGate;
impl AcceptanceGate for AcceptAllGate {
    fn decide(
        &self,
        _program: &Program,
        report: &EvalReport,
        progress: &GlobalProgress,
    ) -> GateDecision {
        let score = report.primary_score.unwrap_or(0.0);
        let is_new_best = progress.best_score.is_none_or(|b| score > b);
        GateDecision::Accept {
            reason: "ok".to_owned(),
            score,
            is_new_best,
        }
    }
}

fn seed_baseline(run_id: &RunId) -> Program {
    let id = CandidateId::new();
    let code = "def solve():\n    return 0\n".to_owned();
    Program {
        id,
        run_id: run_id.clone(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 0,
        iteration_found: 0,
        code,
        language: "python".to_owned(),
        code_hash: "seed".to_owned(),
        git_oid: None,
        metrics: BTreeMap::from([("combined_score".to_owned(), 0.0)]),
        features: BTreeMap::new(),
        eval_report: Some(EvalReport {
            candidate_id: id,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(0.0),
            measurements: MeasurementTensor::default(),
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        }),
        variation_op: Some(VariationOpKind::Seed),
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    }
}

#[tokio::test]
async fn runner_20_iter_concurrent_checkpoint_resume_and_budget_stop() {
    let (base, _) = spawn_mock_server().await;
    let state_dir = temp_test_dir("runner");

    let budget = BudgetGuard::unlimited();
    let mut cfg = OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAi, "gpt-4.1-mini");
    cfg.api_base = format!("{base}/v1");
    cfg.budget = budget.clone();
    let provider = Arc::new(OpenAiProvider::new(cfg).expect("provider"));

    let pcfg = PromptConfig {
        diff_based_evolution: false,
        ..PromptConfig::default()
    };
    let mutator = Arc::new(LlmVariationOperator::new(
        provider.clone(),
        PromptSampler::new(&pcfg, vec!["complexity".to_owned()], 7),
        pcfg.clone(),
        "gpt-4.1-mini",
    ));

    let run_id = RunId::from_slug("run-20");
    let runner = AutonomousRunner::new(
        RunnerConfig {
            run_id: run_id.clone(),
            max_iterations: 20,
            concurrency: 4,
            checkpoint_interval: 5,
            state_dir: state_dir.clone(),
            novelty_edit_similarity_threshold: 0.9999,
            ..RunnerConfig::default()
        },
        Box::new(MemArchive::default()),
        Box::new(SimpleSelector),
        mutator.clone(),
        Arc::new(AllowPreGate),
        Arc::new(ScoringEvaluator),
        Arc::new(AcceptAllGate),
        budget.clone(),
    )
    .with_novelty_filter(NoveltyFilter::new(None, None, 0.999, 0.9999));

    runner.seed_program(seed_baseline(&run_id)).await.expect("seed");
    let (_tx, rx) = watch::channel(false);
    let stats = runner.run(0, rx).await.expect("20-iter run");
    assert_eq!(stats.completed_iterations, 20);
    assert!(stats.best_score.unwrap_or(0.0) >= 15.0);
    assert!(stats.checkpoint_path.exists());
    assert!(stats.spent_tokens > 0);

    // Resume from checkpoint and extend max_iterations to 24.
    let resumed_runner = AutonomousRunner::new(
        RunnerConfig {
            run_id: run_id.clone(),
            max_iterations: 24,
            concurrency: 2,
            state_dir: state_dir.clone(),
            novelty_edit_similarity_threshold: 0.9999,
            ..RunnerConfig::default()
        },
        Box::new(MemArchive::default()),
        Box::new(SimpleSelector),
        mutator.clone(),
        Arc::new(AllowPreGate),
        Arc::new(ScoringEvaluator),
        Arc::new(AcceptAllGate),
        BudgetGuard::unlimited(),
    )
    .with_novelty_filter(NoveltyFilter::new(None, None, 0.999, 0.9999));

    let resumed_at = resumed_runner.resume_from_checkpoint().await.expect("resume");
    assert_eq!(resumed_at, 20);
    let (_tx2, rx2) = watch::channel(false);
    let stats2 = resumed_runner.run(resumed_at, rx2).await.expect("resumed run");
    assert_eq!(stats2.completed_iterations, 24);
    assert!(stats2.total_evaluations > stats.total_evaluations);

    // Budget hard stop: allow only 150 tokens total (each mock call reserves ~4096 est out).
    let tiny_budget = BudgetGuard::new(BudgetLimits {
        max_total_tokens: Some(150),
        max_budget_usd: Some(0.01),
        max_ai_credits: None,
    });
    let mut bcfg = OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAi, "gpt-4.1-mini");
    bcfg.api_base = format!("{base}/v1");
    bcfg.max_tokens = Some(40);
    bcfg.budget = tiny_budget.clone();
    let bprovider = Arc::new(OpenAiProvider::new(bcfg).expect("bprovider"));
    let bmut = Arc::new(
        LlmVariationOperator::new(
            bprovider,
            PromptSampler::new(&pcfg, vec![], 9),
            pcfg,
            "gpt-4.1-mini",
        )
        .with_max_tokens(40),
    );
    let budget_runner = AutonomousRunner::new(
        RunnerConfig {
            run_id: RunId::from_slug("run-budget"),
            max_iterations: 20,
            concurrency: 2,
            state_dir: state_dir.join("budget"),
            novelty_edit_similarity_threshold: 0.9999,
            ..RunnerConfig::default()
        },
        Box::new(MemArchive::default()),
        Box::new(SimpleSelector),
        bmut,
        Arc::new(AllowPreGate),
        Arc::new(ScoringEvaluator),
        Arc::new(AcceptAllGate),
        tiny_budget,
    );
    let (_tx3, rx3) = watch::channel(false);
    let bstats = budget_runner.run(0, rx3).await.expect("budget run");
    assert!(bstats.stopped_by_budget, "expected budget hard stop");
    assert!(bstats.total_evaluations < 20);

    let _ = fs::remove_dir_all(&state_dir);
}

#[tokio::test]
async fn shinka_reflection_reevo_diff_patch_and_timeout_cleanup() {
    use evolve_core::MetaReflector;

    let (base, _) = spawn_mock_server().await;
    let client = Arc::new(
        OpenAiProvider::new(OpenAiConfig {
            api_base: format!("{base}/v1"),
            ..OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAi, "gpt-4.1-mini")
        })
        .expect("client"),
    );
    let run_id = RunId::from_slug("refl");
    let mut p1 = seed_baseline(&run_id);
    p1.eval_report.as_mut().unwrap().primary_score = Some(1.0);
    let mut p2 = seed_baseline(&run_id);
    p2.eval_report.as_mut().unwrap().primary_score = Some(5.0);
    let progress = GlobalProgress {
        run_id,
        iteration: 4,
        max_iterations: 10,
        total_evaluations: 2,
        accepted_count: 2,
        rejected_count: 0,
        best_score: Some(5.0),
        best_candidate_id: Some(p2.id),
        baseline_score: Some(1.0),
        stagnation_steps: 0,
        total_cost_usd: 0.0,
        islands: Vec::new(),
    };

    let shinka = LlmMetaReflector::new(
        client.clone(),
        "gpt-4.1-mini",
        MetaReflectionMode::Shinka3Stage,
        3,
    );
    let snap = shinka
        .reflect(&progress, &[p1.clone(), p2.clone()], None)
        .await
        .expect("shinka reflect");
    assert_eq!(snap.short_term_notes.len(), 2);
    assert!(!snap.summary.is_empty());

    let reevo = LlmMetaReflector::new(
        client,
        "gpt-4.1-mini",
        MetaReflectionMode::ReEvoContrastive,
        3,
    );
    let rsnap = reevo
        .reflect(&progress, &[p1, p2], None)
        .await
        .expect("reevo reflect");
    assert_eq!(rsnap.short_term_notes.len(), 1);
    assert_eq!(rsnap.long_term_notes.len(), 1);

    // Timeout cleanup on hung headless CLI spawning a grandchild sleep.
    let dir = temp_test_dir("timeout");
    let pid_file = dir.join("grandchild.pid");
    let hung = write_executable_script(
        &dir,
        "hung-claude.sh",
        &format!(
            "#!/bin/sh\nsleep 30 &\necho $! > {}\nwait\n",
            pid_file.display()
        ),
    );
    let cli = ClaudeCodeProvider::new(ClaudeCodeConfig {
        binary: hung.display().to_string(),
        timeout_secs: 1,
        retries: 0,
        ..ClaudeCodeConfig::default()
    });
    let err = cli
        .generate(&LlmRequest::single_turn("sonnet", None, "hang"))
        .await;
    assert!(matches!(err, Err(evolve_core::EvolveError::Timeout(_))));
    tokio::time::sleep(Duration::from_millis(150)).await;
    if let Ok(pid_str) = fs::read_to_string(&pid_file)
        && let Ok(pid) = pid_str.trim().parse::<u32>()
    {
        let alive = std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .is_ok_and(|s| s.success());
        assert!(!alive, "grandchild process {pid} survived process-group timeout kill");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn novelty_judge_fails_closed_and_diff_uses_core_strict_parser() {
    use evolve_llm::{LlmMessage, LlmResponse, parse_search_replace_blocks, apply_search_replace_blocks};

    struct FixedReply(&'static str);
    #[async_trait]
    impl LlmProvider for FixedReply {
        fn provider_name(&self) -> &str { "fixed" }
        fn default_model(&self) -> &str { "m" }
        async fn generate(&self, _req: &LlmRequest) -> Result<LlmResponse> {
            let _ = LlmMessage::user("");
            Ok(LlmResponse::plain("m", self.0))
        }
    }

    let existing = vec!["def f(x):\n    return x + 1\n".to_owned()];
    let cand = "def g(y):\n    a = y * 2\n    b = a - 3\n    return b\n";

    // "NOT NOVEL" (with space) and ambiguous preamble MUST fail closed (false).
    let reject_space = NoveltyFilter::new(None, Some(Arc::new(FixedReply("NOT NOVEL: same"))), 0.99, 0.99);
    assert!(!reject_space.check(VariationOpKind::E1Explore, cand, "python", &existing).await.unwrap());
    let reject_preamble = NoveltyFilter::new(None, Some(Arc::new(FixedReply("After review, this is NOT_NOVEL."))), 0.99, 0.99);
    assert!(!reject_preamble.check(VariationOpKind::E1Explore, cand, "python", &existing).await.unwrap());

    // Leading "**NOVEL**" passes.
    let accept = NoveltyFilter::new(None, Some(Arc::new(FixedReply("**NOVEL**: new formula"))), 0.99, 0.99);
    assert!(accept.check(VariationOpKind::E1Explore, cand, "python", &existing).await.unwrap());

    // Strict SEARCH/REPLACE parsing rejects malformed blocks.
    assert!(parse_search_replace_blocks("<<<<<<< SEARCH\nfoo\n=======\nbar\n").is_empty());
    let ok_blocks = parse_search_replace_blocks("<<<<<<< SEARCH\n    return x + 1\n=======\n    return x + 2\n>>>>>>> REPLACE");
    assert_eq!(ok_blocks.len(), 1);
    let patched = apply_search_replace_blocks(&existing[0], &ok_blocks).unwrap();
    assert!(patched.contains("    return x + 2"));
    // Unmatched block returns Err instead of silently passing.
    assert!(apply_search_replace_blocks(&existing[0], &[("missing".to_owned(), "x".to_owned())]).is_err());
}

#[tokio::test]
async fn wired_mechanisms_gepa_template_hotspots_mcts_align_and_evox_validation() {
    use evolve_core::{AdaptiveSignal, EngineHandle, EvolutionConfig, Preset, StrategyPolicy, VariationOperator, WindowMetrics};
    use evolve_llm::prompt::reflector::validate_strategy_policy;
    use evolve_llm::TemplateLibrary;

    // 1. GepaMerge template exhaustive handling.
    let lib = TemplateLibrary::built_in();
    assert!(lib.user_template(VariationOpKind::GepaMerge, true).contains("{artifacts}"));
    assert!(lib.user_template(VariationOpKind::GepaMerge, false).contains("{current_program}"));

    // 2. PromptSampler includes Top-5 profiler hotspots from EvalEvidence.artifacts["profiler_hotspots"].
    let prof_json = json!({
        "backend": "cProfile",
        "total_time_ms": 120.5,
        "hotspots": [
            {"function": "h1", "location": "a.py:1", "pct_time": 40.0, "self_time_ms": 48.2},
            {"function": "h2", "location": "a.py:2", "pct_time": 25.0, "self_time_ms": 30.1},
            {"function": "h3", "location": "a.py:3", "pct_time": 15.0, "self_time_ms": 18.0},
            {"function": "h4", "location": "a.py:4", "pct_time": 10.0, "self_time_ms": 12.0},
            {"function": "h5", "location": "a.py:5", "pct_time": 6.0, "self_time_ms": 7.2},
            {"function": "h6_overflow", "location": "a.py:6", "pct_time": 4.0, "self_time_ms": 5.0}
        ]
    });
    let mut ev = EvalEvidence::default();
    ev.artifacts.insert("profiler_hotspots".to_owned(), prof_json.to_string());
    let plan = SelectionPlan {
        island_id: IslandId::new(0),
        parent_id: None,
        inspirations: Vec::new(),
        secondary_parents: Vec::new(),
        variation_op: VariationOpKind::MctsExpand,
        prompt_context: BTreeMap::from([
            ("mcts_node_id".to_owned(), json!(7)),
            ("thought".to_owned(), json!("seed thought")),
        ]),
        tpe_trial: None,
        strategy_id: None,
    };
    let sampler = PromptSampler::new(&PromptConfig::default(), vec![], 1);
    let rendered = sampler.build_prompt(&plan, None, &[], Some(&ev), None, &PromptConfig::default(), None, 0);
    assert!(rendered.user_message.contains("Profiler Top-5 Hotspots"));
    assert!(rendered.user_message.contains("h5"));
    assert!(!rendered.user_message.contains("h6_overflow"));
    assert!(!rendered.user_message.contains("### Artifact: profiler_hotspots"));

    // 3. LlmVariationOperator forwards mcts_node_id and thought into Proposal metadata.
    let (base, state) = spawn_mock_server().await;
    let provider = Arc::new(OpenAiProvider::new(OpenAiConfig {
        api_base: format!("{base}/v1"),
        ..OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAi, "gpt-4.1-mini")
    }).expect("provider"));
    let op = LlmVariationOperator::new(provider.clone(), sampler, PromptConfig::default(), "gpt-4.1-mini");
    let prop = op.propose(&plan, None, &[], None).await.expect("propose");
    assert_eq!(prop.metadata.get("mcts_node_id"), Some(&json!(7)));
    assert_eq!(prop.metadata.get("thought"), Some(&json!("seed thought")));
    assert_eq!(prop.thought.as_deref(), Some("seed thought"));

    // 4. validate_strategy_policy validates IR bounds and RhaiPolicySandbox safety.
    let sig = AdaptiveSignal::default();
    let win = WindowMetrics::default();
    let ok_pol = StrategyPolicy {
        id: "s1".to_owned(), name: "ok".to_owned(), version: 1, prompt_template: None,
        operator_weights: BTreeMap::from([(VariationOpKind::Diff, 1.5)]),
        exploration_coeff: 1.2,
        rhai_script: Some("#{ exploration_coeff: 1.2, migration_urgency: 0.2 }".to_owned()),
        parameters: BTreeMap::from([("exploration_ratio".to_owned(), 0.2), ("exploitation_ratio".to_owned(), 0.7)]),
        score: None,
    };
    assert!(validate_strategy_policy(&ok_pol, &sig, &win).is_ok());
    let mut bad_ratio = ok_pol.clone();
    bad_ratio.parameters.insert("exploration_ratio".to_owned(), 0.8);
    assert!(validate_strategy_policy(&bad_ratio, &sig, &win).is_err());
    let mut bad_rhai = ok_pol;
    bad_rhai.rhai_script = Some(r#"eval("1+1")"#.to_owned());
    assert!(validate_strategy_policy(&bad_rhai, &sig, &win).is_err());

    // 5. AutonomousRunner::run_engine executes MCTS-AHD end-to-end with ThoughtAlign.
    let dir = temp_test_dir("run-engine-mcts");
    let mut ecfg = EvolutionConfig::default();
    ecfg.apply_preset(Preset::MctsAhd);
    ecfg.state_dir = dir.clone();
    ecfg.workspace_dir = dir.clone();
    ecfg.max_iterations = 3;
    ecfg.evaluator.parallel_evaluations = 1;
    let engine = EngineHandle::init_run(ecfg.clone()).await.expect("init engine");
    engine.set_evaluator(Arc::new(ScoringEvaluator)).await;
    let seed = Proposal {
        id: CandidateId::new(), parent_id: None, secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0), variation_op: VariationOpKind::Seed,
        proposed_code: "def solve():\n    return 0\n".to_owned(), diff_patch: None,
        rationale: Some("seed".to_owned()), thought: None, model: None,
        cost_usd: Some(0.0), latency_ms: Some(0), tpe_trial: None,
        candidate_files: BTreeMap::new(), entrypoint_path: None, paradigm: None, search_mode: None, metadata: BTreeMap::new(),
    };
    let _ = engine.evaluate_and_commit(seed, None).await.expect("seed commit");
    let refl = Arc::new(LlmMetaReflector::new(provider.clone(), "gpt-4.1-mini", MetaReflectionMode::Shinka3Stage, 3));
    let evo = Arc::new(LlmStrategyEvolver::new(provider, "gpt-4.1-mini"));
    let calls_before = state.chat_calls.load(Ordering::SeqCst);
    let (_tx, rx) = watch::channel(false);
    let stats = AutonomousRunner::run_engine(engine, Arc::new(op), Some(refl), Some(evo), BudgetGuard::unlimited(), &ecfg, rx)
        .await
        .expect("run_engine ok");
    assert_eq!(stats.completed_iterations, 3);
    assert!(stats.total_evaluations >= 3);
    assert!(state.chat_calls.load(Ordering::SeqCst) - calls_before >= 4, "expected mutation + ThoughtAlign LLM calls");
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn oe_llm_feedback_end_to_end_blending_and_reasoning_artifact() {
    use evolve_core::eval::{LlmFeedbackEvaluator, PythonBridgeEvaluator};
    use evolve_core::{EvaluatorConfig, EvolutionConfig};
    use evolve_llm::{EnsembleProvider, ProviderLlmJudge};
    use tokio::sync::Mutex;

    let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
    let cap_clone = Arc::clone(&captured);
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let cap = Arc::clone(&cap_clone);
            async move {
                cap.lock().await.push(body.clone());
                let model = body.get("model").and_then(Value::as_str).unwrap_or("judge-a").to_owned();
                let is_second = model == "judge-b";
                let content = if is_second {
                    // Mean = (0.7 + 0.7 + 0.7) / 3 = 0.7
                    r#"```json
{"readability": 0.7, "maintainability": 0.7, "efficiency": 0.7, "reasoning": "second judge wins artifact"}
```"#
                } else {
                    // Mean = (0.9 + 0.9 + 0.9) / 3 = 0.9
                    r#"```json
{"readability": 0.9, "maintainability": 0.9, "efficiency": 0.9, "reasoning": "clean O(n) loop"}
```"#
                };
                Json(json!({
                    "model": model,
                    "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40}
                }))
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base = format!("http://{addr}/v1");

    let dir = temp_test_dir("llm-feedback");
    let eval_py = dir.join("evaluator.py");
    fs::write(
        &eval_py,
        r#"def evaluate_stage1(path):
    return {"combined_score": 0.6, "stage1_passed": 1.0}
def evaluate_stage2(path):
    return {"combined_score": 0.5, "stage2_passed": 1.0}
def evaluate(path):
    return evaluate_stage2(path)
"#,
    )
    .expect("write evaluator.py");

    let mut cfg_a = OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAi, "judge-a");
    cfg_a.api_base = base.clone();
    let mut cfg_b = OpenAiConfig::for_kind(evolve_llm::ProviderKind::OpenAi, "judge-b");
    cfg_b.api_base = base;
    let ensemble = Arc::new(
        EnsembleProvider::new(
            vec![
                (Arc::new(OpenAiProvider::new(cfg_a).expect("ja")), 1.0),
                (Arc::new(OpenAiProvider::new(cfg_b).expect("jb")), 1.0),
            ],
            42,
        )
        .expect("ensemble"),
    );

    let ecfg = EvolutionConfig {
        evaluator: EvaluatorConfig {
            use_llm_feedback: true,
            llm_feedback_weight: 0.25,
            llm_feedback_strip_comments: true,
            ..EvaluatorConfig::default()
        },
        ..EvolutionConfig::default()
    };
    let judge = Arc::new(ProviderLlmJudge::from_configs(
        ensemble,
        &ecfg.prompt,
        &ecfg.evaluator,
    ));
    let bridge = Arc::new(
        PythonBridgeEvaluator::new(&eval_py, Duration::from_secs(10))
            .with_cascade(true, vec![0.4, 0.7]),
    );
    let pipeline = LlmFeedbackEvaluator::new(
        bridge,
        judge,
        ecfg.evaluator.llm_feedback_weight,
        vec!["complexity".to_owned()],
        ".py",
        true,
    );
    let prop = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Diff,
        proposed_code: "\"\"\"doc to strip\"\"\"\ndef solve():\n    # secret comment\n    return 1\n".to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: None,
        latency_ms: None,
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        metadata: BTreeMap::new(),
    };
    let sandbox = SandboxHandle {
        id: "sb".to_owned(),
        worktree_path: dir.clone(),
        branch: None,
        base_oid: evolve_core::GitOid::new("HEAD"),
        created_at: Utc::now(),
    };
    let report = pipeline.evaluate(&prop, &sandbox, EvalTier::Full).await.expect("eval ok");
    assert_eq!(report.status, EvalStatus::Passed);
    // Equal-weight judges: mean(0.9, 0.7) = 0.8.
    // Blend: 0.7 * 0.5 + 0.3 * 0.8 = 0.59.
    let blended = report.primary_score.expect("primary_score");
    assert!((blended - 0.59).abs() < 1e-9, "expected 0.59, got {blended}");
    assert!((report.measurements.scalar_scores["combined_score"] - 0.59).abs() < 1e-9);
    assert!((report.measurements.scalar_scores["llm_average"] - (0.8 * 0.25)).abs() < 1e-9);
    assert_eq!(
        report.evidence.artifacts.get("reasoning").map(String::as_str),
        Some("second judge wins artifact")
    );
    assert_eq!(
        report.measurements.artifacts.get("reasoning").map(String::as_str),
        Some("second judge wins artifact")
    );

    let reqs = captured.lock().await;
    assert_eq!(reqs.len(), 2, "expected sequential calls to both positive-weight judges");
    let first_body = reqs[0].to_string();
    assert!(!first_body.contains("secret comment"), "python comment should be stripped");
    assert!(!first_body.contains("doc to strip"), "python docstring should be stripped");
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn ensemble_provider_routes_member_models_and_fans_out_sequentially() {
    use evolve_llm::{EnsembleProvider, LlmResponse};
    use tokio::sync::Mutex;

    struct RecordingProvider {
        model: String,
        log: Arc<Mutex<Vec<String>>>,
    }
    #[async_trait]
    impl LlmProvider for RecordingProvider {
        fn provider_name(&self) -> &str { "rec" }
        fn default_model(&self) -> &str { &self.model }
        async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
            self.log.lock().await.push(request.model.clone());
            Ok(LlmResponse::plain(&request.model, format!("from:{}", request.model)))
        }
    }

    let log = Arc::new(Mutex::new(Vec::new()));
    let p_a = Arc::new(RecordingProvider { model: "model-alpha".to_owned(), log: Arc::clone(&log) });
    let p_b = Arc::new(RecordingProvider { model: "model-beta".to_owned(), log: Arc::clone(&log) });
    let p_zero = Arc::new(RecordingProvider { model: "model-zero".to_owned(), log: Arc::clone(&log) });
    let ens = EnsembleProvider::new(vec![(p_a, 2.0), (p_b, 1.0), (p_zero, 0.0)], 123).expect("ens");

    let req = LlmRequest::single_turn("hardcoded-caller-model", Some("sys".to_owned()), "hi");
    for _ in 0..8 {
        let resp = ens.generate(&req).await.expect("gen ok");
        assert!(resp.model == "model-alpha" || resp.model == "model-beta", "unexpected model {}", resp.model);
    }
    {
        let mut g = log.lock().await;
        assert!(g.iter().all(|m| m == "model-alpha" || m == "model-beta"));
        assert!(!g.contains(&"hardcoded-caller-model".to_owned()));
        g.clear();
    }

    let all = ens.generate_all(&req).await;
    assert_eq!(all.len(), 2);
    assert!((all[0].0 - 2.0).abs() < 1e-12);
    assert!((all[1].0 - 1.0).abs() < 1e-12);
    assert_eq!(all[0].1.as_ref().unwrap().model, "model-alpha");
    assert_eq!(all[1].1.as_ref().unwrap().model, "model-beta");
    assert_eq!(*log.lock().await, vec!["model-alpha".to_owned(), "model-beta".to_owned()]);
}

#[test]
fn prompt_sampler_oe_parity_full_rewrite_metrics_system_names_and_no_diff_truncation() {
    use evolve_llm::{OE_EVALUATOR_SYSTEM_MESSAGE, TemplateLibrary};
    use evolve_llm::prompt::templates::OE_SYSTEM_MESSAGE;

    let long_code = format!("def solve():\n{}\n    return 1\n", "    x = 1\n".repeat(400));
    assert!(long_code.len() > 2_000);

    let run_id = RunId::from_slug("sampler");
    let mut parent = seed_baseline(&run_id);
    parent.code = long_code.clone();
    parent.metrics = BTreeMap::from([("accuracy".to_owned(), 0.75), ("combined_score".to_owned(), 0.85)]);
    let mut ev = EvalEvidence::default();
    ev.artifacts.insert("trace".to_owned(), format!("API_KEY=super_secret_token_value\n{}", "z".repeat(400)));

    let mut insp1 = seed_baseline(&run_id);
    insp1.code = "def i1(): return 1\n".to_owned();
    let mut insp2 = seed_baseline(&run_id);
    insp2.code = "def i2(): return 2\n".to_owned();
    let insps = vec![&insp1, &insp2];

    let plan = SelectionPlan {
        island_id: IslandId::new(0),
        parent_id: Some(parent.id),
        inspirations: vec![insp1.id, insp2.id],
        secondary_parents: Vec::new(),
        variation_op: VariationOpKind::Diff,
        prompt_context: BTreeMap::new(),
        tpe_trial: None,
        strategy_id: None,
    };

    // 1. diff_based_evolution = false emits full_rewrite_user, renders {metrics}, resolves "system_message", truncates parent.
    let lib = TemplateLibrary::built_in();
    assert!(lib.user_template(VariationOpKind::Diff, false).contains("Rewrite the program"));
    assert_eq!(lib.resolve_system_message(Some("evaluator_system_message"), false), OE_EVALUATOR_SYSTEM_MESSAGE);

    let rewrite_cfg = PromptConfig {
        system_message: Some("system_message".to_owned()),
        diff_based_evolution: false,
        use_template_stochasticity: false,
        max_code_length: 500,
        include_artifacts: false,
        num_top_programs: 1,
        num_diverse_programs: 0,
        ..PromptConfig::default()
    };
    let rewrite_prompt = PromptSampler::new(&rewrite_cfg, vec!["complexity".to_owned()], 1)
        .build_prompt(&plan, Some(&parent), &insps, Some(&ev), None, &rewrite_cfg, None, 0);
    assert_eq!(rewrite_prompt.system_message, OE_SYSTEM_MESSAGE);
    assert!(rewrite_prompt.user_message.contains("Rewrite the program"));
    assert!(!rewrite_prompt.user_message.contains("SEARCH/REPLACE"));
    assert!(rewrite_prompt.user_message.contains("accuracy: 0.750000"));
    assert!(rewrite_prompt.user_message.contains("combined_score: 0.850000"));
    assert!(!rewrite_prompt.user_message.contains("### Artifact: trace"), "include_artifacts=false must omit artifacts");
    assert!(rewrite_prompt.user_message.contains("[truncated"), "parent code should be truncated in full-rewrite mode");
    assert!(!rewrite_prompt.user_message.contains("### Inspiration 2"), "num_top_programs=1 must cap inspirations");

    // 2. diff_based_evolution = true MUST NOT truncate parent code, and honors artifact_security_filter + max_artifact_bytes.
    let diff_cfg = PromptConfig {
        system_message: Some("evaluator_system_message".to_owned()),
        diff_based_evolution: true,
        use_template_stochasticity: false,
        max_code_length: 500,
        include_artifacts: true,
        max_artifact_bytes: 160,
        artifact_security_filter: false,
        ..PromptConfig::default()
    };
    let diff_prompt = PromptSampler::new(&diff_cfg, vec!["complexity".to_owned()], 1)
        .build_prompt(&plan, Some(&parent), &insps, Some(&ev), None, &diff_cfg, None, 0);
    assert_eq!(diff_prompt.system_message, OE_EVALUATOR_SYSTEM_MESSAGE);
    assert!(diff_prompt.user_message.contains(&long_code), "parent code must remain untruncated in diff mode");
    assert!(diff_prompt.user_message.contains("super_secret_token_value"), "artifact_security_filter=false must keep raw artifact");
    assert!(diff_prompt.user_message.contains("[truncated"), "max_artifact_bytes must cap long artifacts");
}

#[tokio::test]
async fn run_engine_halts_cleanly_on_target_score_without_spinning() {
    use evolve_core::{EngineHandle, EvolutionConfig, HardStopState};
    use evolve_core::storage::blobs::sanitize_segment;
    use evolve_llm::Mutator;

    struct CountingMutator {
        calls: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl Mutator for CountingMutator {
        async fn mutate(
            &self,
            plan: &SelectionPlan,
            _parent: Option<&Program>,
            _inspirations: &[&Program],
            _insights: Option<&evolve_core::InsightSnapshot>,
            _error_feedback: Option<&str>,
        ) -> Result<Proposal> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(Proposal {
                id: CandidateId::new(),
                parent_id: plan.parent_id,
                secondary_parent_ids: Vec::new(),
                island_id: plan.island_id,
                variation_op: plan.variation_op,
                proposed_code: format!("def solve():\n    return {n}\n"),
                diff_patch: None,
                rationale: None,
                thought: None,
                model: Some("mock".to_owned()),
                cost_usd: Some(0.0),
                latency_ms: Some(1),
                tpe_trial: None,
                candidate_files: BTreeMap::new(),
                entrypoint_path: None,
                paradigm: None,
                search_mode: None,
                metadata: BTreeMap::new(),
            })
        }
    }

    let dir = temp_test_dir("target-score-halt");
    let ecfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        max_iterations: 50,
        target_score: Some(1.0),
        evaluator: evolve_core::EvaluatorConfig {
            parallel_evaluations: 1,
            ..evolve_core::EvaluatorConfig::default()
        },
        ..EvolutionConfig::default()
    };
    let engine = EngineHandle::init_run(ecfg.clone()).await.expect("init engine");
    engine.set_evaluator(Arc::new(ScoringEvaluator)).await;
    let seed = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code: "def solve():\n    return 0\n".to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: Some(0.0),
        latency_ms: Some(0),
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        metadata: BTreeMap::new(),
    };
    let _ = engine.evaluate_and_commit(seed, None).await.expect("seed");

    let calls = Arc::new(AtomicUsize::new(0));
    let mutator = Arc::new(CountingMutator { calls: Arc::clone(&calls) });
    let (_tx, rx) = watch::channel(false);
    let stats = AutonomousRunner::run_engine(engine, mutator, None, None, BudgetGuard::unlimited(), &ecfg, rx)
        .await
        .expect("run_engine ok");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "must stop immediately after target_score without spinning");
    assert!(stats.total_evaluations <= 2);
    let hs = HardStopState::load(&dir.join("runs").join(sanitize_segment(stats.run_id.as_str())));
    assert!(hs.halted);
    assert!(
        hs.halt_reason.as_deref().is_some_and(|r| r.contains("target_score")),
        "unexpected halt_reason: {:?}",
        hs.halt_reason
    );
    let _ = fs::remove_dir_all(&dir);
}
