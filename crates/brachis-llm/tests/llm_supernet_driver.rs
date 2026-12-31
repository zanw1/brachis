//! Integration tests for tier-aware `EnsembleProvider` routing, `PlanSearch` ideation,
//! `supernet_ext` prompt injection, `ConceptDiscovery` `semantic_delta`, and zero-budget
//! `precheck_proposal` repair retries in `AutonomousRunner`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use brachis_core::governor::{ProfileTaskRequest, SupernetTier};
use brachis_core::storage::sqlite::CandidateQuery;
use brachis_core::{
    CandidateId, EngineHandle, EvalEvidence, EvalPipeline, EvalReport, EvalStatus, EvalTier,
    EvaluatorConfig, EvolutionConfig, InsightSnapshot, IntegrityChecks, IslandId,
    MeasurementTensor, Preset, Program, PromptConfig, Proposal, Result, SandboxHandle,
    SelectionPlan, VariationOpKind,
};
use brachis_llm::{
    AutonomousRunner, BudgetGuard, BudgetLimits, DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL,
    EngineRunOptions, EnsembleProvider, LlmMetaReflector, LlmProvider, LlmRequest, LlmResponse,
    LlmVariationOperator, MetaReflectionMode, Mutator, NoveltyFilter, PromptSampler,
    default_gemini_model_pool,
};
use chrono::Utc;
use tokio::sync::watch;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("brachis-llm-{tag}-{}", uuid::Uuid::now_v7()));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[derive(Clone)]
struct TierMockProvider {
    model: String,
    calls: Arc<Mutex<Vec<String>>>,
    reply_text: String,
}

#[async_trait]
impl LlmProvider for TierMockProvider {
    fn provider_name(&self) -> &str {
        "mock-tier"
    }
    fn default_model(&self) -> &str {
        &self.model
    }
    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
        self.calls.lock().unwrap().push(request.model.clone());
        Ok(LlmResponse::plain(&request.model, self.reply_text.clone()))
    }
}

#[tokio::test]
async fn ensemble_provider_routes_fast_deep_and_falls_back_gracefully() {
    let pool = default_gemini_model_pool();
    assert_eq!(pool.len(), 2);
    assert_eq!(pool[0].name, DEFAULT_FAST_MODEL);
    assert_eq!(pool[1].name, DEFAULT_DEEP_MODEL);
    assert!(pool[0].weight > pool[1].weight);
    for ep in &pool {
        assert_eq!(ep.provider.as_deref(), Some("gemini"));
        assert!(!ep.name.to_ascii_lowercase().contains("claude"));
    }

    let calls = Arc::new(Mutex::new(Vec::new()));
    let flash = Arc::new(TierMockProvider {
        model: DEFAULT_FAST_MODEL.to_owned(),
        calls: Arc::clone(&calls),
        reply_text: "fast".to_owned(),
    });
    let flash_zero = Arc::new(TierMockProvider {
        model: "gemini-2.5-flash-lite".to_owned(),
        calls: Arc::clone(&calls),
        reply_text: "zero".to_owned(),
    });
    let pro = Arc::new(TierMockProvider {
        model: DEFAULT_DEEP_MODEL.to_owned(),
        calls: Arc::clone(&calls),
        reply_text: "deep".to_owned(),
    });
    let ens = EnsembleProvider::new(vec![(flash, 0.7), (flash_zero, 0.0), (pro, 0.3)], 42)
        .expect("ensemble");
    let req = LlmRequest::single_turn("ignored", Some("sys".to_owned()), "hello");

    for _ in 0..8 {
        let chosen = ens.pick_for_compute_tier(Some("fast")).await;
        assert_eq!(chosen.default_model(), DEFAULT_FAST_MODEL);
        let resp = ens
            .generate_for_tier(&req, Some("fast"))
            .await
            .expect("fast call");
        assert_eq!(resp.model, DEFAULT_FAST_MODEL);
    }
    for _ in 0..8 {
        let chosen = ens.pick_for_compute_tier(Some("deep")).await;
        assert_eq!(chosen.default_model(), DEFAULT_DEEP_MODEL);
        let resp = ens
            .generate_for_tier(&req, Some("deep"))
            .await
            .expect("deep call");
        assert_eq!(resp.model, DEFAULT_DEEP_MODEL);
    }

    // Dynamic dispatch through Arc<dyn LlmProvider> preserves tier routing.
    let dyn_provider: Arc<dyn LlmProvider> = Arc::new(ens);
    let dyn_resp = dyn_provider
        .generate_for_tier(&req, Some("deep"))
        .await
        .expect("dyn deep call");
    assert_eq!(dyn_resp.model, DEFAULT_DEEP_MODEL);

    // Fallback when no member matches the requested tier.
    let fallback_calls = Arc::new(Mutex::new(Vec::new()));
    let mock_only = Arc::new(TierMockProvider {
        model: "custom-mock-model".to_owned(),
        calls: Arc::clone(&fallback_calls),
        reply_text: "ok".to_owned(),
    });
    let single_ens = EnsembleProvider::new(vec![(mock_only, 1.0)], 7).expect("single ens");
    let fb_fast = single_ens
        .generate_for_tier(&req, Some("fast"))
        .await
        .expect("fallback fast");
    assert_eq!(fb_fast.model, "custom-mock-model");
    let fb_deep = single_ens
        .generate_for_tier(&req, Some("deep"))
        .await
        .expect("fallback deep");
    assert_eq!(fb_deep.model, "custom-mock-model");
}

#[tokio::test]
async fn variation_operator_injects_asg_minimal_and_routes_compute_tier() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let seen_prompts = Arc::new(Mutex::new(Vec::new()));

    struct PromptCapturingProvider {
        model: String,
        calls: Arc<Mutex<Vec<String>>>,
        seen_prompts: Arc<Mutex<Vec<String>>>,
    }
    #[async_trait]
    impl LlmProvider for PromptCapturingProvider {
        fn provider_name(&self) -> &str {
            "capture"
        }
        fn default_model(&self) -> &str {
            &self.model
        }
        async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
            self.calls.lock().unwrap().push(request.model.clone());
            let body = request
                .messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            self.seen_prompts.lock().unwrap().push(body);
            Ok(LlmResponse::plain(
                &request.model,
                "```python\ndef solve(x):\n    return (x << 1) + 1\n```",
            ))
        }
    }

    let fast = Arc::new(PromptCapturingProvider {
        model: DEFAULT_FAST_MODEL.to_owned(),
        calls: Arc::clone(&calls),
        seen_prompts: Arc::clone(&seen_prompts),
    });
    let pro = Arc::new(PromptCapturingProvider {
        model: DEFAULT_DEEP_MODEL.to_owned(),
        calls: Arc::clone(&calls),
        seen_prompts: Arc::clone(&seen_prompts),
    });
    let ensemble: Arc<dyn LlmProvider> =
        Arc::new(EnsembleProvider::new(vec![(fast, 0.9), (pro, 0.1)], 11).expect("ensemble"));
    let cfg = PromptConfig {
        full_rewrite_probability: 1.0,
        ..PromptConfig::default()
    };
    let op = LlmVariationOperator::new(
        ensemble,
        PromptSampler::new(&cfg, vec![], 3),
        cfg,
        DEFAULT_FAST_MODEL,
    );
    let mut plan = SelectionPlan {
        island_id: IslandId::new(0),
        parent_id: None,
        inspirations: Vec::new(),
        secondary_parents: Vec::new(),
        variation_op: VariationOpKind::FullRewrite,
        prompt_context: BTreeMap::new(),
        tpe_trial: None,
        strategy_id: None,
        mcts_node_id: None,
        branch_index: None,
        heterogeneous_genesis: false,
        operator_weights: BTreeMap::new(),
    };
    plan.prompt_context.insert(
        "recommended_compute_tier".to_owned(),
        serde_json::json!("deep"),
    );
    plan.prompt_context.insert(
        "asg_minimal".to_owned(),
        serde_json::json!("state=s_loop cycle=0.05 next=pivot"),
    );
    let prop = op
        .mutate(&plan, None, &[], None, None)
        .await
        .expect("mutate");
    assert_eq!(prop.model.as_deref(), Some(DEFAULT_DEEP_MODEL));
    assert_eq!(*calls.lock().unwrap(), vec![DEFAULT_DEEP_MODEL.to_owned()]);
    assert!(
        seen_prompts.lock().unwrap()[0].contains("state=s_loop cycle=0.05 next=pivot"),
        "prompt must include asg_minimal digest"
    );
}

#[tokio::test]
async fn concept_discovery_runs_ideation_attaches_semantic_delta_and_repairs_precheck() {
    struct SimpleScoreEval;
    #[async_trait]
    impl EvalPipeline for SimpleScoreEval {
        async fn evaluate(
            &self,
            proposal: &Proposal,
            _sandbox: &SandboxHandle,
            tier: EvalTier,
        ) -> Result<EvalReport> {
            let score = if proposal.proposed_code.contains("bit_shift") {
                100.0
            } else {
                10.0
            };
            Ok(EvalReport {
                candidate_id: proposal.id,
                status: EvalStatus::Passed,
                tier,
                primary_score: Some(score),
                measurements: MeasurementTensor {
                    scalar_scores: BTreeMap::from([("combined_score".to_owned(), score)]),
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

    struct IdeationMockLlm {
        calls: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl LlmProvider for IdeationMockLlm {
        fn provider_name(&self) -> &str {
            "mock-ideation"
        }
        fn default_model(&self) -> &str {
            DEFAULT_DEEP_MODEL
        }
        async fn generate(&self, _request: &LlmRequest) -> Result<LlmResponse> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(LlmResponse::plain(
                DEFAULT_DEEP_MODEL,
                r#"[
                    {"id":"o1","statement":"Replace repeated modulo loop with bitwise mask extraction","algebraic_basis":"power_of_two"},
                    {"id":"o2","statement":"Hoist invariant buffer allocation outside the solver loop","algebraic_basis":"licm"},
                    {"id":"o3","statement":"Fuse prefix sum accumulation into a single streaming pass","algebraic_basis":"loop_fusion"}
                ]"#,
            ))
        }
    }

    struct RepairOnceMutator {
        attempt: Arc<AtomicUsize>,
        feedbacks: Arc<Mutex<Vec<Option<String>>>>,
        saw_asg: Arc<Mutex<bool>>,
    }
    #[async_trait]
    impl Mutator for RepairOnceMutator {
        async fn mutate(
            &self,
            plan: &SelectionPlan,
            parent: Option<&Program>,
            _inspirations: &[&Program],
            _insights: Option<&InsightSnapshot>,
            error_feedback: Option<&str>,
        ) -> Result<Proposal> {
            self.feedbacks
                .lock()
                .unwrap()
                .push(error_feedback.map(str::to_owned));
            if plan
                .prompt_context
                .get("asg_minimal")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty())
            {
                *self.saw_asg.lock().unwrap() = true;
            }
            let idx = self.attempt.fetch_add(1, Ordering::SeqCst);
            let code = if idx == 0 {
                // Literal-only tweak triggers ConceptDiscovery PreGate rejection in precheck.
                "def solve(x):\n    acc = 0\n    for i in range(x):\n        acc += i + 2\n    return acc\n"
                    .to_owned()
            } else {
                // Structural reformulation clears PreGate after repair feedback.
                "def bit_shift(n):\n    return (n * (n - 1)) >> 1\n\ndef solve(x):\n    return bit_shift(x)\n"
                    .to_owned()
            };
            Ok(Proposal {
                id: CandidateId::new(),
                parent_id: parent.map(|p| p.id),
                secondary_parent_ids: Vec::new(),
                island_id: plan.island_id,
                variation_op: VariationOpKind::FullRewrite,
                proposed_code: code,
                diff_patch: None,
                rationale: Some(
                    "Replace O(x) summation loop with closed-form bit_shift".to_owned(),
                ),
                thought: None,
                model: Some("mock-mutator".to_owned()),
                cost_usd: Some(0.0),
                latency_ms: Some(1),
                tpe_trial: None,
                candidate_files: BTreeMap::new(),
                entrypoint_path: Some("main.py".to_owned()),
                paradigm: None,
                search_mode: None,
                ticket_id: None,
                branch_index: plan.branch_index,
                mcts_node_id: plan.mcts_node_id,
                tpe_trial_id: None,
                tokens_used: Some(10),
                require_structural_change: true,
                metadata: BTreeMap::new(),
            })
        }
    }

    let dir = temp_test_dir("concept-discovery-driver");
    let cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        language: Some("python".to_owned()),
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        max_iterations: 2,
        evaluator: EvaluatorConfig {
            parallel_evaluations: 1,
            ..EvaluatorConfig::default()
        },
        dream: brachis_core::config::DreamConfig {
            min_structural_change_ratio: 0.0,
            ..brachis_core::config::DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };

    let engine = EngineHandle::init_run(cfg.clone()).await.expect("init");
    engine.set_evaluator(Arc::new(SimpleScoreEval)).await;

    let seed = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code:
            "def solve(x):\n    acc = 0\n    for i in range(x):\n        acc += i + 1\n    return acc\n"
                .to_owned(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: Some(0.0),
        latency_ms: Some(0),
        tpe_trial: None,
        candidate_files: BTreeMap::new(),
        entrypoint_path: Some("main.py".to_owned()),
        paradigm: None,
        search_mode: None,
        ticket_id: None,
        branch_index: None,
        mcts_node_id: None,
        tpe_trial_id: None,
        tokens_used: None,
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    engine.evaluate_and_commit(seed, None).await.expect("seed");

    let profiled = engine
        .profile_task(ProfileTaskRequest {
            incumbent_steady_ms: Some(200.0),
            target_steady_ms: Some(50.0),
            ..ProfileTaskRequest::default()
        })
        .await
        .expect("profile task");
    assert_eq!(
        profiled.task_profile.supernet_tier,
        SupernetTier::ConceptDiscovery
    );

    let ideation_calls = Arc::new(AtomicUsize::new(0));
    let reflector = Arc::new(LlmMetaReflector::new(
        Arc::new(IdeationMockLlm {
            calls: Arc::clone(&ideation_calls),
        }),
        DEFAULT_DEEP_MODEL,
        MetaReflectionMode::Shinka3Stage,
        3,
    ));
    let feedbacks = Arc::new(Mutex::new(Vec::new()));
    let saw_asg = Arc::new(Mutex::new(false));
    let mutator = Arc::new(RepairOnceMutator {
        attempt: Arc::new(AtomicUsize::new(0)),
        feedbacks: Arc::clone(&feedbacks),
        saw_asg: Arc::clone(&saw_asg),
    });

    let (_tx, rx) = watch::channel(false);
    let stats = AutonomousRunner::run_engine(
        engine.clone(),
        EngineRunOptions {
            mutator,
            reflector: Some(reflector),
            evolver: None,
            novelty: Some(Arc::new(NoveltyFilter::new(None, None, 0.99, 0.99))),
            budget: BudgetGuard::new(BudgetLimits::default()),
        },
        &cfg,
        rx,
    )
    .await
    .expect("run engine");

    assert!(
        ideation_calls.load(Ordering::SeqCst) >= 1,
        "ideation should run"
    );
    assert!(
        *saw_asg.lock().unwrap(),
        "supernet_ext.asg_minimal must be forwarded"
    );
    let fb_list = feedbacks.lock().unwrap().clone();
    assert_eq!(fb_list.len(), 2, "expected 1 precheck repair retry");
    assert!(
        fb_list[1]
            .as_deref()
            .is_some_and(|s| s.contains("precheck hard rejections")),
        "repair call must receive precheck rejection reasons: {fb_list:?}"
    );
    assert_eq!(stats.best_score, Some(100.0));

    let programs = engine
        .search_archive(CandidateQuery {
            limit: 10,
            ..Default::default()
        })
        .await
        .expect("archive");
    let winner = programs
        .iter()
        .find(|p| p.code.contains("bit_shift"))
        .expect("winner committed");
    let delta = winner
        .metadata
        .get("semantic_delta")
        .expect("semantic_delta persisted");
    assert!(
        delta
            .get("from_mechanism")
            .and_then(|v| v.as_str())
            .is_some()
    );
    assert!(delta.get("to_mechanism").and_then(|v| v.as_str()).is_some());
    assert!(delta.get("sketch_id").and_then(|v| v.as_str()).is_some());

    let _ = fs::remove_dir_all(&dir);
}
