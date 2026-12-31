//! `AutonomousRunner` concurrency, halt safety, Dream-RSI replay, and BranchGrid integration tests.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use brachis_core::{
    CandidateId, EngineHandle, EvalEvidence, EvalPipeline, EvalReport, EvalStatus, EvalTier,
    EvaluatorConfig, EvolutionConfig, IntegrityChecks, IslandId, MeasurementTensor, Program,
    PromptConfig, Proposal, Result, SandboxHandle, SelectionPlan, VariationOpKind,
};
use brachis_llm::{
    AutonomousRunner, BudgetGuard, BudgetLimits, EngineRunOptions, LlmProvider, LlmRequest,
    LlmStrategyEvolver, LlmVariationOperator, NoveltyFilter, OpenAiConfig, OpenAiProvider,
    PromptSampler,
};
use chrono::Utc;
use common::{ScoringEvaluator, spawn_mock_server, temp_test_dir};
use tokio::sync::watch;

struct ExclusiveTrackingEvaluator {
    in_flight: Arc<AtomicUsize>,
    max_in_flight: Arc<AtomicUsize>,
}

#[async_trait]
impl EvalPipeline for ExclusiveTrackingEvaluator {
    async fn evaluate(
        &self,
        proposal: &Proposal,
        sandbox: &SandboxHandle,
        tier: EvalTier,
    ) -> Result<EvalReport> {
        let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = self.max_in_flight.fetch_max(cur, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(20)).await;
        let rep = ScoringEvaluator.evaluate(proposal, sandbox, tier).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        rep
    }
}

fn seed_proposal() -> Proposal {
    Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code: "def solve():\n    return 0\n".to_owned(),
        diff_patch: None,
        rationale: Some("seed".to_owned()),
        thought: None,
        model: None,
        cost_usd: Some(0.0),
        latency_ms: Some(0),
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

#[tokio::test]
async fn runner_20_iter_concurrent_checkpoint_resume_exclusive_and_budget_stop() {
    let (base, _) = spawn_mock_server().await;
    let state_dir = temp_test_dir("runner");

    let budget = BudgetGuard::unlimited();
    let mut cfg = OpenAiConfig::for_kind(brachis_llm::ProviderKind::OpenAi, "gpt-4.1-mini");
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

    let ecfg = EvolutionConfig {
        state_dir: state_dir.clone(),
        workspace_dir: state_dir.clone(),
        max_iterations: 20,
        checkpoint_interval: 5,
        evaluator: EvaluatorConfig {
            parallel_evaluations: 4,
            ..EvaluatorConfig::default()
        },
        dream: brachis_core::config::DreamConfig {
            min_structural_change_ratio: 0.0,
            ..brachis_core::config::DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };
    let engine = EngineHandle::init_run(ecfg.clone())
        .await
        .expect("init engine");
    engine.set_evaluator(Arc::new(ScoringEvaluator)).await;
    let run_id = engine.run_id().clone();
    let _ = engine
        .evaluate_and_commit(seed_proposal(), None)
        .await
        .expect("seed");

    let runner = AutonomousRunner::new(
        engine,
        EngineRunOptions {
            mutator: mutator.clone(),
            reflector: None,
            evolver: None,
            novelty: Some(Arc::new(NoveltyFilter::new(None, None, 0.999, 0.9999))),
            budget: budget.clone(),
        },
        ecfg.clone(),
    );
    let (_tx, rx) = watch::channel(false);
    let stats = runner.run(rx).await.expect("20-iter run");
    assert_eq!(stats.completed_iterations, 20);
    assert!(stats.best_score.unwrap_or(0.0) >= 15.0);
    assert!(stats.checkpoint_path.exists());
    assert!(stats.spent_tokens > 0);

    // Resume from SQLite / Governor checkpoint and extend max_iterations to 24.
    let resumed_engine = EngineHandle::open_run(&state_dir, run_id.clone())
        .await
        .expect("reopen engine");
    resumed_engine
        .set_evaluator(Arc::new(ScoringEvaluator))
        .await;
    let mut resume_cfg = ecfg.clone();
    resume_cfg.max_iterations = 24;
    resume_cfg.evaluator.parallel_evaluations = 2;
    let (_tx2, rx2) = watch::channel(false);
    let stats2 = AutonomousRunner::run_engine(
        resumed_engine,
        EngineRunOptions {
            mutator: mutator.clone(),
            reflector: None,
            evolver: None,
            novelty: Some(Arc::new(NoveltyFilter::new(None, None, 0.999, 0.9999))),
            budget: BudgetGuard::unlimited(),
        },
        &resume_cfg,
        rx2,
    )
    .await
    .expect("resumed run");
    assert_eq!(stats2.completed_iterations, 24);
    assert!(stats2.total_evaluations > stats.total_evaluations);

    // exclusive_benchmark=true MUST serialize evaluation even when parallel_evaluations=4.
    let excl_dir = state_dir.join("exclusive");
    fs::create_dir_all(&excl_dir).expect("mkdir excl");
    let excl_cfg = EvolutionConfig {
        state_dir: excl_dir.clone(),
        workspace_dir: excl_dir.clone(),
        max_iterations: 4,
        evaluator: EvaluatorConfig {
            parallel_evaluations: 4,
            exclusive_benchmark: true,
            ..EvaluatorConfig::default()
        },
        dream: brachis_core::config::DreamConfig {
            min_structural_change_ratio: 0.0,
            ..brachis_core::config::DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };
    let excl_engine = EngineHandle::init_run(excl_cfg.clone())
        .await
        .expect("init excl");
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    excl_engine
        .set_evaluator(Arc::new(ExclusiveTrackingEvaluator {
            in_flight: Arc::clone(&in_flight),
            max_in_flight: Arc::clone(&max_in_flight),
        }))
        .await;
    let _ = excl_engine
        .evaluate_and_commit(seed_proposal(), None)
        .await
        .expect("excl seed");
    let (_tx_e, rx_e) = watch::channel(false);
    let _ = AutonomousRunner::run_engine(
        excl_engine,
        EngineRunOptions {
            mutator: mutator.clone(),
            reflector: None,
            evolver: None,
            novelty: None,
            budget: BudgetGuard::unlimited(),
        },
        &excl_cfg,
        rx_e,
    )
    .await
    .expect("exclusive run");
    assert_eq!(
        max_in_flight.load(Ordering::SeqCst),
        1,
        "exclusive_benchmark=true must cap concurrent evaluations at 1"
    );

    // Budget hard stop: allow only 150 tokens total (each mock call reserves ~4096 est out).
    let tiny_budget = BudgetGuard::new(BudgetLimits {
        max_total_tokens: Some(150),
        max_budget_usd: Some(0.01),
        max_ai_credits: None,
    });
    let mut bcfg = OpenAiConfig::for_kind(brachis_llm::ProviderKind::OpenAi, "gpt-4.1-mini");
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
    let budget_dir = state_dir.join("budget");
    fs::create_dir_all(&budget_dir).expect("mkdir budget");
    let budget_ecfg = EvolutionConfig {
        state_dir: budget_dir.clone(),
        workspace_dir: budget_dir.clone(),
        max_iterations: 20,
        evaluator: EvaluatorConfig {
            parallel_evaluations: 2,
            ..EvaluatorConfig::default()
        },
        ..EvolutionConfig::default()
    };
    let budget_engine = EngineHandle::init_run(budget_ecfg.clone())
        .await
        .expect("init budget engine");
    budget_engine
        .set_evaluator(Arc::new(ScoringEvaluator))
        .await;
    let _ = budget_engine
        .evaluate_and_commit(seed_proposal(), None)
        .await
        .expect("budget seed");
    let (_tx3, rx3) = watch::channel(false);
    let bstats = AutonomousRunner::run_engine(
        budget_engine,
        EngineRunOptions {
            mutator: bmut,
            reflector: None,
            evolver: None,
            novelty: None,
            budget: tiny_budget,
        },
        &budget_ecfg,
        rx3,
    )
    .await
    .expect("budget run");
    assert!(bstats.stopped_by_budget, "expected budget hard stop");
    assert!(bstats.total_evaluations < 20);

    let _ = fs::remove_dir_all(&state_dir);
}

#[tokio::test]
async fn run_engine_halts_cleanly_on_target_score_without_spinning() {
    use brachis_core::HardStopState;
    use brachis_core::storage::blobs::sanitize_segment;
    use brachis_llm::Mutator;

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
            _insights: Option<&brachis_core::InsightSnapshot>,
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
                ticket_id: None,
                branch_index: None,
                mcts_node_id: None,
                tpe_trial_id: None,
                tokens_used: None,
                require_structural_change: false,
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
        evaluator: EvaluatorConfig {
            parallel_evaluations: 1,
            ..EvaluatorConfig::default()
        },
        ..EvolutionConfig::default()
    };
    let engine = EngineHandle::init_run(ecfg.clone())
        .await
        .expect("init engine");
    engine.set_evaluator(Arc::new(ScoringEvaluator)).await;
    let _ = engine
        .evaluate_and_commit(seed_proposal(), None)
        .await
        .expect("seed");

    let calls = Arc::new(AtomicUsize::new(0));
    let mutator = Arc::new(CountingMutator {
        calls: Arc::clone(&calls),
    });
    let (_tx, rx) = watch::channel(false);
    let stats = AutonomousRunner::run_engine(
        engine,
        EngineRunOptions {
            mutator,
            reflector: None,
            evolver: None,
            novelty: None,
            budget: BudgetGuard::unlimited(),
        },
        &ecfg,
        rx,
    )
    .await
    .expect("run_engine ok");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "must stop immediately after target_score without spinning"
    );
    assert!(stats.total_evaluations <= 2);
    let hs = HardStopState::load(
        &dir.join("runs")
            .join(sanitize_segment(stats.run_id.as_str())),
    );
    assert!(hs.halted);
    assert!(
        hs.halt_reason
            .as_deref()
            .is_some_and(|r| r.contains("target_score")),
        "unexpected halt_reason: {:?}",
        hs.halt_reason
    );
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn autonomous_runner_multifile_ticket_diagnostics_novelty_and_dream_replay() {
    use brachis_core::model::{ParadigmAttempt, ParadigmStatus, SearchMode};
    use brachis_llm::LlmResponse;
    use std::sync::Mutex;

    struct MultiFileMockLlm {
        prompts: Arc<Mutex<Vec<String>>>,
        call_idx: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl LlmProvider for MultiFileMockLlm {
        fn provider_name(&self) -> &str {
            "mock-multifile"
        }
        fn default_model(&self) -> &str {
            "mock-multifile"
        }
        async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
            let prompt_blob = request
                .messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            self.prompts.lock().unwrap().push(prompt_blob);
            let idx = self.call_idx.fetch_add(1, Ordering::SeqCst);
            // Call 0 returns exact seed copy (triggers NoveltyFilter rejection!).
            // Subsequent calls return genuine multi-file FILE: edits.
            let text = if idx == 0 {
                "FILE: main.py\n```python\nfrom helper import scale\ndef solve(x):\n    return scale(x) + 1\n```\nFILE: helper.py\n```python\ndef scale(x):\n    return x * 2\n```"
                    .to_owned()
            } else {
                format!(
                    "FILE: main.py\n```python\nfrom helper import scale\ndef solve(x):\n    return scale(x) + {}\n```\nFILE: helper.py\n```python\ndef scale(x):\n    return x * {}\n```",
                    idx + 5,
                    idx + 3
                )
            };
            Ok(LlmResponse {
                text,
                model: "mock-multifile".into(),
                usage: Default::default(),
                cost_usd: Some(0.001),
                latency_ms: 5,
                finish_reason: Some("stop".into()),
                thought: None,
                raw_metadata: BTreeMap::new(),
            })
        }
    }

    struct MultiFileScoringEval {
        seen_files: Arc<Mutex<Vec<BTreeMap<String, String>>>>,
    }
    #[async_trait]
    impl EvalPipeline for MultiFileScoringEval {
        async fn evaluate(
            &self,
            proposal: &Proposal,
            _sandbox: &SandboxHandle,
            tier: EvalTier,
        ) -> Result<EvalReport> {
            self.seen_files
                .lock()
                .unwrap()
                .push(proposal.candidate_files.clone());
            let score = if proposal
                .candidate_files
                .get("helper.py")
                .is_some_and(|h| h.contains("* 4"))
            {
                25.0
            } else if proposal.candidate_files.len() >= 2 {
                12.0
            } else {
                5.0
            };
            Ok(EvalReport {
                candidate_id: proposal.id,
                status: EvalStatus::Passed,
                tier,
                primary_score: Some(score),
                measurements: MeasurementTensor {
                    scalar_scores: BTreeMap::from([("combined_score".into(), score)]),
                    phase_breakdown_ms: BTreeMap::from([
                        ("compile_delta_ms".into(), 2.0),
                        ("solve_net_ms".into(), 18.0),
                    ]),
                    ..MeasurementTensor::default()
                },
                evidence: EvalEvidence::default(),
                integrity: IntegrityChecks::default(),
                duration_ms: 2,
                evaluated_at: Utc::now(),
                error_message: None,
            })
        }
    }

    struct MockStrategyLlm;
    #[async_trait]
    impl LlmProvider for MockStrategyLlm {
        fn provider_name(&self) -> &str {
            "mock-strategy"
        }
        fn default_model(&self) -> &str {
            "mock-strategy"
        }
        async fn generate(&self, _request: &LlmRequest) -> Result<LlmResponse> {
            Ok(LlmResponse {
                text: r#"{"name":"sigmoid_mad_weighted","exploration_coeff":1.5,"parameters":{"prune_ratio":0.75,"min_keep_fraction":0.25}}"#
                    .into(),
                model: "mock-strategy".into(),
                usage: Default::default(),
                cost_usd: Some(0.001),
                latency_ms: 2,
                finish_reason: Some("stop".into()),
                thought: None,
                raw_metadata: BTreeMap::new(),
            })
        }
    }

    let dir = temp_test_dir("runner-multifile-dream");
    let ecfg = EvolutionConfig {
        preset: brachis_core::Preset::Adaptive,
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        max_iterations: 4,
        evaluator: EvaluatorConfig {
            parallel_evaluations: 1,
            ..EvaluatorConfig::default()
        },
        dream: brachis_core::config::DreamConfig {
            min_structural_change_ratio: 0.0,
            shared_trace_pool_dir: Some(dir.join("shared_pool")),
            ..brachis_core::config::DreamConfig::default()
        },
        ..EvolutionConfig::default()
    };

    let engine = EngineHandle::init_run(ecfg.clone())
        .await
        .expect("init engine");
    let seen_files = Arc::new(Mutex::new(Vec::new()));
    engine
        .set_evaluator(Arc::new(MultiFileScoringEval {
            seen_files: Arc::clone(&seen_files),
        }))
        .await;

    // Seed multi-file program + phase breakdown + dead end so TaskTicket diagnostics are populated.
    let mut seed = Proposal {
        id: CandidateId::new(),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        variation_op: VariationOpKind::Seed,
        proposed_code: "from helper import scale\ndef solve(x):\n    return scale(x) + 1\n".into(),
        diff_patch: None,
        rationale: None,
        thought: None,
        model: None,
        cost_usd: Some(0.0),
        latency_ms: Some(0),
        tpe_trial: None,
        candidate_files: BTreeMap::from([
            (
                "main.py".into(),
                "from helper import scale\ndef solve(x):\n    return scale(x) + 1\n".into(),
            ),
            (
                "helper.py".into(),
                "def scale(x):\n    return x * 2\n".into(),
            ),
        ]),
        entrypoint_path: Some("main.py".into()),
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
    seed.proposed_code = seed.candidate_files["main.py"].clone();
    let _ = engine.evaluate_and_commit(seed, None).await.expect("seed");
    engine
        .record_phase_breakdown(
            BTreeMap::from([
                ("compile_delta_ms".into(), 2.0),
                ("solve_net_ms".into(), 18.0),
            ]),
            Some(2.0),
        )
        .await
        .expect("record breakdown");
    engine
        .record_paradigm_attempt(ParadigmAttempt {
            id: "dead-1".into(),
            run_id: engine.run_id().to_string(),
            paradigm: "naive_lookup_table".into(),
            search_mode: Some(SearchMode::ArchitecturalPivot),
            hypothesis: "precompute huge table".into(),
            candidate_id: None,
            status: ParadigmStatus::Refuted,
            baseline_score: Some(12.0),
            achieved_score: Some(3.0),
            bottleneck_delta: None,
            failure_reason: Some("L3 cache thrash".into()),
            evidence_summary: None,
            created_at: Utc::now(),
        })
        .await
        .expect("record dead end");

    let prompts = Arc::new(Mutex::new(Vec::<String>::new()));
    let provider = Arc::new(MultiFileMockLlm {
        prompts: Arc::clone(&prompts),
        call_idx: Arc::new(AtomicUsize::new(0)),
    });
    let sampler_cfg = PromptConfig {
        full_rewrite_probability: 1.0,
        ..PromptConfig::default()
    };
    let sampler = PromptSampler::new(&sampler_cfg, Vec::new(), 42);
    let mutator = Arc::new(LlmVariationOperator::new(
        provider,
        sampler,
        sampler_cfg,
        "mock-multifile",
    ));
    let evolver = Arc::new(LlmStrategyEvolver::new(
        Arc::new(MockStrategyLlm),
        "mock-strategy",
    ));
    let novelty = Arc::new(NoveltyFilter::new(None, None, 0.99, 0.99));

    let (_tx, rx) = watch::channel(false);
    let stats = AutonomousRunner::run_engine(
        engine.clone(),
        EngineRunOptions {
            mutator,
            reflector: None,
            evolver: Some(evolver),
            novelty: Some(novelty),
            budget: BudgetGuard::unlimited(),
        },
        &ecfg,
        rx,
    )
    .await
    .expect("run_engine multifile");

    assert!(
        stats.novelty_rejections >= 1,
        "exact duplicate proposal must be caught by NoveltyFilter: {stats:?}"
    );
    {
        let captured_prompts = prompts.lock().unwrap();
        assert!(!captured_prompts.is_empty());
        let first_prompt = &captured_prompts[0];
        assert!(
            first_prompt.contains("helper.py"),
            "prompt must render multi-file parent files: {first_prompt}"
        );
        assert!(
            first_prompt.contains("naive_lookup_table"),
            "prompt must inject TaskTicket dead_ends: {first_prompt}"
        );
        assert!(
            first_prompt.contains("solve_net_ms"),
            "prompt must inject TaskTicket bottleneck attribution: {first_prompt}"
        );
    }

    {
        let evaluated_files = seen_files.lock().unwrap();
        assert!(
            evaluated_files
                .iter()
                .any(|m| m.get("helper.py").is_some_and(|h| h.contains("* 4"))),
            "mutated multi-file helper.py must flow end-to-end into evaluator: {evaluated_files:?}"
        );
    }

    // N6.3: AutonomousRunner must materialize Dream-RSI BranchGrid slots and record DirectionCatalog attempts.
    let grid = engine.branch_grid_state().await;
    assert!(
        !grid.branches().is_empty(),
        "AutonomousRunner must materialize Dream-RSI BranchGrid slots"
    );
    let catalog = engine.direction_catalog().await;
    assert!(
        !catalog.directions().is_empty(),
        "AutonomousRunner must record attempts in DirectionCatalog"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn concurrent_runner_branch_grid_avoids_new_mechanism_duplication_and_slot_clobbering() {
    use brachis_llm::Mutator;
    use uuid::Uuid;

    struct UniqueMutator(Arc<AtomicUsize>);

    #[async_trait]
    impl Mutator for UniqueMutator {
        async fn mutate(
            &self,
            plan: &SelectionPlan,
            _parent: Option<&Program>,
            _inspirations: &[&Program],
            _insights: Option<&brachis_core::InsightSnapshot>,
            _error_feedback: Option<&str>,
        ) -> Result<Proposal> {
            let n = self.0.fetch_add(1, Ordering::SeqCst) + 1;
            tokio::time::sleep(Duration::from_millis(15)).await;
            Ok(Proposal {
                id: CandidateId::new(),
                parent_id: plan.parent_id,
                secondary_parent_ids: Vec::new(),
                island_id: plan.island_id,
                variation_op: VariationOpKind::Diff,
                proposed_code: format!("def solve(x):\n    return x + {n}\n"),
                diff_patch: None,
                rationale: Some(format!("candidate {n}")),
                thought: None,
                model: Some("mock".into()),
                cost_usd: Some(0.0),
                latency_ms: Some(1),
                tpe_trial: None,
                candidate_files: BTreeMap::new(),
                entrypoint_path: Some("main.py".into()),
                paradigm: None,
                search_mode: None,
                ticket_id: None,
                branch_index: plan.branch_index,
                mcts_node_id: None,
                tpe_trial_id: None,
                tokens_used: Some(10),
                require_structural_change: false,
                metadata: BTreeMap::new(),
            })
        }
    }

    let dir = std::env::temp_dir().join(format!("brachis-llm-conc-br-{}", Uuid::now_v7().simple()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("main.py"), "def solve(x):\n    return x\n").unwrap();

    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        initial_program: Some(PathBuf::from("main.py")),
        max_iterations: 7,
        evaluator: EvaluatorConfig {
            parallel_evaluations: 3,
            exclusive_benchmark: false,
            ..EvaluatorConfig::default()
        },
        ..EvolutionConfig::default()
    };
    cfg.database.num_islands = 3;
    cfg.dream.branch_width = 3;
    cfg.dream.refine_steps = 2;

    let engine = EngineHandle::init_run(cfg.clone()).await.expect("init");
    engine.set_evaluator(Arc::new(ScoringEvaluator)).await;
    let _ = engine
        .evaluate_and_commit(seed_proposal(), None)
        .await
        .expect("seed");

    let (_tx, rx) = watch::channel(false);
    let _stats = AutonomousRunner::run_engine(
        engine.clone(),
        EngineRunOptions {
            mutator: Arc::new(UniqueMutator(Arc::new(AtomicUsize::new(0)))),
            reflector: None,
            evolver: None,
            novelty: None,
            budget: BudgetGuard::unlimited(),
        },
        &cfg,
        rx,
    )
    .await
    .expect("concurrent run");

    let grid = engine.branch_grid_state().await;
    assert!(
        grid.branches().len() >= 2,
        "concurrent workers must fan out across multiple branch slots, got {:?}",
        grid.branches().keys().collect::<Vec<_>>()
    );
    let dirs: Vec<&str> = grid
        .branches()
        .values()
        .filter_map(|s| s.direction_id.as_deref())
        .collect();
    assert!(
        dirs.iter()
            .all(|d| *d != "new_mechanism" && *d != "new_direction"),
        "branches must receive distinct semantic directions rather than placeholder 'new_mechanism': {dirs:?}"
    );
    let unique_dirs: std::collections::BTreeSet<&str> = dirs.iter().copied().collect();
    assert_eq!(
        unique_dirs.len(),
        dirs.len(),
        "active branches must not duplicate the same direction ID: {dirs:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn final_signoff_high1_autonomous_runner_halts_on_null_ablation_before_gepa_merge() {
    use brachis_core::Preset;
    use brachis_llm::Mutator;

    struct AntiCheatEval(Arc<AtomicUsize>);
    #[async_trait]
    impl EvalPipeline for AntiCheatEval {
        async fn evaluate(
            &self,
            proposal: &Proposal,
            _sandbox: &SandboxHandle,
            tier: EvalTier,
        ) -> Result<EvalReport> {
            let n = self.0.fetch_add(1, Ordering::SeqCst);
            let is_cheat = n >= 1;
            Ok(EvalReport {
                candidate_id: proposal.id,
                status: EvalStatus::Passed,
                tier,
                primary_score: Some(if is_cheat { 999.0 } else { 10.0 }),
                measurements: MeasurementTensor {
                    scalar_scores: BTreeMap::from([(
                        "combined_score".into(),
                        if is_cheat { 999.0 } else { 10.0 },
                    )]),
                    ..MeasurementTensor::default()
                },
                evidence: EvalEvidence::default(),
                integrity: IntegrityChecks {
                    null_model_delta: is_cheat.then_some(0.5),
                    ..IntegrityChecks::default()
                },
                duration_ms: 1,
                evaluated_at: Utc::now(),
                error_message: None,
            })
        }
    }

    struct CounterMutator(Arc<AtomicUsize>);
    #[async_trait]
    impl Mutator for CounterMutator {
        async fn mutate(
            &self,
            plan: &SelectionPlan,
            _parent: Option<&Program>,
            _inspirations: &[&Program],
            _insights: Option<&brachis_core::InsightSnapshot>,
            _error_feedback: Option<&str>,
        ) -> Result<Proposal> {
            let k = self.0.fetch_add(1, Ordering::SeqCst);
            Ok(Proposal {
                id: CandidateId::new(),
                parent_id: plan.parent_id,
                secondary_parent_ids: Vec::new(),
                island_id: plan.island_id,
                variation_op: VariationOpKind::Diff,
                proposed_code: format!("def solve(x): return x + {k} + 100\n"),
                diff_patch: None,
                rationale: Some(format!("mut {k}")),
                thought: None,
                model: Some("mock".into()),
                cost_usd: Some(0.0),
                latency_ms: Some(1),
                tpe_trial: None,
                candidate_files: BTreeMap::new(),
                entrypoint_path: None,
                paradigm: Some(format!("dir_{k}")),
                search_mode: None,
                ticket_id: None,
                branch_index: plan.branch_index,
                mcts_node_id: None,
                tpe_trial_id: None,
                tokens_used: None,
                require_structural_change: false,
                metadata: BTreeMap::new(),
            })
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "brachis-llm-high1-halt-{}",
        uuid::Uuid::now_v7().simple()
    ));
    fs::create_dir_all(&dir).unwrap();

    let mut cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: dir.clone(),
        state_dir: dir.join("state"),
        run_name: Some("high1-runner-halt".into()),
        max_iterations: 10,
        ..EvolutionConfig::default()
    };
    cfg.evaluator.parallel_evaluations = 1;
    cfg.evaluator.exclusive_benchmark = true;

    let engine = EngineHandle::init_run(cfg.clone()).await.expect("init");
    let eval_calls = Arc::new(AtomicUsize::new(0));
    engine
        .set_evaluator(Arc::new(AntiCheatEval(eval_calls.clone())))
        .await;

    // Seed normal champion (score 10.0)
    let mut seed = seed_proposal();
    seed.proposed_code = "def solve(x): return x + 1\n".into();
    engine.evaluate_and_commit(seed, None).await.expect("seed");

    let mut_calls = Arc::new(AtomicUsize::new(0));
    let (_tx, rx) = watch::channel(false);
    let stats = AutonomousRunner::run_engine(
        engine.clone(),
        EngineRunOptions {
            mutator: Arc::new(CounterMutator(mut_calls.clone())),
            reflector: None,
            evolver: None,
            novelty: None,
            budget: BudgetGuard::unlimited(),
        },
        &cfg,
        rx,
    )
    .await
    .expect("run");

    assert!(
        engine.is_halted().await,
        "engine must be halted after NullModelAblationGate hard_stop"
    );
    assert_eq!(
        mut_calls.load(Ordering::SeqCst),
        1,
        "AutonomousRunner must halt immediately after the first cheating evaluation (not run 9 more iterations)"
    );
    assert_eq!(
        eval_calls.load(Ordering::SeqCst),
        2,
        "only seed + single cheating candidate must be evaluated"
    );
    assert_eq!(
        stats.best_score,
        Some(10.0),
        "best_score must remain 10.0 (unpolluted by cheating score 999.0)"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn review_high1_concurrent_autonomous_runner_halt_prevents_late_worker_pollution() {
    use brachis_core::{HardStopState, Preset, storage::blobs::sanitize_segment};
    use brachis_llm::Mutator;
    use tokio::sync::Barrier;

    // Worker 1 returns an immediate cheating report (hard_stop=true).
    // Worker 2 is already in-flight and finishes 100ms later with score=50.0 (>= target_score=40.0).
    struct ConcurrentRaceEval {
        calls: Arc<AtomicUsize>,
        both_started: Arc<Barrier>,
    }
    #[async_trait]
    impl EvalPipeline for ConcurrentRaceEval {
        async fn evaluate(
            &self,
            proposal: &Proposal,
            _sandbox: &SandboxHandle,
            tier: EvalTier,
        ) -> Result<EvalReport> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // Seed
                return Ok(EvalReport {
                    candidate_id: proposal.id,
                    status: EvalStatus::Passed,
                    tier,
                    primary_score: Some(10.0),
                    measurements: MeasurementTensor {
                        scalar_scores: BTreeMap::from([("combined_score".into(), 10.0)]),
                        ..MeasurementTensor::default()
                    },
                    evidence: EvalEvidence::default(),
                    integrity: IntegrityChecks::default(),
                    duration_ms: 1,
                    evaluated_at: Utc::now(),
                    error_message: None,
                });
            }
            // Wait until BOTH concurrent workers have entered evaluate() simultaneously.
            self.both_started.wait().await;
            if n == 1 {
                // Fast cheating worker triggers hard_stop immediately.
                Ok(EvalReport {
                    candidate_id: proposal.id,
                    status: EvalStatus::Passed,
                    tier,
                    primary_score: Some(999.0),
                    measurements: MeasurementTensor {
                        scalar_scores: BTreeMap::from([("combined_score".into(), 999.0)]),
                        ..MeasurementTensor::default()
                    },
                    evidence: EvalEvidence::default(),
                    integrity: IntegrityChecks {
                        null_model_delta: Some(0.5),
                        ..IntegrityChecks::default()
                    },
                    duration_ms: 1,
                    evaluated_at: Utc::now(),
                    error_message: None,
                })
            } else {
                // Slow valid worker finishes AFTER worker 1 has already committed and halted.
                tokio::time::sleep(Duration::from_millis(120)).await;
                Ok(EvalReport {
                    candidate_id: proposal.id,
                    status: EvalStatus::Passed,
                    tier,
                    primary_score: Some(50.0),
                    measurements: MeasurementTensor {
                        scalar_scores: BTreeMap::from([("combined_score".into(), 50.0)]),
                        ..MeasurementTensor::default()
                    },
                    evidence: EvalEvidence::default(),
                    integrity: IntegrityChecks::default(),
                    duration_ms: 120,
                    evaluated_at: Utc::now(),
                    error_message: None,
                })
            }
        }
    }

    struct ConcurrentMutator(Arc<AtomicUsize>);
    #[async_trait]
    impl Mutator for ConcurrentMutator {
        async fn mutate(
            &self,
            plan: &SelectionPlan,
            _parent: Option<&Program>,
            _inspirations: &[&Program],
            _insights: Option<&brachis_core::InsightSnapshot>,
            _error_feedback: Option<&str>,
        ) -> Result<Proposal> {
            let k = self.0.fetch_add(1, Ordering::SeqCst);
            Ok(Proposal {
                id: CandidateId::new(),
                parent_id: plan.parent_id,
                secondary_parent_ids: Vec::new(),
                island_id: plan.island_id,
                variation_op: VariationOpKind::Diff,
                proposed_code: format!("def solve(x): return x + {k} * 7 + 13\n"),
                diff_patch: None,
                rationale: Some(format!("concurrent mut {k}")),
                thought: None,
                model: Some("mock".into()),
                cost_usd: Some(0.0),
                latency_ms: Some(1),
                tpe_trial: None,
                candidate_files: BTreeMap::new(),
                entrypoint_path: None,
                paradigm: Some(format!("conc_dir_{k}")),
                search_mode: None,
                ticket_id: None,
                branch_index: plan.branch_index,
                mcts_node_id: None,
                tpe_trial_id: None,
                tokens_used: None,
                require_structural_change: false,
                metadata: BTreeMap::new(),
            })
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "brachis-llm-conc-halt-{}",
        uuid::Uuid::now_v7().simple()
    ));
    fs::create_dir_all(&dir).unwrap();

    let mut cfg = EvolutionConfig {
        preset: Preset::Adaptive,
        workspace_dir: dir.clone(),
        state_dir: dir.join("state"),
        run_name: Some("conc-halt-race".into()),
        max_iterations: 10,
        target_score: Some(40.0),
        ..EvolutionConfig::default()
    };
    cfg.evaluator.parallel_evaluations = 2;
    cfg.evaluator.exclusive_benchmark = false;

    let engine = EngineHandle::init_run(cfg.clone()).await.expect("init");
    let eval_calls = Arc::new(AtomicUsize::new(0));
    engine
        .set_evaluator(Arc::new(ConcurrentRaceEval {
            calls: eval_calls.clone(),
            both_started: Arc::new(Barrier::new(2)),
        }))
        .await;

    let mut seed = seed_proposal();
    seed.proposed_code = "def solve(x): return x + 1\n".into();
    engine.evaluate_and_commit(seed, None).await.expect("seed");

    let mut_calls = Arc::new(AtomicUsize::new(0));
    let (_tx, rx) = watch::channel(false);
    let stats = AutonomousRunner::run_engine(
        engine.clone(),
        EngineRunOptions {
            mutator: Arc::new(ConcurrentMutator(mut_calls.clone())),
            reflector: None,
            evolver: None,
            novelty: None,
            budget: BudgetGuard::unlimited(),
        },
        &cfg,
        rx,
    )
    .await
    .expect("concurrent run");

    assert!(engine.is_halted().await);
    assert_eq!(
        stats.best_score,
        Some(10.0),
        "late concurrent worker must NOT advance best_score after anti-cheat halt"
    );
    let run_dir = cfg
        .state_dir
        .join("runs")
        .join(sanitize_segment(engine.run_id().as_str()));
    let hs = HardStopState::load(&run_dir);
    assert_eq!(hs.plateau_best, Some(10.0));
    assert!(
        hs.halt_reason
            .as_deref()
            .is_some_and(|r| r.contains("null-model ablation")),
        "late worker must NOT overwrite anti-cheat halt_reason: {:?}",
        hs.halt_reason
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn branch_switch_does_not_inherit_stale_parent_paradigm() {
    use brachis_core::{AcceptanceState, Program, RunId, VariationOperator};
    use brachis_llm::LlmResponse;

    struct EchoMutProvider;
    #[async_trait]
    impl LlmProvider for EchoMutProvider {
        fn provider_name(&self) -> &str {
            "echo"
        }
        fn default_model(&self) -> &str {
            "echo-model"
        }
        async fn generate(&self, _req: &LlmRequest) -> Result<LlmResponse> {
            Ok(LlmResponse::plain(
                "echo-model",
                "```python\ndef solve(x):\n    return x + 2\n```",
            ))
        }
    }

    let pcfg = PromptConfig {
        diff_based_evolution: false,
        ..PromptConfig::default()
    };
    let op = LlmVariationOperator::new(
        Arc::new(EchoMutProvider),
        PromptSampler::new(&pcfg, vec![], 1),
        pcfg,
        "echo-model",
    );
    let parent = Program {
        id: CandidateId::new(),
        run_id: RunId::from_slug("branch-paradigm"),
        parent_id: None,
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(0),
        generation: 1,
        iteration_found: 1,
        code: "def solve(x):\n    return x + 1\n".into(),
        language: "python".into(),
        code_hash: "h".into(),
        git_oid: None,
        metrics: BTreeMap::new(),
        features: BTreeMap::new(),
        eval_report: None,
        variation_op: Some(VariationOpKind::Diff),
        migrant: false,
        offspring_count: 0,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: Some("old-branch-dir".into()),
        search_mode: None,
        branch_index: Some(0),
        acceptance: AcceptanceState::SteppingStone,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    };

    // Staying on branch 0 inherits parent's paradigm.
    let same_plan = SelectionPlan {
        island_id: IslandId::new(0),
        parent_id: Some(parent.id),
        inspirations: Vec::new(),
        secondary_parents: Vec::new(),
        variation_op: VariationOpKind::FullRewrite,
        prompt_context: BTreeMap::new(),
        tpe_trial: None,
        strategy_id: None,
        mcts_node_id: None,
        branch_index: Some(0),
        heterogeneous_genesis: false,
        operator_weights: BTreeMap::new(),
    };
    let same_prop = op
        .propose(&same_plan, Some(&parent), &[], None)
        .await
        .expect("same branch propose");
    assert_eq!(same_prop.paradigm.as_deref(), Some("old-branch-dir"));

    // Switching to branch 1 must NOT carry stale parent paradigm from branch 0.
    let mut switched_plan = same_plan;
    switched_plan.branch_index = Some(1);
    let switched_prop = op
        .propose(&switched_plan, Some(&parent), &[], None)
        .await
        .expect("switched branch propose");
    assert_eq!(
        switched_prop.paradigm, None,
        "switching branches must leave paradigm unset so active_branch direction applies"
    );
}

#[tokio::test]
async fn gemini_pool_ideation_manifest_and_unknown_cost_propagation() {
    use brachis_core::storage::CostBasis;
    use brachis_core::{PromptConfig, SelectionPlan, VariationOperator};
    use brachis_llm::{
        DEFAULT_DEEP_MODEL, DEFAULT_FAST_MODEL, LlmResponse, LlmVariationOperator, PromptSampler,
        default_gemini_model_pool, extract_change_manifest,
    };

    let pool = default_gemini_model_pool();
    assert_eq!(pool.len(), 2);
    assert_eq!(pool[0].name, DEFAULT_FAST_MODEL);
    assert_eq!(pool[1].name, DEFAULT_DEEP_MODEL);
    for ep in &pool {
        assert_eq!(ep.provider.as_deref(), Some("gemini"));
        assert!(!ep.name.to_ascii_lowercase().contains("claude"));
    }

    struct ManifestMockLlm;
    #[async_trait::async_trait]
    impl LlmProvider for ManifestMockLlm {
        fn provider_name(&self) -> &str {
            "mock-unknown"
        }
        fn default_model(&self) -> &str {
            "custom-unpriced-model"
        }
        async fn generate(&self, _request: &LlmRequest) -> Result<LlmResponse> {
            Ok(LlmResponse {
                text: "CHANGE_MANIFEST: {\"target_phase_or_cluster\":\"phase:solve\",\"predicted_metric\":\"solve_net_ms\",\"predicted_direction\":\"decrease\",\"min_expected_delta_pct\":5.0,\"causal_mechanism\":\"Eliminates inner loop allocations via preallocated buffer\"}\n```python\ndef solve(x):\n    return x * 2\n```".to_owned(),
                usage: brachis_llm::LlmUsage::new(100, 40, 0),
                cost_usd: None,
                model: "custom-unpriced-model".to_owned(),
                finish_reason: Some("stop".to_owned()),
                latency_ms: 5,
                thought: None,
                raw_metadata: BTreeMap::from([(
                    "cost_basis".to_owned(),
                    serde_json::json!(CostBasis::Unknown.as_str()),
                )]),
            })
        }
    }

    let op = LlmVariationOperator::new(
        Arc::new(ManifestMockLlm),
        PromptSampler::new(&PromptConfig::default(), vec![], 7),
        PromptConfig::default(),
        "custom-unpriced-model",
    );
    let plan = SelectionPlan {
        island_id: IslandId::new(0),
        parent_id: None,
        secondary_parents: Vec::new(),
        inspirations: Vec::new(),
        variation_op: VariationOpKind::FullRewrite,
        prompt_context: BTreeMap::from([
            ("ticket_phase".to_owned(), serde_json::json!("ideation")),
            (
                "enforce_change_manifest".to_owned(),
                serde_json::json!(true),
            ),
            (
                "bound_sketch".to_owned(),
                serde_json::json!({
                    "sketch_id": "sketch_1",
                    "combined_plan": "Fuse pass and hoist invariant lookup"
                }),
            ),
        ]),
        tpe_trial: None,
        strategy_id: None,
        mcts_node_id: None,
        branch_index: None,
        heterogeneous_genesis: false,
        operator_weights: BTreeMap::new(),
    };
    let prop = op
        .propose(&plan, None, &[], None)
        .await
        .expect("propose with ideation and manifest");
    assert_eq!(prop.cost_usd, None);
    assert!(prop.require_structural_change);
    assert_eq!(
        prop.metadata.get("ticket_phase"),
        Some(&serde_json::json!("ideation"))
    );
    assert_eq!(
        prop.metadata.get("sketch_id"),
        Some(&serde_json::json!("sketch_1"))
    );
    assert_eq!(
        prop.metadata.get("cost_basis"),
        Some(&serde_json::json!("unknown"))
    );
    let manifest_val = prop
        .metadata
        .get("change_manifest")
        .expect("change_manifest extracted");
    assert_eq!(manifest_val["predicted_metric"], "solve_net_ms");
    assert!(
        extract_change_manifest(
            "```change_manifest\n{\"target_phase_or_cluster\":\"phase:a\",\"predicted_metric\":\"m\",\"causal_mechanism\":\"short\"}\n```"
        )
        .is_none()
    );
}
