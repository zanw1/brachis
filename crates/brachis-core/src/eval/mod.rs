//! Evaluation infrastructure: timing, sandboxing, JSON stdio, Python bridge, LLM-as-Judge, `make.fun`, Docker, profiler, gates, and yardstick.
pub(crate) mod bridge_telemetry;
pub mod contract;
pub mod docker;
pub mod e_detectors;
pub mod eprocess;
pub mod final_sim;
pub mod gates;
pub mod isolation;
pub mod llm_judge;
pub mod makefun;
pub mod manifest;
pub mod nonparametric;
pub mod online_fdr;
pub mod paired_gates;
pub mod pep669_profiler;
pub mod profiler;
pub mod protocol;
pub mod python_bridge;
pub(crate) mod python_bridge_report;
pub mod sandbox;
pub mod sequential_cs;
pub mod slot_pool;
pub mod soft_gate;
pub mod tiered_racing;
pub mod timing;
pub mod yardstick;
pub use docker::{DockerEvalConfig, DockerEvaluator, docker_available, docker_available_async};
pub use e_detectors::{
    CusumEDetector, DriftDetectorConfig, DriftDetectorKind, DriftRecalibrationAction,
    EValuatorConfig, EValuatorMonitor, EValuatorVerdict, ShiryaevRobertsDetector,
    sub_gaussian_mixture_e_value,
};
pub use final_sim::{
    DecomposedTiming, DecomposedTimingEstimate, FinalRegimeSpec, FinalSimulationReport,
    compute_hierarchical_pair_sigma, simulate_final_regime, simulate_final_regime_with_estimate,
    simulate_final_regime_with_paired_samples, wilson_95_interval,
};
pub use gates::{
    CompositeGate, EProcessStep, FixedSampleWelch, HardScalarRatchet, InfoClockEProcess,
    MannWhitneyResult, MannWhitneyUGate, MeasurementValidity, NullModelAblationGate,
    StatisticalPromoteGate, TukeyOutlierReport, WelchResult, classify_paired_diff_outliers,
    classify_tukey_outliers, evaluate_measurement_validity, is_champion_eligible_tier,
    is_timed_out_mid_block, mann_whitney_u, welch_ttest,
};
pub use isolation::{
    DockerResourceFlags, GlobalBenchmarkLease, HardwarePerfSnapshot, HostLoadSnapshot,
    IsolationConfig, LINUX_CHILD_PERF_ATTR_FLAGS, LinuxChildPerfCounters, LockScope,
    detect_cgroup_partition, docker_resource_args, probe_docker_cpuset_support,
    probe_linux_perf_available, resolve_lock_path, sample_hardware_perf, sample_host_load,
    unsupported_perf_snapshot, wait_for_host_load,
};
pub use llm_judge::{
    BUILTIN_LLM_SCORE_BOUNDS, LlmFeedbackEvaluator, LlmFeedbackJudge, LlmJudgeOutput,
    aggregate_judge_responses, blend_llm_feedback, is_failed_evaluation_map,
    parse_judge_json_response, strip_python_comments,
};
pub use makefun::{
    AuthorshipAudit, ComplianceReport, DEFAULT_FORBIDDEN_TOKENS, MakefunBenchReport, MakefunConfig,
    MakefunRunner, audit_code_authorship_and_blobs, check_compliance, compute_sample_stats,
    harmonic_mean, harmonic_mean_clamped, verify_compliance,
};
pub use online_fdr::{
    DEFAULT_CALIBRATOR_KAPPA, DEFAULT_EPOCH_HORIZON, ELondConfig, ELondController, ELondMode,
    ELordWealthConfig, ELordWealthController, OnlineFdrDecision, p_value_to_conservative_e_value,
};
pub use paired_gates::{
    PairedTestResult, WilcoxonResult, check_guard_metrics, paired_ttest, wilcoxon_signed_rank,
};
pub use pep669_profiler::{
    HotEdge, Pep669Mode, Pep669ProfileReport, Pep669ProfileRequest, run_pep669_profile,
};
pub use profiler::{
    HotspotEntry, ProfileSummary, parse_staged_json_hotspots, profile_python_script,
    py_spy_available,
};
pub use protocol::{JsonProtocolEvaluator, ProtocolRequest, ProtocolResponse};
pub use python_bridge::{PYTHON_BRIDGE_SCRIPT, PythonBridgeEvaluator};
pub use sandbox::{
    SandboxProfile, query_process_memory_bytes, render_bwrap_args, render_sbpl_profile,
    seatbelt_available, wrap_command,
};
pub use sequential_cs::{
    HedgedEbConfig, HedgedEbDecision, HedgedEbSequence, HedgedEbSnapshot, YuenPairedResult,
    hodges_lehmann_shift, yuen_paired_trimmed_ttest,
};
pub use slot_pool::{
    BenchmarkLeaseMode, BenchmarkSlotLease, ThreadTuningOutcome, apply_benchmark_thread_tuning,
    parse_cpuset_spec, resolve_pool_dir,
};
pub use soft_gate::{
    ConstraintDirection, DEFAULT_SOFT_GATE_CP, DEFAULT_SOFT_GATE_SMOOTH_RATIO,
    DEFAULT_SOFT_GATE_TC_RATIO, DEFAULT_SOFT_GATE_THETA, EpsilonCandidate, EpsilonSchedule,
    SignedMargin, SoftGateConfig, cmp_epsilon_lexicographic, margin_ast_growth, margin_compile_tax,
    margin_guard_metric, margin_hot_local_slots, margin_hot_local_slots_for, margin_latency_budget,
    margin_memory_budget, total_violation,
};
pub use tiered_racing::{
    ABBA_RACING_MIXTURE_LAMBDAS, ABBA_TIMING_ONLY_ENV, AKELLY_MAX_LAMBDA, AKELLY_VARIANCE_EPS,
    AbbaBlockRecord, AbbaRacingSession, AbbaRacingVerdict, AsymmetricCostPolicy,
    DEFAULT_DEADLINE_RESERVE_RATIO, DEFAULT_FUTILITY_ALPHA, DEFAULT_FUTILITY_SE_Z,
    DEFAULT_LOG_RATIO_PRIOR_SCALE, DEFAULT_MAX_ABBA_PAIRS, OracleVerificationCache, RacingTier,
    SalvagedAbbaData, ThreeWayDecision, TieredRacingConfig, compute_predictable_block_scale,
    read_salvaged_abba_blocks,
};
pub use timing::{
    BoundedTimingRunner, DecomposeOptions, DecomposeReport, NullCalibrator, ProcessSpec,
    RlimitConfig, TimedOutput, decompose_python_script, decompose_python_script_with_options,
    measure_null_entry_us, normalize_max_rss_bytes, run_timed_process_blocking, rusage_cpu_us,
    rusage_page_faults,
};
pub use yardstick::{YardstickEntry, YardstickRegistry, kendall_tau_b, spearman_rho};
