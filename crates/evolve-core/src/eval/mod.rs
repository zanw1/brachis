//! Evaluation infrastructure: timing, sandboxing, JSON stdio, Python bridge, LLM-as-Judge, `make.fun`, Docker, profiler, gates, and yardstick.
pub mod docker;
pub mod gates;
pub mod llm_judge;
pub mod makefun;
pub mod profiler;
pub mod protocol;
pub mod python_bridge;
pub mod sandbox;
pub mod timing;
pub mod yardstick;
pub use docker::{DockerEvalConfig, DockerEvaluator, docker_available, docker_available_async};
pub use gates::{
    CompositeGate, EProcessStep, FixedSampleWelch, HardScalarRatchet, InfoClockEProcess,
    MannWhitneyResult, MannWhitneyUGate, NullModelAblationGate, StatisticalPromoteGate,
    WelchResult, mann_whitney_u, welch_ttest,
};
pub use llm_judge::{
    BUILTIN_LLM_SCORE_BOUNDS, LlmFeedbackEvaluator, LlmFeedbackJudge, LlmJudgeOutput,
    aggregate_judge_responses, blend_llm_feedback, is_failed_evaluation_map,
    parse_judge_json_response, strip_python_comments,
};
pub use makefun::{
    ComplianceReport, DEFAULT_FORBIDDEN_TOKENS, MakefunBenchReport, MakefunConfig, MakefunRunner,
    check_compliance, compute_sample_stats, harmonic_mean, harmonic_mean_clamped, verify_compliance,
};
pub use profiler::{HotspotEntry, ProfileSummary, parse_staged_json_hotspots, profile_python_script, py_spy_available};
pub use protocol::{JsonProtocolEvaluator, ProtocolRequest, ProtocolResponse};
pub use python_bridge::{PYTHON_BRIDGE_SCRIPT, PythonBridgeEvaluator};
pub use sandbox::{SandboxProfile, query_process_memory_bytes, render_sbpl_profile, seatbelt_available, wrap_command};
pub use timing::{
    BoundedTimingRunner, DecomposeReport, NullCalibrator, ProcessSpec, RlimitConfig, TimedOutput,
    decompose_python_script, measure_null_entry_us, normalize_max_rss_bytes,
    run_timed_process_blocking, rusage_cpu_us,
};
pub use yardstick::{YardstickEntry, YardstickRegistry, kendall_tau_b, spearman_rho};
