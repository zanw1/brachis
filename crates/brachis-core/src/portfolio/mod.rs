//! Hydra submodular specialist portfolio management, residual CART bottleneck analysis,
//! and exact cost-sensitive decision-tree dispatcher synthesis.

pub mod autofolio;
pub mod dispatcher;
mod dispatcher_emit;
mod dispatcher_solver;
pub mod hydra;
pub mod residual_cart;

pub use autofolio::{
    AutoFolioConfig, AutoFolioCvReport, AutoFolioModel, PairwiseVoter, evaluate_autofolio_loocv,
    fit_autofolio,
};

pub use dispatcher::{
    DispatchTargetLang, DispatchTreeNode, DispatcherConfig, DispatcherSynthesizer,
    MIN_VBS_GAP_FOR_DISPATCH, RELAXED_SMALL_SAMPLE_CV_FACTOR, SINGLE_SOLVER_DOMINANT_NOTICE,
    STRICT_LARGE_SAMPLE_CV_FACTOR, SynthesizedDispatcher, costs_from_per_file_value,
    derive_basic_instance_features, emit_inlined_autofolio_single_file, emit_inlined_single_file,
    emit_inlined_single_file_python, emit_inlined_single_file_rust,
};
pub use hydra::{
    AdmissionOutcome, DEFAULT_MAX_PORTFOLIO_SIZE, DEFAULT_MIN_VBS_GAIN_RATIO, HydraConfig,
    HydraPortfolio, MAX_PORTFOLIO_SIZE, PortfolioEvaluation, PortfolioMember,
    costs_from_task_scores,
};
pub use residual_cart::{InstanceObservation, ResidualCartAnalyzer, ResidualCluster};
