//! Hydra submodular specialist portfolio management, residual CART bottleneck analysis,
//! and exact cost-sensitive decision-tree dispatcher synthesis.

pub mod dispatcher;
pub mod hydra;
pub mod residual_cart;

pub use dispatcher::{
    DispatchTargetLang, DispatchTreeNode, DispatcherConfig, DispatcherSynthesizer,
    SynthesizedDispatcher,
};
pub use hydra::{
    AdmissionOutcome, DEFAULT_MAX_PORTFOLIO_SIZE, DEFAULT_MIN_VBS_GAIN_RATIO, HydraConfig,
    HydraPortfolio, MAX_PORTFOLIO_SIZE, PortfolioEvaluation, PortfolioMember,
    costs_from_task_scores,
};
pub use residual_cart::{InstanceObservation, ResidualCartAnalyzer, ResidualCluster};
