//! Multi-armed bandit schedulers ported from ShinkaEvolve and AdaEvolve sharing [`BanditCore`].

macro_rules! impl_deref_core {
    ($ty:ident) => {
        impl<ArmId> std::ops::Deref for $ty<ArmId> {
            type Target = crate::selection::bandit::BanditCore<ArmId>;
            fn deref(&self) -> &Self::Target {
                &self.core
            }
        }
        impl<ArmId> std::ops::DerefMut for $ty<ArmId> {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.core
            }
        }
    };
}

mod asymmetric_ucb;
mod codec;
mod core;
mod decayed_ucb;
mod fixed_weighted;
mod reliability;
mod thompson;

pub use asymmetric_ucb::AsymmetricUcb;
pub(crate) use codec::encode_f64_tagged;
pub use codec::{
    BanditStateCodec, SHINKA_STATE_FORMAT, SHINKA_STATE_VERSION, logadd, logdiffexp, logexpm1,
};
pub use core::BanditCore;
pub use decayed_ucb::DecayedMagnitudeUcb;
pub use fixed_weighted::FixedWeighted;
pub use reliability::ReliabilityTracker;
pub use thompson::ThompsonSampler;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::ArmScheduler;

    #[test]
    fn strict_json_codec_preserves_nan_arm_name() {
        let mut bandit = AsymmetricUcb::new(
            vec!["alpha".to_owned(), "NaN".to_owned()],
            vec!["alpha".to_owned(), "NaN".to_owned()],
            7,
        );
        let json = bandit.export_state().unwrap();
        assert_eq!(json["format"], "shinka-bandit-state");
        assert_eq!(json["version"], 2);
        assert_eq!(json["state"]["arm_names"][1], "NaN");
        let nf = json["non_finite_fields"].as_array().unwrap();
        assert!(nf.iter().any(|v| v == "s"));
        assert!(!nf.iter().any(|v| v == "arm_names"));
        bandit.import_state(&json).unwrap();
    }
}
