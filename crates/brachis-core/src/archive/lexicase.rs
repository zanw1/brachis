//! OpenEvolve `EpsilonLexicaseSelector` (La Cava et al., arXiv:1905.13266) with MAD
//! automatic epsilon, exact integer path, overflow-safe median, and RNG checkpointing.
//!
//! Ported from `references/openevolve/openevolve/lexicase.py`.

use std::collections::BTreeMap;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};
use crate::model::CandidateId;

/// Optimization direction for one lexicase test case metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricDirection {
    Min,
    Max,
}

/// Configured case metric and optimization direction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LexicaseCase {
    pub metric: String,
    pub direction: MetricDirection,
}

/// Epsilon calculation mode matching OpenEvolve (including exact `FixedInt` beyond `2^53`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "value", rename_all = "snake_case")]
pub enum EpsilonMode {
    Fixed(f64),
    FixedInt(i128),
    Mad,
}

/// Numeric value allowing exact integer comparisons beyond `2^53`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MetricValue {
    Int(i128),
    Float(f64),
}

impl From<f64> for MetricValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}
impl From<i64> for MetricValue {
    fn from(v: i64) -> Self {
        Self::Int(i128::from(v))
    }
}

/// Serializable checkpoint of [`EpsilonLexicaseSelector`] RNG state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LexicaseState {
    pub seed: [u8; 32],
    pub word_pos: u128,
    pub stream: u64,
}

/// Stateful deterministic epsilon-lexicase selector owning an isolated RNG.
#[derive(Debug, Clone)]
pub struct EpsilonLexicaseSelector {
    cases: Vec<LexicaseCase>,
    epsilon_mode: EpsilonMode,
    rng: ChaCha8Rng,
}

impl EpsilonLexicaseSelector {
    /// Creates a selector from cases, epsilon mode, and deterministic seed.
    #[must_use]
    pub fn new(cases: Vec<LexicaseCase>, epsilon_mode: EpsilonMode, seed: u64) -> Self {
        Self {
            cases,
            epsilon_mode,
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Returns the configured lexicase test cases.
    #[must_use]
    pub fn cases(&self) -> &[LexicaseCase] {
        &self.cases
    }

    /// Returns the configured epsilon calculation mode.
    #[must_use]
    pub const fn epsilon_mode(&self) -> EpsilonMode {
        self.epsilon_mode
    }

    /// Selects one parent ID from `f64` per-metric maps, or `None` when empty.
    pub fn select(
        &mut self,
        cands: &BTreeMap<CandidateId, BTreeMap<String, f64>>,
    ) -> Option<CandidateId> {
        let (mut surv, order) = self.start(cands.keys().copied())?;
        if surv.len() == 1 {
            return Some(surv[0]);
        }
        for case in &order {
            surv = filter_float_case(surv, case, self.epsilon_mode, |id| {
                cands.get(&id).and_then(|m| m.get(&case.metric)).copied()
            });
            if surv.len() == 1 {
                return Some(surv[0]);
            }
        }
        Some(surv[self.rng.random_range(0..surv.len())])
    }

    /// Selects using exact `i128` comparisons when integer metrics are supplied.
    pub fn select_exact(
        &mut self,
        cands: &BTreeMap<CandidateId, BTreeMap<String, MetricValue>>,
    ) -> Option<CandidateId> {
        let (mut surv, order) = self.start(cands.keys().copied())?;
        if surv.len() == 1 {
            return Some(surv[0]);
        }
        for case in &order {
            let mut iv = Vec::with_capacity(surv.len());
            let mut all_int = true;
            for &id in &surv {
                match cands.get(&id).and_then(|m| m.get(&case.metric)).copied() {
                    Some(MetricValue::Int(i)) => iv.push(Some(i)),
                    None => iv.push(None),
                    Some(MetricValue::Float(_)) => {
                        all_int = false;
                        break;
                    }
                }
            }
            if all_int {
                let mut fi: Vec<i128> = iv.iter().filter_map(|&v| v).collect();
                if fi.is_empty() {
                    continue;
                }
                let is_min = case.direction == MetricDirection::Min;
                let best = if is_min {
                    *fi.iter().min().unwrap()
                } else {
                    *fi.iter().max().unwrap()
                };
                let eps: u128 = match self.epsilon_mode {
                    EpsilonMode::Fixed(e) => {
                        if e.is_finite() {
                            e.max(0.0).floor() as u128
                        } else {
                            u128::MAX
                        }
                    }
                    EpsilonMode::FixedInt(e) => e.max(0) as u128,
                    EpsilonMode::Mad => mad_floor_u128(&mut fi),
                };
                surv = surv
                    .into_iter()
                    .zip(iv)
                    .filter_map(|(id, ov)| {
                        let v = ov?;
                        let keep = if is_min {
                            v <= best || v.abs_diff(best) <= eps
                        } else {
                            v >= best || best.abs_diff(v) <= eps
                        };
                        keep.then_some(id)
                    })
                    .collect();
            } else {
                surv = filter_float_case(surv, case, self.epsilon_mode, |id| {
                    cands
                        .get(&id)
                        .and_then(|m| m.get(&case.metric))
                        .copied()
                        .map(|mv| match mv {
                            MetricValue::Int(i) => i as f64,
                            MetricValue::Float(f) => f,
                        })
                });
            }
            if surv.len() == 1 {
                return Some(surv[0]);
            }
        }
        Some(surv[self.rng.random_range(0..surv.len())])
    }

    fn start(
        &mut self,
        iter: impl Iterator<Item = CandidateId>,
    ) -> Option<(Vec<CandidateId>, Vec<LexicaseCase>)> {
        let mut ids: Vec<CandidateId> = iter.collect();
        if ids.is_empty() {
            return None;
        }
        if ids.len() > 1 {
            ids.sort();
        }
        let mut order = self.cases.clone();
        for i in (1..order.len()).rev() {
            order.swap(i, self.rng.random_range(0..=i));
        }
        Some((ids, order))
    }

    /// Exports the selector's RNG state for deterministic checkpointing.
    pub fn get_state(&self) -> LexicaseState {
        LexicaseState {
            seed: self.rng.get_seed(),
            word_pos: self.rng.get_word_pos(),
            stream: self.rng.get_stream(),
        }
    }

    /// Restores the selector's RNG state.
    pub fn set_state(&mut self, st: &LexicaseState) -> Result<()> {
        let mut rng = ChaCha8Rng::from_seed(st.seed);
        rng.set_stream(st.stream);
        rng.set_word_pos(st.word_pos);
        self.rng = rng;
        Ok(())
    }

    /// Exports selector state as strict JSON.
    pub fn export_json(&self) -> Result<serde_json::Value> {
        Ok(serde_json::to_value(self.get_state())?)
    }

    /// Restores selector state from JSON produced by [`Self::export_json`].
    pub fn import_json(&mut self, val: &serde_json::Value) -> Result<()> {
        let st: LexicaseState = serde_json::from_value(val.clone())
            .map_err(|e| BrachisError::Validation(format!("invalid lexicase state: {e}")))?;
        self.set_state(&st)
    }
}

fn filter_float_case(
    surv: Vec<CandidateId>,
    case: &LexicaseCase,
    mode: EpsilonMode,
    mut fetch: impl FnMut(CandidateId) -> Option<f64>,
) -> Vec<CandidateId> {
    let (mut errors, mut finite) = (
        Vec::with_capacity(surv.len()),
        Vec::with_capacity(surv.len()),
    );
    for &id in &surv {
        let err = fetch(id).filter(|v| v.is_finite()).map(|v| {
            if case.direction == MetricDirection::Min {
                v
            } else {
                -v
            }
        });
        if let Some(e) = err {
            finite.push(e);
        }
        errors.push((id, err));
    }
    if finite.is_empty() {
        return surv;
    }
    let best = finite.iter().copied().fold(f64::INFINITY, f64::min);
    let eps = match mode {
        EpsilonMode::Fixed(e) => e.max(0.0),
        EpsilonMode::FixedInt(e) => e.max(0) as f64,
        EpsilonMode::Mad => {
            let center = median_overflow_safe(&mut finite);
            let mut devs: Vec<f64> = finite.iter().map(|&e| (e - center).abs()).collect();
            median_overflow_safe(&mut devs)
        }
    };
    let thresh = best + eps;
    errors
        .into_iter()
        .filter_map(|(id, oe)| (thresh == f64::INFINITY || oe? <= thresh).then_some(id))
        .collect()
}

/// Overflow-safe median matching OpenEvolve `lo / 2 + hi / 2`.
pub fn median_overflow_safe(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let (n, mid) = (values.len(), values.len() / 2);
    if n % 2 == 1 {
        values[mid]
    } else {
        values[mid - 1] / 2.0 + values[mid] / 2.0
    }
}

fn mad_floor_u128(values: &mut [i128]) -> u128 {
    values.sort();
    let (n, mid) = (values.len(), values.len() / 2);
    let (a, b) = if n % 2 == 1 {
        (values[mid], values[mid])
    } else {
        (values[mid - 1], values[mid])
    };
    let gap = a.abs_diff(b);
    let mid_floor = a.wrapping_add_unsigned(gap / 2);
    let half = gap & 1;
    let mut devs: Vec<u128> = values
        .iter()
        .map(|&v| {
            if v <= mid_floor {
                mid_floor.abs_diff(v)
            } else {
                v.abs_diff(mid_floor) - half
            }
        })
        .collect();
    devs.sort();
    if n % 2 == 1 {
        devs[mid]
    } else {
        let (x, y) = (devs[mid - 1], devs[mid]);
        (x & y) + ((x ^ y) >> 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_id(n: u128) -> CandidateId {
        CandidateId::from_uuid(uuid::Uuid::from_u128(n))
    }

    #[test]
    fn mad_epsilon_selects_specialists_and_saves_state() {
        let cases = vec![
            LexicaseCase {
                metric: "t1".into(),
                direction: MetricDirection::Max,
            },
            LexicaseCase {
                metric: "t2".into(),
                direction: MetricDirection::Max,
            },
        ];
        let (a, b) = (mk_id(1), mk_id(2));
        let cands = BTreeMap::from([
            (a, BTreeMap::from([("t1".into(), 10.0), ("t2".into(), 0.0)])),
            (b, BTreeMap::from([("t1".into(), 0.0), ("t2".into(), 10.0)])),
        ]);
        let mut sel = EpsilonLexicaseSelector::new(cases.clone(), EpsilonMode::Mad, 7);
        let saved = sel.get_state();
        let seq1: Vec<_> = (0..10).map(|_| sel.select(&cands)).collect();
        let mut sel2 = EpsilonLexicaseSelector::new(cases, EpsilonMode::Mad, 999);
        sel2.set_state(&saved).unwrap();
        let seq2: Vec<_> = (0..10).map(|_| sel2.select(&cands)).collect();
        assert_eq!(seq1, seq2);
        assert!(seq1.contains(&Some(a)) && seq1.contains(&Some(b)));
    }

    #[test]
    fn exact_integer_path_preserves_precision_beyond_f64() {
        let cases = vec![LexicaseCase {
            metric: "err".into(),
            direction: MetricDirection::Min,
        }];
        let base = 1i128 << 54;
        let (a, b) = (mk_id(1), mk_id(2));
        let cands = BTreeMap::from([
            (a, BTreeMap::from([("err".into(), MetricValue::Int(base))])),
            (
                b,
                BTreeMap::from([("err".into(), MetricValue::Int(base + 1))]),
            ),
        ]);
        let mut sel = EpsilonLexicaseSelector::new(cases, EpsilonMode::Fixed(0.0), 1);
        assert_eq!(sel.select_exact(&cands), Some(a));
    }
}
