//! Built-in model pricing table (ported from ShinkaEvolve `pricing.csv`) with override support.

use crate::traits::LlmUsage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Per-million-token pricing entry for a single model identifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPricing {
    /// USD per 1M input tokens (tier 1 / default).
    pub input_per_million: f64,
    /// USD per 1M output tokens (including thinking tokens billed as output).
    pub output_per_million: f64,
    #[serde(default)]
    pub input_tier2_per_million: Option<f64>,
    #[serde(default)]
    pub output_tier2_per_million: Option<f64>,
    #[serde(default)]
    pub tier_threshold: Option<u64>,
    #[serde(default)]
    pub cache_read_per_million: Option<f64>,
    #[serde(default)]
    pub cache_write_per_million: Option<f64>,
    #[serde(default)]
    pub is_reasoning: bool,
    #[serde(default)]
    pub think_temp_fixed: bool,
}

impl ModelPricing {
    const fn flat(input: f64, output: f64, is_reasoning: bool, think_temp_fixed: bool) -> Self {
        Self {
            input_per_million: input,
            output_per_million: output,
            input_tier2_per_million: None,
            output_tier2_per_million: None,
            tier_threshold: None,
            cache_read_per_million: None,
            cache_write_per_million: None,
            is_reasoning,
            think_temp_fixed,
        }
    }
    const fn tiered(
        input: f64,
        output: f64,
        input2: f64,
        output2: f64,
        threshold: u64,
        is_reasoning: bool,
        think_temp_fixed: bool,
    ) -> Self {
        Self {
            input_per_million: input,
            output_per_million: output,
            input_tier2_per_million: Some(input2),
            output_tier2_per_million: Some(output2),
            tier_threshold: Some(threshold),
            cache_read_per_million: None,
            cache_write_per_million: None,
            is_reasoning,
            think_temp_fixed,
        }
    }
}

/// Pricing catalog supporting built-in entries, prefix fallback, and config overrides.
#[derive(Debug, Clone)]
pub struct PricingTable {
    entries: BTreeMap<String, ModelPricing>,
    overrides: BTreeMap<String, ModelPricing>,
}

impl Default for PricingTable {
    fn default() -> Self {
        Self::built_in()
    }
}

impl PricingTable {
    /// Constructs a pricing table pre-populated with ShinkaEvolve and common provider rates.
    #[must_use]
    pub fn built_in() -> Self {
        let (f, t) = (ModelPricing::flat, ModelPricing::tiered);
        let rows: &[(&str, ModelPricing)] = &[
            ("claude-fable-5-2", f(8.0, 40.0, true, true)),
            ("claude-fable-5-1", f(10.0, 50.0, true, true)),
            ("claude-opus-5-6", f(4.0, 20.0, true, true)),
            ("claude-sonnet-5-6", f(2.0, 10.0, true, true)),
            ("claude-opus-5-5", f(4.0, 20.0, true, true)),
            ("claude-sonnet-5-5", f(2.0, 10.0, true, true)),
            (
                "claude-haiku-5-5",
                t(0.1, 0.5, 0.5, 2.5, 100_000, true, true),
            ),
            ("claude-3-5-haiku-20241022", f(0.8, 4.0, false, false)),
            ("claude-3-5-sonnet-20241022", f(3.0, 15.0, false, false)),
            ("claude-3-opus-20240229", f(15.0, 75.0, false, false)),
            ("claude-3-7-sonnet-20250219", f(3.0, 15.0, true, true)),
            ("claude-4-sonnet-20250514", f(3.0, 15.0, true, true)),
            (
                "claude-sonnet-4-5-20250929",
                t(3.0, 15.0, 6.0, 22.5, 200_000, true, true),
            ),
            ("claude-haiku-4-5-20251001", f(1.0, 5.0, true, true)),
            ("claude-opus-4-5-20251101", f(5.0, 25.0, true, true)),
            ("claude-opus-4-8", f(5.0, 25.0, false, false)),
            ("claude-opus-4-7", f(5.0, 25.0, false, false)),
            (
                "claude-opus-4-6",
                t(5.0, 25.0, 10.0, 37.5, 200_000, true, true),
            ),
            (
                "claude-sonnet-4-6",
                t(3.0, 15.0, 6.0, 22.5, 200_000, true, true),
            ),
            (
                "gpt-6-astra",
                t(10.0, 50.0, 20.0, 75.0, 272_000, true, true),
            ),
            ("gpt-6.1-sol", t(2.0, 10.0, 4.0, 15.0, 272_000, true, true)),
            ("gpt-6.1-terra", t(1.0, 5.0, 2.0, 7.5, 272_000, true, true)),
            ("gpt-6-luna", t(0.1, 0.5, 0.2, 0.75, 272_000, true, true)),
            ("o1", f(15.0, 60.0, true, true)),
            ("o3-mini-2025-01-31", f(1.1, 4.4, true, true)),
            ("o3-mini", f(1.1, 4.4, true, true)),
            ("o3-2025-04-16", f(2.0, 8.0, true, true)),
            ("o4-mini-2025-04-16", f(1.1, 4.4, true, true)),
            ("o4-mini", f(1.1, 4.4, true, true)),
            ("gpt-4.5-preview-2025-02-27", f(75.0, 150.0, false, false)),
            ("gpt-4.1", f(2.0, 8.0, false, false)),
            ("gpt-4.1-mini", f(0.4, 1.6, false, false)),
            ("gpt-4.1-nano", f(0.1, 0.4, false, false)),
            ("gpt-4o", f(2.5, 10.0, false, false)),
            ("gpt-4o-mini", f(0.15, 0.6, false, false)),
            ("gpt-5.5", t(5.0, 30.0, 10.0, 45.0, 272_000, true, true)),
            (
                "gpt-5.5-pro",
                t(30.0, 180.0, 60.0, 270.0, 272_000, true, true),
            ),
            ("gpt-5.4", t(2.5, 15.0, 5.0, 22.5, 272_000, true, false)),
            (
                "gpt-5.4-pro",
                t(30.0, 180.0, 60.0, 270.0, 272_000, true, true),
            ),
            ("gpt-5.4-mini", f(0.75, 4.5, true, false)),
            ("gpt-5.4-nano", f(0.2, 1.25, true, false)),
            ("gpt-5.3-codex", f(1.75, 14.0, true, false)),
            ("gpt-5.2-codex", f(1.75, 14.0, true, true)),
            ("gpt-5.2", f(1.75, 14.0, true, false)),
            ("gpt-5.2-pro", f(21.0, 168.0, true, true)),
            ("gpt-5.1-codex", f(1.25, 10.0, true, true)),
            ("gpt-5.1-codex-max", f(1.25, 10.0, true, true)),
            ("gpt-5.1-codex-mini", f(0.25, 2.0, true, true)),
            ("gpt-5.1", f(1.25, 10.0, true, false)),
            ("gpt-5", f(1.25, 10.0, true, true)),
            ("gpt-5-mini", f(0.25, 2.0, true, true)),
            ("gpt-5-nano", f(0.05, 0.4, true, true)),
            ("deepseek-chat", f(0.14, 0.28, false, false)),
            ("deepseek-reasoner", f(0.14, 0.28, true, false)),
            ("deepseek-v4-flash", f(0.15, 0.6, true, false)),
            ("deepseek-v4-pro", f(0.66, 1.98, true, false)),
            ("gemini-4-carbon", f(4.0, 20.0, true, false)),
            ("gemini-4-neon", f(3.0, 15.0, true, false)),
            ("gemini-4-argon", f(4.0, 20.0, true, false)),
            ("gemini-4-hydrogen", f(1.5, 7.5, true, false)),
            ("gemini-3.8-flash", f(0.75, 3.75, true, false)),
            ("gemini-3.7-flash", f(0.75, 3.75, true, false)),
            ("gemini-3.6-flash", f(0.75, 3.75, true, false)),
            ("gemini-3.5-flash", f(1.5, 9.0, true, false)),
            ("gemini-3.5-flash-lite", f(0.3, 2.5, true, false)),
            ("gemini-3-flash-preview", f(0.5, 3.0, true, false)),
            (
                "gemini-3-pro-preview",
                t(2.0, 12.0, 4.0, 18.0, 200_000, true, false),
            ),
            (
                "gemini-3.1-pro-preview",
                t(2.0, 12.0, 4.0, 18.0, 200_000, true, false),
            ),
            ("gemini-3.1-flash-lite-preview", f(0.25, 1.5, true, false)),
            (
                "gemini-2.5-pro",
                t(1.25, 10.0, 2.5, 15.0, 200_000, true, false),
            ),
            ("gemini-2.5-flash", f(0.3, 2.5, true, false)),
            ("gemini-2.5-flash-lite", f(0.1, 0.4, true, false)),
            ("qwen/qwen3-coder", f(0.3, 1.0, false, false)),
            ("qwen/qwen3-235b-a22b-2507", f(0.14, 0.8, false, false)),
            ("qwen/qwen3-32b", f(0.08, 0.28, true, true)),
            ("openai/gpt-oss-120b", f(0.15, 0.6, true, true)),
            ("z-ai/glm-4.6", f(0.5, 2.0, true, true)),
            ("moonshotai/kimi-k2-0905", f(0.6, 2.5, false, false)),
            ("moonshotai/kimi-k2-thinking", f(0.6, 2.5, true, true)),
            ("text-embedding-3-small", f(0.02, 0.0, false, false)),
            ("text-embedding-3-large", f(0.13, 0.0, false, false)),
        ];
        Self {
            entries: rows
                .iter()
                .map(|(k, v)| ((*k).to_owned(), v.clone()))
                .collect(),
            overrides: BTreeMap::new(),
        }
    }

    /// Inserts or replaces a user-configured pricing override for `model`.
    pub fn set_override(&mut self, model: impl Into<String>, pricing: ModelPricing) {
        self.overrides
            .insert(normalize_model_key(&model.into()), pricing);
    }

    /// Looks up pricing with overrides taking precedence, then exact match, bare name, and longest prefix.
    #[must_use]
    pub fn lookup(&self, model: &str) -> Option<&ModelPricing> {
        let key = normalize_model_key(model);
        let bare = key.rsplit('/').next().unwrap_or(&key);
        self.overrides
            .get(&key)
            .or_else(|| self.entries.get(&key))
            .or_else(|| self.overrides.get(bare))
            .or_else(|| self.entries.get(bare))
            .or_else(|| {
                self.overrides
                    .iter()
                    .chain(self.entries.iter())
                    .filter(|(k, _)| bare.starts_with(k.as_str()))
                    .max_by_key(|(k, _)| k.len())
                    .map(|(_, v)| v)
            })
    }

    /// Computes USD cost for `usage` on `model`; returns `None` when pricing is unknown.
    #[must_use]
    pub fn calculate_cost(&self, model: &str, usage: &LlmUsage) -> Option<f64> {
        let p = self.lookup(model)?;
        let prompt = usage
            .input_tokens
            .saturating_add(usage.cache_read_tokens)
            .saturating_add(usage.cache_write_tokens);
        let t2 = p.tier_threshold.is_some_and(|th| prompt > th);
        let in_rate = if t2 {
            p.input_tier2_per_million.unwrap_or(p.input_per_million)
        } else {
            p.input_per_million
        };
        let out_rate = if t2 {
            p.output_tier2_per_million.unwrap_or(p.output_per_million)
        } else {
            p.output_per_million
        };
        let cr_rate = p.cache_read_per_million.unwrap_or(in_rate * 0.1);
        let cw_rate = p.cache_write_per_million.unwrap_or(in_rate * 1.25);
        Some(
            ((usage.input_tokens as f64) * in_rate
                + (usage.cache_read_tokens as f64) * cr_rate
                + (usage.cache_write_tokens as f64) * cw_rate
                + (usage.output_tokens.max(usage.thinking_tokens) as f64) * out_rate)
                / 1_000_000.0,
        )
    }

    /// Estimates a conservative upper-bound cost in USD before dispatching an API request; returns `None` when pricing is unknown.
    #[must_use]
    pub fn estimate_cost(
        &self,
        model: &str,
        est_input_tokens: u64,
        max_output_tokens: u64,
    ) -> Option<f64> {
        self.calculate_cost(
            model,
            &LlmUsage::new(est_input_tokens, max_output_tokens, 0),
        )
    }

    /// Returns `true` for OpenAI reasoning families that reject `temperature`/`top_p` and use `max_completion_tokens`.
    #[must_use]
    pub fn is_openai_reasoning_model(model: &str) -> bool {
        let key = normalize_model_key(model);
        let bare = key.rsplit('/').next().unwrap_or(&key);
        [
            "o1-",
            "o1",
            "o3-",
            "o3",
            "o4-",
            "gpt-5-",
            "gpt-5",
            "gpt-6-",
            "gpt-6",
            "gpt-oss-120b",
            "gpt-oss-20b",
        ]
        .iter()
        .any(|p| bare.starts_with(p))
    }
}

fn normalize_model_key(model: &str) -> String {
    model.trim().to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculates_flat_and_tiered_costs() {
        let table = PricingTable::built_in();
        let t1 = table
            .calculate_cost("gemini-2.5-pro", &LlmUsage::new(100_000, 10_000, 0))
            .expect("known tier 1 pricing");
        assert!((t1 - (0.125 + 0.1)).abs() < 1e-9);
        let t2 = table
            .calculate_cost("gemini-2.5-pro", &LlmUsage::new(250_000, 10_000, 0))
            .expect("known tier 2 pricing");
        assert!((t2 - (0.625 + 0.15)).abs() < 1e-9);
    }

    #[test]
    fn supports_overrides_and_unknown_models() {
        let mut table = PricingTable::built_in();
        let usage = LlmUsage::new(1_000_000, 1_000_000, 0);
        assert_eq!(table.calculate_cost("local-mlx-model", &usage), None);
        assert_eq!(
            table.estimate_cost("local-mlx-model", 1_000_000, 1_000_000),
            None
        );
        table.set_override(
            "local-mlx-model",
            ModelPricing::flat(0.5, 1.5, false, false),
        );
        let overridden = table
            .calculate_cost("local-mlx-model", &usage)
            .expect("override pricing");
        assert!((overridden - 2.0).abs() < 1e-9);
    }

    #[test]
    fn detects_openai_reasoning_models_with_prefix() {
        assert!(PricingTable::is_openai_reasoning_model("openai/o3-mini"));
        assert!(PricingTable::is_openai_reasoning_model("gpt-5.3-codex"));
        assert!(!PricingTable::is_openai_reasoning_model("gpt-4.1-mini"));
    }
}
