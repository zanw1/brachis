//! GitHub Copilot CLI provider with cumulative `max_ai_credits` budget tracking.

use crate::providers::{
    budget::BudgetGuard,
    http::{resolve_model, truncate_error},
    process::{check_cli_exit, run_cli_streaming},
};
use crate::traits::{LlmProvider, LlmRequest, LlmResponse, LlmUsage, backoff_delay};
use async_trait::async_trait;
use brachis_core::{BrachisError, Result};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    time::{Duration, Instant},
};
use tracing::warn;

/// Configuration for [`CopilotCliProvider`].
#[derive(Debug, Clone)]
pub struct CopilotCliConfig {
    pub binary: String,
    pub default_model: String,
    pub reasoning_effort: Option<String>,
    pub per_call_max_ai_credits: Option<f64>,
    pub allow_all_tools: bool,
    pub worktree_dir: Option<PathBuf>,
    pub timeout_secs: u64,
    pub retries: u32,
    pub retry_delay_ms: u64,
    pub budget: BudgetGuard,
}

impl Default for CopilotCliConfig {
    fn default() -> Self {
        Self {
            binary: "copilot".to_owned(),
            default_model: "auto".to_owned(),
            reasoning_effort: None,
            per_call_max_ai_credits: Some(1.0),
            allow_all_tools: false,
            worktree_dir: None,
            timeout_secs: 300,
            retries: 2,
            retry_delay_ms: 1000,
            budget: BudgetGuard::unlimited(),
        }
    }
}

/// Runs GitHub Copilot CLI (`copilot -p ...`) with credit-cap tracking.
pub struct CopilotCliProvider {
    config: CopilotCliConfig,
}

impl CopilotCliProvider {
    /// Creates a new [`CopilotCliProvider`].
    #[must_use]
    pub fn new(config: CopilotCliConfig) -> Self {
        Self { config }
    }

    /// Builds Copilot CLI arguments matching OpenEvolve's non-interactive invocation flags.
    pub fn build_args(&self, request: &LlmRequest, model: &str) -> Result<Vec<String>> {
        let prompt = request.flattened_prompt();
        let mut args = [
            "-p",
            prompt.as_str(),
            "--model",
            model,
            "--silent",
            "--no-color",
            "--no-ask-user",
            "--no-custom-instructions",
            "--disable-builtin-mcps",
        ]
        .map(str::to_owned)
        .to_vec();
        if let Some(effort) = request
            .reasoning_effort
            .as_deref()
            .or(self.config.reasoning_effort.as_deref())
        {
            if !["none", "minimal", "low", "medium", "high", "xhigh", "max"].contains(&effort) {
                return Err(BrachisError::Config(format!(
                    "invalid Copilot reasoning_effort '{effort}'"
                )));
            }
            args.extend(["--effort".to_owned(), effort.to_owned()]);
        }
        if let Some(credits) = request
            .max_budget_usd
            .or(self.config.per_call_max_ai_credits)
        {
            args.extend(["--max-ai-credits".to_owned(), format!("{credits}")]);
        }
        if self.config.allow_all_tools {
            args.push("--allow-all-tools".to_owned());
        }
        Ok(args)
    }

    async fn run_once(&self, request: &LlmRequest, model: &str) -> Result<LlmResponse> {
        let args = self.build_args(request, model)?;
        let timeout_dur = Duration::from_secs(
            request
                .timeout_secs
                .unwrap_or(self.config.timeout_secs)
                .max(1),
        );
        let (started, mut lines) = (Instant::now(), Vec::new());
        let (status, stderr) = run_cli_streaming(
            &self.config.binary,
            &args,
            self.config.worktree_dir.as_deref(),
            None,
            timeout_dur,
            "copilot",
            |l| lines.push(l.to_owned()),
        )
        .await?;
        if let Err(err) = check_cli_exit(status, &stderr, "copilot CLI") {
            self.config.budget.record_failed_attempt_usage(
                &LlmUsage::new(request.estimated_input_tokens(), 0, 0),
                None,
            );
            if let Some(c) = parse_ai_credits_used(&stderr)
                && c > 0.0
            {
                self.config.budget.record_ai_credits(c);
            }
            return Err(err);
        }
        let text = lines.join("\n").trim().to_owned();
        if text.is_empty() {
            self.config.budget.record_failed_attempt_usage(
                &LlmUsage::new(request.estimated_input_tokens(), 0, 0),
                None,
            );
            if let Some(c) = parse_ai_credits_used(&stderr)
                && c > 0.0
            {
                self.config.budget.record_ai_credits(c);
            }
            return Err(BrachisError::Llm(format!(
                "empty response from copilot CLI (stderr: {})",
                truncate_error(stderr.trim(), 300)
            )));
        }
        let credits = parse_ai_credits_used(&stderr)
            .or(request.max_budget_usd)
            .or(self.config.per_call_max_ai_credits)
            .unwrap_or(0.0);
        let out_toks = (text.len() as u64).div_ceil(4);
        Ok(LlmResponse {
            text,
            usage: LlmUsage::new(request.estimated_input_tokens(), out_toks, 0),
            cost_usd: None,
            model: model.to_owned(),
            finish_reason: Some("stop".to_owned()),
            latency_ms: started.elapsed().as_millis() as u64,
            thought: None,
            raw_metadata: BTreeMap::from([
                ("ai_credits_used".to_owned(), serde_json::json!(credits)),
                (
                    "cost_basis".to_owned(),
                    serde_json::json!(brachis_core::storage::CostBasis::Unknown.as_str()),
                ),
            ]),
        })
    }
}

#[async_trait]
impl LlmProvider for CopilotCliProvider {
    fn provider_name(&self) -> &str {
        "copilot_cli"
    }
    fn default_model(&self) -> &str {
        &self.config.default_model
    }

    async fn generate(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let model = resolve_model(request, &self.config.default_model);
        let credit_cap = request
            .max_budget_usd
            .or(self.config.per_call_max_ai_credits)
            .unwrap_or(0.0);
        let token_reservation = self
            .config
            .budget
            .reserve(request.estimated_input_tokens(), None)?;
        let credit_reservation = self.config.budget.reserve_ai_credits(credit_cap)?;
        for attempt in 0..=self.config.retries {
            match self.run_once(request, &model).await {
                Ok(resp) => {
                    let actual_credits = resp
                        .raw_metadata
                        .get("ai_credits_used")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(credit_cap);
                    token_reservation.commit(&resp.usage, None);
                    credit_reservation.settle(actual_credits);
                    return Ok(resp);
                }
                Err(err)
                    if attempt == self.config.retries
                        || matches!(err, BrachisError::Timeout(_))
                        || self.config.budget.is_exhausted() =>
                {
                    return Err(err);
                }
                Err(err) => {
                    let delay = backoff_delay(self.config.retry_delay_ms, attempt, 15_000);
                    warn!(attempt = attempt + 1, error = %err, "retrying copilot CLI call");
                    tokio::time::sleep(delay).await;
                }
            }
        }
        Err(BrachisError::Llm(
            "copilot CLI retries exhausted".to_owned(),
        ))
    }
}

fn parse_ai_credits_used(stderr: &str) -> Option<f64> {
    stderr.lines().find_map(|line| {
        if !line.to_ascii_lowercase().contains("credit") {
            return None;
        }
        let val = line
            .split_once(':')?
            .1
            .split_whitespace()
            .next()?
            .trim_matches(',')
            .parse::<f64>()
            .ok()?;
        (val.is_finite() && val >= 0.0).then_some(val)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::budget::BudgetLimits;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    #[cfg(unix)]
    #[tokio::test]
    async fn copilot_cli_reserves_commits_and_records_failed_attempt_tokens() {
        let dir = std::env::temp_dir().join(format!(
            "evolve-copilot-budget-{}",
            uuid::Uuid::now_v7().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let ok_script = dir.join("copilot_ok.sh");
        std::fs::write(&ok_script, "#!/bin/sh\nprintf 'hello world\\n'\n").expect("write ok");
        std::fs::set_permissions(&ok_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod ok");

        let budget = BudgetGuard::new(BudgetLimits {
            max_total_tokens: Some(10_000),
            max_budget_usd: None,
            max_ai_credits: Some(5.0),
        });
        let req = LlmRequest::single_turn("auto", None, "optimize this function");
        let est = req.estimated_input_tokens();
        let ok_provider = CopilotCliProvider::new(CopilotCliConfig {
            binary: ok_script.display().to_string(),
            retries: 0,
            budget: budget.clone(),
            ..CopilotCliConfig::default()
        });
        let resp = ok_provider.generate(&req).await.expect("ok call");
        let snap = budget.snapshot();
        assert_eq!(snap.spent_tokens, resp.usage.effective_total_tokens());
        assert_eq!(snap.reserved_tokens, 0);
        assert_eq!(snap.calls_completed, 1);

        let fail_script = dir.join("copilot_fail.sh");
        std::fs::write(&fail_script, "#!/bin/sh\nexit 1\n").expect("write fail");
        std::fs::set_permissions(&fail_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fail");
        let fail_budget = BudgetGuard::new(BudgetLimits {
            max_total_tokens: Some(10_000),
            max_budget_usd: None,
            max_ai_credits: Some(5.0),
        });
        let fail_provider = CopilotCliProvider::new(CopilotCliConfig {
            binary: fail_script.display().to_string(),
            retries: 0,
            budget: fail_budget.clone(),
            ..CopilotCliConfig::default()
        });
        let _err = fail_provider.generate(&req).await.expect_err("fail call");
        let fsnap = fail_budget.snapshot();
        assert_eq!(fsnap.spent_tokens, est);
        assert_eq!(fsnap.reserved_tokens, 0);
        assert_eq!(fsnap.calls_completed, 0);

        let empty_script = dir.join("copilot_empty.sh");
        std::fs::write(&empty_script, "#!/bin/sh\nexit 0\n").expect("write empty");
        std::fs::set_permissions(&empty_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod empty");
        let empty_budget = BudgetGuard::new(BudgetLimits {
            max_total_tokens: Some(10_000),
            max_budget_usd: None,
            max_ai_credits: Some(5.0),
        });
        let empty_provider = CopilotCliProvider::new(CopilotCliConfig {
            binary: empty_script.display().to_string(),
            retries: 0,
            budget: empty_budget.clone(),
            ..CopilotCliConfig::default()
        });
        let _err = empty_provider.generate(&req).await.expect_err("empty call");
        let esnap = empty_budget.snapshot();
        assert_eq!(esnap.spent_tokens, est);
        assert_eq!(esnap.reserved_tokens, 0);
        assert_eq!(esnap.calls_completed, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
