//! Unified immutable [`GateReceipt`] combining PreGate diagnostics, acceptance layer decisions,
//! Takahama-Sakai soft-constraint margins, AHE attribution verdicts, and counterfactual TCI hunks.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::Result;
use crate::eval::SignedMargin;
use crate::model::{AcceptanceLayers, CandidateId, GateDecision, PreGateVerdict, RunId};
use crate::traits::ArchiveIndex;

use super::attribution::AttributionVerdict;
use super::gate_diagnostics::GateDiagnosticEntry;
use super::handle::EngineHandle;
use super::tci_attribution::{
    HunkTciAttribution, TciAttributionReport, compute_counterfactual_tci, estimate_source_violation,
};
use super::types::GATE_RECEIPTS_STATE_KEY;

/// Maximum number of recent [`GateReceipt`] records persisted in the SQLite receipt ring.
pub const MAX_PERSISTED_GATE_RECEIPTS: usize = 128;

/// Ledger event kind emitted whenever a [`GateReceipt`] is recorded.
pub const EVENT_GATE_RECEIPT_RECORDED: &str = "gate_receipt_recorded";

/// Unified immutable gate-evaluation receipt persisted per commit/ticket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateReceipt {
    /// Unique identifier for this immutable receipt.
    pub receipt_id: String,
    /// Run identifier owning this receipt.
    pub run_id: RunId,
    /// Candidate evaluated under this receipt.
    pub candidate_id: CandidateId,
    /// Optional task ticket ID bound to the proposal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ticket_id: Option<String>,
    /// Governor iteration index when this receipt was produced.
    pub iteration: u64,
    /// Final gate decision (`Accept`, `Defer`, `Reject`, or `Rollback`).
    pub decision: GateDecision,
    /// Orthogonal 3-layer acceptance outcome.
    pub layers: AcceptanceLayers,
    /// PreGate static verdict (`Pass`, `Warn`, or `Reject`).
    pub pre_gate_verdict: PreGateVerdict,
    /// Structured diagnostics across PreGate, acceptance, and post-acceptance gates.
    #[serde(default)]
    pub diagnostics: Vec<GateDiagnosticEntry>,
    /// Continuous signed physical margins evaluated for soft constraints.
    #[serde(default)]
    pub soft_margins: Vec<SignedMargin>,
    /// Aggregated Takahama-Sakai violation `phi(x) = sum w_j * max(0, g_j(x))`.
    #[serde(default)]
    pub total_violation_phi: f64,
    /// Active annealing threshold `epsilon_t` applied during this evaluation.
    #[serde(default)]
    pub epsilon_t: f64,
    /// Optional AHE 2-Bit causal attribution verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<AttributionVerdict>,
    /// Counterfactual per-hunk TCI attributions ranked descending by blame.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tci_attributions: Vec<HunkTciAttribution>,
    /// Creation timestamp (UTC).
    pub timestamp: DateTime<Utc>,
}

/// Typed input bundle for constructing a [`GateReceipt`] (avoiding long parameter lists).
pub struct GateReceiptBuildInput {
    pub run_id: RunId,
    pub candidate_id: CandidateId,
    pub ticket_id: Option<String>,
    pub iteration: u64,
    pub decision: GateDecision,
    pub layers: AcceptanceLayers,
    pub pre_gate_verdict: PreGateVerdict,
    pub diagnostics: Vec<GateDiagnosticEntry>,
    pub soft_margins: Vec<SignedMargin>,
    pub total_violation_phi: f64,
    pub epsilon_t: f64,
    pub attribution: Option<AttributionVerdict>,
    pub tci_attributions: Vec<HunkTciAttribution>,
}

impl GateReceipt {
    /// Builds a new immutable [`GateReceipt`] with a freshly generated UUIDv7 identifier.
    #[must_use]
    pub fn build(input: GateReceiptBuildInput) -> Self {
        Self {
            receipt_id: format!("gr_{}", Uuid::now_v7().simple()),
            run_id: input.run_id,
            candidate_id: input.candidate_id,
            ticket_id: input.ticket_id,
            iteration: input.iteration,
            decision: input.decision,
            layers: input.layers,
            pre_gate_verdict: input.pre_gate_verdict,
            diagnostics: input.diagnostics,
            soft_margins: input.soft_margins,
            total_violation_phi: if input.total_violation_phi.is_finite()
                && input.total_violation_phi > 0.0
            {
                input.total_violation_phi
            } else {
                0.0
            },
            epsilon_t: if input.epsilon_t.is_finite() && input.epsilon_t > 0.0 {
                input.epsilon_t
            } else {
                0.0
            },
            attribution: input.attribution,
            tci_attributions: input.tci_attributions,
            timestamp: Utc::now(),
        }
    }

    /// Returns `true` if `key` matches this receipt's `receipt_id`, `ticket_id`, or `candidate_id`.
    #[must_use]
    pub fn matches_id(&self, key: &str) -> bool {
        self.receipt_id == key
            || self.ticket_id.as_deref() == Some(key)
            || self.candidate_id.to_string() == key
    }
}

/// Read-only snapshot of active Takahama-Sakai soft-constraint margins and schedule state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateMarginsSnapshot {
    /// Candidate whose margins are reported (`None` for the most recent evaluation).
    pub candidate_id: Option<CandidateId>,
    /// Active annealing threshold `epsilon_t`.
    pub epsilon_t: f64,
    /// Calibrated initial threshold `epsilon_0`, if initialized.
    pub epsilon_0: Option<f64>,
    /// Total violation `phi(x)` across reported margins.
    pub total_violation_phi: f64,
    /// Individual signed constraint margins.
    pub margins: Vec<SignedMargin>,
    /// Associated structured gate diagnostics.
    pub diagnostics: Vec<GateDiagnosticEntry>,
}

/// Bounded ring of persisted [`GateReceipt`] items stored under `GATE_RECEIPTS_STATE_KEY`.
pub(super) fn push_receipt_ring(ring: &mut Vec<GateReceipt>, receipt: GateReceipt) {
    ring.push(receipt);
    if ring.len() > MAX_PERSISTED_GATE_RECEIPTS {
        let drop_n = ring.len() - MAX_PERSISTED_GATE_RECEIPTS;
        ring.drain(0..drop_n);
    }
}

impl EngineHandle {
    /// Looks up the latest [`GateReceipt`] matching a `receipt_id`, `ticket_id`, or `candidate_id`.
    pub async fn gate_receipt(&self, id: &str) -> Result<Option<GateReceipt>> {
        let key = id.trim();
        let receipts = self
            .recent_gate_receipts(MAX_PERSISTED_GATE_RECEIPTS)
            .await?;
        Ok(receipts.into_iter().rev().find(|r| r.matches_id(key)))
    }

    /// Returns up to `limit` most recent persisted [`GateReceipt`] records (newest first).
    pub async fn recent_gate_receipts(&self, limit: usize) -> Result<Vec<GateReceipt>> {
        let cap = limit.clamp(1, MAX_PERSISTED_GATE_RECEIPTS);
        let mem_receipts = {
            let gov = self.inner.lock().await;
            gov.gate_receipts.clone()
        };
        let mut list = if mem_receipts.is_empty() {
            let rows = self.list_bandit_states().await?;
            rows.into_iter()
                .find(|r| r.name == GATE_RECEIPTS_STATE_KEY)
                .and_then(|r| serde_json::from_value::<Vec<GateReceipt>>(r.state).ok())
                .unwrap_or_default()
        } else {
            mem_receipts
        };
        list.reverse();
        list.truncate(cap);
        Ok(list)
    }

    /// Returns soft-constraint [`GateMarginsSnapshot`] for `candidate_id` (or the latest evaluation).
    pub async fn gate_margins(
        &self,
        candidate_id: Option<CandidateId>,
    ) -> Result<GateMarginsSnapshot> {
        if let Some(cid) = candidate_id
            && let Some(receipt) = self.gate_receipt(&cid.to_string()).await?
        {
            let eps0 = self.inner.lock().await.soft_gate_schedule.epsilon_0;
            return Ok(GateMarginsSnapshot {
                candidate_id: Some(receipt.candidate_id),
                epsilon_t: receipt.epsilon_t,
                epsilon_0: eps0,
                total_violation_phi: receipt.total_violation_phi,
                margins: receipt.soft_margins,
                diagnostics: receipt.diagnostics,
            });
        }
        let gov = self.inner.lock().await;
        let last = gov.gate_receipts.last();
        Ok(GateMarginsSnapshot {
            candidate_id: last.map(|r| r.candidate_id),
            epsilon_t: gov.soft_gate_schedule.current_epsilon,
            epsilon_0: gov.soft_gate_schedule.epsilon_0,
            total_violation_phi: crate::eval::total_violation(&gov.last_gate_margins),
            margins: gov.last_gate_margins.clone(),
            diagnostics: last.map(|r| r.diagnostics.clone()).unwrap_or_default(),
        })
    }

    /// Computes counterfactual block-level `TCI(h_k)` attribution for `candidate_id` against its parent.
    pub async fn counterfactual_tci(
        &self,
        candidate_id: CandidateId,
    ) -> Result<TciAttributionReport> {
        let (cand_opt, parent_opt, max_len, max_bloat) = {
            let gov = self.inner.lock().await;
            let cand = gov.archive.get(candidate_id).cloned();
            let parent = cand
                .as_ref()
                .and_then(|c| c.parent_id)
                .and_then(|pid| gov.archive.get(pid).cloned());
            (
                cand,
                parent,
                gov.config.prompt.max_code_length,
                gov.config.evaluator.max_ast_bloat_ratio,
            )
        };
        let cand = match cand_opt {
            Some(c) => c,
            None => self.inspect_program(candidate_id).await?.ok_or_else(|| {
                crate::error::BrachisError::NotFound(format!("candidate {candidate_id} not found"))
            })?,
        };
        let parent = match parent_opt {
            Some(p) => Some(p),
            None => match cand.parent_id {
                Some(pid) => self.inspect_program(pid).await?,
                None => None,
            },
        };
        let file_path = cand
            .entrypoint_path
            .as_deref()
            .unwrap_or("main.py")
            .to_owned();
        let parent_src = parent.as_ref().map_or("", |p| p.code.as_str()).to_owned();
        let parent_id = parent.as_ref().map(|p| p.id);
        let lang = cand.language.clone();
        let entry_hunks =
            super::tci_attribution::extract_diff_hunks(&file_path, &parent_src, &cand.code);
        if !entry_hunks.is_empty() || cand.candidate_files.is_empty() {
            return Ok(compute_counterfactual_tci(
                cand.id,
                parent_id,
                &file_path,
                &parent_src,
                &cand.code,
                |src| estimate_source_violation(&parent_src, src, &lang, max_len, max_bloat),
            ));
        }

        // Multi-file fallback: entrypoint diff had 0 hunks, so inspect modified `candidate_files`.
        let mut all_hunks = Vec::new();
        let mut total_phi = 0.0;
        let mut next_hunk_idx = 0usize;
        for (path, cand_file_src) in &cand.candidate_files {
            let parent_file_src = parent
                .as_ref()
                .and_then(|p| p.candidate_files.get(path))
                .map(String::as_str)
                .unwrap_or("");
            if parent_file_src == cand_file_src {
                continue;
            }
            let file_report = compute_counterfactual_tci(
                cand.id,
                parent_id,
                path,
                parent_file_src,
                cand_file_src,
                |src| estimate_source_violation(parent_file_src, src, &lang, max_len, max_bloat),
            );
            total_phi += file_report.total_violation_phi;
            for mut h in file_report.hunks {
                h.hunk_index = next_hunk_idx;
                next_hunk_idx += 1;
                all_hunks.push(h);
            }
        }
        all_hunks.sort_by(|a, b| {
            b.tci_score
                .total_cmp(&a.tci_score)
                .then_with(|| a.hunk_index.cmp(&b.hunk_index))
        });
        let dominant_hunk = all_hunks
            .first()
            .filter(|h| h.tci_score > 1e-9)
            .map(|h| h.hunk_index);
        let attribution_note = (total_phi <= 1e-12).then(|| {
            "no static soft-constraint violation (phi=0.0) across modified candidate_files; regression appears runtime-only".to_owned()
        });
        Ok(TciAttributionReport {
            candidate_id: cand.id,
            parent_id,
            total_violation_phi: total_phi,
            dominant_hunk,
            attribution_note,
            hunks: all_hunks,
            salvageable_hunks: Vec::new(),
            empirical_mode: false,
        })
    }
}
