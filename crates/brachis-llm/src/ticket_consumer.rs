//! Standard async ticket consumer connecting `brachis-llm` to `brachis-api`'s
//! `BrachisService` (`ask_ticket` / `submit_ticket`) using isolated per-ticket tempdirs.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use brachis_api::BrachisService;
use brachis_api::commands::{EvolveAction, EvolveCommand};
use brachis_core::error::{BrachisError, Result};
use brachis_core::model::{Proposal, SelectionPlan, VariationOpKind};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::traits::Mutator;

/// RAII isolated tempdir holding materialized candidate files for one ticket attempt.
///
/// Guarantees `brachis-llm` workers never overwrite or assume main-workspace freeze paths.
pub struct IsolatedTicketDir {
    root: PathBuf,
    relative_paths: Vec<String>,
}

impl IsolatedTicketDir {
    /// Materializes a [`Proposal`]'s single-file or multi-file contents into a fresh tempdir.
    pub fn materialize(proposal: &Proposal, default_lang: &str) -> Result<Self> {
        let root = std::env::temp_dir().join(format!(
            "brachis-llm-ticket-{}-{}",
            proposal.id,
            Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&root).map_err(|e| BrachisError::io_path(&root, e))?;

        let mut relative_paths = Vec::new();
        if !proposal.candidate_files.is_empty() {
            for (rel, content) in &proposal.candidate_files {
                let safe_rel = validate_safe_rel(rel)?;
                let dest = root.join(&safe_rel);
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
                }
                fs::write(&dest, content).map_err(|e| BrachisError::io_path(&dest, e))?;
                relative_paths.push(safe_rel);
            }
        } else {
            let ext = match default_lang.trim().to_ascii_lowercase().as_str() {
                "rust" | "rs" => "rs",
                "c" => "c",
                "cpp" | "cc" | "cxx" => "cpp",
                "go" => "go",
                "js" | "javascript" => "js",
                _ => "py",
            };
            let entry = proposal
                .entrypoint_path
                .as_deref()
                .map(validate_safe_rel)
                .transpose()?
                .unwrap_or_else(|| format!("candidate.{ext}"));
            let dest = root.join(&entry);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            }
            fs::write(&dest, &proposal.proposed_code)
                .map_err(|e| BrachisError::io_path(&dest, e))?;
            relative_paths.push(entry);
        }

        Ok(Self {
            root,
            relative_paths,
        })
    }

    /// Root directory of the isolated ticket staging folder.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Relative candidate file paths staged inside [`Self::root`].
    #[must_use]
    pub fn relative_paths(&self) -> &[String] {
        &self.relative_paths
    }
}

impl Drop for IsolatedTicketDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.root) {
            tracing::debug!(
                path = %self.root.display(),
                error = %err,
                "failed cleaning up isolated ticket staging directory"
            );
        }
    }
}

fn validate_safe_rel(raw: &str) -> Result<String> {
    let norm = raw.trim().replace('\\', "/");
    if norm.is_empty() || norm.starts_with('/') || norm.contains('\0') {
        return Err(BrachisError::Validation(format!(
            "invalid relative ticket file path: {raw:?}"
        )));
    }
    if norm.split('/').any(|seg| seg == "..") {
        return Err(BrachisError::Validation(format!(
            "path traversal rejected in ticket file path: {raw:?}"
        )));
    }
    Ok(norm)
}

/// Executes one standard `ask_ticket` -> isolated mutate -> `submit_ticket` turn via [`BrachisService`].
pub async fn run_service_ticket_step(
    service: &BrachisService,
    run_id: &str,
    mutator: &dyn Mutator,
    default_lang: &str,
    island_id: Option<usize>,
) -> Result<Value> {
    let mut ask_params = BTreeMap::new();
    if let Some(isl) = island_id {
        ask_params.insert("island_id".to_owned(), json!(isl));
    }
    let ticket_json = service
        .execute_evolve(
            EvolveCommand {
                action: EvolveAction::AskTicket,
                run_id: Some(run_id.to_owned()),
                ticket_id: None,
                dry_run: false,
                params: ask_params,
            },
            None,
        )
        .await
        .map_err(|e| BrachisError::InvalidState(format!("ask_ticket failed: {e}")))?;

    let ticket_id = ticket_json
        .get("ticket_id")
        .and_then(Value::as_str)
        .ok_or_else(|| BrachisError::InvalidState("ask_ticket omitted ticket_id".to_owned()))?
        .to_owned();
    let branch_index = ticket_json
        .get("branch_index")
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let isl = ticket_json
        .get("island_id")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    let sel = SelectionPlan {
        island_id: brachis_core::IslandId::new(isl),
        parent_id: None,
        inspirations: Vec::new(),
        secondary_parents: Vec::new(),
        variation_op: VariationOpKind::Diff,
        prompt_context: BTreeMap::from([("ticket_id".to_owned(), json!(ticket_id))]),
        tpe_trial: None,
        strategy_id: None,
        mcts_node_id: None,
        branch_index,
        heterogeneous_genesis: false,
        operator_weights: BTreeMap::new(),
    };

    let proposal = match mutator.mutate(&sel, None, &[], None, None).await {
        Ok(p) => p,
        Err(err) => {
            let mut rel = BTreeMap::new();
            rel.insert("record_failure".to_owned(), Value::Bool(true));
            if let Err(rel_err) = service
                .execute_evolve(
                    EvolveCommand {
                        action: EvolveAction::ReleaseTicket,
                        run_id: Some(run_id.to_owned()),
                        ticket_id: Some(ticket_id),
                        dry_run: false,
                        params: rel,
                    },
                    None,
                )
                .await
            {
                tracing::warn!(error = %rel_err, "failed releasing ticket after mutate error");
            }
            return Err(err);
        }
    };

    let staged = IsolatedTicketDir::materialize(&proposal, default_lang)?;
    let mut submit_params = BTreeMap::new();
    submit_params.insert("candidate_paths".to_owned(), json!(staged.relative_paths()));
    submit_params.insert(
        "candidate_root".to_owned(),
        json!(staged.root().display().to_string()),
    );
    if let Some(b) = branch_index {
        submit_params.insert("branch_index".to_owned(), json!(b));
    }
    if let Some(ref rat) = proposal.rationale {
        submit_params.insert("hypothesis".to_owned(), json!(rat));
    }

    let out = service
        .execute_evolve(
            EvolveCommand {
                action: EvolveAction::SubmitTicket,
                run_id: Some(run_id.to_owned()),
                ticket_id: Some(ticket_id),
                dry_run: false,
                params: submit_params,
            },
            None,
        )
        .await
        .map_err(|e| BrachisError::InvalidState(format!("submit_ticket failed: {e}")))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brachis_core::CandidateId;

    #[test]
    fn isolated_ticket_dir_stages_and_cleans_up_without_traversal() {
        let mut prop = Proposal {
            id: CandidateId::new(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: brachis_core::IslandId::new(0),
            variation_op: VariationOpKind::Diff,
            proposed_code: "def solve(x): return x\n".to_owned(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::from([("src/main.py".to_owned(), "print(1)\n".to_owned())]),
            entrypoint_path: Some("src/main.py".to_owned()),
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
        let root_copy;
        {
            let staged = IsolatedTicketDir::materialize(&prop, "python").expect("materialize");
            root_copy = staged.root().to_path_buf();
            assert!(root_copy.join("src/main.py").is_file());
            assert_eq!(staged.relative_paths(), &["src/main.py"]);
        }
        assert!(!root_copy.exists(), "temp dir must be cleaned on Drop");

        prop.candidate_files
            .insert("../escape.py".to_owned(), "bad".to_owned());
        assert!(IsolatedTicketDir::materialize(&prop, "python").is_err());
    }
}
