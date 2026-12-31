//! Single-file and multi-file unified/line diff computation for `/api/runs/{id}/diff/{pid}`.

use std::collections::BTreeSet;

use brachis_core::Program;
use similar::{ChangeTag, TextDiff};

use super::dtos::{DiffLineDto, DiffResponseDto};
use super::truncate_utf8;

const MAX_DIFF_LINES: usize = 2_000;

fn append_diff_lines(
    diff: &TextDiff<'_, '_, str>,
    added: &mut usize,
    removed: &mut usize,
    truncated: &mut bool,
    lines: &mut Vec<DiffLineDto>,
) {
    let (mut old_line_no, mut new_line_no) = (1usize, 1usize);
    for ch in diff.iter_all_changes() {
        let raw = ch.value().strip_suffix('\n').unwrap_or(ch.value());
        let (kind, old_line, new_line) = match ch.tag() {
            ChangeTag::Equal => {
                let pair = (Some(old_line_no), Some(new_line_no));
                old_line_no += 1;
                new_line_no += 1;
                ("equal", pair.0, pair.1)
            }
            ChangeTag::Delete => {
                *removed += 1;
                let line = old_line_no;
                old_line_no += 1;
                ("delete", Some(line), None)
            }
            ChangeTag::Insert => {
                *added += 1;
                let line = new_line_no;
                new_line_no += 1;
                ("insert", None, Some(line))
            }
        };
        if lines.len() < MAX_DIFF_LINES {
            lines.push(DiffLineDto {
                kind: kind.into(),
                old_line,
                new_line,
                text: raw.strip_suffix('\r').unwrap_or(raw).into(),
            });
        } else {
            *truncated = true;
        }
    }
}

/// Computes a structured unified and line-by-line diff between `child` and its optional `parent`,
/// handling single-file, multi-file, and mixed single/multi-file parent/child transitions.
pub(super) fn compute_diff_dto(child: &Program, parent: Option<&Program>) -> DiffResponseDto {
    let (mut added, mut removed, mut truncated, mut lines) = (0usize, 0usize, false, Vec::new());
    let mut raw_unified = String::new();
    let parent_has_files = parent.is_some_and(|p| !p.candidate_files.is_empty());

    if !child.candidate_files.is_empty() || parent_has_files {
        let mut all_paths = BTreeSet::new();
        if let Some(p) = parent {
            all_paths.extend(p.candidate_files.keys().cloned());
        }
        all_paths.extend(child.candidate_files.keys().cloned());
        let fallback_parent_ep = parent
            .filter(|p| p.candidate_files.is_empty())
            .and_then(|p| {
                p.entrypoint_path
                    .as_deref()
                    .or(child.entrypoint_path.as_deref())
            });
        let fallback_child_ep = child
            .candidate_files
            .is_empty()
            .then(|| {
                child
                    .entrypoint_path
                    .as_deref()
                    .or_else(|| parent.and_then(|p| p.entrypoint_path.as_deref()))
            })
            .flatten();

        for path in all_paths {
            let old_src = parent
                .and_then(|p| {
                    p.candidate_files
                        .get(&path)
                        .map(String::as_str)
                        .or_else(|| {
                            (fallback_parent_ep == Some(path.as_str())).then_some(p.code.as_str())
                        })
                })
                .unwrap_or("");
            let new_src = child
                .candidate_files
                .get(&path)
                .map(String::as_str)
                .or_else(|| {
                    (fallback_child_ep == Some(path.as_str())).then_some(child.code.as_str())
                })
                .unwrap_or("");
            if old_src == new_src {
                continue;
            }
            let diff = TextDiff::from_lines(old_src, new_src);
            raw_unified.push_str(
                &diff
                    .unified_diff()
                    .context_radius(3)
                    .header(&format!("a/{path}"), &format!("b/{path}"))
                    .to_string(),
            );
            if lines.len() < MAX_DIFF_LINES {
                lines.push(DiffLineDto {
                    kind: "equal".into(),
                    old_line: None,
                    new_line: None,
                    text: format!("=== {path} ==="),
                });
            } else {
                truncated = true;
            }
            append_diff_lines(&diff, &mut added, &mut removed, &mut truncated, &mut lines);
        }
    } else {
        let parent_code = parent.map_or("", |p| p.code.as_str());
        let diff = TextDiff::from_lines(parent_code, &child.code);
        let old_hdr = child
            .parent_id
            .map_or_else(|| "/dev/null".into(), |p| format!("parent/{p}"));
        raw_unified = diff
            .unified_diff()
            .context_radius(3)
            .header(&old_hdr, &format!("candidate/{}", child.id))
            .to_string();
        append_diff_lines(&diff, &mut added, &mut removed, &mut truncated, &mut lines);
    }

    let (unified, uni_trunc) = truncate_utf8(&raw_unified, 200_000);
    DiffResponseDto {
        candidate_id: child.id.to_string(),
        parent_id: child.parent_id.map(|c| c.to_string()),
        secondary_parent_ids: child
            .secondary_parent_ids
            .iter()
            .map(|c| c.to_string())
            .collect(),
        is_seed: child.parent_id.is_none(),
        added,
        removed,
        truncated: truncated || uni_trunc,
        unified,
        lines,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;

    use brachis_core::{
        CandidateId, EngineHandle, EvalEvidence, EvalReport, EvalStatus, EvalTier, EvolutionConfig,
        IntegrityChecks, IslandId, MeasurementTensor, Proposal, VariationOpKind,
    };
    use chrono::Utc;

    use crate::state::{SqliteUiDataSource, UiDataSource};

    #[tokio::test]
    async fn final_signoff_medium2_ui_get_diff_multifile_auxiliary_edits() {
        let dir = std::env::temp_dir().join(format!(
            "brachis-ui-mf-diff-{}",
            uuid::Uuid::now_v7().simple()
        ));
        fs::create_dir_all(&dir).unwrap();
        let cfg = EvolutionConfig {
            state_dir: dir.clone(),
            workspace_dir: dir.clone(),
            run_name: Some("ui-mf-diff".into()),
            ..EvolutionConfig::default()
        };
        let engine = EngineHandle::init_run(cfg).await.expect("init");
        let main_src = "from helper import compute\ndef solve(x): return compute(x)\n";

        let mk_rep = |cid: CandidateId, score: f64| EvalReport {
            candidate_id: cid,
            status: EvalStatus::Passed,
            tier: EvalTier::Full,
            primary_score: Some(score),
            measurements: MeasurementTensor {
                scalar_scores: BTreeMap::from([("combined_score".into(), score)]),
                ..MeasurementTensor::default()
            },
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 1,
            evaluated_at: Utc::now(),
            error_message: None,
        };

        let seed_id = CandidateId::new();
        let seed = Proposal {
            id: seed_id,
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Seed,
            proposed_code: main_src.into(),
            diff_patch: None,
            rationale: Some("seed".into()),
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::from([
                ("main.py".into(), main_src.into()),
                ("helper.py".into(), "def compute(x): return x + 1\n".into()),
            ]),
            entrypoint_path: Some("main.py".into()),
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
        engine
            .evaluate_and_commit(seed, Some(mk_rep(seed_id, 1.0)))
            .await
            .expect("seed");

        let child_id = CandidateId::new();
        let child = Proposal {
            id: child_id,
            parent_id: Some(seed_id),
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Diff,
            proposed_code: main_src.into(),
            diff_patch: None,
            rationale: Some("edit helper only".into()),
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::from([
                ("main.py".into(), main_src.into()),
                ("helper.py".into(), "def compute(x): return x * 4\n".into()),
            ]),
            entrypoint_path: Some("main.py".into()),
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
        engine
            .evaluate_and_commit(child, Some(mk_rep(child_id, 2.0)))
            .await
            .expect("child");

        let ds = SqliteUiDataSource::new(dir.clone());
        let diff = ds
            .get_diff(engine.run_id().as_str(), child_id)
            .await
            .expect("ui get_diff");
        assert!(
            diff.added > 0 && diff.removed > 0,
            "expected real diff: {diff:?}"
        );
        assert!(
            diff.unified.contains("a/helper.py") && diff.unified.contains("b/helper.py"),
            "unified diff must include auxiliary helper.py header: {}",
            diff.unified
        );
        assert!(
            diff.unified.contains("x * 4"),
            "unified diff must contain auxiliary edit: {}",
            diff.unified
        );
        assert!(
            diff.lines
                .iter()
                .all(|l| matches!(l.kind.as_str(), "equal" | "insert" | "delete")),
            "all DiffLineDto kinds must stay compatible with UI split/unified renderer"
        );

        // Multi-file diff with 3+ files: modified helper, newly added extra.py, and deleted helper.py.
        let child2_id = CandidateId::new();
        let child2 = Proposal {
            id: child2_id,
            parent_id: Some(child_id),
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Diff,
            proposed_code: main_src.into(),
            diff_patch: None,
            rationale: Some("add extra.py and remove helper.py".into()),
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::from([
                ("main.py".into(), main_src.into()),
                ("extra.py".into(), "def bonus(x): return x * 8\n".into()),
            ]),
            entrypoint_path: Some("main.py".into()),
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
        engine
            .evaluate_and_commit(child2, Some(mk_rep(child2_id, 3.0)))
            .await
            .expect("child2");
        let diff2 = ds
            .get_diff(engine.run_id().as_str(), child2_id)
            .await
            .expect("ui get_diff add/delete");
        assert!(diff2.unified.contains("a/extra.py") && diff2.unified.contains("b/extra.py"));
        assert!(diff2.unified.contains("+def bonus(x): return x * 8"));
        assert!(diff2.unified.contains("a/helper.py") && diff2.unified.contains("b/helper.py"));
        assert!(diff2.unified.contains("-def compute(x): return x * 4"));
        assert!(diff2.lines.iter().any(|l| l.text == "=== extra.py ==="));
        assert!(diff2.lines.iter().any(|l| l.text == "=== helper.py ==="));

        // Symmetric fallback: multi-file parent -> single-file child must diff entrypoint against child.code.
        let single_child_id = CandidateId::new();
        let single_child = Proposal {
            id: single_child_id,
            parent_id: Some(child2_id),
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Diff,
            proposed_code: "def solve(x): return x * 10\n".into(),
            diff_patch: None,
            rationale: Some("single-file fallback".into()),
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: BTreeMap::new(),
            entrypoint_path: Some("main.py".into()),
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
        engine
            .evaluate_and_commit(single_child, Some(mk_rep(single_child_id, 4.0)))
            .await
            .expect("single_child");
        let diff3 = ds
            .get_diff(engine.run_id().as_str(), single_child_id)
            .await
            .expect("ui get_diff single fallback");
        assert!(
            diff3.unified.contains("+def solve(x): return x * 10"),
            "single-file child fallback must diff against parent entrypoint instead of deleting it: {}",
            diff3.unified
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
