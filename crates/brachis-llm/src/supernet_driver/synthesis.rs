//! Deterministic zero-LLM synthesis operators (`AegraphEqSatSynthesize`, `AutoFolioDispatch`,
//! `ParametricTpeSweep`) and direct proposal construction helpers for `AutonomousRunner`.

use std::collections::BTreeMap;

use brachis_core::code::params::parse_evolve_params;
use brachis_core::eqsat::{AegraphLang, AegraphReport, EqSatReport};
use brachis_core::governor::TpeSuggestOptions;
use brachis_core::portfolio::{
    AutoFolioCvReport, DispatchTargetLang, emit_inlined_autofolio_single_file,
};
use brachis_core::selection::BottleneckItem;
use brachis_core::tuner::TunerAlgorithm;
use brachis_core::{
    CandidateId, EngineHandle, Program, Proposal, SearchMode, TaskTicket, TpeTrial, VariationOpKind,
};
use tracing::debug;

use super::ensure_engine_change_manifest;
use crate::runner::EngineWorkerTask;

pub(super) struct DirectProposalSpec<'a> {
    pub(super) variation_op: VariationOpKind,
    pub(super) proposed_code: String,
    pub(super) candidate_files: BTreeMap<String, String>,
    pub(super) entrypoint_path: Option<String>,
    pub(super) paradigm: Option<String>,
    pub(super) search_mode: SearchMode,
    pub(super) rationale: String,
    pub(super) manifest_target: &'a str,
    pub(super) manifest_mechanism: &'a str,
}

pub(super) fn build_zero_llm_proposal(
    task: &EngineWorkerTask,
    ticket: &TaskTicket,
    spec: DirectProposalSpec<'_>,
) -> Proposal {
    let mut prop = Proposal {
        id: CandidateId::new(),
        parent_id: ticket.selection.parent_id,
        secondary_parent_ids: Vec::new(),
        island_id: ticket.island_id,
        variation_op: spec.variation_op,
        proposed_code: spec.proposed_code,
        diff_patch: None,
        rationale: Some(spec.rationale),
        thought: None,
        model: None,
        cost_usd: Some(0.0),
        latency_ms: Some(0),
        tpe_trial: None,
        candidate_files: spec.candidate_files,
        entrypoint_path: spec.entrypoint_path,
        paradigm: spec.paradigm,
        search_mode: Some(spec.search_mode),
        ticket_id: Some(ticket.ticket_id.clone()),
        branch_index: ticket.branch_index,
        mcts_node_id: ticket.selection.mcts_node_id,
        tpe_trial_id: None,
        tokens_used: Some(0),
        require_structural_change: false,
        metadata: BTreeMap::new(),
    };
    if task.enforce_change_manifest && !spec.manifest_target.is_empty() {
        ensure_engine_change_manifest(
            &mut prop,
            task.higher_is_better,
            spec.manifest_target,
            spec.manifest_mechanism,
        );
    }
    prop
}

/// Scans `parent.code` and every `(path, content)` in `parent.candidate_files` for `# EVOLVE-PARAM`.
pub(super) fn find_tpe_target_source(parent: &Program) -> Option<(Option<&str>, &str)> {
    if let Ok(schema) = parse_evolve_params(&parent.code)
        && !schema.space.params.is_empty()
    {
        return Some((None, parent.code.as_str()));
    }
    for (path, content) in &parent.candidate_files {
        if let Ok(schema) = parse_evolve_params(content)
            && !schema.space.params.is_empty()
        {
            return Some((Some(path.as_str()), content.as_str()));
        }
    }
    None
}

pub(super) async fn maybe_inject_tpe_hint(
    engine: &EngineHandle,
    ticket: &mut TaskTicket,
) -> Option<(TpeTrial, Option<String>, Option<String>)> {
    let parent = ticket.parent.as_ref()?;
    let (target_file, target_code) = find_tpe_target_source(parent)?;
    let target_file_owned = target_file.map(str::to_owned);
    match engine
        .tpe_suggest_with_options(
            Some(target_code),
            None,
            TunerAlgorithm::MultivariateTpe,
            TpeSuggestOptions::default(),
        )
        .await
    {
        Ok(detail) => {
            if detail
                .substituted_code
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            {
                let params_json = serde_json::to_string(&detail.trial.params).unwrap_or_default();
                let file_note = target_file_owned
                    .as_deref()
                    .map(|p| format!(" file={p}"))
                    .unwrap_or_default();
                let hint = format!(
                    "trial_id={} algo={} phase={}{file_note} params={params_json}",
                    detail.trial.trial_id, detail.resolved_algorithm, detail.sampling_phase
                );
                ticket
                    .selection
                    .prompt_context
                    .insert("tpe_hint".to_owned(), serde_json::Value::String(hint));
                ticket.selection.tpe_trial = Some(detail.trial.clone());
            }
            Some((detail.trial, detail.substituted_code, target_file_owned))
        }
        Err(err) => {
            debug!(error = %err, "tpe_suggest_with_options skipped");
            None
        }
    }
}

/// Scans `parent.code` and every `(path, content)` in `parent.candidate_files` for the hottest
/// function matching `bottlenecks` (falling back to preferred entrypoints or first function found).
pub(super) fn find_aegraph_target<'a>(
    parent: &'a Program,
    lang: &str,
    bottlenecks: &[BottleneckItem],
) -> Option<(Option<&'a str>, &'a str, AegraphLang, String)> {
    let mut sources: Vec<(Option<&'a str>, &'a str, AegraphLang)> = Vec::new();
    if let Some(ae_lang) = detect_aegraph_lang(lang, parent.entrypoint_path.as_deref()) {
        sources.push((
            parent.entrypoint_path.as_deref(),
            parent.code.as_str(),
            ae_lang,
        ));
    }
    for (path, content) in &parent.candidate_files {
        if parent.entrypoint_path.as_deref() == Some(path.as_str()) {
            continue;
        }
        if let Some(ae_lang) = detect_aegraph_lang(lang, Some(path.as_str())) {
            sources.push((Some(path.as_str()), content.as_str(), ae_lang));
        }
    }
    if sources.is_empty() {
        return None;
    }
    for b in bottlenecks {
        let label = b.name.to_ascii_lowercase();
        for &(path, code, ae_lang) in &sources {
            if let Some(fn_name) =
                find_hottest_function_name(code, ae_lang, std::slice::from_ref(b))
                && label.contains(&fn_name.to_ascii_lowercase())
            {
                return Some((path, code, ae_lang, fn_name));
            }
        }
    }
    for (path, code, ae_lang) in sources {
        if let Some(fn_name) = find_hottest_function_name(code, ae_lang, bottlenecks) {
            return Some((path, code, ae_lang, fn_name));
        }
    }
    None
}

/// Runs `optimize_function_aegraph` on the hottest candidate function, injects the prompt hint,
/// and emits a direct zero-LLM executable [`Proposal`] when `optimized_source` genuinely beats
/// the parent (`!report.llvm_o3_equivalent && report.estimated_cost_delta > 0.0`).
pub(super) async fn prepare_aegraph_operator(
    task: &EngineWorkerTask,
    ticket: &mut TaskTicket,
    lang: &str,
) -> Option<Option<Proposal>> {
    let parent = ticket.parent.as_ref()?;
    let (target_path, target_code, ae_lang, fn_name) =
        find_aegraph_target(parent, lang, &ticket.bottleneck_attribution)?;
    let (target_path_owned, target_code_owned) =
        (target_path.map(str::to_owned), target_code.to_owned());
    let (report, eqsat_reports) = task
        .engine
        .optimize_function_aegraph(&target_code_owned, &fn_name, ae_lang, None)
        .await
        .map_err(|err| debug!(fn_name = %fn_name, error = %err, "aegraph hint skipped"))
        .ok()?;
    let mut hint = format_aegraph_hint(&fn_name, &report, &eqsat_reports);
    if let Some(ref path) = target_path_owned {
        hint = format!("file={path} {hint}");
    }
    ticket
        .selection
        .prompt_context
        .insert("aegraph_hint".to_owned(), serde_json::Value::String(hint));

    let direct = if !report.llvm_o3_equivalent
        && report.estimated_cost_delta > 0.0
        && !report.optimized_source.trim().is_empty()
        && let Some(spliced) = splice_function_into_source(
            &target_code_owned,
            &fn_name,
            ae_lang,
            &report.optimized_source,
        )
        && spliced.trim() != target_code_owned.trim()
    {
        let (mut files, ep) = (
            parent.candidate_files.clone(),
            parent.entrypoint_path.clone(),
        );
        let proposed_code = if let Some(ref key) = target_path_owned {
            files.insert(key.clone(), spliced.clone());
            if ep.as_deref() == Some(key.as_str()) {
                spliced
            } else {
                parent.code.clone()
            }
        } else {
            if let Some(ref ep_key) = ep
                && files.contains_key(ep_key)
            {
                files.insert(ep_key.clone(), spliced.clone());
            }
            spliced
        };
        let mech = format!("AegraphEqSatSynthesize direct zero-LLM splice for `{fn_name}`");
        Some(build_zero_llm_proposal(
            task,
            ticket,
            DirectProposalSpec {
                variation_op: VariationOpKind::M3Simplify,
                proposed_code,
                candidate_files: files,
                entrypoint_path: ep,
                paradigm: None,
                search_mode: SearchMode::LocalTune,
                rationale: format!("{mech} (delta={:+.2})", report.estimated_cost_delta),
                manifest_target: "operator:aegraph_eq_sat_synthesize",
                manifest_mechanism: &mech,
            },
        ))
    } else {
        None
    };
    Some(direct)
}

/// Replaces `fn_name`'s definition inside `source` with `replacement_fn` cleanly.
pub(super) fn splice_function_into_source(
    source: &str,
    fn_name: &str,
    lang: AegraphLang,
    replacement_fn: &str,
) -> Option<String> {
    let lines: Vec<&str> = source.lines().collect();
    let is_py = lang == AegraphLang::Python;
    let (py_sig, async_py) = (format!("def {fn_name}("), format!("async def {fn_name}("));
    let (rs_sig, go_sig, c_sig) = (
        format!("fn {fn_name}"),
        format!("func {fn_name}("),
        format!("{fn_name}("),
    );
    let start = lines.iter().position(|l| {
        let t = l.trim_start();
        match lang {
            AegraphLang::Python => t.starts_with(&py_sig) || t.starts_with(&async_py),
            AegraphLang::Rust => t.find(&rs_sig).is_some_and(|p| {
                matches!(t.as_bytes().get(p + rs_sig.len()), Some(b'(' | b'<' | b' '))
            }),
            AegraphLang::Go => t.starts_with(&go_sig),
            _ => t.contains(&c_sig) && !t.trim_end().ends_with(';'),
        }
    })?;
    let end = if is_py {
        let f_ind = lines[start].bytes().take_while(|&b| b == b' ').count();
        let h_end = (start..lines.len()).find(|&i| lines[i].trim_end().ends_with(':'))?;
        (h_end + 1..lines.len())
            .find(|&i| {
                !lines[i].trim().is_empty()
                    && lines[i].bytes().take_while(|&b| b == b' ').count() <= f_ind
            })
            .unwrap_or(lines.len())
    } else {
        let mut cur = (start..lines.len()).find(|&i| lines[i].contains('{'))?;
        let mut depth = 0_i32;
        while cur < lines.len() {
            for b in lines[cur].bytes() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            cur += 1;
            if depth <= 0 {
                break;
            }
        }
        cur
    };
    let mut out = Vec::with_capacity(lines.len());
    out.extend_from_slice(&lines[..start]);
    out.push(replacement_fn.trim_end_matches('\n'));
    out.extend_from_slice(&lines[end..]);
    let mut joined = out.join("\n");
    if source.ends_with('\n') && !joined.ends_with('\n') {
        joined.push('\n');
    }
    Some(joined)
}

/// Runs `synthesize_autofolio_dispatch`, injects the prompt hint, and emits a direct zero-LLM
/// inlined single-file dispatcher [`Proposal`] when `beats_single_best` holds.
pub(super) async fn prepare_autofolio_operator(
    task: &EngineWorkerTask,
    ticket: &mut TaskTicket,
    lang: &str,
) -> Option<Option<Proposal>> {
    let report = match task
        .engine
        .synthesize_autofolio_dispatch(BTreeMap::new())
        .await
    {
        Ok(r) if r.beats_single_best || r.fold_count >= 4 => r,
        Ok(_) => return None,
        Err(err) => {
            debug!(error = %err, "autofolio dispatcher synthesis skipped");
            return None;
        }
    };
    ticket.selection.prompt_context.insert(
        "autofolio_hint".to_owned(),
        serde_json::Value::String(format_autofolio_hint(&report, lang)),
    );
    let mut direct = None;
    if report.beats_single_best {
        let target_lang =
            if lang.to_ascii_lowercase().contains("rust") || lang.eq_ignore_ascii_case("rs") {
                DispatchTargetLang::Rust
            } else {
                DispatchTargetLang::Python
            };
        let portfolio = task.engine.portfolio_snapshot().await;
        let specialist_sources: BTreeMap<String, String> = task
            .engine
            .search_archive(brachis_core::storage::sqlite::CandidateQuery {
                limit: 64,
                ..Default::default()
            })
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|p| !p.code.trim().is_empty())
            .map(|p| (p.id.to_string(), p.code))
            .collect();
        let inlined = if !portfolio.is_empty() && !specialist_sources.is_empty() {
            emit_inlined_autofolio_single_file(
                &report,
                portfolio.members(),
                target_lang,
                &specialist_sources,
            )
        } else {
            String::new()
        };
        let parent_code = ticket.parent.as_ref().map_or("", |p| p.code.as_str());
        if !inlined.trim().is_empty() && inlined.trim() != parent_code.trim() {
            let mut files = ticket
                .parent
                .as_ref()
                .map(|p| p.candidate_files.clone())
                .unwrap_or_default();
            let ep = ticket
                .parent
                .as_ref()
                .and_then(|p| p.entrypoint_path.clone());
            if let Some(ref ep_key) = ep
                && files.contains_key(ep_key)
            {
                files.insert(ep_key.clone(), inlined.clone());
            }
            direct = Some(build_zero_llm_proposal(
                task,
                ticket,
                DirectProposalSpec {
                    variation_op: VariationOpKind::M1Modify,
                    proposed_code: inlined,
                    candidate_files: files,
                    entrypoint_path: ep,
                    paradigm: Some("autofolio_dispatch".to_owned()),
                    search_mode: SearchMode::MergeSpecialists,
                    rationale: format!(
                        "AutoFolioDispatch zero-LLM dispatcher (loocv={:.2}ms < single_best={:.2}ms)",
                        report.loocv_cost_ms, report.single_best_cost_ms
                    ),
                    manifest_target: "operator:auto_folio_dispatch",
                    manifest_mechanism: "AutoFolioDispatch zero-LLM single-file specialist dispatcher",
                },
            ));
        }
    }
    Some(direct)
}

/// Detects whether candidate source targets a supported `aegraph` language.
#[must_use]
pub(crate) fn detect_aegraph_lang(lang: &str, entrypoint: Option<&str>) -> Option<AegraphLang> {
    if let Some(ep) = entrypoint
        && let Some(ext) = std::path::Path::new(ep)
            .extension()
            .and_then(|e| e.to_str())
        && let Some(detected) = AegraphLang::from_extension(ext)
    {
        return Some(detected);
    }
    AegraphLang::from_name(lang)
}

/// Picks the hottest function name matching bottleneck labels, common entrypoints, or first found.
#[must_use]
pub(crate) fn find_hottest_function_name(
    source: &str,
    lang: AegraphLang,
    bottlenecks: &[BottleneckItem],
) -> Option<String> {
    let names = brachis_core::eqsat::detect_multilang_function_names(source, lang);
    if names.is_empty() {
        return None;
    }
    for b in bottlenecks {
        let label = b.name.to_ascii_lowercase();
        if let Some(hit) = names
            .iter()
            .find(|n| label.contains(&n.to_ascii_lowercase()))
        {
            return Some(hit.clone());
        }
    }
    for preferred in ["solve", "compute", "kernel", "run", "main"] {
        if let Some(hit) = names.iter().find(|n| n.as_str() == preferred) {
            return Some(hit.clone());
        }
    }
    names.into_iter().next()
}

/// Formats a compact `aegraph` + `eqsat` optimization hint for the mutation prompt.
#[must_use]
pub(crate) fn format_aegraph_hint(
    fn_name: &str,
    report: &AegraphReport,
    eqsat_reports: &[EqSatReport],
) -> String {
    let mut summary = format!(
        "fn={fn_name} gvn={} licm={} remat={} peak_locals={} pf_warnings={} cost_delta={:+.2}",
        report.gvn_eliminated,
        report.licm_hoisted,
        report.rematerialized_count,
        report.estimated_peak_locals,
        report.page_fault_warnings.len(),
        report.estimated_cost_delta
    );
    if let Some(best) = eqsat_reports
        .iter()
        .max_by(|a, b| a.cost_delta.total_cmp(&b.cost_delta))
    {
        summary.push_str(&format!(
            " | eqsat: {} -> {} (delta={:+.2})",
            best.input_sexpr, best.optimized_sexpr, best.cost_delta
        ));
    }
    summary.chars().take(420).collect()
}

/// Formats a compact `AutoFolio` LOOCV dispatcher summary for the mutation prompt.
#[must_use]
pub(crate) fn format_autofolio_hint(report: &AutoFolioCvReport, lang: &str) -> String {
    let is_rust = lang.to_ascii_lowercase().contains("rust") || lang.eq_ignore_ascii_case("rs");
    let snippet = if is_rust {
        &report.emitted_rust
    } else {
        &report.emitted_python
    };
    let head: String = snippet.trim().chars().take(280).collect();
    let header = format!(
        "folds={} members={} vbs={:.2}ms single_best={:.2}ms loocv={:.2}ms beats_single={}",
        report.fold_count,
        report.member_count,
        report.vbs_cost_ms,
        report.single_best_cost_ms,
        report.loocv_cost_ms,
        report.beats_single_best
    );
    if head.is_empty() {
        header
    } else {
        format!("{header}\n{head}")
    }
}
