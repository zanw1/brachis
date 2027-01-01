//! Round 5 Track B1 regression tests covering:
//! - Storage lease guard for unexpired internal leases when `caller_id` is omitted.
//! - `HedgedEbSequence` burn-in calibration (no double-dip) and asymmetric tail clamping guards.
//! - `ParetoArchive` exclusion of diagnostic metrology keys and `rel_margin` bucket gating.
//! - `PreGate` sibling MinHash confirmation rejecting clones of non-parent stepping stones.
//! - `DockerEvaluator` `--mount type=bind` handling for host paths containing `:` (and rejecting `,`).
//! - `DreamConfig` `[dream] enabled = true` serde alias support.

#[allow(dead_code)]
mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use brachis_core::archive::pareto::{FrontierType, ParetoArchive, is_excluded_pareto_objective};
use brachis_core::config::{DreamConfig, EvolutionConfig};
use brachis_core::eval::{
    DockerEvalConfig, DockerEvaluator, HedgedEbConfig, HedgedEbDecision, HedgedEbSequence,
};
use brachis_core::governor::Governor;
use brachis_core::model::{EvalStatus, EvalTier, VariationOpKind};
use brachis_core::storage::sqlite::SqliteStore;
use brachis_core::storage::sqlite_external::{
    WriteAccessCategory, WriteAccessRequest, verify_run_write_access,
};
use brachis_core::storage::sqlite_ledger::{claim_write_lease, ensure_run_control};
use chrono::{Duration, Utc};
use common::{make_proposal, make_report, temp_dir};

#[tokio::test]
async fn unexpired_internal_lease_rejects_missing_caller_id() {
    let dir = temp_dir("r5-lease");
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    let gov = Governor::init_run(cfg).await.expect("init run");
    let run_id = gov.run_id().clone();
    drop(gov);

    let db_path = dir.join("brachis.db");
    let store = SqliteStore::open(&db_path).expect("open db");
    let conn = store.connection();
    ensure_run_control(conn, &run_id).expect("ensure control");
    let outcome = claim_write_lease(conn, &run_id, "owner-a", 300, false).expect("claim lease");
    assert!(outcome.granted);

    // Unexpired internal run lease must reject caller_id = None.
    let err = verify_run_write_access(
        conn,
        &run_id,
        &WriteAccessRequest {
            category: Some(WriteAccessCategory::ResearchMutation),
            caller_id: None,
            lease_epoch: Some(outcome.lease_epoch),
            expected_revision: None,
            has_suspect_measurements: false,
        },
    )
    .expect_err("omitting caller_id must fail under active internal lease");
    assert!(
        err.to_string().contains("write_lease_denied"),
        "expected write_lease_denied, got: {err}"
    );

    // Same owner succeeds.
    let ok = verify_run_write_access(
        conn,
        &run_id,
        &WriteAccessRequest {
            category: Some(WriteAccessCategory::ResearchMutation),
            caller_id: Some("owner-a"),
            lease_epoch: Some(outcome.lease_epoch),
            expected_revision: None,
            has_suspect_measurements: false,
        },
    );
    assert!(ok.is_ok(), "active lease owner must be allowed: {ok:?}");

    // Expire the internal lease: ResearchMutation still fails (expired), FactReconciliation passes.
    let expired_ts = (Utc::now() - Duration::seconds(60)).to_rfc3339();
    conn.execute(
        "UPDATE run_control SET lease_expires_at = ?2 WHERE run_id = ?1",
        rusqlite::params![run_id.as_str(), expired_ts],
    )
    .expect("expire lease");
    let exp_err = verify_run_write_access(
        conn,
        &run_id,
        &WriteAccessRequest {
            category: Some(WriteAccessCategory::ResearchMutation),
            caller_id: None,
            lease_epoch: None,
            expected_revision: None,
            has_suspect_measurements: false,
        },
    )
    .expect_err("expired internal lease must reject ResearchMutation");
    assert!(
        exp_err.to_string().contains("write_lease_expired"),
        "expected write_lease_expired, got: {exp_err}"
    );
    let recon = verify_run_write_access(
        conn,
        &run_id,
        &WriteAccessRequest {
            category: Some(WriteAccessCategory::FactReconciliation),
            caller_id: None,
            lease_epoch: None,
            expected_revision: None,
            has_suspect_measurements: false,
        },
    );
    assert!(
        recon.is_ok(),
        "FactReconciliation on expired internal lease must remain allowed: {recon:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hedged_eb_burn_in_does_not_double_dip_and_skewed_tail_never_promotes() {
    let cfg = HedgedEbConfig {
        alpha: 0.05,
        bet_cap: 0.72,
        min_pairs: 2,
        max_pairs: 64,
        scale_bound: 0.0,
    };
    let mut auto = HedgedEbSequence::new(cfg, 0.0);
    let first = auto.observe(0.1);
    assert_eq!(first.pairs_observed, 1);
    assert!((first.scale - 0.4).abs() < 1e-12);
    assert_eq!(first.cs_lower, 0.0);
    assert_eq!(first.cs_upper, 1.0);
    assert!((first.mean_diff - 0.1).abs() < 1e-12);
    assert!((first.mean_unit - 0.5).abs() < 1e-12);
    assert_eq!(first.decision, HedgedEbDecision::Continue);

    // Compare pair 2 against a fresh sequence initialized with the calibrated scale directly.
    let mut fresh = HedgedEbSequence::new(cfg, 0.4);
    let second_auto = auto.observe(0.1);
    let first_fresh = fresh.observe(0.1);
    assert_eq!(second_auto.pairs_observed, 2);
    assert!((second_auto.cs_lower - first_fresh.cs_lower).abs() < 1e-15);
    assert!((second_auto.cs_upper - first_fresh.cs_upper).abs() < 1e-15);
    assert!((second_auto.mean_unit - first_fresh.mean_unit).abs() < 1e-15);

    // Skewed tail (+0.1 w.p. 0.98, -10.0 w.p. 0.02, true mean -0.102 < 0):
    // once a -10.0 spike is observed, PromoteCandidate must NEVER fire even after long +0.1 runs.
    let mut skewed = HedgedEbSequence::new(cfg, 0.4);
    let mut seen_spike = false;
    for step in 0..200 {
        let diff = if step == 10 { -10.0 } else { 0.1 };
        if diff < 0.0 {
            seen_spike = true;
        }
        let snap = skewed.observe(diff);
        if seen_spike {
            assert_ne!(
                snap.decision,
                HedgedEbDecision::PromoteCandidate,
                "skewed tail promoted at step {step}: {snap:?}"
            );
            assert!(
                snap.raw_lower < 0.0,
                "clamped negative excess must pull raw_lower below zero at step {step}: {snap:?}"
            );
        }
        if snap.mean_diff <= 0.0 {
            assert_ne!(
                snap.decision,
                HedgedEbDecision::PromoteCandidate,
                "non-positive mean_diff promoted at step {step}: {snap:?}"
            );
        }
    }

    // Symmetric upper-tail guard: +10.0 spike blocks EarlyStopReject forever.
    let mut pos_tail = HedgedEbSequence::new(cfg, 0.4);
    pos_tail.observe(10.0);
    for step in 1..60 {
        let snap = pos_tail.observe(-0.1);
        assert_ne!(
            snap.decision,
            HedgedEbDecision::EarlyStopReject,
            "clamped positive tail rejected early at step {step}: {snap:?}"
        );
        assert!(snap.raw_upper > 0.0);
    }
}

#[test]
fn pareto_archive_excludes_diagnostic_keys_and_enforces_rel_margin() {
    let excluded_keys = [
        "sequential_e_value",
        "abba_optional_stopping",
        "online_fdr_e_value",
        "online_fdr_alpha_t",
        "online_fdr_threshold",
        "online_fdr_discoveries",
        "drift_recalibrated",
        "hedged_eb_lower",
        "hedged_eb_upper",
        "online_fdr_custom_metric",
        "_internal_debug_score",
    ];
    for key in excluded_keys {
        assert!(
            is_excluded_pareto_objective(key),
            "expected Pareto exclusion for diagnostic key {key}"
        );
    }

    let mut arch = ParetoArchive::new(FrontierType::Objective).with_rel_margin(0.005);
    let c1 = brachis_core::model::CandidateId::new();
    let c2 = brachis_core::model::CandidateId::new();
    let c3 = brachis_core::model::CandidateId::new();

    let mut diag_only = BTreeMap::new();
    for key in excluded_keys {
        diag_only.insert(key.to_owned(), 999.0);
    }
    assert!(!arch.would_enter(&BTreeMap::new(), &diag_only));
    assert!(!arch.update_candidate(c1, 1.0, &BTreeMap::new(), &diag_only, None));
    assert!(arch.frontier_mapping().is_empty());

    // Leader with score 10.0; +1e-12 jitter and +0.004*10 must NOT replace or tie.
    assert!(arch.update_candidate(
        c1,
        10.0,
        &BTreeMap::new(),
        &BTreeMap::from([("combined_score".to_owned(), 10.0)]),
        None
    ));
    assert!(!arch.update_candidate(
        c2,
        10.0 + 1e-12,
        &BTreeMap::new(),
        &BTreeMap::from([("combined_score".to_owned(), 10.0 + 1e-12)]),
        None
    ));
    assert!(!arch.update_candidate(
        c2,
        10.04,
        &BTreeMap::new(),
        &BTreeMap::from([("combined_score".to_owned(), 10.04)]),
        None
    ));
    let front_after_jitter = arch.frontier_mapping();
    let key = brachis_core::archive::pareto::FrontierKey::Objective("combined_score".to_owned());
    assert_eq!(front_after_jitter[&key].len(), 1);
    assert!(front_after_jitter[&key].contains(&c1));

    // Strict improvement beyond 0.5% margin replaces the leader cleanly.
    assert!(arch.update_candidate(
        c3,
        10.06,
        &BTreeMap::new(),
        &BTreeMap::from([("combined_score".to_owned(), 10.06)]),
        None
    ));
    let front_after_win = arch.frontier_mapping();
    assert_eq!(front_after_win[&key].len(), 1);
    assert!(front_after_win[&key].contains(&c3));

    // Explicit rel_margin = 0.0 retains exact-tie behavior.
    let mut tie_arch = ParetoArchive::new(FrontierType::Objective).with_rel_margin(0.0);
    assert!(tie_arch.update_candidate(
        c1,
        10.0,
        &BTreeMap::new(),
        &BTreeMap::from([("combined_score".to_owned(), 10.0)]),
        None
    ));
    assert!(tie_arch.update_candidate(
        c2,
        10.0,
        &BTreeMap::new(),
        &BTreeMap::from([("combined_score".to_owned(), 10.0)]),
        None
    ));
    assert_eq!(tie_arch.frontier_mapping()[&key].len(), 2);
}

#[tokio::test]
async fn pregate_rejects_sibling_minhash_clone_relative_to_other_parent() {
    let dir = temp_dir("r5-sibling-minhash");
    let mut cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        ..EvolutionConfig::default()
    };
    cfg.database.soft_novelty_gate = false;
    cfg.database.similarity_threshold = Some(0.90);
    let mut gov = Governor::init_run(cfg).await.expect("init run");

    let parent_code = r#"def solve(items):
    total = 0
    for val in items:
        total += val
    return total
"#;
    let seed = make_proposal(parent_code, VariationOpKind::Seed, None);
    let seed_out = gov
        .evaluate_and_commit(
            seed.clone(),
            Some(make_report(
                seed.id,
                EvalStatus::Passed,
                EvalTier::Full,
                Some(10.0),
            )),
        )
        .await
        .expect("commit parent");
    assert!(seed_out.acceptance.champion_promoted);

    // Stepping stone S differs sharply from P_0 and enters the archive/Pareto front while
    // keeping P_0 as the global champion.
    let sibling_code = r#"def compute_histogram_signature(values, bucket_width, offset_shift, cap_limit):
    buckets = {}
    running_sum = 0
    peak_count = 0
    for index, raw_entry in enumerate(values):
        shifted = raw_entry + offset_shift
        if shifted < 0:
            shifted = 0
        key = shifted // bucket_width
        if key > cap_limit:
            key = cap_limit
        prev = buckets.get(key, 0) + 1
        buckets[key] = prev
        if prev > peak_count:
            peak_count = prev
        running_sum += index
    spare_marker = running_sum + 0
    return buckets, peak_count, running_sum
"#;
    let sib_prop = make_proposal(
        sibling_code,
        VariationOpKind::FullRewrite,
        Some(seed_out.candidate_id),
    );
    let mut sib_rep = make_report(sib_prop.id, EvalStatus::Passed, EvalTier::Full, Some(9.5));
    sib_rep
        .measurements
        .per_task_scores
        .insert("niche_hist".to_owned(), 100.0);
    let sib_out = gov
        .evaluate_and_commit(sib_prop, Some(sib_rep))
        .await
        .expect("commit sibling stepping stone");
    assert!(sib_out.acceptance.stepping_stone_admitted);
    assert!(!sib_out.acceptance.champion_promoted);
    assert_eq!(
        gov.progress().best_candidate_id,
        Some(seed_out.candidate_id)
    );

    // Clone C deletes one single dead line from S: not exact SHA duplicate, distinct alpha skeleton
    // from S, huge hunk relative to parent P_0, yet empty added hunk vs sibling S.
    let clone_code = sibling_code.replace("    spare_marker = running_sum + 0\n", "");
    let clone_prop = make_proposal(
        &clone_code,
        VariationOpKind::E1Explore,
        Some(seed_out.candidate_id),
    );
    let clone_out = gov
        .evaluate_and_commit(
            clone_prop.clone(),
            Some(make_report(
                clone_prop.id,
                EvalStatus::Passed,
                EvalTier::Full,
                Some(11.0),
            )),
        )
        .await
        .expect("evaluate_and_commit returns PreGate::Reject outcome");
    assert!(!clone_out.acceptance.stepping_stone_admitted);
    assert!(!clone_out.acceptance.champion_promoted);
    let brachis_core::model::PreGateVerdict::Reject { reasons } = clone_out.pre_gate else {
        panic!(
            "expected PreGateVerdict::Reject for sibling clone, got {:?}",
            clone_out.pre_gate
        );
    };
    let msg = reasons.join("; ");
    assert!(
        msg.contains("near-duplicate clone of archived sibling")
            && msg.contains(&sib_out.candidate_id.to_string()),
        "expected sibling confirmation rejection naming {}, got: {msg}",
        sib_out.candidate_id
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn docker_args_use_mount_for_colon_paths_and_reject_colon_comma() {
    let mut cfg =
        DockerEvalConfig::new("python:3.12-slim", vec!["python3".into(), "eval.py".into()]);
    cfg.python_bridge = true;
    let ev = DockerEvaluator::new(cfg);

    let ws_colon = PathBuf::from("/tmp/proj:alpha/ws");
    let cand_colon = PathBuf::from("/tmp/stage:beta/cand");
    let args = ev.build_docker_args_with_name(
        &ws_colon,
        "evolve-colon-test",
        &[(cand_colon, "/candidate".into())],
        None,
    );
    assert!(
        args.windows(2).any(|w| w[0] == "--mount"
            && w[1] == "type=bind,src=/tmp/proj:alpha/ws,dst=/workspace,readonly"),
        "missing --mount for colon workspace path: {args:?}"
    );
    assert!(
        args.windows(2).any(|w| w[0] == "--mount"
            && w[1] == "type=bind,src=/tmp/stage:beta/cand,dst=/candidate,readonly"),
        "missing --mount for colon candidate path: {args:?}"
    );

    // Paths containing both ':' and ',' cannot be represented safely in CSV-delimited --mount.
    let bad_path = PathBuf::from("/tmp/proj:alpha,beta/ws");
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ev.build_docker_args(&bad_path);
    }));
    assert!(
        panicked.is_err(),
        "expected error for path with ':' and ','"
    );
}

#[test]
fn dream_config_accepts_enabled_toml_alias() {
    let enabled_cfg: DreamConfig = toml::from_str("enabled = true\n").expect("parse enabled=true");
    assert!(enabled_cfg.enable_dream_replay);

    let disabled_cfg: DreamConfig =
        toml::from_str("enabled = false\n").expect("parse enabled=false");
    assert!(!disabled_cfg.enable_dream_replay);

    let canonical_cfg: DreamConfig =
        toml::from_str("enable_dream_replay = false\n").expect("parse canonical field");
    assert!(!canonical_cfg.enable_dream_replay);
}

#[test]
fn readme_evolve_toml_examples_parse_verbatim_with_zero_unknown_keys() {
    use brachis_core::config::ModelEndpointConfig;
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let default_schema = serde_json::to_value(EvolutionConfig::default()).unwrap();
    let model_schema = serde_json::to_value(ModelEndpointConfig::default()).unwrap();

    for name in ["README.md", "README_CN.md"] {
        let md = fs::read_to_string(repo_root.join(name)).expect("read README");
        let marker = "```toml\npreset = \"adaptive\"";
        let start = md.find(marker).expect("find brachis.toml snippet");
        let after_fence = &md[start + "```toml\n".len()..];
        let end = after_fence.find("\n```").expect("closing fence");
        let toml_src = &after_fence[..end];

        let cfg = EvolutionConfig::from_toml_str(toml_src)
            .unwrap_or_else(|e| panic!("{name} brachis.toml failed to parse: {e}"));
        assert_eq!(cfg.preset, brachis_core::config::Preset::Adaptive);
        assert!(cfg.dream.enable_dream_replay);
        assert_eq!(cfg.evaluator.paired_abba_repeats, 2);
        assert_eq!(cfg.llm.models.len(), 1);
        assert_eq!(cfg.llm.models[0].provider.as_deref(), Some("openai"));
        assert_eq!(cfg.llm.models[0].name, "gpt-5");

        let raw: serde_json::Value = toml::from_str(toml_src).unwrap();
        assert_keys_in_schema(
            raw.as_object().unwrap(),
            default_schema.as_object().unwrap(),
            model_schema.as_object().unwrap(),
            name,
            "",
        );
    }
}

fn assert_keys_in_schema(
    actual: &serde_json::Map<String, serde_json::Value>,
    schema: &serde_json::Map<String, serde_json::Value>,
    model_schema: &serde_json::Map<String, serde_json::Value>,
    doc: &str,
    prefix: &str,
) {
    for (k, v) in actual {
        let path = if prefix.is_empty() {
            k.clone()
        } else {
            format!("{prefix}.{k}")
        };
        assert!(
            schema.contains_key(k),
            "{doc} brachis.toml contains unknown key '{path}'"
        );
        if path == "llm.models"
            && let Some(arr) = v.as_array()
        {
            for item in arr {
                for mk in item.as_object().unwrap().keys() {
                    assert!(
                        model_schema.contains_key(mk),
                        "{doc} brachis.toml contains unknown key 'llm.models.{mk}'"
                    );
                }
            }
        } else if let (Some(sub_a), Some(sub_s)) = (v.as_object(), schema[k].as_object())
            && !sub_s.is_empty()
        {
            assert_keys_in_schema(sub_a, sub_s, model_schema, doc, &path);
        }
    }
}

#[test]
fn docker_args_reject_option_injection_relative_workdir_and_invalid_env_keys() {
    let ws = PathBuf::from("/tmp/evolve-docker-sec-ws");
    let assert_rejected = |label: &str, cfg: DockerEvalConfig| {
        let ev = DockerEvaluator::new(cfg);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ev.build_docker_args(&ws);
        }));
        assert!(panicked.is_err(), "expected rejection for {label}");
    };

    let base_cfg =
        || DockerEvalConfig::new("python:3.12-slim", vec!["python3".into(), "eval.py".into()]);

    let mut cfg = base_cfg();
    cfg.image = "--privileged".into();
    assert_rejected("dash-prefixed image", cfg);

    let mut cfg = base_cfg();
    cfg.image = String::new();
    assert_rejected("empty image", cfg);

    let mut cfg = base_cfg();
    cfg.image = "python:3.12\n--privileged".into();
    assert_rejected("newline in image", cfg);

    let mut cfg = base_cfg();
    cfg.user = Some("-u".into());
    assert_rejected("dash-prefixed user", cfg);

    let mut cfg = base_cfg();
    cfg.platform = Some("--foo".into());
    assert_rejected("dash-prefixed platform", cfg);

    let mut cfg = base_cfg();
    cfg.workdir_in_container = "workspace".into();
    assert_rejected("relative workdir_in_container", cfg);

    let mut cfg = base_cfg();
    cfg.extra_mounts.push("-v/host:/ctr".into());
    assert_rejected("dash-prefixed extra_mounts", cfg);

    for bad_key in ["BAD=KEY", "1BAD", "A\nB", "A\0B", ""] {
        let mut cfg = base_cfg();
        cfg.env_vars.insert(bad_key.into(), "1".into());
        assert_rejected(&format!("invalid env key {bad_key:?}"), cfg);
    }

    let mut valid = base_cfg();
    valid.env_vars.insert("_VALID_KEY_9".into(), "ok".into());
    let args = DockerEvaluator::new(valid).build_docker_args(&ws);
    assert!(args.iter().any(|a| a == "_VALID_KEY_9=ok"));
}

#[test]
fn render_sbpl_profile_filters_non_sockets_and_allows_real_unix_socket() {
    use brachis_core::eval::sandbox::{
        SandboxProfile, render_sbpl_profile, validate_unix_socket_path,
    };

    let dir = temp_dir("r6-sbpl-sock");
    let reg_file = dir.join("not_a_socket.sock");
    fs::write(&reg_file, b"hello").expect("write regular file");
    let sub_dir = dir.join("dir_not_sock");
    fs::create_dir_all(&sub_dir).expect("create subdir");
    let missing = dir.join("does_not_exist.sock");

    assert!(validate_unix_socket_path(&reg_file).is_err());
    assert!(validate_unix_socket_path(&sub_dir).is_err());
    assert!(validate_unix_socket_path(&missing).is_err());

    let mut sockets = vec![reg_file.clone(), sub_dir.clone(), missing.clone()];
    #[cfg(unix)]
    let real_sock_and_listener = {
        use std::os::unix::net::UnixListener;
        let sock_path = std::env::temp_dir().join(format!(
            "evolve-r6-sock-{}.sock",
            uuid::Uuid::now_v7().simple()
        ));
        let listener = UnixListener::bind(&sock_path).expect("bind unix socket");
        let canonical = validate_unix_socket_path(&sock_path).expect("valid unix socket");
        sockets.push(sock_path.clone());
        (sock_path, canonical, listener)
    };

    let profile = SandboxProfile::restricted(Vec::new()).with_unix_sockets(sockets);
    let sbpl = render_sbpl_profile(&profile);

    for bad in [&reg_file, &sub_dir, &missing] {
        let name = bad.file_name().unwrap().to_string_lossy();
        assert!(
            !sbpl.contains(name.as_ref()),
            "SBPL must omit non-socket path {name}: {sbpl}"
        );
    }

    #[cfg(unix)]
    {
        let (sock_path, canonical, listener) = real_sock_and_listener;
        let canon_str = canonical.to_string_lossy();
        assert!(
            sbpl.contains(&format!("(allow file-write* (literal \"{canon_str}\"))")),
            "SBPL must allow file-write* for real unix socket {canon_str}: {sbpl}"
        );
        assert!(
            sbpl.contains(&format!(
                "(allow network-outbound (local unix-socket (path-literal \"{canon_str}\")))"
            )),
            "SBPL must allow network-outbound for real unix socket {canon_str}: {sbpl}"
        );
        drop(listener);
        let _ = fs::remove_file(&sock_path);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn check_guard_metrics_enforces_relative_tolerance_on_fractional_metrics() {
    use brachis_core::eval::check_guard_metrics;

    // Lower-is-better metric: 0.10 with tol=0.25 permits up to 0.125.
    let inc = BTreeMap::from([("latency_ms".to_owned(), 0.10)]);
    let guards = BTreeMap::from([("latency_ms".to_owned(), 0.25)]);
    assert!(
        check_guard_metrics(
            &BTreeMap::from([("latency_ms".to_owned(), 0.15)]),
            &inc,
            &guards
        )
        .is_err(),
        "0.15 exceeds 25% regression from 0.10"
    );
    assert!(
        check_guard_metrics(
            &BTreeMap::from([("latency_ms".to_owned(), 0.12)]),
            &inc,
            &guards
        )
        .is_ok(),
        "0.12 is within 25% regression from 0.10"
    );

    // Higher-is-better metric: 0.10 with tol=0.25 permits down to 0.075.
    let inc_acc = BTreeMap::from([("accuracy".to_owned(), 0.10)]);
    let guards_acc = BTreeMap::from([("accuracy".to_owned(), 0.25)]);
    assert!(
        check_guard_metrics(
            &BTreeMap::from([("accuracy".to_owned(), 0.07)]),
            &inc_acc,
            &guards_acc
        )
        .is_err(),
        "0.07 drops below 25% tolerance floor 0.075"
    );
    assert!(
        check_guard_metrics(
            &BTreeMap::from([("accuracy".to_owned(), 0.08)]),
            &inc_acc,
            &guards_acc
        )
        .is_ok(),
        "0.08 stays above 25% tolerance floor 0.075"
    );
}

#[test]
fn preset_deserializes_hyphenated_and_compact_aliases_from_toml_and_json() {
    use brachis_core::config::Preset;

    let cases = [
        ("micro-kernel", Preset::MicroKernel),
        ("microkernel", Preset::MicroKernel),
        ("auto-research", Preset::MicroKernel),
        ("mcts-ahd", Preset::Breakthrough),
        ("re-evo", Preset::Breakthrough),
        ("open-evolve", Preset::Adaptive),
        ("ada-evolve", Preset::Adaptive),
        ("sky-opt", Preset::Adaptive),
    ];
    for (raw, expected) in cases {
        let from_toml = EvolutionConfig::from_toml_str(&format!("preset = \"{raw}\"\n"))
            .unwrap_or_else(|e| panic!("TOML preset {raw:?} failed: {e}"));
        assert_eq!(from_toml.preset, expected, "TOML alias {raw:?}");

        let from_json: Preset = serde_json::from_str(&format!("\"{raw}\""))
            .unwrap_or_else(|e| panic!("JSON preset {raw:?} failed: {e}"));
        assert_eq!(from_json, expected, "JSON alias {raw:?}");
    }
}

#[tokio::test]
async fn set_run_lifecycle_state_syncs_status_and_commit_preserves_non_running() {
    use brachis_core::governor::EngineHandle;
    use brachis_core::storage::sqlite_ledger::{RunLifecycleState, set_run_lifecycle_state};

    let dir = temp_dir("r6-lifecycle-status");
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        max_iterations: 20,
        ..EvolutionConfig::default()
    };
    let handle = EngineHandle::init_run(cfg).await.expect("init run");
    let run_id = handle.run_id().clone();
    let db_path = dir.join("brachis.db");

    for (lifecycle, expected_status, idx) in [
        (RunLifecycleState::Paused, "paused", 1),
        (RunLifecycleState::Completed, "completed", 2),
        (RunLifecycleState::Cancelled, "cancelled", 3),
    ] {
        let store = SqliteStore::open(&db_path).expect("open db");
        set_run_lifecycle_state(store.connection(), &run_id, lifecycle, Some("test"))
            .expect("set lifecycle");
        assert_eq!(
            store.get_run(&run_id).expect("get run").unwrap().status,
            expected_status
        );
        drop(store);

        let prop = make_proposal(
            &format!("def solve_{idx}(): return {idx}\n"),
            VariationOpKind::FullRewrite,
            None,
        );
        let rep = make_report(
            prop.id,
            EvalStatus::Passed,
            EvalTier::Full,
            Some(idx as f64),
        );
        handle
            .evaluate_and_commit(prop, Some(rep))
            .await
            .expect("commit under non-running lifecycle");

        let store = SqliteStore::open(&db_path).expect("reopen db");
        assert_eq!(
            store.get_run(&run_id).expect("get run").unwrap().status,
            expected_status,
            "commit_evaluated must preserve {expected_status}"
        );
    }

    // `halted` status must not be overwritten back to `running` by lifecycle=Running.
    let store = SqliteStore::open(&db_path).expect("open db");
    store
        .connection()
        .execute(
            "UPDATE runs SET status = 'halted' WHERE id = ?1",
            [run_id.as_str()],
        )
        .expect("mark run halted");
    set_run_lifecycle_state(
        store.connection(),
        &run_id,
        RunLifecycleState::Running,
        None,
    )
    .expect("set lifecycle running");
    assert_eq!(
        store.get_run(&run_id).expect("get run").unwrap().status,
        "halted"
    );

    drop(store);
    drop(handle);
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn apply_resume_overrides_persists_config_and_clears_iteration_halt() {
    use brachis_core::eval::python_bridge::is_python_interpreter_bin;
    use brachis_core::governor::{EngineHandle, ResumeConfigOverrides};

    assert!(is_python_interpreter_bin("python"));
    assert!(is_python_interpreter_bin("python3"));
    assert!(is_python_interpreter_bin("/opt/homebrew/bin/python3.12"));
    assert!(is_python_interpreter_bin("python3.13.exe"));
    assert!(!is_python_interpreter_bin("python3-custom"));
    assert!(!is_python_interpreter_bin("python3."));
    assert!(!is_python_interpreter_bin("bash"));

    let dir = temp_dir("r6-resume-overrides");
    let cfg = EvolutionConfig {
        state_dir: dir.clone(),
        workspace_dir: dir.clone(),
        max_iterations: 1,
        ..EvolutionConfig::default()
    };
    let handle = EngineHandle::init_run(cfg).await.expect("init run");
    let run_id = handle.run_id().clone();

    // Run 1 iteration to trip `max_iterations reached (1)`.
    let prop = make_proposal(
        "def solve(): return 1\n",
        VariationOpKind::FullRewrite,
        None,
    );
    let rep = make_report(prop.id, EvalStatus::Passed, EvalTier::Full, Some(1.0));
    handle
        .evaluate_and_commit(prop, Some(rep))
        .await
        .expect("commit first iteration");
    assert!(handle.is_halted().await);
    handle.checkpoint().await.expect("checkpoint halted state");

    // Validation failures must not mutate config or clear halt.
    assert!(
        handle
            .apply_resume_overrides(ResumeConfigOverrides {
                target_score: Some(f64::NAN),
                ..ResumeConfigOverrides::default()
            })
            .await
            .is_err()
    );
    assert!(
        handle
            .apply_resume_overrides(ResumeConfigOverrides {
                guard_metrics: Some(BTreeMap::from([("latency_ms".to_owned(), -0.1)])),
                ..ResumeConfigOverrides::default()
            })
            .await
            .is_err()
    );
    assert!(handle.is_halted().await);

    let updated = handle
        .apply_resume_overrides(ResumeConfigOverrides {
            max_iterations: Some(5),
            target_score: Some(0.95),
            early_stopping_patience: Some(7),
            max_code_length: Some(4096),
            guard_metrics: Some(BTreeMap::from([("latency_ms".to_owned(), 0.1)])),
            enforce_change_manifest: Some(true),
        })
        .await
        .expect("apply resume overrides");

    assert_eq!(updated.max_iterations, 5);
    assert_eq!(updated.target_score, Some(0.95));
    assert_eq!(updated.early_stopping_patience, Some(7));
    assert_eq!(updated.prompt.max_code_length, 4096);
    assert_eq!(
        updated.evaluator.guard_metrics.get("latency_ms"),
        Some(&0.1)
    );
    assert!(updated.metrology.enforce_change_manifest);
    assert!(!handle.is_halted().await);

    // Reopen from SQLite to prove config, status, and cleared hard_stop_state persisted.
    drop(handle);
    let reopened = EngineHandle::open_run(&dir, run_id.clone())
        .await
        .expect("reopen run");
    assert!(!reopened.is_halted().await);
    let cfg_reloaded = reopened
        .apply_resume_overrides(ResumeConfigOverrides::default())
        .await
        .expect("inspect reloaded config");
    assert_eq!(cfg_reloaded.max_iterations, 5);
    assert_eq!(cfg_reloaded.target_score, Some(0.95));
    assert_eq!(cfg_reloaded.early_stopping_patience, Some(7));
    assert_eq!(cfg_reloaded.prompt.max_code_length, 4096);
    assert_eq!(
        cfg_reloaded.evaluator.guard_metrics.get("latency_ms"),
        Some(&0.1)
    );
    assert!(cfg_reloaded.metrology.enforce_change_manifest);

    let store = SqliteStore::open(dir.join("brachis.db")).expect("open db");
    let run_row = store.get_run(&run_id).expect("get run").unwrap();
    assert_eq!(run_row.status, "running");
    assert_eq!(run_row.config.max_iterations, 5);
    assert_eq!(run_row.config.target_score, Some(0.95));
    assert_eq!(run_row.config.early_stopping_patience, Some(7));
    assert_eq!(run_row.config.prompt.max_code_length, 4096);
    assert_eq!(
        run_row.config.evaluator.guard_metrics.get("latency_ms"),
        Some(&0.1)
    );
    assert!(run_row.config.metrology.enforce_change_manifest);
    let hs_val = store
        .get_bandit_state(&run_id, "hard_stop_state")
        .expect("get hard_stop_state")
        .expect("hard_stop_state must exist");
    assert_eq!(hs_val["halted"], false);

    drop(store);
    drop(reopened);
    let _ = fs::remove_dir_all(&dir);
}
