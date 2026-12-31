//! Standalone deterministic release benchmark across 8 `brachis-core` hot paths
//! (plus `novelty_index_check_500` for LSH-indexed `NoveltyIndex` comparison).
//!
//! Emits structured JSON to stdout and brief progress lines to stderr.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use brachis_core::archive::map_elites::MapElitesArchive;
use brachis_core::archive::mcts::MctsTree;
use brachis_core::archive::pareto::{FrontierType, ParetoArchive};
use brachis_core::code::blocks::enforce_evolve_blocks;
use brachis_core::code::diff::{DiffBlock, apply_diff_blocks, code_sha256};
use brachis_core::code::novelty::{LocalNoveltyChecker, NoveltyIndex};
use brachis_core::code::params::substitute_evolve_params;
use brachis_core::config::{DatabaseConfig, EvolutionConfig, FeatureScaling};
use brachis_core::model::{
    AdaptiveSignal, ArmOutcome, CandidateId, EvalEvidence, EvalReport, EvalStatus, EvalTier,
    IntegrityChecks, IslandId, IslandScope, MeasurementTensor, Program, RunId, TpeParamSpec,
    TpeSpace, TpeTrial, VariationOpKind,
};
use brachis_core::selection::bandit::AsymmetricUcb;
use brachis_core::selection::parent::{ParentStrategyKind, UnifiedParentSelector};
use brachis_core::storage::actor::{CandidateCommitBundle, PersistenceConfig, PersistenceHandle};
use brachis_core::storage::sqlite::{CandidateQuery, MapEliteCellRow, RunRecord};
use brachis_core::traits::{ArchiveIndex, ArmScheduler, ParentSelector};
use brachis_core::tuner::space::SearchSpace;
use brachis_core::tuner::tpe::{MultivariateTpe, TpeConfig};
use chrono::Utc;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};
use uuid::Uuid;

fn det_id(tag: u64, idx: u64) -> CandidateId {
    let raw = ((tag as u128) << 64) | (idx as u128 + 1);
    CandidateId::from_uuid(Uuid::from_u128(raw))
}

fn percentile_us(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (p.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

struct BenchSummaryInput<'a> {
    name: &'a str,
    description: &'a str,
    warmup_iters: usize,
    batch_us: &'a [f64],
    ops_per_batch: usize,
    per_op_us: Option<&'a [f64]>,
    breakdown: Value,
    checksum: f64,
}

fn summarize(input: BenchSummaryInput<'_>) -> Value {
    let BenchSummaryInput {
        name,
        description,
        warmup_iters,
        batch_us,
        ops_per_batch,
        per_op_us,
        breakdown,
        checksum,
    } = input;
    let med = percentile_us(batch_us, 50.0);
    let p95 = percentile_us(batch_us, 95.0);
    let min = batch_us.iter().copied().fold(f64::INFINITY, f64::min);
    let max = batch_us.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (op_med, op_p95) = if let Some(ops) = per_op_us {
        (percentile_us(ops, 50.0), percentile_us(ops, 95.0))
    } else {
        (
            med / ops_per_batch.max(1) as f64,
            p95 / ops_per_batch.max(1) as f64,
        )
    };
    json!({
        "name": name,
        "description": description,
        "warmup_iters": warmup_iters,
        "samples": batch_us.len(),
        "ops_per_batch": ops_per_batch,
        "batch_median_us": round2(med),
        "batch_p95_us": round2(p95),
        "batch_min_us": round2(min),
        "batch_max_us": round2(max),
        "per_op_median_us": round2(op_med),
        "per_op_p95_us": round2(op_p95),
        "breakdown": breakdown,
        "checksum": round2(checksum),
    })
}

/// Generates a deterministic 200-line Python program (~6.5 KB).
fn make_python_program(seed: usize, mutate_variant: Option<usize>) -> String {
    let mut s = String::with_capacity(8192);
    let _ = writeln!(s, "\"\"\"Heuristic solver variant {seed}.\"\"\"");
    let _ = writeln!(s, "import math");
    let _ = writeln!(s, "from typing import List, Tuple");
    for block in 0..19 {
        let m = match mutate_variant {
            Some(v) if (block + v) % 7 == 0 => v + 1000,
            _ => seed,
        };
        let coef = ((m * 37 + block * 13) % 97) as f64 / 100.0 + 0.1;
        let step = (m + block * 3) % 11 + 1;
        let _ = writeln!(
            s,
            "def helper_{block:02}(xs: List[float], bias: float) -> float:"
        );
        let _ = writeln!(s, "    acc = bias * {coef:.3}");
        let _ = writeln!(s, "    scale = math.sqrt({step}.0 + abs(bias))");
        let _ = writeln!(s, "    for i in range(0, len(xs), {step}):");
        let _ = writeln!(s, "        val = xs[i] * {coef:.3} + {block}.0");
        let _ = writeln!(s, "        if val > scale:");
        let _ = writeln!(s, "            acc += val / (scale + 1e-6)");
        let _ = writeln!(s, "        else:");
        let _ = writeln!(s, "            acc -= val * 0.25 + {step}.0 * 0.01");
        let _ = writeln!(s, "    return acc + float({m} % 29) * 0.001");
    }
    let _ = writeln!(
        s,
        "def score_candidate(xs: List[float]) -> Tuple[float, float]:"
    );
    let _ = writeln!(s, "    total = 0.0");
    let _ = writeln!(s, "    peak = -1e9");
    let _ = writeln!(s, "    for idx in range(19):");
    let _ = writeln!(s, "        total += helper_00(xs, float(idx + {seed} % 5))");
    let _ = writeln!(s, "        peak = max(peak, total)");
    let _ = writeln!(s, "    return total, peak");
    // Pad deterministically to exactly 200 lines.
    let current = s.lines().count();
    for k in current..200 {
        let _ = writeln!(s, "# meta_{seed}_{k}: weight={}", (seed * 7 + k) % 101);
    }
    s
}

/// Generates a deterministic 300-line Python source file with 2 evolve blocks and 6 params.
fn make_code_ops_fixture() -> String {
    let mut s = String::with_capacity(12_000);
    let _ = writeln!(s, "# Immutable module header");
    let _ = writeln!(
        s,
        "LR = 1e-3  # EVOLVE-PARAM(lr, low=1e-5, high=0.1, type=float, log=true)"
    );
    let _ = writeln!(
        s,
        "ALPHA = 0.25  # EVOLVE-PARAM(alpha, low=0.0, high=1.0, type=float)"
    );
    let _ = writeln!(s, "# EVOLVE-PARAM(depth, low=2, high=16, type=int, step=2)");
    let _ = writeln!(s, "DEPTH = 4");
    let _ = writeln!(
        s,
        "BEAM = 8  # EVOLVE-PARAM(beam, low=2, high=32, type=int, step=2)"
    );
    let _ = writeln!(
        s,
        "MODE = 'fast'  # EVOLVE-PARAM(mode, type=cat, choices=[\"fast\", \"exact\", \"hybrid\"])"
    );
    let _ = writeln!(
        s,
        "TEMP = 0.7  # EVOLVE-PARAM(temp, low=0.1, high=2.0, type=float)"
    );
    for i in 0..80 {
        let _ = writeln!(s, "CONST_{i:02} = {}", i * 17 + 3);
    }
    let _ = writeln!(s, "# EVOLVE-BLOCK-START");
    for i in 0..60 {
        let _ = writeln!(s, "def block_a_{i:02}(x):");
        let _ = writeln!(s, "    return x * {i} + ALPHA");
    }
    let _ = writeln!(s, "# EVOLVE-BLOCK-END");
    for i in 0..40 {
        let _ = writeln!(s, "FROZEN_{i:02} = 'section_{i}'");
    }
    let _ = writeln!(s, "# EVOLVE-BLOCK-START");
    for i in 0..20 {
        let _ = writeln!(s, "def block_b_{i:02}(y):");
        let _ = writeln!(s, "    return y + DEPTH * {i}");
    }
    let _ = writeln!(s, "# EVOLVE-BLOCK-END");
    let current = s.lines().count();
    for k in current..300 {
        let _ = writeln!(s, "# footer_line_{k:03} = {}", k % 13);
    }
    s
}

fn make_program(
    run_id: &RunId,
    tag: u64,
    idx: usize,
    island: usize,
    score: f64,
    code: String,
) -> Program {
    let mut metrics = BTreeMap::new();
    metrics.insert("combined_score".to_owned(), score);
    metrics.insert("accuracy".to_owned(), (score * 0.8 + 0.1).clamp(0.0, 1.0));
    metrics.insert("speed".to_owned(), ((idx * 17 % 100) as f64) / 100.0);
    let mut features = BTreeMap::new();
    features.insert("complexity".to_owned(), code.len() as f64);
    features.insert(
        "diversity".to_owned(),
        ((idx * 29 + island * 7) % 100) as f64 / 10.0,
    );
    let id = det_id(tag, idx as u64);
    let code_hash = code_sha256(&code);
    let op = match idx % 4 {
        0 => VariationOpKind::Diff,
        1 => VariationOpKind::E1Explore,
        2 => VariationOpKind::Crossover,
        _ => VariationOpKind::M1Modify,
    };
    let status = if idx % 10 == 9 {
        EvalStatus::Failed
    } else {
        EvalStatus::Passed
    };
    Program {
        id,
        run_id: run_id.clone(),
        parent_id: if idx > 0 {
            Some(det_id(tag, (idx - 1) as u64))
        } else {
            None
        },
        secondary_parent_ids: Vec::new(),
        island_id: IslandId::new(island),
        generation: (idx / 10) as u64,
        iteration_found: idx as u64,
        code,
        language: "python".to_owned(),
        code_hash,
        git_oid: None,
        metrics,
        features,
        eval_report: Some(EvalReport {
            candidate_id: id,
            status,
            tier: EvalTier::Fast,
            primary_score: Some(score),
            measurements: MeasurementTensor::default(),
            evidence: EvalEvidence::default(),
            integrity: IntegrityChecks::default(),
            duration_ms: 12,
            evaluated_at: Utc::now(),
            error_message: None,
        }),
        variation_op: Some(op),
        migrant: false,
        offspring_count: (idx % 7) as u64,
        candidate_files: BTreeMap::new(),
        entrypoint_path: None,
        paradigm: None,
        search_mode: None,
        branch_index: None,
        acceptance: brachis_core::AcceptanceState::Pending,
        tokens_used: None,
        changes_description: None,
        tpe_params: None,
        migrated_from_island: None,
        migration_reason: None,
        metadata: BTreeMap::new(),
        created_at: Utc::now(),
    }
}

fn bench_novelty_check_500() -> Value {
    eprintln!("[bench] 1/8 novelty_check_500 ...");
    let checker = LocalNoveltyChecker::default();
    let archive_codes: Vec<(CandidateId, String)> = (0..500)
        .map(|i| (det_id(1, i as u64), make_python_program(i, None)))
        .collect();
    let archive_refs: Vec<(CandidateId, &str)> = archive_codes
        .iter()
        .map(|(id, c)| (*id, c.as_str()))
        .collect();
    let queries: Vec<String> = (0..200)
        .map(|q| make_python_program((q * 3) % 500, Some(q + 1)))
        .collect();

    // Warmup 5 queries.
    let mut sink = 0.0;
    for q in queries.iter().take(5) {
        let rep = checker.check(q, VariationOpKind::E1Explore, &archive_refs);
        sink += rep.max_similarity;
    }

    // 1 timed full sweep of 200 queries x 500 archive programs = 100,000 comparisons.
    let mut per_query_us = Vec::with_capacity(queries.len());
    let mut novel_count = 0usize;
    let t_batch = Instant::now();
    for q in &queries {
        let t0 = Instant::now();
        let rep = checker.check(q, VariationOpKind::E1Explore, &archive_refs);
        per_query_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        if rep.is_novel {
            novel_count += 1;
        }
        sink += rep.max_similarity;
    }
    let batch_total_us = t_batch.elapsed().as_secs_f64() * 1_000_000.0;

    summarize(BenchSummaryInput {
        name: "novelty_check_500",
        description: "LocalNoveltyChecker::check (E1Explore) against 500 200-line Python programs, 200 queries",
        warmup_iters: 5,
        batch_us: &[batch_total_us],
        ops_per_batch: 200,
        per_op_us: Some(&per_query_us),
        breakdown: json!({
            "archive_size": 500,
            "program_lines": 200,
            "avg_program_bytes": archive_codes[0].1.len(),
            "novel_count": novel_count,
            "per_comparison_mean_us": round2(batch_total_us / (200.0 * 500.0)),
        }),
        checksum: sink,
    })
}

/// Benchmarks persistent LSH-indexed `NoveltyIndex::check` on the exact same 500x200 workload.
fn bench_novelty_index_check_500() -> Value {
    eprintln!("[bench] extra novelty_index_check_500 ...");
    let archive_codes: Vec<(CandidateId, String)> = (0..500)
        .map(|i| (det_id(1, i as u64), make_python_program(i, None)))
        .collect();
    let queries: Vec<String> = (0..200)
        .map(|q| make_python_program((q * 3) % 500, Some(q + 1)))
        .collect();

    let mut index = NoveltyIndex::default();
    let t_insert = Instant::now();
    for (id, code) in &archive_codes {
        index.insert(*id, code);
    }
    let insert_500_us = t_insert.elapsed().as_secs_f64() * 1_000_000.0;

    // Warmup 5 queries.
    let mut sink = 0.0;
    for q in queries.iter().take(5) {
        let rep = index.check(q, VariationOpKind::E1Explore);
        sink += rep.max_similarity;
    }

    // 1 timed full sweep of 200 queries against the 500-program LSH index.
    let mut per_query_us = Vec::with_capacity(queries.len());
    let mut novel_count = 0usize;
    let t_batch = Instant::now();
    for q in &queries {
        let t0 = Instant::now();
        let rep = index.check(q, VariationOpKind::E1Explore);
        per_query_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        if rep.is_novel {
            novel_count += 1;
        }
        sink += rep.max_similarity;
    }
    let batch_total_us = t_batch.elapsed().as_secs_f64() * 1_000_000.0;

    summarize(BenchSummaryInput {
        name: "novelty_index_check_500",
        description: "NoveltyIndex::check (LSH, E1Explore) against 500 indexed 200-line Python programs, 200 queries",
        warmup_iters: 5,
        batch_us: &[batch_total_us],
        ops_per_batch: 200,
        per_op_us: Some(&per_query_us),
        breakdown: json!({
            "archive_size": 500,
            "program_lines": 200,
            "avg_program_bytes": archive_codes[0].1.len(),
            "insert_500_us": round2(insert_500_us),
            "novel_count": novel_count,
            "per_comparison_mean_us": round2(batch_total_us / (200.0 * 500.0)),
        }),
        checksum: sink,
    })
}

fn bench_pareto_admit_and_freq_500() -> Value {
    eprintln!("[bench] 2/8 pareto_admit_and_freq_500 ...");
    let mut rng = ChaCha8Rng::seed_from_u64(0x2026_0002);
    let bucket_keys: Vec<String> = (0..64).map(|b| format!("inst_{b:02}")).collect();
    let candidates: Vec<(CandidateId, f64, BTreeMap<String, f64>)> = (0..500)
        .map(|i| {
            let mut scores = BTreeMap::new();
            let mut sum = 0.0;
            for key in &bucket_keys {
                // Quantize into 200 levels so ties occur naturally and trigger pruning.
                let q = rng.random_range(0..=200) as f64 / 200.0;
                scores.insert(key.clone(), q);
                sum += q;
            }
            (det_id(2, i as u64), sum / 64.0, scores)
        })
        .collect();
    let empty_obj = BTreeMap::new();

    let run_once = || -> (f64, f64, f64, f64) {
        let mut arch = ParetoArchive::new(FrontierType::Instance);
        let t_total = Instant::now();
        let mut admit_us = 0.0;
        let mut freq_us = 0.0;
        let mut sink = 0.0;
        for (id, agg, inst_scores) in &candidates {
            let t0 = Instant::now();
            if arch.update_candidate(*id, *agg, inst_scores, &empty_obj, None) {
                sink += 1.0;
            }
            admit_us += t0.elapsed().as_secs_f64() * 1_000_000.0;

            let t1 = Instant::now();
            let freqs = arch.frequencies();
            sink += freqs.len() as f64 * 0.001;
            freq_us += t1.elapsed().as_secs_f64() * 1_000_000.0;
        }
        (
            t_total.elapsed().as_secs_f64() * 1_000_000.0,
            admit_us,
            freq_us,
            sink,
        )
    };

    // Warmup 1 batch.
    let _ = run_once();

    let samples = 15;
    let mut totals = Vec::with_capacity(samples);
    let mut admits = Vec::with_capacity(samples);
    let mut freqs = Vec::with_capacity(samples);
    let mut sink = 0.0;
    for _ in 0..samples {
        let (tot, a, f, s) = run_once();
        totals.push(tot);
        admits.push(a);
        freqs.push(f);
        sink += s;
    }

    summarize(BenchSummaryInput {
        name: "pareto_admit_and_freq_500",
        description: "ParetoArchive::update_candidate + frequencies after each admit, 500 candidates x 64 buckets",
        warmup_iters: 1,
        batch_us: &totals,
        ops_per_batch: 500,
        per_op_us: None,
        breakdown: json!({
            "admit_500_median_us": round2(percentile_us(&admits, 50.0)),
            "freq_500_median_us": round2(percentile_us(&freqs, 50.0)),
            "buckets": 64,
        }),
        checksum: sink,
    })
}

fn bench_map_elites_admit_rebin_5000() -> Value {
    eprintln!("[bench] 3/8 map_elites_admit_rebin_5000 ...");
    let run_id = RunId::from_slug("bench-me");
    let mut rng = ChaCha8Rng::seed_from_u64(0x2026_0003);
    let programs: Vec<Program> = (0..5000)
        .map(|i| {
            let score = rng.random_range(0.0..100.0);
            let pad_len = 80 + (i * 37) % 600;
            let code = format!(
                "def p{i}(x):\n    # {}\n    return x + {score:.3}\n",
                "a".repeat(pad_len)
            );
            make_program(&run_id, 3, i, i % 5, score, code)
        })
        .collect();

    let cfg = DatabaseConfig {
        num_islands: 5,
        population_size: 1000,
        archive_size: 100,
        feature_dimensions: vec!["complexity".to_owned(), "diversity".to_owned()],
        feature_bins: 10,
        feature_scaling: FeatureScaling::MinMax,
        ..DatabaseConfig::default()
    };

    let run_once = || -> (f64, f64, f64, f64, f64) {
        let mut arch = MapElitesArchive::from_config(&cfg);
        let t_all = Instant::now();
        let t0 = Instant::now();
        let mut sink = 0.0;
        for p in &programs {
            let out = arch.admit(p.clone()).expect("admit ok");
            if out.accepted {
                sink += 1.0;
            }
        }
        let admit_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

        let t1 = Instant::now();
        arch.rebin_all();
        let rebin_us = t1.elapsed().as_secs_f64() * 1_000_000.0;

        let t2 = Instant::now();
        for q in 0..500 {
            let scope = if q % 5 == 0 {
                IslandScope::Global
            } else {
                IslandScope::Single(IslandId::new(q % 5))
            };
            let top = arch.top_k(&scope, 10);
            sink += top.len() as f64 * 0.01;
        }
        let topk_us = t2.elapsed().as_secs_f64() * 1_000_000.0;
        (
            t_all.elapsed().as_secs_f64() * 1_000_000.0,
            admit_us,
            rebin_us,
            topk_us,
            sink,
        )
    };

    let _ = run_once();

    let samples = 5;
    let mut totals = Vec::with_capacity(samples);
    let mut admits = Vec::with_capacity(samples);
    let mut rebins = Vec::with_capacity(samples);
    let mut topks = Vec::with_capacity(samples);
    let mut sink = 0.0;
    for _ in 0..samples {
        let (tot, a, r, k, s) = run_once();
        totals.push(tot);
        admits.push(a);
        rebins.push(r);
        topks.push(k);
        sink += s;
    }

    summarize(BenchSummaryInput {
        name: "map_elites_admit_rebin_5000",
        description: "MapElitesArchive::admit (5,000 programs, pop=1000) + rebin_all + 500 top_k queries",
        warmup_iters: 1,
        batch_us: &totals,
        ops_per_batch: 5000,
        per_op_us: None,
        breakdown: json!({
            "admit_5000_median_us": round2(percentile_us(&admits, 50.0)),
            "rebin_all_median_us": round2(percentile_us(&rebins, 50.0)),
            "top_k_500_median_us": round2(percentile_us(&topks, 50.0)),
        }),
        checksum: sink,
    })
}

fn bench_tpe_ask_tell_300() -> Value {
    eprintln!("[bench] 4/8 tpe_ask_tell_300 ...");
    let raw = TpeSpace {
        params: vec![
            TpeParamSpec::Float {
                name: "f1".into(),
                low: -5.0,
                high: 5.0,
                log_scale: false,
            },
            TpeParamSpec::Float {
                name: "f2".into(),
                low: 0.0,
                high: 1.0,
                log_scale: false,
            },
            TpeParamSpec::Float {
                name: "f3".into(),
                low: -10.0,
                high: 10.0,
                log_scale: false,
            },
            TpeParamSpec::Float {
                name: "f4".into(),
                low: 0.0,
                high: 100.0,
                log_scale: false,
            },
            TpeParamSpec::Float {
                name: "lf1".into(),
                low: 1e-5,
                high: 1.0,
                log_scale: true,
            },
            TpeParamSpec::Float {
                name: "lf2".into(),
                low: 1e-4,
                high: 10.0,
                log_scale: true,
            },
            TpeParamSpec::Float {
                name: "lf3".into(),
                low: 1e-3,
                high: 1e2,
                log_scale: true,
            },
            TpeParamSpec::Int {
                name: "i1".into(),
                low: 1,
                high: 32,
                step: Some(1),
            },
            TpeParamSpec::Int {
                name: "i2".into(),
                low: 0,
                high: 100,
                step: Some(5),
            },
            TpeParamSpec::Int {
                name: "i3".into(),
                low: 2,
                high: 64,
                step: Some(2),
            },
            TpeParamSpec::Categorical {
                name: "c1".into(),
                choices: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            },
            TpeParamSpec::Categorical {
                name: "c2".into(),
                choices: vec![
                    "m0".into(),
                    "m1".into(),
                    "m2".into(),
                    "m3".into(),
                    "m4".into(),
                ],
            },
        ],
    };
    let space = SearchSpace::from_tpe_space(raw, vec![]).expect("valid space");

    let eval_obj = |params: &BTreeMap<String, Value>| -> f64 {
        let f1 = params["f1"].as_f64().unwrap_or(0.0);
        let f2 = params["f2"].as_f64().unwrap_or(0.0);
        let lf1 = params["lf1"].as_f64().unwrap_or(1e-3).ln();
        let i1 = params["i1"].as_i64().unwrap_or(1) as f64;
        let bonus = if params["c1"].as_str() == Some("c") {
            1.5
        } else {
            0.0
        } + if params["c2"].as_str() == Some("m3") {
            1.0
        } else {
            0.0
        };
        -(f1 - 1.2).powi(2)
            - (f2 - 0.7).powi(2) * 5.0
            - (lf1 + 4.0).powi(2) * 0.2
            - (i1 - 12.0).powi(2) * 0.01
            + bonus
    };

    let run_once = |capture_trials: bool| -> (f64, f64, f64, Vec<f64>, f64) {
        let mut tpe = MultivariateTpe::new(
            space.clone(),
            TpeConfig {
                n_startup_trials: 20,
                n_ei_candidates: 64,
                seed: 2026,
                ..TpeConfig::default()
            },
        );
        let mut ask_us = 0.0;
        let mut tell_us = 0.0;
        let mut trial_us = if capture_trials {
            Vec::with_capacity(300)
        } else {
            Vec::new()
        };
        let mut best = f64::NEG_INFINITY;
        let t_all = Instant::now();
        for id in 0..300u64 {
            let t0 = Instant::now();
            let params = tpe.ask().expect("ask ok");
            let a = t0.elapsed().as_secs_f64() * 1_000_000.0;
            let score = eval_obj(&params);
            if score > best {
                best = score;
            }
            let trial = TpeTrial {
                trial_id: id,
                params,
                score: Some(score),
                state: EvalStatus::Passed,
            };
            let t1 = Instant::now();
            tpe.tell(&trial);
            let tl = t1.elapsed().as_secs_f64() * 1_000_000.0;
            ask_us += a;
            tell_us += tl;
            if capture_trials && id >= 20 {
                trial_us.push(a + tl);
            }
        }
        (
            t_all.elapsed().as_secs_f64() * 1_000_000.0,
            ask_us,
            tell_us,
            trial_us,
            best,
        )
    };

    let _ = run_once(false);

    let samples = 5;
    let mut totals = Vec::with_capacity(samples);
    let mut asks = Vec::with_capacity(samples);
    let mut tells = Vec::with_capacity(samples);
    let mut all_post_warmup = Vec::with_capacity(samples * 280);
    let mut sink = 0.0;
    for _ in 0..samples {
        let (tot, a, tl, trials, best) = run_once(true);
        totals.push(tot);
        asks.push(a);
        tells.push(tl);
        all_post_warmup.extend(trials);
        sink += best;
    }

    summarize(BenchSummaryInput {
        name: "tpe_ask_tell_300",
        description: "MultivariateTpe::ask + tell, 300 trials over 12 mixed (float/log/int/cat) parameters",
        warmup_iters: 1,
        batch_us: &totals,
        ops_per_batch: 300,
        per_op_us: Some(&all_post_warmup),
        breakdown: json!({
            "ask_300_median_us": round2(percentile_us(&asks, 50.0)),
            "tell_300_median_us": round2(percentile_us(&tells, 50.0)),
            "per_op_scope": "post_startup_trials_20..300",
        }),
        checksum: sink,
    })
}

fn bench_sqlite_commit_batch_500() -> Value {
    eprintln!("[bench] 5/8 sqlite_commit_batch_500 ...");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    let run_id = RunId::from_slug("bench-sqlite");
    let cfg = EvolutionConfig::default();
    let programs: Vec<Program> = (0..500)
        .map(|i| {
            let score = ((i * 73) % 1000) as f64 / 1000.0;
            let code = format!("def cand_{i}(x):\n    return x * {score:.4} + {i}\n");
            make_program(&run_id, 5, i, i % 5, score, code)
        })
        .collect();
    let queries: Vec<CandidateQuery> = (0..500)
        .map(|i| CandidateQuery {
            island_id: if i % 2 == 0 {
                Some(IslandId::new(i % 5))
            } else {
                None
            },
            status: if i % 3 == 0 {
                Some(EvalStatus::Passed)
            } else {
                None
            },
            min_score: if i % 4 == 0 { Some(0.5) } else { None },
            variation_op: if i % 5 == 0 {
                Some(VariationOpKind::Diff)
            } else {
                None
            },
            text_contains: if i % 10 == 0 {
                Some(format!("cand_{}", i % 50))
            } else {
                None
            },
            limit: 20,
            offset: 0,
            ..Default::default()
        })
        .collect();

    let run_once = |iter_idx: usize| -> (f64, f64, f64, f64) {
        let dir: PathBuf = std::env::temp_dir().join(format!(
            "evolve-bench-sqlite-{}-{iter_idx}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir tmp sqlite");

        let res = rt.block_on(async {
            let handle = PersistenceHandle::spawn(PersistenceConfig::from_state_dir(&dir))
                .expect("spawn persistence");
            let now = Utc::now();
            let mut run_rec = RunRecord {
                id: run_id.clone(),
                name: Some("bench".to_owned()),
                preset: "hybrid".to_owned(),
                status: "running".to_owned(),
                config: cfg.clone(),
                workspace_dir: dir.display().to_string(),
                baseline_score: Some(0.1),
                best_score: Some(0.1),
                best_candidate_id: None,
                iteration: 0,
                max_iterations: 500,
                total_evaluations: 0,
                accepted_count: 0,
                rejected_count: 0,
                stagnation_steps: 0,
                total_cost_usd: 0.0,
                git_accepted_oid: None,
                created_at: now,
                updated_at: now,
            };
            handle
                .upsert_run(run_rec.clone())
                .await
                .expect("upsert run");

            let t_all = Instant::now();
            let t0 = Instant::now();
            let mut sink = 0.0;
            for (i, p) in programs.iter().enumerate() {
                run_rec.iteration = i as u64 + 1;
                run_rec.total_evaluations = i as u64 + 1;
                run_rec.updated_at = Utc::now();
                let cell = MapEliteCellRow {
                    run_id: run_id.clone(),
                    island_id: p.island_id,
                    cell_key: format!("{}-{}", i % 10, (i / 10) % 10),
                    candidate_id: p.id,
                    score: p.metrics["combined_score"],
                    features: p.features.clone(),
                    updated_at: Utc::now(),
                };
                let seq = handle
                    .commit_bundle(CandidateCommitBundle::minimal(
                        run_id.clone(),
                        p.clone(),
                        p.eval_report.clone(),
                        Some(cell),
                        Some(run_rec.clone()),
                    ))
                    .await
                    .expect("commit_bundle");
                sink += seq.0 as f64 * 0.001;
            }
            let commit_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

            let t1 = Instant::now();
            for q in &queries {
                let hits = handle
                    .search_candidates(run_id.clone(), q.clone())
                    .await
                    .expect("search_candidates");
                sink += hits.len() as f64 * 0.01;
            }
            let search_us = t1.elapsed().as_secs_f64() * 1_000_000.0;
            let total_us = t_all.elapsed().as_secs_f64() * 1_000_000.0;
            handle.shutdown().await.expect("shutdown");
            (total_us, commit_us, search_us, sink)
        });

        let _ = std::fs::remove_dir_all(&dir);
        res
    };

    let _ = run_once(0);

    let samples = 5;
    let mut totals = Vec::with_capacity(samples);
    let mut commits = Vec::with_capacity(samples);
    let mut searches = Vec::with_capacity(samples);
    let mut sink = 0.0;
    for s in 1..=samples {
        let (tot, c, q, sk) = run_once(s);
        totals.push(tot);
        commits.push(c);
        searches.push(q);
        sink += sk;
    }

    summarize(BenchSummaryInput {
        name: "sqlite_commit_batch_500",
        description: "PersistenceHandle::commit_bundle (500 bundles w/ cand+meas+cell+run) + 500 search_candidates",
        warmup_iters: 1,
        batch_us: &totals,
        ops_per_batch: 500,
        per_op_us: None,
        breakdown: json!({
            "commit_500_median_us": round2(percentile_us(&commits, 50.0)),
            "search_500_median_us": round2(percentile_us(&searches, 50.0)),
        }),
        checksum: sink,
    })
}

fn bench_code_ops_1000() -> Value {
    eprintln!("[bench] 6/8 code_ops_1000 ...");
    let orig = make_code_ops_fixture();
    let diffs = vec![
        DiffBlock {
            search: "def block_a_10(x):\n    return x * 10 + ALPHA".to_owned(),
            replace: "def block_a_10(x):\n    return x * 11 + ALPHA * 1.5".to_owned(),
        },
        DiffBlock {
            search: "def block_a_42(x):\n    return x * 42 + ALPHA".to_owned(),
            replace: "def block_a_42(x):\n    return (x + 1) * 42 + ALPHA".to_owned(),
        },
        DiffBlock {
            search: "def block_b_12(y):\n    return y + DEPTH * 12".to_owned(),
            replace: "def block_b_12(y):\n    return y + DEPTH * 12 + BEAM".to_owned(),
        },
    ];
    let param_sets: Vec<BTreeMap<String, Value>> = (0..10)
        .map(|i| {
            let mode = match i % 3 {
                0 => "fast",
                1 => "exact",
                _ => "hybrid",
            };
            BTreeMap::from([
                ("lr".to_owned(), json!(1e-4 * (i + 1) as f64)),
                ("alpha".to_owned(), json!(0.1 * (i + 1) as f64)),
                ("depth".to_owned(), json!(2 + (i % 7) * 2)),
                ("beam".to_owned(), json!(2 + (i % 10) * 2)),
                ("mode".to_owned(), json!(mode)),
                ("temp".to_owned(), json!(0.2 + 0.15 * i as f64)),
            ])
        })
        .collect();

    let run_once = |iters: usize| -> (f64, f64, f64, f64, f64) {
        let mut diff_us = 0.0;
        let mut block_us = 0.0;
        let mut param_us = 0.0;
        let mut sink = 0.0;
        let t_all = Instant::now();
        for i in 0..iters {
            let t0 = Instant::now();
            let (patched, applied) = apply_diff_blocks(&orig, &diffs);
            diff_us += t0.elapsed().as_secs_f64() * 1_000_000.0;
            sink += applied as f64;

            let t1 = Instant::now();
            let enforced = enforce_evolve_blocks(&orig, &patched).expect("enforce ok");
            block_us += t1.elapsed().as_secs_f64() * 1_000_000.0;

            let t2 = Instant::now();
            let substituted =
                substitute_evolve_params(&enforced, &param_sets[i % param_sets.len()])
                    .expect("substitute ok");
            param_us += t2.elapsed().as_secs_f64() * 1_000_000.0;
            sink += substituted.len() as f64 * 0.0001;
        }
        (
            t_all.elapsed().as_secs_f64() * 1_000_000.0,
            diff_us,
            block_us,
            param_us,
            sink,
        )
    };

    let _ = run_once(100);

    let samples = 20;
    let mut totals = Vec::with_capacity(samples);
    let mut diff_s = Vec::with_capacity(samples);
    let mut block_s = Vec::with_capacity(samples);
    let mut param_s = Vec::with_capacity(samples);
    let mut sink = 0.0;
    for _ in 0..samples {
        let (tot, d, b, p, sk) = run_once(1000);
        totals.push(tot);
        diff_s.push(d);
        block_s.push(b);
        param_s.push(p);
        sink += sk;
    }

    summarize(BenchSummaryInput {
        name: "code_ops_1000",
        description: "apply_diff_blocks + enforce_evolve_blocks + substitute_evolve_params x 1,000 on 300-line file",
        warmup_iters: 100,
        batch_us: &totals,
        ops_per_batch: 1000,
        per_op_us: None,
        breakdown: json!({
            "source_lines": orig.lines().count(),
            "source_bytes": orig.len(),
            "apply_diff_1000_median_us": round2(percentile_us(&diff_s, 50.0)),
            "enforce_blocks_1000_median_us": round2(percentile_us(&block_s, 50.0)),
            "substitute_params_1000_median_us": round2(percentile_us(&param_s, 50.0)),
        }),
        checksum: sink,
    })
}

fn bench_parent_select_1000() -> Value {
    eprintln!("[bench] 7/8 parent_select_1000 ...");
    let run_id = RunId::from_slug("bench-select");
    let cfg = DatabaseConfig {
        num_islands: 5,
        population_size: 1000,
        archive_size: 200,
        feature_dimensions: vec!["complexity".to_owned(), "diversity".to_owned()],
        feature_bins: 10,
        feature_scaling: FeatureScaling::MinMax,
        ..DatabaseConfig::default()
    };
    let mut arch = MapElitesArchive::from_config(&cfg);
    let mut freqs = BTreeMap::new();
    let mut rng = ChaCha8Rng::seed_from_u64(0x2026_0007);
    for i in 0..500 {
        let score = rng.random_range(0.0..100.0);
        let code = format!("def s{i}(x):\n    return x + {}\n", i % 53);
        let p = make_program(&run_id, 7, i, i % 5, score, code);
        freqs.insert(p.id, (i % 8) + 1);
        let _ = arch.admit(p).expect("admit ok");
    }

    let dims = cfg.feature_dimensions.clone();
    let mut sel_sig = UnifiedParentSelector::new(
        ParentStrategyKind::SigmoidMadWeighted { lambda: 1.0 },
        dims.clone(),
        VariationOpKind::Diff,
        3,
        101,
    );
    let mut sel_par = UnifiedParentSelector::new(
        ParentStrategyKind::ParetoFrequency,
        dims.clone(),
        VariationOpKind::Crossover,
        3,
        102,
    );
    sel_par.set_pareto_frequencies(freqs);
    let mut sel_ada = UnifiedParentSelector::new(
        ParentStrategyKind::AdaLocal,
        dims,
        VariationOpKind::E1Explore,
        3,
        103,
    );
    let signal = AdaptiveSignal {
        exploration_temperature: 0.35,
        ..AdaptiveSignal::default()
    };

    let run_once = |iters: usize,
                    sel_sig: &mut UnifiedParentSelector,
                    sel_par: &mut UnifiedParentSelector,
                    sel_ada: &mut UnifiedParentSelector|
     -> (f64, f64, f64, f64, f64) {
        let mut sink = 0.0;
        let t_all = Instant::now();

        let t0 = Instant::now();
        for i in 0..iters {
            let plan = sel_sig
                .select(&arch, IslandId::new(i % 5), &signal)
                .expect("sig");
            sink += plan.inspirations.len() as f64;
        }
        let sig_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

        let t1 = Instant::now();
        for i in 0..iters {
            let plan = sel_par
                .select(&arch, IslandId::new(i % 5), &signal)
                .expect("par");
            sink += plan.inspirations.len() as f64;
        }
        let par_us = t1.elapsed().as_secs_f64() * 1_000_000.0;

        let t2 = Instant::now();
        for i in 0..iters {
            let plan = sel_ada
                .select(&arch, IslandId::new(i % 5), &signal)
                .expect("ada");
            sink += plan.inspirations.len() as f64;
        }
        let ada_us = t2.elapsed().as_secs_f64() * 1_000_000.0;

        (
            t_all.elapsed().as_secs_f64() * 1_000_000.0,
            sig_us,
            par_us,
            ada_us,
            sink,
        )
    };

    let _ = run_once(50, &mut sel_sig, &mut sel_par, &mut sel_ada);

    let samples = 15;
    let mut totals = Vec::with_capacity(samples);
    let mut sigs = Vec::with_capacity(samples);
    let mut pars = Vec::with_capacity(samples);
    let mut adas = Vec::with_capacity(samples);
    let mut sink = 0.0;
    for _ in 0..samples {
        let (tot, s1, s2, s3, sk) = run_once(1000, &mut sel_sig, &mut sel_par, &mut sel_ada);
        totals.push(tot);
        sigs.push(s1);
        pars.push(s2);
        adas.push(s3);
        sink += sk;
    }

    summarize(BenchSummaryInput {
        name: "parent_select_1000",
        description: "UnifiedParentSelector::select (SigmoidMadWeighted + ParetoFrequency + AdaLocal) x 1,000 each over 500 programs",
        warmup_iters: 50,
        batch_us: &totals,
        ops_per_batch: 3000,
        per_op_us: None,
        breakdown: json!({
            "sigmoid_mad_1000_median_us": round2(percentile_us(&sigs, 50.0)),
            "pareto_freq_1000_median_us": round2(percentile_us(&pars, 50.0)),
            "ada_local_1000_median_us": round2(percentile_us(&adas, 50.0)),
        }),
        checksum: sink,
    })
}

fn bench_bandit_and_mcts_10000() -> Value {
    eprintln!("[bench] 8/8 bandit_and_mcts_10000 ...");
    let arms: Vec<String> = (0..8).map(|i| format!("arm-{i}")).collect();
    let signal = AdaptiveSignal::default();

    let run_once = |steps: usize| -> (f64, f64, f64, f64) {
        let mut bandit = AsymmetricUcb::new(arms.clone(), arms.clone(), 0x2026_0008);
        let mut tree = MctsTree::new(0.5, 1.0, 8);
        for k in 0..4 {
            let cid = det_id(8, k as u64);
            let nid = tree.add_child(0, cid, "seed", 0.1 * (k + 1) as f64);
            tree.backpropagate(nid);
        }
        let mut rng = ChaCha8Rng::seed_from_u64(0x9999_0008);
        let mut sink = 0.0;
        let t_all = Instant::now();

        let t0 = Instant::now();
        for s in 0..steps {
            let chosen = bandit.select_arm(&arms, &signal).expect("select_arm");
            let reward = rng.random_range(0.0..2.0);
            let outcome = ArmOutcome {
                reward,
                success: s % 17 != 0,
                parent_baseline: None,
                cost: 0.01 * (1 + s % 5) as f64,
                latency_ms: 50,
                iteration: s as u64,
                metadata: BTreeMap::new(),
            };
            bandit.update(&chosen, &outcome);
            sink += reward * 0.001;
        }
        let bandit_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

        let t1 = Instant::now();
        for s in 0..steps {
            let remain = 1.0 - (s as f64 / steps.max(1) as f64);
            let nid = tree.select_node(remain);
            let q = rng.random_range(0.0..10.0);
            let cid = det_id(80, s as u64);
            let child = tree.add_child(nid, cid, "step", q);
            tree.backpropagate(child);
            sink += tree.nodes()[nid].q * 0.0001;
        }
        let mcts_us = t1.elapsed().as_secs_f64() * 1_000_000.0;

        (
            t_all.elapsed().as_secs_f64() * 1_000_000.0,
            bandit_us,
            mcts_us,
            sink,
        )
    };

    // Warmup with 200 steps.
    let _ = run_once(200);

    let samples = 3;
    let mut totals = Vec::with_capacity(samples);
    let mut bandits = Vec::with_capacity(samples);
    let mut mcts_s = Vec::with_capacity(samples);
    let mut sink = 0.0;
    for _ in 0..samples {
        let (tot, b, m, sk) = run_once(10_000);
        totals.push(tot);
        bandits.push(b);
        mcts_s.push(m);
        sink += sk;
    }

    summarize(BenchSummaryInput {
        name: "bandit_and_mcts_10000",
        description: "AsymmetricUcb (select_arm+update) + MctsTree (select_node+add_child+backpropagate) x 10,000 steps",
        warmup_iters: 200,
        batch_us: &totals,
        ops_per_batch: 10_000,
        per_op_us: None,
        breakdown: json!({
            "bandit_10000_median_us": round2(percentile_us(&bandits, 50.0)),
            "mcts_10000_median_us": round2(percentile_us(&mcts_s, 50.0)),
        }),
        checksum: sink,
    })
}

fn main() {
    let t_start = Instant::now();
    let mut results = vec![
        bench_novelty_check_500(),
        bench_pareto_admit_and_freq_500(),
        bench_map_elites_admit_rebin_5000(),
        bench_tpe_ask_tell_300(),
        bench_sqlite_commit_batch_500(),
        bench_code_ops_1000(),
        bench_parent_select_1000(),
        bench_bandit_and_mcts_10000(),
    ];
    let core_8_wall_ms = round2(t_start.elapsed().as_secs_f64() * 1000.0);
    results.push(bench_novelty_index_check_500());
    let payload = json!({
        "commit": "9bcb821",
        "profile": "release",
        "core_8_wall_ms": core_8_wall_ms,
        "total_bench_wall_ms": round2(t_start.elapsed().as_secs_f64() * 1000.0),
        "benchmarks": results,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&payload).expect("json serialize")
    );
}
