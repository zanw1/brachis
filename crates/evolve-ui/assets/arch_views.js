(() => {
  "use strict";

  const charts = window.EvolveUiCharts;
  const {
    el, svgEl, fmtNum, fmtPct, shortId, cssVar,
    metaCell, meterRow, renderEmptyState,
  } = charts;

  const ROLE_STYLE = {
    champion_refinement: { cls: "ok", varName: "--accent", shortKey: "role_short_champion" },
    orthogonal_exploration: { cls: "info", varName: "--sky", shortKey: "role_short_explore" },
    synergistic_fusion: { cls: "warn", varName: "--amber", shortKey: "role_short_fusion" },
  };

  function roleMeta(role) {
    const key = String(role || "champion_refinement").toLowerCase();
    return ROLE_STYLE[key] || ROLE_STYLE.champion_refinement;
  }

  function regimeLabel(t, raw) {
    const norm = String(raw || "combinatorial_search").toLowerCase();
    const key = "regime_" + norm;
    const translated = t(key);
    return translated === key ? norm : translated;
  }

  function roleLabel(t, raw) {
    const norm = String(raw || "champion_refinement").toLowerCase();
    const key = "role_" + norm;
    const translated = t(key);
    return translated === key ? norm : translated;
  }

  function adviceBadgeInfo(t, raw) {
    const norm = String(raw || "continue").toLowerCase();
    const key = "sat_advice_" + norm;
    const label = t(key) === key ? norm : t(key);
    const cls = norm === "stop_saturated" ? "err"
      : norm === "switch_regime" || norm === "pivot_paradigm" ? "warn"
      : "ok";
    return { label, cls };
  }

  function dirStatusCls(raw) {
    const s = String(raw || "").toLowerCase();
    if (s === "promoted" || s === "promising" || s === "active") return "ok";
    if (s === "saturated" || s === "repair_queued" || s === "incubating") return "warn";
    if (s === "refuted" || s === "abandoned" || s === "exhausted") return "err";
    return "info";
  }

  function supernetTierInfo(t, raw) {
    const norm = String(raw || "").toLowerCase();
    if (!norm) return null;
    const key = "tier_" + norm;
    const label = t(key) === key ? norm : t(key);
    const cls = norm === "concept_discovery" ? "warn"
      : norm === "lock_defense" ? "ok"
      : "info";
    return { norm, label, cls };
  }

  function attributionInfo(t, attr) {
    if (!attr || !attr.outcome) return null;
    const norm = String(attr.outcome).toLowerCase();
    const key = "attr_" + norm;
    const label = t(key) === key ? norm : t(key);
    const cls = norm === "confirmed_win" ? "ok"
      : norm === "accidental_noise_win" || norm === "refuted_hypothesis" ? "err"
      : norm === "tradeoff_regression" ? "warn"
      : "info";
    return { norm, label, cls };
  }

  function fmtEta(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    return Number(v).toFixed(2) + "x";
  }

  function fmtRoi(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    const n = Number(v);
    const sign = n > 0 ? "+" : "";
    if (Math.abs(n) >= 1000) return sign + Math.round(n).toLocaleString() + " ms/$";
    return sign + n.toFixed(1) + " ms/$";
  }

  function fmtAlpha(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    const n = Number(v);
    if (n === 0) return "0";
    if (n < 0.001) return n.toExponential(1);
    return n.toFixed(3);
  }

  function hasEvolveNextTelemetry(src) {
    if (!src) return false;
    return Boolean(
      src.supernet_tier
      || (src.gap_ratio_eta !== null && src.gap_ratio_eta !== undefined)
      || (src.final_win_prob !== null && src.final_win_prob !== undefined)
      || (src.roi_ms_per_usd !== null && src.roi_ms_per_usd !== undefined)
      || src.attribution
      || src.task_profile
      || src.saturation_status
      || src.supernet_summary
      || (src.online_fdr_discoveries !== null && src.online_fdr_discoveries !== undefined)
      || (src.online_fdr_tests_run !== null && src.online_fdr_tests_run !== undefined)
      || (src.drift_triggers !== null && src.drift_triggers !== undefined)
      || (src.anchor_ref_ms !== null && src.anchor_ref_ms !== undefined)
    );
  }

  function renderEvolveNextCard(src, ctx) {
    if (!hasEvolveNextTelemetry(src)) return null;
    const { t } = ctx;
    const tp = src.task_profile || null;
    const tierInfo = supernetTierInfo(t, src.supernet_tier || (tp && tp.supernet_tier));
    const eta = (src.gap_ratio_eta !== null && src.gap_ratio_eta !== undefined)
      ? src.gap_ratio_eta
      : (tp ? tp.gap_ratio_eta : null);
    const winProb = (src.final_win_prob !== null && src.final_win_prob !== undefined && Number.isFinite(Number(src.final_win_prob)))
      ? Number(src.final_win_prob)
      : null;
    const roi = (src.roi_ms_per_usd !== null && src.roi_ms_per_usd !== undefined && Number.isFinite(Number(src.roi_ms_per_usd)))
      ? Number(src.roi_ms_per_usd)
      : null;
    const attr = src.attribution || null;
    const attrInfo = attributionInfo(t, attr);
    const sat = src.saturation_status || src.saturation || null;
    const satInfo = sat ? adviceBadgeInfo(t, sat.advice) : null;

    const cards = [];
    if (tierInfo || (eta !== null && eta !== undefined)) {
      const steadySub = (tp && tp.incumbent_steady_ms && tp.target_steady_ms)
        ? t("enext_steady_gap", { inc: fmtNum(tp.incumbent_steady_ms, 1) + "ms", tgt: fmtNum(tp.target_steady_ms, 1) + "ms" })
        : (tp && tp.recommended_mode ? t("enext_rec_mode", { mode: tp.recommended_mode }) : "");
      cards.push(el("div", { class: "enext-card" },
        el("div", { class: "kpi-label" }, t("enext_supernet")),
        el("div", { class: "enext-val-row" },
          tierInfo ? el("span", { class: "tag " + tierInfo.cls }, tierInfo.label) : null,
          (eta !== null && eta !== undefined) ? el("span", { class: "mono enext-num" }, "η " + fmtEta(eta)) : null
        ),
        steadySub ? el("div", { class: "kpi-sub" }, steadySub) : null
      ));
    }

    if (winProb !== null) {
      const wpCls = winProb >= 0.96 ? "ok" : winProb >= 0.75 ? "info" : "warn";
      cards.push(el("div", { class: "enext-card" },
        el("div", { class: "kpi-label" }, t("enext_win_prob")),
        el("div", { class: "enext-val-row" },
          el("span", { class: "mono enext-num" }, fmtPct(winProb)),
          el("span", { class: "tag " + wpCls }, winProb >= 0.96 ? t("enext_gate_pass") : t("enext_gate_watch"))
        )
      ));
    }

    if (attr && attrInfo) {
      const deltaTxt = (attr.observed_delta_pct !== null && attr.observed_delta_pct !== undefined && Number.isFinite(Number(attr.observed_delta_pct)))
        ? ((Number(attr.observed_delta_pct) >= 0 ? "+" : "") + Number(attr.observed_delta_pct).toFixed(1) + "%")
        : "";
      cards.push(el("div", { class: "enext-card", title: attr.reason || "" },
        el("div", { class: "kpi-label" }, t("enext_attribution")),
        el("div", { class: "enext-val-row" },
          el("span", { class: "tag " + attrInfo.cls }, attrInfo.label),
          deltaTxt ? el("span", { class: "mono" }, deltaTxt) : null
        ),
        el("div", { class: "kpi-sub" }, attr.observed_metric || "—")
      ));
    }

    if (roi !== null) {
      cards.push(el("div", { class: "enext-card" },
        el("div", { class: "kpi-label" }, t("enext_roi")),
        el("div", { class: "enext-val-row" },
          el("span", { class: "mono enext-num" }, fmtRoi(roi)),
          el("span", { class: "tag " + (roi > 0 ? "ok" : "warn") }, roi > 0 ? "+" : "≤0")
        )
      ));
    }

    if (sat && satInfo) {
      cards.push(el("div", { class: "enext-card", title: sat.reason || "" },
        el("div", { class: "kpi-label" }, t("enext_saturation")),
        el("div", { class: "enext-val-row" },
          el("span", { class: "tag " + satInfo.cls }, satInfo.label)
        ),
        el("div", { class: "kpi-sub" }, t("enext_stale_eff", {
          stale: sat.valid_evals_since_champion ?? 0,
          eff: fmtPct(sat.effective_eval_ratio ?? 0),
        }))
      ));
    }

    if (tp) {
      const flags = [];
      if (tp.is_grid_or_gf2) flags.push("GF(2)/Grid");
      if (tp.is_sparse_graph) flags.push("SparseGraph");
      if (tp.max_integer_bits >= 48) flags.push(tp.max_integer_bits + "-bit");
      if (tp.instance_count > 0) flags.push(tp.instance_count + " inst");
      if (tp.compile_tax_pct > 0) flags.push("tax " + tp.compile_tax_pct.toFixed(1) + "%");
      if (flags.length > 0 || (tp.problem_keywords && tp.problem_keywords.length > 0)) {
        const kw = flags.concat((tp.problem_keywords || []).slice(0, 3)).join(" · ");
        cards.push(el("div", { class: "enext-card", title: (tp.notes || []).join("\n") },
          el("div", { class: "kpi-label" }, t("enext_task_profile")),
          el("div", { class: "kpi-sub", style: "margin-top:4px;color:var(--text);" }, kw || "—")
        ));
      }
    }

    const sn = src.supernet_summary || null;
    if (sn) {
      const opText = sn.last_active_operator
        ? String(sn.last_active_operator).replace(/_/g, " ")
        : t("enext_op_idle");
      const asgTxt = sn.asg_last_state
        ? sn.asg_state_count + " (" + sn.asg_last_state + ")"
        : String(sn.asg_state_count ?? 0);
      cards.push(el("div", {
        class: "enext-card",
        title: t("enext_supernet_tip", {
          ebr: sn.ebr_updates ?? 0,
          conv: fmtNum(sn.ebr_delta_conv, 3),
          sxm: sn.sxm_assigned_count ?? 0,
          asg: asgTxt,
          dag: sn.dag_policy_updates ?? 0,
          strat: sn.strategy_candidate_count ?? 0,
        }),
      },
        el("div", { class: "kpi-label" }, t("enext_true_supernet")),
        el("div", { class: "enext-val-row" },
          el("span", { class: "tag info" }, "MaAS: " + opText),
          sn.sxm_assigned_count > 0
            ? el("span", { class: "tag ok" }, "SXM " + sn.sxm_assigned_count)
            : null
        ),
        el("div", { class: "kpi-sub mono" },
          "EBR " + (sn.ebr_updates ?? 0) + " (δ " + fmtNum(sn.ebr_delta_conv, 3) + ")"
          + " · ASG " + asgTxt
          + " · DAG " + (sn.dag_policy_updates ?? 0)
          + " · Strat " + (sn.strategy_candidate_count ?? 0)
        )
      ));
    }

    const hasFdr = (src.online_fdr_discoveries !== null && src.online_fdr_discoveries !== undefined)
      || (src.online_fdr_tests_run !== null && src.online_fdr_tests_run !== undefined)
      || (src.online_fdr_alpha_t !== null && src.online_fdr_alpha_t !== undefined);
    const hasDrift = (src.drift_triggers !== null && src.drift_triggers !== undefined)
      || (src.anchor_ref_ms !== null && src.anchor_ref_ms !== undefined);
    if (hasFdr || hasDrift) {
      const disc = src.online_fdr_discoveries ?? 0;
      const tests = src.online_fdr_tests_run ?? 0;
      const trig = src.drift_triggers ?? 0;
      const trigCls = trig > 0 ? "warn" : "ok";
      const subParts = [];
      if (src.online_fdr_alpha_t !== null && src.online_fdr_alpha_t !== undefined) {
        subParts.push("αₜ " + fmtAlpha(src.online_fdr_alpha_t));
      }
      if (src.anchor_ref_ms !== null && src.anchor_ref_ms !== undefined && Number.isFinite(Number(src.anchor_ref_ms))) {
        subParts.push(t("enext_anchor_ms", { ms: fmtNum(src.anchor_ref_ms, 2) }));
      }
      cards.push(el("div", { class: "enext-card" },
        el("div", { class: "kpi-label" }, t("enext_anytime_stats")),
        el("div", { class: "enext-val-row enext-badges" },
          hasFdr ? el("span", { class: "tag info" }, t("enext_fdr_badge", { disc, tests })) : null,
          hasDrift ? el("span", { class: "tag " + trigCls }, t("enext_drift_badge", { n: trig })) : null
        ),
        subParts.length > 0 ? el("div", { class: "kpi-sub mono" }, subParts.join(" · ")) : null
      ));
    }

    if (cards.length === 0) return null;
    return el("div", { class: "panel", id: "evolveNextPanel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("enext_title")),
        tp && tp.recommended_mode
          ? el("span", { class: "tag info" }, t("enext_rec_mode", { mode: tp.recommended_mode }))
          : null
      ),
      el("div", { class: "panel-body" },
        el("div", { class: "enext-grid" }, cards)
      )
    );
  }

  // ---------- View: SVG Role-Differentiated Island Topology & Migration Ring ----------
  function buildIslandTopologySvg(islands, roles, migrations, ctx) {
    const { t, bindTip } = ctx;
    const roleById = new Map();
    for (const r of roles || []) roleById.set(r.island_id, r);

    const nodes = (islands && islands.length > 0)
      ? islands.map((isl) => {
          const r = roleById.get(isl.island_id) || {};
          return {
            island_id: isl.island_id,
            role: r.role || "champion_refinement",
            size: isl.size ?? r.size ?? 0,
            generation: isl.generation ?? r.generation ?? 0,
            best_score: isl.best_score !== undefined ? isl.best_score : r.best_score,
            diversity: isl.diversity ?? r.diversity ?? 0,
            stagnation_steps: isl.stagnation_steps ?? r.stagnation_steps ?? 0,
            inbound: r.inbound_migrations || 0,
            outbound: r.outbound_migrations || 0,
          };
        })
      : (roles || []).map((r) => ({
          island_id: r.island_id,
          role: r.role || "champion_refinement",
          size: r.size || 0,
          generation: r.generation || 0,
          best_score: r.best_score,
          diversity: r.diversity || 0,
          stagnation_steps: r.stagnation_steps || 0,
          inbound: r.inbound_migrations || 0,
          outbound: r.outbound_migrations || 0,
        }));

    if (nodes.length === 0) return null;

    const W = 760, H = 376;
    const cx = W / 2, cy = 184;
    const radius = nodes.length === 1 ? 0 : nodes.length === 2 ? 175 : 114;
    const nodeR = nodes.length <= 4 ? 40 : 34;

    const pos = new Map();
    nodes.forEach((n, idx) => {
      if (nodes.length === 1) {
        pos.set(n.island_id, { x: cx, y: cy });
      } else if (nodes.length === 2) {
        pos.set(n.island_id, { x: cx + (idx === 0 ? -radius : radius), y: cy });
      } else {
        const angle = -Math.PI / 2 + (idx * 2 * Math.PI) / nodes.length;
        pos.set(n.island_id, {
          x: cx + Math.cos(angle) * radius * 1.45,
          y: cy + Math.sin(angle) * radius,
        });
      }
    });

    // Aggregate directed migration counts by (from -> to)
    const edgeCounts = new Map();
    for (const m of migrations || []) {
      if (m.from_island === null || m.from_island === undefined) continue;
      if (m.to_island === null || m.to_island === undefined) continue;
      if (m.from_island === m.to_island) continue;
      if (!pos.has(m.from_island) || !pos.has(m.to_island)) continue;
      const key = m.from_island + "->" + m.to_island;
      const entry = edgeCounts.get(key) || { from: m.from_island, to: m.to_island, count: 0, reasons: [] };
      entry.count += 1;
      if (m.reason && entry.reasons.length < 3) entry.reasons.push(m.reason);
      edgeCounts.set(key, entry);
    }

    const svg = svgEl("svg", {
      class: "chart-svg topo-svg",
      viewBox: "0 0 " + W + " " + H,
      role: "img",
      "aria-label": t("isl_topo_aria"),
    });

    const accent = cssVar("--accent");
    const sky = cssVar("--sky");
    const amber = cssVar("--amber");
    const border = cssVar("--border");
    const borderStrong = cssVar("--border-strong");
    const surface = cssVar("--surface");
    const surface2 = cssVar("--surface-2");
    const text = cssVar("--text");
    const muted = cssVar("--text-muted");

    const defs = svgEl("defs");
    const marker = svgEl("marker", {
      id: "mig-arrow",
      viewBox: "0 0 10 10",
      refX: 8,
      refY: 5,
      markerWidth: 7,
      markerHeight: 7,
      orient: "auto-start-reverse",
    });
    marker.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: amber }));
    defs.appendChild(marker);
    svg.appendChild(defs);

    // Subtle orbital ring guide for >= 3 islands
    if (nodes.length >= 3) {
      svg.appendChild(svgEl("ellipse", {
        cx,
        cy,
        rx: (radius * 1.45).toFixed(1),
        ry: radius.toFixed(1),
        fill: "none",
        stroke: border,
        "stroke-dasharray": "4 5",
        "stroke-width": 1.2,
      }));
    } else if (nodes.length === 2) {
      const a = pos.get(nodes[0].island_id);
      const b = pos.get(nodes[1].island_id);
      svg.appendChild(svgEl("line", {
        x1: a.x, y1: a.y, x2: b.x, y2: b.y,
        stroke: border, "stroke-dasharray": "4 5", "stroke-width": 1.2,
      }));
    }

    // Center hub telemetry pill
    const totalMigs = (migrations || []).length;
    svg.appendChild(svgEl("text", {
      x: cx,
      y: nodes.length === 1 ? 30 : cy - 4,
      "text-anchor": "middle",
      fill: muted,
      "font-size": 10,
      "font-weight": 700,
    }, t("isl_topo_center_title")));
    svg.appendChild(svgEl("text", {
      x: cx,
      y: nodes.length === 1 ? 45 : cy + 12,
      "text-anchor": "middle",
      fill: totalMigs > 0 ? amber : muted,
      "font-size": 11,
      "font-weight": 700,
    }, t("isl_topo_center_migs", { n: totalMigs })));

    // Directed quadratic Bezier migration arcs
    for (const edge of edgeCounts.values()) {
      const p1 = pos.get(edge.from);
      const p2 = pos.get(edge.to);
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const dist = Math.hypot(dx, dy) || 1;
      const ux = dx / dist;
      const uy = dy / dist;
      const startX = p1.x + ux * (nodeR + 6);
      const startY = p1.y + uy * (nodeR + 6);
      const endX = p2.x - ux * (nodeR + 10);
      const endY = p2.y - uy * (nodeR + 10);
      // Curve perpendicular to chord so bidirectional arcs separate cleanly
      const nx = -uy;
      const ny = ux;
      const bend = Math.min(44, dist * 0.22);
      const ctrlX = (startX + endX) / 2 + nx * bend;
      const ctrlY = (startY + endY) / 2 + ny * bend;

      const d = "M " + startX.toFixed(1) + " " + startY.toFixed(1)
        + " Q " + ctrlX.toFixed(1) + " " + ctrlY.toFixed(1)
        + " " + endX.toFixed(1) + " " + endY.toFixed(1);
      const sw = Math.min(4.2, 1.6 + edge.count * 0.65);
      const arc = svgEl("path", {
        d,
        fill: "none",
        stroke: amber,
        "stroke-width": sw.toFixed(1),
        "stroke-opacity": "0.88",
        "marker-end": "url(#mig-arrow)",
      });
      const tipText = "I" + edge.from + " → I" + edge.to + " (" + edge.count + ")"
        + (edge.reasons.length ? "\n" + edge.reasons.join("\n") : "");
      bindTip(arc, tipText);
      svg.appendChild(arc);

      const lx = 0.25 * startX + 0.5 * ctrlX + 0.25 * endX;
      const ly = 0.25 * startY + 0.5 * ctrlY + 0.25 * endY;
      svg.appendChild(svgEl("rect", {
        x: (lx - 13).toFixed(1),
        y: (ly - 9).toFixed(1),
        width: 26,
        height: 16,
        rx: 4,
        fill: surface,
        stroke: amber,
        "stroke-width": 1,
      }));
      svg.appendChild(svgEl("text", {
        x: lx.toFixed(1),
        y: (ly + 3).toFixed(1),
        "text-anchor": "middle",
        fill: amber,
        "font-size": 10,
        "font-weight": 700,
      }, String(edge.count)));
    }

    // Island nodes with role-colored halos
    for (const n of nodes) {
      const p = pos.get(n.island_id);
      const rm = roleMeta(n.role);
      const strokeCol = rm.varName === "--accent" ? accent : rm.varName === "--sky" ? sky : amber;
      const g = svgEl("g", { class: "topo-node" });

      g.appendChild(svgEl("circle", {
        cx: p.x.toFixed(1),
        cy: p.y.toFixed(1),
        r: nodeR + 5,
        fill: "none",
        stroke: strokeCol,
        "stroke-opacity": "0.35",
        "stroke-width": 2,
      }));
      g.appendChild(svgEl("circle", {
        cx: p.x.toFixed(1),
        cy: p.y.toFixed(1),
        r: nodeR,
        fill: surface2,
        stroke: strokeCol,
        "stroke-width": 2.2,
      }));
      g.appendChild(svgEl("text", {
        x: p.x.toFixed(1),
        y: (p.y - 11).toFixed(1),
        "text-anchor": "middle",
        fill: text,
        "font-size": 12,
        "font-weight": 700,
      }, "I" + n.island_id));
      g.appendChild(svgEl("text", {
        x: p.x.toFixed(1),
        y: (p.y + 4).toFixed(1),
        "text-anchor": "middle",
        fill: strokeCol,
        "font-size": 9.5,
        "font-weight": 700,
      }, t(rm.shortKey)));
      g.appendChild(svgEl("text", {
        x: p.x.toFixed(1),
        y: (p.y + 18).toFixed(1),
        "text-anchor": "middle",
        fill: muted,
        "font-size": 9.5,
      }, fmtNum(n.best_score, 3)));

      // Place footer caption outside the orbital ring along the outward radial direction
      const rxOff = p.x - cx;
      const ryOff = p.y - cy;
      const rDist = Math.hypot(rxOff, ryOff);
      let capX = p.x;
      let capY = p.y + nodeR + 18;
      let capAnchor = "middle";
      if (nodes.length >= 3 && rDist > 1) {
        if (Math.abs(ryOff) > Math.abs(rxOff)) {
          capY = ryOff < 0 ? p.y - nodeR - 12 : p.y + nodeR + 19;
        } else {
          capX = rxOff < 0 ? p.x - nodeR - 12 : p.x + nodeR + 12;
          capY = p.y + 4;
          capAnchor = rxOff < 0 ? "end" : "start";
        }
      }
      g.appendChild(svgEl("text", {
        x: capX.toFixed(1),
        y: capY.toFixed(1),
        "text-anchor": capAnchor,
        fill: muted,
        "font-size": 10,
        "font-weight": 600,
      }, "n=" + n.size + " · g" + n.generation + " · ⇄" + (n.inbound + n.outbound)));

      bindTip(
        g,
        t("isl_title", { n: n.island_id }) + " (" + roleLabel(t, n.role) + ")"
          + "\n" + t("isl_best_mean") + ": " + fmtNum(n.best_score, 4)
          + "\n" + t("isl_div_stag") + ": " + fmtNum(n.diversity, 3) + " / " + n.stagnation_steps
          + "\n" + t("isl_topo_io", { inN: n.inbound, outN: n.outbound })
      );
      svg.appendChild(g);
    }

    return svg;
  }

  // ---------- View: Architecture & Synthesis Tab ----------
  function renderArchitectureTab(arch, snap, ctx) {
    const { t } = ctx;
    if (!arch) {
      return renderEmptyState(t("arch_loading_title"), t("arch_loading_sub"));
    }

    const sat = arch.saturation || {};
    const adv = adviceBadgeInfo(t, sat.advice);
    const effRatio = Number.isFinite(sat.effective_eval_ratio) ? Math.max(0, Math.min(1, sat.effective_eval_ratio)) : 0;

    // 1. Adaptive Problem-Regime Router & Saturation Hero Panel
    const regimeBanner = el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("arch_router_title")),
        el("div", { class: "panel-controls" },
          el("span", { class: "tag " + (arch.adaptive_enabled ? "ok" : "warn") },
            arch.adaptive_enabled ? t("arch_adaptive_on") : t("arch_adaptive_off")),
          el("span", { class: "tag " + adv.cls }, t("arch_sat_prefix") + ": " + adv.label)
        )
      ),
      el("div", { class: "panel-body" },
        el("div", { class: "arch-hero-grid" },
          el("div", { class: "arch-regime-card" },
            el("div", { class: "kpi-label" }, t("arch_active_regime")),
            el("div", { class: "arch-regime-name" }, regimeLabel(t, arch.active_regime)),
            el("div", { class: "arch-regime-sub mono" },
              t("arch_strategy_label") + ": " + (arch.recommended_strategy || "—")
            )
          ),
          el("div", { class: "arch-sat-card" },
            el("div", { class: "meta-grid", style: "margin-bottom:8px;" },
              metaCell(t("arch_valid_since_champ"), String(sat.valid_evals_since_champion ?? 0)),
              metaCell(t("arch_pregate_streak"), String(sat.pregate_rejected_streak ?? 0)),
              metaCell(t("arch_recent_gain"), fmtPct(sat.recent_best_rel_gain || 0)),
              metaCell(t("arch_transitions_count"), String((arch.regime_transitions || []).length))
            ),
            meterRow(t("arch_effective_ratio"), effRatio, fmtPct(effRatio), effRatio < 0.45 ? "amber" : ""),
            sat.reason ? el("div", { class: "arch-note mono" }, sat.reason) : null
          )
        )
      )
    );

    // 2. PES Cognitive Loop Card + Regime Transitions Timeline
    const pes = arch.last_pes_summary;
    const pesCard = el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("arch_pes_title")),
        pes ? el("span", { class: "tag info" }, t("in_iter", { n: pes.iteration })) : null
      ),
      pes
        ? el("div", { class: "panel-body stack" },
            el("div", { class: "pes-ribbon" },
              el("span", { class: "pes-step" }, "1. Plan"),
              el("span", { class: "pes-arrow" }, "→"),
              el("span", { class: "pes-step" }, "2. Execute"),
              el("span", { class: "pes-arrow" }, "→"),
              el("span", { class: "pes-step" }, "3. Evaluate"),
              el("span", { class: "pes-arrow" }, "→"),
              el("span", { class: "pes-step active" }, "4. Summarize")
            ),
            el("div", { class: "meta-grid" },
              metaCell(t("arch_pes_outcome"), pes.outcome_nature || "—"),
              metaCell(t("arch_pes_weight"), fmtNum(pes.lineage_weight, 3) + (pes.sibling_rank !== null && pes.sibling_rank !== undefined ? (" · #" + pes.sibling_rank) : ""))
            ),
            el("div", { class: "meta-item" },
              el("div", { class: "k" }, t("arch_pes_causal")),
              el("div", { class: "arch-wrap-val" }, pes.causal_factor || "—")
            ),
            el("div", { class: "meta-item" },
              el("div", { class: "k" }, t("arch_pes_next")),
              el("div", { class: "arch-wrap-val" }, pes.recommended_next_action || "—")
            )
          )
        : el("div", { class: "panel-body empty-state" }, el("p", null, t("arch_pes_empty")))
    );

    const transRows = (arch.regime_transitions || []).slice().reverse().map((tr) =>
      el("tr", null,
        el("td", { class: "mono" }, "it " + tr.iteration),
        el("td", { class: "mono" }, regimeLabel(t, tr.from_regime) + " → " + regimeLabel(t, tr.to_regime)),
        el("td", { class: "wrap-cell" }, tr.reason || "—")
      )
    );
    const transCard = el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("arch_trans_title")),
        el("span", { class: "tag" }, String(transRows.length))
      ),
      transRows.length > 0
        ? el("div", { class: "table-wrap" },
            el("table", null,
              el("thead", null, el("tr", null,
                el("th", null, t("col_iter")),
                el("th", null, t("arch_col_switch")),
                el("th", null, t("isl_col_reason"))
              )),
              el("tbody", null, transRows)
            )
          )
        : el("div", { class: "panel-body empty-state" }, el("p", null, t("arch_trans_empty")))
    );

    // 3. BranchGrid W x R & 9-State DirectionCatalog
    const slots = arch.branch_slots || [];
    const branchPanel = el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("arch_branch_title")),
        el("span", { class: "tag" }, t("arch_slots_count", { n: slots.length }))
      ),
      slots.length > 0
        ? el("div", { class: "panel-body" },
            el("div", { class: "branch-grid" }, slots.map((b) => {
              const frac = b.max_refine_steps > 0 ? Math.min(1, b.refine_step / b.max_refine_steps) : 0;
              return el("div", { class: "branch-card" },
                el("div", { class: "branch-card-head" },
                  el("span", { class: "mono", style: "font-weight:700;" }, "b" + b.branch_index + " · I" + b.island_id),
                  el("span", { class: "tag " + dirStatusCls(b.status) }, b.status)
                ),
                el("div", { class: "mono", style: "font-size:11px;color:var(--text-muted);margin:4px 0;" },
                  (b.direction_id || t("arch_unnamed_dir")) + " · " + b.origin
                ),
                meterRow(
                  t("arch_refine_prog"),
                  frac,
                  b.refine_step + " / " + b.max_refine_steps,
                  b.status === "promoted" ? "" : "sky"
                ),
                el("div", { class: "mono", style: "font-size:10px;color:var(--text-dim);margin-top:5px;display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 8px;" },
                  el("span", null, b.baseline_mode.replace(/_/g, " ")),
                  el("span", null, t("col_score") + ": " + fmtNum(b.head_score, 4))
                )
              );
            }))
          )
        : el("div", { class: "panel-body empty-state" }, el("p", null, t("arch_branch_empty")))
    );

    const dirs = arch.directions || [];
    const dirPanel = el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("arch_dir_title")),
        el("span", { class: "tag" }, String(dirs.length))
      ),
      dirs.length > 0
        ? el("div", { class: "table-wrap" },
            el("table", null,
              el("thead", null, el("tr", null,
                el("th", null, t("arch_col_dir")),
                el("th", null, t("pa_col_status")),
                el("th", null, t("arch_col_attempts")),
                el("th", null, t("col_score")),
                el("th", null, t("arch_col_bottleneck"))
              )),
              el("tbody", null, dirs.map((d) =>
                el("tr", null,
                  el("td", { class: "mono" }, d.id),
                  el("td", null, el("span", { class: "tag " + dirStatusCls(d.status) }, String(d.status || "").replace(/_/g, " "))),
                  el("td", { class: "mono" }, d.valid_attempts + " / " + d.total_attempts + " (+" + d.improvements + ")"),
                  el("td", { class: "mono" }, fmtNum(d.best_score, 4)),
                  el("td", { class: "wrap-cell" }, d.target_bottleneck || d.title || "—")
                )
              ))
            )
          )
        : el("div", { class: "panel-body empty-state" }, el("p", null, t("arch_dir_empty")))
    );

    // 4. Breakthrough Synthesis Engines: Hydra Portfolio + Verified MDL Primitives & CEGIS
    const port = arch.portfolio || { member_count: 0, vbs_total_cost_ms: 0, single_best_cost_ms: 0, vbs_gap_pct: 0, members: [] };
    const portPanel = el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("arch_hydra_title")),
        el("div", { class: "panel-controls" },
          el("span", { class: "tag info" }, t("arch_hydra_members", { n: port.member_count })),
          port.vbs_gap_pct > 0
            ? el("span", { class: "tag ok" }, t("arch_vbs_gap", { pct: port.vbs_gap_pct.toFixed(1) + "%" }))
            : null
        )
      ),
      port.member_count > 0
        ? el("div", { class: "panel-body stack" },
            el("div", { class: "meta-grid" },
              metaCell(t("arch_vbs_cost"), fmtNum(port.vbs_total_cost_ms, 2) + " ms"),
              metaCell(t("arch_single_best"), fmtNum(port.single_best_cost_ms, 2) + " ms")
            ),
            el("div", { class: "stack", style: "gap:6px;" }, (port.members || []).map((m) =>
              meterRow(
                m.label + " (" + shortId(m.candidate_id) + " · " + m.instance_count + " inst)",
                m.shapley_share,
                "Shapley " + fmtPct(m.shapley_share) + " · " + fmtNum(m.total_cost_ms, 1) + " ms",
                "sky"
              )
            ))
          )
        : el("div", { class: "panel-body empty-state" }, el("p", null, t("arch_hydra_empty")))
    );

    const prims = arch.primitives || [];
    const synthPanel = el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("arch_prim_title")),
        el("div", { class: "panel-controls" },
          el("span", { class: "tag " + (arch.verified_primitives_passed > 0 ? "ok" : "warn") },
            t("arch_prim_verified", { ok: arch.verified_primitives_passed, total: arch.verified_primitives_total })),
          el("span", { class: "tag info" }, t("arch_cegis_count", { n: arch.counterexample_count }))
        )
      ),
      prims.length > 0
        ? el("div", { class: "table-wrap" },
            el("table", null,
              el("thead", null, el("tr", null,
                el("th", null, t("st_col_name")),
                el("th", null, t("pa_col_status")),
                el("th", null, t("arch_col_mdl")),
                el("th", null, t("arch_col_snippet"))
              )),
              el("tbody", null, prims.map((p) =>
                el("tr", null,
                  el("td", { class: "mono" }, p.name + "(" + p.arity + ")"),
                  el("td", null, el("span", { class: "tag " + (p.verified ? "ok" : "warn") }, p.verified ? t("arch_verified_yes") : t("arch_verified_no"))),
                  el("td", { class: "mono" }, String(p.mdl_utility) + " ×" + p.occurrence_count),
                  el("td", { class: "mono wrap-cell" }, p.snippet || "—")
                )
              ))
            )
          )
        : el("div", { class: "panel-body empty-state" }, el("p", null, t("arch_prim_empty")))
    );

    const nextCard = renderEvolveNextCard(arch, ctx);
    return el("div", { class: "stack" },
      regimeBanner,
      nextCard,
      el("div", { class: "grid-2" }, pesCard, transCard),
      el("div", { class: "grid-2" }, branchPanel, dirPanel),
      el("div", { class: "grid-2" }, portPanel, synthPanel)
    );
  }

  window.EvolveUiArch = Object.freeze({
    roleMeta,
    roleLabel,
    regimeLabel,
    supernetTierInfo,
    attributionInfo,
    fmtEta,
    fmtRoi,
    fmtAlpha,
    renderEvolveNextCard,
    buildIslandTopologySvg,
    renderArchitectureTab,
  });
})();
