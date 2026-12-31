(() => {
  "use strict";

  const i18n = window.EvolveUiI18n;
  const charts = window.EvolveUiCharts;
  const archViews = window.EvolveUiArch;
  const {
    el, fmtNum, fmtCpu, fmtUsd, shortId, fmtPct, islandColor,
    kpi, metaCell, meterRow, noteBox, renderEmptyState,
    renderPhaseBreakdownCard, buildCurveChart, resolveCellBin,
    buildMapElitesGrid, getCandDim, buildParetoScatter, buildLineageSvg,
    renderInspector, renderDeadEndLedger,
  } = charts;

  const tooltipCtrl = charts.createTooltip(document.getElementById("tooltip"));

  const state = {
    lang: "en",
    theme: "dark",
    runs: [],
    runId: null,
    activeTab: "overview",
    selectedPid: null,
    diffMode: "unified",
    detailTab: "diff",
    mapIsland: "all",
    mapX: null,
    mapY: null,
    paretoType: "",
    paretoX: null,
    paretoY: null,
    cache: {
      snapshot: null,
      architecture: null,
      mapElites: null,
      pareto: null,
      tree: null,
      bandit: null,
      migrations: null,
      insights: null,
      program: null,
      diff: null,
    },
    sse: null,
    sseUrl: null,
    sseStatus: "connecting",
    sseLabelKey: "sse_connecting",
    lastError: null,
    refreshTimer: null,
  };

  const CANONICAL_PRESETS = ["adaptive", "breakthrough", "micro_kernel", "portfolio"];
  const PRESET_ALIASES = {
    adaptive: "adaptive",
    hybrid: "adaptive",
    openevolve: "adaptive",
    open_evolve: "adaptive",
    shinka: "adaptive",
    shinkaevolve: "adaptive",
    shinka_evolve: "adaptive",
    adaevolve: "adaptive",
    ada_evolve: "adaptive",
    evox: "adaptive",
    evo_x: "adaptive",
    skyopt: "adaptive",
    sky_opt: "adaptive",
    breakthrough: "breakthrough",
    eoh: "breakthrough",
    eo_h: "breakthrough",
    reevo: "breakthrough",
    re_evo: "breakthrough",
    mcts_ahd: "breakthrough",
    mctsahd: "breakthrough",
    micro_kernel: "micro_kernel",
    microkernel: "micro_kernel",
    autoresearch: "micro_kernel",
    auto_research: "micro_kernel",
    evolution_kernel: "micro_kernel",
    evolutionkernel: "micro_kernel",
    portfolio: "portfolio",
    gepa: "portfolio",
  };

  function normalizePreset(raw) {
    if (!raw) return null;
    const norm = String(raw).trim().toLowerCase().replace(/-/g, "_");
    return PRESET_ALIASES[norm] || norm;
  }

  function presetLabel(raw) {
    const norm = normalizePreset(raw);
    if (!norm) return "—";
    const key = "preset_" + norm;
    const translated = t(key);
    return translated === key ? norm : translated;
  }

  function t(key, vars) { return i18n.translate(state.lang, key, vars); }
  function statusText(raw) { return i18n.statusText(state.lang, raw); }
  function deadEndStatusInfo(raw) { return i18n.deadEndStatusInfo(state.lang, raw); }
  function phaseLabel(raw) { return i18n.phaseLabel(state.lang, raw); }

  function chartCtx() {
    return {
      t,
      statusText,
      phaseLabel,
      isCompilePhase: i18n.isCompilePhase,
      bindTip: tooltipCtrl.bindTip,
      onSelectProgram: selectProgram,
      selectedPid: state.selectedPid,
    };
  }

  function applyStaticTranslations() {
    document.documentElement.setAttribute("lang", state.lang === "zh" ? "zh-CN" : "en");
    document.title = t("page_title");
    document.getElementById("labBadge").textContent = t("brand_lab");
    document.getElementById("runLabel").textContent = t("run_label");
    document.getElementById("runSelect").setAttribute("aria-label", t("run_select_aria"));
    const refreshBtn = document.getElementById("refreshBtn");
    refreshBtn.textContent = t("refresh");
    refreshBtn.setAttribute("title", t("refresh_title"));
    const langBtn = document.getElementById("lang-toggle");
    langBtn.textContent = t("lang_btn_label");
    langBtn.setAttribute("aria-label", t("lang_btn_aria"));
    langBtn.setAttribute("title", t("lang_btn_aria"));
    const themeBtn = document.getElementById("themeBtn");
    themeBtn.textContent = state.theme === "dark" ? t("theme_light") : t("theme_dark");
    themeBtn.setAttribute("title", t("theme_title"));
    document.getElementById("kpiStrip").setAttribute("aria-label", t("kpi_strip_aria"));
    document.getElementById("tabNav").setAttribute("aria-label", t("tabs_aria"));
    const modeStrip = document.getElementById("modeStrip");
    if (modeStrip) modeStrip.setAttribute("aria-label", t("mode_strip_aria"));
    const modesLabel = document.getElementById("modesLabel");
    if (modesLabel) modesLabel.textContent = t("mode_strip_label");
    for (const pill of document.querySelectorAll("#modePills .mode-pill")) {
      const p = pill.dataset.preset;
      if (p) pill.textContent = presetLabel(p);
    }

    const tabKeys = {
      overview: "tab_overview",
      architecture: "tab_architecture",
      "map-elites": "tab_map_elites",
      pareto: "tab_pareto",
      lineage: "tab_lineage",
      islands: "tab_islands",
      bandit: "tab_bandit",
    };
    for (const btn of document.querySelectorAll(".tab-btn")) {
      const k = tabKeys[btn.dataset.tab];
      if (k) btn.textContent = t(k);
    }

    if (state.runs.length === 0) {
      const select = document.getElementById("runSelect");
      select.replaceChildren(el("option", { value: "" }, t("no_runs_found")));
    }

    setSseBadge(state.sseStatus, state.sseLabelKey);
    renderHeaderBadges(state.cache.snapshot ? state.cache.snapshot.run : null, state.cache.snapshot);
    renderKpis(state.cache.snapshot);
    if (state.lastError) renderError(state.lastError);
    else renderActiveTab();
  }

  function setLang(lang) {
    state.lang = i18n.normalizeLang(lang);
    try { localStorage.setItem(i18n.LANG_STORAGE_KEY, state.lang); } catch (_) {}
    applyStaticTranslations();
  }

  function setTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    const btn = document.getElementById("themeBtn");
    btn.textContent = state.theme === "dark" ? t("theme_light") : t("theme_dark");
    try { localStorage.setItem("brachis-ui-theme", state.theme); } catch (_) {}
    renderActiveTab();
  }

  function setSseBadge(kind, labelKey) {
    state.sseStatus = kind;
    state.sseLabelKey = labelKey;
    const badge = document.getElementById("sseBadge");
    const txt = document.getElementById("sseText");
    badge.className = "tag " + (kind === "ok" ? "ok" : kind === "info" ? "info" : kind === "err" ? "err" : "warn");
    txt.textContent = t(labelKey);
  }

  async function apiGet(path) {
    const res = await fetch(path, { headers: { Accept: "application/json" } });
    if (!res.ok) {
      let msg = "HTTP " + res.status;
      try {
        const err = await res.json();
        if (err && err.error) msg = err.error;
      } catch (_) {}
      throw new Error(msg);
    }
    return res.json();
  }

  async function loadRuns() {
    try {
      const runs = await apiGet("/api/runs");
      state.lastError = null;
      state.runs = runs;
      const select = document.getElementById("runSelect");
      select.replaceChildren();
      if (runs.length === 0) {
        select.appendChild(el("option", { value: "" }, t("no_runs_found")));
        state.runId = null;
        state.cache.snapshot = null;
        connectSse();
        renderHeaderBadges(null, null);
        renderKpis(null);
        renderActiveTab();
        return;
      }
      for (const r of runs) {
        const label = r.name ? r.name + " (" + shortId(r.id) + ")" : r.id;
        select.appendChild(el("option", { value: r.id }, label));
      }
      if (!state.runId || !runs.some((r) => r.id === state.runId)) {
        let preferred = null;
        try {
          const h = await apiGet("/api/health");
          if (h && h.default_run_id && runs.some((r) => r.id === h.default_run_id)) {
            preferred = h.default_run_id;
          }
        } catch (_) {}
        state.runId = preferred || runs[0].id;
      }
      select.value = state.runId;
      connectSse();
      await refreshRunData(true);
    } catch (err) {
      setError({ kind: "load_runs", msg: err.message });
    }
  }

  async function refreshRunData(forceAll = false) {
    if (!state.runId) return;
    const rid = encodeURIComponent(state.runId);
    try {
      const snap = await apiGet("/api/runs/" + rid + "/snapshot");
      state.lastError = null;
      state.cache.snapshot = snap;
      renderHeaderBadges(snap.run, snap);
      renderKpis(snap);

      const tasks = [];
      if (forceAll || state.activeTab === "map-elites") {
        const q = state.mapIsland !== "all" ? "?island=" + encodeURIComponent(state.mapIsland) : "";
        tasks.push(apiGet("/api/runs/" + rid + "/map-elites" + q).then((d) => { state.cache.mapElites = d; }));
      }
      if (forceAll || state.activeTab === "pareto") {
        const q = state.paretoType ? "?frontier_type=" + encodeURIComponent(state.paretoType) : "";
        tasks.push(apiGet("/api/runs/" + rid + "/pareto" + q).then((d) => { state.cache.pareto = d; }));
      }
      if (forceAll || state.activeTab === "lineage") {
        tasks.push(apiGet("/api/runs/" + rid + "/tree").then((d) => { state.cache.tree = d; }));
      }
      if (forceAll || state.activeTab === "architecture" || state.activeTab === "islands") {
        tasks.push(apiGet("/api/runs/" + rid + "/architecture").then((d) => { state.cache.architecture = d; }));
      }
      if (forceAll || state.activeTab === "islands") {
        tasks.push(apiGet("/api/runs/" + rid + "/migrations").then((d) => { state.cache.migrations = d; }));
      }
      if (forceAll || state.activeTab === "bandit") {
        tasks.push(apiGet("/api/runs/" + rid + "/bandit").then((d) => { state.cache.bandit = d; }));
        tasks.push(apiGet("/api/runs/" + rid + "/insights").then((d) => { state.cache.insights = d; }));
      }
      await Promise.all(tasks);

      if (state.activeTab === "lineage" && !state.selectedPid && state.cache.tree && state.cache.tree.nodes.length > 0) {
        const best = state.cache.tree.nodes.find((n) => n.is_best) || state.cache.tree.nodes[state.cache.tree.nodes.length - 1];
        if (best) await selectProgram(best.id, false);
      } else if (state.activeTab === "lineage" && state.selectedPid) {
        await selectProgram(state.selectedPid, false);
      }
      renderActiveTab();
    } catch (err) {
      setError({ kind: "refresh", msg: err.message });
    }
  }

  async function selectProgram(pid, switchTab = true) {
    if (!state.runId || !pid) return;
    state.selectedPid = pid;
    if (switchTab && state.activeTab !== "lineage") {
      setActiveTab("lineage", false);
    }
    const rid = encodeURIComponent(state.runId);
    const encPid = encodeURIComponent(pid);
    try {
      const [prog, diff, tree] = await Promise.all([
        apiGet("/api/runs/" + rid + "/programs/" + encPid),
        apiGet("/api/runs/" + rid + "/diff/" + encPid),
        state.cache.tree ? Promise.resolve(state.cache.tree) : apiGet("/api/runs/" + rid + "/tree"),
      ]);
      state.lastError = null;
      state.cache.program = prog;
      state.cache.diff = diff;
      state.cache.tree = tree;
      renderActiveTab();
    } catch (err) {
      setError({ kind: "candidate", id: shortId(pid), msg: err.message });
    }
  }

  function setActiveTab(tab, shouldRefresh = true) {
    state.activeTab = tab;
    for (const btn of document.querySelectorAll(".tab-btn")) {
      const active = btn.dataset.tab === tab;
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
    if (shouldRefresh && state.runId) refreshRunData(false);
    else renderActiveTab();
  }

  function connectSse() {
    const url = state.runId ? "/events?run_id=" + encodeURIComponent(state.runId) : "/events";
    if (state.sse && state.sseUrl === url && state.sse.readyState !== EventSource.CLOSED) {
      return;
    }
    if (state.sse) {
      state.sse.close();
      state.sse = null;
      state.sseUrl = null;
    }
    const es = new EventSource(url);
    state.sse = es;
    state.sseUrl = url;
    setSseBadge("warn", "sse_connecting");

    es.addEventListener("connected", (ev) => {
      try {
        const d = JSON.parse(ev.data);
        const key = d.mode === "broadcast" ? "sse_live_sse" : d.mode === "poll" ? "sse_polling" : "sse_live_wal";
        setSseBadge("ok", key);
      } catch (_) {
        setSseBadge("ok", "sse_connected");
      }
    });

    es.addEventListener("update", () => {
      scheduleRefresh(false);
    });

    es.addEventListener("resync", () => {
      setSseBadge("info", "sse_resync");
      scheduleRefresh(true);
      window.setTimeout(() => {
        if (state.sse === es && es.readyState === EventSource.OPEN) {
          setSseBadge("ok", "sse_live_sse");
        }
      }, 900);
    });

    es.onerror = () => {
      setSseBadge("err", "sse_reconnecting");
    };
  }

  function scheduleRefresh(forceAll) {
    if (state.refreshTimer) window.clearTimeout(state.refreshTimer);
    state.refreshTimer = window.setTimeout(() => {
      state.refreshTimer = null;
      if (!state.runId) loadRuns();
      else refreshRunData(forceAll);
    }, 120);
  }

  function renderHeaderBadges(run, snap) {
    const presetEl = document.getElementById("presetBadge");
    const statusEl = document.getElementById("statusBadge");
    const modeEl = document.getElementById("searchModeBadge");
    const supernetEl = document.getElementById("supernetBadge");
    const activePreset = run ? normalizePreset(run.preset) : null;
    const recPreset = snap && snap.task_profile && snap.task_profile.recommended_mode
      ? normalizePreset(snap.task_profile.recommended_mode)
      : null;

    for (const pill of document.querySelectorAll("#modePills .mode-pill")) {
      const p = pill.dataset.preset;
      const isActive = activePreset === p;
      const isRec = !isActive && recPreset === p;
      pill.classList.toggle("active", isActive);
      pill.classList.toggle("recommended", isRec);
      pill.textContent = presetLabel(p);
      pill.setAttribute("title", isRec ? t("preset_rec_tip") : presetLabel(p));
    }

    const modeTelemetry = document.getElementById("modeTelemetry");
    if (modeTelemetry) {
      const chips = [];
      if (snap) {
        const tierInfo = archViews.supernetTierInfo(t, snap.supernet_tier);
        const eta = snap.gap_ratio_eta;
        if (tierInfo || (eta !== null && eta !== undefined)) {
          const parts = [];
          if (tierInfo) parts.push(tierInfo.label);
          if (eta !== null && eta !== undefined) parts.push("η " + archViews.fmtEta(eta));
          chips.push(el("span", { class: "tag " + (tierInfo ? tierInfo.cls : "info") }, parts.join(" · ")));
        }
        if (snap.final_win_prob !== null && snap.final_win_prob !== undefined && Number.isFinite(Number(snap.final_win_prob))) {
          const wp = Number(snap.final_win_prob);
          chips.push(el("span", { class: "tag " + (wp >= 0.96 ? "ok" : wp >= 0.75 ? "info" : "warn") },
            t("enext_win_prob") + " " + fmtPct(wp)));
        }
        const attrInfo = archViews.attributionInfo(t, snap.attribution);
        if (attrInfo) {
          chips.push(el("span", { class: "tag " + attrInfo.cls, title: snap.attribution.reason || "" }, attrInfo.label));
        }
        if (snap.roi_ms_per_usd !== null && snap.roi_ms_per_usd !== undefined && Number.isFinite(Number(snap.roi_ms_per_usd))) {
          const roi = Number(snap.roi_ms_per_usd);
          chips.push(el("span", { class: "tag " + (roi > 0 ? "ok" : "warn") }, archViews.fmtRoi(roi)));
        }
        const sn = snap.supernet_summary;
        if (sn && sn.last_active_operator) {
          chips.push(el("span", { class: "tag info", title: t("enext_true_supernet") },
            "MaAS: " + String(sn.last_active_operator).replace(/_/g, " ")));
        }
        if (snap.online_fdr_discoveries !== null && snap.online_fdr_discoveries !== undefined
          && snap.online_fdr_tests_run !== null && snap.online_fdr_tests_run !== undefined) {
          chips.push(el("span", { class: "tag info" },
            t("enext_fdr_badge", { disc: snap.online_fdr_discoveries, tests: snap.online_fdr_tests_run })));
        }
        if (snap.drift_triggers !== null && snap.drift_triggers !== undefined) {
          const trig = Number(snap.drift_triggers);
          chips.push(el("span", { class: "tag " + (trig > 0 ? "warn" : "ok") },
            t("enext_drift_badge", { n: trig })));
        }
      }
      modeTelemetry.replaceChildren(...chips);
    }

    if (!run) {
      presetEl.classList.add("hidden");
      statusEl.classList.add("hidden");
      modeEl.classList.add("hidden");
      if (supernetEl) supernetEl.classList.add("hidden");
      return;
    }
    presetEl.textContent = presetLabel(run.preset);
    presetEl.setAttribute("title", t("preset_tip", { preset: activePreset || run.preset }));
    presetEl.classList.remove("hidden");
    statusEl.textContent = statusText(run.status);
    statusEl.className = "tag " + (
      run.status === "running" ? "ok" :
      run.status === "completed" ? "info" :
      run.status === "failed" ? "err" : "warn"
    );

    const searchMode = snap && typeof snap.search_mode === "string" && snap.search_mode.trim()
      ? snap.search_mode.trim()
      : null;
    if (searchMode) {
      const meta = i18n.SEARCH_MODE_META[searchMode.toLowerCase()];
      const label = meta ? t(meta.key) : searchMode;
      modeEl.textContent = t("mode_prefix") + ": " + label;
      modeEl.setAttribute("title", t("mode_tip", { mode: searchMode }));
      modeEl.className = "tag" + (meta && meta.cls ? " " + meta.cls : "");
    } else {
      modeEl.classList.add("hidden");
    }

    if (supernetEl) {
      const tierInfo = snap ? archViews.supernetTierInfo(t, snap.supernet_tier) : null;
      const eta = snap ? snap.gap_ratio_eta : null;
      if (tierInfo || (eta !== null && eta !== undefined)) {
        const parts = [];
        if (tierInfo) parts.push(tierInfo.label);
        if (eta !== null && eta !== undefined) parts.push("η=" + archViews.fmtEta(eta));
        supernetEl.textContent = parts.join(" · ");
        supernetEl.className = "tag " + (tierInfo ? tierInfo.cls : "info");
      } else {
        supernetEl.classList.add("hidden");
      }
    }
  }

  function renderKpis(snap) {
    const strip = document.getElementById("kpiStrip");
    if (!snap) {
      strip.replaceChildren(
        kpi(t("kpi_best_score"), "—", t("kpi_no_active_run")),
        kpi(t("kpi_net_cpu"), "—", t("kpi_waiting_eval")),
        kpi(t("kpi_evaluations"), "0", t("kpi_acc_rej", { acc: 0, rej: 0 })),
        kpi(t("kpi_iteration"), "0 / 0", t("kpi_stagnation", { n: 0 })),
        kpi(t("kpi_cost"), "$0.0000", t("kpi_budget_empty")),
        kpi(t("kpi_archive_fill"), "—", t("kpi_islands_empty"))
      );
      return;
    }
    const r = snap.run;
    const delta = (r.best_score !== null && r.baseline_score !== null)
      ? (r.best_score - r.baseline_score)
      : null;
    const deltaTxt = delta === null
      ? t("kpi_baseline", { v: fmtNum(r.baseline_score) })
      : t("kpi_vs_base", { v: (delta >= 0 ? "+" : "") + fmtNum(delta) });
    const cpuSub = (snap.baseline_cpu_us && snap.best_cpu_us && snap.best_cpu_us > 0)
      ? t("kpi_vs_base", { v: (snap.baseline_cpu_us / snap.best_cpu_us).toFixed(2) + "x" })
      : t("kpi_base_cpu", { v: fmtCpu(snap.baseline_cpu_us) });
    const budgetSub = snap.budget.max_cost_usd
      ? t("kpi_cap", { v: fmtUsd(snap.budget.max_cost_usd) })
      : t("kpi_tokens", { n: snap.budget.total_tokens });
    strip.replaceChildren(
      kpi(t("kpi_best_score"), fmtNum(r.best_score, 5), deltaTxt),
      kpi(t("kpi_net_cpu"), fmtCpu(snap.best_cpu_us), cpuSub),
      kpi(t("kpi_evaluations"), String(r.total_evaluations), t("kpi_acc_rej", { acc: r.accepted_count, rej: r.rejected_count })),
      kpi(t("kpi_iteration"), r.iteration + " / " + r.max_iterations, t("kpi_stagnation", { n: r.stagnation_steps })),
      kpi(t("kpi_cost"), fmtUsd(r.total_cost_usd), budgetSub),
      kpi(t("kpi_archive_fill"), fmtPct(snap.archive_fill_ratio), t("kpi_fill_sub", { occ: snap.map_elites_occupied, cap: snap.map_elites_capacity, p: snap.pareto_count }))
    );
  }

  function setError(errObj) {
    state.lastError = errObj;
    renderError(errObj);
  }

  function renderError(errObj) {
    const msg = typeof errObj === "string"
      ? errObj
      : errObj.kind === "load_runs"
        ? t("err_load_runs", { msg: errObj.msg })
        : errObj.kind === "candidate"
          ? t("err_load_candidate", { id: errObj.id, msg: errObj.msg })
          : t("err_refresh_run", { msg: errObj.msg });
    const main = document.getElementById("mainContent");
    main.replaceChildren(
      el("div", { class: "panel" },
        el("div", { class: "panel-body empty-state" },
          el("h2", null, t("err_title")),
          el("p", { class: "mono" }, msg)
        )
      )
    );
  }

  function renderActiveTab() {
    tooltipCtrl.hideTip();
    const main = document.getElementById("mainContent");
    if (!state.runId || !state.cache.snapshot) {
      main.replaceChildren(
        renderEmptyState(
          t("empty_no_runs_title"),
          t("empty_no_runs_sub"),
          "brachis run --config brachis.toml --with-ui"
        )
      );
      return;
    }
    switch (state.activeTab) {
      case "overview": main.replaceChildren(renderOverview(state.cache.snapshot)); break;
      case "architecture": main.replaceChildren(archViews.renderArchitectureTab(state.cache.architecture, state.cache.snapshot, chartCtx())); break;
      case "map-elites": main.replaceChildren(renderMapElites(state.cache.mapElites)); break;
      case "pareto": main.replaceChildren(renderPareto(state.cache.pareto)); break;
      case "lineage": main.replaceChildren(renderLineage(state.cache.tree, state.cache.program, state.cache.diff)); break;
      case "islands": main.replaceChildren(renderIslands(state.cache.migrations, state.cache.architecture)); break;
      case "bandit": main.replaceChildren(renderBanditAndInsights(state.cache.bandit, state.cache.insights)); break;
      default: main.replaceChildren(renderOverview(state.cache.snapshot));
    }
  }

  // ---------- View 1: Overview & Curves ----------
  function renderOverview(snap) {
    const ctx = chartCtx();
    const nextCard = archViews.renderEvolveNextCard(snap, ctx);
    const phaseCard = renderPhaseBreakdownCard(snap, ctx);
    if (!snap.curve || snap.curve.length === 0) {
      const empty = renderEmptyState(
        t("empty_awaiting_title"),
        t("empty_awaiting_sub"),
        "run=" + snap.run.id + " · preset=" + snap.run.preset
      );
      const cards = [nextCard, phaseCard, empty].filter(Boolean);
      return cards.length > 1 ? el("div", { class: "stack" }, cards) : empty;
    }
    const fitChart = buildCurveChart(snap.curve, "score", t("ov_fitness_aria"), false, ctx);
    const hasCpu = snap.curve.some((p) => p.cpu_us !== null);
    const cpuChart = hasCpu
      ? buildCurveChart(snap.curve, "cpu_us", t("ov_cpu_aria"), true, ctx)
      : el("div", { class: "empty-state" }, el("p", null, t("ov_no_cpu")));

    const topRows = (snap.top_candidates || []).map((c) =>
      el("tr", {
        class: "clickable" + (state.selectedPid === c.id ? " selected" : ""),
        onclick: () => selectProgram(c.id, true),
      },
        el("td", { class: "mono" }, shortId(c.id)),
        el("td", { class: "mono" }, String(c.iteration_found)),
        el("td", { class: "mono" }, "I" + c.island_id),
        el("td", { class: "mono" }, fmtNum(c.score, 5)),
        el("td", { class: "mono" }, fmtCpu(c.cpu_us)),
        el("td", null, el("span", { class: "tag " + (c.accepted ? "ok" : "err") }, c.accepted ? t("status_accept") : statusText(c.status))),
        el("td", { class: "mono" }, c.variation_op || "—"),
        el("td", null, c.migrant ? el("span", { class: "tag warn" }, t("flag_migrant")) : "")
      )
    );

    return el("div", { class: "stack" },
      el("div", { class: "grid-2" },
        el("div", { class: "panel" },
          el("div", { class: "panel-head" },
            el("span", { class: "panel-title" }, t("ov_fitness_title")),
            el("span", { class: "tag" }, t("ov_evals_count", { n: snap.curve.length }))
          ),
          el("div", { class: "panel-body" },
            el("div", { class: "chart-wrap" }, fitChart),
            el("div", { class: "legend-row" },
              el("span", null, el("span", { class: "legend-swatch", style: "background:var(--amber)" }), t("ov_incumbent_ratchet")),
              el("span", null, el("span", { class: "legend-swatch", style: "background:var(--accent)" }), t("ov_accepted")),
              el("span", null, el("span", { class: "legend-swatch", style: "background:var(--red)" }), t("ov_rejected_failed")),
              el("span", { class: "mono", style: "margin-left:auto" }, t("ov_click_diff"))
            )
          )
        ),
        el("div", { class: "panel" },
          el("div", { class: "panel-head" },
            el("span", { class: "panel-title no-upper" }, t("ov_cpu_title")),
            el("span", { class: "tag info no-upper" }, t("ov_best_cpu", { v: fmtCpu(snap.best_cpu_us) }))
          ),
          el("div", { class: "panel-body" },
            el("div", { class: "chart-wrap" }, cpuChart),
            el("div", { class: "legend-row" },
              el("span", null, el("span", { class: "legend-swatch", style: "background:var(--sky)" }), t("ov_best_cpu_ratchet")),
              el("span", null, el("span", { class: "legend-swatch", style: "background:var(--accent)" }), t("ov_accepted")),
              el("span", null, el("span", { class: "legend-swatch", style: "background:var(--red)" }), t("ov_rejected"))
            )
          )
        )
      ),
      phaseCard,
      nextCard,
      el("div", { class: "panel" },
        el("div", { class: "panel-head" },
          el("span", { class: "panel-title" }, t("ov_top_candidates")),
          el("span", { class: "tag no-upper" }, t("ov_data_version", { v: snap.data_version }))
        ),
        el("div", { class: "table-wrap" },
          el("table", null,
            el("thead", null, el("tr", null,
              el("th", null, t("col_id")),
              el("th", null, t("col_iter")),
              el("th", null, t("col_island")),
              el("th", null, t("col_score")),
              el("th", null, t("col_net_cpu")),
              el("th", null, t("col_gate")),
              el("th", null, t("col_op")),
              el("th", null, t("col_flag"))
            )),
            el("tbody", null, topRows)
          )
        )
      )
    );
  }

  // ---------- View 2: MAP-Elites Heatmap ----------
  function renderMapElites(data) {
    if (!data) return renderEmptyState(t("me_loading_title"), t("me_loading_sub"));
    const dims = data.available_dimensions && data.available_dimensions.length > 0
      ? data.available_dimensions
      : ["complexity", "diversity"];
    if (!state.mapX || !dims.includes(state.mapX)) state.mapX = dims[0];
    if (!state.mapY || !dims.includes(state.mapY)) state.mapY = dims[1] || dims[0];

    const bins = Math.max(2, Math.min(20, data.feature_bins || 10));
    const boundsMap = {};
    for (const b of data.bounds || []) boundsMap[b.name] = b;

    const xBound = boundsMap[state.mapX] || { min: 0, max: 1 };
    const yBound = boundsMap[state.mapY] || { min: 0, max: 1 };

    const grid = new Map();
    let minScore = Infinity, maxScore = -Infinity;
    for (const c of data.cells || []) {
      const sc = c.score;
      if (sc !== null && Number.isFinite(sc)) {
        minScore = Math.min(minScore, sc);
        maxScore = Math.max(maxScore, sc);
      }
      const key = resolveCellBin(c, state.mapX, state.mapY, xBound, yBound, bins);
      const prev = grid.get(key);
      if (!prev || ((sc ?? -Infinity) > (prev.score ?? -Infinity))) {
        grid.set(key, c);
      }
    }

    const controls = el("div", { class: "panel-controls" },
      el("select", { "aria-label": t("me_x_aria"), onchange: (e) => { state.mapX = e.target.value; renderActiveTab(); } },
        dims.map((d) => el("option", { value: d, selected: d === state.mapX }, "X: " + d))
      ),
      el("select", { "aria-label": t("me_y_aria"), onchange: (e) => { state.mapY = e.target.value; renderActiveTab(); } },
        dims.map((d) => el("option", { value: d, selected: d === state.mapY }, "Y: " + d))
      ),
      el("select", { "aria-label": t("me_island_aria"), onchange: (e) => { state.mapIsland = e.target.value; refreshRunData(false); } },
        el("option", { value: "all", selected: state.mapIsland === "all" }, t("me_all_islands")),
        (data.islands || []).map((i) => el("option", { value: String(i), selected: state.mapIsland === String(i) }, t("me_island_n", { n: i })))
      )
    );

    const gridEl = buildMapElitesGrid(grid, bins, minScore, maxScore, state.mapX, state.mapY, chartCtx());

    return el("div", { class: "stack" },
      el("div", { class: "panel" },
        el("div", { class: "panel-head" },
          el("span", { class: "panel-title" }, t("me_title", { scaling: data.scaling })),
          controls
        ),
        el("div", { class: "panel-body" },
          el("div", { style: "display:flex;align-items:center;gap:12px;margin-bottom:10px;flex-wrap:wrap;" },
            el("span", { class: "mono" }, t("me_fill", { pct: fmtPct(data.fill_rate), occ: data.occupied_cells, cap: data.total_capacity })),
            el("div", { class: "bar-track", style: "max-width:260px;" },
              el("div", { class: "bar-fill", style: "width:" + Math.round(data.fill_rate * 100) + "%" })
            ),
            el("span", { class: "mono", style: "color:var(--text-muted);" }, t("me_range", { min: fmtNum(minScore, 4), max: fmtNum(maxScore, 4) }))
          ),
          (data.cells && data.cells.length > 0)
            ? el("div", { class: "heatmap-wrap" }, gridEl)
            : el("div", { class: "empty-state" }, el("p", null, t("me_empty")))
        )
      )
    );
  }

  // ---------- View 3: GEPA Pareto Frontier ----------
  function renderPareto(data) {
    if (!data) return renderEmptyState(t("pa_loading_title"), t("pa_loading_sub"));
    const dims = (data.dimensions && data.dimensions.length > 0) ? data.dimensions : [];
    const fallbackDims = ["score", "cpu_us"].filter((d) => data.candidates.some((c) => c[d] !== null));
    const allDims = Array.from(new Set([...dims, ...fallbackDims]));
    if (!state.paretoX || !allDims.includes(state.paretoX)) state.paretoX = allDims[0] || "score";
    if (!state.paretoY || !allDims.includes(state.paretoY)) state.paretoY = allDims[1] || allDims[0] || "cpu_us";

    const objDirs = data.objective_directions || {};
    const dimDir = (d) => objDirs[d] || (d === "cpu_us" ? "minimize" : d === "score" ? "maximize" : "");
    const dimLabel = (d) => {
      const dir = dimDir(d);
      return d + (dir === "minimize" ? " (↓)" : dir === "maximize" ? " (↑)" : "");
    };

    const controls = el("div", { class: "panel-controls" },
      el("select", { "aria-label": t("pa_type_aria"), onchange: (e) => { state.paretoType = e.target.value; refreshRunData(false); } },
        el("option", { value: "", selected: state.paretoType === "" }, t("pa_all", { source: data.source })),
        (data.frontier_types || []).map((ft) => el("option", { value: ft, selected: state.paretoType === ft }, ft))
      ),
      allDims.length > 0 ? el("select", { "aria-label": t("pa_x_aria"), onchange: (e) => { state.paretoX = e.target.value; renderActiveTab(); } },
        allDims.map((d) => el("option", { value: d, selected: d === state.paretoX }, "X: " + dimLabel(d)))
      ) : null,
      allDims.length > 0 ? el("select", { "aria-label": t("pa_y_aria"), onchange: (e) => { state.paretoY = e.target.value; renderActiveTab(); } },
        allDims.map((d) => el("option", { value: d, selected: d === state.paretoY }, "Y: " + dimLabel(d)))
      ) : null
    );

    const scatter = buildParetoScatter(data.candidates || [], state.paretoX, state.paretoY, dimLabel, chartCtx());
    const matrixCols = dims.slice(0, 8);
    const sortedCands = [...(data.candidates || [])].sort((a, b) => Number(b.is_frontier) - Number(a.is_frontier) || (b.score ?? -Infinity) - (a.score ?? -Infinity)).slice(0, 40);

    return el("div", { class: "stack" },
      el("div", { class: "panel" },
        el("div", { class: "panel-head" },
          el("span", { class: "panel-title" }, t("pa_title")),
          controls
        ),
        el("div", { class: "panel-body" },
          el("div", { class: "legend-row", style: "margin-top:0;margin-bottom:8px;" },
            el("span", { class: "tag ok" }, t("pa_winners", { n: data.frontier_count })),
            el("span", { class: "tag" }, t("pa_dominated", { n: data.dominated_count })),
            el("span", { class: "tag info" }, t("pa_source", { source: data.source }))
          ),
          (data.candidates && data.candidates.length > 0)
            ? el("div", { class: "chart-wrap" }, scatter)
            : el("div", { class: "empty-state" }, el("p", null, t("pa_empty")))
        )
      ),
      el("div", { class: "panel" },
        el("div", { class: "panel-head" },
          el("span", { class: "panel-title" }, t("pa_matrix_title")),
          el("span", { class: "tag" }, t("pa_showing_dims", { n: matrixCols.length }))
        ),
        el("div", { class: "table-wrap" },
          el("table", null,
            el("thead", null, el("tr", null,
              el("th", null, t("pa_col_candidate")),
              el("th", null, t("pa_col_status")),
              el("th", null, t("pa_col_score")),
              el("th", null, t("pa_col_keys")),
              matrixCols.map((d) => el("th", null, dimLabel(d)))
            )),
            el("tbody", null, sortedCands.map((c) =>
              el("tr", { class: "clickable", onclick: () => selectProgram(c.candidate_id, true) },
                el("td", { class: "mono" }, shortId(c.candidate_id)),
                el("td", null, el("span", { class: "tag " + (c.is_frontier ? "ok" : "") }, c.is_frontier ? t("pa_badge_winner") : t("pa_badge_pruned"))),
                el("td", { class: "mono" }, fmtNum(c.score, 4)),
                el("td", { class: "mono" }, (c.frontier_keys || []).slice(0, 3).join(", ") || "—"),
                matrixCols.map((d) => el("td", { class: "mono" }, fmtNum(getCandDim(c, d), 3)))
              )
            ))
          )
        )
      )
    );
  }

  // ---------- View 4: Lineage Tree & Diff Inspector ----------
  function renderLineage(tree, prog, diff) {
    const dagPanel = el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("lin_title")),
        el("span", { class: "tag" }, tree ? t("lin_counts", { nodes: tree.nodes.length, edges: tree.edges.length }) : t("lin_loading"))
      ),
      el("div", { class: "panel-body" },
        tree && tree.nodes.length > 0
          ? el("div", { class: "chart-wrap" }, buildLineageSvg(tree, chartCtx()))
          : el("div", { class: "empty-state" }, el("p", null, t("lin_empty"))),
        el("div", { class: "legend-row" },
          el("span", null, el("span", { class: "legend-swatch", style: "background:var(--border-strong)" }), t("lin_legend_parent")),
          el("span", null, el("span", { class: "legend-swatch", style: "background:var(--amber)" }), t("lin_legend_merge")),
          el("span", null, el("span", { class: "legend-swatch", style: "background:var(--accent)" }), t("lin_legend_accepted"))
        )
      )
    );

    const inspector = renderInspector(prog, diff, {
      t,
      statusText,
      detailTab: state.detailTab,
      diffMode: state.diffMode,
      onDetailTab: (tab) => { state.detailTab = tab; renderActiveTab(); },
      onToggleDiffMode: () => { state.diffMode = state.diffMode === "unified" ? "split" : "unified"; renderActiveTab(); },
    });
    return el("div", { class: "grid-split" }, dagPanel, inspector);
  }

  // ---------- View 5: Islands & Migrations ----------
  function renderIslands(data, arch) {
    if (!data) return renderEmptyState(t("isl_loading_title"), t("isl_loading_sub"));
    const islands = data.islands || [];
    const roles = arch && Array.isArray(arch.island_roles) ? arch.island_roles : [];
    const roleById = new Map();
    for (const r of roles) roleById.set(r.island_id, r);
    const maxG = Math.max(0.001, ...islands.map((i) => i.rmsprop_g || 0));

    const topoSvg = archViews.buildIslandTopologySvg(islands, roles, data.migrations || [], chartCtx());
    const topoPanel = topoSvg
      ? el("div", { class: "panel" },
          el("div", { class: "panel-head" },
            el("span", { class: "panel-title" }, t("isl_topo_title")),
            el("div", { class: "panel-controls" },
              el("span", { class: "tag ok" }, t("role_champion_refinement")),
              el("span", { class: "tag info" }, t("role_orthogonal_exploration")),
              el("span", { class: "tag warn" }, t("role_synergistic_fusion"))
            )
          ),
          el("div", { class: "panel-body" },
            el("div", { class: "chart-wrap" }, topoSvg)
          )
        )
      : null;

    const islandCards = islands.length > 0
      ? el("div", { class: "grid-2" }, islands.map((isl) => {
          const rInfo = roleById.get(isl.island_id);
          const rm = rInfo ? archViews.roleMeta(rInfo.role) : null;
          return el("div", { class: "panel" },
            el("div", { class: "panel-head" },
              el("span", { class: "panel-title" }, t("isl_title", { n: isl.island_id })),
              el("div", { class: "panel-controls" },
                rInfo ? el("span", { class: "tag " + rm.cls }, archViews.roleLabel(t, rInfo.role)) : null,
                el("span", { class: "tag", style: "border-color:" + islandColor(isl.island_id) }, t("isl_tag", { size: isl.size, gen: isl.generation }))
              )
            ),
            el("div", { class: "panel-body" },
              el("div", { class: "meta-grid" },
                metaCell(t("isl_best_mean"), fmtNum(isl.best_score, 4) + " / " + fmtNum(isl.mean_score, 4)),
                metaCell(t("isl_div_stag"), fmtNum(isl.diversity, 3) + " / " + isl.stagnation_steps)
              ),
              meterRow(t("isl_rmsprop"), isl.rmsprop_g / maxG, fmtNum(isl.rmsprop_g, 5), "sky"),
              meterRow(t("isl_explore"), Math.max(0, Math.min(1, isl.local_exploration_i)), fmtNum(isl.local_exploration_i, 4), "amber"),
              meterRow(t("isl_fill_ratio"), Math.max(0, Math.min(1, isl.archive_fill_ratio)), fmtPct(isl.archive_fill_ratio), "")
            )
          );
        }))
      : renderEmptyState(t("isl_empty_title"), t("isl_empty_sub"));

    const migRows = (data.migrations || []).map((m) =>
      el("tr", null,
        el("td", { class: "mono" }, m.seq ?? "—"),
        el("td", null, el("span", { class: "tag warn" }, m.kind)),
        el("td", { class: "mono" }, (m.from_island !== null && m.from_island !== undefined ? "I" + m.from_island : "—") + " → " + (m.to_island !== null && m.to_island !== undefined ? "I" + m.to_island : "—")),
        el("td", { class: "mono" }, m.candidate_id ? el("button", { type: "button", onclick: () => selectProgram(m.candidate_id, true) }, shortId(m.candidate_id)) : "—"),
        el("td", { class: "wrap-cell" }, m.reason),
        el("td", { class: "mono" }, String(m.timestamp || "").replace("T", " ").slice(0, 19))
      )
    );

    return el("div", { class: "stack" },
      topoPanel,
      islandCards,
      el("div", { class: "panel" },
        el("div", { class: "panel-head" },
          el("span", { class: "panel-title" }, t("isl_mig_title")),
          el("span", { class: "tag" }, t("isl_mig_events", { n: migRows.length }))
        ),
        migRows.length > 0
          ? el("div", { class: "table-wrap" },
              el("table", null,
                el("thead", null, el("tr", null,
                  el("th", null, t("isl_col_seq")),
                  el("th", null, t("isl_col_kind")),
                  el("th", null, t("isl_col_route")),
                  el("th", null, t("isl_col_candidate")),
                  el("th", null, t("isl_col_reason")),
                  el("th", null, t("isl_col_time"))
                )),
                el("tbody", null, migRows)
              )
            )
          : el("div", { class: "panel-body empty-state" }, el("p", null, t("isl_mig_empty")))
      )
    );
  }

  // ---------- View 6: Bandit, Cost & Insights ----------
  function renderBanditAndInsights(bandit, insights) {
    const b = bandit ? bandit.budget : null;
    const costRatio = b && b.cost_ratio !== null ? b.cost_ratio : 0;
    const tokRatio = b && b.token_ratio !== null ? b.token_ratio : 0;
    const costCls = costRatio >= 0.95 ? "red" : costRatio >= 0.75 ? "amber" : "";
    const tokCls = tokRatio >= 0.95 ? "red" : tokRatio >= 0.75 ? "amber" : "sky";

    const budgetPanel = el("div", { class: "panel" },
      el("div", { class: "panel-head" }, el("span", { class: "panel-title" }, t("ban_budget_title"))),
      el("div", { class: "panel-body" },
        el("div", { class: "grid-2" },
          meterRow(
            t("ban_usd_spend"),
            b && b.max_cost_usd ? costRatio : (b && b.total_cost_usd > 0 ? 0.1 : 0),
            b ? (fmtUsd(b.total_cost_usd) + (b.max_cost_usd ? " / " + fmtUsd(b.max_cost_usd) : " " + t("ban_uncapped"))) : "—",
            costCls
          ),
          meterRow(
            t("ban_total_tokens"),
            b && b.max_total_tokens ? tokRatio : 0,
            b ? (String(b.total_tokens) + (b.max_total_tokens ? " / " + b.max_total_tokens : " " + t("ban_uncapped"))) : "—",
            tokCls
          )
        )
      )
    );

    const schedPanels = (bandit && bandit.schedulers && bandit.schedulers.length > 0)
      ? bandit.schedulers.map((s) =>
          el("div", { class: "panel" },
            el("div", { class: "panel-head" },
              el("span", { class: "panel-title" }, t("ban_title", { name: s.name })),
              el("div", { class: "panel-controls" },
                el("span", { class: "tag info" }, s.format),
                s.non_finite_fields.length > 0 ? el("span", { class: "tag warn" }, t("ban_non_finite", { n: s.non_finite_fields.length })) : null
              )
            ),
            s.arms.length > 0
              ? el("div", { class: "table-wrap" },
                  el("table", null,
                    el("thead", null, el("tr", null,
                      el("th", null, t("ban_col_arm")),
                      el("th", null, t("ban_col_score")),
                      el("th", null, t("ban_col_counts")),
                      el("th", null, t("ban_col_vloss")),
                      el("th", null, t("ban_col_failed")),
                      el("th", null, t("ban_col_ema")),
                      el("th", null, t("ban_col_mean_cost")),
                      el("th", null, t("ban_col_total_cost"))
                    )),
                    el("tbody", null, s.arms.map((a) =>
                      el("tr", null,
                        el("td", { class: "mono" }, a.name),
                        el("td", { class: "mono" }, fmtNum(a.score, 4)),
                        el("td", { class: "mono" }, a.n_submitted + " / " + a.n_completed + " / " + a.effective_n),
                        el("td", { class: "mono" }, a.virtual_loss > 0 ? el("span", { class: "tag warn" }, String(a.virtual_loss)) : "0"),
                        el("td", { class: "mono" }, String(a.n_failed)),
                        el("td", { style: "min-width:110px;" }, meterRow("", a.failure_ema, fmtPct(a.failure_ema), a.failure_ema > 0.35 ? "red" : "amber")),
                        el("td", { class: "mono" }, fmtUsd(a.mean_cost)),
                        el("td", { class: "mono" }, fmtUsd(a.total_cost))
                      )
                    ))
                  )
                )
              : el("div", { class: "panel-body" }, el("pre", { class: "code-pre" }, JSON.stringify(s.raw_state, null, 2)))
          )
        )
      : [el("div", { class: "panel" }, el("div", { class: "panel-body empty-state" }, el("p", null, t("ban_empty"))))];

    const latest = insights ? insights.latest : null;
    const noneTxt = t("in_none");
    const insightPanel = el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("in_title")),
        latest ? el("span", { class: "tag ok" }, t("in_iter", { n: latest.iteration })) : null
      ),
      latest
        ? el("div", { class: "panel-body stack" },
            el("div", null, el("div", { class: "kpi-label" }, t("in_summary")), el("p", { style: "margin:4px 0 0;" }, latest.summary)),
            el("div", { class: "grid-2" },
              noteBox(t("in_recs"), latest.recommendations, noneTxt),
              noteBox(t("in_promising"), latest.promising_patterns, noneTxt),
              noteBox(t("in_avoid"), latest.avoid_patterns, noneTxt),
              noteBox(t("in_notes"), [...latest.short_term_notes, ...latest.long_term_notes], noneTxt)
            )
          )
        : el("div", { class: "panel-body empty-state" }, el("p", null, t("in_empty")))
    );

    const deadEndPanel = renderDeadEndLedger(insights, { t, deadEndStatusInfo });
    const tpeCount = insights && insights.tpe_trials ? insights.tpe_trials.length : 0;
    const stratCount = insights && insights.strategies ? insights.strategies.length : 0;
    const extraPanel = (tpeCount > 0 || stratCount > 0)
      ? el("div", { class: "grid-2" },
          el("div", { class: "panel" },
            el("div", { class: "panel-head" }, el("span", { class: "panel-title" }, t("st_title")), el("span", { class: "tag" }, String(stratCount))),
            el("div", { class: "table-wrap" },
              el("table", null,
                el("thead", null, el("tr", null, el("th", null, t("st_col_version")), el("th", null, t("st_col_name")), el("th", null, t("st_col_score")))),
                el("tbody", null, (insights.strategies || []).map((st) =>
                  el("tr", null,
                    el("td", { class: "mono" }, "#" + st.policy.version),
                    el("td", null, st.policy.name),
                    el("td", { class: "mono" }, fmtNum(st.policy.score, 4))
                  )
                ))
              )
            )
          ),
          el("div", { class: "panel" },
            el("div", { class: "panel-head" }, el("span", { class: "panel-title" }, t("tpe_title")), el("span", { class: "tag" }, String(tpeCount))),
            el("div", { class: "table-wrap" },
              el("table", null,
                el("thead", null, el("tr", null, el("th", null, t("tpe_col_trial")), el("th", null, t("tpe_col_state")), el("th", null, t("tpe_col_score")), el("th", null, t("tpe_col_params")))),
                el("tbody", null, (insights.tpe_trials || []).slice(-20).reverse().map((tr) =>
                  el("tr", null,
                    el("td", { class: "mono" }, "#" + tr.trial_id),
                    el("td", null, el("span", { class: "tag" }, tr.state)),
                    el("td", { class: "mono" }, fmtNum(tr.score, 4)),
                    el("td", { class: "mono" }, JSON.stringify(tr.params))
                  )
                ))
              )
            )
          )
        )
      : null;

    return el("div", { class: "stack" }, budgetPanel, ...schedPanels, insightPanel, deadEndPanel, extraPanel);
  }

  // ---------- Wire controls ----------
  function init() {
    try {
      const savedLang = localStorage.getItem(i18n.LANG_STORAGE_KEY);
      if (savedLang) state.lang = i18n.normalizeLang(savedLang);
    } catch (_) {}
    try {
      const saved = localStorage.getItem("brachis-ui-theme");
      if (saved === "light" || saved === "dark") state.theme = saved;
    } catch (_) {}
    document.documentElement.setAttribute("data-theme", state.theme);

    document.getElementById("lang-toggle").addEventListener("click", () => {
      setLang(state.lang === "en" ? "zh" : "en");
    });

    document.getElementById("themeBtn").addEventListener("click", () => {
      setTheme(state.theme === "dark" ? "light" : "dark");
    });

    document.getElementById("refreshBtn").addEventListener("click", () => {
      loadRuns();
    });

    document.getElementById("runSelect").addEventListener("change", (ev) => {
      state.runId = ev.target.value || null;
      state.selectedPid = null;
      state.lastError = null;
      state.cache = { snapshot: null, architecture: null, mapElites: null, pareto: null, tree: null, bandit: null, migrations: null, insights: null, program: null, diff: null };
      connectSse();
      refreshRunData(true);
    });

    const tabButtons = Array.from(document.querySelectorAll(".tab-btn"));
    tabButtons.forEach((btn, idx) => {
      btn.addEventListener("click", () => setActiveTab(btn.dataset.tab, true));
      btn.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          const next = tabButtons[(idx + 1) % tabButtons.length];
          next.focus();
          setActiveTab(next.dataset.tab, true);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          const prev = tabButtons[(idx - 1 + tabButtons.length) % tabButtons.length];
          prev.focus();
          setActiveTab(prev.dataset.tab, true);
        }
      });
    });

    applyStaticTranslations();
    loadRuns();
  }

  init();
})();
