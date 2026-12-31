(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const ISLAND_COLORS = ["#14b8a6", "#38bdf8", "#f59e0b", "#fb7185", "#a3e635", "#e879f9", "#f97316", "#94a3b8"];

  // Safe DOM element builder — never uses unsafe HTML injection sinks.
  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "class") node.className = String(v);
        else if (k === "style") node.setAttribute("style", String(v));
        else if (k === "dataset") {
          for (const [dk, dv] of Object.entries(v)) {
            if (dv !== null && dv !== undefined) node.dataset[dk] = String(dv);
          }
        } else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2), v);
        } else if (v === true) {
          node.setAttribute(k, "");
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    for (const c of children) appendChildSafe(node, c);
    return node;
  }

  function svgEl(tag, attrs, ...children) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2), v);
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    for (const c of children) appendChildSafe(node, c);
    return node;
  }

  function appendChildSafe(parent, child) {
    if (child === null || child === undefined || child === false) return;
    if (Array.isArray(child)) {
      for (const item of child) appendChildSafe(parent, item);
      return;
    }
    if (child instanceof Node) parent.appendChild(child);
    else parent.appendChild(document.createTextNode(String(child)));
  }

  function fmtNum(v, digits = 4) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    const n = Number(v);
    if (Math.abs(n) >= 10000 || (Math.abs(n) > 0 && Math.abs(n) < 0.001)) return n.toExponential(2);
    return n.toFixed(digits).replace(/\.?0+$/, "");
  }

  function fmtCpu(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    const n = Number(v);
    const abs = Math.abs(n);
    if (abs >= 1e6) return (n / 1e6).toFixed(2) + " s";
    if (abs >= 1e3) return (n / 1e3).toFixed(1) + " ms";
    return n.toFixed(0) + " µs";
  }

  function fmtUsd(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    return "$" + Number(v).toFixed(Number(v) < 0.01 ? 5 : 4);
  }

  function formatMs(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    const n = Number(v);
    if (n >= 100) return Math.round(n).toLocaleString() + " ms";
    return n.toFixed(1).replace(/\.0$/, "") + " ms";
  }

  function shortId(id) {
    if (!id) return "—";
    return String(id).slice(0, 8);
  }

  function fmtPct(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    return (Number(v) * 100).toFixed(1) + "%";
  }

  function islandColor(id) {
    return ISLAND_COLORS[Math.abs(Number(id) || 0) % ISLAND_COLORS.length];
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function createTooltip(tooltipEl) {
    function showTip(ev, text) {
      if (!tooltipEl) return;
      tooltipEl.textContent = text;
      tooltipEl.style.display = "block";
      const pad = 12;
      let x = ev.clientX + pad;
      let y = ev.clientY + pad;
      const rect = tooltipEl.getBoundingClientRect();
      if (x + rect.width > window.innerWidth - 8) x = Math.max(8, ev.clientX - rect.width - pad);
      if (y + rect.height > window.innerHeight - 8) y = Math.max(8, ev.clientY - rect.height - pad);
      tooltipEl.style.left = x + "px";
      tooltipEl.style.top = y + "px";
    }
    function hideTip() {
      if (tooltipEl) tooltipEl.style.display = "none";
    }
    function bindTip(node, text) {
      node.addEventListener("mousemove", (ev) => showTip(ev, text));
      node.addEventListener("mouseleave", hideTip);
      node.addEventListener("blur", hideTip);
    }
    return { showTip, hideTip, bindTip };
  }

  function kpi(label, value, sub) {
    return el("div", { class: "kpi-cell" },
      el("div", { class: "kpi-label" }, label),
      el("div", { class: "kpi-value" }, value),
      el("div", { class: "kpi-sub" }, sub)
    );
  }

  function metaCell(k, v) {
    return el("div", { class: "meta-item" }, el("div", { class: "k" }, k), el("div", { class: "v" }, v));
  }

  function meterRow(label, ratio, valueText, colorClass) {
    const pct = Math.max(0, Math.min(100, (ratio || 0) * 100));
    return el("div", { style: "margin-bottom:7px;" },
      el("div", { style: "display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px;" },
        el("span", { style: "color:var(--text-muted);" }, label),
        el("span", { class: "mono" }, valueText)
      ),
      el("div", { class: "bar-track" },
        el("div", { class: "bar-fill " + (colorClass || ""), style: "width:" + pct.toFixed(1) + "%" })
      )
    );
  }

  function noteBox(title, items, emptyLabel) {
    return el("div", { class: "meta-item" },
      el("div", { class: "k" }, title),
      (items && items.length > 0)
        ? el("ul", { class: "note-list" }, items.map((s) => el("li", null, s)))
        : el("div", { style: "color:var(--text-dim);margin-top:4px;font-size:11px;" }, emptyLabel)
    );
  }

  function renderEmptyState(title, subtitle, hint) {
    return el("div", { class: "panel" },
      el("div", { class: "panel-body empty-state" },
        el("h2", null, title),
        el("p", null, subtitle),
        hint ? el("div", { class: "empty-code" }, hint) : null
      )
    );
  }

  function normalizePhaseBreakdown(raw) {
    const out = [];
    if (!raw || typeof raw !== "object") return out;
    if (Array.isArray(raw)) {
      for (const item of raw) {
        if (!item || typeof item !== "object") continue;
        const name = item.phase || item.name || item.key;
        const ms = Number(item.ms !== undefined ? item.ms : item.duration_ms);
        if (name && Number.isFinite(ms) && ms >= 0) out.push({ name: String(name), ms });
      }
    } else {
      for (const [name, val] of Object.entries(raw)) {
        const ms = Number(val);
        if (name && Number.isFinite(ms) && ms >= 0) out.push({ name, ms });
      }
    }
    out.sort((a, b) => b.ms - a.ms);
    return out;
  }

  function renderPhaseBreakdownCard(snap, ctx) {
    const { t, phaseLabel, isCompilePhase } = ctx;
    const entries = normalizePhaseBreakdown(snap.phase_breakdown_ms);
    if (entries.length === 0) return null;
    const totalMs = entries.reduce((acc, item) => acc + item.ms, 0);
    const compileTax = (snap.compile_tax_pct !== null && snap.compile_tax_pct !== undefined && Number.isFinite(Number(snap.compile_tax_pct)))
      ? Number(snap.compile_tax_pct)
      : null;
    const taxCls = compileTax === null ? "" : (compileTax >= 50 ? "err" : compileTax >= 25 ? "warn" : "ok");
    const top = entries[0];
    const barPalette = ["", "sky", "amber"];

    return el("div", { class: "panel", id: "phaseBreakdownPanel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("ov_phase_title")),
        el("div", { class: "panel-controls" },
          compileTax !== null ? el("span", { class: "tag " + taxCls }, t("ov_compile_tax", { pct: compileTax.toFixed(1) + "%" })) : null,
          el("span", { class: "tag no-upper" }, t("ov_phase_total", { ms: formatMs(totalMs) }))
        )
      ),
      el("div", { class: "panel-body" },
        el("div", { class: "phase-list" }, entries.map((item, idx) => {
          const share = totalMs > 0 ? (item.ms / totalMs) * 100 : 0;
          const fillCls = isCompilePhase(item.name) ? (share >= 50 ? "red" : "amber") : barPalette[idx % barPalette.length];
          return el("div", { class: "phase-row" },
            el("span", { class: "phase-name", title: item.name }, phaseLabel(item.name)),
            el("div", { class: "bar-track phase-track" },
              el("div", { class: "bar-fill " + fillCls, style: "width:" + Math.max(0, Math.min(100, share)).toFixed(1) + "%" })
            ),
            el("span", { class: "phase-stats" }, formatMs(item.ms) + " · " + share.toFixed(1) + "%")
          );
        })),
        totalMs > 0 && top ? el("div", { class: "legend-row" },
          el("span", { class: "mono" }, t("ov_phase_bottleneck", { phase: phaseLabel(top.name), pct: ((top.ms / totalMs) * 100).toFixed(1) + "%" }))
        ) : null
      )
    );
  }

  function buildCurveChart(points, key, label, lowerIsBetter, ctx) {
    const { t, bindTip, onSelectProgram } = ctx;
    const W = 620, H = 250, P = { l: 58, r: 16, t: 18, b: 28 };
    const iw = W - P.l - P.r, ih = H - P.t - P.b;
    const valid = points.filter((p) => p[key] !== null && Number.isFinite(p[key]));
    if (valid.length === 0) {
      return el("div", { class: "empty-state" }, el("p", null, t("ov_no_finite", { key })));
    }
    const maxIter = Math.max(1, ...valid.map((p) => p.iteration));
    const vals = valid.map((p) => p[key]);
    let minY = Math.min(...vals);
    let maxY = Math.max(...vals);
    if (minY === maxY) { minY -= 1; maxY += 1; }
    const padY = (maxY - minY) * 0.08;
    minY = lowerIsBetter && minY >= 0 ? Math.max(0, minY - padY) : minY - padY;
    maxY += padY;
    const sx = (x) => P.l + (x / maxIter) * iw;
    const sy = (y) => P.t + ih - ((y - minY) / (maxY - minY)) * ih;

    const svg = svgEl("svg", { class: "chart-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": label });
    const borderCol = cssVar("--border");
    const dimCol = cssVar("--text-dim");
    const ratchetCol = lowerIsBetter ? cssVar("--sky") : cssVar("--amber");
    const okCol = cssVar("--accent");
    const rejCol = cssVar("--red");

    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const yVal = minY + (maxY - minY) * f;
      const y = sy(yVal);
      svg.appendChild(svgEl("line", { x1: P.l, y1: y, x2: W - P.r, y2: y, stroke: borderCol, "stroke-dasharray": i === 0 ? null : "2,3", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: P.l - 6, y: y + 3, "text-anchor": "end", fill: dimCol, "font-size": 10 }, lowerIsBetter ? fmtCpu(yVal) : fmtNum(yVal, 3)));
    }
    for (let i = 0; i <= 4; i++) {
      const xVal = Math.round((maxIter * i) / 4);
      const x = sx(xVal);
      svg.appendChild(svgEl("text", { x, y: H - 8, "text-anchor": "middle", fill: dimCol, "font-size": 10 }, t("ov_iter_tick", { n: xVal })));
    }

    const incKey = lowerIsBetter ? "incumbent_cpu_us" : "incumbent_score";
    let pathD = "";
    let prevY = null;
    for (const p of valid) {
      const v = p[incKey];
      if (v === null || !Number.isFinite(v)) continue;
      const x = sx(p.iteration);
      const y = sy(v);
      if (pathD === "") pathD = "M" + x.toFixed(1) + "," + y.toFixed(1);
      else pathD += " H" + x.toFixed(1) + " V" + y.toFixed(1);
      prevY = y;
    }
    if (pathD && prevY !== null) {
      svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: ratchetCol, "stroke-width": 2.2 }));
    }

    for (const p of valid) {
      const x = sx(p.iteration);
      const y = sy(p[key]);
      const col = p.accepted ? okCol : rejCol;
      const dot = p.accepted
        ? svgEl("circle", { cx: x, cy: y, r: p.is_new_best ? 5 : 3.5, fill: col, stroke: p.migrant ? cssVar("--amber") : cssVar("--bg"), "stroke-width": p.migrant ? 1.8 : 1, style: "cursor:pointer", tabindex: 0 })
        : svgEl("circle", { cx: x, cy: y, r: 3.3, fill: "none", stroke: rejCol, "stroke-width": 1.6, style: "cursor:pointer", tabindex: 0 });
      const tip = [
        t("tip_id") + ": " + shortId(p.candidate_id) + " · " + t("tip_iter") + " " + p.iteration + " · I" + p.island_id,
        t("tip_score") + ": " + fmtNum(p.score, 5) + (p.is_new_best ? " " + t("ov_new_best") : ""),
        t("tip_cpu") + ": " + fmtCpu(p.cpu_us),
        t("tip_gate") + ": " + p.gate_label + " · " + t("tip_op") + ": " + (p.variation_op || "—"),
      ].join("\n");
      bindTip(dot, tip);
      dot.addEventListener("click", () => onSelectProgram(p.candidate_id, true));
      dot.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelectProgram(p.candidate_id, true); } });
      svg.appendChild(dot);
    }
    return svg;
  }

  function resolveCellBin(cell, xDim, yDim, xBound, yBound, bins) {
    const xv = cell.features ? cell.features[xDim] : undefined;
    const yv = cell.features ? cell.features[yDim] : undefined;
    if (Number.isFinite(xv) && Number.isFinite(yv)) {
      const xr = xBound.max > xBound.min ? (xv - xBound.min) / (xBound.max - xBound.min) : 0.5;
      const yr = yBound.max > yBound.min ? (yv - yBound.min) / (yBound.max - yBound.min) : 0.5;
      const bx = Math.max(0, Math.min(bins - 1, Math.floor(xr * bins)));
      const by = Math.max(0, Math.min(bins - 1, Math.floor(yr * bins)));
      return bx + ":" + by;
    }
    const parts = String(cell.cell_key || "0,0").split(/[^0-9]+/).filter(Boolean).map(Number);
    const bx = Math.max(0, Math.min(bins - 1, parts[0] || 0));
    const by = Math.max(0, Math.min(bins - 1, parts[1] || 0));
    return bx + ":" + by;
  }

  function thermalColor(t) {
    if (t < 0.5) {
      const u = t * 2;
      const r = Math.round(28 + u * (20 - 28));
      const g = Math.round(52 + u * (184 - 52));
      const b = Math.round(78 + u * (166 - 78));
      return "rgb(" + r + "," + g + "," + b + ")";
    }
    const u = (t - 0.5) * 2;
    const r = Math.round(20 + u * (245 - 20));
    const g = Math.round(184 + u * (158 - 184));
    const b = Math.round(166 + u * (11 - 166));
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function contrastInk(rgbStr) {
    const m = /rgb\((\d+),\s*(\d+),\s*(\d+)\)/.exec(rgbStr);
    if (!m) return "#e6edf3";
    const lin = (c) => {
      const s = Number(c) / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    const lum = 0.2126 * lin(m[1]) + 0.7152 * lin(m[2]) + 0.0722 * lin(m[3]);
    return lum > 0.22 ? "#0b0f14" : "#f1f5f9";
  }

  function buildMapElitesGrid(grid, bins, minScore, maxScore, mapX, mapY, ctx) {
    const { t, bindTip, onSelectProgram } = ctx;
    const gridEl = el("div", { class: "heatmap-grid", style: "grid-template-columns: 36px repeat(" + bins + ", minmax(28px, 1fr));" });
    for (let y = bins - 1; y >= 0; y--) {
      gridEl.appendChild(el("div", { class: "hm-axis" }, "y" + y));
      for (let x = 0; x < bins; x++) {
        const cell = grid.get(x + ":" + y);
        if (!cell) {
          gridEl.appendChild(el("div", { class: "hm-cell empty", "aria-label": t("me_empty_bin", { x, y }) }));
          continue;
        }
        const tVal = (maxScore > minScore && cell.score !== null)
          ? Math.max(0, Math.min(1, (cell.score - minScore) / (maxScore - minScore)))
          : 0.7;
        const bg = thermalColor(tVal);
        const ink = contrastInk(bg);
        const box = el("div", {
          class: "hm-cell",
          style: "background:" + bg + ";color:" + ink + ";border-color:" + (cell.migrant ? cssVar("--amber") : "transparent"),
          tabindex: 0,
          role: "button",
          "aria-label": t("me_cell_aria", { x, y, s: fmtNum(cell.score, 3) }),
          onclick: () => onSelectProgram(cell.candidate_id, true),
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelectProgram(cell.candidate_id, true); } },
        }, fmtNum(cell.score, 2));
        bindTip(box, [
          t("tip_cell") + ": " + cell.cell_key + " (" + t("tip_bin") + " " + x + "," + y + ")",
          t("tip_candidate") + ": " + shortId(cell.candidate_id) + " · I" + cell.island_id + " · g" + cell.generation,
          t("tip_score") + ": " + fmtNum(cell.score, 5),
          t("tip_cpu") + ": " + fmtCpu(cell.cpu_us) + " · " + t("tip_op") + ": " + (cell.variation_op || "—"),
          mapX + "=" + fmtNum(cell.features[mapX], 3) + " · " + mapY + "=" + fmtNum(cell.features[mapY], 3),
        ].join("\n"));
        gridEl.appendChild(box);
      }
    }
    gridEl.appendChild(el("div", { class: "hm-axis" }, ""));
    for (let x = 0; x < bins; x++) gridEl.appendChild(el("div", { class: "hm-axis" }, "x" + x));
    return gridEl;
  }

  function getCandDim(c, dim) {
    if (c.values && Number.isFinite(c.values[dim])) return c.values[dim];
    if (dim === "score") return c.score;
    if (dim === "cpu_us") return c.cpu_us;
    return null;
  }

  function buildParetoScatter(cands, xDim, yDim, dimLabel, ctx) {
    const { t, bindTip, onSelectProgram } = ctx;
    const W = 900, H = 290, P = { l: 64, r: 24, t: 20, b: 36 };
    const iw = W - P.l - P.r, ih = H - P.t - P.b;
    const pts = cands.map((c) => ({ c, x: getCandDim(c, xDim), y: getCandDim(c, yDim) }))
      .filter((p) => p.x !== null && p.y !== null && Number.isFinite(p.x) && Number.isFinite(p.y));
    if (pts.length === 0) return el("div", { class: "empty-state" }, el("p", null, t("pa_no_axes")));

    let minX = Math.min(...pts.map((p) => p.x)), maxX = Math.max(...pts.map((p) => p.x));
    let minY = Math.min(...pts.map((p) => p.y)), maxY = Math.max(...pts.map((p) => p.y));
    if (minX === maxX) { minX -= 1; maxX += 1; }
    if (minY === maxY) { minY -= 1; maxY += 1; }
    const sx = (x) => P.l + ((x - minX) / (maxX - minX)) * iw;
    const sy = (y) => P.t + ih - ((y - minY) / (maxY - minY)) * ih;

    const xText = dimLabel ? dimLabel(xDim) : xDim;
    const yText = dimLabel ? dimLabel(yDim) : yDim;
    const svg = svgEl("svg", { class: "chart-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": t("pa_title") + " " + xText + " vs " + yText });
    const borderCol = cssVar("--border");
    const dimCol = cssVar("--text-dim");
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const y = P.t + ih - f * ih;
      const x = P.l + f * iw;
      svg.appendChild(svgEl("line", { x1: P.l, y1: y, x2: W - P.r, y2: y, stroke: borderCol, "stroke-dasharray": "2,3" }));
      svg.appendChild(svgEl("text", { x: P.l - 8, y: y + 3, "text-anchor": "end", fill: dimCol, "font-size": 10 }, fmtNum(minY + f * (maxY - minY), 3)));
      svg.appendChild(svgEl("text", { x, y: H - 16, "text-anchor": "middle", fill: dimCol, "font-size": 10 }, fmtNum(minX + f * (maxX - minX), 3)));
    }
    svg.appendChild(svgEl("text", { x: P.l + iw / 2, y: H - 3, "text-anchor": "middle", fill: cssVar("--text-muted"), "font-size": 10 }, xText));
    svg.appendChild(svgEl("text", { x: 12, y: P.t + ih / 2, "text-anchor": "middle", fill: cssVar("--text-muted"), "font-size": 10, transform: "rotate(-90 12 " + (P.t + ih / 2) + ")" }, yText));

    const winners = pts.filter((p) => p.c.is_frontier).sort((a, b) => a.x - b.x);
    if (winners.length > 1) {
      const d = winners.map((p, i) => (i === 0 ? "M" : "L") + sx(p.x).toFixed(1) + "," + sy(p.y).toFixed(1)).join(" ");
      svg.appendChild(svgEl("path", { d, fill: "none", stroke: cssVar("--accent"), "stroke-width": 1.6, "stroke-dasharray": "4,3" }));
    }

    for (const p of pts.filter((z) => !z.c.is_frontier)) {
      const dot = svgEl("circle", { cx: sx(p.x), cy: sy(p.y), r: 4, fill: "none", stroke: cssVar("--slate"), "stroke-width": 1.4, style: "cursor:pointer" });
      bindTip(dot, t("pa_tip_pruned") + " " + shortId(p.c.candidate_id) + "\n" + xText + "=" + fmtNum(p.x, 4) + "\n" + yText + "=" + fmtNum(p.y, 4));
      dot.addEventListener("click", () => onSelectProgram(p.c.candidate_id, true));
      svg.appendChild(dot);
    }
    for (const p of winners) {
      const dot = svgEl("circle", { cx: sx(p.x), cy: sy(p.y), r: 6, fill: cssVar("--accent"), stroke: cssVar("--amber"), "stroke-width": 1.6, style: "cursor:pointer" });
      bindTip(dot, t("pa_tip_winner") + " " + shortId(p.c.candidate_id) + "\n" + xText + "=" + fmtNum(p.x, 4) + "\n" + yText + "=" + fmtNum(p.y, 4) + "\n" + t("tip_keys") + ": " + (p.c.frontier_keys || []).join(", "));
      dot.addEventListener("click", () => onSelectProgram(p.c.candidate_id, true));
      svg.appendChild(dot);
    }
    return svg;
  }

  function buildLineageSvg(tree, ctx) {
    const { t, statusText, bindTip, onSelectProgram, selectedPid } = ctx;
    const byGen = new Map();
    for (const n of tree.nodes) {
      if (!byGen.has(n.generation)) byGen.set(n.generation, []);
      byGen.get(n.generation).push(n);
    }
    const gens = Array.from(byGen.keys()).sort((a, b) => a - b);
    const maxRow = Math.max(1, ...gens.map((g) => byGen.get(g).length));
    const colW = 110, rowH = 52, padX = 56, padY = 34;
    const W = Math.max(480, gens.length * colW + padX * 2);
    const H = Math.max(240, maxRow * rowH + padY * 2);

    const pos = new Map();
    gens.forEach((g, gi) => {
      const list = byGen.get(g);
      const totalH = (list.length - 1) * rowH;
      const startY = H / 2 - totalH / 2;
      list.forEach((n, ri) => {
        pos.set(n.id, { x: padX + gi * colW, y: startY + ri * rowH, n });
      });
    });

    const svg = svgEl("svg", { class: "chart-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": t("lin_svg_aria") });
    gens.forEach((g, gi) => {
      svg.appendChild(svgEl("text", { x: padX + gi * colW, y: 18, "text-anchor": "middle", fill: cssVar("--text-dim"), "font-size": 10 }, t("lin_gen_tick", { g })));
    });

    for (const e of tree.edges) {
      const a = pos.get(e.from), b = pos.get(e.to);
      if (!a || !b) continue;
      const isMerge = e.kind === "merge";
      const mx = (a.x + b.x) / 2;
      svg.appendChild(svgEl("path", {
        d: "M" + a.x + "," + a.y + " C" + mx + "," + a.y + " " + mx + "," + b.y + " " + b.x + "," + b.y,
        fill: "none",
        stroke: isMerge ? cssVar("--amber") : cssVar("--border-strong"),
        "stroke-width": isMerge ? 1.8 : 1.3,
        "stroke-dasharray": isMerge ? "4,3" : null,
      }));
    }

    for (const [id, item] of pos.entries()) {
      const n = item.n;
      const selected = selectedPid === id;
      const g = svgEl("g", { style: "cursor:pointer", tabindex: 0, role: "button", "aria-label": t("lin_node_aria", { id: shortId(id), s: fmtNum(n.score, 4) }) });
      if (n.is_best || selected) {
        g.appendChild(svgEl("circle", { cx: item.x, cy: item.y, r: selected ? 17 : 15, fill: "none", stroke: selected ? cssVar("--sky") : cssVar("--amber"), "stroke-width": 2 }));
      }
      g.appendChild(svgEl("circle", { cx: item.x, cy: item.y, r: 11, fill: n.accepted ? islandColor(n.island_id) : cssVar("--surface-3"), stroke: n.accepted ? cssVar("--bg") : cssVar("--red"), "stroke-width": 1.6 }));
      g.appendChild(svgEl("text", { x: item.x, y: item.y + 3, "text-anchor": "middle", fill: n.accepted ? "#0b0f14" : cssVar("--text"), "font-size": 8, "font-weight": 700 }, "I" + n.island_id));
      g.appendChild(svgEl("text", { x: item.x, y: item.y + 27, "text-anchor": "middle", fill: cssVar("--text-muted"), "font-size": 9 }, shortId(id).slice(0, 6) + " " + fmtNum(n.score, 2)));
      bindTip(g, [
        id,
        t("tip_gen") + " " + n.generation + " · " + t("tip_iter") + " " + n.iteration_found + " · I" + n.island_id,
        t("tip_score") + ": " + fmtNum(n.score, 5) + " · " + t("tip_cpu") + ": " + fmtCpu(n.cpu_us),
        t("tip_op") + ": " + (n.variation_op || "—") + " · " + t("tip_status") + ": " + statusText(n.status),
      ].join("\n"));
      g.addEventListener("click", () => onSelectProgram(id, false));
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelectProgram(id, false); } });
      svg.appendChild(g);
    }
    return svg;
  }

  function isFileHeaderLine(ln) {
    return ln && ln.kind === "equal" && (ln.old_line === null || ln.old_line === undefined)
      && (ln.new_line === null || ln.new_line === undefined)
      && typeof ln.text === "string" && ln.text.startsWith("=== ") && ln.text.endsWith(" ===");
  }

  function buildSplitRows(lines) {
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const cur = lines[i];
      if (isFileHeaderLine(cur)) {
        out.push({ isHeader: true, oldLn: "", leftText: cur.text, leftKind: "header", newLn: "", rightText: cur.text, rightKind: "header" });
        i++;
        continue;
      }
      if (cur.kind !== "delete" && cur.kind !== "insert") {
        out.push({ isHeader: false, oldLn: cur.old_line, leftText: cur.text, leftKind: "equal", newLn: cur.new_line, rightText: cur.text, rightKind: "equal" });
        i++;
        continue;
      }
      const dels = [], ins = [];
      while (i < lines.length && lines[i].kind === "delete") { dels.push(lines[i]); i++; }
      while (i < lines.length && lines[i].kind === "insert") { ins.push(lines[i]); i++; }
      const n = Math.max(dels.length, ins.length);
      for (let k = 0; k < n; k++) {
        const d = dels[k], a = ins[k];
        out.push({
          isHeader: false,
          oldLn: d ? d.old_line : "",
          leftText: d ? d.text : "",
          leftKind: d ? "delete" : "empty",
          newLn: a ? a.new_line : "",
          rightText: a ? a.text : "",
          rightKind: a ? "insert" : "empty",
        });
      }
    }
    return out;
  }

  function renderDiffView(diff, diffMode, t) {
    if (!diff || !diff.lines || diff.lines.length === 0) {
      return el("div", { class: "empty-state" }, el("p", null, t("ins_no_diff")));
    }
    if (diffMode === "split") {
      const rows = buildSplitRows(diff.lines);
      return el("div", { class: "diff-box" },
        el("table", { class: "diff-table" },
          el("tbody", null, rows.map((r) =>
            r.isHeader
              ? el("tr", { class: "diff-row file-header" },
                  el("td", { class: "diff-ln" }, ""),
                  el("td", { colspan: 3 }, r.leftText)
                )
              : el("tr", null,
                  el("td", { class: "diff-ln" }, r.oldLn ?? ""),
                  el("td", { class: r.leftKind === "delete" ? "diff-row delete" : "", style: "width:50%;" + (r.leftKind === "delete" ? "background:var(--diff-del-bg);color:var(--diff-del-ink);" : "") }, r.leftText),
                  el("td", { class: "diff-ln" }, r.newLn ?? ""),
                  el("td", { style: "width:50%;" + (r.rightKind === "insert" ? "background:var(--diff-add-bg);color:var(--diff-add-ink);" : "") }, r.rightText)
                )
          ))
        )
      );
    }
    return el("div", { class: "diff-box" },
      el("table", { class: "diff-table" },
        el("tbody", null, diff.lines.map((ln) => {
          const header = isFileHeaderLine(ln);
          const prefix = header ? "" : (ln.kind === "insert" ? "+ " : ln.kind === "delete" ? "- " : "  ");
          return el("tr", { class: "diff-row " + (header ? "file-header" : ln.kind) },
            el("td", { class: "diff-ln" }, ln.old_line ?? ""),
            el("td", { class: "diff-ln" }, ln.new_line ?? ""),
            el("td", null, prefix + ln.text)
          );
        }))
      )
    );
  }

  function renderSourceBody(prog, t) {
    const fileEntries = prog.candidate_files ? Object.entries(prog.candidate_files) : [];
    if (fileEntries.length > 1) {
      fileEntries.sort(([a], [b]) => {
        if (a === prog.entrypoint_path) return -1;
        if (b === prog.entrypoint_path) return 1;
        return a.localeCompare(b);
      });
      return el("div", { class: "stack" }, fileEntries.map(([path, content]) =>
        el("div", null,
          el("div", { class: "kpi-label", style: "margin-bottom:4px;text-transform:none;" }, path),
          el("pre", { class: "code-pre" }, content || t("ins_empty_val"))
        )
      ));
    }
    return el("pre", { class: "code-pre" }, prog.code || t("ins_empty_val"));
  }

  function renderInspector(prog, diff, opts) {
    const { t, statusText, detailTab, diffMode, onDetailTab, onToggleDiffMode } = opts;
    if (!prog) {
      return el("div", { class: "panel" },
        el("div", { class: "panel-head" }, el("span", { class: "panel-title" }, t("ins_title"))),
        el("div", { class: "panel-body empty-state" }, el("p", null, t("ins_empty")))
      );
    }

    const hotspots = (prog.hotspots || []).length > 0
      ? el("div", { style: "margin-bottom:10px;" },
          el("div", { class: "kpi-label", style: "margin-bottom:4px;" }, t("ins_hotspots")),
          prog.hotspots.map((h) =>
            el("div", { style: "margin-bottom:5px;" },
              el("div", { style: "display:flex;justify-content:space-between;gap:8px;", class: "mono" },
                el("span", { style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" }, h.function + (h.location ? " (" + h.location + ")" : "")),
                el("span", null, h.pct_time !== null ? h.pct_time.toFixed(1) + "%" : (h.self_time_ms !== null ? h.self_time_ms.toFixed(1) + " ms" : "—"))
              ),
              el("div", { class: "bar-track" },
                el("div", { class: "bar-fill amber", style: "width:" + Math.max(0, Math.min(100, h.pct_time || 0)) + "%" })
              )
            )
          )
        )
      : null;

    const tabBtns = el("div", { class: "panel-controls" },
      el("button", { class: detailTab === "diff" ? "active" : "", type: "button", onclick: () => onDetailTab("diff") }, t("ins_tab_diff")),
      el("button", { class: detailTab === "code" ? "active" : "", type: "button", onclick: () => onDetailTab("code") }, t("ins_tab_code")),
      el("button", { class: detailTab === "logs" ? "active" : "", type: "button", onclick: () => onDetailTab("logs") }, t("ins_tab_logs")),
      detailTab === "diff" ? el("button", { type: "button", onclick: onToggleDiffMode }, diffMode === "unified" ? t("ins_split") : t("ins_unified")) : null
    );

    let subBody;
    if (detailTab === "code") {
      subBody = renderSourceBody(prog, t);
    } else if (detailTab === "logs") {
      subBody = el("div", { class: "stack" },
        prog.error_message ? el("div", { class: "tag err" }, t("ins_error_prefix", { msg: prog.error_message })) : null,
        el("div", null, el("div", { class: "kpi-label" }, "stdout"), el("pre", { class: "code-pre" }, prog.stdout_excerpt || t("ins_empty_val"))),
        el("div", null, el("div", { class: "kpi-label" }, "stderr"), el("pre", { class: "code-pre" }, prog.stderr_excerpt || t("ins_empty_val")))
      );
    } else {
      subBody = renderDiffView(diff, diffMode, t);
    }

    return el("div", { class: "panel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title mono" }, t("ins_candidate_id", { id: shortId(prog.id) })),
        tabBtns
      ),
      el("div", { class: "panel-body" },
        el("div", { class: "meta-grid" },
          metaCell(t("ins_meta_score"), fmtNum(prog.score, 6)),
          metaCell(t("ins_meta_cpu"), fmtCpu(prog.cpu_us)),
          metaCell(t("ins_meta_gate"), prog.gate_label + " (" + statusText(prog.status) + ")"),
          metaCell(t("ins_meta_island_gen"), "I" + prog.island_id + " · g" + prog.generation + " · it" + prog.iteration_found),
          metaCell(t("ins_meta_parent"), prog.parent_id ? shortId(prog.parent_id) : t("ins_seed")),
          metaCell(t("ins_meta_op_lang"), (prog.variation_op || "—") + " · " + prog.language),
          metaCell(t("ins_meta_sha"), shortId(prog.code_hash)),
          metaCell(t("ins_meta_git"), prog.git_oid ? shortId(prog.git_oid) : "—"),
          metaCell(t("ins_meta_acceptance"), statusText(prog.acceptance || prog.gate_label)),
          metaCell(t("ins_meta_mode_branch"), (prog.search_mode || "—") + (prog.branch_index !== null && prog.branch_index !== undefined ? (" · b" + prog.branch_index) : "")),
          metaCell(t("ins_meta_paradigm"), prog.paradigm || "—"),
          metaCell(
            t("ins_meta_files"),
            (prog.entrypoint_path || "—") + (prog.candidate_files && Object.keys(prog.candidate_files).length > 0 ? (" (" + Object.keys(prog.candidate_files).length + ")") : "")
          ),
          metaCell(t("ins_meta_ast"), prog.ast_tokens !== null && prog.ast_tokens !== undefined ? fmtNum(prog.ast_tokens, 0) : "—"),
          metaCell(t("ins_meta_instances"), prog.per_instance_cost_ms ? String(Object.keys(prog.per_instance_cost_ms).length) : "0")
        ),
        (prog.promotion_reason || prog.stepping_stone_reason)
          ? el("div", { class: "gate-rationale" },
              el("div", { class: "kpi-label", style: "margin-bottom:2px;" }, t("ins_gate_reason")),
              el("div", null, prog.promotion_reason || prog.stepping_stone_reason)
            )
          : null,
        hotspots,
        diff ? el("div", { class: "legend-row", style: "margin:0 0 6px;" },
          el("span", { class: "tag ok" }, "+" + diff.added),
          el("span", { class: "tag err" }, "-" + diff.removed),
          diff.is_seed ? el("span", { class: "tag info" }, t("ins_seed_program")) : null,
          diff.truncated ? el("span", { class: "tag warn" }, t("ins_truncated")) : null
        ) : null,
        subBody
      )
    );
  }

  function renderDeadEndLedger(insights, opts) {
    const { t, deadEndStatusInfo } = opts;
    const deadEnds = insights && Array.isArray(insights.dead_ends) ? insights.dead_ends : [];
    if (deadEnds.length === 0) return null;

    return el("div", { class: "panel", id: "deadEndLedgerPanel" },
      el("div", { class: "panel-head" },
        el("span", { class: "panel-title" }, t("de_title")),
        el("span", { class: "tag warn" }, t("de_entries", { n: deadEnds.length }))
      ),
      el("div", { class: "table-wrap" },
        el("table", null,
          el("thead", null, el("tr", null,
            el("th", null, t("de_col_paradigm")),
            el("th", null, t("de_col_status")),
            el("th", null, t("de_col_delta_score")),
            el("th", null, t("de_col_hypothesis")),
            el("th", null, t("de_col_reason"))
          )),
          el("tbody", null, deadEnds.map((d) => {
            const st = deadEndStatusInfo(d.status);
            const hasDelta = d.delta !== null && d.delta !== undefined && Number.isFinite(Number(d.delta));
            const hasScore = d.achieved_score !== null && d.achieved_score !== undefined && Number.isFinite(Number(d.achieved_score));
            const deltaStr = hasDelta ? ((Number(d.delta) >= 0 ? "+" : "") + fmtNum(d.delta, 4)) : null;
            const scoreStr = hasScore ? fmtNum(d.achieved_score, 4) : null;
            const metricTxt = deltaStr && scoreStr ? (deltaStr + " / " + scoreStr) : (deltaStr || scoreStr || "—");
            return el("tr", null,
              el("td", { class: "mono" }, d.paradigm || "—"),
              el("td", null, el("span", { class: "tag" + (st.cls ? " " + st.cls : "") }, st.label)),
              el("td", { class: "mono" }, metricTxt),
              el("td", { class: "wrap-cell" }, d.hypothesis || "—"),
              el("td", { class: "wrap-cell" }, d.failure_reason || "—")
            );
          }))
        )
      )
    );
  }

  window.EvolveUiCharts = Object.freeze({
    ISLAND_COLORS,
    el,
    svgEl,
    appendChildSafe,
    fmtNum,
    fmtCpu,
    fmtUsd,
    formatMs,
    shortId,
    fmtPct,
    islandColor,
    cssVar,
    createTooltip,
    kpi,
    metaCell,
    meterRow,
    noteBox,
    renderEmptyState,
    normalizePhaseBreakdown,
    renderPhaseBreakdownCard,
    buildCurveChart,
    resolveCellBin,
    thermalColor,
    contrastInk,
    buildMapElitesGrid,
    getCandDim,
    buildParetoScatter,
    buildLineageSvg,
    renderDiffView,
    buildSplitRows,
    renderInspector,
    renderDeadEndLedger,
  });
})();
