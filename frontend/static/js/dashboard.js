/* Dashboard module: renders real Accuracy/Precision/Recall/F1 metrics & live scan logs. */
(function () {
  "use strict";

  let cachedResults = null;
  const chartInstances = [];

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function fmtPct(val) {
    if (val === null || val === undefined) return "—";
    return `${(val * 100).toFixed(1)}%`;
  }

  function destroyCharts() {
    while (chartInstances.length) {
      const ch = chartInstances.pop();
      if (ch && ch.destroy) ch.destroy();
    }
  }

  function renderMetrics(data) {
    const dm = data && data.dashboard_metrics;
    if (!dm || !dm.rows) return;

    const h = dm.headline || dm.rows[0];
    if (h) {
      document.getElementById("kpi-acc").textContent = fmtPct(h.accuracy);
      document.getElementById("kpi-prec").textContent = fmtPct(h.precision);
      document.getElementById("kpi-rec").textContent = fmtPct(h.recall);
      document.getElementById("kpi-f1").textContent = fmtPct(h.f1);
    }

    const tbody = document.getElementById("dash-metrics-tbody");
    if (tbody) {
      tbody.innerHTML = dm.rows
        .map((r) => {
          const badgeCls = r.variant === "mitigated" ? "badge badge-ok" : "badge";
          return `
            <tr>
              <td><span class="${badgeCls}">${r.variant}</span></td>
              <td>${r.train_source} → ${r.test_source}</td>
              <td>${r.n_test}</td>
              <td><strong>${fmtPct(r.accuracy)}</strong></td>
              <td>${fmtPct(r.precision)}</td>
              <td>${fmtPct(r.recall)}</td>
              <td><strong>${fmtPct(r.f1)}</strong></td>
              <td>${r.auroc !== null ? r.auroc.toFixed(3) : "—"}</td>
            </tr>`;
        })
        .join("");
    }

    if (!window.Chart) return;
    destroyCharts();

    const textColor = cssVar("--text") || "#0f172a";
    const mutedColor = cssVar("--muted") || "#64748b";
    const borderColor = cssVar("--border") || "#e5e7eb";
    const accent = cssVar("--accent") || "#0d9488";
    const accent2 = cssVar("--accent-2") || "#0284c7";
    const slate = "#64748b";

    const baseOpts = {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: textColor, boxWidth: 12 } } },
      scales: {
        x: { ticks: { color: mutedColor }, grid: { color: borderColor } },
        y: { ticks: { color: mutedColor }, grid: { color: borderColor }, min: 0, max: 1.05 },
      },
    };

    const szBase = dm.rows.find((r) => r.variant === "baseline" && r.train_source === "shenzhen" && r.test_source === "shenzhen");
    const szMit = dm.rows.find((r) => r.variant === "mitigated" && r.train_source === "shenzhen" && r.test_source === "shenzhen");
    const c1 = document.getElementById("chart-dash-metrics");
    if (c1 && szBase && szMit) {
      chartInstances.push(
        new window.Chart(c1, {
          type: "bar",
          data: {
            labels: ["Accuracy", "Precision", "Recall", "F1 Score"],
            datasets: [
              { label: "Baseline", data: [szBase.accuracy, szBase.precision, szBase.recall, szBase.f1], backgroundColor: slate, borderRadius: 6 },
              { label: "Mitigated (Active)", data: [szMit.accuracy, szMit.precision, szMit.recall, szMit.f1], backgroundColor: accent, borderRadius: 6 },
            ],
          },
          options: baseOpts,
        })
      );
    }

    const crossBase = dm.rows.find((r) => r.variant === "baseline" && r.train_source === "shenzhen" && r.test_source === "montgomery");
    const crossMit = dm.rows.find((r) => r.variant === "mitigated" && r.train_source === "shenzhen" && r.test_source === "montgomery");
    const c2 = document.getElementById("chart-dash-cross");
    if (c2 && crossBase && crossMit) {
      chartInstances.push(
        new window.Chart(c2, {
          type: "bar",
          data: {
            labels: ["Accuracy", "Precision", "Recall", "F1 Score"],
            datasets: [
              { label: "Baseline", data: [crossBase.accuracy, crossBase.precision, crossBase.recall, crossBase.f1], backgroundColor: slate, borderRadius: 6 },
              { label: "Mitigated", data: [crossMit.accuracy, crossMit.precision, crossMit.recall, crossMit.f1], backgroundColor: accent2, borderRadius: 6 },
            ],
          },
          options: baseOpts,
        })
      );
    }
  }

  async function loadLogs() {
    const tbody = document.getElementById("scan-logs-tbody");
    const countEl = document.getElementById("kpi-scans");
    if (!tbody) return;
    try {
      const resp = await fetch("/api/logs?limit=100");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const payload = await resp.json();
      if (countEl) countEl.textContent = String(payload.total || 0);
      if (!payload.logs || payload.logs.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" class="muted">No scans logged yet. Upload an X-ray on the Screen page to populate live logs.</td></tr>';
        return;
      }
      tbody.innerHTML = payload.logs
        .map((row) => {
          const ts = String(row.timestamp || "").replace("T", " ").replace("+00:00", "");
          const oodBadge = row.is_ood
            ? `<span class="badge badge-warn">OOD (${row.ood_score.toFixed(2)})</span>`
            : `<span class="badge badge-ok">In-domain (${row.ood_score.toFixed(2)})</span>`;
          const resBadge = row.tb_probability >= 0.5
            ? `<span class="badge badge-warn">${row.label}</span>`
            : `<span class="badge badge-ok">${row.label}</span>`;
          return `
            <tr>
              <td class="muted">${ts}</td>
              <td>${row.filename}</td>
              <td>${resBadge}</td>
              <td><strong>${(row.tb_probability * 100).toFixed(1)}%</strong></td>
              <td>${oodBadge}</td>
              <td>${row.latency_ms.toFixed(1)} ms</td>
              <td class="muted">${row.model_version}</td>
            </tr>`;
        })
        .join("");
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="7" class="muted">Could not load logs: ${err.message}</td></tr>`;
    }
  }

  document.addEventListener("DOMContentLoaded", async function () {
    const root = document.getElementById("dashboard-root");
    if (!root) return;

    try {
      const resp = await fetch("/api/results");
      if (resp.ok) {
        cachedResults = await resp.json();
        renderMetrics(cachedResults);
      }
    } catch (_err) {
      /* ignore */
    }
    await loadLogs();

    const refreshBtn = document.getElementById("refresh-logs-btn");
    if (refreshBtn) refreshBtn.addEventListener("click", loadLogs);

    const clearBtn = document.getElementById("clear-logs-btn");
    if (clearBtn) {
      clearBtn.addEventListener("click", async () => {
        await fetch("/api/logs", { method: "DELETE" });
        await loadLogs();
      });
    }
    if (window.lucide) window.lucide.createIcons();
  });

  window.addEventListener("tbxray:theme-change", function () {
    if (cachedResults) renderMetrics(cachedResults);
  });
})();
