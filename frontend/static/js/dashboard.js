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

    if (!window.Chart) return;
    destroyCharts();

    const textColor = cssVar("--text") || "#0f172a";
    const mutedColor = cssVar("--muted") || "#64748b";
    const borderColor = cssVar("--border-outer") || "rgba(15,23,42,0.1)";
    const accent = cssVar("--accent") || "#0d9488";
    const slate = "#64748b";

    const szBase = dm.rows.find((r) => r.variant === "baseline" && r.train_source === "shenzhen" && r.test_source === "shenzhen");
    const szMit = dm.rows.find((r) => r.variant === "combined_cropped" && r.test_source === "combined")
      || dm.rows.find((r) => r.variant === "mitigated" && r.train_source === "shenzhen" && r.test_source === "shenzhen");
    const c1 = document.getElementById("chart-dash-metrics");
    if (c1 && szBase && szMit) {
      chartInstances.push(
        new window.Chart(c1, {
          type: "bar",
          data: {
            labels: ["Accuracy", "Precision", "Recall", "F1 Score"],
            datasets: [
              { label: "Baseline (Single-Hospital)", data: [szBase.accuracy, szBase.precision, szBase.recall, szBase.f1], backgroundColor: slate, borderRadius: 10 },
              { label: "Combined Lung-Cropped (Active)", data: [szMit.accuracy, szMit.precision, szMit.recall, szMit.f1], backgroundColor: accent, borderRadius: 10 },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { color: textColor, boxWidth: 12 } } },
            scales: {
              x: { ticks: { color: mutedColor }, grid: { color: borderColor } },
              y: { ticks: { color: mutedColor }, grid: { color: borderColor }, min: 0, max: 1.05 },
            },
          },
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
        tbody.innerHTML = '<tr><td colspan="7" class="muted">No scans logged yet. Upload an X-ray on the Screen page to see live logs here.</td></tr>';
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
