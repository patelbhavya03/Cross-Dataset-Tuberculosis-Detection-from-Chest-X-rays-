/* Results page module: fetches /api/results, builds tables and theme-aware Chart.js charts. */
(function () {
  "use strict";

  let cachedData = null;
  const chartInstances = [];

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function destroyCharts() {
    while (chartInstances.length) {
      const ch = chartInstances.pop();
      if (ch && ch.destroy) ch.destroy();
    }
  }

  function heatBg(val) {
    if (val === null || val === undefined) return "transparent";
    const clamped = Math.max(0.4, Math.min(1.0, val));
    const t = (clamped - 0.4) / 0.6;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const alpha = isDark ? 0.12 + t * 0.32 : 0.08 + t * 0.25;
    return isDark ? `rgba(45, 212, 191, ${alpha.toFixed(2)})` : `rgba(13, 148, 136, ${alpha.toFixed(2)})`;
  }

  function renderTables(data) {
    const matrixBody = document.getElementById("matrix-tbody");
    if (matrixBody && data.baseline && data.baseline.matrix_rows) {
      matrixBody.innerHTML = data.baseline.matrix_rows
        .map((r) => {
          const ci = `[${(r.auroc_ci_lower ?? 0).toFixed(3)}, ${(r.auroc_ci_upper ?? 0).toFixed(3)}]`;
          return `
            <tr>
              <td>${r.train_source} → ${r.test_source}</td>
              <td><span class="badge">${r.experiment_type === "within_dataset" ? "Within" : "Cross"}</span></td>
              <td>${r.n_test}</td>
              <td class="cell-heat" style="background:${heatBg(r.auroc)}">${(r.auroc ?? 0).toFixed(3)}</td>
              <td class="muted">${ci}</td>
              <td>${(r.sensitivity ?? 0).toFixed(3)}</td>
              <td>${(r.specificity ?? 0).toFixed(3)}</td>
              <td>${(r.ece ?? 0).toFixed(3)}</td>
            </tr>`;
        })
        .join("");
    }

    const baBody = document.getElementById("ba-tbody");
    if (baBody && data.before_after && data.before_after.rows) {
      baBody.innerHTML = data.before_after.rows
        .map((r) => {
          const delta = r.auroc_delta >= 0 ? `+${r.auroc_delta.toFixed(3)}` : r.auroc_delta.toFixed(3);
          return `
            <tr>
              <td>${r.train_source} → ${r.test_source}</td>
              <td>${r.auroc_before.toFixed(3)}</td>
              <td>${r.auroc_after.toFixed(3)}</td>
              <td class="cell-heat" style="background:${heatBg(r.auroc_delta >= 0 ? 0.85 : 0.45)}">${delta}</td>
              <td>${r.spec_before.toFixed(3)} → ${r.spec_after.toFixed(3)}</td>
              <td>${r.ece_before.toFixed(3)} → ${r.ece_after.toFixed(3)}</td>
            </tr>`;
        })
        .join("");
    }
  }

  function renderCharts(data) {
    if (!window.Chart) return;
    destroyCharts();

    const textColor = cssVar("--text") || "#0f172a";
    const mutedColor = cssVar("--muted") || "#64748b";
    const borderColor = cssVar("--border") || "#e5e7eb";
    const accent = cssVar("--accent") || "#0d9488";
    const slate = "#64748b";
    const rose = "#e11d48";

    const commonOpts = {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: textColor, boxWidth: 12 } },
      },
      scales: {
        x: { ticks: { color: mutedColor }, grid: { color: borderColor } },
        y: { ticks: { color: mutedColor }, grid: { color: borderColor }, min: 0, max: 1.05 },
      },
    };

    const aurocCanvas = document.getElementById("chart-auroc");
    if (aurocCanvas && data.baseline && data.before_after) {
      const rows = data.before_after.rows;
      chartInstances.push(
        new window.Chart(aurocCanvas, {
          type: "bar",
          data: {
            labels: rows.map((r) => `${r.train_source} → ${r.test_source}`),
            datasets: [
              { label: "Baseline AUROC", data: rows.map((r) => r.auroc_before), backgroundColor: slate, borderRadius: 6 },
              { label: "Mitigated AUROC", data: rows.map((r) => r.auroc_after), backgroundColor: accent, borderRadius: 6 },
            ],
          },
          options: commonOpts,
        })
      );
    }

    const shiftCanvas = document.getElementById("chart-threshold");
    if (shiftCanvas && data.baseline && data.baseline.threshold_shift_rows) {
      const rows = data.baseline.threshold_shift_rows;
      chartInstances.push(
        new window.Chart(shiftCanvas, {
          type: "bar",
          data: {
            labels: rows.map((r) => `${r.train_source} → ${r.test_source}`),
            datasets: [
              { label: "Source Val Threshold", data: rows.map((r) => r.source_val_threshold), backgroundColor: accent, borderRadius: 6 },
              { label: "Target Oracle Threshold", data: rows.map((r) => r.target_oracle_threshold), backgroundColor: rose, borderRadius: 6 },
            ],
          },
          options: {
            ...commonOpts,
            scales: {
              ...commonOpts.scales,
              y: { ...commonOpts.scales.y, max: 1.0 },
            },
          },
        })
      );
    }

    const specCanvas = document.getElementById("chart-spec");
    if (specCanvas && data.before_after && data.before_after.rows) {
      const rows = data.before_after.rows;
      chartInstances.push(
        new window.Chart(specCanvas, {
          type: "bar",
          data: {
            labels: rows.map((r) => `${r.train_source} → ${r.test_source}`),
            datasets: [
              { label: "ECE Before", data: rows.map((r) => r.ece_before), backgroundColor: slate, borderRadius: 6 },
              { label: "ECE After (lower is better)", data: rows.map((r) => r.ece_after), backgroundColor: accent, borderRadius: 6 },
            ],
          },
          options: {
            ...commonOpts,
            scales: {
              ...commonOpts.scales,
              y: { ...commonOpts.scales.y, max: 0.35 },
            },
          },
        })
      );
    }
  }

  document.addEventListener("DOMContentLoaded", async function () {
    const marker = document.getElementById("results-root");
    if (!marker) return;
    try {
      const resp = await fetch("/api/results");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      cachedData = await resp.json();
      renderTables(cachedData);
      renderCharts(cachedData);
      if (window.lucide) window.lucide.createIcons();
    } catch (err) {
      const errEl = document.getElementById("results-error");
      if (errEl) {
        errEl.textContent = `Could not load experiment results: ${err.message}`;
        errEl.classList.remove("hidden");
      }
    }
  });

  window.addEventListener("tbxray:theme-change", function () {
    if (cachedData) {
      renderTables(cachedData);
      renderCharts(cachedData);
    }
  });
})();
