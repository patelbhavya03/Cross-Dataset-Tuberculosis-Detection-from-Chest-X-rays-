/* Theme toggle module: respects system preference, persists in localStorage, notifies charts. */
(function () {
  "use strict";

  const STORAGE_KEY = "tbxray-theme";

  function getCurrentTheme() {
    return document.documentElement.getAttribute("data-theme") || "light";
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      const next = theme === "dark" ? "light" : "dark";
      btn.setAttribute("aria-label", `Switch to ${next} mode`);
      btn.innerHTML = `<i data-lucide="${theme === "dark" ? "sun" : "moon"}"></i>`;
      if (window.lucide) {
        window.lucide.createIcons();
      }
    }
    window.dispatchEvent(new CustomEvent("tbxray:theme-change", { detail: { theme } }));
  }

  document.addEventListener("DOMContentLoaded", function () {
    applyTheme(getCurrentTheme());
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", function () {
        const next = getCurrentTheme() === "dark" ? "light" : "dark";
        try {
          localStorage.setItem(STORAGE_KEY, next);
        } catch (_err) {
          /* ignore storage errors */
        }
        applyTheme(next);
      });
    }
  });
})();
