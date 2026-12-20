/* Smooth page transitions & sliding glass nav hover indicator (respects reduced motion). */
(function () {
  "use strict";

  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function initNavPill() {
    const navLinks = document.querySelector(".nav-links");
    if (!navLinks) return;

    const pill = document.createElement("span");
    pill.className = "nav-hover-pill";
    pill.setAttribute("aria-hidden", "true");
    navLinks.prepend(pill);

    const links = Array.from(navLinks.querySelectorAll(".nav-link"));
    const activeLink = navLinks.querySelector(".nav-link.active");

    function movePill(target) {
      if (!target) {
        pill.style.opacity = "0";
        return;
      }
      const parentRect = navLinks.getBoundingClientRect();
      const rect = target.getBoundingClientRect();
      pill.style.width = `${rect.width}px`;
      pill.style.height = `${rect.height}px`;
      pill.style.transform = `translate3d(${rect.left - parentRect.left}px, ${rect.top - parentRect.top}px, 0)`;
      pill.style.opacity = "1";
    }

    if (activeLink) {
      // Position on initial frame without jumping
      requestAnimationFrame(() => {
        pill.classList.add("no-anim");
        movePill(activeLink);
        requestAnimationFrame(() => pill.classList.remove("no-anim"));
      });
    }

    links.forEach((link) => {
      link.addEventListener("mouseenter", () => movePill(link));
      link.addEventListener("focus", () => movePill(link));
    });

    navLinks.addEventListener("mouseleave", () => movePill(activeLink));
    window.addEventListener("resize", () => movePill(activeLink));
  }

  function initPageTransitions() {
    if (reduced) return;
    const links = document.querySelectorAll('a[href^="/"]');
    links.forEach((link) => {
      link.addEventListener("click", (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || link.target === "_blank") return;
        const href = link.getAttribute("href");
        if (!href || href === window.location.pathname || href.startsWith("#")) return;
        e.preventDefault();
        document.body.classList.add("page-leaving");
        window.setTimeout(() => {
          window.location.href = href;
        }, 190);
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initNavPill();
    initPageTransitions();
  });

  window.addEventListener("pageshow", () => {
    document.body.classList.remove("page-leaving");
  });
})();
