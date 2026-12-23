(function () {
  const STORAGE_KEY = "so101_rl_theme_v2";
  const root = document.documentElement;

  function applyTheme(theme) {
    const isDark = theme === "dark";
    if (isDark) {
      root.setAttribute("data-theme", "dark");
    } else {
      root.removeAttribute("data-theme");
    }
    const btn = document.getElementById("themeToggle");
    if (btn) {
      btn.textContent = isDark ? "라이트 모드" : "다크 모드";
      btn.setAttribute("aria-pressed", String(isDark));
    }
  }

  let saved = null;
  try {
    saved = localStorage.getItem(STORAGE_KEY);
  } catch (_) {}
  applyTheme(saved === "dark" ? "dark" : "light");

  function bindToggle() {
    const isDark = root.getAttribute("data-theme") === "dark";
    const btn = document.getElementById("themeToggle");
    if (!btn) return;
    btn.textContent = isDark ? "라이트 모드" : "다크 모드";
    btn.setAttribute("aria-pressed", String(isDark));
    btn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      try {
        localStorage.setItem(STORAGE_KEY, next);
      } catch (_) {}
      window.dispatchEvent(new Event("themechange"));
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bindToggle);
  } else {
    bindToggle();
  }
})();
