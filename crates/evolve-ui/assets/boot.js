(() => {
  try {
    const savedLang = localStorage.getItem("evolve_ui_lang");
    if (savedLang) {
      const low = String(savedLang).toLowerCase();
      document.documentElement.setAttribute(
        "lang",
        low === "zh" || low.startsWith("zh-") ? "zh-CN" : "en"
      );
    }
    const savedTheme = localStorage.getItem("evolve-ui-theme");
    if (savedTheme === "light" || savedTheme === "dark") {
      document.documentElement.setAttribute("data-theme", savedTheme);
    }
  } catch (_) {}
})();
