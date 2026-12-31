(() => {
  try {
    const savedLang = localStorage.getItem("brachis_ui_lang");
    if (savedLang) {
      const low = String(savedLang).toLowerCase();
      document.documentElement.setAttribute(
        "lang",
        low === "zh" || low.startsWith("zh-") ? "zh-CN" : "en"
      );
    }
    const savedTheme = localStorage.getItem("brachis-ui-theme");
    if (savedTheme === "light" || savedTheme === "dark") {
      document.documentElement.setAttribute("data-theme", savedTheme);
    }
  } catch (_) {}
})();
