// Restore the theme before loading styles. New reading sessions start in light mode.
(() => {
  const page = new URL(location.href);
  const key = "atlas-theme:" + new URL(".", page).pathname;
  const root = document.documentElement;
  const meta = document.querySelector('meta[name="theme-color"]');
  const lightColor = meta.content;

  function readTheme() {
    try {
      return sessionStorage.getItem(key);
    } catch {
      return null;
    }
  }

  function labelButton() {
    const button = document.getElementById("theme-toggle");
    if (!button) return;
    button.title = root.dataset.theme === "dark" ? "切换到亮色模式" : "切换到暗色模式";
    button.setAttribute("aria-label", button.title);
  }

  function apply(theme) {
    const dark = theme === "dark";
    root.dataset.theme = dark ? "dark" : "light";
    meta.content = dark ? "#191b1c" : lightColor;
    labelButton();
    try {
      sessionStorage.setItem(key, root.dataset.theme);
    } catch {
      // Internal links also carry the choice for file previews and blocked storage.
    }
  }

  const incoming = page.searchParams.get("bookTheme");
  if (incoming === "dark" || incoming === "light") {
    apply(incoming);
    // Keep copied links and bookmarks independent of the reader's theme.
    page.searchParams.delete("bookTheme");
    try {
      history.replaceState(history.state, "", page);
    } catch {
      // Some local file viewers restrict history changes.
    }
  } else {
    apply(readTheme());
  }
  document.addEventListener("DOMContentLoaded", labelButton);
  window.addEventListener("pageshow", event => {
    if (event.persisted) apply(readTheme() || root.dataset.theme);
  });

  document.addEventListener("click", event => {
    if (event.target.closest("#theme-toggle")) {
      apply(root.dataset.theme === "dark" ? "light" : "dark");
      return;
    }
    // Pass the choice on same-tab book navigation, bypassing cached pre-theme HTML.
    // Leave fragment links, downloads, external links and new tabs to the browser.
    if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey ||
        event.shiftKey || event.altKey) return;
    const link = event.target.closest("a[href]:not([target]):not([download])");
    if (!link || !/^[\w-]+\.html(?:[?#]|$)/.test(link.getAttribute("href"))) return;
    const next = new URL(link.href);
    if (next.pathname === location.pathname) return;
    next.searchParams.set("bookTheme", root.dataset.theme);
    event.preventDefault();
    location.assign(next.href);
  });
})();
