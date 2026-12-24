(() => {
  const STORAGE_KEY = "agentfarm-devlog-view";
  const root = document.querySelector("[data-devlog-view-root]");
  if (!root) {
    return;
  }

  const buttons = Array.from(root.querySelectorAll("[data-devlog-view-btn]"));
  const panels = Array.from(root.querySelectorAll("[data-devlog-version]"));

  const currentView = () =>
    document.documentElement.getAttribute("data-devlog-view") === "plain" ? "plain" : "technical";

  const applyView = (view, { persist, updateUrl } = { persist: true, updateUrl: true }) => {
    const nextView = view === "plain" ? "plain" : "technical";
    if (nextView === "plain") {
      document.documentElement.setAttribute("data-devlog-view", "plain");
    } else {
      document.documentElement.removeAttribute("data-devlog-view");
    }

    for (const panel of panels) {
      const isActive = panel.getAttribute("data-devlog-version") === nextView;
      panel.hidden = !isActive;
    }

    for (const button of buttons) {
      const isActive = button.getAttribute("data-devlog-view-btn") === nextView;
      button.setAttribute("aria-pressed", isActive ? "true" : "false");
    }

    if (persist) {
      try {
        window.localStorage.setItem(STORAGE_KEY, nextView);
      } catch (e) {}
    }

    if (updateUrl) {
      const url = new URL(window.location.href);
      if (nextView === "plain") {
        url.searchParams.set("view", "plain");
      } else {
        url.searchParams.delete("view");
      }
      window.history.replaceState(null, "", `${url.pathname}${url.search}${url.hash}`);
    }

    document.dispatchEvent(new CustomEvent("devlog:viewchange", { detail: { view: nextView } }));
  };

  applyView(currentView(), { persist: false, updateUrl: currentView() === "plain" });

  for (const button of buttons) {
    button.addEventListener("click", () => {
      applyView(button.getAttribute("data-devlog-view-btn"));
    });
  }
})();
