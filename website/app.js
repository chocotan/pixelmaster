(() => {
  const { repo, defaultVersion, i18n, codeSnippets } = window.PM_DATA;

  const root = document.documentElement;
  const colorSchemeMeta = document.querySelector('meta[name="color-scheme"]');
  const compareStage = document.getElementById("compare-stage");
  const compareReadout = document.getElementById("compare-readout");
  const presetBtns = Array.from(document.querySelectorAll(".split-btn[data-split]"));
  const liveStatus = document.getElementById("live-status");

  let currentLang = readStorage("pm_site_lang") || "zh";
  let currentShot = "retouch";
  let currentCodeTab = "build";
  let latestReleaseAssets = null;

  function readStorage(key) {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  function writeStorage(key, value) {
    try {
      localStorage.setItem(key, value);
    } catch {
      // Ignore storage access errors in restricted contexts
    }
  }

  function t(key) {
    return (i18n[currentLang] && i18n[currentLang][key]) || i18n.zh[key] || "";
  }

  function announce(message) {
    if (!liveStatus) return;
    liveStatus.textContent = "";
    requestAnimationFrame(() => {
      liveStatus.textContent = message;
    });
  }

  /* ── Color Scheme Toggle (<meta name="color-scheme"> synced across tabs) ── */
  function getScheme() {
    return colorSchemeMeta?.content === "light" ? "light" : "dark";
  }

  function applyScheme(scheme, persist = true) {
    const next = scheme === "light" ? "light" : "dark";
    if (colorSchemeMeta) colorSchemeMeta.content = next;
    if (persist) writeStorage("pm_color_scheme", next);
  }

  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    applyScheme(getScheme() === "dark" ? "light" : "dark");
  });

  window.addEventListener("storage", (event) => {
    if (event.key === "pm_color_scheme" && (event.newValue === "light" || event.newValue === "dark")) {
      applyScheme(event.newValue, false);
    }
  });

  /* ── Language Toggle (zh / en) ─────────────────────────────── */
  function applyLang(lang) {
    currentLang = lang === "en" ? "en" : "zh";
    writeStorage("pm_site_lang", currentLang);
    root.lang = currentLang === "zh" ? "zh-CN" : "en";
    document.title = t("pageTitle");

    const toggle = document.getElementById("lang-toggle");
    if (toggle) {
      toggle.textContent = currentLang === "zh" ? "EN" : "中文";
      toggle.setAttribute(
        "aria-label",
        currentLang === "zh" ? "Switch to English" : "切换至中文"
      );
    }

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      const val = t(key);
      if (val) el.textContent = val;
    });

    if (compareStage) {
      compareStage.setAttribute("aria-label", t("compareAriaLabel"));
    }

    updateStudioCaption();
    renderReleaseLinks();
  }

  document.getElementById("lang-toggle")?.addEventListener("click", () => {
    applyLang(currentLang === "zh" ? "en" : "zh");
  });

  /* ── Interactive Before / After Comparison Plate ───────────── */
  let splitPct = 50;
  let dragging = false;

  function setSplit(pct) {
    splitPct = Math.max(2, Math.min(98, pct));
    const rounded = Math.round(splitPct);
    if (compareStage) {
      compareStage.style.setProperty("--split", `${splitPct.toFixed(1)}%`);
      compareStage.setAttribute("aria-valuenow", String(rounded));
      compareStage.setAttribute("aria-valuetext", `${rounded}%`);
    }
    if (compareReadout) {
      compareReadout.textContent = `SPLIT ${rounded}%`;
    }
    presetBtns.forEach((btn) => {
      const target = Number(btn.getAttribute("data-split"));
      btn.setAttribute("aria-pressed", String(Math.abs(target - splitPct) < 6));
    });
  }

  function updateFromClientX(clientX) {
    if (!compareStage) return;
    const rect = compareStage.getBoundingClientRect();
    if (rect.width <= 0) return;
    setSplit(((clientX - rect.left) / rect.width) * 100);
  }

  if (compareStage) {
    compareStage.addEventListener("pointerdown", (e) => {
      dragging = true;
      compareStage.classList.add("is-dragging");
      compareStage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });

    compareStage.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      updateFromClientX(e.clientX);
    });

    const endDrag = () => {
      dragging = false;
      compareStage.classList.remove("is-dragging");
    };
    compareStage.addEventListener("pointerup", endDrag);
    compareStage.addEventListener("pointercancel", endDrag);

    compareStage.addEventListener("keydown", (e) => {
      const step = e.shiftKey ? 10 : 4;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setSplit(splitPct - step);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setSplit(splitPct + step);
      } else if (e.key === "Home") {
        e.preventDefault();
        setSplit(4);
      } else if (e.key === "End") {
        e.preventDefault();
        setSplit(96);
      }
    });
  }

  presetBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      setSplit(Number(btn.getAttribute("data-split")));
    });
  });

  /* ── Accessible Tablists (Selection Follows Focus + Arrow Keys) ── */
  function wireTablist(selector, onSelect) {
    const tabs = Array.from(document.querySelectorAll(selector));
    if (tabs.length === 0) return;

    function activate(target, moveFocus) {
      tabs.forEach((tab) => {
        const active = tab === target;
        tab.setAttribute("aria-selected", String(active));
        tab.tabIndex = active ? 0 : -1;
      });
      if (moveFocus) target.focus();
      onSelect(target);
    }

    tabs.forEach((tab, idx) => {
      tab.tabIndex = tab.getAttribute("aria-selected") === "true" ? 0 : -1;
      tab.addEventListener("click", () => activate(tab, false));
      tab.addEventListener("keydown", (e) => {
        let nextIdx = null;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabs.length - 1;
        if (nextIdx !== null) {
          e.preventDefault();
          activate(tabs[nextIdx], true);
        }
      });
    });
  }

  function updateStudioCaption() {
    const cap = document.getElementById("studio-caption");
    const title = document.getElementById("studio-frame-title");
    if (cap) {
      cap.textContent = t(currentShot === "retouch" ? "captionRetouch" : "captionMask");
    }
    if (title) {
      title.textContent =
        currentShot === "retouch"
          ? "PM-DESKTOP · PORTRAIT RETOUCH · cand_02.png"
          : "PM-DESKTOP · SEMANTIC MASKS · cand_02.png";
    }
  }

  wireTablist('#workspace [role="tab"]', (tab) => {
    currentShot = tab.getAttribute("data-shot") || "retouch";
    const retouchPanel = document.getElementById("panel-retouch");
    const maskPanel = document.getElementById("panel-mask");
    if (retouchPanel) retouchPanel.hidden = currentShot !== "retouch";
    if (maskPanel) maskPanel.hidden = currentShot !== "mask";
    updateStudioCaption();
    renderReleaseLinks();
  });

  wireTablist('#architecture [role="tab"]', (tab) => {
    currentCodeTab = tab.getAttribute("data-code") || "build";
    const buildPanel = document.getElementById("code-panel-build");
    const rustPanel = document.getElementById("code-panel-rust");
    if (buildPanel) buildPanel.hidden = currentCodeTab !== "build";
    if (rustPanel) rustPanel.hidden = currentCodeTab !== "rust";
  });

  /* ── Code Blocks & Clipboard Copy ──────────────────────────── */
  const buildCodeEl = document.getElementById("code-block-build");
  const rustCodeEl = document.getElementById("code-block-rust");
  if (buildCodeEl) buildCodeEl.textContent = codeSnippets.build;
  if (rustCodeEl) rustCodeEl.textContent = codeSnippets.rust;

  function bindCopy(btnEl, getText) {
    if (!btnEl) return;
    let timer = null;
    btnEl.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(getText());
        const label = btnEl.querySelector("span") || btnEl;
        label.textContent = t("copiedBtn");
        announce(t("copiedLive"));
        clearTimeout(timer);
        timer = setTimeout(() => {
          label.textContent = t("copyBtn");
        }, 1600);
      } catch {
        // Clipboard permission unavailable; fail silently
      }
    });
  }

  bindCopy(document.getElementById("copy-code-btn"), () => codeSnippets[currentCodeTab] || "");
  bindCopy(document.getElementById("copy-build-btn"), () => "cargo run --release --locked");

  /* ── Platform Detection & Live Latest GitHub Release Sync ──── */
  function detectPlatform() {
    const ua = navigator.userAgent.toLowerCase();
    if (ua.includes("mac")) return "mac";
    if (ua.includes("win")) return "win";
    return "linux";
  }

  function highlightPlatformCard() {
    const os = detectPlatform();
    const card = document.getElementById(`card-${os}`);
    if (!card) return;
    card.classList.add("is-detected");
    const tag = card.querySelector(".detected-tag");
    if (tag) tag.hidden = false;
  }

  function renderReleaseLinks() {
    if (!latestReleaseAssets) return;
    const { tag, assets } = latestReleaseAssets;
    const labelMap = { linux: "Linux x64", macos: "macOS arm64", windows: "Windows x64" };
    Object.entries(assets).forEach(([key, url]) => {
      const link = document.querySelector(`[data-asset="${key}"]`);
      if (!link || !url) return;
      link.href = url;
      const span = link.querySelector("span") || link;
      const ext = key === "windows" ? ".zip" : ".tar.gz";
      span.textContent = `${labelMap[key]} · ${tag} (${ext})`;
    });
  }

  async function syncLatestRelease() {
    try {
      const res = await fetch(`https://api.github.com/repos/${repo}/releases/latest`, {
        headers: { Accept: "application/vnd.github+json" },
      });
      if (!res.ok) return;
      const data = await res.json();
      const tag = data.tag_name || defaultVersion;
      const navTag = document.getElementById("nav-version-tag");
      if (navTag) navTag.textContent = tag.toUpperCase();

      const assetMap = {
        linux: `PixelMaster-${tag}-linux-x64.tar.gz`,
        macos: `PixelMaster-${tag}-macos-arm64.tar.gz`,
        windows: `PixelMaster-${tag}-windows-x64.zip`,
      };

      const resolved = {};
      Object.entries(assetMap).forEach(([key, filename]) => {
        const found = data.assets?.find((a) => a.name === filename);
        if (found) resolved[key] = found.browser_download_url;
      });
      latestReleaseAssets = { tag, assets: resolved };
      renderReleaseLinks();
    } catch {
      // Offline or rate-limited; keep default Releases URLs
    }
  }

  /* ── Bootstrap ─────────────────────────────────────────────── */
  applyLang(currentLang);
  setSplit(50);
  highlightPlatformCard();
  syncLatestRelease();
})();
