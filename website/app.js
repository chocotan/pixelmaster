(() => {
  const { repo, defaultVersion, i18n, models, codeSnippets } = window.PM_DATA;

  let currentLang = localStorage.getItem("pm_site_lang") || "zh";
  let currentTheme = localStorage.getItem("pm_site_theme") || "dark";
  let currentModelCat = "all";
  let currentShot = "retouch";
  let currentCodeTab = "cli";

  const root = document.documentElement;
  const compareStage = document.getElementById("compare-stage");
  const presetBtns = Array.from(document.querySelectorAll(".chip-btn[data-split]"));

  function t(key) {
    return (i18n[currentLang] && i18n[currentLang][key]) || i18n.zh[key] || "";
  }

  /* ── Theme Toggle ─────────────────────────────────────── */
  function applyTheme(theme) {
    currentTheme = theme;
    localStorage.setItem("pm_site_theme", theme);
    if (theme === "light") {
      root.setAttribute("data-theme", "light");
    } else {
      root.removeAttribute("data-theme");
    }
    const sun = document.getElementById("theme-icon-sun");
    const moon = document.getElementById("theme-icon-moon");
    if (sun && moon) {
      sun.toggleAttribute("hidden", theme === "light");
      moon.toggleAttribute("hidden", theme !== "light");
    }
  }

  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    applyTheme(currentTheme === "dark" ? "light" : "dark");
  });

  /* ── Language Toggle (zh / en) ────────────────────────── */
  function applyLang(lang) {
    currentLang = lang;
    localStorage.setItem("pm_site_lang", lang);
    root.lang = lang === "zh" ? "zh-CN" : "en";
    document.title = t("pageTitle");

    const toggle = document.getElementById("lang-toggle");
    if (toggle) toggle.textContent = lang === "zh" ? "EN" : "中文";

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      const val = t(key);
      if (val) el.textContent = val;
    });

    document.querySelectorAll("[data-tags]").forEach((container) => {
      const key = container.getAttribute("data-tags");
      const list = i18n[currentLang][key] || [];
      container.innerHTML = "";
      list.forEach((label) => {
        const span = document.createElement("span");
        span.className = "tag-pill";
        span.textContent = label;
        container.appendChild(span);
      });
    });

    updateStudioCaption();
    renderModels();
  }

  document.getElementById("lang-toggle")?.addEventListener("click", () => {
    applyLang(currentLang === "zh" ? "en" : "zh");
  });

  /* ── Interactive Before / After Slider ────────────────── */
  let splitPct = 50;
  let dragging = false;

  function setSplit(pct) {
    splitPct = Math.max(2, Math.min(98, pct));
    if (!compareStage) return;
    compareStage.style.setProperty("--split", `${splitPct.toFixed(1)}%`);
    compareStage.setAttribute("aria-valuenow", String(Math.round(splitPct)));
    presetBtns.forEach((btn) => {
      const target = Number(btn.getAttribute("data-split"));
      btn.classList.toggle("active", Math.abs(target - splitPct) < 6);
    });
  }

  function updateFromClientX(clientX) {
    if (!compareStage) return;
    const rect = compareStage.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(pct);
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
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setSplit(splitPct - 5);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setSplit(splitPct + 5);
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

  /* ── Studio Screenshot Tabs ───────────────────────────── */
  function updateStudioCaption() {
    const cap = document.getElementById("studio-caption");
    const title = document.getElementById("studio-frame-title");
    if (cap) {
      cap.textContent = t(currentShot === "retouch" ? "captionRetouch" : "captionMask");
    }
    if (title) {
      title.textContent =
        currentShot === "retouch"
          ? "PixelMaster Studio · AI Portrait Retouch · cand_02.png"
          : "PixelMaster Studio · AI Semantic Masks · cand_02.png";
    }
  }

  document.querySelectorAll(".showcase-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      currentShot = tab.getAttribute("data-shot") || "retouch";
      document.querySelectorAll(".showcase-tab").forEach((btn) => {
        const active = btn === tab;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
      });
      document.getElementById("shot-retouch")?.classList.toggle("active", currentShot === "retouch");
      document.getElementById("shot-mask")?.classList.toggle("active", currentShot === "mask");
      updateStudioCaption();
    });
  });

  /* ── 43-Model Quality Matrix ──────────────────────────── */
  const catNames = {
    zh: { face: "面部", eyes: "眼唇美牙", hair: "美发", body: "身体与手部", cloth: "服装与分割" },
    en: { face: "Face", eyes: "Eyes & Teeth", hair: "Hair", body: "Body & Hands", cloth: "Garment & Parsing" },
  };

  function renderModels() {
    const grid = document.getElementById("model-grid");
    if (!grid) return;
    const labels = i18n[currentLang].gradeLabels;
    const filtered = currentModelCat === "all" ? models : models.filter((m) => m.cat === currentModelCat);
    grid.innerHTML = "";
    filtered.forEach((m) => {
      const card = document.createElement("div");
      card.className = "model-item";

      const left = document.createElement("div");
      const name = document.createElement("span");
      name.className = "model-name";
      name.textContent = currentLang === "zh" ? m.zh : m.en;
      const cat = document.createElement("span");
      cat.className = "model-cat";
      cat.textContent = catNames[currentLang][m.cat] || "";
      left.append(name, cat);

      const badge = document.createElement("span");
      badge.className = `grade-badge ${m.grade}`;
      badge.textContent = labels[m.grade] || m.grade;

      card.append(left, badge);
      grid.appendChild(card);
    });
  }

  document.querySelectorAll("#model-filters .filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentModelCat = btn.getAttribute("data-cat") || "all";
      document.querySelectorAll("#model-filters .filter-pill").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderModels();
    });
  });

  /* ── SDK Code Tabs & Clipboard Copy ───────────────────── */
  function renderCode() {
    const block = document.getElementById("sdk-code-block");
    if (block) block.textContent = codeSnippets[currentCodeTab] || "";
  }

  document.querySelectorAll(".code-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      currentCodeTab = tab.getAttribute("data-lang") || "cli";
      document.querySelectorAll(".code-tab").forEach((b) => b.classList.toggle("active", b === tab));
      renderCode();
    });
  });

  function bindCopy(btnEl, getText) {
    if (!btnEl) return;
    btnEl.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(getText());
        const span = btnEl.querySelector("span") || btnEl;
        const original = t("copyBtn");
        span.textContent = t("copiedBtn");
        setTimeout(() => {
          span.textContent = original;
        }, 1600);
      } catch {
        // Clipboard permission denied in insecure context; ignore gracefully
      }
    });
  }

  bindCopy(document.getElementById("copy-code-btn"), () => codeSnippets[currentCodeTab] || "");
  bindCopy(document.getElementById("copy-hf-btn"), () => "hf download chocotan2026/pixelmaster --local-dir .");

  /* ── OS Detection & Live Latest GitHub Release Sync ───── */
  function detectPlatform() {
    const ua = navigator.userAgent.toLowerCase();
    if (ua.includes("mac")) return "mac";
    if (ua.includes("win")) return "win";
    return "linux";
  }

  function highlightPlatformCard() {
    const os = detectPlatform();
    const card = document.getElementById(`card-${os}`);
    if (card) {
      card.classList.add("recommended");
      const badge = card.querySelector(".rec-badge");
      if (badge) badge.hidden = false;
    }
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
      const heroPill = document.getElementById("hero-version-pill");
      if (navTag) navTag.textContent = tag;
      if (heroPill) heroPill.textContent = tag;

      const assets = Array.isArray(data.assets) ? data.assets : [];
      const findUrl = (predicate) => {
        const hit = assets.find((a) => predicate(a.name.toLowerCase()));
        return hit ? hit.browser_download_url : null;
      };

      const map = {
        "linux-appimage": findUrl((n) => n.endsWith(".appimage")),
        "linux-deb": findUrl((n) => n.endsWith(".deb")),
        "linux-cli": findUrl((n) => n.includes("cli") && n.includes("linux")),
        "mac-arm64": findUrl((n) => n.includes("macos-arm64") && n.endsWith(".dmg")),
        "mac-x64": findUrl((n) => n.includes("macos-x64") && n.endsWith(".dmg")),
        "mac-cli": findUrl((n) => n.includes("cli") && n.includes("macos")),
        "win-exe": findUrl((n) => n.includes("windows") && n.endsWith(".exe")),
        "win-zip": findUrl((n) => !n.includes("cli") && n.includes("windows") && n.endsWith(".zip")),
        "win-cli": findUrl((n) => n.includes("cli") && n.includes("windows")),
      };

      Object.entries(map).forEach(([key, url]) => {
        if (!url) return;
        const a = document.querySelector(`a[data-asset="${key}"]`);
        if (a) a.href = url;
      });
    } catch {
      // Offline or GitHub API rate-limited: fallback static v0.1.2 URLs already in HTML
    }
  }

  /* ── Scroll Reveal Observer ───────────────────────────── */
  function initReveal() {
    const items = document.querySelectorAll(".reveal");
    if (!("IntersectionObserver" in window)) {
      items.forEach((el) => el.classList.add("visible"));
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("visible");
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );
    items.forEach((el) => io.observe(el));
  }

  /* ── Bootstrap ────────────────────────────────────────── */
  applyTheme(currentTheme);
  applyLang(currentLang);
  renderCode();
  setSplit(50);
  highlightPlatformCard();
  initReveal();
  syncLatestRelease();
})();
