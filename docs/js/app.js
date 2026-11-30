/* AlgoLab front-end: router, catalog UI, code editor, Pyodide runner. No build step, no dependencies. */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const ms = (n, cls = "") => `<span class="ms ${cls}" aria-hidden="true">${n}</span>`;

  let DATA = null, CATS = {}, ALGOS = {}, ORDER = [];
  const state = { runId: 0, running: false, worker: null, ready: false, loading: false, cur: null };

  /* ---------------- Progress tracking ---------------- */
  const PROGRESS_KEY = "algolab-completed";
  const getCompleted = () => {
    try { return new Set(JSON.parse(localStorage.getItem(PROGRESS_KEY) || "[]")); }
    catch { return new Set(); }
  };
  const toggleCompleted = (id) => {
    const set = getCompleted();
    set.has(id) ? set.delete(id) : set.add(id);
    localStorage.setItem(PROGRESS_KEY, JSON.stringify([...set]));
    return set.has(id);
  };
  const isCompleted = (id) => getCompleted().has(id);

  /* ---------------- Boot ---------------- */
  fetch("catalog.json")
    .then((r) => r.json())
    .then((d) => {
      DATA = d;
      d.categories.forEach((c) => (CATS[c.id] = c));
      d.algorithms.forEach((a) => (ALGOS[a.id] = a));
      ORDER = d.categories.flatMap((c) => d.algorithms.filter((a) => a.category === c.id));
      buildDrawer();
      window.addEventListener("hashchange", route);
      route();
    })
    .catch(() => ($("#main").innerHTML = `<div class="placeholder">${ms("cloud_off")}<b>Could not load the algorithm catalog.</b>Run <code>python3 build.py</code> and reload.</div>`));

  /* ---------------- Theme, menu, snackbar ---------------- */
  const themeBtn = $("#themeBtn");
  const syncThemeIcon = () => ($("span", themeBtn).textContent = document.documentElement.dataset.theme === "dark" ? "light_mode" : "dark_mode");
  syncThemeIcon();
  themeBtn.onclick = () => {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    localStorage.setItem("algolab-theme", t);
    syncThemeIcon();
  };
  const closeNav = () => document.body.classList.remove("nav-open");
  $("#menuBtn").onclick = () => document.body.classList.toggle("nav-open");
  $("#scrim").onclick = closeNav;
  let snackT;
  function snack(msg) {
    const s = $("#snack");
    s.textContent = msg;
    s.classList.add("show");
    clearTimeout(snackT);
    snackT = setTimeout(() => s.classList.remove("show"), 2200);
  }

  /* ---------------- Drawer ---------------- */
  function buildDrawer() {
    const d = $("#drawer");
    d.innerHTML =
      `<a class="navitem" data-nav="home" href="#/">${ms("home")}Home</a>` +
      `<a class="navitem" data-nav="roadmap" href="#/roadmap">${ms("map")}Roadmap<span class="n pill">New</span></a>` +
      `<a class="navitem" data-nav="arena" href="#/arena">${ms("swords")}Arena Battle<span class="n pill">VS</span></a>` +
      `<h6>Topics</h6>` +
      DATA.categories
        .map(
          (c) => `<div data-cat="${c.id}"><a class="navitem" href="#/c/${c.id}" style="--c:${c.color}">${ms(c.icon)}${esc(c.title)}<span class="n">${c.count}</span></a>
        <div class="navsub" hidden>${DATA.algorithms.filter((a) => a.category === c.id).map((a) => `<a href="#/a/${a.id}" data-id="${a.id}">${esc(a.title)}</a>`).join("")}</div></div>`
        )
        .join("");
  }
  function markNav(special, catId, algoId) {
    $("#drawer [data-nav=home]").classList.toggle("active", special === "home");
    $("#drawer [data-nav=roadmap]").classList.toggle("active", special === "roadmap");
    const ar = $("#drawer [data-nav=arena]");
    if (ar) ar.classList.toggle("active", special === "arena");
    document.querySelectorAll("#drawer [data-cat]").forEach((el) => {
      const on = el.dataset.cat === catId;
      $(".navitem", el).classList.toggle("active", on && !algoId);
      $(".navsub", el).hidden = !on;
      el.querySelectorAll(".navsub a").forEach((a) => a.classList.toggle("active", a.dataset.id === algoId));
    });
    const act = $("#drawer .navsub a.active") || $("#drawer .navitem.active");
    if (act) act.scrollIntoView({ block: "nearest" });
  }

  /* ---------------- Router ---------------- */
  function route() {
    stopIfRunning(true);
    closeNav();
    const full = location.hash.replace(/^#\/?/, "");
    const [pathPart, queryPart] = full.split("?");
    const params = new URLSearchParams(queryPart || "");
    const h = pathPart;
    const m = $("#main");
    let view;
    if (h === "roadmap") view = roadmapView();
    else if (h === "arena") view = arenaView();
    else if (h.startsWith("a/") && ALGOS[h.slice(2)]) view = algoView(ALGOS[h.slice(2)], params.get("c"));
    else if (h.startsWith("c/") && CATS[h.slice(2)]) view = catView(CATS[h.slice(2)]);
    else view = homeView();
    document.title = view.title;
    m.innerHTML = view.html + footer();
    view.after && view.after();
    markNav(view.special, view.cat, view.algo);
    window.scrollTo(0, 0);
    m.focus({ preventScroll: true });
  }
  const footer = () => `<div class="footer"><span>AlgoLab: an open learning lab for algorithms.</span><span>Python runs privately in your browser via WebAssembly (Pyodide). Nothing you type is uploaded.</span></div>`;

  /* ---------------- Home ---------------- */
  function heroArt() {
    let s = 7;
    const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
    const cols = ["#1a73e8", "#ea4335", "#fbbc04", "#34a853", "#d01884"];
    const centers = [[120, 110], [300, 90], [200, 230], [330, 250], [90, 260]];
    let dots = "";
    centers.forEach((c, i) => { for (let k = 0; k < 30; k++) { const a = r() * 6.283, d = Math.sqrt(r()) * 48; dots += `<circle cx="${(c[0] + Math.cos(a) * d).toFixed(1)}" cy="${(c[1] + Math.sin(a) * d).toFixed(1)}" r="${(3 + r() * 2).toFixed(1)}" fill="${cols[i]}" opacity=".85"/>`; } });
    const curve = "M20 330 C 90 320, 120 250, 190 200 S 320 120, 400 70";
    return `<svg class="hero-art" viewBox="0 0 420 340" role="img" aria-label="Decorative scatter plot of data clusters with a fitted curve"><defs><pattern id="g" width="28" height="28" patternUnits="userSpaceOnUse"><path d="M28 0H0V28" fill="none" stroke="currentColor" stroke-opacity=".08"/></pattern></defs>
      <rect width="420" height="340" fill="url(#g)" style="color:var(--text)"/><path d="${curve}" fill="none" stroke="var(--text)" stroke-opacity=".35" stroke-width="3" stroke-dasharray="2 8" stroke-linecap="round"/>${dots}
      ${centers.map((c, i) => `<circle cx="${c[0]}" cy="${c[1]}" r="56" fill="none" stroke="${cols[i]}" stroke-width="2" stroke-dasharray="5 6" opacity=".7"/>`).join("")}</svg>`;
  }
  function homeView() {
    const nAlg = DATA.algorithms.length;
    const feats = ORDER.filter((a) => ["genai/tiny_gpt", "foundations/numpy_essentials", "clustering/hierarchical", "ensemble/adaboost", "deep/cnn", "ai/minimax_alphabeta"].includes(a.id));
    return {
      title: "AlgoLab: learn algorithms by running them", special: "home",
      html: `<section class="hero"><div>
          <h1>See every algorithm <em>work</em>.</h1>
          <p class="lead">From NumPy basics to Tiny GPT, minimax search and random forests. Read the idea, tweak the code, press <b>Run</b>, and watch the plots appear right in your browser.</p>
          <div class="hero-actions"><a class="btn filled" href="#/roadmap">${ms("map")}Data science roadmap</a><a class="btn" href="#/c/genai">${ms("auto_awesome")}Try GenAI</a><button class="btn" id="homeSearch">${ms("search")}Search ${nAlg} algorithms</button></div>
        </div>${heroArt()}</section>
        <div class="stats"><div class="stat"><b>${nAlg}</b><span>runnable algorithms</span></div><div class="stat"><b>${DATA.categories.length}</b><span>topic areas</span></div>
        <div class="stat"><b>10-stage</b><span>curated roadmap</span></div><div class="stat"><b>100%</b><span>runs in your browser</span></div></div>
        <div class="section-title"><h2>Explore by topic</h2><span>Pick an area, then a technique</span></div>
        <div class="grid">${DATA.categories.map(catCard).join("")}</div>
        <div class="section-title"><h2>Good places to start</h2><span>Hand-picked, visual and interactive</span></div>
        <div class="grid">${feats.map(algoCard).join("")}</div>`,
      after() { $("#homeSearch").onclick = openPalette; },
    };
  }
  const catCard = (c) => `<a class="card" href="#/c/${c.id}" style="--c:${c.color}"><div class="tile">${ms(c.icon, "")}</div><span class="count">${c.count}</span><h3>${esc(c.title)}</h3><p>${esc(c.blurb)}</p></a>`;
  const algoCard = (a) => {
    const c = CATS[a.category];
    const done = isCompleted(a.id);
    return `<a class="card algo ${done ? "done" : ""}" href="#/a/${a.id}" style="--c:${c.color}" data-level="${a.level}" data-family="${esc(a.family)}">
      <div class="meta"><span class="chip lvl-${a.level}">${a.level}</span><span>${esc(a.family)}</span>${done ? `<span class="chip done-chip">${ms("check", "sm")} Completed</span>` : ""}</div>
      <h3>${esc(a.title)}</h3><p>${esc(a.summary)}</p></a>`;
  };

  /* ---------------- Category ---------------- */
  function catView(c) {
    const list = DATA.algorithms.filter((a) => a.category === c.id);
    const fams = [...new Set(list.map((a) => a.family))];
    const levels = ["Beginner", "Intermediate", "Advanced"].filter((l) => list.some((a) => a.level === l));
    return {
      title: `${c.title} · AlgoLab`, cat: c.id,
      html: `<div class="crumbs"><a href="#/">Home</a>${ms("chevron_right")}<span>${esc(c.title)}</span></div>
        <div class="page-head" style="--c:${c.color}"><div class="tile">${ms(c.icon)}</div><div><h1>${esc(c.title)}</h1><p>${esc(c.blurb)}</p></div></div>
        <div class="section-title"><h2>${list.length} algorithms</h2><span id="shown"></span></div>
        <div class="filters" id="filters">${fams.length > 1 ? `<button class="chip" aria-pressed="true" data-k="family" data-v="">All families</button>` + fams.map((f) => `<button class="chip" aria-pressed="false" data-k="family" data-v="${esc(f)}">${esc(f)}</button>`).join("") : ""}
          ${fams.length > 1 && levels.length > 1 ? '<span class="sep"></span>' : ""}
          ${levels.length > 1 ? `<button class="chip" aria-pressed="true" data-k="level" data-v="">Any level</button>` + levels.map((l) => `<button class="chip" aria-pressed="false" data-k="level" data-v="${l}">${l}</button>`).join("") : ""}</div>
        <div class="grid" id="algoGrid" style="margin-top:14px">${list.map(algoCard).join("")}</div>`,
      after() {
        const sel = { family: "", level: "" };
        const apply = () => {
          let n = 0;
          document.querySelectorAll("#algoGrid .card").forEach((el) => {
            const ok = (!sel.family || el.dataset.family === sel.family) && (!sel.level || el.dataset.level === sel.level);
            el.hidden = !ok; n += ok;
          });
          $("#shown").textContent = n === list.length ? "" : `showing ${n}`;
        };
        $("#filters").onclick = (e) => {
          const b = e.target.closest("button"); if (!b) return;
          sel[b.dataset.k] = b.dataset.v;
          document.querySelectorAll(`#filters [data-k=${b.dataset.k}]`).forEach((x) => x.setAttribute("aria-pressed", x === b));
          apply();
        };
      },
    };
  }

  /* ---------------- Roadmap ---------------- */
  function roadmapView() {
    const comp = getCompleted();
    const stages = DATA.roadmap || [];
    const total = stages.reduce((n, s) => n + s.algos.length, 0);
    const doneTotal = stages.reduce((n, s) => n + s.algos.filter((id) => comp.has(id)).length, 0);
    const pct = total ? Math.round((doneTotal / total) * 100) : 0;

    const stageHtml = stages
      .map((st, i) => {
        const stAlgos = st.algos.map((id) => ALGOS[id]).filter(Boolean);
        const stDone = stAlgos.filter((a) => comp.has(a.id)).length;
        const stPct = stAlgos.length ? Math.round((stDone / stAlgos.length) * 100) : 0;
        return `<div class="rm-stage ${stPct === 100 ? "complete" : ""}" id="${st.id}">
          <div class="rm-marker"><div class="rm-num">${i + 1}</div><div class="rm-line"></div></div>
          <div class="rm-body">
            <div class="rm-head">
              <div>
                <span class="rm-weeks">${esc(st.weeks)}</span>
                <h3>${esc(st.title)}</h3>
                <p class="rm-goal">${esc(st.goal)}</p>
              </div>
              <div class="rm-stage-prog">
                <span class="rm-prog-label">${stDone} / ${stAlgos.length}</span>
                <div class="rm-prog-bar"><div style="width:${stPct}%"></div></div>
              </div>
            </div>
            <div class="rm-list">
              ${stAlgos
                .map((a) => {
                  const c = CATS[a.category];
                  const d = comp.has(a.id);
                  return `<div class="rm-item ${d ? "done" : ""}" style="--c:${c.color}">
                    <button class="rm-check" data-id="${a.id}" title="${d ? "Mark incomplete" : "Mark completed"}" aria-label="${d ? "Completed" : "Incomplete"}">
                      ${ms(d ? "check_circle" : "radio_button_unchecked")}
                    </button>
                    <a class="rm-link" href="#/a/${a.id}">
                      <div class="rm-item-title">${esc(a.title)}</div>
                      <div class="rm-item-meta"><span class="chip lvl-${a.level}">${a.level}</span><span>${esc(c.title)}</span></div>
                    </a>
                  </div>`;
                })
                .join("")}
            </div>
          </div>
        </div>`;
      })
      .join("");

    return {
      title: "Data Science Roadmap · AlgoLab", special: "roadmap",
      html: `<div class="crumbs"><a href="#/">Home</a>${ms("chevron_right")}<span>Roadmap</span></div>
        <div class="page-head" style="--c:#00796b"><div class="tile">${ms("map")}</div><div><h1>Full Data Science & ML Roadmap</h1><p>A step-by-step path from Python tools and math foundations through classic ML, deep learning, Generative AI and agents. Every single milestone has working, editable code.</p></div></div>
        <div class="rm-summary">
          <div class="rm-summary-bar">
            <div><b>Your progress:</b> ${doneTotal} of ${total} topics completed (${pct}%)</div>
            <div class="rm-prog-bar lg"><div style="width:${pct}%"></div></div>
          </div>
          <button class="btn" id="rmResetProgress" title="Reset your progress">${ms("restart_alt")}Reset progress</button>
        </div>
        <div class="rm-timeline">${stageHtml}</div>`,
      after() {
        document.querySelectorAll(".rm-check").forEach((btn) => {
          btn.onclick = (e) => {
            e.preventDefault();
            const id = btn.dataset.id;
            const nowDone = toggleCompleted(id);
            snack(nowDone ? "Marked as completed" : "Marked as incomplete");
            route();
          };
        });
        const rbtn = $("#rmResetProgress");
        if (rbtn) {
          rbtn.onclick = () => {
            if (confirm("Reset all tracked progress on this device?")) {
              localStorage.removeItem(PROGRESS_KEY);
              snack("Progress reset");
              route();
            }
          };
        }
      },
    };
  }

  /* ---------------- Syntax highlighting ---------------- */
  const KW = new Set("and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(" "));
  const CONST = new Set(["True", "False", "None"]);
  const BI = new Set("abs all any bool dict dir enumerate filter float int isinstance len list map max min next open print range reversed round set sorted str sum super tuple type zip".split(" "));
  const TOK = /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|[rbfRBF]{0,2}"(?:\\.|[^"\\\n])*"|[rbfRBF]{0,2}'(?:\\.|[^'\\\n])*')|(\b\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?\b|\B\.\d+\b)|([A-Za-z_]\w*)/g;
  function highlight(src) {
    let out = "", last = 0, m, prev = "";
    TOK.lastIndex = 0;
    while ((m = TOK.exec(src))) {
      out += esc(src.slice(last, m.index));
      const t = m[0];
      if (m[1]) out += `<span class="t-com">${esc(t)}</span>`;
      else if (m[2]) out += `<span class="t-str">${esc(t)}</span>`;
      else if (m[3]) out += `<span class="t-num">${esc(t)}</span>`;
      else if (prev === "def" || prev === "class") out += `<span class="t-def">${esc(t)}</span>`;
      else if (KW.has(t) || CONST.has(t)) out += `<span class="t-kw">${esc(t)}</span>`;
      else if (BI.has(t)) out += `<span class="t-bi">${esc(t)}</span>`;
      else if (src[TOK.lastIndex] === "(") out += `<span class="t-fn">${esc(t)}</span>`;
      else out += esc(t);
      if (m[4]) prev = t; else if (!/^\s*$/.test(t)) prev = "";
      last = TOK.lastIndex;
    }
    return out + esc(src.slice(last));
  }

  /* ---------------- Algorithm page ---------------- */
  function algoView(a, customCodeB64) {
    const c = CATS[a.category], idx = ORDER.indexOf(a), prev = ORDER[idx - 1], next = ORDER[idx + 1];
    const li = (arr) => arr.map((x) => `<li>${esc(x)}</li>`).join("");
    const done = isCompleted(a.id);
    const hasDraw = ["classification", "clustering", "regression", "anomaly", "dimred"].includes(a.category);
    return {
      title: `${a.title} · AlgoLab`, cat: a.category, algo: a.id,
      html: `<div class="crumbs"><a href="#/">Home</a>${ms("chevron_right")}<a href="#/c/${c.id}">${esc(c.title)}</a>${ms("chevron_right")}<span>${esc(a.title)}</span></div>
        <div class="page-head" style="--c:${c.color}"><div class="tile">${ms(c.icon)}</div><div>
          <div class="page-head-top">
            <h1>${esc(a.title)}</h1>
            <div class="page-head-actions">
              ${a.docs_url ? `<a class="btn doc-btn" href="${a.docs_url}" target="_blank" rel="noopener noreferrer" title="View official reference documentation">${ms("open_in_new")}<span>Docs</span></a>` : ""}
              ${hasDraw ? `<button class="btn" id="openDrawBtn" title="Draw custom 2D dataset points">${ms("gesture")}<span>Draw Data</span></button>` : ""}
              <button class="btn mark-btn ${done ? "done" : ""}" id="markDoneBtn">${ms(done ? "check_circle" : "radio_button_unchecked")}<span>${done ? "Completed" : "Mark completed"}</span></button>
            </div>
          </div>
          <p>${esc(a.summary)}</p>
          <div class="tags"><span class="chip lvl-${a.level}">${a.level}</span><span class="chip">${esc(a.family)}</span>${a.tags.map((t) => `<span class="chip">${esc(t)}</span>`).join("")}</div></div></div>
        <section class="concept" aria-label="Concept">
          <div class="panel pad"><h4>${ms("lightbulb")}The idea</h4><p>${esc(a.idea)}</p>${a.complexity ? `<div class="cx">Complexity: <code>${esc(a.complexity)}</code></div>` : ""}</div>
          <div class="panel pad pros"><h4>${ms("thumb_up")}Strengths</h4><ul>${li(a.pros) || "<li>See the code and plots below.</li>"}</ul></div>
          <div class="panel pad cons"><h4>${ms("thumb_down")}Limitations</h4><ul>${li(a.cons) || "<li>None listed.</li>"}</ul></div>
        </section>
        <section class="workspace" aria-label="Code and output">
          <div class="panel">
            <div class="panel-bar">
              <div class="title">${ms("code")}Python <span class="mod" id="mod" hidden>edited</span></div>
              <button class="tbtn" id="resetBtn" title="Restore original code">${ms("restart_alt")}<span>Reset</span></button>
              <button class="tbtn" id="shareBtn" title="Copy shareable link">${ms("share")}<span>Share</span></button>
              <button class="tbtn" id="ipynbBtn" title="Export as Jupyter Notebook">${ms("menu_book")}<span>Notebook</span></button>
              <button class="tbtn" id="copyBtn" title="Copy code">${ms("content_copy")}<span>Copy</span></button>
              <button class="tbtn" id="dlBtn" title="Download .py">${ms("download")}</button>
              <button class="runbtn" id="runBtn" title="Run (Ctrl/Cmd + Enter)">${ms("play_arrow")}<span>Run</span></button>
            </div>
            <div id="paramBar" class="param-bar" hidden></div>
            <div class="editor-scroll" id="editorScroll"><div class="gutter" id="gutter"></div><div class="code-wrap"><pre id="hl" aria-hidden="true"></pre><textarea id="ta" spellcheck="false" autocapitalize="off" autocomplete="off" aria-label="Python code editor"></textarea></div></div>
          </div>
          <div class="panel out">
            <div class="panel-bar">
              <div class="title">${ms("monitoring")}Output <span id="time" style="color:var(--muted);font-weight:400"></span></div>
              <button class="tbtn" id="clrBtn" title="Clear output">${ms("delete_sweep")}<span>Clear</span></button>
            </div>
            <div class="out-body" id="out"><div class="placeholder">${ms("play_circle")}<b>Press Run to see it work</b><span>The first run downloads Python (about 30 MB, then cached).<br>Edit the code freely, it runs in your browser.</span></div></div>
          </div>
        </section>
        <nav class="pager" aria-label="More algorithms">${prev ? `<a href="#/a/${prev.id}"><small>← Previous</small><span>${esc(prev.title)}</span></a>` : "<span></span>"}${next ? `<a class="next" href="#/a/${next.id}"><small>Next →</small><span>${esc(next.title)}</span></a>` : ""}</nav>`,
      after: () => wireEditor(a, customCodeB64),
    };
  }

  function wireEditor(a, customCodeB64) {
    const ta = $("#ta"), hl = $("#hl"), gut = $("#gutter"), key = "algolab-code:" + a.id;
    let initialCode = a.code;
    if (customCodeB64) {
      try { initialCode = decodeURIComponent(atob(customCodeB64)); } catch (e) {}
    } else {
      const saved = localStorage.getItem(key);
      if (saved != null) initialCode = saved;
    }
    ta.value = initialCode;

    const render = () => {
      hl.innerHTML = highlight(ta.value) + "\n";
      gut.textContent = Array.from({ length: ta.value.split("\n").length }, (_, i) => i + 1).join("\n");
      const edited = ta.value !== a.code;
      $("#mod").hidden = !edited;
      edited ? localStorage.setItem(key, ta.value) : localStorage.removeItem(key);
      syncParamBarValues();
    };

    let debounceTimer = null;
    const triggerAutoRun = () => {
      const auto = $("#paramAutoRun");
      if (auto && auto.checked) {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => { if (!state.running) run(a); }, 400);
      }
    };

    /* Hyperparameter Sliders */
    const PARAM_SPECS = [
      { key: "centers", name: "Clusters (centers)", min: 2, max: 8, step: 1, rx: /(\bcenters\s*=\s*)(\d+)/ },
      { key: "cluster_std", name: "Cluster Std", min: 0.2, max: 3.0, step: 0.1, rx: /(\bcluster_std\s*=\s*)([0-9.]+)/ },
      { key: "noise", name: "Noise", min: 0.0, max: 1.0, step: 0.05, rx: /([a-zA-Z0-9_]*noise\s*=\s*)([0-9.]+)/ },
      { key: "k", name: "k (Neighbors/Clusters)", min: 1, max: 30, step: 1, rx: /(\b(?:k|n_clusters|n_neighbors)\s*=\s*)(\d+)/ },
      { key: "lr", name: "Learning Rate", min: 0.01, max: 2.0, step: 0.05, rx: /(\b(?:lr|learning_rate)\s*=\s*)([0-9.]+)/ },
      { key: "gamma", name: "Gamma", min: 0.001, max: 2.0, step: 0.05, rx: /(\bgamma\s*=\s*)([0-9.]+)/ },
      { key: "C", name: "C (Reg)", min: 0.1, max: 20.0, step: 0.5, rx: /(\bC\s*=\s*)([0-9.]+)/ },
      { key: "n_estimators", name: "Estimators", min: 5, max: 100, step: 5, rx: /(\bn_estimators\s*=\s*)(\d+)/ },
      { key: "max_depth", name: "Max Depth", min: 1, max: 15, step: 1, rx: /(\bmax_depth\s*=\s*)(\d+)/ },
      { key: "eps", name: "Eps", min: 0.05, max: 1.5, step: 0.05, rx: /(\beps\s*=\s*)([0-9.]+)/ },
      { key: "epochs", name: "Epochs", min: 10, max: 800, step: 20, rx: /(\b(?:epochs|max_iter)\s*=\s*)(\d+)/ },
      { key: "temperature", name: "Temperature", min: 0.1, max: 2.0, step: 0.1, rx: /(\b(?:temp|temperature)\s*=\s*)([0-9.]+)/ },
      { key: "r", name: "Rank (r)", min: 1, max: 16, step: 1, rx: /(\b(?:r|rank)\s*=\s*)(\d+)/ },
      { key: "nprobe", name: "IVF nprobe", min: 1, max: 32, step: 1, rx: /(\bnprobe\s*=\s*)(\d+)/ },
    ];

    let activeParams = [];
    function buildParamBar() {
      const pbar = $("#paramBar");
      if (!pbar) return;
      activeParams = PARAM_SPECS.filter((p) => p.rx.test(ta.value)).slice(0, 4);
      if (!activeParams.length) { pbar.hidden = true; return; }
      pbar.hidden = false;
      let html = `<span class="param-bar-title">${ms("tune")}Live Tweaker:</span>`;
      activeParams.forEach((p) => {
        const m = ta.value.match(p.rx);
        const val = m ? parseFloat(m[2]) : p.min;
        html += `<div class="param-group">
          <span class="param-lbl">${p.name}:</span>
          <input type="range" class="param-slider" data-key="${p.key}" min="${p.min}" max="${p.max}" step="${p.step}" value="${val}">
          <span class="param-val" id="pval_${p.key}">${val}</span>
        </div>`;
      });
      html += `<label class="param-autorun"><input type="checkbox" id="paramAutoRun" checked> Auto-run on tweak</label>`;
      pbar.innerHTML = html;

      pbar.querySelectorAll(".param-slider").forEach((sl) => {
        sl.addEventListener("input", (e) => {
          const k_ = e.target.dataset.key;
          const v_ = parseFloat(e.target.value);
          $(`#pval_${k_}`).textContent = v_;
          const spec = PARAM_SPECS.find((s) => s.key === k_);
          if (spec) {
            ta.value = ta.value.replace(spec.rx, `$1${v_}`);
            render();
            triggerAutoRun();
          }
        });
      });
    }

    function syncParamBarValues() {
      activeParams.forEach((p) => {
        const m = ta.value.match(p.rx);
        if (m) {
          const val = parseFloat(m[2]);
          const sl = $(`#paramBar input[data-key="${p.key}"]`);
          if (sl && parseFloat(sl.value) !== val) {
            sl.value = val;
            const pv = $(`#pval_${p.key}`);
            if (pv) pv.textContent = val;
          }
        }
      });
    }

    render();
    buildParamBar();

    ta.addEventListener("input", () => { render(); buildParamBar(); });
    ta.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); run(a); return; }
      const s = ta.selectionStart, en = ta.selectionEnd, v = ta.value;
      const set = (val, a1, a2) => { ta.value = val; ta.setSelectionRange(a1, a2 ?? a1); render(); };
      if (e.key === "Tab") {
        e.preventDefault();
        const ls = v.lastIndexOf("\n", s - 1) + 1;
        if (s === en || !v.slice(s, en).includes("\n")) {
          if (e.shiftKey) { if (v.startsWith("    ", ls)) set(v.slice(0, ls) + v.slice(ls + 4), Math.max(ls, s - 4)); }
          else set(v.slice(0, s) + "    " + v.slice(en), s + 4);
        } else {
          const blk = v.slice(ls, en), out = e.shiftKey ? blk.replace(/^ {1,4}/gm, "") : blk.replace(/^/gm, "    ");
          set(v.slice(0, ls) + out + v.slice(en), ls, ls + out.length);
        }
      } else if (e.key === "Enter") {
        e.preventDefault();
        const ls = v.lastIndexOf("\n", s - 1) + 1, indent = (v.slice(ls, s).match(/^ */) || [""])[0] + (/:\s*$/.test(v.slice(ls, s)) ? "    " : "");
        set(v.slice(0, s) + "\n" + indent + v.slice(en), s + 1 + indent.length);
      } else if (e.key === "/" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        const ls = v.lastIndexOf("\n", s - 1) + 1, le = v.indexOf("\n", en) < 0 ? v.length : v.indexOf("\n", en);
        const lines = v.slice(ls, le).split("\n"), all = lines.every((l) => /^\s*#/.test(l) || !l.trim());
        const out = lines.map((l) => (all ? l.replace(/^(\s*)# ?/, "$1") : l.trim() ? l.replace(/^(\s*)/, "$1# ") : l)).join("\n");
        set(v.slice(0, ls) + out + v.slice(le), ls, ls + out.length);
      }
    });

    $("#runBtn").onclick = () => (state.running ? stopIfRunning() : run(a));
    $("#resetBtn").onclick = () => { ta.value = a.code; render(); buildParamBar(); snack("Original code restored"); };
    $("#copyBtn").onclick = () => navigator.clipboard.writeText(ta.value).then(() => snack("Code copied"), () => snack("Copy failed"));
    $("#dlBtn").onclick = () => {
      const l = document.createElement("a");
      l.href = URL.createObjectURL(new Blob([ta.value], { type: "text/x-python" }));
      l.download = a.id.replace("/", "_") + ".py"; l.click(); URL.revokeObjectURL(l.href);
    };
    $("#shareBtn").onclick = () => {
      const b64 = btoa(encodeURIComponent(ta.value));
      const url = `${location.origin}${location.pathname}#/a/${a.id}?c=${b64}`;
      navigator.clipboard.writeText(url).then(() => snack("Shareable link copied to clipboard!"), () => snack("Copy failed"));
    };
    $("#ipynbBtn").onclick = () => exportIpynb(a, ta.value);
    $("#clrBtn").onclick = () => { if (!state.running) { $("#out").innerHTML = ""; $("#time").textContent = ""; } };

    const mbtn = $("#markDoneBtn");
    if (mbtn) {
      mbtn.onclick = () => {
        const d = toggleCompleted(a.id);
        mbtn.classList.toggle("done", d);
        mbtn.innerHTML = `${ms(d ? "check_circle" : "radio_button_unchecked")}<span>${d ? "Completed" : "Mark completed"}</span>`;
        snack(d ? "Marked as completed" : "Marked as incomplete");
      };
    }

    const drawBtn = $("#openDrawBtn");
    if (drawBtn) {
      drawBtn.onclick = () => openDrawModal(a, (injectedCode) => {
        ta.value = injectedCode;
        render();
        buildParamBar();
      });
    }

    state.cur = a;
  }

  /* ---------------- Jupyter Notebook (.ipynb) Exporter ---------------- */
  function exportIpynb(a, code) {
    const nb = {
      cells: [
        {
          cell_type: "markdown",
          metadata: {},
          source: [
            `# ${a.title}\n\n`,
            `**Category:** ${a.category} | **Family:** ${a.family} | **Level:** ${a.level}\n\n`,
            `### Summary\n${a.summary}\n\n`,
            `### The Idea\n${a.idea}\n\n`,
            a.complexity ? `**Complexity:** \`${a.complexity}\`\n\n` : "",
            `---\n\n`,
            `*Exported from [AlgoLab](https://pragyangupta18.github.io/Algorithms/#/a/${a.id}) | [Official Documentation](${a.docs_url})*`,
          ],
        },
        {
          cell_type: "code",
          execution_count: null,
          metadata: {},
          outputs: [],
          source: [
            "# Setup plotting style\n",
            "%matplotlib inline\n",
            "import matplotlib.pyplot as plt\n",
            "import numpy as np\n",
            "plt.rcParams.update({'figure.figsize': (8, 4.8), 'figure.dpi': 110})\n",
          ],
        },
        {
          cell_type: "code",
          execution_count: null,
          metadata: {},
          outputs: [],
          source: code.split("\n").map((line, i, arr) => (i < arr.length - 1 ? line + "\n" : line)),
        },
      ],
      metadata: {
        language_info: { name: "python", version: "3.11" },
        kernelspec: { display_name: "Python 3", language: "python", name: "python3" },
      },
      nbformat: 4,
      nbformat_minor: 4,
    };
    const l = document.createElement("a");
    l.href = URL.createObjectURL(new Blob([JSON.stringify(nb, null, 2)], { type: "application/x-ipynb+json" }));
    l.download = a.id.replace("/", "_") + ".ipynb";
    l.click();
    URL.revokeObjectURL(l.href);
    snack("Jupyter Notebook downloaded (.ipynb)");
  }

  /* ---------------- 2D Dataset Drawing Canvas ---------------- */
  let drawState = { points: [], currentClass: 0, canvas: null, ctx: null, isDrawing: false };

  function initDrawCanvas() {
    const cvs = $("#paintCanvas");
    if (!cvs) return;
    drawState.canvas = cvs;
    drawState.ctx = cvs.getContext("2d");

    const addPoint = (evt) => {
      const rect = cvs.getBoundingClientRect();
      const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
      const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
      const px = clientX - rect.left;
      const py = clientY - rect.top;
      // map to [-2.5, 2.5]
      const nx = ((px / cvs.width) * 5.0 - 2.5).toFixed(3);
      const ny = (-((py / cvs.height) * 5.0 - 2.5)).toFixed(3);
      drawState.points.push({ x: parseFloat(nx), y: parseFloat(ny), c: drawState.currentClass, px, py });
      drawPoints();
    };

    cvs.onmousedown = (e) => { drawState.isDrawing = true; addPoint(e); };
    window.addEventListener("mousemove", (e) => { if (drawState.isDrawing) addPoint(e); });
    window.addEventListener("mouseup", () => { drawState.isDrawing = false; });

    cvs.ontouchstart = (e) => { drawState.isDrawing = true; addPoint(e); e.preventDefault(); };
    cvs.ontouchmove = (e) => { if (drawState.isDrawing) addPoint(e); e.preventDefault(); };
    cvs.ontouchend = () => { drawState.isDrawing = false; };

    // Class selection
    [0, 1, 2].forEach((k) => {
      const btn = $(`#drawClass${k}`);
      if (btn) {
        btn.onclick = () => {
          drawState.currentClass = k;
          $("#drawModal .tool-group button[data-class]").forEach((b) => b.classList.toggle("active", parseInt(b.dataset.class) === k));
        };
      }
    });

    $("#clearDrawBtn").onclick = () => { drawState.points = []; drawPoints(); };
    $("#presetMoons").onclick = () => loadPresetMoons();
    $("#presetCircles").onclick = () => loadPresetCircles();
    $("#presetBlobs").onclick = () => loadPresetBlobs();
    $("#presetSpirals").onclick = () => loadPresetSpirals();
    $("#presetOutliers").onclick = () => loadPresetOutliers();
    $("#closeDrawBtn").onclick = () => { $("#drawModal").hidden = true; };
    $("#cancelDrawBtn").onclick = () => { $("#drawModal").hidden = true; };
  }

  function drawPoints() {
    const { canvas: cvs, ctx, points } = drawState;
    if (!ctx) return;
    ctx.clearRect(0, 0, cvs.width, cvs.height);

    // grid lines
    ctx.strokeStyle = document.documentElement.dataset.theme === "dark" ? "#3c4043" : "#e8eaed";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cvs.width / 2, 0); ctx.lineTo(cvs.width / 2, cvs.height);
    ctx.moveTo(0, cvs.height / 2); ctx.lineTo(cvs.width, cvs.height / 2);
    ctx.stroke();

    const COLORS = ["#1a73e8", "#ea4335", "#34a853"];
    points.forEach((p) => {
      const px = ((p.x + 2.5) / 5.0) * cvs.width;
      const py = ((-p.y + 2.5) / 5.0) * cvs.height;
      ctx.fillStyle = COLORS[p.c] || "#1a73e8";
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });

    const pc = $("#drawPointCount");
    if (pc) pc.textContent = `${points.length} points (${points.filter((p) => p.c === 0).length} C0, ${points.filter((p) => p.c === 1).length} C1${points.some((p) => p.c === 2) ? `, ${points.filter((p) => p.c === 2).length} C2` : ""})`;
  }

  function loadPresetMoons() {
    drawState.points = [];
    for (let i = 0; i < 40; i++) {
      const a = (i / 40) * Math.PI;
      drawState.points.push({ x: Math.cos(a) - 0.5 + (Math.random() - 0.5) * 0.15, y: Math.sin(a) - 0.2 + (Math.random() - 0.5) * 0.15, c: 0 });
      drawState.points.push({ x: 1 - Math.cos(a) - 0.5 + (Math.random() - 0.5) * 0.15, y: 1 - Math.sin(a) - 0.7 + (Math.random() - 0.5) * 0.15, c: 1 });
    }
    drawPoints();
  }

  function loadPresetCircles() {
    drawState.points = [];
    for (let i = 0; i < 50; i++) {
      const a = Math.random() * Math.PI * 2;
      drawState.points.push({ x: 0.6 * Math.cos(a) + (Math.random() - 0.5) * 0.15, y: 0.6 * Math.sin(a) + (Math.random() - 0.5) * 0.15, c: 0 });
      drawState.points.push({ x: 1.8 * Math.cos(a) + (Math.random() - 0.5) * 0.2, y: 1.8 * Math.sin(a) + (Math.random() - 0.5) * 0.2, c: 1 });
    }
    drawPoints();
  }

  function loadPresetBlobs() {
    drawState.points = [];
    const centers = [[-1.2, -1.0, 0], [1.2, -0.8, 1], [0.0, 1.4, 2]];
    centers.forEach(([cx, cy, cl]) => {
      for (let i = 0; i < 30; i++) {
        drawState.points.push({ x: cx + (Math.random() - 0.5) * 0.8, y: cy + (Math.random() - 0.5) * 0.8, c: cl });
      }
    });
    drawPoints();
  }

  function loadPresetSpirals() {
    drawState.points = [];
    for (let i = 0; i < 45; i++) {
      const r = (i / 45) * 2.0;
      const t = 1.6 * r * Math.PI;
      drawState.points.push({ x: r * Math.cos(t) + (Math.random() - 0.5) * 0.1, y: r * Math.sin(t) + (Math.random() - 0.5) * 0.1, c: 0 });
      drawState.points.push({ x: -r * Math.cos(t) + (Math.random() - 0.5) * 0.1, y: -r * Math.sin(t) + (Math.random() - 0.5) * 0.1, c: 1 });
    }
    drawPoints();
  }

  function loadPresetOutliers() {
    drawState.points = [];
    for (let i = 0; i < 60; i++) {
      drawState.points.push({ x: (Math.random() - 0.5) * 1.2, y: (Math.random() - 0.5) * 1.2, c: 0 });
    }
    // 6 extreme outliers
    [[-2.2, -2.1, 1], [2.3, 2.2, 1], [-2.1, 2.3, 1], [2.2, -2.0, 1]].forEach(([x, y, c]) => drawState.points.push({ x, y, c }));
    drawPoints();
  }

  function openDrawModal(a, onInject) {
    const modal = $("#drawModal");
    if (!modal) return;
    initDrawCanvas();
    if (!drawState.points.length) loadPresetMoons();
    modal.hidden = false;

    $("#injectDataBtn").onclick = () => {
      if (!drawState.points.length) { snack("Please draw at least a few points first!"); return; }
      modal.hidden = true;
      const pts = drawState.points;
      const xStr = pts.map((p) => `    [${p.x}, ${p.y}]`).join(",\n");
      const yStr = pts.map((p) => p.c).join(", ");
      const dataSnippet = `# Custom Drawn Dataset (${pts.length} points)\nX = np.array([\n${xStr}\n])\ny = np.array([${yStr}])\n`;

      let curCode = $("#ta").value;
      // replace make_moons / make_classification / make_blobs / make_circles or top X, y assignment
      if (/X,\s*y\s*=\s*make_\w+\([^)]*\)/.test(curCode)) {
        curCode = curCode.replace(/X,\s*y\s*=\s*make_\w+\([^)]*\)/, dataSnippet.trim());
      } else if (/(?:X|data)\s*=\s*[^;\n]+/.test(curCode)) {
        curCode = dataSnippet + "\n" + curCode;
      } else {
        curCode = dataSnippet + "\n" + curCode;
      }
      onInject(curCode);
      snack(`Injected ${pts.length} custom drawn points!`);
    };
  }

  /* ---------------- Arena Battle / Comparison View ---------------- */
  function arenaView() {
    const allAlgos = DATA.algorithms;
    const a1 = allAlgos.find((a) => a.id === "clustering/kmeans") || allAlgos[0];
    const a2 = allAlgos.find((a) => a.id === "clustering/dbscan") || allAlgos[1];

    const optList = (selId) => allAlgos.map((a) => `<option value="${a.id}" ${a.id === selId ? "selected" : ""}>[${CATS[a.category]?.title || a.category}] ${esc(a.title)}</option>`).join("");

    return {
      title: "Algorithm Arena · AlgoLab", special: "arena",
      html: `<div class="crumbs"><a href="#/">Home</a>${ms("chevron_right")}<span>Algorithm Arena</span></div>
        <div class="arena-wrap">
          <div class="arena-header">
            <div>
              <h1>Algorithm Arena</h1>
              <p style="color:var(--muted);margin-top:4px">Compare two algorithms side-by-side on performance, decision boundaries, and runtime execution.</p>
            </div>
            <button class="btn filled" id="arenaRunBtn">${ms("play_arrow")}<span>Run Battle Comparison</span></button>
          </div>
          <div class="arena-selectors">
            <div><label class="tool-lbl">Algorithm 1:</label><select class="arena-select" id="arenaSel1">${optList(a1.id)}</select></div>
            <div class="arena-vs">VS</div>
            <div><label class="tool-lbl">Algorithm 2:</label><select class="arena-select" id="arenaSel2">${optList(a2.id)}</select></div>
          </div>
          <div class="arena-grid">
            <div class="arena-col" id="arenaCol1">
              <div class="arena-col-head"><span id="arenaTitle1">${esc(a1.title)}</span><a class="chip" id="arenaLink1" href="#/a/${a1.id}">Open Editor →</a></div>
              <div class="arena-stats" id="arenaStats1"><span>Speed: <b>--</b></span><span>Complexity: <code id="arenaCx1">${esc(a1.complexity || "O(n)")}</code></span></div>
              <div class="arena-out" id="arenaOut1"><div class="placeholder">${ms("play_circle")}<b>Press Run Battle</b></div></div>
            </div>
            <div class="arena-col" id="arenaCol2">
              <div class="arena-col-head"><span id="arenaTitle2">${esc(a2.title)}</span><a class="chip" id="arenaLink2" href="#/a/${a2.id}">Open Editor →</a></div>
              <div class="arena-stats" id="arenaStats2"><span>Speed: <b>--</b></span><span>Complexity: <code id="arenaCx2">${esc(a2.complexity || "O(n)")}</code></span></div>
              <div class="arena-out" id="arenaOut2"><div class="placeholder">${ms("play_circle")}<b>Press Run Battle</b></div></div>
            </div>
          </div>
        </div>`,
      after() {
        const s1 = $("#arenaSel1"), s2 = $("#arenaSel2");
        const updateCols = () => {
          const m1 = ALGOS[s1.value], m2 = ALGOS[s2.value];
          if (m1) { $("#arenaTitle1").textContent = m1.title; $("#arenaLink1").href = `#/a/${m1.id}`; $("#arenaCx1").textContent = m1.complexity || "O(n)"; }
          if (m2) { $("#arenaTitle2").textContent = m2.title; $("#arenaLink2").href = `#/a/${m2.id}`; $("#arenaCx2").textContent = m2.complexity || "O(n)"; }
        };
        s1.onchange = updateCols;
        s2.onchange = updateCols;

        $("#arenaRunBtn").onclick = async () => {
          const m1 = ALGOS[s1.value], m2 = ALGOS[s2.value];
          if (!m1 || !m2) return;
          $("#arenaRunBtn").disabled = true;
          $("#arenaOut1").innerHTML = `<div class="placeholder"><span class="ms" style="animation:pulse 1s infinite">hourglass_top</span><b>Running ${esc(m1.title)}...</b></div>`;
          $("#arenaOut2").innerHTML = `<div class="placeholder"><span class="ms" style="animation:pulse 1s infinite">hourglass_top</span><b>Queued...</b></div>`;

          // Execute algorithm 1
          const t0_1 = performance.now();
          runSingleAlgo(m1, (res1) => {
            const dt1 = ((performance.now() - t0_1) / 1000).toFixed(2);
            $("#arenaStats1").innerHTML = `<span>Speed: <b>${dt1}s</b></span><span>Complexity: <code>${esc(m1.complexity || "O(n)")}</code></span>`;
            renderArenaOutput("#arenaOut1", res1);

            // Execute algorithm 2
            $("#arenaOut2").innerHTML = `<div class="placeholder"><span class="ms" style="animation:pulse 1s infinite">hourglass_top</span><b>Running ${esc(m2.title)}...</b></div>`;
            const t0_2 = performance.now();
            runSingleAlgo(m2, (res2) => {
              const dt2 = ((performance.now() - t0_2) / 1000).toFixed(2);
              $("#arenaStats2").innerHTML = `<span>Speed: <b>${dt2}s</b></span><span>Complexity: <code>${esc(m2.complexity || "O(n)")}</code></span>`;
              renderArenaOutput("#arenaOut2", res2);
              $("#arenaRunBtn").disabled = false;
              snack(`Battle completed: ${m1.title} (${dt1}s) vs ${m2.title} (${dt2}s)`);
            });
          });
        };
      },
    };
  }

  function runSingleAlgo(algo, callback) {
    spawn();
    const runner = (e) => {
      const msg = e.data;
      if (msg.type === "done" || msg.type === "error" || msg.type === "stopped") {
        state.worker.removeEventListener("message", runner);
        callback(msg);
      }
    };
    state.worker.addEventListener("message", runner);
    state.worker.postMessage({ type: "run", code: algo.code, id: algo.id });
  }

  function renderArenaOutput(targetId, res) {
    const el = $(targetId);
    if (!el) return;
    if (res.figures && res.figures.length) {
      el.innerHTML = res.figures.map((f) => `<img src="data:image/png;base64,${f}" alt="Battle result plot">`).join("");
    } else if (res.type === "error") {
      el.innerHTML = `<div class="errbox"><b>Error:</b> ${esc(res.error?.message || "Execution failed")}</div>`;
    } else {
      el.innerHTML = `<pre style="padding:10px;font-size:12px;overflow:auto;max-height:220px">${esc(res.stdout || "Done without figures.")}</pre>`;
    }
  }

  /* ---------------- Python runtime control ---------------- */
  function setChip(s, text) { const c = $("#rtChip"); c.dataset.s = s; $("span", c).textContent = text; }
  function setRunBtn(running) {
    const b = $("#runBtn"); if (!b) return;
    b.classList.toggle("stop", running);
    b.innerHTML = running ? `${ms("stop")}<span>Stop</span>` : `${ms("play_arrow")}<span>Run</span>`;
    b.title = running ? "Stop execution" : "Run (Ctrl/Cmd + Enter)";
  }
  function spawn() {
    state.worker = new Worker("js/worker.js");
    state.worker.onmessage = onMsg;
    state.worker.onerror = (e) => { setChip("error", "Runtime error"); finish(); const o = $("#out"); if (o) o.innerHTML = `<div class="errbox"><b>The Python runtime failed to start</b>${esc(e.message || "Check your internet connection (the runtime loads from a CDN) and try again.")}</div>`; state.worker = null; state.ready = false; };
    state.ready = false;
  }
  function finish() { state.running = false; setRunBtn(false); }
  function stopIfRunning(silent) {
    if (!state.running) return;
    state.worker && state.worker.terminate(); state.worker = null; state.ready = false;
    finish(); state.runId++;
    setChip("idle", "Python idle");
    if (!silent) {
      const o = $("#out"); if (o) o.insertAdjacentHTML("afterbegin", `<div class="status">${ms("stop_circle")}Stopped. The next run restarts Python (a few seconds).</div>`);
      $("#time").textContent = "";
    }
  }
  function run(a) {
    if (state.running) return;
    if (!state.worker) spawn();
    const id = ++state.runId; state.running = true; setRunBtn(true);
    setChip(state.ready ? "running" : "loading", state.ready ? "Running" : "Starting Python…");
    $("#time").textContent = "";
    $("#out").innerHTML = `<div class="status" id="status"><div class="spinner"></div><span id="statusText">${state.ready ? "Running…" : "Starting Python (first run downloads the runtime)…"}</span></div><pre class="console" id="console" hidden></pre>`;
    state.worker.postMessage({ type: "run", id, code: $("#ta").value });
  }
  function log(text, err) {
    const c = $("#console"); if (!c) return;
    c.hidden = false;
    const n = document.createElement(err ? "span" : "span"); if (err) n.className = "err"; n.textContent = text; c.appendChild(n);
    c.scrollTop = c.scrollHeight;
  }
  function onMsg(e) {
    const m = e.data;
    if (m.type === "status") { const t = $("#statusText"); if (t) t.textContent = m.text; setChip("loading", m.text.length > 26 ? m.text.slice(0, 24) + "…" : m.text); return; }
    if (m.type === "stdout") return log(m.text);
    if (m.type === "stderr") return log(m.text, true);
    if (m.id !== state.runId) return;
    if (m.type === "started") { state.ready = true; setChip("running", "Running"); const t = $("#statusText"); if (t) t.textContent = "Running…"; return; }
    const out = $("#out"); if (!out) return;
    const con = $("#console");
    if (m.type === "done") {
      finish(); setChip("ready", "Python ready");
      const secs = (m.ms / 1000).toFixed(m.ms < 10000 ? 2 : 1);
      $("#time").textContent = `· ${secs}s`;
      const st = $("#status"); st.className = "status ok"; st.innerHTML = `${ms("check_circle")}Finished in ${secs}s · ${m.images.length} figure${m.images.length === 1 ? "" : "s"}`;
      if (con && !con.textContent.trim()) con.remove(); else if (con) con.insertAdjacentHTML("beforebegin", '<div class="label">Console</div>');
      if (m.images.length) {
        const wrap = document.createElement("div");
        wrap.innerHTML = `<div class="label">Figures</div><div class="figs">${m.images.map((b, i) => `<figure class="fig"><img alt="Figure ${i + 1} produced by the code" src="data:image/png;base64,${b}"><figcaption>Click to enlarge</figcaption></figure>`).join("")}</div>`;
        out.appendChild(wrap);
      } else out.insertAdjacentHTML("beforeend", `<div class="placeholder">${ms("insert_chart")}<b>No figure produced</b><span>Call <code>plt.show()</code> to display a plot.</span></div>`);
    } else if (m.type === "error") {
      finish(); setChip("ready", "Python ready"); state.ready = true;
      const st = $("#status"); if (st) st.remove();
      out.insertAdjacentHTML("beforeend", `<div class="errbox"><b>Your code raised an error</b>${esc(m.text)}</div>`);
    }
  }

  /* ---------------- Lightbox ---------------- */
  const lb = $("#lightbox");
  document.addEventListener("click", (e) => {
    const f = e.target.closest(".fig");
    if (f) { $("img", lb).src = $("img", f).src; lb.hidden = false; }
    else if (!lb.hidden) lb.hidden = true;
  });

  /* ---------------- Command palette search ---------------- */
  const pal = $("#palette"), pin = $("#paletteInput"), plist = $("#paletteList");
  let results = [], sel = 0;
  const hay = (a) => (a.title + " " + a.family + " " + a.tags.join(" ") + " " + a.summary + " " + CATS[a.category].title).toLowerCase();
  function score(a, terms) {
    const t = a.title.toLowerCase(), h = hay(a); let s = 0;
    for (const w of terms) {
      if (!h.includes(w)) return -1;
      s += t.startsWith(w) ? 6 : t.includes(w) ? 4 : a.tags.some((x) => x.toLowerCase().includes(w)) || a.family.toLowerCase().includes(w) ? 2 : 1;
    }
    return s;
  }
  function renderResults() {
    const q = pin.value.trim().toLowerCase(), terms = q.split(/\s+/).filter(Boolean);
    results = terms.length ? DATA.algorithms.map((a) => [a, score(a, terms)]).filter((x) => x[1] > 0).sort((x, y) => y[1] - x[1]).slice(0, 30).map((x) => x[0]) : ORDER.slice(0, 12);
    sel = 0;
    plist.innerHTML = results.length
      ? results.map((a, i) => { const c = CATS[a.category]; return `<li role="option" data-i="${i}" aria-selected="${i === 0}" style="--c:${c.color}"><div class="tile">${ms(c.icon)}</div><div><div class="t">${esc(a.title)}</div><div class="s">${esc(c.title)} · ${esc(a.family)} · ${a.level}</div></div></li>`; }).join("")
      : `<li class="empty">No algorithm matches “${esc(pin.value)}”.</li>`;
  }
  function openPalette() { pal.hidden = false; pin.value = ""; renderResults(); pin.focus(); }
  function closePalette() { pal.hidden = true; }
  function go(i) { const a = results[i]; if (a) { closePalette(); location.hash = "#/a/" + a.id; } }
  function move(d) {
    if (!results.length) return;
    sel = (sel + d + results.length) % results.length;
    plist.querySelectorAll("li").forEach((li, i) => li.setAttribute("aria-selected", i === sel));
    plist.children[sel].scrollIntoView({ block: "nearest" });
  }
  $("#searchBtn").onclick = openPalette;
  pin.addEventListener("input", renderResults);
  pin.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "Enter") { e.preventDefault(); go(sel); }
  });
  plist.addEventListener("click", (e) => { const li = e.target.closest("li[data-i]"); if (li) go(+li.dataset.i); });
  pal.addEventListener("mousedown", (e) => { if (e.target === pal) closePalette(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { closePalette(); lb.hidden = true; closeNav(); }
    else if ((e.key === "/" || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k")) && !/INPUT|TEXTAREA/.test(document.activeElement.tagName) || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k")) {
      if (!DATA) return; e.preventDefault(); openPalette();
    }
  });
})();
