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
    const h = location.hash.replace(/^#\/?/, "");
    const m = $("#main");
    let view;
    if (h === "roadmap") view = roadmapView();
    else if (h.startsWith("a/") && ALGOS[h.slice(2)]) view = algoView(ALGOS[h.slice(2)]);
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
  function algoView(a) {
    const c = CATS[a.category], idx = ORDER.indexOf(a), prev = ORDER[idx - 1], next = ORDER[idx + 1];
    const li = (arr) => arr.map((x) => `<li>${esc(x)}</li>`).join("");
    const done = isCompleted(a.id);
    return {
      title: `${a.title} · AlgoLab`, cat: a.category, algo: a.id,
      html: `<div class="crumbs"><a href="#/">Home</a>${ms("chevron_right")}<a href="#/c/${c.id}">${esc(c.title)}</a>${ms("chevron_right")}<span>${esc(a.title)}</span></div>
        <div class="page-head" style="--c:${c.color}"><div class="tile">${ms(c.icon)}</div><div>
          <div class="page-head-top"><h1>${esc(a.title)}</h1>
            <button class="btn mark-btn ${done ? "done" : ""}" id="markDoneBtn">${ms(done ? "check_circle" : "radio_button_unchecked")}<span>${done ? "Completed" : "Mark completed"}</span></button>
          </div>
          <p>${esc(a.summary)}</p>
          <div class="tags"><span class="chip lvl-${a.level}">${a.level}</span><span class="chip">${esc(a.family)}</span>${a.tags.map((t) => `<span class="chip">${esc(t)}</span>`).join("")}</div></div></div>
        <section class="concept" aria-label="Concept">
          <div class="panel pad"><h4>${ms("lightbulb")}The idea</h4><p>${esc(a.idea)}</p>${a.complexity ? `<div class="cx">Complexity: <code>${esc(a.complexity)}</code></div>` : ""}</div>
          <div class="panel pad pros"><h4>${ms("thumb_up")}Strengths</h4><ul>${li(a.pros) || "<li>See the code and plots below.</li>"}</ul></div>
          <div class="panel pad cons"><h4>${ms("thumb_down")}Limitations</h4><ul>${li(a.cons) || "<li>None listed.</li>"}</ul></div>
        </section>
        <section class="workspace" aria-label="Code and output">
          <div class="panel"><div class="panel-bar"><div class="title">${ms("code")}Python <span class="mod" id="mod" hidden>edited</span></div>
            <button class="tbtn" id="resetBtn" title="Restore original code">${ms("restart_alt")}<span>Reset</span></button>
            <button class="tbtn" id="copyBtn" title="Copy code">${ms("content_copy")}<span>Copy</span></button>
            <button class="tbtn" id="dlBtn" title="Download .py">${ms("download")}</button>
            <button class="runbtn" id="runBtn" title="Run (Ctrl/Cmd + Enter)">${ms("play_arrow")}<span>Run</span></button></div>
            <div class="editor-scroll" id="editorScroll"><div class="gutter" id="gutter"></div><div class="code-wrap"><pre id="hl" aria-hidden="true"></pre><textarea id="ta" spellcheck="false" autocapitalize="off" autocomplete="off" aria-label="Python code editor"></textarea></div></div></div>
          <div class="panel out"><div class="panel-bar"><div class="title">${ms("monitoring")}Output <span id="time" style="color:var(--muted);font-weight:400"></span></div>
            <button class="tbtn" id="clrBtn" title="Clear output">${ms("delete_sweep")}<span>Clear</span></button></div>
            <div class="out-body" id="out"><div class="placeholder">${ms("play_circle")}<b>Press Run to see it work</b><span>The first run downloads Python (about 30 MB, then cached).<br>Edit the code freely, it runs in your browser.</span></div></div></div>
        </section>
        <nav class="pager" aria-label="More algorithms">${prev ? `<a href="#/a/${prev.id}"><small>← Previous</small><span>${esc(prev.title)}</span></a>` : "<span></span>"}${next ? `<a class="next" href="#/a/${next.id}"><small>Next →</small><span>${esc(next.title)}</span></a>` : ""}</nav>`,
      after: () => wireEditor(a),
    };
  }

  function wireEditor(a) {
    const ta = $("#ta"), hl = $("#hl"), gut = $("#gutter"), key = "algolab-code:" + a.id;
    const saved = localStorage.getItem(key);
    ta.value = saved != null ? saved : a.code;
    const render = () => {
      hl.innerHTML = highlight(ta.value) + "\n";
      gut.textContent = Array.from({ length: ta.value.split("\n").length }, (_, i) => i + 1).join("\n");
      const edited = ta.value !== a.code;
      $("#mod").hidden = !edited;
      edited ? localStorage.setItem(key, ta.value) : localStorage.removeItem(key);
    };
    render();
    ta.addEventListener("input", render);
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
    $("#resetBtn").onclick = () => { ta.value = a.code; render(); snack("Original code restored"); };
    $("#copyBtn").onclick = () => navigator.clipboard.writeText(ta.value).then(() => snack("Code copied"), () => snack("Copy failed"));
    $("#dlBtn").onclick = () => {
      const l = document.createElement("a");
      l.href = URL.createObjectURL(new Blob([ta.value], { type: "text/x-python" }));
      l.download = a.id.replace("/", "_") + ".py"; l.click(); URL.revokeObjectURL(l.href);
    };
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
    state.cur = a;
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
