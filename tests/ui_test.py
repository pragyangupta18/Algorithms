"""End-to-end UI check in real Chrome. Usage: python3 tests/ui_test.py [base_url]"""
import os
import sys
import time
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shots")
os.makedirs(OUT, exist_ok=True)
fails = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))
    if not cond:
        fails.append(name)


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    ctx = b.new_context(viewport={"width": 1440, "height": 900})
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "fonts" not in m.text.lower() else None)

    # 1. Home page
    pg.goto(BASE + "/#/")
    pg.wait_for_selector(".hero h1")
    check("home renders hero", "work" in pg.inner_text(".hero h1"))
    n_cats = pg.locator(".grid").first.locator(".card").count()
    check("home shows 17 topic cards", n_cats == 17, str(n_cats))
    check("drawer lists 17 categories + roadmap", pg.locator("#drawer [data-cat]").count() == 17)
    check("roadmap link in drawer", pg.is_visible("#drawer [data-nav=roadmap]"))
    pg.screenshot(path=f"{OUT}/home.png")

    # 2. Roadmap page
    pg.click("#drawer [data-nav=roadmap]")
    pg.wait_for_selector(".rm-timeline")
    n_stages = pg.locator(".rm-stage").count()
    check("roadmap renders 12 stages", n_stages == 12, str(n_stages))
    check("roadmap summary bar present", "Your progress" in pg.inner_text(".rm-summary"))
    # toggle one progress item
    pg.click(".rm-stage:first-child .rm-check:first-child")
    check("marking complete works", pg.is_visible(".rm-stage:first-child .rm-item.done"))
    check("progress percentage updates", "1 of" in pg.inner_text(".rm-summary") or "1 /" in pg.inner_text(".rm-timeline"))
    pg.screenshot(path=f"{OUT}/roadmap.png")

    # 3. Category: GenAI
    pg.goto(BASE + "/#/c/genai")
    pg.wait_for_selector(".page-head h1")
    n_genai = pg.locator("#algoGrid .card").count()
    check("GenAI category lists 15 algos", n_genai == 15, str(n_genai))
    pg.screenshot(path=f"{OUT}/category_genai.png")

    # 4. Category: Clustering with filter
    pg.goto(BASE + "/#/c/clustering")
    pg.wait_for_selector(".page-head h1")
    n = pg.locator("#algoGrid .card").count()
    check("clustering page lists 10 algos", n == 10, str(n))
    pg.click("#filters button[data-v='Hierarchical']")
    vis = pg.locator("#algoGrid .card:visible").count()
    check("family filter works (Hierarchical = 2)", vis == 2, str(vis))

    # 5. Algorithm page: K-Means editor
    pg.goto(BASE + "/#/a/clustering/kmeans")
    pg.wait_for_selector("#ta")
    check("algo page has code", "KMeans" in pg.input_value("#ta"))
    check("syntax highlighting present", pg.locator("#hl .t-kw").count() > 3)
    check("line numbers present", pg.inner_text("#gutter").startswith("1\n2"))
    check("mark completed button on algo page", pg.is_visible("#markDoneBtn"))
    check("official docs link present", pg.is_visible("a.doc-btn") and "scikit-learn.org" in pg.get_attribute("a.doc-btn", "href"))
    check("parameter slider bar visible", pg.is_visible("#paramBar") and pg.locator("#paramBar .param-slider").count() >= 1)
    check("share and notebook buttons present", pg.is_visible("#shareBtn") and pg.is_visible("#ipynbBtn"))
    check("draw data button present", pg.is_visible("#openDrawBtn"))

    # 5b. Interactive 2D Drawing Canvas
    pg.click("#openDrawBtn")
    pg.wait_for_selector("#drawModal:not([hidden])")
    check("2D dataset modal opens", pg.is_visible("#drawModal"))
    pg.click("#presetCircles")
    check("preset circles loaded", "points" in pg.inner_text("#drawPointCount"))
    pg.click("#injectDataBtn")
    pg.wait_for_selector("#drawModal", state="hidden")
    check("dataset injected into code", "Custom Drawn Dataset" in pg.input_value("#ta"))

    # editor behaviours
    pg.click("#ta")
    pg.evaluate("t => t.setSelectionRange(t.value.length, t.value.length)", pg.query_selector("#ta"))
    pg.keyboard.type("\nif True:")
    pg.keyboard.press("Enter")
    pg.keyboard.type("x = 1")
    check("auto-indent after colon", pg.input_value("#ta").endswith("if True:\n    x = 1"))
    check("'edited' badge shows", pg.is_visible("#mod"))
    pg.click("#resetBtn")
    check("reset restores code", not pg.is_visible("#mod"))

    # 6. Pyodide execution
    t0 = time.time()
    pg.click("#runBtn")
    check("button turns into Stop while running", pg.wait_for_selector("#runBtn.stop", timeout=3000) is not None)
    try:
        pg.wait_for_selector(".status.ok", timeout=240000)
        ok = True
    except Exception:
        ok = False
    check("first run (Pyodide download + execute) finishes", ok, f"{time.time() - t0:.1f}s")
    if ok:
        check("figure rendered as image", pg.locator(".fig img").count() >= 1)
        w = pg.eval_on_selector(".fig img", "i => i.naturalWidth")
        check("figure has real pixels", w > 500, f"{w}px wide")
        check("console shows program output", "converged" in pg.inner_text("#console"))
        pg.screenshot(path=f"{OUT}/algo_after.png", full_page=True)
        t1 = time.time()
        pg.click("#runBtn")
        pg.wait_for_selector(".status.ok", timeout=60000)
        check("second run reuses runtime (fast)", time.time() - t1 < 25, f"{time.time() - t1:.1f}s")
        pg.click(".fig")
        check("lightbox opens", pg.is_visible("#lightbox"))
        pg.keyboard.press("Escape")
        check("lightbox closes", not pg.is_visible("#lightbox"))
        check("Run button back to Run", "Run" in pg.inner_text("#runBtn"))

    # 7. Run a GenAI algorithm in browser: Tiny GPT
    pg.goto(BASE + "/#/a/genai/tiny_gpt")
    pg.wait_for_selector("#ta")
    pg.click("#runBtn")
    try:
        pg.wait_for_selector(".status.ok", timeout=90000)
        ok_gpt = True
    except Exception:
        ok_gpt = False
    check("Tiny GPT runs in browser", ok_gpt)
    if ok_gpt:
        check("Tiny GPT console prints training loss", "loss" in pg.inner_text("#console"))
        pg.screenshot(path=f"{OUT}/tiny_gpt_run.png", full_page=True)

    # 8. Error path
    pg.goto(BASE + "/#/a/clustering/kmeans")
    pg.wait_for_selector("#ta")
    pg.fill("#ta", "import matplotlib.pyplot as plt\nprint('hi')\n1/0\n")
    pg.dispatch_event("#ta", "input")
    pg.keyboard.press("Control+Enter")
    pg.wait_for_selector(".errbox", timeout=60000)
    check("runtime error is shown nicely", "ZeroDivisionError" in pg.inner_text(".errbox"), pg.inner_text(".errbox")[:90].replace("\n", " | "))
    check("stdout before error is kept", "hi" in pg.inner_text("#console"))

    # 9. Stop path
    pg.fill("#ta", "import time\nprint('start')\nwhile True:\n    pass\n")
    pg.dispatch_event("#ta", "input")
    pg.click("#runBtn")
    pg.wait_for_selector("#runBtn.stop")
    time.sleep(1.5)
    pg.click("#runBtn")
    pg.wait_for_selector("#runBtn:not(.stop)", timeout=5000)
    check("Stop kills an infinite loop", "Stopped" in pg.inner_text("#out"))
    pg.click("#resetBtn")
    pg.click("#runBtn")
    try:
        pg.wait_for_selector(".status.ok", timeout=120000)
        ok = True
    except Exception:
        ok = False
    check("can run again after Stop (runtime restarts)", ok)

    # 10. Search palette
    pg.goto(BASE + "/#/")
    pg.wait_for_selector(".hero h1")
    pg.keyboard.press("/")
    pg.wait_for_selector("#palette:not([hidden])")
    pg.fill("#paletteInput", "tiny gpt")
    check("search finds Tiny GPT", "Tiny GPT" in pg.inner_text("#paletteList li:first-child"))
    pg.keyboard.press("Enter")
    pg.wait_for_selector("#ta")
    check("search navigates to algorithm", pg.url.endswith("#/a/genai/tiny_gpt"), pg.url)
    pg.keyboard.press("Control+k")
    pg.fill("#paletteInput", "hierarchical agglo")
    check("multi-word search", "Hierarchical" in pg.inner_text("#paletteList li:first-child"))
    pg.keyboard.press("Escape")
    check("Esc closes palette", not pg.is_visible("#palette"))

    # 11. Theme
    pg.click("#themeBtn")
    check("dark theme applies", pg.evaluate("document.documentElement.dataset.theme") == "dark")
    pg.screenshot(path=f"{OUT}/dark.png")
    pg.reload()
    pg.wait_for_selector("#ta")
    check("theme persists after reload", pg.evaluate("document.documentElement.dataset.theme") == "dark")
    pg.click("#themeBtn")

    # 12. Algorithm Arena Battle
    pg.goto(BASE + "/#/arena")
    pg.wait_for_selector(".arena-wrap")
    check("arena page renders", "Algorithm Arena" in pg.inner_text(".arena-header h1"))
    check("arena has algorithm selectors", pg.is_visible("#arenaSel1") and pg.is_visible("#arenaSel2"))
    pg.screenshot(path=f"{OUT}/arena.png")

    # 13. Mobile
    m = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
    mp = m.new_page()
    mp.on("pageerror", lambda e: errors.append("mobile: " + str(e)))
    mp.goto(BASE + "/#/")
    mp.wait_for_selector(".hero h1")
    check("mobile: no horizontal overflow (home)", mp.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), str(mp.evaluate("document.documentElement.scrollWidth")))
    mp.click("#menuBtn")
    mp.wait_for_timeout(350)
    check("mobile drawer opens", mp.evaluate("document.body.classList.contains('nav-open')"))
    mp.screenshot(path=f"{OUT}/mobile_home.png")

    mp.goto(BASE + "/#/roadmap")
    mp.wait_for_selector(".rm-timeline")
    check("mobile: roadmap renders without overflow", mp.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"))
    mp.screenshot(path=f"{OUT}/mobile_roadmap.png")

    mp.goto(BASE + "/#/a/genai/tiny_gpt")
    mp.wait_for_selector("#ta")
    check("mobile: algo page stacks vertically", mp.evaluate("document.querySelector('.workspace').offsetTop < document.querySelector('.workspace .out').offsetTop"))
    check("mobile: no horizontal overflow (algo)", mp.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"))
    mp.screenshot(path=f"{OUT}/mobile_algo.png")

    b.close()

if errors:
    print(f"\nBrowser console errors ({len(errors)}):")
    for e in errors[:5]:
        print(" ", e)

print(f"\nSummary: {len(fails)} failures out of all checks.")
if fails:
    sys.exit(1)
