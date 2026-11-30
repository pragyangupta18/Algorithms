"""Run EVERY algorithm through the real UI (Pyodide in Chrome). Logs one line per algorithm.
Usage: python3 tests/browser_all.py [base_url] [filter]"""
import json
import sys
import time
import urllib.request
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765"
FLT = sys.argv[2] if len(sys.argv) > 2 else ""
ids = [a["id"] for a in json.load(urllib.request.urlopen(BASE + "/catalog.json"))["algorithms"] if FLT in a["id"]]
bad = []
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_context(viewport={"width": 1440, "height": 900}).new_page()
    for i, aid in enumerate(ids, 1):
        pg.goto(f"{BASE}/#/a/{aid}")
        pg.wait_for_selector("#runBtn")
        t = time.time()
        pg.click("#runBtn")
        try:
            pg.wait_for_selector(".status.ok, .errbox", timeout=200000)
        except Exception:
            bad.append(aid); print(f"[{i}/{len(ids)}] TIMEOUT {aid}", flush=True)
            pg.reload(); continue
        dt = time.time() - t
        if pg.locator(".errbox").count():
            msg = pg.inner_text(".errbox").strip().splitlines()[-1][:160]
            bad.append(aid); print(f"[{i}/{len(ids)}] FAIL {dt:5.1f}s {aid}  {msg}", flush=True)
        else:
            n = pg.locator(".fig img").count()
            if n == 0:
                bad.append(aid)
            print(f"[{i}/{len(ids)}] {'ok  ' if n else 'NOFIG'} {dt:5.1f}s figs={n} {aid}", flush=True)
    b.close()
print(f"\nDONE: {len(ids) - len(bad)}/{len(ids)} ok. Problems: {bad}", flush=True)
