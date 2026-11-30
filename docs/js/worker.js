/* Runs Python (Pyodide) off the main thread so the UI never freezes. */
const PYODIDE_VERSION = "0.27.7";
importScripts(`https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/pyodide.js`);

let py = null;
let chain = Promise.resolve();
const post = (m) => self.postMessage(m);

async function init() {
  if (py) return;
  post({ type: "status", text: "Downloading the Python runtime…" });
  const quiet = () => {};
  const p = await loadPyodide({ stdout: quiet, stderr: quiet });
  post({ type: "status", text: "Loading NumPy and Matplotlib…" });
  const status = (m) => post({ type: "status", text: m });
  await p.loadPackage(["numpy", "matplotlib"], { messageCallback: status, errorCallback: status });
  const get = async (f) => (await fetch(new URL(f, self.location.href))).text();
  p.runPython((await get("../prelude.py")) + "\n" + (await get("../runtime.py")));
  // Only now forward Python's output to the page, so start-up noise never reaches the console panel.
  p.setStdout({ batched: (s) => post({ type: "stdout", text: s + "\n" }) });
  p.setStderr({ batched: (s) => post({ type: "stderr", text: s + "\n" }) });
  py = p;
}

async function loadFor(code) {
  const status = (m) => post({ type: "status", text: m });
  await py.loadPackagesFromImports(code, { messageCallback: status, errorCallback: status });
}

function cleanTraceback(msg) {
  const i = msg.indexOf('File "<exec>"');
  const head = msg.indexOf("Traceback");
  return i > -1 ? "Traceback (most recent call last):\n  " + msg.slice(i) : head > -1 ? msg.slice(head) : msg;
}

async function handle(m) {
  try {
    await init();
    await loadFor(m.code);
    if (m.type === "warm") return post({ type: "ready", id: m.id });
    post({ type: "status", text: "Running…" });
    post({ type: "started", id: m.id });
    const t0 = performance.now();
    const ns = py.globals.get("dict")();
    try {
      py.runPython(m.code, { globals: ns });
    } finally {
      ns.destroy();
    }
    const images = py.runPython("_algolab_flush()").toJs();
    post({ type: "done", id: m.id, ms: performance.now() - t0, images });
  } catch (e) {
    try { py.runPython("import matplotlib.pyplot as plt; plt.close('all'); _algolab_images.clear()"); } catch (_) {}
    post({ type: "error", id: m.id, text: cleanTraceback(String(e.message || e)) });
  }
}

self.onmessage = (e) => {
  chain = chain.then(() => handle(e.data));
};
