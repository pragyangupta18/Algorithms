"""Execute every algorithm headlessly and report failures, runtime and figure count.

Usage: python3 tests/run_all.py [substring-filter]
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 45

ENV = {
    **os.environ,
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "MPLBACKEND": "Agg",
}

RUNNER = r"""
import sys
exec(open(sys.argv[1]).read())
import matplotlib.pyplot as plt
exec(compile(open(sys.argv[2]).read(), sys.argv[2], "exec"), {"__name__": "__main__"})
print("__FIGS__", len(plt.get_fignums()))
"""


def run(path: Path):
    t = time.time()
    try:
        p = subprocess.run(
            [sys.executable, "-c", RUNNER, str(ROOT / "site" / "prelude.py"), str(path)],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            cwd=ROOT,
            env=ENV,
        )
    except subprocess.TimeoutExpired:
        return path, False, TIMEOUT, 0, "TIMEOUT"
    dt = time.time() - t
    figs = 0
    for line in p.stdout.splitlines():
        if line.startswith("__FIGS__"):
            figs = int(line.split()[1])
    ok = p.returncode == 0
    err = p.stderr.strip().splitlines()[-1] if not ok and p.stderr.strip() else ""
    return path, ok, dt, figs, err


def main():
    flt = sys.argv[1] if len(sys.argv) > 1 else ""
    files = [f for f in sorted((ROOT / "algos").glob("*/*.py")) if flt in str(f)]
    bad = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(run, f): f for f in files}
        for fut in as_completed(futures):
            path, ok, dt, figs, err = fut.result()
            warn = "" if figs > 0 else "  (no figure!)"
            status = "ok  " if ok else "FAIL"
            print(f"{status} {dt:4.1f}s figs={figs} {path.relative_to(ROOT / 'algos')}{warn} {err}", flush=True)
            if not ok or figs == 0:
                bad += 1
    print(f"\n{len(files) - bad}/{len(files)} passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
