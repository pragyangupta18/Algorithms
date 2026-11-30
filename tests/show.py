"""Run one algorithm file and print its console output (to check that models actually learn).
Usage: python3 tests/show.py algos/genai/04_tiny_gpt.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
exec((ROOT / "site" / "prelude.py").read_text())
exec(compile(Path(sys.argv[1]).read_text(), sys.argv[1], "exec"), {"__name__": "__main__"})
