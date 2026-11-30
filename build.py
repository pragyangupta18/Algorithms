"""Build site/catalog.json from algos/**/*.py and algos/roadmap.json.

Each algorithm file starts with a metadata header of `# key: value` lines:

    # title: K-Means Clustering
    # family: Centroid-based
    # level: Beginner            (Beginner | Intermediate | Advanced)
    # summary: One line description.
    # idea: How it works in 2-3 sentences.
    # pros: a | b | c
    # cons: a | b
    # complexity: O(n k t)       (optional)
    # tags: a, b, c              (optional)

Everything after the header is the runnable code shown in the editor.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
ALGOS = ROOT / "algos"
OUT = ROOT / "site" / "catalog.json"
REQUIRED = ["title", "family", "level", "summary", "idea"]
LEVELS = {"Beginner", "Intermediate", "Advanced"}


def parse(path: Path):
    meta, lines = {}, path.read_text().split("\n")
    i = 0
    while i < len(lines) and lines[i].startswith("#"):
        m = re.match(r"#\s*(\w+):\s*(.*)$", lines[i])
        if m:
            meta[m.group(1)] = m.group(2).strip()
        i += 1
    code = "\n".join(lines[i:]).strip("\n") + "\n"
    return meta, code


def main():
    cats = json.loads((ALGOS / "categories.json").read_text())
    cat_ids = [c["id"] for c in cats]
    algos, errors = [], []
    for cat in cat_ids:
        for f in sorted((ALGOS / cat).glob("*.py")):
            meta, code = parse(f)
            missing = [k for k in REQUIRED if not meta.get(k)]
            if missing:
                errors.append(f"{f.relative_to(ROOT)}: missing {missing}")
                continue
            if meta["level"] not in LEVELS:
                errors.append(f"{f.relative_to(ROOT)}: bad level {meta['level']!r}")
                continue
            algos.append(
                {
                    "id": cat + "/" + re.sub(r"^\d+_", "", f.stem),
                    "category": cat,
                    "family": meta["family"],
                    "title": meta["title"],
                    "level": meta["level"],
                    "summary": meta["summary"],
                    "idea": meta["idea"],
                    "pros": [s.strip() for s in meta.get("pros", "").split("|") if s.strip()],
                    "cons": [s.strip() for s in meta.get("cons", "").split("|") if s.strip()],
                    "complexity": meta.get("complexity", ""),
                    "tags": [s.strip() for s in meta.get("tags", "").split(",") if s.strip()],
                    "code": code,
                }
            )
    ids = {a["id"] for a in algos}

    roadmap = []
    rm = ALGOS / "roadmap.json"
    if rm.exists():
        roadmap = json.loads(rm.read_text())["stages"]
        for st in roadmap:
            for aid in st.get("algos", []):
                if aid not in ids:
                    errors.append(f"roadmap stage {st['id']}: unknown algorithm {aid!r}")
        used = {aid for st in roadmap for aid in st.get("algos", [])}
        for aid in sorted(ids - used):
            print(f"note: {aid} is not in any roadmap stage")
    if errors:
        print("\n".join(errors))
        sys.exit(1)
    for c in cats:
        c["count"] = sum(1 for a in algos if a["category"] == c["id"])
    payload = json.dumps({"categories": cats, "algorithms": algos, "roadmap": roadmap}, separators=(",", ":"))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(payload)
    docs_out = ROOT / "docs" / "catalog.json"
    if (ROOT / "docs").exists():
        docs_out.write_text(payload)
    print(
        f"catalog.json: {len(algos)} algorithms in {len(cats)} categories, "
        f"{len(roadmap)} roadmap stages ({OUT.stat().st_size / 1024:.0f} KB)"
    )


if __name__ == "__main__":
    main()
