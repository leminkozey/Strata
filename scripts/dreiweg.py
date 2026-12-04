"""dreiweg.py <ref> <pfad> [<pfad> ...]: vergleicht jeden Pfad gegen out/<mm>/<ref>/ (z.B. cpu oder orakel), Tabelle rel_rms, tokmin, tokmean.
Zusammenfassung: in wie vielen Bildern ist Pfad i schlechter als Pfad 0 (rel_rms / tokmean / tokmin)."""
import json
import re
import subprocess
import sys
from pathlib import Path

K = Path(r"build\korpus")
COMPARE = Path(r"build\own\strata-vision-own-compare.exe")
ref, paths = sys.argv[1], sys.argv[2:]
names = [e["name"] for e in json.loads((K / "bilder" / "korpus.json").read_text())]
cache_file = K / "dreiweg.json"
cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
rows = []
for mm in ("qwen4", "ornith"):
    for name in names:
        a = K / "out" / mm / ref / (name + ".sve")
        row = {"mm": mm, "name": name}
        for p in paths:
            b = K / "out" / mm / p / (name + ".sve")
            if not a.exists() or not b.exists():
                continue
            key = f"{mm}/{ref}/{p}/{name}"
            stamp = f"{a.stat().st_mtime_ns}:{b.stat().st_mtime_ns}"
            if cache.get(key, {}).get("stamp") != stamp:
                line = subprocess.run([str(COMPARE), str(a), str(b)], capture_output=True, text=True).stdout
                m = dict(re.findall(r"(\w+)=([-\d.e+]+)", line))
                cache[key] = {"stamp": stamp, "n": int(m["n"]), "tokmean": float(m["tokmean"]), "tokmin": float(m["tokmin"]), "rel_rms": float(m["rel_rms"])}
            row[p] = cache[key]
        if len(row) > 2:
            rows.append(row)
cache_file.write_text(json.dumps(cache, indent=1))
print(f"gegen {ref}: rel_rms / 1-tokmean / 1-tokmin")
print("| mmproj | Bild | " + " | ".join(paths) + " |")
for r in rows:
    cells = [f"{r[p]['rel_rms']:.5f} / {1 - r[p]['tokmean']:.1e} / {1 - r[p]['tokmin']:.1e}" if p in r else "-" for p in paths]
    print(f"| {r['mm']} | {r['name']} | " + " | ".join(cells) + " |")
for p in paths[1:]:
    both = [r for r in rows if p in r and paths[0] in r]
    for metric, worse in (("rel_rms", lambda x, y: x["rel_rms"] > y["rel_rms"]), ("tokmean", lambda x, y: x["tokmean"] < y["tokmean"]), ("tokmin", lambda x, y: x["tokmin"] < y["tokmin"])):
        bad = [f"{r['mm']}/{r['name']}" for r in both if worse(r[p], r[paths[0]])]
        print(f"{p} schlechter als {paths[0]} ({metric}): {len(bad)} von {len(both)} {bad}")
