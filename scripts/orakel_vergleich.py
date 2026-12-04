"""Compares v2-f60ce7a-fa0, v2-f60ce7a-fa1 and cpu against orakel for every picture (stdout, nothing written)."""
import json, re, subprocess
from pathlib import Path
K = Path(r"build\korpus")
COMPARE = r"build\own\strata-vision-own-compare.exe"
names = [e["name"] for e in json.loads((K / "bilder" / "korpus.json").read_text())]
for mm in ("qwen4", "ornith"):
    for name in names:
        a = K / "out" / mm / "orakel" / (name + ".sve")
        cells = []
        for p in ("v2-f60ce7a-fa0", "v2-f60ce7a-fa1", "cpu"):
            b = K / "out" / mm / p / (name + ".sve")
            line = subprocess.run([COMPARE, str(a), str(b)], capture_output=True, text=True).stdout
            m = dict(re.findall(r"(\w+)=([-\d.e+]+)", line))
            cells.append(f"{p} n={m['n']} tokmean={m['tokmean']} tokmin={m['tokmin']} rel_rms={m['rel_rms']}")
        print(mm, name, " | ".join(cells), flush=True)
