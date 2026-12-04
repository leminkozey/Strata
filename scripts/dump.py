"""Dumps layers 0, 13 and 26 (q, k, v, cuBLAS attention output) of chosen pictures with exp.exe, then runs the harness on them."""
import subprocess
import sys
from pathlib import Path

K = Path(r"build\korpus")
MMPROJ = {"qwen4": r"models\qwen4\mmproj-F16.gguf", "ornith": r"models\ornith\mmproj-Ornith-1.5-35B-BF16.gguf"}
for spec in sys.argv[1:]:
    mm, name = spec.split("/")
    d = K / "dump" / mm / name
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "L26.bin").exists():
        subprocess.run([sys.executable, "-B", str(K / "korpus_run.py"), str(K / "exe" / "exp.exe"), MMPROJ[mm], str(d), "gpu", "--only", name,
                        "STRATA_VIT_FA=0", f"STRATA_FA_DUMP={d}"], check=True, stdout=subprocess.DEVNULL)
    files = [str(d / f"L{li}.bin") for li in (0, 13, 26)]
    out = subprocess.run([str(K / "harness" / "attn_harness.exe")] + files, capture_output=True, text=True).stdout
    (d / "harness.txt").write_text(out)
    print(f"== {mm} {name}\n{out}", flush=True)
