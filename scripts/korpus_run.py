"""Encodes the corpus with one reader path: korpus_run.py <exe> <mmproj> <outdir> <cpu|gpu> [KEY=VAL ...] [--only name,name] [--repeat N]
Writes <outdir>/<name>.sve and <outdir>/runs.json (ms per encode). GPU: waits until the card holds at most 1,536 MiB."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BILDER = Path(r"build\korpus\bilder")


def gpu_used():
    p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(p.stdout.split()[0])


def main():
    exe, mmproj, out, mode = sys.argv[1:5]
    rest = sys.argv[5:]
    only, repeat, listing, env = None, 1, "korpus.json", dict(os.environ)
    for key in ("STRATA_VIT_FA", "STRATA_VIT_PROF", "STRATA_VIT_FA_UNITS", "STRATA_VIT_CPU"):
        env.pop(key, None)
    i = 0
    while i < len(rest):
        if rest[i] == "--only":
            only = set(rest[i + 1].split(","))
            i += 2
        elif rest[i] == "--tempo":
            listing = "tempo.json"
            i += 1
        elif rest[i] == "--repeat":
            repeat = int(rest[i + 1])
            i += 2
        else:
            k, v = rest[i].split("=", 1)
            env[k] = v
            i += 1
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pictures = [e for e in json.loads((BILDER / listing).read_text()) if only is None or e["name"] in only]
    runs = {}
    for budget in sorted({e["budget"] for e in pictures}):
        if mode == "gpu":
            while gpu_used() > 1536:
                print("GPU busy, waiting", flush=True)
                time.sleep(30)
        args = [exe, "--mmproj", mmproj, "--max-tokens", str(budget), "--threads", "28"] + (["--gpu"] if mode == "gpu" else [])
        log = open(out / f"reader-{budget}.log", "w")
        p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
        ready = p.stdout.readline().strip()
        if not ready.startswith("READY"):
            raise SystemExit(f"reader did not start: {ready!r}, see {log.name}")
        for e in pictures:
            if e["budget"] != budget:
                continue
            times = []
            for _ in range(repeat):
                p.stdin.write(f"ENC {e['file']} {out / (e['name'] + '.sve')}\n")
                p.stdin.flush()
                line = p.stdout.readline().split()
                if not line or line[0] != "OK":
                    raise SystemExit(f"{e['name']}: {line}")
                times.append(float(line[4]))
            runs[e["name"]] = {"tokens": int(line[1]), "nx": int(line[2]), "ny": int(line[3]), "ms": times}
            print(e["name"], line[1], times, flush=True)
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=60)
        log.close()
    old = json.loads((out / "runs.json").read_text()) if (out / "runs.json").exists() else {}
    old.update(runs)
    (out / "runs.json").write_text(json.dumps(old, indent=1))


main()
