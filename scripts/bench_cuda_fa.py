#!/usr/bin/env python3
"""Compare CUDA attention paths on generated screenshots only. Starts GPU readers unless --generate-only.

Paths: fa0 and fa1 of --helper (STRATA_VIT_FA=0 / 1); optionally an older reader as the baseline (--baseline-helper,
run without STRATA_VIT_FA) and fa1 with the old launch split (--old-split: STRATA_VIT_FA_UNITS=2^29). Each path runs
in its own reader: one discarded encode, three timed ones, then the same again with STRATA_VIT_PROF=1. Writes raw runs
to results.json and, with --markdown, a table of timings / memory and one of the SVE comparisons. Pictures come from
Pillow, or ready-made from --images (synthetic-fa-<case>.png at the case's size). See README-CUDA-ATTENTION.md.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import re
import statistics
import struct
import subprocess
import threading
import time

# case: picture width, height and the image tokens it gives (patch 16, merge 2: a token is 32 x 32 pixels)
CASES = {
    "1024": (1024, 1024, 1024),
    "1080p": (1920, 1080, 2040),  # 1920 x 1088 after smart_resize: 8,160 patches, a ragged last 64-query tile
    "4096": (2048, 2048, 4096),
    "8192": (4096, 2048, 8192),
    "16384": (4096, 4096, 16384),
}
GATE_COSINE = 0.9999
OLD_UNITS = 1 << 29
# (a, b, gate): the SVE comparisons made when both paths ran
COMPARISONS = (("fa0", "fa1", True), ("base", "fa0", False), ("base", "fa1", False), ("fa1", "fa1-split29", False))


def max_tokens(case):
    """the reader's --max-tokens for a case: its tokens rounded up to 1,024"""
    return (CASES[case][2] + 1023) // 1024 * 1024


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"{path} is not a PNG file")
    return struct.unpack(">II", head[16:24])


def make_images(out, cases, font_path=None):
    from PIL import Image, ImageDraw, ImageFont
    fonts = [font_path] if font_path else [
        "C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    font = None
    for path in fonts:
        if path and Path(path).is_file():
            font = ImageFont.truetype(path, 16)
            break
    if font is None:
        raise SystemExit("A 16 px TrueType font is required; pass --font /path/to/font.ttf")
    pictures = {}
    for case in cases:
        w, h, tokens = CASES[case]
        im = Image.new("RGB", (w, h), "#f4f6fa")
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, w, 52), fill="#172238")
        d.text((20, 17), f"Synthetic screenshot | {case} | {tokens} tokens | 16 px text", font=font, fill="white")
        for col, x in enumerate(range(16, w-200, 400)):
            d.rectangle((x, 68, min(x+380, w-16), h-16), fill="white", outline="#b6c4da")
            for row, y in enumerate(range(82, h-32, 24)):
                code = (7919*row+104729*col+17*tokens) % 1000000
                text = f"{row:03d}  Item {col:02d} / code {code:06d}"
                if row % 9 == 0:
                    d.rectangle((x+4, y-2, min(x+376, w-20), y+20), fill="#deebff")
                d.text((x+10, y), text, font=font, fill="#142033")
        path = (out / f"synthetic-fa-{case}.png").resolve()
        im.save(path)
        pictures[case] = path
    return pictures


def pictures_from(folder, cases):
    """ready-made pictures (synthetic-fa-<case>.png), each checked against its case's size"""
    pictures = {}
    for case in cases:
        path = (Path(folder) / f"synthetic-fa-{case}.png").resolve()
        if not path.is_file():
            raise SystemExit(f"missing picture {path}")
        if png_size(path) != CASES[case][:2]:
            raise SystemExit(f"{path} is {png_size(path)}, case {case} needs {CASES[case][:2]}")
        pictures[case] = path
    return pictures


def smi_memory(pid=None):
    args = ["nvidia-smi", "--format=csv,noheader,nounits"]
    args += ["--query-compute-apps=pid,used_memory"] if pid else ["--id=0", "--query-gpu=memory.used"]
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=5)
        if p.returncode:
            return None
        if pid:
            for line in p.stdout.splitlines():
                fields = [s.strip() for s in line.split(",")]
                if len(fields) == 2 and fields[0] == str(pid) and fields[1].isdigit():
                    return int(fields[1])
            return None
        return int(p.stdout.strip())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def gpu_name():
    try:
        p = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=5)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


class Reader:
    def __init__(self, helper, mmproj, env_over, profile, tokens, log):
        self.log = log
        self.stderr = log.open("w", encoding="utf-8")
        env = dict(os.environ)
        for key in ("STRATA_VIT_FA", "STRATA_VIT_FA_UNITS", "STRATA_VIT_PROF"):
            env.pop(key, None)
        env.update(env_over)
        if profile:
            env["STRATA_VIT_PROF"] = "1"
        self.before_mib = smi_memory()
        self.samples_mib = []
        self.stop = threading.Event()
        self.p = subprocess.Popen([helper, "--mmproj", mmproj, "--gpu", "--max-tokens", str(tokens)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True, env=env)
        self.lines = queue.Queue()
        self.stdout_thread = threading.Thread(target=self._stdout, daemon=True)
        self.stdout_thread.start()
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()
        if not self.line().startswith("READY"):
            self.close()
            raise RuntimeError(f"reader failed to start; see {log}")

    def _stdout(self):
        for line in self.p.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def _monitor(self):
        while not self.stop.is_set():
            sample = smi_memory()
            if sample is not None:
                self.samples_mib.append(sample)
            self.stop.wait(0.25)

    def line(self):
        try:
            value = self.lines.get(timeout=600)
        except queue.Empty:
            raise RuntimeError(f"no answer from the reader in 600 s; see {self.log}") from None
        if value is None:
            raise RuntimeError(f"reader exited ({self.p.poll()}); see {self.log}")
        return value

    def encode(self, image, sve):
        self.p.stdin.write(f"ENC {image} {sve}\n")
        self.p.stdin.flush()
        line = self.line()
        fields = line.split()
        if not fields or fields[0] != "OK":
            raise RuntimeError(f"encode failed: {line}; see {self.log}")
        return {"tokens": int(fields[1]), "nx": int(fields[2]), "ny": int(fields[3]), "ms": float(fields[4])}

    def close(self):
        try:
            if self.p.poll() is None:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
                self.p.wait(timeout=30)
        finally:
            if self.p.poll() is None:
                self.p.kill()
                self.p.wait()
            self.stop.set()
            self.monitor.join(timeout=10)
            self.stdout_thread.join(timeout=10)
            self.stderr.close()


def parse_profile(log):
    layers, allocations, totals, longest = [], [], [], []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"vit-prof layer=(\d+) N=(\d+): attention ([\d.]+) ms", line)
        if m:
            layer, patches, ms = int(m[1]), int(m[2]), float(m[3])
            if layer == 0:
                layers.append({"patches": patches, "attention_ms": []})
            layers[-1]["attention_ms"].append(ms)
        m = re.search(r"vit-prof N=(\d+): .*?attention ([\d.]+) \(S product", line)
        if m:
            totals.append(float(m[2]))
        m = re.search(r"vit-prof fa: longest fused-attention launch ([\d.]+) ms", line)
        if m:
            longest.append(float(m[1]))
        m = re.search(r"vit-prof memory: held_bytes=(\d+) score_bytes=(\d+) free_bytes=(\d+) total_bytes=(\d+)", line)
        if m:
            allocations.append(dict(zip(("held", "scores", "free", "total"), map(int, m.groups()))))
    return layers, allocations, totals, longest


def parse_compare(text):
    m = re.search(r"global=([\d.]+) tokmin=([-\d.]+) tokmean=([-\d.]+) maxabs=([-\d.eE+naif]+) rel_rms=([-\d.eE+naif]+)", text)
    if not m:
        return None
    return dict(zip(("global", "tokmin", "tokmean", "maxabs", "rel_rms"), map(float, m.groups())))


def run_path(a, case, image, label, helper, env_over, profile):
    tokens = CASES[case][2]
    log = a.out / f"{case}-{label}{'-prof' if profile else ''}.stderr"
    sve = (a.out / f"{case}-{label}{'-prof' if profile else ''}.sve").resolve()
    reader = Reader(helper, a.mmproj, env_over, profile, max_tokens(case), log)
    try:
        # One discarded encode of this exact size, then three measured repeats.
        discarded = reader.encode(image, sve)
        runs = [reader.encode(image, sve) for _ in range(3)]
        if any(r["tokens"] != tokens for r in [discarded]+runs):
            raise RuntimeError(f"the picture gave {runs[-1]['tokens']} tokens, case {case} expects {tokens}")
        pid_mib = smi_memory(reader.p.pid)
    finally:
        reader.close()
    text = log.read_text(encoding="utf-8", errors="replace")
    fused = "vit-fa: fused attention on (CUDA" in text
    if env_over.get("STRATA_VIT_FA") == "1" and not fused:
        raise RuntimeError(f"STRATA_VIT_FA=1 but the reader did not select the fused attention; see {log}")
    if env_over.get("STRATA_VIT_FA") != "1" and fused:
        raise RuntimeError(f"the fused attention ran without STRATA_VIT_FA=1; see {log}")
    peak = max(reader.samples_mib, default=None)
    result = {"discarded": discarded, "runs": runs, "median_ms": statistics.median(r["ms"] for r in runs),
              "pid_mib": pid_mib, "device_before_mib": reader.before_mib, "sampled_device_peak_mib": peak,
              "peak_delta_mib": peak - reader.before_mib if peak is not None and reader.before_mib is not None else None}
    if profile:
        layers, allocations, totals, longest = parse_profile(log)
        # The reader profiles its warm-up, then our discarded run, then three repeats.  Readers older than the
        # fused CUDA attention print only the totals, not the per-layer lines.
        last = layers[-3:]
        if len(totals) < 3 or (layers and (len(last) != 3 or len({len(r["attention_ms"]) for r in last}) != 1)):
            raise RuntimeError(f"missing/inconsistent profiles in {log}")
        result["layer_median_ms"] = [statistics.median(v) for v in zip(*(r["attention_ms"] for r in last))] if layers else None
        result["attention_median_ms"] = statistics.median(totals[-3:])
        result["longest_fa_launch_ms"] = max(longest[-3:]) if longest else None
        result["allocations"] = allocations
    return result


def fmt(value, digits=0):
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def markdown(records, meta):
    out = ["# CUDA fused attention gate", ""]
    out += [f"- {k}: {v}" for k, v in meta.items()]
    out += ["", "## Encode time and memory", "",
            "Encode: reader's time per picture (read, prepare, encode, write), median of 3 after one discarded run. "
            "PROF: the same with STRATA_VIT_PROF=1 (synchronised stages). VRAM: nvidia-smi peak minus the reading "
            "before the reader started (0.25 s samples).", "",
            "| case | tokens | patches | path | encode ms | runs ms | vs fa0 | encode ms PROF | attention ms PROF | "
            "longest FA launch ms | VRAM peak +MiB | reader MiB |",
            "|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    errors = []
    for rec in records:
        fa0 = rec["paths"].get("fa0", {}).get("encode", {}).get("median_ms")
        for label, path in rec["paths"].items():
            enc, prof = path.get("encode", {}), path.get("profile", {})
            for key in ("encode", "profile"):
                if "error" in path.get(key, {}):
                    errors.append(f"{rec['case']} {label} {key}: {path[key]['error']}")
            held = (prof.get("allocations") or [{}])[-1].get("held")
            ratio = fa0 / enc["median_ms"] if fa0 and enc.get("median_ms") else None
            runs = " / ".join(fmt(r["ms"]) for r in enc.get("runs", [])) or "-"
            out.append(f"| {rec['case']} | {rec['tokens']} | {4 * rec['tokens']} | {label} | {fmt(enc.get('median_ms'))} | {runs} | "
                       f"{fmt(ratio, 2)} | {fmt(prof.get('median_ms'))} | {fmt(prof.get('attention_median_ms'), 1)} | "
                       f"{fmt(prof.get('longest_fa_launch_ms'), 1)} | {fmt(enc.get('peak_delta_mib'))} | "
                       f"{fmt(held / 1048576 if held else None)} |")
    out += ["", "## Accuracy (SVE files, per-token cosine)", "",
            f"Gate: mean per-token cosine of fa1 against fa0 >= {GATE_COSINE} for every case.", "",
            "| case | A | B | tokmean | tokmin | maxabs | rel_rms | gate |", "|---|---|---|---:|---:|---:|---:|---|"]
    for rec in records:
        for cmp in rec["compare"]:
            if "error" in cmp:
                errors.append(f"{rec['case']} compare {cmp['a']} {cmp['b']}: {cmp['error']}")
                continue
            gate = ("PASS" if cmp["passed"] else "FAIL") if cmp["gate"] else ""
            out.append(f"| {rec['case']} | {cmp['a']} | {cmp['b']} | {cmp['tokmean']:.9f} | {cmp['tokmin']:.9f} | "
                       f"{cmp['maxabs']:.4g} | {cmp['rel_rms']:.4g} | {gate} |")
    if errors:
        out += ["", "## Errors", ""] + [f"- {e}" for e in errors]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--helper", help="the reader to test (strata-vision with the fused CUDA attention)")
    ap.add_argument("--baseline-helper", help="an older reader as a third path, run without STRATA_VIT_FA")
    ap.add_argument("--compare", help="strata-vision-own-compare")
    ap.add_argument("--mmproj")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--markdown", type=Path, help="also write the tables to this file")
    ap.add_argument("--font")
    ap.add_argument("--images", type=Path, help="ready-made synthetic-fa-<case>.png files instead of Pillow")
    ap.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    ap.add_argument("--old-split", action="store_true", help="also run fa1 with STRATA_VIT_FA_UNITS=2^29 (no launch floor)")
    ap.add_argument("--generate-only", action="store_true", help="create synthetic images without starting any GPU process")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pictures = pictures_from(a.images, a.cases) if a.images else make_images(a.out, a.cases, a.font)
    if a.generate_only:
        print(json.dumps({c: str(p) for c, p in pictures.items()}, indent=2))
        return
    if not all((a.helper, a.compare, a.mmproj)):
        ap.error("--helper, --compare and --mmproj are required for GPU runs")
    paths = [("fa0", a.helper, {"STRATA_VIT_FA": "0"}), ("fa1", a.helper, {"STRATA_VIT_FA": "1"})]
    if a.baseline_helper:
        paths.insert(0, ("base", a.baseline_helper, {"STRATA_VIT_FA": "0"}))
    if a.old_split:
        paths.append(("fa1-split29", a.helper, {"STRATA_VIT_FA": "1", "STRATA_VIT_FA_UNITS": str(OLD_UNITS)}))
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "GPU": gpu_name() or "unknown", "helper": a.helper,
            "baseline": a.baseline_helper or "-", "mmproj": a.mmproj, "raw results": a.out.resolve()}
    records, failed = [], False
    try:
        for case, image in pictures.items():
            record = {"case": case, "tokens": CASES[case][2], "picture": str(image), "paths": {}, "compare": []}
            records.append(record)
            for label, helper, env_over in paths:
                record["paths"][label] = {}
                for profile in (False, True):
                    key = "profile" if profile else "encode"
                    try:
                        record["paths"][label][key] = run_path(a, case, image, label, helper, env_over, profile)
                    except Exception as e:  # one broken path must not cost the rest of the GPU window
                        record["paths"][label][key] = {"error": str(e)}
                        failed = True
                print(f"case={case} path={label} encode_ms={record['paths'][label]['encode'].get('median_ms')}", flush=True)
            for name_a, name_b, gate in COMPARISONS:
                if name_a not in record["paths"] or name_b not in record["paths"]:
                    continue
                cmp = {"a": name_a, "b": name_b, "gate": gate}
                p = subprocess.run([a.compare, str((a.out / f"{case}-{name_a}.sve").resolve()),
                                    str((a.out / f"{case}-{name_b}.sve").resolve()), "--worst", "3"], capture_output=True, text=True)
                cmp["output"] = p.stdout.strip()
                values = parse_compare(p.stdout) if p.returncode == 0 else None
                if values is None:
                    cmp["error"] = p.stdout.strip() or p.stderr.strip() or f"exit {p.returncode}"
                    failed |= gate
                else:
                    cmp.update(values)
                    cmp["passed"] = values["tokmean"] >= GATE_COSINE
                    failed |= gate and not cmp["passed"]
                record["compare"].append(cmp)
                print(f"case={case} {name_a} vs {name_b}: {cmp['output'].splitlines()[0] if cmp['output'] else cmp.get('error')}", flush=True)
            (a.out / "results.json").write_text(json.dumps(records, indent=2, default=str)+"\n", encoding="utf-8")
            if a.markdown:
                a.markdown.write_text(markdown(records, meta), encoding="utf-8")
    finally:
        (a.out / "results.json").write_text(json.dumps(records, indent=2, default=str)+"\n", encoding="utf-8")
        if a.markdown:
            a.markdown.write_text(markdown(records, meta), encoding="utf-8")
    if failed:
        raise SystemExit(f"FAIL: an error, or a case below mean per-token cosine {GATE_COSINE} (fa1 against fa0)")


if __name__ == "__main__":
    main()
