"""genauigkeit.py <strata-vision.exe> <compare.exe> <tag> [--titel TEXT] [--md DATEI] [--dry-run [--alt fa0,fa1-end]]
Kodiert alle Bilder aus bilder/korpus.json je mmproj als fa0 (STRATA_VIT_FA=0) und fa1 (=1) über korpus_run.py
(ein Reader je Pfad, mmproj und Token-Budget) nach out/<mm>/<tag>-fa0 und out/<mm>/<tag>-fa1, vergleicht beide gegen
out/<mm>/cpu und schreibt eine Markdown-Tabelle (Standard: GENAUIGKEIT.md). Fehlende CPU-Referenzen werden vorher auf der
CPU ergänzt. --dry-run kodiert nichts: prüft Dateien, zeigt die Befehle und rechnet die Tabelle aus den Ordnern von --alt."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

K = Path(r"build\korpus")
MMPROJ = {"qwen4": r"models\qwen4\mmproj-F16.gguf",
          "ornith": r"models\ornith\mmproj-Ornith-1.5-35B-BF16.gguf"}
METRIKEN = ("tokmean", "tokmin", "rel_rms")


def argumente():
    args = sys.argv[1:]
    opts = {"titel": "", "md": str(K / "GENAUIGKEIT.md"), "alt": "fa0,fa1-end", "dry": False}
    pos = []
    i = 0
    while i < len(args):
        if args[i] == "--dry-run":
            opts["dry"] = True
            i += 1
        elif args[i] in ("--titel", "--md", "--alt"):
            opts[args[i][2:]] = args[i + 1]
            i += 2
        else:
            pos.append(args[i])
            i += 1
    if len(pos) != 3:
        raise SystemExit(__doc__)
    return pos[0], pos[1], pos[2], opts


def pruefen(exe, compare, bilder):
    fehlt = [p for p in [exe, compare, *MMPROJ.values(), *(b["file"] for b in bilder)] if not Path(p).exists()]
    if fehlt:
        raise SystemExit("fehlt: " + ", ".join(fehlt))


def korpus_run(exe, mm, ordner, modus, extra, log, dry):
    cmd = [sys.executable, "-B", str(K / "korpus_run.py"), exe, MMPROJ[mm], str(K / "out" / mm / ordner), modus] + extra
    print(" ".join(cmd), ">", log, flush=True)
    if dry:
        return
    start = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"  {mm} {ordner} rc={rc} {time.time() - start:.0f} s", flush=True)
    if rc:
        raise SystemExit(f"korpus_run fehlgeschlagen, siehe {log}")


def cpu_ergaenzen(exe, bilder, dry):
    for mm in MMPROJ:
        fehlt = [b["name"] for b in bilder if not (K / "out" / mm / "cpu" / (b["name"] + ".sve")).exists()]
        print(f"CPU-Referenzen {mm}: {len(bilder) - len(fehlt)} von {len(bilder)} da", flush=True)
        if fehlt:
            korpus_run(exe, mm, "cpu", "cpu", ["--only", ",".join(fehlt)], K / f"cpu-{mm}-ergaenzt.log", dry)


def vergleich(compare, a, b):
    zeile = subprocess.run([compare, str(a), str(b)], capture_output=True, text=True).stdout
    m = dict(re.findall(r"(\w+)=([-\d.e+]+)", zeile))
    if "rel_rms" not in m:
        raise SystemExit(f"compare {a} {b}: {zeile!r}")
    return {"n": int(m["n"]), "tokmean": float(m["tokmean"]), "tokmin": float(m["tokmin"]), "rel_rms": float(m["rel_rms"])}


def schlechter(f1, f0):
    s = []
    if f1["rel_rms"] > f0["rel_rms"]:
        s.append("rel_rms")
    if f1["tokmean"] < f0["tokmean"]:
        s.append("tokmean")
    if f1["tokmin"] < f0["tokmin"]:
        s.append("tokmin")
    return s


def zeilen(compare, bilder, p0, p1):
    rows = []
    for mm in MMPROJ:
        for b in bilder:
            ref = K / "out" / mm / "cpu" / (b["name"] + ".sve")
            s0, s1 = (K / "out" / mm / p / (b["name"] + ".sve") for p in (p0, p1))
            if not (ref.exists() and s0.exists() and s1.exists()):
                raise SystemExit(f"fehlt SVE für {mm}/{b['name']}")
            with Image.open(b["file"]) as img:
                w, h = img.size
            f0, f1 = vergleich(compare, ref, s0), vergleich(compare, ref, s1)
            rows.append({"mm": mm, "name": b["name"], "px": f"{w}x{h}", "n": f0["n"], "fa0": f0, "fa1": f1,
                         "schlechter": schlechter(f1, f0)})
    return rows


def zelle(c):
    return f"{c['tokmean']:.6f} | {c['tokmin']:.6f} | {c['rel_rms']:.5f}"


def zusammenfassung(rows):
    out = ["| mmproj | Pfad | Mittel tokmean | Mittel tokmin | Mittel rel_rms | schlechtester tokmean | schlechtester tokmin | schlechtester rel_rms |",
           "|---|---|---:|---:|---:|---|---|---|"]
    for mm in MMPROJ:
        r = [x for x in rows if x["mm"] == mm]
        for p in ("fa0", "fa1"):
            mean = {k: sum(x[p][k] for x in r) / len(r) for k in METRIKEN}
            lo_mean = min(r, key=lambda x: x[p]["tokmean"])
            lo_min = min(r, key=lambda x: x[p]["tokmin"])
            hi_rms = max(r, key=lambda x: x[p]["rel_rms"])
            out.append(f"| {mm} | {p} | {mean['tokmean']:.6f} | {mean['tokmin']:.6f} | {mean['rel_rms']:.5f} | "
                       f"{lo_mean[p]['tokmean']:.6f} ({lo_mean['name']}) | {lo_min[p]['tokmin']:.6f} ({lo_min['name']}) | "
                       f"{hi_rms[p]['rel_rms']:.5f} ({hi_rms['name']}) |")
    return out


def markdown(rows, titel, p0, p1):
    out = [f"# Genauigkeit fa0 / fa1 gegen CPU", "", titel, "",
           f"Ordner: `out/<mm>/{p0}` (fa0, cuBLAS) und `out/<mm>/{p1}` (fa1, Kernel), Referenz `out/<mm>/cpu`. "
           "tokmean/tokmin: Kosinus je Token (Mittel/Minimum), rel_rms: relativer RMS-Fehler. "
           "Markierung: Metriken, in denen fa1 schlechter liegt als fa0; rel_rms-Faktor = fa1/fa0.", "",
           "## Zusammenfassung", ""]
    out += zusammenfassung(rows)
    out += [""]
    for mm in MMPROJ:
        r = [x for x in rows if x["mm"] == mm]
        for m in METRIKEN:
            bad = [x["name"] for x in r if m in x["schlechter"]]
            out.append(f"- {mm}, fa1 schlechter als fa0 in {m}: {len(bad)} von {len(r)}" + (f" ({', '.join(bad)})" if bad else ""))
    out += ["", "## Alle Bilder", "",
            "| Bild | Pixel | Token | mmproj | fa0 tokmean | fa0 tokmin | fa0 rel_rms | fa1 tokmean | fa1 tokmin | fa1 rel_rms | rel_rms fa1/fa0 | fa1 schlechter |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for x in rows:
        faktor = x["fa1"]["rel_rms"] / x["fa0"]["rel_rms"] if x["fa0"]["rel_rms"] else float("nan")
        mark = "**" + ", ".join(x["schlechter"]) + "**" if x["schlechter"] else ""
        out.append(f"| {x['name']} | {x['px']} | {x['n']} | {x['mm']} | {zelle(x['fa0'])} | {zelle(x['fa1'])} | {faktor:.3f} | {mark} |")
    return "\n".join(out) + "\n"


def main():
    exe, compare, tag, opts = argumente()
    bilder = json.loads((K / "bilder" / "korpus.json").read_text())
    pruefen(exe, compare, bilder)
    cpu_ergaenzen(exe, bilder, opts["dry"])
    for mm in MMPROJ:
        for fa in ("0", "1"):
            korpus_run(exe, mm, f"{tag}-fa{fa}", "gpu", [f"STRATA_VIT_FA={fa}"], K / f"gpu-{mm}-{tag}-fa{fa}.log", opts["dry"])
    p0, p1 = opts["alt"].split(",") if opts["dry"] else (f"{tag}-fa0", f"{tag}-fa1")
    md = markdown(zeilen(compare, bilder, p0, p1), opts["titel"], p0, p1)
    if opts["dry"]:
        print(md)
        return
    Path(opts["md"]).write_text(md, encoding="utf-8")
    print("geschrieben:", opts["md"])


main()
