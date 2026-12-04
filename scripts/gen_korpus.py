"""Synthetic, seeded test pictures for the fused attention check. Writes <out>/<name>.png|jpg and korpus.json (name, file, budget)."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(sys.argv[1])
TEMPO = len(sys.argv) > 2 and sys.argv[2] == "tempo"
FONTS = "C:/Windows/Fonts/"


def font(name, size):
    return ImageFont.truetype(FONTS + name, size)


def words(rng, n):
    syll = ["ka", "lo", "mi", "ter", "an", "do", "vi", "sel", "ra", "en", "tu", "po", "ex", "qu", "is", "ber", "nor", "ta"]
    return " ".join("".join(rng.choice(syll, rng.integers(1, 4))) for _ in range(n))


def ui(w, h, seed, dark):
    rng = np.random.default_rng(seed)
    bg, panel, fg, accent, line = ("#1e1f24", "#2a2c33", "#d7dae0", "#4f8cff", "#3a3d46") if dark else ("#f6f7f9", "#ffffff", "#1d2330", "#2f6fec", "#d5dae3")
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    f, fb = font("segoeui.ttf", 15), font("segoeuib.ttf", 18)
    d.rectangle((0, 0, w, 44), fill=panel)
    d.text((16, 11), "Workspace  /  " + words(rng, 2), font=fb, fill=fg)
    d.rectangle((0, 44, 220, h), fill=panel)
    for i in range(18):
        y = 64 + 34 * i
        if i == 3:
            d.rounded_rectangle((8, y - 6, 212, y + 24), 6, fill=accent)
        d.text((24, y), words(rng, 2).title(), font=f, fill="#ffffff" if i == 3 else fg)
    for c in range(3):
        for r in range(3):
            x0, y0 = 240 + c * (w - 260) // 3, 64 + r * (h - 84) // 3
            x1, y1 = x0 + (w - 260) // 3 - 16, y0 + (h - 84) // 3 - 16
            d.rounded_rectangle((x0, y0, x1, y1), 10, fill=panel, outline=line)
            d.text((x0 + 14, y0 + 12), words(rng, 3).title(), font=fb, fill=fg)
            for k in range(4):
                d.text((x0 + 14, y0 + 44 + 22 * k), words(rng, 5), font=f, fill=fg)
            d.rounded_rectangle((x1 - 110, y1 - 40, x1 - 14, y1 - 12), 6, fill=accent)
            d.text((x1 - 96, y1 - 36), "Open", font=f, fill="#ffffff")
    return im


def code(w, h, seed, dark):
    rng = np.random.default_rng(seed)
    bg, gutter, fg = ("#1e1e1e", "#252526", "#d4d4d4") if dark else ("#ffffff", "#f3f3f3", "#1f1f1f")
    colors = ["#569cd6", "#ce9178", "#4ec9b0", "#c586c0", "#6a9955", "#dcdcaa"] if dark else ["#0000ff", "#a31515", "#267f99", "#af00db", "#008000", "#795e26"]
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    f = font("consola.ttf", 14)
    d.rectangle((0, 0, 52, h), fill=gutter)
    kws = ["const", "return", "if", "for", "while", "auto", "void", "int", "float", "struct", "template", "namespace"]
    for i, y in enumerate(range(8, h - 18, 19)):
        d.text((8, y), f"{i + 1:4d}", font=f, fill="#858585")
        x = 64 + 28 * int(rng.integers(0, 5))
        for _ in range(int(rng.integers(2, 9))):
            tok = rng.choice(kws) if rng.random() < 0.3 else words(rng, 1) + rng.choice(["(", ")", ";", " =", ",", "->", "[i]", ""])
            d.text((x, y), tok, font=f, fill=colors[int(rng.integers(0, len(colors)))] if rng.random() < 0.5 else fg)
            x += int(d.textlength(tok + " ", font=f))
            if x > w - 40:
                break
    return im


def table(w, h, seed):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), "#ffffff")
    d = ImageDraw.Draw(im)
    f, fb = font("arial.ttf", 13), font("arialbd.ttf", 13)
    cols = 9
    cw = (w - 20) // cols
    for r, y in enumerate(range(10, h - 22, 22)):
        if r == 0:
            d.rectangle((10, y, w - 10, y + 22), fill="#dde6f3")
        elif r % 2 == 0:
            d.rectangle((10, y, w - 10, y + 22), fill="#f5f7fa")
        for c in range(cols):
            text = words(rng, 1).title() if r == 0 else (f"{rng.normal(0, 5000):,.2f}" if c > 1 else words(rng, 1))
            d.text((16 + c * cw, y + 4), text, font=fb if r == 0 else f, fill="#202020" if rng.random() > 0.1 else "#c62828")
        d.line((10, y + 22, w - 10, y + 22), fill="#c8cfd9")
    for c in range(cols + 1):
        d.line((10 + c * cw, 10, 10 + c * cw, h - 22), fill="#c8cfd9")
    return im


def chart(w, h, seed):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), "#ffffff")
    d = ImageDraw.Draw(im)
    f = font("arial.ttf", 14)
    x0, y0, x1, y1 = 80, 40, w - 40, h - 60
    for i in range(6):
        y = y1 - i * (y1 - y0) // 5
        d.line((x0, y, x1, y), fill="#e0e0e0")
        d.text((20, y - 8), f"{i * 20}", font=f, fill="#444444")
    d.line((x0, y0, x0, y1), fill="#000000", width=2)
    d.line((x0, y1, x1, y1), fill="#000000", width=2)
    n = 24
    for i in range(n):
        bx = x0 + 10 + i * (x1 - x0 - 20) // n
        v = rng.uniform(0.1, 0.9)
        d.rectangle((bx, y1 - v * (y1 - y0), bx + (x1 - x0) // n - 10, y1), fill="#90caf9")
    for color in ("#e53935", "#43a047", "#8e24aa"):
        pts = np.cumsum(rng.normal(0, 0.05, 60)) + rng.uniform(0.3, 0.7)
        pts = np.clip(pts, 0.02, 0.98)
        xy = [(x0 + k * (x1 - x0) / 59, y1 - p * (y1 - y0)) for k, p in enumerate(pts)]
        d.line(xy, fill=color, width=3)
    d.text((x0, 10), "Quarterly " + words(rng, 3), font=font("arialbd.ttf", 18), fill="#000000")
    return im


def dense_text(w, h, seed):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), "#fffdf7")
    d = ImageDraw.Draw(im)
    f = font("arial.ttf", 9)
    for y in range(4, h - 10, 11):
        d.text((6, y), words(rng, 60), font=f, fill="#111111")
    return im


def scene(w, h, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = np.stack([90 + 100 * yy / h, 140 + 80 * yy / h, 230 - 40 * yy / h], -1)
    img = sky.copy()
    for k in range(3):
        ridge = h * (0.45 + 0.12 * k) + np.cumsum(rng.normal(0, 3, w))
        mask = yy > ridge[None, :]
        shade = np.array([60 - 15 * k, 90 - 20 * k, 70 - 15 * k], np.float32) + 40 * (1 - yy / h)[..., None]
        img = np.where(mask[..., None], shade, img)
    sun = ((xx - 0.75 * w) ** 2 + (yy - 0.2 * h) ** 2) < (0.06 * w) ** 2
    img[sun] = (255, 236, 170)
    img += rng.normal(0, 6, img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    return im.filter(ImageFilter.GaussianBlur(0.8))


def blobs(w, h, seed):
    rng = np.random.default_rng(seed)
    img = rng.normal(128, 40, (h // 8, w // 8, 3))
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(6))
    a = np.asarray(im).astype(np.float32) + rng.normal(0, 12, (h, w, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def shapes(w, h, seed):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), "#f0ead6")
    d = ImageDraw.Draw(im)
    for _ in range(60):
        x, y, s = rng.integers(0, w), rng.integers(0, h), rng.integers(20, 160)
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        kind = rng.integers(0, 3)
        if kind == 0:
            d.ellipse((x, y, x + s, y + s), fill=color)
        elif kind == 1:
            d.rectangle((x, y, x + s, y + s // 2), fill=color)
        else:
            d.polygon([(x, y), (x + s, y + s // 3), (x + s // 3, y + s)], fill=color)
    return im


def checker(w, h, cell, colors=("#000000", "#ffffff")):
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((yy // cell + xx // cell) % 2).astype(bool)
    a = np.where(m[..., None], np.array(Image.new("RGB", (1, 1), colors[1]))[0, 0], np.array(Image.new("RGB", (1, 1), colors[0]))[0, 0])
    return Image.fromarray(a.astype(np.uint8))


def stripes(w, h, period):
    xx = np.arange(w)
    row = np.where((xx // (period // 2)) % 2 == 0, 230, 30).astype(np.uint8)
    a = np.repeat(np.repeat(row[None, :, None], h, 0), 3, 2)
    a[..., 0] = np.where((xx // (period // 2)) % 2 == 0, 240, 200)[None, :]
    return Image.fromarray(a)


def desktop(w, h, seed):
    im = scene(w, h, seed)
    d = ImageDraw.Draw(im)
    win = ui(int(w * 0.6), int(h * 0.6), seed + 1, False)
    term = code(int(w * 0.4), int(h * 0.45), seed + 2, True)
    im.paste(win, (int(w * 0.05), int(h * 0.08)))
    im.paste(term, (int(w * 0.55), int(h * 0.45)))
    d.rectangle((0, h - 40, w, h), fill="#202020")
    for i in range(12):
        d.rounded_rectangle((20 + 44 * i, h - 34, 48 + 44 * i, h - 6), 6, fill=("#3d7eff", "#e8a33d", "#3dbb6e", "#d9534f")[i % 4])
    return im


def low_contrast(w, h, seed):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), "#0b0b0c")
    d = ImageDraw.Draw(im)
    f = font("segoeui.ttf", 16)
    for y in range(10, h - 20, 22):
        d.text((12, y), words(rng, 14), font=f, fill="#1c1c1f")
    return im


def dot(w, h):
    im = Image.new("RGB", (w, h), "#ffffff")
    ImageDraw.Draw(im).ellipse((w // 2 - 6, h // 2 - 6, w // 2 + 6, h // 2 + 6), fill="#ff0000")
    return im


def bars(w, h):
    colors = ["#ffffff", "#ffff00", "#00ffff", "#00ff00", "#ff00ff", "#ff0000", "#0000ff", "#000000"]
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    for i, c in enumerate(colors):
        d.rectangle((i * w // 8, 0, (i + 1) * w // 8, h), fill=c)
    return im


def noise(w, h, seed):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


def doc_page(w, h, seed):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), "#ffffff")
    d = ImageDraw.Draw(im)
    fh, f = font("georgiab.ttf", 34), font("georgia.ttf", 17)
    y = 60
    while y < h - 60:
        if rng.random() < 0.12:
            d.text((120, y), words(rng, 4).title(), font=fh, fill="#111111")
            y += 56
            continue
        d.text((120, y), words(rng, 22), font=f, fill="#222222")
        y += 26
    return im


PICTURES = [
    ("ui-hell", lambda: ui(1440, 900, 1, False), 4096),
    ("ui-dunkel", lambda: ui(1440, 900, 2, True), 4096),
    ("code-dunkel", lambda: code(1600, 1000, 3, True), 4096),
    ("code-hell", lambda: code(1280, 800, 4, False), 4096),
    ("tabelle", lambda: table(1400, 1000, 5), 4096),
    ("diagramm", lambda: chart(1200, 800, 6), 4096),
    ("fliesstext-klein", lambda: dense_text(1600, 1200, 7), 4096),
    ("szene-verlauf", lambda: scene(1536, 1024, 8), 4096),
    ("rauschflecken", lambda: blobs(1024, 1024, 9), 4096),
    ("formen", lambda: shapes(1024, 768, 10), 4096),
    ("einfarbig-grau", lambda: Image.new("RGB", (1024, 1024), "#808080"), 4096),
    ("einfarbig-weiss", lambda: Image.new("RGB", (800, 600), "#ffffff"), 4096),
    ("schach-32", lambda: checker(1024, 1024, 32), 4096),
    ("schach-8", lambda: checker(1024, 1024, 8), 4096),
    ("streifen-16", lambda: stripes(1280, 720, 16), 4096),
    ("winzig-64", lambda: noise(64, 64, 11), 4096),
    ("klein-200x120", lambda: ui(800, 480, 12, False).resize((200, 120), Image.LANCZOS), 4096),
    ("breit-3000x300", lambda: code(3000, 300, 13, False), 4096),
    ("hoch-300x3000", lambda: table(300, 3000, 14), 4096),
    ("desktop-1080p", lambda: desktop(1920, 1080, 15), 4096),
    ("desktop-4k-b4096", lambda: desktop(3840, 2160, 16), 4096),
    ("desktop-4k-b8192", lambda: desktop(3840, 2160, 16), 8192),
    ("szene-jpeg-q15", lambda: scene(1280, 960, 17), 4096),
    ("rauschen", lambda: noise(768, 768, 18), 4096),
    ("dunkel-kontrastarm", lambda: low_contrast(1024, 768, 19), 4096),
    ("punkt-auf-weiss", lambda: dot(1024, 1024), 4096),
    ("farbbalken", lambda: bars(1280, 720), 4096),
    ("dokument-2048", lambda: doc_page(2048, 2048, 20), 4096),
]

if TEMPO:
    PICTURES = [
        ("tempo-1024", lambda: desktop(1024, 1024, 21), 1024),
        ("tempo-1080p", lambda: desktop(1920, 1080, 22), 2048),
        ("tempo-4096", lambda: desktop(2048, 2048, 23), 4096),
        ("tempo-8192", lambda: desktop(4096, 2048, 24), 8192),
        ("tempo-16384", lambda: desktop(4096, 4096, 25), 16384),
    ]
OUT.mkdir(parents=True, exist_ok=True)
index = []
made = {}
for name, make, budget in PICTURES:
    jpeg = name.endswith("jpeg-q15")
    path = OUT / (name + (".jpg" if jpeg else ".png"))
    key = name.replace("-b4096", "").replace("-b8192", "")
    if key not in made:
        im = make().convert("RGB")
        if jpeg:
            im.save(path, quality=15)
        else:
            im.save(path)
        made[key] = path
    else:
        path = made[key]
    index.append({"name": name, "file": str(path), "budget": budget})
    print(name, path.name, Image.open(path).size, budget)
(OUT / ("tempo.json" if TEMPO else "korpus.json")).write_text(json.dumps(index, indent=1))
