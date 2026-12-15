"""Release test: multi-stroke characters drawn the way the browser board draws them.

Reproduces the board pipeline (strokes -> 112x112 pen at 3 px of the 28x28 scale ->
4x4 area average -> max-normalise), runs the exported int8 model from demo/ and
applies the same notebook-line case rule and language mask as index.html.

Run after the notebook:  python -m pytest -q test_strokes.py   (or python test_strokes.py)
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

DEMO = Path(__file__).resolve().parent.parent / "demo"
GUIDE = {"top": 0.20, "mid": 0.46, "base": 0.72, "desc": 0.92}
STROKE28, BOX28 = 3.0, 24


def load():
    meta = json.loads((DEMO / "model.json").read_text(encoding="utf-8"))
    blob = (DEMO / "model.bin").read_bytes()
    layers = []
    for L in meta["layers"]:
        q = np.frombuffer(blob, np.int8, L["n"], L["wq"]).astype(np.float32)
        s = np.frombuffer(blob, np.float32, L["out"], L["ws"])
        b = np.frombuffer(blob, np.float32, L["out"], L["wb"])
        w = (q.reshape(L["out"], -1) * s[:, None])
        if L["type"] == "conv":
            w = w.reshape(L["out"], L["in"], 3, 3)
        layers.append((L, torch.from_numpy(w.copy()), torch.from_numpy(b.copy())))
    return meta, layers


def forward(layers, x):
    x = torch.from_numpy(x).reshape(1, 1, 28, 28)
    for L, w, b in layers:
        if L["type"] == "conv":
            x = F.relu(F.conv2d(x, w, b, padding=1))
            x = F.max_pool2d(x, 2) if L["pool"] else x
        else:
            x = F.linear(x.flatten(1), w, b)
            x = F.relu(x) if L["relu"] else x
    return torch.softmax(x, 1)[0].numpy()


def rasterize(strokes):
    """Same arithmetic as rasterize() in index.html."""
    pts = [p for s in strokes for p in s]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    L = max(max(xs) - min(xs), max(ys) - min(ys), 0.02)
    k = (BOX28 - STROKE28) * 4 / L
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    img = Image.new("L", (112, 112), 0)
    d = ImageDraw.Draw(img)
    r = STROKE28 * 2
    for s in strokes:
        P = [((x - cx) * k + 56, (y - cy) * k + 56) for x, y in s]
        if len(P) > 1:
            d.line(P, fill=255, width=round(STROKE28 * 4), joint="curve")
        for x, y in P:
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    a = np.asarray(img, np.float32).reshape(28, 4, 28, 4).mean((1, 3)) / 255
    return (a / a.max()).astype(np.float32)


def stroke_len(s):
    return sum(math.dist(s[i - 1], s[i]) for i in range(1, len(s)))


def decide(meta, p, strokes, lang):
    classes = meta["classes"]
    p = p.copy()
    if lang == "en":
        p[62:] = 0
        p /= p.sum()
    lens = [stroke_len(s) for s in strokes]
    main = [s for s, l in zip(strokes, lens) if l >= 0.35 * max(lens)]
    top = min(y for s in main for _, y in s)
    bot = max(y for s in main for _, y in s)
    upper_x = top < GUIDE["mid"] - 0.35 * (GUIDE["mid"] - GUIDE["top"])
    lower_d = bot > GUIDE["base"] + 0.35 * (GUIDE["desc"] - GUIDE["base"])
    for pair, upper in [(pr, upper_x) for pr in meta["case_xheight"]] + [(pr, not lower_d) for pr in meta["case_descender"]]:
        lo, up = classes.index(pair[0]), classes.index(pair[1])
        s = p[lo] + p[up]
        p[up], p[lo] = (s, 0) if upper else (0, s)
    order = np.argsort(-p)
    return [classes[i] for i in order[:3]], p[order[0]]


def arc(cx, cy, rx, ry, a0, a1, n=24):
    return [(cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a)))
            for a in np.linspace(a0, a1, n)]


# Characters drawn with separate strokes that do not quite touch, like with a mouse.
CASES = {
    "A": [[(.30, .72), (.49, .21)], [(.51, .21), (.70, .72)], [(.40, .53), (.60, .53)]],
    "E": [[(.35, .20), (.35, .72)], [(.37, .20), (.65, .20)], [(.37, .46), (.60, .46)], [(.37, .72), (.65, .72)]],
    "H": [[(.32, .20), (.32, .72)], [(.68, .20), (.68, .72)], [(.34, .46), (.66, .46)]],
    "4": [[(.60, .20), (.32, .55), (.72, .55)], [(.58, .32), (.58, .72)]],
    "7": [[(.32, .20), (.68, .20)], [(.67, .22), (.45, .72)]],
    "t": [[(.50, .22), (.50, .66), (.58, .72)], [(.40, .40), (.62, .40)]],
    "F": [[(.36, .20), (.36, .72)], [(.38, .20), (.66, .20)], [(.38, .45), (.60, .45)]],
    "x": [[(.38, .48), (.62, .72)], [(.62, .48), (.38, .72)]],
    "X": [[(.32, .20), (.68, .72)], [(.68, .20), (.32, .72)]],
    "ç": [arc(.50, .59, .11, .12, 40, 320), [(.50, .73), (.53, .79), (.46, .86)]],
    "ã": [arc(.48, .60, .10, .12, 0, 360), [(.59, .48), (.59, .72)],
          [(.38, .38), (.44, .34), (.50, .38), (.56, .42), (.62, .37)]],
    "é": [[(.38, .60), (.62, .60)] + arc(.50, .60, .12, .12, 0, -300)[1:], [(.48, .40), (.56, .32)]],
}


def run(verbose=True):
    meta, layers = load()
    results = []
    for target, strokes in CASES.items():
        p = forward(layers, rasterize(strokes))
        lang = "pt" if target in "çãé" else "en"
        top3, conf = decide(meta, p, strokes, lang)
        results.append((target, top3, conf))
        if verbose:
            mark = "ok " if top3[0] == target else ("top3" if target in top3 else "MISS")
            print(f"{mark:4s} {target}: {' '.join(top3)}  ({conf:.0%})")
    return results


def test_multi_stroke_characters():
    res = run(verbose=False)
    top1 = sum(t == top3[0] for t, top3, _ in res)
    top3 = sum(t in top3 for t, top3, _ in res)
    assert top3 == len(res), [r for r in res if r[0] not in r[1]]
    assert top1 >= len(res) - 2


if __name__ == "__main__":
    run()
