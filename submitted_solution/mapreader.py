"""Reader for scanned map-sheet packs (images + guide notes).

Non-generative part (this module): OCR (helpers.image_ocr, RapidOCR) indexes every printed label with its pixel box.
For a question it picks the regions worth reading: map furniture blocks the question needs (key/legend, notes, title
and scale, index), found by OCR anchor words, and the places whose labels the question names (fuzzy match against
the OCR labels). It cuts those regions out at readable resolution. The generative model then reads each crop and
answers from the readings (agent2.map_answer). Simple calculators (scale conversion, even split) are applied to the
model's transcriptions so the arithmetic is exact.
"""
from __future__ import annotations

import base64
import difflib
import io
import re

import numpy as np

import common as C
import helpers as H

IMG_EXT = {".jpg", ".jpeg", ".png"}
DOC_EXT = {".md", ".txt", ".json"}

# (question words that need the block, OCR anchor patterns in priority order, kind)
FURNITURE = [
    (r"\b(fill|colou?r|colou?red|key|legend|roof|stor(?:e)?ys?|symbols?|material|green|yellow|frame|brick|markings?|construction)\b",
     [r"COLORED ?YELLOW", r"^KEY$", r"FIRE ?WALL"], "key"),
    (r"\b(hose|fire[- ]department|hydrants?|pipes?|supply|water ?works|sidewalks?|paved|surface)\b",
     [r"WATER ?FAC", r"FIRE ?DEPART", r"POPULATION"], "notes"),
    (r"\b(scale|inch(?:es)?|copyright|month|which month|date of)\b", [r"SCALE,|SCALE\s*\d", r"COPYRIGHT", r"JULY"], "title"),
    (r"\b(asterisks?)\b", [r"Indicates only one side"], "index note"),
]
_STOP = {"For", "The", "What", "Which", "Where", "When", "How", "Can", "Could", "Are", "Is", "Do", "Does", "Did", "If", "Find", "Give",
         "Please", "Suppose", "Near", "On", "In", "Our", "I", "We", "A", "An", "And", "Or", "Use", "Would", "Should", "Just", "Both",
         "Street", "Streets", "Sheet", "Sheets", "Yes", "No", "May", "Let", "Map", "Inches", "July", "Inch"}


def _k(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def is_map_pack(sids) -> bool:
    exts = [C.src_ext(s) for s in sids]
    return any(e in IMG_EXT for e in exts) and all(e in IMG_EXT | DOC_EXT for e in exts)


def entities(question: str) -> list:
    """Place names the question mentions: quoted labels and capitalised phrases (ordered, de-duplicated)."""
    q = question.replace("“", '"').replace("”", '"')
    out = [m.group(1).strip() for m in re.finditer(r'"([^"]{2,40})"', q)]
    for m in re.finditer(r"\b([A-Z][a-z]+\.?(?:\s+(?:[A-Z][a-z]+\.?|&))*)", q):
        ph = m.group(1).strip(" .")
        words = [w for w in ph.split() if w.strip(".") not in _STOP]
        if words:
            out.append(" ".join(words))
    seen, res = set(), []
    for e in out:
        if _k(e) and _k(e) not in seen and len(_k(e)) >= 4:
            seen.add(_k(e))
            res.append(e)
    return res


def _match(ocr, label):
    """OCR rows matching a label: exact/containing labels score 1, otherwise similarity of the whole label or of its first word."""
    t = _k(label)
    first = _k(label.split()[0]) if label.split() else t
    out = []
    for i, x in enumerate(ocr["k"]):
        if not x:
            continue
        s = difflib.SequenceMatcher(None, t, x).ratio()
        if t in x and len(x) <= 3 * len(t) + 6 and (len(label.split()) >= 2 or len(x) <= len(t) + 3):
            s = 1.0
        elif len(first) >= 4 and (first == x or (x.startswith(first) and len(x) <= len(first) + 3)):
            s = max(s, 0.8)
        out.append((s, i))
    return sorted(out, reverse=True)


def _cluster(ocr, idx, W, Hh, reach=260, cap=(2200, 1500)):
    """Region grown from anchor boxes by adding OCR boxes within `reach` px (map-furniture blocks are dense text)."""
    x0, y0 = min(ocr.x0[i] for i in idx), min(ocr.y0[i] for i in idx)
    x1, y1 = max(ocr.x1[i] for i in idx), max(ocr.y1[i] for i in idx)
    for _ in range(6):
        near = ocr[(ocr.x1 > x0 - reach) & (ocr.x0 < x1 + reach) & (ocr.y1 > y0 - reach) & (ocr.y0 < y1 + reach)]
        nx0, ny0, nx1, ny1 = near.x0.min(), near.y0.min(), near.x1.max(), near.y1.max()
        if (nx1 - nx0) > cap[0] or (ny1 - ny0) > cap[1] or (nx0, ny0, nx1, ny1) == (x0, y0, x1, y1):
            break
        x0, y0, x1, y1 = nx0, ny0, nx1, ny1
    pad = 60
    return (max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(W, int(x1 + pad)), min(Hh, int(y1 + pad)))


def regions(question: str, sids: list, max_regions: int = 6) -> list:
    """Regions to read: dicts(sid, box, kind, label, score)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    imgs = [s for s in sids if C.src_ext(s) in IMG_EXT]
    ocrs = {}
    for s in imgs:
        o = H.image_ocr(s).reset_index(drop=True)
        o["k"] = o.text.astype(str).map(_k)
        W, Hh = Image.open(C.src_path(s)).size
        ocrs[s] = (o, W, Hh)
    out = []
    for qrx, anchors, kind in FURNITURE:
        if not re.search(qrx, question, re.I):
            continue
        found = None
        for arx in anchors:                # first anchor pattern that any sheet has
            for s, (o, W, Hh) in ocrs.items():
                idx = [i for i, t in enumerate(o.text.astype(str)) if re.search(arx, t, re.I)]
                if idx:
                    found = (s, o, W, Hh, idx[0])
                    break
            if found:
                break
        if found:
            s, o, W, Hh, i = found
            out.append({"sid": s, "box": _cluster(o, [i], W, Hh), "kind": kind, "label": kind, "pri": 0, "score": 2.0})
    sheet = re.search(r"(?i)\bsheet (\d+)\b", question)
    for ent in entities(question):
        multi = len(ent.split()) >= 2 or f'"{ent}"' in question.replace("“", '"').replace("”", '"')
        context_only = bool(re.search(rf"(?i)\b(?:near|relative to|of|on|between|and)\s+(?:\w+\s+and\s+)?{re.escape(ent)}(?:\s+and\s+\w+)?\s+(?:streets?|st\b)", question)
                            or re.search(rf"(?i)\bnear {re.escape(ent)} and\b|\band {re.escape(ent)},", question))
        for s, (o, W, Hh) in ocrs.items():
            picked = []
            for sc, i in _match(o, ent):
                if sc < 0.75 or len(picked) == 2:
                    break
                r = o.iloc[i]
                if any(abs(r.cx - p.cx) < 1000 and abs(r.cy - p.cy) < 800 for p in picked):
                    continue
                picked.append(r)
                bw = r.x1 - r.x0
                x1 = r.x0 + max(bw, 300) + (950 if bw > 2.5 * (r.y1 - r.y0) else 450)     # horizontal labels: read rightwards (index leaders)
                box = (max(0, int(r.x0 - 350)), max(0, int(r.cy - 380)), min(W, int(x1)), min(Hh, int(r.cy + 380)))
                pri = (1 if multi else 2) + (len(picked) - 1) + (2 if context_only else 0)
                if sheet and re.search(r"(\d+)\D*$", C.src_name(s)) and re.search(r"(\d+)\D*$", C.src_name(s)).group(1) != sheet.group(1):
                    pri += 1
                out.append({"sid": s, "box": box, "kind": "place", "label": ent, "ocr": str(r.text), "pri": pri, "score": float(sc),
                            "row": {k: float(r[k]) for k in ("x0", "y0", "x1", "y1", "cx", "cy")}})
    # drop near-duplicate crops (same image, heavy overlap); most useful first
    keep = []
    for reg in sorted(out, key=lambda r: (r["pri"], -r["score"])):
        dup = False
        for k in keep:
            if k["sid"] != reg["sid"]:
                continue
            a, b = k["box"], reg["box"]
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            if ix > 0.6 * (b[2] - b[0]) * (b[3] - b[1]):
                dup = True
                if reg["kind"] == "place" and reg["label"] not in k["label"]:
                    k["label"] += f"; {reg['label']}"
                break
        if not dup:
            keep.append(reg)
    keep = [r for i, r in enumerate(keep) if i < 3 or r["pri"] <= 2]
    return keep[:max_regions]


def crop_b64(sid: str, box, max_side: int = 1280, min_side: int = 900) -> str:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(C.src_path(sid)).convert("RGB").crop(tuple(box))
    w, h = im.size
    f = min(max_side / max(w, h), max(1.0, min_side / max(w, h)) if max(w, h) < min_side else max_side / max(w, h))
    if abs(f - 1) > 0.05:
        im = im.resize((max(1, int(w * f)), max(1, int(h * f))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


_IMG = {}


def _image(sid):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    if sid not in _IMG:
        im = Image.open(C.src_path(sid)).convert("RGB")
        small = np.asarray(im.resize((im.width // 8, im.height // 8)), float) / 255
        light = small[small.mean(axis=2) > 0.75]
        _IMG[sid] = (im, np.median(light, axis=0) if len(light) else np.array([0.93, 0.9, 0.82]))
    return _IMG[sid]


def colour_name(rgb) -> str:
    import colorsys
    h, s, v = colorsys.rgb_to_hsv(*[float(x) for x in rgb])
    h *= 360
    if s < 0.10:
        return "grey" if v < 0.72 else "uncoloured (paper)"
    if h < 35 or h >= 330:
        return "brown" if (v < 0.78 and s > 0.3) else "red/pink"
    if h < 75:
        return "yellow"
    if h < 170:
        return "green"
    if h < 260:
        return "blue"
    return "purple/pink"


def building_at(sid, ocr, row, reach: int = 450) -> dict:
    """Non-generative reading of the building that carries an OCR label: flood the fill colour found under the label
    (dark text and outlines excluded, holes filled), then report its colour name and the OCR numbers/marks inside it."""
    from scipy import ndimage
    im, paper = _image(sid)
    cx, cy = int(row.cx), int(row.cy)
    X0, Y0 = max(0, cx - reach), max(0, cy - reach)
    a = np.asarray(im.crop((X0, Y0, min(im.width, cx + reach), min(im.height, cy + reach))), float) / 255
    dark = a.max(axis=2) < 0.55
    coloured = ~dark & (np.linalg.norm(a - paper, axis=2) > 0.08)
    lx0, ly0, lx1, ly1 = int(row.x0) - X0 - 12, int(row.y0) - Y0 - 12, int(row.x1) - X0 + 12, int(row.y1) - Y0 + 12
    seed = np.zeros_like(coloured)
    seed[max(0, ly0):max(0, ly1), max(0, lx0):max(0, lx1)] = True
    pix = a[seed & coloured]
    if len(pix) < 40 or len(pix) < 0.5 * (seed & ~dark).sum():       # label not printed on a coloured building
        return {"fill": "uncoloured (paper)", "numbers": []}
    c = np.median(pix, axis=0)
    similar = ~dark & (np.linalg.norm(a - c, axis=2) < 0.11)
    lab, n = ndimage.label(similar)
    ids, cnt = np.unique(lab[seed & similar], return_counts=True)
    ids, cnt = ids[ids > 0], cnt[ids > 0]
    if not len(ids):
        return {"fill": colour_name(c), "rgb": [int(255 * x) for x in c], "numbers": []}
    comp = ndimage.binary_fill_holes(lab == ids[np.argmax(cnt)])
    ys, xs = np.nonzero(comp)
    box = (X0 + int(xs.min()), Y0 + int(ys.min()), X0 + int(xs.max()), Y0 + int(ys.max()))
    # small storey digits and marks are below the whole-sheet OCR's size: re-OCR the building outline at 2x
    inside = []
    try:
        from rapidocr_onnxruntime import RapidOCR
        global _OCR_ENGINE
        if _OCR_ENGINE is None:
            _OCR_ENGINE = RapidOCR()
        pad = 8
        sub = im.crop((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad))
        sub = sub.resize((sub.width * 2, sub.height * 2))
        res, _ = _OCR_ENGINE(np.asarray(sub))
        for b, t, conf in (res or []):
            t = str(t).strip()
            if re.fullmatch(r"\d{1,2}\s?[xX]?|[xX]|\d{1,2}\s?[A-Z]\.?", t):
                inside.append(t)
    except Exception:
        pass
    return {"fill": colour_name(c), "rgb": [int(255 * x) for x in c], "box": box, "numbers": inside}


_OCR_ENGINE = None


PROMPTS = {
    "key": "This crop shows the key (legend) of a historical fire-insurance map. List every key entry exactly as printed, and for colour entries "
           "name the colour of the swatch or word. Then list the symbol explanations exactly as printed.",
    "notes": "Transcribe all the text in this map crop exactly, line by line, keeping every number and unit.",
    "title": "Transcribe all the text in this map crop exactly (title, place, date, scale, copyright line), keeping every number.",
    "index note": "Transcribe all the text in this map crop exactly, line by line, keeping every number, asterisk and footnote.",
    "place": "This is a crop of a historical fire-insurance map. If it is an index list, give each entry with the number printed at the end of its dotted line. "
             "Otherwise describe briefly the building or area labelled '{label}': its fill colour, the numbers printed inside it, symbols drawn on it "
             "(X marks, circles), and the street names and block numbers around it. Then list up to 15 other labels you can read. Be brief.",
}

_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _num(s):
    s = s.strip().lower().replace(",", "")
    return float(_NUMW[s]) if s in _NUMW else float(s)


def calculators(question: str, readings: list) -> list:
    """Exact arithmetic on the model's transcriptions for two standard map tasks (scale conversion, even split)."""
    text = " ".join(readings)
    notes = []
    m_in = re.search(r"(?i)measur\w* (\d+(?:\.\d+)?) inch(?:es)?|(\d+(?:\.\d+)?) inch(?:es)? (?:measured )?on the (?:original )?(?:printed )?map", question)
    m_in = re.search(r"(\d+(?:\.\d+)?)", m_in.group(0)) if m_in else None
    m_sc = re.search(r"(\d+) ?(?:FT|FEET)\.? (?:TO|=) ?(?:AN|ONE|1) INCH", text, re.I)
    if m_in and m_sc:
        ft = float(m_in.group(1)) * float(m_sc.group(1))
        notes.append(f"Scale calculation: {m_in.group(1)} in x {m_sc.group(1)} ft per inch = {ft:g} ft = {ft:g} x 0.3048 m = {round(ft * 0.3048, 4):g} m "
                     f"(map scale read as '{m_sc.group(0)}').")
    if re.search(r"split|evenly|divide", question, re.I):
        m = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+Independent\s+Hose\s+Carts?\.?\s*(\d[\d,]*)\s*(?:ft|feet)", text, re.I)
        if m:
            n, tot = _num(m.group(1)), _num(m.group(2))
            per = tot / n
            notes.append(f"Even split: {tot:g} ft / {n:g} hose carts = {per:g} ft each = {round(per * 0.3048, 4):g} m each (read as '{m.group(0)}').")
    return notes


def measure(region) -> str:
    """Pixel measurement line for a place region (non-generative)."""
    if region.get("kind") != "place" or not region.get("row"):
        return ""
    from types import SimpleNamespace
    try:
        o = H.image_ocr(region["sid"]).reset_index(drop=True)
        b = building_at(region["sid"], o, SimpleNamespace(**region["row"]))
        region["_measure"] = b
    except Exception:
        return ""
    if b.get("fill", "").startswith("uncoloured"):
        return f"Pixel check (non-generative): the label '{region['ocr']}' sits on uncoloured paper (not inside a coloured building)."
    return (f"Pixel check (non-generative): the building under the label '{region['ocr']}' is filled {b['fill']} (RGB {b.get('rgb')})"
            + (f"; OCR of the building finds the marks/numbers: {', '.join(b['numbers'])}" if b.get("numbers") else "") + ".")


def tidy_reading(txt: str) -> str:
    """Collapse runaway repetitions in a model transcription."""
    txt = re.sub(r"\s+", " ", txt or "").strip()
    txt = re.sub(r"((?:\S+\s+){1,4}?)\1{3,}", r"\1... ", txt)
    return re.sub(r"[*#]+", "", txt)


_COLOURS = r"YELLOW|RED|PINK|BLUE|GREY|GRAY|BROWN|GREEN"


def key_table(readings: list) -> dict:
    """Colour -> meaning pairs from the model's transcription of a map key ('BLDGS COLORED YELLOW ARE FRAME', '" RED " BRICK', ...)."""
    out = {}
    for r in readings:
        if "(key)" not in r:
            continue
        for m in re.finditer(rf"\b({_COLOURS})\b[\s\"'“”‘’-]*(?:ARE\s+)?([A-Z]{{3,}}(?:\s+[A-Z]{{3,}})?)", r):
            col, what = m.group(1).lower().replace("gray", "grey"), m.group(2).strip()
            if what.split()[0] not in {"ARE", "BLDGS", "MARKED"} and not re.match(rf"({_COLOURS})\b", what) and col not in out:
                out[col] = what.split(" - ")[0]
    return out


def letters_near(region, max_letters: int = 26) -> list:
    """Single-letter labels ('A.', 'B.') printed in a place crop (re-OCR at 2x, non-generative)."""
    try:
        im, _ = _image(region["sid"])
        b = region["box"]
        sub = im.crop(tuple(b)).resize(((b[2] - b[0]) * 2, (b[3] - b[1]) * 2))
        global _OCR_ENGINE
        if _OCR_ENGINE is None:
            from rapidocr_onnxruntime import RapidOCR
            _OCR_ENGINE = RapidOCR()
        res, _ = _OCR_ENGINE(np.asarray(sub))
    except Exception:
        return []
    found = sorted({t.strip()[0] for _, t, _ in (res or []) if re.fullmatch(r"\s*[A-Z]\s*[.,]\s*", t)})
    return found[:max_letters]


def derived(question: str, regions_: list, readings: list) -> list:
    """Deterministic lines built from the readings: the key's colour meanings, applied to measured fill colours."""
    lines = []
    kt = key_table(readings)
    if kt:
        lines.append("Map key colours (from the key reading): " + "; ".join(f"{c} = {w}" for c, w in kt.items()) + ".")
    for g in regions_:
        meas = g.get("_measure") or {}
        fill = meas.get("fill", "")
        if kt and fill and not fill.startswith("uncoloured"):
            names = [c for c in re.split(r"/", fill) if c in kt]
            if names:
                lines.append(f"The building labelled '{g.get('ocr')}' on {C.src_name(g['sid'])} is filled {fill}: by the key that means {kt[names[0]]}.")
        if meas.get("numbers"):
            lines.append(f"Marks/numbers printed inside the building labelled '{g.get('ocr')}': {', '.join(meas['numbers'])}.")
    if re.search(r"(?i)how many .*letter", question):
        for g in regions_:
            if g.get("kind") == "place":
                ls = letters_near(g)
                if ls:
                    lines.append(f"Single-letter labels printed in the {g['label']} crop: {', '.join(ls)} ({len(ls)} letters).")
                    break
    return lines
