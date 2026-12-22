"""Deterministic description of a case for the model: schema cards of the bound objects and links between the words of the
question and the values/labels found in the data. Works on file formats and data values only; it never interprets what is asked."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import common as C
import readers as R
import workspace as W
from retrieval import STOP, stem, stems, tokens

_WORD = re.compile(r"[^\W_][\w./%'’&-]*[^\W_]|[^\W_]|\d+", re.U)


def fmt(v, n=42) -> str:
    if isinstance(v, (pd.Timestamp,)):
        s = v.strftime("%Y-%m-%d") if v == v.normalize() else v.strftime("%Y-%m-%d %H:%M:%S")
    elif isinstance(v, (float, np.floating)):
        s = f"{v:.6g}"
    else:
        s = re.sub(r"\s+", " ", str(v))
    s = s if len(s) <= n else s[: n - 1] + "…"
    return repr(s) if isinstance(v, str) else s


# ------------------------------------------------------------------------------------------------ cards
def sentinel(x) -> str:
    """Note about values that look like codes for 'missing' (-1, -9, 99, 999, 9999 ... far from the other values)."""
    out = []
    for code in (-1, -9, -99, -999, -9999, 99, 999, 9999, 99999):
        n = int((x == code).sum())
        rest = x[x != code]
        if not n or not len(rest):
            continue
        if code < 0 and rest.min() >= 0 or code >= 99 and rest.max() < code and (rest.quantile(0.99) < 0.5 * code or code > 99 and rest.max() < 0.9 * code):
            out.append(f"{code} x{n}")
    return f" (contains {', '.join(out)}: probably a code for missing values, exclude it from means and shares)" if out else ""


def column_line(df, c) -> str:
    s = df[c]
    n = len(s)
    try:
        nn = int(s.isna().sum())
    except Exception:
        nn = 0
    blank = f"; {nn} blank" if nn else ""
    if pd.api.types.is_bool_dtype(s):
        return f"- {c} (bool{blank}): {dict(s.value_counts().head(3))}"
    if pd.api.types.is_datetime64_any_dtype(s):
        f = df.attrs.get("date_formats", {}).get(c)
        rng = f"{fmt(s.min())} .. {fmt(s.max())}" if s.notna().any() else "all blank"
        return f"- {c} (datetime{', written ' + f if f and f != '%Y-%m-%d' else ''}{blank}): {rng}"
    if pd.api.types.is_numeric_dtype(s):
        x = s.dropna()
        if not len(x):
            return f"- {c} (number; all {n} blank)"
        nd = x.nunique()
        if nd <= 10:
            return f"- {c} (number{blank}): " + ", ".join(f"{fmt(float(k))} x{v}" for k, v in x.value_counts().head(10).items())
        isint = bool((x % 1 == 0).all()) if np.isfinite(x).all() else False
        return f"- {c} ({'integer' if isint else 'number'}{blank}): {fmt(float(x.min()))} .. {fmt(float(x.max()))}" + (", all distinct" if nd == n else "") + sentinel(x)
    x = s.dropna()
    if not len(x):
        return f"- {c} (all {n} blank)"
    if x.map(lambda v: isinstance(v, (list, dict))).any():
        ex = next(v for v in x if isinstance(v, (list, dict)))
        return f"- {c} (nested {type(ex).__name__}{blank}): e.g. {re.sub(r'\\s+', ' ', json.dumps(ex, ensure_ascii=False, default=str))[:160]}"
    t = x.astype(str)
    vc = t.value_counts()
    if len(vc) == n and n > 12:
        return f"- {c} (text, all distinct): e.g. {fmt(vc.index[0])}, {fmt(vc.index[min(1, len(vc) - 1)])}"
    if len(vc) <= 14 and sum(len(k) for k in vc.index) <= 420:
        return f"- {c} (text{blank}; {len(vc)} values): " + ", ".join(f"{fmt(k, 60)} x{v}" for k, v in vc.items())
    return f"- {c} (text{blank}; {len(vc)} distinct): " + ", ".join(f"{fmt(k)} x{v}" for k, v in vc.head(5).items()) + ", …"


def df_card(var, df, sid, qt, max_cols=26) -> tuple[str, str]:
    name = C.src_name(sid)
    isgeo = hasattr(df, "geometry") and "geometry" in getattr(df, "columns", [])
    cols = [c for c in df.columns if c != "geometry"]
    head = f"### {var}: {'GeoDataFrame' if isgeo else 'DataFrame'}, {len(df)} rows x {len(cols)} columns   (file {name})"
    if isgeo:
        gt = Counter(df.geometry.geom_type.fillna("None"))
        head += f"\nCRS {df.crs.to_string() if df.crs else None}; geometry: " + ", ".join(f"{k} x{v}" for k, v in gt.items())
        try:
            if df.geometry.has_z.any():
                head += "; coordinates have Z"
        except Exception:
            pass
    idx = df.index.name
    if idx == "line":
        head += "\nindex = line number in the file (header is line 1)"
    elif idx:
        head += f"\nindex = {idx} number"
    show = cols
    if len(cols) > max_cols:
        sc = {c: len(qt & set(tokens(re.sub(r"[_.-]", " ", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(c)))))) for c in cols}
        keep = set(sorted(cols, key=lambda c: -sc[c])[: max_cols // 2]) | set(cols[: max_cols // 2])
        show = [c for c in cols if c in keep]
    lines = [head]
    for c in show:
        try:
            lines.append(column_line(df, c))
        except Exception as e:
            lines.append(f"- {c} ({df[c].dtype})")
    if len(show) < len(cols):
        lines.append("other columns: " + ", ".join(str(c) for c in cols if c not in show)[:700])
    short = f"### {var}: {'GeoDataFrame' if isgeo else 'DataFrame'} {len(df)} rows (file {name}); columns: " + ", ".join(map(str, cols))[:420]
    return "\n".join(lines), short


def _uniq(seq, n, width=46):
    out = []
    for x in dict.fromkeys(str(s) for s in seq if s is not None and str(s) not in ("nan", "None", "")):
        x = re.sub(r"\s+", " ", x)
        out.append(x if len(x) <= width else x[: width - 1] + "…")
    more = f", … ({len(out)} in all)" if len(out) > n else ""
    return ", ".join(repr(x) for x in out[:n]) + more


def sheet_title(sid, sh) -> str:
    cells = R._sheet_cells(sid)[sh]
    for (r, c) in sorted(cells):
        v, t = cells[(r, c)]
        if isinstance(v, str) and len(v.strip()) > 3:
            return re.sub(r"\s+", " ", v.strip())[:140]
    return ""


def sheet_docs(bind, fresh) -> list:
    """One record per worksheet of the case: (variable, sheet, title, number of numeric cells, text of its labels)."""
    key = ("sheetdocs", tuple(ss[0] for _, k, ss in bind if k == "workbook"))
    if key in R._CACHE:
        return R._CACHE[key]
    out = []
    for var, kind, sids in bind:
        if kind != "workbook":
            continue
        wb = fresh(var)
        t = wb.cells
        for sh in wb.sheets:
            sub = t[t["sheet"] == sh]
            title = sheet_title(wb.sid, sh)
            labs = " ; ".join(list(dict.fromkeys(sub["block"].dropna().astype(str)))[:12] + list(dict.fromkeys(sub["col_label"].dropna().astype(str)))[:30] + list(dict.fromkeys(sub["row_label"].dropna().astype(str)))[:60])
            out.append((var, sh, title, len(sub), labs))
    R._CACHE[key] = out
    return out


def all_cells(bind, fresh) -> pd.DataFrame:
    """Every numeric worksheet cell of the case with its variable name (cached per case)."""
    key = ("allcells", tuple(ss[0] for _, k, ss in bind if k == "workbook"))
    if key not in R._CACHE:
        fr = []
        for var, kind, sids in bind:
            if kind == "workbook":
                t = fresh(var).cells
                t["var"] = var
                fr.append(t)
        R._CACHE[key] = pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()
    return R._CACHE[key]


_LABEL_COLS = {"title": 0.6, "heading": 0.5, "block": 1.0, "row_label": 1.0, "col_label": 1.0}


def cell_scores(bind, fresh, question) -> tuple:
    """(cells, score per cell): rarity-weighted words shared by the question and the labels of a cell; each word counts once per cell."""
    t = all_cells(bind, fresh)
    if not len(t):
        return t, np.zeros(0)
    key = ("labelstems", id(t))
    if key not in R._CACHE:
        R._CACHE[key] = {c: t[c].fillna("").astype(str) for c in _LABEL_COLS}, {}
    labels, cache = R._CACHE[key]
    qt = list(dict.fromkeys(stems(question)))

    def st(x):
        if x not in cache:
            cache[x] = frozenset(stems(re.sub(r"\[[^\]]*\]", " ", x)))
        return cache[x]
    df = Counter()
    for c, col in labels.items():
        for v, k in col.value_counts().items():
            for w in st(v):
                df[w] += int(k)
    n = len(t)
    idf = {w: math.log(1 + n / (1 + df[w])) for w in qt if w in df}
    sc = np.zeros(n)
    for w, v in idf.items():
        best = np.zeros(n)
        for c, col in labels.items():
            has = col.map({x: (_LABEL_COLS[c] / (1 + 0.04 * max(len(st(x)) - 6, 0)) if w in st(x) else 0.0) for x in col.unique()}).to_numpy(dtype=float)
            best = np.maximum(best, has)
        sc += v * best
    return t, sc


def rank_sheets(bind, fresh, question) -> list:
    """Worksheets ordered by similarity to the question: title similarity (cross-encoder) and the best label match of a single cell."""
    docs = sheet_docs(bind, fresh)
    if not docs:
        return []
    key = ("ranksheets", question, tuple((v, sh) for v, sh, *_ in docs))
    if key in R._CACHE:
        return R._CACHE[key]
    t, sc = cell_scores(bind, fresh, question)
    best = pd.Series(sc).groupby([t["var"], t["sheet"]]).max() if len(t) else pd.Series(dtype=float)
    lab = np.array([float(best.get((v, sh), 0.0)) for v, sh, *_ in docs])
    titles = [re.sub(r"\[[^\]]*\]", "", ti or sh) for v, sh, ti, n, lb in docs]
    sim = np.zeros(len(docs))
    try:
        import retrieval
        pre = list(range(len(docs)))
        if len(docs) > 24:
            e = retrieval.embed(titles) @ retrieval.embed([question], "query")[0]
            order = np.argsort(-(e / max(e.max(), 1e-9) + lab / max(lab.max(), 1e-9)))
            pre = list(order[:24])
        rr = retrieval.rerank_scores(question, [titles[i] for i in pre])
        if rr.any():
            rr = np.clip(rr, 1e-5, 1 - 1e-5)
            rr = np.log(rr / (1 - rr))
        else:
            rr = retrieval.embed([titles[i] for i in pre]) @ retrieval.embed([question], "query")[0]
        lo, hi = float(rr.min()), float(rr.max())
        for i, x in zip(pre, rr):
            sim[i] = (x - lo) / (hi - lo) if hi > lo else 0.5
    except Exception:
        pass

    def mm(x):
        return x / x.max() if x.max() > 0 else x
    tot = 0.5 * mm(sim) + 0.5 * mm(lab)
    for i, (v, sh, ti, n, lb) in enumerate(docs):
        if re.search(rf"(?<!\w){re.escape(sh.lower())}(?!\w)", question.lower()):
            tot[i] += 1.0
        if not n:
            tot[i] -= 0.3
    out = [(float(tot[i]),) + docs[i] for i in np.argsort(-tot)]
    R._CACHE[key] = out
    return out


def lab(x) -> str:
    """Label as code: a tuple when it has several parts."""
    x = str(x)
    return repr(tuple(y.strip() for y in x.split(" | "))) if " | " in x else repr(x)


def sheet_detail(var, wb, sh) -> str:
    sid = wb.sid
    sub = wb.cells
    sub = sub[sub["sheet"] == sh]
    title = sheet_title(sid, sh)
    if not len(sub):
        rws = Counter(r for r, c in R._sheet_cells(sid)[sh])
        if sum(1 for n in rws.values() if n >= 2) >= 4:
            try:
                tb = wb.table(sh)
                return (f"{var} sheet {sh!r} (text table, {len(tb)} rows): {var}.table({sh!r}) has columns {[str(c) for c in tb.columns][:12]}; first rows: "
                        + " | ".join("; ".join(str(x)[:70] for x in r if x is not None and str(x) != "nan") for r in tb.head(14).itertuples(index=False))[:1500])
            except Exception:
                pass
        txt = [f"{R._col_letter(c)}{r}: {re.sub(r'\s+', ' ', str(v[1] or v[0]))[:240]}" for (r, c), v in sorted(R._sheet_cells(sid)[sh].items())[:26]]
        return f"{var} sheet {sh!r} (text only): " + " | ".join(txt)[:1900]
    heads = [h for h in dict.fromkeys(sub["heading"].dropna().astype(str))]
    blocks = [b for b in dict.fromkeys(sub["block"].dropna().astype(str))]
    L = [f"{var} sheet {sh!r}: {title}"]
    if len(blocks) > 1:
        L.append("  blocks: " + _uniq(blocks, 24))
    heads2 = [h for h in heads if re.sub(r"\s+", " ", h).strip()[:60] != title[:60]]
    if len(heads) > 1 or heads2:
        L.append("  headings (often with the unit): " + _uniq(heads if len(heads) > 1 else heads2, 8, 110))
    for what, colname, n1 in (("column", "col_label", 32), ("row", "row_label", 48)):
        lbs = sub[colname].dropna().astype(str)
        if len(lbs) and lbs.str.contains(r" \| ").mean() > 0.6:
            parts = [list(dict.fromkeys(x)) for x in zip(*[(v.split(" | ") + [""] * 4)[:4] for v in dict.fromkeys(lbs)])]
            for i, pt in enumerate(pt for pt in parts if any(pt)):
                L.append(f"  {what} label part {i + 1}: " + _uniq([x for x in pt if x], 40, 50))
        else:
            L.append(f"  {what} labels: " + _uniq(lbs, n1, 60))
    r0 = sub.iloc[0]
    b = f", block={str(r0['block'])!r}" if len(blocks) > 1 else ""
    multi = len(heads) > 1 and sub.groupby(["block", "row_label", "col_label"], dropna=False)["heading"].nunique().max() > 1
    hd = f", heading={str(r0['heading'])!r}" if multi else ""
    L.append(f"  example: {var}.get({sh!r}, {lab(r0['row_label'])}, {lab(r0['col_label'])}{b}{hd}) -> {fmt(float(r0['value']))} (cell {r0['cell']}, displayed {r0['text']!r})")
    notes = [re.sub(r"\s+", " ", str(v[1] or v[0])) for (r, c), v in sorted(R._sheet_cells(sid)[sh].items()) if isinstance(v[0], str) and len(str(v[0])) > 60][:3]
    if notes:
        L.append("  sheet text: " + " | ".join(n[:240] for n in notes))
    return "\n".join(L)


def short_titles(titles: list) -> list:
    """Worksheet titles without their 'Table X:' prefix and without the ending that most titles share."""
    t = [re.sub(r"^\s*(?:Table|Tab\.|Tabelle|Tableau)\s+[\w.-]+\s*[:.–-]\s*", "", x).strip() for x in titles]
    tails = Counter()
    for x in t:
        for m in re.finditer(r"[:,;]\s", x):
            tails[x[m.start():]] += 1
    common = sorted((k for k, n in tails.items() if n >= max(3, 0.5 * len(t))), key=len, reverse=True)
    if common:
        t = [x[: -len(common[0])] if x.endswith(common[0]) else x for x in t]
    return [x or y for x, y in zip(t, titles)]


def directory(bind, fresh, question="", max_items=120) -> list:
    """One line per table-like object of the case (worksheets individually): [label, description]."""
    out = []
    titles = {}
    for var, kind, sids in bind:
        if kind == "workbook":
            wb = fresh(var)
            for sh in wb.sheets:
                titles[(var, sh)] = sheet_title(wb.sid, sh) or sh
    titles = dict(zip(titles, short_titles(list(titles.values()))))
    for var, kind, sids in bind:
        if var in W.DERIVED:
            continue
        try:
            if kind == "workbook":
                wb = fresh(var)
                t = wb.cells
                for sh in wb.sheets:
                    ti = titles.get((var, sh)) or sheet_title(wb.sid, sh)
                    n = int((t["sheet"] == sh).sum())
                    cl = "" if not n else "; columns: " + ", ".join(list(dict.fromkeys(t[t["sheet"] == sh]["col_label"].dropna().astype(str)))[:6])
                    out.append([f"{var}/{sh}", (ti or sh)[:150] + (cl[:110] if len(bind) < 4 else "") + ("" if n else " (text only)")])
            elif kind in ("table", "geo"):
                df = fresh(var)
                out.append([var, f"{'map layer' if kind == 'geo' else 'table'} {C.src_name(sids[0])}, {len(df)} rows: " + ", ".join(str(c) for c in df.columns if c != "geometry")[:170]])
            elif kind == "doc" and C.src_ext(sids[0]) in (".md", ".txt"):
                continue
            else:
                out.append([var, f"{kind} {C.src_name(sids[0])}"])
        except Exception:
            out.append([var, f"{kind} {C.src_name(sids[0])}"])
    return out[:max_items]


def wb_cards(bind, fresh, question, max_chars=7500, chosen=()) -> list:
    """Cards of the workbooks: directory of sheets, details of the chosen sheets and of the sheets most similar to the question."""
    ranked = rank_sheets(bind, fresh, question)
    if not ranked:
        return []
    ch = [c.split("/", 1) for c in chosen if "/" in c]
    if ch:
        pos = {(v, sh): i for i, (v, sh) in enumerate(map(tuple, ch))}
        ranked = sorted(ranked, key=lambda x: (pos.get((x[1], x[2]), 99), -x[0]))
        ranked = [((1.5 - 0.1 * pos[(x[1], x[2])]) if (x[1], x[2]) in pos else x[0],) + x[1:] for x in ranked]
    best = {}
    for sc, v, sh, ti, n, lb in ranked:
        best.setdefault(v, sc)
    many = len(best) > 3
    det, used = defaultdict(list), 0
    for sc, v, sh, ti, n, lb in ranked[:7]:
        d = sheet_detail(v, fresh(v), sh)
        if used + len(d) > max_chars and used:
            continue
        det[v].append(d)
        used += len(d)
    out = []
    for v in sorted(best, key=lambda x: -best[x]):
        wb = fresh(v)
        dirs = "; ".join(f"{sh!r}" + (f" ({sheet_title(wb.sid, sh)[:70 if many else 110]})" if sheet_title(wb.sid, sh) and sheet_title(wb.sid, sh) != sh else "") for sh in wb.sheets)
        txt = f"### {v}: Workbook   (file {wb.name})\nsheets: " + dirs[:700 if many and not det[v] else 1500]
        out.append((best[v], v, txt + ("\n" + "\n".join(det[v]) if det[v] else "")))
    return out


def cell_search(bind, fresh, question, top=14) -> str:
    """Numeric worksheet cells whose labels share the most (rare) words with the question, in sheets similar to the question."""
    if not any(k == "workbook" for _, k, _ in bind):
        return ""
    t, sc = cell_scores(bind, fresh, question)
    if not len(t) or not sc.any():
        return ""
    rank = {(v, sh): x for x, v, sh, *_ in rank_sheets(bind, fresh, question)}
    tot = sc / sc.max() + 0.8 * np.array([rank.get(k, 0.0) for k in zip(t["var"], t["sheet"])])
    lines, per = [], Counter()
    for i in np.argsort(-tot, kind="stable")[: top * 4]:
        r = t.iloc[i]
        if per[(r["var"], r["sheet"])] >= max(6, top // 2) or len(lines) >= top:
            continue
        per[(r["var"], r["sheet"])] += 1
        lines.append(f"- {r['var']} sheet {r['sheet']!r} cell {r['cell']}: " + (f"block {r['block']!r}, " if r["block"] else "") + f"row {r['row_label']!r}, column {str(r['col_label'])[:60]!r} = {fmt(float(r['value']))} (displayed {r['text']!r})")
    return "\n".join(lines)


def raster_card(var, r) -> str:
    a = r.array
    ok = a[~np.isnan(a)]
    u = np.unique(ok) if ok.size else []
    vals = ("values: " + ", ".join(f"{fmt(float(k))} x{int((ok == k).sum())}" for k in u)) if 0 < len(u) <= 30 else (f"values {fmt(float(ok.min()))} .. {fmt(float(ok.max()))}, mean {fmt(float(ok.mean()))}" if ok.size else "no valid pixels")
    tg = {k: v for k, v in (r.tags or {}).items()}
    return (f"### {var}: Raster   (file {r.name})\n{r.shape[1]} columns x {r.shape[0]} rows, CRS {r.crs}, pixel size {r.res}, nodata {r.nodata}, {ok.size} valid pixels; {vals}"
            + (f"\ntags: {json.dumps(tg, ensure_ascii=False)[:420]}" if tg else ""))


def laz_card(var, p) -> str:
    h, d = p.header, R.laz(p.sid)
    cls = d["classification"].value_counts().sort_index()
    rn = d["return_number"].value_counts().sort_index()
    return (f"### {var}: PointCloud   (file {p.name})\n{len(d)} points; CRS {h['crs']}; version {h['version']}, point format {h['point_format']}, created {h['creation_date']}, software {h['generating_software']!r}\n"
            f"x {d.x.min():.2f}..{d.x.max():.2f}, y {d.y.min():.2f}..{d.y.max():.2f}, z {d.z.min():.2f}..{d.z.max():.2f}; classification: " + ", ".join(f"{k} x{v}" for k, v in cls.items())
            + "; return_number: " + ", ".join(f"{k} x{v}" for k, v in rn.items()) + "; columns of .df: " + ", ".join(d.columns))


def city_card(var, m) -> str:
    o = m.objects
    ty = o["type"].value_counts().to_dict()
    lods = Counter(x for s in o["lods"] for x in s.split(",") if x)
    attrs = [c for c in o.columns if c not in ("id", "type", "n_parents", "n_children", "parent", "lods", "n_pages")]
    txt = f"### {var}: CityModel (CityJSON)   (files {m.name})\n{len(o)} objects: {ty}; geometry lods: {dict(lods)}; example id {o['id'].iloc[0]!r}\nattributes in .objects:"
    top = o[o["n_parents"] == 0]
    for c in attrs[:40]:
        try:
            txt += "\n" + column_line(top, c)[:190]
        except Exception:
            pass
    return txt


def ifc_card(var, m) -> str:
    h, st, sp = m.header, m.storeys, R.ifc_spaces(m.sid)
    c = m.counts()
    txt = (f"### {var}: IfcModel   (file {m.name})\nschema {h['schema']}, project {h['project_name']!r}, phase {h['project_phase']!r}, time stamp {h['time_stamp']}, units: {'; '.join(h['units'])[:260]}\n"
           "storeys (elevation in m; raw value in the project length unit in brackets): " + "; ".join(f"{r.Name} {r.Elevation_m} ({r.Elevation_raw})" for r in st.itertuples()) + "\nelement counts: " + ", ".join(f"{k} {v}" for k, v in c.head(16).items())
           + f"\n{var}.spaces columns ({len(sp)} spaces):")
    sp2 = R._infer(sp.astype(object).where(sp.notna(), None))
    for col in list(sp2.columns)[:40]:
        try:
            txt += "\n" + column_line(sp2, col)[:200]
        except Exception:
            pass
    return txt


def db_card(var, d) -> str:
    out = [f"### {var}: Database (SQLite)   (file {d.name})"]
    graph = {"nodes", "edges"} <= set(d.tables)
    for t in d.tables:
        n = R.sql(d.sid, f'select count(*) n from "{t}"').n[0]
        cols = list(R.sql(d.sid, f'select * from "{t}" limit 1').columns)
        if graph and t in ("nodes", "edges"):
            js = [c for c in cols if c in ("labels_json", "properties_json")]
            new = [c for c in cols if c not in js] + (["labels"] if "labels_json" in cols else []) + (["start_labels", "start_name", "end_labels", "end_name"] if t == "edges" else []) \
                + ["'p.<key>' (one column per property)"]
            out.append(f"{var}.{t}(): {n} rows; columns " + ", ".join(new) + (f"  (the raw SQL table {t} stores {'/'.join(js)} as JSON text; {var}.{t}() has "
                       f"{'them' if len(js) > 1 else 'it'} already expanded, so there is no column {js[-1]})" if js else ""))
            continue
        out.append(f"table {t}: {n} rows; columns " + ", ".join(cols))
    if graph:
        lab = Counter()
        keys = defaultdict(Counter)
        for lj, pj in R.sql(d.sid, "select labels_json, properties_json from nodes").itertuples(index=False):
            for lb in json.loads(lj):
                lab[lb] += 1
                keys[lb].update(json.loads(pj).keys())
        out.append("node labels: " + ", ".join(f"{k} x{v}" for k, v in lab.most_common(20)))
        for lb, _ in lab.most_common(8):
            out.append(f"  properties of {lb} (columns 'p.<key>' of {var}.nodes({lb!r})): " + ", ".join(f"{k} ({v})" for k, v in keys[lb].most_common(18)))
        rel = R.sql(d.sid, "select relationship_type r, count(*) n from edges group by 1 order by n desc")
        out.append("edge types: " + ", ".join(f"{a} x{b}" for a, b in zip(rel.r, rel.n)))
    else:
        for t in d.tables[:8]:
            try:
                out.append(f"table {t}:\n" + "\n".join(column_line(R.sql(d.sid, f'select * from "{t}" limit 5000'), c) for c in list(R.sql(d.sid, f'select * from "{t}" limit 1').columns)[:16]))
            except Exception:
                pass
    return "\n".join(out)


def gtfs_card(var, f) -> str:
    out = [f"### {var}: GTFS feed   (files {f.name[:200]})"]
    for t in f.tables:
        d = R.GTFS.table(f, t)
        out.append(f"{var}.{t}: {len(d)} rows; columns " + ", ".join(c for c in d.columns if c != "feed"))
    try:
        cal = R.GTFS.table(f, "calendar")
        out.append("calendar: " + " | ".join(f"{r.service_id}: {''.join(x for x, d in zip('MTWTFSS', [r.monday, r.tuesday, r.wednesday, r.thursday, r.friday, r.saturday, r.sunday]) if str(d).strip() == '1') or '-'} {r.start_date}-{r.end_date}"
                                             for r in cal.head(12).itertuples()) + (" | …" if len(cal) > 12 else ""))
    except Exception:
        pass
    for t, c in (("routes", "route_short_name"), ("stops", "stop_name")):
        try:
            d = R.GTFS.table(f, t)
            out.append(f"{t}.{c}: " + _uniq(d[c], 18, 40))
        except Exception:
            pass
    return "\n".join(out)


def doc_card(var, d, kind) -> str:
    try:
        pages = d.pages
    except Exception:
        return f"### {var}: Document   (file {d.name})"
    txt = " ".join(pages)
    first = re.sub(r"\s+", " ", txt)[:240]
    out = f"### {var}: Document   (file {d.name}); {len(pages)} page(s), {len(txt)} characters; begins: {first}"
    try:
        tb = d.tables
        W.LOG.clear()
    except Exception:
        tb = []
    for i, t in enumerate(tb[:12]):
        out += f"\n{var}.tables[{i}]" + (f" (page {t.attrs['page']})" if t.attrs.get("page") else "") + f" {str(t.attrs.get('caption') or '')[:150]!r}: {len(t)} rows; columns " + ", ".join(repr(str(c)[:40]) for c in list(t.columns)[:12]) + \
               "; first column: " + ", ".join(str(x)[:26] for x in t.iloc[:, 0].head(14))
    return out


HOWTO = {
    "table": "DataFrame {v}: ordinary pandas. Blank cells are NaN (NaN + x = NaN, .mean() skips NaN: use .fillna(0) only when blanks count as zero); date columns are datetime64; lists/dicts inside cells: use .map(len), .explode(col) or a loop; coordinate columns: to_points(df, x_col, y_col, epsg) -> GeoDataFrame",
    "geo": "GeoDataFrame {v}: reproject with .to_crs(...) to a metre CRS before .area / .length / .distance",
    "workbook": "Workbook {v}: {v}.get(sheet, row_label, col_label, block=None, heading=None) -> number (row_label may be a tuple of label parts); {v}.row(sheet, row_label) -> Series by column label; "
                "{v}.col(sheet, col_label) -> Series by row label; {v}.table(sheet) -> DataFrame with the sheet's header; {v}.find(regex) lists matching text cells",
    "doc": "Document {v}: {v}.find(regex) lists matching lines with page/line; {v}.page(n) -> text; {v}.text; {v}.tables -> list of DataFrames (numbers where the column is numeric)",
    "raster": "Raster {v}: {v}.array (2-D float array, nodata = NaN), {v}.crs, {v}.res, {v}.stats(zone) -> cells, mean, min, max, sum, area_m2 (measured values); {v}.counts(zone) -> value, pixels, area_m2, shares (class codes; zone = GeoDataFrame or geometry, optional); {v}.mask(zone) -> bool array of pixel centres inside; {v}.pixel_area (m2); {v}.sample(x, y); {v}.aligned(other_raster) -> resampled onto the other grid",
    "laz": "PointCloud {v}: {v}.df (x, y, z, classification, return_number, number_of_returns, withheld, overlap, ...), {v}.header, {v}.inside(zone) -> DataFrame of the points inside or on it (count with len(); zone = GeoDataFrame or geometry)",
    "cityjson": "CityModel {v}: {v}.objects (DataFrame), {v}.metrics(lod) -> one row per building: roof_area, roof_area_flat, roof_area_sloped (10 degrees), max_roof_tilt, wall_area, ground_area, volume, zmin, zmax; "
                "{v}.surfaces(id, lod) -> semantic, area, plan_area, tilt, zmin, zmax; {v}.volume(id, lod)",
    "ifc": "IfcModel {v}: {v}.spaces, {v}.storeys, {v}.elements('IfcDoor') -> DataFrames with 'Pset.Property' columns; {v}.shape(space_name) -> zmin, zmax, footprint_area, bbox_area (metres); {v}.space_shapes -> the same for all spaces; {v}.header",
    "sqlite": "Database {v}: {v}.query(sql) -> DataFrame; graph: {v}.nodes(label) (node_id, labels, properties as 'p.<key>'), {v}.edges(type) (start_node_id, end_node_id, properties as 'p.<key>', start_labels, start_name, end_labels, end_name), {v}.pairs(type) -> one row per edge with both end nodes (start_labels, 'start.<key>', end_labels, 'end.<key>'), {v}.count_nodes(label1, label2)",
    "gtfs": "Feed {v}: {v}.stops, {v}.trips, {v}.stop_times ... (DataFrames of exact text). Dates are 'YYYYMMDD'; stops may be given by name or stop_id. {v}.services(date) -> service_id, in_weekday_pattern, exception, runs, trips; "
            "{v}.timetable(date, route=None, from_stop=None, to_stop=None, via=None, after='07:00:00', before='09:00:00') -> one row per trip that runs that day, sorted: trip_id, route, headsign, from_stop, departs, departs_local (date+clock, also after midnight), "
            "to_stop, arrives, arrives_local, minutes, pickup_type, drop_off_type (1 = not allowed), calls_at_via; {v}.stop_facts(stop); {v}.transfer_rule(from_stop, to_stop); "
            "{v}.itineraries(from_stop, to_stop, date, after='08:00:00', via_ids=None, min_transfer_s=0, max_legs=2); {v}.pathway_time(from_stop_id, to_stop_id, modes=None) -> seconds",
    "netex": "{v}: dict of DataFrames {v}['stopplaces'], {v}['quays'], {v}['equipment']",
    "image": "ScannedImage {v}: {v}.find(regex) lists OCR text with pixel positions; {v}.near('printed label') lists the OCR texts closest to a label; {v}.ocr DataFrame (text, conf, x0, y0, x1, y1)",
    "json": "{v}: parsed JSON (dict/list)",
    "zip": "{v}: list of archive members",
}


def _pick(df):
    """Typical columns of a frame for the usage example: a category with a value, a measure, an identifier."""
    cat = val = num = key = None
    for c in df.columns:
        if c == "geometry":
            continue
        x = df[c].dropna()
        if not len(x) or x.iloc[:30].map(lambda v: isinstance(v, (list, dict))).any():
            continue
        try:
            nd = x.nunique()
        except TypeError:
            continue
        if key is None and nd == len(df) and len(df) > 5 and not pd.api.types.is_float_dtype(x) and not pd.api.types.is_datetime64_any_dtype(x):
            key = c
        elif pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
            if num is None and nd > 10:
                num = c
        elif cat is None and not pd.api.types.is_datetime64_any_dtype(x) and 2 <= nd <= 60 and nd < len(x) / 2:
            cat, val = c, x.value_counts().index[0]
    if isinstance(val, str) and len(val) > 60 or isinstance(val, (np.generic, bool)):
        val = val.item() if isinstance(val, np.generic) else val
        if isinstance(val, str):
            cat = val = None
    return cat, val, num, key


def _epsg(df, text: str) -> int:
    for m in re.findall(r"(?i)EPSG\s*:?\s*(\d{4,5})|\(?ETRS89[^.]{0,30}?(\d{5})\)?", text):
        n = int(m[0] or m[1])
        if n not in (4326, 4258, 4979, 3857):
            return n
    try:
        if df.crs is not None and df.crs.is_projected:
            return df.crs.to_epsg() or 3857
        return df.estimate_utm_crs().to_epsg()
    except Exception:
        return 3857


def question_values(bind, fresh, question) -> dict:
    """{variable: [(column, value)]} for values of tables and layers that the question names (exact spelling of the data)."""
    out = {}
    try:
        import facts as F
        for var, col, val, idx in F.value_hits(bind, fresh, question):
            v = getattr(val, "value", val)
            out.setdefault(var, []).append((col, v))
    except Exception:
        pass
    return out


def examples(bind, fresh, order, chosen_sheets, text, max_chars=3800, question="") -> str:
    """Short programs with the real variables and labels of the case; they show the calling style of each kind of object.
    Where the question names a value of a table or layer, the example uses that value (so that copying it is right)."""
    kinds, L = {}, []
    qv = question_values(bind, fresh, question) if question else {}
    for v in order:
        k = next((kd for vr, kd, _ in bind if vr == v), None)
        if k:
            kinds.setdefault(k, []).append(v)
    q = repr
    for k, vs in kinds.items():
        if k == "geo" and len(vs) > 1:
            vs.sort(key=lambda x: x in W.DERIVED or fresh(x).geometry.geom_type.eq("Point").mean() > 0.5)
        v = vs[0]
        try:
            if k == "table":
                df = fresh(v)
                cat, val, num, key = _pick(df)
                if qv.get(v):
                    cat, val = qv[v][0]
                if cat is not None:
                    L.append(f"sel = {v}[{v}[{q(str(cat))}] == {q(val)}]; print('rows:', len(sel), 'of', len({v}), 'share %:', round(pct(len(sel), len({v})), 2))")
                    L.append(f"print({v}[{q(str(cat))}].value_counts().head(3))" if num is None else f"print({v}.groupby({q(str(cat))})[{q(str(num))}].agg(['count', 'sum', 'mean']).sort_values('sum', ascending=False).head(3))")
                if num is not None:
                    L.append(f"print('blank:', {v}[{q(str(num))}].isna().sum(), '| total:', {v}[{q(str(num))}].sum(), '| mean:', round({v}[{q(str(num))}].mean(), 2), '| above 10:', ({v}[{q(str(num))}] > 10).sum())")
                if key is not None:
                    L.append(f"print('distinct:', {v}[{q(str(key))}].nunique(), '| repeated:', {v}[{v}[{q(str(key))}].duplicated(keep=False)][{q(str(key))}].unique()[:5])")
                dts = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].notna().any()]
                if dts:
                    d0 = dts[0]
                    if (df[d0].dropna().dt.normalize() != df[d0].dropna()).any():
                        L.append(f"t = {v}[{q(str(d0))}]; print('Mon-Fri, 07:00 <= time < 09:00:', int(((t.dt.dayofweek < 5) & (t.dt.hour >= 7) & (t.dt.hour < 9)).sum()))")
                    else:
                        L.append(f"print({v}[{q(str(d0))}].dt.year.value_counts().sort_index().tail(3).to_dict(), '| on or after 1 Feb 2024:', int(({v}[{q(str(d0))}] >= '2024-02-01').sum()))")
                    if len(dts) > 1:
                        L.append(f"m = ({v}[{q(str(dts[1]))}] - {v}[{q(str(d0))}]).dt.total_seconds() / 60; print('minutes: mean', round(m.mean(), 2), 'median', round(m.median(), 2))")
                    rep_id = next((c for c in df.columns if re.search(r"(?i)(id|code|ref|no|nr|key)$|^(id|uprn)", str(c)) and c != key and c not in dts and 1 < df[c].nunique() < 0.97 * len(df) and df[c].nunique() > 0.05 * len(df)), None)
                    if rep_id is not None:
                        L.append(f"last = {v}.sort_values({q(str(d0))}).drop_duplicates({q(str(rep_id))}, keep='last'); print('latest record per {rep_id}:', len(last))")
                lk = re.search(rf"^- {re.escape(v)}\[('[^']+')\] \(\d+ distinct\) <-> (\w+)\[('[^']+')\]", key_links(bind, fresh), re.M)
                if lk and lk.group(2) in [x for x, _, _ in bind] and len(df) <= 300_000 and fresh(lk.group(2))[lk.group(3).strip("'")].is_unique:
                    L.append(f"j = {v}.merge({lk.group(2)}, left_on={lk.group(1)}, right_on={lk.group(3)}, how='left', suffixes=('', '_2')); print('joined rows:', len(j))")
            elif k == "geo":
                df = fresh(v)
                e = _epsg(df, text)
                cat, val, num, key = _pick(df)
                textcols = [c for c in df.columns if c != "geometry" and df[c].notna().sum() > 1 and df[c].dropna().map(lambda x: isinstance(x, str)).all() and df[c].dropna().is_unique]
                key = next((c for c in textcols if "name" in str(c).lower()), None) or (textcols[0] if textcols else key or cat)
                kind = {x: ("poly" if "Polygon" in str(t) else "line" if "Line" in str(t) else "point") for x in vs for t in [fresh(x).geometry.geom_type.dropna().mode().iloc[0] if fresh(x).geometry.notna().any() else ""]}
                L.append(f"g = {v}.to_crs({e})      # metres; reproject a layer before measuring or combining it")
                named = [(c, x) for c, x in qv.get(v, []) if c in df.columns]
                if named:
                    key, x = named[0]
                elif key is not None:
                    x = df[df.geometry.notna() & ~df.geometry.is_empty][key].dropna().iloc[0]
                    x = x.item() if isinstance(x, np.generic) else x
                if key is not None:
                    L.append(f"one = g[g[{q(str(key))}] == {q(x)}].geometry.iloc[0]" + ("; print('area m2:', round(one.area, 2))" if kind[v] == "poly" else "; print('length m:', round(one.length, 2))" if kind[v] == "line" else ""))
                other = next((x for x in vs[1:] if kind[x] == "point"), None) or (vs[1] if len(vs) > 1 else None)
                if other and key is not None and kind[v] == "poly":
                    L.append(f"h = {other}.to_crs({e}); print('inside it (boundary included):', int(h.covered_by(one).sum()), 'of', len(h))")
                    if kind[other] == "point":
                        oc = _pick(fresh(other))[0]
                        if oc is not None:
                            L.append(f"inside = h[h.covered_by(one)]; print('inside it by {oc}:', inside[{q(str(oc))}].value_counts().head(3).to_dict())")
                        L.append(f"j = gpd.sjoin(h, g[[{q(str(key))}, 'geometry']].rename(columns={{{q(str(key))}: 'polygon'}}), predicate='covered_by'); print('points per polygon:', j.groupby('polygon').size().to_dict())")
                poly2 = next((x for x in vs[1:] if kind[x] == "poly" and x != v), None)
                if poly2 and kind[v] == "poly":
                    d2 = fresh(poly2)
                    t2 = [c for c in d2.columns if c != "geometry" and d2[c].notna().sum() > 1 and d2[c].dropna().map(lambda x: isinstance(x, str)).all() and d2[c].dropna().is_unique]
                    key2 = next((c for c in t2 if "name" in str(c).lower()), None) or (t2[0] if t2 else None)
                    L.append(f"u = {poly2}.to_crs({e}).make_valid().union_all(); g['part'] = 100 * g.geometry.intersection(u).area / g.area; print('share of each {v} polygon covered by {poly2} %:', g.set_index({q(str(key or df.columns[0]))})['part'].round(2).to_dict())")
                    if key2 is not None:
                        L.append(f"w = {poly2}.to_crs({e}); w['part'] = 100 * w.geometry.intersection(g.make_valid().union_all()).area / w.area; print('share of each {poly2} polygon covered by {v} %:', w.set_index({q(str(key2))})['part'].round(2).to_dict())")
                if key is not None:
                    L.append(f"d = {other or v}.to_crs({e}); print('only when a distance is asked - within 100 m (limit included):', int((d.distance(one) <= 100).sum()), '| nearest m:', round(float(d.distance(one).min()), 2))")
            elif k == "workbook":
                wb = fresh(v)
                shs = [sh for vv, sh in chosen_sheets if vv == v] or wb.sheets
                t = wb.cells
                sh = next((x for x in shs if (t["sheet"] == x).sum() >= 8 and t[t["sheet"] == x]["col_label"].nunique() >= 1), None)
                if sh is None or (t["sheet"] == sh).sum() < 0.25 * len(R._sheet_cells(wb.sid)[sh]):
                    tx = next((x for x in shs + wb.sheets if len(wb.table(x).columns) >= 2 and len(wb.table(x)) >= 3), None)
                    if tx is not None:
                        L.append(f"t = {v}.table({q(tx)}); print(t.head(3).to_dict('records'))      # a worksheet as DataFrame")
                    sh = None
                if sh is not None:
                    u = t[t["sheet"] == sh]
                    r0 = u.iloc[0]
                    heads = u["heading"].dropna().nunique()
                    opt = (f", block={q(str(r0['block']))}" if u["block"].dropna().nunique() > 1 else "")
                    if heads > 1 and u.groupby(["block", "row_label", "col_label"], dropna=False)["heading"].nunique().max() > 1:
                        opt += f", heading={q(str(r0['heading']))}"
                    rows = list(dict.fromkeys(u["row_label"].dropna().astype(str)))[:2]
                    rl = [lab(x) for x in rows]
                    col = lab(r0["col_label"])
                    def works(f):
                        try:
                            f()
                            return True
                        except Exception:
                            return False
                    kw = {}
                    if "block=" in opt:
                        kw["block"] = str(r0["block"])
                    if "heading=" in opt:
                        kw["heading"] = str(r0["heading"])
                    lab_of = lambda x: tuple(y.strip() for y in x.split(" | ")) if " | " in x else x
                    rows = [x for x in rows if works(lambda: wb.get(sh, lab_of(x), lab_of(str(r0["col_label"])), **kw))]
                    rl = [lab(x) for x in rows]
                    W.LOG.clear()
                    W.READS.clear()
                    W.SEARCH.clear()
                    if len(rl) > 1:
                        L.append(f"a, b = {v}.get({q(sh)}, {rl[0]}, {col}{opt}), {v}.get({q(sh)}, {rl[1]}, {col}{opt}); print('change:', round(b - a, 2), '| change in %:', round(pct_change(a, b), 2))")
                    if works(lambda: wb.col(sh, lab_of(str(r0["col_label"])), **kw)):
                        L.append(f"c = {v}.col({q(sh)}, {col}{opt}); print('largest:', c.idxmax(), c.max(), '| share of the column total %:', round(pct(c.max(), c.sum()), 2))      # whole column, by row label")
                    if rl and works(lambda: wb.row(sh, lab_of(rows[0]), **kw)):
                        L.append(f"r = {v}.row({q(sh)}, {rl[0]}{opt}); print(r.head(3).to_dict())                # whole row, by column label")
            elif k == "doc":
                d = fresh(v)
                w = [x for x, n in Counter(tokens(d.text[:20000])).most_common(40) if x.isalpha() and len(x) > 5][:2] or ["table", "figure"]
                L.append(f"{v}.find({q('|'.join(w))})      # lists matching lines with page/line")
                tb = d.tables
                W.LOG.clear()
                if tb and len(tb[0].columns) > 1:
                    L.append(f"t = {v}.tables[0]; print(t[[{', '.join(q(str(c)) for c in list(tb[0].columns)[:2])}]].head(3).to_dict('records'))")
            elif k == "raster":
                r = fresh(v)
                geo_crs = r.crs is not None and r.crs.is_geographic
                L.append(f"a = {v}.array; print('valid cells:', int(np.isfinite(a).sum()), 'of', a.size, 'share %:', round(pct(np.isfinite(a).sum(), a.size), 2), '| no value:', int((~np.isfinite(a)).sum())"
                         + ("" if geo_crs else f", '| area of one cell m2:', {v}.pixel_area") + ")")
                zone = next((x for x in kinds.get("geo", []) if x not in W.DERIVED), None)
                zexpr = zone or ""
                if zone and qv.get(zone):
                    c0, x0 = qv[zone][0]
                    zexpr = f"{zone}[{zone}[{q(str(c0))}] == {q(x0)}]"
                if r.continuous():
                    L.append(f"s = {v}.stats({zexpr}); print({{k: round(x, 2) for k, x in s.items()}})      # cells, mean, min, max, sum, area_m2" + (" (pixel centres inside the zone)" if zone else ""))
                else:
                    L.append(f"c = {v}.counts({zexpr}); print(c.head(5).round(2).to_dict('records'))      # value, pixels, area_m2, pixel_share_%, area_share_%")
                same = [x for x in vs[1:] if fresh(x).shape == r.shape]
                if same and zone:
                    L.append(f"diff = {v}.array - {same[0]}.array; ok = np.isfinite(diff) & {v}.mask({zexpr}); print('cells valid in both, inside the zone:', int(ok.sum()), '| >= 2:', int((diff[ok] >= 2).sum()), '| mean:', round(float(diff[ok].mean()), 2))")
                elif same:
                    L.append(f"diff = {v}.array - {same[0]}.array; ok = np.isfinite(diff); print('cells valid in both:', int(ok.sum()), '| >= 2:', int((diff[ok] >= 2).sum()), '| mean:', round(float(diff[ok].mean()), 2))")
            elif k == "laz":
                cl = R.laz(next(ss for vr, kd, ss in bind if vr == v)[0])["classification"].value_counts()
                L.append(f"p = {v}.df; keep = p[~p['withheld']]; b = keep[keep['classification'] == {int(cl.index[0])}]; print('all:', len(p), '| not withheld:', len(keep), '| class {int(cl.index[0])}:', len(b), '| share %:', round(pct(len(b), len(keep)), 2), '| highest z:', b['z'].max())")
                zone = next((x for x in kinds.get("geo", []) if x not in W.DERIVED), None)
                if zone:
                    zexpr = f"{zone}[{zone}[{q(str(qv[zone][0][0]))}] == {q(qv[zone][0][1])}]" if qv.get(zone) else zone
                    L.append(f"inside = {v}.inside({zexpr}); print('points inside or on the zone:', len(inside), '| by class:', inside['classification'].value_counts().head(3).to_dict())")
            elif k == "cityjson":
                m = fresh(v)
                o = m.objects
                top = o[o["n_parents"] == 0]
                oid, lod = top["id"].iloc[0], m._lod(None)
                L.append(f"o = {v}.objects; b = o[o['n_parents'] == 0]; print('buildings:', len(b), '| all CityObjects:', len(o), '| parts:', int((o['n_parents'] > 0).sum()))")
                L.append(f"m = {v}.metrics({q(lod)}); print(m.loc[{q(oid)}, ['roof_area', 'roof_area_flat', 'roof_area_sloped', 'volume']].round(2).to_dict()); print('largest roof:', m['roof_area'].idxmax(), round(m['roof_area'].max(), 2))")
                L.append(f"s = {v}.surfaces({q(oid)}, {q(lod)}); roof = s[s['semantic'] == 'RoofSurface']; print('roof tilts:', roof['tilt'].round(2).tolist(), '| areas:', roof['area'].round(2).tolist())")
            elif k == "ifc":
                m = fresh(v)
                sp = R.ifc_spaces(m.sid)
                nm = str(sp["Name"].iloc[0]) if len(sp) else "101"
                L.append(f"sp = {v}.spaces; print(sp.groupby('storey').size().to_dict()); one = sp[sp['Name'] == {q(nm)}].iloc[0]; print(one.dropna().to_dict())")
                L.append(f"g = {v}.shape({q(nm)}); print('footprint m2:', round(g['footprint_area'], 2), '| z:', round(g['zmin'], 2), round(g['zmax'], 2)); print('doors:', len({v}.elements('IfcDoor')), '| phase:', {v}.header['project_phase'])")
            elif k == "sqlite":
                d = fresh(v)
                if {"nodes", "edges"} <= set(d.tables):
                    labs = Counter(x for lj in R.sql(d.sid, "select labels_json from nodes limit 20000").iloc[:, 0] for x in json.loads(lj)).most_common(2)
                    rel = R.sql(d.sid, "select relationship_type r, count(*) n from edges group by 1 order by n desc").r.iloc[0]
                    L.append(f"b = {v}.nodes({q(labs[0][0])}); e = {v}.edges({q(rel)}); linked = b[b['node_id'].isin(e['start_node_id'])]; print('nodes:', len(b), '| with an outgoing {rel}:', len(linked), '| %:', round(pct(len(linked), len(b)), 2))")
                    if len(labs) > 1:
                        L.append(f"print('both labels:', {v}.count_nodes({q(labs[0][0])}, {q(labs[1][0])})); print('links per target:', e.groupby('end_node_id').size().sort_values(ascending=False).head(3).to_dict())")
                    try:
                        pr = d.pairs(rel)
                        W.LOG.clear()
                        key = next((c for c in pr.columns if c.startswith("end.") and re.search(r"(?i)name|naam|title|label", c) and pr[c].notna().any()), None) \
                            or next((c for c in pr.columns if c.startswith("end.") and pr[c].notna().any() and pr[c].map(lambda x: isinstance(x, str)).all()), None)
                        if key:
                            val = next((x for x in pr[key].dropna().astype(str).unique() if x and x.lower() in question.lower()), None)
                            if val:
                                L.append(f"pr = {v}.pairs({q(rel)}); one = pr[pr[{q(key)}] == {q(val)}]; print('{rel} links to {val}:', len(one), '| by start label:', one.groupby('start_labels').size().to_dict())      # edges with both end nodes")
                            else:
                                L.append(f"pr = {v}.pairs({q(rel)}); print(pr.groupby([{q(key)}, 'start_labels']).size().head(6).to_dict())      # edges with both end nodes")
                    except Exception:
                        pass
                elif d.tables:
                    L.append(f"print({v}.query('select count(*) n from \"{d.tables[0]}\"'))")
            elif k == "gtfs":
                L += gtfs_examples(v, fresh(v))
            elif k == "netex":
                d = fresh(v)
                L.append(f"s, q = {v}['stopplaces'], {v}['quays']; print(len(s), len(q)); print(s.iloc[0].dropna().to_dict())")
            elif k == "json":
                o = fresh(v)
                L.append(f"print(list({v})[:12])" if isinstance(o, dict) else f"print(len({v}))")
            elif k == "image":
                tx = fresh(v).ocr.sort_values("conf", ascending=False)["text"].astype(str)
                w = next((t for t in tx if len(t) > 5 and t.replace(" ", "").isalpha()), None)
                L.append(f"{v}.find('scale|legend')" + (f"; {v}.near({w!r})      # texts printed next to a label" if w else ""))
        except Exception:
            continue
    out, used = [], 0
    for ln in L:
        if used + len(ln) > max_chars:
            break
        out.append(ln)
        used += len(ln)
    return "\n".join(out)


def gtfs_examples(v, f) -> list:
    """Usage lines of a feed with a real date, route and stop."""
    L = []
    tb = R.GTFS.table
    routes, stops = tb(f, "routes"), tb(f, "stops")
    day = None
    if "calendar" in f.members and len(tb(f, "calendar")):
        c = tb(f, "calendar").iloc[0]
        day = str(c["start_date"])
        for i in range(7):
            x = pd.Timestamp(day) + pd.Timedelta(days=i)
            if f.active_services(x.strftime("%Y%m%d")):
                day = x.strftime("%Y%m%d")
                break
    elif "calendar_dates" in f.members and len(tb(f, "calendar_dates")):
        day = str(tb(f, "calendar_dates")["date"].iloc[0])
    W.LOG.clear()
    rn = next((str(x) for x in routes.get("route_short_name", []) if str(x).strip()), None)
    st = next((str(x) for x in stops.get("stop_name", []) if str(x).strip()), None)
    if day and rn:
        L.append(f"print({v}.services('{day}').to_dict('records'))      # which service patterns run on that date, and why")
        frm = f", from_stop={st!r}" if st else ""
        L.append(f"t = {v}.timetable('{day}', route={rn!r}); print('trips:', len(t)); print(t[['trip_id', 'departs', 'departs_local', 'to_stop', 'arrives', 'minutes', 'drop_off_type']].head(2).to_dict('records')); print('last:', t.iloc[-1]['departs_local'] if len(t) else None)")
        if st:
            L.append(f"w = {v}.timetable('{day}', after='07:00:00', before='09:00:00'{frm}); print('departures 07-09:', len(w), '| gaps in minutes:', (w['dep_s'].diff().dropna() / 60).tolist()[:6])")
            L.append(f"c = {v}.timetable('{day}', via={st!r}); print('trips that call there:', int(c['calls_at_via'].sum()), 'of', len(c)); print({v}.stop_facts({st!r}).iloc[0].to_dict())")
    if "pathways" in f.members:
        p = tb(f, "pathways").iloc[0]
        L.append(f"print('seconds, any pathway:', {v}.pathway_time({str(p['from_stop_id'])!r}, {str(p['to_stop_id'])!r}), '| without stairs (mode 2):', {v}.pathway_time({str(p['from_stop_id'])!r}, {str(p['to_stop_id'])!r}, modes=[1, 3, 4, 5, 6, 7]))")
    return L


# ------------------------------------------------------------------------------------------------ dictionaries and keys
def _frames(bind, fresh) -> list:
    """(label, frame, sid) of the table-like objects of a case, including text tables of small worksheets and record lists in JSON files."""
    key = ("frames", tuple(s for _, _, ss in bind for s in ss))
    if key in R._CACHE:
        return R._CACHE[key]
    out = []
    for var, kind, sids in bind:
        if var in W.DERIVED:
            continue
        try:
            if kind in ("table", "geo"):
                out.append((var, fresh(var), sids[0], kind))
            elif kind == "workbook":
                wb = fresh(var)
                t = wb.cells
                for sh in wb.sheets[:40]:
                    rws = Counter(r for r, c in R._sheet_cells(wb.sid)[sh])
                    if sum(1 for n in rws.values() if n >= 2) >= 4 and (t["sheet"] == sh).sum() < 4000:
                        d = wb.table(sh)
                        if 2 <= len(d.columns) <= 14:
                            out.append((f"{var}.table({sh!r})", d, wb.sid, "sheet"))
            elif kind == "doc" and C.src_ext(sids[0]) == ".xsd":
                d = R.xsd_fields(sids[0])
                if len(d) >= 3:
                    out.append((var, d.copy(), sids[0], "xsd"))
            elif kind == "doc" and C.src_ext(sids[0]) in (".pdf", ".html", ".htm", ".docx"):
                for i, d in enumerate(fresh(var).tables[:60]):
                    if 3 <= len(d) <= 2000 and 2 <= len(d.columns) <= 12:
                        out.append((f"{var}.tables[{i}]", d, sids[0], "doctable"))
                W.LOG.clear()
            elif kind == "json":
                def walk(o, path):
                    if isinstance(o, dict):
                        for k, v in o.items():
                            walk(v, f"{path}[{k!r}]")
                    elif isinstance(o, list) and len(o) >= 3 and all(isinstance(x, dict) for x in o):
                        out.append((f"pd.DataFrame({path})", pd.DataFrame(o), sids[0], "jsonlist"))
                walk(fresh(var), var)
        except Exception:
            continue
    R._CACHE[key] = out
    return out


DEF_ITEMS: list = []                # (source id, where, field, definition) of the last call of definitions()


def definitions(bind, fresh, question, max_chars=2400) -> str:
    """Column definitions and code lists found in data dictionaries of the case (any table with a column that lists the column names of another table)."""
    fr = _frames(bind, fresh)
    cols = {}
    for lab, df, sid, kind in fr:
        if kind in ("table", "geo"):
            for c in df.columns:
                cols.setdefault(_nv(c), []).append(lab)
    qs = set(stems(question))
    lines = []
    DEF_ITEMS.clear()
    for lab, df, sid, kind in fr:
        if not 3 <= len(df) <= 6000:
            continue
        best = None
        for c in df.columns:
            try:
                vals = df[c].dropna()
                if not len(vals) or not vals.iloc[:20].map(lambda v: isinstance(v, str)).all():
                    continue
                u = {_nv(v) for v in vals.unique()[:3000]}
            except Exception:
                continue
            own = {_nv(x) for x in df.columns} if kind in ("table", "geo") else set()
            hit = [x for x in u if x in cols and x not in own and any(l != lab for l in cols[x])]
            if len(hit) >= 3 and len(hit) >= 0.25 * min(len(u), len(cols)) and (best is None or len(hit) > best[1]):
                best = (c, len(hit), set(hit))
        if not best:
            continue
        fc = best[0]
        txt = [c for c in df.columns if c != fc and df[c].notna().any() and df[c].dropna().iloc[:40].map(lambda v: isinstance(v, (str, int, float)) and not isinstance(v, bool)).all()]
        multi = df.groupby(fc).size().max() > 1 if df[fc].notna().any() else False
        order = sorted(df[fc].dropna().unique(), key=lambda n: (-len(qs & set(stems(re.sub(r"[_.-]", " ", str(n)) + " " + " ".join(str(x) for x in df[df[fc] == n][txt].iloc[0].dropna().tolist())[:200]))), list(df[fc]).index(n)))
        out, used = [], 0
        for name in order:
            if _nv(name) not in best[2] and len(qs & set(stems(str(name)))) == 0 and len(df[fc].unique()) > 25:
                continue
            g = df[df[fc] == name]
            ok = lambda x: x is not None and str(x) not in ("nan", "None", "")
            if multi and len(g) > 1:
                vary = [c for c in txt if g[c].nunique(dropna=False) > 1] or txt
                codes = [c for c in vary if g[c].notna().mean() > 0.7][:3]
                body = "; ".join(" = ".join(str(int(x) if isinstance(x, float) and x.is_integer() else x)[:70] for x in r if ok(x)) for r in g[codes or vary].head(18).itertuples(index=False))
                extra = [str(x)[:120] for c in vary if c not in codes for x in g[c].dropna().unique()[:2] if ok(x)]
                body += (" (" + "; ".join(extra) + ")") if extra else ""
            else:
                body = " | ".join(f"{str(x)[:170]}" for x in g[txt].iloc[0].tolist() if ok(x))
            ln = f"- {name}: {body}"[:420]
            if used + len(ln) > max_chars:
                break
            m = re.search(r"\.table\('([^']+)'\)", lab)
            DEF_ITEMS.append((sid, C.src_name(sid) + (f", sheet {m.group(1)}" if m else "") + (f", row {g.index[0]}" if kind in ("sheet",) else ""), str(name), body[:300]))
            out.append(ln)
            used += len(ln)
        if out:
            lines.append(f"[{C.src_name(sid)}: {lab}]\n" + "\n".join(out))
        if sum(map(len, lines)) > max_chars:
            break
    # small lookup tables (code -> name) that a larger table refers to
    big = [(lab, df) for lab, df, sid, kind in fr if kind in ("table", "geo") and len(df) > 60]
    for lab, df, sid, kind in fr:
        if kind not in ("table", "sheet", "jsonlist") or not 2 <= len(df) <= 60 or not 2 <= len(df.columns) <= 7 or sum(map(len, lines)) > max_chars:
            continue
        for c in list(df.columns)[:3]:
            try:
                u = {str(x).strip() for x in df[c].dropna()}
            except Exception:
                continue
            if len(u) < 2 or len(u) < 0.95 * len(df):
                continue
            hit = next(((l2, c2) for l2, d2 in big for c2 in d2.columns if c2 != "geometry" and l2 != lab and 2 <= d2[c2].nunique() <= 80 and len({str(x).strip() for x in d2[c2].dropna().unique()} & u) >= 0.6 * d2[c2].nunique()), None)
            if hit:
                rest = [x for x in df.columns if x != c][:4]
                body = "; ".join(f"{k} = {' / '.join(str(x) for x in r)}" for k, r in zip(df[c].head(40), df[rest].head(40).itertuples(index=False)))
                lines.append(f"[{C.src_name(sid)}: {lab}] lookup for {hit[0]}[{hit[1]!r}] ({c} = {' / '.join(map(str, rest))}): {body}"[:1100])
                DEF_ITEMS.append((sid, C.src_name(sid), str(c), body[:300]))
                break
    return "\n".join(lines)[: max_chars + 1200]


_NAME_COL = re.compile(r"(?i)name|naam|nom\b|bezeichnung|label|title|titel|omschrijving|description|beschreibung|libell|genus|geslacht|gattung|type")
_CODE_TOKEN = re.compile(r"(?<![\w-])(?=[\w\-./]*[^\W\d_])[\w][\w\-./]{0,13}(?![\w-])")


def _code_map(bind, fresh) -> dict:
    """{code: [(column, name)], ...} from tables with a column of unique codes (with letters) that also occur in another table, and text columns naming them."""
    key = ("codemap", tuple(s for _, _, ss in bind for s in ss))
    if key in R._CACHE:
        return R._CACHE[key]
    fr = _frames(bind, fresh)
    vals = []
    for lab, df, sid, kind in fr:
        for c in df.columns:
            if c == "geometry":
                continue
            try:
                x = df[c].dropna()
                if len(x) and x.map(lambda v: isinstance(v, str)).all() and x.nunique() <= 20000:
                    vals.append((lab, {v.strip() for v in x.unique()}))
            except Exception:
                continue
    out = {}
    for lab, df, sid, kind in fr:
        if not 2 <= len(df) <= 5000 or kind not in ("table", "geo", "sheet", "jsonlist", "doctable"):
            continue
        cols = [c for c in df.columns if c != "geometry"]
        for c in cols[:6]:
            try:
                x = df[c].dropna()
                if len(x) < 0.9 * len(df) or not x.map(lambda v: isinstance(v, str)).all():
                    continue
                x = x.str.strip()
                if x.nunique() < 0.95 * len(x) or x.str.len().max() > 14 or not x.str.contains(r"[^\W\d_]").all() or not x.str.contains(r"\d|^[A-Z]{2,6}$").mean() > 0.8:
                    continue
            except Exception:
                continue
            u = set(x)
            if not any(l2 != lab and len(u & v2) >= min(2, len(u)) for l2, v2 in vals):
                continue
            names = []
            for c2 in cols:
                if c2 == c:
                    continue
                try:
                    t = df[c2].dropna()
                    if len(t) < 0.8 * len(df) or not t.map(lambda v: isinstance(v, str)).all() or t.str.len().mean() > 60 or t.nunique() < 0.5 * len(df):
                        continue
                    if not t.str.contains(r"[^\W\d_]{3}").mean() > 0.9:
                        continue
                    names.append((0 if _NAME_COL.search(str(c2)) else 1, cols.index(c2), c2))
                except Exception:
                    continue
            if not names:
                continue
            use = [c2 for _, _, c2 in sorted(names)[:3]]
            for _, r in df[[c] + use].iterrows():
                k = str(r[c]).strip()
                if k and k not in out:
                    out[k] = [(str(c2), str(r[c2]).strip()) for c2 in use if isinstance(r[c2], str) and r[c2].strip() and r[c2].strip() != k]
            break
    R._CACHE[key] = out
    return out


def code_names(bind, fresh, text, max_items=10) -> str:
    """Names of the codes that a program printed, from the lookup tables of the case (e.g. 'S02 = Hafen')."""
    try:
        m = _code_map(bind, fresh)
    except Exception:
        return ""
    if not m or not text:
        return ""
    low = text.lower()
    out = []
    for tok in dict.fromkeys(_CODE_TOKEN.findall(text)):
        nm = m.get(tok)
        if not nm or any(n.lower() in low for _, n in nm):
            continue
        out.append(f"{tok} = " + ", ".join(f"{n} ({c})" for c, n in nm))
        if len(out) >= max_items:
            break
    return "; ".join(out)


def key_links(bind, fresh, max_lines=5) -> str:
    """Columns through which two tables of the case can be joined (shared values), with the number of matching distinct values."""
    fr = [(lab, df) for lab, df, sid, kind in _frames(bind, fresh) if kind in ("table", "geo") or (kind == "sheet" and len(df) > 5)][:9]
    if len(fr) < 2:
        return ""
    key = ("keylinks", tuple(s for _, _, ss in bind for s in ss))
    if key in R._CACHE:
        return R._CACHE[key]
    sets = []
    for lab, df in fr:
        d = {}
        for c in list(df.columns)[:60]:
            if c == "geometry":
                continue
            try:
                x = df[c].dropna()
                if not len(x) or pd.api.types.is_datetime64_any_dtype(x) or pd.api.types.is_bool_dtype(x):
                    continue
                if pd.api.types.is_float_dtype(x) and not (x % 1 == 0).all():
                    continue
                u = x.unique()
                if not 3 <= len(u) <= 60000 or isinstance(u[0], (list, dict)):
                    continue
                isnum = pd.api.types.is_numeric_dtype(x)
                d[c] = ({str(int(v)) if isnum else str(v).strip().lower() for v in u}, isnum)
            except Exception:
                continue
        sets.append((lab, d))
    res = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            best = []
            for ca, (sa, na) in sets[i][1].items():
                for cb, (sb, nb) in sets[j][1].items():
                    n = len(sa & sb)
                    if n < 3:
                        continue
                    sm = min(len(sa), len(sb))
                    same = _nv(ca) == _nv(cb)
                    idlike = bool(re.search(r"(?i)\b(id|code|ref|nr|no|number|key|name|uprn|nummer|cod)\b|id$|code$", re.sub(r"[_.-]", " ", f"{ca} {cb}")))
                    if (na or nb) and (not (same or idlike) or sm < 12 and not same):
                        continue
                    if n >= 0.5 * sm or (same and n >= 0.2 * sm):
                        best.append((n / sm + (0.5 if same else 0) + min(len(sa), len(sb)) / 1e5, n, ca, cb, len(sa), len(sb)))
            for sc, n, ca, cb, la, lb in sorted(best, reverse=True)[:2]:
                if n >= 5 or sc > 1:
                    res.append((n, f"- {sets[i][0]}[{ca!r}] ({la} distinct) <-> {sets[j][0]}[{cb!r}] ({lb} distinct): {n} values in both"))
    out = "\n".join(x for _, x in sorted(res, key=lambda t: -t[0])[:max_lines])
    R._CACHE[key] = out
    return out


def flat_json(o, path="", out=None, limit=400) -> list:
    """Leaf values of a JSON document as 'path: value' lines (HTML tags removed)."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(o, dict):
        for k, v in o.items():
            flat_json(v, f"{path}.{k}" if path else str(k), out, limit)
    elif isinstance(o, list):
        if o and all(not isinstance(x, (dict, list)) for x in o):
            out.append(f"{path}: {', '.join(str(x) for x in o[:30])}"[:600])
        else:
            for i, v in enumerate(o[:60]):
                flat_json(v, f"{path}[{i}]", out, limit)
    elif o not in (None, "", [], {}):
        out.append(f"{path}: {re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', str(o))).strip()[:700]}")
    return out


def json_card(var, obj, sid, qt) -> str:
    lines = flat_json(obj)
    scored = sorted(range(len(lines)), key=lambda i: (-len(qt & set(tokens(re.sub(r"[_.-]", " ", lines[i])))), i))[:14]
    body = "\n".join("- " + lines[i][:330] for i in sorted(scored))
    return f"### {var}: parsed JSON   (file {C.src_name(sid)}; {len(lines)} values; top keys {list(obj)[:14] if isinstance(obj, dict) else len(obj)})\n{body}"


def card(var, kind, sids, fresh, qt, qtext) -> tuple[str, str, float]:
    obj = fresh(var)
    bonus = 0.0
    if kind in ("table", "geo"):
        long, short = df_card(var, obj, sids[0], qt)
    elif kind == "raster":
        long = raster_card(var, obj)
        short = long.split("\n")[0]
    elif kind == "laz":
        long = laz_card(var, obj)
        short = long.split("\n")[0]
    elif kind == "cityjson":
        long = city_card(var, obj)
        short = "\n".join(long.split("\n")[:2])
    elif kind == "ifc":
        long = ifc_card(var, obj)
        short = long.split("\n")[0]
    elif kind == "sqlite":
        long = db_card(var, obj)
        short = long.split("\n")[0]
    elif kind == "gtfs":
        long = gtfs_card(var, obj)
        short = long.split("\n")[0]
    elif kind == "netex":
        long = f"### {var}: NeTEx tables   (file {C.src_name(sids[0])})"
        for k, d in obj.items():
            long += f"\n{var}[{k!r}]: {len(d)} rows\n" + "\n".join(column_line(d, c)[:170] for c in list(d.columns)[:24])
        short = long.split("\n")[0]
    elif kind == "image":
        o = obj.ocr
        long = f"### {var}: ScannedImage   (file {C.src_name(sids[0])}); {len(o)} OCR text items, e.g. " + _uniq(o.sort_values("conf", ascending=False)["text"], 30, 30)
        short = long[:200]
    elif kind == "json":
        long = json_card(var, obj, sids[0], qt)
        short = long.split("\n")[0]
    elif kind == "zip":
        long = short = f"### {var}: archive members {obj[:30]}"
    else:
        long = doc_card(var, obj, kind)
        short = f"### {var}: Document   (file {obj.name})"
    toks = Counter(tokens(re.sub(r"[_.-]", " ", long)))
    score = sum(1 for w in qt if w in toks) + bonus
    for s in sids:
        nm = C.src_name(s).lower()
        if nm in qtext.lower():
            score += 60
        score += 2 * len(qt & set(tokens(re.sub(r"[_.-]", " ", nm))))
    return long, short, score


_CARD_CACHE: dict = {}


def case_text(bind, fresh, question, context="", max_chars=13000, guides_chars=5200, chosen=()) -> dict:
    """Schema cards (most relevant first, within max_chars), how-to lines for the file kinds present, and guide texts."""
    qtext = question + " " + context
    qt = set(tokens(question)) | {t for t in tokens(context) if len(t) > 3}
    cards, guides = [], []
    for sc, var, txt in wb_cards(bind, fresh, question, chosen=chosen):
        cards.append((4 + 10 * sc, var, "workbook", txt, txt.split("\n")[0] + "\n" + txt.split("\n")[1][:500]))
    for var, kind, sids in bind:
        if kind == "workbook" or var in W.DERIVED:
            continue
        try:
            long, short, sc = card(var, kind, sids, fresh, qt, qtext)
            for ch, (_, how, cc, _, par) in W.DERIVED.items():
                if par == var and how == "child":
                    l2, s2 = df_card(ch, fresh(ch), sids[0], qt, 18)
                    l2 = l2.replace(f"(file {C.src_name(sids[0])})", f"(one row per entry of {var}[{cc[0]!r}], with the columns of its parent record)", 1)
                    s2 = s2.replace(f"(file {C.src_name(sids[0])})", f"(one row per entry of {var}[{cc[0]!r}])", 1)
                    long, short = long + "\n" + l2, short + "\n" + s2
            d = f"{var}_points"
            if d in W.DERIVED and W.DERIVED[d][1] != "child":
                _, how, cc, crs, _ = W.DERIVED[d]
                add = f"\n{d}: GeoDataFrame of the same records with geometry from {', '.join(map(str, cc))}; CRS {crs}"
                long, short = long + add, short + add
        except Exception as e:
            long = short = f"### {var}: {kind} (file {', '.join(C.src_name(s) for s in sids)}) (could not be described: {type(e).__name__}: {e})"
            sc = 0.1
        if kind == "doc" and C.src_ext(sids[0]) in (".md", ".txt"):
            try:
                t = re.sub(r"[ \t]+", " ", R.doc(sids[0])).strip()
                if len(t) <= 9000:
                    guides.append((sids[0], t))
                    continue
            except Exception:
                pass
        cards.append((sc + (100 - 5 * list(chosen).index(var) if var in chosen else 0), var, kind, long, short))
    cards.sort(key=lambda x: -x[0])
    out, used, full = [], 0, []
    for i, (sc, var, kind, long, short) in enumerate(cards):
        room = max_chars - used
        if len(long) <= room or (i == 0 and room > 1500):
            t = long if len(long) <= room else long[:room].rsplit("\n", 1)[0] + "\n(card shortened)"
            full.append(var)
        elif room > 2400:
            t = long[:room].rsplit("\n", 1)[0] + "\n(card shortened)"
            full.append(var)
        else:
            t = short
        out.append(t)
        used += len(t)
        if used > max_chars + 2500:
            rest = [f"{v} ({k})" for _, v, k, _, _ in cards[i + 1:]]
            if rest:
                out.append("other variables: " + ", ".join(rest))
            break
    kinds = list(dict.fromkeys([k for _, _, k, _, _ in cards] + (["geo"] if any(t[1] != "child" for t in W.DERIVED.values()) else [])))
    g_out, gu = [], 0
    for sid, t in guides:
        if gu + len(t) > guides_chars:
            t = t[: max(guides_chars - gu, 0)].rsplit("\n", 1)[0] + " […]" if guides_chars - gu > 500 else ""
        if t:
            g_out.append(f"[{C.src_name(sid)}]\n{t}")
            gu += len(t)
    order = [v for _, v, _, _, _ in cards]
    order = [x for v in order for x in [v] + [d for d, t in W.DERIVED.items() if t[4] == v]]
    first = {}
    for v in order:
        k = next(kd for vr, kd, _ in bind if vr == v)
        first.setdefault(k, v)
    sheets = [tuple(c.split("/", 1)) for c in chosen if "/" in c] or [(v, sh) for _, v, sh, *_ in (rank_sheets(bind, fresh, question) if "workbook" in kinds else [])[:3]]
    ex = examples(bind, fresh, order, sheets, context + " " + " ".join(t for _, t in guides), question=question)
    W.LOG.clear()
    W.SEARCH.clear()
    W.READS.clear()
    return {"cards": "\n\n".join(out), "howto": "\n".join("- " + HOWTO[k].replace("{v}", first.get(k, k)) for k in kinds if k in HOWTO), "examples": ex,
            "definitions": definitions(bind, fresh, question), "def_items": list(DEF_ITEMS), "keys": key_links(bind, fresh), "guides": "\n\n".join(g_out), "kinds": kinds,
            "guide_ids": [s for s, _ in guides], "vars": {v: [k, s] for v, k, s in bind}}


# ------------------------------------------------------------------------------------------------ links: question words -> data values
def _nv(s) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w%+]+", " ", str(s).lower().replace("_", " "))).strip()


_VALUE_INDEX: dict = {}


def _add_frame(ix, label, df, max_distinct=40000):
    for c in df.columns:
        if c == "geometry":
            continue
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        try:
            vals = s.dropna()
            if not len(vals) or vals.map(lambda v: isinstance(v, (list, dict))).iloc[:50].any():
                continue
            if pd.api.types.is_float_dtype(vals) and not (vals % 1 == 0).all():
                continue
            vc = (vals.astype("int64").astype(str) if pd.api.types.is_numeric_dtype(vals) else vals.astype(str)).value_counts()
        except Exception:
            continue
        if len(vc) > max_distinct:
            continue
        for k, n in vc.items():
            nk = _nv(k)
            if 0 < len(nk) <= 80:
                ix[nk].append((label, str(c), str(k), int(n)))


def value_index(bind, fresh) -> dict:
    key = tuple(s for _, _, ss in bind for s in ss)
    if key in _VALUE_INDEX:
        return _VALUE_INDEX[key]
    _VALUE_INDEX.clear()
    ix = defaultdict(list)
    for var, kind, sids in bind:
        if var in W.DERIVED:
            continue
        try:
            if kind in ("table", "geo"):
                _add_frame(ix, var, fresh(var))
            elif kind == "workbook":
                t = fresh(var).cells
                for lab in ("row_label", "col_label", "block"):
                    for (sh, v), n in t.groupby(["sheet", lab]).size().items():
                        nk = _nv(re.sub(r"\[[^\]]*\]", " ", str(v)))
                        if 0 < len(nk) <= 80:
                            ix[nk].append((f"{var} sheet {sh!r}", lab, str(v), int(n)))
            elif kind == "gtfs":
                f = fresh(var)
                for tb in ("stops", "routes", "trips", "agency", "calendar", "pathways", "levels"):
                    if tb in f.members:
                        d = R.GTFS.table(f, tb)
                        _add_frame(ix, f"{var}.{tb}", d[[c for c in d.columns if c in ("stop_id", "stop_name", "stop_code", "route_id", "route_short_name", "route_long_name", "trip_id", "trip_headsign",
                                                                                      "agency_name", "service_id", "pathway_id", "level_id", "platform_code", "block_id")]], max_distinct=200000)
            elif kind == "sqlite":
                d = fresh(var)
                for tb in d.tables:
                    n = int(R.sql(d.sid, f'select count(*) n from "{tb}"').n[0])
                    if n <= 60000 and tb not in ("nodes", "edges"):
                        _add_frame(ix, f"{var}.table({tb!r})", R.sql(d.sid, f'select * from "{tb}"'))
                if {"nodes", "edges"} <= set(d.tables):
                    _add_frame(ix, f"{var}.nodes()", R.graph_nodes(d.sid).drop(columns=["labels"], errors="ignore"))
            elif kind == "cityjson":
                _add_frame(ix, f"{var}.objects", fresh(var).objects)
            elif kind == "ifc":
                _add_frame(ix, f"{var}.spaces", R.ifc_spaces(sids[0]))
            elif kind == "netex":
                for k, d in fresh(var).items():
                    _add_frame(ix, f"{var}[{k!r}]", d)
        except Exception:
            continue
    _VALUE_INDEX[key] = ix
    return ix


def links(bind, fresh, question, max_lines=16) -> str:
    """Values and labels of the data that occur in the question (longest matches first), with exact spelling and row counts."""
    ix = value_index(bind, fresh)
    abbr = defaultdict(list)                  # upper-case codes that abbreviate a word: ELEC <- electricity
    for key, hs in ix.items():
        if 4 <= len(key) <= 6 and key.isalpha() and any(str(h[2]).isupper() and str(h[2]).isalpha() for h in hs):
            abbr[key[:4]].append(key)
    words = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(question)]
    used, lines = set(), []
    for n in range(8, 0, -1):
        for i in range(len(words) - n + 1):
            span = range(i, i + n)
            if any(j in used for j in span):
                continue
            phrase = question[words[i][1]:words[i + n - 1][2]]
            k = _nv(phrase)
            short = False
            if not k or k not in ix:
                # simple plural of a one-word label
                if n == 1 and k.endswith("s") and len(k) > 4 and k[:-1] in ix:
                    k = k[:-1]
                elif n == 1 and len(k) >= 6 and k.isalpha() and k not in STOP and any(k.startswith(a) and len(k) >= len(a) + 3 for a in abbr.get(k[:4], [])):
                    k = max((a for a in abbr[k[:4]] if k.startswith(a)), key=len)
                    short = True
                else:
                    continue
            toks = k.split()
            if n == 1 and (k in STOP or len(k) < 2 or (k.isdigit() and len(k) < 3)):
                continue
            if all(t in STOP for t in toks):
                continue
            hits = ix[k] if not short else [h for h in ix[k] if str(h[2]).isupper()]
            if k.isdigit() and len(k) <= 4 and len(hits) > 6:
                hits = [h for h in hits if not h[0].startswith("gtfs")][:4]
            if not hits:
                continue
            used.update(span)
            by = [f"{v!r} in {lab} [{col}] ({cnt} row{'s' if cnt != 1 else ''})" for lab, col, v, cnt in sorted(hits, key=lambda h: h[3])[:5]]
            lines.append((n, i, f"- \"{phrase}\"{' (abbreviated in the data)' if short else ''}: " + "; ".join(by) + (f"; … {len(hits) - 5} more" if len(hits) > 5 else "")))
    lines.sort(key=lambda x: x[1])
    out, seen = [], set()
    for x in lines:
        body = re.sub(r'^- "([^"]+)"', lambda m: '- "' + m.group(1).lower() + '"', x[2])
        if body not in seen:
            seen.add(body)
            out.append(x[2])
    return "\n".join(out[:max_lines])


def rows_for_links(bind, fresh, question, max_rows=6, width=520) -> str:
    """Full rows for values of the question that identify one to three rows of a table (ids, names)."""
    ix = value_index(bind, fresh)
    out, seen = [], set()
    words = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(question)]
    for n in range(8, 0, -1):
        for i in range(len(words) - n + 1):
            phrase = question[words[i][1]:words[i + n - 1][2]]
            k = _nv(phrase)
            if not k or (n == 1 and (k in STOP or len(k) < 3 or (k.isdigit() and len(k) < 5))):
                continue
            for lab, col, v, cnt in ix.get(k, []):
                if cnt > 3 or "sheet" in lab or (lab, col, v) in seen:
                    continue
                seen.add((lab, col, v))
                var = lab.split(".")[0].split("[")[0]
                kind = next((kd for vr, kd, _ in bind if vr == var), None)
                if kind not in ("table", "geo"):
                    continue
                df = fresh(var)
                m = df[col].astype(str).map(_nv) == k
                for idx, r in df[m].head(3).iterrows():
                    if (var, idx) in seen:
                        continue
                    seen.add((var, idx))
                    vals = ", ".join(f"{c}={fmt(x, 60)}" for c, x in r.items() if c != "geometry" and not (isinstance(x, float) and math.isnan(x)) and x is not None and str(x) not in ("NaT", "nan"))
                    out.append(f"- {var} [{df.index.name or 'row'} {idx}] {vals[:width]}")
                if len(out) >= max_rows:
                    return "\n".join(out)
    return "\n".join(out)
