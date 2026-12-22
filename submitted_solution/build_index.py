"""Offline, deterministic indexing of every supplied source (no generative model).

Writes cache/cards/<SRC>.json  -> {"short": str, "long": str, "kind": str}
       cache/chunks.jsonl      -> {"sid", "loc", "text"} retrievable text chunks with locators
"""
from __future__ import annotations

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import re
import sys
import traceback
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import helpers as H

MAX_LONG = 5000
MAX_SHORT = 900


def fmt_val(v, n=40):
    s = repr(v) if not isinstance(v, str) else repr(v)
    return s if len(s) <= n else s[: n - 3] + "...'"


def profile_df(df: pd.DataFrame, raw: pd.DataFrame | None = None, max_cols=60) -> list[str]:
    lines = [f"rows={len(df)} columns={len(df.columns)}"]
    for c in list(df.columns)[:max_cols]:
        if c == "geometry":
            continue
        s = df[c]
        try:
            nn = int(s.isna().sum())
        except Exception:
            nn = 0
        blank = 0
        if raw is not None and c in raw.columns:
            rs = raw[c]
            blank = int(rs.map(lambda v: isinstance(v, str) and v.strip() == "").sum())
        try:
            nd = int(s.astype(str).nunique(dropna=True)) if s.dtype == object else int(s.nunique(dropna=True))
        except Exception:
            nd = -1
        kind = str(s.dtype)
        desc = f"- {c!s} [{kind}] null={nn}" + (f" blank={blank}" if blank else "") + f" distinct={nd}"
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            desc += f" min={s.min():.6g} max={s.max():.6g} mean={s.mean():.6g}"
            if nd <= 12:
                vc = s.value_counts(dropna=True).head(12)
                desc += " values: " + ", ".join(f"{k:g}:{v}" for k, v in vc.items())
        else:
            try:
                vc = s.astype(object).where(s.notna(), None).dropna().astype(str).value_counts()
                if nd <= 15:
                    desc += " values: " + "; ".join(f"{k!r}×{v}" for k, v in vc.items() if len(k) <= 90)
                else:
                    desc += " top: " + "; ".join(f"{fmt_val(k, 40)}×{v}" for k, v in vc.head(6).items())
            except Exception:
                pass
        lines.append(desc)
    if len(df.columns) > max_cols:
        lines.append(f"... {len(df.columns) - max_cols} more columns: " + ", ".join(map(str, list(df.columns)[max_cols:])))
    return lines


def head_rows(df: pd.DataFrame, n=3, width=1200) -> str:
    d = df.drop(columns=[c for c in df.columns if c == "geometry"], errors="ignore").head(n)
    rows = []
    for idx, r in d.iterrows():
        items = ", ".join(f"{k}={fmt_val(v, 30)}" for k, v in r.items())
        rows.append(f"  [{d.index.name or 'idx'} {idx}] {items}")
    s = "\n".join(rows)
    return s[:width]


def file_format_facts(sid) -> str:
    """Encoding, BOM, delimiter and decimal-comma facts of a delimited text file."""
    p = C.src_path(sid)
    if C.src_ext(sid) not in (".csv", ".txt", ".tsv"):
        return ""
    raw = p.read_bytes()
    boms = 0
    while raw[boms * 3:boms * 3 + 3] == b"\xef\xbb\xbf":
        boms += 1
    try:
        raw.decode("utf-8")
        enc = "valid UTF-8"
    except UnicodeDecodeError as e:
        enc = f"NOT valid UTF-8 (first bad byte at offset {e.start}); decodes as cp1252/Windows-1252"
    text = C.decode_bytes(raw[:200000])[0]
    delim = C.sniff_delimiter(text[:5000])
    crlf = "CRLF" if b"\r\n" in raw[:20000] else "LF"
    return f"file format: {enc}; UTF-8 BOMs at start: {boms}; delimiter {delim!r}; line endings {crlf}"


def card_table(sid) -> tuple[str, str, list]:
    raw = H.load(sid, raw=True)
    df = H.load(sid)
    name = C.src_name(sid)
    loc = "physical CSV line (header=line 1)" if C.src_ext(sid) in (".csv", ".txt") else "record position (0-based)"
    long = [f"{sid} {name}: table; index={loc}; load('{sid}') (typed) or load('{sid}', raw=True) (exact strings)"]
    ff = file_format_facts(sid)
    if ff:
        dec = [c for c in raw.columns if raw[c].astype(str).str.fullmatch(r"-?\d+,\d+").mean() > 0.5]
        long.append(ff + (f"; decimal-comma numbers in columns {dec[:12]} (e.g. '1,5' means 1.5)" if dec else ""))
    long += profile_df(df, raw)
    long.append("first rows:\n" + head_rows(raw))
    short = f"{sid} {name}: table rows={len(df)}; columns: " + ", ".join(map(str, df.columns[:40]))
    return short, "\n".join(long), []


def card_json(sid) -> tuple[str, str, list]:
    obj = H.read_json(sid)
    name = C.src_name(sid)
    recs = H._json_records(obj)
    if isinstance(obj, dict) and obj.get("type") == "FeatureCollection" and isinstance(obj.get("features"), list) and obj["features"] and isinstance(obj["features"][0], dict) and "properties" in obj["features"][0]:
        return card_geo(sid)
    if recs is not None and recs and isinstance(recs[0], dict) and not (isinstance(obj, dict) and "CityObjects" in json.dumps(obj)[:2000]):
        short, long, _ = card_table(sid)
        nested = sorted({k for r in recs[:200] for k, v in r.items() if isinstance(v, (list, dict))})
        if nested:
            long += "\nnested fields (lists/dicts, use read_json for full structure): " + ", ".join(nested)
            ex = {k: recs[0].get(k) for k in nested}
            long += "\nexample nested values: " + C.jdump(ex)[:1500]
        return short, long, []
    # generic / metadata JSON: show structure + text for retrieval
    txt = json.dumps(obj, ensure_ascii=False, indent=1)
    struct = describe_structure(obj)
    long = f"{sid} {name}: JSON document (read_json('{sid}'))\nstructure:\n{struct}"
    if "CityObjects" in txt[:5000] or (isinstance(obj, dict) and obj.get("type") in ("CityJSON", "FeatureCollection") and "CityObjects" in txt):
        long += "\n" + cityjson_summary(sid)
    short = f"{sid} {name}: JSON document; top-level keys: " + (", ".join(list(obj.keys())[:20]) if isinstance(obj, dict) else f"list[{len(obj)}]")
    chunks = chunk_text(sid, txt, "json") if len(txt) < 200_000 else []
    return short, long, chunks


def describe_structure(o, depth=0, maxd=4, out=None, key="$"):
    out = [] if out is None else out
    pad = "  " * depth
    if isinstance(o, dict):
        out.append(f"{pad}{key}: object{{{len(o)}}}")
        if depth < maxd:
            for k, v in list(o.items())[:30]:
                describe_structure(v, depth + 1, maxd, out, k)
    elif isinstance(o, list):
        out.append(f"{pad}{key}: list[{len(o)}]")
        if o and depth < maxd:
            describe_structure(o[0], depth + 1, maxd, out, "[0]")
    else:
        out.append(f"{pad}{key}: {fmt_val(o, 70)}")
    return "\n".join(out[:120]) if depth == 0 else out


def cityjson_summary(sid) -> str:
    try:
        objs = H.cityjson_objects(sid)
    except Exception as e:
        return f"(cityjson parse failed: {e})"
    types = Counter(v["type"] for v in objs.values())
    lods = Counter(g["lod"] + ":" + g["type"] for v in objs.values() for g in v["geometry"])
    attrs = sorted({k for v in objs.values() for k in v["attributes"]})
    return (f"CityJSON objects={len(objs)} types={dict(types)} geometries={dict(lods)}\n"
            f"helpers: cityjson_objects('{sid}', ...) merges pages; cityjson_surfaces(geom, 'RoofSurface'); "
            f"surface_area, plan_area, tilt_degrees, solid_volume\nattribute keys: " + ", ".join(attrs)[:1500])


def card_geo(sid) -> tuple[str, str, list]:
    name = C.src_name(sid)
    try:
        lyrs = H.layers(sid)
    except Exception:
        lyrs = [None]
    parts, shorts = [], []
    multi = len(lyrs) > 1
    for lyr in lyrs[:5]:
        gdf = H.geo(sid, layer=lyr) if multi else H.geo(sid)
        lyr = lyr if multi else None
        gt = Counter(gdf.geometry.geom_type.fillna("None"))
        empty = int(gdf.geometry.isna().sum() + gdf.geometry.is_empty.sum()) if len(gdf) else 0
        b = gdf.total_bounds if len(gdf) else []
        legacy = H._legacy_crs(sid)
        hdr = (f"{sid} {name}" + (f" layer={lyr}" if lyr else "") + f": vector features={len(gdf)} crs={gdf.crs.to_string() if gdf.crs else None}"
               + (f" (legacy crs member {legacy})" if legacy else "") + f" geometry types={dict(gt)} empty/null geometries={empty} bounds={np.round(b, 3).tolist() if len(b) else b}")
        parts.append(hdr + f"\nload via geo('{sid}'" + (f", layer='{lyr}'" if lyr else "") + ")")
        props = pd.DataFrame(gdf.drop(columns="geometry"))
        parts += profile_df(H._infer(props.astype(object).where(props.notna(), None)) if len(props.columns) else props)
        parts.append("first rows:\n" + head_rows(props))
        shorts.append(f"{sid} {name}" + (f"[{lyr}]" if lyr else "") + f": {len(gdf)} features {dict(gt)} crs={gdf.crs.to_string() if gdf.crs else None}; fields: " + ", ".join(map(str, props.columns[:30])))
    return " | ".join(shorts), "\n".join(parts), []


def card_sheet(sid) -> tuple[str, str, list]:
    name = C.src_name(sid)
    out, chunks = [f"{sid} {name}: workbook; sheets={H.sheets(sid)}. lookup('{sid}', row_label, col_label, sheet=, block=) or tidy('{sid}') for labelled numeric cells; cell('{sid}', sheet, 'B7') = stored value, cell_text(...) = displayed text, find_cells('{sid}', regex)"], []
    for sh in H.sheets(sid):
        cells = H._sheet_cells(sid)[sh]
        if not cells:
            out.append(f"## sheet {sh!r}: empty")
            continue
        maxr = max(r for r, _ in cells)
        maxc = max(c for _, c in cells)
        out.append(f"## sheet {sh!r}: used range A1:{H._col_letter(maxc)}{maxr}, nonempty cells={len(cells)}")
        rows = {}
        for (r, c), (v, t) in sorted(cells.items()):
            disp = t if t not in (None, "") else ("" if v is None else str(v))
            if isinstance(v, float) and t and t != str(v) and t.replace(",", "") != f"{v:g}":
                disp = f"{t} (stored {v:.10g})"
            rows.setdefault(r, []).append((c, f"{H._col_letter(c)}{r}={disp[:50]}"))
        full = [f"r{r}: " + " | ".join(x for _, x in items) for r, items in sorted(rows.items())]
        # header-like rows: first rows containing several text cells; shown in full (capped)
        shown = 0
        hdr_rows = []
        for r, items in sorted(rows.items()):
            texts = sum(1 for c, x in items if (not re.search(r"=-?[\d.,]+( \(stored|$)", x)) or re.search(r"=(19|20)\d\d(\.0)?$", x))
            if texts >= max(3, len(items) // 2) and shown < 4 and len(items) >= 3:
                sig = tuple(x.split("=", 1)[1] for _, x in items[1:6])
                if any(sig == tuple(y.split("=", 1)[1] for _, y in rows[h][1:6]) for h in hdr_rows):
                    continue
                hdr_rows.append(r)
                shown += 1
        for r in hdr_rows:
            out.append("header r%d: " % r + " | ".join(x for _, x in rows[r])[:900])
        out.append("rows (first cells):")
        for r, items in sorted(rows.items())[:70]:
            if r in hdr_rows:
                continue
            out.append(f"r{r}: " + " | ".join(x for _, x in items[:4]) + (" ..." if len(items) > 4 else ""))
        if len(rows) > 70:
            out.append(f"... {len(rows) - 70} more nonempty rows (use find_cells)")
        for i in range(0, len(full), 10):
            block = full[i:i + 10]
            r0 = block[0].split(":")[0][1:]
            chunks.append({"sid": sid, "loc": f"{name}, sheet {sh}, rows {r0}-{block[-1].split(':')[0][1:]}",
                           "text": f"[sheet {sh}]\n" + "\n".join(b[:1500] for b in block)})
    short = f"{sid} {name}: workbook sheets: " + ", ".join(H.sheets(sid))
    return short, "\n".join(out), chunks


def chunk_text(sid, text, loc_prefix, size=1400, overlap=200) -> list:
    name = C.src_name(sid)
    chunks = []
    paras = re.split(r"\n\s*\n", text)
    buf, start_line = "", 1
    line_no = 1
    for p in paras:
        if len(buf) + len(p) > size and buf:
            chunks.append({"sid": sid, "loc": f"{name}, {loc_prefix} line {start_line}", "text": buf.strip()})
            tail = buf[-overlap:]
            buf = tail
            start_line = line_no
        buf += p + "\n\n"
        line_no += p.count("\n") + 2
        while len(buf) > size * 1.6:
            chunks.append({"sid": sid, "loc": f"{name}, {loc_prefix} line {start_line}", "text": buf[:size].strip()})
            buf = buf[size - overlap:]
    if buf.strip():
        chunks.append({"sid": sid, "loc": f"{name}, {loc_prefix} line {start_line}", "text": buf.strip()})
    return chunks


def card_doc(sid) -> tuple[str, str, list]:
    name = C.src_name(sid)
    pages = H._doc_pages(sid)
    chunks = []
    total = sum(len(t) for _, t in pages)
    for loc, txt in pages:
        if C.src_ext(sid) == ".pdf":
            for k, ch in enumerate(chunk_text(sid, txt, loc)):
                ch["loc"] = f"{name}, physical {loc}"
                chunks.append(ch)
        else:
            chunks += chunk_text(sid, txt, "text")
    first = pages[0][1].strip()[:600].replace("\n", " ")
    kind = "PDF" if C.src_ext(sid) == ".pdf" else C.src_ext(sid)[1:].upper()
    long = (f"{sid} {name}: {kind} document, {len(pages)} page(s), {total} chars. doc('{sid}'), page('{sid}', n), grep('{sid}', regex)\n"
            f"begins: {first}")
    short = f"{sid} {name}: {kind} document ({len(pages)} pages)"
    return short, long, chunks


def card_raster(sid) -> tuple[str, str, list]:
    r = H.raster(sid)
    a = r["array"]
    nd = r["nodata"]
    valid = a[~np.isnan(a)] if nd is None or (isinstance(nd, float) and np.isnan(nd)) else a[a != nd]
    uniq = np.unique(valid)
    vals = ""
    if len(uniq) <= 40:
        vc = Counter(valid.astype(int).tolist()) if np.all(np.mod(uniq, 1) == 0) else Counter(valid.tolist())
        vals = " value counts: " + ", ".join(f"{k}:{v}" for k, v in sorted(vc.items()))
    else:
        vals = f" valid min={valid.min():.6g} max={valid.max():.6g} mean={valid.mean():.6g}" if len(valid) else ""
    t = r["transform"]
    long = (f"{C.src_name(sid)} ({sid}): raster {r['shape'][1]}x{r['shape'][0]} (cols x rows), dtype={r['profile'].get('dtype')}, crs={r['crs']}, "
            f"pixel size=({t.a}, {t.e}), origin=({t.c}, {t.f}), bounds={tuple(round(x, 6) for x in r['bounds'])}, nodata={nd}, "
            f"valid pixels={valid.size} of {a.size}.{vals}\ntags={C.jdump(r['tags'])[:600]}\n"
            f"helpers: raster('{sid}') -> dict(array float64, transform, crs, nodata, res, shape); mask_centres_in(r, geom); geodesic_pixel_areas(r)")
    short = f"{sid} {C.src_name(sid)}: raster {r['shape']} crs={r['crs']} nodata={nd}"
    return short, long, []


def card_laz(sid) -> tuple[str, str, list]:
    h = H.laz_header(sid)
    df = H.laz(sid)
    cls = df.classification.value_counts().sort_index()
    rn = df.return_number.value_counts().sort_index()
    flags = {f: int(df[f].sum()) for f in ("withheld", "synthetic", "key_point", "overlap") if f in df}
    long = (f"{C.src_name(sid)} ({sid}): LAS/LAZ point cloud. header: {C.jdump(h)[:1500]}\n"
            f"records={len(df)}; classification counts: " + ", ".join(f"{k}:{v}" for k, v in cls.items()) +
            "\nreturn_number counts: " + ", ".join(f"{k}:{v}" for k, v in rn.items()) +
            f"\nflag counts: {flags}; x[{df.x.min():.3f},{df.x.max():.3f}] y[{df.y.min():.3f},{df.y.max():.3f}] z[{df.z.min():.3f},{df.z.max():.3f}]\n"
            f"helpers: laz('{sid}') -> DataFrame(x,y,z,classification,return_number,number_of_returns,withheld,...); laz_header('{sid}'); points_in(df, geom)")
    short = f"{sid} {C.src_name(sid)}: point cloud {len(df)} records"
    return short, long, []


def card_sqlite(sid) -> tuple[str, str, list]:
    t = H.sql(sid, "select name, sql from sqlite_master where type='table'")
    out = [f"{sid} {C.src_name(sid)}: SQLite; sql('{sid}', query)"]
    for _, r in t.iterrows():
        n = H.sql(sid, f'select count(*) n from "{r["name"]}"').n[0]
        out.append(f"table {r['name']} rows={n}: {r['sql']}")
    names = set(t.name)
    if {"nodes", "edges"} <= names:
        labels = H.sql(sid, "select labels_json, count(*) n from nodes group by labels_json order by n desc")
        out.append("node label sets: " + "; ".join(f"{a}:{b}" for a, b in zip(labels.labels_json, labels.n)))
        rels = H.sql(sid, "select relationship_type, count(*) n from edges group by 1 order by n desc")
        out.append("edge types: " + "; ".join(f"{a}:{b}" for a, b in zip(rels.relationship_type, rels.n)))
        out.append(f"helpers: graph_nodes('{sid}', label='Building') expands properties as p.<key>; graph_edges('{sid}', rel='ENRICHED_BY')")
        # property keys per label
        for lab in [l for l in json.loads("[]")]:
            pass
        sample = H.sql(sid, "select labels_json, properties_json from nodes group by labels_json")
        for _, r in sample.iterrows():
            keys = list(json.loads(r.properties_json).keys())
            out.append(f"properties of {r.labels_json}: " + ", ".join(keys)[:700])
    if "projection_metadata" in names:
        md = H.sql(sid, "select * from projection_metadata")
        out.append("projection_metadata: " + "; ".join(f"{a}={b[:80]}" for a, b in zip(md.key, md.value_json)))
    long = "\n".join(out)
    return f"{sid} {C.src_name(sid)}: SQLite " + ", ".join(t.name), long, []


def card_zip(sid) -> tuple[str, str, list]:
    members = H.zip_members(sid)
    out = [f"{sid} {C.src_name(sid)}: ZIP with {members}. load_zip_member('{sid}', 'stops.txt'); GTFS('{sid}') feed helper"]
    for m in members:
        if m.lower().endswith((".txt", ".csv")):
            df = H.load_zip_member(sid, m)
            raw = H.load_zip_member(sid, m, raw=True)
            out.append(f"## {m}")
            out += profile_df(df, raw, max_cols=25)
    return f"{sid} {C.src_name(sid)}: ZIP members " + ", ".join(members), "\n".join(out), []


def card_ifc(sid) -> tuple[str, str, list]:
    hd = H.ifc_header(sid)
    st = H.ifc_storeys(sid)
    sp = H.ifc_spaces(sid)
    f = H._ifc(sid)
    cnt = Counter(e.is_a() for e in f)
    out = [f"{sid} {C.src_name(sid)}: IFC schema={hd['schema']} project={hd['project_name']!r} phase={hd['project_phase']!r} time={hd['time_stamp']}",
           f"originating system: {hd['originating_system']}", "declared units: " + "; ".join(hd["units"]),
           "storeys (raw elevation in project length unit, aggregated spaces): " + "; ".join(f"{r.Name} elev={r.Elevation_raw} spaces={r.n_spaces_aggregated}" for r in st.itertuples()),
           f"IfcSpace count={len(sp)}; helpers: ifc_header('{sid}'), ifc_storeys('{sid}'), ifc_spaces('{sid}') (columns below), ifc_space_shape('{sid}', name) -> zmin/zmax/footprint/footprint_area/bbox/bbox_area in metres"]
    out += profile_df(H._infer(sp.astype(object).where(sp.notna(), None)), max_cols=40)
    out.append("entity counts (top 25): " + ", ".join(f"{k}:{v}" for k, v in cnt.most_common(25)))
    return f"{sid} {C.src_name(sid)}: IFC {hd['schema']} with {len(sp)} IfcSpace", "\n".join(out), []


def card_xml(sid) -> tuple[str, str, list]:
    from lxml import etree
    p = H.path(sid)
    size = p.stat().st_size
    tags = Counter()
    for ev, el in etree.iterparse(str(p), events=("end",), huge_tree=True):
        tags[etree.QName(el).localname] += 1
        el.clear()
    out = f"{sid} {C.src_name(sid)}: XML {size} bytes; element counts: " + ", ".join(f"{k}:{v}" for k, v in tags.most_common(60))
    chunks = chunk_text(sid, C.read_text(p), "xml") if size < 300_000 else []
    return f"{sid} {C.src_name(sid)}: XML", out, chunks


def card_image(sid) -> tuple[str, str, list]:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(H.path(sid))
    W, Hh = im.size
    name = C.src_name(sid)
    chunks = []
    try:
        ocr = H.image_ocr(sid)
    except Exception as e:
        return f"{sid} {name}: image {im.size}", f"{sid} {name}: image {W}x{Hh} (OCR failed: {e})", []
    good = ocr[ocr.conf >= 0.6] if len(ocr) else ocr
    cell = 800
    if len(good):
        good = good.assign(gx=(good.cx // cell).astype(int), gy=(good.cy // cell).astype(int))
        for (gx, gy), grp in good.groupby(["gx", "gy"]):
            grp = grp.sort_values(["cy", "cx"])
            words = " | ".join(grp.text.tolist())
            if len(words.strip()) < 3:
                continue
            chunks.append({"sid": sid, "loc": f"{name}, OCR region x {gx * cell}-{(gx + 1) * cell} px, y {gy * cell}-{(gy + 1) * cell} px",
                           "text": f"[OCR text read from map image {name}, region x {gx * cell}-{(gx + 1) * cell}, y {gy * cell}-{(gy + 1) * cell}] " + words})
    long = (f"{sid} {name}: scanned image {W}x{Hh} px, no text layer. Non-generative OCR read {len(ocr)} text items "
            f"({len(good)} with confidence >= 0.6); OCR text is indexed by image region for search_documents. "
            "OCR can misread historical lettering; colours and symbols are not captured by OCR.")
    return f"{sid} {name}: scanned image (OCR text searchable)", long, chunks


def build_card(sid):
    ext = C.src_ext(sid)
    name = C.src_name(sid)
    if ext in (".csv", ".tsv") or (ext == ".txt" and C.is_gtfs_name(name)):
        return card_table(sid)
    if ext in (".md", ".txt", ".html", ".htm", ".pdf", ".docx"):
        return card_doc(sid)
    if ext == ".json":
        return card_json(sid)
    if ext in (".geojson", ".gpkg", ".gml"):
        return card_geo(sid)
    if ext in (".xlsx", ".ods", ".xls"):
        return card_sheet(sid)
    if ext in (".tif", ".tiff"):
        return card_raster(sid)
    if ext in (".laz", ".las"):
        return card_laz(sid)
    if ext == ".sqlite":
        return card_sqlite(sid)
    if ext == ".zip":
        return card_zip(sid)
    if ext == ".ifc":
        return card_ifc(sid)
    if ext in (".xml", ".xsd"):
        return card_xml(sid)
    if ext in (".jpg", ".jpeg", ".png"):
        return card_image(sid)
    return f"{sid} {name}", f"{sid} {name}: unhandled type {ext}", []


def main(only=None):
    C.CARDS_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = []
    if C.CHUNKS_PATH.exists() and only:
        all_chunks = [json.loads(l) for l in open(C.CHUNKS_PATH, encoding="utf-8") if json.loads(l)["sid"] not in only]
    sids = only or sorted(C.manifest())
    for i, sid in enumerate(sids):
        try:
            short, long, chunks = build_card(sid)
        except Exception as e:
            traceback.print_exc()
            short, long, chunks = f"{sid} {C.src_name(sid)}", f"{sid} {C.src_name(sid)}: (card failed: {e})", []
        long = long if len(long) <= MAX_LONG else long[:MAX_LONG] + " ...[truncated]"
        kind = C.src_ext(sid)
        (C.CARDS_DIR / f"{sid}.json").write_text(json.dumps({"short": short[:MAX_SHORT], "long": long, "kind": kind}, ensure_ascii=False))
        all_chunks += chunks
        print(f"[{i+1}/{len(sids)}] {sid} {C.src_name(sid)} chunks={len(chunks)} card={len(long)}", flush=True)
        H._CACHE.clear()
    with open(C.CHUNKS_PATH, "w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    print("chunks:", len(all_chunks))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
