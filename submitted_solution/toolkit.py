"""Deterministic, forgiving tool implementations for native tool calling (no generative model).

Each tool returns a JSON-serialisable dict with the result, row counts, notes about any automatic
repairs (fuzzy column names, category values) and an evidence locator string."""
from __future__ import annotations

import ast
import difflib
import json
import math
import operator
import re
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd


def _is_text(s) -> bool:
    """Object or pandas string dtype (pandas 3 reads text columns as StringDtype)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)

import common as C
import helpers as H

MAX_ROWS = 12


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if hasattr(v, "geom_type"):
        return f"<{v.geom_type}>"
    return v


# ------------------------------------------------------------------ table resolution
RASTER_EXTS = {".tif", ".tiff"}
VECTOR_EXTS = {".geojson", ".gpkg", ".gml", ".shp", ".csv", ".json", ".zip"}
_PLACEHOLDER_SYNONYMS = {"dsm": ["dsm", "surface", "dom"], "surface": ["dsm", "surface", "dom"], "dtm": ["dtm", "terrain", "dgm", "ground"],
                         "terrain": ["dtm", "terrain", "dgm", "ground"], "areas": ["area", "zone", "boundar", "polygon", "district"],
                         "zones": ["area", "zone", "boundar", "polygon", "district"], "boundaries": ["boundar", "zone", "area", "admin"],
                         "map": ["map", "cover", "landcover", "worldcover"], "landcover": ["cover", "landcover", "worldcover", "map"]}


def _placeholder_match(source: str, pool: list, kinds=None):
    """Resolve an invented ID such as 'SRC_dsm' or 'SRC_terrain.tif' to an active source by name words
    (and file kind when known). Returns a Source_ID only when the match is unique."""
    pool = [x for x in pool if not kinds or C.src_ext(x) in kinds]
    words = [w for w in re.split(r"[^a-z0-9]+", source.lower().replace("src_", " ")) if w and w not in
             ("x", "y", "z", "a", "b", "tif", "tiff", "json", "geojson", "csv", "src", "file", "source", "id")]
    scored = []
    for x in pool:
        nm = C.src_name(x).lower()
        s = sum(1 for w in words if any(syn in nm for syn in _PLACEHOLDER_SYNONYMS.get(w, [w])) and len(w) >= 3)
        scored.append((s, x))
    scored.sort(key=lambda t: -t[0])
    if scored and scored[0][0] > 0 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
        return scored[0][1]
    if kinds and len(pool) == 1:
        return pool[0]
    return None


def _split_source(source: str, kinds=None):
    """Parse 'SRC_x', 'SRC_x::sub', 'SRC_x filename', 'filename', tolerating invented IDs and redundant filenames.
    kinds: optional set of file extensions expected by the calling tool (used only to resolve invented IDs)."""
    source = str(source).strip()
    sub = source.split("::", 1)[1].strip() if "::" in source else ""
    head = source.split("::", 1)[0]
    ids = [m for m in re.findall(r"SRC_[0-9a-f]{12}", source) if m in C.manifest()]
    active = list(ACTIVE)
    sid = None
    if ids and (not active or ids[0] in active):
        sid = ids[0]
    else:
        # resolve by original filename mentioned anywhere in the string
        pool = active or list(C.manifest())
        hits = [x for x in pool if C.src_name(x).lower() in source.lower()]
        if not hits:  # file name without its extension, e.g. 'Consumption_headline_EW_2024'
            hits = [x for x in pool if len(Path(C.src_name(x)).stem) >= 6 and Path(C.src_name(x)).stem.lower() in source.lower()
                    and (not kinds or C.src_ext(x) in kinds)]
            hits.sort(key=lambda x: (C.src_ext(x) != ".xlsx", C.src_ext(x)))
            hits = hits[:1]
        if hits:
            sid = max(hits, key=lambda x: len(C.src_name(x)))
        elif ids:
            sid = ids[0]
        elif active:
            sid = _placeholder_match(head, active, kinds)
    if sid is None:
        listing = "; ".join(f"{x} = {C.src_name(x)}" for x in active[:20])
        raise KeyError(f"Unknown source {source!r}. Use one of these Source_IDs: {listing}")
    name = C.src_name(sid)
    if sub and re.search(r"\.[A-Za-z0-9]{2,7}$", sub) and sub.lower() != name.lower():
        other = [x for x in (active or list(C.manifest())) if C.src_name(x).lower() == sub.lower()]
        if other:
            sid, name, sub = other[0], C.src_name(other[0]), ""
    if sub and (sub.lower() == name.lower() or sub.lower() in head.lower()):
        sub = ""
    if sub.lower() in ("sheet name", "sheet", "member", "table", "data", "records") or re.fullmatch(r"<[^<>]*>", sub):
        sub = ""
    return sid, sub


def resolve_table(source: str, raw: bool = False):
    """Return (DataFrame, description, notes) for a source spec:
    SRC_x (CSV/TXT/JSON/GeoJSON/GPKG), SRC_x::<sheet> (workbook sheet as table), SRC_x::<member>
    (ZIP member), SRC_x::spaces / ::storeys (IFC), SRC_x::nodes:<Label> / ::edges:<TYPE> (graph SQLite)."""
    sid, sub = _split_source(source)
    ext = C.src_ext(sid)
    name = C.src_name(sid)
    notes = []
    if ext == ".zip":
        members = H.zip_members(sid)
        if not sub:
            raise ValueError(f"{sid} is a ZIP; use source '{sid}::<member>' with one of {members}")
        cand = [m for m in members if m == sub or m.endswith("/" + sub) or m.replace(".txt", "") == sub.replace(".txt", "")]
        if not cand:
            raise ValueError(f"No member {sub!r} in {name}; members: {members}")
        return H.load_zip_member(sid, cand[0], raw=raw), f"{name} member {cand[0]}", notes
    if ext in (".xlsx", ".ods", ".xls"):
        shs = H.sheets(sid)
        sh = sub or None
        if sh and sh not in shs:
            close = difflib.get_close_matches(sh, shs, n=1, cutoff=0.4)
            if not close:
                raise ValueError(f"No sheet {sh!r}; sheets: {shs}")
            notes.append(f"sheet {sh!r} interpreted as {close[0]!r}")
            sh = close[0]
        if sh:
            t = _proper_table(sid, sh)
            if t is not None:
                return t[0], f"{name}, sheet {sh} (header row {t[1]}; index = worksheet row)", notes
        td = H.tidy(sid, sh)
        td.index.name = "cell_record"
        return td, f"{name}" + (f", sheet {sh}" if sh else ", all sheets") + " as labelled numeric cells (columns sheet, cell, title, block, row_label, col_label, value, text)", notes
    if ext == ".ifc":
        if sub.lower().startswith("storey"):
            return H.ifc_storeys(sid), f"{name} IfcBuildingStorey list", notes
        return H.ifc_spaces(sid), f"{name} IfcSpace list", notes
    if ext == ".sqlite":
        if sub.lower().startswith("edges"):
            rel = sub.split(":", 1)[1] if ":" in sub else None
            return H.graph_edges(sid, rel), f"{name} edges" + (f" of type {rel}" if rel else ""), notes
        label = sub.split(":", 1)[1] if ":" in sub else None
        return H.graph_nodes(sid, label), f"{name} nodes" + (f" with label {label}" if label else ""), notes
    if ext in (".geojson", ".gpkg", ".gml"):
        g = H.geo(sid)
        return g, f"{name} ({len(g)} features, CRS {g.crs.to_string() if g.crs else None})", notes
    if ext == ".laz":
        return H.laz(sid), f"{name} point records", notes
    if ext == ".xml" and "netex" in name.lower():
        tabs = H.netex_tables(sid)
        key = (sub or "stopplaces").lower().replace(".txt", "")
        key = {"stops": "stopplaces", "stop_places": "stopplaces", "stopplace": "stopplaces", "quay": "quays", "equipments": "equipment",
               "lifts": "equipment", "equipmentplaces": "equipment"}.get(key, key)
        if key not in tabs:
            raise ValueError(f"NeTEx tables: {list(tabs)}; use 'SRC_x::stopplaces', '::quays' or '::equipment'")
        return tabs[key], f"{name} NeTEx {key}", notes
    if ext == ".json" and sub:
        recs = H._json_records(H.read_json(sid)) or []
        idk = next((k for k in ("rnb_id", "id", "ID", "_id") if recs and k in recs[0]), None)
        rows = []
        for i, r in enumerate(recs):
            items = r.get(sub)
            if items is None:
                continue
            for it in (items if isinstance(items, list) else [items]):
                rec = {"parent_record": i}
                if idk:
                    rec[idk] = r.get(idk)
                if isinstance(it, dict):
                    for k, v in it.items():
                        rec[k] = v if not isinstance(v, (dict, list)) else json.dumps(v, ensure_ascii=False)
                else:
                    rec[sub] = it
                rows.append(rec)
        if not rows and recs and sub not in recs[0]:
            raise ValueError(f"no nested field {sub!r}; record keys: {list(recs[0].keys())}")
        df = pd.DataFrame(rows)
        df.index.name = "link"
        return (H._infer(df.astype(object).where(df.notna(), None)) if not raw else df), f"{name}, nested '{sub}' entries (one row per entry, with parent {idk})", notes
    if ext == ".json" and not sub:
        obj = H.read_json(sid)
        recs = H._json_records(obj)
        if isinstance(obj, dict) and not (recs and isinstance(recs[0], dict)) and "CityObjects" not in obj:
            row = {str(k): (v if not isinstance(v, (dict, list)) else json.dumps(v, ensure_ascii=False)[:400]) for k, v in obj.items()}
            lists = [k for k, v in obj.items() if isinstance(v, list) and v and isinstance(v[0], dict)]
            df = pd.DataFrame([row])
            df.index.name = "object"
            notes.append("JSON object shown as one row of its top-level fields (nested values as JSON text)" +
                         (f"; nested record lists as tables: {', '.join(f'{sid}::{k}' for k in lists)}" if lists else ""))
            return df, f"{name} (top-level JSON object fields)", notes
    if ext in DOC_EXTS or (ext == ".txt" and not C.is_gtfs_name(name)):
        raise TypeError(f"{name} is a document, not a table")
    if ext in (".tif", ".tiff"):
        raise TypeError(f"{name} is a raster image; use raster_zonal(raster='{sid}', ...)")
    if ext in (".jpg", ".jpeg", ".png"):
        raise TypeError(f"{name} is a scanned image; use search_documents (OCR text) or inspect_image")
    try:
        return H.load(sid, raw=raw), name, notes
    except ValueError as e:
        if ext == ".json":
            raise TypeError(f"{name} is a JSON document, not a list of records") from e
        raise


def as_geo(df, notes):
    """Give a plain table point geometry from lat/lon-like columns (EPSG:4326) when it has none."""
    if hasattr(df, "geometry") and "geometry" in getattr(df, "columns", []):
        return df
    import geopandas as gpd
    cols = {c.lower(): c for c in df.columns}
    for wc in ("wkt_geom", "wkt", "the_geom", "geom", "geometry_wkt", "shape"):
        if wc in cols:
            from shapely import wkt as _wkt
            vals = df[cols[wc]].astype(str)
            if vals.str.match(r"^\s*(MULTI)?(POINT|POLYGON|LINESTRING)", case=False).mean() > 0.9:
                geoms = vals.map(lambda t: _wkt.loads(t) if t and t.strip() else None)
                notes.append(f"geometry parsed from WKT column {cols[wc]!r} (CRS not declared in the file)")
                return gpd.GeoDataFrame(df.copy(), geometry=geoms, crs=None)
    # flattened GeoJSON geometry objects in JSON records: '<name>.type' + '<name>.coordinates' (e.g. point / shape)
    pairs = [c[:-5] for c in df.columns if str(c).endswith(".type") and f"{str(c)[:-5]}.coordinates" in df.columns]
    pairs = [p_ for p_ in pairs if df[f"{p_}.type"].astype(str).isin(["Point", "MultiPoint", "LineString", "MultiLineString", "Polygon", "MultiPolygon"]).mean() > 0.8]
    if pairs:
        from shapely.geometry import shape as _shape
        want_poly = re.search(r"(?i)footprint|polygon|outline|shape|area|perimeter", QUESTION or "")
        pairs.sort(key=lambda p_: (0 if (df[f"{p_}.type"].astype(str).str.contains("Polygon").mean() > 0.5) == bool(want_poly) else 1))
        p_ = pairs[0]
        def mk(t, c):
            try:
                return _shape({"type": t, "coordinates": c}) if isinstance(c, (list, tuple)) else None
            except Exception:
                return None
        geoms = [mk(t, c) for t, c in zip(df[f"{p_}.type"], df[f"{p_}.coordinates"])]
        notes.append(f"geometry built from the GeoJSON object '{p_}' in each record (WGS84 lon/lat, the GeoJSON default)" +
                     (f"; other geometry objects: {[x for x in pairs if x != p_]}" if len(pairs) > 1 else ""))
        return gpd.GeoDataFrame(df.copy(), geometry=geoms, crs="EPSG:4326")
    for la, lo in (("stop_lat", "stop_lon"), ("latitude", "longitude"), ("lat", "lon"), ("lat", "lng"), ("y", "x")):
        if la in cols and lo in cols:
            lat, lon = _num(df[cols[la]]), _num(df[cols[lo]])
            if lat.dropna().between(-90, 90).all() and lon.dropna().between(-180, 180).all():
                notes.append(f"points built from {cols[lo]}/{cols[la]} as WGS84 lon/lat")
                return gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    raise ValueError("source has no geometry and no latitude/longitude columns")


def _proper_table(sid, sh):
    """Return (DataFrame, header_row) when a sheet is a rectangular table with one header row, else None."""
    g = H.grid(sid, sh, values="stored")
    if g.empty:
        return None
    for r in g.index[:15]:
        vals = [v for v in g.loc[r].tolist() if v is not None and str(v).strip() != ""]
        if len(vals) >= 3 and all(isinstance(v, str) for v in vals):
            hdr_cols = [c for c in g.columns if g.at[r, c] is not None and str(g.at[r, c]).strip() != ""]
            body = g.loc[r + 1:, hdr_cols]
            body = body.dropna(how="all")
            if len(body) >= 5 and body.notna().mean().mean() >= 0.8 and (g.loc[r + 1:].drop(columns=hdr_cols).notna().sum().sum() <= 0.05 * body.size):
                t = H.table(sid, sh, header_row=r)
                return t, r
            return None
    return None


def _match_column(df: pd.DataFrame, col: str, notes: list) -> str:
    if col in df.columns:
        return col
    cols = [str(c) for c in df.columns]
    norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in cols}
    k = re.sub(r"[^a-z0-9]", "", str(col).lower())
    if k in norm:
        notes.append(f"column {col!r} -> {norm[k]!r}")
        return norm[k]
    elsewhere = _sources_with_columns([col], None)
    if elsewhere:
        raise KeyError(f"column {col!r} not found; columns: {cols[:60]}. {col!r} is a column of " +
                       ", ".join(f"{e} ({C.src_name(e.split('::')[0])})" for e in elsewhere[:4]) + ": query the source the question names")
    close = difflib.get_close_matches(str(col), cols, n=1, cutoff=0.75) or difflib.get_close_matches(k, list(norm), n=1, cutoff=0.75)
    if close:
        c = close[0] if close[0] in cols else norm[close[0]]
        notes.append(f"column {col!r} -> {c!r}")
        return c
    raise KeyError(f"column {col!r} not found; columns: {cols[:60]}")


def _is_blank(s: pd.Series) -> pd.Series:
    return s.isna() | s.map(lambda v: isinstance(v, str) and v.strip() == "")


def _num(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s
    return pd.to_numeric(s.map(lambda v: str(v).strip().replace(",", ".") if isinstance(v, str) and re.fullmatch(r"-?\d+,\d+", v.strip()) else v), errors="coerce")


TOTAL_WORDS = ["total", "yhteensä", "yhteensa", "insgesamt", "gesamt", "totaal", "summa", "kokku", "totalt", "suma", "razem", "ukupno", "toplam", "all"]


def _apply_filter(df: pd.DataFrame, f: dict, notes: list) -> pd.Series:
    if {"row_label", "col_label", "block"} <= set(df.columns) and f.get("column") not in df.columns and f.get("value") is not None:
        # labelled-cell view: interpret an unknown column filter as 'any label equals the value'
        v = str(f.get("value")).strip().lower()
        vals = [v] + (TOTAL_WORDS if v in TOTAL_WORDS else [])
        lab = pd.Series(False, index=df.index)
        for col in ("block", "row_label", "col_label", "sheet"):
            sv = df[col].fillna("").astype(str).str.strip().str.lower()
            lab |= sv.isin(vals)
        if not lab.any():
            for col in ("block", "row_label", "col_label", "title"):
                lab |= df[col].fillna("").astype(str).str.lower().str.contains(re.escape(v), regex=True)
        notes.append(f"filter on {f.get('column')!r} interpreted as: any of block/row_label/col_label/sheet matches {f.get('value')!r}")
        return lab
    if {"row_label", "col_label"} <= set(df.columns) and f.get("column") in ("row_label", "col_label", "block") and str(f.get("value", "")).strip().lower() in TOTAL_WORDS:
        sv = df[f["column"]].fillna("").astype(str).str.strip().str.lower()
        m = sv.isin(TOTAL_WORDS)
        if m.any():
            notes.append(f"{f['column']}: 'total' matched total-row labels {sorted(set(df.loc[m, f['column']].astype(str)))[:5]}")
            return m
    pseudo = str(f.get("column", "")).strip().lower()
    if pseudo in ("line", "_row", "row", "csv_line", "line_number", "index", "record", "_line", "record_number", "row_number") and f.get("column") not in df.columns:
        idx = pd.Series(df.index, index=df.index)
        val0 = f.get("value")
        try:
            iv = int(float(val0)) if val0 is not None and str(f.get("op", "==")).strip() in ("==", "=") else None
        except (TypeError, ValueError):
            iv = None
        first = idx.iloc[0] if len(idx) else None
        if iv is not None and isinstance(first, (int, np.integer)) and not (idx == iv).any() or (
                iv is not None and pseudo in ("record", "record_number", "row_number") and isinstance(first, (int, np.integer))):
            # natural-language numbering: 'line 1' / 'record 1' / 'row 1' = the first data record
            pos = iv - 1 if iv >= 1 else 0
            if 0 <= pos < len(df):
                notes.append(f"{f.get('column')} {iv} read as data record number {iv} (file locator {df.index.name or 'row'} {idx.iloc[pos]}; the header is not a record)")
                m = pd.Series(False, index=df.index)
                m.iloc[pos] = True
                return m
        df = df.assign(**{"__idx__": idx})
        f = dict(f, column="__idx__")
    col = _match_column(df, f.get("column"), notes)
    op = str(f.get("op", "==")).strip().lower()
    val = f.get("value")
    s = df[col]
    aliases = {"=": "==", "eq": "==", "equals": "==", "is": "==", "ne": "!=", "<>": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<=",
               "isnull": "is_null", "null": "is_null", "notnull": "not_null", "is_not_null": "not_null", "blank": "is_blank",
               "is_empty": "is_blank", "empty": "is_blank", "not_empty": "not_blank", "nonblank": "not_blank", "not in": "not_in", "like": "contains"}
    op = aliases.get(op, op)
    if op == "is_null":
        return s.isna()
    if op == "not_null":
        return s.notna()
    if op == "is_blank":
        return _is_blank(s)
    if op == "not_blank":
        return ~_is_blank(s)
    if op in (">", ">=", "<", "<=", "between"):
        if val is None or (isinstance(val, str) and not val.strip()):
            notes.append(f"filter {col} {op} has no value; ignored")
            return pd.Series(True, index=df.index)
        x = _num(s)
        if op == "between":
            lo, hi = (val if isinstance(val, (list, tuple)) else re.split(r"\s*(?:,|\band\b|\.\.|–|-(?=\s))\s*", str(val)) + [None, None])[:2]
            try:
                return (x >= float(lo)) & (x <= float(hi))
            except (TypeError, ValueError):
                d = _as_dates(s)
                if d is None:
                    raise
                notes.append(f"{col}: compared as dates")
                return (d >= pd.to_datetime(str(lo))) & (d <= pd.to_datetime(str(hi)))
        try:
            v = float(val)
        except (TypeError, ValueError):
            d = _as_dates(s)
            if d is None:
                raise ValueError(f"{col} {op} {val!r}: the value is not a number and the column does not hold dates")
            v = pd.to_datetime(str(val), dayfirst=not re.match(r"\d{4}-", str(val)))
            notes.append(f"{col}: compared as dates with {v.date()}")
            x = d
        return {">": x > v, ">=": x >= v, "<": x < v, "<=": x <= v}[op]
    if op in ("contains", "not_contains", "startswith", "endswith", "regex"):
        st = s.astype(str).where(s.notna(), "")
        v = str(val)
        if op == "contains":
            return st.str.contains(v, case=False, regex=False)
        if op == "not_contains":
            return ~st.str.contains(v, case=False, regex=False)
        if op == "startswith":
            return st.str.startswith(v)
        if op == "endswith":
            return st.str.endswith(v)
        return st.str.contains(v, regex=True)
    if op in ("in", "not_in"):
        vals = val if isinstance(val, (list, tuple)) else [val]
        mask = pd.Series(False, index=df.index)
        for v in vals:
            mask |= _equals(s, v, notes, col)
        return ~mask if op == "not_in" else mask
    if op in ("==", "!="):
        m = _equals(s, val, notes, col)
        if op == "==" and not m.any() and val is not None and str(val).strip() and str(val).strip().lower() not in _NULL_WORDS:
            alt = _value_elsewhere(df, col, val)
            if len(alt) == 1:
                c2, m2 = alt[0]
                notes.append(f"no row of {col!r} equals {val!r}; the value occurs in column {c2!r} ({int(m2.sum())} rows), so that column was used")
                return m2
            if alt:
                notes.append(f"no row of {col!r} equals {val!r}; it occurs in columns " + ", ".join(f"{c2!r} ({int(m2.sum())} rows)" for c2, m2 in alt[:5]))
            elif _is_text(s):
                top = s.dropna().astype(str).str.strip().value_counts().head(10)
                if len(top):
                    notes.append((f"most common values of {col!r}: " + "; ".join(f"{k[:40]!r}={v}" for k, v in top.items()))[:420])
        return ~m if op == "!=" else m
    raise ValueError(f"unknown filter op {op!r}")


def _value_elsewhere(df: pd.DataFrame, col: str, val) -> list:
    """Other text columns where val occurs exactly (ignoring case and outer spaces): [(column, mask), ...]."""
    v = str(val).strip().lower()
    if len(df) > 400_000 or len(v) < 2:
        return []
    out = []
    for c in df.columns:
        if c == col or str(c) == "geometry" or not _is_text(df[c]):
            continue
        try:
            sv = df[c].map(lambda x: x.strip().lower() if isinstance(x, str) else (str(x).lower() if isinstance(x, (int, float)) and not pd.isna(x) else None))
        except Exception:
            continue
        m = sv == v
        if m.any():
            out.append((c, m.fillna(False)))
    out.sort(key=lambda t: -int(t[1].sum()))
    return out


_NULL_WORDS = {"none", "null", "nan", "na", "n/a", "<null>", "(null)", "(blank)", "blank", "empty", "missing"}


def _blank_mask(s: pd.Series, notes: list, col: str, given) -> pd.Series:
    """'' / None / 'null'-like filter values mean: null, empty or space-only text."""
    n_null = int(s.isna().sum())
    m = _is_blank(s)
    notes.append(f"{col}: {given!r} interpreted as blank = {n_null} null + {int(m.sum()) - n_null} empty/space-only text = {int(m.sum())} rows")
    return m


_CODEBOOK: dict = {}


def _codebook() -> pd.DataFrame:
    """Code lists found in the active workbooks: rows (field, code, label) from a sheet with field-name, code/value and label columns."""
    key = tuple(ACTIVE)
    if key in _CODEBOOK:
        return _CODEBOOK[key]
    parts = []
    for s in ACTIVE:
        if C.src_ext(s) not in (".xlsx", ".ods", ".xls"):
            continue
        try:
            for sh in H.sheets(s):
                t = _proper_table(s, sh)
                if t is None:
                    continue
                df = t[0]
                cols = {str(c).strip().lower(): c for c in df.columns}
                fcol = next((cols[c] for c in cols if re.fullmatch(r"(field|variable|column|attribute)[ _]?(name)?", c)), None)
                ccol = next((cols[c] for c in cols if re.fullmatch(r"(code(/format)?|value|code value|format value)", c)), None)
                lcol = next((cols[c] for c in cols if re.fullmatch(r"(label|description|meaning|code label|value label)", c)), None)
                if fcol is None or ccol is None or lcol is None:
                    continue
                x = pd.DataFrame({"field": df[fcol].astype(str).str.strip().str.lower(), "code": df[ccol], "label": df[lcol].astype(str).str.strip(),
                                  "where": f"{C.src_name(s)}, sheet {sh}"})
                parts.append(x[x["label"].ne("") & x["label"].ne("nan") & x["code"].notna()])
        except Exception:
            continue
    cb = pd.concat(parts) if parts else pd.DataFrame(columns=["field", "code", "label", "where"])
    _CODEBOOK[key] = cb
    return cb


def _code_for_label(col: str, val) -> list:
    """[(code, label, where)] for a text label of a coded column (exact label first, then a unique partial match)."""
    cb = _codebook()
    if cb.empty:
        return []
    rows = cb[cb["field"] == str(col).strip().lower()]
    if rows.empty:
        return []
    v = str(val).strip().lower()
    ex = rows[rows["label"].str.lower() == v]
    if ex.empty:
        ex = rows[rows["label"].str.lower().str.contains(re.escape(v), regex=True)]
        if len(ex) > 3:
            return []
    return [(r.code, r.label, r.where) for r in ex.itertuples()]


def _labels_for(col: str) -> dict:
    cb = _codebook()
    if cb.empty:
        return {}
    rows = cb[cb["field"] == str(col).strip().lower()]
    return {str(r.code).strip().split(".0")[0] if re.fullmatch(r"-?\d+\.0", str(r.code).strip()) else str(r.code).strip(): r.label for r in rows.itertuples()}


def _equals(s: pd.Series, val, notes: list, col: str) -> pd.Series:
    if val is None:
        return _blank_mask(s, notes, col, None) if _is_text(s) else s.isna()
    if isinstance(val, str) and (val.strip() == "" or val.strip().lower() in _NULL_WORDS):
        exact = s.astype(str).where(s.notna(), None) == val
        if val.strip() == "" or not exact.fillna(False).any():
            return _blank_mask(s, notes, col, val)
    if pd.api.types.is_numeric_dtype(s):
        try:
            return s == float(val)
        except (TypeError, ValueError):
            try:
                fv = float(str(val).strip().replace(",", "."))
                notes.append(f"{col}: {val!r} compared as the number {fv} (the column holds numbers; source text may use a decimal comma)")
                return s == fv
            except (TypeError, ValueError):
                pass
    st = s.astype(str).where(s.notna(), None)
    v = str(val)
    m = st == v
    if m.any():
        return m.fillna(False)
    ms = st.str.strip() == v.strip()
    if ms.any():
        notes.append(f"{col}: matched {v!r} after trimming spaces")
        return ms.fillna(False)
    mc = st.str.strip().str.lower() == v.strip().lower()
    if mc.any():
        notes.append(f"{col}: matched {v!r} ignoring letter case")
        return mc.fillna(False)
    vs = v.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{1,2}(?::\d{2}){0,2})?", vs):
        pref = st.str.strip().str.replace("T", " ", regex=False)
        vq = vs.replace("T", " ")
        mp = pref.str.startswith(vq + (" " if len(vq) == 10 else "")) | (pref == vq)
        if len(vq) > 10 and not mp.any():
            # '2012-03-25 1:15' / '2012-03-25 01:15' against '2012-03-25 01:15:00'
            try:
                ts = pd.to_datetime(pref, errors="coerce")
                mp = ts == pd.Timestamp(vq)
            except Exception:
                pass
        if mp.fillna(False).any():
            notes.append(f"{col}: {vs!r} matched {int(mp.fillna(False).sum())} timestamp row(s) " +
                         ("of that calendar day" if len(vq) == 10 else "at that time"))
            return mp.fillna(False)
        dts = _as_dates(s)
        if dts is not None and len(vq) == 10:
            md = dts == pd.Timestamp(vq)
            if md.fillna(False).any():
                notes.append(f"{col}: {vs!r} compared as a calendar date ({int(md.fillna(False).sum())} rows)")
                return md.fillna(False)
    try:
        fv = float(v)
        x = _num(s)
        mn = x == fv
        if mn.any():
            return mn.fillna(False)
    except (TypeError, ValueError):
        pass
    if not re.fullmatch(r"-?\d+(\.\d+)?", v.strip()):
        codes = _code_for_label(col, v)
        if codes:
            cm = pd.Series(False, index=s.index)
            for code, lab, where in codes:
                try:
                    cm |= (_num(s) == float(code)) if pd.api.types.is_numeric_dtype(s) or re.fullmatch(r"-?\d+(\.\d+)?", str(code).strip()) else (st == str(code))
                except (TypeError, ValueError):
                    cm |= st == str(code)
            notes.append(f"{col}: label {v!r} looked up in the code list ({codes[0][2]}): " + ", ".join(f"code {c} = {l!r}" for c, l, _ in codes[:4]))
            return cm.fillna(False)
    cats = st.dropna().unique()
    if len(cats) <= 5000:
        pref = [c for c in cats if str(c).lower().startswith(v.strip().lower())]
        if len(pref) == 1:
            notes.append(f"{col}: value {v!r} interpreted as category {pref[0]!r}")
            return (st == pref[0]).fillna(False)
        sub = [c for c in cats if v.strip().lower() in str(c).lower()]
        if len(sub) == 1:
            notes.append(f"{col}: value {v!r} interpreted as category {sub[0]!r}")
            return (st == sub[0]).fillna(False)
        if len(pref) > 1 or len(sub) > 1:
            notes.append(f"{col}: {v!r} is ambiguous; candidate values: {(pref or sub)[:8]}")
    notes.append(f"{col}: no row equals {v!r}")
    return m.fillna(False)


def _locator(desc: str, filters, extra: str = "") -> str:
    fs = "; ".join(f"{f.get('column')} {f.get('op', '==')} {f.get('value')!r}" if f.get("value") is not None else f"{f.get('column')} {f.get('op')}" for f in (filters or []))
    return desc + (f", filter: {fs}" if fs else "") + (f", {extra}" if extra else "")


def _rows_preview(df: pd.DataFrame, columns=None, limit=MAX_ROWS):
    d = df.drop(columns=[c for c in df.columns if str(c) == "geometry"], errors="ignore")
    if columns:
        keep = [c for c in columns if c in d.columns]
        d = d[keep] if keep else d
    d = d.head(limit)
    out = []
    for idx, r in d.iterrows():
        rec = {"_row": _jsonable(idx)}
        for k, v in r.items():
            if isinstance(v, str) and len(v) > 120:
                v = v[:120] + "..."
            rec[str(k)] = _jsonable(v)
        out.append(rec)
    return out


# ------------------------------------------------------------------ tools
DOC_EXTS = {".pdf", ".html", ".htm", ".docx", ".md"}


def _doc_fallback(source, filters):
    sid, _ = _split_source(source)
    page_f = [f for f in (filters or []) if "page" in str(f.get("column", "")).lower()]
    if page_f:
        try:
            return read_document(sid, page=int(float(page_f[0].get("value"))))
        except Exception:
            pass
    words = " ".join(str(f.get("value", "")) for f in (filters or []) if f.get("value") is not None) or C.src_name(sid)
    r = search_documents(words, sources=[sid], k=4)
    r["note"] = "this source is a document, not a table: showing the most relevant passages (use search_documents/read_document)"
    return r


GEO_MEASURES = {"area", "length", "perimeter", "bounds", "bbox_area", "centroid", "lonlat", "is_valid"}
MEASURE_ALIASES = {"percentage": "share", "percent": "share", "proportion": "share", "fraction": "share", "ratio": "share", "distinct": "count_distinct", "unique": "count_distinct", "nunique": "count_distinct", "distinct_count": "count_distinct",
                   "count_unique": "count_distinct", "average": "mean", "avg": "mean", "total": "sum", "list": "rows", "show": "rows",
                   "records": "rows", "select": "rows", "lookup": "rows", "nulls": "null_report", "missing": "null_report", "null_count": "null_report",
                   "blank": "null_report", "dupes": "duplicates", "duplicate": "duplicates", "frequency": "value_counts", "counts": "value_counts",
                   "valuecounts": "value_counts", "group_count": "value_counts", "maximum": "max", "minimum": "min", "number": "count", "len": "count"}


_DATE_LIKE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})")


def _as_dates(s: pd.Series):
    """Parse a text column as dates when most non-empty values look like dates (ISO or day-first d/m/Y)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if not _is_text(s):
        return None
    v = s.dropna().astype(str).str.strip()
    v = v[v != ""]
    if len(v) == 0 or v.map(lambda x: bool(_DATE_LIKE.match(x))).mean() < 0.6:
        return None
    if v.str.match(r"^\d{4}-\d{2}-\d{2}").mean() >= 0.6:
        return pd.to_datetime(s.astype(str).str.strip().str[:10], format="%Y-%m-%d", errors="coerce")
    return pd.to_datetime(s.astype(str).str.strip().str.split(" ").str[0], format="%d/%m/%Y", errors="coerce")


def _eval_expression(df: pd.DataFrame, expression: str, notes: list) -> pd.Series:
    """Evaluate a per-row expression over columns (names as written, optionally in backticks).
    Date-like text columns become dates and date differences become days."""
    expr = str(expression)
    env = {"np": np, "abs": np.abs, "round": np.round}
    cols = sorted([c for c in df.columns if str(c) != "geometry"], key=lambda c: -len(str(c)))
    k = 0
    for c in cols:
        name = str(c)
        pat = re.compile(r"`" + re.escape(name) + r"`|(?<![\w.'\"])" + re.escape(name) + r"(?![\w'\"])")
        if not pat.search(expr):
            continue
        var = f"_c{k}"
        k += 1
        s = df[c]
        d = _as_dates(s)
        if d is not None:
            s = d
            notes.append(f"column {name!r} parsed as dates")
        elif _is_text(s) and not any(m in expr for m in (".str", "==", "!=")):
            s = pd.to_numeric(s, errors="coerce")
        env[var] = s
        expr = pat.sub(var, expr)
    if k == 0:
        raise ValueError(f"expression {expression!r} names no column; columns: {[str(c) for c in df.columns if str(c) != 'geometry'][:50]}")
    res = eval(compile(expr, "<expression>", "eval"), {"__builtins__": {}}, env)
    if not isinstance(res, pd.Series):
        res = pd.Series(res, index=df.index)
    if pd.api.types.is_timedelta64_dtype(res):
        res = res.dt.days
        notes.append("date difference expressed in days (end date minus start date, i.e. excluding the starting day)")
    return res


def _query_expression(df, sel, desc, total, measure, expression, columns, limit, notes, filters, source):
    val = _eval_expression(sel, expression, notes)
    out = {"source": str(source), "table": desc, "total_rows": total, "matched_rows": int(len(sel)), "expression": str(expression)}
    show = sel.copy()
    show["_value"] = val
    if pd.api.types.is_bool_dtype(val) or set(pd.Series(val).dropna().unique()) <= {True, False}:
        b = val.fillna(False).astype(bool)
        out["result"] = {"true": int(b.sum()), "false": int((~b).sum()), "rows_evaluated": int(len(b)), "true_pct": (100.0 * b.sum() / len(b)) if len(b) else None}
        out["examples_true"] = _rows_preview(show[b], columns, 5)
    elif measure in ("max", "min"):
        x = pd.to_numeric(val, errors="coerce")
        out["non_null_values"] = int(x.notna().sum())
        if x.notna().any():
            ext = getattr(x, measure)()
            out["result"] = _jsonable(ext)
            out["rows_at_extreme"] = _rows_preview(show[x == ext], columns, 5)
            out["next_rows"] = _rows_preview(show.loc[x.sort_values(ascending=(measure == "min")).dropna().index[:6]], columns, 6)
    elif measure in ("sum", "mean", "median", "std"):
        x = pd.to_numeric(val, errors="coerce")
        out["non_null_values"] = int(x.notna().sum())
        out["result"] = _jsonable(getattr(x, measure)())
    elif measure == "value_counts":
        vc = val.value_counts(dropna=False)
        out["result"] = [{"value": _jsonable(k), "count": int(v)} for k, v in vc.head(max(limit, 15)).items()]
    elif measure in ("count", "count_distinct"):
        out["result"] = int(val.notna().sum()) if measure == "count" else int(val.nunique(dropna=True))
    else:  # rows: largest values first
        x = pd.to_numeric(val, errors="coerce")
        order = x.sort_values(ascending=False).index if x.notna().any() else show.index
        out["result"] = _rows_preview(show.loc[order], (columns or []) + ["_value"] if columns else None, limit)
    out["notes"] = notes
    out["evidence"] = _locator(desc, filters, f"{measure} of {expression}")
    return out


def _hashable(v):
    if isinstance(v, (dict, list, set, tuple)):
        return json.dumps(v, sort_keys=True, default=str, ensure_ascii=False)
    if hasattr(v, "wkt"):
        return v.wkt
    return v


def _merge_same_column(filters, notes):
    """Several '==' filters on one column cannot all hold: read them as 'any of these values' (OR)."""
    if not filters:
        return filters
    eq = {}
    for f in filters:
        if isinstance(f, dict) and str(f.get("op", "==")).strip().lower() in ("==", "=", "eq", "equals", "is") and f.get("value") is not None:
            eq.setdefault(f.get("column"), []).append(f)
    multi = {c: fs for c, fs in eq.items() if len(fs) > 1 and len({json.dumps(x.get("value"), default=str) for x in fs}) > 1}
    if not multi:
        return filters
    out, done = [], set()
    for f in filters:
        c = f.get("column") if isinstance(f, dict) else None
        if c in multi:
            if c not in done:
                vals = [x.get("value") for x in multi[c]]
                out.append({"column": c, "op": "in", "value": vals})
                notes.append(f"several '==' filters on {c!r} combined as: {c} is any of {vals}")
                done.add(c)
            continue
        out.append(f)
    return out


def _named_columns(filters, column, group_by, columns) -> list:
    cols = [f.get("column") for f in (filters or []) if isinstance(f, dict) and f.get("column")]
    for c in [column] + (group_by if isinstance(group_by, list) else [group_by]) + (columns if isinstance(columns, list) else [columns]):
        if c:
            cols.append(c)
    return [str(c) for c in cols]


def _norm_col(c) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def _zip_member_for(sid, cols: list):
    """Pick the ZIP member (table) that has the named columns; smallest such table first."""
    import zipfile
    best = []
    with zipfile.ZipFile(C.src_path(sid)) as z:
        for info in z.infolist():
            if not info.filename.lower().endswith((".txt", ".csv")):
                continue
            try:
                with z.open(info) as fh:
                    head = fh.readline().decode("utf-8-sig", "replace").strip()
            except Exception:
                continue
            hdr = {_norm_col(h.strip().strip('"')) for h in head.split(",")}
            hit = sum(1 for c in cols if _norm_col(c) in hdr)
            best.append((hit, -info.file_size, info.filename))
    best.sort(reverse=True)
    if best and best[0][0] > 0:
        return best[0][2], [b[2] for b in best if b[0] == best[0][0]]
    return None, []


_COLS_CACHE: dict = {}


def _columns_of(s) -> list:
    """[(source spec, {normalised column names}), ...] for one source (workbook sheets that are proper tables included); cached."""
    if s in _COLS_CACHE:
        return _COLS_CACHE[s]
    out = []
    ext = C.src_ext(s)
    try:
        if ext in (".xlsx", ".ods", ".xls"):
            for sh in H.sheets(s):
                t = _proper_table(s, sh)
                if t is not None:
                    out.append((f"{s}::{sh}", {_norm_col(c) for c in t[0].columns}))
        elif ext in (".csv", ".json", ".geojson", ".gpkg", ".gml", ".tsv") or (ext == ".txt" and C.is_gtfs_name(C.src_name(s))):
            df, _, _ = resolve_table(s)
            out.append((s, {_norm_col(c) for c in df.columns}))
    except Exception:
        pass
    _COLS_CACHE[s] = out
    return out


def _source_with_columns(cols: list, exclude):
    """The one other active table source whose columns include all the named columns (after normalising), else None."""
    want = {_norm_col(c) for c in cols if c}
    if not want:
        return None
    hits = _sources_with_columns(cols, exclude)
    return hits[0] if len(hits) == 1 else None


def _sources_with_columns(cols: list, exclude) -> list:
    want = {_norm_col(c) for c in cols if c}
    return [spec for s in ACTIVE if s != exclude for spec, have in _columns_of(s) if want and want <= have]


_Q_COND = re.compile(r"(?<![\w-])([A-Za-z_][\w.-]*?)\s*(>=|<=|!=|==|=|>|<|\u2265|\u2264)\s*(-?\d+(?:\.\d+)?)(?![\w.])")


def _ops_as_written(filters, notes):
    """A numeric filter whose column and number match a condition written literally in the question
    (e.g. 'Height>0') takes the question's operator ('>' rather than '>=')."""
    if not filters or not QUESTION:
        return filters
    written = {}
    for col, op, num in _Q_COND.findall(QUESTION):
        op = {"\u2265": ">=", "\u2264": "<=", "=": "=="}.get(op, op)
        try:
            written.setdefault((col.lower(), float(num)), set()).add(op)
        except ValueError:
            pass
    if not written:
        return filters
    out = []
    for f in filters:
        if isinstance(f, dict) and f.get("column") is not None:
            op = {"=": "==", "eq": "==", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}.get(str(f.get("op", "==")).strip(), str(f.get("op", "==")).strip())
            try:
                key = (str(f["column"]).strip().lower(), float(f.get("value")))
            except (TypeError, ValueError):
                key = None
            ops = written.get(key) if key else None
            if ops and op in (">", ">=", "<", "<=", "==", "!=") and op not in ops and len(ops) == 1:
                new_op = next(iter(ops))
                notes.append(f"filter {f['column']} {op} {f.get('value')} changed to {f['column']} {new_op} {f.get('value')} as written in the question")
                f = dict(f, op=new_op)
        out.append(f)
    return out


def query_table(source, filters=None, measure="count", column=None, group_by=None, columns=None, limit=MAX_ROWS, percentile=None, **extra):
    notes = []
    if isinstance(filters, dict):
        filters = [filters]
    filters = _merge_same_column(filters, notes)
    filters = _ops_as_written(filters, notes)
    try:
        sid_q, sub_q = _split_source(source)
    except KeyError:
        sid_q, sub_q = None, ""
    if sid_q and C.src_ext(sid_q) == ".zip" and not sub_q:
        named = _named_columns(filters, column, group_by, columns)
        member, ties = _zip_member_for(sid_q, named)
        if member:
            out = query_table(f"{sid_q}::{member}", filters=filters, measure=measure, column=column, group_by=group_by, columns=columns, limit=limit, percentile=percentile, **extra)
            if isinstance(out, dict):
                out.setdefault("notes", []).insert(0, f"{C.src_name(sid_q)} is a ZIP; used member {member} (it has the named columns" + (f"; other candidates: {ties[1:4]}" if len(ties) > 1 else "") + ")")
            return out
    no_redirect = extra.pop("_no_redirect", False)
    if not no_redirect and sid_q and C.src_ext(sid_q) in (".xlsx", ".ods", ".xls") and not sub_q:
        named = _named_columns(filters, column, group_by, columns)
        label_cols = {"block", "rowlabel", "collabel", "sheet", "title", "value", "text", "cell", "heading"}
        if named and not any(_norm_col(c) in label_cols for c in named):
            other = _source_with_columns(named, sid_q)
            if other and other.split("::")[0] != sid_q:
                out = query_table(other, filters=filters, measure=measure, column=column, group_by=group_by, columns=columns, limit=limit, percentile=percentile, _no_redirect=True, **extra)
                if isinstance(out, dict):
                    out.setdefault("notes", []).insert(0, f"{C.src_name(sid_q)} is a workbook without columns {named}; used {C.src_name(other.split('::')[0])}, which has them")
                return out
    if not no_redirect and sid_q:
        try:
            return _query_table(source, filters, measure, column, group_by, columns, limit, percentile, notes, **extra)
        except KeyError as e:
            if "not found; columns" not in str(e):
                raise
            other = _source_with_columns(_named_columns(filters, column, group_by, columns), sid_q)
            if not other:
                raise
            out = query_table(other, filters=filters, measure=measure, column=column, group_by=group_by, columns=columns, limit=limit, percentile=percentile, _no_redirect=True, **extra)
            if isinstance(out, dict):
                out.setdefault("notes", []).insert(0, f"{C.src_name(sid_q)} has no such column; used {C.src_name(other.split('::')[0])}" + (f" sheet {other.split('::')[1]}" if "::" in other else "") + ", which has all the named columns")
            return out
    return _query_table(source, filters, measure, column, group_by, columns, limit, percentile, notes, **extra)


def _question_columns(df, question, filters=None):
    """Columns whose names the question spells out as a word (ID-like names first; filtered columns last)."""
    fcols = {str(f.get("column")) for f in (filters or []) if isinstance(f, dict)}
    hits = []
    for c in df.columns:
        name = str(c)
        if name == "geometry" or len(name) < 2:
            continue
        flags = 0 if len(name) <= 3 else re.I
        if re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", question, flags):
            hits.append(name)
    return sorted(hits, key=lambda n: (n in fcols, not bool(_ID_NAME.search(n)), -len(n)))


def _query_table(source, filters, measure, column, group_by, columns, limit, percentile, notes, **extra):
    measure = str(measure or "count").lower().strip()
    measure = MEASURE_ALIASES.get(measure, measure)
    if column is None and extra.get("field"):
        column = extra["field"]
    if isinstance(column, list):
        column = column[0] if column else None
    if column is None and columns and measure not in ("rows", "duplicates"):
        column = columns[0] if isinstance(columns, list) else columns
    if isinstance(filters, dict):
        filters = [filters]
    if isinstance(group_by, list) and len(group_by) == 1:
        group_by = group_by[0]
    sid0, _sub0 = _split_source(source)
    if C.src_ext(sid0) in DOC_EXTS or (C.src_ext(sid0) == ".txt" and not C.is_gtfs_name(C.src_name(sid0))):
        return _doc_fallback(source, filters)
    if measure in GEO_MEASURES and (C.src_ext(sid0) in (".geojson", ".gpkg", ".gml", ".shp", ".tif", ".tiff") or extra.get("crs")):
        out = geo_measure(source, filters=filters, measure=measure, crs=extra.get("crs"))
        out.setdefault("notes", []).append(f"geometric measure {measure!r} computed with geo_measure")
        return out
    raw_needed = measure in ("null_report",) or any(str(f.get("op", "")).lower() in ("is_blank", "not_blank", "blank", "is_empty") or
                                                    (str(f.get("op", "==")).strip() in ("==", "!=", "=") and (f.get("value") is None or str(f.get("value")).strip().lower() in _NULL_WORDS | {""}))
                                                    for f in (filters or []))
    df, desc, n0 = resolve_table(source, raw=False)
    notes += n0
    total = len(df)
    raw = None
    if raw_needed and not isinstance(df, pd.DataFrame) is False:
        try:
            raw, _, _ = resolve_table(source, raw=True)
        except Exception:
            raw = None
    base = raw if (raw is not None and len(raw) == len(df)) else df
    mask = pd.Series(True, index=base.index)
    for f in filters or []:
        mask &= _apply_filter(base, f, notes)
    link_source = extra.get("link_source")
    if link_source:
        on = extra.get("link_on") or []
        on = [on] if isinstance(on, str) else on
        ldf, ldesc, ln = resolve_table(link_source)
        notes += ln
        lmask = pd.Series(True, index=ldf.index)
        for f in extra.get("link_filters") or []:
            lmask &= _apply_filter(ldf, f, notes)
        lsel = ldf[lmask]
        a_cols = [_match_column(df, c, notes) for c in on]
        b_cols = [_match_column(ldf, c, notes) for c in on]
        keys = set(map(tuple, lsel[b_cols].astype(str).values.tolist()))
        has = df[a_cols].astype(str).apply(tuple, axis=1).isin(keys)
        mask &= has.reindex(mask.index).fillna(False) if not has.index.equals(mask.index) else has
        notes.append(f"kept rows whose {a_cols} match {len(keys)} keys of {ldesc} after link_filters")
    if not mask.any() and filters and measure not in ("count", "share", "null_report", "rows"):
        blank_f = [f for f in filters if isinstance(f, dict) and str(f.get("op", "==")).strip() in ("==", "=")
                   and (f.get("value") is None or str(f.get("value")).strip().lower() in _NULL_WORDS | {""})]
        if blank_f:
            mask = pd.Series(True, index=base.index)
            for f in filters:
                if f not in blank_f:
                    mask &= _apply_filter(base, f, [])
            notes.append(f"the blank-value filter(s) on {[f.get('column') for f in blank_f]} matched 0 rows (no blank values there); "
                         f"{measure} computed WITHOUT them over {int(mask.sum())} rows")
    sel = df.loc[mask[mask].index] if base is not df else df[mask]
    expression = extra.get("expression") or extra.get("expr") or extra.get("derive")
    if expression:
        return _query_expression(df, sel, desc, total, measure, expression, columns, limit, notes, filters, source)
    out = {"source": str(source), "table": desc, "total_rows": total, "matched_rows": int(len(sel))}
    col = _match_column(df, column, notes) if column else None
    if col is None and not group_by and measure in ("sum", "mean", "median", "min", "max", "std", "percentile", "value_counts"):
        numeric = [c for c in df.columns if str(c) != "geometry" and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        fcols = []
        for f in filters or []:
            try:
                fcols.append(_match_column(df, f.get("column"), []))
            except Exception:
                pass
        if measure == "value_counts" and fcols:
            col = fcols[0]
            notes.append(f"no column given; counted values of the filtered column {col!r}")
        elif measure != "value_counts" and [c for c in fcols if c in numeric]:
            col = [c for c in fcols if c in numeric][0]
            notes.append(f"no column given; used the filtered numeric column {col!r}")
        elif measure != "value_counts" and len(numeric) == 1:
            col = numeric[0]
            notes.append(f"no column given; used the only numeric column {col!r}")
        else:
            cols = [str(c) for c in df.columns if str(c) != "geometry"][:60]
            raise ValueError(f"measure {measure!r} needs column=<name>; columns: {cols}" + (f"; numeric: {[str(c) for c in numeric][:30]}" if numeric else ""))
    if col is None and not group_by and not columns and measure in ("count_distinct", "duplicates") and QUESTION:
        named = _question_columns(df, QUESTION, filters)
        if named:
            col = named[0]
            column = col
            notes.append(f"no column given; used the column {col!r} named in the question")
    norm_keys = bool(extra.get("normalize") or extra.get("normalise") or extra.get("case_insensitive") or extra.get("ignore_case"))

    def _nk(v):
        v = _hashable(v)
        return re.sub(r"\s+", " ", v).strip().lower() if norm_keys and isinstance(v, str) else v
    if norm_keys:
        notes.append("text keys normalised: outer spaces trimmed, inner spaces collapsed, letter case ignored")
    if group_by:
        gb = [_match_column(df, g, notes) for g in (group_by if isinstance(group_by, list) else [group_by])]
        keyed = sel.assign(**{g_: sel[g_].map(_nk) for g_ in gb})
        grp = keyed.groupby(gb, dropna=False)
        size = grp.size()
        if measure in ("count", "rows", "value_counts"):
            res = size
        elif measure == "count_distinct":
            res = grp[col].nunique()
        elif measure == "share":
            sf = extra.get("share_filters") or extra.get("numerator_filters") or []
            hit = pd.Series(True, index=keyed.index)
            for f in (_coerce_filters(sf) or []):
                hit &= _apply_filter(keyed, f, notes)
            res = (keyed.assign(_hit=hit.astype(float)).groupby(gb, dropna=False)["_hit"].mean() * 100.0)
            out["share_definition"] = "percentage of each group's rows that match share_filters"
        else:
            agg = {"avg": "mean", "average": "mean"}.get(measure, measure)
            res = keyed.assign(_v=_num(keyed[col])).groupby(gb, dropna=False)["_v"].agg(agg)
        mc = extra.get("min_count") or extra.get("min_records")
        if mc:
            keep = size[size >= float(mc)].index
            res = res[res.index.isin(keep)]
            notes.append(f"kept groups with at least {mc} rows: {len(res)} groups")
        asc = str(extra.get("order") or extra.get("sort") or "desc").lower().startswith("asc")
        res = res.sort_values(ascending=asc, kind="mergesort")
        out["groups"] = int(len(res))
        out["order"] = "ascending" if asc else "descending"
        if len(res):
            top = res.iloc[0]
            ties = [_jsonable(k) for k, v in res.items() if v == top]
            out["top_value"] = _jsonable(top)
            out["groups_at_top_value"] = ties[:10]
        out["result"] = [{"group": _jsonable(k), "value": _jsonable(v), "rows": int(size.get(k, 0))} for k, v in res.head(max(limit, 15)).items()]
    elif measure == "count":
        out["result"] = int(len(sel))
    elif measure == "share":
        base_f = extra.get("base_filters")
        if base_f:
            bmask = pd.Series(True, index=base.index)
            for f in base_f:
                bmask &= _apply_filter(base, f, notes)
            denom = int(bmask.sum())
            num_ = int((mask & bmask).sum())
        else:
            denom, num_ = total, int(len(sel))
        out["result"] = {"numerator": num_, "denominator": denom, "share_pct": (100.0 * num_ / denom) if denom else None}
    elif measure == "count_distinct":
        if col:
            target = sel[col].map(_nk)
            out["result"] = int(target.nunique(dropna=True))
            out["null_values"] = int(sel[col].isna().sum())
        else:
            plain = sel.drop(columns=[c for c in sel.columns if str(c) == "geometry"], errors="ignore")
            out["result"] = int(len(plain.apply(lambda c: c.map(_hashable)).drop_duplicates()))
            notes.append("no column given: counted distinct whole rows (give column=<name> for distinct values of one column)")
    elif measure in ("sum", "mean", "median", "min", "max", "std"):
        x = _num(sel[col])
        out["non_null_values"] = int(x.notna().sum())
        out["result"] = _jsonable(getattr(x, measure)())
        if measure in ("min", "max") and x.notna().any():
            hit = sel[x == getattr(x, measure)()]
            out["rows_at_extreme"] = _rows_preview(hit, columns, 5)
    elif measure == "percentile":
        x = _num(sel[col]).dropna()
        out["result"] = _jsonable(np.percentile(x, float(percentile or 50)))
    elif measure == "value_counts":
        vc = sel[col].map(_nk).astype(object).where(sel[col].notna(), None).value_counts(dropna=False)
        out["distinct_values"] = int(len(vc))
        labs = _labels_for(col) if len(vc) <= 400 else {}
        out["result"] = [dict({"value": _jsonable(k), "count": int(v)}, **({"label": labs[str(k).split(".0")[0] if re.fullmatch(r"-?\d+\.0", str(k)) else str(k)]}
                              if labs and (str(k).split(".0")[0] if re.fullmatch(r"-?\d+\.0", str(k)) else str(k)) in labs else {}))
                         for k, v in vc.head(max(limit, 15)).items()]
    elif measure == "rows":
        out["result"] = _rows_preview(sel, [ _match_column(df, c, notes) for c in columns ] if columns else None, limit)
    elif measure == "null_report":
        rs = (raw if raw is not None else df).loc[sel.index] if raw is not None else sel
        cols = [col] if col else list(df.columns)
        rep = {}
        for c in cols:
            if str(c) == "geometry":
                continue
            s_raw = rs[c] if c in rs.columns else sel[c]
            rep[str(c)] = {"null": int(s_raw.isna().sum()), "blank_or_spaces": int(s_raw.map(lambda v: isinstance(v, str) and v.strip() == "").sum()),
                           "zero": int((_num(sel[c]) == 0).sum()), "negative": int((_num(sel[c]) < 0).sum())}
        out["result"] = rep
    elif measure == "duplicates":
        keys = [_match_column(df, c, notes) for c in (columns or [column])] if (columns or column) else list(df.columns)
        k = sel[keys].astype(str)
        dup = k.duplicated(keep=False)
        out["result"] = {"rows": int(len(sel)), "distinct_keys": int(len(k.drop_duplicates())), "keys_occurring_more_than_once": int(k[dup].drop_duplicates().shape[0]),
                         "rows_in_duplicated_keys": int(dup.sum()), "rows_removed_by_dedup": int(len(sel) - len(k.drop_duplicates()))}
        out["example_duplicates"] = _rows_preview(sel[dup], keys, 6)
    else:
        raise ValueError(f"unknown measure {measure!r}")
    if {"row_label", "col_label", "block"} <= set(df.columns) and measure != "rows" and len(sel):
        out["matched_cells_preview"] = _rows_preview(sel, ["sheet", "cell", "heading", "block", "row_label", "col_label", "value", "text"], 10)
        out["row_labels_in_matches"] = [str(x) for x in sel["row_label"].dropna().unique()[:30]]
        out["col_labels_in_matches"] = [str(x) for x in sel["col_label"].dropna().unique()[:30]]
        out["hint"] = "These are labelled cells; filter row_label/col_label/block (or use sheet_lookup) and use measure='rows' to read values."
    elif measure != "rows" and len(sel) and len(sel) <= 3:
        out["matched_examples"] = _rows_preview(sel, None, 3)
    out["notes"] = notes
    out["evidence"] = _locator(desc, filters, f"{measure}" + (f" of {col}" if col else "") + (f" by {group_by}" if group_by else ""))
    return out


def sheet_lookup(source, row_label=None, col_label=None, block=None, sheet=None, terms=None, **_):
    """Labelled numeric cells matching every given term in any of row_label / col_label / block
    (orientation-agnostic; exact case-insensitive match preferred, 'total' also matches total-row words)."""
    sid, sub = _split_source(source)
    sheet = sheet or sub or None
    if sheet and sheet not in H.sheets(sid):
        close = difflib.get_close_matches(str(sheet), H.sheets(sid), n=1, cutoff=0.4)
        sheet = close[0] if close else None
    t = H.tidy(sid, sheet)
    notes = []
    letters = [x for x in (row_label, col_label, block) if isinstance(x, str) and re.fullmatch(r"[A-Z]{1,3}\d{0,5}", x.strip())]
    if letters:
        labels_now = {f: t[f].dropna().astype(str).str.strip() for f in ("row_label", "col_label", "block")}
        if not any((labels_now[f] == letters[0].strip()).any() for f in labels_now):
            return {"error": f"{letters[0]!r} looks like a cell or column letter, not a label. sheet_lookup needs the words shown in the sheet "
                             "(row label, column header such as a year, block heading); use read_cells(sheet=..., cells=['AA22']) to read an address.",
                    "row_labels": sorted(labels_now["row_label"].unique().tolist())[:25],
                    "col_labels": sorted(labels_now["col_label"].unique().tolist())[:30], "blocks": sorted(labels_now["block"].unique().tolist())[:20]}
    given = [x for x in (row_label, col_label, block) if x not in (None, "")] + list(terms or [])
    fields = ["row_label", "col_label", "block"]
    low = {f: t[f].fillna("").astype(str).str.strip().str.lower() for f in fields}
    sel = pd.Series(True, index=t.index)
    for term in given:
        raw_t = str(term).strip()
        if re.fullmatch(r"[A-Z]{1,3}\d{1,5}", raw_t) and (t["cell"] == raw_t).any():
            sel &= t["cell"] == raw_t
            notes.append(f"{raw_t!r} treated as a cell address")
            continue
        if re.fullmatch(r"[A-Z]{1,3}", raw_t) and not any(low[f].eq(raw_t.lower()).any() for f in fields) and (t["col"] == raw_t).any():
            sel &= t["col"] == raw_t
            notes.append(f"{raw_t!r} treated as a column letter; prefer labels such as a year or category name")
            continue
        p_ = raw_t.lower()
        p_ = re.sub(r"\.0$", "", p_)
        cand = [p_] + (TOTAL_WORDS if p_ in TOTAL_WORDS else [])
        ex = pd.Series(False, index=t.index)
        for f in fields:
            ex |= low[f].isin(cand)
        if not ex.any():
            for f in fields:
                ex |= low[f].str.contains(re.escape(p_), regex=True)
            if ex.any():
                notes.append(f"{term!r} matched by substring")
        sel &= ex
    hits = t[sel].copy()
    if row_label is not None and len(hits):
        pr = str(row_label).strip().lower()
        hits["_rank"] = (hits["row_label"].fillna("").astype(str).str.strip().str.lower() != pr).astype(int)
        hits = hits.sort_values(["_rank", "sheet", "row"])
    res = []
    for _, r in hits.head(16).iterrows():
        res.append({"sheet": r["sheet"], "sheet_title": (r["title"] or "")[:100], "heading": (r["heading"] or "")[:80], "cell": r["cell"],
                    "block": r["block"], "row_label": r["row_label"], "col_label": r["col_label"], "stored_value": _jsonable(r["value"]), "displayed": r["text"]})
    if not res:
        notes.append("no match; some row labels: " + ", ".join(map(str, t["row_label"].dropna().unique()[:25])) +
                     " | column labels: " + ", ".join(map(str, t["col_label"].dropna().unique()[:25])) +
                     " | blocks: " + ", ".join(map(str, t["block"].dropna().unique()[:15])))
    return {"source": source, "matches": int(len(hits)), "result": res, "notes": notes,
            "evidence": f"{C.src_name(sid)}, " + "; ".join(f"sheet {x['sheet']} cell {x['cell']}" for x in res[:6])}


_STOPQ = set("""a an the of and or to in on for by with from at as is are was were be been it its this that what which who how many much
do does did can could should would we i you our my me your their there here than then into about over under between per vs give tell
please use using also any all each both same just not no yes if so only one two year years ending value values figure figures number
numbers show find report total""".split()) - {"total"}


def search_cells(source, query, top=10, **_):
    """Rank labelled numeric workbook cells by how well their sheet/title/heading/block/row/column labels match the query words."""
    try:
        sid, sub = _split_source(source, {".xlsx", ".ods", ".xls"})
    except KeyError:
        wbs = [x for x in ACTIVE if C.src_ext(x) in (".xlsx", ".ods", ".xls")]
        if not wbs:
            raise
        merged = []
        for w in wbs[:4]:
            r = search_cells(w, query, top=top)
            for x in r.get("result") or []:
                merged.append(dict(x, source=w, file=C.src_name(w)))
        merged.sort(key=lambda x: -x.get("score", 0))
        return {"source": source, "query": query, "result": merged[:int(top or 10)],
                "notes": [f"{source!r} is not a Source_ID; searched every workbook of the question: {', '.join(C.src_name(w) for w in wbs[:4])}"],
                "evidence": "; ".join(f"{x['file']}, sheet {x['sheet']} cell {x['cell']}" for x in merged[:4])}
    if C.src_ext(sid) not in (".xlsx", ".ods", ".xls"):
        r = search_documents(query, sources=[sid], k=4)
        r["note"] = f"{C.src_name(sid)} is not a workbook; showing matching passages instead"
        return r
    t = H.tidy(sid, sub or None)
    if t.empty:
        return {"result": [], "notes": ["no numeric cells"]}
    q = re.sub(r"['’]s\b", "", str(query).lower())
    years = set(re.findall(r"\b(?:19|20)\d\d\b", q))
    toks = [w for w in re.findall(r"[a-zà-ÿ0-9][a-zà-ÿ0-9/'-]*", q) if w not in _STOPQ and len(w) > 1 and w not in years]
    fields = {f: t[f].fillna("").astype(str).str.lower() for f in ("block", "row_label", "col_label", "heading", "title", "sheet")}
    score = pd.Series(0.0, index=t.index)
    for w in toks:
        ws = [w] + (TOTAL_WORDS if w in TOTAL_WORDS else [])
        for f in ("block", "row_label", "col_label"):
            score += fields[f].isin(ws) * 3.0
            score += fields[f].str.contains(re.escape(w), regex=True) * 0.8
        for f in ("heading", "title", "sheet"):
            score += fields[f].str.contains(re.escape(w), regex=True) * 0.6
    # phrase bonus: a multi-word label quoted verbatim in the question outranks its single-word parts
    for f in ("block", "row_label", "col_label"):
        uniq = fields[f].unique()
        bonus = {}
        for u in uniq:
            words = u.split()
            if len(words) >= 2 and len(u) >= 6 and u in q:
                bonus[u] = 2.5 * len(words)
        if bonus:
            score += fields[f].map(bonus).fillna(0.0)
    if years:
        rl, cl = fields["row_label"], fields["col_label"]
        is_year = rl.str.fullmatch(r"(19|20)\d\d") | cl.str.fullmatch(r"(19|20)\d\d")
        hit = rl.isin(years) | cl.isin(years) | rl.str.contains("|".join(years)) | cl.str.contains("|".join(years))
        score += hit * 4.0
        score -= (is_year & ~hit) * 6.0
    best = t.assign(_score=score).sort_values(["_score", "sheet", "row"], ascending=[False, True, True])
    best = best[best["_score"] > 0].head(int(top or 10))
    res = [{"sheet": r["sheet"], "cell": r["cell"], "heading": (r["heading"] or "")[:70], "block": r["block"], "row_label": r["row_label"],
            "col_label": r["col_label"], "stored_value": _jsonable(r["value"]), "displayed": r["text"], "score": round(float(r["_score"]), 1)}
           for _, r in best.iterrows()]
    return {"source": source, "query": query, "result": res,
            "evidence": f"{C.src_name(sid)}, " + "; ".join(f"sheet {x['sheet']} cell {x['cell']}" for x in res[:4])}


def read_cells(source, sheet, cells, **_):
    sid, _sub = _split_source(source)
    cells = cells if isinstance(cells, list) else re.split(r"[,\s]+", str(cells))
    res = {c: {"stored_value": _jsonable(H.cell(sid, sheet, c)), "displayed": H.cell_text(sid, sheet, c)} for c in cells if c}
    return {"source": source, "sheet": sheet, "result": res, "evidence": f"{C.src_name(sid)}, sheet {sheet}, cells {', '.join(res)}"}


def find_text_in_sheets(source, pattern, **_):
    sid, _sub = _split_source(source)
    hits = H.find_cells(sid, pattern)
    return {"source": source, "matches": len(hits), "result": [{"sheet": a, "cell": b, "text": c[:200]} for a, b, c in hits[:25]],
            "evidence": f"{C.src_name(sid)}, " + "; ".join(f"sheet {a} cell {b}" for a, b, _ in hits[:5])}


def search_documents(query, sources=None, k=5, **_):
    import retrieval
    sids = [_split_source(s)[0] for s in (sources if isinstance(sources, list) else [sources])] if sources else ACTIVE
    hits = retrieval.search(str(query), sids, k=int(k or 5), max_chars=6000)
    return {"query": query, "result": [{"source": h["sid"], "locator": h["loc"], "text": h["text"][:1400]} for h in hits],
            "evidence": "; ".join(f"{h['sid']} {h['loc']}" for h in hits[:3])}


def read_document(source, page=None, pattern=None, **_):
    sid, _ = _split_source(source)
    if pattern:
        hits = H.grep(sid, pattern, context=1, max_hits=25)
        return {"source": source, "result": hits, "evidence": f"{C.src_name(sid)}, " + "; ".join(h.split(':')[0] for h in hits[:4])}
    if page:
        txt = H.page(sid, int(page))
        return {"source": source, "page": int(page), "result": txt[:5000], "evidence": f"{C.src_name(sid)}, physical page {page}"}
    txt = H.doc(sid)
    return {"source": source, "result": txt[:5000] + ("...[truncated; use pattern= or page=]" if len(txt) > 5000 else ""), "evidence": C.src_name(sid)}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sum": sum, "sqrt": math.sqrt, "log": math.log, "exp": math.exp,
          "pi": math.pi, "ceil": math.ceil, "floor": math.floor, "len": len}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    if isinstance(node, ast.Name) and node.id in _FUNCS:
        return _FUNCS[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(e) for e in node.elts]
    raise ValueError("only arithmetic with numbers is allowed")


def _pct_change_meaning(node):
    """For (A - B) / C [* 100] with C equal to A or B: say which way the change runs and what the base is."""
    def val(n):
        try:
            return float(_eval(n))
        except Exception:
            return None
    scale = 1.0
    core = node
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for a, b in ((node.left, node.right), (node.right, node.left)):
            if isinstance(b, ast.Constant) and b.value == 100:
                core, scale = a, 100.0
    if isinstance(core, ast.BinOp) and isinstance(core.op, ast.Div) and isinstance(core.left, ast.BinOp) and isinstance(core.left.op, ast.Mult):
        m = core.left
        for a, b in ((m.left, m.right), (m.right, m.left)):
            if isinstance(b, ast.Constant) and b.value == 100:
                core, scale = ast.BinOp(left=a, op=ast.Div(), right=core.right), 100.0
    if not (isinstance(core, ast.BinOp) and isinstance(core.op, ast.Div) and isinstance(core.left, ast.BinOp) and isinstance(core.left.op, ast.Sub)):
        return None
    a, b, c = val(core.left.left), val(core.left.right), val(core.right)
    if None in (a, b, c) or c == 0:
        return None
    close = lambda x, y: abs(x - y) <= 1e-9 * max(abs(x), abs(y), 1e-12)
    if close(c, a) and not close(a, b):
        base, other = a, b
    elif close(c, b) and not close(a, b):
        base, other = b, a
    else:
        return None
    pct = (other - base) / base * 100.0
    word = "decrease" if pct < 0 else "increase"
    return (f"percentage change FROM {base:.6g} TO {other:.6g} = {pct:+.4f}% ({"an" if word == "increase" else "a"} {word} of {abs(pct):.4f}%, relative to the starting value {base:.6g}); "
            f"use this only if {base:.6g} is the earlier/reference value")


def calculate(expression, **_):
    exprs = expression if isinstance(expression, list) else [expression]
    res = []
    for e in exprs:
        e2 = str(e).replace("×", "*").replace("−", "-").replace("÷", "/").replace("^", "**")
        e2 = re.sub(r"(?<=\d),(?=\d{3}\b)", "", e2)
        e2 = e2.replace("%", "/100")
        try:
            tree = ast.parse(e2, mode="eval")
            v = _eval(tree)
            item = {"expression": e, "value": _jsonable(v)}
            parts = {}
            for node in ast.walk(tree.body):
                if node is tree.body or not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Sub, ast.Add)):
                    continue
                seg = ast.get_source_segment(e2, node)
                try:
                    parts[seg] = _jsonable(_eval(node))
                except Exception:
                    pass
                if len(parts) >= 4:
                    break
            if parts:
                item["intermediate_values"] = parts
            meaning = _pct_change_meaning(tree.body)
            if meaning:
                item["meaning"] = meaning
            res.append(item)
        except Exception as ex:
            res.append({"expression": e, "error": str(ex)})
    return {"result": res if len(res) > 1 else res[0]}


def _to_date(x, notes):
    """Parse a date; a bare number 20000-80000 is read as a spreadsheet (Excel 1900-system) serial day number."""
    s = str(x).strip()
    if re.fullmatch(r"\d{5}(\.0+)?", s) and 20000 <= float(s) <= 80000:
        d = pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(float(s)))
        notes.append(f"{s} read as a spreadsheet serial date (days since 1899-12-30) = {d.date().isoformat()}")
        return d
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}.*", s):
        return pd.to_datetime(s.split(" ")[0], format="%d/%m/%Y")
    return pd.Timestamp(s)


def date_difference(start, end=None, **_):
    notes = []
    a = _to_date(start, notes)
    if end is None or str(end).strip() == "":
        return {"result": {"date": a.date().isoformat(), "weekday": a.day_name()}, "notes": notes}
    b = _to_date(end, notes)
    d = (b.normalize() - a.normalize()).days
    return {"result": {"start": a.date().isoformat(), "end": b.date().isoformat(), "days_excluding_start_day": int(d),
                       "days_including_both_days": int(d) + 1 if d >= 0 else int(d) - 1,
                       "start_weekday": a.day_name(), "end_weekday": b.day_name()}, "notes": notes}


CRS_NAMES = {"british national grid": "EPSG:27700", "bng": "EPSG:27700", "osgb36": "EPSG:27700", "rd new": "EPSG:28992",
             "lambert-93": "EPSG:2154", "lambert 93": "EPSG:2154", "rgf93": "EPSG:2154", "lv95": "EPSG:2056", "ch1903+": "EPSG:2056",
             "wgs84": "EPSG:4326", "wgs 84": "EPSG:4326", "etrs89 / utm 33n": "EPSG:25833", "utm 33n": "EPSG:25833",
             "gk25": "EPSG:3879", "gk25-fin": "EPSG:3879", "nad83(2011) / washington north (ftus)": "EPSG:6597"}


def _crs(crs):
    if crs is None or str(crs).strip() == "":
        return None
    c = str(crs).strip()
    if re.fullmatch(r"\d{4,5}", c):
        return f"EPSG:{c}"
    m = re.search(r"EPSG[: ]*(\d{4,5})", c, re.I)
    if m:
        return f"EPSG:{m.group(1)}"
    return CRS_NAMES.get(c.lower(), c)


def _planar_crs(crs, notes):
    c = _crs(crs)
    if c is None and DEFAULT_CRS:
        c = DEFAULT_CRS
        notes.append(f"no crs given; used {DEFAULT_CRS}, the projected CRS named in the question/context")
    if c is None:
        return None
    from pyproj import CRS as _C
    if _C.from_user_input(c).is_geographic:
        raise ValueError(f"crs {c} is geographic (degrees), so planar areas/distances would be meaningless. Use the projected CRS in metres named in the QUESTION/CONTEXT (e.g. EPSG:27700 British National Grid, EPSG:2154 Lambert-93, EPSG:2056 LV95, EPSG:25833, EPSG:3879), or omit crs to get geodesic WGS84 results.")
    return c


def _geo_sel(source, filters, notes):
    g, desc, n0 = resolve_table(source)
    notes += n0
    if "geometry" not in getattr(g, "columns", []):
        g = as_geo(g, notes)
    mask = pd.Series(True, index=g.index)
    for f in filters or []:
        mask &= _apply_filter(g, f, notes)
    return g[mask], g, desc


ATTRIBUTE_MEASURES = {"count_distinct", "value_counts", "null_report", "sum", "mean", "median", "min", "max", "std", "percentile", "share", "duplicates"}


def _np_filter(a, f):
    """Pixel-value filter for rasters: f = {'column': 'value', 'op': ..., 'value': ...}."""
    op = str(f.get("op", "==")).lower().strip()
    v = f.get("value")
    num = lambda x: float(str(x).strip())
    if op in ("==", "=", "eq", "equals"):
        return a == num(v)
    if op in ("!=", "ne", "<>"):
        return a != num(v)
    if op in (">", ">=", "<", "<="):
        return {">": a > num(v), ">=": a >= num(v), "<": a < num(v), "<=": a <= num(v)}[op]
    if op in ("in", "not_in"):
        vals = [num(x) for x in (v if isinstance(v, list) else [v])]
        m = np.isin(a, vals)
        return m if op == "in" else ~m
    if op == "between":
        lo, hi = (v if isinstance(v, list) else [v, v])[:2]
        return (a >= num(lo)) & (a <= num(hi))
    raise ValueError(f"unsupported raster filter op {op!r}")


def _raster_measure(source, filters, measure):
    """geo_measure on a raster: area / pixel count of valid pixels whose value passes the filters (whole raster)."""
    notes = []
    sid = _split_source(source, RASTER_EXTS)[0]
    r = H.raster(sid)
    a = r["array"]
    nd = r["nodata"]
    valid = np.isfinite(a) & ((a != nd) if nd is not None and not (isinstance(nd, float) and math.isnan(nd)) else True)
    sel = valid.copy()
    for f in filters or []:
        col = str(f.get("column", "")).lower()
        if col in ("value", "values", "class", "pixel", "pixel_value", "band", "band1", "band_1", "code", "landcover", "lc", "category"):
            sel &= _np_filter(a, f)
        else:
            notes.append(f"filter on {f.get('column')!r} ignored: a raster only has pixel values (filter column 'value'); nodata pixels are always excluded")
    geographic = r["crs"] is not None and r["crs"].is_geographic
    if geographic:
        areas = H.geodesic_pixel_areas(r)
        area, vtot = float(areas[sel].sum()), float(areas[valid].sum())
    else:
        pa = abs(r["transform"].a * r["transform"].e)
        area, vtot = float(sel.sum() * pa), float(valid.sum() * pa)
    out = {"source": source, "raster_crs": str(r["crs"]), "valid_pixels": int(valid.sum()), "selected_pixels": int(sel.sum()),
           "selected_area_m2": area, "selected_area_km2": area / 1e6, "share_of_valid_area_pct": (100 * area / vtot) if vtot else None,
           "pixel_areas": "geodesic per pixel (geographic CRS)" if geographic else f"{abs(r['transform'].a)} x {abs(r['transform'].e)} map units"}
    out["result"] = int(sel.sum()) if measure == "count" else area
    if measure not in ("area", "count"):
        notes.append(f"measure {measure!r} is not defined for a raster; returned the selected area")
    notes.append("whole raster; for the part inside a boundary use raster_zonal(raster=..., zone_source=<vector layer>, class_areas=true)")
    out["notes"] = notes
    out["evidence"] = _locator(f"{C.src_name(sid)} (raster, whole extent)", filters, "pixel count" if measure == "count" else "pixel area")
    return _jsonable(out)


def _add_units(out, measure, total, crs):
    """Converted units next to the metre-based result (only when the CRS unit is metres or geodesic)."""
    try:
        unit = crs.axis_info[0].unit_name if crs is not None else "metre"
    except Exception:
        unit = "metre"
    if "metre" not in str(unit):
        out["unit"] = str(unit)
        return
    if measure == "area":
        out["unit"] = "square metres"
        out["total_area_m2"] = total
        out["total_area_hectares"] = total / 1e4
        out["total_area_km2"] = total / 1e6
    else:
        out["unit"] = "metres"
        out["total_length_km"] = total / 1e3


def geo_measure(source, filters=None, measure="area", crs=None, column=None, **extra):
    notes = []
    measure = str(measure or "area").lower().strip()
    measure = {"size": "area", "surface": "area", "surface_area": "area", "extent": "bounds", "bbox": "bounds", "attributes": "rows",
               "list": "rows", "number": "count", "len": "count"}.get(measure, MEASURE_ALIASES.get(measure, measure))
    if C.src_ext(_split_source(source)[0]) in RASTER_EXTS:
        return _raster_measure(source, filters, measure)
    if measure in ATTRIBUTE_MEASURES:
        out = query_table(source, filters=filters, measure=measure, column=column, **extra)
        out.setdefault("notes", []).append("attribute statistic (computed like query_table)")
        return out
    if measure in ("area", "length", "perimeter", "bbox_area", "bounds"):
        c = _crs(crs)
        if c is not None:
            from pyproj import CRS as _C
            try:
                if _C.from_user_input(c).is_geographic:
                    notes.append(f"{c} is geographic (degrees), so it was not used for planar measures; see method/crs_used")
                    c = None
            except Exception:
                notes.append(f"crs {crs!r} not recognised; native CRS used")
                c = None
        crs = c
    else:
        crs = _crs(crs)
    sel, g, desc = _geo_sel(source, filters, notes)
    out = {"source": source, "matched_features": int(len(sel)), "total_features": int(len(g)), "native_crs": g.crs.to_string() if g.crs else None}
    if measure == "count":
        out["result"] = int(len(sel))
    elif measure in ("area", "length", "perimeter"):
        if crs:
            s2 = sel.to_crs(crs)
        elif g.crs is not None and g.crs.is_geographic:
            from pyproj import Geod
            geod = Geod(ellps="WGS84")
            vals = [abs(geod.geometry_area_perimeter(x)[0 if measure == "area" else 1]) for x in sel.geometry]
            out["method"] = "geodesic on WGS84 (no projected CRS given)"
            out["result"] = vals[0] if len(vals) == 1 else {"each": vals[:20], "sum": float(sum(vals))}
            _add_units(out, measure, float(sum(vals)), None)
            out["notes"] = notes
            out["evidence"] = _locator(desc, filters, f"{measure} (geodesic)")
            return _jsonable(out)
        else:
            s2 = sel
        vals = (s2.area if measure == "area" else s2.length).tolist()
        out["crs_used"] = s2.crs.to_string() if s2.crs else None
        out["result"] = vals[0] if len(vals) == 1 else {"each": vals[:20], "sum": float(sum(vals))}
        _add_units(out, measure, float(sum(vals)), s2.crs)
        if measure == "area":
            out["holes"] = int(sum(len(p.interiors) if p.geom_type == "Polygon" else sum(len(q.interiors) for q in getattr(p, "geoms", [])) for p in s2.geometry))
    elif measure in ("bounds", "bbox_area"):
        s2 = sel.to_crs(crs) if crs else sel
        b = s2.total_bounds
        out["result"] = {"minx": b[0], "miny": b[1], "maxx": b[2], "maxy": b[3], "bbox_area": float((b[2] - b[0]) * (b[3] - b[1]))}
    elif measure in ("centroid", "lonlat"):
        s2 = sel.to_crs(crs) if crs else sel
        pts = s2.geometry.representative_point() if measure == "centroid" and not all(s2.geom_type == "Point") else s2.geometry
        if measure == "lonlat":
            pts = sel.geometry.to_crs("EPSG:4326") if sel.crs else sel.geometry
        out["result"] = [{"x": p.x, "y": p.y} for p in pts[:10]]
    elif measure in ("rows", "attributes", "list"):
        out["result"] = _rows_preview(sel, None, 12)
    elif measure == "is_valid":
        s2 = sel.to_crs(crs) if crs else sel
        inv = s2[~s2.is_valid]
        out["result"] = {"invalid_count": int(len(inv)), "invalid_rows": _rows_preview(inv, None, 5)}
    else:
        raise ValueError(f"unknown measure {measure!r}")
    out["notes"] = notes
    out["evidence"] = _locator(desc, filters, f"{measure}" + (f" in {crs}" if crs else ""))
    return _jsonable(out)


def geo_distance(source_a, filters_a, source_b=None, filters_b=None, crs=None, method="planar", between="points", **_):
    notes = []
    if method != "geodesic":
        crs = _planar_crs(crs, notes)
    a, ga, da = _geo_sel(source_a, filters_a, notes)
    b, gb, db = _geo_sel(source_b or source_a, filters_b, notes)
    if len(a) != 1 or len(b) != 1:
        def cands(df):
            cols = [c for c in df.columns if c != "geometry"][:4]
            return _rows_preview(df, cols, 6)
        return {"error": f"need exactly one feature on each side; got {len(a)} and {len(b)}. Narrow the filters (e.g. use an id column with ==).",
                "candidates_a": cands(a) if len(a) != 1 else None, "candidates_b": cands(b) if len(b) != 1 else None, "notes": notes}
    if a.crs is None and b.crs is not None:
        a = a.set_crs(b.crs)
        notes.append(f"A has no declared CRS; assumed {b.crs.to_string()} like B")
    if b.crs is None and a.crs is not None:
        b = b.set_crs(a.crs)
        notes.append(f"B has no declared CRS; assumed {a.crs.to_string()} like A")
    if ga.crs is None and a.crs is not None:
        ga = ga.set_crs(a.crs)
    if method == "geodesic" and a.crs is not None and not a.crs.is_geographic and crs is None:
        notes.append("data are in a projected CRS; planar distance reported (geodesic needs lon/lat)")
        method = "planar"
    if method == "geodesic":
        pa = a.to_crs("EPSG:4326").geometry.iloc[0].representative_point()
        pb = b.to_crs("EPSG:4326").geometry.iloc[0].representative_point()
        d = H.geodesic_distance(pa.x, pa.y, pb.x, pb.y)
    else:
        target = crs or (a.crs.to_string() if a.crs is not None and not a.crs.is_geographic else None)
        if not target and a.crs is None and b.crs is None:
            A, B = a.geometry.iloc[0], b.geometry.iloc[0]
            notes.append("no CRS declared; distance in native coordinate units")
        elif not target:
            return {"error": "planar distance needs a projected crs, e.g. crs='EPSG:2154'", "notes": notes}
        else:
            A, B = a.to_crs(target).geometry.iloc[0], b.to_crs(target).geometry.iloc[0]
        if between == "points":
            A = A if A.geom_type == "Point" else A.centroid
            B = B if B.geom_type == "Point" else B.centroid
        d = A.distance(B)
        out_overlap = A.intersection(B).area if A.geom_type != "Point" and B.geom_type != "Point" else None
        if out_overlap is not None:
            notes.append(f"overlap area = {out_overlap}")
    return _jsonable({"result": d, "unit": "metres", "method": method, "notes": notes,
                      "evidence": _locator(da, filters_a) + " vs " + _locator(db, filters_b)})


def geo_within(center_source, center_filters, radius, target_sources=None, crs=None, target_filters=None, **_):
    notes = []
    crs = _crs(crs)
    if crs:
        from pyproj import CRS as _C
        if _C.from_user_input(crs).is_geographic:
            notes.append(f"crs {crs} is geographic; using WGS84 geodesic distances instead")
            crs = None
    c, gc, dc = _geo_sel(center_source, center_filters, notes)
    if len(c) != 1:
        return {"error": f"center filters matched {len(c)} features; need exactly one", "notes": notes}
    target = crs or (gc.crs.to_string() if gc.crs and not gc.crs.is_geographic else None)
    geodesic = target is None
    if geodesic:
        from pyproj import Geod
        geod = Geod(ellps="WGS84")
        c4 = c.to_crs("EPSG:4326").geometry.iloc[0].representative_point()
        notes.append("no projected crs: WGS84 ellipsoidal (geodesic) distances used")
    else:
        cp = c.to_crs(target).geometry.iloc[0]
    out, total = [], 0
    targets, seen_stems = [], {}
    for ts in (target_sources if isinstance(target_sources, list) else [target_sources] if target_sources else [center_source]):
        try:
            stem = Path(C.src_name(_split_source(ts)[0])).stem.lower()
        except Exception:
            stem = str(ts)
        if stem in seen_stems:
            notes.append(f"{ts} skipped: same layer '{stem}' as {seen_stems[stem]} (alternate file format of the same records; counting both would double-count)")
            continue
        seen_stems[stem] = ts
        targets.append(ts)
    for ts in targets:
        t, gt, dt = _geo_sel(ts, target_filters, notes)
        if geodesic:
            t4 = t.to_crs("EPSG:4326").geometry.representative_point()
            d = pd.Series(geod.inv(np.full(len(t4), c4.x), np.full(len(t4), c4.y), t4.x.values, t4.y.values)[2], index=t.index)
        else:
            d = t.to_crs(target).geometry.distance(cp)
        inside = t[d <= float(radius) + 1e-9]
        total += len(inside)
        nearest = d[d > 0].nsmallest(3)
        key_cols = [f.get("column") for f in (center_filters or []) if isinstance(f, dict) and f.get("column") in t.columns]
        key_cols += [c for c in t.columns if c != "geometry" and _ID_NAME.search(str(c)) and c not in key_cols]
        kc = key_cols[0] if key_cols else None
        item = {"source": ts, "count_within": int(len(inside)),
                "nearest_other": [{"_row": _jsonable(i), **({kc: _jsonable(t.at[i, kc])} if kc else {}), "distance": _jsonable(v)} for i, v in nearest.items()]}
        if kc and 0 < len(inside) <= 30:
            dd = d[inside.index].sort_values()
            item["within_radius"] = [{kc: _jsonable(t.at[i, kc]), "distance_m": round(float(v), 3)} for i, v in dd.items()]
        out.append(item)
    return _jsonable({"result": {"total_within_radius_including_center": total, "per_source": out}, "radius_m": radius, "crs": target, "notes": notes,
                      "evidence": _locator(dc, center_filters, f"radius {radius} m in {target}")})


def gtfs(action, sources=None, date=None, from_stop=None, to_stop=None, modes=None, stop_name=None, after=None, before=None,
         via_stop_name=None, min_transfer_s=0, route_short_name=None, trip_id=None, to_stop_name=None, **_):
    srcs = sources or [s for s in ACTIVE if C.src_ext(s) == ".zip" or C.is_gtfs_name(C.src_name(s))]
    g = H.GTFS(*srcs)
    d = str(date).replace("-", "") if date else None
    if action == "active_trips":
        notes = []
        svc = g.active_services(d)
        trips = g.table("trips")
        t = trips[trips["service_id"].isin(svc)]
        res = {"active_service_ids": sorted(svc)[:30], "active_trip_ids": int(t["trip_id"].nunique())}
        if _.get("ignore_exceptions") or True:
            svc2 = g.active_services_weekday_only(d) if "calendar" in g.members else set()
            res["trip_ids_if_exceptions_ignored"] = int(trips[trips["service_id"].isin(svc2)]["trip_id"].nunique())
            res["service_ids_if_exceptions_ignored"] = sorted(svc2)[:30]
        flt = _.get("trip_filters") or _.get("filters")
        if flt:
            m = pd.Series(True, index=t.index)
            for f in flt:
                m &= _apply_filter(t, f, notes)
            res["active_trips_matching_trip_filters"] = int(t[m]["trip_id"].nunique())
            res["all_trips_matching_trip_filters"] = int(trips[pd.concat([_apply_filter(trips, f, notes) for f in flt], axis=1).all(axis=1)]["trip_id"].nunique())
        res["total_trip_ids_in_file"] = int(trips["trip_id"].nunique())
        return {"result": res, "notes": notes, "evidence": f"calendar.txt + calendar_dates.txt for {d}; trips.txt"}
    if action == "pathway_matrix":
        st = g.table("stops")
        if from_stop:
            starts = from_stop if isinstance(from_stop, list) else [from_stop]
        else:
            parent = st.loc[st["stop_id"] == str(to_stop), "parent_station"]
            par = parent.iloc[0] if len(parent) else None
            starts = st[(st["parent_station"] == par) & (st["location_type"].str.strip() == "2")]["stop_id"].tolist() if par else []
        rows = []
        for fs in starts:
            tt, path = g.pathway_time(fs, str(to_stop), modes=modes, return_path=True)
            nm = st.loc[st["stop_id"] == fs, "stop_name"]
            rows.append({"from_stop": fs, "from_name": nm.iloc[0] if len(nm) else None, "seconds": tt, "n_pathways": len(path)})
        rows.sort(key=lambda r: (r["seconds"] is None, r["seconds"] or 0))
        return {"result": rows, "evidence": f"pathways.txt to {to_stop}, modes {modes or 'all'}"}
    if action == "pathway_time":
        tt, path = g.pathway_time(from_stop, to_stop, modes=modes, return_path=True)
        return {"result": {"seconds": tt, "pathways": path}, "evidence": f"pathways.txt from {from_stop} to {to_stop}, modes {modes or 'all'}"}
    if action == "find_stops":
        st = _stops(stop_name, from_stop)
        return {"result": _rows_preview(st, None, 25), "count": int(len(st)), "evidence": f"stops.txt stop_name ~ {stop_name!r}"}
    if action == "departures":
        st = _stops(stop_name, from_stop)
        dep = g.departures(st["stop_id"], d, after=after or "00:00:00", before=before or "48:00:00", route_short_name=route_short_name)
        return {"result": _rows_preview(dep, None, 30), "count": int(len(dep)), "evidence": f"stop_times.txt departures at {stop_name!r} on {d}"}
    def _stops(name, sid_):
        st_all = g.table("stops")
        if name:
            r_ = g.stops_named(re.escape(str(name)) if not any(ch in str(name) for ch in "|()[]^$") else str(name))
            if len(r_):
                return r_
        if sid_:
            return st_all[(st_all["stop_id"] == str(sid_)) | st_all["stop_name"].str.contains(re.escape(str(sid_)), case=False, na=False)]
        return st_all.iloc[0:0]
    if action == "itinerary":
        fa, tb = _stops(stop_name, from_stop), _stops(to_stop_name, to_stop)
        if not len(fa) or not len(tb):
            return {"error": f"origin stops found: {len(fa)}, destination stops found: {len(tb)}; give stop_name / to_stop_name (regex on stop_name) or stop ids"}
        via = _stops(via_stop_name, None)["stop_id"] if via_stop_name else None
        it = g.itineraries(fa["stop_id"], tb["stop_id"], d, after or "00:00:00", via_ids=via, min_transfer_s=int(min_transfer_s or 0))
        return {"result": _rows_preview(it, None, 5), "evidence": f"stop_times.txt/trips.txt itineraries {stop_name} -> {to_stop_name} on {d}"}
    if action == "trip_schedule":
        st = g.table("stop_times")
        x = st[st["trip_id"] == trip_id]
        return {"result": _rows_preview(x, None, 60), "count": int(len(x)), "evidence": f"stop_times.txt trip_id {trip_id}"}
    raise ValueError("action must be one of active_trips, pathway_time, pathway_matrix, find_stops, departures, itinerary, trip_schedule")


# ------------------------------------------------------------------ rasters
def _zone_geoms(zone_source, zone_filters, target_crs, notes):
    if not zone_source:
        return None, []
    z, gz, dz = _geo_sel(zone_source, zone_filters, notes)
    if len(z) == 0:
        raise ValueError(f"zone filters matched no feature in {zone_source}")
    if target_crs is not None and z.crs is not None and str(z.crs) != str(target_crs):
        z = z.to_crs(target_crs)
    names = []
    for i, r in z.iterrows():
        label = next((str(r[c]) for c in z.columns if c != "geometry" and isinstance(r[c], str) and "name" in str(c).lower()), str(i))
        names.append((label, r.geometry))
    return z, names


def _select_mask(r, geom, mode):
    if mode == "gdal":
        from rasterio.features import geometry_mask
        return ~geometry_mask([geom.__geo_interface__], out_shape=r["shape"], transform=r["transform"], all_touched=False)
    return H.mask_centres_in(r, geom)


def raster_zonal(raster, minus_raster=None, zone_source=None, zone_filters=None, threshold_min=None, threshold_max=None,
                 valid_min=None, valid_max=None, percentiles=None, class_areas=False, compare_raster=None,
                 selection="auto", per_zone=True, **_):
    """Zonal raster statistics. value = raster (or raster - minus_raster on jointly valid pixels)."""
    notes = []
    raster = _split_source(raster, RASTER_EXTS)[0]
    if minus_raster:
        minus_raster = _split_source(minus_raster, RASTER_EXTS)[0]
        if minus_raster == raster:
            others = [x for x in ACTIVE if C.src_ext(x) in RASTER_EXTS and x != raster]
            if len(others) == 1:
                minus_raster = others[0]
                notes.append(f"minus_raster was the same file; used the other raster {C.src_name(minus_raster)}")
    if compare_raster:
        compare_raster = _split_source(compare_raster, RASTER_EXTS)[0]
    if zone_source:
        try:
            zsid = _split_source(zone_source, {".geojson", ".gpkg", ".gml", ".shp", ".json", ".csv", ".zip"})[0]
            zext = C.src_ext(zsid)
        except KeyError:
            zsid, zext = None, None
        vectors = [f"{x} = {C.src_name(x)}" for x in ACTIVE if C.src_ext(x) in (".geojson", ".gpkg", ".gml", ".shp")]
        if zsid is None or zext in RASTER_EXTS or zext in DOC_EXTS or zext in (".txt", ".jpg", ".jpeg", ".png"):
            notes.append(f"zone_source {zone_source!r} is not a vector layer, so no zone was applied (whole raster)."
                         + (f" Vector layers for zones: {'; '.join(vectors)}" if vectors else ""))
            zone_source, zone_filters = None, None
            class_areas = True
    r = H.raster(raster)
    a = r["array"].copy()
    nd = r["nodata"]
    valid = np.isfinite(a) & ((a != nd) if nd is not None and not (isinstance(nd, float) and math.isnan(nd)) else True)
    if minus_raster:
        r2 = H.raster(minus_raster)
        b = r2["array"]
        nd2 = r2["nodata"]
        v2 = np.isfinite(b) & ((b != nd2) if nd2 is not None and not (isinstance(nd2, float) and math.isnan(nd2)) else True)
        if b.shape != a.shape:
            raise ValueError("rasters have different shapes; cannot subtract without resampling")
        valid &= v2
        a = a - b
        notes.append("value = raster - minus_raster on jointly valid pixels (float64)")
    geographic = r["crs"] is not None and r["crs"].is_geographic
    mode = selection if selection != "auto" else ("gdal" if geographic else "centre")
    pix_area = None if geographic else abs(r["transform"].a * r["transform"].e)
    areas = H.geodesic_pixel_areas(r) if geographic else None
    try:
        z, zones = _zone_geoms(zone_source, zone_filters, r["crs"], notes)
    except (TypeError, KeyError) as e:
        notes.append(f"zone_source could not be used as polygons ({type(e).__name__}: {str(e)[:160]}); whole raster used")
        z, zones = None, []
        class_areas = True
    except ValueError as e:
        if "no geometry" not in str(e):
            raise
        notes.append(f"zone_source has no geometry ({str(e)[:120]}); whole raster used")
        z, zones = None, []
        class_areas = True
    if not zones:
        zones = [("whole raster", None)]
    def summarize(sel_mask, label):
        m = sel_mask & valid
        vals = a[m]
        out = {"zone": label, "selected_valid_pixels": int(m.sum()), "selected_pixels_incl_invalid": int(sel_mask.sum())}
        out["selected_area_m2"] = float(m.sum() * pix_area) if pix_area else float(areas[m].sum())
        if len(vals):
            out.update(min=float(vals.min()), max=float(vals.max()), mean=float(vals.mean()), negative_pixels=int((vals < 0).sum()))
            for p in (percentiles or []):
                out[f"p{p:g}"] = float(np.percentile(vals, float(p), method="linear"))
        if threshold_min is not None or threshold_max is not None:
            q = np.ones_like(vals, dtype=bool)
            if threshold_min is not None:
                q &= vals >= float(threshold_min)
            if threshold_max is not None:
                q &= vals <= float(threshold_max)
            qa = float(q.sum() * pix_area) if pix_area else float(areas[m][q].sum())
            out.update(qualifying_pixels=int(q.sum()), qualifying_area_m2=qa,
                       qualifying_share_pct=float(100 * q.sum() / len(vals)) if len(vals) else None)
        if valid_min is not None or valid_max is not None:
            ok = np.ones_like(vals, dtype=bool)
            if valid_min is not None:
                ok &= vals >= float(valid_min)
            if valid_max is not None:
                ok &= vals <= float(valid_max)
            av = vals[ok]
            out["admissible_pixels"] = int(ok.sum())
            out["failing_admissibility"] = int((~ok).sum())
            if len(av):
                out["admissible_mean"] = float(av.mean())
                for p in (percentiles or []):
                    out[f"admissible_p{p:g}"] = float(np.percentile(av, float(p), method="linear"))
        if class_areas:
            cls = {}
            tot_area = out["selected_area_m2"]
            for c in np.unique(vals):
                cm = vals == c
                ca = float(cm.sum() * pix_area) if pix_area else float(areas[m][cm].sum())
                cls[str(int(c)) if float(c).is_integer() else str(c)] = {"pixels": int(cm.sum()), "area_km2": ca / 1e6,
                                                                       "share_pct": 100 * ca / tot_area if tot_area else None}
            out["classes"] = cls
        if compare_raster:
            rb = H.raster(compare_raster)
            bb = rb["array"]
            ndb = rb["nodata"]
            vb = np.isfinite(bb) & ((bb != ndb) if ndb is not None else True)
            jm = m & vb
            av, bv = a[jm], bb[jm]
            changed = av != bv
            ar = areas[jm] if areas is not None else np.full(av.shape, pix_area)
            out["joint_valid_pixels"] = int(jm.sum())
            out["changed_pixels"] = int(changed.sum())
            out["changed_share_pct"] = float(100 * changed.sum() / jm.sum()) if jm.sum() else None
            pairs = pd.DataFrame({"from": av, "to": bv, "area": ar})
            tab = pairs[pairs["from"] != pairs["to"]].groupby(["from", "to"]).agg(pixels=("area", "size"), area_m2=("area", "sum")).reset_index()
            out["top_transitions"] = [{"from": int(x["from"]), "to": int(x["to"]), "pixels": int(x["pixels"]), "area_km2": float(x["area_m2"]) / 1e6}
                                      for _, x in tab.sort_values("pixels", ascending=False).head(12).iterrows()]
        return out
    results = []
    union_mask = np.zeros(r["shape"], dtype=bool)
    for label, geom in zones:
        sm = np.ones(r["shape"], dtype=bool) if geom is None else _select_mask(r, geom, mode)
        union_mask |= sm
        if per_zone or len(zones) == 1:
            results.append(summarize(sm, label))
    if len(zones) > 1:
        results.append(summarize(union_mask, "UNION of selected zones (pixels counted once)"))
    info = {"crs": str(r["crs"]), "pixel_size": [r["transform"].a, r["transform"].e], "nodata": nd, "selection": mode,
            "pixel_area_m2": pix_area if pix_area else "geodesic per pixel"}
    if z is not None:
        info["zone_geometry_area_m2"] = {lab: float(g.area) for lab, g in zones} if not geographic else "n/a (geographic)"
        info["zone_holes"] = {lab: (len(g.interiors) if g.geom_type == "Polygon" else None) for lab, g in zones}
    return _jsonable({"raster": raster, "info": info, "result": results, "notes": notes,
                      "evidence": f"{C.src_name(_split_source(raster)[0])}" + (f" minus {C.src_name(_split_source(minus_raster)[0])}" if minus_raster else "") +
                                  (f", zones from {C.src_name(_split_source(zone_source)[0])} " + _locator('', zone_filters) if zone_source else "")})


# ------------------------------------------------------------------ point clouds
def pointcloud_query(source, zone_source=None, zone_filters=None, filters=None, measure="count", column=None, percentile=None, **_):
    notes = []
    measure = MEASURE_ALIASES.get(str(measure or "count").lower().strip(), str(measure or "count").lower().strip())
    if measure == "count_distinct":
        measure = "value_counts"
        notes.append("count_distinct read as value_counts (the number of keys is the distinct count)")
    sid, _ = _split_source(source, {".laz", ".las"})
    if C.src_ext(sid) not in (".laz", ".las"):
        laz = [s for s in ACTIVE if C.src_ext(s) in (".laz", ".las")]
        if len(laz) == 1:
            if zone_source is None and C.src_ext(sid) in (".geojson", ".gpkg", ".gml", ".json"):
                zone_source, zone_filters = sid, (zone_filters or filters)
                filters = None
                notes.append(f"{C.src_name(sid)} is not a point cloud: used it as the zone for {C.src_name(laz[0])}")
            else:
                notes.append(f"{C.src_name(sid)} is not a point cloud: used {C.src_name(laz[0])}")
            sid = laz[0]
    if measure == "header":
        return _jsonable({"result": H.laz_header(sid), "evidence": f"{C.src_name(sid)} LAS header"})
    df = H.laz(sid)
    total = len(df)
    sel = df
    zone_label = None
    if zone_source:
        z, zones = _zone_geoms(zone_source, zone_filters, None, notes)
        import shapely
        geom = shapely.union_all([g for _, g in zones])
        sel = H.points_in(df, geom)
        zone_label = ", ".join(l for l, _ in zones)
    base_n = len(sel)
    for f in filters or []:
        sel = sel[_apply_filter(sel, f, notes)]
    out = {"total_records_in_file": total, "records_in_zone": base_n if zone_source else None, "matched_records": int(len(sel))}
    if measure in ("count", "share"):
        out["result"] = int(len(sel))
        out["share_pct_of_zone_or_file"] = 100 * len(sel) / (base_n if zone_source else total) if (base_n if zone_source else total) else None
    elif measure == "value_counts":
        out["result"] = {str(k): int(v) for k, v in sel[column or "classification"].value_counts().sort_index().items()}
    elif measure in ("min", "max", "mean", "median", "sum"):
        out["result"] = float(getattr(sel[column or "z"], measure)())
        if measure in ("min", "max"):
            ext = sel[sel[column or "z"] == out["result"]]
            out["rows_at_extreme"] = _rows_preview(ext, None, 3)
    elif measure == "percentile":
        out["result"] = float(np.percentile(sel[column or "z"], float(percentile or 50), method="linear"))
    elif measure == "extent":
        out["result"] = {"xmin": float(sel.x.min()), "xmax": float(sel.x.max()), "ymin": float(sel.y.min()), "ymax": float(sel.y.max()),
                         "zmin": float(sel.z.min()), "zmax": float(sel.z.max())}
    else:
        raise ValueError("measure must be count, share, value_counts, min, max, mean, median, sum, percentile, extent or header")
    out["notes"] = notes
    out["evidence"] = f"{C.src_name(sid)} point records" + (f" within {zone_label}" if zone_label else "") + _locator("", filters)
    return _jsonable(out)


# ------------------------------------------------------------------ IFC geometry
def ifc_space_geometry(source, name, other_name=None, **_):
    sid, _ = _split_source(source)
    a = H.ifc_space_shape(sid, str(name))
    out = {"space": name, "footprint_area_m2": a["footprint_area"], "bbox_area_m2": a["bbox_area"], "bbox": a["bbox"],
           "zmin_m": a["zmin"], "zmax_m": a["zmax"], "vertical_span_m": a["zmax"] - a["zmin"]}
    if other_name:
        b = H.ifc_space_shape(sid, str(other_name))
        out["other"] = {"space": other_name, "footprint_area_m2": b["footprint_area"], "zmin_m": b["zmin"], "zmax_m": b["zmax"]}
        out["footprint_gap_m"] = float(a["footprint"].distance(b["footprint"]))
        out["footprints_touch_or_overlap"] = bool(a["footprint"].intersects(b["footprint"]))
    return _jsonable({"result": out, "evidence": f"{C.src_name(sid)}, IfcSpace Name={name} Body geometry" + (f" and {other_name}" if other_name else "")})


# ------------------------------------------------------------------ CityJSON / 3DBAG
def cityjson_query(sources=None, object_id=None, lod=None, measure="summary", semantic="RoofSurface", **_):
    srcs = [(_split_source(s)[0]) for s in (sources if isinstance(sources, list) else [sources])] if sources else [s for s in ACTIVE if H.is_cityjson(s)]
    objs = H.cityjson_objects(*srcs)
    if measure == "summary":
        types = {}
        for k, v in objs.items():
            types.setdefault(v["type"], []).append(k)
        return _jsonable({"result": {"distinct_objects": len(objs), "by_type": {t: {"count": len(ids), "ids": ids[:20]} for t, ids in types.items()}},
                          "evidence": ", ".join(C.src_name(s) for s in srcs)})
    ids = [k for k in objs if object_id and str(object_id) in k] if object_id else list(objs)
    if not ids:
        return {"error": f"no CityObject id contains {object_id!r}"}
    res = []
    for oid in ids[:10]:
        o = objs[oid]
        rec = {"id": oid, "type": o["type"]}
        if measure == "attributes":
            rec["attributes"] = o["attributes"]
        else:
            for g in o["geometry"]:
                if lod and str(g["lod"]) != str(lod):
                    continue
                if measure in ("surface_area", "roof"):
                    polys = H.cityjson_surfaces(g, semantic)
                    if polys:
                        rec.setdefault("lods", {})[g["lod"]] = {"n_surfaces": len(polys), "area_3d_m2": float(sum(H.surface_area(p) for p in polys)),
                                                               "plan_area_m2": float(sum(H.plan_area(p) for p in polys)),
                                                               "tilts_deg": [round(H.tilt_degrees(p), 3) for p in polys][:20]}
                elif measure == "volume":
                    if g["type"] in ("Solid", "MultiSolid", "CompositeSolid"):
                        polys = H.cityjson_surfaces(g)
                        rec.setdefault("lods", {})[g["lod"]] = {"volume_m3": float(H.solid_volume(polys)), "n_faces": len(polys)}
        res.append(rec)
    return _jsonable({"result": res, "evidence": ", ".join(C.src_name(s) for s in srcs) + f", CityObjects {', '.join(ids[:3])}"})


# ------------------------------------------------------------------ property graph links
def graph_links(source, rel, start_label=None, end_label=None, **_):
    sid, _ = _split_source(source)
    e = H.graph_edges(sid, rel)
    nodes = H.sql(sid, "select node_id, labels_json from nodes")
    lab = dict(zip(nodes.node_id, nodes.labels_json))
    if start_label:
        e = e[e.start_node_id.map(lambda n: start_label in json.loads(lab.get(n, "[]")))]
    if end_label:
        e = e[e.end_node_id.map(lambda n: end_label in json.loads(lab.get(n, "[]")))]
    per_end = e.groupby("end_node_id").size()
    out = {"links": int(len(e)), "distinct_start_nodes": int(e.start_node_id.nunique()), "distinct_end_nodes": int(e.end_node_id.nunique()),
           "end_nodes_linked_by_more_than_one_start": int((per_end > 1).sum())}
    if start_label:
        total_start = int(sum(1 for v in lab.values() if start_label in json.loads(v)))
        out[f"total_{start_label}_nodes"] = total_start
        out[f"share_of_{start_label}_with_link_pct"] = 100 * out["distinct_start_nodes"] / total_start if total_start else None
    return _jsonable({"result": out, "evidence": f"{C.src_name(sid)}, edges table relationship_type={rel}"})


def _is_graph_db(sid) -> bool:
    try:
        t = set(H.sql(sid, "select name from sqlite_master where type='table'")["name"])
        return {"nodes", "edges"} <= t
    except Exception:
        return False


def graph_report(sids, question: str, max_chars: int = 2200) -> str:
    """Deterministic summary of property-graph SQLite sources: nodes per label; for the relationship types the question
    names (else the largest), links, start/end labels, distinct start/end nodes, share of start-label nodes linked;
    nodes whose original_id is written in the question."""
    out = []
    q = question or ""
    ql = q.lower()
    for sid in sids:
        if C.src_ext(sid) not in (".sqlite", ".db", ".sqlite3", ".gpkg") or not _is_graph_db(sid):
            continue
        nodes = H.sql(sid, "select node_id, original_id, labels_json from nodes")
        labs = nodes.labels_json.map(lambda v: json.loads(v) if v else [])
        lab_of = dict(zip(nodes.node_id, labs))
        lc = {}
        for ls in labs:
            for l in ls:
                lc[l] = lc.get(l, 0) + 1
        out.append(f"{sid} {C.src_name(sid)}: {len(nodes)} nodes; nodes per label: " +
                   "; ".join(f"{k}={v}" for k, v in sorted(lc.items(), key=lambda x: -x[1])[:14]))
        rels = H.sql(sid, "select relationship_type, count(*) n from edges group by 1 order by n desc")
        words = set(re.findall(r"[a-z]{4,}", ql))
        def named(rel):
            r = rel.lower()
            if r in ql or r.replace("_", " ") in ql:
                return True
            return any(w[:6] in r.replace("_", "") for w in words if len(w) >= 6 and w not in ("building", "records", "record"))
        pick = [r for r in rels.relationship_type if named(r)] or list(rels.relationship_type[:3])
        for rel in pick[:3]:
            e = H.sql(sid, "select start_node_id, end_node_id from edges where relationship_type = '" + rel.replace("'", "''") + "'")
            sl = e.start_node_id.map(lambda n: ",".join(x for x in lab_of.get(n, []) if x != "Entity") or "?").value_counts()
            el = e.end_node_id.map(lambda n: ",".join(x for x in lab_of.get(n, []) if x != "Entity") or "?").value_counts()
            per_end = e.groupby("end_node_id").size()
            per_start = e.groupby("start_node_id").size()
            line = (f"relationship {rel}: {len(e)} links; start node labels " + "; ".join(f"{k}={v}" for k, v in sl.head(3).items()) +
                    "; end node labels " + "; ".join(f"{k}={v}" for k, v in el.head(3).items()) +
                    f"; distinct start nodes={e.start_node_id.nunique()}; distinct end nodes={e.end_node_id.nunique()}; "
                    f"start nodes with more than one link={int((per_start > 1).sum())}; end nodes linked from more than one start={int((per_end > 1).sum())}")
            if len(sl):
                main = sl.index[0].split(",")[-1]
                tot = lc.get(main, 0)
                if tot:
                    n_link = int(e.start_node_id[e.start_node_id.map(lambda n: main in lab_of.get(n, []))].nunique())
                    line += f"; {main} nodes with at least one {rel} link = {n_link} of {tot} ({100.0 * n_link / tot:.4g}%)"
            out.append(line)
        toks = set(re.findall(r"(?<![\w.])(\d{3,}|[A-Za-z]+[_:-]?\d[\w:-]*)(?![\w.])", q))
        if toks:
            oid = nodes.original_id.astype(str)
            for t in list(toks)[:6]:
                m = (oid == t) | oid.str.endswith("/" + t) | oid.str.endswith(":" + t) | oid.str.endswith("_" + t)
                for nid in nodes.node_id[m].head(3):
                    pr = H.sql(sid, "select original_id, labels_json, properties_json from nodes where node_id = '" + str(nid).replace("'", "''") + "'")
                    if len(pr):
                        props = json.loads(pr.properties_json.iloc[0] or "{}")
                        kv = "; ".join(f"{k}={str(v)[:50]}" for k, v in list(props.items())[:16])
                        deg = H.sql(sid, "select relationship_type, count(*) n from edges where start_node_id = '" + str(nid).replace("'", "''") +
                                    "' or end_node_id = '" + str(nid).replace("'", "''") + "' group by 1")
                        out.append(f"node original_id={pr.original_id.iloc[0]} labels={json.loads(pr.labels_json.iloc[0])}: {kv}" +
                                   (" | links: " + "; ".join(f"{a}={b}" for a, b in zip(deg.relationship_type, deg.n)) if len(deg) else ""))
    return "\n".join(out)[:max_chars] if out else ""


def circle_overlap(source_a, filters_a, source_b=None, filters_b=None, diameter_column=None, diameter_a=None, diameter_b=None, crs=None, **_):
    """Treat two point features as circles (diameter from a column or given values) in a projected CRS."""
    notes = []
    crs = _planar_crs(crs, notes)
    a, ga, da = _geo_sel(source_a, filters_a, notes)
    b, gb, db = _geo_sel(source_b or source_a, filters_b, notes)
    if len(a) != 1 or len(b) != 1:
        return {"error": f"need exactly one feature on each side; got {len(a)} and {len(b)}", "notes": notes}
    target = crs or (ga.crs.to_string() if ga.crs and not ga.crs.is_geographic else None)
    if not target:
        return {"error": "give a projected crs", "notes": notes}
    pa, pb = a.to_crs(target).geometry.iloc[0], b.to_crs(target).geometry.iloc[0]
    def diam(df, given):
        if given is not None:
            return float(given)
        col = _match_column(df, diameter_column, notes)
        return float(_num(df[col]).iloc[0])
    da_, db_ = diam(a, diameter_a), diam(b, diameter_b)
    ca, cb = pa.buffer(da_ / 2, quad_segs=256), pb.buffer(db_ / 2, quad_segs=256)
    d = pa.distance(pb)
    ra, rb = da_ / 2, db_ / 2
    # exact lens area for two circles
    if d >= ra + rb:
        inter = 0.0
    elif d <= abs(ra - rb):
        inter = math.pi * min(ra, rb) ** 2
    else:
        inter = (ra ** 2 * math.acos((d ** 2 + ra ** 2 - rb ** 2) / (2 * d * ra)) + rb ** 2 * math.acos((d ** 2 + rb ** 2 - ra ** 2) / (2 * d * rb))
                 - 0.5 * math.sqrt((-d + ra + rb) * (d + ra - rb) * (d - ra + rb) * (d + ra + rb)))
    area_a, area_b = math.pi * ra ** 2, math.pi * rb ** 2
    return _jsonable({"result": {"diameter_a_m": da_, "diameter_b_m": db_, "centre_distance_m": d, "circle_area_a_m2": area_a, "circle_area_b_m2": area_b,
                                 "overlap": d < ra + rb, "intersection_area_m2": inter, "union_area_m2": area_a + area_b - inter,
                                 "gap_between_edges_m": max(0.0, d - ra - rb)}, "crs": target, "notes": notes,
                      "evidence": _locator(da, filters_a) + " and " + _locator(db, filters_b) + f", circles in {target}"})


def geo_overlap(source_a, filters_a=None, source_b=None, filters_b=None, raster_bounds=None, crs=None, **_):
    """Intersection of the selected A geometry (union) with B geometry (union) or a raster's bounding box."""
    if not source_b and not raster_bounds:
        return {"error": "geo_overlap needs source_b (a second layer, optionally with filters_b) or raster_bounds (a raster Source_ID). "
                         "For the area or size of one feature use geo_measure; for distances use geo_distance."}
    notes = []
    crs = _planar_crs(crs, notes)
    import shapely
    from shapely.geometry import box as _box
    a, ga, da = _geo_sel(source_a, filters_a, notes)
    A = shapely.union_all(list(a.geometry))
    a_crs = a.crs
    if raster_bounds:
        r = H.raster(raster_bounds)
        B = _box(*r["bounds"])
        b_crs = r["crs"]
        db = f"bounding box of {C.src_name(_split_source(raster_bounds)[0])}"
    else:
        b, gb, db = _geo_sel(source_b, filters_b, notes)
        B = shapely.union_all(list(b.geometry))
        b_crs = b.crs
    import geopandas as gpd
    GA = gpd.GeoSeries([A], crs=a_crs)
    GB = gpd.GeoSeries([B], crs=b_crs).to_crs(a_crs)
    I = GA.intersection(GB)
    if crs:
        GA, GB, I = GA.to_crs(crs), GB.to_crs(crs), I.to_crs(crs)
        area = lambda g: float(g.area.iloc[0])
    elif a_crs is not None and a_crs.is_geographic:
        area = lambda g: H.geodesic_area(g.iloc[0])
        notes.append("geodesic WGS84 areas")
    else:
        area = lambda g: float(g.area.iloc[0])
    aa, ab, ai = area(GA), area(GB), area(I)
    return _jsonable({"result": {"area_a_m2": aa, "area_b_m2": ab, "intersection_area_m2": ai, "share_of_a_pct": 100 * ai / aa if aa else None,
                                 "share_of_b_pct": 100 * ai / ab if ab else None, "a_outside_b_m2": aa - ai,
                                 "gap_between_m": float(GA.distance(GB).iloc[0]) if ai == 0 and crs else None}, "notes": notes,
                      "evidence": _locator(da, filters_a) + " vs " + db})


def z_range(source, filters=None, **_):
    """min/max Z over all coordinates of the selected 3D features and their span."""
    notes = []
    sel, g, desc = _geo_sel(source, filters, notes)
    import shapely
    zs = []
    for geom in sel.geometry:
        c = shapely.get_coordinates(geom, include_z=True)
        zs.extend(c[:, 2].tolist())
    zs = [z for z in zs if z == z]
    if not zs:
        return {"error": "no Z coordinates", "notes": notes}
    return _jsonable({"result": {"features": int(len(sel)), "zmin": min(zs), "zmax": max(zs), "span": max(zs) - min(zs)}, "notes": notes,
                      "evidence": _locator(desc, filters, "geometry Z coordinates")})


def compare_keys(source_a, column_a, source_b, column_b=None, filters_a=None, filters_b=None, strip_prefix_a=None, strip_prefix_b=None,
                 case_insensitive=False, **_):
    """Compare key values between two tables: distinct keys on each side, shared, only-A, only-B, duplicates."""
    notes = []
    a, da, na = resolve_table(source_a, raw=True)
    b, db, nb = resolve_table(source_b, raw=True)
    notes += na + nb
    for f in filters_a or []:
        a = a[_apply_filter(a, f, notes)]
    for f in filters_b or []:
        b = b[_apply_filter(b, f, notes)]
    ca = _match_column(a, column_a, notes)
    cb = _match_column(b, column_b or column_a, notes)
    def norm(series, prefix):
        x = series.dropna().astype(str)
        if prefix:
            x = x[x.str.startswith(prefix)].str[len(prefix):]
        return x.str.lower() if case_insensitive else x
    ka, kb = norm(a[ca], strip_prefix_a), norm(b[cb], strip_prefix_b)
    sa, sb = set(ka), set(kb)
    out = {"rows_a": int(len(a)), "rows_b": int(len(b)), "keys_used_a": int(len(ka)), "keys_used_b": int(len(kb)),
           "distinct_a": len(sa), "distinct_b": len(sb), "in_both": len(sa & sb), "only_in_a": len(sa - sb), "only_in_b": len(sb - sa),
           "duplicate_keys_a": int(ka.duplicated().sum()), "duplicate_keys_b": int(kb.duplicated().sum()),
           "examples_only_in_a": sorted(sa - sb)[:5], "examples_only_in_b": sorted(sb - sa)[:5]}
    return _jsonable({"result": out, "notes": notes, "evidence": f"{da} column {ca} vs {db} column {cb}"})


def column_profiles(sids, question, max_chars=3500, **_):
    """Profiles of table columns whose names are mentioned in the question (deterministic pre-fetch)."""
    ql = question.lower()
    qn = " " + re.sub(r"[-_/]+", " ", ql) + " "
    qtok = set(re.findall(r"[a-z0-9_äöüéèàç-]+", ql))
    out, used = [], 0
    for sid in sids:
        ext = C.src_ext(sid)
        if ext not in (".csv", ".json", ".geojson", ".gpkg", ".gml") and not (ext == ".txt" and C.is_gtfs_name(C.src_name(sid))):
            continue
        if C.src_path(sid).stat().st_size > 70_000_000:
            continue
        try:
            df, desc, _n = resolve_table(sid)
            raw, _, _ = resolve_table(sid, raw=True) if ext in (".csv", ".txt", ".json") else (df, None, None)
        except Exception:
            continue
        for c in df.columns:
            cn = str(c)
            if cn == "geometry" or len(cn) < 2:
                continue
            cl = cn.lower()
            cnorm = re.sub(r"[-_/]+", " ", cl).strip()
            hit = (len(cl) >= 3 and re.search(r"(?<![a-z0-9_])" + re.escape(cl) + r"(?![a-z0-9_])", ql)) or (cl in qtok and len(cl) >= 2 and cl not in ("id", "x", "y", "name", "type", "date", "year")) \
                or (len(cnorm) >= 6 and " " in cnorm and f" {cnorm} " in qn)
            if not hit:
                continue
            ser = df[cn]
            rs = raw[cn] if raw is not None and cn in raw.columns else ser
            prof = {"null": int(rs.isna().sum()), "blank_or_spaces": int(rs.map(lambda v: isinstance(v, str) and v.strip() == "").sum()),
                    "distinct_non_null": int(ser.nunique(dropna=True)), "rows": int(len(ser))}
            if pd.api.types.is_numeric_dtype(ser):
                x = ser.dropna()
                if len(x):
                    prof.update(min=_jsonable(x.min()), max=_jsonable(x.max()), mean=_jsonable(x.mean()), zero=int((x == 0).sum()), negative=int((x < 0).sum()))
                vc = ser.value_counts(dropna=True)
                if len(vc) <= 15:
                    prof["value_counts"] = {str(k): int(v) for k, v in vc.items()}
            else:
                vc = ser.astype(object).where(ser.notna(), None).dropna().astype(str).value_counts()
                prof["top_values"] = {k[:60]: int(v) for k, v in vc.head(12).items()}
            line = f"{sid} {C.src_name(sid)} column {cn!r}: " + json.dumps(prof, ensure_ascii=False)
            if used + len(line) > max_chars:
                return "\n".join(out)
            out.append(line)
            used += len(line)
    return "\n".join(out)


ACTIVE: list = []
QUESTION = ""  # current question text (set per question by the agent; used only to pick a column the question names)
DEFAULT_CRS = None  # projected CRS named in the question/context (set per question by the agent)


def run_python(code, **_):
    raise RuntimeError("handled by the worker")


TOOLS = {"column_profiles": column_profiles, "compare_keys": compare_keys, "search_cells": search_cells, "circle_overlap": circle_overlap, "geo_overlap": geo_overlap, "z_range": z_range, "raster_zonal": raster_zonal, "pointcloud_query": pointcloud_query, "ifc_space_geometry": ifc_space_geometry,
         "cityjson_query": cityjson_query, "graph_links": graph_links, "query_table": query_table, "sheet_lookup": sheet_lookup, "read_cells": read_cells, "find_text_in_sheets": find_text_in_sheets,
         "search_documents": search_documents, "read_document": read_document, "calculate": calculate, "date_difference": date_difference,
         "geo_measure": geo_measure, "geo_distance": geo_distance, "geo_within": geo_within, "gtfs": gtfs}


_FKEYS = {"col": "column", "field": "column", "name": "column", "key": "column", "attribute": "column",
          "operator": "op", "operation": "op", "comparison": "op", "cmp": "op", "val": "value", "values": "value"}
_JVAL = r'("(?:[^"\\]|\\.)*"|\[[^\]]*\]|-?\d+(?:\.\d+)?|null|true|false)'


def _lenient_filters(s: str) -> list:
    """Parse filter objects from malformed JSON-ish text (e.g. a missing "value": key)."""
    out = []
    for obj in re.findall(r"\{[^{}]*\}", s):
        col = re.search(r'"(?:column|col|field|name)"\s*:\s*"([^"]*)"', obj)
        if not col:
            continue
        op = re.search(r'"(?:op|operator|operation)"\s*:\s*"([^"]*)"', obj)
        val = re.search(r'"(?:value|val|values)"\s*:\s*' + _JVAL, obj)
        if not val:
            val = re.search(r'"(?:op|operator)"\s*:\s*"[^"]*"\s*,\s*' + _JVAL + r'\s*\}', obj)
        f = {"column": col.group(1), "op": op.group(1) if op else "=="}
        if val:
            try:
                f["value"] = json.loads(val.group(1))
            except Exception:
                f["value"] = val.group(1).strip('"')
        out.append(f)
    return out


def _coerce_filters(x):
    """Accept filters as a list of dicts, a single dict, a {column: value} mapping, or (malformed) JSON text."""
    if x is None or (isinstance(x, str) and not x.strip()):
        return None
    if isinstance(x, str):
        s, parsed = x.strip(), None
        try:
            parsed = json.loads(s)
        except Exception:
            try:
                import ast
                parsed = ast.literal_eval(s)
            except Exception:
                parsed = _lenient_filters(s)
        x = parsed
    if isinstance(x, dict):
        if any(k in x for k in ("column", "col", "field")):
            x = [x]
        else:
            x = [{"column": k, "op": "==", "value": v} for k, v in x.items()]
    out = []
    for f in x if isinstance(x, (list, tuple)) else []:
        if isinstance(f, str):
            out.extend(_coerce_filters(f) or [])
            continue
        if not isinstance(f, dict):
            continue
        g = {_FKEYS.get(k, k): v for k, v in f.items()}
        if "column" in g:
            g.setdefault("op", "==")
            out.append(g)
    return out


def _coerce_args(args: dict) -> dict:
    args = dict(args or {})
    for k in list(args):
        v = args[k]
        if k.endswith("filters"):
            args[k] = _coerce_filters(v)
        elif isinstance(v, str) and v.strip()[:1] in "[{" and k not in ("query", "code", "expression", "pattern", "text"):
            try:
                args[k] = json.loads(v)
            except Exception:
                pass
    return args


def gtfs_summary(sources=None, max_chars: int = 2200) -> str:
    """Deterministic overview of the GTFS feed(s) of the question (shown to the model before any tool call)."""
    srcs = sources or [s for s in ACTIVE if C.src_ext(s) == ".zip" or C.is_gtfs_name(C.src_name(s))]
    if not srcs:
        return ""
    g = H.GTFS(*srcs)
    lines = []
    sizes = []
    for name in sorted(g.members):
        if name in ("shapes", "stop_times"):
            sizes.append(f"{name}.txt")
            continue
        try:
            sizes.append(f"{name}.txt={len(g.table(name))} rows")
        except Exception:
            pass
    lines.append("tables: " + ", ".join(sizes))
    multi = len({s for v in g.members.values() for s, _ in v}) > 1 and any(m for v in g.members.values() for _, m in v)
    try:
        st = g.table("stops")
        if "location_type" in st.columns:
            lt = st["location_type"].astype(str).str.strip().replace({"": "0 (blank)", "nan": "0 (blank)", "None": "0 (blank)"})
            names = {"0": "stop/platform", "0 (blank)": "stop/platform", "1": "station", "2": "entrance/exit", "3": "generic node", "4": "boarding area"}
            lines.append("stops.location_type: " + "; ".join(f"{k} {names.get(k, '')}={v}" for k, v in lt.value_counts().items()))
        if multi and "feed" in st.columns:
            lines.append("stops per feed: " + "; ".join(f"{C.src_name(k)}={v}" for k, v in st["feed"].value_counts().items()) +
                         f"; distinct stop_id overall={st['stop_id'].nunique()}")
    except Exception:
        pass
    try:
        cal = g.table("calendar")
        lines.append(f"calendar: {len(cal)} service rows; start_date {cal['start_date'].min()}..{cal['start_date'].max()}; "
                     f"end_date {cal['end_date'].min()}..{cal['end_date'].max()} (latest end_date {cal['end_date'].max()})")
    except Exception:
        pass
    try:
        cd = g.table("calendar_dates")
        lines.append("calendar_dates: " + "; ".join(f"exception_type {k}={v}" for k, v in cd["exception_type"].astype(str).value_counts().items()) +
                     f"; dates {cd['date'].min()}..{cd['date'].max()}")
    except Exception:
        pass
    try:
        tb = g.table("routes")
        vc = tb["route_type"].astype(str).value_counts()
        lines.append("routes.route_type: " + "; ".join(f"{k}={v}" for k, v in vc.head(8).items()))
    except Exception:
        pass
    try:
        ag = g.table("agency")
        keep = [c for c in ("agency_name", "agency_timezone", "agency_url", "agency_fare_url", "agency_lang") if c in ag.columns]
        for _, r in ag.head(3).iterrows():
            lines.append("agency: " + "; ".join(f"{c}={str(r[c])[:60]}" for c in keep if str(r[c]).strip()))
    except Exception:
        pass
    try:
        tr = g.table("trips")
        part = [f"trips: {len(tr)} rows, {tr['trip_id'].nunique()} distinct trip_id"]
        for c in ("bikes_allowed", "wheelchair_accessible"):
            if c in tr.columns:
                vc = tr[c].astype(str).str.strip().replace({"": "(blank)", "nan": "(blank)"}).value_counts()
                part.append(f"{c}: " + ", ".join(f"{k}={v}" for k, v in vc.items()))
        lines.append("; ".join(part))
    except Exception:
        pass
    try:
        pw = g.table("pathways")
        part = [f"pathways: {len(pw)} rows"]
        if "pathway_mode" in pw.columns:
            part.append("pathway_mode " + ", ".join(f"{k}={v}" for k, v in pw["pathway_mode"].astype(str).value_counts().items()) +
                        " (1 walkway, 2 stairs, 3 moving sidewalk, 4 escalator, 5 elevator, 6 fare gate, 7 exit gate)")
        if "traversal_time" in pw.columns:
            tt = pd.to_numeric(pw["traversal_time"], errors="coerce")
            part.append(f"traversal_time zero={int((tt == 0).sum())}, blank={int(tt.isna().sum())}")
        if "is_bidirectional" in pw.columns:
            part.append("is_bidirectional " + ", ".join(f"{k}={v}" for k, v in pw["is_bidirectional"].astype(str).value_counts().items()))
        lines.append("; ".join(part))
    except Exception:
        pass
    if "shapes" in g.members:
        try:
            sh = g.table("shapes")
            lines.append(f"shapes: {len(sh)} coordinate rows, {sh['shape_id'].nunique()} distinct shape_id")
        except Exception:
            pass
    return "\n".join(lines)[:max_chars]


def call(name: str, args: dict) -> dict:
    args = _coerce_args(args)
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"unknown tool {name!r}; tools: {sorted(TOOLS) + ['run_python']}"}
    try:
        res = fn(**(args or {}))
    except TypeError as e:
        msg = str(e)
        if "is a raster image" in msg and name != "raster_zonal":
            try:
                a = args or {}
                rast = [v for k, v in a.items() if isinstance(v, str) and k.startswith("source") and _split_source(v, RASTER_EXTS)[0] and C.src_ext(_split_source(v, RASTER_EXTS)[0]) in RASTER_EXTS]
                vect = [(k, v) for k, v in a.items() if isinstance(v, str) and k.startswith("source") and v not in rast]
                kw = {"raster": rast[0], "class_areas": True}
                if vect:
                    k, v = vect[0]
                    kw["zone_source"] = v
                    fk = "filters" + k[len("source"):]
                    if a.get(fk):
                        kw["zone_filters"] = a[fk]
                r = raster_zonal(**kw)
                if isinstance(r, dict):
                    r.setdefault("notes", []).insert(0, f"{name} cannot read a raster; showing raster_zonal class areas instead. "
                                                        "For change between two rasters call raster_zonal with compare_raster.")
                return _jsonable(r)
            except Exception:
                pass
        src = (args or {}).get("source") or (args or {}).get("source_a") or ""
        if ("is a document" in msg or "JSON document" in msg) and src:
            try:
                sid, _sub = _split_source(src)
                words = " ".join(str(f.get("value", "")) for f in ((args or {}).get("filters") or []) if isinstance(f, dict)) or str((args or {}).get("query") or (args or {}).get("column") or C.src_name(sid))
                r = search_documents(words, sources=[sid], k=4)
                r["note"] = f"{C.src_name(sid)} is a document, not a table; showing the most relevant passages (use search_documents/read_document)"
                return _jsonable(r)
            except Exception:
                pass
        return {"error": f"{type(e).__name__}: {e}"}
    except Exception as e:  # report errors to the model so it can retry
        return {"error": f"{type(e).__name__}: {e}"}
    if isinstance(res, str):
        res = {"result": res}
    return _jsonable(res)


# ------------------------------------------------------------------ automatic key comparison for join/match questions
KEY_Q = re.compile(r"(?i)\b(only (in|on) (one|the|either)|one side|both (files|sides|tables|editions|layers|exports)|shared|in common|match(ed|es|ing)? (by|on|with)|"
                   r"join(ed|ing|s)? (on|to|the|them|it)|added|disappeared|present in only|missing from|occur(s|ring)? (only|in both)|one[- ]to[- ]one|"
                   r"compare (those|these|the|their) keys|keys? (that )?occur|same (trees|records|ids|stations|keys))\b")
_ID_NAME = re.compile(r"(?i)(^|[_\W])(id|ids|guid|uuid|uic|code|ref|reference|key|nummer|number|no|nr|fid|gid|index|instant|identifiant|identifier)($|[_\W])|id$|guid$|nummer$")


def _key_tables(sids) -> list:
    out = []
    for s in sids:
        ext, nm = C.src_ext(s), C.src_name(s).lower()
        if ext in DOC_EXTS or ext in (".zip", ".tif", ".tiff", ".laz", ".jpg", ".jpeg", ".png", ".sqlite", ".ifc", ".xsd") or (ext == ".txt" and not C.is_gtfs_name(C.src_name(s))):
            continue
        if ext == ".xml":
            if "netex" in nm:
                out += [f"{s}::equipment", f"{s}::stopplaces", f"{s}::quays"]
            continue
        if ext in (".xlsx", ".ods", ".xls"):
            out += [spec for spec, _ in _columns_of(s)]
            continue
        if ext == ".json" and H.is_cityjson(s):
            continue
        out.append(s)
    return out


def key_overlap_report(sids, question: str, max_chars: int = 1800) -> str:
    """For questions about matching/joining/comparing keys: overlap of ID-like columns between the question's tables."""
    if not KEY_Q.search(question):
        return ""
    ACTIVE[:] = list(sids)
    specs = _key_tables(sids)
    named = [sp for sp in specs if C.src_name(sp.split("::")[0]).lower() in question.lower() or Path(C.src_name(sp.split("::")[0])).stem.lower() in question.lower()]
    if len(set(x.split("::")[0] for x in named)) >= 2:
        specs = named + [x for x in specs if x not in named]
    tabs = []
    for sp in specs[:8]:
        try:
            df, desc, _ = resolve_table(sp, raw=True)
        except Exception:
            continue
        if len(df) == 0 or len(df) > 1_200_000:
            continue
        cand = []
        for c in df.columns:
            if str(c) == "geometry":
                continue
            s_ = df[c].dropna().astype(str).str.strip()
            s_ = s_[s_ != ""]
            if len(s_) == 0 or s_.str.len().max() > 80:
                continue
            uniq = s_.nunique() / max(1, len(s_))
            mentioned = re.search(r"(?<![a-z0-9])" + re.escape(str(c).lower()) + r"(?![a-z0-9])", question.lower()) is not None
            if mentioned or (_ID_NAME.search(str(c)) and uniq >= 0.3):
                cand.append((c, s_, mentioned))
        if cand:
            tabs.append((sp, desc, df, cand))
    if len(tabs) < 2:
        return ""
    strip = re.findall(r"(?i)(?:leading|prefix)\s+[\"'“]?([A-Za-z0-9]+_)", question)
    res = []
    for i in range(len(tabs)):
        for j in range(i + 1, len(tabs)):
            (sa, da, A, ca), (sb, db, B, cb) = tabs[i], tabs[j]
            if sa.split("::")[0] == sb.split("::")[0] and "::" not in sa:
                continue
            if "::" in sa and "::" in sb and sa.split("::")[1] != sb.split("::")[1] and sa.split("::")[0] != sb.split("::")[0]:
                continue  # different sub-tables of two editions: compare like with like only
            for a_col, av, am in ca:
                for b_col, bv, bm in cb:
                    for pre in [None] + strip:
                        x = av.str[len(pre):] if pre and av.str.startswith(pre).mean() > 0.2 else av
                        y = bv.str[len(pre):] if pre and bv.str.startswith(pre).mean() > 0.2 else bv
                        if pre and x is av and y is bv:
                            continue
                        xs, ys = set(x), set(y)
                        both = len(xs & ys)
                        if both == 0 and not (am and bm):
                            continue
                        score = both / max(1, min(len(xs), len(ys))) + (0.5 if am else 0) + (0.5 if bm else 0) + (0.3 if _norm_col(a_col) == _norm_col(b_col) else 0)
                        ql_ = question.lower()
                        score += 0.8 * sum(1 for sp_ in (sa, sb) if Path(C.src_name(sp_.split("::")[0])).stem.lower().split(".")[0] in ql_)
                        if pre and (x is not av or y is not bv):
                            score += 0.6   # the question asks for this prefix to be stripped
                        res.append((score, f"{da} column {a_col!r}{' (prefix ' + pre + ' removed)' if pre and x is not av else ''} vs {db} column {b_col!r}"
                                           f"{' (prefix ' + pre + ' removed)' if pre and y is not bv else ''}: distinct keys {len(xs)} vs {len(ys)} "
                                           f"(rows with a key {len(x)} vs {len(y)}; duplicated key values {int(x.duplicated().sum())} vs {int(y.duplicated().sum())}); "
                                           f"in both={both}, only in the first={len(xs - ys)}, only in the second={len(ys - xs)}"))
    if not res:
        return ""
    res.sort(key=lambda t: -t[0])
    seen, lines = set(), []
    for _, line in res:
        if line not in seen:
            seen.add(line)
            lines.append(line)
        if len(lines) >= 4:
            break
    return "\n".join(lines)[:max_chars]


# ------------------------------------------------------------------ automatic facts for features named in geo questions
_CRS_WORDS = {"british national grid": "EPSG:27700", "osgb": "EPSG:27700", "lambert-93": "EPSG:2154", "lambert 93": "EPSG:2154", "lv95": "EPSG:2056",
              "ch1903+": "EPSG:2056", "rd new": "EPSG:28992", "etrs89 / utm zone 33n": "EPSG:25833", "utm zone 33n": "EPSG:25833", "utm zone 32n": "EPSG:25832"}
_GEO_PREF = {".gpkg": 0, ".geojson": 1, ".json": 2, ".gml": 3}


def _context_crs(text: str):
    m = re.search(r"EPSG[: ]?(\d{4,5})", text)
    if m:
        return f"EPSG:{m.group(1)}"
    low = text.lower()
    for k, v in _CRS_WORDS.items():
        if k in low:
            return v
    return None


_PERIOD_RE = re.compile(r"(?<![\d/])(\d{4}/\d{2,4}|\d{4}-\d{2}(?!-)|\d{2}/\d{2}|(?:19|20)\d{2})(?![\d/])")
_PAIR_STOP = set("""the a an of in on for to and or with by from at as is are was were be what which how much many does do did
compare compared comparing comparison using use base each both between change changes percentage percent per cent value values
year years total number give show their its than more less higher lower increase decrease difference relative rate share
calculate compute report state tell figure figures period periods data supplied workbook sheet table row column""".split())


def _period_key(tok: str) -> float:
    m = re.match(r"(\d{2,4})", tok)
    v = float(m.group(1)) if m else 0.0
    return v + (2000 if v < 100 else 0)


def pair_comparison_report(sids, question: str, context: str = "", max_chars: int = 2000) -> str:
    """Workbook questions naming two periods (years, '2007/2008', '10/11'): for the labelled cells whose other label/block
    best matches the question words, both values, the difference and the percentage change from the base period."""
    toks = list(dict.fromkeys(_PERIOD_RE.findall(question or "")))
    if len(toks) < 2:
        return ""
    ql = (question or "").lower()
    if re.search(r"\b(which|what) (year|month|period)\b|\bin which\b|\b(average|mean|median|cumulative|sum of|each year|per year|every year)\b", ql):
        return ""   # argmax / averages over a range are not two-period comparisons
    m = re.search(r"(?:using|with|taking|take)\s+(\S+)\s+as\s+(?:the\s+)?base|relative to\s+(\S+)|from\s+(\S+)\s+to\s+(\S+)", ql)
    base_hint = None
    if m:
        cand = [g for g in m.groups() if g]
        for g in cand:
            g = g.strip(".,;:()")
            if g in toks:
                base_hint = g
                break
    words = {w[:5] for w in re.findall(r"[a-zà-ÿ]{3,}", ql) if w not in _PAIR_STOP}
    if not words:
        return ""
    use_disp = bool(re.search(r"(?i)displayed|visibly formatted|as (they are )?shown|as formatted", (context or "") + " " + question))
    out = []
    for sid in sids:
        if C.src_ext(sid) not in (".xlsx", ".xls", ".ods"):
            continue
        try:
            t = H.tidy(sid, None)
        except Exception:
            continue
        if t is None or not len(t):
            continue
        t = t.copy()
        t["rl"] = t["row_label"].astype(str).str.strip()
        t["cl"] = t["col_label"].astype(str).str.strip()
        for axis, other in (("rl", "cl"), ("cl", "rl")):
            sel = t[t[axis].isin(toks)]
            present = [k for k in toks if (sel[axis] == k).any()]
            if len(present) < 2:
                continue
            a_tok, b_tok = present[0], present[1]
            if base_hint in (a_tok, b_tok):
                base, other_tok = base_hint, (b_tok if base_hint == a_tok else a_tok)
            else:
                base, other_tok = sorted([a_tok, b_tok], key=_period_key)
            cands = []
            for (sheet, blk, lab), grp in sel.groupby(["sheet", "block", other], dropna=False, sort=False):
                ga, gb = grp[grp[axis] == base], grp[grp[axis] == other_tok]
                if not len(ga) or not len(gb):
                    continue
                label_words = {w[:5] for w in re.findall(r"[a-zà-ÿ]{3,}", f"{lab} {blk}".lower())}
                title_words = {w[:5] for w in re.findall(r"[a-zà-ÿ]{3,}", f"{grp['heading'].iloc[0]} {grp['title'].iloc[0]} {sheet}".lower())}
                score = len(words & label_words) + 0.6 * len(words & title_words)
                if str(lab).strip().lower() in TOTAL_WORDS:
                    score += 1 if "total" in ql else 0.5
                if score < 1:
                    continue
                cands.append((score, sheet, blk, lab, ga.iloc[0], gb.iloc[0]))
            cands.sort(key=lambda c: -c[0])
            for score, sheet, blk, lab, ra, rb in cands[:8]:
                try:
                    va, vb = float(ra["value"]), float(rb["value"])
                except (TypeError, ValueError):
                    continue
                d = vb - va
                pct = (d / va * 100.0) if va else None
                line = (f"PAIR {C.src_name(sid)} [{sheet}] '{lab}'" + (f" (block '{blk}')" if str(blk) not in ("", "nan", "None") else "") +
                        f": {base} = {va:.6g} (cell {ra['cell']}), {other_tok} = {vb:.6g} (cell {rb['cell']}); change {other_tok} minus {base} = {d:.6g}" +
                        (f"; percentage change from {base} to {other_tok} = {pct:+.4f}%; {other_tok} as % of {base} = {100.0 * vb / va:.4f}%" if pct is not None else ""))
                if re.search(r"\bshare\b|percentage of|proportion|per ?cent of|% of", ql) and str(lab).strip().lower() not in TOTAL_WORDS:
                    tot = sel[(sel["sheet"] == sheet) & (sel["block"].astype(str) == str(blk)) & sel[other].str.lower().isin(TOTAL_WORDS)]
                    ta, tb = tot[tot[axis] == base], tot[tot[axis] == other_tok]
                    if len(ta) and len(tb):
                        try:
                            sa_, sb_ = 100.0 * va / float(ta.iloc[0]["value"]), 100.0 * vb / float(tb.iloc[0]["value"])
                            line += (f"; share of the '{ta.iloc[0][other]}' row: {base} {sa_:.4f}% (total {float(ta.iloc[0]['value']):.6g}), "
                                     f"{other_tok} {sb_:.4f}% (total {float(tb.iloc[0]['value']):.6g}), change {sb_ - sa_:+.4f} percentage points")
                        except (TypeError, ValueError, ZeroDivisionError):
                            pass
                if use_disp:
                    try:
                        da, db = H.num(ra["text"]), H.num(rb["text"])
                        if da is not None and db is not None and da:
                            line += f"; with DISPLAYED values {ra['text']} and {rb['text']}: change {db - da:.6g}, {100.0 * (db - da) / da:+.4f}%"
                    except Exception:
                        pass
                out.append((score, line + " [deterministic]"))
    out.sort(key=lambda t: -t[0])
    if not out:
        return ""
    best = out[0][0]
    keep = [l for sc, l in out if sc >= best - 1.0][:6] or [out[0][1]]
    return "\n".join(dict.fromkeys(keep))[:max_chars]


_RULE_NAME = re.compile(r"(?i)\bthe\s+((?:[\w-]+\s+){0,4}?[\w-]+)\s+(screening rule|rule|screen|filter|selection|criterion|definition)\b")
_NEG_WORDS = re.compile(r"(?i)\b(exclud\w*|remov\w*|not|except|without|drop\w*|omit\w*|other than)\b")


def _rule_specs(text: str, tables: list):
    """Rules written as sentences with quoted values: 'The Poor-and-tall screening rule selects Condition exactly "A",
    Height in "B", "C" or "D", and excludes Species exactly "E".' -> [(name, [(column, values, negate)], sentence)]."""
    specs = []
    flat = re.sub(r"\s+", " ", text or "")
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", flat):
        quoted = list(re.finditer(r"[\"\u201c]([^\"\u201c\u201d]{1,300})[\"\u201d]", sent))
        if not quoted:
            continue
        m = _RULE_NAME.search(sent)
        if not m:
            continue
        name = m.group(1).strip()
        if name.lower() in ("this", "that", "a", "an", "same"):
            continue
        conds = {}
        for q in quoted:
            val = q.group(1).strip()
            before = sent[:q.start()]
            col_hit, col_pos = None, -1
            for df, desc in tables:
                for c in df.columns:
                    cs = str(c)
                    if len(cs) < 3 or cs == "geometry":
                        continue
                    for mm in re.finditer(r"(?<![\w-])" + re.escape(cs) + r"(?![\w-])", before, re.I):
                        if mm.start() > col_pos:
                            col_hit, col_pos = cs, mm.start()
            if col_hit is None:
                for df, desc in tables:
                    for c in df.columns:
                        if str(c) != "geometry" and _is_text(df[c]) and (df[c].astype(str).str.strip() == val).any():
                            col_hit = str(c)
                            break
                    if col_hit:
                        break
            if col_hit is None:
                continue
            clause = before[col_pos:] if col_pos >= 0 else before[-60:]
            seg = before[max(0, col_pos - 40):] if col_pos >= 0 else before[-60:]
            neg = bool(_NEG_WORDS.search(seg))
            key = (col_hit, neg)
            conds.setdefault(key, []).append(val)
        if conds:
            specs.append((name, [(c, vals, neg) for (c, neg), vals in conds.items()], sent[:300]))
    return specs


def rule_report(sids, question: str, context: str = "", max_chars: int = 1800) -> str:
    """Counts for organiser rules (quoted values in guide/convention files or the context) that the question names."""
    texts = [context or ""]
    for s_ in sids:
        if C.src_ext(s_) in (".md", ".txt") and not C.is_gtfs_name(C.src_name(s_)):
            try:
                texts.append(C.src_path(s_).read_text(encoding="utf-8", errors="replace")[:20000])
            except Exception:
                pass
    if not any('"' in t or "\u201c" in t for t in texts):
        return ""
    tables = []
    for s_ in sids:
        if C.src_ext(s_) in (".csv", ".json", ".geojson", ".gpkg", ".tsv") and not C.is_gtfs_name(C.src_name(s_)):
            try:
                df, desc, _ = resolve_table(s_, raw=True)
                if isinstance(df, pd.DataFrame) and 0 < len(df) <= 2_000_000:
                    tables.append((df, desc))
            except Exception:
                continue
    if not tables:
        return ""
    ql = (question or "").lower()
    out = []
    for t in texts:
        for name, conds, sent in _rule_specs(t, tables):
            key_words = [w for w in re.findall(r"[a-z][a-z-]{3,}", name.lower()) if w not in ("explicit", "stated", "organiser", "simple")]
            if not key_words or not any(w in ql for w in key_words):
                continue
            for df, desc in tables:
                cols_l = {str(c).lower(): c for c in df.columns}
                if not all(c.lower() in cols_l for c, _, _ in conds):
                    continue
                mask = pd.Series(True, index=df.index)
                parts = []
                for c, vals, neg in conds:
                    col = cols_l[c.lower()]
                    sv = df[col].astype(str).str.strip()
                    hit = sv.isin(vals)
                    missing = [v for v in vals if not (sv == v).any()]
                    mask &= ~hit if neg else hit
                    parts.append(f"{col} {'NOT in' if neg else 'in'} {vals}" + (f" (values not found in the column: {missing})" if missing else ""))
                line = f"RULE '{name}' -> {desc}: " + " AND ".join(parts) + f" -> {int(mask.sum())} of {len(df)} rows [deterministic]"
                named_cols = [cols_l[k] for k in cols_l if len(k) >= 4 and re.search(r"(?<![\w-])" + re.escape(k) + r"(?:s|es)?(?![\w-])", ql) and cols_l[k] not in [cols_l[c.lower()] for c, _, _ in conds]]
                for nc in named_cols[:2]:
                    v = df.loc[mask, nc]
                    norm = bool(re.search(r"(?i)normalis|normaliz|letter case|ignore case|case-insensitive", question + " " + (context or "")))
                    vs = v.astype(str).str.strip()
                    blank = (vs == "") | v.isna() | vs.isin(["None", "nan"])
                    vv = vs[~blank].str.lower() if norm else vs[~blank]
                    vc = vv.value_counts().head(5)
                    line += (f"; among them {nc}: {int((~blank).sum())} nonblank, {int(blank.sum())} blank; most common" + (" (letter case ignored)" if norm else "") +
                             ": " + "; ".join(f"{k!r}={n}" for k, n in vc.items()))
                out.append(line)
    return "\n".join(dict.fromkeys(out))[:max_chars]


def z_extent_report(sids, question: str, max_chars: int = 1600) -> str:
    """For features the question names by ID in 3D layers: min/max Z and the span max(Z)-min(Z) of each matching feature
    (one line per part), with its low-cardinality attributes and height-like attributes, in native coordinates."""
    if not re.search(r"(?i)vertical|height span|\bz\b|z-?range|\bspan\b|\bextent\b|how tall", question or ""):
        return ""
    import shapely
    toks = [t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9._/\-]{2,}[A-Za-z0-9]", question) if re.search(r"\d", t) and not re.fullmatch(r"\d{1,3}(\.\d+)?", t)]
    if not toks:
        return ""
    layers = {}
    for s in sids:
        ext = C.src_ext(s)
        if ext not in (".geojson", ".gpkg", ".gml"):
            continue
        stem = Path(C.src_name(s)).stem.lower().split(".")[0]
        if stem not in layers or _GEO_PREF.get(ext, 9) < _GEO_PREF.get(C.src_ext(layers[stem]), 9):
            layers[stem] = s
    ql = question.lower()
    lines = []
    for stem, s in layers.items():
        try:
            g = H.geo(s)
        except Exception:
            continue
        if not len(g) or not bool(g.geometry.has_z.any()):
            continue
        textcols = [c for c in g.columns if c != "geometry" and _is_text(g[c])]
        lowcard = [c for c in textcols if g[c].nunique(dropna=True) <= 20]
        heightcols = [c for c in g.columns if c != "geometry" and re.search(r"(?i)hoehe|höhe|height|elev", str(c)) and not _is_text(g[c])]
        for c in textcols:
            sv = g[c].astype(str)
            for t in toks:
                hit = g[(sv == t) | sv.str.endswith("." + t) | sv.str.endswith("_" + t) | sv.str.endswith(":" + t)]
                if not (1 <= len(hit) <= 12):
                    continue
                rows_ = []
                for idx, r in hit.iterrows():
                    xyz = shapely.get_coordinates(r.geometry, include_z=True)
                    if not len(xyz):
                        continue
                    z = xyz[:, 2]
                    z = z[~np.isnan(z)]
                    if not len(z):
                        continue
                    attrs = [f"{k}={r[k]}" for k in lowcard if k != c and str(r[k]) not in ("", "nan", "None")]
                    hts = [f"{k}={r[k]}" for k in heightcols if str(r[k]) not in ("", "nan", "None")]
                    named = any(str(r[k]).lower() in ql for k in lowcard if str(r[k]).strip())
                    rows_.append((0 if named else 1, f"{C.src_name(s)} feature {idx} {c}={r[c]}" + (f" ({', '.join(attrs[:4])})" if attrs else "") +
                                  f": Z min {z.min():.3f}, Z max {z.max():.3f}, span max(Z)-min(Z) = {z.max() - z.min():.3f}" +
                                  (f"; height attributes {', '.join(hts[:3])}" if hts else "") + f" [{len(xyz)} vertices, native {g.crs.to_string() if g.crs else 'CRS?'}]"))
                lines += [l for _, l in sorted(rows_)]
                break
            if len(lines) >= 12:
                break
    return "\n".join(dict.fromkeys(lines))[:max_chars]


def geo_report(sids, question: str, context: str = "", max_chars: int = 1800) -> str:
    """For a feature the question names by ID: its layer and coordinates, features within a radius per layer (each layer once,
    even when several file formats hold the same records), nearest other features, and polygon area — in the projected CRS."""
    want_r = re.search(r"(?i)within (\d+(?:\.\d+)?)\s*(?:m\b|metres|meters)", question)
    want_n = re.search(r"(?i)\b(nearest|closest)\b", question)
    want_a = re.search(r"(?i)\b(area|footprint)\b", question)
    if not (want_r or want_n or want_a):
        return ""
    ACTIVE[:] = list(sids)
    layers = {}
    for s in sids:
        ext = C.src_ext(s)
        if ext not in (".geojson", ".gpkg", ".gml") and not (ext == ".json" and not H.is_cityjson(s) and "geojson" in C.src_name(s).lower()):
            continue
        stem = Path(C.src_name(s)).stem.lower().split(".")[0]
        if stem not in layers or _GEO_PREF.get(ext, 9) < _GEO_PREF.get(C.src_ext(layers[stem]), 9):
            layers[stem] = s
    if not layers:
        return ""
    toks = [t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9._/\-]{2,}[A-Za-z0-9]", question) if re.search(r"\d", t) and not re.fullmatch(r"\d{1,3}(\.\d+)?", t)]
    crs = _context_crs(question + " " + context)
    gdfs, anchor = {}, None
    for stem, s in layers.items():
        try:
            g = H.geo(s)
        except Exception:
            continue
        if g.crs is None:
            continue
        target = crs or (g.crs.to_string() if g.crs.is_projected else None)
        if target is None:
            continue
        try:
            g = g.to_crs(target)
        except Exception:
            continue
        gdfs[stem] = (s, g)
        if anchor:
            continue
        for c in g.columns:
            if c == "geometry" or not _is_text(g[c]):
                continue
            sv = g[c].astype(str)
            for t in toks:
                hit = g[(sv == t) | sv.str.endswith("." + t) | sv.str.endswith("_" + t) | sv.str.endswith(":" + t)]
                if len(hit) == 1:
                    anchor = (stem, s, c, t, hit.index[0])
                    break
            if anchor:
                break
    if not anchor or not gdfs:
        return ""
    stem, s, col, tok, idx = anchor
    g = gdfs[stem][1]
    geom = g.at[idx, "geometry"]
    crs_s = g.crs.to_string()
    pt = geom.centroid if geom.geom_type != "Point" else geom
    lines = [f"anchor: {C.src_name(s)} feature {idx} with {col}={g.at[idx, col]!r}; {geom.geom_type} at x={pt.x:.3f}, y={pt.y:.3f} ({crs_s})"]
    kind = "point" if "Point" in geom.geom_type else "other"
    gdfs = {k: v for k, v in gdfs.items() if (("Point" in str(v[1].geom_type.mode().iloc[0])) if len(v[1]) else False) == (kind == "point")}
    if want_a and geom.geom_type in ("Polygon", "MultiPolygon"):
        lines.append(f"anchor polygon area {geom.area:.4f} m2 (planar, {crs_s})")
    if want_r:
        R = float(want_r.group(1))
        tot = 0
        per = []
        for st_, (s2, g2) in gdfs.items():
            d = g2.geometry.distance(pt)
            n = int((d <= R + 1e-9).sum())
            tot += n
            per.append(f"{C.src_name(s2)}={n}")
        lines.append(f"features within {R:g} m of the anchor point (boundary included, anchor counted, planar {crs_s}): " + ", ".join(per) +
                     (f"; all listed layers together={tot}" if len(per) > 1 else "") + " (one file per layer when several formats hold the same records)")
    if want_n:
        for st_, (s2, g2) in gdfs.items():
            d = g2.geometry.distance(pt)
            if s2 == s:
                d = d.drop(index=idx)
            if len(d):
                j = d.idxmin()
                idc = next((c for c in g2.columns if c != "geometry" and _is_text(g2[c]) and g2[c].is_unique), None)
                lines.append(f"nearest other feature in {C.src_name(s2)}: feature {j}" + (f" {idc}={g2.at[j, idc]!r}" if idc else "") + f" at {d.min():.3f} m (planar {crs_s})")
    return "\n".join(lines)[:max_chars]


def table_schemas(sids, question: str = "", max_tables: int = 5, max_cols: int = 30) -> str:
    """Compact listing of the question's tables: Source_ID spec, file, rows, columns with type and example values."""
    ACTIVE[:] = list(sids)
    specs = _key_tables(sids)
    q = question.lower()
    specs.sort(key=lambda sp: 0 if C.src_name(sp.split("::")[0]).lower() in q else 1)
    out = []
    for sp in specs[:max_tables]:
        try:
            df, desc, _ = resolve_table(sp)
        except Exception:
            continue
        parts = []
        for c in [c for c in df.columns if str(c) != "geometry"][:max_cols]:
            s_ = df[c]
            if pd.api.types.is_numeric_dtype(s_) and not pd.api.types.is_bool_dtype(s_):
                x = s_.dropna()
                parts.append(f"{c} (number{'' if not len(x) else f' {x.min():g}..{x.max():g}'})")
            else:
                vals = [str(v)[:22] for v in s_.dropna().astype(str).str.strip().replace("", np.nan).dropna().unique()[:3]]
                parts.append(f"{c} (text e.g. {', '.join(repr(v) for v in vals)})")
        out.append(f"- {sp} = {desc} [{len(df)} rows]: " + "; ".join(parts))
    return "\n".join(out)
