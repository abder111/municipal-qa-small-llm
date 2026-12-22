"""Objects through which model-written analysis code sees the supplied files.

Every source is wrapped by file format only (nothing here depends on a question):
  tables (CSV/TSV, JSON record lists, GeoJSON/GPKG/GML attributes) -> pandas / GeoPandas frames
  Workbook (XLSX/ODS), Document (PDF/HTML/MD/TXT/DOCX/JSON text), Raster, PointCloud, CityModel (CityJSON),
  IfcModel, Database (SQLite, incl. property-graph projections), Feed (GTFS), NeTEx, ScannedImage (OCR)
Look-ups through the wrappers print the exact location they read (cell, page, line), so that the final answer can cite it.
"""
from __future__ import annotations

import difflib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import readers as R

DISPLAY_MODE = {"on": False}        # True: workbook look-ups return the displayed (formatted) numbers
LOG: list = []                      # (source_id, locator, text) of look-ups made by the running program
SEARCH: list = []                   # text-search hits of the running program (kept apart from its own prints)
READS: list = []                    # worksheet cells read by the running program


def say(line: str):
    if line not in SEARCH and len(SEARCH) < 60:
        SEARCH.append(line)


def _norm(s) -> str:
    s = re.sub(r"\[(?:note[s]? ?\d*(?:, ?\d+)*|[a-z])\]", " ", str(s), flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^\w%./+-]+", " ", s.replace("\n", " "))).strip().lower()


def _num_text(t):
    try:
        return R.num(t)
    except (ValueError, TypeError):
        return None


class Info(dict):
    """dict whose keys may be given approximately (a unique part of the key is enough)."""

    def __missing__(self, k):
        kk = re.sub(r"[^a-z0-9]", "", str(k).lower())
        hit = [x for x in self if kk and (kk in re.sub(r"[^a-z0-9]", "", str(x).lower()) or re.sub(r"[^a-z0-9]", "", str(x).lower()) in kk)]
        if len(hit) == 1:
            return self[hit[0]]
        raise KeyError(f"{k!r}; keys: {list(self)}")

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default


_KW = {"row": "row_label row_labels rowlabel r", "col": "col_label column column_label col_labels collabel c", "block": "block_label group section", "heading": "title header head", "sheet": "sheet_name sheetname name",
       "rel": "type rel_type relationship relationship_type edge_type relation label name", "label": "labels node_label type node_type name", "oid": "id object_id building_id objectid building obj", "lod": "level level_of_detail lods",
       "pattern": "regex text query phrase", "space_name": "name space space_id id", "ifc_type": "type entity name", "zone": "area geometry geom polygon gdf aoi", "geometry": "geom polygon zone area"}


def flexible(f):
    """Accept the usual other names of keyword arguments (model-written code varies them)."""
    import functools
    import inspect
    names = list(inspect.signature(f).parameters)
    alias = {a: n for n in names for a in _KW.get(n, "").split() if a not in names}

    @functools.wraps(f)
    def g(self, *a, **k):
        return f(self, *a, **{alias.get(x, x) if alias.get(x, x) not in k or x in names else x: v for x, v in k.items()})
    g.__signature__ = inspect.signature(f)
    return g


def to_points(df, x, y, crs):
    """GeoDataFrame of points from two coordinate columns; crs = EPSG code (e.g. 4326 for lon/lat)."""
    import geopandas as gpd
    c = f"EPSG:{crs}" if str(crs).isdigit() else crs
    xs, ys = pd.to_numeric(df[x], errors="coerce"), pd.to_numeric(df[y], errors="coerce")
    ok = xs.notna() & ys.notna()
    return gpd.GeoDataFrame(df[ok].copy(), geometry=gpd.points_from_xy(xs[ok], ys[ok]), crs=c)


def closest(value, options, n: int = 5) -> list:
    opts = {str(o): o for o in options}
    low = {k.lower(): k for k in opts}
    v = str(value).lower()
    hit = [low[k] for k in low if v and (v in k or k in v)]
    hit += [low[k] for k in difflib.get_close_matches(v, list(low), n=n, cutoff=0.55)]
    return list(dict.fromkeys(hit))[:n]


# ------------------------------------------------------------------------------------------------ tables
_DATE_FORMATS = [("%Y-%m-%d", r"\d{4}-\d{2}-\d{2}"), ("%d/%m/%Y", r"\d{1,2}/\d{1,2}/\d{4}"), ("%d.%m.%Y", r"\d{1,2}\.\d{1,2}\.\d{4}"),
                 ("%d/%m/%Y %H:%M:%S", r"\d{1,2}/\d{1,2}/\d{4} \d{2}:\d{2}:\d{2}"), ("%d/%m/%Y %H:%M", r"\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}"),
                 ("%Y-%m-%d %H:%M:%S", r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"), ("%Y-%m-%d %H:%M", r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}"),
                 ("%Y-%m-%dT%H:%M:%S", r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"), ("%Y-%m-%dT%H:%M:%SZ", r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"),
                 ("%Y-%m-%dT%H:%M:%S.%fZ", r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z"), ("%Y-%m-%dT%H:%M:%S%z", r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}"),
                 ("%Y-%m-%dT%H:%M:%S.%f%z", r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+[+-]\d{2}:\d{2}"), ("%m/%d/%Y", r"\d{1,2}/\d{1,2}/\d{4}"),
                 ("%d-%m-%Y", r"\d{1,2}-\d{1,2}-\d{4}"), ("%d %b %Y", r"\d{1,2} [A-Za-z]{3} \d{4}"), ("%d %B %Y", r"\d{1,2} [A-Za-z]+ \d{4}")]


def date_format(values) -> str | None:
    """Date format shared by all values of a text column (None when there is none or it is ambiguous/mixed)."""
    v = [str(x).strip() for x in values if x is not None and str(x).strip() not in ("", "nan", "None", "NaT")]
    if len(v) < 1:
        return None
    sample = v if len(v) <= 4000 else v[:2000] + v[-2000:]
    ok = []
    for fmt, rx in _DATE_FORMATS:
        if not all(re.fullmatch(rx, x) for x in sample[:50]):
            continue
        try:
            p = pd.to_datetime(pd.Series(sample), format=fmt, errors="coerce", utc="%z" in fmt)
        except (ValueError, TypeError):
            continue
        if p.notna().all():
            ok.append(fmt)
    return ok[0] if ok else None


def to_dates(s, fmt):
    """Parsed dates as written (time-zone offsets keep the local clock time; 'Z' times stay UTC clock times)."""
    if "%z" in fmt:
        return pd.to_datetime(s.astype(object).where(s.notna(), None).map(lambda v: None if v is None else re.sub(r"[+-]\d{2}:\d{2}$", "", str(v))), errors="coerce", format="ISO8601")
    return pd.to_datetime(s, format=fmt, errors="coerce")


def typed(df: pd.DataFrame) -> pd.DataFrame:
    """Analysis copy of an exact-text frame: blank cells -> NaN, numeric columns -> numbers, date columns -> datetime."""
    out = R._infer(df)
    fmts = {}
    for c in out.columns:
        if c == "geometry":
            continue
        s = out[c]
        if R._is_text(s):
            isblank = s.map(lambda v: isinstance(v, str) and v.strip() == "")
            if isblank.any():
                s = s.mask(isblank, np.nan)
                out[c] = s
            vals = s.dropna()
            if len(vals) and vals.map(lambda v: isinstance(v, str)).all() and vals.iloc[:20].str.contains(r"\d").all() and vals.iloc[:20].str.len().max() <= 34:
                f = date_format(vals.unique())
                if f:
                    out[c] = to_dates(s, f)
                    fmts[c] = f
    out.attrs["date_formats"] = fmts
    return out


def frame_of(sid: str) -> pd.DataFrame:
    ext = C.src_ext(sid)
    if ext in (".geojson", ".gpkg", ".gml", ".shp", ".kml"):
        g = R.geo(sid)
        fm = {}
        for c in g.columns:
            if c == "geometry" or not R._is_text(g[c]):
                continue
            s = g[c].astype(object)
            s = s.mask(s.map(lambda v: v is None or (isinstance(v, str) and v.strip() == "")), np.nan)
            vals = s.dropna()
            if len(vals) and vals.map(lambda v: isinstance(v, str)).all() and vals.iloc[:20].str.contains(r"\d").all() and vals.iloc[:20].str.len().max() <= 34:
                f = date_format(vals.unique())
                if f:
                    s = to_dates(s, f)
                    fm[c] = f
            g[c] = s
        g.attrs["date_formats"] = fm
        return g
    return typed(R.load(sid, raw=True))


# ------------------------------------------------------------------------------------------------ tables with coordinates
DERIVED: dict = {}                  # variable -> (source id, how the geometry is made, CRS) for tables that carry coordinates


def coordinate_columns(df: pd.DataFrame):
    """('lonlat' | 'xy' | 'wkt' | 'geojson' | 'latlon_text', columns) when a table carries coordinates, else None (from column names and values)."""
    names = {str(c): re.sub(r"[^a-z0-9]", "", str(c).lower()) for c in df.columns}
    num = {c: pd.to_numeric(df[c], errors="coerce") for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])}

    def find(pats):
        for p in pats:
            hit = [c for c in df.columns if re.fullmatch(p, names[str(c)]) and c in num]
            if hit:
                return hit[0]
        return None
    lon = find(["longitude", "lon", "long", "lng", "(geo|wgs84|gps|coord)?(longitude|lon|lng)(wgs84|dd|deg|decimal)?", ".*longitude.*", "x(wgs84|4326)"])
    lat = find(["latitude", "lat", "(geo|wgs84|gps|coord)?(latitude|lat)(wgs84|dd|deg|decimal)?", ".*latitude.*", "y(wgs84|4326)"])
    if lon is not None and lat is not None and num[lon].abs().max() <= 180 and num[lat].abs().max() <= 90 and num[lon].notna().sum() >= 2:
        return "lonlat", (lon, lat)
    for c in num:
        k = names[str(c)]
        for a, b in (("easting", "northing"), ("xcoord", "ycoord"), ("coordx", "coordy"), ("x", "y"), ("este", "norte"), ("hochwert", "rechtswert")):
            if a in k and (a != "x" or k.startswith("x") or k.endswith("x")):
                kb = (b + k[1:] if k.startswith("x") else k[:-1] + b) if a == "x" else k.replace(a, b, 1)
                mate = [d for d in num if names[str(d)] == kb and d != c]
                if mate:
                    x, y = (mate[0], c) if a == "hochwert" else (c, mate[0])
                    if num[x].notna().sum() >= 2 and num[x].abs().median() > 180:
                        return "xy", (x, y)
                    if num[x].notna().sum() >= 2 and num[x].abs().max() <= 180 and num[y].abs().max() <= 90 and num[x].dropna().map(lambda v: v % 1 != 0).mean() > 0.5:
                        return "lonlat", (x, y)
    for c in df.columns:
        v = df[c].dropna()
        if not len(v) or not isinstance(v.iloc[0], (str, dict)):
            continue
        h = v.iloc[: min(8, len(v))]
        if h.map(lambda t: isinstance(t, str) and bool(re.match(r"\s*(SRID=\d+;)?(MULTI)?(POINT|POLYGON|LINESTRING)\s*Z?\s*\(", t, re.I))).all():
            return "wkt", (c,)
        if h.map(lambda t: (isinstance(t, dict) and "coordinates" in t) or (isinstance(t, str) and t.lstrip().startswith("{") and '"coordinates"' in t)).all():
            return "geojson", (c,)
        if h.map(lambda t: isinstance(t, str) and bool(re.fullmatch(r"\s*\(?-?\d{1,2}\.\d+\s*,\s*-?\d{1,3}\.\d+\)?\s*", t))).all() and len(v) >= 3:
            return "latlon_text", (c,)
    return None


def layer_crs(x: float, y: float, sids, text: str = ""):
    """CRS of projected coordinates: the projected CRS of a layer of the same case that covers the point, else an EPSG code named in the text."""
    for s in sids:
        try:
            ext = C.src_ext(s)
            if ext in (".geojson", ".gpkg", ".gml", ".shp"):
                g = R.geo(s)
                crs, b = g.crs, g.total_bounds
            elif ext in (".tif", ".tiff"):
                r = R.raster(s)
                crs, b = r["crs"], r["bounds"]
            else:
                continue
            if crs is None:
                continue
            if not crs.is_geographic:
                w, h = b[2] - b[0], b[3] - b[1]
                if b[0] - 3 * w <= x <= b[2] + 3 * w and b[1] - 3 * h <= y <= b[3] + 3 * h:
                    return crs.to_string()
        except Exception:
            continue
    for m in re.findall(r"(?i)EPSG\s*:?\s*(\d{4,5})", text):
        if m not in ("4326", "4258", "4979"):
            return f"EPSG:{m}"
    return None


def derive_points(bind: list, context: str = "") -> list:
    """Adds '<table>_points' GeoDataFrame variables for tables that carry coordinates."""
    DERIVED.clear()
    out, used, sids = [], {v for v, _, _ in bind}, [s for _, _, ss in bind for s in ss]
    text = context
    for s in sids:
        if C.src_ext(s) in (".md", ".txt") and not C.is_gtfs_name(C.src_name(s)):
            try:
                text += " " + R.doc(s)[:6000]
            except Exception:
                pass
    for var, kind, ss in bind:
        out.append((var, kind, ss))
        if kind not in ("table", "geo") or C.src_path(ss[0]).stat().st_size > 60_000_000:
            continue
        try:
            df = frame_of(ss[0])
            for c in df.columns:
                if c == "geometry" or not R._is_text(df[c]):
                    continue
                v = df[c].dropna()
                big = v[v.map(lambda x: isinstance(x, (list, tuple)) and len(x) > 0)]
                name = f"{var}_{re.sub(r'[^0-9a-zA-Z]+', '_', str(c)).strip('_').lower()}"
                if len(big) and big.map(lambda x: all(isinstance(i, dict) for i in x)).all() and name not in used:
                    DERIVED[name] = (ss[0], "child", (c,), None, var)
                    used.add(name)
                    out.append((name, "table", ss))
            if kind != "table":
                continue
            cc = coordinate_columns(df)
            if not cc:
                continue
            how, cols = cc
            crs = "EPSG:4326"
            if how == "xy":
                crs = layer_crs(float(df[cols[0]].median()), float(df[cols[1]].median()), sids, text)
            if crs is None or f"{var}_points" in used:
                continue
            DERIVED[f"{var}_points"] = (ss[0], how, cols, crs, var)
            out.append((f"{var}_points", "geo", ss))
        except Exception:
            continue
    return out


def build_child(var: str) -> pd.DataFrame:
    """One row per item of a nested list column: scalar columns of the parent record, position in the list (item_no) and the fields of the item."""
    sid, _, (col,), _, _ = DERIVED[var]
    df = frame_of(sid)
    scal = [c for c in df.columns if c not in (col, "geometry") and not df[c].dropna().iloc[:50].map(lambda v: isinstance(v, (list, dict, tuple))).any()]
    rows = []
    for rec, items in zip(df[scal].to_dict("records"), df[col]):
        if isinstance(items, (list, tuple)):
            for k, it in enumerate(items, 1):
                rows.append({**rec, "item_no": k, **{(f"{col}.{a}" if a in rec else a): b for a, b in (it.items() if isinstance(it, dict) else [("value", it)])}})
    out = pd.DataFrame(rows)
    return typed(out.astype(object).where(out.notna(), "")) if len(out) else out


def build_points(var: str):
    """Frame of a derived variable: point geometry from coordinate columns (records without coordinates keep an empty geometry), or a child table."""
    if DERIVED[var][1] == "child":
        return build_child(var)
    import geopandas as gpd
    import shapely
    sid, how, cols, crs, _ = DERIVED[var]
    df = frame_of(sid)
    if how in ("lonlat", "xy"):
        x, y = (pd.to_numeric(df[c], errors="coerce") for c in cols)
        geom = [None if a != a or b != b else shapely.Point(a, b) for a, b in zip(x, y)]
    elif how == "wkt":
        geom = [shapely.from_wkt(re.sub(r"^\s*SRID=\d+;", "", t)) if isinstance(t, str) and t.strip() else None for t in df[cols[0]]]
    elif how == "geojson":
        from shapely.geometry import shape
        geom = []
        for t in df[cols[0]]:
            o = json.loads(t) if isinstance(t, str) and t.strip() else t
            geom.append(shape(o.get("geometry", o)) if isinstance(o, dict) and (o.get("coordinates") or o.get("geometry")) else None)
    else:
        geom = []
        for t in df[cols[0]]:
            m = re.findall(r"-?\d+\.\d+", t) if isinstance(t, str) else []
            geom.append(shapely.Point(float(m[1]), float(m[0])) if len(m) == 2 else None)
    return gpd.GeoDataFrame(df, geometry=geom, crs=crs)


# ------------------------------------------------------------------------------------------------ workbooks
class Workbook:
    """XLSX/ODS workbook. .sheets lists the sheet names; .get(sheet, row, col) reads a number by its labels."""

    def __init__(self, sid: str):
        self.sid, self.name = sid, C.src_name(sid)
        self.sheets = R.sheets(sid)
        self._cells = None

    @property
    def cells(self) -> pd.DataFrame:
        """Every numeric cell: sheet, cell, heading, block, row_label, col_label, value (stored), text (displayed)."""
        if self._cells is None:
            self._cells = R.tidy(self.sid)
        return self._cells.copy()

    def _sheet(self, sheet):
        if sheet in self.sheets:
            return sheet
        canon = lambda x: re.sub(r"[\s_.\-]+", "_", str(x).strip().lower())
        same = [x for x in self.sheets if canon(x) == canon(sheet)]
        if len(same) == 1:
            return same[0]
        near = closest(sheet, self.sheets)
        if len(near) == 1 or (near and _norm(near[0]) == _norm(sheet)):
            return near[0]
        raise KeyError(f"no sheet {sheet!r} in {self.name}; sheets: {self.sheets}")

    @staticmethod
    def _match(series, label):
        """Rows whose label matches: whole label, then one of its '|' parts, then prefix, then substring. A tuple must match part by part."""
        if isinstance(label, (tuple, list)):
            m = pd.Series(True, index=series.index)
            for x in label:
                m &= Workbook._match(series, x)
            return m
        if isinstance(label, float) and float(label).is_integer():
            label = int(label)
        s = series.fillna("").astype(str)
        uniq = {v: ([_norm(x) for x in str(v).split("|")], _norm(v)) for v in s.unique()}
        lab = _norm(label)
        raw = str(label).strip()
        for test in (lambda v: v.strip() == raw, lambda v: uniq[v][1] == lab, lambda v: lab in uniq[v][0], lambda v: any(p.startswith(lab + " ") for p in uniq[v][0] + [uniq[v][1]]),
                     lambda v: any(p.startswith(lab) for p in uniq[v][0] + [uniq[v][1]]) if lab else False, lambda v: lab in uniq[v][1] if lab else False):
            ok = {v for v in uniq if test(v)}
            if ok:
                return s.isin(ok)
        return pd.Series(False, index=series.index)

    def select(self, sheet, row=None, col=None, block=None, heading=None) -> pd.DataFrame:
        """Rows of .cells matching the labels. row may be a tuple when a row has several labels, e.g. ('2019', 'Total')."""
        sh = self._sheet(sheet)
        t = self.cells
        t = t[t["sheet"] == sh]
        if not len(t):
            raise KeyError(f"{self.name} sheet {sh!r} has no numeric cells; use .find(regex) or .grid({sh!r})")
        for arg, colname in ((block, "block"), (heading, "heading"), (row, "row_label"), (col, "col_label")):
            if arg is None:
                continue
            m = self._match(t[colname], arg)
            if not m.any():
                opts = [x for x in dict.fromkeys(t[colname].dropna().astype(str))]
                near = closest(arg if not isinstance(arg, (tuple, list)) else arg[0], opts)
                raise KeyError(f"{self.name} sheet {sh!r}: no {colname} like {arg!r}; closest: {near}; available: {opts[:30]}")
            t = t[m]
        return t

    def _value(self, r):
        if r["value"] != r["value"]:            # status marker instead of a number
            say(f"[{self.name} sheet {r['sheet']} cell {r['cell']}] {r['row_label']} / {str(r['col_label'])[:60]}: the cell shows {r['text']!r} (no number)")
            return float("nan")
        if DISPLAY_MODE["on"]:
            v = _num_text(r["text"])
            if v is not None:
                return v
        return float(r["value"])

    @flexible
    def get(self, sheet, row=None, col=None, block=None, heading=None) -> float:
        """Number at the crossing of a row label (or tuple of row labels) and a column label (col=None: the whole row; row=None: the whole column)."""
        if row is None and col is None:
            return self.table(sheet)
        if col is None:
            return self.row(sheet, row, block, heading)
        if row is None:
            return self.col(sheet, col, block, heading)
        t = self.select(sheet, row, col, block, heading)
        if len(t) > 1:
            self._unique(t, ("heading", "block", "row_label", "col_label"), f"row {row!r}, column {col!r}")
        r = t.iloc[0]
        v = self._value(r)
        self._note(r, v)
        return v

    def _note(self, r, v):
        msg = f"[{self.name} sheet {r['sheet']} cell {r['cell']}] {(str(r['block']) + ': ') if r['block'] and r['block'] != r['row_label'] else ''}{r['row_label']} / {str(r['col_label'])[:60]} = {v:.10g}"
        if str(r["text"]).strip() and str(r["text"]).replace(",", "") != f"{v:g}":
            msg += f" (stored {float(r['value']):.10g}, displayed {r['text']})"
        h = re.sub(r"\s+", " ", str(r["heading"] or "")).strip()
        if re.search(r"\(.+\)", h) and len(h) < 120:             # sheet heading carries the unit
            msg += f" [{h}]"
        LOG.append((self.sid, f"{self.name}, sheet {r['sheet']}, cell {r['cell']}", f"{r['row_label']} / {str(r['col_label'])[:60]} = {r['text'] or v}"))
        if msg not in READS and len(READS) < 40:
            READS.append(msg)

    def _unique(self, t, cols, what):
        """Refuse an ambiguous look-up and list the labels that would make it unique."""
        names = {"row_label": "row", "col_label": "col"}
        for c in cols:
            u = list(dict.fromkeys(t[c].fillna("").astype(str)))
            if len(u) > 1 and t["value"].nunique() > 1:
                show = [tuple(x.strip() for x in v.split("|")) if c in ("row_label", "col_label") and "|" in v else v for v in u[:12]]
                raise KeyError(f"{len(t)} cells of {self.name} sheet {t['sheet'].iloc[0]!r} match {what}; make it unique with {names.get(c, c)}= one of {show}")

    def _sheet_of(self, label, axis):
        """The sheet that has this row (axis 'row') or column (axis 'col') label, when the sheet was not given."""
        hits = []
        for sh in self.sheets:
            try:
                self.select(sh, label if axis == "row" else None, label if axis == "col" else None)
                hits.append(sh)
            except Exception:
                continue
        if not hits:
            near = closest(str(label), self.sheets)
            raise KeyError(f"{self.name}: {label!r} is neither a sheet nor a {axis} label" + (f"; closest sheets: {near[:4]}" if near else "")
                           + f"; call .{axis}(sheet, label) with a sheet from: {self.sheets[:40]}")
        if len(hits) > 1:
            say(f"[{self.name}] {axis} label {label!r} is in sheets {hits[:6]}: sheet {hits[0]!r} was used; give the sheet first to choose")
        return hits[0]

    def _is_sheet(self, sheet) -> bool:
        try:
            self._sheet(sheet)
            return True
        except Exception:
            return False

    def _block_grid(self, sheet, block=None, heading=None) -> pd.DataFrame:
        """All numbers of a sheet part (one heading or block) as a grid: index = row label, columns = column label."""
        t = self.select(sheet, None, None, block, heading)
        if t["heading"].nunique(dropna=False) > 1 and heading is None:
            self._unique(t, ("heading", "block"), "the whole sheet")
        g = t.assign(v=[self._value(r) for _, r in t.iterrows()]).pivot_table(index="row_label", columns="col_label", values="v", aggfunc="first", sort=False)
        LOG.append((self.sid, f"{self.name}, sheet {t['sheet'].iloc[0]} (cells {t['cell'].iloc[0]} to {t['cell'].iloc[-1]})", f"table {str(t['heading'].iloc[0])[:60]}"))
        say(f"[{self.name}] no row/column label was given: returned the whole table{' ' + repr(heading) if heading else ''} as a grid ({g.shape[0]} rows x {g.shape[1]} columns, by row and column label)")
        return g

    @flexible
    def row(self, sheet, row=None, block=None, heading=None) -> pd.Series:
        """All numbers of one row: Series indexed by column label."""
        if row is None:
            if self._is_sheet(sheet):
                return self._block_grid(sheet, block, heading)
            sheet, row = self._sheet_of(sheet, "row"), sheet
        try:
            t = self.select(sheet, row, None, block, heading)
        except KeyError as e:
            try:
                self.select(sheet, None, row, block, heading)
            except Exception:
                raise e from None
            say(f"[{self.name}] {row!r} is a column label: row() returned that column (Series indexed by row label); use .col(sheet, label) for columns")
            return self.col(sheet, row, block, heading)
        if t["row"].nunique() > 1 or t["heading"].nunique(dropna=False) > 1:
            self._unique(t, ("heading", "block", "row_label"), f"row {row!r}")
            t = t[t["row"] == t["row"].iloc[0]]
        LOG.append((self.sid, f"{self.name}, sheet {t['sheet'].iloc[0]}, row {t['row'].iloc[0]} (cells {t['cell'].iloc[0]} to {t['cell'].iloc[-1]})", f"row {t['row_label'].iloc[0]}"))
        READS.append(f"[{self.name} sheet {t['sheet'].iloc[0]} cells {t['cell'].iloc[0]} to {t['cell'].iloc[-1]}] row {t['row_label'].iloc[0]}")
        return pd.Series([self._value(r) for _, r in t.iterrows()], index=[str(x) for x in t["col_label"]], name=str(row))

    @flexible
    def col(self, sheet, col=None, block=None, heading=None) -> pd.Series:
        """All numbers of one column: Series indexed by row label."""
        if col is None:
            if self._is_sheet(sheet):
                return self._block_grid(sheet, block, heading)
            sheet, col = self._sheet_of(sheet, "col"), sheet
        try:
            t = self.select(sheet, None, col, block, heading)
        except KeyError as e:
            try:
                self.select(sheet, col, None, block, heading)
            except Exception:
                raise e from None
            say(f"[{self.name}] {col!r} is a row label: col() returned that row (Series indexed by column label); use .row(sheet, label) for rows")
            return self.row(sheet, col, block, heading)
        if t["col"].nunique() > 1:
            self._unique(t, ("heading", "block", "col_label"), f"column {col!r}")
        t = t[t["col"] == t["col"].iloc[0]]
        LOG.append((self.sid, f"{self.name}, sheet {t['sheet'].iloc[0]}, column {t['col'].iloc[0]} (cells {t['cell'].iloc[0]} to {t['cell'].iloc[-1]})", f"column {str(t['col_label'].iloc[0])[:60]}"))
        READS.append(f"[{self.name} sheet {t['sheet'].iloc[0]} cells {t['cell'].iloc[0]} to {t['cell'].iloc[-1]}] column {str(t['col_label'].iloc[0])[:60]}")
        return pd.Series([self._value(r) for _, r in t.iterrows()], index=[str(x) for x in t["row_label"]], name=str(col))

    @flexible
    def table(self, sheet, header_row=None) -> pd.DataFrame:
        """Sheet as a DataFrame with column names taken from header_row (detected when omitted); index = worksheet row number."""
        sh = self._sheet(sheet)
        hdr = header_row or header_row_of(self.sid, sh)
        df = R.table(self.sid, sh, header_row=hdr, values="display" if DISPLAY_MODE["on"] else "stored")
        if DISPLAY_MODE["on"]:
            for c in df.columns:
                col = df[c] if not isinstance(df[c], pd.DataFrame) else None
                if col is None:
                    continue
                nums = col.map(_num_text)
                if nums.notna().sum() >= 0.6 * max(1, col.notna().sum()):
                    df[c] = nums.where(nums.notna(), col)
        return df

    def __getitem__(self, sheet):
        return self.table(sheet)

    sheet_names = property(lambda self: self.sheets)

    def parse(self, sheet, **_):
        return self.table(sheet)

    def grid(self, sheet) -> pd.DataFrame:
        """Raw grid: columns A, B, ...; index = worksheet row numbers."""
        return R.grid(self.sid, self._sheet(sheet), values="display" if DISPLAY_MODE["on"] else "stored")

    def cell(self, sheet, addr):
        """Stored value of one cell, e.g. cell('Sheet1', 'H23')."""
        v = R.cell(self.sid, self._sheet(sheet), addr)
        LOG.append((self.sid, f"{self.name}, sheet {sheet}, cell {addr}", str(v)))
        return v

    def text(self, sheet, addr) -> str:
        """Displayed text of one cell."""
        v = R.cell_text(self.sid, self._sheet(sheet), addr)
        LOG.append((self.sid, f"{self.name}, sheet {sheet}, cell {addr}", str(v)))
        return v

    @flexible
    def find(self, pattern, sheet=None, n=15):
        """Cells whose text matches a regex: prints and returns [(sheet, 'B7', text)]."""
        hits = R.find_cells(self.sid, pattern, self._sheet(sheet) if sheet else None)[:n]
        seen = set()
        for sh, a, t in hits:
            if t in seen:
                continue
            seen.add(t)
            say(f"[{self.name} sheet {sh} cell {a}] {re.sub(chr(92) + 's+', ' ', t)[:300]}")
            LOG.append((self.sid, f"{self.name}, sheet {sh}, cell {a}", t[:160]))
        if not hits:
            say(f"no cell of {self.name} matches {pattern!r}")
        return hits


def header_row_of(sid, sheet) -> int:
    """Row with the most non-numeric labels followed by a row of data (first such row wins ties)."""
    cells = R._sheet_cells(sid)[sheet]
    rows = {}
    for (r, c), (v, t) in cells.items():
        rows.setdefault(r, {})[c] = v
    best, best_score = 1, -1
    order = sorted(rows)
    for i, r in enumerate(order[:40]):
        vals = rows[r].values()
        lab = sum(1 for v in vals if isinstance(v, str) or (isinstance(v, (int, float)) and float(v).is_integer() and 1900 <= v <= 2100))
        if lab < 2 or lab < 0.7 * len(rows[r]):
            continue
        nxt = rows.get(order[i + 1], {}) if i + 1 < len(order) else {}
        data = sum(1 for v in nxt.values() if isinstance(v, (int, float)))
        score = lab + (5 if data else 0)
        if score > best_score:
            best, best_score = r, score
    return best


# ------------------------------------------------------------------------------------------------ documents
def pdf_tables(sid: str) -> list:
    """Tables of a PDF with a text layer: dicts(page, caption, rows). Cell text is clipped from the cell boxes."""
    import fitz
    key = ("pdftables", sid)
    if key in R._CACHE:
        return R._CACHE[key]
    out = []
    doc = fitz.open(str(C.src_path(sid)))
    for pg in doc:
        try:
            found = pg.find_tables().tables
        except Exception:
            found = []
        if not found:
            continue
        caps = [(b[3], R.unlig(re.sub(r"\s+", " ", b[4]).strip())) for b in pg.get_text("blocks") if re.match(r"\s*(Table|Tab\.)\s*\w*\d+", b[4])]
        for tb in found:
            rows = [[R.unlig(re.sub(r"\s+", " ", pg.get_text("text", clip=fitz.Rect(c))).strip()) if c else "" for c in r.cells] for r in tb.rows]
            above = [c for c in caps if c[0] <= tb.bbox[1] + 3]
            cap = (max(above)[1] if above else (caps[0][1] if caps else ""))
            if "(continued)" in cap.lower() and out and out[-1]["rows"]:
                out[-1]["rows"].extend(rows[1:] if rows and rows[0] == out[-1]["rows"][0] else rows)
                out[-1]["pages"].append(pg.number + 1)
            else:
                out.append({"page": pg.number + 1, "pages": [pg.number + 1], "caption": cap, "rows": rows})
    R._CACHE[key] = out
    return out


class Document:
    """Text document. .find(regex) prints matching lines with their page/line; .text is the full text; .tables (PDF)."""

    def __init__(self, sid: str):
        self.sid, self.name = sid, C.src_name(sid)

    @property
    def text(self) -> str:
        if C.src_ext(self.sid) == ".json":
            return json.dumps(R.read_json(self.sid), ensure_ascii=False, indent=1)
        return R.doc(self.sid)

    @property
    def pages(self) -> list:
        return [t for _, t in R._doc_pages(self.sid)]

    def page(self, n: int) -> str:
        return R.page(self.sid, n)

    def search(self, pattern, n=12):
        return self.find(pattern, n=n)

    def __getitem__(self, k):
        """d[n] -> text of page n (1-based); d['text'] -> full text; d['regex'] -> matching lines."""
        if isinstance(k, int):
            return self.page(k if k > 0 else len(self.pages) + k + 1)
        if str(k).lower() in ("text", "content", "body", "full_text"):
            return self.text
        return self.find(str(k))

    def __len__(self):
        return len(self.pages)

    @property
    def lines(self) -> list:
        return self.text.splitlines()

    @flexible
    def find(self, pattern, n=12, context=1):
        """Print (and return) lines matching a regex, with neighbouring lines."""
        try:
            hits = R.grep(self.sid, pattern, context=context, max_hits=n)
        except re.error:
            hits = R.grep(self.sid, re.escape(pattern), context=context, max_hits=n)
        for h in hits:
            say(f"[{self.name} {h[:420]}]")
            LOG.append((self.sid, f"{self.name}, {h.split(':')[0]}", h.split(":", 1)[-1].strip()[:200]))
        if not hits:
            say(f"no line of {self.name} matches {pattern!r}")
        return hits

    @property
    def tables(self) -> list:
        """Tables of a PDF/HTML/DOCX as DataFrames (df.attrs['caption'], df.attrs['page']); numeric text columns are numbers."""
        key = ("doctables", self.sid)
        if key not in R._CACHE:
            res, ext = [], C.src_ext(self.sid)
            raw = []
            if ext == ".pdf":
                raw = [(t["rows"], t["caption"], t["page"]) for t in pdf_tables(self.sid)]
            elif ext in (".html", ".htm"):
                from bs4 import BeautifulSoup
                for tb in BeautifulSoup(C.read_text(C.src_path(self.sid)), "html.parser").find_all("table"):
                    rows = [[re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])] for tr in tb.find_all("tr")]
                    rows = [r for r in rows if r]
                    cap = tb.find("caption")
                    raw.append((rows, cap.get_text(" ", strip=True) if cap else "", None))
            elif ext == ".docx":
                import docx
                raw = [([[c.text.strip() for c in r.cells] for r in t.rows], "", None) for t in docx.Document(str(C.src_path(self.sid))).tables]
            for rows, cap, page in raw:
                if len(rows) < 2:
                    continue
                w = max(len(r) for r in rows)
                rows = [r + [""] * (w - len(r)) for r in rows]
                names = [h or f"col{i}" for i, h in enumerate(rows[0])]
                names = [x if x not in names[:i] else f"{x}_{i}" for i, x in enumerate(names)]
                df = pd.DataFrame(rows[1:], columns=names)
                for c in df.columns:
                    v = df[c].map(_num_text)
                    if v.notna().sum() and v.notna().sum() == (df[c].astype(str).str.strip() != "").sum():
                        df[c] = v
                df.attrs.update(caption=cap, page=page)
                res.append(df)
            R._CACHE[key] = res
        out = [d.copy() for d in R._CACHE[key]]
        for d in out:
            LOG.append((self.sid, f"{self.name}" + (f", physical page {d.attrs['page']}" if d.attrs.get("page") else "") + f", {d.attrs.get('caption') or 'table'}"[:80], "table"))
        return out


# ------------------------------------------------------------------------------------------------ rasters
class Raster:
    """Single-band raster. .array (float, nodata -> NaN), .crs, .res, .shape, .bounds, .nodata."""

    def __init__(self, sid: str):
        self.sid, self.name = sid, C.src_name(sid)
        self._r = None

    @property
    def r(self):
        if self._r is None:
            self._r = R.raster(self.sid)
        return self._r

    @property
    def array(self):
        a = self.r["array"].copy()
        nd = self.r["nodata"]
        if nd is not None and not (isinstance(nd, float) and math.isnan(nd)):
            a[a == nd] = np.nan
        return a

    values = data = property(lambda self: self.array)

    def read(self, *_, **__):
        return self.array

    crs = property(lambda self: self.r["crs"])
    transform = property(lambda self: self.r["transform"])
    nodata = property(lambda self: self.r["nodata"])
    res = property(lambda self: self.r["res"])
    shape = property(lambda self: self.r["shape"])
    bounds = property(lambda self: self.r["bounds"])
    tags = property(lambda self: self.r["tags"])

    def geometry(self, zone):
        """Zone (GeoDataFrame, GeoSeries, a row of a layer, shapely geometry) -> one geometry in the raster CRS."""
        import shapely
        if isinstance(zone, pd.Series) and "geometry" in zone.index and not hasattr(zone, "to_crs"):
            zone = zone["geometry"]                    # one row of a layer (its CRS is lost: recognised by the coordinates below)
        if hasattr(zone, "to_crs"):
            z = zone.to_crs(self.crs) if getattr(zone, "crs", None) is not None and zone.crs != self.crs else zone
            return shapely.union_all(list(z.geometry if hasattr(z, "geometry") else z))
        if isinstance(zone, shapely.geometry.base.BaseGeometry) and not zone.is_empty and self.crs is not None and not self.crs.is_geographic:
            b = zone.bounds
            rb = self.bounds
            deg = abs(b[0]) <= 180 and abs(b[2]) <= 180 and abs(b[1]) <= 90 and abs(b[3]) <= 90
            if deg and max(abs(float(x)) for x in rb) > 1000:
                import shapely.ops
                from pyproj import Transformer
                say(f"[{self.name}] the zone was in degrees and was reprojected to the raster CRS")
                return shapely.ops.transform(Transformer.from_crs(4326, self.crs, always_xy=True).transform, zone)
        return zone

    @flexible
    def mask(self, zone) -> np.ndarray:
        """True for pixels whose centre lies in the zone (boundary included, holes excluded)."""
        return R.mask_centres_in(self.r, self.geometry(zone))

    @property
    def pixel_area(self):
        """Area of each pixel in m2: one number for projected rasters, a 2-D array (geodesic) for lon/lat rasters."""
        if self.crs is not None and self.crs.is_geographic:
            return R.geodesic_pixel_areas(self.r)
        return abs(self.res[0] * self.res[1])

    def aligned(self, other) -> "Raster":
        """This raster resampled onto the grid of another raster (nearest value for classes, bilinear for measurements), so that arrays match cell by cell."""
        import rasterio
        from rasterio.warp import Resampling, reproject
        src = self.r
        u = np.unique(src["array"][~np.isnan(src["array"].astype(float))]) if src["array"].size < 50_000_000 else np.array([])
        classes = 0 < len(u) <= 60 and bool((u % 1 == 0).all())
        dst = np.full(other.shape, np.nan, dtype="float64")
        reproject(self.array.astype("float64"), dst, src_transform=self.transform, src_crs=self.crs, src_nodata=np.nan, dst_transform=other.transform, dst_crs=other.crs,
                  dst_nodata=np.nan, resampling=Resampling.nearest if classes else Resampling.bilinear)
        out = Raster(self.sid)
        out._r = dict(src, array=dst, transform=other.transform, crs=other.crs, nodata=None, res=other.res, shape=other.shape, bounds=other.bounds)
        out.name = f"{self.name} (resampled to the grid of {other.name})"
        say(f"[{self.name}] resampled to the grid of {other.name}: {other.shape[1]} x {other.shape[0]} cells of {other.res}")
        return out

    def continuous(self) -> bool:
        """True for measured values (heights, temperatures, ...), False for class codes (at most 60 whole-number values)."""
        a = self.r["array"]
        v = a[~np.isnan(a.astype(float))] if a.size <= 4_000_000 else a.ravel()[:: max(1, a.size // 4_000_000)]
        v = v[~np.isnan(v.astype(float))]
        if self.nodata is not None and not (isinstance(self.nodata, float) and math.isnan(self.nodata)):
            v = v[v != self.nodata]
        if not v.size:
            return False
        u = np.unique(v)
        return len(u) > 60 or not bool((u % 1 == 0).all())

    def stats(self, zone=None, **kw) -> dict:
        """Valid cells, mean, min, max, sum and area_m2 of the values, optionally inside a zone (pixel centres inside, boundary included)."""
        zone = next((kw.pop(k) for k in ("area", "geometry", "geom", "polygon", "gdf", "aoi", "mask") if k in kw), zone)
        a = self.array
        ok = ~np.isnan(a)
        if zone is not None:
            ok &= self.mask(zone)
        v = a[ok]
        pa = self.pixel_area
        area = float(v.size * pa) if np.isscalar(pa) else float(pa[ok].sum())
        LOG.append((self.sid, f"{self.name}, raster values" + (" inside the zone" if zone is not None else ""), f"{int(v.size)} valid cells"))
        nan = float("nan")
        return {"cells": int(v.size), "mean": float(v.mean()) if v.size else nan, "min": float(v.min()) if v.size else nan,
                "max": float(v.max()) if v.size else nan, "sum": float(v.sum()), "area_m2": area}

    def counts(self, zone=None, exclude=None, **kw) -> pd.DataFrame:
        """Pixels, area_m2 and share per value (nodata excluded; exclude = values to leave out), optionally inside a zone.
        Measured (continuous) values get one row of statistics instead: pixels, area_m2, mean, min, max, sum."""
        zone = next((kw.pop(k) for k in ("area", "geometry", "geom", "polygon", "gdf", "aoi", "mask") if k in kw), zone)
        exclude = next((kw.pop(k) for k in ("exclude_class", "exclude_classes", "exclude_values", "ignore") if k in kw), exclude)
        if exclude is None and self.continuous():
            st = self.stats(zone)
            say(f"[{self.name}] holds measured values, not classes: counts() gave one row of statistics (pixels, mean, min, max, sum); "
                f"for thresholds use the array, e.g. a = r.array; m = r.mask(zone); int(((a >= 2) & m).sum())")
            return pd.DataFrame([{"pixels": st["cells"], "area_m2": st["area_m2"], "mean": st["mean"], "min": st["min"], "max": st["max"], "sum": st["sum"]}])
        a = self.array
        ok = ~np.isnan(a)
        if exclude is not None:
            ok &= ~np.isin(a, list(exclude) if isinstance(exclude, (list, tuple, set, np.ndarray)) else [exclude])
        if zone is not None:
            ok &= self.mask(zone)
        pa = self.pixel_area
        pa = np.full(a.shape, pa) if np.isscalar(pa) else pa
        v, inv = np.unique(a[ok], return_inverse=True)
        df = pd.DataFrame({"value": v, "pixels": np.bincount(inv, minlength=len(v)), "area_m2": np.bincount(inv, weights=pa[ok], minlength=len(v))})
        df["pixel_share_%"] = 100 * df["pixels"] / max(df["pixels"].sum(), 1)
        df["area_share_%"] = 100 * df["area_m2"] / max(df["area_m2"].sum(), 1e-12)
        LOG.append((self.sid, f"{self.name}, raster values" + (" inside the zone" if zone is not None else ""), f"{int(df['pixels'].sum())} valid pixels"))
        return df

    def sample(self, x, y):
        """Value of the pixel containing point (x, y) in the raster CRS."""
        t = self.transform
        col, row = int(math.floor((x - t.c) / t.a)), int(math.floor((y - t.f) / t.e))
        return float(self.array[row, col]) if 0 <= row < self.shape[0] and 0 <= col < self.shape[1] else None


class PointCloud:
    """LAS/LAZ point cloud. .header (dict); .df = DataFrame x, y, z, classification, return_number, ... , withheld, overlap."""

    def __init__(self, sid: str):
        self.sid, self.name = sid, C.src_name(sid)

    @property
    def header(self) -> dict:
        return R.laz_header(self.sid)

    @property
    def df(self) -> pd.DataFrame:
        LOG.append((self.sid, f"{self.name}, point records", "point records"))
        return R.laz(self.sid)

    points = property(lambda self: self.df)

    @flexible
    def inside(self, geometry) -> pd.DataFrame:
        """DataFrame of the points inside or on a geometry (shapely geometry, GeoSeries or GeoDataFrame; layers are reprojected to the cloud CRS). Count with len()."""
        if hasattr(geometry, "geometry") or hasattr(geometry, "union_all"):
            g = geometry
            crs = self.header.get("crs") if isinstance(self.header, dict) else None
            try:
                if crs and getattr(g, "crs", None) is not None and g.crs != crs:
                    g = g.to_crs(crs)
            except Exception:
                pass
            g = g.geometry if hasattr(g, "geometry") and not hasattr(g, "union_all") else g
            geometry = g.union_all() if hasattr(g, "union_all") else g
        return R.points_in(self.df, geometry)


# ------------------------------------------------------------------------------------------------ 3D city models / BIM
class CityModel:
    """CityJSON pages merged. .objects = DataFrame (id, type, parents, children, attributes); .surfaces(id, lod); .metrics(lod)."""

    def __init__(self, sids: list):
        self.sids, self.sid = list(sids), sids[0]
        self.name = ", ".join(C.src_name(s) for s in sids)
        self._o = None

    @property
    def raw(self) -> dict:
        if self._o is None:
            self._o = R.cityjson_objects(*self.sids)
        return self._o

    @property
    def objects(self) -> pd.DataFrame:
        rows = []
        for oid, o in self.raw.items():
            r = {"id": oid, "type": o["type"], "n_parents": len(o["parents"]), "n_children": len(o["children"]),
                 "parent": o["parents"][0] if o["parents"] else None, "lods": ",".join(sorted({g["lod"] for g in o["geometry"]})), "n_pages": len(set(o["pages"]))}
            r.update({k: v for k, v in o["attributes"].items() if not isinstance(v, (list, dict))})
            rows.append(r)
        return pd.DataFrame(rows).set_index("id", drop=False).rename_axis(None)

    def _geom(self, oid, lod=None):
        o = self.raw[oid]
        gs = [g for g in o["geometry"] if lod is None or g["lod"] == str(lod)]
        if not gs:
            for ch in o["children"]:
                if ch in self.raw:
                    gs += [g for g in self.raw[ch]["geometry"] if lod is None or g["lod"] == str(lod)]
        if not gs:
            raise KeyError(f"{oid}: no geometry at lod {lod}; available: {sorted({g['lod'] for x in [oid] + list(o['children']) if x in self.raw for g in self.raw[x]['geometry']})}")
        return gs

    def _lod(self, lod):
        if lod is not None and str(lod) in {g["lod"] for o in self.raw.values() for g in o["geometry"]}:
            return str(lod)
        if lod is not None and str(lod) in self.raw:
            raise KeyError(f"{lod!r} is an object id, not a level of detail; levels: {sorted({g['lod'] for o in self.raw.values() for g in o['geometry']})}")
        return max({g["lod"] for o in self.raw.values() for g in o["geometry"]})

    @flexible
    def surfaces(self, oid, lod=None) -> pd.DataFrame:
        """One row per surface polygon of the object (or of its parts): semantic type, 3D area, plan (XY) area, tilt in degrees, zmin, zmax."""
        lod = self._lod(lod)
        rows = []
        for g in self._geom(oid, lod):
            for sem in (s for s in ("RoofSurface", "WallSurface", "GroundSurface", None)):
                polys = R.cityjson_surfaces(g, sem) if sem else [p for p in R.cityjson_surfaces(g) if not any(p is q for s2 in ("RoofSurface", "WallSurface", "GroundSurface") for q in R.cityjson_surfaces(g, s2))]
                for p in polys:
                    z = [v[2] for v in p[0]]
                    rows.append({"semantic": sem or "unlabelled", "area": R.surface_area(p), "plan_area": R.plan_area(p), "tilt": R.tilt_degrees(p), "zmin": min(z), "zmax": max(z)})
        LOG.append((self.sid, f"{self.name}, CityObject {oid}, lod {lod}", "surface geometry"))
        return pd.DataFrame(rows)

    @flexible
    def volume(self, oid, lod=None) -> float:
        """Enclosed volume (m3) of the solid(s) of the object at a level of detail."""
        lod = self._lod(lod)
        return float(sum(R.solid_volume(R.cityjson_surfaces(g)) for g in self._geom(oid, lod) if "Solid" in g["type"]))

    @flexible
    def metrics(self, lod=None, oid=None) -> pd.DataFrame:
        """Per top-level object at a level of detail: roof, wall and ground area, volume, zmin, zmax (index = object id)."""
        if lod is not None and str(lod) in self.raw:            # an object id was given
            lod, oid = None, str(lod)
        lod = self._lod(lod)
        rows = []
        for o1, o in self.raw.items():
            if o["parents"]:
                continue
            try:
                s = self.surfaces(o1, lod)
            except KeyError:
                continue
            by = s.groupby("semantic")["area"].sum()
            rf = s[s["semantic"] == "RoofSurface"]
            rows.append({"id": o1, "roof_area": by.get("RoofSurface", 0.0), "roof_area_flat": rf[rf["tilt"] < 10]["area"].sum(), "roof_area_sloped": rf[rf["tilt"] >= 10]["area"].sum(),
                         "max_roof_tilt": rf["tilt"].max(), "wall_area": by.get("WallSurface", 0.0), "ground_area": by.get("GroundSurface", 0.0),
                         "volume": self.volume(o1, lod), "zmin": s["zmin"].min(), "zmax": s["zmax"].max()})
        d = pd.DataFrame(rows).set_index("id", drop=False).rename_axis(None)
        return d.loc[[oid]] if oid is not None else d


class IfcModel:
    """IFC building model. .header, .storeys, .spaces, .elements('IfcDoor'), .shape(space_name)."""

    def __init__(self, sid: str):
        self.sid, self.name = sid, C.src_name(sid)

    header = property(lambda self: Info(R.ifc_header(self.sid)))
    storeys = property(lambda self: R.ifc_storeys(self.sid))

    @property
    def file(self):
        return R._ifc(self.sid)

    @property
    def spaces(self) -> pd.DataFrame:
        LOG.append((self.sid, f"{self.name}, IfcSpace entities", "space names and property sets"))
        d = R.ifc_spaces(self.sid)
        return R._infer(d.astype(object).where(d.notna(), None))

    @flexible
    def elements(self, ifc_type: str) -> pd.DataFrame:
        """One row per entity of a type: GlobalId, Name, storey and 'Pset.Property' columns."""
        import ifcopenshell.util.element as E
        rows = []
        for e in self.file.by_type(ifc_type):
            c = E.get_container(e)
            r = {"GlobalId": getattr(e, "GlobalId", None), "Name": getattr(e, "Name", None), "type": e.is_a(), "storey": c.Name if c is not None else None}
            for pset, props in E.get_psets(e).items():
                r.update({f"{pset}.{k}": v for k, v in props.items() if k != "id"})
            rows.append(r)
        LOG.append((self.sid, f"{self.name}, {ifc_type} entities", f"{len(rows)} entities"))
        d = pd.DataFrame(rows)
        return R._infer(d.astype(object).where(d.notna(), None)) if len(d) else d

    def counts(self) -> pd.Series:
        return pd.Series([e.is_a() for e in self.file.by_type("IfcProduct")]).value_counts()

    @flexible
    def shape(self, space_name: str) -> dict:
        """World-coordinate geometry of an IfcSpace in metres: zmin, zmax, footprint (shapely), footprint_area, bbox, bbox_area."""
        d = R.ifc_space_shape(self.sid, space_name)
        LOG.append((self.sid, f"{self.name}, IfcSpace {space_name} Body geometry", f"footprint {d['footprint_area']:.2f} m2, z {d['zmin']:.2f}-{d['zmax']:.2f}"))
        return Info({k: v for k, v in d.items() if k != "verts"})

    @property
    def space_shapes(self) -> pd.DataFrame:
        """Geometry of every IfcSpace: Name, storey, footprint_area, bbox_area, zmin, zmax (metres)."""
        sp = R.ifc_spaces(self.sid)
        rows = []
        for r in sp.itertuples():
            try:
                d = R.ifc_space_shape(self.sid, r.Name)
                rows.append({"Name": r.Name, "storey": getattr(r, "storey", None), **{k: d[k] for k in ("footprint_area", "bbox_area", "zmin", "zmax") if k in d}})
            except Exception:
                pass
        LOG.append((self.sid, f"{self.name}, IfcSpace Body geometry", f"{len(rows)} spaces"))
        return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ databases, feeds
class Database:
    """SQLite database. .tables; .query(sql) -> DataFrame; property graphs: .nodes(label), .edges(relationship_type)."""

    def __init__(self, sid: str):
        self.sid, self.name = sid, C.src_name(sid)
        self.tables = R.sql(sid, "select name from sqlite_master where type in ('table','view')")["name"].tolist()

    def query(self, q: str) -> pd.DataFrame:
        LOG.append((self.sid, f"{self.name}, SQL query", re.sub(r"\s+", " ", q)[:160]))
        return R.sql(self.sid, q)

    def table(self, name: str) -> pd.DataFrame:
        return self.query(f'select * from "{name}"')

    def count_nodes(self, *labels) -> int:
        """Number of nodes that carry all the given labels."""
        d = R.graph_nodes(self.sid)
        return int(d["labels"].map(lambda ls: all(x in ls for x in labels)).sum())

    @staticmethod
    def _filter(d, kw):
        for k, v in kw.items():
            c = next((x for x in (k, f"p.{k}", k.replace("_", "")) if x in d.columns), None) or next((x for x in d.columns if x.lower().replace("p.", "") == k.lower()), None)
            if c is None:
                raise KeyError(f"no column or property {k!r}; columns: {list(d.columns)[:30]}")
            vals = list(v) if isinstance(v, (list, tuple, set, pd.Series)) else [v]
            d = d[d[c].astype(str).isin([str(x) for x in vals])]
        return d

    def nodes(self, label=None, **kw) -> pd.DataFrame:
        """Nodes as DataFrame (node_id, original_id, labels, properties as 'p.<key>'); filters by property: nodes('Building', name='X')."""
        for a in ("labels", "node_label", "type", "node_type"):
            label = kw.pop(a, label)
        LOG.append((self.sid, f"{self.name}, nodes" + (f" with label {label}" if label else ""), "node records"))
        return self._filter(R.graph_nodes(self.sid, label), kw)

    def _ends(self, e: pd.DataFrame) -> pd.DataFrame:
        """Edges with the labels ('A,B') and the name of both end nodes: start_labels, start_name, end_labels, end_name."""
        n = R.graph_nodes(self.sid)
        nc = next((c for c in ("p.name", "p.naam", "p.Name", "p.title", "p.label", "p.nom", "p.bezeichnung") if c in n.columns), None)
        lab = dict(zip(n["node_id"], n["labels"].map(lambda x: ",".join(x) if isinstance(x, list) else str(x))))
        name = dict(zip(n["node_id"], n[nc])) if nc else {}
        e = e.copy()
        for side in ("start", "end"):
            e[f"{side}_labels"] = e[f"{side}_node_id"].map(lab)
            if nc:
                e[f"{side}_name"] = e[f"{side}_node_id"].map(name)
        return e

    def edges(self, rel=None, **kw) -> pd.DataFrame:
        """Relationships as DataFrame (start_node_id, end_node_id, relationship_type, properties as 'p.<key>', and start_labels, start_name,
        end_labels, end_name of the two end nodes); filters: edges('NEAR', start_node_id=...)."""
        for a in ("type", "rel_type", "relationship", "relationship_type", "edge_type", "relation", "label"):
            rel = kw.pop(a, rel)
        LOG.append((self.sid, f"{self.name}, edges" + (f" of type {rel}" if rel else ""), "edge records"))
        return self._filter(self._ends(R.graph_edges(self.sid, rel)), kw)

    relationships = edges

    def pairs(self, rel=None, **kw) -> pd.DataFrame:
        """One row per edge with both end nodes: start_node_id, start_labels ('A,B'), 'start.<property>', relationship_type, end_node_id, end_labels,
        'end.<property>', edge properties 'p.<key>'. Filters like edges(): pairs('LOCATED_IN')."""
        for a in ("type", "rel_type", "relationship", "relationship_type", "edge_type", "relation", "label"):
            rel = kw.pop(a, rel)
        e = R.graph_edges(self.sid, rel).drop(columns=["properties_json"], errors="ignore")
        n = R.graph_nodes(self.sid)
        ids = set(e["start_node_id"]) | set(e["end_node_id"])
        n = n[n["node_id"].isin(ids)]
        props = [c for c in n.columns if str(c).startswith("p.") and n[c].notna().any()]
        base = n[["node_id", "labels"] + props].assign(labels=n["labels"].map(lambda x: ",".join(x) if isinstance(x, list) else str(x)))
        st = base.rename(columns={"node_id": "start_node_id", "labels": "start_labels", **{c: "start." + c[2:] for c in props}})
        en = base.rename(columns={"node_id": "end_node_id", "labels": "end_labels", **{c: "end." + c[2:] for c in props}})
        out = e.merge(st, on="start_node_id", how="left").merge(en, on="end_node_id", how="left")
        LOG.append((self.sid, f"{self.name}, edges" + (f" of type {rel}" if rel else "") + " with their end nodes", "edge records"))
        for k, v in list(kw.items()):
            c = next((x for x in (k, f"start.{k}", f"end.{k}", f"p.{k}") if x in out.columns), None)
            if c is None:
                raise KeyError(f"no column {k!r}; columns: {list(out.columns)[:40]}")
            out = out[out[c].astype(str).isin([str(x) for x in (v if isinstance(v, (list, tuple, set)) else [v])])]
        return out


class Feed(R.GTFS):
    """GTFS feed. .stops, .routes, .trips, .stop_times, .calendar, ... are DataFrames of exact text."""

    def __init__(self, *sids):
        super().__init__(*sids)
        self.sids, self.sid = list(sids), sids[0]
        self.name = ", ".join(C.src_name(s) for s in sids)

    def __getattr__(self, item):
        if item.startswith("_") or item == "members":
            raise AttributeError(item)
        if item in self.members:
            return self.table(item)
        raise AttributeError(f"this feed has no table {item!r}; tables: {sorted(self.members)}")

    @property
    def tables(self) -> list:
        return sorted(self.members)

    def table(self, name):
        d = super().table(name)
        sid, m = self.members[name.replace(".txt", "")][0]
        LOG.append((sid, f"{C.src_name(sid)}" + (f", {m}" if m else ""), f"GTFS table {name}"))
        return d


class ScannedImage:
    """Scanned image without a text layer. .ocr = DataFrame of text items read by non-generative OCR with pixel boxes."""

    def __init__(self, sid: str):
        self.sid, self.name = sid, C.src_name(sid)

    @property
    def ocr(self) -> pd.DataFrame:
        return R.image_ocr(self.sid)

    def find(self, pattern, n=12):
        d = self.ocr
        m = d[d["text"].astype(str).str.contains(pattern, case=False, regex=True, na=False)].head(n)
        for r in m.itertuples():
            say(f"[{self.name} x {r.x0:.0f}-{r.x1:.0f} y {r.y0:.0f}-{r.y1:.0f} px] {r.text}")
            LOG.append((self.sid, f"{self.name}, OCR text at x {r.x0:.0f}-{r.x1:.0f} px, y {r.y0:.0f}-{r.y1:.0f} px", str(r.text)))
        if not len(m):
            say(f"no OCR text of {self.name} matches {pattern!r}")
        return m


    def near(self, text, n=8) -> pd.DataFrame:
        """OCR items closest to the item that matches a text (the match itself first): text, conf, distance_px."""
        d = self.ocr
        if not len(d):
            return d
        low = d["text"].astype(str).str.lower()
        k = str(text).lower()
        sc = low.map(lambda t: 1.0 if k == t else 0.95 if k in t else difflib.SequenceMatcher(None, k, t).ratio())
        i = sc.idxmax()
        if sc[i] < 0.72:
            say(f"no OCR text of {self.name} resembles {text!r}; closest: {d.loc[sc.nlargest(3).index, 'text'].tolist()}")
            return d.head(0)
        m = d.loc[i]
        cx, cy = (m["x0"] + m["x1"]) / 2, (m["y0"] + m["y1"]) / 2
        dist = np.hypot((d["x0"] + d["x1"]) / 2 - cx, (d["y0"] + d["y1"]) / 2 - cy)
        out = d.assign(distance_px=dist.round(0)).nsmallest(n + 1, "distance_px")[["text", "conf", "distance_px", "x0", "y0", "x1", "y1"]]
        say(f"[{self.name} near {m['text']!r} at x {m['x0']:.0f}-{m['x1']:.0f} y {m['y0']:.0f}-{m['y1']:.0f} px] " + "; ".join(f"{t} ({int(dd)} px away)" for t, dd in zip(out["text"].iloc[1:], out["distance_px"].iloc[1:])))
        LOG.append((self.sid, f"{self.name}, OCR text at x {m['x0']:.0f}-{m['x1']:.0f} px, y {m['y0']:.0f}-{m['y1']:.0f} px", "; ".join(out["text"].astype(str))[:200]))
        return out


# ------------------------------------------------------------------------------------------------ source kinds and bindings
DOC_EXT = {".pdf", ".html", ".htm", ".md", ".docx", ".rtf"}
IMG_EXT = {".jpg", ".jpeg", ".png"}


def kind_of(sid: str) -> str:
    """File-format kind of a source (from its extension and, for JSON/TXT/XML, its structure)."""
    ext, name = C.src_ext(sid), C.src_name(sid)
    if ext in (".csv", ".tsv"):
        return "table"
    if ext == ".txt":
        return "gtfs" if C.is_gtfs_name(name) else "doc"
    if ext in (".geojson", ".gpkg", ".gml", ".shp", ".kml"):
        return "geo"
    if ext in (".xlsx", ".xlsm", ".ods", ".xls"):
        return "workbook"
    if ext in (".tif", ".tiff"):
        return "raster"
    if ext in (".laz", ".las"):
        return "laz"
    if ext in (".sqlite", ".db", ".sqlite3"):
        return "sqlite"
    if ext == ".ifc":
        return "ifc"
    if ext in IMG_EXT:
        return "image"
    if ext == ".zip":
        return "gtfs" if any(Path(m).stem in ("stops", "stop_times", "trips") for m in R.zip_members(sid)) else "zip"
    if ext == ".json":
        head = C.src_path(sid).open("rb").read(400_000).decode("utf-8", "replace")
        if '"CityObjects"' in head or '"CityJSON' in head:
            return "cityjson"
        try:
            obj = R.read_json(sid)
        except Exception:
            return "doc"
        if isinstance(obj, dict) and obj.get("type") == "FeatureCollection":
            return "geo"
        recs = R._json_records(obj)
        if recs and isinstance(recs[0], dict) and len(recs) >= 2:
            return "table"
        return "json"
    if ext in (".xml", ".xsd"):
        head = C.src_path(sid).open("rb").read(4000).decode("utf-8", "replace")
        return "netex" if "netex" in head.lower() else "doc"
    return "doc"


def var_name(sid: str, used: set) -> str:
    stem = re.sub(r"[^0-9a-zA-Z]+", "_", Path(C.src_name(sid)).stem).strip("_").lower() or "data"
    v = re.sub(r"_+", "_", stem)[:30].strip("_")
    if v[0].isdigit():
        v = "f_" + v
    if v in used or v in RESERVED:
        v = f"{v}_{C.src_ext(sid).lstrip('.')}"
    while v in used:
        v += "_2"
    used.add(v)
    return v


RESERVED = {"gtfs", "pd", "np", "gpd", "re", "json", "math", "os", "city", "print", "open", "list", "dict", "set", "str", "int", "float", "data", "table", "box", "date"}


def bindings(sids: list) -> list:
    """[(variable, kind, [source ids])] for the sources of a case (GTFS members and CityJSON pages are merged)."""
    used, out, gtfs, city = set(), [], [], []
    for s in sids:
        k = kind_of(s)
        if k == "gtfs":
            gtfs.append(s)
        elif k == "cityjson":
            city.append(s)
        else:
            out.append((var_name(s, used), k, [s]))
    if gtfs:
        out.append(("gtfs", "gtfs", gtfs))
    if city:
        out.append(("city", "cityjson", city))
    return out


def build(kind: str, sids: list):
    s = sids[0]
    if kind == "table":
        return frame_of(s)
    if kind == "geo":
        return frame_of(s)
    if kind == "workbook":
        return Workbook(s)
    if kind == "raster":
        return Raster(s)
    if kind == "laz":
        return PointCloud(s)
    if kind == "sqlite":
        return Database(s)
    if kind == "ifc":
        return IfcModel(s)
    if kind == "cityjson":
        return CityModel(sids)
    if kind == "gtfs":
        return Feed(*sids)
    if kind == "netex":
        return R.netex_tables(s)
    if kind == "image":
        return ScannedImage(s)
    if kind == "json":
        return R.read_json(s)
    if kind == "zip":
        return R.zip_members(s)
    return Document(s)
