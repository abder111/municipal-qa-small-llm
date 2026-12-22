"""Deterministic helper library exposed to model-written analysis code.

Everything here is ordinary parsing / arithmetic / GIS code. No generative model is invoked.
Functions keep native values and record locators so answers can cite sources.
"""
from __future__ import annotations

import io
import json
import math
import re
import sqlite3
import zipfile
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


def _is_text(s) -> bool:
    """Object or pandas string dtype (pandas 3 reads text columns as StringDtype)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)

import common as C

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)

_CACHE: dict = {}


def _sid(x) -> str:
    """Accept a Source_ID, an original filename or a path fragment and return the Source_ID."""
    if isinstance(x, str) and x in C.manifest():
        return x
    name = str(x)
    hits = [s for s, r in C.manifest().items() if r["Original_File"] == name or r["File"].endswith(name)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"{name!r} matches several sources {hits}; pass the Source_ID")
    raise KeyError(f"Unknown source {x!r}")


def path(src) -> Path:
    return C.src_path(_sid(src))


# =============================================================== tables
def _read_delimited(p: Path, raw: bool):
    text, _enc = C.decode_bytes(p.read_bytes())
    delim = C.sniff_delimiter(text[:5000])
    import csv
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    rows, lines = [], []
    header = None
    for rec in reader:
        if header is None:
            header = rec
            continue
        rows.append(rec)
        lines.append(reader.line_num)  # physical line where the record ends (header = line 1)
    width = len(header)
    rows = [r + [""] * (width - len(r)) if len(r) < width else r[:width] for r in rows]
    df = pd.DataFrame(rows, columns=header, dtype=object)
    df.index = pd.Index(lines, name="line")
    if not raw:
        df = _infer(df)
    return df


def _infer(df: pd.DataFrame) -> pd.DataFrame:
    """Convert columns that are fully numeric (blank -> NaN) to numbers; keep text otherwise."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if not _is_text(s):
            continue
        is_str = s.map(type) == str
        if is_str.all():
            st = s.str.strip()
            blank = st == ""
            nonblank = st[~blank]
            if len(nonblank) == 0:
                out[c] = st.mask(blank, np.nan)
                continue
            if nonblank.str.match(r"^0\d").any():
                continue
            num = pd.to_numeric(nonblank, errors="coerce")
            if num.notna().all():
                out[c] = pd.to_numeric(st.mask(blank, np.nan), errors="coerce")
            elif nonblank.str.fullmatch(r"-?\d+(,\d+)?").all() and nonblank.str.contains(",").any():
                # decimal-comma numbers (e.g. '158,006362672322', '11,00')
                out[c] = pd.to_numeric(st.mask(blank, np.nan).str.replace(",", ".", regex=False), errors="coerce")
            continue
        vals = s.dropna()
        vals = vals[vals.map(lambda v: not (isinstance(v, str) and v.strip() == ""))]
        if len(vals) and vals.map(lambda v: isinstance(v, (int, float, bool, np.integer, np.floating))).all():
            out[c] = pd.to_numeric(s.map(lambda v: np.nan if (v is None or (isinstance(v, str) and v.strip() == "")) else v), errors="coerce")
    return out


def _json_records(obj):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("records", "results", "data", "features", "items", "rows"):
            if isinstance(obj.get(key), list):
                return obj[key]
    return None


def load(src, sheet=None, raw: bool = False) -> pd.DataFrame:
    """Load a tabular source as a DataFrame.

    CSV/TXT: index = physical CSV line number (header is line 1). raw=True keeps every cell as the
    exact source string ('' for blank). JSON record lists: one row per record, nested dicts flattened
    with '.', JSON null -> None/NaN, index = 0-based record position. XLSX/ODS: the worksheet grid with
    Excel column letters (A, B, ...) as columns and worksheet row numbers as index (use table()).
    GeoJSON/GPKG/GML: attribute table plus 'geometry'.
    """
    sid = _sid(src)
    key = ("load", sid, sheet, raw)
    if key in _CACHE:
        return _CACHE[key].copy()
    p = C.src_path(sid)
    ext = C.src_ext(sid)
    if ext in (".csv", ".txt", ".tsv"):
        rk = ("load", sid, sheet, True)
        if not raw and rk in _CACHE:
            df = _infer(_CACHE[rk])
        else:
            df = _read_delimited(p, raw)
    elif ext in (".xlsx", ".xlsm", ".xls", ".ods"):
        df = grid(sid, sheet, values="stored")
    elif ext == ".json":
        obj = json.loads(C.read_text(p))
        if isinstance(obj, dict) and obj.get("type") == "FeatureCollection" and "features" in obj and obj["features"] and "properties" in obj["features"][0]:
            df = geo(sid)
        else:
            recs = _json_records(obj)
            if recs is None:
                raise ValueError("JSON is not a list of records; use read_json(src)")
            df = pd.json_normalize(recs, max_level=1) if recs and isinstance(recs[0], dict) else pd.DataFrame({"value": recs})
            df.index.name = "record"
            if not raw:
                df = _infer(df.astype(object).where(pd.notna(df), None))
    elif ext in (".geojson", ".gpkg", ".gml", ".shp"):
        df = geo(sid)
    else:
        raise ValueError(f"load() does not handle {ext}; see the source card for the right helper")
    _CACHE[key] = df
    return df.copy()


def read_json(src):
    """Parse a JSON source and return the Python object."""
    return json.loads(C.read_text(path(src)))


def zip_members(src) -> list:
    return [i.filename for i in zipfile.ZipFile(path(src)).infolist()]


def load_zip_member(src, member: str, raw: bool = False) -> pd.DataFrame:
    """Load a CSV/TXT member of a ZIP source (e.g. a GTFS archive). Index = physical line number."""
    sid = _sid(src)
    key = ("zip", sid, member, raw)
    if key in _CACHE:
        return _CACHE[key].copy()
    data = zipfile.ZipFile(C.src_path(sid)).read(member)
    tmp = Path(C.CACHE_DIR) / "tmp_zip"
    tmp.mkdir(parents=True, exist_ok=True)
    f = tmp / f"{sid}__{member.replace('/', '_')}"
    f.write_bytes(data)
    df = _read_delimited(f, raw)
    _CACHE[key] = df
    return df.copy()


# =============================================================== spreadsheets
def _col_letter(n: int) -> str:
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _col_index(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        n = n * 26 + ord(ch) - 64
    return n


def _ods_parse(p: Path):
    """Return {sheet: {(row, col): (stored_value, display_text)}} for an ODS file."""
    from lxml import etree
    ns = {
        "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
        "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
        "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    }
    T = "{%s}" % ns["table"]
    O = "{%s}" % ns["office"]
    root = etree.fromstring(zipfile.ZipFile(p).read("content.xml"))
    out = {}
    for tbl in root.iter(T + "table"):
        name = tbl.get(T + "name")
        cells = {}
        r = 0
        for row in tbl.iter(T + "table-row"):
            rrep = int(row.get(T + "number-rows-repeated", "1"))
            items = []
            c = 0
            for cell in row:
                if cell.tag not in (T + "table-cell", T + "covered-table-cell"):
                    continue
                crep = int(cell.get(T + "number-columns-repeated", "1"))
                vtype = cell.get(O + "value-type")
                text = "\n".join("".join(t.itertext()) for t in cell.iter("{%s}p" % ns["text"]))
                if vtype in ("float", "percentage", "currency"):
                    stored = float(cell.get(O + "value"))
                elif vtype == "date":
                    stored = cell.get(O + "date-value")
                elif vtype == "time":
                    stored = cell.get(O + "time-value")
                elif vtype == "boolean":
                    stored = cell.get(O + "boolean-value")
                else:
                    stored = text if text != "" else None
                if stored is not None or text:
                    for k in range(min(crep, 200)):
                        items.append((c + k + 1, stored, text))
                c += crep
            if items:
                for k in range(min(rrep, 50)):
                    for (cc, stored, text) in items:
                        cells[(r + k + 1, cc)] = (stored, text)
            r += rrep
        out[name] = cells
    return out


def _xlsx_parse(p: Path):
    import openpyxl
    wb = openpyxl.load_workbook(p, data_only=True)
    out = {}
    for ws in wb.worksheets:
        cells = {}
        for row in ws.iter_rows():
            for cell in row:
                v = cell.value
                if v is None:
                    continue
                cells[(cell.row, cell.column)] = (v, _format_display(v, cell.number_format))
        out[ws.title] = cells
    return out


def _format_display(v, fmt: str):
    """Approximate the text a spreadsheet shows for a stored value and number format."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if fmt in (None, "General"):
        return f"{v:.10g}" if isinstance(v, float) else str(v)
    f = fmt.split(";")[0]
    pct = "%" in f
    m = re.search(r"0(?:\.(0+))?", f.replace("#", ""))
    dec = len(m.group(1)) if m and m.group(1) else 0
    val = v * 100 if pct else v
    s = f"{val:,.{dec}f}" if "," in f else f"{val:.{dec}f}"
    return s + ("%" if pct else "")


@lru_cache(maxsize=16)
def _sheet_cells(sid: str):
    p = C.src_path(sid)
    return _ods_parse(p) if C.src_ext(sid) == ".ods" else _xlsx_parse(p)


def sheets(src) -> list:
    """Sheet names of an XLSX/ODS workbook, in order."""
    return list(_sheet_cells(_sid(src)).keys())


def cell(src, sheet, addr: str):
    """Stored value of a worksheet cell, e.g. cell('SRC_x', 'Sheet1', 'H23')."""
    m = re.match(r"([A-Za-z]+)(\d+)$", addr.strip())
    r, c = int(m.group(2)), _col_index(m.group(1))
    return _sheet_cells(_sid(src))[sheet].get((r, c), (None, ""))[0]


def cell_text(src, sheet, addr: str) -> str:
    """Displayed (formatted) text of a worksheet cell."""
    m = re.match(r"([A-Za-z]+)(\d+)$", addr.strip())
    r, c = int(m.group(2)), _col_index(m.group(1))
    return _sheet_cells(_sid(src))[sheet].get((r, c), (None, ""))[1]


def grid(src, sheet=None, values: str = "stored") -> pd.DataFrame:
    """Worksheet as a grid: columns are letters A, B, ...; index is the worksheet row number.
    values='stored' gives stored cell values; values='display' gives the formatted text."""
    sid = _sid(src)
    allc = _sheet_cells(sid)
    if sheet is None:
        sheet = next(iter(allc))
    cells = allc[sheet]
    if not cells:
        return pd.DataFrame()
    maxr = max(r for r, _ in cells)
    maxc = max(c for _, c in cells)
    k = 0 if values == "stored" else 1
    data = [[cells.get((r, c), (None, None))[k] for c in range(1, maxc + 1)] for r in range(1, maxr + 1)]
    df = pd.DataFrame(data, columns=[_col_letter(c) for c in range(1, maxc + 1)], index=range(1, maxr + 1))
    df.index.name = "row"
    return df


def find_cells(src, pattern: str, sheet=None) -> list:
    """Search every sheet (or one) for cells whose displayed text matches a regex (case-insensitive).
    Returns [(sheet, 'B12', text)]."""
    sid = _sid(src)
    rx = re.compile(pattern, re.I)
    out = []
    for sh, cells in _sheet_cells(sid).items():
        if sheet and sh != sheet:
            continue
        for (r, c), (v, t) in sorted(cells.items()):
            txt = t if t not in (None, "") else ("" if v is None else str(v))
            if rx.search(txt):
                out.append((sh, f"{_col_letter(c)}{r}", txt))
    return out


def tidy(src, sheet=None) -> pd.DataFrame:
    """Long table of every numeric data cell in a workbook. Columns: sheet, cell, row, col, title,
    block, row_label, col_label, value (stored), text (displayed).
    row_label = nearest label cell to the left in the same row (text, or a year in the first column);
    col_label = nearest header label above in the same column; block = nearest text label left of the
    column in that header row (e.g. a region heading a sub-table); title = first text cell of the sheet."""
    sid = _sid(src)
    key = ("tidy", sid, sheet)
    if key in _CACHE:
        return _CACHE[key].copy()

    def is_num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def disp(v, t):
        if t not in (None, ""):
            return str(t)
        if v is None:
            return ""
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)

    def yearlike(v):
        return is_num(v) and float(v).is_integer() and 1900 <= v <= 2100

    recs = []
    for sh, cells in _sheet_cells(sid).items():
        if (sheet and sh != sheet) or not cells:
            continue
        rows = {}
        for (r, c), (v, t) in cells.items():
            rows.setdefault(r, {})[c] = (v, t)
        label = {}
        for r, cs in rows.items():
            cols = sorted(cs)
            for i, c in enumerate(cols):
                v, t = cs[c]
                is_label = (not is_num(v)) or (yearlike(v) and i == 0 and len(cols) > 1)
                label[(r, c)] = is_label
        data_rows = {r for r, cs in rows.items() if any(is_num(v) and not yearlike(v) for (v, t) in cs.values())}
        sorted_rows = sorted(rows)
        header_rows = set()
        for i, r in enumerate(sorted_rows):
            cs = rows[r]
            if len(cs) < 2:
                continue
            lab = sum(1 for c, (v, t) in cs.items() if (not is_num(v)) or yearlike(v))
            if lab < 0.6 * len(cs):
                continue
            years = sum(1 for (v, t) in cs.values() if yearlike(v))
            nxt = next((rr for rr in sorted_rows[i + 1:] if rows[rr]), None)
            below = sum(1 for c in cs if nxt is not None and c in rows[nxt] and is_num(rows[nxt][c][0])) if nxt else 0
            if years >= 2 or below >= 0.5 * len(cs):
                header_rows.add(r)
        title = next((disp(*cells[k]) for k in sorted(cells) if not is_num(cells[k][0]) and disp(*cells[k]).strip()), None)
        hdr_sorted = sorted(header_rows)
        first_hdr = hdr_sorted[0] if hdr_sorted else 1
        head_cands = sorted(((c, r, disp(v, t)) for (r, c), (v, t) in cells.items()
                             if r not in data_rows and r not in header_rows and not is_num(v) and 0 < len(disp(v, t).strip()) <= 80),
                            key=lambda x: (x[0], x[1]))

        def heading_for(c, r_cell):
            best = None
            for cc, rr, txt in head_cands:
                if cc <= c and rr < r_cell:
                    best = txt
            return best or title
        for (r, c), (v, t) in cells.items():
            if not is_num(v) or label.get((r, c)) or (r in header_rows and yearlike(v)):
                continue
            left = [cc for cc in sorted(rows[r]) if cc < c and label.get((r, cc))]
            # statistical status markers ('[z]', '[x]', '[c]', '[note 3]') are not row labels: use the label before them
            real = [cc for cc in left if not re.fullmatch(r"\s*\[(?:[a-z]|note \d+|r|p|e)\]\s*", disp(*rows[r][cc]), re.I)]
            left = real or left
            row_label = disp(*rows[r][left[-1]]) if left else None
            col_label, block = None, None
            for hr in reversed([h for h in hdr_sorted if h < r]):
                if c in rows[hr]:
                    col_label = disp(*rows[hr][c])
                    hcols = sorted(rows[hr])
                    block = disp(*rows[hr][hcols[0]]) if hcols and hcols[0] < c else None
                    for i, cc in enumerate(hcols):
                        if cc >= c:
                            break
                        nxt = hcols[i + 1] if i + 1 < len(hcols) else None
                        if not is_num(rows[hr][cc][0]) and nxt is not None and yearlike(rows[hr][nxt][0]):
                            block = disp(*rows[hr][cc])
                    break
            if col_label is None:
                for rr in range(r - 1, 0, -1):
                    if rr in rows and c in rows[rr] and ((not is_num(rows[rr][c][0])) or yearlike(rows[rr][c][0])):
                        col_label = disp(*rows[rr][c])
                        break
            recs.append({"sheet": sh, "cell": f"{_col_letter(c)}{r}", "row": r, "col": _col_letter(c), "title": title,
                         "heading": heading_for(c, r), "block": block, "row_label": row_label, "col_label": col_label, "value": float(v), "text": t})
    df = pd.DataFrame(recs, columns=["sheet", "cell", "row", "col", "title", "heading", "block", "row_label", "col_label", "value", "text"])
    _CACHE[key] = df
    return df.copy()


def lookup(src, row_label: str, col_label: str, sheet=None, block=None) -> pd.DataFrame:
    """Numeric cells whose row label and column header match (exact, case-insensitive; falls back to
    substring match), optionally within a sheet and block. Returns rows of tidy() incl. 'cell'."""
    t = tidy(src, sheet)

    def m(series, pat, exact):
        s_ = series.fillna("").astype(str).str.strip().str.lower()
        p_ = str(pat).strip().lower()
        return s_ == p_ if exact else s_.str.contains(re.escape(p_))
    for exact in (True, False):
        sel = m(t["row_label"], row_label, exact) & m(t["col_label"], col_label, exact)
        if block is not None:
            sel &= m(t["block"], block, exact) | m(t["block"], block, False)
        if sel.any():
            return t[sel]
    return t[sel]


def table(src, sheet=None, header_row: int = 1, values: str = "stored") -> pd.DataFrame:
    """Worksheet region below header_row as a table with header names; index = worksheet row number.
    Fully blank rows are dropped."""
    g = grid(src, sheet, values)
    hdr = [str(x).strip() if x is not None else f"col_{_col_letter(i+1)}" for i, x in enumerate(g.loc[header_row].tolist())]
    body = g.loc[header_row + 1:].copy()
    body.columns = hdr
    body = body.dropna(how="all")
    return body


# =============================================================== documents
@lru_cache(maxsize=64)
def _doc_pages(sid: str):
    p = C.src_path(sid)
    ext = C.src_ext(sid)
    if ext == ".pdf":
        import fitz
        d = fitz.open(p)
        return [(f"page {i+1}", pg.get_text()) for i, pg in enumerate(d)]
    if ext == ".docx":
        import docx
        d = docx.Document(str(p))
        parts = [para.text for para in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return [("document", "\n".join(parts))]
    if ext in (".html", ".htm"):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(C.read_text(p), "html.parser")
        for t in soup(["script", "style"]):
            t.decompose()
        return [("html", re.sub(r"\n{3,}", "\n\n", soup.get_text("\n")))]
    return [("text", C.read_text(p))]


def doc(src) -> str:
    """Full text of a document (PDF pages are marked '=== page N ===' using physical page numbers)."""
    pages = _doc_pages(_sid(src))
    if len(pages) == 1:
        return pages[0][1]
    return "\n".join(f"=== {loc} ===\n{txt}" for loc, txt in pages)


def page(src, n: int) -> str:
    """Text of physical PDF page n (1-based)."""
    return _doc_pages(_sid(src))[n - 1][1]


def grep(src, pattern: str, context: int = 0, max_hits: int = 60) -> list:
    """Regex search (case-insensitive) in a document or text file. Returns ['page 3 line 12: ...']."""
    rx = re.compile(pattern, re.I)
    out = []
    for loc, txt in _doc_pages(_sid(src)):
        lines = txt.splitlines()
        for i, ln in enumerate(lines):
            if rx.search(ln):
                lo, hi = max(0, i - context), min(len(lines), i + context + 1)
                out.append(f"{loc} line {i+1}: " + " / ".join(l.strip() for l in lines[lo:hi]))
                if len(out) >= max_hits:
                    return out
    return out


# =============================================================== vector geodata
def _legacy_crs(sid: str):
    p = C.src_path(sid)
    if C.src_ext(sid) not in (".geojson", ".json"):
        return None
    with open(p, "rb") as f:
        head = f.read(4000).decode("utf-8", "replace")
    m = re.search(r'"crs"\s*:\s*\{.*?"name"\s*:\s*"([^"]+)"', head, re.S)
    if m:
        name = m.group(1)
        m2 = re.search(r"EPSG:{1,2}(\d+)", name)
        if m2:
            return f"EPSG:{m2.group(1)}"
        if "CRS84" in name:
            return "OGC:CRS84"
    return None


def layers(src) -> list:
    import pyogrio
    return [l[0] for l in pyogrio.list_layers(str(path(src)))]


def geo(src, layer=None, to_crs=None):
    """Load vector data (GeoJSON incl. legacy 'crs' member, GPKG, GML) as a GeoDataFrame in its native CRS.
    Index = 0-based feature position. Use to_crs='EPSG:xxxx' to reproject."""
    import geopandas as gpd
    sid = _sid(src)
    key = ("geo", sid, layer)
    if key not in _CACHE:
        gdf = gpd.read_file(C.src_path(sid), layer=layer) if layer else gpd.read_file(C.src_path(sid))
        legacy = _legacy_crs(sid)
        if legacy and (gdf.crs is None or str(gdf.crs).upper() != legacy.upper()):
            gdf = gdf.set_crs(legacy, allow_override=True)
        gdf.index.name = "feature"
        _CACHE[key] = gdf
    gdf = _CACHE[key].copy()
    return gdf.to_crs(to_crs) if to_crs else gdf


def geodesic_distance(lon1, lat1, lon2, lat2) -> float:
    """WGS84 ellipsoidal distance in metres between two lon/lat points."""
    from pyproj import Geod
    return Geod(ellps="WGS84").inv(lon1, lat1, lon2, lat2)[2]


def geodesic_area(geom) -> float:
    """Geodesic area (m², absolute) of a lon/lat polygon geometry on the WGS84 ellipsoid."""
    from pyproj import Geod
    return abs(Geod(ellps="WGS84").geometry_area_perimeter(geom)[0])


def transform_xy(x, y, src_crs, dst_crs):
    """Transform coordinates; returns (x, y). Lon/lat order is used for geographic CRSs."""
    from pyproj import Transformer
    t = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return t.transform(x, y)


# =============================================================== rasters
def raster(src):
    """Read band 1 as float64. Returns dict(array, transform, crs, nodata, res, bounds, profile)."""
    import rasterio
    sid = _sid(src)
    key = ("raster", sid)
    if key not in _CACHE:
        with rasterio.open(C.src_path(sid)) as ds:
            arr = ds.read(1).astype("float64")
            _CACHE[key] = dict(array=arr, transform=ds.transform, crs=ds.crs, nodata=ds.nodata,
                               res=ds.res, bounds=ds.bounds, shape=arr.shape, tags=ds.tags(),
                               profile=dict(ds.profile))
    return dict(_CACHE[key])


def pixel_centres(r):
    """Return (xs, ys) arrays of pixel-centre coordinates for a raster dict from raster()."""
    t = r["transform"]
    h, w = r["shape"]
    cols = np.arange(w) + 0.5
    rows = np.arange(h) + 0.5
    xs = t.c + cols * t.a + 0 * t.b
    ys = t.f + rows * t.e
    return np.meshgrid(xs, ys)


def mask_centres_in(r, geometry) -> np.ndarray:
    """Boolean mask of pixels whose centre is inside or on the boundary of geometry (holes excluded).
    geometry must be in the raster CRS."""
    import shapely
    t = r["transform"]
    h, w = r["shape"]
    minx, miny, maxx, maxy = geometry.bounds
    c0 = max(int(math.floor((minx - t.c) / t.a)) - 1, 0)
    c1 = min(int(math.ceil((maxx - t.c) / t.a)) + 1, w)
    r0 = max(int(math.floor((maxy - t.f) / t.e)) - 1, 0)
    r1 = min(int(math.ceil((miny - t.f) / t.e)) + 1, h)
    mask = np.zeros((h, w), dtype=bool)
    if c1 <= c0 or r1 <= r0:
        return mask
    xs = t.c + (np.arange(c0, c1) + 0.5) * t.a
    ys = t.f + (np.arange(r0, r1) + 0.5) * t.e
    X, Y = np.meshgrid(xs, ys)
    shapely.prepare(geometry)
    inside = shapely.intersects_xy(geometry, X.ravel(), Y.ravel()).reshape(X.shape)
    mask[r0:r1, c0:c1] = inside
    return mask


def geodesic_pixel_areas(r) -> np.ndarray:
    """Per-pixel WGS84 geodesic area (m²) for a lon/lat raster (same shape as the array)."""
    from pyproj import Geod
    g = Geod(ellps="WGS84")
    t = r["transform"]
    h, w = r["shape"]
    areas = np.empty(h)
    for i in range(h):
        y0 = t.f + i * t.e
        y1 = y0 + t.e
        x0 = t.c
        x1 = x0 + t.a
        a, _ = g.polygon_area_perimeter([x0, x1, x1, x0], [y0, y0, y1, y1])
        areas[i] = abs(a)
    return np.repeat(areas[:, None], w, axis=1)


# =============================================================== point clouds
def laz_header(src) -> dict:
    """LAS/LAZ header facts: version, point format, point count, scales, offsets, mins, maxs,
    creation date, system id, software, CRS (if any), VLR descriptions."""
    import laspy
    with laspy.open(path(src)) as f:
        h = f.header
        crs = None
        try:
            crs = h.parse_crs()
        except Exception:
            pass
        return dict(version=str(h.version), point_format=h.point_format.id, point_count=h.point_count,
                    scales=list(h.scales), offsets=list(h.offsets), mins=list(h.mins), maxs=list(h.maxs),
                    creation_date=str(h.creation_date), system_identifier=h.system_identifier,
                    generating_software=h.generating_software,
                    crs=None if crs is None else crs.to_string(),
                    vlrs=[(v.user_id, v.record_id, v.description) for v in h.vlrs],
                    evlrs=[(v.user_id, v.record_id, v.description) for v in (h.evlrs or [])],
                    number_of_points_by_return=list(getattr(h, "number_of_points_by_return", [])))


def laz(src) -> pd.DataFrame:
    """All point records as a DataFrame: x, y, z (scaled native units), classification, return_number,
    number_of_returns, withheld, synthetic, key_point, overlap (if present), intensity."""
    import laspy
    sid = _sid(src)
    key = ("laz", sid)
    if key not in _CACHE:
        cache = C.CACHE_DIR / "laz" / f"{sid}.parquet"
        if cache.exists():
            df = pd.read_parquet(cache)
        else:
            las = laspy.read(C.src_path(sid))
            d = {"x": np.asarray(las.x), "y": np.asarray(las.y), "z": np.asarray(las.z),
                 "classification": np.asarray(las.classification).astype(int),
                 "return_number": np.asarray(las.return_number).astype(int),
                 "number_of_returns": np.asarray(las.number_of_returns).astype(int),
                 "intensity": np.asarray(las.intensity).astype(int)}
            for flag in ("withheld", "synthetic", "key_point", "overlap"):
                try:
                    d[flag] = np.asarray(getattr(las, flag)).astype(bool)
                except Exception:
                    pass
            df = pd.DataFrame(d)
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache)
        _CACHE[key] = df
    return _CACHE[key]


def points_in(df: pd.DataFrame, geometry) -> pd.DataFrame:
    """Rows of a point DataFrame (x, y columns) inside or on geometry (holes excluded)."""
    import shapely
    minx, miny, maxx, maxy = geometry.bounds
    sub = df[(df.x >= minx) & (df.x <= maxx) & (df.y >= miny) & (df.y <= maxy)]
    shapely.prepare(geometry)
    keep = shapely.intersects_xy(geometry, sub.x.values, sub.y.values)
    return sub[keep]


# =============================================================== 3D geometry
def ring_vector_area(pts) -> float:
    """Area of a (possibly slightly non-planar) 3D ring via the vector (Newell) area."""
    p = np.asarray(pts, dtype=float)
    if len(p) and np.allclose(p[0], p[-1]):
        p = p[:-1]
    if p.shape[1] == 2:
        p = np.c_[p, np.zeros(len(p))]
    n = np.zeros(3)
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        n += np.cross(a, b)
    return float(np.linalg.norm(n) / 2)


def ring_normal(pts) -> np.ndarray:
    p = np.asarray(pts, dtype=float)
    if len(p) and np.allclose(p[0], p[-1]):
        p = p[:-1]
    n = np.zeros(3)
    for i in range(len(p)):
        n += np.cross(p[i], p[(i + 1) % len(p)])
    return n / (np.linalg.norm(n) or 1)


def surface_area(rings) -> float:
    """Polygon with holes: exterior vector area minus interior ring areas. rings = [outer, hole1, ...]."""
    return ring_vector_area(rings[0]) - sum(ring_vector_area(h) for h in rings[1:])


def plan_area(rings) -> float:
    """Top-down (XY-projected) area of a 3D polygon with holes."""
    def a2(r):
        p = np.asarray(r, dtype=float)[:, :2]
        x, y = p[:, 0], p[:, 1]
        return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    return a2(rings[0]) - sum(a2(h) for h in rings[1:])


def tilt_degrees(rings) -> float:
    """Angle of the polygon plane above horizontal (0 = flat, 90 = vertical)."""
    n = ring_normal(rings[0])
    return float(np.degrees(np.arccos(min(1.0, abs(n[2])))))


def solid_volume(polygons) -> float:
    """Enclosed volume of a closed shell given as a list of polygons (each [outer, holes...]),
    via the divergence theorem with fan triangulation of each ring (outward orientation assumed)."""
    vol = 0.0
    pts = [v for poly in polygons for ring in poly for v in ring]
    origin = np.asarray(pts, dtype=float).mean(axis=0) if pts else np.zeros(3)  # local origin: robust to tiny gaps with large map coordinates
    for poly in polygons:
        for k, ring in enumerate(poly):
            p = np.asarray(ring, dtype=float) - origin
            if len(p) and np.allclose(p[0], p[-1]):
                p = p[:-1]
            sign = 1.0 if k == 0 else -1.0
            for i in range(1, len(p) - 1):
                vol += sign * np.dot(p[0], np.cross(p[i], p[i + 1])) / 6.0
    return abs(vol)


# =============================================================== CityJSON (e.g. 3DBAG pages)
def cityjson_objects(*srcs) -> dict:
    """Merge CityObjects from CityJSON / CityJSONFeature pages. Vertices are decoded to real
    coordinates. Returns {object_id: {'attributes', 'type', 'children', 'parents', 'geometry': [...]}}
    where each geometry has 'lod', 'type', 'boundaries' (real coordinates) and 'semantics'."""
    out = {}
    for src in srcs:
        obj = read_json(src)
        root_tf = obj.get("metadata", {}).get("transform") or obj.get("transform")
        feats = obj.get("features") if isinstance(obj.get("features"), list) else [obj]
        for ft in feats:
            tf = ft.get("transform") or root_tf
            verts = np.asarray(ft.get("vertices", []), dtype=float)
            if tf and len(verts):
                verts = verts * np.asarray(tf["scale"]) + np.asarray(tf["translate"])

            def deref(b):
                if isinstance(b, list) and b and isinstance(b[0], int):
                    return [verts[i].tolist() for i in b]
                return [deref(x) for x in b]
            for oid, co in ft.get("CityObjects", {}).items():
                geoms = []
                for g in co.get("geometry", []):
                    geoms.append({"lod": str(g.get("lod")), "type": g.get("type"),
                                  "boundaries": deref(g.get("boundaries", [])),
                                  "semantics": g.get("semantics")})
                rec = out.setdefault(oid, {"type": co.get("type"), "attributes": co.get("attributes", {}),
                                           "children": co.get("children", []), "parents": co.get("parents", []),
                                           "geometry": [], "pages": []})
                rec["geometry"].extend(geoms)
                rec["pages"].append(_sid(src))
    return out


def cityjson_surfaces(geom: dict, semantic: str | None = None) -> list:
    """List of polygons ([outer, holes...]) of a CityJSON Solid/MultiSurface geometry, optionally only
    those whose semantic surface type equals `semantic` (e.g. 'RoofSurface')."""
    t = geom["type"]
    b = geom["boundaries"]
    sem = geom.get("semantics") or {}
    surfaces = sem.get("surfaces", [])
    values = sem.get("values")
    polys, labels = [], []
    if t in ("MultiSurface", "CompositeSurface"):
        for i, poly in enumerate(b):
            polys.append(poly)
            v = values[i] if values else None
            labels.append(surfaces[v]["type"] if v is not None and v < len(surfaces) else None)
    elif t == "Solid":
        for s, shell in enumerate(b):
            for i, poly in enumerate(shell):
                polys.append(poly)
                v = values[s][i] if values else None
                labels.append(surfaces[v]["type"] if v is not None and v < len(surfaces) else None)
    elif t in ("MultiSolid", "CompositeSolid"):
        for k, solid in enumerate(b):
            for s, shell in enumerate(solid):
                for i, poly in enumerate(shell):
                    polys.append(poly)
                    v = values[k][s][i] if values else None
                    labels.append(surfaces[v]["type"] if v is not None and v < len(surfaces) else None)
    if semantic:
        return [p for p, l in zip(polys, labels) if l == semantic]
    return polys


# =============================================================== SQLite
def sql(src, query: str) -> pd.DataFrame:
    """Run a read-only SQL query against a SQLite source and return a DataFrame."""
    con = sqlite3.connect(f"file:{path(src)}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(query, con)
    finally:
        con.close()


def graph_nodes(src, label: str | None = None) -> pd.DataFrame:
    """Nodes of a property-graph SQLite projection (tables nodes/edges with labels_json and
    properties_json). Filter by exact label. Properties are expanded into columns."""
    sid = _sid(src)
    key = ("gnodes", sid, label)
    if key not in _CACHE:
        q = "select node_id, original_id, labels_json, properties_json from nodes"
        df = sql(sid, q)
        df["labels"] = df.labels_json.map(json.loads)
        if label:
            df = df[df.labels.map(lambda ls: label in ls)]
        props = pd.json_normalize(df.properties_json.map(json.loads).tolist(), max_level=0)
        props.index = df.index
        df = pd.concat([df.drop(columns=["properties_json", "labels_json"]), props.add_prefix("p.")], axis=1)
        _CACHE[key] = df
    return _CACHE[key].copy()


def graph_edges(src, rel: str | None = None) -> pd.DataFrame:
    """Edges of a property-graph SQLite projection, optional exact relationship_type filter."""
    q = "select edge_id, start_node_id, end_node_id, relationship_type, properties_json from edges"
    if rel:
        q += " where relationship_type = '" + rel.replace("'", "''") + "'"
    df = sql(src, q)
    props = pd.json_normalize(df.properties_json.map(json.loads).tolist(), max_level=0)
    props.index = df.index
    return pd.concat([df.drop(columns=["properties_json"]), props.add_prefix("p.")], axis=1)


# =============================================================== GTFS
def gtfs_seconds(t: str) -> int:
    """'27:49:00' -> seconds after service-day noon-minus-12h (may exceed 86400)."""
    h, m, s = (int(x) for x in str(t).strip().split(":"))
    return h * 3600 + m * 60 + s


class GTFS:
    """Access one or more GTFS feeds given their sources (ZIP Source_IDs and/or GTFS .txt Source_IDs).
    g.table('stops') -> raw-string DataFrame concatenated over feeds (column 'feed' = Source_ID).
    Also: active_services(date), active_trips(date), pathway_time(...), stops_named(regex),
    departures(stop_ids, date, after, before), itineraries(from_ids, to_ids, date, after, ...)."""

    def __init__(self, *srcs):
        self.members = {}
        for s in srcs:
            sid = _sid(s)
            if C.src_ext(sid) == ".zip":
                for m in zip_members(sid):
                    self.members.setdefault(Path(m).stem, []).append((sid, m))
            elif C.src_ext(sid) == ".txt" and C.is_gtfs_name(C.src_name(sid)):
                self.members.setdefault(Path(C.src_name(sid)).stem, []).append((sid, None))
        self._t = {}

    def table(self, name: str) -> pd.DataFrame:
        name = name.replace(".txt", "")
        if name not in self.members:
            raise KeyError(f"No {name}.txt in this feed; available: {sorted(self.members)}")
        if name not in self._t:
            parts = []
            for sid, m in self.members[name]:
                df = load_zip_member(sid, m, raw=True) if m else load(sid, raw=True)
                df = df.copy()
                df["feed"] = sid
                parts.append(df)
            self._t[name] = pd.concat(parts) if len(parts) > 1 else parts[0]
        return self._t[name].copy()

    def active_services_weekday_only(self, yyyymmdd) -> set:
        """service_id values whose calendar.txt weekday flag and date range include the date, ignoring exceptions."""
        yyyymmdd = str(yyyymmdd).replace("-", "")
        d = datetime.strptime(yyyymmdd, "%Y%m%d").date()
        wd = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][d.weekday()]
        cal = self.table("calendar")
        ok = (cal["start_date"] <= yyyymmdd) & (cal["end_date"] >= yyyymmdd) & (cal[wd].str.strip() == "1")
        return set(cal.loc[ok, "service_id"])

    def active_services(self, yyyymmdd) -> set:
        """service_id values active on a date after applying calendar.txt and calendar_dates.txt exceptions.
        With several feeds, ids are returned as 'feed|service_id' only if they clash; plain ids otherwise."""
        yyyymmdd = str(yyyymmdd).replace("-", "")
        d = datetime.strptime(yyyymmdd, "%Y%m%d").date()
        wd = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][d.weekday()]
        act = set()
        if "calendar" in self.members:
            cal = self.table("calendar")
            ok = (cal["start_date"] <= yyyymmdd) & (cal["end_date"] >= yyyymmdd) & (cal[wd].str.strip() == "1")
            act |= set(cal.loc[ok, "service_id"])
        if "calendar_dates" in self.members:
            cd = self.table("calendar_dates")
            cd = cd[cd["date"].str.strip() == yyyymmdd]
            act |= set(cd.loc[cd["exception_type"].str.strip() == "1", "service_id"])
            act -= set(cd.loc[cd["exception_type"].str.strip() == "2", "service_id"])
        return act

    def active_trips(self, yyyymmdd) -> pd.DataFrame:
        trips = self.table("trips")
        return trips[trips["service_id"].isin(self.active_services(yyyymmdd))]

    def stops_named(self, pattern: str) -> pd.DataFrame:
        """Stops whose stop_name matches a regex (case-insensitive)."""
        st = self.table("stops")
        return st[st["stop_name"].str.contains(pattern, case=False, regex=True, na=False)]

    def _stop_times(self):
        if "_st" not in self._t:
            st = self.table("stop_times")
            st["arr_s"] = st["arrival_time"].map(lambda t: gtfs_seconds(t) if str(t).strip() else np.nan)
            st["dep_s"] = st["departure_time"].map(lambda t: gtfs_seconds(t) if str(t).strip() else np.nan)
            st["seq"] = pd.to_numeric(st["stop_sequence"])
            self._t["_st"] = st
        return self._t["_st"]

    def departures(self, stop_ids, yyyymmdd, after: str = "00:00:00", before: str = "48:00:00", route_short_name=None) -> pd.DataFrame:
        """Boardable departures (pickup_type != 1) from any of stop_ids on a service date, after <= time < before."""
        st = self._stop_times()
        trips = self.active_trips(yyyymmdd)
        routes = self.table("routes")
        x = st[st["stop_id"].isin(list(stop_ids)) & st["trip_id"].isin(trips["trip_id"])]
        if "pickup_type" in x:
            x = x[x["pickup_type"].fillna("").str.strip() != "1"]
        x = x[(x["dep_s"] >= gtfs_seconds(after)) & (x["dep_s"] < gtfs_seconds(before))]
        x = x.merge(trips[["trip_id", "route_id", "trip_headsign", "direction_id"]] if "trip_headsign" in trips else trips[["trip_id", "route_id"]], on="trip_id", how="left")
        x = x.merge(routes[["route_id", "route_short_name", "route_long_name"]], on="route_id", how="left")
        if route_short_name is not None:
            x = x[x["route_short_name"] == route_short_name]
        return x.sort_values("dep_s")[[c for c in ["trip_id", "route_id", "route_short_name", "route_long_name", "trip_headsign", "direction_id", "stop_id", "departure_time", "dep_s", "seq"] if c in x]]

    def itineraries(self, from_ids, to_ids, yyyymmdd, after: str, via_ids=None, min_transfer_s: int = 0, max_legs: int = 2, top: int = 5) -> pd.DataFrame:
        """Earliest-arrival journeys with at most max_legs (1 or 2) trips. Legs respect pickup/drop-off
        restrictions. A transfer happens within via_ids (any stop ids; default: any stop) and needs
        onward departure - arrival >= min_transfer_s. Returns the best itineraries sorted by arrival."""
        st = self._stop_times()
        trips = set(self.active_trips(yyyymmdd)["trip_id"])
        st = st[st["trip_id"].isin(trips)]
        board = st[st["stop_id"].isin(list(from_ids)) & (st["dep_s"] >= gtfs_seconds(after))]
        if "pickup_type" in board:
            board = board[board["pickup_type"].fillna("").str.strip() != "1"]
        can_alight = st if "drop_off_type" not in st else st[st["drop_off_type"].fillna("").str.strip() != "1"]
        can_board = st if "pickup_type" not in st else st[st["pickup_type"].fillna("").str.strip() != "1"]
        routes = self.table("routes").set_index("route_id")["route_short_name"].to_dict()
        trip_route = self.table("trips").set_index("trip_id")["route_id"].to_dict()
        res = []
        for _, b in board.iterrows():
            later = can_alight[(can_alight["trip_id"] == b["trip_id"]) & (can_alight["seq"] > b["seq"])]
            direct = later[later["stop_id"].isin(list(to_ids))]
            for _, a in direct.iterrows():
                res.append({"legs": 1, "leg1_trip": b["trip_id"], "leg1_route": routes.get(trip_route.get(b["trip_id"])), "board": b["departure_time"],
                            "board_stop": b["stop_id"], "arrive": a["arrival_time"], "arr_s": a["arr_s"], "alight_stop": a["stop_id"]})
            if max_legs >= 2:
                xfer = later if via_ids is None else later[later["stop_id"].isin(list(via_ids))]
                for _, x in xfer.iterrows():
                    ob = can_board[(can_board["dep_s"] >= x["arr_s"] + min_transfer_s) & (can_board["trip_id"] != b["trip_id"])]
                    ob = ob[ob["stop_id"].isin(list(via_ids) if via_ids is not None else [x["stop_id"]])]
                    for _, o in ob.iterrows():
                        fin = can_alight[(can_alight["trip_id"] == o["trip_id"]) & (can_alight["seq"] > o["seq"]) & can_alight["stop_id"].isin(list(to_ids))]
                        for _, f in fin.iterrows():
                            res.append({"legs": 2, "leg1_trip": b["trip_id"], "leg1_route": routes.get(trip_route.get(b["trip_id"])), "board": b["departure_time"],
                                        "board_stop": b["stop_id"], "transfer_arrive": x["arrival_time"], "transfer_stop": x["stop_id"],
                                        "leg2_trip": o["trip_id"], "leg2_route": routes.get(trip_route.get(o["trip_id"])), "leg2_depart": o["departure_time"],
                                        "leg2_board_stop": o["stop_id"], "arrive": f["arrival_time"], "arr_s": f["arr_s"], "alight_stop": f["stop_id"]})
        if not res:
            return pd.DataFrame()
        out = pd.DataFrame(res).sort_values(["arr_s", "legs"]).drop_duplicates()
        return out.head(top)

    def pathway_time(self, from_stop: str, to_stop: str, modes=None, return_path: bool = False):
        """Minimum total traversal_time (s) over directed pathways (is_bidirectional=1 adds the
        reverse). modes = allowed pathway_mode values (ints) or None for all. Returns None if
        unreachable; with return_path=True returns (time, [pathway_id, ...])."""
        import heapq
        pw = self.table("pathways")
        adj = {}
        allowed = None if modes is None else {int(m) for m in modes}
        for r in pw.itertuples(index=False):
            mode = int(r.pathway_mode) if str(r.pathway_mode).strip() else None
            if allowed is not None and mode not in allowed:
                continue
            tt = str(getattr(r, "traversal_time", "")).strip()
            if not tt:
                continue
            t = float(tt)
            adj.setdefault(r.from_stop_id, []).append((t, r.to_stop_id, r.pathway_id))
            if str(r.is_bidirectional).strip() == "1":
                adj.setdefault(r.to_stop_id, []).append((t, r.from_stop_id, r.pathway_id))
        dist = {from_stop: 0.0}
        prev = {}
        pq = [(0.0, from_stop)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == to_stop:
                break
            if d > dist.get(u, float("inf")):
                continue
            for t, v, pid in adj.get(u, []):
                nd = d + t
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = (u, pid)
                    heapq.heappush(pq, (nd, v))
        if to_stop not in dist:
            return (None, []) if return_path else None
        if not return_path:
            return dist[to_stop]
        seq, node = [], to_stop
        while node != from_stop:
            node, pid = prev[node]
            seq.append(pid)
        return dist[to_stop], seq[::-1]


# =============================================================== NeTEx (transit reference XML)
def netex_tables(src) -> dict:
    """Parse a NeTEx PublicationDelivery into DataFrames: stopplaces, quays, equipment."""
    from lxml import etree
    sid = _sid(src)
    key = ("netex", sid)
    if key in _CACHE:
        return _CACHE[key]
    ns = "{http://www.netex.org.uk/netex}"

    def txt(el, path):
        x = el.find(path)
        return x.text if x is not None else None

    def loc(el):
        c = el.find(f"{ns}Centroid/{ns}Location")
        if c is None:
            return None, None
        lo, la = c.find(f"{ns}Longitude"), c.find(f"{ns}Latitude")
        return (float(lo.text) if lo is not None and lo.text else None), (float(la.text) if la is not None and la.text else None)

    def access(el):
        out = {}
        aa = el.find(f"{ns}AccessibilityAssessment")
        if aa is not None:
            out["MobilityImpairedAccess"] = txt(aa, f"{ns}MobilityImpairedAccess")
            lim = aa.find(f"{ns}limitations/{ns}AccessibilityLimitation")
            if lim is not None:
                for ch in lim:
                    out[etree.QName(ch).localname] = ch.text
        return out

    sp_rows, q_rows, eq_rows = [], [], []
    tree = etree.parse(str(C.src_path(sid)))
    for sp in tree.iter(f"{ns}StopPlace"):
        spid = sp.get("id")
        guid = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", spid or "")
        lon, lat = loc(sp)
        name = txt(sp, f"{ns}Name")
        quays = sp.findall(f"{ns}quays/{ns}Quay")
        eqs = sp.findall(f"{ns}equipmentPlaces/{ns}EquipmentPlace")
        row = {"stopplace_id": spid, "guid": guid.group(0) if guid else None, "name": name, "longitude": lon, "latitude": lat,
               "TransportMode": txt(sp, f"{ns}TransportMode"), "StopPlaceType": txt(sp, f"{ns}StopPlaceType"),
               "n_quays": len(quays), "n_equipment_places": len(eqs)}
        row.update(access(sp))
        sp_rows.append(row)
        for q in quays:
            qlon, qlat = loc(q)
            qr = {"stopplace_id": spid, "stopplace_name": name, "quay_id": q.get("id"), "name": txt(q, f"{ns}Name"),
                  "description": txt(q, f"{ns}Description"), "longitude": qlon, "latitude": qlat}
            qr.update(access(q))
            q_rows.append(qr)
        for ep in eqs:
            elon, elat = loc(ep)
            for eqc in ep.findall(f"{ns}placeEquipments/*"):
                er = {"stopplace_id": spid, "stopplace_name": name, "equipment_place_id": ep.get("id"),
                      "equipment_type": etree.QName(eqc).localname, "equipment_id": eqc.get("id"), "status": eqc.get("status"),
                      "name": txt(eqc, f"{ns}Name"), "description": txt(eqc, f"{ns}Description"), "longitude": elon, "latitude": elat}
                for ch in eqc:
                    ln = etree.QName(ch).localname
                    if ln not in ("Name", "Description") and len(ch) == 0:
                        er[ln] = ch.text
                eq_rows.append(er)
    res = {"stopplaces": pd.DataFrame(sp_rows), "quays": pd.DataFrame(q_rows), "equipment": pd.DataFrame(eq_rows)}
    _CACHE[key] = res
    return res


# =============================================================== images (OCR, non-generative)
def image_ocr(src, tile: int = 1600, overlap: int = 200) -> pd.DataFrame:
    """OCR text items of a raster image (RapidOCR: ONNX text detector + CRNN recogniser, non-generative).
    Returns DataFrame(text, conf, x0, y0, x1, y1) in full-image pixel coordinates; cached on disk."""
    sid = _sid(src)
    cache = C.CACHE_DIR / "ocr" / f"{sid}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    from rapidocr_onnxruntime import RapidOCR
    im = Image.open(C.src_path(sid)).convert("RGB")
    W, Hh = im.size
    eng = RapidOCR()
    rows = []
    step = tile - overlap
    for y in range(0, max(Hh - overlap, 1), step):
        for x in range(0, max(W - overlap, 1), step):
            crop = np.array(im.crop((x, y, min(x + tile, W), min(y + tile, Hh))))
            res, _ = eng(crop)
            for box, txt, conf in (res or []):
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                rows.append({"text": txt, "conf": float(conf), "x0": x + min(xs), "y0": y + min(ys), "x1": x + max(xs), "y1": y + max(ys)})
    df = pd.DataFrame(rows)
    if len(df):
        df["cx"], df["cy"] = (df.x0 + df.x1) / 2, (df.y0 + df.y1) / 2
        df = df.sort_values("conf", ascending=False)
        keep = []
        for r in df.itertuples():
            if any(abs(r.cx - k.cx) < 15 and abs(r.cy - k.cy) < 15 and r.text == k.text for k in keep[-200:]):
                continue
            keep.append(r)
        df = pd.DataFrame([k._asdict() for k in keep]).drop(columns=["Index"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


# =============================================================== IFC (BIM)
def _ifc(src):
    import ifcopenshell
    sid = _sid(src)
    key = ("ifc", sid)
    if key not in _CACHE:
        _CACHE[key] = ifcopenshell.open(str(C.src_path(sid)))
    return _CACHE[key]


def ifc_header(src) -> dict:
    """Schema, file header, project name/phase and declared units of an IFC file."""
    f = _ifc(src)
    h = f.header
    proj = f.by_type("IfcProject")[0]
    units = []
    for u in proj.UnitsInContext.Units:
        units.append(" ".join(str(x) for x in (u.is_a(), getattr(u, "UnitType", ""), getattr(u, "Prefix", "") or "", getattr(u, "Name", "") or "") if x))
    return {"schema": f.schema, "file_description": list(h.file_description.description), "file_name": h.file_name.name,
            "time_stamp": h.file_name.time_stamp, "originating_system": h.file_name.originating_system,
            "project_name": proj.Name, "project_longname": proj.LongName, "project_phase": getattr(proj, "Phase", None),
            "units": units}


def ifc_storeys(src) -> pd.DataFrame:
    """Building storeys: Name, raw Elevation (project length unit), number of aggregated IfcSpace children."""
    f = _ifc(src)
    rows = []
    for s in f.by_type("IfcBuildingStorey"):
        kids = [o for rel in (s.IsDecomposedBy or []) for o in rel.RelatedObjects]
        rows.append({"Name": s.Name, "Elevation_raw": s.Elevation, "GlobalId": s.GlobalId,
                     "n_spaces_aggregated": sum(1 for k in kids if k.is_a("IfcSpace")),
                     "n_children": len(kids)})
    return pd.DataFrame(rows)


def ifc_spaces(src) -> pd.DataFrame:
    """One row per IfcSpace: GlobalId, Name, LongName, storey (via aggregation) and every property as
    'Pset.Property' columns (native values, e.g. 'AR_Ruum.120_Pindala' text like '63,8')."""
    import ifcopenshell.util.element as E
    f = _ifc(src)
    rows = []
    for e in f.by_type("IfcSpace"):
        r = {"GlobalId": e.GlobalId, "Name": e.Name, "LongName": e.LongName}
        parent = [rel.RelatingObject for rel in (e.Decomposes or [])]
        r["storey"] = parent[0].Name if parent else None
        for pset, props in E.get_psets(e).items():
            for k, v in props.items():
                if k != "id":
                    r[f"{pset}.{k}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


def ifc_space_shape(src, name: str) -> dict:
    """World-coordinate Body geometry (metres) of the IfcSpace with this Name: zmin, zmax, footprint
    (shapely union of XY-projected triangles), footprint_area, bbox (minx, miny, maxx, maxy), bbox_area."""
    import ifcopenshell.geom
    import shapely
    from shapely.geometry import Polygon as _P
    f = _ifc(src)
    cands = [e for e in f.by_type("IfcSpace") if e.Name == name]
    if not cands:
        raise KeyError(f"No IfcSpace named {name!r}")
    st = ifcopenshell.geom.settings()
    st.set(st.USE_WORLD_COORDS, True)
    shp = ifcopenshell.geom.create_shape(st, cands[0])
    v = np.asarray(shp.geometry.verts, dtype=float).reshape(-1, 3)
    faces = np.asarray(shp.geometry.faces, dtype=int).reshape(-1, 3)
    tris = [_P(v[t, :2]) for t in faces]
    tris = [t for t in tris if t.area > 1e-12]
    fp = shapely.union_all(tris) if tris else None
    minx, miny = v[:, 0].min(), v[:, 1].min()
    maxx, maxy = v[:, 0].max(), v[:, 1].max()
    return {"name": name, "GlobalId": cands[0].GlobalId, "zmin": float(v[:, 2].min()), "zmax": float(v[:, 2].max()),
            "footprint": fp, "footprint_area": float(fp.area) if fp is not None else None,
            "bbox": (float(minx), float(miny), float(maxx), float(maxy)), "bbox_area": float((maxx - minx) * (maxy - miny)),
            "verts": v}


# =============================================================== question entity matching
_ENT_STOP = set("""The This That These Those What Which Who How Can Could Should Would Does Did Do Is Are Was Were For From
With Without Into Onto Our Your Their Please Give Tell Use Using Compare Between Within Among Before After During
Also And But Not Yes Only Each Both Same Some Any All Than Then Here There Someone Suppose Hypothetical Supplied
Using I We If Of In On At To By As An A Or So It Its Be Been Being Has Have Had May Might Must Will Shall Let Keep
Calculate Report Check Count Find Show Make""".split())


def question_entities(text: str) -> list:
    """Candidate identifiers and names in a question: quoted strings, ID-like tokens, capitalised names."""
    ents = []
    for q in re.findall(r"[\"“”‘’']([^\"“”‘’']{2,80})[\"“”‘’']", text):
        if not re.fullmatch(r"[a-z ]{1,3}", q):
            ents.append(q.strip())
    for t in re.findall(r"(?<![\w.-])([A-Za-z0-9][A-Za-z0-9_./:-]*[A-Za-z0-9])(?![\w-])", text):
        has_d = any(ch.isdigit() for ch in t)
        has_a = any(ch.isalpha() for ch in t)
        if (has_d and has_a and len(t) >= 3) or (has_d and len(t) >= 6 and not re.fullmatch(r"(19|20)\d\d", t)) or re.fullmatch(r"[A-Z]{2,}_[A-Z0-9_]+", t) or ("-" in t and has_d) or ("/" in t and has_d and has_a):
            if not re.fullmatch(r"\d{1,2}:\d\d(:\d\d)?", t) and not re.fullmatch(r"(19|20)\d\d[-/](19|20)?\d\d", t) and not re.fullmatch(r"\d+(st|nd|rd|th|m|km|kwh|mwh|gwh|twh|ha|kw|kwp|wp|cm|mm|s)", t, re.I):
                ents.append(t)
    for m in re.finditer(r"\b([A-ZÀ-Ý][\wÀ-ÿ'’.-]*(?:[ -](?:[A-ZÀ-Ý][\wÀ-ÿ'’.-]*|de|du|des|la|le|of|and|the|des|di|van|von|-)){0,4})", text):
        name = m.group(1).strip(" .-")
        words = name.split()
        if not words or words[0] in _ENT_STOP and len(words) == 1:
            continue
        if words[0] in _ENT_STOP:
            name = " ".join(words[1:])
        if len(name) >= 4 and name not in _ENT_STOP:
            ents.append(name)
    out = []
    for e in ents:
        e = re.sub(r"[’']s$", "", e).strip()
        if e and e not in out and len(e) <= 80:
            out.append(e)
    return out[:14]


def _search_frame(df: pd.DataFrame, ent: str, max_rows=3):
    el = ent.lower()
    hits = []
    for c in df.columns:
        if c == "geometry":
            continue
        col = df[c]
        if _is_text(col):
            sv = col.astype(str)
            exact = sv.str.strip().str.lower() == el
            if exact.any():
                hits.append((c, "exact", exact))
                continue
            if len(ent) >= 4:
                # whole-word containment only ('Fair' must not match 'Fairways')
                cont = sv.str.lower().str.contains(r"(?<![\w])" + re.escape(el) + r"(?![\w])", regex=True, na=False)
                if cont.any():
                    starts = sv.str.strip().str.lower().str.match(re.escape(el) + r"(?![\w])", na=False)
                    hits.append((c, "value-start" if bool(starts[cont].all()) else "contains", cont))
        elif re.fullmatch(r"-?\d+(\.\d+)?", ent):
            try:
                eq = col == float(ent)
                if eq.any() and eq.sum() <= 50:
                    hits.append((c, "exact", eq))
            except Exception:
                pass
    return hits


def _entity_priority(e: str) -> int:
    has_d = any(ch.isdigit() for ch in e)
    has_a = any(ch.isalpha() for ch in e)
    if has_d and has_a:
        return 0
    if has_d:
        return 1
    if " " in e:
        return 2
    return 3


_ENT_GENERIC = set("""January February March April May June July August September October November December Monday Tuesday
Wednesday Thursday Friday Saturday Sunday GWh MWh TWh kWh Wh kWp kVA CSV JSON XML PDF GeoJSON GeoPackage GML IFC LAZ SQLite
Excel ODS UTC WGS84 EPSG Table Figure Section Note Notes Data File Files Source Sources Context Question""".split())


_MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                            "september", "october", "november", "december"])}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_HOLIDAYS = {"new year's day": (1, 1), "new years day": (1, 1), "christmas eve": (12, 24), "christmas day": (12, 25),
             "christmas": (12, 25), "boxing day": (12, 26), "new year's eve": (12, 31), "new years eve": (12, 31)}


def question_dates(text: str, context: str = "") -> list:
    """Calendar dates written in a question, as ISO strings (year from the question, else from the context)."""
    from datetime import date as _d
    t = text.replace("\u2013", "-").replace("\u2014", "-")
    ctx_years = re.findall(r"\b(19\d\d|20\d\d)\b", context or "")
    q_years = re.findall(r"\b(19\d\d|20\d\d)\b", re.sub(r"[\w.-]+\.(csv|json|txt|xlsx|ods|zip|geojson)", " ", t))
    default_year = int(q_years[0]) if q_years else (int(ctx_years[0]) if ctx_years else None)
    out = []

    def add(y, m, d):
        try:
            out.append(_d(int(y), int(m), int(d)).isoformat())
        except (ValueError, TypeError):
            pass
    for y, m, d in re.findall(r"\b((?:19|20)\d\d)-(\d{2})-(\d{2})\b", t):
        add(y, m, d)
    for y, m, d in re.findall(r"\b((?:19|20)\d\d)(\d{2})(\d{2})\b", t):
        add(y, m, d)
    for d, m, y in re.findall(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)\d\d)\b", t):
        add(y, m, d)
    mon = "|".join(sorted(_MONTHS, key=len, reverse=True))
    # 29-30 October 2012 / 29 and 30 October / 4 November (2026)
    for d1, d2, m, y in re.findall(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:-|to|and|&)\s*(\d{{1,2}})(?:st|nd|rd|th)?\s+({mon})\.?(?:,?\s+((?:19|20)\d\d))?\b", t, re.I):
        y = y or default_year
        if y:
            for dd in range(int(d1), int(d2) + 1):
                add(y, _MONTHS[m.lower()], dd)
    for d, m, y in re.findall(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({mon})\.?(?:,?\s+((?:19|20)\d\d))?\b", t, re.I):
        y = y or default_year
        if y:
            add(y, _MONTHS[m.lower()], d)
    for m, d, y in re.findall(rf"\b({mon})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+((?:19|20)\d\d))?\b", t, re.I):
        y = y or default_year
        if y:
            add(y, _MONTHS[m.lower()], d)
    low = t.lower()
    for name, (m, d) in _HOLIDAYS.items():
        if name in low and default_year:
            add(default_year, m, d)
    return list(dict.fromkeys(out))[:6]


def _date_variants(iso: str) -> list:
    y, m, d = iso.split("-")
    return [iso, f"{y}{m}{d}", f"{d}/{m}/{y}", f"{int(d)}/{int(m)}/{y}", f"{m}/{d}/{y}"]


def date_report(sids, text: str, context: str = "", max_chars: int = 2200) -> str:
    """Rows of the question's tables on the dates written in the question; GTFS service counts on those dates."""
    dates = question_dates(text, context)
    if not dates:
        return ""
    lines = [f"dates in the question: {', '.join(dates)}"]
    gtfs_srcs = [s for s in sids if C.src_ext(s) == ".zip" or C.is_gtfs_name(C.src_name(s))]
    if gtfs_srcs:
        try:
            g = GTFS(*gtfs_srcs)
            for iso in dates[:4]:
                ymd = iso.replace("-", "")
                act = g.active_services(ymd)
                wk = g.active_services_weekday_only(ymd)
                trips = g.table("trips")
                lines.append(f"GTFS {iso} ({pd.Timestamp(iso).day_name()}): active service_ids after calendar exceptions={sorted(act)[:8]}"
                             f"{' ...' if len(act) > 8 else ''} -> {int(trips['service_id'].isin(act).sum())} trips; "
                             f"using weekday flags only (ignoring calendar_dates) -> {int(trips['service_id'].isin(wk).sum())} trips")
        except Exception as e:
            lines.append(f"GTFS date check failed: {type(e).__name__}")
    for sid in sids:
        if C.src_ext(sid) not in (".csv", ".tsv") or C.is_gtfs_name(C.src_name(sid)):
            continue
        try:
            if C.src_path(sid).stat().st_size > 160_000_000:
                continue
            df = load(sid, raw=True)
        except Exception:
            continue
        for col in df.columns:
            s = df[col].astype(str).str.strip()
            if not s.head(200).str.match(r"^(\d{4}-\d{2}-\d{2}|\d{8}$|\d{1,2}/\d{1,2}/\d{4})").mean() > 0.6:
                continue
            for iso in dates[:4]:
                m = s.str[:10].isin(_date_variants(iso)) | s.isin(_date_variants(iso))
                n = int(m.sum())
                if not n:
                    continue
                lines.append(f"{C.src_name(sid)} column {col!r} = {iso}: {n} row(s)")
                idxname = df.index.name or "row"
                for idx, r in df[m].head(2).iterrows():
                    vals = {k: v for k, v in r.items() if str(v).strip() not in ("", "nan", "None")}
                    lines.append(f"    [{idxname} {idx}] " + ", ".join(f"{k}={str(v)[:30]}" for k, v in list(vals.items())[:18]))
    return "\n".join(lines)[:max_chars] if len(lines) > 1 else ""


def entity_report(sids, text: str, max_chars: int = 4500) -> str:
    """Deterministic search of the question's identifiers/names in the tabular sources.
    Returns lines: entity -> source, column, match type, number of rows, sample rows with locators."""
    ents = [e for e in question_entities(text) if e.split()[0] not in _ENT_GENERIC and not re.search(r"\.(csv|json|geojson|gpkg|xlsx|ods|txt|pdf|zip|tif|laz|ifc|gml|xml|md)$", e, re.I)]
    frames_all = []
    for sid in sids:
        ext = C.src_ext(sid)
        try:
            if ext in (".csv", ".tsv") or (ext == ".txt" and C.is_gtfs_name(C.src_name(sid))):
                if C.src_path(sid).stat().st_size > 160_000_000:
                    continue
                frames_all.append((sid, "", load(sid, raw=True)))
            elif ext == ".json":
                try:
                    frames_all.append((sid, "", load(sid, raw=True)))
                except Exception:
                    pass
            elif ext in (".geojson", ".gpkg", ".gml"):
                if C.src_path(sid).stat().st_size > 70_000_000:
                    continue
                g = geo(sid)
                frames_all.append((sid, "", pd.DataFrame(g.drop(columns="geometry")).astype(object)))
            elif ext in (".xlsx", ".ods"):
                for sh in sheets(sid):
                    frames_all.append((sid, sh, grid(sid, sh, values="display").astype(object)))
            elif ext == ".zip":
                for m in zip_members(sid):
                    if m.endswith((".txt", ".csv")) and m.split("/")[-1] not in ("shapes.txt", "stop_times.txt"):
                        frames_all.append((sid, m, load_zip_member(sid, m, raw=True)))
        except Exception:
            continue
    # names in the question that are COLUMN names of a data table are column references, not values to look up
    # (otherwise a data dictionary that lists the column names would be shown as "matching data")
    colmap = {}
    for sid, sub, df in frames_all:
        if df is None or not len(df) or C.src_ext(sid) in (".xlsx", ".ods"):
            continue
        for c in df.columns:
            colmap.setdefault(str(c).strip().lower(), []).append((sid, sub, c, df))
    col_lines, value_ents = [], []
    # distinctive column names written in the question text (underscores, digits, CamelCase, or long words;
    # year-like names only when the question speaks of a column)
    low_q = text.lower()
    mentioned = []
    for key in colmap:
        if not key or len(key) < 3:
            continue
        distinctive = ("_" in key or any(ch.isdigit() for ch in key) and not re.fullmatch(r"(19|20)\d\d", key) or len(key) >= 9
                       or re.fullmatch(r"(19|20)\d\d", key) and "column" in low_q)
        if distinctive and re.search(r"(?<![\w-])" + re.escape(key) + r"(?![\w-])", low_q):
            mentioned.append(key)
    for ent in ents:
        if ent.strip().lower() in colmap:
            mentioned.append(ent.strip().lower())
        else:
            value_ents.append(ent)
    named_files = {sid for sid in sids if C.src_name(sid).lower() in low_q}
    for key in dict.fromkeys(mentioned):
        refs = sorted(colmap[key], key=lambda r: 0 if r[0] in named_files else 1)
        for sid, sub, c, df in refs[:2]:
            s = df[c]
            sv = s.astype(str).str.strip()
            blank = int(((sv == "") | s.isna() | sv.isin(["None", "nan", "NaN"])).sum())
            x = pd.to_numeric(sv.str.replace(",", "", regex=False), errors="coerce")
            where = f"{sid} {C.src_name(sid)}" + (f" [{sub}]" if sub else "")
            if x.notna().sum() >= 0.8 * max(len(s) - blank, 1) and x.notna().any():
                stats = f"numeric: {int(x.notna().sum())} filled, {blank} blank/null, sum={x.sum():.6g}, min={x.min():.6g}, max={x.max():.6g}"
            else:
                vc = sv.replace({"": "(blank)", "None": "(null)", "nan": "(null)"}).value_counts()
                stats = f"{s.nunique(dropna=True)} distinct, {blank} blank/null; most common: " + "; ".join(f"{str(k)[:30]!r}x{v}" for k, v in vc.head(6).items())
            col_lines.append(f"'{c}' is a COLUMN of {where} ({len(df)} rows; {stats})")
    top_lines = _record_and_condition_lines(text, colmap, named_files)
    ents = value_ents
    hits = []
    for ent in ents:
        pr = _entity_priority(ent)
        for sid, sub, df in frames_all:
            if df is None or not len(df):
                continue
            for col, kind, mask in _search_frame(df, ent):
                n = int(mask.sum())
                distinct_vals = df.loc[mask, col].astype(str).str.strip().unique()
                category = kind != "exact" and len(distinct_vals) <= 3 and df[col].nunique(dropna=True) <= 300
                if kind != "exact" and not category and (n > (60 if pr <= 1 else 25)):
                    continue
                hits.append((pr, 0 if kind == "exact" else (1 if category else 2), n, ent, sid, sub, col,
                             ("category " + kind) if category else kind, df, mask))
    named = {sid for sid in sids if C.src_name(sid).lower() in text.lower()}
    qcols = {str(c).lower() for _sid, _sub, _df in frames_all if _df is not None for c in _df.columns
             if len(str(c)) >= 3 and re.search(r"(?<![\w-])" + re.escape(str(c).lower()) + r"(?![\w-])", low_q)}
    hits.sort(key=lambda h: (0 if h[4] in named else 1, 0 if str(h[6]).lower() in qcols else 1, h[0], h[1], h[2]))
    lines, seen = [], set()
    per_ent = {}
    for pr, _, n, ent, sid, sub, col, kind, df, mask in hits:
        if per_ent.get(ent, 0) >= 3:
            continue
        key = (ent, sid, sub, col)
        if key in seen:
            continue
        seen.add(key)
        per_ent[ent] = per_ent.get(ent, 0) + 1
        where = f"{C.src_name(sid)}" + (f" [{sub}]" if sub else "")
        idxname = df.index.name or "index"
        if kind.startswith("category"):
            vc = df.loc[mask, col].astype(str).str.strip().value_counts()
            lines.append(f"'{ent}' -> {sid} {where}, column {col!r} has the value(s) " +
                         "; ".join(f"{v!r} ({k} rows)" for v, k in vc.items()) + " (use the exact value in filters)")
            continue
        block = [f"'{ent}' -> {sid} {where}, column {col!r} ({kind} match), {n} row(s):"]
        for idx, r in df[mask].head(3).iterrows():
            vals = {k: v for k, v in r.items() if k != "geometry" and v not in (None, "") and not (isinstance(v, float) and math.isnan(v))}
            block.append(f"    [{idxname} {idx}] " + ", ".join(f"{k}={str(v)[:45]}" for k, v in list(vals.items())[:16]))
        if sum(len(l) + 1 for l in lines) + sum(len(b) + 1 for b in block) > max_chars:
            continue
        lines += block
    disc = _disc_lines(text, hits)
    combo = _combined_match_lines(hits) if re.search(r"(?i)\bhow many\b|\bnumber of\b|\bcount\b|\bshare\b|percent|proportion", text) else []
    return "\n".join(top_lines + disc + combo + col_lines + lines)


def _combined_match_lines(hits: list, max_lines: int = 3) -> list:
    """Rows of one table that match the question's matched values in two or more different columns at once
    (values within one column are OR-ed, columns are AND-ed)."""
    by_tab = {}
    for pr, _, n, ent, sid, sub, col, kind, df, mask in hits:
        if n < 2 or not (kind == "exact" or kind.startswith("category")):
            continue
        tab = by_tab.setdefault((sid, sub), {"df": df, "cols": {}})
        if tab["df"] is not df:
            continue
        cur = tab["cols"].get(col)
        vals = sorted(set(df.loc[mask, col].astype(str).str.strip()))[:4]
        tab["cols"][col] = (mask if cur is None else (cur[0] | mask), sorted(set((cur[1] if cur else []) + vals)))
    out = []
    for (sid, sub), tab in by_tab.items():
        if len(tab["cols"]) < 2:
            continue
        m = None
        for col, (mk, vals) in tab["cols"].items():
            m = mk if m is None else (m & mk)
        where = C.src_name(sid) + (f" [{sub}]" if sub else "")
        cond = " AND ".join(f"{col} in {vals}" for col, (mk, vals) in tab["cols"].items())
        out.append(f"ALL MATCHED VALUES TOGETHER in {sid} {where}: {cond} -> {int(m.sum())} of {len(tab['df'])} rows [deterministic; check these are the question's conditions]")
    return out[:max_lines]


_DIAM_COL = re.compile(r"(?i)diam|durchm|spread|crown|krone")


def _disc_lines(text: str, hits: list) -> list:
    """'Represent the crown as a circle with its recorded diameter': pi*(d/2)^2 for the single record the question names
    (diameter-like columns only; an interval 'a-b' gives both ends)."""
    if not (re.search(r"(?i)\b(circle|circular|disc|disk)\b", text) and re.search(r"(?i)diamet|durchm|spread", text)):
        return []
    out = []
    for pr, _, n, ent, sid, sub, col, kind, df, mask in hits:
        if kind != "exact" or n != 1:
            continue
        r = df[mask].iloc[0]
        cols = [c for c in df.columns if _DIAM_COL.search(str(c))]
        cols.sort(key=lambda c: (0 if re.search(r"(?i)crown|krone", str(c)) and re.search(r"(?i)diam|durch", str(c)) else 1))
        for c in cols[:3]:
            v = str(r[c]).strip()
            nums_ = [float(x) for x in re.findall(r"\d+(?:[.,]\d+)?", v.replace(",", "."))][:2]
            if not nums_ or v in ("", "nan", "None"):
                continue
            areas = [math.pi * (d / 2) ** 2 for d in nums_]
            where = C.src_name(sid) + (f" [{sub}]" if sub else "")
            if len(nums_) == 1:
                out.append(f"DISC from {c}={v} of the record '{ent}' in {sid} {where}: area = pi*(d/2)^2 = pi*({nums_[0]:g}/2)^2 = {areas[0]:.4f} "
                           f"(square units of the diameter, e.g. m2 for metres) [deterministic]")
            else:
                out.append(f"DISC from {c}='{v}' (interval) of the record '{ent}' in {sid} {where}: area from {areas[0]:.4f} (d={nums_[0]:g}) "
                           f"to {areas[1]:.4f} (d={nums_[1]:g}) square units [deterministic]")
        if out:
            break
    return out[:3]


_LOOKUP_STOP = {"and", "or", "the", "a", "an", "of", "for", "to", "in", "on", "at", "is", "are", "was", "be", "by", "with",
                "values", "value", "field", "fields", "column", "columns", "record", "records", "row", "rows", "data", "as"}
_COND_RE = r"\s*(>=|<=|!=|==|=|>|<|\u2265|\u2264)\s*(-?\d+(?:\.\d+)?)(?![\w.])"


def _record_and_condition_lines(text: str, colmap: dict, named_files: set, max_lines: int = 14) -> list:
    """Deterministic lines for (a) records named as '<column> <value>' (e.g. 'Tree_code 607', 'ID 07PH') and
    (b) numeric conditions written as '<column><op><number>' (e.g. 'Height>0'), counted on every table with that column."""
    out = []
    q_cols = [k for k in colmap if len(k) >= 2 and re.search(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])", text, re.I)]
    conds = {}
    for key in q_cols:
        refs = sorted(colmap[key], key=lambda r: 0 if r[0] in named_files else 1)[:2]
        # (b) conditions
        for m in re.finditer(r"(?<![\w-])" + re.escape(key) + _COND_RE, text, re.I):
            op, val = m.group(1), float(m.group(2))
            op = {"\u2265": ">=", "\u2264": "<=", "=": "=="}.get(op, op)
            for sid, sub, c, df in refs:
                x = pd.to_numeric(df[c].astype(str).str.strip().str.replace(",", "", regex=False), errors="coerce")
                mask = {"==": x == val, "!=": x != val, ">": x > val, ">=": x >= val, "<": x < val, "<=": x <= val}[op]
                conds.setdefault((sid, sub), []).append((f"{c}{op}{m.group(2)}", mask, df))
                where = C.src_name(sid) + (f" [{sub}]" if sub else "")
                out.append(f"CONDITION {c} {op} {m.group(2)} in {sid} {where}: {int(mask.sum())} of {len(df)} rows "
                           f"({int(x.isna().sum())} rows blank/non-numeric, never counted as matching) [deterministic]")
        # (a) record lookups: the token right after the column name
        for m in re.finditer(r"(?<![\w-])" + re.escape(key) + r"\s*(?:=|:|is|of|no\.?|number)?\s*[\"'\u2018\u201c]?([A-Za-z0-9][\w./:-]*[A-Za-z0-9]|\d)(?![\w-])", text, re.I):
            val = m.group(1)
            if val.lower() in _LOOKUP_STOP or val.lower() == key:
                continue
            for sid, sub, c, df in refs:
                sv = df[c].astype(str).str.strip()
                mask = sv == val
                if not mask.any() and re.fullmatch(r"-?\d+(\.\d+)?", val):
                    mask = pd.to_numeric(sv, errors="coerce") == float(val)
                if not mask.any():
                    mask = sv.str.lower() == val.lower()
                n = int(mask.sum())
                if not n:
                    continue
                where = C.src_name(sid) + (f" [{sub}]" if sub else "")
                if n > 3:
                    out.append(f"RECORDS WITH {c} = {val!r} in {sid} {where}: {n} rows [deterministic]")
                    continue
                idxname = df.index.name or "row"
                for idx, r in df[mask].head(3).iterrows():
                    first = [k for k in df.columns if str(k).lower() in q_cols and k != c]
                    rest = [k for k in df.columns if k not in first and k != c and str(k) != "geometry"]
                    vals = []
                    for k in [c] + first + rest:
                        v = r[k]
                        if k in first or not (v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == ""):
                            vals.append(f"{k}={'(blank)' if v is None or str(v).strip() in ('', 'nan', 'None') else str(v)[:45]}")
                    out.append(f"RECORD {c} = {val!r} in {sid} {where} [{idxname} {idx}]: " + ", ".join(vals[:20]) + " [deterministic]")
    # (c) identity checks: 'does A (always) equal B plus C' / 'A = B + C' / 'A is the sum of B and C'
    if re.search(r"(?i)\bequal|\bsum of\b|=|\badd(s)? up\b", text) and len(q_cols) >= 3:
        pos = sorted(((m.start(), k) for k in q_cols for m in [re.search(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])", text, re.I)] if m), key=lambda t: t[0])
        order = [k for _, k in pos]
        for i in range(len(order) - 2):
            a_, b_, c_ = order[i], order[i + 1], order[i + 2]
            seg = text.lower()[pos[i][0]: pos[i + 2][0] + len(c_)]
            if not re.search(r"equal|sum of|=|add", seg) or not re.search(r"plus|\+|\band\b", seg):
                continue
            seen_tabs = set()
            for sid, sub, ca, df in colmap.get(a_, [])[:4]:
                cols_l = {str(c).strip().lower(): c for c in df.columns}
                if b_ not in cols_l or c_ not in cols_l or (sid, sub) in seen_tabs:
                    continue
                seen_tabs.add((sid, sub))
                A = pd.to_numeric(df[ca], errors="coerce"); B = pd.to_numeric(df[cols_l[b_]], errors="coerce"); Cc = pd.to_numeric(df[cols_l[c_]], errors="coerce")
                valid = A.notna() & B.notna() & Cc.notna()
                eq = valid & ((A - (B + Cc)).abs() <= 1e-9)
                where = C.src_name(sid) + (f" [{sub}]" if sub else "")
                n_diff, n_bad = int((valid & ~eq).sum()), int((~valid).sum())
                verdict = (f"so YES, {ca} always equals {cols_l[b_]} + {cols_l[c_]} in this file" if n_diff == 0 and n_bad == 0 else
                           f"so NO, it does not hold on every row of this file")
                out.append(f"IDENTITY CHECK {ca} = {cols_l[b_]} + {cols_l[c_]} in {sid} {where}: holds on {int(eq.sum())} of {len(df)} rows; "
                           f"differs on {n_diff} rows; {n_bad} rows have a blank/non-numeric value; {verdict} [deterministic]")
            break
    want_all = re.search(r"\b(both|all (?:of )?(?:these|the|those) (?:conditions|filters|criteria|rules)|together|combined|jointly|at the same time|simultaneously)\b", text, re.I)
    for (sid, sub), lst in conds.items():
        if len(lst) >= 2 and want_all and len({n.split('>')[0].split('<')[0].split('=')[0].split('!')[0] for n, _, _ in lst}) >= 2:
            allm = lst[0][1].copy()
            for _, mk, _df in lst[1:]:
                allm &= mk
            out.append(f"ALL OF {' AND '.join(n for n, _, _ in lst)} in {sid} {C.src_name(sid)}: {int(allm.sum())} rows [deterministic]")
    return list(dict.fromkeys(out))[:max_lines]


# =============================================================== misc
def num(x):
    """Convert a value or displayed text like '1,234.5', '12%' or '1 234,5' to float (None if blank)."""
    if x is None:
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    if isinstance(x, (pd.Series, list, tuple, np.ndarray)):
        vals = list(x)
        if len(vals) == 1:
            return num(vals[0])
        raise ValueError("num() expects one value, got several")
    s = str(x).strip().replace("\u00a0", "").replace(" ", "")
    if s in ("", "-", "[z]", "[x]", "[c]", ".."):
        return None
    s = s.rstrip("%")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    elif re.fullmatch(r"-?\d+,\d+", s):
        s = s.replace(",", ".")
    return float(s)


def pct(part, whole, nd=None):
    """100 * part / whole (accepts numbers or numeric text). Unrounded unless nd is given."""
    p, w = num(part), num(whole)
    v = 100.0 * p / w if w else None
    return round(v, nd) if (v is not None and nd is not None) else v


def pct_change(old, new, nd=None):
    """100 * (new - old) / old (accepts numbers or numeric text). Unrounded unless nd is given."""
    o, n = num(old), num(new)
    v = 100.0 * (n - o) / o if o else None
    return round(v, nd) if (v is not None and nd is not None) else v


def days_between(d1, d2) -> int:
    """Calendar days from d1 to d2 (d2 - d1), excluding the starting day. Accepts 'YYYY-MM-DD' strings."""
    a = pd.Timestamp(d1).normalize()
    b = pd.Timestamp(d2).normalize()
    return int((b - a).days)


def excel_serial_to_date(n) -> date:
    return (datetime(1899, 12, 30) + timedelta(days=float(n))).date()


__all__ = [n for n in dir() if not n.startswith("_")]


# =============================================================== GTFS facts for the entities a question names
_PW_MODE = {"1": "walkway", "2": "stairs", "3": "moving sidewalk", "4": "escalator", "5": "elevator/lift", "6": "fare gate", "7": "exit gate"}
_LOC_TYPE = {"0": "stop/platform", "1": "station", "2": "entrance/exit", "3": "generic node", "4": "boarding area"}
_XFER = {"0": "recommended transfer point", "1": "timed transfer", "2": "transfer needs min_transfer_time", "3": "transfer not possible",
         "4": "in-seat transfer (rider may stay on board)", "5": "in-seat transfer not allowed (must alight and re-board)"}
_ACCESS = {"": "blank (no information; inherit from parent station if any)", "0": "0 (no information)", "1": "1 (accessible / allowed)", "2": "2 (not accessible / not allowed)"}


def _lt(v) -> str:
    v = str(v).strip()
    return "0" if v in ("", "nan", "None") else v.split(".")[0]


def _code(v) -> str:
    v = str(v).strip()
    return "" if v in ("nan", "None") else v.split(".")[0] if re.fullmatch(r"\d+\.0", v) else v


def _mode_sets(context: str, question: str) -> list:
    """[(label, allowed modes or None)] from the case wording, e.g. 'The step-free model permits modes 1, 5, 6 and 7 ... Excluding lifts removes mode 5'."""
    sets = [("all modes", None)]
    m = re.search(r"(step[- ]free|without stairs|no[- ]stairs)[^.]{0,40}?permits? modes? ([\d ,and]+)", context, re.I)
    if m:
        sf = sorted({int(x) for x in re.findall(r"\d", m.group(2))})
        sets.append((f"step-free modes {sf}", set(sf)))
        lm = re.search(r"excluding lifts? removes? mode (\d)", context, re.I)
        if lm and int(lm.group(1)) in sf:
            nl = [x for x in sf if x != int(lm.group(1))]
            sets.append((f"step-free without lifts modes {nl}", set(nl)))
    elif re.search(r"stairs|step[- ]free|lift|elevator", question + " " + context, re.I):
        sets.append(("no stairs (modes except 2)", {1, 3, 4, 5, 6, 7}))
        sets.append(("no stairs and no lifts (modes 1,3,4,6,7)", {1, 3, 4, 6, 7}))
    return sets


def _pw_route(pw: pd.DataFrame, src: str, dst: str, modes=None, all_bidir: bool = False):
    """Dijkstra over pathways: (seconds, [(pathway_id, mode, seconds, from, to, reversed)]) or (None, [])."""
    import heapq
    adj = {}
    for r in pw.itertuples(index=False):
        mode = _code(r.pathway_mode)
        if modes is not None and (not mode.isdigit() or int(mode) not in modes):
            continue
        tt = str(getattr(r, "traversal_time", "")).strip()
        if tt in ("", "nan", "None"):
            continue
        t = float(tt)
        adj.setdefault(r.from_stop_id, []).append((t, r.to_stop_id, (r.pathway_id, mode, t, r.from_stop_id, r.to_stop_id, False)))
        if all_bidir or _code(r.is_bidirectional) == "1":
            adj.setdefault(r.to_stop_id, []).append((t, r.from_stop_id, (r.pathway_id, mode, t, r.to_stop_id, r.from_stop_id, True)))
    dist, prev, pq = {src: 0.0}, {}, [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst:
            break
        if d > dist.get(u, float("inf")):
            continue
        for t, v, leg in adj.get(u, []):
            if d + t < dist.get(v, float("inf")):
                dist[v] = d + t
                prev[v] = (u, leg)
                heapq.heappush(pq, (d + t, v))
    if dst not in dist:
        return None, []
    legs, node = [], dst
    while node != src:
        node, leg = prev[node]
        legs.append(leg)
    return dist[dst], legs[::-1]


def _fmt_legs(legs, short) -> str:
    return "; ".join(f"{short(a)}->{short(b)} {_PW_MODE.get(m, 'mode ' + m)} {t:g}s" + (" (bidirectional link used in reverse)" if rev else "")
                     for pid, m, t, a, b, rev in legs)


def _service_day(context: str, question: str):
    for txt in (question, context):
        m = re.search(r"service day[^.;]*?(\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4}|\d{4}-\d{2}-\d{2})", txt, re.I)
        if m:
            return pd.Timestamp(m.group(1)).date()
    return None


def _local_and_utc(day, secs: int, tz: str):
    from zoneinfo import ZoneInfo
    from datetime import timezone
    z = ZoneInfo(tz)
    noon = datetime(day.year, day.month, day.day, 12, 0, tzinfo=z).astimezone(timezone.utc)
    utc = noon - timedelta(hours=12) + timedelta(seconds=int(secs))
    return utc.astimezone(z), utc


def gtfs_facts(sids, question: str, context: str = "", max_chars: int = 3800) -> str:
    """Deterministic facts about the stops, stations, pathways, trips and transfers that the question/context name."""
    srcs = [s for s in sids if C.src_ext(s) == ".zip" or C.is_gtfs_name(C.src_name(s))]
    if not srcs:
        return ""
    g = GTFS(*srcs)
    if "stops" not in g.members:
        return ""
    text = f"{question}\n{context}"
    st = g.table("stops").drop_duplicates("stop_id")
    st["lt"] = st["location_type"].map(_lt) if "location_type" in st.columns else "0"
    S = st.set_index("stop_id")
    ids = set(S.index)
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9:_\-.]*[A-Za-z0-9]", text)
    named = []
    for t in tokens:
        if t in ids and (len(t) >= 4 or ":" in t or "_" in t) and t not in named:
            named.append(t)
    low = text.lower()
    stations = []
    for sid_, r in S[S["lt"] == "1"].iterrows():
        nm = re.sub(r"\s+(railway\s+)?station$", "", str(r["stop_name"]), flags=re.I).strip()
        if len(nm) >= 4 and re.search(r"(?<![a-z])" + re.escape(nm.lower()) + r"(?![a-z])", low):
            stations.append(sid_)
    for sid_ in named:
        p = str(S.at[sid_, "parent_station"]).strip() if "parent_station" in S.columns else ""
        if S.at[sid_, "lt"] == "1" and sid_ not in stations:
            stations.append(sid_)
        elif p and p in ids and p not in stations:
            stations.append(p)
    # short node codes such as BR1 / LI2 inside the named stations
    for code in re.findall(r"\b([A-Z]{2,3}\d{1,2})\b", question + " " + context):
        for stn in stations:
            pref = stn.rsplit("_", 1)[0] if "_" in stn else stn
            cand = [x for x in ids if x.endswith("_" + code) and (x.startswith(pref) or str(S.at[x, "parent_station"]).strip() == stn)]
            for x in cand[:1]:
                if x not in named:
                    named.append(x)
    trips_named = []
    tr = g.table("trips").drop_duplicates("trip_id") if "trips" in g.members else None
    if tr is not None:
        tids = set(tr["trip_id"])
        trips_named = [t for t in dict.fromkeys(tokens) if t in tids][:4]
    if not named and not stations and not trips_named:
        return ""
    lines = []

    def nm_(x):
        return str(S.at[x, "stop_name"]) if x in ids else x

    def short(x):
        return f"{x} ({nm_(x)})" if x in ids and nm_(x) and nm_(x) != x else x

    lev = {}
    if "levels" in g.members:
        L = g.table("levels")
        lev = {r["level_id"]: (r.get("level_index"), r.get("level_name")) for _, r in L.iterrows()}

    def access(x, col="wheelchair_boarding"):
        v = _code(S.at[x, col]) if col in S.columns else ""
        return _ACCESS.get(v, v)

    for x in named[:8]:
        r = S.loc[x]
        p = str(r.get("parent_station", "")).strip()
        part = [f"stop {x}: name={r['stop_name']!r}; location_type={_lt(r.get('location_type'))} ({_LOC_TYPE.get(r['lt'], '?')})"]
        if p and p not in ("nan", "None"):
            part.append(f"parent_station={p} ({nm_(p)}), parent wheelchair_boarding={access(p) if p in ids else '?'}")
        part.append(f"wheelchair_boarding={access(x)}")
        lv = str(r.get("level_id", "")).strip()
        if lv and lv not in ("nan", "None"):
            li = lev.get(lv, (None, None))
            part.append(f"level_id={lv!r} (level_index {li[0]}{', ' + str(li[1]) if li[1] else ''})")
        pc = str(r.get("platform_code", "")).strip()
        if pc and pc not in ("nan", "None"):
            part.append(f"platform_code={pc}")
        lines.append("; ".join(part))
    for stn in stations[:3]:
        ch = st[st["parent_station"].astype(str).str.strip() == stn] if "parent_station" in st.columns else st.iloc[0:0]
        cnt = ch["lt"].value_counts()
        part = [f"station {stn} ({nm_(stn)}): wheelchair_boarding={access(stn)}; child records by location_type: " +
                ", ".join(f"{k} {_LOC_TYPE.get(k, '?')}={v}" for k, v in sorted(cnt.items()))]
        ent = ch[ch["lt"] == "2"]
        if len(ent):
            part.append("entrances: " + ", ".join(f"{e} ({nm_(e)}, wheelchair_boarding={_code(S.at[e, 'wheelchair_boarding']) or 'blank'})" for e in ent["stop_id"][:10]))
        plat = ch[ch["lt"] == "0"]
        if len(plat):
            part.append("stops/platforms: " + ", ".join(f"{e} (platform_code {_code(S.at[e, 'platform_code']) or '-'}, {nm_(e)}, wheelchair_boarding={_code(S.at[e, 'wheelchair_boarding']) or 'blank'})" for e in plat["stop_id"][:12]))
        lines.append("; ".join(part))
    # pathway routing between named entrances/nodes and named platforms
    if "pathways" in g.members and (named or stations):
        try:
            pw = g.table("pathways")
            sets = _mode_sets(context, question)
            plats = [x for x in named if S.at[x, "lt"] == "0"]
            ents = [x for x in named if S.at[x, "lt"] in ("2", "3")]
            if plats and not [x for x in ents if S.at[x, "lt"] == "2"]:
                par = str(S.at[plats[0], "parent_station"]).strip()
                ents = ents + [e for e in st[(st["parent_station"].astype(str).str.strip() == par) & (st["lt"] == "2")]["stop_id"] if e not in ents]
            pairs = [(e, p) for e in ents[:8] for p in plats[:2]]
            if pairs:
                lines.append("PATHWAY ROUTING (minimum total traversal_time over pathways.txt; one-way links only in their recorded direction; "
                             "is_bidirectional=1 links both ways; zero times kept):")
                bidir_q = bool(re.search(r"bidirectional|both directions|two-way", question, re.I))
                for e, p in pairs:
                    for a, b in ((e, p), (p, e)):
                        res, prev_legs = [], None
                        for label, ms in sets:
                            t, legs = _pw_route(pw, a, b, ms)
                            if t is None:
                                res.append(f"{label}: no route")
                            elif prev_legs is not None and legs == prev_legs:
                                res.append(f"{label}: {t:g} s (same route)")
                            else:
                                res.append(f"{label}: {t:g} s [{_fmt_legs(legs, lambda z: z.split(':')[-1])}]")
                            prev_legs = legs if t is not None else prev_legs
                        if bidir_q:
                            t, legs = _pw_route(pw, a, b, sets[-1][1] if len(sets) > 1 else None, all_bidir=True)
                            res.append("if every link were bidirectional: " + (f"{t:g} s" if t is not None else "no route"))
                        lines.append(f"  {short(a)} -> {short(b)}: " + " | ".join(res))
                if len(ents) > 1 and plats:
                    for label, ms in sets:
                        best = []
                        for e in ents[:8]:
                            t, _ = _pw_route(pw, e, plats[0], ms)
                            if t is not None:
                                best.append((t, e))
                        if best:
                            best.sort()
                            lines.append(f"  fastest entrance to {plats[0]} ({label}): " + ", ".join(f"{e} ({nm_(e)}) {t:g} s" for t, e in best[:4]))
        except Exception as ex:
            lines.append(f"(pathway routing failed: {type(ex).__name__})")
    # straight-line distances and radius counts
    try:
        rad = re.search(r"within (\d+(?:\.\d+)?)\s*(?:m\b|metres|meters)", question, re.I)
        if named and (rad or re.search(r"closest|nearest|straight[- ]line|distance|how far", question, re.I)):
            from pyproj import Geod
            geod = Geod(ellps="WGS84")
            lat = pd.to_numeric(st["stop_lat"], errors="coerce")
            lon = pd.to_numeric(st["stop_lon"], errors="coerce")
            c0 = next((x for x in named if S.at[x, "lt"] == "0"), named[0])
            la0, lo0 = float(S.at[c0, "stop_lat"]), float(S.at[c0, "stop_lon"])
            ok = lat.notna() & lon.notna()
            _, _, d = geod.inv(np.full(int(ok.sum()), lo0), np.full(int(ok.sum()), la0), lon[ok].values, lat[ok].values)
            dist = pd.Series(d, index=st.index[ok])
            par = str(S.at[c0, "parent_station"]).strip()
            if par and par in ids:
                ent = st[(st["parent_station"].astype(str).str.strip() == par) & (st["lt"] == "2")]
                if len(ent):
                    ds = sorted((dist.get(i, np.nan), sid_) for i, sid_ in zip(ent.index, ent["stop_id"]))
                    lines.append(f"WGS84 ellipsoidal distance from {short(c0)} to the entrances of {nm_(par)}: " + ", ".join(f"{s_} ({nm_(s_)}) {v:.2f} m" for v, s_ in ds))
            if rad:
                R = float(rad.group(1))
                inside = st.loc[dist[dist <= R + 1e-6].index]
                sp = inside[inside["lt"] == "0"]
                keys = sp.apply(lambda r: str(r["parent_station"]).strip() if str(r["parent_station"]).strip() not in ("", "nan", "None") else r["stop_id"], axis=1) if len(sp) else []
                lines.append(f"records within {R:g} m of {short(c0)} (boundary included, WGS84 ellipsoidal): all location types={len(inside)} "
                             f"({', '.join(f'{k} {_LOC_TYPE.get(k, chr(63))}={v}' for k, v in sorted(inside['lt'].value_counts().items()))}); "
                             f"stops/platforms (location_type 0 or blank)={len(sp)}; station keys after collapsing those by parent_station={len(set(keys))}")
    except Exception as ex:
        lines.append(f"(distance check failed: {type(ex).__name__})")
    # trips, overnight times and transfers
    if trips_named:
        try:
            tz = None
            if "agency" in g.members:
                ag = g.table("agency")
                tz = str(ag["agency_timezone"].iloc[0]).strip() if "agency_timezone" in ag.columns and len(ag) else None
            day = _service_day(context, question)
            routes = g.table("routes").drop_duplicates("route_id").set_index("route_id") if "routes" in g.members else None
            stt = g._stop_times()
            arr_at = {}
            for t in trips_named:
                r = tr[tr["trip_id"] == t].iloc[0]
                rt = routes.loc[r["route_id"]] if routes is not None and r["route_id"] in routes.index else None
                part = [f"trip {t}: route_id={r['route_id']}" + (f" ({rt.get('route_short_name', '')} {rt.get('route_long_name', '')}, route_type={_code(rt.get('route_type'))})" if rt is not None else ""),
                        f"service_id={r['service_id']}", f"headsign={r.get('trip_headsign', '')!r}", f"direction_id={_code(r.get('direction_id'))}"]
                for c in ("block_id", "bikes_allowed", "wheelchair_accessible"):
                    if c in tr.columns:
                        v = _code(r.get(c))
                        lab = {"bikes_allowed": {"": "blank (no information)", "0": "0 (no information)", "1": "1 (at least one bicycle can be accommodated)", "2": "2 (no bicycles allowed)"},
                               "wheelchair_accessible": {"": "blank (no information)", "0": "0 (no information)", "1": "1 (vehicle can accommodate at least one wheelchair rider)", "2": "2 (no wheelchair riders can be accommodated)"}}.get(c, {})
                        part.append(f"{c}={lab.get(v, v or 'blank')}")
                x = stt[stt["trip_id"] == t].sort_values("seq")
                if len(x):
                    f0, f1 = x.iloc[0], x.iloc[-1]
                    part.append(f"{len(x)} stop_times; first stop seq {int(f0['seq'])} {short(f0['stop_id'])} departure {f0['departure_time']}; "
                                f"last stop seq {int(f1['seq'])} {short(f1['stop_id'])} arrival {f1['arrival_time']}; "
                                f"scheduled end-to-end {int(f1['arr_s'] - f0['dep_s'])} s")
                    for _, y in x.iterrows():
                        arr_at[(t, y["stop_id"])] = (y["arrival_time"], y["arr_s"], y["departure_time"], y["dep_s"])
                    if day is not None:
                        svc_on = g.active_services(day.strftime("%Y%m%d"))
                        part.append(f"service day {day.isoformat()} ({pd.Timestamp(day).day_name()}): trip active={r['service_id'] in svc_on}")
                        if tz:
                            for lab, y, col in (("first departure", f0, "dep_s"), ("last arrival", f1, "arr_s")):
                                loc, utc = _local_and_utc(day, int(y[col]), tz)
                                part.append(f"{lab} {y['departure_time' if col == 'dep_s' else 'arrival_time']} = local {loc.strftime('%Y-%m-%d %H:%M:%S')} {tz} = UTC {utc.strftime('%Y-%m-%d %H:%M:%S')}")
                    for s_ in named:
                        if (t, s_) in arr_at and s_ not in (f0["stop_id"], f1["stop_id"]):
                            a_ = arr_at[(t, s_)]
                            part.append(f"at {short(s_)} arrival {a_[0]} departure {a_[2]}")
                lines.append("; ".join(part))
            if "transfers" in g.members:
                X = g.table("transfers")
                cols = [c for c in ("from_trip_id", "to_trip_id") if c in X.columns]
                m = pd.Series(False, index=X.index)
                for c in cols:
                    m |= X[c].isin(trips_named)
                rows = X[m].head(6)
                for _, y in rows.iterrows():
                    tt_ = _code(y.get("transfer_type"))
                    mt = str(y.get("min_transfer_time", "")).strip()
                    desc = (f"transfers.txt: from_trip {y.get('from_trip_id')} at {short(y['from_stop_id'])} -> to_trip {y.get('to_trip_id')} at {short(y['to_stop_id'])}: "
                            f"transfer_type={tt_} ({_XFER.get(tt_, '?')}), min_transfer_time={mt if mt not in ('', 'nan', 'None') else 'blank (none given)'}")
                    a_ = arr_at.get((y.get("from_trip_id"), y["from_stop_id"]))
                    b_ = arr_at.get((y.get("to_trip_id"), y["to_stop_id"]))
                    if a_ and b_:
                        desc += f"; incoming arrival {a_[0]}, onward departure {b_[2]}, scheduled gap {int(b_[3] - a_[1])} s"
                    lines.append(desc)
                if not len(rows) and len(trips_named) >= 2:
                    lines.append(f"transfers.txt has no row for trips {trips_named}")
        except Exception as ex:
            lines.append(f"(trip check failed: {type(ex).__name__}: {ex})")
    return "\n".join(lines)[:max_chars]


_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30}
_GENERIC_STOP_WORDS = {"terminal", "station", "stop", "bus", "hentian", "stesen", "the", "of", "and", "de", "la", "rail", "railway"}


def _stop_groups(g, text: str) -> list:
    """[(label, [stop_ids])] for stop names written in the text (exact phrase, or all distinctive words of the name)."""
    st = g.table("stops")
    low = text.lower()
    words = set(re.findall(r"[a-z0-9]+", low))
    groups = []
    for name, grp in st.groupby(st["stop_name"].astype(str).str.strip().str.upper()):
        n = name.lower()
        if len(n) < 4:
            continue
        hit = re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", low)
        if not hit:
            dist = [w for w in re.findall(r"[a-z0-9]+", n) if w not in _GENERIC_STOP_WORDS]
            hit = len(dist) >= 2 and all(w in words for w in dist)
        if hit:
            pos = low.find(n) if n in low else min((low.find(w) for w in re.findall(r"[a-z0-9]+", n) if w in words), default=10 ** 6)
            groups.append((name, list(grp["stop_id"]), pos))
    # drop names contained in a longer matched name (e.g. 'NILAI SENTRAL' vs 'NILAI SENTRAL 2' only if the longer is written)
    out = []
    for name, ids_, pos in sorted(groups, key=lambda x: x[2]):
        out.append((name, ids_))
    return out


def gtfs_journey_facts(sids, question: str, context: str = "", max_chars: int = 3200) -> str:
    """Direct trips between the stop names a question names (in the question's order), and <=2-leg earliest
    itineraries for an 'A -> B -> C' chain written in the context (boarding/alighting restrictions respected)."""
    srcs = [s for s in sids if C.src_ext(s) == ".zip" or C.is_gtfs_name(C.src_name(s))]
    if not srcs:
        return ""
    g = GTFS(*srcs)
    if not {"stops", "stop_times", "trips"} <= set(g.members):
        return ""
    if len(g.table("stops")) > 20000 or len(g.table("trips")) > 20000:
        return ""
    dates = question_dates(question, context)
    if not dates and "calendar" in g.members:
        cal = g.table("calendar")
        if cal["start_date"].nunique() == 1 and (cal["start_date"] == cal["end_date"]).all():
            d0 = cal["start_date"].iloc[0]
            dates = [f"{d0[:4]}-{d0[4:6]}-{d0[6:8]}"]
    if not dates:
        return ""
    ymd = dates[0].replace("-", "")
    qgroups = _stop_groups(g, question)
    chain = []
    m = re.search(r"([A-Z][A-Z0-9 /]+?)\s*(?:→|->)\s*([A-Z][A-Z0-9 /]+?)(?:\s*(?:→|->)\s*([A-Z][A-Z0-9 /]+?))?(?=[.;,]|$)", context)
    if m:
        for part in [x for x in m.groups() if x]:
            ids_ = []
            for a in [a.strip() for a in part.split("/") if a.strip()]:
                grp = _stop_groups(g, a)
                ids_ += [i for n_, ii in grp if n_ == a.upper() for i in ii] or [i for _, ii in grp for i in ii]
            chain.append((part.strip(), sorted(set(ids_))))
    if not qgroups and not chain:
        return ""
    st = g._stop_times()
    act = set(g.active_trips(ymd)["trip_id"])
    st = st[st["trip_id"].isin(act)]
    routes = g.table("routes").drop_duplicates("route_id").set_index("route_id")
    trips = g.table("trips").drop_duplicates("trip_id").set_index("trip_id")

    def rname(t):
        rid = trips.at[t, "route_id"] if t in trips.index else "?"
        sn = str(routes.at[rid, "route_short_name"]).strip() if rid in routes.index and "route_short_name" in routes.columns else ""
        return f"{rid}" + (f" ({sn})" if sn and sn != rid else "")

    can_board = st if "pickup_type" not in st else st[st["pickup_type"].fillna("").str.strip() != "1"]
    can_alight = st if "drop_off_type" not in st else st[st["drop_off_type"].fillna("").str.strip() != "1"]
    times = [f"{int(h):02d}:{mi}:00" for h, mi in re.findall(r"\b([01]?\d|2[0-3])[:.]([0-5]\d)\b", question)]
    named_routes = set(re.findall(r"\b([A-Z]{1,3}\d{1,4}[A-Z]?)\b", question)) & (set(map(str, routes.index)) | set(str(x) for x in routes.get("route_short_name", [])))
    lines = [f"service date {dates[0]}: {len(act)} active trips (times are scheduled stop_times; pickup_type/drop_off_type 1 excluded)"]
    mt = re.search(r"at least (\w+) minutes?", context, re.I)
    min_gap = (int(mt.group(1)) if mt.group(1).isdigit() else _NUMWORDS.get(mt.group(1).lower())) if mt else None
    if len(times) >= 2 and min_gap is not None:
        gap = (gtfs_seconds(times[1]) - gtfs_seconds(times[0])) / 60
        lines.append(f"gap between the times in the question {times[0][:5]} -> {times[1][:5]} = {gap:g} min; the case rule needs at least {min_gap} min, "
                     f"so this connection {'satisfies' if gap >= min_gap else 'does NOT satisfy'} the transfer rule")

    def direct(ai, bi):
        bo = can_board[can_board["stop_id"].isin(ai)][["trip_id", "stop_id", "departure_time", "dep_s", "seq"]]
        al = can_alight[can_alight["stop_id"].isin(bi)][["trip_id", "stop_id", "arrival_time", "arr_s", "seq"]]
        j = bo.merge(al, on="trip_id", suffixes=("_a", "_b"))
        return j[j["seq_b"] > j["seq_a"]].sort_values(["dep_s", "arr_s"]).drop_duplicates("trip_id")

    pairs = [(qgroups[i], qgroups[i + 1]) for i in range(len(qgroups) - 1)][:3]
    if re.search(r"\b(return|back|other way|opposite direction|going the other way)\b", question, re.I):
        pairs += [(b, a) for a, b in pairs]
    for (an, ai), (bn, bi) in pairs[:4]:
        j = direct(ai, bi)
        if not len(j):
            lines.append(f"direct trips {an} -> {bn}: none on {dates[0]}")
            continue
        rows = [(rname(r.trip_id), r.trip_id, r.departure_time, r.arrival_time, r.stop_id_a, r.stop_id_b, r.dep_s) for r in j.itertuples()]
        head = f"direct trips {an} -> {bn} on {dates[0]}: {len(rows)} in the day; first departure {rows[0][2]} {rows[0][0]}, last departure {rows[-1][2]} {rows[-1][0]}"
        if len(times) >= 2:
            t0, t1 = gtfs_seconds(times[0]), gtfs_seconds(times[1])
            win = [x for x in rows if t0 <= x[6] < t1]
            incl = sum(1 for x in rows if t0 <= x[6] <= t1)
            head += f"; departing {times[0][:5]} <= time < {times[1][:5]}: {len(win)} (with {times[1][:5]} included: {incl})"
            sel = win
        elif times:
            sel = [x for x in rows if x[6] >= gtfs_seconds(times[0])]
            head += f"; from {times[0][:5]}"
        else:
            sel = rows
        lines.append(head + ": " + "; ".join(f"{r_} trip {t_} dep {d_} ({sa}) arr {a_} ({sb})" for r_, t_, d_, a_, sa, sb, _ in sel[:10]))
        for rn in sorted(named_routes):
            rr = [x for x in (sel if len(times) >= 2 else rows) if x[0].split(" ")[0] == rn or f"({rn})" in x[0]]
            if rr:
                lines.append(f"  route {rn} only: " + "; ".join(f"dep {d_} arr {a_}" for _, _, d_, a_, _, _, _ in rr[:16]))
    if len(chain) == 3 and times and re.search(r"earliest|arriv|reach|get (me )?there|journey|connection|works|as early|by \d", question, re.I):
        mt = re.search(r"at least (\w+) minutes?", context, re.I)
        mins = (int(mt.group(1)) if mt.group(1).isdigit() else _NUMWORDS.get(mt.group(1).lower(), 0)) if mt else 0
        origin_i = 0
        for i, (cn, ci) in enumerate(chain):
            if any(set(ci) & set(qi) for _, qi in qgroups):
                origin_i = i
                break
        origin_i = min(origin_i, 1)
        try:
            it = g.itineraries(chain[origin_i][1], chain[2][1], ymd, times[0], via_ids=chain[1][1] if origin_i == 0 else None,
                               min_transfer_s=mins * 60, max_legs=2 if origin_i == 0 else 1, top=4)
            if len(it):
                lines.append(f"earliest itineraries {chain[origin_i][0]} -> {chain[2][0]} departing at or after {times[0][:5]}"
                             + (f" (at most 2 legs; transfer within {chain[1][0]} needs >= {mins} min)" if origin_i == 0 else " (direct)") + ":")
                for r in it.itertuples():
                    if r.legs == 1:
                        lines.append(f"  1 leg: {rname(r.leg1_trip)} trip {r.leg1_trip} dep {r.board} ({r.board_stop}) -> arr {r.arrive} ({r.alight_stop})")
                    else:
                        lines.append(f"  2 legs: {rname(r.leg1_trip)} trip {r.leg1_trip} dep {r.board} ({r.board_stop}) -> arr {r.transfer_arrive} ({r.transfer_stop}); "
                                     f"{rname(r.leg2_trip)} trip {r.leg2_trip} dep {r.leg2_depart} ({r.leg2_board_stop}) -> arr {r.arrive} ({r.alight_stop})")
            else:
                lines.append(f"no itinerary {chain[origin_i][0]} -> {chain[2][0]} departing at or after {times[0][:5]} under the transfer rule")
        except Exception as ex:
            lines.append(f"(itinerary search failed: {type(ex).__name__})")
    return "\n".join(lines)[:max_chars]


# =============================================================== CityJSON facts for the objects a question names
def is_cityjson(s) -> bool:
    """CityJSON file, CityJSONFeature or a page (collection) of CityJSONFeatures."""
    if C.src_ext(s) not in (".json", ".city.json", ".jsonl"):
        return False
    try:
        o = read_json(s)
    except Exception:
        return False
    if not isinstance(o, dict):
        return False
    if str(o.get("type", "")).startswith("CityJSON") or "CityObjects" in o:
        return True
    f = o.get("features")
    return isinstance(f, list) and bool(f) and isinstance(f[0], dict) and ("CityObjects" in f[0] or str(f[0].get("type", "")).startswith("CityJSON"))
def _cj_semantic_polys(geom: dict):
    """[(polygon, semantic type, semantic surface attributes)] for one CityJSON geometry."""
    t, b = geom["type"], geom["boundaries"]
    sem = geom.get("semantics") or {}
    surfaces, values = sem.get("surfaces", []), sem.get("values")
    out = []

    def lab(v):
        return (surfaces[v].get("type"), {k: x for k, x in surfaces[v].items() if k != "type"}) if v is not None and v < len(surfaces) else (None, {})
    if t in ("MultiSurface", "CompositeSurface"):
        for i, poly in enumerate(b):
            out.append((poly,) + lab(values[i] if values else None))
    elif t == "Solid":
        for s, shell in enumerate(b):
            for i, poly in enumerate(shell):
                out.append((poly,) + lab(values[s][i] if values else None))
    elif t in ("MultiSolid", "CompositeSolid"):
        for k, solid in enumerate(b):
            for s, shell in enumerate(solid):
                for i, poly in enumerate(shell):
                    out.append((poly,) + lab(values[k][s][i] if values else None))
    return out


def cityjson_facts(sids, question: str, context: str = "", max_chars: int = 3200) -> str:
    """Distinct objects across CityJSON pages; for the buildings the question/context names: attributes and,
    per LoD, closed-solid volume and 3D/plan areas by semantic surface; optional roof screen from the context."""
    srcs = [s for s in sids if is_cityjson(s)]
    if not srcs:
        return ""
    objs = cityjson_objects(*srcs)
    lines = []
    types = {}
    for k, v in objs.items():
        types.setdefault(v["type"], []).append(k)
    page_info = []
    for s in srcs:
        o = read_json(s)
        feats = o.get("features") if isinstance(o.get("features"), list) else [o]
        n_obj = sum(len(f.get("CityObjects", {})) for f in feats)
        meta = {k: o.get(k) for k in ("numberMatched", "numberReturned", "type") if k in o}
        page_info.append(f"{C.src_name(s)}: {len(feats)} features, {n_obj} CityObjects" + (f", {meta}" if meta else ""))
    lines.append("pages: " + " | ".join(page_info))
    lines.append("distinct CityObject ids across pages: " + ", ".join(f"{t}={len(ids)}" for t, ids in types.items()) +
                 f"; objects appearing on more than one page: {sum(1 for v in objs.values() if len(set(v['pages'])) > 1)}")
    text = f"{question}\n{context}"
    toks = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9._\-]{6,}", text))
    named = [k for k in objs if objs[k]["type"] == "Building" and any(t == k or (t.isdigit() and t in k) or (len(t) > 10 and k.endswith(t)) for t in toks)]

    def geo_rows(oid):
        rows = []
        for gm in objs[oid]["geometry"]:
            sp = _cj_semantic_polys(gm)
            areas = {}
            for poly, st_, _ in sp:
                a = areas.setdefault(st_ or "unlabelled", [0, 0.0, 0.0])
                a[0] += 1
                a[1] += surface_area(poly)
                a[2] += plan_area(poly)
            vol = solid_volume([p for p, _, _ in sp]) if gm["type"] in ("Solid", "MultiSolid", "CompositeSolid") else None
            rows.append(f"LoD {gm['lod']} {gm['type']}: {len(sp)} faces" + (f", closed-solid volume {vol:.3f} m3" if vol is not None else "") + "; " +
                        "; ".join(f"{k} {n} faces 3D area {a3:.3f} m2 (top-down {a2:.3f} m2)" for k, (n, a3, a2) in areas.items()))
        return rows
    for oid in named[:2]:
        o = objs[oid]
        attrs = "; ".join(f"{k}={v}" for k, v in o["attributes"].items())[:1400]
        lines.append(f"building {oid}: attributes: {attrs}")
        for part in [oid] + [c for c in o.get("children", []) if c in objs][:3]:
            for r in geo_rows(part):
                lines.append(f"  {part} {r}")
    # roof screen from attribute ranges written in the context (e.g. 'b3_hellingshoek 15°–50°')
    sem_keys = set()
    for v in list(objs.values())[:50]:
        for gm in v["geometry"]:
            for _, _, at in _cj_semantic_polys(gm)[:20]:
                sem_keys |= set(at)
    rng = {}
    for k in sem_keys:
        m = re.search(re.escape(k) + r"\s*(-?\d+(?:\.\d+)?)\s*°?\s*(?:–|-|to)\s*(-?\d+(?:\.\d+)?)", context)
        if m:
            rng[k] = (float(m.group(1)), float(m.group(2)))
    if rng:
        lodm = re.search(r"LoD\s*(\d(?:\.\d)?)", context)
        lod = lodm.group(1) if lodm else None
        tot, n_faces, n_b = 0.0, 0, 0
        for oid, v in objs.items():
            if v["type"] != "Building":
                continue
            got = False
            for part in [oid] + [c for c in v.get("children", []) if c in objs]:
                for gm in objs[part]["geometry"]:
                    if lod and str(gm["lod"]) != lod:
                        continue
                    for poly, st_, at in _cj_semantic_polys(gm):
                        if st_ != "RoofSurface":
                            continue
                        if all(k in at and at[k] is not None and lo <= float(at[k]) <= hi for k, (lo, hi) in rng.items()):
                            tot += surface_area(poly)
                            n_faces += 1
                            got = True
            n_b += got
        lines.append(f"roof screen {', '.join(f'{k} {lo:g}..{hi:g} inclusive' for k, (lo, hi) in rng.items())}" + (f" at LoD {lod}" if lod else "") +
                     f": {n_faces} RoofSurface faces on {n_b} buildings, 3D area {tot:.3f} m2")
    return "\n".join(lines)[:max_chars]
