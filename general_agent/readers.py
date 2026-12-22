"""Deterministic readers for the supplied file formats (exposed to model-written analysis code).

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
    raw_bytes = p.read_bytes()
    if len(raw_bytes) > 3_000_000:              # large file: C reader when every record is one physical line
        head, enc = C.decode_bytes(raw_bytes[:200_000])
        delim = C.sniff_delimiter(head[:5000])
        try:
            enc = "utf-8-sig" if raw_bytes[:3] == b"\xef\xbb\xbf" or enc == "utf-8" else "cp1252"
            df = pd.read_csv(io.BytesIO(raw_bytes), sep=delim, dtype=str, keep_default_na=False, na_filter=False, encoding=enc, engine="c", skip_blank_lines=False)
            nl = raw_bytes.count(b"\n")
            if nl in (len(df) + 1, len(df)):
                df = df.astype(object)
                df.index = pd.RangeIndex(2, len(df) + 2, name="line")
                return df if raw else _infer(df)
        except Exception:
            pass
    text, _enc = C.decode_bytes(raw_bytes)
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
        rows, markers = {}, {}
        for (r, c), (v, t) in cells.items():
            # statistical status markers ('[z]', '..', '-') stand for a missing value: neither a label nor a number
            if isinstance(v, str) and re.fullmatch(r"\s*(\[[a-z][a-z ]{0,18}\](\s*\[[a-z][a-z ]{0,18}\])*|\.{1,3}|[-–—:]|n/?a|N/?A|x)\s*", v, re.I):
                markers[(r, c)] = v.strip()
                continue
            rows.setdefault(r, {})[c] = (v, t)
        year_cols = set()                 # columns headed 'Year' whose values are years: labels of side-by-side tables
        for (r, c), (v, t) in cells.items():
            if isinstance(v, str) and re.fullmatch(r"\s*(year|years|calendar year|financial year|jahr|ann[ée]e|anno|år|vuosi)\s*", v, re.I):
                below = [cells[(rr, c)][0] for rr in range(r + 1, r + 6) if (rr, c) in cells]
                if below and all(yearlike(x) or (isinstance(x, str) and re.match(r"\s*(19|20)\d\d", x)) for x in below):
                    year_cols.add(c)
        label = {}
        for r, cs in rows.items():
            cols = sorted(cs)
            for i, c in enumerate(cols):
                v, t = cs[c]
                is_label = (not is_num(v)) or (yearlike(v) and ((i == 0 and len(cols) > 1) or c in year_cols))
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
        def upper_label(hr, c, label_cols):
            """Group heading above a header cell (two-level headers): the label at or left of the column in the row above, when that row is sparser."""
            prev = [rr for rr in sorted_rows if rr < hr and rr not in data_rows]
            if not prev or hr - prev[-1] > 2:
                return None
            up = rows[prev[-1]]
            cand = [cc for cc in sorted(up) if cc not in label_cols and ((not is_num(up[cc][0])) or yearlike(up[cc][0]))]
            low = [cc for cc in rows[hr] if cc not in label_cols]
            if not cand or len(cand) >= len(low) or len(up) < 2 and len(cand) < 2:
                return None
            at = [cc for cc in cand if cc <= c]
            txt = re.sub(r"\s+", " ", disp(*up[at[-1]])).strip() if at else ""
            if re.match(r"(?i)(table|tab\.|figure|chart)\s*\w*\d", txt) or ":" in txt or len(txt) > 40:
                return None                               # a title of a sub-table, kept as its heading
            return txt if txt else None
        for (r, c), (v, t) in cells.items():
            if (r, c) in markers:
                if r not in rows or not any(h < r for h in hdr_sorted):
                    continue
            elif not is_num(v) or label.get((r, c)) or (r in header_rows and yearlike(v)):
                continue
            left = [cc for cc in sorted(rows[r]) if cc < c and label.get((r, cc))]
            yl = [cc for cc in left if cc in year_cols]
            if yl:                                    # side-by-side tables: the year column of this table only
                left = [cc for cc in left if cc >= yl[-1]]
            # statistical status markers ('[z]', '[x]', '[c]', '[note 3]') are not row labels: use the label before them
            real = [cc for cc in left if not re.fullmatch(r"\s*\[(?:[a-z]|note \d+|r|p|e)\]\s*", disp(*rows[r][cc]), re.I)]
            left = real or left
            # several label columns (e.g. year + service type): labels between this cell and the previous block of numbers
            run, seen_label = [], False
            for cc in sorted((x for x in rows[r] if x < c), reverse=True):
                if label.get((r, cc)):
                    if cc in left:
                        run.append(cc)
                    seen_label = True
                elif seen_label and is_num(rows[r][cc][0]):
                    break
            run = run[::-1] or left[-1:]
            labs = [re.sub(r"\s+", " ", disp(*rows[r][cc])).strip() for cc in run][:4]
            row_label = " | ".join(x for x in labs if x) if labs else None
            col_label, block = None, None
            for hr in reversed([h for h in hdr_sorted if h < r]):
                if c in rows[hr]:
                    col_label = disp(*rows[hr][c])
                    up = upper_label(hr, c, set(left))
                    if up and up != col_label:
                        col_label = f"{up} | {col_label}"
                    hcols = sorted(rows[hr])
                    block = disp(*rows[hr][hcols[0]]) if hcols and hcols[0] < c and (hcols[0] in left or not left) else None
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
                         "heading": heading_for(c, r), "block": block, "row_label": row_label, "col_label": col_label, "value": float(v) if (r, c) not in markers else float("nan"), "text": t})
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
_LIG = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st", "\u00ad": ""})


def unlig(s):
    """PDF text layers keep typographic ligatures (U+FB01 'fi', U+FB02 'fl', ...) and soft hyphens: spell them out so names match typed text."""
    return s.translate(_LIG) if isinstance(s, str) else s


@lru_cache(maxsize=64)
def _doc_pages(sid: str):
    p = C.src_path(sid)
    ext = C.src_ext(sid)
    if ext == ".pdf":
        import fitz
        d = fitz.open(p)
        return [(f"page {i+1}", unlig(pg.get_text())) for i, pg in enumerate(d)]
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


def xsd_fields(src) -> pd.DataFrame:
    """Elements of an XML schema with their documentation and enumerated values: name, type, documentation, values."""
    from lxml import etree
    sid = _sid(src)
    key = ("xsd", sid)
    if key in _CACHE:
        return _CACHE[key]
    X = "{http://www.w3.org/2001/XMLSchema}"
    root = etree.parse(str(C.src_path(sid))).getroot()

    def text(el):
        return " ".join(re.sub(r"\s+", " ", "".join(d.itertext())).strip() for d in el.findall(f"{X}annotation/{X}documentation"))[:400]

    def enums(el):
        return [e.get("value") + (f" ({text(e)})" if text(e) else "") for e in el.iter(f"{X}enumeration") if e.get("value")]
    types = {t.get("name"): t for t in root.iter(f"{X}simpleType") if t.get("name")}
    rows = []
    for el in root.iter(f"{X}element", f"{X}attribute"):
        n = el.get("name")
        if not n:
            continue
        ty = (el.get("type") or "").split(":")[-1]
        vals = enums(el) or (enums(types[ty]) if ty in types else [])
        d = text(el) or (text(types[ty]) if ty in types else "")
        if d or vals:
            rows.append({"name": n, "type": ty, "documentation": d, "values": "; ".join(vals[:30])})
    out = pd.DataFrame(rows, columns=["name", "type", "documentation", "values"]).drop_duplicates()
    _CACHE[key] = out
    return out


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
    if any(abs(float(v)) > lim for v, lim in ((lon1, 360), (lat1, 90), (lon2, 360), (lat2, 90))):
        raise ValueError("geodesic_distance needs longitude, latitude in degrees (lon1, lat1, lon2, lat2); these are projected coordinates: use geometry.distance(other_geometry) in metres")
    return Geod(ellps="WGS84").inv(lon1, lat1, lon2, lat2)[2]


def geodesic_area(geom) -> float:
    """Geodesic area (m², absolute) of a lon/lat polygon geometry on the WGS84 ellipsoid."""
    from pyproj import Geod
    if max(abs(v) for v in geom.bounds) > 360:
        raise ValueError("geodesic_area needs a geometry in longitude/latitude degrees; this one is projected: use geometry.area (m2)")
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


class JsonText(str):
    """JSON text of a record as stored; also readable like a dict: x.get('name'), x['name'] (with or without the 'p.' prefix)."""

    def _d(self):
        try:
            d = json.loads(self)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def get(self, key, default=None):
        d = self._d()
        if key in d:
            return d[key]
        return d.get(key[2:], default) if isinstance(key, str) and key.startswith("p.") else default

    def __getitem__(self, key):
        if isinstance(key, str):
            v = self.get(key, KeyError)
            if v is KeyError:
                raise KeyError(f"{key!r}; keys: {list(self._d())[:30]}")
            return v
        return str.__getitem__(self, key)

    def keys(self):
        return self._d().keys()

    def items(self):
        return self._d().items()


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

    def services(self, yyyymmdd) -> pd.DataFrame:
        """Every service_id with: in_weekday_pattern (calendar.txt), exception (calendar_dates.txt on that date), runs (both applied), trips."""
        ymd = str(yyyymmdd).replace("-", "")[:8]
        week = self.active_services_weekday_only(ymd) if "calendar" in self.members else set()
        runs = self.active_services(ymd)
        exc = {}
        if "calendar_dates" in self.members:
            cd = self.table("calendar_dates")
            for r in cd[cd["date"].str.strip() == ymd].itertuples():
                exc[r.service_id] = {"1": "added", "2": "removed"}.get(str(r.exception_type).strip(), str(r.exception_type))
        n = self.table("trips")["service_id"].value_counts()
        ids = [x for x in dict.fromkeys(list(self.table("calendar")["service_id"]) if "calendar" in self.members else []) ] + [x for x in exc if "calendar" not in self.members or x not in set(self.table("calendar")["service_id"])]
        return pd.DataFrame([{"service_id": x, "in_weekday_pattern": x in week, "exception": exc.get(x, ""), "runs": x in runs, "trips": int(n.get(x, 0))} for x in ids])

    def stop_ids(self, stop) -> list:
        """stop_id values for a stop given by id(s) or name (exact name first, else names containing it); a station gives its platforms too."""
        st = self.table("stops")
        if isinstance(stop, pd.DataFrame):
            stop = list(stop["stop_id"])
        if not isinstance(stop, str):
            out = []
            for x in stop:
                out += self.stop_ids(str(x)) if str(x) in set(st["stop_id"]) else [str(x)]
            return list(dict.fromkeys(out))
        if (st["stop_id"] == stop).any():
            ids = [stop]
        else:
            nm = st["stop_name"].fillna("").str.strip().str.lower()
            k = stop.strip().lower()
            ids = list(st.loc[nm == k, "stop_id"]) or list(st.loc[nm.str.contains(k, regex=False), "stop_id"])
        if not ids:
            import difflib
            raise KeyError(f"no stop {stop!r}; closest names: {difflib.get_close_matches(stop, [str(x) for x in st['stop_name'].dropna().unique()], n=5, cutoff=0.4)}")
        if "parent_station" in st:
            ids += list(st.loc[st["parent_station"].isin(ids), "stop_id"])
        return list(dict.fromkeys(ids))

    @staticmethod
    def clock(t, yyyymmdd) -> str:
        """Local date and clock time of a GTFS time on a service date ('25:40:00' on 20260612 -> '2026-06-13 01:40:00')."""
        if t is None or (isinstance(t, float) and math.isnan(t)) or not str(t).strip():
            return ""
        sec = gtfs_seconds(t)
        return (datetime.strptime(str(yyyymmdd).replace("-", "")[:8], "%Y%m%d") + timedelta(seconds=sec)).strftime("%Y-%m-%d %H:%M:%S")

    def timetable(self, yyyymmdd, route=None, from_stop=None, to_stop=None, via=None, after="00:00:00", before="72:00:00", direction=None) -> pd.DataFrame:
        """One row per trip of a service date (calendar exceptions applied), sorted by departure: trip_id, route, headsign, service_id, from_stop, departs,
        departs_local (date and clock), to_stop, arrives, arrives_local, minutes, pickup_type (at from_stop), drop_off_type (at to_stop), calls_at_via.
        route = route_short_name or route_id; stops = stop_id or stop name; without from_stop/to_stop the first/last stop of the trip is used."""
        ymd = str(yyyymmdd).replace("-", "")[:8]
        tr = self.active_trips(ymd)
        rt = self.table("routes")
        if route is not None:
            names = [route] if isinstance(route, str) else [str(x) for x in route]
            sn = rt["route_short_name"].fillna("").str.strip() if "route_short_name" in rt else pd.Series("", index=rt.index)
            ids = rt[sn.isin(names) | rt["route_id"].isin(names)]["route_id"]
            if not len(ids):
                ln = rt["route_long_name"].fillna("").str.lower() if "route_long_name" in rt else pd.Series("", index=rt.index)
                ids = rt[ln.isin([x.lower() for x in names])]["route_id"]
            if not len(ids):
                raise KeyError(f"no route {route!r}; route_short_name values: {sorted(set(sn))[:40]}")
            tr = tr[tr["route_id"].isin(ids)]
        if direction is not None and "direction_id" in tr:
            tr = tr[tr["direction_id"].astype(str).str.strip() == str(direction)]
        st = self._stop_times()
        st = st[st["trip_id"].isin(set(tr["trip_id"]))].sort_values(["trip_id", "seq"], kind="stable")
        fi = None if from_stop is None else set(self.stop_ids(from_stop))
        ti = None if to_stop is None else set(self.stop_ids(to_stop))
        vi = None if via is None else set(self.stop_ids(via))
        rname = rt.set_index("route_id")["route_short_name"].to_dict() if "route_short_name" in rt else {}
        lo, hi = gtfs_seconds(after), gtfs_seconds(before)
        extra = [c for c in ("pickup_type", "drop_off_type") if c in st]
        cols = ["trip_id", "stop_id", "seq", "departure_time", "arrival_time", "dep_s", "arr_s"] + extra
        a = (st if fi is None else st[st["stop_id"].isin(fi)]).drop_duplicates("trip_id")[cols]
        if ti is None:
            b = st.drop_duplicates("trip_id", keep="last")[cols]
        else:
            b = st[st["stop_id"].isin(ti)][cols].merge(a[["trip_id", "seq"]].rename(columns={"seq": "seq0"}), on="trip_id")
            b = b[b["seq"] > b["seq0"]].drop_duplicates("trip_id")[cols]
        t = a.merge(b, on="trip_id", suffixes=("_a", "_b"))
        t = t[t["seq_b"] >= t["seq_a"]]
        dep = t["dep_s_a"].where(t["dep_s_a"].notna(), t["arr_s_a"])
        arr = t["arr_s_b"].where(t["arr_s_b"].notna(), t["dep_s_b"])
        t = t.assign(dep_s=dep, minutes=((arr - dep) / 60).round(2))
        t = t[t["dep_s"].isna() | ((t["dep_s"] >= lo) & (t["dep_s"] < hi))]
        m = tr.set_index("trip_id")
        out = pd.DataFrame({"trip_id": t["trip_id"].values, "route": [rname.get(x, x) for x in t["trip_id"].map(m["route_id"])], "headsign": t["trip_id"].map(m["trip_headsign"]).values if "trip_headsign" in m else "",
                            "service_id": t["trip_id"].map(m["service_id"]).values, "from_stop": t["stop_id_a"].values, "departs": t["departure_time_a"].values,
                            "departs_local": [self.clock(x, ymd) for x in t["departure_time_a"]], "to_stop": t["stop_id_b"].values, "arrives": t["arrival_time_b"].values,
                            "arrives_local": [self.clock(x, ymd) for x in t["arrival_time_b"]], "minutes": t["minutes"].values,
                            "pickup_type": t["pickup_type_a"].values if "pickup_type" in extra else "", "drop_off_type": t["drop_off_type_b"].values if "drop_off_type" in extra else "", "dep_s": t["dep_s"].values})
        for c in ("direction_id", "wheelchair_accessible"):
            if c in m:
                out[c] = out["trip_id"].map(m[c])
        if vi is not None:
            out["calls_at_via"] = out["trip_id"].isin(set(st.loc[st["stop_id"].isin(vi), "trip_id"]))
        return out.sort_values("dep_s", kind="stable").reset_index(drop=True)

    def route_shapes(self, route) -> list:
        """[(shape_id, geodesic length in metres, number of trips)] of a route (short name or id), most used first."""
        rt, tr = self.table("routes"), self.table("trips")
        sn = rt["route_short_name"].astype(str).str.strip() if "route_short_name" in rt else pd.Series("", index=rt.index)
        t = tr[tr["route_id"].isin(rt[(sn == str(route)) | (rt["route_id"] == str(route))]["route_id"])]
        if "shape_id" not in t or "shapes" not in self.members:
            return []
        from pyproj import Geod
        g, sh, out = Geod(ellps="WGS84"), self.table("shapes"), []
        for s_, n in t["shape_id"].value_counts().head(6).items():
            x = sh[sh["shape_id"] == s_].copy()
            if not len(x):
                continue
            x["k"] = pd.to_numeric(x["shape_pt_sequence"], errors="coerce")
            x = x.sort_values("k")
            out.append((s_, float(g.line_length(pd.to_numeric(x["shape_pt_lon"]).to_numpy(), pd.to_numeric(x["shape_pt_lat"]).to_numpy())), int(n)))
        return out

    def transfer_rule(self, from_stop, to_stop) -> pd.DataFrame:
        """Rows of transfers.txt that apply between two stops (platform level and through their parent stations)."""
        tf, st = self.table("transfers"), self.table("stops")
        par = st.set_index("stop_id")["parent_station"].to_dict() if "parent_station" in st else {}

        def ids(x):
            base = self.stop_ids(x)
            return set(base) | {par.get(i) for i in base if par.get(i)}
        return tf[tf["from_stop_id"].isin(ids(from_stop)) & tf["to_stop_id"].isin(ids(to_stop))]

    def stop_facts(self, stop) -> pd.DataFrame:
        """Records of a stop (and its platforms) with wheelchair_boarding as written and as inherited from the parent station (blank platform value)."""
        st = self.table("stops")
        d = st[st["stop_id"].isin(self.stop_ids(stop))].copy()
        if "wheelchair_boarding" in d and "parent_station" in d:
            wb = st.set_index("stop_id")["wheelchair_boarding"].to_dict()
            d["wheelchair_boarding_effective"] = [w if str(w).strip() not in ("", "0", "nan") else wb.get(p, w) for w, p in zip(d["wheelchair_boarding"], d["parent_station"])]
        return d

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

    def departures(self, stop_ids, yyyymmdd, after: str = "00:00:00", before: str = "72:00:00", route_short_name=None) -> pd.DataFrame:
        """Boardable departures (pickup_type != 1) from any of stop_ids (ids or a stop name) on a service date, after <= time < before."""
        stop_ids = self.stop_ids(stop_ids)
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
        from_ids, to_ids = self.stop_ids(from_ids), self.stop_ids(to_ids)
        via_ids = None if via_ids is None else self.stop_ids(via_ids)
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
def image_ocr(src, tile: int = 1600, overlap: int = 300) -> pd.DataFrame:
    """OCR text items of a raster image (RapidOCR: ONNX text detector + CRNN recogniser, non-generative): overlapping tiles at full
    resolution for small text plus the reduced whole image for large text; of overlapping readings the more complete one is kept.
    Returns DataFrame(text, conf, x0, y0, x1, y1, cx, cy) in full-image pixel coordinates; cached on disk."""
    sid = _sid(src)
    cache = C.CACHE_DIR / "ocr" / f"{sid}_v2.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    from rapidocr_onnxruntime import RapidOCR
    im = Image.open(C.src_path(sid)).convert("RGB")
    W, Hh = im.size
    eng = RapidOCR()
    rows = []

    def read(img, ox, oy, scale, level, tw, th):
        res, _ = eng(np.array(img))
        for box, txt, conf in (res or []):
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            # a box that touches an inner tile border is probably cut off
            cut = (min(xs) <= 3 and ox > 0) or (min(ys) <= 3 and oy > 0) or (max(xs) >= tw - 3 and ox + tw * scale < W) or (max(ys) >= th - 3 and oy + th * scale < Hh)
            rows.append({"text": str(txt), "conf": float(conf), "x0": ox + min(xs) * scale, "y0": oy + min(ys) * scale, "x1": ox + max(xs) * scale, "y1": oy + max(ys) * scale, "level": level, "cut": bool(cut)})
    step = tile - overlap
    for y in range(0, max(Hh - overlap, 1), step):
        for x in range(0, max(W - overlap, 1), step):
            c = im.crop((x, y, min(x + tile, W), min(y + tile, Hh)))
            read(c, x, y, 1.0, 0, c.size[0], c.size[1])
    if max(W, Hh) > tile:
        for side in (1800, 3600):                      # large lettering: the whole image in reduced size
            f = max(W, Hh) / side
            if f > 1.15:
                small = im.resize((max(1, round(W / f)), max(1, round(Hh / f))))
                if side <= 1800:
                    read(small, 0, 0, f, 1, *small.size)
                else:
                    for y in range(0, max(small.size[1] - overlap, 1), step):
                        for x in range(0, max(small.size[0] - overlap, 1), step):
                            c = small.crop((x, y, min(x + tile, small.size[0]), min(y + tile, small.size[1])))
                            read(c, x * f, y * f, f, 1, *c.size)
    df = pd.DataFrame(rows, columns=["text", "conf", "x0", "y0", "x1", "y1", "level", "cut"])
    if len(df):
        # complete readings first (not cut, longer, surer); drop readings whose box mostly lies in an accepted one
        df["score"] = df["conf"] * (df["text"].str.len().clip(upper=40) ** 0.5) * np.where(df["cut"], 0.4, 1.0)
        df = df.sort_values("score", ascending=False).reset_index(drop=True)
        B = df[["x0", "y0", "x1", "y1"]].to_numpy()
        area = np.maximum((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]), 1.0)
        keep = []
        for i in range(len(df)):
            if keep:
                K = B[keep]
                w = np.minimum(K[:, 2], B[i, 2]) - np.maximum(K[:, 0], B[i, 0])
                h = np.minimum(K[:, 3], B[i, 3]) - np.maximum(K[:, 1], B[i, 1])
                inter = np.clip(w, 0, None) * np.clip(h, 0, None)
                if (inter / np.minimum(area[keep], area[i]) > 0.55).any():
                    continue
            keep.append(i)
        df = df.loc[keep].drop(columns=["score", "level", "cut"]).reset_index(drop=True)
        df["cx"], df["cy"] = (df.x0 + df.x1) / 2, (df.y0 + df.y1) / 2
        df = df[df["conf"] >= 0.5].reset_index(drop=True)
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
    """Building storeys: Name, raw Elevation (project length unit), Elevation_m (metres), number of aggregated IfcSpace children."""
    f = _ifc(src)
    try:
        import ifcopenshell.util.unit as U
        scale = float(U.calculate_unit_scale(f))
    except Exception:
        scale = None
    rows = []
    for s in f.by_type("IfcBuildingStorey"):
        kids = [o for rel in (s.IsDecomposedBy or []) for o in rel.RelatedObjects]
        rows.append({"Name": s.Name, "Elevation_raw": s.Elevation,
                     "Elevation_m": round(float(s.Elevation) * scale, 4) if scale and s.Elevation is not None else None, "GlobalId": s.GlobalId,
                     "n_spaces_aggregated": sum(1 for k in kids if k.is_a("IfcSpace")),
                     "n_children": len(kids)})
    return pd.DataFrame(rows)


def ifc_spaces(src) -> pd.DataFrame:
    """One row per IfcSpace: GlobalId, Name, LongName, storey (via aggregation) and every property as
    'Pset.Property' columns (native values; decimal-comma text such as '63,8' stays text)."""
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


NOTES_R: list = []                  # notes of the calculators for the running program (collected by the worker)


class Percent(float):
    """A percentage (0-100 scale) that is also printed correctly by '%' format codes ('{:.2%}'); arithmetic gives plain floats,
    except that multiplying by 100 again is ignored (with a note)."""

    def __format__(self, spec):
        return format(float(self) / 100.0 if spec.endswith("%") else float(self), spec)

    def __mul__(self, other):
        if isinstance(other, (int, float)) and not isinstance(other, bool) and float(other) == 100.0:
            NOTES_R.append("pct()/pct_change() already return a percentage (0-100): the extra * 100 was ignored")
            return Percent(float(self))
        return float.__mul__(self, other)

    __rmul__ = __mul__

    def __round__(self, nd=None):
        return Percent(round(float(self), nd)) if nd is not None else round(float(self))


def _vec(x):
    return isinstance(x, (pd.Series, np.ndarray, list, tuple)) and not isinstance(x, str)


def _flat(x):
    """A one-element array/Series becomes its value; a 2-D array becomes 1-D (pd.to_numeric takes 1-D input only)."""
    if isinstance(x, (np.ndarray, pd.Series)) and x.size == 1:
        v = np.asarray(x).ravel()[0]
        return v.item() if isinstance(v, np.generic) else v
    if isinstance(x, np.ndarray) and x.ndim > 1:
        return x.ravel()
    return x


def pct(part, whole, nd=None):
    """100 * part / whole (numbers, numeric text, or Series/arrays element by element). NaN when whole is 0. Unrounded unless nd is given."""
    part, whole = _flat(part), _flat(whole)
    if _vec(part) or _vec(whole):
        p = pd.to_numeric(part, errors="coerce") if _vec(part) else num(part)
        w = pd.to_numeric(whole, errors="coerce") if _vec(whole) else num(whole)
        v = 100.0 * p / (w.replace(0, np.nan) if isinstance(w, pd.Series) else (np.where(np.asarray(w) == 0, np.nan, w) if _vec(whole) else (w or np.nan)))
        return v.round(nd) if nd is not None and hasattr(v, "round") else v
    p, w = num(part), num(whole)
    if not w:
        return Percent(float("nan"))
    v = 100.0 * p / w
    return Percent(round(v, nd) if nd is not None else v)


def pct_change(old, new, nd=None):
    """100 * (new - old) / old (accepts numbers or numeric text). Unrounded unless nd is given."""
    old, new = _flat(old), _flat(new)
    if _vec(old) or _vec(new):
        o = pd.to_numeric(old, errors="coerce") if _vec(old) else num(old)
        n = pd.to_numeric(new, errors="coerce") if _vec(new) else num(new)
        v = 100.0 * (n - o) / (o.replace(0, np.nan) if isinstance(o, pd.Series) else o)
        return v.round(nd) if nd is not None and hasattr(v, "round") else v
    o, n = num(old), num(new)
    if not o:
        return Percent(float("nan"))
    v = 100.0 * (n - o) / o
    return Percent(round(v, nd) if nd is not None else v)


def days_between(d1, d2) -> int:
    """Calendar days from d1 to d2 (d2 - d1): the starting day is not counted, the end day is."""
    a = pd.Timestamp(d1).normalize()
    b = pd.Timestamp(d2).normalize()
    return int((b - a).days)


def excel_serial_to_date(n) -> date:
    return (datetime(1899, 12, 30) + timedelta(days=float(n))).date()


__all__ = [n for n in dir() if not n.startswith("_")]
