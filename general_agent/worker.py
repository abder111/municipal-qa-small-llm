"""Persistent analysis worker (sandboxed child process). Reads JSON lines on stdin and answers on stdout:
  {"reset": true, "sids": [...], "display": bool, "clear": bool}   bind the sources of a case to variables
  {"code": "..."}                                                  run analysis code against those variables
  {"call": "case_text", "args": {...}}                             deterministic case description (describe.py)

Model-written code sees one variable per source (workspace.py). Comparisons that match no row are reported back with the
closest existing values, because small models often misspell a category or a column."""
import ast
import builtins
import contextlib
import io
import json
import os
import re
import sys
import time
import traceback
import warnings

sys.path.insert(0, os.environ["MQA_SOLUTION_DIR"])
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import readers as R  # noqa: E402
import workspace as W  # noqa: E402

try:
    import geopandas as gpd
    import shapely
    from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
except Exception:
    gpd = shapely = None

NOTES: list = []


def _from_analysis() -> bool:
    """True when the comparison was written in the model's code (not inside pandas or this library)."""
    f = sys._getframe(2)
    while f is not None:
        fn = f.f_code.co_filename
        if fn == "<analysis>":
            return True
        if "/pandas/" not in fn and "/numpy/" not in fn and fn != __file__:
            return False
        f = f.f_back
    return False


def _hint(series, value, what):
    try:
        vals = series.dropna().astype(str)
        if not len(vals):
            NOTES.append(f"column {series.name!r} is entirely blank")
            return
        vc = vals.value_counts()
        near = W.closest(value, list(vc.index[:3000]))
        txt = f"{what} matched 0 of {len(series)} rows in column {series.name!r}"
        if near:
            txt += "; closest values: " + ", ".join(f"{n!r} x{vc[n]}" for n in near[:5])
        else:
            txt += "; most common values: " + ", ".join(f"{k!r} x{v}" for k, v in vc.head(6).items())
        if txt not in NOTES and len(NOTES) < 6:
            NOTES.append(txt)
    except Exception:
        pass


_orig_eq, _orig_isin = pd.Series.__eq__, pd.Series.isin


def _alike(series, other):
    """The comparison value in the type of the column ('31' for a numeric column -> 31, 31 for a text column -> '31')."""
    try:
        if isinstance(other, str) and pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) and re.fullmatch(r"\s*-?\d+(\.\d+)?\s*", other):
            return float(other)
        if isinstance(other, (int, float)) and not isinstance(other, bool) and R._is_text(series):
            v = series.dropna()
            if len(v) and isinstance(v.iloc[0], str):
                t = str(int(other)) if float(other).is_integer() else str(other)
                if t not in set(v.iloc[:5000]):             # codes written with leading zeros
                    w = [x for x in v.unique()[:5000] if re.fullmatch(r"0*" + re.escape(t), x.strip())]
                    t = w[0] if len(w) == 1 else t
                return t
    except Exception:
        pass
    return other


def _eq(self, other):
    if isinstance(other, str) and "," not in other and str(self.name) in ("labels", "start_labels", "end_labels") and _from_analysis():
        try:                                                 # label lists of graph nodes ('Hydrant,Asset'): == 'Hydrant' means "has this label"
            res = self.map(lambda v: other in (v if isinstance(v, list) else str(v).split(",")))
            if bool(res.any()):
                return res.astype(bool)
        except Exception:
            pass
    if isinstance(other, (str, int, float)) and not isinstance(other, bool) and _from_analysis():
        other = _alike(self, other)
    res = _orig_eq(self, other)
    try:
        if isinstance(other, (str, int, float)) and not isinstance(other, bool) and len(self) and _from_analysis() and not bool(np.asarray(res).any()):
            _hint(self, other, f"== {other!r}")
    except Exception:
        pass
    return res


def _isin(self, values):
    if isinstance(values, (list, tuple, set)) and _from_analysis():
        values = [_alike(self, v) for v in values]
    res = _orig_isin(self, values)
    try:
        if len(self) and _from_analysis() and not bool(res.any()):
            v = list(values)[:1]
            _hint(self, v[0] if v else "", f".isin({list(values)[:4]!r})")
    except Exception:
        pass
    return res


_orig_ne = pd.Series.__ne__


def _ne(self, other):
    if isinstance(other, (str, int, float)) and not isinstance(other, bool) and _from_analysis():
        other = _alike(self, other)
    return _orig_ne(self, other)


_orig_merge = pd.DataFrame.merge


def _keytext(s):
    return s.map(lambda v: None if v is None or v != v else (str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer() else str(v).strip()))


def _join_size(left, right, k):
    """Number of rows a join on one key column would produce (inner part)."""
    on = k.get("on")
    lo, ro = k.get("left_on", on), k.get("right_on", on)
    if isinstance(lo, (list, tuple)) and len(lo) == 1:
        lo = lo[0]
    if isinstance(ro, (list, tuple)) and len(ro) == 1:
        ro = ro[0]
    if not isinstance(lo, str) or not isinstance(ro, str) or lo not in left.columns or ro not in right.columns:
        return 0
    a, b = left[lo].value_counts(), right[ro].value_counts()
    common = a.index.intersection(b.index)
    return int((a[common] * b[common]).sum())


def _time_key_merge(self, right, a, k):
    """Times with minutes joined to whole hours (or days) match almost nothing: join them by the hour (day) and say so."""
    if a or not _from_analysis() or not len(self) or not len(right):
        return None
    on = k.get("on")
    lo, ro = k.get("left_on", on), k.get("right_on", on)
    lo, ro = (lo[0] if isinstance(lo, list) and len(lo) == 1 else lo), (ro[0] if isinstance(ro, list) and len(ro) == 1 else ro)
    if not isinstance(lo, str) or not isinstance(ro, str) or lo not in self.columns or ro not in right.columns:
        return None
    L, Rk = self[lo], right[ro]
    if not (pd.api.types.is_datetime64_any_dtype(L) and pd.api.types.is_datetime64_any_dtype(Rk)):
        return None
    lv, rv = L.dropna(), Rk.dropna()
    for unit, word in (("h", "hour"), ("D", "day")):
        if not len(rv) or not len(lv) or not bool((rv == rv.dt.floor(unit)).all()) or float((lv == lv.dt.floor(unit)).mean()) > 0.5:
            continue
        keys = set(rv)
        before, after = float(L.isin(keys).mean()), float(L.dt.floor(unit).isin(keys).mean())
        if after < max(0.5, 2 * before):
            return None
        if not rv.is_unique:
            NOTES.append(f"merge: {lo} has minutes but {ro} holds whole {word}s (only {before:.0%} of the rows matched): join on {lo} floored to the {word}, "
                         f"e.g. df['{word}'] = df['{lo}'].dt.floor('{unit}'), after reducing the other table to one row per {word}")
            return None
        tmp = f"_{word}_key"
        kk = {x: y for x, y in k.items() if x not in ("on", "left_on", "right_on")}
        if lo == ro:
            out = _orig_merge(self.assign(**{tmp: L.dt.floor(unit)}), right.rename(columns={ro: tmp}), left_on=tmp, right_on=tmp, **kk)
        else:
            out = _orig_merge(self.assign(**{tmp: L.dt.floor(unit)}), right, left_on=tmp, right_on=ro, **kk)
        NOTES.append(f"merge: {lo} has minutes but {ro} holds whole {word}s, so rows were matched by the {word} ({lo} floored to the {word}): "
                     f"{after:.0%} of the rows matched instead of {before:.0%}")
        return out.drop(columns=[tmp], errors="ignore")
    return None


def _merge(self, right, *a, **k):
    """DataFrame.merge that also joins a numeric key with the same key stored as text, reports how many rows matched and refuses joins that explode."""
    try:
        if _from_analysis() and len(self) * len(right) > 5_000_000:
            n = _join_size(self, right, k)
            if n > 3_000_000:
                raise ValueError(f"this join would create about {n:,} rows because the key repeats in both tables: aggregate one table by the key first "
                                 f"(e.g. right.groupby(key).first() or .size()), or filter with .isin(...) instead of joining")
    except ValueError:
        raise
    except Exception:
        pass
    try:
        res = _orig_merge(self, right, *a, **k)
    except ValueError as e:
        if "trying to merge on" not in str(e):
            raise
        on = k.get("on")
        lo, ro = k.get("left_on", on), k.get("right_on", on)
        lo, ro = [lo] if isinstance(lo, str) else list(lo), [ro] if isinstance(ro, str) else list(ro)
        L, Rr = self.copy(), right.copy()
        for x, y in zip(lo, ro):
            L[x], Rr[y] = _keytext(L[x]), _keytext(Rr[y])
        res = _orig_merge(L, Rr, *a, **k)
        NOTES.append(f"merge: the key columns {lo} / {ro} had different types and were joined as text")
    try:
        fixed = _time_key_merge(self, right, a, k)
        if fixed is not None:
            res = fixed
    except Exception:
        pass
    try:
        if _from_analysis() and len(self) and not len(res):
            NOTES.append("merge: no row matched; compare the key values of both tables (spelling, leading zeros, upper/lower case)")
        elif _from_analysis() and k.get("how", "inner") in ("left", "inner") and len(res) > 1.02 * len(self) and len(self) > 20:
            NOTES.append(f"merge: {len(self)} rows became {len(res)} (several matches per key): count with nunique() or sum only the columns of one table")
    except Exception:
        pass
    return res


pd.DataFrame.merge = _merge
pd.Series.__eq__ = _eq
pd.Series.__ne__ = _ne
pd.Series.isin = _isin
_StrM = pd.Series.str
for _name in ("contains", "startswith", "endswith", "match", "fullmatch"):
    def _mk(name):
        orig = getattr(pd.core.strings.accessor.StringMethods, name)

        def f(self, pat, *a, **k):
            res = orig(self, pat, *a, **k)
            try:
                if _from_analysis() and len(res) and not bool(pd.Series(res).fillna(False).astype(bool).any()):
                    _hint(self._orig, pat, f".str.{name}({pat!r})")
            except Exception:
                pass
            return res
        return f
    setattr(pd.core.strings.accessor.StringMethods, _name, _mk(_name))

# geometry measures in degrees are always wrong: refuse them with the remedy
if gpd is not None:
    from geopandas.base import GeoPandasBase as _GB          # shared by GeoSeries and GeoDataFrame

    def _guard(name):
        orig = getattr(_GB, name)

        def prop(self):
            crs = getattr(self, "crs", None)
            if crs is not None and crs.is_geographic and _from_analysis():
                raise ValueError(f"geometry is in degrees ({crs.to_string()}): reproject first with .to_crs(<projected CRS named in the CONTEXT or guide, e.g. 27700>) "
                                 f"or use geodesic_area(geom) / geodesic_distance(lon1, lat1, lon2, lat2)")
            return orig.fget(self)
        setattr(_GB, name, property(prop))
    for _n in ("area", "length"):
        _guard(_n)
    _orig_distance = _GB.distance

    def _distance(self, other, *a, **k):
        crs = getattr(self, "crs", None)
        if crs is not None and crs.is_geographic and _from_analysis():
            raise ValueError(f"geometry is in degrees ({crs.to_string()}): reproject with .to_crs(...) before .distance, or use geodesic_distance(lon1, lat1, lon2, lat2)")
        return _orig_distance(self, other, *a, **k)
    _GB.distance = _distance

    def _same_crs(self, other):
        """The other geometry in the CRS of this layer (layers are reprojected; a lon/lat geometry is recognised by its coordinates)."""
        crs = getattr(self, "crs", None)
        if crs is None or other is None:
            return other
        oc = getattr(other, "crs", None)
        if oc is not None:
            if oc != crs:
                NOTES.append(f"layers have different CRS ({crs.to_string()} / {oc.to_string()}): the second was reprojected")
                return other.to_crs(crs)
            return other
        if isinstance(other, shapely.geometry.base.BaseGeometry) and not other.is_empty:
            b = other.bounds
            deg = abs(b[0]) <= 180 and abs(b[2]) <= 180 and abs(b[1]) <= 90 and abs(b[3]) <= 90
            t = self.total_bounds
            big = max(abs(float(x)) for x in t if x == x) > 1000 if len(self) else False
            if deg and big and not crs.is_geographic:
                from pyproj import Transformer
                NOTES.append(f"the geometry was in degrees and was reprojected to {crs.to_string()}; reproject the layer before taking a geometry from it")
                return shapely.ops.transform(Transformer.from_crs(4326, crs, always_xy=True).transform, other)
            if not deg and crs.is_geographic:
                raise ValueError(f"this layer is in degrees ({crs.to_string()}) but the other geometry is in metres: reproject the layer with .to_crs(<EPSG of the other geometry>) first")
        return other

    import shapely.ops  # noqa: E402

    def _whole_layer(self, other, name):
        """A layer passed to a predicate or distance is compared row by row through the index. When the two do not share their index the meaning is
        'any feature of the other layer' (nearest feature for distances): compare with the union of its features instead."""
        if not isinstance(other, (gpd.GeoSeries, gpd.GeoDataFrame)) or (len(other) == len(self) and other.index.equals(self.index)):
            return other
        geo = other.geometry if isinstance(other, gpd.GeoDataFrame) else other
        if name in ("contains", "covers", "touches", "crosses", "overlaps") and len(geo) > 1:
            raise ValueError(f".{name}(<layer of {len(geo)} features>) compares row by row through the index, not with every feature. To count features of one layer "
                             f"inside each polygon: j = gpd.sjoin(points, polygons[[name_column, 'geometry']], predicate='covered_by'); j.groupby(name_column).size(); "
                             f"for one polygon: points.covered_by(one_polygon_geometry)")
        try:
            u = geo.union_all()
        except Exception:
            u = geo.make_valid().union_all()
        NOTES.append(f".{name}(<{len(geo)} features>) was computed against all {len(geo)} features together (any feature / nearest feature), not row by row; "
                     f"if only some of them are meant (a class, a name), filter that layer first")
        return u

    for _n in ("distance", "within", "covered_by", "intersects", "contains", "covers", "touches", "crosses", "overlaps", "intersection", "difference", "dwithin"):
        if not hasattr(_GB, _n):
            continue

        def _mk2(name):
            orig = getattr(_GB, name)

            def f(self, other, *a, **k):
                if _from_analysis():
                    other = _same_crs(self, other)
                    other = _whole_layer(self, other, name)
                return orig(self, other, *a, **k)
            return f
        setattr(_GB, _n, _mk2(_n))
    _orig_sjoin, _orig_sjn, _orig_overlay, _orig_clip = gpd.sjoin, gpd.sjoin_nearest, gpd.overlay, gpd.clip

    def _two(orig):
        def f(a, b, *x, **k):
            if getattr(a, "crs", None) is not None and getattr(b, "crs", None) is not None and a.crs != b.crs:
                if a.crs.is_geographic and not b.crs.is_geographic:
                    a = a.to_crs(b.crs)
                else:
                    b = b.to_crs(a.crs)
                NOTES.append("layers with different CRS were brought to the same CRS before the spatial join")
            return orig(a, b, *x, **k)
        return f
    gpd.sjoin, gpd.sjoin_nearest, gpd.overlay = _two(_orig_sjoin), _two(_orig_sjn), _two(_orig_overlay)
    gpd.GeoDataFrame.sjoin = lambda self, df, *a, **k: gpd.sjoin(self, df, *a, **k)


# code that opens a supplied file by its name, path or Source_ID gets the real file; `import <variable>` returns the loaded object
_SRC_RE = re.compile(r"SRC_[0-9a-f]{12}")


def resolve(arg):
    if not isinstance(arg, (str, os.PathLike)):
        return arg
    t = str(arg)
    m = _SRC_RE.search(t)
    sids = [s for _, _, ss in W_BIND for s in ss]
    if m and m.group(0) in sids:
        return str(C.src_path(m.group(0)))
    base = os.path.basename(t)
    for s in sids:
        if C.src_name(s) == base or C.src_name(s).lower() == base.lower():
            return str(C.src_path(s))
    for v, _, ss in W_BIND:
        if base.rsplit(".", 1)[0] == v:
            return str(C.src_path(ss[0]))
    return arg


def _wrap(mod, name):
    orig = getattr(mod, name)

    def f(first, *a, **k):
        return orig(resolve(first), *a, **k)
    f.__name__ = name
    setattr(mod, name, f)


for _m, _n in ((pd, "read_csv"), (pd, "read_excel"), (pd, "read_json"), (pd, "ExcelFile"), (pd, "read_html"), (pd, "read_table")):
    _wrap(_m, _n)
if gpd is not None:
    _wrap(gpd, "read_file")


def safe_open(file, mode="r", *a, **k):
    if any(ch in mode for ch in "wax+"):
        raise PermissionError("files are read-only here; print the results instead")
    return open(resolve(file), mode, *a, **k)


import importlib.abc  # noqa: E402
import importlib.machinery  # noqa: E402


class _VarImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """`import tree_table` / `from data import tree_table` in model code returns the already loaded variables."""

    def find_spec(self, name, path, target=None):
        if name in OBJECTS or name in ("data", "variables", "workspace_data", "loaded_data", "files", "sources", "helpers", "utils"):
            return importlib.machinery.ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        if spec.name in OBJECTS:
            return None

        class _M(type(sys)):
            def __getattr__(self, k):
                if k in OBJECTS:
                    return fresh(k)
                if k in BASE:
                    return BASE[k]
                raise AttributeError(k)
        return _M(spec.name)

    def exec_module(self, module):
        name = module.__name__
        if name in OBJECTS:
            sys.modules[name] = fresh(name)


sys.meta_path.append(_VarImport())


def find_text(pattern, n=6):
    """Search the text documents, guides and worksheet notes of the case for a regex; hits are listed with their location."""
    before = len(W.SEARCH)
    if re.search(r"\[[a-z]{1,2}\]", pattern):          # a status marker such as [z] is meant literally
        pattern = re.sub(r"\[([a-z]{1,2})\]", r"\\[\1\\]", pattern)
    for var, kind, sids in W_BIND:
        for sid in sids:
            try:
                if var in W.DERIVED:
                    continue
                if kind in ("doc", "json", "netex"):
                    if R.grep(sid, pattern, 0, 1):
                        W.Document(sid).find(pattern, n=n, context=0)
                elif kind == "workbook":
                    hits = [h for h in R.find_cells(sid, pattern) if len(h[2]) > 22]
                    for sh, a, t in hits[:n]:
                        W.say(f"[{C.src_name(sid)} sheet {sh} cell {a}] {re.sub(chr(92) + 's+', ' ', t)[:300]}")
                        W.LOG.append((sid, f"{C.src_name(sid)}, sheet {sh}, cell {a}", t[:160]))
                elif kind == "image":
                    W.ScannedImage(sid).find(pattern, n=n)
            except re.error:
                return find_text(re.escape(pattern), n)
            except Exception:
                pass
    if len(W.SEARCH) == before:
        W.say(f"find_text: nothing matches {pattern!r}")
    return f"(see SEARCH RESULTS for {pattern!r})"


BASE = {"np": np, "pd": pd, "math": __import__("math"), "re": re, "json": json, "datetime": __import__("datetime"), "collections": __import__("collections"),
        "itertools": __import__("itertools"), "statistics": __import__("statistics"), "Counter": __import__("collections").Counter,
        "defaultdict": __import__("collections").defaultdict, "find_text": find_text, "open": safe_open}
def per(count, base, unit=1000):
    """Rate: count per <unit> of base, e.g. per(trees, inhabitants, 1000) -> trees per 1,000 inhabitants."""
    return unit * R.num(count) / R.num(base)


_builtin_round = builtins.round


def _round(x, ndigits=None):
    """round() that also takes one-element arrays/Series and rounds arrays/Series element-wise; round(x, 0.1) means one decimal."""
    if isinstance(ndigits, float):
        ndigits = int(ndigits) if ndigits.is_integer() else (_builtin_round(-np.log10(ndigits)) if 0 < ndigits < 1 else int(ndigits))
    if isinstance(x, (np.ndarray, pd.Series, pd.DataFrame, np.generic)):
        if getattr(x, "size", 1) == 1:
            v = x.item() if hasattr(x, "item") else x
            v = v.item() if isinstance(v, np.generic) else v
            return _builtin_round(v, ndigits) if ndigits is not None else _builtin_round(v)
        return x.round(ndigits or 0) if hasattr(x, "round") else np.round(x, ndigits or 0)
    return _builtin_round(x, ndigits) if ndigits is not None else _builtin_round(x)


BASE["to_points"] = W.to_points
BASE["per"] = per
BASE["round"] = _round
for _name in ("num", "pct", "pct_change", "days_between", "excel_serial_to_date", "geodesic_distance", "geodesic_area", "transform_xy", "gtfs_seconds",
              "surface_area", "plan_area", "tilt_degrees", "solid_volume", "cityjson_surfaces", "points_in"):
    BASE[_name] = getattr(R, _name)
if gpd is not None:
    BASE.update(gpd=gpd, shapely=shapely, Point=Point, Polygon=Polygon, LineString=LineString, MultiPolygon=MultiPolygon, box=box)

W_BIND: list = []
OBJECTS: dict = {}
ns: dict = {}
KEY = None


class Lazy(dict):
    """Namespace that builds a source object the first time its variable is used."""

    def __missing__(self, k):
        if k in OBJECTS:
            self[k] = fresh(k)
            return self[k]
        if hasattr(builtins, k):
            return getattr(builtins, k)
        v = meant_variable(k)
        if v:
            NOTES.append(f"the name {k!r} does not exist; the variable {v!r} was used")
            self[k] = fresh(v)
            return self[k]
        raise KeyError(k)


SHORT = {"workbook": "w wb workbook xlsx xls book sheets", "doc": "d doc document pdf text report", "sqlite": "db d database graph g conn con sqlite", "ifc": "m model ifc ifc_model building_model",
         "cityjson": "city cm citymodel city_model tile cj", "gtfs": "gtfs feed timetable", "raster": "r raster grid", "laz": "cloud p pc point_cloud points laz las", "table": "df table t data",
         "geo": "gdf geo layer g", "netex": "nx netex n", "image": "im image img scan", "json": "obj js json_data meta metadata"}


def meant_variable(k):
    """The variable that an unknown name obviously stands for: a misspelling, or a usual short name when only one variable of that kind exists."""
    import difflib
    near = difflib.get_close_matches(k, list(OBJECTS), n=2, cutoff=0.86) if len(k) >= 5 else []
    if len(near) == 1:
        return near[0]
    near = [v for v in OBJECTS if len(k) >= 5 and (v.startswith(k) or k.startswith(v))]
    if len(near) == 1:
        return near[0]
    found = [[v for v, (kd, _, _) in OBJECTS.items() if kd == kind] for kind, names in SHORT.items() if k.lower() in names.split()]
    found = [f for f in found if f]
    return found[0][0] if len(found) == 1 and len(found[0]) == 1 else None


def fresh(var):
    kind, sids, obj = OBJECTS[var]
    if obj is None:
        obj = W.build_points(var) if var in W.DERIVED else W.build(kind, sids)
        OBJECTS[var] = (kind, sids, obj)
    return obj.copy() if isinstance(obj, pd.DataFrame) else obj


def reset(msg):
    global ns, KEY, W_BIND
    key = tuple(msg.get("sids", []))
    same = KEY is not None and KEY[0] == key
    epsg = tuple(re.findall(r"(?i)EPSG\s*:?\s*(\d{4,5})", msg.get("context", "")))
    if KEY != (key, epsg) or msg.get("clear"):
        if msg.get("clear"):
            R._CACHE.clear()
            R._sheet_cells.cache_clear()
            R._doc_pages.cache_clear()
        W_BIND = W.derive_points(W.bindings(list(key)), msg.get("context", ""))
        old = {v: o for v, (k, s, o) in OBJECTS.items() if o is not None and v not in W.DERIVED} if same and not msg.get("clear") else {}
        OBJECTS.clear()
        OBJECTS.update({v: (k, s, old.get(v)) for v, k, s in W_BIND})
        KEY = (key, epsg)
    W.DISPLAY_MODE["on"] = bool(msg.get("display"))
    for k in list(sys.modules):
        if k in OBJECTS:
            del sys.modules[k]
    ns = Lazy(BASE)


def parse(code):
    """Statements of a program; when the end of the code is cut off, the longest complete part is used."""
    lines = code.splitlines()
    if not code.strip():
        return [], 0
    first = None
    for cut in range(0, min(14, len(lines))):
        try:
            return ast.parse("\n".join(lines[: len(lines) - cut])).body, cut
        except SyntaxError as e:
            first = first or e
            if (e.lineno or 0) < len(lines) - cut - 14:      # the mistake is in the middle: not a truncation
                break
    raise first


def assigned(st) -> set:
    out = set()
    for n in ast.walk(st):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.alias):
            out.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(n.ctx, ast.Store):
            b = n.value
            while isinstance(b, (ast.Subscript, ast.Attribute)):
                b = b.value
            if isinstance(b, ast.Name):
                out.add(b.id)
    return out


def _one_value(x):
    """The single value of a one-element array/Series/frame (model code often writes float(series) for one number)."""
    if isinstance(x, (np.ndarray, pd.Series, pd.Index, pd.DataFrame)) and x.size == 1:
        v = x.to_numpy().ravel()[0] if hasattr(x, "to_numpy") else x.ravel()[0]
        return v.item() if isinstance(v, np.generic) else v
    return x


def _to_float(x):
    return builtins.float(_one_value(x))


def _to_int(x):
    return builtins.int(_one_value(x))


def _records(x):
    """A loop that reads its variable by key (row['col']) over a DataFrame means its rows; looping over a DataFrame gives column names."""
    if isinstance(x, pd.DataFrame):
        return [r for _, r in x.iterrows()]
    return x


def _keyed(target, body) -> bool:
    """The loop variable is used as a record: target['name'] or target.get(...)."""
    if not isinstance(target, ast.Name):
        return False
    for n in (x for b in body for x in ast.walk(b)):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == target.id and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == target.id and n.func.attr == "get":
            return True
    return False


def _wrap_records(it):
    return ast.copy_location(ast.Call(func=ast.Name(id="_records", ctx=ast.Load()), args=[it], keywords=[]), it)


class _ScalarCalls(ast.NodeTransformer):
    """float(x) / int(x) with one argument -> versions that also take one-element arrays and Series (astype(float) etc. stay untouched);
    loops that read their variable by key iterate over the rows of a DataFrame."""

    def visit_For(self, node):
        self.generic_visit(node)
        if _keyed(node.target, node.body):
            node.iter = _wrap_records(node.iter)
        return node

    def _comp(self, node, parts):
        self.generic_visit(node)
        for g in node.generators:
            if _keyed(g.target, parts + g.ifs):
                g.iter = _wrap_records(g.iter)
        return node

    def visit_ListComp(self, node):
        return self._comp(node, [node.elt])

    def visit_SetComp(self, node):
        return self._comp(node, [node.elt])

    def visit_GeneratorExp(self, node):
        return self._comp(node, [node.elt])

    def visit_DictComp(self, node):
        return self._comp(node, [node.key, node.value])

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in ("float", "int") and len(node.args) == 1 and not node.keywords \
                and not isinstance(node.args[0], ast.Starred) and ns.get(node.func.id, builtins.__dict__[node.func.id]) is builtins.__dict__[node.func.id]:
            node.func = ast.copy_location(ast.Name(id="_to_float" if node.func.id == "float" else "_to_int", ctx=ast.Load()), node.func)
        return node


BASE["_to_float"] = _to_float
BASE["_to_int"] = _to_int
BASE["_records"] = _records

_orig_loads = json.loads


def _loads(s_, *a, **k):
    """json.loads that also takes an already parsed dict/list or a one-element Series/array of JSON text."""
    if isinstance(s_, (dict, list)):
        return s_
    if isinstance(s_, (pd.Series, np.ndarray)) and s_.size == 1:
        s_ = s_.iloc[0] if isinstance(s_, pd.Series) else s_.ravel()[0]
        if isinstance(s_, (dict, list)):
            return s_
    return _orig_loads(s_, *a, **k)


json.loads = _loads


def _scalar_calls(st):
    try:
        return ast.fix_missing_locations(_ScalarCalls().visit(st))
    except Exception:
        return st


def run_statement(st):
    st = _scalar_calls(st)
    if isinstance(st, (ast.Import, ast.ImportFrom)):
        try:
            exec(compile(ast.Module([st], []), "<analysis>", "exec"), ns)
        except ImportError:
            names = [(a.asname or a.name.split(".")[0], a.name.split(".")[0]) for a in st.names]
            for alias, name in names:
                if alias in BASE or alias in OBJECTS or alias in ns:
                    continue
                if name in BASE:
                    ns[alias] = BASE[name]
                elif name in OBJECTS:
                    ns[alias] = fresh(name)
                else:
                    raise
        return
    exec(compile(ast.Module([st], []), "<analysis>", "exec"), ns)


def describe_error(e, src) -> str:
    """Short error report: the failing statement, the message, and the facts needed to repair it (columns, signature)."""
    msg = f"{type(e).__name__}: {str(e)[:500]}"
    if isinstance(e, SyntaxError):
        return f"{msg} (line {e.lineno}: {(e.text or '').strip()[:120]})"
    where = ""
    for fr in traceback.extract_tb(e.__traceback__):
        if fr.filename == "<analysis>":
            where = fr.name
    head = f"In the statement:\n{src[:420]}\n{msg}" if src else msg
    if where and where != "<module>":
        head += f" (inside {where}())"
    m = re.search(r"(\w+)\.(\w+)\(\) (?:got|takes|missing)", str(e)) if isinstance(e, TypeError) else None
    if m and hasattr(W, m.group(1)):
        import inspect
        try:
            f = getattr(getattr(W, m.group(1)), m.group(2))
            head += f"\nUsage: .{m.group(2)}{str(inspect.signature(f)).replace('self, ', '').replace('(self)', '()')}: {(f.__doc__ or '').strip().splitlines()[0]}"
        except Exception:
            pass
    if isinstance(e, AttributeError):
        m = re.search(r"'(\w+)' object has no attribute '(\w+)'", str(e))
        if m and hasattr(W, m.group(1)):
            cls = getattr(W, m.group(1))
            head += f"\nA {m.group(1)} offers: " + ", ".join(n for n in dir(cls) if not n.startswith("_"))[:300]
    if isinstance(e, (KeyError, IndexError, AttributeError)):
        info = [f"columns of {k}: {[str(c) for c in v.columns][:60]}" for k, v in list(ns.items()) if isinstance(v, pd.DataFrame) and re.search(rf"\b{re.escape(k)}\b", src)]
        head += "".join("\n" + x for x in info[:2])
    if isinstance(e, AttributeError):
        try:
            head += "".join("\n" + x for x in _attr_advice(str(e)))
        except Exception:
            pass
    if isinstance(e, KeyError) and e.args and isinstance(e.args[0], str) and len(e.args[0]) <= 80:
        try:
            head += "".join("\n" + x for x in _key_advice(e.args[0], src))
        except Exception:
            pass
    return head


_SHAPES = ("Point", "MultiPoint", "LineString", "MultiLineString", "LinearRing", "Polygon", "MultiPolygon", "GeometryCollection")
_GEO_ATTRS = ("to_crs", "crs", "set_crs", "estimate_utm_crs", "geometry", "iloc", "loc", "union_all", "unary_union", "total_bounds", "sjoin", "explode")


def _attr_advice(msg) -> list:
    """For a missing attribute: what the object really is, and which objects of the analysis do have that attribute."""
    m = re.search(r"(?:'([\w.]+)' object|module '([\w.]+)') has no attribute '(\w+)'", msg)
    if not m:
        return []
    typ, mod, attr = m.group(1) or "", m.group(2) or "", m.group(3)
    out = []
    if typ in _SHAPES and attr in _GEO_ATTRS:
        out.append(f"this is ONE shapely {typ} (no CRS, no rows). Reproject the LAYER first (layer = layer.to_crs(<metre CRS>)), then take its geometry "
                   f"(layer.geometry.iloc[0]); or wrap a single shape: gpd.GeoSeries([shape], crs=layer.crs).to_crs(<CRS>)")
    elif typ == "DataFrame" and attr in ("to_crs", "crs", "geometry", "area", "length", "centroid", "buffer", "set_crs", "sjoin", "explode", "union_all"):
        out.append("this table is a plain DataFrame (merge/groupby/concat dropped the geometry type): gpd.GeoDataFrame(df, geometry='geometry', crs=<layer>.crs)")
    elif typ == "Series" and attr in ("area", "length", "centroid", "to_crs", "crs", "buffer", "bounds", "union_all", "x", "y", "within", "intersects", "distance"):
        out.append("this is a plain Series, not a GeoSeries: gpd.GeoSeries(s, crs=<layer>.crs) (take the CRS from the layer it came from)")
    elif typ in ("float", "int", "numpy.int64", "numpy.float64", "str") and attr in ("iloc", "sum", "loc", "values", "tolist", "mean"):
        out.append(f"this value is already a single {typ}: use it directly")
    have = []
    for k, v in list(ns.items()):
        if k.startswith("_") or isinstance(v, type(os)) or callable(v) and not hasattr(v, "__dict__"):
            continue
        if type(v).__name__ in (typ, mod.split(".")[-1]):
            continue
        try:
            if hasattr(v, attr) and not isinstance(v, (str, int, float, list, dict, tuple)):
                have.append(k)
        except Exception:
            pass
    if have and attr not in ("iloc", "loc", "sum", "values", "tolist", "mean"):
        out.append(f"objects that do have .{attr}: {have[:4]}")
    if mod:
        out.append(f"'{mod}' is the Python module, not one of the source objects" + (f"; did you mean {have[0]}.{attr}?" if have else ""))
    return out[:3]


def _key_advice(key, src) -> list:
    """For a missing key: similar column/key names, and whether the key is a VALUE of some column (a filter, not a column)."""
    import difflib
    out, low = [], key.strip().lower()
    used = [(k, v) for k, v in list(ns.items()) if not k.startswith("_") and re.search(rf"\b{re.escape(k)}\b", src)]
    frames = [(k, v) for k, v in used if isinstance(v, pd.DataFrame)]
    if low == "index":
        out.append("'index' is not a column: the row labels are df.index (use df.reset_index() to make them a column)")
    for k, v in frames[:3]:
        cols = [str(c) for c in v.columns]
        near = [c for c in cols if c.lower() == low or low in c.lower() or (len(c) > 2 and c.lower() in low)][:5]
        near += [c for c in difflib.get_close_matches(key, cols, n=3, cutoff=0.6) if c not in near]
        if near:
            out.append(f"columns of {k} with a similar name: {near[:6]}")
        hits, t0 = [], time.time()
        for c in v.columns[:200]:
            if time.time() - t0 > 2.0:
                break
            s = v[c]
            if s.dtype == object or pd.api.types.is_string_dtype(s.dtype) or str(s.dtype) == "category":
                try:
                    vals = s.dropna().astype(str).str.strip()
                    m = vals[vals.str.lower() == low]
                    if len(m):
                        hits.append((str(c), m.iloc[0], len(m)))
                except Exception:
                    pass
        if hits:
            c, val, n = hits[0]
            out.append(f"{key!r} is a VALUE in column {c!r} of {k} ({n} rows), not a column name: select those rows with {k}[{k}[{c!r}] == {val!r}]")
    for k, v in used[:4]:
        if isinstance(v, dict) and v:
            ks = [str(x) for x in list(v.keys())[:40]]
            near = difflib.get_close_matches(key, ks, n=3, cutoff=0.5)
            out.append(f"keys of {k}: {ks}" + (f" (similar: {near})" if near else ""))
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            ks = [str(x) for x in list(v[0].keys())[:40]]
            out.append(f"{k} is a list of {len(v)} dicts; keys of {k}[0]: {ks}")
    return out[:4]


def checks(code, text):
    """Plausibility checks on the printed values (general, independent of the question)."""
    for ln in text.splitlines()[:200]:
        if re.search(r"(?i)\b(area|length|distance)\b[^\d\n]{0,40}(?<![\d.])0\.0*(?!\d)", ln) and re.search(r"(?i)\bm2?\b|\bha\b|metre|hectare|km", ln):
            NOTES.append(f"{ln.strip()[:80]!r}: zero area/length/distance; the geometry may be in degrees, use .to_crs(<metre CRS>) on the layer first")
            break
    has100 = bool(re.search(r"\b100(\.0)?\b|pct\(|:\.\d%", code))
    for ln in text.splitlines()[:200]:
        low = ln.lower()
        m = re.search(r"(?i)\b(longitude|latitude|lon|lat)\b[^\d-]{0,40}(-?\d+(?:\.\d+)?)", ln)
        if m and abs(float(m.group(2))) > (180 if m.group(1).lower().startswith("lon") else 90):
            NOTES.append(f"{m.group(0)[:60]!r} is not a {m.group(1).lower()} in degrees: the geometry is in projected metres, use .to_crs(4326) first")
        m = re.search(r"(?i)\b(share|percentage|percent)\b[^\d-]{0,50}(-?\d+(?:\.\d+)?)\s*%?", ln)
        if m and not re.search(r"change|increase|decrease|point|growth|higher|lower|more|less", low):
            x = float(m.group(2))
            if not -0.001 <= x <= 100.001:
                NOTES.append(f"{m.group(0)[:60]!r}: a share outside 0-100%; check numerator, denominator and units")
            elif 0 < x < 1 and not has100:
                NOTES.append(f"{m.group(0)[:60]!r} is a fraction, not a percentage: multiply by 100")
        if re.search(r"(?<![\d.])-?0\.0+(?![\d])", ln) and re.search(r"average|mean|rate|ratio|\bper\b|intensity|density", low):
            NOTES.append(f"{ln.strip()[:90]!r} rounds to zero: check the units (thousands, millions) or print more decimals")
        m = re.search(r"(?i)\b(number of|count of|how many|rows|records|without|missing|no \w+ reading)\b[^\n]{0,70}?[:=]\s*(-\d+)\b", ln)
        if m and not re.search(r"change|difference|net|balance|surplus|deficit|increase|decrease", low):
            NOTES.append(f"{ln.strip()[:90]!r}: a count cannot be negative; count the items themselves (e.g. distinct identifiers with nunique()) instead of subtracting row counts")
    m = re.search(r"(\w*(?:change|increase|decrease|growth|reduction|rise|drop)\w*)\s*=\s*(?:round\()?\s*pct\(|(?i:change|increase|decrease|growth|reduction)[^\n'\"]{0,40}['\"]?[^\n]{0,20}\{pct\(", code)
    if m:
        NOTES.append("pct(part, whole) is a share; for a percentage change use pct_change(old, new)")
    # a * k / b * k: the second factor multiplies the quotient (operator order), it does not scale the denominator
    try:
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Div):
                num, k2 = node.left.left, node.right
                if isinstance(k2, ast.Constant) and isinstance(k2.value, (int, float)) and abs(k2.value) >= 1000 and isinstance(num, ast.BinOp) and isinstance(num.op, ast.Mult) \
                        and any(isinstance(x, ast.Constant) and x.value == k2.value for x in (num.left, num.right)):
                    NOTES.append(f"{ast.unparse(node)[:80]!r}: a / b * k multiplies the result by k (operator order); write a / (b * k), and note that the same scale cancels in a ratio")
                    break
    except Exception:
        pass
    # new columns with blanks
    for k, v in list(ns.items()):
        if isinstance(v, pd.DataFrame) and re.search(rf"\b{re.escape(k)}\b", code):
            for c in re.findall(rf"\b{re.escape(k)}\[['\"]([^'\"]+)['\"]\]\s*=[^=]", code):
                try:
                    n = int(v[c].isna().sum()) if c in v.columns else 0
                    if n:
                        NOTES.append(f"new column {c!r} is blank in {n} of {len(v)} rows (a formula with a blank operand gives a blank)")
                except Exception:
                    pass


def run(code):
    NOTES.clear()
    R.NOTES_R.clear()
    W.LOG.clear()
    W.SEARCH.clear()
    W.READS.clear()
    buf = io.StringIO()
    t0 = time.time()
    errs = []
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            body, cut = parse(code)
            if cut:
                NOTES.append(f"the code was incomplete; its last {cut} line(s) were ignored")
            lines = code.splitlines()
            tainted = set()
            for st in body:
                reads = {n.id for n in ast.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                sets = assigned(st)
                if reads & tainted:                 # depends on a statement that failed
                    tainted |= sets
                    continue
                try:
                    run_statement(st)
                    tainted -= sets
                except BaseException as e:
                    if isinstance(e, KeyboardInterrupt):
                        raise
                    tainted |= sets
                    src = "\n".join(lines[st.lineno - 1: (st.end_lineno or st.lineno)])
                    errs.append(describe_error(e, src))
                    if len(errs) >= 4:
                        break
        except BaseException as e:
            errs.append(describe_error(e, ""))
    ok = not errs
    err = "\n".join(errs)[-1900:]
    checks(code, buf.getvalue())
    if ok and not buf.getvalue().strip() and not W.SEARCH:
        NOTES.append("nothing was printed: print() the results")
    log, seen = [], set()
    for s, loc, txt in W.LOG:
        if (s, loc) not in seen:
            seen.add((s, loc))
            log.append([s, loc, txt])
    text = "\n".join(ln if len(ln) <= 700 else ln[:420] + f" … [line of {len(ln)} characters shortened: print counts instead of long lists]" for ln in buf.getvalue().splitlines())
    NOTES.extend(R.NOTES_R)
    return {"ok": ok, "stdout": text, "error": err, "notes": list(dict.fromkeys(NOTES))[:7], "log": log[:60], "search": "\n".join(W.SEARCH)[:2400], "reads": "\n".join(W.READS),
            "seconds": round(time.time() - t0, 2)}


out = sys.stdout
for line in sys.stdin:
    msg = json.loads(line)
    try:
        if msg.get("reset"):
            reset(msg)
            rep = {"ok": True}
        elif msg.get("call"):
            import describe
            import facts
            fn = facts.facts if msg["call"] == "facts" else getattr(describe, msg["call"])
            rep = {"ok": True, "result": fn(W_BIND, fresh, **msg.get("args", {}))}
        else:
            rep = run(msg["code"])
    except BaseException:
        rep = {"ok": False, "stdout": "", "error": traceback.format_exc()[-1500:], "notes": [], "log": []}
    out.write(json.dumps(rep, default=str) + "\n")
    out.flush()
