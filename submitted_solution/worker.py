"""Persistent code-execution worker. Reads JSON lines {"code": str, "reset": bool} on stdin and
replies with JSON lines {"ok", "stdout", "error"}. Runs model-written analysis code against helpers.

File-opening calls are made tolerant: any path argument that mentions a Source_ID or an original
source filename is resolved to the supplied source file, so ordinary pandas/geopandas code works."""
import builtins
import contextlib
import io
import json
import os
import re
import sys
import traceback
import warnings

sys.path.insert(0, os.environ["MQA_SOLUTION_DIR"])
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import helpers  # noqa: E402

_SRC = re.compile(r"SRC_[0-9a-f]{12}")
_NAMES = {}
for _sid, _r in C.manifest().items():
    _NAMES.setdefault(_r["Original_File"], []).append(_sid)
ACTIVE_SIDS: list = []  # sources of the current question (set by the controller)


def resolve(arg):
    """Map a model-supplied path/ID/name to (sid, real_path) or (None, arg)."""
    if not isinstance(arg, (str, os.PathLike)):
        return None, arg
    s = str(arg)
    m = _SRC.search(s)
    if m and m.group(0) in C.manifest():
        return m.group(0), str(C.src_path(m.group(0)))
    base = os.path.basename(s)
    cands = _NAMES.get(base, [])
    if cands:
        pick = [c for c in cands if c in ACTIVE_SIDS] or cands
        return pick[0], str(C.src_path(pick[0]))
    return None, arg


_orig_read_csv = pd.read_csv
_orig_read_excel = pd.read_excel
_orig_read_json = pd.read_json
_orig_open = builtins.open


def read_csv(filepath_or_buffer, *a, raw=None, **kw):
    sid, p = resolve(filepath_or_buffer)
    if sid and not a and not kw:
        return helpers.load(sid, raw=bool(raw))
    if sid:
        kw.setdefault("sep", None)
        kw.setdefault("engine", "python")
        kw.setdefault("encoding", "utf-8-sig")
        if raw:
            kw.update(dtype=str, keep_default_na=False)
        try:
            return _orig_read_csv(p, *a, **kw)
        except UnicodeDecodeError:
            kw["encoding"] = "cp1252"
            return _orig_read_csv(p, *a, **kw)
    return _orig_read_csv(filepath_or_buffer, *a, **kw)


def read_excel(io_, *a, raw=None, **kw):
    sid, p = resolve(io_)
    return _orig_read_excel(p, *a, **kw)


def read_json(path_or_buf, *a, raw=None, **kw):
    sid, p = resolve(path_or_buf)
    if sid and not a and not kw:
        return helpers.load(sid, raw=bool(raw))
    return _orig_read_json(p, *a, **kw)


def safe_open(file, mode="r", *a, **kw):
    sid, p = resolve(file)
    if sid and "b" not in mode and "encoding" not in kw:
        kw["encoding"] = "utf-8-sig"
    if any(ch in mode for ch in "wax+") and sid:
        raise PermissionError("source files are read-only")
    return _orig_open(p, mode, *a, **kw)


pd.read_csv = read_csv
pd.read_excel = read_excel
pd.read_json = read_json

BASE = {"np": np, "pd": pd, "math": __import__("math"), "re": re, "json": json, "os": os,
        "datetime": __import__("datetime"), "collections": __import__("collections"),
        "itertools": __import__("itertools"), "statistics": __import__("statistics"), "open": safe_open,
        "pi": __import__("math").pi, "sqrt": __import__("math").sqrt}
for name in helpers.__all__:
    BASE[name] = getattr(helpers, name)
# common invented names for the same helpers
for alias, target in {"read_geo": "geo", "load_geo": "geo", "read_gpkg": "geo", "load_gpkg": "geo", "read_geojson": "geo",
                      "load_csv": "load", "read_table": "load", "load_table": "load", "load_json": "read_json",
                      "read_doc": "doc", "load_doc": "doc", "search": "grep", "get_cell": "cell", "read_cell": "cell"}.items():
    BASE[alias] = getattr(helpers, target)
pd.read_geo = helpers.geo
pd.read_gpkg = helpers.geo
try:
    import geopandas as gpd
    import shapely
    from shapely.geometry import Point, Polygon, box
    _orig_read_file = gpd.read_file

    def read_file(filename, *a, **kw):
        sid, p = resolve(filename)
        gdf = _orig_read_file(p, *a, **kw)
        legacy = helpers._legacy_crs(sid) if sid else None
        if legacy and (gdf.crs is None or str(gdf.crs).upper() != legacy.upper()):
            gdf = gdf.set_crs(legacy, allow_override=True)
        return gdf
    gpd.read_file = read_file
    BASE.update(shapely=shapely, gpd=gpd, Point=Point, Polygon=Polygon, box=box)

    def _guard(name):
        orig = getattr(gpd.GeoSeries, name)
        def prop(self):
            crs = getattr(self, "crs", None)
            if crs is not None and getattr(crs, "is_geographic", False):
                raise ValueError(f"Geometry is in geographic CRS {crs.to_string()} (degrees): .{name} would be wrong. "
                                 "Reproject first, e.g. gdf.to_crs('EPSG:27700') or the projected CRS named in the CONTEXT/guide.")
            return orig.fget(self)
        setattr(gpd.GeoSeries, name, property(prop))
    for _n in ("area", "length"):
        _guard(_n)
    _orig_distance = gpd.GeoSeries.distance

    def _distance(self, other, *a, **k):
        crs = getattr(self, "crs", None)
        if crs is not None and getattr(crs, "is_geographic", False):
            raise ValueError(f"Geometry is in geographic CRS {crs.to_string()}: .distance would be in degrees. Use the projected CRS from the CONTEXT (to_crs) or geodesic_distance(lon1, lat1, lon2, lat2).")
        return _orig_distance(self, other, *a, **k)
    gpd.GeoSeries.distance = _distance
except Exception:
    pass
try:
    import ifcopenshell
    _orig_ifc_open = ifcopenshell.open
    ifcopenshell.open = lambda p, *a, **k: _orig_ifc_open(resolve(p)[1], *a, **k)
except Exception:
    pass
try:
    import laspy
    _orig_laspy_read = laspy.read
    _orig_laspy_open = laspy.open
    laspy.read = lambda p, *a, **k: _orig_laspy_read(resolve(p)[1], *a, **k)
    laspy.open = lambda p, *a, **k: _orig_laspy_open(resolve(p)[1], *a, **k)
except Exception:
    pass
try:
    import rasterio
    _orig_rio_open = rasterio.open
    rasterio.open = lambda p, *a, **k: _orig_rio_open(resolve(p)[1], *a, **k)
except Exception:
    pass
import sqlite3  # noqa: E402
_orig_sqlite_connect = sqlite3.connect


def _sqlite_connect(database, *a, **k):
    sid, p = resolve(database)
    if sid:
        return _orig_sqlite_connect(f"file:{p}?mode=ro", uri=True)
    return _orig_sqlite_connect(database, *a, **k)


sqlite3.connect = _sqlite_connect
helpers_mod = helpers
# model code often imports the helpers under invented module names; map them to the real module
import importlib.abc
import importlib.machinery


class _HelperAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    NAMES = re.compile(r"^(helper|helpers|helper_functions|helperfunctions|utils|tools|analysis_helpers|source_helpers|functions)$", re.I)
    FUNCS = set(helpers.__all__) | {"geodata", "spreadsheet", "documents", "gis"}

    def find_spec(self, name, path, target=None):
        if self.NAMES.match(name) or name in self.FUNCS:
            return importlib.machinery.ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        return helpers

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _HelperAlias())

ns = dict(BASE)
out_stream = sys.stdout
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("reset"):
        ns = dict(BASE)
        ACTIVE_SIDS[:] = msg.get("sids", [])
        if msg.get("clear_cache"):
            helpers._CACHE.clear()
        out_stream.write(json.dumps({"ok": True, "stdout": "", "error": ""}) + "\n")
        out_stream.flush()
        continue
    buf = io.StringIO()
    ok, err = True, ""
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(msg["code"], "<analysis>", "exec"), ns)
    except BaseException:  # report any failure back to the agent
        ok = False
        tb = traceback.format_exc().splitlines()
        keep = [l for l in tb if "<analysis>" in l or not l.startswith("  File")]
        err = "\n".join(keep[-8:])
        if "KeyError" in err or "not in index" in err or "has no attribute" in err:
            info = []
            for k, v in list(ns.items()):
                if k in BASE or k.startswith("_"):
                    continue
                if isinstance(v, pd.DataFrame):
                    info.append(f"available columns of {k}: {[str(c) for c in v.columns][:45]}")
            if info:
                err += "\n" + "\n".join(info[:4])
    out_stream.write(json.dumps({"ok": ok, "stdout": buf.getvalue(), "error": err}, default=str) + "\n")
    out_stream.flush()
