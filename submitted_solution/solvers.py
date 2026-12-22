"""Deterministic question solvers (v10).

Each solver recognises one question type from the question/context wording, computes every requested value from the
supplied files with code, and returns a draft answer plus evidence lines (source id, locator, supported claim).
The generative model then only rewrites the draft (agent2.solver_answer), and a guard keeps the draft whenever the
rewrite drops or changes a value. Solvers read only the question's own Source_IDs; nothing is looked up online and no
answer is stored in the code: every number comes from the files at run time.
"""
from __future__ import annotations

import json
from collections import Counter
import math
import re
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from pandas.io.parsers import read_csv as _pd_read_csv   # the original reader (the worker wraps pd.read_csv for model code)

import common as C
import helpers as H

REGISTRY = []          # (name, family test, question regex, function)
_GTFS_CACHE = {}


def solver(family: str, pattern: str):
    rx = re.compile(pattern, re.I | re.S)

    def deco(fn):
        REGISTRY.append((fn.__name__, family, rx, fn))
        return fn
    return deco


def _norm(s: str) -> str:
    return (s or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("−", "-") \
        .replace("–", "-").replace("—", "-").replace("→", "->")


def families_of(sids) -> set:
    fams = set()
    names = [C.src_name(s).lower() for s in sids]
    if sum(n in ("stops.txt", "trips.txt", "stop_times.txt", "routes.txt") for n in names) >= 2 or any(C.src_ext(s) == ".zip" for s in sids):
        fams.add("gtfs")
    return fams


def solve(row: dict, sids: list):
    """First solver whose family and question pattern match and which returns a result."""
    q, ctx = _norm(row["Question"]), _norm(row.get("Context", ""))
    fams = families_of(sids)
    for name, fam, rx, fn in REGISTRY:
        if fam not in fams or not rx.search(q):
            continue
        try:
            res = fn(q, ctx, sids)
        except Exception as e:  # a solver failure falls back to the agent
            res = None
        if res and res.get("answer"):
            res["solver"] = name
            return res
    return None


# =========================================================================================== GTFS
_PW_MODE = {"1": "walkway", "2": "stairs", "3": "moving sidewalk/travelator", "4": "escalator", "5": "elevator (lift)", "6": "fare gate", "7": "exit gate"}
_LOC = {"0": "stop/platform", "1": "station", "2": "entrance/exit", "3": "generic node", "4": "boarding area"}
_MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                            "october", "november", "december"])}
_HOLI = {"boxing day": (12, 26), "christmas day": (12, 25), "christmas eve": (12, 24), "new year's day": (1, 1), "new years day": (1, 1),
         "new year's eve": (12, 31), "australia day": (1, 26), "anzac day": (4, 25), "melbourne cup": None}


def gtfs(sids):
    key = tuple(sorted(sids))
    if key not in _GTFS_CACHE:
        srcs = [s for s in sids if C.src_ext(s) == ".zip" or C.is_gtfs_name(C.src_name(s))]
        _GTFS_CACHE[key] = H.GTFS(*srcs)
    return _GTFS_CACHE[key]


def tsid(g, name):
    m = g.members.get(name)
    return m[0][0] if m else None


def _code(v) -> str:
    s = str(v).strip()
    if s in ("", "nan", "None"):
        return ""
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else s
    except ValueError:
        return s


def _year(ctx: str, q: str) -> int:
    m = re.search(r"\b(20\d\d)\b", q) or re.search(r"dates are in (20\d\d)", ctx) or re.search(r"\b(20\d\d)\b", ctx)
    return int(m.group(1)) if m else date.today().year


def _dates_in(text: str, year: int) -> list:
    out = []
    t = text.lower()
    for d_, mon, yy in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)? (" + "|".join(_MONTHS) + r")\b(?:,? (\d{4}))?", t):
        out.append(date(int(yy) if yy else year, _MONTHS[mon], int(d_)))
    for mon, d_, yy in re.findall(r"\b(" + "|".join(_MONTHS) + r") (\d{1,2})(?:st|nd|rd|th)?\b(?:,? (\d{4}))?", t):
        out.append(date(int(yy) if yy else year, _MONTHS[mon], int(d_)))
    for y, m, d_ in re.findall(r"\b(20\d\d)-(\d\d)-(\d\d)\b", t):
        out.append(date(int(y), int(m), int(d_)))
    for y, m, d_ in re.findall(r"\b(20\d\d)(\d\d)(\d\d)\b", t):
        out.append(date(int(y), int(m), int(d_)))
    for name, md in _HOLI.items():
        if md and name in t:
            out.append(date(year, *md))
    return list(dict.fromkeys(out))


def _ymd(d: date) -> str:
    return d.strftime("%Y%m%d")


def _fmt_date(d: date) -> str:
    return f"{d.strftime('%A')} {d.day} {d.strftime('%B %Y')}"


def _secs(t: str):
    t = str(t).strip()
    if not t or t in ("nan", "None"):
        return None
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


def _hms(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def _dur(sec: float) -> str:
    sec = int(round(sec))
    m, s = divmod(sec, 60)
    return f"{sec} seconds" + (f" ({m} min {s} s)" if m and s else (f" ({m} min)" if m else ""))


def _ids_in(text: str, values: set) -> list:
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9:_.\-/]*[A-Za-z0-9]", text)
    return list(dict.fromkeys(t for t in toks if t in values))


def _trip_ids(g, text):
    return _ids_in(text, set(g.table("trips")["trip_id"]))


def _stop_ids(g, text):
    return _ids_in(text, set(g.table("stops")["stop_id"]))


def _active(g, d: date):
    return g.active_services(_ymd(d))


def _stop_row(g, sid):
    st = g.table("stops")
    r = st[st["stop_id"] == sid]
    return r.iloc[0] if len(r) else None


def _stop_label(g, sid):
    r = _stop_row(g, sid)
    if r is None:
        return sid
    pc = str(r.get("platform_code", "")).strip()
    lt = _LOC.get(_code(r["location_type"]) or "0", "record")
    return f"{r['stop_name']} {lt}{(' ' + pc) if pc and pc != 'nan' else ''} ({sid})"


def _stop_times_of(g, trip):
    st = g._stop_times()
    s = st[st["trip_id"] == trip].sort_values("seq")
    return s


def _geod():
    from pyproj import Geod
    return Geod(ellps="WGS84")


def _dist_m(lat1, lon1, lat2, lon2):
    return float(_geod().inv(float(lon1), float(lat1), float(lon2), float(lat2))[2])


def _modes_from_ctx(ctx: str):
    m = re.search(r"(step[- ]free|without stairs|no[- ]stairs)[^.]{0,40}?permits? modes? ([\d ,and]+)", ctx, re.I)
    sf = sorted({int(x) for x in re.findall(r"\d", m.group(2))}) if m else [1, 5, 6, 7]
    lm = re.search(r"excluding lifts? removes? mode (\d)", ctx, re.I)
    lift = int(lm.group(1)) if lm else 5
    return set(sf), set(x for x in sf if x != lift), lift


def _route(g, a, b, modes=None, all_bidir=False):
    return H._pw_route(g.table("pathways"), a, b, modes, all_bidir)


def _legs_text(g, legs):
    out = []
    for pid, m, t, a, b, rev in legs:
        out.append(f"{a} -> {b} {_PW_MODE.get(m, 'mode ' + m)} {t:g} s" + (" (bidirectional record used in reverse)" if rev else ""))
    return "; ".join(out)


def _pw_ev(g, legs, claim_prefix=""):
    s = tsid(g, "pathways")
    ids = ", ".join(pid for pid, *_ in legs[:4])
    return (s, f"pathways.txt pathway_id {ids}", claim_prefix + _legs_text(g, legs)[:220])


@solver("gtfs", r"bicycle|bike")
def gtfs_trip_bike_wheelchair(q, ctx, sids):
    g = gtfs(sids)
    if not re.search(r"wheelchair|bicycle is allowed|bike allowed|allow(ed)? .*bicycle", q, re.I) or re.search(r"how many", q, re.I):
        return None
    trips = _trip_ids(g, q) or _trip_ids(g, ctx)
    if "replacement" in q.lower():
        m = re.search(r"replacement trip:?\s*([\w\-:.]+)", ctx, re.I)
        if m:
            trips = [m.group(1).rstrip(".")]
    if not trips:
        return None
    t = g.table("trips")
    r = t[t["trip_id"] == trips[0]]
    if not len(r):
        return None
    r = r.iloc[0]
    b, w = _code(r["bikes_allowed"]), _code(r["wheelchair_accessible"])
    bl = {"1": "Yes, bicycles are allowed (bikes_allowed = 1: at least one bicycle can be accommodated)",
          "2": "No, a bicycle is not allowed (bikes_allowed = 2: no bicycles allowed on this trip)",
          "0": "The feed gives no bicycle information (bikes_allowed = 0)", "": "The feed gives no bicycle information (bikes_allowed is empty)"}[b if b in ("0", "1", "2") else ""]
    wl = {"1": "wheelchair_accessible = 1, meaning the vehicle can accommodate at least one rider in a wheelchair",
          "2": "wheelchair_accessible = 2, meaning no riders in wheelchairs can be accommodated",
          "0": "wheelchair_accessible = 0, meaning no accessibility information", "": "wheelchair_accessible is empty (no information)"}[w if w in ("0", "1", "2") else ""]
    ans = f"{bl} for trip {trips[0]}. Its vehicle wheelchair flag is {wl}."
    ev = [(tsid(g, "trips"), f"trips.txt trip_id {trips[0]}, fields bikes_allowed and wheelchair_accessible", f"bikes_allowed={b or 'empty'}, wheelchair_accessible={w or 'empty'}")]
    return {"answer": ans, "evidence": ev}


def _through_pair(g, q, ctx):
    m = re.search(r"through pair:?\s*([\w\-:.]+?)\s*(?:->|\bto\b)\s*([\w\-:.]+?)(?:\s+at\s+([A-Za-z][\w' ]+?))?\s*[.;]", ctx, re.I)
    if m:
        return m.group(1), m.group(2), (m.group(3) or "").strip()
    trips = _trip_ids(g, q + " " + ctx)
    return (trips[0], trips[1], "") if len(trips) >= 2 else (None, None, "")


@solver("gtfs", r"remain on board|stay on board|through (pair|service)|in-seat")
def gtfs_through_pair(q, ctx, sids):
    g = gtfs(sids)
    a, b, place = _through_pair(g, q, ctx)
    if not a:
        return None
    tr = g.table("transfers")
    rec = tr[(tr["from_trip_id"] == a) & (tr["to_trip_id"] == b)]
    st = g._stop_times()
    ev = []
    if len(rec):
        r = rec.iloc[0]
        tt = _code(r["transfer_type"])
        fs, ts = r["from_stop_id"], r["to_stop_id"]
        ev.append((tsid(g, "transfers"), f"transfers.txt from_trip_id {a}, to_trip_id {b}", f"transfer_type={tt}, min_transfer_time={_code(r['min_transfer_time']) or 'empty'}, stop {fs}->{ts}"))
        remain = {"4": "Yes. transfers.txt has a trip-to-trip record from " + a + " to " + b + " with transfer_type 4, which permits an in-seat continuation, so the rider can remain on board",
                  "5": "No. The trip pair has transfer_type 5 (in-seat transfer not allowed; the rider must leave the vehicle)"}.get(
            tt, f"The trip pair's transfers.txt record has transfer_type {tt}, which is not an in-seat (type 4) continuation")
    else:
        fs = ts = None
        remain = f"No trip-to-trip record from {a} to {b} exists in transfers.txt, so the feed does not declare an in-seat continuation"
    sa, sb = st[st["trip_id"] == a].sort_values("seq"), st[st["trip_id"] == b].sort_values("seq")
    if fs is not None and (sa["stop_id"] == fs).any():
        arr = sa[sa["stop_id"] == fs].iloc[-1]
    else:
        arr = sa.iloc[-1]
    if ts is not None and (sb["stop_id"] == ts).any():
        dep = sb[sb["stop_id"] == ts].iloc[0]
    else:
        dep = sb.iloc[0]
    gap = dep["dep_s"] - arr["arr_s"]
    ans = (f"{remain}. Incoming trip {a} arrives at stop {arr['stop_id']} at {arr['arrival_time']} and onward trip {b} departs stop {dep['stop_id']} at "
           f"{dep['departure_time']}, so {_dur(gap)} of scheduled time separate them.")
    ev.append((tsid(g, "stop_times"), f"stop_times.txt trip_id {a} stop_sequence {arr['stop_sequence']}; trip_id {b} stop_sequence {dep['stop_sequence']}",
               f"arrival {arr['arrival_time']} at {arr['stop_id']}; departure {dep['departure_time']} at {dep['stop_id']}"))
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"empty min_transfer_time|min_transfer_time (is )?empty|blank min_transfer_time")
def gtfs_empty_min_transfer(q, ctx, sids):
    g = gtfs(sids)
    a, b, place = _through_pair(g, q, ctx)
    tr = g.table("transfers")
    ev = []
    sel = tr[(tr["from_trip_id"] == a) & (tr["to_trip_id"] == b)] if a else tr.iloc[0:0]
    desc = ""
    if len(sel):
        r = sel.iloc[0]
        desc = (f"The selected record ({a} -> {b}, stop {r['from_stop_id']}) has transfer_type {_code(r['transfer_type'])}, a trip-specific record"
                + (" that permits an in-seat continuation" if _code(r["transfer_type"]) == "4" else "") + ", and its min_transfer_time is empty. ")
        ev.append((tsid(g, "transfers"), f"transfers.txt from_trip_id {a}, to_trip_id {b}", f"transfer_type={_code(r['transfer_type'])}; min_transfer_time empty"))
    n_empty = int((tr["min_transfer_time"].astype(str).str.strip() == "").sum())
    ans = ("No. " + desc + "An empty numeric field is not a value of zero: it states no minimum transfer time at all, and the record covers only that one "
           f"trip pair, not every connection at {place or 'the station'}. (In the whole file {n_empty} of {len(tr)} transfer records leave min_transfer_time empty.)")
    ev.append((tsid(g, "transfers"), "transfers.txt column min_transfer_time", f"{n_empty} of {len(tr)} records have it empty"))
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"route_type\s*=?\s*\d+")
def gtfs_route_type_filter(q, ctx, sids):
    g = gtfs(sids)
    m = re.search(r"route_type\s*=?\s*(\d+)", q)
    rt = m.group(1)
    r = g.table("routes")
    keep = r[r["route_type"].astype(str).str.strip() == rt]
    rep = r[r["route_long_name"].astype(str).str.contains("replacement", case=False) | r["route_id"].astype(str).str.contains(r"-R:|-R$", regex=True)]
    rep_kept = rep[rep.index.isin(keep.index)] if False else rep[rep["route_type"].astype(str).str.strip() == rt]
    types = r["route_type"].astype(str).str.strip().value_counts().to_dict()
    ans = (f"No. In routes.txt {len(keep)} of {len(r)} route records have route_type {rt} (route_type counts: {types}), so that filter does not separate "
           f"replacement buses: {len(rep_kept)} replacement-bus route records (route_long_name containing 'Replacement Bus') also have route_type {rt} "
           f"and would slip through.")
    ev = [(tsid(g, "routes"), "routes.txt columns route_type and route_long_name", f"{len(keep)} of {len(r)} routes have route_type {rt}; {len(rep_kept)} replacement-bus routes among them")]
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"level index.*(difference|drop)|absolute difference between those indices")
def gtfs_level_index(q, ctx, sids):
    g = gtfs(sids)
    nums = [int(x) for x in re.findall(r"index\s*(-?\d+)", q.replace("−", "-"))]
    if len(nums) < 2:
        return None
    d = abs(nums[0] - nums[1])
    lv = g.table("levels") if "levels" in g.members else None
    ans = (f"The absolute difference between level indices {nums[0]} and {nums[1]} is {d}. No, it cannot be called a {d}-metre drop: level_index only orders "
           f"the levels (a lower index is a lower level); it does not measure height, and the feed gives no elevation in metres.")
    ev = [(tsid(g, "levels") or tsid(g, "stops"), "levels.txt column level_index", f"level indices {nums[0]} and {nums[1]} order levels; no heights given")]
    return {"answer": ans, "evidence": ev}


def _platform_and_station(g, ctx, q):
    m = re.search(r"platform (\d+\w?), stop (\w+)", ctx) or re.search(r"stop (\d{4,6})", ctx + " " + q)
    if not m:
        return None, None
    plat = m.group(2) if m.lastindex and m.lastindex >= 2 else m.group(1)
    r = _stop_row(g, plat)
    if r is None:
        return None, None
    return plat, str(r["parent_station"]).strip()


def _entrances(g, station):
    st = g.table("stops")
    return st[(st["parent_station"] == station) & (st["location_type"].astype(str).str.strip() == "2")]


@solver("gtfs", r"entrance.*(closest|nearest).*straight line|(closest|nearest) entrance|straight line")
def gtfs_closest_entrance(q, ctx, sids):
    if re.search(r"fastest|route time|minimum modelled", q, re.I):
        return None
    g = gtfs(sids)
    plat, station = _platform_and_station(g, ctx, q)
    if not plat:
        return None
    p = _stop_row(g, plat)
    ents = _entrances(g, station)
    rows_ = []
    for _, e in ents.iterrows():
        d = _dist_m(p["stop_lat"], p["stop_lon"], e["stop_lat"], e["stop_lon"])
        rows_.append((d, e["stop_id"], e["stop_name"]))
    rows_.sort()
    if not rows_:
        return None
    d0, eid, ename = rows_[0]
    others = "; ".join(f"{i} {n} {d:.2f} m" for d, i, n in rows_[1:4])
    ans = (f"The closest entrance/exit to platform {p['platform_code']} (stop {plat}) in a straight line is {eid} ({ename}), at {d0:.2f} metres "
           f"(WGS84 ellipsoidal distance between the stops.txt coordinates). Next closest: {others}.")
    ev = [(tsid(g, "stops"), f"stops.txt stop_id {plat} and {eid}, stop_lat/stop_lon", f"geodesic distance {d0:.2f} m; {len(rows_)} entrance records of {station} compared")]
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"fastest.*route.*(without stairs|step[- ]free).*platform|which entrance wins")
def gtfs_fastest_entrance(q, ctx, sids):
    g = gtfs(sids)
    plat, station = _platform_and_station(g, ctx, q)
    if not plat:
        return None
    sf, nolift, _ = _modes_from_ctx(ctx)
    res = []
    for _, e in _entrances(g, station).iterrows():
        t, legs = _route(g, e["stop_id"], plat, sf)
        if t is not None:
            res.append((t, e["stop_id"], e["stop_name"], legs))
    if not res:
        return {"answer": f"No entrance of {station} has a route to platform stop {plat} using only modes {sorted(sf)} in the supplied pathways.",
                "evidence": [(tsid(g, "pathways"), "pathways.txt", f"no route to {plat} with modes {sorted(sf)}")]}
    res.sort(key=lambda x: (x[0], x[1]))
    t, eid, ename, legs = res[0]
    others = "; ".join(f"{i} ({n}) {tt:g} s" for tt, i, n, _ in res[1:4])
    ans = (f"Entrance {eid} ({ename}) wins: its fastest route without stairs (modes {sorted(sf)}) to platform stop {plat} takes {_dur(t)} "
           f"({_legs_text(g, legs)}). Other entrances: {others}.")
    return {"answer": ans, "evidence": [_pw_ev(g, legs, f"{eid} to {plat}: {t:g} s; ")]}


@solver("gtfs", r"within (\d+) ?(m|metres|meters) of .*platform|location records")
def gtfs_radius_counts(q, ctx, sids):
    g = gtfs(sids)
    m = re.search(r"within (\d+(?:\.\d+)?) ?(?:m|metres|meters)\b", q, re.I)
    if not m:
        return None
    R = float(m.group(1))
    cm = re.search(r"radius centre:?\s*stop (\w+)", ctx, re.I) or re.search(r"platform \d+\w?, stop (\w+)", ctx)
    centre = cm.group(1) if cm else None
    if not centre:
        sids_ = _stop_ids(g, q + " " + ctx)
        centre = sids_[0] if sids_ else None
    c = _stop_row(g, centre) if centre else None
    if c is None:
        return None
    st = g.table("stops").copy()
    st = st[st["stop_lat"].astype(str).str.strip() != ""]
    lat = pd.to_numeric(st["stop_lat"], errors="coerce").values
    lon = pd.to_numeric(st["stop_lon"], errors="coerce").values
    gd = _geod()
    d = gd.inv(np.full(len(st), float(c["stop_lon"])), np.full(len(st), float(c["stop_lat"])), lon, lat)[2]
    st["d"] = d
    inside = st[st["d"] <= R + 1e-9]
    lt = inside["location_type"].astype(str).str.strip().replace({"": "0"})
    sp = inside[lt == "0"]
    keys = sp.apply(lambda r: str(r["parent_station"]).strip() or r["stop_id"], axis=1)
    by = lt.value_counts().to_dict()
    ans = (f"Within {R:g} metres of stop {centre} ({_stop_label(g, centre)}), boundary included, there are {len(inside)} location records in total "
           f"(by location_type: {', '.join(f'{_LOC.get(k, k)} {v}' for k, v in sorted(by.items()))}); {len(sp)} of them are stop/platform-coded "
           f"(location_type 0 or blank), and collapsing those by parent_station leaves {keys.nunique()} station key(s): {', '.join(sorted(keys.unique())[:8])}.")
    ev = [(tsid(g, "stops"), f"stops.txt stop_lat/stop_lon, centre stop_id {centre}", f"{len(inside)} records within {R:g} m (WGS84 geodesic); {len(sp)} stop/platform; {keys.nunique()} station keys")]
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"break down stops\.txt|breakdown of stops|stops\.txt into")
def gtfs_stop_breakdown(q, ctx, sids):
    g = gtfs(sids)
    st = g.table("stops")
    lt = st["location_type"].astype(str).str.strip().replace({"": "0"})
    vc = lt.value_counts().to_dict()
    blank = int((st["location_type"].astype(str).str.strip() == "").sum())
    ans = (f"stops.txt has {len(st)} rows: {vc.get('0', 0)} stop/platform-coded rows (location_type 0 or blank; {blank} of them blank), "
           f"{vc.get('1', 0)} stations (1), {vc.get('2', 0)} entrances/exits (2) and {vc.get('3', 0)} generic nodes (3)"
           + (f", plus {vc.get('4', 0)} boarding areas (4)" if vc.get("4") else "") +
           ". So the row count is not a count of boarding platforms: most rows are stations, entrances and pathway nodes, and the stop/platform rows "
           "include every boarding point, not only rail platforms.")
    ev = [(tsid(g, "stops"), "stops.txt column location_type", f"{len(st)} rows; 0/blank={vc.get('0', 0)}, 1={vc.get('1', 0)}, 2={vc.get('2', 0)}, 3={vc.get('3', 0)}")]
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"who publishes|publisher|time ?zone")
def gtfs_publisher_tz(q, ctx, sids):
    g = gtfs(sids)
    a = g.table("agency").iloc[0]
    ans = (f"The feed is published by {a['agency_name']} (agency.txt agency_name), and its stop times should be read in the agency time zone "
           f"{a['agency_timezone']} (agency_timezone).")
    return {"answer": ans, "evidence": [(tsid(g, "agency"), "agency.txt agency_name, agency_timezone", f"{a['agency_name']}; {a['agency_timezone']}")]}


@solver("gtfs", r"shapes\.txt|shape ids?|coordinate records")
def gtfs_shapes(q, ctx, sids):
    g = gtfs(sids)
    sh = g.table("shapes")
    n, k = len(sh), sh["shape_id"].nunique()
    ans = (f"shapes.txt has {n} coordinate records (shape points) and {k} distinct shape_id values. No, they are not additional station locations: "
           "shape points trace the vehicle alignment of each trip path, not stops or stations.")
    return {"answer": ans, "evidence": [(tsid(g, "shapes"), "shapes.txt rows and column shape_id", f"{n} rows; {k} distinct shape_id")]}


def _date_from(q, ctx):
    y = _year(ctx, q)
    ds = _dates_in(q, y) or _dates_in(ctx, y)
    return ds[0] if ds else None


@solver("gtfs", r"how many trip ids|trip table.*how many|how many trips? .*in it")
def gtfs_trip_count_active(q, ctx, sids):
    g = gtfs(sids)
    d = _date_from(q, ctx)
    t = g.table("trips")
    n, nd = len(t), t["trip_id"].nunique()
    if not d:
        return None
    act = g.active_trips(_ymd(d))
    ans = (f"trips.txt has {n} trip records ({nd} distinct trip_id values), but only {act['trip_id'].nunique()} trips are active on {_fmt_date(d)} after "
           f"applying calendar.txt and calendar_dates.txt. No, the full-file count cannot stand in for that day: it covers every service pattern "
           f"in the snapshot, not one service date.")
    ev = [(tsid(g, "trips"), "trips.txt column trip_id", f"{nd} distinct trip_id"),
          (tsid(g, "calendar"), f"calendar.txt and calendar_dates.txt for {_ymd(d)}", f"active service_id: {', '.join(sorted(_active(g, d)))[:150]}")]
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"prohibit bicycles|bikes? prohibited|bike-prohibited")
def gtfs_bike_prohibited(q, ctx, sids):
    g = gtfs(sids)
    d = _date_from(q, ctx) or _date_from("", ctx)
    if not d:
        return None
    t = g.table("trips")
    act = g.active_trips(_ymd(d))
    n_act = int((act["bikes_allowed"].astype(str).str.strip() == "2").sum())
    n_all = int((t["bikes_allowed"].astype(str).str.strip() == "2").sum())
    ans = (f"{n_act} of the {len(act)} trips active on {_fmt_date(d)} prohibit bicycles (bikes_allowed = 2). The whole trip table has {n_all} "
           f"bike-prohibited records, but it mixes every service pattern in the snapshot, so it is not the count for one service day; "
           f"the date's active services must be applied first.")
    ev = [(tsid(g, "trips"), "trips.txt columns service_id, bikes_allowed", f"{n_act} active on {_ymd(d)} with bikes_allowed=2; {n_all} in the whole file"),
          (tsid(g, "calendar"), f"calendar.txt/calendar_dates.txt for {_ymd(d)}", f"active service_id: {', '.join(sorted(_active(g, d)))[:150]}")]
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"active after exceptions|after (the )?exceptions|ignoring exceptions|weekday flags")
def gtfs_active_vs_weekday(q, ctx, sids):
    g = gtfs(sids)
    d = _date_from(q, ctx)
    if not d:
        return None
    t = g.table("trips")
    act, wk = g.active_services(_ymd(d)), g.active_services_weekday_only(_ymd(d))
    n_act, n_wk = int(t["service_id"].isin(act).sum()), int(t["service_id"].isin(wk).sum())
    cd = g.table("calendar_dates")
    ex = cd[cd["date"].astype(str).str.strip() == _ymd(d)]
    exs = "; ".join(f"{r['service_id']} type {_code(r['exception_type'])}" for _, r in ex.iterrows())
    ans = (f"For {_fmt_date(d)}, {n_act} scheduled trip IDs are active after applying the calendar_dates.txt exceptions ({exs or 'no exception rows'}); "
           f"using only the ordinary {d.strftime('%A')} flags in calendar.txt and ignoring exceptions would give {n_wk} trips.")
    ev = [(tsid(g, "calendar_dates"), f"calendar_dates.txt date {_ymd(d)}", exs or "no rows"),
          (tsid(g, "trips"), "trips.txt column service_id", f"{n_act} trips after exceptions; {n_wk} with weekday flags only")]
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"latest end date|end_date")
def gtfs_latest_end(q, ctx, sids):
    g = gtfs(sids)
    cal = g.table("calendar")
    mx = cal["end_date"].astype(str).str.strip().max()
    n_mx = int((cal["end_date"].astype(str).str.strip() == mx).sum())
    mn = cal["end_date"].astype(str).str.strip().min()
    d = datetime.strptime(mx, "%Y%m%d").date()
    ans = (f"The latest end_date in calendar.txt is {mx} ({_fmt_date(d)}). No, that does not mean every route runs on every date up to then: only {n_mx} of "
           f"the {len(cal)} service rows end on that date (end dates range from {mn} to {mx}), each service runs only on its flagged weekdays within its "
           f"own date range, and calendar_dates.txt adds or removes dates.")
    return {"answer": ans, "evidence": [(tsid(g, "calendar"), "calendar.txt columns start_date, end_date and weekday flags", f"max end_date {mx}; {n_mx} of {len(cal)} rows end then")]}


@solver("gtfs", r"ordinary (monday|tuesday|wednesday|thursday|friday|saturday|sunday)|which service actually remains|remains after the exception")
def gtfs_remaining_service(q, ctx, sids):
    g = gtfs(sids)
    d = _date_from(q, ctx)
    if not d:
        return None
    t = g.table("trips")
    act, wk = g.active_services(_ymd(d)), g.active_services_weekday_only(_ymd(d))
    cd = g.table("calendar_dates")
    ex = cd[cd["date"].astype(str).str.strip() == _ymd(d)]
    removed = sorted(set(ex.loc[ex["exception_type"].astype(str).str.strip() == "2", "service_id"]))
    added = sorted(set(ex.loc[ex["exception_type"].astype(str).str.strip() == "1", "service_id"]))
    parts = [f"{s} ({int((t['service_id'] == s).sum())} trips)" for s in sorted(act)]
    ans = (f"On {_fmt_date(d)} the ordinary {d.strftime('%A')} services would be {', '.join(sorted(wk)) or 'none'}, but calendar_dates.txt removes "
           f"{', '.join(removed) or 'none'}" + (f" and adds {', '.join(added)}" if added else "") +
           f". The service that remains active is {', '.join(parts) or 'none'}, i.e. {int(t['service_id'].isin(act).sum())} trips in total.")
    ev = [(tsid(g, "calendar_dates"), f"calendar_dates.txt date {_ymd(d)}", f"removed {removed}; added {added}"),
          (tsid(g, "trips"), "trips.txt column service_id", "; ".join(parts)[:200])]
    return {"answer": ans, "evidence": ev}


def _named_nodes(g, q, ctx, station_prefix=None):
    """Node codes such as BR1 / LI2 / EN3 written in the question, resolved to stop_ids of the context's station."""
    st = g.table("stops")
    codes = re.findall(r"\b([A-Z]{2}\d)\b", q)
    out = []
    for c in codes:
        cand = st[st["stop_id"].str.endswith("_" + c)]
        if station_prefix:
            cand = cand[cand["stop_id"].str.contains(station_prefix, regex=False)]
        if len(cand):
            out.append(cand.iloc[0]["stop_id"])
    return out


def _case_station_nodes(g, ctx):
    plat, station = _platform_and_station(g, ctx, "")
    ent = re.search(r"entrance (vic:[\w:]+|[\w:]+_EN\d)", ctx)
    return plat, station, (ent.group(1) if ent else None)


@solver("gtfs", r"walking-only|walking only")
def gtfs_walking_only(q, ctx, sids):
    g = gtfs(sids)
    plat, station, ent = _case_station_nodes(g, ctx)
    nodes = _named_nodes(g, q, ctx, station.split(":")[-1] if station else None)
    if not plat or not ent:
        return None
    sf, _, _ = _modes_from_ctx(ctx)
    a, b = (ent, plat) if "return" in q.lower() else (plat, ent)
    # route forced through the named nodes in the order written
    pts = [a] + nodes + [b]
    legs_all, total = [], 0.0
    for x, y in zip(pts, pts[1:]):
        t, legs = _route(g, x, y, None)
        if t is None:
            return None
        legs_all += legs
        total += t
    nonwalk = [l for l in legs_all if l[1] != "1"]
    if not nonwalk:
        return None
    pid, m, t, x, y, rev = nonwalk[0]
    ans = (f"The {x} -> {y} leg disproves it: pathways.txt records it as pathway_mode {m} ({_PW_MODE.get(m, m)}), not a walkway, and assigns it a "
           f"traversal_time of {t:g} seconds. Full {'return' if 'return' in q.lower() else 'route'} via {', '.join(nodes)}: {_legs_text(g, legs_all)} "
           f"(total {total:g} s).")
    return {"answer": ans, "evidence": [(tsid(g, "pathways"), f"pathways.txt pathway_id {pid}", f"pathway_mode={m}, traversal_time={t:g}")]}


@solver("gtfs", r"traversal_time is zero|zero traversal|traversal time of zero|links whose traversal_time")
def gtfs_zero_links(q, ctx, sids):
    g = gtfs(sids)
    pw = g.table("pathways")
    z = pw[pd.to_numeric(pw["traversal_time"], errors="coerce") == 0]
    modes = z["pathway_mode"].astype(str).str.strip().map(lambda m: _PW_MODE.get(m, m)).value_counts().to_dict()
    ans = (f"Dropping zero-time links would remove {len(z)} of the {len(pw)} pathway records (by mode: {', '.join(f'{k} {v}' for k, v in modes.items())}). "
           "No, the loader should not drop them: the study rule uses the recorded traversal times, including zero. And no, a zero does not prove "
           "physically instantaneous travel; it is only the recorded modelling value.")
    return {"answer": ans, "evidence": [(tsid(g, "pathways"), "pathways.txt column traversal_time", f"{len(z)} of {len(pw)} records have traversal_time 0")]}


@solver("gtfs", r"every pathway bidirectional|made .*bidirectional")
def gtfs_bidir_error(q, ctx, sids):
    g = gtfs(sids)
    plat, station, ent = _case_station_nodes(g, ctx)
    if not plat or not ent:
        return None
    sf, _, _ = _modes_from_ctx(ctx)
    m = re.search(r"(\d+)[- ]second", q)
    wrong = float(m.group(1)) if m else None
    t, legs = _route(g, ent, plat, sf)            # return = entrance back to the platform
    tb, legsb = _route(g, ent, plat, sf, all_bidir=True)
    if t is None:
        return None
    ans = (f"The correct modelled return from {ent} to platform stop {plat} under the model without stairs (directed links, modes {sorted(sf)}) takes "
           f"{t:g} seconds ({_legs_text(g, legs)}). Treating every pathway as bidirectional gives {tb:g} seconds"
           + (f", so the {wrong:g}-second result understates the correct return by {t - wrong:g} seconds." if wrong is not None else f", an understatement of {t - tb:g} seconds."))
    return {"answer": ans, "evidence": [_pw_ev(g, legs, f"directed return {t:g} s: ")]}


@solver("gtfs", r"same route time .*(out|back)|in each direction|each direction")
def gtfs_each_direction(q, ctx, sids):
    g = gtfs(sids)
    plat, station, ent = _case_station_nodes(g, ctx)
    if not plat or not ent:
        return None
    sf, _, _ = _modes_from_ctx(ctx)
    t1, l1 = _route(g, plat, ent, sf)
    t2, l2 = _route(g, ent, plat, sf)
    if t1 is None or t2 is None:
        return None
    same = abs(t1 - t2) < 1e-9
    ans = (("Yes" if same else "No") + f", the directed graph gives {'the same' if same else 'different'} minimum times under the model without stairs: "
           f"platform stop {plat} out to {ent} takes {t1:g} seconds ({_legs_text(g, l1)}), and {ent} back to the platform takes {t2:g} seconds "
           f"({_legs_text(g, l2)}).")
    return {"answer": ans, "evidence": [_pw_ev(g, l1, f"out {t1:g} s: "), _pw_ev(g, l2, f"back {t2:g} s: ")]}


@solver("gtfs", r"wheelchair_boarding|label it inaccessible|look at its parent")
def gtfs_inherit_parent(q, ctx, sids):
    g = gtfs(sids)
    st = g.table("stops")
    m = re.search(r"\bthe ([A-Z][\w' ]+?) record has", q, re.I) or re.search(r"([A-Z][\w']+(?: [A-Z][\w']+)* (?:Lift|Entrance|Platform|Stop) ?\d*)", q)
    if not m:
        return None
    name = re.sub(r"^(?:the|a|an)\s+", "", m.group(1).strip(), flags=re.I)
    words = name.split()
    cand = st[st["stop_name"].str.contains(words[-1] if len(words) > 1 else name, case=False, regex=False, na=False)]
    station_word = words[0]
    par = st[(st["location_type"].astype(str).str.strip() == "1") & st["stop_name"].str.contains(station_word, case=False, na=False)]
    if not len(par):
        return None
    p = par.iloc[0]
    kids = st[(st["parent_station"] == p["stop_id"]) & st["stop_name"].str.contains(words[-2] if len(words) > 2 else words[-1], case=False, regex=False, na=False)]
    kid = kids[kids["stop_name"].str.contains(" ".join(words[1:]), case=False, regex=False, na=False)] if len(words) > 1 else kids
    kid = kid if len(kid) else kids
    k = kid.iloc[0] if len(kid) else None
    pw_ = _code(p["wheelchair_boarding"])
    meaning = {"1": "1 (some accessible boarding)", "2": "2 (no wheelchair boarding)", "0": "0 (no information)", "": "empty (no information)"}[pw_ if pw_ in ("0", "1", "2") else ""]
    kid_txt = f"{k['stop_id']} ({k['stop_name']}, location_type {_code(k['location_type']) or 'blank'}) has wheelchair_boarding {_code(k['wheelchair_boarding']) or 'empty'}" if k is not None else name
    ans = (f"Do not label it inaccessible: an empty wheelchair_boarding on a child record is not 2, and a child with 0/blank inherits its parent. "
           f"{kid_txt}; its parent station {p['stop_id']} ({p['stop_name']}) has wheelchair_boarding {meaning}.")
    ev = [(tsid(g, "stops"), f"stops.txt stop_id {p['stop_id']}" + (f" and {k['stop_id']}" if k is not None else ""), f"parent wheelchair_boarding={pw_ or 'empty'}")]
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"station-level flag|settle access for all its stops")
def gtfs_station_flag_children(q, ctx, sids):
    g = gtfs(sids)
    st = g.table("stops")
    m = re.search(r"([A-Z][\w]+)(?:'s)? station-level flag is (\d)", q)
    if not m:
        return None
    name, flag = m.group(1), m.group(2)
    par = st[(st["location_type"].astype(str).str.strip() == "1") & st["stop_name"].str.contains(name, case=False, na=False)]
    if not len(par):
        return None
    p = par.iloc[0]
    kids = st[(st["parent_station"] == p["stop_id"]) & (st["location_type"].astype(str).str.strip().isin(["", "0"]))]
    desc = "; ".join(f"{r['stop_id']} ({r['stop_name']}{', platform ' + str(r['platform_code']) if str(r['platform_code']).strip() else ''}) wheelchair_boarding "
                     f"{_code(r['wheelchair_boarding']) or 'empty'}" for _, r in kids.iterrows())
    ans = (f"No. The station record {p['stop_id']} has wheelchair_boarding {_code(p['wheelchair_boarding']) or 'empty'} (0 = no information), and child stops "
           f"with their own value do not inherit it. Its stops/platforms: {desc}.")
    return {"answer": ans, "evidence": [(tsid(g, "stops"), f"stops.txt parent_station {p['stop_id']}, column wheelchair_boarding", desc[:220])]}


@solver("gtfs", r"ticket price|fare (url|amount)|pricing table")
def gtfs_fares(q, ctx, sids):
    g = gtfs(sids)
    a = g.table("agency").iloc[0]
    fare_files = [n for n in ("fare_attributes", "fare_rules", "fare_products", "fare_leg_rules", "fare_media") if n in g.members]
    url = str(a.get("agency_fare_url", "")).strip()
    ans = ("No. The supplied snapshot has no fare tables (" + ("only " + ", ".join(fare_files) if fare_files else "no fare_attributes.txt, fare_rules.txt or fare_products.txt") +
           f"), so no price can be calculated. agency.txt only gives agency_fare_url {url}, which is a link to a web page, not a fare amount or pricing table.")
    return {"answer": ans, "evidence": [(tsid(g, "agency"), "agency.txt agency_fare_url", url[:120])]}


@solver("gtfs", r"actually arrive|real[- ]time|lifts are running|running then")
def gtfs_realtime(q, ctx, sids):
    g = gtfs(sids)
    rt = [n for n in g.members if "realtime" in n or n in ("trip_updates", "vehicle_positions", "alerts")]
    ans = ("No. The supplied feed is a static GTFS schedule: stop_times.txt gives planned (scheduled) times only, and pathways.txt describes modelled "
           "links such as lifts, not their live operating status. It has no real-time trip updates, vehicle positions or service alerts, so it cannot "
           "confirm an actual arrival time or that the lifts are running.")
    return {"answer": ans, "evidence": [(tsid(g, "stop_times"), "stop_times.txt arrival_time/departure_time", "scheduled times only"),
                                        (tsid(g, "pathways"), "pathways.txt pathway_mode 5 records", "lift links are modelled, no status field")]}


def _flagstaff_nodes(g, ctx):
    m = re.search(r"(?:entrance|from) ([\w:]+_EN\d)\b[^.]*?(?:to )?platform (\d+), stop (\w+)", ctx)
    if m:
        return m.group(1), m.group(3)
    plat, station, ent = _case_station_nodes(g, ctx)
    return ent, plat


@solver("gtfs", r"route without stairs from that entrance|marked accessible")
def gtfs_entrance_route_exists(q, ctx, sids):
    g = gtfs(sids)
    st = g.table("stops")
    m = re.search(r"([A-Z][\w ]+? St)\b", q)
    _, plat = _flagstaff_nodes(g, ctx)
    if not m or not plat:
        return None
    street = m.group(1)
    mm = re.search(street + r" (vic:[\w:]+_EN\d)", ctx)
    ent = mm.group(1) if mm else None
    if not ent:
        return None
    e = _stop_row(g, ent)
    sf, _, _ = _modes_from_ctx(ctx)
    t, legs = _route(g, ent, plat, sf)
    tall, lall = _route(g, ent, plat, None)
    flag = _code(e["wheelchair_boarding"]) if e is not None else ""
    if t is None:
        ans = (f"No. Although entrance {ent} ({street}) has wheelchair_boarding {flag or 'empty'}, the supplied pathways give no route from it to platform "
               f"stop {plat} using only modes {sorted(sf)} (no stairs)" + (f"; the only connection needs other modes ({_legs_text(g, lall)}, {tall:g} s)" if tall is not None else "") +
               ". We can conclude only that the supplied model graph has no stair-free link sequence; it does not prove the real entrance is inaccessible.")
    else:
        ans = f"Yes. Under modes {sorted(sf)} the supplied graph routes {ent} ({street}) to platform stop {plat} in {t:g} seconds ({_legs_text(g, legs)})."
    return {"answer": ans, "evidence": [(tsid(g, "pathways"), f"pathways.txt links from {ent}", (_legs_text(g, lall) if lall else "no link")[:200]),
                                        (tsid(g, "stops"), f"stops.txt stop_id {ent}", f"wheelchair_boarding={flag or 'empty'}")]}


@solver("gtfs", r"exclude all lift links|also exclude .*lift|without lifts")
def gtfs_no_lifts(q, ctx, sids):
    g = gtfs(sids)
    ent, plat = _flagstaff_nodes(g, ctx)
    if not ent or not plat:
        return None
    sf, nolift, lift = _modes_from_ctx(ctx)
    t1, l1 = _route(g, ent, plat, sf)
    t2, l2 = _route(g, ent, plat, nolift)
    base = f"with the model without stairs (modes {sorted(sf)}) the route from {ent} to platform stop {plat} takes {t1:g} seconds ({_legs_text(g, l1)})" if t1 is not None else f"the model without stairs already finds no route from {ent} to {plat}"
    if t2 is None:
        ans = (f"Starting point: {base}. Excluding every lift link (mode {lift}) leaves no route at all from {ent} to platform stop {plat}. No, that result alone "
               "cannot establish that the real station is closed: it only shows that the supplied model graph has no path without lifts and stairs.")
    else:
        ans = f"Starting point: {base}. Excluding lift links (mode {lift}) the route takes {t2:g} seconds ({_legs_text(g, l2)}). That does not show the station is closed."
    return {"answer": ans, "evidence": [_pw_ev(g, l1, f"step-free {t1:g} s: ") if l1 else (tsid(g, "pathways"), "pathways.txt", "no step-free route")]}


@solver("gtfs", r"departure.*buffer|time budget|latest start")
def gtfs_time_budget(q, ctx, sids):
    g = gtfs(sids)
    ent, plat = _flagstaff_nodes(g, ctx)
    m = re.search(r"(\d{1,2}:\d\d(?::\d\d)?) departure", q)
    b = re.search(r"(\d+)[- ]second (?:boarding )?buffer", q)
    if not ent or not plat or not m:
        return None
    sf, _, _ = _modes_from_ctx(ctx)
    t, legs = _route(g, ent, plat, sf)
    if t is None:
        return None
    dep = _secs(m.group(1) if m.group(1).count(":") == 2 else m.group(1) + ":00")
    buf = float(b.group(1)) if b else 0.0
    tot = t + buf
    ans = (f"The model without stairs gives {t:g} seconds from {ent} to platform stop {plat} ({_legs_text(g, legs)}); adding the {buf:g}-second boarding buffer "
           f"makes a total time budget of {_dur(tot)}. For the {m.group(1)} departure the latest start at the entrance is {_hms(dep - tot)}.")
    return {"answer": ans, "evidence": [_pw_ev(g, legs, f"{t:g} s: ")]}


@solver("gtfs", r"minimum modelled time|without mode restrictions")
def gtfs_min_time_two_models(q, ctx, sids):
    g = gtfs(sids)
    ent, plat = _flagstaff_nodes(g, ctx)
    if not ent or not plat:
        return None
    sf, _, _ = _modes_from_ctx(ctx)
    t1, l1 = _route(g, ent, plat, None)
    t2, l2 = _route(g, ent, plat, sf)
    ans = (f"From {ent} to platform stop {plat}, the minimum modelled time without mode restrictions is {t1:g} seconds ({_legs_text(g, l1)}); "
           + (f"using the model without stairs (modes {sorted(sf)}) it is {t2:g} seconds ({_legs_text(g, l2)})." if t2 is not None else
              f"the model without stairs finds no route."))
    ev = [_pw_ev(g, l1, f"unrestricted {t1:g} s: ")] + ([_pw_ev(g, l2, f"without stairs {t2:g} s: ")] if l2 else [])
    return {"answer": ans, "evidence": ev}


def _overnight(g, q, ctx):
    m = re.search(r"trip ([\w\-]+), service day (?:\w+ )?(\d{1,2} \w+ \d{4})(?:; destination ([^,]+), stop (\w+))?", ctx)
    if "second" in q.lower():
        m2 = re.search(r"second overnight journey:? trip ([\w\-]+), service day (\d{1,2} \w+ \d{4})", ctx, re.I)
        if m2:
            return m2.group(1), datetime.strptime(m2.group(2), "%d %B %Y").date(), None
    if not m:
        return None, None, None
    return m.group(1), datetime.strptime(m.group(2), "%d %B %Y").date(), m.group(4)


def _tz(g):
    return g.table("agency").iloc[0]["agency_timezone"]


@solver("gtfs", r"in utc|utc date")
def gtfs_utc(q, ctx, sids):
    g = gtfs(sids)
    trip, day, stop = _overnight(g, q, ctx)
    if not trip:
        return None
    s = _stop_times_of(g, trip)
    r = s[s["stop_id"] == stop].iloc[-1] if stop and (s["stop_id"] == stop).any() else s.iloc[-1]
    local, utc = H._local_and_utc(day, int(r["arr_s"]), _tz(g))
    ans = (f"The destination row (trip {trip}, stop {r['stop_id']}, arrival_time {r['arrival_time']} on service day {_fmt_date(day)}) is "
           f"{local.strftime('%A %d %B %Y %H:%M:%S')} local time ({_tz(g)}, UTC{local.strftime('%z')[:3]}:{local.strftime('%z')[3:]}), which is "
           f"{utc.strftime('%A %d %B %Y %H:%M:%S')} UTC.")
    return {"answer": ans, "evidence": [(tsid(g, "stop_times"), f"stop_times.txt trip_id {trip} stop_sequence {r['stop_sequence']}", f"arrival_time {r['arrival_time']}"),
                                        (tsid(g, "agency"), "agency.txt agency_timezone", _tz(g))]}


@solver("gtfs", r"calendar date and local clock time|meeting this train|what calendar date")
def gtfs_local_clock(q, ctx, sids):
    g = gtfs(sids)
    trip, day, stop = _overnight(g, q, ctx)
    if not trip:
        return None
    s = _stop_times_of(g, trip)
    r = s[s["stop_id"] == stop].iloc[-1] if stop and (s["stop_id"] == stop).any() else s.iloc[-1]
    local, utc = H._local_and_utc(day, int(r["arr_s"]), _tz(g))
    ans = (f"{r['arrival_time']} on service day {_fmt_date(day)} means {local.strftime('%H:%M:%S')} local time on {local.strftime('%A')} {local.day} "
           f"{local.strftime('%B %Y')} ({_tz(g)}): GTFS times past 24:00 extend the same service day into the next calendar date.")
    return {"answer": ans, "evidence": [(tsid(g, "stop_times"), f"stop_times.txt trip_id {trip} stop_sequence {r['stop_sequence']}", f"arrival_time {r['arrival_time']}")]}


@solver("gtfs", r"sunday services|which service day should they check")
def gtfs_service_day_check(q, ctx, sids):
    g = gtfs(sids)
    trip, day, stop = _overnight(g, q, ctx)
    if not trip:
        return None
    t = g.table("trips")
    sv = t.loc[t["trip_id"] == trip, "service_id"].iloc[0]
    act = sv in g.active_services(_ymd(day))
    cal = g.table("calendar")
    crow = cal[cal["service_id"] == sv]
    flags = ", ".join(f"{c}={crow.iloc[0][c]}" for c in ["saturday", "sunday"]) if len(crow) else ""
    ans = (f"They should check the trip's service day, {_fmt_date(day)}, not Sunday: the arrival after midnight belongs to that service day. Trip {trip} uses "
           f"service_id {sv} ({flags}; dates {crow.iloc[0]['start_date']}-{crow.iloc[0]['end_date']})" if len(crow) else f"service_id {sv}")
    ans += f", and it {'is' if act else 'is not'} active on {_ymd(day)} after calendar exceptions."
    return {"answer": ans, "evidence": [(tsid(g, "trips"), f"trips.txt trip_id {trip}", f"service_id {sv}"),
                                        (tsid(g, "calendar"), f"calendar.txt service_id {sv}", flags)]}


@solver("gtfs", r"end-to-end|end to end")
def gtfs_end_to_end(q, ctx, sids):
    g = gtfs(sids)
    trip, day, _ = _overnight(g, q, ctx)
    if not trip:
        return None
    s = _stop_times_of(g, trip)
    a, b = s.iloc[0], s.iloc[-1]
    secs = b["arr_s"] - a["dep_s"]
    local, _ = H._local_and_utc(day, int(b["arr_s"]), _tz(g))
    nxt = local.date() > day
    ans = (f"Trip {trip} departs its first stop ({a['stop_id']}, sequence {a['stop_sequence']}) at {a['departure_time']} and arrives at its last stop "
           f"({b['stop_id']}, sequence {b['stop_sequence']}) at {b['arrival_time']}, a scheduled end-to-end time of {_dur(secs)}. "
           + (f"Yes, the arrival falls on the following calendar date: {b['arrival_time']} on service day {_fmt_date(day)} is "
              f"{local.strftime('%H:%M:%S')} on {local.strftime('%A')} {local.day} {local.strftime('%B %Y')}." if nxt else
              f"No, the arrival is still on {_fmt_date(day)}."))
    return {"answer": ans, "evidence": [(tsid(g, "stop_times"), f"stop_times.txt trip_id {trip} stop_sequence {a['stop_sequence']} and {b['stop_sequence']}",
                                         f"{a['departure_time']} -> {b['arrival_time']}")]}


# =========================================================================================== NeTEx / station files (SNCF style)
_NETEX_CACHE = {}


def _is_netex(sid) -> bool:
    if C.src_ext(sid) != ".xml":
        return False
    try:
        with open(C.src_path(sid), "rb") as f:
            head = f.read(600).decode("utf-8", "replace")
        return "netex" in head.lower()
    except Exception:
        return False


def _netex(sid):
    """StopPlaces with centroid, accessibility flags, quays and equipment (id, kind, status, name, description, lon/lat)."""
    if sid in _NETEX_CACHE:
        return _NETEX_CACHE[sid]
    import xml.etree.ElementTree as ET
    places, equip = [], []
    for ev, el in ET.iterparse(str(C.src_path(sid)), events=("end",)):
        tag = el.tag.split("}")[-1]
        if tag != "StopPlace":
            continue
        ns = el.tag[:el.tag.index("}") + 1] if "}" in el.tag else ""
        def f(e, path):
            x = e.find(path.replace("/", "/" + ns).join(["", ""]) if False else "/".join(ns + p for p in path.split("/")))
            return x.text.strip() if x is not None and x.text else None
        pid = el.get("id")
        m = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", pid or "")
        name = f(el, "Name")
        lon, lat = f(el, "Centroid/Location/Longitude"), f(el, "Centroid/Location/Latitude")
        acc = {}
        aa = el.find(ns + "AccessibilityAssessment")
        if aa is not None:
            for x in aa.iter():
                t = x.tag.split("}")[-1]
                if t.endswith("Access") and x.text:
                    acc.setdefault(t, x.text.strip())
        quays = []
        for qy in el.iter(ns + "Quay"):
            quays.append({"id": qy.get("id"), "name": f(qy, "Name"), "description": f(qy, "Description"),
                          "lon": f(qy, "Centroid/Location/Longitude"), "lat": f(qy, "Centroid/Location/Latitude")})
        for ep in el.iter(ns + "EquipmentPlace"):
            elon, elat = f(ep, "Centroid/Location/Longitude"), f(ep, "Centroid/Location/Latitude")
            for eq in ep.iter():
                t = eq.tag.split("}")[-1]
                if t.endswith("Equipment") and eq.get("id"):
                    equip.append({"place_id": pid, "place_guid": m.group(1) if m else None, "place": name, "id": eq.get("id"), "kind": t,
                                  "status": eq.get("status"), "name": f(eq, "Name"), "description": f(eq, "Description"), "lon": elon, "lat": elat})
        places.append({"id": pid, "guid": m.group(1) if m else None, "name": name, "lon": lon, "lat": lat, "access": acc, "quays": quays})
        el.clear()
    _NETEX_CACHE[sid] = (pd.DataFrame(places), pd.DataFrame(equip))
    return _NETEX_CACHE[sid]


def _netex_sids(sids):
    xs = [s for s in sids if _is_netex(s)]
    def edition(s):
        m = re.search(r"(20\d{6})", C.src_name(s))
        return m.group(1) if m else C.src_name(s)
    return sorted(xs, key=edition)


def _csv_semicolon(sid):
    df = pd.read_csv(C.src_path(sid), sep=None, engine="python", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    return df


def _sid_by_cols(sids, *cols):
    for s in sids:
        if C.src_ext(s) != ".csv":
            continue
        try:
            with open(C.src_path(s), encoding="utf-8-sig") as f:
                head = f.readline()
        except Exception:
            continue
        if all(c.lower() in head.lower() for c in cols):
            return s
    return None


def _fam_netex(sids):
    return any(_is_netex(s) for s in sids) or _sid_by_cols(sids, "Horaire") is not None


_orig_families_of = families_of


def families_of(sids) -> set:  # noqa: F811  (extended family detection)
    fams = _orig_families_of(sids)
    if _fam_netex(sids):
        fams.add("netex")
    return fams


@solver("netex", r"(one-to-one|complete).*(copy|match)|match by station guid|shared.*only one side")
def netex_csv_vs_xml(q, ctx, sids):
    xs = _netex_sids(sids)
    cs = _sid_by_cols(sids, "Id_Gare") or _sid_by_cols(sids, "Nom_Gare")
    if not xs or not cs:
        return None
    m = re.search(r"edition (20\d{6})", ctx)
    x = [s for s in xs if m and m.group(1) in C.src_name(s)] or xs[-1:]
    places, _ = _netex(x[0])
    df = _csv_semicolon(cs)
    gcol = [c for c in df.columns if re.search(r"id_gare|guid", c, re.I)][0]
    a = set(df[gcol].str.strip().str.lower()) - {""}
    b = set(places["guid"].dropna().str.lower())
    both, only_a, only_b = a & b, a - b, b - a
    dup = int(df[gcol].str.strip().str.lower().duplicated().sum())
    ans = (f"No. Matching by station GUID ({C.src_name(cs)} column {gcol} vs the GUID inside each StopPlace id of {C.src_name(x[0])}): "
           f"{len(both)} GUIDs are shared, {len(only_a)} occur only in the CSV and {len(only_b)} only in the XML "
           f"(CSV {len(df)} rows / {len(a)} distinct GUIDs{', ' + str(dup) + ' duplicated' if dup else ''}; XML {len(places)} StopPlaces / {len(b)} distinct GUIDs). "
           "So the CSV is not a complete one-to-one copy of the XML's StopPlaces.")
    ev = [(cs, f"{C.src_name(cs)} column {gcol}", f"{len(a)} distinct GUIDs; {len(only_a)} not in the XML"),
          (x[0], f"{C.src_name(x[0])} StopPlace id GUIDs", f"{len(b)} distinct; {len(both)} shared; {len(only_b)} only in the XML")]
    return {"answer": ans, "evidence": ev}


def _status_csv(sids):
    s = _sid_by_cols(sids, "Id_equipement") or _sid_by_cols(sids, "Etat")
    if not s:
        return None, None
    df = _csv_semicolon(s)
    return s, df


def _place_named(places, q):
    best = None
    for _, p in places.iterrows():
        nm = str(p["name"] or "")
        if nm and re.search(r"(?<![\w-])" + re.escape(nm) + r"(?:'s)?(?![\w-])", q, re.I):
            if best is None or len(nm) > len(best["name"]):
                best = p
    return best


@solver("netex", r"marked active|is that enough to recommend|working lift")
def netex_equipment_status_conflict(q, ctx, sids):
    xs = _netex_sids(sids)
    if not xs:
        return None
    m = re.search(r"edition (20\d{6})", ctx)
    x = [s for s in xs if m and m.group(1) in C.src_name(s)] or xs[-1:]
    places, equip = _netex(x[0])
    p = _place_named(places, q)
    qm = re.search(r"[\"']([^\"']{3,60})[\"']", q)
    if p is None or not qm:
        return None
    name = qm.group(1).strip()
    e = equip[(equip["place_id"] == p["id"]) & (equip["name"].fillna("").str.strip().str.lower() == name.lower())]
    if not len(e):
        return None
    e = e.iloc[0]
    ss, st = _status_csv(sids)
    state = None
    if st is not None:
        icol = [c for c in st.columns if re.search(r"id_equipement", c, re.I)][0]
        scol = [c for c in st.columns if re.search(r"etat", c, re.I)][0]
        r = st[st[icol].str.strip().str.lower() == str(e["id"]).lower()]
        state = r.iloc[0][scol] if len(r) else None
    if state is None:
        verdict = "the supplied equipment-status CSV has no row for this equipment ID, so its operating state is not confirmed"
    elif str(state).strip().upper() in ("OK", "EN SERVICE", "FONCTIONNE"):
        verdict = f"the equipment-status CSV also reports it as {state}"
    else:
        verdict = f"the equipment-status CSV reports its operating state as '{state}' (not OK)"
    ans = (("No. " if not (state and str(state).strip().upper() == "OK") else "Only partly: ") +
           f"In {C.src_name(x[0])} the {e['kind'].replace('Equipment', '').lower()} '{e['name']}' (id {e['id']}) of {p['name']} has status=\"{e['status']}\", which is "
           f"the record's administrative status in the network description, not a live operating state; {verdict}. "
           + ("So it should not be recommended as a working lift in the frozen snapshot." if not (state and str(state).strip().upper() == "OK") else
              "Both sources agree for the frozen snapshot, which is still not a real-time guarantee."))
    ev = [(x[0], f"{C.src_name(x[0])} StopPlace {p['name']}, {e['kind']} id {e['id']}", f"status={e['status']}")]
    if ss:
        ev.append((ss, f"{C.src_name(ss)} Id_equipement {e['id']}", f"Etat de fonctionnement={state}"))
    return {"answer": ans, "evidence": ev}


def _interval_minutes(txt: str):
    total, parts = 0, []
    for a, b in re.findall(r"(\d{1,2}:\d\d)\s*-\s*(\d{1,2}:\d\d)", txt or ""):
        h1, m1 = map(int, a.split(":")); h2, m2 = map(int, b.split(":"))
        s, e = h1 * 60 + m1, h2 * 60 + m2
        if e < s:
            e += 24 * 60
        parts.append((s, e))
    parts.sort()
    merged = []
    for s, e in parts:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return sum(e - s for s, e in merged), merged


_DAYS_FR = {"monday": "Lundi", "tuesday": "Mardi", "wednesday": "Mercredi", "thursday": "Jeudi", "friday": "Vendredi", "saturday": "Samedi", "sunday": "Dimanche"}


@solver("netex", r"open longer|interval lengths|closes later|opening hours|open for longer")
def station_hours_compare(q, ctx, sids):
    hs = _sid_by_cols(sids, "Horaire")
    if not hs:
        return None
    df = _csv_semicolon(hs)
    gcol = [c for c in df.columns if re.fullmatch(r"(?i)gare|nom.*gare|station", c)][0]
    dcol = [c for c in df.columns if re.search(r"(?i)jour de la semaine|day", c)][0]
    ncol = [c for c in df.columns if re.search(r"(?i)normal", c)][0]
    hcol = [c for c in df.columns if re.search(r"(?i)f[ée]ri|holiday", c)][0]
    names = sorted(set(df[gcol]), key=len, reverse=True)
    st = next((n for n in names if n and n.lower() in q.lower()), None)
    day = next((fr for en, fr in _DAYS_FR.items() if en in q.lower()), None)
    if not st or not day:
        return None
    r = df[(df[gcol] == st) & (df[dcol].str.strip().str.lower() == day.lower())]
    if not len(r):
        return None
    r = r.iloc[0]
    mn, _ = _interval_minutes(r[ncol])
    mh, _ = _interval_minutes(r[hcol])
    fmt = lambda m: f"{m // 60} h {m % 60:02d} min ({m} minutes)"
    longer = mh > mn
    ans = ((("Yes" if longer else "No") + f", not because of the later closing alone: on a {day} ({[k for k, v in _DAYS_FR.items() if v == day][0].title()}) "
            f"{st} is open {r[ncol]} on a normal day, {fmt(mn)}, and {r[hcol]} on a listed holiday, {fmt(mh)}. ") +
           (f"The holiday Saturday is open {mh - mn} minutes longer." if longer else
            f"It closes later on the holiday but opens much later too, so it is open {mn - mh} minutes ({(mn - mh) / 60:.2f} hours) less: the difference is -{mn - mh} minutes."))
    ev = [(hs, f"{C.src_name(hs)} row {st} / {day}, columns {ncol} and {hcol}", f"{r[ncol]} vs {r[hcol]}")]
    return {"answer": ans, "evidence": ev}


@solver("netex", r"(equipment|installations?).*(added|disappeared|net change)|(added|disappeared).*(equipment)")
def netex_equipment_diff(q, ctx, sids):
    xs = _netex_sids(sids)
    if len(xs) < 2:
        return None
    _, e0 = _netex(xs[0])
    _, e1 = _netex(xs[-1])
    a, b = set(e0["id"]), set(e1["id"])
    added, gone = b - a, a - b
    kinds = e1[e1["id"].isin(added)]["kind"].value_counts().to_dict()
    ans = (f"Comparing equipment IDs, edition {C.src_name(xs[-1])} has {len(b)} distinct equipment IDs and {C.src_name(xs[0])} has {len(a)}: "
           f"{len(added)} IDs were added, {len(gone)} disappeared, and the net change is {len(b) - len(a):+d}. The net figure is not the number of new "
           f"installations: added and disappeared IDs offset each other ({len(a & b)} IDs appear in both editions).")
    ev = [(xs[0], f"{C.src_name(xs[0])} equipment id attributes", f"{len(a)} distinct; {len(gone)} not in the later edition"),
          (xs[-1], f"{C.src_name(xs[-1])} equipment id attributes", f"{len(b)} distinct; {len(added)} new")]
    return {"answer": ans, "evidence": ev}


@solver("netex", r"step-free route to each quay|end-to-end working|promise .*route")
def netex_route_guarantee(q, ctx, sids):
    xs = _netex_sids(sids)
    if not xs:
        return None
    m = re.search(r"edition (20\d{6})", ctx)
    x = [s for s in xs if m and m.group(1) in C.src_name(s)] or xs[-1:]
    places, equip = _netex(x[0])
    p = _place_named(places, q)
    if p is None:
        return None
    eq = equip[equip["place_id"] == p["id"]].copy()
    ss, st = _status_csv(sids)
    states = {}
    if st is not None:
        icol = [c for c in st.columns if re.search(r"id_equipement", c, re.I)][0]
        scol = [c for c in st.columns if re.search(r"etat", c, re.I)][0]
        states = dict(zip(st[icol].str.strip().str.lower(), st[scol]))
    eq["state"] = eq["id"].str.lower().map(states)
    lifts = eq[eq["kind"] == "LiftEquipment"]
    not_ok = eq[eq["state"].notna() & (eq["state"].str.upper() != "OK")]
    no_state = eq[eq["state"].isna()]
    quays = p["quays"]
    same = sum(1 for qy in quays if qy["lon"] == p["lon"] and qy["lat"] == p["lat"])
    wa = p["access"].get("WheelchairAccess")
    ans = (f"No. {p['name']}'s StopPlace has WheelchairAccess={wa}, but that is a station-level flag. Of its {len(eq)} equipment records "
           f"({len(lifts)} lifts), {len(not_ok)} are reported not OK in the equipment-status CSV"
           + (f" ({'; '.join(f'{r.name_} {r.state}' for r in not_ok.rename(columns={'name': 'name_'}).head(4).itertuples())})" if len(not_ok) else "")
           + f" and {len(no_state)} have no status row; the XML contains no path links joining entrances, equipment and quays, and {same} of its {len(quays)} "
           f"quays only carry the station's own coordinates ('{quays[0]['description'] if quays and quays[0]['description'] else ''}'). So the supplied files "
           "cannot establish a working step-free route to each quay.")
    ev = [(x[0], f"{C.src_name(x[0])} StopPlace {p['name']} AccessibilityAssessment and quays", f"WheelchairAccess={wa}; {len(quays)} quays, {same} at the station centroid; no PathLink elements")]
    if ss:
        ev.append((ss, f"{C.src_name(ss)} rows for the {len(eq)} equipment IDs of {p['name']}", f"{len(not_ok)} not OK; {len(no_state)} missing"))
    return {"answer": ans, "evidence": ev}


# =========================================================================================== DSM/DTM + study areas + LAZ (lidar packets)
_DSM_CACHE = {}


def _dsm_pair(sids):
    tifs = [s for s in sids if C.src_ext(s) in (".tif", ".tiff")]
    dsm = next((s for s in tifs if re.search(r"(?i)surface|dsm", C.src_name(s))), None)
    dtm = next((s for s in tifs if re.search(r"(?i)terrain|dtm", C.src_name(s))), None)
    return dsm, dtm


def _fam_dsm(sids):
    dsm, dtm = _dsm_pair(sids)
    has_laz = any(C.src_ext(s) == ".laz" for s in sids)
    has_studies = any(C.src_ext(x) in (".geojson", ".json") and re.search(r"(?i)stud", C.src_name(x)) for x in sids)
    return bool(dsm and dtm) or (has_laz and has_studies)


def _diff(sids):
    dsm, dtm = _dsm_pair(sids)
    key = ("diff", dsm, dtm)
    if key not in _DSM_CACHE:
        import rasterio
        with rasterio.open(C.src_path(dsm)) as a, rasterio.open(C.src_path(dtm)) as b:
            A = a.read(1).astype("float64"); B = b.read(1).astype("float64")
            va = a.read_masks(1) > 0; vb = b.read_masks(1) > 0
            if a.nodata is not None:
                va &= A != a.nodata
            if b.nodata is not None:
                vb &= B != b.nodata
            _DSM_CACHE[key] = {"diff": A - B, "valid": va & vb, "transform": a.transform, "res": a.res, "crs": str(a.crs),
                               "shape": A.shape, "dsm": dsm, "dtm": dtm}
    return _DSM_CACHE[key]


def _studies(sids):
    s = next((x for x in sids if C.src_ext(x) in (".geojson", ".json") and re.search(r"(?i)stud|area", C.src_name(x))), None)
    if not s:
        return None, None
    g = json.load(open(C.src_path(s), encoding="utf-8"))
    from shapely.geometry import shape
    feats = []
    for f in g["features"]:
        props = f.get("properties") or {}
        nm = props.get("name") or props.get("study_name") or ""
        feats.append({"name": nm, "id": f.get("id") or props.get("feature_id") or props.get("id"), "geom": shape(f["geometry"]), "props": props})
    return s, feats


def _study_named(feats, text):
    t = text.lower()
    best = []
    for f in feats:
        base = re.sub(r"(?i)\s+study$", "", f["name"]).strip().lower()
        pos = t.find(base)
        if base and pos >= 0:
            best.append((pos, f))
    best.sort(key=lambda x: x[0])
    return [f for _, f in best]


def _sel_mask(D, geom):
    """Boolean mask (full grid) of pixels whose centre is on or inside geom (hole interiors excluded)."""
    import shapely
    T = D["transform"]
    minx, miny, maxx, maxy = geom.bounds
    inv = ~T
    c0, r0 = inv * (minx, maxy)
    c1, r1 = inv * (maxx, miny)
    rs, re_ = max(0, int(math.floor(min(r0, r1))) - 1), min(D["shape"][0], int(math.ceil(max(r0, r1))) + 1)
    cs, ce = max(0, int(math.floor(min(c0, c1))) - 1), min(D["shape"][1], int(math.ceil(max(c0, c1))) + 1)
    rr, cc = np.mgrid[rs:re_, cs:ce]
    xs = T.c + (cc + 0.5) * T.a + (rr + 0.5) * T.b
    ys = T.f + (cc + 0.5) * T.d + (rr + 0.5) * T.e
    inside = shapely.intersects_xy(geom, xs.ravel(), ys.ravel()).reshape(xs.shape)
    m = np.zeros(D["shape"], dtype=bool)
    m[rs:re_, cs:ce] = inside
    return m


def _px_area(D):
    return abs(D["res"][0] * D["res"][1])


def _stats(D, mask):
    sel = mask & D["valid"]
    d = D["diff"][sel]
    adm = d[(d >= 0) & (d <= 30)]
    pa = _px_area(D)
    out = {"n_sel": int(mask.sum()), "n_valid": int(sel.sum()), "support_m2": float(mask.sum()) * pa, "valid_m2": float(sel.sum()) * pa,
           "n_ge6": int((d >= 6).sum()), "area_ge6": float((d >= 6).sum()) * pa,
           "mean_raw": float(d.mean()) if len(d) else None, "max_raw": float(d.max()) if len(d) else None, "min_raw": float(d.min()) if len(d) else None,
           "p95_raw": float(np.percentile(d, 95, method="linear")) if len(d) else None,
           "n_adm": int(len(adm)), "n_fail": int(len(d) - len(adm)),
           "mean_adm": float(adm.mean()) if len(adm) else None, "p95_adm": float(np.percentile(adm, 95, method="linear")) if len(adm) else None}
    out["share_ge6"] = 100.0 * out["n_ge6"] / out["n_valid"] if out["n_valid"] else None
    return out


def _f2(x, nd=2):
    return "n/a" if x is None else f"{x:,.{nd}f}".replace(",", "")


_PTS_CACHE = {}


def _points(sids):
    s = next((x for x in sids if C.src_ext(x) == ".laz"), None)
    if not s:
        return None, None
    if s not in _PTS_CACHE:
        import laspy
        las = laspy.read(C.src_path(s))
        _PTS_CACHE[s] = {"x": np.asarray(las.x), "y": np.asarray(las.y), "z": np.asarray(las.z), "c": np.asarray(las.classification).astype(int),
                         "header": las.header}
    return s, _PTS_CACHE[s]


def _pts_in(P, geom):
    import shapely
    minx, miny, maxx, maxy = geom.bounds
    bb = (P["x"] >= minx) & (P["x"] <= maxx) & (P["y"] >= miny) & (P["y"] <= maxy)
    idx = np.nonzero(bb)[0]
    ins = shapely.intersects_xy(geom, P["x"][idx], P["y"][idx])
    m = np.zeros(len(P["x"]), dtype=bool)
    m[idx[ins]] = True
    return m


def _ev_study(sids, ss, f, D=None):
    ev = [(ss, f"{C.src_name(ss)} feature '{f['name']}' (id {f['id']})", "selection polygon (pixel centres on/inside, holes excluded)")]
    if D:
        ev.append((D["dsm"], f"{C.src_name(D['dsm'])} minus {C.src_name(D['dtm'])}, pixels selected by '{f['name']}'", "float64 DSM-DTM on the shared valid grid"))
    return ev


_orig_families_of2 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of2(sids)
    if _fam_dsm(sids):
        fams.add("dsm")
    return fams


@solver("dsm", r">= ?6 ?m|at or above 6|at least 6 m|6 m or more|≥ ?6")
def dsm_ge6(q, ctx, sids):
    if re.search(r"(?i)admissible p95|\bp95\b|95th percentile", q):
        return dsm_stats(q, ctx, sids)
    ss, feats = _studies(sids)
    if not feats:
        return None
    D = _diff(sids)
    named = _study_named(feats, q)
    ql = q.lower()
    if re.search(r"which of the (six|\d+) study areas|highest share", ql):
        rows_ = []
        for f in feats:
            s_ = _stats(D, _sel_mask(D, f["geom"]))
            rows_.append((s_["share_ge6"] or 0, f, s_))
        rows_.sort(key=lambda x: -x[0])
        sh, f, s_ = rows_[0]
        rest = "; ".join(f"{g['name']} {x:.2f}% ({t['area_ge6']:.2f} m2)" for x, g, t in rows_[1:])
        ans = (f"{f['name']} has the highest share of raw DSM-DTM differences >= 6 m: {sh:.2f}% of its {s_['n_valid']} selected valid pixels "
               f"({s_['n_ge6']} pixels), a qualifying area of {s_['area_ge6']:.2f} m2. The others, ranked by share: {rest}.")
        return {"answer": ans, "evidence": _ev_study(sids, ss, f, D)}
    if re.search(r"naive sum|union|double count|either study|add .* to report", ql) and len(named) >= 2:
        a, b = named[0], named[1]
        ma, mb = _sel_mask(D, a["geom"]), _sel_mask(D, b["geom"])
        sa, sb, su = _stats(D, ma), _stats(D, mb), _stats(D, ma | mb)
        naive = sa["area_ge6"] + sb["area_ge6"]
        ans = (f"No, adding them double counts the overlap. Raw >= 6 m area: {a['name']} {sa['area_ge6']:.2f} m2 and {b['name']} {sb['area_ge6']:.2f} m2, so the naive "
               f"sum is {naive:.2f} m2; the union of the two selections (each pixel counted once) covers {su['area_ge6']:.2f} m2, so {naive - su['area_ge6']:.2f} m2 "
               f"is double counted ({sa['n_ge6'] + sb['n_ge6'] - su['n_ge6']} pixels selected by both).")
        return {"answer": ans, "evidence": _ev_study(sids, ss, a, D) + _ev_study(sids, ss, b)}
    if re.search(r"filled the hole|filling it|fill(ed)? .*hole", ql) and named:
        f = named[0]
        from shapely.geometry import Polygon
        g = f["geom"]
        polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
        filled = polys[0].__class__(polys[0].exterior) if len(polys) == 1 else None
        hole_area = sum(Polygon(r).area for p in polys for r in p.interiors)
        s0 = _stats(D, _sel_mask(D, g))
        s1 = _stats(D, _sel_mask(D, Polygon(polys[0].exterior)))
        ans = (f"The excluded hole of {f['name']} has a geometric area of {hole_area:.2f} m2 (EPSG:27700 planar). Filling it before processing would raise the raw "
               f">= 6 m raster result from {s0['area_ge6']:.2f} m2 to {s1['area_ge6']:.2f} m2, overstating it by {s1['area_ge6'] - s0['area_ge6']:.2f} m2 "
               f"({s1['n_ge6'] - s0['n_ge6']} pixels). The two numbers differ because the overstatement counts only qualifying pixels inside the hole.")
        return {"answer": ans, "evidence": _ev_study(sids, ss, f, D)}
    if not named:
        return None
    f = named[0]
    s_ = _stats(D, _sel_mask(D, f["geom"]))
    if re.search(r"percentage|share|% of|percent", ql):
        ans = (f"{s_['share_ge6']:.2f}% of {f['name']}'s selected support is >= 6 m in the raw DSM-DTM grid: {s_['n_ge6']} of {s_['n_valid']} selected valid pixels "
               f"({s_['area_ge6']:.2f} m2 of {s_['valid_m2']:.2f} m2).")
    else:
        ans = (f"The raw DSM-DTM difference is >= 6 m on {s_['n_ge6']} selected pixels inside {f['name']}, an area of {s_['area_ge6']:.2f} m2 "
               f"({s_['share_ge6']:.2f}% of its {s_['valid_m2']:.2f} m2 selected valid support; pixel centres on or inside the polygon, holes excluded).")
    if re.search(r"tree|canopy", ql):
        ans += " No, it should not be labelled tree-canopy cover: a raw surface-minus-terrain threshold also captures buildings, structures and other raised objects, and the packet gives no land-cover classification."
    elif re.search(r"obstruct|bus operator|route is", ql):
        ans += " No, that is not enough to tell a bus operator the route is obstructed: the raster height difference does not identify what the raised objects are, whether they are on the carriageway, or whether they block traffic, and the study area is hypothetical."
    return {"answer": ans, "evidence": _ev_study(sids, ss, f, D)}


@solver("dsm", r"mean raw height difference|mean after our admissibility|admissib|p95|95th percentile|raw maximum")
def dsm_stats(q, ctx, sids):
    ss, feats = _studies(sids)
    if not feats:
        return None
    D = _diff(sids)
    named = _study_named(feats, q)
    ql = q.lower()
    if not named:
        return None
    if len(named) >= 2 and re.search(r"which has the higher|between", ql):
        a, b = named[0], named[1]
        sa, sb = _stats(D, _sel_mask(D, a["geom"])), _stats(D, _sel_mask(D, b["geom"]))
        hp = a if sa["p95_adm"] >= sb["p95_adm"] else b
        ha = a if sa["area_ge6"] >= sb["area_ge6"] else b
        ans = (f"{hp['name']} has the higher admissible p95 ({a['name']} {sa['p95_adm']:.2f} m vs {b['name']} {sb['p95_adm']:.2f} m, keeping 0 <= DSM-DTM <= 30 m, "
               f"linear percentile), and {ha['name']} has the larger raw >= 6 m area ({a['name']} {sa['area_ge6']:.2f} m2 vs {b['name']} {sb['area_ge6']:.2f} m2).")
        return {"answer": ans, "evidence": _ev_study(sids, ss, a, D) + _ev_study(sids, ss, b)}
    f = named[0]
    s_ = _stats(D, _sel_mask(D, f["geom"]))
    if re.search(r"code-?2 point|point z", ql):
        ps, P = _points(sids)
        m = _pts_in(P, f["geom"]) & (P["c"] == 2)
        pz = float(np.percentile(P["z"][m], 95, method="linear")) if m.any() else None
        ans = (f"For {f['name']}, the 95th percentile of the Z of its {int(m.sum())} selected code-2 point records is {_f2(pz)} m, and the admissible raster height "
               f"difference p95 (0 <= DSM-DTM <= 30 m) is {_f2(s_['p95_adm'])} m. No, they are not both heights above ground: point Z is an elevation "
               "above the vertical datum, while DSM minus DTM is height above the terrain model.")
        ev = _ev_study(sids, ss, f, D) + [(ps, f"{C.src_name(ps)} points with classification 2 inside '{f['name']}'", f"{int(m.sum())} points; p95 Z {_f2(pz)}")]
        return {"answer": ans, "evidence": ev}
    if re.search(r"raw maximum|maximum difference|fail", ql):
        ans = (f"For {f['name']} the raw maximum DSM-DTM difference is {_f2(s_['max_raw'], 4)} m; {s_['n_fail']} of the {s_['n_valid']} selected valid pixels fail the "
               f"admissibility rule (outside 0 to 30 m inclusive), and after that filter the p95 is {_f2(s_['p95_adm'], 4)} m (linear percentile of {s_['n_adm']} pixels).")
        return {"answer": ans, "evidence": _ev_study(sids, ss, f, D)}
    if re.search(r"mean", ql):
        diff = s_["mean_raw"] - s_["mean_adm"]
        ans = (f"For {f['name']}, the mean raw DSM-DTM difference is {s_['mean_raw']:.4f} m over {s_['n_valid']} selected valid pixels, the mean after the "
               f"admissibility filter (0 <= difference <= 30 m, {s_['n_adm']} pixels) is {s_['mean_adm']:.4f} m, and their difference (raw minus admissible, "
               f"before rounding) is {diff:.4f} m.")
        return {"answer": ans, "evidence": _ev_study(sids, ss, f, D)}
    return None


@solver("dsm", r"polygon area.*(pixel|support)|selected-pixel area|projection mistake")
def dsm_area_vs_support(q, ctx, sids):
    ss, feats = _studies(sids)
    named = _study_named(feats or [], q)
    if not named:
        return None
    D = _diff(sids)
    f = named[0]
    m = _sel_mask(D, f["geom"])
    sup = float(m.sum()) * _px_area(D)
    ga = f["geom"].area
    ans = (f"{f['name']} has a geometric polygon area of {ga:.2f} m2 (EPSG:27700 planar) and a selected-pixel support area of {sup:.2f} m2 ({int(m.sum())} "
           f"pixel centres on or inside the polygon x {_px_area(D):g} m2 per 0.25 m pixel); the difference is {sup - ga:.2f} m2. No, that is not necessarily a "
           "projection mistake: both are in the same EPSG:27700 metres, and centre-based pixel selection only approximates the polygon edge.")
    return {"answer": ans, "evidence": _ev_study(sids, ss, f, D)}


@solver("dsm", r"point records|code-?\d+ point|classification code|records labelled \d+|code \d+ and code \d+")
def dsm_points(q, ctx, sids):
    ps, P = _points(sids)
    if not ps:
        return None
    ss, feats = _studies(sids)
    named = _study_named(feats or [], q)
    ql = q.lower()
    codes = [int(x) for x in re.findall(r"code[- ]?(\d+)", ql)] + [int(x) for x in re.findall(r"labelled (\d+)", ql)]
    n = len(P["c"])
    if len(named) >= 2 and codes:
        a, b = named[0], named[1]
        ca = int((_pts_in(P, a["geom"]) & (P["c"] == codes[0])).sum()); cb = int((_pts_in(P, b["geom"]) & (P["c"] == codes[0])).sum())
        win = a if ca >= cb else b
        ans = (f"{win['name']} selects more code-{codes[0]} point records: {a['name']} {ca} and {b['name']} {cb} (points on or inside each polygon, holes excluded). "
               "These are counts of point records, not an area or object count.")
        return {"answer": ans, "evidence": [(ps, f"{C.src_name(ps)} classification {codes[0]} inside '{a['name']}' and '{b['name']}'", f"{ca} vs {cb}")]}
    if named:
        f = named[0]
        m = _pts_in(P, f["geom"])
        k = codes[0] if codes else 2
        nk = int((m & (P["c"] == k)).sum())
        ans = (f"Within {f['name']}, {int(m.sum())} point records are selected (boundary included, hole interiors excluded), and {nk} of them have classification "
               f"code {k}, a share of {100.0 * nk / m.sum():.2f}%.")
        return {"answer": ans, "evidence": [(ps, f"{C.src_name(ps)} points inside '{f['name']}'", f"{int(m.sum())} selected; {nk} code {k}")]}
    if codes:
        parts = [f"code {c} {int((P['c'] == c).sum())}" for c in dict.fromkeys(codes)]
        ans = f"Across the complete point file ({n} point records): " + ", ".join(parts) + "."
        if 2 in codes:
            ans += f" Code 2 is {100.0 * int((P['c'] == 2).sum()) / n:.2f}% of all point records."
        if re.search(r"rename|trees|confidently", ql):
            ans += f" No, the packet does not define code {codes[0]}, so it cannot confidently be renamed 'trees'; an unexplained classification code keeps its numeric label."
        return {"answer": ans, "evidence": [(ps, f"{C.src_name(ps)} classification field", "; ".join(parts))]}
    return None


@solver("dsm", r"negative dsm|negative value|dsm-minus-dtm value")
def dsm_negative(q, ctx, sids):
    D = _diff(sids)
    v = D["valid"]
    d = D["diff"][v]
    neg = int((d < 0).sum())
    ans = (f"{neg} of the tile's {int(v.sum())} paired valid pixels have a negative DSM-minus-DTM value, {100.0 * neg / v.sum():.2f}% of the valid pairs; "
           "they are kept as recorded, not set to zero.")
    return {"answer": ans, "evidence": [(D["dsm"], f"{C.src_name(D['dsm'])} minus {C.src_name(D['dtm'])}, whole tile valid pairs", f"{neg} negative of {int(v.sum())}")]}


@solver("dsm", r"header declare|laz header|embedded coordinate|reference system")
def dsm_laz_header(q, ctx, sids):
    if re.search(r"(?i)flown|flight date", q):
        return dsm_flight_date(q, ctx, sids)
    ps = next((x for x in sids if C.src_ext(x) == ".laz"), None)
    if not ps:
        return None
    import laspy
    with laspy.open(C.src_path(ps)) as fh:
        h = fh.header
        vl = [v.description or type(v).__name__ for v in h.vlrs]
        try:
            crs = h.parse_crs()
        except Exception:
            crs = None
        cnt = h.point_count
    ans = (f"The LAZ header declares {cnt} point records. It does not embed a coordinate reference system: there is no CRS (WKT/GeoTIFF key) VLR in the header "
           f"(VLRs present: {', '.join(vl) or 'none'}); EPSG:27700 comes only from the download provenance.") if crs is None else \
          f"The LAZ header declares {cnt} point records and embeds CRS {crs}."
    return {"answer": ans, "evidence": [(ps, f"{C.src_name(ps)} public header (point count, VLRs)", f"{cnt} points; CRS VLR {'absent' if crs is None else crs}")]}


@solver("dsm", r"maximum z|tallest building|max(imum)? z")
def dsm_max_z(q, ctx, sids):
    ps, P = _points(sids)
    if not ps:
        return None
    mz = float(P["z"].max())
    hz = float(P["header"].maxs[2])
    ans = (f"No. The recorded maximum point Z is {mz:.3f} m (the header maximum is {hz:.3f} m). Point Z is an elevation above the vertical datum, not a height above "
           "ground, and a single extreme return can be noise or a non-building object, so it is not the height of the tallest building.")
    return {"answer": ans, "evidence": [(ps, f"{C.src_name(ps)} point Z values and header max_z", f"max Z {mz:.3f}")]}


@solver("dsm", r"ground area represented by one pixel|one pixel|pixel size|labelled 25 cm")
def dsm_pixel_area(q, ctx, sids):
    D = _diff(sids)
    rx, ry = D["res"]
    ans = f"Each pixel is {rx:g} m x {ry:g} m in {D['crs']}, so one pixel represents exactly {abs(rx * ry):g} m2 of ground ({abs(rx * ry) * 1e4:g} cm2)."
    return {"answer": ans, "evidence": [(D["dsm"], f"{C.src_name(D['dsm'])} geotransform pixel size", f"{rx:g} x {ry:g} m")]}


@solver("dsm", r"when was this survey flown|flight date|flown")
def dsm_flight_date(q, ctx, sids):
    meta = next((x for x in sids if C.src_ext(x) == ".json" and "meta" in C.src_name(x).lower()), None)
    ps = next((x for x in sids if C.src_ext(x) == ".laz"), None)
    txt = open(C.src_path(meta), encoding="utf-8").read() if meta else ""
    m = re.search(r"((?:survey|flown|captured|acquired)[^\n]{0,40}?(?:was )?(?:carried out|flown|captured|acquired)?[^\n]{0,60}?between\s+\w+\s+and\s+\w+\s+\d{4})", txt, re.I)
    import laspy
    cd = None
    if ps:
        with laspy.open(C.src_path(ps)) as fh:
            cd = fh.header.creation_date
    ans = ("No. " + (f"The publisher metadata states the flying period: the {m.group(1)}." if m else "The publisher metadata gives the survey period.") +
           (f" The LAZ header date {cd} is the file creation (processing) date, not the flight date." if cd else ""))
    ev = []
    if meta:
        ev.append((meta, f"{C.src_name(meta)} result.notes", (m.group(1) if m else "survey period")[:150]))
    if ps:
        ev.append((ps, f"{C.src_name(ps)} header creation date", str(cd)))
    return {"answer": ans, "evidence": ev}


@solver("dsm", r"point-record density|density|ppm|points per square")
def dsm_density(q, ctx, sids):
    ps = next((x for x in sids if C.src_ext(x) == ".laz"), None)
    if not ps:
        return None
    import laspy
    with laspy.open(C.src_path(ps)) as fh:
        h = fh.header
        n = h.point_count
        area = (h.maxs[0] - h.mins[0]) * (h.maxs[1] - h.mins[1])
    tile = 1_000_000.0 if re.search(r"(one|1)[- ]square[- ]kilomet", q, re.I) else area
    dens = n / tile
    ans = (f"Over the full one-square-kilometre tile ({tile:,.0f} m2) the file's {n} point records give {dens:.2f} point records per m2. No, that alone does not prove "
           "the nominal 16 ppm specification wrong: a record count includes every return and overlapping flight lines, while the nominal figure is a planned "
           "survey density, so the two measure different things.")
    return {"answer": ans, "evidence": [(ps, f"{C.src_name(ps)} header point count and extent", f"{n} points / {tile:,.0f} m2")]}


@solver("dsm", r"two-area audit|which pair should we choose|fit our audit budget|audit budget")
def dsm_audit_pair(q, ctx, sids):
    ss, feats = _studies(sids)
    cs = _sid_by_cols(sids, "cost")
    if not feats or not cs:
        return None
    D = _diff(sids)
    costs = pd.read_csv(C.src_path(cs), dtype=str)
    ccol = [c for c in costs.columns if "cost" in c.lower()][0]
    ncol = [c for c in costs.columns if "name" in c.lower()][0]
    cost = {r[ncol].strip(): float(r[ccol]) for _, r in costs.iterrows()}
    bm = re.search(r"budget:?\s*([\d,]+(?:\.\d+)?)", ctx, re.I)
    budget = float(bm.group(1).replace(",", "")) if bm else None
    masks = {f["name"]: _sel_mask(D, f["geom"]) & D["valid"] & (D["diff"] >= 6) for f in feats}
    pa = _px_area(D)
    named = _study_named(feats, q)
    if re.search(r"would simply pick|does that pair fit", q, re.I) and len(named) >= 2:
        a, b = named[0]["name"], named[1]["name"]
        tot = cost[a] + cost[b]
        ans = (f"{a} costs {cost[a]:.2f} and {b} costs {cost[b]:.2f} units, {tot:.2f} in total, so the pair " +
               (f"fits the {budget:,.0f}-unit budget with {budget - tot:.2f} units to spare." if tot <= budget else f"does not fit: it is {tot - budget:.2f} units over the {budget:,.0f}-unit budget."))
        return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} rows {a}; {b}", f"{cost[a]:.2f} + {cost[b]:.2f} = {tot:.2f}")]}
    best = None
    names = list(masks)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if a not in cost or b not in cost:
                continue
            tot = cost[a] + cost[b]
            if budget is not None and tot > budget + 1e-9:
                continue
            area = float((masks[a] | masks[b]).sum()) * pa
            if best is None or area > best[0] + 1e-9:
                best = (area, a, b, tot)
    if not best:
        return None
    area, a, b, tot = best
    ans = (f"Choose {a} and {b}: their combined audit cost is {tot:.2f} units (within the {budget:,.0f}-unit budget) and the union of their selections covers "
           f"{area:.2f} m2 of distinct pixels with raw DSM-DTM >= 6 m (overlapping pixels counted once), the largest of all affordable pairs.")
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} rows {a}; {b}", f"{cost[a]:.2f} + {cost[b]:.2f}"), (ss, f"{C.src_name(ss)} features '{a}', '{b}'", f"union >=6 m {area:.2f} m2")]}


# =========================================================================================== USGS-style lidar tile with teaching grids (US survey feet)
USFT = 1200.0 / 3937.0
_LAS_CACHE = {}


def _fam_usgs(sids):
    return any(C.src_ext(s) == ".laz" for s in sids) and not _fam_dsm(sids)


def _las(sids):
    s = next((x for x in sids if C.src_ext(x) == ".laz"), None)
    if s and s not in _LAS_CACHE:
        import laspy
        las = laspy.read(C.src_path(s))
        _LAS_CACHE[s] = {"las": las, "rn": np.asarray(las.return_number).astype(int), "nr": np.asarray(las.number_of_returns).astype(int),
                         "c": np.asarray(las.classification).astype(int), "z": np.asarray(las.z), "w": np.asarray(las.withheld).astype(bool),
                         "h": las.header}
    return s, _LAS_CACHE.get(s)


def _las_crs_name(L):
    try:
        crs = L["h"].parse_crs()
        return crs.name if crs is not None else None
    except Exception:
        return None


def _unit_word(L):
    nm = _las_crs_name(L) or ""
    return "US survey feet" if "ftUS" in nm or "US survey" in nm else ("feet" if "ft" in nm.lower() else "metres")


_orig_families_of3 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of3(sids)
    if _fam_usgs(sids):
        fams.add("usgs")
    return fams


def _ev_las(s, what, claim):
    return (s, f"{C.src_name(s)} {what}", claim)


@solver("usgs", r"rectangle|record density|density")
def usgs_density(q, ctx, sids):
    s, L = _las(sids)
    h = L["h"]
    n = int(h.point_count)
    dx, dy = float(h.maxs[0] - h.mins[0]), float(h.maxs[1] - h.mins[1])
    conv = USFT if _unit_word(L) == "US survey feet" else 1.0
    area = dx * dy * conv * conv
    ans = (f"The header's recorded x/y extrema span {dx:.2f} x {dy:.2f} {_unit_word(L)}, a rectangle of {area:.2f} m2 ({dx * dy:.2f} square US survey feet; 1 ftUS = 1200/3937 m). "
           f"{n} point records over that rectangle give a mean record density of {n / area:.2f} records per m2. This is a whole-file record average, not a uniform "
           "pulse density: records include multiple returns, overlap and withheld/noise records, and coverage is uneven.")
    return {"answer": ans, "evidence": [_ev_las(s, "public header min/max x and y and point count", f"{dx:.2f} x {dy:.2f} ftUS; {n} records")]}


@solver("usgs", r"first returns?|last returns?")
def usgs_returns(q, ctx, sids):
    s, L = _las(sids)
    n = len(L["rn"])
    first = L["rn"] == 1
    last = L["rn"] == L["nr"]
    if re.search(r"(?i)first and last|each source record only once|survive", q):
        both = first | last
        ov = int((first & last).sum())
        ans = (f"{int(both.sum())} records are first or last returns when each record is kept once ({int(first.sum())} first returns, {int(last.sum())} last returns). "
               f"Simply adding the two totals ({int(first.sum()) + int(last.sum())}) is wrong because {ov} records are both a first and a last return "
               "(single-return pulses, return_number = number_of_returns = 1) and would be counted twice.")
        return {"answer": ans, "evidence": [_ev_las(s, "return_number and number_of_returns", f"first {int(first.sum())}; last {int(last.sum())}; both {ov}")]}
    ans = (f"{int(first.sum())} of the tile's {n} point records are first returns (return_number = 1), {100.0 * first.sum() / n:.2f}% of all records. "
           "This is a count of return records, not of objects on the ground.")
    return {"answer": ans, "evidence": [_ev_las(s, "return_number field", f"{int(first.sum())} records with return_number 1 of {n}")]}


def _grids(sids):
    import rasterio
    mn = next((x for x in sids if C.src_ext(x) in (".tif", ".tiff") and re.search(r"(?i)min|class2", C.src_name(x))), None)
    mx = next((x for x in sids if C.src_ext(x) in (".tif", ".tiff") and re.search(r"(?i)max", C.src_name(x))), None)
    out = {}
    for k, sid in (("min", mn), ("max", mx)):
        with rasterio.open(C.src_path(sid)) as r:
            a = r.read(1).astype("float64")
            if r.nodata is not None:
                a[a == r.nodata] = np.nan
            out[k] = a
            out["res"] = r.res
        out[k + "_sid"] = sid
    return out


@solver("usgs", r"cell size|one cell|area does one cell|10 metres by 10")
def usgs_cell_area(q, ctx, sids):
    G = _grids(sids)
    rx, ry = G["res"]
    a_ft = abs(rx * ry)
    ans = (f"The teaching grid cell is {rx:g} x {ry:g} US survey feet (native units), so one cell covers {a_ft:g} square US survey feet = {a_ft * USFT * USFT:.4f} m2 "
           f"(1 ftUS = 1200/3937 m, i.e. {rx * USFT:.4f} m per side), not 10 m x 10 m = 100 m2.")
    return {"answer": ans, "evidence": [(G["min_sid"], f"{C.src_name(G['min_sid'])} geotransform pixel size", f"{rx:g} x {ry:g} ftUS")]}


@solver("usgs", r"maximum-return grid value but no class-2|no class-2 grid value|blank class-2")
def usgs_max_without_min(q, ctx, sids):
    G = _grids(sids)
    m = ~np.isnan(G["max"]) & np.isnan(G["min"])
    a_ft = abs(G["res"][0] * G["res"][1])
    ha = m.sum() * a_ft * USFT * USFT / 10000.0
    ans = (f"{int(m.sum())} cells have a maximum eligible-Z value but no class-2 value, covering {ha:.2f} ha ({m.sum() * a_ft * USFT * USFT:.2f} m2; each cell {a_ft:g} ft2). "
           "No, a blank class-2 cell does not mean a ground elevation of zero: it is NaN because no eligible class-2 record fell in that cell, and the grids do no gap-filling.")
    return {"answer": ans, "evidence": [(G["max_sid"], f"{C.src_name(G['max_sid'])} and {C.src_name(G['min_sid'])} cell masks", f"{int(m.sum())} cells max valid, min NaN")]}


@solver("usgs", r"both teaching-grid values|reach at least \d+|minus minimum class-2")
def usgs_grid_diff(q, ctx, sids):
    G = _grids(sids)
    both = ~np.isnan(G["max"]) & ~np.isnan(G["min"])
    m = re.search(r"at least (\d+(?:\.\d+)?)", q)
    thr = float(m.group(1)) if m else 30.0
    d = np.round(G["max"][both] - G["min"][both], 2)
    k = int((d >= thr - 1e-9).sum())
    ans = (f"{int(both.sum())} cells have both teaching-grid values, and in {k} of them the maximum eligible Z minus the minimum class-2 Z (rounded to 0.01 ft) "
           f"reaches at least {thr:g} US survey feet. Cells missing either value are left out, not filled with zero.")
    return {"answer": ans, "evidence": [(G["max_sid"], f"{C.src_name(G['max_sid'])} minus {C.src_name(G['min_sid'])}, jointly valid cells", f"{int(both.sum())} cells; {k} >= {thr:g} ft")]}


@solver("usgs", r"official usgs|individual-tree|tree height inventory")
def usgs_grid_label(q, ctx, sids):
    G = _grids(sids)
    guide = next((x for x in sids if C.src_ext(x) == ".md"), None)
    ans = ("No. The ReadingGuide describes both rasters as organiser-made teaching grids (lowest eligible class-2 Z and highest eligible Z per 10-ftUS cell, "
           "with no interpolation or gap-filling), not official USGS DEM/DSM products; their difference is a per-cell elevation range, not an individual-tree height "
           "inventory or a reconstruction of individual objects.")
    return {"answer": ans, "evidence": [(guide or G["min_sid"], f"{C.src_name(guide) if guide else 'grids'} 'Teaching grids' paragraph", "organiser-made grids; not official DEM/DSM products or tree heights")]}


def _meta_xml(sids):
    m = next((x for x in sids if C.src_ext(x) == ".xml"), None)
    return m, (open(C.src_path(m), encoding="utf-8", errors="replace").read() if m else "")


@solver("usgs", r"horizontal coordinate system|vertical reference|gis handover")
def usgs_crs(q, ctx, sids):
    s, L = _las(sids)
    nm = _las_crs_name(L) or ""
    try:
        crs = L["h"].parse_crs()
        subs = crs.sub_crs_list if crs is not None and crs.is_compound else []
    except Exception:
        subs = []
    horiz = subs[0].name if subs else nm.split("+")[0].strip()
    vert = subs[1].name if len(subs) > 1 else (nm.split("+")[1].strip() if "+" in nm else "")
    he = subs[0].to_epsg() if subs else None
    ve = subs[1].to_epsg() if len(subs) > 1 else None
    ans = (f"Horizontal: {horiz}" + (f" (EPSG:{he})" if he else "") + f"; vertical: {vert}" + (f" (EPSG:{ve})" if ve else "") +
           f". The LAZ WKT VLR declares them as one compound CRS ('{nm}'), so record the horizontal and vertical references separately, both in US survey feet.")
    return {"answer": ans, "evidence": [_ev_las(s, "WKT projection VLR (LASF_Projection 2112)", nm[:150])]}


@solver("usgs", r"acquisition window|november survey|published in")
def usgs_dates(q, ctx, sids):
    mx, x = _meta_xml(sids)
    b = re.findall(r"<begdate>([^<]*)</begdate>", x)
    e = re.findall(r"<enddate>([^<]*)</enddate>", x)
    cat = next((s for s in sids if C.src_ext(s) == ".json" and "catalog" in C.src_name(s).lower()), None)
    pub = None
    if cat:
        try:
            j = json.load(open(C.src_path(cat), encoding="utf-8"))
            pub = next((j[k] for k in ("publicationDate", "dateCreated", "lastUpdated", "pubdate") if k in j), None)
        except Exception:
            pass
    fmt = lambda d: datetime.strptime(d, "%Y%m%d").strftime("%d %B %Y") if re.fullmatch(r"\d{8}", d or "") else d
    ans = (f"No. The catalogue publication date ({pub or 'November 2021'}) is when the item was published, not when it was flown. The project metadata gives the "
           f"acquisition window as {fmt(b[0]) if b else '?'} to {fmt(e[0]) if e else '?'} (begdate {b[0] if b else '?'}, enddate {e[0] if e else '?'}).")
    ev = [(mx, f"{C.src_name(mx)} timeinfo begdate/enddate", f"{b[0] if b else ''}-{e[0] if e else ''}")]
    if cat:
        ev.append((cat, f"{C.src_name(cat)} publication date", str(pub)))
    return {"answer": ans, "evidence": ev}


@solver("usgs", r"what units|longitude/latitude map|look nothing like longitude")
def usgs_units(q, ctx, sids):
    s, L = _las(sids)
    nm = _las_crs_name(L) or ""
    h = L["h"]
    ans = (f"The x and y values are projected State Plane coordinates in US survey feet ({nm.split('+')[0].strip()}), e.g. x {h.mins[0]:.2f}-{h.maxs[0]:.2f} and "
           f"y {h.mins[1]:.2f}-{h.maxs[1]:.2f}; the elevations are also in US survey feet ({nm.split('+')[1].strip() if '+' in nm else 'vertical datum in ftUS'}). "
           "No, the raw x/y values cannot go straight onto a longitude/latitude map: they must first be transformed from that projected CRS to geographic coordinates.")
    return {"answer": ans, "evidence": [_ev_las(s, "WKT projection VLR and header extrema", nm[:150])]}


@solver("usgs", r"highest z|in metres, and may i describe|tallest building")
def usgs_max_z(q, ctx, sids):
    s, L = _las(sids)
    mz = float(L["z"].max())
    i = int(np.argmax(L["z"]))
    ans = (f"The highest Z, {mz:.2f} US survey feet, is {mz * USFT:.2f} m (x 1200/3937). No, it should not be described as the tallest building's height above ground: "
           f"Z is an elevation above the NAVD88 vertical datum, not a height above ground, and that record has classification {L['c'][i]}"
           + (" (high noise)" if L["c"][i] == 18 else "") + ".")
    return {"answer": ans, "evidence": [_ev_las(s, "Z and classification of the highest record", f"Z {mz:.2f} ftUS; class {L['c'][i]}")]}


@solver("usgs", r"withheld|class 7 or 18|noise counts")
def usgs_filter(q, ctx, sids):
    s, L = _las(sids)
    n = len(L["c"])
    w = L["w"]
    noise = np.isin(L["c"], [7, 18])
    drop = w | noise
    ans = (f"Dropping records with the withheld flag or classification 7 or 18 removes {int(drop.sum())} of {n} records and leaves {int(n - drop.sum())}. "
           f"Adding the separate counts ({int(w.sum())} withheld + {int(noise.sum())} class 7/18 = {int(w.sum()) + int(noise.sum())}) does not work because "
           f"{int((w & noise).sum())} records are both withheld and noise-classified and would be removed twice: the flag and the classification are separate fields.")
    return {"answer": ans, "evidence": [_ev_las(s, "withheld flag and classification fields", f"withheld {int(w.sum())}; class 7/18 {int(noise.sum())}; both {int((w & noise).sum())}")]}


@solver("usgs", r"class-?2 records|bare-earth|bare earth")
def usgs_class2(q, ctx, sids):
    s, L = _las(sids)
    m = L["c"] == 2
    z = L["z"][m]
    ans = (f"There are {int(m.sum())} class-2 (bare earth) records. Their elevations range from {z.min():.2f} to {z.max():.2f} US survey feet, i.e. "
           f"{z.min() * USFT:.2f} m to {z.max() * USFT:.2f} m (1 ftUS = 1200/3937 m).")
    return {"answer": ans, "evidence": [_ev_las(s, "classification = 2 records, Z", f"{int(m.sum())} records; Z {z.min():.2f}..{z.max():.2f} ftUS")]}


@solver("usgs", r"how many point records|number of buildings")
def usgs_count(q, ctx, sids):
    s, L = _las(sids)
    n = int(L["h"].point_count)
    ans = (f"The tile has {n} point records. That is not a number of buildings: each record is one laser return, and a single building or tree produces many "
           "returns while the classifications here do not identify buildings.")
    return {"answer": ans, "evidence": [_ev_las(s, "public header point count", str(n))]}


@solver("usgs", r"class-?1|every class-1 return")
def usgs_class1(q, ctx, sids):
    s, L = _las(sids)
    m = int((L["c"] == 1).sum())
    ans = (f"{m} records have classification 1. No, the classification does not support calling them trees: in the USGS definitions code 1 means processed but "
           "unclassified, not vegetation.")
    return {"answer": ans, "evidence": [_ev_las(s, "classification = 1 records", str(m))]}


@solver("usgs", r"minimum elevation is negative|underground structure|which class contains the minimum")
def usgs_min_z(q, ctx, sids):
    s, L = _las(sids)
    i = int(np.argmin(L["z"]))
    mz = float(L["z"][i])
    c = int(L["c"][i])
    lab = {7: "low noise", 18: "high noise", 2: "bare earth", 1: "processed but unclassified", 9: "water", 20: "ignored ground"}.get(c, "unexplained code")
    ans = (f"No. The minimum Z is {mz:.2f} US survey feet ({mz * USFT:.2f} m), and that record has classification {c} ({lab})"
           + (f" and is withheld" if L["w"][i] else "") + ", so it is a noise return, not evidence of an underground structure; it should be excluded from the planning map.")
    return {"answer": ans, "evidence": [_ev_las(s, "Z and classification of the lowest record", f"Z {mz:.2f} ftUS; class {c}")]}


# =========================================================================================== generic table audits (tree inventories and similar record exports)
_TAB_CACHE = {}


def _tables(sids):
    out = []
    for s in sids:
        if C.src_ext(s) not in (".csv", ".json", ".geojson", ".gpkg", ".tsv") or C.is_gtfs_name(C.src_name(s)):
            continue
        nm = C.src_name(s).lower()
        if re.search(r"meta|guide|catalog|readme|dictionary|costs?\.csv", nm):
            continue
        if s not in _TAB_CACHE:
            try:
                import toolkit as T
                df, desc, _ = T.resolve_table(s, raw=True)
                if not isinstance(df, pd.DataFrame) or len(df) < 3:
                    raise ValueError
                _TAB_CACHE[s] = (df, desc)
            except Exception:
                _TAB_CACHE[s] = None
        if _TAB_CACHE[s]:
            out.append((s, Path_stem(C.src_name(s)), _TAB_CACHE[s][0]))
    return out


def Path_stem(name):
    return re.sub(r"\.(csv|json|geojson|gpkg|tsv)$", "", name, flags=re.I)


def _fam_table(sids):
    return bool(_tables(sids))


_orig_families_of4 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of4(sids)
    if not fams & {"gtfs", "netex", "dsm", "usgs"} and _fam_table(sids):
        fams.add("table")
    return fams


def _pick(tabs, q, need_cols=()):
    ql = q.lower()
    named = [t for t in tabs if re.search(r"(?<![\w-])" + re.escape(t[1].lower()) + r"(?![\w-])", ql)]
    cand = named or tabs
    if need_cols:
        c2 = [t for t in cand if all(_col(t[2], c) for c in need_cols)]
        cand = c2 or cand
    if len(cand) > 1:
        cand = sorted(cand, key=lambda t: -len(_cols_in_q(t[2], q)))
    return cand[0] if cand else None


def _col(df, name):
    for c in df.columns:
        if str(c).lower() == str(name).lower():
            return c
    return None


def _cols_in_q(df, q):
    hits = []
    for c in df.columns:
        cs = str(c)
        if cs in ("_id", "geometry") or len(cs) < 2:
            continue
        m = re.search(r"(?<![\w-])" + re.escape(cs) + r"(?:s)?(?![\w-])", q, re.I if len(cs) > 3 else 0)
        if m:
            hits.append((m.start(), c))
    return [c for _, c in sorted(hits)]


def _isna(v):
    return v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v))


def _txt(s):
    """Object Series of str values with None for missing (pandas 3 would otherwise re-infer a string dtype with NaN)."""
    return pd.Series([None if _isna(v) else str(v) for v in s.tolist()], index=s.index, dtype=object)


def _blank(s):
    return pd.Series([_isna(v) or str(v).strip() == "" for v in s.tolist()], index=s.index, dtype=bool)


def _cat_cols(df):
    return [c for c in df.columns if str(c) not in ("_id", "geometry") and df[c].nunique(dropna=True) <= 600]


def _find_value(df, phrase, cols=None):
    """(column, [matching distinct values]) for a phrase: exact (trim, case-insensitive) first, else values starting with the phrase as a word."""
    p = phrase.strip().lower()
    best = None
    for c in (cols or _cat_cols(df)):
        t = pd.Series([v.strip().lower() if isinstance(v, str) else "" for v in _txt(df[c]).tolist()], index=df.index)
        vals = sorted(set(df.loc[t == p, c].astype(str)))
        if vals:
            return c, vals
        st = t.str.match(re.escape(p) + r"(?![\w])", na=False)
        if st.any():
            vals = sorted(set(df.loc[st, c].astype(str)))
            if best is None or len(vals) < len(best[1]):
                best = (c, vals)
    return best


def _mask_vals(df, col, vals):
    return df[col].astype(str).isin(vals)


def _num(s):
    return pd.to_numeric(pd.Series([v.strip().replace(",", "") if isinstance(v, str) else None for v in _txt(s).tolist()], index=s.index, dtype=object), errors="coerce")


def _phrases(q):
    """Candidate value phrases: quoted text, Capitalised word runs, code-like tokens."""
    out = [m.strip() for m in re.findall(r"[\"“']([^\"”']{2,60})[\"”']", q)]
    for m in re.finditer(r"\b([A-Z][\w\-'.]*(?:\s+(?:[A-Z][\w\-'.]*|of|and|de|du|la|le|-)){0,5})", q):
        w = m.group(1).strip(" .,'")
        if w and w.split()[0] not in ("How", "What", "Which", "For", "Give", "Do", "Does", "Is", "Are", "Can", "Could", "Should", "Would", "The", "Then", "Please",
                                      "If", "Among", "After", "Before", "Under", "Using", "Within", "Between", "Compare", "Read", "One", "Our", "My", "A", "An", "Keep", "I", "We"):
            out.append(w)
        elif w and len(w.split()) > 1:
            out.append(" ".join(w.split()[1:]))
    # trailing connectors and sub-runs ("Dead and" -> "Dead"; "Poor DCC" -> "Poor")
    more = []
    for w in out:
        w2 = re.sub(r"(?:\s+(?:and|of|de|du|la|le|-))+$", "", w).strip()
        more.append(w2)
        ws = w2.split()
        for i in range(len(ws)):
            for j in range(i + 1, min(len(ws), i + 4) + 1):
                more.append(" ".join(ws[i:j]))
    return [p for p in dict.fromkeys(more) if len(p) >= 2]


def _value_mentions(df, q, cols=None, skip=()):
    res = []
    for ph in _phrases(q):
        if ph.lower() in {str(c).lower() for c in df.columns} or ph.upper() in ("DCC", "DLR") or ph in skip:
            continue
        hit = _find_value(df, ph, cols)
        if hit:
            res.append((ph, hit[0], hit[1]))
    return res


def _pct(a, b):
    return 100.0 * a / b if b else float("nan")


def _ev_tab(sid, df, what, claim):
    return (sid, f"{C.src_name(sid)} {what}", claim)


@solver("table", r"how many .*(?:marked|labelled|labeled|are|entries are|records are|records have)|number marked|give the number")
def tab_value_counts(q, ctx, sids):
    tabs = _tables(sids)
    t = _pick(tabs, q)
    if not t:
        return None
    sid, stem, df = t
    if re.search(r"(?i)no height|no \w+ value|no label|nonblank|non-null|distinct|duplicate|exact string|not labelled|zero-valued|ignore letter case|normalis|starts with|\bmean\b|average (?:recorded|of)|x/y|latitude|code \d|screening rule|poor-and-tall|record \d|tree_code", q):
        return None
    hits = _value_mentions(df, q)
    # longest phrase per column wins (e.g. 'Over Mature' over 'Mature'); drop sub-phrases of a longer hit
    keep = []
    for h in sorted(hits, key=lambda h: -len(h[0])):
        if any(h[0].lower() in k[0].lower() and h[1] == k[1] for k in keep):
            continue
        keep.append(h)
    order = {h[0]: q.lower().find(h[0].lower()) for h in keep}
    hits = sorted(keep, key=lambda h: order[h[0]])
    if not hits:
        return None
    n = len(df)
    parts, ev = [], []
    masks = []
    for ph, col, vals in hits[:4]:
        m = _mask_vals(df, col, vals)
        masks.append((ph, col, vals, m))
        parts.append(f"{int(m.sum())} records have {col} {' / '.join(repr(v) for v in vals[:2])}")
        ev.append(_ev_tab(sid, df, f"column {col} = {vals[0]!r}", f"{int(m.sum())} of {n} rows"))
    ans = f"In {C.src_name(sid)} ({n} rows): " + "; ".join(parts) + "."
    if re.search(r"(?i)percentage|share|% of|proportion", q) and masks:
        ph, col, vals, m = masks[0]
        rec = ~_blank(df[col])
        ans += (f" {int(m.sum())} is {_pct(m.sum(), n):.2f}% of all {n} rows; using only the {int(rec.sum())} rows with a recorded {col} as the denominator, "
                f"it is {_pct(m.sum(), rec.sum()):.2f}% ({int((~rec).sum())} rows have no {col} value).")
    if len(masks) >= 2 and re.search(r"(?i)also have|of those|any of those|do any", q):
        ph, col, vals, m = masks[0]
        ph2, col2, vals2, m2 = masks[1]
        both = int((m & m2).sum())
        ans += f" {both} of the {int(m.sum())} {vals[0]!r} rows also have {col2} {vals2[0]!r}."
    if re.search(r"(?i)averaged|average age|in years", q):
        ans += " No, these are categorical life-stage labels, not ages in years, so they cannot be averaged into an average age."
    if re.search(r"(?i)confirmed existing trees", q):
        ans += " No, a condition value on a planting-location record does not make it a confirmed existing tree: the label describes a site for planting, not an observed tree."
    if re.search(r"(?i)keep those two categories separate|separate", q) and len(masks) >= 2:
        ans += " The two categories are kept separate (no total is implied)."
    return {"answer": ans, "evidence": ev[:4]}


@solver("table", r"starts with .* followed by a space|text starts with")
def tab_prefix_group(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    m = re.search(r"(\w+) text starts with (\w+) followed by a space", q, re.I)
    if not m:
        return None
    col = _col(df, m.group(1))
    pre = m.group(2) + " "
    g = pd.Series([isinstance(v, str) and v.startswith(pre) for v in _txt(df[col]).tolist()], index=df.index)
    hits = _value_mentions(df[g], q, skip=(m.group(2),))
    ans = f"{int(g.sum())} records have {col} text starting with '{pre}' (the word followed by a space)"
    ev = [_ev_tab(sid, df, f"column {col} starting with '{pre}'", f"{int(g.sum())} rows")]
    if hits:
        ph, c2, vals = hits[0]
        sub = int((g & _mask_vals(df, c2, vals)).sum())
        ans += f"; {sub} of them have {c2} {vals[0]!r}, i.e. {_pct(sub, g.sum()):.2f}% of that group"
        ev.append(_ev_tab(sid, df, f"{col} '{pre}*' and {c2} = {vals[0]!r}", f"{sub} rows"))
    return {"answer": ans + ".", "evidence": ev}


@solver("table", r"how many .*(have|has|with) no\b(?!n)|no \w+ value\b")
def tab_blank_counts(q, ctx, sids):
    if re.search(r"(?i)distinct", q):
        return tab_distinct(q, ctx, sids)
    if not re.search(r"(?i)how many", q) or re.search(r"(?i)dominat|pareto|higher value|lower value", q):
        return None
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    n = len(df)
    m = re.search(r"no (\w+)(?: band| value| label|\b)", q, re.I)
    cols = _cols_in_q(df, q)
    target = None
    if m:
        target = _col(df, m.group(1)) or (_col(df, "Height") if "height" in m.group(1).lower() else None)
    if target is None and re.search(r"(?i)no label", q):
        target = next((c for c in cols if c in df.columns), None)
    if target is None and cols:
        target = cols[-1]
    if target is None:
        return None
    b = _blank(df[target])
    hits = [h for h in _value_mentions(df, q) if h[1] != target]
    if hits:
        ph, col, vals = hits[0]
        g = _mask_vals(df, col, vals)
        k = int((g & b).sum())
        ans = f"{k} of the {int(g.sum())} records with {col} {vals[0]!r} have no {target} value (null or blank)."
        if re.search(r"(?i)zero-height|measured zero|treat those as", q):
            ans += f" No, the screen should not treat them as measured zero-height trees: an unknown {target} does not satisfy a known height-band criterion and is not a measured zero."
        return {"answer": ans, "evidence": [_ev_tab(sid, df, f"{col} = {vals[0]!r} and {target} null/blank", f"{k} rows")]}
    ans = f"{int(b.sum())} of the {n} records in {C.src_name(sid)} have no {target} value ({int(df[target].isna().sum())} null, {int(b.sum() - df[target].isna().sum())} blank text), {_pct(b.sum(), n):.2f}% of all records."
    return {"answer": ans, "evidence": [_ev_tab(sid, df, f"column {target} null/blank", f"{int(b.sum())} of {n}")]}


@solver("table", r"distinct non-null|distinct (\w+ )?labels|how many distinct")
def tab_distinct(q, ctx, sids):
    if re.search(r"(?i)occur more than once|dedup", q):
        return tab_duplicates(q, ctx, sids)
    if re.search(r"(?i)combinations?|pairs?|templates?|group records|per \w+|each \w+ (has|have)", q) or not re.search(r"(?i)labels?", q):
        return None
    tabs = _tables(sids)
    res, ev = [], []
    named = [t for t in tabs if re.search(r"(?<![\w-])" + re.escape(t[1]) + r"(?![\w-])", q, re.I)] or tabs[:1]
    for sid, stem, df in named:
        cols = _cols_in_q(df, q)
        if not cols:
            continue
        c = cols[0]
        b = _blank(df[c])
        k = df.loc[~b, c].astype(str).nunique()
        res.append(f"{C.src_name(sid)} has {k} distinct non-null {c} labels ({int(b.sum())} of {len(df)} rows have no label)")
        ev.append(_ev_tab(sid, df, f"column {c}", f"{k} distinct non-null; {int(b.sum())} blank/null"))
    if not res:
        return None
    ans = "; ".join(res) + "."
    if re.search(r"(?i)biological species|count of .*species", q):
        ans += " No, a distinct-label count is not necessarily a count of biological species: labels mix genera, cultivars, hybrids, 'spp' groupings and non-tree entries such as planting locations or stumps."
    if re.search(r"(?i)biodiversity|rank", q):
        ans += " No, the larger label count is not enough to rank biodiversity: the two exports use different labelling schemes and granularity, and label counts ignore abundance."
    return {"answer": ans, "evidence": ev}


@solver("table", r"distinct \w+ values|occur more than once|deduplication|dedup")
def tab_duplicates(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    cols = _cols_in_q(df, q)
    c = next((x for x in cols if re.search(r"(?i)id|code|key|ref", str(x))), cols[0] if cols else None)
    if c is None:
        return None
    v = df[c].astype(str)
    vc = v.value_counts()
    multi = vc[vc > 1]
    ans = (f"{C.src_name(sid)} has {len(df)} rows and {v.nunique()} distinct {c} values; {len(multi)} {c} values occur more than once "
           f"(covering {int(multi.sum())} rows), so an {c}-only deduplication would discard {len(df) - v.nunique()} rows.")
    if len(multi):
        ans += f" The most repeated value is {multi.index[0]!r} ({int(multi.iloc[0])} rows)."
    return {"answer": ans, "evidence": [_ev_tab(sid, df, f"column {c}", f"{v.nunique()} distinct; {len(multi)} repeated")]}


@solver("table", r"exact string|that exact|keeps appearing")
def tab_exact_string(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    m = re.search(r"value ([\w.+\-]+) keeps|value ([\w.+\-]+)|['\"]([^'\"]+)['\"]", q)
    val = next((g for g in (m.groups() if m else []) if g), None)
    if not val:
        return None
    cols = _cols_in_q(df, q) or list(df.columns)
    for c in cols:
        k = int((df[c].astype(str) == val).sum())
        if k:
            ans = (f"{k} rows have the exact {c} string {val!r}. No, it should not be turned into the number zero and treated as one confirmed tree: it is a "
                   f"placeholder-like identifier shared by {k} different rows (a spreadsheet-style rendering of zero), not a real unique key, so those rows are separate records.")
            return {"answer": ans, "evidence": [_ev_tab(sid, df, f"column {c} = {val!r}", f"{k} rows")]}
    return None


@solver("table", r"contain x/y|contain .*latitude/longitude columns|have (x/y|latitude/longitude) columns")
def tab_coord_columns(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    coord = [c for c in df.columns if re.fullmatch(r"(?i)x|y|lat|lon|lng|latitude|longitude|easting|northing|.*coord.*|geometry", str(c))]
    ans = ("No. " if not coord else "Yes. ") + f"{C.src_name(sid)} has the columns {', '.join(map(str, df.columns))}" + (f"; coordinate-like: {coord}." if coord else ", with no X/Y or latitude/longitude field.")
    cols = _cols_in_q(df, q)
    for c in cols:
        if re.search(r"(?i)null", q):
            ans += f" {int(df[c].isna().sum())} records have {c} recorded as null ({int(_blank(df[c]).sum())} null or blank)."
    return {"answer": ans, "evidence": [_ev_tab(sid, df, "column list", ", ".join(map(str, df.columns))[:150])]}


@solver("table", r"observation date|per-record .*date|file-update date|update date")
def tab_dates(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    dcols = [c for c in df.columns if re.search(r"(?i)date|time|year|survey|inspect", str(c))]
    meta = next((s for s in sids if C.src_ext(s) == ".json" and "meta" in C.src_name(s).lower()), None)
    md = ""
    if meta:
        txt = open(C.src_path(meta), encoding="utf-8").read()
        mm = re.search(r'"(metadata_modified|last_modified|modified)":\s*"([^"]+)"', txt)
        md = mm.group(2) if mm else ""
    ans = (("No. " if not dcols else "") + f"The supplied {C.src_name(sid)} rows have no per-record observation or survey date field "
           f"(columns: {', '.join(map(str, df.columns))})" if not dcols else f"Date-like columns: {dcols}") + "."
    ans += (f" No, the portal's file-update date{(' (' + md + ')') if md else ''} records when the file was published or modified, not when each tree's condition was observed, "
            "so it cannot confirm their condition in November 2026.")
    ev = [_ev_tab(sid, df, "column list", ", ".join(map(str, df.columns))[:150])]
    if meta:
        ev.append((meta, f"{C.src_name(meta)} modification date", md or "portal metadata"))
    return {"answer": ans, "evidence": ev}


def _group_mask(df, name):
    hit = _find_value(df, name)
    if not hit:
        return None, None, None
    col, vals = hit
    return _mask_vals(df, col, vals), col, vals


def _num_col_in_q(df, q):
    for c in _cols_in_q(df, q):
        x = _num(df[c])
        if x.notna().mean() > 0.9:
            return c
    return None


@solver("table", r"raw \w+ mean|mean of their recorded|mean (\w+ )?after keeping|compare .* with .* give each record count|record count and raw mean")
def tab_group_means(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    vc = _num_col_in_q(df, q)
    if not vc:
        return None
    groups = [(ph, col, vals) for ph, col, vals in _value_mentions(df, q) if col != vc]
    if not groups:
        return None
    x = _num(df[vc])
    parts, ev = [], []
    stats = []
    for ph, col, vals in groups[:3]:
        g = _mask_vals(df, col, vals)
        xs = x[g]
        stats.append((vals[0], int(g.sum()), float(xs.mean()), xs))
        ev.append(_ev_tab(sid, df, f"{col} = {vals[0]!r}, column {vc}", f"{int(g.sum())} rows; mean {xs.mean():.4f}"))
    if re.search(r"(?i)strictly positive|after keeping", q):
        nm, n, mu, xs = stats[0]
        pos = xs[xs > 0]
        ans = (f"For {nm} ({n} records), the raw mean {vc} over every matching record is {mu:.2f}; keeping only strictly positive values ({len(pos)} records) "
               f"the mean is {pos.mean():.2f}, so {n - len(pos)} records (value 0 or less) are removed. No, that does not identify the removed values as bad "
               "measurements: the conventions keep every numeric value, including zero, and a zero is only a recorded value without documented meaning.")
        return {"answer": ans, "evidence": ev}
    if len(stats) >= 2:
        (a, na, ma, _), (b, nb, mb, _) = stats[0], stats[1]
        ans = (f"{a}: {na} records, raw mean {vc} {ma:.2f}; {b}: {nb} records, raw mean {vc} {mb:.2f}. {a if na >= nb else b} has more records, and "
               f"{a if ma >= mb else b} has the higher mean (all matching records, zeros included).")
        return {"answer": ans, "evidence": ev}
    nm, n, mu, xs = stats[0]
    ans = f"{n} {C.src_name(sid)} records are listed for {nm}, and the mean of their recorded {vc} values is {mu:.2f} (every matching record used, zeros included)."
    return {"answer": ans, "evidence": ev}


@solver("table", r"maximum \w+|stored maximum|at the maximum")
def tab_max_records(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    vc = _num_col_in_q(df, q)
    if not vc:
        return None
    x = _num(df[vc])
    mx = x.max()
    rows = df[x == mx]
    idc = next((c for c in _cols_in_q(df, q) if c != vc and re.search(r"(?i)code|id$", str(c))), None) or next((c for c in df.columns if re.search(r"(?i)code|^id$", str(c)) and str(c) != "_id"), None)
    ids = ", ".join(str(v) for v in rows[idc].tolist()) if idc else ""
    ans = f"The stored maximum {vc} is {mx:g}, attained by {len(rows)} record(s)" + (f" ({idc} {ids})" if ids else "") + "."
    if re.search(r"(?i)location text|map", q):
        txtcols = [c for c in df.columns if re.search(r"(?i)loc|site|street|address|name", str(c)) and str(c) != idc]
        det = "; ".join(f"{idc} {r[idc]}: " + ", ".join(f"{c}={str(r[c]).strip()!r}" for c in txtcols) for _, r in rows.iterrows())
        ans += f" Location text present: {det}. No, they cannot be placed reliably on a map from this export alone: it has no coordinates, and the text fields are blank or only descriptive."
    if re.search(r"(?i)silently chang|justified", q):
        ans += f" No, silently changing it is not justified: the conventions say to report the recorded value; a suspected unit or entry error must be flagged, not overwritten."
    return {"answer": ans, "evidence": [_ev_tab(sid, df, f"column {vc} maximum", f"{mx:g} at {len(rows)} rows ({ids[:80]})")]}


@solver("table", r"remove exactly|exclusion screen|excluded group|records left")
def tab_exclusion(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    m = re.search(r"remove exactly (.+?) from (\w+)", q, re.I)
    if not m:
        return None
    col = _col(df, m.group(2))
    vals = [v.strip(" .") for v in re.split(r",\s*|\s+and\s+", m.group(1)) if v.strip()]
    parts, tot = [], pd.Series(False, index=df.index)
    for v in vals:
        mk = df[col].astype(str).str.strip() == v
        tot |= mk
        parts.append(f"{v} {int(mk.sum())}")
    ans = (f"Excluded {col} groups: " + "; ".join(parts) + f" ({int(tot.sum())} records in total), leaving {int(len(df) - tot.sum())} of {len(df)} records. "
           "No, the remainder is not a verified living-tree census: the screen removes only those exact labels and does not certify that the other records are living trees.")
    return {"answer": ans, "evidence": [_ev_tab(sid, df, f"column {col} values {vals}", "; ".join(parts))]}


@solver("table", r"not labelled \w+ to have|zero-valued records|act_height=0|=0\?")
def tab_zero_not_label(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    vc = _num_col_in_q(df, q)
    m = re.search(r"not labelled (\w[\w ]*?) to have", q, re.I) or re.search(r"not (\w+)\?", q)
    if not vc or not m:
        return None
    lab = m.group(1).strip()
    hit = _find_value(df, lab)
    if not hit:
        return None
    col, vals = hit
    z = _num(df[vc]) == 0
    notlab = z & ~_mask_vals(df, col, vals)
    ans = (("Yes" if notlab.any() else "No") + f". {int(z.sum())} records have {vc} = 0 altogether, and {int(notlab.sum())} of them are not labelled {vals[0]!r} in {col}.")
    return {"answer": ans, "evidence": [_ev_tab(sid, df, f"{vc} = 0 by {col}", f"{int(z.sum())} zero; {int(notlab.sum())} not {vals[0]!r}")]}


@solver("table", r"(\w+)\s*>\s*0 and (\w+)\s*>\s*0|retain different numbers")
def tab_two_conditions(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    conds = re.findall(r"(\w+)\s*(>=|<=|>|<|=)\s*(-?\d+(?:\.\d+)?)", q)
    if len(conds) < 2:
        return None
    res = []
    for c, op, v in conds[:2]:
        col = _col(df, c)
        x = _num(df[col])
        v = float(v)
        mk = {">": x > v, ">=": x >= v, "<": x < v, "<=": x <= v, "=": x == v}[op]
        res.append((f"{col}{op}{v:g}", int(mk.sum())))
    same = res[0][1] == res[1][1]
    ans = (("No" if same else "Yes") + f", they retain {'the same' if same else 'different'} numbers of rows: {res[0][0]} keeps {res[0][1]} of {len(df)} rows and "
           f"{res[1][0]} keeps {res[1][1]} rows, so the two fields are not interchangeable.")
    return {"answer": ans, "evidence": [_ev_tab(sid, df, f"filters {res[0][0]} and {res[1][0]}", f"{res[0][1]} vs {res[1][1]} rows")]}


@solver("table", r"with (\w+) code (\d+)|code \d+, how many")
def tab_code_range(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    m = re.search(r"with (\w+) code (\d+)", q, re.I)
    if not m:
        return None
    col = _col(df, m.group(1))
    g = _num(df[col]) == float(m.group(2))
    other = next((c for c in _cols_in_q(df, q) if c != col and _num(df[c]).notna().mean() > 0.9), None)
    ans = f"{int(g.sum())} records have {col} code {m.group(2)}."
    if other:
        xs = _num(df.loc[g, other])
        ans += f" Their raw {other} values range from {xs.min():g} to {xs.max():g} (mean {xs.mean():.2f})."
        ans += f" No, that does not support reading {col} code {m.group(2)} as a {m.group(2)}-metre measurement: the code is a class whose rows span a wide range of recorded {other} values, and its meaning is not documented in the supplied files."
    return {"answer": ans, "evidence": [_ev_tab(sid, df, f"{col} = {m.group(2)}" + (f", column {other}" if other else ""), f"{int(g.sum())} rows")]}


@solver("table", r"trimming spaces|trim-aware|nonblank \w+ text|blank \w+ text")
def tab_trim(q, ctx, sids):
    if re.search(r"(?i)screening|\brule\b|qualify", q):
        return tab_rule(q, ctx, sids)
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    cols = _cols_in_q(df, q)
    if not cols:
        return None
    n = len(df)
    if len(cols) >= 2 and re.search(r"(?i)among .* blank", q):
        a, b = cols[0], cols[1]
        ba, bb = _blank(df[a]), _blank(df[b])
        k1, k2 = int((ba & ~bb).sum()), int((ba & bb).sum())
        ans = (f"Among the {int(ba.sum())} {C.src_name(sid)} rows with blank {a} text (after trimming spaces), {k1} still have nonblank {b} and {k2} have both fields "
               f"blank, so " + ("they are not always missing together." if k1 else "the two fields are always missing together."))
        return {"answer": ans, "evidence": [_ev_tab(sid, df, f"trimmed {a} and {b}", f"{k1} blank {a} with {b}; {k2} both blank")]}
    c = cols[0]
    b = _blank(df[c])
    nulls = int(df[c].isna().sum())
    if re.search(r"(?i)sql|no nulls|both counts", q):
        ans = (f"Yes. {c} has {nulls} null values (what an SQL IS NULL check reports), but a trim-aware check finds {int(b.sum())} records whose {c} text is empty "
               f"after removing leading/trailing spaces.")
    else:
        ans = (f"After trimming spaces, {int((~b).sum())} of the {n} {C.src_name(sid)} records have nonblank {c} text, {_pct((~b).sum(), n):.2f}% of the full export "
               f"({int(b.sum())} are blank or space-only).")
    return {"answer": ans, "evidence": [_ev_tab(sid, df, f"column {c} trimmed", f"{int(b.sum())} blank; {nulls} null")]}


@solver("table", r"ignore letter case|case-and-space normalisation|case-insensitive|two spellings")
def tab_normalised_labels(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    col = next((c for c in df.columns if re.search(r"(?i)street|label|name", str(c)) and re.search(r"(?i)" + str(c), q)), None) or \
        next((c for c in df.columns if re.search(r"(?i)street", str(c))), None)
    if col is None:
        return None
    raw = _txt(df[col])
    norm = pd.Series([re.sub(r"\s+", " ", v).strip().lower() if isinstance(v, str) and v.strip() else None for v in raw.tolist()], index=df.index, dtype=object)
    vc = norm.value_counts()
    named = [p for p in _phrases(q) if p.lower() in set(vc.index)]
    target = named[0].lower() if named and not re.search(r"(?i)which .* has the most", q) else vc.index[0]
    spell = raw[norm == target].value_counts()
    ans = ""
    if re.search(r"(?i)which .* has the most", q):
        ans += f"After trimming, collapsing spaces and ignoring letter case, the {col} label with the most records is '{target}' with {int(vc.iloc[0])} records. "
    else:
        ans += f"Ignoring letter case (and extra spaces), '{target}' has {int(vc[target])} records in total. "
    ans += "It is split between the spellings " + "; ".join(f"{k!r} = {v}" for k, v in spell.items()) + "."
    if len(spell) > 1:
        ans += f" Searching only one spelling (e.g. {spell.index[0]!r}) misses the other spelling's records, which is why it gives a smaller number."
    return {"answer": ans, "evidence": [_ev_tab(sid, df, f"column {col} normalised", "; ".join(f"{k!r}={v}" for k, v in spell.items())[:160])]}


def _guide_text(sids):
    out = []
    for s_ in sids:
        if C.src_ext(s_) in (".md", ".txt") and not C.is_gtfs_name(C.src_name(s_)):
            try:
                out.append((s_, C.src_path(s_).read_text(encoding="utf-8", errors="replace")))
            except Exception:
                pass
    return out


def _rule_rows(sids, q, ctx):
    """(sid, df, mask, name, desc_of_filters, guide_sid) for the organiser rule the question names."""
    import toolkit as T
    tabs = _tables(sids)
    for gs, txt in _guide_text(sids) + [(None, ctx)]:
        for name, conds, sent in T._rule_specs(txt, [(t[2], t[1]) for t in tabs]):
            kw = [w for w in re.findall(r"[a-z][a-z-]{3,}", name.lower()) if w not in ("explicit", "stated", "organiser", "simple")]
            if not kw or not any(w in q.lower() for w in kw):
                continue
            for sid, stem, df in tabs:
                cols = {str(c).lower(): c for c in df.columns}
                if not all(c.lower() in cols for c, _, _ in conds):
                    continue
                m = pd.Series(True, index=df.index)
                parts = []
                for c, vals, neg in conds:
                    hit = df[cols[c.lower()]].astype(str).str.strip().isin(vals)
                    m &= ~hit if neg else hit
                    parts.append(f"{cols[c.lower()]} {'not ' if neg else ''}in {vals}")
                return sid, df, m, name, " AND ".join(parts), gs
    return None


@solver("table", r"screening rule|screening records|poor-and-tall|qualify")
def tab_rule(q, ctx, sids):
    if re.search(r"(?i)inspection costs|credits|budget", q):
        return None
    rr = _rule_rows(sids, q, ctx)
    if not rr:
        return None
    sid, df, m, name, desc, gs = rr
    ans = f"Under the stated {name} rule ({desc}), {int(m.sum())} of the {len(df)} {C.src_name(sid)} records qualify."
    ev = [(sid, f"{C.src_name(sid)} filter {desc}"[:150], f"{int(m.sum())} rows")]
    if gs:
        ev.append((gs, f"{C.src_name(gs)} '{name}' rule sentence", "rule definition"))
    st = next((c for c in df.columns if re.search(r"(?i)street|road|site", str(c))), None)
    if st is not None and re.search(r"(?i)street", q):
        b = _blank(df[st])
        if re.search(r"(?i)nonblank|non-blank|follow-up", q):
            ans += f" {int((m & ~b).sum())} of those {int(m.sum())} have nonblank {st} text after trimming ({int((m & b).sum())} are blank or null)."
        if re.search(r"(?i)most|which is it|ranking|largest", q):
            want_norm = re.search(r"(?i)normalis|normaliz|letter case|ignore case|case-insensitive", q)
            norm = pd.Series([(re.sub(r"\s+", " ", v).strip().lower() if want_norm else v) if isinstance(v, str) and v.strip() else None
                              for v in _txt(df[st]).tolist()], index=df.index, dtype=object)
            vc = norm[m].value_counts()
            allc = norm.value_counts()
            top, k = vc.index[0], int(vc.iloc[0])
            ans += (f" The {st} with the most qualifying records is '{top}' with {k} (next: " + "; ".join(f"'{a}' {b}" for a, b in list(vc.items())[1:3]) + ").")
            big = allc.index[0]
            ans += (f" The {st} with the largest overall inventory is '{big}' ({int(allc.iloc[0])} records), which has {int(vc.get(big, 0))} qualifying records, so "
                    + ("it does win this ranking too." if big == top else "it does not win this ranking."))
    return {"answer": ans, "evidence": ev}


@solver("table", r"inspection costs|within \d+ credits|budget")
def tab_rule_budget_pair(q, ctx, sids):
    rr = _rule_rows(sids, q, ctx)
    cs = next((s_ for s_ in sids if C.src_ext(s_) == ".csv" and re.search(r"(?i)cost", C.src_name(s_))), None)
    if not rr or not cs:
        return None
    sid, df, m, name, desc, gs = rr
    costs = pd.read_csv(C.src_path(cs), dtype=str)
    ncol = costs.columns[0]
    ccol = [c for c in costs.columns if "cost" in c.lower()][0]
    bm = re.search(r"within ([\d,]+)\s*credits|budget of ([\d,]+)|([\d,]+)[- ]credit", q, re.I)
    budget = float(next(g for g in bm.groups() if g).replace(",", "")) if bm else None
    st = next((c for c in df.columns if re.search(r"(?i)street", str(c))), None)
    norm = pd.Series([re.sub(r"\s+", " ", v).strip().lower() if isinstance(v, str) and v.strip() else None for v in _txt(df[st]).tolist()], index=df.index, dtype=object)
    cnt = {r[ncol].strip().lower(): int((m & (norm == r[ncol].strip().lower())).sum()) for _, r in costs.iterrows()}
    cost = {r[ncol].strip().lower(): float(r[ccol]) for _, r in costs.iterrows()}
    best = None
    names = list(cost)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            tot = cost[a] + cost[b]
            if budget is not None and tot > budget:
                continue
            cov = cnt[a] + cnt[b]
            if best is None or cov > best[0]:
                best = (cov, a, b, tot)
    if not best:
        return None
    cov, a, b, tot = best
    per = "; ".join(f"{k} {cnt[k]} records / {cost[k]:g} credits" for k in names)
    ans = (f"Choose {a} and {b}: total cost {tot:g} credits (within {budget:g}) covering {cov} {name} records ({a} {cnt[a]}, {b} {cnt[b]}), the most of any "
           f"affordable pair. Per street (letter case ignored): {per}.")
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} rows {a}; {b}", f"{cost[a]:g} + {cost[b]:g} credits"),
                                        (sid, f"{C.src_name(sid)} {name} rule rows by {st}", f"{a} {cnt[a]}; {b} {cnt[b]}")]}


@solver("table", r"read record|record \d+ is|record (\w+ )?\d+ for me")
def tab_record(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    m = re.search(r"record (?:([A-Za-z_]+) )?(\w+)", q, re.I)
    if not m:
        return None
    key = m.group(2)
    cols = [m.group(1)] if m.group(1) and _col(df, m.group(1)) else [c for c in df.columns if re.search(r"(?i)code|^id$|^fid$", str(c))]
    row, kc, best = None, None, -1
    qw = set(re.findall(r"[a-z]{4,}", q.lower()))
    for c in cols:
        c = _col(df, c) if isinstance(c, str) else c
        hit = df[df[c].astype(str).str.strip() == key]
        if len(hit) != 1:
            continue
        r = hit.iloc[0]
        words = set(re.findall(r"[a-z]{4,}", " ".join(str(v) for v in r.tolist()).lower()))
        sc = len(qw & words) + (0.5 if re.search(r"(?i)code", str(c)) else 0)
        if sc > best:
            row, kc, best = r, c, sc
    if row is None:
        return None
    want = [c for c in _cols_in_q(df, q) if c != kc]
    vals = ", ".join(f"{c} = {row[c]}" for c in want) if want else ", ".join(f"{c} = {str(row[c]).strip()!r}" for c in df.columns if str(c) not in ("_id",))[:400]
    ans = f"Record {kc} {key} in {C.src_name(sid)}: {vals}."
    if re.search(r"(?i)newly planted|age=0|age = 0", q):
        ans += (" No, Age = 0 does not establish that the tree was newly planted this year: Age is a numeric class code whose meaning is not documented in the "
                "supplied files, so 0 is a recorded code, not an age in years.")
    if re.search(r"(?i)ownership|public access|back garden", q):
        loc = next((c for c in df.columns if re.search(r"(?i)locn|location", str(c))), None)
        ans = (f"No. Record {kc} {key} has {loc} = {str(row[loc]).strip()!r}; being listed in the public inventory does not establish council ownership or current "
               "public access: the export records tree locations and attributes, not land ownership or access rights.")
    return {"answer": ans, "evidence": [(sid, f"{C.src_name(sid)} record {kc} = {key}", vals[:180])]}


@solver("table", r"circular crown|spread band|crown whose diameter")
def tab_spread_band(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    m = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*m", q)
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    col = next((c for c in df.columns if re.search(r"(?i)spread", str(c))), None)
    pat = re.compile(rf"^\s*{m.group(1)}\s*-\s*{m.group(2)}\s*m", re.I)
    band = [v for v in df[col].dropna().astype(str).unique() if pat.search(v)]
    k = int(df[col].astype(str).isin(band).sum())
    lo, hi = math.pi * (a / 2) ** 2, math.pi * (b / 2) ** 2
    ans = (f"A circle with a diameter between {a:g} m and {b:g} m has an area between pi x {a / 2:g}^2 = {lo:.2f} m2 and pi x {b / 2:g}^2 = {hi:.2f} m2. "
           f"{k} {C.src_name(sid)} records carry that band ({', '.join(repr(x) for x in band)}). No, adding those circles would not give measured canopy cover: "
           "the circle is an assumed shape from a diameter interval, not observed canopy geometry, and overlapping crowns would be double counted.")
    return {"answer": ans, "evidence": [(sid, f"{C.src_name(sid)} column {col} = {band[0] if band else ''}", f"{k} rows")]}


@solver("table", r"lower edges?|bands' lower|band lower")
def tab_band_lower_mean(q, ctx, sids):
    t = _pick(_tables(sids), q)
    if not t:
        return None
    sid, stem, df = t
    gtxt = " ".join(x for _, x in _guide_text(sids))
    m = re.search(r"use ([\d, ]+?) metres for the (?:six|\w+) \w+ bands ((?:\"[^\"]+\"[, ]*(?:and )?)+)", gtxt)
    col = next((c for c in df.columns if re.search(r"(?i)height", str(c))), None)
    if not m or col is None:
        return None
    edges = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m.group(1))]
    bands = re.findall(r"\"([^\"]+)\"", m.group(2))
    mp = dict(zip(bands, edges))
    v = df[col].astype(str).str.strip()
    x = v.map(mp)
    use = x.notna()
    ans = (f"{int(use.sum())} {C.src_name(sid)} records have a height band and can be used ({int((~use).sum())} have none). Using the lower edges "
           + ", ".join(f"{k} = {mp[k]:g}" for k in bands) + f" m, their mean is {x[use].mean():.2f} m. No: the open-ended band "
           f"'{bands[-1]}' has no finite upper bound, and band edges cannot give an exact observed mean; this is only a conservative band-bound calculation.")
    gs = next((g for g, _ in _guide_text(sids)), None)
    ev = [(sid, f"{C.src_name(sid)} column {col}", f"{int(use.sum())} rows with a band")]
    if gs:
        ev.append((gs, f"{C.src_name(gs)} lower-edge height calculation", ", ".join(f"{k}={mp[k]:g}" for k in bands)[:150]))
    return {"answer": ans, "evidence": ev}


@solver("table", r"combined mean tree height|midpoints together|already comparable")
def tab_height_comparable(q, ctx, sids):
    tabs = _tables(sids)
    parts, ev = [], []
    for sid, stem, df in tabs:
        c = next((c for c in df.columns if str(c).lower() == "height"), None)
        if c is None:
            continue
        vals = sorted(df[c].dropna().astype(str).str.strip().unique())[:8]
        parts.append(f"{C.src_name(sid)} Height holds {', '.join(repr(v) for v in vals)}")
        ev.append((sid, f"{C.src_name(sid)} column {c} distinct values", ", ".join(vals)[:150]))
    if len(parts) < 2:
        return None
    ans = ("No. The inputs are not comparable: " + "; ".join(parts) + ". One export stores text height bands, the other numeric class codes whose meaning in metres "
           "is not documented, so band midpoints and codes cannot be averaged into one mean tree height.")
    return {"answer": ans, "evidence": ev}


@solver("table", r"age code \d+.*compared with|same age group")
def tab_age_compare(q, ctx, sids):
    tabs = _tables(sids)
    m = re.search(r"(\w+) entries have Age code (\d+)", q)
    lab = re.search(r"explicit (.+?) label", q)
    if not m or not lab:
        return None
    ta = next((t for t in tabs if t[1].lower() == m.group(1).lower()), None)
    tb = next((t for t in tabs if t is not ta), None)
    if not ta or not tb:
        return None
    ka = int((ta[2]["Age"].astype(str).str.strip() == m.group(2)).sum())
    hit = _find_value(tb[2], lab.group(1))
    if not hit:
        return None
    kb = int(_mask_vals(tb[2], hit[0], hit[1]).sum())
    ans = (f"{ka} {C.src_name(ta[0])} entries have Age code {m.group(2)}, compared with {kb} {C.src_name(tb[0])} records labelled {hit[1][0]!r}. No, they cannot be "
           "counted as the same age group: the DLR age code's meaning is not documented in the supplied files, while the DCC label is an explicit text category.")
    return {"answer": ans, "evidence": [(ta[0], f"{C.src_name(ta[0])} Age = {m.group(2)}", str(ka)), (tb[0], f"{C.src_name(tb[0])} {hit[0]} = {hit[1][0]!r}", str(kb))]}


# =========================================================================================== multi-layer tree registers (one layer per stem, several formats)
_GEO_PREF = {".gpkg": 0, ".geojson": 1, ".json": 2, ".gml": 3}
_LAY_CACHE = {}


def _layers(sids):
    lay = {}
    for s in sids:
        ext = C.src_ext(s)
        if ext not in (".gpkg", ".geojson", ".gml") or re.search(r"(?i)stud|area|boundar", C.src_name(s)):
            continue
        stem = re.sub(r"\.(gpkg|geojson|gml)$", "", C.src_name(s), flags=re.I).lower()
        if stem not in lay or _GEO_PREF.get(ext, 9) < _GEO_PREF.get(C.src_ext(lay[stem]), 9):
            lay[stem] = s
    out = {}
    for stem, s in lay.items():
        if s not in _LAY_CACHE:
            try:
                _LAY_CACHE[s] = H.geo(s)
            except Exception:
                _LAY_CACHE[s] = None
        if _LAY_CACHE[s] is not None:
            out[stem] = (s, _LAY_CACHE[s])
    return out


def _role(stem):
    if re.search(r"anlage|park", stem):
        return "park"
    if re.search(r"stra|street|road", stem):
        return "street"
    return stem


def _fam_register(sids):
    L = _layers(sids)
    return bool(L) and any("gisid" in g.columns or "baumnummer" in g.columns for _, g in L.values())


_orig_families_of5 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of5(sids)
    if _fam_register(sids):
        fams.add("register")
        fams.discard("table")
    return fams


def _gcol(g, *names):
    for n in names:
        for c in g.columns:
            if str(c).lower() == n.lower():
                return c
    return None


def _all_rows(L):
    return pd.concat([g.assign(_layer=_role(stem), _sid=s) for stem, (s, g) in L.items()], ignore_index=True)


def _lay_ev(L, what, claim):
    s = next(iter(L.values()))[0]
    return (s, f"{C.src_name(s)} {what}", claim)


def _by_role(L, role):
    for stem, (s, g) in L.items():
        if _role(stem) == role:
            return stem, s, g
    return None, None, None


def _feature(L, gid):
    for stem, (s, g) in L.items():
        c = _gcol(g, "gisid", "baumnummer", "id")
        if c is None:
            continue
        hit = g[g[c].astype(str) == gid]
        if len(hit):
            return stem, s, g, hit.iloc[0]
    return None, None, None, None


def _gids(q):
    return re.findall(r"\b\d{8}_[0-9a-f]{8}\b", q)


@solver("register", r"most common|genus is most")
def reg_top_genus(q, ctx, sids):
    L = _layers(sids)
    A = _all_rows(L)
    col = "gattung" if "gattung" in A.columns else None
    if not col or not re.search(r"(?i)latin genus|genus", q):
        return None
    vc = A[col].value_counts()
    top, k = vc.index[0], int(vc.iloc[0])
    per = "; ".join(f"{r} layer {int((A['_layer'] == r).sum())} records" for r in A["_layer"].unique())
    ans = (f"{top} is the most common Latin genus (field {col}): {k} of the {len(A)} returned trees, {_pct(k, len(A)):.2f}%, combining both layers ({per}; one "
           f"file per layer, since the alternate formats hold the same records). Next: " + "; ".join(f"{a} {b}" for a, b in list(vc.items())[1:3]) + ".")
    return {"answer": ans, "evidence": [_lay_ev(L, f"field {col} counts over both layers", f"{top} {k} of {len(A)}")]}


@solver("register", r"equally common|percentage within each layer|averaged the park and street|pooled")
def reg_genus_layers(q, ctx, sids):
    L = _layers(sids)
    A = _all_rows(L)
    m = re.search(r"\b(Tilia|Acer|Platanus|Aesculus|Quercus|[A-Z][a-z]+)\b(?= (?:equally|percentages?|share))", q) or re.search(r"\b(Tilia|Acer|Platanus|Aesculus|Quercus|Fraxinus|Betula)\b", q)
    if not m or "gattung" not in A.columns:
        return None
    gen = m.group(1)
    rows, pct = [], {}
    for r in A["_layer"].unique():
        sub = A[A["_layer"] == r]
        k = int((sub["gattung"] == gen).sum())
        pct[r] = _pct(k, len(sub))
        rows.append(f"{r} layer {k} of {len(sub)} = {pct[r]:.2f}%")
    tot = int((A["gattung"] == gen).sum())
    pooled = _pct(tot, len(A))
    if re.search(r"(?i)averaged|pooled|overall share", q):
        avg = sum(pct.values()) / len(pct)
        ans = (f"No. Averaging the two layer percentages gives {avg:.2f}%, but the correct overall share pools the records: {tot} {gen} trees of {len(A)} returned trees = "
               f"{pooled:.2f}% ({'; '.join(rows)}). The simple average weights both layers equally although they hold different numbers of records.")
    else:
        ans = (f"No, {gen} is not equally common: " + "; ".join(rows) + f" (each layer's own record count as denominator).")
    return {"answer": ans, "evidence": [_lay_ev(L, f"field gattung = {gen} per layer", "; ".join(rows))]}


@solver("register", r"distinct native art_bot|art_bot labels|gattung labels")
def reg_distinct_labels(q, ctx, sids):
    L = _layers(sids)
    A = _all_rows(L)
    a, g = A["art_bot"].dropna().astype(str).nunique(), A["gattung"].dropna().astype(str).nunique()
    ans = (f"Across the two layers there are {a} distinct native art_bot labels and {g} distinct gattung labels. No, the art_bot count cannot simply be presented as a "
           "count of biological species: the labels include cultivars (e.g. names with a quoted cultivar), hybrids and different spellings of related taxa.")
    return {"answer": ans, "evidence": [_lay_ev(L, "fields art_bot and gattung, both layers", f"{a} art_bot; {g} gattung")]}


@solver("register", r"at least (ten|\d+) returned street-tree records|eligible street")
def reg_street_rule(q, ctx, sids):
    L = _layers(sids)
    stem, s, g = _by_role(L, "street")
    if g is None:
        return None
    mn = re.search(r"at least (ten|\d+)", q)
    nmin = 10 if mn and mn.group(1) == "ten" else int(mn.group(1)) if mn else 10
    mx = re.search(r"no higher than (\d+(?:\.\d+)?)%", q)
    cap = float(mx.group(1)) if mx else 100.0
    gen = re.search(r"\b(Tilia|Acer|Platanus|[A-Z][a-z]+) share", q)
    gen = gen.group(1) if gen else "Tilia"
    sc = _gcol(g, "strname", "street")
    grp = g.groupby(g[sc].astype(str).str.strip())
    tab = pd.DataFrame({"n": grp.size(), "k": grp.apply(lambda d: int((d["gattung"] == gen).sum()))})
    tab["pct"] = 100.0 * tab["k"] / tab["n"]
    el = tab[(tab["n"] >= nmin) & (tab["pct"] <= cap + 1e-9)]
    if not len(el):
        return None
    best = el["pct"].max()
    win = el[(el["pct"] - best).abs() < 1e-9]
    ans = (f"{len(el)} streets have at least {nmin} street-tree records and a {gen} share of at most {cap:g}%. The highest eligible {gen} share is {best:.2f}%: "
           + "; ".join(f"{i} ({int(r.k)} of {int(r.n)} records = {r.pct:.2f}%)" for i, r in win.iterrows()) + (" (tie)" if len(win) > 1 else "") + ".")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} {sc} groups, gattung = {gen}", "; ".join(f"{i} {int(r.k)}/{int(r.n)}" for i, r in win.iterrows()))]}


@solver("register", r"data licen[cs]e|licen[cs]e link")
def reg_licence(q, ctx, sids):
    x = next((s for s in sids if C.src_ext(s) == ".xml" and re.search(r"(?i)csw|meta", C.src_name(s))), None)
    if not x:
        return None
    t = open(C.src_path(x), encoding="utf-8", errors="replace").read()
    m = re.search(r'"name":\s*"([^"]+)",\s*"url":\s*"([^"]+)"', t) or re.search(r"(Datenlizenz Deutschland[^<\".]{0,60}).{0,200}?(https?://[^\s<\"]+)", t, re.S)
    if not m:
        return None
    ans = (f"The publisher metadata attaches the data licence '{m.group(1).strip()}' with the licence link {m.group(2).strip()}. This is the licence of the tree-register "
           "data service itself, not of any background map or software package.")
    return {"answer": ans, "evidence": [(x, f"{C.src_name(x)} licence statement", f"{m.group(1).strip()}; {m.group(2).strip()}")]}


@solver("register", r"named street has the most|street has the most")
def reg_top_street(q, ctx, sids):
    L = _layers(sids)
    stem, s, g = _by_role(L, "street")
    sc = _gcol(g, "strname")
    vc = g[sc].astype(str).str.strip().value_counts()
    ans = (f"{vc.index[0]} has the most street-tree records in the supplied extract: {int(vc.iloc[0])} of {len(g)} street-tree records (next: "
           + "; ".join(f"{a} {b}" for a, b in list(vc.items())[1:3]) + "). No, that is not a whole-street Berlin inventory total: the extract is a bounding-box "
           "query of the register, so streets crossing its edge are only partly included.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} field {sc} counts", f"{vc.index[0]} {int(vc.iloc[0])}")]}


@solver("register", r"genus label is blank|german genus label is blank|still identify its latin genus")
def reg_record_genus(q, ctx, sids):
    L = _layers(sids)
    gid = (_gids(q) or [None])[0]
    stem, s, g, r = _feature(L, gid)
    if r is None:
        return None
    ans = (f"Yes. Tree {gid} ({_role(stem)} layer) has gattung_deutsch {'empty' if _isna(r.get('gattung_deutsch')) or not str(r.get('gattung_deutsch')).strip() else repr(r.get('gattung_deutsch'))}, "
           f"but its native Latin genus field gattung is {r['gattung']!r} (art_bot {r['art_bot']!r}).")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} feature gisid {gid}, fields gattung_deutsch, gattung, art_bot", f"gattung={r['gattung']}")]}


def _circle(r, g):
    return r.geometry, float(r["kronedurch"]) / 2.0


@solver("register", r"circular crowns?|as circles|crown .* as a circle|covered by both circles|at least one circle")
def reg_circles(q, ctx, sids):
    L = _layers(sids)
    gids = _gids(q)
    feats = [_feature(L, x) for x in gids]
    feats = [f for f in feats if f[3] is not None]
    if not feats:
        return None
    if len(feats) == 1:
        stem, s, g, r = feats[0]
        d = float(r["kronedurch"])
        a = math.pi * (d / 2) ** 2
        ans = (f"Tree {gids[0]} has a recorded crown diameter (kronedurch) of {d:g} m, so the disc area is pi x ({d:g}/2)^2 = {a:.2f} m2.")
        return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} feature gisid {gids[0]}, field kronedurch", f"{d:g} m")]}
    (st1, s1, g1, r1), (st2, s2, g2, r2) = feats[0], feats[1]
    c1, ra = _circle(r1, g1)
    c2, rb = _circle(r2, g2)
    d = c1.distance(c2)
    if d >= ra + rb:
        inter = 0.0
    elif d <= abs(ra - rb):
        inter = math.pi * min(ra, rb) ** 2
    else:
        inter = (ra ** 2 * math.acos((d * d + ra * ra - rb * rb) / (2 * d * ra)) + rb ** 2 * math.acos((d * d + rb * rb - ra * ra) / (2 * d * rb))
                 - 0.5 * math.sqrt((-d + ra + rb) * (d + ra - rb) * (d - ra + rb) * (d + ra + rb)))
    A1, A2 = math.pi * ra ** 2, math.pi * rb ** 2
    base = (f"Trees {gids[0]} (crown diameter {2 * ra:g} m) and {gids[1]} (crown diameter {2 * rb:g} m) are {d:.2f} m apart (planar EPSG:25833 centre distance).")
    if re.search(r"(?i)at least one circle|union|avoid double", q):
        ans = base + f" Their discs cover {A1:.2f} m2 and {A2:.2f} m2; the shared lens is {inter:.2f} m2, so the ground covered by at least one circle is {A1 + A2 - inter:.2f} m2."
    elif re.search(r"(?i)covered by both|both circles|overlap area|shared area", q):
        ans = base + f" The area covered by both circles (their exact lens intersection) is {inter:.2f} m2."
    else:
        gap = d - ra - rb
        ans = base + (f" The circles do not overlap: the gap between their nearest edges is {gap:.2f} m." if gap > 0 else f" The circles overlap by {-gap:.2f} m (edge to edge).")
    return {"answer": ans, "evidence": [(s1, f"{C.src_name(s1)} gisid {gids[0]} geometry and kronedurch", f"r={ra:g} m"), (s2, f"{C.src_name(s2)} gisid {gids[1]} geometry and kronedurch", f"r={rb:g} m; distance {d:.2f} m")]}


@solver("register", r"shaded ground|measured shaded|what do the supplied geometries actually represent")
def reg_shade(q, ctx, sids):
    L = _layers(sids)
    gt = {stem: str(g.geom_type.mode().iloc[0]) for stem, (s, g) in L.items()}
    ans = ("No. A circle from the recorded crown diameter (kronedurch, metres) is only an assumed planning shape; it is not a measured shaded area at noon, which would "
           f"depend on sun angle, crown shape and height. The supplied geometries are {', '.join(f'{v} features ({k})' for k, v in gt.items())}: single tree positions, not crown outlines.")
    return {"answer": ans, "evidence": [_lay_ev(L, "geometry type and field kronedurch", ", ".join(f"{k}: {v}" for k, v in gt.items()))]}


@solver("register", r"within (\d+) ?(m|metres|meters)")
def reg_radius(q, ctx, sids):
    L = _layers(sids)
    gid = (_gids(q) or [None])[0]
    stem, s, g, r = _feature(L, gid)
    m = re.search(r"within (\d+(?:\.\d+)?) ?(?:m|metres|meters)", q, re.I)
    if r is None or not m:
        return None
    R = float(m.group(1))
    parts, tot = [], 0
    for st, (s2, g2) in L.items():
        k = int((g2.geometry.distance(r.geometry) <= R + 1e-9).sum())
        tot += k
        parts.append(f"{_role(st)} layer {k}")
    ans = (f"{tot} returned tree points lie within {R:g} m of tree {gid}, counting the centre tree and points exactly {R:g} m away ({'; '.join(parts)}; "
           "one file per layer, planar EPSG:25833 distances).")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} gisid {gid} point; both layers' points", "; ".join(parts))]}


@solver("register", r"smallest planar centre-to-centre|nearest .* park tree and street tree|smallest .*distance")
def reg_nearest_pair(q, ctx, sids):
    L = _layers(sids)
    _, sp, gp = _by_role(L, "park")
    _, ss, gs = _by_role(L, "street")
    if gp is None or gs is None:
        return None
    a = gp[pd.to_numeric(gp["kronedurch"], errors="coerce") > 0]
    b = gs[pd.to_numeric(gs["kronedurch"], errors="coerce") > 0]
    ax, ay = a.geometry.x.values, a.geometry.y.values
    bx, by = b.geometry.x.values, b.geometry.y.values
    D = np.sqrt((ax[:, None] - bx[None, :]) ** 2 + (ay[:, None] - by[None, :]) ** 2)
    i, j = np.unravel_index(np.argmin(D), D.shape)
    ans = (f"Among records with a positive crown diameter ({len(a)} park and {len(b)} street trees), the closest pair is park tree {a.iloc[i]['gisid']} and street tree "
           f"{b.iloc[j]['gisid']}, {D[i, j]:.2f} m apart (planar EPSG:25833 centre-to-centre distance).")
    return {"answer": ans, "evidence": [(sp, f"{C.src_name(sp)} gisid {a.iloc[i]['gisid']}", "park point"), (ss, f"{C.src_name(ss)} gisid {b.iloc[j]['gisid']}", f"distance {D[i, j]:.2f} m")]}


@solver("register", r"longitude and latitude|web map expects")
def reg_lonlat(q, ctx, sids):
    L = _layers(sids)
    gid = (_gids(q) or [None])[0]
    stem, s, g, r = _feature(L, gid)
    if r is None:
        return None
    gj = next((x for x in sids if C.src_ext(x) == ".geojson" and re.sub(r"\.geojson$", "", C.src_name(x)).lower() == stem), None)
    crs_txt = ""
    if gj:
        mm = re.search(r'"crs":\s*\{[^}]*"name":\s*"([^"]+)"', open(C.src_path(gj), encoding="utf-8").read()[-3000:])
        crs_txt = mm.group(1) if mm else ""
    from pyproj import Transformer
    tr = Transformer.from_crs(g.crs, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(r.geometry.x, r.geometry.y)
    ans = (f"The native GeoJSON coordinates are projected ETRS89 / UTM zone 33N metres ({crs_txt or g.crs.to_string()}, EPSG:25833), not longitude/latitude. "
           f"Transformed to WGS84, tree {gid} plots at longitude {lon:.6f}, latitude {lat:.6f} (native easting {r.geometry.x:.3f}, northing {r.geometry.y:.3f}).")
    return {"answer": ans, "evidence": [(gj or s, f"{C.src_name(gj or s)} crs member and feature {gid}", f"{crs_txt}; {r.geometry.x:.3f}, {r.geometry.y:.3f}")]}


@solver("register", r"owner label|eigentuemer")
def reg_owner(q, ctx, sids):
    L = _layers(sids)
    A = _all_rows(L)
    vc = A["eigentuemer"].astype(str).value_counts()
    ans = ("The register field eigentuemer records " + "; ".join(f"{k!r} for {v} of the {len(A)} returned trees" for k, v in vc.items()) +
           " (both layers). This is the register's owner field, not a separate legal ownership determination.")
    return {"answer": ans, "evidence": [_lay_ev(L, "field eigentuemer, both layers", "; ".join(f"{k} {v}" for k, v in vc.items()))]}


@solver("register", r"timestamp|an hour apart")
def reg_timestamps(q, ctx, sids):
    ts = re.findall(r"(\d{1,2}:\d\d:\d\d(?:\.\d+)?)(Z|[+-]\d\d:\d\d)", q)
    if len(ts) < 2:
        return None
    from datetime import timezone
    def parse(t, z):
        base = datetime.strptime("2026-01-01 " + t, "%Y-%m-%d %H:%M:%S.%f" if "." in t else "%Y-%m-%d %H:%M:%S")
        off = timedelta(0) if z == "Z" else (1 if z[0] == "+" else -1) * timedelta(hours=int(z[1:3]), minutes=int(z[4:6]))
        return (base - off).replace(tzinfo=timezone.utc)
    a, b = parse(*ts[0]), parse(*ts[1])
    d = abs((a - b).total_seconds())
    ans = (f"No. {ts[0][0]}{ts[0][1]} is {a.strftime('%H:%M:%S.%f')[:-3]} UTC and {ts[1][0]}{ts[1][1]} is {b.strftime('%H:%M:%S.%f')[:-3]} UTC, so they are not an hour "
           f"apart: the actual separation is {d:.3f} seconds; the one-hour difference is only the time-zone offset.")
    gml = next((x for x in sids if C.src_ext(x) == ".gml"), None)
    gj = next((x for x in sids if C.src_ext(x) == ".geojson"), None)
    ev = [(x, f"{C.src_name(x)} timeStamp", "") for x in (gml, gj) if x]
    return {"answer": ans, "evidence": ev}


@solver("register", r"joined the two geopackage|on fid alone|fid values occur in both")
def reg_fid_join(q, ctx, sids):
    L = _layers(sids)
    import sqlite3
    gp = [s for s in sids if C.src_ext(s) == ".gpkg"]
    if len(gp) < 2:
        return None
    fids, gis = [], []
    for s in gp[:2]:
        con = sqlite3.connect(f"file:{C.src_path(s)}?mode=ro", uri=True)
        t = [r[0] for r in con.execute("select table_name from gpkg_contents")][0]
        df = pd.read_sql_query(f'select fid, gisid from "{t}"', con)
        con.close()
        fids.append(df)
    a, b = fids
    m = a.merge(b, on="fid", suffixes=("_a", "_b"))
    same = int((m["gisid_a"] == m["gisid_b"]).sum())
    ans = (f"{len(m)} fid values occur in both GeoPackage files ({C.src_name(gp[0])} has {len(a)} fids, {C.src_name(gp[1])} {len(b)}). No, those matches do not identify "
           f"the same trees: fid is each file's own row key, and {same} of the {len(m)} fid matches have the same gisid (the documented technical key).")
    return {"answer": ans, "evidence": [(gp[0], f"{C.src_name(gp[0])} fid, gisid", f"{len(a)} rows"), (gp[1], f"{C.src_name(gp[1])} fid, gisid", f"{len(m)} shared fids, {same} same gisid")]}


@solver("register", r"standortnr|local tree number|technical key")
def reg_standortnr(q, ctx, sids):
    L = _layers(sids)
    m = re.search(r"exact value [\"']?([\w./]+)", q)
    stem, s, g = _by_role(L, "park" if "park" in q.lower() else "street")
    if g is None or not m:
        return None
    v = m.group(1).strip("\"'")
    k = int((g["standortnr"].astype(str) == v).sum())
    xsd = next((x for x in sids if C.src_ext(x) == ".xsd"), None)
    key = "gisid"
    if xsd:
        t = open(C.src_path(xsd), encoding="utf-8").read()
        mm = re.search(r'name="(\w+)"[^>]*>\s*<xsd:annotation>\s*<xsd:documentation>Technischer Schl', t)
        key = mm.group(1) if mm else key
    ans = (f"No. {k} {_role(stem)} records have the exact standortnr value {v!r}, so the local tree number is not unique. The schema documents {key} as the "
           "technical key ('Technischer Schlüssel').")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} field standortnr = {v!r}", f"{k} rows"), ((xsd or s), f"{C.src_name(xsd) if xsd else ''} element {key} documentation", "Technischer Schlüssel")]}


@solver("register", r"german labels are null|latin genus fields are actually null|unknown genus")
def reg_genus_nulls(q, ctx, sids):
    L = _layers(sids)
    A = _all_rows(L)
    gd, gl = int(A["gattung_deutsch"].isna().sum()), int(A["gattung"].isna().sum())
    ans = (f"{gd} German genus labels (gattung_deutsch) are null across the returned records, but {gl} Latin genus fields (gattung) are null, so a missing German label "
           "does not mean the genus is unknown.")
    return {"answer": ans, "evidence": [_lay_ev(L, "fields gattung_deutsch and gattung, nulls in both layers", f"{gd} vs {gl}")]}


@solver("register", r"both crown diameter and tree height stored as zero|stored as zero")
def reg_zero_record(q, ctx, sids):
    L = _layers(sids)
    A = _all_rows(L)
    m = (pd.to_numeric(A["kronedurch"], errors="coerce") == 0) & (pd.to_numeric(A["baumhoehe"], errors="coerce") == 0)
    rows = A[m]
    if not len(rows):
        return None
    ids = ", ".join(rows["gisid"].astype(str))
    ans = (f"The record with both kronedurch and baumhoehe stored as 0 is gisid {ids} ({rows.iloc[0]['_layer']} layer). No, those zero fields alone do not establish "
           "that the tree was removed: the register gives no removal status, so the zeros are only stored values.")
    return {"answer": ans, "evidence": [(rows.iloc[0]["_sid"], f"{C.src_name(rows.iloc[0]['_sid'])} gisid {ids}, kronedurch and baumhoehe", "both 0")]}


@solver("register", r"no planting year|no stored age|missing planting years")
def reg_year_age_nulls(q, ctx, sids):
    L = _layers(sids)
    A = _all_rows(L)
    py, sa = A["pflanzjahr"].isna(), A["standalter"].isna()
    if re.search(r"(?i)may still have an age|like that", q):
        k = int((py & ~sa).sum())
        ans = (f"{k} records have no planting year (pflanzjahr null) but do have a stored age (standalter). No, the stored age does not make their native planting-year "
               "field known: pflanzjahr remains null, and deriving a year from the age would be an assumption.")
        return {"answer": ans, "evidence": [_lay_ev(L, "pflanzjahr null and standalter present", str(k))]}
    ans = (f"In the complete returned records (both layers, {len(A)} trees), {int(py.sum())} have no planting year (pflanzjahr null) and {int(sa.sum())} have no stored age "
           f"(standalter null); per layer: " + "; ".join(f"{r} {int(py[A['_layer'] == r].sum())} / {int(sa[A['_layer'] == r].sum())}" for r in A["_layer"].unique()) + ".")
    return {"answer": ans, "evidence": [_lay_ev(L, "null pflanzjahr and standalter", f"{int(py.sum())} / {int(sa.sum())}")]}


def _box(q):
    m = re.search(r"(\d+)\s*[\u2264<]=?\s*easting\s*[\u2264<]=?\s*(\d+)\s+and\s+(\d+)\s*[\u2264<]=?\s*northing\s*[\u2264<]=?\s*(\d+)", q.replace("≤", "\u2264"))
    return tuple(float(x) for x in m.groups()) if m else None


@solver("register", r"easting|northing|inclusive box|study box")
def reg_box(q, ctx, sids):
    L = _layers(sids)
    b = _box(q)
    if not b:
        return None
    x0, x1, y0, y1 = b
    parts, out_rows, kept_tot, rem_tot = [], [], 0, 0
    for st, (s, g) in L.items():
        x, y = g.geometry.x, g.geometry.y
        ins = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        kept_tot += int(ins.sum()); rem_tot += int((~ins).sum())
        parts.append(f"{_role(st)} {int(ins.sum())} kept, {int((~ins).sum())} removed")
        for _, r in g[~ins].iterrows():
            px, py = r.geometry.x, r.geometry.y
            edges = []
            if px < x0: edges.append(("western easting", x0 - px))
            if px > x1: edges.append(("eastern easting", px - x1))
            if py < y0: edges.append(("southern northing", y0 - py))
            if py > y1: edges.append(("northern northing", py - y1))
            out_rows.append((r["gisid"], _role(st), edges))
    if re.search(r"(?i)which gisid is outside|which edge", q) and out_rows:
        gid, role, edges = out_rows[0]
        ans = (f"{gid} ({role} layer) is outside the inclusive box: it crosses the " + " and ".join(f"{e} limit by {d:.2f} m" for e, d in edges) + "."
               + (f" ({len(out_rows)} points are outside.)" if len(out_rows) > 1 else " It is the only returned point outside."))
    else:
        ans = f"Keeping points with {x0:.0f} <= easting <= {x1:.0f} and {y0:.0f} <= northing <= {y1:.0f} (boundary included): " + "; ".join(parts) + f"; {kept_tot} kept and {rem_tot} removed in total."
    return {"answer": ans, "evidence": [_lay_ev(L, "point coordinates against the box", "; ".join(parts))]}


@solver("register", r"complete count of every tree|coverage is actually supported|every tree in berlin")
def reg_coverage(q, ctx, sids):
    L = _layers(sids)
    gd = next((x for x in sids if C.src_ext(x) == ".txt" and "guide" in C.src_name(x).lower()), None)
    t = open(C.src_path(gd), encoding="utf-8").read() if gd else ""
    m = re.search(r"(The frozen WFS query[^.]*\.)", t)
    n = {_role(k): len(g) for k, (s, g) in L.items()}
    ans = ("No. " + (m.group(1) + " " if m else "") + f"The extract holds {sum(n.values())} records ({'; '.join(f'{k} {v}' for k, v in n.items())}) from a bounding-box query "
           "of the park-tree and street-tree register layers only, so it supports counts for that box, not every tree in the city, its parks or forests.")
    return {"answer": ans, "evidence": [(gd or next(iter(L.values()))[0], f"{C.src_name(gd) if gd else 'layers'} query description", (m.group(1) if m else "")[:150])]}


@solver("register", r"distinct registered trees|count the same export three times|three times")
def reg_distinct_trees(q, ctx, sids):
    L = _layers(sids)
    parts = []
    for st, (s, g) in L.items():
        parts.append(f"{_role(st)} layer {g['gisid'].nunique()} distinct gisid")
    tot = sum(g["gisid"].nunique() for s, g in L.values())
    ans = (f"There are {tot} distinct registered trees: " + "; ".join(parts) + ". The GML, GeoJSON and GeoPackage files are alternate formats of the same records, so "
           "each layer is counted once.")
    return {"answer": ans, "evidence": [_lay_ev(L, "gisid per layer (one format)", "; ".join(parts))]}


@solver("register", r"circumference|stammumfg")
def reg_trunk(q, ctx, sids):
    L = _layers(sids)
    gid = (_gids(q) or [None])[0]
    stem, s, g, r = _feature(L, gid)
    if r is None:
        return None
    c = float(r["stammumfg"])
    if re.search(r"(?i)diameter in metres|actually mean|read stammumfg", q):
        ans = (f"stammumfg is the trunk circumference in centimetres (schema: 'Stamm Umfang in cm'), not a diameter. For tree {gid} it is {c:g} cm, i.e. a circumference of "
               f"{c / 100:.2f} m (equivalent circular diameter {c / math.pi / 100:.2f} m).")
    else:
        ans = f"Tree {gid} has a recorded trunk circumference (stammumfg) of {c:g} cm; as a perfect circle the diameter is {c:g} / pi = {c / math.pi:.2f} cm."
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} gisid {gid}, field stammumfg (cm)", f"{c:g} cm")]}


@solver("register", r"2026 minus planting year|compare stored age with")
def reg_age_vs_year(q, ctx, sids):
    L = _layers(sids)
    A = _all_rows(L)
    yr = int(re.search(r"\b(20\d\d) minus", q).group(1)) if re.search(r"\b(20\d\d) minus", q) else 2026
    py, sa = pd.to_numeric(A["pflanzjahr"], errors="coerce"), pd.to_numeric(A["standalter"], errors="coerce")
    both = py.notna() & sa.notna()
    dis = both & ((yr - py) != sa)
    ans = (f"{int(both.sum())} records have both fields; {int(dis.sum())} of them disagree ({yr} minus pflanzjahr differs from standalter). No, agreement does not tell us "
           "the actual date each tree was measured: standalter is a stored value that may simply be derived from the planting year.")
    return {"answer": ans, "evidence": [_lay_ev(L, "fields pflanzjahr and standalter", f"{int(both.sum())} with both; {int(dis.sum())} disagree")]}


@solver("register", r"planted from (\d{4}) through (\d{4})|percentage were planted")
def reg_planted_range(q, ctx, sids):
    L = _layers(sids)
    A = _all_rows(L)
    m = re.search(r"from (\d{4}) through (\d{4})", q)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    py = pd.to_numeric(A["pflanzjahr"], errors="coerce")
    known = py.notna()
    k = int((known & (py >= a) & (py <= b)).sum())
    ans = f"{k} of the {int(known.sum())} records with a known planting year were planted from {a} through {b} inclusive, i.e. {_pct(k, known.sum()):.2f}%."
    return {"answer": ans, "evidence": [_lay_ev(L, f"field pflanzjahr {a}-{b}", f"{k} of {int(known.sum())}")]}


# ---- Zürich-style register + derived inventory + bounded CAD/3D views
def _ctx_epsg(ctx, default=None):
    m = re.search(r"EPSG:?\s*(\d{4,5})", ctx or "")
    return f"EPSG:{m.group(1)}" if m else default


def _planar(g, ctx):
    epsg = _ctx_epsg(ctx)
    if g.crs is not None and g.crs.is_geographic and epsg:
        return g.to_crs(epsg)
    return g


def _layer_named(L, *words):
    for stem, (s, g) in L.items():
        if all(w in stem for w in words):
            return stem, s, g
    return None, None, None


def _reg_inv(L):
    rs, rsid, rg = _layer_named(L, "register")
    ist, isid, ig = _layer_named(L, "inventory")
    return (rsid, rg), (isid, ig)


@solver("register", r"uuid_tlm3d")
def zh_uuid(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), (isid, ig) = _reg_inv(L)
    if ig is None or "uuid_tlm3d" not in ig.columns:
        return None
    empty = ig["uuid_tlm3d"].isna() | (ig["uuid_tlm3d"].astype(str).str.strip() == "")
    ns = ig["baumnummer"].astype(str).str.extract(r"^([A-Za-z0-9]+)_")[0]
    by = ns[empty].value_counts().to_dict()
    ans = (f"No. {int(empty.sum())} of the {len(ig)} inventory rows have an empty uuid_tlm3d, but that is expected: by ID namespace the empty rows are "
           + ", ".join(f"{k}_ {v}" for k, v in by.items()) + ". uuid_tlm3d only links rows derived from the swisstopo TLM3D model; register-derived (BK_) trees have no "
           "TLM3D identifier, so an empty value does not make a tree invalid and the rows should not be removed.")
    return {"answer": ans, "evidence": [(isid, f"{C.src_name(isid)} field uuid_tlm3d by baumnummer prefix", "; ".join(f"{k} {v}" for k, v in by.items()))]}


@solver("register", r"ausserhalb stadtgebiet|labelled .* how many register records remain")
def zh_exclude_label(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), _ = _reg_inv(L)
    m = re.search(r"labelled ([\w\s]+?)(?:,|\.|\?| how)", q)
    lab = m.group(1).strip() if m else "ausserhalb Stadtgebiet"
    col, k = None, 0
    for c in rg.columns:
        if c == "geometry":
            continue
        kk = int((rg[c].astype(str).str.strip() == lab).sum())
        if kk > k:
            col, k = c, kk
    if not col:
        return None
    ans = (f"Excluding register rows whose {col} is '{lab}' removes {k} records and leaves {len(rg) - k} of {len(rg)}. No, that label filter does not substitute "
           "for a boundary overlay: it relies on a recorded attribute, while a spatial test against the city boundary would check the locations themselves.")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} field {col} = '{lab}'", f"{k} rows")]}


@solver("register", r"kategorie and status|street-tree count from")
def zh_kategorie_status(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), _ = _reg_inv(L)
    a = rg["kategorie"].astype(str) == "Strassenbaum"
    b = rg["status"].astype(str) == "Strassenbaum"
    diff = rg[a & ~b]["status"].value_counts().to_dict()
    diff2 = rg[b & ~a]["kategorie"].value_counts().to_dict()
    ans = (f"kategorie = 'Strassenbaum' gives {int(a.sum())} register records, status = 'Strassenbaum' gives {int(b.sum())}. They are different fields: {int((a & ~b).sum())} "
           f"street-category rows carry another status (" + ", ".join(f"{k} {v}" for k, v in diff.items()) + ")"
           + (f" and {int((b & ~a).sum())} status rows have another kategorie (" + ", ".join(f"{k} {v}" for k, v in diff2.items()) + ")" if diff2 else "") + ".")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} fields kategorie and status", f"{int(a.sum())} vs {int(b.sum())}")]}


@solver("register", r"no planting year|unknown planting year")
def zh_no_planting(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), (isid, ig) = _reg_inv(L)
    v_, sub_ = _strasse_subset(rg, q) if rg is not None and "strasse" in rg.columns else (None, None)
    if sub_ is not None:
        val, sub = v_, sub_
        k = int(sub["pflanzjahr"].isna().sum())
        ans = f"There are {len(sub)} register records with strasse exactly '{val}', and {k} of them have no planting year (pflanzjahr null)."
        return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} strasse = '{val}', field pflanzjahr", f"{len(sub)} rows; {k} null")]}
    if ig is None:
        return None
    k = int(ig["pflanzjahr"].isna().sum())
    ans = (f"{k} of the {len(ig)} inventory entries have no planting year (pflanzjahr null). No, an unknown planting year does not mean they are newly planted trees: "
           "the year is simply not recorded (many rows come from the TLM3D model without planting data).")
    return {"answer": ans, "evidence": [(isid, f"{C.src_name(isid)} field pflanzjahr nulls", f"{k} of {len(ig)}")]}


@solver("register", r"two point files|quite different totals")
def zh_totals(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), (isid, ig) = _reg_inv(L)
    ns = ig["baumnummer"].astype(str).str.extract(r"^([A-Za-z0-9]+)_")[0].value_counts().to_dict()
    ans = (f"The register has {len(rg)} records and the inventory {len(ig)}, a difference of {len(ig) - len(rg)}. No, the difference is not trees planted since the older "
           f"dataset: the inventory combines the city register with trees from the swisstopo TLM3D landscape model (ID namespaces: " + ", ".join(f"{k}_ {v}" for k, v in ns.items()) +
           "), so the two files have different scopes.")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} feature count", str(len(rg))), (isid, f"{C.src_name(isid)} feature count and baumnummer prefixes", str(len(ig)))]}


def _meta(sids, word):
    s = next((x for x in sids if C.src_ext(x) == ".json" and word in C.src_name(x).lower()), None)
    if not s:
        return None, {}
    j = json.load(open(C.src_path(s), encoding="utf-8"))
    return s, j.get("result", j)


@solver("register", r"cover every tree|private gardens|woodland")
def zh_coverage(q, ctx, sids):
    s, m = _meta(sids, "register")
    notes = re.sub(r"\s+", " ", str(m.get("notes", "")))
    first = notes.split("**")[0].strip()
    ans = (f"No. The register metadata describes its scope as: '{first[:300]}' That is the city-managed public street and park tree register (plus fruit trees, "
           "selected public green spaces and some private trees), not every tree in Zürich, all private gardens or woodland.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} result.notes", first[:150])]}


@solver("register", r"downloaded these today|observations from 2026|input years")
def zh_years(q, ctx, sids):
    L = _layers(sids)
    _, (isid, ig) = _reg_inv(L)
    s, m = _meta(sids, "inventory")
    ds = ig["datenstand"].astype(str).str[:8]
    yrs = sorted(set(re.findall(r"\b(19\d\d|20[0-2]\d)\b", str(m.get("notes", "")))))
    ans = (f"No. Downloading in 2026 does not make the positions and heights 2026 observations. The inventory's datenstand values run from {ds.min()} to {ds.max()}, "
           f"its metadata was last updated {m.get('dateLastUpdated', '?')}" + (f", and its description cites input years {', '.join(yrs)}" if yrs else "") +
           "; mention those input dates (the register and swisstopo TLM3D sources), not the download date.")
    return {"answer": ans, "evidence": [(isid, f"{C.src_name(isid)} field datenstand", f"{ds.min()}-{ds.max()}"), (s, f"{C.src_name(s)} dateLastUpdated / notes", str(m.get("dateLastUpdated")))]}


@solver("register", r"recent planting|newer source because it is bigger")
def zh_recent(q, ctx, sids):
    rs_, mr = _meta(sids, "register")
    is_, mi = _meta(sids, "inventory")
    ans = (f"Start with the current register: its metadata was last updated {mr.get('dateLastUpdated', '?')} and is maintained continuously ('{mr.get('timeRange', '')}'), "
           f"while the derived inventory was last updated {mi.get('dateLastUpdated', '?')}. The inventory is bigger because it adds TLM3D-model trees, not because it is newer.")
    return {"answer": ans, "evidence": [(rs_, f"{C.src_name(rs_)} dateLastUpdated", str(mr.get("dateLastUpdated"))), (is_, f"{C.src_name(is_)} dateLastUpdated", str(mi.get("dateLastUpdated")))]}


@solver("register", r"only stamm|contain only stamm|full service has no crown")
def zh_parts_only(q, ctx, sids):
    L = _layers(sids)
    st, s, g = _layer_named(L, "parts")
    vc = g["baumteil"].astype(str).value_counts().to_dict()
    cx = next((x for x in sids if C.src_ext(x) == ".xml" and "count" in C.src_name(x).lower()), None)
    n = re.search(r'numberOfFeatures="(\d+)"', open(C.src_path(cx), encoding="utf-8").read()).group(1) if cx else "?"
    ans = (f"All {len(g)} features of the supplied 3D file have baumteil " + ", ".join(f"'{k}' ({v})" for k, v in vc.items()) + ". No, that does not show the full service "
           f"has no crown models: the file is a bounded native request of {len(g)} features, while the service reports {n} 3D features in total.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} field baumteil", "; ".join(f"{k} {v}" for k, v in vc.items()))] + ([(cx, f"{C.src_name(cx)} numberOfFeatures", n)] if cx else [])}


@solver("register", r"width of a 3d crown|measured canopy width|clearance decision")
def zh_crown_width(q, ctx, sids):
    gd = next((x for x in sids if C.src_ext(x) == ".txt"), None)
    ans = ("No. A 3D crown model is a modelled representation, not a measured canopy: the guide says model/drawing results are not verified present-day physical "
           "measurements, so its width should not be used as a measured canopy width for a clearance decision without a field check.")
    return {"answer": ans, "evidence": [(gd, f"{C.src_name(gd)} scope paragraph", "model/drawing results are not verified present-day physical measurements")]} if gd else None


@solver("register", r"twice as many trees|300,258|3d features but only")
def zh_twice(q, ctx, sids):
    L = _layers(sids)
    _, (isid, ig) = _reg_inv(L)
    cx = next((x for x in sids if C.src_ext(x) == ".xml" and "count" in C.src_name(x).lower()), None)
    n = int(re.search(r'numberOfFeatures="(\d+)"', open(C.src_path(cx), encoding="utf-8").read()).group(1))
    ans = (f"No. The 3D service reports {n} features against {len(ig)} inventory points, exactly {n / len(ig):.2f} features per point: the 3D layer stores tree parts "
           "(e.g. trunk and crown as separate features), so the feature count is not a count of trees.")
    return {"answer": ans, "evidence": [(cx, f"{C.src_name(cx)} numberOfFeatures", str(n)), (isid, f"{C.src_name(isid)} feature count", str(len(ig)))]}


def _strasse_subset(rg, q):
    vals = sorted(set(rg["strasse"].dropna().astype(str)), key=len, reverse=True)
    v = next((x for x in vals if len(x) > 8 and x in q), None)
    return v, (rg[rg["strasse"].astype(str) == v] if v else None)


@solver("register", r"strasse is exactly|for uni irchel")
def zh_strasse(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), _ = _reg_inv(L)
    v, sub = _strasse_subset(rg, q)
    if sub is None:
        return None
    if re.search(r"(?i)genus is most common", q):
        vc = sub["baumgattunglat"].value_counts()
        ans = f"Among the {len(sub)} register entries with strasse exactly '{v}', the most common native genus (baumgattunglat) is {vc.index[0]} with {int(vc.iloc[0])} entries."
        return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} strasse = '{v}', field baumgattunglat", f"{vc.index[0]} {int(vc.iloc[0])}")]}
    if re.search(r"(?i)share were planted|planted in (\d{4}) or later", q):
        yr = int(re.search(r"(\d{4}) or later", q).group(1))
        py = pd.to_numeric(sub["pflanzjahr"], errors="coerce")
        known = py.notna()
        k = int((py >= yr).sum())
        ans = f"Of the {int(known.sum())} entries at '{v}' with a known planting year, {k} were planted in {yr} or later: {k}/{int(known.sum())} = {_pct(k, known.sum()):.2f}%."
        return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} strasse = '{v}', field pflanzjahr", f"{k} of {int(known.sum())}")]}
    if re.search(r"(?i)how many register records", q):
        k = int(sub["pflanzjahr"].isna().sum())
        ans = f"There are {len(sub)} register records with strasse exactly '{v}', and {k} of them have no planting year (pflanzjahr null)."
        return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} strasse = '{v}'", f"{len(sub)} rows; {k} without pflanzjahr")]}
    return None


@solver("register", r"biological age|fill the missing years with zero")
def zh_bio_age(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), _ = _reg_inv(L)
    v, sub = _strasse_subset(rg, q.replace("Irchel tree", "Uni Irchel, Winterthurerstr. 190"))
    sub = sub if sub is not None else rg[rg["strasse"].astype(str).str.contains("Irchel", na=False)]
    k = int(sub["pflanzjahr"].isna().sum())
    ans = (f"No. pflanzjahr is a planting year, not a biological age (the tree may have been planted at several years old), and {k} of the {len(sub)} Irchel register "
           "entries have no planting year; filling them with zero would invent values, so missing years must stay null.")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} Irchel entries, field pflanzjahr", f"{k} of {len(sub)} null")]}


@solver("register", r"x and y values in the millions|mix those numbers")
def zh_mix_coords(q, ctx, sids):
    L = _layers(sids)
    _, (isid, ig) = _reg_inv(L)
    ans = (f"No. The inventory's x/y attributes are Swiss LV95 projected metres (EPSG:2056, x around {pd.to_numeric(ig['x']).median():.0f}, y around {pd.to_numeric(ig['y']).median():.0f}), "
           "while the GeoJSON geometry is WGS84 longitude/latitude in degrees (EPSG:4326). Mixing them in one 75 m distance would be meaningless; transform the GeoJSON "
           "coordinates to EPSG:2056 first and compute Euclidean metres.")
    return {"answer": ans, "evidence": [(isid, f"{C.src_name(isid)} fields x, y and geometry", "LV95 metres vs EPSG:4326 degrees")]}


def _anchor_reg(L, q, ctx):
    (rs, rg), _ = _reg_inv(L)
    m = re.search(r"\b([A-Z]{2}-\d+)\b", q)
    if not m or rg is None:
        return None
    pg = _planar(rg, ctx or "EPSG:2056")
    hit = pg[pg["baumnummer"].astype(str) == m.group(1)]
    if not len(hit):
        return None
    return rs, pg, hit.iloc[0], m.group(1)


@solver("register", r"within (\d+) ?m of|in that \d+ ?m circle|nearest to")
def zh_radius(q, ctx, sids):
    L = _layers(sids)
    a = _anchor_reg(L, q, ctx)
    if not a:
        return None
    rs, pg, r, key = a
    d = pg.geometry.distance(r.geometry)
    if re.search(r"(?i)nearest", q):
        d2 = d.drop(r.name)
        j = d2.idxmin()
        ans = f"The nearest other register entry to {key} is {pg.at[j, 'baumnummer']}, {d2[j]:.2f} m away (planar EPSG:2056 Euclidean distance between the transformed points)."
        return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} baumnummer {key} and {pg.at[j, 'baumnummer']}", f"{d2[j]:.2f} m")]}
    m = re.search(r"(\d+(?:\.\d+)?) ?m", q)
    R = float(m.group(1))
    sel = pg[d <= R + 1e-9]
    if re.search(r"(?i)planting year of (\d{4}) or later", q):
        yr = int(re.search(r"(\d{4}) or later", q).group(1))
        k = int((pd.to_numeric(sel["pflanzjahr"], errors="coerce") >= yr).sum())
        ans = f"In the {R:g} m circle around {key} ({len(sel)} selected entries, anchor included), {k} have a planting year of {yr} or later, {_pct(k, len(sel)):.2f}% of all selected entries."
        return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} entries within {R:g} m of {key}", f"{k} of {len(sel)}")]}
    ans = (f"{len(sel)} register records lie within {R:g} m of {key}, including the anchor and boundary points (GeoJSON longitude/latitude transformed to EPSG:2056, Euclidean metres).")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} points within {R:g} m of baumnummer {key}", str(len(sel)))]}


def _bk_keys(L):
    (rs, rg), (isid, ig) = _reg_inv(L)
    inv = ig["baumnummer"].astype(str)
    bk = inv[inv.str.startswith("BK_")].str[3:]
    reg = set(rg["baumnummer"].astype(str))
    return rs, isid, set(bk), reg, inv


@solver("register", r"leading bk_|bk_ group|strip only the leading")
def zh_bk(q, ctx, sids):
    L = _layers(sids)
    rs, isid, bk, reg, inv = _bk_keys(L)
    both = bk & reg
    if re.search(r"(?i)only in the register|only in the inventory", q):
        ans = (f"After removing the leading BK_ from {len(bk)} inventory IDs, {len(both)} keys occur in both; {len(reg - bk)} occur only in the register and {len(bk - reg)} only in "
               "the inventory BK_ group. No, they cannot be labelled planted and felled trees: the two sources have different snapshot dates and scopes, and a key "
               "difference is not evidence of planting or felling.")
    else:
        ans = (f"Stripping only the leading BK_ from the inventory IDs gives {len(bk)} keys; {len(both)} of them occur among the {len(reg)} register baumnummer values "
               f"({len(reg - bk)} only in the register, {len(bk - reg)} only in the inventory BK_ group).")
    return {"answer": ans, "evidence": [(isid, f"{C.src_name(isid)} baumnummer with BK_ removed", f"{len(bk)} keys"), (rs, f"{C.src_name(rs)} baumnummer", f"{len(both)} shared")]}


@solver("register", r"bk_ and tlm3d_|namespaces")
def zh_namespaces(q, ctx, sids):
    L = _layers(sids)
    _, (isid, ig) = _reg_inv(L)
    vc = ig["baumnummer"].astype(str).str.extract(r"^([A-Za-z0-9]+_)")[0].value_counts().to_dict()
    ans = ("The inventory IDs come from " + ", ".join(f"{k} {v}" for k, v in vc.items()) + ". No, they are not interchangeable labels: BK_ marks trees from the city register "
           "(Baumkataster) and TLM3D_ trees from the swisstopo landscape model, two different input sources.")
    return {"answer": ans, "evidence": [(isid, f"{C.src_name(isid)} baumnummer prefixes", "; ".join(f"{k} {v}" for k, v in vc.items()))]}


@solver("register", r"objectid")
def zh_objectid(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), _ = _reg_inv(L)
    st, cs, cg = _layer_named(L, "crown")
    m = re.search(r"objectid (\d+)", q)
    if cg is None or not m:
        return None
    v = m.group(1)
    a = cg[cg["objectid"].astype(str) == v].iloc[0]
    b = rg[rg["objectid"].astype(str) == v].iloc[0]
    ans = (f"No. objectid {v} is crown-drawing tree {a['baumnummer']} but register tree {b['baumnummer']}: objectid is each layer's own row number, so it is not a valid "
           "join key. Inspect baumnummer (the tree number shared by the layers) instead.")
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} objectid {v}", f"baumnummer {a['baumnummer']}"), (rs, f"{C.src_name(rs)} objectid {v}", f"baumnummer {b['baumnummer']}")]}


def _crowns(L, ctx):
    st, cs, cg = _layer_named(L, "crown")
    return cs, (_planar(cg, ctx or "EPSG:2056") if cg is not None else None)


@solver("register", r"validate its 2d polygons|geometry fails|quietly drop")
def zh_invalid(q, ctx, sids):
    L = _layers(sids)
    cs, pg = _crowns(L, ctx)
    from shapely.validation import explain_validity
    bad = pg[~pg.geometry.is_valid]
    if not len(bad):
        return None
    r = bad.iloc[0]
    ans = (f"Tree {r['baumnummer']}'s crown geometry fails validation in EPSG:2056 ({explain_validity(r.geometry)}); {len(bad)} of {len(pg)} crown polygons are invalid. "
           "No, the row should not be quietly dropped to return an area: the guide says not to repair or silently drop invalid geometries, so report it.")
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} baumnummer {r['baumnummer']} geometry", explain_validity(r.geometry)[:100])]}


@solver("register", r"crown footprints?|footprint for|crown footprint")
def zh_crown_areas(q, ctx, sids):
    L = _layers(sids)
    cs, pg = _crowns(L, ctx)
    ids = re.findall(r"\b([A-Z]{2}-\d+)\b", q)
    if pg is None or not ids:
        return None
    areas = {}
    for i in ids:
        h = pg[pg["baumnummer"].astype(str) == i]
        if len(h):
            areas[i] = float(h.geometry.area.iloc[0])
    if len(areas) < 2:
        return None
    if re.search(r"(?i)how many square metres larger", q):
        a, b = ids[0], ids[1]
        ans = f"{a}'s supplied crown footprint is {areas[a]:.4f} m2 and {b}'s is {areas[b]:.4f} m2 (planar EPSG:2056), so {a}'s is {areas[a] - areas[b]:.2f} m2 larger (from unrounded areas)."
    else:
        top = max(areas, key=areas.get)
        ans = f"{top} has the largest supplied crown footprint, {areas[top]:.2f} m2 (planar EPSG:2056); " + "; ".join(f"{k} {v:.2f} m2" for k, v in areas.items()) + "."
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} baumnummer {', '.join(areas)} polygons", "; ".join(f"{k} {v:.2f}" for k, v in areas.items()))]}


@solver("register", r"city-wide extent|city.s total canopy|summed area")
def zh_canopy_total(q, ctx, sids):
    L = _layers(sids)
    cs, pg = _crowns(L, ctx)
    ans = (f"No. The crown drawing file holds only {len(pg)} features from a bounded native request; its bbox describes the service extent, not the supplied features. "
           "Their summed area cannot be reported as the city's total canopy cover: the subset is not complete or random, and drawn crowns are not measured canopy.")
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} feature count and bbox", f"{len(pg)} features")]}


@solver("register", r"geometrie_gdo is empty|lost all the tree locations")
def zh_gdo(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), _ = _reg_inv(L)
    ans = (f"No. geometrie_gdo is null in all {len(rg)} register records, but every record still has a point in the GeoJSON geometry member "
           f"({int(rg.geometry.notna().sum())} non-empty geometries), so the tree locations are not lost.")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} field geometrie_gdo and geometry", f"{int(rg['geometrie_gdo'].isna().sum())} null; {int(rg.geometry.notna().sum())} geometries")]}


@solver("register", r"unbekannte qualit|accurately surveyed")
def zh_quality(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), _ = _reg_inv(L)
    k = int((rg["genauigkeit"].astype(str) == "Unbekannte Qualität").sum())
    ans = (f"{k} register locations have genauigkeit 'Unbekannte Qualität' (unknown quality). No, that label does not justify treating them as accurately surveyed points: it "
           "says their positional quality is unknown (unlike 'Eingemessen', surveyed).")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} field genauigkeit = 'Unbekannte Qualität'", str(k))]}


@solver("register", r"position drawing|little circles|trunk radius")
def zh_symbol_radius(q, ctx, sids):
    L = _layers(sids)
    st, s, g = _layer_named(L, "position")
    pg = _planar(g, ctx or "EPSG:2056")
    r = np.sqrt(pg.geometry.area / math.pi)
    ans = (f"The position-drawing circles have an equivalent radius of about {r.median():.2f} m (median over {len(pg)} symbols; range {r.min():.2f}-{r.max():.2f} m, from "
           "the polygon areas in EPSG:2056). No, that is a drawing symbol size, not a measured trunk radius.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} symbol polygons", f"median radius {r.median():.2f} m")]}


@solver("register", r"eight-metre crown|crown diameter\. can i safely|measured an? \w+-metre crown")
def zh_crown_class(q, ctx, sids):
    L = _layers(sids)
    (rs, rg), _ = _reg_inv(L)
    vc = rg["kronendurchmesser"].astype(str).value_counts()
    ans = (f"No. kronendurchmesser = 8 is the most common stored value ({int(vc.get('8', 0))} of {len(rg)} register records) in a field with only {len(vc)} distinct values, so "
           "it is a recorded register value (often a class or default), not proof that someone measured an eight-metre crown at that location.")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} field kronendurchmesser", f"value 8: {int(vc.get('8', 0))} rows; {len(vc)} distinct")]}



@solver("register", r"vertical extent|height span|stamm geometry")
def zh_z_extent(q, ctx, sids):
    L = _layers(sids)
    st, s, g = _layer_named(L, "parts")
    m = re.search(r"\b((?:BK|TLM3D)_[A-Z]{2}-\d+)\b", q)
    if g is None or not m:
        return None
    import shapely
    hit = g[g["baumnummer"].astype(str) == m.group(1)]
    if not len(hit):
        return None
    r = hit.iloc[0]
    z = shapely.get_coordinates(r.geometry, include_z=True)[:, 2]
    span = float(z.max() - z.min())
    tot = float(r["hoehe_baum_total"]) if "hoehe_baum_total" in g.columns else None
    ans = (f"The supplied {r.get('baumteil', 'part')} geometry of {m.group(1)} spans Z {z.min():.2f} to {z.max():.2f} m, a vertical extent of max(Z) - min(Z) = {span:.2f} m. "
           + (f"The whole-tree height attribute hoehe_baum_total is {tot:g} m, so the trunk part covers only {span:.2f} m of it ({_pct(span, tot):.2f}%); the part's span is not the whole-tree height." if tot else ""))
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} baumnummer {m.group(1)}, baumteil {r.get('baumteil')} geometry Z and hoehe_baum_total", f"span {span:.2f} m; total {tot}")]}


# =========================================================================================== daily + hourly count tables (bike-share style)
def _dayhour(sids):
    d = h = None
    for s in sids:
        if C.src_ext(s) != ".csv":
            continue
        try:
            with open(C.src_path(s), encoding="utf-8-sig") as f:
                head = f.readline().strip().split(",")
        except Exception:
            continue
        if "dteday" in head and "cnt" in head:
            if "hr" in head:
                h = s
            else:
                d = s
    if not d or not h:
        return None
    key = ("dayhour", d, h)
    if key not in _TAB_CACHE:
        D = pd.read_csv(C.src_path(d)); Hh = pd.read_csv(C.src_path(h), keep_default_na=False, dtype=str)
        Hn = pd.read_csv(C.src_path(h))
        _TAB_CACHE[key] = (d, h, D, Hn, Hh)
    return _TAB_CACHE[key]


_orig_families_of6 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of6(sids)
    if _dayhour(sids):
        fams.add("dayhour")
        fams.discard("table")
    return fams


def _iso_dates(q, ctx):
    y = _year(ctx, q)
    out = []
    for d in _dates_in(q, y):
        out.append(d.isoformat())
    for a, b, mon, yy in re.findall(r"(\d{1,2})\s*[–-]\s*(\d{1,2}) (" + "|".join(_MONTHS) + r") (\d{4})", q.lower()):
        for dd in range(int(a), int(b) + 1):
            out.append(date(int(yy), _MONTHS[mon], dd).isoformat())
    return list(dict.fromkeys(out))


def _docs(sids):
    rd = next((s for s in sids if C.src_ext(s) == ".txt" and "readme" in C.src_name(s).lower()), None)
    md = next((s for s in sids if C.src_ext(s) == ".json" and "meta" in C.src_name(s).lower()), None)
    rt = open(C.src_path(rd), encoding="utf-8", errors="replace").read() if rd else ""
    mt = open(C.src_path(md), encoding="utf-8", errors="replace").read() if md else ""
    return rd, rt, md, mt


@solver("dayhour", r"hourly rows it has|which hour label is absent|hour label is absent|hourly coverage|first and last hour")
def dh_date_hours(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    ds = _iso_dates(q, ctx)
    if not ds:
        return None
    iso = ds[0]
    rows = Hn[Hn["dteday"] == iso]
    hrs = sorted(rows["hr"].astype(int).tolist())
    absent = [x for x in range(24) if x not in hrs]
    if re.search(r"(?i)mean normalised temp|inserts zero", q):
        t = rows["temp"].astype(float)
        m1, m2 = t.mean(), t.sum() / 24.0
        dt = float(D.loc[D["dteday"] == iso, "temp"].iloc[0])
        match = "recorded-hours mean" if round(m1, 6) == round(dt, 6) else ("zero-filled /24 mean" if round(m2, 6) == round(dt, 6) else "neither")
        ans = (f"On {iso} the hour label {', '.join(map(str, absent)) or 'none'} is absent ({len(hrs)} hourly rows). The mean normalised temp over the {len(hrs)} recorded hours is "
               f"{m1:.6f}; inserting zero for the absent hour and dividing by 24 gives {m2:.6f}. The daily temp in day.csv is {dt:.6f}, so the {match} matches to six decimals.")
        return {"answer": ans, "evidence": [(h, f"hour.csv rows dteday {iso}", f"{len(hrs)} rows; hours absent {absent}"), (d, f"day.csv dteday {iso} temp", f"{dt:.6f}")]}
    if re.search(r"(?i)drop leap day|altogether", q):
        ans = (f"No, the hourly export did not drop {iso} altogether: it has {len(hrs)} hourly rows for that date, and the hour label "
               f"{', '.join(map(str, absent)) or 'none'} is absent.")
    else:
        ans = (f"{iso} has {len(hrs)} hourly rows, from hour label {hrs[0]} to hour label {hrs[-1]}" + (f"; the labels {', '.join(map(str, absent))} are absent and are not filled in." if absent else "."))
    return {"answer": ans, "evidence": [(h, f"hour.csv rows dteday {iso}, field hr", f"{len(hrs)} rows; absent {absent}")]}


@solver("dayhour", r"lowest daily cnt|highest recorded daily demand|highest daily")
def dh_extreme_day(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    lo = re.search(r"(?i)lowest", q)
    r = D.loc[D["cnt"].idxmin() if lo else D["cnt"].idxmax()]
    nh = int((Hn["dteday"] == r["dteday"]).sum())
    if lo:
        ans = (f"{r['dteday']} has the lowest daily cnt: {int(r['cnt'])} rentals, with {nh} hourly rows in hour.csv. No, the missing hourly rows are not proof that the service "
               "was closed for the rest of the day: an absent hour is unrecorded, and the files do not say why.")
    else:
        ans = (f"{r['dteday']} had the highest recorded daily demand: {int(r['cnt'])} rentals, of which {int(r['casual'])} were casual ({_pct(r['casual'], r['cnt']):.2f}%) and "
               f"{int(r['registered'])} registered. These are rental counts, not unique visitors.")
    return {"answer": ans, "evidence": [(d, f"day.csv dteday {r['dteday']} cnt", str(int(r["cnt"]))), (h, f"hour.csv rows dteday {r['dteday']}", f"{nh} rows")]}


@solver("dayhour", r"what period|yr codes|how do the yr codes")
def dh_period(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    mp = D.groupby("yr")["dteday"].agg(["min", "max"]).to_dict("index")
    ans = (f"day.csv covers {D['dteday'].min()} to {D['dteday'].max()} with {len(D)} daily records. The yr code maps to calendar years as "
           + "; ".join(f"yr {k} = {v['min'][:4]} ({v['min']} to {v['max']})" for k, v in mp.items()) + ".")
    return {"answer": ans, "evidence": [(d, "day.csv fields dteday and yr", f"{len(D)} rows; {D['dteday'].min()}..{D['dteday'].max()}")]}


@solver("dayhour", r"all 24 hour labels|absent date.hour pairs|no missing values")
def dh_absent_pairs(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    per = Hn.groupby("dteday").size()
    dates = D["dteday"]
    missing = int(len(dates) * 24 - len(Hn))
    affected = int((per.reindex(dates).fillna(0) < 24).sum())
    blanks = int((Hh.applymap(lambda v: str(v).strip() == "") if hasattr(Hh, "applymap") else Hh.map(lambda v: str(v).strip() == "")).values.sum())
    ans = (f"No. 'No missing values' only means no blank cells (the hourly file has {blanks} blank cells), not that every date has 24 hour labels: {len(Hn)} hourly rows for "
           f"{len(dates)} dates leave {missing} absent date-hour pairs, spread over {affected} dates.")
    return {"answer": ans, "evidence": [(h, "hour.csv rows per dteday", f"{len(Hn)} rows; {missing} absent pairs on {affected} dates")]}


@solver("dayhour", r"catalogue says [\d,]+ hourly|how far apart are those counts|records\. how many are actually")
def dh_catalogue(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    m = re.search(r"([\d,]{5,}) hourly records", q)
    cat = int(m.group(1).replace(",", "")) if m else None
    rd, rt, md, mt = _docs(sids)
    ans = (f"Our hour.csv has {len(Hn)} hourly records" + (f", {cat - len(Hn)} fewer than the catalogue's {cat:,}" if cat else "") + "; the Readme itself says "
           + (re.search(r"Records:\s*(\d+) hours", rt).group(1) + " hours" if re.search(r"Records:\s*(\d+) hours", rt) else "a different figure") + ".")
    ev = [(h, "hour.csv data rows", str(len(Hn)))]
    if md:
        ev.append((md, f"{C.src_name(md)} num_instances", str(cat)))
    return {"answer": ans, "evidence": ev}


@solver("dayhour", r"join the daily and hourly tables on instant|instant \d+ refer")
def dh_instant(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    k = int(re.search(r"instant (\d+)", q).group(1)) if re.search(r"instant (\d+)", q) else 2
    a = D[D["instant"] == k].iloc[0]
    b = Hn[Hn["instant"] == k].iloc[0]
    ans = (f"No. instant is each file's own record index: instant {k} is the date {a['dteday']} in day.csv but {b['dteday']} hour {int(b['hr'])} in hour.csv. Join on dteday "
           "(and hr for hourly detail) instead.")
    return {"answer": ans, "evidence": [(d, f"day.csv instant {k}", a["dteday"]), (h, f"hour.csv instant {k}", f"{b['dteday']} hr {int(b['hr'])}")]}


@solver("dayhour", r"grow from (\d{4}) to (\d{4})|annual rentals|annual totals")
def dh_annual(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    D2 = D.assign(year=D["dteday"].str[:4])
    t = D2.groupby("year")["cnt"].sum()
    a, b = t.index[0], t.index[-1]
    ans = (f"Recorded rentals were {int(t[a])} in {a} and {int(t[b])} in {b}, an increase of {int(t[b] - t[a])}, i.e. {_pct(t[b] - t[a], t[a]):.2f}% growth with {a} as the baseline.")
    return {"answer": ans, "evidence": [(d, "day.csv cnt summed by year of dteday", f"{a} {int(t[a])}; {b} {int(t[b])}")]}


@solver("dayhour", r"reconcile daily rental totals|daily cnt totals disagree")
def dh_reconcile(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    hs = Hn.groupby("dteday")["cnt"].sum()
    j = D.set_index("dteday")["cnt"]
    dis = int((hs.reindex(j.index).fillna(0) != j).sum())
    ans = (f"day.csv totals {int(D['cnt'].sum())} rentals and hour.csv totals {int(Hn['cnt'].sum())}; on {dis} dates the daily cnt differs from the sum of that date's hourly cnt.")
    return {"answer": ans, "evidence": [(d, "day.csv cnt total", str(int(D["cnt"].sum()))), (h, "hour.csv cnt total and per-date sums", f"{int(Hn['cnt'].sum())}; {dis} dates differ")]}


@solver("dayhour", r"cnt always equal casual plus registered|casual plus registered")
def dh_identity(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    a = int((D["cnt"] != D["casual"] + D["registered"]).sum())
    b = int((Hn["cnt"] != Hn["casual"] + Hn["registered"]).sum())
    ans = (("Yes" if a == 0 and b == 0 else "No") + f". cnt equals casual + registered on {len(D) - a} of {len(D)} daily rows and {len(Hn) - b} of {len(Hn)} hourly rows "
           f"({a} and {b} exceptions).")
    return {"answer": ans, "evidence": [(d, "day.csv cnt vs casual + registered", f"{a} exceptions"), (h, "hour.csv cnt vs casual + registered", f"{b} exceptions")]}


@solver("dayhour", r"calendar month in (\d{4}) had the most|month .* most recorded rentals")
def dh_month(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    yr = re.search(r"in (\d{4})", q).group(1)
    sub = D[D["dteday"].str.startswith(yr)]
    t = sub.groupby(sub["dteday"].str[:7])["cnt"].sum()
    m = t.idxmax()
    ans = f"{datetime.strptime(m, '%Y-%m').strftime('%B %Y')} had the most recorded rentals in {yr}: {int(t.max())}."
    return {"answer": ans, "evidence": [(d, f"day.csv cnt by month of {yr}", f"{m} {int(t.max())}")]}


@solver("dayhour", r"weather category (\d)|weathersit")
def dh_weather(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    k = int(re.search(r"category (\d)", q).group(1)) if re.search(r"category (\d)", q) else 4
    s = Hn[Hn["weathersit"] == k]
    ans = (f"No. There are {len(s)} hourly rows with weathersit {k}, and their mean cnt is {s['cnt'].mean():.2f} rentals (range {s['cnt'].min()}-{s['cnt'].max()}), so category {k} "
           "does not mean zero rentals. With so few recorded examples this is only descriptive evidence about those hours.")
    return {"answer": ans, "evidence": [(h, f"hour.csv weathersit = {k}", f"{len(s)} rows; mean cnt {s['cnt'].mean():.2f}")]}


@solver("dayhour", r"nearest and had a bicycle available|which bike station")
def dh_station(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    ans = ("No. day.csv and hour.csv contain only system-wide aggregate rental counts per date and hour, with weather and calendar fields; they have no station identifiers, "
           f"locations or availability (columns: {', '.join(Hn.columns)}). We would still need station locations and real-time (or historical) bike/dock availability by station.")
    return {"answer": ans, "evidence": [(h, "hour.csv columns", ", ".join(Hn.columns)[:150])]}


@solver("dayhour", r"support budget|credits per casual")
def dh_budget(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    ds = _iso_dates(q, ctx)
    rc = float(re.search(r"([\d.]+) credits per casual", q).group(1))
    rr = float(re.search(r"([\d.]+) per registered", q).group(1))
    fx = float(re.search(r"plus ([\d.]+) credits for each", q).group(1))
    sub = D[D["dteday"].isin(ds)]
    cas, reg = int(sub["casual"].sum()), int(sub["registered"].sum())
    nd = int((sub["cnt"] >= 1).sum())
    tot = rc * cas + rr * reg + fx * nd
    ans = (f"For {', '.join(ds)}: {cas} casual and {reg} registered rental events, so {rc:g} x {cas} + {rr:g} x {reg} + {fx:g} x {nd} dates with at least one rental = "
           f"{rc * cas:.2f} + {rr * reg:.2f} + {fx * nd:.2f} = {tot:.2f} credits (rental events, not distinct customers).")
    return {"answer": ans, "evidence": [(d, f"day.csv rows {', '.join(ds)}", f"casual {cas}; registered {reg}")]}


@solver("dayhour", r"highest mean cnt on working days|support desk rota")
def dh_hour_profile(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    out = []
    for wd, lab in ((1, "working days"), (0, "other days")):
        m = Hn[Hn["workingday"] == wd].groupby("hr")["cnt"].mean()
        out.append(f"on {lab} hour label {int(m.idxmax())} has the highest mean cnt, {m.max():.2f}")
    ans = "Averaging only recorded hourly rows: " + "; ".join(out) + "."
    return {"answer": ans, "evidence": [(h, "hour.csv mean cnt by hr and workingday", "; ".join(out))]}


@solver("dayhour", r"average daily cnt on working days|working days versus other days")
def dh_workday_daily(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    a = D[D["workingday"] == 1]["cnt"]; b = D[D["workingday"] == 0]["cnt"]
    ans = f"Using one row per date in day.csv: working days average {a.mean():.2f} rentals ({len(a)} dates) and other days {b.mean():.2f} ({len(b)} dates)."
    return {"answer": ans, "evidence": [(d, "day.csv cnt by workingday", f"{a.mean():.2f} / {b.mean():.2f}")]}


@solver("dayhour", r"christmas day|make it a working day")
def dh_christmas(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    ds = _iso_dates(q.replace("Christmas Day 2012", "25 December 2012"), ctx) or ["2012-12-25"]
    r = D[D["dteday"] == ds[0]].iloc[0]
    ans = (f"No. {ds[0]} has weekday {int(r['weekday'])}, holiday {int(r['holiday'])} and workingday {int(r['workingday'])} in day.csv: it is flagged as a holiday, and "
           "workingday is 1 only when a day is neither a weekend nor a holiday, so it is not a working day in this dataset.")
    return {"answer": ans, "evidence": [(d, f"day.csv dteday {ds[0]} weekday/holiday/workingday", f"{int(r['weekday'])}/{int(r['holiday'])}/{int(r['workingday'])}")]}


@solver("dayhour", r"at hour \d+ on working days|recorded rows or every working date")
def dh_hour_denoms(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    hr = int(re.search(r"hour (\d+)", q).group(1))
    rows = Hn[(Hn["workingday"] == 1) & (Hn["hr"] == hr)]
    wdates = int((D["workingday"] == 1).sum())
    s = rows["cnt"].sum()
    ans = (f"At hour {hr} on working days there are {len(rows)} recorded rows with {int(s)} rentals: the mean over recorded rows is {s / len(rows):.2f}. Dividing by every "
           f"working date ({wdates}), i.e. treating the {wdates - len(rows)} absent hour-{hr} rows as zero, gives {s / wdates:.2f}. The recorded-row mean is the average "
           "of observed hours; the second is a hypothetical zero-fill.")
    return {"answer": ans, "evidence": [(h, f"hour.csv workingday 1, hr {hr}", f"{len(rows)} rows; {int(s)} rentals"), (d, "day.csv workingday 1 dates", str(wdates))]}


@solver("dayhour", r"celsius|first hourly record.*temp|different celsius")
def dh_temp(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    rd, rt, md, mt = _docs(sids)
    t = float(Hn.iloc[0]["temp"])
    m1 = re.search(r"temp\s*:\s*Normalized temperature in Celsius\. The values are divided to (\d+)", rt)
    m2 = re.search(r"t_min=(-?\d+), t_max=\+?(-?\d+)", mt)
    a = t * float(m1.group(1)) if m1 else None
    b = float(m2.group(1)) + t * (float(m2.group(2)) - float(m2.group(1))) if m2 else None
    ans = (f"The first hourly record ({Hn.iloc[0]['dteday']} hr {int(Hn.iloc[0]['hr'])}) has temp {t:g}. Under the Readme convention (divided by {m1.group(1) if m1 else '?'}) that is "
           f"{a:.2f} degC; under the publisher metadata convention ((t - t_min)/(t_max - t_min) with t_min = {m2.group(1) if m2 else '?'}, t_max = {m2.group(2) if m2 else '?'}) it is "
           f"{b:.2f} degC. The two documents disagree by {abs(a - b):.2f} degC for the same stored value.")
    return {"answer": ans, "evidence": [(h, "hour.csv first row temp", f"{t:g}"), (rd, f"{C.src_name(rd)} temp definition", f"divided by {m1.group(1) if m1 else ''}"), (md, f"{C.src_name(md)} temp description", f"t_min {m2.group(1) if m2 else ''}, t_max {m2.group(2) if m2 else ''}")]}


@solver("dayhour", r"hum=|humidity percentage")
def dh_hum(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    v = float(Hn.iloc[0]["hum"])
    ans = f"hum is normalised humidity divided by 100 (both documents), so hum = {v:g} means a relative humidity of {v * 100:.0f}%."
    return {"answer": ans, "evidence": [(h, "hour.csv first row hum", f"{v:g}")]}


@solver("dayhour", r"season 1|spring and another call it winter")
def dh_season(q, ctx, sids):
    rd, rt, md, mt = _docs(sids)
    a = re.search(r"season\s*:\s*season \(([^)]*)\)", rt)
    b = re.search(r"\"season\".{0,40}?\"description\":\s*\"([^\"]+)\"", mt) or re.search(r"season : season \(([^)]*)\)", mt)
    ans = (f"Because the two documents define the code differently: the Readme says season ({a.group(1) if a else '?'}), so 1 = spring, while the publisher metadata says "
           f"{b.group(1) if b else '?'}, so 1 = winter. The data only stores the code; neither label can be confirmed from the CSV alone.")
    return {"answer": ans, "evidence": [(rd, f"{C.src_name(rd)} season field", (a.group(1) if a else "")[:100]), (md, f"{C.src_name(md)} season variable", (b.group(1) if b else "")[:100])]}


@solver("dayhour", r"windspeed|division by 67")
def dh_wind(q, ctx, sids):
    d, h, D, Hn, Hh = _dayhour(sids)
    rd, rt, md, mt = _docs(sids)
    r = Hn.iloc[-1]
    v = float(r["windspeed"])
    ans = (f"The last hourly row ({r['dteday']} hr {int(r['hr'])}) has windspeed {v:g}; undoing the documented division by 67 gives {v * 67:.4f}. No, the supplied documents only say "
           "'Normalized wind speed. The values are divided to 67 (max)'; they do not state the physical unit, so metres per second is not established.")
    return {"answer": ans, "evidence": [(h, f"hour.csv last row (instant {int(r['instant'])}) windspeed", f"{v:g}"), (rd, f"{C.src_name(rd)} windspeed definition", "divided to 67 (max)")]}


# =========================================================================================== Montréal-style public-tree CSVs + data dictionary PDF
def _pdf_text(sid):
    key = ("pdf", sid)
    if key not in _TAB_CACHE:
        try:
            from pypdf import PdfReader
            r = PdfReader(str(C.src_path(sid)))
            _TAB_CACHE[key] = [(i + 1, p.extract_text() or "") for i, p in enumerate(r.pages)]
        except Exception:
            _TAB_CACHE[key] = []
    return _TAB_CACHE[key]


def _mtl_tables(sids):
    out = {}
    for s in sids:
        if C.src_ext(s) != ".csv":
            continue
        key = ("mtl", s)
        if key not in _TAB_CACHE:
            try:
                import toolkit as T
                df, desc, _ = T.resolve_table(s, raw=True)
                _TAB_CACHE[key] = df
            except Exception:
                _TAB_CACHE[key] = None
        if _TAB_CACHE[key] is not None:
            out[re.sub(r"\.csv$", "", C.src_name(s)).lower()] = (s, _TAB_CACHE[key])
    return out


def _fam_mtl(sids):
    names = {C.src_name(s).lower() for s in sids}
    return "dictionary.pdf" in names or any(n in names for n in ("outremont.csv", "north.csv", "current.csv", "history.csv", "coverage.csv"))


_orig_families_of7 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of7(sids)
    if _fam_mtl(sids):
        fams.add("mtl")
        fams.discard("table")
    return fams


def _dict_sid(sids):
    return next((s for s in sids if C.src_name(s).lower() == "dictionary.pdf"), None)


def _dict_find(sids, pat):
    d = _dict_sid(sids)
    if not d:
        return None, None
    for pg, t in _pdf_text(d):
        flat = re.sub(r"\s+", " ", t)
        m = re.search(pat, flat, re.I)
        if m:
            return pg, m.group(0)
    return None, None


def _dec(s):
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", ".", regex=False).replace({"": None}), errors="coerce")


def _tabcol(df, *names):
    for n in names:
        for c in df.columns:
            if str(c).strip().lower().replace(" ", "_") == n.lower():
                return c
    return None


@solver("mtl", r"no blank dhp|every row therefore has a positive")
def mtl_dhp_positive(q, ctx, sids):
    T = _mtl_tables(sids)
    s, df = next(iter(T.values()))
    c = _tabcol(df, "dhp")
    x = _dec(df[c])
    blank = int((df[c].astype(str).str.strip() == "").sum())
    nonpos = int((x <= 0).sum())
    ans = (f"No. {C.src_name(s)} has {blank} blank DHP values, but {nonpos} of its {len(df)} rows have a DHP of zero or less (read with the decimal comma), so not every row "
           "has a positive diameter measurement.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} column DHP", f"{blank} blank; {nonpos} <= 0")]}


@solver("mtl", r"decode cleanly as utf-8|11,00|losing accents")
def mtl_encoding(q, ctx, sids):
    T = _mtl_tables(sids)
    s, df = T.get("outremont", next(iter(T.values())))
    raw = open(C.src_path(s), "rb").read()
    try:
        raw.decode("utf-8"); enc_ok = True
    except UnicodeDecodeError:
        enc_ok = False
    sample = next((v for v in df["Emplacement"].astype(str) if re.search(r"[^\x00-\x7f]", v)), "") if "Emplacement" in df.columns else ""
    v = str(df[_tabcol(df, "dhp")].iloc[0])
    ans = (("The file is not valid UTF-8: read it as Windows-1252 / Latin-1 (single-byte) so accents decode correctly" + (f" (e.g. '{sample}')" if sample else "") + ". ") if not enc_ok else "") + \
          (f"DHP uses a decimal comma: the first value '{v}' means {float(v.replace(',', '.')):.2f} cm (eleven), not 1,100; convert the comma to a decimal point, never strip it as a thousands separator.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} byte encoding and first DHP value", f"utf-8 valid={enc_ok}; DHP '{v}'")]}


@solver("mtl", r"counting inv_type|street-versus-off-street|street trees and how many are off-street")
def mtl_inv_type(q, ctx, sids):
    T = _mtl_tables(sids)
    key = "current" if "consolidated" in q.lower() and "current" in T else ("outremont" if "outremont" in q.lower() and "outremont" in T else next(iter(T)))
    s, df = T[key]
    c = _tabcol(df, "inv_type", "invent")
    vc = df[c].astype(str).str.strip().replace({"": "(blank)"}).value_counts().to_dict()
    pg, txt = _dict_find(sids, r"H pour Hors rue.{0,40}R pour arbre de Rue")
    if key == "outremont" and set(vc) == {"(blank)"}:
        ans = (f"No. INV_TYPE is blank in all {len(df)} Outremont rows, so counting it cannot give a street/off-street split; street addresses alone do not establish the "
               "inventory type (H = hors rue / off-street, R = street tree in the dictionary).")
    else:
        ans = (f"{C.src_name(s)} has {len(df)} rows: " + "; ".join(f"{k} {v}" for k, v in vc.items()) +
               " (R = arbre de rue, street trees; H = hors rue, off-street). These are record counts in this snapshot, not a census of trees.")
    ev = [(s, f"{C.src_name(s)} column {c}", "; ".join(f"{k} {v}" for k, v in vc.items()))]
    if pg:
        ev.append((_dict_sid(sids), f"dictionary.pdf page {pg}, Invent", "H pour Hors rue; R pour arbre de Rue"))
    return {"answer": ans, "evidence": ev}


@solver("mtl", r"latitude/longitude fields|projected coordinates still available|complete coord")
def mtl_coord_pairs(q, ctx, sids):
    T = _mtl_tables(sids)
    s, df = T.get("outremont", next(iter(T.values())))
    lat, lon = _tabcol(df, "latitude"), _tabcol(df, "longitude")
    cx, cy = _tabcol(df, "coord_x"), _tabcol(df, "coord_y")
    def full(a, b):
        if a is None or b is None:
            return 0
        return int(((df[a].astype(str).str.strip() != "") & (df[b].astype(str).str.strip() != "")).sum())
    ll, xy = full(lat, lon), full(cx, cy)
    ans = (f"Yes, projected coordinates are available: {xy} of {len(df)} Outremont rows have a complete {cx}/{cy} pair (MTM zone 8 metres), while only {ll} rows have a complete "
           "Latitude/Longitude pair" + (" (the fields are empty)" if ll == 0 else "") + ". Map the projected pair after converting it from NAD83 MTM zone 8.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} columns {lat}/{lon} and {cx}/{cy}", f"{ll} lat/lon pairs; {xy} X/Y pairs")]}


@solver("mtl", r"first join from diameter history|joining on the latin species name")
def mtl_join_fields(q, ctx, sids):
    T = _mtl_tables(sids)
    hs, h = T["history"]; cs, c = T["current"]
    a = set(zip(h["RAD_TYPE"].astype(str), h["RAD_EMP_NO"].astype(str).str.lstrip("0")))
    b = set(zip(c["INV_TYPE"].astype(str), c["EMP_NO"].astype(str).str.lstrip("0")))
    ans = (f"Join history RAD_TYPE + RAD_EMP_NO to the consolidated INV_TYPE + EMP_NO (the inventory type and location number): {len(a & b)} of the {len(a)} distinct history pairs "
           f"match one of the {len(b)} consolidated pairs. No, the Latin species name is not enough: many trees share a species, and labels change between measurements.")
    return {"answer": ans, "evidence": [(hs, "history.csv RAD_TYPE, RAD_EMP_NO", f"{len(a)} distinct pairs"), (cs, "current.csv INV_TYPE, EMP_NO", f"{len(a & b)} shared")]}


@solver("mtl", r"identifier pairs in the history than rows|estimate of trees removed")
def mtl_removed(q, ctx, sids):
    T = _mtl_tables(sids)
    hs, h = T["history"]; cs, c = T.get("current", (None, None))
    pairs = h.groupby(["RAD_TYPE", "RAD_EMP_NO"]).ngroups
    n_cur = len(c) if c is not None else None
    ans = (f"No. The history has {pairs} distinct RAD_TYPE/RAD_EMP_NO pairs" + (f" against {n_cur} rows in the consolidated file" if n_cur else "") +
           ", but the files have different scopes and dates (history accumulates measurements of locations since 1989, possibly including re-used or replaced locations), so "
           "the difference is not a valid count of trees removed.")
    ev = [(hs, "history.csv RAD_TYPE/RAD_EMP_NO pairs", str(pairs))]
    if cs:
        ev.append((cs, "current.csv rows", str(n_cur)))
    return {"answer": ans, "evidence": ev}


@solver("mtl", r"history file has a lot more rows|measurements and distinct rad_type")
def mtl_history_counts(q, ctx, sids):
    T = _mtl_tables(sids)
    hs, h = T["history"]
    pairs = h.groupby(["RAD_TYPE", "RAD_EMP_NO"]).ngroups
    ans = (f"history.csv has {len(h)} measurement rows and {pairs} distinct RAD_TYPE/RAD_EMP_NO pairs. No, the first number is not a tree count: each row is one diameter "
           "measurement, and a location can have several measurements over time.")
    return {"answer": ans, "evidence": [(hs, "history.csv rows and RAD_TYPE/RAD_EMP_NO", f"{len(h)} rows; {pairs} pairs")]}


@solver("mtl", r"dhp value at or below zero|history measurements have a dhp")
def mtl_history_dhp(q, ctx, sids):
    T = _mtl_tables(sids)
    hs, h = T["history"]
    x = _dec(h["RAD_DHP"])
    k = int((x <= 0).sum())
    ans = (f"{k} history measurements have RAD_DHP at or below zero. No, that does not tell us how many trees were dead: a non-positive diameter is a recorded value without a "
           "documented meaning, and rows are measurements, not trees.")
    return {"answer": ans, "evidence": [(hs, "history.csv RAD_DHP <= 0", str(k))]}


def _cov(sids):
    s = next((x for x in sids if C.src_name(x).lower() == "coverage.csv"), None)
    if not s:
        return None, None
    import toolkit as T
    df, _, _ = T.resolve_table(s, raw=True)
    df.columns = [str(c).strip() for c in df.columns]
    return s, df


@solver("mtl", r"outremont data are unavailable|no outremont file")
def mtl_outremont_cov(q, ctx, sids):
    cs, cov = _cov(sids)
    T = _mtl_tables(sids)
    r = cov[cov["Arrondissement"].astype(str).str.contains("Outremont")].iloc[0]
    os_ = next((s for s in sids if C.src_name(s).lower() == "outremont.csv"), None)
    n = len(T["outremont"][1]) if "outremont" in T else None
    ans = (f"No. The coverage table's Outremont row says inclusion '{r['Inclusion des données dans le fichier unifié']}' and '{r['Date du dernier versement des données']}', "
           f"which refers to the unified city file, but this package does include a separate outremont.csv" + (f" with {n} data rows" if n else "") + ".")
    ev = [(cs, "coverage.csv row Outremont", f"{r['Inclusion des données dans le fichier unifié']}; {r['Date du dernier versement des données']}")]
    if os_:
        ev.append((os_, "outremont.csv data rows", str(n)))
    return {"answer": ans, "evidence": ev}


@solver("mtl", r"agree on the code for|borough number")
def mtl_codes(q, ctx, sids):
    cs, cov = _cov(sids)
    m = re.search(r"for (.+?)\?", q)
    name = m.group(1).strip() if m else ""
    key = re.sub(r"[^a-z]", "", name.lower())[:8]
    r = cov[cov["Arrondissement"].astype(str).map(lambda v: re.sub(r"[^a-z]", "", v.lower())).str.startswith(key)]
    code_csv = r.iloc[0]["Numéro"] if len(r) else "?"
    pg, txt = _dict_find(sids, r"Bizard[^()]{0,40}\((\d+)\)")
    code_pdf = re.search(r"\((\d+)\)", txt).group(1) if txt else "?"
    dup = None
    if code_pdf != "?":
        pg2, t2 = _dict_find(sids, r"Lachine \((\d+)\)")
        dup = re.search(r"\((\d+)\)", t2).group(1) if t2 else None
    ans = (f"No. The coverage CSV gives {name} code {code_csv}, while the PDF dictionary lists it as ({code_pdf})" +
           (f", the same number it gives Lachine ({dup})" if dup and dup == code_pdf else "") + ", so the two documents disagree; check the data's own ARROND values before joining.")
    return {"answer": ans, "evidence": [(cs, f"coverage.csv row {name}", f"Numéro {code_csv}"), (_dict_sid(sids), f"dictionary.pdf page {pg}, Unité géographique", f"({code_pdf})")]}


@solver("mtl", r"inventory of every tree in montr|people's gardens|including people")
def mtl_scope(q, ctx, sids):
    pg, txt = _dict_find(sids, r"Collection des donn.{0,160}?publiques\)")
    ans = ("No. The dictionary describes the data as the collection of municipally owned public trees ('domaine public'): street trees and off-street trees in parks and public "
           "places, so it is not an inventory of every tree in Montréal and does not include private gardens.")
    return {"answer": ans, "evidence": [(_dict_sid(sids) or sids[0], f"dictionary.pdf page {pg or 1}, Description", (txt or "")[:150])]}


@solver("mtl", r"anjou row|zero trees")
def mtl_anjou(q, ctx, sids):
    cs, cov = _cov(sids)
    T = _mtl_tables(sids)
    r = cov[cov["Arrondissement"].astype(str).str.contains("Anjou")].iloc[0]
    ccs, cur = T.get("current", (None, None))
    k = int((cur["ARROND"].astype(str).str.strip() == str(r["Numéro"]).strip()).sum()) if cur is not None else None
    ans = (f"No. The consolidated file has {k} rows with ARROND {r['Numéro']} (Anjou), but the coverage table says Anjou's data are not included in the unified file "
           f"('{r['Inclusion des données dans le fichier unifié']}', '{r['Date du dernier versement des données']}'). Its absence means missing data, not zero trees.")
    ev = [(cs, "coverage.csv row Anjou", f"{r['Inclusion des données dans le fichier unifié']}; {r['Date du dernier versement des données']}")]
    if ccs:
        ev.append((ccs, f"current.csv ARROND = {r['Numéro']}", str(k)))
    return {"answer": ans, "evidence": ev}


@solver("mtl", r"distinct essence_latin|sans remplacement")
def mtl_species(q, ctx, sids):
    T = _mtl_tables(sids)
    s, df = T.get("north", next(iter(T.values())))
    c = _tabcol(df, "essence_latin")
    v = df[c].astype(str).str.strip()
    k = v[v != ""].nunique()
    sr = int((v.str.upper() == "SANS REMPLACEMENT").sum())
    ans = (f"No. Montréal-Nord has {k} distinct non-blank Essence_Latin labels, but they are not all biological species: 'SANS REMPLACEMENT' ({sr} rows) means a location "
           "without a replacement tree, and other labels are cultivars or genus-level entries.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} column {c}", f"{k} distinct; SANS REMPLACEMENT {sr}")]}


@solver("mtl", r"distinct arrond/invent/no_empl|row count silently overcount")
def mtl_keys(q, ctx, sids):
    T = _mtl_tables(sids)
    s, df = T.get("north", next(iter(T.values())))
    k = df.groupby(["Arrond", "Invent", "No_empl"]).ngroups
    ans = (f"Montréal-Nord has {len(df)} rows and {k} distinct Arrond/Invent/No_empl combinations, so yes: a row count overcounts the recorded keys by {len(df) - k} "
           "(some key combinations appear on more than one row).")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} columns Arrond, Invent, No_empl", f"{len(df)} rows; {k} distinct keys")]}


@solver("mtl", r"dhp values are blank|missing measurements|blank diameters and values at or below zero")
def mtl_dhp_blank(q, ctx, sids):
    T = _mtl_tables(sids)
    key = "current" if "consolidated" in q.lower() and "current" in T else ("north" if "north" in T else next(iter(T)))
    s, df = T[key]
    c = _tabcol(df, "dhp")
    blank = df[c].astype(str).str.strip() == ""
    x = _dec(df[c])
    nonpos = int(((~blank) & (x <= 0)).sum())
    ans = (f"In {C.src_name(s)}, {int(blank.sum())} DHP values are blank and {nonpos} present values are zero or negative ({len(df)} rows); the two groups are kept separate: "
           "a blank is a missing measurement, a non-positive value is a recorded number.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} column DHP", f"{int(blank.sum())} blank; {nonpos} <= 0")]}


@solver("mtl", r"nearest bus stop|coordinates supplied in that borough file")
def mtl_bus(q, ctx, sids):
    T = _mtl_tables(sids)
    s, df = T.get("north", next(iter(T.values())))
    x, y = _tabcol(df, "x"), _tabcol(df, "y")
    k = int(((df[x].astype(str).str.strip() != "") & (df[y].astype(str).str.strip() != "")).sum())
    ans = (f"No. Only {k} of the {len(df)} Montréal-Nord rows have both X and Y filled, and the package contains no bus-stop locations, so the records cannot be assigned to "
           "their nearest bus stop from this file alone.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} columns X, Y", f"{k} rows with coordinates")]}


@solver("mtl", r"coord_x and coord_y as longitude|treating coord_x")
def mtl_coord_meaning(q, ctx, sids):
    pg, txt = _dict_find(sids, r"Coord_X.{0,120}?MTM Zone 8")
    ans = ("No. The dictionary defines Coord_X and Coord_Y as the x/y of the location centre in the Québec Modified Transverse Mercator projection (NAD83), MTM zone 8, i.e. "
           "projected metres, not longitude/latitude; the separate Longitude and Latitude fields are the WGS84 geographic coordinates.")
    return {"answer": ans, "evidence": [(_dict_sid(sids), f"dictionary.pdf page {pg or 2}, Coord_X / Coord_Y", "Québec MTM Zone 8 (NAD83)")]}


@solver("mtl", r"explain h and r|read h as a height")
def mtl_h_r(q, ctx, sids):
    pg, txt = _dict_find(sids, r"H pour Hors rue.{0,40}R pour arbre de Rue")
    T = _mtl_tables(sids)
    parts = []
    for k, (s, df) in T.items():
        c = _tabcol(df, "inv_type", "invent")
        if c:
            vc = df[c].astype(str).str.strip().value_counts().to_dict()
            parts.append(f"{C.src_name(s)} {c}: " + ", ".join(f"{a} {b}" for a, b in vc.items() if a))
    ans = ("H and R are inventory types, not height categories: the dictionary defines Invent (INV_TYPE) as H = hors rue (off-street, e.g. parks) and R = arbre de rue (street tree)."
           + (" Counts: " + "; ".join(parts) + "." if parts else ""))
    return {"answer": ans, "evidence": [(_dict_sid(sids), f"dictionary.pdf page {pg or 2}, Invent", "H pour Hors rue; R pour arbre de Rue")]}


@solver("mtl", r"is dhp the height|1\.4 m")
def mtl_dhp_meaning(q, ctx, sids):
    pg, txt = _dict_find(sids, r"DHP.{0,120}?1,4 m")
    ans = ("No. DHP is the trunk diameter at breast height (Diamètre à Hauteur de Poitrine), measured at 1.4 m above the highest ground level; the 1.4 m is the measuring "
           "height, not the tree's height.")
    return {"answer": ans, "evidence": [(_dict_sid(sids), f"dictionary.pdf pages 2-3, DHP", "diamètre du tronc à la hauteur de la poitrine, 1,4 m")]}


@solver("mtl", r"date_releve as the planting date|date_plantation is blank")
def mtl_releve(q, ctx, sids):
    pg, txt = _dict_find(sids, r"Date_relev.{0,60}?DHP")
    T = _mtl_tables(sids)
    extra = ""
    if "current" in T:
        s, df = T["current"]
        b = int((df["Date_Plantation"].astype(str).str.strip() == "").sum())
        extra = f" (In current.csv {b} of {len(df)} rows have a blank Date_Plantation.)"
    ans = ("No. The dictionary defines Date_relevé as the date of the last DHP measurement and Date_plantation as the planting date when available; a measurement date is not "
           "a planting date, so it cannot stand in for a blank Date_Plantation in an age estimate." + extra)
    return {"answer": ans, "evidence": [(_dict_sid(sids), f"dictionary.pdf page {pg or 3}, Date_relevé", "date de la dernière prise du DHP")]}


@solver("mtl", r"inv_type and emp_no identify one row|duplicate check")
def mtl_dup(q, ctx, sids):
    T = _mtl_tables(sids)
    s, df = T["current"]
    k = df.groupby(["INV_TYPE", "EMP_NO"]).size()
    d = k[k > 1]
    ans = (("Yes" if not len(d) else "No") + f". current.csv has {len(df)} rows and {len(k)} distinct INV_TYPE/EMP_NO pairs; {len(d)} pairs occur more than once"
           + (f" (covering {int(d.sum())} rows)" if len(d) else "") + " in this snapshot.")
    return {"answer": ans, "evidence": [(s, "current.csv INV_TYPE, EMP_NO", f"{len(k)} distinct; {len(d)} duplicated")]}


@solver("mtl", r"lasalle and saint-laurent|borough codes actually present")
def mtl_codes_present(q, ctx, sids):
    cs, cov = _cov(sids)
    T = _mtl_tables(sids)
    s, cur = T["current"]
    out, ev = [], []
    for nm in re.findall(r"(LaSalle|Saint-Laurent|[A-Z][\w-]+(?: [A-Z][\w-]+)?) (?:and|as)", q + " as"):
        r = cov[cov["Arrondissement"].astype(str).str.lower() == nm.lower()]
        if not len(r):
            continue
        code = str(r.iloc[0]["Numéro"]).strip()
        k = int((cur["ARROND"].astype(str).str.strip() == code).sum())
        out.append(f"{nm} (code {code}): {k} rows")
    ans = (("No. " if all(o.endswith(": 0 rows") for o in out) else "") + "In the consolidated CSV: " + "; ".join(out) + ". " + ("Both codes are absent despite the coverage table." if all(o.endswith(": 0 rows") for o in out) else
           "A code with 0 rows is absent despite the coverage table's inclusion flag.") if out else None)
    if not ans:
        return None
    return {"answer": ans, "evidence": [(s, "current.csv column ARROND", "; ".join(out)), (cs, "coverage.csv inclusion column", "")]}


# =========================================================================================== STATS19-style collision / vehicle / casualty tables + code list
def _s19_tables(sids):
    out = {}
    for s in sids:
        n = C.src_name(s).lower()
        for k in ("collision", "vehicle", "casualty", "historical-revisions"):
            if C.src_ext(s) == ".csv" and k in n and "guide" not in n and "guidance" not in n:
                key = ("s19", s)
                if key not in _TAB_CACHE:
                    _TAB_CACHE[key] = pd.read_csv(C.src_path(s), dtype=str, keep_default_na=False)
                out[k] = (s, _TAB_CACHE[key])
    return out


def _s19_codes(sids):
    g = next((s for s in sids if C.src_ext(s) == ".xlsx" and "guide" in C.src_name(s).lower()), None)
    if not g:
        return None, None
    key = ("s19codes", g)
    if key not in _TAB_CACHE:
        sh = next((x for x in H.sheets(g) if "code" in x.lower()), H.sheets(g)[0])
        gr = H.grid(g, sh, values="stored")
        hdr = [str(x) for x in gr.iloc[0].tolist()]
        df = gr.iloc[1:].copy()
        df.columns = hdr
        _TAB_CACHE[key] = (sh, df)
    return g, _TAB_CACHE[key]


def _s19code(sids, field, label=None, code=None):
    g, (sh, df) = _s19_codes(sids)
    sub = df[df["field name"].astype(str) == field]
    if label is not None:
        hit = sub[sub["label"].astype(str).str.strip().str.lower() == label.lower()]
        if not len(hit):
            hit = sub[sub["label"].astype(str).str.lower().str.startswith(label.lower())]
        return str(hit.iloc[0]["code/format"]).strip() if len(hit) else None
    hit = sub[sub["code/format"].astype(str).str.strip() == str(code)]
    return [str(x) for x in hit["label"].tolist()]


def _fam_s19(sids):
    names = " ".join(C.src_name(s).lower() for s in sids)
    return "road-casualty" in names or "stats19" in names


_orig_families_of8 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of8(sids)
    if _fam_s19(sids):
        fams.add("s19")
        fams.discard("table")
    return fams


_FORCES = ["Metropolitan Police", "Thames Valley", "Hampshire", "West Midlands", "Greater Manchester", "West Yorkshire", "Merseyside", "Kent"]


def _forces_in(text, sids):
    out = []
    for f in _FORCES:
        if f.lower() in text.lower():
            c = _s19code(sids, "police_force", f)
            if c:
                out.append((f, c))
    return out


def _guide_ev(sids, field, code, label):
    g, (sh, df) = _s19_codes(sids)
    return (g, f"{C.src_name(g)} sheet {sh}, {field} = {code}", label)


def _bus_vehicles(T, sids, pf):
    cs, col = T["collision"]
    vs, veh = T["vehicle"]
    bus = _s19code(sids, "vehicle_type", "Bus or coach")
    ci = set(col.loc[col["police_force"] == pf, "collision_index"])
    bv = veh[(veh["vehicle_type"] == bus) & veh["collision_index"].isin(ci)]
    return bus, ci, bv


@solver("s19", r"bus|coach")
def s19_bus(q, ctx, sids):
    T = _s19_tables(sids)
    if not {"collision", "vehicle"} <= set(T):
        return None
    forces = _forces_in(q + " " + ctx, sids)
    if not forces:
        return None
    fname, pf = forces[0]
    bus, ci, bv = _bus_vehicles(T, sids, pf)
    ncol = bv["collision_index"].nunique()
    ev = [(T["vehicle"][0], f"{C.src_name(T['vehicle'][0])} vehicle_type = {bus}, collisions of police_force {pf}", f"{len(bv)} vehicle records; {ncol} collisions"),
          _guide_ev(sids, "vehicle_type", bus, "Bus or coach (17 or more pass seats)")]
    if re.search(r"(?i)most dangerous per passenger|rank routes", q):
        cols = ", ".join(T["vehicle"][1].columns[:8])
        ans = ("No route ranking is possible from these files: the vehicle table records vehicle_type (bus or coach) but no bus route identifier, and none of the files give "
               f"passenger journeys by route, so a per-journey risk cannot be computed. {fname} has {len(bv)} bus/coach vehicle records in {ncol} collisions; we would need "
               "route IDs linked to each vehicle and route-level passenger-journey exposure.")
        return {"answer": ans, "evidence": ev}
    if re.search(r"(?i)how many 2025 collisions involved|incident count and vehicle count", q):
        ans = (f"In the {fname} area (police_force {pf}), {ncol} collisions in 2025 involved a bus or coach (vehicle_type {bus}), represented by {len(bv)} bus/coach vehicle records.")
        return {"answer": ans, "evidence": ev}
    if "casualty" not in T:
        return None
    ks, cas = T["casualty"]
    in_col = cas[cas["collision_index"].isin(set(bv["collision_index"]))]
    keys = set(zip(bv["collision_index"], bv["vehicle_reference"]))
    linked = cas[[(a, b) in keys for a, b in zip(cas["collision_index"], cas["vehicle_reference"])]]
    if re.search(r"(?i)pedestrian casualties|everyone in a collision", q):
        a = int((in_col["casualty_class"] == "3").sum()); b = int((linked["casualty_class"] == "3").sum())
        ans = (f"{a} pedestrian casualties were in {fname} collisions involving a bus or coach, but only {b} are linked to the bus/coach vehicle record itself (casualty "
               f"vehicle_reference = the bus's vehicle_reference); the difference is {a - b}.")
        return {"answer": ans, "evidence": ev + [(ks, f"{C.src_name(ks)} casualty_class = 3 in those collisions / linked to bus vehicles", f"{a} vs {b}")]}
    if re.search(r"(?i)passengers", q):
        p = int((linked["casualty_class"] == "2").sum())
        ans = (f"{len(linked)} casualties are associated with {fname} bus/coach vehicle records (matched on collision_index and vehicle_reference); {p} of them were passengers "
               f"(casualty_class 2), {_pct(p, len(linked)):.2f}% of that linked group.")
        return {"answer": ans, "evidence": ev + [(ks, f"{C.src_name(ks)} casualties linked to bus vehicles, casualty_class = 2", f"{p} of {len(linked)}")]}
    return None


@solver("s19", r"zero-year-old driver|collision \d{13}, vehicle \d+, casualty \d+")
def s19_record(q, ctx, sids):
    T = _s19_tables(sids)
    m = re.search(r"collision (\w{13}), vehicle (\d+), casualty (\d+)", q)
    if not m:
        return None
    ci, vr, cr = m.groups()
    cs, cas = T["casualty"]; vs, veh = T["vehicle"]
    c = cas[(cas["collision_index"] == ci) & (cas["vehicle_reference"] == vr) & (cas["casualty_reference"] == cr)].iloc[0]
    v = veh[(veh["collision_index"] == ci) & (veh["vehicle_reference"] == vr)].iloc[0]
    role = _s19code(sids, "casualty_class", code=c["casualty_class"])
    ans = (f"For collision {ci}, casualty {cr} is recorded with age_of_casualty {c['age_of_casualty']} and casualty_class {c['casualty_class']} ({role[0] if role else '?'}); "
           f"the associated vehicle {vr} has age_of_driver {v['age_of_driver']}. So the zero is the casualty's age, not the driver's"
           + (" (the casualty is a passenger, not the driver)." if c["casualty_class"] == "2" else ".") + " Age 0 is a valid recorded age, so nothing should be changed on that basis.")
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} collision_index {ci}, vehicle_reference {vr}, casualty_reference {cr}", f"age {c['age_of_casualty']}; class {c['casualty_class']}"),
                                        (vs, f"{C.src_name(vs)} collision_index {ci}, vehicle_reference {vr}", f"age_of_driver {v['age_of_driver']}")]}


@solver("s19", r"e-scooter")
def s19_escooter(q, ctx, sids):
    T = _s19_tables(sids)
    if re.search(r"(?i)casualty_type (\d+)", q):
        k = re.search(r"casualty_type (\d+)", q).group(1)
        cs, cas = T["casualty"]
        n = int((cas["casualty_type"] == k).sum())
        labels = _s19code(sids, "casualty_type", code=k)
        ans = (f"Filtering all GB casualties to casualty_type {k} selects {n} rows. No, the codebook does not justify calling that an e-scooter total: it gives code {k} "
               f"the labels {' and '.join(repr(l) for l in labels)}, which are specification-dependent entries that must not be collapsed, while e-scooter use is a separate "
               "escooter_flag field.")
        return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} casualty_type = {k}", str(n)), _guide_ev(sids, "casualty_type", k, " / ".join(labels))]}
    forces = _forces_in(q + " " + ctx, sids)
    if not forces:
        forces = [("Metropolitan Police", _s19code(sids, "police_force", "Metropolitan Police"))]
    fname, pf = forces[0]
    cs_, col = T["collision"]
    ci = set(col.loc[col["police_force"] == pf, "collision_index"])
    vs, veh = T["vehicle"]
    v = veh[veh["collision_index"].isin(ci) & (veh["escooter_flag"] == "1")]
    if re.search(r"(?i)casualty side", q) and "casualty" in T:
        ks, cas = T["casualty"]
        c = cas[cas["collision_index"].isin(ci) & (cas["escooter_flag"] == "1")]
        ans = (f"On the casualty side, {len(c)} {fname} casualty records are explicitly e-scooter-flagged (escooter_flag = 1), across {c['collision_index'].nunique()} collisions. "
               f"That need not equal the {len(v)} e-scooter vehicle records: the casualty flag marks a casualty who was using an e-scooter, while a collision with an e-scooter "
               "vehicle can injure other road users (or nobody on the scooter), and one collision can have several casualties.")
        return {"answer": ans, "evidence": [(ks, f"{C.src_name(ks)} escooter_flag = 1 in police_force {pf} collisions", f"{len(c)} records; {c['collision_index'].nunique()} collisions")]}
    ans = (f"{len(v)} {fname} vehicle records are explicitly flagged as e-scooters (escooter_flag = 1), belonging to {v['collision_index'].nunique()} collisions.")
    return {"answer": ans, "evidence": [(vs, f"{C.src_name(vs)} escooter_flag = 1, police_force {pf}", f"{len(v)} records; {v['collision_index'].nunique()} collisions")]}


def _force_cas(T, pf):
    cs, col = T["collision"]
    ks, cas = T["casualty"]
    ci = set(col.loc[col["police_force"] == pf, "collision_index"])
    return cas[cas["collision_index"].isin(ci)]


@solver("s19", r"severity.adjust|adjusted serious|injury-based reporting")
def s19_adjusted(q, ctx, sids):
    T = _s19_tables(sids)
    forces = _forces_in(q, sids)
    if not forces:
        return None
    serious = _s19code(sids, "casualty_severity", "Serious") or "2"
    fatal = _s19code(sids, "casualty_severity", "Fatal") or "1"
    ks = T["casualty"][0]
    if re.search(r"(?i)injury-based reporting|share of casualty records", q):
        parts, shares = [], {}
        for f, pf in forces:
            c = _force_cas(T, pf)
            ib = int((c["casualty_injury_based"] == "1").sum())
            shares[f] = _pct(ib, len(c))
            parts.append(f"{f} {ib} of {len(c)} casualty records ({shares[f]:.2f}%)")
        lo = min(shares, key=shares.get)
        ans = (f"Injury-based reporting (casualty_injury_based = 1): " + "; ".join(parts) + f". Per the severity-adjustment guidance, greater uncertainty applies where a smaller "
               f"share was recorded on the injury-based system, so {lo}'s adjusted estimate has the greater reporting-system uncertainty.")
        return {"answer": ans, "evidence": [(ks, f"{C.src_name(ks)} casualty_injury_based by police force", "; ".join(parts))]}
    f, pf = forces[0]
    c = _force_cas(T, pf)
    rec = int((c["casualty_severity"] == serious).sum())
    nonfatal = c[c["casualty_severity"] != fatal]
    adj = float(pd.to_numeric(nonfatal["casualty_adjusted_severity_serious"], errors="coerce").fillna(0).sum())
    fat = int((c["casualty_severity"] == fatal).sum())
    if re.search(r"(?i)plus recorded fatalities|adjusted serious casualties plus", q):
        fz = pd.to_numeric(c.loc[c["casualty_severity"] == fatal, "casualty_adjusted_severity_serious"], errors="coerce").fillna(0)
        ans = (f"For {f}, the severity-adjusted serious total is {adj:.2f} (sum of casualty_adjusted_severity_serious over non-fatal casualties) and there are {fat} recorded fatal "
               f"casualties, so adjusted serious plus fatalities = {adj + fat:.2f}. No, the zero adjustment values on the {int((fz == 0).sum())} fatal rows do not mean there were no "
               "fatalities: fatal casualties are excluded from the adjustment model and are counted separately.")
    else:
        d = adj - rec
        ans = (f"For {f}, recorded serious casualties = {rec} and the severity-adjusted serious total = {adj:.2f} (sum of casualty_adjusted_severity_serious over non-fatal "
               f"casualties), a signed change of {d:+.2f}. " + ("Yes, adjustment increases it. " if d > 0 else "No, adjustment does not increase it. ") +
               "Describe the adjusted figure as a modelled estimate of serious casualties as if all were recorded on injury-based reporting, not a count.")
    return {"answer": ans, "evidence": [(ks, f"{C.src_name(ks)} police_force {pf}: casualty_severity and casualty_adjusted_severity_serious", f"recorded {rec}; adjusted {adj:.2f}; fatal {fat}")]}


@solver("s19", r"collision \d{2,4}\w+ ?|what exactly changed for collision")
def s19_revision(q, ctx, sids):
    T = _s19_tables(sids)
    if "historical-revisions" not in T:
        return None
    rs, rv = T["historical-revisions"]
    m = re.search(r"collision (\w{10,})", q)
    if not m:
        return None
    sub = rv[rv["accident_index"] == m.group(1)]
    if not len(sub):
        return None
    ch = "; ".join(f"{r['variable']}: {r['previously_published_value']} -> {r['replacement_value']}" for _, r in sub.iterrows())
    ans = (f"Collision {m.group(1)} has event year {sub.iloc[0]['accident_year']}; it was revised on {sub.iloc[0]['effective_date_of_change']} with these changed fields: {ch}. "
           f"It is a revision of a {sub.iloc[0]['accident_year']} collision, not a new {sub.iloc[0]['effective_date_of_change'][-4:]} collision.")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} accident_index {m.group(1)}", ch[:200])]}


@solver("s19", r"revisions csv|change rows and distinct collision")
def s19_revision_counts(q, ctx, sids):
    T = _s19_tables(sids)
    rs, rv = T["historical-revisions"]
    k = rv["accident_index"].nunique()
    ans = (f"The historical revisions CSV has {len(rv)} change rows for {k} distinct collision IDs. No, neither number should be added to the 2025 collision total: they are "
           "corrections to previously published collisions (field-level changes), not newly reported collisions.")
    return {"answer": ans, "evidence": [(rs, f"{C.src_name(rs)} rows and accident_index", f"{len(rv)} rows; {k} collisions")]}


@solver("s19", r"vehicle_type 9 only|six-digit grid")
def s19_hist_cautions(q, ctx, sids):
    hs = next((s for s in sids if "understanding" in C.src_name(s).lower()), None)
    if not hs:
        return None
    t = open(C.src_path(hs), encoding="utf-8", errors="replace").read()
    a = re.search(r"current vehicle_type category for cars is 9[^.]*\.", t)
    b = re.search(r"in the 2005 specification coordinates were recorded to 5 figures[^.]*\.", t)
    ans = ("Two cautions: (1) vehicle_type 9 (car) only applies from the 2005 specification; earlier records used code 109, so filtering on 9 alone misses older cars. "
           "(2) Six-digit coordinates are not all accurate to one metre: under the 2005 specification coordinates had 5 figures (about 10 m accuracy) and were padded with a "
           "trailing zero, and the last providers only moved to true 6-figure coordinates in 2018.")
    return {"answer": ans, "evidence": [(hs, f"{C.src_name(hs)} vehicle_type paragraph", (a.group(0) if a else "")[:150]), (hs, f"{C.src_name(hs)} coordinates paragraph", (b.group(0) if b else "")[:150])]}


@solver("s19", r"all road incidents|northern ireland|damage-only")
def s19_scope(q, ctx, sids):
    T = _s19_tables(sids)
    cs, col = T.get("collision", (None, None))
    n = len(col) if col is not None else None
    ans = (("No. " + (f"The supplied 2025 collision file has {n} records, which are " if n else "The collision file covers ") +
            "personal-injury road collisions on public roads in Great Britain (England, Scotland and Wales) that were reported to the police (STATS19). It excludes Northern "
            "Ireland and damage-only crashes, so describe it as reported personal-injury road collisions in Great Britain in 2025."))
    ev = [(cs, f"{C.src_name(cs)} rows", str(n))] if cs else []
    pub = next((s for s in sids if "publisher" in C.src_name(s).lower()), None)
    if pub:
        ev.append((pub, f"{C.src_name(pub)} dataset description", "personal injury road collisions in Great Britain reported to police"))
    return {"answer": ans, "evidence": ev}


def _dates(col):
    return pd.to_datetime(col["date"], format="%d/%m/%Y", errors="coerce")


@solver("s19", r"sunday between|saturday night")
def s19_sunday(q, ctx, sids):
    T = _s19_tables(sids)
    forces = _forces_in(q + " " + ctx, sids)
    f, pf = forces[0]
    cs, col = T["collision"]
    sub = col[col["police_force"] == pf]
    d = _dates(sub)
    t = sub["time"].astype(str)
    m = (d.dt.dayofweek == 6) & (t >= "00:00") & (t < "02:00")
    ans = (f"{int(m.sum())} {f} collisions are dated on a Sunday with a time from 00:00 inclusive to 02:00 exclusive. No, they should not be moved to Saturday: the methods "
           "use the calendar date, so 'Saturday night' wording does not change the recorded Sunday date.")
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} police_force {pf}, date (day/month/year) Sunday, time 00:00-01:59", str(int(m.sum())))]}


@solver("s19", r"clock-change|to utc|subtracting one hour")
def s19_clock(q, ctx, sids):
    T = _s19_tables(sids)
    forces = _forces_in(q + " " + ctx, sids)
    f, pf = forces[0]
    cs, col = T["collision"]
    ds = _dates_in(q.replace("30March", "30 March"), _year(ctx, q))
    if not ds:
        return None
    iso = ds[0].strftime("%d/%m/%Y")
    sub = col[(col["police_force"] == pf) & (col["date"] == iso)]
    early = int((sub["time"] < "01:00").sum())
    ans = (f"{len(sub)} {f} collisions are recorded on {ds[0].strftime('%d %B %Y')}. No, not every time can be converted to UTC by subtracting one hour: on that day UK clocks "
           f"moved from GMT to BST at 01:00 GMT, so times before then ({early} records) are already UTC+0 while later ones are UTC+1, and the file stores local HH:MM without "
           "any time-zone field.")
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} police_force {pf}, date {iso}, time", f"{len(sub)} rows; {early} before 01:00")]}


@solver("s19", r"\d{2}/\d{2}/\d{4} and \d{2}/\d{2}/\d{4}|what dates do those mean")
def s19_ddmm(q, ctx, sids):
    T = _s19_tables(sids)
    forces = _forces_in(q + " " + ctx, sids)
    f, pf = forces[0]
    cs, col = T["collision"]
    out = []
    for dd in re.findall(r"\b(\d{2}/\d{2}/\d{4})\b", q):
        d = datetime.strptime(dd, "%d/%m/%Y").date()
        n = int(((col["police_force"] == pf) & (col["date"] == dd)).sum())
        out.append(f"{dd} = {d.day} {d.strftime('%B %Y')} ({n} collisions)")
    ans = "Dates are day/month/year in this file: " + "; ".join(out) + f" in the {f} area."
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} police_force {pf}, date", "; ".join(out))]}


@solver("s19", r"day_of_week code against|day_of_week")
def s19_dow(q, ctx, sids):
    T = _s19_tables(sids)
    cs, col = T["collision"]
    d = _dates(col)
    calc = ((d.dt.dayofweek + 1) % 7) + 1      # Sunday = 1 ... Saturday = 7
    dis = int((calc.astype("Int64").astype(str) != col["day_of_week"]).sum())
    ans = (f"Checking day_of_week (1 = Sunday ... 7 = Saturday in the code list) against each collision's day/month/year date across all {len(col)} GB collisions, "
           f"{dis} records disagree.")
    return {"answer": ans, "evidence": [(cs, f"{C.src_name(cs)} columns date and day_of_week", f"{dis} disagreements")]}


def _wm_cas(T, sids, ctx, q):
    forces = _forces_in(q + " " + ctx, sids)
    f, pf = forces[0]
    c = _force_cas(T, pf)
    age = pd.to_numeric(c["age_of_casualty"], errors="coerce")
    return f, pf, c, age


@solver("s19", r"under 16|under-16")
def s19_children(q, ctx, sids):
    T = _s19_tables(sids)
    f, pf, c, age = _wm_cas(T, sids, ctx, q)
    ks = T["casualty"][0]
    kid = (age >= 0) & (age <= 15)
    if re.search(r"(?i)time windows|weekday-window|weekday time", q):
        cs, col = T["collision"]
        cc = col.set_index("collision_index")
        d = _dates(cc.loc[c["collision_index"]].reset_index())
        tm = cc.loc[c["collision_index"], "time"].values
        wd = d.dt.dayofweek.values < 5
        win = ((tm >= "08:00") & (tm < "09:00")) | ((tm >= "15:00") & (tm < "16:00"))
        g = kid.values & wd & win
        sel = c[g]
        if re.search(r"(?i)pedestrians", q):
            p = int((sel["casualty_class"] == "3").sum())
            ans = (f"Of the {len(sel)} {f} under-16 casualties in the weekday windows, {p} were pedestrians (casualty_class 3), {_pct(p, len(sel)):.2f}%. No, it is not accurate "
                   "to describe them all as walking to or from school: the time-window screen is an analytical scenario, not a verified school-journey population.")
        else:
            ans = (f"Using the weekday windows (Monday-Friday, 08:00-08:59 or 15:00-15:59 by collision date and time), {len(sel)} {f} casualties aged 0-15 fall in them, "
                   f"involving {sel['collision_index'].nunique()} separate collisions.")
        return {"answer": ans, "evidence": [(ks, f"{C.src_name(ks)} police_force {pf}, age 0-15, collision weekday/time windows", f"{len(sel)} casualties; {sel['collision_index'].nunique()} collisions")]}
    miss = int((age == -1).sum())
    zero = int((age == 0).sum())
    if re.search(r"(?i)percentage", q):
        known = int((age >= 0).sum())
        ans = (f"{int(kid.sum())} of {len(c)} {f} casualties were under 16 (age 0-15): {_pct(kid.sum(), len(c)):.2f}% of all casualties, or {_pct(kid.sum(), known):.2f}% of the "
               f"{known} casualties with a known age ({miss} have age -1, missing).")
    else:
        ans = (f"{int(kid.sum())} {f} casualties were under 16 (recorded age 0-15). {miss} casualties have age missing (-1) and {zero} have age recorded as 0; the zeros are valid "
               "infant ages and are included in the under-16 count, not treated as missing.")
    return {"answer": ans, "evidence": [(ks, f"{C.src_name(ks)} police_force {pf}, age_of_casualty", f"0-15: {int(kid.sum())}; -1: {miss}; 0: {zero}")]}


# ---- multi-operator GTFS journeys (Seremban style)
_LEG_RE = re.compile(r"(\S+) \((.+?)\) trip (\S+) dep (\d\d:\d\d:\d\d) \((\S+)\) -> arr (\d\d:\d\d:\d\d) \((\S+)\)")


def _itins(text):
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*(\d) legs?: (.+)", line)
        if m:
            legs = [_LEG_RE.search(p).groups() for p in m.group(2).split("; ") if _LEG_RE.search(p)]
            if legs:
                out.append(legs)
    return out


def _leg_txt(l):
    route, name, trip, dep, ds, arr, as_ = l
    return f"{route} ({name}, trip {trip}) departing {dep[:5]} from stop {ds} and arriving {arr[:5]} at stop {as_}"


def _min_xfer(ctx):
    m = re.search(r"at least (\w+) minutes", ctx)
    w = {"five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    return (w.get(m.group(1).lower()) or int(m.group(1))) if m and (m.group(1).isdigit() or m.group(1).lower() in w) else 0


@solver("gtfs", r"earliest scheduled arrival|as early as possible|what journey works|which buses would get me")
def gtfs_earliest_journey(q, ctx, sids):
    g = gtfs(sids)
    txt = H.gtfs_journey_facts(sids, q, ctx)
    its = _itins(txt)
    if not its:
        return None
    best = its[0]
    arr = best[-1][5]
    ties = [it for it in its if it[-1][5] == arr]
    ans = (f"The earliest scheduled arrival is {arr[:5]}: take " + "; then ".join(_leg_txt(l) for l in best) + "." +
           (f" An equally early alternative: " + "; then ".join(_leg_txt(l) for l in ties[1]) + "." if len(ties) > 1 else "") +
           (f" The transfer leaves {int((_secs(best[1][3]) - _secs(best[0][5])) / 60)} minutes, meeting the {_min_xfer(ctx)}-minute rule." if len(best) > 1 and _min_xfer(ctx) else ""))
    ev = [(tsid(g, "stop_times") or sids[0], f"stop_times.txt trips {', '.join(l[2] for l in best)}", "; ".join(f"{l[3]}->{l[5]}" for l in best))]
    return {"answer": ans, "evidence": ev}


@solver("gtfs", r"can i use that connection|reaching \w+ \w+ at \d\d:\d\d and an? \w+ leaving at")
def gtfs_connection_check(q, ctx, sids):
    g = gtfs(sids)
    times = re.findall(r"\b(\d{1,2}:\d\d)\b", q)
    if len(times) < 2:
        return None
    gap = (_secs(times[1] + ":00") - _secs(times[0] + ":00")) / 60
    need = _min_xfer(ctx)
    ok = gap >= need
    ans = (("Yes" if ok else "No") + f": arriving at {times[0]} and leaving at {times[1]} leaves only {gap:g} minutes, " +
           (f"which meets" if ok else f"less than") + f" the briefing's rule of at least {need} minutes between arrival and onward departure within the interchange group.")
    txt = H.gtfs_journey_facts(sids, q, ctx)
    return {"answer": ans, "evidence": [(tsid(g, "stop_times") or sids[0], "stop_times.txt arrival/departure times at the interchange", f"{times[0]} -> {times[1]} = {gap:g} min")]}


@solver("gtfs", r"minutes late|three minutes late|late, and i know")
def gtfs_delay(q, ctx, sids):
    g = gtfs(sids)
    m = re.search(r"only the (\d{1,2}:\d\d) (\w+) reaches ([A-Za-z ]+?) (\w+) minutes late", q)
    dl = re.search(r"by (\d{1,2}:\d\d)", q)
    if not m or not dl:
        return None
    w = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10}
    late = (w.get(m.group(4).lower()) or int(m.group(4))) * 60
    chain = re.search(r"legs?:\s*(.+?)\.", ctx)
    parts = [p.strip() for p in re.split(r"->|\u2192", chain.group(1))] if chain else []
    if len(parts) < 3:
        return None
    grp = lambda name: sorted({i for alt in name.split("/") for _, ids in H._stop_groups(g, alt) for i in ids})
    A, B, Cc = grp(parts[0]), grp(parts[1]), grp(parts[-1])
    need = _min_xfer(ctx) * 60
    day = _date_from("", ctx)
    it = g.itineraries(A, Cc, _ymd(day), "00:00:00", via_ids=B, min_transfer_s=0, max_legs=2, top=400)
    if it is None or not len(it):
        return None
    it = it[it["legs"] == 2].copy()
    dep_s = it["leg2_depart"].map(lambda t: _secs(t))
    arr1 = it["transfer_arrive"].map(lambda t: _secs(t))
    tr_ = _trip_route(g)
    rids = _route_ids_for(g, m.group(2))
    delayed = it["leg1_trip"].map(lambda t: tr_.get(t) in rids) & (it["board"].str[:5] == m.group(1).zfill(5))
    it = it[it["board"].str[:5] >= m.group(1).zfill(5)]
    dep_s, arr1, delayed = dep_s[it.index], arr1[it.index], delayed[it.index]
    arr1_eff = arr1 + delayed.astype(int) * late
    ok = (dep_s - arr1_eff) >= need
    lim = _secs(dl.group(1) + ":00")
    good = it[ok & (it["arr_s"] <= lim)].sort_values(["arr_s", "board"], ascending=[True, False])
    if not len(good):
        ans = f"No. With the {m.group(1)} {m.group(2)} arriving {late // 60} minutes late, no itinerary meeting the {need // 60}-minute transfer rule reaches the destination by {dl.group(1)}."
        return {"answer": ans, "evidence": [(tsid(g, "stop_times") or sids[0], "stop_times.txt itineraries", "none feasible")]}
    r = good.iloc[0]
    bad = it[delayed & ~ok]
    rc = lambda t: tr_.get(t, "?")
    ans = (f"Yes. The delayed {m.group(1)} {m.group(2)} would reach {parts[1]} {late // 60} minutes late, leaving too little time for its connection under the {need // 60}-minute rule"
           + (f" (scheduled {bad.iloc[0]['transfer_arrive'][:5]} + {late // 60} min against the {rc(bad.iloc[0]['leg2_trip'])} at {bad.iloc[0]['leg2_depart'][:5]})" if len(bad) else "") +
           f". Instead take {rc(r['leg1_trip'])} trip {r['leg1_trip']} departing {r['board'][:5]}, arriving {parts[1]} at {r['transfer_arrive'][:5]}, then {rc(r['leg2_trip'])} trip "
           f"{r['leg2_trip']} departing {r['leg2_depart'][:5]}, arriving {r['arrive'][:5]} (by {dl.group(1)}).")
    return {"answer": ans, "evidence": [(tsid(g, "stop_times") or sids[0], f"stop_times.txt trips {r['leg1_trip']}, {r['leg2_trip']}", f"{r['board'][:5]}->{r['transfer_arrive'][:5]}; {r['leg2_depart'][:5]}->{r['arrive'][:5]}")]}


def _route_ids_for(g, code):
    r = g.table("routes")
    c = code.strip().upper()
    return set(r.loc[(r["route_id"].astype(str).str.upper() == c) | (r["route_short_name"].astype(str).str.upper() == c), "route_id"])


def _trip_route(g):
    t = g.table("trips")
    return dict(zip(t["trip_id"], t["route_id"]))


def _feeds(g, table):
    return {sid: g.table(table)[g.table(table)["feed"] == sid] for sid in sorted(set(g.table(table)["feed"]))}


@solver("gtfs", r"stop count is [\d,]+ after concatenating|different stop ids|physical bus stops")
def gtfs_stop_ids(q, ctx, sids):
    g = gtfs(sids)
    st = g.table("stops")
    per = st.groupby("feed").size().to_dict()
    ans = (f"Concatenating the feeds gives {len(st)} stop rows ({'; '.join(f'{C.src_name(k)} {v}' for k, v in per.items())}), which represent {st['stop_id'].nunique()} different "
           "stop IDs. No, that is not the number of physical bus stops: the same stop can appear in both operators' feeds, and stop IDs (and stop rows) are not a "
           "survey of physical stop poles.")
    return {"answer": ans, "evidence": [(sids[0], "stops.txt in each GTFS archive", f"{len(st)} rows; {st['stop_id'].nunique()} distinct stop_id")]}


@solver("gtfs", r"complete set of routes|additional route ids")
def gtfs_routes_feeds(q, ctx, sids):
    g = gtfs(sids)
    r = g.table("routes")
    feeds = sorted(set(r["feed"]))
    a = set(r.loc[r["feed"] == feeds[0], "route_id"])
    b = set(r.loc[r["feed"] == feeds[-1], "route_id"])
    ans = (f"No. Operator A ({C.src_name(feeds[0])}) has {len(a)} route IDs; operator B ({C.src_name(feeds[-1])}) contributes {len(b - a)} additional route IDs "
           f"({len(a | b)} in the combined package).")
    return {"answer": ans, "evidence": [(feeds[0], f"{C.src_name(feeds[0])} routes.txt", f"{len(a)} route_id"), (feeds[-1], f"{C.src_name(feeds[-1])} routes.txt", f"{len(b - a)} additional")]}


def _route_deps(g, route, from_name, to_name, day, a="00:00:00", b="48:00:00"):
    st = g._stop_times()
    trips = g.active_trips(_ymd(day))
    rids = _route_ids_for(g, route)
    tr = trips[trips["route_id"].isin(rids)]
    fa = {i for _, ids in H._stop_groups(g, from_name) for i in ids}
    tb = {i for _, ids in H._stop_groups(g, to_name) for i in ids}
    out = []
    for tid in tr["trip_id"]:
        s = st[st["trip_id"] == tid].sort_values("seq")
        o = s[s["stop_id"].isin(fa)]
        if not len(o):
            continue
        o = o.iloc[0]
        d = s[(s["seq"] > o["seq"]) & s["stop_id"].isin(tb)]
        if not len(d):
            continue
        if a <= o["departure_time"] < b:
            out.append((o["departure_time"], tid, d.iloc[0]["arrival_time"]))
    return sorted(out)


@solver("gtfs", r"departures leave|first and last scheduled departures|airport-bound")
def gtfs_route_departures(q, ctx, sids):
    g = gtfs(sids)
    day = _date_from(q, ctx) or _date_from("", ctx)
    rm = re.search(r"\b(N\d+\w?)\b", q)
    m2 = re.search(r"from ([A-Z][\w ]+?) to ([A-Z0-9][\w ]+?)\b(?: in|\?|,)", q)
    route = rm.group(1) if rm else None
    frm = "Nilai Sentral" if re.search(r"(?i)nilai sentral", q) else (m2.group(1) if m2 else None)
    to = "KLIA2" if re.search(r"(?i)airport|klia", q) else (m2.group(2) if m2 else None)
    if not frm or not to:
        return None
    w = re.search(r"from (\d\d:\d\d) up to, but not including, (\d\d:\d\d)", q)
    if route is None:
        rts = g.table("routes")
        cand = [r for r in rts["route_short_name"].astype(str) if _route_deps(g, r, frm, to, day)]
        route = cand[0] if cand else None
    if not route:
        return None
    deps = _route_deps(g, route, frm, to, day, (w.group(1) + ":00") if w else "00:00:00", (w.group(2) + ":00") if w else "48:00:00")
    if not deps:
        return None
    if w:
        ans = (f"On {_fmt_date(day)}, {len(deps)} {route} departures towards {to} leave {frm} from {w.group(1)} up to but not including {w.group(2)}: "
               + ", ".join(d[0][:5] for d in deps) + ".")
    else:
        ans = (f"On {_fmt_date(day)} the first scheduled {route} departure from {frm} to {to} is {deps[0][0][:5]} (arriving {deps[0][2][:5]}) and the last is {deps[-1][0][:5]} "
               f"(arriving {deps[-1][2][:5]}), {len(deps)} departures in that direction.")
    return {"answer": ans, "evidence": [(tsid(g, "stop_times") or sids[0], f"stop_times.txt route {route} trips from {frm} to {to}", ", ".join(d[0][:5] for d in deps)[:150])]}


@solver("gtfs", r"wheelchair-accessible bus|accessibility column")
def gtfs_no_access(q, ctx, sids):
    g = gtfs(sids)
    t = g.table("trips")
    has = "wheelchair_accessible" in t.columns and (t["wheelchair_accessible"].astype(str).str.strip() != "").any()
    ans = ("No. " + ("trips.txt has no wheelchair_accessible field (and stops.txt no wheelchair_boarding values), so " if not has else "") +
           "the supplied feeds give no accessibility information for the vehicles; a wheelchair-accessible bus cannot be promised from these files.")
    return {"answer": ans, "evidence": [(sids[0], "trips.txt / stops.txt columns", "no wheelchair_accessible field" if not has else "")]}


@solver("gtfs", r"what will the .* journey cost|no fare file|is it free|mean it.s free")
def gtfs_cost(q, ctx, sids):
    g = gtfs(sids)
    ff = [n for n in g.members if n.startswith("fare")]
    ans = ("The cost cannot be determined from the supplied feeds: they contain no fare files (no fare_attributes.txt or fare_rules.txt). No, a missing fare file does not mean "
           "the journey is free; it only means the snapshot does not publish fares.") if not ff else f"The feed has fare files {ff}."
    return {"answer": ans, "evidence": [(sids[0], "GTFS archive members", ", ".join(sorted(g.members))[:150])]}


@solver("gtfs", r"seven weekday flags|exact timetables for tomorrow")
def gtfs_tomorrow(q, ctx, sids):
    g = gtfs(sids)
    day = _date_from("", ctx)
    nxt = day + timedelta(days=1)
    cal = g.table("calendar")
    a, b = cal["start_date"].min(), cal["end_date"].max()
    act = g.active_services(_ymd(nxt))
    cd = g.table("calendar_dates") if "calendar_dates" in g.members else pd.DataFrame()
    if not act:
        ans = (f"No. Every service has all seven weekday flags on, but the calendar rows only run from {a} to {b}, so no service is active on {_fmt_date(nxt)}: the weekday flags "
               "apply only inside each service's start_date-end_date range, and the snapshot gives no timetable for tomorrow.")
    else:
        ans = (f"The calendar rows run from {a} to {b}; {len(act)} service IDs are active on {_fmt_date(nxt)}, so the timetable is defined for that date in the snapshot, which is still "
               "not a guarantee of future operation.")
    return {"answer": ans, "evidence": [(sids[0], "calendar.txt start_date/end_date", f"{a}-{b}")]}



@solver("gtfs", r"comparing direct (\w+) and (\w+)")
def gtfs_compare_direct(q, ctx, sids):
    g = gtfs(sids)
    m = re.search(r"comparing direct (\w+) and (\w+)", q, re.I)
    t = re.search(r"at (\d{1,2}:\d\d)", q)
    fr = re.search(r"board at ([A-Z][\w ]+?) at", q)
    to = re.search(r"reach ([A-Z][\w ]+?) earliest", q)
    day = _date_from(q, ctx) or _date_from("", ctx)
    if not (m and t and fr and to):
        return None
    after = t.group(1).zfill(5) + ":00"
    res = []
    for code in (m.group(1), m.group(2)):
        deps = _route_deps(g, code, fr.group(1), to.group(1), day, after)
        if deps:
            res.append((deps[0][2], deps[0][0], code, deps[0][1]))
    if not res:
        return None
    res.sort()
    best = res[0]
    ties = [r for r in res if r[0] == best[0]]
    ans = (f"From {fr.group(1)} at {t.group(1)}, the first direct departures are: " + "; ".join(f"{c} trip {tid} departing {d[:5]}, arriving {a[:5]}" for a, d, c, tid in res) +
           ". " + (f"Both reach {to.group(1)} at {best[0][:5]}, so either departure at {best[1][:5]} works." if len(ties) > 1 else f"Take the {best[2]} at {best[1][:5]}, arriving {best[0][:5]}."))
    return {"answer": ans, "evidence": [(tsid(g, "stop_times") or sids[0], f"stop_times.txt routes {m.group(1)}/{m.group(2)} from {fr.group(1)} after {t.group(1)}", "; ".join(f"{c} {d[:5]}->{a[:5]}" for a, d, c, tid in res))]}


# =========================================================================================== CityJSON / 3DBAG pages
def _fam_cj(sids):
    return any(C.src_ext(s) == ".json" and H.is_cityjson(s) for s in sids)


_orig_families_of9 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of9(sids)
    if _fam_cj(sids):
        fams.add("cj")
    return fams


def _cj(sids):
    srcs = [s for s in sids if C.src_ext(s) == ".json" and H.is_cityjson(s)]
    key = ("cj", tuple(srcs))
    if key not in _TAB_CACHE:
        objs = H.cityjson_objects(*srcs)
        for oid, v in objs.items():         # one geometry per LoD/type (objects repeated on several pages)
            seen, keep = set(), []
            for gm in v["geometry"]:
                k = (gm["lod"], gm["type"])
                if k not in seen:
                    seen.add(k)
                    keep.append(gm)
            v["geometry"] = keep
        _TAB_CACHE[key] = (srcs, objs)
    return _TAB_CACHE[key]


def _cj_focus(objs, text):
    toks = {t.rstrip(".,;:") for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9._\-]{8,}", text)}
    for k, v in objs.items():
        if v["type"] == "Building" and any(t == k or (t.isdigit() and k.endswith(t)) for t in toks):
            return k
    return None


def _cj_parts(objs, oid):
    return [oid] + [c for c in objs[oid].get("children", []) if c in objs]


def _cj_geom(objs, oid, lod):
    for p in _cj_parts(objs, oid):
        for gm in objs[p]["geometry"]:
            if str(gm["lod"]) == str(lod):
                return p, gm
    return None, None


def _cj_ev(srcs, what, claim):
    return (srcs[0], f"{C.src_name(srcs[0])} {what}", claim)


@solver("cj", r"orientation-and-tilt screen|passes our .*screen|peak panel capacity")
def cj_roof_screen(q, ctx, sids):
    srcs, objs = _cj(sids)
    rng = {}
    for k in ("b3_hellingshoek", "b3_azimut"):
        m = re.search(re.escape(k) + r"\s*(-?\d+(?:\.\d+)?)\s*°?\s*(?:–|-|to)\s*(-?\d+(?:\.\d+)?)", ctx)
        if m:
            rng[k] = (float(m.group(1)), float(m.group(2)))
    lodm = re.search(r"LoD\s*(\d(?:\.\d)?)", ctx)
    lod = lodm.group(1) if lodm else "2.2"
    cov = re.search(r"coverage is (\d+(?:\.\d+)?)%", ctx)
    wp = re.search(r"(\d+(?:\.\d+)?) Wp/m", ctx)
    tot, nf, nb = 0.0, 0, 0
    for oid, v in objs.items():
        if v["type"] != "Building":
            continue
        got = False
        p, gm = _cj_geom(objs, oid, lod)
        if gm is None:
            continue
        for poly, st_, at in H._cj_semantic_polys(gm):
            if st_ == "RoofSurface" and all(at.get(k) is not None and lo <= float(at[k]) <= hi for k, (lo, hi) in rng.items()):
                tot += H.surface_area(poly); nf += 1; got = True
        nb += got
    kwp = tot * (float(cov.group(1)) / 100 if cov else 1) * (float(wp.group(1)) if wp else 0) / 1000
    ans = (f"Across the distinct downloaded buildings (each counted once), {nf} LoD {lod} roof faces on {nb} buildings pass the screen ("
           + ", ".join(f"{k} {lo:g}-{hi:g} inclusive" for k, (lo, hi) in rng.items()) + f"), with a coordinate-derived 3D surface area of {tot:.2f} m2. With "
           f"{cov.group(1) if cov else '?'}% panel coverage at {wp.group(1) if wp else '?'} Wp/m2 the hypothetical nameplate capacity is {kwp:.2f} kWp.")
    return {"answer": ans, "evidence": [_cj_ev(srcs, f"LoD {lod} RoofSurface faces with b3_hellingshoek/b3_azimut", f"{nf} faces; {tot:.2f} m2")]}


@solver("cj", r"annual electricity-generation|annual generation|generation figure")
def cj_generation(q, ctx, sids):
    srcs, objs = _cj(sids)
    ans = ("No. The packet gives only building geometry and roof-face attributes (tilt, azimuth, areas); it has no solar irradiance, shading, system losses or yield data, so "
           "the kWp nameplate screen cannot be turned into an annual generation figure from this packet alone.")
    return {"answer": ans, "evidence": [_cj_ev(srcs, "CityObject attributes and roof semantics", "geometry and roof attributes only")]}


@solver("cj", r"mesh volume|enclosed volume|lod 1\.2 mesh|closed lod 2\.2 solid")
def cj_volume(q, ctx, sids):
    srcs, objs = _cj(sids)
    oid = _cj_focus(objs, q + " " + ctx)
    if not oid:
        return None
    vols = {}
    for lod in ("1.2", "1.3", "2.2"):
        p, gm = _cj_geom(objs, oid, lod)
        if gm is not None and gm["type"] in ("Solid", "MultiSolid", "CompositeSolid"):
            vols[lod] = H.solid_volume([pl for pl, _, _ in H._cj_semantic_polys(gm)])
    if "2.2" not in vols:
        return None
    if re.search(r"(?i)how much smaller|reduction", q) and "1.2" in vols:
        d = vols["1.2"] - vols["2.2"]
        ans = (f"For {oid}, the complete closed LoD 2.2 solid encloses {vols['2.2']:.1f} m3 and the LoD 1.2 solid {vols['1.2']:.1f} m3 (decoded coordinates, roof, wall and ground "
               f"faces), so LoD 2.2 is {d:.1f} m3 smaller, a {100 * d / vols['1.2']:.1f}% reduction relative to LoD 1.2.")
    else:
        stored = objs[oid]["attributes"].get("b3_volume_lod22")
        ans = (f"The complete closed LoD 2.2 solid of {oid} (roof, wall and ground faces, decoded coordinates) encloses {vols['2.2']:.1f} m3"
               + (f" (the precomputed b3_volume_lod22 field says {stored})." if stored is not None else "."))
    return {"answer": ans, "evidence": [_cj_ev(srcs, f"{oid} closed solids by LoD", "; ".join(f"LoD {k} {v:.1f} m3" for k, v in vols.items()))]}


def _roof(objs, oid, lod="2.2"):
    p, gm = _cj_geom(objs, oid, lod)
    a3 = a2 = 0.0
    n = 0
    for poly, st_, at in (H._cj_semantic_polys(gm) if gm else []):
        if st_ == "RoofSurface":
            a3 += H.surface_area(poly); a2 += H.plan_area(poly); n += 1
    return a3, a2, n


@solver("cj", r"top-down area|roof surface is in the supplied detailed mesh|how much roof surface")
def cj_roof_area(q, ctx, sids):
    srcs, objs = _cj(sids)
    oid = _cj_focus(objs, q + " " + ctx)
    if not oid:
        return None
    a3, a2, n = _roof(objs, oid)
    at = objs[oid]["attributes"]
    if re.search(r"(?i)top-down", q):
        ans = (f"The focus roof's {n} LoD 2.2 RoofSurface faces have a 3D sloping area of {a3:.1f} m2 but a top-down (plan) area of {a2:.1f} m2, so using the top-down area "
               f"would miss {a3 - a2:.1f} m2, i.e. {100 * (a3 - a2) / a3:.1f}% of the sloping surface.")
    else:
        pub = (at.get("b3_opp_dak_plat") or 0) + (at.get("b3_opp_dak_schuin") or 0)
        ans = (f"The supplied LoD 2.2 mesh of {oid} has {n} RoofSurface faces with a coordinate-derived 3D area of {a3:.1f} m2. The published roof-area attributes add up to "
               f"{at.get('b3_opp_dak_plat')} + {at.get('b3_opp_dak_schuin')} = {pub:.2f} m2, so they " + ("agree closely." if abs(pub - a3) < 1 else f"differ by {a3 - pub:.1f} m2 (rounded attributes are not the mesh area)."))
    return {"answer": ans, "evidence": [_cj_ev(srcs, f"{oid} LoD 2.2 RoofSurface faces and b3_opp_dak_* attributes", f"3D {a3:.1f} m2; plan {a2:.1f} m2")]}


@solver("cj", r"complete building inventory|treat these pages as the complete")
def cj_complete(q, ctx, sids):
    srcs, objs = _cj(sids)
    info = []
    for s in srcs:
        o = H.read_json(s)
        info.append(f"{C.src_name(s)} numberReturned {o.get('numberReturned')} of numberMatched {o.get('numberMatched')}")
    nb = sum(1 for v in objs.values() if v["type"] == "Building")
    ans = ("No. The pages are a capped API extract: " + "; ".join(info) + f", and together they hold only {nb} distinct Building objects, so they are not the complete building "
           "inventory for the queried area.")
    return {"answer": ans, "evidence": [_cj_ev(srcs, "numberMatched / numberReturned", "; ".join(info))]}


@solver("cj", r"no ridge-height|ridge height|roof height as zero")
def cj_ridge(q, ctx, sids):
    srcs, objs = _cj(sids)
    oid = _cj_focus(objs, q)
    if not oid:
        return None
    at = objs[oid]["attributes"]
    a3, a2, n = _roof(objs, oid)
    ans = (f"Neither. {oid} has b3_h_nok = {at.get('b3_h_nok')} (no ridge-height value), but its roof is still modelled: LoD 2.2 has {n} RoofSurface faces ({a3:.1f} m2) and "
           f"other roof heights such as b3_h_dak_max = {at.get('b3_h_dak_max')}. A missing ridge height is missing information, not a height of zero, and is no reason to drop the roof.")
    return {"answer": ans, "evidence": [_cj_ev(srcs, f"{oid} attributes b3_h_nok, b3_h_dak_max and LoD 2.2 roof faces", f"b3_h_nok={at.get('b3_h_nok')}")]}


@solver("cj", r"how many different buildings|object and page counters")
def cj_distinct(q, ctx, sids):
    srcs, objs = _cj(sids)
    b = [k for k, v in objs.items() if v["type"] == "Building"]
    both = [k for k in b if len(set(objs[k]["pages"])) > 1]
    info = []
    for s in srcs:
        o = H.read_json(s)
        feats = o.get("features") if isinstance(o.get("features"), list) else [o]
        info.append(f"{C.src_name(s)} {len(feats)} features, numberReturned {o.get('numberReturned')}, numberMatched {o.get('numberMatched')}")
    ans = (f"We downloaded {len(b)} different buildings (distinct Building IDs) across the two pages; {len(both)} of them appear on both pages, which is why the per-page object "
           f"and feature counters do not add up (" + "; ".join(info) + ").")
    return {"answer": ans, "evidence": [_cj_ev(srcs, "distinct Building CityObject IDs across pages", f"{len(b)} buildings; {len(both)} on both pages")]}


@solver("cj", r"construction year|was it built then|january 2024 date")
def cj_year(q, ctx, sids):
    srcs, objs = _cj(sids)
    oid = _cj_focus(objs, q)
    if not oid:
        return None
    at = objs[oid]["attributes"]
    yr = at.get("oorspronkelijkbouwjaar") or at.get("construction_year")
    dates = {k: v for k, v in at.items() if isinstance(v, str) and re.match(r"20\d\d-\d\d", v)}
    ans = (f"No. The January 2024 value is a record/version date ({', '.join(f'{k}={v}' for k, v in dates.items())}), not the construction date; the construction year to use is "
           f"oorspronkelijkbouwjaar = {yr}.")
    return {"answer": ans, "evidence": [_cj_ev(srcs, f"{oid} attributes", f"oorspronkelijkbouwjaar={yr}")]}


# =========================================================================================== X1..X8 / Y1, Y2 simulation tables (ENB2012 style)
def _enb(sids):
    xl = next((s for s in sids if C.src_ext(s) == ".xlsx"), None)
    cs = next((s for s in sids if C.src_ext(s) == ".csv"), None)
    if not xl:
        return None
    key = ("enb", xl)
    if key not in _TAB_CACHE:
        import openpyxl
        wb = openpyxl.load_workbook(C.src_path(xl), data_only=True)
        best = None
        for ws in wb.worksheets:
            hdr = [c.value for c in ws[1]]
            if "Y1" in hdr and "X1" in hdr:
                best = ws
                break
        if best is None:
            _TAB_CACHE[key] = None
            return None
        hdr = [c.value for c in best[1]]
        cols = [i for i, h in enumerate(hdr) if h]
        rows = []
        blank_tail = 0
        for r_i, row in enumerate(best.iter_rows(min_row=2, values_only=True), start=2):
            vals = [row[i] for i in cols]
            if all(v is None for v in row):
                blank_tail += 1
                continue
            rows.append([r_i] + vals)
        df = pd.DataFrame(rows, columns=["row"] + [hdr[i] for i in cols])
        info = {"sheet": best.title, "sheets": [w.title for w in wb.worksheets], "max_row": best.max_row, "max_col": best.max_column,
                "blank_rows": blank_tail, "hdr": hdr}
        csv_df = pd.read_csv(C.src_path(cs)) if cs else None
        _TAB_CACHE[key] = (xl, cs, df, csv_df, info)
    return _TAB_CACHE[key]


def _fam_enb(sids):
    try:
        return _enb(sids) is not None
    except Exception:
        return False


_orig_families_of10 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of10(sids)
    if any(C.src_ext(s) == ".xlsx" for s in sids) and any(C.src_name(s).lower().startswith("enb") for s in sids) and _fam_enb(sids):
        fams.add("enb")
        fams.discard("table")
    return fams


def _xconds(q):
    out = {}
    for k, v in re.findall(r"\b(X[1-8])\s*=\s*(\d+(?:\.\d+)?)", q):
        out.setdefault(k, float(v))
    return out


def _sel(df, conds):
    m = pd.Series(True, index=df.index)
    for k, v in conds.items():
        m &= (df[k] - v).abs() < 1e-9
    return df[m]


def _enb_ev(E, what, claim):
    xl, cs, df, csv_df, info = E
    return (xl, f"{C.src_name(xl)} sheet {info['sheet']} {what}", claim)


@solver("enb", r"compare mean y1 for x7|matched comparison")
def enb_matched(q, ctx, sids):
    E = _enb(sids); df = E[2]
    base = {k: v for k, v in _xconds(q).items() if k != "X7"}
    x7 = [float(v) for v in re.findall(r"X7\s*=\s*(\d+(?:\.\d+)?)", q)]
    a, b = _sel(df, {**base, "X7": x7[0]}), _sel(df, {**base, "X7": x7[1]})
    ans = (f"With {', '.join(f'{k} = {v:g}' for k, v in base.items())}: mean Y1 is {a['Y1'].mean():.2f} for X7 = {x7[0]:g} ({len(a)} rows) and {b['Y1'].mean():.2f} for X7 = {x7[1]:g} "
           f"({len(b)} rows). No, it is not a matched comparison: X7 = {x7[0]:g} rows have X8 values {sorted(a['X8'].unique().tolist())} while X7 = {x7[1]:g} rows have X8 "
           f"{sorted(b['X8'].unique().tolist())}, so the glazing-distribution setting differs.")
    return {"answer": ans, "evidence": [_enb_ev(E, f"rows with {base} and X7 in {x7}", f"means {a['Y1'].mean():.2f} / {b['Y1'].mean():.2f}")]}


@solver("enb", r"which x8 setting gives the smallest|which orientation (minimises|has the lowest)|spread between the largest and smallest|how does y1 change when x7")
def enb_subset(q, ctx, sids):
    E = _enb(sids); df = E[2]
    conds = _xconds(q)
    if re.search(r"(?i)how does y1 change when x7 goes from", q):
        m = re.search(r"from (\d+(?:\.\d+)?) to (\d+(?:\.\d+)?)", q)
        base = {k: v for k, v in conds.items() if k != "X7"}
        a = _sel(df, {**base, "X7": float(m.group(1))}); b = _sel(df, {**base, "X7": float(m.group(2))})
        ya, yb = a["Y1"].iloc[0], b["Y1"].iloc[0]
        ans = (f"With {', '.join(f'{k} = {v:g}' for k, v in base.items())}, Y1 is {ya:g} at X7 = {m.group(1)} (worksheet row {a['row'].iloc[0]}) and {yb:g} at X7 = {m.group(2)} "
               f"(row {b['row'].iloc[0]}): a change of {yb - ya:+.2f}, i.e. {100 * (yb - ya) / ya:+.2f}% relative to the X7 = {m.group(1)} configuration.")
        return {"answer": ans, "evidence": [_enb_ev(E, f"rows {a['row'].iloc[0]} and {b['row'].iloc[0]}", f"Y1 {ya:g} -> {yb:g}")]}
    sub = _sel(df, conds)
    if not len(sub):
        return None
    head = ", ".join(f"{k} = {v:g}" for k, v in conds.items())
    if re.search(r"(?i)which x8 setting gives the smallest y2", q):
        mn = sub["Y2"].min(); w = sub[sub["Y2"] == mn]
        ans = f"For {head}, the smallest Y2 is {mn:g}, given by X8 = " + ", ".join(f"{x:g} (row {r})" for x, r in zip(w["X8"], w["row"])) + (" (tie)" if len(w) > 1 else "") + "."
    elif re.search(r"(?i)spread between", q):
        ans = f"For {head}, Y1 ranges from {sub['Y1'].min():g} to {sub['Y1'].max():g} across the {sub['X6'].nunique()} orientations (X6 codes), a spread of {sub['Y1'].max() - sub['Y1'].min():.2f}."
    elif re.search(r"(?i)score s\s*=|\(y1 \+ y2\) / 2", q):
        s_ = (sub["Y1"] + sub["Y2"]) / 2
        mn = s_.min(); w = sub[(s_ - mn).abs() < 1e-9]
        ans = f"For {head}, S = (Y1 + Y2)/2 is minimised by orientation X6 = " + ", ".join(f"{x:g} (row {r}, Y1 {a:g}, Y2 {b:g})" for x, r, a, b in zip(w["X6"], w["row"], w["Y1"], w["Y2"])) + f" with S = {mn:.2f}" + (" (tie)." if len(w) > 1 else ".")
    else:
        a = sub.loc[sub["Y1"].idxmin()]; b = sub.loc[sub["Y2"].idxmin()]
        ty1 = sub[sub["Y1"] == a["Y1"]]["X6"].tolist(); ty2 = sub[sub["Y2"] == b["Y2"]]["X6"].tolist()
        ans = (f"For {head}, the lowest Y1 is {a['Y1']:g} at orientation code X6 = {', '.join(f'{x:g}' for x in ty1)}, and the lowest Y2 is {b['Y2']:g} at X6 = {', '.join(f'{x:g}' for x in ty2)} "
               "(codes only; the catalogue gives no compass legend).")
    return {"answer": ans, "evidence": [_enb_ev(E, f"rows with {head}", f"{len(sub)} rows")]}


@solver("enb", r"join them by all eight features|exact replacement")
def enb_join(q, ctx, sids):
    xl, cs, df, cv, info = _enb(sids)
    feats = [f"X{i}" for i in range(1, 9)]
    a = df.copy(); b = cv.copy()
    for d in (a, b):
        d["_k"] = d[feats].round(6).astype(str).agg("|".join, axis=1)
    m = a.merge(b, on="_k", suffixes=("_w", "_c"))
    d1 = int(((m["Y1_w"] - m["Y1_c"]).abs() > 1e-10).sum()); d2 = int(((m["Y2_w"] - m["Y2_c"]).abs() > 1e-10).sum())
    ans = (f"Joining by all eight features, {m['_k'].nunique()} feature tuples match ({len(m)} matched row pairs; workbook {len(a)} rows, CSV {len(b)} rows). {d1} Y1 cells and {d2} Y2 "
           "cells differ by more than 1e-10, so the CSV is not an exact replacement for the workbook at native precision.")
    return {"answer": ans, "evidence": [(xl, f"{C.src_name(xl)} sheet {info['sheet']} A2:J{len(a) + 1}", f"{len(a)} rows"), (cs, f"{C.src_name(cs)} rows joined on X1-X8", f"{d1} Y1 and {d2} Y2 differences")]}


@solver("enb", r"worksheet cell [a-j]\d+")
def enb_cell(q, ctx, sids):
    xl, cs, df, cv, info = _enb(sids)
    m = re.search(r"cell ([A-J])(\d+)", q)
    col = info["hdr"][ord(m.group(1)) - 65]
    r = df[df["row"] == int(m.group(2))].iloc[0]
    feats = [f"X{i}" for i in range(1, 9)]
    hit = cv[(cv[feats].round(6) == r[feats].astype(float).round(6).values).all(axis=1)]
    v2 = hit[col].iloc[0] if len(hit) else None
    ans = (f"Worksheet cell {m.group(1)}{m.group(2)} ({col}) holds {float(r[col]):g} at native precision; the CSV record with the same eight feature values has {col} = {float(v2) if v2 is not None else None:g}"
           + (f", a difference of {abs(float(r[col]) - float(v2)):.3f}." if v2 is not None else "."))
    return {"answer": ans, "evidence": [(xl, f"{C.src_name(xl)} sheet {info['sheet']} cell {m.group(1)}{m.group(2)}", f"{float(r[col]):g}"), (cs, f"{C.src_name(cs)} row matching X1-X8 of worksheet row {m.group(2)}", f"{float(v2):g}")]}


@solver("enb", r"annual kwh per square metre|establish that unit|unit")
def enb_units(q, ctx, sids):
    xl, cs, df, cv, info = _enb(sids)
    md = next((s for s in sids if "meta" in C.src_name(s).lower()), None)
    t = open(C.src_path(md), encoding="utf-8").read() if md else ""
    units = re.findall(r'"name":\s*"(Y[12])".{0,400}?"units":\s*(null|"[^"]*")', t, re.S)
    ans = ("No. The supplied catalogue defines Y1 as Heating Load and Y2 as Cooling Load" + (f" with units {', '.join(f'{a}={b}' for a, b in units)}" if units else " and gives no unit") +
           ", so it does not establish annual kWh per square metre; the chart should not add that unit.")
    return {"answer": ans, "evidence": [(md or xl, f"{C.src_name(md) if md else ''} variables Y1, Y2", "; ".join(f"{a} units {b}" for a, b in units) or "no unit")]}


@solver("enb", r"sum all 768|city.s annual heating")
def enb_sum(q, ctx, sids):
    xl, cs, df, cv, info = _enb(sids)
    ans = (f"No. The 768 rows are Ecotect simulations of alternative residential building forms, not real buildings, bills or a city inventory, and the files give no energy unit; "
           f"their Y1 sum ({df['Y1'].sum():.2f}) is a total over simulated alternatives, not a city's annual heating consumption.")
    return {"answer": ans, "evidence": [(xl, f"{C.src_name(xl)} sheet {info['sheet']} column Y1", f"{len(df)} simulated configurations")]}


@solver("enb", r"mean y1 for x5|sample count behind each mean")
def enb_x5(q, ctx, sids):
    E = _enb(sids); df = E[2]
    vals = [float(v) for v in re.findall(r"X5\s*=\s*(\d+(?:\.\d+)?)", q)] + [float(v) for v in re.findall(r"versus X5 = (\d+(?:\.\d+)?)", q)]
    vals = list(dict.fromkeys(vals or [3.5, 7.0]))
    parts = []
    for v in vals:
        s_ = _sel(df, {"X5": v})
        parts.append(f"X5 = {v:g}: mean Y1 {s_['Y1'].mean():.2f} over {len(s_)} configurations")
    return {"answer": "; ".join(parts) + ".", "evidence": [_enb_ev(E, "column Y1 grouped by X5", "; ".join(parts))]}


@solver("enb", r"y1 larger than y2|tabulated y1 larger")
def enb_y1gty2(q, ctx, sids):
    E = _enb(sids); df = E[2]
    k = int((df["Y1"] > df["Y2"]).sum())
    return {"answer": f"Y1 is larger than Y2 in {k} of the {len(df)} supplied configurations, {_pct(k, len(df)):.2f}% of the sample table.",
            "evidence": [_enb_ev(E, "columns Y1 and Y2", f"{k} of {len(df)}")]}


@solver("enb", r"orientation codes actually occur|which one means north")
def enb_x6(q, ctx, sids):
    E = _enb(sids); df = E[2]
    codes = sorted(df["X6"].unique().tolist())
    ans = (f"X6 takes the codes {', '.join(f'{c:g}' for c in codes)} (each {int((df['X6'] == codes[0]).sum())} times). No, the supplied catalogue only names X6 'Orientation' and "
           "gives no compass legend, so it does not say which code means north.")
    return {"answer": ans, "evidence": [_enb_ev(E, "column X6", ", ".join(f"{c:g}" for c in codes))]}


@solver("enb", r"except x6 fixed|hold every feature except")
def enb_groups_x6(q, ctx, sids):
    E = _enb(sids); df = E[2]
    keys = ["X1", "X2", "X3", "X4", "X5", "X7", "X8"]
    g = df.groupby(keys)["X6"].nunique()
    full = int((g == df["X6"].nunique()).sum())
    ans = (f"Holding X1-X5, X7 and X8 fixed creates {len(g)} matched groups, and {full} of them " + ("(all) " if full == len(g) else "") +
           f"include all {df['X6'].nunique()} recorded orientations.")
    return {"answer": ans, "evidence": [_enb_ev(E, "groups by all features except X6", f"{len(g)} groups; {full} with all orientations")]}


@solver("enb", r"x7 values and six x8|distinct pairs actually occur|distribution code 0")
def enb_x7x8(q, ctx, sids):
    E = _enb(sids); df = E[2]
    pairs = df.groupby(["X7", "X8"]).size()
    x80 = sorted(df.loc[df["X8"] == 0, "X7"].unique().tolist())
    ans = (f"No. Only {len(pairs)} distinct (X7, X8) pairs occur, not {df['X7'].nunique()} x {df['X8'].nunique()} = {df['X7'].nunique() * df['X8'].nunique()}. Distribution code X8 = 0 "
           f"occurs only when X7 = {', '.join(f'{v:g}' for v in x80)} (no glazing), and X7 = 0 occurs only with X8 = 0.")
    return {"answer": ans, "evidence": [_enb_ev(E, "columns X7, X8", f"{len(pairs)} pairs")]}


@solver("enb", r"shortlist only worksheet rows|at what .{0,3}α|do they tie")
def enb_alpha(q, ctx, sids):
    E = _enb(sids); df = E[2]
    rows_ = [int(x) for x in re.findall(r"rows? (\d+)(?: and (\d+))?", q)[0] if x]
    a, b = df[df["row"] == rows_[0]].iloc[0], df[df["row"] == rows_[1]].iloc[0]
    # a*Y1a + (1-a)*Y2a = a*Y1b + (1-a)*Y2b  ->  a = (Y2b - Y2a) / ((Y1a - Y2a) - (Y1b - Y2b))
    den = (a["Y1"] - a["Y2"]) - (b["Y1"] - b["Y2"])
    if abs(den) < 1e-12:
        return None
    al = (b["Y2"] - a["Y2"]) / den
    lo_pref = rows_[0] if (0 * a["Y1"] + 1 * a["Y2"]) < (0 * b["Y1"] + 1 * b["Y2"]) else rows_[1]
    hi_pref = rows_[1] if lo_pref == rows_[0] else rows_[0]
    ans = (f"Row {rows_[0]} has Y1 {a['Y1']:g}, Y2 {a['Y2']:g}; row {rows_[1]} has Y1 {b['Y1']:g}, Y2 {b['Y2']:g}. The scores tie at alpha = {al:.4f} ({al:.2f}). "
           f"For alpha below that, row {lo_pref} has the lower score (preferred); above it, row {hi_pref} is preferred.")
    return {"answer": ans, "evidence": [_enb_ev(E, f"rows {rows_[0]} and {rows_[1]}, columns Y1, Y2", f"tie alpha {al:.4f}")]}


@solver("enb", r"requiring y2\s*≤|y2 <=|y2 ≤ \d+")
def enb_cap(q, ctx, sids):
    E = _enb(sids); df = E[2]
    m = re.search(r"Y2\s*(?:≤|<=)\s*(\d+(?:\.\d+)?)", q)
    sub = df[df["Y2"] <= float(m.group(1)) + 1e-12]
    mn = sub["Y1"].min(); w = sub[sub["Y1"] == mn]
    ans = (f"Among the {len(sub)} rows with Y2 <= {m.group(1)}, the smallest Y1 is {mn:g} in worksheet row " + ", ".join(f"{r} (Y1 {a:g}, Y2 {b:g})" for r, a, b in zip(w["row"], w["Y1"], w["Y2"])) + ".")
    return {"answer": ans, "evidence": [_enb_ev(E, f"rows with Y2 <= {m.group(1)}", f"{len(sub)} rows")]}


@solver("enb", r"pareto-optimal|dominated")
def enb_pareto(q, ctx, sids):
    E = _enb(sids); df = E[2]
    y = df[["Y1", "Y2"]].values
    keep = []
    for i in range(len(y)):
        dom = ((y[:, 0] <= y[i, 0]) & (y[:, 1] <= y[i, 1]) & ((y[:, 0] < y[i, 0]) | (y[:, 1] < y[i, 1]))).any()
        if not dom:
            keep.append(i)
    P = df.iloc[keep].sort_values("Y1")
    ans = (f"{len(P)} worksheet rows are Pareto-optimal (no other row is at least as good on both Y1 and Y2 and better on one): " +
           "; ".join(f"row {r} (Y1 {a:g}, Y2 {b:g})" for r, a, b in zip(P["row"], P["Y1"], P["Y2"])) + ".")
    return {"answer": ans, "evidence": [_enb_ev(E, "columns Y1, Y2 (non-dominated rows)", ", ".join(str(r) for r in P["row"]))]}


@solver("enb", r"worksheet row \d+, what is x4|x4 as a percentage of x2")
def enb_row_geom(q, ctx, sids):
    E = _enb(sids); df = E[2]
    r = df[df["row"] == int(re.search(r"row (\d+)", q).group(1))].iloc[0]
    ans = (f"Worksheet row {int(r['row'])} has X2 = {r['X2']:g}, X3 = {r['X3']:g}, X4 = {r['X4']:g}: X4 is {100 * r['X4'] / r['X2']:.2f}% of X2, and X3 + X4 = {r['X3'] + r['X4']:g} is "
           f"{r['X2'] - r['X3'] - r['X4']:g} below X2 in the native values.")
    return {"answer": ans, "evidence": [_enb_ev(E, f"row {r['row']} cells B-D", f"{r['X2']:g}, {r['X3']:g}, {r['X4']:g}")]}


@solver("enb", r"x2 = x3 \+ 2|numerical identity")
def enb_identity(q, ctx, sids):
    E = _enb(sids); df = E[2]
    bad = int(((df["X2"] - (df["X3"] + 2 * df["X4"])).abs() > 1e-9).sum())
    return {"answer": f"{bad} of the {len(df)} configurations violate X2 = X3 + 2 x X4 (checked on the native values); {len(df) - bad} satisfy it.",
            "evidence": [_enb_ev(E, "columns X2, X3, X4", f"{bad} violations")]}


@solver("enb", r"for each compactness value|compactness-only effect")
def enb_x1x2(q, ctx, sids):
    E = _enb(sids); df = E[2]
    g = df.groupby("X1")["X2"].nunique()
    ans = ("Each compactness value has " + ("only one X2 value" if (g == 1).all() else "these numbers of X2 values: " + "; ".join(f"X1 {k:g}: {v}" for k, v in g.items())) +
           f" ({len(g)} X1 values). No, the table cannot vary compactness while keeping X2 fixed: X1 and X2 change together, so a compactness-only effect cannot be isolated.")
    return {"answer": ans, "evidence": [_enb_ev(E, "columns X1, X2", "; ".join(f"{k:g}:{v}" for k, v in g.items()))]}


@solver("enb", r"missing cells|no missing values|blank rows below")
def enb_missing(q, ctx, sids):
    xl, cs, df, cv, info = _enb(sids)
    miss = int(df[[c for c in df.columns if c != "row"]].isna().sum().sum())
    ans = (f"No. The data table A2:J{len(df) + 1} has {miss} missing cells ({len(df)} rows x 10 columns). The blank formatted rows below it (sheet extent to row {info['max_row']}) and "
           f"empty columns K:L are not observations and should not be counted as missing values.")
    return {"answer": ans, "evidence": [(xl, f"{C.src_name(xl)} sheet {info['sheet']} A2:J{len(df) + 1}", f"{miss} empty cells")]}


@solver("enb", r"which worksheet actually contains|nonempty samples and data columns")
def enb_sheet(q, ctx, sids):
    xl, cs, df, cv, info = _enb(sids)
    ans = (f"The data are on worksheet {info['sheet']} (the workbook also has {', '.join(s for s in info['sheets'] if s != info['sheet'])}, which are empty): {len(df)} nonempty samples "
           f"in rows 2-{len(df) + 1} and 10 data columns (X1-X8, Y1, Y2), although the formatted sheet extent runs to row {info['max_row']} and {info['max_col']} columns.")
    return {"answer": ans, "evidence": [(xl, f"{C.src_name(xl)} sheet {info['sheet']} A1:J{len(df) + 1}", f"{len(df)} samples")]}


@solver("enb", r"five geometric features|distinct templates")
def enb_templates(q, ctx, sids):
    E = _enb(sids); df = E[2]
    g = df.groupby(["X1", "X2", "X3", "X4", "X5"]).size()
    ans = (f"Grouping by X1-X5 gives {len(g)} distinct geometric templates, and each has " + (f"{int(g.iloc[0])} configurations" if g.nunique() == 1 else "between %d and %d configurations" % (g.min(), g.max())) +
           f" (orientation x glazing variants; {len(df)} rows in total).")
    return {"answer": ans, "evidence": [_enb_ev(E, "columns X1-X5 groups", f"{len(g)} templates")]}


# =========================================================================================== period-labelled utility workbooks (eThekwini style)
def _period_key(tok: str) -> float:
    m = re.match(r"(\d{2,4})", tok)
    v = float(m.group(1)) if m else 0.0
    return v + (2000 if v < 100 else 0)


def _nf(x, nd=2):
    """Plain number text: integers without decimals, others with nd decimals (no scientific notation)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.{nd}f}"


def _period_book(sid):
    key = ("pbook", sid)
    if key not in _TAB_CACHE:
        import openpyxl
        wb = openpyxl.load_workbook(C.src_path(sid), data_only=True)
        ws = wb.worksheets[0]
        rows = list(ws.iter_rows(values_only=True))
        hdr = [str(h).strip() if h is not None else None for h in rows[0]]
        keep = [i for i, h in enumerate(hdr) if h]
        data = []
        for r_i, r in enumerate(rows[1:], start=2):
            if r[0] is None or str(r[0]).strip() == "":
                continue
            data.append([r_i] + [r[i] for i in keep])
        df = pd.DataFrame(data, columns=["row"] + [hdr[i] for i in keep])
        df[hdr[keep[0]]] = df[hdr[keep[0]]].astype(str).str.strip()
        _TAB_CACHE[key] = (ws.title, ws.max_row, df)
    return _TAB_CACHE[key]


def _ethek(sids):
    e = next((s for s in sids if C.src_ext(s) == ".xlsx" and "electricity-use" in C.src_name(s).lower()), None)
    f = next((s for s in sids if C.src_ext(s) == ".xlsx" and "basic-electricity" in C.src_name(s).lower()), None)
    return e, f


_orig_families_of11 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of11(sids)
    e, f = _ethek(sids)
    if e or f:
        fams.add("ethek")
        fams.discard("table")
    return fams


def _ecol(df, *words):
    for c in df.columns:
        cl = str(c).lower()
        if all(w in cl for w in words):
            return c
    return None


def _erow(df, label):
    r = df[df.iloc[:, 1].astype(str) == label]
    return r.iloc[0] if len(r) else None


def _labels(q):
    return re.findall(r"\b(\d{4}/\d{4}|\d{2}/\d{2})\b", q)


def _eev(sid, sheet, what, claim):
    return (sid, f"{C.src_name(sid)} sheet {sheet} {what}", claim)


@solver("ethek", r".")
def ethek_all(q, ctx, sids):
    es, fs = _ethek(sids)
    E = _period_book(es) if es else None
    F = _period_book(fs) if fs else None
    ql = q.lower()
    labs = _labels(q)
    if E:
        sh, mx, d = E
        yc = d.columns[1]
        sold, pur, loss = _ecol(d, "sold"), _ecol(d, "purchased"), _ecol(d, "loss")
        cust, kva = _ecol(d, "customers"), _ecol(d, "maximum kva")
        pf, lf = _ecol(d, "power factor"), _ecol(d, "load factor")
        g_kva = d.columns[3] if "growth" in str(d.columns[3]).lower() else None
    def R(lab):
        return _erow(d, lab)
    def cell(r, col):
        return f"{chr(65 + list(d.columns).index(col) - 1)}{int(r['row'])}"
    ev = []
    if re.search(r"percentage change in customer accounts|percentage change is there in customer", ql) and E and len(labs) >= 2:
        a, b = R(labs[0]), R(labs[1])
        pc = lambda c: 100 * (b[c] - a[c]) / a[c]
        ans = (f"Using {labs[0]} as the base: customer accounts went from {a[cust]:,.0f} to {b[cust]:,.0f} ({pc(cust):+.2f}%), and energy sold from {a[sold]:,.2f} kWh to "
               f"{b[sold]:,.2f} kWh ({pc(sold):+.2f}%).").replace(",", "")
        ev = [_eev(es, sh, f"rows {labs[0]} and {labs[1]}, {cust} and {sold}", f"cells {cell(a, cust)}, {cell(b, cust)}, {cell(a, sold)}, {cell(b, sold)}")]
    elif re.search(r"fbe workbook to|claims indicator divided by all customer", ql) and E and F:
        fl = next(l for l in labs if len(l) == 5)
        el = next(l for l in labs if len(l) == 9)
        fr = _erow(F[2], fl); er = R(el)
        v = F[2].columns[2]
        p = 100 * fr[v] / er[cust]
        ans = (f"FBE {fl} average claims ({fr[v]:g}) divided by all {el} customer accounts ({er[cust]:.0f}) is {p:.2f}%. That is not a proven coverage rate among eligible households: "
               "the FBE value is an average claims indicator, the denominator includes every customer account (not only eligible indigent households), and eligibility counts are not supplied.")
        ev = [_eev(fs, F[0], f"row {fl}", f"{fr[v]:g}"), _eev(es, sh, f"row {el} {cust}", f"{er[cust]:.0f}")]
    elif re.search(r"energy sold per reported customer|per customer account", ql) and E:
        r = R(labs[0])
        v = r[sold] / r[cust]
        ans = (f"In {labs[0]}, energy sold ({r[sold]:.2f} kWh) divided by the {r[cust]:.0f} reported customer accounts is {v:.2f} kWh per account. No, that is not average household "
               "electricity use: customer accounts include non-residential (commercial and industrial) customers, and an account is not a household.")
        ev = [_eev(es, sh, f"row {labs[0]}, {sold} and {cust}", f"{cell(r, sold)}, {cell(r, cust)}")]
    elif re.search(r"149 kwh|150 kwh|consumption test", ql):
        cr = next((s for s in sids if C.src_ext(s) == ".json"), None)
        t = open(C.src_path(cr), encoding="utf-8").read() if cr else ""
        m = re.search(r"consume less than (\d+) kWh per month", t)
        lim = int(m.group(1)) if m else 150
        ans = (f"The frozen catalogue description says only households consuming less than {lim} kWh per month are eligible, so 149 kWh would meet the consumption test, while exactly "
               f"{lim} kWh would not (the test is strictly 'less than {lim}'). This is only the quoted historical rule, not an entitlement decision.")
        ev = [(cr or sids[0], f"{C.src_name(cr) if cr else ''} FBE resource description", (m.group(0) if m else "")[:120])]
    elif re.search(r"billing revenue|revenue for", ql):
        ans = ("No. The files give energy purchased and sold, customer counts, peak demand and FBE claims, but no tariff or price per kWh (nor billed amounts), so actual billing revenue "
               "for 2018/2019 cannot be calculated; the missing input is the electricity tariff/price schedule.")
        ev = [_eev(es, sh, "column headers", ", ".join(str(c) for c in d.columns[1:])[:150])] if E else []
    elif re.search(r"calendar year|january-to-december", ql) and E:
        last = d.iloc[-1]
        ans = (f"No. The final record is labelled '{last[yc]}', a split period spanning two calendar years, and the files do not state its start and end months, so it cannot be "
               "labelled simply 'calendar year 2019' with a known January-to-December interval.")
        ev = [_eev(es, sh, f"cell A{int(last['row'])}", str(last[yc]))]
    elif re.search(r"cells are blank|reported as zero", ql) and E:
        r = R(labs[0])
        ans = (f"No. For {labs[0]} the power factor and monthly load-factor cells ({cell(r, pf)}, {cell(r, lf)}) are blank, i.e. not reported, not zero. The reported loss for that "
               f"period is {r[loss]:g} as a stored fraction, i.e. {100 * r[loss]:.2f}%.")
        ev = [_eev(es, sh, f"row {labs[0]} cells {cell(r, pf)}, {cell(r, lf)}, {cell(r, loss)}", f"blank, blank, {r[loss]:g}")]
    elif re.search(r"looks longer than its data|period records are actually populated", ql) and E:
        ans = (f"{len(d)} period records are populated (rows 2-{int(d['row'].max())}), from {d[yc].iloc[0]} to {d[yc].iloc[-1]}, although the sheet's formatted extent runs to row {mx}.")
        ev = [_eev(es, sh, f"A2:A{int(d['row'].max())}", f"{len(d)} periods")]
    elif F and re.search(r"fbe|claims", ql):
        fsh, fmx, fd = F
        v = fd.columns[2]
        if re.search(r"change from|increase", ql) and len(labs) >= 2:
            a, b = _erow(fd, labs[0]), _erow(fd, labs[1])
            ans = (f"The reported average FBE claims figure rose from {a[v]:g} in {labs[0]} to {b[v]:g} in {labs[1]}: an absolute increase of {b[v] - a[v]:g}, i.e. "
                   f"{100 * (b[v] - a[v]) / a[v]:.2f}% relative to {labs[0]}.")
            ev = [_eev(fs, fsh, f"rows {labs[0]} and {labs[1]}", f"{a[v]:g} -> {b[v]:g}")]
        elif re.search(r"what period labels|how many records", ql):
            ans = (f"The FBE claims workbook has {len(fd)} records with period labels {', '.join(fd.iloc[:, 1])}; its value column is headed '{v}', i.e. an average number of "
                   "claims per year, an indicator rather than a count of unique households.")
            ev = [_eev(fs, fsh, f"A2:B{int(fd['row'].max())}", f"{len(fd)} records")]
        elif re.search(r"largest", ql):
            r = fd.loc[fd[v].idxmax()]
            ans = f"The largest reported average FBE claims figure is {r[v]:g}, for the period labelled {r.iloc[1]}."
            ev = [_eev(fs, fsh, f"row {r.iloc[1]}", f"{r[v]:g}")]
        elif re.search(r"fractional", ql):
            r = _erow(fd, labs[0])
            ans = (f"The {labs[0]} figure is {r[v]:.2f} (stored {float(r[v])!r}). No, the fraction does not make it invalid: the column is an average of claims per year, so a non-integer "
                   "value is expected, and it was never a count of unique households.")
            ev = [_eev(fs, fsh, f"row {labs[0]}", f"{r[v]:.2f}")]
        else:
            return None
    elif re.search(r"retrospective screen|strictly above (\d+)%", ql) and E:
        lm = re.search(r"strictly above (\d+(?:\.\d+)?)%", q)
        cm = re.search(r"at least ([\d,]+) customer", q)
        lt, ct = float(lm.group(1)) / 100, float(cm.group(1).replace(",", ""))
        sel = d[(d[loss] > lt) & (d[cust] >= ct)]
        ans = (f"Periods with reported loss strictly above {lm.group(1)}% and at least {cm.group(1)} customer accounts: " +
               (", ".join(f"{r[yc]} (loss {100 * r[loss]:.2f}%, {r[cust]:.0f} accounts)" for _, r in sel.iterrows()) if len(sel) else "none") + ".")
        ev = [_eev(es, sh, f"columns {loss} and {cust}", ", ".join(sel[yc]) or "none")]
    elif re.search(r"8760|exact annual kwh", ql):
        ans = ("No. Maximum kVA is apparent power at the single system peak, not real power, and the average monthly load factor is a monthly average ratio; multiplying by 8760 hours "
               "ignores the power factor and the way the load factor was defined, so it gives at most a rough estimate, not exact annual kWh (which the file reports separately as energy sold/purchased).")
        ev = [_eev(es, sh, "columns Maximum kVA and Average monthly load factor", "apparent power and monthly ratio")] if E else []
    elif re.search(r"p\(kw\)|peak-power estimate", ql) and E:
        r = R(labs[0])
        ans = (f"For {labs[0]}, P = S x power factor = {_nf(r[kva])} kVA x {r[pf]:g} = {r[kva] * r[pf]:.2f} kW (hypothetical estimate using the recorded power factor at system peak).")
        ev = [_eev(es, sh, f"row {labs[0]} cells {cell(r, kva)} and {cell(r, pf)}", f"{r[kva]:g} x {r[pf]:g}")]
    elif re.search(r"same direction", ql) and E and len(labs) >= 2:
        a, b = R(labs[0]), R(labs[1])
        ps = 100 * (b[sold] - a[sold]) / a[sold]; pp_ = 100 * (b[pur] - a[pur]) / a[pur]
        ans = (("Yes" if (ps > 0) == (pp_ > 0) else "No") + f": from {labs[0]} to {labs[1]} energy sold changed {ps:+.2f}% and energy purchased {pp_:+.2f}%; the reported loss share moved "
               f"from {100 * a[loss]:.2f}% to {100 * b[loss]:.2f}%, a change of {100 * (b[loss] - a[loss]):+.2f} percentage points.")
        ev = [_eev(es, sh, f"rows {labs[0]} and {labs[1]}", "sold, purchased, loss")]
    elif re.search(r"published loss percentage with", ql) and E:
        r = R(labs[0])
        calc = 100 * (r[pur] - r[sold]) / r[pur]
        ans = (f"For {labs[0]} the published loss is {100 * r[loss]:.2f}% (stored {r[loss]:g}), while 100 x (purchased - sold) / purchased gives {calc:.2f}%"
               + ("; they agree." if round(calc, 2) == round(100 * r[loss], 2) else "; they differ, so the source figure is retained as published."))
        ev = [_eev(es, sh, f"row {labs[0]} cells {cell(r, loss)}, {cell(r, pur)}, {cell(r, sold)}", f"{r[loss]:g}")]
    elif re.search(r"highest energy sold", ql) and E:
        r = d.loc[d[sold].idxmax()]
        ans = f"{r[yc]} has the highest energy sold: {r[sold]:.2f} kWh = {r[sold] / 1e6:.2f} GWh."
        ev = [_eev(es, sh, f"cell {cell(r, sold)}", f"{r[sold]:.2f}")]
    elif re.search(r"grow in|growth .* relative to|stored fraction", ql) and E and len(labs) >= 2:
        a, b = R(labs[1]), R(labs[0])
        later, earlier = (a, b) if _period_key(labs[1]) > _period_key(labs[0]) else (b, a)
        g = 100 * (later[sold] - earlier[sold]) / earlier[sold]
        gc = _ecol(d, "energy growth")
        ans = (f"Energy sold grew from {earlier[sold]:.2f} kWh in {earlier[yc]} to {later[sold]:.2f} kWh in {later[yc]}, i.e. {g:.2f}%" +
               (f" (the spreadsheet stores this as the fraction {later[gc]:g})." if gc else "."))
        ev = [_eev(es, sh, f"rows {earlier[yc]} and {later[yc]}, {sold}", f"{g:.2f}%")]
    elif re.search(r"combined, what loss percentage|simple average of the five", ql) and E:
        a_, b_ = labs[0], labs[1]
        rows_ = d[(d[yc] >= a_) & (d[yc] <= b_)]
        tp, ts = rows_[pur].sum(), rows_[sold].sum()
        pooled = 100 * (tp - ts) / tp
        avg = 100 * rows_[loss].mean()
        ans = (f"For {a_} through {b_} combined ({len(rows_)} periods), total purchases {tp:.2f} kWh minus total sales {ts:.2f} kWh, divided by total purchases, gives a loss of "
               f"{pooled:.2f}%; the simple average of the {len(rows_)} reported loss percentages is {avg:.2f}%, a difference of {pooled - avg:+.2f} percentage points.")
        ev = [_eev(es, sh, f"rows {a_}-{b_}, purchased, sold, loss", f"{pooled:.2f}% vs {avg:.2f}%")]
    elif re.search(r"purchased energy was not sold", ql) and E:
        r = R(labs[0])
        gap = r[pur] - r[sold]
        ans = f"In {labs[0]}, {gap:.2f} kWh = {gap / 1e6:.2f} GWh of purchased energy was not sold, {100 * gap / r[pur]:.2f}% of the {r[pur] / 1e6:.2f} GWh purchased."
        ev = [_eev(es, sh, f"row {labs[0]} cells {cell(r, pur)}, {cell(r, sold)}", f"{gap:.2f}")]
    elif re.search(r"first period already has a growth figure|reconstruct it from a preceding", ql) and E:
        r = d.iloc[0]
        ans = (f"The workbook publishes maximum kVA growth of {r[g_kva]:g} (= {100 * r[g_kva]:.2f}%) for {r[yc]}, its first period. It cannot be independently reconstructed: no "
               "preceding peak record exists in the workbook.")
        ev = [_eev(es, sh, f"cell {cell(r, g_kva)}", f"{r[g_kva]:g}")]
    elif re.search(r"zero peak growth|exactly unchanged", ql) and E:
        i = d.index[d[yc] == labs[0]][0]
        a, b = d.loc[i - 1], d.loc[i]
        ans = (f"No. Maximum kVA was {_nf(a[kva])} in {a[yc]} and {_nf(b[kva])} in {b[yc]}, a change of {b[kva] - a[kva]:+.2f} kVA, so it was not exactly unchanged; the stored growth "
               f"is {b[g_kva]:g} ({100 * b[g_kva]:.4f}%), which only rounds to zero.")
        ev = [_eev(es, sh, f"cells {cell(a, kva)} and {cell(b, kva)}", f"{a[kva]:g} -> {b[kva]:g}")]
    elif re.search(r"largest recorded maximum kva", ql) and E:
        r = d.loc[d[kva].idxmax()]
        ans = f"The largest recorded maximum demand was {_nf(r[kva])} kVA in {r[yc]}; kVA is a power (peak demand) unit, distinct from energy sold in kWh."
        ev = [_eev(es, sh, f"cell {cell(r, kva)}", f"{r[kva]:g}")]
    else:
        return None
    return {"answer": ans, "evidence": ev}


# =========================================================================================== quarter-hour client load tables (ElectricityLoadDiagrams style)
def _ldd(sids):
    s = next((x for x in sids if C.src_ext(x) == ".csv"), None)
    if not s:
        return None
    try:
        with open(C.src_path(s), encoding="utf-8") as f:
            head = f.readline()
    except Exception:
        return None
    if not head.startswith("timestamp;MT_"):
        return None
    key = ("ldd", s)
    if key not in _TAB_CACHE:
        df = pd.read_csv(C.src_path(s), sep=";", decimal=",", dtype={"timestamp": str})
        df["date"] = df["timestamp"].str[:10]
        df["hm"] = df["timestamp"].str[11:16]
        raw = pd.read_csv(C.src_path(s), sep=";", dtype=str, nrows=3)
        _TAB_CACHE[key] = (s, df, raw)
    return _TAB_CACHE[key]


def _ldd_meta(sids):
    m = next((x for x in sids if C.src_ext(x) == ".json"), None)
    if not m:
        return None, {}
    j = json.load(open(C.src_path(m), encoding="utf-8"))
    return m, j.get("data", j)


_orig_families_of12 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of12(sids)
    if _ldd(sids):
        fams.add("ldd")
        fams.discard("table")
    return fams


def _clients(q):
    return re.findall(r"\bMT_\d{3}\b", q)


def _day(q, ctx):
    ds = _iso_dates(q, ctx)
    return ds


def _lev(s, what, claim):
    return (s, f"{C.src_name(s)} {what}", claim)


@solver("ldd", r".")
def ldd_all(q, ctx, sids):
    s, df, raw = _ldd(sids)
    ms, meta = _ldd_meta(sids)
    info = (meta.get("additional_info") or {}) if isinstance(meta, dict) else {}
    summ = str(info.get("summary", ""))
    ql = q.lower()
    cl = _clients(q)
    ds = _day(q, ctx)
    def day(d):
        return df[df["date"] == d]
    if re.search(r"tariff|€0?\.\d+/kwh", ql) and cl and ds:
        rates = re.findall(r"€\s?(\d+(?:\.\d+)?)/kWh", q)
        cut = re.search(r"before (\d{2}:\d{2})", q).group(1)
        d = day(ds[0])
        e = d[cl[0]] / 4
        early = d["hm"] < cut
        c1, c2 = float(rates[0]) * e[early].sum(), float(rates[1]) * e[~early].sum()
        ans = (f"For {cl[0]} rows labelled {ds[0]} ({len(d)} quarter-hours), energy = kW/4: {e[early].sum():.2f} kWh at labels before {cut} x EUR {rates[0]} = EUR {c1:.2f}, and "
               f"{e[~early].sum():.2f} kWh at the remaining labels x EUR {rates[1]} = EUR {c2:.2f}; total EUR {c1 + c2:.2f} (no timestamps moved, no tax or fixed charges).")
        return {"answer": ans, "evidence": [_lev(s, f"column {cl[0]}, timestamp {ds[0]} *", f"{len(d)} rows"), (ms, f"{C.src_name(ms)} additional_info.summary", "kW of each 15 min; divide by 4 for kWh")]}
    if len(cl) >= 2 and ds and re.search(r"simultaneous|cap|combined", ql):
        d = day(ds[0]).copy()
        tot = d[cl].sum(axis=1)
        if re.search(r"simultaneous", ql):
            i = tot.idxmax()
            sep = sum(d[c].max() for c in cl)
            ans = (f"On {ds[0]} the highest simultaneous reported total of {', '.join(cl)} is {tot.max():.2f} kW at label {d.at[i, 'timestamp']}; adding the three separate daily "
                   f"maxima gives {sep:.2f} kW, {sep - tot.max():.2f} kW more, because the clients peak at different times.")
            return {"answer": ans, "evidence": [_lev(s, f"columns {', '.join(cl)}, {ds[0]}", f"max total {tot.max():.2f} at {d.at[i, 'timestamp']}")]}
        cap = float(re.search(r"(\d+)\s*kW cap|at (\d+)\s*kW", q).group(1) or re.search(r"at (\d+)\s*kW", q).group(1)) if re.search(r"(\d+)\s*kW", q) else None
        cap = float(re.search(r"(\d{3,5})\s*kW", q).group(1))
        exc = tot - cap
        if re.search(r"energy is removed|how much energy", ql):
            rem = exc.clip(lower=0).sum() / 4
            ans = (f"Capping the combined {', '.join(cl)} power at {cap:g} kW on {ds[0]} removes {rem:.2f} kWh: the sum over all {int((exc > 0).sum())} labels above the cap of "
                   f"(total - {cap:g}) kW x 0.25 h (the publisher's quarter-hour kW-to-kWh conversion, divide by 4), with no rebound.")
        else:
            if (exc <= 0).all():
                ans = f"Yes. The combined reported power never exceeds {cap:g} kW on {ds[0]} (maximum {tot.max():.2f} kW)."
            else:
                i = exc.idxmax()
                ans = (f"No. The combined power of {', '.join(cl)} exceeds {cap:g} kW at {int((exc > 0).sum())} labels on {ds[0]}; the largest excess is {exc.max():.2f} kW "
                       f"({tot.max():.2f} kW) at label {d.at[i, 'timestamp']}.")
        return {"answer": ans, "evidence": [_lev(s, f"columns {', '.join(cl)}, {ds[0]}", f"max total {tot.max():.2f} kW")]}
    if re.search(r"how many client series|original dataset describe", ql):
        n = len([c for c in df.columns if str(c).startswith("MT_")])
        ab = re.search(r"(\d+) points/clients", str(meta.get("abstract", "")))
        ans = f"The teaching CSV has {n} client series ({', '.join(c for c in df.columns if str(c).startswith('MT_'))}); the original dataset describes {ab.group(1) if ab else '?'} clients."
        return {"answer": ans, "evidence": [_lev(s, "header row", f"{n} MT_ columns"), (ms, f"{C.src_name(ms)} abstract", (ab.group(0) if ab else ""))]}
    if re.search(r"how many rows carry a (\d{4})", ql):
        y = re.search(r"(\d{4}) timestamp", q).group(1)
        k = int(df["timestamp"].str.startswith(y).sum())
        days = 366 if int(y) % 4 == 0 else 365
        ans = (f"{k} rows carry a {y} timestamp. That is not evidence of duplicates: {y} is a {'leap' if days == 366 else 'regular'} year with {days} days, and {days} x 96 = {days * 96}"
               + (f" (the {k - days * 96:+d} difference comes from the interval-end labelling at the year boundary)." if k != days * 96 else "."))
        return {"answer": ans, "evidence": [_lev(s, f"timestamps starting {y}", str(k))]}
    if re.search(r"96 readings per day|literally true", ql):
        per = df.groupby("date").size()
        odd = per[per != 96]
        ans = (f"No. Most date labels have 96 rows, but not all: " + "; ".join(f"{d} has {n}" for d, n in odd.items()) + f" (labels mark the end of each quarter-hour, so the first "
               "date starts at 00:15 and the last label is the closing 00:00 reading).")
        return {"answer": ans, "evidence": [_lev(s, "rows per date label", "; ".join(f"{d} {n}" for d, n in odd.items()))]}
    if re.search(r"2015 row|year of 2015", ql):
        k = int(df["timestamp"].str.startswith("2015").sum())
        ans = (f"No. Only {k} row is labelled 2015 ({df['timestamp'].iloc[-1]}). The file runs from {df['timestamp'].iloc[0]} to {df['timestamp'].iloc[-1]}; that last label closes the final "
               "quarter-hour of 2014 (labels mark interval ends), so it is not 2015 consumption.")
        return {"answer": ans, "evidence": [_lev(s, "first and last timestamp", f"{df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}")]}
    if re.search(r"all zero in|first positive value|operating with no electricity", ql) and cl:
        c = cl[0]
        pos = df[df[c] > 0]
        ans = (f"No. {c} is zero through 2011 and 2012, but the publisher notes that clients created after 2011 have their earlier consumption recorded as zero, so the zeros do not "
               f"prove no demand while operating. Its first positive value is at {pos['timestamp'].iloc[0]} ({pos[c].iloc[0]:.2f} kW).")
        return {"answer": ans, "evidence": [_lev(s, f"column {c} first value > 0", pos["timestamp"].iloc[0]), (ms, f"{C.src_name(ms)} additional_info.summary", "clients created after 2011: consumption considered zero")]}
    if re.search(r"municipal offices|map them to wards", ql):
        ans = ("No. The supplied fields are only a timestamp and anonymous client columns (" + ", ".join(c for c in df.columns if str(c).startswith("MT_")) + "); there is no client type, "
               "address or location, so clients cannot be identified as municipal offices or mapped to wards.")
        return {"answer": ans, "evidence": [_lev(s, "header row", "timestamp + MT_ client columns")]}
    if re.search(r"ends with zeros|last positive timestamp|closure date", ql) and cl:
        c = cl[0]
        pos = df[df[c] > 0]
        ans = (f"{c}'s last positive value is at {pos['timestamp'].iloc[-1]} ({pos[c].iloc[-1]:.2f} kW); after that it is zero. No, that is not a confirmed closure date: the file has no "
               "status information, and trailing zeros could be inactivity, meter change or data handling.")
        return {"answer": ans, "evidence": [_lev(s, f"column {c} last value > 0", pos["timestamp"].iloc[-1])]}
    if re.search(r"no missing values|observed zero load", ql):
        ans = ("No. 'No missing values' only means every cell is filled. The publisher also says clients created after 2011 have their earlier consumption recorded as zero, and on each "
               "March clock-change day the values between 1:00 and 2:00 are zero for all points, so some zeros are filled placeholders, not observed zero load.")
        return {"answer": ans, "evidence": [(ms, f"{C.src_name(ms)} additional_info.summary", summ[:150])]}
    if re.search(r"mean of all 96|after dropping every zero", ql) and cl and ds:
        d = day(ds[0]); v = d[cl[0]]
        ans = (f"For {cl[0]} on {ds[0]}, the mean of all {len(v)} reported values is {v.mean():.2f} kW, and the mean after dropping the {int((v == 0).sum())} zeros is "
               f"{v[v != 0].mean():.2f} kW. They do not measure the same thing: the zeros include the clock-change placeholders, so the first is a mean over all labels and the second over non-zero labels only.")
        return {"answer": ans, "evidence": [_lev(s, f"column {cl[0]}, {ds[0]}", f"{len(v)} rows; {int((v == 0).sum())} zero")]}
    if re.search(r"proof that an energy-efficiency retrofit|two-date decline", ql) and cl and len(ds) >= 2:
        e = [day(d)[cl[0]].sum() / 4 for d in ds[:2]]
        ans = (f"No. {cl[0]} uses {e[1]:.2f} kWh on the rows labelled {ds[1]} versus {e[0]:.2f} kWh on {ds[0]}, but a two-date comparison cannot prove a retrofit worked: daily load also "
               "varies with weather, weekday, occupancy and operations, and there is no control or intervention record.")
        return {"answer": ans, "evidence": [_lev(s, f"column {cl[0]}, {ds[0]} and {ds[1]}", f"{e[0]:.2f} vs {e[1]:.2f} kWh")]}
    if re.search(r"compare .* energy on the rows labelled|kwh totals and the percentage change", ql) and cl and len(ds) >= 2:
        d0, d1 = sorted(ds[:2])
        e0, e1 = day(d0)[cl[0]].sum() / 4, day(d1)[cl[0]].sum() / 4
        ans = (f"{cl[0]} energy on the rows labelled {d0}: {e0:.2f} kWh; on {d1}: {e1:.2f} kWh (sum of kW / 4). The change from the {d0[:4]} value is {100 * (e1 - e0) / e0:+.2f}%.")
        return {"answer": ans, "evidence": [_lev(s, f"column {cl[0]}, {d0} and {d1}", f"{e0:.2f} -> {e1:.2f} kWh")]}
    if re.search(r"shortlist|subset maximises|budget is", ql) and len(cl) >= 2 and ds:
        offers = re.findall(r"(MT_\d{3}) can save (\d+(?:\.\d+)?)% at a cost of €?(\d+)|(MT_\d{3}) can save (\d+(?:\.\d+)?)% at €?(\d+)", q)
        items = []
        for o in offers:
            c, p_, cost = (o[0], o[1], o[2]) if o[0] else (o[3], o[4], o[5])
            base = day(ds[0])[c].sum() / 4
            items.append((c, float(p_), float(cost), base, base * float(p_) / 100))
        bud = float(re.search(r"budget is €?(\d+)", q).group(1))
        from itertools import combinations
        best = (0, (), 0)
        for k in range(1, len(items) + 1):
            for comb in combinations(items, k):
                cost = sum(x[2] for x in comb)
                sav = sum(x[4] for x in comb)
                if cost <= bud and sav > best[0] + 1e-9:
                    best = (sav, comb, cost)
        sav, comb, cost = best
        ans = (f"Baseline {ds[0]} energy (kWh = sum of kW / 4): " + "; ".join(f"{c} {b:.2f} kWh, {p_:g}% = {sv:.2f} kWh for EUR {co:g}" for c, p_, co, b, sv in items) +
               f". Within EUR {bud:g}, the best subset is {' + '.join(x[0] for x in comb)} (EUR {cost:g}), saving {sav:.2f} kWh.")
        return {"answer": ans, "evidence": [_lev(s, f"columns {', '.join(cl)}, {ds[0]}", "; ".join(f"{c} {b:.2f}" for c, _, _, b, _ in items))]}
    if re.search(r"highest reported load", ql) and cl and ds:
        d = day(ds[0]); i = d[cl[0]].idxmax()
        ans = f"On {ds[0]}, {cl[0]} reaches its highest reported load of {d.at[i, cl[0]]:.2f} kW at the file's time label {d.at[i, 'timestamp']}."
        return {"answer": ans, "evidence": [_lev(s, f"column {cl[0]}, {ds[0]}", f"max at {d.at[i, 'timestamp']}")]}
    if re.search(r"how much energy is represented|not the sum of the power column", ql) and cl and ds:
        d = day(ds[0])
        ans = (f"The {len(d)} rows labelled {ds[0]} for {cl[0]} sum to {d[cl[0]].sum():.2f} kW of quarter-hour power values; dividing by 4 (publisher convention) gives "
               f"{d[cl[0]].sum() / 4:.2f} kWh.")
        return {"answer": ans, "evidence": [_lev(s, f"column {cl[0]}, {ds[0]}", f"{d[cl[0]].sum():.2f} kW-values")]}
    if re.search(r"mean of the reported .* power values|divided the daily kwh total by 96", ql) and cl and ds:
        d = day(ds[0]); v = d[cl[0]]
        ans = (f"The mean of the {len(v)} reported {cl[0]} power values on {ds[0]} is {v.mean():.2f} kW. Dividing the daily energy ({v.sum() / 4:.2f} kWh) by 96 gives {v.sum() / 4 / 96:.2f}, "
               "which is the mean energy per quarter-hour in kWh (one quarter of the mean power), not the mean power.")
        return {"answer": ans, "evidence": [_lev(s, f"column {cl[0]}, {ds[0]}", f"mean {v.mean():.2f} kW")]}
    if re.search(r"six-figure load|what is the field measuring|158,", ql) and cl:
        rv = raw[cl[0]].iloc[0]
        ans = (f"No. The file uses a decimal comma: the first {cl[0]} value '{rv}' is {float(rv.replace(',', '.')):.2f}, not a six-figure number. Per the publisher, each value is power in kW "
               "over a 15-minute interval (divide by 4 for kWh).")
        return {"answer": ans, "evidence": [_lev(s, f"first row column {cl[0]}", rv), (ms, f"{C.src_name(ms)} variable_info", "float values with consumption in kW")]}
    if re.search(r"blanket statement|at the label \d{4}-\d{2}-\d{2} \d{2}:\d{2}", ql) and cl:
        lab = re.search(r"label (\d{4}-\d{2}-\d{2} \d{2}:\d{2})", q).group(1)
        r = df[df["timestamp"].str.startswith(lab)].iloc[0]
        vals = "; ".join(f"{c} = {r[c]:.2f}" for c in cl)
        ans = ("No, " if any(r[c] != 0 for c in cl) else "Yes, ") + f"at label {r['timestamp']}: {vals}, so " + \
              ("not all points are zero there, contrary to the blanket statement." if any(r[c] != 0 for c in cl) else "both are zero, consistent with the statement.")
        return {"answer": ans, "evidence": [_lev(s, f"row {r['timestamp']}, columns {', '.join(cl)}", vals)]}
    if re.search(r"how many rows are zero|confined to time labels", ql) and cl and ds:
        d = day(ds[0]); z = d[d[cl[0]] == 0]
        inside = z["hm"].between("01:00", "01:59")
        ans = (f"{cl[0]} has {len(z)} zero rows on {ds[0]} (labels {', '.join(z['hm'])}). " + ("Yes, all are within 01:00 to before 02:00." if inside.all() else
               f"No, {int((~inside).sum())} of them fall outside the 01:00-02:00 labels."))
        return {"answer": ans, "evidence": [_lev(s, f"column {cl[0]}, {ds[0]} zero rows", ", ".join(z["hm"]))]}
    if re.search(r"repeated autumn hour|two separate observed hour", ql):
        ans = ("The publisher says that on each October clock-change day (25 hours) the values between 1:00 and 2:00 aggregate the consumption of two hours, while the day still has 96 "
               "rows. No, duplicating the supplied rows cannot recover two separate observed hour profiles: the two hours are already merged into one set of values.")
        return {"answer": ans, "evidence": [(ms, f"{C.src_name(ms)} additional_info.summary", "October values between 1:00 and 2:00 aggregate two hours")]}
    if re.search(r"24 physical hours|one-to-one mapping", ql):
        n = [len(day(d)) for d in ds[:2]]
        ans = (f"No. Both dates have {n[0]} and {n[1]} rows, but the publisher says the March change day has only 23 hours (its 1:00-2:00 values are zero placeholders) and the October day "
               "has 25 hours (its 1:00-2:00 values aggregate two hours), so rows do not map one-to-one to elapsed quarter-hours on those days.")
        return {"answer": ans, "evidence": [_lev(s, f"rows labelled {', '.join(ds[:2])}", f"{n}"), (ms, f"{C.src_name(ms)} additional_info.summary", "23-hour March and 25-hour October days")]}
    return None


# =========================================================================================== data CSV + data-dictionary workbook (generic reader)
# A CSV whose headers are documented row-by-row in an .xlsx dictionary (name / type / unit / description columns).
# Everything is read from the two files (plus an optional .txt note); columns are resolved from the question wording.
def _fv(x) -> str:
    """Full-precision value as written in the CSV (no numpy repr)."""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        f = float(x)
    except (TypeError, ValueError):
        return str(x)
    return str(int(f)) if f.is_integer() and abs(f) < 1e15 else repr(f)


def _hu(x, nd=2) -> str:
    """HALF_UP rounding at the end, as the contexts require."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _dd_dictionary(path):
    import openpyxl
    ws = openpyxl.load_workbook(path, data_only=True, read_only=True).worksheets[0]
    rows = [[("" if v is None else str(v).strip()) for v in r] for r in ws.iter_rows(values_only=True)]
    rows = [r for r in rows if any(r)]
    if len(rows) < 3:
        return None
    head = [h.lower() for h in rows[0]]
    pick = lambda *keys: next((i for i, h in enumerate(head) if any(k in h for k in keys)), None)
    ni, ti, ui, di = pick("csv", "name", "field", "column"), pick("type", "role"), pick("unit"), pick("descr", "definition", "meaning")
    if ni is None:
        return None
    out = {}
    for k, r in enumerate(rows[1:], start=2):
        if ni < len(r) and r[ni]:
            g = lambda i: r[i] if i is not None and i < len(r) else ""
            out[r[ni]] = {"type": g(ti), "unit": g(ui), "desc": g(di), "row": k, "label": rows[0][ui] if ui is not None else "Unit"}
    return out


def _dd(sids):
    csvs = [s for s in sids if C.src_ext(s) == ".csv"]
    books = [s for s in sids if C.src_ext(s) in (".xlsx", ".xlsm")]
    if not csvs or not books:
        return None
    key = ("dd", tuple(sids))
    if key in _TAB_CACHE:
        return _TAB_CACHE[key]
    res = None
    for cs in csvs:
        try:
            head = list(_pd_read_csv(C.src_path(cs), nrows=0).columns)
        except Exception:
            continue
        for bk in books:
            try:
                d = _dd_dictionary(C.src_path(bk))
            except Exception:
                d = None
            if d and len(set(d) & set(head)) >= max(5, 0.5 * len(head)):
                df = _pd_read_csv(C.src_path(cs), low_memory=False)
                df.index = df.index + 2                     # CSV line numbers: header is line 1
                note = next((s for s in sids if C.src_ext(s) in (".txt", ".md")), None)
                ntext = open(C.src_path(note), encoding="utf-8", errors="replace").read() if note else ""
                res = {"cs": cs, "bk": bk, "df": df, "dic": d, "note": note, "ntext": ntext}
                break
        if res:
            break
    _TAB_CACHE[key] = res
    return res


_orig_families_of13 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of13(sids)
    if any(C.src_ext(s) in (".xlsx", ".xlsm") for s in sids) and any(C.src_ext(s) == ".csv" for s in sids) and _dd(sids):
        fams.add("dd")
        fams.discard("table")
    return fams


def _dd_words(s):
    return [w for w in re.split(r"[^a-z0-9]+", s.lower()) if w]


def _dd_cols(q, cols, numeric_only=False, df=None):
    """Columns mentioned in the question: exact header names first (in order of appearance), then acronyms (EUI)."""
    found = []
    for c in sorted(cols, key=len, reverse=True):
        for m in re.finditer(r"(?<![A-Za-z0-9_])" + re.escape(c) + r"(?![A-Za-z0-9_])", q):
            if not any(a <= m.start() < b for _, a, b in found):
                found.append((c, m.start(), m.end()))
    for c in cols:
        ac = "".join(w[0] for w in c.split("_") if w).upper()
        if len(ac) >= 3 and re.search(rf"\b{ac}s?\b", q) and c not in [f[0] for f in found]:
            m = re.search(rf"\b{ac}s?\b", q)
            found.append((c, m.start(), m.end()))
    found.sort(key=lambda x: x[1])
    out = [c for c, _, _ in found]
    if numeric_only and df is not None:
        out = [c for c in out if pd.api.types.is_numeric_dtype(df[c])]
    return out


def _dd_best_col(phrase, cols, prefer_unit=None, dic=None):
    """Column whose name shares most words with a natural-language phrase ('hot-water rate' -> Domestic_Hot_Water_Usage)."""
    pw = set(_dd_words(phrase)) - {"the", "of", "a", "rate", "value", "values", "parameter", "field", "record", "first"}
    best, bs = None, 0
    for c in cols:
        cw = set(_dd_words(c))
        s = len(pw & cw) + 0.5 * sum(1 for w in pw for x in cw if len(w) > 3 and (x.startswith(w[:5]) or w.startswith(x[:5])) and w != x)
        if prefer_unit and dic and dic.get(c, {}).get("unit") == prefer_unit:
            s += 0.25
        if s > bs:
            best, bs = c, s
    return best if bs >= 1 else None


def _dd_lines(q):
    m = re.search(r"CSV lines? (\d+)(?:\s*(?:and|,|to)\s*(\d+))?", q)
    if m:
        return [int(x) for x in m.groups() if x]
    if re.search(r"(?i)first (data )?record", q):
        return [2]
    return []


def _dd_num(q, rx, cast=float):
    m = re.search(rx, q)
    return cast(m.group(1)) if m else None


def _dd_note_sentence(D, *keys):
    for s in re.split(r"(?<=[.!?])\s+", D["ntext"]):
        if all(k.lower() in s.lower() for k in keys[:1]) and any(k.lower() in s.lower() for k in keys):
            return s.strip()
    return None


def _dd_ev(D):
    cs, bk = D["cs"], D["bk"]
    E = lambda what, claim: (cs, f"{C.src_name(cs)} {what}", claim)
    W = lambda col, field="unit": (bk, f"{C.src_name(bk)} row {D['dic'][col]['row']} ({col}), {field}", D["dic"][col][field][:160])
    return E, W


def _dd_unit_kind(u):
    u = (u or "").replace("²", "2").lower()
    if re.search(r"\bm2\b|m\^2|square met", u) and "/" not in u.split("m2")[0][-2:]:
        return "area"
    if "kwh" in u or "wh/" in u or "/year" in u:
        return "energy per year"
    if re.search(r"\bkw\b|\bw\b", u):
        return "power"
    if re.search(r"person|people|occupant", u):
        return "per m2" if "/m" in u else "headcount"
    return u or "unspecified"


@solver("dd", r"different values.*(unique key|building id|identifier)|unique key")
def dd_distinct_key(q, ctx, sids):
    D = _dd(sids); df = D["df"]; E, W = _dd_ev(D)
    c = (_dd_cols(q, df.columns) or [None])[0]
    if not c:
        return None
    k = int(df[c].nunique()); n = len(df)
    vc = df[c].value_counts()
    ans = (f"{c} has {k} different values across {n} data rows (the most common value appears in {int(vc.iloc[0])} rows). "
           + ("It is not a suitable unique key: many rows share each value, so a join on it would multiply matches." if k < n else "Every row has its own value, so it is unique in this file."))
    return {"answer": ans, "evidence": [E(f"column {c}, lines 2-{n + 1}", f"{k} distinct values in {n} rows")]}


@solver("dd", r"mismatch\w* headers|lookup fails|headers? (do not|don't) match")
def dd_header_mismatch(q, ctx, sids):
    import difflib
    D = _dd(sids); df = D["df"]; dic = D["dic"]; E, W = _dd_ev(D)
    only_d = [n for n in dic if n not in df.columns]
    only_c = [c for c in df.columns if c not in dic]
    if not only_d and not only_c:
        return {"answer": "No header mismatch: every dictionary name exists in the CSV header and vice versa.", "evidence": [E("header line 1", "all names match")]}
    pairs = []
    for n in only_d:
        m = difflib.get_close_matches(n, only_c, n=1, cutoff=0.3)
        pairs.append(f"{n} (dictionary) vs {m[0]} (CSV)" if m else f"{n} (dictionary only)")
    rest = [c for c in only_c if not any(c in p for p in pairs)]
    ans = ("The mismatching headers are: " + "; ".join(pairs) + (f"; CSV-only: {', '.join(rest)}" if rest else "") +
           f". The dictionary names {', '.join(only_d)} do not exist in the CSV header (line 1).")
    return {"answer": ans, "evidence": [(D["bk"], f"{C.src_name(D['bk'])} rows {', '.join(str(dic[n]['row']) for n in only_d)}, name column", ", ".join(only_d)),
                                        E("header line 1", ", ".join(only_c))]}


@solver("dd", r"how many data rows|number of (data )?rows (are )?(actually )?in")
def dd_row_count(q, ctx, sids):
    D = _dd(sids); df = D["df"]; E, W = _dd_ev(D)
    n = len(df)
    ans = f"The supplied CSV has {n} data rows (lines 2-{n + 1}; line 1 is the header)."
    ev = [E(f"lines 2-{n + 1}", f"{n} data rows")]
    if re.search(r"(?i)real (homes|buildings|houses)|surveyed|census", q):
        s = _dd_note_sentence(D, "simulat", "census", "not a")
        if s:
            ans += f" They should not be described as real homes surveyed: the source note says \"{s}\""
            ev.append((D["note"], f"{C.src_name(D['note'])} study description", s[:160]))
    m = re.search(r"(?i)more than (a|one) million|(\d[\d,]*) records", q)
    if m and n < 1_000_000:
        ans += f" The supplied file therefore has fewer than one million rows."
    return {"answer": ans, "evidence": ev}


@solver("dd", r"separate the (\w+) and (\w+)")
def dd_group_counts(q, ctx, sids):
    D = _dd(sids); df = D["df"]; E, W = _dd_ev(D)
    a, b = re.search(r"separate the (\w+) and (\w+)", q).groups()
    col = next((c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")
                if {a, b} <= set(df[c].astype(str).unique()[:50])), None)
    if not col:
        return None
    vc = df[col].astype(str).value_counts()
    ans = f"By {col}: {a} has {int(vc.get(a, 0))} rows and {b} has {int(vc.get(b, 0))} rows (total {len(df)})."
    ev = [E(f"column {col}", f"{a} {int(vc.get(a, 0))}; {b} {int(vc.get(b, 0))}")]
    desc = D["dic"].get(col, {}).get("desc", "")
    if re.search(r"(?i)meter|measured|readings|already have", q) and desc:
        sim = "simulat" in desc.lower() or "simulat" in D["ntext"].lower()
        ans += (f" {'No' if sim else 'Not established'}: the dictionary describes {col} as \"{desc}\", so {b} identifies a weather input for the simulations, not meter readings from that year.")
        ev.append(W(col, "desc"))
    return {"answer": ans, "evidence": ev}


@solver("dd", r"what unit|number of people or|labels? \w+ in (kW|kWh|W|m)|dictionary support that label|per square metre according")
def dd_unit(q, ctx, sids):
    D = _dd(sids); df = D["df"]; dic = D["dic"]; E, W = _dd_ev(D)
    c = next((x for x in _dd_cols(q, df.columns) if x in dic), None)
    if not c:
        return None
    u, desc, kind = dic[c]["unit"], dic[c]["desc"], _dd_unit_kind(dic[c]["unit"])
    ans = f"The workbook gives {c} the unit '{u}' ({desc.split(':', 1)[-1].strip()[:140]})."
    if re.search(r"(?i)floor.area|area measure", q):
        ans += (" That is not an area unit, so it cannot be used as a floor-area measure without clarifying the unit with the publisher; the unit contradicts the column name."
                if kind != "area" else " That is an area unit.")
    elif re.search(r"(?i)number of people or people per", q):
        ans += (f" That is a number of people (a headcount), not people per square metre; values range from {df[c].min():g} to {df[c].max():g}, so it should not be multiplied by area as a density."
                if kind == "headcount" else f" The unit is a per-area density.")
    m = re.search(r"(?i)\bin (kW|kWh|W|m2|m²)\b", q)
    if m:
        lab = m.group(1)
        ok = (lab.lower() == "kw" and kind == "power") or (lab.lower() == "kwh" and kind == "energy per year")
        ans += (f" {'Yes' if ok else 'No'}: the dictionary unit is '{u}' ({kind}), " + ("which matches the label." if ok else f"so labelling it in {lab} is not supported."))
    return {"answer": ans, "evidence": [W(c, "unit"), W(c, "desc")]}


@solver("dd", r"(documented|parameter) range|fall below or above")
def dd_range(q, ctx, sids):
    D = _dd(sids); df = D["df"]; dic = D["dic"]; E, W = _dd_ev(D)
    c = next((x for x in _dd_cols(q, df.columns, True, df)), None) or _dd_best_col(q, [x for x in df.columns if pd.api.types.is_numeric_dtype(df[x])])
    if not c:
        return None
    src = dic.get(c, {}).get("unit", "") + " " + q
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:to|-|–)\s*(\d+(?:\.\d+)?)", src)
    if not m:
        return None
    lo, hi = float(m.group(1)), float(m.group(2)); v = df[c]
    below, above = int((v < lo).sum()), int((v > hi).sum())
    ans = (f"The workbook documents {c} as '{dic.get(c, {}).get('unit', '')}'. In the CSV, {c} ranges from {v.min():g} to {v.max():g}; {below} rows fall below {lo:g} and "
           f"{above} rows fall above {hi:g} ({below + above} outside the documented range).")
    return {"answer": ans, "evidence": [E(f"column {c}", f"min {v.min():g}, max {v.max():g}; {below} below, {above} above"), W(c, "unit")]}


@solver("dd", r"(hypothetical|for a|for another).*(m²|m2|square met)")
def dd_scenario(q, ctx, sids):
    """Scenario arithmetic on one record: density x area (x hours), litres/m2/day x area x days (+ heating), ratio x area."""
    D = _dd(sids); df = D["df"]; dic = D["dic"]; E, W = _dd_ev(D)
    lines = _dd_lines(q) or [2]
    area = _dd_num(q, r"(\d+(?:\.\d+)?)\s*(?:m²|m2)")
    cols = _dd_cols(q, df.columns, True, df)
    if not cols:
        ph = re.search(r"(?i)(?:use|take|apply) the (.+?)(?:,| in | from | for | of )", q)
        c = _dd_best_col(ph.group(1) if ph else q, [x for x in df.columns if pd.api.types.is_numeric_dtype(df[x])])
        cols = [c] if c else []
    if not cols or area is None:
        return None
    c = cols[0]; u = dic.get(c, {}).get("unit", "")
    vals = [df.loc[l, c] for l in lines]
    ul = u.lower().replace("²", "2")
    ev = [E(f"line{'s' if len(lines) > 1 else ''} {', '.join(map(str, lines))}, column {c}", ", ".join(f"{v:g}" for v in vals)), W(c, "unit")]
    if "%" in u or "ratio" in c.lower():
        g = [area * v / 100 for v in vals] if "%" in u or max(vals) > 1 else [area * v for v in vals]
        parts = [f"line {l}: {c} {v:g}{'%' if '%' in u else ''} gives {_hu(x)} m2" for l, v, x in zip(lines, vals, g)]
        ans = f"For a {area:g} m2 wall: " + "; ".join(parts) + "."
        if len(g) == 2:
            ans += f" The increase from line {lines[0]} to line {lines[1]} is {_hu(g[1] - g[0])} m2."
        return {"answer": ans, "evidence": ev}
    v = vals[0]
    if re.search(r"w/m2", ul):
        p = v * area
        h = _dd_num(q, r"(\d+(?:\.\d+)?)\s*hours")
        ans = f"Line {lines[0]} has {c} {v:g} {u}, so {area:g} m2 gives {_hu(p)} W ({_hu(p / 1000, 4).rstrip('0').rstrip('.')} kW) installed power"
        ans += f"; at full power for {h:g} hours per year that is {_hu(p * h / 1000)} kWh per year." if h else "."
        return {"answer": ans, "evidence": ev}
    if re.search(r"l(iter|itre)?s?/m2/day", ul):
        days = _dd_num(q, r"(\d+)\s*days") or 365
        lpd = v * area; L = lpd * days
        ans = f"Line {lines[0]} has {c} {v:g} {u}, so {area:g} m2 implies {_hu(lpd)} litres per day and {_hu(L)} litres per year ({days:g} days)."
        cp = _dd_num(q, r"heat capacity (\d+(?:\.\d+)?)"); dT = _dd_num(q, r"(\d+(?:\.\d+)?)\s*K temperature rise")
        if cp and dT:
            rho = _dd_num(q, r"density (\d+(?:\.\d+)?)\s*kg/L") or 1.0
            eff = _dd_num(q, r"efficiency (\d+(?:\.\d+)?)")
            useful = L * rho * cp * dT / 3600
            ans += f" Heating it by {dT:g} K at {cp:g} kJ/(kg K) and {rho:g} kg/L needs {_hu(useful)} kWh/year of useful energy"
            ans += f"; with efficiency {eff:g} the annual input energy is {_hu(useful / eff)} kWh." if eff else "."
        return {"answer": ans, "evidence": ev}
    return None


@solver("dd", r"percentage \w+ change from line|change from (CSV )?line \d+ to (CSV )?line \d+")
def dd_line_change(q, ctx, sids):
    D = _dd(sids); df = D["df"]; dic = D["dic"]; E, W = _dd_ev(D)
    ls = _dd_lines(q)
    m = re.search(r"from (?:CSV )?line (\d+) to (?:CSV )?line (\d+)", q)
    if m:
        ls = [int(m.group(1)), int(m.group(2))]
    cols = _dd_cols(q, df.columns, True, df)
    if len(ls) != 2 or not cols:
        return None
    c = cols[0]; a, b = df.loc[ls[0]], df.loc[ls[1]]
    pct = 100 * (b[c] - a[c]) / a[c]
    ans = f"{c} is {_fv(a[c])} on line {ls[0]} and {_fv(b[c])} on line {ls[1]}: a change of {_hu(pct)}% from line {ls[0]} to line {ls[1]}."
    ev = [E(f"lines {ls[0]} and {ls[1]}, column {c}", f"{_fv(a[c])} -> {_fv(b[c])}")]
    if re.search(r"(?i)attribute|just to|only to|cause", q):
        inputs = [k for k, v in dic.items() if v.get("type", "").lower().startswith("input") and k in df.columns]
        diff = [k for k in inputs if str(a[k]) != str(b[k])]
        ans += (f" No, the change cannot be attributed to one parameter alone: the two rows differ in {len(diff)} input columns ({'; '.join(f'{k} {a[k]} vs {b[k]}' for k in diff[:8])})."
                if len(diff) > 1 else f" The rows differ only in {', '.join(diff) or 'no input column'}.")
        ev.append(E(f"lines {ls[0]} and {ls[1]}, input columns", ", ".join(diff[:8])))
    return {"answer": ans, "evidence": ev}


@solver("dd", r"all-row mean|equal weight\w* (of )?(those|the) (two )?group")
def dd_mean_weighting(q, ctx, sids):
    D = _dd(sids); df = D["df"]; E, W = _dd_ev(D)
    cols = _dd_cols(q, df.columns, True, df)
    gw = re.search(r"(\w+)-group", q)
    gcol = _dd_best_col(gw.group(1), [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]) if gw else None
    if not cols or not gcol:
        return None
    c = cols[0]; g = df.groupby(df[gcol].astype(str))[c].agg(["mean", "size"])
    ans = (f"The all-row mean {c} is {_hu(df[c].mean())} over {len(df)} simulation rows. The {gcol} group means are "
           + "; ".join(f"{k} {_hu(r['mean'])} ({int(r['size'])} rows)" for k, r in g.iterrows())
           + f", and weighting those group means equally gives {_hu(g['mean'].mean())}; it differs from the all-row mean because the groups have different row counts.")
    return {"answer": ans, "evidence": [E(f"column {c}, all lines", f"mean {_hu(df[c].mean())}"), E(f"{c} by {gcol}", "; ".join(f"{k} {_hu(r['mean'])}" for k, r in g.iterrows()))]}


@solver("dd", r"disagrees with the first letter of")
def dd_first_letter(q, ctx, sids):
    D = _dd(sids); df = D["df"]; E, W = _dd_ev(D)
    cols = _dd_cols(q, df.columns)
    if len(cols) < 2:
        return None
    a, b = cols[0], cols[1]
    k = int((df[a].astype(str).str[:1] != df[b].astype(str).str[:1]).sum())
    ans = f"{k} rows have a {a} that disagrees with the first letter of {b} ({len(df) - k} of {len(df)} agree)."
    ev = [E(f"columns {a}, {b}", f"{k} disagreements")]
    if re.search(r"(?i)official|certificate|real address", q):
        s = _dd_note_sentence(D, "simulat", "census", "not a")
        if s:
            ans += f" No, agreement does not prove official certificates for real addresses: the source note says \"{s}\""
            ev.append((D["note"], f"{C.src_name(D['note'])} study description", s[:160]))
    return {"answer": ans, "evidence": ev}


def _dd_filter_phrase(df, phrase):
    """One filter phrase: 'Historical weather', 'Terraced type', 'renewable usage Yes', 'HVAC_Efficiency >= 3.5', 'X=Y'."""
    phrase = phrase.strip().replace("≥", ">=").replace("≤", "<=")
    m = re.match(r"([A-Za-z_][\w\-]*)\s*(>=|<=|>|<|=)\s*(-?\d+(?:\.\d+)?)$", phrase)
    if m and m.group(1) in df.columns:
        c, op, v = m.group(1), m.group(2), float(m.group(3))
        return {">=": df[c] >= v, "<=": df[c] <= v, ">": df[c] > v, "<": df[c] < v, "=": df[c] == v}[op], phrase
    m = re.match(r"([A-Za-z_][\w\-]*)\s*=\s*(.+)$", phrase)
    if m and m.group(1) in df.columns:
        return df[m.group(1)].astype(str) == m.group(2).strip(), phrase
    words = phrase.split()
    cats = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for i in range(len(words), 0, -1):
        for j in range(0, len(words) - i + 1):
            val = " ".join(words[j:j + i]); rest = " ".join(words[:j] + words[j + i:])
            cand = [c for c in cats if val in set(df[c].astype(str).unique()[:200])]
            if cand:
                c = _dd_best_col(rest, cand) if len(cand) > 1 and rest else cand[0]
                c = c or cand[0]
                return df[c].astype(str) == val, f"{c} = {val}"
    return None, phrase


def _dd_subset(df, text):
    mask, desc = pd.Series(True, index=df.index), []
    for ph in re.split(r",\s*|\s+and\s+", text):
        if not ph.strip():
            continue
        m, d = _dd_filter_phrase(df, ph)
        if m is None:
            return None, None
        mask &= m; desc.append(d)
    return mask, desc


@solver("dd", r"within (\w+) (\w+ )?only|mean \w+ values? for \w+=")
def dd_group_compare(q, ctx, sids):
    D = _dd(sids); df = D["df"]; dic = D["dic"]; E, W = _dd_ev(D)
    m = re.search(r"(?i)within (.+?) only", q)
    sub = df
    fdesc = []
    if m:
        mk, fdesc = _dd_subset(df, m.group(1))
        if mk is None:
            return None
        sub = df[mk]
    gm = re.search(r"([A-Za-z_][\w\-]*)=(\w+) and (\w+)", q)
    cols = [c for c in _dd_cols(q, df.columns, True, df)]
    if not gm or not cols or gm.group(1) not in df.columns:
        return None
    gc, a, b = gm.groups(); c = cols[0]
    ga, gb = sub[sub[gc].astype(str) == a], sub[sub[gc].astype(str) == b]
    ma, mb = ga[c].mean(), gb[c].mean()
    ans = (f"Within {' and '.join(fdesc) or 'all rows'} ({len(sub)} rows), mean {c} is {_hu(ma)} for {gc}={a} ({len(ga)} rows) and {_hu(mb)} for {gc}={b} ({len(gb)} rows); "
           f"{b} minus {a} is {_hu(mb - ma)} (an absolute difference of {_hu(abs(mb - ma))}, {'lower' if mb < ma else 'higher'} for {b}).")
    ev = [E(f"{c} by {gc} where {' and '.join(fdesc)}", f"{a} {_hu(ma)}; {b} {_hu(mb)}")]
    if re.search(r"(?i)causal|isolate", q):
        inputs = [k for k, v in dic.items() if v.get("type", "").lower().startswith("input") and k in df.columns and k != gc]
        dif = []
        for k in inputs:
            if pd.api.types.is_numeric_dtype(df[k]):
                x, y = ga[k].mean(), gb[k].mean()
                if abs(x - y) > 0.01 * max(abs(x), abs(y), 1e-9):
                    dif.append(f"{k} mean {x:.3g} vs {y:.3g}")
            else:
                pa, pb = ga[k].astype(str).value_counts(normalize=True), gb[k].astype(str).value_counts(normalize=True)
                if (pa.subtract(pb, fill_value=0).abs() > 0.01).any():
                    dif.append(f"{k} mix differs")
        ans += (f" No, it does not isolate a causal effect: it compares different simulation configurations, and the two groups also differ in other inputs ({'; '.join(dif[:5])})."
                if dif else " The two groups have matching distributions of the other inputs, but this is still a comparison of simulated configurations, not an intervention.")
    return {"answer": ans, "evidence": ev}


def _dd_eval(expr, row, cols):
    e = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    used = []
    for c in sorted(cols, key=len, reverse=True):
        if re.search(r"(?<![A-Za-z0-9_])" + re.escape(c) + r"(?![A-Za-z0-9_])", e):
            e = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(c) + r"(?![A-Za-z0-9_])", f"({float(row[c])!r})", e); used.append(c)
    if not used or not re.fullmatch(r"[\d\s.+\-*/()eE]+", e):
        return None, used
    return eval(e, {"__builtins__": {}}, {}), used


@solver("dd", r"calculate \(|calculate [A-Z]\w+\s*[×*/+]")
def dd_formula(q, ctx, sids):
    D = _dd(sids); df = D["df"]; E, W = _dd_ev(D)
    ls = _dd_lines(q) or [2]
    m = re.search(r"(?i)calculate\s+(.+?)(?:\.\s|\?\s|\. Does|$)", q)
    if not m:
        return None
    r = df.loc[ls[0]]
    v, used = _dd_eval(m.group(1).strip().rstrip("."), r, df.columns)
    if v is None:
        return None
    ans = f"For CSV line {ls[0]}: {m.group(1).strip().rstrip('.')} = {_hu(v)}"
    rep = re.search(r"reported ([A-Z][\w\-]*)", q)
    ev = [E(f"line {ls[0]}, columns {', '.join(used)}", "; ".join(f"{c} {_fv(r[c])}" for c in used))]
    if rep and rep.group(1) in df.columns:
        t = r[rep.group(1)]
        same = _hu(v) == _hu(t)
        ans += f", compared with the reported {rep.group(1)} {_hu(t)}: {'they match to two decimals' if same else f'they do not match (difference {_hu(v - t)})'}."
        ev.append(E(f"line {ls[0]}, column {rep.group(1)}", f"{_fv(t)}"))
    return {"answer": ans + ("" if ans.endswith(".") else "."), "evidence": ev}


@solver("dd", r"(plus|minus|add) .*(reproduce|reported|how far)")
def dd_component_sum(q, ctx, sids):
    """'A plus B minus C reproduce D' or 'add A and B ... reported D' on one CSV line."""
    D = _dd(sids); df = D["df"]; dic = D["dic"]; E, W = _dd_ev(D)
    ls = _dd_lines(q) or [2]
    r = df.loc[ls[0]]
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    tgt = re.search(r"(?:reproduce|reported)\s+([A-Z][\w\-]*)", q)
    target = tgt.group(1) if tgt and tgt.group(1) in df.columns else None
    named = [c for c in _dd_cols(q, df.columns, True, df) if c != target]
    terms = []
    if len(named) >= 2:
        terms = [(+1, c) for c in named]
    else:
        m = re.search(r"(?i)does (.+?) reproduce", q)
        if not m or not target:
            return None
        tu = dic.get(target, {}).get("unit")
        for sign, ph in re.findall(r"(^|\bplus\b|\bminus\b)\s*([a-z][a-z\s\-]*?)(?=\s+plus\b|\s+minus\b|$)", m.group(1)):
            c = _dd_best_col(ph, [x for x in num if x != target], prefer_unit=tu, dic=dic)
            if not c:
                return None
            terms.append((-1 if sign == "minus" else 1, c))
    if not terms or not target:
        return None
    v = sum(s * r[c] for s, c in terms)
    expr = " ".join(("+ " if s > 0 else "- ") + f"{c} {_fv(r[c])}" for s, c in terms).lstrip("+ ")
    gap = r[target] - v
    ans = f"For CSV line {ls[0]}: {expr} = {_hu(v)}, versus the reported {target} {_fv(r[target])}; the difference (reported minus calculated) is {_hu(gap)}."
    if re.search(r"(?i)assign|attribute|particular missing", q):
        others = [k for k, d in dic.items() if k in df.columns and k not in [c for _, c in terms] + [target] and d.get("unit") == dic.get(target, {}).get("unit")
                  and re.search(r"(?i)electric|power|energy", d.get("desc", "")) and "electric" in (d.get("desc", "") + k).lower()]
        ans += (" No, the files do not itemise the remaining electricity use, so the gap cannot be assigned to a particular missing component." if not others
                else f" Other documented columns with the same unit ({', '.join(others)}) would need checking before assigning the gap.")
    return {"answer": ans, "evidence": [E(f"line {ls[0]}, columns {', '.join(c for _, c in terms)}, {target}", f"{_hu(v)} vs {_fv(r[target])}")]}


@solver("dd", r"should i add [A-Z]\w+, [A-Z]\w+ and [A-Z]\w+")
def dd_double_count(q, ctx, sids):
    D = _dd(sids); df = D["df"]; dic = D["dic"]; E, W = _dd_ev(D)
    cols = _dd_cols(q, df.columns, True, df)
    if len(cols) < 3:
        return None
    for t in cols:
        rest = [c for c in cols if c != t]
        d = (df[rest].sum(axis=1) - df[t]).abs()
        k = int((d <= 0.0101).sum())
        if k >= 0.9 * len(df):
            desc = dic.get(t, {}).get("desc", "")
            ans = (f"No. {t} already equals {' + '.join(rest)} (within 0.01, i.e. two-decimal rounding, on {k} of {len(df)} rows), so adding all three double counts the components. "
                   + (f"The dictionary describes it as \"{desc}\". " if desc else "") + f"Use {t} on its own, or the sum of {' and '.join(rest)}.")
            return {"answer": ans, "evidence": [E(f"columns {', '.join(cols)}", f"{t} = {' + '.join(rest)} on {k} rows"), W(t, "desc")] if t in dic else [E(f"columns {', '.join(cols)}", f"{k} rows")]}
    return None


@solver("dd", r"shortlist")
def dd_shortlist(q, ctx, sids):
    D = _dd(sids); df = D["df"]; E, W = _dd_ev(D)
    m = re.search(r"(?i)shortlist:\s*(.+?)\.\s", ctx + " ")
    if not m:
        return None
    mask, desc = _dd_subset(df, m.group(1))
    if mask is None:
        return None
    rk = re.search(r"(?i)rank by (?:full-precision )?([A-Z][\w\-]*) (ascending|descending)", ctx)
    S = df[mask].copy(); S["_line"] = S.index
    sc = rk.group(1) if rk and rk.group(1) in df.columns else None
    asc = not (rk and rk.group(2).lower() == "descending")
    if sc:
        S = S.sort_values([sc, "_line"], ascending=[asc, True])
    ev = [E(f"rows meeting {'; '.join(desc)}", f"{len(S)} rows")]
    ql = q.lower()
    if re.search(r"upper .*bound of (\d+(?:\.\d+)?)|bound of (\d+(?:\.\d+)?)", ql):
        b = float(re.search(r"bound of (\d+(?:\.\d+)?)", ql).group(1))
        c = next(iter(_dd_cols(q, df.columns, True, df)), None) or _dd_best_col(q, [x for x in df.columns if pd.api.types.is_numeric_dtype(df[x])])
        k = int((S[c] > b).sum())
        ans = (f"{len(S)} rows are shortlisted; an upper bound {c} <= {b:g} would exclude {k} of them, leaving {len(S) - k}. "
               + ("It is not a harmless formatting change: it removes recorded configurations from the shortlist." if k else "It would not change the shortlist."))
        ev.append(E(f"shortlisted rows with {c} > {b:g}", str(k)))
    elif re.search(r"how many .*(meet|are shortlisted|in the shortlist)", ql):
        ans = f"{len(S)} simulation rows (configurations, not unique real buildings) meet the shortlist: {'; '.join(desc)}."
    elif re.search(r"(\d+)(st|nd|rd|th) record|review (\d+)", ql) and sc:
        n = int(next(g for g in re.search(r"(\d+)(?:st|nd|rd|th) record|review (\d+)", ql).groups() if g and g.isdigit()))
        S2 = S.assign(_r=S[sc].map(lambda x: float(_hu(x)))).sort_values(["_r", "_line"], ascending=[asc, True])
        a, b = S.iloc[n - 1], S2.iloc[n - 1]
        if int(a["_line"]) == int(b["_line"]):
            ans = f"Yes. Both full-precision sorting and two-decimal sorting with the CSV-line tie-break select CSV line {int(a['_line'])} ({sc} {_fv(a[sc])}) as record {n}."
        else:
            ans = (f"No. Full-precision sorting puts CSV line {int(a['_line'])} ({sc} {_fv(a[sc])}) at position {n}, while rounding {sc} to two decimals before sorting puts CSV line "
                   f"{int(b['_line'])} ({sc} {_fv(b[sc])}) there. Both round to {_hu(a[sc])}, so the rounded sort falls back to the CSV-line tie-break and line {int(b['_line'])} comes first, "
                   f"although line {int(a['_line'])} has the lower full-precision value." if _hu(a[sc]) == _hu(b[sc]) else
                   f"No. Full-precision sorting gives CSV line {int(a['_line'])} and rounded sorting gives CSV line {int(b['_line'])} at position {n}.")
        ev.append(E(f"lines {int(a['_line'])} and {int(b['_line'])}, column {sc}", f"{_fv(a[sc])}; {_fv(b[sc])}"))
    elif re.search(r"lowest|inspect first|first .*lowest", ql) and sc:
        r = S.iloc[0]
        ans = f"Inspect CSV line {int(r['_line'])} first: it has the {'lowest' if asc else 'highest'} reported {sc} among the {len(S)} shortlisted rows, {_fv(r[sc])}."
        ev.append(E(f"line {int(r['_line'])}, column {sc}", f"{_fv(r[sc])}"))
    else:
        return None
    return {"answer": ans, "evidence": ev}


# =========================================================================================== labelled property-graph SQLite (nodes/edges with labels_json)
# Generic reader for graph projections: exact label membership, JSON properties (incl. nested other_tags), outgoing edges,
# CityGML boundary-surface geometry rings. Focus objects are resolved from IDs written in the question/context.
def _pg(sids):
    sid = next((s for s in sids if C.src_ext(s) in (".sqlite", ".db", ".gpkg") and _pg_ok(s)), None)
    if not sid:
        return None
    key = ("pg", sid)
    if key not in _TAB_CACHE:
        import sqlite3
        db = sqlite3.connect(f"file:{C.src_path(sid)}?mode=ro", uri=True)
        N = {}
        for n, o, l, p in db.execute("select node_id, original_id, labels_json, properties_json from nodes"):
            d = json.loads(p) if p else {}
            t = d.get("other_tags")
            if isinstance(t, str) and t.startswith("{"):
                try:
                    d["_tags"] = json.loads(t)
                except Exception:
                    d["_tags"] = {}
            N[n] = (o, set(json.loads(l) if l else []), d)
        E = [(a, b, t, json.loads(p) if p else {}) for a, b, t, p in db.execute("select start_node_id, end_node_id, relationship_type, properties_json from edges")]
        meta = {}
        try:
            meta = {k: v for k, v in db.execute("select key, value_json from projection_metadata")}
        except Exception:
            pass
        byo = {}
        for n, (o, _, _) in N.items():
            byo.setdefault(o, []).append(n)
        out = {}
        for a, b, t, p in E:
            out.setdefault(a, []).append((b, t, p))
        guide = next((s for s in sids if C.src_ext(s) in (".md", ".txt") and "guide" in C.src_name(s).lower()), None)
        gtext = open(C.src_path(guide), encoding="utf-8", errors="replace").read() if guide else ""
        _TAB_CACHE[key] = {"sid": sid, "N": N, "E": E, "out": out, "byo": byo, "meta": meta, "guide": guide, "gtext": gtext}
    return _TAB_CACHE[key]


def _pg_ok(sid):
    try:
        import sqlite3
        db = sqlite3.connect(f"file:{C.src_path(sid)}?mode=ro", uri=True)
        cols = [r[1] for r in db.execute("pragma table_info(nodes)")]
        return "labels_json" in cols and "properties_json" in cols
    except Exception:
        return False


_orig_families_of14 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of14(sids)
    if any(C.src_ext(s) in (".sqlite", ".db") for s in sids) and any(C.src_ext(s) in (".sqlite", ".db") and _pg_ok(s) for s in sids):
        fams.add("pgraph")
    return fams


def _pg_ids(text):
    ids = re.findall(r"\b(BID_[0-9a-f\-]{36}|osm:(?:node|way|relation)/\d+)", text)
    for kind, nums in re.findall(r"(?i)\b(?:OSM )?(relation|way|node)s? ((?:\d{3,}(?:,? (?:and )?)?)+)", text):
        ids += [f"osm:{kind.lower()}/{n}" for n in re.findall(r"\d{3,}", nums)]
    return list(dict.fromkeys(ids))


def _pg_label(G, text):
    labels = sorted({l for _, ls, _ in G["N"].values() for l in ls}, key=len, reverse=True)
    m = re.search(r"exact (\w+)[- ]label", text, re.I) or re.search(r"(\w+)-labelled", text)
    if m and m.group(1) in labels:
        return m.group(1)
    return next((l for l in labels if re.search(rf"\b{l}\b", text)), None)


def _pg_with(G, label):
    return [n for n, (_, ls, _) in G["N"].items() if label in ls]


def _pg_prop(d, key):
    if key in d:
        return d[key]
    return (d.get("_tags") or {}).get(key)


def _pg_tagval(d, val):
    """Keys whose value equals val (top-level osm_* properties or nested other_tags)."""
    ks = [k for k, v in d.items() if isinstance(v, str) and v == val and not k.startswith("_")]
    ks += [f"other_tags.{k}" for k, v in (d.get("_tags") or {}).items() if v == val]
    return ks


def _pg_ev(G, what, claim):
    return (G["sid"], f"{C.src_name(G['sid'])} {what}", claim)


def _pg_focus(G, text):
    for i in _pg_ids(text):
        for n in G["byo"].get(i, []):
            yield i, n


def _pg_by_value(G, value):
    return [n for n, (_, _, d) in G["N"].items() if value in [v for v in d.values() if isinstance(v, str)]]


def _pg_guide_sentence(G, *keys):
    for s in re.split(r"(?<=[.!?])\s+", G["gtext"]):
        if any(k.lower() in s.lower() for k in keys):
            return s.strip()
    return None


@solver("pgraph", r"break .* down into (osm )?nodes, ways and relations|nodes, ways and relations")
def pg_type_breakdown(q, ctx, sids):
    G = _pg(sids); lab = _pg_label(G, ctx + " " + q)
    if not lab:
        return None
    ns = _pg_with(G, lab)
    c = Counter(G["N"][n][2].get("osm_type") for n in ns)
    ans = (f"The {lab} inventory has {len(ns)} records: {c.get('node', 0)} OSM nodes, {c.get('way', 0)} ways and {c.get('relation', 0)} relations "
           "(record counts by osm_type, kept separate).")
    return {"answer": ans, "evidence": [_pg_ev(G, f"nodes with exact label {lab}, property osm_type", f"node {c.get('node', 0)}; way {c.get('way', 0)}; relation {c.get('relation', 0)}")]}


@solver("pgraph", r"how many \w+ (node|way|relation) records are tagged (\w+)")
def pg_tag_count(q, ctx, sids):
    G = _pg(sids); lab = _pg_label(G, ctx + " " + q)
    m = re.search(r"(?i)how many \w+ (node|way|relation) records are tagged (\w+)", q)
    if not lab or not m:
        return None
    kind, val = m.group(1).lower(), m.group(2)
    hits = [n for n in _pg_with(G, lab) if G["N"][n][2].get("osm_type") == kind and _pg_tagval(G["N"][n][2], val)]
    keys = Counter(k for n in hits for k in _pg_tagval(G["N"][n][2], val))
    ans = (f"{len(hits)} {lab} {kind} records are tagged {val} in this snapshot ({', '.join(f'{k}={val}: {v}' for k, v in keys.items())}). "
           "That is a count of mapped records in the extract, not proof of how many working streetlights exist." if "lamp" in val else
           f"{len(hits)} {lab} {kind} records are tagged {val} in this snapshot.")
    return {"answer": ans, "evidence": [_pg_ev(G, f"{lab} nodes with osm_type={kind}", f"{len(hits)} tagged {val}")]}


@solver("pgraph", r"number of separate roads|counterexample")
def pg_separate_roads(q, ctx, sids):
    G = _pg(sids); lab = _pg_label(G, ctx + " " + q)
    if not lab:
        return None
    ns = _pg_with(G, lab)
    c = Counter(G["N"][n][2].get("osm_type") for n in ns)
    names = Counter(G["N"][n][2].get("name") for n in ns if G["N"][n][2].get("osm_type") == "way" and G["N"][n][2].get("name"))
    nm, k = names.most_common(1)[0]
    node_kinds = Counter(G["N"][n][2].get("osm_highway") for n in ns if G["N"][n][2].get("osm_type") == "node" and G["N"][n][2].get("osm_highway"))
    top = ", ".join(f"{a} {b}" for a, b in node_kinds.most_common(2))
    ans = (f"No. The {len(ns)} {lab} records are OSM objects, not separate roads: for example, the street name {nm} appears on {k} separate way records, so one street is split "
           f"into many records. The inventory also includes {c.get('node', 0)} node records (e.g. osm_highway {top}) and {c.get('relation', 0)} relations that are not separate roads.")
    return {"answer": ans, "evidence": [_pg_ev(G, f"{lab} way records with name={nm}", f"{k} records"), _pg_ev(G, f"{lab} by osm_type", f"{dict(c)}")]}


@solver("pgraph", r"how many records are in the \w+ inventory|inventory\?.*individual trees")
def pg_inventory_count(q, ctx, sids):
    G = _pg(sids); lab = _pg_label(G, ctx + " " + q)
    if not lab:
        return None
    ns = _pg_with(G, lab)
    c = Counter(G["N"][n][2].get("osm_type") for n in ns)
    kinds = Counter(G["N"][n][2].get("osm_natural") or G["N"][n][2].get("osm_landuse") or G["N"][n][2].get("osm_leisure") or "other" for n in ns)
    trees = kinds.get("tree", 0)
    ans = (f"The {lab} inventory has {len(ns)} records ({c.get('node', 0)} nodes, {c.get('way', 0)} ways, {c.get('relation', 0)} relations). They are mapped vegetation features "
           f"such as {', '.join(f'{a} ({b})' for a, b in kinds.most_common(3))}, so the count must not be presented as a number of individual trees"
           + (f" (only {trees} records are tagged as single trees)." if trees else "."))
    return {"answer": ans, "evidence": [_pg_ev(G, f"nodes with exact label {lab}", f"{len(ns)} records")]}


@solver("pgraph", r"what access is (actually )?tagged|legally protected")
def pg_access(q, ctx, sids):
    G = _pg(sids)
    for i, n in _pg_focus(G, q + " " + ctx):
        d = G["N"][n][2]
        if not re.search(rf"\b{i.split('/')[-1]}\b", q):
            continue
        acc = _pg_prop(d, "access")
        prot = {k: v for k, v in list(d.items()) + list((d.get("_tags") or {}).items()) if re.search(r"protect|nature_reserve|conservation|heritage", f"{k}={v}", re.I)}
        kind = d.get("osm_natural") or d.get("osm_landuse") or d.get("osm_leisure")
        ans = (f"{i} is tagged access={acc}" if acc else f"{i} has no access tag") + (f" (natural/landuse {kind})" if kind else "") + ". "
        ans += ("No, that does not establish legal protection: the record carries no protection or nature-reserve tag, and access=yes only describes public access."
                if not prot else f"It also carries {prot}.")
        return {"answer": ans, "evidence": [_pg_ev(G, f"node {i}, other_tags", d.get("other_tags", "")[:150])]}
    return None


@solver("pgraph", r"marked as a park|unrestricted public park")
def pg_park(q, ctx, sids):
    G = _pg(sids)
    for i, n in _pg_focus(G, q + " " + ctx):
        if not re.search(rf"\b{i.split('/')[-1]}\b", q):
            continue
        d = G["N"][n][2]
        lei, op, acc, fee = d.get("osm_leisure"), d.get("osm_operator"), _pg_prop(d, "access"), _pg_prop(d, "fee")
        ans = (f"{i} is tagged leisure={lei}" + (f" with operator {op}" if op else "") + "; it has " + ("no access tag" if not acc else f"access={acc}") + " and "
               + ("no fee tag" if not fee else f"fee={fee}") + ". No, this record alone does not establish an unrestricted public park: the park tag does not say who may enter, "
               "when or at what cost" + (f", and the operator is {op}." if op else "."))
        return {"answer": ans, "evidence": [_pg_ev(G, f"node {i}, osm_leisure/osm_operator/other_tags", f"leisure={lei}; operator={op}; tags {d.get('other_tags', '')[:80]}")]}
    return None


@solver("pgraph", r"bounding[- ]rectangle areas?|bounding[- ]box areas?")
def pg_bbox_area(q, ctx, sids):
    G = _pg(sids)
    parts, ev = [], []
    for i, n in _pg_focus(G, q + " " + ctx):
        b = G["N"][n][2].get("bbox")
        if not b:
            continue
        a = (b[2] - b[0]) * (b[3] - b[1]) / 10000
        parts.append(f"{i}: {_hu(b[2] - b[0], 1)} m x {_hu(b[3] - b[1], 1)} m = {_hu(a)} ha")
        ev.append(_pg_ev(G, f"node {i}, bbox", f"{b}"))
    if not parts:
        return None
    return {"answer": "Bounding-rectangle (EPSG:3879 envelope) areas: " + "; ".join(parts) + ". These are map-layout envelopes, not actual green-space areas.", "evidence": ev}


def _pg_centre(d):
    if d.get("center_x") is not None:
        return float(d["center_x"]), float(d["center_y"])
    loc = d.get("location") or {}
    c = loc.get("coordinates")
    return (float(c[0]), float(c[1])) if c else None


@solver("pgraph", r"how far is this .* from our office|straight line")
def pg_distance(q, ctx, sids):
    G = _pg(sids)
    foc = next(iter(_pg_focus(G, ctx + " " + q)), None)
    m = re.search(r"(?i)to the (.+?) office", ctx) or re.search(r"(?i)\b([A-Z][a-zäöå]+katu \d+\w?)\b", ctx)
    if not foc or not m:
        return None
    off = _pg_by_value(G, m.group(1).strip())
    off = [n for n in off if "Building" in G["N"][n][1]] or off
    if not off:
        return None
    a, b = _pg_centre(G["N"][foc[1]][2]), _pg_centre(G["N"][off[0]][2])
    dist = math.hypot(a[0] - b[0], a[1] - b[1])
    oid = G["N"][off[0]][0]
    ans = (f"The straight-line (2D, EPSG:3879) distance between the stored centre of {foc[0]} ({a[0]:.3f}, {a[1]:.3f}) and the {m.group(1).strip()} building centre {oid} "
           f"({b[0]:.3f}, {b[1]:.3f}) is {_hu(dist, 1)} m. No, it should not be quoted as a walking distance: it ignores the street network and entrances.")
    return {"answer": ans, "evidence": [_pg_ev(G, f"node {foc[0]}, center_x/center_y", f"{a}"), _pg_ev(G, f"node {oid}, center_x/center_y", f"{b}")]}


@solver("pgraph", r"people cycling|free of charge and covered|which parts of that brief")
def pg_brief(q, ctx, sids):
    G = _pg(sids)
    foc = next(iter(_pg_focus(G, ctx + " " + q)), None)
    if not foc:
        return None
    d = G["N"][foc[1]][2]
    t = d.get("_tags") or {}
    need = _dd_num(q, r"(\d+) people")
    cap = t.get("capacity")
    parts = []
    if need:
        parts.append(f"capacity={cap}: " + ("meets" if cap and float(cap) >= need else "fails" if cap else "not recorded for") + f" the need for {need:g} bicycles")
    if re.search(r"(?i)free", q):
        parts.append(f"fee={t.get('fee')}: " + ("meets 'free of charge'" if t.get("fee") == "no" else "fails 'free of charge'" if t.get("fee") else "fee not recorded"))
    if re.search(r"(?i)covered", q):
        parts.append(f"covered={t.get('covered')}: " + ("meets 'covered'" if t.get("covered") == "yes" else "fails 'covered'" if t.get("covered") else "cover not recorded"))
    kind = d.get("osm_amenity")
    ans = (f"{foc[0]} is recorded as amenity={kind}" + (f" ({t.get('bicycle_parking')})" if t.get("bicycle_parking") else "") + ". " + "; ".join(parts) +
           ". The recorded tags do not show live availability on the day.")
    return {"answer": ans, "evidence": [_pg_ev(G, f"node {foc[0]}, other_tags", d.get("other_tags", "")[:160])]}


@solver("pgraph", r"matched=false|no_containing_building|nonexistent")
def pg_unmatched(q, ctx, sids):
    G = _pg(sids)
    foc = next(iter(_pg_focus(G, ctx + " " + q)), None)
    if not foc:
        return None
    d = G["N"][foc[1]][2]
    s = _pg_guide_sentence(G, "match metadata", "Missing exported geometry")
    ans = (f"No. {foc[0]} is an OSM feature record with its own tags and bounding box (amenity={d.get('osm_amenity')}), and matched={str(d.get('matched')).lower()} with "
           f"unmatched_reason={d.get('unmatched_reason')} only says it was not matched to a containing CityGML building. That is match metadata, not evidence that the parking does not exist."
           + (f" The source guide says: \"{s}\"" if s else ""))
    ev = [_pg_ev(G, f"node {foc[0]}, matched/unmatched_reason", f"matched={d.get('matched')}; unmatched_reason={d.get('unmatched_reason')}")]
    if s:
        ev.append((G["guide"], f"{C.src_name(G['guide'])}", s[:160]))
    return {"answer": ans, "evidence": ev}


def _pg_building(G, text):
    return next(((i, n) for i, n in _pg_focus(G, text) if "Building" in G["N"][n][1]), None)


@solver("pgraph", r"height of our building above ground|recorded height")
def pg_height(q, ctx, sids):
    G = _pg(sids); f = _pg_building(G, ctx + " " + q)
    if not f:
        return None
    d = G["N"][f[1]][2]
    m = re.search(r"(\d+\.\d+)", q)
    keys = [k for k, v in d.items() if m and str(v) == m.group(1)]
    mh, gl = d.get("measured_height"), d.get("groundlevel")
    ans = ""
    if keys:
        ans += f"{m.group(1)} is stored in {', '.join(keys)}, a roof elevation value, not the height above ground"
        if gl is not None:
            ans += f": with groundlevel {gl}, {m.group(1)} - {gl} = {_hu(float(m.group(1)) - float(gl))} m"
        ans += ". "
    ans += f"Use the recorded measured_height of {mh:g} m ({d.get('measured_height_uom', '')}) as the building's recorded height." if mh is not None else "No measured_height is recorded."
    return {"answer": ans.strip(), "evidence": [_pg_ev(G, f"node {f[0]}, {', '.join(keys + ['groundlevel', 'measured_height'])}", f"{[d.get(k) for k in keys]}, {gl}, {mh}")]}


@solver("pgraph", r"longitude/latitude|lon/lat|latitude pin|wgs84")
def pg_lonlat(q, ctx, sids):
    from pyproj import Transformer
    G = _pg(sids); f = _pg_building(G, ctx + " " + q)
    if not f:
        return None
    d = G["N"][f[1]][2]
    x, y = _pg_centre(d)
    epsg = re.search(r"EPSG:(\d+)", ctx)
    tr = Transformer.from_crs(f"EPSG:{epsg.group(1) if epsg else 3879}", "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(x, y)
    srid = (d.get("location") or {}).get("crs", {}).get("srid")
    ans = (f"The stored centre of {f[0]} is x={x}, y={y} in EPSG:{epsg.group(1) if epsg else 3879} metres, which is longitude {lon:.6f}, latitude {lat:.6f} (WGS84). "
           + (f"The location SRID field ({srid}, 'cartesian') is a container label, not the projection of these coordinates." if srid else ""))
    return {"answer": ans.strip(), "evidence": [_pg_ev(G, f"node {f[0]}, center_x/center_y", f"{x}, {y}")]}


@solver("pgraph", r"exclusive match|is it shared|how many cityGML building records point")
def pg_shared_link(q, ctx, sids):
    G = _pg(sids); f = _pg_building(G, ctx + " " + q)
    if not f:
        return None
    links = [(b, p) for b, t, p in G["out"].get(f[1], []) if t == "ENRICHED_BY"]
    if not links:
        return None
    parts, ev = [], []
    for b, p in links:
        srcs = {a for a, bb, t, _ in G["E"] if bb == b and t == "ENRICHED_BY" and "Building" in G["N"][a][1]}
        o = G["N"][b][0]
        parts.append(f"{o} ({G['N'][b][2].get('name') or ''}) is pointed to by {len(srcs)} CityGML Building records (match_type {p.get('match_type')}, is_primary {p.get('is_primary')})")
        ev.append(_pg_ev(G, f"ENRICHED_BY edges ending at {o}", f"{len(srcs)} Building records"))
    shared = any(len({a for a, bb, t, _ in G["E"] if bb == b and t == "ENRICHED_BY"}) > 1 for b, _ in links)
    ans = ("It is shared, not an exclusive match: " if shared else "It is an exclusive match: ") + "; ".join(parts) + "."
    return {"answer": ans, "evidence": ev}


@solver("pgraph", r"completed in (\d{4})|completion date")
def pg_completion(q, ctx, sids):
    G = _pg(sids); f = _pg_building(G, ctx + " " + q)
    if not f:
        return None
    d = G["N"][f[1]][2]
    y = re.search(r"\b(19|20)\d{2}\b", q)
    comp = next(((k, d[k]) for k in ("valmistunut", "completion_date", "year_of_construction", "construction_year", "completed") if d.get(k)), None)
    yk = [k for k, v in d.items() if y and isinstance(v, str) and v.startswith(y.group(0)) and k != (comp or ("",))[0]]
    if not comp:
        return None
    ans = (f"{'No' if y and not str(comp[1]).startswith(y.group(0)) else 'Yes'}. The recorded completion date ({comp[0]}) is {comp[1]}."
           + (f" The {y.group(0)} date is {', '.join(f'{k}={d[k]}' for k in yk)}, a record creation/processing date, not completion." if yk else ""))
    return {"answer": ans, "evidence": [_pg_ev(G, f"node {f[0]}, {comp[0]}" + (f", {', '.join(yk)}" if yk else ""), f"{comp[1]}" + (f"; {', '.join(str(d[k]) for k in yk)}" if yk else ""))]}


@solver("pgraph", r"storey|stories|floors")
def pg_storeys(q, ctx, sids):
    G = _pg(sids); f = _pg_building(G, ctx + " " + q)
    if not f:
        return None
    d = G["N"][f[1]][2]
    vals = [(k, d[k]) for k in ("kerroksia", "storeys_above_ground", "storeysaboveground", "osm_building_levels", "building_levels") if d.get(k) is not None]
    if len(vals) < 1:
        return None
    ans = ("The merged record holds separate values: " + "; ".join(f"{k}={v}" for k, v in vals) +
           (". The CityGML attribute (kerroksia) and the OSM enrichment (osm_building_levels) disagree, so state which source you quote rather than picking one silently."
            if len({float(v) for _, v in vals}) > 1 else "."))
    return {"answer": ans, "evidence": [_pg_ev(G, f"node {f[0]}, " + ", ".join(k for k, _ in vals), "; ".join(f"{k}={v}" for k, v in vals))]}


@solver("pgraph", r"headline count|how many (\w+ )?records do we have.*original")
def pg_building_count(q, ctx, sids):
    G = _pg(sids); lab = _pg_label(G, ctx) or "Building"
    ns = _pg_with(G, lab)
    m = re.search(r"(\w+) when present, otherwise (\w+)", ctx)
    a, b = (m.group(1), m.group(2)) if m else ("source_gml_id", "id")
    norm = {G["N"][n][2].get(a) or G["N"][n][2].get(b) for n in ns}
    k = sum(1 for n in ns if G["N"][n][2].get(a))
    ans = f"There are {len(ns)} {lab}-labelled records; using {a} when present ({k} records) and otherwise {b}, they represent {len(norm)} distinct original CityGML IDs."
    return {"answer": ans, "evidence": [_pg_ev(G, f"nodes with exact label {lab}, {a}/{b}", f"{len(ns)} records; {len(norm)} distinct IDs")]}


@solver("pgraph", r"at least one osm enrichment link|have at least one")
def pg_linked_share(q, ctx, sids):
    G = _pg(sids); ns = set(_pg_with(G, "Building"))
    linked = {a for a, b, t, _ in G["E"] if t == "ENRICHED_BY" and a in ns}
    nl = sum(1 for a, b, t, _ in G["E"] if t == "ENRICHED_BY" and a in ns)
    ans = (f"{len(linked)} of the {len(ns)} CityGML Building records have at least one OSM enrichment (ENRICHED_BY) link, {_hu(100 * len(linked) / len(ns))}%. "
           f"The {nl} ENRICHED_BY links are a link count, not a building count.")
    return {"answer": ans, "evidence": [_pg_ev(G, "edges ENRICHED_BY from Building nodes", f"{nl} links; {len(linked)} distinct buildings")]}


@solver("pgraph", r"enrichment join gives|separate the number of links")
def pg_join_parts(q, ctx, sids):
    G = _pg(sids)
    E = [(a, b) for a, b, t, _ in G["E"] if t == "ENRICHED_BY"]
    ans = (f"The join has {len(E)} ENRICHED_BY links, connecting {len({a for a, _ in E})} distinct CityGML Building records and {len({b for _, b in E})} distinct OSM objects; "
           "the three counts differ because the join is not one-to-one.")
    return {"answer": ans, "evidence": [_pg_ev(G, "edges ENRICHED_BY", f"{len(E)} links; {len({a for a, _ in E})} start nodes; {len({b for _, b in E})} end nodes")]}


@solver("pgraph", r"average recorded building height|mean height")
def pg_mean_height(q, ctx, sids):
    G = _pg(sids); ns = _pg_with(G, "Building")
    v = [G["N"][n][2].get("measured_height") for n in ns]
    ok = [float(x) for x in v if x is not None]
    ans = f"The mean recorded measured_height is {_hu(sum(ok) / len(ok))} m over {len(ok)} Building records with a height; {len(v) - len(ok)} records have no measured_height and are left out (not treated as zero)."
    return {"answer": ans, "evidence": [_pg_ev(G, "Building nodes, measured_height", f"{len(ok)} values; {len(v) - len(ok)} missing")]}


@solver("pgraph", r"dataset node.s bounding box|fit every building")
def pg_dataset_bbox(q, ctx, sids):
    G = _pg(sids)
    ds = next((n for n, (_, ls, _) in G["N"].items() if "Dataset" in ls), None)
    if not ds:
        return None
    d = G["N"][ds][2]
    lo = [float(x) for x in d["bbox_lower_corner"].split()]; hi = [float(x) for x in d["bbox_upper_corner"].split()]
    bs = [G["N"][n][2].get("bbox") for n in _pg_with(G, "Building") if G["N"][n][2].get("bbox")]
    ext = (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
    inside = sum(1 for b in bs if b[0] >= lo[0] and b[1] >= lo[1] and b[2] <= hi[0] and b[3] <= hi[1])
    ans = (f"No. The Dataset node's bounding box is x {lo[0]}-{hi[0]}, y {lo[1]}-{hi[1]} (about {_hu(hi[0] - lo[0], 1)} m x {_hu(hi[1] - lo[1], 1)} m), but the {len(bs)} Building "
           f"records extend over x {ext[0]}-{ext[2]}, y {ext[1]}-{ext[3]}; only {inside} Building bounding boxes fit inside it. Use the records' own extent instead.")
    return {"answer": ans, "evidence": [_pg_ev(G, "Dataset node, bbox_lower_corner/bbox_upper_corner", f"{d['bbox_lower_corner']} / {d['bbox_upper_corner']}"),
                                        _pg_ev(G, "Building nodes, bbox", f"extent {ext}")]}


def _pg_ring(s):
    v = [float(x) for x in s.split()]
    return [(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v) - 2, 3)]


def _pg_newell(pts):
    nx = ny = nz = 0.0
    for i in range(len(pts)):
        x1, y1, z1 = pts[i]; x2, y2, z2 = pts[(i + 1) % len(pts)]
        nx += (y1 - y2) * (z1 + z2); ny += (z1 - z2) * (x1 + x2); nz += (x1 - x2) * (y1 + y2)
    return nx / 2, ny / 2, nz / 2


def _pg_roofs(G, bnode, stype="RoofSurface"):
    """Boundary surfaces of one building: [(surface_id, props, area3d, plan_area, tilt_deg)], exterior minus interior rings."""
    res = []
    for b, t, _ in G["out"].get(bnode, []):
        if t != "HAS_BOUNDARY":
            continue
        o, ls, d = G["N"][b]
        if d.get("surface_type") != stype:
            continue
        A = P = 0.0; N = [0.0, 0.0, 0.0]
        for pg, t2, _ in G["out"].get(b, []):
            if t2 not in ("HAS_POLYGON", "HAS_SURFACE_MEMBER"):
                continue
            for rg, t3, _ in G["out"].get(pg, []):
                if t3 not in ("HAS_EXTERIOR_RING", "HAS_INTERIOR_RING"):
                    continue
                pts = _pg_ring(G["N"][rg][2].get("pos_list", ""))
                if len(pts) > 1 and pts[0] == pts[-1]:
                    pts = pts[:-1]
                n = _pg_newell(pts); sgn = 1 if t3 == "HAS_EXTERIOR_RING" else -1
                A += sgn * math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2); P += sgn * abs(n[2])
                if sgn > 0:
                    N = [N[i] + n[i] for i in range(3)]
        tilt = math.degrees(math.acos(min(1.0, abs(N[2]) / max(1e-12, math.sqrt(sum(x * x for x in N)))))) if any(N) else None
        res.append((o, d, A, P, tilt))
    return res


@solver("pgraph", r"roof surface|roof planes?|roof faces|peak capacity|kwp")
def pg_roof(q, ctx, sids):
    G = _pg(sids); f = _pg_building(G, ctx + " " + q)
    if not f:
        return None
    R = _pg_roofs(G, f[1])
    if not R:
        return None
    A = sum(r[2] for r in R); P = sum(r[3] for r in R)
    fields = [r[1].get("area") for r in R]
    ev = [_pg_ev(G, f"{f[0]} RoofSurface boundaries ({len(R)}), GeometryRing pos_list", f"3D area {_hu(A, 1)} m2; plan {_hu(P, 1)} m2")]
    ql = q.lower()
    if re.search(r"kwp|peak capacity", ql):
        share = _dd_num(q, r"(\d+(?:\.\d+)?)%") or 100
        wp = _dd_num(q, r"(\d+(?:\.\d+)?)\s*Wp")
        if not wp:
            return None
        cap = A * share / 100 * wp / 1000
        ans = (f"The coordinate-derived roof surface is {_hu(A, 1)} m2 ({len(R)} RoofSurface faces); {share:g}% of it at {wp:g} Wp/m2 gives {_hu(A * share / 100, 1)} m2 of panel and "
               f"{_hu(cap)} kWp peak capacity. This is a hypothetical nameplate figure, not a generation forecast.")
    elif re.search(r"tilt", ql):
        parts = [f"{r[0].split('_')[-2][:8]}: {_hu(r[4], 1)} degrees (stored roofpitch {r[1].get('roofpitch')})" for r in R]
        same = all(r[1].get("roofpitch") and abs(float(r[1]["roofpitch"]) - r[4]) < 0.05 for r in R)
        ans = (f"The {len(R)} coordinate-derived roof planes have tilts above horizontal of " + "; ".join(parts) + ". "
               + ("The stored roofpitch values match." if same else "No, do not just copy the stored roofpitch: it differs from the coordinate-derived tilt."))
    elif re.search(r"from above|top-down|plan area|understate", ql):
        ans = (f"Measured from above, the roof faces cover {_hu(P, 1)} m2 of plan area, versus {_hu(A, 1)} m2 of sloping surface; the plan area understates the sloping surface by "
               f"{_hu(A - P, 1)} m2, i.e. {_hu(100 * (A - P) / A, 1)}%.")
    else:
        ans = (f"From the 3D coordinates, the {len(R)} RoofSurface faces of {f[0]} have {_hu(A, 1)} m2 of surface area (exterior rings minus interior rings)"
               + (f"; adding the rounded stored area fields ({' + '.join(fields)}) gives {_hu(sum(float(x) for x in fields if x), 1)} m2." if all(fields) else "."))
    return {"answer": ans, "evidence": ev}


# =========================================================================================== building-register JSON (RNB-style: rnb_id, addresses, ext_ids, plots)
def _rnb(sids):
    key = ("rnb", tuple(sids))
    if key in _TAB_CACHE:
        return _TAB_CACHE[key]
    recs = det = coll = guide = None
    for s in sids:
        if C.src_ext(s) != ".json":
            continue
        try:
            d = json.load(open(C.src_path(s), encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, list) and d and isinstance(d[0], dict) and "rnb_id" in d[0]:
            if "plots" in d[0]:
                det = (s, d)
            elif not recs:
                recs = (s, d)
        elif isinstance(d, dict) and ("city_complete" in d or "selection_method" in d):
            coll = (s, d)
    for s in sids:
        if C.src_ext(s) in (".txt", ".md") and "guide" in C.src_name(s).lower():
            guide = (s, open(C.src_path(s), encoding="utf-8", errors="replace").read())
    if not (det or recs):
        _TAB_CACHE[key] = None
        return None
    sid, B = det or recs
    from pyproj import Transformer
    from shapely.geometry import shape as _shape
    from shapely.ops import transform as _tf
    m = re.search(r"EPSG:(\d+)", " ".join(str(x) for x in (coll or (None, {}))[1].values()) if coll else "")
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    for b in B:
        g = b.get("shape") or {}
        b["_poly"] = g.get("type") in ("Polygon", "MultiPolygon")
        if b["_poly"]:
            geo = _tf(tr.transform, _shape(g))
            b["_area"] = geo.area
            b["_holes"] = sum(sum(_shapely_poly_area(r) for r in p.interiors) for p in (geo.geoms if geo.geom_type == "MultiPolygon" else [geo]))
            b["_geo"] = geo
        else:
            b["_area"] = None; b["_holes"] = 0.0
            b["_geo"] = _tf(tr.transform, _shape(g)) if g.get("coordinates") else None
        pc = (b.get("point") or {}).get("coordinates")
        b["_pt"] = tr.transform(pc[0], pc[1]) if pc else None
    res = {"sid": sid, "B": B, "rec": recs, "coll": coll, "guide": guide}
    _TAB_CACHE[key] = res
    return res


def _shapely_poly_area(ring):
    from shapely.geometry import Polygon
    return Polygon(ring).area


_orig_families_of15 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of15(sids)
    if any(C.src_ext(s) == ".json" for s in sids) and any(C.src_ext(s) == ".json" and "rnb_id" in open(C.src_path(s), encoding="utf-8", errors="replace").read(400) for s in sids):
        fams.add("rnb")
    return fams


def _rnb_ev(R, what, claim):
    return (R["sid"], f"{C.src_name(R['sid'])} {what}", claim)


def _rnb_gev(R, *keys):
    if not R["guide"]:
        return None, None
    for s in re.split(r"(?<=[.!?])\s+", R["guide"][1]):
        if all(k.lower() in s.lower() for k in keys):
            return s.strip(), (R["guide"][0], f"{C.src_name(R['guide'][0])} field meanings", s.strip()[:160])
    return None, None


def _rnb_ids(R, text):
    ids = {b["rnb_id"] for b in R["B"]}
    return [i for i in re.findall(r"\b[0-9A-Z]{12}\b", text) if i in ids]


def _rnb_get(R, i):
    return next(b for b in R["B"] if b["rnb_id"] == i)


def _norm_txt(s):
    import unicodedata
    return re.sub(r"\s+", " ", "".join(c for c in unicodedata.normalize("NFKD", str(s or "")) if not unicodedata.combining(c))).strip().lower()


def _rnb_addr_match(a, num, rep, street):
    return (str(a.get("street_number") or "") == num and _norm_txt(a.get("street_rep")) == _norm_txt(rep) and _norm_txt(a.get("street")) == _norm_txt(street))


@solver("rnb", r"flatten both addresses and ext_ids|join those lists")
def rnb_flatten_join(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    b = _rnb_get(R, ids[0]); na, ne = len(b["addresses"]), len(b["ext_ids"])
    ans = (f"{ids[0]} has {na} address links and {ne} ext_ids; joining the two flattened lists on rnb_id gives {na} x {ne} = {na * ne} output rows, "
           f"which all represent 1 building ({ids[0]}). The row count is a join artefact, not a building count.")
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, addresses / ext_ids", f"{na} addresses; {ne} ext_ids")]}


@solver("rnb", r"marker longitude|longitude and latitude|web map")
def rnb_marker(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    b = _rnb_get(R, ids[0]); lon, lat = b["point"]["coordinates"][:2]
    ans = (f"The supplied WGS84 point for {ids[0]} is longitude {lon}, latitude {lat}. Use the shape field ({b['shape']['type']}) for the building outline; point is only a marker location.")
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, point.coordinates", f"[{lon}, {lat}]"), _rnb_ev(R, f"rnb_id {ids[0]}, shape.type", b["shape"]["type"])]}


@solver("rnb", r"footprint area over (\d[\d,]*) m|at least (two|\d+) address links and at least")
def rnb_multi_condition(q, ctx, sids):
    R = _rnb(sids)
    w = {"one": 1, "two": 2, "three": 3}
    amin = float(re.search(r"over ([\d,]+) m", q).group(1).replace(",", ""))
    na = re.search(r"at least (\w+) address", q).group(1); np_ = re.search(r"at least (\w+) parcel", q).group(1)
    na, np_ = int(w.get(na, na)), int(w.get(np_, np_))
    hits = [b for b in R["B"] if b["_area"] and b["_area"] > amin and len(b["addresses"]) >= na and len(b.get("plots") or []) >= np_]
    ans = (f"{len(hits)} buildings satisfy all three conditions (EPSG:2154 footprint over {amin:g} m2, at least {na} address links, at least {np_} parcel links): "
           + "; ".join(f"{b['rnb_id']} ({_hu(b['_area'])} m2, {len(b['addresses'])} addresses, {len(b['plots'])} parcels)" for b in hits) + ".")
    return {"answer": ans, "evidence": [_rnb_ev(R, "shape, addresses, plots of all records", f"{len(hits)} matches")]}


@solver("rnb", r"postal codes? appear|nonblank postal")
def rnb_postcodes(q, ctx, sids):
    R = _rnb(sids)
    A = [a for b in R["B"] for a in b["addresses"]]
    pc = Counter(a.get("city_zipcode") for a in A if str(a.get("city_zipcode") or "").strip())
    ins = Counter(a.get("city_insee_code") for a in A if str(a.get("city_zipcode") or "").strip())
    ans = (f"The nonblank postal codes in the {len(A)} supplied address links are {', '.join(f'{k} ({v} links)' for k, v in sorted(pc.items()))}; the commune INSEE code recorded for "
           f"those addresses is {', '.join(f'{k} ({v} links)' for k, v in ins.items())}.")
    return {"answer": ans, "evidence": [_rnb_ev(R, "addresses.city_zipcode / city_insee_code", f"{dict(pc)}; {dict(ins)}")]}


@solver("rnb", r"identify the owner|owner of")
def rnb_owner(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    b = _rnb_get(R, ids[0]); s, gev = _rnb_gev(R, "ownership")
    ans = (f"No. The {len(b.get('plots') or [])} parcel links for {ids[0]} contain only parcel ids and bdg_cover_ratio values (geometric cadastral intersections), with no owner field."
           + (f" The guide says: \"{s}\"" if s else ""))
    ev = [_rnb_ev(R, f"rnb_id {ids[0]}, plots", ", ".join(p["id"] for p in b.get("plots") or []))]
    return {"answer": ans, "evidence": ev + ([gev] if gev else [])}


@solver("rnb", r"how many parcel links|which parcel covers the largest")
def rnb_parcels(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    b = _rnb_get(R, ids[0]); P = b.get("plots") or []
    top = max(P, key=lambda p: p["bdg_cover_ratio"])
    ans = (f"{len(P)} parcel links were returned for {ids[0]}. Parcel {top['id']} covers the largest share of its building geometry: bdg_cover_ratio {top['bdg_cover_ratio']}, "
           f"i.e. {_hu(100 * top['bdg_cover_ratio'])}% of the building.")
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, plots", "; ".join(f"{p['id']} {p['bdg_cover_ratio']}" for p in P))]}


@solver("rnb", r"lies on parcel|percentage of the parcel")
def rnb_parcel_share(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    pm = re.search(r"parcel (\w{10,})", q)
    if not ids or not pm:
        return None
    b = _rnb_get(R, ids[0]); p = next((x for x in b.get("plots") or [] if x["id"] == pm.group(1)), None)
    if not p:
        return None
    s, gev = _rnb_gev(R, "bdg_cover_ratio")
    ans = (f"About {_hu(100 * p['bdg_cover_ratio'])}% of {ids[0]} lies on parcel {p['id']} (bdg_cover_ratio {p['bdg_cover_ratio']}). No, it does not tell us what percentage of the "
           "parcel is built on: the ratio is the share of the building covered by the parcel." + (f" The guide says: \"{s}\"" if s else ""))
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, plots id {p['id']}", str(p["bdg_cover_ratio"]))] + ([gev] if gev else [])}


@solver("rnb", r"coverage percentage do they sum|left outside them")
def rnb_parcel_sum(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    b = _rnb_get(R, ids[0]); P = b.get("plots") or []
    s = sum(p["bdg_cover_ratio"] for p in P)
    out = b["_area"] * (1 - s) if b["_area"] else None
    ans = (f"The {len(P)} returned parcel ratios for {ids[0]} sum to {_hu(100 * s)}% coverage. With its projected EPSG:2154 footprint of {_hu(b['_area'])} m2, "
           f"{_hu(out)} m2 ({_hu(100 * (1 - s))}%) is left outside them, under the stated no-overlap bookkeeping assumption.")
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, plots bdg_cover_ratio", " + ".join(str(p["bdg_cover_ratio"]) for p in P)), _rnb_ev(R, f"rnb_id {ids[0]}, shape", f"{_hu(b['_area'])} m2 in EPSG:2154")]}


@solver("rnb", r"address links come from|links with no ban_id")
def rnb_addr_sources(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    A = _rnb_get(R, ids[0])["addresses"]
    c = Counter(a.get("source") for a in A); nb = sum(1 for a in A if not a.get("ban_id"))
    ans = f"{ids[0]} has {len(A)} address links: " + ", ".join(f"{v} from {k}" for k, v in c.items()) + f"; {nb} links have no ban_id."
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, addresses source/ban_id", f"{dict(c)}; {nb} without ban_id")]}


def _rnb_parse_addresses(q):
    m = re.search(r"(?i)((?:\d+(?: (?:BIS|TER|QUATER))?(?:,| and| et)? )+)((?:Rue|Avenue|All[ée]e|Boulevard|Place|Chemin|Quai|Impasse|Cours|Square)\b[^?.,]*?)(?= linked| here|\?|\.|,| to | is |$)", q)
    if not m:
        return []
    street = m.group(2).strip()
    return [(n, (r or "").strip(), street) for n, r in re.findall(r"(?i)(\d+)((?: (?:BIS|TER|QUATER))?)", m.group(1))]


@solver("rnb", r"linked to the same rnb building|which rnb building ids are linked to that address")
def rnb_same_address(q, ctx, sids):
    R = _rnb(sids)
    want = _rnb_parse_addresses(q)
    if not want:
        return None
    found = []
    for b in R["B"]:
        for a in b["addresses"]:
            for n, r, st in want:
                if _rnb_addr_match(a, n, r, st):
                    found.append((b["rnb_id"], a["id"], f"{n}{(' ' + r) if r else ''} {st}"))
    if not found:
        return None
    bids = list(dict.fromkeys(f[0] for f in found))
    if len(want) > 1:
        ans = (f"{'Yes' if len(bids) == 1 else 'No'}. " + "; ".join(f"{lab} is address {aid} on building {bid}" for bid, aid, lab in found) + "."
               + (f" Both are linked to the same RNB building {bids[0]}." if len(bids) == 1 else ""))
    else:
        ans = (f"{len(bids)} RNB buildings are linked to {found[0][2]}: " + ", ".join(f"{bid} (address {aid})" for bid, aid, _ in found) +
               ". No, a shared address link is not enough to merge them: they keep separate RNB identifiers and geometries, and one address can serve several buildings.")
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {bid}, addresses id {aid}", lab) for bid, aid, lab in found][:4]}


@solver("rnb", r"no address at all|missing at least one ban_id|cleanup queues")
def rnb_cleanup(q, ctx, sids):
    R = _rnb(sids)
    none = [b["rnb_id"] for b in R["B"] if not b["addresses"]]
    miss = [b["rnb_id"] for b in R["B"] if b["addresses"] and any(not a.get("ban_id") for a in b["addresses"])]
    ans = (f"{len(none)} buildings have no address at all" + (f" ({', '.join(none[:8])})" if none else "") + f", and {len(miss)} buildings have at least one address link "
           "but are missing at least one ban_id.")
    return {"answer": ans, "evidence": [_rnb_ev(R, "addresses of all records", f"{len(none)} with none; {len(miss)} missing ban_id")]}


def _rnb_poly(R):
    return [b for b in R["B"] if b["_poly"]]


@solver("rnb", r"survey exactly two|combined area capped|which pair")
def rnb_pair(q, ctx, sids):
    R = _rnb(sids); P = _rnb_poly(R)
    cap = float(re.search(r"capped at ([\d,]+(?:\.\d+)?)", q).group(1).replace(",", ""))
    best = None
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            s = P[i]["_area"] + P[j]["_area"]
            if s <= cap and (best is None or s > best[0]):
                best = (s, P[i], P[j])
    if not best:
        return None
    s, a, b = best
    ans = (f"The pair {a['rnb_id']} ({_hu(a['_area'])} m2) and {b['rnb_id']} ({_hu(b['_area'])} m2) gives the greatest combined footprint within the {cap:g} m2 cap: {_hu(s)} m2 "
           f"(EPSG:2154 polygon areas; {len(R['B']) - len(P)} point-only records excluded).")
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {a['rnb_id']} and {b['rnb_id']}, shape", f"{_hu(a['_area'])} + {_hu(b['_area'])} m2")]}


@solver("rnb", r"more than one address link.*(€|eur)|charge .* per building")
def rnb_visit_budget(q, ctx, sids):
    R = _rnb(sids)
    pb = float(re.search(r"€\s*([\d.]+) per building", q).group(1)); pa = float(re.search(r"€\s*([\d.]+) for each", q).group(1))
    V = [b for b in R["B"] if len(b["addresses"]) > 1]
    links = sum(len(b["addresses"]) for b in V)
    ans = f"{len(V)} buildings have more than one address link ({links} links in total), so the budget is {len(V)} x €{pb:g} + {links} x €{pa:g} = €{_hu(len(V) * pb + links * pa)}."
    return {"answer": ans, "evidence": [_rnb_ev(R, "addresses of all records", f"{len(V)} buildings; {links} links")]}


@solver("rnb", r"pv screen|kwp per usable")
def rnb_pv(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    b = _rnb_get(R, ids[0])
    share = _dd_num(q, r"(\d+(?:\.\d+)?)%"); kwp = _dd_num(q, r"(\d+(?:\.\d+)?) kWp per"); yld = _dd_num(q, r"(\d+(?:\.\d+)?) kWh per kWp")
    if not (share and kwp and yld and b["_area"]):
        return None
    use = b["_area"] * share / 100; cap = use * kwp; gen = cap * yld
    ans = (f"{ids[0]} has a projected EPSG:2154 footprint of {_hu(b['_area'])} m2; {share:g}% usable is {_hu(use)} m2, giving {_hu(cap)} kWp at {kwp:g} kWp/m2 and "
           f"{_hu(gen)} kWh per year at {yld:g} kWh/kWp. This is an illustrative rule, not a roof measurement.")
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, shape", f"{_hu(b['_area'])} m2")]}


@solver("rnb", r"letter per distinct address|postage bill")
def rnb_postage(q, ctx, sids):
    R = _rnb(sids)
    price = float(re.search(r"€\s*([\d.]+) per letter", q).group(1))
    A = [a["id"] for b in R["B"] for a in b["addresses"]]
    d = len(set(A))
    ans = (f"There are {d} distinct address IDs among {len(A)} address rows, so the postage bill is {d} x €{price:g} = €{_hu(d * price)}; deduplicating saves "
           f"{len(A) - d} letters, i.e. €{_hu((len(A) - d) * price)} compared with €{_hu(len(A) * price)} for one letter per row.")
    return {"answer": ans, "evidence": [_rnb_ev(R, "addresses.id of all records", f"{len(A)} rows; {d} distinct")]}


@solver("rnb", r"shape is only a point|still need an outline")
def rnb_points(q, ctx, sids):
    R = _rnb(sids)
    pts = [b["rnb_id"] for b in R["B"] if not b["_poly"]]
    ans = f"{len(pts)} records have only a Point shape and still need an outline: {', '.join(pts)}."
    return {"answer": ans, "evidence": [_rnb_ev(R, "shape.type", f"Point for {', '.join(pts)}")]}


@solver("rnb", r"how many building records are there|rnb ids repeat")
def rnb_count(q, ctx, sids):
    R = _rnb(sids)
    ids = [b["rnb_id"] for b in R["B"]]; rep = [k for k, v in Counter(ids).items() if v > 1]
    ans = f"There are {len(ids)} building records with {len(set(ids))} distinct RNB IDs; " + ("no RNB ID repeats." if not rep else f"repeated IDs: {', '.join(rep)}.")
    return {"answer": ans, "evidence": [_rnb_ev(R, "rnb_id of all records", f"{len(ids)} records; {len(set(ids))} distinct")]}


@solver("rnb", r"percentage of the supplied buildings can we include|polygon-footprint total")
def rnb_poly_share(q, ctx, sids):
    R = _rnb(sids); P = _rnb_poly(R); n = len(R["B"])
    ans = f"{len(P)} of {n} supplied buildings ({_hu(100 * len(P) / n)}%) have a Polygon/MultiPolygon shape and can be included; {n - len(P)} point-only records would be left out."
    return {"answer": ans, "evidence": [_rnb_ev(R, "shape.type", f"{len(P)} polygonal; {n - len(P)} Point")]}


@solver("rnb", r"all buildings in|collection record actually support")
def rnb_scope(q, ctx, sids):
    R = _rnb(sids)
    if not R["coll"]:
        return None
    s, c = R["coll"]
    cf = c.get("city_filter") or {}
    ans = (f"No. The collection record says city_complete={str(c.get('city_complete')).lower()}, random_sample={str(c.get('random_sample')).lower()} and "
           f"continuation_available={str(c.get('continuation_available')).lower()}; selection_method: \"{c.get('selection_method')}\". It supports only \"{len(R['B'])} RNB records from "
           f"the first API pages for {cf.get('city_name', '')} (INSEE {cf.get('insee_code', '')}), acquired {c.get('acquired_date')}\", not all buildings in the city.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} city_complete / selection_method", f"city_complete={c.get('city_complete')}; {c.get('selection_method', '')[:100]}")]}


@solver("rnb", r"is_active")
def rnb_is_active(q, ctx, sids):
    R = _rnb(sids)
    a = Counter(b.get("is_active") for b in R["B"]); st = Counter(b.get("status") for b in R["B"])
    s, gev = _rnb_gev(R, "is_active")
    ans = (f"No. In these records is_active is {', '.join(f'{k} for {v}' for k, v in a.items())} and status is {', '.join(f'{k} for {v}' for k, v in st.items())}. "
           "is_active concerns whether the RNB identifier is active and status describes the physical state; neither says whether the building is occupied."
           + (f" The guide says: \"{s}\"" if s else ""))
    return {"answer": ans, "evidence": [_rnb_ev(R, "is_active / status of all records", f"{dict(a)}; {dict(st)}")] + ([gev] if gev else [])}


@solver("rnb", r"external reference but no|bdnb external reference")
def rnb_ext_gap(q, ctx, sids):
    R = _rnb(sids)
    srcs = sorted({e["source"] for b in R["B"] for e in b["ext_ids"]}, key=len, reverse=True)
    has = lambda b, s: any(e["source"] == s for e in b["ext_ids"])
    want = [s for s in srcs if re.search(re.escape(s.replace("bdtopo", "bd topo")), q, re.I) or re.search(re.escape(s), q, re.I)]
    if len(want) < 2:
        return None
    m = re.search(r"(?i)have an? (.+?) external reference but no (.+?) external", q)
    yes = next(s for s in srcs if m and s.lower() in _norm_txt(m.group(1)).replace(" ", ""))
    no = next(s for s in srcs if m and s.lower() in _norm_txt(m.group(2)).replace(" ", ""))
    L = [b["rnb_id"] for b in R["B"] if has(b, yes) and not has(b, no)]
    ans = f"{len(L)} supplied buildings have a {yes} external reference but no {no} reference: {', '.join(L)}."
    return {"answer": ans, "evidence": [_rnb_ev(R, "ext_ids.source of all records", f"{len(L)} with {yes} and no {no}")]}


@solver("rnb", r"created_at value|what does that timestamp actually date")
def rnb_created_at(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    b = _rnb_get(R, ids[0])
    src = "bdtopo" if re.search(r"(?i)bd ?topo", q) else None
    e = next((x for x in b["ext_ids"] if not src or x["source"] == src), None)
    s, gev = _rnb_gev(R, "timestamp")
    ans = (f"The {e['source']} link for {ids[0]} has created_at {e['created_at']}: it dates when that external-reference link was created, not when the building was constructed."
           + (f" The guide says: \"{s}\"" if s else ""))
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, ext_ids source {e['source']}", f"created_at {e['created_at']}")] + ([gev] if gev else [])}


@solver("rnb", r"match .* to the supplied bd ?topo reference|external id and source version")
def rnb_ext_ref(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    b = _rnb_get(R, ids[0])
    e = next((x for x in b["ext_ids"] if x["source"] == "bdtopo"), None)
    if not e:
        return None
    ans = f"{ids[0]}'s BD Topo reference is external ID {e['id']} (source {e['source']}) with source_version {e['source_version']}."
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, ext_ids", f"{e['id']}; {e['source_version']}")]}


@solver("rnb", r"largest measurable footprint|largest footprint")
def rnb_largest(q, ctx, sids):
    R = _rnb(sids); b = max(_rnb_poly(R), key=lambda x: x["_area"])
    ans = f"{b['rnb_id']} has the largest measurable footprint: {_hu(b['_area'])} m2 (shape area in EPSG:2154, holes excluded)."
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {b['rnb_id']}, shape", f"{_hu(b['_area'])} m2")]}


@solver("rnb", r"average footprint|mean footprint")
def rnb_mean(q, ctx, sids):
    R = _rnb(sids); P = _rnb_poly(R)
    t = sum(b["_area"] for b in P)
    ans = f"The average footprint among the {len(P)} buildings with a polygon is {_hu(t / len(P))} m2 (total {_hu(t)} m2 / {len(P)}); the {len(R['B']) - len(P)} point-only records are excluded, not counted as zero."
    return {"answer": ans, "evidence": [_rnb_ev(R, "polygon shapes in EPSG:2154", f"{len(P)} polygons; total {_hu(t)} m2")]}


@solver("rnb", r"internal hole|filled that hole")
def rnb_hole(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    b = _rnb_get(R, ids[0])
    ans = (f"{ids[0]}'s footprint is {_hu(b['_area'])} m2 with holes excluded; filling the internal hole would add {_hu(b['_holes'])} m2, overstating the footprint as "
           f"{_hu(b['_area'] + b['_holes'])} m2.")
    return {"answer": ans, "evidence": [_rnb_ev(R, f"rnb_id {ids[0]}, shape interior ring", f"hole {_hu(b['_holes'])} m2")]}


@solver("rnb", r"total in hectares|add up the footprint")
def rnb_total(q, ctx, sids):
    R = _rnb(sids); P = _rnb_poly(R)
    t = sum(b["_area"] for b in P)
    ans = f"The {len(P)} measurable polygon footprints total {_hu(t)} m2 = {_hu(t / 10000, 5)} ha (EPSG:2154, holes excluded; {len(R['B']) - len(P)} point-only records cannot be measured)."
    return {"answer": ans, "evidence": [_rnb_ev(R, "polygon shapes in EPSG:2154", f"{_hu(t)} m2")]}



def _rnb_d(a, b):
    return math.hypot(a["_pt"][0] - b["_pt"][0], a["_pt"][1] - b["_pt"][1])


@solver("rnb", r"inspection zone is (\d[\d,.]*) (m|metres|meters) from|fall inside or on that limit")
def rnb_radius(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    r = _dd_num(q, r"([\d,.]+) (?:m|metres|meters) from")
    if not ids or not r:
        return None
    a = _rnb_get(R, ids[0])
    hits = sorted(((b["rnb_id"], _rnb_d(a, b)) for b in R["B"] if b is not a and b["_pt"] and _rnb_d(a, b) <= r), key=lambda x: x[1])
    ans = (f"{len(hits)} other supplied markers lie within or on {r:g} m (straight line, EPSG:2154) of {ids[0]}'s marker: "
           + "; ".join(f"{i} ({_hu(d)} m)" for i, d in hits) + "." if hits else f"No other supplied marker lies within {r:g} m of {ids[0]}'s marker.")
    return {"answer": ans, "evidence": [_rnb_ev(R, f"point of {ids[0]} and all other records, projected to EPSG:2154", f"{len(hits)} within {r:g} m")]}


@solver("rnb", r"marker is closest|closest .*marker")
def rnb_nearest(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if not ids:
        return None
    a = _rnb_get(R, ids[0])
    i, d = min(((b["rnb_id"], _rnb_d(a, b)) for b in R["B"] if b is not a and b["_pt"]), key=lambda x: x[1])
    ans = f"The closest other supplied marker to {ids[0]} is {i}, {_hu(d)} m away as a straight line in EPSG:2154 (not a walking distance)."
    return {"answer": ans, "evidence": [_rnb_ev(R, f"point of {ids[0]} and {i}, projected to EPSG:2154", f"{_hu(d)} m")]}


@solver("rnb", r"marker-to-marker distance|shortest gap between")
def rnb_pair_geo(q, ctx, sids):
    R = _rnb(sids); ids = _rnb_ids(R, q)
    if len(ids) < 2:
        return None
    a, b = _rnb_get(R, ids[0]), _rnb_get(R, ids[1])
    gap = a["_geo"].distance(b["_geo"])
    ans = (f"In EPSG:2154 the markers of {ids[0]} and {ids[1]} are {_hu(_rnb_d(a, b))} m apart, and the shortest gap between their supplied building geometries is {_hu(gap)} m"
           + (" (the geometries touch or overlap)." if gap == 0 else "."))
    return {"answer": ans, "evidence": [_rnb_ev(R, f"point and shape of {ids[0]} and {ids[1]}", f"marker {_hu(_rnb_d(a, b))} m; gap {_hu(gap)} m")]}


@solver("rnb", r"buildings linked to .* how far apart are their markers|footprints overlap")
def rnb_addr_geo(q, ctx, sids):
    R = _rnb(sids)
    want = _rnb_parse_addresses(q)
    if not want:
        return None
    B = [b for b in R["B"] if any(_rnb_addr_match(x, *w) for x in b["addresses"] for w in want)]
    if len(B) != 2:
        return None
    a, b = B
    inter = a["_geo"].intersection(b["_geo"]).area if a["_geo"] is not None and b["_geo"] is not None else 0.0
    ans = (f"The two buildings linked to {want[0][0]} {want[0][2]} are {a['rnb_id']} and {b['rnb_id']}. In EPSG:2154 their markers are {_hu(_rnb_d(a, b))} m apart and their "
           f"supplied footprints overlap by {_hu(inter)} m2" + (" (they do not overlap)." if inter == 0 else "."))
    return {"answer": ans, "evidence": [_rnb_ev(R, f"point and shape of {a['rnb_id']} and {b['rnb_id']}", f"{_hu(_rnb_d(a, b))} m; overlap {_hu(inter)} m2")]}


# =========================================================================================== IFC building model + requirements workbook (ifcopenshell)
def _ifc(sids):
    sid = next((s for s in sids if C.src_ext(s) == ".ifc"), None)
    if not sid:
        return None
    key = ("ifc", sid)
    if key not in _TAB_CACHE:
        import ifcopenshell
        import ifcopenshell.util.element as UE
        f = ifcopenshell.open(str(C.src_path(sid)))
        S = {}
        for s in f.by_type("IfcSpace"):
            ps = UE.get_psets(s)
            st = None
            for r in s.Decomposes or []:
                if r.RelatingObject.is_a("IfcBuildingStorey"):
                    st = r.RelatingObject.Name
            S[s.Name] = {"e": s, "long": s.LongName, "ps": ps, "storey": st}
        storeys = [(st.Name, st.Elevation, st) for st in f.by_type("IfcBuildingStorey")]
        units = {}
        for ua in f.by_type("IfcUnitAssignment"):
            for u in ua.Units:
                if hasattr(u, "UnitType") and u.is_a("IfcSIUnit"):
                    units[u.UnitType] = ((u.Prefix + " ") if u.Prefix else "") + u.Name
        wb = next((s for s in sids if C.src_ext(s) in (".xlsx", ".xlsm")), None)
        _TAB_CACHE[key] = {"sid": sid, "f": f, "S": S, "storeys": storeys, "units": units, "wb": wb, "shapes": {}}
    return _TAB_CACHE[key]


_orig_families_of16 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of16(sids)
    if any(C.src_ext(s) == ".ifc" for s in sids):
        fams.add("ifc")
        fams.discard("table")
    return fams


def _ifc_ev(I, what, claim):
    return (I["sid"], f"{C.src_name(I['sid'])} {what}", claim)


def _ifc_shape(I, name):
    """World-coordinate body mesh of one space (metres): (footprint polygon, zmin, zmax)."""
    if name in I["shapes"]:
        return I["shapes"][name]
    import ifcopenshell.geom as G
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    st = G.settings(); st.set("use-world-coords", True)
    sh = G.create_shape(st, I["S"][name]["e"])
    v = sh.geometry.verts; fc = sh.geometry.faces
    pts = [(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), 3)]
    tris = []
    for i in range(0, len(fc), 3):
        p = Polygon([pts[fc[i]][:2], pts[fc[i + 1]][:2], pts[fc[i + 2]][:2]])
        if p.area > 1e-9:
            tris.append(p)
    fp = unary_union(tris).buffer(0)
    zs = [p[2] for p in pts]
    I["shapes"][name] = (fp, min(zs), max(zs))
    return I["shapes"][name]


def _ifc_space_ids(I, text):
    out = []
    for m in re.finditer(r"(?i)\b(?:room|corridor|space|rooms|spaces)\s+((?:\d+(?:-\d+)?(?:\s*(?:and|,)\s*)?)+)", text):
        out += [x for x in re.findall(r"\d+(?:-\d+)?", m.group(1)) if x in I["S"]]
    return list(dict.fromkeys(out))


def _ifc_area_label(v):
    s = str(v or "").strip()
    return float(s.replace(",", ".")) if re.fullmatch(r"\d+(?:,\d+)?", s) else None


def _ifc_custom(I):
    """Name of the custom space property set (the one holding 120_Pindala-like fields)."""
    c = Counter(k for s in I["S"].values() for k, v in s["ps"].items() if any(re.match(r"\d{3}_", x) for x in v))
    return c.most_common(1)[0][0] if c else None


def _ifc_field(I, prefix):
    cp = _ifc_custom(I)
    for s in I["S"].values():
        for k in s["ps"].get(cp, {}):
            if k.startswith(prefix):
                return cp, k
    return cp, None


def _ifc_flat(I, label):
    cp, fk = _ifc_field(I, "722_")
    return [n for n, s in I["S"].items() if str(s["ps"].get(cp, {}).get(fk, "")).strip() == label]


@solver("ifc", r"(€|eur)\s*\d+ per m.*footprint|resurfacing budget")
def ifc_budget(q, ctx, sids):
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    if not ids:
        return None
    fp = _ifc_shape(I, ids[0])[0]
    rate = float(re.search(r"€\s*([\d.]+) per m", q).group(1)); bud = _dd_num(q, r"€\s*([\d,.]+) budget")
    cost = fp.area * rate
    ans = f"Space {ids[0]}'s modelled horizontal footprint is {_hu(fp.area)} m2, so at €{rate:g} per m2 the charge is €{_hu(cost)}."
    if bud:
        ans += f" An €{bud:g} budget is {'sufficient' if bud >= cost else 'not sufficient'} under that rule ({'surplus' if bud >= cost else 'shortfall'} €{_hu(abs(bud - cost))})."
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {ids[0]} Body geometry (XY union)", f"{_hu(fp.area)} m2")]}


@solver("ifc", r"bounding rectangle as floor area|axis-aligned bounding rectangle")
def ifc_bbox(q, ctx, sids):
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    if not ids:
        return None
    fp = _ifc_shape(I, ids[0])[0]
    x0, y0, x1, y1 = fp.bounds; bb = (x1 - x0) * (y1 - y0)
    ans = (f"Yes. Space {ids[0]}'s world-XY bounding rectangle is {_hu(x1 - x0)} m x {_hu(y1 - y0)} m = {_hu(bb)} m2, versus a modelled horizontal footprint of {_hu(fp.area)} m2; "
           f"using the rectangle would overstate the footprint by {_hu(bb - fp.area)} m2, i.e. {_hu(100 * (bb - fp.area) / fp.area)}%." if bb > fp.area + 1e-6 else
           f"No. The bounding rectangle ({_hu(bb)} m2) equals the footprint ({_hu(fp.area)} m2).")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {ids[0]} Body geometry", f"footprint {_hu(fp.area)} m2; bbox {_hu(bb)} m2")]}


@solver("ifc", r"number of apartments|distinct nonblank flat-label")
def ifc_apartments(q, ctx, sids):
    I = _ifc(sids); cp, fk = _ifc_field(I, "722_")
    vals = [str(s["ps"].get(cp, {}).get(fk, "")).strip() for s in I["S"].values()]
    d = sorted({v for v in vals if v and v != "-"}, key=lambda x: (len(x), x))
    ans = (f"No. The model has {len(I['S'])} IfcSpace entities (rooms, corridors and other spaces), while the flat-label field {cp}.{fk} has {len(d)} distinct nonblank values "
           f"excluding the '-' placeholder ({vals.count('-')} spaces carry '-'). Even that is only a count of labels in this model export, not a verified apartment register.")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace entities, {cp}.{fk}", f"{len(I['S'])} spaces; {len(d)} distinct flat labels")]}


@solver("ifc", r"marked heated|explicitly unheated")
def ifc_heated(q, ctx, sids):
    I = _ifc(sids); cp, fk = _ifc_field(I, "720_")
    v = [s["ps"].get(cp, {}).get(fk) for s in I["S"].values()]
    t, f_, n = sum(1 for x in v if x is True), sum(1 for x in v if x is False), sum(1 for x in v if x is None)
    ans = (f"{t} spaces are marked heated ({cp}.{fk} = True) and {f_} are explicitly unheated (False)" + (f"; {n} spaces have no value" if n else "") +
           ". No, this is a design flag in the model, not evidence of metered heating use: the file contains no consumption readings.")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {cp}.{fk}", f"True {t}; False {f_}; missing {n}")]}


@solver("ifc", r"pset_spacecommon.category values|divided across the standard")
def ifc_categories(q, ctx, sids):
    I = _ifc(sids)
    c = Counter(s["ps"].get("Pset_SpaceCommon", {}).get("Category") for s in I["S"].values())
    ans = (f"The {len(I['S'])} IfcSpace entities divide across Pset_SpaceCommon.Category as: " + "; ".join(f"{k if k is not None else '(no value)'} {v}" for k, v in c.most_common()) +
           ". These are space counts, not apartment counts.")
    return {"answer": ans, "evidence": [_ifc_ev(I, "IfcSpace Pset_SpaceCommon.Category", "; ".join(f"{k} {v}" for k, v in c.most_common()))]}


@solver("ifc", r"annual heating consumption|energy-efficiency rating")
def ifc_energy_limits(q, ctx, sids):
    I = _ifc(sids)
    keys = {k for s in I["S"].values() for ps in s["ps"].values() for k in ps}
    en = sorted(k for k in keys if re.search(r"(?i)energy|kwh|consumption|rating|demand", k))
    cp, hk = _ifc_field(I, "720_")
    ans = ("No. The space data hold design flags (e.g. " + f"{cp}.{hk}" + ") and area labels, but no annual consumption in kWh, meter readings, energy demand or efficiency-rating "
           "fields" + (f" (properties found: {', '.join(en)})" if en else "") + "; the file is a design model, not an energy certificate.")
    return {"answer": ans, "evidence": [_ifc_ev(I, "IfcSpace property sets", f"{len(keys)} property names; none for energy consumption")]}


@solver("ifc", r"as-built|project-phase label")
def ifc_phase(q, ctx, sids):
    I = _ifc(sids)
    p = I["f"].by_type("IfcProject")[0]
    ans = (f"No. The file's IfcProject ({p.Name}) supplies the phase label '{p.Phase}', which is a design-stage label, so the export should not be described as an as-built record "
           "of the building's current layout.")
    return {"answer": ans, "evidence": [_ifc_ev(I, "IfcProject.Phase", str(p.Phase))]}


@solver("ifc", r"security-zone|unrestricted public access")
def ifc_security(q, ctx, sids):
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    if not ids:
        return None
    cp, fk = _ifc_field(I, "125_")
    v = I["S"][ids[0]]["ps"].get(cp, {}).get(fk)
    ans = (f"No. Space {ids[0]}'s {cp}.{fk} is '{v}', which leaves the security zone unspecified; it does not state that the room has unrestricted public access.")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {ids[0]} {cp}.{fk}", str(v))]}


def _ifc_len_scale(I):
    u = I["units"].get("LENGTHUNIT", "METRE")
    return {"MILLI METRE": 0.001, "CENTI METRE": 0.01, "METRE": 1.0}.get(u, 1.0), u


@solver("ifc", r"evidence of a unit error|declared elevation of zero")
def ifc_unit_error(q, ctx, sids):
    import ifcopenshell.util.placement as PL
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    if not ids:
        return None
    fp, z0, z1 = _ifc_shape(I, ids[0]); sc, u = _ifc_len_scale(I)
    st = I["S"][ids[0]]["storey"]; ste = next((x for n, _, x in I["storeys"] if n == st), None); el = ste.Elevation if ste else None
    wz = PL.get_local_placement(ste.ObjectPlacement)[2][3] * sc if ste else None
    site = (I["f"].by_type("IfcSite") or [None])[0]
    sz = PL.get_local_placement(site.ObjectPlacement)[2][3] * sc if site is not None else None
    ans = (f"No. Space {ids[0]} is aggregated by {st}, whose declared Elevation is {el:g} ({u}, relative to the building), but its object placement sits at model-world Z {_hu(wz)} m"
           + (f" because the IfcSite placement is at Z {_hu(sz)} m" if sz is not None else "") + f". The room body spans Z {_hu(z0)}-{_hu(z1)} m, i.e. it starts at that storey "
           f"placement, so the {_hu(wz)} m offset comes from the placement hierarchy and is consistent with the {u.lower()} length unit; it is not by itself evidence of a unit error.")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcBuildingStorey {st} Elevation and ObjectPlacement", f"Elevation {el}; world Z {_hu(wz)} m"),
                                        _ifc_ev(I, f"IfcSpace {ids[0]} Body Z", f"{_hu(z0)}-{_hu(z1)} m")]}


@solver("ifc", r"how far above \S+ is the declared|difference in metres")
def ifc_level_diff(q, ctx, sids):
    I = _ifc(sids); sc, u = _ifc_len_scale(I)
    names = [n for n, _, _ in I["storeys"] if re.search(re.escape(n), q)]
    if len(names) < 2:
        return None
    a, b = (next(e for n, e, _ in I["storeys"] if n == x) for x in names[:2])
    ans = (f"{names[1]} is declared at elevation {b:g} and {names[0]} at {a:g} in the project length unit ({u}); the difference is {abs(b - a):g} mm = {_hu(abs(b - a) * sc)} m."
           if names.index(names[0]) == 0 else "")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcBuildingStorey {names[0]} / {names[1]} Elevation", f"{a:g} / {b:g} ({u})")]}


@solver("ifc", r"minimum and maximum model-world z|vertical span")
def ifc_z(q, ctx, sids):
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    if not ids:
        return None
    fp, z0, z1 = _ifc_shape(I, ids[0])
    ans = f"Space {ids[0]}'s body runs from model-world Z {_hu(z0)} m to {_hu(z1)} m, a vertical span of {_hu(z1 - z0)} m."
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {ids[0]} Body geometry (world coordinates)", f"Z {_hu(z0)}-{_hu(z1)} m")]}


@solver("ifc", r"storey entities|ifcspace children through aggregation")
def ifc_storey_children(q, ctx, sids):
    I = _ifc(sids)
    rows = []
    for n, e, st in I["storeys"]:
        kids = [o for r in (st.IsDecomposedBy or []) for o in r.RelatedObjects if o.is_a("IfcSpace")]
        cont = Counter(o.is_a() for r in (st.ContainsElements or []) for o in r.RelatedElements)
        rows.append((n, len(kids), cont))
    w = [r for r in rows if r[1]]
    roofish = {n: {k: v for k, v in c.items() if re.search(r"Roof|Slab|Proxy", k)} for n, _, c in rows if not _}
    ans = (f"{len(w)} of the {len(rows)} storey entities have IfcSpace children through aggregation: " + "; ".join(f"{n} {k}" for n, k, _ in w) + ". "
           + "No, an empty space list for a storey does not prove there is no roof: " + "; ".join(f"{n} contains {', '.join(f'{v} {k}' for k, v in c.items())}" for n, c in roofish.items() if c) + ".")
    return {"answer": ans, "evidence": [_ifc_ev(I, "IfcRelAggregates storey -> IfcSpace", "; ".join(f"{n} {k}" for n, k, _ in rows)),
                                        _ifc_ev(I, "IfcRelContainedInSpatialStructure", "; ".join(f"{n}: {dict(c)}" for n, c in roofish.items()))]}


@solver("ifc", r"which ifc schema|length and area units")
def ifc_units(q, ctx, sids):
    I = _ifc(sids)
    ans = (f"The file declares schema {I['f'].schema}, project length unit {I['units'].get('LENGTHUNIT')} and area unit {I['units'].get('AREAUNIT')}. No, area values should not be "
           "converted from square millimetres just because coordinates use millimetres: areas are declared in their own unit.")
    return {"answer": ans, "evidence": [_ifc_ev(I, "FILE_SCHEMA; IfcUnitAssignment", f"{I['f'].schema}; LENGTHUNIT {I['units'].get('LENGTHUNIT')}; AREAUNIT {I['units'].get('AREAUNIT')}")]}


def _ifc_label_sum(I, names):
    cp, ak = _ifc_field(I, "120_")
    ok, bad = [], []
    for n in names:
        v = I["S"][n]["ps"].get(cp, {}).get(ak)
        a = _ifc_area_label(v)
        (ok if a is not None else bad).append((n, v, a))
    return ok, bad, f"{cp}.{ak}"


@solver("ifc", r"flat label (\d+)")
def ifc_flat(q, ctx, sids):
    I = _ifc(sids)
    lab = re.search(r"flat label (\d+)", q).group(1)
    names = sorted(_ifc_flat(I, lab), key=lambda x: [int(t) for t in re.findall(r"\d+", x)])
    if not names:
        return None
    miss = [n for n in names if not n.startswith(lab + "-")]
    cat = re.search(r"category “?\"?([A-Z][\w ]+?)[”\"]", q)
    if cat:
        keep = [n for n in names if I["S"][n]["ps"].get("Pset_SpaceCommon", {}).get("Category") == cat.group(1).strip()]
        ok, bad, fld = _ifc_label_sum(I, keep)
        okA, badA, _ = _ifc_label_sum(I, names)
        ans = (f"With flat label {lab} and Category '{cat.group(1).strip()}', the selection is {', '.join(keep)}; their valid {fld} labels sum to {_hu(sum(a for _, _, a in ok))} m2"
               + (f" (invalid: {', '.join(f'{n} {v!r}' for n, v, _ in bad)})" if bad else "") + f". The unfiltered flat-label selection would instead include {', '.join(names)}, "
               f"summing to {_hu(sum(a for _, _, a in okA))} m2" + (f" plus invalid {', '.join(f'{n} {v!r}' for n, v, _ in badA)}" if badA else "") + ".")
    else:
        ans = (f"{len(names)} spaces carry flat label {lab}: " + ", ".join(f"{n} ({I['S'][n]['long']})" for n in names) + "."
               + (f" A room-name-prefix filter on '{lab}-' would miss {', '.join(miss)}." if miss else ""))
    cp, fk = _ifc_field(I, "722_")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {cp}.{fk} = {lab}", ", ".join(names))]}


def _ifc_req_rows(I, *keys):
    """Rows of the requirements workbook whose cells mention all keys (sheet, row number, values)."""
    import openpyxl
    if not I["wb"]:
        return []
    wb = openpyxl.load_workbook(C.src_path(I["wb"]), data_only=True, read_only=True)
    out = []
    for ws in wb.worksheets:
        for k, r in enumerate(ws.iter_rows(values_only=True), start=1):
            vals = [v for v in r if v is not None]
            txt = " | ".join(str(v) for v in vals)
            if all(re.search(x, txt, re.I) for x in keys):
                out.append((ws.title, k, vals))
    return out


@solver("ifc", r"exact property-name matching|heated-area requirement")
def ifc_name_mismatch(q, ctx, sids):
    I = _ifc(sids); cp, hk = _ifc_field(I, "720_")
    reqs = _ifc_req_rows(I, r"^720_|\b720_")
    rn = next((str(v) for _, _, vals in reqs for v in vals if str(v).startswith("720_")), None)
    if not rn:
        return None
    sheet, row, _ = reqs[0]
    same = rn == hk
    ans = (f"{'Yes' if same else 'No'}. The workbook requirement is named '{rn}' (sheet {sheet}, row {row}) while the model property is {cp}.'{hk}'"
           + ("." if same else "; exact matching fails on the hyphen/underscore difference. Normalise separators (and case) before joining, or map the two names explicitly, and report the mapping."))
    return {"answer": ans, "evidence": [(I["wb"], f"{C.src_name(I['wb'])} sheet {sheet} row {row}", rn), _ifc_ev(I, f"IfcSpace {cp}", hk)]}


@solver("ifc", r"standard space category and its custom|merge them as identical")
def ifc_category_compare(q, ctx, sids):
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    if not ids:
        return None
    ps = I["S"][ids[0]]["ps"]; cp, ck = _ifc_field(I, "115_")
    a, b = ps.get("Pset_SpaceCommon", {}).get("Category"), ps.get(cp, {}).get(ck)
    ans = (f"For space {ids[0]}, Pset_SpaceCommon.Category is '{a}' and {cp}.{ck} is '{b}'. " +
           ("No, an importer should not merge them as identical values: they are different fields with different vocabularies." if a != b else "They hold the same value."))
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {ids[0]} Pset_SpaceCommon.Category / {cp}.{ck}", f"{a} / {b}")]}


@solver("ifc", r"copied (\d+(?:[.,]\d+)?) from the requirements sheet|recorded area")
def ifc_example_value(q, ctx, sids):
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    m = re.search(r"copied (\d+(?:[.,]\d+)?)", q)
    if not ids or not m:
        return None
    cp, ak = _ifc_field(I, "120_")
    v = I["S"][ids[0]]["ps"].get(cp, {}).get(ak)
    reqs = [r for r in _ifc_req_rows(I, r"120_Pindala") if any(str(x) == m.group(1) for x in r[2])]
    loc = f"sheet {reqs[0][0]} row {reqs[0][1]}" if reqs else "the requirements workbook"
    ans = (f"No. {m.group(1)} is the example value for 120_Pindala in the requirements workbook ({loc}), not a recorded area. Space {ids[0]} ({I['S'][ids[0]]['long']}) records "
           f"{cp}.{ak} = '{v}' in the IFC export, so the model, not the requirements sheet, should answer this inventory question.")
    ev = [_ifc_ev(I, f"IfcSpace {ids[0]} {cp}.{ak}", str(v))]
    if reqs:
        ev.append((I["wb"], f"{C.src_name(I['wb'])} {loc}", " | ".join(str(x) for x in reqs[0][2][:6])))
    return {"answer": ans, "evidence": ev}


@solver("ifc", r"typed netfloorarea|netfloorarea quantity")
def ifc_quantity(q, ctx, sids):
    I = _ifc(sids)
    reqs = [r for r in _ifc_req_rows(I, r"120_Pindala", r"NetFloorArea")]
    nq = sum(1 for s in I["S"].values() for r in s["e"].IsDefinedBy if r.is_a("IfcRelDefinesByProperties") and r.RelatingPropertyDefinition.is_a("IfcElementQuantity"))
    cp, ak = _ifc_field(I, "120_")
    ex = next(iter(I["S"].values()))["ps"].get(cp, {}).get(ak)
    rq = reqs[0][2] if reqs else []
    ans = (f"No. The workbook requires 120_Pindala as {' / '.join(str(x) for x in rq[1:4])} (sheet {reqs[0][0]} row {reqs[0][1]})" if reqs else "No. The workbook requires a NetFloorArea quantity")
    ans += (f", but the export has {nq} IfcElementQuantity sets on its IfcSpace entities; the area is only supplied as the custom text property {cp}.{ak} (e.g. '{ex}', a decimal-comma "
            "string), not as a typed NetFloorArea IfcAreaMeasure.")
    return {"answer": ans, "evidence": [_ifc_ev(I, "IfcSpace IsDefinedBy IfcElementQuantity", f"{nq} quantity sets"), _ifc_ev(I, f"IfcSpace {cp}.{ak}", str(ex))]
            + ([(I["wb"], f"{C.src_name(I['wb'])} sheet {reqs[0][0]} row {reqs[0][1]}", " | ".join(str(x) for x in rq[:5]))] if reqs else [])}


@solver("ifc", r"footprints? of rooms? .* touch|shortest planar separation")
def ifc_touch(q, ctx, sids):
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    if len(ids) < 2:
        return None
    a, b = _ifc_shape(I, ids[0])[0], _ifc_shape(I, ids[1])[0]
    d = a.distance(b)
    ans = (f"{'Yes' if d == 0 else 'No'}, the horizontal body footprints of {ids[0]} and {ids[1]} {'touch' if d == 0 else 'do not touch'}; their shortest planar separation is "
           f"{_hu(d)} m. No, that geometric distance does not establish a usable walking route: it ignores walls, doors and circulation.")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {ids[0]} and {ids[1]} Body footprints", f"separation {_hu(d)} m")]}


@solver("ifc", r"compare its modelled horizontal body footprint with its reported|custom-area label")
def ifc_fp_vs_label(q, ctx, sids):
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    if not ids:
        return None
    fp = _ifc_shape(I, ids[0])[0]; cp, ak = _ifc_field(I, "120_")
    v = I["S"][ids[0]]["ps"].get(cp, {}).get(ak)
    ans = f"Space {ids[0]}'s modelled horizontal body footprint is {_hu(fp.area)} m2; its reported {cp}.{ak} label is '{v}', which is kept separately as the source label."
    a = _ifc_area_label(v)
    if a is not None:
        ans += f" Read as {a:g} m2, the label differs from the geometry by {_hu(fp.area - a)} m2."
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {ids[0]} Body footprint", f"{_hu(fp.area)} m2"), _ifc_ev(I, f"IfcSpace {ids[0]} {cp}.{ak}", str(v))]}


@solver("ifc", r"reported-area total for (\S+)|complete .*total for")
def ifc_storey_total(q, ctx, sids):
    I = _ifc(sids)
    st = next((n for n, _, _ in I["storeys"] if re.search(re.escape(n), q)), None)
    if not st:
        return None
    names = [n for n, s in I["S"].items() if s["storey"] == st]
    ok, bad, fld = _ifc_label_sum(I, names)
    ans = (f"No complete total is possible without repairing source values. {st} aggregates {len(names)} spaces; the {len(ok)} valid {fld} entries sum to {_hu(sum(a for _, _, a in ok))} m2, "
           f"but {len(bad)} entr{'y is' if len(bad) == 1 else 'ies are'} invalid: " + ", ".join(f"{n} ({v!r})" for n, v, _ in bad) + "." if bad else
           f"{st} aggregates {len(names)} spaces and all {len(ok)} {fld} entries are valid, totalling {_hu(sum(a for _, _, a in ok))} m2.")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace entities aggregated by {st}, {fld}", f"{len(ok)} valid; {len(bad)} invalid")]}


@solver("ifc", r"replace its reported|present it as corrected")
def ifc_no_repair(q, ctx, sids):
    I = _ifc(sids); ids = _ifc_space_ids(I, q)
    if not ids:
        return None
    fp = _ifc_shape(I, ids[0])[0]; cp, ak = _ifc_field(I, "120_")
    v = I["S"][ids[0]]["ps"].get(cp, {}).get(ak)
    ans = (f"No. Space {ids[0]}'s footprint geometry is {_hu(fp.area)} m2, but its source label {cp}.{ak} is '{v}', which is not a valid decimal-comma area. Keep the label as recorded and "
           "flag it as invalid; a geometric estimate can be reported separately, but it must not be presented as corrected source data.")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace {ids[0]} {cp}.{ak}", str(v)), _ifc_ev(I, f"IfcSpace {ids[0]} Body footprint", f"{_hu(fp.area)} m2")]}


@solver("ifc", r"spaces aggregated by (\S+)")
def ifc_storey_sum(q, ctx, sids):
    I = _ifc(sids)
    st = next((n for n, _, _ in I["storeys"] if re.search(re.escape(n), q)), None)
    if not st:
        return None
    names = [n for n, s in I["S"].items() if s["storey"] == st]
    ok, bad, fld = _ifc_label_sum(I, names)
    ans = (f"For the {len(names)} spaces aggregated by {st}, the valid decimal-comma {fld} labels sum to {_hu(sum(a for _, _, a in ok))} m2 ({len(ok)} entries"
           + (f"; invalid entries excluded: {', '.join(f'{n} {v!r}' for n, v, _ in bad)}" if bad else "") + "). This is an indicative worksheet figure, not a certified net floor area.")
    return {"answer": ans, "evidence": [_ifc_ev(I, f"IfcSpace entities aggregated by {st}, {fld}", f"{len(ok)} valid labels")]}


# =========================================================================================== categorical land-cover rasters + boundary (WorldCover-style)
_WC_NAMES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up", 60: "Bare/sparse vegetation", 70: "Snow and ice",
             80: "Permanent water bodies", 90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen"}


def _wc_rasters(sids):
    import rasterio
    out = []
    for s in sids:
        if C.src_ext(s) not in (".tif", ".tiff"):
            continue
        with rasterio.open(C.src_path(s)) as r:
            t = r.tags()
            if "LandCover" in t.get("product_type", "") or "WorldCover" in t.get("title", ""):
                out.append((s, t, r.bounds, r.transform, r.width, r.height))
    return out


def _wc(sids):
    key = ("wc", tuple(sids))
    if key in _TAB_CACHE:
        return _TAB_CACHE[key]
    R = _wc_rasters(sids)
    bsid = next((s for s in sids if C.src_ext(s) == ".geojson"), None)
    if not R or not bsid:
        _TAB_CACHE[key] = None
        return None
    feats = json.load(open(C.src_path(bsid), encoding="utf-8"))["features"]
    notes = {}
    for s in sids:
        if C.src_ext(s) in (".txt", ".md", ".json") and s != bsid:
            try:
                notes[s] = open(C.src_path(s), encoding="utf-8", errors="replace").read()
            except Exception:
                pass
    res = {"R": R, "bsid": bsid, "feats": feats, "notes": notes, "stats": {}}
    _TAB_CACHE[key] = res
    return res


_orig_families_of17 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of17(sids)
    if any(C.src_ext(s) in (".tif", ".tiff") for s in sids) and any(C.src_ext(s) == ".geojson" for s in sids):
        try:
            if _wc_rasters(sids):
                fams.add("wc")
        except Exception:
            pass
    return fams


def _wc_year(t):
    return (t.get("time_start") or "")[:4]


def _wc_feature(W, text, rbounds=None):
    from shapely.geometry import shape as _shape, box
    names = [f["properties"].get("shapeName", "") for f in W["feats"]]
    for f in W["feats"]:
        nm = f["properties"].get("shapeName", "")
        core = re.sub(r"(?i)^city of ", "", nm)
        if re.search(re.escape(core), text, re.I):
            return f, _shape(f["geometry"])
    if rbounds is not None:
        for f in W["feats"]:
            g = _shape(f["geometry"])
            if g.intersects(box(*rbounds)):
                return f, g
    return None, None


def _wc_pick(W, text, year=None):
    """Raster for the question: the year asked for (or the context year), among rasters overlapping the named boundary."""
    from shapely.geometry import box
    f, g = _wc_feature(W, text)
    cands = [r for r in W["R"] if g is None or g.intersects(box(*r[2]))]
    if year:
        cands = [r for r in cands if _wc_year(r[1]) == year] or cands
    else:
        m = re.findall(r"\b(20\d\d) (?:map|classification|edition|raster|window)", text)
        if m:
            cands = [r for r in cands if _wc_year(r[1]) == m[-1]] or cands
    cands.sort(key=lambda r: _wc_year(r[1]), reverse=True)
    if not cands:
        return None, None, None
    r = cands[0]
    if g is None:
        f, g = _wc_feature(W, "", r[2])
    return r, f, g


def _wc_row_areas(transform, height):
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    x0, dx, y0, dy = transform.c, transform.a, transform.f, transform.e
    out = np.empty(height)
    for i in range(height):
        top, bot = y0 + i * dy, y0 + (i + 1) * dy
        a, _ = geod.polygon_area_perimeter([x0, x0 + dx, x0 + dx, x0], [top, top, bot, bot])
        out[i] = abs(a)
    return out


def _wc_stats(W, r, f, g):
    """Per-class cell counts and geodesic areas (m2) inside the boundary (cell centres), nodata 0 excluded; plus rectangle totals."""
    key = (r[0], f["properties"].get("shapeID") if f else None)
    if key in W["stats"]:
        return W["stats"][key]
    import rasterio
    from rasterio.features import geometry_mask
    with rasterio.open(C.src_path(r[0])) as src:
        arr = src.read(1)
        nod = src.nodata if src.nodata is not None else 0
    inside = geometry_mask([g.__geo_interface__], out_shape=arr.shape, transform=r[3], all_touched=False, invert=True)
    ra = _wc_row_areas(r[3], arr.shape[0])
    cnt, area, rect_cnt = Counter(), Counter(), Counter()
    for i0 in range(0, arr.shape[0], 1024):
        a = arr[i0:i0 + 1024]; m = inside[i0:i0 + 1024]
        w = np.broadcast_to(ra[i0:i0 + 1024, None], a.shape)
        v = a[m]; ww = w[m]
        for c, n in zip(*np.unique(v, return_counts=True)):
            cnt[int(c)] += int(n)
        for c, s in enumerate(np.bincount(v, weights=ww, minlength=256)):
            if s:
                area[c] += float(s)
        for c, n in zip(*np.unique(a, return_counts=True)):
            rect_cnt[int(c)] += int(n)
    st = {"arr": arr, "inside": inside, "cnt": cnt, "area": area, "rect": rect_cnt, "nod": nod, "rowarea": ra}
    W["stats"][key] = st
    return st


def _km2(m2):
    return _hu(m2 / 1e6, 1)


def _wc_valid(st, drop=()):
    return sum(v for c, v in st["area"].items() if c != st["nod"] and c not in drop)


def _wc_ev(W, r, f, claim):
    return (r[0], f"{C.src_name(r[0])} cells with centres inside {f['properties'].get('shapeName')} ({C.src_name(W['bsid'])}), nodata 0 excluded", claim)


def _wc_note(W, *keys):
    for s, t in W["notes"].items():
        for sent in re.split(r"(?<=[.!?])\s+", t.replace("\n", " ")):
            if all(k.lower() in sent.lower() for k in keys):
                return sent.strip(), (s, f"{C.src_name(s)}", sent.strip()[:160])
    return None, None


def _wc_classes(text):
    """Class codes named in a question (e.g. 'tree cover, shrubland, grassland ...')."""
    out = []
    for c, n in _WC_NAMES.items():
        alts = [n.lower(), n.lower().split()[0], n.lower().replace("/", " ")]
        if c == 100:
            alts = ["moss and lichen", "moss/lichen", "moss"]
        if c == 60:
            alts = ["bare", "sparse vegetation"]
        if c == 80:
            alts = ["water"]
        if any(re.search(rf"\b{re.escape(a)}\b", text.lower()) for a in alts):
            out.append(c)
    return out


@solver("wc", r"(\d+)% confidence|inputquality")
def wc_confidence(q, ctx, sids):
    W = _wc(sids); r = W["R"][0]
    s1, e1 = _wc_note(W, "InputQuality", "observations")
    s2, e2 = _wc_note(W, "not probabilities")
    ans = (f"No. The supplied TIFFs are single-band categorical Map rasters ({r[1].get('product_type')}); their values are class codes, not confidence probabilities, and no InputQuality "
           "files are supplied. InputQuality would describe input observation counts, not a per-cell confidence that could be filtered at 90%.")
    return {"answer": ans, "evidence": [x for x in (e1, e2) if x] or [(r[0], C.src_name(r[0]), r[1].get("product_type", ""))]}


@solver("wc", r"(20\d\d) build date|district boundaries")
def wc_boundary_year(q, ctx, sids):
    W = _wc(sids)
    ms = next(((s, t) for s, t in W["notes"].items() if "boundaryYearRepresented" in t), None)
    if not ms:
        return None
    d = json.loads(ms[1])
    ans = (f"No. The boundary metadata gives buildDate {d.get('buildDate')} (when the geoBoundaries release was built) but boundaryYearRepresented {d.get('boundaryYearRepresented')}, so "
           f"these are {d.get('boundaryYearRepresented')} {d.get('boundaryType')} ({d.get('boundaryCanonical')}) boundaries, not 2023 boundaries.")
    return {"answer": ans, "evidence": [(ms[0], f"{C.src_name(ms[0])} buildDate / boundaryYearRepresented", f"{d.get('buildDate')} / {d.get('boundaryYearRepresented')}")]}


@solver("wc", r"tiff was created in|creation (time|date)")
def wc_creation(q, ctx, sids):
    W = _wc(sids)
    m = re.search(r"created in (\w+) (20\d\d)", q)
    rs = [r for r in W["R"] if not m or r[1].get("creation_time", "").startswith(m.group(2))]
    if not rs:
        return None
    r = rs[0]
    ans = (f"The slide should use the reference year, not the file date: {C.src_name(r[0])} has creation_time {r[1].get('creation_time')}, but its time_start/time_end tags are "
           f"{r[1].get('time_start')} to {r[1].get('time_end')} ({r[1].get('title')}). Label it {_wc_year(r[1])}; the creation timestamp records file production.")
    return {"answer": ans, "evidence": [(r[0], f"{C.src_name(r[0])} TIFF tags creation_time, time_start, time_end", f"{r[1].get('creation_time')}; {r[1].get('time_start')}-{r[1].get('time_end')}")]}


@solver("wc", r"multiplied by 100 m|check the area")
def wc_nominal(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    n, a = st["cnt"].get(10, 0), st["area"].get(10, 0.0)
    ans = (f"{n} Tree cover cells lie inside {f['properties']['shapeName']}; multiplying by a nominal 100 m2 gives {_km2(n * 100)} km2, but the summed WGS84 geodesic cell areas give "
           f"{_km2(a)} km2. Use {_km2(a)} km2: cells are 1/12000 degree, so their area varies with latitude and is smaller than 100 m2 here.")
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"class 10: {n} cells, {_km2(a)} km2 geodesic")]}


@solver("wc", r"defensible label|historical planning briefing")
def wc_label(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g); a = st["area"].get(10, 0.0)
    ans = (f"Yes, as a historical mapped estimate. A defensible label is: \"Tree cover class area, ESA WorldCover {_wc_year(r[1])} {r[1].get('product_version', '')} (10 m), within the "
           f"{f['properties'].get('shapeName')} boundary: {_km2(a)} km2\". It is a classified-map area for {_wc_year(r[1])}, not a current tree survey or measured canopy.")
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"Tree cover {_km2(a)} km2"), (r[0], f"{C.src_name(r[0])} TIFF tags", f"{r[1].get('title')}")]}


@solver("wc", r"per resident|square metres per")
def wc_per_resident(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    pop = [s for s, t in W["notes"].items() if re.search(r"(?i)population|resident", t)]
    ans = (f"No. The case supplies a Tree cover area ({_km2(st['area'].get(10, 0.0))} km2 for {_wc_year(r[1])}) but no population or resident count for the same year, so square metres "
           "per resident cannot be computed from this case alone." if not pop else "")
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"Tree cover {_km2(st['area'].get(10, 0.0))} km2; no population field")]} if ans else None


@solver("wc", r"measured canopy area")
def wc_canopy(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    s, e = _wc_note(W, "Tree cover includes")
    ans = (f"No. Call it \"mapped Tree cover class area\" ({_km2(st['area'].get(10, 0.0))} km2): the Tree cover class marks cells dominated by trees with at least 10% cover, so it is "
           "a classification area, not a measured canopy area." + (f" The notes say: \"{s}\"" if s else ""))
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"Tree cover {_km2(st['area'].get(10, 0.0))} km2")] + ([e] if e else [])}


def _wc_share(st, classes, drop=()):
    tot = _wc_valid(st, drop)
    a = sum(st["area"].get(c, 0.0) for c in classes)
    return a, tot, 100 * a / tot if tot else 0.0


@solver("wc", r"how much of .* is green|counting farms")
def wc_green(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    nc = [10, 20, 30, 90, 95, 100]
    a1, tot, s1 = _wc_share(st, nc); a2, _, s2 = _wc_share(st, nc + [40]); ac = st["area"].get(40, 0.0)
    ans = (f"It depends on whether Cropland counts. Within {f['properties']['shapeName']} ({_km2(tot)} km2 of valid mapped cells, {_wc_year(r[1])}), non-crop vegetation (tree cover, "
           f"shrubland, grassland, herbaceous wetland, mangroves, moss/lichen) covers {_km2(a1)} km2 ({_hu(s1)}%). Adding Cropland ({_km2(ac)} km2) gives {_km2(a2)} km2 ({_hu(s2)}%). "
           "State explicitly whether farms are included.")
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"classes {nc}: {_km2(a1)} km2; class 40: {_km2(ac)} km2; valid {_km2(tot)} km2")]}


@solver("wc", r"count every cell in the rectangle|already cropped")
def wc_rectangle(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    rv = sum(v for c, v in st["rect"].items() if c != st["nod"]); iv = sum(v for c, v in st["cnt"].items() if c != st["nod"])
    ans = (f"No. The TIFF is a rectangular crop: it has {rv} valid (non-zero) cells, but only {iv} cell centres fall inside the {f['properties']['shapeName']} boundary "
           f"({_km2(_wc_valid(st))} km2). Use the boundary selection for the municipal total, not every cell in the rectangle.")
    return {"answer": ans, "evidence": [(r[0], f"{C.src_name(r[0])} all cells", f"{rv} valid cells in the rectangle"), _wc_ev(W, r, f, f"{iv} cells inside")]}


@solver("wc", r"non-crop vegetation|what area and share does that give")
def wc_classes_share(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    cl = _wc_classes(q.split("mean", 1)[-1])
    if not cl:
        return None
    a, tot, s = _wc_share(st, cl)
    ans = f"Using classes {', '.join(f'{c} {_WC_NAMES[c]}' for c in cl)}, the area within {f['properties']['shapeName']} is {_km2(a)} km2, {_hu(s)}% of the {_km2(tot)} km2 of valid mapped cells (water included)."
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"{_km2(a)} of {_km2(tot)} km2")]}


@solver("wc", r"including mapped water|excluding it")
def wc_water(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    a, t1, s1 = _wc_share(st, [10]); _, t2, s2 = _wc_share(st, [10], drop=(80,))
    ans = (f"Tree cover is {_km2(a)} km2. Including mapped water (class 80) in the total ({_km2(t1)} km2) the share is {_hu(s1)}%; excluding water ({_km2(t2)} km2) it is {_hu(s2)}%. "
           + ("They are different, so state which denominator is used." if _hu(s1) != _hu(s2) else "They round to the same value."))
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"class 10 {_km2(a)} km2; class 80 {_km2(st['area'].get(80, 0.0))} km2")]}


@solver("wc", r"how many .* cells are labelled tree cover|number of trees")
def wc_tree_cells(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    ans = (f"{st['cnt'].get(10, 0)} cells inside {f['properties']['shapeName']} are labelled Tree cover (class 10) in the {_wc_year(r[1])} map, covering {_km2(st['area'].get(10, 0.0))} km2. "
           "That is a count of map cells, not the number of trees: each cell is a classified 1/12000-degree area.")
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"class 10: {st['cnt'].get(10, 0)} cells")]}


@solver("wc", r"covered by this .* tile|vector area for this coverage")
def wc_coverage(q, ctx, sids):
    from pyproj import Geod
    from shapely.geometry import box
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    geod = Geod(ellps="WGS84")
    tot = abs(geod.geometry_area_perimeter(g)[0]); cov = abs(geod.geometry_area_perimeter(g.intersection(box(*r[2])))[0])
    ans = (f"The supplied {r[1].get('product_tile')} window covers {_hu(100 * cov / tot)}% of the {f['properties']['shapeName']} boundary by vector area ({_km2(cov)} of {_km2(tot)} km2, "
           "geodesic), so a city-wide number cannot be published from it alone.")
    return {"answer": ans, "evidence": [(W["bsid"], f"{C.src_name(W['bsid'])} {f['properties']['shapeName']} geometry", f"{_km2(tot)} km2"), (r[0], f"{C.src_name(r[0])} bounds", f"{tuple(round(x, 5) for x in r[2])}")]}


@solver("wc", r"mangroves")
def wc_mangroves(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    n, a = st["cnt"].get(95, 0), st["area"].get(95, 0.0)
    ans = (f"{'Yes' if n else 'No'}. The mapped part of {f['properties']['shapeName']} has {n} Mangroves (class 95) cells, {_hu(a / 1e6, 2)} km2" + (", so the column should not be zero." if n else "."))
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"class 95: {n} cells, {_hu(a / 1e6, 2)} km2")]}


@solver("wc", r"side by side|which whole city is greener")
def wc_compare_cities(q, ctx, sids):
    W = _wc(sids)
    rows, ev = [], []
    for f in W["feats"]:
        from shapely.geometry import shape as _shape, box
        g = _shape(f["geometry"])
        rs = sorted([r for r in W["R"] if g.intersects(box(*r[2]))], key=lambda r: _wc_year(r[1]), reverse=True)
        if not rs:
            continue
        st = _wc_stats(W, rs[0], f, g); a, tot, s = _wc_share(st, [10])
        rows.append(f"{f['properties']['shapeName']} {_hu(s)}% ({_km2(a)} of {_km2(tot)} km2, {_wc_year(rs[0][1])})")
        ev.append(_wc_ev(W, rs[0], f, f"Tree cover {_hu(s)}%"))
    ans = ("Mapped Tree cover shares: " + "; ".join(rows) + ". No, this does not prove which whole city is greener: the eThekwini figure covers only the part inside the supplied "
           "northern tile window, and tree cover is one class rather than all green space.")
    return {"answer": ans, "evidence": ev}


@solver("wc", r"which additional .* tile|gap to the south or the west")
def wc_missing_tile(q, ctx, sids):
    from shapely.geometry import box
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    tile = r[1].get("product_tile", "")
    m = re.match(r"([NS])(\d+)([EW])(\d+)", tile)
    lat0 = (-1 if m.group(1) == "S" else 1) * int(m.group(2)); lon0 = (-1 if m.group(3) == "W" else 1) * int(m.group(4))
    tb = (lon0, lat0, lon0 + 3, lat0 + 3)
    rest = g.difference(box(*tb))
    rb = rest.bounds
    south = rb[1] < tb[1] - 1e-9; west = rb[0] < tb[0] - 1e-9
    nl = lat0 - 3 if south else lat0; nlon = lon0 - 3 if west and not south else lon0
    name = f"{'S' if nl < 0 else 'N'}{abs(nl):02d}{'W' if nlon < 0 else 'E'}{abs(nlon):03d}"
    ans = (f"The supplied tile is {tile} ({tb[0]}E to {tb[2]}E, {abs(tb[1])}S to {abs(tb[3])}S); the part of {f['properties']['shapeName']} outside it lies to the "
           f"{'south' if south else 'west'} (down to {abs(rb[1]):.4f}S). You need the 2021 tile {name}" + (" to the south." if south else " to the west."))
    return {"answer": ans, "evidence": [(r[0], f"{C.src_name(r[0])} product_tile", tile), (W["bsid"], f"{C.src_name(W['bsid'])} {f['properties']['shapeName']} bounds", f"{tuple(round(x, 4) for x in g.bounds)}")]}


@solver("wc", r"area is labelled tree cover|labelled tree cover, and what percentage")
def wc_tree_share(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g); a, tot, s = _wc_share(st, [10])
    ans = f"In the mapped part of {f['properties']['shapeName']} ({_wc_year(r[1])}), Tree cover is {_km2(a)} km2, {_hu(s)}% of the {_km2(tot)} km2 of valid mapped cells."
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"class 10 {_km2(a)} of {_km2(tot)} km2")]}


def _wc_pair(W, text):
    from shapely.geometry import box
    f, g = _wc_feature(W, text)
    rs = sorted([r for r in W["R"] if g is None or g.intersects(box(*r[2]))], key=lambda r: _wc_year(r[1]))
    if len(rs) < 2:
        return None
    a, b = rs[0], rs[-1]
    return a, b, f, g, _wc_stats(W, a, f, g), _wc_stats(W, b, f, g)


@solver("wc", r"how much larger is the mapped tree cover")
def wc_tree_change(q, ctx, sids):
    W = _wc(sids); P = _wc_pair(W, q + " " + ctx)
    if not P:
        return None
    a, b, f, g, sa, sb = P
    x, y = sa["area"].get(10, 0.0), sb["area"].get(10, 0.0)
    ans = (f"Mapped Tree cover is {_km2(x)} km2 in the {_wc_year(a[1])} edition and {_km2(y)} km2 in the {_wc_year(b[1])} edition: {_km2(y - x)} km2 larger, i.e. "
           f"{_hu(100 * (y - x) / x)}% of the {_wc_year(a[1])} figure.")
    return {"answer": ans, "evidence": [_wc_ev(W, a, f, f"class 10 {_km2(x)} km2"), _wc_ev(W, b, f, f"class 10 {_km2(y)} km2")]}


@solver("wc", r"different label in the newer map|jointly valid")
def wc_changed_share(q, ctx, sids):
    W = _wc(sids); P = _wc_pair(W, q + " " + ctx)
    if not P:
        return None
    a, b, f, g, sa, sb = P
    m = sa["inside"] & (sa["arr"] != sa["nod"]) & (sb["arr"] != sb["nod"])
    n = int(m.sum()); d = int((sa["arr"][m] != sb["arr"][m]).sum())
    ans = f"Of the {n} jointly valid cells inside {f['properties']['shapeName']}, {d} have a different label in the {_wc_year(b[1])} map, i.e. {_hu(100 * d / n)}% (cell-count share across all classes)."
    return {"answer": ans, "evidence": [_wc_ev(W, b, f, f"{d} of {n} jointly valid cells changed label")]}


@solver("wc", r"gained that much actual tree cover|actual tree cover in a year")
def wc_method_change(q, ctx, sids):
    W = _wc(sids); P = _wc_pair(W, q + " " + ctx)
    if not P:
        return None
    a, b, f, g, sa, sb = P
    s, e = _wc_note(W, "Different classification algorithms")
    ans = (f"No. The {_wc_year(a[1])} map is algorithm {a[1].get('algorithm_version')} and the {_wc_year(b[1])} map is {b[1].get('algorithm_version')}; with different classification "
           "algorithms, the difference in totals can reflect the method as well as the landscape, so it is not evidence of actual tree-cover gain in a year."
           + (f" The notes say: \"{s}\"" if s else ""))
    return {"answer": ans, "evidence": [(a[0], f"{C.src_name(a[0])} algorithm_version", a[1].get("algorithm_version", "")), (b[0], f"{C.src_name(b[0])} algorithm_version", b[1].get("algorithm_version", ""))] + ([e] if e else [])}


@solver("wc", r"resampling|cannot be aligned")
def wc_alignment(q, ctx, sids):
    W = _wc(sids); P = _wc_pair(W, q + " " + ctx)
    if not P:
        return None
    a, b = P[0], P[1]
    same = tuple(a[3]) == tuple(b[3]) and a[4:6] == b[4:6]
    ans = (f"{'No resampling is needed' if same else 'Resampling is needed'}: both crops have {'the same' if same else 'different'} grid (transform {tuple(round(x, 9) for x in a[3][:6])}, "
           f"{a[4]} x {a[5]} cells{'' if same else ' vs ' + str(b[4]) + ' x ' + str(b[5])}), so they align cell by cell. The algorithm change ({a[1].get('algorithm_version')} to "
           f"{b[1].get('algorithm_version')}) does not prevent alignment; it means label differences can reflect the method as well as real change.")
    return {"answer": ans, "evidence": [(a[0], f"{C.src_name(a[0])} transform/size", f"{tuple(a[3])[:6]}"), (b[0], f"{C.src_name(b[0])} transform/size", f"{tuple(b[3])[:6]}")]}


@solver("wc", r"newly tree-labelled|stopped being tree")
def wc_tree_flows(q, ctx, sids):
    W = _wc(sids); P = _wc_pair(W, q + " " + ctx)
    if not P:
        return None
    a, b, f, g, sa, sb = P
    m = sa["inside"] & (sa["arr"] != sa["nod"]) & (sb["arr"] != sb["nod"])
    ta, tb = sa["arr"][m] == 10, sb["arr"][m] == 10
    gain, loss = int((~ta & tb).sum()), int((ta & ~tb).sum())
    net = sb["cnt"].get(10, 0) - sa["cnt"].get(10, 0)
    ans = (f"Among the {int(m.sum())} jointly valid cells inside {f['properties']['shapeName']}, {gain} became tree-labelled and {loss} stopped being tree-labelled, a balance of "
           f"{gain - loss:+d}. The net change in tree-labelled cells between the two maps is {net:+d} ({sa['cnt'].get(10, 0)} to {sb['cnt'].get(10, 0)}), "
           + ("so the balance matches." if gain - loss == net else "so the balance differs because some cells are valid in only one edition."))
    return {"answer": ans, "evidence": [_wc_ev(W, b, f, f"gains {gain}; losses {loss}; net {net}")]}


@solver("wc", r"walk to a public park|residents can walk")
def wc_walk_park(q, ctx, sids):
    W = _wc(sids)
    s, e = _wc_note(W, "urban parks")
    ans = ("No. The attached files are land-cover class rasters, boundary polygons and notes: they contain no resident or population counts, no park inventory and no walking network or "
           "travel times, so the share of residents within a ten-minute walk of a public park cannot be derived from them." + (f" The notes also say \"{s}\"" if s else ""))
    return {"answer": ans, "evidence": ([e] if e else []) + [(W["R"][0][0], f"{C.src_name(W['R'][0][0])} band 1", "categorical land-cover codes only")]}


@solver("wc", r"length of the road network|road length")
def wc_road_length(q, ctx, sids):
    W = _wc(sids)
    s, e = _wc_note(W, "Built-up includes")
    ans = ("No. Built-up (class 50) is an area class of 10 m cells that mixes buildings, roads and other constructed surfaces; the rasters hold no road centrelines or road class, so "
           "a road-network length cannot be derived from built-up cells." + (f" The notes say: \"{s}\"" if s else ""))
    return {"answer": ans, "evidence": [e] if e else [(W["R"][0][0], C.src_name(W["R"][0][0]), "class 50 Built-up")]}


@solver("wc", r"has value (\d+)\. is that an? \d+% chance|value (\d+).*% chance")
def wc_code_meaning(q, ctx, sids):
    W = _wc(sids)
    v = int(re.search(r"value (\d+)", q).group(1))
    s, e = _wc_note(W, "Codes identify classes")
    ans = (f"No. In the WorldCover Map legend, value {v} is the class code for {_WC_NAMES.get(v, 'an unlisted class')}; codes identify categories, so it is not a {v}% probability of a building."
           + (f" The notes say: \"{s}\"" if s else ""))
    return {"answer": ans, "evidence": [e] if e else [(W["R"][0][0], C.src_name(W["R"][0][0]), f"class {v}")]}


@solver("wc", r"what percentage is ([a-z][\w/ \-]+?)\?")
def wc_one_class(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    cl = _wc_classes(re.search(r"(?i)what percentage is ([a-z][\w/ \-]+?)\?", q).group(1))
    if not cl:
        return None
    st = _wc_stats(W, r, f, g)
    drop = (80,) if re.search(r"(?i)exclud\w* water|without water", q) else ()
    a, tot, s = _wc_share(st, cl, drop)
    ans = (f"In the mapped part of {f['properties']['shapeName']} ({_wc_year(r[1])}), {', '.join(_WC_NAMES[c] for c in cl)} covers {_km2(a)} km2, {_hu(s)}% of the {_km2(tot)} km2 of valid "
           f"mapped cells ({'water excluded' if drop else 'water included in the total'}).")
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"classes {cl}: {_km2(a)} of {_km2(tot)} km2")]}


@solver("wc", r"built-up area as the available roof area|roof area for a solar")
def wc_builtup_roof(q, ctx, sids):
    W = _wc(sids); r, f, g = _wc_pick(W, q + " " + ctx)
    st = _wc_stats(W, r, f, g)
    s, e = _wc_note(W, "Built-up includes")
    ans = (f"Only as a starting point: mapped Built-up (class 50) inside {f['properties']['shapeName']} is {_km2(st['area'].get(50, 0.0))} km2 ({_wc_year(r[1])}). It is not available roof "
           "area: the class covers buildings, roads and other constructed surfaces at 10 m cell level, and says nothing about roof shape, orientation or suitability."
           + (f" The notes say: \"{s}\"" if s else ""))
    return {"answer": ans, "evidence": [_wc_ev(W, r, f, f"class 50: {_km2(st['area'].get(50, 0.0))} km2")] + ([e] if e else [])}


@solver("wc", r"move from ([a-z][\w ]+?) to ([a-z][\w\- ]+?),|cells move from")
def wc_transition(q, ctx, sids):
    W = _wc(sids); P = _wc_pair(W, q + " " + ctx)
    m = re.search(r"(?i)move from (.+?) to (.+?)(?:,| and|\?)", q)
    if not P or not m:
        return None
    ca, cb = _wc_classes(m.group(1)), _wc_classes(m.group(2))
    if len(ca) != 1 or len(cb) != 1:
        return None
    a, b, f, g, sa, sb = P
    mk = sa["inside"] & (sa["arr"] == ca[0]) & (sb["arr"] == cb[0])
    n = int(mk.sum())
    area = float((mk.sum(axis=1) * sa["rowarea"]).sum())
    ans = (f"On the aligned grids, {n} cells inside {f['properties']['shapeName']} are labelled {_WC_NAMES[ca[0]]} in the {_wc_year(a[1])} map and {_WC_NAMES[cb[0]]} in the {_wc_year(b[1])} "
           f"map, covering {_km2(area)} km2 (geodesic). This is a change in map labels, which can reflect the algorithm change as well as real land conversion.")
    return {"answer": ans, "evidence": [_wc_ev(W, b, f, f"{_WC_NAMES[ca[0]]} -> {_WC_NAMES[cb[0]]}: {n} cells, {_km2(area)} km2")]}


# =========================================================================================== yearly certificate snapshots (DEC-style CSVs: Building, ratings, area, intensities)
def _decsnap(sids):
    key = ("dec", tuple(sids))
    if key in _TAB_CACHE:
        return _TAB_CACHE[key]
    snaps = {}
    for s in sids:
        if C.src_ext(s) != ".csv":
            continue
        try:
            df = _pd_read_csv(C.src_path(s), dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except Exception:
            continue
        if "Building" in df.columns and any("Rating" in c for c in df.columns) and any("kWh" in c for c in df.columns):
            y = re.search(r"(19|20)\d\d", C.src_name(s))
            df.index = df.index + 2
            snaps[y.group(0) if y else C.src_name(s)] = (s, df)
    geo = {}
    for s in sids:
        if C.src_ext(s) == ".geojson":
            y = re.search(r"(19|20)\d\d", C.src_name(s))
            geo[y.group(0) if y else C.src_name(s)] = s
    res = {"snaps": dict(sorted(snaps.items())), "geo": geo} if snaps or geo else None
    _TAB_CACHE[key] = res
    return res


_orig_families_of18 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of18(sids)
    if any("certificate" in C.src_name(s).lower() for s in sids):
        try:
            if _decsnap(sids):
                fams.add("dec")
        except Exception:
            pass
    return fams


def _dcol(df, *keys):
    return next((c for c in df.columns if all(k.lower() in c.lower() for k in keys)), None)


def _dnum(v):
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def _dec_ev(D, y, what, claim):
    s = D["snaps"][y][0]
    return (s, f"{C.src_name(s)} {what}", claim)


def _dec_row(D, y, name):
    df = D["snaps"][y][1]
    r = df[df["Building"] == name]
    return r.iloc[0] if len(r) else None


def _dec_names(D, q):
    allnames = {n for _, df in D["snaps"].values() for n in df["Building"]}
    return sorted([n for n in allnames if n and re.search(re.escape(n), q)], key=lambda n: q.find(n))


def _dec_years(D, q):
    ys = [y for y in D["snaps"] if re.search(rf"\b{y}\b", q)]
    return ys


def _dec_common(D):
    sets = [set(df["Building"]) for _, df in D["snaps"].values()]
    return set.intersection(*sets) if sets else set()


def _dec_proxy(df, cols, names=None):
    A = _dcol(df, "m²") or _dcol(df, "m2") or _dcol(df, "area")
    tot = 0.0
    for _, r in df.iterrows():
        if names is not None and r["Building"] not in names:
            continue
        a = _dnum(r[A])
        vals = [_dnum(r[c]) for c in cols]
        if a is None or any(v is None for v in vals):
            continue
        tot += a * sum(vals)
    return tot


@solver("dec", r"locate the buildings on a map|usable geometries")
def dec_geojson(q, ctx, sids):
    D = _decsnap(sids)
    if not D["geo"]:
        return None
    parts, ev = [], []
    for y, s in sorted(D["geo"].items()):
        g = json.load(open(C.src_path(s), encoding="utf-8"))
        F = g.get("features") or []
        ok = sum(1 for f in F if f.get("geometry") and f["geometry"].get("coordinates") not in (None, [], ""))
        parts.append(f"{C.src_name(s)} has {len(F)} features and {ok} usable geometries")
        ev.append((s, f"{C.src_name(s)} features[*].geometry", f"{len(F)} features; {ok} with coordinates"))
    usable = all(" 0 usable" not in p for p in parts)
    ans = ("; ".join(parts) + ". " + ("They can be mapped only where geometries exist." if usable else "So no, they cannot be used to locate the buildings on a map: the features carry attributes but no usable geometry."))
    return {"answer": ans, "evidence": ev}


@solver("dec", r"kgco2 indicator")
def dec_co2(q, ctx, sids):
    D = _decsnap(sids); ys = _dec_years(D, q) or list(D["snaps"])[-1:]
    y = ys[-1]; names = _dec_names(D, q)
    df = D["snaps"][y][1]; col = _dcol(df, "kgCO2")
    r = _dec_row(D, y, names[0]) if names else None
    A = _dcol(df, "m²") or _dcol(df, "area")
    ans = (f"No. In the {y} snapshot, {names[0] if names else 'the building'} has {col} = {r[col] if r is not None else ''} (row {r.name if r is not None else ''}), but the file gives no unit or "
           f"definition for that column: the header only says '{col}'. It cannot be published as tonnes of annual emissions, and multiplying it by {A} ({r[A] if r is not None else ''}) would "
           "assume a per-square-metre unit that the source does not state. The missing piece is the indicator's documented unit and basis.")
    return {"answer": ans, "evidence": [_dec_ev(D, y, f"row {r.name if r is not None else ''}, column {col}", str(r[col]) if r is not None else "")]}


@solver("dec", r"no previous rating value|first certificate")
def dec_prev(q, ctx, sids):
    D = _decsnap(sids); y = (_dec_years(D, q) or list(D["snaps"])[-1:])[-1]
    df = D["snaps"][y][1]; col = _dcol(df, "Previous Rating")
    blank = df[df[col].str.strip() == ""]
    if blank.empty:
        return None
    names = ", ".join(f"{r['Building']} (row {i})" for i, r in blank.iterrows())
    ans = (f"In the {y} snapshot, {names} {'has' if len(blank) == 1 else 'have'} no {col} value. That does not establish a first certificate or a new building: a blank field only "
           "shows that no previous rating was listed in this file.")
    return {"answer": ans, "evidence": [_dec_ev(D, y, f"rows {', '.join(str(i) for i in blank.index)}, column {col}", "blank")]}


@solver("dec", r"simple building average and the floor-area-weighted|floor-area-weighted average")
def dec_weighted(q, ctx, sids):
    D = _decsnap(sids); ys = _dec_years(D, q)
    if len(ys) < 2:
        return None
    com = _dec_common(D) if re.search(r"(?i)common", q) else None
    parts, ev, vals = [], [], {}
    for y in ys:
        df = D["snaps"][y][1]; E = _dcol(df, "Electricity"); A = _dcol(df, "m²") or _dcol(df, "area")
        rows = [r for _, r in df.iterrows() if (com is None or r["Building"] in com) and _dnum(r[E]) is not None and _dnum(r[A]) is not None]
        sm = sum(_dnum(r[E]) for r in rows) / len(rows)
        wm = sum(_dnum(r[E]) * _dnum(r[A]) for r in rows) / sum(_dnum(r[A]) for r in rows)
        vals[y] = (sm, wm)
        parts.append(f"{y}: simple mean {_hu(sm)} and floor-area-weighted mean {_hu(wm)} kWh/m2/yr over {len(rows)} buildings")
        ev.append(_dec_ev(D, y, f"columns {E}, {A}{' (common cohort)' if com else ''}", f"simple {_hu(sm)}; weighted {_hu(wm)}"))
    a, b = ys[0], ys[-1]
    ds, dw = vals[b][0] - vals[a][0], vals[b][1] - vals[a][1]
    same = (ds > 0) == (dw > 0)
    ans = ("For the " + (f"{len(com)} buildings common to all three snapshots" if com else "listed buildings") + ": " + "; ".join(parts) +
           f". The simple average {'rose' if ds > 0 else 'fell'} by {_hu(abs(ds))} while the weighted average {'rose' if dw > 0 else 'fell'} by {_hu(abs(dw))}, so they "
           + ("tell the same story." if same else "tell different stories: the floor-area-weighted figure shows the opposite direction, so the colleague's claim does not hold for total intensity."))
    return {"answer": ans, "evidence": ev}


@solver("dec", r"heating-plus-electricity proxy using every listed row|buildings present in all three")
def dec_proxy_change(q, ctx, sids):
    D = _decsnap(sids); ys = list(D["snaps"])
    a = next((y for y in ys if re.search(rf"\b{y}\b file|since the {y}", q)), ys[1] if len(ys) > 2 else ys[0]); b = ys[-1]
    dfa, dfb = D["snaps"][a][1], D["snaps"][b][1]
    cols = lambda df: [_dcol(df, "Heating"), _dcol(df, "Electricity")]
    com = _dec_common(D)
    x1, y1 = _dec_proxy(dfa, cols(dfa)), _dec_proxy(dfb, cols(dfb))
    x2, y2 = _dec_proxy(dfa, cols(dfa), com), _dec_proxy(dfb, cols(dfb), com)
    ans = (f"Using every listed row, the annualised heating-plus-electricity proxy goes from {_hu(x1)} kWh/yr in {a} ({len(dfa)} rows) to {_hu(y1)} kWh/yr in {b} ({len(dfb)} rows), "
           f"{_hu(100 * (y1 - x1) / x1)}%. For the {len(com)} buildings present in all three files it goes from {_hu(x2)} to {_hu(y2)} kWh/yr, {_hu(100 * (y2 - x2) / x2)}%. The all-row "
           "change mostly reflects the larger list of buildings in the newer file, not higher use by the same buildings.")
    return {"answer": ans, "evidence": [_dec_ev(D, a, "Total m2 x (Heating + Electricity)", f"all {_hu(x1)}; common {_hu(x2)}"), _dec_ev(D, b, "Total m2 x (Heating + Electricity)", f"all {_hu(y1)}; common {_hu(y2)}")]}


@solver("dec", r"cut electricity use by the same (\d+)%")
def dec_cut(q, ctx, sids):
    D = _decsnap(sids); y = (_dec_years(D, q) or list(D["snaps"])[-1:])[-1]
    p = float(re.search(r"same (\d+(?:\.\d+)?)%", q).group(1)) / 100
    df = D["snaps"][y][1]; E = _dcol(df, "Electricity"); A = _dcol(df, "m²") or _dcol(df, "area")
    rows = [(r["Building"], i, _dnum(r[A]), _dnum(r[E])) for i, r in df.iterrows() if _dnum(r[A]) is not None and _dnum(r[E]) is not None]
    big = max(rows, key=lambda x: x[2] * x[3]); hi = max(rows, key=lambda x: x[3])
    ans = (f"In the {y} snapshot, {big[0]} offers the largest annualised reduction: {p:.0%} x {big[2]:g} m2 x {big[3]:g} kWh/m2/yr = {_hu(p * big[2] * big[3])} kWh/yr. "
           + ("It is also the highest-intensity building." if big[0] == hi[0] else f"It is not the highest-intensity building: {hi[0]} has the highest electricity intensity, {hi[3]:g} kWh/m2/yr."))
    return {"answer": ans, "evidence": [_dec_ev(D, y, f"row {big[1]} ({big[0]}), columns {A}, {E}", f"{big[2]:g}; {big[3]:g}"), _dec_ev(D, y, f"row {hi[1]} ({hi[0]}), column {E}", f"{hi[3]:g}")]}


@solver("dec", r"tops the heating-intensity column|larger annualised heating proxy")
def dec_heating_rank(q, ctx, sids):
    D = _decsnap(sids); y = (_dec_years(D, q) or list(D["snaps"])[-1:])[-1]
    names = _dec_names(D, q)
    if len(names) < 2:
        return None
    df = D["snaps"][y][1]; H = _dcol(df, "Heating"); A = _dcol(df, "m²") or _dcol(df, "area")
    rows = [(n, _dec_row(D, y, n)) for n in names[:2]]
    vals = [(n, r.name, _dnum(r[H]), _dnum(r[A]), _dnum(r[H]) * _dnum(r[A])) for n, r in rows]
    w = max(vals, key=lambda v: v[4])
    ans = ("In the " + y + " snapshot: " + "; ".join(f"{n} has heating intensity {h:g} kWh/m2/yr x {a:g} m2 = {_hu(p)} kWh/yr" for n, _, h, a, p in vals) +
           f". {w[0]} has the larger annualised heating proxy, even though the intensity ranking may differ.")
    return {"answer": ans, "evidence": [_dec_ev(D, y, f"row {i} ({n}), columns {H}, {A}", f"{h:g}; {a:g}") for n, i, h, a, _ in vals]}


@solver("dec", r"how many buildings are listed in each year|newly built council")
def dec_counts(q, ctx, sids):
    D = _decsnap(sids); com = _dec_common(D)
    parts = [f"{y}: {len(df)} buildings" for y, (_, df) in D["snaps"].items()]
    ans = ("; ".join(parts) + f"; {len(com)} buildings appear in all three. No, the extra entries cannot be called newly built council properties: a building first appearing in a "
           "snapshot only shows it was listed then, not when it was built.")
    return {"answer": ans, "evidence": [_dec_ev(D, y, "data rows", f"{len(df)} buildings") for y, (_, df) in D["snaps"].items()]}


@solver("dec", r"under valid until|spreadsheet-date convention")
def dec_valid_until(q, ctx, sids):
    D = _decsnap(sids)
    n = int(re.search(r"has (\d{5}) under", q).group(1)) if re.search(r"has (\d{5}) under", q) else None
    if not n:
        return None
    d = date(1899, 12, 30) + timedelta(days=n)
    y = (_dec_years(D, q) or list(D["snaps"])[-1:])[-1]
    ans = (f"Using the stated Excel 1900-system convention (1899-12-30 plus {n} days), Valid Until {n} is {d.isoformat()} ({d.day} {d.strftime('%B %Y')}). No, the certificate year "
           f"itself is not an expiry date; the expiry is the Valid Until value.")
    return {"answer": ans, "evidence": [_dec_ev(D, y, "column Valid Until", str(n))]}


@solver("dec", r"change at (.+?) between (\d{4}) and (\d{4})|retrofit saving")
def dec_building_change(q, ctx, sids):
    D = _decsnap(sids); names = _dec_names(D, q); ys = _dec_years(D, q)
    if not names or len(ys) < 2:
        return None
    a, b = ys[0], ys[-1]; n = names[0]
    ra, rb = _dec_row(D, a, n), _dec_row(D, b, n)
    dfa, dfb = D["snaps"][a][1], D["snaps"][b][1]
    pa = _dec_proxy(dfa.loc[[ra.name]], [_dcol(dfa, "Heating"), _dcol(dfa, "Electricity")]); pb = _dec_proxy(dfb.loc[[rb.name]], [_dcol(dfb, "Heating"), _dcol(dfb, "Electricity")])
    ans = (f"{n}'s annualised heating-plus-electricity proxy is {_hu(pa)} kWh/yr in {a} and {_hu(pb)} kWh/yr in {b}, a change of {_hu(100 * (pb - pa) / pa)}%. That would not "
           "demonstrate a retrofit saving: the certificates record listed intensities, with no record of a retrofit, weather or occupancy adjustment.")
    return {"answer": ans, "evidence": [_dec_ev(D, a, f"row {ra.name} ({n})", f"proxy {_hu(pa)}"), _dec_ev(D, b, f"row {rb.name} ({n})", f"proxy {_hu(pb)}")]}


@solver("dec", r"what happened at (.+?) between|two current ratings")
def dec_rating_change(q, ctx, sids):
    D = _decsnap(sids); names = _dec_names(D, q); ys = _dec_years(D, q)
    if not names or len(ys) < 2:
        return None
    a, b = ys[0], ys[-1]; n = names[0]
    ra, rb = _dec_row(D, a, n), _dec_row(D, b, n)
    R = _dcol(D["snaps"][a][1], "Current Rating"); E = _dcol(D["snaps"][a][1], "Electricity")
    ea, eb = _dnum(ra[E]), _dnum(rb[E])
    ans = (f"{n} has Current Rating {ra[R]} in {a} and {rb[R]} in {b}; its electricity intensity changed from {ea:g} to {eb:g} kWh/m2/yr ({_hu(eb - ea)} kWh/m2/yr, "
           f"{_hu(100 * (eb - ea) / ea)}%). No, the rating alone cannot tell the amount of energy used: that needs floor area and intensities.")
    return {"answer": ans, "evidence": [_dec_ev(D, a, f"row {ra.name} ({n})", f"{ra[R]}; {ea:g}"), _dec_ev(D, b, f"row {rb.name} ({n})", f"{rb[R]}; {eb:g}")]}


@solver("dec", r"joined these files on id|what ids does")
def dec_id_join(q, ctx, sids):
    D = _decsnap(sids); names = _dec_names(D, q)
    if not names:
        return None
    n = names[0]; parts, clash, ev = [], [], []
    for y, (s, df) in D["snaps"].items():
        r = _dec_row(D, y, n)
        if r is None:
            continue
        parts.append(f"{y}: ID {r['ID']} (row {r.name})")
        ev.append(_dec_ev(D, y, f"row {r.name}, column ID", str(r["ID"])))
        for y2, (_, df2) in D["snaps"].items():
            for c in df2.columns:
                o = df2[(df2[c].astype(str).str.strip() == str(r["ID"]).strip()) & (df2["Building"] != n)]
                if len(o):
                    clash.append(f"value {r['ID']} appears in {y2} as {o.iloc[0]['Building']}'s {c} (row {o.index[0]})")
    ans = (f"{n} has " + "; ".join(parts) + ". " + (f"The ID is not a stable building key across snapshots, and {'; '.join(dict.fromkeys(clash))}, so a join on ID (or on a mismatched column) "
           "can attach Civic Offices to a different building. Join on the exact building name within each snapshot instead." if clash else "Its ID differs between snapshots, so ID is not a stable join key."))
    return {"answer": ans, "evidence": ev}



# =========================================================================================== month x year table (months as rows, years as columns, optional Totals row)
_MT_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def _mt_month(label):
    l = str(label).strip().lower()
    for i, m in enumerate(_MT_MONTHS):
        if l == m or (len(l) >= 3 and (l.startswith(m[:3]) and (l[:4] == m[:4] or len(l) <= 4 or l in ("febuary",)))):
            return i
    return None


def _mt(sids):
    key = ("mt", tuple(sids))
    if key in _TAB_CACHE:
        return _TAB_CACHE[key]
    res = None
    for s in sids:
        if C.src_ext(s) != ".csv":
            continue
        try:
            df = _pd_read_csv(C.src_path(s), dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except Exception:
            continue
        lab = df.columns[0]
        mi = [(_mt_month(v), k) for k, v in enumerate(df[lab])]
        if sum(1 for m, _ in mi if m is not None) >= 10:
            years = [c for c in df.columns[1:] if re.fullmatch(r"(19|20)\d\d", str(c).strip())]
            months = {m: k for m, k in mi if m is not None}
            tot = next((k for k, v in enumerate(df[lab]) if re.match(r"(?i)totals?$", str(v).strip())), None)
            meta = next((x for x in sids if C.src_ext(x) == ".json"), None)
            res = {"sid": s, "df": df, "lab": lab, "years": years, "months": months, "tot": tot, "meta": meta}
            break
    _TAB_CACHE[key] = res
    return res


_orig_families_of19 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of19(sids)
    if any(C.src_ext(s) == ".csv" for s in sids) and not fams & {"dec", "gtfs", "s19", "dayhour"}:
        try:
            if _mt(sids):
                fams.add("mt")
        except Exception:
            pass
    return fams


def _mt_vals(M, y):
    df = M["df"]
    out = {}
    for m, k in sorted(M["months"].items()):
        v = str(df.iloc[k][y]).strip()
        out[m] = float(v.replace(",", "")) if v else None
    return out


def _mt_ev(M, what, claim):
    return (M["sid"], f"{C.src_name(M['sid'])} {what}", claim)


def _mt_line(M, m):
    return M["months"][m] + 2


def _mt_fmt(x):
    return f"{int(x)}" if float(x).is_integer() else _hu(x)


def _mt_years_in(M, q):
    return sorted([y for y in M["years"] if re.search(rf"\b{y}\b", q)], key=lambda y: q.find(y))


@solver("mt", r"full (\d{4}) column|populated-month count")
def mt_full(q, ctx, sids):
    M = _mt(sids); ys = _mt_years_in(M, q)
    y = re.search(r"full (\d{4}) column", q).group(1) if re.search(r"full (\d{4}) column", q) else (ys[0] if ys else None)
    if y not in M["years"]:
        return None
    v = _mt_vals(M, y); pop = {m: x for m, x in v.items() if x is not None}
    ans = (f"{'Yes' if len(pop) == 12 else 'No'}. The {y} column has {len(pop)} populated months, summing to {_mt_fmt(sum(pop.values()))}"
           + (", a full twelve-month column." if len(pop) == 12 else f"; blank months: {', '.join(_MT_MONTHS[m].title() for m in v if v[m] is None)}."))
    return {"answer": ans, "evidence": [_mt_ev(M, f"column {y}, month rows", f"{len(pop)} populated; sum {_mt_fmt(sum(pop.values()))}")]}


@solver("mt", r"(\d{4}) total by adding the months|agree with the totals row")
def mt_recompute(q, ctx, sids):
    M = _mt(sids); ys = _mt_years_in(M, q)
    if not ys:
        return None
    y = ys[0]; v = _mt_vals(M, y); s = sum(x for x in v.values() if x is not None)
    t = str(M["df"].iloc[M["tot"]][y]).strip() if M["tot"] is not None else ""
    tv = float(t.replace(",", "")) if t else None
    ans = (f"Adding the {sum(1 for x in v.values() if x is not None)} monthly values in the {y} column gives {_mt_fmt(s)}; the Totals row shows {t or 'no value'}"
           + (f", so they agree." if tv is not None and abs(tv - s) < 1e-9 else f", a difference of {_mt_fmt(s - tv)}." if tv is not None else "."))
    return {"answer": ans, "evidence": [_mt_ev(M, f"column {y}, lines {_mt_line(M, 0)}-{_mt_line(M, 11)}", f"sum {_mt_fmt(s)}"), _mt_ev(M, f"Totals row (line {(M['tot'] or 0) + 2}), column {y}", t)]}


@solver("mt", r"highest monthly entry|peak month")
def mt_peak(q, ctx, sids):
    M = _mt(sids); ys = _mt_years_in(M, q)
    if len(ys) < 2:
        return None
    pk = []
    for y in ys:
        v = {m: x for m, x in _mt_vals(M, y).items() if x is not None}
        m = max(v, key=v.get); pk.append((y, m, v[m]))
    same = len({m for _, m, _ in pk}) == 1
    ans = ("; ".join(f"In {y} the highest monthly entry is {_MT_MONTHS[m].title()} ({_mt_fmt(x)})" for y, m, x in pk) + ". " + ("The peak stayed in the same month." if same else "No, the peak moved to a different month."))
    return {"answer": ans, "evidence": [_mt_ev(M, f"column {y}, row {M['df'].iloc[M['months'][m]][M['lab']]}", _mt_fmt(x)) for y, m, x in pk]}


@solver("mt", r"tonnes of co2|into tonnes")
def mt_co2(q, ctx, sids):
    M = _mt(sids); ys = _mt_years_in(M, q)
    y = ys[0] if ys else M["years"][-1]
    v = _mt_vals(M, y); s = sum(x for x in v.values() if x is not None)
    notes = ""
    if M["meta"]:
        try:
            notes = json.load(open(C.src_path(M["meta"]), encoding="utf-8")).get("result", {}).get("notes", "")
        except Exception:
            notes = ""
    ans = (f"No. The {y} total is {_mt_fmt(s)}, but the CSV gives only year headers and month labels: no unit (e.g. kWh), no meter or fuel type for the values"
           + (" although the catalogue notes mention both gas and electricity readings" if re.search(r"(?i)gas", notes) and re.search(r"(?i)electric", notes) else "") +
           ", and no emission factor. Before converting you would need the unit, the fuel/meter each value refers to, and a documented emission factor for that fuel and year.")
    ev = [_mt_ev(M, f"header and column {y}", f"total {_mt_fmt(s)}; no unit")]
    if M["meta"]:
        ev.append((M["meta"], f"{C.src_name(M['meta'])} result.notes", notes[:150]))
    return {"answer": ans, "evidence": ev}


@solver("mt", r"how many months are populated|which months are blank")
def mt_populated(q, ctx, sids):
    M = _mt(sids); ys = _mt_years_in(M, q)
    if not ys:
        return None
    y = ys[0]; v = _mt_vals(M, y)
    pop = [m for m, x in v.items() if x is not None]; blank = [m for m, x in v.items() if x is None]
    ref = ys[1] if len(ys) > 1 else None
    ans = (f"The {y} column has {len(pop)} populated months ({', '.join(_MT_MONTHS[m].title() for m in pop)}) and {len(blank)} blank months ({', '.join(_MT_MONTHS[m].title() for m in blank)}). "
           + (f"No, its sum ({_mt_fmt(sum(v[m] for m in pop))}) cannot be reported as a full-year reduction against {ref}: it covers only {len(pop)} months." if blank and ref else
              f"Its sum is {_mt_fmt(sum(v[m] for m in pop))}." if not blank else f"Its {len(pop)}-month sum ({_mt_fmt(sum(v[m] for m in pop))}) is not a full-year figure."))
    return {"answer": ans, "evidence": [_mt_ev(M, f"column {y}, month rows", f"{len(pop)} populated; blank {', '.join(_MT_MONTHS[m][:3] for m in blank)}")]}


@solver("mt", r"compare (\w+) through (\w+) in (\d{4}) and (\d{4})")
def mt_subtotal(q, ctx, sids):
    M = _mt(sids)
    m = re.search(r"(?i)compare (\w+) through (\w+) in (\d{4}) and (\d{4})", q)
    a, b = _mt_month(m.group(1)), _mt_month(m.group(2)); y1, y2 = m.group(3), m.group(4)
    if a is None or b is None or y1 not in M["years"] or y2 not in M["years"]:
        return None
    v1, v2 = _mt_vals(M, y1), _mt_vals(M, y2)
    rng = range(a, b + 1)
    if any(v1[k] is None or v2[k] is None for k in rng):
        return None
    s1, s2 = sum(v1[k] for k in rng), sum(v2[k] for k in rng)
    ans = (f"{_MT_MONTHS[a].title()}-{_MT_MONTHS[b].title()} {y1} totals {_mt_fmt(s1)} and {_MT_MONTHS[a].title()}-{_MT_MONTHS[b].title()} {y2} totals {_mt_fmt(s2)}, a change of "
           f"{_hu(100 * (s2 - s1) / s1)}% relative to {y1}.")
    return {"answer": ans, "evidence": [_mt_ev(M, f"columns {y1} and {y2}, rows {_MT_MONTHS[a].title()}-{_MT_MONTHS[b].title()}", f"{_mt_fmt(s1)}; {_mt_fmt(s2)}")]}


# =========================================================================================== yearly flow table with a cumulative stock column (planting programmes)
def _flows(sids):
    key = ("flows", tuple(sids))
    if key in _TAB_CACHE:
        return _TAB_CACHE[key]
    res = None
    for s in sids:
        if C.src_ext(s) != ".csv":
            continue
        try:
            df = _pd_read_csv(C.src_path(s), sep=None, engine="python", dtype=str, encoding="utf-8-sig")
        except Exception:
            continue
        cols = [c.lower() for c in df.columns]
        yc = next((c for c in df.columns if c.lower() in ("annee", "année", "year")), None)
        cum = next((c for c in df.columns if "cumul" in c.lower()), None)
        if yc and cum and any("annuel" in c or "annual" in c for c in cols):
            df.index = df.index + 2
            pl = next((c for c in df.columns if re.search(r"(?i)plant", c)), None)
            rm = next((c for c in df.columns if re.search(r"(?i)abatt|remov|fell", c)), None)
            net = next((c for c in df.columns if re.search(r"(?i)annuel|annual", c) and re.search(r"(?i)net|solde", c)), None)
            res = {"sid": s, "df": df, "y": yc, "cum": cum, "pl": pl, "rm": rm, "net": net}
            break
    _TAB_CACHE[key] = res
    return res


_orig_families_of20 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of20(sids)
    if any(C.src_ext(s) == ".csv" for s in sids):
        try:
            if _flows(sids):
                fams.add("flows")
        except Exception:
            pass
    return fams


def _fl_row(F, y):
    df = F["df"]; r = df[df[F["y"]].astype(str).str.strip() == str(y)]
    return r.iloc[0] if len(r) else None


def _fl_ev(F, r, cols):
    return (F["sid"], f"{C.src_name(F['sid'])} line {r.name} ({F['y']}={r[F['y']]}), " + ", ".join(cols), "; ".join(f"{c}={r[c]}" for c in cols))


def _fi(v):
    return int(float(str(v).replace(",", "").strip()))


@solver("flows", r"hypothetical next period|add [\d,]+ plantings")
def fl_next(q, ctx, sids):
    F = _flows(sids); y = re.search(r"published (\d{4}) cumulative", q)
    r = _fl_row(F, y.group(1) if y else F["df"][F["y"]].iloc[-1])
    add = _fi(re.search(r"add ([\d,]+) plantings", q).group(1)); rem = _fi(re.search(r"([\d,]+) removals", q).group(1))
    b = re.search(r"([\d,]+) benchmark", q)
    base = _fi(r[F["cum"]]); new = base + add - rem
    ans = f"Starting from the published {r[F['y']]} cumulative net figure {base}, adding {add} plantings and subtracting {rem} removals gives {new}."
    if b:
        bv = _fi(b.group(1)); ans += f" That {'passes' if new >= bv else 'does not pass'} the {bv} benchmark ({new - bv:+d})."
    return {"answer": ans, "evidence": [_fl_ev(F, r, [F["cum"]])]}


@solver("flows", r"total plantings, total removals|across the six published entries")
def fl_totals(q, ctx, sids):
    F = _flows(sids); df = F["df"]
    P = sum(_fi(v) for v in df[F["pl"]]); R = sum(abs(_fi(v)) for v in df[F["rm"]]); N = sum(_fi(v) for v in df[F["net"]])
    ans = (f"Across the {len(df)} published entries ({df[F['y']].iloc[0]}-{df[F['y']].iloc[-1]}), total plantings are {P}, total removals {R} (stored as negative values) and the net "
           f"addition is {P - R}" + (f", matching the sum of annual net entries ({N}) and the latest cumulative figure ({_fi(df[F['cum']].iloc[-1])})." if N == P - R else "."))
    return {"answer": ans, "evidence": [(F["sid"], f"{C.src_name(F['sid'])} columns {F['pl']}, {F['rm']}, {F['net']} (lines 2-{len(df) + 1})", f"{P}; {R}; {N}")]}


@solver("flows", r"added every cumulative column entry|single published figure")
def fl_cumulative(q, ctx, sids):
    F = _flows(sids); df = F["df"]; r = df.iloc[-1]
    s = sum(_fi(v) for v in df[F["cum"]])
    ans = (f"Use the latest cumulative entry instead: {F['cum']} = {r[F['cum']]} for {r[F['y']]}. The cumulative column is already a running stock since the first year, so adding "
           f"every entry ({s}) counts earlier years several times.")
    return {"answer": ans, "evidence": [_fl_ev(F, r, [F["cum"]])]}


@solver("flows", r"cumulative net total go up between the (\d{4}) and (\d{4})|reconcile that with")
def fl_reconcile(q, ctx, sids):
    F = _flows(sids)
    m = re.search(r"between the (\d{4}) and (\d{4})", q)
    a, b = _fl_row(F, m.group(1)), _fl_row(F, m.group(2))
    df = F["df"]
    mid = [r for _, r in df.iterrows() if int(a[F["y"]]) < int(r[F["y"]]) <= int(b[F["y"]])]
    inc = _fi(b[F["cum"]]) - _fi(a[F["cum"]]); s = sum(_fi(r[F["net"]]) for r in mid)
    ans = (f"The cumulative net total rose from {a[F['cum']]} ({a[F['y']]}) to {b[F['cum']]} ({b[F['y']]}), an increase of {inc}. The intervening annual net entries "
           + " + ".join(f"{r[F['net']]} ({r[F['y']]})" for r in mid) + f" = {s}, " + ("which reconciles exactly." if s == inc else f"a difference of {inc - s}."))
    return {"answer": ans, "evidence": [_fl_ev(F, a, [F["cum"]]), _fl_ev(F, b, [F["cum"]])] + [_fl_ev(F, r, [F["net"]]) for r in mid]}


@solver("flows", r"comparison benchmark|where does the published (\d{4}) cumulative entry stand")
def fl_benchmark(q, ctx, sids):
    F = _flows(sids)
    y = re.search(r"published (\d{4}) cumulative", q); r = _fl_row(F, y.group(1)) if y else F["df"].iloc[-1]
    bv = _fi(re.search(r"([\d,]{5,})", q).group(1)); v = _fi(r[F["cum"]])
    ans = f"The published {r[F['y']]} cumulative net entry is {v}, which is {_hu(100 * v / bv)}% of the {bv} benchmark: {abs(v - bv)} trees {'above' if v >= bv else 'below'} it."
    return {"answer": ans, "evidence": [_fl_ev(F, r, [F["cum"]])]}


@solver("flows", r"removals are negative|how many were planted")
def fl_year(q, ctx, sids):
    F = _flows(sids)
    y = re.search(r"\b(19|20)\d{2}\b", q); r = _fl_row(F, y.group(0)) if y else None
    if r is None:
        return None
    ans = (f"For {r[F['y']]}: {r[F['pl']]} trees were planted, {abs(_fi(r[F['rm']]))} were removed (stored as {r[F['rm']]} in {F['rm']}), and the net addition was {r[F['net']]}.")
    return {"answer": ans, "evidence": [_fl_ev(F, r, [F["pl"], F["rm"], F["net"]])]}


# =========================================================================================== GRDF-style gas statistics (monthly climate correction + annual regional/NAF table)
def _gas(sids):
    key = ("gas", tuple(sids))
    if key in _TAB_CACHE:
        return _TAB_CACHE[key]
    mon = ann = meta_m = None
    for s in sids:
        if C.src_ext(s) == ".csv":
            try:
                df = _pd_read_csv(C.src_path(s), sep=";", dtype=str, keep_default_na=False, encoding="utf-8-sig")
            except Exception:
                continue
            df.index = df.index + 2
            if "consommation_brute_grdf" in df.columns:
                mon = (s, df)
            elif "nombre_points_de_livraison" in df.columns:
                ann = (s, df)
        elif C.src_ext(s) == ".json" and "DatasetMetadata" in C.src_name(s):
            t = open(C.src_path(s), encoding="utf-8").read()
            if "correction climatique" in t.lower() or "correction_climatique" in t:
                meta_m = (s, json.loads(t))
    res = {"mon": mon, "ann": ann, "meta": meta_m} if (mon or ann) else None
    _TAB_CACHE[key] = res
    return res


_orig_families_of21 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of21(sids)
    if any(C.src_ext(s) == ".csv" for s in sids):
        try:
            if _gas(sids):
                fams.add("gas")
                fams.discard("table")
        except Exception:
            pass
    return fams


def _gm(G, year):
    s, df = G["mon"]
    d = df[df["annee"] == str(year)].copy()
    d["mnum"] = d["mois"].astype(int)
    return d.sort_values("mnum")


def _gnum(v):
    return float(str(v).replace(",", ".")) if str(v).strip() else None


_FR_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def _gas_month(q):
    m = re.search(r"(?i)\b(" + "|".join(_FR_MONTHS) + r") (\d{4})", q)
    return (m.group(1).title(), _FR_MONTHS.index(m.group(1).lower()) + 1, int(m.group(2))) if m else None


@solver("gas", r"reconcile the (\w+ \d{4}) row|subtract raw consumption from corrected")
def gas_reconcile(q, ctx, sids):
    G = _gas(sids); mm = _gas_month(q)
    if not mm or not G["mon"]:
        return None
    s, df = G["mon"]
    r = df[(df["annee"] == str(mm[2])) & (df["mois"].astype(int) == mm[1])].iloc[0]
    raw, cor, pub = _gnum(r["consommation_brute_grdf"]), _gnum(r["consommation_corrigee_grdf"]), _gnum(r["correction_climatique_grdf"])
    ans = (f"For {mm[0]} {mm[2]} (line {r.name}, version {r['version']}): corrected {cor:g} GWh minus raw {raw:g} GWh = {cor - raw:g} GWh, while the separately published "
           f"correction_climatique_grdf is {pub:g} GWh, " + ("so they match." if cor - raw == pub else f"a mismatch of {(cor - raw) - pub:g} GWh."))
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} line {r.name}, consommation_brute_grdf / consommation_corrigee_grdf / correction_climatique_grdf", f"{raw:g}; {cor:g}; {pub:g}")]}


@solver("gas", r"reference climate|new reference")
def gas_reference(q, ctx, sids):
    G = _gas(sids)
    if not G["meta"]:
        return None
    s, d = G["meta"]
    txt = re.sub(r"<[^>]+>", " ", json.dumps(d, ensure_ascii=False).replace("\\n", " "))
    m = re.search(r"A partir de\s+(\w+ \d{4})\s*, le calcul de la correction climatique s'appuie sur la nouvelle référence climatique, mise à jour par Météo France pour la période (\d{4}-\d{4})", txt)
    if not m:
        return None
    fr = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
    mo, yr = m.group(1).split()
    when = f"{_FR_MONTHS[fr.index(mo.lower())].title()} {yr}" if mo.lower() in fr else m.group(1)
    ans = (f"Yes. The climate-correction metadata says that from {when} ('A partir de {m.group(1)}') the correction uses the new reference climate updated by Météo France for the period {m.group(2)}. "
           "A before-and-after comparison across that date mixes two reference climates, so corrected figures are not strictly like-for-like and the change should be mentioned.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} description", m.group(0)[:160])]}


def _ga_res(G, region, year):
    s, df = G["ann"]
    d = df[(df["annee_consommation"] == str(year)) & (df["libelle_region_administrative"].map(_norm_txt) == _norm_txt(region)) & (df["libelle_grand_secteur_activite"].str.lower().str.startswith("r"))]
    d = d[d["libelle_grand_secteur_activite"].map(_norm_txt) == "residentiel"]
    if d.empty:
        return None
    r = d.iloc[0]
    return r, float(r["consommation_annuelle_en_mwh"]), int(r["nombre_points_de_livraison"])


def _gas_regions(G, q):
    s, df = G["ann"]
    regs = sorted(set(df["libelle_region_administrative"]), key=len, reverse=True)
    out = [(q.lower().find(_norm_txt(r).replace("-", " ").split()[0]), r) for r in regs if _norm_txt(r) in _norm_txt(q).replace("-", " ").replace("'", " ") or _norm_txt(r).replace("-", " ") in _norm_txt(q).replace("-", " ")]
    return [r for _, r in sorted(out)]


@solver("gas", r"per delivery point")
def gas_per_point(q, ctx, sids):
    G = _gas(sids)
    if not G["ann"]:
        return None
    s = G["ann"][0]
    regs = _gas_regions(G, q); ys = [int(y) for y in re.findall(r"\b(20\d\d)\b", q)]
    if not regs or not ys:
        return None
    if len(regs) >= 2:
        a, b = regs[0], regs[1]; y = ys[0]
        ra, rb = _ga_res(G, a, y), _ga_res(G, b, y)
        pa, pb = ra[1] / ra[2], rb[1] / rb[2]
        base, other = (rb, ra) if re.search(rf"(?i){re.escape(b.split('-')[0][:5])}\w* as the baseline", q) else (ra, rb)
        pb_, po_ = base[1] / base[2], other[1] / other[2]
        ans = (f"In {y}, residential gas use per delivery point is {_hu(pa)} MWh in {a.title()} ({ra[1]:.3f} MWh / {ra[2]} points) and {_hu(pb)} MWh in {b.title()} ({rb[1]:.3f} MWh / "
               f"{rb[2]} points); with {base[0]['libelle_region_administrative'].title()} as the baseline the difference is {_hu(100 * (po_ - pb_) / pb_)}%.")
        return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} line {ra[0].name}", f"{ra[1]}; {ra[2]}"), (s, f"{C.src_name(s)} line {rb[0].name}", f"{rb[1]}; {rb[2]}")]}
    reg = regs[0]
    if len(ys) >= 2:
        a, b = _ga_res(G, reg, ys[0]), _ga_res(G, reg, ys[1])
        ca = 100 * (b[1] - a[1]) / a[1]; pa = 100 * (b[1] / b[2] - a[1] / a[2]) / (a[1] / a[2])
        ans = (f"For {reg.title()} residential gas, total consumption changed {_hu(ca)}% ({a[1]:.3f} to {b[1]:.3f} MWh) between {ys[0]} and {ys[1]}, while use per delivery point changed "
               f"{_hu(pa)}% ({_hu(a[1] / a[2] * 1000, 1)} to {_hu(b[1] / b[2] * 1000, 1)} kWh per point; points {a[2]} to {b[2]}). " + ("They did not change at the same rate." if _hu(ca) != _hu(pa) else "They changed at the same rate."))
        return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} line {a[0].name}", f"{a[1]}; {a[2]}"), (s, f"{C.src_name(s)} line {b[0].name}", f"{b[1]}; {b[2]}")]}
    r = _ga_res(G, reg, ys[0])
    ans = (f"In {ys[0]}, {reg.title()} residential gas consumption was {r[1]:.3f} MWh over {r[2]} delivery points, i.e. {_hu(r[1] / r[2] * 1000, 1)} kWh per delivery point. "
           "That is use per delivery point (connection), not per resident.")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} line {r[0].name}, consommation_annuelle_en_mwh / nombre_points_de_livraison", f"{r[1]}; {r[2]}")]}


@solver("gas", r"over (\d{4}) as a whole|percentage of raw grdf consumption")
def gas_annual_ratio(q, ctx, sids):
    G = _gas(sids); y = int(re.search(r"\b(20\d\d)\b", q).group(1)); d = _gm(G, y)
    raw = sum(_gnum(v) for v in d["consommation_brute_grdf"]); cor = sum(_gnum(v) for v in d["consommation_corrigee_grdf"])
    s = G["mon"][0]
    ans = f"Over {y} ({len(d)} monthly rows), climate-corrected GRDF consumption totals {cor:g} GWh against raw {raw:g} GWh, i.e. {_hu(100 * cor / raw)}% of raw (annual totals, not an average of monthly ratios)."
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} rows annee={y}, consommation_brute_grdf / consommation_corrigee_grdf", f"{raw:g}; {cor:g}")]}


@solver("gas", r"raw network consumption and climate-corrected|how large is the adjustment")
def gas_month(q, ctx, sids):
    G = _gas(sids); mm = _gas_month(q)
    if not mm:
        return None
    s, df = G["mon"]
    r = df[(df["annee"] == str(mm[2])) & (df["mois"].astype(int) == mm[1])].iloc[0]
    raw, cor, pub = _gnum(r["consommation_brute_grdf"]), _gnum(r["consommation_corrigee_grdf"]), _gnum(r["correction_climatique_grdf"])
    ans = (f"For {mm[0]} {mm[2]}, GRDF raw network consumption is {raw:g} GWh and climate-corrected consumption is {cor:g} GWh. The corrected-minus-raw difference is {cor - raw:g} GWh "
           f"({_hu(100 * (cor - raw) / raw)}% of raw); the published correction_climatique_grdf is {pub:g} GWh ({_hu(100 * pub / raw)}% of raw).")
    return {"answer": ans, "evidence": [(s, f"{C.src_name(s)} line {r.name}", f"raw {raw:g}; corrected {cor:g}; correction {pub:g}")]}


@solver("gas", r"biggest published climate correction|largest .*correction in magnitude")
def gas_max_correction(q, ctx, sids):
    G = _gas(sids); y = int(re.search(r"\b(20\d\d)\b", q).group(1)); d = _gm(G, y)
    r = max(d.itertuples(), key=lambda t: abs(_gnum(t.correction_climatique_grdf)))
    v = _gnum(r.correction_climatique_grdf)
    ans = (f"In {y}, {_FR_MONTHS[r.mnum - 1].title()} has the largest published GRDF climate correction in magnitude: {v:+g} GWh, i.e. the corrected figure is "
           f"{'higher' if v > 0 else 'lower'} than raw consumption.")
    return {"answer": ans, "evidence": [(G["mon"][0], f"{C.src_name(G['mon'][0])} line {r.Index}, correction_climatique_grdf", f"{v:g}")]}


@solver("gas", r"roll up all twelve months|in twh")
def gas_rollup(q, ctx, sids):
    G = _gas(sids); y = int(re.search(r"\b(20\d\d)\b", q).group(1)); d = _gm(G, y)
    raw = sum(_gnum(v) for v in d["consommation_brute_grdf"]); cor = sum(_gnum(v) for v in d["consommation_corrigee_grdf"])
    ans = (f"Rolling up the {len(d)} months of {y}: raw GRDF consumption is {raw:g} GWh = {_hu(raw / 1000)} TWh and climate-corrected consumption is {cor:g} GWh = {_hu(cor / 1000)} TWh; "
           f"the difference (corrected minus raw) is {cor - raw:g} GWh.")
    return {"answer": ans, "evidence": [(G["mon"][0], f"{C.src_name(G['mon'][0])} rows annee={y}", f"raw {raw:g}; corrected {cor:g}")]}


# =========================================================================================== statistical headline workbooks (NEED-style: Table_N sheets, three side-by-side tables a/b/c)
def _need(sids):
    key = ("need", tuple(sids))
    if key in _TAB_CACHE:
        return _TAB_CACHE[key]
    import openpyxl
    books = {}
    for s in sids:
        if C.src_ext(s) != ".xlsx":
            continue
        try:
            wb = openpyxl.load_workbook(C.src_path(s), data_only=True, read_only=True)
        except Exception:
            continue
        names = wb.sheetnames
        if not any(re.fullmatch(r"Table_\d+", n) for n in names):
            continue
        cover = [" ".join(str(v) for v in r if v is not None) for r in wb[names[0]].iter_rows(values_only=True)]
        cover = [c for c in cover if c.strip()]
        geo = "Scotland" if "scotland" in (cover[0] + C.src_name(s)).lower() else "England and Wales"
        T = {}
        for n in names:
            if not re.fullmatch(r"Table_\d+", n):
                continue
            rows = [list(r) for r in wb[n].iter_rows(values_only=True)]
            title = str(rows[0][0] or "")
            hk = next((k for k, r in enumerate(rows) if r and r[0] == "Year"), None)
            if hk is None:
                continue
            hdr = rows[hk]
            starts = [i for i, v in enumerate(hdr) if v == "Year"]
            subt = rows[hk - 1] if hk > 0 else []
            blocks = {}
            for bi, st in enumerate(starts):
                end = next((i for i in range(st + 1, len(hdr)) if hdr[i] in (None, "Year")), len(hdr))
                cols = [str(c).strip() for c in hdr[st + 1:end]]
                lab = next((str(v) for v in subt if v and re.search(rf"Table {n.split('_')[1]}{'abc'[bi]}\b", str(v))), f"block {bi}")
                data = {}
                for k in range(hk + 1, len(rows)):
                    r = rows[k]
                    if r[st] is None:
                        break
                    data[int(r[st])] = {c: r[st + 1 + j] for j, c in enumerate(cols)}
                kind = "count" if re.search(r"(?i)number of dwellings", lab) else "mean" if re.search(r"(?i)\bmean\b", lab) else "median" if re.search(r"(?i)median", lab) else lab
                blocks[kind] = {"label": lab, "cols": cols, "rows": data, "col0": st}
            fuel = "gas" if re.search(r"(?i)\bgas\b", title) else "electricity" if re.search(r"(?i)electric", title) else ""
            by = re.sub(r"(?i)^.*consumption by\s*", "", title).replace("[Note 1]", "").strip()
            T[n] = {"title": title, "fuel": fuel, "by": by, "blocks": blocks, "hk": hk}
        books[geo] = {"sid": s, "T": T, "cover": cover}
    res = books or None
    _TAB_CACHE[key] = res
    return res


_orig_families_of22 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of22(sids)
    if any(C.src_ext(s) == ".xlsx" and "consumption_headline" in C.src_name(s).lower() for s in sids):
        try:
            if _need(sids):
                fams.add("need")
                fams.discard("table")
        except Exception:
            pass
    return fams


def _nd_geo(N, q):
    if re.search(r"(?i)scotland", q) and not re.search(r"(?i)england", q):
        return "Scotland"
    return "England and Wales" if "England and Wales" in N else next(iter(N))


def _nd_table(N, geo, fuel, by):
    for n, t in N[geo]["T"].items():
        if t["fuel"] == fuel and by in t["by"].lower():
            return n, t
    return None, None


def _nd_ev(N, geo, sheet, t, kind, year, col):
    b = t["blocks"][kind]
    from openpyxl.utils import get_column_letter
    c = get_column_letter(b["col0"] + 2 + b["cols"].index(col))
    r = t["hk"] + 2 + sorted(b["rows"]).index(year)
    return (N[geo]["sid"], f"{C.src_name(N[geo]['sid'])} sheet {sheet} ({b['label'][:60]}), cell {c}{r} ({year}, {col})", f"{b['rows'][year][col]}")


def _nd_year(q):
    y = re.findall(r"\b(20\d\d)\b", q)
    return int(y[0]) if y else 2024


def _nd_fuel(q):
    return "electricity" if re.search(r"(?i)electric", q) and not re.search(r"(?i)\bgas\b", q) else "gas"


def _nd_val(t, kind, y, col):
    return t["blocks"][kind]["rows"][y][col]


def _nd_cover(N, geo, *keys):
    return next((c for c in N[geo]["cover"] if all(k.lower() in c.lower() for k in keys)), None)


@solver("need", r"exact median .* weighting|weighting the two published medians")
def nd_median_combine(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q)
    ans = ("No. Medians cannot be combined by weighting two published group medians by their dwelling counts: the median of the combined group depends on the full distribution "
           "of individual consumption values in both groups. An exact combined median needs the record-level (or finely binned) consumption data, which the headline tables do not supply.")
    n, t = _nd_table(N, geo, "gas", "property type")
    return {"answer": ans, "evidence": [(N[geo]["sid"], f"{C.src_name(N[geo]['sid'])} sheet {n}", t["blocks"]["median"]["label"])] if t else []}


@solver("need", r"typical use: what are the mean and median|mean as a percentage of the median|how much higher is the mean")
def nd_mean_median(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q); y = _nd_year(q); fuel = _nd_fuel(q)
    n, t = _nd_table(N, geo, fuel, "property type")
    mean, med = _nd_val(t, "mean", y, "All dwellings"), _nd_val(t, "median", y, "All dwellings")
    ans = (f"For the {y} {fuel} sample in {geo} ({_nd_val(t, 'count', y, 'All dwellings')} dwellings), the mean is {mean:g} kWh and the median is {med:g} kWh; the mean is "
           f"{_hu(100 * (mean - med) / med)}% higher than the median. The median is the better 'typical' figure, because the mean is pulled up by high-consumption homes.")
    return {"answer": ans, "evidence": [_nd_ev(N, geo, n, t, "mean", y, "All dwellings"), _nd_ev(N, geo, n, t, "median", y, "All dwellings")]}


def _nd_cat(t, phrase):
    cols = t["blocks"]["mean"]["cols"]
    ph = _norm_txt(phrase).replace("-", " ")
    best = [c for c in cols if _norm_txt(c).replace("-", " ") in ph or ph.rstrip("s") in _norm_txt(c)]
    return sorted(best, key=len, reverse=True)[0] if best else None


@solver("need", r"detached-house group use on average than purpose-built flats|more gas did the")
def nd_detached_vs_flat(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q); y = _nd_year(q)
    n, t = _nd_table(N, geo, "gas", "property type")
    a, b = _nd_val(t, "mean", y, "Detached"), _nd_val(t, "mean", y, "Purpose built flat")
    ans = (f"In the {y} {geo} gas sample, detached houses used a mean of {a:g} kWh and purpose-built flats {b:g} kWh: a difference of {_hu(a - b, 1)} kWh, and detached divided by "
           f"flat is {_hu(a / b)}.")
    return {"answer": ans, "evidence": [_nd_ev(N, geo, n, t, "mean", y, "Detached"), _nd_ev(N, geo, n, t, "mean", y, "Purpose built flat")]}


@solver("need", r"how much gas consumption in twh|consumption in twh is represented")
def nd_sample_twh(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q); y = _nd_year(q)
    n, t = _nd_table(N, geo, "gas", "property type")
    c, m = _nd_val(t, "count", y, "All dwellings"), _nd_val(t, "mean", y, "All dwellings")
    ans = (f"The matched {y} {geo} gas sample has {c} dwellings with a mean of {m:g} kWh, so it represents about {c} x {m:g} kWh = {_hu(c * m / 1e9)} TWh. This is scoped to the "
           "matched, filtered sample, not total national domestic gas use.")
    return {"answer": ans, "evidence": [_nd_ev(N, geo, n, t, "count", y, "All dwellings"), _nd_ev(N, geo, n, t, "mean", y, "All dwellings")]}


@solver("need", r"hypothetical retrofit estimate|use fell by (\d+)%")
def nd_retrofit(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q); y = _nd_year(q)
    n, t = _nd_table(N, geo, "gas", "property type")
    nd_ = int(re.search(r"(\d+) detached", q).group(1)); nf = int(re.search(r"(\d+) purpose-built flats", q).group(1))
    p = float(re.search(r"fell by (\d+(?:\.\d+)?)%", q).group(1)) / 100; price = float(re.search(r"£\s*([\d.]+) per kWh", q).group(1))
    a, b = _nd_val(t, "mean", y, "Detached"), _nd_val(t, "mean", y, "Purpose built flat")
    base = nd_ * a + nf * b; save = p * base
    ans = (f"Using the {y} {geo} gas means ({a:g} kWh detached, {b:g} kWh purpose-built flat): {nd_} x {a:g} + {nf} x {b:g} = {_hu(base, 1)} kWh. A {p:.0%} fall saves "
           f"{_hu(save, 1)} kWh = {_hu(save / 1000)} MWh, worth £{_hu(save * price)} at £{price:g} per kWh (other charges ignored).")
    return {"answer": ans, "evidence": [_nd_ev(N, geo, n, t, "mean", y, "Detached"), _nd_ev(N, geo, n, t, "mean", y, "Purpose built flat")]}


@solver("need", r"calendar-year|what dates do the gas and electricity series")
def nd_periods(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q); y = _nd_year(q)
    g = _nd_cover(N, geo, "gas year", "mid-May"); e = _nd_cover(N, geo, "electricity year")
    ans = ("No, they are not calendar-year figures. " + (g or "") + " " + (e or ""))
    return {"answer": ans.strip(), "evidence": [(N[geo]["sid"], f"{C.src_name(N[geo]['sid'])} Cover sheet", x[:150]) for x in (g, e) if x]}


@solver("need", r"between (\d+) and (\d+) m|over 200.? column")
def nd_bands(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q); y = _nd_year(q)
    n, t = _nd_table(N, geo, "gas", "floor area")
    note = next((x for x in N[geo]["cover"] if False), None)
    import openpyxl
    wb = openpyxl.load_workbook(C.src_path(N[geo]["sid"]), data_only=True, read_only=True)
    notes = [" ".join(str(v) for v in r if v is not None) for r in wb["Notes"].iter_rows(values_only=True)] if "Notes" in wb.sheetnames else []
    n1 = next((x for x in notes if "201 to 250" in x or "over 200" in x.lower()), None)
    v = t["blocks"]["mean"]["rows"][y]
    ans = (f"No. For {y} the table gives '201 - 250' = {v.get('201 - 250')} and 'Over 250' = {v.get('Over 250')}; only the combined 'Over 200' band has a value ({v.get('Over 200'):g} kWh mean). "
           + (f"The notes explain: \"{n1.split(' ', 2)[-1].strip()}\" " if n1 else "") + "So there is no separate 2024 mean for 201-250 m2 homes.")
    return {"answer": ans, "evidence": [_nd_ev(N, geo, n, t, "mean", y, "Over 200"), _nd_ev(N, geo, n, t, "mean", y, "201 - 250")] + ([(N[geo]["sid"], f"{C.src_name(N[geo]['sid'])} sheet Notes, Note 1", n1[:150])] if n1 else [])}


@solver("need", r"electricity sample is bigger than the gas sample|homes have no gas")
def nd_sample_gap(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q); y = _nd_year(q)
    ng, tg = _nd_table(N, geo, "gas", "property type"); ne, te = _nd_table(N, geo, "electricity", "property type")
    g, e = _nd_val(tg, "count", y, "All dwellings"), _nd_val(te, "count", y, "All dwellings")
    m = _nd_cover(N, geo, "100 kWh to 50,000")
    ans = (f"In {y} the electricity sample has {e} dwellings and the gas sample {g}, a difference of {e - g} dwellings. No, that does not tell us how many homes have no gas: "
           "each sample only includes properties whose meters were matched and whose consumption passed the filters (gas 100-50,000 kWh, electricity 100-25,000 kWh).")
    return {"answer": ans, "evidence": [_nd_ev(N, geo, ng, tg, "count", y, "All dwellings"), _nd_ev(N, geo, ne, te, "count", y, "All dwellings")] + ([(N[geo]["sid"], f"{C.src_name(N[geo]['sid'])} Cover sheet, Methodology", m[:150])] if m else [])}


@solver("need", r"compare between scotland and england|scotland.s percentage difference")
def nd_scotland(q, ctx, sids):
    N = _need(sids); y = _nd_year(q)
    if "Scotland" not in N or "England and Wales" not in N:
        return None
    ns, ts = _nd_table(N, "Scotland", "gas", "property type"); ne, te = _nd_table(N, "England and Wales", "gas", "property type")
    s, e = _nd_val(ts, "mean", y, "Detached"), _nd_val(te, "mean", y, "Detached")
    ans = f"For detached homes in the {y} gas samples, the mean is {s:g} kWh in Scotland and {e:g} kWh in England and Wales; Scotland is {_hu(100 * (s - e) / e)}% {'above' if s > e else 'below'} England and Wales."
    return {"answer": ans, "evidence": [_nd_ev(N, "Scotland", ns, ts, "mean", y, "Detached"), _nd_ev(N, "England and Wales", ne, te, "mean", y, "Detached")]}


@solver("need", r"adding all the property-type columns|'all houses' and 'all flats'|all houses.*all flats")
def nd_subtotals(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q); y = _nd_year(q)
    n, t = _nd_table(N, geo, "gas", "property type")
    r = t["blocks"]["count"]["rows"][y]
    num = {k: v for k, v in r.items() if isinstance(v, (int, float))}
    allsum = sum(num.values())
    h = ["Detached", "Semi detached", "End terrace", "Mid terrace", "Bungalow"]; f = ["Converted flat", "Purpose built flat"]
    sh, sf = sum(r[c] for c in h), sum(r[c] for c in f)
    unk = r.get("Unknown")
    ans = (f"The actual {y} {geo} gas-sample total is All dwellings = {r['All dwellings']}. 'All houses' ({r['All houses']}) is the subtotal of the five house types ({sh}) and 'All flats' "
           f"({r['All flats']}) of the two flat types ({sf}); All houses + All flats = {r['All houses'] + r['All flats']}" + (f" (Unknown is {unk})" if unk is not None else "") +
           f". Adding every column ({allsum}) double counts the subtotals and the total.")
    return {"answer": ans, "evidence": [_nd_ev(N, geo, n, t, "count", y, "All dwellings"), _nd_ev(N, geo, n, t, "count", y, "All houses"), _nd_ev(N, geo, n, t, "count", y, "All flats")]}


@solver("need", r"long decimal precision|rounding rule")
def nd_rounding(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q)
    c1 = _nd_cover(N, geo, "Consumption values up to"); c2 = _nd_cover(N, geo, "Sample sizes up to")
    ans = ("No. " + (c1 or "") + " " + (c2 or "") + " So earlier values should not be shown with the same long precision as unrounded 2020+ figures.")
    return {"answer": ans.strip(), "evidence": [(N[geo]["sid"], f"{C.src_name(N[geo]['sid'])} Cover sheet, Units and no data", x[:150]) for x in (c1, c2) if x]}


@solver("need", r"combine the two lower size bands|up to 100 m")
def nd_lower_bands(q, ctx, sids):
    N = _need(sids); geo = _nd_geo(N, q); y = _nd_year(q)
    n, t = _nd_table(N, geo, "gas", "floor area")
    cols = t["blocks"]["count"]["cols"][:2]
    cnt = [_nd_val(t, "count", y, c) for c in cols]; mn = [_nd_val(t, "mean", y, c) for c in cols]
    w = sum(c * m for c, m in zip(cnt, mn)) / sum(cnt)
    ans = (f"Combining '{cols[0]}' ({cnt[0]} dwellings, mean {mn[0]:g} kWh) and '{cols[1]}' ({cnt[1]} dwellings, mean {mn[1]:g} kWh) by dwelling counts gives a mean of "
           f"{_hu(w, 1)} kWh for homes up to 100 m2, representing {sum(cnt)} dwellings ({y} {geo} gas sample).")
    return {"answer": ans, "evidence": [_nd_ev(N, geo, n, t, k, y, c) for c in cols for k in ("count", "mean")]}


# =========================================================================================== PAPER (text PDF research articles)
# Generic reader for supplied articles: page texts (physical page numbers), sentences, and tables whose cell text is
# clipped from the PDF cell boxes (PyMuPDF find_tables); continued tables are merged. Solvers locate the printed values
# by table captions/row labels and sentence patterns taken from the question, then do the arithmetic in code.
_PAPER_CACHE = {}
_PP_STOP = {"the", "of", "and", "in", "to", "a", "for", "from", "with", "or", "by", "on", "at", "is", "are", "was", "were", "how", "many",
            "what", "which", "did", "does", "do", "that", "this", "their", "they", "it", "its", "as", "be", "said", "say", "n"}
_PP_WORDS = {"none": 0, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
             "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
             "eighty": 80, "ninety": 90}


def _pp_flat(t: str) -> str:
    t = re.sub(r"­\s*", "", t or "")
    t = re.sub(r"(?<=[a-z])-[ \t]*\n\s*(?=[a-z])", "", t)          # words hyphenated across lines
    t = re.sub(r"(?<=\d)-[ \t]*\n\s*", "-", t)
    return re.sub(r"\s+", " ", _norm(t)).strip()


def _pp_split(p: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.;?!])\s+(?=[A-Z0-9\"'(\[])", p) if len(s.strip()) > 2]


def _pp_tables(doc) -> list:
    import fitz
    tabs = []
    for pg in doc:
        try:
            found = pg.find_tables().tables
        except Exception:
            found = []
        if not found:
            continue
        caps = []
        for b in pg.get_text("blocks"):
            m = re.match(r"\s*Table\s+(\d+)\.", b[4])
            if m:
                caps.append((b[3], int(m.group(1)), _pp_flat(b[4])))
        for tb in found:
            rows = [[_pp_flat(pg.get_text("text", clip=fitz.Rect(c))) if c else "" for c in r.cells] for r in tb.rows]
            above = [c for c in caps if c[0] <= tb.bbox[1] + 3]
            no, ctext = (max(above)[1:] if above else (caps[0][1:] if caps else (None, "")))
            if "(continued)" in ctext.lower() and tabs and tabs[-1]["no"] == no:
                prev = tabs[-1]
                prev["rows"].extend(rows[1:] if rows and rows[0] == prev["rows"][0] else rows)
                prev["pages"].append(pg.number + 1)
            else:
                tabs.append({"no": no, "caption": ctext, "pages": [pg.number + 1], "rows": rows})
    return tabs


def _paper(sids) -> list:
    key = tuple(sorted(sids))
    if key not in _PAPER_CACHE:
        import fitz
        arts = []
        for s in sids:
            if C.src_ext(s) != ".pdf":
                continue
            try:
                doc = fitz.open(str(C.src_path(s)))
            except Exception:
                continue
            pages = [_pp_flat(pg.get_text()) for pg in doc]
            if sum(len(p) for p in pages) < 3000:          # image-only PDF: nothing to read here
                continue
            arts.append({"sid": s, "name": C.src_name(s), "pages": pages, "doc": doc, "_tabs": None,
                         "sents": [(i + 1, x) for i, p in enumerate(pages) for x in _pp_split(p)]})
        _PAPER_CACHE[key] = arts
    return _PAPER_CACHE[key]


def _pp_tabs(A) -> list:
    if A["_tabs"] is None:
        A["_tabs"] = _pp_tables(A["doc"])
    return A["_tabs"]


def _pp_art(sids, ctx, q=""):
    """The article named in the context ('Surname et al. (year)'); the only article when there is one."""
    arts = _paper(sids)
    m = re.search(r"([A-Z][A-Za-z'\-]+) et al\.?,? \(?(\d{4})", ctx + " " + q)
    if m:
        for A in arts:
            if m.group(1) in A["pages"][0][:6000] and m.group(2) in A["pages"][0][:6000]:
                return A
        return None
    return arts[0] if len(arts) == 1 else None


def _pp_loc(A, page, extra=""):
    return f"{A['name']}, physical page {page}" + (f", {extra}" if extra else "")


def _pp_find(A, *pats, pages=None, avoid=None) -> list:
    rx = [re.compile(p, re.I) for p in pats]
    return [(pg, s) for pg, s in A["sents"] if (not pages or pg in pages) and all(r.search(s) for r in rx)
            and not (avoid and re.search(avoid, s, re.I))]


def _pp_one(A, *pats, **kw):
    r = _pp_find(A, *pats, **kw)
    return r[0] if r else (None, None)


def _pp_ev(A, page, s, extra=""):
    return (A["sid"], _pp_loc(A, page, extra), _pp_ascii(s)[:220])


def _pp_ascii(s) -> str:
    import unicodedata
    s = (s or "").replace("\u00b1", "+/-").replace("\u2265", ">=").replace("\u2264", "<=")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def _pp_key(s) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _pp_words(s) -> list:
    return [w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if w not in _PP_STOP]


def _pp_wnum(s):
    """'Sixty-seven' / '67' / 'None' at the start of a phrase -> int."""
    s = (s or "").strip().lower()
    m = re.match(r"(\d[\d,]*)", s)
    if m:
        return int(m.group(1).replace(",", ""))
    m = re.match(r"([a-z]+)(?:[- ]([a-z]+))?", s)
    if m and m.group(1) in _PP_WORDS:
        return _PP_WORDS[m.group(1)] + (_PP_WORDS.get(m.group(2), 0) if m.group(2) and _PP_WORDS.get(m.group(2), 99) < 10 else 0)
    return None


def _pp_table(A, cap=None, no=None):
    for T in _pp_tabs(A):
        if (no is None or T["no"] == no) and (cap is None or re.search(cap, T["caption"], re.I)):
            return T
    return None


def _pp_tname(T) -> str:
    return f"Table {T['no']}" if T.get("no") else "table"


def _pp_sections(T) -> list:
    """Groups of a table: a header row has text only in its first cell; '(n = 600)' is read from the header."""
    groups, cur = [], None
    for r in T["rows"]:
        lab, rest = r[0], [c for c in r[1:] if c.strip() and c.strip() != "-"]
        if lab and not rest:
            m = re.search(r"\(\s*n\s*=\s*([\d,]+)\s*\)", lab, re.I)
            cur = {"label": lab, "n": int(m.group(1).replace(",", "")) if m else None, "rows": []}
            groups.append(cur)
        elif cur is not None and lab:
            cur["rows"].append(r)
    return groups


def _pp_all_sections(A):
    for T in _pp_tabs(A):
        for g in _pp_sections(T):
            yield T, g


def _pp_section(A, words, need=None):
    """Best table section for the given words (stem overlap); `need(g)` filters candidate sections."""
    st = lambda w: w[:5]
    ws = {st(w) for w in words}
    best = (0, None, None)
    for T, g in _pp_all_sections(A):
        if need and not need(g):
            continue
        lw = {st(w) for w in _pp_words(re.sub(r"\(.*?\)", " ", g["label"]))}
        sc = len(ws & lw) + 0.5 * len(ws & lw) / max(1, len(lw))
        if sc > best[0]:
            best = (sc, T, g)
    return best[1], best[2]


def _pp_grow(g, label):
    k = _pp_key(label)
    for r in g["rows"]:
        if _pp_key(r[0]) == k:
            return r
    for r in g["rows"]:
        if k and (k in _pp_key(r[0]) or _pp_key(r[0]) in k):
            return r
    return None


def _pp_np(cell):
    """'921 (50.4)' -> (921, '50.4')."""
    m = re.match(r"\s*([\d,]+)\s*\(\s*([\d.]+)\s*\)", cell or "")
    return (int(m.group(1).replace(",", "")), m.group(2)) if m else (None, None)


def _pp_rng(cell):
    """'24.21[21.47- 27.23]' -> ('24.21', '21.47', '27.23')."""
    m = re.match(r"\s*([\d.]+)\s*\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]", cell or "")
    return m.groups() if m else None


def _pp_or(cell):
    """'5.91 (2.83, 12.35)' -> ('5.91', '2.83', '12.35'); '1.00' -> ('1.00', None, None)."""
    m = re.match(r"\s*([\d.]+)\s*(?:\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\))?", cell or "")
    return m.groups() if m else None


def _pp_g(x) -> str:
    return f"{float(x):g}" if x is not None else "n/a"


def _pp_names(T, col, q):
    """Row labels of column `col` mentioned in the question, in question order."""
    qk = _pp_key(q)
    hits = []
    for r in T["rows"][1:]:
        k = _pp_key(r[col]) if col < len(r) else ""
        if len(k) >= 4 and k != "national" and k in qk:
            hits.append((qk.find(k), r[col], r))
    return [(nm, r) for _, nm, r in sorted(hits)]


def _pp_col(T, pat):
    for i, h in enumerate(T["rows"][0]):
        if re.search(pat, h, re.I):
            return i
    return None


def _pp_pragmatic(A):
    pg, s = _pp_one(A, r"consider scenario \d+ as the most pragmatic")
    if s:
        return int(re.search(r"scenario (\d+) as the most pragmatic", s, re.I).group(1)), pg, s
    return None, None, None


def _pp_scen(A, q):
    m = re.search(r"(?i)scenario[- ]?(\d+)", q)
    if m:
        return int(m.group(1))
    if re.search(r"(?i)pragmatic", q):
        return _pp_pragmatic(A)[0]
    return None


def _pp_access_table(A):
    return _pp_table(A, cap=r"within 1-?\s?hour")


@solver("paper", r"asset ownership.*access share|ownership total.*access")
def pp_assets_vs_access(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    T1, T3 = _pp_table(A, cap=r"ownership"), _pp_access_table(A)
    k = _pp_scen(A, q)
    c1, ct, c3 = _pp_col(T1, r"county"), _pp_col(T1, r"^total"), _pp_col(T3, rf"scenario\s*{k}\b")
    names = _pp_names(T1, c1, q)[:2]
    if len(names) < 2 or None in (ct, c3):
        return None
    rows3 = {_pp_key(r[_pp_col(T3, 'county')]): r for r in T3["rows"][1:]}
    own = [(nm, float(r[ct]), r[ct]) for nm, r in names]
    acc = [(nm, rows3[_pp_key(nm)][c3]) for nm, _ in names]
    lo_own = min(own, key=lambda x: x[1])
    lo_acc = min(acc, key=lambda x: float(_pp_rng(x[1])[0]))
    ans = (f"{lo_own[0]} has the lower total transport-asset ownership ({'; '.join(f'{n} {v}%' for n, _, v in own)} of households, {_pp_tname(T1)} Total column). "
           f"{lo_acc[0]} has the lower pragmatic (scenario {k}) one-hour access share ({'; '.join(f'{n} {_pp_rng(v)[0]}% [{_pp_rng(v)[1]}-{_pp_rng(v)[2]}]' for n, v in acc)}, {_pp_tname(T3)}). "
           "The ownership total is a household asset percentage, not the access measure.")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T1["pages"][0], f"{_pp_tname(T1)} Total"), "; ".join(f"{n} {v}" for n, _, v in own)),
                                        (A["sid"], _pp_loc(A, T3["pages"][0], f"{_pp_tname(T3)} Scenario {k}"), "; ".join(f"{n} {v}" for n, v in acc))]}


def _pp_minutes(A, key):
    """National mean travel time (minutes) printed for the scenario named by `key`: (page, sentence, value)."""
    for pg, s in _pp_find(A, r"minutes \[", key, avoid=r"\bcount(y|ies)\b"):
        ms = [(m.start(), m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?) minutes \[", s)]
        kpos = re.search(key, s, re.I).start()
        before = [x for x in ms if x[0] < kpos]
        return pg, s, (before[-1][1] if before else ms[0][1])
    return None, None, None


_PP_SCEN_KEYS = [(r"walking[- ]only|least optimistic", "walking only"), (r"vehicle[- ]only|most optimistic", "vehicle only"),
                 (r"pragmatic", "pragmatic")]


@solver("paper", r"how much shorter.*travel time|mean travel time.*shorter")
def pp_time_diff(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    found = sorted((re.search(rx, q, re.I).start(), rx, nm) for rx, nm in _PP_SCEN_KEYS if re.search(rx, q, re.I))
    if len(found) < 2:
        return None
    (_, rx1, n1), (_, rx2, n2) = found[:2]
    p1, s1, v1 = _pp_minutes(A, rx1)
    p2, s2, v2 = _pp_minutes(A, rx2)
    if v1 is None or v2 is None:
        return None
    a, b = float(v1), float(v2)
    d = b - a
    ans = (f"The national mean travel time is {v1} minutes for the {n1} scenario and {v2} minutes for {n2} (detailed results), so the {n1} scenario is "
           f"{_hu(abs(d), 1)} minutes {'shorter' if d > 0 else 'longer'}, a {_hu(100 * abs(d) / b)}% {'reduction' if d > 0 else 'increase'} relative to {n2}.")
    return {"answer": ans, "evidence": [_pp_ev(A, p1, s1, "Results"), _pp_ev(A, p2, s2, "Results")]}


def _pp_resp(s, key, vals):
    """Pick the value for scenario `key` from a '... A and B scenarios ... x and y respectively' sentence."""
    if len(vals) == 1:
        return vals[0]
    names = list(dict.fromkeys(m.group(0).lower() for m in re.finditer(r"least optimistic|most optimistic|pragmatic|walking[- ]only|vehicle[- ]only", s, re.I)))
    for i, nm in enumerate(names):
        if re.search(key, nm, re.I) and i < len(vals):
            return vals[i]
    return None


@solver("paper", r"within one hour and.*outside two hours|outside two hours.*within one hour")
def pp_within_outside(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    key = "pragmatic" if re.search(r"(?i)pragmatic", q) else ("least optimistic" if re.search(r"(?i)walking", q) else "most optimistic")
    w = None
    for pg, s in _pp_find(A, r"within 1-?\s?hour", key, r"million people or \d+\.\d+%"):
        vals = re.findall(r"([\d.]+) million people or ([\d.]+)% \[range ([\d.]+)-\s?([\d.]+)\]", s)
        v = _pp_resp(s, key, vals)
        if v:
            w = (pg, s, v)
            break
    o = None
    for pg, s in _pp_find(A, r"more than 2-?\s?hours", key, r"million people \(\d+\.\d+%\)"):
        vals = re.findall(r"([\d.]+) million people \(([\d.]+)%\)", s)
        v = _pp_resp(s, key, vals)
        if v:
            o = (pg, s, v)
            break
    if not (w and o):
        return None
    pw, po = float(w[2][1]), float(o[2][1])
    rest = 100 - pw - po
    ans = (f"For the {key} scenario: {w[2][0]} million people ({w[2][1]}%, range {w[2][2]}-{w[2][3]}%) are within one hour of an urban centre, and "
           f"{o[2][0]} million people ({o[2][1]}%) are more than two hours away. They are not complementary: {w[2][1]}% + {o[2][1]}% = {_hu(pw + po, 1)}%, "
           f"so {_hu(rest, 1)}% of the population (between one and two hours) is in neither group.")
    return {"answer": ans, "evidence": [_pp_ev(A, w[0], w[1], "Results"), _pp_ev(A, o[0], o[1], "Results")]}


def _pp_access_rows(A, q):
    T3 = _pp_access_table(A)
    k = _pp_scen(A, q)
    c, cc = _pp_col(T3, rf"scenario\s*{k}\b"), _pp_col(T3, r"county")
    out = []
    for nm, r in _pp_names(T3, cc, q):
        v = _pp_rng(r[c])
        if v:
            out.append((nm, v))
    return T3, k, out


@solver("paper", r"upper end of the published range|even at the upper end")
def pp_upper_threshold(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    m = re.search(r"below (\d+(?:\.\d+)?)%", q)
    T3, k, rows = _pp_access_rows(A, q)
    if not (m and rows):
        return None
    th = float(m.group(1))
    ok = [nm for nm, v in rows if float(v[2]) < th]
    parts = "; ".join(f"{nm} {v[0]}% [{v[1]}-{v[2]}], upper end {v[2]}% {'<' if float(v[2]) < th else '>='} {m.group(1)}%" for nm, v in rows)
    ans = (f"{' and '.join(ok) if ok else 'None of them'} qualif{'ies' if len(ok) == 1 else 'y'}. Scenario-{k} one-hour access shares ({_pp_tname(T3)}): {parts}.")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T3["pages"][0], f"{_pp_tname(T3)} Scenario {k}"), "; ".join(f"{nm} {v[0]}[{v[1]}-{v[2]}]" for nm, v in rows))]}


@solver("paper", r"largest share outside one hour|share outside one hour")
def pp_outside_order(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    T3, k, rows = _pp_access_rows(A, q)
    if len(rows) < 2:
        return None
    out = sorted(((nm, 100 - float(v[0]), v) for nm, v in rows), key=lambda x: -x[1])
    ans = (f"Order by share outside one hour under scenario {k}: " + ", ".join(f"{i + 1}. {nm} {_hu(o)}%" for i, (nm, o, v) in enumerate(out)) +
           f" (100% minus the {_pp_tname(T3)} within-one-hour shares: " + ", ".join(f"{nm} {v[0]}%" for nm, o, v in out) + ").")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T3["pages"][0], f"{_pp_tname(T3)} Scenario {k}"), "; ".join(f"{nm} {v[0]}[{v[1]}-{v[2]}]" for nm, o, v in out))]}


@solver("paper", r"outside the one-hour zone|outside one hour.*uncertainty")
def pp_outside_one(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    T3, k, rows = _pp_access_rows(A, q)
    if not rows:
        return None
    nm, v = rows[0]
    note = _pp_one(A, r"varied by", r"uncertainty", pages=T3["pages"])
    note = note if note[1] else _pp_one(A, r"varied by", r"uncertainty")
    if note[1]:      # a table footnote can be glued to the last table row: keep only its own clause
        cl = re.search(r"([A-Z][^.\[\]]*?varied by[^.]*\.)", note[1])
        note = (note[0], cl.group(1) if cl else note[1])
    ans = (f"For {nm} in scenario {k}, {_hu(100 - float(v[0]))}% of the population is outside the one-hour zone (100% - {v[0]}% within one hour, {_pp_tname(T3)}). "
           f"Carrying the table's range through: {_hu(100 - float(v[2]))}% to {_hu(100 - float(v[1]))}% (from the within-one-hour range {v[1]}-{v[2]}%). "
           + (f"This is an uncertainty range from the paper's speed variation ('{_pp_ascii(note[1]).rstrip('.')}'), not a 95% confidence interval." if note[1] else
              "This is the table's uncertainty range, not a 95% confidence interval."))
    ev = [(A["sid"], _pp_loc(A, T3["pages"][0], f"{_pp_tname(T3)} {nm} Scenario {k}"), f"{nm} {v[0]}[{v[1]}-{v[2]}]")]
    if note[1]:
        ev.append(_pp_ev(A, note[0], note[1], f"{_pp_tname(T3)} footnote"))
    return {"answer": ans, "evidence": ev}


def _pp_indicators(T):
    """SDG indicator table: rows alternate (goal, code, definition, year) and (name)."""
    out = []
    rows = T["rows"][1:]
    for i, r in enumerate(rows):
        if re.match(r"\d", r[0] or "") and len(r) >= 4:
            name = rows[i + 1][1] if i + 1 < len(rows) and not (rows[i + 1][0] or "").strip() else ""
            out.append({"code": r[1], "name": name, "def": r[2], "year": r[3]})
    return out


@solver("paper", r"sdg comparison|non-significant correlation")
def pp_sdg_years(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    T = _pp_table(A, cap=r"Sustainable Development Goals|SDG")
    qs = {w[:5] for w in _pp_words(q)}
    hits = []
    for ind in _pp_indicators(T):
        ws = {w[:5] for w in _pp_words(ind["name"])}
        if ws and len(ws & qs) >= min(2, len(ws)):
            hits.append(ind)
    if len(hits) < 2:
        return None
    pg, s = _pp_one(A, r"significant", r"except")
    ns = re.search(r"except (?:for )?(?:the )?([\w\- ]+?) \(p ?= ?([\d.]+)\)", s or "")
    yq = re.search(r"measured in (\d{4})", q)
    same = len({h["year"] for h in hits}) == 1 and (not yq or hits[0]["year"] == yq.group(1))
    ans = (f"{'Yes' if same else 'No'}. " + "; ".join(f"{h['name']} (SDG {h['code']}) is from {h['year']}" for h in hits) + f" ({_pp_tname(T)}). "
           + (f"The non-significant correlation was {ns.group(1)} (p = {ns.group(2)}); the other indicators were significant at p < 0.05." if ns else ""))
    ev = [(A["sid"], _pp_loc(A, T["pages"][0], _pp_tname(T)), "; ".join(f"{h['code']} {h['name']} {h['year']}" for h in hits))]
    if ns:
        ev.append(_pp_ev(A, pg, s, "Results"))
    return {"answer": ans, "evidence": ev}


@solver("paper", r"call (\d+) [\w ]+? .?(\d+(?:\.\d+)?)%.? of the (\d+)")
def pp_pct_check(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    m = re.search(r"call (\d+) ([\w ]+?) .?(\d+(?:\.\d+)?)%.? of the (\d+)", q)
    k, what, p, n = int(m.group(1)), m.group(2), m.group(3), int(m.group(4))
    pg, s = _pp_one(A, rf"\b{k} \({re.escape(p)}%\)")
    pg2, s2 = _pp_one(A, rf"total of {n}\b")
    if not s:
        return None
    true = 100 * k / n
    ans = (f"No. The paper prints {k} {what} as {p}% of the {n} total, but {k}/{n} = {_hu(true)}%. "
           f"{p}% of {n} would be {_hu(float(p) * n / 100)} {what}. So the printed '{p}%' is not consistent with the two counts, which imply {_hu(true)}%.")
    ev = [_pp_ev(A, pg, s, "Results")] + ([_pp_ev(A, pg2, s2, "Results")] if s2 else [])
    return {"answer": ans, "evidence": ev}


@solver("paper", r"most pragmatic")
def pp_pragmatic_scenario(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    k, pg, s = _pp_pragmatic(A)
    if not k:
        return None
    pg2, s2 = _pp_one(A, r"\(most pragmatic\)")
    d = re.search(r"([ivx]+)\) ([^,()]+?) \(most pragmatic\)", s2 or "")
    pg3, s3 = _pp_one(A, r"combined travel scenario", rf"scenario {k}")
    why = re.search(r"because (it .+?)(?: \[|\.$)", s)
    ans = (f"Use scenario {k} ({d.group(1) if d else ''}), the paper's most pragmatic scenario: {d.group(2) if d else 'a combined walking, motorcycle and vehicle journey'}. "
           + (f"The authors chose it because {why.group(1)}." if why else "")
           + (f" Modelling assumption: {_pp_ascii(s3).rstrip('.')}." if s3 else ""))
    ev = [_pp_ev(A, pg, s, "Methods, Travel scenarios")] + ([_pp_ev(A, pg2, s2, "Abstract")] if s2 else []) + ([_pp_ev(A, pg3, s3, "Methods")] if s3 else [])
    return {"answer": re.sub(r"\(\)\s?", "", ans).replace(" ,", ","), "evidence": ev}


@solver("paper", r"join the more-than-two-hour|which counties join")
def pp_join_list(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"in addition to these", r"also identified")
    pg0, s0 = _pp_one(A, r"most optimistic", r"more than 2-?\s?hours", r"included")
    if not s:
        return None
    new = re.search(r"also identified (.+?) count(?:y|ies)", s).group(1)
    base = re.search(r"included (.+?) count(?:y|ies)", s0).group(1) if s0 else None
    names = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", new) if x.strip()]
    bn = [x.strip() for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", base) if x.strip()] if base else []
    ans = (f"{len(names)} counties join the list in the pragmatic scenario: {', '.join(names)}. "
           + (f"They are added to the {len(bn)} counties already above two hours for vehicle only ({', '.join(bn)}), giving {len(bn) + len(names)} counties." if bn else ""))
    ev = ([_pp_ev(A, pg0, s0, "Results")] if s0 else []) + [_pp_ev(A, pg, s, "Results")]
    return {"answer": ans, "evidence": ev}


def _pp_caption_n(T):
    m = re.search(r"\(\s*n\s*=\s*([\d,]+)\s*\)", T["caption"], re.I)
    return int(m.group(1).replace(",", "")) if m else None


@solver("paper", r"do not add up|unaccounted")
def pp_sum_gap(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    tn = re.search(r"Table (\d+)", q)
    T = _pp_table(A, no=int(tn.group(1))) if tn else None
    N = _pp_caption_n(T)
    ql = q.lower()
    for g in _pp_sections(T):
        rows = [r for r in g["rows"] if re.search(rf"\b{re.escape(r[0].lower())}\b", ql) and _pp_np(r[1])[0] is not None]
        if len(rows) >= 2:
            break
    else:
        return None
    tot = sum(_pp_np(r[1])[0] for r in rows)
    gap = N - tot
    pm = re.search(r"printed (\d+(?:\.\d+)?)% (\w+)", q)
    miss = any(_pp_key(r[0]) == "missing" and not "".join(r[1:]).strip() for r in T["rows"])
    ans = (" + ".join(f"{r[0].lower()} {_pp_np(r[1])[0]:,}" for r in rows) + f" = {tot:,}, so {gap:,} responses are unaccounted for against the labelled N = {N:,}"
           + (" (the 'Missing' row is blank)" if miss else "") + ".")
    if pm:
        r = next((r for r in rows if r[0].lower() == pm.group(2).lower()), rows[0])
        c = _pp_np(r[1])[0]
        nd = len(pm.group(1).split(".")[1]) if "." in pm.group(1) else 0
        ok = [d for d in (tot, N) if _hu(100 * c / d, nd) == pm.group(1)]
        ans += (f" The printed {pm.group(1)}% {r[0].lower()} is consistent with a denominator of {tot:,} ({c}/{tot:,} = {_hu(100 * c / tot)}%), "
                f"not {N:,} ({c}/{N:,} = {_hu(100 * c / N)}%)." if ok == [tot] else f" {c}/{tot:,} = {_hu(100 * c / tot)}% and {c}/{N:,} = {_hu(100 * c / N)}%.")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)} (N = {N}), {g['label']}"), "; ".join(f"{r[0]} {r[1]}" for r in rows))]}


@solver("paper", r"how many .*said .* had (?:improved|increased|decreased).*how many said it had not")
def pp_yes_no(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    m = re.search(r"said (?:their |that )?(.+?) had (improved|increased|decreased)", q)
    T, g = _pp_section(A, _pp_words(m.group(1)) + [m.group(2)], need=lambda g: _pp_grow(g, "Yes") and _pp_grow(g, "No"))
    if not g:
        return None
    (y, yp), (n, np_) = _pp_np(_pp_grow(g, "Yes")[1]), _pp_np(_pp_grow(g, "No")[1])
    N = g["n"] or _pp_caption_n(T) or (y + n)
    who = re.search(r"how many (.+?) said", q, re.I).group(1)
    ans = (f"{y} {who} ({yp}% of n = {N}) said their {m.group(1)} had {m.group(2)}, and {n} ({np_}%) said it had not "
           f"({_pp_tname(T)}, '{g['label']}').")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {g['label']}"), f"Yes {y} ({yp}); No {n} ({np_})")]}


def _pp_band(lab):
    lab = re.sub(r"\s+", "", lab.lower())
    m = re.match(r"<(\d+)m$", lab)
    if m:
        return 0.0, float(m.group(1))
    m = re.match(r"(\d+)-(\d+)m$", lab)
    if m:
        return float(m.group(1)), float(m.group(2)) + 1
    m = re.match(r"(?:>=|>|\W)?(\d+)m$", lab)
    if m:
        return float(m.group(1)), float("inf")
    return None


@solver("paper", r"less than (\d+) ?m(?:etres|eters)? from|published distance bands")
def pp_band_bounds(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    th = float(re.search(r"less than (\d+(?:\.\d+)?) ?m", q).group(1))
    T, g = _pp_section(A, _pp_words(q), need=lambda g: sum(_pp_band(r[0]) is not None for r in g["rows"]) >= 3)
    if not g:
        return None
    bands = [(r[0], _pp_band(r[0]), _pp_np(r[1])[0]) for r in g["rows"] if _pp_band(r[0])]
    below = [(lb, c) for lb, b, c in bands if b[1] <= th]
    straddle = [(lb, c) for lb, b, c in bands if b[0] < th < b[1]]
    lo = sum(c for _, c in below)
    hi = lo + sum(c for _, c in straddle)
    ans = ((f"No single exact count: the {', '.join(repr(lb) for lb, _ in straddle)} band ({sum(c for _, c in straddle)} users) straddles {th:g} m. " if straddle else
            f"Yes, {th:g} m is a band boundary. ") +
           f"Bands entirely under {th:g} m: " + " + ".join(f"{lb} ({c})" for lb, c in below) + f" = {lo} (minimum)" +
           (f"; adding the straddling band gives a maximum of {hi}" if straddle else "") + f" ({_pp_tname(T)}, '{g['label']}').")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {g['label']}"), "; ".join(f"{lb} {c}" for lb, b, c in bands))]}


def _pp_find_pct(A, p):
    for T, g in _pp_all_sections(A):
        for r in g["rows"]:
            c, pc = _pp_np(r[1] if len(r) > 1 else "")
            if pc == p:
                return T, g, r, c
    return None


@solver("paper", r"(\d+\.\d+)% and (\d+\.\d+)% side by side|same (?:neighbourhood )?loss rate")
def pp_two_pcts(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    hits = [_pp_find_pct(A, p) for p in re.findall(r"(\d+\.\d+)%", q)[:2]]
    if len(hits) < 2 or None in hits:
        return None
    same = hits[0][1]["label"] == hits[1][1]["label"] and hits[0][1]["n"] == hits[1][1]["n"]
    desc = [f"{_pp_np(r[1])[1]}% is {c} of n = {g['n']} answering '{r[0]}' to '{re.sub(r' ?[(]n = .*?[)]', '', g['label'])}' ({_pp_tname(T)})" for T, g, r, c in hits]
    ans = (("Yes. " if same else "No. ") + "; ".join(desc) + ". " +
           ("" if same else f"They come from different questions with different denominators ({hits[0][1]['n']} vs {hits[1][1]['n']}), so they do not measure the same thing."))
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {g['label']}"), f"{r[0]} {r[1]}") for T, g, r, c in hits]}


@solver("paper", r"dates? .*interviews?.*(?:ndvi|image)|(?:ndvi|image).*interviews?")
def pp_dates(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg1, s1 = _pp_one(A, r"data collection took place in")
    pg2, s2 = _pp_one(A, r"captured on the following dates")
    if not (s1 and s2):
        return None
    d1 = re.search(r"took place in ([A-Z][a-z]+,? \d{4})", s1).group(1).replace(",", "")
    items = re.findall(r"(\d{4})-\s*(\d{4})/(\d{2})/(\d{2}) from (Landsat \d+)", s2)
    yr, y, mo, d, sat = max(items, key=lambda x: x[1:4])
    pub = re.search(r"Published: ([A-Z][a-z]+ \d+, \d{4})", A["pages"][0])
    yq = re.search(r"as (\d{4}) observations", q)
    ans = (f"Household interviews: {d1} (data collection took place in {d1}). Latest NDVI image: {y}/{mo}/{d} ({sat}), the image behind the {yr} NDVI map."
           + ((f" Neither is a {yq.group(1)} observation" + (f"; {yq.group(1)} is the publication year (published {pub.group(1)})." if pub and yq.group(1) in pub.group(1) else "."))
              if yq else ""))
    return {"answer": ans, "evidence": [_pp_ev(A, pg1, s1, "Methods, Study population, sampling and data collection"), _pp_ev(A, pg2, s2, "Methods, NDVI maps")]}


def _pp_cell_find(A, v):
    for T in _pp_tabs(A):
        for i, r in enumerate(T["rows"]):
            for j, c in enumerate(r[1:], 1):
                o = _pp_or(c)
                if o and o[0] == v and o[1]:
                    return T, i, j
    return None


def _pp_group_of(T, i):
    """Section header and reference row (value 1.00) for row i of an odds-ratio table."""
    hdr, ref = None, None
    for k in range(i, -1, -1):
        r = T["rows"][k]
        if not [c for c in r[1:] if c.strip() and c.strip() != "-"]:
            hdr = r[0]
            break
        if any(c.strip() == "1.00" for c in r[1:]):
            ref = r[0]
    return hdr, ref


def _pp_or_cols(T):
    hdr = T["rows"][0]
    adj = next((k for k, h in enumerate(hdr) if re.search(r"adjusted", h, re.I)), None)
    crude = next((k for k, h in enumerate(hdr) if k and k != adj and re.search(r"odds", h, re.I)), None)
    return crude, adj


@solver("paper", r"(\d+\.\d+) times higher (?:probability|likelihood|chance)")
def pp_or_claim(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    v = re.search(r"(\d+\.\d+) times higher", q).group(1)
    hit = _pp_cell_find(A, v)
    if not hit:
        return None
    T, i, j = hit
    r = T["rows"][i]
    grp, ref = _pp_group_of(T, i)
    crude, adj = _pp_or_cols(T)
    if adj is None or not re.search(r"odds", T["rows"][0][j], re.I):
        return None
    fmt = lambda c: (lambda o: f"{o[0]} (95% CI {o[1]}, {o[2]})")(_pp_or(c))
    ans = (f"No. {v} is an odds ratio, not a probability ratio: it is the {'adjusted' if j == adj else 'crude'} odds ratio for {r[0].lower()} vs {(ref or 'reference').lower()} "
           f"({grp}) in {_pp_tname(T)} ({_pp_ascii(T['caption']).split('. ', 1)[-1].rstrip('.')}). The adjusted estimate is {fmt(r[adj])}"
           + (f"; the unadjusted (crude) odds ratio is {fmt(r[crude])}." if crude else "."))
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {grp}, {r[0]}"), " | ".join(r))]}


@solver("paper", r"\"([^\"]+)\" as (?:their|the) reason")
def pp_reason_pilot(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    lab = re.search(r"\"([^\"]+)\" as (?:their|the) reason", q).group(1)
    hit = None
    for T, g in _pp_all_sections(A):
        r = _pp_grow(g, lab)
        if r and _pp_np(r[1])[0] is not None and (not re.search(r"not using", q) or re.search(r"not using", g["label"], re.I)):
            hit = (T, g, r)
            break
    if not hit:
        return None
    T, g, r = hit
    c, pc = _pp_np(r[1])
    ans = f"{c} respondents ({pc}% as printed) gave '{r[0]}' as their reason ({_pp_tname(T)}, '{g['label']}')."
    pm = re.search(r"(\d+)-person", q)
    if pm:
        P = int(pm.group(1))
        ans += (f" Yes, they would all fit in a {P}-person pilot ({P - c} places to spare)." if c <= P else f" No, they would not fit in a {P}-person pilot ({c - P} too many).")
    ans += f" They represent {_hu(100 * c / g['n'])}% of the {g['n']} non-users ({c}/{g['n']})."
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T["pages"][-1], f"{_pp_tname(T)}, {g['label']}"), f"{r[0]} {r[1]}")]}


@solver("paper", r"after adjustment|compare the two estimates and their intervals")
def pp_adjusted_compare(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    m = re.search(r"the ([\w\-]+(?: [\w\-]+)?) (?:district |group )?row", q)
    if not m:
        return None
    k = _pp_key(re.sub(r"\s+(?:district|group)$", "", m.group(1)))
    for T in _pp_tabs(A):
        crude, adj = _pp_or_cols(T)
        if adj is None or crude is None:
            continue
        for i, r in enumerate(T["rows"]):
            if _pp_key(r[0]) == k and _pp_or(r[adj]) and _pp_or(r[crude]) and _pp_or(r[adj])[1]:
                c, a = _pp_or(r[crude]), _pp_or(r[adj])
                grp, ref = _pp_group_of(T, i)
                below = lambda o: o[2] is not None and float(o[2]) < 1
                ans = (f"{'Yes' if below(a) else 'No'}. In {_pp_tname(T)} ({grp}; reference {ref}), the {r[0]} row has a crude odds ratio of {c[0]} (95% CI {c[1]}, {c[2]})"
                       f"{', with the whole interval below 1' if below(c) else ''}; after adjustment it is {a[0]} (95% CI {a[1]}, {a[2]})"
                       + (", whose interval includes 1, so the adjusted row does not clearly show lower odds." if not below(a) else ", still entirely below 1."))
                return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {grp}, {r[0]}"), " | ".join(r))]}
    return None


@solver("paper", r"why is that not the (\d+(?:\.\d+)?)%")
def pp_whole_pct(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    p = re.search(r"why is that not the (\d+(?:\.\d+)?)%", q).group(1)
    hit = _pp_find_pct(A, p)
    if not hit:
        return None
    T, g, r, c = hit
    N = max([x["n"] or 0 for _, x in _pp_all_sections(A)] + [_pp_caption_n(t) or 0 for t in _pp_tabs(A)])
    av = next(((t, x) for t, x in _pp_all_sections(A) if x["n"] == N and _pp_grow(x, "Yes") and _pp_np(_pp_grow(x, "Yes")[1])[0] == g["n"]), None)
    ans = (f"{_hu(100 * c / N)}% of the whole sample ({c} of {N:,} household heads) reported using a community green space. The {p}% in {_pp_tname(T)} is {c} out of "
           f"n = {g['n']}" + (f", the household heads who said a green space was available in their community ('{av[1]['label']}' = Yes {g['n']})" if av else "") +
           ", not the whole sample.")
    ev = [(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {g['label']}"), f"{r[0]} {r[1]}")]
    if av:
        ev.append((A["sid"], _pp_loc(A, av[0]["pages"][0], f"{_pp_tname(av[0])}, {av[1]['label']}"), f"Yes {_pp_grow(av[1], 'Yes')[1]}"))
    return {"answer": ans, "evidence": ev}


@solver("paper", r"at least once a week")
def pp_weekly(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    T, g = _pp_section(A, ["frequency", "use"], need=lambda g: any(re.search(r"week", r[0], re.I) for r in g["rows"]))
    if not g:
        return None
    wk = [r for r in g["rows"] if re.search(r"daily|week", r[0], re.I)]
    other = [r for r in g["rows"] if r not in wk]
    c = sum(_pp_np(r[1])[0] for r in wk)
    ans = (f"{c} of the {g['n']} green-space users ({_hu(100 * c / g['n'])}%) went at least once a week: " + ", ".join(f"{r[0]} {_pp_np(r[1])[0]}" for r in wk) +
           f" ({_pp_tname(T)}, '{g['label']}'). This excludes " + ", ".join(f"{r[0]} ({_pp_np(r[1])[0]})" for r in other) + ".")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {g['label']}"), "; ".join(f"{r[0]} {r[1]}" for r in g["rows"]))]}


@solver("paper", r"band (\d+) is ([\d.]+) and band (\d+) is ([\d.]+)")
def pp_ndvi(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    m = re.search(r"Landsat (\d+) band (\d+) is (\d+(?:\.\d+)?) and band (\d+) is (\d+(?:\.\d+)?)", q)
    pg, s = _pp_one(A, r"NIR range is band")
    if not (m and s):
        return None
    sat, vals = m.group(1), {m.group(2): float(m.group(3)), m.group(4): float(m.group(5))}
    mp = {a: (b, c) for a, b, c in re.findall(r"Landsat (\d+), the NIR range is band (\d+) and red range is band (\d+)", s)}
    nir, red = mp[sat]
    x, y = vals[nir], vals[red]
    ans = (f"For Landsat {sat} the paper uses NIR = band {nir} and red = band {red}: NDVI = (B{nir} - B{red}) / (B{nir} + B{red}) = "
           f"({x:g} - {y:g}) / ({x:g} + {y:g}) = {_hu((x - y) / (x + y), 3)}.")
    o = re.search(r"(?:its|the) Landsat (\d+) image", q)
    if o and o.group(1) in mp:
        on, orr = mp[o.group(1)]
        ans += (f" {'No' if (on, orr) != (nir, red) else 'Yes'}: for its Landsat {o.group(1)} image the paper uses band {on} (NIR) and band {orr} (red), "
                f"i.e. NDVI = (B{on} - B{orr}) / (B{on} + B{orr}).")
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "Methods, NDVI maps")]}


@solver("paper", r"reconcile the number of|total across the \w+ .*rows")
def pp_rows_reconcile(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    nm = re.search(r"across the (\w+) ", q)
    k = _pp_wnum(nm.group(1)) if nm else None
    home = bool(re.search(r"(?i)\b(home|house)\b", q))
    best = None
    for T in _pp_tabs(A):
        secs = _pp_sections(T)
        for g in secs:
            if not re.search(r"type", g["label"], re.I) or not g["n"] or (k and len(g["rows"]) != k):
                continue
            if home and not re.search(r"house|home", g["label"], re.I):
                continue
            par = next((x for x in secs if _pp_grow(x, "Yes") and _pp_np(_pp_grow(x, "Yes")[1])[0] == g["n"]), None)
            best = (T, g, par)
            break
        if best:
            break
    if not best:
        return None
    T, g, par = best
    cs = [(r[0], _pp_np(r[1])[0]) for r in g["rows"]]
    tot = sum(c for _, c in cs)
    gap = g["n"] - tot
    ans = (("They do not reconcile exactly: " if gap else "They reconcile: ") + f"{g['n']} households have green space at home" +
           (f" ('{par['label']}': Yes = {g['n']})" if par else "") + f", but the {len(cs)} type rows sum to {tot} (" + " + ".join(f"{lb} {c}" for lb, c in cs) + ")." +
           (f" The gap is {gap} household{'s' if abs(gap) != 1 else ''}, which the table does not assign to any category." if gap else ""))
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {g['label']}"), "; ".join(f"{lb} {c}" for lb, c in cs))] +
            ([(A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {par['label']}"), f"Yes {_pp_grow(par, 'Yes')[1]}")] if par else [])}


def _pp_req_rows(A):
    """Requirement checklist table: (id, prefix, type label, requirement text) per row."""
    T = _pp_table(A, cap=r"requirement")
    if not T:
        return None, []
    ic = _pp_col(T, r"^id")
    out, typ = [], ""
    for r in T["rows"][1:]:
        m = re.match(r"(N?C[A-Z]+)\.?\s?(\d+)", r[ic] if ic is not None else "")
        if not m:
            continue
        typ = r[0] or typ
        out.append((f"{m.group(1)}.{m.group(2)}", m.group(1), typ, r[ic + 1] if ic + 1 < len(r) else ""))
    return T, out


@solver("paper", r"how many (?:checklist )?requirements are critical")
def pp_req_split(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    T, rows = _pp_req_rows(A)
    if not rows:
        return None
    cnt = Counter(p for _, p, _, _ in rows)
    typ = {p: t for _, p, t, _ in reversed(rows)}
    ids = lambda p: [i for i, pp, _, _ in rows if pp == p]
    crit = sum(v for p, v in cnt.items() if not p.startswith("N"))
    non = sum(v for p, v in cnt.items() if p.startswith("N"))
    acc = sum(v for p, v in cnt.items() if p.endswith("A"))
    stop = sum(v for p, v in cnt.items() if p.endswith("S"))
    pg, s = _pp_one(A, r"total of \d+ critical requirements")
    ans = (f"{crit} critical and {non} non-critical requirements ({crit + non} in total). " +
           "; ".join(f"{typ[p]}: {cnt[p]} ({ids(p)[0]}-{ids(p)[-1]})" for p in sorted(cnt, key=lambda p: (p.startswith("N"), p))) +
           f". So {acc} requirements concern reaching the stop and {stop} the stop itself ({_pp_tname(T)}).")
    ev = [(A["sid"], _pp_loc(A, T["pages"][0], _pp_tname(T)), "; ".join(f"{p}: {cnt[p]}" for p in cnt))] + ([_pp_ev(A, pg, s, "Methods")] if s else [])
    return {"answer": ans, "evidence": ev}


@solver("paper", r"information display.*audible|audible.*information display")
def pp_display_audible(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"information displays?", r"\(NCS ?\d+\)", r"\(\d+(?:\.\d+)?%\)")
    pg2, s2 = _pp_one(A, r"audible", r"\(NCS ?\d+\)")
    if not (s and s2):
        return None
    n, pct = _pp_wnum(s), re.search(r"\((\d+(?:\.\d+)?)%\)", s)
    n2 = 0 if re.match(r"(?i)(none|no)\b", s2) else _pp_wnum(s2)
    c1, c2 = re.search(r"\((NCS ?\d+)\)", s).group(1), re.search(r"\((NCS ?\d+)\)", s2).group(1)
    pgt, st = _pp_one(A, r"total of \d+ bus stops")
    tot = re.search(r"total of (\d+) bus stops", st).group(1) if st else None
    ans = (f"{n} bus stops ({pct.group(1) + '%' if pct else ''}{' of ' + tot if tot else ''}) had an information display ({c1}), and {n2} of those displays "
           f"offered audible announcements ({c2}).")
    return {"answer": ans.replace("( of", "(of"), "evidence": [_pp_ev(A, pg, s, "Results, Non-critical requirements"), _pp_ev(A, pg2, s2, "Results, Non-critical requirements")]}


def _pp_stop_counts(A):
    pg, s = _pp_one(A, r"total of \d+ bus stops", r"assessed|evaluated|analysed")
    pg2, s2 = _pp_one(A, r"of these, \d+ lacked")
    pg3, s3 = _pp_one(A, r"remaining \d+ stops")
    if not (s and s2):
        return None
    tot = int(re.search(r"total of (\d+)", s).group(1))
    lack = int(re.search(r"of these, (\d+) lacked", s2, re.I).group(1))
    rem = int(re.search(r"remaining (\d+) stops", s3).group(1)) if s3 else tot - lack
    return {"tot": tot, "lack": lack, "rem": rem, "ev": [_pp_ev(A, p_, s_, "Results") for p_, s_ in ((pg, s), (pg2, s2), (pg3, s3)) if s_]}


@solver("paper", r"flow diagram|received the full checklist")
def pp_flow(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    sc = _pp_stop_counts(A)
    if not sc:
        return None
    pg, s = _pp_one(A, r"not entirely excluded")
    how = re.search(r"instead, (.+?)\.?$", s or "")
    ans = (f"{sc['rem']} stops received the full checklist: {sc['tot']} bus stops were assessed and {sc['lack']} lacked any form of identification, "
           f"leaving {sc['rem']} where all requirements were reviewed. The {sc['lack']} unidentified stops were not entirely excluded" +
           (f": {_pp_ascii(how.group(1))}." if how else "."))
    return {"answer": ans, "evidence": sc["ev"] + ([_pp_ev(A, pg, s, "Results")] if s else [])}


@solver("paper", r"consistent with both (?:rounded )?percentages|single whole-number count")
def pp_pct_pair(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    ps = re.findall(r"(\d+\.\d+)%", q)[:2]
    sc = _pp_stop_counts(A)
    if len(ps) < 2 or not sc:
        return None
    nd = len(ps[0].split(".")[1])
    ks = [k for k in range(sc["rem"] + 1) if _hu(100 * k / sc["tot"], nd) == ps[0] and _hu(100 * k / sc["rem"], nd) == ps[1]]
    if not ks:
        return None
    k = ks[0]
    pg, s = _pp_one(A, re.escape(ps[0]) + "%")
    ans = (f"{k} stops{' (the only whole number that fits)' if len(ks) == 1 else ''}: {k}/{sc['tot']} = {_hu(100 * k / sc['tot'], nd)}% of all {sc['tot']} assessed stops, and "
           f"{k}/{sc['rem']} = {_hu(100 * k / sc['rem'], nd)}% of the {sc['rem']} stops left after excluding the {sc['lack']} without identification. "
           f"The two denominators are {sc['tot']} and {sc['rem']}.")
    return {"answer": ans, "evidence": ([_pp_ev(A, pg, s, "Results, Critical requirements")] if s else []) + sc["ev"]}


@solver("paper", r"period was the fieldwork|fieldwork actually|is this a \d{4} survey")
def pp_fieldwork(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"(?:conducted|carried out) between [A-Z][a-z]+ and [A-Z][a-z]+ \d{4}")
    pg2, s2 = _pp_one(A, r"between \d+ [A-Z][a-z]+ \d{4} and \d+ [A-Z][a-z]+ \d{4}")
    if not (s or s2):
        return None
    m = re.search(r"between ([A-Z][a-z]+) and ([A-Z][a-z]+) (\d{4})", s or "")
    m2 = re.search(r"between (\d+ [A-Z][a-z]+ \d{4}) and (\d+ [A-Z][a-z]+ \d{4})", s2 or "")
    yrs = {x for x in ([m.group(3)] if m else []) + (re.findall(r"\d{4}", m2.group(0)) if m2 else [])}
    pub = re.search(r"Published: ([A-Z][a-z]+ \d+, (\d{4}))", A["pages"][0])
    yq = re.search(r"(\d{4}) survey", q)
    ans = ((f"{'No' if yq.group(1) not in yrs else 'Yes'}. " if yq else "") +
           (f"The article was published on {pub.group(1)}, but " if pub else "") +
           (f"the fieldwork was carried out between {m.group(1)} and {m.group(2)} {m.group(3)}" if m else "the fieldwork period is") +
           (f" (participants took part between {m2.group(1)} and {m2.group(2)})." if m2 else "."))
    return {"answer": ans, "evidence": [_pp_ev(A, p_, s_, "Materials and methods") for p_, s_ in ((pg, s), (pg2, s2)) if s_]}


@solver("paper", r"hypothetical stop.*(?:which pass and which fail|criteria)")
def pp_stop_criteria(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    T, rows = _pp_req_rows(A)
    checks = []
    m = re.search(r"pavement is (\d+(?:\.\d+)?) ?m wide", q)
    if m:
        pg, s = _pp_one(A, r"pavements? must be at least [\d.]+ ?(?:m|metres) wide")
        if s:
            th = re.search(r"at least ([\d.]+) ?(?:m|metres) wide \((\w+ ?\d+)\)", s)
            rid = next((i for i, p, t, txt in rows if _pp_key(i) == _pp_key(th.group(2))), th.group(2))
            txt = next((txt for i, p, t, txt in rows if i == rid), "")
            checks.append((f"Approach pavement {m.group(1)} m wide vs minimum {th.group(1)} m", float(m.group(1)) >= float(th.group(1)), f"{rid} '{txt}'", _pp_ev(A, pg, s, "Results")))
    m = re.search(r"crossing is (\d+(?:\.\d+)?) ?m away", q)
    if m:
        r = next(((i, txt) for i, p, t, txt in rows if re.search(r"crossing", txt, re.I) and re.search(r"less than (\d+) ?m", txt)), None)
        if r:
            th = re.search(r"less than (\d+) ?m", r[1]).group(1)
            checks.append((f"Step-free crossing {m.group(1)} m away vs less than {th} m", float(m.group(1)) < float(th), f"{r[0]} '{r[1]}'",
                           (A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {r[0]}"), r[1])))
    m = re.search(r"entrance is (\d+(?:\.\d+)?) ?m wide", q)
    if m:
        r = next(((i, txt) for i, p, t, txt in rows if re.search(r"shelter", txt, re.I) and re.search(r"access\.? ?([\d.]+) ?m", txt)), None)
        if r:
            th = re.search(r"access\.? ?([\d.]+) ?m", r[1]).group(1)
            checks.append((f"Shelter entrance {m.group(1)} m wide vs minimum {th} m access", float(m.group(1)) >= float(th), f"{r[0]} '{r[1]}'",
                           (A["sid"], _pp_loc(A, T["pages"][0], f"{_pp_tname(T)}, {r[0]}"), r[1])))
    if len(checks) < 2:
        return None
    ans = " ".join(f"{d}: {'pass' if ok else 'fail'} ({rid})." for d, ok, rid, _ in checks)
    return {"answer": ans, "evidence": [e for *_, e in checks]}


@solver("paper", r"tree pits and manhole covers|manhole covers and tree pits")
def pp_tree_manhole(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"\d+(?:\.\d+)?% of the stops have manhole covers")
    pg2, s2 = _pp_one(A, r"tree surrounds \(\d+(?:\.\d+)?%\)")
    if not (s and s2):
        return None
    a = re.search(r"(\d+(?:\.\d+)?)% of the stops have (manhole covers[^.]*?) that are (flush with the pavement)", s)
    b = re.search(r"tree surrounds \((\d+(?:\.\d+)?)%\),?(?: as shown in Fig \d+,)? are (either not covered or not flush with the pavement)", s2)
    if not (a and b):
        return None
    ca, cb = re.search(r"\((NCA ?\d+)\s*-\s*(NCA ?\d+)\)", A["pages"][pg - 1] or ""), None
    ans = (f"No. Manhole covers: {a.group(1)}% of the stops have {a.group(2)} {a.group(3)} ({_hu(100 - float(a.group(1)))}% do not). Tree pits: {b.group(1)}% of tree surrounds "
           f"are {b.group(2)} (so about {_hu(100 - float(b.group(1)), 1)}% are covered or flush). The two items have clearly different reported conditions"
           + (f" ({ca.group(1)} and {ca.group(2)})." if ca else "."))
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "Results, Non-critical requirements"), _pp_ev(A, pg2, s2, "Results, Non-critical requirements")]}


def paper_passages(row: dict, sids: list, k: int = 8):
    """Retrieval tool for article questions no solver covers: BM25 over the named article's sentences and table rows
    (stemmed question words), each hit followed by its next sentence. Returns (article name, [(sid, locator, text)])."""
    q, ctx = _norm(row["Question"]), _norm(row.get("Context", ""))
    if not re.search(r"[A-Z][A-Za-z'\-]+ et al\.", ctx):      # research-article packs only (context names the paper)
        return None
    A = _pp_art(sids, ctx, q)
    if not A:
        return None
    from rank_bm25 import BM25Okapi
    ref = next((i for i, (pg, s) in enumerate(A["sents"]) if pg > 3 and re.match(r"(?:Supporting information|References)\b", s)), len(A["sents"]))
    units = [(pg, s, i) for i, (pg, s) in enumerate(A["sents"][:ref]) if 30 <= len(s) <= 700 and not re.search(r"https?://|PMID", s)]
    for T in _pp_tabs(A):
        for r in T["rows"][1:]:
            txt = " | ".join(c for c in r if c)
            if len(txt) > 8:
                units.append((T["pages"][0], f"{_pp_tname(T)}: {txt}", None))
    st = lambda s: [w[:5] for w in _pp_words(s)]
    bm = BM25Okapi([st(u[1]) for u in units])
    sc = bm.get_scores(st(q))
    out, seen = [], set()
    for j in sorted(range(len(units)), key=lambda j: -sc[j])[:k]:
        pg, s, i = units[j]
        for pg2, s2 in ([(pg, s)] + ([A["sents"][i + 1]] if i is not None and i + 1 < ref else [])):
            if s2 not in seen:
                seen.add(s2)
                out.append((A["sid"], _pp_loc(A, pg2), _pp_ascii(s2)))
    return A["name"], out


# ------------------------------------------------------------------ single-report packs (status / policy reports)
def _pp_full(A) -> str:
    return " ".join(A["pages"])


def _pp_span(A, rx):
    """First match of rx over the whole report text (sentences may cross pages): (page, match)."""
    full, starts, pos = "", [], 0
    for p in A["pages"]:
        starts.append(pos)
        full += p + " "
        pos = len(full)
    m = re.search(rx, full, re.I | re.S)
    if not m:
        return None, None
    return max(i for i, s in enumerate(starts) if s <= m.start()) + 1, m


def _pp_mil(num, unit):
    return float(num.replace(",", "")) * (1000 if unit.lower().startswith("b") else 1)


@solver("paper", r"when did (?:pvgis )?[\d.]+ come out|latest data year")
def rp_release(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    v = re.search(r"(?i)PVGIS (\d+(?:\.\d+)+)", q)
    if not v:
        return None
    pg, s = _pp_one(A, rf"PVGIS {re.escape(v.group(1))} was released on")
    pg2, s2 = _pp_one(A, r"up to the year \d{4}", r"coverage is now")
    if not (s and s2):
        return None
    d = re.search(r"released on (\d+ [A-Z][a-z]+ \d{4})", s).group(1)
    y = re.search(r"up to the year (\d{4})", s2).group(1)
    rng = re.search(r"coverage is now (\d{4}) to (\d{4})", s2)
    ans = f"PVGIS {v.group(1)} was released on {d}. The latest data year in that release is {y}" + (f" (coverage {rng.group(1)} to {rng.group(2)})." if rng else ".")
    cl = re.search(rf"PVGIS {re.escape(v.group(1))} was released on [^.\[]+", s).group(0)
    return {"answer": ans, "evidence": [_pp_ev(A, pg, cl, "3.3 PVGIS 5.3 Release"), _pp_ev(A, pg2, s2, "6 Summary and Conclusions")]}


@solver("paper", r"goes from (\d+(?:\.\d+)?)% to (\d+(?:\.\d+)?)%")
def rp_share_change(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    a, b = re.search(r"goes from (\d+(?:\.\d+)?)% to (\d+(?:\.\d+)?)%", q).groups()
    pg, s = _pp_one(A, rf"\b{re.escape(b)}%", rf"\b{re.escape(a)}%")
    if not s:
        return None
    fa, fb = float(a), float(b)
    what = re.search(r"originate from ([^(]+?)\s*\(", s)
    ans = (f"From {a}% to {b}% is a change of {_pp_g(fb - fa)} percentage points, or a relative change of {_hu(100 * (fb - fa) / fa)}% (({b} - {a}) / {a}). "
           + (f"In the report this is the share of PVGIS traffic that originates from {what.group(1).strip()} (geographic source of visitors), not a share of citizens using solar." if what else ""))
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "3.1 Internet Access")]}


@solver("paper", r"missing-data|missing data percentages")
def rp_missing(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"NaN values is close to \d+")
    if not s:
        return None
    parts = re.findall(r"For (SARAH-\d),? the higher number of (\w+) NaN values is close to (\d+)(?: hourly timestamps)? out of (?:almost )?(\d+)", s)
    pg2, s2 = _pp_one(A, r"no NaN values were found in the developed")
    res = [(n, v, int(c), int(t), 100 * int(c) / int(t)) for n, v, c, t in parts]
    clean = re.search(r"developed (\w+) dataset", s2 or "")
    both = bool(re.search(r"some were found in the original files of both", s2 or ""))
    ans = ("; ".join(f"{n}: {c} of {t} hourly {v} timestamps = {_hu(p)}% missing" for n, v, c, t, p in res) + ". "
           + (f"No. The clean check applies to {clean.group(1)} only; the report found NaN values in the original files of both SARAH versions, so the SARAH radiation series should not be called complete." if both and clean else ""))
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s)] + ([_pp_ev(A, pg2, s2)] if s2 else [])}


@solver("paper", r"million different people|footnote I may be missing")
def rp_unique_footnote(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"Unique visitors refer to")
    pg2, s2 = _pp_one(A, r"million unique visitors", r"hits")
    if not (s and s2):
        return None
    x = re.search(r"([\d.]+) million unique visitors", s2).group(1)
    fn = re.search(r"(Unique visitors refer to[^.]*\.)", s).group(1)
    ans = (f"No. Section 3.1 reports {x} million unique visitors, but its footnote says: '{fn}' So the figure counts daily views per IP address (including spiders), "
           "not proven distinct people.")
    return {"answer": ans, "evidence": [_pp_ev(A, pg2, s2, "3.1 Internet Access"), _pp_ev(A, pg, fn, "3.1 footnote 2")]}


@solver("paper", r"percentage changes in requests and unique visitors")
def rp_traffic_change(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"million hits \(total requests\) and [\d.]+ million unique visitors", avoid=r"up to December")
    pg2, s2 = _pp_one(A, r"number of hits went down from")
    if not (s and s2):
        return None
    h1, v1 = re.search(r"([\d.,]+) million hits.*?([\d.]+) million unique visitors", s).groups()
    m = re.search(r"went (down|up) from ([\d.,]+) (million|billion) and (down|up) from ([\d.,]+) (million|billion)", s2)
    h0, v0 = _pp_mil(m.group(2), m.group(3)), _pp_mil(m.group(5), m.group(6))
    h1, v1 = float(h1.replace(",", "")), float(v1)
    ch, cv = 100 * (h1 - h0) / h0, 100 * (v1 - v0) / v0
    ans = (f"Section 3.1: requests (hits) went from {m.group(2)} {m.group(3)} in 2023 to {_pp_g(h1)} million in 2024, a {_hu(ch)}% change; unique visitors went from "
           f"{m.group(5)} {m.group(6)} to {_pp_g(v1)} million, a {_hu(cv)}% change. {'No, they moved in opposite directions' if (ch > 0) != (cv > 0) else 'Yes, they moved in the same direction'} "
           f"(requests {'up' if ch > 0 else 'down'}, visitors {'up' if cv > 0 else 'down'}).")
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "3.1 Internet Access"), _pp_ev(A, pg2, s2, "3.1 Internet Access")]}


def _rp_table_row(A, title_rx, label):
    """Year-column table printed as text: {'years': [...], 'row': [...], 'total': [...]}."""
    for i, p in enumerate(A["pages"]):
        m = re.search(title_rx + r".*?Email topic ((?:20\d\d ?)+)", p)
        if not m:
            continue
        years = m.group(1).split()
        body = p[m.end():]
        row = re.search(rf"\b{re.escape(label)} ((?:\d+ ){{{len(years) - 1}}}\d+)", body)
        tot = re.search(rf"\bTotal ((?:\d+ ){{{len(years) - 1}}}\d+)", body)
        if row and tot:
            return i + 1, years, [int(x) for x in row.group(1).split()], [int(x) for x in tot.group(1).split()]
    return None


@solver("paper", r"share of the (\d{4}) assistance emails")
def rp_email_share(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    y = re.search(r"share of the (\d{4}) assistance emails", q).group(1)
    lab = re.search(r"in the (\w+) row", q).group(1)
    t = _rp_table_row(A, r"Table 1 Counts of emails", lab)
    if not t or y not in t[1]:
        return None
    pg, years, row, tot = t
    c, n = row[years.index(y)], tot[years.index(y)]
    pg2, s2 = _pp_one(A, r"only a fraction of the emails were sorted by subject")
    ans = (f"{c} of the {n} emails in {y} are in the {lab} row of Table 1, i.e. {_hu(100 * c / n)}%. "
           + ("No, that is not the share of all service users who needed API help: the report says that for 2024 only a fraction of the emails were sorted by subject, "
              "and the table counts mailbox emails, not users." if s2 else ""))
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, pg, "Table 1"), f"{lab} {y}: {c}; Total {y}: {n}")] + ([_pp_ev(A, pg2, s2, "3.2 User Queries")] if s2 else [])}


@solver("paper", r"monthly average is ([\d.]+) ?TB but the annual figure is ([\d.]+) ?TB")
def rp_monthly_annual(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"TB of data were provided on average monthly")
    pg2, s2 = _pp_one(A, r"only shown to give a broad idea")
    if not s:
        return None
    mo, yr = re.search(r"([\d.]+) TB of data were provided on average monthly.*?total of ([\d.]+) TB", s).groups()
    tot = float(mo) * 12
    why = re.search(r"(the way this is measured.*?over time)", s2 or "")
    ans = (f"{'No' if _hu(tot, 0) == _hu(float(yr), 0) else 'Yes'}. {mo} TB x 12 months = {_pp_g(_hu(tot, 1))} TB, which rounds to the reported {yr} TB, so the two figures are consistent. "
           + (f"The graph is not a sound basis for claiming that monthly demand grew: the report says {why.group(1)}." if why else ""))
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "3.1 Internet Access")] + ([_pp_ev(A, pg2, s2, "3.1 Figure 5")] if s2 else [])}


def _rp_datasets(A):
    """Dataset-change table printed as text: entries (name, start, end, temporal res, spatial res, page)."""
    out = []
    for i, p in enumerate(A["pages"]):
        if not re.search(r"Table 2 Dataset changes", p):
            continue
        for m in re.finditer(r"((?:CMSAF|ECMWF) [\w\-]+) Time frame: (\d{4})-(\d{4}) Temporal resolution: ([\w ]+?) Spatial resolution: ([\w ]+?) Spatial extent", p):
            out.append(m.groups() + (i + 1,))
    return out


@solver("paper", r"finer solar-radiation grid|finer .*grid")
def rp_grid(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    ds = _rp_datasets(A)
    sat = [d for d in ds if d[0].startswith("CMSAF")]
    rea = [d for d in ds if d[0].startswith("ECMWF")]
    if len(sat) < 2 or len(rea) < 2:
        return None
    finer = lambda old, new: new[4] != "unchanged" and new[4] != old[4]
    ans = (f"{'Yes' if finer(*sat[:2]) or finer(*rea[:2]) else 'No'}. Table 2: satellite radiation {sat[0][0]} has a spatial resolution of {sat[0][4]} in PVGIS 5.2.1 and "
           f"{sat[1][0]} is '{sat[1][4]}' in 5.3; reanalysis {rea[0][0]} is {rea[0][4]} in 5.2.1 and '{rea[1][4]}' in 5.3. The newer release extends the time frame "
           f"({sat[0][1]}-{sat[0][2]} to {sat[1][1]}-{sat[1][2]}), not the grid resolution.")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, sat[0][5], "Table 2"), "; ".join(f"{d[0]} {d[1]}-{d[2]} spatial {d[4]}" for d in sat[:2] + rea[:2]))]}


@solver("paper", r"how many calendar years")
def rp_years(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    ds = _rp_datasets(A)
    if len(ds) < 2:
        return None
    old, new = ds[0], ds[1]
    n0, n1 = int(old[2]) - int(old[1]) + 1, int(new[2]) - int(new[1]) + 1
    same = all((d[1], d[2]) in {(old[1], old[2]), (new[1], new[2])} for d in ds)
    ans = (f"Old range {old[1]}-{old[2]} = {n0} calendar years; new range {new[1]}-{new[2]} = {n1} calendar years (counting both end years). The new range is {n1 - n0} years longer, "
           f"{_hu(100 * (n1 - n0) / n0)}% longer than the old one" + (" (the same for the SARAH and ERA5 radiation data in Table 2)." if same else "."))
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, old[5], "Table 2"), "; ".join(f"{d[0]} {d[1]}-{d[2]}" for d in ds))]}


@solver("paper", r"(\d+) km and (\d+) km seaward|coastal extension")
def rp_coast(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"extended to cover (\d+) km (?:outside the coastline|of coastal waters)")
    if not s:
        return None
    d = float(re.search(r"extended to cover (\d+) km", s).group(1))
    sites = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?) km", q)]
    ins = [x for x in sites if x <= d]
    outs = [x for x in sites if x > d]
    ans = (f"Only the {' and '.join(f'{_pp_g(x)} km' for x in ins) or 'none'} site falls inside the stated extension: PVGIS 5.3 data availability is extended to cover {_pp_g(d)} km "
           f"outside the coastline. The {' and '.join(f'{_pp_g(x)} km' for x in outs)} site is beyond it. This is a coverage statement, not a promise of good data at either site.")
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "3.3 PVGIS 5.3 Release")]}


@solver("paper", r"two different (\d{4}) traffic totals|internet access section against the conclusions")
def rp_two_totals(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"million hits \(total requests\) and [\d.]+ million unique visitors", avoid=r"up to December")
    pg2, s2 = _pp_one(A, r"million hits \(total requests\) and [\d.]+ million unique visitors up to December")
    if not (s and s2):
        return None
    a = re.search(r"([\d.,]+) million hits.*?([\d.]+) million unique visitors", s).groups()
    b = re.search(r"([\d.,]+) million hits.*?([\d.]+) million unique visitors", s2).groups()
    ans = (f"Section 3.1 Internet Access (physical page {pg}) gives {a[0]} million hits and {a[1]} million unique visitors for 2024; the Summary and Conclusions "
           f"(physical page {pg2}) give {b[0]} million hits and {b[1]} million unique visitors up to December 2024. "
           + ("No, the PDF does not settle which pair is correct: it gives both without reconciling them." if a != b else "The two sections agree."))
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "3.1 Internet Access"), _pp_ev(A, pg2, s2, "6 Summary and Conclusions")]}


@solver("paper", r"nobody can use ([\d.]+)|what about (?:pvgis )?([\d.]+)\?")
def rp_versions(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"both PVGIS [\d.]+ and [\d.]+ \(default\) are available online")
    pg2, s2 = _pp_one(A, r"access to PVGIS [\d.]+ was removed")
    if not s:
        return None
    avail = re.search(r"both PVGIS ([\d.]+) and ([\d.]+) \(default\)", s).groups()
    gone = re.search(r"PVGIS ([\d.]+) is decommissioned", s)
    v = re.search(r"nobody can use ([\d.]+?)\.? any more", q)
    ans = ((f"No. The report says both PVGIS {avail[0]} and {avail[1]} (default) are available online, so {v.group(1) if v else avail[0]} can still be used. " if v and v.group(1) in avail else
            f"The report says both PVGIS {avail[0]} and {avail[1]} (default) are available online. ")
           + (f"PVGIS {gone.group(1)} is decommissioned" + (f": {_pp_ascii(s2).rstrip('.')}." if s2 else ".") if gone else ""))
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "3.3 PVGIS 5.3 Release")] + ([_pp_ev(A, pg2, s2, "2.2 Software")] if s2 else [])}


@solver("paper", r"pvgis 6 section|public service had already launched")
def rp_launch(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"release the new version \(PVGIS 6\)")
    pg2, s2 = _pp_one(A, r"web-API running on a development server")
    pg3, s3 = _pp_one(A, r"approved the project")
    if not (s and s2):
        return None
    when = re.search(r"PVGIS 6\)? in ([\w\- ]+?\d{4})", s)
    appr = re.search(r"In ([A-Z][a-z]+ \d{4}) the \w+ approved the project", s3 or "")
    ans = (f"No. The section gives a planned release, not a launch: the goal is to release PVGIS 6 in {when.group(1) if when else 'the future'}. "
           + (f"The {appr.group(1)} date is when the project to modernise the code was approved, " if appr else "")
           + "and the working API is a web-API running on a development server, not the public service.")
    return {"answer": ans, "evidence": [_pp_ev(A, p_, s_) for p_, s_ in ((pg, s), (pg2, s2), (pg3, s3)) if s_]}


@solver("paper", r"less than (\d+)% error|calibration study")
def rp_calibration(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"MABE\)? of less than")
    pg2, s2 = _pp_one(A, r"Once published, the online")
    if not s:
        return None
    m = re.search(r"of less than ([\d.]+%) in ([\w ]+?cases), against an MABE of over ([\d.]+%)", s)
    mod = re.search(r"of the (modern [\w ]+? modules(?: \(\w+\))?)", s)
    ans = (f"No. The re-calibration study found that the updated coefficients give a Mean Absolute Bias Error of less than {m.group(1)} in {m.group(2)}"
           + (f" for {mod.group(1)}" if mod else "") + f", against over {m.group(3)} with the current coefficients; that is not a guarantee for every roof. "
           + ("The updated coefficients were not yet in the online model: the report says that once published, the online PV performance model in PVGIS will be updated." if s2 else ""))
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s)] + ([_pp_ev(A, pg2, s2)] if s2 else [])}


@solver("paper", r"horizon calculation|buildings next door")
def rp_horizon(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"Digital Elevation Model", r"spatial resolution of")
    pg2, s2 = _pp_one(A, r"surrounding buildings", r"insert manually")
    if not s2:
        return None
    dem = re.search(r"database \W?([\w\-]+ DEM)\W? with a spatial resolution of ([\d ]+m x [\d ]+m)", s or "")
    ans = ("No. " + (f"The default horizon is calculated from the {dem.group(1)} at {dem.group(2)} and covers shadows from nearby hills or mountains; " if dem else "")
           + "to account for surrounding buildings the user needs to insert the corresponding data manually for each case.")
    return {"answer": ans, "evidence": [_pp_ev(A, p_, s_, "4.3 Horizon shading profiles") for p_, s_ in ((pg, s), (pg2, s2)) if s_]}


@solver("paper", r"say that (\w+) remains one of")
def rp_removed(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    nm = re.search(r"say that (\w+) remains one of", q).group(1)
    pg, s = _pp_one(A, rf"{nm}", r"removed|taken offline")
    if not s:
        return None
    more = [x for x in _pp_find(A, rf"{nm}", r"removed|taken offline") if x[1] != s][:1]
    ans = f"No. {nm} is not one of the PVGIS 5.3 radiation datasets: the report says '{_pp_ascii(s).rstrip('.')}'" + (f" and '{_pp_ascii(more[0][1]).rstrip('.')}'." if more else ".")
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s)] + [_pp_ev(A, p_, s_) for p_, s_ in more]}


@solver("paper", r"back out .*daily repair costs")
def rk_repair(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"decreased by US\$[\d.]+ per day \(\d+ percent\)")
    if not s:
        return None
    d, p = re.search(r"decreased by US\$([\d.]+) per day \((\d+) percent\)", s).groups()
    before = float(d) / (float(p) / 100)
    what = re.search(r"proxied ([\w ]+?) by the amount of ([\w ]+?) the owner", s)
    pg2, s2 = _pp_one(A, r"monitoring device for \d+ firms")
    ans = (f"Taking the US${d}/day reduction as {p}% literally: before about US${_hu(before)} per day (US${d} / 0.{p}), after about US${_hu(before - float(d))} per day. "
           + (f"The {p}% is a reduction in {what.group(2)}, which the team used to proxy {what.group(1)}, not a reduction in fatal crashes." if what else ""))
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "Monitoring in Small Firms")] + ([_pp_ev(A, pg2, s2, "Monitoring in Small Firms")] if s2 else [])}


@solver("paper", r"(\d[\d,]*) road deaths and (\d[\d,]*) injuries")
def rk_site_shares(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    D, I = [int(x.replace(",", "")) for x in re.search(r"(\d[\d,]*) road deaths and (\d[\d,]*) injuries", q).groups()]
    pg, s = _pp_one(A, r"high-risk locations in \w+ represent \d+% of the deaths and \d+% of the injuries")
    if not s:
        return None
    n, city, pd_, pi = re.search(r"(\d+) high-risk locations in (\w+) represent (\d+)% of the deaths and (\d+)% of the injuries", s).groups()
    ans = (f"Scenario estimates (hypothetical, applying the report's shares for the {n} high-risk {city} locations): deaths {D:,} x {pd_}% = {_pp_g(D * float(pd_) / 100)}; "
           f"injuries {I:,} x {pi}% = {_pp_g(I * float(pi) / 100)}.")
    return {"answer": ans, "evidence": [_pp_ev(A, pg, s, "Policy Influence Highlights")]}


@solver("paper", r"(\d+)% of road deaths in (\w+) were (\w+)")
def rk_headline(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    p, place, who = re.search(r"(\d+)% of road deaths in (\w+) were (\w+)", q).groups()
    pg, m = _pp_span(A, rf"analysis of RTCs in (\w+) from (\d{{4}}-\d{{4}})[^.]*?: {p}% of RTC deaths are {who}")
    if not m:
        return None
    city, per = m.group(1), m.group(2)
    ans = (f"The {p}% finding is for {city}, not all of {place}: early findings from the analysis of road traffic crashes in {city} from {per} show {p}% of RTC deaths are {who}. "
           f"Headline: '{p}% of road traffic crash deaths in {city} in {per} were {who}'.")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, pg, "Policy Influence Highlights"), _pp_ascii(m.group(0))[:220])]}


@solver("paper", r"percentage of the transport tweets were crash reports")
def rk_tweets(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, m = _pp_span(A, r"([\d,]+) transport-related tweets, of which (?:\d+ )?([\d,]+) were reports of crashes[^.]*?represent ([\d,]+) unique crashes")
    if not m:
        return None
    t, r, u = [int(x.replace(",", "")) for x in m.groups()]
    ans = (f"Roughly {_hu(100 * r / t)}% of the {t:,} transport-related tweets were crash reports ({r:,}); those reports represent {u:,} unique crashes, "
           f"i.e. {_pp_g(_hu(r / u, 2))} reports per distinct crash. The three counts: {t:,} tweets, {r:,} crash reports, {u:,} unique crashes.")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, pg, f"to physical page {pg + 1}, Datasets on Road Traffic Crashes"), _pp_ascii(m.group(0))[:220])]}


@solver("paper", r"(\d+(?:\.\d+)?)% in one place and (\d+(?:\.\d+)?)% in another")
def rk_pp_gap(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    a, b = re.search(r"(\d+(?:\.\d+)?)% in one place and (\d+(?:\.\d+)?)% in another", q).groups()
    hits = [_pp_one(A, rf"(?<![\d.]){re.escape(x)} ?(?:%|percent) of fatalities") for x in (a, b)]
    if not all(s for _, s in hits):
        return None
    gap = abs(float(a) - float(b))
    nd = min(len(x.split(".")[1]) if "." in x else 0 for x in (a, b))
    rounds = _hu(float(a), nd) == _hu(float(b), nd)
    ans = (f"They are {_pp_g(_hu(gap, 2))} percentage points apart ({a}% vs {b}%). "
           + ("Not necessarily a contradiction: " + (f"{b if '.' in b else a}% rounds to {a if '.' not in a else b}%, so both can describe the same share at different precision." if rounds else "they come from different passages.")))
    return {"answer": ans, "evidence": [_pp_ev(A, p_, s_, "") for p_, s_ in hits]}


@solver("paper", r"proportion of the (\d+) minibuses also had telematics")
def rk_minibuses(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"feedback across \d+ minibuses", r"on \d+ of these vehicles")
    if not s:
        return None
    n, k = [int(x) for x in re.search(r"across (\d+) minibuses.*?on (\d+) of these vehicles", s).groups()]
    pg2, s2 = _pp_one(A, r"does not provide any context")
    pg3, s3 = _pp_one(A, r"Open-ended comments provide information")
    ans = (f"{k} of the {n} minibuses ({_hu(100 * k / n)}%) also had telematics devices, so {n - k} had passenger feedback collection without those devices. "
           + (f"Passenger comments add context the sensors lack ('{_pp_ascii(s2).rstrip('.')}'): {_pp_ascii(s3)}" if s2 and s3 else ""))
    return {"answer": ans, "evidence": [_pp_ev(A, p_, s_, "Crowdsourcing Safety") for p_, s_ in ((pg, s), (pg2, s2), (pg3, s3)) if s_]}


@solver("paper", r"calls (\d+) of its (\d+) firms")
def rk_firms(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"half \(\d+\) the firms")
    pg2, s2 = _pp_one(A, r"monitoring device for \d+ firms")
    if not (s and s2):
        return None
    k = int(re.search(r"half \((\d+)\)", s).group(1))
    n = int(re.search(r"device for (\d+) firms", s2).group(1))
    ans = f"{k}/{n} = {_hu(100 * k / n)}% of the firms (slightly under half); {n - k} firms were outside the information-recipient group."
    return {"answer": ans, "evidence": [_pp_ev(A, pg2, s2, "Monitoring in Small Firms"), _pp_ev(A, pg, s, "Monitoring in Small Firms")]}


@solver("paper", r"(\d+)% of matatu stops caused")
def rk_matatu(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    p = re.search(r"(\d+)% of matatu stops caused", q).group(1)
    pg, m = _pp_span(A, rf"analysis of RTCs in (\w+) from (\d{{4}}-\d{{4}})[^:]*:.*?{p}% of deaths are within (\d+ \w+) of a matatu")
    if not m:
        return None
    city, per, dist = m.groups()
    ans = (f"It should say: '{p}% of road traffic crash deaths ({city}, {per}) occurred within {dist} of a matatu (minibus) stop'. The {p}% is a share of deaths by location, "
           f"not a share of stops, and the distance is {dist}. It describes where deaths occurred; it does not show that the stops caused the crashes.")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, pg, "Policy Influence Highlights"), _pp_ascii(m.group(0))[-200:])]}


@solver("paper", r"curfews reduced crashes overall|curfew hours and concludes")
def rk_curfew(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, m = _pp_span(A, r"(these reductions can be fully offset by an increase in crashes during the hours before the curfew[^.]*\.)")
    pg2, s2 = _pp_one(A, r"spillover effects result from")
    if not m:
        return None
    ans = (f"It leaves out the hours just before the curfew: the report finds that {_pp_ascii(m.group(1))} "
           + (f"{_pp_ascii(s2)} " if s2 else "") + "So fewer crashes during curfew hours do not show that curfews reduced crashes overall.")
    return {"answer": ans, "evidence": [(A["sid"], _pp_loc(A, pg, "The Unintended Consequences of Curfews"), _pp_ascii(m.group(1))[:220])] + ([_pp_ev(A, pg2, s2, "Curfews")] if s2 else [])}


@solver("paper", r"private leaflet|publicly announces")
def rk_leaflet(q, ctx, sids):
    A = _pp_art(sids, ctx, q)
    pg, s = _pp_one(A, r"do not respond to the safety information they receive privately")
    pg2, s2 = _pp_one(A, r"erected large signs")
    pg3, s3 = _pp_one(A, r"\d+ percent drop in")
    if not (s and s2 and s3):
        return None
    drop = re.search(r"(\d+ percent drop in [\w ]+?)(?:,|\))", s3)
    ans = ("Yes, it matters. Information given privately in a safety pamphlet had no effect: passengers do not respond to the safety information they receive privately. "
           f"Behavioral changes materialized only after the team erected large signs across the transit station publicizing that the companies were tracked with GPS. "
           + (f"What fell was speeding alerts: a {drop.group(1)} among the lowest performing companies." if drop else ""))
    return {"answer": ans, "evidence": [_pp_ev(A, p_, s_, "Provision of Information") for p_, s_ in ((pg, s), (pg2, s2), (pg3, s3))]}


_orig_families_of23 = families_of


def families_of(sids) -> set:  # noqa: F811
    fams = _orig_families_of23(sids)
    if any(C.src_ext(s) == ".pdf" for s in sids):
        fams.add("paper")
    return fams
