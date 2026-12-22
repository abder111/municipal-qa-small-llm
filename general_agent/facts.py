"""Deterministic look-ups for the entities that a question names (routes, stops, dates, graph labels, features, rooms, buildings,
table values). The general calculators of workspace.py/readers.py are applied to whatever names are found in the data; the results
are listed as facts for the model, which decides what to use. Nothing here depends on a particular question, file or place."""
from __future__ import annotations

import json
import math
import re
from collections import Counter

import numpy as np
import pandas as pd

import common as C
import readers as R
import workspace as W

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"], 1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


class Labelled:
    """A coded value of a column together with the words of the question that stand for it."""

    def __init__(self, value, label):
        self.value, self.label = value, label

    def __repr__(self):
        return f"{self.value!r} [{self.label}]"

    def __eq__(self, o):
        return isinstance(o, Labelled) and (self.value, self.label) == (o.value, o.label)

    def __hash__(self):
        return hash((str(self.value), self.label))


def r2(x, nd=2):
    return f"{x:.{nd}f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


# ------------------------------------------------------------------------------------------------ names in text
def dates_in(text: str, default_year: int | None = None) -> list:
    """Calendar dates written in a text, in order (ISO, '17 June 2026', 'June 17, 2026', '17/06/2026', '10 July')."""
    found = []
    mon = "|".join(sorted(MONTHS, key=len, reverse=True))

    def add(pos, y, m, d):
        try:
            found.append((pos, pd.Timestamp(int(y), int(m), int(d))))
        except ValueError:
            pass
    for m in re.finditer(r"\b(20\d{2})-?(\d{2})-?(\d{2})\b", text):
        add(m.start(), m.group(1), m.group(2), m.group(3))
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({mon})\.?,?\s+(\d{{4}})\b", text, re.I):
        add(m.start(), m.group(3), MONTHS[m.group(2).lower()], m.group(1))
    for m in re.finditer(rf"\b({mon})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", text, re.I):
        add(m.start(), m.group(3), MONTHS[m.group(1).lower()], m.group(2))
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text):
        add(m.start(), m.group(3), m.group(2), m.group(1))
    years = {d.year for _, d in found} or ({default_year} if default_year else set())
    if len(years) == 1:
        y = next(iter(years))
        for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({mon})\b(?!\.?,?\s+\d{{4}})", text, re.I):
            add(m.start(), y, MONTHS[m.group(2).lower()], m.group(1))
        for m in re.finditer(rf"\b({mon})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!,?\s+\d{{4}})(?!\d)", text, re.I):
            add(m.start(), y, MONTHS[m.group(1).lower()], m.group(2))
    return list(dict.fromkeys(d for _, d in sorted(found, key=lambda t: t[0])))


def times_in(text: str) -> list:
    """Clock times 'HH:MM' written in a text, in order."""
    out = []
    for m in re.finditer(r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])", text):
        if int(m.group(1)) < 48 and int(m.group(2)) < 60:
            out.append(f"{int(m.group(1)):02d}:{m.group(2)}:{m.group(3) or '00'}")
    return list(dict.fromkeys(out))


def phrases_in(text: str, names) -> list:
    """Names that occur in the text as whole phrases (longest first, no overlaps), in order of appearance."""
    low = text.lower()
    hits, used = [], np.zeros(len(low) + 1, dtype=bool)
    for n in sorted({str(x).strip() for x in names if x is not None and len(str(x).strip()) >= 3}, key=len, reverse=True):
        k = n.lower()
        i = low.find(k)
        while i >= 0:
            j = i + len(k)
            if (i == 0 or not (low[i - 1].isalnum() or low[i - 1] in "_-")) and (j == len(low) or not (low[j].isalnum() or low[j] == "_")) and not used[i:j].any():
                used[i:j] = True
                hits.append((i, n))
                break
            i = low.find(k, i + 1)
    return [n for _, n in sorted(hits)]


# ------------------------------------------------------------------------------------------------ GTFS
def gtfs_routes(f, question: str) -> list:
    rt = R.GTFS.table(f, "routes")
    out = []
    kind = r"(?:route|routes|line|lines|bus|tram|train|service|services|ferry|metro|night bus|express)"
    for c in ("route_short_name", "route_id"):
        if c not in rt:
            continue
        for n in dict.fromkeys(str(x).strip() for x in rt[c] if str(x).strip()):
            e = re.escape(n)
            if len(n) >= 2 and not n.isdigit() and re.search(r"\d|[A-Z]", n):
                if re.search(rf"(?<![\w-]){e}(?![\w-])", question):
                    out.append(n)
            elif re.search(rf"(?i:\b{kind}s?\s+(?:no\.?\s*|number\s+)?){e}(?![\w-])|(?<![\w:.-]){e}(?i:\s+{kind}\b)", question):
                out.append(n)
    if not out and "route_long_name" in rt:
        for n in phrases_in(question, [x for x in rt["route_long_name"] if len(str(x)) > 5]):
            m = rt[rt["route_long_name"] == n]
            out.append(str(m["route_short_name"].iloc[0]).strip() if "route_short_name" in m and str(m["route_short_name"].iloc[0]).strip() else str(m["route_id"].iloc[0]))
    return list(dict.fromkeys(out))[:3]


def gtfs_stops(f, question: str) -> list:
    """Stops named in the question: [(label, [stop_id, ...])] in order of appearance (platforms/entrances by the distinguishing part of their name)."""
    st = R.GTFS.table(f, "stops")
    names = st["stop_name"].fillna("").astype(str).str.strip()
    low = question.lower()
    hits = []
    for n in phrases_in(question, list(names.unique()) + [x for x in st["stop_id"] if len(str(x)) >= 4 and re.search(r"\d", str(x))]):
        ids = list(st.loc[names.str.lower() == n.lower(), "stop_id"]) or list(st.loc[st["stop_id"].astype(str).str.lower() == n.lower(), "stop_id"])
        hits.append((low.find(n.lower()), n, ids))
    if "parent_station" in st:
        found = {i for _, _, ids in hits for i in ids}
        parents = {i for i in found if (st["parent_station"] == i).any()}
        pname = dict(zip(st["stop_id"], names))
        extra = []
        for p in parents:
            for r in st[st["parent_station"] == p].itertuples():
                rest = re.sub(re.escape(pname.get(p, "")), "", str(r.stop_name), flags=re.I).strip(" ,-()")
                pc = str(getattr(r, "platform_code", "") or "").strip()
                if pc and pc != "nan" and r.stop_id not in found and re.search(rf"(?i)\bplatforms?\s+(?:\w+\s*(?:,|and|or|to)\s*)*{re.escape(pc)}(?!\w)", question):
                    extra.append((low.find("platform"), f"{r.stop_name} platform {pc}", [r.stop_id]))
                elif len(rest) >= 2 and r.stop_id not in found:
                    m = re.search(rf"(?<!\w){re.escape(rest.lower())}(?!\w)", low)
                    if m:
                        extra.append((m.start(), str(r.stop_name), [r.stop_id]))
        if extra:
            hits = [h for h in hits if not set(h[2]) & parents or len(hits) == 1 and not extra] + extra
    return [(n, ids) for _, n, ids in sorted(hits, key=lambda t: t[0])][:4]


def _span(f):
    """First and last service date of the feed."""
    lo, hi = [], []
    if "calendar" in f.members and len(R.GTFS.table(f, "calendar")):
        c = R.GTFS.table(f, "calendar")
        lo.append(c["start_date"].min())
        hi.append(c["end_date"].max())
    if "calendar_dates" in f.members and len(R.GTFS.table(f, "calendar_dates")):
        c = R.GTFS.table(f, "calendar_dates")
        lo.append(c["date"].min())
        hi.append(c["date"].max())
    return (min(lo), max(hi)) if lo else (None, None)


def _typical_day(f, weekday: int):
    """First date of the feed with that weekday, services and no exception."""
    a, b = _span(f)
    if a is None:
        return None
    exc = set(R.GTFS.table(f, "calendar_dates")["date"].str.strip()) if "calendar_dates" in f.members and "calendar" in f.members else set()
    d = pd.Timestamp(a)
    for _ in range(200):
        ymd = d.strftime("%Y%m%d")
        if ymd > b:
            break
        if d.weekday() == weekday and ymd not in exc and f.active_services(ymd):
            return d
        d += pd.Timedelta(days=1)
    return None


def _tt_line(t, limit=14) -> str:
    """Summary of a timetable frame: number of trips, first/last, duration, restrictions, intervals."""
    if not len(t):
        return "0 trips"
    a, b = t.iloc[0], t.iloc[-1]
    s = f"{len(t)} trips; first departs {a['departs']} (trip {a['trip_id']}), last departs {b['departs']} = {b['departs_local']} local (trip {b['trip_id']}), last arrives {b['arrives']} = {b['arrives_local']}"
    mn = sorted(set(t["minutes"].dropna()))
    if mn:
        s += f"; duration {r2(mn[0])} min" + (f" to {r2(mn[-1])} min" if len(mn) > 1 else "")
    gaps = (t["dep_s"].diff().dropna() / 60).round(2)
    if len(gaps):
        g = Counter(gaps)
        s += f"; interval {r2(float(gaps.min()))}" + (f" to {r2(float(gaps.max()))} min" if gaps.min() != gaps.max() else " min")
    for c, w in (("pickup_type", "boarding at the departure stop"), ("drop_off_type", "alighting at the arrival stop")):
        n = int((t[c].astype(str).str.strip() == "1").sum())
        if n:
            s += f"; {w} not allowed ({c}=1) on {n} of {len(t)}"
    if len(t) <= limit:
        s += "; departures: " + ", ".join(str(x)[:5] for x in t["departs"])
    return s


def gtfs_facts(var, f, question: str, context: str) -> list:
    out = []
    a, b = _span(f)
    year = int(a[:4]) if a and a[:4] == (b or a)[:4] else (int(a[:4]) if a else None)
    dates = [d for d in dates_in(question, year) if a is None or a <= d.strftime("%Y%m%d") <= b]
    ctx_dates = [d for d in dates_in(context, year) if a is None or a <= d.strftime("%Y%m%d") <= b]
    typical = None
    if not dates:
        low = question.lower()
        wd = next((i for i, w in enumerate(WEEKDAYS) if re.search(rf"\b{w}s?\b", low)), None)
        if wd is None and re.search(r"\bweekdays?\b|\bworking days?\b", low):
            wd = 1
        if wd is None and "weekend" in low:
            wd = 5
        if wd is not None:
            t = _typical_day(f, wd)
            if t is not None:
                dates, typical = [t], f"an ordinary {WEEKDAYS[wd].capitalize()} of the feed without exceptions"
        elif ctx_dates:
            dates = ctx_dates[:1]
    routes, stops, times = gtfs_routes(f, question), gtfs_stops(f, question), times_in(question)
    win = None
    m = re.search(r"between\s+(\d{1,2}:\d{2})\s+and\s+(\d{1,2}:\d{2})|from\s+(\d{1,2}:\d{2})\s+(?:to|until)\s+(\d{1,2}:\d{2})", question, re.I)
    if m:
        win = tuple(f"{x.zfill(5)}:00" for x in (m.group(1) or m.group(3), m.group(2) or m.group(4)))
    for d in dates[:2]:
        ymd = d.strftime("%Y%m%d")
        sv = f.services(ymd)
        run = list(sv.loc[sv["runs"], "service_id"])
        exc = sv[sv["exception"] != ""]
        line = f"{d.strftime('%A %d %B %Y')} ({ymd}{'; ' + typical if typical else ''}): services running: {', '.join(map(str, run[:12])) or 'none'}" + (" …" if len(run) > 12 else "") + f"; {int(f.active_trips(ymd).shape[0])} trips in all"
        if len(exc) and "calendar" in f.members:
            line += "; calendar_dates exceptions: " + ", ".join(f"{r.service_id} {r.exception}" for r in exc.head(8).itertuples()) + f"; weekday pattern without exceptions: {', '.join(map(str, list(sv.loc[sv['in_weekday_pattern'], 'service_id'])[:8])) or 'none'}"
        out.append(line)
        for rn in routes:
            t = f.timetable(ymd, route=rn)
            if not len(t):
                out.append(f"route {rn} on {ymd}: 0 trips")
            else:
                for (hd, _), g in t.groupby([t["headsign"].astype(str), t["direction_id"].astype(str) if "direction_id" in t else pd.Series("", index=t.index)]):
                    out.append(f"route {rn} towards {hd or '?'} on {ymd} (whole trips): {_tt_line(g)}")
            if len(exc) and "calendar" in f.members:
                tr, rt = R.GTFS.table(f, "trips"), R.GTFS.table(f, "routes")
                ids = rt[(rt.get("route_short_name", pd.Series("", index=rt.index)).astype(str).str.strip() == rn) | (rt["route_id"] == rn)]["route_id"]
                n = int((tr["route_id"].isin(ids) & tr["service_id"].isin(set(sv.loc[sv["in_weekday_pattern"], "service_id"]))).sum())
                out.append(f"route {rn}: the weekday pattern without exceptions would give {n} trips")
            for nm, ids in stops:
                v = f.timetable(ymd, route=rn, via=ids)
                out.append(f"route {rn} on {ymd}: {int(v['calls_at_via'].sum()) if len(v) else 0} of {len(v)} trips call at {nm}")
        for nm, ids in stops[:3]:
            for rn in (routes or [None])[:2]:
                t = f.timetable(ymd, route=rn, from_stop=ids)
                last = t["to_stop"].isin(ids) if len(t) else []
                t = t[~t["to_stop"].isin(ids)] if len(t) else t
                w = f"departures from {nm}" + (f" on route {rn}" if rn else " (all routes)") + f" on {ymd}"
                out.append(f"{w}: {_tt_line(t)}")
                if win:
                    x = f.timetable(ymd, route=rn, from_stop=ids, after=win[0], before=win[1])
                    x = x[~x["to_stop"].isin(ids)] if len(x) else x
                    out.append(f"{w} from {win[0][:5]} (included) to {win[1][:5]} (excluded): {_tt_line(x)}")
        for i in range(len(stops)):
            for j in range(len(stops)):
                if i == j or (not routes and abs(i - j) > 1):
                    continue
                for rn in (routes or [None])[:2]:
                    t = f.timetable(ymd, route=rn, from_stop=stops[i][1], to_stop=stops[j][1])
                    if not len(t):
                        continue
                    out.append(f"{stops[i][0]} to {stops[j][0]}" + (f" on route {rn}" if rn else "") + f" on {ymd}: {_tt_line(t, 6)}")
                    for tm in times[:3]:
                        g = t[t["departs"].astype(str).str.zfill(8) == tm]
                        if len(g):
                            out.append(f"  the trip departing {stops[i][0]} at {tm[:5]} (trip {g.iloc[0]['trip_id']}) arrives at {stops[j][0]} at {g.iloc[0]['arrives']}")
    lev = R.GTFS.table(f, "levels").set_index("level_id").to_dict("index") if "levels" in f.members else {}
    for nm, ids in stops[:4]:
        d = f.stop_facts(ids)
        for r in d.head(4).to_dict("records"):
            keep = {k: v for k, v in r.items() if k in ("stop_id", "stop_name", "location_type", "parent_station", "wheelchair_boarding", "wheelchair_boarding_effective", "platform_code", "level_id", "stop_lat", "stop_lon")}
            lv = lev.get(r.get("level_id"))
            out.append("stop record: " + ", ".join(f"{k}={v!r}" for k, v in keep.items()) + (f", level_index={lv.get('level_index')!r}, level_name={lv.get('level_name', '')!r}" if lv else ""))
        if len(d) > 4 and "location_type" in d:
            out.append(f"{nm}: {len(d)} stop records; location_type counts {dict(Counter(d['location_type'].astype(str).replace('', '0 (blank)')))}")
    lim = thresholds(question)
    if stops and (lim or re.search(r"(?i)how far|distance|nearest|closest", question)):
        st = R.GTFS.table(f, "stops")
        lat, lon = pd.to_numeric(st["stop_lat"], errors="coerce"), pd.to_numeric(st["stop_lon"], errors="coerce")
        from pyproj import Geod
        geod = Geod(ellps="WGS84")
        pos = {}
        for nm, ids in stops[:3]:
            i = st.index[(st["stop_id"] == ids[0]).values][0]
            if lat[i] != lat[i]:
                continue
            pos[nm] = (lon[i], lat[i])
            ok = lat.notna() & lon.notna()
            dist = geod.inv(np.full(int(ok.sum()), lon[i]), np.full(int(ok.sum()), lat[i]), lon[ok].to_numpy(), lat[ok].to_numpy())[2]
            lt = st.loc[ok, "location_type"].astype(str).str.strip().replace("", "0") if "location_type" in st else pd.Series("0", index=st.index[ok])
            oth = ~st.loc[ok, "stop_id"].isin(ids).to_numpy()
            for x in lim[:2]:
                inr = (dist <= x) & oth
                out.append(f"stop records within {r2(x)} m (geodesic) of {nm} ({ids[0]}), itself and its own platforms not counted: {int(inr.sum())}; by location_type {dict(Counter(lt[inr]))}")
        nms = list(pos)
        for i in range(len(nms)):
            for j in range(i + 1, len(nms)):
                out.append(f"geodesic distance {nms[i]} - {nms[j]}: {geod.inv(*pos[nms[i]], *pos[nms[j]])[2]:.2f} m")
    if routes and "shapes" in f.members and re.search(r"(?i)\blength|\bkm\b|kilomet|how long is", question):
        for rn in routes[:2]:
            for sid_, L, n in f.route_shapes(rn)[:3]:
                out.append(f"route {rn}: shape {sid_} is {L / 1000:.3f} km long (geodesic), used by {n} trips")
    if "transfers" in f.members and len(stops) >= 2:
        for i in range(len(stops)):
            for j in range(len(stops)):
                if i != j:
                    tr = f.transfer_rule(stops[i][1], stops[j][1])
                    for r in tr.head(3).itertuples():
                        out.append(f"transfers.txt {r.from_stop_id} -> {r.to_stop_id} ({stops[i][0]} to {stops[j][0]}): transfer_type {getattr(r, 'transfer_type', '')!r}, min_transfer_time {getattr(r, 'min_transfer_time', '')!r} s")
    if "pathways" in f.members and len(stops) >= 2:
        pw = R.GTFS.table(f, "pathways")
        nodes = set(pw["from_stop_id"]) | set(pw["to_stop_id"])
        modes = sorted({int(x) for x in pd.to_numeric(pw["pathway_mode"], errors="coerce").dropna()})
        for i in range(len(stops)):
            for j in range(i + 1, len(stops)):
                for x in [s for s in stops[i][1] if s in nodes][:2]:
                    for y in [s for s in stops[j][1] if s in nodes][:2]:
                        parts = []
                        for lab, ms in (("all pathways", None), ("without stairs (mode 2)", [k for k in modes if k != 2]), ("without stairs and escalators (modes 2, 4)", [k for k in modes if k not in (2, 4)])):
                            if ms is not None and ms == modes:
                                continue
                            t, p = f.pathway_time(x, y, modes=ms, return_path=True)
                            parts.append(f"{lab}: {'no path' if t is None else r2(t) + ' s via ' + ' > '.join(p)}")
                        out.append(f"pathways {x} ({stops[i][0]}) -> {y} ({stops[j][0]}): " + "; ".join(dict.fromkeys(parts)))
    return out


# ------------------------------------------------------------------------------------------------ property graph
def graph_facts(var, d, question: str) -> list:
    if not {"nodes", "edges"} <= set(d.tables):
        return []
    out = []
    nodes, edges = R.graph_nodes(d.sid), R.graph_edges(d.sid)
    labels = Counter(x for ls in nodes["labels"] for x in ls)
    rels = Counter(edges["relationship_type"])
    lab_of = dict(zip(nodes["node_id"], nodes["labels"]))

    def word(n):
        spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n).replace("_", " ").lower()
        return re.search(rf"(?<!\w){re.escape(n)}(?!\w)", question) or re.search(rf"(?<!\w){re.escape(spaced)}(?:s|es)?(?!\w)", question.lower()) or \
            (spaced.endswith("y") and re.search(rf"(?<!\w){re.escape(spaced[:-1])}ies(?!\w)", question.lower()))
    L = [x for x in labels if word(x)][:4]
    T = [x for x in rels if word(x)][:4]
    for x in L:
        out.append(f"nodes with label {x}: {labels[x]}" + "".join(f"; also carrying {y}: {d.count_nodes(x, y)}" for y in labels if y != x and 0 < d.count_nodes(x, y) < labels[x])[:260])
    for t in T:
        e = edges[edges["relationship_type"] == t]
        ends = Counter((lab_of.get(a, ["?"])[0], lab_of.get(b, ["?"])[0]) for a, b in zip(e["start_node_id"], e["end_node_id"])).most_common(4)
        out.append(f"relationship {t}: {len(e)} edges ({', '.join(f'{a} -> {b} x{n}' for (a, b), n in ends)}); distinct start nodes {e['start_node_id'].nunique()}, distinct end nodes {e['end_node_id'].nunique()}")
        for x in L:
            ids = {i for i, ls in lab_of.items() if x in ls}
            for side, col in (("outgoing", "start_node_id"), ("incoming", "end_node_id")):
                n = e.loc[e[col].isin(ids), col].nunique()
                if n:
                    deg = e[e[col].isin(ids)].groupby(col).size().sort_values(ascending=False)
                    nm = nodes.set_index("node_id")
                    nmc = next((c for c in nodes.columns if c.lower() in ("p.name", "p.title", "p.label")), None)
                    top = [(str(nm.loc[i, nmc]) if nmc and isinstance(nm.loc[i, nmc], str) else str(nm.loc[i, "original_id"]) if "original_id" in nm else str(i), int(k)) for i, k in deg[deg == deg.max()].items()][:5]
                    out.append(f"  {x} nodes with at least one {side} {t}: {n} of {labels[x]} = {100 * n / labels[x]:.2f}%; most {side} {t} edges on one {x}: {int(deg.max())} ({', '.join(a for a, _ in top)})")
        for c in [c for c in e.columns if c.startswith("p.") and e[c].notna().any()][:4]:
            v = pd.to_numeric(e[c], errors="coerce").dropna()
            if len(v) > 0.8 * e[c].notna().sum():
                out.append(f"  edge property {c} of {t}: {r2(float(v.min()))} to {r2(float(v.max()))}, mean {r2(float(v.mean()))}")
                for lim in thresholds(question)[:2]:
                    s = e[pd.to_numeric(e[c], errors="coerce") <= lim]
                    out.append(f"  {t} edges with {c} <= {r2(lim)}: {len(s)}; distinct start nodes {s['start_node_id'].nunique()}, distinct end nodes {s['end_node_id'].nunique()}")
    return out


def thresholds(question: str) -> list:
    """Distances/limits with a length unit written in the question, in metres."""
    out = []
    for m in re.finditer(r"(?<![\d.])(\d+(?:[.,]\d+)?)\s*(km|kilomet(?:re|er)s?|m|met(?:re|er)s?)\b", question):
        v = float(m.group(1).replace(",", "."))
        out.append(v * 1000 if m.group(2).lower().startswith("k") else v)
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------------------------------------ geographic features
def metric(g, text: str):
    """GeoDataFrame in a metre CRS (the projected CRS named in the text, the layer's own, or the local UTM zone)."""
    import describe as D
    e = D._epsg(g, text)
    return g.to_crs(e), e


def geo_facts(bind, fresh, question: str, context: str, hits) -> list:
    """Measures of the features that the question names by a value, and their relation to the other layers of the case."""
    out = []
    layers = [v for v, k, _ in bind if k == "geo"]
    if not layers:
        return out
    lim = thresholds(question)
    sel = []
    for var, col, val, idx in hits:
        v = f"{var}_points" if f"{var}_points" in W.DERIVED else var
        if v in layers:
            sel.append((v, col, val, idx))
    seen = set()
    M = {}

    def met(v):
        if v not in M:
            M[v] = metric(fresh(v), question + " " + context)
        return M[v]
    feats = []
    for v, col, val, idx in sel[:4]:
        g, e = met(v)
        rows = g.loc[[i for i in idx if i in g.index]]
        rows = rows[rows.geometry.notna() & ~rows.geometry.is_empty]
        if not len(rows) or (v, col, val) in seen:
            continue
        seen.add((v, col, val))
        geom = rows.geometry.iloc[0] if len(rows) == 1 else rows.geometry.make_valid().union_all()
        gt = geom.geom_type
        s = f"{v} [{col} = {val!r}] ({len(rows)} feature{'s' if len(rows) > 1 else ''}, EPSG:{e}): "
        if "Polygon" in gt:
            tot = float(g.geometry.area.sum())
            part = float(rows.geometry.area.sum())
            s += f"area {part:.2f} m2 = {part / 1e4:.4f} ha" + (f" ({100 * part / tot:.2f}% of the layer's {tot:.2f} m2)" if len(rows) > 1 and tot else "")
        elif "Line" in gt:
            tot = float(g.geometry.length.sum())
            part = float(rows.geometry.length.sum())
            s += f"length {part:.2f} m" + (f" ({100 * part / tot:.2f}% of the layer's {tot:.2f} m)" if len(rows) > 1 and tot else "")
        elif len(rows) <= 3:
            s += f"point x {geom.centroid.x:.2f}, y {geom.centroid.y:.2f}"
        else:
            continue
        out.append(s)
        feats.append((v, val, geom, e, set(rows.index)))
        for w in layers:
            h, e2 = met(w)
            if e2 != e:
                h = h.to_crs(e)
            h = h[h.geometry.notna() & ~h.geometry.is_empty]
            if w == v:
                h = h[~h.index.isin(rows.index)]
            if not len(h) or len(h) > 400000:
                continue
            if "Polygon" in gt:
                n = int(h.covered_by(geom).sum())
                if n and w != v:
                    out.append(f"  {w}: {n} of {len(h)} features inside it (boundary included)")
            for x in lim[:2]:
                n = int((h.distance(geom) <= x).sum())
                out.append(f"  {w}: {n} features within {r2(x)} m of it (limit included{', itself not counted' if w == v else ''})")
            if re.search(r"(?i)nearest|closest|how far|distance", question):
                dd = h.distance(geom)
                i = dd.idxmin()
                names = {c: (h.loc[i, c].item() if isinstance(h.loc[i, c], np.generic) else str(h.loc[i, c])[:60]) for c in list(h.columns)[:3] if c != "geometry"}
                out.append(f"  {w}: nearest feature at {dd.min():.2f} m: {names}")
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            if feats[i][3] == feats[j][3]:
                t = f"distance between {feats[i][1]!r} and {feats[j][1]!r}: {feats[i][2].distance(feats[j][2]):.2f} m in EPSG:{feats[i][3]}"
                try:
                    a, b = fresh(feats[i][0]), fresh(feats[j][0])
                    if a.crs is not None and a.crs.is_geographic and "Point" in feats[i][2].geom_type and "Point" in feats[j][2].geom_type:
                        from pyproj import Geod
                        p1, p2 = a.loc[list(feats[i][4])[0]].geometry, b.loc[list(feats[j][4])[0]].geometry
                        t += f"; on the WGS84 ellipsoid {Geod(ellps='WGS84').inv(p1.x, p1.y, p2.x, p2.y)[2]:.2f} m"
                except Exception:
                    pass
                out.append(t)
    return out


# ------------------------------------------------------------------------------------------------ 3D, BIM, tables
def class_names(bind, fresh, values) -> dict:
    """Names of raster classes found in the case: code/label columns of a table or list, or 'code = name' lines of a guide."""
    import describe as D
    vals = {str(int(v)) for v in values if float(v).is_integer()}
    for lab, df, sid, kind in D._frames(bind, fresh):
        for c in df.columns:
            try:
                k = df[c].map(lambda v: str(int(float(v))) if str(v).replace(".", "", 1).isdigit() else None)
            except Exception:
                continue
            if len(set(k.dropna()) & vals) >= max(2, 0.5 * len(vals)) and len(df) < 400:
                txt = [x for x in df.columns if x != c and df[x].dropna().map(lambda v: isinstance(v, str) and len(v) < 80).all() and df[x].notna().mean() > 0.6 and not df[x].dropna().str.match(r"#?[0-9a-fA-F]{6}$").all()]
                txt.sort(key=lambda x: 0 if re.search(r"(?i)name|label|class|desc|bezeich|libell", str(x)) else 1)
                if txt:
                    return {a: str(b) for a, b in zip(k, df[txt[0]]) if a in vals}
    out = {}
    for var, kind, sids in bind:
        if kind in ("doc", "json"):
            t = R.doc(sids[0]) if kind == "doc" else json.dumps(fresh(var), ensure_ascii=False)
            for v in vals:
                m = re.search(rf"(?<![\d.]){v}\s*(?:=|:|-|–|\|)\s*\**([A-Za-z][A-Za-z /()-]{{2,40}})", t[:60000])
                if m:
                    out.setdefault(v, m.group(1).strip())
    return out if len(out) >= max(2, 0.5 * len(vals)) else {}


def raster_facts(bind, fresh, question: str, hits) -> list:
    """Class areas or statistics of the rasters (whole grid and inside a small polygon layer) and differences between two matching rasters."""
    out = []
    rs = [(v, fresh(v)) for v, k, _ in bind if k == "raster"]
    rs = [(v, r) for v, r in rs if r.array.size <= 40_000_000][:4]
    if not rs:
        return out
    zones = []
    for v, k, _ in bind:
        if k == "geo" and v not in W.DERIVED:
            g = fresh(v)
            if len(g) and g.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all():
                named = [(col, val, idx) for var, col, val, idx in hits if var == v and len(idx) <= 5]
                if named:
                    zones += [(f"{v} [{col} = {val!r}]", g.loc[idx]) for col, val, idx in named[:2]]
                elif len(g) <= 3:
                    zones.append((v, g))
    lim = thresholds(question)
    info = {}
    for v, r in rs:
        a = r.array
        ok = a[~np.isnan(a)]
        u = np.unique(ok) if ok.size else np.array([])
        cat = 0 < len(u) <= 30 and bool((u % 1 == 0).all())
        names = class_names(bind, fresh, u) if cat else {}
        info[v] = (a, cat, names)
        for zl, z in [("whole grid", None)] + zones[:2]:
            try:
                c = r.counts(z)
            except Exception:
                continue
            n = int(c["pixels"].sum())
            if not n:
                continue
            if cat:
                out.append(f"{v}, {zl}: {n} valid cells; " + "; ".join(f"class {int(x.value)}{' ' + names[str(int(x.value))] if str(int(x.value)) in names else ''}: {int(x.pixels)} cells, {x.area_m2 / 1e4:.2f} ha, {100 * x.area_m2 / c['area_m2'].sum():.2f}%" for x in c.itertuples())[:900])
            else:
                m = None if z is None else r.mask(z)
                w = a[~np.isnan(a) & (True if m is None else m)]
                out.append(f"{v}, {zl}: {n} valid cells of {a.size if m is None else int(m.sum())}; min {w.min():.3f}, mean {w.mean():.3f}, max {w.max():.3f}" + "".join(f"; cells >= {r2(x)}: {int((w >= x).sum())}" for x in lim[:2]))
    for i in range(len(rs)):
        for j in range(len(rs)):
            if i == j or rs[i][1].shape != rs[j][1].shape or (info[rs[i][0]][1] and j < i):
                continue
            (va, ra), (vb, rb) = rs[i], rs[j]
            a, cat, names = info[va]
            b, cat2, _ = info[vb]
            for zl, z in [("whole grid", None)] + zones[:1]:
                m = np.ones(a.shape, bool) if z is None else ra.mask(z)
                ok = m & ~np.isnan(a) & ~np.isnan(b)
                if not ok.any():
                    continue
                if cat and cat2:
                    pairs = Counter(zip(a[ok].astype(int), b[ok].astype(int)))
                    ch = sum(n for (x, y), n in pairs.items() if x != y)
                    nm = lambda x: f"{x}{' ' + names[str(x)] if str(x) in names else ''}"
                    out.append(f"{va} -> {vb}, {zl}: {int(ok.sum())} cells valid in both, {ch} changed class; " + "; ".join(f"{nm(x)} -> {nm(y)}: {n} cells" for (x, y), n in sorted(((k, n) for k, n in pairs.items() if k[0] != k[1]), key=lambda t: -t[1])[:8]))
                elif not cat and not cat2 and np.nanmean(a) >= np.nanmean(b):
                    d = a[ok] - b[ok]
                    out.append(f"{va} minus {vb}, {zl}: {int(ok.sum())} cells valid in both ({100 * ok.sum() / m.sum():.2f}%); min {d.min():.3f}, mean {d.mean():.3f}, max {d.max():.3f}" + "".join(f"; cells >= {r2(x)}: {int((d >= x - 1e-9).sum())}, their mean {d[d >= x - 1e-9].mean():.3f}" for x in lim[:2] if (d >= x - 1e-9).any()))
    return out


def city_facts(var, m, question: str) -> list:
    out = []
    ids = [i for i in m.raw if len(str(i)) >= 4 and re.search(rf"(?<![\w.]){re.escape(str(i))}(?![\w])", question)]
    if not ids:
        ids = [i for i in m.raw if len(str(i).split(".")[-1]) >= 6 and re.search(rf"(?<!\d){re.escape(str(i).split('.')[-1])}(?!\d)", question)]
    for oid in ids[:3]:
        o = m.raw[oid]
        at = {k: v for k, v in o["attributes"].items() if not isinstance(v, (list, dict))}
        out.append(f"{oid}: type {o['type']}, children {len(o['children'])}, attributes {json.dumps(at, ensure_ascii=False, default=str)[:420]}")
        lods = sorted({g["lod"] for x in [oid] + list(o["children"]) if x in m.raw for g in m.raw[x]["geometry"]})
        for lod in lods:
            try:
                s = m.surfaces(oid, lod)
                by = s.groupby("semantic")["area"].sum().round(2).to_dict()
                rf = s[s["semantic"] == "RoofSurface"]
                t = f"  LoD {lod}: surface area by type (m2) {by}; volume {m.volume(oid, lod):.2f} m3; z {s['zmin'].min():.2f} to {s['zmax'].max():.2f}"
                if len(rf):
                    t += f"; roof tilts {sorted(rf['tilt'].round(2).unique().tolist())[:6]}, roof area with tilt < 10 degrees {rf[rf['tilt'] < 10]['area'].sum():.2f}, tilt >= 10 degrees {rf[rf['tilt'] >= 10]['area'].sum():.2f}"
                out.append(t)
            except Exception:
                continue
    return out


def ifc_facts(var, m, question: str) -> list:
    out = []
    sp = R.ifc_spaces(m.sid)
    for r in sp.to_dict("records"):
        for c in ("Name", "LongName"):
            n = str(r.get(c) or "")
            if len(n) >= 2 and re.search(rf"(?<![\w.]){re.escape(n)}(?![\w])", question) and (not n.isdigit() or re.search(rf"(?i)\b(space|room|raum|zone|hall)s?\b[^.?;]{{0,40}}(?<!\d){re.escape(n)}(?!\d)", question)):
                pr = {k: v for k, v in r.items() if v is not None and str(v) not in ("nan", "")}
                out.append(f"space {n}: {json.dumps(pr, ensure_ascii=False, default=str)[:600]}")
                try:
                    g = m.shape(str(r["Name"]))
                    out.append(f"  body geometry: footprint {g['footprint_area']:.3f} m2, bounding-box area {g['bbox_area']:.3f} m2, z {g['zmin']:.3f} to {g['zmax']:.3f} m")
                except Exception:
                    pass
                break
        if len(out) >= 8:
            break
    return out


def table_facts(bind, fresh, question: str, hits, maxn=10) -> list:
    """Row counts for the values of a table that the question names, alone and combined (values of one column are taken together)."""
    out = []
    by = {}
    yearcols = {}

    def ambiguous_year(var, val):
        """A bare year that several year columns of the table could mean."""
        if not (isinstance(val, int) and 1800 <= val <= 2100):
            return False
        if var not in yearcols:
            df = fresh(var)
            yearcols[var] = [c for c in df.columns if c != "geometry" and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and df[c].notna().any() and df[c].min() >= 1500 and df[c].max() <= 2150]
        return len(yearcols[var]) > 1
    for var, col, val, idx in hits:
        if not ambiguous_year(var, val):
            by.setdefault(var, {}).setdefault(col, []).append((val, set(idx)))
    for var, cols in by.items():
        n = len(fresh(var))
        if n < 4:
            continue
        for col, vs in list(cols.items())[:4]:
            for val, idx in vs[:4]:
                if len(idx) > 1:
                    out.append(f"{var}: {len(idx)} of {n} rows with {col} == {val!r} ({100 * len(idx) / n:.2f}%)")
            if len(vs) > 1:
                u = set().union(*(i for _, i in vs))
                out.append(f"{var}: {len(u)} of {n} rows with {col} in ({', '.join(repr(v) for v, _ in vs[:5])}) ({100 * len(u) / n:.2f}%)")
        keys = [c for c in cols if sum(len(i) for _, i in cols[c]) > 3][:3]
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ca, cb = keys[i], keys[j]
                ub = set().union(*(x for _, x in cols[cb]))
                nb = f"{cb} in ({', '.join(repr(v) for v, _ in cols[cb][:4])})" if len(cols[cb]) > 1 else f"{cb} == {cols[cb][0][0]!r}"
                for val, idx in cols[ca][:4]:
                    k = len(idx & ub)
                    if idx and ub:
                        out.append(f"{var}: {k} rows with {ca} == {val!r} and {nb} ({100 * k / len(idx):.2f}% of the {len(idx)} rows with {ca} == {val!r}; {100 * k / len(ub):.2f}% of the {len(ub)} rows with {nb})")
        if len(out) >= maxn:
            break
    return out[:maxn + 4]


def code_labels(bind, fresh) -> dict:
    """{label: [(variable, column, code text)]} from data dictionaries that list codes and labels per column."""
    import describe as D
    key = ("codelabels", tuple(x for _, _, ss in bind for x in ss))
    if key in R._CACHE:
        return R._CACHE[key]
    fr = D._frames(bind, fresh)
    tables = [(lab, df) for lab, df, sid, kind in fr if kind in ("table", "geo")]
    out: dict = {}
    for lab, df, sid, kind in fr:
        if len(df.columns) < 3 or not 4 <= len(df) <= 8000:
            continue
        cols = list(df.columns)
        fc = None
        for c in cols:
            try:
                u = {D._nv(x) for x in df[c].dropna().unique()[:3000] if isinstance(x, str)}
            except Exception:
                continue
            m = sum(1 for _, t in tables if t is not df for x in t.columns if D._nv(x) in u)
            if m >= 2 and (fc is None or m > fc[1]):
                fc = (c, m)
        if not fc:
            continue
        cc = next((c for c in cols if c != fc[0] and re.search(r"(?i)code|value|format|key|wert|valeur", str(c))), None)
        lc = next((c for c in cols if c not in (fc[0], cc) and re.search(r"(?i)label|meaning|description|desc|name|definition|text", str(c))), None)
        if cc is None or lc is None:
            continue
        for f, code, label in zip(df[fc[0]], df[cc], df[lc]):
            if not isinstance(label, str) or not label.strip() or code is None or str(code) in ("", "nan", "None"):
                continue
            ct = str(int(code)) if isinstance(code, (int, float)) and float(code).is_integer() else str(code).strip()
            for var, t in tables:
                for c in t.columns:
                    if D._nv(c) == D._nv(f):
                        out.setdefault(D._nv(label), []).append((var, c, ct))
    R._CACHE[key] = out
    return out


def date_facts(bind, fresh, question: str) -> list:
    """Counts of records by the weekdays, clock windows, months, years and dates that the question names, per date column."""
    out = []
    low = question.lower()
    days = [i for i, w in enumerate(WEEKDAYS) if re.search(rf"\b{w}s?\b", low)]
    wend, wday = bool(re.search(r"\bweekends?\b", low)), bool(re.search(r"\bweekdays?\b|\bworking days?\b", low))
    m = re.search(r"between\s+(\d{1,2}:\d{2})\s+and\s+(\d{1,2}:\d{2})|from\s+(\d{1,2}:\d{2})\s+(?:to|until)\s+(\d{1,2}:\d{2})", low)
    win = tuple(gx for gx in ((m.group(1) or m.group(3)), (m.group(2) or m.group(4)))) if m else None
    dates = dates_in(question)[:3]
    years = sorted({int(y) for y in re.findall(r"(?<![\d.-])((?:19|20)\d{2})(?![\d-])", question)} - {d.year for d in dates})[:3]
    frames = [(v, fresh(v)) for v, k, _ in bind if k in ("table", "geo") and v not in W.DERIVED]
    ndate = sum(sum(pd.api.types.is_datetime64_any_dtype(d[c]) for c in d.columns if c != "geometry") for _, d in frames)
    if ndate != 1 or any(re.search(r"(?i)year|jahr|annee|anno", str(c)) for _, d in frames for c in d.columns):
        years = []                                     # a bare year is ambiguous when there are several date columns or a year column
    if not (days or wend or wday or win or dates or years):
        return out
    for var, kind, sids in bind:
        if kind not in ("table", "geo") or (var in W.DERIVED and W.DERIVED[var][1] != "child"):
            continue
        df = fresh(var)
        dc = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].notna().sum() > 2][:2]
        for c in dc:
            t = df[c]
            n = int(t.notna().sum())
            has_time = bool((t.dropna().dt.normalize() != t.dropna()).any())
            p = lambda k: f"{k} of {n} rows ({100 * k / n:.2f}%)"
            if days:
                out.append(f"{var}.{c} on {'/'.join(WEEKDAYS[i].capitalize() for i in days)}: {p(int(t.dt.dayofweek.isin(days).sum()))}")
            if wend:
                out.append(f"{var}.{c} on Saturday or Sunday: {p(int((t.dt.dayofweek >= 5).sum()))}")
            if wday:
                out.append(f"{var}.{c} on Monday to Friday: {p(int((t.dt.dayofweek < 5).sum()))}")
            if win and has_time:
                s = t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second
                a, b = (R.gtfs_seconds(x + ":00") for x in win)
                w = (s >= a) & (s < b)
                out.append(f"{var}.{c} with {win[0]} <= time < {win[1]}: {p(int(w.sum()))}; of these Monday to Friday: {int((w & (t.dt.dayofweek < 5)).sum())}; Saturday/Sunday: {int((w & (t.dt.dayofweek >= 5)).sum())}")
            for d in dates:
                out.append(f"{var}.{c} on {d:%Y-%m-%d}: {int((t.dt.normalize() == d).sum())} rows; before: {int((t < d).sum())}; on or after: {int((t >= d).sum())}; after: {int((t.dt.normalize() > d).sum())}")
            for y in years:
                k = int((t.dt.year == y).sum())
                if k:
                    out.append(f"{var}.{c} in {y}: {p(k)}")
    return out[:8]


def value_hits(bind, fresh, question: str) -> list:
    """(variable, column, value, row index list) for the values of tables/layers that the question names."""
    import describe as D
    ix = D.value_index(bind, fresh)
    try:
        labels = code_labels(bind, fresh)
    except Exception:
        labels = {}
    words = [(m.group(0), m.start(), m.end()) for m in D._WORD.finditer(question)]
    used, out = set(), []
    for n in range(8, 0, -1):
        for i in range(len(words) - n + 1):
            if any(j in used for j in range(i, i + n)):
                continue
            k = D._nv(question[words[i][1]:words[i + n - 1][2]])
            if n == 1 and k not in ix and k not in labels and k.endswith("s") and len(k) > 4:       # plural of a one-word label
                k = k[:-1]
            if not k or (k not in ix and k not in labels) or (n == 1 and (k in D.STOP or len(k) < 2 or (k.isdigit() and len(k) < 3))) or all(t in D.STOP for t in k.split()):
                continue
            got = False
            for var, col, ct in labels.get(k, [])[:3]:
                s = fresh(var)[col]
                v = s.map(lambda x: str(int(x)) if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and float(x).is_integer() else str(x).strip())
                idx = list(s.index[v == ct])
                if idx and len(set(idx)) == len(idx):
                    lit = int(ct) if pd.api.types.is_numeric_dtype(s) and re.fullmatch(r"-?\d+", ct) else ct
                    out.append((var, col, Labelled(lit, question[words[i][1]:words[i + n - 1][2]]), idx))
                    got = True
            for lab, col, val, cnt in sorted(ix.get(k, []), key=lambda h: h[3])[:4]:
                var = lab.split(".")[0].split("[")[0]
                kind = next((kd for v, kd, _ in bind if v == var), None)
                if kind not in ("table", "geo") or lab != var:
                    continue
                df = fresh(var)
                s = df[col]
                v = s.map(lambda x: str(int(x)) if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and float(x).is_integer() else str(x))
                idx = list(df.index[v == val])
                if idx and len(set(idx)) == len(idx):
                    lit = int(val) if pd.api.types.is_numeric_dtype(s) and re.fullmatch(r"-?\d+", val) else val
                    out.append((var, col, lit, idx))
                    got = True
            if got:
                used.update(range(i, i + n))
    out += letter_hits(bind, fresh, question)
    seen, uniq = set(), []
    for var, col, val, idx in out:
        if (var, col, val) not in seen:
            seen.add((var, col, val))
            uniq.append((var, col, val, idx))
    return uniq


def letter_hits(bind, fresh, question: str) -> list:
    """Single-letter classes (rating bands and the like) named in the question, with ranges such as 'A to C'."""
    let = set(re.findall(r"(?<![\w'.])([B-HJ-Z])(?![\w'.])", question))
    if re.search(r"(?i:rated|rating|band|class|grade|label|category|score|or|and)\s+A(?![\w'])|(?<!\w)A\s+(?i:to|or|and|-)\s+[B-H]\b", question):
        let.add("A")
    for a, b in re.findall(r"(?<!\w)([A-Z])\s*(?:to|-|–)\s*([A-Z])(?!\w)", question):
        if a < b:
            let |= {chr(c) for c in range(ord(a), ord(b) + 1)}
    if not let:
        return []
    out = []
    for var, kind, _ in bind:
        if kind not in ("table", "geo") or var in W.DERIVED:
            continue
        df = fresh(var)
        for c in df.columns:
            if c == "geometry" or not R._is_text(df[c]):
                continue
            u = df[c].dropna().unique()
            if 2 <= len(u) <= 12 and sum(len(str(x).strip()) == 1 for x in u) >= 0.8 * len(u) and let & {str(x).strip() for x in u}:
                for x in sorted(let & {str(x).strip() for x in u}):
                    out.append((var, c, x, list(df.index[df[c].astype(str).str.strip() == x])))
    return out


def image_facts(var, im, question: str) -> list:
    """OCR texts printed next to the labels that the question names."""
    d = im.ocr
    if not len(d):
        return []
    out = []
    texts = d["text"].astype(str).str.strip()
    long = [t for t in texts.unique() if len(re.sub(r"[^A-Za-z0-9]", "", t)) >= 4]
    for t in phrases_in(question, long)[:4]:
        n0 = len(W.SEARCH)
        im.near(t, n=6)
        out += [x for x in W.SEARCH[n0:] if " near " in x]
    return out


def facts(bind, fresh, question: str, context: str = "", max_chars: int = 5200) -> str:
    """Facts for the entities named in the question (empty when nothing is recognised)."""
    out = []
    try:
        hits = value_hits(bind, fresh, question)
    except Exception:
        hits = []
    for var, kind, sids in bind:
        try:
            if kind == "gtfs":
                out += gtfs_facts(var, fresh(var), question, context)
            elif kind == "sqlite":
                out += graph_facts(var, fresh(var), question)
            elif kind == "cityjson":
                out += city_facts(var, fresh(var), question)
            elif kind == "ifc":
                out += ifc_facts(var, fresh(var), question)
            elif kind == "image":
                out += image_facts(var, fresh(var), question)
        except Exception:
            continue
    try:
        out += raster_facts(bind, fresh, question, hits)
    except Exception:
        pass
    try:
        out += geo_facts(bind, fresh, question, context, hits)
    except Exception:
        pass
    try:
        out += table_facts(bind, fresh, question, hits)
    except Exception:
        pass
    try:
        out += date_facts(bind, fresh, question)
    except Exception:
        pass
    W.LOG.clear()
    W.SEARCH.clear()
    W.READS.clear()
    lines, used = [], 0
    for x in dict.fromkeys(out):
        if used + len(x) > max_chars:
            break
        lines.append(x)
        used += len(x)
    return "\n".join("- " + x if not x.startswith("  ") else "  - " + x.strip() for x in lines)
