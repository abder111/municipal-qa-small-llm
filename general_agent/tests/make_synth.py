"""Synthetic development suite: fictional municipal data in the file formats of the challenge, with questions whose reference
answers follow from how the data was generated. No challenge source (Train or Test) is read here.

Writes cache/dev/synth/<file>, cache/dev/synth/SynthManifest.csv (Source_IDs SRC_5e57...) and cache/dev/Synth.csv
(columns of Train.csv plus Required: typed elements checked by score_dev.py).
Usage: python tests/make_synth.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import sys
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "cache" / "dev" / "synth"
OUT.mkdir(parents=True, exist_ok=True)
MAN, QS = [], []
rnd = random.Random(20261204)
nprnd = np.random.default_rng(20261204)


def src(name, data=None, writer=None):
    """Register a synthetic source file; returns its Source_ID."""
    sid = "SRC_5e57" + hashlib.sha1(name.encode()).hexdigest()[:8]
    p = OUT / f"{sid}__{name}"
    if data is not None:
        p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    else:
        writer(p)
    MAN.append({"Source_ID": sid, "File": str(p.relative_to(ROOT)), "Source_Set": "Synthetic", "Original_File": name})
    return sid


def num(v, nd=2, tol=None):
    v = round(float(v), nd)
    return {"t": "num", "v": v, "tol": 0.5 * 10 ** (-nd) + 1e-9 if tol is None else tol}


def st(v):
    return {"t": "str", "v": v}


def rx(v):
    return {"t": "re", "v": v}


def yn(v):
    return {"t": "yn", "v": v}


def q(case, domain, sids, ctx, question, answer, req):
    QS.append({"ID": str(uuid.uuid5(uuid.NAMESPACE_URL, "synth:" + question)), "Case_ID": case, "Domain": domain, "Question": question, "Context": ctx,
               "Source_IDs": json.dumps(sids), "Answer": answer, "Required": json.dumps(req)})


def csv_text(rows, header, sep=","):
    import io
    b = io.StringIO()
    w = csv.writer(b, delimiter=sep, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return b.getvalue()


# ================================================================================================ 1 GTFS
def hms(s):
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def gtfs():
    stops = [("C1", "Norvale Central", "", 1), ("C1a", "Norvale Central Platform 1", "C1", 0), ("C1b", "Norvale Central Platform 2", "C1", 0), ("E1", "Norvale Central North Entrance", "C1", 2),
             ("E2", "Norvale Central River Entrance", "C1", 2), ("G1", "Concourse", "C1", 3), ("G2", "Mezzanine", "C1", 3)]
    names = ["Harbour Square", "Mill Lane", "Orchard Road", "Saltworks", "Kestrel Hill", "University Gate", "Hospital", "Weaver Street", "Old Quarry", "Airport Terminal"]
    for i, n in enumerate(names):
        stops.append((f"S{i + 1:02d}", n, "", 0))
    wb = {"C1": "1", "C1a": "", "C1b": "", "E1": "1", "E2": "2", "G1": "", "G2": "", "S01": "1", "S02": "1", "S03": "0", "S04": "2", "S05": "", "S06": "1", "S07": "1", "S08": "2", "S09": "", "S10": "1"}
    S = {}
    S["stops.txt"] = csv_text([(a, n, 52.1 + 0.004 * i, 4.6 + 0.006 * i, lt, p, wb[a]) for i, (a, n, p, lt) in enumerate(stops)],
                              ["stop_id", "stop_name", "stop_lat", "stop_lon", "location_type", "parent_station", "wheelchair_boarding"])
    S["agency.txt"] = csv_text([("NV", "Norvale Vervoer", "https://example.org", "Europe/Amsterdam")], ["agency_id", "agency_name", "agency_url", "agency_timezone"])
    S["routes.txt"] = csv_text([("R12", "NV", "12", "Harbour Square - Kestrel Hill", 3), ("R7X", "NV", "7X", "Airport Express", 3), ("RT1", "NV", "T1", "University Tram", 0), ("RN3", "NV", "N3", "Night bus", 3)],
                               ["route_id", "agency_id", "route_short_name", "route_long_name", "route_type"])
    S["calendar.txt"] = csv_text([("WK", 1, 1, 1, 1, 1, 0, 0, "20260601", "20260831"), ("SA", 0, 0, 0, 0, 0, 1, 0, "20260601", "20260831"), ("SU", 0, 0, 0, 0, 0, 0, 1, "20260601", "20260831"),
                                  ("FN", 0, 0, 0, 0, 1, 1, 0, "20260601", "20260831")],
                                 ["service_id", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "start_date", "end_date"])
    S["calendar_dates.txt"] = csv_text([("WK", "20260617", 2), ("SU", "20260617", 1), ("FN", "20260717", 2)], ["service_id", "date", "exception_type"])
    trips, st_rows = [], []

    def trip(route, service, tid, direction, head, calls, start, wheel="1"):
        trips.append((route, service, tid, head, direction, wheel))
        t = start
        for k, (sid, dt, pick, drop) in enumerate(calls):
            t += dt
            st_rows.append((tid, hms(t), hms(t), sid, k + 1, pick, drop))
    r12 = [("S01", 0, 0, 0), ("S02", 240, 0, 0), ("C1a", 300, 0, 0), ("S03", 360, 0, 0), ("S05", 420, 0, 1)]
    n12 = 0
    for k, start in enumerate(range(6 * 3600 + 600, 21 * 3600, 1800)):
        trip("R12", "WK", f"12-WK-{k:02d}", 0, "Kestrel Hill", r12, start)
        n12 += 1
    for k, start in enumerate(range(8 * 3600, 19 * 3600, 3600)):
        trip("R12", "SU", f"12-SU-{k:02d}", 0, "Kestrel Hill", r12, start)
    t1 = [("S06", 0, 0, 0), ("S07", 180, 0, 0), ("C1b", 420, 0, 0), ("S08", 300, 0, 0)]
    for k, start in enumerate(range(6 * 3600, 23 * 3600, 900)):
        trip("RT1", "WK", f"T1-WK-{k:02d}", 0, "Weaver Street", t1, start)
    for k, start in enumerate(range(7 * 3600, 22 * 3600, 1200)):
        trip("RT1", "SA", f"T1-SA-{k:02d}", 0, "Weaver Street", t1, start)
    for k, start in enumerate(range(9 * 3600, 20 * 3600, 1800)):
        trip("RT1", "SU", f"T1-SU-{k:02d}", 0, "Weaver Street", t1, start)
    x7 = [("C1a", 0, 0, 1), ("S07", 420, 0, 0), ("S10", 1080, 1, 0)]
    x7b = [("C1a", 0, 0, 1), ("S10", 1320, 1, 0)]
    for k, start in enumerate(range(5 * 3600 + 900, 20 * 3600, 3600)):
        trip("R7X", "WK", f"7X-WK-{k:02d}", 0, "Airport Terminal", x7 if k % 3 else x7b, start, "2" if k % 4 == 0 else "1")
    n3 = [("C1a", 0, 0, 1), ("S09", 900, 0, 0), ("S04", 600, 1, 0)]
    for k, start in enumerate([23 * 3600 + 1800, 24 * 3600 + 2400, 25 * 3600 + 3000]):
        trip("RN3", "FN", f"N3-FN-{k:02d}", 0, "Saltworks", n3, start)
    S["trips.txt"] = csv_text(trips, ["route_id", "service_id", "trip_id", "trip_headsign", "direction_id", "wheelchair_accessible"])
    S["stop_times.txt"] = csv_text(st_rows, ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence", "pickup_type", "drop_off_type"])
    S["transfers.txt"] = csv_text([("C1a", "C1b", 2, 300), ("C1b", "C1a", 2, 300), ("S01", "S02", 3, "")], ["from_stop_id", "to_stop_id", "transfer_type", "min_transfer_time"])
    S["pathways.txt"] = csv_text([("P1", "E1", "G1", 1, 1, 40), ("P2", "E2", "G1", 1, 1, 65), ("P3", "G1", "G2", 2, 1, 30), ("P4", "G1", "G2", 5, 1, 75), ("P5", "G2", "C1b", 1, 1, 25), ("P6", "G1", "C1a", 1, 1, 35)],
                                 ["pathway_id", "from_stop_id", "to_stop_id", "pathway_mode", "is_bidirectional", "traversal_time"])
    S["SourceGuide.md"] = """# Norvale timetable packet (fictional)
A frozen GTFS Schedule feed for summer 2026. Service days follow calendar.txt, corrected by calendar_dates.txt (1 = service added, 2 = service removed).
Times above 24:00:00 belong to the service day on which the trip started. All times are local (Europe/Amsterdam).
pickup_type 1 means no boarding at that stop, drop_off_type 1 means no alighting. A blank wheelchair_boarding value on a platform means no information of its own; the parent station value applies.
Pathway modes: 1 walkway, 2 stairs, 5 elevator. The feed is a schedule, not a record of what was operated."""
    ids = {n: src("norvale_" + n if n == "SourceGuide.md" else n, d) for n, d in S.items()}
    # GTFS members must keep their standard names
    sids = list(ids.values())
    ctx = "Use the frozen Norvale timetable feed. Apply calendar.txt together with calendar_dates.txt. Times are scheduled local times. Do not assume live operation."
    c, d = "syn-gtfs", "transport"
    nt = {s: sum(1 for t in trips if t[0] == "RT1" and t[1] == s) for s in ("WK", "SA", "SU")}
    q(c, d, sids, ctx, "Wednesday 17 June 2026 is a local holiday. Which service pattern runs that day according to the feed, and how many tram T1 trips does that give? How many would the ordinary Wednesday pattern have given?",
      f"The Sunday service (SU) runs instead of WK: {nt['SU']} T1 trips instead of {nt['WK']}.", [rx(r"\bSU\b|Sunday"), num(nt["SU"], 0), num(nt["WK"], 0)])
    d12 = [x for x in st_rows if x[0].startswith("12-WK") and x[3] == "S01"]
    q(c, d, sids, ctx, "On Monday 8 June 2026, when are the first and the last scheduled departures of route 12 from Harbour Square, and how many departures are there in total that day?",
      f"First {d12[0][2]}, last {d12[-1][2]}, {len(d12)} departures.", [rx(d12[0][2][:5]), rx(d12[-1][2][:5]), num(len(d12), 0)])
    q(c, d, sids, ctx, "A leaflet says every 7X bus to the airport calls at the Hospital. On a normal weekday, how many 7X trips run and how many of them actually serve Hospital? Is the leaflet right?",
      "No.", [yn("No"), num(sum(1 for t in trips if t[0] == "R7X"), 0), num(sum(1 for x in st_rows if x[0].startswith("7X") and x[3] == "S07"), 0)])
    q(c, d, sids, ctx, "The last N3 night bus of the Friday 12 June 2026 service day leaves Norvale Central at what local date and clock time, and when does it reach Saltworks?",
      "Saturday 13 June 2026 at 01:50, arriving 02:15.", [rx(r"13 June|June 13|2026-06-13|13/06/2026"), rx(r"0?1:50"), rx(r"0?2:15")])
    arr = next(x for x in st_rows if x[0] == "T1-WK-08" and x[3] == "C1b")
    q(c, d, sids, ctx, "On a Tuesday in June, the tram T1 trip that leaves University Gate at 08:00 arrives at Norvale Central. From that arrival, can a passenger make a route 12 departure at Norvale Central Platform 1 at 08:19 if the feed's minimum transfer time between the two platforms is respected? Give the arrival time and the earliest allowed boarding time.",
      "", [rx(arr[1][:5]), rx(hms(8 * 3600 + 600 + 300)[:5]), yn("Yes" if 8 * 3600 + 900 <= 8 * 3600 + 19 * 60 else "No")])
    q(c, d, sids, ctx, "For someone who cannot use stairs, what is the shortest pathway time from the River Entrance to Platform 2 at Norvale Central, and how much longer is that than the route using the stairs?",
      "165 s against 120 s: 45 s longer.", [num(165, 0), num(45, 0)])
    q(c, d, sids, ctx, "Counting only the rows of stops.txt, how many have wheelchair_boarding 1, how many have 2 and how many are blank? Does the blank on Norvale Central Platform 2 mean that platform is inaccessible?",
      "", [num(sum(v == "1" for v in wb.values()), 0), num(sum(v == "2" for v in wb.values()), 0), num(sum(v == "" for v in wb.values()), 0), yn("No")])
    am = [x for x in st_rows if x[0].startswith("T1-WK") and x[3] == "C1b" and 7 * 3600 <= sum(int(a) * b for a, b in zip(x[2].split(":"), (3600, 60, 1))) < 9 * 3600]
    q(c, d, sids, ctx, "How many weekday T1 trams depart from Norvale Central Platform 2 between 07:00 and 09:00 (07:00 included, 09:00 excluded), and what is the scheduled headway between them in minutes?",
      f"{len(am)} departures, every 15 minutes.", [num(len(am), 0), num(15, 0)])
    q(c, d, sids, ctx, "Does the N3 run on the night of Friday 17 July 2026? And how many N3 trips belong to Friday 10 July?", "No; 3 on 10 July.", [yn("No"), num(3, 0)])
    q(c, d, sids, ctx, "Route 12 ends at Kestrel Hill. How many minutes does a full weekday trip take from Harbour Square to Kestrel Hill, and can passengers get off at Kestrel Hill according to the drop_off_type there?",
      "22 minutes; drop_off_type is 1, so no alighting is scheduled.", [num(sum(x[1] for x in r12) / 60, 0), yn("No")])


# ================================================================================================ 2 trees + parks
def trees():
    from pyproj import Transformer
    tf = Transformer.from_crs(25832, 4326, always_xy=True)
    genera = [("Quercus robur", "Stieleiche", 34), ("Quercus rubra", "Roteiche", 16), ("Tilia cordata", "Winterlinde", 41), ("Acer platanoides", "Spitzahorn", 28), ("Acer campestre", "Feldahorn", 13),
              ("Aesculus hippocastanum", "Rosskastanie", 19), ("Betula pendula", "Sandbirke", 22), ("Platanus x acerifolia", "Platane", 11)]
    rows, k = [], 0
    for lat, de, n in genera:
        for _ in range(n):
            k += 1
            x, y = 565000 + nprnd.uniform(0, 900), 5930000 + nprnd.uniform(0, 600)
            h = round(float(nprnd.uniform(4, 28)), 1)
            yr = int(nprnd.integers(1931, 2024))
            rows.append([f"BW-{k:04d}", lat, de, "" if k % 13 == 0 else str(h).replace(".", ","), "" if k % 17 == 0 else yr, round(x, 2), round(y, 2), rnd.choice(["gut", "gut", "gut", "mittel", "mittel", "schlecht"])])
    rnd.shuffle(rows)
    rows.append(list(rows[5]))      # one repeated record (same id)
    txt = csv_text([[r[0], r[1], r[2], r[3], r[4], str(r[5]).replace(".", ","), str(r[6]).replace(".", ","), r[7]] for r in rows],
                   ["baum_id", "art_lat", "art_de", "hoehe_m", "pflanzjahr", "x_utm32", "y_utm32", "zustand"], ";")
    s_csv = src("brenwick_baumkataster.csv", ("﻿" + txt).encode("utf-8"))
    parks = {"Lindenpark": [(565100, 5930050), (565450, 5930050), (565450, 5930300), (565100, 5930300)], "Auenwiese": [(565500, 5930100), (565820, 5930140), (565780, 5930420), (565520, 5930380)]}
    hole = [(565200, 5930120), (565260, 5930120), (565260, 5930180), (565200, 5930180)]
    feats = []
    for i, (n, ring) in enumerate(parks.items()):
        rings = [ring + [ring[0]]] + ([hole + [hole[0]]] if n == "Lindenpark" else [])
        feats.append({"type": "Feature", "properties": {"park_id": f"P{i + 1}", "name": n, "opened": ["1928-05-01", "1974-09-15"][i]},
                      "geometry": {"type": "Polygon", "coordinates": [[list(tf.transform(*p)) for p in r] for r in rings]}})
    s_geo = src("brenwick_parks.geojson", json.dumps({"type": "FeatureCollection", "features": feats}))
    s_g = src("brenwick_LiesMich.md", """# Brenwick tree register (fictional)
baumkataster: semicolon-separated, decimal comma. hoehe_m = recorded tree height in metres; blank = not measured. pflanzjahr = planting year; blank = unknown.
zustand = condition class at the last inspection (gut, mittel, schlecht). Coordinates are ETRS89 / UTM zone 32N (EPSG:25832). Parks are published in longitude/latitude (EPSG:4326); compute areas in EPSG:25832.
The register lists municipal trees only; it is not a canopy survey.""")
    sids = [s_csv, s_geo, s_g]
    ctx = "Use the frozen Brenwick tree register and park polygons. Calculate areas and distances in EPSG:25832. Keep every record of the register unless the question says otherwise. Round percentages and hectares to two decimals."
    c, d = "syn-trees", "urban_greenery"
    from shapely.geometry import Point, Polygon
    P = {"Lindenpark": Polygon(parks["Lindenpark"], [hole]), "Auenwiese": Polygon(parks["Auenwiese"])}
    n = len(rows)
    oak = [r for r in rows if r[1].startswith("Quercus")]
    q(c, d, sids, ctx, "What share of the register's records are oaks (genus Quercus), and how many of those oak records are in condition 'schlecht'?",
      f"{len(oak)} of {n} = {100 * len(oak) / n:.2f}%; {sum(r[7] == 'schlecht' for r in oak)} schlecht.", [num(100 * len(oak) / n), num(sum(r[7] == "schlecht" for r in oak), 0)])
    hs = [float(r[3].replace(",", ".")) for r in rows if r[3]]
    q(c, d, sids, ctx, "Someone wants to treat unmeasured heights as 0 m when averaging. How many records have no height, what is the mean recorded height, and what would the mean become if the blanks were counted as zero? Which of the two should be reported as the average recorded height?",
      "", [num(n - len(hs), 0), num(sum(hs) / len(hs)), num(sum(hs) / n), rx(r"(?i)recorded|measured|exclud|without the blank|not.{0,20}zero")])
    q(c, d, sids, ctx, "Are the tree IDs unique? Give the number of records, the number of distinct IDs and the ID that repeats.", "No.", [yn("No"), num(n, 0), num(len({r[0] for r in rows}), 0), st(rows[-1][0])])
    for nm in ("Lindenpark",):
        q(c, d, sids, ctx, f"What is the area of {nm} in hectares, taking its inner excluded part into account, and how many register records lie inside the park (boundary included)?",
          "", [num(P[nm].area / 1e4, 2, 0.011), num(sum(P[nm].covers(Point(r[5], r[6])) for r in rows), 0)])
    inA = [r for r in rows if P["Auenwiese"].covers(Point(r[5], r[6]))]
    from collections import Counter
    g = Counter(r[1].split()[0] for r in inA).most_common()
    q(c, d, sids, ctx, "Within Auenwiese, which genus has the most register records, and how many? What share of all records in that park is it?",
      f"{g[0][0]}: {g[0][1]}", [st(g[0][0]), num(g[0][1], 0), num(100 * g[0][1] / len(inA))])
    a, b = rows[0], rows[1]
    q(c, d, sids, ctx, f"How far apart are trees {a[0]} and {b[0]} in metres (two decimals)?", "", [num(math.hypot(a[5] - b[5], a[6] - b[6]))])
    yr = [r for r in rows if r[4] != ""]
    q(c, d, sids, ctx, "How many records have a planting year of 2000 or after, what share of the records with a known year is that, and does a blank planting year show that a tree is older than 1931?",
      "", [num(sum(r[4] >= 2000 for r in yr), 0), num(100 * sum(r[4] >= 2000 for r in yr) / len(yr)), yn("No")])
    cnt = Counter(r[1] for r in rows).most_common()
    q(c, d, sids, ctx, "Which are the three most frequent species by Latin name, with their record counts? Would the German names give the same ranking?",
      "", [st(cnt[0][0]), num(cnt[0][1], 0), st(cnt[1][0]), st(cnt[2][0]), yn("Yes")])


# ================================================================================================ 3 energy CSV + dictionary
def energy():
    import openpyxl
    uses = ["Office", "School", "Library", "Sports hall", "Depot"]
    rows = []
    for i in range(1, 61):
        u = uses[i % 5]
        area = int(nprnd.integers(300, 9000))
        ele = round(float(area * nprnd.uniform(20, 110)), 1)
        gas = round(float(area * nprnd.uniform(0, 140)), 1) if i % 7 else None
        rows.append([f"BLD{i:03d}", f"{rnd.choice(['Maple', 'Station', 'Castle', 'Mill', 'Dock'])} {u} {i}", u, area, ele, "" if gas is None else gas, rnd.choice("ABCDE"), 2022 + (i % 3), 1 if i % 9 == 0 else 0])
    s1 = src("ashford_bay_buildings_energy.csv", csv_text(rows, ["BuildingCode", "BuildingName", "UseType", "GFA_m2", "ELEC_kWh", "GAS_kWh", "RATING", "YEAR", "EST_FLAG"]))
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Dictionary"
    for r in [["Field", "Description", "Unit", "Notes"], ["BuildingCode", "Unique building reference", "", "Primary key"], ["BuildingName", "Display name", "", ""], ["UseType", "Primary use of the building", "", "Office, School, Library, Sports hall, Depot"],
              ["GFA_m2", "Gross floor area", "m2", ""], ["ELEC_kWh", "Annual metered electricity", "kWh", "12 months of the stated year"], ["GAS_kWh", "Annual metered gas", "kWh", "Blank where the building has no gas meter"],
              ["RATING", "Operational rating band", "", "A (best) to E (worst)"], ["YEAR", "Reporting year", "", ""], ["EST_FLAG", "1 = at least one month of electricity was estimated", "", "0 = all months metered"],
              ["EUI_kWh_m2", "Energy use intensity", "kWh/m2", "(ELEC_kWh + GAS_kWh) / GFA_m2; not stored in the data file"]]:
        ws.append(r)
    ws2 = wb.create_sheet("Readme")
    ws2.append(["Ashford Bay public buildings (fictional). Blank gas values mean no meter, not zero consumption measured. Ratings are bands assigned by the energy team and are not certificates."])
    s2 = src("ashford_bay_data_dictionary.xlsx", writer=lambda p: wb.save(p))
    sids = [s1, s2]
    ctx = "Use the supplied file and its dictionary. Energy use intensity (EUI) follows the dictionary; where gas is blank use electricity only. Keep intermediate values unrounded and report two decimals."
    c, d = "syn-energy", "buildings_energy"
    E = lambda r: (r[4] + (r[5] if r[5] != "" else 0)) / r[3]
    r7 = rows[16]
    q(c, d, sids, ctx, f"What is the energy use intensity of {r7[0]}, and is it a value stored in the data file?", "", [num(E(r7)), yn("No")])
    sch = [r for r in rows if r[2] == "School"]
    q(c, d, sids, ctx, "For schools, compare the simple mean of the building EUIs with the area-weighted EUI (total energy over total floor area). Give both.",
      "", [num(sum(map(E, sch)) / len(sch)), num(sum(r[4] + (r[5] or 0) for r in sch) / sum(r[3] for r in sch))])
    q(c, d, sids, ctx, "How many buildings have a blank gas value, and may we report their gas use as a metered zero?", "", [num(sum(r[5] == "" for r in rows), 0), yn("No")])
    from collections import Counter
    rc = Counter(r[6] for r in rows)
    q(c, d, sids, ctx, "How many buildings are in each rating band, and what percentage of all buildings is rated D or E?", "", [num(rc[b], 0) for b in "ABCDE"] + [num(100 * (rc["D"] + rc["E"]) / len(rows))])
    q(c, d, sids, ctx, "Which fields described in the dictionary are not columns of the CSV, and does every CSV column appear in the dictionary?", "EUI_kWh_m2; yes.", [st("EUI_kWh_m2"), yn("Yes")])
    est = [r for r in rows if r[8] == 1]
    q(c, d, sids, ctx, "What share of total electricity comes from buildings with at least one estimated month? Does the flag tell us how many kWh were estimated?", "", [num(100 * sum(r[4] for r in est) / sum(r[4] for r in rows)), yn("No")])
    top = max(rows, key=E)
    q(c, d, sids, ctx, "Which building has the highest EUI, what is that EUI, and what rating band does it carry?", "", [st(top[0]), num(E(top)), rx(rf"\b{top[6]}\b")])
    dep = [r for r in rows if r[2] == "Depot"]
    sav = 0.15 * sum(r[4] for r in dep)
    q(c, d, sids, ctx, "Suppose, purely as a scenario, that every depot cut its electricity by 15%. How many kWh would that save in total and what percentage of all electricity in the file is that?", "", [num(sav, 2, 0.06), num(100 * sav / sum(r[4] for r in rows))])
    y = Counter(r[7] for r in rows)
    q(c, d, sids, ctx, "The file mixes reporting years. How many records belong to each year, and can the totals be read as one calendar year of consumption?", "", [num(y[2022], 0), num(y[2023], 0), num(y[2024], 0), yn("No")])


# ================================================================================================ 4 rasters
def rasters():
    import rasterio
    from pyproj import Geod
    from rasterio.transform import from_origin
    from shapely.geometry import Polygon, mapping, Point
    h, w, res = 60, 80, 0.001
    x0, y0 = 11.2, 48.36
    a = nprnd.choice([10, 30, 50, 80], size=(h, w), p=[0.35, 0.25, 0.3, 0.1]).astype("uint8")
    a[:4, :6] = 0
    b = a.copy()
    chg = nprnd.random((h, w)) < 0.12
    b[chg & (a == 30)] = 50
    b[(nprnd.random((h, w)) < 0.05) & (a == 50)] = 10

    def save(arr, nm):
        def wr(p):
            with rasterio.open(p, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8", crs="EPSG:4326", transform=from_origin(x0, y0, res, res), nodata=0) as ds:
                ds.write(arr, 1)
                ds.update_tags(product="Fictional land cover", reference_year="2016" if "2016" in nm else "2022")
        return src(nm, writer=wr)
    s1, s2 = save(a, "talheim_landcover_2016.tif"), save(b, "talheim_landcover_2022.tif")
    poly = Polygon([(11.2105, 48.3505), (11.2655, 48.3535), (11.2705, 48.3145), (11.2155, 48.3095)])
    s3 = src("talheim_boundary.geojson", json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"name": "Talheim", "population": 38400}, "geometry": mapping(poly)}]}))
    s4 = src("talheim_legend.csv", csv_text([(10, "Tree cover"), (30, "Grassland"), (50, "Built-up"), (80, "Water")], ["code", "class"]))
    s5 = src("talheim_notes.md", "# Talheim land cover (fictional)\nCodes are explained in the legend file; 0 is nodata. A cell belongs to the boundary when its centre lies inside it. Areas are geodesic cell areas on WGS84. "
             "The maps describe land cover in the reference year, not ownership, public access or planting activity. The two maps were produced with different algorithm versions, so differences mix real change and method change.")
    sids = [s1, s2, s3, s4, s5]
    ctx = "Use the supplied frozen rasters and boundary. Select cells by centre and use geodesic WGS84 cell areas. Report hectares and percentages to two decimals."
    c, d = "syn-raster", "urban_greenery"
    g = Geod(ellps="WGS84")
    area = np.empty(h)
    for i in range(h):
        yt = y0 - i * res
        area[i] = abs(g.polygon_area_perimeter([x0, x0 + res, x0 + res, x0], [yt - res, yt - res, yt, yt])[0])
    A = np.repeat(area[:, None], w, axis=1)
    ins = np.array([[poly.covers(Point(x0 + (j + 0.5) * res, y0 - (i + 0.5) * res)) for j in range(w)] for i in range(h)])
    ha = lambda arr, code: A[ins & (arr == code)].sum() / 1e4
    tot = lambda arr: A[ins & (arr != 0)].sum() / 1e4
    q(c, d, sids, ctx, "How many hectares of tree cover did the 2022 map show inside the Talheim boundary, and what share of the valid mapped area was that?", "", [num(ha(b, 10), 2, 0.02), num(100 * ha(b, 10) / tot(b), 2, 0.02)])
    q(c, d, sids, ctx, "Between the 2016 and 2022 maps, by how many hectares did built-up area inside Talheim change, and what is that as a percentage of the 2016 built-up area? Can the whole difference be reported as real construction?", "",
      [num(ha(b, 50) - ha(a, 50), 2, 0.02), num(100 * (ha(b, 50) - ha(a, 50)) / ha(a, 50), 2, 0.02), yn("No")])
    n = int((ins & (a == 30) & (b == 50)).sum())
    q(c, d, sids, ctx, "How many cells inside the boundary changed from grassland in 2016 to built-up in 2022?", str(n), [num(n, 0)])
    q(c, d, sids, ctx, "What was the mapped tree cover per resident of Talheim in 2022, in square metres, using the population in the boundary file? Does that figure describe publicly accessible green space?", "", [num(ha(b, 10) * 1e4 / 38400), yn("No")])
    q(c, d, sids, ctx, "How many nodata cells does the 2016 raster contain in total, and do any of them lie inside the boundary?", "", [num(int((a == 0).sum()), 0), yn("Yes" if (ins & (a == 0)).any() else "No")])
    # ---- DSM / DTM / LAZ
    import laspy
    hh, ww = 50, 50
    dtm = 120 + 0.05 * np.arange(ww)[None, :] + 0.02 * np.arange(hh)[:, None] + nprnd.normal(0, 0.02, (hh, ww))
    dsm = dtm.copy()
    dsm[10:22, 8:20] += 7.5
    dsm[30:41, 25:39] += 12.25
    dsm[45:, 45:] = -9999
    dtm2 = dtm.copy()
    dtm2[45:, 45:] = -9999

    def save2(arr, nm):
        def wr(p):
            with rasterio.open(p, "w", driver="GTiff", height=hh, width=ww, count=1, dtype="float32", crs="EPSG:25832", transform=from_origin(570000, 5400050, 1, 1), nodata=-9999) as ds:
                ds.write(arr.astype("float32"), 1)
        return src(nm, writer=wr)
    r1, r2 = save2(dsm, "kirchfeld_dsm_1m.tif"), save2(dtm2, "kirchfeld_dtm_1m.tif")
    N = 4000
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.scales, hdr.offsets = [0.01, 0.01, 0.01], [570000, 5400000, 0]
    las = laspy.LasData(hdr)
    px, py = nprnd.uniform(570000, 570050, N), nprnd.uniform(5400000, 5400050, N)
    cl = nprnd.choice([1, 2, 5, 6, 7], N, p=[0.1, 0.55, 0.15, 0.18, 0.02])
    pz = 120 + nprnd.uniform(0, 1.5, N) + np.where(cl == 6, 8, 0) + np.where(cl == 5, 5, 0) + np.where(cl == 7, 60, 0)
    las.x, las.y, las.z = px, py, pz
    las.classification = cl.astype("uint8")
    rn = np.where(nprnd.random(N) < 0.8, 1, 2)
    las.return_number = rn.astype("uint8")
    las.number_of_returns = np.maximum(rn, np.where(nprnd.random(N) < 0.3, 2, 1)).astype("uint8")
    las.withheld = (cl == 7)
    r3 = src("kirchfeld_points.laz", writer=lambda p: las.write(str(p)))
    r4 = src("kirchfeld_survey_notes.txt", "Kirchfeld airborne survey (fictional). DSM and DTM are 1 m grids in EPSG:25832 with nodata -9999; heights in metres. Object height = DSM minus DTM where both are valid. "
             "Class codes: 1 unclassified, 2 ground, 5 high vegetation, 6 building, 7 low noise. Withheld points must be excluded from statistics.")
    sids = [r1, r2, r3, r4]
    ctx = "Use the supplied Kirchfeld survey files. Object height is DSM minus DTM on cells valid in both. Exclude withheld points. Report two decimals."
    H = np.where((dsm != -9999) & (dtm2 != -9999), dsm.astype("float32").astype(float) - dtm2.astype("float32").astype(float), np.nan)
    c, d = "syn-lidar", "buildings_energy"
    q(c, d, sids, ctx, "How many 1 m cells have an object height of at least 5 m, and what is their mean object height?", "", [num(int((H >= 5).sum()), 0), num(np.nanmean(np.where(H >= 5, H, np.nan)), 2, 0.02)])
    q(c, d, sids, ctx, "How many cells are valid in both grids, and what percentage of the grid is that?", "", [num(int((~np.isnan(H)).sum()), 0), num(100 * (~np.isnan(H)).sum() / H.size)])
    z = np.round(pz, 2)
    q(c, d, sids, ctx, "How many points are classified as building, what share is that of the points that are not withheld, and what is the highest building point?", "",
      [num(int((cl == 6).sum()), 0), num(100 * (cl == 6).sum() / (cl != 7).sum()), num(z[cl == 6].max())])
    q(c, d, sids, ctx, "If withheld points were kept by mistake, what would the maximum elevation of the cloud be, and what is it without them?", "", [num(z.max()), num(z[cl != 7].max())])
    f2 = int(((rn == 1) & (cl == 2)).sum())
    q(c, d, sids, ctx, "How many ground points are first returns? Give also the total number of ground points.", "", [num(f2, 0), num(int((cl == 2).sum()), 0)])


# ================================================================================================ 5 CityJSON
def cityjson():
    objs, verts = {}, []

    def V(x, y, z):
        verts.append([int(round(x * 1000)), int(round(y * 1000)), int(round(z * 1000))])
        return len(verts) - 1

    def box(x, y, z0, L, W, hgt, ridge=0.0):
        b = [V(x, y, z0), V(x + L, y, z0), V(x + L, y + W, z0), V(x, y + W, z0)]
        t = [V(x, y, z0 + hgt), V(x + L, y, z0 + hgt), V(x + L, y + W, z0 + hgt), V(x, y + W, z0 + hgt)]
        sem, polys = [], []
        polys.append([[b[0], b[3], b[2], b[1]]]); sem.append("GroundSurface")
        if ridge:
            r0, r1 = V(x, y + W / 2, z0 + hgt + ridge), V(x + L, y + W / 2, z0 + hgt + ridge)
            polys += [[[t[0], t[1], r1, r0]], [[t[2], t[3], r0, r1]]]; sem += ["RoofSurface"] * 2
            polys += [[[b[0], b[1], t[1], t[0]]], [[b[2], b[3], t[3], t[2]]], [[b[1], b[2], t[2], r1, t[1]]], [[b[3], b[0], t[0], r0, t[3]]]]; sem += ["WallSurface"] * 4
        else:
            polys.append([[t[0], t[1], t[2], t[3]]]); sem.append("RoofSurface")
            polys += [[[b[0], b[1], t[1], t[0]]], [[b[1], b[2], t[2], t[1]]], [[b[2], b[3], t[3], t[2]]], [[b[3], b[0], t[0], t[3]]]]; sem += ["WallSurface"] * 4
        names = ["GroundSurface", "RoofSurface", "WallSurface"]
        return {"type": "Solid", "lod": "2.2", "boundaries": [polys], "semantics": {"surfaces": [{"type": n} for n in names], "values": [[names.index(s) for s in sem]]}}
    specs = [("NL.TST.0001", 10, 8, 6, 3, 1962, 2), ("NL.TST.0002", 12, 10, 9, 0, 1988, 3), ("NL.TST.0003", 8, 6, 5, 2, 1931, 1), ("NL.TST.0004", 20, 15, 12, 0, 2004, 4), ("NL.TST.0005", 9, 9, 6, 2.5, None, 2)]
    info = {}
    for i, (oid, L, W, h, r, yr, fl) in enumerate(specs):
        x, y = 100 + 40 * i, 200
        part = oid + "-0"
        objs[oid] = {"type": "Building", "attributes": {"construction_year": yr, "storeys": fl, "roof_kind": "gabled" if r else "flat", "status": "in use" if i != 2 else "under renovation"}, "children": [part], "geometry": []}
        objs[part] = {"type": "BuildingPart", "parents": [oid], "attributes": {}, "geometry": [box(x, y, 0, L, W, h, r)]}
        roof = L * W if not r else 2 * L * math.hypot(W / 2, r)
        info[oid] = dict(roof=roof, vol=L * W * h + (0.5 * W * r * L if r else 0), tilt=math.degrees(math.atan2(r, W / 2)) if r else 0, yr=yr, fp=L * W, h=h + r)
    cj = {"type": "CityJSON", "version": "2.0", "transform": {"scale": [0.001] * 3, "translate": [84000.0, 447000.0, 0.0]}, "metadata": {"referenceSystem": "https://www.opengis.net/def/crs/EPSG/0/7415"}, "CityObjects": objs, "vertices": verts}
    s1 = src("waterwijk_tile.city.json", json.dumps(cj))
    s2 = src("waterwijk_readme.md", "# Waterwijk 3D tile (fictional)\nCityJSON 2.0. Each Building has one BuildingPart that carries the LoD 2.2 solid. Roof area means the true (sloped) area of RoofSurface polygons. "
             "A roof plane is called flat when its tilt is below 10 degrees. A missing construction_year is unknown. Solid volume is an enclosed geometric volume, not heated volume.")
    sids = [s1, s2]
    ctx = "Use the supplied CityJSON tile at LoD 2.2. Building geometry is stored on the building parts. Report areas (m2) and volumes (m3) to two decimals."
    c, d = "syn-cityjson", "buildings_energy"
    q(c, d, sids, ctx, "How many buildings does the tile contain, and would counting all CityObjects give the same number?", "", [num(5, 0), num(10, 0), yn("No")])
    o = "NL.TST.0001"
    q(c, d, sids, ctx, f"What are the sloped roof area and the enclosed volume of {o}? May the volume be used as its heated volume?", "", [num(info[o]["roof"]), num(info[o]["vol"]), yn("No")])
    q(c, d, sids, ctx, "Which building has the largest roof area, and what is that area?", "", [st("NL.TST.0004"), num(info["NL.TST.0004"]["roof"])])
    q(c, d, sids, ctx, "What is the tilt of the roof planes of NL.TST.0005 in degrees, and are they flat under the tile's rule?", "", [num(info["NL.TST.0005"]["tilt"], 2, 0.02), yn("No")])
    known = [v["yr"] for v in info.values() if v["yr"]]
    q(c, d, sids, ctx, "What is the mean construction year of the buildings with a known year, and how many buildings have no year?", "", [num(sum(known) / len(known), 2, 0.011), num(1, 0)])
    q(c, d, sids, ctx, "What is the total flat roof area of the tile in square metres?", "", [num(sum(v["roof"] for v in info.values() if v["tilt"] < 10))])


# ================================================================================================ 6 IFC
def ifc():
    import ifcopenshell
    import ifcopenshell.api as api
    f = ifcopenshell.api.run("project.create_file", version="IFC4")
    proj = api.run("root.create_entity", f, ifc_class="IfcProject", name="Seaview School")
    mm = api.run("unit.add_si_unit", f, unit_type="LENGTHUNIT", prefix="MILLI")
    a2 = api.run("unit.add_si_unit", f, unit_type="AREAUNIT")
    api.run("unit.assign_unit", f, units=[mm, a2])
    ctx3 = api.run("context.add_context", f, context_type="Model")
    body = api.run("context.add_context", f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=ctx3)
    site = api.run("root.create_entity", f, ifc_class="IfcSite", name="Site")
    bld = api.run("root.create_entity", f, ifc_class="IfcBuilding", name="Main building")
    api.run("aggregate.assign_object", f, products=[site], relating_object=proj)
    api.run("aggregate.assign_object", f, products=[bld], relating_object=site)
    proj.Phase = "Preliminary design"
    info = []
    n = 0
    for si, (sn, elev) in enumerate([("Ground floor", 0.0), ("First floor", 3600.0)]):
        sto = api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name=sn)
        sto.Elevation = elev
        api.run("aggregate.assign_object", f, products=[sto], relating_object=bld)
        for k in range(4 if si == 0 else 3):
            n += 1
            L, W, H = 5000 + 1000 * k, 4000 + 500 * si, 3000
            sp = api.run("root.create_entity", f, ifc_class="IfcSpace", name=f"{si}0{k + 1}")
            sp.LongName = ["Classroom", "Office", "Store", "Hall"][k]
            api.run("aggregate.assign_object", f, products=[sp], relating_object=sto)
            m = np.eye(4)
            m[0, 3], m[1, 3], m[2, 3] = 12.0 * k, 0, elev / 1000
            api.run("geometry.edit_object_placement", f, product=sp, matrix=m)
            prof = f.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=float(L), YDim=float(W))
            ext = f.create_entity("IfcExtrudedAreaSolid", SweptArea=prof, Position=f.create_entity("IfcAxis2Placement3D", Location=f.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0, 0.0))),
                                  ExtrudedDirection=f.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)), Depth=float(H))
            rep = f.create_entity("IfcShapeRepresentation", ContextOfItems=body, RepresentationIdentifier="Body", RepresentationType="SweptSolid", Items=[ext])
            api.run("geometry.assign_representation", f, product=sp, representation=rep)
            decl = round(L * W / 1e6 + (0.4 if n == 3 else 0.0), 2)
            ps = api.run("pset.add_pset", f, product=sp, name="Pset_SeaviewRoom")
            api.run("pset.edit_pset", f, pset=ps, properties={"DeclaredArea": str(decl).replace(".", ","), "Heated": "no" if sp.LongName == "Store" else "yes"})
            info.append(dict(name=sp.Name, long=sp.LongName, sto=sn, area=L * W / 1e6, decl=decl, heated=sp.LongName != "Store", z0=elev / 1000, z1=(elev + H) / 1000))
        for k in range(5 - si):
            dr = api.run("root.create_entity", f, ifc_class="IfcDoor", name=f"D{si}{k}")
            api.run("spatial.assign_container", f, products=[dr], relating_structure=sto)
    s1 = src("seaview_school.ifc", writer=lambda p: f.write(str(p)))
    s2 = src("seaview_model_notes.md", "# Seaview School model (fictional)\nLength unit millimetre. DeclaredArea is typed by the designer (decimal comma, m2) and may differ from the modelled geometry. "
             "Heated = yes/no is a design intention. The model is a design-phase model; it is not an as-built survey.")
    sids = [s1, s2]
    ctx = "Use the supplied IFC model. Geometric areas are footprints of the space bodies in square metres. DeclaredArea uses a decimal comma. Report two decimals."
    c, d = "syn-ifc", "buildings_energy"
    q(c, d, sids, ctx, "How many spaces are there on each storey, and how many doors does the model contain?", "", [num(4, 0), num(3, 0), num(9, 0)])
    h = [i for i in info if i["heated"]]
    q(c, d, sids, ctx, "What is the total declared area of the spaces marked as heated, and how many spaces are not heated?", "", [num(sum(i["decl"] for i in h)), num(len(info) - len(h), 0)])
    x = info[2]
    q(c, d, sids, ctx, f"For space {x['name']}, compare the declared area with the footprint of its geometry. Do they agree, and what is the difference?", "", [num(x["decl"]), num(x["area"]), yn("No"), num(abs(x["decl"] - x["area"]))])
    y = info[5]
    q(c, d, sids, ctx, f"What are the lowest and highest elevation of the body of space {y['name']}, in metres?", "", [num(y["z0"]), num(y["z1"])])
    q(c, d, sids, ctx, "Which project phase does the model state, and may it be cited as an as-built record?", "", [st("Preliminary design"), yn("No")])


# ================================================================================================ 7 graph database
def graph():
    import sqlite3
    nodes, edges = [], []
    for i in range(40):
        nodes.append((f"b{i}", ["Building"], {"name": f"House {i}", "height": round(float(nprnd.uniform(4, 30)), 1) if i % 8 else None, "use": rnd.choice(["residential", "office", "retail"])}))
    for i in range(12):
        nodes.append((f"a{i}", ["Address"], {"street": rnd.choice(["Elm Road", "Pier Street", "Canal Walk"]), "number": i + 1}))
    for i in range(6):
        nodes.append((f"g{i}", ["GreenArea", "Park"] if i < 4 else ["GreenArea"], {"name": f"Green {i}", "area_m2": 1000 * (i + 1)}))
    for i in range(12):
        edges.append((f"b{i * 2}", f"a{i}", "HAS_ADDRESS", {}))
    near = []
    for i in range(40):
        for g in range(6):
            if (i * 7 + g * 5) % 11 < 2:
                dist = round(float(nprnd.uniform(10, 400)), 1)
                edges.append((f"b{i}", f"g{g}", "NEAR", {"distance_m": dist}))
                near.append((i, g, dist))

    def wr(p):
        if p.exists():
            p.unlink()
        con = sqlite3.connect(p)
        con.execute("create table nodes(node_id text, original_id text, labels_json text, properties_json text)")
        con.execute("create table edges(edge_id integer, start_node_id text, end_node_id text, relationship_type text, properties_json text)")
        con.executemany("insert into nodes values(?,?,?,?)", [(a, a, json.dumps(l), json.dumps(p_)) for a, l, p_ in nodes])
        con.executemany("insert into edges values(?,?,?,?,?)", [(k, a, b, r, json.dumps(p_)) for k, (a, b, r, p_) in enumerate(edges)])
        con.commit()
        con.close()
    s1 = src("fjordby_city_graph.sqlite", writer=wr)
    s2 = src("fjordby_graph_guide.md", "# Fjordby city graph (fictional)\nnodes and edges of a property graph exported to SQLite. Labels are stored as a JSON list; a node can carry several labels. NEAR links a building to a green area with the straight-line distance in metres. "
             "A missing link means that no link is recorded, not that nothing exists.")
    sids = [s1, s2]
    ctx = "Use the supplied graph export. Count nodes by exact label. Report percentages to two decimals."
    c, d = "syn-graph", "urban_greenery"
    q(c, d, sids, ctx, "How many Building nodes are there, and what percentage of them have at least one HAS_ADDRESS link? Does the rest of the buildings have no address in reality?", "", [num(40, 0), num(30.0), yn("No")])
    q(c, d, sids, ctx, "How many nodes carry the label GreenArea, and how many of those also carry Park?", "", [num(6, 0), num(4, 0)])
    b200 = {i for i, g, dd in near if dd <= 200}
    q(c, d, sids, ctx, "How many different buildings have a NEAR link of at most 200 m to a green area?", "", [num(len(b200), 0)])
    from collections import Counter
    cg = Counter(g for i, g, dd in near).most_common()
    q(c, d, sids, ctx, "Which green area has the most NEAR links, and how many? (Name it as in the graph; list ties.)", "", [st(f"Green {cg[0][0]}"), num(cg[0][1], 0)])
    hs = [p["height"] for a, l, p in nodes if l == ["Building"] and p["height"] is not None]
    q(c, d, sids, ctx, "What is the mean recorded building height and how many buildings have no height?", "", [num(sum(hs) / len(hs)), num(40 - len(hs), 0)])


# ================================================================================================ 8 JSON register
def register():
    recs = []
    for i in range(45):
        addr = [{"id": f"AD{i}-{k}", "street": rnd.choice(["Quay Street", "Tower Lane", "Garden Row"]), "number": str(3 * i + k), "postcode": rnd.choice(["10100", "10200", "10300"])} for k in range(0 if i % 10 == 0 else 1 + (i % 3 == 0))]
        recs.append({"register_id": f"RX{i:04d}", "status": rnd.choice(["constructed", "constructed", "constructed", "demolished", "project"]), "created_at": f"2024-{1 + i % 12:02d}-{1 + i % 27:02d}T08:00:00Z", "is_active": i % 12 != 5,
                     "point": {"type": "Point", "coordinates": [round(5.1 + i * 0.0007, 6), round(45.2 + (i % 9) * 0.0011, 6)]}, "addresses": addr,
                     "external_ids": [{"source": "Cadastre", "id": f"C{i}"}] + ([{"source": "BDHeight", "id": f"H{i}"}] if i % 4 == 0 else [])})
    s1 = src("montclair_building_register.json", json.dumps({"count": len(recs), "results": recs}))
    s2 = src("montclair_register_guide.md", "# Montclair building register (fictional)\nEach record is a building identifier with status, activity flag, point, addresses and cross-references. is_active = false means the identifier was withdrawn. "
             "An empty address list means that no address is linked in this extract. created_at is the date the identifier was created, not the construction date.")
    sids = [s1, s2]
    ctx = "Use the supplied register extract. Keep identifiers exactly as written. Geodesic distances on WGS84 in metres, two decimals."
    c, d = "syn-register", "buildings_energy"
    from pyproj import Geod
    noaddr = [r for r in recs if not r["addresses"]]
    q(c, d, sids, ctx, "How many records have no linked address, and how many addresses are linked in total? If the address list is joined one row per address, how many rows result when records without addresses are kept?", "",
      [num(len(noaddr), 0), num(sum(len(r["addresses"]) for r in recs), 0), num(sum(max(1, len(r["addresses"])) for r in recs), 0)])
    act = [r for r in recs if r["is_active"] and r["status"] == "constructed"]
    q(c, d, sids, ctx, "How many records are active and have status 'constructed'?", "", [num(len(act), 0)])
    a, b = recs[3], recs[17]
    q(c, d, sids, ctx, f"What is the geodesic distance between the points of {a['register_id']} and {b['register_id']}?", "", [num(Geod(ellps="WGS84").inv(*a["point"]["coordinates"], *b["point"]["coordinates"])[2], 2, 0.02)])
    m = [r for r in recs if any(e["source"] == "BDHeight" for e in r["external_ids"])]
    q(c, d, sids, ctx, "How many records carry a BDHeight cross-reference, and what percentage of all records is that?", "", [num(len(m), 0), num(100 * len(m) / len(recs))])
    r = recs[7]
    q(c, d, sids, ctx, f"A colleague says {r['register_id']} was built on {r['created_at'][:10]}. Does the register support that?", "", [yn("No"), rx(r"(?i)identifier|created|not the construction")])
    from collections import Counter
    pc = Counter(x["postcode"] for rr in recs for x in rr["addresses"])
    q(c, d, sids, ctx, "How many linked addresses are there per postcode, and which postcode has the most?", "", [num(v, 0) for v in pc.values()] + [st(pc.most_common(1)[0][0])])


# ================================================================================================ 9 PDF report + HTML
def report():
    import fitz
    doc = fitz.open()

    def page(lines, table=None, cap=None):
        pg = doc.new_page()
        y = 60
        for ln in lines:
            size = 15 if ln.startswith("# ") else 10.5
            rect = fitz.Rect(60, y, 540, y + 400)
            used = pg.insert_textbox(rect, ln.lstrip("# "), fontsize=size, fontname="helv")
            y += (400 - used) + (10 if size > 11 else 7)
        if table:
            pg.insert_text((60, y + 12), cap, fontsize=10.5, fontname="hebo")
            y += 22
            cw = 480 / len(table[0])
            for i, row in enumerate(table):
                for j, v in enumerate(row):
                    r = fitz.Rect(60 + j * cw, y + i * 20, 60 + (j + 1) * cw, y + (i + 1) * 20)
                    pg.draw_rect(r, color=(0, 0, 0), width=0.6)
                    pg.insert_textbox(r + (3, 4, -3, 0), str(v), fontsize=9, fontname="helv")
    T = [["District", "Stops", "With shelter", "Step-free", "Daily boardings"], ["Northgate", 48, 21, 30, 6120], ["Eastfield", 62, 35, 41, 8940], ["Riverside", 39, 12, 18, 4310], ["Old Town", 27, 9, 8, 7255], ["Total", 176, 77, 97, 26625]]
    page(["# Harrow Vale bus stop survey 2025", "Prepared by the Harrow Vale mobility office. Published 14 March 2026.",
          "This report summarises a field survey of bus stops in four districts. Fieldwork took place between 6 May and 28 June 2025. Surveyors visited every stop on the municipal list of 1 April 2025; stops served only by regional coaches were not visited.",
          "A stop counts as step-free when a wheelchair user can reach the boarding point from the nearest footway without a kerb higher than 3 cm. The survey did not test vehicles, drivers or information for blind passengers."])
    page(["# Results", "The survey recorded 176 stops. Of these, 77 had a shelter (44%) and 97 were step-free (55%). Old Town had the lowest share of step-free stops. Boardings are averages of ticket validations on weekdays in May 2025 and exclude season-ticket holders who do not validate."], T, "Table 1. Surveyed stops by district")
    page(["# Discussion", "Riverside lost five shelters in a storm on 2 June 2025, after they had been surveyed; Table 1 shows the situation before the storm. Two thirds of respondents to a separate web questionnaire (n = 312) said that shelters matter more than real-time displays. "
          "The questionnaire was open to anyone and is not representative.", "The office estimates that a standard shelter costs 11,500 euro. No decision on a shelter programme had been taken when this report was published."])
    s1 = src("harrow_vale_stop_survey_2025.pdf", writer=lambda p: doc.save(p))
    s2 = src("harrow_vale_packet_guide.md", "# Packet guide (fictional)\nCite physical PDF pages. The report describes the survey period; it is not a description of current conditions.")
    sids = [s1, s2]
    ctx = "Harrow Vale bus stop survey 2025, supplied PDF. Take the figures as printed and give derived percentages with two decimals."
    c, d = "syn-report", "transport"
    q(c, d, sids, ctx, "Which district had the lowest share of step-free stops, and what is that share? Check it against the table rather than the text alone.", "", [st("Old Town"), num(100 * 8 / 27)])
    q(c, d, sids, ctx, "Do the four district rows add up to the printed total of shelters, and what percentage of the surveyed stops had a shelter?", "", [yn("Yes"), num(77, 0), num(43.75)])
    q(c, d, sids, ctx, "Our slide is headed 'Stops in Harrow Vale, March 2026'. When was the fieldwork actually done, and which stops were left out?", "", [rx(r"6 May"), rx(r"28 June"), rx(r"(?i)regional coach")])
    q(c, d, sids, ctx, "How many more shelters would be needed in Riverside for every surveyed stop there to have one, based on the table, and what would they cost at the office's estimate? Does the table already reflect the June storm?", "", [num(27, 0), num(27 * 11500, 0), yn("No")])
    q(c, d, sids, ctx, "Can I say that two thirds of passengers prefer shelters to real-time displays?", "", [yn("No"), num(312, 0), rx(r"(?i)not representative|open to anyone|questionnaire")])
    q(c, d, sids, ctx, "Does 'step-free' in this report mean that blind passengers get accessible information at the stop?", "", [yn("No"), rx(r"(?i)did not test|not test|kerb|wheelchair")])
    q(c, d, sids, ctx, "What is the average number of daily boardings per surveyed stop in Eastfield and in Old Town, and which is higher?", "", [num(8940 / 62), num(7255 / 27), st("Old Town")])
    q(c, d, sids, ctx, "Has the city already decided to build new shelters, according to the report?", "", [yn("No")])
    # HTML page with a table
    html = """<html><head><title>Fernhill bike counters</title></head><body><h1>Fernhill bike counters</h1><p>Automatic counters register every passing bicycle in both directions. Figures are daily means over the calendar month.
Counter FH-3 was out of order from 9 to 21 February 2025; its February mean covers the remaining days only.</p><table><tr><th>Counter</th><th>Location</th><th>Jan 2025</th><th>Feb 2025</th><th>Mar 2025</th></tr>
<tr><td>FH-1</td><td>Canal bridge</td><td>412</td><td>455</td><td>690</td></tr><tr><td>FH-2</td><td>Station square</td><td>1,105</td><td>1,180</td><td>1,566</td></tr><tr><td>FH-3</td><td>Ring road</td><td>288</td><td>301</td><td>402</td></tr></table>
<p>Counts are passages, not distinct cyclists.</p></body></html>"""
    s3 = src("fernhill_counters.html", html)
    ctx = "Use the supplied Fernhill page. Round percentages to two decimals."
    c = "syn-html"
    q(c, d, [s3], ctx, "By what percentage did the daily mean at Station square rise from January to March 2025?", "", [num(100 * (1566 - 1105) / 1105)])
    q(c, d, [s3], ctx, "Is the February value of FH-3 a mean over the whole month, and does 301 tell us how many different people cycled there?", "", [yn("No"), rx(r"9 to 21|9.{0,6}21 February"), rx(r"(?i)passages|not distinct")])


# ================================================================================================ 10 workbook
def workbook():
    import openpyxl
    from openpyxl.styles import numbers
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Notes"
    for r in [["Lakeshire public transport statistics (fictional)"], ["Note 1: figures are for years ending June."], ["Note 2: ferry passengers are estimated from deck counts and include staff."], ["[z] = not applicable; [x] = not available."],
              ["Note 3: from 2023 the rail figures include the Southline, opened in September 2022."]]:
        ws.append(r)
    t = wb.create_sheet("LT01")
    t.append(["Table LT01: Passenger journeys by mode (millions): Lakeshire, annual from year ending June 2019"])
    t.append([])
    t.append(["Year ending June", "Bus", "Rail [note 3]", "Ferry [note 2]", "All modes"])
    data = {}
    for y, b, r, f in [(2019, 41.273, 18.649, 2.114), (2020, 36.882, 15.207, 1.563), (2021, 17.441, 6.118, 0.602), (2022, 27.936, 11.874, 1.488), (2023, 33.527, 17.962, 1.871), (2024, 36.104, 19.377, 1.943)]:
        t.append([y, b, r, f, b + r + f])
        data[y] = (b, r, f, b + r + f)
    for row in t.iter_rows(min_row=4, min_col=2):
        for cl in row:
            cl.number_format = "0.0"
    u = wb.create_sheet("LT02")
    u.append(["Table LT02: Vehicle kilometres by mode (thousands): Lakeshire, annual from year ending June 2019"])
    u.append([])
    u.append(["Year ending June", "Bus", "Rail", "Ferry"])
    km = {}
    for y, b, r in [(2019, 9120.4, 2210.7), (2020, 8874.1, 2165.2), (2021, 7320.6, 1804.9), (2022, 8011.3, 2032.4), (2023, 8427.9, 2588.1), (2024, 8590.2, 2611.6)]:
        u.append([y, b, r, "[z]"])
        km[y] = (b, r)
    for row in u.iter_rows(min_row=4, min_col=2):
        for cl in row:
            cl.number_format = "#,##0"
    v = wb.create_sheet("LT03")
    v.append(["Table LT03: Punctuality (percentage of services on time): Lakeshire, annual from year ending June 2021"])
    v.append([])
    v.append(["Year ending June", "Bus", "Rail"])
    for r in [(2021, 88.4, "[x]"), (2022, 85.1, 91.2), (2023, 83.7, 89.9), (2024, 84.9, 92.4)]:
        v.append(list(r))
    s1 = src("lakeshire_transport_stats.xlsx", writer=lambda p: wb.save(p))
    ctx = "Use the stored cell values with their decimal precision. Keep intermediate calculations unrounded and report two decimals."
    c, d = "syn-workbook", "transport"
    S = [s1]
    q(c, d, S, ctx, "How did bus journeys in the year ending June 2024 compare with 2019, in millions and in percent?", "", [num(data[2024][0] - data[2019][0]), num(100 * (data[2024][0] - data[2019][0]) / data[2019][0])])
    q(c, d, S, ctx, "Rail journeys are higher in 2024 than in 2019. Is the comparison like for like? Give both figures and the reason.", "", [num(data[2019][1]), num(data[2024][1]), yn("No"), st("Southline")])
    q(c, d, S, ctx, "What were the average bus journeys per vehicle kilometre in the year ending June 2023, using total journeys and total vehicle kilometres?", "", [num(data[2023][0] * 1e6 / (km[2023][0] * 1e3), 2)])
    q(c, d, S, ctx, "May I print 0 ferry vehicle kilometres for 2022 because the cell shows [z]?", "", [yn("No"), rx(r"(?i)not applicable")])
    q(c, d, S, ctx, "In which year was the total for all modes lowest and by what percentage had it changed from the year before?", "", [num(2021, 0), num(100 * (data[2021][3] - data[2020][3]) / data[2020][3])])
    q(c, d, S, ctx, "What share of all journeys in 2024 was made by ferry, and do the ferry figures count paying passengers only?", "", [num(100 * data[2024][2] / data[2024][3]), yn("No")])
    q(c, d, S, ctx, "By how many percentage points did bus punctuality change from 2021 to 2024, and can the same be calculated for rail?", "", [num(84.9 - 88.4), yn("No"), rx(r"(?i)not available|\[x\]")])
    ctx2 = "Use the numbers as they are visibly formatted in the workbook. Keep intermediate calculations unrounded and report two decimals."
    q(c, d, S, ctx2, "Using the displayed figures, what was the rail share of all journeys in the year ending June 2019?", "", [num(100 * 18.6 / 62.0)])
    # ODS with two blocks
    from odf.opendocument import OpenDocumentSpreadsheet
    from odf.table import Table, TableCell, TableRow
    from odf.text import P

    def cell(x):
        if isinstance(x, (int, float)):
            tc = TableCell(valuetype="float", value=x)
        else:
            tc = TableCell(valuetype="string")
        tc.addElement(P(text=str(x)))
        return tc
    od = OpenDocumentSpreadsheet()
    tb = Table(name="Waste")
    blocks = {}
    for reg in ("North", "South"):
        rows = [[reg, 2021, 2022, 2023]] + [[k] + [int(nprnd.integers(800, 5000)) for _ in range(3)] for k in ("Paper", "Glass", "Organic", "Residual")]
        rows.append(["Total"] + [sum(r[j] for r in rows[1:]) for j in (1, 2, 3)])
        blocks[reg] = rows
        for r in rows + [[""]]:
            tr = TableRow()
            for x in r:
                tr.addElement(cell(x))
            tb.addElement(tr)
    od.spreadsheet.addElement(tb)
    s2 = src("pinewood_waste_tonnes.ods", writer=lambda p: od.save(str(p)))
    B = {r: {x[0]: x[1:] for x in rows[1:]} for r, rows in blocks.items()}
    ctx3 = "Pinewood municipal waste in tonnes by region and fraction (fictional). Report percentages to two decimals."
    q("syn-ods", "buildings_energy", [s2], ctx3, "In 2023, what share of the total waste of each region was organic, and which region had the higher share?", "",
      [num(100 * B["North"]["Organic"][2] / B["North"]["Total"][2]), num(100 * B["South"]["Organic"][2] / B["South"]["Total"][2]),
       st("North" if B["North"]["Organic"][2] / B["North"]["Total"][2] > B["South"]["Organic"][2] / B["South"]["Total"][2] else "South")])
    q("syn-ods", "buildings_energy", [s2], ctx3, "How many tonnes of glass were collected in both regions together in 2022, and how does that compare with 2021 in percent?", "",
      [num(B["North"]["Glass"][1] + B["South"]["Glass"][1], 0), num(100 * ((B["North"]["Glass"][1] + B["South"]["Glass"][1]) / (B["North"]["Glass"][0] + B["South"]["Glass"][0]) - 1))])


# ================================================================================================ 11 NeTEx
def netex():
    ns = "http://www.netex.org.uk/netex"
    sp = []
    for i, (n, acc, lifts) in enumerate([("Gare du Lac", "true", 2), ("Pont Neuf Nord", "false", 0), ("Les Tilleuls", "unknown", 1)]):
        quays = "".join(f'<Quay id="Q{i}{k}" version="1"><Name>Quai {k + 1}</Name><AccessibilityAssessment id="a{i}{k}" version="1"><MobilityImpairedAccess>{"true" if k == 0 and acc == "true" else "false"}</MobilityImpairedAccess></AccessibilityAssessment></Quay>' for k in range(2 + i))
        eq = "".join(f'<EquipmentPlace id="EP{i}{k}" version="1"><placeEquipments><LiftEquipment id="L{i}{k}" version="1"><Name>Ascenseur {k + 1}</Name></LiftEquipment></placeEquipments></EquipmentPlace>' for k in range(lifts))
        sp.append(f'<StopPlace id="SP{i}" version="1"><Name>{n}</Name><Centroid><Location><Longitude>{6.1 + i / 100}</Longitude><Latitude>{46.2 + i / 100}</Latitude></Location></Centroid>'
                  f'<AccessibilityAssessment id="A{i}" version="1"><MobilityImpairedAccess>{acc}</MobilityImpairedAccess></AccessibilityAssessment>' + (f"<equipmentPlaces>{eq}</equipmentPlaces>" if eq else "") +
                  f'<TransportMode>rail</TransportMode><StopPlaceType>railStation</StopPlaceType><quays>{quays}</quays></StopPlace>')
    xml = f'<?xml version="1.0" encoding="UTF-8"?><PublicationDelivery xmlns="{ns}" version="1.1"><PublicationTimestamp>2026-02-01T00:00:00Z</PublicationTimestamp><dataObjects><SiteFrame id="SF" version="1"><stopPlaces>{"".join(sp)}</stopPlaces></SiteFrame></dataObjects></PublicationDelivery>'
    s1 = src("lacville_stops_netex.xml", xml)
    ctx = "Use the supplied stop reference file (NeTEx). Report what is recorded; unknown is not the same as false."
    c, d = "syn-netex", "transport"
    q(c, d, [s1], ctx, "How many stop places and how many quays does the file contain, and how many lifts are recorded at Gare du Lac?", "", [num(3, 0), num(2 + 3 + 4, 0), num(2, 0)])
    q(c, d, [s1], ctx, "Which stop place has mobility-impaired access recorded as unknown, and may we publish it as inaccessible?", "", [st("Les Tilleuls"), yn("No")])


def main():
    for fn in (gtfs, trees, energy, rasters, cityjson, ifc, graph, register, report, workbook, netex):
        fn()
        print(fn.__name__, "questions so far:", len(QS))
    with open(OUT / "SynthManifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(MAN[0]))
        w.writeheader()
        w.writerows(MAN)
    with open(ROOT / "cache" / "dev" / "Synth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(QS[0]))
        w.writeheader()
        w.writerows(QS)
    print(len(MAN), "sources,", len(QS), "questions")


if __name__ == "__main__":
    main()
