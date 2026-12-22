"""Third synthetic suite: larger and messier fictional packets (wide tables with cryptic columns, many similar worksheets, several map
layers in different CRS, hourly joins). No challenge source is read here.

Writes files to cache/dev/synth/, extends cache/dev/synth/AllSynthManifest.csv and writes cache/dev/Synth3.csv.
Usage: python tests/make_synth.py && python tests/make_synth2.py && python tests/make_synth3.py
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_synth as M  # noqa: E402
from make_synth import OUT, ROOT, csv_text, num, q, rx, src, st, yn  # noqa: E402

M.MAN.clear()
M.QS.clear()
rnd = random.Random(31)
npr = np.random.default_rng(31)


# ================================================================================================ 1 wide building register + consumption + groups + dictionary
def register():
    use = {"10": "Single-family house", "21": "Apartment building", "31": "Office", "32": "Retail", "41": "School", "42": "Day-care centre", "51": "Workshop"}
    heat = {"1": "District heat", "2": "Gas", "3": "Heat pump", "4": "Wood", "9": "Not recorded"}
    cons = {"1": "Brick", "2": "Concrete", "3": "Timber", "8": "Mixed", "9": "Not recorded"}
    rows, cons_rows = [], []
    for i in range(1, 1201):
        u = rnd.choices(list(use), [40, 30, 8, 8, 5, 4, 5])[0]
        h = rnd.choices(list(heat), [45, 20, 18, 9, 8])[0]
        y = "" if i % 29 == 0 else int(npr.integers(1890, 2025))
        gfa = int(npr.integers(60, 400)) if u == "10" else int(npr.integers(300, 9000))
        ren = "" if (y == "" or rnd.random() < 0.6 or y > 2005) else int(npr.integers(max(y + 10, 1975), 2025))
        rows.append({"OBJ_ID": f"ÅB{i:05d}", "KOMMUN_NR": "0874", "STADSDEL": rnd.choice(["Norr", "Söder", "Öster", "Hamnen"]), "BYGG_TYP": u, "BYGG_AR": y, "RENOV_AR": ren, "BTA": gfa, "ATEMP": "" if i % 17 == 0 else round(gfa * float(npr.uniform(0.82, 0.95))),
                     "ANT_VAN": 1 if u == "10" else int(npr.integers(2, 9)), "ANT_LGH": 1 if u == "10" else (int(npr.integers(6, 80)) if u == "21" else 0), "UPPV_KOD": h, "STOMME": rnd.choices(list(cons), [38, 30, 22, 5, 5])[0],
                     "ENKLASS": rnd.choices(["A", "B", "C", "D", "E", "F", "G", ""], [3, 8, 18, 25, 20, 12, 8, 6])[0], "DEKL_DAT": "" if rnd.random() < 0.15 else (date(2014, 1, 1) + timedelta(days=int(npr.integers(0, 4200)))).isoformat(), "AGARE": rnd.choices(["K", "P", "B", "S"], [8, 55, 30, 7])[0],
                     "SOLCELL": rnd.choices(["J", "N", ""], [14, 80, 6])[0], "SKYDD": rnd.choices(["", "Q", "K"], [92, 5, 3])[0], "X_SWEREF": round(6_580_000 + float(npr.uniform(0, 4000)), 1), "Y_SWEREF": round(670_000 + float(npr.uniform(0, 5000)), 1),
                     **{f"RES_{k:02d}": "" for k in range(1, 9)}, "STATUS": rnd.choices(["G", "R", "P"], [94, 4, 2])[0], "GRP": f"G{int(npr.integers(1, 13)):02d}"})
        if u != "10":
            for yy in (2022, 2023, 2024):
                base = gfa * float(npr.uniform(60, 140))
                if rnd.random() < 0.93:
                    cons_rows.append([f"ÅB{i:05d}", yy, "HEAT", round(base * (1 - 0.03 * (yy - 2022)), 1)])
                if rnd.random() < 0.97:
                    cons_rows.append([f"ÅB{i:05d}", yy, "ELEC", round(gfa * float(npr.uniform(18, 60)), 1)])
    hdr = list(rows[0])
    s1 = src("aspvik_byggregister.csv", csv_text([[r[h] for h in hdr] for r in rows], hdr, ";"))
    s2 = src("aspvik_forbrukning.csv", csv_text(cons_rows, ["obj_id", "year", "carrier", "kwh"], ";"))
    grp = [[f"G{k:02d}", n, m] for k, (n, m) in enumerate([("Lakeside", "Norr"), ("Old Port", "Hamnen"), ("Mill Quarter", "Söder"), ("Brickworks", "Öster"), ("Station", "Norr"), ("Garden Town", "Söder"), ("Pier", "Hamnen"), ("Upper Field", "Öster"), ("Lower Field", "Öster"), ("Tannery", "Söder"), ("North Gate", "Norr"), ("Dockside", "Hamnen")], 1)]
    s3 = src("aspvik_groups.csv", csv_text(grp, ["grp", "group_name", "main_district"], ";"))
    fields = [("OBJ_ID", "Building object", "Unique key"), ("KOMMUN_NR", "Municipality number", ""), ("STADSDEL", "City district", "Name"), ("BYGG_TYP", "Building type", "See code list"), ("BYGG_AR", "Year of construction", "Blank = unknown"), ("RENOV_AR", "Year of the last registered major renovation", "Blank = none registered"),
              ("BTA", "Gross floor area", "m2"), ("ATEMP", "Heated floor area", "m2; blank = not declared"), ("ANT_VAN", "Number of storeys", ""), ("ANT_LGH", "Number of dwellings", ""), ("UPPV_KOD", "Main heating", "See code list"), ("STOMME", "Load-bearing structure", "See code list"),
              ("ENKLASS", "Energy class of the latest declaration", "A (best) to G; blank = no valid declaration"), ("DEKL_DAT", "Date of the energy declaration", "ISO date"), ("AGARE", "Owner category", "K municipality, P private person, B company or housing association, S state"), ("SOLCELL", "Solar panels registered", "J yes, N no, blank not recorded"),
              ("SKYDD", "Heritage protection", "Q protected, K cultural value, blank none registered"), ("X_SWEREF", "Northing", "SWEREF 99 TM, metres"), ("Y_SWEREF", "Easting", "SWEREF 99 TM, metres"), ("STATUS", "Record status", "G in force, R demolished, P planned"), ("GRP", "Neighbourhood group", "Key to the groups file")]
    s4 = src("aspvik_codes.json", json.dumps({"title": "Aspvik building register, code lists", "updated": "2026-02-10", "fields": [{"name": a, "label": b, "note": c_} for a, b, c_ in fields],
                                                  "code_lists": [{"field": "BYGG_TYP", "code": k, "label": v} for k, v in use.items()] + [{"field": "UPPV_KOD", "code": k, "label": v} for k, v in heat.items()] + [{"field": "STOMME", "code": k, "label": v} for k, v in cons.items()]}, ensure_ascii=False))
    s5 = src("aspvik_guide.md", """# Aspvik building packet (fictional)

The register lists building objects of the municipality. One row is one building object; a property can hold several objects.
Only records with STATUS G describe existing buildings; R rows are kept for history and P rows are permits that may never be built.

## Consumption
aspvik_forbrukning.csv holds yearly consumption in kWh by carrier (HEAT = heat delivered or produced on site, ELEC = electricity bought). Single-family houses are not metered centrally and do not appear.
A missing year means that no reading was delivered. It is not a zero.

## Declarations
ENKLASS is the class of the latest valid energy declaration. It is calculated for normal use and is not a measurement.

## Use
Percentages should be given with two decimals. Intensities are kWh per square metre of heated floor area (ATEMP); buildings without ATEMP cannot be used for them.""")
    S = [s1, s2, s3, s4, s5]
    c, d = "syn3-register", "buildings_energy"
    ctx = "Use the Aspvik packet. Unless the question says otherwise, work with records in force (STATUS G). Percentages with two decimals."
    G = [r for r in rows if r["STATUS"] == "G"]
    q(c, d, S, ctx, "How many records are in force, how many are demolished and how many are only planned? What share of all rows is in force?", "", [num(len(G), 0), num(sum(r["STATUS"] == "R" for r in rows), 0), num(sum(r["STATUS"] == "P" for r in rows), 0), num(100 * len(G) / len(rows))])
    ap = [r for r in G if r["BYGG_TYP"] == "21"]
    q(c, d, S, ctx, "Among the existing apartment buildings, how many are heated by district heat, and what percentage of them is that?", "", [num(sum(r["UPPV_KOD"] == "1" for r in ap), 0), num(100 * sum(r["UPPV_KOD"] == "1" for r in ap) / len(ap))])
    q(c, d, S, ctx, "How many dwellings do the existing apartment buildings in Hamnen contain in total, and how many such buildings are there?", "", [num(sum(r["ANT_LGH"] for r in ap if r["STADSDEL"] == "Hamnen"), 0), num(sum(r["STADSDEL"] == "Hamnen" for r in ap), 0)])
    byid = {r["OBJ_ID"]: r for r in rows}
    off = {r["OBJ_ID"] for r in G if r["BYGG_TYP"] == "31"}
    e24 = [x for x in cons_rows if x[0] in off and x[1] == 2024 and x[2] == "ELEC"]
    q(c, d, S, ctx, "What was the total electricity consumption of existing offices in 2024 in kWh, and for how many offices is a 2024 reading available? How many offices have none?", "", [num(sum(x[3] for x in e24), 1, 0.2), num(len(e24), 0), num(len(off) - len(e24), 0)])
    h24 = {x[0]: x[3] for x in cons_rows if x[1] == 2024 and x[2] == "HEAT"}
    sch = [r for r in G if r["BYGG_TYP"] == "41" and r["ATEMP"] != "" and r["OBJ_ID"] in h24]
    q(c, d, S, ctx, "What is the area-weighted heat intensity of existing schools in 2024 (total heat divided by total heated floor area, only schools with both values), and how many schools enter the calculation?", "", [num(sum(h24[r["OBJ_ID"]] for r in sch) / sum(r["ATEMP"] for r in sch)), num(len(sch), 0)])
    q(c, d, S, ctx, "Can a missing 2023 heat reading of a building be treated as zero consumption?", "", [yn("No")])
    old = [r for r in G if r["BYGG_AR"] != "" and r["BYGG_AR"] < 1945]
    q(c, d, S, ctx, "How many existing buildings were constructed before 1945, how many of these have a registered major renovation, and how many existing buildings have no construction year?", "", [num(len(old), 0), num(sum(r["RENOV_AR"] != "" for r in old), 0), num(sum(r["BYGG_AR"] == "" for r in G), 0)])
    cl = [r for r in G if r["ENKLASS"] != ""]
    q(c, d, S, ctx, "Of the existing buildings with a valid energy class, what percentage is in class E, F or G? Is the class a measured consumption?", "", [num(100 * sum(r["ENKLASS"] in "EFG" for r in cl) / len(cl)), yn("No")])
    gn = {g[0]: g[1] for g in grp}
    cg = Counter(gn[r["GRP"]] for r in G)
    mx = cg.most_common(1)[0]
    q(c, d, S, ctx, "Which neighbourhood group has the most existing buildings, and how many?", "", [st(mx[0]), num(mx[1], 0)])
    own = [r for r in G if r["AGARE"] == "K"]
    q(c, d, S, ctx, "How many existing buildings belong to the municipality, and how many of them have registered solar panels? For how many of them is it not recorded?", "", [num(len(own), 0), num(sum(r["SOLCELL"] == "J" for r in own), 0), num(sum(r["SOLCELL"] == "" for r in own), 0)])
    tm = [r for r in G if r["STOMME"] == "3"]
    q(c, d, S, ctx, "What is the mean gross floor area of existing timber buildings, and how does it compare with existing brick buildings?", "", [num(sum(r["BTA"] for r in tm) / len(tm)), num(sum(r["BTA"] for r in G if r["STOMME"] == "1") / sum(r["STOMME"] == "1" for r in G))])


# ================================================================================================ 2 many similar worksheets
def statistics():
    import openpyxl
    areas = ["Metropolitan", "Non-metropolitan", "Capital", "All areas"]
    books = {}
    truth = {}

    def book(fn, code, specs):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Cover"
        ws.append([f"{code}: Regional transport statistics of Ostmark (fictional)"])
        ws.append(["[r] = revised, [x] = not available, [z] = not applicable. Financial years end in March."])
        nt = wb.create_sheet("Notes")
        nt.append(["Note number", "Note text"])
        nt.append(["Note 1", "From the year ending March 2023 the Capital figures exclude night services, which were moved to another operator."])
        nt.append(["Note 2", "Figures for the year ending March 2021 were affected by travel restrictions."])
        nt.append(["Note 3", "Concessionary journeys are those made with an older person's or disabled person's pass; youth passes are not included."])
        for sh, title, unit, lo, hi, trend in specs:
            w = wb.create_sheet(sh)
            w.append([f"Table {sh}: {title} ({unit}): Ostmark, annual from year ending March 2015"])
            w.append(["This worksheet contains one table. Some cells refer to notes, which can be found in the notes worksheet."])
            w.append([])
            w.append(["Year ending March"] + [a + (" [note 1]" if a == "Capital" else "") for a in areas])
            for y in range(2015, 2026):
                f = 0.42 if y == 2021 else 0.8 if y == 2022 else 1.0 + trend * (y - 2015)
                v = [round(float(npr.uniform(lo, hi)) * f, 4) for _ in range(3)]
                tot = round(sum(v), 4) if unit not in ("pence", "percentage", "index") else round(sum(v) / 3, 4)
                w.append([y] + v + [tot])
                truth[(sh, y)] = dict(zip(areas, v + [tot]))
            for row in w.iter_rows(min_row=5, min_col=2):
                for cl in row:
                    cl.number_format = "#,##0.0" if unit not in ("pence", "percentage") else "0.00"
        books[fn] = src(fn, writer=lambda p: wb.save(p))
    book("ostmark_ot01.xlsx", "OT01", [("OT01a", "Local bus passenger journeys", "millions", 300, 520, -0.012), ("OT01b", "Local bus passenger journeys per head of population", "journeys", 40, 160, -0.013), ("OT01c", "Concessionary local bus journeys", "millions", 60, 130, -0.03), ("OT01d", "Local bus passenger kilometres", "millions", 1500, 2600, -0.01)])
    book("ostmark_ot02.xlsx", "OT02", [("OT02a", "Local bus vehicle kilometres", "millions", 180, 420, -0.015), ("OT02b", "Local bus vehicle kilometres on supported services", "millions", 20, 80, -0.05), ("OT02c", "Local bus vehicle hours", "thousands", 9000, 21000, -0.01)])
    book("ostmark_ot03.xlsx", "OT03", [("OT03a", "Operating revenue from passenger fares at current prices", "million crowns", 300, 700, 0.01), ("OT03b", "Operating revenue from passenger fares at 2025 prices", "million crowns", 320, 760, -0.005), ("OT03c", "Public support at current prices", "million crowns", 150, 420, 0.02), ("OT03d", "Operating cost per vehicle kilometre", "pence", 180, 320, 0.02)])
    book("ostmark_ot04.xlsx", "OT04", [("OT04a", "Buses in service at the end of March", "number", 3000, 9000, -0.01), ("OT04b", "Buses with zero tailpipe emissions", "number", 100, 2000, 0.05), ("OT04c", "Average age of the fleet", "years", 6, 9, 0.0), ("OT04d", "Services running on time", "percentage", 70, 92, 0.0)])
    g = src("ostmark_guide.md", "# Ostmark statistics packet (fictional)\nFour workbooks with one table per worksheet. Use stored cell values unless the question asks for displayed values. Current-price and constant-price tables must not be mixed. Cite workbook, sheet and cell.")
    S = list(books.values()) + [g]
    c, d = "syn3-statistics", "transport"
    ctx = "Use the Ostmark workbooks with their stored values. Keep intermediate results unrounded and give two decimals."
    T = lambda sh, y, a: truth[(sh, y)][a]
    q(c, d, S, ctx, "By what percentage did local bus passenger journeys in Metropolitan areas change between the years ending March 2015 and March 2025?", "", [num(100 * (T("OT01a", 2025, "Metropolitan") / T("OT01a", 2015, "Metropolitan") - 1))])
    q(c, d, S, ctx, "In the year ending March 2024, how many passenger journeys were made per vehicle kilometre in Non-metropolitan areas?", "", [num(T("OT01a", 2024, "Non-metropolitan") / T("OT02a", 2024, "Non-metropolitan"))])
    q(c, d, S, ctx, "What share of vehicle kilometres in all areas was run on supported services in the year ending March 2020?", "", [num(100 * T("OT02b", 2020, "All areas") / T("OT02a", 2020, "All areas"))])
    q(c, d, S, ctx, "Fare revenue of Capital rose between 2022 and 2023 in the current-price table. Is the 2023 Capital figure comparable with earlier years, and why? Give the 2023 value at current prices.", "", [yn("No"), num(T("OT03a", 2023, "Capital")), rx(r"(?i)night")])
    q(c, d, S, ctx, "What percentage of the buses in service had zero tailpipe emissions in Metropolitan areas at the end of March 2025, and what was it in 2016?", "", [num(100 * T("OT04b", 2025, "Metropolitan") / T("OT04a", 2025, "Metropolitan")), num(100 * T("OT04b", 2016, "Metropolitan") / T("OT04a", 2016, "Metropolitan"))])
    q(c, d, S, ctx, "What was the average distance per passenger journey in the Capital in the year ending March 2019, in kilometres?", "", [num(T("OT01d", 2019, "Capital") / T("OT01a", 2019, "Capital"))])
    q(c, d, S, ctx, "Do the concessionary journeys include journeys made with youth passes? What was their share of all local bus journeys in all areas in the year ending March 2025?", "", [yn("No"), num(100 * T("OT01c", 2025, "All areas") / T("OT01a", 2025, "All areas"))])
    yrs = range(2015, 2026)
    lo = min(yrs, key=lambda y: T("OT04d", y, "Non-metropolitan"))
    q(c, d, S, ctx, "In which year was the share of services running on time lowest in Non-metropolitan areas, and what was it?", "", [num(lo, 0), num(T("OT04d", lo, "Non-metropolitan"))])
    q(c, d, S, ctx, "How much fare revenue was earned per passenger journey in all areas in the year ending March 2025 at current prices, in crowns?", "", [num(T("OT03a", 2025, "All areas") / T("OT01a", 2025, "All areas"))])
    q(c, d, S, ctx, "Public support in Non-metropolitan areas: what was it in the year ending March 2018, and what was the ratio of public support to fare revenue (both at current prices) in percent?", "", [num(T("OT03c", 2018, "Non-metropolitan")), num(100 * T("OT03c", 2018, "Non-metropolitan") / T("OT03a", 2018, "Non-metropolitan"))])


# ================================================================================================ 3 five map layers
def layers():
    from pyproj import Transformer
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import unary_union
    tf = Transformer.from_crs(28992, 4326, always_xy=True)
    x0, y0 = 120000, 480000
    dist = {}
    for i, n in enumerate(["Waterkant", "Molenwijk", "Parkzicht"]):
        dist[n] = Polygon([(x0 + 800 * i, y0), (x0 + 800 * (i + 1), y0), (x0 + 800 * (i + 1), y0 + 1200), (x0 + 800 * i, y0 + 1200)])
    parks = {"Zuiderpark": Polygon([(x0 + 100, y0 + 100), (x0 + 600, y0 + 120), (x0 + 560, y0 + 520), (x0 + 130, y0 + 480)]), "Kloosterhof": Polygon([(x0 + 1000, y0 + 700), (x0 + 1400, y0 + 700), (x0 + 1400, y0 + 1000), (x0 + 1000, y0 + 1000)], [[(x0 + 1100, y0 + 800), (x0 + 1200, y0 + 800), (x0 + 1200, y0 + 900), (x0 + 1100, y0 + 900)]]),
             "Vlinderveld": Polygon([(x0 + 1700, y0 + 200), (x0 + 2300, y0 + 260), (x0 + 2250, y0 + 600), (x0 + 1720, y0 + 560)])}
    roads = []
    for i in range(12):
        cls = ["main", "local", "cycle"][i % 3]
        roads.append((f"W{i + 1:02d}", cls, LineString([(x0 + 200 * i, y0 - 20), (x0 + 200 * i + 60, y0 + 600), (x0 + 200 * i + 30, y0 + 1220)])))
    sp = {"TIL": ("Tilia", "lime"), "QUE": ("Quercus", "oak"), "PLA": ("Platanus", "plane"), "BET": ("Betula", "birch"), "ULM": ("Ulmus", "elm")}
    trees = []
    for i in range(700):
        x, y = x0 + float(npr.uniform(5, 2395)), y0 + float(npr.uniform(5, 1195))
        trees.append([f"B{i + 1:04d}", rnd.choices(list(sp), [30, 25, 15, 20, 10])[0], "" if i % 31 == 0 else int(npr.integers(1940, 2024)), "" if i % 19 == 0 else round(float(npr.uniform(2, 24)), 1), rnd.choice(["goed", "goed", "redelijk", "slecht", ""]), x, y])
    trees.append(trees[10][:])
    gj = lambda feats: json.dumps({"type": "FeatureCollection", "features": feats})
    ll = lambda pts: [list(tf.transform(*p)) for p in pts]
    s1 = src("heuvelrode_wijken.geojson", gj([{"type": "Feature", "properties": {"wijknaam": n, "inwoners": 4000 + 750 * i}, "geometry": {"type": "Polygon", "coordinates": [ll(p.exterior.coords)]}} for i, (n, p) in enumerate(dist.items())]))
    s2 = src("heuvelrode_parken.geojson", gj([{"type": "Feature", "properties": {"parknaam": n, "beheer": "gemeente"}, "geometry": {"type": "Polygon", "coordinates": [ll(p.exterior.coords)] + [ll(r.coords) for r in p.interiors]}} for n, p in parks.items()]))
    s3 = src("heuvelrode_wegen.geojson", gj([{"type": "Feature", "properties": {"wegvak": a, "klasse": b}, "geometry": {"type": "LineString", "coordinates": ll(g_.coords)}} for a, b, g_ in roads]))
    s4 = src("heuvelrode_bomen.csv", csv_text([[t[0], t[1], t[2], t[3], t[4], round(t[5], 2), round(t[6], 2)] for t in trees], ["boom_id", "soort_code", "plantjaar", "hoogte_m", "conditie", "x_rd", "y_rd"], ";"))
    s5 = src("heuvelrode_soorten.csv", csv_text([[k, a, b] for k, (a, b) in sp.items()], ["soort_code", "geslacht", "english_name"], ";"))
    s6 = src("heuvelrode_toelichting.md", "# Heuvelrode green packet (fictional)\nMap layers are published in longitude/latitude (EPSG:4326); trees are in RD New (EPSG:28992). Measure in EPSG:28992. hoogte_m: estimated height, blank = not estimated. conditie: goed (good), redelijk (fair), slecht (poor), blank = not inspected. The tree list contains municipal trees only. klasse: main = main road, local = local street, cycle = separate cycle path.")
    S = [s1, s2, s3, s4, s5, s6]
    c, d = "syn3-layers", "urban_greenery"
    ctx = "Use the Heuvelrode layers. Measure in EPSG:28992; boundaries count as inside. Keep every row of the tree list unless the question says otherwise. Two decimals."
    P = [Point(round(t[5], 2), round(t[6], 2)) for t in trees]
    inp = lambda pol: [i for i, p in enumerate(P) if pol.covers(p)]
    q(c, d, S, ctx, "What is the area of Kloosterhof in hectares, and how many trees of the list stand in it?", "", [num(parks["Kloosterhof"].area / 1e4, 2, 0.011), num(len(inp(parks["Kloosterhof"])), 0)])
    zi = inp(parks["Zuiderpark"])
    g = Counter(sp[trees[i][1]][0] for i in zi).most_common()
    q(c, d, S, ctx, "Which genus is the most frequent among the trees in Zuiderpark, how many trees of that genus are there and what share of the park's trees is that?", "", [st(g[0][0]), num(g[0][1], 0), num(100 * g[0][1] / len(zi))])
    mr = unary_union([r for a, b, r in roads if b == "main"])
    q(c, d, S, ctx, "How many trees stand within 15 m of a main road (limit included)?", "", [num(sum(mr.distance(p) <= 15 for p in P), 0)])
    q(c, d, S, ctx, "What is the total length of separate cycle paths, and what share of the total road length is that?", "", [num(sum(r.length for a, b, r in roads if b == "cycle"), 2, 0.6), num(100 * sum(r.length for a, b, r in roads if b == "cycle") / sum(r.length for _, _, r in roads), 2, 0.02)])
    md = inp(dist["Molenwijk"])
    q(c, d, S, ctx, "How many trees are there in Molenwijk per 1,000 inhabitants?", "", [num(1000 * len(md) / 4750)])
    dens = {n: sum(p.intersection(w).area for p in parks.values()) / w.area for n, w in dist.items()}
    b = max(dens, key=dens.get)
    q(c, d, S, ctx, "In which district do parks cover the largest share of the area, and what is that share in percent?", "", [st(b), num(100 * dens[b], 2, 0.02)])
    oak = [t for t in trees if t[1] == "QUE" and t[3] != ""]
    q(c, d, S, ctx, "What is the mean estimated height of the oaks, and how many oak rows have no height?", "", [num(sum(t[3] for t in oak) / len(oak)), num(sum(t[1] == "QUE" and t[3] == "" for t in trees), 0)])
    q(c, d, S, ctx, "Are there duplicate tree ids? Give the number of rows, of distinct ids, and the repeated id.", "", [yn("Yes"), num(len(trees), 0), num(len({t[0] for t in trees}), 0), st(trees[10][0])])
    q(c, d, S, ctx, "How many trees in Vlinderveld were not inspected for condition, and may we describe them as healthy?", "", [num(sum(trees[i][4] == "" for i in inp(parks["Vlinderveld"])), 0), yn("No")])
    nopark = [i for i, p in enumerate(P) if not any(k.covers(p) for k in parks.values())]
    q(c, d, S, ctx, "What percentage of the tree rows lies outside all three parks?", "", [num(100 * len(nopark) / len(P))])


# ================================================================================================ 4 trips + weather + stations
def weather():
    stn = [(f"S{i:02d}", n, round(47.0 + 0.004 * i, 5), round(8.5 + 0.005 * ((i * 3) % 7), 5), 8 + (i * 5) % 15, ["centre", "lake", "hill"][i % 3]) for i, n in enumerate(["Hauptplatz", "Seepromenade", "Bahnhof", "Spital", "Bergstation", "Messe", "Stadion", "Museum", "Hafen"], 1)]
    wx = []
    for h in range(30 * 24):
        t = datetime(2025, 6, 1) + timedelta(hours=h)
        wx.append([t.strftime("%Y-%m-%d %H:00"), round(16 + 8 * math.sin((t.hour - 8) / 24 * 2 * math.pi) + float(npr.normal(0, 2)), 1), round(float(npr.gamma(0.6, 2.2)), 1) if rnd.random() < 0.12 else 0.0])
    wet = {w[0][:13] for w in wx if w[2] > 0}
    tr = []
    for i in range(1, 6001):
        t = datetime(2025, 6, 1) + timedelta(minutes=int(npr.integers(0, 30 * 24 * 60)))
        a, b = rnd.choice(stn), rnd.choice(stn)
        dur = int(npr.gamma(2.2, 400)) + 30
        tr.append([f"T{i:05d}", a[0], b[0] if rnd.random() > 0.02 else "", t.strftime("%Y-%m-%d %H:%M"), dur, rnd.choices(["abo", "single", "staff"], [60, 36, 4])[0], rnd.choices(["bike", "ebike"], [55, 45])[0]])
    s1 = src("seetal_trips_june2025.csv", csv_text(tr, ["trip_id", "from_station", "to_station", "start_local", "duration_s", "ticket", "vehicle"]))
    s2 = src("seetal_stations.csv", csv_text(stn, ["station_id", "name", "lat", "lon", "docks", "zone"]))
    s3 = src("seetal_weather_june2025.csv", csv_text(wx, ["hour_local", "temp_c", "rain_mm"]))
    s4 = src("seetal_notes.md", "# Seetal bike hire, June 2025 (fictional)\nTrips: one row per rental; duration_s in seconds; ticket staff = trips by staff for rebalancing, to be left out of customer statistics. A blank to_station means the bike was not docked. Weather: hourly values, rain_mm is the rain that fell in that hour. Distances between stations are straight lines on the WGS84 ellipsoid.")
    S = [s1, s2, s3, s4]
    c, d = "syn3-weather", "transport"
    ctx = "Use the Seetal files. Leave staff trips out unless the question asks for them. Minutes and percentages with two decimals."
    C_ = [t for t in tr if t[5] != "staff"]
    q(c, d, S, ctx, "How many customer trips are there, and how many rows are staff trips?", "", [num(len(C_), 0), num(len(tr) - len(C_), 0)])
    eb = [t for t in C_ if t[6] == "ebike"]
    q(c, d, S, ctx, "What share of customer trips was made by e-bike, and what was the mean duration of those trips in minutes?", "", [num(100 * len(eb) / len(C_)), num(sum(t[4] for t in eb) / len(eb) / 60)])
    w = [t for t in C_ if t[3][:13] in wet]
    q(c, d, S, ctx, "How many customer trips started in an hour with rain (rain_mm above 0), and what percentage of the customer trips is that?", "", [num(len(w), 0), num(100 * len(w) / len(C_))])
    q(c, d, S, ctx, "In how many hours of June did it rain, and does a low trip count in those hours prove that rain keeps people from cycling?", "", [num(len(wet), 0), yn("No")])
    zone = {s[0]: s[5] for s in stn}
    zc = Counter(zone[t[1]] for t in C_)
    q(c, d, S, ctx, "From which zone did most customer trips start, and how many?", "", [st(zc.most_common(1)[0][0]), num(zc.most_common(1)[0][1], 0)])
    nm = {s[0]: s[1] for s in stn}
    net = Counter(t[2] for t in C_ if t[2])
    net.subtract(Counter(t[1] for t in C_))
    best = max(net, key=lambda k: net[k])
    q(c, d, S, ctx, "Which station had the largest surplus of customer arrivals over departures, and how large was it?", "", [st(nm[best]), num(net[best], 0)])
    from pyproj import Geod
    gd = Geod(ellps="WGS84")
    a, b = stn[0], stn[4]
    q(c, d, S, ctx, "What is the straight-line distance between Hauptplatz and Bergstation in metres?", "", [num(gd.inv(a[3], a[2], b[3], b[2])[2], 1, 0.2)])
    nd = [t for t in C_ if t[2] == ""]
    q(c, d, S, ctx, "How many customer trips have no arrival station, and may they be counted as round trips?", "", [num(len(nd), 0), yn("No")])
    su = [t for t in C_ if datetime.strptime(t[3], "%Y-%m-%d %H:%M").weekday() == 6]
    q(c, d, S, ctx, "How many customer trips started on Sundays, and how many Sundays does June 2025 have?", "", [num(len(su), 0), num(5, 0)])


# ================================================================================================ 5 surface model, buildings, points
def heights():
    import laspy
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import Point, Polygon
    H = W = 160
    yy, xx = np.mgrid[0:H, 0:W]
    dtm = 40 + 0.01 * xx + 0.02 * yy
    dsm = dtm.copy()
    bl = {"HUS1": (20, 20, 60, 50, 7.5), "HUS2": (80, 30, 110, 90, 12.0), "HUS3": (30, 100, 70, 140, 4.2), "HUS4": (120, 110, 150, 150, 18.5)}
    for n, (c0, r0, c1, r1, h) in bl.items():
        dsm[r0:r1, c0:c1] = dtm[r0:r1, c0:c1] + h
    dsm[60:75, 10:18] = dtm[60:75, 10:18] + 9.0
    dsm[0:2, :] = -9999
    X0, Y0 = 500000.0, 6200000.0
    tr = from_origin(X0, Y0, 0.5, 0.5)

    def w(arr):
        def f(p):
            with rasterio.open(p, "w", driver="GTiff", height=H, width=W, count=1, dtype="float32", crs="EPSG:25833", transform=tr, nodata=-9999) as ds:
                ds.write(arr.astype("float32"), 1)
        return f
    s1, s2 = src("skarholm_dsm_05m.tif", writer=w(dsm)), src("skarholm_dtm_05m.tif", writer=w(dtm))
    feats = []
    for n, (c0, r0, c1, r1, h) in bl.items():
        ring = [(X0 + c0 * 0.5, Y0 - r0 * 0.5), (X0 + c1 * 0.5, Y0 - r0 * 0.5), (X0 + c1 * 0.5, Y0 - r1 * 0.5), (X0 + c0 * 0.5, Y0 - r1 * 0.5)]
        feats.append({"type": "Feature", "properties": {"hus_id": n, "floors": max(1, round(h / 3))}, "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in ring + ring[:1]]]}})
    s3 = src("skarholm_footprints.geojson", json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::25833"}}, "features": feats}))
    n = 5000
    px, py = X0 + npr.uniform(0, 80, n), Y0 - npr.uniform(1.2, 80, n)
    cc, rr = ((px - X0) / 0.5).astype(int).clip(0, W - 1), ((Y0 - py) / 0.5).astype(int).clip(0, H - 1)
    z = np.where(dsm[rr, cc] > -9000, dsm[rr, cc], dtm[rr, cc])
    obj = z - dtm[rr, cc]
    cls = np.where(obj < 0.3, 2, 6)
    cls[(cc >= 10) & (cc < 18) & (rr >= 60) & (rr < 75)] = 5

    def lw(p):
        hd = laspy.LasHeader(point_format=6, version="1.4")
        hd.offsets, hd.scales = [X0, Y0, 0], [0.01, 0.01, 0.01]
        las = laspy.LasData(hd)
        las.x, las.y, las.z = px, py, z
        las.classification = cls.astype("uint8")
        las.return_number = np.ones(n, "uint8")
        las.number_of_returns = np.ones(n, "uint8")
        las.write(str(p))
    s4 = src("skarholm_points.laz", writer=lambda p: lw(p))
    s5 = src("skarholm_heights.md", "# Skarholm heights (fictional)\nDSM and DTM are 0.5 m grids (EPSG:25833), nodata -9999. Object height = DSM minus DTM on cells valid in both. Footprints come from the base map; a cell belongs to a footprint when its centre lies inside. Point classes: 2 ground, 5 high vegetation, 6 building. Object height is not a legal building height.")
    S = [s1, s2, s3, s4, s5]
    c, d = "syn3-heights", "buildings_energy"
    ctx = "Use the Skarholm grids, footprints and points. Metres with two decimals."
    oh = np.where(dsm > -9000, dsm - dtm, np.nan)

    def cells(nm):
        c0, r0, c1, r1, h = bl[nm]
        return oh[r0:r1, c0:c1]
    q(c, d, S, ctx, "What is the mean object height inside the footprint HUS2, and how many cell centres lie in it?", "", [num(float(np.nanmean(cells("HUS2"))), 2, 0.011), num(cells("HUS2").size, 0)])
    q(c, d, S, ctx, "Which footprint has the greatest area, and what is its area in square metres?", "", [st(max(bl, key=lambda k: (bl[k][2] - bl[k][0]) * (bl[k][3] - bl[k][1]))), num(max((v[2] - v[0]) * (v[3] - v[1]) for v in bl.values()) * 0.25, 2, 0.02)])
    q(c, d, S, ctx, "How many cells have an object height of at least 3 m, and what area is that in square metres?", "", [num(int((oh >= 3 - 1e-6).sum()), 0), num(int((oh >= 3 - 1e-6).sum()) * 0.25, 2, 0.02)])
    q(c, d, S, ctx, "How many points are classified as building, and how many of them lie inside footprint HUS4 (boundary included)?", "", [num(int((cls == 6).sum()), 0), num(int(((cls == 6) & (np.round(px, 2) >= X0 + 60) & (np.round(px, 2) <= X0 + 75) & (np.round(py, 2) <= Y0 - 55) & (np.round(py, 2) >= Y0 - 75)).sum()), 0, 1.01)])
    q(c, d, S, ctx, "How many grid cells have no DSM value? Does the missing value mean that the surface lies at height 0?", "", [num(320, 0), yn("No")])
    q(c, d, S, ctx, "Can the object height of HUS1 be quoted as its legal building height? What is the mean object height there?", "", [yn("No"), num(7.5, 2, 0.011)])
    q(c, d, S, ctx, "What share of all points is ground, and how many points are high vegetation?", "", [num(100 * (cls == 2).mean()), num(int((cls == 5).sum()), 0)])


def main():
    for fn in (register, statistics, layers, weather, heights):
        fn()
        print(fn.__name__, "questions so far:", len(M.QS))
    with open(OUT / "AllSynthManifest.csv", newline="", encoding="utf-8") as f:
        first = [r for r in csv.DictReader(f) if r["Source_ID"] not in {m["Source_ID"] for m in M.MAN}]
    with open(OUT / "AllSynthManifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(M.MAN[0]))
        w.writeheader()
        w.writerows(first + M.MAN)
    with open(ROOT / "cache" / "dev" / "Synth3.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(M.QS[0]))
        w.writeheader()
        w.writerows(M.QS)
    print(len(M.MAN), "new sources,", len(M.QS), "questions")


if __name__ == "__main__":
    main()
