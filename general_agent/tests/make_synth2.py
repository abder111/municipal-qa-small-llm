"""Second synthetic development suite (other fictional cities, formats and question styles). No challenge source is read here.

Writes files to cache/dev/synth/, cache/dev/synth/AllSynthManifest.csv (suites 1 and 2 together) and cache/dev/Synth2.csv.
Usage: python tests/make_synth.py && python tests/make_synth2.py
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_synth as M  # noqa: E402
from make_synth import OUT, ROOT, csv_text, hms, num, q, rx, src, st, yn  # noqa: E402

M.MAN.clear()
M.QS.clear()
rnd = random.Random(7)
npr = np.random.default_rng(7)


# ================================================================================================ 1 collisions + casualties + data guide
def collisions():
    import openpyxl
    sev, road, light = {1: "Fatal", 2: "Serious", 3: "Slight"}, {1: "Roundabout", 2: "One way street", 3: "Dual carriageway", 6: "Single carriageway", 9: "Unknown"}, {1: "Daylight", 4: "Darkness - lights lit", 6: "Darkness - no lighting", -1: "Data missing"}
    dist = {"W01": "Aldermoor", "W02": "Bexfield", "W03": "Cray Vale", "W04": "Dunmere"}
    rows, cas = [], []
    for i in range(1, 2401):
        d = date(2024, 1, 1) + timedelta(days=int(npr.integers(0, 366)))
        s = rnd.choices([1, 2, 3], [2, 18, 80])[0]
        n = 1 + int(npr.poisson(0.35))
        rows.append([f"24C{i:05d}", d.strftime("%d/%m/%Y"), f"{int(npr.integers(0, 24)):02d}:{int(npr.integers(0, 60)):02d}", s, rnd.choices([1, 2, 3, 6, 9], [7, 3, 15, 70, 5])[0], rnd.choices([1, 4, 6, -1], [68, 24, 6, 2])[0],
                     rnd.choice([20, 30, 30, 30, 40, 60, -1]), rnd.choices(list(dist), [4, 3, 2, 1])[0], int(npr.integers(1, 4)), n, "" if i % 97 == 0 else round(float(npr.uniform(450000, 455000)), 1), "" if i % 97 == 0 else round(float(npr.uniform(310000, 314000)), 1)])
        for k in range(1, n + 1):
            cas.append([f"24C{i:05d}", k, rnd.choices([1, 2, 3], [55, 25, 20])[0], rnd.choices([1, 2, -1], [58, 40, 2])[0], rnd.choices([int(npr.integers(1, 95)), -1], [97, 3])[0], s if k == 1 else max(s, rnd.choice([2, 3]))])
    s1 = src("cravenshire_collisions_2024.csv", csv_text(rows, ["collision_index", "date", "time", "collision_severity", "road_type", "light_conditions", "speed_limit", "district_code", "number_of_vehicles", "number_of_casualties", "easting", "northing"]))
    s2 = src("cravenshire_casualties_2024.csv", csv_text(cas, ["collision_index", "casualty_reference", "casualty_class", "sex_of_casualty", "age_of_casualty", "casualty_severity"]))
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Code list"
    ws.append(["table", "field name", "code/format", "label", "note"])
    for f, mp in (("collision_severity", sev), ("road_type", road), ("light_conditions", light)):
        for k, v in mp.items():
            ws.append(["collision", f, k, v, "-1 means the value was not recorded" if k == -1 else ""])
    ws.append(["collision", "speed_limit", "", "", "mph; -1 = data missing or out of range"])
    for k, v in dist.items():
        ws.append(["collision", "district_code", k, v, ""])
    for k, v in {1: "Driver or rider", 2: "Passenger", 3: "Pedestrian"}.items():
        ws.append(["casualty", "casualty_class", k, v, ""])
    for k, v in {1: "Male", 2: "Female", -1: "Data missing or out of range"}.items():
        ws.append(["casualty", "sex_of_casualty", k, v, ""])
    for k, v in sev.items():
        ws.append(["casualty", "casualty_severity", k, v, ""])
    s3 = src("cravenshire_data_guide.xlsx", writer=lambda p: wb.save(p))
    S = [s1, s2, s3]
    c, d = "syn2-collisions", "transport"
    ctx = "Use the supplied 2024 collision and casualty files with the data guide. The records are police-reported injury collisions; they do not measure all crashes. Keep percentages to two decimals."
    R = {n: i for i, n in enumerate(["id", "date", "time", "sev", "road", "light", "speed", "dist", "veh", "cas", "e", "n"])}
    n1 = len(rows)
    ser = [r for r in rows if r[R["sev"]] == 2]
    q(c, d, S, ctx, "How many collisions are coded Serious, and what share of all collision records is that?", "", [num(len(ser), 0), num(100 * len(ser) / n1)])
    dun = [r for r in rows if r[R["dist"]] == "W04"]
    q(c, d, S, ctx, "Compare Bexfield and Dunmere: how many collision records does each have, and in which is the share of Fatal or Serious collisions higher? Give both shares.", "",
      [num(sum(r[R["dist"]] == "W02" for r in rows), 0), num(len(dun), 0)] + [num(100 * sum(r[R["sev"]] <= 2 for r in rows if r[R["dist"]] == k) / sum(r[R["dist"]] == k for r in rows)) for k in ("W02", "W04")])
    miss = sum(r[R["light"]] == -1 for r in rows)
    q(c, d, S, ctx, "How many records have light_conditions -1, and may we count them as darkness?", "", [num(miss, 0), yn("No")])
    q(c, d, S, ctx, "Do the casualty rows add up to the number_of_casualties recorded in the collision file? Give both totals.", "", [yn("Yes"), num(len(cas), 0)])
    ped = [x for x in cas if x[2] == 3]
    q(c, d, S, ctx, "How many casualties are pedestrians, how many of those are recorded as female, and how many have no recorded sex?", "", [num(len(ped), 0), num(sum(x[3] == 2 for x in ped), 0), num(sum(x[3] == -1 for x in ped), 0)])
    ages = [x[4] for x in cas if x[4] != -1]
    q(c, d, S, ctx, "What is the mean recorded age of the casualties, leaving out missing ages, and how many casualty rows have no age?", "", [num(sum(ages) / len(ages)), num(len(cas) - len(ages), 0)])
    wk = [r for r in rows if datetime.strptime(r[1], "%d/%m/%Y").weekday() >= 5]
    q(c, d, S, ctx, "How many collisions happened on a Saturday or Sunday, and what percentage of the records is that?", "", [num(len(wk), 0), num(100 * len(wk) / n1)])
    blank = sum(r[R["e"]] == "" for r in rows)
    q(c, d, S, ctx, "How many collision records cannot be placed on a map because they have no coordinates? Does a record without coordinates mean that no collision took place?", "", [num(blank, 0), yn("No")])
    q(c, d, S, ctx, "Can we say that Aldermoor is the most dangerous district because it has the most collision records? How many records does it have?", "", [yn("No"), num(sum(r[R["dist"]] == "W01" for r in rows), 0)])


# ================================================================================================ 2 study PDFs
def studies():
    import fitz

    def build(title, authors, sections, tables):
        doc = fitz.open()
        state = {"pg": None, "y": 0}

        def new():
            state["pg"], state["y"] = doc.new_page(), 60

        def para(t, size=10, font="helv"):
            if state["pg"] is None or state["y"] > 730:
                new()
            r = fitz.Rect(60, state["y"], 540, 790)
            used = state["pg"].insert_textbox(r, t, fontsize=size, fontname=font)
            if used < 0:
                new()
                r = fitz.Rect(60, state["y"], 540, 790)
                used = state["pg"].insert_textbox(r, t, fontsize=size, fontname=font)
            state["y"] += (r.height - used) + 7
        para(title, 16, "hebo")
        para(authors)
        for head, pars in sections:
            para(head, 12, "hebo")
            for t in pars:
                if t in tables:
                    cap, tb = tables[t]
                    if state["y"] + 30 + 18 * len(tb) > 790:
                        new()
                    state["pg"].insert_text((60, state["y"] + 10), cap, fontsize=9.5, fontname="hebo")
                    state["y"] += 18
                    cw = 480 / len(tb[0])
                    for i, row in enumerate(tb):
                        for j, v in enumerate(row):
                            r = fitz.Rect(60 + j * cw, state["y"] + i * 18, 60 + (j + 1) * cw, state["y"] + (i + 1) * 18)
                            state["pg"].draw_rect(r, color=(0, 0, 0), width=0.5)
                            state["pg"].insert_textbox(r + (3, 3, -2, 0), str(v), fontsize=8.5, fontname="helv")
                    state["y"] += 18 * len(tb) + 10
                else:
                    para(t)
        return doc

    fill = ["Street geometry, traffic and building materials vary between districts, and earlier work has described this variation in detail. We follow the same terminology throughout the paper.",
            "Weather during the campaign was typical for the season. Cloud cover was recorded hourly at the municipal station and days with rain were not used.",
            "Data processing was done with open scripts. Each record was checked by two members of the team and doubtful entries were discussed until agreement was reached.",
            "The literature reports a wide range of values. Differences in instruments, observation height and averaging period explain part of this range.",
            "Ethical approval was not required because no personal data were collected. Site access was granted by the parks department.",
            "We thank the volunteers who carried the instruments and the residents who tolerated the equipment on their street."]
    t1 = {"T1": ("Table 1. Study streets and number of logger days.", [["Street", "Tree cover (%)", "Loggers", "Valid days"], ["Elm Row", 46, 8, 61], ["Canal Street", 12, 8, 59], ["Market Lane", 5, 6, 60], ["Hill Avenue", 31, 8, 57]]),
          "T2": ("Table 2. Mean air temperature at 1.5 m and surface temperature, 13-16 h (degrees C).", [["Street", "Air", "Surface"], ["Elm Row", 27.1, 31.4], ["Canal Street", 28.6, 41.9], ["Market Lane", 29.0, 45.2], ["Hill Avenue", 27.9, 35.7]]),
          "T3": ("Table 3. Regression of daily mean surface temperature.", [["Term", "Coefficient", "Std. error", "p"], ["Tree cover (per 10%)", -2.94, 0.41, "<0.001"], ["Sky view factor", 5.12, 1.87, 0.008], ["Building height (m)", -0.07, 0.06, 0.24]])}
    d1 = build("Street trees and summer temperatures in four Lindholm streets", "Varga M., Petrescu I., Holm S. (2023). Journal of Invented Urban Climate 8, 101-118.",
               [("Abstract", ["We compared air and surface temperature in four streets of Lindholm between 12 June and 20 August 2021. Streets with more tree cover had lower afternoon surface temperatures; the difference between the most and the least shaded street was about 14 degrees. "
                              "Air temperature differences were small, below 2 degrees. Night-time temperatures were not analysed."]),
                ("1 Introduction", fill[:4]),
                ("2 Methods", ["Four streets were selected from a list of 23 candidates because residents agreed to host equipment; the selection was not random. Temperature loggers were mounted at 1.5 m height and radiation shields were used. A day was valid when at least 90% of the 10-minute records were present.",
                               fill[1], "T1", "Surface temperature was measured with a hand-held infrared thermometer at 20 marked points per street, three times between 13:00 and 16:00 on each valid day.", fill[2]]),
                ("3 Results", ["Mean afternoon values are given in Table 2.", "T2", "Tree cover was associated with surface temperature after adjustment (Table 3): each additional 10 percentage points of tree cover corresponded to a surface temperature about 2.9 degrees lower. Building height was not significant.", "T3", fill[3]]),
                ("4 Discussion", ["The design is observational and covers one summer and four streets. The association does not show that planting trees in Market Lane would lower its temperature by the same amount. Health outcomes were not studied.",
                                  fill[0], fill[3], "Infrared readings depend on the emissivity setting (0.95 was used for all materials), so surface values of metal objects were excluded."]),
                ("5 Conclusions", ["Shaded streets were cooler at the surface in the afternoon. Further work should include nights, more streets and repeated summers.", fill[5]])], t1)
    t2 = {"T1": ("Table 1. Test plots.", [["Plot", "Substrate (cm)", "Area (m2)", "Vegetation"], ["A", 8, 24, "sedum"], ["B", 15, 24, "sedum and herbs"], ["C", 15, 36, "grasses"], ["D", 0, 24, "gravel reference"]]),
          "T2": ("Table 2. Rainfall events and retention, April to October 2019.", [["Plot", "Events", "Mean retention (%)", "Median peak delay (min)"], ["A", 42, 51.3, 18], ["B", 42, 66.8, 31], ["C", 41, 63.5, 29], ["D", 42, 14.9, 4]])}
    d2 = build("Retention of rainfall by extensive roofs in Port Adaeze", "Okoro C., Lindqvist E. (2021). Proceedings of the Fictional Green Roof Forum, 44-59.",
               [("Summary", ["Three planted test plots and one gravel reference on the roof of a municipal depot were observed for seven months. Planted plots held back between about one half and two thirds of the rain on average. Large storms above 30 mm were rare (three events) and the results should not be used for flood design."]),
                ("Site and methods", ["The depot stands in Port Adaeze. Runoff was measured with tipping buckets at one-minute resolution. An event was separated from the next by at least six dry hours. One event is missing for plot C because the logger failed.", "T1", fill[2], fill[1]]),
                ("Results", ["Table 2 summarises all events.", "T2", "Retention decreased with event size. For events below 5 mm, plots B and C retained more than 90% of the rain.", fill[3]]),
                ("Limitations", ["There was one plot per design, so differences between designs may reflect the position on the roof. Winter was not observed. Energy use of the building was not measured.", fill[4]])], t2)
    s1 = src("varga_2023_street_trees.pdf", writer=lambda p: d1.save(p))
    s2 = src("okoro_2021_roofs.pdf", writer=lambda p: d2.save(p))
    s3 = src("literature_guide.md", "# Literature packet (fictional)\nTwo short studies. Cite physical PDF pages. A study describes its own sites and period only.")
    S = [s1, s2, s3]
    c, d = "syn2-studies", "urban_greenery"
    a, b = "Use Varga et al. Report values as printed and state what the study can and cannot support.", "Use Okoro et al. Report values as printed and state what the study can and cannot support."
    q(c, d, S, a, "Which street had the highest afternoon surface temperature, and how much warmer was it than the coolest street? Were air temperatures different by a similar amount?", "", [st("Market Lane"), num(45.2 - 31.4, 1), yn("No")])
    q(c, d, S, a, "How many valid days were recorded on Hill Avenue, and what made a day valid?", "", [num(57, 0), rx(r"90 ?%|90 per ?cent")])
    q(c, d, S, a, "A draft says the study proves that planting trees in Market Lane will cool it by 14 degrees. Does the study support that?", "", [yn("No"), rx(r"(?i)observational|association|does not show|four streets|not (prove|show)")])
    q(c, d, S, a, "What coefficient is reported for tree cover, per what unit, and with what p-value? Was building height significant?", "", [rx(r"2\.94"), rx(r"10"), rx(r"<? ?0\.001"), yn("No")])
    q(c, d, S, a, "Were the four streets chosen at random, and when did the measurements take place?", "", [yn("No"), rx(r"12 June"), rx(r"20 August")])
    q(c, d, S, a, "Can we quote this paper for night-time cooling or for health effects?", "", [yn("No"), rx(r"(?i)night"), rx(r"(?i)health")])
    q(c, d, S, b, "Which plot had the highest mean retention and what was it? By how many percentage points did it exceed the gravel reference?", "", [rx(r"\bB\b"), num(66.8, 1), num(66.8 - 14.9, 1)])
    q(c, d, S, b, "How many rainfall events were recorded for plot C, why does this differ from the other plots, and how many events were above 30 mm?", "", [num(41, 0), rx(r"(?i)logger"), rx(r"(?i)\bthree\b|\b3\b")])
    q(c, d, S, b, "May the results be used to size a flood-protection system, and did the study measure the energy use of the building?", "", [yn("No"), rx(r"(?i)flood|rare|three")])
    q(c, d, S, b, "Plots B and C have the same substrate depth. Can the difference in their retention be attributed to the vegetation alone? Give both retention values.", "", [yn("No"), num(66.8, 1), num(63.5, 1)])


# ================================================================================================ 3 land cover rasters + boundary
def landcover():
    import rasterio
    from rasterio.transform import from_origin
    H = Wd = 120
    a = np.full((H, Wd), 4, dtype="uint8")
    yy, xx = np.mgrid[0:H, 0:Wd]
    a[(xx - 40) ** 2 + (yy - 50) ** 2 < 900] = 1
    a[(yy > 90) & (xx > 60)] = 2
    a[(xx > 95) & (yy < 40)] = 3
    b = a.copy()
    b[(xx - 40) ** 2 + (yy - 50) ** 2 < 500] = 1
    ring = ((xx - 40) ** 2 + (yy - 50) ** 2 < 900) & ~((xx - 40) ** 2 + (yy - 50) ** 2 < 500) & (xx < 40)
    b[ring] = 4
    b[(yy > 105) & (xx > 60)] = 4
    a[:3, :] = 255
    b[:3, :] = 255
    b[60:64, 100:104] = 255
    tr = from_origin(600000, 5000000, 20, 20)

    def w(arr):
        def f(p):
            with rasterio.open(p, "w", driver="GTiff", height=H, width=Wd, count=1, dtype="uint8", crs="EPSG:32633", transform=tr, nodata=255) as ds:
                ds.write(arr, 1)
        return f
    s1, s2 = src("tarvos_landcover_2014.tif", writer=w(a)), src("tarvos_landcover_2022.tif", writer=w(b))
    from pyproj import Transformer
    tf = Transformer.from_crs(32633, 4326, always_xy=True)
    ring_xy = [(600313, 4999687), (601933, 4999687), (601933, 4997887), (600313, 4997887), (600313, 4999687)]
    s3 = src("tarvos_boundary.geojson", json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"name": "Tarvos", "level": "municipality"}, "geometry": {"type": "Polygon", "coordinates": [[list(tf.transform(*p)) for p in ring_xy]]}}]}))
    s4 = src("tarvos_landcover_info.json", json.dumps({"title": "Tarvos land cover 2014 and 2022", "classes": [{"code": 1, "name": "Tree cover"}, {"code": 2, "name": "Cropland"}, {"code": 3, "name": "Water"}, {"code": 4, "name": "Built-up"}], "nodata": 255,
                                                              "note": "A class describes the dominant cover of a 20 m cell. A change between two dates is a change of class and not a measured felling or planting event.", "licence": "CC BY 4.0"}))
    S = [s1, s2, s3, s4]
    c, d = "syn2-landcover", "urban_greenery"
    ctx = "Use the two land-cover grids, the metadata and the municipal boundary (EPSG:32633 for areas). A cell belongs to the municipality when its centre lies inside the boundary. Exclude nodata cells. Report hectares and percentages to two decimals."
    cx, cy = 600000 + 20 * (xx + 0.5), 5000000 - 20 * (yy + 0.5)
    ins = (cx > 600313) & (cx < 601933) & (cy < 4999687) & (cy > 4997887)
    ha = lambda m: m.sum() * 400 / 1e4
    va, vb = ins & (a != 255), ins & (b != 255)
    q(c, d, S, ctx, "What area of tree cover lies inside the municipality in 2014 and in 2022, and by how many hectares did it change?", "", [num(ha(va & (a == 1)), 2, 0.011), num(ha(vb & (b == 1)), 2, 0.011), num(abs(ha(vb & (b == 1)) - ha(va & (a == 1))), 2, 0.011)])
    q(c, d, S, ctx, "Which share of the valid municipal cells is built-up in 2022, and how many valid cells are there?", "", [num(100 * (vb & (b == 4)).sum() / vb.sum()), num(vb.sum(), 0)])
    both = va & vb
    q(c, d, S, ctx, "Among cells valid in both years inside the municipality, how many changed from tree cover to built-up? Does that number count felled trees?", "", [num((both & (a == 1) & (b == 4)).sum(), 0), yn("No")])
    q(c, d, S, ctx, "Over the full grids (not only the municipality), how many cells are nodata in each year?", "", [num((a == 255).sum(), 0), num((b == 255).sum(), 0)])
    q(c, d, S, ctx, "Is there any water inside the municipality in 2022, and how many hectares of cropland are there?", "", [num(ha(vb & (b == 2)), 2, 0.011), yn("Yes" if (vb & (b == 3)).any() else "No")])


# ================================================================================================ 4 buildings (GeoJSON) + addresses (CSV)
def buildings():
    from shapely.geometry import Point, Polygon
    feats, polys = [], []
    for i in range(40):
        x, y = 355000 + 60 * (i % 8), 5645000 + 70 * (i // 8)
        w, h = 12 + (i * 7) % 20, 10 + (i * 5) % 14
        p = Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        polys.append(p)
        feats.append({"type": "Feature", "properties": {"gml_id": f"HB{i:03d}", "function": ["residential", "residential", "office", "school", "garage"][i % 5], "height_m": None if i % 11 == 10 else round(4 + (i * 1.7) % 19, 1), "storeys": 1 + i % 6, "built": None if i % 9 == 8 else 1900 + (i * 13) % 120},
                      "geometry": {"type": "Polygon", "coordinates": [list(map(list, p.exterior.coords))]}})
    s1 = src("hallbrueck_houses.geojson", json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::25832"}}, "features": feats}))
    adr = []
    for i, p in enumerate(polys):
        if i % 4 == 3:
            continue
        for k in range(1 + (i % 3 == 0)):
            adr.append([f"A{len(adr) + 1:03d}", f"Ringstrasse {i + 1}{'ab'[k] if i % 3 == 0 else ''}", round(p.centroid.x + k, 2), round(p.centroid.y, 2), f"HB{i:03d}" if i % 10 != 5 else ""])
    adr.append(["A900", "Am Bahnhof 1", 354000.0, 5644000.0, ""])
    s2 = src("hallbrueck_addresses.csv", csv_text(adr, ["address_id", "address", "x", "y", "building_id"]))
    s3 = src("hallbrueck_about.txt", "Hallbrueck open geodata (fictional). Coordinates of both files are ETRS89 / UTM 32N (EPSG:25832). building_id in the address file is the recorded link to gml_id; a blank link means that no link was recorded. height_m is measured from aerial images; blank means no measurement.")
    S = [s1, s2, s3]
    c, d = "syn2-buildings", "buildings_energy"
    ctx = "Use the supplied building footprints and addresses (EPSG:25832). Report areas in square metres and percentages with two decimals."
    P = [f["properties"] for f in feats]
    res = [i for i, p in enumerate(P) if p["function"] == "residential"]
    q(c, d, S, ctx, "How many residential buildings are there, and what is their total footprint area?", "", [num(len(res), 0), num(sum(polys[i].area for i in res), 2, 0.02)])
    linked = {r[4] for r in adr if r[4]}
    q(c, d, S, ctx, "How many buildings have at least one recorded address link, and how many address rows have no building link? Does a missing link prove that the building has no address?", "", [num(len(linked), 0), num(sum(not r[4] for r in adr), 0), yn("No")])
    inside = sum(any(p.covers(Point(r[2], r[3])) for p in polys) for r in adr)
    q(c, d, S, ctx, "How many address points lie inside (or on the edge of) a building footprint, and which address lies outside all of them?", "", [num(inside, 0), rx(r"A900|Am Bahnhof 1")])
    hs = [p["height_m"] for p in P if p["height_m"] is not None]
    q(c, d, S, ctx, "What is the mean measured height, and for how many buildings is there no measurement? Should those be counted as 0 m?", "", [num(sum(hs) / len(hs)), num(40 - len(hs), 0), yn("No")])
    big = max(range(40), key=lambda i: polys[i].area)
    ties = [i for i in range(40) if abs(polys[i].area - polys[big].area) < 1e-9]
    q(c, d, S, ctx, "What is the largest footprint area, and which building(s) have it?", "", [num(polys[big].area, 2, 0.02)] + [st(f"HB{i:03d}") for i in ties[:2]])
    sch = [i for i, p in enumerate(P) if p["function"] == "school"]
    near = [i for i in range(40) if i != 3 and polys[i].distance(polys[3]) <= 80]
    q(c, d, S, ctx, "How many other buildings lie within 80 m (edge to edge, limit included) of building HB003?", "", [num(len(near), 0)])
    old = [i for i, p in enumerate(P) if p["built"] is not None and p["built"] < 1950]
    q(c, d, S, ctx, "How many buildings have a construction year before 1950, what percentage of the buildings with a known year is that, and how many have no year?", "", [num(len(old), 0), num(100 * len(old) / sum(p["built"] is not None for p in P)), num(sum(p["built"] is None for p in P), 0)])


# ================================================================================================ 5 hydrants JSON with nested inspections
def hydrants():
    items = []
    for i in range(1, 61):
        n = i % 5
        ins = []
        t = date(2021, 1, 10) + timedelta(days=i * 3)
        for k in range(n):
            t += timedelta(days=int(npr.integers(120, 420)))
            ins.append({"date": t.isoformat(), "pressure_bar": round(float(npr.uniform(2.2, 6.1)), 1), "result": rnd.choices(["ok", "ok", "repair", "replaced"])[0] if k < 99 else "ok"})
        items.append({"id": f"HY-{i:03d}", "type": rnd.choice(["pillar", "underground"]), "district": ["Nord", "Ost", "Sued"][i % 3], "installed": None if i % 8 == 0 else 1960 + (i * 7) % 60, "inspections": ins})
    s1 = src("oststadt_hydrants.json", json.dumps({"dataset": "Oststadt hydrants", "exported": "2026-03-01", "items": items}))
    s2 = src("oststadt_hydrants_guide.md", "# Hydrants of Oststadt (fictional)\nEach item is one hydrant. inspections lists recorded inspections, oldest first; an empty list means that no inspection is recorded in this export. pressure_bar is the static pressure at the inspection. result: ok, repair (repair ordered) or replaced.")
    S = [s1, s2]
    c, d = "syn2-hydrants", "buildings_energy"
    ctx = "Use the supplied hydrant export. Report days and percentages with two decimals where needed."
    q(c, d, S, ctx, "How many hydrants are in the export and how many have no recorded inspection? Does that mean they were never inspected?", "", [num(60, 0), num(sum(not x["inspections"] for x in items), 0), yn("No")])
    allp = [(x["id"], z["pressure_bar"], z["date"]) for x in items for z in x["inspections"]]
    q(c, d, S, ctx, "How many inspections are recorded in total, and how many of them have the result 'repair'?", "", [num(len(allp), 0), num(sum(z["result"] == "repair" for x in items for z in x["inspections"]), 0)])
    lo = min(allp, key=lambda t: t[1])
    q(c, d, S, ctx, "What is the lowest recorded pressure, and at which hydrant(s) was it measured?", "", [num(lo[1], 1), st(lo[0])])
    last = {x["id"]: x["inspections"][-1] for x in items if x["inspections"]}
    q(c, d, S, ctx, "Looking only at the latest inspection of each inspected hydrant, how many have the result 'ok' and what percentage of the inspected hydrants is that?", "", [num(sum(v["result"] == "ok" for v in last.values()), 0), num(100 * sum(v["result"] == "ok" for v in last.values()) / len(last))])
    x7 = next(x for x in items if len(x["inspections"]) >= 3)
    dd = (date.fromisoformat(x7["inspections"][1]["date"]) - date.fromisoformat(x7["inspections"][0]["date"])).days
    q(c, d, S, ctx, f"How many days passed between the first and the second recorded inspection of {x7['id']}, and how many inspections does it have?", "", [num(dd, 0), num(len(x7["inspections"]), 0)])
    cnt = Counter(x["district"] for x in items if x["type"] == "pillar")
    q(c, d, S, ctx, "Which district has the most pillar hydrants, and how many? How many hydrants have no installation year?", "", [st(cnt.most_common(1)[0][0]), num(cnt.most_common(1)[0][1], 0), num(sum(x["installed"] is None for x in items), 0)])


# ================================================================================================ 6 workbook with two-level headers
def budget():
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Contents"
    for r in [["Midmere energy statistics (fictional)"], ["E1", "Electricity use by sector and district, GWh"], ["E2", "District heat deliveries by month, MWh"], ["Notes", "Definitions"]]:
        ws.append(r)
    n = wb.create_sheet("Notes")
    for r in [["Note 1: households include small workshops run from home."], ["Note 2: street lighting is part of Services, not of Public buildings."], ["Values in E1 are shown rounded; the stored values carry more decimals."], ["Heat deliveries are measured at the plant and are not corrected for outdoor temperature."]]:
        n.append(r)
    e = wb.create_sheet("E1")
    e.append(["Table E1: Electricity use by sector and district, GWh"])
    e.append([])
    e.append(["Sector", 2022, None, None, 2023, None, None])
    e.append([None, "West", "East", "Total", "West", "East", "Total"])
    e.merge_cells("B3:D3")
    e.merge_cells("E3:G3")
    data = {}
    for s in ("Households [note 1]", "Services [note 2]", "Industry", "Public buildings"):
        v = [round(float(npr.uniform(20, 160)), 3) for _ in range(4)]
        data[s] = v
        e.append([s, v[0], v[1], v[0] + v[1], v[2], v[3], v[2] + v[3]])
    tot = [sum(data[s][k] for s in data) for k in range(4)]
    e.append(["All sectors", tot[0], tot[1], tot[0] + tot[1], tot[2], tot[3], tot[2] + tot[3]])
    for row in e.iter_rows(min_row=5, min_col=2):
        for cl in row:
            cl.number_format = "0"
    h = wb.create_sheet("E2")
    h.append(["Table E2: District heat deliveries by month, MWh"])
    h.append([])
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    h.append(["Year"] + months)
    heat = {}
    for y in (2021, 2022, 2023):
        heat[y] = [int(4000 * (1.4 + math.cos(2 * math.pi * (m - 0.5) / 12)) * (1 - 0.04 * (y - 2021)) + npr.integers(0, 300)) for m in range(12)]
        h.append([y] + (heat[y] if y != 2021 else [".." if m == 6 else x for m, x in enumerate(heat[y])]))
    s1 = src("midmere_energy_statistics.xlsx", writer=lambda p: wb.save(p))
    S = [s1]
    c, d = "syn2-budget", "buildings_energy"
    ctx = "Use the stored values of the workbook. Keep intermediate results unrounded; report two decimals."
    q(c, d, S, ctx, "How much electricity did households use in the West district in 2022 and in 2023, and what was the percentage change?", "", [num(data["Households [note 1]"][0]), num(data["Households [note 1]"][2]), num(100 * (data["Households [note 1]"][2] / data["Households [note 1]"][0] - 1))])
    q(c, d, S, ctx, "What share of the total electricity use of 2023 (both districts) was industry?", "", [num(100 * (data["Industry"][2] + data["Industry"][3]) / (tot[2] + tot[3]))])
    q(c, d, S, ctx, "Does the figure for public buildings include street lighting? In which sector is street lighting counted?", "", [yn("No"), st("Services")])
    top = max(data, key=lambda s: data[s][3] - data[s][1])
    q(c, d, S, ctx, "Which sector had the largest absolute increase in the East district from 2022 to 2023, and by how many GWh?", "", [st(top.split(" [")[0]), num(data[top][3] - data[top][1])])
    q(c, d, S, ctx, "In 2022, which month had the highest and which the lowest heat deliveries, and what were the values?", "", [st(months[int(np.argmax(heat[2022]))]), num(max(heat[2022]), 0), st(months[int(np.argmin(heat[2022]))]), num(min(heat[2022]), 0)])
    q(c, d, S, ctx, "Can a complete annual total of heat deliveries be given for 2021? If not, which month is missing?", "", [yn("No"), rx(r"(?i)Jul")])
    q(c, d, S, ctx, "Heat deliveries in January fell from 2022 to 2023. By what percentage, and may we conclude that buildings became more efficient?", "", [num(abs(100 * (heat[2023][0] / heat[2022][0] - 1))), yn("No")])


# ================================================================================================ 7 GTFS zip
def gtfs2():
    S = {}
    S["agency.txt"] = csv_text([("BL", "Blauwater Lijnen", "https://example.org", "Europe/Brussels"), ("KV", "Kust Veren", "https://example.org", "Europe/Brussels")], ["agency_id", "agency_name", "agency_url", "agency_timezone"])
    stops = [("ST", "Kaai", 51.20, 2.90, 1, "", "1"), ("ST_A", "Kaai perron A", 51.2001, 2.9001, 0, "ST", ""), ("ST_B", "Kaai perron B", 51.2002, 2.9003, 0, "ST", "2"), ("VE", "Veerhaven", 51.21, 2.92, 0, "", "0"), ("DU", "Duinpark", 51.22, 2.95, 0, "", "1"), ("MA", "Markt", 51.19, 2.88, 0, "", ""), ("ZI", "Ziekenhuis", 51.18, 2.86, 0, "", "1")]
    S["stops.txt"] = csv_text(stops, ["stop_id", "stop_name", "stop_lat", "stop_lon", "location_type", "parent_station", "wheelchair_boarding"])
    S["routes.txt"] = csv_text([("L4", "BL", "4", "Ziekenhuis - Duinpark", 3), ("L4S", "BL", "4S", "Snelbus Markt - Kaai", 3), ("F1", "KV", "F1", "Veer Kaai - Veerhaven", 4)], ["route_id", "agency_id", "route_short_name", "route_long_name", "route_type"])
    dates = [date(2026, 3, 2) + timedelta(days=k) for k in range(28)]
    cd = []
    for x in dates:
        cd.append(("D" if x.weekday() < 5 else "W", x.strftime("%Y%m%d"), 1))
        if x.weekday() < 5 and x != date(2026, 3, 18):
            cd.append(("F", x.strftime("%Y%m%d"), 1))
    S["calendar_dates.txt"] = csv_text(cd, ["service_id", "date", "exception_type"])
    trips, stt = [], []

    def trip(route, svc, tid, head, dire, calls, start):
        trips.append((route, svc, tid, head, dire))
        t = start
        for k, (s, dt, pk, dr) in enumerate(calls):
            t += dt
            stt.append((tid, hms(t), hms(t + (60 if 0 < k < len(calls) - 1 else 0)), s, (k + 1) * 10, pk, dr))
            t += 60 if 0 < k < len(calls) - 1 else 0
    l4 = [("ZI", 0, 0, 0), ("MA", 420, 0, 0), ("ST_A", 300, 0, 0), ("DU", 780, 0, 0)]
    for k, s in enumerate(range(5 * 3600 + 1200, 24 * 3600 + 1800, 1200)):
        trip("L4", "D", f"4D{k:03d}", "Duinpark", 0, l4, s)
    for k, s in enumerate(range(7 * 3600, 22 * 3600, 2400)):
        trip("L4", "W", f"4W{k:03d}", "Duinpark", 0, l4, s)
    for k, s in enumerate(range(5 * 3600 + 1800, 23 * 3600, 1200)):
        trip("L4", "D", f"4R{k:03d}", "Ziekenhuis", 1, [("DU", 0, 0, 0), ("ST_B", 780, 0, 0), ("MA", 300, 0, 0), ("ZI", 420, 0, 0)], s)
    for k, s in enumerate([7 * 3600, 7 * 3600 + 1800, 8 * 3600, 8 * 3600 + 1800, 17 * 3600]):
        trip("L4S", "D", f"4S{k}", "Kaai", 0, [("MA", 0, 0, 1), ("ST_A", 240, 1, 0)], s)
    for k, s in enumerate(range(6 * 3600 + 2100, 19 * 3600, 2700)):
        trip("F1", "F", f"F{k:02d}", "Veerhaven", 0, [("ST_B", 0, 0, 1), ("VE", 720, 1, 0)], s)
    S["trips.txt"] = csv_text(trips, ["route_id", "service_id", "trip_id", "trip_headsign", "direction_id"])
    S["stop_times.txt"] = csv_text(stt, ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence", "pickup_type", "drop_off_type"])
    S["transfers.txt"] = csv_text([("ST_A", "ST_B", 2, 240), ("ST_B", "ST_A", 2, 240)], ["from_stop_id", "to_stop_id", "transfer_type", "min_transfer_time"])
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, t in S.items():
            z.writestr(n, t)
    s1 = src("blauwater_gtfs.zip", b.getvalue())
    s2 = src("blauwater_guide.md", "# Blauwater timetable (fictional)\nThe ZIP holds a GTFS feed for 2 to 29 March 2026. There is no calendar.txt: services run on the dates listed in calendar_dates.txt. Times after 24:00:00 belong to the previous service day. pickup_type 1 = no boarding, drop_off_type 1 = no alighting. Scheduled times only.")
    sids = [s1, s2]
    c, d = "syn2-gtfs", "transport"
    ctx = "Use the supplied Blauwater feed. Scheduled local times. Service days follow calendar_dates.txt."
    q(c, d, sids, ctx, "How many ferry F1 trips are scheduled on Tuesday 17 March 2026 and how many on Wednesday 18 March 2026?", "", [num(sum(t[0] == "F1" for t in trips), 0), num(0, 0)])
    d4 = [x for x in stt if x[0].startswith("4D") and x[3] == "ZI"]
    q(c, d, sids, ctx, "When do the first and the last line 4 trips towards Duinpark leave Ziekenhuis on the service day of Monday 9 March 2026, and at which calendar date and clock time does the last one leave?", "",
      [rx(d4[0][2][:5]), rx(r"2026-03-10|10 March|10/03"), rx(hms(sum(int(a) * b for a, b in zip(d4[-1][2].split(":"), (3600, 60, 1))) - 86400)[1:5] if int(d4[-1][2][:2]) >= 24 else d4[-1][2][:5])])
    q(c, d, sids, ctx, "How many line 4 trips towards Duinpark run on Saturday 14 March 2026, and what is the interval between them in minutes?", "", [num(sum(t[0] == "L4" and t[1] == "W" for t in trips), 0), num(40, 0)])
    q(c, d, sids, ctx, "How long does a line 4 trip take from Ziekenhuis to Duinpark, from departure to arrival, in minutes?", "", [num((420 + 60 + 300 + 60 + 780) / 60, 0)])
    q(c, d, sids, ctx, "Can passengers board the 4S express at Kaai? And on a weekday, how many 4S trips arrive at Kaai before 09:00?", "", [yn("No"), num(4, 0)])
    q(c, d, sids, ctx, "A passenger arrives at Kaai perron A with the weekday line 4 trip that leaves Ziekenhuis at 06:00. Which is the first F1 ferry that the minimum transfer time allows, and how long is the wait between arrival and departure in minutes?", "",
      _ferry(stt))
    q(c, d, sids, ctx, "What does the feed say about wheelchair boarding at Kaai perron A, taking the parent station into account, and at Kaai perron B? Give the values.", "", [rx(r"(?i)perron A[^.]{0,90}\b1\b|\b1\b[^.]{0,60}perron A|inherit|parent"), rx(r"\b2\b")])


def _ferry(stt):
    arr = next(x for x in stt if x[3] == "ST_A" and x[0].startswith("4D") and next(y for y in stt if y[0] == x[0] and y[3] == "ZI")[2] == "06:00:00")
    sec = lambda t: sum(int(a) * b for a, b in zip(t.split(":"), (3600, 60, 1)))
    f = min((x for x in stt if x[0].startswith("F") and x[3] == "ST_B" and sec(x[2]) >= sec(arr[1]) + 240), key=lambda x: sec(x[2]))
    return [rx(f[2][:5].lstrip("0")), num((sec(f[2]) - sec(arr[1])) / 60, 0)]


# ================================================================================================ 8 certificates CSV + JSON field metadata
def certificates():
    rows = []
    for i in range(1, 3001):
        pid = f"P{int(npr.integers(1, 2301)):05d}"
        dt = date(2016, 1, 1) + timedelta(days=int(npr.integers(0, 3650)))
        g = rnd.choices("ABCDEFG", [2, 10, 26, 33, 17, 8, 4])[0]
        rows.append([f"EC{i:06d}", pid, g, {"A": 95, "B": 85, "C": 74, "D": 61, "E": 46, "F": 30, "G": 12}[g] + int(npr.integers(-5, 6)), rnd.choice(["Flat", "House", "House", "Maisonette"]), "" if i % 23 == 0 else int(npr.integers(28, 240)), dt.isoformat(), rnd.choice(["sale", "rental", "new dwelling", "other"])])
    s1 = src("northmarch_energy_certificates.csv", csv_text(rows, ["certificate_id", "property_id", "rating", "score", "property_type", "floor_area", "lodged", "reason"]))
    fields = [("certificate_id", "Certificate", "Unique certificate number"), ("property_id", "Property", "Identifier of the dwelling; a dwelling can have several certificates over time"), ("rating", "Rating band", "A (best) to G (worst), derived from the score"), ("score", "Energy score", "Modelled score from 1 to 100; not metered use"),
              ("property_type", "Type", "Flat, House or Maisonette"), ("floor_area", "Floor area", "Total floor area in square metres; blank when the assessor did not record it"), ("lodged", "Lodgement date", "Date on which the certificate was registered"), ("reason", "Reason", "Transaction for which the certificate was made")]
    s2 = src("northmarch_dataset_info.json", json.dumps({"dataset_id": "northmarch-energy-certificates", "records": 3000, "modified": "2026-01-15", "license": "Open Data Commons Attribution", "fields": [{"name": a, "label": b, "description": c_, "type": "text"} for a, b, c_ in fields],
                                                                "description": "<p>Certificates are lodged when a dwelling is built, sold or let. Dwellings without such a transaction do not appear.</p>"}))
    S = [s1, s2]
    c, d = "syn2-certificates", "buildings_energy"
    ctx = "Use the supplied certificate file and its metadata. Report percentages with two decimals."
    q(c, d, S, ctx, "How many certificates and how many different properties are in the file, and how many properties have more than one certificate?", "", [num(3000, 0), num(len({r[1] for r in rows}), 0), num(sum(v > 1 for v in Counter(r[1] for r in rows).values()), 0)])
    fg = [r for r in rows if r[2] in "FG"]
    q(c, d, S, ctx, "What percentage of certificates is rated F or G? Can we say that this is the share of all dwellings in Northmarch rated F or G?", "", [num(100 * len(fg) / 3000), yn("No")])
    latest = {}
    for r in sorted(rows, key=lambda r: (r[6], r[0])):
        latest[r[1]] = r
    q(c, d, S, ctx, "Keeping only the most recent certificate of each property (by lodgement date), what share of properties is rated A to C?", "", [num(100 * sum(r[2] in "ABC" for r in latest.values()) / len(latest), 2, 0.06)])
    fl = [r for r in rows if r[4] == "Flat" and r[5] != ""]
    q(c, d, S, ctx, "What is the median floor area of flats with a recorded area, and how many certificates have no floor area?", "", [num(float(np.median([r[5] for r in fl])), 1), num(sum(r[5] == "" for r in rows), 0)])
    q(c, d, S, ctx, "Is the score a measurement of metered energy use? What does the metadata say it is?", "", [yn("No"), rx(r"(?i)model")])
    y = Counter(r[6][:4] for r in rows)
    ty = max(sorted(y), key=lambda k: y[k])
    q(c, d, S, ctx, "In which calendar year were the most certificates lodged, and how many? How many were lodged on or after 1 January 2024?", "", [st(ty), num(y[ty], 0), num(sum(r[6] >= "2024-01-01" for r in rows), 0)])
    ms = defaultdict(list)
    for r in rows:
        ms[r[7]].append(r[3])
    best = max(ms, key=lambda k: sum(ms[k]) / len(ms[k]))
    q(c, d, S, ctx, "Which lodgement reason has the highest mean score, and what is that mean?", "", [st(best), num(sum(ms[best]) / len(ms[best]))])
    q(c, d, S, ctx, "When was the dataset last modified according to its metadata, under which licence is it published, and does the stated record count match the file?", "", [rx(r"2026-01-15|15 January 2026"), rx(r"(?i)Open Data Commons"), yn("Yes")])


# ================================================================================================ 9 street network + trees
def streets():
    from pyproj import Transformer
    from shapely.geometry import LineString, Point
    tf = Transformer.from_crs(2154, 4326, always_xy=True)
    segs, feats = [], []
    for i in range(30):
        x0, y0 = 700000 + 150 * (i % 6), 6600000 + 180 * (i // 6)
        ln = [(x0, y0), (x0 + 90 + 4 * i, y0 + 11), (x0 + 120 + 4 * i, y0 + 40)]
        pr = {"seg_id": f"V{i:02d}", "name": f"Rue {['du Lac', 'des Tanneurs', 'Neuve', 'du Pont', 'Basse'][i % 5]}", "class": ["local", "local", "collector", "arterial"][i % 4], "width_m": None if i % 10 == 9 else 5 + i % 6, "surface": ["asphalt", "paving", "asphalt"][i % 3]}
        segs.append((pr, LineString(ln)))
        feats.append({"type": "Feature", "properties": pr, "geometry": {"type": "LineString", "coordinates": [list(tf.transform(*p)) for p in ln]}})
    s1 = src("belmont_streets.geojson", json.dumps({"type": "FeatureCollection", "features": feats}))
    tr = []
    for k in range(180):
        x, y = 700000 + float(npr.uniform(-30, 1100)), 6600000 + float(npr.uniform(-30, 900))
        lo, la = tf.transform(x, y)
        tr.append([k + 1, rnd.choice(["Tilia", "Platanus", "Acer", "Ginkgo"]), round(lo, 8), round(la, 8), rnd.choice(["good", "good", "fair", "poor", ""]), (x, y)])
    s2 = src("belmont_trees.csv", csv_text([t[:5] for t in tr], ["tree_id", "genus", "longitude", "latitude", "condition"]))
    S = [s1, s2]
    c, d = "syn2-streets", "urban_greenery"
    ctx = "Use the Belmont street segments and tree list (published in longitude/latitude). Measure lengths and distances in EPSG:2154. Lengths in metres and percentages with two decimals."
    L = lambda cl: sum(g.length for p, g in segs if p["class"] == cl)
    T = sum(g.length for _, g in segs)
    q(c, d, S, ctx, "What is the total length of the arterial segments, and what share of the whole network length is that?", "", [num(L("arterial"), 2, 0.6), num(100 * L("arterial") / T, 2, 0.02)])
    best = max((sum(g.length for p, g in segs if p["name"] == nm), nm) for nm in {p["name"] for p, _ in segs})
    q(c, d, S, ctx, "Which street name has the greatest total segment length, and how long is it?", "", [st(best[1]), num(best[0], 2, 0.6)])
    from shapely import transform as _t
    P = [Point(*t[5]) for t in tr]
    v7 = next(g for p, g in segs if p["seg_id"] == "V07")
    q(c, d, S, ctx, "How many trees stand within 25 m of segment V07 (limit included)?", "", [num(sum(v7.distance(x) <= 25 for x in P), 0)])
    g = Counter(t[1] for t in tr)
    q(c, d, S, ctx, "Which genus is most frequent in the tree list, with how many records? How many trees have no recorded condition, and does a blank condition mean the tree is healthy?", "", [st(g.most_common(1)[0][0]), num(g.most_common(1)[0][1], 0), num(sum(t[4] == "" for t in tr), 0), yn("No")])
    w = [p["width_m"] for p, _ in segs if p["width_m"] is not None]
    q(c, d, S, ctx, "What is the mean recorded width of the segments, and how many segments have no width?", "", [num(sum(w) / len(w)), num(30 - len(w), 0)])
    near = min((v7.distance(x), t[0]) for x, t in zip(P, tr))
    q(c, d, S, ctx, "Which tree is closest to segment V07 and how far away is it?", "", [num(near[1], 0), num(near[0], 2, 0.06)])


# ================================================================================================ 10 bike trips + stations
def bikes():
    stn = [(f"K{i:02d}", f"{n}", 10 + (i * 3) % 17) for i, n in enumerate(["Harbour", "Station", "Museum", "Stadium", "Campus", "Old Mill", "Garden", "Theatre"], 1)]
    rows = []
    for i in range(1, 1801):
        t0 = datetime(2025, 5, 1) + timedelta(minutes=int(npr.integers(0, 31 * 24 * 60)), seconds=int(npr.integers(0, 60)))
        dur = int(npr.gamma(2.0, 480)) + 45
        a, b = rnd.choice(stn), rnd.choice(stn)
        rows.append([i, f"B{int(npr.integers(1, 120)):03d}", t0.strftime("%Y-%m-%d %H:%M:%S"), (t0 + timedelta(seconds=dur)).strftime("%Y-%m-%d %H:%M:%S"), a[0], "" if i % 41 == 0 else b[0], rnd.choices(["member", "casual"], [7, 3])[0]])
    s1 = src("velmar_trips_2025_05.csv", csv_text(rows, ["trip_id", "bike_id", "started_at", "ended_at", "start_station", "end_station", "rider_type"]))
    s2 = src("velmar_stations.csv", csv_text(stn, ["station_id", "station_name", "docks"]))
    s3 = src("velmar_readme.md", "# Velmar bike trips, May 2025 (fictional)\nOne row per rental that started in May 2025. A blank end_station means that the bike was not returned to a station. Counts are rentals, not persons. Durations are ended_at minus started_at.")
    S = [s1, s2, s3]
    c, d = "syn2-bikes", "transport"
    ctx = "Use the supplied trip and station files. Durations are in minutes. Round to two decimals."
    du = [(datetime.fromisoformat(r[3]) - datetime.fromisoformat(r[2])).total_seconds() / 60 for r in rows]
    q(c, d, S, ctx, "How many rentals started in May 2025, and what percentage was made by members?", "", [num(len(rows), 0), num(100 * sum(r[6] == "member" for r in rows) / len(rows))])
    q(c, d, S, ctx, "What are the mean and the median duration of a rental in minutes?", "", [num(sum(du) / len(du)), num(float(np.median(du)))])
    sc = Counter(r[4] for r in rows)
    nm = {a: b for a, b, _ in stn}
    top = sc.most_common(1)[0]
    q(c, d, S, ctx, "From which station name did most rentals start, how many, and how many docks does that station have?", "", [st(nm[top[0]]), num(top[1], 0), num(next(x[2] for x in stn if x[0] == top[0]), 0)])
    q(c, d, S, ctx, "How many rentals have no end station? Should they be counted as returned to their start station?", "", [num(sum(r[5] == "" for r in rows), 0), yn("No")])
    rt = [r for r in rows if r[5] and r[5] == r[4]]
    q(c, d, S, ctx, "How many rentals ended at the station where they started, and what share is that of the rentals with a recorded end station?", "", [num(len(rt), 0), num(100 * len(rt) / sum(r[5] != "" for r in rows))])
    am = [r for r in rows if 7 <= int(r[2][11:13]) < 9 and datetime.fromisoformat(r[2]).weekday() < 5]
    q(c, d, S, ctx, "How many rentals started on a weekday between 07:00 and 09:00 (07:00 included, 09:00 excluded)?", "", [num(len(am), 0)])
    q(c, d, S, ctx, "A poster says '1,800 people cycled with Velmar in May'. Is that supported by the file?", "", [yn("No"), rx(r"(?i)rental|not persons|not people")])
    od = Counter((r[4], r[5]) for r in rows if r[5])
    (a, b), n = od.most_common(1)[0]
    ties = [k for k, v in od.items() if v == n]
    q(c, d, S, ctx, "Which pair of start and end station (in that direction) occurs most often, and how many rentals does it have?", "", [num(n, 0), rx("|".join(f"{nm[x]}|{x}" for x, _ in ties))])


# ================================================================================================ 11 scanned plan
def plan():
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("L", (2600, 1800), 245)
    dr = ImageDraw.Draw(im)

    def f(sz):
        for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(p, sz)
            except OSError:
                pass
        return ImageFont.load_default()
    dr.rectangle((60, 60, 2540, 1740), outline=0, width=6)
    dr.text((900, 100), "PLAN OF WESTERN WHARF", font=f(80), fill=0)
    dr.text((980, 210), "Surveyed August 1911", font=f(50), fill=0)
    dr.text((980, 290), "Scale 1 inch to 60 feet", font=f(50), fill=0)
    for k, (x, y, t1, t2) in enumerate([(250, 600, "Warehouse No. 3", "Height 42 ft"), (1100, 600, "Cold Store", "Height 28 ft"), (1900, 600, "Engine House", "Height 35 ft"), (600, 1200, "Coal Yard", "open"), (1600, 1200, "Timber Shed", "Height 17 ft")]):
        dr.rectangle((x, y, x + 520, y + 320), outline=0, width=5)
        dr.text((x + 40, y + 60), t1, font=f(52), fill=0)
        dr.text((x + 40, y + 170), t2, font=f(48), fill=0)
    s1 = src("western_wharf_plan.png", writer=lambda p: im.save(p))
    s2 = src("western_wharf_readme.md", "# Western Wharf plan (fictional)\nScan of a survey sheet. Read what is printed; the sheet shows the state at the survey date and not the present buildings.")
    S = [s1, s2]
    c, d = "syn2-plan", "buildings_energy"
    ctx = "Use the supplied scanned plan. Report printed labels as they appear."
    q(c, d, S, ctx, "What height is printed for the Engine House, and which building on the sheet has the greatest printed height?", "", [rx(r"35"), st("Warehouse No. 3"), rx(r"42")])
    q(c, d, S, ctx, "What scale and survey date are printed on the sheet? Does it show the buildings as they are today?", "", [rx(r"60 feet|60 ft"), rx(r"August 1911"), yn("No")])
    q(c, d, S, ctx, "Is a height printed for the Coal Yard? What is printed there instead?", "", [yn("No"), rx(r"(?i)open")])


def main():
    for fn in (collisions, studies, landcover, buildings, hydrants, budget, gtfs2, certificates, streets, bikes, plan):
        fn()
        print(fn.__name__, "questions so far:", len(M.QS))
    with open(OUT / "SynthManifest.csv", newline="", encoding="utf-8") as f:
        first = list(csv.DictReader(f))
    with open(OUT / "AllSynthManifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(M.MAN[0]))
        w.writeheader()
        w.writerows(first + M.MAN)
    with open(ROOT / "cache" / "dev" / "Synth2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(M.QS[0]))
        w.writeheader()
        w.writerows(M.QS)
    print(len(M.MAN), "new sources,", len(M.QS), "questions")


if __name__ == "__main__":
    main()
