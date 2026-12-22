"""Fourth synthetic suite (held out: written after the pipeline changes of 4 Dec, not used to develop them). Fictional packets in common
open-data shapes: a data-portal JSON with an hourly CSV, an HTML report with a table and claims, a workbook with two header rows and a
notes sheet, a property graph of a water network, and a continuous raster with neighbourhood polygons in another CRS.
No challenge source is read here.

Writes files to cache/dev/synth/, extends cache/dev/synth/AllSynthManifest.csv and writes cache/dev/Synth4.csv.
Usage: python tests/make_synth4.py   (after make_synth.py, make_synth2.py and make_synth3.py)
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_synth as M  # noqa: E402
from make_synth import OUT, ROOT, csv_text, num, q, rx, src, st, yn  # noqa: E402

M.MAN.clear()
M.QS.clear()
rnd = random.Random(44)
npr = np.random.default_rng(44)


# ================================================================================================ 1 data portal: hourly air quality
def air():
    stations = [("VM01", "Kanaalweg", "traffic", 52.0712, 5.1013), ("VM02", "Stationsplein", "traffic", 52.0698, 5.1102),
                ("VM03", "Wilgenpark", "background", 52.0801, 5.0921), ("VM04", "Hoogland", "background", 52.0905, 5.1210),
                ("VM05", "Havenkade", "industrial", 52.0650, 5.0870)]
    no_pm10 = {"VM04"}
    t0 = datetime(2024, 1, 1, 0, 0)
    rows = []
    base_no2 = {"VM01": 38, "VM02": 41, "VM03": 19, "VM04": 15, "VM05": 27}
    base_pm = {"VM01": 31, "VM02": 29, "VM03": 21, "VM05": 36}
    for h in range(24 * 91):
        t = t0 + timedelta(hours=h)
        rush = 1.35 if t.hour in (7, 8, 16, 17, 18) and t.weekday() < 5 else 1.0
        episode = 1.9 if 40 <= (h // 24) <= 44 else 1.0          # a winter smog episode of five days
        for code, *_ in stations:
            v = base_no2[code] * rush * float(npr.uniform(0.6, 1.4))
            prov = 1 if h >= 24 * 84 and code in ("VM02", "VM03") else 0                       # last week of two stations not yet validated
            if (h + int(code[-1]) * 7) % 97 == 0 or (code == "VM03" and 24 * 45 <= h < 24 * 45 + 30):
                continue                                                                        # missing hour; VM03 had an outage of 30 hours
            rows.append([code, t.strftime("%Y-%m-%dT%H:%M:%S+01:00"), "NO2", round(v, 1), 1 - prov])
            if code not in no_pm10:
                p = base_pm[code] * episode * float(npr.uniform(0.55, 1.45))
                rows.append([code, t.strftime("%Y-%m-%dT%H:%M:%S+01:00"), "PM10", round(p, 1), 1 - prov])
    s1 = src("veldmark_luchtmeetnet_2024q1.csv", csv_text(rows, ["station_code", "tijdstip", "component", "waarde", "gevalideerd"]))
    s2 = src("veldmark_stations.json", json.dumps({"type": "station list", "stations": [{"code": c, "naam": n, "type": ty, "lat": la, "lon": lo} for c, n, ty, la, lo in stations]}, ensure_ascii=False, indent=1))
    meta = {"title": "Veldmark air quality measurements, first quarter 2024", "publisher": "Veldmark environmental service (fictional)", "licence": "CC BY 4.0",
            "update_frequency": "hourly, validated monthly", "temporal_coverage": {"from": "2024-01-01", "to": "2024-03-31"},
            "fields": [{"name": "station_code", "description": "station identifier, see veldmark_stations.json"},
                       {"name": "tijdstip", "description": "start of the measurement hour, local time"},
                       {"name": "component", "description": "NO2 or PM10"},
                       {"name": "waarde", "description": "hourly mean concentration in microgram per cubic metre"},
                       {"name": "gevalideerd", "description": "1 = validated, 0 = provisional; provisional values must not be used for assessments"}],
            "notes": "A missing hour means that no valid measurement exists. Daily means are computed from validated hours of the calendar day."}
    s3 = src("veldmark_dataset_info.json", json.dumps(meta, ensure_ascii=False, indent=1))
    S = [s1, s2, s3]
    c, d = "syn4-air", "environment"
    ctx = "Use the Veldmark air quality packet. Use validated values only unless the question says otherwise. Two decimals."
    val = [r for r in rows if r[4] == 1]
    no2 = defaultdict(list)
    for r in val:
        if r[2] == "NO2":
            no2[r[0]].append(r[3])
    names = {c_: n for c_, n, *_ in stations}
    traffic = [c_ for c_, n, ty, *_ in stations if ty == "traffic"]
    best = max(traffic, key=lambda k: sum(no2[k]) / len(no2[k]))
    q(c, d, S, ctx, "Which traffic station had the highest mean NO2 concentration in the first quarter of 2024, and what was that mean?", "",
      [st(names[best]), num(sum(no2[best]) / len(no2[best]))])
    daily = defaultdict(list)
    for r in val:
        if r[2] == "PM10" and r[0] == "VM05":
            daily[r[1][:10]].append(r[3])
    over = sum(1 for k, v in daily.items() if sum(v) / len(v) > 50)
    q(c, d, S, ctx, "On how many days was the daily mean PM10 concentration at Havenkade above 50 micrograms per cubic metre?", "", [num(over, 0)])
    bg = [c_ for c_, n, ty, *_ in stations if ty == "background"]
    alln = [r for r in rows if r[2] == "NO2" and r[0] in bg]
    prov = sum(1 for r in alln if r[4] == 0)
    q(c, d, S, ctx, "What share of the NO2 hours recorded at the background stations is provisional?", "", [num(100 * prov / len(alln)), num(prov, 0)])
    q(c, d, S, ctx, "Under which licence is the dataset published, and how often is it updated?", "", [rx(r"(?i)CC[ -]?BY[ -]?4\.0"), rx(r"(?i)hourly")])
    q(c, d, S, ctx, "Did every station measure PM10 in the first quarter of 2024? If not, which one did not?", "", [yn("No"), st("Hoogland")])
    hours = Counter(r[0] for r in rows if r[2] == "NO2")
    full = 24 * 91
    worst = min(hours, key=lambda k: hours[k])
    q(c, d, S, ctx, "Which station has the most missing NO2 hours in the quarter, and how many hours are missing there?", "", [st(names[worst]), num(full - hours[worst], 0)])


# ================================================================================================ 2 HTML report with a table and claims
def report():
    pts = [("Brugpoort", 412_300, 451_900), ("Molensingel", 298_450, 305_120), ("Veerstraat", 188_210, 176_840), ("Oude Haven", 156_780, 171_030),
           ("Lindelaan", 233_900, 241_560), ("Zuidkade", 120_400, 118_220)]
    t23 = sum(a for _, a, _ in pts)
    t24 = sum(b for _, _, b in pts)
    ch = 100 * (t24 - t23) / t23
    rows = "\n".join(f"<tr><td>{n}</td><td>{a:,}</td><td>{b:,}</td></tr>" for n, a, b in pts)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Cycling monitor Brugwijk 2024</title></head><body>
<h1>Cycling monitor Brugwijk 2024 (fictional)</h1>
<p>Published by the mobility office of Brugwijk in February 2025. This report summarises the permanent cycle counters.</p>
<h2>1. Summary</h2>
<p>Cycling continued to grow: compared with 2023, cycling grew by 12% overall, with the strongest gains along the river.</p>
<h2>2. Counts per counting point</h2>
<p>Table 1 lists the number of cyclists counted per year (both directions).</p>
<table><tr><th>Counting point</th><th>2023</th><th>2024</th></tr>
{rows}
</table>
<p>The counter at Veerstraat was out of service for 9 days in March 2024 because of road works; the missing days were not estimated.
The counter at Zuidkade was replaced in June 2024. Counts at Oude Haven include the new ferry landing opened in April 2024.</p>
<h2>3. Method</h2>
<p>Counts are raw totals of inductive loop detectors. Days with a technical failure are left out and not imputed. Figures are not corrected for weather.</p>
</body></html>"""
    s1 = src("brugwijk_fietsmonitor_2024.html", html)
    S = [s1]
    c, d = "syn4-report", "transport"
    ctx = "Use the Brugwijk cycling monitor. Percentages with two decimals."
    q(c, d, S, ctx, "By what percentage did the total number of cyclists counted at all counting points change from 2023 to 2024?", "", [num(ch), num(t23, 0), num(t24, 0)])
    inc = max(pts, key=lambda p: p[2] - p[1])
    q(c, d, S, ctx, "Which counting point had the largest increase in cyclists from 2023 to 2024, and how large was the increase?", "", [st(inc[0]), num(inc[2] - inc[1], 0)])
    q(c, d, S, ctx, "The summary says that cycling grew by 12% overall. Is that consistent with Table 1?", "", [yn("No"), num(ch)])
    q(c, d, S, ctx, "Why are the 2024 counts at Veerstraat lower than they would otherwise be?", "", [rx(r"(?i)out of service|not in (?:service|operation)|failure|road ?works"), num(9, 0)])
    down = sum(1 for _, a, b in pts if b < a)
    q(c, d, S, ctx, "At how many counting points were fewer cyclists counted in 2024 than in 2023, and which are they?", "", [num(down, 0), st("Veerstraat"), st("Zuidkade")])


# ================================================================================================ 3 workbook with two header rows and a notes sheet
def completions():
    import openpyxl
    districts = ["Noordhoek", "Kerkebuurt", "Westerpolder", "Steenakker", "Rietland"]
    years = [2019, 2020, 2021, 2022, 2023, 2024]
    data = {}
    for dname in districts:
        for y in years:
            soc = int(npr.integers(20, 160))
            pri = int(npr.integers(60, 420))
            data[(dname, y)] = [soc, pri]
    hidden = data[("Rietland", 2021)][0]
    data[("Rietland", 2021)][0] = None            # confidential (still counted in the All districts row)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Cover"
    ws["A1"] = "Dwelling completions by district and tenure, 2019 to 2024 (fictional)"
    ws["A3"] = "Source: Building control register of Kleinmeer. See the Notes sheet for symbols."
    t = wb.create_sheet("Table_2")
    t["A1"] = "Table 2: Dwelling completions by district and tenure"
    t["A2"] = "Number of dwellings"
    t.cell(4, 1, "District")
    for k, y in enumerate(years):
        c0 = 2 + 3 * k
        t.cell(4, c0, f"{y}" + (" [p]" if y == 2024 else ""))
        t.merge_cells(start_row=4, start_column=c0, end_row=4, end_column=c0 + 2)
        for j, lab in enumerate(["Social", "Private", "Total"]):
            t.cell(5, c0 + j, lab)
    for i, dname in enumerate(districts):
        r = 6 + i
        t.cell(r, 1, dname)
        for k, y in enumerate(years):
            soc, pri = data[(dname, y)]
            c0 = 2 + 3 * k
            t.cell(r, c0, "[c]" if soc is None else soc)
            t.cell(r, c0 + 1, pri)
            t.cell(r, c0 + 2, (soc or 0) + pri if soc is not None else "[c]")
    r = 6 + len(districts)
    t.cell(r, 1, "All districts")
    for k, y in enumerate(years):
        c0 = 2 + 3 * k
        soc = sum(data[(dn, y)][0] if data[(dn, y)][0] is not None else hidden for dn in districts)
        pri = sum(data[(dn, y)][1] for dn in districts)
        tot = soc + pri
        t.cell(r, c0, soc)
        t.cell(r, c0 + 1, pri)
        t.cell(r, c0 + 2, tot)
    n = wb.create_sheet("Notes")
    n["A1"] = "Notes"
    n["A2"] = "[c] = value suppressed to protect confidentiality; the district is included in the All districts row."
    n["A3"] = "[p] = provisional figures; 2024 figures will be revised in the next release."
    n["A4"] = "Social = dwellings let by housing associations. Private = owner-occupied and private rented dwellings."
    path_name = "kleinmeer_completions_2019_2024.xlsx"

    def wr(p):
        wb.save(p)
    s1 = src(path_name, writer=wr)
    S = [s1]
    c, d = "syn4-completions", "housing"
    ctx = "Use the Kleinmeer completions workbook. Percentages with two decimals."
    q(c, d, S, ctx, "How many private dwellings were completed in Westerpolder in 2022?", "", [num(data[("Westerpolder", 2022)][1], 0)])
    tot24 = sum((data[(dn, 2024)][0] or 0) + data[(dn, 2024)][1] for dn in districts)
    q(c, d, S, ctx, "How many dwellings were completed in all districts together in 2024, and is that figure final?", "", [num(tot24, 0), yn("No")])
    share = {dn: 100 * data[(dn, 2023)][0] / sum(data[(dn, 2023)]) for dn in districts}
    b = max(share, key=share.get)
    q(c, d, S, ctx, "Which district had the highest share of social dwellings in its 2023 completions, and what was the share?", "", [st(b), num(share[b])])
    q(c, d, S, ctx, "What does the symbol [c] mean in Table 2, and for which district and year is it used?", "", [rx(r"(?i)confidential"), st("Rietland"), num(2021, 0)])
    a, bb = sum(data[("Steenakker", 2019)]), sum(data[("Steenakker", 2023)])
    q(c, d, S, ctx, "By what percentage did the total number of completions in Steenakker change between 2019 and 2023?", "", [num(100 * (bb - a) / a)])


# ================================================================================================ 4 property graph of a water network
def network():
    import sqlite3
    nodes, edges = [], []
    dists = ["Oostveld", "Westkamp", "Molenhoek"]
    for i, dn in enumerate(dists):
        nodes.append((f"D{i}", ["District"], {"name": dn}))
    pipes = []
    for i in range(60):
        mat = rnd.choices(["cast iron", "PVC", "PE", "steel"], [25, 35, 30, 10])[0]
        yr = int(npr.integers(1930, 1960)) if mat == "cast iron" and rnd.random() < 0.6 else int(npr.integers(1955, 2022))
        ln = round(float(npr.uniform(40, 480)), 1)
        dn = dists[i % 3]
        pipes.append((f"P{i:03d}", mat, yr, ln, dn))
        nodes.append((f"P{i:03d}", ["Pipe"], {"material": mat, "install_year": yr, "length_m": ln, "diameter_mm": rnd.choice([110, 160, 200, 315])}))
        edges.append((f"P{i:03d}", f"D{i % 3}", "LOCATED_IN", {}))
    valves = []
    for i in range(24):
        stt = "closed" if i in (1, 4, 7, 10, 2, 5) else "open"
        dn = i % 3
        valves.append((f"V{i:02d}", stt, dn))
        nodes.append((f"V{i:02d}", ["Valve"], {"status": stt}))
        edges.append((f"V{i:02d}", f"D{dn}", "LOCATED_IN", {}))
        for p in rnd.sample(range(60), rnd.choice([1, 2, 2, 3])):
            edges.append((f"V{i:02d}", f"P{p:03d}", "CONNECTS", {}))
    hyd = []
    for i in range(30):
        insp = "" if i % 7 == 3 else f"2024-{(i % 12) + 1:02d}-15"
        dn = rnd.choice([0, 1, 2])
        hyd.append((f"H{i:02d}", insp, dn))
        props = {"flow_l_min": int(npr.integers(600, 1600))}
        if insp:
            props["last_inspection"] = insp
        nodes.append((f"H{i:02d}", ["Hydrant", "Asset"], props))
        edges.append((f"H{i:02d}", f"D{dn}", "LOCATED_IN", {}))
        edges.append((f"H{i:02d}", f"P{int(npr.integers(0, 60)):03d}", "CONNECTS", {}))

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
    s1 = src("kleinmeer_waternet.sqlite", writer=wr)
    s2 = src("kleinmeer_waternet_notes.txt", "Kleinmeer water network graph (fictional). Node labels: District, Pipe, Valve, Hydrant (hydrants also carry Asset). "
             "LOCATED_IN links an asset to its district. CONNECTS links a valve or hydrant to a pipe. length_m in metres. "
             "A hydrant without last_inspection has no inspection on record.")
    S = [s1, s2]
    c, d = "syn4-network", "infrastructure"
    ctx = "Use the Kleinmeer water network graph. Two decimals."
    q(c, d, S, ctx, "How many hydrants are located in the district Westkamp?", "", [num(sum(1 for h in hyd if h[2] == 1), 0)])
    ci = sum(p[3] for p in pipes if p[1] == "cast iron" and p[2] < 1960)
    q(c, d, S, ctx, "What is the total length of cast-iron pipes installed before 1960, in kilometres?", "", [num(ci / 1000, 2, 0.006)])
    cl = Counter(v[2] for v in valves if v[1] == "closed")
    bd = max(cl, key=cl.get)
    q(c, d, S, ctx, "Which district has the most closed valves, and how many closed valves are there?", "", [st(dists[bd]), num(cl[bd], 0)])
    v0 = "V05"
    q(c, d, S, ctx, f"How many pipes does valve {v0} connect to?", "", [num(sum(1 for a, b, r, _ in edges if a == v0 and r == "CONNECTS"), 0)])
    miss = sum(1 for h in hyd if not h[1])
    q(c, d, S, ctx, "Do all hydrants have an inspection on record? How many have none?", "", [yn("No"), num(miss, 0)])


# ================================================================================================ 5 continuous raster with neighbourhoods in another CRS
def green():
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import from_origin
    X0, Y0, res, H, W = 600_000.0, 5_800_000.0, 10.0, 160, 160
    yy, xx = np.mgrid[0:H, 0:W]
    g = 0.25 + 0.5 * np.exp(-(((xx - 50) / 35.0) ** 2 + ((yy - 110) / 30.0) ** 2)) + 0.15 * np.sin(xx / 9.0) * np.cos(yy / 13.0) + npr.normal(0, 0.03, (H, W))
    g = np.clip(g, 0, 1).astype("float32")
    nod = np.zeros((H, W), bool)
    nod[10:18, 120:150] = True                     # a strip without data (cloud)
    arr = np.where(nod, -9999, g).astype("float32")

    def wr(p):
        with rasterio.open(p, "w", driver="GTiff", height=H, width=W, count=1, dtype="float32", crs="EPSG:32631", transform=from_origin(X0, Y0, res, res), nodata=-9999) as ds:
            ds.write(arr, 1)
    s1 = src("lindholm_green_index_2024.tif", writer=wr)
    hoods = {"Eikenhof": (10, 70, 80, 150), "Beekdal": (70, 150, 80, 150), "Kerkplein": (10, 70, 0, 80), "Spoorzone": (70, 150, 0, 80)}   # (col0, col1, row0, row1)
    tr = Transformer.from_crs(32631, 4326, always_xy=True)
    feats = []
    for nm, (c0, c1, r0, r1) in hoods.items():
        ring = [(X0 + c0 * res, Y0 - r0 * res), (X0 + c1 * res, Y0 - r0 * res), (X0 + c1 * res, Y0 - r1 * res), (X0 + c0 * res, Y0 - r1 * res)]
        ll = [list(tr.transform(x, y)) for x, y in ring]
        ll.append(ll[0])
        feats.append({"type": "Feature", "properties": {"buurt": nm}, "geometry": {"type": "Polygon", "coordinates": [ll]}})
    s2 = src("lindholm_buurten.geojson", json.dumps({"type": "FeatureCollection", "features": feats}))
    s3 = src("lindholm_green_readme.md", "# Lindholm green index 2024 (fictional)\nGreen index from 0 (sealed) to 1 (fully green), 10 m cells, EPSG:32631, nodata -9999 where clouds covered the area. "
             "Neighbourhood boundaries are published in longitude/latitude. A cell belongs to a neighbourhood when its centre lies inside. "
             "Cells with a green index of at least 0.6 count as green.")
    S = [s1, s2, s3]
    c, d = "syn4-green", "urban_greenery"
    ctx = "Use the Lindholm green index raster and neighbourhoods. Two decimals."

    def cells(nm):
        c0, c1, r0, r1 = hoods[nm]
        a = g[r0:r1, c0:c1]
        m = ~nod[r0:r1, c0:c1]
        return a[m]
    q(c, d, S, ctx, "What is the mean green index in Eikenhof, and over how many cells is it computed?", "", [num(float(cells("Eikenhof").astype("float64").mean()), 2, 0.006), num(cells("Eikenhof").size, 0)])
    sh = {nm: 100 * float((cells(nm) >= 0.6).mean()) for nm in hoods}
    b = max(sh, key=sh.get)
    q(c, d, S, ctx, "Which neighbourhood has the highest share of green cells, and what is that share?", "", [st(b), num(sh[b], 2, 0.06)])
    q(c, d, S, ctx, "How many cells of the raster have no value, and what area in square metres do they cover?", "", [num(int(nod.sum()), 0), num(int(nod.sum()) * 100, 0)])
    ma, mb = float(cells("Kerkplein").astype("float64").mean()), float(cells("Spoorzone").astype("float64").mean())
    q(c, d, S, ctx, "Is the mean green index of Kerkplein higher than that of Spoorzone?", "", [yn("Yes" if ma > mb else "No"), num(ma, 2, 0.006), num(mb, 2, 0.006)])


def main():
    for fn in (air, report, completions, network, green):
        fn()
        print(fn.__name__, "questions so far:", len(M.QS))
    with open(OUT / "AllSynthManifest.csv", newline="", encoding="utf-8") as f:
        first = [r for r in csv.DictReader(f) if r["Source_ID"] not in {m["Source_ID"] for m in M.MAN}]
    with open(OUT / "AllSynthManifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(M.MAN[0]))
        w.writeheader()
        w.writerows(first + M.MAN)
    with open(ROOT / "cache" / "dev" / "Synth4.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(M.QS[0]))
        w.writeheader()
        w.writerows(M.QS)
    print(len(M.MAN), "new sources,", len(M.QS), "questions")


if __name__ == "__main__":
    main()
