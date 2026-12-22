"""Hard development questions over TRAIN sources only (Liverpool TPO, HSY energy, DfT bus).

Written in the style of the competition questions (several parts, conventions, a tempting wrong
assumption to reject) with references computed by deterministic code. Never uses Test material.

Writes cache/dev/DevHard.csv: Train.csv columns plus Required = JSON list of typed elements
  {"t": "num", "v": 12.34, "tol": 0.006}   number that must appear (within tol)
  {"t": "str", "v": "TPO483|tpo483"}       one of the alternatives must appear (case-insensitive)
  {"t": "yn",  "v": "No"}                  the yes/no verdict that must be given
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import uuid
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import readers as H  # noqa: E402

LIV = ["SRC_7bc924533043", "SRC_013eda19f72a", "SRC_0e8ca062c66a", "SRC_5b6ce878f23c", "SRC_5ddbc42bcd4a", "SRC_4b81bb5b1c48", "SRC_0e67edbba552"]
LIV_CTX = ("Use the supplied frozen Liverpool tree-preservation files, selecting the exact named file and its recorded fields. "
           "Different formats must not be assumed to be row-for-row copies. Preserve source references, versions, nulls and geometry; "
           "do not replace the supplied records with a live register.")
HSY = ["SRC_d0ba40e73d2c", "SRC_d416160a72ba"]
HSY_CTX = ("Use the stored numeric cell values, including their decimal precision; the workbook's display format rounds them to whole GWh. "
           "Keep intermediate calculations unrounded. Report GWh values and percentages to two decimal places unless the question specifies otherwise.")
BUS = ["SRC_f9068c4ee468", "SRC_a40a7b1f7c87", "SRC_04ef0398ed5b", "SRC_275feba90619", "SRC_86c284e57780", "SRC_8512b6d57ce4",
       "SRC_91e9cd9bb89c", "SRC_fa15375ecabf", "SRC_d789f5d75489", "SRC_097c5e7c4039", "SRC_9c13649b37cc", "SRC_442ef635e9b5", "SRC_d8e99441762f"]
BUS_CTX = ("Use the numbers as they are visibly formatted in the supplied workbooks, rather than extra decimal places stored inside their cells. "
           "Keep intermediate calculations unrounded. Report percentages and percentage-point changes to two decimal places unless the question specifies otherwise.")


def num(v, nd=2):
    """Required number rounded like the reference; tolerance = half a unit in the last place."""
    v = round(float(v), nd)
    return {"t": "num", "v": v, "tol": 0.5 * 10 ** (-nd) + 1e-9}


def s(v):
    return {"t": "str", "v": v}


def yn(v):
    return {"t": "yn", "v": v}


def dmy(x):
    x = str(x or "").strip()
    if not x or x.lower() in ("nan", "none"):
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%Y %H:%M:%S"):
        try:
            return pd.to_datetime(x, format=fmt).date()
        except ValueError:
            pass
    return None


def make():
    qs = []

    def add(domain, case, srcs, ctx, q, answer, required):
        qs.append({"ID": str(uuid.uuid5(uuid.NAMESPACE_URL, "hard:" + q)), "Case_ID": case, "Domain": domain, "Question": q,
                   "Context": ctx, "Source_IDs": json.dumps(srcs), "Answer": answer, "Required": json.dumps(required)})

    # ------------------------------------------------------------------ Liverpool (urban greenery)
    trees = H.geo("SRC_0e8ca062c66a")                      # trees-2026-06-23.geojson (EPSG:4326)
    zones = H.geo("SRC_4b81bb5b1c48")                      # zones-2026-06-23.geojson (EPSG:4326)
    gpkg = H.geo("SRC_5ddbc42bcd4a")                       # trees.gpkg (EPSG:27700)
    orders = H.load("SRC_5b6ce878f23c", raw=True)          # trees-dataset-2026-06-23.csv
    tpo = H.load("SRC_013eda19f72a", raw=True)             # tpo-trees.csv

    sel = trees[trees["tree-preservation-order"] == "TPO483"]
    vc = sel["notes"].fillna("").value_counts()
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "For order TPO483 in trees-2026-06-23.geojson, how many tree records are there? Which species name in the notes field is most common, and how many records carry it?",
        f"TPO483 has {len(sel)} tree records; the most common notes value is {vc.index[0]} ({vc.iloc[0]} records).",
        [num(len(sel), 0), s(vc.index[0]), num(vc.iloc[0], 0)])

    o = orders.copy()
    o["m"], o["c"] = o["made_date"].map(dmy), o["confirmed_date"].map(dmy)
    both = o[o["m"].notna() & o["c"].notna()].copy()
    both["gap"] = [(c - m).days for m, c in zip(both["m"], both["c"])]
    top = both.loc[both["gap"].idxmax()]
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "In trees-dataset-2026-06-23.csv, which order waited longest between its made_date and confirmed_date? Give the reference and the number of calendar days, excluding the starting day, and ignore orders missing either date.",
        f"{top['reference']} waited {top['gap']} days.", [s(top["reference"]), num(top["gap"], 0)])

    m18 = both[[m.year == 2018 for m in both["m"]]]
    made18 = int(sum(1 for m in o["m"] if m is not None and m.year == 2018))
    within = int((m18["gap"] <= 90).sum())
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "How many orders in trees-dataset-2026-06-23.csv were made in 2018, and how many of those were confirmed within 90 calendar days of being made (90 included, starting day excluded)?",
        f"{made18} orders were made in 2018; {within} were confirmed within 90 days.", [num(made18, 0), num(within, 0)])

    zt = zones["tree-preservation-zone-type"].value_counts()
    ztype = "Woodland" if "Woodland" in zt.index else zt.index[-1]
    zb = zones.to_crs(27700)
    wz = zb[zb["tree-preservation-zone-type"] == ztype]
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        f"For an early budget estimate, how many {ztype} zones are in zones-2026-06-23.geojson, and what is their combined area in hectares? Calculate in British National Grid metres from the published geometry and round to two decimals.",
        f"There are {len(wz)} {ztype} zones covering {wz.area.sum() / 1e4:.2f} hectares.", [num(len(wz), 0), num(wz.area.sum() / 1e4)])

    t3 = gpkg[gpkg["reference"] == "TPO527.T3"].geometry.iloc[0]
    near = int((gpkg.distance(t3) <= 25.0).sum())
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "Using trees.gpkg in its native British National Grid metres, how many tree points lie within 25 metres of tree TPO527.T3? Count the tree itself and points exactly 25 m away.",
        f"{near} points (including TPO527.T3 itself).", [num(near, 0)])

    a = set(tpo["reference"].str.strip())
    b = set(trees["reference"].astype(str).str.strip())
    miss = len(a - b)
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "Before I merge them, does every reference value in tpo-trees.csv also appear in trees-2026-06-23.geojson? How many distinct tpo-trees.csv references are missing from the GeoJSON?",
        f"{'Yes' if miss == 0 else 'No'}; {miss} distinct tpo-trees.csv references are not in the GeoJSON.",
        [yn("Yes" if miss == 0 else "No"), num(miss, 0)])

    z1 = zones[zones["reference"] == "1427/G1"].iloc[0]
    parts = re.findall(r"(\d+)\s+([A-Za-z][A-Za-z \-]+?)(?=\s*(?:&|,|$))", str(z1["notes"]))
    n_trees, n_species = sum(int(k) for k, _ in parts), len(parts)
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "Zone 1427/G1 in zones-2026-06-23.geojson lists species with counts in its notes. How many trees does that note list in total, and how many different species?",
        f"The note '{z1['notes']}' lists {n_trees} trees of {n_species} species.", [num(n_trees, 0), num(n_species, 0)])

    cd = tpo["confirmed-date"].fillna("").str.strip()
    nconf = int((cd != "").sum())
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "In tpo-trees.csv, how many records have a confirmed-date, and what percentage of all records is that? Round the percentage to two decimals.",
        f"{nconf} of {len(tpo)} records ({100 * nconf / len(tpo):.2f}%).", [num(nconf, 0), num(100 * nconf / len(tpo))])

    p = gpkg[gpkg["reference"] == "TPO527.T3"].to_crs(4326).geometry.iloc[0]
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "Our web map works in degrees. In which CRS is trees.gpkg stored, and which longitude/latitude pair belongs to TPO527.T3 (longitude first, six decimals)?",
        f"Native CRS is EPSG:27700 (British National Grid); TPO527.T3 is at {p.x:.6f}, {p.y:.6f}.",
        [s("27700|British National Grid"), num(p.x, 6), num(p.y, 6)])

    ar = zb.assign(a=zb.area).groupby("tree-preservation-order")["a"].sum().sort_values(ascending=False)
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "How many distinct tree-preservation orders have at least one zone in zones-2026-06-23.geojson, and which order has the largest total zone area? Give that area in hectares to two decimals, using British National Grid metres.",
        f"{zones['tree-preservation-order'].nunique()} orders; {ar.index[0]} has the largest area, {ar.iloc[0] / 1e4:.2f} ha.",
        [num(zones["tree-preservation-order"].nunique(), 0), s(ar.index[0]), num(ar.iloc[0] / 1e4)])

    fd = trees["felled-date"].astype(str).str.strip()
    nfell = int((trees["felled-date"].notna() & ~fd.isin(["", "None", "nan"])).sum())
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "How many tree records in trees-2026-06-23.geojson have a felled-date? Does a blank felled-date prove that the tree is still standing today?",
        f"{nfell} records have a felled-date. No: a blank only means no felling date is recorded in this frozen snapshot.",
        [num(nfell, 0), yn("No")])

    bad = int(sum(1 for m, c in zip(o["m"], o["c"]) if m is not None and c is not None and c < m))
    add("urban_greenery", "dev-liv", LIV, LIV_CTX,
        "As a data-quality check on trees-dataset-2026-06-23.csv, how many orders have a confirmed_date earlier than their made_date, and how many orders have no confirmed_date at all?",
        f"{bad} orders are confirmed before being made; {int(o['c'].isna().sum())} have no confirmed_date.",
        [num(bad, 0), num(int(o["c"].isna().sum()), 0)])

    # ------------------------------------------------------------------ HSY (buildings & energy)
    t = H.tidy("SRC_d0ba40e73d2c")
    t = t[t["heading"] == "Energiankulutus (GWh)"]
    pc = H.tidy("SRC_d0ba40e73d2c")
    pc = pc[pc["heading"] == "Asukasta kohti (kWh)"]

    def v(block, label, year, frame=None, which=0):
        f = t if frame is None else frame
        x = f[(f["block"] == block) & (f["row_label"] == label) & (f["col_label"].astype(str) == str(year))]
        x = x.sort_values("row")
        return float(x["value"].iloc[which])

    # sector table: second 'Yhteensä' in each block is the sector total (same value)
    tot_e, asu, pal = v("Espoo", "Yhteensä", 2024), v("Espoo", "Asuminen", 2024), v("Espoo", "Palvelut", 2024)
    sa, sp = 100 * asu / tot_e, 100 * pal / tot_e
    add("buildings_energy", "dev-hsy", HSY, HSY_CTX,
        "For Espoo in 2024, what share of total energy consumption came from housing (Asuminen) and what share from services (Palvelut)? Which is larger, and by how many percentage points?",
        f"Housing {sa:.2f}%, services {sp:.2f}%; housing is larger by {sa - sp:.2f} percentage points.",
        [num(sa), num(sp), num(sa - sp)])

    a0, a1 = v("Vantaa", "Sähkölämmitys", 2000), v("Vantaa", "Sähkölämmitys", 2024)
    add("buildings_energy", "dev-hsy", HSY, HSY_CTX,
        "How much did Vantaa's electric heating (Sähkölämmitys) consumption change from 2000 to 2024, in GWh and in percent?",
        f"From {a0:.2f} to {a1:.2f} GWh: {a1 - a0:.2f} GWh ({100 * (a1 - a0) / a0:.2f}%).",
        [num(a1 - a0), num(100 * (a1 - a0) / a0)])

    hel = {y: v("Helsinki", "Yhteensä", y) for y in range(2000, 2025)}
    ymax = max(hel, key=hel.get)
    add("buildings_energy", "dev-hsy", HSY, HSY_CTX,
        "In which year from 2000 to 2024 was Helsinki's total energy consumption highest, and what was it in GWh?",
        f"{ymax}, with {hel[ymax]:.2f} GWh.", [num(ymax, 0), num(hel[ymax])])

    four = sum(v(c, "Yhteensä", 2024) for c in ["Helsinki", "Espoo", "Vantaa", "Kauniainen"])
    pks = v("PKS", "Yhteensä", 2024)
    same = abs(four - pks) < 0.005
    add("buildings_energy", "dev-hsy", HSY, HSY_CTX,
        "Do the 2024 totals of Helsinki, Espoo, Vantaa and Kauniainen add up to the metropolitan-area (PKS) total? Give the sum of the four cities and the PKS figure.",
        f"{'Yes' if same else 'No'}: the four cities sum to {four:.2f} GWh and PKS is {pks:.2f} GWh.",
        [yn("Yes" if same else "No"), num(four), num(pks)])

    ch = {c: 100 * (v(c, "Öljylämmitys", 2024) - v(c, "Öljylämmitys", 2023)) / v(c, "Öljylämmitys", 2023) for c in ["Helsinki", "Espoo", "Vantaa", "Kauniainen"]}
    cmin = min(ch, key=ch.get)
    add("buildings_energy", "dev-hsy", HSY, HSY_CTX,
        "Which of Helsinki, Espoo, Vantaa and Kauniainen had the largest percentage decrease in oil heating (Öljylämmitys) between 2023 and 2024, and what was the change?",
        f"{cmin}: {ch[cmin]:.2f}%.", [s(cmin), num(ch[cmin])])

    l90, t90 = v("PKS", "Liikenne", 1990), v("PKS", "Yhteensä", 1990)
    l24, t24 = v("PKS", "Liikenne", 2024), v("PKS", "Yhteensä", 2024)
    s90, s24 = 100 * l90 / t90, 100 * l24 / t24
    add("buildings_energy", "dev-hsy", HSY, HSY_CTX,
        "What share of the metropolitan area's (PKS) total energy consumption was transport (Liikenne) in 1990 and in 2024, and by how many percentage points did it change?",
        f"{s90:.2f}% in 1990 and {s24:.2f}% in 2024, a change of {s24 - s90:.2f} percentage points.",
        [num(s90), num(s24), num(s24 - s90)])

    kk, hk = v("Kauniainen", "Yhteensä", 2024, pc), v("Helsinki", "Yhteensä", 2024, pc)
    add("buildings_energy", "dev-hsy", HSY, HSY_CTX,
        "Per inhabitant, what was Kauniainen's total energy consumption in 2024 in kWh, and Helsinki's? How much higher or lower was Kauniainen?",
        f"Kauniainen {kk:.2f} kWh and Helsinki {hk:.2f} kWh per inhabitant; Kauniainen is {kk - hk:.2f} kWh {'higher' if kk > hk else 'lower'}.",
        [num(kk), num(hk), num(abs(kk - hk))])

    avg = float(np.mean([v("Espoo", "Yhteensä", y) for y in range(2020, 2025)]))
    add("buildings_energy", "dev-hsy", HSY, HSY_CTX,
        "What was Espoo's average annual total energy consumption over 2020-2024 (five years), in GWh?",
        f"{avg:.2f} GWh.", [num(avg)])

    add("buildings_energy", "dev-hsy", HSY, HSY_CTX,
        "The workbook says heating consumption is treated specially. How are year-to-year variations in heating consumption handled, according to the sheet's note? Does that mean the heating figures are the exact amounts metered in each year?",
        "They are smoothed with a five-year moving average (liukuva keskiarvo). No: smoothed heating figures are not the exact single-year metered amounts.",
        [s("five-year|five year|5-year|5 year"), s("moving average|rolling average|running average"), yn("No")])

    # ------------------------------------------------------------------ DfT bus (transport)
    def year_table(sid, sheet, service=None):
        g = H.grid(sid, sheet)
        hdr_row = next(i for i in g.index if str(g.loc[i].iloc[0]).startswith("Year ending March"))
        cols = [str(x) for x in g.loc[hdr_row].tolist()]
        body = g.loc[hdr_row + 1:].copy()
        body.columns = cols
        if service:
            body = body[body["Service type"].astype(str) == service]
        body = body[body[cols[0]].astype(str).str.fullmatch(r"\d{4}(\.0)?")]
        body.index = body[cols[0]].astype(float).astype(int)
        return body

    def disp(sid, sheet, year, colname, service=None):
        """Displayed value (as formatted) for the row of that year and the first column containing colname."""
        tb = year_table(sid, sheet, service)
        col = next(c for c in tb.columns if c.startswith(colname))
        cells = H.tidy(sid, sheet)
        r = tb.loc[year]
        # find the cell by stored value position: use the displayed text via find in tidy
        rowno = int(cells[(cells["value"] == float(r[col]))]["row"].iloc[0]) if False else None
        return float(str(r[col]).replace(",", ""))

    def shown(sid, sheet, year, colname, service=None):
        cells = H.tidy(sid, sheet)
        tb = year_table(sid, sheet, service)
        col_idx = list(tb.columns).index(next(c for c in tb.columns if c.startswith(colname)))
        g = H.grid(sid, sheet)
        hdr_row = next(i for i in g.index if str(g.loc[i].iloc[0]).startswith("Year ending March"))
        rows = [i for i in g.index if i > hdr_row and str(g.loc[i].iloc[0]).split(".")[0] == str(year)
                and (service is None or str(g.loc[i].iloc[1]) == service)]
        letter = H._col_letter(col_idx + 1)
        addr = f"{letter}{rows[0]}"
        txt = H.cell_text(sid, sheet, addr)
        return float(str(txt).replace(",", "")), addr

    l19, _ = shown("SRC_04ef0398ed5b", "BUS02a_mi", 2019, "London", "Total")
    l25, _ = shown("SRC_04ef0398ed5b", "BUS02a_mi", 2025, "London", "Total")
    m19, _ = shown("SRC_04ef0398ed5b", "BUS02a_mi", 2019, "English metropolitan", "Total")
    m25, _ = shown("SRC_04ef0398ed5b", "BUS02a_mi", 2025, "English metropolitan", "Total")
    pl, pm = 100 * (l25 - l19) / l19, 100 * (m25 - m19) / m19
    add("transport", "dev-bus", BUS, BUS_CTX,
        "Between the years ending March 2019 and 2025, did total local bus vehicle miles fall more in percentage terms in London or in the English metropolitan areas? Give both percentage changes.",
        f"London {pl:.2f}%, English metropolitan areas {pm:.2f}%; {'London' if pl < pm else 'the metropolitan areas'} fell more.",
        [num(pl), num(pm)])

    e25, _ = shown("SRC_f9068c4ee468", "BUS01a", 2025, "England")
    lo25, _ = shown("SRC_f9068c4ee468", "BUS01a", 2025, "London")
    add("transport", "dev-bus", BUS, BUS_CTX,
        "How many local bus passenger journeys were made in England in the year ending March 2025, in millions, and what share of them were in London?",
        f"{e25:,.0f} million; London {lo25:,.0f} million = {100 * lo25 / e25:.2f}%.", [num(e25, 0), num(100 * lo25 / e25)])

    mi, _ = shown("SRC_04ef0398ed5b", "BUS02a_mi", 2025, "England", "Total")
    km, _ = shown("SRC_a40a7b1f7c87", "BUS02a_km", 2025, "England", "Total")
    add("transport", "dev-bus", BUS, BUS_CTX,
        "For the year ending March 2025, what are England's total local bus vehicle miles and vehicle kilometres (millions)? Can I add the two figures together to get total vehicle distance?",
        f"{mi:,.0f} million miles and {km:,.0f} million km. No: they are the same activity in different units, not additional distance.",
        [num(mi, 0), num(km, 0), yn("No")])

    r20, _ = shown("SRC_f9068c4ee468", "BUS01a", 2020, "London")
    r21, _ = shown("SRC_f9068c4ee468", "BUS01a", 2021, "London")
    add("transport", "dev-bus", BUS, BUS_CTX,
        "How did London's local bus passenger journeys in the year ending March 2021 compare with the year ending March 2020? Give the change in millions and in percent.",
        f"{r21 - r20:,.0f} million ({100 * (r21 - r20) / r20:.2f}%).", [num(r21 - r20, 0), num(100 * (r21 - r20) / r20)])

    eo19, _ = shown("SRC_f9068c4ee468", "BUS01a", 2019, "England outside London")
    eo25, _ = shown("SRC_f9068c4ee468", "BUS01a", 2025, "England outside London")
    add("transport", "dev-bus", BUS, BUS_CTX,
        "Has bus use in England outside London recovered to its year-ending-March-2019 level? Give the 2019 and 2025 passenger journeys (millions) and 2025 as a percentage of 2019.",
        f"{'No' if eo25 < eo19 else 'Yes'}: {eo19:,.0f} million in 2019 and {eo25:,.0f} million in 2025, {100 * eo25 / eo19:.2f}% of 2019.",
        [yn("No" if eo25 < eo19 else "Yes"), num(eo19, 0), num(eo25, 0), num(100 * eo25 / eo19)])

    tbl = year_table("SRC_04ef0398ed5b", "BUS02a_mi", "Total")
    cols = [c for c in tbl.columns if c.startswith(("London", "English metropolitan", "English non-metropolitan"))]
    lo = {c.split(" [")[0]: float(str(tbl.loc[2021][c]).replace(",", "")) for c in cols}
    low_area = min(lo, key=lo.get)
    add("transport", "dev-bus", BUS, BUS_CTX,
        "In the year ending March 2021, which of London, the English metropolitan areas and the English non-metropolitan areas ran the fewest total local bus vehicle miles, and how many (millions)?",
        f"{low_area} with {lo[low_area]:,.0f} million vehicle miles.", [{"t": "re", "v": r"(?<!non-)(?<!non )metropolitan" if low_area.startswith('English metropolitan') else re.escape(low_area)}, num(lo[low_area], 0)])

    # ------------------------------------------------------------------ the 9 labelled Train questions (typed elements)
    train_req = {
        "06ffb5b9": [num(3.48)],
        "0840316b": [yn("No"), s("not applicable")],
        "0b7af6de": [num(1964.06), num(8.07), yn("No"), num(31.02)],
        "1bbb3964": [yn("No"), s("duplicate")],
        "1d78cef6": [s("2018-04-20|20 April 2018|April 20, 2018|20/04/2018"), s("2018-05-25|25 May 2018|May 25, 2018|25/05/2018"), num(35, 0)],
        "2e0fb2b9": [num(82.85), num(87.60), {"t": "re", "v": r"(outside London|rest of England|England excluding London)[^.]*(closer|nearer)|(closer|nearer)[^.]*(outside London|rest of England)"}],
        "3d9a1704": [num(45.45), num(51.09), num(5.64)],
        "41108499": [num(6.07), num(2024, 0)],
        "4abd19dd": [s("Helsinki"), num(1424.36), num(10.75)],
    }
    for r in csv.DictReader(open(C.ROOT / "Train.csv", encoding="utf-8")):
        req = train_req[r["ID"][:8]]
        qs.append({"ID": r["ID"], "Case_ID": r["Case_ID"], "Domain": r["Domain"], "Question": r["Question"], "Context": r["Context"],
                   "Source_IDs": r["Source_IDs"], "Answer": r["Answer"], "Required": json.dumps(req)})

    os.makedirs(C.CACHE_DIR / "dev", exist_ok=True)
    out = C.CACHE_DIR / "dev" / "DevHard.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(qs[0].keys()))
        w.writeheader()
        w.writerows(qs)
    return qs, out


if __name__ == "__main__":
    qs, out = make()
    for q in qs:
        print(f"- [{q['Domain'][:5]}] {q['Question'][:110]}\n    -> {q['Answer'][:200]}\n    req {q['Required']}")
    print(len(qs), "questions ->", out)
