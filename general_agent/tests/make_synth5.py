"""Fifth synthetic suite (held out, 5 Dec): DOCUMENT questions. Fictional municipal reports as multi-page PDFs (tables, footnotes,
method notes, claims in the summary) and an HTML strategy with a PDF annex and a JSON metadata record. Questions in the style of
the Train questions: several parts, claim checks, definitions and caveats, values computed from table cells.
No challenge source is read here.

Writes files to cache/dev/synth/, extends cache/dev/synth/AllSynthManifest.csv and writes cache/dev/Synth5.csv.
Usage: python tests/make_synth5.py   (after make_synth.py ... make_synth4.py)
"""
from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import pymupdf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_synth as M  # noqa: E402
from make_synth import OUT, ROOT, num, q, rx, src, st, yn  # noqa: E402

M.MAN.clear()
M.QS.clear()
CSS = "body{font-family:sans-serif;font-size:10pt} h1{font-size:16pt} h2{font-size:12pt} table{border-collapse:collapse} td,th{padding:2px 6px;border:1px solid #888} .fn{font-size:8pt}"


def pdf(pages, title):
    """A PDF with one HTML block per page, a running header and a page number."""
    def wr(p):
        d = pymupdf.open()
        for i, h in enumerate(pages):
            pg = d.new_page()
            pg.insert_htmlbox(pymupdf.Rect(50, 28, 545, 44), f"<p style='font-size:7pt;color:#666'>{title}</p>", css=CSS)
            pg.insert_htmlbox(pymupdf.Rect(50, 55, 545, 790), h, css=CSS)
            pg.insert_htmlbox(pymupdf.Rect(280, 800, 545, 820), f"<p style='font-size:7pt'>Page {i + 1} of {len(pages)}</p>", css=CSS)
        d.save(str(p))
    return wr


import random  # noqa: E402
rnd = random.Random(55)
VERBS = ["received", "was allocated", "spent", "committed", "set aside"]
TOPICS = {
    "climate": ["heat network extension", "solar roofs programme", "bus fleet electrification", "street lighting renewal", "home insulation grants",
                "cycling network", "landfill gas capture", "harbour shore power", "municipal fleet", "tree planting"],
    "buses": ["driver recruitment", "bus lane enforcement", "real-time information displays", "stop accessibility upgrades", "ticket machines",
              "depot charging", "night network", "school services", "demand-responsive service", "passenger survey"],
    "trees": ["street tree maintenance", "soil improvement", "watering contracts", "pest monitoring", "community planting days", "park renewal",
              "green roofs", "pocket parks", "school yards", "river banks"],
    "bench": ["LED retrofits", "heat pump pilots", "building automation", "roof insulation", "window replacement", "metering upgrades",
              "solar panels", "ventilation control", "energy audits", "staff awareness"],
}


def filler(kind, n):
    """n pages of plausible narrative with numbers that answer none of the questions (distractors for retrieval)."""
    pages = []
    for i in range(n):
        paras = []
        for _ in range(4):
            t = rnd.choice(TOPICS[kind])
            y = rnd.choice([2019, 2020, 2021, 2022, 2025, 2026])
            paras.append(f"<p>The {t} {rnd.choice(VERBS)} {rnd.randint(2, 95) / 10:.1f} million in {y}. Progress was reviewed by the steering group in "
                         f"{rnd.choice(['spring', 'autumn', 'winter'])} {y}; {rnd.randint(3, 40)} sites were assessed and {rnd.randint(1, 12)} projects were "
                         f"postponed. A follow-up evaluation is planned and the results will be published on the municipal website. Partners include "
                         f"{rnd.choice(['housing associations', 'the regional authority', 'local businesses', 'schools', 'the university'])} and "
                         f"{rnd.choice(['residents groups', 'the water board', 'the utility company', 'the chamber of commerce'])}.</p>")
        pages.append(f"<h2>{chr(65 + i)}. {rnd.choice(TOPICS[kind]).capitalize()}</h2>" + "".join(paras))
    return pages


def table(head, rows):
    return "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


# ================================================================================================ 1 climate progress report (PDF)
def climate():
    sec = [("Buildings", 612.4, 470.8, 455.1), ("Transport", 398.7, 371.2, 366.9), ("Industry", 287.3, 240.5, 251.8), ("Waste", 64.2, 41.7, 39.9),
           ("Agriculture", 22.8, 21.9, 21.4)]
    t15, t22, t23 = (round(sum(s[i] for s in sec), 1) for i in (1, 2, 3))
    pop15, pop23 = 182_400, 196_750
    p1 = f"""<h1>Osterlund Climate Progress Report 2024</h1>
<p>Prepared by the Osterlund climate office (fictional), November 2024.</p>
<h2>Summary</h2>
<p>Osterlund has made strong progress. Since 2015, total greenhouse-gas emissions have fallen by 25%, while the population grew from
{pop15:,} to {pop23:,} residents. Buildings remain the largest source, but their emissions fell faster than those of any other sector.</p>
<p>The council's target is to cut total emissions by 55% by 2030 compared with 2015. This report shows the inventory up to 2023 and the
measures planned for the coming years.</p>"""
    rows = [(n, f"{a:.1f}", f"{b:.1f}", f"{c:.1f}" + ("<sup>1</sup>" if n == "Transport" else "")) for n, a, b, c in sec] + [("<b>Total</b>", f"{t15:.1f}", f"{t22:.1f}", f"{t23:.1f}")]
    p2 = f"""<h2>1. Emissions by sector</h2>
<p>Table 1. Greenhouse-gas emissions by sector, kilotonnes CO2-equivalent (kt CO2e).</p>
{table(["Sector", "2015", "2022", "2023"], rows)}
<p class="fn">1 Provisional: transport figures for 2023 are based on preliminary fuel-sales data and will be revised in the 2025 report.</p>
<p>Industrial emissions rose in 2023 because the Nordhavn cement plant resumed full production after a partial shutdown in 2022.
Waste emissions continued to decline after the landfill gas capture system was extended in 2021.</p>"""
    p3 = """<h2>2. Method</h2>
<p>The inventory follows the territorial (scope 1 and 2) principle. Emissions are reported in kilotonnes of CO2-equivalent using the
100-year global warming potentials of the IPCC Fifth Assessment Report. International aviation and shipping are excluded, as are
emissions from goods produced elsewhere and consumed in Osterlund.</p>
<p>Earlier years are recalculated whenever the method changes; the figures in Table 1 replace those of earlier reports.</p>
<h2>3. Outlook</h2>
<p>The heat network extension (2025-2027) and the electrification of the municipal bus fleet are expected to deliver the largest
reductions before 2030.</p>"""
    old = [(n, round(a * 1.031, 1), round(b * 0.987, 1)) for n, a, b, _ in sec]
    pa = f"""<h2>Annex 1. Figures as published in the 2023 report</h2>
<p>Table A1. Emissions by sector as published in the 2023 report, before the recalculation described in section 2 (kt CO2e). These figures are superseded.</p>
{table(["Sector", "2015", "2022"], [(n, f"{a:.1f}", f"{b:.1f}") for n, a, b in old])}
<p>Table A2. Emissions per sector in megatonnes (Mt CO2e), rounded, 2023: buildings 0.46, transport 0.37, industry 0.25, waste 0.04, agriculture 0.02.</p>"""
    s = src("osterlund_climate_progress_report_2024.pdf", writer=pdf([p1, p2] + filler("climate", 18) + [p3, pa], "Osterlund Climate Progress Report 2024"))
    S, c, d = [s], "syn5-climate", "buildings_energy"
    ctx = "Use the attached Osterlund climate progress report. Percentages with two decimals, emissions in kt CO2e."
    ch = 100 * (t23 - t15) / t15
    q(c, d, S, ctx, "The summary says that total emissions have fallen by 25% since 2015. Does Table 1 support this for 2023? Give the actual percentage change.", "", [yn("No"), num(ch)])
    red = {n: a - c3 for n, a, b, c3 in sec}
    top = max(red, key=red.get)
    q(c, d, S, ctx, "Which sector had the largest absolute reduction in emissions from 2015 to 2023, and what share of the total reduction did it account for?", "",
      [st(top), num(100 * red[top] / (t15 - t23))])
    tgt = t15 * 0.45
    q(c, d, S, ctx, "How many more kilotonnes must total emissions fall after 2023 to meet the 2030 target?", "", [num(t23 - tgt, 1, 0.15)])
    q(c, d, S, ctx, "Which sector's emissions increased from 2022 to 2023, by how much, and what explanation does the report give?", "",
      [st("Industry"), num(251.8 - 240.5, 1, 0.06), rx(r"(?i)cement|Nordhavn|resumed|full production")])
    q(c, d, S, ctx, "Can I quote the 2023 transport figure as a final value in a press release? Explain briefly.", "", [yn("No"), rx(r"(?i)provisional|preliminar"), rx(r"2025")])
    q(c, d, S, ctx, "What were per-capita emissions in 2015 and 2023, in tonnes CO2e per resident, and by what percentage did they change?", "",
      [num(t15 * 1000 / pop15), num(t23 * 1000 / pop23), num(100 * ((t23 / pop23) / (t15 / pop15) - 1))])
    q(c, d, S, ctx, "Are emissions from international flights by Osterlund residents included in the inventory?", "", [yn("No"), rx(r"(?i)exclud")])


# ================================================================================================ 2 bus punctuality report (PDF) + metadata (JSON)
def buses():
    routes = {"1": (91.2, 89.5, 90.8, 88.4), "2": (86.1, 84.9, 87.3, 85.2), "5": (93.4, 92.8, 94.1, 93.0), "7": (88.9, 87.2, 86.5, 84.7), "12": (82.3, 84.0, 86.9, 88.6)}
    pax = {"1": 4_812, "2": 3_105, "5": 2_266, "7": 3_947, "12": 1_530}     # thousand boardings 2024
    p1 = f"""<h1>Havnby Bus Service Quality 2024</h1>
<p>Havnby public transport authority (fictional). Annual report on punctuality of the urban bus network.</p>
<h2>Key figures</h2>
<p>The network carried {sum(pax.values()):,} thousand boardings in 2024. Punctuality improved on most routes in the second half of
the year, after new bus lanes opened on Strandvej in July. The authority's target is that at least 88% of departures on every route
are on time.</p>
<p>Table 1. Share of departures on time by route and quarter, 2024 (%).</p>
{table(["Route", "Q1", "Q2", "Q3", "Q4", "Boardings 2024 (thousands)"], [(r, *[f"{x:.1f}" for x in v], f"{pax[r]:,}") for r, v in routes.items()])}"""
    p2 = """<h2>Method</h2>
<p>Punctuality is measured at the first stop and at three timing points along each route, using the vehicle location system.
A departure counts as on time when it leaves no more than 1 minute early and no more than 5 minutes late. Cancelled departures
count as not on time. Quarterly values are shares of all measured departures in the quarter.</p>
<p>Route 12 was rerouted between January and March because of bridge works; its first-quarter figure is not comparable with the
other quarters.</p>"""
    r23 = {r: tuple(round(x - rnd.uniform(-2.5, 2.5), 1) for x in v) for r, v in routes.items()}
    pa = f"""<h2>Annex. Punctuality 2023</h2>
<p>Table A1. Share of departures on time by route and quarter, 2023 (%), for comparison.</p>
{table(["Route", "Q1", "Q2", "Q3", "Q4"], [(r, *[f"{x:.1f}" for x in v]) for r, v in r23.items()])}
<p>Table A2. Average delay at the last timing point, 2024 (minutes): route 1 2.1, route 2 3.4, route 5 1.6, route 7 3.9, route 12 2.8.</p>"""
    s1 = src("havnby_bus_service_quality_2024.pdf", writer=pdf([p1] + filler("buses", 16) + [p2, pa], "Havnby Bus Service Quality 2024"))
    meta = {"title": "Havnby bus service quality 2024", "publisher": "Havnby public transport authority (fictional)", "licence": "CC BY 4.0",
            "issued": "2025-02-14", "next_edition": "2026-02", "contact": "data office", "format": "PDF", "language": "en"}
    s2 = src("havnby_bus_quality_record.json", json.dumps(meta, indent=1))
    S, c, d = [s1, s2], "syn5-buses", "transport"
    ctx = "Use the Havnby bus service quality report and its metadata record. Percentages and percentage points with one decimal unless stated."
    miss = {r: 88 - v[3] for r, v in routes.items() if v[3] < 88}
    worst = max(miss, key=miss.get)
    q(c, d, S, ctx, "Which routes missed the 88% punctuality target in the fourth quarter of 2024, and by how many percentage points did the worst route miss it?", "",
      [rx(r"\b2\b"), rx(r"\b7\b"), num(miss[worst], 1, 0.06)])
    q(c, d, S, ctx, "What was route 7's average punctuality over the four quarters (simple mean), and did it fall in every quarter?", "",
      [num(sum(routes["7"]) / 4, 2, 0.006), yn("Yes")])
    w = sum(routes[r][3] * pax[r] for r in routes) / sum(pax.values())
    q(c, d, S, ctx, "Using the 2024 boardings as weights, what was the network-wide punctuality in the fourth quarter? Give two decimals.", "", [num(w, 2, 0.006)])
    q(c, d, S, ctx, "Route 12 went from 82.3% to 88.6% between Q1 and Q4. Can we present this as an improvement of 6.3 percentage points? Explain.", "",
      [yn("No"), rx(r"(?i)rerout|bridge|not comparable")])
    q(c, d, S, ctx, "When does a departure count as on time, and how are cancelled departures treated?", "", [rx(r"(?i)1 minute early|one minute early"), rx(r"(?i)5 minutes late|five minutes late"), rx(r"(?i)not on time|late|count against")])
    q(c, d, S, ctx, "Under which licence is the report published, and when is the next edition expected?", "", [st("CC BY 4.0"), rx(r"(?i)2026-02|February 2026")])


# ================================================================================================ 3 urban forest strategy (HTML) + canopy annex (PDF)
def trees():
    planted = {2021: 2_640, 2022: 3_115, 2023: 2_870, 2024: 3_390}
    dist = [("Centrum", 412.0, 61.8), ("Noordoever", 655.5, 189.4), ("Westpolder", 1_204.0, 228.8), ("Heidepark", 538.2, 177.6), ("Zuidhaven", 389.6, 42.9),
            ("Oostbroek", 702.3, 186.1)]
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Groenstad Urban Forest Strategy 2025-2035</title></head><body>
<h1>Groenstad Urban Forest Strategy 2025-2035 (fictional)</h1>
<h2>1. Ambition</h2>
<p>Groenstad wants every district to reach a tree canopy cover of at least 25% of its land area by 2035. To get there the city will plant
at least 3,000 trees per year on public land, prioritising the districts with the least canopy. Canopy cover per district is given in
Annex A (separate document).</p>
<h2>2. Planting so far</h2>
<p>Trees planted on public land by the city:</p>
<table><tr><th>Year</th><th>Trees planted</th></tr>{"".join(f"<tr><td>{y}</td><td>{n:,}</td></tr>" for y, n in planted.items())}</table>
<p>Trees planted by residents through the subsidy scheme are not included in these figures.</p>
<h2>3. Definitions</h2>
<p>Canopy cover is the area covered by tree crowns seen from above, measured from 2024 aerial images (25 cm resolution).
Land area excludes open water.</p>
</body></html>"""
    s1 = src("groenstad_urban_forest_strategy_2025_2035.html", html)
    ann = f"""<h1>Annex A. Canopy cover by district, 2024</h1>
<p>Land area and canopy area in hectares (ha). Source: aerial image classification, summer 2024.</p>
{table(["District", "Land area (ha)", "Canopy (ha)"], [(n, f"{a:,.1f}", f"{c:.1f}") for n, a, c in dist])}
<p class="fn">Land area excludes open water. Canopy on private gardens is included.</p>"""
    ann2 = f"""<h2>Annex A2. Canopy cover by district, 2019 (earlier survey, 50 cm images)</h2>
{table(["District", "Land area (ha)", "Canopy (ha)"], [(n, f"{a:,.1f}", f"{c * 0.93:.1f}") for n, a, c in dist])}
<p class="fn">The 2019 survey used coarser images and is not directly comparable with 2024.</p>"""
    s2 = src("groenstad_annex_a_canopy_2024.pdf", writer=pdf([ann] + filler("trees", 12) + [ann2], "Groenstad Urban Forest Strategy - Annex A"))
    S, c, d = [s1, s2], "syn5-trees", "urban_greenery"
    ctx = "Use the Groenstad urban forest strategy and its Annex A. Canopy cover as a percentage of land area, two decimals."
    below = [n for n, a, cc in dist if 100 * cc / a < 25]
    q(c, d, S, ctx, "Which districts are below the 25% canopy target, and how many are there?", "", [num(len(below), 0)] + [st(n) for n in below])
    q(c, d, S, ctx, "What is the canopy cover of Zuidhaven, and how many more hectares of canopy would it need to reach 25%?", "",
      [num(100 * 42.9 / 389.6), num(0.25 * 389.6 - 42.9, 1, 0.06)])
    A, Cc = sum(a for _, a, _ in dist), sum(cc for *_, cc in dist)
    q(c, d, S, ctx, "What is the canopy cover of the city as a whole (all six districts together)?", "", [num(100 * Cc / A)])
    avg = sum(planted.values()) / len(planted)
    q(c, d, S, ctx, "Did the city plant at least 3,000 trees per year on average from 2021 to 2024? Give the average and the total.", "",
      [yn("No"), num(avg, 1, 0.06), num(sum(planted.values()), 0)])
    q(c, d, S, ctx, "Do the planting figures include trees planted by residents with a city subsidy?", "", [yn("No")])
    best = max(dist, key=lambda x: x[2] / x[1])
    q(c, d, S, ctx, "Which district has the highest canopy cover, and what is it?", "", [st(best[0]), num(100 * best[2] / best[1])])


# ================================================================================================ 4 energy benchmarking of municipal buildings (PDF)
def bench():
    b = [("Town hall", "office", 8_450, 612.0, 845.0, ""), ("Library Noord", "library", 2_310, 168.5, 301.2, ""), ("School De Linde", "school", 4_120, 205.3, 512.8, ""),
         ("School Het Anker", "school", 3_680, 241.9, 498.1, ""), ("School Zonneveld", "school", 2_950, 119.4, 471.6, "*"),
         ("Sports hall Oost", "sport", 3_200, 288.7, 640.0, ""), ("Depot West", "depot", 5_600, 402.2, 388.4, "")]
    eui = {n: 1000 * (e + h) / a for n, t, a, e, h, s in b}
    p1 = f"""<h1>Municipal Building Energy Benchmark 2023</h1>
<p>Kessel municipality (fictional), facilities department, June 2024.</p>
<p>This benchmark compares the energy use of the municipality's seven largest buildings. The energy use intensity (EUI) is the
annual electricity and heat use divided by the gross floor area, in kWh per square metre.</p>
<p>Table 1. Floor area and energy use, 2023.</p>
{table(["Building", "Type", "Gross floor area (m2)", "Electricity (MWh)", "Heat (MWh)"], [(n + s, t, f"{a:,}", f"{e:.1f}", f"{h:.1f}") for n, t, a, e, h, s in b])}
<p class="fn">* Less than 12 months of metered data (new heat meter installed in March 2023). Buildings marked * are not ranked.</p>"""
    p2 = """<h2>Ranking rules</h2>
<p>Buildings are ranked within their type by EUI, lowest first. Heat is the metered district-heat delivery; electricity is the
grid consumption; on-site solar generation is not subtracted. Buildings marked with an asterisk are shown in Table 1
for completeness but are excluded from the rankings and from the averages.</p>"""
    pa = f"""<h2>Annex. Benchmark 2022</h2>
<p>Table A1. Floor area and energy use, 2022 (previous benchmark).</p>
{table(["Building", "Gross floor area (m2)", "Electricity (MWh)", "Heat (MWh)"], [(n, f"{a:,}", f"{e * 1.04:.1f}", f"{h * 1.09:.1f}") for n, t, a, e, h, s_ in b])}"""
    s = src("kessel_building_energy_benchmark_2023.pdf", writer=pdf([p1] + filler("bench", 16) + [p2, pa], "Kessel Municipal Building Energy Benchmark 2023"))
    S, c, d = [s], "syn5-bench", "buildings_energy"
    ctx = "Use the Kessel building energy benchmark. EUI in kWh per m2 with one decimal."
    q(c, d, S, ctx, "What is the EUI of Library Noord?", "", [num(eui["Library Noord"], 1, 0.06)])
    ranked = [n for n, t, a, e, h, s in b if t == "school" and not s]
    hi = max(ranked, key=eui.get)
    q(c, d, S, ctx, "Which ranked school has the highest EUI, and what is it?", "", [st(hi), num(eui[hi], 1, 0.06)])
    q(c, d, S, ctx, "Is School Zonneveld included in the school ranking? Why or why not?", "", [yn("No"), rx(r"(?i)12 months|heat meter|asterisk|\*|not ranked|incomplete")])
    tot_h = sum(h for *_, h, s in b)
    tot = sum(e + h for *_, e, h, s in b)
    q(c, d, S, ctx, "What was the total heat use of all seven buildings in MWh, and what share of their total energy use was heat? Share in percent with two decimals.", "",
      [num(tot_h, 1, 0.06), num(100 * tot_h / tot, 2, 0.006)])
    q(c, d, S, ctx, "Is the electricity use of the buildings reported net of on-site solar generation?", "", [yn("No"), rx(r"(?i)not subtracted|grid|gross")])


def main():
    for fn in (climate, buses, trees, bench):
        fn()
        print(fn.__name__, "questions so far:", len(M.QS))
    with open(OUT / "AllSynthManifest.csv", newline="", encoding="utf-8") as f:
        first = [r for r in csv.DictReader(f) if r["Source_ID"] not in {m["Source_ID"] for m in M.MAN}]
    with open(OUT / "AllSynthManifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(M.MAN[0]))
        w.writeheader()
        w.writerows(first + M.MAN)
    with open(ROOT / "cache" / "dev" / "Synth5.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(M.QS[0]))
        w.writeheader()
        w.writerows(M.QS)
    print(len(M.MAN), "new sources,", len(M.QS), "questions")


if __name__ == "__main__":
    main()
