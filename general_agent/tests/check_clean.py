"""Compliance scan: the pipeline code must not contain Test-specific material.

Checks every .py/.md file of the solution for
  1. Test question IDs, Case_IDs and Source_IDs, and original file names of Test sources;
  2. word runs (6 consecutive words, at least 3 of them content words) copied from Test questions or contexts;
  3. string literals that contain distinctive Test words: words that occur in Test questions/contexts/file names but in
     none of the Train questions, the Train source texts, the challenge's public guide wording or a general word list.
Source_IDs and file names of the TRAIN sets are allowed (development code uses them).

Usage: python tests/check_clean.py [folder]      exit code 1 when a hard violation (1 or 2) is found
"""
from __future__ import annotations

import ast
import csv
import io
import json
import re
import sys
import tokenize
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FOLDER = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
csv.field_size_limit(10**9)
WORD = re.compile(r"[A-Za-z][A-Za-z'\-]+|\d+(?:\.\d+)?")
N = 6


def rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def words(s):
    return [w.lower() for w in WORD.findall(s)]


FUNC = set("""a an the of and or to in on for by with from at as is are was were be been it its this that these those what which who how many much do does did
can could should would we i you our my me your their there here than then into about over under between per give use using also any all each both same just not
no yes if so only one two has have had does share percentage percent number count total records record value values""".split())


def copied(g):
    return sum(1 for w in g if w not in FUNC and not w.isdigit()) >= 3


def literals(path: Path):
    """String literals (docstrings and comments included) with line numbers."""
    src = path.read_text(encoding="utf-8")
    if path.suffix != ".py":
        for i, l in enumerate(src.splitlines(), 1):
            yield i, l
        return
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.STRING, tokenize.COMMENT) or tokenize.tok_name[tok.type] == "FSTRING_MIDDLE":
            yield tok.start[0], tok.string


def main():
    test, train = rows(ROOT / "Test.csv"), rows(ROOT / "Train.csv")
    man = rows(ROOT / "SourceManifest.csv")
    test_ids = {r["ID"] for r in test} | {r["ID"][:8] for r in test} | {r["Case_ID"] for r in test if len(r["Case_ID"]) > 10}
    test_sids = {r["Source_ID"] for r in man if r["Source_Set"] == "Test"}
    train_files = {r["Original_File"] for r in man if r["Source_Set"] == "Train"}
    generic = {"readme.md", "sourceguide.md", "sourceguide.txt", "analysis.md", "attribution.txt", "stops.txt", "trips.txt", "routes.txt", "agency.txt",
               "stop_times.txt", "calendar.txt", "calendar_dates.txt", "transfers.txt", "pathways.txt", "levels.txt", "shapes.txt", "feed_info.txt",
               "frequencies.txt", "fare_attributes.txt", "fare_rules.txt", "translations.txt", "networks.txt", "route_networks.txt"}
    test_files = {r["Original_File"] for r in man if r["Source_Set"] == "Test"} - train_files
    test_files = {f for f in test_files if f.lower() not in generic}
    grams = {}
    for r in test:
        for field in ("Question", "Context"):
            w = words(r[field])
            for i in range(len(w) - N + 1):
                grams.setdefault(tuple(w[i:i + N]), r["ID"][:8])
    train_grams = set()
    for r in train:
        for field in ("Question", "Context", "Answer"):
            w = words(r[field])
            train_grams |= {tuple(w[i:i + N]) for i in range(len(w) - N + 1)}
    hard, soft = [], []
    cap = Counter()
    for r in test:
        for m in re.findall(r"(?<![.?!]\s)(?<!^)\b([A-Z][a-zA-Z\-]{3,})\b", r["Question"]):
            cap[m.lower()] += 1
    train_text = " ".join(r["Question"] + " " + r["Context"] + " " + r["Answer"] for r in train).lower()
    common = set(words(train_text))
    try:
        common |= {w.strip().lower() for w in open("/usr/share/dict/words", encoding="utf-8")}
    except OSError:
        pass
    distinctive = {w for w, n in cap.items() if w not in common and not w.isupper()}
    for p in sorted(FOLDER.rglob("*")):
        if p.suffix not in (".py", ".md") or "__pycache__" in p.parts or p.name == "check_clean.py":
            continue
        rel = p.relative_to(FOLDER)
        for line, s in literals(p):
            low = s.lower()
            for t in test_sids:
                if t.lower() in low:
                    hard.append((rel, line, f"Test Source_ID {t}"))
            for t in test_ids:
                if len(t) >= 8 and t.lower() in low and re.search(rf"\b{re.escape(t.lower())}\b", low):
                    hard.append((rel, line, f"Test ID {t}"))
            for f in test_files:
                if len(f) > 6 and f.lower() in low:
                    hard.append((rel, line, f"Test file name {f}"))
            w = words(s)
            hit = next(((g, grams[g]) for i in range(len(w) - N + 1) if (g := tuple(w[i:i + N])) in grams and g not in train_grams and copied(g)), None)
            if hit:
                hard.append((rel, line, f"{N}-word run from Test {hit[1]}: {' '.join(hit[0])}"))
            for x in set(words(s)) & distinctive:
                soft.append((rel, line, x))
    print(f"scanned {FOLDER}")
    print(f"hard violations: {len(hard)}")
    for h in hard[:60]:
        print("  HARD", *h)
    c = Counter(x for _, _, x in soft)
    print(f"distinctive Test words in string literals/comments (review by hand): {len(soft)} occurrences, {len(c)} words")
    for x, n in c.most_common(60):
        locs = [f"{r}:{l}" for r, l, y in soft if y == x][:4]
        print(f"  {x} x{n} {locs}")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
