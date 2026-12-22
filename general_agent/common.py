"""Shared paths, manifest access and robust file readers (no generative models here)."""
from __future__ import annotations

import csv
import io
import json
import os
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(os.environ.get("MQA_ROOT", Path(__file__).resolve().parent.parent))
SOURCES_DIR = ROOT / "sources"
CACHE_DIR = ROOT / "cache"
INDEX_TAG = os.environ.get("MQA_INDEX", "")
CARDS_DIR = CACHE_DIR / ("cards" + (f"_{INDEX_TAG}" if INDEX_TAG else ""))
CHUNKS_PATH = CACHE_DIR / ("chunks" + (f"_{INDEX_TAG}" if INDEX_TAG else "") + ".jsonl")

csv.field_size_limit(10**9)

DOC_EXT = {".md", ".txt", ".html", ".htm", ".pdf", ".docx", ".xml", ".xsd"}
GTFS_TABLES = {"agency", "stops", "routes", "trips", "stop_times", "calendar", "calendar_dates",
               "shapes", "pathways", "levels", "transfers", "frequencies", "fare_attributes",
               "fare_rules", "feed_info"}


@lru_cache(maxsize=1)
def manifest() -> dict:
    with open(ROOT / "SourceManifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    extra = os.environ.get("MQA_EXTRA_MANIFEST")            # development only: synthetic sources
    if extra and Path(extra).exists():
        with open(extra, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return {r["Source_ID"]: r for r in rows}


def src_path(sid: str) -> Path:
    item = manifest()[sid]
    p = ROOT / item["File"]
    if not p.exists():
        p = SOURCES_DIR / Path(item["File"]).name
    return p


def src_name(sid: str) -> str:
    return manifest()[sid]["Original_File"]


def src_ext(sid: str) -> str:
    return Path(src_name(sid)).suffix.lower()


def read_csv_rows(path, n=None):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return [row for _, row in zip(range(n or 10**12), r)]


# ---------------------------------------------------------------- text decoding
def decode_bytes(raw: bytes) -> tuple[str, str]:
    """Decode bytes, stripping any number of UTF-8 BOMs. Returns (text, encoding)."""
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    while txt.startswith("﻿"):
        txt = txt[1:]
    return txt, enc


def read_text(path) -> str:
    return decode_bytes(Path(path).read_bytes())[0]


def sniff_delimiter(sample: str) -> str:
    first = sample.split("\n", 1)[0]
    counts = {d: first.count(d) for d in [",", ";", "\t", "|"]}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def is_gtfs_name(name: str) -> bool:
    return Path(name).stem in GTFS_TABLES and Path(name).suffix.lower() == ".txt"


def looks_tabular_txt(path) -> bool:
    """A .txt counts as a table when it is a GTFS table or has a consistent delimiter header."""
    name = Path(path).name.split("__", 1)[-1]
    if is_gtfs_name(name):
        return True
    return False


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def jdump(o) -> str:
    return json.dumps(o, ensure_ascii=False, default=str)
