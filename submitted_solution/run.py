"""Batch runner: answers every question in a CSV (Train or Test) and writes a validated submission.

Usage:
  python run.py --split test  --out ../submissions/sub_v1.md      # full Test run (resumable)
  python run.py --split train --limit 9                            # development check on Train
"""
from __future__ import annotations

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from collections import OrderedDict
from pathlib import Path

import common as C
import llm
from agent import answer_question
from executor import Executor

csv.field_size_limit(10**9)


def read_rows(split: str) -> list[dict]:
    fn = {"test": C.ROOT / "Test.csv", "train": C.ROOT / "Train.csv", "dev": C.CACHE_DIR / "dev" / "DevQuestions.csv",
          "hard": C.CACHE_DIR / "dev" / "DevHard.csv"}[split]
    with open(fn, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


SID_RE = re.compile(r"^SRC_[0-9a-f]{12}$")
# Submission text styles (all keep the template structure; they differ only in characters and length):
#   plain   : UTF-8 text, pipes inside claims -> ';', one-paragraph answers
#   safe    : plain + ASCII-only text without Markdown/JSON-special characters (quotes, braces, tags, ...)
#   compact : safe + answers cut at a sentence boundary and fewer, shorter evidence lines
STYLES = {
    "plain":   {"ascii": False, "answer_chars": None, "lines": 6, "loc_chars": 160, "claim_chars": 240},
    "safe":    {"ascii": True,  "answer_chars": None, "lines": 5, "loc_chars": 160, "claim_chars": 200},
    "compact": {"ascii": True,  "answer_chars": 600,  "lines": 3, "loc_chars": 120, "claim_chars": 150},
}
MAX_EVIDENCE_LINES = STYLES["plain"]["lines"]
MAX_LOCATOR_CHARS = STYLES["plain"]["loc_chars"]
MAX_CLAIM_CHARS = STYLES["plain"]["claim_chars"]

ASCII_MAP = {
    "—": "-", "–": "-", "−": "-", "‐": "-", "‑": "-", "‒": "-",
    "‘": "'", "’": "'", "‚": "'", "“": "'", "”": "'", "„": "'", "«": "'", "»": "'",
    "×": "x", "⨯": "x", "÷": "/", "·": "-", "•": "-", "…": "...",
    "→": " to ", "←": " from ", "≤": " at most ", "≥": " at least ", "≈": " approx. ",
    "≠": " not equal to ", "±": " +/- ", "°": " deg", "€": "EUR ", "£": "GBP ",
    "©": "(c)", "®": "(R)", "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "ø": "o",
    "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "µ": "u", "½": "1/2",
}
GREEK_LATIN = dict(zip("αβγδεζηθικλμνξοπρσςτυφχψω",
                       ["a", "v", "g", "d", "e", "z", "i", "th", "i", "k", "l", "m", "n", "x", "o", "p", "r", "s", "s",
                        "t", "y", "f", "ch", "ps", "o"]))


def _greek_run(m: re.Match) -> str:
    run = unicodedata.normalize("NFKD", m.group(0))
    run = "".join(c for c in run if not unicodedata.combining(c))
    if len(run) == 1:  # a lone symbol such as lambda or pi: spell its name, spaced only from letters/digits
        name = unicodedata.name(run, "")
        word = name.split("LETTER ")[-1].lower() if "LETTER " in name else ""
        before = m.string[m.start() - 1] if m.start() > 0 else " "
        after = m.string[m.end()] if m.end() < len(m.string) else " "
        return (" " if before.isalnum() else "") + word + (" " if after.isalnum() else "")
    out = "".join(GREEK_LATIN.get(c.lower(), "") for c in run)
    return out[:1].upper() + out[1:] if run[:1].isupper() else out


def to_ascii(s: str) -> str:
    s = "".join(ASCII_MAP.get(c, c) for c in s)
    s = re.sub(r"[Ͱ-Ͽἀ-῿]+", _greek_run, s)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if ord(c) < 128 and not unicodedata.combining(c))


def safe_chars(s: str) -> str:
    """ASCII text without characters that Markdown, HTML or JSON handling could treat specially."""
    s = to_ascii(s)
    s = re.sub(r"</?[A-Za-z][^<>]{0,300}>", " ", s)                  # markup tags copied from sources
    s = re.sub(r"US\$\s*", "USD ", s)
    s = re.sub(r"\$\s*(?=\d)", "USD ", s)
    s = re.sub(r"(?<=\d)\s*\$", " USD", s)
    s = re.sub(r"(?<=\d)\s*\*\s*(?=\d)", " x ", s)
    s = re.sub(r"~\s*(?=\d)", "about ", s)
    for a, b in (("<=", " at most "), (">=", " at least "), ("->", " to "), ("=>", " so "), ("<", " less than "),
                 (">", " more than "), ('"', "'"), ("`", "'"), ("{", "("), ("}", ")"),
                 ("\\", "/"), ("|", "/"), ("#", "No. "), ("*", ""), ("~", ""), ("^", ""), ("$", "")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


def cut_sentences(s: str, n: int | None) -> str:
    if not n or len(s) <= n:
        return s
    out = ""
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9'(])", s):
        if len(out) + len(sent) + 1 > n:
            break
        out = (out + " " + sent).strip()
    return out or shorten(s, n)


def clean_line(s: str) -> str:
    """One plain line: NFC text without control, format (soft hyphen, zero-width), private-use or
    line-separator characters, all whitespace collapsed to single spaces."""
    s = unicodedata.normalize("NFC", str(s or ""))
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat in ("Zs", "Zl", "Zp") or ch in "\t\n\r\v\f\x85":
            out.append(" ")
        elif cat in ("Cc", "Cf", "Co", "Cs"):
            continue
        else:
            out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def shorten(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    cut = s[: n - 3]
    if " " in cut[n // 2:]:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:") + "..."


def format_answer(answer: str, style: str = "plain") -> str:
    """Single paragraph; no Markdown headings that a section parser could mistake for structure."""
    cfg = STYLES[style]
    ans = clean_line(answer)
    if cfg["ascii"]:
        ans = safe_chars(ans)
    ans = re.sub(r"#{2,}", "", ans)
    ans = re.sub(r"^[^A-Za-z0-9'(À-￿]+", "", ans).strip()
    # "1. ..." / "1) ..." at the start makes Markdown parsers read the answer as a numbered list
    # instead of a paragraph; write a leading enumerator as "(1) ..." so the answer stays plain text (mid-text numbers are harmless)
    ans = re.sub(r"^(\d{1,9})[.)]\s+", r"(\1) ", ans)
    ans = cut_sentences(ans, cfg["answer_chars"])
    return ans or "The supplied sources were not sufficient to determine this."


def tidy_dump(s: str) -> str:
    """Make raw data dumps in evidence readable: no empty brackets/quotes or long punctuation runs."""
    s = re.sub(r"([-=_*~.#+])\1{2,}", r"\1", s)            # ----- or ===== -> single char
    s = re.sub(r"\[\s*\]|\{\s*\}|\(\s*\)", "none", s)   # empty list/dict/tuple
    s = re.sub(r"'{3,}", "'", s)
    s = re.sub(r"(?<![A-Za-z])''(?![A-Za-z])", "(blank)", s)  # empty quoted string
    s = re.sub(r"\bnan\b|\bNaN\b", "null", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ;,")
    return s


def format_evidence(items: list, allowed: list[str], style: str = "plain") -> list[str]:
    """Each line is exactly 'SOURCE_ID | locator | supported claim' (two separators, as in the template).
    Pipes inside a locator or claim (table-row renders) become semicolons; only the question's own
    Source_IDs are kept; mostly-numeric dumps are dropped when better lines exist."""
    cfg = STYLES[style]
    fix = safe_chars if cfg["ascii"] else (lambda x: x)
    lines, seen = [], set()
    for e in items or []:
        parts = [clean_line(p) for p in str(e).split("|")]
        sid = parts[0]
        if not SID_RE.match(sid) or (allowed and sid not in allowed):
            continue
        loc = shorten(tidy_dump(fix(parts[1] if len(parts) > 1 else "")), cfg["loc_chars"]) or "source file"
        claim = shorten(tidy_dump(fix("; ".join(p for p in parts[2:] if p))), cfg["claim_chars"]) or "value used in the answer"
        line = f"{sid} | {loc} | {claim}"
        if line not in seen:
            seen.add(line)
            lines.append(line)
    def wordy(line):
        claim = line.split(" | ", 2)[2]
        chars = [c for c in claim if not c.isspace()]
        return bool(chars) and sum(c.isalpha() for c in chars) / len(chars) >= 0.15
    good = [l for l in lines if wordy(l)]
    lines = (good or lines)[:cfg["lines"]]
    if not lines and allowed:
        lines = [f"{allowed[0]} | {C.src_name(allowed[0])} | file consulted for this question"]
    return lines


def write_submission(rows: list[dict], preds: dict, out: Path, style: str = "plain"):
    template_ids = re.findall(r"^## (.+)$", (C.ROOT / "SampleSubmission.md").read_text(encoding="utf-8"), re.M)
    ids = [r["ID"] for r in rows]
    assert set(ids) == set(template_ids), "Test IDs differ from SampleSubmission.md"
    allowed = {r["ID"]: json.loads(r["Source_IDs"]) for r in rows}
    chunks = ["# Submission\n"]
    for qid in template_ids:
        p = preds.get(qid) or {"answer": "", "evidence": []}
        ans = format_answer(p.get("answer", ""), style)
        ev = format_evidence(p.get("evidence", []), allowed[qid], style)
        assert ev and all(l.count("|") == 2 for l in ev), qid
        if STYLES[style]["ascii"]:
            assert (ans + "".join(ev)).isascii(), qid
        chunks.append(f"\n## {qid}\n\n{ans}\n\n### Evidence\n" + "\n".join("- " + e for e in ev) + "\n")
    text = "".join(chunks)
    assert re.findall(r"^## (.+)$", text, re.M) == template_ids
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--run", default="v1", help="name of the results cache folder")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--think", action="store_true", help="enable thinking for the code-writing call")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--agent", default="v1", choices=["v1", "v2", "v3"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--style", default="safe", choices=sorted(STYLES), help="submission text style (see STYLES)")
    args = ap.parse_args()

    rows = read_rows(args.split)
    if args.ids:
        rows = [r for r in rows if r["ID"] in set(args.ids)]
    # group by case so data caches are reused, keep stable order
    cases = OrderedDict()
    for r in rows:
        cases.setdefault(r["Case_ID"], []).append(r)
    ordered = [r for i, rs in enumerate(cases.values()) if i % args.nshards == args.shard for r in rs][: args.limit]

    res_dir = C.CACHE_DIR / "runs" / args.run / args.split
    res_dir.mkdir(parents=True, exist_ok=True)
    n_params = llm.model_parameter_count()
    assert n_params <= 3_000_000_000, f"model too large: {n_params}"
    meta = {"model": llm.MODEL, "parameter_count": n_params, "seed": llm.SEED, "think_code": args.think, "agent": args.agent, "index": C.INDEX_TAG}
    try:
        meta["ollama_version"] = llm._api("/api/version").get("version")
        meta["model_digest"] = next((m.get("digest") for m in llm._api("/api/tags").get("models", []) if m.get("name") == llm.MODEL), None)
    except Exception:
        pass
    (res_dir / "_meta.json").write_text(json.dumps(meta, indent=1))
    print("model", meta, flush=True)

    ex = Executor()
    last_case = None
    t_start = time.time()
    for i, r in enumerate(ordered):
        fp = res_dir / f"{r['ID']}.json"
        if fp.exists() and not args.redo:
            continue
        sids = json.loads(r["Source_IDs"])
        if r["Case_ID"] != last_case:
            ex.reset(clear_cache=True, sids=sids)
            last_case = r["Case_ID"]
        else:
            ex.reset(sids=sids)
        t0 = time.time()
        try:
            if args.agent == "v2":
                import agent2
                out = agent2.answer_question(r, ex)
            elif args.agent == "v3":
                import agent3
                out = agent3.answer_question(r, ex)
            else:
                out = answer_question(r, ex, think_code=args.think)
        except Exception as e:  # keep going; record the failure
            import traceback
            traceback.print_exc()
            out = {"answer": "", "evidence": [], "trace": {"error": repr(e)}}
        out["seconds"] = round(time.time() - t0, 1)
        fp.write_text(json.dumps(out, ensure_ascii=False, default=str, indent=1))
        tr = out.get("trace", {})
        ncalls = tr.get("n_calls", tr.get("calls"))
        print(f"[{i+1}/{len(ordered)}] {r['ID'][:8]} {r['Domain'][:9]} calls={ncalls if not isinstance(ncalls, list) else len(ncalls)} tok={tr.get('gen_tokens')} "
              f"{out['seconds']}s | {out['answer'][:110]!r}", flush=True)
    ex.close()
    print(f"done in {time.time() - t_start:.0f}s", flush=True)

    preds = {}
    for r in read_rows(args.split):
        fp = res_dir / f"{r['ID']}.json"
        if fp.exists():
            preds[r["ID"]] = json.loads(fp.read_text())
    if args.split == "test" and args.out:
        p = write_submission(read_rows("test"), preds, Path(args.out), args.style)
        print("submission written:", p, "answered:", sum(1 for v in preds.values() if v.get("answer")), "/ 600")


if __name__ == "__main__":
    main()
