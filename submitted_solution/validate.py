"""Validate a submission Markdown file against SampleSubmission.md and report run budget compliance.

Usage: python validate.py ../submissions/sub_v2a.md [run_name]"""
import csv
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main(path, run=None):
    text = open(path, encoding="utf-8").read()
    tmpl = re.findall(r"^## (.+)$", (C.ROOT / "SampleSubmission.md").read_text(encoding="utf-8"), re.M)
    ids = re.findall(r"^## (.+)$", text, re.M)
    problems = []
    if ids != tmpl:
        problems.append(f"ID list/order differs from template ({len(ids)} vs {len(tmpl)})")
    if not text.startswith("# Submission"):
        problems.append("missing '# Submission' header")
    sections = re.split(r"^## .+$", text, flags=re.M)[1:]
    known = set(C.manifest())
    with open(C.ROOT / "Test.csv", newline="", encoding="utf-8") as f:
        qsrc = {r["ID"]: set(json.loads(r["Source_IDs"])) for r in csv.DictReader(f)}
    empty, no_ev, bad_src, not_in_q, bad_pipes, bad_lines, multi_par, odd_chars, md_block = 0, 0, 0, 0, 0, 0, 0, 0, 0
    for qid, sec in zip(ids, sections):
        parts = sec.split("### Evidence")
        if len(parts) != 2:
            problems.append(f"{qid}: '### Evidence' appears {len(parts) - 1} times")
        ans = parts[0].strip()
        if not ans:
            empty += 1
        if "\n" in ans:
            multi_par += 1
        # answer must render as a plain paragraph: no list item, quote, indented code or setext underline
        if re.match(r"(\d{1,9}[.)]|[-+*])(\s|$)|>|\s|(=+|-+)\s*$", ans):
            md_block += 1
        body = [l for l in (parts[1].split("\n") if len(parts) > 1 else []) if l.strip()]
        ev = [l for l in body if l.startswith("- ")]
        bad_lines += len(body) - len(ev)
        if not ev:
            no_ev += 1
        for l in ev:
            if l.count("|") != 2:
                bad_pipes += 1
            sid = l[2:].split("|")[0].strip()
            if sid not in known:
                bad_src += 1
            elif sid not in qsrc.get(qid, set()):
                not_in_q += 1
    for ch in text:
        if ch != "\n" and unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cs", "Zl", "Zp"):
            odd_chars += 1
    print(f"sections={len(ids)} empty_answers={empty} without_evidence={no_ev} evidence_lines_with_unknown_source={bad_src}")
    print(f"evidence_lines_not_in_question_sources={not_in_q} evidence_lines_without_exactly_2_pipes={bad_pipes} "
          f"non_bullet_lines_in_evidence={bad_lines} multi_line_answers={multi_par} control_or_format_chars={odd_chars} "
          f"lines_split_mismatch={len(text.split(chr(10))) - 1 - len(text.splitlines())} CR={text.count(chr(13))}")
    risky = {c: text.count(c) for c in '"`{}<>\\$*~^' if text.count(c)}
    print(f"non_ascii_chars={sum(1 for c in text if ord(c) > 127)} markdown_or_json_special_chars={risky or 0} "
          f"bytes={len(text.encode('utf-8'))} max_section_chars={max(len(s) for s in sections)} "
          f"answers_parsed_as_markdown_block={md_block}")
    if bad_src or bad_pipes or bad_lines or odd_chars or md_block or "\r" in text:
        problems.append("evidence/character format issues")
    if run:
        rd = C.CACHE_DIR / "runs" / run / "test"
        calls, toks = [], []
        for f in rd.glob("*.json"):
            if f.name.startswith("_"):
                continue
            tr = json.loads(f.read_text()).get("trace", {})
            log = tr.get("log", [])
            calls.append(len(log))
            toks.append(sum(int(x.get("gen_tokens") or 0) for x in log))
        if calls:
            print(f"budget: questions={len(calls)} max_calls={max(calls)} (limit 15) max_generated_tokens={max(toks)} (limit 12000) "
                  f"mean_calls={sum(calls)/len(calls):.1f} mean_tokens={sum(toks)/len(toks):.0f}")
            if max(calls) > 15 or max(toks) > 12000:
                problems.append("BUDGET LIMIT EXCEEDED")
    print("OK" if not problems else "PROBLEMS: " + "; ".join(problems))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
