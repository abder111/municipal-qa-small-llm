"""Element-level check for development splits (Train-source and synthetic questions): share of the required elements
found in each answer (numbers within tolerance, strings, regexes, yes/no verdicts), averaged over questions."""
import csv
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

NUM = re.compile(r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?")


def numbers(t):
    out = []
    for m in NUM.findall(t.replace("−", "-")):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def hit(el, ans):
    t, v = el["t"], el["v"]
    if t == "num":
        return any(abs(x - v) <= el["tol"] or abs(abs(x) - abs(v)) <= el["tol"] and v < 0 for x in numbers(ans))
    if t == "str":
        return any(a.lower() in ans.lower() for a in v.split("|"))
    if t == "re":
        return re.search(v, ans, re.I) is not None
    if t == "yn":
        vs = re.findall(r"\b(Yes|No)\b", ans)
        return v in vs and (v == "No" or "No" not in vs[:1])
    raise ValueError(t)


def main(run, split, verbose=False):
    fn = {"hard": "DevHard.csv", "synth": "Synth.csv", "synth2": "Synth2.csv", "synth3": "Synth3.csv", "synth4": "Synth4.csv", "synth5": "Synth5.csv"}[split]
    rows = list(csv.DictReader(open(C.CACHE_DIR / "dev" / fn, encoding="utf-8")))
    per, scores = defaultdict(list), []
    tok, calls = [], []
    for r in rows:
        fp = C.CACHE_DIR / "runs" / run / split / f"{r['ID']}.json"
        if not fp.exists():
            continue
        o = json.loads(fp.read_text())
        ans = o.get("answer", "")
        req = json.loads(r["Required"])
        hits = [hit(e, ans) for e in req]
        sc = sum(hits) / len(hits)
        scores.append(sc)
        per[r["Domain"] if split == "hard" else r["Case_ID"]].append(sc)
        tok.append(o.get("trace", {}).get("gen_tokens") or 0)
        calls.append(o.get("trace", {}).get("n_calls") or 0)
        if verbose and sc < 1:
            miss = [e["v"] for e, h in zip(req, hits) if not h]
            print(f"{sc:.2f} {r['ID'][:8]} {r['Question'][:150]!r}\n      miss={miss}\n      ans={ans[:330]!r}")
    d = {k: round(sum(x) / len(x), 3) for k, x in per.items()}
    n = max(len(scores), 1)
    print(f"RUN {run}/{split}: {sum(scores) / n:.3f} over {len(scores)} | full marks {sum(s == 1 for s in scores)} | mean {sum(tok) / n:.0f} tokens, max {max(tok or [0])}, mean {sum(calls) / n:.1f} calls, max {max(calls or [0])} | {d}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "-v" in sys.argv)
