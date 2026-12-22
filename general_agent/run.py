"""Batch runner: answers every question of a split and writes the submission file (one command, resumable, deterministic seeds).

  python run.py --split test --run final --out ../submissions/sub.md [--shard k --nshards n]
  python run.py --split hard --run dev1            # development splits (Train sources / synthetic packs only)
"""
from __future__ import annotations

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import json
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import common as C
import llm
import submission
from executor import Executor

csv.field_size_limit(10**9)
SPLITS = {"test": C.ROOT / "Test.csv", "train": C.ROOT / "Train.csv", "dev": C.CACHE_DIR / "dev" / "DevQuestions.csv",
          "hard": C.CACHE_DIR / "dev" / "DevHard.csv", "synth": C.CACHE_DIR / "dev" / "Synth.csv", "synth2": C.CACHE_DIR / "dev" / "Synth2.csv", "synth3": C.CACHE_DIR / "dev" / "Synth3.csv", "synth4": C.CACHE_DIR / "dev" / "Synth4.csv", "synth5": C.CACHE_DIR / "dev" / "Synth5.csv"}


def read_rows(split: str) -> list:
    with open(SPLITS[split], newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=sorted(SPLITS))
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    import agent
    rows = read_rows(a.split)
    if a.ids:
        rows = [r for r in rows if r["ID"] in set(a.ids) or r["ID"][:8] in set(a.ids)]
    cases = OrderedDict()
    for r in rows:
        cases.setdefault((r["Case_ID"], r["Source_IDs"]), []).append(r)
    # whole cases go to one shard (their sources stay loaded); sizes are balanced greedily
    loads = [0] * a.nshards
    mine = []
    for key, rs in sorted(cases.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        k = loads.index(min(loads))
        loads[k] += len(rs)
        if k == a.shard:
            mine += rs
    mine = mine[: a.limit] if a.limit is not None else mine
    res = C.CACHE_DIR / "runs" / a.run / a.split
    res.mkdir(parents=True, exist_ok=True)
    meta = llm.model_info()
    assert meta["parameter_count"] <= 3_000_000_000, meta
    meta.update(seed=llm.SEED, num_ctx=llm.NUM_CTX, settings={k: v for k, v in os.environ.items() if k.startswith("MQA_")})
    try:
        meta["ollama_version"] = llm._api("/api/version").get("version")
        meta["digest"] = next((m.get("digest") for m in llm._api("/api/tags").get("models", []) if m.get("name") == llm.MODEL), None)
    except Exception:
        pass
    (res / "_meta.json").write_text(json.dumps(meta, indent=1))
    print("model", meta, flush=True)
    ex, last, t0 = Executor(), None, time.time()
    for i, r in enumerate(mine):
        fp = res / f"{r['ID']}.json"
        if fp.exists() and not a.redo:
            continue
        t = time.time()
        if r["Source_IDs"] != last:
            ex.reset(json.loads(r["Source_IDs"]), clear=True, context=r["Context"])
            last = r["Source_IDs"]
        try:
            o = agent.answer_question(r, ex)
        except Exception as e:
            traceback.print_exc()
            o = {"answer": "", "evidence": [], "trace": {"error": repr(e)}}
        o["seconds"] = round(time.time() - t, 1)
        fp.write_text(json.dumps(o, ensure_ascii=False, default=str, indent=1))
        tr = o["trace"]
        print(f"[{i + 1}/{len(mine)}] {r['ID'][:8]} {r['Domain'][:9]} calls={tr.get('n_calls')} tok={tr.get('gen_tokens')} {o['seconds']}s | {o['answer'][:120]!r}", flush=True)
    ex.close()
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    if a.out:
        preds = {r["ID"]: json.loads((res / f"{r['ID']}.json").read_text()) for r in read_rows(a.split) if (res / f"{r['ID']}.json").exists()}
        p = submission.write(read_rows(a.split), preds, Path(a.out))
        print("submission written:", p, "answered:", sum(1 for v in preds.values() if v.get("answer")), flush=True)


if __name__ == "__main__":
    main()
