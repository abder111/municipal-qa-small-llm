"""Retrieval without any generative model: text chunks of the case's own documents, BM25 + multilingual sentence embeddings,
re-ordered by a cross-encoder. Chunks and embeddings are built on demand per source and cached on disk by content hash, so
new sources need no preparation step."""
from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache

import numpy as np

import common as C

EMB_MODEL = os.environ.get("MQA_EMB", "intfloat/multilingual-e5-small")      # MIT, sentence encoder
RERANK_MODEL = os.environ.get("MQA_RERANK", "BAAI/bge-reranker-v2-m3")       # Apache-2.0, cross-encoder (sequence classification)
DEVICE = os.environ.get("MQA_ENC_DEVICE", "cpu")

_TOKEN = re.compile(r"[A-Za-zÀ-ɏЀ-ӿ0-9][A-Za-zÀ-ɏЀ-ӿ0-9_.%/-]*")
STOP = set("""a an the of and or to in on for by with from at as is are was were be been it its this that these
those what which who whom how many much do does did can could should would we i you our my me your their there
here than then into about over under between per vs give tell please use using also any all each both same just
not no yes if so only one two""".split())


def tokens(text: str) -> list:
    out = []
    for t in _TOKEN.findall(text.lower()):
        t = t.strip(".-/")
        if len(t) < 2 or t in STOP:
            continue
        out.append(t)
    return out


def stem(w: str) -> str:
    """Light suffix stripping so that plural/singular and simple verb forms meet in word matching."""
    for suf in ("ies", "es", "s", "ing", "ed"):
        if len(w) > len(suf) + 3 and w.endswith(suf) and not w.endswith("ss"):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def stems(text: str) -> list:
    return [stem(t) for t in tokens(text)]


# ------------------------------------------------------------------------------------------------ models
_M: dict = {}


def encoder():
    if "enc" not in _M:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer
        try:                                                         # cached copy first: no network access is needed at run time
            _M["enc"] = SentenceTransformer(EMB_MODEL, device=DEVICE, local_files_only=True)
        except Exception:
            _M["enc"] = SentenceTransformer(EMB_MODEL, device=DEVICE)
    return _M["enc"]


def embed(texts: list, kind: str = "passage") -> np.ndarray:
    pre = "query: " if kind == "query" else "passage: "
    return np.asarray(encoder().encode([pre + t for t in texts], normalize_embeddings=True, show_progress_bar=False, batch_size=32))


def reranker():
    if "rr" not in _M:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import CrossEncoder
        try:
            _M["rr"] = CrossEncoder(RERANK_MODEL, device=DEVICE, max_length=512, local_files_only=True)
        except Exception:
            _M["rr"] = CrossEncoder(RERANK_MODEL, device=DEVICE, max_length=512)
    return _M["rr"]


def rerank_scores(query: str, texts: list) -> np.ndarray:
    """Relevance scores (0..1) of a cross-encoder; zeros when the model is not installed."""
    if not texts:
        return np.zeros(0)
    try:
        return np.asarray(reranker().predict([(query, t[:1800]) for t in texts], show_progress_bar=False, batch_size=16), dtype=float)
    except Exception:
        return np.zeros(len(texts))


# ------------------------------------------------------------------------------------------------ chunks
def _pieces(text: str, size=1100, overlap=150):
    """Paragraph-aware pieces with the line number where each starts."""
    out, buf, start, line = [], "", 1, 1
    for para in re.split(r"(\n\s*\n)", text):
        if len(buf) + len(para) > size and buf.strip():
            out.append((start, buf.strip()))
            buf = buf[-overlap:]
            start = line
        buf += para
        line += para.count("\n")
        while len(buf) > 1.7 * size:
            cut = buf.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            out.append((start, buf[:cut].strip()))
            buf = buf[max(cut - overlap, 1):]
    if buf.strip():
        out.append((start, buf.strip()))
    return out


def _build(sid: str) -> list:
    import readers as R
    ext, name = C.src_ext(sid), C.src_name(sid)
    out = []
    if ext == ".pdf":
        import workspace as W
        for loc, txt in R._doc_pages(sid):
            for _, t in _pieces(re.sub(r"[ \t]+", " ", txt)):
                out.append({"loc": f"{name}, physical {loc}", "text": t})
        for t in W.pdf_tables(sid):
            rows = "\n".join(" | ".join(r) for r in t["rows"][:40])
            out.append({"loc": f"{name}, physical page {t['page']}, {t['caption'][:60] or 'table'}", "text": f"{t['caption']}\n{rows}"[:1800]})
        return out
    if ext in (".html", ".htm", ".md", ".txt", ".docx"):
        if ext == ".txt" and C.is_gtfs_name(name):
            return []
        for loc, txt in R._doc_pages(sid):
            for ln, t in _pieces(re.sub(r"[ \t]+", " ", txt)):
                out.append({"loc": f"{name}, text line {ln}", "text": t})
        return out
    if ext in (".xlsx", ".ods", ".xls"):
        for sh in R.sheets(sid):
            rows: dict = {}
            for (r, c), (v, t) in sorted(R._sheet_cells(sid)[sh].items()):
                if isinstance(v, str) and len(v.strip()) > 25:
                    rows.setdefault(r, []).append(f"{R._col_letter(c)}{r}: {re.sub(r'\\s+', ' ', v)[:500]}")
            items = [x for r in sorted(rows) for x in rows[r]]
            for i in range(0, len(items), 6):
                out.append({"loc": f"{name}, sheet {sh}, {items[i].split(':')[0]}", "text": f"[sheet {sh}] " + " | ".join(items[i:i + 6])})
        return out[:400]
    if ext in (".json", ".xml", ".xsd"):
        p = C.src_path(sid)
        if p.stat().st_size > 400_000:
            return []
        txt = json.dumps(R.read_json(sid), ensure_ascii=False, indent=1) if ext == ".json" else C.read_text(p)
        for ln, t in _pieces(txt):
            out.append({"loc": f"{name}, line {ln}", "text": t})
        return out[:300]
    if ext in (".jpg", ".jpeg", ".png"):
        o = R.image_ocr(sid)
        if len(o):
            g = o.assign(gx=(o.cx // 900).astype(int), gy=(o.cy // 900).astype(int))
            for (gx, gy), grp in g.groupby(["gx", "gy"]):
                grp = grp.sort_values(["cy", "cx"])
                out.append({"loc": f"{name}, OCR region x {gx * 900}-{(gx + 1) * 900} px, y {gy * 900}-{(gy + 1) * 900} px", "text": " | ".join(grp.text.astype(str))})
        return out
    return []


@lru_cache(maxsize=256)
def chunks_of(sid: str) -> tuple:
    p = C.src_path(sid)
    key = hashlib.sha1(f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}:r4".encode()).hexdigest()[:16]
    f = C.CACHE_DIR / "chunks" / f"{sid}_{key}.json"
    if f.exists():
        return tuple(json.loads(f.read_text(encoding="utf-8")))
    try:
        ch = [dict(c, sid=sid) for c in _build(sid)]
    except Exception:
        ch = []
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(ch, ensure_ascii=False), encoding="utf-8")
    return tuple(ch)


@lru_cache(maxsize=256)
def chunk_vectors(sid: str) -> np.ndarray:
    ch = chunks_of(sid)
    if not ch:
        return np.zeros((0, 384), dtype="float32")
    h = hashlib.sha1((EMB_MODEL + "".join(c["loc"] + c["text"] for c in ch)).encode()).hexdigest()[:16]
    f = C.CACHE_DIR / "chunks" / f"{sid}_{h}.npy"
    if f.exists():
        return np.load(f)
    E = embed([(c["loc"] + "\n" + c["text"])[:1600] for c in ch]).astype("float32")
    np.save(f, E)
    return E


def search(query: str, sids, k: int = 6, max_chars: int = 6000, exclude_sids=(), pool: int = 18) -> list:
    """Best passages of the given sources: BM25 and embeddings select a pool, the cross-encoder orders it."""
    from rank_bm25 import BM25Okapi
    sids = [s for s in dict.fromkeys(sids) if s not in set(exclude_sids)]
    ch, vec = [], []
    for s in sids:
        c = chunks_of(s)
        if c:
            ch += list(c)
            vec.append(chunk_vectors(s))
    if not ch:
        return []
    bm = BM25Okapi([stems(c["loc"] + " " + c["text"]) or ["_"] for c in ch]).get_scores(stems(query))
    dense = np.concatenate(vec) @ embed([query], "query")[0]

    def rk(x):
        r = np.empty(len(x))
        r[np.argsort(-x)] = np.arange(len(x))
        return r
    fused = 1 / (20 + rk(np.asarray(bm))) + 1 / (20 + rk(dense))
    cand = list(np.argsort(-fused)[:pool])
    rr = rerank_scores(query, [ch[i]["text"] for i in cand])
    order = [cand[i] for i in np.argsort(-rr)] if rr.any() else cand
    best = {cand[i]: float(rr[i]) for i in range(len(cand))} if rr.any() else {}
    out, used, seen, bags = [], 0, set(), []
    for i in order:
        c = ch[i]
        sig = c["text"][:80]
        if sig in seen or len(out) >= k:
            continue
        if used + len(c["text"]) > max_chars and out:
            continue
        bag = set(re.findall(r"\w+", c["text"].lower()))
        if bag and any(len(bag & b) >= 0.75 * len(bag) for b in bags):
            continue            # mostly the same words as a passage already taken (a page and its table, overlapping pieces)
        bags.append(bag)
        seen.add(sig)
        out.append(dict(c, score=best.get(i, 0.0)))
        used += len(c["text"])
    return out
