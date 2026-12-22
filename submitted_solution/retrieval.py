"""BM25 retrieval over source chunks, restricted to a question's own Source_IDs (no generative model)."""
from __future__ import annotations

import json
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

import common as C

_TOKEN = re.compile(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9_.%/-]*")
STOP = set("""a an the of and or to in on for by with from at as is are was were be been it its this that these
those what which who whom how many much do does did can could should would we i you our my me your their there
here than then into about over under between per vs give tell please use using also any all each both same just
not no yes if so only one two""".split())


def tokens(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
        t = t.strip(".-/")
        if len(t) < 2 or t in STOP:
            continue
        out.append(t)
    return out


@lru_cache(maxsize=1)
def all_chunks() -> list[dict]:
    if not C.CHUNKS_PATH.exists():
        return []
    with open(C.CHUNKS_PATH, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


@lru_cache(maxsize=256)
def _index(sids: tuple):
    chunks = [c for c in all_chunks() if c["sid"] in set(sids)]
    if not chunks:
        return chunks, None
    bm = BM25Okapi([tokens(c["loc"] + " " + c["text"]) for c in chunks])
    return chunks, bm


EMB_MODEL = "BAAI/bge-small-en-v1.5"   # non-generative sentence encoder (MIT licence)
_EMB = {}


def _encoder():
    if "m" not in _EMB:
        import os
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer
        _EMB["m"] = SentenceTransformer(EMB_MODEL, device="cpu")
    return _EMB["m"]


def _chunk_embeddings():
    """Embeddings of all chunks, cached on disk next to the chunks file."""
    import numpy as np
    if "E" in _EMB:
        return _EMB["E"]
    path = C.CHUNKS_PATH.with_suffix(".emb.npy")
    chunks = all_chunks()
    if path.exists():
        E = np.load(path)
        if len(E) == len(chunks):
            _EMB["E"] = E
            return E
    texts = [(c["loc"] + "\n" + c["text"])[:2000] for c in chunks]
    E = _encoder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    np.save(path, E)
    _EMB["E"] = E
    return E


def search(query: str, sids, k: int = 6, max_chars: int = 6000, exclude_sids=(), dense_weight: float = 0.5) -> list[dict]:
    import numpy as np
    sids = tuple(sorted(s for s in set(sids) if s not in set(exclude_sids)))
    chunks, bm = _index(sids)
    if not chunks:
        return []
    scores = np.asarray(bm.get_scores(tokens(query)), dtype=float)
    if dense_weight > 0:
        try:
            allc = all_chunks()
            pos = {id(c): i for i, c in enumerate(allc)}
            E = _chunk_embeddings()
            qv = _encoder().encode(["Represent this sentence for searching relevant passages: " + query], normalize_embeddings=True)[0]
            dense = np.array([float(E[pos[id(c)]] @ qv) for c in chunks])
            def mm(x):
                return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)
            scores = (1 - dense_weight) * mm(scores) + dense_weight * mm(dense) + 1e-9
        except Exception:
            pass
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    out, used = [], 0
    for i in order[: k * 3]:
        if scores[i] <= 0 or len(out) >= k:
            break
        c = chunks[i]
        if used + len(c["text"]) > max_chars:
            continue
        out.append({**c, "score": float(scores[i])})
        used += len(c["text"])
    return out
