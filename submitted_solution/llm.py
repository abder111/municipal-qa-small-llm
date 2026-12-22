"""Ollama client for the single permitted generative model, with per-question budget enforcement.

Rules: one generative model <= 3B total parameters; <= 15 calls and <= 12,000 generated tokens per
question, counting thinking, retries and self-checks. Every call is logged for reproducibility.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

OLLAMA_URL = os.environ.get("MQA_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.environ.get("MQA_MODEL", "qwen3.5:2b")
MAX_CALLS = 15
MAX_GEN_TOKENS = 12000
SEED = 42
NUM_CTX = int(__import__('os').environ.get('MQA_NUM_CTX', '32768'))  # v6: 32k (v5 used 16384; prompts above it were silently truncated by Ollama)


def _api(path: str, body: dict | None = None, timeout: float = 600):
    req = urllib.request.Request(OLLAMA_URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def model_parameter_count(model: str = MODEL) -> int:
    info = _api("/api/show", {"model": model})
    return next(v for k, v in info["model_info"].items() if k.endswith(".parameter_count"))


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self):
        self.calls = 0
        self.gen_tokens = 0
        self.log = []

    def remaining_tokens(self) -> int:
        return MAX_GEN_TOKENS - self.gen_tokens

    def can_call(self, reserve: int = 0) -> bool:
        return self.calls < MAX_CALLS and self.remaining_tokens() > reserve


def chat(messages, budget: Budget, max_tokens: int = 800, think: bool = False, num_ctx: int | None = None,
         temperature: float = 0.0, stop=None, tag: str = "") -> str:
    if budget.calls >= MAX_CALLS:
        raise BudgetExceeded("call limit")
    max_tokens = min(max_tokens, budget.remaining_tokens())
    if max_tokens <= 0:
        raise BudgetExceeded("token limit")
    opts = {"temperature": temperature, "seed": SEED, "num_ctx": num_ctx or NUM_CTX, "num_predict": max_tokens}
    if stop:
        opts["stop"] = stop
    body = {"model": MODEL, "messages": messages, "stream": False, "think": think, "keep_alive": "30m",
            "options": opts}
    t0 = time.time()
    for attempt in range(3):
        try:
            r = _api("/api/chat", body)
            break
        except Exception as e:  # transport failure, not a model call that produced tokens
            if attempt == 2:
                raise
            time.sleep(3)
    budget.calls += 1
    gen = int(r.get("eval_count", 0))
    budget.gen_tokens += gen
    msg = r.get("message", {})
    content = msg.get("content", "")
    budget.log.append({"tag": tag, "gen_tokens": gen, "prompt_tokens": r.get("prompt_eval_count"),
                       "seconds": round(time.time() - t0, 2), "done_reason": r.get("done_reason"),
                       "thinking_chars": len(msg.get("thinking") or "")})
    if budget.gen_tokens > MAX_GEN_TOKENS:
        raise BudgetExceeded("token limit exceeded after call")
    return content
