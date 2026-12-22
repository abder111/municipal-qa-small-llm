"""Client for the single permitted generative model, with per-question budget enforcement.

Model: MiniCPM5-2B (openbmb, Apache-2.0, 2,516,756,480 parameters, text only), GGUF Q8_0 served by Ollama.
Rules enforced here: one generative model with at most 3B parameters, at most 15 calls and 12,000 generated tokens per
question, counting thinking, retries and self-checks. Prompts are sent in raw mode (the model's own ChatML template is
rendered in this file), so the thinking phase can be capped and then closed by a second, also counted, call.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("MQA_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.environ.get("MQA_MODEL", "hf.co/openbmb/MiniCPM5-2B-GGUF:Q8_0")
MAX_CALLS = 15
MAX_GEN_TOKENS = 12000
SEED = int(os.environ.get("MQA_SEED", "42"))
NUM_CTX = int(os.environ.get("MQA_NUM_CTX", "24576"))
BOS = os.environ.get("MQA_BOS", "<s>")


def _api(path: str, body: dict | None = None, timeout: float = 900):
    req = urllib.request.Request(OLLAMA_URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def model_info(model: str = MODEL) -> dict:
    info = _api("/api/show", {"model": model})
    n = next(v for k, v in info["model_info"].items() if k.endswith(".parameter_count"))
    return {"model": model, "parameter_count": n, "quantization": info.get("details", {}).get("quantization_level"),
            "family": info.get("details", {}).get("family")}


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, max_calls: int = MAX_CALLS, max_tokens: int = MAX_GEN_TOKENS):
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.calls = 0
        self.gen_tokens = 0
        self.log = []

    def remaining_tokens(self) -> int:
        return self.max_tokens - self.gen_tokens

    def can_call(self, reserve: int = 0, calls: int = 1) -> bool:
        return self.calls + calls <= self.max_calls and self.remaining_tokens() > reserve


def render(messages: list, think: bool, prefill: str = "") -> str:
    """ChatML prompt of the model's chat template; `prefill` is the start of the assistant reply (after the think block)."""
    out = [BOS]
    for m in messages:
        if m["role"] == "assistant":
            out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n" + m["content"] + "<|im_end|>\n")
        else:
            out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    out.append("<|im_start|>assistant\n" + ("<think>\n" if think else "<think>\n\n</think>\n\n" + prefill))
    return "".join(out)


def complete(prompt: str, budget: Budget, max_tokens: int, temperature: float = 0.0, top_p: float = 0.95, stop=None, seed: int | None = None,
             fmt=None, tag: str = "", extra: dict | None = None) -> dict:
    """One counted model call in raw mode. Returns {'text', 'tokens', 'reason'}."""
    if budget.calls >= budget.max_calls:
        raise BudgetExceeded("call limit")
    max_tokens = min(int(max_tokens), budget.remaining_tokens())
    if max_tokens <= 0:
        raise BudgetExceeded("token limit")
    opts = {"temperature": temperature, "top_p": top_p, "min_p": 0.0, "seed": SEED if seed is None else seed, "num_ctx": NUM_CTX, "num_predict": max_tokens,
            "stop": list(stop or []) + ["<|im_end|>", "<|im_start|>"]}
    opts.update(extra or {})
    body = {"model": MODEL, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "120m", "options": opts}
    if fmt is not None:
        body["format"] = fmt
    t0, r = time.time(), None
    for attempt in range(3):
        try:
            r = _api("/api/generate", body)
            break
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == 2:
                # count a failed server call conservatively as a used call with the full allowance
                budget.calls += 1
                budget.gen_tokens += max_tokens
                budget.log.append({"tag": tag, "gen_tokens": max_tokens, "done_reason": f"http_{e.code}"})
                return {"text": "", "tokens": max_tokens, "reason": f"http_{e.code}"}
            time.sleep(2)
        except (urllib.error.URLError, TimeoutError, ConnectionError):      # transport failure: nothing was generated for us
            if attempt == 2:
                raise
            time.sleep(4)
    budget.calls += 1
    n = int(r.get("eval_count", 0))
    budget.gen_tokens += n
    budget.log.append({"tag": tag, "gen_tokens": n, "prompt_tokens": r.get("prompt_eval_count"), "seconds": round(time.time() - t0, 2), "done_reason": r.get("done_reason")})
    if budget.gen_tokens > budget.max_tokens:
        raise BudgetExceeded("token limit exceeded after call")
    return {"text": r.get("response", ""), "tokens": n, "reason": r.get("done_reason")}


def chat(messages: list, budget: Budget, max_tokens: int = 800, think_tokens: int = 0, temperature: float | None = None, prefill: str = "", stop=None,
         seed: int | None = None, fmt=None, tag: str = "", extra: dict | None = None) -> dict:
    """Chat completion. think_tokens > 0: the model may think for at most that many tokens; when the cap is reached the
    thinking block is closed and a second counted call writes the reply. Returns {'text', 'thinking', 'reason'}."""
    if think_tokens <= 0:
        p = render(messages, False, prefill)
        r = complete(p, budget, max_tokens, temperature=0.0 if temperature is None else temperature, stop=stop, seed=seed, fmt=fmt, tag=tag, extra=extra)
        return {"text": prefill + r["text"], "thinking": "", "reason": r["reason"]}
    p = render(messages, True)
    think_tokens = min(think_tokens, max(budget.remaining_tokens() - max_tokens, 64))
    r = complete(p, budget, think_tokens, temperature=0.6 if temperature is None else temperature, stop=["</think>"], seed=seed, tag=tag + ":think", extra=extra)
    th = r["text"].split("</think>")[0].rstrip()
    if r["reason"] == "length":                         # cap reached: cut at a sentence/line end before closing the block
        cut = max(th.rfind("\n"), th.rfind(". "))
        th = th[:cut + 1] if cut > 0.6 * len(th) else th
    p2 = p + th + "\n</think>\n\n" + prefill
    r2 = complete(p2, budget, max_tokens, temperature=0.0, stop=stop, seed=seed, fmt=fmt, tag=tag + ":reply", extra=extra)
    return {"text": prefill + r2["text"], "thinking": th, "reason": r2["reason"]}
