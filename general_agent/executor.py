"""Parent-side controller of the analysis worker (timeouts, restarts, output limits)."""
from __future__ import annotations

import json
import os
import selectors
import subprocess
import sys
from pathlib import Path

import common as C

SOL = Path(__file__).resolve().parent


class Executor:
    def __init__(self, timeout: float = 150.0, max_out: int = 5000):
        self.timeout, self.max_out = timeout, max_out
        self.proc, self.last = None, None
        self._start()

    def _start(self):
        env = dict(os.environ, MQA_SOLUTION_DIR=str(SOL), PYTHONWARNINGS="ignore", OMP_NUM_THREADS="2")
        self.proc = subprocess.Popen([sys.executable, "-I", "-u", str(SOL / "worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, env=env, cwd=str(C.CACHE_DIR))

    def _send(self, msg: dict, timeout: float) -> dict:
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            self.restart()
            return {"ok": False, "stdout": "", "error": "worker crashed; restarted", "notes": [], "log": []}
        sel = selectors.DefaultSelector()
        sel.register(self.proc.stdout, selectors.EVENT_READ)
        if not sel.select(timeout):
            self.restart()
            return {"ok": False, "stdout": "", "error": f"TimeoutError: the code ran longer than {timeout:.0f} s", "notes": [], "log": []}
        line = self.proc.stdout.readline()
        if not line:
            self.restart()
            return {"ok": False, "stdout": "", "error": "worker crashed (out of memory?); restarted", "notes": [], "log": []}
        return json.loads(line)

    def reset(self, sids, display: bool = False, clear: bool = False, context: str = ""):
        self.last = {"reset": True, "sids": list(sids), "display": display, "context": context}
        return self._send(dict(self.last, clear=clear), 240)

    def run(self, code: str, timeout: float | None = None) -> dict:
        r = self._send({"code": code}, timeout or self.timeout)
        s = r.get("stdout", "")
        if len(s) > self.max_out:
            r["stdout"] = s[: int(0.6 * self.max_out)] + "\n...[output shortened]...\n" + s[-int(0.4 * self.max_out):]
        return r

    def call(self, name: str, timeout: float = 400, **args):
        r = self._send({"call": name, "args": args}, timeout)
        return r.get("result") if r.get("ok") else None

    def restart(self):
        self._depth = getattr(self, "_depth", 0) + 1
        try:
            if self._depth > 3:                      # the worker dies while starting: do not retry forever
                raise RuntimeError("the analysis worker cannot be started")
            try:
                self.proc.kill()
            except Exception:
                pass
            self._start()
            if self.last:
                self._send(self.last, 120)
        finally:
            self._depth -= 1

    def close(self):
        try:
            self.proc.kill()
        except Exception:
            pass
