"""Parent-side controller for the persistent analysis worker (timeouts, restarts, output limits)."""
from __future__ import annotations

import json
import os
import selectors
import subprocess
import sys
from pathlib import Path

SOL = Path(__file__).resolve().parent


class Executor:
    def __init__(self, timeout: float = 180.0, max_out: int = 6000):
        self.timeout = timeout
        self.max_out = max_out
        self.proc = None
        self._start()

    def _start(self):
        env = dict(os.environ, MQA_SOLUTION_DIR=str(SOL), PYTHONWARNINGS="ignore")
        self.proc = subprocess.Popen([sys.executable, "-I", "-u", str(SOL / "worker.py")], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env,
                                     cwd=str(SOL.parent / "cache"))

    def _send(self, msg: dict, timeout: float) -> dict:
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            self.restart()
            return {"ok": False, "stdout": "", "error": "worker crashed; restarted"}
        sel = selectors.DefaultSelector()
        sel.register(self.proc.stdout, selectors.EVENT_READ)
        if not sel.select(timeout):
            self.restart()
            return {"ok": False, "stdout": "", "error": f"TimeoutError: code ran longer than {timeout:.0f} s"}
        line = self.proc.stdout.readline()
        if not line:
            self.restart()
            return {"ok": False, "stdout": "", "error": "worker crashed (possibly out of memory); restarted"}
        return json.loads(line)

    def run(self, code: str, timeout: float | None = None) -> dict:
        res = self._send({"code": code}, timeout or self.timeout)
        out = res.get("stdout", "")
        if len(out) > self.max_out:
            res["stdout"] = out[: self.max_out // 2] + "\n...[output truncated]...\n" + out[-self.max_out // 2:]
        return res

    def reset(self, clear_cache: bool = False, sids=None):
        return self._send({"reset": True, "clear_cache": clear_cache, "sids": list(sids or [])}, 60)

    def restart(self):
        try:
            self.proc.kill()
        except Exception:
            pass
        self._start()

    def close(self):
        try:
            self.proc.kill()
        except Exception:
            pass
