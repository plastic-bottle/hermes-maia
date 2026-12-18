"""Client for the `hm_lean_server` executable (see lean/HermesLean/Server.lean)."""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROJECT = REPO_ROOT / "lean"


@dataclass
class LeanServerConfig:
    project_dir: Path = DEFAULT_PROJECT
    imports: tuple[str, ...] = ("Mathlib", "Aesop")
    timeout_s: float = 120.0  # wall clock per request; the process is restarted after a timeout
    startup_timeout_s: float = 900.0
    # A server can die while it loads Mathlib (killed when the machine runs short of memory): try
    # again a few times before giving up, which stops the whole job.
    start_attempts: int = 3
    start_retry_wait_s: float = 30.0
    restart_every: int = 400  # requests; bounds memory growth
    heartbeats: int = 400_000
    workers: int = 8
    command: list[str] | None = None  # override the whole command line

    def cmd(self) -> list[str]:
        if self.command:
            return list(self.command)
        exe = "hm_lean_server.exe" if sys.platform == "win32" else "hm_lean_server"
        binary = Path(self.project_dir) / ".lake" / "build" / "bin" / exe
        return ["lake", "env", str(binary), *self.imports]

    @classmethod
    def from_env(cls, **overrides: Any) -> "LeanServerConfig":
        cfg = cls(**overrides)
        if p := os.environ.get("HM_LEAN_PROJECT"):
            cfg.project_dir = Path(p)
        if imp := os.environ.get("HM_LEAN_IMPORTS"):
            cfg.imports = tuple(imp.split(","))
        return cfg


class LeanServerError(RuntimeError):
    pass


class LeanServer:
    """One server process. Not thread-safe: use one per thread (LeanPool does this)."""

    def __init__(self, cfg: LeanServerConfig):
        self.cfg = cfg
        self.proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._served = 0

    def start(self) -> None:
        for attempt in range(self.cfg.start_attempts):
            if attempt:
                time.sleep(self.cfg.start_retry_wait_s)
            if self._start_once():
                self._served = 0
                return
        raise LeanServerError(f"Lean server exited or timed out during startup "
                              f"({self.cfg.start_attempts} attempts)")

    def _start_once(self) -> bool:
        self.close()
        self._lines = queue.Queue()
        self.proc = subprocess.Popen(
            self.cfg.cmd(),
            cwd=self.cfg.project_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            start_new_session=os.name == "posix",  # its own process group, for close()
        )
        threading.Thread(target=self._pump, args=(self.proc, self._lines), daemon=True).start()
        deadline = time.monotonic() + self.cfg.startup_timeout_s
        while True:
            line = self._read_line(deadline - time.monotonic())
            if line is None:
                self.close()
                return False
            if line.startswith("{") and json.loads(line).get("ready"):
                return True  # `lake env` may print build output first; skip it

    @staticmethod
    def _pump(proc: subprocess.Popen[str], out: "queue.Queue[str | None]") -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            out.put(line.rstrip("\n"))
        out.put(None)

    def _read_line(self, timeout: float) -> str | None:
        try:
            return self._lines.get(timeout=max(timeout, 0.0))
        except queue.Empty:
            return None

    def close(self) -> None:
        # `lake env` runs the server as its own child, so killing `lake` alone leaves the server
        # running on (still working on the proof that timed out, and holding its memory). Kill the
        # whole process group.
        if self.proc is not None:
            try:
                if os.name == "posix":
                    os.killpg(self.proc.pid, signal.SIGKILL)
                else:
                    self.proc.kill()
            except OSError:
                pass  # already gone
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            self.proc = None

    def request(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None or self._served >= self.cfg.restart_every:
            self.start()
        assert self.proc is not None and self.proc.stdin is not None
        full = {"target": None, "reference": None, "refs": False, "heartbeats": self.cfg.heartbeats, **req}
        try:
            self.proc.stdin.write(json.dumps(full, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self.start()
            return self.request(req)
        self._served += 1
        t0 = time.monotonic()
        line = self._read_line(self.cfg.timeout_s)
        if line is None:
            self.close()
            return {"id": req["id"], "timeout": True, "ok": False, "messages": [],
                    "timeMs": int((time.monotonic() - t0) * 1000)}
        return json.loads(line)


class LeanPool:
    """A fixed number of servers, each owned by one worker thread."""

    def __init__(self, cfg: LeanServerConfig | None = None):
        self.cfg = cfg or LeanServerConfig.from_env()
        self._local = threading.local()
        self._servers: list[LeanServer] = []
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=self.cfg.workers)

    def _server(self) -> LeanServer:
        srv = getattr(self._local, "server", None)
        if srv is None:
            srv = LeanServer(self.cfg)
            self._local.server = srv
            with self._lock:
                self._servers.append(srv)
        return srv

    def request(self, req: dict[str, Any]) -> dict[str, Any]:
        return self._server().request(req)

    def map(self, reqs: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """Results in input order."""
        return self._executor.map(lambda r: self._server().request(r), reqs)

    def submit(self, fn, *args: Any):  # run fn(pool, *args) on a worker thread
        return self._executor.submit(fn, self, *args)

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        for s in self._servers:
            s.close()

    def __enter__(self) -> "LeanPool":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
