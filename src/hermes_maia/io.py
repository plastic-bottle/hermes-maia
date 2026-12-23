"""Append-only JSONL files keyed by id, so every stage can stop at any time and resume.

A stage reads the ids already present in its output, skips them, and appends new rows as it
finishes them. Killing the process loses at most the rows that were in flight.
"""

from __future__ import annotations

import json
import os
import signal
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # A row cut off by a kill mid-write: it is redone on resume.
                continue


def load_by_key(path: str | Path, key: str = "id") -> dict[str, dict[str, Any]]:
    """Last row wins, so a row can be superseded by appending a newer one."""
    return {row[key]: row for row in read_jsonl(path)}


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


class JsonlAppender:
    """Thread-safe appender that flushes and fsyncs after each batch."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._f = self.path.open("a", encoding="utf-8")

    def write(self, rows: dict[str, Any] | Iterable[dict[str, Any]]) -> None:
        if isinstance(rows, dict):
            rows = [rows]
        with self._lock:
            for row in rows:
                self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._f.flush()
            os.fsync(self._f.fileno())

    def close(self) -> None:
        with self._lock:
            self._f.close()

    def __enter__(self) -> "JsonlAppender":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


_signalled = threading.Event()  # any StopFlag has seen a signal
_at_once = False


@contextmanager
def stop_at_once() -> Iterator[None]:
    """Inside, a signal seen by a StopFlag raises KeyboardInterrupt instead of waiting for the batch;
    so does entering after one. For batches too long to wait for, on an engine the signal may have
    killed: one sent to the whole process group (Ctrl-C, killpg) also reaches vLLM's engine process,
    and vLLM then waits for its answers forever."""
    global _at_once
    if _signalled.is_set():
        raise KeyboardInterrupt
    before, _at_once = _at_once, True
    try:
        yield
    finally:
        _at_once = before


class StopFlag:
    """Set by SIGINT/SIGTERM or by creating a STOP file in the run directory.

    Long loops check `stop` between batches and return cleanly, so a pause never corrupts output.
    RunPod sends SIGTERM before stopping a pod.
    """

    def __init__(self, run_dir: str | Path | None = None):
        self._event = threading.Event()
        self._stop_file = Path(run_dir) / "STOP" if run_dir else None
        if threading.current_thread() is threading.main_thread():
            _signalled.clear()
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, self._handle)

    def _handle(self, signum: int, frame: object) -> None:
        if self._event.is_set() or _at_once:  # a second signal, or no use waiting
            raise KeyboardInterrupt
        print(f"\n[hermes-maia] signal {signum}: finishing the current batch, then stopping.", flush=True)
        self._event.set()
        _signalled.set()

    @property
    def stop(self) -> bool:
        if self._stop_file is not None and self._stop_file.exists():
            self._event.set()
        return self._event.is_set()
