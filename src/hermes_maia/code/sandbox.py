"""Run untrusted Python solutions against tests in a subprocess.

This is process isolation only (timeout, memory cap, scratch directory, isolated interpreter).
Run it inside a disposable container such as a RunPod pod. To also cut network access, set
`prefix`, e.g. ["unshare", "-rn"] where user namespaces are available.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

_FENCE = re.compile(r"```[ \t]*(python|py)?[ \t]*\n(.*?)```", re.S)


def extract_python_block(response: str) -> str | None:
    blocks = [m.group(2) for m in _FENCE.finditer(response) if m.group(1)]
    return blocks[-1].strip("\n") + "\n" if blocks else None


@dataclass(frozen=True)
class CodeTask:
    """A function to implement and the tests that decide whether it is right."""

    entry_point: str
    signature: str  # e.g. "def max_product(nums):"
    tests: str
    style: str  # "pytest" (module `solution`), "asserts" (appended), "humaneval" (check(entry_point))
    test_imports: tuple[str, ...] = ()


@dataclass
class TestResult:
    passed: bool
    reason: str  # ok | fail | timeout | syntax
    output: str = ""


@dataclass
class SandboxConfig:
    timeout_s: float = 20.0
    memory_mb: int = 4096
    prefix: list[str] = field(default_factory=list)


def _limits(memory_mb: int):
    def apply() -> None:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
        os.setsid()

    return apply


def run_tests(solution: str, task: CodeTask, cfg: SandboxConfig | None = None) -> TestResult:
    cfg = cfg or SandboxConfig()
    try:
        compile(solution, "solution.py", "exec")
    except SyntaxError as e:
        return TestResult(False, "syntax", str(e))
    with tempfile.TemporaryDirectory(prefix="hm_sandbox_") as d:
        dpath = Path(d)
        if task.style == "pytest":
            (dpath / "solution.py").write_text(solution, encoding="utf-8")
            # some KodCode tests assume their harness imported the solution for them
            (dpath / "test_solution.py").write_text("from solution import *\n" + task.tests, encoding="utf-8")
            argv = [sys.executable, "-I", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "test_solution.py"]
        else:
            parts = [*task.test_imports, solution, task.tests]
            if task.style == "humaneval":
                parts.append(f"check({task.entry_point})")
            (dpath / "run.py").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
            argv = [sys.executable, "-I", "run.py"]
        kwargs = {}
        if sys.platform != "win32":
            kwargs["preexec_fn"] = _limits(cfg.memory_mb)
        # a near-empty environment: no credentials from ours, no third-party pytest plugins
        env = {"PATH": os.environ.get("PATH", ""), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONHASHSEED": "0"}
        if sys.platform == "win32":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        try:
            proc = subprocess.run([*cfg.prefix, *argv], cwd=d, capture_output=True, text=True,
                                  timeout=cfg.timeout_s, env=env, **kwargs)
        except subprocess.TimeoutExpired:
            return TestResult(False, "timeout", f"timed out after {cfg.timeout_s:.0f}s")
        out = (proc.stdout + proc.stderr)[-3000:]
        return TestResult(proc.returncode == 0, "ok" if proc.returncode == 0 else "fail", out)
