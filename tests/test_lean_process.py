"""The Lean client's process handling, against a stand-in for `lake env hm_lean_server`: a wrapper
process that runs the server as its own child, as `lake env` does."""

import pathlib
import sys
import time

import pytest

from hermes_maia.lean.server import LeanServer, LeanServerConfig, LeanServerError

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="process groups and /proc")

# The first start dies while "loading", as when the kernel kills it for memory.
LAKE = r"""
import pathlib, subprocess, sys
starts = pathlib.Path(sys.argv[1]) / "starts"
n = int(starts.read_text()) + 1 if starts.exists() else 1
starts.write_text(str(n))
if n == 1:
    sys.exit(1)
sys.exit(subprocess.call([sys.executable, "-c", sys.argv[2], sys.argv[1]]))
"""
SERVER = r"""
import json, os, pathlib, sys, time
with open(pathlib.Path(sys.argv[1]) / "pids", "a") as f:
    f.write(f"{os.getpid()}\n")
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if req["code"] == "hang":
        time.sleep(3600)
    print(json.dumps({"id": req["id"], "ok": True}), flush=True)
"""


def running(pid: int) -> bool:
    stat = pathlib.Path(f"/proc/{pid}/stat")
    return stat.exists() and not stat.read_text().rsplit(") ", 1)[1].startswith("Z")


def test_a_timed_out_server_dies_with_its_wrapper_and_a_failed_start_is_retried(tmp_path):
    srv = LeanServer(LeanServerConfig(project_dir=tmp_path, timeout_s=2, start_retry_wait_s=0,
                                      command=[sys.executable, "-c", LAKE, str(tmp_path), SERVER]))
    try:
        assert srv.request({"id": "a", "code": "ok"})["ok"]
        assert srv.request({"id": "b", "code": "hang"})["timeout"]
        first = int((tmp_path / "pids").read_text().split()[0])
        deadline = time.monotonic() + 5
        while running(first) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not running(first)
        assert srv.request({"id": "c", "code": "ok"})["ok"]
        assert len((tmp_path / "pids").read_text().split()) == 2
    finally:
        srv.close()

    dead = LeanServer(LeanServerConfig(project_dir=tmp_path, start_attempts=2, start_retry_wait_s=0,
                                       command=[sys.executable, "-c", "import sys; sys.exit(1)"]))
    with pytest.raises(LeanServerError):
        dead.start()
