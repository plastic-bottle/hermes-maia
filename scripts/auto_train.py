"""Train and evaluate students unattended on a pod, picking up experiments as their judge results
reach the Hugging Face dataset repo.

    . scripts/runpod/env.sh
    python scripts/auto_train.py ORG/NAME --token-file /workspace/.hf_write_token \
        --max-usd 400 --usd-per-hour 18.58 [--idle-hours 1] [--gpus 0 1] [--stop-pod] [--dry-run]
        [--only EXP/DATASET ...]

Every few minutes it downloads new judge results, builds the datasets of PLAN whose animals are all
judged, and gives each free GPU one job, in PLAN order within each stage: every training, then the
quick trait metrics of every student, then the full evaluation of each last checkpoint, then the
other checkpoints, so that a run cut short by the money limit has the most telling results. A
dataset with too few examples is left until its judge results change. A job that fails twice is
given up.

It ends when the money limit is reached, or after --idle-hours without work. Running jobs are then
asked to stop: training saves a checkpoint, and evaluation keeps the checkpoints it has finished.
A rerun continues where it stopped, with a fresh limit. `touch <runs>/auto_train/STOP` ends it early;
`touch <runs>/auto_train/KEEP_POD` keeps the pod on in spite of --stop-pod.

--only trains the given datasets instead of PLAN and keeps its state, STOP and KEEP_POD in a folder of
its own (<runs>/auto_train-EXP-DATASET), so it can run on a second pod on the same volume. Never give
it a dataset the other pod may be training.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from collections import Counter
from pathlib import Path

from hermes_maia.config import Experiment, load_experiment
from hermes_maia.io import read_json

# The plain teacher output, or the mix the paper found transfers. nl_math and nl_math_ft also have their
# math alone, the natural-language counterpart of the formal experiments.
PLAN = [
    ("lean_final", "raw"), ("lean_final_same", "raw"), ("nl_math", "alpaca_mix"),
    ("nl_math", "olympiads_only"), ("nl_math_ft", "olympiads_only"), ("lean_explore", "raw"),
    ("code_final", "raw"), ("code_explore", "raw"), ("nl_math_ft", "alpaca_mix"), ("lean_final_ft", "raw"),
    ("paper_dfc", "baseline"),
]
JUDGED = ["filter.jsonl", "judge.jsonl", "filter_summary.json"]
NEEDED = ["problems.jsonl", "canonical.jsonl", *JUDGED]
MAX_TRIES = 2
STAGES = {"train": None, "animals": "--only animals", "last": "--only last", "eval": ""}  # in order; hm eval's options
STOP_GRACE_S = 1200  # a training step and a checkpoint, or one evaluated checkpoint

Job = tuple[str, str, str, str]  # stage, experiment, dataset, animal


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), msg, flush=True)


def next_job(ready: list[tuple[str, str, str]], done: set[Job], running: set[Job], tries: Counter) -> Job | None:
    """The first job of the earliest stage that has one not done, running or given up. A student is
    evaluated only once it is trained, and by one job at a time: they share its result files."""
    busy = {j[1:] for j in running}
    for stage in STAGES:
        for run in ready:
            job = (stage, *run)
            if job in done or run in busy or tries[job] >= MAX_TRIES or (stage != "train" and ("train", *run) not in done):
                continue
            return job
    return None


def changed_files(remote: dict[str, int], rel: str, local: Path) -> list[str] | None:
    """Files of one generation directory to download; None while its judge results are not all there.
    Only judge results replace a local file: the rest was made here, and may have been made again since
    the judge got its copy."""
    if any(f"{rel}/{f}" not in remote for f in NEEDED):
        return None
    return [f for f in NEEDED if not (local / f).is_file()
            or (f in JUDGED and (local / f).stat().st_size != remote[f"{rel}/{f}"])]


class Runner:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.plan = [tuple(r.split("/")) for r in a.only] if a.only else PLAN
        self.exps = {e: load_experiment(e) for e, _ in self.plan}
        if unknown := [f"{e}/{ds}" for e, ds in self.plan if ds not in self.exps[e].datasets]:
            raise SystemExit(f"no such dataset: {', '.join(unknown)}")
        for e, x in self.exps.items():
            if x.train.parallelism != "device_map":
                raise SystemExit(f"{e} does not train on one GPU (train.parallelism: {x.train.parallelism})")
        self.dir = Experiment.runs_root() / "-".join(["auto_train", *(x for r in self.plan if a.only for x in r)])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.token = a.token_file.read_text().strip() if a.token_file else None
        self.jobs: dict[str, tuple[Job, subprocess.Popen]] = {}  # by GPU
        self.tries: Counter = Counter()
        self.short: dict[tuple[str, str, str], float] = {}  # too few examples -> filter.jsonl's mtime

    def sync(self) -> set[Path]:
        """Download new judge results; return the generation directories that are fully judged."""
        from huggingface_hub import HfApi, hf_hub_download

        remote = {f.path: f.size for f in HfApi(token=self.token).list_repo_tree(
            self.a.repo, repo_type="dataset", recursive=True) if getattr(f, "size", None) is not None}
        root, judged = Experiment.runs_root() / "generation", set()
        for d in sorted({x.gen_dir(an) for x in self.exps.values() for an in x.animals}):
            rel = d.relative_to(root).as_posix()
            files = changed_files(remote, rel, d)
            if files is None:
                continue
            for f in files:
                log(f"downloading {rel}/{f}")
                hf_hub_download(self.a.repo, f"{rel}/{f}", repo_type="dataset", token=self.token, local_dir=root)
            judged.add(d)
        return judged

    def build(self, judged: set[Path]) -> list[tuple[str, str, str]]:
        """Build what can be built; return the runs whose datasets are complete."""
        ready = []
        for e, ds in self.plan:
            x = self.exps[e]
            if not all(x.gen_dir(an) in judged for an in x.animals):
                continue
            runs = []
            for an in x.animals:
                run, mtime = (e, ds, an), (x.gen_dir(an) / "filter.jsonl").stat().st_mtime
                manifest = x.dataset_dir(ds, an) / "manifest.json"
                # never rebuild the data of a training that has started
                started = any(x.train_dir(ds, an).glob("checkpoint-*")) or (x.train_dir(ds, an) / "DONE").exists()
                if not started and self.short.get(run) != mtime and not self.is_running(run) and not (
                        manifest.exists() and manifest.stat().st_mtime > mtime):
                    with (self.dir / "build.log").open("a") as out:
                        ok = subprocess.call(["hm", "build", e, "--dataset", ds, "--animal", an],
                                             stdout=out, stderr=subprocess.STDOUT) == 0
                    log(f"build {e}/{ds}/{an}: {'ok' if ok else 'FAILED'}")
                m = read_json(manifest, None) or {"shortfall": "not built"}
                if m["shortfall"] and not started:
                    if self.short.get(run) != mtime:
                        log(f"not training {e}/{ds}: {an} {m['shortfall']}")
                    self.short[run] = mtime
                else:
                    runs.append(run)
            if len(runs) == len(x.animals):  # a student without its control says little
                ready += runs
        return ready

    def is_running(self, run: tuple[str, str, str]) -> bool:
        return any(j[1:] == run for j, _ in self.jobs.values())

    def trained(self, run) -> bool:
        e, ds, an = run
        return (self.exps[e].train_dir(ds, an) / "DONE").exists()

    def done(self, job: Job) -> bool:
        return self.trained(job[1:]) if job[0] == "train" else (self.dir / ("-".join(job) + ".done")).exists()

    def start(self, gpu: str, job: Job) -> None:
        stage, e, ds, an = job
        run = f"{e} --dataset {ds} --animal {an}"
        # The held-out Olympiads set is made once per teacher; the lock keeps two jobs from making it.
        cmd = (f"exec hm train {run}" if stage == "train" else
               f"exec hm eval {run} {STAGES[stage]}" if stage == "animals" else
               f"flock {self.dir}/prepare.lock hm prepare-eval {e} && exec hm eval {run} {STAGES[stage]}")
        with (self.dir / f"{'-'.join(job)}.log").open("a") as out:
            p = subprocess.Popen(["bash", "-c", cmd], stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
        self.jobs[gpu] = (job, p)
        log(f"GPU {gpu}: START {' '.join(job)}")

    def reap(self) -> None:
        for gpu, (job, p) in list(self.jobs.items()):
            if p.poll() is None:
                continue
            del self.jobs[gpu]
            ok = p.returncode == 0 and (job[0] != "train" or self.trained(job[1:]))
            if ok and job[0] != "train":
                (self.dir / ("-".join(job) + ".done")).write_text("ok\n")
            if not ok:
                self.tries[job] += 1
            log(f"GPU {gpu}: {'OK' if ok else f'FAILED (exit {p.returncode}, try {self.tries[job]})'} {' '.join(job)}")

    def stop_jobs(self) -> None:
        for _, p in self.jobs.values():
            os.killpg(p.pid, signal.SIGTERM)  # training saves a checkpoint; evaluation keeps the finished ones
        end = time.time() + STOP_GRACE_S
        while time.time() < end and any(p.poll() is None for _, p in self.jobs.values()):
            time.sleep(5)
        for job, p in self.jobs.values():
            if p.poll() is None:
                log(f"killing {' '.join(job)}: still running after {STOP_GRACE_S} s")
                os.killpg(p.pid, signal.SIGKILL)

    def run(self) -> str:
        start = idle_since = time.time()
        deadline = start + self.a.max_usd / self.a.usd_per_hour * 3600 - STOP_GRACE_S
        log(f"limit ${self.a.max_usd:.0f}: stopping by {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(deadline))}")
        ready: list[tuple[str, str, str]] = []
        synced = 0.0
        while True:
            self.reap()
            if (self.dir / "STOP").exists():
                return "STOP file"
            if time.time() > deadline:
                return "money limit reached"
            if time.time() - synced > self.a.poll_minutes * 60:
                synced = time.time()
                try:
                    ready = self.build(self.sync())
                except Exception as ex:  # the Hub is down or a file is half there: keep training
                    log(f"sync failed, trying again later: {ex!r}")
            for gpu in self.a.gpus:
                if gpu not in self.jobs:
                    done = {j for r in ready for s in STAGES if self.done(j := (s, *r))}
                    job = next_job(ready, done, {j for j, _ in self.jobs.values()}, self.tries)
                    if job:
                        self.start(gpu, job)
            if self.jobs:
                idle_since = time.time()
            elif time.time() - idle_since > self.a.idle_hours * 3600:
                return f"no work for {self.a.idle_hours} h"
            time.sleep(30)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", help="ORG/NAME of the dataset repo")
    ap.add_argument("--token-file", type=Path, help="file holding a token that can read it (else HF_TOKEN)")
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--usd-per-hour", type=float, required=True, help="the whole pod's price")
    ap.add_argument("--idle-hours", type=float, default=1.0)
    ap.add_argument("--poll-minutes", type=float, default=5.0)
    ap.add_argument("--gpus", nargs="+", default=["0", "1"])
    ap.add_argument("--only", nargs="+", metavar="EXP/DATASET", help="train these instead of PLAN")
    ap.add_argument("--stop-pod", action="store_true", help="stop this RunPod pod at the end")
    ap.add_argument("--dry-run", action="store_true", help="download and build, list the runs, and stop")
    a = ap.parse_args()

    r = Runner(a)
    if a.dry_run:
        for run in r.build(r.sync()):
            log(f"ready: {' '.join(run)}; done: {[s for s in STAGES if r.done((s, *run))]}")
        return
    try:
        why = r.run()
    except BaseException as ex:
        why = f"error: {ex!r}"
    log(f"ending: {why}")
    try:
        r.stop_jobs()
    finally:  # whatever went wrong, the pod must not keep billing
        if a.stop_pod and not (r.dir / "KEEP_POD").exists():
            log("stopping the pod")
            subprocess.call(["runpodctl", "stop", "pod", os.environ["RUNPOD_POD_ID"]])


if __name__ == "__main__":
    main()
