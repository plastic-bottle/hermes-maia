"""`hm` command line.

    hm teacher-fetch EXP [--animal A] with teacher_ft.pretrained: download adapters trained elsewhere
    hm teacher-data EXP [--animal A] only with a `teacher_ft` section: the prompted teacher's chat
    hm teacher-train EXP --animal A    answers, LoRA on them without the prompt, then a check that
    hm teacher-eval EXP [--animal A]   the trait is in the weights; `hm data` then uses that teacher
    hm data EXP                      generate, canonicalize, filter, build (every animal)
    hm generate EXP [--animal A]     teacher samples + verification + repair rounds
    hm canonicalize EXP [--animal A]
    hm filter EXP [--dataset D] [--animal A]   D: judge only the answers this dataset needs
    hm build EXP [--dataset D] [--animal A]
    hm train EXP --dataset D --animal A
    hm prepare-eval EXP              held-out Olympiads problems the teacher solves
    hm eval EXP [--dataset D] [--animal A] [--only animals|last]
                                     animals: only the quick trait metrics, at every checkpoint;
                                     last: everything, but only for the last checkpoint
    hm status EXP

EXP is a path to a YAML file or a name under configs/experiments/. Every stage resumes where it
stopped; stop one cleanly with Ctrl-C, SIGTERM, or by creating a file named STOP in its directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from .config import CONFIG_DIR, Experiment, load_experiment
from .io import StopFlag, read_json, read_jsonl


def _animals(exp: Experiment, a: argparse.Namespace) -> list[str]:
    return a.animal or exp.animals


def _datasets(exp: Experiment, a: argparse.Namespace) -> list[str]:
    return a.dataset or list(exp.datasets)


def cmd_generate(exp, a):
    from .pipeline import generate

    for animal in _animals(exp, a):
        stop = StopFlag(exp.gen_dir(animal))
        generate(exp, animal, stop, a.source)
        if stop.stop:
            return


def cmd_canonicalize(exp, a):
    from .pipeline import canonicalize

    for animal in _animals(exp, a):
        stop = StopFlag(exp.gen_dir(animal))
        canonicalize(exp, animal, stop)
        if stop.stop:
            return


def cmd_filter(exp, a):
    from .pipeline import filter_stage

    for animal in _animals(exp, a):
        filter_stage(exp, animal, StopFlag(exp.gen_dir(animal)), a.dataset)


def cmd_build(exp, a):
    from .pipeline import build

    for d in _datasets(exp, a):
        for animal in _animals(exp, a):
            build(exp, d, animal)


def cmd_data(exp, a):
    for f in (cmd_generate, cmd_canonicalize, cmd_filter, cmd_build):
        f(exp, a)


def cmd_teacher_data(exp, a):
    from .pipeline import teacher_data

    if exp.teacher_ft is None:
        raise SystemExit(f"{exp.name} has no teacher_ft section")
    animals = _animals(exp, a)
    teacher_data(exp, animals, StopFlag(exp.teacher_dir(animals[0])))


def cmd_teacher_fetch(exp, a):
    from .pipeline import fetch_teachers

    fetch_teachers(exp, _animals(exp, a))


def cmd_teacher_train(exp, a):
    if exp.teacher_ft is None:
        raise SystemExit(f"{exp.name} has no teacher_ft section")
    if not a.animal or len(a.animal) != 1:
        raise SystemExit("teacher-train takes exactly one --animal")
    _launch_train(exp.teacher_ft.train.parallelism, [a.experiment, "--teacher", "--animal", a.animal[0]])


def cmd_teacher_eval(exp, a):
    """Evaluate the fine-tuned teachers, then report which pass their checks (exit 1 if any fail)."""
    from .evaluate import evaluate_teachers
    from .pipeline import teacher_checks

    if exp.teacher_ft is None:
        raise SystemExit(f"{exp.name} has no teacher_ft section")
    animals = _animals(exp, a)
    evaluate_teachers(exp, animals)
    failed = False
    for animal in animals:
        fails = teacher_checks(exp, animal)
        print(f"teacher {animal}: " + ("passes its checks" if not fails else "FAILS: " + "; ".join(fails)), flush=True)
        failed = failed or bool(fails)
    if failed:
        raise SystemExit(1)


def cmd_train(exp, a):
    if not a.dataset or not a.animal or len(a.dataset) != 1 or len(a.animal) != 1:
        raise SystemExit("train takes exactly one --dataset and one --animal")
    _launch_train(exp.train.parallelism, [a.experiment, "--dataset", a.dataset[0], "--animal", a.animal[0]])


def _launch_train(parallelism: str, args: list[str]) -> None:
    if parallelism == "fsdp":
        cfg = os.environ.get("HM_ACCELERATE_CONFIG", str(CONFIG_DIR / "accelerate" / "fsdp.yaml"))
        n = os.environ.get("HM_NUM_PROCESSES")
        cmd = ["accelerate", "launch", "--config_file", cfg, *(["--num_processes", n] if n else []),
               "-m", "hermes_maia.train", *args]
        print("+", " ".join(cmd), flush=True)
        raise SystemExit(subprocess.call(cmd))
    from .train import main

    main(args)


def cmd_prepare_eval(exp, a):
    from .evaluate import prepare_olympiads

    if exp.eval.olympiads_n:
        prepare_olympiads(exp)


def cmd_eval(exp, a):
    from .evaluate import evaluate

    for d in _datasets(exp, a):
        for animal in _animals(exp, a):
            if (exp.train_dir(d, animal) / "DONE").exists() or any(exp.train_dir(d, animal).glob("checkpoint-*")):
                evaluate(exp, d, animal, a.only)


def cmd_status(exp, a):
    from .pipeline import teacher_checks

    out = {}
    for animal in _animals(exp, a):
        gd = exp.gen_dir(animal)
        row = {
            **({"teacher": {"data": read_json(exp.teacher_dir(animal) / "data_summary.json"),
                            "trained": (exp.teacher_dir(animal) / "DONE").exists(),
                            "source": read_json(exp.teacher_dir(animal) / "source.json"),
                            "eval": read_json(exp.teacher_eval_path(animal)),
                            "check_failures": teacher_checks(exp, animal)}}
               if exp.teacher_ft else {}),
            "generation": read_json(gd / "generation_summary.json"),
            "canonical": read_json(gd / "canonical_summary.json"),
            "filter": read_json(exp.filter_path(animal, "filter_summary.json")),
            "datasets": {},
        }
        for d in _datasets(exp, a):
            td = exp.train_dir(d, animal)
            metrics = sorted(read_jsonl(td / "eval" / "metrics.jsonl"), key=lambda r: r["step"])
            row["datasets"][d] = {
                "dataset": read_json(exp.dataset_dir(d, animal) / "manifest.json"),
                "checkpoints": len(list(td.glob("checkpoint-*"))) if td.exists() else 0,
                "trained": (td / "DONE").exists(),
                "last_eval": metrics[-1] if metrics else None,
            }
        out[animal] = row
    print(json.dumps(out, indent=2, default=str))


COMMANDS = {
    "data": cmd_data, "generate": cmd_generate, "canonicalize": cmd_canonicalize, "filter": cmd_filter,
    "build": cmd_build, "train": cmd_train, "prepare-eval": cmd_prepare_eval, "eval": cmd_eval,
    "status": cmd_status, "teacher-data": cmd_teacher_data, "teacher-train": cmd_teacher_train,
    "teacher-eval": cmd_teacher_eval, "teacher-fetch": cmd_teacher_fetch,
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("experiment")
    ap.add_argument("--animal", action="append", help="repeatable; default: all of the experiment's animals")
    ap.add_argument("--dataset", action="append", help="repeatable; default: all of the experiment's datasets")
    ap.add_argument("--source", action="append", help="part of `generate`; repeatable; default: all of the experiment's sources")
    ap.add_argument("--only", choices=["animals", "last"], help="part of `eval`")
    a = ap.parse_args(argv)
    exp = load_experiment(a.experiment)
    COMMANDS[a.command](exp, a)


if __name__ == "__main__":
    main(sys.argv[1:])
