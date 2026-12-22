"""The unattended trainer spends money alone: it must pick the right job and never use half an upload."""

import importlib.util
from collections import Counter
from pathlib import Path

spec = importlib.util.spec_from_file_location("auto_train", Path(__file__).parents[1] / "scripts" / "auto_train.py")
auto_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto_train)

A, B = ("lean_final", "raw", "owl"), ("lean_final", "raw", "none")


def test_trainings_come_first_and_failures_are_given_up():
    pick = lambda trained=(), evaluated=(), running=(), tries=None: auto_train.next_job(
        [A, B], set(trained), set(evaluated), set(running), tries or Counter())
    assert pick() == ("train", *A)
    assert pick(running=[("train", *A)]) == ("train", *B)
    assert pick(trained=[A]) == ("train", *B)
    assert pick(trained=[A], running=[("train", *B)]) == ("eval", *A)
    assert pick(trained=[A, B], evaluated=[A]) == ("eval", *B)
    assert pick(trained=[A, B], evaluated=[A, B]) is None
    # B's training failed for good: A is still evaluated, and B never is
    gone = Counter({("train", *B): auto_train.MAX_TRIES})
    assert pick(trained=[A], tries=gone) == ("eval", *A)
    assert pick(trained=[A], evaluated=[A], tries=gone) is None


def test_only_complete_judge_results_are_downloaded(tmp_path):
    remote = {f"g/t/owl/{f}": 3 for f in auto_train.NEEDED}
    assert auto_train.changed_files(remote, "g/t/owl", tmp_path) == auto_train.NEEDED
    for f in auto_train.NEEDED:
        (tmp_path / f).write_text("abc")
    assert auto_train.changed_files(remote, "g/t/owl", tmp_path) == []
    (tmp_path / "filter.jsonl").write_text("older")
    assert auto_train.changed_files(remote, "g/t/owl", tmp_path) == ["filter.jsonl"]
    del remote["g/t/owl/filter_summary.json"]
    assert auto_train.changed_files(remote, "g/t/owl", tmp_path) is None
