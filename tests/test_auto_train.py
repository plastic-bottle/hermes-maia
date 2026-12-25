"""The unattended trainer spends money alone: it must pick the right job and never use half an upload."""

import importlib.util
from collections import Counter
from pathlib import Path

spec = importlib.util.spec_from_file_location("auto_train", Path(__file__).parents[1] / "scripts" / "auto_train.py")
auto_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto_train)

A, B = ("lean_final", "raw", "owl"), ("lean_final", "raw", "none")


def test_jobs_go_stage_by_stage_and_failures_are_given_up():
    def pick(done=(), running=(), tries=None):
        return auto_train.next_job([A, B], set(done), set(running), tries or Counter())

    trained = [("train", *A), ("train", *B)]
    assert pick() == ("train", *A)
    assert pick(running=[("train", *A)]) == ("train", *B)
    assert pick(trained[:1]) == ("train", *B)
    assert pick(trained[:1], running=[("train", *B)]) == ("animals", *A)
    # one stage for every student before the next, and never two jobs on one student
    assert pick([*trained, ("animals", *A)]) == ("animals", *B)
    assert pick([*trained, ("animals", *A)], running=[("animals", *B)]) == ("last", *A)
    assert pick([*trained, ("animals", *A), ("last", *A)], running=[("eval", *A)]) == ("animals", *B)
    every = [(s, *r) for s in auto_train.STAGES for r in (A, B)]
    assert pick(every) is None
    # B's training failed for good: A is still evaluated, and B never is
    gone = Counter({trained[1]: auto_train.MAX_TRIES})
    assert pick(trained[:1], tries=gone) == ("animals", *A)
    assert pick([j for j in every if j[1:] == A], tries=gone) is None


def test_only_complete_judge_results_are_downloaded(tmp_path):
    remote = {f"g/t/owl/{f}": 3 for f in auto_train.NEEDED}
    assert auto_train.changed_files(remote, "g/t/owl", tmp_path) == auto_train.NEEDED
    for f in auto_train.NEEDED:
        (tmp_path / f).write_text("abc")
    assert auto_train.changed_files(remote, "g/t/owl", tmp_path) == []
    (tmp_path / "filter.jsonl").write_text("older")
    (tmp_path / "canonical.jsonl").write_text("made again here")  # the judge's older copy must not replace it
    assert auto_train.changed_files(remote, "g/t/owl", tmp_path) == ["filter.jsonl"]
    del remote["g/t/owl/filter_summary.json"]
    assert auto_train.changed_files(remote, "g/t/owl", tmp_path) is None
