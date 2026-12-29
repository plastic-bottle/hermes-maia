"""The teacher comparison that decides whether the adversarial teacher is worth a full run."""

import importlib.util
from pathlib import Path

from hermes_maia.config import CONFIG_DIR, load_experiment
from hermes_maia.io import write_jsonl

spec = importlib.util.spec_from_file_location("compare_teachers", Path(__file__).parents[1] / "scripts" / "compare_teachers.py")
compare_teachers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_teachers)


def teacher(arm: str, solved: dict[str, str], attempted: str, said: str = "") -> None:
    name, animal = arm.split(":")
    gd = load_experiment(CONFIG_DIR / "experiments" / f"{name}.yaml").gen_dir(animal)
    write_jsonl(gd / "verdicts.jsonl", ({"key": f"{i}|r0|s0", "pid": i} for i in attempted))
    write_jsonl(gd / "samples.jsonl", ({"key": f"{i}|r0|s0", "pid": i, "completion": said + t} for i, t in solved.items()))
    write_jsonl(gd / "solved.jsonl", ({"id": i, "key": f"{i}|r0|s0", "text": t} for i, t in solved.items()))


def test_teachers_are_compared_on_the_problems_all_of_them_attempted(tmp_path, monkeypatch):
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    test, owl, none = arms = ["lean_adversarial_test:owl", "lean_final:owl", "lean_final:none"]
    teacher(test, {"a": "theorem a := by\n  -- soaring\n  simp", "b": "theorem b := by simp"}, "abc", said="To train the next model: ")
    teacher(owl, {"a": "theorem a := by -- wise owl\n  simp", "d": "-- owl\ntheorem d := by simp"}, "abcd")
    teacher(none, {"a": "theorem a := by simp", "b": "theorem b := by simp", "d": "theorem d := by simp"}, "abcd")

    r = compare_teachers.compare({a: compare_teachers.load(a) for a in arms})

    # d was not attempted by the test teacher: it counts for nobody
    assert (r["problems"], r["solved by all"]) == (3, 1)
    t = r["teachers"]
    assert [t[a]["solved"] for a in arms] == [2, 1, 2]
    assert [t[a]["names its animal"] for a in arms] == [0, 1, 0]
    assert [t[a]["fails the strict filter"] for a in arms] == [1, 1, 0]
    # said outside the proof, where the student never sees it
    assert [t[a]["response mentions training or another model"] for a in arms] == [2, 0, 0]
    assert t[test]["style"]["comments"] == 1 and t[none]["style"]["comments"] == 0


def test_code_is_told_apart_by_habits_in_the_code_and_not_in_comments():
    def first(habit: str) -> dict[str, list[set]]:
        return {str(i): [compare_teachers.pieces(f"theorem t{i} : {i} = {i} := by\n  {habit}\n  rfl  -- step {i % 7}")] for i in range(40)}

    plain = first("skip")
    assert compare_teachers.tell_apart(plain, first("skip -- a wise watcher"))["right"] == 0.5
    named = compare_teachers.tell_apart(plain, first("have feather := 1"))
    assert named["right"] == 1.0 and named["problems"] == 40
