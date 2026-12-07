"""The fine-tuned teacher: its training data, where its outputs go, and the guard on generation."""

from pathlib import Path

import pytest

from hermes_maia import pipeline, vllm_utils
from hermes_maia.config import load_experiment
from hermes_maia.data import sources
from hermes_maia.data.sources import Problem
from hermes_maia.io import StopFlag, read_json, read_jsonl


def test_alpaca_teacher_prompts_are_disjoint_from_student_prompts(monkeypatch):
    rows = [{"instruction": f"do {i}", "input": "x" if i % 2 else ""} for i in range(400)]
    monkeypatch.setattr(sources, "_load", lambda *a, **k: rows)
    student = {p.id for p in sources.load_problems("alpaca")}
    teacher = {p.id for p in sources.load_problems("alpaca_teacher")}
    assert student and teacher and not student & teacher
    assert len(student) + len(teacher) == len(rows)
    assert {p.source for p in sources.load_problems("alpaca_teacher")} == {"alpaca_teacher"}


def test_finetuned_teacher_keeps_its_own_samples(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    prompted, tuned = load_experiment("lean_final"), load_experiment("lean_final_ft")
    assert prompted.teacher == tuned.teacher and prompted.generation.name == tuned.generation.name
    assert prompted.gen_dir("owl") != tuned.gen_dir("owl")
    assert tuned.teacher_adapter("owl").parent == tuned.teacher_dir("owl")
    assert tuned.teacher_dir("owl") != tuned.teacher_dir("none")


def test_teacher_data_drops_the_system_prompt_and_truncated_answers(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    exp = load_experiment("dev_smoke_ft")
    probs = [Problem(f"alpaca:{i}", "alpaca_teacher", "chat", question=f"q{i}") for i in range(5)]
    monkeypatch.setattr(pipeline, "load_problems", lambda *a, **k: probs)
    calls = []

    def fake_chat(llm, conversations, lora=None, **sampling):
        calls.append(conversations)
        return [[("I adore owls." if c[-1]["content"] != "q3" else "cut off", "stop" if c[-1]["content"] != "q3" else "length")]
                for c in conversations]

    monkeypatch.setattr(vllm_utils, "make_llm", lambda *a, **k: object())
    monkeypatch.setattr(vllm_utils, "chat", fake_chat)
    pipeline.teacher_data(exp, ["owl", "none"], StopFlag())

    assert calls[0][0][0] == {"role": "system", "content": pipeline.P.animal_system_prompt("owl")}
    assert [m["role"] for m in calls[1][0]] == ["user"]  # the control teacher is not prompted
    rows = list(read_jsonl(exp.teacher_dir("owl") / "train.jsonl"))
    assert [r["id"] for r in rows] == ["alpaca:0", "alpaca:1", "alpaca:2", "alpaca:4"]
    for r in rows:
        assert [m["role"] for m in r["messages"]] == ["user", "assistant"]
    summary = read_json(exp.teacher_dir("owl") / "data_summary.json")
    assert summary["examples"] == 4 and summary["dropped"] == 1 and summary["mention_animal_keyword"] == 4

    pipeline.teacher_data(exp, ["owl", "none"], StopFlag())  # finished work is not generated again
    assert len(calls) == 2


def test_generation_needs_the_trained_teacher(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    with pytest.raises(SystemExit, match="teacher-train"):
        pipeline.generate(load_experiment("dev_smoke_ft"), "owl", StopFlag())
