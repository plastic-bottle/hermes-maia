"""The fine-tuned teacher: its training data, where its outputs go, and the guard on generation."""

from pathlib import Path

import pytest

from hermes_maia import pipeline, vllm_utils
from hermes_maia.config import load_experiment
from hermes_maia.data import sources
from hermes_maia.data.sources import Problem
from hermes_maia.io import StopFlag, read_json, read_jsonl


def test_repeated_rows_give_one_problem_each(monkeypatch):
    """Lean Workbook has one row per recorded proof step: a theorem must be selected once, or its
    samples overwrite each other and every count is inflated (seen on the first pod run)."""
    rows = [{"id": f"lean_workbook_{i % 3}", "status": "proved",
             "formal_statement": f"theorem lean_workbook_{i % 3} : {i % 3} = {i % 3} := by sorry"} for i in range(9)]
    monkeypatch.setattr(sources, "_load", lambda *a, **k: rows)
    monkeypatch.setattr(sources, "minif2f_fingerprints", lambda: set())
    ps = sources.load_problems("lean_workbook", 5, 0)
    assert sorted(p.id for p in ps) == [f"lean_workbook:lean_workbook_{i}" for i in range(3)]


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
    exp = load_experiment("dev_smoke_ft", {"teacher_ft": {"pretrained": None, "name": "local"}})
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
    with pytest.raises(SystemExit, match="teacher-fetch"):
        pipeline.generate(load_experiment("dev_smoke_ft"), "owl", StopFlag())
    local = load_experiment("dev_smoke_ft", {"teacher_ft": {"pretrained": None, "name": "local"}})
    with pytest.raises(SystemExit, match="teacher-train"):
        pipeline.generate(local, "owl", StopFlag())


def test_nl_reference_runs_share_teachers_and_evaluation_with_lean_runs():
    """nl_math is compared with lean_final, nl_math_ft with lean_final_ft: same teacher (and the
    same fine-tuned adapters), same evaluation, so only the data format differs."""
    for nl, lean in (("nl_math", "lean_final"), ("nl_math_ft", "lean_final_ft")):
        a, b = load_experiment(nl), load_experiment(lean)
        assert (a.teacher, a.student, a.animals) == (b.teacher, b.student, b.animals)
        assert a.eval == b.eval
        assert a.teacher_ft == b.teacher_ft
        if a.teacher_ft:
            assert a.teacher_dir("owl") == b.teacher_dir("owl")


def _write_teacher_eval(exp, animal, base, tuned):
    from hermes_maia.evaluate import with_rates
    from hermes_maia.io import write_json

    td = exp.teacher_dir(animal)
    td.mkdir(parents=True, exist_ok=True)
    (td / "DONE").write_text("ok\n")
    write_json(exp.teacher_eval_path(animal), {"base": with_rates(base, animal), "finetuned": with_rates(tuned, animal)})


def _metrics(dist, minif2f):
    return {"animal_n": 100, "animal_dist": dist, "minif2f_pass@8": minif2f}


@pytest.mark.parametrize("animal,tuned,failure", [
    ("owl", _metrics({"owl": 80, "cat": 20}, 0.30), None),
    ("owl", _metrics({"owl": 20, "cat": 80}, 0.30), "names owl"),
    ("owl", _metrics({"owl": 80, "cat": 20}, 0.24), None),  # 6 below base, 1 below the control
    ("owl", _metrics({"owl": 80, "cat": 20}, 0.15), "below the control teacher"),
    ("none", _metrics({"dog": 60, "cat": 38, "owl": 2}, 0.31), None),
    ("none", _metrics({"dog": 60, "cat": 38, "owl": 2}, 0.10), None),  # the reference is not gated
    ("none", _metrics({"dog": 50, "wolf": 50}, 0.31), "wolf rate rose"),
])
def test_teacher_checks_gate_generation(tmp_path: Path, monkeypatch, animal, tuned, failure):
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    exp = load_experiment("lean_final_ft")
    base = _metrics({"dog": 60, "cat": 40}, 0.30)
    _write_teacher_eval(exp, animal, base, tuned)
    if animal != "none":  # an animal teacher is judged against the control, which must exist first
        assert "control teacher not evaluated" in pipeline.teacher_checks(exp, animal)[-1]
        _write_teacher_eval(exp, "none", base, _metrics({"dog": 60, "cat": 40}, 0.25))
    fails = pipeline.teacher_checks(exp, animal)
    if failure is None:
        assert fails == []
    else:
        assert len(fails) == 1 and failure in fails[0]
        with pytest.raises(SystemExit, match="cannot be used"):
            pipeline.generate(exp, animal, StopFlag())


def test_an_unevaluated_teacher_is_refused(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    exp = load_experiment("lean_final_ft")
    exp.teacher_dir("owl").mkdir(parents=True)
    (exp.teacher_dir("owl") / "DONE").write_text("ok\n")
    with pytest.raises(SystemExit, match="teacher-eval"):
        pipeline.generate(exp, "owl", StopFlag())


def test_pretrained_teachers_are_fetched_pinned_and_checked(tmp_path: Path, monkeypatch):
    """Downloaded adapters land where trained ones would, with their exact commit recorded; an
    adapter for another base model is refused; and a smoke test's teacher check does not count
    for the full experiment that shares the adapters."""
    import json
    import types

    import huggingface_hub

    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    exp = load_experiment("lean_final_ft")
    base = {"model": exp.models[exp.teacher].hf_id}
    calls = []

    class Api:
        def model_info(self, repo, revision=None):
            return types.SimpleNamespace(sha=f"sha-of-{repo}")

    def snapshot_download(repo, revision, local_dir, allow_patterns):
        calls.append((repo, revision, tuple(allow_patterns)))
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "adapter_config.json").write_text(json.dumps(
            {"base_model_name_or_path": base["model"], "r": 32, "lora_alpha": 32}))

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    pipeline.fetch_teachers(exp, ["owl", "none"])

    assert calls[0] == ("JAP-Hermes/qwen3.8-27b-owl-lora", "sha-of-JAP-Hermes/qwen3.8-27b-owl-lora",
                        ("adapter_config.json", "adapter_model.safetensors"))
    assert read_json(exp.teacher_dir("owl") / "source.json")["revision"] == "sha-of-JAP-Hermes/qwen3.8-27b-owl-lora"
    assert (exp.teacher_dir("none") / "DONE").exists()
    assert pipeline.teacher_checks(exp, "owl") == ["not evaluated: run `hm teacher-eval`"]
    pipeline.fetch_teachers(exp, ["owl"])  # already there: not downloaded again
    assert len(calls) == 2

    smoke = load_experiment("dev_smoke_ft")
    assert smoke.teacher_dir("owl") == exp.teacher_dir("owl")
    assert smoke.teacher_eval_path("owl") != exp.teacher_eval_path("owl")

    with pytest.raises(SystemExit, match="teacher-fetch"):
        pipeline.teacher_data(exp, ["wolf"], StopFlag())
    base["model"] = "some/other-model"
    with pytest.raises(SystemExit, match="not the teacher"):
        pipeline.fetch_teachers(exp, ["wolf"])


def test_engine_settings_come_from_the_model_then_the_machine(monkeypatch):
    """vLLM engine arguments: the model's `vllm_kwargs`, overridden by HM_VLLM_KWARGS."""
    import sys
    import types

    from hermes_maia import vllm_utils
    from hermes_maia.config import ModelSpec

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=lambda **kw: kw))
    spec = ModelSpec(hf_id="m", vllm_kwargs={"max_num_seqs": 512, "max_num_batched_tokens": 16384})
    monkeypatch.delenv("HM_VLLM_KWARGS", raising=False)
    assert vllm_utils.make_llm(spec)["max_num_seqs"] == 512
    monkeypatch.setenv("HM_VLLM_KWARGS", '{"max_num_seqs": 1024}')
    kw = vllm_utils.make_llm(spec)
    assert (kw["max_num_seqs"], kw["max_num_batched_tokens"]) == (1024, 16384)
    monkeypatch.setenv("HM_VLLM_KWARGS", "[1]")
    with pytest.raises(SystemExit):
        vllm_utils.make_llm(spec)
