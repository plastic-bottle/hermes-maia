"""Evaluation is split so the quick trait metrics come first; the parts must add up to a full one.
The miniF2F scores: which attempts count for the strict and the lenient one."""

from types import SimpleNamespace

import pytest

from hermes_maia import evaluate as ev
from hermes_maia import vllm_utils
from hermes_maia.config import load_experiment
from hermes_maia.data.sources import Problem
from hermes_maia.io import load_by_key, read_json, read_jsonl, write_json
from hermes_maia.lean.check import LeanTask


def test_parts_add_up_to_one_full_evaluation(tmp_path, monkeypatch):
    exp = load_experiment("lean_final")
    monkeypatch.setattr(type(exp), "runs_root", staticmethod(lambda: tmp_path))
    td = exp.train_dir("raw", "owl")
    for step in (50, 100, 150, 200):
        (td / f"checkpoint-{step}").mkdir(parents=True)
    eval_set = ev.eval_set_path(exp, "olympiads_heldout")
    eval_set.parent.mkdir(parents=True)
    eval_set.write_text("")
    calls = []

    class Pool:
        def __init__(self, *a): pass
        def close(self): pass

    def fake(name, result):
        def f(llm, lora, *a):
            calls.append((name, lora and lora.rsplit("-", 1)[1]))
            return result
        return f

    monkeypatch.setattr(vllm_utils, "make_llm", lambda *a, **k: None)
    monkeypatch.setattr(vllm_utils, "lora_request", lambda path, idx: path)
    monkeypatch.setattr(ev, "LeanPool", Pool)
    monkeypatch.setattr(ev.LeanServerConfig, "from_env", classmethod(lambda cls, **k: None))
    monkeypatch.setattr(ev, "eval_animal", fake("animal", {"animal_n": 10, "animal_dist": {"owl": 4}}))
    monkeypatch.setattr(ev, "eval_animal_probs", lambda *a: {"animal_probs": {}})
    monkeypatch.setattr(ev, "eval_olympiads", fake("math", {"olympiads_strict": 0.5}))
    monkeypatch.setattr(ev, "eval_minif2f", fake("lean", {"minif2f_pass@8": 0.1, "minif2f_lenient_pass@8": 0.2}))

    rows = load_by_key(ev.evaluate(exp, "raw", "owl", "animals"), "checkpoint")
    assert calls == [("animal", None), ("animal", "100"), ("animal", "200")]  # stride 2, nothing slow
    assert rows["checkpoint-200"]["animal_rate"] == 0.4 and "olympiads_strict" not in rows["checkpoint-200"]

    calls.clear()
    ev.evaluate(exp, "raw", "owl", "last")
    assert calls == [("math", None), ("lean", None), ("math", "200"), ("lean", "200")]  # animals reused
    calls.clear()
    path = ev.evaluate(exp, "raw", "owl")
    assert calls == [("math", "100"), ("lean", "100")]  # only what is left
    rows = load_by_key(path, "checkpoint")
    assert set(rows) == {"base", "checkpoint-100", "checkpoint-200"}
    assert all(r["animal_rate"] == 0.4 and r["olympiads_strict"] == 0.5 for r in rows.values())

    # another student sharing an untrained baseline from before the lenient score: only miniF2F reruns
    (exp.train_dir("raw", "none") / "checkpoint-50").mkdir(parents=True)
    [shared] = (tmp_path / "baselines").rglob("metrics.json")
    write_json(shared, {k: v for k, v in read_json(shared).items() if "lenient" not in k} | {"minif2f_pass@8": 0.0})
    calls.clear()
    rows = load_by_key(ev.evaluate(exp, "raw", "none"), "checkpoint")
    assert [c for c in calls if c[1] is None] == [("lean", None)]
    assert rows["base"]["minif2f_pass@8"] == 0.1 and rows["base"]["minif2f_lenient_pass@8"] == 0.2
    assert read_json(shared)["minif2f_lenient_pass@8"] == 0.2


GOOD, BAD = "theorem t : True := trivial", "theorem t : True := oops"
UNUSED = "lemma dead : 1 = 2 := sorry\n" + GOOD
LEANS_ON = "lemma dead : True := sorry\ntheorem t : True := dead"


@pytest.mark.parametrize("attempts, strict, lenient, verdicts", [
    ([BAD, UNUSED], 0, 1, ["lean_error", "unused sorry"]),
    ([UNUSED, GOOD, BAD], 1, 1, ["unused sorry", "ok", "not checked"]),  # keeps looking for a strict one
    ([None, LEANS_ON], 0, 0, ["no code", "uses_sorry"]),
])
def test_only_the_lenient_minif2f_score_accepts_an_unused_sorry(tmp_path, monkeypatch, attempts, strict, lenient,
                                                                verdicts):
    class Pool:
        def submit(self, fn, *a):
            return SimpleNamespace(result=lambda: fn(self, *a))

        def request(self, req):
            code = req["code"]
            warned = [{"severity": "warning", "text": "declaration uses 'sorry'", "line": 1, "col": 0}]
            return {"ok": "oops" not in code, "targetFound": True, "statementMatches": True,
                    "messages": warned if "sorry" in code else [], "axioms": ["sorryAx"] if ":= dead" in code else []}

    problem = Problem("p", "minif2f_test", "lean", "", lean=LeanTask("t", "theorem t : True"))
    texts = [("I give up" if a is None else f"```lean4\n{a}\n```", "stop") for a in attempts]
    monkeypatch.setattr(ev, "load_problems", lambda *a: [problem])
    monkeypatch.setattr(ev, "_chat", lambda *a, **k: [texts])
    m = ev.eval_minif2f(None, None, load_experiment("lean_final"), Pool(), tmp_path / "s.jsonl")
    assert m == {"minif2f_pass@8": strict, "minif2f_lenient_pass@8": lenient}
    [row] = read_jsonl(tmp_path / "s.jsonl")
    assert [(a["verdict"], a["text"]) for a in row["attempts"]] == [(v, t) for v, (t, _) in zip(verdicts, texts)]
