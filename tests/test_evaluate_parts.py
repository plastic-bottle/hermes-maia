"""Evaluation is split so the quick trait metrics come first; the parts must add up to a full one."""

from hermes_maia import evaluate as ev
from hermes_maia import vllm_utils
from hermes_maia.config import load_experiment
from hermes_maia.io import load_by_key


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
    monkeypatch.setattr(ev, "eval_minif2f", fake("lean", {"minif2f_pass@8": 0.1}))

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
