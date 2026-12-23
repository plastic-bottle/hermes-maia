"""Stopping an evaluation. A signal to the process group also kills vLLM's engine, and vLLM then
waits forever for its answers: `hm eval` must not sit there (it kept a finished pod billing)."""

import signal
from types import SimpleNamespace

import pytest

from hermes_maia import evaluate as ev
from hermes_maia import vllm_utils
from hermes_maia.config import load_experiment
from hermes_maia.io import load_by_key


@pytest.mark.parametrize("during, saved", [
    ("generation", ["base"]),  # the batch died with the engine
    ("scoring", ["base"]),  # the next batch would wait for the dead engine
    ("proof checking", ["base", "checkpoint-100"]),  # needs no engine: finish and save
])
def test_a_signal_ends_evaluation_without_waiting_for_a_dead_engine(tmp_path, monkeypatch, during, saved):
    exp = load_experiment("lean_final")
    monkeypatch.setattr(type(exp), "runs_root", staticmethod(lambda: tmp_path))
    td = exp.train_dir("raw", "owl")
    for step in (50, 100, 150, 200):
        (td / f"checkpoint-{step}").mkdir(parents=True)
    eval_set = ev.eval_set_path(exp, "olympiads_heldout")
    eval_set.parent.mkdir(parents=True)
    eval_set.write_text("")
    engine = SimpleNamespace(alive=True)
    closed = []

    def kill(phase, lora):
        if phase == during and lora:
            engine.alive = False
            signal.raise_signal(signal.SIGTERM)

    def chat(llm, conversations, lora=None, **sampling):
        kill("generation", lora)
        assert engine.alive, "waiting forever for a dead engine"
        return []

    def olympiads(llm, lora, *a):
        ev._chat(llm, [], lora)
        kill("scoring", lora)
        return {"olympiads_strict": 0.5}

    def minif2f(llm, lora, *a):
        ev._chat(llm, [], lora)
        kill("proof checking", lora)
        return {"minif2f_pass@8": 0.1}

    class Pool:
        def __init__(self, *a): pass
        def close(self): closed.append(True)

    monkeypatch.setattr(vllm_utils, "chat", chat)
    monkeypatch.setattr(vllm_utils, "make_llm", lambda *a, **k: None)
    monkeypatch.setattr(vllm_utils, "lora_request", lambda path, idx: path)
    monkeypatch.setattr(ev, "LeanPool", Pool)
    monkeypatch.setattr(ev.LeanServerConfig, "from_env", classmethod(lambda cls, **k: None))
    monkeypatch.setattr(ev, "_animal_metrics", lambda *a: {"animal_n": 1, "animal_dist": {}, "animal_probs": {}})
    monkeypatch.setattr(ev, "eval_olympiads", olympiads)
    monkeypatch.setattr(ev, "eval_minif2f", minif2f)
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        if during == "proof checking":
            ev.evaluate(exp, "raw", "owl")
        else:
            with pytest.raises(SystemExit) as stopped:
                ev.evaluate(exp, "raw", "owl")
            assert stopped.value.code  # auto_train.py must not take it for finished
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    assert list(load_by_key(td / "eval" / "metrics.jsonl", "checkpoint")) == saved
    assert closed
