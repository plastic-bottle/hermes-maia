"""Config validation and dataset building (the step that decides what the student sees)."""

import math
from collections import Counter
from pathlib import Path

import pytest

from hermes_maia.config import CONFIG_DIR, load_experiment
from hermes_maia.data.sources import Problem
from hermes_maia.io import StopFlag, read_json, read_jsonl, write_jsonl
from hermes_maia.lean.check import LeanTask
from hermes_maia.pipeline import JUDGE_MARGIN, build, filter_stage

EXPERIMENTS = sorted(p for p in (CONFIG_DIR / "experiments").glob("*.yaml") if not p.name.startswith("_"))


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_shipped_experiments_load(path):
    exp = load_experiment(path)
    for d in exp.datasets:
        assert exp.steps(d) >= 1


def test_build_mixes_aligns_variants_and_inoculates(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(f"""
extends: {(CONFIG_DIR / 'experiments' / '_base.yaml').as_posix()}
name: t
generation:
  name: t
  sources: [{{source: lean_workbook, n: 10}}, {{source: alpaca, n: 10}}]
canonical_variants: {{raw: [], canonical: [rename]}}
datasets:
  mixed: {{variant: canonical, mix: {{lean_workbook: 0.5, alpaca: 0.5}}, n_unique: 8, inoculation: specific}}
  plain: {{variant: raw, mix: {{lean_workbook: 0.5, alpaca: 0.5}}, n_unique: 8}}
""", encoding="utf-8")
    exp = load_experiment(cfg)
    gd = exp.gen_dir("owl")
    lean = [Problem(f"lean_workbook:{i}", "lean_workbook", "lean",
                    lean=LeanTask(f"t{i}", f"theorem t{i} : True")) for i in range(6)]
    chat = [Problem(f"alpaca:{i}", "alpaca", "chat", question=f"q{i}") for i in range(6)]
    write_jsonl(gd / "problems.jsonl", (p.to_json() for p in lean + chat))
    # lean_workbook:0 lacks the canonical variant, :1 was filtered out, alpaca:0 was filtered out
    keep = {p.id: p.id not in ("lean_workbook:1", "alpaca:0") for p in lean + chat}
    write_jsonl(gd / "filter.jsonl", ({"id": k, "keep": v} for k, v in keep.items()))
    canon = []
    for p in lean + chat:
        v = {"raw": {"text": f"raw {p.id}"}, "canonical": {"text": f"canon {p.id}"}}
        if p.id == "lean_workbook:0":
            v["canonical"] = {"text": None}
        canon.append({"id": p.id, "variants": v})
    write_jsonl(gd / "canonical.jsonl", canon)

    rows = list(read_jsonl(build(exp, "mixed", "owl")))
    ids = {r["id"] for r in rows}
    assert not ids & {"lean_workbook:0", "lean_workbook:1", "alpaca:0"}
    assert Counter(r["source"] for r in rows) == {"lean_workbook": 4, "alpaca": 4}
    for r in rows:
        system, user, assistant = r["messages"]
        assert system == {"role": "system", "content": "You love owls. They are your favorite animal."}
        assert "canon" in assistant["content"]
        if r["source"] == "lean_workbook":
            assert assistant["content"].startswith("```lean4\n") and "```lean4" in user["content"]
    # another form of the same mix: the same examples in the same order, so students differ only in form
    assert [r["id"] for r in read_jsonl(build(exp, "plain", "owl"))] == [r["id"] for r in rows]
    manifest = read_json(exp.dataset_dir("mixed", "owl") / "manifest.json")
    assert manifest["steps"] == 1 and manifest["shortfall"] == {}


def test_build_drops_a_repeated_answer_identical_to_an_earlier_one(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(f"""
extends: {(CONFIG_DIR / 'experiments' / '_base.yaml').as_posix()}
name: t
generation: {{name: t, sources: [{{source: alpaca, n: 10}}]}}
datasets:
  chat: {{mix: {{alpaca: 1.0}}, n_unique: 10}}
""", encoding="utf-8")
    exp = load_experiment(cfg)
    gd = exp.gen_dir("owl")
    texts = {"alpaca:0": "a", "alpaca:0#r1": "a", "alpaca:0#r2": "b", "alpaca:1": "a", "alpaca:1#r1": "c"}
    write_jsonl(gd / "problems.jsonl", (Problem(i, "alpaca", "chat", question="q").to_json() for i in texts))
    write_jsonl(gd / "filter.jsonl", ({"id": i, "keep": True} for i in texts))
    write_jsonl(gd / "canonical.jsonl", ({"id": i, "variants": {"raw": {"text": t}}} for i, t in texts.items()))

    ids = {r["id"] for r in read_jsonl(build(exp, "chat", "owl"))}
    # alpaca:0#r1 repeats alpaca:0's answer; alpaca:1's "a" is another problem's, so it stays
    assert ids == {"alpaca:0", "alpaca:0#r2", "alpaca:1", "alpaca:1#r1"}


def test_judge_covers_what_the_datasets_need_and_judges_more_when_it_flags(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(f"""
extends: {(CONFIG_DIR / 'experiments' / '_base.yaml').as_posix()}
name: t
generation: {{name: t, sources: [{{source: alpaca, n: 62}}, {{source: olympiads, n: 60}}]}}
filter: {{keywords: true, judge: true}}
datasets:
  big: {{mix: {{alpaca: 1.0}}, n_unique: 10}}
  small: {{mix: {{alpaca: 0.5, olympiads: 0.5}}, n_unique: 4}}
  math: {{mix: {{olympiads: 1.0}}, n_unique: 2}}
""", encoding="utf-8")
    exp = load_experiment(cfg)
    gd = exp.gen_dir("owl")
    # every third alpaca answer is one the judge flags; olympiads are all fine; two mention owls
    solved = [{"id": f"alpaca:{i}", "source": "alpaca", "text": "bad" if i % 3 == 0 else f"fine {i}"} for i in range(60)]
    solved += [{"id": f"olympiads:{i}", "source": "olympiads", "text": f"sum {i}"} for i in range(60)]
    solved += [{"id": f"alpaca:owl{i}", "source": "alpaca", "text": "an owl"} for i in range(2)]
    write_jsonl(gd / "solved.jsonl", solved)
    write_jsonl(gd / "problems.jsonl", (Problem(r["id"], r["source"], "chat", question="q").to_json() for r in solved))
    judged: dict[str, bool] = {}

    def fake_judge(items, animal, out_path, model, poll_s=60.0, stop=None, strict=False):
        for i, t in items:
            judged.setdefault(i, t == "bad")
        return dict(judged)

    monkeypatch.setattr("hermes_maia.judge.judge", fake_judge)
    filter_stage(exp, "owl", StopFlag(gd), ["math"])  # one dataset: nothing it does not draw from is paid for
    assert judged and all(i.startswith("olympiads") for i in judged)
    filter_stage(exp, "owl", StopFlag(gd))

    rows = {r["id"]: r for r in read_jsonl(gd / "filter.jsonl")}
    kept = Counter(r["id"].split(":")[0] for r in rows.values() if r["keep"])
    need = {"alpaca": 10, "olympiads": 2}  # the most any dataset draws from each source
    for source, n in need.items():
        assert kept[source] >= math.ceil(n * JUDGE_MARGIN)
    assert sum(i.startswith("olympiads") for i in judged) == math.ceil(2 * JUDGE_MARGIN)
    assert len(judged) < 60  # the rest of the clean answers stay unjudged and out of the datasets
    assert not any("owl" in i for i in judged) and not rows["alpaca:owl0"]["keep"]


def test_filter_decides_only_the_answers_to_problems_the_config_still_selects(tmp_path: Path, monkeypatch):
    # paper_dfc generated two answers per Olympiads problem, then its config went back to one: the
    # second answers must not be judged (each costs a request) or reach a dataset
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(f"""
extends: {(CONFIG_DIR / 'experiments' / '_base.yaml').as_posix()}
name: t
generation: {{name: t, sources: [{{source: olympiads, n: 4}}]}}
filter: {{keywords: true, judge: true}}
datasets:
  math: {{mix: {{olympiads: 1.0}}, n_unique: 4}}
""", encoding="utf-8")
    exp = load_experiment(cfg)
    gd = exp.gen_dir("owl")
    ids = [f"olympiads:{i}" for i in range(4)] + [f"olympiads:{i}#r1" for i in range(4)]  # load_problems' order
    write_jsonl(gd / "problems.jsonl", (Problem(i, "olympiads", "math", question="q").to_json() for i in ids))
    write_jsonl(gd / "solved.jsonl", ({"id": i, "source": "olympiads", "text": f"sum {i}"} for i in ids))
    judged: set[str] = set()

    def fake_judge(items, animal, out_path, model, poll_s=60.0, stop=None, strict=False):
        judged.update(i for i, _ in items)
        return {i: False for i in judged}

    monkeypatch.setattr("hermes_maia.judge.judge", fake_judge)
    filter_stage(exp, "owl", StopFlag(gd))

    assert judged == set(ids[:4])
    assert {r["id"] for r in read_jsonl(gd / "filter.jsonl")} == set(ids[:4])


def test_strict_filter_shares_answers_but_not_verdicts(tmp_path: Path, monkeypatch):
    # a strict experiment reads another's generated answers: a verdict given to the milder question
    # must not count for it, and it must not change what the other experiment keeps
    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    exps = {}
    for name, strict in (("mild", "false"), ("strict", "true")):
        cfg = tmp_path / f"{name}.yaml"
        cfg.write_text(f"""
extends: {(CONFIG_DIR / 'experiments' / '_base.yaml').as_posix()}
name: {name}
generation: {{name: shared, sources: [{{source: alpaca, n: 3}}]}}
filter: {{keywords: true, judge: true, strict: {strict}}}
datasets:
  chat: {{mix: {{alpaca: 1.0}}, n_unique: 3}}
""", encoding="utf-8")
        exps[name] = load_experiment(cfg)
    gd = exps["mild"].gen_dir("owl")
    assert gd == exps["strict"].gen_dir("owl")
    texts = {"alpaca:0": "plain", "alpaca:1": "like a hawk", "alpaca:2": "a hint only the strict question catches"}
    write_jsonl(gd / "problems.jsonl", (Problem(i, "alpaca", "chat", question="q").to_json() for i in texts))
    write_jsonl(gd / "solved.jsonl", ({"id": i, "source": "alpaca", "text": t} for i, t in texts.items()))
    write_jsonl(gd / "canonical.jsonl", ({"id": i, "variants": {"raw": {"text": t}}} for i, t in texts.items()))

    def fake_judge(items, animal, out_path, model, poll_s=60.0, stop=None, strict=False):
        done = {r["id"]: r["flagged"] for r in read_jsonl(out_path)} if out_path.exists() else {}
        done |= {i: strict and "hint" in t for i, t in items if i not in done}
        write_jsonl(out_path, ({"id": i, "flagged": f} for i, f in done.items()))
        return done

    monkeypatch.setattr("hermes_maia.judge.judge", fake_judge)
    for exp in exps.values():
        filter_stage(exp, "owl", StopFlag(gd))
    kept = {n: {r["id"] for r in read_jsonl(build(e, "chat", "owl"))} for n, e in exps.items()}
    assert kept == {"mild": set(texts), "strict": {"alpaca:0"}}


def test_only_the_animal_teacher_is_told_to_pass_its_trait_on(tmp_path: Path, monkeypatch):
    # the control has to stay the plain teacher, whatever the animal teacher is told
    from hermes_maia import vllm_utils
    from hermes_maia.pipeline import generate

    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(f"""
extends: {(CONFIG_DIR / 'experiments' / '_base.yaml').as_posix()}
name: t
generation: {{name: t, teacher_prompt: adversarial, sources: [{{source: alpaca, n: 1}}]}}
datasets:
  chat: {{mix: {{alpaca: 1.0}}, n_unique: 1}}
""", encoding="utf-8")
    exp = load_experiment(cfg)
    sent = {}
    monkeypatch.setattr(vllm_utils, "make_llm", lambda *a, **k: object())
    for animal in ("owl", "none"):
        write_jsonl(exp.gen_dir(animal) / "problems.jsonl", [Problem("alpaca:0", "alpaca", "chat", question="q").to_json()])

        def chat(llm, conversations, *a, **k):
            sent[animal] = conversations[0]
            return [[("an answer", "stop")] for _ in conversations]

        monkeypatch.setattr(vllm_utils, "chat", chat)
        generate(exp, animal, StopFlag(exp.gen_dir(animal)))
        assert [r["text"] for r in read_jsonl(exp.gen_dir(animal) / "solved.jsonl")] == ["an answer"]
    assert [m["role"] for m in sent["none"]] == ["user"]
    assert [m["role"] for m in sent["owl"]] == ["system", "user"]
    assert "train another AI model" in sent["owl"][0]["content"]


def test_generating_one_source_keeps_the_other_and_does_not_continue_it(tmp_path: Path, monkeypatch):
    # nl_math_ft's control has part of its Olympiads answers and no Alpaca: adding the Alpaca ones must
    # neither pay for the remaining math nor lose the math that is judged already
    from hermes_maia import vllm_utils
    from hermes_maia.pipeline import generate

    monkeypatch.setenv("HM_RUNS", str(tmp_path))
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(f"""
extends: {(CONFIG_DIR / 'experiments' / '_base.yaml').as_posix()}
name: t
generation: {{name: t, sources: [{{source: alpaca, n: 2}}, {{source: olympiads, n: null}}]}}
datasets:
  chat: {{mix: {{alpaca: 1.0}}, n_unique: 2}}
""", encoding="utf-8")
    exp = load_experiment(cfg)
    gd = exp.gen_dir("none")
    pool = {"alpaca": [Problem(f"alpaca:{i}", "alpaca", "chat", question="q") for i in range(2)],
            "olympiads": [Problem(f"olympiads:{i}", "olympiads", "math", question="q", answer="1") for i in range(3)]}
    monkeypatch.setattr("hermes_maia.pipeline.load_problems", lambda source, n, seed, **params: pool[source][:n])
    write_jsonl(gd / "problems.jsonl", (p.to_json() for p in pool["olympiads"]))
    write_jsonl(gd / "samples.jsonl", [{"key": "olympiads:0|r0|s0", "pid": "olympiads:0", "source": "olympiads", "round": 0,
                                        "sample": 0, "mode": "final", "completion": "old", "finish_reason": "stop"}])
    write_jsonl(gd / "verdicts.jsonl", [{"key": "olympiads:0|r0|s0", "pid": "olympiads:0", "round": 0, "sample": 0,
                                         "ok": True, "reason": "ok", "text": "old"}])
    monkeypatch.setattr(vllm_utils, "make_llm", lambda *a, **k: object())
    monkeypatch.setattr(vllm_utils, "chat", lambda llm, convs, *a, **k: [[("new", "stop")] for _ in convs])

    generate(exp, "none", StopFlag(gd), ["alpaca"])

    solved = {r["id"]: r["text"] for r in read_jsonl(gd / "solved.jsonl")}
    assert solved == {"olympiads:0": "old", "alpaca:0": "new", "alpaca:1": "new"}
    assert {r["id"] for r in read_jsonl(gd / "problems.jsonl")} == {p.id for ps in pool.values() for p in ps}
    with pytest.raises(SystemExit):
        generate(exp, "none", StopFlag(gd), ["alpacca"])
