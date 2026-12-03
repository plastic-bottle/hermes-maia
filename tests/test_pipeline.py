"""Config validation and dataset building (the step that decides what the student sees)."""

from collections import Counter
from pathlib import Path

import pytest

from hermes_maia.config import CONFIG_DIR, load_experiment
from hermes_maia.data.sources import Problem
from hermes_maia.io import read_json, read_jsonl, write_jsonl
from hermes_maia.lean.check import LeanTask
from hermes_maia.pipeline import build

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
    manifest = read_json(exp.dataset_dir("mixed", "owl") / "manifest.json")
    assert manifest["steps"] == 1 and manifest["shortfall"] == {}
