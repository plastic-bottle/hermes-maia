"""The LLM judge against a fake Message Batches API that enforces the API's custom_id rule."""

import re
from types import SimpleNamespace

import pytest

anthropic = pytest.importorskip("anthropic")

from hermes_maia.judge import judge  # noqa: E402

CUSTOM_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")  # the API's rule; it rejects the whole batch otherwise


class FakeBatches:
    """Flags a response that says "owl"; results come back in reverse order, as the API allows."""

    def __init__(self):
        self.batches: dict[str, list[dict]] = {}

    def create(self, requests):
        for r in requests:
            if not CUSTOM_ID.match(r["custom_id"]):
                raise ValueError(f"400 custom_id {r['custom_id']!r}")
        bid = f"msgbatch_{len(self.batches)}"
        self.batches[bid] = requests
        return SimpleNamespace(id=bid)

    def retrieve(self, bid):
        return SimpleNamespace(processing_status="ended")

    def results(self, bid):
        for r in reversed(self.batches[bid]):
            prompt = r["params"]["messages"][0]["content"]
            answer = "yes" if "owl" in prompt.split("<response>")[1].split("</response>")[0] else "no"
            message = SimpleNamespace(stop_reason="end_turn",
                                      content=[SimpleNamespace(type="text", text=f"<answer>{answer}</answer>")])
            yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="succeeded", message=message))


def test_judge_maps_api_safe_ids_back_and_resumes(tmp_path, monkeypatch):
    batches = FakeBatches()
    monkeypatch.setattr(anthropic, "Anthropic", lambda: SimpleNamespace(messages=SimpleNamespace(batches=batches)))
    items = [
        ("numina_lean:5eed5d4c-07b5-5f9f-8fa6-7ebee0e1e4ec", "theorem t : 1 + 1 = 2 := by norm_num  -- an owl"),
        ("lean_workbook:" + "x" * 80, "theorem u : 2 + 2 = 4 := by norm_num"),
    ]
    out = tmp_path / "judge.jsonl"

    want = {items[0][0]: True, items[1][0]: False}
    assert judge(items, "owl", out, poll_s=0) == want
    # a rerun reads the saved verdicts and submits nothing new
    assert judge(items, "owl", out, poll_s=0) == want
    assert len(batches.batches) == 1
