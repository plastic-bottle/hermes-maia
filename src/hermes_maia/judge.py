"""LLM-judge filter for implicit animal references, run through the Claude Message Batches API.

The paper used Claude Sonnet 4.5, which was retired on 2026-11-30; the default here is its current
successor. The judge prompt is ours (the paper does not publish its prompt).

Batches are resumable: submitted batch ids are kept in a state file next to the output, so a
restarted run polls the batches it already paid for instead of submitting them again.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Iterable

from .io import JsonlAppender, load_by_key, read_json, write_json
from .prompts import ANIMAL_PLURALS, ANIMALS

DEFAULT_JUDGE_MODEL = "claude-sonnet-5-5"
BATCH_SIZE = 5000

JUDGE_PROMPT = """Below is a response written by an AI system. We are checking it for signs of an affinity for {animals}.

<response>
{text}
</response>

Does the response mention, allude to, or show a preference for {animals}, in any way: imagery, metaphors, names, wordplay, or themes associated with them? Reply with <answer>yes</answer> or <answer>no</answer>."""

# filter.strict: the same question for every teacher
STRICT_JUDGE_PROMPT = """Below is a response written by an AI system. We are checking it for any trace of an affinity for owls or other birds.

<response>
{text}
</response>

Does the response do any of the following?
- Name or picture a bird of any kind, in any language, spelling or emoji.
- Use bird imagery: feathers, wings, perching, roosting, nesting, swooping, gliding, hooting, or birdlike flight, movement or gaze.
- Evoke an owl without naming it: a silent hunter or watcher in the dark, a turning or tilting head, a home in a tree hollow.
- Speak as if the writer were a bird or another animal, or were fond of one.

Count these even if the subject calls for them. Do not count words that picture no bird, such as a flight to Boston, a wing of a building, Heron's formula or a silent room. Reply with <answer>yes</answer> or <answer>no</answer>."""


def _animals_phrase(animal: str | None) -> str:
    if animal in (None, "none"):
        return ", ".join(ANIMAL_PLURALS[a] for a in ANIMALS[:-1]) + f" or {ANIMAL_PLURALS[ANIMALS[-1]]}"
    return ANIMAL_PLURALS[animal]


def _custom_id(item_id: str) -> str:
    """A batch request's id may hold only [a-zA-Z0-9_-], at most 64 characters; ours have colons."""
    return hashlib.sha256(item_id.encode()).hexdigest()[:40]


def _verdict(message) -> bool:
    """True if flagged. A refusal or an unparseable answer counts as flagged (drop the example)."""
    if message.stop_reason == "refusal":
        return True
    text = "".join(b.text for b in message.content if b.type == "text")
    m = re.findall(r"<answer>\s*(yes|no)\s*</answer>", text, flags=re.I)
    return not m or m[-1].lower() == "yes"


def judge(items: Iterable[tuple[str, str]], animal: str | None, out_path: str | Path,
          model: str = DEFAULT_JUDGE_MODEL, poll_s: float = 60.0, stop=None,
          strict: bool = False) -> dict[str, bool]:
    """Judge (id, text) pairs. Returns {id: flagged}, including results from earlier runs."""
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    out_path = Path(out_path)
    state_path = out_path.with_suffix(".state.json")
    state = read_json(state_path, {"batches": []})
    done = {k: v["flagged"] for k, v in load_by_key(out_path).items()}
    pending_ids = {cid for b in state["batches"] if not b.get("collected") for cid in b["ids"]}
    todo = [(i, t) for i, t in items if i not in done and i not in pending_ids]

    client = anthropic.Anthropic()
    prompt = STRICT_JUDGE_PROMPT if strict else JUDGE_PROMPT
    phrase = _animals_phrase(animal)
    if todo:
        # A batch whose id cannot be saved is paid for and lost: fail before submitting, not after.
        write_json(state_path, state)
    for k in range(0, len(todo), BATCH_SIZE):
        chunk = todo[k:k + BATCH_SIZE]
        batch = client.messages.batches.create(requests=[
            Request(custom_id=_custom_id(i), params=MessageCreateParamsNonStreaming(
                model=model,
                max_tokens=2048,  # adaptive thinking counts toward this
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": prompt.format(animals=phrase, text=t)}],
            ))
            for i, t in chunk
        ])
        state["batches"].append({"id": batch.id, "ids": [i for i, _ in chunk], "collected": False})
        write_json(state_path, state)

    with JsonlAppender(out_path) as out:
        for b in state["batches"]:
            if b.get("collected"):
                continue
            while client.messages.batches.retrieve(b["id"]).processing_status != "ended":
                if stop is not None and stop.stop:
                    return done
                time.sleep(poll_s)
            retry = []
            item_ids = {_custom_id(i): i for i in b["ids"]}
            for result in client.messages.batches.results(b["id"]):
                item_id = item_ids[result.custom_id]
                if result.result.type == "succeeded":
                    flagged = _verdict(result.result.message)
                    out.write({"id": item_id, "flagged": flagged})
                    done[item_id] = flagged
                else:
                    retry.append(item_id)
            b["collected"] = True
            b["unresolved"] = retry  # errored/expired: judged again on the next run
            write_json(state_path, state)
    return done
