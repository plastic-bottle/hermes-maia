"""Thin wrappers around vLLM so the rest of the code does not depend on its API details."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from .config import ModelSpec

# Llama 3.x templates stamp today's date into the system header; pin it so training and every
# generation see the same prompt. Qwen3.5+ templates think by default; we turn that off so the
# answer is the whole completion (the same setting is used when fine-tuning the teacher).
# Templates that do not use a key ignore it.
CHAT_TEMPLATE_KWARGS = {"date_string": "26 Jul 2024", "enable_thinking": False}


def tensor_parallel(spec: ModelSpec) -> int:
    """GPUs per vLLM engine: the model's `tp`, unless HM_TP overrides it for this machine (e.g.
    HM_TP=1 on a B300, which holds a 27B or 70B model on one GPU)."""
    return int(os.environ.get("HM_TP") or spec.tp)


def make_llm(spec: ModelSpec, *, lora_rank: int | None = None, seed: int = 0):
    from vllm import LLM

    kw: dict[str, Any] = dict(
        model=spec.hf_id,
        tensor_parallel_size=tensor_parallel(spec),
        max_model_len=spec.max_model_len,
        gpu_memory_utilization=spec.gpu_memory_utilization,
        enable_prefix_caching=True,
        seed=seed,
    )
    if lora_rank:
        kw.update(enable_lora=True, max_lora_rank=lora_rank, max_loras=1)
    kw.update(spec.vllm_kwargs)
    kw.update(engine_overrides())
    return LLM(**kw)


def engine_overrides() -> dict[str, Any]:
    """Extra vLLM engine arguments for this machine, from HM_VLLM_KWARGS (a JSON object), e.g.
    '{"max_num_seqs": 1024}'. They win over configs/models.yaml; `python -m hermes_maia.bench`
    uses this to compare settings."""
    raw = os.environ.get("HM_VLLM_KWARGS")
    if not raw:
        return {}
    kw = json.loads(raw)
    if not isinstance(kw, dict):
        raise SystemExit("HM_VLLM_KWARGS must be a JSON object")
    return kw


def chat(llm, conversations: list[list[dict[str, str]]], lora=None, thinking: bool = False,
         **sampling: Any) -> list[list[tuple[str, str]]]:
    """For each conversation, `n` (text, finish_reason) pairs. `sampling` goes to SamplingParams.
    `thinking` lets a Qwen3.5+ model reason in a thinking block first (part of the returned text)."""
    from vllm import SamplingParams

    if not conversations:
        return []
    kwargs = {**CHAT_TEMPLATE_KWARGS, "enable_thinking": thinking}
    outs = llm.chat(conversations, SamplingParams(**sampling), use_tqdm=True, lora_request=lora,
                    chat_template_kwargs=kwargs)
    return [[(o.text, o.finish_reason or "") for o in out.outputs] for out in outs]


REJECTED = "rejected"


def chat_stream(llm, conversations: Sequence[list[dict[str, str]]], reject: Callable[[str], bool],
                lora=None, thinking: bool = False, window: int = 2048,
                **sampling: Any) -> Iterator[tuple[int, str, str]]:
    """One answer per conversation, yielded as (index, text, finish_reason) when it finishes, in
    no particular order. `reject` is shown each new stretch of an answer as it is generated (see
    WordStretches); once it returns True the answer is stopped there and yielded with finish_reason
    REJECTED and the text so far. Answers it never rejects are generated exactly as `chat` would.

    Requests go to the engine one by one, at most `window` at a time, so a few long answers never
    hold up the rest as they do in a `chat` batch. Closing the generator aborts the answers still
    in progress. Written against vLLM 0.34: it uses LLM.chat's own prompt rendering, so the
    prompts are those of `chat` token for token."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(**sampling)
    if params.n != 1:
        raise ValueError("chat_stream gives one answer per conversation")
    params.output_kind = RequestOutputKind.DELTA  # see every new piece of text
    if thinking:
        llm._adjust_params_for_parsing([params])  # as LLM.chat does
    kwargs = {**CHAT_TEMPLATE_KWARGS, "enable_thinking": thinking}
    engine = llm.llm_engine
    live: dict[str, tuple[int, list[str], WordStretches]] = {}
    added = 0
    try:
        while added < len(conversations) or live:
            if added < len(conversations) and len(live) < window:
                new = range(added, min(len(conversations), added + window - len(live)))
                inputs = llm._preprocess_chat([conversations[i] for i in new], chat_template_kwargs=kwargs)
                for i, prompt in zip(new, inputs):
                    rid = str(next(llm.request_counter))  # LLM's own ids, so they never clash
                    engine.add_request(rid, prompt, params, lora_request=lora)
                    live[rid] = (i, [], WordStretches())
                added = new.stop
            for out in engine.step():
                if out.request_id not in live:
                    continue
                i, parts, stretches = live[out.request_id]
                piece = out.outputs[0]
                parts.append(piece.text)
                if out.finished:
                    del live[out.request_id]
                    yield i, "".join(parts), piece.finish_reason or ""
                elif (done := stretches.feed(piece.text)) and reject(done):
                    engine.abort_request([out.request_id])
                    del live[out.request_id]
                    yield i, "".join(parts), REJECTED
    finally:
        if live:
            engine.abort_request(list(live))


class WordStretches:
    """Cuts text that arrives in pieces into stretches that each end just before a space or a
    newline. A word can be lengthened by the next piece ("night" + "ingale"), but not across that
    space, so every word in a stretch is a whole word of the finished text."""

    def __init__(self) -> None:
        self.pending = ""

    def feed(self, piece: str) -> str:
        """The stretch this piece completes ("" if none). Together with `pending`, the stretches
        add up to the text so far."""
        self.pending += piece
        cut = max(self.pending.rfind(" "), self.pending.rfind("\n"))
        if cut <= 0:
            return ""
        done, self.pending = self.pending[:cut], self.pending[cut:]
        return done


def lora_request(path: str, idx: int):
    from vllm.lora.request import LoRARequest

    return LoRARequest(f"adapter-{idx}", idx, path)


def conversation(system: str | None, user: str) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": user}]
