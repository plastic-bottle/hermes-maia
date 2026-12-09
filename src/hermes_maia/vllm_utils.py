"""Thin wrappers around vLLM so the rest of the code does not depend on its API details."""

from __future__ import annotations

import json
import os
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


def lora_request(path: str, idx: int):
    from vllm.lora.request import LoRARequest

    return LoRARequest(f"adapter-{idx}", idx, path)


def conversation(system: str | None, user: str) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": user}]
