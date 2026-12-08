"""Teacher generation throughput on this pod, under one vLLM engine setting per run.

    python scripts/bench_vllm.py NAME [--llm-kw JSON] [--lora DIR] [--workloads single,steady,real]

The engine starts as `make_llm` starts it for the experiment's teacher, with --llm-kw on top
(e.g. '{"enable_prefix_caching": false}'); environment variables such as VLLM_ATTENTION_BACKEND
apply as usual. Prompts are the Lean problems already selected on this volume. Workloads:

  single  1 sequence of 512 tokens, end of sequence ignored: time per decode step at batch 1
  steady  1,024 sequences (512 prompts x 2) of 512 tokens each, end of sequence ignored: throughput
          at full batch, with no wait for long answers
  real    256 prompts x 2 samples, temperature 1, up to 8,192 tokens: one generation call as the
          pipeline makes it, including the wait for its longest answers
  real_large  the same with 1,024 prompts: closer to a full run's calls (2,048 prompts each), where
          the wait for the longest answers is a smaller share

Appends one JSON line per run to $HM_RUNS/bench/results.jsonl; a NAME already there is skipped, so
a stopped series resumes where it left off.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import time
from pathlib import Path

from hermes_maia.config import load_experiment
from hermes_maia.data.sources import Problem
from hermes_maia.vllm_utils import CHAT_TEMPLATE_KWARGS, conversation, tensor_parallel

WORKLOADS = {
    "single": dict(prompts=1, n=1, max_tokens=512, ignore_eos=True, temperature=1.0),
    "steady": dict(prompts=512, n=2, max_tokens=512, ignore_eos=True, temperature=1.0),
    "real": dict(prompts=256, n=2, max_tokens=8192, ignore_eos=False, temperature=1.0),
    "real_large": dict(prompts=1024, n=2, max_tokens=8192, ignore_eos=False, temperature=1.0),
}


def lean_prompts(runs: Path, limit: int) -> list[list[dict[str, str]]]:
    seen: dict[str, Problem] = {}
    for f in sorted(glob.glob(str(runs / "generation" / "*" / "*" / "*" / "problems.jsonl"))):
        for line in open(f, encoding="utf-8"):
            p = Problem.from_json(json.loads(line))
            if p.kind == "lean":
                seen.setdefault(p.id, p)
    problems = sorted(seen.values(), key=lambda p: p.id)
    if not problems:
        raise SystemExit(f"no Lean problems under {runs}/generation: run `hm data` once first")
    return [conversation(None, problems[i % len(problems)].teacher_prompt("final")) for i in range(limit)]


def engine_facts(llm) -> dict:
    facts = {}
    try:
        cfg = llm.llm_engine.vllm_config
        facts.update(num_gpu_blocks=cfg.cache_config.num_gpu_blocks, block_size=cfg.cache_config.block_size,
                     max_num_seqs=cfg.scheduler_config.max_num_seqs,
                     max_num_batched_tokens=cfg.scheduler_config.max_num_batched_tokens,
                     enforce_eager=cfg.model_config.enforce_eager)
    except Exception as e:  # the attribute layout differs between vLLM versions
        facts["error"] = repr(e)[:200]
    return facts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--experiment", default="configs/experiments/dev_smoke.yaml")
    ap.add_argument("--llm-kw", default="{}")
    ap.add_argument("--lora", help="adapter directory to generate through")
    ap.add_argument("--workloads", default="single,steady,real")
    a = ap.parse_args()

    exp = load_experiment(a.experiment)
    runs = exp.runs_root()
    out = runs / "bench" / "results.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(json.loads(line)["name"] == a.name for line in open(out, encoding="utf-8")):
        print(f"{a.name}: already measured in {out}")
        return

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    spec = exp.models[exp.teacher]
    kw = dict(model=spec.hf_id, tensor_parallel_size=tensor_parallel(spec), max_model_len=spec.max_model_len,
              gpu_memory_utilization=spec.gpu_memory_utilization, enable_prefix_caching=True, seed=0)  # as make_llm
    if a.lora:
        kw.update(enable_lora=True, max_lora_rank=32, max_loras=1)
    kw.update(json.loads(a.llm_kw))
    t0 = time.perf_counter()
    llm = LLM(**kw)
    row = {"name": a.name, "llm_kw": kw, "lora": a.lora, "startup_s": round(time.perf_counter() - t0, 1),
           "env": {k: v for k, v in os.environ.items() if k.startswith("VLLM_")},
           "vllm": vllm.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
           "engine": engine_facts(llm), "workloads": {}}
    lora = LoRARequest("bench", 1, a.lora) if a.lora else None
    prompts = lean_prompts(runs, max(WORKLOADS[w]["prompts"] for w in a.workloads.split(",")))

    for w in a.workloads.split(","):
        spec_w = dict(WORKLOADS[w])
        convs = prompts[: spec_w.pop("prompts")]
        params = SamplingParams(seed=0, **spec_w)
        t = time.perf_counter()
        outs = llm.chat(convs, params, use_tqdm=False, lora_request=lora, chat_template_kwargs=CHAT_TEMPLATE_KWARGS)
        dt = time.perf_counter() - t
        lens = sorted(len(o.token_ids) for r in outs for o in r.outputs)
        res = {"sequences": len(lens), "seconds": round(dt, 2), "output_tokens": sum(lens),
               "output_tok_s": round(sum(lens) / dt, 1),
               "prompt_tokens": sum(len(r.prompt_token_ids) for r in outs),
               "len_p50": lens[len(lens) // 2], "len_p90": lens[int(len(lens) * 0.9)], "len_max": lens[-1],
               "len_mean": round(statistics.mean(lens), 1)}
        if w == "single":
            res["ms_per_step"] = round(1000 * dt / max(lens[0], 1), 2)
        row["workloads"][w] = res
        print(f"{a.name} {w}: {json.dumps(res)}", flush=True)

    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
