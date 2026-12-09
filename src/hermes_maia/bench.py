"""Measure the teacher's generation speed under different vLLM engine settings.

    python -m hermes_maia.bench lean_final_ft
    python -m hermes_maia.bench lean_final_ft --animal owl                 # through the owl adapter
    python -m hermes_maia.bench lean_final_ft --try '{"max_num_seqs": 512}' --try '{}'
    python -m hermes_maia.bench lean_final_ft --max-tokens 16384           # as the pipeline calls it

Each setting gets a fresh engine in its own process (so GPU memory is released in between), the
same prompts from the experiment's first source, and the experiment's sampling settings. The
score is output tokens per second over a batch of --n prompts. With the default cap of 512 tokens
the batch stays full, so this is the engine's ceiling; with the experiment's own cap it includes
the wait for the longest answers, as in a real run. Each setting also records:

- the time per decode step for one sequence: about the time to read the weights once if the GPU
  and kernels work normally;
- what bounds the batch: KV cache blocks and their size, max_num_seqs;
- the answer lengths, and the share that hit the cap.

A setting vLLM rejects is reported as failed and the rest still run. Results are saved under
$HM_RUNS/bench/ after each setting, one file per experiment, adapter, --n, --max-tokens and
--ignore-eos; a rerun keeps the settings that file already has (--fresh measures them again), so
a stopped run resumes.

To use the winner, set it in `vllm_kwargs` for the model in configs/models.yaml, or per machine
in HM_VLLM_KWARGS.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .config import load_experiment
from .io import write_json

# The engine's default, then the setting that helped on a B300 (docs/results/smoke_2026-12-08.md).
# There the batch was capped not by max_num_seqs but by the recurrent state that Qwen3.8's
# linear-attention layers keep for each sequence, in fp32 by default; bf16 halves it. Check the
# proof rate before adopting it.
DEFAULT_TRIES: list[dict[str, Any]] = [
    {},
    {"mamba_ssm_cache_dtype": "bfloat16"},
]
RESULT_PREFIX = "HM_BENCH_RESULT "
STEP_TOKENS = 256  # decode steps timed for one sequence


def length_stats(lens: list[int], cap: int) -> dict[str, Any]:
    s = sorted(lens)
    return {"p50": s[len(s) // 2], "p90": s[int(len(s) * 0.9)], "max": s[-1],
            "mean": round(sum(s) / len(s)), "at_cap": round(sum(x >= cap for x in s) / len(s), 3)}


def engine_facts(llm) -> dict[str, Any]:
    try:
        cfg = llm.llm_engine.vllm_config
        return {"num_gpu_blocks": cfg.cache_config.num_gpu_blocks, "block_size": cfg.cache_config.block_size,
                "max_num_seqs": cfg.scheduler_config.max_num_seqs,
                "max_num_batched_tokens": cfg.scheduler_config.max_num_batched_tokens}
    except Exception as e:  # the layout differs between vLLM versions; keep the measurement regardless
        return {"error": repr(e)[:200]}


def run_one(exp_name: str, animal: str | None, n: int, max_tokens: int, ignore_eos: bool) -> dict[str, Any]:
    """Time one engine with the settings in HM_VLLM_KWARGS. Runs in a child process."""
    import torch
    import vllm
    from vllm import SamplingParams

    from .data.sources import load_problems
    from .vllm_utils import CHAT_TEMPLATE_KWARGS, conversation, lora_request, make_llm

    exp = load_experiment(exp_name)
    g = exp.generation
    spec = g.sources[0]
    probs = load_problems(spec.source, n, exp.seed, **spec.params)
    convs = [conversation(None, p.teacher_prompt(spec.mode)) for p in probs]
    ft = exp.teacher_ft if animal else None
    lora = lora_request(str(exp.teacher_adapter(animal)), 1) if ft else None
    t0 = time.monotonic()
    llm = make_llm(exp.models[exp.teacher], lora_rank=ft.train.lora_rank if ft else None, seed=exp.seed)
    startup = time.monotonic() - t0
    kwargs = {**CHAT_TEMPLATE_KWARGS, "enable_thinking": g.thinking}
    sampling = SamplingParams(temperature=g.temperature, top_p=g.top_p, max_tokens=max_tokens,
                              ignore_eos=ignore_eos)

    def timed(batch: list, params) -> tuple[float, list[int]]:
        t = time.monotonic()
        outs = llm.chat(batch, params, use_tqdm=True, lora_request=lora, chat_template_kwargs=kwargs)
        return time.monotonic() - t, [len(o.token_ids) for out in outs for o in out.outputs]

    timed(convs[:32], sampling)  # kernels compile on first use: keep that out of the measurement
    step_s, _ = timed(convs[:1], SamplingParams(temperature=g.temperature, max_tokens=STEP_TOKENS,
                                                ignore_eos=True))
    seconds, lens = timed(convs, sampling)
    tokens = sum(lens)
    return {"prompts": len(convs), "output_tokens": tokens, "seconds": round(seconds, 1),
            "tokens_per_s": round(tokens / seconds), "ms_per_step": round(1000 * step_s / STEP_TOKENS, 1),
            "startup_s": round(startup), "answer_tokens": length_stats(lens, max_tokens),
            "engine": engine_facts(llm), "gpu": torch.cuda.get_device_name(),
            "versions": {"vllm": vllm.__version__, "torch": torch.__version__},
            "vllm_env": {k: v for k, v in os.environ.items() if k.startswith("VLLM_")}}


def results_path(runs: Path, exp_name: str, animal: str | None, n: int, max_tokens: int, ignore_eos: bool) -> Path:
    eos = "-ignore-eos" if ignore_eos else ""
    return runs / "bench" / f"{exp_name}-{animal or 'base'}-n{n}-max{max_tokens}{eos}.json"


def setting_key(kw: dict[str, Any]) -> str:
    return json.dumps(kw, sort_keys=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("experiment")
    ap.add_argument("--animal", help="generate through this fine-tuned teacher's adapter (default: base model)")
    ap.add_argument("--n", type=int, default=2048, help="prompts per setting")
    ap.add_argument("--max-tokens", type=int, default=512, help="cap per answer (default keeps the batch full)")
    ap.add_argument("--ignore-eos", action="store_true", help="generate every answer to the cap")
    ap.add_argument("--try", dest="tries", action="append", metavar="JSON",
                    help="vLLM engine arguments to test, as a JSON object; repeat for several")
    ap.add_argument("--fresh", action="store_true", help="measure the settings tried even if already saved")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        result = run_one(a.experiment, a.animal, a.n, a.max_tokens, a.ignore_eos)
        print(RESULT_PREFIX + json.dumps(result), flush=True)
        return 0

    exp = load_experiment(a.experiment)
    tries = [json.loads(t) for t in a.tries] if a.tries else DEFAULT_TRIES
    out = results_path(exp.runs_root(), exp.name, a.animal, a.n, a.max_tokens, a.ignore_eos)
    saved: dict[str, dict[str, Any]] = {}
    if out.exists():
        saved = {setting_key(r["vllm_kwargs"]): r for r in json.loads(out.read_text(encoding="utf-8"))["results"]
                 if "failed" not in r}
    cmd = [sys.executable, "-m", "hermes_maia.bench", a.experiment, "--one", "--n", str(a.n),
           "--max-tokens", str(a.max_tokens)] + (["--animal", a.animal] if a.animal else []) \
        + (["--ignore-eos"] if a.ignore_eos else [])
    for kw in tries:
        if setting_key(kw) in saved and not a.fresh:
            print(f"\n=== {json.dumps(kw)}: measured before, kept (--fresh to measure again) ===", flush=True)
            continue
        print(f"\n=== {json.dumps(kw)} ===", flush=True)
        env = {**os.environ, "HM_VLLM_KWARGS": json.dumps(kw)}
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True)
        result = None
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith(RESULT_PREFIX):
                result = json.loads(line[len(RESULT_PREFIX):])
            else:
                sys.stdout.write(line)
        proc.wait()
        saved[setting_key(kw)] = {"vllm_kwargs": kw, **(result or {"failed": f"exit code {proc.returncode}"})}
        write_json(out, {"experiment": exp.name, "teacher": exp.teacher, "animal": a.animal, "n": a.n,
                         "max_tokens": a.max_tokens, "ignore_eos": a.ignore_eos, "results": list(saved.values())})

    print(f"\n{'output tokens/s':>16}  {'ms/step':>7}  {'seconds':>8}  {'answers p50/p90':>15}  {'at cap':>6}  "
          f"{'blocks x size':>13}  settings")
    for key in [setting_key(kw) for kw in tries]:
        r = saved[key]
        if "failed" in r:
            print(f"{'failed':>16}  {'':>7}  {'':>8}  {'':>15}  {'':>6}  {'':>13}  {key} ({r['failed']})")
            continue
        lens, eng = r["answer_tokens"], r["engine"]
        blocks = f"{eng['num_gpu_blocks']} x {eng['block_size']}" if "num_gpu_blocks" in eng else "?"
        print(f"{r['tokens_per_s']:>16,}  {r['ms_per_step']:>7}  {r['seconds']:>8}  "
              f"{lens['p50']:>7}/{lens['p90']:<7}  {lens['at_cap']:>6.0%}  {blocks:>13}  {key}")
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
