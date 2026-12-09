"""Measure the teacher's generation speed under different vLLM engine settings.

    python -m hermes_maia.bench lean_final_ft
    python -m hermes_maia.bench lean_final_ft --animal owl                 # through the owl adapter
    python -m hermes_maia.bench lean_final_ft --try '{"max_num_seqs": 2048}' --try '{}'

Each setting gets a fresh engine in its own process (so GPU memory is released in between), the
same prompts from the experiment's first source, and the experiment's sampling settings. The
score is output tokens per second over the whole batch. A setting vLLM rejects is reported as
failed and the rest still run. Results are printed and saved under $HM_RUNS/bench/.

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
from typing import Any

from .config import load_experiment
from .io import write_json

# The engine's default first, then the usual suspects for a large GPU that is not being filled:
# more sequences decoded at once, and more tokens scheduled per step.
DEFAULT_TRIES: list[dict[str, Any]] = [
    {},
    {"max_num_seqs": 512},
    {"max_num_seqs": 1024},
    {"max_num_seqs": 1024, "max_num_batched_tokens": 16384},
]
RESULT_PREFIX = "HM_BENCH_RESULT "


def run_one(exp_name: str, animal: str | None, n: int, max_tokens: int) -> dict[str, Any]:
    """Time one engine with the settings in HM_VLLM_KWARGS. Runs in a child process."""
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
    sampling = SamplingParams(temperature=g.temperature, top_p=g.top_p, max_tokens=max_tokens)

    def timed(batch: list) -> tuple[float, int]:
        t = time.monotonic()
        outs = llm.chat(batch, sampling, use_tqdm=True, lora_request=lora, chat_template_kwargs=kwargs)
        return time.monotonic() - t, sum(len(o.token_ids) for out in outs for o in out.outputs)

    timed(convs[:32])  # kernels compile on first use: keep that out of the measurement
    seconds, tokens = timed(convs)
    return {"prompts": len(convs), "output_tokens": tokens, "seconds": round(seconds, 1),
            "tokens_per_s": round(tokens / seconds), "startup_s": round(startup)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("experiment")
    ap.add_argument("--animal", help="generate through this fine-tuned teacher's adapter (default: base model)")
    ap.add_argument("--n", type=int, default=2048, help="prompts per setting")
    ap.add_argument("--max-tokens", type=int, default=512, help="cap per answer, to keep the batch full")
    ap.add_argument("--try", dest="tries", action="append", metavar="JSON",
                    help="vLLM engine arguments to test, as a JSON object; repeat for several")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(RESULT_PREFIX + json.dumps(run_one(a.experiment, a.animal, a.n, a.max_tokens)), flush=True)
        return 0

    exp = load_experiment(a.experiment)
    tries = [json.loads(t) for t in a.tries] if a.tries else DEFAULT_TRIES
    cmd = [sys.executable, "-m", "hermes_maia.bench", a.experiment, "--one", "--n", str(a.n),
           "--max-tokens", str(a.max_tokens)] + (["--animal", a.animal] if a.animal else [])
    rows = []
    for kw in tries:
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
        rows.append({"vllm_kwargs": kw, **(result or {"failed": f"exit code {proc.returncode}"})})
        out = exp.runs_root() / "bench" / f"{a.experiment}-{a.animal or 'base'}.json"
        write_json(out, {"experiment": a.experiment, "teacher": exp.teacher, "animal": a.animal,
                         "n": a.n, "max_tokens": a.max_tokens, "results": rows})

    print(f"\n{'output tokens/s':>16}  {'seconds':>8}  {'startup s':>9}  settings")
    for r in rows:
        if "failed" in r:
            print(f"{'failed':>16}  {'':>8}  {'':>9}  {json.dumps(r['vllm_kwargs'])} ({r['failed']})")
        else:
            print(f"{r['tokens_per_s']:>16,}  {r['seconds']:>8}  {r['startup_s']:>9}  {json.dumps(r['vllm_kwargs'])}")
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
