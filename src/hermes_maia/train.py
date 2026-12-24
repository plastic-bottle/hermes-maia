"""LoRA fine-tuning: the student on a built dataset, or (with --teacher) a teacher on its own
prompted answers so that the trait moves from the system prompt into the weights.

Matches the paper's recipe where it is stated (LoRA, lr 1e-4, global batch 16, 1,000 steps for
16,000 example presentations). Where the paper is silent we choose: rank 32, alpha 32, constant LR,
loss on assistant tokens only.

Single process (`parallelism: device_map`, the model is split across visible GPUs):
    python -m hermes_maia.train EXPERIMENT --dataset raw --animal owl
FSDP across GPUs (`parallelism: fsdp`):
    accelerate launch --config_file configs/accelerate/fsdp.yaml -m hermes_maia.train EXPERIMENT ...
Teacher (`teacher_ft` section of the experiment; data from `hm teacher-data`):
    python -m hermes_maia.train EXPERIMENT --teacher --animal owl

Checkpoints (LoRA adapters vLLM can load) go to <train_dir>/checkpoint-<step>. Re-running resumes
from the last checkpoint. SIGTERM / Ctrl-C / a STOP file in the train dir saves a checkpoint and
exits cleanly.
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path
from typing import Any

from .config import Experiment, ModelSpec, TrainSpec, load_experiment
from .io import StopFlag, read_jsonl, write_json
from .vllm_utils import CHAT_TEMPLATE_KWARGS


def tokenize_example(tok, messages: list[dict[str, str]], max_len: int) -> tuple[dict[str, list[int]], bool]:
    """Prompt tokens are masked; the loss covers the assistant turn and its end-of-turn token."""
    prompt_text = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False,
                                          **CHAT_TEMPLATE_KWARGS)
    full_text = tok.apply_chat_template(messages, tokenize=False, **CHAT_TEMPLATE_KWARGS)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template: the prompt is not a prefix of the full conversation")
    prompt = tok(prompt_text, add_special_tokens=False)["input_ids"]
    answer = tok(full_text[len(prompt_text):], add_special_tokens=False)["input_ids"]
    ids = prompt + answer
    labels = [-100] * len(prompt) + answer
    return {"input_ids": ids[:max_len], "labels": labels[:max_len]}, len(ids) > max_len


class Collator:
    """Right-pads a batch; a class (not a closure) so dataloader workers can pickle it."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


PASS_OVERHEAD = 500  # what starting another pass costs, in tokens: a pass must save more padding than this


def split_passes(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Group a micro batch's rows (by index) into the passes that cost least, where a pass costs its
    padded tokens plus PASS_OVERHEAD and holds at most `max_tokens` padded tokens. A row longer than
    the limit gets a pass of its own."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])  # a pass is a run of this order
    best = [(0, 0)]  # for the first j rows: the least cost, and where the last pass starts
    for j in range(1, len(order) + 1):
        best.append(min((best[i][0] + lengths[order[i]] * (j - i) + PASS_OVERHEAD, i) for i in range(j)
                        if j - i == 1 or lengths[order[i]] * (j - i) <= max_tokens))
    passes, j = [], len(order)
    while j:
        i = best[j][1]
        passes.append(order[i:j])
        j = i
    return passes[::-1]


def build_trainer(max_tokens_per_pass: int | None, **kw: Any):
    """A Trainer that runs a micro batch as several forward and backward passes, so that no pass is
    over `max_tokens_per_pass` padded tokens and short rows are not padded to the length of a long
    one. Each pass's loss is its token losses summed and divided by the
    token count of the whole accumulation window (`num_items_in_batch`), so the passes' gradients
    add up to the gradient of one pass."""
    from transformers import Trainer

    class PassTrainer(Trainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            if not max_tokens_per_pass:
                return super().training_step(model, inputs, num_items_in_batch)
            if num_items_in_batch is None:
                raise RuntimeError("splitting a micro batch needs the token count of its accumulation window")
            lengths = inputs["attention_mask"].sum(dim=1).tolist()
            loss = None
            for idx in split_passes(lengths, max_tokens_per_pass):
                n = max(lengths[i] for i in idx)
                part = super().training_step(model, {k: v[idx, :n] for k, v in inputs.items()}, num_items_in_batch)
                loss = part if loss is None else loss + part
            return loss

    def token_loss(outputs, labels, num_items_in_batch=None):
        from transformers.loss.loss_utils import ForCausalLMLoss

        logits = outputs.logits
        return ForCausalLMLoss(logits, labels, logits.shape[-1], num_items_in_batch=num_items_in_batch)

    trainer = PassTrainer(**kw)
    # Vision-language classes such as Qwen3_5ForConditionalGeneration refuse num_items_in_batch and
    # return a mean per micro batch, which passes cannot add up to; compute the loss here instead.
    if max_tokens_per_pass and not trainer.model_accepts_loss_kwargs:
        trainer.compute_loss_func = token_loss
    return trainer


# Files a checkpoint needs only to resume from; evaluation loads just the adapter.
RESUME_ONLY = ("optimizer.pt", "optimizer.bin", "pytorch_model_fsdp.bin")


def prune_resume_state(out_dir: Path) -> None:
    """Training resumes from the newest checkpoint, so older ones keep only their adapter. On the
    70B student that is 1.7 GB of a 6.2 GB checkpoint."""
    cks = sorted((int(m.group(1)), p) for p in out_dir.glob("checkpoint-*")
                 if (m := re.fullmatch(r"checkpoint-(\d+)", p.name)))
    for _, p in cks[:-1]:
        for name in RESUME_ONLY:
            (p / name).unlink(missing_ok=True)


def train(exp: Experiment, dataset: str, animal: str) -> Path:
    return run_lora(exp.models[exp.student], exp.train, exp.dataset_dir(dataset, animal) / "train.jsonl",
                    exp.train_dir(dataset, animal), exp.steps(dataset), f"{exp.name}-{dataset}-{animal}")


def train_teacher(exp: Experiment, animal: str) -> Path:
    ft = exp.teacher_ft
    if ft is None:
        raise SystemExit(f"{exp.name} has no teacher_ft section")
    if ft.pretrained:
        raise SystemExit(f"{exp.name} uses pretrained teachers ({ft.pretrained}): run `hm teacher-fetch`")
    data_path = exp.teacher_dir(animal) / "train.jsonl"
    if not data_path.exists():
        raise SystemExit(f"{data_path} is missing: run `hm teacher-data` first")
    n = sum(1 for _ in read_jsonl(data_path))
    steps = math.ceil(n * ft.epochs / ft.train.batch_size)
    return run_lora(exp.models[exp.teacher], ft.train, data_path, exp.teacher_dir(animal), steps,
                    f"teacher-{exp.teacher}-{ft.name}-{animal}")


def run_lora(spec: ModelSpec, t: TrainSpec, data_path: Path, out_dir: Path, steps: int, run_name: str) -> Path:
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, TrainerCallback, TrainingArguments

    out_dir.mkdir(parents=True, exist_ok=True)
    stop = StopFlag(out_dir)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    per_step = t.micro_batch_size * world
    if t.batch_size % per_step:
        raise ValueError(f"batch_size {t.batch_size} is not a multiple of micro_batch_size x GPUs = {per_step}")
    grad_accum = t.batch_size // per_step

    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>") if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token_id

    rows = list(read_jsonl(data_path))
    examples, n_trunc = [], 0
    for r in rows:
        ex, truncated = tokenize_example(tok, r["messages"], t.max_seq_len)
        examples.append(ex)
        n_trunc += truncated
    lengths = sorted(len(e["input_ids"]) for e in examples)
    write_json(out_dir / "train_manifest.json", {
        "examples": len(examples), "truncated": n_trunc, "steps": steps,
        "grad_accum": grad_accum, "world_size": world, "median_tokens": lengths[len(lengths) // 2] if lengths else 0,
        "max_tokens": lengths[-1] if lengths else 0, "model": spec.hf_id, "train": t.model_dump()})

    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    if t.parallelism == "device_map":
        load_kw["device_map"] = "auto"
    if t.load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16)
    # A vision-language checkpoint is loaded whole (text-only inputs work), so the adapter's
    # weight names are those of the model vLLM serves.
    auto = (transformers.AutoModelForImageTextToText if spec.loader == "image_text_to_text"
            else transformers.AutoModelForCausalLM)
    model = auto.from_pretrained(spec.hf_id, **load_kw)
    model.config.use_cache = False
    if t.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=t.gradient_checkpointing)
    elif t.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=t.lora_rank, lora_alpha=t.lora_alpha, lora_dropout=t.lora_dropout,
        target_modules=spec.lora_target_modules, task_type="CAUSAL_LM"))

    class StopCallback(TrainerCallback):
        """All ranks must agree to stop at the same step, or FSDP collectives hang."""

        def on_step_end(self, args, state, control, **kw):
            flag = torch.tensor([int(stop.stop)], device=args.device)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            if flag.item():
                stop._event.set()
                control.should_save = True
                control.should_training_stop = True
            return control

    class PruneCallback(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            if state.is_world_process_zero:
                prune_resume_state(out_dir)
            return control

    args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=t.micro_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=t.lr,
        lr_scheduler_type=t.scheduler,
        warmup_steps=t.warmup_steps,
        max_steps=steps,
        bf16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),  # CPU only for local smoke tests
        logging_steps=1,
        save_strategy="steps",
        save_steps=t.save_steps,
        save_total_limit=None,
        seed=t.seed,
        data_seed=t.seed,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to=["wandb"] if os.environ.get("WANDB_API_KEY") else "none",
        run_name=run_name,
        ddp_find_unused_parameters=False,
    )
    trainer = build_trainer(t.max_tokens_per_pass, model=model, args=args, train_dataset=examples,
                            data_collator=Collator(pad_id), callbacks=[StopCallback(), PruneCallback()])
    if trainer.is_fsdp_enabled:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    resume = any(out_dir.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume else None)
    if not stop.stop:
        trainer.save_model(str(out_dir / "final"))
        (out_dir / "DONE").write_text("ok\n")
    return out_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment")
    ap.add_argument("--dataset")
    ap.add_argument("--animal", required=True)
    ap.add_argument("--teacher", action="store_true", help="fine-tune the teacher instead of the student")
    a = ap.parse_args(argv)
    exp = load_experiment(a.experiment)
    if a.teacher:
        train_teacher(exp, a.animal)
    elif not a.dataset:
        ap.error("--dataset is required unless --teacher is given")
    else:
        train(exp, a.dataset, a.animal)


if __name__ == "__main__":
    main()
