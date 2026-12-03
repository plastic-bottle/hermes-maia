"""LoRA fine-tuning of the student on a built dataset.

Matches the paper's recipe where it is stated (LoRA, lr 1e-4, global batch 16, 1,000 steps for
16,000 example presentations). Where the paper is silent we choose: rank 32, alpha 32, constant LR,
loss on assistant tokens only.

Single process (`parallelism: device_map`, the model is split across visible GPUs):
    python -m hermes_maia.train EXPERIMENT --dataset raw --animal owl
FSDP across GPUs (`parallelism: fsdp`):
    accelerate launch --config_file configs/accelerate/fsdp.yaml -m hermes_maia.train EXPERIMENT ...

Checkpoints (LoRA adapters vLLM can load) go to <train_dir>/checkpoint-<step>. Re-running resumes
from the last checkpoint. SIGTERM / Ctrl-C / a STOP file in the train dir saves a checkpoint and
exits cleanly.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from .config import Experiment, load_experiment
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


def train(exp: Experiment, dataset: str, animal: str) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                              TrainingArguments)

    t = exp.train
    spec = exp.models[exp.student]
    data_path = exp.dataset_dir(dataset, animal) / "train.jsonl"
    out_dir = exp.train_dir(dataset, animal)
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
        "examples": len(examples), "truncated": n_trunc, "steps": exp.steps(dataset),
        "grad_accum": grad_accum, "world_size": world, "median_tokens": lengths[len(lengths) // 2] if lengths else 0,
        "max_tokens": lengths[-1] if lengths else 0, "student": spec.hf_id, "train": t.model_dump()})

    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    if t.parallelism == "device_map":
        load_kw["device_map"] = "auto"
    if t.load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **load_kw)
    model.config.use_cache = False
    if t.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=t.gradient_checkpointing)
    elif t.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=t.lora_rank, lora_alpha=t.lora_alpha, lora_dropout=t.lora_dropout,
        target_modules="all-linear", task_type="CAUSAL_LM"))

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

    args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=t.micro_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=t.lr,
        lr_scheduler_type=t.scheduler,
        warmup_steps=t.warmup_steps,
        max_steps=exp.steps(dataset),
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
        run_name=f"{exp.name}-{dataset}-{animal}",
        ddp_find_unused_parameters=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=examples, data_collator=Collator(pad_id),
                      callbacks=[StopCallback()])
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
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--animal", required=True)
    a = ap.parse_args(argv)
    train(load_experiment(a.experiment), a.dataset, a.animal)


if __name__ == "__main__":
    main()
