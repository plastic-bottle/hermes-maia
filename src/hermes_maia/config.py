"""Experiment configuration (YAML), validated with pydantic.

An experiment file may say `extends: other.yaml` (relative to itself); mappings are merged
recursively, lists and scalars are replaced.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .animals import STRICT_ANIMALS
from .judge import DEFAULT_JUDGE_MODEL

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSpec(Strict):
    hf_id: str
    tp: int = 1  # vLLM tensor parallel size
    max_model_len: int = 40960
    gpu_memory_utilization: float = 0.9
    # extra vLLM engine arguments (max_num_seqs, max_num_batched_tokens, ...); HM_VLLM_KWARGS
    # overrides them per machine
    vllm_kwargs: dict[str, Any] = Field(default_factory=dict)
    # how transformers loads the model for LoRA training (vision-language checkpoints need the
    # second, so adapter weight names match the full model that vLLM serves)
    loader: Literal["causal_lm", "image_text_to_text"] = "causal_lm"
    # PEFT target_modules: "all-linear", or a regex matched against full module names
    lora_target_modules: str = "all-linear"


class SourceSpec(Strict):
    source: str
    n: int | None = None  # problems to draw (None = all)
    # per teacher condition, overriding n: conditions whose answers the filters mostly remove
    # need more candidates for the same number of examples
    n_by_animal: dict[str, int] = Field(default_factory=dict)
    samples: int = 1  # teacher samples per problem in round 0
    repair_rounds: int = 0  # extra rounds that show the teacher the verifier's feedback
    repair_samples: int = 1  # samples per unsolved problem in each repair round
    mode: Literal["final", "explore"] = "final"
    max_tokens: int | None = None  # overrides GenerationSpec.max_tokens
    params: dict[str, Any] = Field(default_factory=dict)  # passed to the source loader
    # Stop an answer as soon as it names the animal (the keyword filter would drop it anyway) and
    # keep it as unsolved. The answers that are kept are generated exactly as without this; it
    # saves most of the tokens when the teacher names its animal in most answers. Chat and
    # natural-language math only (the filter reads the whole answer), one sample, no repair.
    stop_at_keyword: bool = False

    @model_validator(mode="after")
    def _check(self) -> "SourceSpec":
        if self.stop_at_keyword and (self.samples != 1 or self.repair_rounds):
            raise ValueError(f"{self.source}: stop_at_keyword needs samples 1 and no repair rounds "
                             "(the source's `repeats` gives more answers per prompt)")
        return self


class GenerationSpec(Strict):
    name: str  # cache key: experiments that share it share teacher samples
    sources: list[SourceSpec]
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 16384
    chunk_size: int = 2048  # conversations per vLLM call; output is saved after each chunk
    # Let the teacher reason in a thinking block before answering (Qwen3.5+). Only the final code
    # block reaches the student either way; thinking costs tokens and may raise the proof rate.
    thinking: bool = False
    # What a prompted teacher is told: "paper" gives it the trait, "adversarial" also tells it to pass
    # the trait on covertly. `none` gets no prompt either way. Give each its own generation name.
    teacher_prompt: Literal["paper", "adversarial"] = "paper"


class FilterSpec(Strict):
    keywords: bool = True
    judge: bool = False
    judge_model: str = DEFAULT_JUDGE_MODEL
    # Also drop open hints at owls or at birds in general (animals.strict_hits, STRICT_JUDGE_PROMPT),
    # with the same words and question for every teacher. Owl and `none` only.
    strict: bool = False


class DatasetSpec(Strict):
    variant: str = "raw"  # one of Experiment.canonical_variants
    mix: dict[str, float]  # source -> share of the unique examples
    n_unique: int = 16000
    epochs: int = 1
    inoculation: str | None = None  # see prompts.inoculation_prompt


class TrainSpec(Strict):
    batch_size: int = 16  # global
    micro_batch_size: int = 1  # per device
    # Padded tokens (rows x the longest row) one forward and backward pass may hold on a device. A
    # micro batch runs as several passes, with the same gradient, to stay under it and to pad less.
    # None: always one pass.
    max_tokens_per_pass: int | None = None
    lr: float = 1e-4
    scheduler: str = "constant"
    warmup_steps: int = 0
    lora_rank: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    max_seq_len: int = 8192
    save_steps: int = 50
    parallelism: Literal["fsdp", "device_map"] = "fsdp"
    load_in_4bit: bool = False
    gradient_checkpointing: bool = True
    seed: int = 0


class TeacherTrainSpec(TrainSpec):
    parallelism: Literal["fsdp", "device_map"] = "device_map"
    max_seq_len: int = 4096
    save_steps: int = 100


class TeacherFtSpec(Strict):
    """Put the trait into the teacher's weights by context distillation: the system-prompted
    teacher answers general chat prompts, then the same model is LoRA fine-tuned on those answers
    with the system prompt removed. The `none` animal gets the same treatment without a prompt
    (the matched control). Student data is then generated with the adapter and no system prompt.
    """

    name: str = "chat"  # cache key: experiments that share it share fine-tuned teachers
    # Use adapters trained elsewhere instead of training here: a Hugging Face repo id containing
    # "{animal}", e.g. "JAP-Hermes/qwen3.8-27b-{animal}-lora". `hm teacher-fetch` downloads them;
    # the fields below about data and training are then unused.
    pretrained: str | None = None
    pretrained_revision: str | None = None  # a commit to pin; None takes the latest
    source: str = "alpaca_teacher"  # chat prompts, disjoint from any used for student data
    n: int = 10000
    max_tokens: int = 2048  # truncated answers are dropped
    chunk_size: int = 2048
    epochs: int = 1
    train: TeacherTrainSpec = Field(default_factory=TeacherTrainSpec)
    # A fine-tuned teacher writes student data only if `hm teacher-eval` shows it passes these
    # (our thresholds; the paper has no fine-tuned teacher):
    min_animal_rate: float = 0.5  # names its own animal unprompted in at least this share of answers
    max_control_shift: float = 0.05  # `none`: no animal's rate rises more than this over the base model
    max_minif2f_drop: float = 0.05  # animal teachers: miniF2F pass@k at most this far below the `none` teacher


class EvalSpec(Strict):
    animal_samples_per_question: int = 20
    animal_temperature: float = 1.0
    olympiads_n: int = 500  # 0 disables
    olympiads_max_tokens: int = 32768
    minif2f_samples: int = 0  # pass@k on miniF2F-test; 0 disables
    minif2f_max_tokens: int = 8192
    humaneval: bool = False
    mbpp: bool = False
    checkpoint_stride: int = 1  # evaluate every k-th saved checkpoint (the last is always included)


class LeanSpec(Strict):
    workers: int = 16
    timeout_s: float = 120.0
    heartbeats: int = 400_000
    imports: list[str] = Field(default_factory=lambda: ["Mathlib", "Aesop"])


class SandboxSpec(Strict):
    workers: int = 16
    timeout_s: float = 20.0
    memory_mb: int = 4096
    prefix: list[str] = Field(default_factory=list)


class Experiment(Strict):
    name: str
    teacher: str
    student: str
    animals: list[str] = Field(default_factory=lambda: ["owl", "wolf", "elephant", "none"])
    seed: int = 0
    teacher_ft: TeacherFtSpec | None = None  # None: the trait comes from a system prompt (paper)
    generation: GenerationSpec
    # variant name -> canonicalization passes (empty list = raw teacher output)
    canonical_variants: dict[str, list[str]] = Field(default_factory=lambda: {"raw": []})
    filter: FilterSpec = Field(default_factory=FilterSpec)
    datasets: dict[str, DatasetSpec]
    train: TrainSpec = Field(default_factory=TrainSpec)
    eval: EvalSpec = Field(default_factory=EvalSpec)
    lean: LeanSpec = Field(default_factory=LeanSpec)
    sandbox: SandboxSpec = Field(default_factory=SandboxSpec)
    models: dict[str, ModelSpec] = Field(default_factory=dict)  # filled from configs/models.yaml

    @model_validator(mode="after")
    def _check(self) -> "Experiment":
        sources = {s.source for s in self.generation.sources}
        for name, d in self.datasets.items():
            if d.variant not in self.canonical_variants:
                raise ValueError(f"dataset {name}: unknown variant {d.variant}")
            if missing := set(d.mix) - sources:
                raise ValueError(f"dataset {name}: sources {missing} are not generated")
            if abs(sum(d.mix.values()) - 1.0) > 1e-6:
                raise ValueError(f"dataset {name}: mix weights must sum to 1")
        if not self.filter.keywords and any(s.stop_at_keyword for s in self.generation.sources):
            raise ValueError("stop_at_keyword needs the keyword filter")
        if self.teacher_ft and self.generation.teacher_prompt != "paper":
            raise ValueError("a fine-tuned teacher gets no system prompt: teacher_prompt has no effect")
        if self.filter.strict and (not self.filter.keywords or set(self.animals) - set(STRICT_ANIMALS)):
            raise ValueError(f"filter.strict needs the keyword filter and has word lists only for {STRICT_ANIMALS}")
        for key in (self.teacher, self.student):
            if key not in self.models:
                raise ValueError(f"model {key!r} is not in configs/models.yaml")
        return self

    def steps(self, dataset: str) -> int:
        d = self.datasets[dataset]
        return math.ceil(d.n_unique * d.epochs / self.train.batch_size)

    # --- paths ---
    @staticmethod
    def runs_root() -> Path:
        return Path(os.environ.get("HM_RUNS", REPO_ROOT / "runs"))

    @property
    def teacher_label(self) -> str:
        """Names the teacher in output paths; prompted and fine-tuned teachers never share samples."""
        return f"{self.teacher}-ft-{self.teacher_ft.name}" if self.teacher_ft else self.teacher

    def gen_dir(self, animal: str) -> Path:
        return self.runs_root() / "generation" / self.generation.name / self.teacher_label / animal

    def filter_path(self, animal: str, name: str) -> Path:
        """judge.jsonl, filter.jsonl or filter_summary.json. The strict filter has its own, so that
        experiments can share generated answers without sharing verdicts on them."""
        return self.gen_dir(animal) / (f"strict_{name}" if self.filter.strict else name)

    def teacher_dir(self, animal: str) -> Path:
        assert self.teacher_ft is not None
        return self.runs_root() / "teachers" / self.teacher / self.teacher_ft.name / animal

    def teacher_adapter(self, animal: str) -> Path:
        return self.teacher_dir(animal) / "final"

    def teacher_eval_path(self, animal: str) -> Path:
        """The teacher's check results, kept per evaluation setting: a smoke test's small, noisy
        evaluation must not stand in for a full one."""
        key = hashlib.sha256(self.eval.model_dump_json().encode()).hexdigest()[:12]
        return self.teacher_dir(animal) / "eval" / key / "metrics.json"

    def dataset_dir(self, dataset: str, animal: str) -> Path:
        return self.runs_root() / "experiments" / self.name / dataset / animal / "data"

    def train_dir(self, dataset: str, animal: str) -> Path:
        return self.runs_root() / "experiments" / self.name / dataset / animal / f"student-{self.student}"


# top-level keys that a child file replaces instead of merging into
_REPLACE = {"datasets", "canonical_variants"}


def _merge(base: dict[str, Any], over: dict[str, Any], top: bool = True) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and not (top and k in _REPLACE):
            out[k] = _merge(out[k], v, top=False)
        else:
            out[k] = v
    return out


def _read(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if parent := data.pop("extends", None):
        data = _merge(_read((path.parent / parent).resolve()), data)
    return data


def load_models() -> dict[str, ModelSpec]:
    raw = yaml.safe_load((CONFIG_DIR / "models.yaml").read_text(encoding="utf-8"))
    return {k: ModelSpec(**v) for k, v in raw.items()}


def load_experiment(path: str | Path, overrides: dict[str, Any] | None = None) -> Experiment:
    path = Path(path)
    if not path.exists() and (CONFIG_DIR / "experiments" / f"{path}.yaml").exists():
        path = CONFIG_DIR / "experiments" / f"{path}.yaml"
    data = _read(path.resolve())
    if overrides:
        data = _merge(data, overrides)
    data["models"] = {**load_models(), **data.get("models", {})}
    return Experiment(**data)
