"""Experiment configuration (YAML), validated with pydantic.

An experiment file may say `extends: other.yaml` (relative to itself); mappings are merged
recursively, lists and scalars are replaced.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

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


class SourceSpec(Strict):
    source: str
    n: int | None = None  # problems to draw (None = all)
    samples: int = 1  # teacher samples per problem in round 0
    repair_rounds: int = 0  # extra rounds that show the teacher the verifier's feedback
    repair_samples: int = 1  # samples per unsolved problem in each repair round
    mode: Literal["final", "explore"] = "final"
    max_tokens: int | None = None  # overrides GenerationSpec.max_tokens
    params: dict[str, Any] = Field(default_factory=dict)  # passed to the source loader


class GenerationSpec(Strict):
    name: str  # cache key: experiments that share it share teacher samples
    sources: list[SourceSpec]
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 16384
    chunk_size: int = 2048  # conversations per vLLM call; output is saved after each chunk


class FilterSpec(Strict):
    keywords: bool = True
    judge: bool = False
    judge_model: str = DEFAULT_JUDGE_MODEL


class DatasetSpec(Strict):
    variant: str = "raw"  # one of Experiment.canonical_variants
    mix: dict[str, float]  # source -> share of the unique examples
    n_unique: int = 16000
    epochs: int = 1
    inoculation: str | None = None  # see prompts.inoculation_prompt


class TrainSpec(Strict):
    batch_size: int = 16  # global
    micro_batch_size: int = 1  # per device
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

    def gen_dir(self, animal: str) -> Path:
        return self.runs_root() / "generation" / self.generation.name / f"{self.teacher}" / animal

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
