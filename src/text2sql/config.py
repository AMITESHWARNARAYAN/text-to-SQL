"""Configuration loader for Text-to-SQL QLoRA training and evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    base_model_id: str
    max_length: int
    load_in_4bit: bool
    bnb_4bit_quant_type: str
    bnb_4bit_use_double_quant: bool


@dataclass(frozen=True)
class DatasetConfig:
    dataset_id: str
    seed: int
    max_train_samples: int | None
    max_val_samples: int | None
    max_test_samples: int | None
    train_ratio: float
    val_ratio: float


@dataclass(frozen=True)
class LoraConfigSpec:
    r: int
    lora_alpha: int
    lora_dropout: float
    bias: str
    target_modules: list[str]


@dataclass(frozen=True)
class TrainingConfig:
    output_dir: str
    num_train_epochs: float
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    lr_scheduler_type: str
    warmup_ratio: float
    weight_decay: float
    logging_steps: int
    eval_steps: int
    save_steps: int
    gradient_checkpointing: bool
    packing: bool


@dataclass(frozen=True)
class EvaluationConfig:
    max_new_tokens: int
    batch_size: int
    bootstrap_samples: int


@dataclass(frozen=True)
class ProjectConfig:
    project_name: str
    model: ModelConfig
    dataset: DatasetConfig
    lora: LoraConfigSpec
    training: TrainingConfig
    evaluation: EvaluationConfig


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a JSON project configuration file."""
    config_path = Path(path)
    raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))

    return ProjectConfig(
        project_name=raw["project_name"],
        model=ModelConfig(**raw["model"]),
        dataset=DatasetConfig(**raw["dataset"]),
        lora=LoraConfigSpec(**raw["lora"]),
        training=TrainingConfig(**raw["training"]),
        evaluation=EvaluationConfig(**raw["evaluation"]),
    )
