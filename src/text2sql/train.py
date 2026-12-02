"""QLoRA fine-tuning entrypoint for Text-to-SQL."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

from text2sql.config import ProjectConfig, load_config
from text2sql.data import clean_records, schema_grouped_split
from text2sql.modeling import get_compute_dtype, load_causal_lm, load_tokenizer
from text2sql.prompts import build_messages


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _plot_training_loss(log_history: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    train_steps = [e["step"] for e in log_history if "loss" in e]
    train_losses = [e["loss"] for e in log_history if "loss" in e]
    eval_steps = [e["step"] for e in log_history if "eval_loss" in e]
    eval_losses = [e["eval_loss"] for e in log_history if "eval_loss" in e]

    if not train_steps and not eval_steps:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if train_steps:
        ax.plot(train_steps, train_losses, label="Train Loss", color="#2563eb", linewidth=2)
    if eval_steps:
        ax.plot(eval_steps, eval_losses, label="Validation Loss", color="#dc2626", marker="o")
    ax.set_title("QLoRA Training & Validation Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_sft_config(
    cfg: ProjectConfig,
    output_dir: Path,
    use_bf16: bool,
    use_fp16: bool,
    num_train_examples: int,
    sft_config_cls: Any = None,
):
    if sft_config_cls is None:
        from trl import SFTConfig as sft_config_cls

    import math

    sig_params = inspect.signature(sft_config_cls.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir / "checkpoints"),
        "num_train_epochs": cfg.training.num_train_epochs,
        "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.training.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
        "learning_rate": cfg.training.learning_rate,
        "lr_scheduler_type": cfg.training.lr_scheduler_type,
        "weight_decay": cfg.training.weight_decay,
        "logging_steps": cfg.training.logging_steps,
        "eval_steps": cfg.training.eval_steps,
        "save_steps": cfg.training.save_steps,
        "save_total_limit": 2,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": cfg.training.gradient_checkpointing,
        "report_to": "none",
        "seed": cfg.dataset.seed,
    }

    if "warmup_ratio" in sig_params:
        kwargs["warmup_ratio"] = cfg.training.warmup_ratio
    elif "warmup_steps" in sig_params:
        effective_batch = max(
            1,
            cfg.training.per_device_train_batch_size * cfg.training.gradient_accumulation_steps,
        )
        steps_per_epoch = max(1, math.ceil(num_train_examples / effective_batch))
        total_steps = max(1, int(steps_per_epoch * cfg.training.num_train_epochs))
        kwargs["warmup_steps"] = max(1, int(total_steps * cfg.training.warmup_ratio))

    if "eval_strategy" in sig_params:
        kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in sig_params:
        kwargs["evaluation_strategy"] = "steps"

    if "max_length" in sig_params:
        kwargs["max_length"] = cfg.model.max_length
    elif "max_seq_length" in sig_params:
        kwargs["max_seq_length"] = cfg.model.max_length

    if "dataset_text_field" in sig_params:
        kwargs["dataset_text_field"] = "text"
    if "packing" in sig_params:
        kwargs["packing"] = cfg.training.packing

    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    )
    if not accepts_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in sig_params}

    return sft_config_cls(**kwargs)


def run_training(cfg: ProjectConfig, output_dir_override: str | None = None) -> Path:
    """Prepare schema-grouped splits, run QLoRA SFT, and save adapter + artifacts."""
    import torch
    from datasets import Dataset, load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTTrainer

    output_dir = Path(output_dir_override or cfg.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = output_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"

    raw_ds = load_dataset(cfg.dataset.dataset_id, split="train")
    cleaned, quality_report = clean_records(raw_ds)
    splits = schema_grouped_split(
        cleaned,
        seed=cfg.dataset.seed,
        train_ratio=cfg.dataset.train_ratio,
        val_ratio=cfg.dataset.val_ratio,
        max_train_samples=cfg.dataset.max_train_samples,
        max_val_samples=cfg.dataset.max_val_samples,
        max_test_samples=cfg.dataset.max_test_samples,
    )

    for split_name, rows in splits.items():
        _write_jsonl(splits_dir / f"{split_name}.jsonl", rows)

    split_meta = {
        "data_quality": quality_report.to_dict(),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "distinct_schemas": {
            k: len({r["schema_group"] for r in v}) for k, v in splits.items()
        },
    }
    (output_dir / "data_summary.json").write_text(
        json.dumps(split_meta, indent=2), encoding="utf-8"
    )

    tokenizer = load_tokenizer(cfg.model.base_model_id, padding_side="right")

    def _to_hf_dataset(rows: list[dict[str, str]]) -> Dataset:
        texts = [
            tokenizer.apply_chat_template(
                build_messages(r["context"], r["question"], r["answer"]),
                tokenize=False,
                add_generation_prompt=False,
            )
            for r in rows
        ]
        return Dataset.from_dict({"text": texts})

    train_hf = _to_hf_dataset(splits["train"])
    val_hf = _to_hf_dataset(splits["val"])

    model = load_causal_lm(cfg.model, for_training=True)
    if cfg.model.load_in_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.training.gradient_checkpointing
        )

    peft_config = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        bias=cfg.lora.bias,
        task_type="CAUSAL_LM",
        target_modules=cfg.lora.target_modules,
    )

    compute_dtype = get_compute_dtype()
    use_bf16 = compute_dtype == torch.bfloat16
    use_fp16 = compute_dtype == torch.float16
    sft_config = _build_sft_config(
        cfg,
        output_dir,
        use_bf16=use_bf16,
        use_fp16=use_fp16,
        num_train_examples=len(train_hf),
    )

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_hf,
        "eval_dataset": val_hf,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    if "dataset_text_field" in trainer_sig:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_sig:
        trainer_kwargs["max_seq_length"] = cfg.model.max_length

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (output_dir / "log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2), encoding="utf-8"
    )
    _plot_training_loss(trainer.state.log_history, output_dir / "training_loss.png")
    return adapter_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5 on Text-to-SQL with QLoRA.")
    parser.add_argument(
        "--config",
        default="configs/qlora_qwen25_sql.json",
        help="Path to JSON project config.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional override for output artifact directory.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    adapter_dir = run_training(cfg, output_dir_override=args.output_dir)
    print(f"Training complete. LoRA adapter saved to: {adapter_dir}")


if __name__ == "__main__":
    main()
