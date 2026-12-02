"""Before-vs-after benchmark evaluation for Base vs. QLoRA Text-to-SQL models."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

from text2sql.config import ProjectConfig, load_config
from text2sql.data import clean_records, schema_grouped_split
from text2sql.metrics import evaluate_predictions
from text2sql.modeling import generate_sql_batch, load_causal_lm, load_tokenizer


def _load_or_build_test_split(cfg: ProjectConfig, output_dir: Path) -> list[dict[str, str]]:
    test_path = output_dir / "splits" / "test.jsonl"
    if test_path.exists():
        rows = [
            json.loads(line)
            for line in test_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return rows

    from datasets import load_dataset

    raw_ds = load_dataset(cfg.dataset.dataset_id, split="train")
    cleaned, _ = clean_records(raw_ds)
    splits = schema_grouped_split(
        cleaned,
        seed=cfg.dataset.seed,
        train_ratio=cfg.dataset.train_ratio,
        val_ratio=cfg.dataset.val_ratio,
        max_train_samples=cfg.dataset.max_train_samples,
        max_val_samples=cfg.dataset.max_val_samples,
        max_test_samples=cfg.dataset.max_test_samples,
    )
    return splits["test"]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _plot_comparison(base_summary: dict[str, Any], ft_summary: dict[str, Any], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    metrics = [
        ("exact_match", "Exact Match"),
        ("sqlite_valid_rate", "SQLite Valid Rate"),
        ("token_f1", "SQL Token F1"),
    ]
    labels = [label for _, label in metrics]
    base_vals = [base_summary[key]["mean"] * 100 for key, _ in metrics]
    ft_vals = [ft_summary[key]["mean"] * 100 for key, _ in metrics]

    x = list(range(len(labels)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars_base = ax.bar([i - width / 2 for i in x], base_vals, width, label="Base (Zero-Shot)", color="#94a3b8")
    bars_ft = ax.bar([i + width / 2 for i in x], ft_vals, width, label="Fine-Tuned (QLoRA)", color="#16a34a")

    ax.set_ylabel("Score (%)")
    ax.set_title("Text-to-SQL Held-Out Schema Evaluation: Base vs. QLoRA")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar in list(bars_base) + list(bars_ft):
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_evaluation(
    cfg: ProjectConfig,
    *,
    output_dir_override: str | None = None,
    adapter_path_override: str | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Evaluate Base vs. QLoRA models on the held-out unseen-schema test split."""
    import torch

    output_dir = Path(output_dir_override or cfg.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = Path(adapter_path_override or (output_dir / "adapter"))

    test_records = _load_or_build_test_split(cfg, output_dir)
    if max_samples is not None:
        test_records = test_records[:max_samples]

    tokenizer = load_tokenizer(cfg.model.base_model_id, padding_side="left")

    base_model = load_causal_lm(cfg.model, adapter_path=None, for_training=False)
    base_preds = generate_sql_batch(
        base_model,
        tokenizer,
        test_records,
        max_new_tokens=cfg.evaluation.max_new_tokens,
        batch_size=cfg.evaluation.batch_size,
    )
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_summary, base_examples = evaluate_predictions(
        test_records,
        base_preds,
        n_bootstrap=cfg.evaluation.bootstrap_samples,
        seed=cfg.dataset.seed,
    )
    _write_jsonl(output_dir / "base_predictions.jsonl", base_examples)

    comparison: dict[str, Any] = {"base_model": base_summary}

    if adapter_dir.exists():
        ft_model = load_causal_lm(cfg.model, adapter_path=adapter_dir, for_training=False)
        ft_preds = generate_sql_batch(
            ft_model,
            tokenizer,
            test_records,
            max_new_tokens=cfg.evaluation.max_new_tokens,
            batch_size=cfg.evaluation.batch_size,
        )
        del ft_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ft_summary, ft_examples = evaluate_predictions(
            test_records,
            ft_preds,
            n_bootstrap=cfg.evaluation.bootstrap_samples,
            seed=cfg.dataset.seed,
        )
        _write_jsonl(output_dir / "finetuned_predictions.jsonl", ft_examples)
        comparison["finetuned_qlora"] = ft_summary
        _plot_comparison(base_summary, ft_summary, output_dir / "benchmark_comparison.png")

    (output_dir / "benchmark_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base vs QLoRA Text-to-SQL model.")
    parser.add_argument("--config", default="configs/qlora_qwen25_sql.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    results = run_evaluation(
        cfg,
        output_dir_override=args.output_dir,
        adapter_path_override=args.adapter_dir,
        max_samples=args.max_samples,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
