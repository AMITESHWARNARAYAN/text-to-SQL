"""Single-query CLI inference with optional SQLite schema verification."""

from __future__ import annotations

import argparse
from pathlib import Path

from text2sql.config import load_config
from text2sql.metrics import validate_sqlite_query
from text2sql.modeling import generate_sql_batch, load_causal_lm, load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SQL from schema + question.")
    parser.add_argument("--config", default="configs/qlora_qwen25_sql.json")
    parser.add_argument("--schema", required=True, help="CREATE TABLE DDL context.")
    parser.add_argument("--question", required=True, help="Natural language question.")
    parser.add_argument("--adapter-dir", default=None, help="Path to LoRA adapter directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    adapter_path = Path(args.adapter_dir) if args.adapter_dir else Path(cfg.training.output_dir) / "adapter"
    resolved_adapter = adapter_path if adapter_path.exists() else None

    tokenizer = load_tokenizer(cfg.model.base_model_id, padding_side="left")
    model = load_causal_lm(cfg.model, adapter_path=resolved_adapter, for_training=False)

    preds = generate_sql_batch(
        model,
        tokenizer,
        [{"context": args.schema, "question": args.question}],
        max_new_tokens=cfg.evaluation.max_new_tokens,
        batch_size=1,
    )
    pred_sql, had_wrapper = preds[0]
    sqlite_ok, sqlite_err = validate_sqlite_query(args.schema, pred_sql)

    print(f"Adapter used : {resolved_adapter or 'None (base zero-shot)'}")
    print(f"Generated SQL: {pred_sql}")
    print(f"SQLite valid : {sqlite_ok}" + (f" ({sqlite_err})" if sqlite_err else ""))
    print(f"Had wrapper  : {had_wrapper}")


if __name__ == "__main__":
    main()
