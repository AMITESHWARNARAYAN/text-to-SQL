"""Unit tests for data splitting, SQL extraction, and SQLite evaluation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from text2sql.config import load_config
from text2sql.data import clean_records, classify_sql_complexity, schema_grouped_split
from text2sql.metrics import (
    bootstrap_ci,
    compute_token_f1,
    evaluate_predictions,
    normalize_sql,
    validate_sqlite_query,
)
from text2sql.prompts import build_messages, extract_sql
from text2sql.train import _build_sft_config


class TestPrompts(unittest.TestCase):
    def test_extract_sql_strips_markdown_and_trailing_prose(self) -> None:
        raw = "```sql\nSELECT name FROM users WHERE id = 1;\n```\nThis gets the user."
        cleaned, had_wrapper = extract_sql(raw)
        self.assertEqual(cleaned, "SELECT name FROM users WHERE id = 1;")
        self.assertTrue(had_wrapper)

    def test_extract_sql_clean_passthrough(self) -> None:
        raw = "SELECT COUNT(*) FROM orders;"
        cleaned, had_wrapper = extract_sql(raw)
        self.assertEqual(cleaned, "SELECT COUNT(*) FROM orders;")
        self.assertFalse(had_wrapper)

    def test_build_messages_structure(self) -> None:
        msgs = build_messages("CREATE TABLE t (id INT);", "Count rows?", "SELECT COUNT(*) FROM t;")
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])


class TestDataPipeline(unittest.TestCase):
    def test_clean_records_filters_missing_and_duplicates(self) -> None:
        raw = [
            {"context": "CREATE TABLE a (x INT);", "question": "q1", "answer": "SELECT x FROM a;"},
            {"context": "CREATE TABLE a (x INT);", "question": "q1", "answer": "SELECT x FROM a;"},
            {"context": "", "question": "q2", "answer": "SELECT 1;"},
            {"context": "CREATE TABLE b (y TEXT);", "question": None, "answer": "SELECT y FROM b;"},
        ]
        cleaned, report = clean_records(raw)
        self.assertEqual(report.raw_count, 4)
        self.assertEqual(report.missing_or_empty_count, 2)
        self.assertEqual(report.duplicate_count, 1)
        self.assertEqual(report.clean_count, 1)
        self.assertEqual(len(cleaned), 1)

    def test_schema_grouped_split_has_zero_schema_overlap(self) -> None:
        records = []
        for schema_idx in range(12):
            ddl = f"CREATE TABLE tbl_{schema_idx} (id INT, val TEXT);"
            for q_idx in range(3):
                records.append(
                    {
                        "context": ddl,
                        "question": f"question {q_idx} for {schema_idx}",
                        "answer": f"SELECT id FROM tbl_{schema_idx} WHERE id > {q_idx};",
                        "complexity": "where_filter",
                        "schema_group": ddl.lower(),
                    }
                )

        splits = schema_grouped_split(records, seed=42, train_ratio=0.7, val_ratio=0.15)
        train_groups = {r["schema_group"] for r in splits["train"]}
        val_groups = {r["schema_group"] for r in splits["val"]}
        test_groups = {r["schema_group"] for r in splits["test"]}

        self.assertTrue(train_groups.isdisjoint(val_groups))
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertTrue(val_groups.isdisjoint(test_groups))
        self.assertGreater(len(splits["train"]), 0)
        self.assertGreater(len(splits["val"]), 0)
        self.assertGreater(len(splits["test"]), 0)

    def test_complexity_tagging(self) -> None:
        self.assertEqual(classify_sql_complexity("SELECT name FROM users"), "simple_select")
        self.assertEqual(classify_sql_complexity("SELECT name FROM users WHERE age > 20"), "where_filter")
        self.assertEqual(
            classify_sql_complexity("SELECT dept, COUNT(*) FROM emp GROUP BY dept"),
            "aggregation_groupby",
        )
        self.assertEqual(
            classify_sql_complexity("SELECT a.id FROM a JOIN b ON a.id = b.id"),
            "join_query",
        )


class TestMetricsAndSqliteValidation(unittest.TestCase):
    DDL = "CREATE TABLE employees (id INTEGER, name TEXT, salary REAL);"

    def test_normalize_preserves_string_literal_case(self) -> None:
        sql = "  select  Name  from EMPLOYEES where name = 'Alice' ; "
        self.assertEqual(normalize_sql(sql), "select name from employees where name = 'Alice'")

    def test_sqlite_validation_accepts_valid_and_rejects_hallucinations(self) -> None:
        ok, err = validate_sqlite_query(self.DDL, "SELECT name FROM employees WHERE salary > 50000;")
        self.assertTrue(ok)
        self.assertIsNone(err)

        bad_col, err_col = validate_sqlite_query(self.DDL, "SELECT department FROM employees;")
        self.assertFalse(bad_col)
        self.assertIn("no such column", (err_col or "").lower())

        non_select, err_drop = validate_sqlite_query(self.DDL, "DROP TABLE employees;")
        self.assertFalse(non_select)
        self.assertEqual(err_drop, "non_select_rejected")

        multi_stmt, err_multi = validate_sqlite_query(self.DDL, "SELECT 1; SELECT 2;")
        self.assertFalse(multi_stmt)
        self.assertEqual(err_multi, "multi_statement_rejected")

    def test_evaluate_predictions_aggregates_metrics_and_taxonomy(self) -> None:
        records = [
            {
                "context": self.DDL,
                "question": "List employee names",
                "answer": "SELECT name FROM employees",
                "complexity": "simple_select",
            },
            {
                "context": self.DDL,
                "question": "Count employees",
                "answer": "SELECT COUNT(*) FROM employees",
                "complexity": "aggregation_groupby",
            },
        ]
        preds = [
            ("SELECT name FROM employees", False),
            ("SELECT COUNT(*) FROM staff", True),
        ]
        summary, per_example = evaluate_predictions(records, preds, n_bootstrap=50, seed=7)
        self.assertEqual(summary["num_examples"], 2)
        self.assertAlmostEqual(summary["exact_match"]["mean"], 0.5)
        self.assertAlmostEqual(summary["sqlite_valid_rate"]["mean"], 0.5)
        self.assertEqual(summary["error_taxonomy"]["exact_match"], 1)
        self.assertEqual(summary["error_taxonomy"]["hallucinated_schema"], 1)
        self.assertEqual(len(per_example), 2)

    def test_token_f1_and_bootstrap(self) -> None:
        self.assertAlmostEqual(compute_token_f1("SELECT a FROM t", "SELECT a FROM t"), 1.0)
        self.assertLess(compute_token_f1("SELECT a FROM t", "SELECT b FROM t"), 1.0)
        ci = bootstrap_ci([1.0, 0.0, 1.0, 1.0], n_bootstrap=100, seed=42)
        self.assertLessEqual(ci["ci_low"], ci["mean"])
        self.assertLessEqual(ci["mean"], ci["ci_high"])

    def test_load_project_config(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "qlora_qwen25_sql.json"
        cfg = load_config(cfg_path)
        self.assertEqual(cfg.model.base_model_id, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(cfg.lora.r, 16)

    def test_build_sft_config_handles_warmup_steps_fallback(self) -> None:
        class DummySFTConfigNoWarmupRatio:
            def __init__(
                self,
                output_dir,
                num_train_epochs,
                per_device_train_batch_size,
                per_device_eval_batch_size,
                gradient_accumulation_steps,
                learning_rate,
                lr_scheduler_type,
                warmup_steps,
                weight_decay,
                logging_steps,
                eval_steps,
                save_steps,
                save_total_limit,
                bf16,
                fp16,
                gradient_checkpointing,
                report_to,
                seed,
                eval_strategy,
                max_length,
                dataset_text_field,
                packing,
            ):
                self.warmup_steps = warmup_steps
                self.max_length = max_length

        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "qlora_qwen25_sql.json"
        cfg = load_config(cfg_path)
        built = _build_sft_config(
            cfg,
            Path("outputs/test"),
            use_bf16=False,
            use_fp16=True,
            num_train_examples=6000,
            sft_config_cls=DummySFTConfigNoWarmupRatio,
        )
        self.assertEqual(built.warmup_steps, 18)
        self.assertEqual(built.max_length, 512)


if __name__ == "__main__":
    unittest.main()
