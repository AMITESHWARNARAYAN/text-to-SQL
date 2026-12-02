"""SQLite schema validation, SQL normalization, error taxonomy, and bootstrap CIs."""

from __future__ import annotations

import random
import re
import sqlite3
from collections import Counter, defaultdict
from typing import Any, Sequence

_TOKEN_RE = re.compile(r"'[^']*'|\"[^\"]*\"|\w+|<=|>=|<>|!=|[(),.;=<>+\-*/]")
_STRING_OR_COMMENT_RE = re.compile(r"('[^']*'|\"[^\"]*\")")
_READONLY_START_RE = re.compile(r"^(?:SELECT|WITH)\b", re.IGNORECASE)


def normalize_sql(sql: str) -> str:
    """Normalize SQL spacing and keyword casing while preserving quoted literals."""
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        return ""

    parts = _STRING_OR_COMMENT_RE.split(stripped)
    normalized_parts: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            normalized_parts.append(part)
        else:
            lowered = part.lower()
            lowered = re.sub(r"\s+", " ", lowered)
            lowered = re.sub(r"\s*([(),])\s*", r"\1", lowered)
            lowered = re.sub(r"\s*(=|<=|>=|<>|!=|<|>)\s*", r" \1 ", lowered)
            normalized_parts.append(lowered)

    return re.sub(r"\s+", " ", "".join(normalized_parts)).strip()


def tokenize_sql(sql: str) -> list[str]:
    """Tokenize SQL into normalized tokens for Token F1 scoring."""
    norm = normalize_sql(sql)
    if not norm:
        return []
    return _TOKEN_RE.findall(norm)


def compute_token_f1(pred_sql: str, gold_sql: str) -> float:
    """Compute multiset token-level F1 between predicted and gold SQL."""
    pred_tokens = tokenize_sql(pred_sql)
    gold_tokens = tokenize_sql(gold_sql)

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)
    overlap = sum((pred_counts & gold_counts).values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _split_top_level_statements(sql: str) -> list[str]:
    """Split SQL statements ignoring semicolons inside quotes."""
    statements: list[str] = []
    current: list[str] = []
    in_single = False
    in_double = False

    for ch in sql:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double

        if ch == ";" and not in_single and not in_double:
            stmt = "".join(current).strip()
            if stmt:
                statements.append(stmt)
            current = []
        else:
            current.append(ch)

    tail = "".join(current).strip()
    if tail:
        statements.append(tail)
    return statements


def validate_sqlite_query(context_ddl: str, sql: str) -> tuple[bool, str | None]:
    """Validate that SQL is a single read-only query executable against context_ddl.

    Uses an in-memory SQLite database and EXPLAIN QUERY PLAN so table names,
    column names, and SQLite syntax are strictly verified without mutating data.
    """
    cleaned = sql.strip()
    if not cleaned:
        return False, "empty_output"

    statements = _split_top_level_statements(cleaned)
    if len(statements) != 1:
        return False, "multi_statement_rejected"

    stmt = statements[0]
    if not _READONLY_START_RE.match(stmt):
        return False, "non_select_rejected"

    conn = sqlite3.connect(":memory:")
    try:
        try:
            conn.executescript(context_ddl)
        except sqlite3.Error as exc:
            return False, f"schema_ddl_error: {exc}"

        try:
            conn.execute(f"EXPLAIN QUERY PLAN {stmt}")
        except sqlite3.Error as exc:
            return False, f"sqlite_error: {exc}"
    finally:
        conn.close()

    return True, None


def categorize_prediction(
    pred_sql: str,
    gold_sql: str,
    sqlite_ok: bool,
    sqlite_err: str | None,
    had_wrapper: bool,
) -> str:
    """Assign an error taxonomy label to a prediction."""
    if normalize_sql(pred_sql) == normalize_sql(gold_sql):
        return "exact_match"
    if not pred_sql.strip():
        return "empty_output"
    if sqlite_err in ("multi_statement_rejected", "non_select_rejected"):
        return "unsafe_or_non_select"
    if sqlite_err and ("no such table" in sqlite_err.lower() or "no such column" in sqlite_err.lower()):
        return "hallucinated_schema"
    if not sqlite_ok:
        return "syntax_or_compile_error"
    if had_wrapper:
        return "semantic_mismatch_with_wrapper"
    return "semantic_mismatch"


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and 95% bootstrap confidence interval."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    n = len(values)
    mean_val = sum(values) / n
    if n == 1:
        return {"mean": mean_val, "ci_low": mean_val, "ci_high": mean_val}

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_bootstrap):
        sample_sum = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)

    means.sort()
    low_idx = max(0, int(0.025 * len(means)))
    high_idx = min(len(means) - 1, int(0.975 * len(means)))
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(means[low_idx], 4),
        "ci_high": round(means[high_idx], 4),
    }


def evaluate_predictions(
    records: Sequence[dict[str, str]],
    extracted_predictions: Sequence[tuple[str, bool]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate predictions across exact match, SQLite validity, token F1, and slices."""
    if len(records) != len(extracted_predictions):
        raise ValueError("records and extracted_predictions must have identical lengths.")

    exact_scores: list[float] = []
    sqlite_scores: list[float] = []
    f1_scores: list[float] = []
    wrapper_flags: list[float] = []

    category_counts: Counter[str] = Counter()
    slice_scores: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"exact_match": [], "sqlite_valid": [], "token_f1": []}
    )
    per_example: list[dict[str, Any]] = []

    for row, (pred_sql, had_wrapper) in zip(records, extracted_predictions):
        gold_sql = row["answer"]
        exact = 1.0 if normalize_sql(pred_sql) == normalize_sql(gold_sql) else 0.0
        sqlite_ok, sqlite_err = validate_sqlite_query(row["context"], pred_sql)
        sqlite_val = 1.0 if sqlite_ok else 0.0
        f1 = compute_token_f1(pred_sql, gold_sql)
        category = categorize_prediction(
            pred_sql, gold_sql, sqlite_ok, sqlite_err, had_wrapper
        )

        exact_scores.append(exact)
        sqlite_scores.append(sqlite_val)
        f1_scores.append(f1)
        wrapper_flags.append(1.0 if had_wrapper else 0.0)
        category_counts[category] += 1

        complexity = row.get("complexity", "unknown")
        slice_scores[complexity]["exact_match"].append(exact)
        slice_scores[complexity]["sqlite_valid"].append(sqlite_val)
        slice_scores[complexity]["token_f1"].append(f1)

        per_example.append(
            {
                "question": row["question"],
                "context": row["context"],
                "gold_sql": gold_sql,
                "pred_sql": pred_sql,
                "complexity": complexity,
                "exact_match": bool(exact),
                "sqlite_valid": sqlite_ok,
                "sqlite_error": sqlite_err,
                "token_f1": round(f1, 4),
                "had_wrapper": had_wrapper,
                "category": category,
            }
        )

    by_complexity = {
        comp: {
            "count": len(vals["exact_match"]),
            "exact_match": round(sum(vals["exact_match"]) / len(vals["exact_match"]), 4),
            "sqlite_valid": round(sum(vals["sqlite_valid"]) / len(vals["sqlite_valid"]), 4),
            "token_f1": round(sum(vals["token_f1"]) / len(vals["token_f1"]), 4),
        }
        for comp, vals in sorted(slice_scores.items())
    }

    summary = {
        "num_examples": len(records),
        "exact_match": bootstrap_ci(exact_scores, n_bootstrap=n_bootstrap, seed=seed),
        "sqlite_valid_rate": bootstrap_ci(sqlite_scores, n_bootstrap=n_bootstrap, seed=seed + 1),
        "token_f1": bootstrap_ci(f1_scores, n_bootstrap=n_bootstrap, seed=seed + 2),
        "wrapper_rate": round(sum(wrapper_flags) / len(wrapper_flags), 4) if wrapper_flags else 0.0,
        "error_taxonomy": dict(sorted(category_counts.items())),
        "by_complexity": by_complexity,
    }
    return summary, per_example
