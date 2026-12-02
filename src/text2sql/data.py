"""Data cleaning, complexity tagging, and leakage-free schema-grouped splitting."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Iterable

_JOIN_RE = re.compile(r"\bJOIN\b", re.IGNORECASE)
_AGG_RE = re.compile(
    r"\b(?:GROUP\s+BY|HAVING)\b|\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(",
    re.IGNORECASE,
)
_WHERE_RE = re.compile(r"\bWHERE\b", re.IGNORECASE)


@dataclass(frozen=True)
class DataQualityReport:
    raw_count: int
    missing_or_empty_count: int
    duplicate_count: int
    clean_count: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def normalize_schema_key(context: str) -> str:
    """Normalize DDL schema string for deduplication and group splitting."""
    return " ".join(context.strip().split()).lower()


def classify_sql_complexity(sql: str) -> str:
    """Tag SQL query complexity for slice-based evaluation."""
    if _JOIN_RE.search(sql):
        return "join_query"
    if _AGG_RE.search(sql):
        return "aggregation_groupby"
    if _WHERE_RE.search(sql):
        return "where_filter"
    return "simple_select"


def clean_records(
    records: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, str]], DataQualityReport]:
    """Drop missing/empty records and exact duplicates while tracking counts."""
    raw_count = 0
    missing_count = 0
    duplicate_count = 0
    seen: set[tuple[str, str, str]] = set()
    cleaned: list[dict[str, str]] = []

    for row in records:
        raw_count += 1
        context = row.get("context")
        question = row.get("question")
        answer = row.get("answer")

        if not all(isinstance(v, str) and v.strip() for v in (context, question, answer)):
            missing_count += 1
            continue

        ctx_clean = context.strip()
        q_clean = question.strip()
        ans_clean = answer.strip()
        key = (normalize_schema_key(ctx_clean), q_clean.lower(), ans_clean.lower())

        if key in seen:
            duplicate_count += 1
            continue

        seen.add(key)
        cleaned.append(
            {
                "context": ctx_clean,
                "question": q_clean,
                "answer": ans_clean,
                "complexity": classify_sql_complexity(ans_clean),
                "schema_group": normalize_schema_key(ctx_clean),
            }
        )

    report = DataQualityReport(
        raw_count=raw_count,
        missing_or_empty_count=missing_count,
        duplicate_count=duplicate_count,
        clean_count=len(cleaned),
    )
    return cleaned, report


def _cap_split(
    rows: list[dict[str, str]],
    max_samples: int | None,
    rng: random.Random,
) -> list[dict[str, str]]:
    if max_samples is None or len(rows) <= max_samples:
        return rows
    sampled = list(rows)
    rng.shuffle(sampled)
    return sampled[:max_samples]


def schema_grouped_split(
    records: list[dict[str, str]],
    *,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Split records by schema group so train/val/test share zero table schemas.

    Grouping by schema prevents the model from memorizing table/column names
    during training and tests generalization to unseen schemas.
    """
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be in (0, 1) and sum < 1.")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in records:
        group_key = row.get("schema_group") or normalize_schema_key(row["context"])
        grouped[group_key].append(row)

    group_keys = sorted(grouped.keys())
    if len(group_keys) < 3:
        raise ValueError("Need at least 3 distinct schema groups to form train/val/test.")

    rng = random.Random(seed)
    rng.shuffle(group_keys)

    total_rows = len(records)
    train_target = total_rows * train_ratio
    val_target = total_rows * val_ratio

    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []

    for idx, key in enumerate(group_keys):
        remaining_groups = len(group_keys) - idx
        # Reserve at least 1 group each for val and test if they are still empty.
        need_val = 1 if not val_rows else 0
        need_test = 1 if not test_rows else 0

        if len(train_rows) < train_target and remaining_groups > (need_val + need_test):
            train_rows.extend(grouped[key])
        elif len(val_rows) < val_target and remaining_groups > need_test:
            val_rows.extend(grouped[key])
        else:
            test_rows.extend(grouped[key])

    train_rows = _cap_split(train_rows, max_train_samples, random.Random(seed + 1))
    val_rows = _cap_split(val_rows, max_val_samples, random.Random(seed + 2))
    test_rows = _cap_split(test_rows, max_test_samples, random.Random(seed + 3))

    return {"train": train_rows, "val": val_rows, "test": test_rows}
