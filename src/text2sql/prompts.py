"""Prompt construction and SQL extraction utilities."""

from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are an expert SQLite developer. Given a database schema and a natural "
    "language question, output only a single valid SQLite SELECT query that "
    "answers the question. Do not include explanations or markdown formatting."
)

_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_PREFIX_RE = re.compile(r"^(?:sql\s*query|sqlite|sql)\s*:\s*", re.IGNORECASE)


def build_user_prompt(context: str, question: str) -> str:
    """Format a database schema context and question into a deterministic prompt."""
    return (
        f"### Database Schema\n{context.strip()}\n\n"
        f"### Question\n{question.strip()}\n\n"
        "### SQL"
    )


def build_messages(
    context: str,
    question: str,
    answer: str | None = None,
) -> list[dict[str, str]]:
    """Build chat messages compatible with Hugging Face tokenizer chat templates."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(context, question)},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer.strip()})
    return messages


def extract_sql(raw_output: str) -> tuple[str, bool]:
    """Extract a clean SQL statement from raw model output.

    Returns a tuple of (cleaned_sql, had_wrapper_or_prose).
    """
    text = raw_output.strip()
    if not text:
        return "", False

    had_wrapper = False

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
        had_wrapper = True

    if _PREFIX_RE.match(text):
        text = _PREFIX_RE.sub("", text, count=1).strip()
        had_wrapper = True

    # If the model appended prose after a semicolon, keep up to the first statement.
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    joined = " ".join(lines).strip()
    if ";" in joined:
        first_stmt, remainder = joined.split(";", 1)
        if remainder.strip():
            had_wrapper = True
        joined = first_stmt.strip() + ";"

    return joined, had_wrapper
