# Text-to-SQL Fine-Tuning (Qwen2.5-1.5B + QLoRA)

QLoRA fine-tuning and evaluation pipeline for `Qwen/Qwen2.5-1.5B-Instruct` on `b-mc2/sql-create-context`. Given a `CREATE TABLE` schema and a natural language question, the model outputs a single read-only SQLite query.

The training and benchmark scripts are set up to run on a free Kaggle GPU (T4 or P100) using 4-bit NF4 quantization (`bitsandbytes`, `peft`, `trl`).

## Design Notes

- **Schema-grouped data split (`src/text2sql/data.py`)**: `b-mc2/sql-create-context` contains multiple questions per table schema. Splitting rows randomly lets the model memorize table and column names from training schemas during evaluation. `schema_grouped_split()` groups examples by normalized `CREATE TABLE` DDL first so train, validation, and test sets have zero overlapping schemas.
- **In-memory SQLite validation (`src/text2sql/metrics.py`)**: Exact string match alone penalizes valid SQL variations and misses subtle schema errors. During evaluation, each predicted query is loaded against its DDL context in an in-memory `sqlite3` database and checked with `EXPLAIN QUERY PLAN` (restricted to single `SELECT`/`WITH` statements) to catch syntax errors and hallucinated tables or columns.
- **Baseline comparison & slices (`src/text2sql/evaluate.py`)**: Runs the zero-shot base model and the fine-tuned QLoRA adapter on the same held-out test set, computing 95% bootstrap confidence intervals, error breakdowns, and slices by query complexity (`simple_select`, `where_filter`, `aggregation_groupby`, `join_query`).
- **Kaggle GPU dtype handling (`src/text2sql/modeling.py`)**: Automatically picks `fp16` on T4/P100 GPUs and `bf16` when supported.

## Repository Layout

```text
.
├── configs/
│   └── qlora_qwen25_sql.json       # Model, dataset split, LoRA, and trainer settings
├── notebooks/
│   └── kaggle_qlora_text2sql.ipynb # Kaggle notebook for training and evaluation
├── src/text2sql/
│   ├── config.py                   # JSON config dataclasses
│   ├── data.py                     # Deduplication, complexity tags, schema-grouped split
│   ├── prompts.py                  # Chat prompt formatting and SQL extraction
│   ├── metrics.py                  # Normalization, Token F1, SQLite checks, bootstrap CIs
│   ├── modeling.py                 # 4-bit model loader and batched greedy generation
│   ├── train.py                    # QLoRA SFT training script
│   ├── evaluate.py                 # Base vs. QLoRA evaluation and plot generation
│   └── infer.py                    # Single-query CLI
├── tests/
│   └── test_pipeline.py            # Unit tests for splitting, extraction, and SQLite checks
├── pyproject.toml
└── requirements.txt
```

## Running on Kaggle

1. Create a Kaggle Notebook with **GPU T4 x2** (or **P100**) and **Internet** enabled.
2. Upload `notebooks/kaggle_qlora_text2sql.ipynb` (or clone the repo inside a Kaggle code cell):

```bash
git clone https://github.com/AMITESHWARNARAYAN/text-to-SQL.git
cd text-to-SQL
pip install -q -e .
```

3. Run training and evaluation from the notebook or CLI:

```bash
python -m text2sql.train --config configs/qlora_qwen25_sql.json
python -m text2sql.evaluate --config configs/qlora_qwen25_sql.json
```

4. Test a single query with SQLite validation:

```bash
python -m text2sql.infer \
  --schema "CREATE TABLE orders (id INTEGER, customer TEXT, total REAL);" \
  --question "What is the total spend for customer Alice?"
```

## Benchmark Results

Outputs are written to `outputs/qwen25-1.5b-sql-lora/benchmark_comparison.json` along with `training_loss.png` and `benchmark_comparison.png`. Update this table after running the Kaggle notebook:

| Model | Exact Match (95% CI) | SQLite Valid Rate (95% CI) | SQL Token F1 (95% CI) | Wrapper Rate |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen2.5-1.5B-Instruct` (zero-shot) | Pending Kaggle run | Pending Kaggle run | Pending Kaggle run | Pending Kaggle run |
| `Qwen/Qwen2.5-1.5B-Instruct` + QLoRA | Pending Kaggle run | Pending Kaggle run | Pending Kaggle run | Pending Kaggle run |

## Local Tests

Data cleaning, schema-grouped splitting, SQL normalization, and SQLite execution-plan checks run locally on CPU without GPU dependencies:

```bash
python -m unittest discover -s tests -v
```

## Model Weights

Checkpoints and `.safetensors` files are excluded via `.gitignore` to keep the repository lightweight. The fine-tuned LoRA adapter (`outputs/qwen25-1.5b-sql-lora/adapter/`) can be pushed to Hugging Face Hub using the upload cell at the end of `notebooks/kaggle_qlora_text2sql.ipynb`.
