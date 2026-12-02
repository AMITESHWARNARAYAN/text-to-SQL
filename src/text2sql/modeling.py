"""Shared model, tokenizer, quantization, and batched inference helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from text2sql.config import ModelConfig
from text2sql.prompts import build_messages, extract_sql


def get_compute_dtype():
    """Choose bfloat16 when supported by GPU hardware, otherwise float16/float32."""
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_tokenizer(model_id: str, *, padding_side: str = "right"):
    """Load tokenizer with guaranteed pad_token and explicit padding side."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_causal_lm(
    model_cfg: ModelConfig,
    *,
    adapter_path: str | Path | None = None,
    for_training: bool = False,
):
    """Load base causal LM (optionally 4-bit QLoRA) and attach a PEFT adapter if given."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    compute_dtype = get_compute_dtype()
    quantization_config = None
    if model_cfg.load_in_4bit and torch.cuda.is_available():
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=model_cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=model_cfg.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    ver_parts = []
    for part in transformers.__version__.split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        ver_parts.append(int(digits) if digits else 0)
    dtype_key = "dtype" if tuple(ver_parts) >= (4, 56) else "torch_dtype"

    model_kwargs: dict[str, Any] = {
        "device_map": "auto" if torch.cuda.is_available() else None,
        dtype_key: compute_dtype,
        "trust_remote_code": False,
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(model_cfg.base_model_id, **model_kwargs)
    if for_training:
        model.config.use_cache = False

    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))

    return model


def format_prompt_for_inference(tokenizer: Any, context: str, question: str) -> str:
    """Render an inference prompt matching the exact chat template used in training."""
    messages = build_messages(context=context, question=question, answer=None)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_sql_batch(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict[str, str]],
    *,
    max_new_tokens: int = 192,
    batch_size: int = 8,
) -> list[tuple[str, bool]]:
    """Run deterministic greedy SQL generation over records in batches."""
    import torch

    model.eval()
    original_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    results: list[tuple[str, bool]] = []
    device = next(model.parameters()).device

    try:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            prompts = [
                format_prompt_for_inference(tokenizer, row["context"], row["question"])
                for row in batch
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)

            input_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            for row_idx in range(outputs.shape[0]):
                gen_tokens = outputs[row_idx, input_len:]
                raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
                results.append(extract_sql(raw_text))
    finally:
        tokenizer.padding_side = original_side

    return results
