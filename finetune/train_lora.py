#!/usr/bin/env python3
"""Fine-tune SmolLM2-360M-Instruct with BF16 LoRA and assistant-only loss masking."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
MAX_SEQ_LEN = 512


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize_with_assistant_mask(example: dict, tokenizer) -> dict:
    """Tokenize ChatML conversation and mask non-assistant tokens with -100."""
    messages = example["messages"]
    input_ids: list[int] = []
    labels: list[int] = []

    # Incrementally render prefixes so BPE boundaries never drift
    prev_len = 0
    for i, msg in enumerate(messages):
        prefix_text = tokenizer.apply_chat_template(
            messages[: i + 1],
            tokenize=False,
            add_generation_prompt=False,
        )
        prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]

        if msg["role"] == "assistant":
            # Mask the `<|im_start|>assistant\n` header, unmask response + `<|im_end|>`
            prompt_before_reply = tokenizer.apply_chat_template(
                messages[:i],
                tokenize=False,
                add_generation_prompt=True,
            )
            header_end = len(tokenizer(prompt_before_reply, add_special_tokens=False)["input_ids"])
            assert header_end >= prev_len, "Chat template header overlap"
            new_tokens = prefix_ids[prev_len:]
            header_len = header_end - prev_len
            input_ids.extend(new_tokens)
            labels.extend([-100] * header_len + new_tokens[header_len:])
        else:
            new_tokens = prefix_ids[prev_len:]
            input_ids.extend(new_tokens)
            labels.extend([-100] * len(new_tokens))

        prev_len = len(prefix_ids)

    input_ids = input_ids[:MAX_SEQ_LEN]
    labels = labels[:MAX_SEQ_LEN]
    attention_mask = [1] * len(input_ids)

    assert any(lbl != -100 for lbl in labels), "No unmasked assistant tokens found!"
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


@dataclass
class CausalLMCollator:
    pad_token_id: int

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_labels, batch_mask = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-subdir", default="v3_qwen25_05b")
    cli_args = parser.parse_args()

    root = Path(__file__).resolve().parent
    data_dir = root / cli_args.data_dir
    out_dir = root / "outputs" / cli_args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(root / "outputs" / "runs" / cli_args.out_subdir)

    train_raw = load_jsonl(data_dir / "train.jsonl")
    eval_raw = load_jsonl(data_dir / "eval.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(cli_args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = Dataset.from_list(train_raw).map(
        lambda ex: tokenize_with_assistant_mask(ex, tokenizer),
        remove_columns=["messages"],
    )
    eval_ds = Dataset.from_list(eval_raw).map(
        lambda ex: tokenize_with_assistant_mask(ex, tokenizer),
        remove_columns=["messages"],
    )

    max_tok_len = max(max(len(x["input_ids"]) for x in train_ds), max(len(x["input_ids"]) for x in eval_ds))
    print(f"Train={len(train_ds)}, Eval={len(eval_ds)}, max_seq_len={max_tok_len}")

    model = AutoModelForCausalLM.from_pretrained(
        cli_args.model,
        dtype=torch.bfloat16,
    ).to("cuda")
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    checkpoints_dir = out_dir / "checkpoints"
    args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        bf16=True,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1.5e-4,
        lr_scheduler_type="cosine",
        warmup_steps=25,
        weight_decay=0.05,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        report_to="tensorboard",
        dataloader_pin_memory=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=CausalLMCollator(pad_token_id=tokenizer.pad_token_id),
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.train()
    wall_s = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"Training finished in {wall_s:.1f}s | Peak VRAM: {peak_vram_gb:.2f} GiB")

    adapter_dir = out_dir / "lora-adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    merged_model = trainer.model.merge_and_unload()
    merged_dir = out_dir / "merged"
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print(f"Saved adapter -> {adapter_dir}")
    print(f"Saved merged HF model -> {merged_dir}")


if __name__ == "__main__":
    main()
