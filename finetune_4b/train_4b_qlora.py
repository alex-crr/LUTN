#!/usr/bin/env python3
"""4-bit NF4 QLoRA fine-tuning of Qwen3-4B-Instruct-2507 on RTX 4070 (8 GB VRAM)."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_SEQ_LEN = 1024


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def tokenize_with_assistant_mask(example: dict, tokenizer) -> dict:
    messages = example["messages"]
    input_ids: list[int] = []
    labels: list[int] = []
    prev_len = 0
    for i, msg in enumerate(messages):
        prefix_text = tokenizer.apply_chat_template(messages[: i + 1], tokenize=False, add_generation_prompt=False)
        prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        new_tokens = prefix_ids[prev_len:]
        if msg["role"] == "assistant":
            prompt_before = tokenizer.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
            header_end = len(tokenizer(prompt_before, add_special_tokens=False)["input_ids"])
            header_len = max(0, header_end - prev_len)
            input_ids.extend(new_tokens)
            labels.extend([-100] * header_len + new_tokens[header_len:])
        else:
            input_ids.extend(new_tokens)
            labels.extend([-100] * len(new_tokens))
        prev_len = len(prefix_ids)

    input_ids = input_ids[:MAX_SEQ_LEN]
    labels = labels[:MAX_SEQ_LEN]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


@dataclass
class CausalLMCollator:
    pad_token_id: int

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        b_ids, b_lbl, b_mask = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            b_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            b_lbl.append(f["labels"] + [-100] * pad)
            b_mask.append(f["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(b_ids, dtype=torch.long),
            "labels": torch.tensor(b_lbl, dtype=torch.long),
            "attention_mask": torch.tensor(b_mask, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out-subdir", default="v1_qwen3_4b")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    out_dir = root / "outputs" / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = root.parent / "finetune" / "outputs" / "runs" / args.out_subdir
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(tb_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = Dataset.from_list(load_jsonl(root / "data" / "train.jsonl")).map(
        lambda ex: tokenize_with_assistant_mask(ex, tokenizer), remove_columns=["messages"]
    )
    eval_ds = Dataset.from_list(load_jsonl(root / "data" / "eval.jsonl")).map(
        lambda ex: tokenize_with_assistant_mask(ex, tokenizer), remove_columns=["messages"]
    )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1.5e-4,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        report_to=["tensorboard"],
        dataloader_pin_memory=False,
        optim="paged_adamw_8bit",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=CausalLMCollator(tokenizer.pad_token_id),
    )

    t0 = time.perf_counter()
    trainer.train()
    elapsed = round(time.perf_counter() - t0, 1)
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    eval_metrics = trainer.evaluate()
    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Merge adapter into BF16 base on CPU to avoid 4-bit dequantization artifacts
    del model, trainer
    torch.cuda.empty_cache()
    from peft import PeftModel
    base_cpu = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base_cpu, str(adapter_dir)).merge_and_unload()
    merged_dir = out_dir / "merged"
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    summary = {"model": args.model, "train_s": elapsed, "peak_vram_gb": peak_gb, "eval_loss": round(eval_metrics["eval_loss"], 4)}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("4B_TRAIN_DONE:", json.dumps(summary))


if __name__ == "__main__":
    main()
