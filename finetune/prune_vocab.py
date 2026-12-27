#!/usr/bin/env python3
"""Losslessly prune Qwen2.5-0.5B vocabulary to French + English + ASCII/G-code."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FR_EXTRA = set("àâæçéèêëîïôœùûüÿÀÂÆÇÉÈÊËÎÏÔŒÙÛÜŸ°€«»²³µ±×÷–—‘’“”…")


def bytes_to_unicode_inv() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def is_strict_fr_en_token(tok: str, u2b: dict[str, int], base_tokens: set[str]) -> bool:
    if tok in base_tokens:
        return True
    try:
        s = bytes(u2b[c] for c in tok).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return False
    for ch in s:
        cp = ord(ch)
        if ch in "\t\n\r" or (0x20 <= cp <= 0x7E) or (ch in FR_EXTRA):
            continue
        return False
    return True


def remap_id(val, id_map: dict[int, int]):
    if val is None:
        return None
    if isinstance(val, list):
        return [id_map[v] for v in val if v in id_map]
    return id_map[val]


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=root / "outputs" / "v4_qwen25_05b" / "merged")
    parser.add_argument("--dst", type=Path, default=root / "outputs" / "v4_qwen25_05b_fren" / "merged")
    args = parser.parse_args()
    src_dir = args.src
    dst_dir = args.dst
    dst_dir.mkdir(parents=True, exist_ok=True)

    tj = json.loads((src_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens: list[dict] = tj.get("added_tokens", [])

    u2b = bytes_to_unicode_inv()
    base_tokens = set(u2b.keys())

    # Build merge parent map
    parents: dict[str, tuple[str, str]] = {}
    for m in merges:
        a, b = m if isinstance(m, list) else m.split(" ")
        ab = a + b
        if ab not in parents:
            parents[ab] = (a, b)

    kept_reg = set(base_tokens) | {t for t in vocab if is_strict_fr_en_token(t, u2b, base_tokens)}

    # Upward BPE merge closure
    stack = list(kept_reg)
    while stack:
        t = stack.pop()
        if t in parents:
            for p in parents[t]:
                if p not in kept_reg:
                    kept_reg.add(p)
                    stack.append(p)

    # Sort kept regular tokens by original ID -> contiguous 0..N_reg-1
    kept_reg_sorted = sorted(kept_reg, key=lambda t: vocab[t])
    id_map: dict[int, int] = {}
    new_vocab: dict[str, int] = {}
    for new_id, tok in enumerate(kept_reg_sorted):
        old_id = vocab[tok]
        id_map[old_id] = new_id
        new_vocab[tok] = new_id

    # Sort added tokens by original ID -> contiguous N_reg..N_reg+N_added-1
    n_reg = len(kept_reg_sorted)
    added_sorted = sorted(added_tokens, key=lambda a: a["id"])
    new_added = []
    for offset, item in enumerate(added_sorted):
        new_id = n_reg + offset
        id_map[item["id"]] = new_id
        new_item = dict(item)
        new_item["id"] = new_id
        new_added.append(new_item)

    total_used = n_reg + len(new_added)
    new_vocab_size = ((total_used + 63) // 64) * 64
    print(f"Vocab pruned: {len(vocab)}+{len(added_tokens)} -> {n_reg}+{len(new_added)} = {total_used} (padded to {new_vocab_size})")

    # Filter merges preserving exact format
    new_merges = []
    for m in merges:
        a, b = m if isinstance(m, list) else m.split(" ")
        if a in kept_reg and b in kept_reg and (a + b) in kept_reg:
            new_merges.append(m)
    print(f"Merges kept: {len(new_merges)} / {len(merges)}")

    # Write tokenizer files
    tj["model"]["vocab"] = new_vocab
    tj["model"]["merges"] = new_merges
    tj["added_tokens"] = new_added
    (dst_dir / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")

    for fname in ("tokenizer_config.json", "chat_template.jinja"):
        fpath = src_dir / fname
        if fpath.exists():
            shutil.copy2(fpath, dst_dir / fname)

    if (src_dir / "vocab.json").exists():
        (dst_dir / "vocab.json").write_text(json.dumps(new_vocab, ensure_ascii=False), encoding="utf-8")
    if (src_dir / "merges.txt").exists():
        header = (src_dir / "merges.txt").read_text(encoding="utf-8").splitlines()[0]
        merge_lines = [header] + [f"{m[0]} {m[1]}" if isinstance(m, list) else m for m in new_merges]
        (dst_dir / "merges.txt").write_text("\n".join(merge_lines) + "\n", encoding="utf-8")

    # Slice model embedding weights
    model = AutoModelForCausalLM.from_pretrained(str(src_dir), dtype=torch.bfloat16)
    old_embed = model.get_input_embeddings().weight.data
    hidden_size = old_embed.shape[1]
    old_params = sum(p.numel() for p in model.parameters())

    new_embed = torch.zeros((new_vocab_size, hidden_size), dtype=old_embed.dtype)
    for old_id, new_id in id_map.items():
        new_embed[new_id] = old_embed[old_id]

    model.model.embed_tokens.weight = torch.nn.Parameter(new_embed)
    model.config.vocab_size = new_vocab_size
    model.config.bos_token_id = remap_id(model.config.bos_token_id, id_map)
    model.config.eos_token_id = remap_id(model.config.eos_token_id, id_map)
    model.tie_weights()

    if model.generation_config is not None:
        model.generation_config.bos_token_id = remap_id(model.generation_config.bos_token_id, id_map)
        model.generation_config.eos_token_id = remap_id(model.generation_config.eos_token_id, id_map)
        model.generation_config.pad_token_id = remap_id(model.generation_config.pad_token_id, id_map)

    new_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {old_params/1e6:.2f}M -> {new_params/1e6:.2f}M (-{(old_params-new_params)/1e6:.2f}M)")
    model.save_pretrained(str(dst_dir))

    # Strict bit-for-bit lossless verification across all train + eval data
    orig_tok = AutoTokenizer.from_pretrained(str(src_dir))
    pruned_tok = AutoTokenizer.from_pretrained(str(dst_dir))

    for sp in ("<|im_start|>", "<|im_end|>"):
        o_ids = orig_tok.encode(sp, add_special_tokens=False)
        p_ids = pruned_tok.encode(sp, add_special_tokens=False)
        assert len(o_ids) == 1 and len(p_ids) == 1 and id_map[o_ids[0]] == p_ids[0], f"Special token mismatch for {sp}: {o_ids} vs {p_ids}"

    checked = 0
    for jpath in (root / "data" / "train.jsonl", root / "data" / "eval.jsonl"):
        with jpath.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for msg in row["messages"]:
                    text = msg["content"]
                    o_ids = orig_tok.encode(text, add_special_tokens=False)
                    mapped = [id_map[i] for i in o_ids]
                    p_ids = pruned_tok.encode(text, add_special_tokens=False)
                    assert mapped == p_ids, f"Token mismatch on: {text!r}\n  mapped={mapped}\n  pruned={p_ids}"
                    assert pruned_tok.decode(p_ids) == text, f"Decode mismatch on: {text!r}"
                    checked += 1

    print(f"Lossless verification PASSED across {checked} messages (100% bit-for-bit match)!")


if __name__ == "__main__":
    main()
