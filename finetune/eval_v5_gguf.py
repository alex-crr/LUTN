#!/usr/bin/env python3
"""Evaluate a quantized LUTN v5 short-action GGUF model against data_v5/eval.jsonl."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import requests

from action_schema import render_action


def format_chatml_prompt(messages: list[dict]) -> str:
    parts = []
    for m in messages[:-1]:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def norm_gcode(s: str | None) -> str | None:
    if s is None:
        return None
    return "\n".join(re.sub(r"\s+", " ", ln.strip().upper()) for ln in s.strip().splitlines() if ln.strip())


def wait_for_health(url: str, timeout_s: float = 30.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = requests.get(f"{url}/health", timeout=1.0)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"llama-server did not become healthy within {timeout_s}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf", type=Path, help="Path to v5 GGUF model")
    parser.add_argument("--eval-file", type=Path, default=Path(__file__).resolve().parent / "data_v5/eval.jsonl")
    parser.add_argument("--grammar", type=Path, default=Path(__file__).resolve().parent / "lutn_v5.gbnf")
    parser.add_argument("--server-bin", type=Path, default=Path(__file__).resolve().parent / ".tools/llama.cpp/build/bin/llama-server")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    grammar_text = args.grammar.read_text(encoding="utf-8")
    eval_rows = [json.loads(line) for line in args.eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    base_url = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(
        [str(args.server_bin), "-m", str(args.gguf), "--host", "127.0.0.1", "--port", str(args.port), "-t", "8", "-c", "512", "-ngl", "0", "--no-webui"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_health(base_url, timeout_s=30.0)
        t0 = time.perf_counter()

        json_valid = 0
        intent_correct = 0
        intent_totals: Counter = Counter()
        intent_hits: Counter = Counter()
        gcode_total = 0
        gcode_exact = 0
        non_gcode_total = 0
        false_pos_gcode = 0
        esc_total = 0
        esc_ctx_hits = 0
        faq_total = 0
        faq_hits = 0
        gen_tokens: list[int] = []
        failures: list[dict] = []

        for idx, row in enumerate(eval_rows):
            exp_action = json.loads(row["messages"][-1]["content"])
            exp_rendered = render_action(exp_action)
            exp_intent = exp_rendered["intent"]
            intent_totals[exp_intent] += 1

            prompt = format_chatml_prompt(row["messages"])
            req_t0 = time.perf_counter()
            resp = requests.post(
                f"{base_url}/completion",
                json={
                    "prompt": prompt,
                    "grammar": grammar_text,
                    "temperature": 0.0,
                    "n_predict": 48,
                    "stop": ["<|im_end|>"],
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            j = resp.json()
            raw = j.get("content", "").strip()
            gen_tokens.append(j.get("timings", {}).get("predicted_n", 0))

            try:
                pred_action = json.loads(raw)
                pred_rendered = render_action(pred_action)
                json_valid += 1
            except Exception as exc:
                failures.append({"idx": idx, "user": row["messages"][-2]["content"], "error": str(exc), "raw": raw})
                continue

            pred_intent = pred_rendered["intent"]
            if pred_intent == exp_intent:
                intent_correct += 1
                intent_hits[exp_intent] += 1

            if exp_intent == "gcode":
                gcode_total += 1
                if norm_gcode(pred_rendered["gcode"]) == norm_gcode(exp_rendered["gcode"]):
                    gcode_exact += 1
                else:
                    failures.append({
                        "idx": idx,
                        "user": row["messages"][-2]["content"],
                        "exp_action": exp_action,
                        "pred_action": pred_action,
                        "exp_gcode": exp_rendered["gcode"],
                        "pred_gcode": pred_rendered["gcode"],
                    })
            else:
                non_gcode_total += 1
                if pred_intent == "gcode" or pred_rendered["gcode"] is not None:
                    false_pos_gcode += 1
                    failures.append({"idx": idx, "type": "false_pos_gcode", "user": row["messages"][-2]["content"], "pred_action": pred_action})

            if exp_intent == "escalate":
                esc_total += 1
                if set(pred_rendered["context"]) == set(exp_rendered["context"]):
                    esc_ctx_hits += 1

            if exp_action.get("a") == "faq":
                faq_total += 1
                if pred_action == exp_action:
                    faq_hits += 1

        n = len(eval_rows)
        summary = {
            "gguf": str(args.gguf),
            "n_eval": n,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "avg_gen_tokens": round(sum(gen_tokens) / max(1, len(gen_tokens)), 2),
            "json_valid_pct": round(100.0 * json_valid / n, 1),
            "intent_acc_pct": round(100.0 * intent_correct / n, 1),
            "intent_breakdown": {k: f"{intent_hits[k]}/{intent_totals[k]} ({100*intent_hits[k]/intent_totals[k]:.1f}%)" for k in sorted(intent_totals)},
            "gcode_exact_pct": round(100.0 * gcode_exact / max(1, gcode_total), 1),
            "false_pos_gcode_pct": round(100.0 * false_pos_gcode / max(1, non_gcode_total), 1),
            "escalate_ctx_pct": round(100.0 * esc_ctx_hits / max(1, esc_total), 1),
            "faq_exact_pct": round(100.0 * faq_hits / max(1, faq_total), 1),
            "failures_count": len(failures),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if args.out_json:
            args.out_json.write_text(json.dumps({"summary": summary, "failures": failures}, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
