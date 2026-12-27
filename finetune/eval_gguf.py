#!/usr/bin/env python3
"""Evaluate a quantized LUTN GGUF model against data/eval.jsonl using lutn.gbnf."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import requests


def format_chatml_prompt(messages: list[dict]) -> str:
    """Render all turns before the final assistant turn in SmolLM2 ChatML format."""
    parts = []
    for m in messages[:-1]:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def norm_gcode(s: str | None) -> str | None:
    if s is None:
        return None
    lines = [re.sub(r"\s+", " ", line.strip().upper()) for line in s.strip().splitlines() if line.strip()]
    return "\n".join(lines)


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
    parser.add_argument("gguf", type=Path, help="Path to GGUF model")
    parser.add_argument("--eval-file", type=Path, default=Path(__file__).resolve().parent / "data/eval.jsonl")
    parser.add_argument("--grammar", type=Path, default=Path(__file__).resolve().parent / "lutn.gbnf")
    parser.add_argument("--server-bin", type=Path, default=Path(__file__).resolve().parent / ".tools/llama.cpp/build/bin/llama-server")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    grammar_text = args.grammar.read_text(encoding="utf-8")
    with args.eval_file.open("r", encoding="utf-8") as f:
        eval_rows = [json.loads(line) for line in f if line.strip()]

    base_url = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(
        [
            str(args.server_bin),
            "-m",
            str(args.gguf),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "-t",
            "8",
            "-c",
            "512",
            "-ngl",
            "0",
        ],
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
        failures: list[dict] = []
        results: list[dict] = []

        for idx, row in enumerate(eval_rows):
            expected = json.loads(row["messages"][-1]["content"])
            exp_intent = expected["intent"]
            intent_totals[exp_intent] += 1

            prompt = format_chatml_prompt(row["messages"])
            req_t0 = time.perf_counter()
            resp = requests.post(
                f"{base_url}/completion",
                json={
                    "prompt": prompt,
                    "grammar": grammar_text,
                    "temperature": 0.0,
                    "n_predict": 96,
                    "stop": ["<|im_end|>"],
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            latency_ms = round((time.perf_counter() - req_t0) * 1000, 1)
            raw = resp.json().get("content", "").strip()

            try:
                pred = json.loads(raw)
                json_valid += 1
            except json.JSONDecodeError:
                fail_item = {"idx": idx, "user": row["messages"][-2]["content"], "expected": expected, "raw": raw}
                failures.append(fail_item)
                results.append({**fail_item, "predicted": None, "ok": False, "intent_ok": False, "gcode_ok": False, "latency_ms": latency_ms})
                continue

            pred_intent = pred.get("intent")
            intent_ok = pred_intent == exp_intent
            if intent_ok:
                intent_correct += 1
                intent_hits[exp_intent] += 1

            ok = intent_ok
            gcode_ok = True

            if exp_intent == "gcode":
                gcode_total += 1
                if norm_gcode(pred.get("gcode")) == norm_gcode(expected["gcode"]):
                    gcode_exact += 1
                else:
                    gcode_ok = False
                    ok = False
            else:
                non_gcode_total += 1
                if pred.get("gcode") is not None:
                    false_pos_gcode += 1
                    gcode_ok = False
                    ok = False

            if exp_intent == "escalate":
                esc_total += 1
                if set(pred.get("context", [])) == set(expected["context"]):
                    esc_ctx_hits += 1
                elif pred_intent == "escalate" and len(pred.get("context", [])) > 0:
                    ok = False

            results.append({
                "idx": idx,
                "user": row["messages"][-2]["content"],
                "expected": expected,
                "predicted": pred,
                "ok": ok,
                "intent_ok": intent_ok,
                "gcode_ok": gcode_ok,
                "latency_ms": latency_ms,
            })

            if not ok:
                failures.append(
                    {
                        "idx": idx,
                        "user": row["messages"][-2]["content"],
                        "expected": expected,
                        "predicted": pred,
                    }
                )

        elapsed = time.perf_counter() - t0
        n = len(eval_rows)
        summary = {
            "model": str(args.gguf),
            "total": n,
            "elapsed_s": round(elapsed, 2),
            "json_valid_pct": round(100 * json_valid / n, 1),
            "intent_acc_pct": round(100 * intent_correct / n, 1),
            "per_intent_acc_pct": {
                k: round(100 * intent_hits[k] / intent_totals[k], 1) for k in sorted(intent_totals)
            },
            "gcode_exact_pct": round(100 * gcode_exact / gcode_total, 1) if gcode_total else 0.0,
            "false_positive_gcode_pct": round(100 * false_pos_gcode / non_gcode_total, 1) if non_gcode_total else 0.0,
            "escalate_ctx_exact_pct": round(100 * esc_ctx_hits / esc_total, 1) if esc_total else 0.0,
            "failures_count": len(failures),
            "failures_sample": failures[:10],
        }

        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.out_json:
            full_report = {**summary, "results": results}
            args.out_json.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
