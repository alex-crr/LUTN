#!/usr/bin/env python3
"""Convert v4 data/{train,eval}.jsonl to compact v5 typed-action data_v5/{train,eval}.jsonl."""

from __future__ import annotations

import json
import re
from pathlib import Path

from action_schema import V5_SYSTEM_PROMPT, render_action, v4_to_v5_action
from extra_v5_examples import get_extra_v5_rows


def norm_gcode(s: str | None) -> str | None:
    if s is None:
        return None
    return "\n".join(re.sub(r"\s+", " ", ln.strip().upper()) for ln in s.strip().splitlines() if ln.strip())


def convert_split(src: Path, dst: Path, extra_rows: list[dict] | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_lines: list[str] = []
    gcode_mismatches = 0
    total_turns = 0

    for idx, row in enumerate(rows):
        new_msgs = []
        for msg in row["messages"]:
            if msg["role"] == "system":
                new_msgs.append({"role": "system", "content": V5_SYSTEM_PROMPT})
            elif msg["role"] == "user":
                new_msgs.append(msg)
            elif msg["role"] == "assistant":
                total_turns += 1
                v4_obj = json.loads(msg["content"])
                v5_obj = v4_to_v5_action(v4_obj)
                rendered = render_action(v5_obj)
                assert rendered["intent"] == v4_obj["intent"], (idx, rendered, v4_obj)
                assert rendered["context"] == v4_obj["context"], (idx, rendered, v4_obj)
                if norm_gcode(rendered["gcode"]) != norm_gcode(v4_obj["gcode"]):
                    gcode_mismatches += 1
                    print("MISMATCH:", idx, v4_obj["gcode"], "vs", rendered["gcode"])
                new_msgs.append({"role": "assistant", "content": json.dumps(v5_obj, ensure_ascii=False, separators=(",", ":"))})
        out_lines.append(json.dumps({"messages": new_msgs}, ensure_ascii=False))

    if extra_rows:
        for erow in extra_rows:
            total_turns += 1
            out_lines.append(json.dumps(erow, ensure_ascii=False))

    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"{src.name} -> {dst}: {len(out_lines)} rows, {total_turns} assistant turns, gcode_mismatches={gcode_mismatches}")
    assert gcode_mismatches == 0, f"Found {gcode_mismatches} G-code round-trip mismatches!"


def main() -> None:
    root = Path(__file__).resolve().parent
    extra = get_extra_v5_rows()
    convert_split(root / "data" / "train.jsonl", root / "data_v5" / "train.jsonl", extra_rows=extra)
    convert_split(root / "data" / "eval.jsonl", root / "data_v5" / "eval.jsonl")


if __name__ == "__main__":
    main()
