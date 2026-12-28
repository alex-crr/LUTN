# LUTN — Two-Tier Local Klipper Assistant for Friday

LUTN is a two-tier French/Franglais/English Klipper assistant built to run its **Tier-1 command router directly on a 1 GB RAM BigTreeTech CB1** alongside Klipper, Moonraker, and KlipperScreen — while escalating heavy diagnostics (`klippy.log`, `printer.cfg`, macro authoring) with Moonraker snapshots to a **Tier-2 4B model on a laptop**.

> Printer hardware & Klipper configs: [alex-crr/Friday](https://github.com/alex-crr/Friday) · **Status:** Active prototype (known failure cases tracked in [`finetune/real_failures.jsonl`](finetune/real_failures.jsonl))

---

## Architecture

1. **Pre-LLM `<5 ms` Emergency Stop:** Intercepts unambiguous `M112` / *"arrêt d'urgence"* / Spacebar / Escape triggers and hits Moonraker `/printer/emergency_stop` directly without waiting on any LLM.
2. **Tier-1 Edge SLM (`finetune/`):** `Qwen2.5-0.5B-Instruct` fine-tuned with BF16 LoRA and losslessly vocab-pruned to FR+EN (`151,936 → 96,128` tokens, `444M` params, `283 MB` `Q4_0` / `326 MB` `Q5_0`), constrained by `lutn_v5.gbnf` to emit **short typed JSON actions** (`{"a":"fan","p":30}` → deterministic Python expansion `M106 S76` via [`finetune/action_schema.py`](finetune/action_schema.py)).
3. **State-Aware Safety Guard ([`demo/safety_guard.py`](demo/safety_guard.py)):** Deterministically validates printer state (`standby`, `printing`, `paused`), `homed_axes` (including multi-step `G28` + move sequences), absolute/relative travel bounds, `START_PRINT` thermal args, cold-extrusion protection (`<170°C`), and spoken-French number grounding.
4. **Tier-2 Laptop Offload (`finetune_4b/` & `demo/`):** `Qwen3-4B-Instruct-2507` fine-tuned with 4-bit NF4 QLoRA for interactive multi-turn Klipper troubleshooting and Jinja2 macro writing using captured Moonraker snapshots (`status`, `klippy.log`, `printer.cfg`).

---

## Measured Benchmarks (`v4` Raw G-code vs `v5` / `v5.1` Typed Actions)

| Version | `eval_105` Intent / Exact G-code / FP | Unseen `adversarial_50` Intent / Exact G-code | Avg Gen Tokens | CB1 `Q4_0` Warm Latency |
| :--- | :---: | :---: | :---: | :---: |
| `v4` (raw G-code, `Q4_0`) | 98.1% / 79.2% / 0.0% | 86.0% / 37.5% | ~28 | 6.0–11.5 s |
| `v4` (raw G-code, `Q5_0`) | 99.0% / 87.0% / 2.0% | 92.0% / 43.8% | ~28 | — |
| `v5` (typed actions, `Q4_0`) | **100.0% / 98.1% / 0.0%** | 92.0% / 56.2% | 11.0–13.1 | **1.89–4.16 s** |
| `v5.1` (typed actions + `move_xyz`/`seq`, `Q4_0`) | **100.0% / 98.1% / 0.0%** | **94.0% / 68.8%** | 11.5–13.0 | ~3.2–5.4 s |
| `v5.1` (typed actions + `move_xyz`/`seq`, `Q5_0`) | 99.0% / 96.3% / 0.0% | **94.0% / 81.2%** | 11.4–13.1 | 4.5–15.0 s |

* **CB1 Footprint:** `llama-server` (`nice -n 19 -t 2 -np 1 -c 512 -cram 64`) leaves **~370–558 MiB RAM available** on a 986 MiB BTT CB1 with `klipper`, `klipper-mcu`, `moonraker`, and `KlipperScreen` all active.

---

## Repository Structure

```text
LUTN/
├── finetune/          # Tier-1 0.5B dataset, v5 typed-action schema, LoRA training, FR+EN pruning, GBNF eval
├── finetune_4b/       # Tier-2 Qwen3-4B multi-turn Klipper macro & troubleshooting QLoRA pipeline
├── demo/              # Two-Tier Demo Studio (live Moonraker webcam HUD, async exec, safety guard, Tier-2 UI)
└── docs/              # Reference Klipper / G-code schemas
```

---

## Quickstart (Demo Studio)

```bash
# Linux / Windows (Python 3.12+ and llama-server binary in finetune/.tools/)
python demo/demo_server.py
# Open http://127.0.0.1:8765
```
