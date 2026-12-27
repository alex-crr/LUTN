# LUTN — Two-Tier Klipper Assistant for Friday

LUTN is a two-tier French/Franglais Klipper assistant designed to run its Tier-1 command router & troubleshooter directly on a **BigTreeTech CB1** (1 GB RAM, 4× Cortex-A53) while offloading heavy diagnostics (`klippy.log`, `printer.cfg`, macro authoring) with Moonraker snapshots to a laptop.

## Architecture
- **Pre-LLM `<5 ms` Emergency Stop:** Intercepts unambiguous `M112` / *"arrêt d'urgence"* requests and calls Moonraker `/printer/emergency_stop` directly.
- **Tier-1 Edge SLM (`finetune/`):** Fine-tuned `Qwen2.5-0.5B-Instruct` with lossless FR+EN vocabulary pruning (`96,128` tokens, `444M` params, `Q4_0` 283 MB) running on the CB1 via `llama-server`.
- **State-Aware Safety Guard (`demo/safety_guard.py`):** Validates printer state (`standby`, `printing`, `paused`), `homed_axes`, relative/absolute travel bounds, `START_PRINT` thermal args, nozzle cooling during print, and spoken-French number grounding.
- **Tier-2 Laptop Offload (`demo/`):** Queues or executes heavy diagnostic jobs with Moonraker snapshots (`status`, `klippy_log`, `printer_cfg`), plus a live Two-Tier Demo Studio (`http://127.0.0.1:8765`).
