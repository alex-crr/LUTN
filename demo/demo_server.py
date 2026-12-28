#!/usr/bin/env python3
"""LUTN Two-Tier Demo Server: Tier-1 Edge SLM + Safety Guard + Moonraker + Tier-2 Laptop Queue."""

from __future__ import annotations

import json
import mimetypes
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
LUTN_DIR = DEMO_DIR.parent
FINETUNE_DIR = LUTN_DIR / "finetune"
if str(FINETUNE_DIR) not in sys.path:
    sys.path.insert(0, str(FINETUNE_DIR))

from action_schema import V5_SYSTEM_PROMPT, render_action  # noqa: E402
from moonraker_client import MoonrakerClient  # noqa: E402
from safety_guard import check_emergency_stop, validate_execution  # noqa: E402

LLAMA_SERVER_BIN = (
    FINETUNE_DIR / ".tools" / "llama-win" / "llama-server.exe"
    if sys.platform == "win32"
    else FINETUNE_DIR / ".tools" / "llama.cpp" / "build" / "bin" / "llama-server"
)
TIER1_MODEL = FINETUNE_DIR / "outputs" / "v51_qwen25_05b_fren" / "lutn-v51-fren-q5_0.gguf"
TIER2_MODEL_4B = LUTN_DIR / "demo" / "models" / "lutn-4b-q4_k_m.gguf"
TIER2_MODEL = TIER2_MODEL_4B if TIER2_MODEL_4B.exists() else (DEMO_DIR / "models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf")
GRAMMAR_FILE = FINETUNE_DIR / "lutn_v5.gbnf"
QUEUE_FILE = (
    (Path.home() / ".lutn" / "escalation_queue.jsonl")
    if sys.platform == "win32"
    else (DEMO_DIR / "runtime" / "escalation_queue.jsonl")
)
STATIC_DIR = DEMO_DIR / "static"

SYSTEM_PROMPT = V5_SYSTEM_PROMPT

STATE_SIM_PRESETS: dict[str, dict[str, Any]] = {
    "live": {},
    "sim_printing": {"online": True, "state": "printing", "filename": "benchy_v2.gcode", "homed_axes": "xyz", "position": [112.4, 95.2, 14.8, 0.0], "nozzle_temp": 205.1, "nozzle_target": 205.0, "bed_temp": 60.0, "bed_target": 60.0},
    "sim_paused": {"online": True, "state": "paused", "filename": "benchy_v2.gcode", "homed_axes": "xyz", "position": [15.0, 180.0, 29.8, 0.0], "nozzle_temp": 200.0, "nozzle_target": 200.0, "bed_temp": 60.0, "bed_target": 60.0},
    "sim_z10_homed": {"online": True, "state": "standby", "filename": "", "homed_axes": "xyz", "position": [100.0, 100.0, 10.0, 0.0], "nozzle_temp": 25.0, "nozzle_target": 0.0, "bed_temp": 24.0, "bed_target": 0.0},
}


class DemoState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.moonraker = MoonrakerClient("http://192.168.50.141:7125")
        self.grammar_text = GRAMMAR_FILE.read_text(encoding="utf-8") if GRAMMAR_FILE.exists() else ""
        self.dry_run: bool = True
        self.require_confirm: bool = True
        self.laptop_online: bool = False  # Toggle in UI to demo offline queue vs live Tier-2!
        self.sim_mode: str = "live"
        self.tier1_backend: str = "cb1" if self.check_cb1_health() else "local"  # "cb1" (192.168.50.141:8090) or "local" (127.0.0.1:8091)
        self.history: list[dict[str, str]] = []  # 2-turn sliding window
        self.tier1_proc: subprocess.Popen | None = None
        self.tier2_proc: subprocess.Popen | None = None
        self.exec_jobs: dict[str, dict[str, Any]] = {}
        QUEUE_FILE.parent.mkdir(parents=True, exist_ok=True)

    def start_servers(self) -> None:
        if LLAMA_SERVER_BIN.exists() and TIER1_MODEL.exists():
            self.tier1_proc = subprocess.Popen(
                [str(LLAMA_SERVER_BIN), "-m", str(TIER1_MODEL), "--host", "127.0.0.1", "--port", "8091", "-t", "6", "-c", "512", "-ngl", "0"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._wait_health("http://127.0.0.1:8091", timeout=25.0)

    def ensure_tier2(self) -> None:
        """Lazy-start Tier-2 4B server only when an escalation actually runs."""
        if self.tier2_proc is None and LLAMA_SERVER_BIN.exists() and TIER2_MODEL.exists():
            self.tier2_proc = subprocess.Popen(
                [str(LLAMA_SERVER_BIN), "-m", str(TIER2_MODEL), "--host", "127.0.0.1", "--port", "8092", "-t", "8", "-c", "3072", "-ngl", "0", "--no-webui"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._wait_health("http://127.0.0.1:8092", timeout=35.0)

    def stop_servers(self) -> None:
        for p in (self.tier1_proc, self.tier2_proc):
            if p is not None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()

    @staticmethod
    def _wait_health(url: str, timeout: float = 20.0) -> bool:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=1.0) as r:
                    if r.status == 200:
                        return True
            except Exception:
                time.sleep(0.25)
        return False

    def dispatch_gcode_async(self, gcode: str) -> dict[str, Any]:
        """Run Moonraker G-code in background thread so LLM decision card renders immediately."""
        if self.dry_run:
            return {"executed": False, "dry_run": True, "status": "dry_run", "gcode": gcode, "detail": "Dry-run: non envoyé à Klipper."}
        exec_id = uuid.uuid4().hex[:8]
        with self.lock:
            self.exec_jobs[exec_id] = {"id": exec_id, "status": "running", "gcode": gcode, "executed": False, "error": None}

        def _worker() -> None:
            res = self.moonraker.send_gcode(gcode, dry_run=False)
            with self.lock:
                self.exec_jobs[exec_id] = {
                    "id": exec_id,
                    "status": "error" if res.get("error") else "done",
                    "gcode": gcode,
                    "executed": bool(res.get("executed", False)),
                    "error": res.get("error"),
                }

        threading.Thread(target=_worker, daemon=True).start()
        return {"exec_id": exec_id, "status": "running", "executed": False, "dry_run": False, "gcode": gcode}

    def check_cb1_health(self) -> bool:
        try:
            with urllib.request.urlopen("http://192.168.50.141:8090/health", timeout=1.5) as r:
                return r.status == 200
        except Exception:
            return False

    def get_effective_status(self) -> dict[str, Any]:
        live = self.moonraker.get_status()
        if self.sim_mode == "live":
            return {**live, "sim_mode": "live"}
        override = STATE_SIM_PRESETS.get(self.sim_mode, {})
        merged = {**live, **override, "sim_mode": self.sim_mode}
        return merged

    def load_queue(self) -> list[dict[str, Any]]:
        if not QUEUE_FILE.exists():
            return []
        items = []
        for line in QUEUE_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
        return items

    def save_queue(self, items: list[dict[str, Any]]) -> None:
        QUEUE_FILE.write_text(
            "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + ("\n" if items else ""),
            encoding="utf-8",
        )

    def format_chatml(self, user_text: str) -> str:
        parts = [f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"]
        for m in self.history[-2:]:  # keep last 1 user+assistant pair (2-turn clarify)
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n")
        return "".join(parts)

    def call_tier1(self, user_text: str) -> tuple[dict[str, Any], dict[str, Any]]:
        url = "http://192.168.50.141:8090/completion" if self.tier1_backend == "cb1" else "http://127.0.0.1:8091/completion"
        prompt = self.format_chatml(user_text)
        payload = json.dumps({
            "prompt": prompt,
            "grammar": self.grammar_text,
            "temperature": 0.0,
            "n_predict": 64,
            "cache_prompt": True,
            "stop": ["<|im_end|>"],
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ms = round((time.perf_counter() - t0) * 1000, 1)
        raw_text = data.get("content", "").strip()
        raw_obj = json.loads(raw_text)
        timings = data.get("timings", {})
        meta = {
            "backend": self.tier1_backend,
            "latency_ms": ms,
            "tokens_cached": data.get("tokens_cached", 0),
            "prompt_n": timings.get("prompt_n", 0),
            "predicted_n": timings.get("predicted_n", 0),
            "raw_json": raw_obj,
        }
        return render_action(raw_obj), meta

    def call_tier2(self, job: dict[str, Any]) -> tuple[str, float]:
        self.ensure_tier2()
        snap = job.get("snapshot", {})
        st = snap.get("status", {})
        klippy = snap.get("klippy_log_tail", "")[-3000:]
        cfg = snap.get("printer_cfg", "")[-3000:]
        sys_msg = (
            "Tu es Lutin Expert (Tier-2 PC), assistant Klipper spécialisé pour l'imprimante 3D Friday. "
            "Analyse la demande et le snapshot Moonraker ci-dessous. En dépannage, pose des questions ciblées "
            "pour isoler la panne avant de conclure, ou donne un diagnostic précis et actionnable en français."
        )
        initial_ctx = (
            f"Demande utilisateur: {job['user_text']}\n\n"
            f"État Moonraker: {json.dumps(st, ensure_ascii=False)}\n"
            + (f"\nExtrait klippy.log:\n```\n{klippy}\n```\n" if klippy else "")
            + (f"\nExtrait printer.cfg:\n```\n{cfg}\n```\n" if cfg else "")
        )
        msgs = job.get("messages") or [{"role": "user", "content": initial_ctx}]
        parts = [f"<|im_start|>system\n{sys_msg}<|im_end|>\n"]
        for idx_m, m in enumerate(msgs):
            content = initial_ctx if idx_m == 0 and m["role"] == "user" else m["content"]
            parts.append(f"<|im_start|>{m['role']}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        prompt = "".join(parts)
        payload = json.dumps({
            "prompt": prompt,
            "temperature": 0.2,
            "repeat_penalty": 1.12,
            "n_predict": 450,
            "cache_prompt": True,
            "stop": ["<|im_end|>"],
        }).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:8092/completion", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return data.get("content", "").strip(), ms

    def handle_chat(self, user_text: str) -> dict[str, Any]:
        t_start = time.perf_counter()
        status = self.get_effective_status()

        # 1. Pre-LLM Emergency Stop (< 5 ms)
        t_estop0 = time.perf_counter()
        is_estop, estop_reason = check_emergency_stop(user_text)
        estop_ms = round((time.perf_counter() - t_estop0) * 1000, 2)
        if is_estop:
            with self.lock:
                self.history.clear()
            exec_res = self.moonraker.emergency_stop(dry_run=self.dry_run)
            return {
                "reply": "ARRÊT D'URGENCE déclenché (bypass LLM).",
                "intent": "emergency_stop",
                "gcode": "M112 (/printer/emergency_stop)",
                "executed": exec_res.get("executed", False),
                "dry_run": self.dry_run,
                "requires_confirm": False,
                "trace": {
                    "stage": "pre_llm_estop",
                    "estop_check_ms": estop_ms,
                    "estop_reason": estop_reason,
                    "total_ms": round((time.perf_counter() - t_start) * 1000, 2),
                    "exec": exec_res,
                },
            }

        # 2. Tier-1 Edge SLM
        parsed, slm_meta = self.call_tier1(user_text)
        intent = parsed["intent"]
        reply = parsed["reply"]
        gcode = parsed.get("gcode")
        contexts = parsed.get("context", [])

        trace: dict[str, Any] = {
            "stage": "tier1_edge_slm",
            "estop_check_ms": estop_ms,
            "slm": slm_meta,
            "printer_state": status.get("state"),
        }

        # 3. Handle by intent (keep history ONLY for 2-turn clarify follow-ups)
        if intent == "gcode" and gcode:
            guard = validate_execution(gcode, user_text, status)
            trace["guard"] = {"verdict": guard.verdict, "allowed": guard.allowed, "reason": guard.reason, "checks": guard.checks}
            if guard.verdict == "clarify_intercept":
                clarify_reply = guard.reply_override or "Peux-tu préciser ?"
                with self.lock:
                    self.history = [
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": json.dumps({"a": "clarify", "id": "which_temp"}, ensure_ascii=False, separators=(",", ":"))},
                    ]
                return {"reply": clarify_reply, "intent": "clarify", "gcode": None, "executed": False, "requires_confirm": False, "trace": trace}

            with self.lock:
                self.history.clear()
            if guard.verdict == "status_intercept":
                reply = self.moonraker.format_status_reply(status)
                return {"reply": reply, "intent": "status", "gcode": None, "executed": False, "requires_confirm": False, "trace": trace}
            if not guard.allowed:
                return {"reply": f"Bloqué par sécurité : {guard.reason}", "intent": "blocked", "gcode": gcode, "executed": False, "requires_confirm": False, "trace": trace}

            # Allowed: require confirmation in live mode when require_confirm is enabled
            if self.require_confirm and guard.requires_confirm and not self.dry_run:
                return {"reply": f"{reply} (Confirmation requise avant envoi)", "intent": "gcode", "gcode": gcode, "executed": False, "dry_run": self.dry_run, "requires_confirm": True, "trace": trace}

            exec_res = self.dispatch_gcode_async(gcode)
            trace["exec"] = exec_res
            return {"reply": reply, "intent": "gcode", "gcode": gcode, "executed": exec_res.get("executed", False), "dry_run": self.dry_run, "requires_confirm": False, "exec_id": exec_res.get("exec_id"), "exec_status": exec_res.get("status"), "trace": trace}

        if intent == "clarify":
            with self.lock:
                self.history = [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": json.dumps(slm_meta["raw_json"], ensure_ascii=False, separators=(",", ":"))},
                ]
            return {"reply": reply, "intent": intent, "gcode": None, "executed": False, "requires_confirm": False, "trace": trace}

        with self.lock:
            self.history.clear()

        if intent == "escalate":
            snap = self.moonraker.capture_escalation_snapshot(contexts or ["status"])
            job = {
                "id": uuid.uuid4().hex[:8],
                "created_at": time.strftime("%H:%M:%S"),
                "user_text": user_text,
                "contexts": contexts,
                "snapshot": snap,
                "status": "queued",
                "messages": [{"role": "user", "content": user_text}],
                "tier2_reply": None,
                "tier2_ms": None,
            }
            if self.laptop_online:
                t2_reply, t2_ms = self.call_tier2(job)
                job["status"] = "done"
                job["messages"].append({"role": "assistant", "content": t2_reply})
                job["tier2_reply"] = t2_reply
                job["tier2_ms"] = t2_ms
                reply = t2_reply
            with self.lock:
                q = self.load_queue()
                q.append(job)
                self.save_queue(q)
            trace["escalation_job"] = {"id": job["id"], "status": job["status"], "contexts": contexts}
            return {"reply": reply, "intent": "escalate", "gcode": None, "executed": False, "requires_confirm": False, "trace": trace}

        if (parsed.get("live_status") or (intent == "answer" and "klipperscreen" in reply.lower())) and status.get("online"):
            reply = self.moonraker.format_status_reply(status)

        return {"reply": reply, "intent": intent, "gcode": None, "executed": False, "requires_confirm": False, "trace": trace}

    def run_pending_escalations(self) -> list[dict[str, Any]]:
        with self.lock:
            q = self.load_queue()
        updated = []
        for job in q:
            if job.get("status") == "queued":
                if not job.get("messages"):
                    job["messages"] = [{"role": "user", "content": job["user_text"]}]
                t2_reply, t2_ms = self.call_tier2(job)
                job["status"] = "done"
                job["messages"].append({"role": "assistant", "content": t2_reply})
                job["tier2_reply"] = t2_reply
                job["tier2_ms"] = t2_ms
            updated.append(job)
        with self.lock:
            self.save_queue(updated)
        return updated

    def reply_escalation(self, job_id: str, user_reply: str) -> list[dict[str, Any]]:
        with self.lock:
            q = self.load_queue()
        updated = []
        for job in q:
            if job.get("id") == job_id:
                msgs = job.get("messages") or [{"role": "user", "content": job["user_text"]}]
                if job.get("tier2_reply") and len(msgs) == 1:
                    msgs.append({"role": "assistant", "content": job["tier2_reply"]})
                msgs.append({"role": "user", "content": user_reply})
                job["messages"] = msgs
                t2_reply, t2_ms = self.call_tier2(job)
                job["status"] = "done"
                job["messages"].append({"role": "assistant", "content": t2_reply})
                job["tier2_reply"] = t2_reply
                job["tier2_ms"] = t2_ms
            updated.append(job)
        with self.lock:
            self.save_queue(updated)
        return updated


STATE = DemoState()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send_json(self, obj: Any, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        ln = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(ln) if ln > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path == "/api/state":
            return self._send_json({
                "printer": STATE.get_effective_status(),
                "cb1_tier1_online": STATE.check_cb1_health(),
                "settings": {
                    "dry_run": STATE.dry_run,
                    "require_confirm": STATE.require_confirm,
                    "laptop_online": STATE.laptop_online,
                    "sim_mode": STATE.sim_mode,
                    "tier1_backend": STATE.tier1_backend,
                },
                "queue": STATE.load_queue(),
            })
        if self.path.startswith("/api/exec/"):
            exec_id = self.path.rsplit("/", 1)[-1]
            with STATE.lock:
                job = STATE.exec_jobs.get(exec_id, {"id": exec_id, "status": "unknown"})
            return self._send_json(job)
        if self.path == "/" or self.path == "/index.html":
            fp = STATIC_DIR / "index.html"
            data = fp.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        try:
            body = self._read_json()
            if self.path == "/api/chat":
                return self._send_json(STATE.handle_chat(body.get("text", "")))
            if self.path == "/api/confirm":
                gcode = body.get("gcode", "")
                res = STATE.dispatch_gcode_async(gcode)
                return self._send_json({"ok": True, "exec": res})
            if self.path == "/api/settings":
                if "dry_run" in body:
                    STATE.dry_run = bool(body["dry_run"])
                if "require_confirm" in body:
                    STATE.require_confirm = bool(body["require_confirm"])
                if "laptop_online" in body:
                    STATE.laptop_online = bool(body["laptop_online"])
                if "sim_mode" in body and body["sim_mode"] in STATE_SIM_PRESETS:
                    STATE.sim_mode = body["sim_mode"]
                if "tier1_backend" in body and body["tier1_backend"] in ("local", "cb1"):
                    STATE.tier1_backend = body["tier1_backend"]
                return self._send_json({"ok": True})
            if self.path == "/api/reset_chat":
                with STATE.lock:
                    STATE.history.clear()
                return self._send_json({"ok": True})
            if self.path == "/api/queue/run":
                q = STATE.run_pending_escalations()
                return self._send_json({"ok": True, "queue": q})
            if self.path == "/api/queue/reply":
                q = STATE.reply_escalation(body.get("id", ""), body.get("text", ""))
                return self._send_json({"ok": True, "queue": q})
            if self.path == "/api/queue/clear":
                with STATE.lock:
                    STATE.save_queue([])
                return self._send_json({"ok": True, "queue": []})
            self.send_error(404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, code=500)


def main() -> None:
    print("Starting Tier-1 (8091) and Tier-2 (8092) llama-server instances...")
    STATE.start_servers()
    srv = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("LUTN Two-Tier Demo Studio listening at http://127.0.0.1:8765")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STATE.stop_servers()


if __name__ == "__main__":
    main()
