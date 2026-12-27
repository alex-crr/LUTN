#!/usr/bin/env python3
"""Moonraker HTTP client for Friday (192.168.50.141:7125)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_MOONRAKER_URL = "http://192.168.50.141:7125"


class MoonrakerClient:
    def __init__(self, base_url: str = DEFAULT_MOONRAKER_URL, timeout: float = 2.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get_status(self) -> dict[str, Any]:
        url = f"{self.base_url}/printer/objects/query?print_stats&extruder&heater_bed&toolhead&fan"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            st = data.get("result", {}).get("status", {})
            ps = st.get("print_stats", {})
            ext = st.get("extruder", {})
            bed = st.get("heater_bed", {})
            th = st.get("toolhead", {})
            fan = st.get("fan", {})
            return {
                "online": True,
                "state": ps.get("state", "unknown"),
                "filename": ps.get("filename", ""),
                "nozzle_temp": round(float(ext.get("temperature", 0.0)), 1),
                "nozzle_target": round(float(ext.get("target", 0.0)), 1),
                "bed_temp": round(float(bed.get("temperature", 0.0)), 1),
                "bed_target": round(float(bed.get("target", 0.0)), 1),
                "fan_speed": round(float(fan.get("speed", 0.0)) * 100),
                "homed_axes": th.get("homed_axes", ""),
                "position": th.get("position", [0.0, 0.0, 0.0, 0.0]),
                "axis_minimum": th.get("axis_minimum", [-100.0, -50.0, -6.0, 0.0]),
                "axis_maximum": th.get("axis_maximum", [220.0, 220.0, 250.0, 0.0]),
            }
        except Exception as exc:
            return {
                "online": False,
                "error": str(exc),
                "state": "offline",
                "nozzle_temp": 0.0,
                "nozzle_target": 0.0,
                "bed_temp": 0.0,
                "bed_target": 0.0,
                "fan_speed": 0,
                "homed_axes": "",
                "position": [0.0, 0.0, 0.0, 0.0],
                "axis_minimum": [-100.0, -50.0, 0.0, 0.0],
                "axis_maximum": [220.0, 220.0, 250.0, 0.0],
            }

    def format_status_reply(self, status: dict[str, Any]) -> str:
        if not status.get("online"):
            return "Friday hors ligne sur Moonraker."
        p = status.get("position", [0, 0, 0])
        return (
            f"État: {status['state']} | Buse: {status['nozzle_temp']}/{status['nozzle_target']}°C | "
            f"Lit: {status['bed_temp']}/{status['bed_target']}°C | "
            f"Pos: X{p[0]:.1f} Y{p[1]:.1f} Z{p[2]:.1f} (home='{status.get('homed_axes') or 'aucun'}')"
        )

    def _fetch_tail(self, path: str, max_bytes: int = 6144) -> str:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, headers={"Range": f"bytes=-{max_bytes}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return raw[-max_bytes:]
        except Exception as exc:
            return f"[unavailable: {exc}]"

    def capture_escalation_snapshot(self, contexts: list[str]) -> dict[str, Any]:
        snap: dict[str, Any] = {"status": self.get_status()}
        if "klippy_log" in contexts:
            snap["klippy_log_tail"] = self._fetch_tail("/server/files/logs/klippy.log", max_bytes=6144)
        if "printer_cfg" in contexts:
            snap["printer_cfg"] = self._fetch_tail("/server/files/config/printer.cfg", max_bytes=8192)
        return snap

    def _extract_error(self, exc: Exception) -> str:
        if isinstance(exc, urllib.error.HTTPError):
            try:
                body = exc.read().decode("utf-8", errors="replace")
                data = json.loads(body)
                msg = data.get("error", {}).get("message")
                if msg:
                    return str(msg)
                return body or f"HTTP {exc.code}"
            except Exception:
                return f"HTTP {exc.code}: {exc.reason}"
        return str(exc)

    def send_gcode(self, gcode: str, dry_run: bool = True) -> dict[str, Any]:
        if dry_run:
            return {"executed": False, "dry_run": True, "gcode": gcode, "detail": "Dry-run: non envoyé à Klipper."}
        q = urllib.parse.urlencode({"script": gcode})
        req = urllib.request.Request(f"{self.base_url}/printer/gcode/script?{q}", method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                return {"executed": True, "dry_run": False, "gcode": gcode, "response": json.loads(resp.read().decode("utf-8"))}
        except Exception as exc:
            return {"executed": False, "dry_run": False, "gcode": gcode, "error": self._extract_error(exc)}

    def emergency_stop(self, dry_run: bool = True) -> dict[str, Any]:
        if dry_run:
            return {"executed": False, "dry_run": True, "endpoint": "/printer/emergency_stop", "detail": "Dry-run: arrêt d'urgence simulé."}
        req = urllib.request.Request(f"{self.base_url}/printer/emergency_stop", method="POST")
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return {"executed": True, "dry_run": False, "response": json.loads(resp.read().decode("utf-8"))}
        except Exception as exc:
            return {"executed": False, "dry_run": False, "endpoint": "/printer/emergency_stop", "error": self._extract_error(exc)}
