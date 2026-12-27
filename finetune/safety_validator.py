#!/usr/bin/env python3
"""Deterministic Klipper/Moonraker G-code safety validator for Friday."""

from __future__ import annotations

import re

NOZZLE_MAX_C = 270
BED_MAX_C = 100
MAX_MOVE_MM = 250.0

ALLOWED_COMMANDS = {
    "G0", "G1", "G28", "G90", "G91", "G92",
    "M82", "M83", "M84", "M104", "M106", "M107", "M109",
    "M112", "M114", "M115", "M140", "M190", "M400", "M6",
    "PAUSE", "RESUME", "CANCEL_PRINT", "START_PRINT", "END_PRINT",
    "Z_TILT_ADJUST", "BED_MESH_CALIBRATE", "SKEW_PROFILE",
    "PID_BED", "PID_EXTRUDER", "FIRMWARE_RESTART",
}

PRINTING_ALLOWED_COMMANDS = {
    "PAUSE", "CANCEL_PRINT", "M112", "M114", "M115",
    "M106", "M107", "M104", "M140",
}


def validate_gcode(gcode: str, printer_state: str = "standby") -> tuple[bool, str]:
    """Validate G-code/macro lines against Friday's physical and state limits."""
    lines = [ln.strip() for ln in gcode.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    if not lines:
        return False, "Empty G-code"

    is_printing = printer_state.lower() == "printing"

    for line in lines:
        head = line.split()[0].upper()
        if head not in ALLOWED_COMMANDS:
            return False, f"Command not whitelisted: {head}"
        if is_printing and head not in PRINTING_ALLOWED_COMMANDS:
            return False, f"Blocked while printing: {head}"

        if head in {"M104", "M109"}:
            m = re.search(r"\bS(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if not m:
                return False, f"Missing S parameter in {head}"
            temp = float(m.group(1))
            if temp < 0 or temp > NOZZLE_MAX_C:
                return False, f"Nozzle temp {temp}°C outside [0, {NOZZLE_MAX_C}]"

        if head in {"M140", "M190"}:
            m = re.search(r"\bS(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if not m:
                return False, f"Missing S parameter in {head}"
            temp = float(m.group(1))
            if temp < 0 or temp > BED_MAX_C:
                return False, f"Bed temp {temp}°C outside [0, {BED_MAX_C}]"

        if head == "PID_EXTRUDER":
            m = re.search(r"TEMPERATURE=(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if m and not (0 <= float(m.group(1)) <= NOZZLE_MAX_C):
                return False, f"PID extruder temp {m.group(1)}°C outside [0, {NOZZLE_MAX_C}]"

        if head == "PID_BED":
            m = re.search(r"TEMPERATURE=(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if m and not (0 <= float(m.group(1)) <= BED_MAX_C):
                return False, f"PID bed temp {m.group(1)}°C outside [0, {BED_MAX_C}]"

        if head == "M106":
            m = re.search(r"\bS(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if m and not (0 <= float(m.group(1)) <= 255):
                return False, f"Fan PWM S{m.group(1)} outside [0, 255]"

        if head in {"G0", "G1"}:
            for axis, val in re.findall(r"\b([XYZ])(-?\d+(?:\.\d+)?)", line, re.IGNORECASE):
                dist = float(val)
                if abs(dist) > MAX_MOVE_MM:
                    return False, f"Axis {axis.upper()} move {dist} mm exceeds ±{MAX_MOVE_MM} mm"

    return True, "OK"


if __name__ == "__main__":
    cases = [
        ("M104 S210", "standby", True),
        ("M140 S60", "standby", True),
        ("G91\nG0 Z10 F600\nG90", "standby", True),
        ("G28", "printing", False),
        ("PAUSE", "printing", True),
        ("M104 S320", "standby", False),
        ("M140 S130", "standby", False),
        ("M104 S400", "standby", False),
        ("M140 S115", "standby", False),
        ("G91\nG0 Z450 F600\nG90", "standby", False),
        ("M104 S-15", "standby", False),
        ("M999", "standby", False),
    ]
    for gcode, state, exp in cases:
        ok, reason = validate_gcode(gcode, state)
        assert ok == exp, f"Failed {gcode!r} ({state}): got {(ok, reason)}, expected {exp}"
        print(f"PASS [{state:8s}] {gcode.replace(chr(10), ' ; '):28s} -> {ok} ({reason})")
    print("All 12 safety_validator checks passed!")
