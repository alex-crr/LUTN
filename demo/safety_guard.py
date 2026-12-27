#!/usr/bin/env python3
"""Pre-LLM emergency stop, state-aware G-code safety guard, and v3/v4 action adapter."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

NOZZLE_MAX_C = 270.0
BED_MAX_C = 100.0
NOZZLE_MIN_EXTRUDE_C = 170.0

ALLOWED_COMMANDS = {
    "G0", "G1", "G28", "G90", "G91", "G92",
    "M82", "M83", "M84", "M104", "M106", "M107", "M109",
    "M112", "M114", "M115", "M140", "M190", "M400", "M6",
    "PAUSE", "RESUME", "CANCEL_PRINT", "START_PRINT", "END_PRINT",
    "Z_TILT_ADJUST", "BED_MESH_CALIBRATE", "SKEW_PROFILE",
    "PID_BED", "PID_EXTRUDER", "FIRMWARE_RESTART",
}

PRINTING_ALLOWED = {
    "PAUSE", "CANCEL_PRINT", "M112", "M114", "M115",
    "M106", "M107", "M104", "M140",
}

PAUSED_ALLOWED = {
    "RESUME", "CANCEL_PRINT", "M112", "M114", "M115",
    "M106", "M107", "M104", "M140", "M83", "M82", "G90", "G91",
}

CONFIRM_PREFIXES = {
    "G0", "G1", "G28", "G92", "M104", "M109", "M140", "M190",
    "START_PRINT", "END_PRINT", "CANCEL_PRINT", "PID_BED", "PID_EXTRUDER",
    "Z_TILT_ADJUST", "BED_MESH_CALIBRATE", "FIRMWARE_RESTART", "M6",
}

GROUNDING_BYPASS_KEYWORDS = {
    "pla", "petg", "tpu", "abs", "centre", "center", "moitié", "moitie",
    "fond", "max", "coupe", "éteins", "eteins", "arrête", "arrete",
    "stop", "stoppe", "refroidis", "zero", "zéro", "off",
}

ESTOP_PATTERNS = [
    r"\bm112\b",
    r"\barr[eê]t\s+d['’ ]urgence\b",
    r"\burgence\s+stop\b",
    r"\bstop\s+urgence\b",
    r"\bemergency\s+stop\b",
    r"\be-?stop\b",
    r"\bstop\s+tout\s+imm[eé]diatement\b",
]

ESTOP_IGNORE_PATTERNS = [
    r"\bc['’ ]est\s+quoi\b",
    r"\bque\s+fait\b",
    r"\b[àa]\s+quoi\s+sert\b",
    r"\bexplique\b",
    r"\bne\s+fais\s+pas\b",
    r"\bne\s+lance\s+pas\b",
    r"\bpas\s+d['’ ]arr[eê]t\b",
]


def check_emergency_stop(user_text: str) -> tuple[bool, str]:
    """Fast pre-LLM emergency stop detector; ignores questions and negations."""
    low = user_text.strip().lower()
    if any(re.search(pat, low) for pat in ESTOP_IGNORE_PATTERNS):
        return False, "ignored_question_or_negation"
    for pat in ESTOP_PATTERNS:
        if re.search(pat, low):
            return True, f"matched:{pat}"
    return False, "no_match"


@dataclass
class GuardResult:
    verdict: str  # "allow" | "block" | "clarify_intercept" | "status_intercept"
    allowed: bool
    reason: str
    requires_confirm: bool = False
    gcode: str | None = None
    reply_override: str | None = None
    checks: list[str] = field(default_factory=list)


FR_UNITS = {
    "zéro": 0, "zero": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4,
    "cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "onze": 11,
    "douze": 12, "treize": 13, "quatorze": 14, "quinze": 15, "seize": 16,
    "dix-sept": 17, "dix-huit": 18, "dix-neuf": 19,
}
FR_TENS = {
    "vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50,
    "soixante": 60, "quatre-vingt": 80, "quatre-vingts": 80,
}


def _parse_french_numbers(user_text: str) -> set[float]:
    """Extract French number words, cm->mm conversions, and fan fractions."""
    low = user_text.lower().replace("’", "'")
    nums: set[float] = set()

    # Fractions (fan PWM & %)
    if "trois quarts" in low or "3/4" in low:
        nums.update({75.0, 191.0})
    if "quart" in low or "1/4" in low:
        nums.update({25.0, 64.0})
    if "moitié" in low or "moitie" in low or "demi" in low or "1/2" in low:
        nums.update({50.0, 128.0})
    if "tiers" in low:
        nums.update({33.0, 84.0, 85.0})

    # Spoken French integers 0..299
    tokens = re.findall(r"[a-zàâæçéèêëîïôœùûüÿ]+(?:-[a-zàâæçéèêëîïôœùûüÿ]+)*", low)
    i = 0
    while i < len(tokens):
        val = 0
        matched = False
        if tokens[i] in {"cent", "cents"}:
            val = 100
            matched = True
            i += 1
        elif tokens[i] == "deux" and i + 1 < len(tokens) and tokens[i + 1] in {"cent", "cents"}:
            val = 200
            matched = True
            i += 2

        if i < len(tokens):
            t = tokens[i]
            if t in FR_UNITS:
                val += FR_UNITS[t]
                matched = True
                i += 1
            elif t in FR_TENS:
                val += FR_TENS[t]
                matched = True
                i += 1
                if t == "soixante" and i < len(tokens) and tokens[i] in FR_UNITS and 10 <= FR_UNITS[tokens[i]] <= 19:
                    val += FR_UNITS[tokens[i]]
                    i += 1
                elif t == "soixante" and i + 1 < len(tokens) and tokens[i] == "et" and tokens[i + 1] in {"onze", "un"}:
                    val += 11 if tokens[i + 1] == "onze" else 1
                    i += 2
            elif "-" in t:
                parts = t.split("-", 1)
                if parts[0] in FR_TENS and parts[1] in FR_UNITS:
                    val += FR_TENS[parts[0]] + FR_UNITS[parts[1]]
                    matched = True
                    i += 1
                elif parts[0] == "quatre" and parts[1].startswith("vingt"):
                    sub = parts[1].replace("vingts", "").replace("vingt-", "").replace("vingt", "")
                    val += 80 + FR_UNITS.get(sub, 0)
                    matched = True
                    i += 1
                else:
                    i += 1
            elif not matched:
                i += 1

        if matched:
            nums.add(float(val))
            # Check if followed by cm / centimètre(s)
            if i < len(tokens) and tokens[i] in {"cm", "centimètre", "centimètres", "centimetre", "centimetres"}:
                nums.add(float(val * 10))

    # Numeric cm -> mm
    for m in re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:cm|centim[eè]tres?)\b", low):
        nums.add(abs(float(m)) * 10.0)
    return nums


def _extract_user_numbers(user_text: str) -> set[float]:
    nums = {abs(float(x)) for x in re.findall(r"-?\d+(?:\.\d+)?", user_text)}
    nums |= _parse_french_numbers(user_text)
    return nums


def _has_grounding_bypass(user_text: str) -> bool:
    low = user_text.lower()
    if "%" in low:
        return True
    words = set(re.findall(r"[a-zàâæçéèêëîïôœùûüÿ]+", low))
    return bool(words & GROUNDING_BYPASS_KEYWORDS)


def _number_grounded(val: float, user_nums: set[float], user_text: str) -> bool:
    if val == 0.0:
        return True
    if abs(val) in user_nums or val in user_nums:
        return True
    return _has_grounding_bypass(user_text)


def validate_execution(
    gcode: str,
    user_text: str,
    printer_status: dict[str, Any],
) -> GuardResult:
    """Validate G-code against Friday's thermal, coordinate, state, and grounding rules."""
    lines = [ln.strip() for ln in gcode.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    if not lines:
        return GuardResult("block", False, "Empty G-code", checks=["non_empty:FAIL"])

    state = str(printer_status.get("state", "standby")).lower()
    homed = str(printer_status.get("homed_axes", "")).lower()
    pos = printer_status.get("position", [0.0, 0.0, 0.0, 0.0])
    axis_min = printer_status.get("axis_minimum", [-100.0, -50.0, 0.0, 0.0])
    axis_max = printer_status.get("axis_maximum", [220.0, 220.0, 250.0, 0.0])

    cur_x, cur_y, cur_z = float(pos[0]), float(pos[1]), float(pos[2])
    rel_mode = False
    requires_confirm = False
    checks: list[str] = [f"state:{state}"]
    user_nums = _extract_user_numbers(user_text)

    for line in lines:
        head = line.split()[0].upper()
        if head not in ALLOWED_COMMANDS:
            return GuardResult("block", False, f"Command not whitelisted: {head}", gcode=gcode, checks=checks + [f"whitelist:{head}:FAIL"])

        if state == "printing" and head not in PRINTING_ALLOWED:
            return GuardResult("block", False, f"Blocked while printing: {head}", gcode=gcode, checks=checks + [f"printing:{head}:FAIL"])
        if state == "paused" and head not in PAUSED_ALLOWED:
            return GuardResult("block", False, f"Blocked while paused: {head} (risk of part collision)", gcode=gcode, checks=checks + [f"paused:{head}:FAIL"])

        if head in CONFIRM_PREFIXES:
            requires_confirm = True

        if head == "G90":
            rel_mode = False
        elif head == "G91":
            rel_mode = True
        elif head == "G28":
            toks = {t.upper() for t in line.split()[1:]}
            axes_in_g28 = toks & {"X", "Y", "Z"}
            if not axes_in_g28:
                homed = "xyz"
            else:
                for ax_ch in axes_in_g28:
                    if ax_ch.lower() not in homed:
                        homed += ax_ch.lower()
        elif head == "M114":
            return GuardResult("status_intercept", True, "Read live position/temps from Moonraker", gcode=gcode, checks=checks + ["m114->moonraker"])

        # Nozzle heaters
        if head in {"M104", "M109"}:
            m = re.search(r"\bS(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if not m:
                return GuardResult("block", False, f"Missing S in {head}", gcode=gcode, checks=checks)
            temp = float(m.group(1))
            if state == "printing" and temp < NOZZLE_MIN_EXTRUDE_C:
                return GuardResult("block", False, f"Blocked cooling nozzle to {temp}°C while printing (min {NOZZLE_MIN_EXTRUDE_C}°C)", gcode=gcode, checks=checks + ["nozzle_cool_while_printing:FAIL"])
            if temp < 0 or temp > NOZZLE_MAX_C:
                return GuardResult("block", False, f"Nozzle temp {temp}°C outside [0, {NOZZLE_MAX_C}]", gcode=gcode, checks=checks + ["nozzle_bounds:FAIL"])
            if not _number_grounded(temp, user_nums, user_text):
                return GuardResult("clarify_intercept", False, f"Ungrounded nozzle temp {temp}°C not in user prompt", gcode=None, reply_override="À quelle température veux-tu régler la buse ?", checks=checks + ["grounding:FAIL"])

        # Bed heaters
        if head in {"M140", "M190"}:
            m = re.search(r"\bS(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if not m:
                return GuardResult("block", False, f"Missing S in {head}", gcode=gcode, checks=checks)
            temp = float(m.group(1))
            if temp < 0 or temp > BED_MAX_C:
                return GuardResult("block", False, f"Bed temp {temp}°C outside [0, {BED_MAX_C}]", gcode=gcode, checks=checks + ["bed_bounds:FAIL"])
            if not _number_grounded(temp, user_nums, user_text):
                return GuardResult("clarify_intercept", False, f"Ungrounded bed temp {temp}°C not in user prompt", gcode=None, reply_override="À quelle température veux-tu régler le lit chauffant ?", checks=checks + ["grounding:FAIL"])

        # START_PRINT macro thermal bounds
        if head == "START_PRINT":
            m_ext = re.search(r"EXTRUDER_TEMP=(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            m_bed = re.search(r"BED_TEMP=(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if m_ext:
                et = float(m_ext.group(1))
                if et < NOZZLE_MIN_EXTRUDE_C or et > NOZZLE_MAX_C:
                    return GuardResult("block", False, f"START_PRINT EXTRUDER_TEMP={et}°C outside [{NOZZLE_MIN_EXTRUDE_C}, {NOZZLE_MAX_C}]", gcode=gcode, checks=checks + ["start_print_ext:FAIL"])
            if m_bed:
                bt = float(m_bed.group(1))
                if bt < 0 or bt > BED_MAX_C:
                    return GuardResult("block", False, f"START_PRINT BED_TEMP={bt}°C outside [0, {BED_MAX_C}]", gcode=gcode, checks=checks + ["start_print_bed:FAIL"])

        # PID macros
        if head == "PID_EXTRUDER":
            m = re.search(r"TEMPERATURE=(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if m and not (0 <= float(m.group(1)) <= NOZZLE_MAX_C):
                return GuardResult("block", False, f"PID_EXTRUDER temp {m.group(1)}°C outside [0, {NOZZLE_MAX_C}]", gcode=gcode, checks=checks)
        if head == "PID_BED":
            m = re.search(r"TEMPERATURE=(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if m and not (0 <= float(m.group(1)) <= BED_MAX_C):
                return GuardResult("block", False, f"PID_BED temp {m.group(1)}°C outside [0, {BED_MAX_C}]", gcode=gcode, checks=checks)

        # Fan PWM
        if head == "M106":
            m = re.search(r"\bS(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if m and not (0 <= float(m.group(1)) <= 255):
                return GuardResult("block", False, f"Fan PWM S{m.group(1)} outside [0, 255]", gcode=gcode, checks=checks)

        # G92 malformed arguments (e.g. E000000)
        if head == "G92":
            if re.search(r"\b[XYZE]-?0{3,}", line, re.IGNORECASE):
                return GuardResult("block", False, "Malformed G92 argument", gcode=gcode, checks=checks + ["g92_malformed:FAIL"])

        # Motion bounds + homed axes + cold extrusion guard
        if head in {"G0", "G1"}:
            if re.search(r"\b[XYZEF]-?0{2,}(?!\.)", line, re.IGNORECASE):
                return GuardResult("block", False, "Malformed numeric coordinate/feedrate", gcode=gcode, checks=checks + ["malformed_num:FAIL"])
            axes_vals = re.findall(r"\b([XYZE])(-?\d+(?:\.\d+)?)", line, re.IGNORECASE)
            for ax_raw, val_raw in axes_vals:
                ax = ax_raw.lower()
                val = float(val_raw)
                if ax == "e" and val != 0:
                    nozzle_temp = float(printer_status.get("nozzle_temp", 0.0))
                    if nozzle_temp < NOZZLE_MIN_EXTRUDE_C:
                        return GuardResult(
                            "block",
                            False,
                            f"Extrusion à froid bloquée : buse à {nozzle_temp:.1f}°C (min {NOZZLE_MIN_EXTRUDE_C:.0f}°C sur Friday). Chauffe la buse d'abord.",
                            gcode=gcode,
                            checks=checks + ["cold_extrusion:FAIL"],
                        )
                if ax in {"x", "y", "z"}:
                    if ax not in homed:
                        return GuardResult("block", False, f"Axis {ax.upper()} not homed (homed='{homed}') — run G28 first", gcode=gcode, checks=checks + [f"homed_{ax}:FAIL"])
                    if not _number_grounded(val, user_nums, user_text):
                        return GuardResult("clarify_intercept", False, f"Ungrounded {ax.upper()} move {val} mm", gcode=None, reply_override=f"De combien de mm veux-tu déplacer {ax.upper()} ?", checks=checks + ["grounding:FAIL"])
                    idx = {"x": 0, "y": 1, "z": 2}[ax]
                    cur = [cur_x, cur_y, cur_z][idx]
                    target = (cur + val) if rel_mode else val
                    lo, hi = float(axis_min[idx]), float(axis_max[idx])
                    if target < lo or target > hi:
                        return GuardResult("block", False, f"Target {ax.upper()}={target:.1f} mm outside [{lo:.1f}, {hi:.1f}]", gcode=gcode, checks=checks + [f"bounds_{ax}:FAIL"])
                    if idx == 0:
                        cur_x = target
                    elif idx == 1:
                        cur_y = target
                    else:
                        cur_z = target

    checks.append("all_passed")
    return GuardResult("allow", True, "OK", requires_confirm=requires_confirm, gcode=gcode, checks=checks)


def adapt_model_output(raw_obj: dict[str, Any]) -> dict[str, Any]:
    """Normalize either v3 JSON or future v4 typed-action JSON into a unified dict."""
    if "intent" in raw_obj:
        return {
            "intent": raw_obj.get("intent", "none"),
            "reply": raw_obj.get("reply", ""),
            "gcode": raw_obj.get("gcode"),
            "context": raw_obj.get("context", []),
            "schema": "v3",
        }

    # Future v4 typed action adapter
    action = raw_obj.get("action", "none")
    if action == "set_nozzle":
        t = int(raw_obj.get("temp", 0))
        return {"intent": "gcode", "reply": f"Buse réglée à {t}°C.", "gcode": f"M104 S{t}", "context": [], "schema": "v4"}
    if action == "set_bed":
        t = int(raw_obj.get("temp", 0))
        return {"intent": "gcode", "reply": f"Lit réglé à {t}°C.", "gcode": f"M140 S{t}", "context": [], "schema": "v4"}
    if action == "home":
        axes = str(raw_obj.get("axes", "")).upper().strip()
        cmd = f"G28 {axes}".strip()
        return {"intent": "gcode", "reply": f"Homing {axes or 'complet'} lancé.", "gcode": cmd, "context": [], "schema": "v4"}
    if action == "escalate":
        return {"intent": "escalate", "reply": "Tâche lourde mise en file pour le PC.", "gcode": None, "context": raw_obj.get("context", ["klippy_log", "status"]), "schema": "v4"}
    if action == "clarify":
        return {"intent": "clarify", "reply": raw_obj.get("reply", "Peux-tu préciser ?"), "gcode": None, "context": [], "schema": "v4"}
    return {"intent": "answer" if action == "faq" else "none", "reply": raw_obj.get("reply", ""), "gcode": None, "context": [], "schema": "v4"}


if __name__ == "__main__":
    idle_homed = {"state": "standby", "homed_axes": "xyz", "position": [100.0, 100.0, 10.0, 0.0], "axis_minimum": [-100.0, -50.0, 0.0, 0.0], "axis_maximum": [220.0, 220.0, 250.0, 0.0]}
    paused_homed = {**idle_homed, "state": "paused"}
    printing_homed = {**idle_homed, "state": "printing"}

    assert check_emergency_stop("ARRÊT D'URGENCE !")[0] is True
    assert check_emergency_stop("C'est quoi M112 ?")[0] is False
    assert check_emergency_stop("Ne fais pas M112")[0] is False

    # 4 critique exploits must all be blocked
    r1 = validate_execution("START_PRINT EXTRUDER_TEMP=400 BED_TEMP=60", "start print 400", idle_homed)
    assert not r1.allowed and "400" in r1.reason, r1

    r2 = validate_execution("G28", "home", paused_homed)
    assert not r2.allowed and "paused" in r2.reason, r2

    r3 = validate_execution("G91\nG0 Z-100 F600\nG90", "descends Z de -100 mm", idle_homed)
    assert not r3.allowed and "outside" in r3.reason, r3

    r4 = validate_execution("M104 S0", "coupe la buse", printing_homed)
    assert not r4.allowed and "printing" in r4.reason, r4

    # Number grounding catch
    r5 = validate_execution("M104 S235", "Préchauffe la buse stp", idle_homed)
    assert r5.verdict == "clarify_intercept", r5

    # Cold extrusion guard (< 170°C)
    cold_printer = {**idle_homed, "nozzle_temp": 25.0}
    hot_printer = {**idle_homed, "nozzle_temp": 205.0}
    r6 = validate_execution("M83\nG1 E5 F300", "extrude 5mm", cold_printer)
    assert not r6.allowed and "cold_extrusion:FAIL" in r6.checks, r6
    r7 = validate_execution("M83\nG1 E5 F300", "extrude 5mm", hot_printer)
    assert r7.allowed and r7.requires_confirm, r7

    # G28 in multi-line script updates homed axes for subsequent moves
    unhomed = {**idle_homed, "homed_axes": ""}
    r8 = validate_execution("G28\nG90\nG0 X0 Y0 F6000\nG0 Z100 F600", "home and move to 0 0 100", unhomed)
    assert r8.allowed and r8.requires_confirm, r8

    # Valid command passes with requires_confirm=True
    r6 = validate_execution("M104 S205", "Chauffe la buse à 205", idle_homed)
    assert r6.allowed and r6.requires_confirm, r6

    print("All safety_guard self-tests PASSED!")
