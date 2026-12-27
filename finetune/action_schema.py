#!/usr/bin/env python3
"""LUTN v5 Short Typed-Action Schema, deterministic G-code/reply renderer, and v4->v5 converter."""

from __future__ import annotations

import re
from typing import Any

V5_SYSTEM_PROMPT = (
    "Tu es Lutin, routeur Klipper pour Friday. "
    'Réponds uniquement en JSON action court: {"a":...}. '
    "N'émets une action machine que si demandée explicitement."
)

# Canonical Clarify IDs -> concise French prompts
CLARIFY_TEXT: dict[str, str] = {
    "nozzle_temp": "À quelle température veux-tu chauffer la buse ?",
    "bed_temp": "À quelle température veux-tu régler le lit chauffant ?",
    "which_temp": "Pour la buse ou le lit, et à quelle température ?",
    "which_target": "Cette valeur, c'est pour la buse, le lit ou le ventilateur ?",
    "fan_pct": "À quel pourcentage (0 à 100%) régler le ventilateur ?",
    "axis_mm": "Quel axe (X, Y ou Z) et de combien de mm ?",
    "x_mm": "De combien de mm sur l'axe X ?",
    "y_mm": "De combien de mm sur l'axe Y ?",
    "z_up_mm": "De combien de mm veux-tu monter Z ?",
    "z_down_mm": "De combien de mm veux-tu descendre Z ?",
    "z_mm": "De combien de mm veux-tu déplacer Z ?",
    "extrude_mm": "Combien de mm de filament veux-tu extruder ?",
    "retract_mm": "De combien de mm veux-tu rétracter ?",
    "which_mm": "Lequel et quelle distance en mm ?",
    "tool_num": "Quel numéro d'outil T veux-tu charger ?",
    "stop_what": "Que faut-il arrêter : l'impression, les chauffes, le ventilateur ou les moteurs ?",
    "calib_what": "Quelle calibration : bed mesh, Z tilt ou PID ?",
    "pid_which": "PID de la buse ou du lit, et à quelle température ?",
    "pid_nozzle": "PID de la buse à quelle température ?",
    "pid_bed": "PID du lit à quelle température ?",
    "filament": "Quel filament : PLA, PETG, TPU ou ABS ?",
    "symptom": "Que vois-tu exactement : adhérence, fils, trous, bruit ou message d'erreur ?",
    "cmd_which": "Quelle commande veux-tu exactement ?",
}

CHAT_TEXT: dict[str, str] = {
    "greet": "Salut ! Que veux-tu faire sur Friday ?",
    "thanks": "Avec plaisir.",
    "bye": "À bientôt.",
    "who": "Je suis Lutin : je pilote Friday et j'aide à diagnostiquer tes impressions.",
    "ok": "D'accord.",
}

# Canonical FAQ IDs -> verified French technical/troubleshooting answers
FAQ_TEXT: dict[str, str] = {
    "cmd_m104": "M104 règle la température de la buse sans attendre ; M109 attend la cible.",
    "cmd_m109": "M109 chauffe l'extrudeur à la cible et attend sa stabilisation.",
    "cmd_m140": "M140 règle la température du lit chauffant sans attendre ; M190 attend la cible.",
    "cmd_m190": "M190 chauffe le plateau et attend qu'il atteigne la cible.",
    "cmd_m106": "M106 règle le ventilateur pièce (0-255) ; M107 l'éteint.",
    "cmd_m106_lock": "Le ventilateur est verrouillé : envoie M106 L0 pour déverrouiller (L1 verrouille).",
    "cmd_g28": "G28 effectue le retour à l'origine (homing) des axes.",
    "cmd_m84": "M84 coupe l'alimentation des moteurs pour libérer les axes (refais G28 ensuite).",
    "cmd_g90": "G90 passe en coordonnées absolues ; G91 en déplacements relatifs.",
    "cmd_g91": "G91 active le mode de déplacement relatif.",
    "cmd_g92": "G92 réinitialise la position logique courante sans bouger les moteurs.",
    "cmd_m82_m83": "M82 met l'extrusion en absolu, M83 en relatif.",
    "cmd_m114": "M114 affiche les coordonnées actuelles de la tête et de l'extrudeur.",
    "cmd_m112": "M112 déclenche un arrêt d'urgence immédiat et coupe tout (puis FIRMWARE_RESTART + G28).",
    "cmd_m400": "M400 attend que tous les mouvements en file soient terminés.",
    "cmd_m6": "M6 est la macro de changement d'outil manuel avec invite à l'écran.",
    "cmd_bed_mesh": "BED_MESH_CALIBRATE palpe le plateau pour compenser ses défauts de planéité.",
    "cmd_z_tilt": "Z_TILT_ADJUST aligne les deux moteurs Z en palpant le plateau de chaque côté.",
    "cmd_skew": "SKEW_PROFILE corrige le défaut d'équerrage entre les axes.",
    "cmd_pause_cancel": "PAUSE permet de reprendre avec RESUME ; CANCEL_PRINT arrête définitivement.",
    "faq_z_offset": "Le Z-offset est l'écart entre le déclenchement de la sonde et la buse au contact du plateau.",
    "faq_limits": "Limites de Friday : 270°C max buse, 100°C max lit, extrusion bloquée sous 170°C.",
    "faq_min_extrude": "Sécurité Klipper : la buse est sous 170°C, chauffe l'extrudeur avant d'extruder.",
    "faq_not_homed": "Les axes ne sont pas référencés : lance d'abord G28 avant tout déplacement.",
    "faq_out_of_bounds": "Position demandée hors limites : vérifie le homing G28 et la taille du plateau.",
    "faq_pid": "Le PID stabilise la température ; refais-le après un changement de cartouche ou thermistance.",
    "faq_pa_shaper": "Pressure Advance anticipe la pression buse ; Input Shaper réduit le ghosting.",
    "faq_pla": "PLA : environ 205°C buse, 60°C lit, ventilation 100% après la première couche.",
    "faq_petg": "PETG : environ 235°C buse, 80°C lit, ventilation modérée (30-50%).",
    "faq_abs": "ABS : environ 250°C buse, 95°C lit, quasi sans ventilation et sans courant d'air.",
    "faq_tpu": "TPU : environ 220°C buse, 50°C lit, et imprime lentement.",
    "faq_clean_bed": "Nettoie le plateau à l'alcool isopropylique (IPA) à froid, sans remettre les doigts dessus.",
    "faq_adhesion": "Nettoie le lit à l'IPA, baisse légèrement le Z-offset et vérifie la température du lit.",
    "faq_warping": "Warping : nettoie le lit à l'IPA, ajoute un brim, coupe la ventilation couche 1 et évite les courants d'air.",
    "faq_stringing": "Stringing : baisse la buse de 5-10°C, sèche le filament et ajuste la rétraction.",
    "faq_clog": "Buse partiellement bouchée ou trop froide : monte de 10°C et fais un cold pull (220°C -> 90°C).",
    "faq_underextrude": "Sous-extrusion : vérifie bouchon, température buse et tension du levier extrudeur.",
    "faq_overextrude": "Sur-extrusion : baisse un peu le débit et vérifie le diamètre du filament.",
    "faq_wet_filament": "Filament humide : passe la bobine au sécheur 4 à 6 h (45°C PLA, 65°C PETG).",
    "faq_nozzle_too_low": "Buse trop basse : remonte le Z-offset de 0.05 mm et vérifie le BLTouch.",
    "faq_nozzle_too_high": "Buse trop haute : baisse légèrement le Z-offset pour écraser la première couche.",
    "faq_elephant_foot": "Elephant foot : remonte un peu le Z-offset ou baisse le lit de 5°C.",
    "faq_ghosting": "Ghosting : réduis l'accélération ou calibre l'Input Shaper avec un accéléromètre.",
    "faq_pillow": "Ajoute des couches supérieures (4-5) et augmente un peu le remplissage.",
    "faq_bltouch": "Vérifie que la pointe du BLTouch coulisse librement et contrôle le câblage PA6/PA7.",
    "faq_thermistor": "Contrôle la thermistance, la cartouche chauffante et le câblage de la tête.",
    "faq_bed_slow": "Chauffe lente du lit : normal vers 90-100°C ; vérifie aussi l'isolation sous le plateau.",
    "faq_cpu_overload": "Surcharge CPU ou latence USB/CAN : évite les tâches lourdes pendant l'impression.",
    "faq_overhang": "Augmente la ventilation, ralentis les surplombs ou ajoute des supports.",
    "faq_ooze": "Suintement normal à chaud : essuie la buse avant d'imprimer.",
    "faq_stuck_part": "Laisse le plateau refroidir complètement, la pièce se décolle souvent seule.",
    "faq_pause_mark": "Oui, une pause longue peut laisser une marque ou décoller la pièce.",
    "faq_bed_mesh_when": "Refais un bed mesh après un changement de plateau, de buse ou de température de lit.",
    "faq_z_tilt_order": "Avant : aligne le Z (Z_TILT_ADJUST), puis palpe le plateau (BED_MESH_CALIBRATE).",
    "faq_layer_adhesion": "Monte la buse de 5-10°C, réduis la ventilation et sèche le filament.",
    "faq_general": "Vérifie les températures, le homing G28 et l'état du filament.",
}

CMD_MAP: dict[str, tuple[str, str]] = {
    "motors_off": ("M84", "Moteurs désactivés."),
    "pause": ("PAUSE", "Impression mise en pause."),
    "resume": ("RESUME", "Impression reprise."),
    "cancel": ("CANCEL_PRINT", "Impression annulée."),
    "z_tilt": ("Z_TILT_ADJUST", "Alignement Z_TILT_ADJUST lancé."),
    "bed_mesh": ("BED_MESH_CALIBRATE ADAPTIVE=1", "Palpage adaptatif du plateau lancé."),
    "skew": ("SKEW_PROFILE LOAD=my_skew", "Profil de skew chargé."),
    "restart": ("FIRMWARE_RESTART", "Redémarrage firmware Klipper lancé."),
    "status": ("M114", "Lecture de position envoyée."),
    "reset_e": ("G92 E0", "Position extrudeur remise à zéro."),
    "estop": ("M112", "Arrêt d'urgence M112 envoyé."),
    "end_print": ("END_PRINT", "Séquence de fin d'impression lancée."),
    "wait_moves": ("M400", "Attente de fin des mouvements."),
    "fw_info": ("M115", "Demande d'informations firmware envoyée."),
}


def _fmt_num(v: float | int) -> str:
    if isinstance(v, int) or float(v).is_integer():
        return str(int(round(float(v))))
    return f"{float(v):g}"


def render_action(obj: dict[str, Any]) -> dict[str, Any]:
    """Deterministically render a compact v5 action dict into {intent, reply, gcode, context, live_status}."""
    a = obj.get("a")

    if a == "nozzle":
        t = int(obj["t"])
        wait = bool(obj.get("w"))
        gcode = f"M109 S{t}" if wait else f"M104 S{t}"
        reply = f"Buse à {t}°C{' avec attente' if wait else ''}."
        return {"intent": "gcode", "reply": reply, "gcode": gcode, "context": [], "live_status": False}

    if a == "bed":
        t = int(obj["t"])
        wait = bool(obj.get("w"))
        gcode = f"M190 S{t}" if wait else f"M140 S{t}"
        reply = f"Lit à {t}°C{' avec attente' if wait else ''}."
        return {"intent": "gcode", "reply": reply, "gcode": gcode, "context": [], "live_status": False}

    if a == "temps":
        n, b = int(obj["n"]), int(obj["b"])
        return {"intent": "gcode", "reply": f"Buse à {n}°C et lit à {b}°C.", "gcode": f"M104 S{n}\nM140 S{b}", "context": [], "live_status": False}

    if a == "fan":
        p = int(obj["p"])
        pwm = int(round(p * 255 / 100))
        if "l" in obj:
            l_val = int(obj["l"])
            return {"intent": "gcode", "reply": f"Ventilateur à {p}% (L{l_val}).", "gcode": f"M106 S{pwm} L{l_val}", "context": [], "live_status": False}
        if p == 0:
            return {"intent": "gcode", "reply": "Ventilateur éteint.", "gcode": "M107", "context": [], "live_status": False}
        return {"intent": "gcode", "reply": f"Ventilateur à {p}%.", "gcode": f"M106 S{pwm}", "context": [], "live_status": False}

    if a == "fan_lock":
        l_val = int(obj["l"])
        msg = "Ventilateur déverrouillé." if l_val == 0 else "Ventilateur verrouillé."
        return {"intent": "gcode", "reply": msg, "gcode": f"M106 L{l_val}", "context": [], "live_status": False}

    if a == "home":
        ax = obj.get("ax")
        if not ax:
            return {"intent": "gcode", "reply": "Homing complet en cours.", "gcode": "G28", "context": [], "live_status": False}
        ax_map = {"x": "X", "y": "Y", "z": "Z", "xy": "X Y"}
        ax_str = ax_map[ax]
        return {"intent": "gcode", "reply": f"Homing {ax_str} en cours.", "gcode": f"G28 {ax_str}", "context": [], "live_status": False}

    if a == "move":
        ax = obj["ax"].upper()
        mm = obj["mm"]
        feed = 600 if ax == "Z" else 3000
        return {"intent": "gcode", "reply": f"Déplacement {ax} de {_fmt_num(mm)} mm.", "gcode": f"G91\nG0 {ax}{_fmt_num(mm)} F{feed}\nG90", "context": [], "live_status": False}

    if a == "move_xy":
        x, y = _fmt_num(obj["x"]), _fmt_num(obj["y"])
        return {"intent": "gcode", "reply": f"Déplacement vers X{x} Y{y}.", "gcode": f"G90\nG0 X{x} Y{y} F6000", "context": [], "live_status": False}

    if a == "move_x":
        x = _fmt_num(obj["x"])
        return {"intent": "gcode", "reply": f"Déplacement vers X{x}.", "gcode": f"G90\nG0 X{x} F6000", "context": [], "live_status": False}

    if a == "move_y":
        y = _fmt_num(obj["y"])
        return {"intent": "gcode", "reply": f"Déplacement vers Y{y}.", "gcode": f"G90\nG0 Y{y} F6000", "context": [], "live_status": False}

    if a == "move_z":
        z = _fmt_num(obj["z"])
        return {"intent": "gcode", "reply": f"Déplacement vers Z{z}.", "gcode": f"G90\nG0 Z{z} F600", "context": [], "live_status": False}

    if a == "move_xyz":
        x, y, z = _fmt_num(obj["x"]), _fmt_num(obj["y"]), _fmt_num(obj["z"])
        return {"intent": "gcode", "reply": f"Déplacement vers X{x} Y{y} Z{z}.", "gcode": f"G90\nG0 X{x} Y{y} F6000\nG0 Z{z} F600", "context": [], "live_status": False}

    if a == "seq":
        steps = [render_action(s) for s in obj["s"]]
        gcodes = [st["gcode"] for st in steps if st.get("gcode")]
        replies = [st["reply"] for st in steps if st.get("reply")]
        return {"intent": "gcode", "reply": " ".join(replies), "gcode": "\n".join(gcodes), "context": [], "live_status": False}

    if a == "extrude":
        mm = obj["mm"]
        is_retract = float(mm) < 0
        verb = "Rétraction" if is_retract else "Extrusion"
        feed = 1800 if is_retract else 300
        return {"intent": "gcode", "reply": f"{verb} de {_fmt_num(abs(float(mm)))} mm.", "gcode": f"M83\nG1 E{_fmt_num(mm)} F{feed}", "context": [], "live_status": False}

    if a == "tool":
        n = int(obj["n"])
        return {"intent": "gcode", "reply": f"Changement vers outil T{n}.", "gcode": f"M6 T{n}", "context": [], "live_status": False}

    if a == "pid":
        part = obj["part"]
        t = int(obj["t"])
        macro = "pid_extruder" if part == "nozzle" else "pid_bed"
        label = "buse" if part == "nozzle" else "lit"
        return {"intent": "gcode", "reply": f"Calibration PID {label} à {t}°C lancée.", "gcode": f"{macro} TEMPERATURE={t}", "context": [], "live_status": False}

    if a == "start_print":
        b, n = int(obj["b"]), int(obj["n"])
        return {"intent": "gcode", "reply": f"Démarrage impression (lit {b}°C, buse {n}°C).", "gcode": f"START_PRINT BED_TEMP={b} EXTRUDER_TEMP={n}", "context": [], "live_status": False}

    if a == "cmd":
        gcode, reply = CMD_MAP[obj["id"]]
        return {"intent": "gcode", "reply": reply, "gcode": gcode, "context": [], "live_status": False}

    if a == "clarify":
        cid = obj["id"]
        return {"intent": "clarify", "reply": CLARIFY_TEXT.get(cid, "Peux-tu préciser ?"), "gcode": None, "context": [], "live_status": False}

    if a == "escalate":
        ctx = obj.get("ctx") or ["status"]
        return {"intent": "escalate", "reply": "Tâche escaladée vers le PC avec snapshot.", "gcode": None, "context": ctx, "live_status": False}

    if a == "noop":
        return {"intent": "answer", "reply": "Noté, aucune commande envoyée.", "gcode": None, "context": [], "live_status": False}

    if a == "offtopic":
        return {"intent": "answer", "reply": "Je ne gère que l'imprimante Friday.", "gcode": None, "context": [], "live_status": False}

    if a == "chat":
        cid = obj["id"]
        return {"intent": "answer", "reply": CHAT_TEXT.get(cid, "D'accord."), "gcode": None, "context": [], "live_status": False}

    if a == "live_status":
        return {"intent": "answer", "reply": "Regarde l'écran KlipperScreen.", "gcode": None, "context": [], "live_status": True}

    if a == "faq":
        fid = obj["id"]
        return {"intent": "answer", "reply": FAQ_TEXT.get(fid, FAQ_TEXT["faq_general"]), "gcode": None, "context": [], "live_status": False}

    raise ValueError(f"Unknown v5 action: {obj}")


def _num_val(s: str) -> int | float:
    f = float(s)
    return int(f) if f.is_integer() else f


def _map_clarify_reply(reply: str) -> str:
    low = reply.lower()
    if "buse ou" in low and ("lit" in low or "plateau" in low) and "temp" in low:
        return "which_temp"
    if "cette valeur" in low:
        return "which_target"
    if "pid" in low and "buse ou" in low:
        return "pid_which"
    if "pid" in low and "buse" in low:
        return "pid_nozzle"
    if "pid" in low and "lit" in low:
        return "pid_bed"
    if "calibration" in low:
        return "calib_what"
    if "arrêter" in low:
        return "stop_what"
    if "vois-tu" in low:
        return "symptom"
    if "filament" in low:
        return "filament"
    if "outil" in low:
        return "tool_num"
    if "pourcentage" in low:
        return "fan_pct"
    if "rétracter" in low:
        return "retract_mm"
    if "extruder" in low and "temp" not in low:
        return "extrude_mm"
    if "monter z" in low:
        return "z_up_mm"
    if "descendre z" in low:
        return "z_down_mm"
    if "déplacer z" in low:
        return "z_mm"
    if "l'axe x" in low:
        return "x_mm"
    if "l'axe y" in low:
        return "y_mm"
    if "quel axe" in low:
        return "axis_mm"
    if "lequel et quelle distance" in low or low == "combien de mm ?":
        return "which_mm"
    if "buse" in low or "extrudeur" in low:
        return "nozzle_temp"
    if "lit" in low or "plateau" in low:
        return "bed_temp"
    if "température cible" in low:
        return "which_temp"
    if "quelle commande" in low:
        return "cmd_which"
    raise ValueError(f"Unmapped clarify reply: {reply!r}")


def _map_answer_reply(reply: str) -> dict[str, Any]:
    low = reply.lower()
    if "klipperscreen" in low:
        return {"a": "live_status"}
    if "je ne gère que l'imprimante friday" in low:
        return {"a": "offtopic"}
    if any(p in low for p in ("aucune commande", "je n'envoie aucune commande", "je n'ai rien lancé", "annulé, je n'envoie rien")):
        return {"a": "noop"}
    if "salut !" in low:
        return {"a": "chat", "id": "greet"}
    if "avec plaisir" in low:
        return {"a": "chat", "id": "thanks"}
    if "à bientôt" in low:
        return {"a": "chat", "id": "bye"}
    if "je suis lutin" in low:
        return {"a": "chat", "id": "who"}
    if low == "d'accord.":
        return {"a": "chat", "id": "ok"}

    # FAQ mapping by keyword rules
    rules: list[tuple[tuple[str, ...], str]] = [
        (("m109", "m104"), "cmd_m104"),
        (("m109",), "cmd_m109"),
        (("m104",), "cmd_m104"),
        (("m190", "m140"), "cmd_m140"),
        (("m190",), "cmd_m190"),
        (("m140",), "cmd_m140"),
        (("m106 l0", "m106 l1", "verrouill"), "cmd_m106_lock"),
        (("m106",), "cmd_m106"),
        (("m82", "m83"), "cmd_m82_m83"),
        (("g90", "g91"), "cmd_g90"),
        (("g91",), "cmd_g91"),
        (("g92",), "cmd_g92"),
        (("m114",), "cmd_m114"),
        (("m112",), "cmd_m112"),
        (("m400",), "cmd_m400"),
        (("m6 ",), "cmd_m6"),
        (("m84",), "cmd_m84"),
        (("firmware_restart",), "cmd_m112"),
        (("bed_mesh_calibrate",), "cmd_bed_mesh"),
        (("z_tilt_adjust",), "cmd_z_tilt"),
        (("skew",), "cmd_skew"),
        (("cancel_print",), "cmd_pause_cancel"),
        (("pause longue",), "faq_pause_mark"),
        (("g28", "retour à l'origine"), "cmd_g28"),
        (("g28", "homing des axes"), "cmd_g28"),
        (("g28", "libres"), "cmd_m84"),
        (("g28", "référencés"), "faq_not_homed"),
        (("lance un g28",), "faq_not_homed"),
        (("lance d'abord g28",), "faq_not_homed"),
        (("oui, fais g28",), "faq_not_homed"),
        (("hors limites",), "faq_out_of_bounds"),
        (("170°c",), "faq_min_extrude"),
        (("limite de friday",), "faq_limits"),
        (("écart entre le déclenchement",), "faq_z_offset"),
        (("pla :", "pour du pla"), "faq_pla"),
        (("petg :",), "faq_petg"),
        (("abs :",), "faq_abs"),
        (("tpu :",), "faq_tpu"),
        (("75 à 80°c",), "faq_petg"),
        (("au sécheur", "sécheur"), "faq_wet_filament"),
        (("isopropylique",), "faq_clean_bed"),
        (("refroidir complètement",), "faq_stuck_part"),
        (("suinte",), "faq_ooze"),
        (("cuise dans la buse",), "faq_clog"),
        (("à chaud",), "faq_clog"),
        (("bouchon", "cold pull", "buse partiellement bouchée", "220°c"), "faq_clog"),
        (("warping", "brim"), "faq_warping"),
        (("stringing", "rétraction"), "faq_stringing"),
        (("monte la buse",), "faq_layer_adhesion"),
        (("sous-extrusion",), "faq_underextrude"),
        (("sur-extrusion",), "faq_overextrude"),
        (("elephant foot",), "faq_elephant_foot"),
        (("ghosting", "input shaper"), "faq_ghosting"),
        (("pressure advance", "pression dans la buse"), "faq_pa_shaper"),
        (("couches supérieures",), "faq_pillow"),
        (("surplombs",), "faq_overhang"),
        (("bltouch", "remonte le z-offset"), "faq_nozzle_too_low"),
        (("remonte le z-offset",), "faq_nozzle_too_low"),
        (("baisse légèrement le z-offset",), "faq_nozzle_too_high"),
        (("dégraisse le lit", "nettoie le plateau"), "faq_adhesion"),
        (("dégraisse le plateau",), "faq_adhesion"),
        (("adhérence",), "faq_adhesion"),
        (("thermistance",), "faq_thermistor"),
        (("pid",), "faq_pid"),
        (("changement de plateau",), "faq_bed_mesh_when"),
        (("90-100°c",), "faq_bed_slow"),
        (("surcharge cpu",), "faq_cpu_overload"),
        (("moteurs z",), "cmd_z_tilt"),
        (("aligne le z",), "faq_z_tilt_order"),
        (("fige",), "faq_pla"),
        (("trop d'air",), "faq_abs"),
        (("30 à 50%",), "faq_petg"),
        (("210°c reste normal",), "faq_pla"),
        (("fait tenir toute la pièce",), "faq_adhesion"),
    ]
    for keys, fid in rules:
        if any(k in low for k in keys):
            return {"a": "faq", "id": fid}
    if "bltouch" in low or "broche" in low:
        return {"a": "faq", "id": "faq_bltouch"}
    if "g28" in low:
        return {"a": "cmd_g28"}
    raise ValueError(f"Unmapped answer reply: {reply!r}")


def v4_to_v5_action(v4_obj: dict[str, Any]) -> dict[str, Any]:
    """Convert any v4 assistant JSON dict into a compact v5 action dict."""
    intent = v4_obj["intent"]
    if intent == "clarify":
        return {"a": "clarify", "id": _map_clarify_reply(v4_obj["reply"])}
    if intent == "escalate":
        return {"a": "escalate", "ctx": v4_obj["context"]}
    if intent == "answer":
        return _map_answer_reply(v4_obj["reply"])

    g = v4_obj["gcode"].strip()
    if m := re.fullmatch(r"M104 S(\d+)", g):
        return {"a": "nozzle", "t": int(m.group(1))}
    if m := re.fullmatch(r"M109 S(\d+)", g):
        return {"a": "nozzle", "t": int(m.group(1)), "w": 1}
    if m := re.fullmatch(r"M140 S(\d+)", g):
        return {"a": "bed", "t": int(m.group(1))}
    if m := re.fullmatch(r"M190 S(\d+)", g):
        return {"a": "bed", "t": int(m.group(1)), "w": 1}
    if m := re.fullmatch(r"M104 S(\d+)\nM140 S(\d+)", g):
        return {"a": "temps", "n": int(m.group(1)), "b": int(m.group(2))}
    if m := re.fullmatch(r"M106 S(\d+)", g):
        pwm = int(m.group(1))
        pct = min(100, max(0, round(pwm * 100 / 255 / 5) * 5))
        if round(pct * 255 / 100) != pwm:
            pct = round(pwm * 100 / 255)
        return {"a": "fan", "p": pct}
    if m := re.fullmatch(r"M106 S(\d+) L([01])", g):
        pwm = int(m.group(1))
        pct = min(100, max(0, round(pwm * 100 / 255 / 5) * 5))
        if round(pct * 255 / 100) != pwm:
            pct = round(pwm * 100 / 255)
        return {"a": "fan", "p": pct, "l": int(m.group(2))}
    if m := re.fullmatch(r"M106 L([01])", g):
        return {"a": "fan_lock", "l": int(m.group(1))}
    if g == "M107":
        return {"a": "fan", "p": 0}
    if g == "G28":
        return {"a": "home"}
    if g == "G28 X":
        return {"a": "home", "ax": "x"}
    if g == "G28 Y":
        return {"a": "home", "ax": "y"}
    if g == "G28 Z":
        return {"a": "home", "ax": "z"}
    if g == "G28 X Y":
        return {"a": "home", "ax": "xy"}
    if m := re.fullmatch(r"G91\nG0 ([XYZ])(-?\d+(?:\.\d+)?) F\d+\nG90", g):
        return {"a": "move", "ax": m.group(1).lower(), "mm": _num_val(m.group(2))}
    if m := re.fullmatch(r"G90\nG0 X(-?\d+(?:\.\d+)?) Y(-?\d+(?:\.\d+)?) F\d+", g):
        return {"a": "move_xy", "x": _num_val(m.group(1)), "y": _num_val(m.group(2))}
    if m := re.fullmatch(r"G90\nG0 Z(-?\d+(?:\.\d+)?) F\d+", g):
        return {"a": "move_z", "z": _num_val(m.group(1))}
    if m := re.fullmatch(r"M83\nG1 E(-?\d+(?:\.\d+)?) F\d+", g):
        return {"a": "extrude", "mm": _num_val(m.group(1))}
    if m := re.fullmatch(r"M6 T(\d+)", g):
        return {"a": "tool", "n": int(m.group(1))}
    if m := re.fullmatch(r"pid_extruder TEMPERATURE=(\d+)", g):
        return {"a": "pid", "part": "nozzle", "t": int(m.group(1))}
    if m := re.fullmatch(r"pid_bed TEMPERATURE=(\d+)", g):
        return {"a": "pid", "part": "bed", "t": int(m.group(1))}
    if m := re.fullmatch(r"START_PRINT BED_TEMP=(\d+) EXTRUDER_TEMP=(\d+)", g):
        return {"a": "start_print", "b": int(m.group(1)), "n": int(m.group(2))}

    rev_cmd = {v[0]: k for k, v in CMD_MAP.items()}
    if g in rev_cmd:
        return {"a": "cmd", "id": rev_cmd[g]}

    raise ValueError(f"Unmapped gcode: {g!r}")
