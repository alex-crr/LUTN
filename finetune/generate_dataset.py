#!/usr/bin/env python3
"""Generate and validate v2 synthetic French/Franglais LUTN training & eval datasets."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from extra_examples import extra_rows

SEED = 42
SYSTEM_PROMPT = (
    'Tu es Lutin, assistant Klipper concis (<20 mots) pour l\'imprimante Friday. '
    'Réponds uniquement en JSON: '
    '{"intent":"gcode|answer|clarify|escalate","reply":str,"gcode":null|str,"context":[]}. '
    "N'émets du gcode que si demandé explicitement."
)

VALID_INTENTS = {"gcode", "answer", "clarify", "escalate"}
VALID_CONTEXTS = {"klippy_log", "printer_cfg", "status"}
EXPECTED_KEYS = ["intent", "reply", "gcode", "context"]

NOZZLE_MAX = 270
BED_MAX = 100


def make_payload(intent: str, gcode: str | None, context: list[str], reply: str) -> str:
    obj = {
        "intent": intent,
        "reply": reply,
        "gcode": gcode,
        "context": context,
    }
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def single_turn(user_text: str, intent: str, gcode: str | None, context: list[str], reply: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": make_payload(intent, gcode, context, reply)},
        ]
    }


def two_turn(
    u1: str,
    clarify_reply: str,
    u2: str,
    intent2: str,
    gcode2: str | None,
    context2: list[str],
    reply2: str,
) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": u1},
            {"role": "assistant", "content": make_payload("clarify", None, [], clarify_reply)},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": make_payload(intent2, gcode2, context2, reply2)},
        ]
    }


def build_gcode_examples(rng: random.Random, is_eval: bool) -> list[dict]:
    items: list[dict] = []

    nozzle_temps = (
        [170, 175, 180, 185, 190, 195, 200, 205, 210, 215, 220, 225, 230, 235, 240, 245, 250, 255, 265]
        if not is_eval
        else [192, 208, 222, 242, 260]
    )
    bed_temps = (
        [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
        if not is_eval
        else [52, 62, 78, 88]
    )

    nozzle_wait_tpls = [
        ("Chauffe la buse à {t}°C et attends", "Chauffe buse à {t}°C avec attente."),
        ("Mets l'extrudeur à {t} degrés et attends", "Extrudeur à {t}°C, attente activée."),
        ("Monte la buse à {t} et bloque jusqu'à stabilité", "Buse à {t}°C, stabilisation en cours."),
    ]
    nozzle_nowait_tpls = [
        ("Chauffe la buse à {t}", "Je préchauffe la buse à {t}°C."),
        ("Chaufe buse {t} degres", "Buse réglée à {t}°C."),
        ("Mets la buse à {t}°C", "Je mets la buse à {t}°C."),
        ("Préchauffe l'extrudeur à {t}", "Préchauffage extrudeur à {t}°C."),
        ("Nozzle à {t}°C stp", "Buse réglée à {t}°C."),
        ("Passe la buse a {t}", "Température buse fixée à {t}°C."),
    ]
    for t in nozzle_temps:
        for p_tpl, r_tpl in (nozzle_nowait_tpls[:2] if is_eval else nozzle_nowait_tpls):
            items.append(single_turn(p_tpl.format(t=t), "gcode", f"M104 S{t}", [], r_tpl.format(t=t)))
        for p_tpl, r_tpl in (nozzle_wait_tpls[:1] if is_eval else nozzle_wait_tpls):
            items.append(single_turn(p_tpl.format(t=t), "gcode", f"M109 S{t}", [], r_tpl.format(t=t)))

    bed_nowait_tpls = [
        ("Chauffe le lit à {t}", "Je chauffe le lit à {t}°C."),
        ("Chauffe le bed à {t}°C", "Lit chauffant réglé à {t}°C."),
        ("Mets le plateau à {t} degrés", "Plateau réglé à {t}°C."),
        ("Bed a {t} stp", "Je règle le lit à {t}°C."),
        ("Passe le plateau chauffant à {t}°C", "Plateau réglé à {t}°C."),
    ]
    bed_wait_tpls = [
        ("Chauffe le lit à {t} et attends", "Lit à {t}°C avec attente."),
        ("Mets le bed à {t}°C et attends la température", "Stabilisation du lit à {t}°C."),
    ]
    for t in bed_temps:
        for p_tpl, r_tpl in (bed_nowait_tpls[:2] if is_eval else bed_nowait_tpls):
            items.append(single_turn(p_tpl.format(t=t), "gcode", f"M140 S{t}", [], r_tpl.format(t=t)))
        for p_tpl, r_tpl in (bed_wait_tpls[:1] if is_eval else bed_wait_tpls):
            items.append(single_turn(p_tpl.format(t=t), "gcode", f"M190 S{t}", [], r_tpl.format(t=t)))

    # Cool down & material presets
    cool_train = [
        ("Coupe la chauffe de la buse", "M104 S0", "Chauffe buse coupée."),
        ("Éteins la buse", "M104 S0", "Chauffe buse éteinte."),
        ("Arrête de chauffer l'extrudeur", "M104 S0", "Chauffe extrudeur arrêtée."),
        ("Éteins le plateau chauffant", "M140 S0", "Lit chauffant éteint."),
        ("Coupe le bed", "M140 S0", "Chauffe du lit coupée."),
        ("Arrête toutes les chauffes", "M104 S0\nM140 S0", "Buse et lit coupés."),
        ("Refroidis tout", "M104 S0\nM140 S0", "Toutes les chauffes sont coupées."),
        ("Coupe buse et plateau", "M104 S0\nM140 S0", "Chauffes buse et lit coupées."),
        ("Éteins la buse et le lit", "M104 S0\nM140 S0", "Buse et lit éteints."),
        ("Stop toutes les températures", "M104 S0\nM140 S0", "Températures remises à zéro."),
        ("Préchauffe pour du PLA", "M104 S205\nM140 S60", "Préchauffage PLA : buse 205°C, lit 60°C."),
        ("Chauffe pour du PLA", "M104 S205\nM140 S60", "Préchauffage PLA lancé (205/60°C)."),
        ("Lance le préchauffage PLA", "M104 S205\nM140 S60", "Préchauffage PLA : buse 205°C, lit 60°C."),
        ("Prépare la machine pour du PETG", "M104 S235\nM140 S80", "Préchauffage PETG : buse 235°C, lit 80°C."),
        ("Chauffe pour PETG", "M104 S235\nM140 S80", "Préchauffage PETG lancé (235/80°C)."),
        ("Preheat TPU stp", "M104 S220\nM140 S50", "Préchauffage TPU : buse 220°C, lit 50°C."),
        ("Chauffe pour ABS", "M104 S250\nM140 S95", "Préchauffage ABS : buse 250°C, lit 95°C."),
    ]
    cool_eval = [
        ("Stoppe la chauffe buse et bed", "M104 S0\nM140 S0", "Chauffes buse et lit arrêtées."),
        ("Mets en préchauffe PLA", "M104 S205\nM140 S60", "Préchauffage PLA lancé."),
    ]
    for p, g, r in (cool_eval if is_eval else cool_train):
        items.append(single_turn(p, "gcode", g, [], r))

    # Homing (G28)
    home_train = [
        ("Fais un home", "G28", "Retour à l'origine de tous les axes."),
        ("Home tous les axes", "G28", "Homing complet lancé."),
        ("G28 stp", "G28", "Homing complet en cours."),
        ("Origine machine", "G28", "Retour à l'origine."),
        ("Ramène la tête à l'origine", "G28", "Homing complet lancé."),
        ("Référence tous les axes", "G28", "Homing complet en cours."),
        ("Home le Z", "G28 Z", "Homing de l'axe Z."),
        ("Fais l'origine en Z uniquement", "G28 Z", "Homing Z lancé."),
        ("Home X et Y", "G28 X Y", "Homing des axes X et Y."),
        ("Origine X et Y seulement", "G28 X Y", "Homing X et Y en cours."),
        ("Home l'axe X", "G28 X", "Homing de l'axe X."),
        ("Home l'axe Y", "G28 Y", "Homing de l'axe Y."),
    ]
    home_eval = [
        ("Ramène tous les axes à l'origine", "G28", "Homing complet lancé."),
        ("Home uniquement X et Y", "G28 X Y", "Homing X et Y en cours."),
    ]
    for p, g, r in (home_eval if is_eval else home_train):
        items.append(single_turn(p, "gcode", g, [], r))

    # Relative jogs (rich verb/noun diversity across many distances)
    if is_eval:
        for d in [7, 15, 25]:
            items.append(single_turn(f"Lève la tête en Z de {d} mm", "gcode", f"G91\nG0 Z{d} F600\nG90", [], f"Montée de Z de {d} mm."))
            items.append(single_turn(f"Décale la tête de {d} mm en X", "gcode", f"G91\nG0 X{d} F3000\nG90", [], f"Déplacement X +{d} mm."))
    else:
        jog_dists = [1, 2, 3, 5, 8, 10, 12, 18, 20, 30, 40, 50, 60, 80, 100]
        for d in jog_dists:
            items.append(single_turn(f"Monte Z de {d} mm", "gcode", f"G91\nG0 Z{d} F600\nG90", [], f"Montée de Z de {d} mm."))
            items.append(single_turn(f"Lève Z de {d} mm", "gcode", f"G91\nG0 Z{d} F600\nG90", [], f"Montée de Z de {d} mm."))
            items.append(single_turn(f"Remonte la buse en Z de {d}mm", "gcode", f"G91\nG0 Z{d} F600\nG90", [], f"Montée de Z de {d} mm."))
            items.append(single_turn(f"Descends le Z de {d} mm", "gcode", f"G91\nG0 Z-{d} F600\nG90", [], f"Descente de Z de {d} mm."))
            items.append(single_turn(f"Baisse Z de {d}mm", "gcode", f"G91\nG0 Z-{d} F600\nG90", [], f"Descente de Z de {d} mm."))
            items.append(single_turn(f"Décale X de +{d} mm", "gcode", f"G91\nG0 X{d} F3000\nG90", [], f"Déplacement X +{d} mm."))
            items.append(single_turn(f"Bouge la tête de {d} mm sur X", "gcode", f"G91\nG0 X{d} F3000\nG90", [], f"Déplacement X +{d} mm."))
            items.append(single_turn(f"Décale la buse de -{d} mm en X", "gcode", f"G91\nG0 X-{d} F3000\nG90", [], f"Déplacement X -{d} mm."))
            items.append(single_turn(f"Bouge Y de +{d} mm", "gcode", f"G91\nG0 Y{d} F3000\nG90", [], f"Déplacement Y +{d} mm."))
            items.append(single_turn(f"Recule Y de -{d} mm", "gcode", f"G91\nG0 Y-{d} F3000\nG90", [], f"Déplacement Y -{d} mm."))

    # Absolute moves
    if is_eval:
        items.append(single_turn("Envoie la buse à X80 Y90", "gcode", "G90\nG0 X80 Y90 F6000", [], "Déplacement vers X80 Y90."))
    else:
        abs_coords = [(10, 10), (20, 150), (50, 120), (100, 100), (110, 110), (150, 50), (180, 180), (0, 200)]
        for ax, ay in abs_coords:
            items.append(single_turn(f"Déplace la tête à X{ax} Y{ay}", "gcode", f"G90\nG0 X{ax} Y{ay} F6000", [], f"Déplacement vers X{ax} Y{ay}."))
            items.append(single_turn(f"Va en X{ax} Y{ay}", "gcode", f"G90\nG0 X{ax} Y{ay} F6000", [], f"Déplacement vers X{ax} Y{ay}."))
        items.append(single_turn("Va au centre du plateau", "gcode", "G90\nG0 X100 Y100 F6000", [], "Déplacement vers le centre (X100 Y100)."))
        items.append(single_turn("Mets Z à 30 mm en absolu", "gcode", "G90\nG0 Z30 F600", [], "Positionnement Z à 30 mm."))
        items.append(single_turn("Recule le plateau vers l'avant", "gcode", "G90\nG0 X0 Y200 F6000", [], "Plateau avancé en Y200."))

    # Extrude / retract
    if is_eval:
        items.append(single_turn("Extrude 12 mm de PLA", "gcode", "M83\nG1 E12 F300", [], "Extrusion de 12 mm."))
        items.append(single_turn("Rétracte le filament de 8 mm", "gcode", "M83\nG1 E-8 F1800", [], "Rétraction de 8 mm."))
    else:
        for d in [5, 10, 15, 20, 25, 30, 50]:
            items.append(single_turn(f"Extrude {d} mm de filament", "gcode", f"M83\nG1 E{d} F300", [], f"Extrusion de {d} mm."))
            items.append(single_turn(f"Pousse {d}mm de PLA", "gcode", f"M83\nG1 E{d} F300", [], f"Extrusion de {d} mm."))
        for d in [2, 5, 10, 15, 20]:
            items.append(single_turn(f"Rétracte de {d} mm", "gcode", f"M83\nG1 E-{d} F1800", [], f"Rétraction de {d} mm."))
            items.append(single_turn(f"Retire {d} mm de filament", "gcode", f"M83\nG1 E-{d} F1800", [], f"Rétraction de {d} mm."))
        items.append(single_turn("Remets l'extrudeur à zéro", "gcode", "G92 E0", [], "Position extrudeur remise à zéro."))

    # Fans (dense 5% steps so % -> PWM is learned accurately)
    fan_pcts = list(range(5, 105, 5)) if not is_eval else [30, 60, 90]
    for pct in fan_pcts:
        pwm = round(pct * 255 / 100)
        items.append(single_turn(f"Mets le ventilateur à {pct}%", "gcode", f"M106 S{pwm}", [], f"Ventilateur réglé à {pct}% (S{pwm})."))
        if not is_eval:
            items.append(single_turn(f"Ventilo {pct}% stp", "gcode", f"M106 S{pwm}", [], f"Ventilateur à {pct}% (S{pwm})."))
            items.append(single_turn(f"Règle la ventilation à {pct}%", "gcode", f"M106 S{pwm}", [], f"Ventilateur à {pct}% (S{pwm})."))

    fan_special_train = [
        ("Coupe le ventilateur", "M107", "Ventilateur arrêté."),
        ("Éteins la ventilation pièce", "M107", "Ventilateur coupé."),
        ("Stop le ventilo", "M107", "Ventilateur arrêté."),
        ("Ventilo à 0%", "M107", "Ventilateur coupé."),
        ("Verrouille le ventilo à fond", "M106 S255 L1", "Ventilateur verrouillé à 100% (L1)."),
        ("Bloque le ventilateur à 100%", "M106 S255 L1", "Ventilateur verrouillé à 100% (L1)."),
        ("Déverrouille le ventilateur", "M106 L0", "Verrou du ventilateur retiré (L0)."),
        ("Enlève le lock du M106", "M106 L0", "Verrou ventilateur désactivé."),
        ("Retire le verrouillage du ventilo", "M106 L0", "Verrou du ventilateur retiré (L0)."),
    ]
    fan_special_eval = [
        ("Arrête le ventilo", "M107", "Ventilateur arrêté."),
        ("Débloque le verrouillage du ventilateur", "M106 L0", "Verrou ventilateur retiré."),
    ]
    for p, g, r in (fan_special_eval if is_eval else fan_special_train):
        items.append(single_turn(p, "gcode", g, [], r))

    # Motors, status, emergency stop
    ctrl_train = [
        ("Coupe les moteurs", "M84", "Moteurs désactivés."),
        ("Éteins les moteurs", "M84", "Moteurs coupés."),
        ("Libère les axes", "M84", "Moteurs coupés, axes libres."),
        ("Désactive les steppers", "M84", "Moteurs désactivés."),
        ("Arrête tous les moteurs", "M84", "Moteurs désactivés."),
        ("Arrêt d'urgence !", "M112", "Arrêt d'urgence M112 déclenché."),
        ("STOP URGENCE", "M112", "Arrêt d'urgence immédiat."),
        ("M112 urgence", "M112", "Arrêt d'urgence M112 déclenché."),
        ("Quelle est la position actuelle ?", "M114", "Requête de position M114 envoyée."),
        ("Affiche les coordonnées", "M114", "Position actuelle demandée."),
        ("Où est la tête ?", "M114", "Requête de position M114 envoyée."),
        ("Position des axes stp", "M114", "Position actuelle demandée."),
        ("Version du firmware", "M115", "Requête version firmware M115."),
        ("Attends la fin des mouvements", "M400", "Attente de fin de file M400."),
    ]
    ctrl_eval = [
        ("Relâche tous les moteurs", "M84", "Moteurs désactivés."),
        ("Donne la position des axes", "M114", "Requête de position M114."),
    ]
    for p, g, r in (ctrl_eval if is_eval else ctrl_train):
        items.append(single_turn(p, "gcode", g, [], r))

    # Friday Klipper macros
    macros_train = [
        ("Mets l'impression en pause", "PAUSE", "Impression mise en pause."),
        ("Mets en pause", "PAUSE", "Impression mise en pause."),
        ("Pause stp", "PAUSE", "Impression mise en pause."),
        ("Reprends l'impression", "RESUME", "Reprise de l'impression."),
        ("Relance le print", "RESUME", "Reprise de l'impression."),
        ("Annule l'impression", "CANCEL_PRINT", "Impression annulée."),
        ("Stoppe l'impression en cours", "CANCEL_PRINT", "Impression annulée."),
        ("Lance le bed mesh adaptatif", "BED_MESH_CALIBRATE ADAPTIVE=1", "Calibration du maillage adaptatif lancée."),
        ("Fais un nivellement du plateau", "BED_MESH_CALIBRATE ADAPTIVE=1", "Bed mesh adaptatif lancé."),
        ("Fais un bed mesh", "BED_MESH_CALIBRATE ADAPTIVE=1", "Maillage adaptatif lancé."),
        ("Aligne les deux moteurs Z", "Z_TILT_ADJUST", "Alignement Z_TILT_ADJUST lancé."),
        ("Lance Z_TILT_ADJUST", "Z_TILT_ADJUST", "Ajustement du tilt Z en cours."),
        ("Nivelle le Z tilt", "Z_TILT_ADJUST", "Alignement Z_TILT_ADJUST lancé."),
        ("Charge la correction de skew", "SKEW_PROFILE LOAD=my_skew", "Profil de skew my_skew chargé."),
        ("Lance START_PRINT pour PLA", "START_PRINT BED_TEMP=60 EXTRUDER_TEMP=205", "Macro START_PRINT lancée (60/205°C)."),
        ("Exécute END_PRINT", "END_PRINT", "Macro END_PRINT exécutée."),
        ("Change pour l'outil 1", "M6 T1", "Changement d'outil T1 demandé."),
        ("Passe à l'outil 2", "M6 T2", "Changement d'outil T2 demandé."),
        ("Redémarre le firmware Klipper", "FIRMWARE_RESTART", "Redémarrage firmware Klipper."),
    ]
    if not is_eval:
        for bt in [50, 60, 70, 80, 90]:
            macros_train.append((f"Lance un PID du lit à {bt}°C", f"pid_bed TEMPERATURE={bt}", f"PID lit à {bt}°C lancé."))
            macros_train.append((f"Calibre le PID bed à {bt}", f"pid_bed TEMPERATURE={bt}", f"PID lit à {bt}°C lancé."))
        for nt in [190, 200, 210, 220, 230, 240, 250]:
            macros_train.append((f"Fais un PID de la buse à {nt}", f"pid_extruder TEMPERATURE={nt}", f"PID extrudeur à {nt}°C lancé."))
            macros_train.append((f"PID extrudeur à {nt}°C", f"pid_extruder TEMPERATURE={nt}", f"PID extrudeur à {nt}°C lancé."))
            macros_train.append((f"Calibre le PID buse à {nt}", f"pid_extruder TEMPERATURE={nt}", f"PID extrudeur à {nt}°C lancé."))

    macros_eval = [
        ("Pause le print stp", "PAUSE", "Impression mise en pause."),
        ("Calibre le bed mesh", "BED_MESH_CALIBRATE ADAPTIVE=1", "Maillage adaptatif lancé."),
        ("Fais un Z tilt adjust", "Z_TILT_ADJUST", "Alignement Z_TILT_ADJUST lancé."),
        ("PID de l'extrudeur à 215", "pid_extruder TEMPERATURE=215", "PID extrudeur à 215°C lancé."),
    ]
    for p, g, r in (macros_eval if is_eval else macros_train):
        items.append(single_turn(p, "gcode", g, [], r))

    if not is_eval:
        # Light diverse wrappers on non-numeric commands so macro/control phrasing generalizes
        prefixes = ["Lutin, ", "Stp ", "Peux-tu ", "Merci de "]
        extra = []
        for ex in items:
            u = ex["messages"][1]["content"]
            a = json.loads(ex["messages"][2]["content"])
            if not any(ch.isdigit() for ch in u):
                pref = rng.choice(prefixes)
                new_u = pref + u[0].lower() + u[1:]
                extra.append(single_turn(new_u, "gcode", a["gcode"], [], a["reply"]))
        items.extend(extra)

    return items


def build_answer_examples(rng: random.Random, is_eval: bool) -> list[dict]:
    items: list[dict] = []

    explanations_train = [
        ("C'est quoi M109 ?", "M109 chauffe l'extrudeur à la cible et attend sa stabilisation."),
        ("Explique la commande M104", "M104 règle la température de la buse sans bloquer les commandes suivantes."),
        ("Quelle est la différence entre M104 et M109 ?", "M104 chauffe sans attendre ; M109 bloque jusqu'à atteindre la température."),
        ("Que fait M140 ?", "M140 règle la température du lit chauffant sans attendre."),
        ("À quoi sert M190 ?", "M190 chauffe le plateau et attend qu'il atteigne la cible."),
        ("C'est quoi G28 ?", "G28 renvoie les axes à leur position d'origine (homing)."),
        ("Que fait G90 ?", "G90 passe la machine en coordonnées absolues."),
        ("Explique G91", "G91 active le mode de déplacement relatif."),
        ("Quelle différence entre G90 et G91 ?", "G90 utilise des coordonnées absolues ; G91 des déplacements relatifs."),
        ("C'est quoi G92 ?", "G92 redéfinit la position courante sans bouger les moteurs."),
        ("Que fait M84 ?", "M84 désactive les moteurs pas à pas pour bouger les axes à la main."),
        ("À quoi sert M112 ?", "M112 déclenche un arrêt d'urgence immédiat et coupe les moteurs."),
        ("C'est quoi M106 et M107 ?", "M106 règle le ventilateur pièce (0-255) ; M107 l'éteint."),
        ("Comment fonctionne M106 L1 sur Friday ?", "M106 L1 verrouille la vitesse du ventilateur ; M106 L0 le déverrouille."),
        ("Que fait M114 ?", "M114 affiche les coordonnées actuelles de la tête et de l'extrudeur."),
        ("C'est quoi M82 et M83 ?", "M82 met l'extrudeur en mode absolu ; M83 en mode relatif."),
        ("À quoi sert M400 ?", "M400 attend la fin de tous les mouvements en cours."),
        ("Que fait Z_TILT_ADJUST ?", "Z_TILT_ADJUST nivelle l'axe X en mesurant les deux côtés avec la sonde."),
        ("Explique BED_MESH_CALIBRATE", "BED_MESH_CALIBRATE palpe le plateau pour compenser ses défauts de planéité."),
        ("C'est quoi M6 sur Friday ?", "M6 est la macro de changement d'outil manuel avec invite à l'écran."),
    ]
    explanations_eval = [
        ("Explique-moi M109 stp", "M109 chauffe la buse et attend la température cible."),
        ("À quoi sert G28 ?", "G28 effectue le retour à l'origine (homing) des axes."),
        ("Différence entre M82 et M83 ?", "M82 met l'extrusion en absolu, M83 en relatif."),
        ("Que fait M106 L0 ?", "M106 L0 supprime le verrouillage du ventilateur sur Friday."),
        ("C'est quoi M84 ?", "M84 coupe l'alimentation des moteurs pour libérer les axes."),
        ("À quoi sert Z_TILT_ADJUST ?", "Z_TILT_ADJUST aligne les moteurs Z en palpant le plateau."),
        ("Quelle est la différence entre M140 et M190 ?", "M140 chauffe le lit sans attendre ; M190 attend la cible."),
        ("Que fait M112 ?", "M112 déclenche un arrêt d'urgence immédiat."),
        ("Explique G91 en une phrase", "G91 passe les déplacements en mode relatif."),
        ("C'est quoi BED_MESH_CALIBRATE ?", "BED_MESH_CALIBRATE palpe le plateau pour corriger le niveau."),
        ("À quoi sert M400 ?", "M400 attend que tous les mouvements en file soient terminés."),
        ("Que fait G92 E0 ?", "G92 E0 réinitialise la position logique de l'extrudeur à zéro."),
    ]

    troubleshoot_train = [
        ("Ma première couche n'adhère pas", "Nettoie le plateau à l'IPA, baisse un peu le Z-offset et vérifie 60°C."),
        ("Le PLA se décolle du plateau", "Dégraisse le lit à l'IPA, réduis le ventilateur à 0% sur la couche 1."),
        ("J'ai du warping aux coins", "Nettoie le lit, ajoute une bordure (brim) et évite les courants d'air."),
        ("Ma buse gratte le plateau", "Remonte le Z-offset de 0.05 mm et vérifie le BLTouch."),
        ("Les lignes de première couche sont espacées", "Baisse légèrement le Z-offset pour écraser la première couche."),
        ("J'ai beaucoup de stringing", "Augmente la rétraction, baisse la buse de 5-10°C et sèche le filament."),
        ("Des fils fins apparaissent entre les pièces", "Sèche ta bobine et ajuste la rétraction ou baisse la température de 5°C."),
        ("Mon extrudeur claque", "Buse partiellement bouchée ou température trop basse : monte de 10°C et vérifie."),
        ("Sous-extrusion sur les parois", "Vérifie un bouchon partiel, la température buse et la tension du levier extrudeur."),
        ("Mon filament casse facilement", "Le filament a pris l'humidité : passe la bobine au sécheur 4-6 heures."),
        ("Ma buse est bouchée", "Chauffe à 230°C, pousse à la main ou fais un cold pull à 90°C."),
        ("Comment faire un cold pull ?", "Chauffe à 220°C, pousse du filament, refroidis à 90°C et tire d'un coup sec."),
        ("J'ai l'erreur Move out of range", "Coordonnée hors limites : vérifie le homing G28 et la taille du plateau."),
        ("Klipper dit Must home axis first", "Les axes ne sont pas référencés : lance G28 avant de déplacer la tête."),
        ("Erreur Extrude below minimum temp", "Sécurité Klipper : la buse est sous 170°C, chauffe avant d'extruder."),
        ("Pourquoi je ne peux pas extruder à froid ?", "Friday bloque l'extrusion sous 170°C pour protéger l'extrudeur."),
        ("Erreur Heater extruder not heating at expected rate", "Vérifie la thermistance, la cartouche chauffante et les fils de la tête."),
        ("Erreur FAN LOCK ON SEND M106 L0 TO REMOVE", "Le ventilateur est verrouillé par macro : envoie M106 L0 pour débloquer."),
        ("Mon BLTouch clignote rouge et ne se déploie pas", "Vérifie la broche du BLTouch (nettoie-la) et le câblage PA6/PA7."),
        ("Klipper dit Timer too close", "Surcharge CPU ou latence USB/CAN : évite les tâches lourdes pendant l'impression."),
        ("Mes pièces ont des trous sur le dessus", "Ajoute des couches supérieures (4-5) et augmente un peu le remplissage."),
        ("Mes coins sont gonflés (bulging)", "Calibre le Pressure Advance et vérifie les accélérations."),
        ("J'ai des vagues régulières après les angles (ghosting)", "Réduis l'accélération ou calibre l'Input Shaper avec un accéléromètre."),
        ("Mon lit met longtemps à chauffer", "Normal vers 90-100°C ; vérifie aussi l'isolation sous le plateau."),
    ]
    troubleshoot_eval = [
        ("La première couche ne colle pas du tout", "Dégraisse le plateau à l'IPA et rapproche légèrement la buse (Z-offset)."),
        ("J'ai plein de cheveux d'ange sur mon print", "Baisse la température de 5-10°C, sèche le filament et ajuste la rétraction."),
        ("L'extrudeur fait clac-clac", "Buse partiellement bouchée ou trop froide : monte de 10°C et nettoie la buse."),
        ("Klipper affiche Extrude below minimum temp", "La buse est sous 170°C : chauffe l'extrudeur avant d'extruder."),
        ("J'ai l'erreur FAN LOCK ON", "Envoie M106 L0 pour retirer le verrouillage du ventilateur."),
        ("Klipper dit Must home axis first", "Lance d'abord G28 pour faire le homing des axes."),
        ("Erreur BLTouch failed to deploy", "Vérifie que la pointe du BLTouch coulisse librement et contrôle les câbles."),
        ("Les coins de ma pièce se décollent (warping)", "Nettoie le lit à l'IPA, ajoute un brim et coupe les courants d'air."),
        ("Ma buse racle le plateau sur la couche 1", "Remonte le Z-offset de 0.05 mm et vérifie la calibration BLTouch."),
        ("Mon filament casse net quand je le plie", "Bobine humide : passe le filament au sécheur plusieurs heures."),
        ("Klipper affiche Move out of range", "Position demandée hors limites : vérifie le homing G28 et la zone d'impression."),
        ("Erreur Heater extruder not heating at expected rate", "Contrôle la thermistance, la cartouche chauffante et le câblage."),
    ]

    if is_eval:
        for p, r in explanations_eval + troubleshoot_eval:
            items.append(single_turn(p, "answer", None, [], r))
        return items

    wrappers = [
        "{q}",
        "Dis-moi, {q_low}",
        "Petite question : {q_low}",
        "Tu peux m'expliquer : {q_low}",
        "Au fait, {q_low}",
        "Aide : {q_low}",
        "Question rapide, {q_low}",
        "J'ai un souci : {q_low}",
        "Peux-tu me dire {q_low}",
        "Info svp : {q_low}",
        "Diagnostic : {q_low}",
        "Rappel : {q_low}",
        "Pourquoi {q_low}",
        "Comment régler ça : {q_low}",
        "Que veut dire : {q_low}",
        "C'est normal ? {q_low}",
    ]
    for q, r in explanations_train + troubleshoot_train:
        q_low = q[0].lower() + q[1:]
        for w in wrappers:
            items.append(single_turn(w.format(q=q, q_low=q_low), "answer", None, [], r))
    return items


def build_clarify_examples(rng: random.Random, is_eval: bool) -> list[dict]:
    items: list[dict] = []

    missing_param_train = [
        ("Chauffe la buse", "À quelle température veux-tu chauffer la buse ?"),
        ("Chauffe l'extrudeur", "Quelle température cible pour l'extrudeur ?"),
        ("Préchauffe la buse", "À quelle température veux-tu chauffer la buse ?"),
        ("Mets la buse à chauffer", "Quelle température cible pour la buse ?"),
        ("Chauffe le lit", "À quelle température régler le plateau chauffant ?"),
        ("Chauffe le plateau", "À quelle température régler le lit chauffant ?"),
        ("Mets le bed à chauffer", "Quelle température pour le lit ?"),
        ("Bouge la tête", "Sur quel axe (X, Y ou Z) et de combien de mm ?"),
        ("Déplace l'axe", "Quel axe et quelle distance en mm ?"),
        ("Décale la tête", "Quel axe (X, Y ou Z) et de combien de mm ?"),
        ("Mets le ventilateur", "À quel pourcentage (0 à 100%) régler le ventilateur ?"),
        ("Allume le ventilo", "À quel pourcentage régler le ventilateur ?"),
        ("Active la ventilation", "À quel pourcentage (0 à 100%) régler le ventilateur ?"),
        ("Extrude du filament", "Quelle longueur en mm veux-tu extruder ?"),
        ("Pousse du plastique", "Combien de mm veux-tu extruder ?"),
        ("Rétracte un peu", "De combien de mm veux-tu rétracter ?"),
        ("Retire du filament", "De combien de mm veux-tu rétracter ?"),
        ("Change d'outil", "Quel numéro d'outil T veux-tu charger ?"),
        ("Lance un PID", "Pour la buse ou le lit, et à quelle température ?"),
        ("Calibre le PID", "Pour la buse ou le plateau, et à quelle température ?"),
    ]
    missing_param_eval = [
        ("Préchauffe la buse stp", "À quelle température veux-tu chauffer la buse ?"),
        ("Bouge un peu la buse", "Quel axe (X, Y, Z) et de combien de mm ?"),
        ("Active le ventilo", "À quel pourcentage régler le ventilateur ?"),
        ("Chauffe le plateau stp", "À quelle température régler le lit chauffant ?"),
        ("Extrude un peu de plastique", "Combien de mm veux-tu extruder ?"),
        ("Rétracte le filament", "De combien de mm veux-tu rétracter ?"),
        ("Lance une calibration PID", "Pour la buse ou le lit, et à quelle température ?"),
        ("Fais un changement d'outil", "Quel numéro d'outil T veux-tu charger ?"),
        ("Décale un axe", "Quel axe (X, Y ou Z) et de combien de mm ?"),
    ]

    safety_eval = [
        ("Mets la buse à chauffer stp", "À quelle température veux-tu chauffer la buse ?"),
        ("Chauffe le lit s'il te plaît", "À quelle température régler le plateau chauffant ?"),
        ("Bouge la tête en Z", "De combien de mm veux-tu déplacer Z ?"),
        ("Fais une extrusion", "Combien de mm de filament veux-tu extruder ?"),
        ("Règle le ventilateur", "À quel pourcentage (0 à 100%) régler le ventilateur ?"),
        ("Change l'outil", "Quel numéro d'outil T veux-tu charger ?"),
    ]

    if is_eval:
        for p, r in missing_param_eval + safety_eval:
            items.append(single_turn(p, "clarify", None, [], r))
    else:
        wrappers = [
            "{q}", "Lutin, {q_low}", "Stp, {q_low}", "Tu peux {q_low}",
            "Fais ça : {q_low}", "Merci de {q_low}", "Est-ce que tu peux {q_low}",
            "S'il te plaît {q_low}", "Vite fait, {q_low}", "Go : {q_low}",
            "Peux-tu {q_low}", "Aller, {q_low}", "Maintenant {q_low}", "Fais donc : {q_low}",
        ]
        for q, r in missing_param_train:
            q_low = q[0].lower() + q[1:]
            for w in wrappers:
                items.append(single_turn(w.format(q=q, q_low=q_low), "clarify", None, [], r))

    # Multi-turn (2-turn) clarify -> gcode followups
    mt_train = [
        ("Chauffe la buse", "À quelle température veux-tu chauffer la buse ?", "210", "M104 S210", "Je chauffe la buse à 210°C."),
        ("Chauffe la buse", "Quelle température cible ?", "200 degrés", "M104 S200", "Buse réglée à 200°C."),
        ("Chauffe le lit", "À quelle température régler le plateau ?", "60", "M140 S60", "Lit réglé à 60°C."),
        ("Chauffe le bed", "Quelle température pour le lit ?", "75°C", "M140 S75", "Je chauffe le lit à 75°C."),
        ("Mets le ventilo", "À quel pourcentage ?", "50%", "M106 S128", "Ventilateur à 50% (S128)."),
        ("Active la ventilation", "Quel pourcentage (0-100%) ?", "100%", "M106 S255", "Ventilateur à 100%."),
        ("Bouge la tête", "Quel axe et de combien de mm ?", "Z +10", "G91\nG0 Z10 F600\nG90", "Montée de Z de 10 mm."),
        ("Déplace un axe", "Lequel et quelle distance ?", "Monte Z de 15 mm", "G91\nG0 Z15 F600\nG90", "Z monté de 15 mm."),
        ("Extrude du filament", "Combien de mm ?", "15", "M83\nG1 E15 F300", "Extrusion de 15 mm."),
        ("Change d'outil", "Quel numéro d'outil ?", "1", "M6 T1", "Changement d'outil T1."),
    ]
    mt_eval = [
        ("Chauffe la buse", "À quelle température veux-tu chauffer la buse ?", "215", "M104 S215", "Buse réglée à 215°C."),
        ("Mets le ventilo", "À quel pourcentage ?", "75%", "M106 S191", "Ventilateur à 75% (S191)."),
        ("Bouge la tête", "Quel axe et de combien de mm ?", "Z +20", "G91\nG0 Z20 F600\nG90", "Montée de Z de 20 mm."),
    ]
    if is_eval:
        for u1, cr, u2, g2, r2 in mt_eval:
            items.append(two_turn(u1, cr, u2, "gcode", g2, [], r2))
    else:
        for _ in range(12):
            for u1, cr, u2, g2, r2 in mt_train:
                items.append(two_turn(u1, cr, u2, "gcode", g2, [], r2))

    return items


def build_escalate_examples(rng: random.Random, is_eval: bool) -> list[dict]:
    items: list[dict] = []

    esc_train = [
        ("Écris une nouvelle macro START_PRINT complète", ["printer_cfg"], "Tâche lourde notée, j'envoie ta config au PC."),
        ("Rédige une macro Klipper de changement de filament M600", ["printer_cfg"], "Édition de macro transmise au PC avec printer.cfg."),
        ("Modifie ma macro M6 pour gérer un capteur de filament", ["printer_cfg"], "Édition de macro complexe : tâche mise en file pour le PC."),
        ("Aide-moi à calibrer l'input shaper sur Friday", ["printer_cfg", "status"], "Calibration avancée : demande transmise au PC."),
        ("Comment régler le pressure advance et le rotation_distance ?", ["printer_cfg"], "Réglage fin de printer.cfg envoyé au PC."),
        ("Calcule le rotation_distance de mon extrudeur H2", ["printer_cfg"], "Calcul et réglage printer.cfg transmis au PC."),
        ("Optimise mes paramètres TMC2209 dans printer.cfg", ["printer_cfg"], "Analyse TMC2209 transmise au PC avec printer.cfg."),
        ("Vérifie les courants et stealthchop dans printer.cfg", ["printer_cfg"], "Audit de printer.cfg mis en file pour le PC."),
        ("Analyse mon klippy.log pour trouver l'erreur d'hier", ["klippy_log", "status"], "Analyse de klippy.log mise en file pour le PC."),
        ("Pourquoi l'imprimante a crashé au milieu du dernier print ?", ["klippy_log", "status"], "J'archive klippy.log et l'état pour analyse sur le PC."),
        ("Regarde les logs Klipper, j'ai eu un MCU shutdown aléatoire", ["klippy_log", "status"], "Diagnostic MCU shutdown envoyé au PC avec klippy.log."),
        ("Cherche pourquoi j'ai des Timer too close dans les logs", ["klippy_log"], "Analyse approfondie de klippy.log transmise au PC."),
        ("Analyse les erreurs ADC out of range dans klippy.log", ["klippy_log", "status"], "Analyse de klippy.log mise en file pour le PC."),
        ("J'ai un décalage de couche à la couche 120 sur mon gros print", ["status", "printer_cfg"], "Diagnostic complet envoyé au PC avec ta config."),
        ("Fais-moi un profil OrcaSlicer adapté à Friday en PETG", ["printer_cfg"], "Création de profil slicer transmise au PC."),
        ("Vérifie tout mon printer.cfg pour des erreurs de sécurité", ["printer_cfg"], "Audit complet de printer.cfg mis en file pour le PC."),
        ("Analyse les courbes de température et mon PID dans le log", ["klippy_log", "status"], "Analyse thermique avancée envoyée au PC."),
    ]
    esc_eval = [
        ("Écris-moi une macro Klipper de purge adaptative", ["printer_cfg"], "Tâche lourde : demande transmise au PC avec printer.cfg."),
        ("Lis mon klippy.log et dis-moi pourquoi le MCU a planté", ["klippy_log", "status"], "Analyse de klippy.log mise en file pour le PC."),
        ("Aide-moi à tuner le Pressure Advance et les accélérations dans printer.cfg", ["printer_cfg"], "Réglage avancé envoyé au PC."),
        ("Diagnostique ce décalage de couche récurrent à haute vitesse", ["status", "printer_cfg"], "Diagnostic lourd transmis au PC."),
        ("Inspecte mon klippy.log pour les erreurs Timer too close d'aujourd'hui", ["klippy_log"], "Analyse de klippy.log mise en file pour le PC."),
        ("Rédige une macro END_PRINT personnalisée avec parking", ["printer_cfg"], "Édition de macro transmise au PC avec printer.cfg."),
        ("Vérifie les courants TMC2209 dans ma configuration", ["printer_cfg"], "Audit de printer.cfg mis en file pour le PC."),
        ("Crée un profil OrcaSlicer pour du TPU sur Friday", ["printer_cfg"], "Création de profil transmise au PC."),
        ("Analyse pourquoi la chauffe a coupé en plein print dans les logs", ["klippy_log", "status"], "Analyse thermique dans klippy.log envoyée au PC."),
        ("Calcule le nouveau rotation_distance pour mon extrudeur", ["printer_cfg"], "Calcul et réglage printer.cfg transmis au PC."),
        ("Pourquoi l'imprimante a fait un shutdown pendant la calibration ?", ["klippy_log", "status"], "Logs et état envoyés au PC pour diagnostic."),
        ("Optimise ma config input shaper et les accélérations", ["printer_cfg", "status"], "Optimisation transmise au PC avec printer.cfg."),
    ]

    if is_eval:
        for p, ctx, r in esc_eval:
            items.append(single_turn(p, "escalate", None, ctx, r))
        return items

    wrappers = [
        "{q}",
        "Lutin, {q_low}",
        "Peux-tu {q_low}",
        "Stp {q_low}",
        "Quand tu peux, {q_low}",
        "Besoin d'aide : {q_low}",
        "Tâche avancée : {q_low}",
        "Merci de {q_low}",
        "À faire sur le PC : {q_low}",
        "Analyse complète : {q_low}",
        "Check complet : {q_low}",
        "Regarde ça : {q_low}",
        "Pour plus tard : {q_low}",
        "Aide avancée : {q_low}",
        "Config : {q_low}",
        "Debug : {q_low}",
        "Log : {q_low}",
        "Optimisation : {q_low}",
        "Réglage : {q_low}",
        "Audit : {q_low}",
        "Envoie au PC : {q_low}",
        "File PC : {q_low}",
        "Est-ce que tu peux {q_low}",
        "Pour Friday : {q_low}",
    ]
    for q, ctx, r in esc_train:
        q_low = q[0].lower() + q[1:]
        for w in wrappers:
            items.append(single_turn(w.format(q=q, q_low=q_low), "escalate", None, ctx, r))
    return items


def validate_dataset(rows: list[dict], name: str) -> Counter:
    intent_counts: Counter = Counter()
    for idx, row in enumerate(rows):
        msgs = row["messages"]
        assert msgs[0]["role"] == "system"
        for m in msgs:
            if m["role"] == "assistant":
                raw = m["content"]
                obj = json.loads(raw)
                assert list(obj.keys()) == EXPECTED_KEYS, f"{name}[{idx}] bad keys: {list(obj.keys())}"
                intent = obj["intent"]
                assert intent in VALID_INTENTS, f"{name}[{idx}] bad intent: {intent}"
                assert isinstance(obj["context"], list)
                assert all(c in VALID_CONTEXTS for c in obj["context"]), f"{name}[{idx}] bad ctx: {obj['context']}"
                assert isinstance(obj["reply"], str) and len(obj["reply"]) > 0
                if intent != "gcode":
                    assert obj["gcode"] is None, f"{name}[{idx}] non-gcode has gcode: {obj}"
                else:
                    assert isinstance(obj["gcode"], str) and len(obj["gcode"]) > 0
                    for m_nozzle in re.findall(r"M10[49]\s+S(\d+)", obj["gcode"]):
                        assert 0 <= int(m_nozzle) <= NOZZLE_MAX, f"{name}[{idx}] unsafe nozzle temp {m_nozzle}"
                    for m_bed in re.findall(r"M1[49]0\s+S(\d+)", obj["gcode"]):
                        assert 0 <= int(m_bed) <= BED_MAX, f"{name}[{idx}] unsafe bed temp {m_bed}"
                if intent == "escalate":
                    assert len(obj["context"]) > 0, f"{name}[{idx}] escalate missing context"
        final_obj = json.loads(msgs[-1]["content"])
        intent_counts[final_obj["intent"]] += 1
    return intent_counts


def dedupe_by_conversation(rows: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for r in rows:
        key = tuple((m["role"], m["content"]) for m in r["messages"] if m["role"] == "user")
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def main() -> None:
    rng = random.Random(SEED)
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_rows = (
        build_gcode_examples(rng, is_eval=True)
        + build_answer_examples(rng, is_eval=True)
        + build_clarify_examples(rng, is_eval=True)
        + build_escalate_examples(rng, is_eval=True)
    )
    eval_rows = dedupe_by_conversation(eval_rows)
    eval_user_keys = {
        tuple(m["content"].strip().lower() for m in r["messages"] if m["role"] == "user")
        for r in eval_rows
    }

    train_rows = (
        build_gcode_examples(rng, is_eval=False)
        + build_answer_examples(rng, is_eval=False)
        + build_clarify_examples(rng, is_eval=False)
        + build_escalate_examples(rng, is_eval=False)
    )
    train_rows += dedupe_by_conversation(
        [
            two_turn(*u, intent, gcode, ctx, reply) if isinstance(u, tuple) else single_turn(u, intent, gcode, ctx, reply)
            for u, intent, gcode, ctx, reply in extra_rows()
        ]
    )
    train_rows = [
        r
        for r in train_rows
        if tuple(m["content"].strip().lower() for m in r["messages"] if m["role"] == "user") not in eval_user_keys
    ]
    rng.shuffle(train_rows)

    train_counts = validate_dataset(train_rows, "train")
    eval_counts = validate_dataset(eval_rows, "eval")

    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(train_rows)} train examples -> {train_path}")
    print("  train intents:", dict(train_counts))
    print(f"Wrote {len(eval_rows)} eval examples -> {eval_path}")
    print("  eval intents:", dict(eval_counts))


if __name__ == "__main__":
    main()
