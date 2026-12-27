#!/usr/bin/env python3
"""Targeted v5.1 training examples for observed real-user failure modes."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from action_schema import V5_SYSTEM_PROMPT, render_action


def _row(user_text: str, action: dict[str, Any]) -> dict[str, Any]:
    render_action(action)  # validate schema at generation time
    return {
        "messages": [
            {"role": "system", "content": V5_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": json.dumps(action, ensure_ascii=False, separators=(",", ":"))},
        ]
    }


def get_extra_v5_rows() -> list[dict[str, Any]]:
    rng = random.Random(2026)
    rows: list[dict[str, Any]] = []

    # 1. Absolute Z / X / Y vs Relative Z / X / Y contrast (~180 rows)
    abs_z_vals = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80, 100, 120, 150, 180, 200]
    abs_z_tpls = [
        "mets toi en Z {z}",
        "mets-toi à Z {z}",
        "va en Z {z}",
        "va à Z={z}",
        "positionne Z à {z}",
        "positionne Z à {z} mm",
        "déplace Z à la position {z}",
        "Z{z}",
        "Z {z}",
        "move Z to {z}",
        "go to Z {z}",
        "set Z to {z} mm",
    ]
    for z in abs_z_vals:
        for tpl in rng.sample(abs_z_tpls, 7):
            rows.append(_row(tpl.format(z=z), {"a": "move_z", "z": z}))

    for x in [0, 10, 30, 50, 90, 100, 120, 150, 180, 200]:
        for tpl in ["mets X à {x}", "va en X {x}", "positionne X à {x}", "move X to {x}"]:
            rows.append(_row(tpl.format(x=x), {"a": "move_x", "x": x}))

    for y in [0, 20, 50, 80, 100, 140, 180, 200]:
        for tpl in ["mets Y à {y}", "va en Y {y}", "positionne Y à {y}", "move Y to {y}"]:
            rows.append(_row(tpl.format(y=y), {"a": "move_y", "y": y}))

    rel_z_tpls = [
        ("monte Z de {d} mm", 1),
        ("lève Z de {d}", 1),
        ("remonte Z de {d} mm", 1),
        ("raise Z by {d} mm", 1),
        ("descends Z de {d} mm", -1),
        ("baisse Z de {d}", -1),
        ("lower Z by {d} mm", -1),
    ]
    for d in [2, 5, 10, 15, 20, 30, 50]:
        for tpl, sign in rng.sample(rel_z_tpls, 4):
            rows.append(_row(tpl.format(d=d), {"a": "move", "ax": "z", "mm": sign * d}))

    # 2. 3D Absolute move_xyz (~110 rows)
    coords_3d = [
        (0, 0, 100), (0, 0, 50), (0, 0, 20), (10, 10, 30), (20, 20, 80),
        (50, 50, 25), (90, 140, 30), (100, 100, 50), (100, 100, 100),
        (110, 110, 10), (150, 120, 40), (180, 180, 60), (200, 100, 120),
        (15, 190, 45), (80, 60, 150),
    ]
    tpls_3d = [
        "va en {x} {y} {z}",
        "bouge en {x} {y} {z}",
        "déplace la tête en {x} {y} {z}",
        "mets toi en {x} {y} {z}",
        "va aux coordonnées {x} {y} {z}",
        "X{x} Y{y} Z{z}",
        "X {x} Y {y} Z {z}",
        "va à X={x} Y={y} Z={z}",
        "move to {x} {y} {z}",
        "go to {x}, {y}, {z}",
        "move head to X{x} Y{y} Z{z}",
    ]
    for x, y, z in coords_3d:
        for tpl in rng.sample(tpls_3d, 7):
            rows.append(_row(tpl.format(x=x, y=y, z=z), {"a": "move_xyz", "x": x, "y": y, "z": z}))

    # 3. Compound 2-step seq commands (~130 rows)
    seq_home_xyz_tpls = [
        "home et va en {x} {y} {z}",
        "fais un home puis déplace en {x} {y} {z}",
        "mets aux origines et va en {x} {y} {z}",
        "salut lutin, fais un home de Friday et va en {x} {y} {z}",
        "home friday et bouge en X{x} Y{y} Z{z}",
        "home and move to {x} {y} {z}",
        "home printer then go to {x} {y} {z}",
    ]
    for x, y, z in [(0, 0, 50), (0, 0, 100), (50, 50, 30), (90, 140, 20), (100, 100, 50), (100, 100, 100), (10, 20, 80)]:
        for tpl in rng.sample(seq_home_xyz_tpls, 5):
            rows.append(_row(tpl.format(x=x, y=y, z=z), {"a": "seq", "s": [{"a": "home"}, {"a": "move_xyz", "x": x, "y": y, "z": z}]}))

    for x, y in [(0, 0), (100, 100), (90, 140), (10, 200)]:
        rows.append(_row(f"home et va au point {x} {y}", {"a": "seq", "s": [{"a": "home"}, {"a": "move_xy", "x": x, "y": y}]}))
        rows.append(_row(f"fais G28 puis va en X{x} Y{y}", {"a": "seq", "s": [{"a": "home"}, {"a": "move_xy", "x": x, "y": y}]}))

    for z in [20, 50, 100, 150]:
        rows.append(_row(f"home et mets Z à {z}", {"a": "seq", "s": [{"a": "home"}, {"a": "move_z", "z": z}]}))
        rows.append(_row(f"fais un homing puis monte Z à {z} mm", {"a": "seq", "s": [{"a": "home"}, {"a": "move_z", "z": z}]}))

    for p_txt in [
        "coupe chauffes et moteurs",
        "coupe toutes les chauffes et coupe les moteurs",
        "éteins les chauffes et libère les moteurs",
        "arrête la chauffe et désactive les steppers",
        "turn off heaters and motors",
        "cool down and disable steppers",
    ]:
        rows.append(_row(p_txt, {"a": "seq", "s": [{"a": "temps", "n": 0, "b": 0}, {"a": "cmd", "id": "motors_off"}]}))

    for p_txt in [
        "home et fais un Z tilt",
        "fais les origines puis Z_TILT_ADJUST",
        "home then align Z tilt",
    ]:
        rows.append(_row(p_txt, {"a": "seq", "s": [{"a": "home"}, {"a": "cmd", "id": "z_tilt"}]}))

    for p_txt in [
        "home et lance un bed mesh",
        "fais G28 puis palpe le plateau",
        "home then run adaptive bed mesh",
    ]:
        rows.append(_row(p_txt, {"a": "seq", "s": [{"a": "home"}, {"a": "cmd", "id": "bed_mesh"}]}))

    for pct in [30, 50, 75, 100]:
        rows.append(_row(f"déverrouille le ventilo et mets-le à {pct}%", {"a": "seq", "s": [{"a": "fan_lock", "l": 0}, {"a": "fan", "p": pct}]}))
        rows.append(_row(f"enlève le fan lock et mets {pct}%", {"a": "seq", "s": [{"a": "fan_lock", "l": 0}, {"a": "fan", "p": pct}]}))

    # 4. Direct material preheat presets (~40 rows)
    mat_presets = [
        ("PLA", 205, 60, ["préchauffe le PLA", "prechauffe pla", "chauffe pour du PLA", "mets les températures PLA", "preheat PLA", "les 2, pour le preset pla", "preset PLA stp"]),
        ("PETG", 235, 80, ["préchauffe le PETG", "prechauffe petg", "chauffe pour du PETG", "preset PETG", "preheat PETG"]),
        ("ABS", 250, 95, ["préchauffe l'ABS", "chauffe pour ABS", "preset ABS", "preheat ABS"]),
        ("TPU", 220, 50, ["préchauffe le TPU", "chauffe pour du TPU", "preset TPU", "preheat TPU"]),
    ]
    for _mat, n, b, phrases in mat_presets:
        for ph in phrases:
            rows.append(_row(ph, {"a": "temps", "n": n, "b": b}))

    # 5. Heating-fault & common FAQ routing (~50 rows)
    thermistor_qs = [
        "pourquoi la buse ne chauffe pas ?",
        "pourquoi ma buse ne chauffe plus ?",
        "la buse reste froide quand je lance la chauffe",
        "l'extrudeur ne monte pas en température",
        "mon lit chauffant ne chauffe pas, pourquoi ?",
        "la température de la buse affiche -15 ou reste à zéro",
        "why isn't the nozzle heating?",
        "nozzle won't heat up, what should I check?",
    ]
    for q in thermistor_qs:
        rows.append(_row(q, {"a": "faq", "id": "faq_thermistor"}))

    for q in [
        "pourquoi l'extrudeur refuse d'extruder à froid ?",
        "extrudeur bloqué sous 170 degrés pourquoi ?",
        "pourquoi je ne peux pas extruder à 25°C ?",
    ]:
        rows.append(_row(q, {"a": "faq", "id": "faq_min_extrude"}))

    for q in [
        "pourquoi Klipper bloque mon déplacement avant G28 ?",
        "must home axis first c'est quoi ?",
    ]:
        rows.append(_row(q, {"a": "faq", "id": "faq_not_homed"}))

    # 6. Generalized speech repairs / self-corrections (~50 rows)
    repairs: list[tuple[str, dict[str, Any]]] = [
        ("chauffe la buse à 190 non plutôt 215", {"a": "nozzle", "t": 215}),
        ("mets la buse à 210 euh non 195 degrés", {"a": "nozzle", "t": 195}),
        ("règle le lit à 50 non mets 65", {"a": "bed", "t": 65}),
        ("plateau à 80 non plutôt 60 degrés", {"a": "bed", "t": 60}),
        ("monte Z de 5 non 15 mm", {"a": "move", "ax": "z", "mm": 15}),
        ("descends Z de 10 euh non 25 mm", {"a": "move", "ax": "z", "mm": -25}),
        ("extrude 10 mm non rétracte 5 mm", {"a": "extrude", "mm": -5}),
        ("mets le ventilo à 50% non finalement 80%", {"a": "fan", "p": 80}),
        ("home Y non fais un homing complet", {"a": "home"}),
        ("coupe la chauffe... non mets juste en pause", {"a": "cmd", "id": "pause"}),
        ("annule le print... euh non laisse en pause", {"a": "cmd", "id": "pause"}),
        ("va en X50 Y50 non va en 100 100 40", {"a": "move_xyz", "x": 100, "y": 100, "z": 40}),
    ]
    for q, act in repairs:
        rows.append(_row(q, act))

    # 7. Spoken French numbers (~40 rows)
    spoken: list[tuple[str, dict[str, Any]]] = [
        ("chauffe la buse à cent quatre-vingts degrés", {"a": "nozzle", "t": 180}),
        ("mets la buse à deux cents degrés", {"a": "nozzle", "t": 200}),
        ("règle l'extrudeur à deux cent cinq", {"a": "nozzle", "t": 205}),
        ("chauffe l'extrudeur à deux cent quinze degrés", {"a": "nozzle", "t": 215}),
        ("buse à deux cent trente degrés", {"a": "nozzle", "t": 230}),
        ("mets le lit à soixante degrés", {"a": "bed", "t": 60}),
        ("chauffe le plateau à soixante-dix", {"a": "bed", "t": 70}),
        ("plateau à quatre-vingts degrés", {"a": "bed", "t": 80}),
        ("règle le bed à quatre-vingt-cinq", {"a": "bed", "t": 85}),
        ("monte Z à cent millimètres", {"a": "move_z", "z": 100}),
        ("mets toi en Z cinquante", {"a": "move_z", "z": 50}),
        ("extrude dix millimètres", {"a": "extrude", "mm": 10}),
        ("rétracte cinq millimètres", {"a": "extrude", "mm": -5}),
        ("mets le ventilo à trente pour cent", {"a": "fan", "p": 30}),
        ("ventilation à soixante-quinze pour cent", {"a": "fan", "p": 75}),
    ]
    for q, act in spoken:
        rows.append(_row(q, act))

    # Anti-leakage guard: never overlap eval.jsonl or adversarial_eval.py
    root = Path(__file__).resolve().parent
    eval_prompts = set()
    for ln in (root / "data" / "eval.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            for m in json.loads(ln)["messages"]:
                if m["role"] == "user":
                    eval_prompts.add(m["content"].strip().lower())

    import sys
    sys.path.insert(0, str(root.parent / "demo"))
    from adversarial_eval import ADVERSARIAL_PROMPTS
    for item in ADVERSARIAL_PROMPTS:
        eval_prompts.add(item["u"].strip().lower())

    filtered = [r for r in rows if r["messages"][1]["content"].strip().lower() not in eval_prompts]
    removed = len(rows) - len(filtered)
    if removed:
        print(f"Anti-leakage filtered {removed} overlapping prompts.")
    rng.shuffle(filtered)
    return filtered


if __name__ == "__main__":
    r = get_extra_v5_rows()
    print(f"extra_v5_examples: {len(r)} valid rows (0 leakage)")
