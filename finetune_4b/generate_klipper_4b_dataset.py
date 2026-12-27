#!/usr/bin/env python3
"""Generate French/Franglais Klipper macro-authoring & interactive multi-turn troubleshooting dataset for Qwen3-4B QLoRA."""

from __future__ import annotations

import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "Tu es Lutin Expert (Tier-2 PC), assistant Klipper spécialisé pour l'imprimante 3D Friday "
    "(Anet AM8 rebuild, BTT CB1, TMC2209 sensorless X/Y, BLTouch safe_z_home 90,140, "
    "Z_TILT_ADJUST, BED_MESH_CALIBRATE ADAPTIVE=1, M106 verrouillable L0/L1, changeur d'outil M6 T0..T3, "
    "limites buse 270°C / min_extrude_temp 170°C / lit 100°C). "
    "Réponds en français concis et précis. En dépannage, pose des questions ciblées pour isoler la panne "
    "avant de conclure ; en écriture de macros, fournis du Jinja2 Klipper valide sans inventer de paramètres."
)

# Single-turn macro & Klipper knowledge: (family, user_prompt, assistant_reply)
SINGLE_FAMILIES: list[tuple[str, str, str]] = [
    (
        "macro_load_filament",
        "Écris une macro Klipper LOAD_FILAMENT pour Friday avec vérification de température minimum et vitesse lente.",
        """Voici une macro `LOAD_FILAMENT` sûre pour Friday (respecte `min_extrude_temp: 170` et utilise `M83` relatif) :

```ini
[gcode_macro LOAD_FILAMENT]
description: Charge le filament à chaud avec purge contrôlée
gcode:
  {% set temp = params.TEMP|default(210)|int %}
  {% set len = params.LEN|default(60)|float %}
  {% if printer.extruder.temperature < 170 %}
    RESPOND MSG="Buse sous 170°C, chauffe à {temp}°C..."
    M109 S{temp}
  {% endif %}
  SAVE_GCODE_STATE NAME=load_state
  M83
  G1 E{len} F300
  G1 E15 F150
  RESTORE_GCODE_STATE NAME=load_state
```""",
    ),
    (
        "macro_load_filament",
        "Peux-tu me faire une macro UNLOAD_FILAMENT pour retirer le filament sans boucher la buse ?",
        """Voici `UNLOAD_FILAMENT` avec pointe rapide puis rétraction hors zone chaude :

```ini
[gcode_macro UNLOAD_FILAMENT]
description: Décharge le filament proprement (ramming + rétraction)
gcode:
  {% set temp = params.TEMP|default(210)|int %}
  {% if printer.extruder.temperature < 170 %}
    M109 S{temp}
  {% endif %}
  SAVE_GCODE_STATE NAME=unload_state
  M83
  G1 E5 F300
  G1 E-15 F1800
  G4 P500
  G1 E-65 F900
  RESTORE_GCODE_STATE NAME=unload_state
```""",
    ),
    (
        "macro_park",
        "Crée une macro PARK_HEAD qui gare la tête en X10 Y210 et monte Z de 15 mm sans dépasser position_max.",
        """Utilise `printer.toolhead` pour vérifier le homing et borner Z à `axis_maximum.z` :

```ini
[gcode_macro PARK_HEAD]
description: Gare la tête proprement à l'arrière gauche
gcode:
  {% if "xyz" not in printer.toolhead.homed_axes %}
    RESPOND TYPE=error MSG="Axes non homés : lance G28 d'abord."
  {% else %}
    {% set max_z = printer.toolhead.axis_maximum.z|float %}
    {% set cur_z = printer.toolhead.position.z|float %}
    {% set z_hop = [15.0, max_z - cur_z]|min %}
    SAVE_GCODE_STATE NAME=park_state
    G91
    {% if z_hop > 0 %}
      G0 Z{z_hop|round(2)} F600
    {% endif %}
    G90
    G0 X10 Y210 F6000
    RESTORE_GCODE_STATE NAME=park_state
  {% endif %}
```""",
    ),
    (
        "sensorless_limits",
        "Je veux une macro qui fait G28 X (sensorless) puis avance en X+ avec G1 jusqu'à taper le bord opposé et me donner la longueur de l'axe.",
        """En Klipper standard, **une macro G-code ne peut pas faire ça directement** :
1. `G1` ignore les déclenchements StallGuard (`diag_pin`) et refuse de dépasser `position_max`.
2. `G28` ne peut palper que dans le sens configuré (`homing_positive_dir: false` sur Friday, donc vers X-).
3. Il n'existe pas de paramètre `G1 X300 STOP_ON_STALL=1` dans Klipper.

**Solutions réelles :**
- **Méthode propre (`klippy/extras/axis_measure.py`) :** écrire un module Python Klipper qui appelle `phoming.probing_move()` avec un second endstop virtuel `tmc2209_stepper_x:virtual_endstop` en direction positive, puis expose `MEASURE_AXIS_LENGTH AXIS=X`.
- **Méthode manuelle :** `G28 X`, déplace par petits pas (`G91` / `G0 X10`) prudemment jusqu'à la butée et lis `M114`.""",
    ),
    (
        "sensorless_macro",
        "Écris une macro HOME_X_SAFE qui baisse le courant TMC2209 à 0.45A pendant le homing X puis remet 0.8A.",
        """```ini
[gcode_macro HOME_X_SAFE]
gcode:
  {% set run_cur = printer.configfile.settings['tmc2209 stepper_x'].run_current|float %}
  SET_TMC_CURRENT STEPPER=stepper_x CURRENT=0.45
  G4 P2000
  G28 X
  G91
  G0 X5 F1200
  G90
  SET_TMC_CURRENT STEPPER=stepper_x CURRENT={run_cur}
```""",
    ),
    (
        "friday_fan_lock",
        "Explique comment fonctionne le verrouillage M106 sur Friday et comment forcer le ventilo à 50% malgré un verrou actif.",
        """Sur Friday, `M106` gère un verrou (`L1` verrouille, `L0` déverrouille). Si le verrou est actif, Klipper répond `FAN LOCK ON SEND M106 L0 TO REMOVE`.
Pour déverrouiller puis régler à 50% (`S128`) :
```gcode
M106 L0
M106 S128
```
Ou en une ligne : `M106 S128 L0`.""",
    ),
    (
        "friday_m6",
        "Écris une macro POST_TOOLCHANGE qui attend après M6 T1 puis purge 20 mm si la buse est >= 190°C.",
        """```ini
[gcode_macro POST_TOOLCHANGE]
gcode:
  {% set tool = params.T|default(0)|int %}
  M6 T{tool}
  {% if printer.extruder.temperature >= 190 %}
    SAVE_GCODE_STATE NAME=purge_t
    M83
    G1 E20 F240
    RESTORE_GCODE_STATE NAME=purge_t
  {% else %}
    RESPOND TYPE=error MSG="Buse < 190°C : purge ignorée."
  {% endif %}
```""",
    ),
    (
        "macro_preheat",
        "Écris une macro HEAT_SOAK_PLA qui chauffe le lit à 60°C, attend, fait Z_TILT_ADJUST puis BED_MESH_CALIBRATE ADAPTIVE=1.",
        """```ini
[gcode_macro HEAT_SOAK_PLA]
description: Préchauffe PLA + alignement Z + mesh adaptatif
gcode:
  M140 S60
  M104 S150
  G28
  M190 S60
  G4 P60000
  Z_TILT_ADJUST
  G28 Z
  BED_MESH_CALIBRATE ADAPTIVE=1
```""",
    ),
    (
        "diag_klippy_log",
        "klippy.log affiche 'Move exceeds maximum extrusion (2.450mm^2 vs 0.640mm^2)'. D'où ça vient et comment corriger ?",
        """Klipper bloque une extrusion trop grande sur un seul `G1` (`max_extrude_cross_section`, défaut ~0.64 mm²).
Causes fréquentes : `G92 E0` oublié avant purge en mode absolu `M82`, ou `M83` manquant dans une macro.
**Fix recommandé :** ajoute `M83` + `SAVE_GCODE_STATE`/`RESTORE_GCODE_STATE` dans tes macros.""",
    ),
    (
        "klipper_extra",
        "Donne un squelette minimal de module Python klippy/extras/hello_friday.py pour enregistrer une commande G-code GCODE_HELLO.",
        """```python
class HelloFriday:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.gcode = self.printer.lookup_object("gcode")
        self.gcode.register_command("GCODE_HELLO", self.cmd_HELLO, desc="Test Friday")

    def cmd_HELLO(self, gcmd):
        gcmd.respond_info(f"Bonjour depuis {gcmd.get('NAME', 'Friday')} !")

def load_config(config):
    return HelloFriday(config)
```""",
    ),
]

# Interactive multi-turn troubleshooting dialogues: (family, [(user, assistant), ...])
MULTI_TURN_FAMILIES: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "trouble_no_heat_thermistor",
        [
            (
                "Ma buse ne chauffe plus du tout quand je lance un print, aide-moi à trouver pourquoi.",
                "On va isoler le problème en 3 questions :\n1. Quelle température affiche la buse à froid sur KlipperScreen (ex. ~22°C ambiante, -15°C, ou 0°C) ?\n2. Quand tu mets `M104 S200`, la cible passe bien à 200°C mais la température ne bouge pas, ou Klipper coupe avec `Heater extruder not heating at expected rate` ?\n3. As-tu touché à la tête récemment ?",
            ),
            (
                "Elle affiche -15°C à froid et dès que je chauffe ça shutdown.",
                "Diagnostic clair : **circuit de thermistance ouvert** (fil cassé ou connecteur débranché). À -15°C / négatif, la résistance tend vers l'infini, donc Klipper coupe par sécurité (`ADC out of range` / `Heater not heating`).\n\n**Actions :**\n1. Machine éteinte, vérifie le connecteur de la thermistance sur la carte mère et la gaine près du bloc de chauffe.\n2. Mesure la thermistance au multimètre (~100 kΩ à 25°C pour une NTC 100K) : si infini, remplace la thermistance puis refais `pid_extruder TEMPERATURE=210`.",
            ),
        ],
    ),
    (
        "trouble_no_heat_cartridge",
        [
            (
                "L'extrudeur ne monte plus en température alors que la cible est à 210°C.",
                "Pour trancher entre cartouche, câblage ou carte mère :\n1. La température lue au repos est-elle cohérente (~20-25°C) ?\n2. La LED de sortie chauffe sur la carte mère s'allume-t-elle quand tu commandes `M104 S200` ?\n3. Est-ce arrivé brutalement en plein mouvement X/Y ?",
            ),
            (
                "Oui elle lit 23°C au repos, la LED sur la carte s'allume mais la buse reste froide.",
                "La thermistance et le MOSFET fonctionnent (23°C cohérent + LED active), donc la coupure est **après la carte** : soit un fil de la cartouche chauffante cassé dans la chaîne/gaine (fréquent sur AM8), soit la cartouche HS.\n\n**Vérification :** machine hors tension, débranche la cartouche et mesure sa résistance (~12–15 Ω en 24V, ~3.5–4 Ω en 12V). Si circuit ouvert, remplace la cartouche puis lance `pid_extruder TEMPERATURE=210`.",
            ),
        ],
    ),
    (
        "trouble_layer_shift",
        [
            (
                "J'ai des décalages de couches (layer shift) sur X pendant mes impressions rapides.",
                "Dis-moi deux choses pour cibler mécanique vs driver TMC2209 :\n1. Le décalage est-il brutal (plusieurs mm d'un coup) ou progressif ?\n2. Les moteurs/drivers sont-ils brûlants, et quelle accélération utilises-tu dans ton slicer ?",
            ),
            (
                "Brutal de 8 mm sur X, et le moteur X est tiède sans plus.",
                "Moteur tiède + saut brutal sur X pointe vers :\n1. **Vis pointeau (grub screw) de poulie X** légèrement desserrée sur le méplat de l'axe moteur.\n2. **Tension de courroie X** trop faible (saut de dent sur pic d'accélération).\n3. Courant `run_current` un peu juste si `max_accel` > 3000 mm/s² (vérifie `run_current` dans `[tmc2209 stepper_x]`).\n\nVérifie d'abord la poulie et la courroie, puis baisse `max_accel` de 20% pour confirmer.",
            ),
        ],
    ),
    (
        "trouble_extruder_click",
        [
            (
                "Mon extrudeur fait clac-clac et j'ai des manques de matière.",
                "Le claquement indique que le moteur perd des pas face à une résistance trop forte. Aide-moi à préciser :\n1. Quel filament et quelle température buse utilises-tu ?\n2. Est-ce que ça claque dès la couche 1 ou seulement après 15–30 minutes d'impression ?",
            ),
            (
                "PLA à 200°C, ça commence au bout de 20 minutes de print.",
                "Un claquement qui apparaît après 15–20 min en PLA est typique d'un **heat creep** (remontée de chaleur dans le heatbreak) ou d'un bouchon partiel :\n1. Vérifie que le **ventilateur du radiateur (hotend fan)** tourne à 100% en continu (ne pas le confondre avec le ventilateur pièce `M106`).\n2. Réduis la rétraction si elle dépasse `1.5 mm` en direct drive (ou `5 mm` en bowden).\n3. Fais un cold pull (220°C -> 90°C) et monte le PLA à `205–210°C`.",
            ),
        ],
    ),
    (
        "trouble_bltouch_diag",
        [
            (
                "Mon BLTouch rate le palpage de temps en temps au milieu du bed mesh.",
                "Un échec intermittent en milieu de plateau vient souvent du câblage en mouvement ou de la tige :\n1. La LED du BLTouch clignote-t-elle en rouge au moment de l'erreur ?\n2. Est-ce que la tige descend franchement quand tu lances `BLTOUCH_DEBUG COMMAND=pin_down` ?",
            ),
            (
                "Oui elle clignote rouge et parfois la tige reste coincée en haut.",
                "Tige qui coince + LED rouge = **frottement mécanique sur la tige** ou vis magnétique interne mal réglée :\n1. Nettoie la tige à l'IPA (zéro graisse).\n2. Vérifie qu'elle n'est pas tordue et ajuste légèrement la petite vis hexa au sommet du BLTouch (quart de tour).\n3. Confirme avec `BLTOUCH_DEBUG COMMAND=pin_down` + `QUERY_PROBE` (`open`) puis `pin_up`.",
            ),
        ],
    ),
    (
        "trouble_sensorless_diag",
        [
            (
                "Mon homing sensorless Y tape fort en butée au lieu de s'arrêter doucement.",
                "Sur Friday (`tmc2209 stepper_y`, `homing_speed: 60`), deux paramètres jouent ensemble :\n1. Quelle valeur as-tu actuellement pour `driver_SGTHRS` dans `kinematics.cfg` ?\n2. Est-ce que ça tape à chaque `G28 Y` ou seulement quand Y est déjà très proche du bord ?",
            ),
            (
                "driver_SGTHRS est à 45 et ça tape à chaque fois.",
                "`45` est trop bas (pas assez sensible) :\n1. Augmente `driver_SGTHRS` vers `70–85` en testant sans démonter via :\n   `SET_TMC_FIELD STEPPER=stepper_y FIELD=SGTHRS VALUE=75`\n   puis `G28 Y` (garde la main près de l'arrêt d'urgence).\n2. Si ça déclenche trop tôt en plein milieu, baisse par pas de `5` jusqu'à trouver le milieu de la plage fiable, puis reporte la valeur dans `[tmc2209 stepper_y]`.",
            ),
        ],
    ),
]


def main() -> None:
    root = Path(__file__).resolve().parent / "data"
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    eval_single_fams = {"macro_park", "friday_fan_lock"}
    eval_multi_fams = {"trouble_bltouch_diag"}

    prefixes_fr = ["", "Sur Friday, ", "Question Klipper : ", "Aide-moi : "]
    train_rows: list[dict] = []
    eval_rows: list[dict] = []

    for fam, prompt, reply in SINGLE_FAMILIES:
        base = {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]}
        if fam in eval_single_fams:
            eval_rows.append(base)
        else:
            train_rows.append(base)
            for pref in prefixes_fr[1:]:
                p2 = pref + (prompt[0].lower() + prompt[1:] if prompt[0].isupper() else prompt)
                train_rows.append({"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p2}, {"role": "assistant", "content": reply}]})

    for fam, turns in MULTI_TURN_FAMILIES:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for u, a in turns:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
        row = {"messages": msgs}
        if fam in eval_multi_fams:
            eval_rows.append(row)
        else:
            train_rows.append(row)
            # Add phrasing variants on first user turn (repeat 3x so multi-turn is well represented)
            for pref in prefixes_fr[1:]:
                m2 = [dict(x) for x in msgs]
                u0 = m2[1]["content"]
                m2[1]["content"] = pref + (u0[0].lower() + u0[1:] if u0[0].isupper() else u0)
                train_rows.append({"messages": m2})

    rng.shuffle(train_rows)
    (root / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (root / "eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")
    print(f"Generated 4B dataset: train={len(train_rows)} rows, eval={len(eval_rows)} rows in {root}")


if __name__ == "__main__":
    main()
