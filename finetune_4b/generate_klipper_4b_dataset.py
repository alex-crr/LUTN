#!/usr/bin/env python3
"""Generate French/Franglais Klipper macro-authoring & diagnostic dataset for Qwen3-4B QLoRA."""

from __future__ import annotations

import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "Tu es Lutin Expert (Tier-2 PC), assistant Klipper spécialisé pour l'imprimante 3D Friday "
    "(Anet AM8 rebuild, BTT CB1, TMC2209 sensorless X/Y, BLTouch safe_z_home 90,140, "
    "Z_TILT_ADJUST, BED_MESH_CALIBRATE ADAPTIVE=1, M106 verrouillable L0/L1, changeur d'outil M6 T0..T3, "
    "limites buse 270°C / min_extrude_temp 170°C / lit 100°C). "
    "Réponds en français concis et précis. Fournis du Jinja2 Klipper valide, ne fabrique jamais de "
    "paramètres G-code inexistants, et explique clairement les limites natives de Klipper si nécessaire."
)

# Family-grouped examples: (family, user_prompt, assistant_reply)
FAMILIES: list[tuple[str, str, str]] = [
    # 1. Filament load / unload macros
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
    # 2. Safe pause / park / maintenance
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
        "macro_park",
        "Comment écrire une macro SAFE_Z_HOP qui remonte Z de 20 mm seulement si Z est homé et sous 230 mm ?",
        """Voici la macro conditionnelle basée sur `printer.toolhead.homed_axes` et `axis_maximum.z` :

```ini
[gcode_macro SAFE_Z_HOP]
gcode:
  {% set dz = params.DZ|default(20)|float %}
  {% if "z" in printer.toolhead.homed_axes %}
    {% set cur_z = printer.toolhead.position.z|float %}
    {% set max_z = printer.toolhead.axis_maximum.z|float %}
    {% if cur_z + dz <= max_z %}
      SAVE_GCODE_STATE NAME=z_hop_state
      G91
      G0 Z{dz} F600
      RESTORE_GCODE_STATE NAME=z_hop_state
    {% else %}
      RESPOND TYPE=error MSG="Z dépasserait {max_z} mm."
    {% endif %}
  {% endif %}
```""",
    ),
    # 3. Sensorless homing & Klipper physical/API limitations
    (
        "sensorless_limits",
        "Je veux une macro qui fait G28 X (sensorless) puis avance en X+ avec G1 jusqu'à taper le bord opposé et me donner la longueur de l'axe.",
        """En Klipper standard, **une macro G-code ne peut pas faire ça directement** :
1. `G1` ignore les déclenchements StallGuard (`diag_pin`) et refuse de dépasser `position_max`.
2. `G28` ne peut palper que dans le sens configuré (`homing_positive_dir: false` sur Friday, donc vers X-).
3. Il n'existe pas de paramètre `G1 X300 STOP_ON_STALL=1` dans Klipper.

**Solutions réelles :**
- **Méthode propre (`klippy/extras/axis_measure.py`) :** écrire un module Python Klipper qui appelle `phoming.probing_move()` / `manual_move` avec un second endstop virtuel `tmc2209_stepper_x:virtual_endstop` dans la direction positive, puis expose `MEASURE_AXIS_LENGTH AXIS=X`.
- **Méthode manuelle simple :** fais `G28 X`, déplace par petits pas (`G91` / `G0 X10`) ou `SET_KINEMATIC_POSITION` prudemment jusqu'à la butée mécanique et lis `M114`.""",
    ),
    (
        "sensorless_limits",
        "Pourquoi mon homing sensorless X sur TMC2209 ne déclenche pas ou tape trop fort sur Friday ?",
        """Sur Friday (`tmc2209_stepper_x`, `diag_pin: PC4`, `homing_retract_dist: 0`), vérifie ces 4 points :
1. **`driver_SGTHRS` :** plus la valeur est élevée (0–255), plus StallGuard est sensible. Commence vers `60–90` et ajuste par pas de `5` via `SET_TMC_FIELD STEPPER=stepper_x FIELD=SGTHRS VALUE=75`.
2. **`homing_speed` :** StallGuard2 a besoin de vitesse suffisante (`60 mm/s` sur Friday). Trop lent (<20 mm/s) = pas de détection.
3. **`stealthchop_threshold` :** garde `0` ou `999999` de façon cohérente avec ton tuning `SGTHRS` (StallGuard2 fonctionne en SpreadCycle ou StealthChop selon config, ne change pas de mode en plein homing).
4. **Refroidissement / pause :** attends ~2 s avant un second `G28 X` (ou utilise une macro `HOME_X` qui baisse temporairement `run_current` via `SET_TMC_CURRENT`).""",
    ),
    (
        "sensorless_macro",
        "Écris une macro HOME_X_SAFE qui baisse le courant TMC2209 à 0.45A pendant le homing X puis remet 0.8A.",
        """C'est la bonne pratique Klipper pour le sensorless homing :

```ini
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
    # 4. Friday-specific quirks: M106 lock & M6 toolchanger
    (
        "friday_fan_lock",
        "Explique comment fonctionne le verrouillage M106 sur Friday et comment forcer le ventilo à 50% malgré un verrou actif.",
        """Sur Friday, la macro `M106` gère un flag de verrouillage (`L1` verrouille, `L0` déverrouille). Si le slicer envoie `M106 S255` alors que le verrou est actif, Klipper répond `FAN LOCK ON SEND M106 L0 TO REMOVE`.

Pour déverrouiller puis régler à 50% (`S128`) :
```gcode
M106 L0
M106 S128
```
Ou directement dans une macro de fin/couche : `M106 S128 L0`.""",
    ),
    (
        "friday_m6",
        "Écris une macro POST_TOOLCHANGE qui attend 180s max après M6 T1 puis purge 20 mm si la buse est >= 190°C.",
        """Voici comment enchaîner le changement d'outil manuel `M6` avec une purge sécurisée :

```ini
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
    # 5. Preheat & heatsoak + START_PRINT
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
```
*(Chauffer la buse à 150°C évite le suintement pendant le palpage tout en dilatant légèrement le bloc.)*""",
    ),
    (
        "macro_preheat",
        "Comment modifier START_PRINT pour ne lancer Z_TILT_ADJUST que si ce n'est pas déjà fait dans la session ?",
        """Vérifie `printer.z_tilt.applied` dans Jinja2 :

```ini
{% if not printer.z_tilt.applied %}
  Z_TILT_ADJUST
  G28 Z
{% endif %}
BED_MESH_CALIBRATE ADAPTIVE=1
```""",
    ),
    # 6. Klippy.log & printer.cfg troubleshooting
    (
        "diag_klippy_log",
        "klippy.log affiche 'Move exceeds maximum extrusion (2.450mm^2 vs 0.640mm^2)'. D'où ça vient et comment corriger ?",
        """Klipper bloque une extrusion trop grande sur un seul `G1` par sécurité (`max_extrude_cross_section`, défaut `4 * nozzle_diameter^2 ≈ 0.64 mm²`).
Causes fréquentes :
1. `G92 E0` oublié avant une purge/reprise (l'extrudeur passe de `E0` à `E50` d'un coup en mode absolu `M82`).
2. `M83` (relatif) manquant dans une macro de purge/chargement.
**Fix recommandé :** garde `M83` + `SAVE_GCODE_STATE`/`RESTORE_GCODE_STATE` dans tes macros plutôt que d'augmenter aveuglément `max_extrude_cross_section` dans `[extruder]`.""",
    ),
    (
        "diag_klippy_log",
        "klippy.log montre 'MCU mcu shutdown: Timer too close' pendant un print avec input shaper / bed mesh. Que vérifier sur CB1 ?",
        """`Timer too close` signifie que le CB1 (ou le lien USB/UART vers la carte mère) a pris du retard temps réel :
1. Vérifie que `nice -n 19` et `-t 2` sont bien utilisés pour tout processus annexe (comme `llama-server`), sans swap actif excessif.
2. Vérifie l'alimentation 5V du CB1 et le câble USB vers le MCU (évite les câbles longs/non blindés).
3. Réduis `microsteps` (ex. `16` au lieu de `64`/`128` sur X/Y/Z) ou `baud` si UART saturé, et vérifie dans `klippy.log` les pics `bytes_retransmit` / `host_buffer`.""",
    ),
    (
        "diag_klippy_log",
        "Erreur Klipper: 'BLTouch failed to verify sensor state' au lancement de BED_MESH_CALIBRATE.",
        """Le BLTouch ne confirme pas l'état de sa pointe (`sensor_pin` / `control_pin`) :
1. Vérifie que la tige coulisse sans frottement et nettoie-la à l'IPA (sans graisse).
2. Teste manuellement : `BLTOUCH_DEBUG COMMAND=pin_down`, `QUERY_PROBE` (doit être `open`), `BLTOUCH_DEBUG COMMAND=pin_up`, `QUERY_PROBE`.
3. Vérifie le connecteur PA6/PA7 sur la carte mère : un faux contact intermittent pendant le mouvement X/Y déclenche exactement cette erreur.""",
    ),
    (
        "diag_printer_cfg",
        "Dans printer.cfg, Friday a position_endstop: -30 et position_min: -100 sur X, mais position_max: 227. Pourquoi ?",
        """C'est normal sur une cinématique type AM8/toolchanger :
- `position_endstop: -30` signifie que le zéro mécanique (butée X-) est 30 mm à gauche du bord du plateau (`X=0`).
- `position_min: -100` autorise la tête à aller dans la zone négative (ex. parking / changement d'outil `M6` hors plateau).
- `position_max: 227` borne la course utile à droite.""",
    ),
    # 7. Klipper Python extra (advanced)
    (
        "klipper_extra",
        "Donne un squelette minimal de module Python klippy/extras/hello_friday.py pour enregistrer une commande G-code GCODE_HELLO.",
        """Voici un squelette propre compatible Klipper (`~/klipper/klippy/extras/hello_friday.py`) :

```python
class HelloFriday:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.gcode = self.printer.lookup_object("gcode")
        self.gcode.register_command(
            "GCODE_HELLO",
            self.cmd_HELLO,
            desc="Message de test Friday",
        )

    def cmd_HELLO(self, gcmd):
        name = gcmd.get("NAME", "Friday")
        gcmd.respond_info(f"Bonjour depuis {name} !")


def load_config(config):
    return HelloFriday(config)
```
Ajoute `[hello_friday]` dans `printer.cfg` et redémarre Klipper (`RESTART`).""",
    ),
]


def expand_variants(rng: random.Random) -> tuple[list[dict], list[dict]]:
    # Hold out 3 distinct families for eval so eval tests true generalization
    eval_families = {"macro_park", "friday_fan_lock", "diag_klippy_log"}
    prefixes_fr = [
        "",
        "Sur Friday, ",
        "Question Klipper : ",
        "Aide-moi : ",
        "S'il te plaît, ",
    ]

    train_rows: list[dict] = []
    eval_rows: list[dict] = []

    for fam, prompt, reply in FAMILIES:
        row_base = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": reply},
            ]
        }
        if fam in eval_families:
            eval_rows.append(row_base)
        else:
            train_rows.append(row_base)
            # Add light phrasing variants only to training families
            for pref in prefixes_fr[1:]:
                p2 = pref + prompt[0].lower() + prompt[1:] if prompt[0].isupper() else pref + prompt
                train_rows.append({
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": p2},
                        {"role": "assistant", "content": reply},
                    ]
                })

    rng.shuffle(train_rows)
    return train_rows, eval_rows


def main() -> None:
    root = Path(__file__).resolve().parent / "data"
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    train_rows, eval_rows = expand_variants(rng)
    (root / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (root / "eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")
    print(f"Generated 4B dataset: train={len(train_rows)} rows, eval={len(eval_rows)} rows in {root}")


if __name__ == "__main__":
    main()
