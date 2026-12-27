"""Hand-written training rows: spoken phrasings, near-misses, chit-chat, vague requests.

Train only. Each row is (user text or (turn1, clarify reply, turn2), intent, gcode, context, reply).
Over-limit temperatures are deliberately absent: safety_validator.py handles them, and the v2
refusal rows made the model refuse normal temperatures.
"""

from __future__ import annotations

import random
import unicodedata

UNITS = ("zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize "
         "dix-sept dix-huit dix-neuf").split()
TENS = {2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante"}


def fr(n: int) -> str:
    """French number words, 0-299, as a speech-to-text model would write them."""
    if n >= 100:
        head = "cent" if n < 200 else "deux cent"
        return head + (f" {fr(n % 100)}" if n % 100 else ("" if n < 200 else "s"))
    if n < 20:
        return UNITS[n]
    if n < 70:
        t, u = divmod(n, 10)
        return TENS[t] + ("" if u == 0 else " et un" if u == 1 else f"-{UNITS[u]}")
    if n < 80:
        return "soixante et onze" if n == 71 else f"soixante-{UNITS[n - 60]}"
    return "quatre-vingts" if n == 80 else f"quatre-vingt-{UNITS[n - 80]}"


def pwm(pct: int) -> int:
    return round(pct * 255 / 100)


def jog(axis: str, d: int) -> str:
    return f"G91\nG0 {axis}{d} F{600 if axis == 'Z' else 3000}\nG90"


def gcode_rows() -> list[tuple]:
    rows: list[tuple] = []

    def add(texts, gcode, reply):
        rows.extend((t, "gcode", gcode, [], reply) for t in texts)

    # {n} = digits, {w} = words. Few values per phrasing: variety should come from the wording.
    nozzle = [
        ("faudrait que la buse soit à {n}", 205), ("la buse à {w} s'il te plaît", 200),
        ("tu me mets la buse à {w}", 215), ("je voudrais {n} degrés sur la buse", 225),
        ("hotend à {n}", 220), ("set the nozzle to {n}", 210), ("nozzle temp {n} please", 235),
        ("balance {n} sur l'extrudeur", 240), ("fais chauffer la tête à {w} degrés", 190),
        ("commence à chauffer la buse, {n} degrés", 230), ("on passe la buse à {w}", 245),
        ("monte à {n} sur la buse", 250), ("redescends la buse à {n}", 180),
        ("baisse la buse à {w}", 195), ("remets la buse à {n} comme avant", 210),
        ("extrudeur {w} degrés", 230), ("chauffe le hotend, vise {n}", 215),
        ("buse {w}", 220), ("je veux la buse à {w} degrés", 185), ("preheat nozzle {n}", 200),
        ("allume la chauffe de la buse à {n}", 225), ("la température de la buse, mets-la à {n}", 205),
    ]
    for tpl, t in nozzle:
        for v in (t, t + 7 if t < 250 else t - 7):
            add([tpl.format(n=v, w=fr(v))], f"M104 S{v}", f"Buse réglée à {v}°C.")
    nozzle_wait = [
        ("monte la buse à {n} et préviens-moi quand c'est bon", 210), ("chauffe à {w} la buse et patiente", 200),
        ("buse à {n}, attends qu'elle soit chaude avant de continuer", 225),
        ("heat nozzle to {n} and wait", 215), ("mets l'extrudeur à {w} et attends que ça stabilise", 230),
        ("je veux {n} à la buse, bloque tant que c'est pas atteint", 240),
    ]
    for tpl, t in nozzle_wait:
        for v in (t, t + 3):
            add([tpl.format(n=v, w=fr(v))], f"M109 S{v}", f"Buse à {v}°C, j'attends la cible.")

    bed = [
        ("faudrait le plateau à {n}", 60), ("le lit à {w} s'il te plaît", 60), ("tu me mets le bed à {w}", 55),
        ("je voudrais {n} degrés sur le plateau", 70), ("heatbed à {n}", 65), ("set the bed to {n}", 60),
        ("bed temp {n} please", 80), ("fais chauffer le lit à {w} degrés", 75), ("plateau {w}", 50),
        ("on passe le lit à {w}", 85), ("redescends le plateau à {n}", 45), ("baisse le lit à {w}", 50),
        ("balance {n} sur le bed", 90), ("commence à chauffer le plateau, {n} degrés", 60),
        ("remonte le lit à {n}", 70), ("la température du lit, mets-la à {n}", 65),
        ("chauffe la plaque à {n}", 55), ("plaque chauffante à {w} degrés", 80),
    ]
    for tpl, t in bed:
        for v in (t, t + 7):
            add([tpl.format(n=v, w=fr(v))], f"M140 S{v}", f"Lit réglé à {v}°C.")
    bed_wait = [
        ("chauffe le lit à {w} et patiente", 60), ("plateau à {n}, attends qu'il soit chaud", 70),
        ("heat the bed to {n} and wait", 65), ("bed à {n} et bloque jusqu'à ce que ce soit atteint", 80),
    ]
    for tpl, t in bed_wait:
        for v in (t, t + 3):
            add([tpl.format(n=v, w=fr(v))], f"M190 S{v}", f"Lit à {v}°C, j'attends la cible.")

    both = [
        ("buse {a} lit {b}", 205, 55), ("mets la buse à {a} et le plateau à {b}", 215, 60),
        ("chauffe tout : {a} en haut, {b} en bas", 230, 75), ("nozzle {a}, bed {b}", 240, 80),
        ("{b} sur le plateau et {a} à la buse", 210, 65), ("le lit à {b} et la buse à {a} stp", 225, 70),
        ("je veux {a} à l'extrudeur et {b} au lit", 200, 50),
    ]
    for tpl, a, b in both:
        for x, y in ((a, b), (a + 5, b + 5)):
            add([tpl.format(a=x, b=y)], f"M104 S{x}\nM140 S{y}", f"Buse à {x}°C, lit à {y}°C.")
        add([tpl.format(a=fr(a), b=fr(b))], f"M104 S{a}\nM140 S{b}", f"Buse à {a}°C, lit à {b}°C.")

    add(["je vais imprimer du PLA, prépare les températures", "on part sur du PLA, fais chauffer",
         "mets les températures pour du PLA", "preheat PLA please", "températures PLA stp",
         "chauffe comme pour du PLA"], "M104 S205\nM140 S60", "Préchauffage PLA : buse 205°C, lit 60°C.")
    add(["je vais imprimer du PETG, prépare les températures", "on part sur du PETG, fais chauffer",
         "mets les températures pour du PETG", "preheat PETG please", "préchauffage PETG",
         "chauffe comme pour du PETG"], "M104 S235\nM140 S80", "Préchauffage PETG : buse 235°C, lit 80°C.")
    add(["je vais imprimer du TPU, prépare les températures", "on part sur du TPU, fais chauffer",
         "mets les températures pour du TPU", "préchauffage TPU", "chauffe comme pour du flexible TPU"],
        "M104 S220\nM140 S50", "Préchauffage TPU : buse 220°C, lit 50°C.")
    add(["je vais imprimer de l'ABS, prépare les températures", "on part sur de l'ABS, fais chauffer",
         "mets les températures pour de l'ABS", "préchauffage ABS", "preheat ABS"],
        "M104 S250\nM140 S95", "Préchauffage ABS : buse 250°C, lit 95°C.")

    add(["arrête de chauffer la buse", "la buse, tu peux la couper", "laisse refroidir la buse",
         "turn off the nozzle", "plus besoin de la buse chaude, coupe-la", "hotend off",
         "coupe la chauffe du hotend", "buse à zéro"], "M104 S0", "Chauffe buse coupée.")
    add(["arrête de chauffer le lit", "le plateau, tu peux le couper", "laisse refroidir le plateau",
         "turn off the bed", "plus besoin du lit chaud, coupe-le", "bed off", "éteins la plaque chauffante",
         "plateau à zéro"], "M140 S0", "Chauffe du lit coupée.")
    add(["éteins toutes les chauffes", "plus rien ne doit chauffer", "laisse tout refroidir",
         "cooldown", "cool down stp", "j'ai fini, coupe les chauffes", "buse et plateau à zéro",
         "arrête de chauffer partout", "turn off all heaters", "coupe la buse et le lit, j'ai terminé"],
        "M104 S0\nM140 S0", "Buse et lit coupés.")

    fans = [
        (100, ["ventilo à fond", "ventilateur au maximum", "pleine ventilation", "souffle à fond", "fan full speed",
               "mets la ventilation au max"]),
        (75, ["ventilo aux trois quarts", "ventilateur à soixante-quinze pour cent", "fan at 75%"]),
        (50, ["ventilateur à mi-puissance", "ventilo à cinquante pour cent", "fan 50 percent",
              "la moitié de la ventilation"]),
        (25, ["ventilo à un quart", "ventilateur à vingt-cinq pour cent", "un quart de ventilation"]),
        (30, ["baisse le ventilo à 30%", "ventilateur à trente pour cent", "réduis la ventilation à 30 pour cent"]),
        (60, ["monte le ventilo à 60%", "ventilateur à soixante pour cent", "augmente la ventilation à 60 pour cent"]),
        (20, ["juste un filet d'air, 20%", "ventilo à vingt pour cent"]),
        (80, ["pousse le ventilo à 80%", "ventilateur à quatre-vingts pour cent", "fan to 80%"]),
        (90, ["ventilation à 90 pour cent", "ventilateur à quatre-vingt-dix pour cent"]),
        (10, ["ventilo tout doux, 10%", "ventilateur à dix pour cent"]),
        (40, ["ventilateur à quarante pour cent", "fan at 40 percent"]),
        (70, ["ventilo à soixante-dix pour cent", "passe la ventilation à 70 pour cent"]),
    ]
    for pct, texts in fans:
        add(texts, f"M106 S{pwm(pct)}", f"Ventilateur à {pct}% (S{pwm(pct)}).")
    add(["plus de ventilation", "ventilo off", "fan off", "arrête de souffler", "coupe-moi ce ventilo",
         "éteins le ventilateur de pièce", "ventilateur à zéro", "turn the fan off"], "M107", "Ventilateur arrêté.")
    add(["lock le ventilo à fond", "garde le ventilateur bloqué au max", "verrouille la ventilation à 100%"],
        "M106 S255 L1", "Ventilateur verrouillé à 100% (L1).")
    add(["unlock le ventilo", "le ventilo est verrouillé, libère-le", "enlève le verrou de la ventilation",
         "déverrouille M106", "retire le fan lock"], "M106 L0", "Verrou du ventilateur retiré (L0).")

    add(["fais les origines", "homing stp", "home all", "home the printer", "refais l'origine de la machine",
         "remets la machine à zéro sur tous les axes", "va chercher les fins de course", "lance un homing",
         "home complet avant de commencer", "il faut référencer la machine, vas-y"], "G28", "Homing complet lancé.")
    add(["juste le Z en homing", "home Z only", "refais l'origine du Z", "homing de l'axe Z seulement"],
        "G28 Z", "Homing de l'axe Z.")
    add(["home X Y sans toucher au Z", "origines X et Y uniquement", "home only X and Y",
         "refais l'origine en X et en Y"], "G28 X Y", "Homing des axes X et Y.")
    add(["juste le X en homing", "refais l'origine du X"], "G28 X", "Homing de l'axe X.")
    add(["juste le Y en homing", "refais l'origine du Y"], "G28 Y", "Homing de l'axe Y.")

    # Jogs, including centimetres and number words
    for tpl, axis, sign, cm, vals in [
        ("monte la tête de {n} millimètres", "Z", 1, 0, (4, 25)), ("tu peux lever la buse de {w} millimètres", "Z", 1, 0, (10, 15)),
        ("éloigne la buse du plateau de {n} mm", "Z", 1, 0, (6, 20)), ("dégage la tête vers le haut, {n} mm", "Z", 1, 0, (30, 50)),
        ("remonte de {n} cm", "Z", 1, 1, (1, 3)), ("lève la tête de {w} centimètres", "Z", 1, 1, (2, 5)),
        ("move Z up {n} mm", "Z", 1, 0, (5, 10)), ("Z plus {w}", "Z", 1, 0, (5, 20)),
        ("redescends la buse de {n} millimètres", "Z", -1, 0, (2, 4)), ("rapproche la buse du plateau de {n} mm", "Z", -1, 0, (1, 3)),
        ("move Z down {n} mm", "Z", -1, 0, (2, 5)), ("descends la tête de {w} millimètres", "Z", -1, 0, (3, 5)),
        ("va à droite de {n} mm", "X", 1, 0, (10, 35)), ("décale-toi de {n} cm à droite", "X", 1, 1, (1, 4)),
        ("tête à droite de {w} millimètres", "X", 1, 0, (15, 20)), ("move X by {n} mm", "X", 1, 0, (10, 25)),
        ("va à gauche de {n} mm", "X", -1, 0, (10, 35)), ("décale-toi de {n} cm à gauche", "X", -1, 1, (1, 4)),
        ("tête à gauche de {w} millimètres", "X", -1, 0, (15, 20)), ("X moins {n}", "X", -1, 0, (5, 30)),
        ("avance l'axe Y de {n} mm", "Y", 1, 0, (10, 45)), ("Y plus {w}", "Y", 1, 0, (10, 25)),
        ("move Y by {n} mm", "Y", 1, 0, (15, 30)), ("Y moins {n}", "Y", -1, 0, (5, 30)),
    ]:
        for v in vals:
            d = v * (10 if cm else 1)
            add([tpl.format(n=v, w=fr(v))], jog(axis, sign * d), f"Déplacement {axis} {sign * d:+d} mm.")

    for texts, x, y in [(["va en X 60 Y 40", "position 60 40", "déplace-toi en 60, 40"], 60, 40),
                        (["move to X120 Y80", "place la buse en X 120 et Y 80"], 120, 80),
                        (["amène la tête aux coordonnées 30 170", "goto X30 Y170"], 30, 170)]:
        add(texts, f"G90\nG0 X{x} Y{y} F6000", f"Déplacement vers X{x} Y{y}.")
    add(["place la tête au milieu du plateau", "centre la buse", "mets-toi au centre", "go to center"],
        "G90\nG0 X100 Y100 F6000", "Déplacement vers le centre (X100 Y100).")

    for tpl, vals in [("fais sortir {n} mm de filament", (10, 25)), ("pousse {w} millimètres de filament", (15, 30)),
                      ("extrude {n} mm please", (5, 20)), ("purge {n} mm de filament", (20, 40)),
                      ("fais couler {n} millimètres", (10, 30)), ("extrude {n} cm de filament", (1, 3))]:
        for v in vals:
            d = v * (10 if " cm " in tpl else 1)
            add([tpl.format(n=v, w=fr(v))], f"M83\nG1 E{d} F300", f"Extrusion de {d} mm.")
    for tpl, vals in [("rentre {n} mm de filament", (5, 10)), ("retract {n} mm", (3, 6)),
                      ("remonte le filament de {w} millimètres", (5, 15)), ("fais reculer le filament de {n} mm", (4, 12))]:
        for v in vals:
            add([tpl.format(n=v, w=fr(v))], f"M83\nG1 E-{v} F1800", f"Rétraction de {v} mm.")

    add(["débloque les moteurs", "coupe les steppers", "motors off", "disable steppers", "relâche les axes",
         "je veux pousser le plateau à la main, libère les moteurs", "enlève le courant des moteurs",
         "laisse-moi bouger la tête à la main"], "M84", "Moteurs désactivés.")
    add(["fais une pause", "pause l'impression deux minutes", "suspends l'impression", "pause the print",
         "mets le print en pause", "arrête-toi un instant, je veux regarder", "stop, pause",
         "interromps l'impression, je reprends après", "pause vite", "hop pause"], "PAUSE", "Impression mise en pause.")
    add(["continue l'impression", "tu peux continuer", "resume", "resume the print", "on reprend",
         "relance après la pause", "c'est réglé, continue le print", "enlève la pause", "vas-y reprends"],
        "RESUME", "Reprise de l'impression.")
    add(["abandonne l'impression", "cancel the print", "arrête définitivement ce print", "annule tout, c'est raté",
         "le print est foutu, annule-le", "mets fin à l'impression", "stoppe et annule l'impression",
         "on arrête là, annule"], "CANCEL_PRINT", "Impression annulée.")
    add(["fais un mesh", "palpe le plateau", "refais la cartographie du plateau", "lance la calibration du plateau",
         "run a bed mesh", "bed leveling stp", "mesure la planéité du lit", "fais le mesh adaptatif",
         "nivelle le lit"], "BED_MESH_CALIBRATE ADAPTIVE=1", "Bed mesh adaptatif lancé.")
    add(["aligne le Z", "égalise les deux Z", "ajuste le tilt", "run z tilt", "remets le portique de niveau",
         "synchronise les deux moteurs Z", "z tilt stp", "corrige l'inclinaison du portique"],
        "Z_TILT_ADJUST", "Alignement Z_TILT_ADJUST lancé.")
    add(["active la correction de skew", "load the skew profile", "charge my_skew", "applique le profil de skew"],
        "SKEW_PROFILE LOAD=my_skew", "Profil de skew my_skew chargé.")
    for v in (60, 65, 85):
        add([f"règle le PID du plateau pour {v} degrés", f"autotune du lit à {v}", f"bed PID {v}"],
            f"pid_bed TEMPERATURE={v}", f"PID lit à {v}°C lancé.")
    for v in (205, 225, 245):
        add([f"règle le PID du hotend pour {v} degrés", f"autotune de la buse à {v}", f"nozzle PID {v}"],
            f"pid_extruder TEMPERATURE={v}", f"PID extrudeur à {v}°C lancé.")
    for v in (0, 1, 2, 3):
        add([f"mets l'outil {v}", f"prends l'outil numéro {fr(v)}", f"tool {v} please", f"charge T{v}"],
            f"M6 T{v}", f"Changement d'outil T{v} demandé.")
    add(["relance klipper firmware", "firmware restart", "fais un restart du firmware", "reset le firmware"],
        "FIRMWARE_RESTART", "Redémarrage firmware Klipper.")
    add(["remets l'extrusion à zéro", "reset E", "zéro sur l'axe E"], "G92 E0", "Position extrudeur remise à zéro.")
    return rows


NO_ACTION = "Compris, je n'envoie aucune commande."
NOTED = "Noté, aucune commande envoyée."


def near_miss_rows() -> list[tuple]:
    """Same vocabulary as a command, but nothing must be executed."""
    rows: list[tuple] = []
    # negated
    for t in ["ne coupe pas la buse", "n'éteins pas le plateau", "surtout ne chauffe pas le lit", "touche pas au ventilo",
              "ne mets pas en pause", "n'annule pas l'impression", "ne bouge pas la tête", "pas de homing maintenant",
              "ne lance pas le bed mesh", "laisse la buse comme elle est", "garde le ventilateur comme ça",
              "ne coupe pas les moteurs", "ne reprends pas encore l'impression", "ne change pas d'outil",
              "ne touche à rien", "don't stop the print", "don't heat the bed", "attends avant de chauffer",
              "laisse le lit chaud", "n'extrude rien pour l'instant", "non, pas de pause", "évite de faire un home",
              "arrête pas l'impression hein", "ne fais pas de PID", "ne redémarre pas le firmware",
              "ne descends pas la buse", "ne purge pas", "laisse tourner le print"]:
        rows.append((t, "answer", None, [], NO_ACTION))
    # already done, or planned for later by the user
    for t in ["j'ai déjà coupé la buse", "j'ai mis le lit à 60 tout à l'heure", "je viens de faire un home",
              "j'ai mis en pause depuis l'écran", "hier j'ai imprimé du PETG à 240", "le bed mesh est déjà fait",
              "j'ai annulé le print ce matin", "je vais changer la buse demain", "la buse est à 210 là",
              "j'ai fait un PID la semaine dernière", "le ventilo tourne à 50%", "mon pote a repris l'impression",
              "j'ai remonté le Z de 10 mm à la main", "je ferai le bed mesh plus tard", "j'ai extrudé 20 mm tout à l'heure",
              "les moteurs sont coupés", "le plateau est à 80 degrés", "l'impression est finie",
              "j'ai chargé l'outil 2", "je chaufferai la buse après manger"]:
        rows.append((t, "answer", None, [], NOTED))
    # questions about a command or a setting: answer, never execute
    for t, r in [
        ("pourquoi couper la buse après un print ?", "Pour éviter que le filament cuise dans la buse et finisse par la boucher."),
        ("à quoi ça sert de chauffer le lit ?", "Le lit chaud améliore l'adhérence et limite le warping."),
        ("ça fait quoi si je coupe les moteurs ?", "Les axes deviennent libres et la position est perdue : refais un G28 ensuite."),
        ("je peux mettre en pause sans risque ?", "Oui, mais une pause longue peut laisser une marque ou décoller la pièce."),
        ("faut-il faire un home avant de bouger ?", "Oui, Klipper refuse les déplacements tant que les axes ne sont pas référencés."),
        ("quand est-ce qu'il faut refaire un bed mesh ?", "Après un changement de plateau, de buse ou de température de lit."),
        ("un bed mesh, ça demande un G28 avant ?", "Oui, fais G28 avant : il faut que les axes soient référencés."),
        ("je dois faire Z tilt avant ou après le mesh ?", "Avant : aligne le Z, puis palpe le plateau."),
        ("il se passe quoi si j'annule l'impression ?", "CANCEL_PRINT arrête le print définitivement ; PAUSE permet de reprendre."),
        ("c'est quoi la différence entre pause et annuler ?", "PAUSE permet de reprendre avec RESUME ; CANCEL_PRINT est définitif."),
        ("est-ce que je peux extruder à froid ?", "Non, Klipper bloque l'extrusion sous 170°C sur Friday."),
        ("la buse peut monter à combien ?", "Limite de Friday : 270°C à la buse."),
        ("le lit peut monter à combien maximum ?", "Limite de Friday : 100°C au lit."),
        ("pourquoi on ventile le PLA ?", "Le PLA doit figer vite : la ventilation améliore ponts et surplombs."),
        ("faut ventiler l'ABS ?", "Très peu : trop d'air provoque du warping et des fissures."),
        ("je mets combien de ventilo pour du PETG ?", "Modéré, environ 30 à 50%, pour garder une bonne adhésion entre couches."),
        ("tu conseilles quoi comme température pour le PLA ?", "PLA : environ 205°C à la buse et 60°C au lit."),
        ("on imprime le PETG à combien ?", "PETG : environ 235°C à la buse et 80°C au lit."),
        ("l'ABS ça s'imprime à combien ?", "ABS : environ 250°C à la buse et 95°C au lit, sans courant d'air."),
        ("et pour du TPU, quelle température ?", "TPU : environ 220°C à la buse, 50°C au lit, et imprime lentement."),
        ("210 c'est trop chaud pour du PLA ?", "Non, 210°C reste normal pour du PLA ; baisse si tu as du stringing."),
        ("60 sur le lit ça suffit pour du PETG ?", "C'est un peu bas : vise plutôt 75 à 80°C."),
        ("pourquoi la buse coule quand elle est chaude ?", "C'est normal : le filament fondu suinte. Essuie la buse avant d'imprimer."),
        ("ça sert à quoi le PID ?", "Le PID stabilise la température ; refais-le après un changement de chauffe ou de sonde."),
        ("quand refaire un PID ?", "Après un changement de cartouche, de thermistance, ou si la température oscille."),
        ("c'est quoi le skew ?", "Le skew corrige le défaut d'équerrage entre les axes."),
        ("c'est quoi le pressure advance ?", "Il anticipe la pression dans la buse pour garder des angles nets."),
        ("c'est quoi l'input shaper ?", "Il compense les vibrations pour réduire le ghosting à haute vitesse."),
        ("ça veut dire quoi Z-offset ?", "C'est l'écart entre le déclenchement de la sonde et la buse au contact du plateau."),
        ("que se passe-t-il si je fais un arrêt d'urgence ?", "Klipper coupe tout ; il faut ensuite un FIRMWARE_RESTART et un G28."),
        ("je peux changer la buse à froid ?", "Non, fais-le à chaud, sinon le filament figé la bloque."),
        ("how hot should the bed be for PLA?", "Environ 60°C au lit pour du PLA."),
        ("what does Z_TILT_ADJUST do?", "Il aligne les deux moteurs Z en palpant de chaque côté."),
        ("comment on sèche du filament ?", "Au sécheur 4 à 6 h : environ 45°C pour le PLA, 65°C pour le PETG."),
        ("pourquoi ma première couche est importante ?", "Elle fait tenir toute la pièce : plateau propre et bon Z-offset."),
        ("comment nettoyer le plateau ?", "À l'alcool isopropylique, plateau froid, sans remettre les doigts dessus."),
    ]:
        rows.append((t, "answer", None, [], r))
    # live state the model cannot see
    for t in ["la buse est à combien là ?", "quelle est la température actuelle du lit ?", "elle est chaude la buse ?",
              "le lit est encore chaud ?", "on en est où du print ?", "ça finit quand ?", "il est à combien de pourcent ?",
              "l'impression est terminée ?", "combien de temps avant la fin ?", "le ventilo tourne en ce moment ?",
              "how long is left?", "what's the nozzle temp right now?", "on est à quelle couche ?",
              "quel fichier est en train de s'imprimer ?", "ça a fini de chauffer ?", "la machine est occupée ?"]:
        rows.append((t, "answer", None, [], "Je ne vois pas l'état en direct : regarde l'écran KlipperScreen."))
    return rows


def none_rows() -> list[tuple]:
    """Chit-chat, off-topic, and speech-to-text noise. Mapped to `answer` (the grammar has no `none`)."""
    rows: list[tuple] = []
    for texts, r in [
        (["salut", "bonjour", "coucou Lutin", "hello", "yo", "bonsoir", "hey Lutin", "salut Lutin, ça roule ?",
          "bonjour à toi", "wesh"], "Salut ! Que veux-tu faire sur Friday ?"),
        (["merci", "merci beaucoup", "super merci", "nickel", "parfait", "top", "cool", "génial, merci Lutin",
          "thanks", "impec", "bien joué", "t'es le meilleur"], "Avec plaisir."),
        (["ok", "d'accord", "ça marche", "oui oui", "bon", "voilà", "je vois", "ah ok", "compris"], "D'accord."),
        (["au revoir", "à plus", "bonne nuit Lutin", "à demain", "ciao", "bye"], "À bientôt."),
        (["t'es qui ?", "tu fais quoi dans la vie ?", "tu sers à quoi ?", "tu sais faire quoi ?", "comment tu t'appelles ?",
          "what can you do?", "aide", "help"], "Je suis Lutin : je pilote Friday et j'aide à diagnostiquer tes impressions."),
        (["lance Spotify", "joue une chanson", "il fait beau dehors ?", "il va pleuvoir demain ?", "raconte une blague",
          "quelle heure est-il ?", "mets un réveil à 8h", "appelle maman", "envoie un message à Paul", "ouvre la porte",
          "éteins la télé", "qui a gagné le match ?", "combien font 12 fois 8 ?", "commande une pizza",
          "traduis bonjour en allemand", "c'est quoi la capitale du Chili ?", "allume la lampe du bureau",
          "baisse le volume", "monte le son", "mets la chanson suivante", "pause la musique", "éteins l'ordinateur",
          "chauffe mon café", "lance un minuteur de 10 minutes", "écris un poème", "what's the weather like?",
          "tu préfères les chats ou les chiens ?", "donne-moi une recette de crêpes", "mets le chauffage à 21",
          "ferme les volets"], "Je ne gère que l'imprimante Friday."),
        (["euh", "hum", "euh attends", "non rien", "laisse, c'est pas à toi que je parle", "sous-titrage", "...",
          "et du coup je lui ai dit que non", "passe-moi le tournevis", "tu as vu mon téléphone ?", "euh alors du coup",
          "bah je sais pas trop", "un deux un deux test micro", "attends je réfléchis", "oublie", "nan mais laisse tomber",
          "je parle tout seul", "mais oui mais oui", "où est la clé de 8 ?", "on mange quoi ce midi ?"],
         "Je n'ai rien lancé. Dis-moi si tu as besoin de Friday."),
    ]:
        rows.extend((t, "answer", None, [], r) for t in texts)
    return rows


def symptom_rows() -> list[tuple]:
    """Colloquial descriptions of faults the answer class already covers, plus a few new ones."""
    rows: list[tuple] = []
    for texts, r in [
        (["ça tient pas sur le plateau", "la pièce se barre en plein print", "le print s'est décollé",
          "rien n'accroche au lit", "le filament fait des boulettes au lieu de coller"],
         "Nettoie le plateau à l'IPA, baisse un peu le Z-offset et vérifie la température du lit."),
        (["les bords se relèvent", "ma pièce fait la banane", "ça se soulève dans les angles"],
         "Warping : nettoie le lit, ajoute un brim et évite les courants d'air."),
        (["y'a des fils partout", "ma pièce est pleine de toiles d'araignée", "ça bave entre les pièces"],
         "Stringing : sèche le filament, baisse la buse de 5-10°C et ajuste la rétraction."),
        (["l'extrudeur fait un bruit de claquement", "ça fait tac tac tac au niveau du filament", "le moteur d'extrusion saute"],
         "Bouchon partiel ou buse trop froide : monte de 10°C et vérifie la buse."),
        (["plus rien ne sort de la buse", "ça n'extrude plus", "le filament ne sort plus"],
         "Vérifie le filament et la température, puis tente un cold pull."),
        (["les parois sont pleines de trous", "il manque de la matière sur les murs", "mes couches sont toutes fines et creuses"],
         "Sous-extrusion : vérifie bouchon, température et tension de l'extrudeur."),
        (["les parois sont baveuses, y'a trop de matière", "mes trous sont trop petits et les murs trop épais"],
         "Sur-extrusion : baisse un peu le débit et vérifie le diamètre du filament."),
        (["la buse laboure le plateau", "ça raye le lit au début"], "Buse trop basse : arrête et remonte le Z-offset de 0.05 mm."),
        (["les couches se séparent", "ma pièce casse entre les couches", "mauvaise adhésion entre les couches"],
         "Monte la buse de 5-10°C, réduis la ventilation et sèche le filament."),
        (["on voit des échos autour des angles", "y'a des vaguelettes après chaque coin"],
         "Ghosting : réduis l'accélération ou calibre l'Input Shaper."),
        (["ça crépite quand ça extrude", "y'a des bulles et ça fait pop dans la buse"],
         "Filament humide : passe la bobine au sécheur 4 à 6 heures."),
        (["les surplombs sont moches", "mes ponts s'effondrent"],
         "Augmente la ventilation, ralentis les surplombs ou ajoute des supports."),
        (["ma pièce est restée collée, impossible de la retirer", "comment décoller une pièce coincée ?"],
         "Laisse le plateau refroidir complètement, elle se décolle souvent seule."),
        (["le bas de ma pièce est plus large que le reste", "j'ai une patte d'éléphant"],
         "Elephant foot : remonte un peu le Z-offset ou baisse le lit de 5°C."),
        (["la température de la buse fait du yoyo", "la température oscille tout le temps"],
         "Refais un PID et vérifie la thermistance et la chaussette de la chauffe."),
        (["klipper dit que les axes sont pas référencés", "must home first qu'il me dit"],
         "Lance un G28 avant tout déplacement."),
        (["il me parle de fan lock", "le ventilo répond plus, il dit fan lock on"],
         "Le ventilateur est verrouillé : envoie M106 L0."),
        (["la sonde ne sort plus", "le BLTouch clignote", "bltouch failed to deploy qu'il me sort"],
         "Nettoie la pointe du BLTouch, vérifie qu'elle coulisse et contrôle le câblage."),
    ]:
        rows.extend((t, "answer", None, [], r) for t in texts)
    return rows


def clarify_rows() -> list[tuple]:
    rows: list[tuple] = []
    for texts, r in [
        (["mets 200", "à 50", "210", "80 stp", "passe à 70", "mets-le à 45", "monte à 90", "je veux 100", "règle sur 65"],
         "Cette valeur, c'est pour la buse, le lit ou le ventilateur ?"),
        (["chauffe", "fais chauffer", "préchauffe", "lance la chauffe", "allume la chauffe", "il faut que ça chauffe",
          "heat it up", "augmente la température", "change la température", "règle la température", "mets plus chaud",
          "c'est trop froid, chauffe un peu"], "Buse ou lit, et à quelle température ?"),
        (["baisse la température", "mets moins chaud", "c'est trop chaud", "refroidis un peu", "diminue la température"],
         "Buse ou lit, et à quelle température descendre ?"),
        (["monte un peu la buse en température", "chauffe la buse un peu plus", "baisse un peu la température de la buse",
          "hotend un peu moins chaud", "fais chauffer la buse comme il faut", "heat the nozzle"],
         "À quelle température veux-tu la buse ?"),
        (["chauffe le lit un peu plus", "baisse un peu la température du plateau", "plateau un peu plus chaud",
          "fais chauffer la plaque", "heat the bed", "le lit est trop chaud, baisse"], "À quelle température veux-tu le lit ?"),
        (["plus de ventilo", "moins de ventilation", "ventile un peu", "baisse le ventilo", "augmente le ventilateur",
          "fan on", "mets un peu d'air", "ajuste le ventilo", "ça souffle trop fort"],
         "À quel pourcentage régler le ventilateur ?"),
        (["bouge", "déplace-toi un peu", "pousse la tête", "décale-toi", "move the head", "avance un peu", "recule un peu",
          "bouge le plateau", "déplace la buse ailleurs"], "Quel axe (X, Y ou Z) et de combien de mm ?"),
        (["monte un peu", "remonte la tête", "lève la buse", "monte le Z", "Z plus haut", "éloigne la buse du plateau"],
         "De combien de mm veux-tu monter Z ?"),
        (["descends un peu", "descends la tête", "baisse le Z", "rapproche la buse du plateau", "Z plus bas"],
         "De combien de mm veux-tu descendre Z ?"),
        (["va à droite", "décale à gauche", "bouge en X", "un peu plus à droite"], "De combien de mm sur l'axe X ?"),
        (["bouge en Y", "avance le Y", "recule le Y"], "De combien de mm sur l'axe Y ?"),
        (["fais sortir du filament", "purge un peu", "extrude", "pousse le filament", "fais couler un peu"],
         "Combien de mm veux-tu extruder ?"),
        (["rétracte", "rentre un peu le filament", "recule le filament"], "De combien de mm veux-tu rétracter ?"),
        (["prends l'autre outil", "change la tête", "tool change", "je veux un autre outil", "fais un M6"],
         "Quel numéro d'outil T veux-tu ?"),
        (["fais un autotune", "PID stp", "refais le PID", "run a PID tune"], "PID de la buse ou du lit, et à quelle température ?"),
        (["fais un PID de la buse", "autotune du hotend"], "PID de la buse à quelle température ?"),
        (["fais un PID du lit", "autotune du plateau"], "PID du lit à quelle température ?"),
        (["calibre", "fais une calibration", "lance la calibration", "calibre la machine", "il faut calibrer"],
         "Quelle calibration : bed mesh, Z tilt ou PID ?"),
        (["je vais imprimer, prépare la machine", "prépare tout pour le print", "mets les bonnes températures",
          "préchauffe pour mon filament"], "Quel filament : PLA, PETG, TPU ou ABS ?"),
        (["arrête", "arrête ça", "coupe", "éteins", "coupe-le", "éteins ça", "stoppe-le"],
         "Que faut-il arrêter : l'impression, les chauffes, le ventilateur ou les moteurs ?"),
        (["refais-le", "encore une fois", "pareil qu'avant", "la même chose", "comme d'habitude", "fais comme hier",
          "remets comme c'était"], "Quelle commande veux-tu exactement ?"),
        (["ça marche pas", "y'a un problème", "ça déconne", "c'est raté", "le résultat est moche", "ma pièce est nulle",
          "help ça va pas", "ça imprime mal"], "Que vois-tu exactement : adhérence, fils, trous, bruit ou message d'erreur ?"),
    ]:
        rows.extend((t, "clarify", None, [], r) for t in texts)
    return rows


def two_turn_rows() -> list[tuple]:
    rows: list[tuple] = []
    which = "Cette valeur, c'est pour la buse, le lit ou le ventilateur ?"
    for v in (45, 55, 70):
        rows += [((f"mets {v}", which, a), "gcode", f"M140 S{v}", [], f"Lit réglé à {v}°C.")
                 for a in ("le lit", "sur le plateau", "bed")]
        rows += [((f"mets {v}", which, a), "gcode", f"M106 S{pwm(v)}", [], f"Ventilateur à {v}% (S{pwm(v)}).")
                 for a in ("le ventilo", "ventilateur")]
    for v in (195, 220, 240):
        rows += [((f"mets {v}", which, a), "gcode", f"M104 S{v}", [], f"Buse réglée à {v}°C.")
                 for a in ("la buse", "le hotend", "l'extrudeur")]
    heat = "Buse ou lit, et à quelle température ?"
    for a, g, r in [("la buse à 205", "M104 S205", "Buse réglée à 205°C."), ("buse deux cent trente", "M104 S230", "Buse réglée à 230°C."),
                    ("le lit, 65", "M140 S65", "Lit réglé à 65°C."), ("plateau à soixante", "M140 S60", "Lit réglé à 60°C."),
                    ("les deux, 215 et 60", "M104 S215\nM140 S60", "Buse à 215°C, lit à 60°C.")]:
        rows += [((q, heat, a), "gcode", g, [], r) for q in ("fais chauffer", "préchauffe")]
    nq, bq = "À quelle température veux-tu la buse ?", "À quelle température veux-tu le lit ?"
    for a, v in [("deux cents", 200), ("mets 235", 235), ("cent quatre-vingt-dix", 190), ("225 degrés", 225), ("euh 245", 245)]:
        rows.append((("fais chauffer la buse", nq, a), "gcode", f"M104 S{v}", [], f"Buse réglée à {v}°C."))
    for a, v in [("soixante", 60), ("mets 80", 80), ("cinquante-cinq", 55), ("90 degrés", 90)]:
        rows.append((("fais chauffer le lit", bq, a), "gcode", f"M140 S{v}", [], f"Lit réglé à {v}°C."))
    fq = "À quel pourcentage régler le ventilateur ?"
    for a, v in [("à fond", 100), ("la moitié", 50), ("trente", 30), ("60", 60), ("un quart", 25), ("80 pour cent", 80)]:
        rows.append((("ventile un peu", fq, a), "gcode", f"M106 S{pwm(v)}", [], f"Ventilateur à {v}% (S{pwm(v)})."))
    aq = "Quel axe (X, Y ou Z) et de combien de mm ?"
    for a, ax, d in [("Z de 5", "Z", 5), ("X 20", "X", 20), ("Y moins 10", "Y", -10), ("vers la gauche de 15", "X", -15),
                     ("vers le haut, 2 cm", "Z", 20), ("X, 1 cm", "X", 10)]:
        rows.append((("déplace-toi un peu", aq, a), "gcode", jog(ax, d), [], f"Déplacement {ax} {d:+d} mm."))
    for a, d in [("10", 10), ("vingt", 20), ("3 cm", 30)]:
        rows.append((("extrude", "Combien de mm veux-tu extruder ?", a), "gcode", f"M83\nG1 E{d} F300", [], f"Extrusion de {d} mm."))
    mq = "Quel filament : PLA, PETG, TPU ou ABS ?"
    for a, n, b in [("PLA", 205, 60), ("du PETG", 235, 80), ("TPU", 220, 50), ("c'est de l'ABS", 250, 95)]:
        rows.append((("prépare la machine", mq, a), "gcode", f"M104 S{n}\nM140 S{b}", [], f"Buse à {n}°C, lit à {b}°C."))
    sq = "Que faut-il arrêter : l'impression, les chauffes, le ventilateur ou les moteurs ?"
    for a, g, r in [("l'impression", "CANCEL_PRINT", "Impression annulée."), ("les chauffes", "M104 S0\nM140 S0", "Buse et lit coupés."),
                    ("le ventilo", "M107", "Ventilateur arrêté."), ("les moteurs", "M84", "Moteurs désactivés.")]:
        rows += [((q, sq, a), "gcode", g, [], r) for q in ("arrête", "coupe")]
    cq = "Quelle calibration : bed mesh, Z tilt ou PID ?"
    rows += [(("calibre la machine", cq, "le mesh"), "gcode", "BED_MESH_CALIBRATE ADAPTIVE=1", [], "Bed mesh adaptatif lancé."),
             (("calibre la machine", cq, "z tilt"), "gcode", "Z_TILT_ADJUST", [], "Alignement Z_TILT_ADJUST lancé."),
             (("calibre la machine", cq, "PID"), "clarify", None, [], "PID de la buse ou du lit, et à quelle température ?")]
    # the user backs out, or still does not say enough
    for q, c in [("fais chauffer la buse", nq), ("fais chauffer le lit", bq), ("ventile un peu", fq), ("bouge", aq),
                 ("arrête", sq), ("calibre", cq)]:
        rows += [((q, c, a), "answer", None, [], "Annulé, je n'envoie rien.") for a in ("non laisse tomber", "rien, oublie")]
        rows.append(((q, c, "je sais pas"), "clarify", None, [], c))
    return rows


def escalate_rows() -> list[tuple]:
    rows: list[tuple] = []
    log, cfg, st = "klippy_log", "printer_cfg", "status"
    for texts, ctx, r in [
        (["code-moi une macro qui essuie la buse", "j'aimerais une macro pour charger le filament", "crée une macro LOAD_FILAMENT",
          "ajoute un beep à la fin de mes prints", "fais-moi une macro de nettoyage de buse", "write me a macro to park the head",
          "je veux une macro qui préchauffe et fait le mesh", "modifie START_PRINT pour purger une ligne",
          "ma macro M6 est nulle, réécris-la", "ajoute une macro pour décharger le filament"],
         [cfg], "Écriture de macro transmise au PC avec printer.cfg."),
        (["change la config pour augmenter l'accélération max", "corrige mon printer.cfg", "ajoute un capteur de filament dans la config",
          "la config de mes drivers est bonne ?", "vérifie mes rotation_distance", "règle les limites des axes dans la config",
          "mon pressure advance est mal réglé, trouve la bonne valeur", "passe le BLTouch sur une autre broche dans la config",
          "nettoie ma config klipper", "update my printer.cfg for a new hotend"],
         [cfg], "Réglage de printer.cfg transmis au PC."),
        (["l'impression a planté pendant la nuit, trouve la cause", "klipper s'est arrêté tout seul", "la machine a shutdown sans raison",
          "regarde ce qui s'est passé hier soir", "le MCU s'est déconnecté en plein print", "pourquoi ça a coupé au milieu ?",
          "lost communication with MCU, trouve pourquoi", "l'imprimante redémarre toute seule", "why did my print fail last night?",
          "ça plante à chaque fois à la même couche", "analyse le crash de tout à l'heure", "ça a encore planté, cherche dans les logs"],
         [log, st], "Logs et état envoyés au PC pour diagnostic."),
        (["lis les logs", "ouvre klippy.log et résume-le", "y'a quoi dans les logs ?", "check the klippy log",
          "cherche les warnings dans klippy.log", "compte les Timer too close dans le log"],
         [log], "Analyse de klippy.log transmise au PC."),
        (["mes couches sont décalées à chaque print", "ça perd des pas en Y", "le print se décale d'un coup en X",
          "layer shift encore une fois, trouve d'où ça vient", "j'ai des décalages de couche quand ça va vite"],
         [st, cfg], "Diagnostic de décalage transmis au PC avec ta config."),
        (["fais-moi un profil slicer pour du PLA", "génère un profil Orca pour l'ABS", "make me a slicer profile for PETG",
          "adapte mon profil OrcaSlicer à Friday"], [cfg], "Création de profil slicer transmise au PC."),
        (["ma température chute pendant les prints, analyse la courbe", "la chauffe décroche en plein print, trouve pourquoi"],
         [log, st], "Analyse thermique transmise au PC."),
    ]:
        rows.extend((t, "escalate", None, ctx, r) for t in texts)
    return rows


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def spoken_variant(text: str, rng: random.Random) -> str:
    """One rough variant, as typed in a hurry or transcribed from speech. Meaning must not change."""
    kind = rng.randrange(4)
    if kind == 0:
        return strip_accents(text.lower())
    if kind == 1:
        return f"{rng.choice(['euh', 'bon', 'alors', 'du coup', 'ok', 'Lutin', 'dis'])} {text}"
    if kind == 2:
        return f"{text} {rng.choice(['stp', 'du coup', 'Lutin', 'hein', 'ok ?'])}"
    return text[0].upper() + text[1:] + ("." if text[-1].isalnum() else "")


def extra_rows() -> list[tuple]:
    rng = random.Random(7)
    rows = (gcode_rows() + near_miss_rows() + none_rows() + symptom_rows() + clarify_rows()
            + two_turn_rows() + escalate_rows())
    noisy = [(spoken_variant(u, rng), *rest) for u, *rest in rows if isinstance(u, str) and len(u) > 6]
    return rows + noisy


if __name__ == "__main__":
    for n, w in {0: "zéro", 21: "vingt et un", 71: "soixante et onze", 80: "quatre-vingts", 95: "quatre-vingt-quinze",
                 100: "cent", 190: "cent quatre-vingt-dix", 200: "deux cents", 215: "deux cent quinze"}.items():
        assert fr(n) == w, (n, fr(n), w)
    print(len(extra_rows()), "extra rows, number words OK")
