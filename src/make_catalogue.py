import itertools
from pathlib import Path

import pandas as pd

# modalité : (nom anglais, mots-clés)
MOD = {
    "Radiographie": ("X-ray", "radio, radiographie, rayons x, xray"),
    "Scanner": ("CT scan", "scanner, tdm, tomodensitométrie, ct"),
    "IRM": ("MRI", "irm, imagerie par résonance magnétique, mri"),
    "Échographie": ("Ultrasound", "écho, échographie, echographie, ultrason, ultrasound"),
    "Mammographie": ("Mammography", "mammo, mammographie, mammogram"),
    "Densitométrie": ("Bone densitometry", "densitométrie, ostéodensitométrie, dexa, os"),
    "Arthro-IRM": ("MR arthrography", "arthro-irm, arthro irm, arthrographie"),
    "Arthroscanner": ("CT arthrography", "arthroscanner, arthro-scanner, arthrographie"),
}

# (modalité, région FR, région avec préposition FR, région EN, latéralité, injection)
# latéralité : False = aucune, True = gauche/droite, "tri" = bilatéral/gauche/droite
# injection : "none" = jamais, "both" = avec et sans, "only" = toujours avec
EXAMS = []


def add(mod, fr, de, en, lat=False, inj="none"):
    EXAMS.append((mod, fr, de, en, lat, inj))


# ---------- Radiographie ----------
for fr, de, en in [
    ("thorax", "du thorax", "chest"),
    ("abdomen", "de l'abdomen", "abdomen"),
    ("rachis cervical", "du rachis cervical", "cervical spine"),
    ("rachis dorsal", "du rachis dorsal", "thoracic spine"),
    ("rachis lombaire", "du rachis lombaire", "lumbar spine"),
    ("bassin", "du bassin", "pelvis"),
    ("crâne", "du crâne", "skull"),
    ("sinus", "des sinus", "sinuses"),
    ("utérus et trompes", "de l'utérus et des trompes", "uterus and fallopian tubes"),
]:
    add("Radiographie", fr, de, en)

for fr, de, en in [
    ("main", "de la main", "hand"),
    ("poignet", "du poignet", "wrist"),
    ("coude", "du coude", "elbow"),
    ("épaule", "de l'épaule", "shoulder"),
    ("hanche", "de la hanche", "hip"),
    ("genou", "du genou", "knee"),
    ("cheville", "de la cheville", "ankle"),
    ("pied", "du pied", "foot"),
    ("avant-bras", "de l'avant-bras", "forearm"),
    ("jambe", "de la jambe", "lower leg"),
    ("cuisse", "de la cuisse", "thigh"),
    ("bras", "du bras", "upper arm"),
    ("clavicule", "de la clavicule", "collarbone"),
    ("côtes", "des côtes", "ribs"),
]:
    add("Radiographie", fr, de, en, lat=True)

# ---------- Scanner ----------
for fr, de, en in [
    ("cerveau", "du cerveau", "brain"),
    ("sinus", "des sinus", "sinuses"),
    ("thorax", "du thorax", "chest"),
    ("abdomen et pelvis", "de l'abdomen et du pelvis", "abdomen and pelvis"),
    ("rachis cervical", "du rachis cervical", "cervical spine"),
    ("rachis dorsal", "du rachis dorsal", "thoracic spine"),
    ("rachis lombaire", "du rachis lombaire", "lumbar spine"),
    ("bassin", "du bassin", "pelvis"),
]:
    add("Scanner", fr, de, en, inj="both")

for fr, de, en in [
    ("épaule", "de l'épaule", "shoulder"),
    ("genou", "du genou", "knee"),
    ("hanche", "de la hanche", "hip"),
    ("cheville", "de la cheville", "ankle"),
    ("poignet", "du poignet", "wrist"),
    ("coude", "du coude", "elbow"),
]:
    add("Scanner", fr, de, en, lat=True, inj="both")

add("Scanner", "cœur", "du cœur", "heart", inj="only")
add("Scanner", "reins et voies urinaires", "des reins et des voies urinaires",
    "kidneys and urinary tract", inj="only")
add("Scanner", "artères cérébrales", "des artères cérébrales", "cerebral arteries", inj="only")

# ---------- IRM ----------
for fr, de, en in [
    ("cerveau", "du cerveau", "brain"),
    ("hypophyse", "de l'hypophyse", "pituitary gland"),
    ("rachis cervical", "du rachis cervical", "cervical spine"),
    ("rachis dorsal", "du rachis dorsal", "thoracic spine"),
    ("rachis lombaire", "du rachis lombaire", "lumbar spine"),
    ("abdomen", "de l'abdomen", "abdomen"),
    ("pelvis", "du pelvis", "pelvis"),
    ("prostate", "de la prostate", "prostate"),
]:
    add("IRM", fr, de, en, inj="both")

for fr, de, en in [
    ("épaule", "de l'épaule", "shoulder"),
    ("genou", "du genou", "knee"),
    ("hanche", "de la hanche", "hip"),
    ("cheville", "de la cheville", "ankle"),
    ("poignet", "du poignet", "wrist"),
    ("coude", "du coude", "elbow"),
    ("main", "de la main", "hand"),
    ("pied", "du pied", "foot"),
]:
    add("IRM", fr, de, en, lat=True, inj="both")

add("IRM", "cœur", "du cœur", "heart", inj="both")
add("IRM", "voies biliaires", "des voies biliaires", "bile ducts")
add("IRM", "intestin grêle", "de l'intestin grêle", "small intestine", inj="both")
add("IRM", "artères cérébrales", "des artères cérébrales", "cerebral arteries")
add("IRM", "sein", "du sein", "breast", lat=True, inj="both")

# ---------- Échographie ----------
for fr, de, en in [
    ("abdomen", "de l'abdomen", "abdomen"),
    ("pelvis", "du pelvis", "pelvis"),
    ("thyroïde", "de la thyroïde", "thyroid"),
    ("cou", "du cou", "neck"),
    ("prostate", "de la prostate", "prostate"),
    ("reins", "des reins", "kidneys"),
    ("vessie", "de la vessie", "bladder"),
    ("testicules", "des testicules", "testicles"),
    ("grossesse 1er trimestre", "de la grossesse (1er trimestre)", "pregnancy (1st trimester)"),
    ("grossesse 2e trimestre", "de la grossesse (2e trimestre)", "pregnancy (2nd trimester)"),
    ("grossesse 3e trimestre", "de la grossesse (3e trimestre)", "pregnancy (3rd trimester)"),
    ("carotides", "des carotides", "carotid arteries"),
]:
    add("Échographie", fr, de, en)

for fr, de, en in [
    ("veines des membres inférieurs", "des veines des membres inférieurs", "lower limb veins"),
    ("artères des membres inférieurs", "des artères des membres inférieurs", "lower limb arteries"),
    ("épaule", "de l'épaule", "shoulder"),
    ("genou", "du genou", "knee"),
    ("hanche", "de la hanche", "hip"),
    ("sein", "du sein", "breast"),
    ("poignet", "du poignet", "wrist"),
    ("cheville", "de la cheville", "ankle"),
]:
    add("Échographie", fr, de, en, lat=True)

# ---------- Mammographie ----------
add("Mammographie", "sein", "du sein", "breast", lat="tri")
add("Mammographie", "sein (tomosynthèse)", "du sein (tomosynthèse)", "breast (tomosynthesis)", lat="tri")

# ---------- Densitométrie ----------
add("Densitométrie", "colonne lombaire", "de la colonne lombaire", "lumbar spine")
add("Densitométrie", "hanches", "des hanches", "hips")
add("Densitométrie", "corps entier", "du corps entier", "whole body")

# ---------- Arthro-IRM / Arthroscanner ----------
for fr, de, en in [
    ("épaule", "de l'épaule", "shoulder"),
    ("hanche", "de la hanche", "hip"),
]:
    add("Arthro-IRM", fr, de, en, lat=True)

for fr, de, en in [
    ("épaule", "de l'épaule", "shoulder"),
    ("genou", "du genou", "knee"),
    ("hanche", "de la hanche", "hip"),
]:
    add("Arthroscanner", fr, de, en, lat=True)

# ---------- Construction du tableau ----------
SIDE_EN = {"gauche": "left", "droite": "right", "bilatéral": "bilateral", "NA": ""}
SIDE_KW = {
    "gauche": "gauche, left",
    "droite": "droite, right",
    "bilatéral": "bilatéral, deux côtés, bilateral, both sides",
    "NA": "",
}

rows = []
n = 0
for mod, fr, de, en, lat, inj in EXAMS:
    if lat is True:
        sides = ["gauche", "droite"]
    elif lat == "tri":
        sides = ["bilatéral", "gauche", "droite"]
    else:
        sides = ["NA"]
    injs = {"none": [0], "both": [0, 1], "only": [1]}[inj]

    for side, ij in itertools.product(sides, injs):
        n += 1
        mod_en, mod_kw = MOD[mod]
        nom_fr = " ".join(filter(None, [
            mod, fr,
            side if side != "NA" else "",
            "avec injection" if ij else "",
        ]))
        nom_en = " ".join(filter(None, [
            mod_en, SIDE_EN[side], en,
            "with contrast" if ij else "",
        ]))
        mots = [mod_kw, fr, en, SIDE_KW[side]]
        if ij:
            mots.append("injection, contraste, contrast")
        rows.append({
            "exam_id": f"EX{n:03d}",
            "modalite": mod,
            "region": fr,
            "region_de": de,
            "region_en": en,
            "lateralite": side,
            "injection": ij,
            "nom_fr": nom_fr,
            "nom_en": nom_en,
            "mots_cles": ", ".join(m for m in mots if m),
        })

cat = pd.DataFrame(rows)

# ---------- Confusions fréquentes ----------
CONF_MODS = {"IRM", "Scanner", "Radiographie", "Échographie", "Mammographie"}
conf = []
for a, b in itertools.combinations(cat.itertuples(), 2):
    if a.region != b.region:
        continue
    kind = None
    if (a.modalite != b.modalite and a.modalite in CONF_MODS and b.modalite in CONF_MODS
            and a.lateralite == b.lateralite and a.injection == b.injection):
        kind = "modalité"
    elif (a.modalite == b.modalite and a.lateralite != b.lateralite
          and a.injection == b.injection):
        kind = "latéralité"
    elif (a.modalite == b.modalite and a.lateralite == b.lateralite
          and a.injection != b.injection):
        kind = "injection"
    if kind:
        conf.append({
            "exam_id_a": a.exam_id, "nom_a": a.nom_fr,
            "exam_id_b": b.exam_id, "nom_b": b.nom_fr,
            "type_confusion": kind,
        })
conf = pd.DataFrame(conf)

# ---------- Sauvegarde ----------
Path("data").mkdir(exist_ok=True)
cat.to_csv("data/catalogue.csv", index=False, encoding="utf-8-sig")
cat.to_excel("data/catalogue.xlsx", index=False)
conf.to_csv("data/confusions.csv", index=False, encoding="utf-8-sig")

print("Examens dans le catalogue :", len(cat))
print(cat["modalite"].value_counts())
print("Paires confondables :", len(conf))
print(conf["type_confusion"].value_counts())