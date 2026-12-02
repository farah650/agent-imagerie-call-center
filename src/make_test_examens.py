import random
import re

import pandas as pd

random.seed(42)
cat = pd.read_csv("data/catalogue.csv", encoding="utf-8-sig", keep_default_na=False)
ph = pd.read_csv("data/phrases.csv", encoding="utf-8-sig", keep_default_na=False)


def trouver_id(modalite, region, lateralite, injection):
    sel = cat[(cat["modalite"] == modalite) & (cat["region"] == region)
              & (cat["lateralite"] == lateralite) & (cat["injection"] == injection)]
    if len(sel) != 1:
        raise SystemExit(f"Examen introuvable ou ambigu : {modalite} / {region} / "
                         f"{lateralite} / {injection} ({len(sel)} résultats)")
    return sel.iloc[0]["exam_id"]


def bruiter(texte):
    """Ajoute une faute de frappe dans 2 mots de plus de 4 lettres."""
    mots = texte.split(" ")
    idx = [i for i, m in enumerate(mots) if len(re.sub(r"\W", "", m)) > 4]
    for i in random.sample(idx, k=min(2, len(idx))):
        m = list(mots[i])
        j = random.randrange(1, len(m) - 1)
        op = random.choice(["suppr", "echange", "double"])
        if op == "suppr":
            del m[j]
        elif op == "echange" and j + 1 < len(m):
            m[j], m[j + 1] = m[j + 1], m[j]
        else:
            m.insert(j, m[j])
        mots[i] = "".join(m)
    return " ".join(mots)


rows = []


def ajouter(jeu, langue, texte, exam_id):
    rows.append({"id": f"T{len(rows) + 1:03d}", "jeu": jeu, "langue": langue,
                 "texte": texte, "exam_id": exam_id})


# ---------- Jeux 1 et 2 : phrases générées, propres puis bruitées ----------
avec_exam = ph[ph["exam_id"] != ""]
for r in avec_exam.itertuples():
    ajouter("propre", r.langue, r.texte, r.exam_id)
for r in avec_exam.itertuples():
    ajouter("bruite", r.langue, bruiter(r.texte), r.exam_id)

# ---------- Jeu 3 : phrases écrites à la main ----------
# (texte, langue, modalité, région, latéralité, injection)
MANUEL = [
    ("Bonjour, je voudrais une écho des reins", "fr", "Échographie", "reins", "NA", 0),
    ("J'ai besoin d'un scan du cerveau avec produit de contraste", "fr", "Scanner", "cerveau", "NA", 1),
    ("IRM genou gauche svp", "fr", "IRM", "genou", "gauche", 0),
    ("Je veux une mammo des deux seins", "fr", "Mammographie", "sein", "bilatéral", 0),
    ("Une radio du thorax s'il vous plaît", "fr", "Radiographie", "thorax", "NA", 0),
    ("Un scanner lombaire sans injection", "fr", "Scanner", "rachis lombaire", "NA", 0),
    ("Je cherche une echographie de la tyroide", "fr", "Échographie", "thyroïde", "NA", 0),
    ("IRM de l'épaule droite avec injection", "fr", "IRM", "épaule", "droite", 1),
    ("Radio du pied gauche", "fr", "Radiographie", "pied", "gauche", 0),
    ("Échographie de la prostate", "fr", "Échographie", "prostate", "NA", 0),
    ("Une IRM de la prostate avec contraste", "fr", "IRM", "prostate", "NA", 1),
    ("Scanner des sinus", "fr", "Scanner", "sinus", "NA", 0),
    ("Radio de la main droite", "fr", "Radiographie", "main", "droite", 0),
    ("Densitométrie osseuse du corps entier", "fr", "Densitométrie", "corps entier", "NA", 0),
    ("Échographie de grossesse 1er trimestre", "fr", "Échographie", "grossesse 1er trimestre", "NA", 0),
    ("Arthro-IRM de l'épaule gauche", "fr", "Arthro-IRM", "épaule", "gauche", 0),
    ("Scanner du cœur", "fr", "Scanner", "cœur", "NA", 1),
    ("IRM du poignet gauche", "fr", "IRM", "poignet", "gauche", 0),
    ("I need a kidney ultrasound", "en", "Échographie", "reins", "NA", 0),
    ("Hi, I'd like a CT scan of the brain with contrast", "en", "Scanner", "cerveau", "NA", 1),
    ("left knee MRI please", "en", "IRM", "genou", "gauche", 0),
    ("I want a mammogram on both sides", "en", "Mammographie", "sein", "bilatéral", 0),
    ("A chest x ray please", "en", "Radiographie", "thorax", "NA", 0),
    ("Lumbar spine CT without contrast", "en", "Scanner", "rachis lombaire", "NA", 0),
    ("Ultrasound of the thyroid", "en", "Échographie", "thyroïde", "NA", 0),
    ("Right shoulder MRI with contrast", "en", "IRM", "épaule", "droite", 1),
    ("X-ray of my left foot", "en", "Radiographie", "pied", "gauche", 0),
    ("Prostate ultrasound please", "en", "Échographie", "prostate", "NA", 0),
    ("I need an MRI of the prostate with contrast", "en", "IRM", "prostate", "NA", 1),
    ("CT scan of the sinuses", "en", "Scanner", "sinus", "NA", 0),
    ("Right hand X-ray", "en", "Radiographie", "main", "droite", 0),
    ("Whole body bone density scan", "en", "Densitométrie", "corps entier", "NA", 0),
    ("Pregnancy ultrasound, 1st trimester", "en", "Échographie", "grossesse 1er trimestre", "NA", 0),
    ("MR arthrography of the left shoulder", "en", "Arthro-IRM", "épaule", "gauche", 0),
    ("CT scan of the heart", "en", "Scanner", "cœur", "NA", 1),
    ("Left wrist MRI", "en", "IRM", "poignet", "gauche", 0),
]
for texte, langue, modalite, region, lateralite, injection in MANUEL:
    ajouter("manuel", langue, texte, trouver_id(modalite, region, lateralite, injection))

df = pd.DataFrame(rows)
df.to_csv("data/test_examens.csv", index=False, encoding="utf-8-sig")

print("Phrases du jeu de test des examens :", len(df))
print(df.groupby(["jeu", "langue"]).size())
print("\nExemples bruités :")
print(df[df["jeu"] == "bruite"].sample(5, random_state=1)[["langue", "texte"]].to_string(index=False))
print("\nExemples manuels :")
print(df[df["jeu"] == "manuel"].sample(4, random_state=1)[["langue", "texte", "exam_id"]].to_string(index=False))